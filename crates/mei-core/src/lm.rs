//! Zero-copy Backoff 3-gram statistical language model (natural-log space).

use crate::format::{
    dequantize_ln, hash_word, FormatError, LmBigram, LmUnigram, MappedImage, MAGIC_LM,
};
use std::path::Path;

const LM_SEC_UNIGRAM_HASHES: usize = 0;
const LM_SEC_UNIGRAM_ENTRIES: usize = 1;
const LM_SEC_BIGRAM_KEYS: usize = 2;
const LM_SEC_BIGRAM_ENTRIES: usize = 3;
const LM_SEC_TRIGRAM_KEYS: usize = 4;
const LM_SEC_TRIGRAM_PROBS: usize = 5;
const LM_SECTION_COUNT: usize = 6;

const UNIGRAM_BUCKETS: usize = 1 << 16;
const TRIGRAM_BLOCK: usize = 256;

/// Zero-copy read-only 3-gram language model with Katz/KN backoff.
///
/// Decoupled from dictionary word IDs:
/// - unigrams are addressed by deterministic `hash_word(utf8)` -> dense `lm_id: u32`
/// - bigrams by `((prev_lm_id as u64) << 32) | (curr_lm_id as u64)` -> dense `bg_id: u32`
/// - trigrams by `((bg_id as u64) << 32) | (curr_lm_id as u64)` -> quantized `ln P`
///
/// Builds compact in-memory directories once during `validate()` (zero binary format change):
/// - `unigram_buckets` (256 KB): 16-bit prefix directory turning 270K unigram lookup into ~4 elements
/// - `bigram_offsets` (~1.1 MB): O(1) `prev_id -> bigram_slice` lookup
/// - `has_trigram_bits` (~600 KB) + `trigram_block_bgs` (~34 KB): O(1) negative reject & L2-resident directory
pub struct StaticLm {
    image: MappedImage,
    unk_ln: f32,
    unigram_buckets: Vec<u32>,
    bigram_offsets: Vec<u32>,
    has_trigram_bits: Vec<u64>,
    trigram_block_bgs: Vec<u32>,
}

impl StaticLm {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let image = MappedImage::open(path, MAGIC_LM, LM_SECTION_COUNT)?;
        Self::validate(image)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let image = MappedImage::from_bytes(bytes, MAGIC_LM, LM_SECTION_COUNT)?;
        Self::validate(image)
    }

    fn validate(image: MappedImage) -> Result<Self, FormatError> {
        let u_hashes = image.section_slice::<u64>(LM_SEC_UNIGRAM_HASHES)?;
        let u_entries = image.section_slice::<LmUnigram>(LM_SEC_UNIGRAM_ENTRIES)?;
        let b_keys = image.section_slice::<u64>(LM_SEC_BIGRAM_KEYS)?;
        let b_entries = image.section_slice::<LmBigram>(LM_SEC_BIGRAM_ENTRIES)?;
        let t_keys = image.section_slice::<u64>(LM_SEC_TRIGRAM_KEYS)?;
        let t_probs = image.section_slice::<i16>(LM_SEC_TRIGRAM_PROBS)?;

        if u_hashes.len() != u_entries.len() {
            return Err(FormatError::InvalidSection("lm unigram table length mismatch"));
        }
        if b_keys.len() != b_entries.len() {
            return Err(FormatError::InvalidSection("lm bigram table length mismatch"));
        }
        if t_keys.len() != t_probs.len() {
            return Err(FormatError::InvalidSection("lm trigram table length mismatch"));
        }
        if u32::try_from(u_hashes.len()).is_err() || u32::try_from(b_keys.len()).is_err() {
            return Err(FormatError::InvalidSection(
                "lm unigram or bigram table exceeds u32 index space",
            ));
        }

        // Single-pass scan over `u_hashes`: verify strict order + build 16-bit prefix directory.
        let mut unigram_buckets = vec![0u32; UNIGRAM_BUCKETS + 1];
        let mut prev_uh: Option<u64> = None;
        for &uh in u_hashes {
            if let Some(puh) = prev_uh
                && puh >= uh
            {
                return Err(FormatError::InvalidSection("lm unigram hashes not strictly sorted"));
            }
            prev_uh = Some(uh);
            unigram_buckets[((uh >> 48) as usize) + 1] += 1;
        }
        for i in 1..unigram_buckets.len() {
            unigram_buckets[i] += unigram_buckets[i - 1];
        }

        // Single-pass scan over `b_keys`: verify strict order + build O(1) `prev_id` offset table.
        let mut bigram_offsets = vec![0u32; u_hashes.len() + 1];
        let mut prev_bk: Option<u64> = None;
        for &bk in b_keys {
            if let Some(pbk) = prev_bk
                && pbk >= bk
            {
                return Err(FormatError::InvalidSection("lm bigram keys not strictly sorted"));
            }
            prev_bk = Some(bk);
            let pid = (bk >> 32) as usize;
            if pid >= u_hashes.len() {
                return Err(FormatError::InvalidSection("lm bigram prev index out of bounds"));
            }
            bigram_offsets[pid + 1] += 1;
        }
        for i in 1..bigram_offsets.len() {
            bigram_offsets[i] += bigram_offsets[i - 1];
        }

        // Single-pass scan over `t_keys`: verify strict ascending order, check every
        // trigram's prefix `bg_id` is in-bounds, and build O(1) bitset + 256-entry block directory.
        let mut has_trigram_bits = if t_keys.is_empty() {
            Vec::new()
        } else {
            vec![0u64; b_keys.len().div_ceil(64)]
        };
        let mut trigram_block_bgs = Vec::with_capacity(t_keys.len().div_ceil(TRIGRAM_BLOCK));
        let mut prev_tk: Option<u64> = None;
        let mut prev_bg: Option<u32> = None;
        for (i, &tk) in t_keys.iter().enumerate() {
            if let Some(ptk) = prev_tk
                && ptk >= tk
            {
                return Err(FormatError::InvalidSection("lm trigram keys not strictly sorted"));
            }
            prev_tk = Some(tk);
            let bg_id = (tk >> 32) as u32;
            if (i & (TRIGRAM_BLOCK - 1)) == 0 {
                trigram_block_bgs.push(bg_id);
            }
            if prev_bg != Some(bg_id) {
                if (bg_id as usize) >= b_keys.len() {
                    return Err(FormatError::InvalidSection("lm trigram bigram index out of bounds"));
                }
                has_trigram_bits[(bg_id as usize) >> 6] |= 1u64 << (bg_id & 63);
                prev_bg = Some(bg_id);
            }
        }

        let unk_hash = hash_word("<unk>");
        let unk_ln = u_hashes
            .binary_search(&unk_hash)
            .ok()
            .map(|idx| dequantize_ln(u_entries[idx].log_prob_q))
            .unwrap_or_else(|| {
                u_entries
                    .iter()
                    .map(|e| dequantize_ln(e.log_prob_q))
                    .reduce(f32::min)
                    .unwrap_or(-14.5)
            });
        Ok(Self {
            image,
            unk_ln,
            unigram_buckets,
            bigram_offsets,
            has_trigram_bits,
            trigram_block_bgs,
        })
    }

    #[inline]
    pub fn unigram_count(&self) -> usize {
        self.unigram_hashes().len()
    }

    /// Natural-log unigram floor for words absent from the LM (`<unk>` if present,
    /// otherwise the minimum unigram probability in the model).
    #[inline]
    pub fn unk_ln(&self) -> f32 {
        self.unk_ln
    }

    #[inline]
    pub fn bigram_count(&self) -> usize {
        self.bigram_keys().len()
    }

    #[inline]
    pub fn trigram_count(&self) -> usize {
        self.trigram_keys().len()
    }

    #[inline]
    fn unigram_hashes(&self) -> &[u64] {
        bytemuck::cast_slice(self.image.section_bytes(LM_SEC_UNIGRAM_HASHES))
    }

    #[inline]
    fn unigram_entries(&self) -> &[LmUnigram] {
        bytemuck::cast_slice(self.image.section_bytes(LM_SEC_UNIGRAM_ENTRIES))
    }

    #[inline]
    fn bigram_keys(&self) -> &[u64] {
        bytemuck::cast_slice(self.image.section_bytes(LM_SEC_BIGRAM_KEYS))
    }

    #[inline]
    fn bigram_entries(&self) -> &[LmBigram] {
        bytemuck::cast_slice(self.image.section_bytes(LM_SEC_BIGRAM_ENTRIES))
    }

    #[inline]
    fn trigram_keys(&self) -> &[u64] {
        bytemuck::cast_slice(self.image.section_bytes(LM_SEC_TRIGRAM_KEYS))
    }

    #[inline]
    fn trigram_probs(&self) -> &[i16] {
        bytemuck::cast_slice(self.image.section_bytes(LM_SEC_TRIGRAM_PROBS))
    }

    #[inline]
    pub fn word_id_by_hash(&self, h: u64) -> Option<u32> {
        let b = (h >> 48) as usize;
        let lo = self.unigram_buckets[b] as usize;
        let hi = self.unigram_buckets[b + 1] as usize;
        let slice = &self.unigram_hashes()[lo..hi];
        if slice.len() <= 16 {
            for (i, &cand) in slice.iter().enumerate() {
                if cand >= h {
                    return (cand == h).then_some((lo + i) as u32);
                }
            }
            None
        } else {
            slice.binary_search(&h).ok().map(|i| (lo + i) as u32)
        }
    }

    #[inline]
    pub fn word_id(&self, word: &str) -> Option<u32> {
        self.word_id_by_hash(hash_word(word))
    }

    #[inline]
    pub fn unigram_ln(&self, id: u32) -> f32 {
        dequantize_ln(self.unigram_entries()[id as usize].log_prob_q)
    }

    #[inline]
    pub fn backoff_ln(&self, id: u32) -> f32 {
        dequantize_ln(self.unigram_entries()[id as usize].backoff_q)
    }

    #[inline]
    pub fn bigram_backoff_ln(&self, bg_id: u32) -> f32 {
        dequantize_ln(self.bigram_entries()[bg_id as usize].backoff_q)
    }

    #[inline]
    pub fn has_trigram(&self, bg_id: u32) -> bool {
        let word_idx = (bg_id as usize) >> 6;
        word_idx < self.has_trigram_bits.len()
            && ((self.has_trigram_bits[word_idx] >> (bg_id & 63)) & 1) != 0
    }

    /// Returns `true` if `bg_id` may affect 3-gram scoring (has trigrams or non-zero backoff).
    #[inline]
    pub fn bigram_may_extend_trigram(&self, bg_id: u32) -> bool {
        if self.has_trigram_bits.is_empty() {
            return false;
        }
        self.bigram_entries()[bg_id as usize].backoff_q != 0 || self.has_trigram(bg_id)
    }

    /// Direct 2-gram lookup without backoff (`Some((bg_id, ln P(curr | prev)))` if present).
    #[inline]
    pub fn bigram_exact(&self, prev_id: u32, curr_id: u32) -> Option<(u32, f32)> {
        let (base, keys, entries) = self.bigram_slice(prev_id);
        Self::bigram_in_slice(base, keys, entries, prev_id, curr_id)
    }

    /// Direct 2-gram lookup without backoff (`Some(ln P(curr | prev))` if present).
    #[inline]
    pub fn bigram_exact_ln(&self, prev_id: u32, curr_id: u32) -> Option<f32> {
        self.bigram_exact(prev_id, curr_id).map(|(_, ln)| ln)
    }

    /// Direct 3-gram lookup without backoff (`Some(ln P(curr | bg_id))` if present).
    #[inline]
    pub fn trigram_exact_ln(&self, bg_id: u32, curr_id: u32) -> Option<f32> {
        let (keys, probs) = self.trigram_slice(bg_id);
        Self::trigram_in_slice(keys, probs, bg_id, curr_id)
    }

    /// Returns `(base_bg_id, keys, entries)` for all bigrams starting with `prev_id` in O(1).
    #[inline]
    pub fn bigram_slice(&self, prev_id: u32) -> (u32, &[u64], &[LmBigram]) {
        let pid = prev_id as usize;
        if pid + 1 >= self.bigram_offsets.len() {
            return (0, &[], &[]);
        }
        let lo = self.bigram_offsets[pid] as usize;
        let hi = self.bigram_offsets[pid + 1] as usize;
        (lo as u32, &self.bigram_keys()[lo..hi], &self.bigram_entries()[lo..hi])
    }

    /// Looks up `curr_id` inside a pre-sliced `(base_bg_id, keys, entries)` returned by
    /// `bigram_slice(prev_id)`, returning `Some((bg_id, ln P(curr | prev)))`.
    #[inline]
    pub fn bigram_in_slice(
        base_bg_id: u32,
        keys: &[u64],
        entries: &[LmBigram],
        prev_id: u32,
        curr_id: u32,
    ) -> Option<(u32, f32)> {
        if keys.is_empty() {
            return None;
        }
        let key = ((prev_id as u64) << 32) | (curr_id as u64);
        let idx = if keys.len() <= 12 {
            keys.iter().position(|&k| k >= key).filter(|&i| keys[i] == key)?
        } else {
            keys.binary_search(&key).ok()?
        };
        Some((base_bg_id + idx as u32, dequantize_ln(entries[idx].log_prob_q)))
    }

    /// Returns the contiguous `(keys, probs)` slice for all trigrams conditioned on `bg_id`,
    /// using the O(1) bitset for instant negative rejection and the L2-resident block directory.
    #[inline]
    pub fn trigram_slice(&self, bg_id: u32) -> (&[u64], &[i16]) {
        if !self.has_trigram(bg_id) {
            return (&[], &[]);
        }
        let keys = self.trigram_keys();
        let lo_key = (bg_id as u64) << 32;
        let hi_key = lo_key | (u32::MAX as u64);
        let blk = self.trigram_block_bgs.partition_point(|&b| b < bg_id);
        let win_lo = blk.saturating_sub(1) * TRIGRAM_BLOCK;
        let win_hi = ((blk + 1) * TRIGRAM_BLOCK).min(keys.len());
        let lo = win_lo + keys[win_lo..win_hi].partition_point(|&k| k < lo_key);
        let mut step = 1usize;
        let mut bound = lo + step;
        while bound < keys.len() && keys[bound] <= hi_key {
            step <<= 1;
            bound = (lo + step).min(keys.len());
        }
        let search_lo = lo + (step >> 1);
        let hi = search_lo + keys[search_lo..bound].partition_point(|&k| k <= hi_key);
        (&keys[lo..hi], &self.trigram_probs()[lo..hi])
    }

    /// Looks up `curr_id` inside a pre-sliced `(keys, probs)` returned by `trigram_slice(bg_id)`.
    #[inline]
    pub fn trigram_in_slice(
        keys: &[u64],
        probs: &[i16],
        bg_id: u32,
        curr_id: u32,
    ) -> Option<f32> {
        if keys.is_empty() {
            return None;
        }
        let key = ((bg_id as u64) << 32) | (curr_id as u64);
        let idx = if keys.len() <= 12 {
            keys.iter().position(|&k| k >= key).filter(|&i| keys[i] == key)?
        } else {
            keys.binary_search(&key).ok()?
        };
        Some(dequantize_ln(probs[idx]))
    }

    /// Evaluates `ln P(curr | prev)` with Katz/KN 2-gram backoff.
    #[inline]
    pub fn transition_ln(
        &self,
        prev_id: Option<u32>,
        curr_id: Option<u32>,
        fallback_unigram_ln: f32,
    ) -> f32 {
        match (prev_id, curr_id) {
            (Some(p), Some(c)) => {
                if let Some(bg) = self.bigram_exact_ln(p, c) {
                    return bg;
                }
                self.backoff_ln(p) + self.unigram_ln(c)
            }
            (None, Some(c)) => self.unigram_ln(c),
            (Some(p), None) => self.backoff_ln(p) + fallback_unigram_ln,
            (None, None) => fallback_unigram_ln,
        }
    }

    /// Evaluates `ln P(curr | prev_prev, prev)` with full Katz/KN 3-gram backoff.
    #[inline]
    pub fn transition_3_ln(
        &self,
        prev_prev_id: Option<u32>,
        prev_id: Option<u32>,
        curr_id: Option<u32>,
        fallback_unigram_ln: f32,
    ) -> f32 {
        if self.trigram_keys().is_empty() {
            return self.transition_ln(prev_id, curr_id, fallback_unigram_ln);
        }
        let mut bg_bo = 0.0f32;
        if let (Some(pp), Some(p)) = (prev_prev_id, prev_id)
            && let Some((bg_id, _)) = self.bigram_exact(pp, p)
        {
            if let Some(c) = curr_id
                && let Some(tri) = self.trigram_exact_ln(bg_id, c)
            {
                return tri;
            }
            bg_bo = self.bigram_backoff_ln(bg_id);
        }
        bg_bo + self.transition_ln(prev_id, curr_id, fallback_unigram_ln)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{quantize_ln, serialize_image};
    use std::collections::HashMap;

    fn build_lm(
        unigrams: &[(&str, f32, f32)],
        bigrams: &[(&str, &str, f32, f32)],
        trigrams: &[(&str, &str, &str, f32)],
    ) -> StaticLm {
        let mut u_list: Vec<(u64, &str, LmUnigram)> = unigrams
            .iter()
            .map(|&(w, lp, bo)| {
                (
                    hash_word(w),
                    w,
                    LmUnigram {
                        log_prob_q: quantize_ln(lp),
                        backoff_q: quantize_ln(bo),
                    },
                )
            })
            .collect();
        u_list.sort_by_key(|x| x.0);
        let mut ids = HashMap::new();
        let mut u_hashes = Vec::new();
        let mut u_entries = Vec::new();
        for (i, (h, w, e)) in u_list.into_iter().enumerate() {
            ids.insert(w, i as u32);
            u_hashes.push(h);
            u_entries.push(e);
        }

        let mut b_list: Vec<(u64, LmBigram)> = bigrams
            .iter()
            .map(|&(w1, w2, lp, bo)| {
                let k = ((ids[w1] as u64) << 32) | (ids[w2] as u64);
                (
                    k,
                    LmBigram {
                        log_prob_q: quantize_ln(lp),
                        backoff_q: quantize_ln(bo),
                    },
                )
            })
            .collect();
        b_list.sort_by_key(|x| x.0);
        let b_keys: Vec<u64> = b_list.iter().map(|x| x.0).collect();
        let b_entries: Vec<LmBigram> = b_list.iter().map(|x| x.1).collect();

        let mut t_list: Vec<(u64, i16)> = trigrams
            .iter()
            .map(|&(w0, w1, w2, lp)| {
                let bg_key = ((ids[w0] as u64) << 32) | (ids[w1] as u64);
                let bg_id = b_keys.binary_search(&bg_key).unwrap();
                (((bg_id as u64) << 32) | (ids[w2] as u64), quantize_ln(lp))
            })
            .collect();
        t_list.sort_by_key(|x| x.0);
        let t_keys: Vec<u64> = t_list.iter().map(|x| x.0).collect();
        let t_probs: Vec<i16> = t_list.iter().map(|x| x.1).collect();

        let bytes = serialize_image(
            MAGIC_LM,
            0,
            &[
                bytemuck::cast_slice(&u_hashes),
                bytemuck::cast_slice(&u_entries),
                bytemuck::cast_slice(&b_keys),
                bytemuck::cast_slice(&b_entries),
                bytemuck::cast_slice(&t_keys),
                bytemuck::cast_slice(&t_probs),
            ],
        );
        StaticLm::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn zero_backoff_trigram_prefix_does_not_disable_pruning_for_other_bigrams() {
        let lm = build_lm(
            &[
                ("甲", -4.0, -0.3),
                ("乙", -4.5, -0.3),
                ("丙", -5.0, -0.3),
                ("丁", -5.5, -0.3),
            ],
            &[
                ("甲", "乙", -2.0, 0.0),  // zero backoff WITH a trigram
                ("乙", "丙", -2.5, 0.0),  // zero backoff WITHOUT any trigram
                ("丙", "丁", -3.0, -0.4), // non-zero backoff WITHOUT direct trigram
            ],
            &[("甲", "乙", "丙", -1.2)],
        );
        let id = |w| lm.word_id(w).unwrap();
        let (bg_zero_with_tri, _) = lm.bigram_exact(id("甲"), id("乙")).unwrap();
        let (bg_zero_no_tri, _) = lm.bigram_exact(id("乙"), id("丙")).unwrap();
        let (bg_nonzero_bo, _) = lm.bigram_exact(id("丙"), id("丁")).unwrap();

        assert!(lm.bigram_may_extend_trigram(bg_zero_with_tri));
        assert!(!lm.bigram_may_extend_trigram(bg_zero_no_tri));
        assert!(lm.bigram_may_extend_trigram(bg_nonzero_bo));
        assert!((lm.transition_3_ln(Some(id("甲")), Some(id("乙")), Some(id("丙")), -14.0) - (-1.2)).abs() < 1e-3);
    }

    #[test]
    fn empty_trigram_table_delegates_transition_3_to_transition_2() {
        let lm = build_lm(
            &[("甲", -4.0, -0.3), ("乙", -4.5, -0.4), ("丙", -5.0, -0.2)],
            &[
                ("甲", "乙", -2.0, -0.7), // non-zero bigram backoff, but empty trigram table
                ("乙", "丙", -2.5, 0.0),
            ],
            &[],
        );
        let id = |w| lm.word_id(w).unwrap();
        let (bg, _) = lm.bigram_exact(id("甲"), id("乙")).unwrap();
        assert!(!lm.bigram_may_extend_trigram(bg));

        let t3 = lm.transition_3_ln(Some(id("甲")), Some(id("乙")), Some(id("丙")), -14.0);
        let t2 = lm.transition_ln(Some(id("乙")), Some(id("丙")), -14.0);
        assert_eq!(t3, t2);

        let t3_oov = lm.transition_3_ln(Some(id("甲")), Some(id("乙")), None, -14.0);
        let t2_oov = lm.transition_ln(Some(id("乙")), None, -14.0);
        assert_eq!(t3_oov, t2_oov);
    }

    #[test]
    fn single_pass_validate_rejects_unsorted_and_oob_trigrams() {
        let u_hashes = [10u64, 20u64];
        let u_entries = [
            LmUnigram { log_prob_q: -4000, backoff_q: -200 },
            LmUnigram { log_prob_q: -5000, backoff_q: -200 },
        ];
        let b_keys = [1u64];
        let b_entries = [LmBigram { log_prob_q: -3000, backoff_q: 0 }];

        let unsorted = serialize_image(
            MAGIC_LM,
            0,
            &[
                bytemuck::cast_slice(&u_hashes),
                bytemuck::cast_slice(&u_entries),
                bytemuck::cast_slice(&b_keys),
                bytemuck::cast_slice(&b_entries),
                bytemuck::cast_slice(&[2u64, 1u64]),
                bytemuck::cast_slice(&[-2000i16, -2000i16]),
            ],
        );
        assert!(StaticLm::from_bytes(&unsorted).is_err());

        let oob = serialize_image(
            MAGIC_LM,
            0,
            &[
                bytemuck::cast_slice(&u_hashes),
                bytemuck::cast_slice(&u_entries),
                bytemuck::cast_slice(&b_keys),
                bytemuck::cast_slice(&b_entries),
                bytemuck::cast_slice(&[1u64 << 32]),
                bytemuck::cast_slice(&[-2000i16]),
            ],
        );
        assert!(StaticLm::from_bytes(&oob).is_err());
    }
}
