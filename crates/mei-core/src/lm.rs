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

/// Zero-copy read-only 3-gram language model with Katz/KN backoff.
///
/// Decoupled from dictionary word IDs:
/// - unigrams are addressed by deterministic `hash_word(utf8)` -> dense `lm_id: u32`
/// - bigrams by `((prev_lm_id as u64) << 32) | (curr_lm_id as u64)` -> dense `bg_id: u32`
/// - trigrams by `((bg_id as u64) << 32) | (curr_lm_id as u64)` -> quantized `ln P`
pub struct StaticLm {
    image: MappedImage,
    unk_ln: f32,
    /// True iff every `bg_id` present in `trigram_keys` has a non-zero `backoff_q`.
    /// When true, any bigram with `backoff_q == 0` is guaranteed to have zero trigrams
    /// and zero 3-gram backoff, avoiding 84%+ of trigram lookups and DP state splits.
    trigram_prefixes_have_backoff: bool,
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
        if u_hashes.windows(2).any(|p| p[0] >= p[1]) {
            return Err(FormatError::InvalidSection("lm unigram hashes not strictly sorted"));
        }
        if b_keys.windows(2).any(|p| p[0] >= p[1]) {
            return Err(FormatError::InvalidSection("lm bigram keys not strictly sorted"));
        }
        if t_keys.windows(2).any(|p| p[0] >= p[1]) {
            return Err(FormatError::InvalidSection("lm trigram keys not strictly sorted"));
        }
        // Validate every trigram's prefix bigram index is in-bounds, and record whether
        // every trigram prefix carries a non-zero bigram backoff weight.
        if let Some(&last_tk) = t_keys.last()
            && ((last_tk >> 32) as usize) >= b_keys.len()
        {
            return Err(FormatError::InvalidSection("lm trigram bigram index out of bounds"));
        }
        let mut trigram_prefixes_have_backoff = true;
        let mut prev_bg = u32::MAX;
        for &tk in t_keys {
            let bg_id = (tk >> 32) as u32;
            if bg_id != prev_bg {
                prev_bg = bg_id;
                if b_entries[bg_id as usize].backoff_q == 0 {
                    trigram_prefixes_have_backoff = false;
                    break;
                }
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
            trigram_prefixes_have_backoff,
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
    pub fn word_id(&self, word: &str) -> Option<u32> {
        let h = hash_word(word);
        self.unigram_hashes().binary_search(&h).ok().map(|i| i as u32)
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

    /// Returns `true` if `bg_id` may affect 3-gram scoring (has trigrams or non-zero backoff).
    #[inline]
    pub fn bigram_may_extend_trigram(&self, bg_id: u32) -> bool {
        if self.trigram_keys().is_empty() {
            return false;
        }
        !self.trigram_prefixes_have_backoff
            || self.bigram_entries()[bg_id as usize].backoff_q != 0
    }

    /// Direct 2-gram lookup without backoff (`Some((bg_id, ln P(curr | prev)))` if present).
    #[inline]
    pub fn bigram_exact(&self, prev_id: u32, curr_id: u32) -> Option<(u32, f32)> {
        let key = ((prev_id as u64) << 32) | (curr_id as u64);
        self.bigram_keys()
            .binary_search(&key)
            .ok()
            .map(|idx| (idx as u32, dequantize_ln(self.bigram_entries()[idx].log_prob_q)))
    }

    /// Direct 2-gram lookup without backoff (`Some(ln P(curr | prev))` if present).
    #[inline]
    pub fn bigram_exact_ln(&self, prev_id: u32, curr_id: u32) -> Option<f32> {
        self.bigram_exact(prev_id, curr_id).map(|(_, ln)| ln)
    }

    /// Direct 3-gram lookup without backoff (`Some(ln P(curr | bg_id))` if present).
    #[inline]
    pub fn trigram_exact_ln(&self, bg_id: u32, curr_id: u32) -> Option<f32> {
        let key = ((bg_id as u64) << 32) | (curr_id as u64);
        self.trigram_keys()
            .binary_search(&key)
            .ok()
            .map(|idx| dequantize_ln(self.trigram_probs()[idx]))
    }

    /// Finds the contiguous `[lo..hi)` range in sorted `keys` sharing upper 32-bit `prefix`.
    #[inline]
    fn prefix_range(keys: &[u64], prefix: u32) -> (usize, usize) {
        let lo_key = (prefix as u64) << 32;
        let hi_key = lo_key | (u32::MAX as u64);
        let lo = keys.partition_point(|&k| k < lo_key);
        if lo >= keys.len() || keys[lo] > hi_key {
            return (0, 0);
        }
        let mut step = 1usize;
        let mut bound = lo + step;
        while bound < keys.len() && keys[bound] <= hi_key {
            step <<= 1;
            bound = (lo + step).min(keys.len());
        }
        let search_lo = lo + (step >> 1);
        let hi = search_lo + keys[search_lo..bound].partition_point(|&k| k <= hi_key);
        (lo, hi)
    }

    /// Returns `(base_bg_id, keys, entries)` for all bigrams starting with `prev_id`.
    ///
    /// Computing this ONCE per DP state avoids repeating a full 4.8M-element binary search
    /// for every outgoing word edge from the same `prev_id` (~17 bigrams/word on average).
    #[inline]
    pub fn bigram_slice(&self, prev_id: u32) -> (u32, &[u64], &[LmBigram]) {
        let keys = self.bigram_keys();
        let (lo, hi) = Self::prefix_range(keys, prev_id);
        (lo as u32, &keys[lo..hi], &self.bigram_entries()[lo..hi])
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
        keys.binary_search(&key)
            .ok()
            .map(|idx| (base_bg_id + idx as u32, dequantize_ln(entries[idx].log_prob_q)))
    }

    /// Returns the contiguous `(keys, probs)` slice for all trigrams conditioned on `bg_id`.
    #[inline]
    pub fn trigram_slice(&self, bg_id: u32) -> (&[u64], &[i16]) {
        let keys = self.trigram_keys();
        if keys.is_empty() {
            return (&[], &[]);
        }
        let (lo, hi) = Self::prefix_range(keys, bg_id);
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
        keys.binary_search(&key)
            .ok()
            .map(|idx| dequantize_ln(probs[idx]))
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
