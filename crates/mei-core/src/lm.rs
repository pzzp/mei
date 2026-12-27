//! Zero-copy Backoff 2-gram statistical language model (natural-log space).

use crate::format::{dequantize_ln, hash_word, FormatError, LmUnigram, MappedImage, MAGIC_LM};
use std::path::Path;

const LM_SEC_UNIGRAM_HASHES: usize = 0;
const LM_SEC_UNIGRAM_ENTRIES: usize = 1;
const LM_SEC_BIGRAM_KEYS: usize = 2;
const LM_SEC_BIGRAM_PROBS: usize = 3;
const LM_SECTION_COUNT: usize = 4;

/// Zero-copy read-only 2-gram language model with Katz/KN backoff.
///
/// Decoupled from dictionary word IDs: unigrams are addressed by deterministic
/// `hash_word(utf8)` -> dense `lm_id: u32`, and bigrams by
/// `((prev_lm_id as u64) << 32) | (curr_lm_id as u64)`.
pub struct StaticLm {
    image: MappedImage,
    unk_ln: f32,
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
        let b_probs = image.section_slice::<i16>(LM_SEC_BIGRAM_PROBS)?;

        if u_hashes.len() != u_entries.len() {
            return Err(FormatError::InvalidSection("lm unigram table length mismatch"));
        }
        if b_keys.len() != b_probs.len() {
            return Err(FormatError::InvalidSection("lm bigram table length mismatch"));
        }
        if u_hashes.windows(2).any(|p| p[0] >= p[1]) {
            return Err(FormatError::InvalidSection("lm unigram hashes not strictly sorted"));
        }
        if b_keys.windows(2).any(|p| p[0] >= p[1]) {
            return Err(FormatError::InvalidSection("lm bigram keys not strictly sorted"));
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
        Ok(Self { image, unk_ln })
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
    fn bigram_probs(&self) -> &[i16] {
        bytemuck::cast_slice(self.image.section_bytes(LM_SEC_BIGRAM_PROBS))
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

    /// Direct 2-gram lookup without backoff (`Some(ln P(curr | prev))` if present).
    #[inline]
    pub fn bigram_exact_ln(&self, prev_id: u32, curr_id: u32) -> Option<f32> {
        let key = ((prev_id as u64) << 32) | (curr_id as u64);
        self.bigram_keys()
            .binary_search(&key)
            .ok()
            .map(|idx| dequantize_ln(self.bigram_probs()[idx]))
    }

    /// Returns the contiguous `(keys, probs)` slice for all bigrams starting with `prev_id`.
    ///
    /// Computing this ONCE per DP state avoids repeating a full 4.8M-element binary search
    /// for every outgoing word edge from the same `prev_id` (~17 bigrams/word on average).
    #[inline]
    pub fn bigram_slice(&self, prev_id: u32) -> (&[u64], &[i16]) {
        let keys = self.bigram_keys();
        let lo_key = (prev_id as u64) << 32;
        let hi_key = lo_key | (u32::MAX as u64);
        let lo = keys.partition_point(|&k| k < lo_key);
        if lo >= keys.len() || keys[lo] > hi_key {
            return (&[], &[]);
        }
        // Exponential gallop to find upper bound in O(log(degree)) L1-friendly steps.
        let mut step = 1usize;
        let mut bound = lo + step;
        while bound < keys.len() && keys[bound] <= hi_key {
            step <<= 1;
            bound = (lo + step).min(keys.len());
        }
        let search_lo = lo + (step >> 1);
        let hi = search_lo + keys[search_lo..bound].partition_point(|&k| k <= hi_key);
        (&keys[lo..hi], &self.bigram_probs()[lo..hi])
    }

    /// Looks up `curr_id` inside a pre-sliced `(keys, probs)` returned by `bigram_slice(prev_id)`.
    #[inline]
    pub fn bigram_in_slice(
        keys: &[u64],
        probs: &[i16],
        prev_id: u32,
        curr_id: u32,
    ) -> Option<f32> {
        if keys.is_empty() {
            return None;
        }
        let key = ((prev_id as u64) << 32) | (curr_id as u64);
        keys.binary_search(&key)
            .ok()
            .map(|idx| dequantize_ln(probs[idx]))
    }

    /// Evaluates `ln P(curr | prev)` with Katz/KN backoff.
    ///
    /// When `curr_id` is `None` (OOV in LM, e.g. from a third-party dict),
    /// falls back cleanly to `backoff(prev) + fallback_unigram_ln`.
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
}
