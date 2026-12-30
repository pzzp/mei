//! Dynamic user memory with logical-clock exponential decay, 1-gram & 2-gram
//! learning, automatic compound word creation, tombstones, and append-only WAL.

use crate::format::{hash_word, log_add_exp, FastHashMap, FastHashSet};
use crate::syllable::{pack_syllable_initials, parse_pinyin_sequence, SyllableId};
use std::collections::{BTreeMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone)]
pub struct MemoryConfig {
    /// Decay half-life measured in committed words/sentences (logical clock).
    pub half_life_ticks: f32,
    /// Dirichlet prior strength `M1` for normalized unigram/topic posterior:
    /// `P_uni_post(w) = (M1 * P_static(w) + c(w)) / (M1 + N_total)`.
    pub unigram_prior: f32,
    /// Conditional smoothing strength `M2` for user 2-gram concentration
    /// (`c(prev, w) / (M2 + c_out(prev))`, diluting noisy hubs like `的`).
    pub bigram_prior: f32,
    /// Maximum interpolation weight `lambda2` in `(0, 1]` given to the personal 2-gram
    /// cache over the Stage-1 adapted LM:
    /// `P_final(w | prev, h) = (1 - lambda2 * c_out / (M2 + c_out)) * P_post(w | h)
    ///                       + lambda2 * c(prev, w) / (M2 + c_out)`.
    pub bigram_cache_weight: f32,
    /// Minimum decayed count kept during compaction.
    pub prune_threshold: f32,
    /// Auto-compact WAL once it grows beyond this many appended lines.
    pub compact_after_ops: usize,
}

impl MemoryConfig {
    /// Validates configuration invariants before constructing a `UserMemory`.
    pub fn validate(&self) -> Result<(), String> {
        if !self.half_life_ticks.is_finite() || self.half_life_ticks <= 0.0 {
            return Err(format!(
                "MemoryConfig::half_life_ticks must be finite and > 0, got {}",
                self.half_life_ticks
            ));
        }
        if !self.unigram_prior.is_finite() || self.unigram_prior <= 0.0 {
            return Err(format!(
                "MemoryConfig::unigram_prior must be finite and > 0, got {}",
                self.unigram_prior
            ));
        }
        if !self.bigram_prior.is_finite() || self.bigram_prior <= 0.0 {
            return Err(format!(
                "MemoryConfig::bigram_prior must be finite and > 0, got {}",
                self.bigram_prior
            ));
        }
        if !self.bigram_cache_weight.is_finite()
            || self.bigram_cache_weight <= 0.0
            || self.bigram_cache_weight > 1.0
        {
            return Err(format!(
                "MemoryConfig::bigram_cache_weight must be in (0, 1], got {}",
                self.bigram_cache_weight
            ));
        }
        if !self.prune_threshold.is_finite() || self.prune_threshold < 0.0001 {
            return Err(format!(
                "MemoryConfig::prune_threshold must be finite and >= 0.0001, got {}",
                self.prune_threshold
            ));
        }
        if self.compact_after_ops == 0 {
            return Err("MemoryConfig::compact_after_ops must be > 0".to_string());
        }
        Ok(())
    }
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            half_life_ticks: 500.0,
            unigram_prior: 8000.0,
            bigram_prior: 15.0,
            bigram_cache_weight: 0.025,
            prune_threshold: 0.05,
            compact_after_ops: 2000,
        }
    }
}

/// Per-decode precomputed Dirichlet normalization constants for `UserMemory`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MemoryEvalCache {
    pub(crate) n_total: f32,
    pub(crate) ln_m1: f32,
    pub(crate) ln_m1_plus_n: f32,
    pub(crate) ln_zero_r: f32,
    pub(crate) m2: f32,
    pub(crate) bigram_weight: f32,
    pub(crate) ln_bigram_weight: f32,
}

#[derive(Debug, Clone)]
pub struct UserWordEntry {
    pub word: String,
    pub score: f32,
    pub last_tick: u64,
}

#[derive(Debug, Clone, Copy)]
struct DecayEntry {
    score: f32,
    last_tick: u64,
}

/// Language tag shared across word lattice, decoder, memory, and session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lang {
    Zh,
    En,
}

/// A committed segment fed into `UserMemory::learn_commit`.
#[derive(Debug, Clone)]
pub struct LearnedSegment {
    pub word: String,
    pub lang: Lang,
    /// Non-empty for Chinese pinyin-matched segments; empty for English or jianpin shortcuts.
    pub syllables: Vec<SyllableId>,
}

/// Exact pre-commit snapshot for the single most recent `learn_commit`, enabling
/// bit-for-bit rollback on immediate Backspace without writing dirty WAL entries.
struct PendingCommit {
    id: u64,
    prev_tick: u64,
    prev_total_mass: DecayEntry,
    zh_prev: Vec<(Vec<SyllableId>, String, Option<DecayEntry>)>,
    en_prev: Vec<(String, String, Option<DecayEntry>)>,
    bigram_prev: Vec<(String, String, Option<DecayEntry>)>,
    bigram_out_prev: Vec<(u64, Option<DecayEntry>)>,
    restored_tombstones: Vec<String>,
    wal_lines: Vec<String>,
}

pub struct UserMemory {
    cfg: MemoryConfig,
    now_tick: u64,
    next_commit_id: u64,
    /// Decayed total token mass `N_total = sum c(w)` across all zh/en unigrams.
    total_unigram_mass: DecayEntry,
    /// Chinese user words keyed by exact `[SyllableId]`.
    zh_unigrams: BTreeMap<Vec<SyllableId>, Vec<UserWordEntry>>,
    /// Secondary index by packed initials so newly learned Chinese words are
    /// immediately retrievable via jianpin.
    zh_initials: FastHashMap<u64, Vec<(Vec<SyllableId>, String)>>,
    /// English user words keyed by ASCII lowercase string (BTreeMap gives fast prefix range).
    en_unigrams: BTreeMap<String, Vec<UserWordEntry>>,
    /// User 2-gram context transitions keyed by `(hash_word(prev), hash_word(curr))`.
    bigrams: FastHashMap<(u64, u64), (String, String, DecayEntry)>,
    /// Decayed outgoing bigram mass `c_out(prev) = sum_{w'} c(prev, w')` keyed by `hash_word(prev)`.
    bigram_out: FastHashMap<u64, DecayEntry>,
    /// Deleted / demoted words keyed by `hash_word(word)`.
    tombstones: FastHashSet<u64>,
    tombstone_words: HashSet<String>,
    /// Unconfirmed last commit held for 1-turn rollback and deferred WAL append.
    pending_commit: Option<PendingCommit>,
    /// Confirmed WAL lines whose append has not yet succeeded (e.g. transient sharing
    /// Confirmed WAL lines not yet durably appended (queued by `confirm_last_commit` /
    /// `forget_word`, or re-queued after a failed append). Persisted in order by the next
    /// `WalJob` and subsumed by any snapshot.
    wal_backlog: Vec<String>,
    /// Set after a failed snapshot job so the next `take_wal_job` rebuilds a full snapshot.
    snapshot_needed: bool,
    wal_path: Option<PathBuf>,
    wal_ops: usize,
}

impl Drop for UserMemory {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

impl UserMemory {
    /// Fallible constructor validating `MemoryConfig` without panicking on external configs.
    pub fn try_in_memory(cfg: MemoryConfig) -> io::Result<Self> {
        cfg.validate()
            .map_err(|msg| io::Error::new(io::ErrorKind::InvalidInput, msg))?;
        Ok(Self {
            cfg,
            now_tick: 0,
            next_commit_id: 1,
            total_unigram_mass: DecayEntry {
                score: 0.0,
                last_tick: 0,
            },
            zh_unigrams: BTreeMap::new(),
            zh_initials: FastHashMap::default(),
            en_unigrams: BTreeMap::new(),
            bigrams: FastHashMap::default(),
            bigram_out: FastHashMap::default(),
            tombstones: FastHashSet::default(),
            tombstone_words: HashSet::new(),
            pending_commit: None,
            wal_backlog: Vec::new(),
            snapshot_needed: false,
            wal_path: None,
            wal_ops: 0,
        })
    }

    pub fn in_memory(cfg: MemoryConfig) -> Self {
        Self::try_in_memory(cfg).expect("invalid MemoryConfig")
    }

    /// Loads an existing WAL file (if present) and attaches it for future appends.
    /// A torn tail (final record without `\n`, e.g. power loss mid-append) is ignored
    /// and truncated so later appends never merge into it.
    pub fn open<P: AsRef<Path>>(path: P, cfg: MemoryConfig) -> io::Result<Self> {
        let mut mem = Self::try_in_memory(cfg)?;
        let p = path.as_ref().to_path_buf();
        if p.exists() {
            let complete_len = mem.replay_wal(&p)?;
            let file = OpenOptions::new().write(true).open(&p)?;
            if file.metadata()?.len() > complete_len {
                file.set_len(complete_len)?;
            }
        }
        mem.wal_path = Some(p);
        Ok(mem)
    }

    #[inline]
    pub fn now_tick(&self) -> u64 {
        self.now_tick
    }

    #[inline]
    pub fn has_zh_words(&self) -> bool {
        !self.zh_unigrams.is_empty()
    }

    #[inline]
    pub fn has_en_words(&self) -> bool {
        !self.en_unigrams.is_empty()
    }

    #[inline]
    pub fn has_tombstones(&self) -> bool {
        !self.tombstones.is_empty()
    }

    #[inline]
    pub fn zh_word_count(&self) -> usize {
        self.zh_unigrams.values().map(Vec::len).sum()
    }

    #[inline]
    pub fn en_word_count(&self) -> usize {
        self.en_unigrams.values().map(Vec::len).sum()
    }

    #[inline]
    pub fn bigram_count(&self) -> usize {
        self.bigrams.len()
    }

    #[inline]
    pub fn is_tombstoned_hash(&self, word_hash: u64) -> bool {
        !self.tombstones.is_empty() && self.tombstones.contains(&word_hash)
    }

    #[inline]
    pub fn is_tombstoned(&self, word: &str) -> bool {
        !self.tombstones.is_empty() && self.tombstones.contains(&hash_word(word))
    }

    /// Precomputes per-decode Dirichlet constants once so hot Viterbi/pruning loops avoid
    /// repeating `powf()` and `ln()` on every word edge.
    #[inline]
    pub(crate) fn eval_cache(&self) -> MemoryEvalCache {
        let n_total = self.total_unigram_mass();
        let m1 = self.cfg.unigram_prior;
        let ln_m1 = m1.ln();
        let ln_m1_plus_n = (m1 + n_total).ln();
        MemoryEvalCache {
            n_total,
            ln_m1,
            ln_m1_plus_n,
            ln_zero_r: ln_m1 - ln_m1_plus_n,
            m2: self.cfg.bigram_prior,
            bigram_weight: self.cfg.bigram_cache_weight,
            ln_bigram_weight: self.cfg.bigram_cache_weight.ln(),
        }
    }

    #[inline]
    pub(crate) fn adapt_unigram_ln_cached(
        &self,
        cache: &MemoryEvalCache,
        lm_score: f32,
        static_unigram_ln: f32,
        unigram_count: f32,
    ) -> f32 {
        if cache.n_total <= 0.0 {
            return lm_score;
        }
        // Use `base_ln = max(lm_score, static_unigram_ln)`:
        // - On static 2/3-gram hits (`lm_score > static_unigram_ln`), reduces algebraically
        //   to `(M1 * P_lm + c) / (M1 + N)` so rare words never double-count with a strong
        //   static bigram (e.g. `每 -> 枚`) and the posterior stays strictly `<= 1.0`.
        // - On backoffs / ungrammatical transitions (`lm_score <= static_unigram_ln`), keeps
        //   the marginal ratio `P_uni_post / P_static` so high-freq function chars (`的`)
        //   never hijack ungrammatical transitions.
        let ln_r = if unigram_count > 0.0 {
            let base_ln = lm_score.max(static_unigram_ln);
            log_add_exp(cache.ln_m1 + base_ln, unigram_count.ln())
                - base_ln
                - cache.ln_m1_plus_n
        } else {
            cache.ln_zero_r
        };
        (lm_score + ln_r).min(0.0)
    }

    /// Decayed outgoing user-bigram mass `c_out(prev) = sum_{w'} c(prev, w')` (`0.0` if none).
    /// Depends only on `prev`, so decoders compute it once per state, not per transition.
    #[inline]
    pub(crate) fn bigram_out_mass(&self, prev_hash: u64) -> f32 {
        if prev_hash == 0 {
            return 0.0;
        }
        self.bigram_out
            .get(&prev_hash)
            .map_or(0.0, |e| self.decayed(e.score, e.last_tick))
    }

    /// `c_out` must be `bigram_out_mass(prev_hash)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn adapt_transition_ln_cached(
        &self,
        cache: &MemoryEvalCache,
        lm_score: f32,
        static_unigram_ln: f32,
        unigram_count: f32,
        prev_hash: u64,
        c_out: f32,
        curr_hash: u64,
    ) -> (f32, f32) {
        let post_ln =
            self.adapt_unigram_ln_cached(cache, lm_score, static_unigram_ln, unigram_count);
        let unigram_delta = post_ln - lm_score;

        if c_out <= 0.0 {
            return (unigram_delta, 0.0);
        }
        let c_bg = if self.is_tombstoned_hash(curr_hash) {
            0.0
        } else {
            match self.bigrams.get(&(prev_hash, curr_hash)) {
                Some((_, _, e)) => self.decayed(e.score, e.last_tick),
                None => 0.0,
            }
        };
        let denom = cache.m2 + c_out;
        let stay_num = cache.m2 + (1.0 - cache.bigram_weight) * c_out;
        let final_ln = if c_bg > 0.0 {
            log_add_exp(stay_num.ln() + post_ln, cache.ln_bigram_weight + c_bg.ln()) - denom.ln()
        } else {
            post_ln + stay_num.ln() - denom.ln()
        };
        (unigram_delta, final_ln - post_ln)
    }

    #[inline]
    pub fn total_unigram_mass(&self) -> f32 {
        self.decayed(self.total_unigram_mass.score, self.total_unigram_mass.last_tick)
    }

    #[inline]
    fn decayed(&self, score: f32, last_tick: u64) -> f32 {
        let dt = self.now_tick.saturating_sub(last_tick) as f32;
        if dt <= 0.0 {
            score
        } else {
            score * 0.5f32.powf(dt / self.cfg.half_life_ticks)
        }
    }

    /// Evaluates Stage 1 (strictly normalized unigram marginal Dirichlet posterior):
    /// uses `base_ln = max(lm_score, static_unigram_ln)` so static 2/3-gram hits never
    /// double-count rare words while backoff/ungrammatical transitions preserve marginal ratio.
    #[inline]
    pub fn adapt_unigram_ln(&self, lm_score: f32, static_unigram_ln: f32, unigram_count: f32) -> f32 {
        let cache = self.eval_cache();
        self.adapt_unigram_ln_cached(&cache, lm_score, static_unigram_ln, unigram_count)
    }

    /// Evaluates the full two-stage Hierarchical Dirichlet Cache LM transition:
    /// 1. Unigram marginal adaptation: `ln P_post(w | h)`
    /// 2. Bounded interpolated conditional 2-gram cache:
    ///    `P_final(w | prev, h) = (1 - lambda2 * c_out / (M2 + c_out)) * P_post(w | h)
    ///                          + lambda2 * c(prev, w) / (M2 + c_out)`.
    ///
    /// Returns `(unigram_delta, bigram_delta)` such that
    /// `lm_score + unigram_delta + bigram_delta == ln P_final(w | prev, h)`.
    #[inline]
    pub fn adapt_transition_ln(
        &self,
        lm_score: f32,
        static_unigram_ln: f32,
        unigram_count: f32,
        prev_word: &str,
        curr_word: &str,
    ) -> (f32, f32) {
        let cache = self.eval_cache();
        let prev_h = if prev_word.is_empty() {
            0
        } else {
            hash_word(prev_word)
        };
        self.adapt_transition_ln_cached(
            &cache,
            lm_score,
            static_unigram_ln,
            unigram_count,
            prev_h,
            self.bigram_out_mass(prev_h),
            hash_word(curr_word),
        )
    }

    /// Returns `true` if any stored Chinese user word starts with `prefix` syllables.
    /// Enables O(log U) prefix pruning during lattice traversal with zero heap allocation.
    pub fn has_zh_prefix(&self, prefix: &[SyllableId]) -> bool {
        if self.zh_unigrams.is_empty() {
            return false;
        }
        self.zh_unigrams
            .range::<[SyllableId], _>((Bound::Included(prefix), Bound::Unbounded))
            .next()
            .is_some_and(|(k, _)| k.starts_with(prefix))
    }

    /// Returns `(word, decayed_count)` for all Chinese user entries matching exact `syllables`.
    pub fn lookup_zh_exact(&self, syllables: &[SyllableId]) -> Vec<(&str, f32)> {
        let Some(entries) = self.zh_unigrams.get(syllables) else {
            return Vec::new();
        };
        let threshold = self.cfg.prune_threshold;
        let mut out: Vec<(&str, f32)> = entries
            .iter()
            .filter(|e| !self.is_tombstoned(&e.word))
            .map(|e| (e.word.as_str(), self.decayed(e.score, e.last_tick)))
            .filter(|(_, c)| *c >= threshold)
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Returns decayed user count `c(syllables, word)` (or `0.0` if absent/tombstoned).
    /// Called for every lattice edge, so it looks up the (usually missing) entry first;
    /// tombstoned words never keep entries (`apply_forget` removes them, bumps clear it).
    pub fn zh_unigram_count(&self, syllables: &[SyllableId], word: &str) -> f32 {
        let Some(entries) = self.zh_unigrams.get(syllables) else {
            return 0.0;
        };
        for e in entries {
            if e.word == word {
                debug_assert!(!self.is_tombstoned(word));
                return self.decayed(e.score, e.last_tick);
            }
        }
        0.0
    }

    /// Looks up user-learned Chinese words matching packed initials `key`.
    pub fn lookup_zh_initials(&self, key: u64) -> Vec<(&str, &[SyllableId], f32)> {
        let Some(refs) = self.zh_initials.get(&key) else {
            return Vec::new();
        };
        let threshold = self.cfg.prune_threshold;
        let mut out = Vec::new();
        for (syls, word) in refs {
            let count = self.zh_unigram_count(syls, word);
            if count >= threshold {
                out.push((word.as_str(), syls.as_slice(), count));
            }
        }
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out
    }

    /// Exact English user lookup (case-insensitive key), returning `(word, decayed_count)`.
    pub fn lookup_en_exact(&self, ascii_lower: &str) -> Vec<(&str, f32)> {
        let Some(entries) = self.en_unigrams.get(ascii_lower) else {
            return Vec::new();
        };
        let threshold = self.cfg.prune_threshold;
        let mut out: Vec<(&str, f32)> = entries
            .iter()
            .filter(|e| !self.is_tombstoned(&e.word))
            .map(|e| (e.word.as_str(), self.decayed(e.score, e.last_tick)))
            .filter(|(_, c)| *c >= threshold)
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Prefix English user lookup (excluding exact matches), returning `(word, decayed_count)`.
    pub fn lookup_en_prefix(&self, prefix_lower: &str, limit: usize) -> Vec<(&str, f32)> {
        let threshold = self.cfg.prune_threshold;
        let mut out = Vec::new();
        for (k, entries) in self
            .en_unigrams
            .range::<str, _>((Bound::Included(prefix_lower), Bound::Unbounded))
        {
            if !k.starts_with(prefix_lower) {
                break;
            }
            if k == prefix_lower {
                continue;
            }
            for e in entries {
                if self.is_tombstoned(&e.word) {
                    continue;
                }
                let count = self.decayed(e.score, e.last_tick);
                if count >= threshold {
                    out.push((e.word.as_str(), count));
                }
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out.truncate(limit);
        out
    }

    /// Returns decayed user count `c(word)` for an English entry (or `0.0` if absent/tombstoned).
    pub fn en_unigram_count(&self, word: &str) -> f32 {
        if self.en_unigrams.is_empty() || self.is_tombstoned(word) {
            return 0.0;
        }
        let entries = if word.len() <= 32 && word.is_ascii() {
            let mut buf = [0u8; 32];
            for (dst, &b) in buf.iter_mut().zip(word.as_bytes()) {
                *dst = b.to_ascii_lowercase();
            }
            let lower = std::str::from_utf8(&buf[..word.len()]).expect("ascii");
            self.en_unigrams.get(lower)
        } else {
            let lower = word.to_ascii_lowercase();
            self.en_unigrams.get(&lower)
        };
        let Some(entries) = entries else {
            return 0.0;
        };
        for e in entries {
            if e.word == word {
                return self.decayed(e.score, e.last_tick);
            }
        }
        0.0
    }

    /// Returns decayed `(c(prev, curr), c_out(prev))` for conditional 2-gram evaluation.
    /// If `curr_word` is tombstoned, `c(prev, curr)` is `0.0` while `c_out(prev)` reflects
    /// the surviving outgoing transitions of `prev_word`.
    #[inline]
    pub fn bigram_count_and_out(&self, prev_word: &str, curr_word: &str) -> (f32, f32) {
        let prev_h = hash_word(prev_word);
        let c_out = match self.bigram_out.get(&prev_h) {
            Some(e) => self.decayed(e.score, e.last_tick),
            None => return (0.0, 0.0),
        };
        if self.is_tombstoned(curr_word) {
            return (0.0, c_out);
        }
        let c_bg = match self.bigrams.get(&(prev_h, hash_word(curr_word))) {
            Some((_, _, e)) => self.decayed(e.score, e.last_tick),
            None => 0.0,
        };
        (c_bg, c_out)
    }

    /// Returns decayed user 2-gram count `c(prev, curr)` (or `0.0` if absent/tombstoned).
    #[inline]
    pub fn bigram_count_for(&self, prev_word: &str, curr_word: &str) -> f32 {
        self.bigram_count_and_out(prev_word, curr_word).0
    }

    /// Learns from a finalized commit consisting of one or more segments.
    ///
    /// - Updates `UserUnigram` for each segment (`delta = 1.0`).
    /// - Updates `UserBigram` for each adjacent pair `(prev, curr)`.
    /// - If `auto_create_compound` is true and there are 2+ Chinese segments
    ///   whose combined length is `2..=8` chars, creates/reinforces the compound
    ///   word with a conservative weight (`0.7`) to avoid single-use pollution.
    ///
    /// In-memory tables update immediately so the next keystroke sees the learned word,
    /// while the WAL write is deferred until `confirm_last_commit()` / next mutation / drop
    /// so `undo_last_commit()` can roll back the turn bit-for-bit with zero WAL pollution.
    /// Returns the monotonic `commit_id` for this turn (usable with `undo_commit`),
    /// or `None` if `segments` contains no non-empty words.
    pub fn learn_commit(
        &mut self,
        prev_context: Option<&str>,
        segments: &[LearnedSegment],
        auto_create_compound: bool,
    ) -> Option<u64> {
        if !segments.iter().any(|s| !s.word.is_empty()) {
            return None;
        }
        self.confirm_last_commit();

        let commit_id = self.next_commit_id;
        self.next_commit_id += 1;
        let prev_tick = self.now_tick;
        let prev_total_mass = self.total_unigram_mass;
        self.now_tick += 1;
        let tick = self.now_tick;
        let mut pending = PendingCommit {
            id: commit_id,
            prev_tick,
            prev_total_mass,
            zh_prev: Vec::new(),
            en_prev: Vec::new(),
            bigram_prev: Vec::new(),
            bigram_out_prev: Vec::new(),
            restored_tombstones: Vec::new(),
            wal_lines: Vec::new(),
        };

        let mut prev_text: Option<&str> = prev_context.filter(|s| !s.is_empty());
        for seg in segments {
            if seg.word.is_empty() {
                continue;
            }
            let cleared_tombstone = self.clear_tombstone(&seg.word);
            if cleared_tombstone && !pending.restored_tombstones.iter().any(|w| w == &seg.word) {
                pending.restored_tombstones.push(seg.word.clone());
            }
            match seg.lang {
                Lang::Zh if !seg.syllables.is_empty() => {
                    Self::record_zh_prior(&self.zh_unigrams, &mut pending.zh_prev, &seg.syllables, &seg.word);
                    self.bump_zh(&seg.syllables, &seg.word, 1.0, tick);
                    pending.wal_lines.push(format!(
                        "U\t{tick}\tZ\t{}\t{}\t1.0",
                        join_syllables(&seg.syllables),
                        escape_tsv(&seg.word)
                    ));
                }
                Lang::En => {
                    Self::record_en_prior(&self.en_unigrams, &mut pending.en_prev, &seg.word);
                    self.bump_en(&seg.word, 1.0, tick);
                    pending.wal_lines.push(format!(
                        "U\t{tick}\tE\t{}\t{}\t1.0",
                        escape_tsv(&seg.word.to_ascii_lowercase()),
                        escape_tsv(&seg.word)
                    ));
                }
                Lang::Zh => {
                    if cleared_tombstone {
                        pending
                            .wal_lines
                            .push(format!("C\t{tick}\t{}", escape_tsv(&seg.word)));
                    }
                }
            }

            if let Some(prev) = prev_text {
                Self::record_bigram_prior(&self.bigrams, &mut pending.bigram_prev, prev, &seg.word);
                Self::record_bigram_out_prior(&self.bigram_out, &mut pending.bigram_out_prev, prev);
                self.bump_bigram(prev, &seg.word, 1.0, tick);
                pending.wal_lines.push(format!(
                    "B\t{tick}\t{}\t{}\t1.0",
                    escape_tsv(prev),
                    escape_tsv(&seg.word)
                ));
            }
            prev_text = Some(&seg.word);
        }

        // Auto compound word creation when all segments are Chinese and total <= 8 chars.
        if auto_create_compound
            && segments.len() >= 2
            && segments
                .iter()
                .all(|s| s.lang == Lang::Zh && !s.syllables.is_empty())
        {
            let total_syls: usize = segments.iter().map(|s| s.syllables.len()).sum();
            if (2..=8).contains(&total_syls) {
                let mut joined_word = String::new();
                let mut joined_syls = Vec::with_capacity(total_syls);
                for s in segments {
                    joined_word.push_str(&s.word);
                    joined_syls.extend_from_slice(&s.syllables);
                }
                if joined_word.chars().count() == total_syls {
                    if self.clear_tombstone(&joined_word)
                        && !pending.restored_tombstones.iter().any(|w| w == &joined_word)
                    {
                        pending.restored_tombstones.push(joined_word.clone());
                    }
                    Self::record_zh_prior(
                        &self.zh_unigrams,
                        &mut pending.zh_prev,
                        &joined_syls,
                        &joined_word,
                    );
                    self.bump_zh(&joined_syls, &joined_word, 0.7, tick);
                    pending.wal_lines.push(format!(
                        "U\t{tick}\tZ\t{}\t{}\t0.7",
                        join_syllables(&joined_syls),
                        escape_tsv(&joined_word)
                    ));
                }
            }
        }

        self.pending_commit = Some(pending);
        Some(commit_id)
    }

    /// Synchronously persists everything confirmed so far (for single-threaded owners such
    /// as the CLI, tests, shutdown and `Drop`). Concurrent hosts should instead run
    /// `take_wal_job` under their lock and `WalJob::execute` outside it.
    /// On failure the job is re-queued, so no confirmed commit is lost.
    pub fn flush(&mut self) -> io::Result<()> {
        self.confirm_last_commit();
        let Some(job) = self.take_wal_job() else {
            return Ok(());
        };
        if let Err(e) = job.execute() {
            self.restore_wal_job(job);
            return Err(e);
        }
        Ok(())
    }

    /// Closes the rollback window of the most recent `learn_commit`, queueing its WAL lines
    /// for persistence. Performs no I/O.
    pub fn confirm_last_commit(&mut self) {
        let Some(pending) = self.pending_commit.take() else {
            return;
        };
        if self.wal_path.is_some() {
            self.wal_backlog.extend(pending.wal_lines);
        }
    }

    /// Hands out the next persistence step without performing I/O: a full snapshot once
    /// queued lines would reach `compact_after_ops` (or after a failed snapshot) and no
    /// commit is awaiting rollback (a snapshot must not contain undoable state), otherwise
    /// an append of all queued lines. With nothing queued it never rewrites the file, so
    /// read-only owners (e.g. `mei-cli trace --wal`) leave a shared WAL untouched.
    /// Callers execute the job and pass it back to `restore_wal_job` on failure.
    pub fn take_wal_job(&mut self) -> Option<WalJob> {
        let path = self.wal_path.clone()?;
        if self.pending_commit.is_none()
            && (self.snapshot_needed
                || (!self.wal_backlog.is_empty()
                    && self.wal_ops + self.wal_backlog.len() >= self.cfg.compact_after_ops))
        {
            let text = self.snapshot_text();
            self.prune_decayed();
            self.wal_backlog.clear();
            self.wal_ops = 0;
            self.snapshot_needed = false;
            return Some(WalJob {
                path,
                kind: WalJobKind::Snapshot(text),
            });
        }
        if self.wal_backlog.is_empty() {
            return None;
        }
        let lines = std::mem::take(&mut self.wal_backlog);
        self.wal_ops += lines.len();
        Some(WalJob {
            path,
            kind: WalJobKind::Append(lines),
        })
    }

    /// Re-queues a job whose `execute` failed: appended lines go back in front of newer
    /// ones; a failed snapshot is rebuilt from current state by the next `take_wal_job`.
    pub fn restore_wal_job(&mut self, job: WalJob) {
        match job.kind {
            WalJobKind::Append(mut lines) => {
                self.wal_ops -= lines.len();
                lines.append(&mut self.wal_backlog);
                self.wal_backlog = lines;
            }
            WalJobKind::Snapshot(_) => self.snapshot_needed = true,
        }
    }

    /// Reverts the pending `learn_commit` bit-for-bit ONLY if its `commit_id` matches,
    /// preventing concurrent sessions from accidentally rolling back another window's commit.
    pub fn undo_commit(&mut self, commit_id: u64) -> bool {
        if !self.pending_commit.as_ref().is_some_and(|p| p.id == commit_id) {
            return false;
        }
        let Some(pending) = self.pending_commit.take() else {
            return false;
        };
        self.now_tick = pending.prev_tick;
        self.total_unigram_mass = pending.prev_total_mass;

        for (syls, word, prior) in pending.zh_prev {
            match prior {
                Some(prev) => {
                    if let Some(entries) = self.zh_unigrams.get_mut(&syls)
                        && let Some(e) = entries.iter_mut().find(|e| e.word == word)
                    {
                        e.score = prev.score;
                        e.last_tick = prev.last_tick;
                    }
                }
                None => {
                    if let Some(entries) = self.zh_unigrams.get_mut(&syls) {
                        entries.retain(|e| e.word != word);
                        if entries.is_empty() {
                            self.zh_unigrams.remove(&syls);
                        }
                    }
                    if (2..=8).contains(&syls.len())
                        && let Some(init_key) = pack_syllable_initials(&syls)
                        && let Some(refs) = self.zh_initials.get_mut(&init_key)
                    {
                        refs.retain(|(s, w)| !(s == &syls && w == &word));
                        if refs.is_empty() {
                            self.zh_initials.remove(&init_key);
                        }
                    }
                }
            }
        }

        for (lower, word, prior) in pending.en_prev {
            match prior {
                Some(prev) => {
                    if let Some(entries) = self.en_unigrams.get_mut(&lower)
                        && let Some(e) = entries.iter_mut().find(|e| e.word == word)
                    {
                        e.score = prev.score;
                        e.last_tick = prev.last_tick;
                    }
                }
                None => {
                    if let Some(entries) = self.en_unigrams.get_mut(&lower) {
                        entries.retain(|e| e.word != word);
                        if entries.is_empty() {
                            self.en_unigrams.remove(&lower);
                        }
                    }
                }
            }
        }

        for (prev, curr, prior) in pending.bigram_prev {
            let key = (hash_word(&prev), hash_word(&curr));
            match prior {
                Some(prev_entry) => {
                    if let Some((_, _, entry)) = self.bigrams.get_mut(&key) {
                        *entry = prev_entry;
                    }
                }
                None => {
                    self.bigrams.remove(&key);
                }
            }
        }

        for (prev_h, prior) in pending.bigram_out_prev {
            match prior {
                Some(prev_entry) => {
                    self.bigram_out.insert(prev_h, prev_entry);
                }
                None => {
                    self.bigram_out.remove(&prev_h);
                }
            }
        }

        for word in pending.restored_tombstones {
            self.tombstones.insert(hash_word(&word));
            self.tombstone_words.insert(word);
        }

        true
    }

    /// Reverts the single most recent unconfirmed `learn_commit` bit-for-bit.
    pub fn undo_last_commit(&mut self) -> bool {
        let Some(id) = self.pending_commit.as_ref().map(|p| p.id) else {
            return false;
        };
        self.undo_commit(id)
    }

    fn record_zh_prior(
        zh_unigrams: &BTreeMap<Vec<SyllableId>, Vec<UserWordEntry>>,
        zh_prev: &mut Vec<(Vec<SyllableId>, String, Option<DecayEntry>)>,
        syllables: &[SyllableId],
        word: &str,
    ) {
        if zh_prev.iter().any(|(s, w, _)| s.as_slice() == syllables && w == word) {
            return;
        }
        let prior = zh_unigrams
            .get(syllables)
            .and_then(|es| es.iter().find(|e| e.word == word))
            .map(|e| DecayEntry {
                score: e.score,
                last_tick: e.last_tick,
            });
        zh_prev.push((syllables.to_vec(), word.to_owned(), prior));
    }

    fn record_en_prior(
        en_unigrams: &BTreeMap<String, Vec<UserWordEntry>>,
        en_prev: &mut Vec<(String, String, Option<DecayEntry>)>,
        word: &str,
    ) {
        let lower = word.to_ascii_lowercase();
        if en_prev.iter().any(|(l, w, _)| l == &lower && w == word) {
            return;
        }
        let prior = en_unigrams
            .get(&lower)
            .and_then(|es| es.iter().find(|e| e.word == word))
            .map(|e| DecayEntry {
                score: e.score,
                last_tick: e.last_tick,
            });
        en_prev.push((lower, word.to_owned(), prior));
    }

    fn record_bigram_prior(
        bigrams: &FastHashMap<(u64, u64), (String, String, DecayEntry)>,
        bigram_prev: &mut Vec<(String, String, Option<DecayEntry>)>,
        prev: &str,
        curr: &str,
    ) {
        if bigram_prev.iter().any(|(p, c, _)| p == prev && c == curr) {
            return;
        }
        let key = (hash_word(prev), hash_word(curr));
        let prior = bigrams.get(&key).map(|(_, _, e)| *e);
        bigram_prev.push((prev.to_owned(), curr.to_owned(), prior));
    }

    fn record_bigram_out_prior(
        bigram_out: &FastHashMap<u64, DecayEntry>,
        bigram_out_prev: &mut Vec<(u64, Option<DecayEntry>)>,
        prev: &str,
    ) {
        let prev_h = hash_word(prev);
        if bigram_out_prev.iter().any(|(h, _)| *h == prev_h) {
            return;
        }
        let prior = bigram_out.get(&prev_h).copied();
        bigram_out_prev.push((prev_h, prior));
    }

    /// Deletes a word from user memory and adds a tombstone so static-dict bad
    /// candidates are also demoted/hidden until the user explicitly chooses them again.
    pub fn forget_word(&mut self, word: &str) {
        if word.is_empty() {
            return;
        }
        self.confirm_last_commit();
        self.now_tick += 1;
        let tick = self.now_tick;
        self.apply_forget(word);
        if self.wal_path.is_some() {
            self.wal_backlog.push(format!("D\t{tick}\t{}", escape_tsv(word)));
        }
    }

    /// Shared state transition for both online `forget_word` and WAL replay `"D"`.
    fn apply_forget(&mut self, word: &str) {
        let h = hash_word(word);
        self.tombstones.insert(h);
        self.tombstone_words.insert(word.to_string());

        for entries in self.zh_unigrams.values_mut() {
            entries.retain(|e| e.word != word);
        }
        self.zh_unigrams.retain(|_, v| !v.is_empty());
        for refs in self.zh_initials.values_mut() {
            refs.retain(|(_, w)| w != word);
        }
        self.zh_initials.retain(|_, v| !v.is_empty());

        let lower = word.to_ascii_lowercase();
        if let Some(entries) = self.en_unigrams.get_mut(&lower) {
            entries.retain(|e| e.word != word);
            if entries.is_empty() {
                self.en_unigrams.remove(&lower);
            }
        }
        self.bigrams.retain(|&(h1, h2), _| h1 != h && h2 != h);
        self.recompute_totals();
    }

    /// Recomputes `total_unigram_mass` and `bigram_out` from surviving entries at `now_tick`
    /// so normalization invariants (`sum c(w) == N_total`, `sum c(p, w) == c_out(p)`) stay exact.
    fn recompute_totals(&mut self) {
        let now = self.now_tick;
        let half_life = self.cfg.half_life_ticks;
        let decay = |score: f32, last_tick: u64| -> f32 {
            let dt = now.saturating_sub(last_tick) as f32;
            if dt <= 0.0 {
                score
            } else {
                score * 0.5f32.powf(dt / half_life)
            }
        };

        let mut total_mass = 0.0f32;
        for entries in self.zh_unigrams.values() {
            for e in entries {
                total_mass += decay(e.score, e.last_tick);
            }
        }
        for entries in self.en_unigrams.values() {
            for e in entries {
                total_mass += decay(e.score, e.last_tick);
            }
        }
        self.total_unigram_mass = DecayEntry {
            score: total_mass,
            last_tick: now,
        };

        self.bigram_out.clear();
        for (&(prev_h, _), (_, _, e)) in &self.bigrams {
            let eff = decay(e.score, e.last_tick);
            let out = self.bigram_out.entry(prev_h).or_insert(DecayEntry {
                score: 0.0,
                last_tick: now,
            });
            out.score += eff;
        }
    }

    fn clear_tombstone(&mut self, word: &str) -> bool {
        let h = hash_word(word);
        if self.tombstones.remove(&h) {
            self.tombstone_words.remove(word);
            true
        } else {
            false
        }
    }

    fn bump_decay_entry(entry: &mut DecayEntry, delta: f32, tick: u64, half_life: f32) {
        if tick >= entry.last_tick {
            let dt = (tick - entry.last_tick) as f32;
            let eff = if dt <= 0.0 {
                entry.score
            } else {
                entry.score * 0.5f32.powf(dt / half_life)
            };
            entry.score = eff + delta;
            entry.last_tick = tick;
        } else {
            let dt = (entry.last_tick - tick) as f32;
            entry.score += delta * 0.5f32.powf(dt / half_life);
        }
    }

    fn bump_zh(&mut self, syllables: &[SyllableId], word: &str, delta: f32, tick: u64) {
        let half_life = self.cfg.half_life_ticks;
        Self::bump_decay_entry(&mut self.total_unigram_mass, delta, tick, half_life);

        let entries = self.zh_unigrams.entry(syllables.to_vec()).or_default();
        if let Some(existing) = entries.iter_mut().find(|e| e.word == word) {
            let mut d = DecayEntry {
                score: existing.score,
                last_tick: existing.last_tick,
            };
            Self::bump_decay_entry(&mut d, delta, tick, half_life);
            existing.score = d.score;
            existing.last_tick = d.last_tick;
            return;
        }
        entries.push(UserWordEntry {
            word: word.to_string(),
            score: delta,
            last_tick: tick,
        });
        if (2..=8).contains(&syllables.len())
            && let Some(init_key) = pack_syllable_initials(syllables)
        {
            let list = self.zh_initials.entry(init_key).or_default();
            if !list.iter().any(|(s, w)| s == syllables && w == word) {
                list.push((syllables.to_vec(), word.to_string()));
            }
        }
    }

    fn bump_en(&mut self, word: &str, delta: f32, tick: u64) {
        let half_life = self.cfg.half_life_ticks;
        Self::bump_decay_entry(&mut self.total_unigram_mass, delta, tick, half_life);

        let lower = word.to_ascii_lowercase();
        let entries = self.en_unigrams.entry(lower).or_default();
        if let Some(existing) = entries.iter_mut().find(|e| e.word == word) {
            let mut d = DecayEntry {
                score: existing.score,
                last_tick: existing.last_tick,
            };
            Self::bump_decay_entry(&mut d, delta, tick, half_life);
            existing.score = d.score;
            existing.last_tick = d.last_tick;
            return;
        }
        entries.push(UserWordEntry {
            word: word.to_string(),
            score: delta,
            last_tick: tick,
        });
    }

    fn bump_bigram(&mut self, prev: &str, curr: &str, delta: f32, tick: u64) {
        let prev_h = hash_word(prev);
        let key = (prev_h, hash_word(curr));
        let half_life = self.cfg.half_life_ticks;
        if let Some(out) = self.bigram_out.get_mut(&prev_h) {
            Self::bump_decay_entry(out, delta, tick, half_life);
        } else {
            self.bigram_out.insert(
                prev_h,
                DecayEntry {
                    score: delta,
                    last_tick: tick,
                },
            );
        }

        if let Some((_, _, entry)) = self.bigrams.get_mut(&key) {
            Self::bump_decay_entry(entry, delta, tick, half_life);
            return;
        }
        self.bigrams.insert(
            key,
            (
                prev.to_string(),
                curr.to_string(),
                DecayEntry {
                    score: delta,
                    last_tick: tick,
                },
            ),
        );
    }

    /// Serializes the current decayed state as a self-contained WAL snapshot (no I/O).
    fn snapshot_text(&self) -> String {
        use std::fmt::Write as _;
        let now = self.now_tick;
        let threshold = self.cfg.prune_threshold;
        let mut out = String::new();
        let _ = writeln!(out, "S\t{now}");
        for (syls, entries) in &self.zh_unigrams {
            let mut py_cache: Option<String> = None;
            for e in entries {
                let eff = self.decayed(e.score, e.last_tick);
                if eff >= threshold && !self.is_tombstoned(&e.word) {
                    let py = py_cache.get_or_insert_with(|| join_syllables(syls));
                    let _ = writeln!(out, "U\t{now}\tZ\t{py}\t{}\t{eff:.4}", escape_tsv(&e.word));
                }
            }
        }
        for (key, entries) in &self.en_unigrams {
            for e in entries {
                let eff = self.decayed(e.score, e.last_tick);
                if eff >= threshold && !self.is_tombstoned(&e.word) {
                    let _ = writeln!(
                        out,
                        "U\t{now}\tE\t{}\t{}\t{eff:.4}",
                        escape_tsv(key),
                        escape_tsv(&e.word)
                    );
                }
            }
        }
        for (&(h1, h2), (prev, curr, e)) in &self.bigrams {
            let eff = self.decayed(e.score, e.last_tick);
            if eff >= threshold && !self.tombstones.contains(&h1) && !self.tombstones.contains(&h2)
            {
                let _ = writeln!(
                    out,
                    "B\t{now}\t{}\t{}\t{eff:.4}",
                    escape_tsv(prev),
                    escape_tsv(curr)
                );
            }
        }
        for word in &self.tombstone_words {
            let _ = writeln!(out, "D\t{now}\t{}", escape_tsv(word));
        }
        out
    }

    /// Applies decay up to `now_tick` and drops entries below `prune_threshold` or
    /// tombstoned, matching exactly what `snapshot_text` serializes.
    fn prune_decayed(&mut self) {
        let now = self.now_tick;
        let threshold = self.cfg.prune_threshold;
        let half_life = self.cfg.half_life_ticks;
        let decay = |score: f32, last_tick: u64| -> f32 {
            let dt = now.saturating_sub(last_tick) as f32;
            if dt <= 0.0 {
                score
            } else {
                score * 0.5f32.powf(dt / half_life)
            }
        };
        let tombstones = &self.tombstones;
        for entries in self.zh_unigrams.values_mut() {
            for e in entries.iter_mut() {
                e.score = decay(e.score, e.last_tick);
                e.last_tick = now;
            }
            entries.retain(|e| e.score >= threshold && !tombstones.contains(&hash_word(&e.word)));
        }
        self.zh_unigrams.retain(|_, v| !v.is_empty());
        let zh_ref = &self.zh_unigrams;
        for refs in self.zh_initials.values_mut() {
            refs.retain(|(s, w)| {
                zh_ref
                    .get(s)
                    .is_some_and(|es| es.iter().any(|e| &e.word == w))
            });
        }
        self.zh_initials.retain(|_, v| !v.is_empty());

        for entries in self.en_unigrams.values_mut() {
            for e in entries.iter_mut() {
                e.score = decay(e.score, e.last_tick);
                e.last_tick = now;
            }
            entries.retain(|e| e.score >= threshold && !tombstones.contains(&hash_word(&e.word)));
        }
        self.en_unigrams.retain(|_, v| !v.is_empty());

        self.bigrams.retain(|&(h1, h2), (_, _, e)| {
            e.score = decay(e.score, e.last_tick);
            e.last_tick = now;
            e.score >= threshold && !tombstones.contains(&h1) && !tombstones.contains(&h2)
        });
        self.recompute_totals();
    }

    /// Synchronously prunes decayed entries and rewrites the WAL as a compact snapshot.
    /// The disk replacement completes before in-memory tables or `pending_commit` are
    /// mutated, so I/O failure never loses the latest unconfirmed commit.
    pub fn compact(&mut self) -> io::Result<()> {
        if let Some(path) = self.wal_path.clone() {
            WalJob {
                path,
                kind: WalJobKind::Snapshot(self.snapshot_text()),
            }
            .execute()?;
        }
        self.prune_decayed();
        self.pending_commit = None;
        self.wal_backlog.clear();
        self.snapshot_needed = false;
        self.wal_ops = 0;
        Ok(())
    }

    /// Replays all complete (`\n`-terminated) records and returns their total byte length.
    /// A final record without `\n` is a torn append and is skipped: e.g. `D\t5\t输入法`
    /// cut to `D\t5\t输入` would otherwise tombstone a different word.
    fn replay_wal(&mut self, path: &Path) -> io::Result<u64> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut buf = Vec::new();
        let mut snapshot_tick: Option<u64> = None;
        let mut complete_len = 0u64;
        loop {
            buf.clear();
            let n = reader.read_until(b'\n', &mut buf)?;
            if n == 0 || buf.last() != Some(&b'\n') {
                break;
            }
            complete_len += n as u64;
            while matches!(buf.last(), Some(b'\n' | b'\r')) {
                buf.pop();
            }
            if buf.is_empty() {
                continue;
            }
            let Ok(line) = std::str::from_utf8(&buf) else {
                continue;
            };
            let parts: Vec<&str> = line.split('\t').collect();
            match parts.as_slice() {
                ["S", tick_s] => {
                    if let Ok(t) = tick_s.parse::<u64>() {
                        self.now_tick = self.now_tick.max(t);
                        snapshot_tick = Some(snapshot_tick.map_or(t, |st| st.max(t)));
                    }
                }
                ["U", tick_s, "Z", py, word, delta_s] => {
                    if let (Ok(tick), Some(syls), Ok(delta)) = (
                        tick_s.parse::<u64>(),
                        parse_pinyin_sequence(py),
                        delta_s.parse::<f32>(),
                    ) && delta.is_finite()
                        && delta > 0.0
                    {
                        let word = unescape_tsv(word);
                        if !word.is_empty() {
                            self.now_tick = self.now_tick.max(tick);
                            self.clear_tombstone(&word);
                            self.bump_zh(&syls, &word, delta, tick);
                            if snapshot_tick.is_none_or(|st| tick > st) {
                                self.wal_ops += 1;
                            }
                        }
                    }
                }
                ["U", tick_s, "E", _key, word, delta_s] => {
                    if let (Ok(tick), Ok(delta)) = (tick_s.parse::<u64>(), delta_s.parse::<f32>())
                        && delta.is_finite()
                        && delta > 0.0
                    {
                        let word = unescape_tsv(word);
                        if !word.is_empty() {
                            self.now_tick = self.now_tick.max(tick);
                            self.clear_tombstone(&word);
                            self.bump_en(&word, delta, tick);
                            if snapshot_tick.is_none_or(|st| tick > st) {
                                self.wal_ops += 1;
                            }
                        }
                    }
                }
                ["B", tick_s, prev, curr, delta_s] => {
                    if let (Ok(tick), Ok(delta)) = (tick_s.parse::<u64>(), delta_s.parse::<f32>())
                        && delta.is_finite()
                        && delta > 0.0
                    {
                        let prev = unescape_tsv(prev);
                        let curr = unescape_tsv(curr);
                        if !prev.is_empty() && !curr.is_empty() {
                            self.now_tick = self.now_tick.max(tick);
                            self.bump_bigram(&prev, &curr, delta, tick);
                            if snapshot_tick.is_none_or(|st| tick > st) {
                                self.wal_ops += 1;
                            }
                        }
                    }
                }
                ["D", tick_s, word] => {
                    if let Ok(tick) = tick_s.parse::<u64>() {
                        let word = unescape_tsv(word);
                        if !word.is_empty() {
                            self.now_tick = self.now_tick.max(tick);
                            self.apply_forget(&word);
                            if snapshot_tick.is_none_or(|st| tick > st) {
                                self.wal_ops += 1;
                            }
                        }
                    }
                }
                ["C", tick_s, word] => {
                    if let Ok(tick) = tick_s.parse::<u64>() {
                        let word = unescape_tsv(word);
                        if !word.is_empty() {
                            self.now_tick = self.now_tick.max(tick);
                            self.clear_tombstone(&word);
                            if snapshot_tick.is_none_or(|st| tick > st) {
                                self.wal_ops += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        self.recompute_totals();
        Ok(complete_len)
    }
}

/// One persistence step handed out by `UserMemory::take_wal_job`. Owns its data, so
/// `execute` runs without access to (or any lock on) the originating `UserMemory`.
pub struct WalJob {
    path: PathBuf,
    kind: WalJobKind,
}

enum WalJobKind {
    /// Complete records appended to the WAL.
    Append(Vec<String>),
    /// Full snapshot atomically replacing the WAL.
    Snapshot(String),
}

impl WalJob {
    /// Performs the file I/O. Appends are written as `\n`-terminated records in one write
    /// and truncated back on failure so a torn record never precedes the retry; snapshots
    /// go through temp file + `sync_all` + rename.
    pub fn execute(&self) -> io::Result<()> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        match &self.kind {
            WalJobKind::Append(lines) => {
                let total_len: usize = lines.iter().map(|l| l.len() + 1).sum();
                let mut payload = String::with_capacity(total_len);
                for line in lines {
                    payload.push_str(line);
                    payload.push('\n');
                }
                let mut file = OpenOptions::new().create(true).append(true).open(&self.path)?;
                let start_len = file.metadata()?.len();
                if let Err(e) = file.write_all(payload.as_bytes()) {
                    let _ = file.set_len(start_len);
                    return Err(e);
                }
                Ok(())
            }
            WalJobKind::Snapshot(text) => {
                static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
                let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
                let mut tmp_name = self
                    .path
                    .file_name()
                    .map(OsStr::to_os_string)
                    .unwrap_or_else(|| OsString::from("user.wal"));
                tmp_name.push(format!(".{}.{seq}.tmp", std::process::id()));
                let tmp_path = self.path.with_file_name(tmp_name);
                let write_result = (|| -> io::Result<()> {
                    let mut file = File::create(&tmp_path)?;
                    file.write_all(text.as_bytes())?;
                    file.sync_all()
                })();
                if let Err(e) = write_result.and_then(|()| std::fs::rename(&tmp_path, &self.path)) {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(e);
                }
                Ok(())
            }
        }
    }
}

fn join_syllables(syls: &[SyllableId]) -> String {
    let mut s = String::with_capacity(syls.len() * 5);
    for (i, syl) in syls.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(syl.as_str());
    }
    s
}

fn escape_tsv(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn unescape_tsv(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syllable::parse_pinyin_sequence;

    #[test]
    fn logical_clock_decay_and_auto_compound_work() {
        let mut mem = UserMemory::in_memory(MemoryConfig {
            half_life_ticks: 10.0,
            ..Default::default()
        });
        let s1 = parse_pinyin_sequence("shui shan").unwrap();
        let s2 = parse_pinyin_sequence("shu ru fa").unwrap();
        mem.learn_commit(
            None,
            &[
                LearnedSegment { word: "水杉".into(), lang: Lang::Zh, syllables: s1.clone() },
                LearnedSegment { word: "输入法".into(), lang: Lang::Zh, syllables: s2.clone() },
            ],
            true,
        );

        let full_syls = parse_pinyin_sequence("shui shan shu ru fa").unwrap();
        let c_initial = mem.zh_unigram_count(&full_syls, "水杉输入法");
        assert!(c_initial > 0.5, "auto-created compound must record count");
        assert!(mem.bigram_count_for("水杉", "输入法") > 0.5);

        // Advance logical clock by 20 commits (2 half-lives) on unrelated words.
        let other = parse_pinyin_sequence("ce shi").unwrap();
        for _ in 0..20 {
            mem.learn_commit(
                None,
                &[LearnedSegment { word: "测试".into(), lang: Lang::Zh, syllables: other.clone() }],
                false,
            );
        }
        let c_later = mem.zh_unigram_count(&full_syls, "水杉输入法");
        assert!(c_later < c_initial * 0.5, "count must decay over logical ticks");
    }

    #[test]
    fn dirichlet_posterior_is_strictly_normalized_and_conditional_on_prev() {
        let mut mem = UserMemory::in_memory(MemoryConfig::default());
        let s_de = parse_pinyin_sequence("de").unwrap();
        let s_chengshi = parse_pinyin_sequence("cheng shi").unwrap();
        let s_shurufa = parse_pinyin_sequence("shu ru fa").unwrap();

        // Type `的` 50 times (once followed by `城市`, 49 times followed by other words),
        // and `水杉 -> 输入法` once (1/1).
        mem.learn_commit(
            Some("的"),
            &[LearnedSegment { word: "城市".into(), lang: Lang::Zh, syllables: s_chengshi.clone() }],
            false,
        );
        for i in 0..49 {
            let dummy = format!("词{i}");
            mem.learn_commit(
                Some("的"),
                &[LearnedSegment { word: dummy, lang: Lang::Zh, syllables: s_de.clone() }],
                false,
            );
        }
        mem.learn_commit(
            Some("水杉"),
            &[LearnedSegment { word: "输入法".into(), lang: Lang::Zh, syllables: s_shurufa.clone() }],
            false,
        );

        // Conditional bigram probability `P(输入法 | 水杉)` (1/1) must be strictly stronger
        // than `P(城市 | 的)` (1/50) given identical static LM prior.
        let (u1_ss, b1_ss) = mem.adapt_transition_ln(-11.0, -11.0, 1.0, "水杉", "输入法");
        let (_, b1_de) = mem.adapt_transition_ln(-11.0, -11.0, 1.0, "的", "城市");
        assert!(
            b1_ss > b1_de + 1.0,
            "1/1 conditional bigram ({b1_ss:.2}) must outweigh 1/50 ({b1_de:.2})"
        );
        assert!((-11.0 + u1_ss + b1_ss) <= 0.0);

        // Exact probability normalization over a 3-word toy distribution: sum P_final == 1.0.
        let mut m2 = UserMemory::in_memory(MemoryConfig {
            unigram_prior: 100.0,
            bigram_prior: 10.0,
            ..Default::default()
        });
        let s_a = parse_pinyin_sequence("a").unwrap();
        m2.learn_commit(
            Some("前"),
            &[LearnedSegment { word: "甲".into(), lang: Lang::Zh, syllables: s_a.clone() }],
            false,
        );
        m2.learn_commit(
            Some("前"),
            &[LearnedSegment { word: "甲".into(), lang: Lang::Zh, syllables: s_a.clone() }],
            false,
        );
        let priors = [("甲", 0.5f32), ("乙", 0.3f32), ("丙", 0.2f32)];
        let sum_prob: f32 = priors
            .iter()
            .map(|&(w, p0)| {
                let ln_p0 = p0.ln();
                let cw = m2.zh_unigram_count(&s_a, w);
                let (du, db) = m2.adapt_transition_ln(ln_p0, ln_p0, cw, "前", w);
                (ln_p0 + du + db).exp()
            })
            .sum();
        assert!(
            (sum_prob - 1.0).abs() < 1e-4,
            "hierarchical Dirichlet posterior must sum to 1.0, got {sum_prob}"
        );

        // Stage 1 must never double-count rare words on static 2-gram hits (`lm_score > static_uni`),
        // nor exceed probability 1.0 (`<= 0.0` log-prob).
        let mut m3 = UserMemory::in_memory(MemoryConfig::default());
        let s_mei = parse_pinyin_sequence("mei").unwrap();
        m3.learn_commit(
            None,
            &[LearnedSegment { word: "枚".into(), lang: Lang::Zh, syllables: s_mei }],
            false,
        );
        // Rare word `枚` (static -10.18) with strong static bigram `每 -> 枚` (-7.53):
        // 1 accidental commit must only nudge it mildly (`< +0.25`), never by `+2.4`!
        let post_hit = m3.adapt_unigram_ln(-7.53, -10.18, 1.0);
        assert!(
            post_hit <= 0.0 && post_hit - (-7.53) < 0.25,
            "static bigram hit must not double-count rare unigram ratio: delta={:.3}",
            post_hit - (-7.53)
        );
    }

    #[test]
    fn wal_persistence_compaction_and_tombstone_roundtrip() {
        let dir = std::env::temp_dir().join(format!("mei_mem_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let wal = dir.join("user.wal");

        let syls = parse_pinyin_sequence("mei shu").unwrap();
        {
            let mut mem = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
            mem.learn_commit(
                Some("用"),
                &[LearnedSegment { word: "Rust".into(), lang: Lang::En, syllables: vec![] }],
                false,
            );
            mem.learn_commit(
                None,
                &[LearnedSegment { word: "梅数".into(), lang: Lang::Zh, syllables: syls.clone() }],
                false,
            );
            mem.forget_word("坏词");
            mem.compact().unwrap();
        }

        let mem2 = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
        assert!(mem2.en_unigram_count("Rust") > 0.5);
        assert!(mem2.bigram_count_for("用", "Rust") > 0.5);
        assert!(mem2.zh_unigram_count(&syls, "梅数") > 0.5);
        assert!(mem2.total_unigram_mass() > 1.5);
        assert!(mem2.is_tombstoned("坏词"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn undo_last_commit_restores_exact_scores_tombstones_duplicates_and_writes_zero_wal() {
        let dir = std::env::temp_dir().join(format!("mei_undo_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let wal = dir.join("user.wal");

        let s_hao = parse_pinyin_sequence("hao").unwrap();
        let s_wan = parse_pinyin_sequence("wan").unwrap();
        let s_wo = parse_pinyin_sequence("wo").unwrap();
        let s_ai = parse_pinyin_sequence("ai").unwrap();
        let s_bad = parse_pinyin_sequence("huai ci").unwrap();

        {
            let mut mem = UserMemory::open(&wal, MemoryConfig::default()).unwrap();

            // Prior committed word + tombstoned word (confirmed by subsequent forget).
            mem.learn_commit(
                None,
                &[LearnedSegment {
                    word: "好".into(),
                    lang: Lang::Zh,
                    syllables: s_hao.clone(),
                }],
                false,
            );
            mem.forget_word("坏词");

            let tick_before = mem.now_tick();
            let mass_before = mem.total_unigram_mass();
            let hao_before = mem.zh_unigram_count(&s_hao, "好");
            assert!(hao_before > 0.5);
            assert!(mem.is_tombstoned("坏词"));

            mem.learn_commit(
                Some("前文"),
                &[
                    LearnedSegment { word: "好".into(), lang: Lang::Zh, syllables: s_hao.clone() },
                    LearnedSegment { word: "玩".into(), lang: Lang::Zh, syllables: s_wan.clone() },
                ],
                true,
            );
            let full_haowan = parse_pinyin_sequence("hao wan").unwrap();
            assert!(mem.zh_unigram_count(&full_haowan, "好玩") > 0.5);
            assert!(mem.zh_unigram_count(&s_hao, "好") > hao_before);
            assert!(mem.bigram_count_for("前文", "好") > 0.5);
            assert!(mem.bigram_count_for("好", "玩") > 0.5);
            assert!(mem.total_unigram_mass() > mass_before);

            // Undo must restore every single touched entry, total mass, outgoing mass, and tick bit-for-bit.
            assert!(mem.undo_last_commit());
            assert!(!mem.undo_last_commit());
            assert_eq!(mem.now_tick(), tick_before);
            assert!((mem.total_unigram_mass() - mass_before).abs() < 1e-6);
            assert!((mem.zh_unigram_count(&s_hao, "好") - hao_before).abs() < 1e-6);
            assert_eq!(mem.zh_unigram_count(&s_wan, "玩"), 0.0);
            assert_eq!(mem.zh_unigram_count(&full_haowan, "好玩"), 0.0);
            assert!(mem
                .lookup_zh_initials(pack_syllable_initials(&full_haowan).unwrap())
                .is_empty());
            assert_eq!(mem.bigram_count_and_out("前文", "好"), (0.0, 0.0));
            assert_eq!(mem.bigram_count_and_out("好", "玩"), (0.0, 0.0));

            // Repeated word in one commit + accidentally resurrecting a tombstoned word + EN typo.
            mem.learn_commit(
                None,
                &[
                    LearnedSegment { word: "我".into(), lang: Lang::Zh, syllables: s_wo.clone() },
                    LearnedSegment { word: "爱".into(), lang: Lang::Zh, syllables: s_ai.clone() },
                    LearnedSegment { word: "我".into(), lang: Lang::Zh, syllables: s_wo.clone() },
                    LearnedSegment { word: "坏词".into(), lang: Lang::Zh, syllables: s_bad.clone() },
                    LearnedSegment { word: "daachrse".into(), lang: Lang::En, syllables: vec![] },
                ],
                false,
            );
            assert!(!mem.is_tombstoned("坏词"));
            assert!(mem.en_unigram_count("daachrse") > 0.5);

            assert!(mem.undo_last_commit());
            assert_eq!(mem.now_tick(), tick_before);
            assert!((mem.total_unigram_mass() - mass_before).abs() < 1e-6);
            assert_eq!(mem.zh_unigram_count(&s_wo, "我"), 0.0);
            assert_eq!(mem.zh_unigram_count(&s_ai, "爱"), 0.0);
            assert_eq!(mem.zh_unigram_count(&s_bad, "坏词"), 0.0);
            assert_eq!(mem.en_unigram_count("daachrse"), 0.0);
            assert!(mem.is_tombstoned("坏词"));
        }

        // Reopen WAL from disk: none of the undone entries may have been written.
        let reopened = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
        assert!(reopened.zh_unigram_count(&s_hao, "好") > 0.5);
        assert!(reopened.is_tombstoned("坏词"));
        assert_eq!(reopened.zh_unigram_count(&s_wan, "玩"), 0.0);
        assert_eq!(reopened.zh_unigram_count(&s_wo, "我"), 0.0);
        assert_eq!(reopened.en_unigram_count("daachrse"), 0.0);
        assert_eq!(reopened.bigram_count_and_out("前文", "好"), (0.0, 0.0));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn out_of_order_wal_replay_preserves_normalization_invariants() {
        let dir = std::env::temp_dir().join(format!("mei_ooo_wal_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let wal = dir.join("user.wal");

        // Replay newer tick (100) BEFORE older tick (10) for zh, en, repeated word, and bigrams.
        std::fs::write(
            &wal,
            concat!(
                "U\t100\tZ\two\t我\t1.0\n",
                "U\t10\tZ\tni\t你\t1.0\n",
                "U\t10\tZ\two\t我\t1.0\n",
                "U\t50\tE\trust\tRust\t1.0\n",
                "U\t20\tE\trust\tRust\t1.0\n",
                "B\t100\t我\t爱\t1.0\n",
                "B\t10\t我\t们\t1.0\n",
                "B\t10\t我\t爱\t1.0\n",
            ),
        )
        .unwrap();

        let cfg = MemoryConfig {
            half_life_ticks: 50.0,
            ..Default::default()
        };
        let mem = UserMemory::open(&wal, cfg).unwrap();
        assert_eq!(mem.now_tick(), 100);

        let s_wo = parse_pinyin_sequence("wo").unwrap();
        let s_ni = parse_pinyin_sequence("ni").unwrap();
        let c_wo = mem.zh_unigram_count(&s_wo, "我");
        let c_ni = mem.zh_unigram_count(&s_ni, "你");
        let c_rust = mem.en_unigram_count("Rust");

        let expected_wo = 1.0 + 0.5f32.powf(90.0 / 50.0);
        let expected_ni = 0.5f32.powf(90.0 / 50.0);
        let expected_rust = 0.5f32.powf(50.0 / 50.0) + 0.5f32.powf(80.0 / 50.0);
        assert!((c_wo - expected_wo).abs() < 1e-5, "got {c_wo}, expected {expected_wo}");
        assert!((c_ni - expected_ni).abs() < 1e-5, "got {c_ni}, expected {expected_ni}");
        assert!((c_rust - expected_rust).abs() < 1e-5, "got {c_rust}, expected {expected_rust}");

        let sum_uni = c_wo + c_ni + c_rust;
        assert!(
            (mem.total_unigram_mass() - sum_uni).abs() < 1e-5,
            "total_unigram_mass ({}) must equal sum c(w) ({sum_uni})",
            mem.total_unigram_mass()
        );

        let (c_bg_ai, c_out_wo) = mem.bigram_count_and_out("我", "爱");
        let (c_bg_men, c_out_wo2) = mem.bigram_count_and_out("我", "们");
        assert!((c_out_wo - c_out_wo2).abs() < 1e-6);
        assert!(c_out_wo >= c_bg_ai && c_out_wo >= c_bg_men);
        assert!(
            (c_out_wo - (c_bg_ai + c_bg_men)).abs() < 1e-5,
            "c_out ({c_out_wo}) must equal sum c_bg ({} + {})",
            c_bg_ai,
            c_bg_men
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn snapshot_reload_excludes_baseline_from_wal_ops() {
        let dir = std::env::temp_dir().join(format!("mei_snap_ops_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let wal = dir.join("user.wal");
        let s = parse_pinyin_sequence("ce shi").unwrap();

        {
            let mut mem = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
            for i in 0..10 {
                mem.learn_commit(
                    None,
                    &[LearnedSegment {
                        word: format!("词{i}"),
                        lang: Lang::Zh,
                        syllables: s.clone(),
                    }],
                    false,
                );
            }
            mem.compact().unwrap();
        }

        let mut reopened = UserMemory::open(
            &wal,
            MemoryConfig {
                compact_after_ops: 5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(reopened.wal_ops, 0, "snapshot baseline lines must not count as incremental wal_ops");

        reopened.learn_commit(
            None,
            &[LearnedSegment {
                word: "增量".into(),
                lang: Lang::Zh,
                syllables: s.clone(),
            }],
            false,
        );
        reopened.flush().unwrap();
        assert_eq!(reopened.wal_ops, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn undo_commit_checks_exact_id_and_filters_empty_prev_context() {
        let mut mem = UserMemory::in_memory(MemoryConfig::default());
        let s = parse_pinyin_sequence("ce shi").unwrap();

        assert_eq!(mem.learn_commit(None, &[], false), None);

        let id1 = mem
            .learn_commit(
                Some(""),
                &[LearnedSegment {
                    word: "测试".into(),
                    lang: Lang::Zh,
                    syllables: s.clone(),
                }],
                false,
            )
            .expect("non-empty commit must return commit_id");
        assert_eq!(mem.bigram_count(), 0, "empty prev_context must not create bogus bigram");
        assert!(!mem.undo_commit(id1 + 99), "mismatched commit_id must be rejected");
        assert!(mem.zh_unigram_count(&s, "测试") > 0.5);
        assert!(mem.undo_commit(id1), "exact commit_id must undo pending commit");
        assert_eq!(mem.zh_unigram_count(&s, "测试"), 0.0);
    }

    #[test]
    fn memory_config_validation_rejects_invalid_params_without_panic() {
        let bad_configs = [
            MemoryConfig { half_life_ticks: f32::NAN, ..Default::default() },
            MemoryConfig { half_life_ticks: 0.0, ..Default::default() },
            MemoryConfig { unigram_prior: -1.0, ..Default::default() },
            MemoryConfig { bigram_prior: f32::INFINITY, ..Default::default() },
            MemoryConfig { bigram_cache_weight: f32::NAN, ..Default::default() },
            MemoryConfig { bigram_cache_weight: 0.0, ..Default::default() },
            MemoryConfig { bigram_cache_weight: -0.1, ..Default::default() },
            MemoryConfig { bigram_cache_weight: 1.01, ..Default::default() },
            MemoryConfig { prune_threshold: f32::NAN, ..Default::default() },
            MemoryConfig { prune_threshold: 0.00001, ..Default::default() },
            MemoryConfig { compact_after_ops: 0, ..Default::default() },
        ];
        for cfg in bad_configs {
            assert!(cfg.validate().is_err());
            let err = UserMemory::try_in_memory(cfg.clone()).err().unwrap();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            let open_err = UserMemory::open("nonexistent_mei_wal.tmp", cfg).err().unwrap();
            assert_eq!(open_err.kind(), io::ErrorKind::InvalidInput);
        }
    }

    #[test]
    fn compact_failure_preserves_pending_commit_for_rollback() {
        let dir = std::env::temp_dir().join(format!("mei_compact_fail_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Use a directory path as target so `std::fs::rename(tmp_file, dir)` fails cleanly.
        let target_dir = dir.join("wal_is_dir");
        std::fs::create_dir_all(&target_dir).unwrap();

        let mut mem = UserMemory::in_memory(MemoryConfig::default());
        mem.wal_path = Some(target_dir.clone());
        let s = parse_pinyin_sequence("ce shi").unwrap();
        let id = mem
            .learn_commit(
                None,
                &[LearnedSegment {
                    word: "测试".into(),
                    lang: Lang::Zh,
                    syllables: s.clone(),
                }],
                false,
            )
            .unwrap();

        assert!(mem.compact().is_err());
        assert!(mem.undo_commit(id), "failed compact must not drop pending_commit");
        assert_eq!(mem.zh_unigram_count(&s, "测试"), 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_jobs_never_snapshot_undoable_commits_and_rebuild_failed_snapshots() {
        let dir = std::env::temp_dir().join(format!("mei_wal_jobs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let blocked = dir.join("blocked_is_dir");
        std::fs::create_dir_all(&blocked).unwrap();
        let wal = dir.join("user.wal");
        let cfg = MemoryConfig {
            compact_after_ops: 2,
            ..MemoryConfig::default()
        };
        let learn = |mem: &mut UserMemory, word: &str, py: &str| {
            mem.learn_commit(
                None,
                &[LearnedSegment {
                    word: word.into(),
                    lang: Lang::Zh,
                    syllables: parse_pinyin_sequence(py).unwrap(),
                }],
                false,
            );
        };

        let mut mem = UserMemory::open(&wal, cfg.clone()).unwrap();
        learn(&mut mem, "测试", "ce shi");
        learn(&mut mem, "输入", "shu ru");
        // Compaction is due, but `输入` is still undoable: the job must not snapshot it.
        mem.take_wal_job().expect("测试 is queued").execute().unwrap();
        assert!(mem.undo_last_commit());

        // A failed snapshot job is rebuilt from current state on the next take.
        learn(&mut mem, "词一", "ci yi");
        mem.confirm_last_commit();
        mem.wal_path = Some(blocked.clone());
        let job = mem.take_wal_job().expect("snapshot due");
        assert!(job.execute().is_err());
        mem.restore_wal_job(job);
        mem.wal_path = Some(wal.clone());
        mem.take_wal_job().expect("snapshot rebuilt").execute().unwrap();
        drop(mem);

        let reopened = UserMemory::open(&wal, cfg).unwrap();
        let count = |word: &str, py: &str| {
            reopened.zh_unigram_count(&parse_pinyin_sequence(py).unwrap(), word)
        };
        assert!(count("测试", "ce shi") > 0.5);
        assert_eq!(count("输入", "shu ru"), 0.0);
        assert!(count("词一", "ci yi") > 0.5);
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
