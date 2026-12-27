//! Dynamic user memory with logical-clock exponential decay, 1-gram & 2-gram
//! learning, automatic compound word creation, tombstones, and append-only WAL.

use crate::format::hash_word;
use crate::syllable::{pack_syllable_initials, parse_pinyin_sequence, SyllableId};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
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
    /// Dirichlet prior strength `M2` for normalized conditional 2-gram posterior:
    /// `P_final(w | prev, h) = (M2 * P_post(w | h) + c(prev, w)) / (M2 + c_out(prev))`.
    pub bigram_prior: f32,
    /// Minimum decayed count kept during compaction.
    pub prune_threshold: f32,
    /// Auto-compact WAL once it grows beyond this many appended lines.
    pub compact_after_ops: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            half_life_ticks: 500.0,
            unigram_prior: 2500.0,
            bigram_prior: 15.0,
            prune_threshold: 0.05,
            compact_after_ops: 2000,
        }
    }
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
    /// Decayed total token mass `N_total = sum c(w)` across all zh/en unigrams.
    total_unigram_mass: DecayEntry,
    /// Chinese user words keyed by exact `[SyllableId]`.
    zh_unigrams: BTreeMap<Vec<SyllableId>, Vec<UserWordEntry>>,
    /// Secondary index by packed initials so newly learned Chinese words are
    /// immediately retrievable via jianpin.
    zh_initials: HashMap<u64, Vec<(Vec<SyllableId>, String)>>,
    /// English user words keyed by ASCII lowercase string (BTreeMap gives fast prefix range).
    en_unigrams: BTreeMap<String, Vec<UserWordEntry>>,
    /// User 2-gram context transitions keyed by `(hash_word(prev), hash_word(curr))`.
    bigrams: HashMap<(u64, u64), (String, String, DecayEntry)>,
    /// Decayed outgoing bigram mass `c_out(prev) = sum_{w'} c(prev, w')` keyed by `hash_word(prev)`.
    bigram_out: HashMap<u64, DecayEntry>,
    /// Deleted / demoted words keyed by `hash_word(word)`.
    tombstones: HashSet<u64>,
    tombstone_words: HashSet<String>,
    /// Unconfirmed last commit held for 1-turn rollback and deferred WAL append.
    pending_commit: Option<PendingCommit>,
    wal_path: Option<PathBuf>,
    wal_ops: usize,
}

impl Drop for UserMemory {
    fn drop(&mut self) {
        self.confirm_last_commit();
    }
}

impl UserMemory {
    pub fn in_memory(cfg: MemoryConfig) -> Self {
        assert!(
            cfg.half_life_ticks.is_finite() && cfg.half_life_ticks > 0.0,
            "MemoryConfig::half_life_ticks must be finite and positive"
        );
        assert!(
            cfg.unigram_prior.is_finite() && cfg.unigram_prior > 0.0,
            "MemoryConfig::unigram_prior must be finite and positive"
        );
        assert!(
            cfg.bigram_prior.is_finite() && cfg.bigram_prior > 0.0,
            "MemoryConfig::bigram_prior must be finite and positive"
        );
        Self {
            cfg,
            now_tick: 0,
            total_unigram_mass: DecayEntry {
                score: 0.0,
                last_tick: 0,
            },
            zh_unigrams: BTreeMap::new(),
            zh_initials: HashMap::new(),
            en_unigrams: BTreeMap::new(),
            bigrams: HashMap::new(),
            bigram_out: HashMap::new(),
            tombstones: HashSet::new(),
            tombstone_words: HashSet::new(),
            pending_commit: None,
            wal_path: None,
            wal_ops: 0,
        }
    }

    /// Loads an existing WAL file (if present) and attaches it for future appends.
    pub fn open<P: AsRef<Path>>(path: P, cfg: MemoryConfig) -> io::Result<Self> {
        let mut mem = Self::in_memory(cfg);
        let p = path.as_ref().to_path_buf();
        if p.exists() {
            mem.replay_wal(&p)?;
        }
        mem.wal_path = Some(p);
        Ok(mem)
    }

    #[inline]
    pub fn now_tick(&self) -> u64 {
        self.now_tick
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
    pub fn is_tombstoned(&self, word: &str) -> bool {
        self.tombstones.contains(&hash_word(word))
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
    /// `r(w) = (M1 + c(w) / P_static(w)) / (M1 + N_total)`
    /// `ln P_post(w | h) = min(0.0, lm_score + ln r(w))`.
    ///
    /// Guarantees `sum_w P_uni_post(w) == 1.0`, exact identity at cold start (`N_total == 0`),
    /// near-zero shift on already-frequent function chars (`的/是/了/一/个`), and immediate
    /// promotion for low-prior personal/dialect/OOV words (`要得`, `daachorse`, `水杉输入法`).
    #[inline]
    pub fn adapt_unigram_ln(&self, lm_score: f32, static_unigram_ln: f32, unigram_count: f32) -> f32 {
        let n_total = self.total_unigram_mass();
        if n_total <= 0.0 {
            return lm_score;
        }
        let m1 = self.cfg.unigram_prior;
        let ln_r = if unigram_count > 0.0 {
            log_add_exp(m1.ln() + static_unigram_ln, unigram_count.ln())
                - static_unigram_ln
                - (m1 + n_total).ln()
        } else {
            m1.ln() - (m1 + n_total).ln()
        };
        (lm_score + ln_r).min(0.0)
    }

    /// Evaluates the full two-stage Hierarchical Dirichlet Cache LM transition:
    /// 1. Unigram marginal adaptation: `ln P_post(w | h)`
    /// 2. Conditional 2-gram posterior:
    ///    `P_final(w | prev, h) = (M2 * P_post(w | h) + c(prev, w)) / (M2 + c_out(prev))`.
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
        let post_ln = self.adapt_unigram_ln(lm_score, static_unigram_ln, unigram_count);
        let unigram_delta = post_ln - lm_score;

        if prev_word.is_empty() || self.bigram_out.is_empty() {
            return (unigram_delta, 0.0);
        }
        let (c_bg, c_out) = self.bigram_count_and_out(prev_word, curr_word);
        if c_out <= 0.0 {
            return (unigram_delta, 0.0);
        }
        let m2 = self.cfg.bigram_prior;
        let final_ln = if c_bg > 0.0 {
            log_add_exp(m2.ln() + post_ln, c_bg.ln()) - (m2 + c_out).ln()
        } else {
            post_ln + m2.ln() - (m2 + c_out).ln()
        };
        (unigram_delta, final_ln - post_ln)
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
        let mut out: Vec<(&str, f32)> = entries
            .iter()
            .filter(|e| !self.is_tombstoned(&e.word))
            .map(|e| (e.word.as_str(), self.decayed(e.score, e.last_tick)))
            .filter(|(_, c)| *c > 0.01)
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Returns decayed user count `c(syllables, word)` (or `0.0` if absent/tombstoned).
    pub fn zh_unigram_count(&self, syllables: &[SyllableId], word: &str) -> f32 {
        if self.is_tombstoned(word) {
            return 0.0;
        }
        let Some(entries) = self.zh_unigrams.get(syllables) else {
            return 0.0;
        };
        for e in entries {
            if e.word == word {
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
        let mut out = Vec::new();
        for (syls, word) in refs {
            let count = self.zh_unigram_count(syls, word);
            if count > 0.05 {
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
        let mut out: Vec<(&str, f32)> = entries
            .iter()
            .filter(|e| !self.is_tombstoned(&e.word))
            .map(|e| (e.word.as_str(), self.decayed(e.score, e.last_tick)))
            .filter(|(_, c)| *c > 0.01)
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Prefix English user lookup (excluding exact matches), returning `(word, decayed_count)`.
    pub fn lookup_en_prefix(&self, prefix_lower: &str, limit: usize) -> Vec<(&str, f32)> {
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
                if count > 0.05 {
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
        if self.is_tombstoned(word) {
            return 0.0;
        }
        let lower = word.to_ascii_lowercase();
        let Some(entries) = self.en_unigrams.get(&lower) else {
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
    pub fn learn_commit(
        &mut self,
        prev_context: Option<&str>,
        segments: &[LearnedSegment],
        auto_create_compound: bool,
    ) {
        if !segments.iter().any(|s| !s.word.is_empty()) {
            return;
        }
        self.confirm_last_commit();

        let prev_tick = self.now_tick;
        let prev_total_mass = self.total_unigram_mass;
        self.now_tick += 1;
        let tick = self.now_tick;
        let mut pending = PendingCommit {
            prev_tick,
            prev_total_mass,
            zh_prev: Vec::new(),
            en_prev: Vec::new(),
            bigram_prev: Vec::new(),
            bigram_out_prev: Vec::new(),
            restored_tombstones: Vec::new(),
            wal_lines: Vec::new(),
        };

        let mut prev_text: Option<&str> = prev_context;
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
    }

    /// Confirms the most recent `learn_commit`, flushing its deferred WAL lines to disk
    /// and finalizing it so subsequent backspaces cannot roll it back.
    pub fn confirm_last_commit(&mut self) {
        if let Some(pending) = self.pending_commit.take() {
            self.append_wal_lines(&pending.wal_lines);
        }
    }

    /// Reverts the single most recent unconfirmed `learn_commit` bit-for-bit (unigrams,
    /// bigrams, auto-compounds, cleared tombstones, and logical clock) and discards its
    /// deferred WAL writes. Returns `true` if a pending commit was rolled back.
    pub fn undo_last_commit(&mut self) -> bool {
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
        bigrams: &HashMap<(u64, u64), (String, String, DecayEntry)>,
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
        bigram_out: &HashMap<u64, DecayEntry>,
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

        let line = format!("D\t{tick}\t{}", escape_tsv(word));
        self.append_wal_lines(&[line]);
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

    fn bump_decay_entry(&self, entry: &mut DecayEntry, delta: f32, tick: u64) {
        let dt = tick.saturating_sub(entry.last_tick) as f32;
        let eff = entry.score * 0.5f32.powf(dt / self.cfg.half_life_ticks);
        entry.score = eff + delta;
        entry.last_tick = tick;
    }

    fn bump_zh(&mut self, syllables: &[SyllableId], word: &str, delta: f32, tick: u64) {
        let half_life = self.cfg.half_life_ticks;
        let mut total = self.total_unigram_mass;
        self.bump_decay_entry(&mut total, delta, tick);
        self.total_unigram_mass = total;

        let entries = self.zh_unigrams.entry(syllables.to_vec()).or_default();
        if let Some(existing) = entries.iter_mut().find(|e| e.word == word) {
            let dt = tick.saturating_sub(existing.last_tick) as f32;
            let eff = existing.score * 0.5f32.powf(dt / half_life);
            existing.score = eff + delta;
            existing.last_tick = tick;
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
        let mut total = self.total_unigram_mass;
        self.bump_decay_entry(&mut total, delta, tick);
        self.total_unigram_mass = total;

        let lower = word.to_ascii_lowercase();
        let entries = self.en_unigrams.entry(lower).or_default();
        if let Some(existing) = entries.iter_mut().find(|e| e.word == word) {
            let dt = tick.saturating_sub(existing.last_tick) as f32;
            let eff = existing.score * 0.5f32.powf(dt / half_life);
            existing.score = eff + delta;
            existing.last_tick = tick;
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
            let dt = tick.saturating_sub(out.last_tick) as f32;
            out.score = out.score * 0.5f32.powf(dt / half_life) + delta;
            out.last_tick = tick;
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
            let dt = tick.saturating_sub(entry.last_tick) as f32;
            let eff = entry.score * 0.5f32.powf(dt / half_life);
            entry.score = eff + delta;
            entry.last_tick = tick;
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

    fn append_wal_lines(&mut self, lines: &[String]) {
        if lines.is_empty() {
            return;
        }
        let Some(ref path) = self.wal_path else {
            return;
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let total_len: usize = lines.iter().map(|l| l.len() + 1).sum();
        let mut payload = String::with_capacity(total_len);
        for line in lines {
            payload.push_str(line);
            payload.push('\n');
        }
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path)
            && file.write_all(payload.as_bytes()).is_ok()
        {
            self.wal_ops += lines.len();
        }
        if self.wal_ops >= self.cfg.compact_after_ops {
            let _ = self.compact();
        }
    }

    /// Prunes decayed entries from memory and rewrites the WAL as a compact snapshot atomically.
    pub fn compact(&mut self) -> io::Result<()> {
        // Any pending commit is already reflected in memory and will be written in the snapshot.
        self.pending_commit = None;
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

        // Prune dead / tombstoned entries from in-memory tables too.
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

        let Some(ref path) = self.wal_path else {
            return Ok(());
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut tmp_name = path
            .file_name()
            .map(OsStr::to_os_string)
            .unwrap_or_else(|| OsString::from("user.wal"));
        tmp_name.push(format!(".{}.{seq}.tmp", std::process::id()));
        let tmp_path = path.with_file_name(tmp_name);

        let write_result = (|| -> io::Result<()> {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::new(file);
            writeln!(w, "S\t{now}")?;

            for (syls, entries) in &self.zh_unigrams {
                let py = join_syllables(syls);
                for e in entries {
                    writeln!(w, "U\t{now}\tZ\t{py}\t{}\t{:.4}", escape_tsv(&e.word), e.score)?;
                }
            }
            for (key, entries) in &self.en_unigrams {
                for e in entries {
                    writeln!(
                        w,
                        "U\t{now}\tE\t{}\t{}\t{:.4}",
                        escape_tsv(key),
                        escape_tsv(&e.word),
                        e.score
                    )?;
                }
            }
            for (prev, curr, e) in self.bigrams.values() {
                writeln!(
                    w,
                    "B\t{now}\t{}\t{}\t{:.4}",
                    escape_tsv(prev),
                    escape_tsv(curr),
                    e.score
                )?;
            }
            for word in &self.tombstone_words {
                writeln!(w, "D\t{now}\t{}", escape_tsv(word))?;
            }
            w.into_inner().map_err(io::Error::from)?.sync_all()?;
            Ok(())
        })();

        if let Err(e) = write_result {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }

        if let Err(e) = replace_wal_file(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        self.wal_ops = 0;
        Ok(())
    }

    fn replay_wal(&mut self, path: &Path) -> io::Result<()> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let n = reader.read_until(b'\n', &mut buf)?;
            if n == 0 {
                break;
            }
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
                            self.wal_ops += 1;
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
                            self.wal_ops += 1;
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
                            self.wal_ops += 1;
                        }
                    }
                }
                ["D", tick_s, word] => {
                    if let Ok(tick) = tick_s.parse::<u64>() {
                        let word = unescape_tsv(word);
                        if !word.is_empty() {
                            self.now_tick = self.now_tick.max(tick);
                            self.apply_forget(&word);
                            self.wal_ops += 1;
                        }
                    }
                }
                ["C", tick_s, word] => {
                    if let Ok(tick) = tick_s.parse::<u64>() {
                        let word = unescape_tsv(word);
                        if !word.is_empty() {
                            self.now_tick = self.now_tick.max(tick);
                            self.clear_tombstone(&word);
                            self.wal_ops += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(not(windows))]
fn replace_wal_file(tmp_path: &Path, target: &Path) -> io::Result<()> {
    std::fs::rename(tmp_path, target)
}

#[cfg(windows)]
fn replace_wal_file(tmp_path: &Path, target: &Path) -> io::Result<()> {
    // Isolated Windows compromise: `std::fs::rename` does not overwrite an existing
    // destination file, so move `target` aside to a unique backup first and restore it
    // on failure rather than deleting user WAL data unconditionally. Removable if a
    // direct Win32 `ReplaceFileW` call is ever introduced.
    if !target.exists() {
        return std::fs::rename(tmp_path, target);
    }
    let mut bak_name = tmp_path
        .file_name()
        .map(OsStr::to_os_string)
        .unwrap_or_else(|| OsString::from("user.wal"));
    bak_name.push(".bak");
    let bak_path = target.with_file_name(bak_name);
    std::fs::rename(target, &bak_path)?;
    if let Err(e) = std::fs::rename(tmp_path, target) {
        let _ = std::fs::rename(&bak_path, target);
        return Err(e);
    }
    let _ = std::fs::remove_file(&bak_path);
    Ok(())
}

#[inline]
fn log_add_exp(a: f32, b: f32) -> f32 {
    let hi = a.max(b);
    let lo = a.min(b);
    hi + (lo - hi).exp().ln_1p()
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
}
