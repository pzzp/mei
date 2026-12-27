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
    /// Unigram boost slope: `min(unigram_cap, unigram_alpha * ln(1 + eff))`.
    pub unigram_alpha: f32,
    pub unigram_cap: f32,
    /// Bigram boost slope: `min(bigram_cap, bigram_alpha * ln(1 + eff))`.
    pub bigram_alpha: f32,
    pub bigram_cap: f32,
    /// Minimum decayed score kept during compaction.
    pub prune_threshold: f32,
    /// Auto-compact WAL once it grows beyond this many appended lines.
    pub compact_after_ops: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            half_life_ticks: 500.0,
            unigram_alpha: 1.7,
            unigram_cap: 4.5,
            bigram_alpha: 1.9,
            bigram_cap: 4.0,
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
    zh_prev: Vec<(Vec<SyllableId>, String, Option<DecayEntry>)>,
    en_prev: Vec<(String, String, Option<DecayEntry>)>,
    bigram_prev: Vec<(String, String, Option<DecayEntry>)>,
    restored_tombstones: Vec<String>,
    wal_lines: Vec<String>,
}

pub struct UserMemory {
    cfg: MemoryConfig,
    now_tick: u64,
    /// Chinese user words keyed by exact `[SyllableId]`.
    zh_unigrams: BTreeMap<Vec<SyllableId>, Vec<UserWordEntry>>,
    /// Secondary index by packed initials so newly learned Chinese words are
    /// immediately retrievable via jianpin.
    zh_initials: HashMap<u64, Vec<(Vec<SyllableId>, String)>>,
    /// English user words keyed by ASCII lowercase string (BTreeMap gives fast prefix range).
    en_unigrams: BTreeMap<String, Vec<UserWordEntry>>,
    /// User 2-gram context transitions keyed by `(hash_word(prev), hash_word(curr))`.
    bigrams: HashMap<(u64, u64), (String, String, DecayEntry)>,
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
        Self {
            cfg,
            now_tick: 0,
            zh_unigrams: BTreeMap::new(),
            zh_initials: HashMap::new(),
            en_unigrams: BTreeMap::new(),
            bigrams: HashMap::new(),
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
    fn decayed(&self, score: f32, last_tick: u64) -> f32 {
        let dt = self.now_tick.saturating_sub(last_tick) as f32;
        if dt <= 0.0 {
            score
        } else {
            score * 0.5f32.powf(dt / self.cfg.half_life_ticks)
        }
    }

    #[inline]
    fn unigram_boost_from_eff(&self, eff: f32) -> f32 {
        if eff <= 0.0 {
            0.0
        } else {
            (self.cfg.unigram_alpha * (1.0 + eff).ln()).min(self.cfg.unigram_cap)
        }
    }

    /// Converts a raw `UserMemory` unigram boost into a Bayesian log-likelihood lift
    /// relative to the word's static log-probability `prior_ln`:
    /// `ln(P_0 + lambda * eff / N_eff) - ln(P_0)` (capped at `unigram_cap`).
    ///
    /// Because ultra-frequent function chars (`的`, `是`, `了`, `一`, `个`) already have
    /// large `P_0`, repeated occurrences yield near-zero excess lift and never distort
    /// multi-char words (`记得`, `值得`, `使得`, `变得`) into `X+的` splits, whereas
    /// low-prior personal/dialect/OOV words (`要得`, `时节`, `daachorse`) still promote
    /// immediately on 1–2 commits.
    #[inline]
    pub fn adapt_unigram_boost(&self, raw_boost: f32, prior_ln: f32) -> f32 {
        if raw_boost <= 0.0 {
            return 0.0;
        }
        let eff = (raw_boost / self.cfg.unigram_alpha).exp() - 1.0;
        if eff <= 0.0 {
            return 0.0;
        }
        // Closed-form effective window `N_eff = half_life / ln(2)` divided by mixture
        // weight `lambda = 0.24` (`~6.0 * half_life_ticks`).
        let denom = 6.0 * self.cfg.half_life_ticks;
        let user_ln = (eff / denom).ln();
        let hi = prior_ln.max(user_ln);
        let lo = prior_ln.min(user_ln);
        let adapted = hi + (lo - hi).exp().ln_1p();
        (adapted - prior_ln).clamp(0.0, self.cfg.unigram_cap)
    }

    #[inline]
    fn bigram_boost_from_eff(&self, eff: f32) -> f32 {
        if eff <= 0.0 {
            0.0
        } else {
            (self.cfg.bigram_alpha * (1.0 + eff).ln()).min(self.cfg.bigram_cap)
        }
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

    /// Returns `(word, boost)` for all Chinese user entries matching exact `syllables`.
    pub fn lookup_zh_exact(&self, syllables: &[SyllableId]) -> Vec<(&str, f32)> {
        let Some(entries) = self.zh_unigrams.get(syllables) else {
            return Vec::new();
        };
        let mut out: Vec<(&str, f32)> = entries
            .iter()
            .filter(|e| !self.is_tombstoned(&e.word))
            .map(|e| {
                let eff = self.decayed(e.score, e.last_tick);
                (e.word.as_str(), self.unigram_boost_from_eff(eff))
            })
            .filter(|(_, b)| *b > 0.01)
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Returns boost for a specific Chinese `(syllables, word)` pair.
    pub fn zh_unigram_boost(&self, syllables: &[SyllableId], word: &str) -> f32 {
        if self.is_tombstoned(word) {
            return 0.0;
        }
        let Some(entries) = self.zh_unigrams.get(syllables) else {
            return 0.0;
        };
        for e in entries {
            if e.word == word {
                let eff = self.decayed(e.score, e.last_tick);
                return self.unigram_boost_from_eff(eff);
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
            let boost = self.zh_unigram_boost(syls, word);
            if boost > 0.05 {
                out.push((word.as_str(), syls.as_slice(), boost));
            }
        }
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out
    }

    /// Exact English user lookup (case-insensitive key).
    pub fn lookup_en_exact(&self, ascii_lower: &str) -> Vec<(&str, f32)> {
        let Some(entries) = self.en_unigrams.get(ascii_lower) else {
            return Vec::new();
        };
        let mut out: Vec<(&str, f32)> = entries
            .iter()
            .filter(|e| !self.is_tombstoned(&e.word))
            .map(|e| {
                let eff = self.decayed(e.score, e.last_tick);
                (e.word.as_str(), self.unigram_boost_from_eff(eff))
            })
            .filter(|(_, b)| *b > 0.01)
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Prefix English user lookup (excluding exact matches).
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
                let eff = self.decayed(e.score, e.last_tick);
                let boost = self.unigram_boost_from_eff(eff);
                if boost > 0.05 {
                    out.push((e.word.as_str(), boost));
                }
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out.truncate(limit);
        out
    }

    pub fn en_unigram_boost(&self, word: &str) -> f32 {
        if self.is_tombstoned(word) {
            return 0.0;
        }
        let lower = word.to_ascii_lowercase();
        let Some(entries) = self.en_unigrams.get(&lower) else {
            return 0.0;
        };
        for e in entries {
            if e.word == word {
                let eff = self.decayed(e.score, e.last_tick);
                return self.unigram_boost_from_eff(eff);
            }
        }
        0.0
    }

    #[inline]
    pub fn bigram_boost(&self, prev_word: &str, curr_word: &str) -> f32 {
        if self.is_tombstoned(curr_word) {
            return 0.0;
        }
        let key = (hash_word(prev_word), hash_word(curr_word));
        match self.bigrams.get(&key) {
            Some((_, _, entry)) => {
                let eff = self.decayed(entry.score, entry.last_tick);
                self.bigram_boost_from_eff(eff)
            }
            None => 0.0,
        }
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
        self.now_tick += 1;
        let tick = self.now_tick;
        let mut pending = PendingCommit {
            prev_tick,
            zh_prev: Vec::new(),
            en_prev: Vec::new(),
            bigram_prev: Vec::new(),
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

    fn bump_zh(&mut self, syllables: &[SyllableId], word: &str, delta: f32, tick: u64) {
        let entries = self.zh_unigrams.entry(syllables.to_vec()).or_default();
        if let Some(existing) = entries.iter_mut().find(|e| e.word == word) {
            let dt = tick.saturating_sub(existing.last_tick) as f32;
            let eff = existing.score * 0.5f32.powf(dt / self.cfg.half_life_ticks);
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
        let lower = word.to_ascii_lowercase();
        let entries = self.en_unigrams.entry(lower).or_default();
        if let Some(existing) = entries.iter_mut().find(|e| e.word == word) {
            let dt = tick.saturating_sub(existing.last_tick) as f32;
            let eff = existing.score * 0.5f32.powf(dt / self.cfg.half_life_ticks);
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
        let key = (hash_word(prev), hash_word(curr));
        if let Some((_, _, entry)) = self.bigrams.get_mut(&key) {
            let dt = tick.saturating_sub(entry.last_tick) as f32;
            let eff = entry.score * 0.5f32.powf(dt / self.cfg.half_life_ticks);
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
        let b_initial = mem.zh_unigram_boost(&full_syls, "水杉输入法");
        assert!(b_initial > 0.5, "auto-created compound must get boost");
        assert!(mem.bigram_boost("水杉", "输入法") > 0.5);

        // Advance logical clock by 20 commits (2 half-lives) on unrelated words.
        let other = parse_pinyin_sequence("ce shi").unwrap();
        for _ in 0..20 {
            mem.learn_commit(
                None,
                &[LearnedSegment { word: "测试".into(), lang: Lang::Zh, syllables: other.clone() }],
                false,
            );
        }
        let b_later = mem.zh_unigram_boost(&full_syls, "水杉输入法");
        assert!(b_later < b_initial * 0.5, "boost must decay over logical ticks");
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
        assert!(mem2.en_unigram_boost("Rust") > 0.5);
        assert!(mem2.bigram_boost("用", "Rust") > 0.5);
        assert!(mem2.zh_unigram_boost(&syls, "梅数") > 0.5);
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
            let hao_before = mem.zh_unigram_boost(&s_hao, "好");
            assert!(hao_before > 0.5);
            assert!(mem.is_tombstoned("坏词"));

            // Accidental multi-segment commit with:
            // - an existing word ("好") bumped again,
            // - a repeated word ("我" twice),
            // - a newly learned auto-compound ("好玩"),
            // - a previously tombstoned word ("坏词"),
            // - an OOV English typo ("daachrse").
            mem.learn_commit(
                Some("前文"),
                &[
                    LearnedSegment { word: "好".into(), lang: Lang::Zh, syllables: s_hao.clone() },
                    LearnedSegment { word: "玩".into(), lang: Lang::Zh, syllables: s_wan.clone() },
                ],
                true,
            );
            let full_haowan = parse_pinyin_sequence("hao wan").unwrap();
            assert!(mem.zh_unigram_boost(&full_haowan, "好玩") > 0.5);
            assert!(mem.zh_unigram_boost(&s_hao, "好") > hao_before);
            assert!(mem.bigram_boost("前文", "好") > 0.5);
            assert!(mem.bigram_boost("好", "玩") > 0.5);

            // Undo must restore every single touched entry and tick bit-for-bit.
            assert!(mem.undo_last_commit());
            assert!(!mem.undo_last_commit()); // second undo is a no-op
            assert_eq!(mem.now_tick(), tick_before);
            assert!((mem.zh_unigram_boost(&s_hao, "好") - hao_before).abs() < 1e-6);
            assert_eq!(mem.zh_unigram_boost(&s_wan, "玩"), 0.0);
            assert_eq!(mem.zh_unigram_boost(&full_haowan, "好玩"), 0.0);
            assert!(mem
                .lookup_zh_initials(pack_syllable_initials(&full_haowan).unwrap())
                .is_empty());
            assert_eq!(mem.bigram_boost("前文", "好"), 0.0);
            assert_eq!(mem.bigram_boost("好", "玩"), 0.0);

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
            assert!(mem.en_unigram_boost("daachrse") > 0.5);

            assert!(mem.undo_last_commit());
            assert_eq!(mem.now_tick(), tick_before);
            assert_eq!(mem.zh_unigram_boost(&s_wo, "我"), 0.0);
            assert_eq!(mem.zh_unigram_boost(&s_ai, "爱"), 0.0);
            assert_eq!(mem.zh_unigram_boost(&s_bad, "坏词"), 0.0);
            assert_eq!(mem.en_unigram_boost("daachrse"), 0.0);
            assert!(mem.is_tombstoned("坏词"));
        }

        // Reopen WAL from disk: none of the undone entries may have been written.
        let reopened = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
        assert!(reopened.zh_unigram_boost(&s_hao, "好") > 0.5);
        assert!(reopened.is_tombstoned("坏词"));
        assert_eq!(reopened.zh_unigram_boost(&s_wan, "玩"), 0.0);
        assert_eq!(reopened.zh_unigram_boost(&s_wo, "我"), 0.0);
        assert_eq!(reopened.en_unigram_boost("daachrse"), 0.0);
        assert_eq!(reopened.bigram_boost("前文", "好"), 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
