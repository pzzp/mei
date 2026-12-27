//! Stateful IME engine & composition session (partial commit with context
//! propagation, pagination, live config toggles, and online learning).

use crate::decoder::{
    decode, format_segments_text, needs_zh_en_space, Candidate, DecodeResult, DecoderConfig,
    Lexicon, TraceStep,
};
use crate::dict::{EnDict, ZhDict};
use crate::lm::StaticLm;
use crate::memory::{Lang, LearnedSegment, MemoryConfig, UserMemory};
use crate::syllable::{lookup_exact, FuzzyFlags};
use std::path::Path;

/// Tracks the single most recent learned commit so immediate Backspace deletions
/// in the host editor roll back its memory impact and keep context aligned.
struct RecentCommit {
    committed_text: String,
    remaining_chars: usize,
    segment_ends: Vec<(usize, String, Lang)>,
    prev_context: Option<(String, Lang)>,
    undone: bool,
}

/// Holds loaded read-only dictionaries, static LM, user dynamic memory, and decoder config.
pub struct Engine {
    pub sys_zh: ZhDict,
    ext_zh_names: Vec<String>,
    ext_zh_dicts: Vec<ZhDict>,
    pub en: Option<EnDict>,
    pub lm: Option<StaticLm>,
    pub memory: UserMemory,
    pub config: DecoderConfig,
    /// Last committed word across sessions for cross-sentence context.
    last_committed: Option<(String, Lang)>,
    /// Most recent learned commit eligible for Backspace-triggered rollback.
    recent_commit: Option<RecentCommit>,
}

impl Engine {
    pub fn new(
        sys_zh: ZhDict,
        en: Option<EnDict>,
        lm: Option<StaticLm>,
        memory: UserMemory,
        config: DecoderConfig,
    ) -> Self {
        Self {
            sys_zh,
            ext_zh_names: Vec::new(),
            ext_zh_dicts: Vec::new(),
            en,
            lm,
            memory,
            config,
            last_committed: None,
            recent_commit: None,
        }
    }

    /// Mounts a compiled third-party extension Chinese dictionary at runtime.
    pub fn mount_ext_dict(&mut self, name: impl Into<String>, dict: ZhDict) {
        let name = name.into();
        if let Some(idx) = self.ext_zh_names.iter().position(|n| n == &name) {
            self.ext_zh_dicts[idx] = dict;
        } else {
            self.ext_zh_names.push(name);
            self.ext_zh_dicts.push(dict);
        }
    }

    pub fn unmount_ext_dict(&mut self, name: &str) -> bool {
        if let Some(idx) = self.ext_zh_names.iter().position(|n| n == name) {
            self.ext_zh_names.remove(idx);
            self.ext_zh_dicts.remove(idx);
            true
        } else {
            false
        }
    }

    pub fn ext_dict_names(&self) -> &[String] {
        &self.ext_zh_names
    }

    pub fn set_fuzzy(&mut self, flags: FuzzyFlags) {
        self.config.dag.fuzzy = flags;
    }

    pub fn set_auto_space(&mut self, enabled: bool) {
        self.config.auto_space_zh_en = enabled;
    }

    /// Confirms any pending commit and resets cross-sentence context
    /// (call on punctuation, newline, non-learned text insertion, or cursor jump).
    pub fn reset_context(&mut self) {
        self.memory.confirm_last_commit();
        self.recent_commit = None;
        self.last_committed = None;
    }

    /// Notifies the engine that the user deleted `deleted_chars` characters immediately
    /// after committing (while not composing).
    ///
    /// If those characters belong to the immediately preceding learned commit, its memory
    /// updates are rolled back bit-for-bit on the first deletion (preventing typos or
    /// accidental selections from polluting `UserMemory` or the WAL), returning the rolled-back
    /// committed text once. Subsequent backspaces through the same commit update cross-sentence
    /// context to the remaining intact prefix segment (or restore prior context once fully deleted).
    pub fn on_committed_backspace(&mut self, deleted_chars: usize) -> Option<String> {
        if deleted_chars == 0 {
            return None;
        }
        let Some(rc) = self.recent_commit.as_mut() else {
            self.last_committed = None;
            return None;
        };

        let mut undone_text = None;
        if !rc.undone {
            rc.undone = true;
            if self.memory.undo_last_commit() {
                undone_text = Some(rc.committed_text.clone());
            }
        }

        if deleted_chars < rc.remaining_chars {
            rc.remaining_chars -= deleted_chars;
            self.last_committed = rc
                .segment_ends
                .iter()
                .find(|(end, _, _)| *end == rc.remaining_chars)
                .map(|(_, word, lang)| (word.clone(), *lang));
        } else if deleted_chars == rc.remaining_chars {
            let prev = rc.prev_context.take();
            self.recent_commit = None;
            self.last_committed = prev;
        } else {
            self.recent_commit = None;
            self.last_committed = None;
        }

        undone_text
    }

    fn record_commit(
        &mut self,
        segments: &[LearnedSegment],
        auto_create_compound: bool,
    ) -> String {
        let auto_space = self.config.auto_space_zh_en;
        let mut committed_text = String::new();
        let mut segment_ends: Vec<(usize, String, Lang)> = Vec::with_capacity(segments.len());
        let mut prev_last: Option<char> = None;
        let mut char_pos = 0usize;

        for seg in segments {
            if seg.word.is_empty() {
                continue;
            }
            if auto_space
                && let (Some(prev), Some(next)) = (prev_last, seg.word.chars().next())
                && needs_zh_en_space(prev, next)
            {
                committed_text.push(' ');
                char_pos += 1;
            }
            committed_text.push_str(&seg.word);
            char_pos += seg.word.chars().count();
            prev_last = seg.word.chars().last();
            segment_ends.push((char_pos, seg.word.clone(), seg.lang));
        }

        let prev_context = self.last_committed.clone();
        self.memory.learn_commit(
            prev_context.as_ref().map(|(w, _)| w.as_str()),
            segments,
            auto_create_compound,
        );

        self.last_committed = segment_ends
            .last()
            .map(|(_, w, l)| (w.clone(), *l));
        self.recent_commit = (char_pos > 0).then_some(RecentCommit {
            committed_text: committed_text.clone(),
            remaining_chars: char_pos,
            segment_ends,
            prev_context,
            undone: false,
        });

        committed_text
    }

    pub fn open_memory<P: AsRef<Path>>(path: P, cfg: MemoryConfig) -> std::io::Result<UserMemory> {
        UserMemory::open(path, cfg)
    }

    pub fn decode_raw(&self, input: &str, prev_context: Option<(&str, Lang)>) -> DecodeResult {
        let lex = Lexicon {
            sys_zh: &self.sys_zh,
            ext_zhs: &self.ext_zh_dicts,
            en: self.en.as_ref(),
            lm: self.lm.as_ref(),
        };
        decode(input, prev_context, &lex, &self.memory, &self.config)
    }
}

/// Interactive composition session driving a single input turn.
#[derive(Debug, Clone)]
pub struct Session {
    /// Full raw ASCII buffer typed by the user.
    raw_input: String,
    /// Selection steps locked via partial commit: `(segments_chosen_in_step, consumed_offset_before)`.
    locked_steps: Vec<(Vec<LearnedSegment>, usize)>,
    /// Byte offset in `raw_input` already consumed by `locked_steps`.
    consumed_offset: usize,
    /// Current candidates for `&raw_input[consumed_offset..]`.
    candidates: Vec<Candidate>,
    last_elapsed_us: u64,
    last_lattice_edges: usize,
    last_trace: Vec<TraceStep>,
    /// Current pagination cursor.
    page: usize,
    page_size: usize,
    /// Currently highlighted index within the current page (`0..page_size`).
    highlighted: usize,
}

impl Default for Session {
    fn default() -> Self {
        Self::new(7)
    }
}

impl Session {
    pub fn new(page_size: usize) -> Self {
        Self {
            raw_input: String::new(),
            locked_steps: Vec::new(),
            consumed_offset: 0,
            candidates: Vec::new(),
            last_elapsed_us: 0,
            last_lattice_edges: 0,
            last_trace: Vec::new(),
            page: 0,
            page_size: page_size.max(1),
            highlighted: 0,
        }
    }

    #[inline]
    pub fn is_composing(&self) -> bool {
        !self.raw_input.is_empty()
    }

    #[inline]
    pub fn raw_input(&self) -> &str {
        &self.raw_input
    }

    #[inline]
    pub fn remaining_input(&self) -> &str {
        &self.raw_input[self.consumed_offset..]
    }

    /// Text of locked prefix segments so far.
    pub fn locked_text(&self, auto_space: bool) -> String {
        let words: Vec<&str> = self
            .locked_steps
            .iter()
            .flat_map(|(segs, _)| segs.iter().map(|s| s.word.as_str()))
            .collect();
        format_segments_text(&words, auto_space)
    }

    /// Preedit string shown inline (locked segments + remaining raw pinyin).
    pub fn preedit_display(&self, auto_space: bool) -> String {
        let locked = self.locked_text(auto_space);
        let rem = self.remaining_input();
        if locked.is_empty() {
            rem.to_string()
        } else if rem.is_empty() {
            locked
        } else {
            format!("{locked} {rem}")
        }
    }

    #[inline]
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    #[inline]
    pub fn page(&self) -> usize {
        self.page
    }

    #[inline]
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    #[inline]
    pub fn page_count(&self) -> usize {
        if self.candidates.is_empty() {
            0
        } else {
            self.candidates.len().div_ceil(self.page_size)
        }
    }

    #[inline]
    pub fn highlighted_in_page(&self) -> usize {
        self.highlighted
    }

    #[inline]
    pub fn highlighted_global_index(&self) -> Option<usize> {
        let idx = self.page * self.page_size + self.highlighted;
        (idx < self.candidates.len()).then_some(idx)
    }

    pub fn current_page_candidates(&self) -> &[Candidate] {
        let start = self.page * self.page_size;
        if start >= self.candidates.len() {
            &[]
        } else {
            let end = (start + self.page_size).min(self.candidates.len());
            &self.candidates[start..end]
        }
    }

    #[inline]
    pub fn last_elapsed_us(&self) -> u64 {
        self.last_elapsed_us
    }

    #[inline]
    pub fn last_lattice_edges(&self) -> usize {
        self.last_lattice_edges
    }

    #[inline]
    pub fn last_trace(&self) -> &[TraceStep] {
        &self.last_trace
    }

    /// Appends one ASCII composing character within `MAX_INPUT_LEN` and refreshes candidates.
    pub fn push_char(&mut self, ch: char, engine: &Engine) {
        if !ch.is_ascii() || self.raw_input.len() + ch.len_utf8() > crate::dag::MAX_INPUT_LEN {
            return;
        }
        self.raw_input.push(ch);
        self.redecode(engine);
    }

    /// Handles Backspace: first unlocks the entire last partial selection step if any,
    /// otherwise deletes the last ASCII character.
    pub fn backspace(&mut self, engine: &Engine) {
        if let Some((_, consumed_before)) = self.locked_steps.pop() {
            self.consumed_offset = consumed_before;
            self.redecode(engine);
            return;
        }
        if self.raw_input.pop().is_some() {
            self.redecode(engine);
        }
    }

    pub fn clear(&mut self) {
        self.raw_input.clear();
        self.locked_steps.clear();
        self.consumed_offset = 0;
        self.candidates.clear();
        self.page = 0;
        self.highlighted = 0;
        self.last_trace.clear();
    }

    pub fn next_page(&mut self) {
        if self.page + 1 < self.page_count() {
            self.page += 1;
            self.highlighted = 0;
        }
    }

    pub fn prev_page(&mut self) {
        if self.page > 0 {
            self.page -= 1;
            self.highlighted = 0;
        }
    }

    pub fn move_highlight(&mut self, delta: isize) {
        let cur_len = self.current_page_candidates().len();
        if cur_len == 0 {
            return;
        }
        let next = self.highlighted as isize + delta;
        if next < 0 {
            if self.page > 0 {
                self.page -= 1;
                self.highlighted = self.current_page_candidates().len().saturating_sub(1);
            }
        } else if next as usize >= cur_len {
            if self.page + 1 < self.page_count() {
                self.page += 1;
                self.highlighted = 0;
            }
        } else {
            self.highlighted = next as usize;
        }
    }

    /// Selects the candidate at `index_in_page` (`0..page_size`).
    /// Returns `Some(committed_text)` when the entire input is consumed and committed,
    /// or `None` when it was a partial prefix selection (continuing composition) or out of range.
    pub fn select_in_page(&mut self, index_in_page: usize, engine: &mut Engine) -> Option<String> {
        if index_in_page >= self.page_size {
            return None;
        }
        let global_idx = self.page * self.page_size + index_in_page;
        self.select_global(global_idx, engine)
    }

    /// Selects the currently highlighted candidate (e.g. on `Space`).
    pub fn select_highlighted(&mut self, engine: &mut Engine) -> Option<String> {
        let idx = self.highlighted_global_index()?;
        self.select_global(idx, engine)
    }

    /// Commits the entire remaining composition immediately (e.g. on punctuation key):
    /// picks the highlighted candidate if it covers the whole remaining buffer,
    /// otherwise picks the Top-1 full candidate so punctuation never precedes preedit.
    pub fn commit_complete(&mut self, engine: &mut Engine) -> Option<String> {
        if !self.is_composing() {
            return None;
        }
        let rem_len = self.remaining_input().len();
        let chosen_idx = self
            .highlighted_global_index()
            .filter(|&i| self.candidates[i].consumed_bytes >= rem_len)
            .or_else(|| {
                self.candidates
                    .iter()
                    .position(|c| c.consumed_bytes >= rem_len)
            });
        if let Some(idx) = chosen_idx {
            self.select_global(idx, engine)
        } else {
            self.commit_raw_without_learning(engine)
        }
    }

    pub fn select_global(&mut self, global_idx: usize, engine: &mut Engine) -> Option<String> {
        let cand = self.candidates.get(global_idx)?.clone();
        let prev_offset = self.consumed_offset;
        let mut next_offset = prev_offset + cand.consumed_bytes;
        while next_offset < self.raw_input.len()
            && self.raw_input.as_bytes()[next_offset] == b'\''
        {
            next_offset += 1;
        }

        self.locked_steps.push((cand.segments, prev_offset));
        self.consumed_offset = next_offset;

        if self.consumed_offset >= self.raw_input.len() {
            Some(self.finalize_commit(engine))
        } else {
            self.redecode(engine);
            None
        }
    }

    /// Commits the raw ASCII buffer verbatim (like pressing `Enter` in MS Pinyin)
    /// and learns it as an English word if it looks like a clean English/code token
    /// (excluding pure lowercase valid full-pinyin strings so accidental `Enter` presses
    /// never pollute the English lexicon).
    pub fn commit_raw(&mut self, engine: &mut Engine) -> Option<String> {
        if self.raw_input.is_empty() {
            return None;
        }
        let raw = self.raw_input.clone();
        if (2..=24).contains(&raw.len())
            && raw.bytes().any(|b| b.is_ascii_alphabetic())
            && raw.bytes().all(|b| {
                b.is_ascii_alphanumeric()
                    || matches!(b, b'-' | b'_' | b'+' | b'.' | b'#' | b'\'')
            })
            && !is_pure_valid_pinyin(&raw)
        {
            engine.record_commit(
                &[LearnedSegment {
                    word: raw.clone(),
                    lang: Lang::En,
                    syllables: Vec::new(),
                }],
                false,
            );
        } else {
            engine.reset_context();
        }
        self.clear();
        Some(raw)
    }

    /// Commits the raw ASCII buffer verbatim without writing to `UserMemory` or keeping
    /// cross-sentence context (for mode switches like `F1` or fallback commits).
    pub fn commit_raw_without_learning(&mut self, engine: &mut Engine) -> Option<String> {
        if self.raw_input.is_empty() {
            return None;
        }
        let raw = self.raw_input.clone();
        engine.reset_context();
        self.clear();
        Some(raw)
    }

    /// Deletes/forgets the currently highlighted single-word candidate from `UserMemory`
    /// using its raw underlying dictionary key (not space-formatted display text).
    /// Returns `None` if the highlighted candidate is a multi-segment sentence.
    pub fn forget_highlighted(&mut self, engine: &mut Engine) -> Option<String> {
        let idx = self.highlighted_global_index()?;
        let cand = &self.candidates[idx];
        if cand.segments.len() != 1 {
            return None;
        }
        let raw_word = cand.segments[0].word.clone();
        engine.recent_commit = None;
        engine.memory.forget_word(&raw_word);
        self.redecode(engine);
        Some(raw_word)
    }

    /// Forces a fresh decode (e.g. after toggling fuzzy pinyin or mounting a dict).
    pub fn redecode(&mut self, engine: &Engine) {
        self.page = 0;
        self.highlighted = 0;
        let rem = self.remaining_input();
        if rem.is_empty() {
            self.candidates.clear();
            self.last_trace.clear();
            return;
        }

        let prev_ctx = self
            .locked_steps
            .last()
            .and_then(|(segs, _)| segs.last())
            .map(|s| (s.word.as_str(), s.lang))
            .or_else(|| engine.last_committed.as_ref().map(|(w, l)| (w.as_str(), *l)));

        let res = engine.decode_raw(rem, prev_ctx);
        self.candidates = res.candidates;
        self.last_elapsed_us = res.elapsed_us;
        self.last_lattice_edges = res.lattice_edges;
        self.last_trace = res.top_trace;
    }

    fn finalize_commit(&mut self, engine: &mut Engine) -> String {
        let was_multi_step = self.locked_steps.len() >= 2;
        let segments: Vec<LearnedSegment> = self
            .locked_steps
            .iter()
            .flat_map(|(segs, _)| segs.iter().cloned())
            .collect();

        let committed_text = engine.record_commit(&segments, was_multi_step);
        self.clear();
        committed_text
    }
}

/// Returns `true` if `s` consists strictly of lowercase ASCII letters that can be
/// completely partitioned into exact canonical full-pinyin syllables.
fn is_pure_valid_pinyin(s: &str) -> bool {
    let bytes = s.as_bytes();
    let n = bytes.len();
    if n == 0 || n > 24 || !bytes.iter().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    let mut dp = [false; 25];
    dp[0] = true;
    for i in 0..n {
        if !dp[i] {
            continue;
        }
        let max_span = (n - i).min(6);
        for span in 1..=max_span {
            if lookup_exact(&s[i..i + span]).is_some() {
                dp[i + span] = true;
            }
        }
    }
    dp[n]
}
