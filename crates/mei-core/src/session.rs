//! Stateful IME engine & per-window composition session (partial commit with
//! context propagation, mid-edit preedit cursor & UTF-16 spans, input mode and
//! paired punctuation state machine, pagination, and commit-ID-bound rollback).

use crate::decoder::{
    decode_with_context, Candidate, CandidateKind, DecodeResult, DecoderConfig, Lexicon, LmBackend,
    TraceStep,
};
use crate::dict::{EnDict, ZhDict};
use crate::lm::StaticLm;
use crate::memory::{Lang, LearnedSegment, UserMemory, WalJob};
use crate::neural::{NeuralError, NeuralLm};
use crate::syllable::{lookup_exact, lookup_prefix_range, FuzzyFlags};
use crate::symbols::SymbolTable;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;

/// Maximum characters kept in `Session::neural_context` before clause-aligned prefix trimming
/// (aligned to `docs/neural-lm-architecture.md` §5.1 so multi-segment `locked_steps` and
/// multi-byte characters never hit the 224-token `prepare_context` boundary mid-composition).
const NEURAL_CONTEXT_HIGH_WATER_CHARS: usize = 192;
const NEURAL_CONTEXT_TRIM_TARGET_CHARS: usize = 136;
const NEURAL_CONTEXT_TRIM_MIN_CHARS: usize = 112;
const NEURAL_CONTEXT_TRIM_MAX_CHARS: usize = 156;

/// Returns the number of UTF-16 code units required to encode `s` (for Windows TSF ACP offsets).
#[inline]
pub fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

/// Per-window input mode controlling IME composition vs direct ASCII pass-through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    Zh,
    En,
}

/// Structured preedit snapshot with byte and UTF-16 code-unit offsets
/// (ready for Windows TSF `TS_SELECTION_ACP` and `TF_DISPLAYATTRIBUTE`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreeditView {
    /// Full inline preedit string (`locked` + optional separator space + `remaining`).
    pub text: String,
    /// Byte length of the locked prefix inside `text` (excluding any separator space).
    pub locked_bytes: usize,
    /// UTF-16 code-unit length of the locked prefix inside `text` (excluding any separator space).
    pub locked_utf16: usize,
    /// Cursor byte offset inside `text`.
    pub cursor_bytes: usize,
    /// Cursor UTF-16 code-unit offset inside `text`.
    pub cursor_utf16: usize,
    /// Total UTF-16 code-unit length of `text`.
    pub total_utf16: usize,
    /// UTF-16 code-unit spans `(start, end)` inside `text` for each segment of the active
    /// (highlighted, or Top-1) candidate covering the remaining input.
    pub remaining_segment_spans_utf16: Vec<(usize, usize)>,
}

/// Tracks a session's single most recent learned commit so immediate Backspace deletions
/// roll back only that exact `commit_id` and keep cross-sentence context aligned.
#[derive(Debug, Clone)]
struct RecentCommit {
    commit_id: u64,
    committed_text: String,
    remaining_chars: usize,
    remaining_utf16: usize,
    segment_ends_chars: Vec<(usize, String, Lang)>,
    segment_ends_utf16: Vec<(usize, String, Lang)>,
    prev_history: Vec<(String, Lang)>,
    undone: bool,
}

/// Error returned when switching `Engine` between `LmBackend::Ngram` and `LmBackend::Neural`
/// fails to open or validate the target on-disk model image, or when `LmBackend::Neural` is
/// requested without any neural GGUF model configured.
#[derive(Debug)]
pub enum LmBackendError {
    NeuralUnavailable,
    Neural(NeuralError),
    Static(crate::format::FormatError),
}

impl std::fmt::Display for LmBackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NeuralUnavailable => write!(f, "no neural GGUF language model configured"),
            Self::Neural(e) => write!(f, "{e}"),
            Self::Static(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for LmBackendError {}

impl From<NeuralError> for LmBackendError {
    fn from(e: NeuralError) -> Self {
        Self::Neural(e)
    }
}

impl From<crate::format::FormatError> for LmBackendError {
    fn from(e: crate::format::FormatError) -> Self {
        Self::Static(e)
    }
}
/// Holds shared read-only dictionaries, static LM, user dynamic memory, and decoder config.
/// Per-window editing state (`last_committed`, `recent_commit`, input mode, quotes, cursor)
/// lives exclusively in `Session` so multiple windows/clients can safely share one `Engine`.
pub struct Engine {
    pub sys_zh: ZhDict,
    ext_zh_names: Vec<String>,
    ext_zh_dicts: Vec<ZhDict>,
    pub en: Option<EnDict>,
    pub lm: Option<StaticLm>,
    /// Discovered on-disk 3-gram `zh_lm.meilm` path loaded lazily upon switching to
    /// `LmBackend::Ngram` when the engine boots directly in `LmBackend::Neural` mode
    /// (saving ~80 MiB of startup I/O and RSS).
    static_lm_path: Option<PathBuf>,
    pub neural_lm: Option<Arc<NeuralLm>>,
    /// Discovered on-disk GGUF path loaded lazily upon switching to `LmBackend::Neural`
    /// so default `LmBackend::Ngram` pays zero GGUF startup I/O or RAM.
    neural_model_path: Option<PathBuf>,
    pub symbols: Option<SymbolTable>,
    memory: UserMemory,
    pub config: DecoderConfig,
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
            static_lm_path: None,
            neural_lm: None,
            neural_model_path: None,
            symbols: None,
            memory,
            config,
        }
    }

    pub fn set_symbols(&mut self, symbols: Option<SymbolTable>) {
        self.symbols = symbols;
    }

    pub fn set_static_lm_path(&mut self, path: Option<PathBuf>) {
        self.static_lm_path = path;
    }

    /// Returns `true` when either `StaticLm` is already resident or `zh_lm.meilm` is registered
    /// for on-demand loading upon switching to `LmBackend::Ngram`.
    #[inline]
    pub fn has_static_lm(&self) -> bool {
        self.lm.is_some() || self.static_lm_path.is_some()
    }

    /// Materializes any registered lazy `static_lm_path` into `self.lm`.
    /// Preserves `self.static_lm_path` on transient I/O or validation failure for retry.
    pub fn ensure_static_lm(&mut self) -> Result<bool, crate::format::FormatError> {
        if self.lm.is_some() {
            return Ok(true);
        }
        let Some(path) = self.static_lm_path.as_deref() else {
            return Ok(false);
        };
        let lm = StaticLm::open(path)?;
        self.static_lm_path = None;
        self.lm = Some(lm);
        Ok(true)
    }

    pub fn set_neural_lm(&mut self, neural_lm: Option<Arc<NeuralLm>>) {
        if let Some(ref lm) = neural_lm {
            self.neural_model_path = None;
            crate::decoder::bind_neural_cache(lm);
        }
        self.neural_lm = neural_lm;
    }

    pub fn set_neural_model_path(&mut self, path: Option<PathBuf>) {
        self.neural_model_path = path;
    }

    /// Returns `true` when either a `NeuralLm` is already loaded or a GGUF file is registered
    /// for lazy loading upon switching to `LmBackend::Neural`.
    #[inline]
    pub fn has_neural_lm(&self) -> bool {
        self.neural_lm.is_some() || self.neural_model_path.is_some()
    }

    /// Materializes any registered lazy `neural_model_path` into `self.neural_lm`.
    /// Preserves `self.neural_model_path` on transient I/O or validation failure so retrying
    /// after unlocking or replacing `zh_neural.gguf` succeeds without restarting the daemon.
    pub fn ensure_neural_lm(&mut self) -> Result<bool, NeuralError> {
        if self.neural_lm.is_some() {
            return Ok(true);
        }
        let Some(path) = self.neural_model_path.as_deref() else {
            return Ok(false);
        };
        let lm = Arc::new(NeuralLm::open(path)?);
        crate::decoder::bind_neural_cache(&lm);
        self.neural_model_path = None;
        self.neural_lm = Some(lm);
        Ok(true)
    }

    #[inline]
    pub fn lm_backend(&self) -> LmBackend {
        self.config.lm_backend
    }

    pub fn try_set_lm_backend(&mut self, backend: LmBackend) -> Result<(), LmBackendError> {
        if backend == LmBackend::Neural {
            match self.ensure_neural_lm() {
                Ok(true) => {
                    self.config.lm_backend = LmBackend::Neural;
                    Ok(())
                }
                Ok(false) => {
                    let _ = self.ensure_static_lm();
                    self.config.lm_backend = LmBackend::Ngram;
                    Err(LmBackendError::NeuralUnavailable)
                }
                Err(e) => {
                    let _ = self.ensure_static_lm();
                    self.config.lm_backend = LmBackend::Ngram;
                    Err(LmBackendError::Neural(e))
                }
            }
        } else {
            self.ensure_static_lm()?;
            self.config.lm_backend = LmBackend::Ngram;
            Ok(())
        }
    }

    pub fn set_lm_backend(&mut self, backend: LmBackend) {
        let _ = self.try_set_lm_backend(backend);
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

    #[inline]
    pub fn memory(&self) -> &UserMemory {
        &self.memory
    }

    pub fn forget_word(&mut self, word: &str) {
        self.memory.forget_word(word);
    }

    pub fn flush_memory(&mut self) -> io::Result<()> {
        self.memory.flush()
    }

    /// See `UserMemory::take_wal_job` (for hosts persisting outside their engine lock).
    pub fn take_wal_job(&mut self) -> Option<WalJob> {
        self.memory.take_wal_job()
    }

    pub fn restore_wal_job(&mut self, job: WalJob) {
        self.memory.restore_wal_job(job);
    }

    pub fn compact_memory(&mut self) -> io::Result<()> {
        self.memory.compact()
    }

    pub fn confirm_pending_commit(&mut self) {
        self.memory.confirm_last_commit();
    }

    pub fn learn_commit(
        &mut self,
        prev_context: Option<&str>,
        segments: &[LearnedSegment],
        auto_create_compound: bool,
    ) -> Option<u64> {
        self.memory
            .learn_commit(prev_context, segments, auto_create_compound)
    }

    pub fn undo_commit(&mut self, commit_id: u64) -> bool {
        self.memory.undo_commit(commit_id)
    }

    /// Pre-warms `context_text` in the active thread's `NeuralKvCache` when `LmBackend::Neural`
    /// is active (`0 ns` no-op in `LmBackend::Ngram`).
    pub fn warm_neural_context(&self, context_text: &str) {
        if self.config.lm_backend == LmBackend::Neural
            && let Some(nlm) = self.neural_lm.as_deref()
        {
            crate::decoder::warm_neural_context(nlm, context_text);
        }
    }

    pub fn decode_raw(&self, input: &str, prev_context: Option<(&str, Lang)>) -> DecodeResult {
        self.decode_raw_with_history(input, prev_context.as_slice())
    }

    pub fn decode_raw_with_history(
        &self,
        input: &str,
        prev_history: &[(&str, Lang)],
    ) -> DecodeResult {
        self.decode_raw_with_context(input, prev_history, "")
    }

    pub fn decode_raw_with_context(
        &self,
        input: &str,
        prev_history: &[(&str, Lang)],
        context_text: &str,
    ) -> DecodeResult {
        let lex = Lexicon {
            sys_zh: &self.sys_zh,
            ext_zhs: &self.ext_zh_dicts,
            en: self.en.as_ref(),
            lm: self.lm.as_ref(),
            neural_lm: self.neural_lm.as_deref(),
            symbols: self.symbols.as_ref(),
        };
        decode_with_context(
            input,
            prev_history,
            context_text,
            &lex,
            &self.memory,
            &self.config,
        )
    }
}

/// Interactive per-window composition session holding isolated editing context,
/// preedit cursor, input mode, paired punctuation state, and rollback tracking.
#[derive(Debug, Clone)]
pub struct Session {
    /// Full raw ASCII buffer typed by the user.
    raw_input: String,
    /// Selection steps locked via partial commit: `(segments_chosen_in_step, consumed_offset_before)`.
    locked_steps: Vec<(Vec<LearnedSegment>, usize)>,
    /// Byte offset in `raw_input` already consumed by `locked_steps`.
    consumed_offset: usize,
    /// Byte cursor inside `raw_input`, always kept within `consumed_offset..=raw_input.len()`.
    cursor: usize,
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
    /// Last 0..=2 committed words in this window (`[oldest..newest]`) for cross-sentence
    /// 2-gram/3-gram LM conditioning and user 2-gram learning.
    committed_history: Vec<(String, Lang)>,
    /// Rolling multi-clause committed character context (including Chinese punctuation)
    /// for `NeuralLm` (`Mei-15M`) Prefix-Trie KV-Cache reuse.
    neural_context: String,
    /// Most recent learned commit in this window eligible for Backspace rollback.
    recent_commit: Option<RecentCommit>,
    /// Per-window input mode (`Zh` vs `En`).
    input_mode: InputMode,
    /// Whether Chinese full-width punctuation mapping is enabled in `Zh` mode.
    full_width_punct: bool,
    /// Quote pairing state for `"` (`“` / `”`) and `'` (`‘` / `’`).
    double_quote_open: bool,
    single_quote_open: bool,
    /// Whether the immediately preceding committed/direct character was an ASCII digit
    /// (keeps `.` and `:` half-width for decimals/times like `3.14` and `12:30`).
    last_was_digit: bool,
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
            cursor: 0,
            candidates: Vec::new(),
            last_elapsed_us: 0,
            last_lattice_edges: 0,
            last_trace: Vec::new(),
            page: 0,
            page_size: page_size.max(1),
            highlighted: 0,
            committed_history: Vec::with_capacity(2),
            neural_context: String::new(),
            recent_commit: None,
            input_mode: InputMode::Zh,
            full_width_punct: true,
            double_quote_open: false,
            single_quote_open: false,
            last_was_digit: false,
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

    #[inline]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    #[inline]
    pub fn input_mode(&self) -> InputMode {
        self.input_mode
    }

    pub fn set_input_mode(&mut self, mode: InputMode, engine: &mut Engine) {
        if self.input_mode != mode {
            self.input_mode = mode;
            self.reset_context(engine);
        }
    }

    pub fn toggle_input_mode(&mut self, engine: &mut Engine) -> InputMode {
        let next = match self.input_mode {
            InputMode::Zh => InputMode::En,
            InputMode::En => InputMode::Zh,
        };
        self.set_input_mode(next, engine);
        next
    }

    #[inline]
    pub fn full_width_punct(&self) -> bool {
        self.full_width_punct
    }

    pub fn set_full_width_punct(&mut self, enabled: bool) {
        self.full_width_punct = enabled;
    }

    /// Records a directly passed-through character while idle: closes n-gram word context,
    /// updates digit-adjacency, and appends printable text to `neural_context` (or clears
    /// on newline/control characters).
    pub fn note_direct_text(&mut self, ch: char, engine: &mut Engine) {
        if ch == '\n' || ch == '\r' || ch.is_control() {
            self.reset_context(engine);
            return;
        }
        engine.confirm_pending_commit();
        self.recent_commit = None;
        self.committed_history.clear();
        self.last_was_digit = ch.is_ascii_digit();
        let mut buf = [0u8; 4];
        self.append_neural_context(ch.encode_utf8(&mut buf));
    }

    /// Records committed punctuation (`，`, `。`, `？`, etc.): closes n-gram word context
    /// while preserving and extending `neural_context` across clauses.
    pub fn note_committed_punct(&mut self, punct: &str, engine: &mut Engine) {
        engine.confirm_pending_commit();
        self.recent_commit = None;
        self.committed_history.clear();
        self.last_was_digit = false;
        self.append_neural_context(punct);
    }

    #[inline]
    pub fn neural_context(&self) -> &str {
        &self.neural_context
    }

    /// Pure side-effect-free predicate matching `map_punctuation` (used by TSF `OnTestKeyDown`).
    pub fn would_map_punctuation(&self, ch: char) -> bool {
        if self.input_mode == InputMode::En || !self.full_width_punct {
            return false;
        }
        if self.last_was_digit && matches!(ch, '.' | ':') {
            return false;
        }
        matches!(
            ch,
            ',' | '.'
                | '?'
                | '!'
                | ';'
                | ':'
                | '('
                | ')'
                | '['
                | ']'
                | '<'
                | '>'
                | '\\'
                | '^'
                | '_'
                | '~'
                | '$'
                | '"'
                | '\''
        )
    }

    /// Maps an ASCII punctuation key according to this session's input mode, full-width
    /// setting, digit guard (`3.14` / `12:30`), and paired quote state (`“”` / `‘’`).
    /// Returns `None` when the key should pass through verbatim.
    pub fn map_punctuation(&mut self, ch: char) -> Option<&'static str> {
        if !self.would_map_punctuation(ch) {
            self.last_was_digit = ch.is_ascii_digit();
            return None;
        }
        let mapped = match ch {
            ',' => "，",
            '.' => "。",
            '?' => "？",
            '!' => "！",
            ';' => "；",
            ':' => "：",
            '(' => "（",
            ')' => "）",
            '[' => "【",
            ']' => "】",
            '<' => "《",
            '>' => "》",
            '\\' => "、",
            '^' => "……",
            '_' => "——",
            '~' => "～",
            '$' => "￥",
            '"' => {
                let s = if self.double_quote_open { "”" } else { "“" };
                self.double_quote_open = !self.double_quote_open;
                s
            }
            '\'' => {
                let s = if self.single_quote_open { "’" } else { "‘" };
                self.single_quote_open = !self.single_quote_open;
                s
            }
            _ => unreachable!("guarded by would_map_punctuation"),
        };
        self.last_was_digit = false;
        Some(mapped)
    }

    /// Confirms any pending memory commit and resets this session's cross-sentence context,
    /// rollback window, and digit-adjacency state (e.g. on newline, mode switch, or cursor jump).
    pub fn reset_context(&mut self, engine: &mut Engine) {
        engine.confirm_pending_commit();
        self.recent_commit = None;
        self.committed_history.clear();
        self.neural_context.clear();
        self.last_was_digit = false;
    }

    /// Handles window focus loss: clears active composition, closes the rollback window,
    /// and clears this session's context (persistence is left to the memory's owner).
    pub fn on_focus_lost(&mut self, engine: &mut Engine) {
        self.clear();
        self.reset_context(engine);
    }

    /// Notifies this session that the user deleted `deleted_chars` Unicode scalar values
    /// immediately after committing (while not composing). Rolls back only this session's
    /// exact `commit_id` on the first deletion and aligns cross-sentence context.
    pub fn on_committed_backspace(
        &mut self,
        deleted_chars: usize,
        engine: &mut Engine,
    ) -> Option<String> {
        self.apply_committed_backspace(deleted_chars, false, engine)
    }

    /// UTF-16 code-unit counterpart of `on_committed_backspace` for Windows TSF `ITfTextEditSink`.
    pub fn on_committed_backspace_utf16(
        &mut self,
        deleted_utf16: usize,
        engine: &mut Engine,
    ) -> Option<String> {
        self.apply_committed_backspace(deleted_utf16, true, engine)
    }

    fn apply_committed_backspace(
        &mut self,
        deleted: usize,
        use_utf16: bool,
        engine: &mut Engine,
    ) -> Option<String> {
        if deleted == 0 {
            return None;
        }
        self.last_was_digit = false;
        self.trim_neural_context_tail(deleted, use_utf16);
        let Some(rc) = self.recent_commit.as_mut() else {
            self.committed_history.clear();
            return None;
        };

        let mut undone_text = None;
        if !rc.undone {
            rc.undone = true;
            if engine.undo_commit(rc.commit_id) {
                undone_text = Some(rc.committed_text.clone());
            }
        }

        let (remaining, ends) = if use_utf16 {
            (&mut rc.remaining_utf16, &rc.segment_ends_utf16)
        } else {
            (&mut rc.remaining_chars, &rc.segment_ends_chars)
        };

        if deleted < *remaining {
            *remaining -= deleted;
            let cur = *remaining;
            self.committed_history.clear();
            if let Some(idx) = ends.iter().position(|(end, _, _)| *end == cur) {
                for (word, lang) in rc
                    .prev_history
                    .iter()
                    .map(|(w, l)| (w, *l))
                    .chain(ends[..=idx].iter().map(|(_, w, l)| (w, *l)))
                {
                    if self.committed_history.len() >= 2 {
                        self.committed_history.remove(0);
                    }
                    self.committed_history.push((word.clone(), lang));
                }
            }
        } else if deleted == *remaining {
            let prev = std::mem::take(&mut rc.prev_history);
            self.recent_commit = None;
            self.committed_history = prev;
        } else {
            self.recent_commit = None;
            self.committed_history.clear();
        }

        undone_text
    }

    /// Text of locked prefix segments so far.
    pub fn locked_text(&self) -> String {
        let mut out = String::new();
        for (segs, _) in &self.locked_steps {
            for s in segs {
                out.push_str(&s.word);
            }
        }
        out
    }

    /// Preedit string shown inline (locked segments + remaining raw pinyin).
    pub fn preedit_display(&self) -> String {
        let locked = self.locked_text();
        let rem = self.remaining_input();
        if locked.is_empty() {
            rem.to_string()
        } else if rem.is_empty() {
            locked
        } else {
            format!("{locked} {rem}")
        }
    }

    /// Returns a structured preedit view with exact byte and UTF-16 code-unit offsets
    /// (cursor position and active candidate's remaining segment spans).
    pub fn preedit_view(&self) -> PreeditView {
        let locked = self.locked_text();
        let rem = self.remaining_input();
        let locked_bytes = locked.len();
        let locked_utf16 = utf16_len(&locked);

        let (text, rem_start_bytes, rem_start_utf16) = if locked.is_empty() {
            (rem.to_string(), 0, 0)
        } else if rem.is_empty() {
            (locked, locked_bytes, locked_utf16)
        } else {
            (format!("{locked} {rem}"), locked_bytes + 1, locked_utf16 + 1)
        };

        let cursor_in_rem = self
            .cursor
            .saturating_sub(self.consumed_offset)
            .min(rem.len());
        let cursor_bytes = rem_start_bytes + cursor_in_rem;
        let cursor_utf16 = rem_start_utf16 + utf16_len(&rem[..cursor_in_rem]);
        let total_utf16 = utf16_len(&text);

        let active_cand = self
            .highlighted_global_index()
            .and_then(|i| self.candidates.get(i))
            .or_else(|| self.candidates.first());
        let remaining_segment_spans_utf16 = active_cand
            .map(|cand| {
                cand.segment_spans
                    .iter()
                    .map(|&(s, e)| {
                        let s = s.min(rem.len());
                        let e = e.min(rem.len());
                        (
                            rem_start_utf16 + utf16_len(&rem[..s]),
                            rem_start_utf16 + utf16_len(&rem[..e]),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();

        PreeditView {
            text,
            locked_bytes,
            locked_utf16,
            cursor_bytes,
            cursor_utf16,
            total_utf16,
            remaining_segment_spans_utf16,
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

    pub fn set_page_size(&mut self, page_size: usize) {
        let clamped = page_size.clamp(1, 9);
        if self.page_size != clamped {
            self.page_size = clamped;
            self.page = 0;
            self.highlighted = 0;
        }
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

    /// Inserts one ASCII composing character at `cursor` within `MAX_INPUT_LEN`
    /// and refreshes candidates.
    pub fn push_char(&mut self, ch: char, engine: &Engine) {
        if !ch.is_ascii() || self.raw_input.len() + ch.len_utf8() > crate::dag::MAX_INPUT_LEN {
            return;
        }
        self.raw_input.insert(self.cursor, ch);
        self.cursor += 1;
        self.redecode(engine);
    }

    /// Handles Backspace during composition:
    /// - Mid-edit inside remaining input (`consumed_offset < cursor < raw_input.len()`):
    ///   deletes the character immediately before `cursor`.
    /// - Otherwise, if any partial selection step is locked: unlocks the last locked step.
    /// - Otherwise, if `cursor > consumed_offset`: deletes the tail ASCII character.
    pub fn backspace(&mut self, engine: &Engine) {
        if self.cursor > self.consumed_offset && self.cursor < self.raw_input.len() {
            self.cursor -= 1;
            self.raw_input.remove(self.cursor);
            self.redecode(engine);
            return;
        }
        if let Some((_, consumed_before)) = self.locked_steps.pop() {
            self.consumed_offset = consumed_before;
            self.redecode(engine);
            return;
        }
        if self.cursor > self.consumed_offset && self.raw_input.pop().is_some() {
            self.cursor = self.raw_input.len();
            self.redecode(engine);
        }
    }

    /// Forward-deletes the character at `cursor` (if any) and refreshes candidates.
    pub fn delete_forward(&mut self, engine: &Engine) {
        if self.cursor < self.raw_input.len() {
            self.raw_input.remove(self.cursor);
            self.redecode(engine);
        }
    }

    /// Moves the preedit cursor within `consumed_offset..=raw_input.len()`.
    pub fn move_cursor(&mut self, delta: isize) {
        self.cursor = (self.cursor as isize + delta)
            .clamp(self.consumed_offset as isize, self.raw_input.len() as isize)
            as usize;
    }

    pub fn move_cursor_home(&mut self) {
        self.cursor = self.consumed_offset;
    }

    pub fn move_cursor_end(&mut self) {
        self.cursor = self.raw_input.len();
    }

    pub fn clear(&mut self) {
        self.raw_input.clear();
        self.locked_steps.clear();
        self.consumed_offset = 0;
        self.cursor = 0;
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
        if cand.kind == CandidateKind::Symbol {
            // Symbols & emojis commit verbatim without polluting `UserMemory` or 2-gram context.
            let committed = self.format_with_locked(&cand.text);
            engine.confirm_pending_commit();
            self.recent_commit = None;
            self.committed_history.clear();
            self.last_was_digit = false;
            self.append_neural_context(&committed);
            self.clear();
            return Some(committed);
        }
        if cand.kind == CandidateKind::RawAscii {
            // The raw candidate is the verbatim remaining buffer: same contract as `Enter`,
            // including the `is_learnable_en_token` guard on English learning.
            return self.commit_raw(engine);
        }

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
            self.cursor = self.raw_input.len();
            self.redecode(engine);
            None
        }
    }

    /// Commits the remaining raw ASCII buffer verbatim (like pressing `Enter` in MS Pinyin).
    /// Any already-locked prefix segments are preserved and merged cleanly; only the
    /// remaining tail is checked for English-word learning (excluding pure valid pinyin
    /// including apostrophe separators such as `xi'an`).
    pub fn commit_raw(&mut self, engine: &mut Engine) -> Option<String> {
        if self.raw_input.is_empty() {
            return None;
        }
        let rem = self.remaining_input().to_string();
        if rem.is_empty() && !self.locked_steps.is_empty() {
            return Some(self.finalize_commit(engine));
        }

        if is_learnable_en_token(&rem) {
            let mut segments: Vec<LearnedSegment> = self
                .locked_steps
                .iter()
                .flat_map(|(segs, _)| segs.iter().cloned())
                .collect();
            segments.push(LearnedSegment {
                word: rem,
                lang: Lang::En,
                syllables: Vec::new(),
            });
            let committed = self.record_commit(engine, &segments, false);
            self.clear();
            Some(committed)
        } else {
            let committed = self.format_with_locked(&rem);
            engine.confirm_pending_commit();
            self.recent_commit = None;
            self.committed_history.clear();
            self.last_was_digit = committed.chars().last().is_some_and(|c| c.is_ascii_digit());
            self.append_neural_context(&committed);
            self.clear();
            Some(committed)
        }
    }

    /// Commits locked prefix segments + remaining raw ASCII buffer verbatim without writing
    /// to `UserMemory` or keeping cross-sentence context (for mode switches or fallbacks).
    pub fn commit_raw_without_learning(&mut self, engine: &mut Engine) -> Option<String> {
        if self.raw_input.is_empty() {
            return None;
        }
        let committed = self.format_with_locked(self.remaining_input());
        self.reset_context(engine);
        self.last_was_digit = committed.chars().last().is_some_and(|c| c.is_ascii_digit());
        self.clear();
        Some(committed)
    }

    /// Deletes/forgets the single-word candidate at `index_in_page` from `UserMemory`
    /// using its raw underlying dictionary key (not space-formatted display text),
    /// clearing any matching `last_committed` and `recent_commit` in this session.
    /// Returns `None` if out of bounds or if the candidate is a multi-segment sentence.
    pub fn forget_in_page(&mut self, index_in_page: usize, engine: &mut Engine) -> Option<String> {
        if index_in_page >= self.page_size {
            return None;
        }
        let idx = self.page * self.page_size + index_in_page;
        let cand = self.candidates.get(idx)?;
        if cand.segments.len() != 1 {
            return None;
        }
        let raw_word = cand.segments[0].word.clone();
        if self
            .committed_history
            .last()
            .is_some_and(|(w, _)| w == &raw_word)
        {
            self.committed_history.clear();
        } else if self
            .committed_history
            .first()
            .is_some_and(|(w, _)| w == &raw_word)
        {
            self.committed_history.remove(0);
        }
        self.recent_commit = None;
        engine.forget_word(&raw_word);
        self.redecode(engine);
        Some(raw_word)
    }

    /// Deletes/forgets the currently highlighted single-word candidate from `UserMemory`.
    pub fn forget_highlighted(&mut self, engine: &mut Engine) -> Option<String> {
        self.highlighted_global_index()?;
        self.forget_in_page(self.highlighted, engine)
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

        let mut prev_buf = [("", Lang::Zh); 2];
        let mut prev_len = 0usize;
        for (word, lang) in self
            .committed_history
            .iter()
            .map(|(w, l)| (w.as_str(), *l))
            .chain(
                self.locked_steps
                    .iter()
                    .flat_map(|(segs, _)| segs.iter().map(|s| (s.word.as_str(), s.lang))),
            )
        {
            if prev_len < 2 {
                prev_buf[prev_len] = (word, lang);
                prev_len += 1;
            } else {
                prev_buf[0] = prev_buf[1];
                prev_buf[1] = (word, lang);
            }
        }

        let res = if self.locked_steps.is_empty() {
            engine.decode_raw_with_context(rem, &prev_buf[..prev_len], &self.neural_context)
        } else {
            let mut full_ctx = String::with_capacity(self.neural_context.len() + 32);
            full_ctx.push_str(&self.neural_context);
            for (segs, _) in &self.locked_steps {
                for s in segs {
                    full_ctx.push_str(&s.word);
                }
            }
            engine.decode_raw_with_context(rem, &prev_buf[..prev_len], &full_ctx)
        };
        self.candidates = res.candidates;
        self.last_elapsed_us = res.elapsed_us;
        self.last_lattice_edges = res.lattice_edges;
        self.last_trace = res.top_trace;
    }

    fn format_with_locked(&self, rem: &str) -> String {
        let mut out = self.locked_text();
        out.push_str(rem);
        out
    }

    fn record_commit(
        &mut self,
        engine: &mut Engine,
        segments: &[LearnedSegment],
        auto_create_compound: bool,
    ) -> String {
        let prev_history = self.committed_history.clone();
        let mut committed_text = String::new();
        let mut segment_ends_chars: Vec<(usize, String, Lang)> = Vec::with_capacity(segments.len());
        let mut segment_ends_utf16: Vec<(usize, String, Lang)> = Vec::with_capacity(segments.len());
        let mut char_pos = 0usize;
        let mut utf16_pos = 0usize;

        for seg in segments {
            if seg.word.is_empty() {
                continue;
            }
            committed_text.push_str(&seg.word);
            char_pos += seg.word.chars().count();
            utf16_pos += utf16_len(&seg.word);
            segment_ends_chars.push((char_pos, seg.word.clone(), seg.lang));
            segment_ends_utf16.push((utf16_pos, seg.word.clone(), seg.lang));
        }

        let commit_id = engine.learn_commit(
            prev_history.last().map(|(w, _)| w.as_str()),
            segments,
            auto_create_compound,
        );

        for (_, w, l) in &segment_ends_chars {
            if self.committed_history.len() >= 2 {
                self.committed_history.remove(0);
            }
            self.committed_history.push((w.clone(), *l));
        }
        self.last_was_digit = committed_text.chars().last().is_some_and(|c| c.is_ascii_digit());
        self.append_neural_context(&committed_text);
        self.recent_commit = commit_id.filter(|_| char_pos > 0).map(|id| RecentCommit {
            commit_id: id,
            committed_text: committed_text.clone(),
            remaining_chars: char_pos,
            remaining_utf16: utf16_pos,
            segment_ends_chars,
            segment_ends_utf16,
            prev_history,
            undone: false,
        });

        committed_text
    }

    fn finalize_commit(&mut self, engine: &mut Engine) -> String {
        let was_multi_step = self.locked_steps.len() >= 2;
        let segments: Vec<LearnedSegment> = self
            .locked_steps
            .iter()
            .flat_map(|(segs, _)| segs.iter().cloned())
            .collect();

        let committed_text = self.record_commit(engine, &segments, was_multi_step);
        self.clear();
        committed_text
    }

    fn append_neural_context(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(pos) = text.rfind(['\n', '\r']) {
            self.neural_context.clear();
            let tail = &text[pos + 1..];
            if tail.is_empty() {
                return;
            }
            self.neural_context.push_str(tail);
        } else {
            self.neural_context.push_str(text);
        }

        let char_offsets: Vec<(usize, char)> = self.neural_context.char_indices().collect();
        let total = char_offsets.len();
        if total <= NEURAL_CONTEXT_HIGH_WATER_CHARS {
            return;
        }

        // Clause-aligned sliding window: prefer sentence terminators first, then commas/spaces
        // leaving `NEURAL_CONTEXT_TRIM_MIN_CHARS..=NEURAL_CONTEXT_TRIM_MAX_CHARS` trailing chars.
        let lo_idx = total.saturating_sub(NEURAL_CONTEXT_TRIM_MAX_CHARS);
        let hi_idx = total.saturating_sub(NEURAL_CONTEXT_TRIM_MIN_CHARS);
        let is_major_break = |c: char| matches!(c, '。' | '？' | '！' | '?' | '!');
        let is_minor_break =
            |c: char| matches!(c, '，' | '；' | '：' | ',' | ';' | ':' | ' ');

        let cut_char_idx = (lo_idx..hi_idx)
            .find(|&i| is_major_break(char_offsets[i].1))
            .map(|i| i + 1)
            .or_else(|| {
                (lo_idx..hi_idx)
                    .find(|&i| is_minor_break(char_offsets[i].1))
                    .map(|i| i + 1)
            })
            .unwrap_or_else(|| total.saturating_sub(NEURAL_CONTEXT_TRIM_TARGET_CHARS));

        if cut_char_idx > 0 && cut_char_idx < total {
            let byte_off = char_offsets[cut_char_idx].0;
            self.neural_context.drain(..byte_off);
        }
    }

    fn trim_neural_context_tail(&mut self, deleted: usize, use_utf16: bool) {
        if self.neural_context.is_empty() || deleted == 0 {
            return;
        }
        let mut rem = deleted;
        if use_utf16 {
            for (idx, ch) in self.neural_context.char_indices().rev() {
                let w = ch.len_utf16();
                if rem < w {
                    self.neural_context.clear();
                    return;
                }
                rem -= w;
                if rem == 0 {
                    self.neural_context.truncate(idx);
                    return;
                }
            }
            self.neural_context.clear();
        } else {
            for (idx, _) in self.neural_context.char_indices().rev() {
                rem -= 1;
                if rem == 0 {
                    self.neural_context.truncate(idx);
                    return;
                }
            }
            self.neural_context.clear();
        }
    }
}

fn is_learnable_en_token(raw: &str) -> bool {
    (2..=24).contains(&raw.len())
        && raw.bytes().any(|b| b.is_ascii_alphabetic())
        && raw.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'-' | b'_' | b'+' | b'.' | b'#' | b'\'')
        })
        && !is_pinyin_like(raw)
}

/// Returns `true` if `s` consists strictly of lowercase ASCII letters (optionally separated
/// by `'` syllable separators) that look like full pinyin or half-typed pinyin (full
/// syllables + optional trailing pinyin prefix or single-letter mid-jianpin such as
/// `xi'an`, `shuruf`, `shurf`, `zhongg`, `ruf`, `shad`). Prevents accidental `Enter` on
/// unfinished Chinese pinyin from polluting the English user dictionary while allowing
/// real OOV English tokens (`daachorse`, `tokio`, `serde`, `don't`, `Rust`, `k8s`).
fn is_pinyin_like(s: &str) -> bool {
    if s.is_empty() || s.len() > 24 {
        return false;
    }
    let parts: Vec<&str> = s.split('\'').collect();
    let last_idx = parts.len() - 1;
    parts
        .iter()
        .enumerate()
        .all(|(idx, part)| is_pinyin_like_part(part, idx == last_idx))
}

fn is_pinyin_like_part(s: &str, allow_trailing_prefix: bool) -> bool {
    let bytes = s.as_bytes();
    let n = bytes.len();
    if n == 0 || n > 24 || !bytes.iter().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    // State: dp[pos][used_mid_jp] = reachable, with exact_ge2 tracked so pure consonant
    // abbreviations like `npm` or `ssh` require at least one real >=2-letter syllable when
    // using a mid-word initial (`shurf` = `shu` + `r` + `f`).
    // `dp[pos]`: bit 0 = reached via exact syllables only;
    //            bit 1 = reached using 1 mid-word 1-letter initial (after >=1 exact syl).
    let mut dp = [0u8; 25];
    dp[0] = 1;
    for i in 0..n {
        let mask = dp[i];
        if mask == 0 {
            continue;
        }
        let max_span = (n - i).min(6);
        for span in 1..=max_span {
            if lookup_exact(&s[i..i + span]).is_some() {
                dp[i + span] |= mask;
            }
        }
        // Allow at most one 1-letter consonant initial mid-word (e.g. `r` in `shurf`)
        // after at least one complete syllable (`i >= 2`) before another consonant.
        if (mask & 1) != 0
            && i >= 2
            && i + 1 < n
            && !matches!(bytes[i], b'a' | b'e' | b'i' | b'o' | b'u' | b'v')
            && !matches!(bytes[i + 1], b'a' | b'e' | b'i' | b'o' | b'u' | b'v')
            && lookup_prefix_range(&s[i..i + 1]).is_some()
        {
            dp[i + 1] |= 2;
        }
        // Allow trailing incomplete pinyin prefix at the very end (e.g. `f` in `shuruf`,
        // `d` in `shad`, `g` in `zhongg`, `f` in `shurf`), requiring >= 2 bytes of exact
        // pinyin before it so short English OOVs aren't swallowed.
        if allow_trailing_prefix && i >= 2 {
            let tail_len = n - i;
            if (1..=5).contains(&tail_len) && lookup_prefix_range(&s[i..n]).is_some() {
                return true;
            }
        }
    }
    dp[n] != 0
}
