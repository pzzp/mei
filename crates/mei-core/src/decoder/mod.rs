//! Unified Chinese-English WordLattice builder, Forward Beam Viterbi + Backward A*
//! N-Best sentence decoder, candidate mixer, and causal trace diagnostics.

mod lattice;
mod mix;
mod neural_search;
mod search;
#[cfg(test)]
mod tests;

use crate::dag::{DagConfig, SyllableDag, MAX_INPUT_LEN};
use crate::dict::{EnDict, ZhDict};
use crate::format::FastHashMap;
use crate::lm::StaticLm;
use crate::memory::{Lang, LearnedSegment, MemoryEvalCache, UserMemory};
use crate::neural::{NeuralKvCache, NeuralLm};
use crate::syllable::SyllableId;
use crate::symbols::SymbolTable;
use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::sync::Mutex;
use std::time::Instant;

use self::search::{AStarNode, DpState, IncomingArc, LayerStateSnap, PrevContext};

/// Shared OOV unigram prior floor (natural log) for user-memory entries that have no
/// static dictionary score, preventing a single learned OOV word from overpowering
/// frequent lexicon words without context or repeated usage.
const USER_OOV_PRIOR_LN: f32 = -14.5;

/// Score assigned to the verbatim ASCII fallback candidate.
const RAW_ASCII_FALLBACK_SCORE: f32 = -20.0;

type DedupMap = FastHashMap<(u16, u16, u8, u64), (usize, bool)>;

/// Reusable per-thread scratch storage eliminating steady-state `Vec`/`HashMap`
/// heap churn across keystrokes while keeping `decode()` 100% stateless and safe.
struct DecodeWorkspace {
    dag: SyllableDag,
    dedup: DedupMap,
    syl_stack: Vec<SyllableId>,
    prune_order: Vec<(u32, usize)>,
    prune_keep: Vec<bool>,
    edges_by_start: Vec<Vec<usize>>,
    layers: Vec<Vec<DpState>>,
    arc_arena: Vec<(IncomingArc, u32)>,
    state_index: FastHashMap<(u64, u32, u32), u32>,
    cur_states: Vec<LayerStateSnap>,
    heap: BinaryHeap<AStarNode>,
    astar_arena: Vec<(u32, u32)>,
    sorted_arcs: Vec<IncomingArc>,
    suffix_h: Vec<f32>,
}

impl Default for DecodeWorkspace {
    fn default() -> Self {
        Self {
            dag: SyllableDag::build("", &DagConfig::default()),
            dedup: FastHashMap::default(),
            syl_stack: Vec::with_capacity(8),
            prune_order: Vec::new(),
            prune_keep: Vec::new(),
            edges_by_start: Vec::new(),
            layers: Vec::new(),
            arc_arena: Vec::new(),
            state_index: FastHashMap::default(),
            cur_states: Vec::new(),
            heap: BinaryHeap::new(),
            astar_arena: Vec::new(),
            sorted_arcs: Vec::new(),
            suffix_h: Vec::new(),
        }
    }
}

thread_local! {
    static DECODE_WS: RefCell<DecodeWorkspace> = RefCell::new(DecodeWorkspace::default());
}

/// Process-wide shared Radix KV-Cache (`0` bytes allocated until `LmBackend::Neural` runs).
/// Shared across `mei-server` client pipe threads & UI thread so memory stays strictly bounded
/// to one single `~22 MiB` cache regardless of open application windows and cross-thread warmups hit.
static NEURAL_KV_WS: Mutex<NeuralKvCache> = Mutex::new(NeuralKvCache::new());

/// Selectable language-model scoring backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LmBackend {
    /// Default zero-copy 3-gram FST (`zh_lm.meilm`).
    #[default]
    Ngram,
    /// Pure single-character `Mei-15M` (`Qwen3`) neural causal LM (`zh_neural.gguf`).
    Neural,
}

impl LmBackend {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ngram => "ngram",
            Self::Neural => "neural",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ngram" | "3gram" | "3-gram" | "static" | "default" => Some(Self::Ngram),
            "neural" | "mei-15m" | "mei15m" | "qwen3" | "gguf" => Some(Self::Neural),
            _ => None,
        }
    }
}

/// Stack-inlined syllable list (max 8 syllables, matching `walk_zh_dict` depth cap)
/// eliminating per-edge `Vec<SyllableId>` heap allocations during lattice construction.
#[derive(Debug, Clone, Copy)]
struct SmallSyls {
    data: [SyllableId; 8],
    len: u8,
}

impl SmallSyls {
    #[inline]
    fn from_slice(s: &[SyllableId]) -> Self {
        let n = s.len().min(8);
        let mut data = [SyllableId::ROOT; 8];
        data[..n].copy_from_slice(&s[..n]);
        Self { data, len: n as u8 }
    }

    #[inline]
    fn as_slice(&self) -> &[SyllableId] {
        &self.data[..self.len as usize]
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    fn to_vec(self) -> Vec<SyllableId> {
        self.as_slice().to_vec()
    }
}

#[derive(Debug, Clone)]
pub struct DecoderConfig {
    pub dag: DagConfig,
    /// Active language-model backend (`Ngram` default vs `Neural` `Mei-15M`).
    pub lm_backend: LmBackend,
    /// Beam width kept at each byte position during Forward Viterbi.
    pub beam_width: usize,
    /// Number of full-sentence paths extracted via Backward A*.
    pub nbest_sentences: usize,
    /// Penalty applied whenever adjacent tokens cross `ZH <-> EN` (unless explicit uppercase/digits).
    pub code_switch_penalty: f32,
    /// Extra penalty for lowercase 1-2 letter English words inside a mixed sentence.
    pub short_en_penalty: f32,
    /// Penalty for implicit lowercase English tail prefix completions.
    pub en_prefix_penalty: f32,
    /// Per-word insertion penalty (0.0 keeps pure joint probability space with 2-gram LM).
    pub word_insertion_penalty: f32,
    /// Penalty applied to extension/third-party dictionary matches.
    pub ext_dict_bias: f32,
    /// Penalty for multi-character pure jianpin shortcut lookup.
    pub jianpin_shortcut_penalty: f32,
    /// Maximum postings fetched per trie node during Viterbi lattice construction.
    pub node_posting_limit: usize,
    /// Maximum supplemental candidates fetched for `start == 0` exact lookup pagination.
    pub pagination_posting_limit: usize,
    /// Whether to populate `DecodeResult::top_trace` (disable on hot production paths).
    pub include_trace: bool,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            dag: DagConfig::default(),
            lm_backend: LmBackend::Ngram,
            beam_width: 12,
            nbest_sentences: 2,
            code_switch_penalty: -2.2,
            short_en_penalty: -3.8,
            en_prefix_penalty: -4.8,
            word_insertion_penalty: 0.0,
            ext_dict_bias: 0.0,
            jianpin_shortcut_penalty: -2.8,
            node_posting_limit: 8,
            pagination_posting_limit: 80,
            include_trace: false,
        }
    }
}

/// One candidate word edge in the unified `WordLattice`.
/// Zero-copy: borrows `text` directly from `Lexicon`, `UserMemory`, or `input`, and
/// stores up to 8 syllables inline on the stack.
#[derive(Debug, Clone)]
struct WordEdge<'a> {
    start: usize,
    end: usize,
    text: &'a str,
    text_hash: u64,
    char_count: u8,
    lang: Lang,
    syllables: SmallSyls,
    static_unigram_ln: f32,
    uni_lm_score: f32,
    uni_static_ln: f32,
    uni_reading_adj: f32,
    unigram_score: f32,
    lm_id: Option<u32>,
    pinyin_penalty: f32,
    tomb_penalty: f32,
    user_unigram_count: f32,
    explicit_en_case: bool,
    is_prefix_completion: bool,
    from_user_dict: bool,
    lm_calibrated: bool,
}

/// A decoded candidate ready for display and selection.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// Display & commit text (concatenated directly from `segments`).
    pub text: String,
    /// Byte offset in the current remaining input consumed by selecting this candidate.
    pub consumed_bytes: usize,
    /// Underlying word segments (used for partial commit context and user learning).
    pub segments: Vec<LearnedSegment>,
    /// Byte span `[start..end]` in the current decoded input corresponding 1-to-1 with `segments`.
    pub segment_spans: Vec<(usize, usize)>,
    /// Final language of the last segment.
    pub last_lang: Lang,
    /// Unified log-score (higher is better).
    pub score: f32,
    pub kind: CandidateKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateKind {
    Sentence,
    ExactWord,
    PrefixWord,
    SingleChar,
    Symbol,
    RawAscii,
}

/// Detailed score breakdown for a single word step in the winning path (for debugging & eval).
#[derive(Debug, Clone)]
pub struct TraceStep {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub lang: Lang,
    pub lm_score: f32,
    pub reading_adj: f32,
    pub pinyin_penalty: f32,
    pub switch_penalty: f32,
    pub word_penalty: f32,
    pub user_unigram: f32,
    pub user_bigram: f32,
    pub step_total: f32,
}

#[derive(Debug, Clone)]
pub struct DecodeResult {
    pub candidates: Vec<Candidate>,
    pub elapsed_us: u64,
    pub lattice_edges: usize,
    pub top_trace: Vec<TraceStep>,
}

/// Read-only asset bundle passed to the decoder.
pub struct Lexicon<'a> {
    pub sys_zh: &'a ZhDict,
    pub ext_zhs: &'a [ZhDict],
    pub en: Option<&'a EnDict>,
    pub lm: Option<&'a StaticLm>,
    pub neural_lm: Option<&'a NeuralLm>,
    pub symbols: Option<&'a SymbolTable>,
}

/// Decodes `input` given optional single-word `prev_context` (from a prior partial commit
/// or sentence) and returns ranked candidates plus timing and causal trace.
pub fn decode(
    input: &str,
    prev_context: Option<(&str, Lang)>,
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> DecodeResult {
    decode_with_context(input, prev_context.as_slice(), "", lex, memory, cfg)
}

/// Decodes `input` conditioned on up to the last two confirmed preceding words
/// (`[oldest..newest]`), enabling full 3-gram conditioning across word commits and
/// partial-selection boundaries.
pub fn decode_with_history(
    input: &str,
    prev_history: &[(&str, Lang)],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> DecodeResult {
    decode_with_context(input, prev_history, "", lex, memory, cfg)
}

/// Decodes `input` conditioned on `prev_history` (for n-gram & user-bigram adaptation)
/// and `context_text` (rolling multi-clause character history up to 224 tokens for `NeuralLm`).
pub fn decode_with_context(
    input: &str,
    prev_history: &[(&str, Lang)],
    context_text: &str,
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> DecodeResult {
    let t0 = Instant::now();
    // Safe UTF-8 boundary clamp prevents panic on arbitrary > MAX_INPUT_LEN strings.
    let raw_len = input.floor_char_boundary(MAX_INPUT_LEN);
    let raw_input = &input[..raw_len];
    if raw_input.is_empty() {
        return DecodeResult {
            candidates: Vec::new(),
            elapsed_us: 0,
            lattice_edges: 0,
            top_trace: Vec::new(),
        };
    }

    // Strip trailing apostrophe separators for decoding (e.g. `zhong'` -> decode `zhong`),
    // then align full-coverage `consumed_bytes` back to `raw_len` so `RawAscii` never hijacks Rank 1.
    let eff_input = raw_input.trim_end_matches('\'');
    if eff_input.is_empty() {
        return DecodeResult {
            candidates: vec![Candidate {
                text: raw_input.to_string(),
                consumed_bytes: raw_len,
                segments: vec![LearnedSegment {
                    word: raw_input.to_string(),
                    lang: Lang::En,
                    syllables: Vec::new(),
                }],
                segment_spans: vec![(0, raw_len)],
                last_lang: Lang::En,
                score: RAW_ASCII_FALLBACK_SCORE,
                kind: CandidateKind::RawAscii,
            }],
            elapsed_us: t0.elapsed().as_micros() as u64,
            lattice_edges: 0,
            top_trace: Vec::new(),
        };
    }

    let mem_cache = memory.eval_cache();
    let (mut candidates, lattice_edges, top_trace) = DECODE_WS.with(|cell| {
        if let Ok(mut ws) = cell.try_borrow_mut() {
            decode_with_workspace(
                raw_input,
                eff_input,
                prev_history,
                context_text,
                lex,
                memory,
                &mem_cache,
                cfg,
                &mut ws,
            )
        } else {
            let mut ws = DecodeWorkspace::default();
            decode_with_workspace(
                raw_input,
                eff_input,
                prev_history,
                context_text,
                lex,
                memory,
                &mem_cache,
                cfg,
                &mut ws,
            )
        }
    });

    if eff_input.len() < raw_len {
        for c in &mut candidates {
            if c.consumed_bytes == eff_input.len() {
                c.consumed_bytes = raw_len;
            }
        }
    }

    DecodeResult {
        candidates,
        elapsed_us: t0.elapsed().as_micros() as u64,
        lattice_edges,
        top_trace,
    }
}

/// Pre-allocates and binds the shared `NeuralKvCache` when `NeuralLm` is loaded so the first
/// live keystroke never pays `17 MiB` buffer page-fault latency inside `decode_with_context`.
pub(crate) fn bind_neural_cache(neural_lm: &NeuralLm) {
    if let Ok(mut kv_cache) = NEURAL_KV_WS.lock() {
        kv_cache.bind(neural_lm);
    }
}

/// Pre-warms `context_text` into the shared `NeuralKvCache` during post-commit idle gaps
/// (`docs/mei-lm-v3-training-spec.md` §1.3) so the next keystroke starts with history KV ready.
pub fn warm_neural_context(neural_lm: &NeuralLm, context_text: &str) {
    if context_text.is_empty() {
        return;
    }
    let toks = neural_lm.encode(context_text);
    if let Ok(mut kv_cache) = NEURAL_KV_WS.lock() {
        let _ = kv_cache.prepare_context(neural_lm, &toks);
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_with_workspace(
    raw_input: &str,
    eff_input: &str,
    prev_history: &[(&str, Lang)],
    context_text: &str,
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
    ws: &mut DecodeWorkspace,
) -> (Vec<Candidate>, usize, Vec<TraceStep>) {
    ws.dag.rebuild(eff_input, &cfg.dag);
    let edges = lattice::build_word_lattice(
        eff_input,
        &ws.dag,
        lex,
        memory,
        mem_cache,
        cfg,
        &mut ws.dedup,
        &mut ws.syl_stack,
        &mut ws.prune_order,
        &mut ws.prune_keep,
    );
    let lattice_edges = edges.len();

    if cfg.lm_backend == LmBackend::Neural
        && let Some(neural_lm) = lex.neural_lm
    {
        let mut kv_cache = NEURAL_KV_WS.lock().unwrap_or_else(|e| e.into_inner());
        let (candidates, top_trace) = neural_search::decode_neural_with_workspace(
            raw_input,
            eff_input,
            prev_history,
            context_text,
            neural_lm,
            &edges,
            lex,
            memory,
            mem_cache,
            cfg,
            ws,
            &mut kv_cache,
        );
        return (candidates, lattice_edges, top_trace);
    }

    let init_ctx = PrevContext::from_history(prev_history, lex.lm, memory);

    let nbest_paths =
        search::solve_nbest(eff_input, init_ctx, &edges, lex, memory, mem_cache, cfg, ws);
    let (candidates, top_trace) = mix::mix_candidates(
        raw_input,
        eff_input,
        &ws.dag,
        init_ctx,
        &edges,
        &nbest_paths,
        &ws.suffix_h,
        lex,
        memory,
        mem_cache,
        &mut ws.dedup,
        cfg,
    );
    (candidates, lattice_edges, top_trace)
}

