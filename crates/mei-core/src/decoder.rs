//! Unified Chinese-English WordLattice builder, Forward Beam Viterbi + Backward A*
//! N-Best sentence decoder, candidate mixer, and causal trace diagnostics.

use crate::dag::{DagConfig, EdgeKind, SyllableDag, MAX_INPUT_LEN};
use crate::dict::{EnDict, ZhDict};
use crate::format::{en_char_to_bit, hash_word, log_add_exp, LmBigram};
use crate::lm::StaticLm;
use crate::memory::{Lang, LearnedSegment, MemoryEvalCache, UserMemory};
use crate::syllable::{pack_initial_bytes, SyllableId};
use crate::symbols::SymbolTable;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

use crate::format::{FastHashMap, FastHashSet};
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
    decode_with_history(input, prev_context.as_slice(), lex, memory, cfg)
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
                score: -20.0,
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
            decode_with_workspace(raw_input, eff_input, prev_history, lex, memory, &mem_cache, cfg, &mut ws)
        } else {
            let mut ws = DecodeWorkspace::default();
            decode_with_workspace(raw_input, eff_input, prev_history, lex, memory, &mem_cache, cfg, &mut ws)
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

#[allow(clippy::too_many_arguments)]
fn decode_with_workspace(
    raw_input: &str,
    eff_input: &str,
    prev_history: &[(&str, Lang)],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
    ws: &mut DecodeWorkspace,
) -> (Vec<Candidate>, usize, Vec<TraceStep>) {
    ws.dag.rebuild(eff_input, &cfg.dag);
    let edges = build_word_lattice(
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
    let init_ctx = PrevContext::from_history(prev_history, lex.lm, memory);

    let nbest_paths = solve_nbest(eff_input, init_ctx, &edges, lex, memory, mem_cache, cfg, ws);
    let (candidates, top_trace) = mix_candidates(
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

/// Applies the authoritative tombstone rule: multi-char words are hidden;
/// single characters incur a `-12.0` penalty so they stay reachable via paging
/// without perturbing `static_unigram_ln` or `reading_adj`.
#[inline]
fn apply_tombstone(text: &str, text_hash: u64, memory: &UserMemory) -> Option<(u8, f32)> {
    let char_count = if text.is_ascii() {
        text.len()
    } else {
        text.chars().count()
    };
    let tomb = memory.is_tombstoned_hash(text_hash);
    if tomb && char_count > 1 {
        return None;
    }
    let tomb_penalty = if tomb { -12.0 } else { 0.0 };
    Some((char_count.min(255) as u8, tomb_penalty))
}

struct LatticeBuilder<'a, 'd> {
    edges: Vec<WordEdge<'a>>,
    /// Maps `(start, end, lang, text_hash)` -> `(edge_index, has_static_dict_source)`.
    dedup: &'d mut DedupMap,
}

impl<'a, 'd> LatticeBuilder<'a, 'd> {
    fn with_dedup(cap: usize, dedup: &'d mut DedupMap) -> Self {
        dedup.clear();
        if dedup.capacity() < cap {
            dedup.reserve(cap - dedup.len());
        }
        Self {
            edges: Vec::with_capacity(cap),
            dedup,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        start: usize,
        end: usize,
        text: &'a str,
        lang: Lang,
        syllables: &[SyllableId],
        static_unigram_ln: f32,
        pinyin_penalty: f32,
        user_unigram_count: f32,
        explicit_en_case: bool,
        is_prefix_completion: bool,
        from_user_dict: bool,
        lm_calibrated: bool,
        memory: &UserMemory,
    ) {
        let text_hash = hash_word(text);
        let Some((char_count, tomb_penalty)) = apply_tombstone(text, text_hash, memory) else {
            return;
        };
        let key = (start as u16, end as u16, lang as u8, text_hash);
        let new_has_static = !from_user_dict;

        if let Some(&mut (idx, ref mut old_has_static)) = self.dedup.get_mut(&key) {
            let old = &mut self.edges[idx];
            old.user_unigram_count = old.user_unigram_count.max(user_unigram_count);
            old.from_user_dict |= from_user_dict;
            old.explicit_en_case |= explicit_en_case;
            old.is_prefix_completion &= is_prefix_completion;

            if *old_has_static && !new_has_static {
                // Never overwrite dictionary `static_unigram_ln` / `lm_calibrated` with a
                // `from_user_dict` placeholder (`-14.5`).
                old.pinyin_penalty = old.pinyin_penalty.max(pinyin_penalty);
                if old.syllables.is_empty() && !syllables.is_empty() {
                    old.syllables = SmallSyls::from_slice(syllables);
                }
            } else if !*old_has_static && new_has_static {
                *old_has_static = true;
                old.static_unigram_ln = static_unigram_ln;
                old.lm_calibrated = lm_calibrated;
                old.pinyin_penalty = old.pinyin_penalty.max(pinyin_penalty);
                if !syllables.is_empty() {
                    old.syllables = SmallSyls::from_slice(syllables);
                }
            } else if old.lm_calibrated != lm_calibrated {
                // Prefer the `lm_calibrated` static source while keeping the best `pinyin_penalty`.
                old.pinyin_penalty = old.pinyin_penalty.max(pinyin_penalty);
                if lm_calibrated {
                    old.static_unigram_ln = static_unigram_ln;
                    old.lm_calibrated = true;
                    if !syllables.is_empty() {
                        old.syllables = SmallSyls::from_slice(syllables);
                    }
                } else if old.syllables.is_empty() && !syllables.is_empty() {
                    old.syllables = SmallSyls::from_slice(syllables);
                }
            } else if static_unigram_ln + pinyin_penalty > old.static_unigram_ln + old.pinyin_penalty
            {
                old.static_unigram_ln = static_unigram_ln;
                old.pinyin_penalty = pinyin_penalty;
                if !syllables.is_empty() {
                    old.syllables = SmallSyls::from_slice(syllables);
                }
            } else if old.syllables.is_empty() && !syllables.is_empty() {
                old.syllables = SmallSyls::from_slice(syllables);
            }
        } else {
            let idx = self.edges.len();
            self.dedup.insert(key, (idx, new_has_static));
            self.edges.push(WordEdge {
                start,
                end,
                text,
                text_hash,
                char_count,
                lang,
                syllables: SmallSyls::from_slice(syllables),
                static_unigram_ln,
                uni_lm_score: static_unigram_ln,
                uni_static_ln: static_unigram_ln,
                uni_reading_adj: 0.0,
                unigram_score: f32::NEG_INFINITY,
                lm_id: None,
                pinyin_penalty,
                tomb_penalty,
                user_unigram_count,
                explicit_en_case,
                is_prefix_completion,
                from_user_dict,
                lm_calibrated,
            });
        }
    }
}

/// Populates `lm_id`, cached context-free unigram components `(uni_lm_score, uni_static_ln,
/// uni_reading_adj)`, and `unigram_score` once per edge so pruning, backward `suffix_h`,
/// and Viterbi's backoff path all share exact values with zero repeated `log_add_exp` work.
fn finalize_edges(
    edges: &mut [WordEdge<'_>],
    lm: Option<&StaticLm>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
) {
    for e in edges {
        if let Some(lm) = lm {
            e.lm_id = lm.word_id_by_hash(e.text_hash);
        }
        let (uni_lm_score, uni_static_ln, uni_reading_adj) = eval_unigram_components(e, lm);
        e.uni_lm_score = uni_lm_score;
        e.uni_static_ln = uni_static_ln;
        e.uni_reading_adj = uni_reading_adj;
        let post_ln = memory.adapt_unigram_ln_cached(
            mem_cache,
            uni_lm_score,
            uni_static_ln,
            e.user_unigram_count,
        );
        e.unigram_score =
            post_ln + uni_reading_adj + e.pinyin_penalty + e.tomb_penalty + cfg.word_insertion_penalty;
    }
}

#[allow(clippy::too_many_arguments)]
fn build_word_lattice<'a>(
    input: &'a str,
    dag: &SyllableDag,
    lex: &Lexicon<'a>,
    memory: &'a UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
    dedup: &mut DedupMap,
    syl_stack: &mut Vec<SyllableId>,
    prune_order: &mut Vec<(u32, usize)>,
    prune_keep: &mut Vec<bool>,
) -> Vec<WordEdge<'a>> {
    let len = input.len();
    let mut lattice = LatticeBuilder::with_dedup(len * 12, dedup);

    collect_zh_edges(input.as_bytes(), dag, lex, memory, cfg, syl_stack, &mut lattice);
    collect_en_edges(input, lex, memory, cfg, &mut lattice);

    finalize_edges(&mut lattice.edges, lex.lm, memory, mem_cache, cfg);
    prune_lattice_edges(lattice.edges, len, prune_order, prune_keep)
}

/// Collects Chinese `WordEdge`s from `sys_zh`, `ext_zhs`, jianpin shortcuts, and `UserMemory`.
fn collect_zh_edges<'a>(
    bytes: &[u8],
    dag: &SyllableDag,
    lex: &Lexicon<'a>,
    memory: &'a UserMemory,
    cfg: &DecoderConfig,
    syl_stack: &mut Vec<SyllableId>,
    lattice: &mut LatticeBuilder<'a, '_>,
) {
    let len = bytes.len();
    let has_user_zh = memory.has_zh_words();
    syl_stack.clear();
    let mut emit_zh = |start: usize,
                       end: usize,
                       word: &'a str,
                       syls: &[SyllableId],
                       static_ln: f32,
                       pinyin_pen: f32,
                       precomputed_count: Option<f32>,
                       from_user: bool,
                       lm_calibrated: bool| {
        let user_count = precomputed_count.unwrap_or_else(|| {
            if has_user_zh && !syls.is_empty() {
                memory.zh_unigram_count(syls, word)
            } else {
                0.0
            }
        });
        lattice.insert(
            start,
            end,
            word,
            Lang::Zh,
            syls,
            static_ln,
            pinyin_pen,
            user_count,
            false,
            false,
            from_user,
            lm_calibrated,
            memory,
        );
    };

    for start in 0..len {
        if !bytes[start].is_ascii_lowercase() {
            continue;
        }
        walk_zh_dict(
            lex.sys_zh,
            0.0,
            bytes,
            dag,
            start,
            start,
            lex.sys_zh.root(),
            0.0,
            true,
            syl_stack,
            cfg.node_posting_limit,
            &mut emit_zh,
        );
        for ext in lex.ext_zhs {
            walk_zh_dict(
                ext,
                cfg.ext_dict_bias,
                bytes,
                dag,
                start,
                start,
                ext.root(),
                0.0,
                true,
                syl_stack,
                cfg.node_posting_limit.min(6),
                &mut emit_zh,
            );
        }

        collect_jianpin_shortcuts(bytes, start, lex, memory, cfg, &mut emit_zh);

        if has_user_zh {
            walk_user_zh_exact(bytes, dag, start, start, 0.0, syl_stack, memory, &mut emit_zh);
        }
    }
}

#[inline]
fn en_short_penalty(
    span_len: usize,
    explicit_en_case: bool,
    whole_input: bool,
    user_count: f32,
    cfg: &DecoderConfig,
) -> f32 {
    if span_len <= 2 && !explicit_en_case && !whole_input && user_count < 0.5 {
        cfg.short_en_penalty
    } else {
        0.0
    }
}

/// Collects English `WordEdge`s from `EnDict`, `UserMemory`, and explicit OOV spans.
fn collect_en_edges<'a>(
    input: &'a str,
    lex: &Lexicon<'a>,
    memory: &'a UserMemory,
    cfg: &DecoderConfig,
    lattice: &mut LatticeBuilder<'a, '_>,
) {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let has_user_en = memory.has_en_words();

    for start in 0..len {
        let b0 = bytes[start];
        if en_char_to_bit(b0).is_none() {
            continue;
        }
        // Only suppress lowercase suffixes immediately inside a TitleCase word (e.g. `"ust"`
        // inside `"Rust"`), while allowing English tokens right after digits (`win11python`)
        // or all-caps acronyms (`APIbug`, `AIrust`).
        if start > 0
            && b0.is_ascii_lowercase()
            && bytes[start - 1].is_ascii_uppercase()
            && (start < 2 || !bytes[start - 2].is_ascii_uppercase())
        {
            continue;
        }

        // 2a. Walk EnDict bitmap trie.
        if let Some(en_dict) = lex.en {
            let mut node = 0u32;
            let mut has_upper = false;
            let mut has_non_alpha = false;
            for end in (start + 1)..=len {
                let b = bytes[end - 1];
                if b.is_ascii_uppercase() {
                    has_upper = true;
                } else if !b.is_ascii_lowercase() {
                    has_non_alpha = true;
                }
                let Some(next) = en_dict.find_child(node, b) else {
                    break;
                };
                node = next;
                let span_len = end - start;
                let whole_input = start == 0 && end == len;
                let explicit_en_case = has_upper || has_non_alpha;

                for (word, base_ln) in en_dict.node_postings(node, 4) {
                    if span_len == 1 && !has_upper && !whole_input {
                        continue;
                    }
                    let user_count = if has_user_en {
                        memory.en_unigram_count(word)
                    } else {
                        0.0
                    };
                    let short_pen =
                        en_short_penalty(span_len, explicit_en_case, whole_input, user_count, cfg);
                    // Typed uppercase is an explicit casing signal: an all-lowercase dictionary
                    // form (`hello`, `rust`) yields to the typed spelling (`Hello`, `Rust`),
                    // while an intrinsically cased form (`GitHub`, `iPhone`) keeps priority.
                    let word_is_cased = word.bytes().any(|b| b.is_ascii_uppercase());
                    let case_pen = if has_upper && !word_is_cased { -0.15 } else { 0.0 };
                    lattice.insert(
                        start,
                        end,
                        word,
                        Lang::En,
                        &[],
                        base_ln + case_pen,
                        short_pen,
                        user_count,
                        explicit_en_case,
                        false,
                        false,
                        false,
                        memory,
                    );

                    if has_upper {
                        let typed = &input[start..end];
                        if typed != word {
                            let uc = if has_user_en {
                                memory.en_unigram_count(typed)
                            } else {
                                0.0
                            };
                            let typed_pen = if word_is_cased { -0.15 } else { 0.0 };
                            lattice.insert(
                                start,
                                end,
                                typed,
                                Lang::En,
                                &[],
                                base_ln + typed_pen,
                                0.0,
                                uc,
                                true,
                                false,
                                false,
                                false,
                                memory,
                            );
                        }
                    }
                }

                // Prefix completions ONLY at end of input (`end == len`), reusing `node`.
                if end == len && (span_len >= 3 || (span_len >= 2 && has_upper)) {
                    let prefix_pen = if explicit_en_case {
                        cfg.en_prefix_penalty.max(-0.9)
                    } else {
                        cfg.en_prefix_penalty
                    };
                    for (comp, comp_ln, extra_len) in en_dict.lookup_prefix_from_node(node, 6, 8)
                    {
                        let uc = if has_user_en {
                            memory.en_unigram_count(comp)
                        } else {
                            0.0
                        };
                        let base_ln = comp_ln - 0.15 * extra_len as f32;
                        lattice.insert(
                            start,
                            end,
                            comp,
                            Lang::En,
                            &[],
                            base_ln,
                            prefix_pen,
                            uc,
                            explicit_en_case,
                            true,
                            false,
                            false,
                            memory,
                        );
                    }
                }
            }
        }

        // 2b. UserMemory English exact matches & tail prefix completions (unified with 2a).
        if has_user_en {
            let mut max_en_end = start;
            while max_en_end < len && en_char_to_bit(bytes[max_en_end]).is_some() {
                max_en_end += 1;
            }
            let max_scan = (max_en_end - start).min(24);
            let mut has_upper = b0.is_ascii_uppercase();
            let mut has_non_alpha = !b0.is_ascii_alphabetic();
            let mut lower_buf = [0u8; 24];
            lower_buf[0] = b0.to_ascii_lowercase();
            for span in 2..=max_scan {
                let end = start + span;
                let b = bytes[end - 1];
                if b.is_ascii_uppercase() {
                    has_upper = true;
                } else if !b.is_ascii_lowercase() {
                    has_non_alpha = true;
                }
                lower_buf[span - 1] = b.to_ascii_lowercase();
                let explicit_en_case = has_upper || has_non_alpha;
                let whole_input = start == 0 && end == len;
                let lower = std::str::from_utf8(&lower_buf[..span]).expect("ascii");
                // Same OOV prior floor (-14.5) as UserMemory Chinese entries so a single
                // learned OOV English token never overrides frequent Chinese words unless
                // strongly supported by context or repeated usage.
                let base_ln = -14.5 - 0.15 * span.saturating_sub(4) as f32;

                for (uword, ucount) in memory.lookup_en_exact(lower) {
                    let short_pen =
                        en_short_penalty(span, explicit_en_case, whole_input, ucount, cfg);
                    lattice.insert(
                        start,
                        end,
                        uword,
                        Lang::En,
                        &[],
                        base_ln,
                        short_pen,
                        ucount,
                        explicit_en_case,
                        false,
                        true,
                        false,
                        memory,
                    );
                }
                if end == len && (span >= 3 || (span >= 2 && has_upper)) {
                    let prefix_pen = if explicit_en_case {
                        cfg.en_prefix_penalty.max(-0.9)
                    } else {
                        cfg.en_prefix_penalty
                    };
                    for (uword, ucount) in memory.lookup_en_prefix(lower, 4) {
                        let extra_len = uword.len().saturating_sub(span);
                        let comp_base = -14.5
                            - 0.15 * uword.len().saturating_sub(4) as f32
                            - 0.15 * extra_len as f32;
                        lattice.insert(
                            start,
                            end,
                            uword,
                            Lang::En,
                            &[],
                            comp_base,
                            prefix_pen,
                            ucount,
                            explicit_en_case,
                            true,
                            true,
                            false,
                            memory,
                        );
                    }
                }
            }
        }

        // 2c. Explicit OOV English/code span anchored on uppercase letters or digits.
        if b0.is_ascii_uppercase() {
            let mut all_upper_end = start + 1;
            while all_upper_end < len
                && (bytes[all_upper_end].is_ascii_uppercase()
                    || bytes[all_upper_end].is_ascii_digit()
                    || matches!(bytes[all_upper_end], b'+' | b'#' | b'_' | b'-'))
            {
                all_upper_end += 1;
            }
            if all_upper_end - start >= 2 {
                let span_len = all_upper_end - start;
                let text = &input[start..all_upper_end];
                let base = -5.0 - 0.8 * span_len as f32;
                let uc = memory.en_unigram_count(text);
                lattice.insert(
                    start,
                    all_upper_end,
                    text,
                    Lang::En,
                    &[],
                    base,
                    0.0,
                    uc,
                    true,
                    false,
                    false,
                    false,
                    memory,
                );
            }

            let mut max_end = start + 1;
            while max_end < len
                && max_end - start < 24
                && (bytes[max_end].is_ascii_alphanumeric()
                    || matches!(bytes[max_end], b'+' | b'#' | b'_' | b'-' | b'.'))
            {
                max_end += 1;
            }
            // Stop fabricating longer OOV tokens once an uppercase-anchored prefix (e.g.
            // `Rust`, `Go`, `API`) already hits `EnDict` and falls off the trie on a
            // lowercase byte, preventing swallowing following lowercase Chinese pinyin
            // (`yongRustxieyigeshurufa`, `xueGoyuyan`) while keeping uppercase/digit/symbol
            // transitions (`OpenAI`, `UTF-8`) and pure OOV tokens (`TSF`) intact.
            let mut en_node = lex.en.map(|_| 0u32);
            let mut had_en_hit = false;
            for end in (start + 1)..=max_end {
                let b = bytes[end - 1];
                let span_len = end - start;
                if !b.is_ascii_lowercase() {
                    had_en_hit = false;
                }
                if let (Some(en), Some(node)) = (lex.en, en_node) {
                    en_node = en.find_child(node, b);
                    if span_len >= 2
                        && let Some(next_node) = en_node
                        && en.node_postings(next_node, 1).next().is_some()
                    {
                        had_en_hit = true;
                    }
                }
                if had_en_hit && en_node.is_none() && b.is_ascii_lowercase() {
                    break;
                }
                if end == max_end || span_len <= 12 {
                    let text = &input[start..end];
                    let base = -4.5 - 1.65 * span_len as f32;
                    let uc = memory.en_unigram_count(text);
                    lattice.insert(
                        start, end, text, Lang::En, &[], base, 0.0, uc, true, false, false, false,
                        memory,
                    );
                }
            }
        } else if b0.is_ascii_digit() {
            let mut end = start + 1;
            while end < len
                && (bytes[end].is_ascii_digit() || matches!(bytes[end], b'.' | b'-' | b'+'))
            {
                end += 1;
            }
            let text = &input[start..end];
            let uc = memory.en_unigram_count(text);
            lattice.insert(
                start, end, text, Lang::En, &[], -8.5, 0.0, uc, true, false, false, false, memory,
            );
        }
    }

    // 2d. Digit/symbol-anchored tech tokens embedded in lowercase input (`win11`, `c++`, `utf-8`).
    let mut i = 0usize;
    while i < len {
        if bytes[i].is_ascii_digit() || matches!(bytes[i], b'+' | b'#' | b'-' | b'_') {
            let anchor_start = i;
            while i < len
                && (bytes[i].is_ascii_digit() || matches!(bytes[i], b'+' | b'#' | b'-' | b'_'))
            {
                i += 1;
            }
            let anchor_end = i;
            let max_back = anchor_start.min(6);
            for back in 1..=max_back {
                let tok_start = anchor_start - back;
                if !bytes[tok_start].is_ascii_lowercase() {
                    break;
                }
                if lex.en.is_some_and(|en| {
                    en.lookup_exact(&bytes[tok_start..anchor_end], 1)
                        .next()
                        .is_some()
                }) {
                    // Once a shorter suffix (e.g. `c++`, `utf-8`) already matches `EnDict`
                    // directly, stop extending leftward so we never fabricate bogus OOV
                    // tokens (`ec++`, `gec++`) that swallow preceding Chinese pinyin.
                    break;
                }
                let prefix_bytes = &bytes[tok_start..anchor_start];
                let prefix_in_en = lex
                    .en
                    .is_some_and(|en| en.lookup_exact(prefix_bytes, 1).next().is_some());
                let text = &input[tok_start..anchor_end];
                let base = if prefix_in_en {
                    -8.5
                } else {
                    -8.0 - 2.0 * back as f32
                };
                let uc = memory.en_unigram_count(text);
                lattice.insert(
                    tok_start, anchor_end, text, Lang::En, &[], base, 0.0, uc, true, false, false,
                    false, memory,
                );
            }
        } else {
            i += 1;
        }
    }
}

/// Prunes redundant low-scoring edges per `(start, end, lang)` span using the precomputed
/// `WordEdge::unigram_score` in a single flat sort (zero per-span `HashMap`/`Vec` churn).
fn prune_lattice_edges<'a>(
    edges: Vec<WordEdge<'a>>,
    len: usize,
    order: &mut Vec<(u32, usize)>,
    keep: &mut Vec<bool>,
) -> Vec<WordEdge<'a>> {
    let n = edges.len();
    order.clear();
    order.reserve(n.saturating_sub(order.capacity()));
    for (idx, e) in edges.iter().enumerate() {
        let span_key = ((e.start as u32) << 16) | ((e.end as u32) << 2) | (e.lang as u32);
        order.push((span_key, idx));
    }
    order.sort_unstable_by(|&(ka, ia), &(kb, ib)| {
        ka.cmp(&kb)
            .then_with(|| edges[ib].unigram_score.total_cmp(&edges[ia].unigram_score))
            .then_with(|| ia.cmp(&ib))
    });

    keep.clear();
    keep.resize(n, false);
    let mut i = 0usize;
    while i < n {
        let span_key = order[i].0;
        let first_e = &edges[order[i].1];
        let cap = if first_e.start == 0 && first_e.end == len {
            16
        } else if first_e.start == 0 {
            10
        } else {
            6
        };
        let mut taken = 0usize;
        while i < n && order[i].0 == span_key {
            if taken < cap {
                keep[order[i].1] = true;
                taken += 1;
            }
            i += 1;
        }
    }

    let mut kept_edges = Vec::with_capacity(n);
    for (e, &k) in edges.into_iter().zip(keep.iter()) {
        if k {
            kept_edges.push(e);
        }
    }
    kept_edges
}

#[allow(clippy::too_many_arguments)]
fn walk_zh_dict<'a, F>(
    dict: &'a ZhDict,
    layer_bias: f32,
    bytes: &[u8],
    dag: &SyllableDag,
    word_start: usize,
    pos: usize,
    node_idx: u32,
    acc_penalty: f32,
    allow_range: bool,
    syl_stack: &mut Vec<SyllableId>,
    posting_limit: usize,
    emit: &mut F,
) where
    F: FnMut(usize, usize, &'a str, &[SyllableId], f32, f32, Option<f32>, bool, bool),
{
    let calibrated = dict.is_lm_calibrated();
    let depth = syl_stack.len();
    if depth >= 8 || pos >= dag.len {
        return;
    }

    let mut step_pos = pos;
    if depth > 0 {
        while step_pos < dag.len && bytes[step_pos] == b'\'' {
            step_pos += 1;
        }
    }
    if step_pos >= dag.len {
        return;
    }

    for edge in &dag.edges_from[step_pos] {
        let next_pen = acc_penalty + edge.penalty;
        if next_pen < -6.0 {
            continue;
        }
        let next_pos = edge.end as usize;
        let lim = if next_pen < -2.0 {
            posting_limit.min(4)
        } else {
            posting_limit
        };

        if edge.range.is_single() {
            let syl = edge.range.lo;
            let Some(child) = dict.find_child(node_idx, syl) else {
                continue;
            };
            syl_stack.push(syl);
            for (word, ln_p) in dict.node_postings(child, lim) {
                emit(
                    word_start,
                    next_pos,
                    word,
                    syl_stack,
                    ln_p + layer_bias,
                    next_pen,
                    None,
                    false,
                    calibrated,
                );
            }
            walk_zh_dict(
                dict,
                layer_bias,
                bytes,
                dag,
                word_start,
                next_pos,
                child,
                next_pen,
                allow_range,
                syl_stack,
                lim,
                emit,
            );
            syl_stack.pop();
        } else if allow_range {
            let (base, count) = dict.find_children_range(node_idx, edge.range);
            if count == 0 {
                continue;
            }
            let is_tail_prefix = edge.kind == EdgeKind::Prefix;

            if depth == 0 && edge.kind == EdgeKind::Jianpin {
                // Mid-sentence jianpin single character (e.g. `w` in `haowguanxi` -> `毫+无+关系`,
                // `w` in `wxhn` -> `我+喜欢+你`): trust `dag.rs` jianpin legality directly and
                // keep only the top-4 highest-scoring single chars on the stack (zero heap churn).
                const MAX_MID_JP_CHARS: usize = 4;
                let mut top: [(SyllableId, &str, f32); MAX_MID_JP_CHARS] =
                    [(SyllableId::ROOT, "", f32::NEG_INFINITY); MAX_MID_JP_CHARS];
                let mut top_len = 0usize;

                for rel in 0..count {
                    let child = base + rel;
                    let syl = dict.node_syllable(child);
                    for (word, ln_p) in dict.node_postings(child, 2) {
                        if top_len == MAX_MID_JP_CHARS && ln_p <= top[MAX_MID_JP_CHARS - 1].2 {
                            break;
                        }
                        let mut pos = top_len.min(MAX_MID_JP_CHARS - 1);
                        if top_len < MAX_MID_JP_CHARS {
                            top_len += 1;
                        }
                        while pos > 0 && ln_p > top[pos - 1].2 {
                            top[pos] = top[pos - 1];
                            pos -= 1;
                        }
                        top[pos] = (syl, word, ln_p);
                    }
                }
                for &(syl, word, ln_p) in &top[..top_len] {
                    syl_stack.push(syl);
                    emit(
                        word_start,
                        next_pos,
                        word,
                        syl_stack,
                        ln_p + layer_bias,
                        next_pen,
                        None,
                        false,
                        calibrated,
                    );
                    syl_stack.pop();
                }
            }

            for rel in 0..count {
                let child = base + rel;
                let syl = dict.node_syllable(child);
                syl_stack.push(syl);
                if is_tail_prefix || depth > 0 {
                    let rlim = if is_tail_prefix { lim.min(5) } else { 3 };
                    for (word, ln_p) in dict.node_postings(child, rlim) {
                        emit(
                            word_start,
                            next_pos,
                            word,
                            syl_stack,
                            ln_p + layer_bias,
                            next_pen,
                            None,
                            false,
                            calibrated,
                        );
                    }
                }
                if !is_tail_prefix && depth == 0 {
                    walk_zh_dict(
                        dict,
                        layer_bias,
                        bytes,
                        dag,
                        word_start,
                        next_pos,
                        child,
                        next_pen,
                        false,
                        syl_stack,
                        4,
                        emit,
                    );
                } else if !is_tail_prefix && depth == 1 && next_pos < dag.len {
                    // Allow one mid-word consonant jianpin at depth 1 to reach an exact
                    // syllable or trailing prefix (e.g. `shurf` = `shu` + `r` + `f` -> `输入法`).
                    for next_edge in &dag.edges_from[next_pos] {
                        let next_pen2 = next_pen + next_edge.penalty;
                        if next_pen2 < -6.0 {
                            continue;
                        }
                        if next_edge.range.is_single() {
                            if let Some(c2) = dict.find_child(child, next_edge.range.lo) {
                                syl_stack.push(next_edge.range.lo);
                                for (word, ln_p) in dict.node_postings(c2, 3) {
                                    emit(
                                        word_start,
                                        next_edge.end as usize,
                                        word,
                                        syl_stack,
                                        ln_p + layer_bias,
                                        next_pen2,
                                        None,
                                        false,
                                        calibrated,
                                    );
                                }
                                syl_stack.pop();
                            }
                        } else if next_edge.kind == EdgeKind::Prefix {
                            let (b2, cnt2) = dict.find_children_range(child, next_edge.range);
                            for r2 in 0..cnt2 {
                                let c2 = b2 + r2;
                                syl_stack.push(dict.node_syllable(c2));
                                for (word, ln_p) in dict.node_postings(c2, 3) {
                                    emit(
                                        word_start,
                                        next_edge.end as usize,
                                        word,
                                        syl_stack,
                                        ln_p + layer_bias,
                                        next_pen2,
                                        None,
                                        false,
                                        calibrated,
                                    );
                                }
                                syl_stack.pop();
                            }
                        }
                    }
                }
                syl_stack.pop();
            }
        }
    }
}

/// Collects multi-character pure initial-letter jianpin candidates (`2..=8` initials).
fn collect_jianpin_shortcuts<'a, F>(
    bytes: &[u8],
    start: usize,
    lex: &Lexicon<'a>,
    memory: &'a UserMemory,
    cfg: &DecoderConfig,
    emit: &mut F,
) where
    F: FnMut(usize, usize, &'a str, &[SyllableId], f32, f32, Option<f32>, bool, bool),
{
    let len = bytes.len();
    let sys_calibrated = lex.sys_zh.is_lm_calibrated();
    let has_user_zh = memory.has_zh_words();

    let emit_seq = |initials: &[u8], ends: &[usize], n: usize, emit: &mut F| {
        for k in 2..=n {
            let Some(key) = pack_initial_bytes(&initials[..k]) else {
                continue;
            };
            let end = ends[k - 1];
            let pen = cfg.jianpin_shortcut_penalty - 0.35 * (k as f32 - 2.0);
            for (word, ln_p) in lex.sys_zh.lookup_initials(key, 6) {
                emit(start, end, word, &[], ln_p, pen, Some(0.0), false, sys_calibrated);
            }
            for ext in lex.ext_zhs {
                let ext_cal = ext.is_lm_calibrated();
                for (word, ln_p) in ext.lookup_initials(key, 4) {
                    emit(
                        start,
                        end,
                        word,
                        &[],
                        ln_p + cfg.ext_dict_bias,
                        pen,
                        Some(0.0),
                        false,
                        ext_cal,
                    );
                }
            }
            if has_user_zh {
                for (word, syls, count) in memory.lookup_zh_initials(key) {
                    emit(start, end, word, syls, -14.5, pen + 0.3, Some(count), true, false);
                }
            }
        }
    };

    // Pass 1: Pure 1-byte-per-initial (`zgrm`, `zhrmghg`, `srf`, `jttq`).
    let mut inits1 = [0u8; 8];
    let mut ends1 = [0usize; 8];
    let mut n1 = 0usize;
    let mut cur = start;
    while n1 < 8 && cur < len {
        let b = bytes[cur];
        if !b.is_ascii_lowercase() {
            break;
        }
        inits1[n1] = b;
        cur += 1;
        ends1[n1] = cur;
        n1 += 1;
        while cur < len && bytes[cur] == b'\'' {
            cur += 1;
        }
    }
    if n1 >= 2 {
        emit_seq(&inits1, &ends1, n1, emit);
    }

    // Pass 2: Digraph-collapsed `zh`/`ch`/`sh` (`zhgrm` -> `中国人民`).
    let mut inits2 = [0u8; 8];
    let mut ends2 = [0usize; 8];
    let mut n2 = 0usize;
    let mut used_digraph = false;
    cur = start;
    while n2 < 8 && cur < len {
        let b = bytes[cur];
        if !b.is_ascii_lowercase() {
            break;
        }
        let step = if cur + 2 <= len
            && matches!(&bytes[cur..cur + 2], b"zh" | b"ch" | b"sh")
            && (cur + 2 == len
                || !matches!(bytes[cur + 2], b'a' | b'e' | b'i' | b'o' | b'u' | b'v'))
        {
            used_digraph = true;
            2
        } else {
            1
        };
        inits2[n2] = b;
        cur += step;
        ends2[n2] = cur;
        n2 += 1;
        while cur < len && bytes[cur] == b'\'' {
            cur += 1;
        }
    }
    if used_digraph && n2 >= 2 {
        emit_seq(&inits2, &ends2, n2, emit);
    }
}

/// Walks user-learned Chinese words along `SyllableDag` up to depth 8, pruned in O(log U)
/// via `UserMemory::has_zh_prefix` so non-matching branches stop immediately at depth 1.
#[allow(clippy::too_many_arguments)]
fn walk_user_zh_exact<'a, F>(
    bytes: &[u8],
    dag: &SyllableDag,
    word_start: usize,
    pos: usize,
    acc_penalty: f32,
    syl_stack: &mut Vec<SyllableId>,
    memory: &'a UserMemory,
    emit: &mut F,
) where
    F: FnMut(usize, usize, &'a str, &[SyllableId], f32, f32, Option<f32>, bool, bool),
{
    let depth = syl_stack.len();
    if depth >= 8 || pos >= dag.len {
        return;
    }
    let mut step_pos = pos;
    if depth > 0 {
        while step_pos < dag.len && bytes[step_pos] == b'\'' {
            step_pos += 1;
        }
    }
    if step_pos >= dag.len {
        return;
    }

    for edge in &dag.edges_from[step_pos] {
        if !edge.range.is_single() {
            continue;
        }
        let next_pen = acc_penalty + edge.penalty;
        if next_pen < -4.5 {
            continue;
        }
        let syl = edge.range.lo;
        let next_pos = edge.end as usize;
        syl_stack.push(syl);
        if memory.has_zh_prefix(syl_stack) {
            for (word, count) in memory.lookup_zh_exact(syl_stack) {
                emit(
                    word_start,
                    next_pos,
                    word,
                    syl_stack,
                    -14.5,
                    next_pen,
                    Some(count),
                    true,
                    false,
                );
            }
            if depth + 1 < 8 {
                walk_user_zh_exact(
                    bytes,
                    dag,
                    word_start,
                    next_pos,
                    next_pen,
                    syl_stack,
                    memory,
                    emit,
                );
            }
        }
        syl_stack.pop();
    }
}

#[derive(Clone, Copy)]
struct IncomingArc {
    prev_pos: u16,
    prev_state: u16,
    edge_idx: u32,
    step_score: f32,
}

#[derive(Clone, Copy)]
struct LayerStateSnap {
    word_hash: u64,
    lm_id: Option<u32>,
    bg_id: Option<u32>,
    lang: Option<Lang>,
    explicit_en: bool,
    best_g: f32,
}

const ARC_NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct DpState {
    word_hash: u64,
    lm_id: Option<u32>,
    bg_id: Option<u32>,
    lang: Option<Lang>,
    explicit_en: bool,
    best_g: f32,
    /// Head index into flat `arc_arena` (`ARC_NONE` when empty).
    arc_head: u32,
    arc_count: u16,
    /// Start offset into flat `sorted_arcs` once lazily sorted for A* (`ARC_NONE` until visited).
    sorted_off: u32,
    sorted_len: u16,
}

#[derive(Clone)]
struct DecodedPath {
    edge_indices: Vec<usize>,
    score: f32,
}

const ASTAR_ROOT: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct AStarNode {
    f_score: f32,
    g_back: f32,
    pos: u16,
    state_idx: u16,
    /// Index into the flat A* path arena (`ASTAR_ROOT` when no edges collected yet).
    arena_tail: u32,
}

impl PartialEq for AStarNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_score.to_bits() == other.f_score.to_bits()
    }
}
impl Eq for AStarNode {}
impl PartialOrd for AStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for AStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.f_score.total_cmp(&other.f_score)
    }
}

#[derive(Clone, Copy)]
struct StepScores {
    lm_score: f32,
    reading_adj: f32,
    pinyin_penalty: f32,
    switch_penalty: f32,
    word_penalty: f32,
    user_unigram: f32,
    user_bigram: f32,
    total: f32,
}

#[derive(Clone, Copy)]
struct PrevContext<'a> {
    word_hash: u64,
    lm_id: Option<u32>,
    bg_id: Option<u32>,
    backoff: f32,
    bg_backoff: f32,
    bg_base: u32,
    bg_keys: &'a [u64],
    bg_entries: &'a [LmBigram],
    tri_keys: &'a [u64],
    tri_probs: &'a [i16],
    lang: Option<Lang>,
    explicit_en: bool,
    /// Decayed user-bigram outgoing mass of this word (`UserMemory::bigram_out_mass`),
    /// computed once per state instead of once per transition.
    user_c_out: f32,
}

impl<'a> PrevContext<'a> {
    #[allow(clippy::too_many_arguments)]
    fn from_word(
        word_hash: u64,
        lm_id: Option<u32>,
        bg_id: Option<u32>,
        lang: Option<Lang>,
        explicit_en: bool,
        lm: Option<&'a StaticLm>,
        memory: &UserMemory,
    ) -> Self {
        let (bg_base, bg_keys, bg_entries, backoff) = match (lm, lm_id) {
            (Some(lm), Some(pid)) => {
                let (base, ks, es) = lm.bigram_slice(pid);
                (base, ks, es, lm.backoff_ln(pid))
            }
            _ => (0, &[][..], &[][..], 0.0),
        };
        let (tri_keys, tri_probs, bg_backoff) = match (lm, bg_id) {
            (Some(lm), Some(bid)) if lm.trigram_count() > 0 => {
                let (tks, tps) = lm.trigram_slice(bid);
                (tks, tps, lm.bigram_backoff_ln(bid))
            }
            _ => (&[][..], &[][..], 0.0),
        };
        Self {
            word_hash,
            lm_id,
            bg_id,
            backoff,
            bg_backoff,
            bg_base,
            bg_keys,
            bg_entries,
            tri_keys,
            tri_probs,
            lang,
            explicit_en,
            user_c_out: memory.bigram_out_mass(word_hash),
        }
    }

    fn from_history(
        prev_history: &[(&str, Lang)],
        lm: Option<&'a StaticLm>,
        memory: &UserMemory,
    ) -> Self {
        let Some(&(w1, l1)) = prev_history.last() else {
            return Self::from_word(0, None, None, None, false, None, memory);
        };
        let h1 = if w1.is_empty() { 0 } else { hash_word(w1) };
        let lm_id1 = (h1 != 0)
            .then(|| lm.and_then(|m| m.word_id_by_hash(h1)))
            .flatten();
        let bg_id = if l1 == Lang::Zh
            && let (Some(lm), Some(id1)) = (lm, lm_id1)
            && prev_history.len() >= 2
        {
            let (w2, _) = prev_history[prev_history.len() - 2];
            if !w2.is_empty() {
                lm.word_id_by_hash(hash_word(w2))
                    .and_then(|id2| lm.bigram_exact(id2, id1))
                    .map(|(bid, _)| bid)
                    .filter(|&bid| lm.bigram_may_extend_trigram(bid))
            } else {
                None
            }
        } else {
            None
        };
        Self::from_word(
            h1,
            lm_id1,
            bg_id,
            Some(l1),
            l1 == Lang::En && w1.bytes().any(|b| !b.is_ascii_lowercase()),
            lm,
            memory,
        )
    }
}

/// Evaluates context-free `(unigram_lm_score, static_uni_ln, reading_adj)` for a single edge.
/// Shared by `eval_step_scores` (backoff path) and `eval_edge_unigram_score` (pruning + backward suffix).
#[inline]
fn eval_unigram_components(e: &WordEdge<'_>, lm: Option<&StaticLm>) -> (f32, f32, f32) {
    match (e.lang, lm) {
        (Lang::Zh, Some(lm)) => {
            // Probabilistic mixture `P_mix = 0.85 * P_lm + 0.15 * P_dict` in natural-log
            // space (`log_add_exp`), applied identically to `Some(c)` and `None` (`lm.unk_ln()`).
            // For LM-calibrated dictionaries (`static_unigram_ln = lm_u + ln P(reading|word)`),
            // `down_diff` is the exact conditional reading log-prob for both 1-char and
            // multi-char polyphones (`的/di`, `大夫/da'fu`, `成都/cheng'dou`).
            let lm_u = match e.lm_id {
                Some(c) => lm.unigram_ln(c),
                None => lm.unk_ln(),
            };
            if e.lm_id.is_some() && (e.char_count == 1 || e.lm_calibrated) {
                let down_diff = (e.static_unigram_ln - lm_u).min(0.0);
                (lm_u, lm_u, down_diff)
            } else {
                const LN_LM_WEIGHT: f32 = -0.162_518_93; // ln(0.85)
                const LN_DICT_WEIGHT: f32 = -1.897_12; // ln(0.15)
                let mix_u = log_add_exp(lm_u + LN_LM_WEIGHT, e.static_unigram_ln + LN_DICT_WEIGHT);
                let oov_len_adj = if e.lm_id.is_none() && !e.from_user_dict && e.char_count >= 3 {
                    -1.2 * (e.char_count as f32 - 2.0)
                } else {
                    0.0
                };
                (mix_u + oov_len_adj, mix_u, 0.0)
            }
        }
        _ => (e.static_unigram_ln, e.static_unigram_ln, 0.0),
    }
}

/// Single authoritative scoring function shared by Forward Viterbi, causal trace,
/// and single-edge / supplemental candidate ranking.
///
/// Requires `e` to have been finalized via `finalize_edges` so `uni_lm_score`,
/// `uni_static_ln`, and `uni_reading_adj` are cached without recomputing `log_add_exp`.
///
/// Returns `(scores, next_bg_id)` where `next_bg_id` is the 2-gram index `(prev, curr)`
/// for 3-gram conditioning on the next step (only populated when `lm` has trigrams).
#[inline]
fn eval_step_scores(
    prev: &PrevContext<'_>,
    e: &WordEdge<'_>,
    lm: Option<&StaticLm>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
) -> (StepScores, Option<u32>) {
    let mut next_bg_id: Option<u32> = None;
    let (lm_score, static_uni_ln, reading_adj) = match (e.lang, lm) {
        (Lang::Zh, Some(lm)) => {
            let matched_bg = match (prev.lm_id, e.lm_id) {
                (Some(p), Some(c)) => {
                    StaticLm::bigram_in_slice(prev.bg_base, prev.bg_keys, prev.bg_entries, p, c)
                }
                _ => None,
            };
            if let Some((bid, _)) = matched_bg
                && lm.bigram_may_extend_trigram(bid)
            {
                next_bg_id = Some(bid);
            }

            let matched_trans = match (prev.bg_id, e.lm_id) {
                (Some(bid), Some(c)) => {
                    StaticLm::trigram_in_slice(prev.tri_keys, prev.tri_probs, bid, c)
                }
                _ => None,
            }
            .or_else(|| matched_bg.map(|(_, bg_ln)| prev.bg_backoff + bg_ln));

            if let Some(trans_ln) = matched_trans {
                // An n-gram hit only replaces the transition term; the context-free static
                // marginal and reading adjustment stay the edge's own (`finalize_edges`), so
                // uncalibrated ext/user-dict scores never turn into a penalty exactly when
                // context supports the word.
                (trans_ln, e.uni_static_ln, e.uni_reading_adj)
            } else {
                (
                    prev.bg_backoff + prev.backoff + e.uni_lm_score,
                    e.uni_static_ln,
                    e.uni_reading_adj,
                )
            }
        }
        (Lang::En, Some(_)) => {
            let trans = match (prev.lm_id, e.lm_id) {
                (Some(p), Some(c)) => {
                    StaticLm::bigram_in_slice(prev.bg_base, prev.bg_keys, prev.bg_entries, p, c)
                        .map_or(e.static_unigram_ln, |(_, bg)| bg.max(e.static_unigram_ln))
                }
                _ => e.static_unigram_ln,
            };
            (trans, e.static_unigram_ln, 0.0)
        }
        (_, None) => (e.static_unigram_ln, e.static_unigram_ln, 0.0),
    };

    // Default IME state is Chinese (`Lang::Zh`), so entering an implicit lowercase English word
    // at start-of-input pays the same switch penalty as `Zh -> En` (protecting Chinese single
    // syllables like `tui`/`gui`/`can`/`man` while uppercase `TUI`/`GUI` or non-pinyin English
    // words still win cleanly).
    let effective_prev_lang = prev.lang.unwrap_or(Lang::Zh);
    let switch_penalty = if effective_prev_lang != e.lang {
        if e.explicit_en_case || prev.explicit_en {
            -0.2
        } else {
            cfg.code_switch_penalty
        }
    } else {
        0.0
    };

    // Two-stage Hierarchical Dirichlet Cache LM adaptation (strictly normalized: sum P == 1).
    let (user_unigram, user_bigram) = memory.adapt_transition_ln_cached(
        mem_cache,
        lm_score,
        static_uni_ln,
        e.user_unigram_count,
        prev.word_hash,
        prev.user_c_out,
        e.text_hash,
    );

    let total = lm_score
        + reading_adj
        + e.pinyin_penalty
        + e.tomb_penalty
        + switch_penalty
        + cfg.word_insertion_penalty
        + user_unigram
        + user_bigram;

    (
        StepScores {
            lm_score,
            reading_adj,
            pinyin_penalty: e.pinyin_penalty,
            switch_penalty,
            word_penalty: cfg.word_insertion_penalty,
            user_unigram,
            user_bigram,
            total,
        },
        next_bg_id,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_nbest(
    input: &str,
    init_ctx: PrevContext<'_>,
    edges: &[WordEdge<'_>],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
    ws: &mut DecodeWorkspace,
) -> Vec<DecodedPath> {
    let bytes = input.as_bytes();
    let len = bytes.len();

    if ws.edges_by_start.len() < len + 1 {
        ws.edges_by_start.resize_with(len + 1, Vec::new);
    }
    for slot in &mut ws.edges_by_start[..=len] {
        slot.clear();
    }
    for (idx, e) in edges.iter().enumerate() {
        if e.start <= len {
            ws.edges_by_start[e.start].push(idx);
        }
    }

    if ws.layers.len() < len + 1 {
        ws.layers.resize_with(len + 1, Vec::new);
    }
    for slot in &mut ws.layers[..=len] {
        slot.clear();
    }
    ws.layers[0].push(DpState {
        word_hash: init_ctx.word_hash,
        lm_id: init_ctx.lm_id,
        bg_id: init_ctx.bg_id,
        lang: init_ctx.lang,
        explicit_en: init_ctx.explicit_en,
        best_g: 0.0,
        arc_head: ARC_NONE,
        arc_count: 0,
        sorted_off: 0,
        sorted_len: 0,
    });

    // Flat arena storing all incoming arcs as per-state intrusive linked lists (zero
    // per-DpState Vec allocations), paired with an O(1) `(word_hash, bg_id, end+flags)`
    // lookup table (safe because `layers[e.end]` is append-only until outer loop reaches `e.end`).
    ws.arc_arena.clear();
    ws.state_index.clear();
    let edges_by_start = &ws.edges_by_start;
    let layers = &mut ws.layers;
    let arc_arena = &mut ws.arc_arena;
    let state_index = &mut ws.state_index;
    let cur_states = &mut ws.cur_states;

    for pos in 0..len {
        if layers[pos].is_empty() {
            continue;
        }
        if layers[pos].len() > cfg.beam_width {
            layers[pos].sort_unstable_by(|a, b| b.best_g.total_cmp(&a.best_g));
            layers[pos].truncate(cfg.beam_width);
        }

        let mut edge_start = pos;
        while edge_start < len && bytes[edge_start] == b'\'' {
            edge_start += 1;
        }
        if edge_start >= len {
            continue;
        }
        let outgoing = &edges_by_start[edge_start];
        if outgoing.is_empty() {
            continue;
        }

        cur_states.clear();
        for s in &layers[pos] {
            cur_states.push(LayerStateSnap {
                word_hash: s.word_hash,
                lm_id: s.lm_id,
                bg_id: s.bg_id,
                lang: s.lang,
                explicit_en: s.explicit_en,
                best_g: s.best_g,
            });
        }

        for (prev_idx, st) in cur_states.iter().enumerate() {
            let step_ctx = PrevContext::from_word(
                st.word_hash,
                st.lm_id,
                st.bg_id,
                st.lang,
                st.explicit_en,
                lex.lm,
                memory,
            );
            for &edge_idx in outgoing {
                let e = &edges[edge_idx];
                debug_assert!(e.end > pos);
                let (step, next_bg_id) =
                    eval_step_scores(&step_ctx, e, lex.lm, memory, mem_cache, cfg);
                let cand_g = st.best_g + step.total;
                let dst = &mut layers[e.end];
                let arc = IncomingArc {
                    prev_pos: pos as u16,
                    prev_state: prev_idx as u16,
                    edge_idx: edge_idx as u32,
                    step_score: step.total,
                };
                let state_key = (
                    e.text_hash,
                    next_bg_id.unwrap_or(u32::MAX),
                    ((e.end as u32) << 8) | ((e.lang as u32) << 1) | u32::from(e.explicit_en_case),
                );

                if let Some(&s_idx) = state_index.get(&state_key) {
                    let existing = &mut dst[s_idx as usize];
                    if cand_g > existing.best_g {
                        existing.best_g = cand_g;
                    }
                    let node_idx = arc_arena.len() as u32;
                    arc_arena.push((arc, existing.arc_head));
                    existing.arc_head = node_idx;
                    existing.arc_count = existing.arc_count.saturating_add(1);
                } else {
                    let s_idx = dst.len() as u32;
                    state_index.insert(state_key, s_idx);
                    let node_idx = arc_arena.len() as u32;
                    arc_arena.push((arc, ARC_NONE));
                    dst.push(DpState {
                        word_hash: e.text_hash,
                        lm_id: e.lm_id,
                        bg_id: next_bg_id,
                        lang: Some(e.lang),
                        explicit_en: e.explicit_en_case,
                        best_g: cand_g,
                        arc_head: node_idx,
                        arc_count: 1,
                        sorted_off: ARC_NONE,
                        sorted_len: 0,
                    });
                }
            }
        }
    }

    let target_pos = (0..=len)
        .rev()
        .find(|&p| p > 0 && !layers[p].is_empty())
        .unwrap_or(0);
    if target_pos == 0 {
        ws.suffix_h.clear();
        return Vec::new();
    }
    if layers[target_pos].len() > cfg.beam_width {
        layers[target_pos].sort_unstable_by(|a, b| b.best_g.total_cmp(&a.best_g));
        layers[target_pos].truncate(cfg.beam_width);
    }

    let heap = &mut ws.heap;
    heap.clear();
    for (s_idx, state) in layers[target_pos].iter().enumerate() {
        heap.push(AStarNode {
            f_score: state.best_g,
            g_back: 0.0,
            pos: target_pos as u16,
            state_idx: s_idx as u16,
            arena_tail: ASTAR_ROOT,
        });
    }

    // Flat arenas: `arena` stores `(edge_idx, parent_arena_idx)` for A* paths;
    // `sorted_arcs` lazily stores top-6 sorted incoming arcs for visited DP states.
    let arena = &mut ws.astar_arena;
    let sorted_arcs = &mut ws.sorted_arcs;
    arena.clear();
    sorted_arcs.clear();
    let mut paths: Vec<DecodedPath> = Vec::new();
    let mut seen_texts: FastHashSet<String> = FastHashSet::default();
    let mut expansions = 0usize;

    let extract_limit = cfg.nbest_sentences.saturating_add(4);
    while let Some(node) = heap.pop() {
        if paths.len() >= extract_limit || expansions >= 256 {
            break;
        }
        expansions += 1;

        if node.pos == 0 {
            let mut edge_indices = Vec::new();
            let mut cur = node.arena_tail;
            while cur != ASTAR_ROOT {
                let (ei, prev) = arena[cur as usize];
                edge_indices.push(ei as usize);
                cur = prev;
            }
            let total_bytes: usize = edge_indices.iter().map(|&idx| edges[idx].text.len()).sum();
            let mut text = String::with_capacity(total_bytes);
            for &idx in &edge_indices {
                text.push_str(edges[idx].text);
            }
            if seen_texts.insert(text) {
                paths.push(DecodedPath {
                    edge_indices,
                    score: node.g_back,
                });
            }
            continue;
        }

        let pos = node.pos as usize;
        let state_idx = node.state_idx as usize;
        let (off, slen) = if layers[pos][state_idx].sorted_off == ARC_NONE {
            let start = sorted_arcs.len();
            let mut cur = layers[pos][state_idx].arc_head;
            while cur != ARC_NONE {
                let (arc, next) = arc_arena[cur as usize];
                sorted_arcs.push(arc);
                cur = next;
            }
            sorted_arcs[start..].sort_unstable_by(|a, b| {
                let fa = layers[a.prev_pos as usize][a.prev_state as usize].best_g + a.step_score;
                let fb = layers[b.prev_pos as usize][b.prev_state as usize].best_g + b.step_score;
                fb.total_cmp(&fa)
            });
            let keep = (sorted_arcs.len() - start).min(6);
            sorted_arcs.truncate(start + keep);
            let st = &mut layers[pos][state_idx];
            st.sorted_off = start as u32;
            st.sorted_len = keep as u16;
            (start, keep)
        } else {
            let st = &layers[pos][state_idx];
            (st.sorted_off as usize, st.sorted_len as usize)
        };

        for k in 0..slen {
            let arc = sorted_arcs[off + k];
            let prev_best_g = layers[arc.prev_pos as usize][arc.prev_state as usize].best_g;
            let next_g_back = node.g_back + arc.step_score;
            let tail_idx = arena.len() as u32;
            arena.push((arc.edge_idx, node.arena_tail));
            heap.push(AStarNode {
                f_score: next_g_back + prev_best_g,
                g_back: next_g_back,
                pos: arc.prev_pos,
                state_idx: arc.prev_state,
                arena_tail: tail_idx,
            });
        }
    }

    // Compute unigram-level backward suffix best scores `suffix_h[pos]` to `target_pos`
    // reusing `edges_by_start` and the precomputed `WordEdge::unigram_score`.
    let suffix_h = &mut ws.suffix_h;
    suffix_h.clear();
    suffix_h.resize(target_pos + 1, f32::NEG_INFINITY);
    suffix_h[target_pos] = 0.0;
    for pos in (0..target_pos).rev() {
        if bytes[pos] == b'\'' {
            suffix_h[pos] = suffix_h[pos + 1];
            continue;
        }
        let mut best = f32::NEG_INFINITY;
        for &ei in &edges_by_start[pos] {
            let e = &edges[ei];
            if e.end <= target_pos {
                let tail = suffix_h[e.end];
                if tail.is_finite() {
                    let cand = e.unigram_score + tail;
                    if cand > best {
                        best = cand;
                    }
                }
            }
        }
        suffix_h[pos] = best;
    }

    paths
}

#[inline]
fn make_trace_step(e: &WordEdge<'_>, s: StepScores) -> TraceStep {
    TraceStep {
        start: e.start,
        end: e.end,
        text: e.text.to_string(),
        lang: e.lang,
        lm_score: s.lm_score,
        reading_adj: s.reading_adj,
        pinyin_penalty: s.pinyin_penalty,
        switch_penalty: s.switch_penalty,
        word_penalty: s.word_penalty,
        user_unigram: s.user_unigram,
        user_bigram: s.user_bigram,
        step_total: s.total,
    }
}

fn build_path_trace(
    init_ctx: PrevContext<'_>,
    path: &DecodedPath,
    edges: &[WordEdge<'_>],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
) -> Vec<TraceStep> {
    let mut out = Vec::with_capacity(path.edge_indices.len());
    let mut ctx = init_ctx;

    for &ei in &path.edge_indices {
        let e = &edges[ei];
        let (s, next_bg_id) = eval_step_scores(&ctx, e, lex.lm, memory, mem_cache, cfg);
        out.push(make_trace_step(e, s));
        ctx = PrevContext::from_word(
            e.text_hash,
            e.lm_id,
            next_bg_id,
            Some(e.lang),
            e.explicit_en_case,
            lex.lm,
            memory,
        );
    }
    out
}

#[inline]
fn single_edge_kind(e: &WordEdge<'_>, full_span: bool) -> CandidateKind {
    if e.is_prefix_completion {
        CandidateKind::PrefixWord
    } else if e.lang == Lang::Zh && e.char_count == 1 {
        CandidateKind::SingleChar
    } else if full_span {
        CandidateKind::ExactWord
    } else {
        CandidateKind::PrefixWord
    }
}

#[inline]
fn candidate_from_edge(e: &WordEdge<'_>, full_span: bool, score: f32) -> Candidate {
    Candidate {
        text: e.text.to_string(),
        consumed_bytes: e.end,
        segments: vec![LearnedSegment {
            word: e.text.to_string(),
            lang: e.lang,
            syllables: e.syllables.to_vec(),
        }],
        segment_spans: vec![(e.start, e.end)],
        last_lang: e.lang,
        score,
        kind: single_edge_kind(e, full_span),
    }
}

/// Collects all exact full-pinyin syllable segmentations covering `dag.len`
/// in `1..=max_syls` syllables (skipping `'` separators between syllables).
fn collect_exact_full_segmentations(
    bytes: &[u8],
    dag: &SyllableDag,
    max_syls: usize,
) -> Vec<Vec<SyllableId>> {
    fn dfs(
        bytes: &[u8],
        dag: &SyllableDag,
        pos: usize,
        max_syls: usize,
        stack: &mut Vec<SyllableId>,
        out: &mut Vec<Vec<SyllableId>>,
    ) {
        if out.len() >= 8 {
            return;
        }
        if pos == dag.len {
            if !stack.is_empty() {
                out.push(stack.clone());
            }
            return;
        }
        if stack.len() >= max_syls {
            return;
        }
        let mut step_pos = pos;
        if !stack.is_empty() {
            while step_pos < dag.len && bytes[step_pos] == b'\'' {
                step_pos += 1;
            }
        }
        if step_pos >= dag.len {
            return;
        }
        for edge in &dag.edges_from[step_pos] {
            if edge.kind == EdgeKind::Exact {
                stack.push(edge.range.lo);
                dfs(bytes, dag, edge.end as usize, max_syls, stack, out);
                stack.pop();
            }
        }
    }

    let mut out = Vec::new();
    let mut stack = Vec::with_capacity(max_syls);
    dfs(bytes, dag, 0, max_syls, &mut stack, &mut out);
    out
}

/// Collects supplemental exact-match Chinese `WordEdge`s for `syllables` covering
/// `[start..end]` across `sys_zh`, `ext_zhs`, and `UserMemory` using the exact same
/// tombstone and dedup rules as `build_word_lattice`, ready for `eval_step_scores`.
#[allow(clippy::too_many_arguments)]
fn collect_exact_zh_edges<'a>(
    start: usize,
    end: usize,
    syllables: &[SyllableId],
    lex: &Lexicon<'a>,
    memory: &'a UserMemory,
    mem_cache: &MemoryEvalCache,
    dedup: &mut DedupMap,
    cfg: &DecoderConfig,
) -> Vec<WordEdge<'a>> {
    let has_user_zh = memory.has_zh_words();
    let mut builder = LatticeBuilder::with_dedup(16, dedup);
    let mut emit = |word: &'a str,
                    static_ln: f32,
                    precomputed_count: Option<f32>,
                    from_user: bool,
                    lm_calibrated: bool| {
        let user_count = precomputed_count.unwrap_or_else(|| {
            if has_user_zh {
                memory.zh_unigram_count(syllables, word)
            } else {
                0.0
            }
        });
        builder.insert(
            start,
            end,
            word,
            Lang::Zh,
            syllables,
            static_ln,
            0.0,
            user_count,
            false,
            false,
            from_user,
            lm_calibrated,
            memory,
        );
    };

    let sys_cal = lex.sys_zh.is_lm_calibrated();
    for (word, ln_p) in lex.sys_zh.lookup_exact(syllables, cfg.pagination_posting_limit) {
        emit(word, ln_p, None, false, sys_cal);
    }
    for ext in lex.ext_zhs {
        let ext_cal = ext.is_lm_calibrated();
        for (word, ln_p) in ext.lookup_exact(syllables, 16) {
            emit(word, ln_p + cfg.ext_dict_bias, None, false, ext_cal);
        }
    }
    if has_user_zh {
        for (word, count) in memory.lookup_zh_exact(syllables) {
            emit(word, -14.5, Some(count), true, false);
        }
    }

    let mut edges = builder.edges;
    finalize_edges(&mut edges, lex.lm, memory, mem_cache, cfg);
    edges
}

enum TopOrigin<'a> {
    Path(usize),
    LatticeEdge(usize),
    Supplemental(WordEdge<'a>),
}

/// Mixes N-Best sentences, full-span exact words (with full pagination beyond
/// `node_posting_limit`), start-anchored prefix words, full-pagination single
/// characters, and raw ASCII using the same unified scoring model, and aligns
/// `top_trace` to the final `candidates[0]` when `cfg.include_trace` is enabled.
#[allow(clippy::too_many_arguments)]
fn mix_candidates<'a>(
    raw_input: &str,
    eff_input: &str,
    dag: &SyllableDag,
    init_ctx: PrevContext<'_>,
    edges: &[WordEdge<'a>],
    nbest: &[DecodedPath],
    suffix_h: &[f32],
    lex: &Lexicon<'a>,
    memory: &'a UserMemory,
    mem_cache: &MemoryEvalCache,
    dedup: &mut DedupMap,
    cfg: &DecoderConfig,
) -> (Vec<Candidate>, Vec<TraceStep>) {
    let eff_len = eff_input.len();
    let mut out: Vec<Candidate> = Vec::with_capacity(48);
    let mut seen: FastHashSet<String> = FastHashSet::default();

    let eval_single_edge = |e: &WordEdge<'_>| -> StepScores {
        eval_step_scores(&init_ctx, e, lex.lm, memory, mem_cache, cfg).0
    };
    let score_single_edge = |e: &WordEdge<'_>| -> f32 { eval_single_edge(e).total };

    let build_path_candidate = |path: &DecodedPath| -> Candidate {
        let total_len: usize = path.edge_indices.iter().map(|&i| edges[i].text.len()).sum();
        let mut text = String::with_capacity(total_len);
        for &i in &path.edge_indices {
            text.push_str(edges[i].text);
        }
        let consumed = path.edge_indices.last().map(|&i| edges[i].end).unwrap_or(0);
        let last_lang = path
            .edge_indices
            .last()
            .map(|&i| edges[i].lang)
            .unwrap_or(Lang::Zh);
        let segments: Vec<LearnedSegment> = path
            .edge_indices
            .iter()
            .map(|&i| LearnedSegment {
                word: edges[i].text.to_string(),
                lang: edges[i].lang,
                syllables: edges[i].syllables.to_vec(),
            })
            .collect();
        let segment_spans: Vec<(usize, usize)> = path
            .edge_indices
            .iter()
            .map(|&i| (edges[i].start, edges[i].end))
            .collect();
        let kind = if path.edge_indices.len() == 1 {
            single_edge_kind(&edges[path.edge_indices[0]], consumed == eff_len)
        } else {
            CandidateKind::Sentence
        };
        Candidate {
            text,
            consumed_bytes: consumed,
            segments,
            segment_spans,
            last_lang,
            score: path.score,
            kind,
        }
    };

    let mut top_winner_origin: Option<TopOrigin<'a>> = None;

    {
        let mut push_cand = |c: Candidate| -> bool {
            if seen.insert(c.text.clone()) {
                out.push(c);
                true
            } else {
                false
            }
        };

        let path_static_score = |path: &DecodedPath| -> f32 {
            let mut ctx = init_ctx;
            let mut total = 0.0f32;
            for &ei in &path.edge_indices {
                let e = &edges[ei];
                let (step, next_bg_id) =
                    eval_step_scores(&ctx, e, lex.lm, memory, mem_cache, cfg);
                total += step.total - step.user_unigram - step.user_bigram;
                ctx = PrevContext::from_word(
                    e.text_hash,
                    e.lm_id,
                    next_bg_id,
                    Some(e.lang),
                    e.explicit_en_case,
                    lex.lm,
                    memory,
                );
            }
            total
        };

        let target_pos = suffix_h.len().saturating_sub(1);

        // 1 & 2. Always keep top-1 full-span path; when top-1 is a single English word,
        //        still keep the primary all-Chinese multi-word sentence (within static
        //        gap `<= 4.5` so typo garbage on pure English words stays filtered) so
        //        English Rank-1 never erases a genuine Chinese full-span decoding.
        //        Additional secondary multi-word sentences (up to `cfg.nbest_sentences`
        //        total) are kept only when short (`<= 3` chars) AND within `2.2` of the
        //        best static LM path.
        let mut top_full: Vec<(Candidate, TopOrigin<'a>)> = Vec::with_capacity(32);
        let mut best_zh_full_score = f32::NEG_INFINITY;
        let mut best_en_exact_score = f32::NEG_INFINITY;
        let mut best_static_score: Option<f32> = None;
        let mut kept_multi_word = 0usize;
        let top0_is_en_single = nbest
            .first()
            .is_some_and(|p| p.edge_indices.len() == 1 && edges[p.edge_indices[0]].lang == Lang::En);
        for (rank, path) in nbest.iter().enumerate() {
            let is_multi = path.edge_indices.len() >= 2;
            let is_all_zh = path.edge_indices.iter().all(|&i| edges[i].lang == Lang::Zh);
            if rank > 0 {
                if !is_multi || kept_multi_word >= cfg.nbest_sentences {
                    continue;
                }
                if top0_is_en_single && kept_multi_word == 0 && is_all_zh {
                    let base_static =
                        *best_static_score.get_or_insert_with(|| path_static_score(&nbest[0]));
                    let p_static = path_static_score(path);
                    if base_static - p_static > 4.5 {
                        continue;
                    }
                    best_static_score = Some(p_static);
                } else {
                    let total_chars: usize = path
                        .edge_indices
                        .iter()
                        .map(|&i| edges[i].char_count as usize)
                        .sum();
                    if total_chars > 3 {
                        continue;
                    }
                    let base_static =
                        *best_static_score.get_or_insert_with(|| path_static_score(&nbest[0]));
                    let p_static = path_static_score(path);
                    if base_static - p_static > 2.2 {
                        continue;
                    }
                    if p_static > base_static {
                        best_static_score = Some(p_static);
                    }
                }
            }
            if is_multi {
                kept_multi_word += 1;
            }
            if target_pos == eff_len && is_all_zh {
                best_zh_full_score = best_zh_full_score.max(path.score);
            }
            top_full.push((build_path_candidate(path), TopOrigin::Path(rank)));
        }

        let mut prefix_completions: Vec<(usize, f32)> = Vec::new();
        for (ei, e) in edges.iter().enumerate() {
            if e.start == 0 && e.end == eff_len {
                let score = score_single_edge(e);
                if e.is_prefix_completion {
                    prefix_completions.push((ei, score));
                } else {
                    if e.lang == Lang::Zh {
                        best_zh_full_score = best_zh_full_score.max(score);
                    } else {
                        best_en_exact_score = best_en_exact_score.max(score);
                    }
                    top_full.push((candidate_from_edge(e, true, score), TopOrigin::LatticeEdge(ei)));
                }
            }
        }

        for syls in collect_exact_full_segmentations(eff_input.as_bytes(), dag, 4) {
            for e in collect_exact_zh_edges(0, eff_len, &syls, lex, memory, mem_cache, dedup, cfg) {
                let score = score_single_edge(&e);
                best_zh_full_score = best_zh_full_score.max(score);
                let cand = candidate_from_edge(&e, true, score);
                top_full.push((cand, TopOrigin::Supplemental(e)));
            }
        }

        // Only surface full-span English prefix completions in `top_full` when no much
        // better Chinese full-span match exists (`<= 2.2` including `en_prefix_penalty`)
        // AND the completion is close to any exact English match (`<= 1.3` excluding the
        // prefix penalty, keeping `prog -> program` while hiding weak suffixes on `hello`).
        for (ei, score) in prefix_completions {
            let en_base_score = score - edges[ei].pinyin_penalty;
            if best_zh_full_score - score <= 2.2 && best_en_exact_score - en_base_score <= 1.3 {
                top_full.push((
                    candidate_from_edge(&edges[ei], true, score),
                    TopOrigin::LatticeEdge(ei),
                ));
            }
        }

        top_full.sort_by(|(a, _), (b, _)| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.segments.len().cmp(&b.segments.len()))
        });

        for (c, origin) in top_full {
            if push_cand(c) && top_winner_origin.is_none() {
                top_winner_origin = Some(origin);
            }
        }

        // 4. Unified partial prefixes (`consumed < eff_len`): start-anchored lattice
        //    words/chars and full pagination postings for the longest exact first
        //    syllable — ranked in one full-input probability space `score + suffix_h[end]`.
        if target_pos > 0 {
            let mut prefixes: Vec<(f32, Candidate)> = Vec::with_capacity(96);

            for e in edges
                .iter()
                .filter(|e| e.start == 0 && e.end < eff_len && e.end <= target_pos)
            {
                let tail = suffix_h[e.end];
                if tail.is_finite() {
                    let score = score_single_edge(e);
                    prefixes.push((score + tail, candidate_from_edge(e, false, score)));
                }
            }

            if let Some(first_edge) = dag.edges_from[0]
                .iter()
                .filter(|e| e.kind == EdgeKind::Exact)
                .max_by_key(|e| e.end)
            {
                let span = first_edge.end as usize;
                if span < eff_len && span <= target_pos && suffix_h[span].is_finite() {
                    let tail = suffix_h[span];
                    let syls = [first_edge.range.lo];
                    for e in collect_exact_zh_edges(0, span, &syls, lex, memory, mem_cache, dedup, cfg) {
                        let score = score_single_edge(&e);
                        prefixes.push((score + tail, candidate_from_edge(&e, false, score)));
                    }
                }
            }

            prefixes.sort_by(|(ra, a), (rb, b)| {
                rb.total_cmp(ra)
                    .then_with(|| b.consumed_bytes.cmp(&a.consumed_bytes))
                    .then_with(|| a.segments.len().cmp(&b.segments.len()))
            });
            for (_, c) in prefixes {
                push_cand(c);
            }
        }
    }

    // 5b. Post-decode symbol & emoji attachment (never enters Viterbi lattice or pollutes LM/memory).
    if let Some(sym_table) = lex.symbols {
        let mut insertions: Vec<(usize, Vec<Candidate>)> = Vec::new();
        let make_sym = |text: &str, score: f32| Candidate {
            text: text.to_string(),
            consumed_bytes: eff_len,
            segments: Vec::new(),
            segment_spans: Vec::new(),
            last_lang: Lang::En,
            score,
            kind: CandidateKind::Symbol,
        };

        // 1. Exact ASCII/code key lookup (e.g. `alpha -> α, Α`, `Alpha -> Α, α`, `sqrt -> √`).
        //    Attaches right after `out[0]` so it never overrides the top-1 English/Chinese winner.
        if !out.is_empty() {
            let mut ascii_syms: Vec<Candidate> = Vec::new();
            let mut push_from_key = |key: &str| {
                for s in sym_table.lookup(key) {
                    if ascii_syms.len() < 4 && seen.insert(s.to_string()) {
                        ascii_syms.push(make_sym(s, out[0].score - 0.05));
                    }
                }
            };
            push_from_key(eff_input);
            if eff_input.bytes().any(|b| b.is_ascii_uppercase()) {
                let lower = eff_input.to_ascii_lowercase();
                push_from_key(&lower);
            }
            if !ascii_syms.is_empty() {
                insertions.push((0, ascii_syms));
            }
        }

        // 2. Semantic word -> Emoji/symbol lookup on top full-span single-word candidates
        //    (e.g. `kaixin` -> `1. 开心, 2. 😄`, `gou` -> `1. 狗, 2. 🐶`).
        let mut word_hits = 0usize;
        for (idx, cand) in out.iter().enumerate() {
            if word_hits >= 2 {
                break;
            }
            if cand.consumed_bytes != eff_len || cand.segments.len() != 1 {
                continue;
            }
            let mut syms: Vec<Candidate> = Vec::new();
            for s in sym_table.lookup(&cand.text) {
                if syms.len() < 2 && seen.insert(s.to_string()) {
                    syms.push(make_sym(s, cand.score - 0.05));
                }
            }
            if !syms.is_empty() {
                word_hits += 1;
                insertions.push((idx, syms));
            }
        }

        insertions.sort_by_key(|a| a.0);
        for (idx, syms) in insertions.into_iter().rev() {
            let insert_at = (idx + 1).min(out.len());
            out.splice(insert_at..insert_at, syms);
        }
    }

    // 6. Raw ASCII fallback candidate.
    let raw_cand = Candidate {
        text: raw_input.to_string(),
        consumed_bytes: raw_input.len(),
        segments: vec![LearnedSegment {
            word: raw_input.to_string(),
            lang: Lang::En,
            syllables: Vec::new(),
        }],
        segment_spans: vec![(0, raw_input.len())],
        last_lang: Lang::En,
        score: -20.0,
        kind: CandidateKind::RawAscii,
    };
    if seen.insert(raw_cand.text.clone()) {
        if !out.iter().any(|c| c.consumed_bytes == eff_len) {
            out.insert(0, raw_cand);
        } else {
            out.push(raw_cand);
        }
    }

    // Align `top_trace` once final `out[0]` is settled (and skip work when disabled).
    let top_trace = if !cfg.include_trace
        || out.first().is_none_or(|c| c.kind == CandidateKind::RawAscii)
    {
        Vec::new()
    } else {
        match top_winner_origin {
            Some(TopOrigin::Path(idx)) => {
                build_path_trace(init_ctx, &nbest[idx], edges, lex, memory, mem_cache, cfg)
            }
            Some(TopOrigin::LatticeEdge(idx)) => {
                let e = &edges[idx];
                vec![make_trace_step(e, eval_single_edge(e))]
            }
            Some(TopOrigin::Supplemental(ref e)) => {
                vec![make_trace_step(e, eval_single_edge(e))]
            }
            None => Vec::new(),
        }
    };

    (out, top_trace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        quantize_ln, serialize_image, EnTrieNode, InitialEntry, LmBigram, LmUnigram, Posting,
        ZhTrieNode, FLAG_LM_CALIBRATED, MAGIC_EN_DICT, MAGIC_LM, MAGIC_ZH_DICT,
    };
    use crate::memory::MemoryConfig;
    use crate::syllable::{pack_syllable_initials, parse_pinyin_sequence};
    use std::collections::{BTreeMap, HashMap};

    fn make_zh_dict(entries: &[(&str, &str, f32)], flags: u32) -> ZhDict {
        #[derive(Default)]
        struct Node {
            children: BTreeMap<u16, usize>,
            postings: Vec<(String, f32)>,
        }
        let mut arena = vec![Node::default()];
        let mut initial_map: BTreeMap<u64, Vec<(String, f32)>> = BTreeMap::new();
        for &(word, py, ln_p) in entries {
            let syls = parse_pinyin_sequence(py).unwrap();
            let mut cur = 0usize;
            for &s in &syls {
                let next = if let Some(&c) = arena[cur].children.get(&s.0) {
                    c
                } else {
                    let id = arena.len();
                    arena.push(Node::default());
                    arena[cur].children.insert(s.0, id);
                    id
                };
                cur = next;
            }
            arena[cur].postings.push((word.to_string(), ln_p));
            if (2..=8).contains(&syls.len())
                && let Some(key) = pack_syllable_initials(&syls)
            {
                initial_map.entry(key).or_default().push((word.to_string(), ln_p));
            }
        }

        let mut bfs = vec![(0usize, 0u16)];
        let mut child_ranges = Vec::new();
        let mut head = 0usize;
        while head < bfs.len() {
            let (aid, _) = bfs[head];
            head += 1;
            let start = bfs.len() as u32;
            let count = arena[aid].children.len() as u16;
            for (&syl, &caid) in &arena[aid].children {
                bfs.push((caid, syl));
            }
            child_ranges.push((start, count));
        }

        let mut nodes = Vec::new();
        let mut postings = Vec::new();
        let mut strings = Vec::new();
        for (i, &(aid, syl)) in bfs.iter().enumerate() {
            let mut ps = arena[aid].postings.clone();
            ps.sort_by(|a, b| b.1.total_cmp(&a.1));
            let p_off = postings.len() as u32;
            let p_len = ps.len() as u16;
            for (w, lp) in ps {
                let str_off = strings.len() as u32;
                let str_len = w.len() as u16;
                strings.extend_from_slice(w.as_bytes());
                postings.push(Posting {
                    str_off,
                    str_len,
                    log_prob_q: quantize_ln(lp),
                });
            }
            let (children_off, children_len) = child_ranges[i];
            nodes.push(ZhTrieNode {
                syllable_id: syl,
                postings_len: p_len,
                children_len,
                _pad: 0,
                children_off,
                postings_off: p_off,
            });
        }

        let mut initials = Vec::new();
        let mut init_postings = Vec::new();
        for (key, mut ps) in initial_map {
            ps.sort_by(|a, b| b.1.total_cmp(&a.1));
            let p_off = init_postings.len() as u32;
            let p_len = ps.len() as u16;
            for (w, lp) in ps {
                let str_off = strings.len() as u32;
                let str_len = w.len() as u16;
                strings.extend_from_slice(w.as_bytes());
                init_postings.push(Posting {
                    str_off,
                    str_len,
                    log_prob_q: quantize_ln(lp),
                });
            }
            initials.push(InitialEntry {
                key,
                postings_off: p_off,
                postings_len: p_len,
                _pad: 0,
            });
        }

        let bytes = serialize_image(
            MAGIC_ZH_DICT,
            flags,
            &[
                bytemuck::cast_slice(&nodes),
                bytemuck::cast_slice(&postings),
                &strings,
                bytemuck::cast_slice(&initials),
                bytemuck::cast_slice(&init_postings),
            ],
        );
        ZhDict::from_bytes(&bytes).unwrap()
    }

    fn make_en_dict(entries: &[(&str, f32)]) -> EnDict {
        #[derive(Default)]
        struct Node {
            children: BTreeMap<u32, usize>,
            postings: Vec<(String, f32)>,
        }
        let mut arena = vec![Node::default()];
        for &(word, ln_p) in entries {
            let mut cur = 0usize;
            for &b in word.as_bytes() {
                let bit = en_char_to_bit(b).unwrap();
                let next = if let Some(&c) = arena[cur].children.get(&bit) {
                    c
                } else {
                    let id = arena.len();
                    arena.push(Node::default());
                    arena[cur].children.insert(bit, id);
                    id
                };
                cur = next;
            }
            arena[cur].postings.push((word.to_string(), ln_p));
        }
        let mut bfs = vec![0usize];
        let mut child_info = Vec::new();
        let mut head = 0usize;
        while head < bfs.len() {
            let aid = bfs[head];
            head += 1;
            let start = bfs.len() as u32;
            let mut bm = 0u64;
            for (&bit, &caid) in &arena[aid].children {
                bm |= 1u64 << bit;
                bfs.push(caid);
            }
            child_info.push((bm, start));
        }
        let mut nodes = Vec::new();
        let mut postings = Vec::new();
        let mut strings = Vec::new();
        for (i, &aid) in bfs.iter().enumerate() {
            let mut ps = arena[aid].postings.clone();
            ps.sort_by(|a, b| b.1.total_cmp(&a.1));
            let p_off = postings.len() as u32;
            let p_len = ps.len() as u16;
            for (w, lp) in ps {
                let str_off = strings.len() as u32;
                let str_len = w.len() as u16;
                strings.extend_from_slice(w.as_bytes());
                postings.push(Posting {
                    str_off,
                    str_len,
                    log_prob_q: quantize_ln(lp),
                });
            }
            let (child_bitmap, children_off) = child_info[i];
            nodes.push(EnTrieNode {
                child_bitmap,
                children_off,
                postings_off: p_off,
                postings_len: p_len,
                _pad: 0,
                _pad2: 0,
            });
        }
        let bytes = serialize_image(
            MAGIC_EN_DICT,
            0,
            &[
                bytemuck::cast_slice(&nodes),
                bytemuck::cast_slice(&postings),
                &strings,
            ],
        );
        EnDict::from_bytes(&bytes).unwrap()
    }

    fn make_lm(unigrams: &[(&str, f32, f32)], bigrams: &[(&str, &str, f32)]) -> StaticLm {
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
            .map(|&(w1, w2, lp)| {
                (
                    ((ids[w1] as u64) << 32) | (ids[w2] as u64),
                    LmBigram {
                        log_prob_q: quantize_ln(lp),
                        backoff_q: 0,
                    },
                )
            })
            .collect();
        b_list.sort_by_key(|x| x.0);
        let b_keys: Vec<u64> = b_list.iter().map(|x| x.0).collect();
        let b_entries: Vec<LmBigram> = b_list.iter().map(|x| x.1).collect();
        let bytes = serialize_image(
            MAGIC_LM,
            0,
            &[
                bytemuck::cast_slice(&u_hashes),
                bytemuck::cast_slice(&u_entries),
                bytemuck::cast_slice(&b_keys),
                bytemuck::cast_slice(&b_entries),
                &[],
                &[],
            ],
        );
        StaticLm::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn b4_secondary_sentence_rule_and_en_prefix_guard() {
        let zh = make_zh_dict(
            &[
                ("好", "hao", -5.0),
                ("的", "de", -3.1),
                ("得", "de", -4.5),
                ("我", "wo", -4.5),
                ("喜欢", "xi huan", -6.0),
                ("这个", "zhe ge", -6.2),
                ("这", "zhe", -5.5),
                ("个", "ge", -5.0),
                ("哥", "ge", -6.5),
                ("上海", "shang hai", -6.5),
                ("上", "shang", -5.5),
                ("海", "hai", -6.5),
            ],
            FLAG_LM_CALIBRATED,
        );
        let en = make_en_dict(&[
            ("shanghaied", -13.0),
            ("shanghais", -13.5),
            ("interface", -7.0),
            ("interfaces", -8.0),
        ]);
        let lm = make_lm(
            &[
                ("<unk>", -14.4, 0.0),
                ("好", -5.0, -0.3),
                ("的", -3.1, -0.3),
                ("得", -4.5, -0.3),
                ("我", -4.5, -0.3),
                ("喜欢", -6.0, -0.3),
                ("这个", -6.2, -0.3),
                ("这", -5.5, -0.3),
                ("个", -5.0, -0.3),
                ("哥", -6.5, -0.3),
                ("上海", -6.5, -0.3),
                ("上", -5.5, -0.3),
                ("海", -6.5, -0.3),
            ],
            &[("好", "的", -3.0), ("好", "得", -4.2), ("我", "喜欢", -3.5)],
        );
        let lex = Lexicon {
            sys_zh: &zh,
            ext_zhs: &[],
            en: Some(&en),
            lm: Some(&lm),
            symbols: None,
        };
        let mem = UserMemory::in_memory(MemoryConfig::default());
        let cfg = DecoderConfig::default();

        // Short multi-word (<= 3 chars): keeps close secondary full sentence (`好得`).
        let haode = decode("haode", None, &lex, &mem, &cfg);
        let haode_top: Vec<&str> = haode.candidates.iter().take(2).map(|c| c.text.as_str()).collect();
        assert_eq!(haode_top, vec!["好的", "好得"]);

        // Long multi-word (>= 4 chars): keeps only 1 optimal full sentence, no broken `我喜欢这`.
        let long = decode("woxihuanzhege", None, &lex, &mem, &cfg);
        assert_eq!(long.candidates[0].text, "我喜欢这个");
        assert!(!long.candidates.iter().any(|c| c.text == "我喜欢这"));
        assert!(!long.candidates.iter().any(|c| c.text == "我喜欢这哥"));
        assert_eq!(long.candidates[1].text, "我");

        // Low-scoring English full-span prefix completions must not precede Chinese prefixes.
        let sh = decode("shanghai", None, &lex, &mem, &cfg);
        assert_eq!(sh.candidates[0].text, "上海");
        assert!(!sh.candidates.iter().any(|c| c.text == "shanghaied"));
        assert!(!sh.candidates.iter().any(|c| c.text == "shanghais"));

        // Pure English prefix completion input (no exact full match) still surfaces completions.
        let interf = decode("interfa", None, &lex, &mem, &cfg);
        assert_eq!(interf.candidates[0].text, "interface");
    }

    #[test]
    fn ngram_hit_never_penalizes_uncalibrated_ext_word_supported_by_context() {
        // `事实` (calibrated system word) vs `实施` (only in an uncalibrated extension dict
        // with a compressed score, but in the LM with strong `开始 -> 实施` bigram support).
        let zh = make_zh_dict(
            &[("事实", "shi shi", -8.0), ("开始", "kai shi", -6.0)],
            FLAG_LM_CALIBRATED,
        );
        let ext_zhs = [make_zh_dict(&[("实施", "shi shi", -15.0)], 0)];
        let lm = make_lm(
            &[
                ("<unk>", -14.4, 0.0),
                ("事实", -8.0, 0.0),
                ("实施", -9.5, 0.0),
                ("开始", -6.0, -0.3),
            ],
            &[("开始", "实施", -7.0)],
        );
        let lex = Lexicon {
            sys_zh: &zh,
            ext_zhs: &ext_zhs,
            en: None,
            lm: Some(&lm),
            symbols: None,
        };
        let mem = UserMemory::in_memory(MemoryConfig::default());
        let cfg = DecoderConfig::default();

        assert_eq!(decode("shishi", None, &lex, &mem, &cfg).candidates[0].text, "事实");
        assert_eq!(
            decode("shishi", Some(("开始", Lang::Zh)), &lex, &mem, &cfg).candidates[0].text,
            "实施"
        );
    }

    #[test]
    fn m2_user_dict_merge_preserves_calibrated_static_score_and_prune_uses_lm() {
        let mut mem = UserMemory::in_memory(MemoryConfig::default());
        let syls = parse_pinyin_sequence("shui shan").unwrap();
        mem.learn_commit(
            None,
            &[LearnedSegment {
                word: "水杉".into(),
                lang: Lang::Zh,
                syllables: syls.clone(),
            }],
            false,
        );

        let mut dedup = DedupMap::default();
        let mut builder = LatticeBuilder::with_dedup(8, &mut dedup);
        // Simulate sys_zh jianpin shortcut (`from_user_dict = false`, `lm_calibrated = true`,
        // `user_unigram_count = 0.0`, `syllables = []`) followed by `memory.lookup_zh_initials`
        // (`from_user_dict = true`, placeholder `-14.5`, `count = 1.0`, `syllables = [shui, shan]`).
        builder.insert(0, 2, "水杉", Lang::Zh, &[], -9.5, -2.8, 0.0, false, false, false, true, &mem);
        builder.insert(0, 2, "水杉", Lang::Zh, &syls, -14.5, -2.5, 1.0, false, false, true, false, &mem);
        assert_eq!(builder.edges.len(), 1);
        let merged = &builder.edges[0];
        assert!(merged.lm_calibrated, "calibrated flag must survive user-dict merge");
        assert_eq!(merged.static_unigram_ln, -9.5, "static score must not be clobbered by -14.5");
        assert_eq!(merged.pinyin_penalty, -2.5);
        assert_eq!(merged.user_unigram_count, 1.0);
        assert!(merged.from_user_dict);
        assert_eq!(merged.syllables.as_slice(), syls.as_slice());

        // Reverse insertion order produces the exact same merged static source.
        let mut rev_dedup = DedupMap::default();
        let mut rev = LatticeBuilder::with_dedup(8, &mut rev_dedup);
        rev.insert(0, 2, "水杉", Lang::Zh, &syls, -14.5, -2.5, 1.0, false, false, true, false, &mem);
        rev.insert(0, 2, "水杉", Lang::Zh, &[], -9.5, -2.8, 0.0, false, false, false, true, &mem);
        let merged_rev = &rev.edges[0];
        assert!(merged_rev.lm_calibrated);
        assert_eq!(merged_rev.static_unigram_ln, -9.5);
        assert_eq!(merged_rev.pinyin_penalty, -2.5);
        assert_eq!(merged_rev.user_unigram_count, 1.0);
        assert_eq!(merged_rev.syllables.as_slice(), syls.as_slice());

        // LM-aware pruning: >16 uncalibrated 2-char candidates on span (0..6) must retain
        // an entry whose LM unigram (-3.0) lifts its `eval_edge_unigram_score` above
        // LM-OOV competitors that only had higher raw dict scores (-5.0..-6.7).
        let words = [
            "事实", "实施", "实时", "时事", "师事", "视事", "实事", "世事", "逝世",
            "石狮", "失实", "试石", "誓师", "食肆", "适时", "势狮", "示事", "室石",
        ];
        let mut entries: Vec<(&str, &str, f32)> = words
            .iter()
            .enumerate()
            .map(|(i, &w)| (w, "shi shi", -5.0 - 0.1 * i as f32))
            .collect();
        entries.push(("史诗", "shi shi", -10.0)); // lowest raw dict score, highest LM score
        let zh_many = make_zh_dict(&entries, 0);
        let lm_boost = make_lm(&[("<unk>", -14.4, 0.0), ("史诗", -3.0, 0.0)], &[]);
        let lex = Lexicon {
            sys_zh: &zh_many,
            ext_zhs: &[],
            en: None,
            lm: Some(&lm_boost),
            symbols: None,
        };
        let cfg = DecoderConfig {
            node_posting_limit: 25,
            ..Default::default()
        };
        let dag = SyllableDag::build("shishi", &cfg.dag);
        let empty_mem = UserMemory::in_memory(MemoryConfig::default());
        let empty_cache = empty_mem.eval_cache();
        let mut ws = DecodeWorkspace::default();
        let kept = build_word_lattice(
            "shishi",
            &dag,
            &lex,
            &empty_mem,
            &empty_cache,
            &cfg,
            &mut ws.dedup,
            &mut ws.syl_stack,
            &mut ws.prune_order,
            &mut ws.prune_keep,
        );
        assert!(
            kept.iter().any(|e| e.text == "史诗"),
            "LM-scored pruning must retain LM-high word"
        );
    }

    #[test]
    fn m3_lm_oov_single_char_tombstone_demotes_and_keeps_reading_adj_clean() {
        let zh = make_zh_dict(
            &[
                ("䶮", "yan", -8.0),
                ("晏", "yan", -10.0),
                ("一", "yi", -4.0),
            ],
            FLAG_LM_CALIBRATED,
        );
        let lm = make_lm(&[("<unk>", -14.44, 0.0), ("一", -4.0, 0.0)], &[]);
        let lex = Lexicon {
            sys_zh: &zh,
            ext_zhs: &[],
            en: None,
            lm: Some(&lm),
            symbols: None,
        };
        let mut mem = UserMemory::in_memory(MemoryConfig::default());
        let cfg = DecoderConfig {
            include_trace: true,
            ..Default::default()
        };

        let before = decode("yan", None, &lex, &mem, &cfg);
        assert_eq!(before.candidates[0].text, "䶮");

        // Tombstoning LM-OOV single char must demote it by ~12.0 (not swallowed by `lm.unk_ln()`).
        mem.forget_word("䶮");
        let after = decode("yan", None, &lex, &mem, &cfg);
        assert_eq!(after.candidates[0].text, "晏");
        let c_yan = after.candidates.iter().find(|c| c.text == "晏").unwrap();
        let c_tomb = after.candidates.iter().find(|c| c.text == "䶮").unwrap();
        assert!(
            c_yan.score - c_tomb.score > 10.0,
            "LM-OOV tombstone must apply full -12.0 demotion: {} vs {}",
            c_yan.score,
            c_tomb.score
        );

        // Tombstoned LM-in-vocab single char keeps `reading_adj == 0.0` while `step_total` drops -12.0.
        mem.forget_word("一");
        let yi = decode("yi", None, &lex, &mem, &cfg);
        assert_eq!(yi.candidates[0].text, "一");
        assert_eq!(yi.top_trace.len(), 1);
        assert_eq!(yi.top_trace[0].reading_adj, 0.0);
        assert!((yi.top_trace[0].step_total - (-16.0)).abs() < 1e-3);
    }

    #[test]
    fn m4_top_trace_aligns_on_raw_ascii_supplemental_winner_and_disable_flag() {
        // Supplemental exact word beyond `node_posting_limit = 2` boosted by 2-gram context.
        let zh = make_zh_dict(
            &[
                ("事实", "shi shi", -5.0),
                ("实施", "shi shi", -5.2),
                ("逝世", "shi shi", -6.5),
                ("伟", "wei", -6.0),
            ],
            FLAG_LM_CALIBRATED,
        );
        let lm = make_lm(
            &[
                ("<unk>", -14.4, 0.0),
                ("伟人", -6.0, -0.3),
                ("事实", -5.0, -0.3),
                ("实施", -5.2, -0.3),
                ("逝世", -6.5, -0.3),
            ],
            &[("伟人", "逝世", -1.5)],
        );
        let lex = Lexicon {
            sys_zh: &zh,
            ext_zhs: &[],
            en: None,
            lm: Some(&lm),
            symbols: None,
        };
        let mem = UserMemory::in_memory(MemoryConfig::default());
        let cfg = DecoderConfig {
            node_posting_limit: 2,
            include_trace: true,
            ..Default::default()
        };

        // Supplemental full-span word wins -> single-step `top_trace` aligns with `candidates[0]`.
        let supp = decode("shishi", Some(("伟人", Lang::Zh)), &lex, &mem, &cfg);
        assert_eq!(supp.candidates[0].text, "逝世");
        assert_eq!(supp.top_trace.len(), 1);
        assert_eq!(supp.top_trace[0].text, "逝世");
        assert!((supp.top_trace[0].step_total - supp.candidates[0].score).abs() < 1e-3);

        // `RawAscii` winning at rank 0 -> `top_trace` must be empty.
        let raw = decode("wei!", None, &lex, &mem, &cfg);
        assert_eq!(raw.candidates[0].kind, CandidateKind::RawAscii);
        assert!(raw.top_trace.is_empty());

        // `include_trace = false` -> zero trace generated while candidates stay identical.
        let mut no_trace_cfg = cfg.clone();
        no_trace_cfg.include_trace = false;
        let disabled = decode("shishi", Some(("伟人", Lang::Zh)), &lex, &mem, &no_trace_cfg);
        assert_eq!(disabled.candidates[0].text, "逝世");
        assert!(disabled.top_trace.is_empty());
    }

    #[test]
    fn uppercase_oov_does_not_swallow_following_pinyin_and_populates_segment_spans() {
        let zh = make_zh_dict(
            &[
                ("用", "yong", -6.0),
                ("写", "xie", -6.2),
                ("一个", "yi ge", -5.2),
                ("输入法", "shu ru fa", -6.5),
                ("学", "xue", -6.2),
                ("语言", "yu yan", -6.5),
                ("西", "xi", -6.0),
                ("安", "an", -6.0),
                ("西安", "xi an", -7.5),
                ("中国", "zhong guo", -5.0),
            ],
            FLAG_LM_CALIBRATED,
        );
        let en = make_en_dict(&[
            ("Rust", -7.5),
            ("Go", -8.0),
            ("API", -7.5),
            ("bug", -8.5),
            ("UTF-8", -8.0),
            ("OpenAI", -8.0),
            ("open", -7.5),
        ]);
        let lm = make_lm(
            &[
                ("<unk>", -14.4, 0.0),
                ("用", -6.0, -0.3),
                ("写", -6.2, -0.3),
                ("一个", -5.2, -0.3),
                ("输入法", -6.5, -0.3),
                ("学", -6.2, -0.3),
                ("语言", -6.5, -0.3),
                ("西", -6.0, -0.3),
                ("安", -6.0, -0.3),
                ("西安", -7.5, -0.3),
                ("中国", -5.0, -0.3),
            ],
            &[("写", "一个", -3.5), ("一个", "输入法", -5.0)],
        );
        let lex = Lexicon {
            sys_zh: &zh,
            ext_zhs: &[],
            en: Some(&en),
            lm: Some(&lm),
            symbols: None,
        };
        let mem = UserMemory::in_memory(MemoryConfig::default());
        let cfg = DecoderConfig::default();

        // Uppercase known English words (`Rust`, `Go`) must not swallow following lowercase pinyin.
        let r = decode("yongRustxieyigeshurufa", None, &lex, &mem, &cfg);
        assert_eq!(r.candidates[0].text, "用Rust写一个输入法");
        assert_eq!(
            r.candidates[0].segment_spans,
            vec![(0, 4), (4, 8), (8, 11), (11, 15), (15, 22)]
        );
        assert_eq!(r.candidates[0].segments.len(), r.candidates[0].segment_spans.len());

        let g = decode("xueGoyuyan", None, &lex, &mem, &cfg);
        assert_eq!(g.candidates[0].text, "学Go语言");
        assert_eq!(g.candidates[0].segment_spans, vec![(0, 3), (3, 5), (5, 10)]);

        // Tech tokens and acronyms remain intact.
        assert_eq!(decode("APIbug", None, &lex, &mem, &cfg).candidates[0].text, "APIbug");
        assert_eq!(decode("UTF-8", None, &lex, &mem, &cfg).candidates[0].text, "UTF-8");
        assert_eq!(decode("OpenAI", None, &lex, &mem, &cfg).candidates[0].text, "OpenAI");
        assert_eq!(decode("TSF", None, &lex, &mem, &cfg).candidates[0].text, "TSF");
        assert_eq!(decode("Go", None, &lex, &mem, &cfg).candidates[0].text, "Go");
        assert_eq!(decode("Rust", None, &lex, &mem, &cfg).candidates[0].text, "Rust");

        // `segment_spans` invariant across apostrophe separators, trailing apostrophe, and RawAscii.
        let xian = decode("xi'an", None, &lex, &mem, &cfg);
        for c in &xian.candidates {
            assert_eq!(c.segments.len(), c.segment_spans.len());
            for &(s, e) in &c.segment_spans {
                assert!(s < e && e <= c.consumed_bytes);
            }
        }
        let trailing = decode("zhongguo'", None, &lex, &mem, &cfg);
        assert_eq!(trailing.candidates[0].text, "中国");
        assert_eq!(trailing.candidates[0].consumed_bytes, 9);
        assert_eq!(trailing.candidates[0].segment_spans, vec![(0, 8)]);

        let only_apo = decode("'", None, &lex, &mem, &cfg);
        assert_eq!(only_apo.candidates[0].segment_spans, vec![(0, 1)]);
    }

    #[test]
    fn m5_backward_suffix_scores_english_tail_without_zh_to_en_penalty() {
        // Prefix `"用"` (`0..4`, score -6.0) + English suffix `"rust"` (`4..8`, score -7.0)
        // vs prefix `"涌入"` (`0..6`, score -7.5) + Chinese suffix `"斯"` (`6..8`, score -6.5).
        // Without a fake `-2.2` `Zh->En` switch penalty in `suffix_h`, `"用"` (-6.0 + -7.0 = -13.0)
        // beats `"涌入"` (-7.5 + -6.5 = -14.0); with the old `-2.2` bug, `"用"` scored -15.2 and lost!
        let zh = make_zh_dict(
            &[
                ("用", "yong", -6.0),
                ("涌入", "yong ru", -7.5),
                ("斯", "si", -6.5),
            ],
            FLAG_LM_CALIBRATED,
        );
        let en = make_en_dict(&[("rusi", -7.0)]);
        let lex = Lexicon {
            sys_zh: &zh,
            ext_zhs: &[],
            en: Some(&en),
            lm: None,
            symbols: None,
        };
        let mem = UserMemory::in_memory(MemoryConfig::default());
        let cfg = DecoderConfig::default();

        let res = decode("yongrusi", None, &lex, &mem, &cfg);
        let pos_yong = res.candidates.iter().position(|c| c.text == "用").unwrap();
        let pos_yongru = res.candidates.iter().position(|c| c.text == "涌入").unwrap();
        assert!(
            pos_yong < pos_yongru,
            "prefix followed by English suffix must not suffer fake Zh->En penalty in suffix_h: {:?}",
            res.candidates.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
        );
    }
}
