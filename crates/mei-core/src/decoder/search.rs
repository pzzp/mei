//! Forward beam Viterbi, Backward A* N-best extraction, step scoring, and causal trace.

use super::{DecodeWorkspace, DecoderConfig, Lexicon, TraceStep, WordEdge};
use crate::format::{hash_word, log_add_exp, FastHashSet, LmBigram};
use crate::lm::StaticLm;
use crate::memory::{Lang, MemoryEvalCache, UserMemory};
use std::cmp::Ordering;

#[derive(Clone, Copy)]
pub(super) struct IncomingArc {
    prev_pos: u16,
    prev_state: u16,
    edge_idx: u32,
    step_score: f32,
}

#[derive(Clone, Copy)]
pub(super) struct LayerStateSnap {
    word_hash: u64,
    lm_id: Option<u32>,
    bg_id: Option<u32>,
    lang: Option<Lang>,
    explicit_en: bool,
    best_g: f32,
}

const ARC_NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub(super) struct DpState {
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
pub(super) struct DecodedPath {
    pub(super) edge_indices: Vec<usize>,
    pub(super) score: f32,
}

const ASTAR_ROOT: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub(super) struct AStarNode {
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
pub(super) struct StepScores {
    pub(super) lm_score: f32,
    pub(super) reading_adj: f32,
    pub(super) pinyin_penalty: f32,
    pub(super) switch_penalty: f32,
    pub(super) word_penalty: f32,
    pub(super) user_unigram: f32,
    pub(super) user_bigram: f32,
    pub(super) total: f32,
}

#[derive(Clone, Copy)]
pub(super) struct PrevContext<'a> {
    pub(super) word_hash: u64,
    lm_id: Option<u32>,
    bg_id: Option<u32>,
    backoff: f32,
    bg_backoff: f32,
    bg_base: u32,
    bg_keys: &'a [u64],
    bg_entries: &'a [LmBigram],
    tri_keys: &'a [u64],
    tri_probs: &'a [i16],
    pub(super) lang: Option<Lang>,
    pub(super) explicit_en: bool,
    /// Decayed user-bigram outgoing mass of this word (`UserMemory::bigram_out_mass`),
    /// computed once per state instead of once per transition.
    pub(super) user_c_out: f32,
}

impl<'a> PrevContext<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_word(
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

    pub(super) fn from_history(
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
pub(super) fn eval_unigram_components(
    e: &WordEdge<'_>,
    lm: Option<&StaticLm>,
    sys_zh: &crate::dict::ZhDict,
) -> (f32, f32, f32) {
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
        (Lang::Zh, None) if e.lm_calibrated => {
            if let Some(marginal_ln) = sys_zh.polyphone_marginal_ln(e.text_hash) {
                let down_diff = (e.static_unigram_ln - marginal_ln).min(0.0);
                (marginal_ln, marginal_ln, down_diff)
            } else {
                (e.static_unigram_ln, e.static_unigram_ln, 0.0)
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
pub(super) fn eval_step_scores(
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
        (Lang::Zh, None) => (e.uni_lm_score, e.uni_static_ln, e.uni_reading_adj),
        (Lang::En, None) => (e.static_unigram_ln, e.static_unigram_ln, 0.0),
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
pub(super) fn solve_nbest(
    input: &str,
    init_ctx: PrevContext<'_>,
    edges: &[WordEdge<'_>],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
    ws: &mut DecodeWorkspace,
) -> Vec<DecodedPath> {
    solve_nbest_pool(
        input,
        init_ctx,
        edges,
        lex,
        memory,
        mem_cache,
        cfg,
        ws,
        cfg.beam_width,
        6,
        cfg.nbest_sentences.saturating_add(4),
        256,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_nbest_pool(
    input: &str,
    init_ctx: PrevContext<'_>,
    edges: &[WordEdge<'_>],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
    ws: &mut DecodeWorkspace,
    beam_width: usize,
    arc_keep: usize,
    extract_limit: usize,
    max_expansions: usize,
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
        if layers[pos].len() > beam_width {
            layers[pos].sort_unstable_by(|a, b| b.best_g.total_cmp(&a.best_g));
            layers[pos].truncate(beam_width);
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
    if layers[target_pos].len() > beam_width {
        layers[target_pos].sort_unstable_by(|a, b| b.best_g.total_cmp(&a.best_g));
        layers[target_pos].truncate(beam_width);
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

    while let Some(node) = heap.pop() {
        if paths.len() >= extract_limit || expansions >= max_expansions {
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
            let keep = (sorted_arcs.len() - start).min(arc_keep);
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
pub(super) fn make_trace_step(e: &WordEdge<'_>, s: StepScores) -> TraceStep {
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

pub(super) fn build_path_trace(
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

