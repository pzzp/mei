//! Candidate mixing, full-span/prefix ranking, symbol attachment, and raw fallback.

use super::lattice::collect_exact_zh_edges;
use super::search::{
    build_path_trace, eval_step_scores, make_trace_step, DecodedPath, PrevContext, StepScores,
};
use super::{
    Candidate, CandidateKind, DecoderConfig, DedupMap, Lexicon, TraceStep, WordEdge,
    RAW_ASCII_FALLBACK_SCORE,
};
use crate::dag::{EdgeKind, SyllableDag};
use crate::format::FastHashSet;
use crate::memory::{Lang, LearnedSegment, MemoryEvalCache, UserMemory};
use crate::syllable::SyllableId;

/// Max static-score gap behind a Rank-1 single English word for keeping the primary
/// all-Chinese multi-word sentence (filters typo garbage on pure English words).
pub(super) const PRIMARY_ZH_BEHIND_EN_GAP: f32 = 4.5;
/// Max character count for keeping a secondary multi-word sentence candidate.
pub(super) const SECONDARY_SENTENCE_MAX_CHARS: usize = 3;
/// Max static-score gap behind the best static path for a secondary multi-word sentence.
pub(super) const SECONDARY_SENTENCE_STATIC_GAP: f32 = 2.2;
/// Max total-score gap behind the best full-span Chinese match for surfacing an English
/// tail prefix completion in `top_full`.
pub(super) const EN_PREFIX_ZH_GAP: f32 = 2.2;
/// Max base-score gap behind an exact English match for surfacing an English prefix completion.
pub(super) const EN_PREFIX_EXACT_GAP: f32 = 1.3;

#[inline]
pub(super) fn is_en_prefix_completion_viable(
    step_total: f32,
    pinyin_penalty: f32,
    best_zh_full_score: f32,
    best_en_exact_score: f32,
) -> bool {
    let en_base_score = step_total - pinyin_penalty;
    best_zh_full_score - step_total <= EN_PREFIX_ZH_GAP
        && best_en_exact_score - en_base_score <= EN_PREFIX_EXACT_GAP
}

pub(super) fn for_each_surviving_nbest_path(
    nbest: &[RankedPath],
    edges: &[WordEdge<'_>],
    cfg: &DecoderConfig,
    mut on_keep: impl FnMut(usize, &RankedPath, bool),
) {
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
                let base_static = *best_static_score.get_or_insert(nbest[0].static_score);
                if base_static - path.static_score > PRIMARY_ZH_BEHIND_EN_GAP {
                    continue;
                }
                best_static_score = Some(path.static_score);
            } else {
                let total_chars: usize = path
                    .edge_indices
                    .iter()
                    .map(|&i| edges[i].char_count as usize)
                    .sum();
                if total_chars > SECONDARY_SENTENCE_MAX_CHARS {
                    continue;
                }
                let base_static = *best_static_score.get_or_insert(nbest[0].static_score);
                if base_static - path.static_score > SECONDARY_SENTENCE_STATIC_GAP {
                    continue;
                }
                if path.static_score > base_static {
                    best_static_score = Some(path.static_score);
                }
            }
        }
        if is_multi {
            kept_multi_word += 1;
        }
        on_keep(rank, path, is_all_zh);
    }
}

#[inline]
pub(super) fn single_edge_kind(e: &WordEdge<'_>, full_span: bool) -> CandidateKind {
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
pub(super) fn candidate_from_edge(e: &WordEdge<'_>, full_span: bool, score: f32) -> Candidate {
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
pub(super) fn collect_exact_full_segmentations(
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
        while step_pos < dag.len && bytes[step_pos] == b'\'' {
            step_pos += 1;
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

pub(super) struct RankedPath {
    pub(super) edge_indices: Vec<usize>,
    pub(super) score: f32,
    pub(super) static_score: f32,
    pub(super) steps: Option<Vec<StepScores>>,
}

enum TopOrigin {
    Path(usize),
    SingleEdge(TraceStep),
}

/// Mixes N-Best sentences, full-span exact words (with full pagination beyond
/// `node_posting_limit`), start-anchored prefix words, full-pagination single
/// characters, and raw ASCII using the same unified scoring model, and aligns
/// `top_trace` to the final `candidates[0]` when `cfg.include_trace` is enabled.
#[allow(clippy::too_many_arguments)]
pub(super) fn mix_candidates<'a>(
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
    let ranked: Vec<RankedPath> = nbest
        .iter()
        .map(|p| {
            let mut ctx = init_ctx;
            let mut static_total = 0.0f32;
            for &ei in &p.edge_indices {
                let e = &edges[ei];
                let (step, next_bg_id) =
                    eval_step_scores(&ctx, e, lex.lm, memory, mem_cache, cfg);
                static_total += step.total - step.user_unigram - step.user_bigram;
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
            RankedPath {
                edge_indices: p.edge_indices.clone(),
                score: p.score,
                static_score: static_total,
                steps: None,
            }
        })
        .collect();

    let supp_edges = collect_full_span_supp_edges(eff_input, dag, lex, memory, mem_cache, dedup, cfg);
    let prefix_supp_edges =
        collect_first_syllable_supp_edges(eff_input, dag, suffix_h, lex, memory, mem_cache, dedup, cfg);

    mix_ranked_candidates(
        raw_input,
        eff_input,
        edges,
        &supp_edges,
        &prefix_supp_edges,
        &ranked,
        suffix_h,
        lex,
        cfg,
        |e| eval_step_scores(&init_ctx, e, lex.lm, memory, mem_cache, cfg).0,
        |rank| {
            let dp = DecodedPath {
                edge_indices: ranked[rank].edge_indices.clone(),
                score: ranked[rank].score,
            };
            build_path_trace(init_ctx, &dp, edges, lex, memory, mem_cache, cfg)
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_full_span_supp_edges<'a>(
    eff_input: &str,
    dag: &SyllableDag,
    lex: &Lexicon<'a>,
    memory: &'a UserMemory,
    mem_cache: &MemoryEvalCache,
    dedup: &mut DedupMap,
    cfg: &DecoderConfig,
) -> Vec<WordEdge<'a>> {
    let eff_len = eff_input.len();
    let edge_start0 = eff_input.bytes().take_while(|&b| b == b'\'').count();
    let mut out = Vec::new();
    for syls in collect_exact_full_segmentations(eff_input.as_bytes(), dag, 4) {
        out.extend(collect_exact_zh_edges(
            edge_start0,
            eff_len,
            &syls,
            lex,
            memory,
            mem_cache,
            dedup,
            cfg,
        ));
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_first_syllable_supp_edges<'a>(
    eff_input: &str,
    dag: &SyllableDag,
    suffix_h: &[f32],
    lex: &Lexicon<'a>,
    memory: &'a UserMemory,
    mem_cache: &MemoryEvalCache,
    dedup: &mut DedupMap,
    cfg: &DecoderConfig,
) -> Vec<WordEdge<'a>> {
    let eff_len = eff_input.len();
    let target_pos = suffix_h.len().saturating_sub(1);
    let edge_start0 = eff_input.bytes().take_while(|&b| b == b'\'').count();
    if target_pos == 0 || edge_start0 >= eff_len {
        return Vec::new();
    }
    if let Some(first_edge) = dag.edges_from[edge_start0]
        .iter()
        .filter(|e| e.kind == EdgeKind::Exact)
        .max_by_key(|e| e.end)
    {
        let span = first_edge.end as usize;
        if span < eff_len && span <= target_pos && suffix_h[span].is_finite() {
            let syls = [first_edge.range.lo];
            return collect_exact_zh_edges(
                edge_start0,
                span,
                &syls,
                lex,
                memory,
                mem_cache,
                dedup,
                cfg,
            );
        }
    }
    Vec::new()
}

/// Shared candidate ranker & mixer across both n-gram and neural backends (single source of truth
/// for N-best sentence filtering, English prefix guards, partial-prefix ordering, symbols, and trace).
#[allow(clippy::too_many_arguments)]
pub(super) fn mix_ranked_candidates<'a, F, T>(
    raw_input: &str,
    eff_input: &str,
    edges: &[WordEdge<'a>],
    supp_full_edges: &[WordEdge<'a>],
    supp_prefix_edges: &[WordEdge<'a>],
    nbest: &[RankedPath],
    suffix_h: &[f32],
    lex: &Lexicon<'a>,
    cfg: &DecoderConfig,
    mut eval_single_edge: F,
    mut build_winner_path_trace: T,
) -> (Vec<Candidate>, Vec<TraceStep>)
where
    F: FnMut(&WordEdge<'a>) -> StepScores,
    T: FnMut(usize) -> Vec<TraceStep>,
{
    let eff_len = eff_input.len();
    let mut out: Vec<Candidate> = Vec::with_capacity(48);
    let mut seen: FastHashSet<String> = FastHashSet::default();

    let build_path_candidate = |path: &RankedPath| -> Candidate {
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

    let mut top_winner_origin: Option<TopOrigin> = None;

    {
        let mut push_cand = |c: Candidate| -> bool {
            if seen.insert(c.text.clone()) {
                out.push(c);
                true
            } else {
                false
            }
        };

        let target_pos = suffix_h.len().saturating_sub(1);
        let edge_start0 = eff_input.bytes().take_while(|&b| b == b'\'').count();
        let mut top_full: Vec<(Candidate, TopOrigin)> = Vec::with_capacity(32);
        let mut best_zh_full_score = f32::NEG_INFINITY;
        let mut best_en_exact_score = f32::NEG_INFINITY;

        for_each_surviving_nbest_path(nbest, edges, cfg, |rank, path, is_all_zh| {
            if target_pos == eff_len && is_all_zh {
                best_zh_full_score = best_zh_full_score.max(path.score);
            }
            top_full.push((build_path_candidate(path), TopOrigin::Path(rank)));
        });

        let mut prefix_completions: Vec<(&WordEdge<'a>, StepScores)> = Vec::new();
        for e in edges
            .iter()
            .filter(|e| (e.start == 0 || e.start == edge_start0) && e.end == eff_len)
            .chain(supp_full_edges.iter())
        {
            let step = eval_single_edge(e);
            if e.is_prefix_completion {
                prefix_completions.push((e, step));
            } else {
                if e.lang == Lang::Zh {
                    best_zh_full_score = best_zh_full_score.max(step.total);
                } else {
                    best_en_exact_score = best_en_exact_score.max(step.total);
                }
                let trace_step = make_trace_step(e, step);
                top_full.push((
                    candidate_from_edge(e, true, step.total),
                    TopOrigin::SingleEdge(trace_step),
                ));
            }
        }

        for (e, step) in prefix_completions {
            if is_en_prefix_completion_viable(
                step.total,
                e.pinyin_penalty,
                best_zh_full_score,
                best_en_exact_score,
            ) {
                let trace_step = make_trace_step(e, step);
                top_full.push((
                    candidate_from_edge(e, true, step.total),
                    TopOrigin::SingleEdge(trace_step),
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

        if target_pos > 0 {
            let mut prefixes: Vec<(f32, Candidate)> = Vec::with_capacity(96);
            for e in edges
                .iter()
                .filter(|e| {
                    (e.start == 0 || e.start == edge_start0)
                        && e.end < eff_len
                        && e.end <= target_pos
                })
                .chain(supp_prefix_edges.iter())
            {
                let tail = suffix_h[e.end];
                if tail.is_finite() {
                    let score = eval_single_edge(e).total;
                    prefixes.push((score + tail, candidate_from_edge(e, false, score)));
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

    attach_symbols_and_raw_fallback(raw_input, eff_input, lex.symbols, &mut out, &mut seen);

    let top_trace = if !cfg.include_trace
        || out.first().is_none_or(|c| c.kind == CandidateKind::RawAscii)
    {
        Vec::new()
    } else {
        match top_winner_origin {
            Some(TopOrigin::Path(idx)) => match &nbest[idx].steps {
                Some(steps) => nbest[idx]
                    .edge_indices
                    .iter()
                    .zip(steps)
                    .map(|(&ei, &s)| make_trace_step(&edges[ei], s))
                    .collect(),
                None => build_winner_path_trace(idx),
            },
            Some(TopOrigin::SingleEdge(step)) => vec![step],
            None => Vec::new(),
        }
    };

    (out, top_trace)
}

/// Attaches non-lattice symbols/emojis and the trailing/fallback verbatim `RawAscii` candidate.
/// Shared by both n-gram and neural decoders so candidate post-processing never diverges.
pub(super) fn attach_symbols_and_raw_fallback(
    raw_input: &str,
    eff_input: &str,
    symbols: Option<&crate::symbols::SymbolTable>,
    out: &mut Vec<Candidate>,
    seen: &mut FastHashSet<String>,
) {
    let eff_len = eff_input.len();
    if let Some(sym_table) = symbols {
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
        score: RAW_ASCII_FALLBACK_SCORE,
        kind: CandidateKind::RawAscii,
    };
    if seen.insert(raw_cand.text.clone()) {
        if !out.iter().any(|c| c.consumed_bytes == eff_len) {
            out.insert(0, raw_cand);
        } else {
            out.push(raw_cand);
        }
    }
}

