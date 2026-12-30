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
const PRIMARY_ZH_BEHIND_EN_GAP: f32 = 4.5;
/// Max character count for keeping a secondary multi-word sentence candidate.
const SECONDARY_SENTENCE_MAX_CHARS: usize = 3;
/// Max static-score gap behind the best static path for a secondary multi-word sentence.
const SECONDARY_SENTENCE_STATIC_GAP: f32 = 2.2;
/// Max total-score gap behind the best full-span Chinese match for surfacing an English
/// tail prefix completion in `top_full`.
const EN_PREFIX_ZH_GAP: f32 = 2.2;
/// Max base-score gap behind an exact English match for surfacing an English prefix completion.
const EN_PREFIX_EXACT_GAP: f32 = 1.3;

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
                    if base_static - p_static > PRIMARY_ZH_BEHIND_EN_GAP {
                        continue;
                    }
                    best_static_score = Some(p_static);
                } else {
                    let total_chars: usize = path
                        .edge_indices
                        .iter()
                        .map(|&i| edges[i].char_count as usize)
                        .sum();
                    if total_chars > SECONDARY_SENTENCE_MAX_CHARS {
                        continue;
                    }
                    let base_static =
                        *best_static_score.get_or_insert_with(|| path_static_score(&nbest[0]));
                    let p_static = path_static_score(path);
                    if base_static - p_static > SECONDARY_SENTENCE_STATIC_GAP {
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
            if best_zh_full_score - score <= EN_PREFIX_ZH_GAP
                && best_en_exact_score - en_base_score <= EN_PREFIX_EXACT_GAP
            {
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

