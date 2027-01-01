//! Unified Word-Lattice A* Proposal + Deterministic Single-Pass Prefix-Trie `Mei-15M` Rescorer.
//!
//! Combines the word-segmentation, casing, and phonetic-channel invariants of `WordLattice`
//! (`lattice.rs` + `search.rs`) with 256-character causal character semantics from `Mei-15M`
//! (`NeuralLm` + `NeuralKvCache`), delegating final candidate mixing to `mix::mix_ranked_candidates`
//! so both backends share one single candidate-assembly pipeline with zero logic drift.
//!
//! Cache-transparency invariant: the exact set of multi-character sequences evaluated through
//! `NeuralLm` is selected strictly by deterministic static lattice scores prior to touching
//! `NeuralKvCache`, so `NEURAL_KV_WS` cache state never alters any candidate score or rank.

use super::mix::{
    collect_first_syllable_supp_edges, collect_full_span_supp_edges,
    for_each_surviving_nbest_path, is_en_prefix_completion_viable, mix_ranked_candidates,
    RankedPath,
};
use super::search::{eval_step_scores, solve_nbest_pool, PrevContext, StepScores};
use super::{Candidate, DecodeWorkspace, DecoderConfig, Lexicon, TraceStep, WordEdge};
use crate::format::{FastHashMap, FastHashSet};
use crate::memory::{Lang, MemoryEvalCache, UserMemory};
use crate::neural::{NeuralKvCache, NeuralLm};

/// Symmetric Product-of-Experts weight $\lambda = 0.50$ ($\sqrt{P_{\text{word}} \cdot P_{\text{Mei-15M}}}$):
/// balances `Mei-15M` 256-char causal context with `StaticLm` word-segmentation priors so
/// 2-char single-character polyphone concatenations (e.g. `"银" + "行[xing]"`) cannot impersonate
/// wrong-reading compounds (`"银行[yin hang]"`) even when $P_{\text{char}}(\text{"行"} \mid \text{"银"}) \to 1$.
const NEURAL_LM_WEIGHT: f32 = 0.50;

/// Forward Viterbi beam width and Backward A* candidate pool size for neural rescoring.
const NEURAL_PROPOSAL_BEAM: usize = 16;
const NEURAL_PROPOSAL_ARC_KEEP: usize = 10;
const NEURAL_PROPOSAL_PATHS: usize = 6;
const NEURAL_PROPOSAL_EXPANSIONS: usize = 256;
/// Base static-lattice log-prob gap (extended affinely by `0.20 * eff_len` for multi-word sentences).
const NEURAL_PROPOSAL_BASE_GAP: f32 = 6.5;
const NEURAL_PROPOSAL_GAP_PER_BYTE: f32 = 0.20;

/// Deterministic top-K budgets for multi-token single-word Prefix-Trie evaluation:
/// exact (`!is_prefix_completion`) words get a dedicated 15-word pool so English prefix
/// completions never steal exact homophone slots.
const MAX_EXACT_FULL_MULTI_WORDS: usize = 15;
const MAX_COMPLETION_FULL_MULTI_WORDS: usize = 2;
const MAX_EXACT_PREFIX_MULTI_WORDS: usize = 4;

#[inline]
fn build_step_with_lm(
    word_step: StepScores,
    lm_score: f32,
    switch_penalty: f32,
    prev_ctx: &PrevContext<'_>,
    e: &WordEdge<'_>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
) -> StepScores {
    let (user_unigram, user_bigram) = memory.adapt_transition_ln_cached(
        mem_cache,
        lm_score,
        e.uni_static_ln,
        e.user_unigram_count,
        prev_ctx.word_hash,
        prev_ctx.user_c_out,
        e.text_hash,
    );

    let total = lm_score
        + word_step.reading_adj
        + word_step.pinyin_penalty
        + e.tomb_penalty
        + switch_penalty
        + word_step.word_penalty
        + user_unigram
        + user_bigram;

    StepScores {
        lm_score,
        reading_adj: word_step.reading_adj,
        pinyin_penalty: word_step.pinyin_penalty,
        switch_penalty,
        word_penalty: word_step.word_penalty,
        user_unigram,
        user_bigram,
        total,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn combine_word_and_neural_step(
    word_step: StepScores,
    neural_lm_ln: f32,
    neural_weight: f32,
    prev_ctx: &PrevContext<'_>,
    e: &WordEdge<'_>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
) -> StepScores {
    if neural_weight <= 0.0 {
        return word_step;
    }
    let w = neural_weight;
    let lm_score = (1.0 - w) * word_step.lm_score + w * neural_lm_ln;
    // `Mei-15M`'s unified 10,240-token softmax already prices `Zh <-> ASCII` transitions inside
    // `neural_lm_ln`, so `word_step.switch_penalty` scales by `(1 - w)` with no second rule set.
    let switch_penalty = (1.0 - w) * word_step.switch_penalty;
    build_step_with_lm(
        word_step,
        lm_score,
        switch_penalty,
        prev_ctx,
        e,
        memory,
        mem_cache,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_neural_with_workspace<'a>(
    raw_input: &str,
    eff_input: &str,
    prev_history: &[(&str, Lang)],
    context_text: &str,
    neural_lm: &NeuralLm,
    edges: &[WordEdge<'a>],
    lex: &Lexicon<'a>,
    memory: &'a UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
    ws: &mut DecodeWorkspace,
    kv_cache: &mut NeuralKvCache,
) -> (Vec<Candidate>, Vec<TraceStep>) {
    let eff_len = eff_input.len();

    // 1. Extract top-K full-span lattice proposals + exact `suffix_h` (< 80 µs).
    let mut init_ctx = PrevContext::from_history(prev_history, lex.lm, memory);
    if init_ctx.lang.is_none()
        && let Some(last_ch) = context_text.chars().next_back()
    {
        if last_ch.is_ascii_alphabetic() {
            let tail_tok = context_text
                .rsplit(|c: char| !c.is_ascii_graphic())
                .next()
                .unwrap_or("");
            init_ctx.lang = Some(Lang::En);
            init_ctx.explicit_en = tail_tok.bytes().any(|b| !b.is_ascii_lowercase());
        } else if !last_ch.is_ascii() && last_ch.is_alphabetic() {
            init_ctx.lang = Some(Lang::Zh);
        }
    }

    let mut proposals = solve_nbest_pool(
        eff_input,
        init_ctx,
        edges,
        lex,
        memory,
        mem_cache,
        cfg,
        ws,
        cfg.beam_width.max(NEURAL_PROPOSAL_BEAM),
        NEURAL_PROPOSAL_ARC_KEEP,
        NEURAL_PROPOSAL_PATHS,
        NEURAL_PROPOSAL_EXPANSIONS,
    );
    let max_gap = NEURAL_PROPOSAL_BASE_GAP + NEURAL_PROPOSAL_GAP_PER_BYTE * (eff_len as f32);
    if let Some(best_prop) = proposals.first().map(|p| p.score) {
        proposals.retain(|p| best_prop - p.score <= max_gap);
    }
    let target_pos = ws.suffix_h.len().saturating_sub(1);

    let supp_full_edges = collect_full_span_supp_edges(
        eff_input,
        &ws.dag,
        lex,
        memory,
        mem_cache,
        &mut ws.dedup,
        cfg,
    );
    let supp_prefix_edges = collect_first_syllable_supp_edges(
        eff_input,
        &ws.dag,
        &ws.suffix_h,
        lex,
        memory,
        mem_cache,
        &mut ws.dedup,
        cfg,
    );

    // 2. Encode rolling context tokens.
    let mut ctx_toks: Vec<u16> = Vec::with_capacity(context_text.len() + 16);
    if !context_text.is_empty() {
        neural_lm.encode_into(context_text, &mut ctx_toks);
    } else {
        for &(w, _) in prev_history {
            neural_lm.encode_into(w, &mut ctx_toks);
        }
    }

    // 3. Identify explicit-uppercase orthographic projections of uncased lowercase English lemmas
    //    on the same `[start, end)` span (e.g. `Hello`/`HELLO` -> `hello`, `RUST` -> `rust`),
    //    excluding intrinsically cased brand lemmas (`GitHub`, `iPhone`, `VSCode`) and OOV spans.
    let mut uncased_lemma_of_edge: Vec<Option<&'a str>> = vec![None; edges.len()];
    let mut uncased_lemma_by_start0_text: FastHashMap<&'a str, &'a str> = FastHashMap::default();
    for (ei, e) in edges.iter().enumerate() {
        if e.lang == Lang::En
            && !e.is_prefix_completion
            && e.explicit_en_case
            && e.text == &eff_input[e.start..e.end]
            && e.text.bytes().any(|b| b.is_ascii_uppercase())
            && let Some(e_low) = edges.iter().find(|cand| {
                cand.start == e.start
                    && cand.end == e.end
                    && cand.lang == Lang::En
                    && !cand.is_prefix_completion
                    && !cand.text.bytes().any(|b| b.is_ascii_uppercase())
                    && cand.text.eq_ignore_ascii_case(e.text)
            })
        {
            uncased_lemma_of_edge[ei] = Some(e_low.text);
            if e.start == 0 {
                uncased_lemma_by_start0_text.insert(e.text, e_low.text);
            }
        }
    }

    // Deterministically choose the exact multi-token sequences to evaluate through `Mei-15M`
    // (sorted strictly by unified `base.total` + lexicographic tie-break, zero cache dependence).
    let mut path_edge_of_tok: Vec<Vec<usize>> = Vec::with_capacity(proposals.len());
    let mut path_full_toks: Vec<Vec<u16>> = Vec::with_capacity(proposals.len());
    let mut path_step_neural_ln: Vec<Vec<f32>> = Vec::with_capacity(proposals.len());
    // Coherent canonical-lemma trajectories `(proposal_idx, tok_to_step, flat_toks)`
    // for proposals containing explicit-uppercase projections of uncased English lemmas.
    let mut alt_lemma_paths: Vec<(usize, Vec<usize>, Vec<u16>)> = Vec::new();
    let mut alt_step_neural_ln: Vec<Vec<f32>> = Vec::new();
    for (pi, prop) in proposals.iter().enumerate() {
        let mut flat = Vec::with_capacity(prop.edge_indices.len() * 2);
        let mut tok_to_step = Vec::with_capacity(prop.edge_indices.len() * 2);
        let mut has_uncased_proj = false;
        for (si, &ei) in prop.edge_indices.iter().enumerate() {
            if uncased_lemma_of_edge[ei].is_some() {
                has_uncased_proj = true;
            }
            neural_lm.encode_into(edges[ei].text, &mut flat);
            tok_to_step.resize(flat.len(), si);
        }
        path_edge_of_tok.push(tok_to_step);
        path_full_toks.push(flat);
        path_step_neural_ln.push(vec![0.0f32; prop.edge_indices.len()]);

        if has_uncased_proj {
            let mut alt_flat = Vec::with_capacity(prop.edge_indices.len() * 2);
            let mut alt_tok_to_step = Vec::with_capacity(prop.edge_indices.len() * 2);
            for (si, &ei) in prop.edge_indices.iter().enumerate() {
                let surf = uncased_lemma_of_edge[ei].unwrap_or(edges[ei].text);
                neural_lm.encode_into(surf, &mut alt_flat);
                alt_tok_to_step.resize(alt_flat.len(), si);
            }
            alt_lemma_paths.push((pi, alt_tok_to_step, alt_flat));
            alt_step_neural_ln.push(vec![0.0f32; prop.edge_indices.len()]);
        }
    }

    let eval_static_base =
        |e: &WordEdge<'a>| -> StepScores { eval_step_scores(&init_ctx, e, lex.lm, memory, mem_cache, cfg).0 };

    let mut exact_full_raw: Vec<(f32, &'a str)> = Vec::new();
    let mut comp_full_raw: Vec<(f32, &'a str)> = Vec::new();
    for e in edges
        .iter()
        .filter(|e| e.start == 0 && e.end == eff_len)
        .chain(supp_full_edges.iter())
    {
        if !e.text.is_empty() && neural_lm.encode_single_token(e.text).is_none() {
            let base = eval_static_base(e);
            if e.is_prefix_completion {
                comp_full_raw.push((base.total, e.text));
            } else {
                exact_full_raw.push((base.total, e.text));
            }
        }
    }
    exact_full_raw.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    comp_full_raw.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));

    let mut seen_full_words: FastHashSet<&'a str> = FastHashSet::default();
    let mut full_multi_pool: Vec<&'a str> =
        Vec::with_capacity(MAX_EXACT_FULL_MULTI_WORDS + MAX_COMPLETION_FULL_MULTI_WORDS);
    for (_, text) in exact_full_raw {
        if seen_full_words.insert(text) {
            full_multi_pool.push(text);
            if full_multi_pool.len() >= MAX_EXACT_FULL_MULTI_WORDS {
                break;
            }
        }
    }
    let mut comp_added = 0usize;
    for (_, text) in comp_full_raw {
        if seen_full_words.insert(text) {
            full_multi_pool.push(text);
            comp_added += 1;
            if comp_added >= MAX_COMPLETION_FULL_MULTI_WORDS {
                break;
            }
        }
    }

    let mut prefix_multi_pool: Vec<&'a str> = Vec::new();
    if target_pos > 0 {
        let mut pref_raw_candidates: Vec<(f32, &'a str)> = Vec::new();
        for e in edges
            .iter()
            .filter(|e| e.start == 0 && e.end < eff_len && e.end <= target_pos)
            .chain(supp_prefix_edges.iter())
        {
            let tail = ws.suffix_h[e.end];
            if tail.is_finite()
                && !e.text.is_empty()
                && neural_lm.encode_single_token(e.text).is_none()
            {
                let base = eval_static_base(e);
                pref_raw_candidates.push((base.total + tail, e.text));
            }
        }
        pref_raw_candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let mut seen_pref_words: FastHashSet<&'a str> = FastHashSet::default();
        for (_, text) in pref_raw_candidates {
            if seen_pref_words.insert(text) {
                prefix_multi_pool.push(text);
                if prefix_multi_pool.len() >= MAX_EXACT_PREFIX_MULTI_WORDS {
                    break;
                }
            }
        }
    }

    let mut queued_words: FastHashSet<&'a str> = FastHashSet::default();
    let mut word_queries: Vec<(&'a str, Vec<u16>)> =
        Vec::with_capacity(full_multi_pool.len() + prefix_multi_pool.len() + 4);
    for &text in full_multi_pool.iter().chain(prefix_multi_pool.iter()) {
        if queued_words.insert(text) {
            let toks = neural_lm.encode(text);
            if toks.len() >= 2 {
                word_queries.push((text, toks));
            }
        }
        if let Some(&w_low) = uncased_lemma_by_start0_text.get(text)
            && queued_words.insert(w_low)
        {
            let toks = neural_lm.encode(w_low);
            if toks.len() >= 2 {
                word_queries.push((w_low, toks));
            }
        }
    }

    // 4. Score all proposal paths (accumulating exact per-edge log-probs), canonical-lemma
    //    alternate paths, and standalone words through `NeuralKvCache::score_sequences_with_context`.
    let n_paths = path_full_toks.len();
    let n_alts = alt_lemma_paths.len();
    let mut tree_seqs: Vec<&[u16]> = Vec::with_capacity(n_paths + n_alts + word_queries.len());
    for flat in &path_full_toks {
        tree_seqs.push(flat.as_slice());
    }
    for (_, _, alt_flat) in &alt_lemma_paths {
        tree_seqs.push(alt_flat.as_slice());
    }
    for (_, toks) in &word_queries {
        tree_seqs.push(toks.as_slice());
    }
    let mut word_scores = vec![0.0f32; word_queries.len()];

    let root_node =
        kv_cache.score_sequences_with_context(neural_lm, &ctx_toks, &tree_seqs, |seq_i, pos, lp| {
            if seq_i < n_paths {
                let step_i = path_edge_of_tok[seq_i][pos];
                path_step_neural_ln[seq_i][step_i] += lp;
            } else if seq_i < n_paths + n_alts {
                let alt_i = seq_i - n_paths;
                let step_i = alt_lemma_paths[alt_i].1[pos];
                alt_step_neural_ln[alt_i][step_i] += lp;
            } else {
                word_scores[seq_i - n_paths - n_alts] += lp;
            }
        });
    for ((pi, _, _), alt_steps) in alt_lemma_paths.into_iter().zip(alt_step_neural_ln) {
        let raw_sum: f32 = path_step_neural_ln[pi].iter().sum();
        let alt_sum: f32 = alt_steps.iter().sum();
        if alt_sum > raw_sum {
            path_step_neural_ln[pi] = alt_steps;
        }
    }
    let root_lp: Vec<f32> = kv_cache.ensure_log_probs(neural_lm, root_node).to_vec();

    let mut raw_word_neural_ln: FastHashMap<&'a str, f32> = FastHashMap::default();
    for ((text, _), sc) in word_queries.into_iter().zip(word_scores) {
        raw_word_neural_ln.insert(text, sc);
    }
    let lookup_exact_neural_ln = |text: &'a str| -> Option<f32> {
        let raw = *raw_word_neural_ln.get(text)?;
        if let Some(&w_low) = uncased_lemma_by_start0_text.get(text)
            && let Some(&low_ln) = raw_word_neural_ln.get(w_low)
        {
            Some(raw.max(low_ln))
        } else {
            Some(raw)
        }
    };

    // 5. Rescore every proposal path step-by-step with exact additive trace invariants.
    let mut ranked_paths: Vec<RankedPath> = Vec::with_capacity(proposals.len());
    for (pi, prop) in proposals.iter().enumerate() {
        let mut ctx = init_ctx;
        let mut total_score = 0.0f32;
        let mut static_score = 0.0f32;
        let mut steps = Vec::with_capacity(prop.edge_indices.len());

        for (&ei, &neural_ln) in prop.edge_indices.iter().zip(&path_step_neural_ln[pi]) {
            let e = &edges[ei];
            let (word_step, next_bg_id) =
                eval_step_scores(&ctx, e, lex.lm, memory, mem_cache, cfg);

            let step = combine_word_and_neural_step(
                word_step,
                neural_ln,
                NEURAL_LM_WEIGHT,
                &ctx,
                e,
                memory,
                mem_cache,
            );
            total_score += step.total;
            static_score += step.total - step.user_unigram - step.user_bigram;
            steps.push(step);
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

        ranked_paths.push(RankedPath {
            edge_indices: prop.edge_indices.clone(),
            score: total_score,
            static_score,
            steps: Some(steps),
        });
    }
    ranked_paths.sort_by(|a, b| b.score.total_cmp(&a.score));

    // 6. Compute exact global monotone tail shifts (`max_truncated < min_evaluated`) over ALL
    //    surviving evaluated candidates (covering both multi-token pool hits and 1-token `root_lp`
    //    hits while excluding `is_prefix_completion` edges eliminated by `mix.rs`'s prefix guard).
    let eval_neural_edge = |e: &WordEdge<'a>, word_step: StepScores| -> Option<StepScores> {
        if let Some(n_ln) = lookup_exact_neural_ln(e.text) {
            return Some(combine_word_and_neural_step(
                word_step,
                n_ln,
                NEURAL_LM_WEIGHT,
                &init_ctx,
                e,
                memory,
                mem_cache,
            ));
        }
        let tok0 = neural_lm.encode_single_token(e.text)?;
        let mut n_ln = root_lp[usize::from(tok0)];
        if let Some(&w_low) = uncased_lemma_by_start0_text.get(e.text)
            && let Some(low_tok) = neural_lm.encode_single_token(w_low)
        {
            n_ln = n_ln.max(root_lp[usize::from(low_tok)]);
        }
        Some(combine_word_and_neural_step(
            word_step,
            n_ln,
            NEURAL_LM_WEIGHT,
            &init_ctx,
            e,
            memory,
            mem_cache,
        ))
    };

    let mut best_zh_full_score = f32::NEG_INFINITY;
    let mut best_en_exact_score = f32::NEG_INFINITY;
    for_each_surviving_nbest_path(&ranked_paths, edges, cfg, |_rank, path, is_all_zh| {
        if target_pos == eff_len && is_all_zh {
            best_zh_full_score = best_zh_full_score.max(path.score);
        }
    });

    // Best evaluated full-span candidate per deduplicated `text`:
    // `(is_only_prefix_completion, pinyin_penalty_of_best, best_eval_total)`.
    let mut best_full_eval_by_text: FastHashMap<&'a str, (bool, f32, f32)> = FastHashMap::default();
    let mut unscored_full_edges: Vec<(bool, f32, f32)> = Vec::new();
    for e in edges
        .iter()
        .filter(|e| e.start == 0 && e.end == eff_len)
        .chain(supp_full_edges.iter())
    {
        let word_step = eval_static_base(e);
        if let Some(step) = eval_neural_edge(e, word_step) {
            if !e.is_prefix_completion {
                if e.lang == Lang::Zh {
                    best_zh_full_score = best_zh_full_score.max(step.total);
                } else {
                    best_en_exact_score = best_en_exact_score.max(step.total);
                }
            }
            best_full_eval_by_text
                .entry(e.text)
                .and_modify(|cur| {
                    if !e.is_prefix_completion && cur.0 {
                        *cur = (false, e.pinyin_penalty, step.total);
                    } else if e.is_prefix_completion == cur.0 && step.total > cur.2 {
                        cur.1 = e.pinyin_penalty;
                        cur.2 = step.total;
                    }
                })
                .or_insert((e.is_prefix_completion, e.pinyin_penalty, step.total));
        } else {
            unscored_full_edges.push((e.is_prefix_completion, e.pinyin_penalty, word_step.total));
        }
    }

    let mut min_eval_full = f32::INFINITY;
    for &(is_pref, pinyin_pen, eval_tot) in best_full_eval_by_text.values() {
        if !is_pref
            || is_en_prefix_completion_viable(
                eval_tot,
                pinyin_pen,
                best_zh_full_score,
                best_en_exact_score,
            )
        {
            min_eval_full = min_eval_full.min(eval_tot);
        }
    }

    let mut max_unscored_full_static = f32::NEG_INFINITY;
    for &(is_pref, pinyin_pen, static_tot) in &unscored_full_edges {
        let upper = if min_eval_full.is_finite() {
            static_tot.min(min_eval_full - 1e-3)
        } else {
            static_tot
        };
        if !is_pref
            || is_en_prefix_completion_viable(
                upper,
                pinyin_pen,
                best_zh_full_score,
                best_en_exact_score,
            )
        {
            max_unscored_full_static = max_unscored_full_static.max(static_tot);
        }
    }
    let full_tail_shift = if min_eval_full.is_finite() && max_unscored_full_static.is_finite() {
        (min_eval_full - max_unscored_full_static - 1e-3).min(0.0)
    } else {
        0.0
    };

    let mut min_eval_pref_rank = f32::INFINITY;
    let mut max_unscored_pref_rank = f32::NEG_INFINITY;
    if target_pos > 0 {
        let mut best_pref_eval_by_text: FastHashMap<&'a str, f32> = FastHashMap::default();
        for e in edges
            .iter()
            .filter(|e| e.start == 0 && e.end < eff_len && e.end <= target_pos)
            .chain(supp_prefix_edges.iter())
        {
            let tail = ws.suffix_h[e.end];
            if !tail.is_finite() {
                continue;
            }
            let word_step = eval_static_base(e);
            if let Some(step) = eval_neural_edge(e, word_step) {
                let rk = step.total + tail;
                best_pref_eval_by_text
                    .entry(e.text)
                    .and_modify(|v| *v = v.max(rk))
                    .or_insert(rk);
            } else {
                max_unscored_pref_rank = max_unscored_pref_rank.max(word_step.total + tail);
            }
        }
        for &eval_rk in best_pref_eval_by_text.values() {
            min_eval_pref_rank = min_eval_pref_rank.min(eval_rk);
        }
    }
    let pref_tail_shift = if min_eval_pref_rank.is_finite() && max_unscored_pref_rank.is_finite() {
        (min_eval_pref_rank - max_unscored_pref_rank - 1e-3).min(0.0)
    } else {
        0.0
    };

    // 7. Delegate candidate assembly, English prefix guards, symbols, and raw fallback to `mix.rs`.
    mix_ranked_candidates(
        raw_input,
        eff_input,
        edges,
        &supp_full_edges,
        &supp_prefix_edges,
        &ranked_paths,
        &ws.suffix_h,
        lex,
        cfg,
        |e| {
            let word_step = eval_static_base(e);
            if let Some(step) = eval_neural_edge(e, word_step) {
                return step;
            }
            let mut base = word_step;
            if e.end == eff_len {
                let mut capped = base.total + full_tail_shift;
                if min_eval_full.is_finite() {
                    capped = capped.min(min_eval_full - 1e-3);
                }
                let shift = capped - base.total;
                base.lm_score += shift;
                base.total = capped;
            } else if ws.suffix_h[e.end].is_finite() {
                base.lm_score += pref_tail_shift;
                base.total += pref_tail_shift;
            }
            base
        },
        |_rank| Vec::new(),
    )
}
