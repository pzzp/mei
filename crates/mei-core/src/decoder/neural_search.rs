//! Zero-Ngram Byte-Synchronous Pure-Neural Beam Search Decoder (`f = g + suffix_h`).
//!
//! Operates 100% independently of `StaticLm` (`zh_lm.meilm`):
//! - **Exact Left Score (`g`)**: 100% `Mei-15M` (`NeuralLm`) causal character log-probability
//!   $\sum_{i=1}^t \ln P_{\text{Mei-15M}}(W_i \mid \texttt{<BOS>}, C, W_{<i})$ (with a strictly
//!   normalized stationary 1st-character prior mixture at `tok_pos == 0` when `C` is empty)
//!   combined with lexicon phonetic-channel log-likelihoods (`reading_adj`, cross-boundary 2-char
//!   compound polyphone conflict guard, `pinyin_penalty`, `tomb_penalty`, typing-mode
//!   `switch_penalty`, lexical `word_penalty`, and `UserMemory` Dirichlet cache adaptation).
//! - **Right Lookahead Heuristic (`suffix_h`)**: Pure dictionary unigram backward DP over
//!   `SyllableDag` word edges (`suffix_h[target_pos] == 0.0`), used strictly to prune
//!   non-competitive mid-syllable byte offsets (`f(pos) = g(0..pos) + suffix_h[pos]`) so final
//!   full-span candidate rankings have zero static word-frequency dilution.
//! - **Cache-Transparency Invariant**: All SIMD reductions and candidate-selection tie-breaks are
//!   bit-deterministic (`f32::to_bits`), so `NEURAL_KV_WS` cache state never alters any score.

use super::mix::{
    collect_first_syllable_supp_edges, collect_full_span_supp_edges,
    for_each_surviving_nbest_path, is_en_prefix_completion_viable, mix_ranked_candidates,
    RankedPath,
};
use super::search::StepScores;
use super::{Candidate, DecodeWorkspace, DecoderConfig, Lexicon, TraceStep, WordEdge};
use crate::format::{hash_word, log_add_exp, FastHashMap, FastHashSet};
use crate::memory::{Lang, MemoryEvalCache, UserMemory};
use crate::neural::{NeuralKvCache, NeuralLm};
use crate::syllable::SyllableId;

/// Surviving beam width per intermediate byte bucket `buckets[pos]` (`pos > 0`).
const NEURAL_BEAM_WIDTH: usize = 8;
/// Maximum surviving prefixes sharing the identical final token in one intermediate byte bucket,
/// preventing $K$ upstream homophones (`他/它/她`) from cloning the same current character (`谁`)
/// across all beam slots and starving distinct lexical continuations (`睡`).
const MAX_SAME_TAIL_TOK_PER_BUCKET: usize = 2;
/// Maximum intra-bucket score gap behind `buckets[pos][0].g` for keeping sibling beams at `pos`.
const BEAM_PRUNE_GAP: f32 = 4.5;
/// Maximum `Mei-15M` score gap behind an already-completed full-span trajectory at `target_pos`
/// (`suffix_h[target_pos] == 0.0`) when filtering intermediate beams and multi-token candidates.
const TARGET_FRONTIER_PRUNE_GAP: f32 = 7.5;
/// Maximum `g(pos) + suffix_h[pos]` heuristic deficit below `suffix_h[0]` tolerated at a non-exact
/// fault boundary (`py_loss > fuzzy_boundary_gap`, i.e. typo/jianpin cuts): preserves genuine
/// mid-sentence single-fault words (`feichanggaita -> 非常爱她`, `zenmeyangganpai -> 怎么样安排`)
/// while skipping accidental mid-syllable typo/jianpin garbage on clean long sentences.
const FAULT_BOUNDARY_HEURISTIC_GAP: f32 = 9.0;
/// Maximum full-span distinct-text sentence trajectories passed to `mix_ranked_candidates`.
const MAX_RANKED_PATHS: usize = 8;

/// Multi-token outgoing edge selection budgets at each active byte position `pos`:
/// union of top-`MULTI_UB_BUDGET` distinct word edges by chain-rule estimated score `est_f`
/// and top-`MULTI_DICT_BUDGET` distinct word edges by dictionary macro-edge score `dict_f`,
/// plus up to `MULTI_RUNNER_UP_BEAMS` close homophone beams (within `MULTI_BEAM_FORK_GAP`)
/// for the top `MULTI_FORK_TOP_EDGES` selected edges.
const MULTI_UB_BUDGET: usize = 10;
const MULTI_DICT_BUDGET: usize = 4;
const MULTI_FORK_TOP_EDGES: usize = 4;
const MULTI_RUNNER_UP_BEAMS: usize = 2;
const MULTI_BEAM_FORK_GAP: f32 = 2.2;

/// Deterministic top-K budgets for full-span `[edge_start0..eff_len]` multi-token evaluation:
/// keeps top-15 exact words by static dictionary score (guaranteeing monotone deep-pagination
/// tail ordering) unioned with up to `MAX_CTX_WAKEUP_FULL_WORDS` deeper homophones whose 1st
/// BMP character has contextual PMI $\ln P(c_1 \mid C) - \ln P(c_1 \mid \texttt{<BOS>}) \ge 1.5$ nats.
const MAX_EXACT_FULL_MULTI_WORDS: usize = 15;
const MAX_CTX_WAKEUP_FULL_WORDS: usize = 4;
const MIN_CTX_WAKEUP_PMI_NATS: f32 = 1.5;
const MAX_COMPLETION_FULL_MULTI_WORDS: usize = 2;

/// Phonetic-channel penalty when two 1-char `Lang::Zh` edges `(c1, s1) + (c2, s2)` spell a
/// 2-char compound word in `ZhDict` that is only licensed under a different reading
/// (e.g. `yinxing -> "银"[yin] + "行"[xing]` spelling `"银行"[yin hang]`).
const COMPOUND_READING_CONFLICT_PENALTY: f32 = -8.0;

/// Per-word lexical boundary cost compensating for character-LM invariance to word segmentation,
/// preventing ad-hoc open-prefix character stitches (`"因"+"性"`, `"深入"+"分"`) from hijacking
/// closed multi-character lexicon words (`"隐形"`, `"输入法"`) while cancelling out across equal-word
/// homophones (`"先"` vs `"西安"`, `"视力"` vs `"实力"`).
const NEURAL_WORD_BOUNDARY_COST: f32 = -0.85;

/// Stationary single-character prior weight $\alpha = 0.20$ blended into `root_lp` strictly at
/// `tok_pos == 0` when both `context_text` and `prev_history` are empty, eliminating document-start
/// `<BOS>` suppression on isolated function/colloquial queries (`"de" -> "的"`, `"yaode" -> "要的"`)
/// without overpowering multi-character compound initials (`"zhongyao" -> "重要"`).
const EMPTY_CTX_CHAR_PRIOR_WEIGHT: f64 = 0.20;

const NODE_ROOT: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct BeamPrev<'a> {
    word_hash: u64,
    user_c_out: f32,
    lang: Option<Lang>,
    explicit_en: bool,
    /// Present iff the immediately preceding segment on the current input path was a 1-char,
    /// 1-syllable `Lang::Zh` edge `(char_text, syllable_id)`.
    single_zh: Option<(&'a str, SyllableId)>,
}

impl<'a> BeamPrev<'a> {
    fn from_initial_context(
        prev_history: &[(&str, Lang)],
        context_text: &str,
        memory: &UserMemory,
    ) -> Self {
        if let Some(&(w1, l1)) = prev_history.last() {
            let h1 = if w1.is_empty() { 0 } else { hash_word(w1) };
            return Self {
                word_hash: h1,
                user_c_out: memory.bigram_out_mass(h1),
                lang: Some(l1),
                explicit_en: l1 == Lang::En && w1.bytes().any(|b| !b.is_ascii_lowercase()),
                single_zh: None,
            };
        }
        let mut lang = None;
        let mut explicit_en = false;
        if let Some(last_ch) = context_text.chars().next_back() {
            if last_ch.is_ascii_alphabetic() {
                let tail_tok = context_text
                    .rsplit(|c: char| !c.is_ascii_graphic())
                    .next()
                    .unwrap_or("");
                lang = Some(Lang::En);
                explicit_en = tail_tok.bytes().any(|b| !b.is_ascii_lowercase());
            } else if !last_ch.is_ascii() && last_ch.is_alphabetic() {
                lang = Some(Lang::Zh);
            }
        }
        Self {
            word_hash: 0,
            user_c_out: 0.0,
            lang,
            explicit_en,
            single_zh: None,
        }
    }

    #[inline]
    fn advance(&self, e: &WordEdge<'a>, memory: &UserMemory) -> Self {
        let single_zh = if e.lang == Lang::Zh && e.char_count == 1 && e.syllables.len == 1 {
            Some((e.text, e.syllables.data[0]))
        } else {
            None
        };
        Self {
            word_hash: e.text_hash,
            user_c_out: memory.bigram_out_mass(e.text_hash),
            lang: Some(e.lang),
            explicit_en: e.explicit_en_case,
            single_zh,
        }
    }
}

#[inline]
fn is_unlicensed_two_char_compound(
    c1: &str,
    c2: &str,
    s1: SyllableId,
    s2: SyllableId,
    lex: &Lexicon<'_>,
    memory: &UserMemory,
) -> bool {
    let total_len = c1.len() + c2.len();
    assert!(
        total_len <= 8,
        "1-char UTF-8 pair cannot exceed 8 bytes, got {total_len}"
    );
    let mut buf = [0u8; 8];
    buf[..c1.len()].copy_from_slice(c1.as_bytes());
    buf[c1.len()..total_len].copy_from_slice(c2.as_bytes());
    let compound = std::str::from_utf8(&buf[..total_len]).expect("valid utf-8");
    lex.sys_zh.is_wrong_reading_two_char_compound(compound, s1, s2)
        && !lex
            .ext_zhs
            .iter()
            .any(|d| d.has_exact_two_syllable_word(s1, s2, compound))
        && memory.zh_unigram_count(&[s1, s2], compound) == 0.0
}

/// Single authoritative step scorer for `LmBackend::Neural` (shared across 1-token beam steps,
/// multi-token beam steps, 1st-token upper-bound proposals, and dictionary-prior fallback steps).
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_step_with_lm_score<'a>(
    prev: &BeamPrev<'a>,
    e: &WordEdge<'a>,
    lm_score: f32,
    lex: &Lexicon<'a>,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
) -> StepScores {
    let mut reading_adj = e.uni_reading_adj;
    if let Some((c1, s1)) = prev.single_zh
        && e.lang == Lang::Zh
        && e.char_count == 1
        && e.syllables.len == 1
        && is_unlicensed_two_char_compound(c1, e.text, s1, e.syllables.data[0], lex, memory)
    {
        reading_adj += COMPOUND_READING_CONFLICT_PENALTY;
    }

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

    let (user_unigram, user_bigram) = memory.adapt_transition_ln_cached(
        mem_cache,
        lm_score,
        e.uni_static_ln,
        e.user_unigram_count,
        prev.word_hash,
        prev.user_c_out,
        e.text_hash,
    );

    let word_penalty = cfg.word_insertion_penalty + NEURAL_WORD_BOUNDARY_COST;
    let total = lm_score
        + reading_adj
        + e.pinyin_penalty
        + e.tomb_penalty
        + switch_penalty
        + word_penalty
        + user_unigram
        + user_bigram;

    StepScores {
        lm_score,
        reading_adj,
        pinyin_penalty: e.pinyin_penalty,
        switch_penalty,
        word_penalty,
        user_unigram,
        user_bigram,
        total,
    }
}

/// Applies the strictly normalized convex mixture
/// $P_0(v) = (1 - \alpha M) P_{\text{BOS}}(v) + \alpha P_{\text{dict\_1char}}(v)$ ($\sum_v P_0(v) \equiv 1$)
/// to `root_lp` when decoding with zero preceding context (`ctx_toks.is_empty() && prev_history.is_empty()`).
fn apply_empty_context_stationary_char_prior(
    root_lp: &mut [f32],
    neural_lm: &NeuralLm,
    lex: &Lexicon<'_>,
) {
    let mut entries: Vec<(usize, f32)> = Vec::new();
    let mut raw_mass = 0.0f64;
    let mut utf8_buf = [0u8; 4];
    for (ch, ln_p) in lex.sys_zh.char_unigram_entries() {
        let s = ch.encode_utf8(&mut utf8_buf);
        if let Some(tid) = neural_lm.encode_single_token(s) {
            let idx = usize::from(tid);
            if idx < root_lp.len() && ln_p.is_finite() {
                entries.push((idx, ln_p));
                raw_mass += f64::from(ln_p).exp();
            }
        }
    }
    if entries.is_empty() || raw_mass <= 0.0 {
        return;
    }
    let eff_mass = raw_mass.min(1.0);
    let stay_ln = (1.0 - EMPTY_CTX_CHAR_PRIOR_WEIGHT * eff_mass).ln() as f32;
    let prior_scale_ln = (EMPTY_CTX_CHAR_PRIOR_WEIGHT / raw_mass.max(1.0)).ln() as f32;
    for lp in root_lp.iter_mut() {
        *lp += stay_ln;
    }
    for (idx, ln_p) in entries {
        root_lp[idx] = log_add_exp(root_lp[idx], ln_p + prior_scale_ln);
    }
}

#[inline]
fn hash_u16_slice(seed: u64, toks: &[u16]) -> u64 {
    let mut h = seed;
    for &t in toks {
        h = (h ^ u64::from(t)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h
}

#[derive(Clone, Copy)]
struct BeamNode<'a> {
    parent: u32,
    edge_idx: u32,
    g: f32,
    static_g: f32,
    step: StepScores,
    seg_count: u16,
    tok_off: u32,
    tok_len: u16,
    tok_hash: u64,
    prev: BeamPrev<'a>,
}

#[inline]
fn cmp_beam_nodes(a: &BeamNode<'_>, ia: u32, b: &BeamNode<'_>, ib: u32) -> std::cmp::Ordering {
    b.g.total_cmp(&a.g)
        .then_with(|| a.seg_count.cmp(&b.seg_count))
        .then_with(|| a.edge_idx.cmp(&b.edge_idx))
        .then_with(|| ia.cmp(&ib))
}

/// Deduplicates & Pareto-prunes `bucket` at `pos < target_pos` down to `NEURAL_BEAM_WIDTH`
/// distinct character/token prefixes within `BEAM_PRUNE_GAP` of the best state at `pos`.
fn prune_intermediate_bucket(
    bucket: &mut Vec<u32>,
    arena: &[BeamNode<'_>],
    tok_arena: &[u16],
) {
    if bucket.is_empty() {
        return;
    }
    bucket.sort_unstable_by(|&ia, &ib| {
        cmp_beam_nodes(&arena[ia as usize], ia, &arena[ib as usize], ib)
    });

    let best_g = arena[bucket[0] as usize].g;
    let mut kept: Vec<u32> = Vec::with_capacity(NEURAL_BEAM_WIDTH);
    'cand: for &idx in bucket.iter() {
        let cand = &arena[idx as usize];
        if !kept.is_empty() && cand.g + BEAM_PRUNE_GAP < best_g {
            break;
        }
        let cand_toks =
            &tok_arena[cand.tok_off as usize..cand.tok_off as usize + usize::from(cand.tok_len)];
        let cand_bg = if cand.prev.user_c_out > 0.0 {
            cand.prev.word_hash
        } else {
            0
        };

        let mut same_tail_count = 0usize;
        let cand_tail = cand_toks.last().copied();
        for &k_idx in &kept {
            let k = &arena[k_idx as usize];
            if let Some(tail) = cand_tail
                && k.tok_len > 0
                && tok_arena[k.tok_off as usize + usize::from(k.tok_len) - 1] == tail
            {
                same_tail_count += 1;
                if same_tail_count >= MAX_SAME_TAIL_TOK_PER_BUCKET {
                    continue 'cand;
                }
            }
            if k.tok_hash != cand.tok_hash
                || k.tok_len != cand.tok_len
                || k.prev.lang != cand.prev.lang
                || k.prev.explicit_en != cand.prev.explicit_en
            {
                continue;
            }
            let k_bg = if k.prev.user_c_out > 0.0 {
                k.prev.word_hash
            } else {
                0
            };
            if k_bg != cand_bg {
                continue;
            }
            let k_toks =
                &tok_arena[k.tok_off as usize..k.tok_off as usize + usize::from(k.tok_len)];
            if k_toks != cand_toks {
                continue;
            }
            if k.prev.single_zh.is_none() || k.prev.single_zh == cand.prev.single_zh {
                continue 'cand;
            }
        }

        kept.push(idx);
        if kept.len() >= NEURAL_BEAM_WIDTH {
            break;
        }
    }
    *bucket = kept;
}

#[derive(Clone, Copy)]
struct MultiCand {
    beam_slot: usize,
    edge_idx: usize,
    est_f: f32,
    dict_f: f32,
}

/// Chain-rule full-word log-probability estimate $\widehat{\text{lm}}(e) = \text{lp}_0(c_1) + \Delta_{\text{intra}}(e)$
/// matching the full-word scale of `ws.suffix_h[e.end]` across arbitrary word lengths $r \ge 2$:
/// combines the exact neural 1st-token log-prob `lp0` with the dictionary conditional tail
/// $\Delta_{\text{intra}}(e) = \min\big(0, e.\text{uni\_lm\_score} - \ln P_{\text{uni}}(c_1)\big)$
/// (degenerating identically to `lp0` at $r = 1$).
#[inline]
fn estimate_multi_word_lm_ln(
    e: &WordEdge<'_>,
    lp0: f32,
    raw_tok0: u16,
    neural_lm: &NeuralLm,
    lex: &Lexicon<'_>,
) -> f32 {
    let c1_uni_ln = e
        .text
        .chars()
        .next()
        .and_then(|ch| lex.sys_zh.char_unigram_ln(ch))
        .unwrap_or_else(|| neural_lm.bos_log_prob(raw_tok0));
    let intra_tail_ln = (e.uni_lm_score - c1_uni_ln).min(0.0);
    lp0 + intra_tail_ln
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
    let bytes = eff_input.as_bytes();
    let eff_len = eff_input.len();

    // 1. Index outgoing lattice edges by start byte and compute pure-dictionary right-to-left
    //    pruning lookahead `ws.suffix_h[0..=target_pos]` (`suffix_h[target_pos] == 0.0`,
    //    0 `StaticLm` calls).
    if ws.edges_by_start.len() < eff_len + 1 {
        ws.edges_by_start.resize_with(eff_len + 1, Vec::new);
    }
    for slot in &mut ws.edges_by_start[..=eff_len] {
        slot.clear();
    }
    for (idx, e) in edges.iter().enumerate() {
        if e.start <= eff_len {
            ws.edges_by_start[e.start].push(idx);
        }
    }

    let mut reachable = vec![false; eff_len + 1];
    reachable[0] = true;
    for pos in 0..eff_len {
        if !reachable[pos] {
            continue;
        }
        let mut edge_start = pos;
        while edge_start < eff_len && bytes[edge_start] == b'\'' {
            edge_start += 1;
        }
        if edge_start >= eff_len {
            continue;
        }
        for &ei in &ws.edges_by_start[edge_start] {
            let end = edges[ei].end;
            if end <= eff_len {
                reachable[end] = true;
            }
        }
    }

    let target_pos = (1..=eff_len).rev().find(|&p| reachable[p]).unwrap_or(0);
    let mut edge_start0 = 0usize;
    while edge_start0 < eff_len && bytes[edge_start0] == b'\'' {
        edge_start0 += 1;
    }

    let mut prefix_py: Vec<f32> = Vec::new();
    let mut suffix_py: Vec<f32> = Vec::new();
    if target_pos == 0 {
        ws.suffix_h.clear();
    } else {
        ws.suffix_h.clear();
        ws.suffix_h.resize(target_pos + 1, f32::NEG_INFINITY);
        ws.suffix_h[target_pos] = 0.0;
        suffix_py.resize(target_pos + 1, f32::NEG_INFINITY);
        suffix_py[target_pos] = 0.0;
        for pos in (0..target_pos).rev() {
            if bytes[pos] == b'\'' {
                ws.suffix_h[pos] = ws.suffix_h[pos + 1];
                suffix_py[pos] = suffix_py[pos + 1];
                continue;
            }
            let mut best_h = f32::NEG_INFINITY;
            let mut best_py = f32::NEG_INFINITY;
            for &ei in &ws.edges_by_start[pos] {
                let e = &edges[ei];
                if e.end <= target_pos {
                    let tail_h = ws.suffix_h[e.end];
                    if tail_h.is_finite() {
                        let cand_h = e.unigram_score + NEURAL_WORD_BOUNDARY_COST + tail_h;
                        if cand_h > best_h {
                            best_h = cand_h;
                        }
                        let cand_py = e.pinyin_penalty + suffix_py[e.end];
                        if cand_py > best_py {
                            best_py = cand_py;
                        }
                    }
                }
            }
            ws.suffix_h[pos] = best_h;
            suffix_py[pos] = best_py;
        }

        prefix_py.resize(target_pos + 1, f32::NEG_INFINITY);
        prefix_py[0] = 0.0;
        for pos in 0..target_pos {
            let cur = prefix_py[pos];
            if !cur.is_finite() {
                continue;
            }
            let mut edge_start = pos;
            while edge_start < target_pos && bytes[edge_start] == b'\'' {
                if cur > prefix_py[edge_start + 1] {
                    prefix_py[edge_start + 1] = cur;
                }
                edge_start += 1;
            }
            if edge_start >= target_pos {
                continue;
            }
            for &ei in &ws.edges_by_start[edge_start] {
                let e = &edges[ei];
                if e.end <= target_pos {
                    let cand = cur + e.pinyin_penalty;
                    if cand > prefix_py[e.end] {
                        prefix_py[e.end] = cand;
                    }
                }
            }
        }
    }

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

    // 2. Encode rolling character context and prepare `root_lp` (`0` forwards when context is warm).
    let init_prev = BeamPrev::from_initial_context(prev_history, context_text, memory);
    let mut ctx_toks: Vec<u16> = Vec::with_capacity(context_text.len() + 16);
    if !context_text.is_empty() {
        neural_lm.encode_into(context_text, &mut ctx_toks);
    } else {
        for &(w, _) in prev_history {
            neural_lm.encode_into(w, &mut ctx_toks);
        }
    }
    let is_empty_context = ctx_toks.is_empty() && prev_history.is_empty();
    let root_node = kv_cache.prepare_context(neural_lm, &ctx_toks);
    let mut root_lp: Vec<f32> = kv_cache.ensure_log_probs(neural_lm, root_node).to_vec();
    if is_empty_context {
        apply_empty_context_stationary_char_prior(&mut root_lp, neural_lm, lex);
    }

    // 3. Detect explicit-uppercase orthographic projections of uncased lowercase English lemmas
    //    on `[start, end)` (`Hello`/`HELLO` -> `hello`, `RUST` -> `rust`), and pre-encode all
    //    edge token slices into one flat arena.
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
            if e.start == 0 || e.start == edge_start0 {
                uncased_lemma_by_start0_text.insert(e.text, e_low.text);
            }
        }
    }

    let mut edge_tok_buf: Vec<u16> = Vec::with_capacity(edges.len() * 2);
    let mut edge_tok_ranges: Vec<(u32, u32)> = Vec::with_capacity(edges.len());
    let mut edge_alt_ranges: Vec<Option<(u32, u32)>> = Vec::with_capacity(edges.len());
    for (ei, e) in edges.iter().enumerate() {
        let s = edge_tok_buf.len() as u32;
        neural_lm.encode_into(e.text, &mut edge_tok_buf);
        let end_off = edge_tok_buf.len() as u32;
        edge_tok_ranges.push((s, end_off));
        if let Some(w_low) = uncased_lemma_of_edge[ei] {
            let a_s = edge_tok_buf.len() as u32;
            neural_lm.encode_into(w_low, &mut edge_tok_buf);
            let a_e = edge_tok_buf.len() as u32;
            edge_alt_ranges.push(Some((a_s, a_e)));
        } else {
            edge_alt_ranges.push(None);
        }
    }

    let eval_dict_base = |e: &WordEdge<'a>| -> StepScores {
        eval_step_with_lm_score(&init_prev, e, e.uni_lm_score, lex, memory, mem_cache, cfg)
    };

    // 4. Deterministically select start-anchored (`e.start == 0 || e.start == edge_start0`)
    //    full-span `[..eff_len]` and prefix `[..end)` multi-token words using unified `dict_f` +
    //    chain-rule `est_f` / contextual PMI, evaluating ALL `start0` multi-token words
    //    in ONE single batched `NeuralKvCache` pass.
    let first_tok_info = |text: &'a str| -> Option<(f32, u16)> {
        let tok0 = neural_lm.encode_first_token(text)?;
        let mut lp0 = root_lp[usize::from(tok0)];
        let mut best_tok0 = tok0;
        if let Some(&w_low) = uncased_lemma_by_start0_text.get(text)
            && let Some(low_tok0) = neural_lm.encode_first_token(w_low)
        {
            let low_lp0 = root_lp[usize::from(low_tok0)];
            if low_lp0 > lp0 {
                lp0 = low_lp0;
                best_tok0 = low_tok0;
            }
        }
        Some((lp0, best_tok0))
    };

    let mut exact_full_raw: Vec<(f32, f32, f32, &'a str)> = Vec::new();
    let mut comp_full_raw: Vec<(f32, &'a str)> = Vec::new();
    for e in edges
        .iter()
        .filter(|e| (e.start == 0 || e.start == edge_start0) && e.end == eff_len)
        .chain(supp_full_edges.iter())
    {
        if !e.text.is_empty() && neural_lm.encode_single_token(e.text).is_none() {
            let dict_tot = eval_dict_base(e).total;
            let est_tot = first_tok_info(e.text).map_or(dict_tot, |(lp0, tok0)| {
                let est_lm = estimate_multi_word_lm_ln(e, lp0, tok0, neural_lm, lex);
                eval_step_with_lm_score(&init_prev, e, est_lm, lex, memory, mem_cache, cfg).total
            });
            if e.is_prefix_completion {
                comp_full_raw.push((dict_tot.max(est_tot), e.text));
            } else {
                let pmi = if !is_empty_context
                    && let Some(bmp_tok) = neural_lm.encode_first_bmp_char(e.text)
                {
                    root_lp[usize::from(bmp_tok)] - neural_lm.bos_log_prob(bmp_tok)
                } else {
                    0.0
                };
                exact_full_raw.push((dict_tot, est_tot, pmi, e.text));
            }
        }
    }
    exact_full_raw.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.3.cmp(b.3)));
    comp_full_raw.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));

    let mut full_multi_pool: FastHashSet<&'a str> = FastHashSet::default();
    let mut full_multi_ordered: Vec<&'a str> = Vec::with_capacity(
        MAX_EXACT_FULL_MULTI_WORDS + MAX_CTX_WAKEUP_FULL_WORDS + MAX_COMPLETION_FULL_MULTI_WORDS,
    );
    for &(_, _, _, text) in &exact_full_raw {
        if full_multi_pool.insert(text) {
            full_multi_ordered.push(text);
            if full_multi_ordered.len() >= MAX_EXACT_FULL_MULTI_WORDS {
                break;
            }
        }
    }
    if !is_empty_context {
        let mut ctx_wakeups: Vec<(f32, &'a str)> = exact_full_raw
            .iter()
            .filter(|&&(_, _, pmi, text)| {
                pmi >= MIN_CTX_WAKEUP_PMI_NATS && !full_multi_pool.contains(text)
            })
            .map(|&(_, est_tot, _, text)| (est_tot, text))
            .collect();
        ctx_wakeups.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        for (_, text) in ctx_wakeups.into_iter().take(MAX_CTX_WAKEUP_FULL_WORDS) {
            if full_multi_pool.insert(text) {
                full_multi_ordered.push(text);
            }
        }
    }
    let mut comp_added = 0usize;
    for (_, text) in comp_full_raw {
        if full_multi_pool.insert(text) {
            full_multi_ordered.push(text);
            comp_added += 1;
            if comp_added >= MAX_COMPLETION_FULL_MULTI_WORDS {
                break;
            }
        }
    }

    let mut start0_prefix_ordered: Vec<&'a str> = Vec::new();
    if target_pos > 0 {
        let mut pref_cands: Vec<(f32, f32, &'a str)> = Vec::new();
        for e in edges
            .iter()
            .filter(|e| {
                (e.start == 0 || e.start == edge_start0)
                    && e.end < eff_len
                    && e.end <= target_pos
            })
            .chain(supp_prefix_edges.iter())
        {
            let tail = ws.suffix_h[e.end];
            if tail.is_finite()
                && !e.text.is_empty()
                && neural_lm.encode_single_token(e.text).is_none()
            {
                let dict_f = eval_dict_base(e).total + tail;
                let est_f = first_tok_info(e.text).map_or(dict_f, |(lp0, tok0)| {
                    let est_lm = estimate_multi_word_lm_ln(e, lp0, tok0, neural_lm, lex);
                    eval_step_with_lm_score(&init_prev, e, est_lm, lex, memory, mem_cache, cfg)
                        .total
                        + tail
                });
                pref_cands.push((est_f, dict_f, e.text));
            }
        }
        let mut seen_pref: FastHashSet<&'a str> = FastHashSet::default();
        pref_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(b.2)));
        for &(_, _, text) in &pref_cands {
            if seen_pref.insert(text) {
                start0_prefix_ordered.push(text);
                if start0_prefix_ordered.len() >= MULTI_UB_BUDGET {
                    break;
                }
            }
        }
        pref_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(b.2)));
        let mut dict_distinct = 0usize;
        for &(_, _, text) in &pref_cands {
            if seen_pref.insert(text) {
                start0_prefix_ordered.push(text);
                dict_distinct += 1;
                if dict_distinct >= MULTI_DICT_BUDGET {
                    break;
                }
            }
        }
    }

    let mut queued_start0: FastHashSet<&'a str> = FastHashSet::default();
    let mut start0_queries: Vec<(&'a str, Vec<u16>)> =
        Vec::with_capacity(full_multi_ordered.len() + start0_prefix_ordered.len() + 4);
    let mut enqueue_start0_word = |text: &'a str| {
        if queued_start0.insert(text) {
            let toks = neural_lm.encode(text);
            if toks.len() >= 2 {
                start0_queries.push((text, toks));
            }
        }
        if let Some(&w_low) = uncased_lemma_by_start0_text.get(text)
            && queued_start0.insert(w_low)
        {
            let toks = neural_lm.encode(w_low);
            if toks.len() >= 2 {
                start0_queries.push((w_low, toks));
            }
        }
    };
    for &text in full_multi_ordered.iter().chain(start0_prefix_ordered.iter()) {
        enqueue_start0_word(text);
    }

    let mut start0_scores = vec![0.0f32; start0_queries.len()];
    if !start0_queries.is_empty() {
        let start0_refs: Vec<&[u16]> = start0_queries.iter().map(|(_, t)| t.as_slice()).collect();
        // Position `0` uses `root_lp` directly (already resident + empty-context calibrated),
        // so `NeuralKvCache` only needs `tok_pos >= 1` (`start_offsets = [1, 1, ...]`), avoiding
        // any redundant root pin/rematerialization!
        let start0_offs = vec![1usize; start0_refs.len()];
        for (si, (_, toks)) in start0_queries.iter().enumerate() {
            start0_scores[si] = root_lp[usize::from(toks[0])];
        }
        let _ = kv_cache.score_sequences_from_offsets(
            neural_lm,
            &ctx_toks,
            &start0_refs,
            Some(&start0_offs),
            |si, tok_pos, dist| {
                let tok = start0_refs[si][tok_pos];
                start0_scores[si] += dist[usize::from(tok)];
            },
        );
    }

    let mut raw_word_neural_ln: FastHashMap<&'a str, f32> = FastHashMap::default();
    for ((text, _), sc) in start0_queries.into_iter().zip(start0_scores) {
        raw_word_neural_ln.insert(text, sc);
    }

    // 5. Byte-Synchronous Pure-Neural Beam Search across `pos = 0..target_pos` (`f = g + suffix_h`).
    let mut ranked_paths: Vec<RankedPath> = Vec::new();
    if target_pos > 0 {
        let mut beam_arena: Vec<BeamNode<'a>> = Vec::with_capacity(eff_len * 6 + 16);
        let mut beam_tok_arena: Vec<u16> = Vec::with_capacity(eff_len * 12 + 16);
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); target_pos + 1];
        let mut bucket_best_g: Vec<f32> = vec![f32::NEG_INFINITY; target_pos + 1];

        let zero_step = StepScores {
            lm_score: 0.0,
            reading_adj: 0.0,
            pinyin_penalty: 0.0,
            switch_penalty: 0.0,
            word_penalty: 0.0,
            user_unigram: 0.0,
            user_bigram: 0.0,
            total: 0.0,
        };
        beam_arena.push(BeamNode {
            parent: NODE_ROOT,
            edge_idx: NODE_ROOT,
            g: 0.0,
            static_g: 0.0,
            step: zero_step,
            seg_count: 0,
            tok_off: 0,
            tok_len: 0,
            tok_hash: 0xcbf2_9ce4_8422_2325,
            prev: init_prev,
        });
        buckets[0].push(0);
        bucket_best_g[0] = 0.0;

        let mut tip_query_buf: Vec<u16> = Vec::new();
        let mut tip_query_ranges: Vec<(usize, usize)> = Vec::with_capacity(NEURAL_BEAM_WIDTH);
        let mut tip_offsets: Vec<usize> = Vec::with_capacity(NEURAL_BEAM_WIDTH);
        let mut single_expansions: Vec<(u32, usize, f32, bool)> = Vec::new();
        let mut multi_cands: Vec<MultiCand> = Vec::new();
        let mut selected_multi: Vec<(usize, usize)> =
            Vec::with_capacity(MULTI_UB_BUDGET + MULTI_DICT_BUDGET);
        let mut batch_tok_buf: Vec<u16> = Vec::new();
        let mut batch_ranges: Vec<(usize, usize)> = Vec::new();
        let mut batch_offsets: Vec<usize> = Vec::new();
        let mut pending_jobs: Vec<(u32, usize, usize, Option<usize>)> = Vec::new();

        let fuzzy_boundary_gap = (2.0 * (-cfg.dag.fuzzy_penalty).max(0.0)).max(0.5);
        let single_typo_gap = (-cfg.dag.typo_swap_penalty)
            .max(-cfg.dag.typo_dup_penalty)
            .max(0.0);
        let jianpin_gap = (-cfg.jianpin_shortcut_penalty + 0.70)
            .max(-cfg.dag.jianpin_1_penalty)
            .max(0.0);
        let phonetic_boundary_prune_gap = (single_typo_gap.max(jianpin_gap)
            + (-cfg.dag.fuzzy_penalty).max(0.15))
        .max(fuzzy_boundary_gap);
        debug_assert!(fuzzy_boundary_gap <= phonetic_boundary_prune_gap);
        debug_assert!(phonetic_boundary_prune_gap >= -cfg.dag.typo_swap_penalty);
        debug_assert!(phonetic_boundary_prune_gap >= -cfg.dag.typo_dup_penalty);
        debug_assert!(phonetic_boundary_prune_gap >= -cfg.jianpin_shortcut_penalty);

        for pos in 0..target_pos {
            if buckets[pos].is_empty() {
                continue;
            }
            prune_intermediate_bucket(&mut buckets[pos], &beam_arena, &beam_tok_arena);

            if pos > 0 {
                let py_loss = suffix_py[0] - (prefix_py[pos] + suffix_py[pos]);
                if py_loss > phonetic_boundary_prune_gap {
                    continue;
                }
                let best_g_here = beam_arena[buckets[pos][0] as usize].g;
                if py_loss > fuzzy_boundary_gap
                    && best_g_here + ws.suffix_h[pos] + FAULT_BOUNDARY_HEURISTIC_GAP
                        < ws.suffix_h[0]
                {
                    continue;
                }
                let best_complete_g = bucket_best_g[target_pos];
                if best_complete_g.is_finite()
                    && best_g_here + TARGET_FRONTIER_PRUNE_GAP < best_complete_g
                {
                    continue;
                }
            }

            let mut edge_start = pos;
            while edge_start < target_pos && bytes[edge_start] == b'\'' {
                edge_start += 1;
            }
            if edge_start >= target_pos {
                continue;
            }
            let outgoing = &ws.edges_by_start[edge_start];
            if outgoing.is_empty() {
                continue;
            }

            let push_transition = |b_idx: u32,
                                   ei: usize,
                                   neural_ln: f32,
                                   use_alt_toks: bool,
                                   beam_arena: &mut Vec<BeamNode<'a>>,
                                   beam_tok_arena: &mut Vec<u16>,
                                   buckets: &mut [Vec<u32>],
                                   bucket_best_g: &mut [f32]| {
                let b_node = beam_arena[b_idx as usize];
                let e = &edges[ei];
                let step = eval_step_with_lm_score(
                    &b_node.prev,
                    e,
                    neural_ln,
                    lex,
                    memory,
                    mem_cache,
                    cfg,
                );
                let (ts, te) = if use_alt_toks && let Some(ar) = edge_alt_ranges[ei] {
                    ar
                } else {
                    edge_tok_ranges[ei]
                };
                let edge_toks = &edge_tok_buf[ts as usize..te as usize];
                let prev_len = usize::from(b_node.tok_len);
                let new_off = beam_tok_arena.len() as u32;
                let new_len = prev_len + edge_toks.len();
                for i in 0..prev_len {
                    let t = beam_tok_arena[b_node.tok_off as usize + i];
                    beam_tok_arena.push(t);
                }
                beam_tok_arena.extend_from_slice(edge_toks);

                assert!(new_len <= u16::MAX as usize);
                let next_g = b_node.g + step.total;
                let new_idx = beam_arena.len() as u32;
                beam_arena.push(BeamNode {
                    parent: b_idx,
                    edge_idx: ei as u32,
                    g: next_g,
                    static_g: b_node.static_g + (step.total - step.user_unigram - step.user_bigram),
                    step,
                    seg_count: b_node.seg_count.saturating_add(1),
                    tok_off: new_off,
                    tok_len: new_len as u16,
                    tok_hash: hash_u16_slice(b_node.tok_hash, edge_toks),
                    prev: b_node.prev.advance(e, memory),
                });
                buckets[e.end].push(new_idx);
                if next_g > bucket_best_g[e.end] {
                    bucket_best_g[e.end] = next_g;
                }
            };

            // At `pos == 0`, ALL selected multi-token words were already evaluated in the unified
            // `start0_queries` pass above, and ALL 1-token words read `root_lp` directly (`0` forwards!).
            if pos == 0 {
                for &ei in outgoing {
                    let e = &edges[ei];
                    if e.end > target_pos || !ws.suffix_h[e.end].is_finite() {
                        continue;
                    }
                    if e.end == eff_len && e.is_prefix_completion {
                        continue;
                    }
                    let (rs, re) = edge_tok_ranges[ei];
                    let r_len = (re - rs) as usize;
                    if r_len == 0 {
                        continue;
                    }
                    let alt_r = edge_alt_ranges[ei];
                    if r_len == 1 && alt_r.is_none_or(|(as_, ae)| ae - as_ == 1) {
                        let raw_lp = root_lp[usize::from(edge_tok_buf[rs as usize])];
                        let (best_lp, use_alt) = if let Some((as_, _)) = alt_r {
                            let alt_lp = root_lp[usize::from(edge_tok_buf[as_ as usize])];
                            if alt_lp > raw_lp {
                                (alt_lp, true)
                            } else {
                                (raw_lp, false)
                            }
                        } else {
                            (raw_lp, false)
                        };
                        push_transition(
                            0,
                            ei,
                            best_lp,
                            use_alt,
                            &mut beam_arena,
                            &mut beam_tok_arena,
                            &mut buckets,
                            &mut bucket_best_g,
                        );
                    } else if let Some(&cached_raw) = raw_word_neural_ln.get(e.text) {
                        let (best_ln, use_alt) = if let Some(w_low) = uncased_lemma_of_edge[ei]
                            && let Some(&cached_alt) = raw_word_neural_ln.get(w_low)
                            && cached_alt > cached_raw
                        {
                            (cached_alt, true)
                        } else {
                            (cached_raw, false)
                        };
                        push_transition(
                            0,
                            ei,
                            best_ln,
                            use_alt,
                            &mut beam_arena,
                            &mut beam_tok_arena,
                            &mut buckets,
                            &mut bucket_best_g,
                        );
                    }
                }
                continue;
            }

            let active_beams: Vec<u32> = buckets[pos].clone();
            single_expansions.clear();
            multi_cands.clear();

            tip_query_buf.clear();
            tip_query_ranges.clear();
            tip_offsets.clear();
            let dummy_tok = neural_lm.bos_id();
            for &b_idx in &active_beams {
                let b_node = &beam_arena[b_idx as usize];
                let b_len = usize::from(b_node.tok_len);
                let q_start = tip_query_buf.len();
                tip_query_buf.extend_from_slice(
                    &beam_tok_arena[b_node.tok_off as usize..b_node.tok_off as usize + b_len],
                );
                tip_query_buf.push(dummy_tok);
                tip_query_ranges.push((q_start, tip_query_buf.len()));
                tip_offsets.push(b_len);
            }
            let tip_refs: Vec<&[u16]> = tip_query_ranges
                .iter()
                .map(|&(s, e)| &tip_query_buf[s..e])
                .collect();
            let _ = kv_cache.score_sequences_from_offsets(
                neural_lm,
                &ctx_toks,
                &tip_refs,
                Some(&tip_offsets),
                |b_slot, tok_pos, tip_dist| {
                    if tok_pos != tip_offsets[b_slot] {
                        return;
                    }
                    let b_idx = active_beams[b_slot];
                    let b_node = beam_arena[b_idx as usize];

                    for &ei in outgoing {
                        let e = &edges[ei];
                        if e.end > target_pos {
                            continue;
                        }
                        let tail_h = ws.suffix_h[e.end];
                        if !tail_h.is_finite() {
                            continue;
                        }
                        let (rs, re) = edge_tok_ranges[ei];
                        let r_len = (re - rs) as usize;
                        if r_len == 0 {
                            continue;
                        }
                        let raw_tok0 = edge_tok_buf[rs as usize];
                        let alt_range = edge_alt_ranges[ei];

                        if r_len == 1 && alt_range.is_none_or(|(as_, ae)| ae - as_ == 1) {
                            let raw_lp = tip_dist[usize::from(raw_tok0)];
                            let (best_lp, use_alt) = if let Some((as_, _)) = alt_range {
                                let alt_lp = tip_dist[usize::from(edge_tok_buf[as_ as usize])];
                                if alt_lp > raw_lp {
                                    (alt_lp, true)
                                } else {
                                    (raw_lp, false)
                                }
                            } else {
                                (raw_lp, false)
                            };
                            single_expansions.push((b_idx, ei, best_lp, use_alt));
                        } else {
                            let mut lp0 = tip_dist[usize::from(raw_tok0)];
                            let mut best_tok0 = raw_tok0;
                            if let Some((as_, _)) = alt_range {
                                let alt_tok0 = edge_tok_buf[as_ as usize];
                                let alt_lp0 = tip_dist[usize::from(alt_tok0)];
                                if alt_lp0 > lp0 {
                                    lp0 = alt_lp0;
                                    best_tok0 = alt_tok0;
                                }
                            }
                            // Pure admissible upper bound (`lp0` alone, `0` optimistic/pessimistic
                            // tail mixing) strictly against completed `target_pos` trajectories.
                            let ub_step = eval_step_with_lm_score(
                                &b_node.prev,
                                e,
                                lp0,
                                lex,
                                memory,
                                mem_cache,
                                cfg,
                            );
                            let best_complete_g = bucket_best_g[target_pos];
                            if !best_complete_g.is_finite()
                                || b_node.g + ub_step.total + TARGET_FRONTIER_PRUNE_GAP
                                    >= best_complete_g
                            {
                                let est_lm =
                                    estimate_multi_word_lm_ln(e, lp0, best_tok0, neural_lm, lex);
                                let est_step = eval_step_with_lm_score(
                                    &b_node.prev,
                                    e,
                                    est_lm,
                                    lex,
                                    memory,
                                    mem_cache,
                                    cfg,
                                );
                                let dict_step = eval_step_with_lm_score(
                                    &b_node.prev,
                                    e,
                                    e.uni_lm_score,
                                    lex,
                                    memory,
                                    mem_cache,
                                    cfg,
                                );
                                multi_cands.push(MultiCand {
                                    beam_slot: b_slot,
                                    edge_idx: ei,
                                    est_f: b_node.g + est_step.total + tail_h,
                                    dict_f: b_node.g + dict_step.total + tail_h,
                                });
                            }
                        }
                    }
                },
            );

            for &(b_idx, ei, best_lp, use_alt) in &single_expansions {
                push_transition(
                    b_idx,
                    ei,
                    best_lp,
                    use_alt,
                    &mut beam_arena,
                    &mut beam_tok_arena,
                    &mut buckets,
                    &mut bucket_best_g,
                );
            }

            if !multi_cands.is_empty() {
                selected_multi.clear();
                if multi_cands.len() <= MULTI_UB_BUDGET {
                    for mc in &multi_cands {
                        selected_multi.push((mc.beam_slot, mc.edge_idx));
                    }
                } else {
                    // 1. Allocate distinct-edge diversity budgets first (`MULTI_UB_BUDGET` distinct
                    //    `edge_idx` by scale-consistent `est_f` + `MULTI_DICT_BUDGET` distinct
                    //    `edge_idx` by `dict_f`) so 4 close homophone beams (`他/它/她`) never
                    //    replicate 2-3 words to starve genuine lexical edges (`睡着`).
                    let mut chosen_edges: Vec<usize> =
                        Vec::with_capacity(MULTI_UB_BUDGET + MULTI_DICT_BUDGET);
                    multi_cands.sort_unstable_by(|a, b| {
                        b.est_f
                            .total_cmp(&a.est_f)
                            .then_with(|| a.beam_slot.cmp(&b.beam_slot))
                            .then_with(|| a.edge_idx.cmp(&b.edge_idx))
                    });
                    for mc in &multi_cands {
                        if !chosen_edges.contains(&mc.edge_idx) {
                            chosen_edges.push(mc.edge_idx);
                            selected_multi.push((mc.beam_slot, mc.edge_idx));
                            if chosen_edges.len() >= MULTI_UB_BUDGET {
                                break;
                            }
                        }
                    }

                    multi_cands.sort_unstable_by(|a, b| {
                        b.dict_f
                            .total_cmp(&a.dict_f)
                            .then_with(|| a.beam_slot.cmp(&b.beam_slot))
                            .then_with(|| a.edge_idx.cmp(&b.edge_idx))
                    });
                    let mut dict_distinct = 0usize;
                    for mc in &multi_cands {
                        if !chosen_edges.contains(&mc.edge_idx) {
                            chosen_edges.push(mc.edge_idx);
                            selected_multi.push((mc.beam_slot, mc.edge_idx));
                            dict_distinct += 1;
                            if dict_distinct >= MULTI_DICT_BUDGET {
                                break;
                            }
                        }
                    }

                    // 2. For the top `MULTI_FORK_TOP_EDGES` distinct edges, also evaluate up to
                    //    `MULTI_RUNNER_UP_BEAMS` close homophone beams within `MULTI_BEAM_FORK_GAP`
                    //    of `buckets[pos][0].g` (e.g. evaluating `"睡着"` after both `"他"` and `"她"`).
                    let top_beam_g = beam_arena[active_beams[0] as usize].g;
                    multi_cands.sort_unstable_by(|a, b| {
                        b.est_f
                            .total_cmp(&a.est_f)
                            .then_with(|| a.beam_slot.cmp(&b.beam_slot))
                            .then_with(|| a.edge_idx.cmp(&b.edge_idx))
                    });
                    for &fork_ei in chosen_edges.iter().take(MULTI_FORK_TOP_EDGES) {
                        let mut extra = 0usize;
                        for mc in &multi_cands {
                            if mc.edge_idx != fork_ei {
                                continue;
                            }
                            let b_g = beam_arena[active_beams[mc.beam_slot] as usize].g;
                            if b_g + MULTI_BEAM_FORK_GAP < top_beam_g {
                                continue;
                            }
                            let pair = (mc.beam_slot, mc.edge_idx);
                            if !selected_multi.contains(&pair) {
                                selected_multi.push(pair);
                                extra += 1;
                                if extra >= MULTI_RUNNER_UP_BEAMS {
                                    break;
                                }
                            }
                        }
                    }
                }

                batch_tok_buf.clear();
                batch_ranges.clear();
                batch_offsets.clear();
                pending_jobs.clear();

                for &(b_slot, ei) in &selected_multi {
                    let b_idx = active_beams[b_slot];
                    let b_node = &beam_arena[b_idx as usize];
                    let b_len = usize::from(b_node.tok_len);
                    let b_toks =
                        &beam_tok_arena[b_node.tok_off as usize..b_node.tok_off as usize + b_len];

                    let (rs, re) = edge_tok_ranges[ei];
                    let raw_q_idx = batch_ranges.len();
                    let q_s = batch_tok_buf.len();
                    batch_tok_buf.extend_from_slice(b_toks);
                    batch_tok_buf.extend_from_slice(&edge_tok_buf[rs as usize..re as usize]);
                    batch_ranges.push((q_s, batch_tok_buf.len()));
                    batch_offsets.push(b_len);

                    let alt_q_idx = if let Some((as_, ae)) = edge_alt_ranges[ei] {
                        let idx = batch_ranges.len();
                        let aq_s = batch_tok_buf.len();
                        batch_tok_buf.extend_from_slice(b_toks);
                        batch_tok_buf.extend_from_slice(&edge_tok_buf[as_ as usize..ae as usize]);
                        batch_ranges.push((aq_s, batch_tok_buf.len()));
                        batch_offsets.push(b_len);
                        Some(idx)
                    } else {
                        None
                    };

                    pending_jobs.push((b_idx, ei, raw_q_idx, alt_q_idx));
                }

                if !batch_ranges.is_empty() {
                    let mut query_scores = vec![0.0f32; batch_ranges.len()];
                    let query_refs: Vec<&[u16]> = batch_ranges
                        .iter()
                        .map(|&(s, e)| &batch_tok_buf[s..e])
                        .collect();
                    let _ = kv_cache.score_sequences_from_offsets(
                        neural_lm,
                        &ctx_toks,
                        &query_refs,
                        Some(&batch_offsets),
                        |si, tok_pos, dist| {
                            let tok = query_refs[si][tok_pos];
                            query_scores[si] += dist[usize::from(tok)];
                        },
                    );

                    for &(b_idx, ei, raw_qi, alt_qi) in &pending_jobs {
                        let raw_ln = query_scores[raw_qi];
                        let (best_ln, use_alt) = if let Some(aqi) = alt_qi {
                            let alt_ln = query_scores[aqi];
                            if alt_ln > raw_ln {
                                (alt_ln, true)
                            } else {
                                (raw_ln, false)
                            }
                        } else {
                            (raw_ln, false)
                        };

                        push_transition(
                            b_idx,
                            ei,
                            best_ln,
                            use_alt,
                            &mut beam_arena,
                            &mut beam_tok_arena,
                            &mut buckets,
                            &mut bucket_best_g,
                        );
                    }
                }
            }
        }

        // 5c. Extract distinct-text full-span trajectories reaching `target_pos` (`suffix_h == 0`).
        let mut final_nodes = std::mem::take(&mut buckets[target_pos]);
        final_nodes.sort_unstable_by(|&ia, &ib| {
            cmp_beam_nodes(&beam_arena[ia as usize], ia, &beam_arena[ib as usize], ib)
        });

        let mut seen_path_texts: FastHashSet<String> = FastHashSet::default();
        for n_idx in final_nodes {
            if ranked_paths.len() >= MAX_RANKED_PATHS {
                break;
            }
            let term = &beam_arena[n_idx as usize];
            let mut edge_indices = Vec::with_capacity(usize::from(term.seg_count));
            let mut steps = Vec::with_capacity(usize::from(term.seg_count));
            let mut cur = n_idx;
            while cur != 0 && cur != NODE_ROOT {
                let nd = &beam_arena[cur as usize];
                edge_indices.push(nd.edge_idx as usize);
                steps.push(nd.step);
                cur = nd.parent;
            }
            edge_indices.reverse();
            steps.reverse();

            let total_bytes: usize = edge_indices.iter().map(|&ei| edges[ei].text.len()).sum();
            let mut text = String::with_capacity(total_bytes);
            for &ei in &edge_indices {
                text.push_str(edges[ei].text);
            }
            if seen_path_texts.insert(text) {
                ranked_paths.push(RankedPath {
                    edge_indices,
                    score: term.g,
                    static_score: term.static_g,
                    steps: Some(steps),
                });
            }
        }
    }

    // 6. Compute exact global monotone tail shifts (`max_truncated < min_evaluated`) over ALL
    //    surviving evaluated `start == 0` candidates (both multi-token pool hits and 1-token
    //    `root_lp` hits), excluding `is_prefix_completion` edges rejected by `mix.rs`'s guard.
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

    let eval_neural_edge = |e: &WordEdge<'a>| -> Option<StepScores> {
        if let Some(n_ln) = lookup_exact_neural_ln(e.text) {
            return Some(eval_step_with_lm_score(
                &init_prev, e, n_ln, lex, memory, mem_cache, cfg,
            ));
        }
        let tok0 = neural_lm.encode_single_token(e.text)?;
        let mut n_ln = root_lp[usize::from(tok0)];
        if let Some(&w_low) = uncased_lemma_by_start0_text.get(e.text)
            && let Some(low_tok) = neural_lm.encode_single_token(w_low)
        {
            n_ln = n_ln.max(root_lp[usize::from(low_tok)]);
        }
        Some(eval_step_with_lm_score(
            &init_prev, e, n_ln, lex, memory, mem_cache, cfg,
        ))
    };

    let mut best_zh_full_score = f32::NEG_INFINITY;
    let mut best_en_exact_score = f32::NEG_INFINITY;
    for_each_surviving_nbest_path(&ranked_paths, edges, cfg, |_rank, path, is_all_zh| {
        if target_pos == eff_len && is_all_zh {
            best_zh_full_score = best_zh_full_score.max(path.score);
        }
    });

    let mut best_full_eval_by_text: FastHashMap<&'a str, (bool, f32, f32)> = FastHashMap::default();
    let mut unscored_full_edges: Vec<(bool, f32, f32)> = Vec::new();
    for e in edges
        .iter()
        .filter(|e| (e.start == 0 || e.start == edge_start0) && e.end == eff_len)
        .chain(supp_full_edges.iter())
    {
        if let Some(step) = eval_neural_edge(e) {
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
            let dict_step = eval_dict_base(e);
            unscored_full_edges.push((e.is_prefix_completion, e.pinyin_penalty, dict_step.total));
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
            .filter(|e| {
                (e.start == 0 || e.start == edge_start0)
                    && e.end < eff_len
                    && e.end <= target_pos
            })
            .chain(supp_prefix_edges.iter())
        {
            let tail = ws.suffix_h[e.end];
            if !tail.is_finite() {
                continue;
            }
            if let Some(step) = eval_neural_edge(e) {
                let rk = step.total + tail;
                best_pref_eval_by_text
                    .entry(e.text)
                    .and_modify(|v| *v = v.max(rk))
                    .or_insert(rk);
            } else {
                let dict_step = eval_dict_base(e);
                max_unscored_pref_rank = max_unscored_pref_rank.max(dict_step.total + tail);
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
            if let Some(step) = eval_neural_edge(e) {
                return step;
            }
            let mut base = eval_dict_base(e);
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
