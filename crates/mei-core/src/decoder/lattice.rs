//! Unified Chinese-English word lattice construction, deduplication, and pruning.

use super::search::eval_unigram_components;
use super::{
    DecoderConfig, DedupMap, Lexicon, LmBackend, SmallSyls, WordEdge, USER_OOV_PRIOR_LN,
};
use crate::dag::{EdgeKind, SyllableDag};
use crate::dict::ZhDict;
use crate::format::{en_char_to_bit, hash_word};
use crate::lm::StaticLm;
use crate::memory::{Lang, MemoryEvalCache, UserMemory};
use crate::syllable::{pack_initial_bytes, SyllableId};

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

pub(super) struct LatticeBuilder<'a, 'd> {
    pub(super) edges: Vec<WordEdge<'a>>,
    /// Maps `(start, end, lang, text_hash)` -> `(edge_index, has_static_dict_source)`.
    dedup: &'d mut DedupMap,
}

impl<'a, 'd> LatticeBuilder<'a, 'd> {
    pub(super) fn with_dedup(cap: usize, dedup: &'d mut DedupMap) -> Self {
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
    pub(super) fn insert(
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
    sys_zh: &ZhDict,
    memory: &UserMemory,
    mem_cache: &MemoryEvalCache,
    cfg: &DecoderConfig,
) {
    for e in edges {
        if let Some(lm) = lm {
            e.lm_id = lm.word_id_by_hash(e.text_hash);
        }
        let (uni_lm_score, uni_static_ln, uni_reading_adj) =
            eval_unigram_components(e, lm, sys_zh);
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
pub(super) fn build_word_lattice<'a>(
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

    let is_neural = cfg.lm_backend == LmBackend::Neural && lex.neural_lm.is_some();
    let active_lm = if is_neural { None } else { lex.lm };
    finalize_edges(
        &mut lattice.edges,
        active_lm,
        lex.sys_zh,
        memory,
        mem_cache,
        cfg,
    );
    prune_lattice_edges(lattice.edges, len, is_neural, prune_order, prune_keep)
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
    let sys_posting_limit = if cfg.lm_backend == LmBackend::Neural && lex.neural_lm.is_some() {
        cfg.node_posting_limit.max(16)
    } else {
        cfg.node_posting_limit
    };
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
            sys_posting_limit,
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
                        base_ln,
                        short_pen + case_pen,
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
                                base_ln,
                                typed_pen,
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
                // Same OOV prior floor as UserMemory Chinese entries so a single
                // learned OOV English token never overrides frequent Chinese words unless
                // strongly supported by context or repeated usage.
                let base_ln = USER_OOV_PRIOR_LN - 0.15 * span.saturating_sub(4) as f32;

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
                        let comp_base = USER_OOV_PRIOR_LN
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
    is_neural: bool,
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
        let cap = if is_neural || (first_e.start == 0 && first_e.end == len) {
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
                    emit(
                        start,
                        end,
                        word,
                        syls,
                        USER_OOV_PRIOR_LN,
                        pen + 0.3,
                        Some(count),
                        true,
                        false,
                    );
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
                    USER_OOV_PRIOR_LN,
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

/// `[start..end]` across `sys_zh`, `ext_zhs`, and `UserMemory` using the exact same
/// tombstone and dedup rules as `build_word_lattice`, ready for `eval_step_scores`.
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_exact_zh_edges<'a>(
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
            emit(word, USER_OOV_PRIOR_LN, Some(count), true, false);
        }
    }

    let mut edges = builder.edges;
    let active_lm = if cfg.lm_backend == LmBackend::Neural && lex.neural_lm.is_some() {
        None
    } else {
        lex.lm
    };
    finalize_edges(&mut edges, active_lm, lex.sys_zh, memory, mem_cache, cfg);
    edges
}
