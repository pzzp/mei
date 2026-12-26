//! Unified Chinese-English WordLattice builder, Forward Beam Viterbi + Backward A*
//! N-Best sentence decoder, candidate mixer, and causal trace diagnostics.

use crate::dag::{DagConfig, EdgeKind, SyllableDag, MAX_INPUT_LEN};
use crate::dict::{EnDict, ZhDict};
use crate::format::{en_char_to_bit, hash_word};
use crate::lm::StaticLm;
use crate::memory::{Lang, LearnedSegment, UserMemory};
use crate::syllable::{lookup_exact, pack_initial_bytes, SyllableId};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::time::Instant;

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
    /// Penalty for English tail prefix completions.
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
    /// Whether to insert a space at `CJK <-> ASCII alphanumeric` boundaries on display/commit.
    pub auto_space_zh_en: bool,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            dag: DagConfig::default(),
            beam_width: 12,
            nbest_sentences: 6,
            code_switch_penalty: -2.2,
            short_en_penalty: -3.8,
            en_prefix_penalty: -0.9,
            word_insertion_penalty: 0.0,
            ext_dict_bias: 0.0,
            jianpin_shortcut_penalty: -2.8,
            node_posting_limit: 8,
            pagination_posting_limit: 80,
            auto_space_zh_en: true,
        }
    }
}

/// One candidate word edge in the unified `WordLattice`.
#[derive(Debug, Clone)]
pub struct WordEdge {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub text_hash: u64,
    pub char_count: u8,
    pub lang: Lang,
    pub syllables: Vec<SyllableId>,
    pub static_unigram_ln: f32,
    pub lm_id: Option<u32>,
    pub pinyin_penalty: f32,
    pub user_unigram_boost: f32,
    pub explicit_en_case: bool,
    pub is_prefix_completion: bool,
    pub from_user_dict: bool,
}

/// A decoded candidate ready for display and selection.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// Display & commit text (with optional ZH-EN auto-spacing applied).
    pub text: String,
    /// Byte offset in the current remaining input consumed by selecting this candidate.
    pub consumed_bytes: usize,
    /// Underlying word segments (used for partial commit context and user learning).
    pub segments: Vec<LearnedSegment>,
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
}

#[inline]
pub fn is_cjk(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

/// Single authoritative boundary rule for ZH <-> EN automatic spacing.
#[inline]
pub fn needs_zh_en_space(prev: char, next: char) -> bool {
    (is_cjk(prev) && next.is_ascii_alphanumeric())
        || (prev.is_ascii_alphanumeric() && is_cjk(next))
        || (matches!(prev, '+' | '#') && is_cjk(next))
}

/// Joins segment texts and applies `needs_zh_en_space` when `auto_space_zh_en` is enabled.
pub fn format_segments_text<S: AsRef<str>>(segments: &[S], auto_space_zh_en: bool) -> String {
    let total_len: usize = segments.iter().map(|s| s.as_ref().len()).sum();
    if !auto_space_zh_en {
        let mut raw = String::with_capacity(total_len);
        for s in segments {
            raw.push_str(s.as_ref());
        }
        return raw;
    }
    let mut out = String::with_capacity(total_len + 4);
    let mut prev: Option<char> = None;
    for s in segments {
        for ch in s.as_ref().chars() {
            if let Some(p) = prev
                && needs_zh_en_space(p, ch)
            {
                out.push(' ');
            }
            out.push(ch);
            prev = Some(ch);
        }
    }
    out
}

/// Decodes `input` given optional `prev_context` (from a prior partial commit or sentence)
/// and returns ranked candidates plus timing and causal trace.
pub fn decode(
    input: &str,
    prev_context: Option<(&str, Lang)>,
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
                last_lang: Lang::En,
                score: -20.0,
                kind: CandidateKind::RawAscii,
            }],
            elapsed_us: t0.elapsed().as_micros() as u64,
            lattice_edges: 0,
            top_trace: Vec::new(),
        };
    }

    let dag = SyllableDag::build(eff_input, &cfg.dag);
    let edges = build_word_lattice(eff_input, &dag, lex, memory, cfg);
    let lattice_edges = edges.len();

    let (nbest_paths, top_trace) = solve_nbest(eff_input, prev_context, &edges, lex, memory, cfg);
    let mut candidates = mix_candidates(
        raw_input,
        eff_input,
        prev_context,
        &edges,
        &nbest_paths,
        lex,
        memory,
        cfg,
    );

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

fn build_word_lattice(
    input: &str,
    dag: &SyllableDag,
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> Vec<WordEdge> {
    let bytes = input.as_bytes();
    let len = bytes.len();

    let mut edges: Vec<WordEdge> = Vec::with_capacity(len * 12);
    let mut dedup: HashMap<(u16, u16, u8, u64), usize> = HashMap::with_capacity(len * 12);

    #[allow(clippy::too_many_arguments)]
    let mut insert_edge = |start: usize,
                           end: usize,
                           text: &str,
                           lang: Lang,
                           syllables: &[SyllableId],
                           static_unigram_ln: f32,
                           pinyin_penalty: f32,
                           user_unigram_boost: f32,
                           explicit_en_case: bool,
                           is_prefix_completion: bool,
                           from_user_dict: bool| {
        let char_count = text.chars().count();
        let tomb = memory.is_tombstoned(text);
        if tomb && char_count > 1 {
            return;
        }
        let static_ln = if tomb {
            static_unigram_ln - 12.0
        } else {
            static_unigram_ln
        };
        let text_hash = hash_word(text);
        let key = (start as u16, end as u16, lang as u8, text_hash);
        let new_rank = static_ln + pinyin_penalty + user_unigram_boost;

        if let Some(&idx) = dedup.get(&key) {
            let old = &edges[idx];
            let old_rank = old.static_unigram_ln + old.pinyin_penalty + old.user_unigram_boost;
            if new_rank > old_rank {
                edges[idx] = WordEdge {
                    start,
                    end,
                    text: text.to_string(),
                    text_hash,
                    char_count: char_count.min(255) as u8,
                    lang,
                    syllables: syllables.to_vec(),
                    static_unigram_ln: static_ln,
                    lm_id: None,
                    pinyin_penalty,
                    user_unigram_boost,
                    explicit_en_case,
                    is_prefix_completion,
                    from_user_dict: from_user_dict || old.from_user_dict,
                };
            }
        } else {
            let idx = edges.len();
            dedup.insert(key, idx);
            edges.push(WordEdge {
                start,
                end,
                text: text.to_string(),
                text_hash,
                char_count: char_count.min(255) as u8,
                lang,
                syllables: syllables.to_vec(),
                static_unigram_ln: static_ln,
                lm_id: None,
                pinyin_penalty,
                user_unigram_boost,
                explicit_en_case,
                is_prefix_completion,
                from_user_dict,
            });
        }
    };

    // --- 1. Chinese Trie walks over SyllableDag (sys_zh + ext_zhs + UserMemory) ---
    let mut syl_stack: Vec<SyllableId> = Vec::with_capacity(8);
    let mut emit_zh = |start: usize,
                       end: usize,
                       word: &str,
                       syls: &[SyllableId],
                       static_ln: f32,
                       pinyin_pen: f32,
                       precomputed_boost: Option<f32>,
                       from_user: bool| {
        let user_boost = precomputed_boost.unwrap_or_else(|| {
            if memory.zh_word_count() > 0 && !syls.is_empty() {
                memory.zh_unigram_boost(syls, word)
            } else {
                0.0
            }
        });
        insert_edge(
            start,
            end,
            word,
            Lang::Zh,
            syls,
            static_ln,
            pinyin_pen,
            user_boost,
            false,
            false,
            from_user,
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
            &mut syl_stack,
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
                &mut syl_stack,
                cfg.node_posting_limit.min(6),
                &mut emit_zh,
            );
        }

        collect_jianpin_shortcuts(bytes, start, lex, memory, cfg, &mut emit_zh);

        if memory.zh_word_count() > 0 {
            walk_user_zh_exact(bytes, dag, start, start, 0.0, &mut syl_stack, memory, &mut emit_zh);
        }
    }

    // --- 2. English Dictionary + UserMemory + Explicit OOV English ---
    for start in 0..len {
        let b0 = bytes[start];
        if en_char_to_bit(b0).is_none() {
            continue;
        }
        // Only suppress lowercase suffixes immediately inside a TitleCase word (e.g. `"ust"`
        // inside `"Rust"`), while allowing English tokens right after digits (`win11python`)
        // or all-caps acronyms (`APIbug`, `AIrust`).
        let inside_title_word = start > 0
            && b0.is_ascii_lowercase()
            && bytes[start - 1].is_ascii_uppercase()
            && (start < 2 || !bytes[start - 2].is_ascii_uppercase());
        if inside_title_word {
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

                for (word, base_ln) in en_dict.node_postings(node, 4) {
                    if span_len == 1 && !has_upper && !whole_input {
                        continue;
                    }
                    let user_boost = if memory.en_word_count() > 0 {
                        memory.en_unigram_boost(word)
                    } else {
                        0.0
                    };
                    let short_pen =
                        if span_len <= 2 && !has_upper && !whole_input && user_boost < 0.5 {
                            cfg.short_en_penalty
                        } else {
                            0.0
                        };
                    insert_edge(
                        start,
                        end,
                        word,
                        Lang::En,
                        &[],
                        base_ln,
                        short_pen,
                        user_boost,
                        has_upper || has_non_alpha,
                        false,
                        false,
                    );

                    if has_upper {
                        let typed = &input[start..end];
                        if typed != word {
                            let ub = if memory.en_word_count() > 0 {
                                memory.en_unigram_boost(typed)
                            } else {
                                0.0
                            };
                            insert_edge(
                                start,
                                end,
                                typed,
                                Lang::En,
                                &[],
                                base_ln - 0.15,
                                0.0,
                                ub,
                                true,
                                false,
                                false,
                            );
                        }
                    }
                }

                // Prefix completions ONLY at end of input (`end == len`).
                if end == len && (span_len >= 3 || (span_len >= 2 && has_upper)) {
                    for (comp, comp_ln) in en_dict.lookup_prefix(&bytes[start..end], 6, 8) {
                        let ub = if memory.en_word_count() > 0 {
                            memory.en_unigram_boost(comp)
                        } else {
                            0.0
                        };
                        insert_edge(
                            start,
                            end,
                            comp,
                            Lang::En,
                            &[],
                            comp_ln,
                            cfg.en_prefix_penalty,
                            ub,
                            has_upper || has_non_alpha,
                            true,
                            false,
                        );
                    }
                }
            }
        }

        // 2b. UserMemory English exact matches & tail prefix completions.
        if memory.en_word_count() > 0 {
            let mut max_en_end = start;
            while max_en_end < len && en_char_to_bit(bytes[max_en_end]).is_some() {
                max_en_end += 1;
            }
            let max_scan = (max_en_end - start).min(24);
            for span in 2..=max_scan {
                let end = start + span;
                let slice = &input[start..end];
                let lower = slice.to_ascii_lowercase();
                let has_upper = slice.bytes().any(|b| b.is_ascii_uppercase());
                for (uword, uboost) in memory.lookup_en_exact(&lower) {
                    insert_edge(
                        start,
                        end,
                        uword,
                        Lang::En,
                        &[],
                        -9.0,
                        0.0,
                        uboost,
                        has_upper,
                        false,
                        true,
                    );
                }
                if end == len && span >= 3 {
                    for (uword, uboost) in memory.lookup_en_prefix(&lower, 4) {
                        insert_edge(
                            start,
                            end,
                            uword,
                            Lang::En,
                            &[],
                            -9.5,
                            cfg.en_prefix_penalty,
                            uboost,
                            has_upper,
                            true,
                            true,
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
                let ub = memory.en_unigram_boost(text);
                insert_edge(start, all_upper_end, text, Lang::En, &[], base, 0.0, ub, true, false, false);
            }

            let mut max_end = start + 1;
            while max_end < len
                && max_end - start < 24
                && (bytes[max_end].is_ascii_alphanumeric()
                    || matches!(bytes[max_end], b'+' | b'#' | b'_' | b'-' | b'.'))
            {
                max_end += 1;
            }
            for end in (start + 1)..=max_end {
                let span_len = end - start;
                if end == max_end || span_len <= 12 {
                    let text = &input[start..end];
                    let base = -4.5 - 1.65 * span_len as f32;
                    let ub = memory.en_unigram_boost(text);
                    insert_edge(start, end, text, Lang::En, &[], base, 0.0, ub, true, false, false);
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
            let ub = memory.en_unigram_boost(text);
            insert_edge(start, end, text, Lang::En, &[], -8.5, 0.0, ub, true, false, false);
        }
    }

    // 2d. Digit/symbol-anchored tech tokens embedded in lowercase input (`win11`, `c++`, `utf-8`).
    {
        let mut i = 0usize;
        while i < len {
            let is_anchor = bytes[i].is_ascii_digit()
                || matches!(bytes[i], b'+' | b'#' | b'-' | b'_');
            if is_anchor {
                let anchor_start = i;
                while i < len
                    && (bytes[i].is_ascii_digit()
                        || matches!(bytes[i], b'+' | b'#' | b'-' | b'_'))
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
                        continue;
                    }
                    let prefix_bytes = &bytes[tok_start..anchor_start];
                    let prefix_in_en = lex
                        .en
                        .is_some_and(|en| en.lookup_exact(prefix_bytes, 1).next().is_some());
                    let text = &input[tok_start..anchor_end];
                    let base = if prefix_in_en {
                        -8.0
                    } else {
                        -6.5 - 1.8 * back as f32
                    };
                    let ub = memory.en_unigram_boost(text);
                    insert_edge(tok_start, anchor_end, text, Lang::En, &[], base, 0.0, ub, true, false, false);
                }
            } else {
                i += 1;
            }
        }
    }

    // Prune redundant low-scoring edges per `(start, end, lang)` span before LM ID lookup.
    let mut by_span: HashMap<(usize, usize, u8), Vec<usize>> = HashMap::with_capacity(len * 4);
    for (idx, e) in edges.iter().enumerate() {
        by_span
            .entry((e.start, e.end, e.lang as u8))
            .or_default()
            .push(idx);
    }
    let mut keep = vec![false; edges.len()];
    for ((start, end, _), mut idxs) in by_span {
        let cap = if start == 0 && end == len {
            16
        } else if start == 0 {
            10
        } else {
            6
        };
        if idxs.len() > cap {
            idxs.sort_by(|&a, &b| {
                let sa =
                    edges[a].static_unigram_ln + edges[a].pinyin_penalty + edges[a].user_unigram_boost;
                let sb =
                    edges[b].static_unigram_ln + edges[b].pinyin_penalty + edges[b].user_unigram_boost;
                sb.total_cmp(&sa)
            });
            idxs.truncate(cap);
        }
        for idx in idxs {
            keep[idx] = true;
        }
    }
    let mut kept_edges = Vec::with_capacity(edges.len());
    for (e, k) in edges.into_iter().zip(keep) {
        if k {
            kept_edges.push(e);
        }
    }

    if let Some(lm) = lex.lm {
        for e in &mut kept_edges {
            e.lm_id = lm.word_id(&e.text);
        }
    }

    kept_edges
}

#[allow(clippy::too_many_arguments)]
fn walk_zh_dict<F>(
    dict: &ZhDict,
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
    F: FnMut(usize, usize, &str, &[SyllableId], f32, f32, Option<f32>, bool),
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
                emit(word_start, next_pos, word, syl_stack, ln_p + layer_bias, next_pen, None, false);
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
            let can_recurse = !is_tail_prefix && depth == 0;
            let emit_here = is_tail_prefix || depth > 0;

            for rel in 0..count {
                let child = base + rel;
                let syl = dict.node_syllable(child);
                syl_stack.push(syl);
                if emit_here {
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
                        );
                    }
                }
                if can_recurse {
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
                }
                syl_stack.pop();
            }
        }
    }
}

/// Collects multi-character pure initial-letter jianpin candidates (`2..=8` initials).
fn collect_jianpin_shortcuts<F>(
    bytes: &[u8],
    start: usize,
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
    emit: &mut F,
) where
    F: FnMut(usize, usize, &str, &[SyllableId], f32, f32, Option<f32>, bool),
{
    let len = bytes.len();

    let emit_seq = |initials: &[u8], ends: &[usize], n: usize, emit: &mut F| {
        for k in 2..=n {
            let Some(key) = pack_initial_bytes(&initials[..k]) else {
                continue;
            };
            let end = ends[k - 1];
            let pen = cfg.jianpin_shortcut_penalty - 0.35 * (k as f32 - 2.0);
            for (word, ln_p) in lex.sys_zh.lookup_initials(key, 6) {
                emit(start, end, word, &[], ln_p, pen, Some(0.0), false);
            }
            for ext in lex.ext_zhs {
                for (word, ln_p) in ext.lookup_initials(key, 4) {
                    emit(start, end, word, &[], ln_p + cfg.ext_dict_bias, pen, Some(0.0), false);
                }
            }
            if memory.zh_word_count() > 0 {
                for (word, syls, boost) in memory.lookup_zh_initials(key) {
                    emit(start, end, word, syls, -9.0, pen + 0.3, Some(boost), true);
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
            && (cur + 2 == len || !matches!(bytes[cur + 2], b'a' | b'e' | b'i' | b'o' | b'u'))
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
fn walk_user_zh_exact<F>(
    bytes: &[u8],
    dag: &SyllableDag,
    word_start: usize,
    pos: usize,
    acc_penalty: f32,
    syl_stack: &mut Vec<SyllableId>,
    memory: &UserMemory,
    emit: &mut F,
) where
    F: FnMut(usize, usize, &str, &[SyllableId], f32, f32, Option<f32>, bool),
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
            for (word, boost) in memory.lookup_zh_exact(syl_stack) {
                emit(word_start, next_pos, word, syl_stack, -9.5, next_pen, Some(boost), true);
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
    edge_idx: Option<usize>,
    lm_id: Option<u32>,
    lang: Option<Lang>,
    explicit_en: bool,
    best_g: f32,
}

#[derive(Clone)]
struct DpState {
    edge_idx: Option<usize>,
    word_hash: u64,
    lm_id: Option<u32>,
    lang: Option<Lang>,
    explicit_en: bool,
    best_g: f32,
    incoming: Vec<IncomingArc>,
}

#[derive(Clone)]
struct DecodedPath {
    edge_indices: Vec<usize>,
    score: f32,
}

struct AStarNode {
    f_score: f32,
    g_back: f32,
    pos: usize,
    state_idx: usize,
    rev_edges: Vec<usize>,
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

#[inline]
fn is_explicit_en_text(text: &str, lang: Lang) -> bool {
    lang == Lang::En && text.bytes().any(|b| !b.is_ascii_lowercase())
}

/// Single authoritative scoring function shared by Forward Viterbi, causal trace,
/// and single-edge candidate ranking.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_step_scores(
    prev_text: &str,
    prev_lm_id: Option<u32>,
    prev_backoff: f32,
    bg_keys: &[u64],
    bg_probs: &[i16],
    prev_lang: Option<Lang>,
    prev_explicit_en: bool,
    has_user_bigrams: bool,
    e: &WordEdge,
    lm: Option<&StaticLm>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> StepScores {
    let (lm_score, reading_adj) = match (e.lang, lm) {
        (Lang::Zh, Some(lm)) => {
            if let (Some(p), Some(c)) = (prev_lm_id, e.lm_id)
                && let Some(bg) = StaticLm::bigram_in_slice(bg_keys, bg_probs, p, c)
            {
                let adj = (e.static_unigram_ln - lm.unigram_ln(c)).min(0.0);
                (bg, adj)
            } else {
                match e.lm_id {
                    Some(c) => {
                        let lm_u = lm.unigram_ln(c);
                        if e.char_count >= 2 {
                            let eff_u = 0.65 * lm_u + 0.35 * e.static_unigram_ln;
                            (prev_backoff + eff_u, 0.0)
                        } else {
                            let adj = (e.static_unigram_ln - lm_u).min(0.0);
                            (prev_backoff + lm_u, adj)
                        }
                    }
                    None => {
                        // Continuous length decay for OOV static phrases (no discontinuity cliff),
                        // exempting user-learned compounds so newly created phrases rank cleanly.
                        let oov_len_adj = if !e.from_user_dict && e.char_count >= 3 {
                            -1.2 * (e.char_count as f32 - 2.0)
                        } else {
                            0.0
                        };
                        (prev_backoff + e.static_unigram_ln + oov_len_adj, 0.0)
                    }
                }
            }
        }
        (Lang::En, Some(_)) => {
            let trans = match (prev_lm_id, e.lm_id) {
                (Some(p), Some(c)) => StaticLm::bigram_in_slice(bg_keys, bg_probs, p, c)
                    .map_or(e.static_unigram_ln, |bg| bg.max(e.static_unigram_ln)),
                _ => e.static_unigram_ln,
            };
            (trans, 0.0)
        }
        (_, None) => (e.static_unigram_ln, 0.0),
    };

    let switch_penalty = match prev_lang {
        Some(pl) if pl != e.lang => {
            if e.explicit_en_case || prev_explicit_en {
                -0.2
            } else {
                cfg.code_switch_penalty
            }
        }
        _ => 0.0,
    };

    let user_bigram = if has_user_bigrams && !prev_text.is_empty() {
        memory.bigram_boost(prev_text, &e.text)
    } else {
        0.0
    };

    let total = lm_score
        + reading_adj
        + e.pinyin_penalty
        + switch_penalty
        + cfg.word_insertion_penalty
        + e.user_unigram_boost
        + user_bigram;

    StepScores {
        lm_score,
        reading_adj,
        pinyin_penalty: e.pinyin_penalty,
        switch_penalty,
        word_penalty: cfg.word_insertion_penalty,
        user_unigram: e.user_unigram_boost,
        user_bigram,
        total,
    }
}

fn solve_nbest(
    input: &str,
    prev_context: Option<(&str, Lang)>,
    edges: &[WordEdge],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> (Vec<DecodedPath>, Vec<TraceStep>) {
    let bytes = input.as_bytes();
    let len = bytes.len();

    let mut edges_by_start: Vec<Vec<usize>> = vec![Vec::new(); len + 1];
    for (idx, e) in edges.iter().enumerate() {
        if e.start <= len {
            edges_by_start[e.start].push(idx);
        }
    }

    let mut layers: Vec<Vec<DpState>> = vec![Vec::new(); len + 1];
    let (init_text, init_hash, init_lm_id, init_lang, init_explicit_en) = match prev_context {
        Some((w, l)) => (
            w,
            hash_word(w),
            lex.lm.and_then(|lm| lm.word_id(w)),
            Some(l),
            is_explicit_en_text(w, l),
        ),
        None => ("", 0, None, None, false),
    };
    layers[0].push(DpState {
        edge_idx: None,
        word_hash: init_hash,
        lm_id: init_lm_id,
        lang: init_lang,
        explicit_en: init_explicit_en,
        best_g: 0.0,
        incoming: Vec::new(),
    });

    let mut cur_states: Vec<LayerStateSnap> = Vec::with_capacity(cfg.beam_width);
    let has_user_bigrams = memory.bigram_count() > 0;

    for pos in 0..len {
        if layers[pos].is_empty() {
            continue;
        }
        if layers[pos].len() > cfg.beam_width {
            layers[pos].sort_by(|a, b| b.best_g.total_cmp(&a.best_g));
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
                edge_idx: s.edge_idx,
                lm_id: s.lm_id,
                lang: s.lang,
                explicit_en: s.explicit_en,
                best_g: s.best_g,
            });
        }

        for (prev_idx, st) in cur_states.iter().enumerate() {
            let prev_text = match st.edge_idx {
                Some(ei) => edges[ei].text.as_str(),
                None => init_text,
            };
            let (bg_keys, bg_probs, prev_backoff) = match (lex.lm, st.lm_id) {
                (Some(lm), Some(pid)) => {
                    let (ks, ps) = lm.bigram_slice(pid);
                    (ks, ps, lm.backoff_ln(pid))
                }
                _ => (&[][..], &[][..], 0.0),
            };
            for &edge_idx in outgoing {
                let e = &edges[edge_idx];
                let step = eval_step_scores(
                    prev_text,
                    st.lm_id,
                    prev_backoff,
                    bg_keys,
                    bg_probs,
                    st.lang,
                    st.explicit_en,
                    has_user_bigrams,
                    e,
                    lex.lm,
                    memory,
                    cfg,
                );
                let cand_g = st.best_g + step.total;
                let dst = &mut layers[e.end];
                let arc = IncomingArc {
                    prev_pos: pos as u16,
                    prev_state: prev_idx as u16,
                    edge_idx: edge_idx as u32,
                    step_score: step.total,
                };

                if let Some(existing) = dst.iter_mut().find(|s| {
                    s.word_hash == e.text_hash
                        && s.lang == Some(e.lang)
                        && s.explicit_en == e.explicit_en_case
                }) {
                    if cand_g > existing.best_g {
                        existing.best_g = cand_g;
                        existing.edge_idx = Some(edge_idx);
                    }
                    existing.incoming.push(arc);
                } else {
                    dst.push(DpState {
                        edge_idx: Some(edge_idx),
                        word_hash: e.text_hash,
                        lm_id: e.lm_id,
                        lang: Some(e.lang),
                        explicit_en: e.explicit_en_case,
                        best_g: cand_g,
                        incoming: vec![arc],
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
        return (Vec::new(), Vec::new());
    }
    if layers[target_pos].len() > cfg.beam_width {
        layers[target_pos].sort_by(|a, b| b.best_g.total_cmp(&a.best_g));
        layers[target_pos].truncate(cfg.beam_width);
    }

    let mut heap = BinaryHeap::new();
    for (s_idx, state) in layers[target_pos].iter().enumerate() {
        heap.push(AStarNode {
            f_score: state.best_g,
            g_back: 0.0,
            pos: target_pos,
            state_idx: s_idx,
            rev_edges: Vec::new(),
        });
    }

    let mut paths: Vec<DecodedPath> = Vec::new();
    let mut seen_texts: HashSet<String> = HashSet::new();
    let mut expansions = 0usize;

    while let Some(node) = heap.pop() {
        if paths.len() >= cfg.nbest_sentences || expansions >= 256 {
            break;
        }
        expansions += 1;

        if node.pos == 0 {
            let mut edge_indices = node.rev_edges;
            edge_indices.reverse();
            let text: String = edge_indices
                .iter()
                .map(|&idx| edges[idx].text.as_str())
                .collect();
            if seen_texts.insert(text) {
                paths.push(DecodedPath {
                    edge_indices,
                    score: node.g_back,
                });
            }
            continue;
        }

        let state = &layers[node.pos][node.state_idx];
        let mut arcs: Vec<IncomingArc> = state.incoming.clone();
        arcs.sort_by(|a, b| {
            let fa = layers[a.prev_pos as usize][a.prev_state as usize].best_g + a.step_score;
            let fb = layers[b.prev_pos as usize][b.prev_state as usize].best_g + b.step_score;
            fb.total_cmp(&fa)
        });
        for arc in arcs.into_iter().take(6) {
            let prev_best_g = layers[arc.prev_pos as usize][arc.prev_state as usize].best_g;
            let next_g_back = node.g_back + arc.step_score;
            let mut rev_edges = node.rev_edges.clone();
            rev_edges.push(arc.edge_idx as usize);
            heap.push(AStarNode {
                f_score: next_g_back + prev_best_g,
                g_back: next_g_back,
                pos: arc.prev_pos as usize,
                state_idx: arc.prev_state as usize,
                rev_edges,
            });
        }
    }

    let top_trace = match paths.first() {
        Some(best) => build_path_trace(
            init_text,
            init_lm_id,
            init_lang,
            init_explicit_en,
            best,
            edges,
            lex,
            memory,
            cfg,
        ),
        None => Vec::new(),
    };

    (paths, top_trace)
}

#[allow(clippy::too_many_arguments)]
fn build_path_trace(
    init_text: &str,
    init_lm_id: Option<u32>,
    init_lang: Option<Lang>,
    init_explicit_en: bool,
    path: &DecodedPath,
    edges: &[WordEdge],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> Vec<TraceStep> {
    let mut out = Vec::with_capacity(path.edge_indices.len());
    let mut prev_text = init_text;
    let mut prev_lm_id = init_lm_id;
    let mut prev_lang = init_lang;
    let mut prev_explicit_en = init_explicit_en;
    let has_user_bigrams = memory.bigram_count() > 0;

    for &ei in &path.edge_indices {
        let e = &edges[ei];
        let (bg_keys, bg_probs, prev_backoff) = match (lex.lm, prev_lm_id) {
            (Some(lm), Some(pid)) => {
                let (ks, ps) = lm.bigram_slice(pid);
                (ks, ps, lm.backoff_ln(pid))
            }
            _ => (&[][..], &[][..], 0.0),
        };
        let s = eval_step_scores(
            prev_text,
            prev_lm_id,
            prev_backoff,
            bg_keys,
            bg_probs,
            prev_lang,
            prev_explicit_en,
            has_user_bigrams,
            e,
            lex.lm,
            memory,
            cfg,
        );
        out.push(TraceStep {
            start: e.start,
            end: e.end,
            text: e.text.clone(),
            lang: e.lang,
            lm_score: s.lm_score,
            reading_adj: s.reading_adj,
            pinyin_penalty: s.pinyin_penalty,
            switch_penalty: s.switch_penalty,
            word_penalty: s.word_penalty,
            user_unigram: s.user_unigram,
            user_bigram: s.user_bigram,
            step_total: s.total,
        });
        prev_text = &e.text;
        prev_lm_id = e.lm_id;
        prev_lang = Some(e.lang);
        prev_explicit_en = e.explicit_en_case;
    }
    out
}

/// Mixes N-Best sentences, full-span exact words, start-anchored prefix words,
/// full-pagination single characters, and raw ASCII using the same unified scoring model.
#[allow(clippy::too_many_arguments)]
fn mix_candidates(
    raw_input: &str,
    eff_input: &str,
    prev_context: Option<(&str, Lang)>,
    edges: &[WordEdge],
    nbest: &[DecodedPath],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> Vec<Candidate> {
    let eff_len = eff_input.len();
    let mut out: Vec<Candidate> = Vec::with_capacity(48);
    let mut seen: HashSet<(String, usize)> = HashSet::new();

    // Context parameters for unified single-edge scoring (`eval_step_scores`).
    let (init_text, init_lm_id, init_lang, init_explicit_en) = match prev_context {
        Some((w, l)) => (
            w,
            lex.lm.and_then(|lm| lm.word_id(w)),
            Some(l),
            is_explicit_en_text(w, l),
        ),
        None => ("", None, None, false),
    };
    let (init_bg_keys, init_bg_probs, init_backoff) = match (lex.lm, init_lm_id) {
        (Some(lm), Some(pid)) => {
            let (ks, ps) = lm.bigram_slice(pid);
            (ks, ps, lm.backoff_ln(pid))
        }
        _ => (&[][..], &[][..], 0.0),
    };
    let has_user_bigrams = memory.bigram_count() > 0;

    let score_single_edge = |e: &WordEdge| -> f32 {
        eval_step_scores(
            init_text,
            init_lm_id,
            init_backoff,
            init_bg_keys,
            init_bg_probs,
            init_lang,
            init_explicit_en,
            has_user_bigrams,
            e,
            lex.lm,
            memory,
            cfg,
        )
        .total
    };

    let build_path_candidate = |path: &DecodedPath| -> Candidate {
        let texts: Vec<&str> = path
            .edge_indices
            .iter()
            .map(|&i| edges[i].text.as_str())
            .collect();
        let text = format_segments_text(&texts, cfg.auto_space_zh_en);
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
                word: edges[i].text.clone(),
                lang: edges[i].lang,
                syllables: edges[i].syllables.clone(),
            })
            .collect();
        let kind = if path.edge_indices.len() == 1 && consumed == eff_len {
            if edges[path.edge_indices[0]].is_prefix_completion {
                CandidateKind::PrefixWord
            } else {
                CandidateKind::ExactWord
            }
        } else {
            CandidateKind::Sentence
        };
        Candidate {
            text,
            consumed_bytes: consumed,
            segments,
            last_lang,
            score: path.score,
            kind,
        }
    };

    {
        let mut push_cand = |c: Candidate| {
            if seen.insert((c.text.clone(), c.consumed_bytes)) {
                out.push(c);
            }
        };

        let best_sentence_score = nbest.first().map(|p| p.score).unwrap_or(f32::NEG_INFINITY);

        // 1. Top-1 (and close runner-ups) full sentences from A*.
        let mut emitted_nbest = 0usize;
        for (rank, path) in nbest.iter().enumerate() {
            if rank > 0 && best_sentence_score - path.score > 2.2 {
                break;
            }
            if rank >= 3 {
                break;
            }
            push_cand(build_path_candidate(path));
            emitted_nbest = rank + 1;
        }

        // 2. Full-span single edges (`start == 0 && end == eff_len`), ranked by unified score.
        let mut full_words: Vec<(&WordEdge, f32)> = edges
            .iter()
            .filter(|e| e.start == 0 && e.end == eff_len)
            .map(|e| (e, score_single_edge(e)))
            .collect();
        full_words.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (e, score) in full_words.into_iter().take(16) {
            let text = format_segments_text(&[e.text.as_str()], cfg.auto_space_zh_en);
            let kind = if e.is_prefix_completion {
                CandidateKind::PrefixWord
            } else if e.lang == Lang::Zh && e.char_count == 1 {
                CandidateKind::SingleChar
            } else {
                CandidateKind::ExactWord
            };
            push_cand(Candidate {
                text,
                consumed_bytes: e.end,
                segments: vec![LearnedSegment {
                    word: e.text.clone(),
                    lang: e.lang,
                    syllables: e.syllables.clone(),
                }],
                last_lang: e.lang,
                score,
                kind,
            });
        }

        // 3. Remaining A* sentences for diversity.
        for path in nbest.iter().skip(emitted_nbest) {
            push_cand(build_path_candidate(path));
        }

        // 4. Start-anchored prefix multi-char words (`start == 0 && end < eff_len`).
        let mut prefix_words: Vec<(&WordEdge, f32)> = edges
            .iter()
            .filter(|e| e.start == 0 && e.end < eff_len && e.char_count > 1)
            .map(|e| (e, score_single_edge(e)))
            .collect();
        prefix_words.sort_by(|a, b| {
            let ka = a.0.end as f32 * 1.4 + a.1;
            let kb = b.0.end as f32 * 1.4 + b.1;
            kb.total_cmp(&ka)
        });
        for (e, score) in prefix_words.into_iter().take(12) {
            let text = format_segments_text(&[e.text.as_str()], cfg.auto_space_zh_en);
            push_cand(Candidate {
                text,
                consumed_bytes: e.end,
                segments: vec![LearnedSegment {
                    word: e.text.clone(),
                    lang: e.lang,
                    syllables: e.syllables.clone(),
                }],
                last_lang: e.lang,
                score,
                kind: CandidateKind::PrefixWord,
            });
        }

        // 5. Start-anchored single characters + supplemental pagination postings directly from
        //    `sys_zh`/`ext_zhs` (keeps Viterbi lattice small while ensuring all homophones on
        //    single syllables like `yi`/`shi`/`zhi` remain reachable via paging).
        let mut single_chars: Vec<(&WordEdge, f32)> = edges
            .iter()
            .filter(|e| e.start == 0 && e.lang == Lang::Zh && e.char_count == 1)
            .map(|e| (e, score_single_edge(e)))
            .collect();
        single_chars.sort_by(|a, b| {
            let ka = a.0.end as f32 * 1.8 + a.1;
            let kb = b.0.end as f32 * 1.8 + b.1;
            kb.total_cmp(&ka)
        });
        for (e, score) in single_chars.into_iter().take(20) {
            push_cand(Candidate {
                text: e.text.clone(),
                consumed_bytes: e.end,
                segments: vec![LearnedSegment {
                    word: e.text.clone(),
                    lang: Lang::Zh,
                    syllables: e.syllables.clone(),
                }],
                last_lang: Lang::Zh,
                score,
                kind: CandidateKind::SingleChar,
            });
        }

        // Supplement extra homophones for the longest exact syllable at `start == 0`
        // (or exact full syllable when `eff_input` is a single syllable).
        let bytes = eff_input.as_bytes();
        let max_syl = eff_len.min(6);
        let mut best_syl: Option<(usize, SyllableId)> = None;
        for span in (1..=max_syl).rev() {
            if bytes[..span].iter().all(|b| b.is_ascii_lowercase())
                && let Some(id) = lookup_exact(&eff_input[..span])
            {
                best_syl = Some((span, id));
                break;
            }
        }
        if let Some((span, syl_id)) = best_syl {
            let syls = [syl_id];
            let dicts = std::iter::once(lex.sys_zh).chain(lex.ext_zhs.iter());
            let mut extra: Vec<(&str, f32)> = Vec::new();
            for (d_idx, dict) in dicts.enumerate() {
                let lim = if d_idx == 0 {
                    cfg.pagination_posting_limit
                } else {
                    16
                };
                for (w, ln_p) in dict.lookup_exact(&syls, lim) {
                    if memory.is_tombstoned(w) {
                        continue;
                    }
                    let boost = if memory.zh_word_count() > 0 {
                        memory.zh_unigram_boost(&syls, w)
                    } else {
                        0.0
                    };
                    extra.push((w, ln_p + boost));
                }
            }
            extra.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (w, score) in extra {
                push_cand(Candidate {
                    text: w.to_string(),
                    consumed_bytes: span,
                    segments: vec![LearnedSegment {
                        word: w.to_string(),
                        lang: Lang::Zh,
                        syllables: vec![syl_id],
                    }],
                    last_lang: Lang::Zh,
                    score,
                    kind: CandidateKind::SingleChar,
                });
            }
        }
    }

    // 6. Raw ASCII fallback candidate.
    let has_full_match = out.iter().any(|c| c.consumed_bytes == eff_len);
    let raw_cand = Candidate {
        text: raw_input.to_string(),
        consumed_bytes: raw_input.len(),
        segments: vec![LearnedSegment {
            word: raw_input.to_string(),
            lang: Lang::En,
            syllables: Vec::new(),
        }],
        last_lang: Lang::En,
        score: -20.0,
        kind: CandidateKind::RawAscii,
    };
    if seen.insert((raw_cand.text.clone(), raw_cand.consumed_bytes)) {
        if !has_full_match {
            out.insert(0, raw_cand);
        } else {
            out.push(raw_cand);
        }
    }

    out
}
