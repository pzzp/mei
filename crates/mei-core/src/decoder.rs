//! Unified Chinese-English WordLattice builder, Forward Beam Viterbi + Backward A*
//! N-Best sentence decoder, candidate mixer, and causal trace diagnostics.

use crate::dag::{DagConfig, EdgeKind, SyllableDag, MAX_INPUT_LEN};
use crate::dict::{EnDict, ZhDict};
use crate::format::{en_char_to_bit, hash_word, LmBigram};
use crate::lm::StaticLm;
use crate::memory::{Lang, LearnedSegment, UserMemory};
use crate::syllable::{pack_initial_bytes, SyllableId};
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
            nbest_sentences: 2,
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
    pub user_unigram_count: f32,
    pub explicit_en_case: bool,
    pub is_prefix_completion: bool,
    pub from_user_dict: bool,
    pub lm_calibrated: bool,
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

/// Joins segment texts, inserting a single space only at adjacent non-empty segment
/// boundaries that satisfy `needs_zh_en_space` when `auto_space_zh_en` is enabled.
/// Atomic mixed-script lexicon entries (e.g. `B站`, `U盘`, `T恤`, `Go语言`) stay intact.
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
    let mut prev_last: Option<char> = None;
    for seg in segments {
        let s = seg.as_ref();
        if s.is_empty() {
            continue;
        }
        if let (Some(prev), Some(next)) = (prev_last, s.chars().next())
            && needs_zh_en_space(prev, next)
        {
            out.push(' ');
        }
        out.push_str(s);
        prev_last = s.chars().last();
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

    let (nbest_paths, mut top_trace) =
        solve_nbest(eff_input, prev_context, &edges, lex, memory, cfg);
    let mut candidates = mix_candidates(
        raw_input,
        eff_input,
        &dag,
        prev_context,
        &edges,
        &nbest_paths,
        &mut top_trace,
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

/// Applies the authoritative tombstone rule: multi-char words are hidden;
/// single characters are demoted by `-12.0` so they stay reachable via paging.
#[inline]
fn apply_tombstone(text: &str, static_unigram_ln: f32, memory: &UserMemory) -> Option<(u8, f32)> {
    let char_count = text.chars().count();
    let tomb = memory.is_tombstoned(text);
    if tomb && char_count > 1 {
        return None;
    }
    let static_ln = if tomb {
        static_unigram_ln - 12.0
    } else {
        static_unigram_ln
    };
    Some((char_count.min(255) as u8, static_ln))
}

struct LatticeBuilder {
    edges: Vec<WordEdge>,
    dedup: HashMap<(u16, u16, u8, u64), usize>,
}

impl LatticeBuilder {
    fn with_capacity(cap: usize) -> Self {
        Self {
            edges: Vec::with_capacity(cap),
            dedup: HashMap::with_capacity(cap),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        start: usize,
        end: usize,
        text: &str,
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
        let Some((char_count, static_ln)) = apply_tombstone(text, static_unigram_ln, memory) else {
            return;
        };
        let text_hash = hash_word(text);
        let key = (start as u16, end as u16, lang as u8, text_hash);
        let new_rank = memory.adapt_unigram_ln(static_ln, static_ln, user_unigram_count) + pinyin_penalty;

        if let Some(&idx) = self.dedup.get(&key) {
            let old = &mut self.edges[idx];
            let old_rank =
                memory.adapt_unigram_ln(old.static_unigram_ln, old.static_unigram_ln, old.user_unigram_count)
                    + old.pinyin_penalty;
            let merged_from_user = old.from_user_dict || from_user_dict;
            let merged_count = old.user_unigram_count.max(user_unigram_count);
            if new_rank > old_rank {
                let merged_syllables = if syllables.is_empty() && !old.syllables.is_empty() {
                    std::mem::take(&mut old.syllables)
                } else {
                    syllables.to_vec()
                };
                *old = WordEdge {
                    start,
                    end,
                    text: text.to_string(),
                    text_hash,
                    char_count,
                    lang,
                    syllables: merged_syllables,
                    static_unigram_ln: static_ln,
                    lm_id: None,
                    pinyin_penalty,
                    user_unigram_count: merged_count,
                    explicit_en_case,
                    is_prefix_completion,
                    from_user_dict: merged_from_user,
                    lm_calibrated,
                };
            } else {
                old.from_user_dict = merged_from_user;
                old.user_unigram_count = merged_count;
                if old.syllables.is_empty() && !syllables.is_empty() {
                    old.syllables = syllables.to_vec();
                }
            }
        } else {
            let idx = self.edges.len();
            self.dedup.insert(key, idx);
            self.edges.push(WordEdge {
                start,
                end,
                text: text.to_string(),
                text_hash,
                char_count,
                lang,
                syllables: syllables.to_vec(),
                static_unigram_ln: static_ln,
                lm_id: None,
                pinyin_penalty,
                user_unigram_count,
                explicit_en_case,
                is_prefix_completion,
                from_user_dict,
                lm_calibrated,
            });
        }
    }
}

fn build_word_lattice(
    input: &str,
    dag: &SyllableDag,
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> Vec<WordEdge> {
    let len = input.len();
    let mut lattice = LatticeBuilder::with_capacity(len * 12);

    collect_zh_edges(input.as_bytes(), dag, lex, memory, cfg, &mut lattice);
    collect_en_edges(input, lex, memory, cfg, &mut lattice);

    let mut kept_edges = prune_lattice_edges(lattice.edges, len, memory);
    if let Some(lm) = lex.lm {
        for e in &mut kept_edges {
            e.lm_id = lm.word_id(&e.text);
        }
    }
    kept_edges
}

/// Collects Chinese `WordEdge`s from `sys_zh`, `ext_zhs`, jianpin shortcuts, and `UserMemory`.
fn collect_zh_edges(
    bytes: &[u8],
    dag: &SyllableDag,
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
    lattice: &mut LatticeBuilder,
) {
    let len = bytes.len();
    let mut syl_stack: Vec<SyllableId> = Vec::with_capacity(8);
    let mut emit_zh = |start: usize,
                       end: usize,
                       word: &str,
                       syls: &[SyllableId],
                       static_ln: f32,
                       pinyin_pen: f32,
                       precomputed_boost: Option<f32>,
                       from_user: bool,
                       lm_calibrated: bool| {
        let user_count = precomputed_boost.unwrap_or_else(|| {
            if memory.zh_word_count() > 0 && !syls.is_empty() {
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
}

#[inline]
fn en_short_penalty(
    span_len: usize,
    explicit_en_case: bool,
    whole_input: bool,
    user_boost: f32,
    cfg: &DecoderConfig,
) -> f32 {
    if span_len <= 2 && !explicit_en_case && !whole_input && user_boost < 0.5 {
        cfg.short_en_penalty
    } else {
        0.0
    }
}

/// Collects English `WordEdge`s from `EnDict`, `UserMemory`, and explicit OOV spans.
fn collect_en_edges(
    input: &str,
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
    lattice: &mut LatticeBuilder,
) {
    let bytes = input.as_bytes();
    let len = bytes.len();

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
                let explicit_en_case = has_upper || has_non_alpha;

                for (word, base_ln) in en_dict.node_postings(node, 4) {
                    if span_len == 1 && !has_upper && !whole_input {
                        continue;
                    }
                    let user_count = if memory.en_word_count() > 0 {
                        memory.en_unigram_count(word)
                    } else {
                        0.0
                    };
                    let short_pen =
                        en_short_penalty(span_len, explicit_en_case, whole_input, user_count, cfg);
                    lattice.insert(
                        start,
                        end,
                        word,
                        Lang::En,
                        &[],
                        base_ln,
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
                            let uc = if memory.en_word_count() > 0 {
                                memory.en_unigram_count(typed)
                            } else {
                                0.0
                            };
                            lattice.insert(
                                start,
                                end,
                                typed,
                                Lang::En,
                                &[],
                                base_ln - 0.15,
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

                // Prefix completions ONLY at end of input (`end == len`).
                if end == len && (span_len >= 3 || (span_len >= 2 && has_upper)) {
                    for (comp, comp_ln, extra_len) in en_dict.lookup_prefix(&bytes[start..end], 6, 8)
                    {
                        let uc = if memory.en_word_count() > 0 {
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
                            cfg.en_prefix_penalty,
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
        if memory.en_word_count() > 0 {
            let mut max_en_end = start;
            while max_en_end < len && en_char_to_bit(bytes[max_en_end]).is_some() {
                max_en_end += 1;
            }
            let max_scan = (max_en_end - start).min(24);
            let mut has_upper = b0.is_ascii_uppercase();
            let mut has_non_alpha = !b0.is_ascii_alphabetic();
            for span in 2..=max_scan {
                let end = start + span;
                let b = bytes[end - 1];
                if b.is_ascii_uppercase() {
                    has_upper = true;
                } else if !b.is_ascii_lowercase() {
                    has_non_alpha = true;
                }
                let explicit_en_case = has_upper || has_non_alpha;
                let whole_input = start == 0 && end == len;
                let lower = input[start..end].to_ascii_lowercase();
                let base_ln = -9.5 - 0.15 * span.saturating_sub(4) as f32;

                for (uword, uboost) in memory.lookup_en_exact(&lower) {
                    let short_pen =
                        en_short_penalty(span, explicit_en_case, whole_input, uboost, cfg);
                    lattice.insert(
                        start,
                        end,
                        uword,
                        Lang::En,
                        &[],
                        base_ln,
                        short_pen,
                        uboost,
                        explicit_en_case,
                        false,
                        true,
                        false,
                        memory,
                    );
                }
                if end == len && (span >= 3 || (span >= 2 && has_upper)) {
                    for (uword, uboost) in memory.lookup_en_prefix(&lower, 4) {
                        let extra_len = uword.len().saturating_sub(span);
                        let comp_base = -9.5
                            - 0.15 * uword.len().saturating_sub(4) as f32
                            - 0.15 * extra_len as f32;
                        lattice.insert(
                            start,
                            end,
                            uword,
                            Lang::En,
                            &[],
                            comp_base,
                            cfg.en_prefix_penalty,
                            uboost,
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
            for end in (start + 1)..=max_end {
                let span_len = end - start;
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
        let is_anchor =
            bytes[i].is_ascii_digit() || matches!(bytes[i], b'+' | b'#' | b'-' | b'_');
        if is_anchor {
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

/// Prunes redundant low-scoring edges per `(start, end, lang)` span before LM ID lookup.
fn prune_lattice_edges(edges: Vec<WordEdge>, len: usize, memory: &UserMemory) -> Vec<WordEdge> {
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
                let sa = memory.adapt_unigram_ln(
                    edges[a].static_unigram_ln,
                    edges[a].static_unigram_ln,
                    edges[a].user_unigram_count,
                ) + edges[a].pinyin_penalty;
                let sb = memory.adapt_unigram_ln(
                    edges[b].static_unigram_ln,
                    edges[b].static_unigram_ln,
                    edges[b].user_unigram_count,
                ) + edges[b].pinyin_penalty;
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
    F: FnMut(usize, usize, &str, &[SyllableId], f32, f32, Option<f32>, bool, bool),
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
            let can_recurse = !is_tail_prefix && depth == 0;

            if depth == 0
                && !is_tail_prefix
                && next_pos < dag.len
                && !matches!(bytes[next_pos], b'a' | b'e' | b'i' | b'o' | b'u' | b'v')
            {
                // Mid-sentence single-initial jianpin followed by a consonant or separator
                // (e.g. `w` in `haowguanxi` -> `毫+无+关系`, `w` in `wxhn` -> `我+喜欢+你`):
                // keep only the top-4 highest-scoring single chars on the stack (zero heap churn),
                // skipping normal syllable onsets before vowels (`h` in `hao`, `g` in `guo`).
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
                            calibrated,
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
    F: FnMut(usize, usize, &str, &[SyllableId], f32, f32, Option<f32>, bool, bool),
{
    let len = bytes.len();
    let sys_calibrated = lex.sys_zh.is_lm_calibrated();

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
            if memory.zh_word_count() > 0 {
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
    F: FnMut(usize, usize, &str, &[SyllableId], f32, f32, Option<f32>, bool, bool),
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
    edge_idx: Option<usize>,
    lm_id: Option<u32>,
    bg_id: Option<u32>,
    lang: Option<Lang>,
    explicit_en: bool,
    best_g: f32,
}

#[derive(Clone)]
struct DpState {
    edge_idx: Option<usize>,
    word_hash: u64,
    lm_id: Option<u32>,
    bg_id: Option<u32>,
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
fn log_add_exp(a: f32, b: f32) -> f32 {
    let hi = a.max(b);
    let lo = a.min(b);
    hi + (lo - hi).exp().ln_1p()
}

#[inline]
fn is_explicit_en_text(text: &str, lang: Lang) -> bool {
    lang == Lang::En && text.bytes().any(|b| !b.is_ascii_lowercase())
}

#[derive(Clone, Copy)]
struct PrevContext<'a> {
    text: &'a str,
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
}

impl<'a> PrevContext<'a> {
    fn from_word(
        text: &'a str,
        lm_id: Option<u32>,
        bg_id: Option<u32>,
        lang: Option<Lang>,
        explicit_en: bool,
        lm: Option<&'a StaticLm>,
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
            text,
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
        }
    }

    fn from_opt(prev_context: Option<(&'a str, Lang)>, lm: Option<&'a StaticLm>) -> Self {
        match prev_context {
            Some((w, l)) => Self::from_word(
                w,
                lm.and_then(|m| m.word_id(w)),
                None,
                Some(l),
                is_explicit_en_text(w, l),
                lm,
            ),
            None => Self::from_word("", None, None, None, false, None),
        }
    }
}

/// Single authoritative scoring function shared by Forward Viterbi, causal trace,
/// and single-edge / supplemental candidate ranking.
///
/// Returns `(scores, next_bg_id)` where `next_bg_id` is the 2-gram index `(prev, curr)`
/// for 3-gram conditioning on the next step (only populated when `lm` has trigrams).
#[inline]
fn eval_step_scores(
    prev: &PrevContext<'_>,
    has_user_bigrams: bool,
    e: &WordEdge,
    lm: Option<&StaticLm>,
    memory: &UserMemory,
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

            let tri_hit = match (prev.bg_id, e.lm_id) {
                (Some(bid), Some(c)) => {
                    StaticLm::trigram_in_slice(prev.tri_keys, prev.tri_probs, bid, c)
                }
                _ => None,
            };

            if let Some(tri_ln) = tri_hit {
                let c = e.lm_id.expect("trigram hit implies e.lm_id is Some");
                let lm_u = lm.unigram_ln(c);
                let down_diff = (e.static_unigram_ln - lm_u).min(0.0);
                let reading_adj = if e.lm_calibrated || e.char_count == 1 {
                    down_diff
                } else {
                    0.35 * down_diff
                };
                (tri_ln, lm_u, reading_adj)
            } else if let Some((_, bg_ln)) = matched_bg {
                let c = e.lm_id.expect("bigram hit implies e.lm_id is Some");
                let lm_u = lm.unigram_ln(c);
                let down_diff = (e.static_unigram_ln - lm_u).min(0.0);
                let reading_adj = if e.lm_calibrated || e.char_count == 1 {
                    down_diff
                } else {
                    0.35 * down_diff
                };
                (prev.bg_backoff + bg_ln, lm_u, reading_adj)
            } else {
                // Probabilistic mixture `P_mix = 0.85 * P_lm + 0.15 * P_dict` in natural-log
                // space (`logaddexp`), applied identically to `Some(c)` and `None` (`lm.unk_ln()`).
                // For LM-calibrated dictionaries (`static_unigram_ln = lm_u + ln P(reading|word)`),
                // `down_diff` is the exact conditional reading log-prob for both 1-char and
                // multi-char polyphones (`的/di`, `大夫/da'fu`, `成都/cheng'dou`).
                let lm_u = match e.lm_id {
                    Some(c) => lm.unigram_ln(c),
                    None => lm.unk_ln(),
                };
                let bo = prev.bg_backoff + prev.backoff;
                if e.lm_id.is_some() && (e.char_count == 1 || e.lm_calibrated) {
                    let down_diff = (e.static_unigram_ln - lm_u).min(0.0);
                    (bo + lm_u, lm_u, down_diff)
                } else {
                    const LN_LM_WEIGHT: f32 = -0.162_518_93; // ln(0.85)
                    const LN_DICT_WEIGHT: f32 = -1.897_12;   // ln(0.15)
                    let mix_u = log_add_exp(lm_u + LN_LM_WEIGHT, e.static_unigram_ln + LN_DICT_WEIGHT);
                    let oov_len_adj = if e.lm_id.is_none() && !e.from_user_dict && e.char_count >= 3
                    {
                        -1.2 * (e.char_count as f32 - 2.0)
                    } else {
                        0.0
                    };
                    (bo + mix_u + oov_len_adj, mix_u, 0.0)
                }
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
    let prev_word = if has_user_bigrams { prev.text } else { "" };
    let (user_unigram, user_bigram) = memory.adapt_transition_ln(
        lm_score,
        static_uni_ln,
        e.user_unigram_count,
        prev_word,
        &e.text,
    );

    let total = lm_score
        + reading_adj
        + e.pinyin_penalty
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
    let init_ctx = PrevContext::from_opt(prev_context, lex.lm);
    let init_hash = if init_ctx.text.is_empty() {
        0
    } else {
        hash_word(init_ctx.text)
    };
    layers[0].push(DpState {
        edge_idx: None,
        word_hash: init_hash,
        lm_id: init_ctx.lm_id,
        bg_id: None,
        lang: init_ctx.lang,
        explicit_en: init_ctx.explicit_en,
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
                bg_id: s.bg_id,
                lang: s.lang,
                explicit_en: s.explicit_en,
                best_g: s.best_g,
            });
        }

        for (prev_idx, st) in cur_states.iter().enumerate() {
            let prev_text = match st.edge_idx {
                Some(ei) => edges[ei].text.as_str(),
                None => init_ctx.text,
            };
            let step_ctx = PrevContext::from_word(
                prev_text,
                st.lm_id,
                st.bg_id,
                st.lang,
                st.explicit_en,
                lex.lm,
            );
            for &edge_idx in outgoing {
                let e = &edges[edge_idx];
                let (step, next_bg_id) =
                    eval_step_scores(&step_ctx, has_user_bigrams, e, lex.lm, memory, cfg);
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
                        && s.bg_id == next_bg_id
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
                        bg_id: next_bg_id,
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
        Some(best) => build_path_trace(init_ctx, best, edges, lex, memory, cfg),
        None => Vec::new(),
    };

    (paths, top_trace)
}

fn build_path_trace(
    init_ctx: PrevContext<'_>,
    path: &DecodedPath,
    edges: &[WordEdge],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> Vec<TraceStep> {
    let mut out = Vec::with_capacity(path.edge_indices.len());
    let mut ctx = init_ctx;
    let has_user_bigrams = memory.bigram_count() > 0;

    for &ei in &path.edge_indices {
        let e = &edges[ei];
        let (s, next_bg_id) = eval_step_scores(&ctx, has_user_bigrams, e, lex.lm, memory, cfg);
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
        ctx = PrevContext::from_word(
            &e.text,
            e.lm_id,
            next_bg_id,
            Some(e.lang),
            e.explicit_en_case,
            lex.lm,
        );
    }
    out
}

#[inline]
fn single_edge_kind(e: &WordEdge, full_span: bool) -> CandidateKind {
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
fn candidate_from_edge(e: &WordEdge, full_span: bool, score: f32) -> Candidate {
    Candidate {
        text: e.text.clone(),
        consumed_bytes: e.end,
        segments: vec![LearnedSegment {
            word: e.text.clone(),
            lang: e.lang,
            syllables: e.syllables.clone(),
        }],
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
fn collect_exact_zh_edges(
    start: usize,
    end: usize,
    syllables: &[SyllableId],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> Vec<WordEdge> {
    let mut builder = LatticeBuilder::with_capacity(cfg.pagination_posting_limit);
    let mut emit = |word: &str,
                    static_ln: f32,
                    precomputed_boost: Option<f32>,
                    from_user: bool,
                    lm_calibrated: bool| {
        let user_count = precomputed_boost.unwrap_or_else(|| {
            if memory.zh_word_count() > 0 {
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
    if memory.zh_word_count() > 0 {
        for (word, count) in memory.lookup_zh_exact(syllables) {
            emit(word, -14.5, Some(count), true, false);
        }
    }

    let mut edges = builder.edges;
    if let Some(lm) = lex.lm {
        for e in &mut edges {
            e.lm_id = lm.word_id(&e.text);
        }
    }
    edges
}

/// Computes exact unigram-level backward suffix best scores `h[pos]` from every
/// reachable byte position `pos` to `target_pos` over the built lattice edges.
///
/// Used to rank partial prefixes (`0..end`) in the same full-input probability space
/// (`prefix_score + h[end]`), naturally demoting dead-end syllable splits (e.g.
/// `zhiji | edazi...` or `woxi | huanzhe...`) without ad-hoc heuristics.
fn compute_backward_suffix_scores(
    bytes: &[u8],
    target_pos: usize,
    edges: &[WordEdge],
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> Vec<f32> {
    let mut h = vec![f32::NEG_INFINITY; target_pos + 1];
    h[target_pos] = 0.0;
    if target_pos == 0 {
        return h;
    }

    let mut by_start: Vec<Vec<usize>> = vec![Vec::new(); target_pos + 1];
    for (idx, e) in edges.iter().enumerate() {
        if e.start < target_pos && e.end <= target_pos {
            by_start[e.start].push(idx);
        }
    }

    let empty_ctx = PrevContext::from_opt(None, lex.lm);
    for pos in (0..target_pos).rev() {
        if bytes[pos] == b'\'' {
            h[pos] = h[pos + 1];
            continue;
        }
        let mut best = f32::NEG_INFINITY;
        for &ei in &by_start[pos] {
            let e = &edges[ei];
            let tail = h[e.end];
            if tail.is_finite() {
                let cand =
                    eval_step_scores(&empty_ctx, false, e, lex.lm, memory, cfg).0.total + tail;
                if cand > best {
                    best = cand;
                }
            }
        }
        h[pos] = best;
    }
    h
}

#[inline]
fn edge_units(e: &WordEdge) -> usize {
    if e.lang == Lang::En {
        2
    } else {
        e.char_count as usize
    }
}

/// Mixes N-Best sentences, full-span exact words (with full pagination beyond
/// `node_posting_limit`), start-anchored prefix words, full-pagination single
/// characters, and raw ASCII using the same unified scoring model.
#[allow(clippy::too_many_arguments)]
fn mix_candidates(
    raw_input: &str,
    eff_input: &str,
    dag: &SyllableDag,
    prev_context: Option<(&str, Lang)>,
    edges: &[WordEdge],
    nbest: &[DecodedPath],
    top_trace: &mut Vec<TraceStep>,
    lex: &Lexicon<'_>,
    memory: &UserMemory,
    cfg: &DecoderConfig,
) -> Vec<Candidate> {
    let eff_len = eff_input.len();
    let mut out: Vec<Candidate> = Vec::with_capacity(48);
    let mut seen: HashSet<String> = HashSet::new();

    let init_ctx = PrevContext::from_opt(prev_context, lex.lm);
    let has_user_bigrams = memory.bigram_count() > 0;

    let eval_single_edge = |e: &WordEdge| -> StepScores {
        eval_step_scores(&init_ctx, has_user_bigrams, e, lex.lm, memory, cfg).0
    };
    let score_single_edge = |e: &WordEdge| -> f32 { eval_single_edge(e).total };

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
        let kind = if path.edge_indices.len() == 1 {
            single_edge_kind(&edges[path.edge_indices[0]], consumed == eff_len)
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
        let mut push_cand = |c: Candidate| -> bool {
            if seen.insert(c.text.clone()) {
                out.push(c);
                true
            } else {
                false
            }
        };

        let best_sentence_score = nbest.first().map(|p| p.score).unwrap_or(f32::NEG_INFINITY);
        let target_pos = nbest
            .first()
            .and_then(|p| p.edge_indices.last())
            .map_or(0, |&i| edges[i].end);

        // Capture longest cohesive multi-word prefix (2..k segments, <= 4 units, stopping
        // before any weak transition `< -7.5`) from `nbest[0]` before `top_trace` can be
        // replaced by a supplemental full-span word.
        let cohesive_prefix: Option<Candidate> = nbest.first().and_then(|path| {
            if path.edge_indices.len() < 3 || top_trace.len() != path.edge_indices.len() {
                return None;
            }
            let mut units = edge_units(&edges[path.edge_indices[0]]);
            let mut score = top_trace[0].step_total;
            let mut prefix_len = 1usize;
            for m in 1..path.edge_indices.len() - 1 {
                let next_units = units + edge_units(&edges[path.edge_indices[m]]);
                if next_units > 4 || top_trace[m].step_total < -7.5 {
                    break;
                }
                units = next_units;
                score += top_trace[m].step_total;
                prefix_len = m + 1;
            }
            if prefix_len < 2 {
                return None;
            }
            let slice = &path.edge_indices[..prefix_len];
            let texts: Vec<&str> = slice.iter().map(|&i| edges[i].text.as_str()).collect();
            let consumed = edges[*slice.last().unwrap()].end;
            let last_lang = edges[*slice.last().unwrap()].lang;
            let segments = slice
                .iter()
                .map(|&i| LearnedSegment {
                    word: edges[i].text.clone(),
                    lang: edges[i].lang,
                    syllables: edges[i].syllables.clone(),
                })
                .collect();
            Some(Candidate {
                text: format_segments_text(&texts, cfg.auto_space_zh_en),
                consumed_bytes: consumed,
                segments,
                last_lang,
                score,
                kind: CandidateKind::PrefixWord,
            })
        });

        // 1 & 2. Always keep top-1 full-span sentence; only keep a 2nd multi-word full
        //        sentence when it is both close to top-1 (`<= 2.2`) AND has high absolute
        //        per-unit probability (`>= -4.2 / unit`, or short `<= 3` units). Low-prob
        //        long alternatives (e.g. `直接大字体验输入法`) are truncated so clean
        //        prefix candidates surface immediately for incremental word selection.
        let mut top_full: Vec<Candidate> = Vec::with_capacity(32);
        for (rank, path) in nbest.iter().enumerate() {
            if rank > 0 {
                if best_sentence_score - path.score > 2.2 {
                    break;
                }
                if path.edge_indices.len() >= 2 {
                    let units: usize = path
                        .edge_indices
                        .iter()
                        .map(|&i| edge_units(&edges[i]))
                        .sum();
                    if units > 3 && path.score / (units as f32) < -4.2 {
                        continue;
                    }
                }
            }
            top_full.push(build_path_candidate(path));
        }

        for e in edges.iter().filter(|e| e.start == 0 && e.end == eff_len) {
            top_full.push(candidate_from_edge(e, true, score_single_edge(e)));
        }

        let mut best_supp_trace: Option<(f32, TraceStep)> = None;
        for syls in collect_exact_full_segmentations(eff_input.as_bytes(), dag, 4) {
            for e in collect_exact_zh_edges(0, eff_len, &syls, lex, memory, cfg) {
                let s = eval_single_edge(&e);
                if s.total > best_sentence_score
                    && best_supp_trace
                        .as_ref()
                        .is_none_or(|(best_s, _)| s.total > *best_s)
                {
                    best_supp_trace = Some((
                        s.total,
                        TraceStep {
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
                        },
                    ));
                }
                top_full.push(candidate_from_edge(&e, true, s.total));
            }
        }
        if let Some((_, step)) = best_supp_trace {
            *top_trace = vec![step];
        }

        top_full.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.segments.len().cmp(&b.segments.len()))
        });

        for c in top_full {
            push_cand(c);
        }

        // 4. Unified partial prefixes (`consumed < eff_len`): cohesive multi-word prefix
        //    (when top-1 starts with a tight phrase like `我喜欢` / `苍茫的`), start-anchored
        //    lattice words/chars, and full pagination postings for the longest exact first
        //    syllable — all ranked in one full-input probability space `score + h[end]`.
        if target_pos > 0 {
            let h = compute_backward_suffix_scores(
                eff_input.as_bytes(),
                target_pos,
                edges,
                lex,
                memory,
                cfg,
            );
            let mut prefixes: Vec<(f32, Candidate)> = Vec::with_capacity(96);

            if let Some(cp) = cohesive_prefix
                && cp.consumed_bytes <= target_pos
                && cp.consumed_bytes < eff_len
                && h[cp.consumed_bytes].is_finite()
            {
                let rank = cp.score + h[cp.consumed_bytes];
                prefixes.push((rank, cp));
            }

            for e in edges
                .iter()
                .filter(|e| e.start == 0 && e.end < eff_len && e.end <= target_pos)
            {
                let tail = h[e.end];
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
                if span < eff_len && span <= target_pos && h[span].is_finite() {
                    let tail = h[span];
                    let syls = [first_edge.range.lo];
                    for e in collect_exact_zh_edges(0, span, &syls, lex, memory, cfg) {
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
    if seen.insert(raw_cand.text.clone()) {
        if !has_full_match {
            out.insert(0, raw_cand);
        } else {
            out.push(raw_cand);
        }
    }

    out
}
