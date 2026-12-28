//! Weighted Syllable DAG for full-pinyin segmentation, jianpin, fuzzy pinyin,
//! prefix completion, and conservative typo repair.

use crate::syllable::{
    fuzzy_equivalents, lookup_exact, lookup_prefix_range, FuzzyFlags, SyllableId, SyllableRange,
};

/// Maximum input byte length decoded by the engine (guards worst-case latency).
pub const MAX_INPUT_LEN: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
    Exact,
    Prefix,
    Jianpin,
    Fuzzy,
    Typo,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyllableEdge {
    pub start: u16,
    pub end: u16,
    pub range: SyllableRange,
    pub kind: EdgeKind,
    pub penalty: f32,
}

#[derive(Debug, Clone)]
pub struct DagConfig {
    pub fuzzy: FuzzyFlags,
    pub enable_typo_repair: bool,
    pub prefix_penalty: f32,
    pub jianpin_1_penalty: f32,
    pub jianpin_2_penalty: f32,
    pub fuzzy_penalty: f32,
    pub typo_swap_penalty: f32,
    pub typo_dup_penalty: f32,
}

impl Default for DagConfig {
    fn default() -> Self {
        Self {
            fuzzy: FuzzyFlags::NONE,
            enable_typo_repair: true,
            prefix_penalty: -0.35,
            jianpin_1_penalty: -2.4,
            jianpin_2_penalty: -1.5,
            fuzzy_penalty: -0.75,
            typo_swap_penalty: -3.4,
            typo_dup_penalty: -3.2,
        }
    }
}

/// Directed acyclic graph over byte offsets `0..=len` of an input buffer.
pub struct SyllableDag {
    pub len: usize,
    /// `edges_from[pos]` holds all outgoing `SyllableEdge`s starting at byte offset `pos`.
    pub edges_from: Vec<Vec<SyllableEdge>>,
}

impl SyllableDag {
    pub fn build(input: &str, cfg: &DagConfig) -> Self {
        let mut dag = Self {
            len: 0,
            edges_from: Vec::new(),
        };
        dag.rebuild(input, cfg);
        dag
    }

    /// Rebuilds the DAG in place, reusing existing `Vec` allocations across keystrokes.
    pub fn rebuild(&mut self, input: &str, cfg: &DagConfig) {
        let len = input.floor_char_boundary(MAX_INPUT_LEN);
        let bytes = &input.as_bytes()[..len];
        self.len = len;
        if self.edges_from.len() < len + 1 {
            self.edges_from.resize_with(len + 1, Vec::new);
        }
        for slot in &mut self.edges_from[..=len] {
            slot.clear();
        }
        // Marks the final `'g'` offset of any exact `-ng` syllable so Step 3 never
        // slices that coda `'g'` into a bogus jianpin (e.g. `cangmang` -> `can+g`).
        let mut ng_coda_positions = [false; MAX_INPUT_LEN];

        for start in 0..len {
            let b0 = bytes[start];
            // Uppercase letters, digits, symbols, and apostrophes never start a Chinese syllable.
            if !b0.is_ascii_lowercase() {
                continue;
            }

            // Compute contiguous lowercase run starting at `start` (max 7 bytes for typo dup).
            let mut run_end = start;
            while run_end < len && run_end - start < 7 && bytes[run_end].is_ascii_lowercase() {
                run_end += 1;
            }
            let max_span = run_end - start;
            let out = &mut self.edges_from[start];

            // 1. Exact full-pinyin syllables (lengths 1..=6) + Fuzzy equivalents.
            let mut exact_flags = [false; 8];
            let mut fuzzy_buf = [SyllableId::ROOT; 8];
            for span in 1..=max_span.min(6) {
                let s = std::str::from_utf8(&bytes[start..start + span]).expect("ascii");
                if let Some(id) = lookup_exact(s) {
                    exact_flags[span] = true;
                    if s.ends_with("ng") {
                        ng_coda_positions[start + span - 1] = true;
                    }
                    out.push(SyllableEdge {
                        start: start as u16,
                        end: (start + span) as u16,
                        range: SyllableRange::single(id),
                        kind: EdgeKind::Exact,
                        penalty: 0.0,
                    });
                    if !cfg.fuzzy.is_empty() {
                        let n = fuzzy_equivalents(id, cfg.fuzzy, &mut fuzzy_buf);
                        for &fid in &fuzzy_buf[..n] {
                            out.push(SyllableEdge {
                                start: start as u16,
                                end: (start + span) as u16,
                                range: SyllableRange::single(fid),
                                kind: EdgeKind::Fuzzy,
                                penalty: cfg.fuzzy_penalty,
                            });
                        }
                    }
                }
            }

            // 2. Trailing incomplete prefix at end of input (e.g. "zhon" in "zhong" or "g" in "zhongg").
            let tail_span = len - start;
            let mut has_tail_prefix_ge2 = false;
            if tail_span <= 5 && tail_span == max_span && !exact_flags[tail_span] {
                let s = std::str::from_utf8(&bytes[start..len]).expect("ascii");
                if let Some(range) = lookup_prefix_range(s) {
                    has_tail_prefix_ge2 = tail_span >= 2;
                    let pen = if tail_span == 1 && len > 1 {
                        cfg.prefix_penalty - 1.30
                    } else {
                        cfg.prefix_penalty
                    };
                    out.push(SyllableEdge {
                        start: start as u16,
                        end: len as u16,
                        range,
                        kind: EdgeKind::Prefix,
                        penalty: pen,
                    });
                }
            }

            // 3. Consonant initial jianpin (1-letter consonant or 2-letter zh/ch/sh).
            // Authoritative jianpin legality boundary: never slice an onset off a valid full
            // syllable (`d` in `da`), a length >= 2 trailing prefix (`z` in `zhon`, `g` in
            // `zhonggo`), or the coda `'g'` of a preceding `-ng` syllable (`g` in `cangmang` /
            // `bangmang`); and never emit before `i`/`u`/`v` which cannot begin a syllable.
            if !exact_flags[1..=max_span.min(6)].iter().any(|&f| f)
                && !has_tail_prefix_ge2
                && !ng_coda_positions[start]
            {
                if start + 1 < len && !matches!(bytes[start + 1], b'i' | b'u' | b'v') {
                    let s1 = std::str::from_utf8(&bytes[start..start + 1]).expect("ascii");
                    if let Some(range) = lookup_prefix_range(s1) {
                        out.push(SyllableEdge {
                            start: start as u16,
                            end: (start + 1) as u16,
                            range,
                            kind: EdgeKind::Jianpin,
                            penalty: cfg.jianpin_1_penalty,
                        });
                    }
                }
                if max_span >= 2
                    && start + 2 < len
                    && !matches!(bytes[start + 2], b'i' | b'u' | b'v')
                {
                    let s2 = &bytes[start..start + 2];
                    if matches!(s2, b"zh" | b"ch" | b"sh") {
                        let s2_str = std::str::from_utf8(s2).expect("ascii");
                        if let Some(range) = lookup_prefix_range(s2_str) {
                            out.push(SyllableEdge {
                                start: start as u16,
                                end: (start + 2) as u16,
                                range,
                                kind: EdgeKind::Jianpin,
                                penalty: cfg.jianpin_2_penalty,
                            });
                        }
                    }
                }
            }

            // 4. Conservative typo repair (only on spans that are NOT valid exact syllables).
            if cfg.enable_typo_repair {
                // 4a. Adjacent transposition (len 3..=6): e.g. "zhogn"->"zhong", "shiu"->"shui", "hoa"->"hao".
                let mut tmp = [0u8; 7];
                for span in 3..=max_span.min(6) {
                    if exact_flags[span] {
                        continue;
                    }
                    let slice = &bytes[start..start + span];
                    let mut emitted = [SyllableId::ROOT; 4];
                    let mut n_emitted = 0usize;
                    for k in 0..span - 1 {
                        if slice[k] == slice[k + 1] {
                            continue;
                        }
                        tmp[..span].copy_from_slice(slice);
                        tmp.swap(k, k + 1);
                        let cand = std::str::from_utf8(&tmp[..span]).expect("ascii");
                        if let Some(id) = lookup_exact(cand)
                            && !emitted[..n_emitted].contains(&id)
                            && n_emitted < emitted.len()
                        {
                            emitted[n_emitted] = id;
                            n_emitted += 1;
                            out.push(SyllableEdge {
                                start: start as u16,
                                end: (start + span) as u16,
                                range: SyllableRange::single(id),
                                kind: EdgeKind::Typo,
                                penalty: cfg.typo_swap_penalty,
                            });
                        }
                    }
                }

                // 4b. Double-pressed letter (len 3..=7): e.g. "zhongg"->"zhong", "shii"->"shi".
                for span in 3..=max_span.min(7) {
                    if span <= 6 && exact_flags[span] {
                        continue;
                    }
                    let slice = &bytes[start..start + span];
                    let mut emitted = [SyllableId::ROOT; 4];
                    let mut n_emitted = 0usize;
                    for k in 0..span - 1 {
                        if slice[k] != slice[k + 1] {
                            continue;
                        }
                        tmp[..k].copy_from_slice(&slice[..k]);
                        tmp[k..span - 1].copy_from_slice(&slice[k + 1..span]);
                        let cand = std::str::from_utf8(&tmp[..span - 1]).expect("ascii");
                        if let Some(id) = lookup_exact(cand)
                            && !emitted[..n_emitted].contains(&id)
                            && n_emitted < emitted.len()
                        {
                            emitted[n_emitted] = id;
                            n_emitted += 1;
                            out.push(SyllableEdge {
                                start: start as u16,
                                end: (start + span) as u16,
                                range: SyllableRange::single(id),
                                kind: EdgeKind::Typo,
                                penalty: cfg.typo_dup_penalty,
                            });
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_and_separator_segmentation() {
        let dag = SyllableDag::build("xi'an", &DagConfig::default());
        assert!(dag.edges_from[0]
            .iter()
            .any(|e| e.end == 2 && e.kind == EdgeKind::Exact && e.range.lo.as_str() == "xi"));
        assert!(!dag.edges_from[0].iter().any(|e| e.end >= 4));
        assert!(dag.edges_from[3]
            .iter()
            .any(|e| e.end == 5 && e.kind == EdgeKind::Exact && e.range.lo.as_str() == "an"));
    }

    #[test]
    fn typo_repair_catches_swaps_and_duplicates() {
        let cfg = DagConfig::default();

        let dag_swap = SyllableDag::build("zhogn", &cfg);
        assert!(dag_swap.edges_from[0]
            .iter()
            .any(|e| e.end == 5 && e.kind == EdgeKind::Typo && e.range.lo.as_str() == "zhong"));

        let dag_shiu = SyllableDag::build("shiu", &cfg);
        assert!(dag_shiu.edges_from[0]
            .iter()
            .any(|e| e.end == 4 && e.kind == EdgeKind::Typo && e.range.lo.as_str() == "shui"));

        let dag_dup = SyllableDag::build("zhongg", &cfg);
        assert!(dag_dup.edges_from[0]
            .iter()
            .any(|e| e.end == 6 && e.kind == EdgeKind::Typo && e.range.lo.as_str() == "zhong"));
    }

    #[test]
    fn uppercase_does_not_emit_pinyin_edges() {
        let dag = SyllableDag::build("Rust", &DagConfig::default());
        assert!(dag.edges_from[0].is_empty());
    }

    #[test]
    fn fuzzy_edges_emitted_when_enabled() {
        let cfg = DagConfig {
            fuzzy: FuzzyFlags::Z_ZH.union(FuzzyFlags::IN_ING),
            ..Default::default()
        };
        let dag = SyllableDag::build("zong", &cfg);
        assert!(dag.edges_from[0]
            .iter()
            .any(|e| e.end == 4 && e.kind == EdgeKind::Fuzzy && e.range.lo.as_str() == "zhong"));
    }

    #[test]
    fn jianpin_blocks_tail_prefix_and_ng_coda_splits_while_preserving_valid_cases() {
        let cfg = DagConfig::default();

        // Trailing incomplete syllable prefix (`len >= 2`) must not split into jianpin.
        let zhon = SyllableDag::build("zhon", &cfg);
        assert!(!zhon.edges_from[0].iter().any(|e| e.kind == EdgeKind::Jianpin));
        assert!(zhon.edges_from[0]
            .iter()
            .any(|e| e.end == 4 && e.kind == EdgeKind::Prefix));

        let zhonggo = SyllableDag::build("zhonggo", &cfg);
        assert!(!zhonggo.edges_from[5].iter().any(|e| e.kind == EdgeKind::Jianpin));
        assert!(zhonggo.edges_from[5]
            .iter()
            .any(|e| e.end == 7 && e.kind == EdgeKind::Prefix));

        // Coda `'g'` of exact `-ng` syllables (`cang`, `bang`) must not emit jianpin.
        let cangmang = SyllableDag::build("cangmang", &cfg);
        assert!(!cangmang.edges_from[3].iter().any(|e| e.kind == EdgeKind::Jianpin));
        let bangmang = SyllableDag::build("bangmang", &cfg);
        assert!(!bangmang.edges_from[3].iter().any(|e| e.kind == EdgeKind::Jianpin));

        // Valid mid-sentence jianpin, pure jianpin, trailing 1/2-char prefix, and separator stay intact.
        let haowguanxi = SyllableDag::build("haowguanxi", &cfg);
        assert!(haowguanxi.edges_from[3]
            .iter()
            .any(|e| e.end == 4 && e.kind == EdgeKind::Jianpin));

        let wxhn = SyllableDag::build("wxhn", &cfg);
        assert!(wxhn.edges_from[0].iter().any(|e| e.end == 1 && e.kind == EdgeKind::Jianpin));
        assert!(wxhn.edges_from[1].iter().any(|e| e.end == 2 && e.kind == EdgeKind::Jianpin));
        assert!(wxhn.edges_from[2].iter().any(|e| e.end == 3 && e.kind == EdgeKind::Jianpin));
        assert!(wxhn.edges_from[3].iter().any(|e| e.end == 4 && e.kind == EdgeKind::Prefix));

        let zgrm = SyllableDag::build("zgrm", &cfg);
        assert!(zgrm.edges_from[0].iter().any(|e| e.end == 1 && e.kind == EdgeKind::Jianpin));
        assert!(zgrm.edges_from[3].iter().any(|e| e.end == 4 && e.kind == EdgeKind::Prefix));

        let zhongg = SyllableDag::build("zhongg", &cfg);
        assert!(zhongg.edges_from[0]
            .iter()
            .any(|e| e.end == 5 && e.kind == EdgeKind::Exact && e.range.lo.as_str() == "zhong"));
        assert!(zhongg.edges_from[5].iter().any(|e| e.end == 6 && e.kind == EdgeKind::Prefix));

        let beijingsh = SyllableDag::build("beijingsh", &cfg);
        assert!(!beijingsh.edges_from[6].iter().any(|e| e.kind == EdgeKind::Jianpin));
        assert!(beijingsh.edges_from[7].iter().any(|e| e.end == 9 && e.kind == EdgeKind::Prefix));
    }
}
