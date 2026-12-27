//! Compiler for zero-copy Chinese full-pinyin dictionaries (`mei_core::dict::ZhDict`).

use crate::{CompileError, ZhEntry};
use mei_core::dict::ZhDict;
use mei_core::format::{
    quantize_ln, serialize_image, InitialEntry, Posting, ZhTrieNode, FLAG_EXTENSION_DICT,
    FLAG_LM_CALIBRATED, MAGIC_ZH_DICT,
};
use mei_core::syllable::{pack_syllable_initials, SyllableId, SYLLABLE_COUNT};
use std::collections::{HashMap, VecDeque};
use std::path::Path;

/// Temperature scaling applied to `ln((w + 1) / denom)` for system main dictionaries.
/// Calibrated on `rime-ice` (`8105` + `base` + `ext` + `tencent`) against `lm_sc.arpa`
/// so common chars (`的` ≈ -3.6), common words (`中国` ≈ -7.5), and tail entries (`w=100`
/// ≈ -14.1, `w=0` ≈ -17.7) align with LM unigram scale inside `[-18.0, -2.5]`.
const MAIN_LN_TEMPERATURE: f64 = 0.84;
const MAIN_LN_MIN: f64 = -18.0;
const MAIN_LN_MAX: f64 = -2.5;
const MIN_EFFECTIVE_DENOM_RATIO: f64 = 30.0;

/// Chinese dictionary entry with pre-calibrated natural-log probability `ln P(word, reading)`,
/// used when entries are scored directly against a `StaticLm` (e.g. Fcitx5 `libime` `dict_sc.txt`).
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredZhEntry {
    pub word: String,
    pub syllables: Vec<SyllableId>,
    pub ln_prob: f32,
}

#[derive(Debug, Clone)]
pub struct ZhBuildOptions {
    /// Marks the compiled image with `FLAG_EXTENSION_DICT` and applies log-quantile
    /// normalization into `ext_ln_range` to prevent third-party dicts from overpowering
    /// core everyday vocabulary.
    pub is_extension: bool,
    /// Conservative natural-log probability interval for extension dicts (default `(-16.0, -14.5)`).
    pub ext_ln_range: (f32, f32),
    /// Maximum postings kept per initial-letter shortcut key (default `8`).
    pub max_initial_postings: usize,
}

impl Default for ZhBuildOptions {
    fn default() -> Self {
        Self {
            is_extension: false,
            ext_ln_range: (-16.0, -14.5),
            max_initial_postings: 8,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZhBuildStats {
    pub input_entries: usize,
    pub unique_entries: usize,
    pub node_count: usize,
    pub initial_key_count: usize,
    pub string_pool_bytes: usize,
    pub image_bytes: usize,
}

struct TempNode {
    children: Vec<(u16, u32)>,
    postings: Vec<(u32, u16, i16)>,
}

/// Compiles frequency-weighted `entries` into a validated `ZhDict` binary image.
pub fn build_zh_dict(
    entries: Vec<ZhEntry>,
    opts: &ZhBuildOptions,
) -> Result<(Vec<u8>, ZhBuildStats), CompileError> {
    let input_entries = entries.len();
    let mut deduped: Vec<ZhEntry> = entries
        .into_iter()
        .filter(|e| {
            !e.word.is_empty()
                && !e.syllables.is_empty()
                && e.weight.is_finite()
                && e.weight >= 0.0
                && e.syllables
                    .iter()
                    .all(|s| s.0 >= 1 && (s.0 as usize) <= SYLLABLE_COUNT)
        })
        .collect();

    deduped.sort_by(|a, b| {
        a.syllables
            .cmp(&b.syllables)
            .then_with(|| a.word.cmp(&b.word))
            .then_with(|| b.weight.total_cmp(&a.weight))
    });
    deduped.dedup_by(|a, b| a.syllables == b.syllables && a.word == b.word);

    let scores_q = score_entries(&deduped, opts);
    let keyed: Vec<(String, Vec<SyllableId>, i16)> = deduped
        .into_iter()
        .zip(scores_q)
        .map(|(e, q)| (e.word, e.syllables, q))
        .collect();
    compile_zh_dict(keyed, input_entries, opts, false)
}

/// Compiles pre-calibrated `ScoredZhEntry` items (`ln P(word, reading)`) into a validated
/// `ZhDict` binary image without re-normalizing probabilities.
pub fn build_zh_dict_scored(
    entries: Vec<ScoredZhEntry>,
    opts: &ZhBuildOptions,
) -> Result<(Vec<u8>, ZhBuildStats), CompileError> {
    if opts.is_extension {
        return Err(CompileError::InvalidInput(
            "build_zh_dict_scored does not support extension dicts".into(),
        ));
    }

    let input_entries = entries.len();
    let mut deduped: Vec<ScoredZhEntry> = entries
        .into_iter()
        .filter(|e| {
            !e.word.is_empty()
                && !e.syllables.is_empty()
                && e.ln_prob.is_finite()
                && e.syllables
                    .iter()
                    .all(|s| s.0 >= 1 && (s.0 as usize) <= SYLLABLE_COUNT)
        })
        .collect();

    deduped.sort_by(|a, b| {
        a.syllables
            .cmp(&b.syllables)
            .then_with(|| a.word.cmp(&b.word))
            .then_with(|| b.ln_prob.total_cmp(&a.ln_prob))
    });
    deduped.dedup_by(|a, b| a.syllables == b.syllables && a.word == b.word);

    let keyed: Vec<(String, Vec<SyllableId>, i16)> = deduped
        .into_iter()
        .map(|e| (e.word, e.syllables, quantize_ln(e.ln_prob.clamp(-32.0, 0.0))))
        .collect();
    compile_zh_dict(keyed, input_entries, opts, true)
}

/// Shared trie / BFS / initial-shortcut / binary serialization core.
/// Assumes `entries` is already sorted and deduplicated by `(syllables, word)`.
fn compile_zh_dict(
    entries: Vec<(String, Vec<SyllableId>, i16)>,
    input_entries: usize,
    opts: &ZhBuildOptions,
    lm_calibrated: bool,
) -> Result<(Vec<u8>, ZhBuildStats), CompileError> {
    // Intern all unique words into a single UTF-8 string pool.
    let mut strings = Vec::new();
    let mut str_intern: HashMap<&str, (u32, u16)> = HashMap::with_capacity(entries.len());
    let mut str_spans: Vec<(u32, u16)> = Vec::with_capacity(entries.len());

    for (word, _, _) in &entries {
        let span = if let Some(&existing) = str_intern.get(word.as_str()) {
            existing
        } else {
            let off = u32::try_from(strings.len())
                .map_err(|_| CompileError::InvalidInput("zh string pool exceeds u32".into()))?;
            let len = u16::try_from(word.len())
                .map_err(|_| CompileError::InvalidInput("word exceeds u16 byte length".into()))?;
            strings.extend_from_slice(word.as_bytes());
            str_intern.insert(word.as_str(), (off, len));
            (off, len)
        };
        str_spans.push(span);
    }

    // Build temporary arena trie (always contains root at index 0).
    let mut temp_nodes: Vec<TempNode> = vec![TempNode {
        children: Vec::new(),
        postings: Vec::new(),
    }];
    let mut raw_initials: Vec<(u64, u32, u16, i16)> = Vec::new();

    for ((_, syllables, log_prob_q), &(str_off, str_len)) in entries.iter().zip(&str_spans) {
        let mut cur = 0u32;
        for &syl in syllables {
            let sid = syl.0;
            if let Some(&(last_sid, child_id)) = temp_nodes[cur as usize].children.last()
                && last_sid == sid
            {
                cur = child_id;
            } else {
                debug_assert!(
                    temp_nodes[cur as usize]
                        .children
                        .last()
                        .is_none_or(|&(last_sid, _)| last_sid < sid)
                );
                let next_id = u32::try_from(temp_nodes.len())
                    .map_err(|_| CompileError::InvalidInput("zh trie exceeds u32 nodes".into()))?;
                temp_nodes.push(TempNode {
                    children: Vec::new(),
                    postings: Vec::new(),
                });
                temp_nodes[cur as usize].children.push((sid, next_id));
                cur = next_id;
            }
        }
        temp_nodes[cur as usize]
            .postings
            .push((str_off, str_len, *log_prob_q));

        if (2..=8).contains(&syllables.len())
            && opts.max_initial_postings > 0
            && let Some(key) = pack_syllable_initials(syllables)
        {
            raw_initials.push((key, str_off, str_len, *log_prob_q));
        }
    }

    // BFS flatten into contiguous `ZhTrieNode[]` and `Posting[]`.
    let mut bfs_nodes: Vec<ZhTrieNode> = Vec::with_capacity(temp_nodes.len());
    let mut postings: Vec<Posting> = Vec::with_capacity(entries.len());
    let mut queue: VecDeque<u32> = VecDeque::with_capacity(temp_nodes.len());

    bfs_nodes.push(ZhTrieNode {
        syllable_id: SyllableId::ROOT.0,
        postings_len: 0,
        children_len: 0,
        _pad: 0,
        children_off: 0,
        postings_off: 0,
    });
    queue.push_back(0);

    let mut bfs_idx = 0usize;
    while let Some(temp_id) = queue.pop_front() {
        let mut node_postings = std::mem::take(&mut temp_nodes[temp_id as usize].postings);
        if !node_postings.is_empty() {
            node_postings.sort_by(|a, b| {
                b.2.cmp(&a.2).then_with(|| {
                    let sa = &strings[a.0 as usize..a.0 as usize + a.1 as usize];
                    let sb = &strings[b.0 as usize..b.0 as usize + b.1 as usize];
                    sa.cmp(sb)
                })
            });
            let p_off = u32::try_from(postings.len())
                .map_err(|_| CompileError::InvalidInput("zh postings exceed u32".into()))?;
            let p_len = u16::try_from(node_postings.len())
                .map_err(|_| CompileError::InvalidInput("node postings exceed u16".into()))?;
            for (str_off, str_len, log_prob_q) in node_postings {
                postings.push(Posting {
                    str_off,
                    str_len,
                    log_prob_q,
                });
            }
            bfs_nodes[bfs_idx].postings_off = p_off;
            bfs_nodes[bfs_idx].postings_len = p_len;
        }

        let children = std::mem::take(&mut temp_nodes[temp_id as usize].children);
        if !children.is_empty() {
            let c_off = u32::try_from(bfs_nodes.len())
                .map_err(|_| CompileError::InvalidInput("zh trie exceeds u32 nodes".into()))?;
            let c_len = u16::try_from(children.len())
                .map_err(|_| CompileError::InvalidInput("node children exceed u16".into()))?;
            bfs_nodes[bfs_idx].children_off = c_off;
            bfs_nodes[bfs_idx].children_len = c_len;
            for (sid, child_temp_id) in children {
                bfs_nodes.push(ZhTrieNode {
                    syllable_id: sid,
                    postings_len: 0,
                    children_len: 0,
                    _pad: 0,
                    children_off: 0,
                    postings_off: 0,
                });
                queue.push_back(child_temp_id);
            }
        }
        bfs_idx += 1;
    }

    // Build sorted `InitialEntry[]` and `init_postings[]` (Top-K per key, deduplicated by word).
    raw_initials.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let max_initial_postings = opts.max_initial_postings.min(u16::MAX as usize);
    let mut initials: Vec<InitialEntry> = Vec::new();
    let mut init_postings: Vec<Posting> = Vec::new();
    let mut i = 0usize;
    while i < raw_initials.len() {
        let key = raw_initials[i].0;
        let p_off = u32::try_from(init_postings.len())
            .map_err(|_| CompileError::InvalidInput("zh initial postings exceed u32".into()))?;
        let mut kept = 0usize;
        while i < raw_initials.len() && raw_initials[i].0 == key {
            let (_, str_off, str_len, log_prob_q) = raw_initials[i];
            i += 1;
            if kept >= max_initial_postings {
                continue;
            }
            let dup = init_postings[p_off as usize..]
                .iter()
                .any(|p| p.str_off == str_off && p.str_len == str_len);
            if !dup {
                init_postings.push(Posting {
                    str_off,
                    str_len,
                    log_prob_q,
                });
                kept += 1;
            }
        }
        initials.push(InitialEntry {
            key,
            postings_off: p_off,
            postings_len: kept as u16,
            _pad: 0,
        });
    }

    let mut flags = 0u32;
    if opts.is_extension {
        flags |= FLAG_EXTENSION_DICT;
    }
    if lm_calibrated {
        flags |= FLAG_LM_CALIBRATED;
    }
    let bytes = serialize_image(
        MAGIC_ZH_DICT,
        flags,
        &[
            bytemuck::cast_slice(&bfs_nodes),
            bytemuck::cast_slice(&postings),
            &strings,
            bytemuck::cast_slice(&initials),
            bytemuck::cast_slice(&init_postings),
        ],
    );

    // Contract verification against `mei_core::dict::ZhDict`.
    ZhDict::from_bytes(&bytes)?;

    let stats = ZhBuildStats {
        input_entries,
        unique_entries: entries.len(),
        node_count: bfs_nodes.len(),
        initial_key_count: initials.len(),
        string_pool_bytes: strings.len(),
        image_bytes: bytes.len(),
    };
    Ok((bytes, stats))
}

/// Compiles `entries` and writes the resulting `.meidict` binary image to `path`.
pub fn write_zh_dict<P: AsRef<Path>>(
    path: P,
    entries: Vec<ZhEntry>,
    opts: &ZhBuildOptions,
) -> Result<ZhBuildStats, CompileError> {
    let (bytes, stats) = build_zh_dict(entries, opts)?;
    crate::write_image_atomic(path.as_ref(), &bytes)?;
    Ok(stats)
}

/// Compiles pre-calibrated `ScoredZhEntry` items and writes the resulting `.meidict` to `path`.
pub fn write_zh_dict_scored<P: AsRef<Path>>(
    path: P,
    entries: Vec<ScoredZhEntry>,
    opts: &ZhBuildOptions,
) -> Result<ZhBuildStats, CompileError> {
    let (bytes, stats) = build_zh_dict_scored(entries, opts)?;
    crate::write_image_atomic(path.as_ref(), &bytes)?;
    Ok(stats)
}

fn score_entries(entries: &[ZhEntry], opts: &ZhBuildOptions) -> Vec<i16> {
    if entries.is_empty() {
        return Vec::new();
    }

    if !opts.is_extension {
        let mut total_w = 0.0_f64;
        let mut max_w = 0.0_f64;
        for e in entries {
            let sw = e.weight + 1.0;
            total_w += sw;
            if sw > max_w {
                max_w = sw;
            }
        }
        let denom = total_w.max(max_w * MIN_EFFECTIVE_DENOM_RATIO);
        return entries
            .iter()
            .map(|e| {
                let raw_ln = ((e.weight + 1.0) / denom).ln();
                let ln_p = (MAIN_LN_TEMPERATURE * raw_ln).clamp(MAIN_LN_MIN, MAIN_LN_MAX) as f32;
                quantize_ln(ln_p)
            })
            .collect();
    }

    // Extension / third-party dictionary: log-quantile normalization into `opts.ext_ln_range`.
    let (lo_ln, hi_ln) = if opts.ext_ln_range.0 <= opts.ext_ln_range.1 {
        opts.ext_ln_range
    } else {
        (opts.ext_ln_range.1, opts.ext_ln_range.0)
    };
    let mut lws: Vec<f64> = entries.iter().map(|e| (e.weight + 1.0).ln()).collect();
    lws.sort_by(f64::total_cmp);

    let n = lws.len();
    let q_idx = n / 100;
    let (mut p_lo, mut p_hi) = (lws[q_idx], lws[n - 1 - q_idx]);
    if p_hi <= p_lo {
        p_lo = lws[0];
        p_hi = lws[n - 1];
    }

    entries
        .iter()
        .map(|e| {
            let ln_p = if p_hi > p_lo {
                let lw = (e.weight + 1.0).ln();
                let t = ((lw - p_lo) / (p_hi - p_lo)).clamp(0.0, 1.0) as f32;
                lo_ln + t * (hi_ln - lo_ln)
            } else {
                0.5 * (lo_ln + hi_ln)
            };
            quantize_ln(ln_p)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mei_core::syllable::{lookup_exact, lookup_prefix_range, pack_initial_bytes};

    fn entry(word: &str, py: &[&str], weight: f64) -> ZhEntry {
        ZhEntry {
            word: word.into(),
            syllables: py.iter().map(|s| lookup_exact(s).unwrap()).collect(),
            weight,
        }
    }

    #[test]
    fn roundtrip_exact_prefix_range_and_initials() {
        let entries = vec![
            entry("的", &["de"], 76_000_000.0),
            entry("中国", &["zhong", "guo"], 500_000.0),
            entry("中国", &["zhong", "guo"], 100.0), // duplicate: lower weight ignored
            entry("忠国", &["zhong", "guo"], 1_000.0),
            entry("中共", &["zhong", "gong"], 200_000.0),
            entry("重构", &["chong", "gou"], 80_000.0),
            entry("空落落", &["kong", "luo", "luo"], 500.0),
            entry("空落落", &["kong", "lao", "lao"], 300.0), // same initial key "kll", same word
        ];

        let (bytes, stats) = build_zh_dict(entries, &ZhBuildOptions::default()).unwrap();
        assert_eq!(stats.unique_entries, 7);

        let dict = ZhDict::from_bytes(&bytes).unwrap();
        assert!(!dict.is_extension());

        // Exact lookup ordered descending by score.
        let zg = [lookup_exact("zhong").unwrap(), lookup_exact("guo").unwrap()];
        let hits: Vec<(&str, f32)> = dict.lookup_exact(&zg, 10).collect();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, "中国");
        assert_eq!(hits[1].0, "忠国");
        assert!(hits[0].1 > hits[1].1);
        assert!((-18.0..=-2.5).contains(&hits[0].1));

        // Prefix range lookup on root for "zh" finds the `zhong` child node.
        let zh_range = lookup_prefix_range("zh").unwrap();
        let (first, count) = dict.find_children_range(dict.root(), zh_range);
        assert_eq!(count, 1);
        assert_eq!(dict.node_syllable(first), lookup_exact("zhong").unwrap());

        // Initial-letter shortcut for "zg" returns both 中国 and 中共 ordered by score.
        let zg_key = pack_initial_bytes(b"zg").unwrap();
        let init_hits: Vec<&str> = dict.lookup_initials(zg_key, 8).map(|(w, _)| w).collect();
        assert_eq!(init_hits, vec!["中国", "中共", "忠国"]);

        // Initial-letter shortcut deduplicates identical word across homophone readings ("kll").
        let kll_key = pack_initial_bytes(b"kll").unwrap();
        let kll_hits: Vec<&str> = dict.lookup_initials(kll_key, 8).map(|(w, _)| w).collect();
        assert_eq!(kll_hits, vec!["空落落"]);
    }

    #[test]
    fn extension_dict_sets_flag_and_normalizes_into_conservative_range() {
        let entries = vec![
            entry("高频术语", &["gao", "pin", "shu", "yu"], 999_999.0),
            entry("中频术语", &["zhong", "pin", "shu", "yu"], 1_000.0),
            entry("低频术语", &["di", "pin", "shu", "yu"], 1.0),
        ];
        let opts = ZhBuildOptions {
            is_extension: true,
            ..Default::default()
        };
        let (bytes, _) = build_zh_dict(entries, &opts).unwrap();
        let dict = ZhDict::from_bytes(&bytes).unwrap();
        assert!(dict.is_extension());

        let hi = dict
            .lookup_exact(
                &[
                    lookup_exact("gao").unwrap(),
                    lookup_exact("pin").unwrap(),
                    lookup_exact("shu").unwrap(),
                    lookup_exact("yu").unwrap(),
                ],
                1,
            )
            .next()
            .unwrap()
            .1;
        let lo = dict
            .lookup_exact(
                &[
                    lookup_exact("di").unwrap(),
                    lookup_exact("pin").unwrap(),
                    lookup_exact("shu").unwrap(),
                    lookup_exact("yu").unwrap(),
                ],
                1,
            )
            .next()
            .unwrap()
            .1;
        assert!((-16.01..=-14.49).contains(&hi));
        assert!((-16.01..=-14.49).contains(&lo));
        assert!(hi > lo);
    }

    #[test]
    fn scored_zh_dict_preserves_calibrated_log_probs() {
        let entries = vec![
            ScoredZhEntry {
                word: "的".into(),
                syllables: vec![lookup_exact("de").unwrap()],
                ln_prob: -3.11,
            },
            ScoredZhEntry {
                word: "的".into(),
                syllables: vec![lookup_exact("di").unwrap()],
                ln_prob: -11.13,
            },
            ScoredZhEntry {
                word: "地".into(),
                syllables: vec![lookup_exact("di").unwrap()],
                ln_prob: -7.07,
            },
            ScoredZhEntry {
                word: "地".into(),
                syllables: vec![lookup_exact("di").unwrap()],
                ln_prob: -9.50, // duplicate lower prob ignored
            },
        ];
        let (bytes, stats) = build_zh_dict_scored(entries, &ZhBuildOptions::default()).unwrap();
        assert_eq!(stats.unique_entries, 3);
        let dict = ZhDict::from_bytes(&bytes).unwrap();
        assert!(dict.is_lm_calibrated());
        assert!(!dict.is_extension());
        let di_hits: Vec<(&str, f32)> = dict.lookup_exact(&[lookup_exact("di").unwrap()], 5).collect();
        assert_eq!(di_hits.len(), 2);
        assert_eq!(di_hits[0].0, "地");
        assert!((di_hits[0].1 - (-7.07)).abs() < 0.01);
        assert_eq!(di_hits[1].0, "的");
        assert!((di_hits[1].1 - (-11.13)).abs() < 0.01);
    }

    #[test]
    fn scored_zh_dict_preserves_deep_negative_probs_and_rejects_extension() {
        let entries = vec![
            ScoredZhEntry {
                word: "勃".into(),
                syllables: vec![lookup_exact("bei").unwrap()],
                ln_prob: -26.29,
            },
            ScoredZhEntry {
                word: "佛".into(),
                syllables: vec![lookup_exact("bi").unwrap()],
                ln_prob: -21.70,
            },
            ScoredZhEntry {
                word: "极".into(),
                syllables: vec![lookup_exact("ji").unwrap()],
                ln_prob: -40.0, // clamped to -32.0
            },
            ScoredZhEntry {
                word: "一".into(),
                syllables: vec![lookup_exact("yi").unwrap()],
                ln_prob: 0.0, // legal probability boundary preserved
            },
        ];
        let (bytes, _) = build_zh_dict_scored(entries.clone(), &ZhBuildOptions::default()).unwrap();
        let dict = ZhDict::from_bytes(&bytes).unwrap();
        assert!(dict.is_lm_calibrated());
        assert!(!dict.is_extension());

        let bei = dict
            .lookup_exact(&[lookup_exact("bei").unwrap()], 1)
            .next()
            .unwrap();
        assert_eq!(bei.0, "勃");
        assert!((bei.1 - (-26.29)).abs() < 0.002);

        let bi = dict
            .lookup_exact(&[lookup_exact("bi").unwrap()], 1)
            .next()
            .unwrap();
        assert_eq!(bi.0, "佛");
        assert!((bi.1 - (-21.70)).abs() < 0.002);

        let ji = dict
            .lookup_exact(&[lookup_exact("ji").unwrap()], 1)
            .next()
            .unwrap();
        assert!((ji.1 - (-32.0)).abs() < 0.002);

        let yi = dict
            .lookup_exact(&[lookup_exact("yi").unwrap()], 1)
            .next()
            .unwrap();
        assert!((yi.1 - 0.0).abs() < 0.002);

        let ext_opts = ZhBuildOptions {
            is_extension: true,
            ..Default::default()
        };
        assert!(matches!(
            build_zh_dict_scored(entries, &ext_opts),
            Err(CompileError::InvalidInput(_))
        ));
    }

    #[test]
    fn empty_zh_dict_is_valid() {
        let (bytes, stats) = build_zh_dict(Vec::new(), &ZhBuildOptions::default()).unwrap();
        assert_eq!(stats.node_count, 1);
        let dict = ZhDict::from_bytes(&bytes).unwrap();
        assert_eq!(dict.node_count(), 1);
        assert_eq!(dict.posting_count(), 0);
    }
}
