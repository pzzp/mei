//! Compiler for zero-copy English / tech-term dictionaries (`mei_core::dict::EnDict`).

use crate::{CompileError, EnEntry};
use mei_core::dict::EnDict;
use mei_core::format::{
    en_char_to_bit, quantize_ln, serialize_image, EnTrieNode, Posting, MAGIC_EN_DICT,
};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct EnBuildOptions {
    /// Base natural-log probability for a default-weight (`1.0`) entry (default `-9.5`).
    pub base_ln: f32,
    /// Per-character length penalty applied beyond 4 characters (default `0.15`).
    pub len_penalty_per_char: f32,
}

impl Default for EnBuildOptions {
    fn default() -> Self {
        Self {
            base_ln: -9.5,
            len_penalty_per_char: 0.15,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EnBuildStats {
    pub input_entries: usize,
    pub skipped_entries: usize,
    pub unique_entries: usize,
    pub node_count: usize,
    pub string_pool_bytes: usize,
    pub image_bytes: usize,
}

struct KeyedEnEntry {
    bits: Vec<u8>,
    code_lower: String,
    word: String,
    weight: f64,
}

struct TempNode {
    children: Vec<(u8, u32)>,
    postings: Vec<(u32, u16, i16)>,
}

/// Compiles `entries` into a validated `EnDict` binary image.
pub fn build_en_dict(
    entries: Vec<EnEntry>,
    opts: &EnBuildOptions,
) -> Result<(Vec<u8>, EnBuildStats), CompileError> {
    let input_entries = entries.len();
    let mut keyed: Vec<KeyedEnEntry> = Vec::with_capacity(entries.len());
    let mut skipped_entries = 0usize;

    for e in entries {
        if e.word.is_empty() || e.code.is_empty() || !e.weight.is_finite() || e.weight < 0.0 {
            skipped_entries += 1;
            continue;
        }
        let mut bits = Vec::with_capacity(e.code.len());
        let mut valid = true;
        for &b in e.code.as_bytes() {
            if let Some(bit) = en_char_to_bit(b) {
                bits.push(bit as u8);
            } else {
                valid = false;
                break;
            }
        }
        if !valid {
            skipped_entries += 1;
            continue;
        }
        keyed.push(KeyedEnEntry {
            bits,
            code_lower: e.code.to_ascii_lowercase(),
            word: e.word,
            weight: e.weight,
        });
    }

    // Sort by `(bits, word)` so duplicates collapse cleanly and trie children are
    // inserted in strictly ascending `en_char_to_bit` index order (`0..42`), matching
    // `EnDict::find_child`'s popcount rank lookup.
    keyed.sort_by(|a, b| a.bits.cmp(&b.bits).then_with(|| a.word.cmp(&b.word)));

    let mut write_idx = 0usize;
    for read_idx in 0..keyed.len() {
        if write_idx > 0
            && keyed[write_idx - 1].bits == keyed[read_idx].bits
            && keyed[write_idx - 1].word == keyed[read_idx].word
        {
            if keyed[read_idx].weight > keyed[write_idx - 1].weight {
                keyed[write_idx - 1].weight = keyed[read_idx].weight;
            }
        } else {
            if write_idx != read_idx {
                keyed.swap(write_idx, read_idx);
            }
            write_idx += 1;
        }
    }
    keyed.truncate(write_idx);

    // Deduplicated UTF-8 string pool.
    let mut strings = Vec::new();
    let mut str_intern: HashMap<&str, (u32, u16)> = HashMap::with_capacity(keyed.len());
    let mut str_spans: Vec<(u32, u16)> = Vec::with_capacity(keyed.len());

    for e in &keyed {
        let span = if let Some(&existing) = str_intern.get(e.word.as_str()) {
            existing
        } else {
            let off = u32::try_from(strings.len())
                .map_err(|_| CompileError::InvalidInput("en string pool exceeds u32".into()))?;
            let len = u16::try_from(e.word.len())
                .map_err(|_| CompileError::InvalidInput("en word exceeds u16 length".into()))?;
            strings.extend_from_slice(e.word.as_bytes());
            str_intern.insert(e.word.as_str(), (off, len));
            (off, len)
        };
        str_spans.push(span);
    }

    // Build temporary arena trie (root at index 0).
    let mut temp_nodes: Vec<TempNode> = vec![TempNode {
        children: Vec::new(),
        postings: Vec::new(),
    }];

    for (entry, &(str_off, str_len)) in keyed.iter().zip(&str_spans) {
        let mut cur = 0u32;
        for &bit in &entry.bits {
            if let Some(&(last_bit, child_id)) = temp_nodes[cur as usize].children.last()
                && last_bit == bit
            {
                cur = child_id;
            } else {
                debug_assert!(
                    temp_nodes[cur as usize]
                        .children
                        .last()
                        .is_none_or(|&(last_bit, _)| last_bit < bit)
                );
                let next_id = u32::try_from(temp_nodes.len())
                    .map_err(|_| CompileError::InvalidInput("en trie exceeds u32 nodes".into()))?;
                temp_nodes.push(TempNode {
                    children: Vec::new(),
                    postings: Vec::new(),
                });
                temp_nodes[cur as usize].children.push((bit, next_id));
                cur = next_id;
            }
        }
        let log_prob_q = quantize_ln(score_en_entry(entry, opts));
        temp_nodes[cur as usize]
            .postings
            .push((str_off, str_len, log_prob_q));
    }

    // BFS flatten into contiguous `EnTrieNode[]` and `Posting[]`.
    let mut bfs_nodes: Vec<EnTrieNode> = Vec::with_capacity(temp_nodes.len());
    let mut postings: Vec<Posting> = Vec::with_capacity(keyed.len());
    let mut queue: VecDeque<u32> = VecDeque::with_capacity(temp_nodes.len());

    bfs_nodes.push(EnTrieNode {
        child_bitmap: 0,
        children_off: 0,
        postings_off: 0,
        postings_len: 0,
        _pad: 0,
        _pad2: 0,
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
                .map_err(|_| CompileError::InvalidInput("en postings exceed u32".into()))?;
            let p_len = u16::try_from(node_postings.len())
                .map_err(|_| CompileError::InvalidInput("en node postings exceed u16".into()))?;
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
                .map_err(|_| CompileError::InvalidInput("en trie exceeds u32 nodes".into()))?;
            let mut bitmap = 0u64;
            for (bit, child_temp_id) in children {
                bitmap |= 1u64 << (bit as u32);
                bfs_nodes.push(EnTrieNode {
                    child_bitmap: 0,
                    children_off: 0,
                    postings_off: 0,
                    postings_len: 0,
                    _pad: 0,
                    _pad2: 0,
                });
                queue.push_back(child_temp_id);
            }
            bfs_nodes[bfs_idx].child_bitmap = bitmap;
            bfs_nodes[bfs_idx].children_off = c_off;
        }
        bfs_idx += 1;
    }

    let bytes = serialize_image(
        MAGIC_EN_DICT,
        0,
        &[
            bytemuck::cast_slice(&bfs_nodes),
            bytemuck::cast_slice(&postings),
            &strings,
        ],
    );

    // Contract verification against `mei_core::dict::EnDict`.
    EnDict::from_bytes(&bytes)?;

    let stats = EnBuildStats {
        input_entries,
        skipped_entries,
        unique_entries: keyed.len(),
        node_count: bfs_nodes.len(),
        string_pool_bytes: strings.len(),
        image_bytes: bytes.len(),
    };
    Ok((bytes, stats))
}

/// Compiles `entries` and writes the resulting English dictionary image to `path`.
pub fn write_en_dict<P: AsRef<Path>>(
    path: P,
    entries: Vec<EnEntry>,
    opts: &EnBuildOptions,
) -> Result<EnBuildStats, CompileError> {
    let (bytes, stats) = build_en_dict(entries, opts)?;
    fs::write(path, bytes)?;
    Ok(stats)
}

fn score_en_entry(entry: &KeyedEnEntry, opts: &EnBuildOptions) -> f32 {
    debug_assert!(entry.weight.is_finite() && entry.weight >= 0.0);
    let len = entry.bits.len();
    let len_adj = if len <= 2 {
        -0.5
    } else {
        -opts.len_penalty_per_char * len.saturating_sub(4) as f32
    };
    let weight_adj = (0.45 * ((entry.weight + 0.01) / 1.01).ln()) as f32;
    // Slight preference when `word` matches `code` directly rather than expanding an alias.
    let alias_adj = if entry.word.eq_ignore_ascii_case(&entry.code_lower) {
        0.0
    } else {
        -0.1
    };

    (opts.base_ln + len_adj + weight_adj + alias_adj).clamp(-18.0, -2.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn en(word: &str, code: &str, weight: f64) -> EnEntry {
        EnEntry {
            word: word.into(),
            code: code.into(),
            weight,
        }
    }

    #[test]
    fn roundtrip_case_insensitive_symbols_variants_and_prefix() {
        let entries = vec![
            en("C++", "C++", 10.0),
            en("UTF-8", "UTF-8", 5.0),
            en("C#", "C#", 5.0),
            en("ID", "id", 2.0),
            en("I'd", "id", 1.0),
            en("hello", "hello", 10.0),
            en("Hello", "hello", 2.0),
            en("helloworld", "helloworld", 1.0),
            en("help", "help", 8.0),
            en("&nbsp;", "&nbsp;", 1.0), // unsupported '&' and ';' -> filtered
        ];

        let (bytes, stats) = build_en_dict(entries, &EnBuildOptions::default()).unwrap();
        assert_eq!(stats.skipped_entries, 1);
        assert_eq!(stats.unique_entries, 9);

        let dict = EnDict::from_bytes(&bytes).unwrap();

        // Case-insensitive lookup for symbols (`c++`, `utf-8`, `c#`).
        let cpp: Vec<(&str, f32)> = dict.lookup_exact(b"c++", 5).collect();
        assert_eq!(cpp.len(), 1);
        assert_eq!(cpp[0].0, "C++");
        assert!((-18.0..=-2.5).contains(&cpp[0].1));

        let utf8: Vec<&str> = dict.lookup_exact(b"utf-8", 5).map(|(w, _)| w).collect();
        assert_eq!(utf8, vec!["UTF-8"]);

        let csharp: Vec<&str> = dict.lookup_exact(b"C#", 5).map(|(w, _)| w).collect();
        assert_eq!(csharp, vec!["C#"]);

        // Multiple case/alias variants under same lowercase key sorted descending.
        let id_hits: Vec<&str> = dict.lookup_exact(b"ID", 5).map(|(w, _)| w).collect();
        assert_eq!(id_hits, vec!["ID", "I'd"]);

        let hello_hits: Vec<&str> = dict.lookup_exact(b"HELLO", 5).map(|(w, _)| w).collect();
        assert_eq!(hello_hits, vec!["hello", "Hello"]);

        // Prefix completion excludes exact match and ranks shorter/higher-scoring completions first.
        let completions: Vec<&str> = dict
            .lookup_prefix(b"hel", 5, 10)
            .into_iter()
            .map(|hit| hit.0)
            .collect();
        assert!(completions.contains(&"help"));
        assert!(completions.contains(&"hello"));
        assert!(completions.contains(&"helloworld"));
    }

    #[test]
    fn en_score_is_strictly_monotonic_across_small_and_large_weights() {
        let cases = [
            ("waaa", 0.0),
            ("wbbb", 0.01),
            ("wccc", 0.05),
            ("wddd", 0.08),
            ("weee", 0.5),
            ("wfff", 1.0),
            ("wggg", 10.0),
        ];
        let entries: Vec<EnEntry> = cases.iter().map(|&(w, wt)| en(w, w, wt)).collect();
        let opts = EnBuildOptions::default();
        let (bytes, _) = build_en_dict(entries, &opts).unwrap();
        let dict = EnDict::from_bytes(&bytes).unwrap();

        let scores: Vec<f32> = cases
            .iter()
            .map(|&(w, _)| dict.lookup_exact(w.as_bytes(), 1).next().unwrap().1)
            .collect();
        for pair in scores.windows(2) {
            assert!(
                pair[0] < pair[1],
                "expected strictly increasing scores across weights, got {scores:?}"
            );
        }
        // Default weight 1.0 aligns with `opts.base_ln`.
        assert!((scores[5] - opts.base_ln).abs() < 0.002);
    }

    #[test]
    fn empty_en_dict_is_valid() {
        let (bytes, stats) = build_en_dict(Vec::new(), &EnBuildOptions::default()).unwrap();
        assert_eq!(stats.node_count, 1);
        let dict = EnDict::from_bytes(&bytes).unwrap();
        assert_eq!(dict.node_count(), 1);
    }
}
