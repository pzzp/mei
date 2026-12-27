//! Generic plain-text and TSV dictionary parser (compatible with `imewlconverter` exports).
//!
//! Supported line formats:
//! - Tab-separated: `word\tpinyin\tweight`, `word\tpinyin`, `pinyin\tword[\tweight]`
//! - Space-separated: `pinyin word [weight]` (including `'zhong'guo 中国`), `word pinyin [weight]`

use crate::{CompileError, ParseStats, ZhEntry};
use mei_core::syllable::{parse_pinyin_sequence, SyllableId};
use std::fs;
use std::path::Path;

/// Parses a plain-text / TSV dictionary string into `ZhEntry` records.
pub fn parse_tsv_str(content: &str) -> (Vec<ZhEntry>, ParseStats) {
    let content = content.trim_start_matches('\u{feff}');
    let mut entries = Vec::new();
    let mut stats = ParseStats::default();

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(entry) = parse_line(line) {
            entries.push(entry);
            stats.entries += 1;
        } else {
            stats.skipped += 1;
        }
    }

    (entries, stats)
}

/// Reads and parses a plain-text / TSV dictionary file from disk.
pub fn load_tsv<P: AsRef<Path>>(path: P) -> Result<(Vec<ZhEntry>, ParseStats), CompileError> {
    let content = fs::read_to_string(path)?;
    Ok(parse_tsv_str(&content))
}

fn parse_line(line: &str) -> Option<ZhEntry> {
    if line.contains('\t') {
        let parts: Vec<&str> = line.split('\t').map(str::trim).collect();
        if parts.len() < 2 || parts[0].is_empty() || parts[1].is_empty() {
            return None;
        }
        let weight = match parts.get(2).filter(|s| !s.is_empty()) {
            Some(ws) => parse_weight(ws)?,
            None => 1.0,
        };
        if !parts[0].is_ascii()
            && let Some(syllables) = parse_pinyin_flexible(parts[1])
        {
            return Some(ZhEntry {
                word: parts[0].to_owned(),
                syllables,
                weight,
            });
        }
        if !parts[1].is_ascii()
            && let Some(syllables) = parse_pinyin_flexible(parts[0])
        {
            return Some(ZhEntry {
                word: parts[1].to_owned(),
                syllables,
                weight,
            });
        }
        return None;
    }

    let mut toks: Vec<&str> = line.split_whitespace().collect();
    if toks.len() < 2 {
        return None;
    }

    let weight = if toks.len() >= 3
        && let Some(w) = parse_weight(toks[toks.len() - 1])
    {
        toks.pop();
        w
    } else {
        1.0
    };

    // Prefer `pinyin... word` (e.g. `zhong guo 中国` or `'zhong'guo 中国`).
    let last = toks[toks.len() - 1];
    if !last.is_ascii()
        && let Some(syllables) = parse_pinyin_tokens(&toks[..toks.len() - 1])
    {
        return Some(ZhEntry {
            word: last.to_owned(),
            syllables,
            weight,
        });
    }

    // Fallback: `word pinyin...` (e.g. `中国 zhong guo` or `中国 zhong'guo`).
    if !toks[0].is_ascii()
        && let Some(syllables) = parse_pinyin_tokens(&toks[1..])
    {
        return Some(ZhEntry {
            word: toks[0].to_owned(),
            syllables,
            weight,
        });
    }

    None
}

fn parse_pinyin_flexible(s: &str) -> Option<Vec<SyllableId>> {
    if s.contains('\'') {
        let replaced = s.replace('\'', " ");
        parse_pinyin_sequence(&replaced)
    } else {
        parse_pinyin_sequence(s)
    }
}

fn parse_pinyin_tokens(toks: &[&str]) -> Option<Vec<SyllableId>> {
    if toks.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(toks.len());
    for &tok in toks {
        out.extend(parse_pinyin_flexible(tok)?);
    }
    if out.is_empty() { None } else { Some(out) }
}

fn parse_weight(s: &str) -> Option<f64> {
    let w: f64 = s.parse().ok()?;
    if w.is_finite() && w >= 0.0 {
        Some(w)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mei_core::syllable::lookup_exact;

    #[test]
    fn parses_multiple_tsv_and_imewlconverter_formats() {
        let text = "\u{feff}\
# comment line
中国\tzhong guo\t5000
你好\tni hao
'pin'yin 拼音
shu ru fa 输入法 250
世界 shi jie
无效行只有一列
坏拼音\tzzz xxx\t10
";
        let (entries, stats) = parse_tsv_str(text);
        assert_eq!(stats.entries, 5);
        assert_eq!(stats.skipped, 2);

        assert_eq!(entries[0].word, "中国");
        assert_eq!(entries[0].weight, 5000.0);
        assert_eq!(
            entries[0].syllables,
            vec![lookup_exact("zhong").unwrap(), lookup_exact("guo").unwrap()]
        );

        assert_eq!(entries[1].word, "你好");
        assert_eq!(entries[1].weight, 1.0);

        assert_eq!(entries[2].word, "拼音");
        assert_eq!(
            entries[2].syllables,
            vec![lookup_exact("pin").unwrap(), lookup_exact("yin").unwrap()]
        );

        assert_eq!(entries[3].word, "输入法");
        assert_eq!(entries[3].weight, 250.0);
        assert_eq!(entries[3].syllables.len(), 3);

        assert_eq!(entries[4].word, "世界");
        assert_eq!(
            entries[4].syllables,
            vec![lookup_exact("shi").unwrap(), lookup_exact("jie").unwrap()]
        );
    }

    #[test]
    fn rejects_ascii_only_words_as_zh_entries() {
        let text = "\
zhong guo 100
ni hao
a man
zhong guo\t100
zhong guo\t中国\t300
";
        let (entries, stats) = parse_tsv_str(text);
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.skipped, 4);
        assert_eq!(entries[0].word, "中国");
        assert_eq!(entries[0].weight, 300.0);
    }
}
