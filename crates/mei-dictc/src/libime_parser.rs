//! Parser for Fcitx5 `libime` text dictionaries (`dict_sc.txt` and `en_dict.txt`).
//!
//! - `dict_sc.txt`: whitespace-separated `word pinyin [cond_log10]` where `pinyin` is
//!   apostrophe-separated (`zhong'guo`) and `cond_log10` is `log10 P(reading | word)`
//!   (omitted in the trailing section, meaning `0.0`). Designed to pair 1:1 with `lm_sc.arpa`.
//! - `en_dict.txt`: whitespace-separated `freq word [flags=...]` on Fcitx5/AOSP's `0..=65535`
//!   scale (quoted multi-word phrases such as `8380 "of new"` are skipped).

use crate::{CompileError, EnEntry, ParseStats, ScoredZhEntry};
use mei_core::format::en_char_to_bit;
use mei_core::lm::StaticLm;
use mei_core::syllable::{lookup_exact, SyllableId};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

/// Fcitx5/AOSP `en_dict.txt` maximum frequency value.
const LIBIME_EN_MAX_FREQ: f64 = 65_535.0;

/// Maximum normalized `EnEntry.weight` mapped from `en_dict.txt`.
/// Keeps top English words slightly above default tech-list weight (`1.0`) while staying
/// safely below Chinese pinyin collisions such as `aide` (`爱的`) under `code_switch_penalty`.
const LIBIME_EN_MAX_WEIGHT: f64 = 2.0;

/// Offset below `StaticLm::unk_ln()` assigned to `dict_sc.txt` entries absent from `lm_sc.arpa`.
const LIBIME_OOV_UNIGRAM_OFFSET: f32 = -0.5;

/// Parsed Chinese entry from Fcitx5 `libime` `dict_sc.txt`.
#[derive(Debug, Clone, PartialEq)]
pub struct LibimeZhEntry {
    pub word: String,
    pub syllables: Vec<SyllableId>,
    /// Conditional reading probability `ln P(reading | word) <= 0.0`.
    pub cond_ln: f32,
}

/// Parses Fcitx5 `libime` `dict_sc.txt` content into `LibimeZhEntry` records.
///
/// When `allowed_chars` is provided (e.g. the standard Simplified character set from
/// `8105.dict.yaml`), entries containing characters outside the set are skipped.
pub fn parse_libime_zh_str(
    content: &str,
    allowed_chars: Option<&HashSet<char>>,
) -> (Vec<LibimeZhEntry>, ParseStats) {
    let content = content.trim_start_matches('\u{feff}');
    let mut entries = Vec::new();
    let mut stats = ParseStats::default();

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(entry) = parse_zh_line(line, allowed_chars) {
            entries.push(entry);
            stats.entries += 1;
        } else {
            stats.skipped += 1;
        }
    }

    (entries, stats)
}

/// Reads and parses a Fcitx5 `libime` Chinese dictionary file (`dict_sc.txt`).
pub fn load_libime_zh<P: AsRef<Path>>(
    path: P,
    allowed_chars: Option<&HashSet<char>>,
) -> Result<(Vec<LibimeZhEntry>, ParseStats), CompileError> {
    let content = fs::read_to_string(path)?;
    Ok(parse_libime_zh_str(&content, allowed_chars))
}

/// Combines `LibimeZhEntry` conditional reading probabilities with `StaticLm` unigrams
/// into calibrated natural-log probabilities `ln P(word, reading) = ln P(word) + ln P(reading | word)`.
pub fn score_libime_zh_entries(
    entries: Vec<LibimeZhEntry>,
    lm: &StaticLm,
) -> Vec<ScoredZhEntry> {
    let oov_base = lm.unk_ln() + LIBIME_OOV_UNIGRAM_OFFSET;
    entries
        .into_iter()
        .map(|e| {
            let base_ln = match lm.word_id(&e.word) {
                Some(id) => lm.unigram_ln(id),
                None => oov_base,
            };
            ScoredZhEntry {
                word: e.word,
                syllables: e.syllables,
                ln_prob: base_ln + e.cond_ln,
            }
        })
        .collect()
}

/// Parses Fcitx5 `libime` `en_dict.txt` content into `EnEntry` records with
/// normalized frequency weights.
pub fn parse_libime_en_str(content: &str) -> (Vec<EnEntry>, ParseStats) {
    let content = content.trim_start_matches('\u{feff}');
    let mut entries = Vec::new();
    let mut stats = ParseStats::default();

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(entry) = parse_en_line(line) {
            entries.push(entry);
            stats.entries += 1;
        } else {
            stats.skipped += 1;
        }
    }

    (entries, stats)
}

/// Reads and parses a Fcitx5 `libime` English dictionary file (`en_dict.txt`).
pub fn load_libime_en<P: AsRef<Path>>(path: P) -> Result<(Vec<EnEntry>, ParseStats), CompileError> {
    let content = fs::read_to_string(path)?;
    Ok(parse_libime_en_str(&content))
}

fn parse_zh_line(line: &str, allowed_chars: Option<&HashSet<char>>) -> Option<LibimeZhEntry> {
    let mut it = line.split_whitespace();
    let word = it.next()?;
    let pinyin = it.next()?;
    let cond_str = it.next();
    if it.next().is_some() {
        return None;
    }

    if word.is_empty() || word.is_ascii() {
        return None;
    }
    if let Some(allow) = allowed_chars
        && !word.chars().all(|c| allow.contains(&c))
    {
        return None;
    }

    let mut syllables = Vec::new();
    for part in pinyin.split('\'') {
        if part.is_empty() {
            return None;
        }
        syllables.push(lookup_exact(part)?);
    }
    if syllables.is_empty() {
        return None;
    }

    // Clamp rare upstream positive smoothing offsets (<= 0.29 in log10) to 0.0 so
    // P(reading | word) <= 1.0 holds strictly.
    let cond_ln = match cond_str {
        Some(s) => {
            let v: f64 = s.parse().ok()?;
            if !v.is_finite() {
                return None;
            }
            (v.min(0.0) * std::f64::consts::LN_10) as f32
        }
        None => 0.0,
    };

    Some(LibimeZhEntry {
        word: word.to_owned(),
        syllables,
        cond_ln,
    })
}

fn parse_en_line(line: &str) -> Option<EnEntry> {
    // Skip quoted multi-word phrases (e.g. `8380 "of new"`).
    if line.contains('"') {
        return None;
    }
    let mut it = line.split_whitespace();
    let freq_str = it.next()?;
    let word = it.next()?;

    let freq: f64 = freq_str.parse().ok()?;
    if !freq.is_finite() || freq < 0.0 || word.is_empty() {
        return None;
    }
    if !word.bytes().all(|b| en_char_to_bit(b).is_some()) {
        return None;
    }

    let weight = (LIBIME_EN_MAX_WEIGHT * (freq / LIBIME_EN_MAX_FREQ)).clamp(0.0, LIBIME_EN_MAX_WEIGHT);
    Some(EnEntry {
        word: word.to_owned(),
        code: word.to_ascii_lowercase(),
        weight,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm_builder::{build_lm_from_reader, LmBuildOptions};
    use std::io::Cursor;

    #[test]
    fn parses_tab_and_space_libime_zh_lines_and_filters_chars() {
        let text = "\u{feff}\
的\tde\t-0.0001429
的\tdi\t-3.4828041
錒\ta\t0
囗\tguo\t0.18
要得\tyao'de\t0
自由女神像\tzi'you'nv'shen'xiang
作做 zuo'zuo
AC米兰 A'C'mi'lan
A A -2
嗯\tng\t0
";
        let allow: HashSet<char> = "的要得自由女神像作做囗".chars().collect();
        let (entries, stats) = parse_libime_zh_str(text, Some(&allow));

        // Keeps: 的(de), 的(di), 囗(guo, clamped to 0), 要得, 自由女神像, 作做
        // Skips: 錒(filtered), AC米兰(non-Mandarin), A(ASCII), 嗯(ng)
        assert_eq!(stats.entries, 6);
        assert_eq!(stats.skipped, 4);

        assert_eq!(entries[0].word, "的");
        assert_eq!(entries[0].syllables, vec![lookup_exact("de").unwrap()]);
        assert!(entries[0].cond_ln < 0.0 && entries[0].cond_ln > -0.01);

        assert_eq!(entries[1].word, "的");
        assert_eq!(entries[1].syllables, vec![lookup_exact("di").unwrap()]);
        assert!((entries[1].cond_ln - (-3.4828041 * std::f64::consts::LN_10) as f32).abs() < 1e-4);

        // Positive upstream smoothing clamped to 0.0.
        assert_eq!(entries[2].word, "囗");
        assert_eq!(entries[2].cond_ln, 0.0);

        assert_eq!(entries[3].word, "要得");
        assert_eq!(
            entries[3].syllables,
            vec![lookup_exact("yao").unwrap(), lookup_exact("de").unwrap()]
        );
        assert_eq!(entries[4].word, "自由女神像");
        assert_eq!(entries[5].word, "作做");
    }

    #[test]
    fn scores_libime_zh_entries_against_static_lm_unigrams_and_oov_floor() {
        let arpa = "\
\\data\\
ngram 1=3
ngram 2=0

\\1-grams:
-6.2719\t<unk>
-1.3517\t的\t-0.6307
-4.0000\t要得\t0.0

\\2-grams:

\\end\\
";
        let (lm_bytes, _) =
            build_lm_from_reader(Cursor::new(arpa), &LmBuildOptions::default()).unwrap();
        let lm = StaticLm::from_bytes(&lm_bytes).unwrap();

        let text = "\
的\tde\t0
的\tdi\t-3.4828
要得\tyao'de\t0
自由女神像\tzi'you'nv'shen'xiang
";
        let (parsed, _) = parse_libime_zh_str(text, None);
        let scored = score_libime_zh_entries(parsed, &lm);

        let de_ln = lm.unigram_ln(lm.word_id("的").unwrap());
        assert!((scored[0].ln_prob - de_ln).abs() < 1e-4);
        assert!(
            (scored[1].ln_prob - (de_ln - (3.4828 * std::f64::consts::LN_10) as f32)).abs() < 1e-3
        );
        assert!((scored[2].ln_prob - lm.unigram_ln(lm.word_id("要得").unwrap())).abs() < 1e-4);
        assert!((scored[3].ln_prob - (lm.unk_ln() + LIBIME_OOV_UNIGRAM_OFFSET)).abs() < 1e-4);
    }

    #[test]
    fn parses_libime_en_with_flags_and_skips_quoted_phrases() {
        let text = "\
65534 the
58386 interface
50508 abandoning flags=inflected
50270 don't
61000 GitHub
468 docker
8380 \"of new\"
";
        let (entries, stats) = parse_libime_en_str(text);
        assert_eq!(stats.entries, 6);
        assert_eq!(stats.skipped, 1);

        assert_eq!(entries[0].word, "the");
        assert!(entries[0].weight > 1.99 && entries[0].weight <= 2.0);
        assert_eq!(entries[1].word, "interface");
        assert_eq!(entries[2].word, "abandoning");
        assert_eq!(entries[3].word, "don't");
        assert_eq!(entries[4].word, "GitHub");
        assert_eq!(entries[4].code, "github");
        assert!(entries[1].weight > entries[5].weight);
    }
}
