//! Parser for Rime `.dict.yaml` dictionaries (Chinese and English) and `cn_en.txt`.
//!
//! Supports YAML header `import_tables` (recursive relative loading) and `columns`
//! (e.g. `tencent.dict.yaml`'s `[text, weight]` auto-annotated via a `CharPinyinTable`
//! using Rime's 5% polyphone weight ratio threshold).

use crate::{parse_weight, CompileError, EnEntry, ParseStats, ZhEntry};
use mei_core::syllable::{parse_pinyin_sequence, SyllableId};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Rime polyphone auto-annotation threshold: secondary readings must strictly
/// exceed `5%` of the character's maximum reading weight to participate.
const POLYPHONE_WEIGHT_RATIO: f64 = 0.05;

/// Cap on Cartesian-product syllable expansions per word during auto-annotation.
const DEFAULT_MAX_COMBINATIONS: usize = 16;

/// Single-character pinyin lookup table built from character dictionaries (e.g. `8105.dict.yaml`)
/// for auto-annotating pinyin-less word tables (e.g. `tencent.dict.yaml`).
#[derive(Debug, Default, Clone)]
pub struct CharPinyinTable {
    readings: HashMap<char, Vec<(SyllableId, f64)>>,
}

impl CharPinyinTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Populates a table from all single-character entries in `entries`.
    pub fn from_entries(entries: &[ZhEntry]) -> Self {
        let mut table = Self::new();
        for entry in entries {
            if entry.syllables.len() == 1 {
                let mut chars = entry.word.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    table.insert(ch, entry.syllables[0], entry.weight);
                }
            }
        }
        table
    }

    /// Inserts or updates a `(char, syllable)` reading, retaining the maximum weight
    /// and keeping each character's readings sorted descending by weight (then ascending by ID).
    pub fn insert(&mut self, ch: char, syl: SyllableId, weight: f64) {
        let w = if weight.is_finite() && weight >= 0.0 {
            weight
        } else {
            0.0
        };
        let list = self.readings.entry(ch).or_default();
        if let Some(existing) = list.iter_mut().find(|(s, _)| *s == syl) {
            if w > existing.1 {
                existing.1 = w;
            }
        } else {
            list.push((syl, w));
        }
        list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }

    pub fn len(&self) -> usize {
        self.readings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.readings.is_empty()
    }

    /// Borrowed slice of readings for `ch` passing the 5% polyphone ratio threshold,
    /// already ordered descending by weight (zero heap allocation).
    fn active_slice(&self, ch: char) -> &[(SyllableId, f64)] {
        let Some(list) = self.readings.get(&ch) else {
            return &[];
        };
        if list.is_empty() {
            return &[];
        }
        let max_w = list[0].1;
        if max_w <= 0.0 {
            return list;
        }
        let threshold = max_w * POLYPHONE_WEIGHT_RATIO;
        let count = list.iter().take_while(|&&(_, w)| w > threshold).count();
        &list[..count]
    }

    /// Returns readings of `ch` passing the 5% polyphone ratio threshold,
    /// ordered descending by weight (then ascending by `SyllableId`).
    pub fn active_readings(&self, ch: char) -> Vec<(SyllableId, f64)> {
        self.active_slice(ch).to_vec()
    }

    /// Auto-annotates `word` into up to `max_combinations` canonical syllable sequences.
    /// Returns an empty `Vec` if `word` is empty or any character is absent from the table.
    pub fn annotate(&self, word: &str, max_combinations: usize) -> Vec<Vec<SyllableId>> {
        if word.is_empty() || max_combinations == 0 {
            return Vec::new();
        }

        // Fast path: every character has a single active reading (98%+ of real words).
        let mut single = Vec::new();
        let mut has_polyphone = false;
        for ch in word.chars() {
            let slice = self.active_slice(ch);
            if slice.is_empty() {
                return Vec::new();
            }
            if slice.len() > 1 {
                has_polyphone = true;
                break;
            }
            single.push(slice[0].0);
        }
        if !has_polyphone {
            return vec![single];
        }

        let mut results: Vec<Vec<SyllableId>> = vec![Vec::new()];
        for ch in word.chars() {
            let choices = self.active_slice(ch);
            if choices.is_empty() {
                return Vec::new();
            }
            let mut next = Vec::with_capacity((results.len() * choices.len()).min(max_combinations));
            'outer: for prefix in &results {
                for &(syl, _) in choices {
                    let mut seq = Vec::with_capacity(prefix.len() + 1);
                    seq.extend_from_slice(prefix);
                    seq.push(syl);
                    next.push(seq);
                    if next.len() >= max_combinations {
                        break 'outer;
                    }
                }
            }
            results = next;
        }
        results
    }
}

#[derive(Debug)]
struct YamlHeader {
    import_tables: Vec<String>,
    text_col: usize,
    code_col: Option<usize>,
    weight_col: Option<usize>,
}

impl Default for YamlHeader {
    fn default() -> Self {
        Self {
            import_tables: Vec::new(),
            text_col: 0,
            code_col: Some(1),
            weight_col: Some(2),
        }
    }
}

/// Parses the optional `--- ...` YAML header and returns `(header, body_slice)`.
fn split_yaml_header<'a>(content: &'a str, source: &str) -> Result<(YamlHeader, &'a str), CompileError> {
    let content = content.trim_start_matches('\u{feff}');
    let mut header = YamlHeader::default();
    let mut saw_start = false;
    let mut in_list: Option<&'static str> = None;
    let mut columns: Vec<String> = Vec::new();

    let mut offset = 0usize;
    let mut found_end = false;
    for raw_line in content.split_inclusive('\n') {
        offset += raw_line.len();
        let line = raw_line.trim_end_matches(&['\r', '\n'][..]);
        let trimmed = line.trim();

        if !saw_start {
            if trimmed == "---" {
                saw_start = true;
            } else if trimmed == "..." {
                found_end = true;
                break;
            }
            continue;
        }

        if trimmed == "..." {
            found_end = true;
            break;
        }

        let clean = strip_yaml_comment(line).trim();
        if clean.is_empty() {
            continue;
        }

        if let Some(item) = clean.strip_prefix('-')
            && (item.is_empty() || item.starts_with(char::is_whitespace))
        {
            let val = unquote(item.trim());
            if !val.is_empty() {
                match in_list {
                    Some("import_tables") => header.import_tables.push(val.to_owned()),
                    Some("columns") => columns.push(val.to_owned()),
                    _ => {}
                }
            }
            continue;
        }

        in_list = None;
        if let Some((key, rest)) = clean.split_once(':') {
            let key = key.trim();
            let rest = rest.trim();
            match key {
                "import_tables" => {
                    if let Some(items) = parse_inline_list(rest) {
                        header.import_tables.extend(items);
                    } else if rest.is_empty() {
                        in_list = Some("import_tables");
                    }
                }
                "columns" => {
                    if let Some(items) = parse_inline_list(rest) {
                        columns.extend(items);
                    } else if rest.is_empty() {
                        in_list = Some("columns");
                    }
                }
                _ => {}
            }
        }
    }

    if saw_start && !found_end {
        return Err(CompileError::Parse(format!(
            "{source}: YAML header started with `---` but missing closing `...`"
        )));
    }

    if !columns.is_empty() {
        let mut text_col = None;
        let mut code_col = None;
        let mut weight_col = None;
        for (idx, col) in columns.iter().enumerate() {
            match col.as_str() {
                "text" => text_col = Some(idx),
                "code" => code_col = Some(idx),
                "weight" => weight_col = Some(idx),
                _ => {}
            }
        }
        header.text_col = text_col.ok_or_else(|| {
            CompileError::Parse(format!("{source}: YAML `columns` missing required `text` column"))
        })?;
        header.code_col = code_col;
        header.weight_col = weight_col;
    }

    let body = if found_end { &content[offset..] } else { content };
    Ok((header, body))
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (i, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double => return &line[..i],
            _ => {}
        }
    }
    line
}

fn unquote(s: &str) -> &str {
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn parse_inline_list(rest: &str) -> Option<Vec<String>> {
    let inner = rest.strip_prefix('[')?.strip_suffix(']')?;
    let items = inner
        .split(',')
        .map(|s| unquote(s.trim()).to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    Some(items)
}

fn resolve_import_path(base_dir: &Path, table: &str) -> PathBuf {
    let mut path = base_dir.to_path_buf();
    let mut segs = table.split('/').filter(|s| !s.is_empty()).peekable();
    while let Some(seg) = segs.next() {
        if segs.peek().is_none() && !seg.ends_with(".dict.yaml") {
            path.push(format!("{seg}.dict.yaml"));
        } else {
            path.push(seg);
        }
    }
    path
}

fn parse_zh_body(
    body: &str,
    header: &YamlHeader,
    char_table: &mut CharPinyinTable,
    out: &mut Vec<ZhEntry>,
) -> ParseStats {
    let mut stats = ParseStats::default();
    let mut parts: Vec<&str> = Vec::with_capacity(4);

    for raw_line in body.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        parts.clear();
        parts.extend(line.split('\t'));
        let Some(word) = parts
            .get(header.text_col)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && !s.is_ascii())
        else {
            stats.skipped += 1;
            continue;
        };

        let weight = match header.weight_col.and_then(|wi| parts.get(wi)).map(|s| s.trim()) {
            Some("") | None => 1.0,
            Some(ws) => match parse_weight(ws) {
                Some(w) => w,
                None => {
                    stats.skipped += 1;
                    continue;
                }
            },
        };

        if let Some(code_str) = header
            .code_col
            .and_then(|ci| parts.get(ci))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            let Some(syllables) = parse_pinyin_sequence(code_str) else {
                stats.skipped += 1;
                continue;
            };
            if syllables.len() == 1 {
                let mut chars = word.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    char_table.insert(ch, syllables[0], weight);
                }
            }
            out.push(ZhEntry {
                word: word.to_owned(),
                syllables,
                weight,
            });
            stats.entries += 1;
        } else {
            let annotated = char_table.annotate(word, DEFAULT_MAX_COMBINATIONS);
            if annotated.is_empty() {
                stats.skipped += 1;
                continue;
            }
            for syllables in annotated {
                out.push(ZhEntry {
                    word: word.to_owned(),
                    syllables,
                    weight,
                });
                stats.entries += 1;
            }
        }
    }

    stats
}

/// Parses a single Chinese Rime `.dict.yaml` string in memory (does not resolve `import_tables`).
pub fn parse_zh_yaml_str(
    content: &str,
    char_table: Option<&CharPinyinTable>,
) -> Result<(Vec<ZhEntry>, ParseStats), CompileError> {
    let (header, body) = split_yaml_header(content, "<memory>")?;
    let mut table = char_table.cloned().unwrap_or_default();
    let mut entries = Vec::new();
    let stats = parse_zh_body(body, &header, &mut table, &mut entries);
    Ok((entries, stats))
}

/// Recursively loads a Chinese Rime `.dict.yaml` file and all its `import_tables`.
///
/// Single-character entries encountered in imported tables (such as `8105.dict.yaml`)
/// automatically populate an internal `CharPinyinTable` used to auto-annotate subsequent
/// pinyin-less tables (such as `tencent.dict.yaml`).
pub fn load_zh_yaml<P: AsRef<Path>>(path: P) -> Result<(Vec<ZhEntry>, ParseStats), CompileError> {
    let mut char_table = CharPinyinTable::new();
    load_zh_yaml_with_chars(path, &mut char_table)
}

/// Recursively loads a Chinese Rime `.dict.yaml` file using (and updating) `char_table`
/// for pinyin-less tables.
pub fn load_zh_yaml_with_chars<P: AsRef<Path>>(
    path: P,
    char_table: &mut CharPinyinTable,
) -> Result<(Vec<ZhEntry>, ParseStats), CompileError> {
    let mut visited = HashSet::new();
    let mut entries = Vec::new();
    let mut stats = ParseStats::default();
    load_yaml_rec(path.as_ref(), &mut visited, &mut stats, &mut |body, header| {
        parse_zh_body(body, header, char_table, &mut entries)
    })?;
    Ok((entries, stats))
}

fn load_yaml_rec<F>(
    path: &Path,
    visited: &mut HashSet<PathBuf>,
    stats: &mut ParseStats,
    parse_body: &mut F,
) -> Result<(), CompileError>
where
    F: FnMut(&str, &YamlHeader) -> ParseStats,
{
    let canon = fs::canonicalize(path)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    if !visited.insert(canon) {
        return Ok(());
    }

    let content = fs::read_to_string(path)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    let source = path.display().to_string();
    let (header, body) = split_yaml_header(&content, &source)?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

    for table in &header.import_tables {
        let import_path = resolve_import_path(base_dir, table);
        load_yaml_rec(&import_path, visited, stats, parse_body)?;
    }

    stats.merge(parse_body(body, &header));
    Ok(())
}

fn parse_en_body(body: &str, header: &YamlHeader, out: &mut Vec<EnEntry>) -> ParseStats {
    let mut stats = ParseStats::default();
    let mut parts: Vec<&str> = Vec::with_capacity(4);
    let first_new = out.len();

    for raw_line in body.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        parts.clear();
        parts.extend(line.split('\t'));
        let Some(word) = parts.get(header.text_col).map(|s| s.trim()).filter(|s| !s.is_empty()) else {
            stats.skipped += 1;
            continue;
        };
        let code = header
            .code_col
            .and_then(|ci| parts.get(ci))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or(word);

        let weight = match header.weight_col.and_then(|wi| parts.get(wi)).map(|s| s.trim()) {
            Some("") | None => 1.0,
            Some(ws) => match parse_weight(ws) {
                Some(w) => w,
                None => {
                    stats.skipped += 1;
                    continue;
                }
            },
        };

        out.push(EnEntry {
            word: word.to_owned(),
            code: code.to_owned(),
            weight,
        });
        stats.entries += 1;
    }

    normalize_per_code_weights(&mut out[first_new..]);
    stats
}

/// Rime weights only order the variants of one code (`sort: by_weight`, e.g. `Windows 999`
/// vs `Windows 10  10`), so they are mapped into `EnEntry.weight` units by dividing by the
/// best weight of the same (case-insensitive) code: the top variant gets the default `1.0`.
fn normalize_per_code_weights(entries: &mut [EnEntry]) {
    let mut max_by_code: HashMap<String, f64> = HashMap::new();
    for e in entries.iter() {
        let m = max_by_code.entry(e.code.to_ascii_lowercase()).or_insert(0.0);
        *m = m.max(e.weight);
    }
    for e in entries.iter_mut() {
        let m = max_by_code[&e.code.to_ascii_lowercase()];
        if m > 0.0 {
            e.weight /= m;
        }
    }
}

/// Parses a single English Rime `.dict.yaml` string in memory (does not resolve `import_tables`).
pub fn parse_en_yaml_str(content: &str) -> Result<(Vec<EnEntry>, ParseStats), CompileError> {
    let (header, body) = split_yaml_header(content, "<memory>")?;
    let mut entries = Vec::new();
    let stats = parse_en_body(body, &header, &mut entries);
    Ok((entries, stats))
}

/// Recursively loads an English Rime `.dict.yaml` file (such as `melt_eng.dict.yaml`)
/// and all its `import_tables`.
pub fn load_en_yaml<P: AsRef<Path>>(path: P) -> Result<(Vec<EnEntry>, ParseStats), CompileError> {
    let mut visited = HashSet::new();
    let mut entries = Vec::new();
    let mut stats = ParseStats::default();
    load_yaml_rec(path.as_ref(), &mut visited, &mut stats, &mut |body, header| {
        parse_en_body(body, header, &mut entries)
    })?;
    Ok((entries, stats))
}

/// Parses Rime `cn_en.txt` mixed Chinese-English table text (`word\tcode[\tweight]`).
pub fn parse_cn_en_txt_str(content: &str) -> (Vec<EnEntry>, ParseStats) {
    let content = content.trim_start_matches('\u{feff}');
    let mut entries = Vec::new();
    let mut stats = ParseStats::default();

    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = line.split('\t');
        let Some(word) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
            stats.skipped += 1;
            continue;
        };
        let Some(code) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
            stats.skipped += 1;
            continue;
        };
        let weight = match parts.next().map(str::trim) {
            Some("") | None => 1.0,
            Some(ws) => match parse_weight(ws) {
                Some(w) => w,
                None => {
                    stats.skipped += 1;
                    continue;
                }
            },
        };
        entries.push(EnEntry {
            word: word.to_owned(),
            code: code.to_owned(),
            weight,
        });
        stats.entries += 1;
    }

    normalize_per_code_weights(&mut entries);
    (entries, stats)
}

/// Loads Rime `en_dicts/cn_en.txt` into `EnEntry` records.
pub fn load_cn_en_txt<P: AsRef<Path>>(path: P) -> Result<(Vec<EnEntry>, ParseStats), CompileError> {
    let content = fs::read_to_string(path)?;
    Ok(parse_cn_en_txt_str(&content))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mei_core::syllable::lookup_exact;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mei_dictc_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_zh_yaml_with_pinyin_and_skips_invalid() {
        let yaml = "\
# comment
---
name: sample
sort: by_weight
...
中国\tzhong guo\t500000
你好\tni hao
略微\tlue wei\t100
坏词\tnot_a_pinyin\t50
A\tA
";
        let (entries, stats) = parse_zh_yaml_str(yaml, None).unwrap();
        assert_eq!(stats.entries, 3);
        assert_eq!(stats.skipped, 2);
        assert_eq!(entries[0].word, "中国");
        assert_eq!(entries[0].weight, 500000.0);
        assert_eq!(
            entries[0].syllables,
            vec![lookup_exact("zhong").unwrap(), lookup_exact("guo").unwrap()]
        );
        assert_eq!(entries[1].word, "你好");
        assert_eq!(entries[1].weight, 1.0);
        assert_eq!(
            entries[2].syllables,
            vec![lookup_exact("lve").unwrap(), lookup_exact("wei").unwrap()]
        );
    }

    #[test]
    fn auto_annotates_pinyinless_dict_with_five_percent_polyphone_threshold() {
        let chars_yaml = "\
---
name: chars
...
的\tde\t1000
的\tdi\t40
长\tchang\t1000
长\tzhang\t600
大\tda\t500
";
        let (char_entries, _) = parse_zh_yaml_str(chars_yaml, None).unwrap();
        let table = CharPinyinTable::from_entries(&char_entries);

        // `的`: di is 4% <= 5%, so only `de` participates; `长`: zhang is 60% > 5%, both participate.
        let tencent_yaml = "\
---
name: tencent
columns:
  - text
  - weight
...
长大\t100
的大\t200
未知字\t50
";
        let (entries, stats) = parse_zh_yaml_str(tencent_yaml, Some(&table)).unwrap();
        assert_eq!(stats.entries, 3);
        assert_eq!(stats.skipped, 1);

        let zhangda: Vec<Vec<&str>> = entries
            .iter()
            .filter(|e| e.word == "长大")
            .map(|e| e.syllables.iter().map(|s| s.as_str()).collect())
            .collect();
        assert_eq!(zhangda, vec![vec!["chang", "da"], vec!["zhang", "da"]]);

        let deda: Vec<Vec<&str>> = entries
            .iter()
            .filter(|e| e.word == "的大")
            .map(|e| e.syllables.iter().map(|s| s.as_str()).collect())
            .collect();
        assert_eq!(deda, vec![vec!["de", "da"]]);
    }

    #[test]
    fn recursive_import_tables_populates_char_table_for_subsequent_imports() {
        let dir = temp_dir("zh_imports");
        let cn = dir.join("cn");
        fs::create_dir_all(&cn).unwrap();

        fs::write(
            cn.join("chars.dict.yaml"),
            "---\nname: chars\n...\n中\tzhong\t1000\n国\tguo\t1000\n",
        )
        .unwrap();
        fs::write(
            cn.join("words.dict.yaml"),
            "---\nname: words\ncolumns: [text, weight]\n...\n中国\t888\n",
        )
        .unwrap();
        let root = dir.join("root.dict.yaml");
        fs::write(
            &root,
            "---\nname: root\nimport_tables:\n  - cn/chars # char table\n  - cn/words # auto-annotated\n...\n",
        )
        .unwrap();

        let (entries, stats) = load_zh_yaml(&root).unwrap();
        assert_eq!(stats.entries, 3);
        assert_eq!(stats.skipped, 0);
        assert!(entries.iter().any(|e| {
            e.word == "中国"
                && e.weight == 888.0
                && e.syllables == vec![lookup_exact("zhong").unwrap(), lookup_exact("guo").unwrap()]
        }));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_en_yaml_and_cn_en_txt() {
        let en_yaml = "\
---
name: en_ext
...
iPhone\tiPhone\t999
.NET\tnet\t1
C++\tC++
Windows\tWindows\t999
Windows 11\tWindows\t11
";
        let (en_entries, en_stats) = parse_en_yaml_str(en_yaml).unwrap();
        assert_eq!(en_stats.entries, 5);
        // Rime weights only rank variants of one code: the best variant maps to `1.0`.
        assert_eq!(en_entries[0], EnEntry { word: "iPhone".into(), code: "iPhone".into(), weight: 1.0 });
        assert_eq!(en_entries[1], EnEntry { word: ".NET".into(), code: "net".into(), weight: 1.0 });
        assert_eq!(en_entries[2], EnEntry { word: "C++".into(), code: "C++".into(), weight: 1.0 });
        assert_eq!(en_entries[3].weight, 1.0);
        assert!((en_entries[4].weight - 11.0 / 999.0).abs() < 1e-9);

        let cn_en = "# comment\nX光\txguang\n打call\tdacall\n";
        let (ce_entries, ce_stats) = parse_cn_en_txt_str(cn_en);
        assert_eq!(ce_stats.entries, 2);
        assert_eq!(ce_entries[0].word, "X光");
        assert_eq!(ce_entries[0].code, "xguang");
        assert_eq!(ce_entries[1].word, "打call");
    }

    #[test]
    fn ignores_indented_comments_and_blank_lines_and_self_annotates_zh_str() {
        let en_yaml = "\
---
name: en_edge
...
   
\t
  #TODO indented comment
Rust\trust\t5
";
        let (en_entries, en_stats) = parse_en_yaml_str(en_yaml).unwrap();
        assert_eq!(en_stats.entries, 1);
        assert_eq!(en_stats.skipped, 0);
        assert_eq!(en_entries[0].word, "Rust");

        let zh_yaml = "\
---
name: zh_self
...
   
\t
  # indented comment
中\tzhong\t1000
国\tguo\t1000
中国\t\t888
";
        let (zh_entries, zh_stats) = parse_zh_yaml_str(zh_yaml, None).unwrap();
        assert_eq!(zh_stats.entries, 3);
        assert_eq!(zh_stats.skipped, 0);
        assert_eq!(zh_entries[2].word, "中国");
        assert_eq!(zh_entries[2].weight, 888.0);
        assert_eq!(
            zh_entries[2].syllables,
            vec![lookup_exact("zhong").unwrap(), lookup_exact("guo").unwrap()]
        );
    }

    #[test]
    fn missing_yaml_import_error_includes_path_context() {
        let dir = temp_dir("missing_import");
        let zh_root = dir.join("zh_root.dict.yaml");
        fs::write(&zh_root, "---\nimport_tables: [nope_zh]\n...\n").unwrap();
        let zh_err = load_zh_yaml(&zh_root).unwrap_err().to_string();
        assert!(zh_err.contains("nope_zh.dict.yaml"), "unexpected error: {zh_err}");

        let en_root = dir.join("en_root.dict.yaml");
        fs::write(&en_root, "---\nimport_tables: [nope_en]\n...\n").unwrap();
        let en_err = load_en_yaml(&en_root).unwrap_err().to_string();
        assert!(en_err.contains("nope_en.dict.yaml"), "unexpected error: {en_err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_lowercase_ascii_words_in_zh_yaml() {
        let yaml = "\
---
name: ascii_filter
...
an\tan\t100
ai\tai
zhong\tzhong\t50
中国\tZhong Guo\t200
";
        let (entries, stats) = parse_zh_yaml_str(yaml, None).unwrap();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.skipped, 3);
        assert_eq!(entries[0].word, "中国");
        assert_eq!(
            entries[0].syllables,
            vec![lookup_exact("zhong").unwrap(), lookup_exact("guo").unwrap()]
        );
    }

    #[test]
    fn cn_en_txt_treats_empty_third_column_as_default_weight() {
        let text = "X光\txguang\t\nB站\tbzhan\t  \nU盘\tupan\t5.5\n坏\thuai\tnot_num\n";
        let (entries, stats) = parse_cn_en_txt_str(text);
        assert_eq!(stats.entries, 3);
        assert_eq!(stats.skipped, 1);
        assert_eq!(entries[0].weight, 1.0);
        assert_eq!(entries[1].weight, 1.0);
        assert_eq!(entries[2].weight, 1.0);
    }

    #[test]
    fn resolve_import_path_pushes_segments_individually() {
        let base = Path::new("root");
        let p1 = resolve_import_path(base, "cn_dicts/8105");
        assert_eq!(p1, base.join("cn_dicts").join("8105.dict.yaml"));
        let comps1: Vec<_> = p1
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        assert_eq!(comps1, vec!["root", "cn_dicts", "8105.dict.yaml"]);

        let p2 = resolve_import_path(base, "en_dicts/sub/en_ext.dict.yaml");
        assert_eq!(
            p2,
            base.join("en_dicts").join("sub").join("en_ext.dict.yaml")
        );
    }
}
