//! Offline compiler for `symbols.meisym` (Greek letters, math/unit/arrow/currency
//! symbols, and Chinese-word -> Emoji mappings from OpenCC `emoji.txt`).

use crate::{write_image_atomic, CompileError};
use mei_core::format::{hash_word, serialize_image, SymEntry, SymVal, MAGIC_SYMBOLS};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, Default)]
pub struct SymbolBuildStats {
    pub entry_count: usize,
    pub value_count: usize,
    pub image_bytes: usize,
}

/// Curated Greek letters, math operators, arrows, units, and common symbols.
pub const BUILTIN_SYMBOLS: &[(&str, &[&str])] = &[
    // Greek letters (lowercase -> lowercase first; Capitalized -> uppercase first)
    ("alpha", &["α", "Α"]),
    ("Alpha", &["Α", "α"]),
    ("beta", &["β", "Β"]),
    ("Beta", &["Β", "β"]),
    ("gamma", &["γ", "Γ"]),
    ("Gamma", &["Γ", "γ"]),
    ("delta", &["δ", "Δ"]),
    ("Delta", &["Δ", "δ"]),
    ("epsilon", &["ε", "Ε"]),
    ("Epsilon", &["Ε", "ε"]),
    ("zeta", &["ζ", "Ζ"]),
    ("Zeta", &["Ζ", "ζ"]),
    ("eta", &["η", "Η"]),
    ("Eta", &["Η", "η"]),
    ("theta", &["θ", "Θ"]),
    ("Theta", &["Θ", "θ"]),
    ("iota", &["ι", "Ι"]),
    ("Iota", &["Ι", "ι"]),
    ("kappa", &["κ", "Κ"]),
    ("Kappa", &["Κ", "κ"]),
    ("lambda", &["λ", "Λ"]),
    ("Lambda", &["Λ", "λ"]),
    ("mu", &["μ", "Μ"]),
    ("Mu", &["Μ", "μ"]),
    ("nu", &["ν", "Ν"]),
    ("Nu", &["Ν", "ν"]),
    ("xi", &["ξ", "Ξ"]),
    ("Xi", &["Ξ", "ξ"]),
    ("omicron", &["ο", "Ο"]),
    ("Omicron", &["Ο", "ο"]),
    ("pi", &["π", "Π"]),
    ("Pi", &["Π", "π"]),
    ("rho", &["ρ", "Ρ"]),
    ("Rho", &["Ρ", "ρ"]),
    ("sigma", &["σ", "Σ", "ς"]),
    ("Sigma", &["Σ", "σ"]),
    ("tau", &["τ", "Τ"]),
    ("Tau", &["Τ", "τ"]),
    ("upsilon", &["υ", "Υ"]),
    ("Upsilon", &["Υ", "υ"]),
    ("phi", &["φ", "Φ", "ϕ"]),
    ("Phi", &["Φ", "φ"]),
    ("chi", &["χ", "Χ"]),
    ("Chi", &["Χ", "χ"]),
    ("psi", &["ψ", "Ψ"]),
    ("Psi", &["Ψ", "ψ"]),
    ("omega", &["ω", "Ω"]),
    ("Omega", &["Ω", "ω"]),
    // Math, logic, units, arrows, currency
    ("sqrt", &["√"]),
    ("inf", &["∞"]),
    ("infinity", &["∞"]),
    ("sum", &["∑"]),
    ("prod", &["∏"]),
    ("int", &["∫"]),
    ("pm", &["±"]),
    ("neq", &["≠"]),
    ("leq", &["≤"]),
    ("geq", &["≥"]),
    ("approx", &["≈"]),
    ("equiv", &["≡"]),
    ("prop", &["∝"]),
    ("deg", &["°", "℃"]),
    ("celsius", &["℃"]),
    ("times", &["×"]),
    ("div", &["÷"]),
    ("cdot", &["·"]),
    ("forall", &["∀"]),
    ("exists", &["∃"]),
    ("notin", &["∉"]),
    ("subset", &["⊂", "⊆"]),
    ("cup", &["∪"]),
    ("cap", &["∩"]),
    ("empty", &["∅"]),
    ("partial", &["∂"]),
    ("nabla", &["∇"]),
    ("perp", &["⊥"]),
    ("angle", &["∠"]),
    ("arrow", &["→", "←", "↑", "↓", "↔", "⇒"]),
    ("euro", &["€"]),
    ("pound", &["£"]),
    ("yen", &["¥"]),
    ("cent", &["¢"]),
    ("copy", &["©"]),
    ("reg", &["®"]),
    ("tm", &["™"]),
    // Helpful Chinese symbol group lookups (same table, zero extra mode logic)
    ("箭头", &["→", "←", "↑", "↓"]),
    ("对勾", &["✓", "✅"]),
    ("叉号", &["✗", "❌"]),
    ("星号", &["★", "☆"]),
    ("摄氏度", &["℃"]),
    ("度", &["°"]),
    ("乘号", &["×"]),
    ("除号", &["÷"]),
    ("正负", &["±"]),
    ("约等于", &["≈"]),
    ("不等于", &["≠"]),
    ("小于等于", &["≤"]),
    ("大于等于", &["≥"]),
    ("无穷", &["∞"]),
    ("根号", &["√"]),
];

/// Parses an OpenCC `emoji.txt` file (`<key>\t<key> <emoji1> <emoji2>...`) into `(key, values)` pairs.
pub fn parse_opencc_emoji_str(content: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    for raw_line in content.lines() {
        let line = raw_line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, rest)) = line.split_once('\t') else {
            continue;
        };
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        let mut vals: Vec<String> = Vec::new();
        for tok in rest.split_whitespace() {
            if tok == key || tok.is_empty() {
                continue;
            }
            if !vals.iter().any(|v| v == tok) {
                vals.push(tok.to_string());
                if vals.len() >= 3 {
                    break;
                }
            }
        }
        if !vals.is_empty() {
            out.push((key.to_string(), vals));
        }
    }
    out
}

pub fn load_opencc_emoji<P: AsRef<Path>>(path: P) -> Result<Vec<(String, Vec<String>)>, CompileError> {
    let content = fs::read_to_string(path)?;
    Ok(parse_opencc_emoji_str(&content))
}

/// Builds a binary `symbols.meisym` image from `(key, values)` pairs (merging duplicates cleanly).
pub fn build_symbols_image<I, K, V>(pairs: I) -> Result<(Vec<u8>, SymbolBuildStats), CompileError>
where
    I: IntoIterator<Item = (K, V)>,
    K: Into<String>,
    V: IntoIterator,
    V::Item: Into<String>,
{
    let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (k, vals) in pairs {
        let key = k.into();
        if key.is_empty() || key.len() > u16::MAX as usize {
            continue;
        }
        let bucket = map.entry(key).or_default();
        for raw_v in vals {
            let v = raw_v.into();
            if v.is_empty() || v.len() > u16::MAX as usize {
                continue;
            }
            if !bucket.iter().any(|existing| existing == &v) {
                bucket.push(v);
            }
        }
    }
    map.retain(|_, v| !v.is_empty());

    let mut hashed: Vec<(u64, String, Vec<String>)> = map
        .into_iter()
        .map(|(k, v)| (hash_word(&k), k, v))
        .collect();
    hashed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut entries: Vec<SymEntry> = Vec::with_capacity(hashed.len());
    let mut sym_vals: Vec<SymVal> = Vec::new();
    let mut strings: Vec<u8> = Vec::new();

    for (h, key, vals) in hashed {
        let key_off = u32::try_from(strings.len())
            .map_err(|_| CompileError::InvalidInput("symbol string pool exceeds 4GB".into()))?;
        strings.extend_from_slice(key.as_bytes());
        let val_off = u32::try_from(sym_vals.len())
            .map_err(|_| CompileError::InvalidInput("symbol value table overflow".into()))?;
        let count = vals.len().min(u16::MAX as usize);
        for v in vals.into_iter().take(count) {
            let str_off = u32::try_from(strings.len())
                .map_err(|_| CompileError::InvalidInput("symbol string pool exceeds 4GB".into()))?;
            strings.extend_from_slice(v.as_bytes());
            sym_vals.push(SymVal {
                str_off,
                str_len: v.len() as u16,
                _pad: 0,
            });
        }
        entries.push(SymEntry {
            key_hash: h,
            key_off,
            val_off,
            key_len: key.len() as u16,
            val_count: count as u16,
            _pad: 0,
        });
    }

    let bytes = serialize_image(
        MAGIC_SYMBOLS,
        0,
        &[
            bytemuck::cast_slice(&entries),
            bytemuck::cast_slice(&sym_vals),
            &strings,
        ],
    );
    let stats = SymbolBuildStats {
        entry_count: entries.len(),
        value_count: sym_vals.len(),
        image_bytes: bytes.len(),
    };
    Ok((bytes, stats))
}

/// Compiles `BUILTIN_SYMBOLS` + optional OpenCC `emoji.txt` directly to `out_path` atomically.
pub fn write_symbols_image<P: AsRef<Path>>(
    out_path: P,
    emoji_txt: Option<&Path>,
) -> Result<SymbolBuildStats, CompileError> {
    let mut pairs: Vec<(String, Vec<String>)> = BUILTIN_SYMBOLS
        .iter()
        .map(|&(k, vs)| {
            (
                k.to_string(),
                vs.iter().map(|&s| s.to_string()).collect::<Vec<_>>(),
            )
        })
        .collect();
    if let Some(p) = emoji_txt
        && p.is_file()
    {
        pairs.extend(load_opencc_emoji(p)?);
    }
    let (bytes, stats) = build_symbols_image(pairs)?;
    write_image_atomic(out_path.as_ref(), &bytes)?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mei_core::symbols::SymbolTable;

    #[test]
    fn roundtrip_builtin_and_opencc_emoji() {
        let sample = "# comment\n开心\t开心 😄 😃\n笑哭\t笑哭 😂\nok\tok 👌\n";
        let mut pairs: Vec<(String, Vec<String>)> = BUILTIN_SYMBOLS
            .iter()
            .map(|&(k, vs)| (k.to_string(), vs.iter().map(|s| (*s).to_string()).collect()))
            .collect();
        pairs.extend(parse_opencc_emoji_str(sample));

        let (bytes, stats) = build_symbols_image(pairs).unwrap();
        assert!(stats.entry_count >= BUILTIN_SYMBOLS.len());
        let table = SymbolTable::from_bytes(&bytes).unwrap();
        assert_eq!(table.lookup("alpha").collect::<Vec<_>>(), vec!["α", "Α"]);
        assert_eq!(table.lookup("Alpha").collect::<Vec<_>>(), vec!["Α", "α"]);
        assert_eq!(table.lookup("开心").collect::<Vec<_>>(), vec!["😄", "😃"]);
        assert_eq!(table.lookup("笑哭").collect::<Vec<_>>(), vec!["😂"]);
        assert_eq!(table.lookup("ok").collect::<Vec<_>>(), vec!["👌"]);
        assert!(table.lookup("nonexistent_key").next().is_none());
    }
}
