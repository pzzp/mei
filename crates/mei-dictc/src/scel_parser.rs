//! Binary parser for Sogou `.scel` cell dictionaries.

use crate::{CompileError, ParseStats, ZhEntry};
use mei_core::syllable::{lookup_exact, SyllableId};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const PINYIN_TABLE_OFFSET: usize = 0x1540;
const WORD_SECTION_OFFSET: usize = 0x2628;
const SCEL_MAGIC_PREFIX: [u8; 4] = [0x40, 0x15, 0x00, 0x00];
const SCEL_MAGIC_TAIL: [u8; 3] = [0x43, 0x53, 0x01];
const PINYIN_TABLE_HEADER: [u8; 4] = [0x9D, 0x01, 0x00, 0x00];

/// Parses a complete `.scel` binary buffer into `ZhEntry` items.
pub fn parse_scel_bytes(bytes: &[u8]) -> Result<(Vec<ZhEntry>, ParseStats), CompileError> {
    if bytes.len() < WORD_SECTION_OFFSET {
        return Err(CompileError::Parse(format!(
            "scel file too short: {} bytes (minimum {})",
            bytes.len(),
            WORD_SECTION_OFFSET
        )));
    }
    if bytes[0..4] != SCEL_MAGIC_PREFIX
        || (bytes[4] != 0x44 && bytes[4] != 0x45)
        || bytes[5..8] != SCEL_MAGIC_TAIL
    {
        return Err(CompileError::Parse("invalid scel header magic".into()));
    }
    if bytes[PINYIN_TABLE_OFFSET..PINYIN_TABLE_OFFSET + 4] != PINYIN_TABLE_HEADER {
        return Err(CompileError::Parse(
            "invalid scel pinyin table header at 0x1540".into(),
        ));
    }

    // 1. Parse pinyin index table in `0x1544..0x2628`.
    let mut pinyin_table: HashMap<u16, SyllableId> = HashMap::with_capacity(420);
    let mut pos = PINYIN_TABLE_OFFSET + 4;
    while pos + 4 <= WORD_SECTION_OFFSET {
        let idx = read_u16_le(bytes, pos);
        let byte_len = read_u16_le(bytes, pos + 2) as usize;
        pos += 4;
        if byte_len == 0 {
            break;
        }
        if !byte_len.is_multiple_of(2) || pos + byte_len > WORD_SECTION_OFFSET {
            return Err(CompileError::Parse(format!(
                "scel pinyin entry at offset {pos:#x} has invalid length {byte_len}"
            )));
        }
        let raw_py = decode_utf16le(&bytes[pos..pos + byte_len])?;
        pos += byte_len;

        let py_lc = raw_py.trim().to_ascii_lowercase();
        if let Some(syl) = lookup_exact(&py_lc) {
            pinyin_table.insert(idx, syl);
        }
    }

    // 2. Parse homophone word groups starting at `0x2628`.
    let mut entries = Vec::new();
    let mut stats = ParseStats::default();
    let mut pos = WORD_SECTION_OFFSET;

    while pos + 4 <= bytes.len() {
        let same_count = read_u16_le(bytes, pos) as usize;
        let py_byte_len = read_u16_le(bytes, pos + 2) as usize;
        pos += 4;

        if same_count == 0 && py_byte_len == 0 {
            break;
        }
        if !py_byte_len.is_multiple_of(2) || pos + py_byte_len > bytes.len() {
            return Err(CompileError::Parse(format!(
                "scel pinyin index list at offset {pos:#x} truncated or unaligned"
            )));
        }

        let py_count = py_byte_len / 2;
        let mut syllables = if py_count > 0 {
            Some(Vec::with_capacity(py_count))
        } else {
            None
        };
        for i in 0..py_count {
            let py_idx = read_u16_le(bytes, pos + i * 2);
            if let Some(ref mut seq) = syllables {
                if let Some(&syl) = pinyin_table.get(&py_idx) {
                    seq.push(syl);
                } else {
                    syllables = None;
                }
            }
        }
        pos += py_byte_len;

        for _ in 0..same_count {
            if pos + 2 > bytes.len() {
                return Err(CompileError::Parse(format!(
                    "scel word length truncated at offset {pos:#x}"
                )));
            }
            let word_byte_len = read_u16_le(bytes, pos) as usize;
            pos += 2;
            if !word_byte_len.is_multiple_of(2) || pos + word_byte_len > bytes.len() {
                return Err(CompileError::Parse(format!(
                    "scel word payload truncated at offset {pos:#x}"
                )));
            }
            let word = decode_utf16le(&bytes[pos..pos + word_byte_len])?;
            pos += word_byte_len;

            if pos + 2 > bytes.len() {
                return Err(CompileError::Parse(format!(
                    "scel extension length truncated at offset {pos:#x}"
                )));
            }
            let ext_len = read_u16_le(bytes, pos) as usize;
            pos += 2;
            if pos + ext_len > bytes.len() {
                return Err(CompileError::Parse(format!(
                    "scel extension payload truncated at offset {pos:#x}"
                )));
            }
            let weight = if ext_len >= 2 {
                read_u16_le(bytes, pos) as f64
            } else {
                1.0
            };
            pos += ext_len;

            if let Some(ref syls) = syllables
                && !word.is_empty()
            {
                entries.push(ZhEntry {
                    word,
                    syllables: syls.clone(),
                    weight,
                });
                stats.entries += 1;
            } else {
                stats.skipped += 1;
            }
        }
    }

    Ok((entries, stats))
}

/// Reads and parses a `.scel` file from disk.
pub fn load_scel<P: AsRef<Path>>(path: P) -> Result<(Vec<ZhEntry>, ParseStats), CompileError> {
    let bytes = fs::read(path)?;
    parse_scel_bytes(&bytes)
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn decode_utf16le(bytes: &[u8]) -> Result<String, CompileError> {
    let (chunks, _) = bytes.as_chunks::<2>();
    let units = chunks.iter().map(|&c| u16::from_le_bytes(c));
    let mut out = String::with_capacity(bytes.len() / 2);
    for decoded in char::decode_utf16(units) {
        let ch = decoded.map_err(|_| CompileError::Parse("invalid UTF-16LE sequence in scel".into()))?;
        if ch != '\0' {
            out.push(ch);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_utf16le(s: &str) -> Vec<u8> {
        let mut out = Vec::new();
        for u in s.encode_utf16() {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out
    }

    type ScelGroup<'a> = (&'a [u16], &'a [(&'a str, Option<u16>)]);

    fn build_synthetic_scel(variant: u8, pinyin: &[(u16, &str)], groups: &[ScelGroup<'_>]) -> Vec<u8> {
        let mut buf = vec![0u8; WORD_SECTION_OFFSET];
        buf[0..4].copy_from_slice(&SCEL_MAGIC_PREFIX);
        buf[4] = variant;
        buf[5..8].copy_from_slice(&SCEL_MAGIC_TAIL);
        buf[PINYIN_TABLE_OFFSET..PINYIN_TABLE_OFFSET + 4].copy_from_slice(&PINYIN_TABLE_HEADER);

        let mut pos = PINYIN_TABLE_OFFSET + 4;
        for &(idx, py) in pinyin {
            let py_bytes = encode_utf16le(py);
            buf[pos..pos + 2].copy_from_slice(&idx.to_le_bytes());
            buf[pos + 2..pos + 4].copy_from_slice(&(py_bytes.len() as u16).to_le_bytes());
            pos += 4;
            buf[pos..pos + py_bytes.len()].copy_from_slice(&py_bytes);
            pos += py_bytes.len();
        }

        for &(py_ids, words) in groups {
            buf.extend_from_slice(&(words.len() as u16).to_le_bytes());
            buf.extend_from_slice(&((py_ids.len() * 2) as u16).to_le_bytes());
            for &id in py_ids {
                buf.extend_from_slice(&id.to_le_bytes());
            }
            for &(word, freq) in words {
                let w_bytes = encode_utf16le(word);
                buf.extend_from_slice(&(w_bytes.len() as u16).to_le_bytes());
                buf.extend_from_slice(&w_bytes);
                match freq {
                    Some(f) => {
                        // Standard Sogou 10-byte extension payload with u16 freq at offset 0.
                        buf.extend_from_slice(&10u16.to_le_bytes());
                        buf.extend_from_slice(&f.to_le_bytes());
                        buf.extend_from_slice(&[0u8; 8]);
                    }
                    None => {
                        buf.extend_from_slice(&0u16.to_le_bytes());
                    }
                }
            }
        }
        buf
    }

    #[test]
    fn decodes_synthetic_scel_with_aliases_and_frequencies() {
        let scel = build_synthetic_scel(
            0x44,
            &[(0, "zhong"), (1, "guo"), (2, "lue"), (3, "wei"), (4, "invalid_py")],
            &[
                (&[0, 1], &[("中国", Some(3200)), ("忠国", Some(12))]),
                (&[2, 3], &[("略微", None)]),
                (&[4], &[("跳过词", Some(99))]),
            ],
        );

        let (entries, stats) = parse_scel_bytes(&scel).unwrap();
        assert_eq!(stats.entries, 3);
        assert_eq!(stats.skipped, 1);

        assert_eq!(entries[0].word, "中国");
        assert_eq!(entries[0].weight, 3200.0);
        assert_eq!(
            entries[0].syllables,
            vec![lookup_exact("zhong").unwrap(), lookup_exact("guo").unwrap()]
        );

        assert_eq!(entries[1].word, "忠国");
        assert_eq!(entries[1].weight, 12.0);

        assert_eq!(entries[2].word, "略微");
        assert_eq!(entries[2].weight, 1.0);
        assert_eq!(
            entries[2].syllables,
            vec![lookup_exact("lve").unwrap(), lookup_exact("wei").unwrap()]
        );
    }

    #[test]
    fn accepts_0x45_variant_and_rejects_bad_magic() {
        let scel = build_synthetic_scel(0x45, &[(0, "ce"), (1, "shi")], &[(&[0, 1], &[("测试", Some(7))])]);
        let (entries, _) = parse_scel_bytes(&scel).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].word, "测试");

        let mut bad = scel;
        bad[0] = 0x00;
        assert!(matches!(parse_scel_bytes(&bad), Err(CompileError::Parse(_))));
    }
}
