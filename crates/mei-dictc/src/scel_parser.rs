//! Binary parser for Sogou `.scel` cell dictionaries.

use crate::{CompileError, ParseStats, ZhEntry};
use mei_core::syllable::{lookup_exact, SyllableId};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const PINYIN_TABLE_OFFSET: usize = 0x1540;
const WORD_SECTION_OFFSET_V44: usize = 0x2628;
const WORD_SECTION_OFFSET_V45: usize = 0x26C4;
const MIN_PINYIN_ENTRY_BYTES: usize = 6;
const MAX_SCEL_SYLLABLES: usize = 64;
const SCEL_MAGIC_PREFIX: [u8; 4] = [0x40, 0x15, 0x00, 0x00];
const SCEL_MAGIC_TAIL: [u8; 3] = [0x43, 0x53, 0x01];

/// Parses a complete `.scel` binary buffer into `ZhEntry` items.
pub fn parse_scel_bytes(bytes: &[u8]) -> Result<(Vec<ZhEntry>, ParseStats), CompileError> {
    if bytes.len() < 8 {
        return Err(CompileError::Parse(format!(
            "scel file too short: {} bytes",
            bytes.len()
        )));
    }
    if bytes[0..4] != SCEL_MAGIC_PREFIX || bytes[5..8] != SCEL_MAGIC_TAIL {
        return Err(CompileError::Parse("invalid scel header magic".into()));
    }
    let word_section_offset = match bytes[4] {
        0x44 => WORD_SECTION_OFFSET_V44,
        0x45 => WORD_SECTION_OFFSET_V45,
        v => {
            return Err(CompileError::Parse(format!(
                "unsupported scel format variant: {v:#x}"
            )));
        }
    };
    if bytes.len() < word_section_offset {
        return Err(CompileError::Parse(format!(
            "scel file too short: {} bytes (minimum {word_section_offset:#x})",
            bytes.len()
        )));
    }

    let py_table_count = read_u32_le(bytes, PINYIN_TABLE_OFFSET) as usize;
    let max_py_entries =
        (word_section_offset - (PINYIN_TABLE_OFFSET + 4)) / MIN_PINYIN_ENTRY_BYTES;
    if py_table_count == 0 || py_table_count > max_py_entries {
        return Err(CompileError::Parse(format!(
            "invalid scel pinyin table count {py_table_count} at 0x1540"
        )));
    }

    // 1. Parse pinyin index table in `0x1544..word_section_offset`.
    let mut pinyin_table: HashMap<u16, SyllableId> = HashMap::with_capacity(py_table_count);
    let mut pos = PINYIN_TABLE_OFFSET + 4;
    while let Some(header_end) = pos.checked_add(4)
        && header_end <= word_section_offset
    {
        let idx = read_u16_le(bytes, pos);
        let byte_len = read_u16_le(bytes, pos + 2) as usize;
        pos = header_end;
        if byte_len == 0 {
            break;
        }
        let Some(entry_end) = pos
            .checked_add(byte_len)
            .filter(|&end| end <= word_section_offset)
        else {
            return Err(CompileError::Parse(format!(
                "scel pinyin entry at offset {pos:#x} exceeds pinyin section ({byte_len} bytes)"
            )));
        };
        if !byte_len.is_multiple_of(2) {
            return Err(CompileError::Parse(format!(
                "scel pinyin entry at offset {pos:#x} has odd length {byte_len}"
            )));
        }
        let raw_py = decode_utf16le(&bytes[pos..entry_end])?;
        pos = entry_end;

        let py_lc = raw_py.trim().to_ascii_lowercase();
        if let Some(syl) = lookup_exact(&py_lc) {
            pinyin_table.insert(idx, syl);
        }
    }

    // 2. Parse homophone word groups starting at `word_section_offset`.
    let mut entries = Vec::new();
    let mut stats = ParseStats::default();
    let mut pos = word_section_offset;

    while let Some(group_hdr_end) = pos.checked_add(4)
        && group_hdr_end <= bytes.len()
    {
        let same_count = read_u16_le(bytes, pos) as usize;
        let py_byte_len = read_u16_le(bytes, pos + 2) as usize;
        pos = group_hdr_end;

        if same_count == 0 && py_byte_len == 0 {
            break;
        }
        let Some(py_end) = pos.checked_add(py_byte_len).filter(|&end| end <= bytes.len()) else {
            return Err(CompileError::Parse(format!(
                "scel pinyin index list at offset {pos:#x} truncated"
            )));
        };
        if !py_byte_len.is_multiple_of(2) {
            return Err(CompileError::Parse(format!(
                "scel pinyin index list at offset {pos:#x} unaligned ({py_byte_len} bytes)"
            )));
        }

        let py_count = py_byte_len / 2;
        let syllables = if py_count > 0 && py_count <= MAX_SCEL_SYLLABLES {
            let mut seq = Vec::with_capacity(py_count);
            for &chunk in bytes[pos..py_end].as_chunks::<2>().0 {
                let py_idx = u16::from_le_bytes(chunk);
                let Some(&syl) = pinyin_table.get(&py_idx) else {
                    seq.clear();
                    break;
                };
                seq.push(syl);
            }
            (seq.len() == py_count).then_some(seq)
        } else {
            None
        };
        pos = py_end;

        for _ in 0..same_count {
            let Some(wlen_end) = pos.checked_add(2).filter(|&end| end <= bytes.len()) else {
                return Err(CompileError::Parse(format!(
                    "scel word length truncated at offset {pos:#x}"
                )));
            };
            let word_byte_len = read_u16_le(bytes, pos) as usize;
            pos = wlen_end;

            let Some(word_end) = pos
                .checked_add(word_byte_len)
                .filter(|&end| end <= bytes.len())
            else {
                return Err(CompileError::Parse(format!(
                    "scel word payload truncated at offset {pos:#x}"
                )));
            };
            if !word_byte_len.is_multiple_of(2) {
                return Err(CompileError::Parse(format!(
                    "scel word payload at offset {pos:#x} unaligned ({word_byte_len} bytes)"
                )));
            }
            let word = if syllables.is_some() {
                decode_utf16le(&bytes[pos..word_end])?
            } else {
                String::new()
            };
            pos = word_end;

            let Some(elen_end) = pos.checked_add(2).filter(|&end| end <= bytes.len()) else {
                return Err(CompileError::Parse(format!(
                    "scel extension length truncated at offset {pos:#x}"
                )));
            };
            let ext_len = read_u16_le(bytes, pos) as usize;
            pos = elen_end;

            let Some(ext_end) = pos.checked_add(ext_len).filter(|&end| end <= bytes.len()) else {
                return Err(CompileError::Parse(format!(
                    "scel extension payload truncated at offset {pos:#x}"
                )));
            };
            let weight = if ext_len >= 2 {
                read_u16_le(bytes, pos) as f64
            } else {
                1.0
            };
            pos = ext_end;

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

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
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
        let word_section_offset = if variant == 0x45 {
            WORD_SECTION_OFFSET_V45
        } else {
            WORD_SECTION_OFFSET_V44
        };
        let py_table_count: u32 = if variant == 0x45 { 439 } else { 413 };

        let mut buf = vec![0u8; word_section_offset];
        buf[0..4].copy_from_slice(&SCEL_MAGIC_PREFIX);
        buf[4] = variant;
        buf[5..8].copy_from_slice(&SCEL_MAGIC_TAIL);
        buf[PINYIN_TABLE_OFFSET..PINYIN_TABLE_OFFSET + 4]
            .copy_from_slice(&py_table_count.to_le_bytes());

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
        // Fill 0x1544..0x2628 so the 26 extra single-letter entries sit at real 0x2628..0x26C4
        // and the word section begins strictly at 0x26C4.
        let filler = "x".repeat((WORD_SECTION_OFFSET_V44 - (PINYIN_TABLE_OFFSET + 4) - 8 - 10 - 4) / 2);
        let mut pinyin: Vec<(u16, String)> = vec![
            (0, "ce".into()),
            (1, "shi".into()),
            (2, filler),
        ];
        for (i, ch) in ('a'..='z').enumerate() {
            pinyin.push((413 + i as u16, ch.to_string()));
        }
        let py_refs: Vec<(u16, &str)> = pinyin.iter().map(|(id, s)| (*id, s.as_str())).collect();

        let scel = build_synthetic_scel(
            0x45,
            &py_refs,
            &[
                (&[0, 1], &[("测试", Some(7))]),
                (&[413], &[("啊", Some(5))]),
            ],
        );
        let (entries, stats) = parse_scel_bytes(&scel).unwrap();
        assert_eq!(stats.entries, 2);
        assert_eq!(entries[0].word, "测试");
        assert_eq!(
            entries[0].syllables,
            vec![lookup_exact("ce").unwrap(), lookup_exact("shi").unwrap()]
        );
        assert_eq!(entries[1].word, "啊");
        assert_eq!(entries[1].syllables, vec![lookup_exact("a").unwrap()]);

        // A 0x45 file truncated to the 0x44 word-section offset (0x2628) must fail.
        assert!(matches!(
            parse_scel_bytes(&scel[..WORD_SECTION_OFFSET_V44]),
            Err(CompileError::Parse(_))
        ));

        let mut bad_magic = scel.clone();
        bad_magic[0] = 0x00;
        assert!(matches!(
            parse_scel_bytes(&bad_magic),
            Err(CompileError::Parse(_))
        ));

        let mut bad_variant = scel;
        bad_variant[4] = 0x46;
        assert!(matches!(
            parse_scel_bytes(&bad_variant),
            Err(CompileError::Parse(_))
        ));
    }

    #[test]
    fn rejects_truncated_and_malformed_scel() {
        assert!(matches!(
            parse_scel_bytes(&[0u8; 4]),
            Err(CompileError::Parse(_))
        ));

        let valid = build_synthetic_scel(
            0x44,
            &[(0, "zhong"), (1, "guo")],
            &[(&[0, 1], &[("中国", Some(10))])],
        );

        // Zero and absurdly large pinyin table counts at 0x1540.
        let mut zero_count = valid.clone();
        zero_count[PINYIN_TABLE_OFFSET..PINYIN_TABLE_OFFSET + 4].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            parse_scel_bytes(&zero_count),
            Err(CompileError::Parse(_))
        ));

        let mut huge_count = valid.clone();
        huge_count[PINYIN_TABLE_OFFSET..PINYIN_TABLE_OFFSET + 4]
            .copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            parse_scel_bytes(&huge_count),
            Err(CompileError::Parse(_))
        ));

        // Pinyin table entry claiming length past word_section_offset.
        let mut bad_py_len = valid.clone();
        bad_py_len[PINYIN_TABLE_OFFSET + 6..PINYIN_TABLE_OFFSET + 8]
            .copy_from_slice(&0xFFFEu16.to_le_bytes());
        assert!(matches!(
            parse_scel_bytes(&bad_py_len),
            Err(CompileError::Parse(_))
        ));

        // Truncated inside word group (missing extension payload bytes).
        assert!(matches!(
            parse_scel_bytes(&valid[..valid.len() - 3]),
            Err(CompileError::Parse(_))
        ));
        // Truncated inside word payload.
        assert!(matches!(
            parse_scel_bytes(&valid[..WORD_SECTION_OFFSET_V44 + 11]),
            Err(CompileError::Parse(_))
        ));
        // Odd py_byte_len in word group.
        let mut odd_py = valid;
        odd_py[WORD_SECTION_OFFSET_V44 + 2..WORD_SECTION_OFFSET_V44 + 4]
            .copy_from_slice(&3u16.to_le_bytes());
        assert!(matches!(
            parse_scel_bytes(&odd_py),
            Err(CompileError::Parse(_))
        ));
    }

    #[test]
    fn skips_oversized_syllable_group_and_continues() {
        let too_many = vec![0u16; MAX_SCEL_SYLLABLES + 1];
        let scel = build_synthetic_scel(
            0x44,
            &[(0, "zhong"), (1, "guo")],
            &[
                (&too_many, &[("超长拼音词一", Some(10)), ("超长拼音词二", Some(20))]),
                (&[0, 1], &[("中国", Some(99))]),
            ],
        );

        let (entries, stats) = parse_scel_bytes(&scel).unwrap();
        assert_eq!(stats.skipped, 2);
        assert_eq!(stats.entries, 1);
        assert_eq!(entries[0].word, "中国");
    }
}
