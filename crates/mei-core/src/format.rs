//! Shared zero-copy binary image format (little-endian, 8-byte aligned sections,
//! CRC32 checksum) used by Chinese dictionaries, English dictionaries, and 3-gram LM.

use bytemuck::{Pod, Zeroable};
use crc32fast::Hasher;
use memmap2::Mmap;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::BuildHasherDefault;
use std::path::Path;

/// Fast non-cryptographic hasher for hot-path maps/sets, mostly keyed by values that are
/// already `hash_word` outputs (zero external crates).
#[derive(Default)]
pub(crate) struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.wrapping_mul(0x517c_c1b7_2722_0a95) ^ (b as u64);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ i;
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ (i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ (i as u64);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ (i as u64);
    }
}

pub(crate) type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;
pub(crate) type FastHashSet<K> = HashSet<K, BuildHasherDefault<FastHasher>>;

#[cfg(not(target_endian = "little"))]
compile_error!("mei-core binary images assume a little-endian host");

pub const FORMAT_VERSION: u32 = 1;
pub const MAGIC_ZH_DICT: [u8; 8] = *b"MEIZHD01";
pub const MAGIC_EN_DICT: [u8; 8] = *b"MEIEND01";
pub const MAGIC_LM: [u8; 8] = *b"MEILM002";
pub const MAGIC_SYMBOLS: [u8; 8] = *b"MEISYM01";

/// Flag bit 0 in `ImageHeader.flags`: marks an extension/third-party dictionary.
pub const FLAG_EXTENSION_DICT: u32 = 1 << 0;

/// Flag bit 1 in `ImageHeader.flags`: marks a Chinese dictionary whose posting scores
/// are calibrated directly against `StaticLm` (`ln P(word) + ln P(reading | word)`).
pub const FLAG_LM_CALIBRATED: u32 = 1 << 1;

/// Quantization scale for natural-log probabilities stored in `i16`.
/// Covers `ln(P)` in `[-32.7, +32.7]` with `0.001` resolution.
pub const PROB_SCALE: f32 = 1000.0;

#[inline]
pub fn quantize_ln(ln_p: f32) -> i16 {
    assert!(
        ln_p.is_finite(),
        "quantize_ln requires finite log-prob, got {ln_p}"
    );
    (ln_p * PROB_SCALE).clamp(-32_000.0, 32_000.0).round() as i16
}

#[inline]
pub fn dequantize_ln(q: i16) -> f32 {
    q as f32 / PROB_SCALE
}

/// Numerically stable `ln(exp(a) + exp(b))` shared across LM mixture and user memory.
#[inline]
pub(crate) fn log_add_exp(a: f32, b: f32) -> f32 {
    let hi = a.max(b);
    let lo = a.min(b);
    hi + (lo - hi).exp().ln_1p()
}

/// Deterministic 64-bit hash for UTF-8 word text (FNV-1a 64 + SplitMix64 avalanche).
/// Shared across dicts, static LM, and user memory so layers stay 100% decoupled.
#[inline]
pub fn hash_word(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Maps ASCII characters supported in `EnTrieNode.child_bitmap` to bit indices `0..42`.
#[inline]
pub fn en_char_to_bit(b: u8) -> Option<u32> {
    match b.to_ascii_lowercase() {
        b'a'..=b'z' => Some((b.to_ascii_lowercase() - b'a') as u32),
        b'0'..=b'9' => Some(26 + (b - b'0') as u32),
        b'-' => Some(36),
        b'+' => Some(37),
        b'.' => Some(38),
        b'_' => Some(39),
        b'\'' => Some(40),
        b'#' => Some(41),
        _ => None,
    }
}

pub const EN_ALPHABET_SIZE: u32 = 42;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ImageHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub section_count: u32,
    pub file_size: u64,
    pub checksum: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SectionDesc {
    pub offset: u64,
    pub len: u64,
}

/// Word payload shared by Chinese and English dictionaries.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Posting {
    pub str_off: u32,
    pub str_len: u16,
    pub log_prob_q: i16,
}

/// Flat BFS-laid Chinese syllable trie node (children live contiguously at
/// `nodes[children_off .. children_off + children_len]`, sorted by `syllable_id`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ZhTrieNode {
    pub syllable_id: u16,
    pub postings_len: u16,
    pub children_len: u16,
    pub _pad: u16,
    pub children_off: u32,
    pub postings_off: u32,
}

/// Sorted initial-letter shortcut entry for fast multi-character pure jianpin.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct InitialEntry {
    pub key: u64,
    pub postings_off: u32,
    pub postings_len: u16,
    pub _pad: u16,
}

/// Flat bitmap ASCII trie node for English words and tech terms (24 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct EnTrieNode {
    pub child_bitmap: u64,
    pub children_off: u32,
    pub postings_off: u32,
    pub postings_len: u16,
    pub _pad: u16,
    pub _pad2: u32,
}

/// Quantized probability and Katz/KN backoff weight in static n-gram LM
/// (shared by 1-gram and 2-gram tables).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LmUnigram {
    pub log_prob_q: i16,
    pub backoff_q: i16,
}

/// Quantized 2-gram probability and 3-gram backoff weight (`(prev, curr) -> prob, bo`).
pub type LmBigram = LmUnigram;

/// Sorted symbol/emoji mapping entry in `symbols.meisym` (24 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SymEntry {
    pub key_hash: u64,
    pub key_off: u32,
    pub val_off: u32,
    pub key_len: u16,
    pub val_count: u16,
    pub _pad: u32,
}

/// Single UTF-8 symbol/emoji payload slice in `symbols.meisym` (8 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SymVal {
    pub str_off: u32,
    pub str_len: u16,
    pub _pad: u16,
}

#[derive(Debug)]
pub enum FormatError {
    Io(std::io::Error),
    InvalidHeader(&'static str),
    UnsupportedVersion(u32),
    InvalidSection(&'static str),
    ChecksumMismatch { expected: u32, actual: u32 },
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidHeader(msg) => write!(f, "invalid image header: {msg}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported image version: {v}"),
            Self::InvalidSection(msg) => write!(f, "invalid image section: {msg}"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, "checksum mismatch: expected {expected:#010x}, got {actual:#010x}")
            }
        }
    }
}

impl std::error::Error for FormatError {}

impl From<std::io::Error> for FormatError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

enum Backing {
    Mmap(Mmap),
    /// 8-byte aligned owned buffer for in-memory tests and builds.
    Owned { words: Vec<u64>, byte_len: usize },
}

impl Backing {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned { words, byte_len } => &bytemuck::cast_slice(words)[..*byte_len],
        }
    }
}

/// Validated zero-copy binary image backed by either `mmap` or an 8-byte-aligned buffer.
pub struct MappedImage {
    backing: Backing,
    flags: u32,
    sections: Vec<SectionDesc>,
}

const CHECKSUM_OFFSET: usize = std::mem::offset_of!(ImageHeader, checksum);

impl MappedImage {
    pub fn open<P: AsRef<Path>>(
        path: P,
        expected_magic: [u8; 8],
        expected_sections: usize,
    ) -> Result<Self, FormatError> {
        #[cfg(windows)]
        let file = {
            use std::os::windows::fs::OpenOptionsExt;
            // FILE_SHARE_READ (1): allow concurrent readers while preventing in-place
            // overwrite/truncation while memory-mapped.
            std::fs::OpenOptions::new()
                .read(true)
                .share_mode(1)
                .open(path)?
        };
        #[cfg(not(windows))]
        let file = std::fs::File::open(path)?;
        // SAFETY: read-only mapping of an immutable compiled dictionary/LM image.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_backing(Backing::Mmap(mmap), expected_magic, expected_sections)
    }

    pub fn from_bytes(
        bytes: &[u8],
        expected_magic: [u8; 8],
        expected_sections: usize,
    ) -> Result<Self, FormatError> {
        let word_len = bytes.len().div_ceil(8);
        let mut words = vec![0u64; word_len];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
        dst[..bytes.len()].copy_from_slice(bytes);
        Self::from_backing(
            Backing::Owned {
                words,
                byte_len: bytes.len(),
            },
            expected_magic,
            expected_sections,
        )
    }

    fn from_backing(
        backing: Backing,
        expected_magic: [u8; 8],
        expected_sections: usize,
    ) -> Result<Self, FormatError> {
        let bytes = backing.as_bytes();
        let hdr_size = std::mem::size_of::<ImageHeader>();
        let sec_size = std::mem::size_of::<SectionDesc>();
        let table_end = hdr_size + expected_sections * sec_size;

        if bytes.len() < table_end {
            return Err(FormatError::InvalidHeader("image shorter than header"));
        }
        let header: &ImageHeader = bytemuck::try_from_bytes(&bytes[..hdr_size])
            .map_err(|_| FormatError::InvalidHeader("unaligned header"))?;
        if header.magic != expected_magic {
            return Err(FormatError::InvalidHeader("magic mismatch"));
        }
        if header.version != FORMAT_VERSION {
            return Err(FormatError::UnsupportedVersion(header.version));
        }
        if header.section_count as usize != expected_sections {
            return Err(FormatError::InvalidHeader("section count mismatch"));
        }
        let expected_size = usize::try_from(header.file_size)
            .map_err(|_| FormatError::InvalidHeader("file size overflows usize"))?;
        if expected_size != bytes.len() {
            return Err(FormatError::InvalidHeader("file size mismatch"));
        }

        let actual_crc = compute_checksum(bytes);
        if actual_crc != header.checksum {
            return Err(FormatError::ChecksumMismatch {
                expected: header.checksum,
                actual: actual_crc,
            });
        }

        let sec_slice: &[SectionDesc] =
            bytemuck::try_cast_slice(&bytes[hdr_size..table_end])
                .map_err(|_| FormatError::InvalidHeader("unaligned section table"))?;

        for sec in sec_slice {
            let start = usize::try_from(sec.offset)
                .map_err(|_| FormatError::InvalidSection("section offset overflows usize"))?;
            let len = usize::try_from(sec.len)
                .map_err(|_| FormatError::InvalidSection("section len overflows usize"))?;
            let end = start
                .checked_add(len)
                .ok_or(FormatError::InvalidSection("section offset overflow"))?;
            if start < table_end || end > bytes.len() || !start.is_multiple_of(8) {
                return Err(FormatError::InvalidSection("section bounds or alignment invalid"));
            }
        }

        let flags = header.flags;
        let sections = sec_slice.to_vec();

        Ok(Self {
            backing,
            flags,
            sections,
        })
    }

    #[inline]
    pub fn flags(&self) -> u32 {
        self.flags
    }

    #[inline]
    pub fn section_bytes(&self, index: usize) -> &[u8] {
        let sec = self.sections[index];
        let start = sec.offset as usize;
        let end = start + sec.len as usize;
        &self.backing.as_bytes()[start..end]
    }

    #[inline]
    pub fn section_slice<T: Pod>(&self, index: usize) -> Result<&[T], FormatError> {
        let raw = self.section_bytes(index);
        bytemuck::try_cast_slice(raw)
            .map_err(|_| FormatError::InvalidSection("section alignment or length invalid for type"))
    }
}

/// Writes a complete binary image from raw section byte slices (8-byte padded + CRC32).
pub fn serialize_image(magic: [u8; 8], flags: u32, sections: &[&[u8]]) -> Vec<u8> {
    let hdr_size = std::mem::size_of::<ImageHeader>();
    let sec_size = std::mem::size_of::<SectionDesc>();
    let mut cursor = align8(hdr_size + sections.len() * sec_size);

    let mut descs = Vec::with_capacity(sections.len());
    for s in sections {
        descs.push(SectionDesc {
            offset: cursor as u64,
            len: s.len() as u64,
        });
        cursor = align8(cursor + s.len());
    }

    let mut out = vec![0u8; cursor];
    let header = ImageHeader {
        magic,
        version: FORMAT_VERSION,
        section_count: sections.len() as u32,
        file_size: cursor as u64,
        checksum: 0,
        flags,
    };
    out[..hdr_size].copy_from_slice(bytemuck::bytes_of(&header));
    out[hdr_size..hdr_size + sections.len() * sec_size]
        .copy_from_slice(bytemuck::cast_slice(&descs));
    for (desc, s) in descs.iter().zip(sections) {
        let off = desc.offset as usize;
        out[off..off + s.len()].copy_from_slice(s);
    }

    let crc = compute_checksum(&out);
    out[CHECKSUM_OFFSET..CHECKSUM_OFFSET + 4].copy_from_slice(&crc.to_le_bytes());
    out
}

#[inline]
fn align8(n: usize) -> usize {
    (n + 7) & !7
}

fn compute_checksum(bytes: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(&bytes[..CHECKSUM_OFFSET]);
    hasher.update(&[0u8; 4]);
    hasher.update(&bytes[CHECKSUM_OFFSET + 4..]);
    hasher.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_offset_and_image_roundtrip() {
        assert_eq!(CHECKSUM_OFFSET, 24);
        let raw = serialize_image(MAGIC_LM, FLAG_LM_CALIBRATED, &[b"hello", b"world!"]);
        let img = MappedImage::from_bytes(&raw, MAGIC_LM, 2).unwrap();
        assert_eq!(img.flags(), FLAG_LM_CALIBRATED);
        assert_eq!(img.section_bytes(0), b"hello");
        assert_eq!(img.section_bytes(1), b"world!");
    }

    #[test]
    fn log_add_exp_is_symmetric_and_accurate() {
        let a = -10.0f32;
        let b = -10.5f32;
        let expected = (a.exp() + b.exp()).ln();
        assert!((log_add_exp(a, b) - expected).abs() < 1e-5);
        assert!((log_add_exp(b, a) - expected).abs() < 1e-5);
        assert!((log_add_exp(-5.0, -5.0) - (-5.0 + 2.0f32.ln())).abs() < 1e-5);
    }
}
