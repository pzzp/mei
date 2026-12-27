//! Zero-copy memory-mapped symbol & emoji attachment table (`symbols.meisym`).
//!
//! Maps exact UTF-8 keys (ASCII symbol names like `alpha`/`sqrt`, or decoded Chinese
//! words like `开心`/`笑哭`/`箭头`) to ordered lists of symbols or emojis in O(log N)
//! time without entering the Viterbi lattice or polluting `UserMemory`.

use crate::format::{hash_word, FormatError, MappedImage, SymEntry, SymVal, MAGIC_SYMBOLS};
use std::path::Path;

const SYM_SEC_ENTRIES: usize = 0;
const SYM_SEC_VALS: usize = 1;
const SYM_SEC_STRINGS: usize = 2;
const SYM_SECTION_COUNT: usize = 3;

pub struct SymbolTable {
    image: MappedImage,
}

impl SymbolTable {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let image = MappedImage::open(path, MAGIC_SYMBOLS, SYM_SECTION_COUNT)?;
        Self::validate(image)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let image = MappedImage::from_bytes(bytes, MAGIC_SYMBOLS, SYM_SECTION_COUNT)?;
        Self::validate(image)
    }

    fn validate(image: MappedImage) -> Result<Self, FormatError> {
        let entries = image.section_slice::<SymEntry>(SYM_SEC_ENTRIES)?;
        let vals = image.section_slice::<SymVal>(SYM_SEC_VALS)?;
        let strings = image.section_bytes(SYM_SEC_STRINGS);

        let mut prev_hash = 0u64;
        for (idx, e) in entries.iter().enumerate() {
            if idx > 0 && e.key_hash < prev_hash {
                return Err(FormatError::InvalidSection(
                    "symbol entries not sorted by key_hash",
                ));
            }
            prev_hash = e.key_hash;

            let k_start = e.key_off as usize;
            let k_end = k_start.saturating_add(e.key_len as usize);
            if e.key_len == 0
                || k_end > strings.len()
                || std::str::from_utf8(&strings[k_start..k_end]).is_err()
            {
                return Err(FormatError::InvalidSection("symbol key string invalid"));
            }

            let v_start = e.val_off as usize;
            let v_end = v_start.saturating_add(e.val_count as usize);
            if e.val_count == 0 || v_end > vals.len() {
                return Err(FormatError::InvalidSection("symbol value range out of bounds"));
            }
        }

        for v in vals {
            let s_start = v.str_off as usize;
            let s_end = s_start.saturating_add(v.str_len as usize);
            if v.str_len == 0
                || s_end > strings.len()
                || std::str::from_utf8(&strings[s_start..s_end]).is_err()
            {
                return Err(FormatError::InvalidSection("symbol value string invalid"));
            }
        }

        Ok(Self { image })
    }

    #[inline]
    pub fn entry_count(&self) -> usize {
        self.entries().len()
    }

    #[inline]
    fn entries(&self) -> &[SymEntry] {
        bytemuck::cast_slice(self.image.section_bytes(SYM_SEC_ENTRIES))
    }

    #[inline]
    fn vals(&self) -> &[SymVal] {
        bytemuck::cast_slice(self.image.section_bytes(SYM_SEC_VALS))
    }

    #[inline]
    fn strings(&self) -> &[u8] {
        self.image.section_bytes(SYM_SEC_STRINGS)
    }

    /// Looks up all symbols/emojis attached to exact UTF-8 `key`.
    pub fn lookup(&self, key: &str) -> impl Iterator<Item = &str> {
        let entries = self.entries();
        let vals = self.vals();
        let strings = self.strings();
        let target_hash = hash_word(key);
        let key_bytes = key.as_bytes();

        let mut slice: &[SymVal] = &[];
        let start = entries.partition_point(|e| e.key_hash < target_hash);
        for e in &entries[start..] {
            if e.key_hash != target_hash {
                break;
            }
            let ks = e.key_off as usize;
            let ke = ks + e.key_len as usize;
            if &strings[ks..ke] == key_bytes {
                let vs = e.val_off as usize;
                let ve = vs + e.val_count as usize;
                slice = &vals[vs..ve];
                break;
            }
        }

        slice.iter().map(move |v| {
            let s = v.str_off as usize;
            let e = s + v.str_len as usize;
            std::str::from_utf8(&strings[s..e]).expect("validated utf-8")
        })
    }
}
