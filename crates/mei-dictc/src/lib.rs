//! Dictionary and statistical language model compiler (`mei-dictc`).
//!
//! Compiles Rime `.dict.yaml`, Sogou `.scel`, generic TSV/text dictionaries, and
//! ARPA n-gram language models into zero-copy binary images consumed by `mei-core`.

pub mod en_builder;
pub mod libime_parser;
pub mod lm_builder;
pub mod scel_parser;
pub mod symbols_builder;
pub mod tsv_parser;
pub mod yaml_parser;
pub mod zh_builder;

use mei_core::format::FormatError;
use mei_core::syllable::SyllableId;
use std::fmt;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub use en_builder::{build_en_dict, write_en_dict, EnBuildOptions, EnBuildStats};
pub use libime_parser::{
    load_libime_en, load_libime_zh, parse_libime_en_str, parse_libime_zh_str,
    score_libime_zh_entries, LibimeZhEntry,
};
pub use lm_builder::{
    build_lm_from_file, build_lm_from_reader, write_lm_from_arpa, LmBuildOptions, LmBuildStats,
};
pub use scel_parser::{load_scel, parse_scel_bytes};
pub use symbols_builder::{
    build_symbols_image, load_opencc_emoji, parse_opencc_emoji_str, write_symbols_image,
    SymbolBuildStats, BUILTIN_SYMBOLS,
};
pub use tsv_parser::{load_tsv, parse_tsv_str};
pub use yaml_parser::{
    load_cn_en_txt, load_en_yaml, load_zh_yaml, load_zh_yaml_with_chars, parse_cn_en_txt_str,
    parse_en_yaml_str, parse_zh_yaml_str, CharPinyinTable,
};
pub use zh_builder::{
    build_zh_dict, build_zh_dict_scored, write_zh_dict, write_zh_dict_scored, ScoredZhEntry,
    ZhBuildOptions, ZhBuildStats,
};

/// Canonical Chinese dictionary entry shared across all parsers and `zh_builder`.
#[derive(Debug, Clone, PartialEq)]
pub struct ZhEntry {
    pub word: String,
    pub syllables: Vec<SyllableId>,
    pub weight: f64,
}

/// Canonical English / mixed-code dictionary entry shared across parsers and `en_builder`.
#[derive(Debug, Clone, PartialEq)]
pub struct EnEntry {
    pub word: String,
    pub code: String,
    /// Relative frequency: `1.0` is the default weight of a curated entry (and the best
    /// variant of a Rime per-code ranking); libime corpus frequencies map into `[0, 2]`.
    pub weight: f64,
}

/// Summary statistics returned by dictionary parsers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParseStats {
    pub entries: usize,
    pub skipped: usize,
}

impl ParseStats {
    #[inline]
    pub(crate) fn merge(&mut self, other: Self) {
        self.entries += other.entries;
        self.skipped += other.skipped;
    }
}

/// Unified error type for dictionary and language model compilation.
#[derive(Debug)]
pub enum CompileError {
    Io(std::io::Error),
    Format(FormatError),
    Parse(String),
    InvalidInput(String),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Format(e) => write!(f, "image format error: {e}"),
            Self::Parse(msg) => write!(f, "parse error: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
        }
    }
}

impl std::error::Error for CompileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Format(e) => Some(e),
            Self::Parse(_) | Self::InvalidInput(_) => None,
        }
    }
}

impl From<std::io::Error> for CompileError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<FormatError> for CompileError {
    fn from(e: FormatError) -> Self {
        Self::Format(e)
    }
}

/// Parses a non-negative finite dictionary weight.
#[inline]
pub(crate) fn parse_weight(s: &str) -> Option<f64> {
    let w: f64 = s.trim().parse().ok()?;
    (w.is_finite() && w >= 0.0).then_some(w)
}

/// Atomically writes a compiled binary image to `path` via a same-directory unique temporary
/// file, `sync_all()`, and `std::fs::rename()`. Cleans up the temp file on any failure.
pub(crate) fn write_image_atomic(path: &Path, bytes: &[u8]) -> Result<(), CompileError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    let tmp_path = dir.join(format!(".{name}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e.into());
    }

    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e.into());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("mei_dictc_{tag}_{}_{nanos}", std::process::id()))
    }

    #[test]
    fn write_image_atomic_creates_parents_replaces_and_leaves_no_tmp() {
        let root = temp_dir("atomic");
        let target = root.join("nested").join("dict.meidict");

        write_image_atomic(&target, b"first-version").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"first-version");

        write_image_atomic(&target, b"second-version").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"second-version");

        let entries: Vec<_> = std::fs::read_dir(target.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec!["dict.meidict"]);

        // Failing rename (target is a directory) must remove the temp file.
        let dir_target = root.join("nested").join("subdir");
        std::fs::create_dir_all(&dir_target).unwrap();
        assert!(write_image_atomic(&dir_target, b"payload").is_err());

        let mut remaining: Vec<String> = std::fs::read_dir(target.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        remaining.sort();
        assert_eq!(remaining, vec!["dict.meidict", "subdir"]);

        let _ = std::fs::remove_dir_all(&root);
    }
}
