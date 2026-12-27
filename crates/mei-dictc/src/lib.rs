//! Dictionary and statistical language model compiler (`mei-dictc`).
//!
//! Compiles Rime `.dict.yaml`, Sogou `.scel`, generic TSV/text dictionaries, and
//! ARPA n-gram language models into zero-copy binary images consumed by `mei-core`.

pub mod en_builder;
pub mod libime_parser;
pub mod lm_builder;
pub mod scel_parser;
pub mod tsv_parser;
pub mod yaml_parser;
pub mod zh_builder;

use mei_core::format::FormatError;
use mei_core::syllable::SyllableId;
use std::fmt;

pub use en_builder::{build_en_dict, write_en_dict, EnBuildOptions, EnBuildStats};
pub use libime_parser::{
    load_libime_en, load_libime_zh, parse_libime_en_str, parse_libime_zh_str,
    score_libime_zh_entries, LibimeZhEntry,
};
pub use lm_builder::{
    build_lm_from_file, build_lm_from_reader, write_lm_from_arpa, LmBuildOptions, LmBuildStats,
};
pub use scel_parser::{load_scel, parse_scel_bytes};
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
