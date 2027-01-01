//! Single engine loader shared by `mei-server` and `mei-cli`, so evaluation, trace and the
//! TUI load exactly the same assets with the same policy as the production IME.

use crate::decoder::DecoderConfig;
use crate::dict::{EnDict, ZhDict};
use crate::lm::StaticLm;
use crate::memory::{MemoryConfig, UserMemory};
use crate::session::Engine;
use crate::symbols::SymbolTable;
use std::collections::HashSet;
use std::error::Error;
use std::path::{Path, PathBuf};

/// Asset locations for one engine.
pub struct EngineFiles<'a> {
    /// Directory holding `zh_sys.meidict` (required) and optional `en_sys.meidict`,
    /// `zh_lm.meilm`, `zh_neural.gguf`, `symbols.meisym`.
    pub data_dir: &'a Path,
    /// User WAL to replay and append to (`None` = in-memory, nothing persisted).
    pub wal: Option<&'a Path>,
    /// Extension dictionaries mounted in order (duplicates by canonical path are ignored).
    pub ext_dicts: &'a [PathBuf],
    /// Optional explicit GGUF neural model override (`None` auto-discovers `data_dir/zh_neural.gguf`).
    pub neural_model: Option<&'a Path>,
}

/// Optional attachment (symbols table or extension dictionary) that failed to load and
/// was skipped instead of failing the whole engine.
pub struct SkippedAsset {
    pub path: PathBuf,
    pub error: String,
}

/// Loads and validates the core images in parallel. Missing or invalid core assets
/// (system dictionary, present English dictionary / LM, WAL) are errors; optional
/// attachments are reported in the returned `SkippedAsset` list.
pub fn load_engine(
    files: &EngineFiles<'_>,
) -> Result<(Engine, Vec<SkippedAsset>), Box<dyn Error>> {
    let zh_path = files.data_dir.join("zh_sys.meidict");
    let en_path = files.data_dir.join("en_sys.meidict");
    let lm_path = files.data_dir.join("zh_lm.meilm");
    let sym_path = files.data_dir.join("symbols.meisym");
    let explicit_neural = files.neural_model.map(Path::to_path_buf);

    let (sys_zh_res, en_res, lm_res, sym_res, mem_res) = std::thread::scope(|s| {
        let h_zh = s.spawn(|| ZhDict::open(&zh_path));
        let h_en = s.spawn(|| en_path.exists().then(|| EnDict::open(&en_path)).transpose());
        let h_lm = s.spawn(|| lm_path.exists().then(|| StaticLm::open(&lm_path)).transpose());
        let h_sym = s.spawn(|| {
            sym_path
                .exists()
                .then(|| SymbolTable::open(&sym_path))
                .transpose()
        });
        let mem_res = match files.wal {
            Some(p) => UserMemory::open(p, MemoryConfig::default()),
            None => Ok(UserMemory::in_memory(MemoryConfig::default())),
        };
        (
            h_zh.join().expect("zh dict loader panicked"),
            h_en.join().expect("en dict loader panicked"),
            h_lm.join().expect("lm loader panicked"),
            h_sym.join().expect("symbols loader panicked"),
            mem_res,
        )
    });

    let mut engine = Engine::new(
        sys_zh_res?,
        en_res?,
        lm_res?,
        mem_res?,
        DecoderConfig::default(),
    );
    let mut skipped = Vec::new();
    // Always register GGUF paths lazily so default `LmBackend::Ngram` pays zero GGUF I/O or RAM,
    // regardless of whether the GGUF resides in `data_dir`, `%APPDATA%`, or a custom path.
    if let Some(p) = explicit_neural {
        if p.is_file() {
            engine.set_neural_model_path(Some(p));
        } else {
            skipped.push(SkippedAsset {
                path: p,
                error: "neural GGUF model file not found".to_string(),
            });
        }
    } else {
        let default_neural_path = files.data_dir.join("zh_neural.gguf");
        if default_neural_path.is_file() {
            engine.set_neural_model_path(Some(default_neural_path));
        }
    }
    match sym_res {
        Ok(sym) => engine.set_symbols(sym),
        Err(err) => skipped.push(SkippedAsset {
            path: sym_path,
            error: err.to_string(),
        }),
    }

    let mut seen = HashSet::new();
    for path in files.ext_dicts {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        if !seen.insert(canonical) {
            continue;
        }
        match ZhDict::open(path) {
            Ok(dict) => engine.mount_ext_dict(path.to_string_lossy().into_owned(), dict),
            Err(err) => skipped.push(SkippedAsset {
                path: path.clone(),
                error: err.to_string(),
            }),
        }
    }
    Ok((engine, skipped))
}
