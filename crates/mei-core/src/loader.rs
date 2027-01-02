//! Single engine loader shared by `mei-server` and `mei-cli`, so evaluation, trace and the
//! TUI load exactly the same assets with the same policy as the production IME.

use crate::decoder::{DecoderConfig, LmBackend};
use crate::dict::{EnDict, ZhDict};
use crate::lm::StaticLm;
use crate::memory::{MemoryConfig, UserMemory};
use crate::neural::NeuralLm;
use crate::session::Engine;
use crate::symbols::SymbolTable;
use std::collections::HashSet;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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
    /// Target startup LM backend: when `LmBackend::Neural`, `zh_lm.meilm` (79 MB) is registered
    /// lazily instead of opened upfront so neural mode pays zero 3-gram startup I/O or RSS.
    pub initial_lm_backend: LmBackend,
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

    let mut skipped = Vec::new();
    let target_neural_path: Option<PathBuf> = if let Some(p) = explicit_neural {
        if p.is_file() {
            Some(p)
        } else {
            skipped.push(SkippedAsset {
                path: p,
                error: "neural GGUF model file not found".to_string(),
            });
            None
        }
    } else {
        let default_neural_path = files.data_dir.join("zh_neural.gguf");
        default_neural_path.is_file().then_some(default_neural_path)
    };

    let want_neural =
        files.initial_lm_backend == LmBackend::Neural && target_neural_path.is_some();

    let (sys_zh_res, en_res, lm_res, neural_res, sym_res, mem_res) = std::thread::scope(|s| {
        let h_zh = s.spawn(|| ZhDict::open(&zh_path));
        let h_en = s.spawn(|| en_path.is_file().then(|| EnDict::open(&en_path)).transpose());
        let h_lm = s.spawn(|| {
            (!want_neural && lm_path.is_file())
                .then(|| StaticLm::open(&lm_path))
                .transpose()
        });
        let neural_ref = target_neural_path.as_deref();
        let h_neural = s.spawn(move || {
            if want_neural {
                neural_ref.map(NeuralLm::open).transpose()
            } else {
                Ok(None)
            }
        });
        let h_sym = s.spawn(|| {
            sym_path
                .is_file()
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
            h_neural.join().expect("neural lm loader panicked"),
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

    match neural_res {
        Ok(Some(nlm)) => {
            engine.set_neural_lm(Some(Arc::new(nlm)));
            engine.config.lm_backend = LmBackend::Neural;
            if lm_path.is_file() {
                engine.set_static_lm_path(Some(lm_path));
            }
        }
        Ok(None) => {
            if let Some(p) = target_neural_path {
                engine.set_neural_model_path(Some(p));
            }
        }
        Err(err) => {
            if let Some(p) = target_neural_path {
                skipped.push(SkippedAsset {
                    path: p.clone(),
                    error: err.to_string(),
                });
                engine.set_neural_model_path(Some(p));
            }
            if lm_path.is_file() {
                engine.lm = Some(StaticLm::open(&lm_path)?);
            }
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
