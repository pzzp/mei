mod eval;
mod tui;

use clap::{Parser, Subcommand, ValueEnum};
use mei_core::decoder::LmBackend;
use mei_core::dict::EnDict;
use mei_core::lm::StaticLm;
use mei_core::loader::{load_engine as load_shared_engine, EngineFiles};
use mei_core::session::Engine;
use mei_core::syllable::FuzzyFlags;
use mei_dictc::{
    load_cn_en_txt, load_en_yaml, load_libime_en, load_libime_zh, load_scel, load_tsv,
    load_zh_yaml, load_zh_yaml_with_chars, score_libime_zh_entries, write_en_dict,
    write_lm_from_arpa, write_symbols_image, write_zh_dict, write_zh_dict_scored, CharPinyinTable,
    EnBuildOptions, EnEntry, LmBuildOptions, ZhBuildOptions,
};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(name = "mei", about = "MEI high-performance full-pinyin & ZH/EN mixed IME")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum FuzzyArg {
    None,
    Common,
    All,
}

impl From<FuzzyArg> for FuzzyFlags {
    fn from(arg: FuzzyArg) -> Self {
        match arg {
            FuzzyArg::None => FuzzyFlags::NONE,
            FuzzyArg::Common => FuzzyFlags::COMMON,
            FuzzyArg::All => FuzzyFlags::ALL,
        }
    }
}

pub(crate) fn parse_fuzzy_str(raw: &str) -> Result<FuzzyFlags, String> {
    FuzzyArg::from_str(raw, false).map(FuzzyFlags::from)
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum LmArg {
    /// Default zero-copy 3-gram statistical LM (`zh_lm.meilm`).
    Ngram,
    /// Pretrained `Mei-15M` (`Qwen3`) pure-character neural LM (`zh_neural.gguf`).
    Neural,
}

impl From<LmArg> for LmBackend {
    fn from(arg: LmArg) -> Self {
        match arg {
            LmArg::Ngram => LmBackend::Ngram,
            LmArg::Neural => LmBackend::Neural,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DictSourceArg {
    Libime,
    RimeIce,
}

#[derive(Subcommand)]
enum Commands {
    /// Compile raw dictionaries and ARPA 3-gram LM into zero-copy binary images.
    Build {
        /// Core dictionary source (`libime` pairs `dict_sc.txt` + `lm_sc.arpa`; `rime-ice` compiles Rime YAML).
        #[arg(long, value_enum, default_value_t = DictSourceArg::Libime)]
        source: DictSourceArg,
        #[arg(long, default_value = "data/raw/fcitx")]
        fcitx: PathBuf,
        #[arg(long, default_value = "data/raw/rime-ice")]
        rime_ice: PathBuf,
        #[arg(long, default_value = "data/raw/lm_sc.arpa")]
        arpa: PathBuf,
        #[arg(long, default_value = "data/compiled")]
        out_dir: PathBuf,
        /// Optional min ln-prob pruning for 2-gram entries in the 3-gram LM (e.g. -14.0).
        #[arg(long)]
        min_bigram_ln: Option<f32>,
    },

    /// Compile symbol & emoji attachment table (`symbols.meisym`) without rebuilding dictionaries/LM.
    BuildSymbols {
        #[arg(long, default_value = "data/raw/rime-ice/opencc/emoji.txt")]
        emoji: PathBuf,
        #[arg(long, default_value = "data/compiled/symbols.meisym")]
        output: PathBuf,
    },

    /// Import a third-party dictionary (.scel, .dict.yaml, or .tsv/.txt) as an extension .meidict.
    Import {
        /// Path to source dictionary (.scel, .dict.yaml, .tsv, .txt).
        input: PathBuf,
        /// Output path for compiled .meidict image.
        #[arg(short, long)]
        output: PathBuf,
        /// Optional char-pinyin table (.dict.yaml like 8105.dict.yaml) for unannotated YAML dicts.
        #[arg(long)]
        chars: Option<PathBuf>,
    },

    /// Launch interactive TUI IME simulator to test typing feel live.
    Tui {
        #[arg(long, default_value = "data/compiled")]
        data_dir: PathBuf,
        #[arg(long, default_value = "data/user.wal")]
        wal: PathBuf,
        /// Extra compiled third-party .meidict files to mount.
        #[arg(long = "ext")]
        ext_dicts: Vec<PathBuf>,
        #[arg(long, value_enum, default_value_t = FuzzyArg::None)]
        fuzzy: FuzzyArg,
        /// Initial language-model backend (`ngram` default vs `neural` `Mei-15M`; toggle live via `F5`).
        #[arg(long, value_enum, default_value_t = LmArg::Ngram)]
        lm: LmArg,
        /// Optional path to `Mei-15M` GGUF model (defaults to `<data-dir>/zh_neural.gguf`).
        #[arg(long)]
        neural_model: Option<PathBuf>,
    },

    /// Run offline accuracy evaluation and P50/P99 latency benchmark.
    Eval {
        #[arg(long, default_value = "data/compiled")]
        data_dir: PathBuf,
        #[arg(long, default_value = "eval/cases.json")]
        cases: PathBuf,
        #[arg(long = "ext")]
        ext_dicts: Vec<PathBuf>,
        /// Optional user WAL replayed (read-only) so latency reflects a populated UserMemory.
        #[arg(long)]
        wal: Option<PathBuf>,
        /// Language-model backend (`ngram` default vs `neural` `Mei-15M`).
        #[arg(long, value_enum, default_value_t = LmArg::Ngram)]
        lm: LmArg,
        /// Optional path to `Mei-15M` GGUF model (defaults to `<data-dir>/zh_neural.gguf`).
        #[arg(long)]
        neural_model: Option<PathBuf>,
        #[arg(short, long)]
        verbose: bool,
    },

    /// Inspect ranked candidates and per-step causal score breakdown for a single input.
    Trace {
        input: String,
        #[arg(long, default_value = "data/compiled")]
        data_dir: PathBuf,
        #[arg(long)]
        wal: Option<PathBuf>,
        #[arg(long)]
        prev: Option<String>,
        /// Rolling multi-clause character context for `--lm neural` (e.g. `"参加婚礼的时候，"`).
        #[arg(long)]
        context: Option<String>,
        #[arg(long = "ext")]
        ext_dicts: Vec<PathBuf>,
        #[arg(long, value_enum, default_value_t = FuzzyArg::None)]
        fuzzy: FuzzyArg,
        /// Language-model backend (`ngram` default vs `neural` `Mei-15M`).
        #[arg(long, value_enum, default_value_t = LmArg::Ngram)]
        lm: LmArg,
        /// Optional path to `Mei-15M` GGUF model (defaults to `<data-dir>/zh_neural.gguf`).
        #[arg(long)]
        neural_model: Option<PathBuf>,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Build {
            source,
            fcitx,
            rime_ice,
            arpa,
            out_dir,
            min_bigram_ln,
        } => cmd_build(source, &fcitx, &rime_ice, &arpa, &out_dir, min_bigram_ln),
        Commands::BuildSymbols { emoji, output } => {
            let t0 = Instant::now();
            let stats = write_symbols_image(&output, emoji.is_file().then_some(emoji.as_path()))?;
            println!(
                "[symbols] {} keys, {} values, {:.1} KB -> {} in {:.3}s",
                stats.entry_count,
                stats.value_count,
                stats.image_bytes as f64 / 1024.0,
                output.display(),
                t0.elapsed().as_secs_f64()
            );
            Ok(())
        }
        Commands::Import {
            input,
            output,
            chars,
        } => cmd_import(&input, &output, chars.as_deref()),
        Commands::Tui {
            data_dir,
            wal,
            ext_dicts,
            fuzzy,
            lm,
            neural_model,
        } => {
            let mut engine = load_engine(
                &data_dir,
                Some(&wal),
                &ext_dicts,
                lm.into(),
                neural_model.as_deref(),
            )?;
            engine.set_fuzzy(fuzzy.into());
            tui::run_tui(engine)?;
            Ok(())
        }
        Commands::Eval {
            data_dir,
            cases,
            ext_dicts,
            wal,
            lm,
            neural_model,
            verbose,
        } => {
            let mut engine = load_engine(
                &data_dir,
                wal.as_deref(),
                &ext_dicts,
                lm.into(),
                neural_model.as_deref(),
            )?;
            eval::run_eval(&mut engine, &cases, verbose)
        }
        Commands::Trace {
            input,
            data_dir,
            wal,
            prev,
            context,
            ext_dicts,
            fuzzy,
            lm,
            neural_model,
        } => {
            let mut engine = load_engine(
                &data_dir,
                wal.as_deref(),
                &ext_dicts,
                lm.into(),
                neural_model.as_deref(),
            )?;
            engine.set_fuzzy(fuzzy.into());
            engine.config.include_trace = true;
            eval::print_trace(&engine, &input, prev.as_deref(), context.as_deref());
            Ok(())
        }
    }
}

fn cmd_build(
    source: DictSourceArg,
    fcitx: &Path,
    rime_ice: &Path,
    arpa: &Path,
    out_dir: &Path,
    min_bigram_ln: Option<f32>,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out_dir)?;

    // 1. Static 3-gram LM from ARPA (built first so `libime` mode pairs `dict_sc.txt` directly
    //    with the exact quantized LM unigrams).
    let lm_out = out_dir.join("zh_lm.meilm");
    let compiled_lm = if arpa.exists() {
        let t_lm = Instant::now();
        let lm_stats = write_lm_from_arpa(arpa, &lm_out, &LmBuildOptions { min_bigram_ln })?;
        println!(
            "[zh_lm]  {} unigrams, {} bigrams, {} trigrams (skipped {}/{}, pruned {}, collisions {}), {:.2} MB in {:.2}s",
            lm_stats.unigram_count,
            lm_stats.bigram_count,
            lm_stats.trigram_count,
            lm_stats.skipped_bigrams,
            lm_stats.skipped_trigrams,
            lm_stats.pruned_bigrams,
            lm_stats.hash_collisions,
            lm_stats.image_bytes as f64 / (1024.0 * 1024.0),
            t_lm.elapsed().as_secs_f64()
        );
        Some(StaticLm::open(&lm_out)?)
    } else {
        println!("[zh_lm]  skipped ({} not found)", arpa.display());
        None
    };

    let cn_dicts = rime_ice.join("cn_dicts");
    let en_dicts = rime_ice.join("en_dicts");

    // 2. Chinese system dictionary (`zh_sys.meidict`) and optional third-party extensions.
    let t0 = Instant::now();
    let zh_out = out_dir.join("zh_sys.meidict");
    match source {
        DictSourceArg::Libime => {
            let dict_sc = fcitx.join("dict_sc.txt");
            if !dict_sc.is_file() {
                return Err(format!("libime dict_sc.txt not found: {}", dict_sc.display()).into());
            }
            let lm = compiled_lm.as_ref().ok_or_else(|| {
                format!(
                    "libime build requires ARPA LM to score dict_sc.txt (missing {})",
                    arpa.display()
                )
            })?;
            // Filter out Traditional/CJK-Ext-A glyphs when the standard Simplified 8105 table exists.
            let allow_path = cn_dicts.join("8105.dict.yaml");
            let allowed_chars: Option<HashSet<char>> = if allow_path.is_file() {
                let (chars, _) = load_zh_yaml(&allow_path)?;
                let set: HashSet<char> = chars
                    .into_iter()
                    .filter_map(|e| {
                        let mut it = e.word.chars();
                        match (it.next(), it.next()) {
                            (Some(ch), None) => Some(ch),
                            _ => None,
                        }
                    })
                    .collect();
                Some(set)
            } else {
                println!(
                    "[zh_sys] note: optional {} not found; skipping Simplified character filter",
                    allow_path.display()
                );
                None
            };
            let (raw_entries, st) = load_libime_zh(&dict_sc, allowed_chars.as_ref())?;
            if raw_entries.is_empty() {
                return Err(format!("no valid entries parsed from {}", dict_sc.display()).into());
            }
            let scored = score_libime_zh_entries(raw_entries, lm);
            let zh_stats = write_zh_dict_scored(&zh_out, scored, &ZhBuildOptions::default())?;
            println!(
                "[zh_sys] (libime) parsed {} (skipped {}) -> {} unique, {} nodes, {} initials, {:.2} MB in {:.2}s",
                st.entries,
                st.skipped,
                zh_stats.unique_entries,
                zh_stats.node_count,
                zh_stats.initial_key_count,
                zh_stats.image_bytes as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
        }
        DictSourceArg::RimeIce => {
            if !rime_ice.is_dir() {
                return Err(format!("rime-ice directory not found: {}", rime_ice.display()).into());
            }
            let mut zh_entries = Vec::new();
            let mut zh_total_parsed = 0usize;
            let mut zh_total_skipped = 0usize;
            let mut char_table = CharPinyinTable::new();

            for file in [
                "8105.dict.yaml",
                "base.dict.yaml",
                "ext.dict.yaml",
                "others.dict.yaml",
            ] {
                let p = cn_dicts.join(file);
                if p.exists() {
                    let (entries, st) = load_zh_yaml_with_chars(&p, &mut char_table)?;
                    zh_total_parsed += st.entries;
                    zh_total_skipped += st.skipped;
                    zh_entries.extend(entries);
                }
            }
            if zh_entries.is_empty() {
                return Err(format!(
                    "no Chinese dictionary entries found under {}",
                    rime_ice.display()
                )
                .into());
            }
            let zh_stats = write_zh_dict(&zh_out, zh_entries, &ZhBuildOptions::default())?;
            println!(
                "[zh_sys] (rime-ice) parsed {} (skipped {}) -> {} unique, {} nodes, {} initials, {:.2} MB in {:.2}s",
                zh_total_parsed,
                zh_total_skipped,
                zh_stats.unique_entries,
                zh_stats.node_count,
                zh_stats.initial_key_count,
                zh_stats.image_bytes as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );

            let tencent_path = cn_dicts.join("tencent.dict.yaml");
            if tencent_path.exists() {
                let tt = Instant::now();
                let (t_entries, t_parse) = load_zh_yaml_with_chars(&tencent_path, &mut char_table)?;
                let t_out = out_dir.join("ext_tencent.meidict");
                let t_stats = write_zh_dict(
                    &t_out,
                    t_entries,
                    &ZhBuildOptions {
                        is_extension: true,
                        ..Default::default()
                    },
                )?;
                println!(
                    "[ext_tx] parsed {} (skipped {}) -> {} unique, {:.2} MB in {:.2}s (optional)",
                    t_parse.entries,
                    t_parse.skipped,
                    t_stats.unique_entries,
                    t_stats.image_bytes as f64 / (1024.0 * 1024.0),
                    tt.elapsed().as_secs_f64()
                );
            }
        }
    }

    // 3. English & mixed-script dictionary (`en_sys.meidict`).
    let t1 = Instant::now();
    let mut en_entries: Vec<EnEntry> = Vec::new();
    match source {
        DictSourceArg::Libime => {
            let en_txt = fcitx.join("en_dict.txt");
            if !en_txt.is_file() {
                return Err(format!("libime en_dict.txt not found: {}", en_txt.display()).into());
            }
            let (es, _) = load_libime_en(&en_txt)?;
            if es.is_empty() {
                return Err(format!("no valid entries parsed from {}", en_txt.display()).into());
            }
            en_entries.extend(es);

            // Supplement curated developer terms (`C++`, `UTF-8`, `GitHub`, `K8s`, ...) and
            // ZH-EN mixed compounds (`B站`, `U盘`, `T恤`) without flattening `en_dict.txt`
            // general-vocabulary frequencies.
            let en_ext = en_dicts.join("en_ext.dict.yaml");
            if en_ext.is_file() {
                let (es, _) = load_en_yaml(&en_ext)?;
                en_entries.extend(es);
            } else {
                println!(
                    "[en_sys] note: optional {} not found; skipping developer-term supplement",
                    en_ext.display()
                );
            }
        }
        DictSourceArg::RimeIce => {
            let melt_eng = rime_ice.join("melt_eng.dict.yaml");
            if melt_eng.is_file() {
                let (es, _) = load_en_yaml(&melt_eng)?;
                en_entries.extend(es);
            } else {
                let mut found_primary = false;
                for file in ["en.dict.yaml", "en_ext.dict.yaml"] {
                    let p = en_dicts.join(file);
                    if p.is_file() {
                        let (es, _) = load_en_yaml(&p)?;
                        en_entries.extend(es);
                        found_primary = true;
                    }
                }
                if !found_primary {
                    return Err(format!(
                        "no primary English YAML dictionary found under {}",
                        rime_ice.display()
                    )
                    .into());
                }
            }
            if en_entries.is_empty() {
                return Err(format!(
                    "no valid English dictionary entries found under {}",
                    rime_ice.display()
                )
                .into());
            }
        }
    }
    let cn_en = en_dicts.join("cn_en.txt");
    if cn_en.is_file() {
        let (es, _) = load_cn_en_txt(&cn_en)?;
        en_entries.extend(es);
    } else {
        println!(
            "[en_sys] note: optional {} not found; skipping ZH-EN mixed supplement",
            cn_en.display()
        );
    }
    for &word in SUPPLEMENTAL_EN_WORDS {
        en_entries.push(EnEntry {
            word: word.to_string(),
            code: word.to_ascii_lowercase(),
            weight: 1.0,
        });
    }
    let en_out = out_dir.join("en_sys.meidict");
    let en_stats = write_en_dict(&en_out, en_entries, &EnBuildOptions::default())?;
    println!(
        "[en_sys] {} unique (skipped {}), {} nodes, {:.2} MB in {:.3}s",
        en_stats.unique_entries,
        en_stats.skipped_entries,
        en_stats.node_count,
        en_stats.image_bytes as f64 / (1024.0 * 1024.0),
        t1.elapsed().as_secs_f64()
    );

    // 4. Symbol & Emoji attachment table (`symbols.meisym`).
    let t2 = Instant::now();
    let emoji_path = rime_ice.join("opencc").join("emoji.txt");
    let sym_out = out_dir.join("symbols.meisym");
    let sym_stats =
        write_symbols_image(&sym_out, emoji_path.is_file().then_some(emoji_path.as_path()))?;
    println!(
        "[symbols] {} keys, {} values, {:.1} KB in {:.3}s",
        sym_stats.entry_count,
        sym_stats.value_count,
        sym_stats.image_bytes as f64 / 1024.0,
        t2.elapsed().as_secs_f64()
    );

    Ok(())
}

fn cmd_import(
    input: &Path,
    output: &Path,
    chars_path: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let ext = input
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if chars_path.is_some() && !matches!(ext.as_str(), "yaml" | "yml") {
        return Err(format!(
            "--chars is only supported for YAML (.yaml/.yml) dictionaries, not {}",
            input.display()
        )
        .into());
    }

    let (entries, parse_stats) = match ext.as_str() {
        "scel" => load_scel(input)?,
        "yaml" | "yml" => {
            if let Some(cp) = chars_path {
                let (char_entries, _) = load_zh_yaml(cp)?;
                let mut table = CharPinyinTable::from_entries(&char_entries);
                load_zh_yaml_with_chars(input, &mut table)?
            } else {
                load_zh_yaml(input)?
            }
        }
        _ => load_tsv(input)?,
    };

    if entries.is_empty() {
        return Err(format!(
            "no valid Chinese dictionary entries parsed from {} (skipped {}); check file format or pass --chars for unannotated YAML",
            input.display(),
            parse_stats.skipped
        )
        .into());
    }

    let build_opts = ZhBuildOptions {
        is_extension: true,
        ..Default::default()
    };
    let stats = write_zh_dict(output, entries, &build_opts)?;
    println!(
        "Imported {} -> {}: parsed {} (skipped {}), compiled {} unique ({} nodes, {:.2} KB) in {:.3}s",
        input.display(),
        output.display(),
        parse_stats.entries,
        parse_stats.skipped,
        stats.unique_entries,
        stats.node_count,
        stats.image_bytes as f64 / 1024.0,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn load_engine(
    data_dir: &Path,
    wal_path: Option<&Path>,
    ext_paths: &[PathBuf],
    lm_backend: LmBackend,
    explicit_neural_model: Option<&Path>,
) -> Result<Engine, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let (mut engine, skipped) = load_shared_engine(&EngineFiles {
        data_dir,
        wal: wal_path,
        ext_dicts: ext_paths,
        neural_model: explicit_neural_model,
        initial_lm_backend: lm_backend,
    })?;
    if let Some(bad) = skipped.first() {
        return Err(format!("failed to load {}: {}", bad.path.display(), bad.error).into());
    }
    if lm_backend == LmBackend::Neural && !engine.has_neural_lm() {
        return Err(format!(
            "--lm neural requested, but no neural GGUF model was found at {}/zh_neural.gguf (pass --neural-model <path>.gguf)",
            data_dir.display()
        )
        .into());
    }
    engine.try_set_lm_backend(lm_backend)?;

    let neural_desc = match engine.neural_lm.as_deref() {
        Some(nlm) => format!(
            "{}L×{}D V={}",
            nlm.num_layers(),
            nlm.hidden_size(),
            nlm.vocab_size()
        ),
        None if engine.has_neural_lm() => "ready (lazy)".to_string(),
        None => "none".to_string(),
    };
    let lm_desc = match engine.lm.as_ref() {
        Some(slm) => format!("{} bi / {} tri", slm.bigram_count(), slm.trigram_count()),
        None if engine.has_static_lm() => "ready (lazy)".to_string(),
        None => "none".to_string(),
    };
    eprintln!(
        "Loaded engine in {:.2}ms (zh={} postings, en={}, lm={}, neural={}, active_lm={})",
        t0.elapsed().as_secs_f64() * 1000.0,
        engine.sys_zh.posting_count(),
        engine.en.as_ref().map_or(0, EnDict::posting_count),
        lm_desc,
        neural_desc,
        engine.lm_backend().as_str(),
    );
    Ok(engine)
}

/// Small set of modern developer terms missing from rime-ice `en_dicts/`,
/// inserted at standard weight (`1.0`) without overriding Chinese single syllables.
const SUPPLEMENTAL_EN_WORDS: &[&str] = &["VSCode", "TUI", "TSF"];
