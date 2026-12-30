#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg(any(windows, test))]
use mei_core::decoder::DecoderConfig;
#[cfg(any(windows, test))]
use mei_core::dict::{EnDict, ZhDict};
#[cfg(any(windows, test))]
use mei_core::lm::StaticLm;
#[cfg(any(windows, test))]
use mei_core::memory::{MemoryConfig, UserMemory};
#[cfg(any(windows, test))]
use mei_core::session::Engine;
#[cfg(any(windows, test))]
use mei_core::symbols::SymbolTable;
#[cfg(any(windows, test))]
use std::collections::HashSet;
#[cfg(any(windows, test))]
use std::path::{Path, PathBuf};

#[cfg(any(windows, test))]
#[derive(Debug, PartialEq, Eq)]
struct Args {
    data_dir: Option<PathBuf>,
    wal: Option<PathBuf>,
    ext_dicts: Vec<PathBuf>,
    page_size: Option<usize>,
    show_help: bool,
}

#[cfg(any(windows, test))]
impl Args {
    fn parse<I, S>(iter: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut args = Self {
            data_dir: None,
            wal: None,
            ext_dicts: Vec::new(),
            page_size: None,
            show_help: false,
        };
        let mut it = iter.into_iter().map(Into::into);
        while let Some(arg) = it.next() {
            if arg == "-h" || arg == "--help" {
                args.show_help = true;
                return Ok(args);
            }
            let (flag, inline_val) = match arg.split_once('=') {
                Some((k, v)) => (k, Some(v.to_owned())),
                None => (arg.as_str(), None),
            };
            let take_val = |inline: Option<String>, it: &mut dyn Iterator<Item = String>| {
                inline
                    .or_else(|| it.next())
                    .ok_or_else(|| format!("missing value for {flag}"))
            };
            match flag {
                "--data-dir" => args.data_dir = Some(PathBuf::from(take_val(inline_val, &mut it)?)),
                "--wal" => args.wal = Some(PathBuf::from(take_val(inline_val, &mut it)?)),
                "--ext" => args.ext_dicts.push(PathBuf::from(take_val(inline_val, &mut it)?)),
                "--page-size" => {
                    let raw = take_val(inline_val, &mut it)?;
                    let n: usize = raw
                        .parse()
                        .map_err(|_| format!("invalid --page-size value: {raw}"))?;
                    if n == 0 {
                        return Err("--page-size must be >= 1".into());
                    }
                    args.page_size = Some(n);
                }
                _ => return Err(format!("unknown argument: {arg}")),
            }
        }
        Ok(args)
    }
}

#[cfg(any(windows, test))]
fn resolve_data_dir(
    explicit: Option<&Path>,
    exe_dir: Option<&Path>,
    program_data: Option<&Path>,
) -> PathBuf {
    if let Some(dir) = explicit {
        return dir.to_path_buf();
    }
    let mut candidates = Vec::with_capacity(3);
    if let Some(dir) = exe_dir {
        candidates.push(dir.join("data").join("compiled"));
    }
    if let Some(dir) = program_data {
        candidates.push(dir.join("Mei").join("compiled"));
    }
    candidates.push(PathBuf::from("data").join("compiled"));

    for dir in &candidates {
        if dir.join("zh_sys.meidict").is_file() {
            return dir.clone();
        }
    }
    candidates.into_iter().last().unwrap()
}

#[cfg(any(windows, test))]
fn resolve_wal_path(explicit: Option<&Path>, app_data: Option<&Path>, is_windows: bool) -> PathBuf {
    if let Some(path) = explicit {
        return path.to_path_buf();
    }
    if is_windows && let Some(dir) = app_data {
        return dir.join("Mei").join("user.wal");
    }
    PathBuf::from("data").join("user.wal")
}

#[cfg(any(windows, test))]
fn resolve_config_path(app_data: Option<&Path>, is_windows: bool) -> PathBuf {
    if is_windows && let Some(dir) = app_data {
        return dir.join("Mei").join("config.toml");
    }
    PathBuf::from("data").join("config.toml")
}

#[cfg(any(windows, test))]
fn discover_auto_ext_dicts(app_data: Option<&Path>) -> Vec<PathBuf> {
    let Some(dir) = app_data.map(|d| d.join("Mei").join("dicts")) else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("meidict"))
        })
        .collect();
    paths.sort();
    paths
}

#[cfg(any(windows, test))]
fn load_engine(
    data_dir: &Path,
    wal_path: &Path,
    auto_exts: &[PathBuf],
    explicit_exts: &[PathBuf],
) -> Result<Engine, Box<dyn std::error::Error>> {
    let zh_path = data_dir.join("zh_sys.meidict");
    let en_path = data_dir.join("en_sys.meidict");
    let lm_path = data_dir.join("zh_lm.meilm");
    let sym_path = data_dir.join("symbols.meisym");

    // Load and validate independent read-only mmap images concurrently across CPU cores.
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
        let mem_res = UserMemory::open(wal_path, MemoryConfig::default());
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
    match sym_res {
        Ok(Some(sym)) => engine.set_symbols(Some(sym)),
        Ok(None) => {}
        Err(err) => eprintln!("mei-server: skipping symbols {}: {err}", sym_path.display()),
    }

    let mut seen = HashSet::new();
    for path in auto_exts {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        if !seen.insert(canonical) {
            continue;
        }
        match ZhDict::open(path) {
            Ok(dict) => engine.mount_ext_dict(path.to_string_lossy().into_owned(), dict),
            Err(err) => eprintln!("mei-server: skipping extension dict {}: {err}", path.display()),
        }
    }
    for path in explicit_exts {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        if !seen.insert(canonical) {
            continue;
        }
        let dict = ZhDict::open(path)?;
        engine.mount_ext_dict(path.to_string_lossy().into_owned(), dict);
    }

    Ok(engine)
}

#[cfg(windows)]
fn run_windows() -> Result<(), Box<dyn std::error::Error>> {
    use mei_server::config::ServerConfig;
    use mei_server::dispatcher::ServerDispatcher;
    use mei_server::{pipe_win, ui_win};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    let args = Args::parse(std::env::args().skip(1))?;
    if args.show_help {
        println!(
            "Usage: mei-server [--data-dir <dir>] [--wal <path>] [--ext <path>]... [--page-size <n>]"
        );
        return Ok(());
    }

    let sid = pipe_win::current_user_sid()?;
    let Some(_instance_guard) = pipe_win::acquire_single_instance(&sid)? else {
        return Ok(());
    };

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let program_data = std::env::var_os("PROGRAMDATA").map(PathBuf::from);
    let app_data = std::env::var_os("APPDATA").map(PathBuf::from);

    let data_dir = resolve_data_dir(
        args.data_dir.as_deref(),
        exe_dir.as_deref(),
        program_data.as_deref(),
    );
    let wal_path = resolve_wal_path(args.wal.as_deref(), app_data.as_deref(), true);
    let config_path = resolve_config_path(app_data.as_deref(), true);
    let auto_exts = discover_auto_ext_dicts(app_data.as_deref());

    let mut config = ServerConfig::load(&config_path);
    if let Some(ps) = args.page_size {
        config.page_size = ps.clamp(mei_ipc::MIN_CANDIDATES_PER_PAGE, mei_ipc::MAX_CANDIDATES_PER_PAGE);
    }

    let engine = load_engine(&data_dir, &wal_path, &auto_exts, &args.ext_dicts)?;
    let dispatcher = Arc::new(Mutex::new(ServerDispatcher::with_config(
        engine,
        config,
        Some(config_path.clone()),
    )));
    let shutdown = Arc::new(AtomicBool::new(false));
    let wal_io = Arc::new(Mutex::new(()));
    spawn_wal_writer(Arc::clone(&dispatcher), Arc::clone(&wal_io), Arc::clone(&shutdown))?;

    let window = ui_win::CandidateWindow::create(
        Arc::clone(&dispatcher),
        Arc::clone(&wal_io),
        Arc::clone(&shutdown),
        config_path,
    )?;
    let ui_handle = window.handle();

    let pipe_disp = Arc::clone(&dispatcher);
    let pipe_shutdown = Arc::clone(&shutdown);
    std::thread::Builder::new()
        .name("mei-pipe-accept".into())
        .spawn(move || pipe_win::serve_forever(sid, pipe_disp, ui_handle, pipe_shutdown))?;

    ui_win::run_message_loop(window);

    shutdown.store(true, Ordering::Release);
    let _io = wal_io.lock().unwrap_or_else(|e| e.into_inner());
    let _ = dispatcher
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .shutdown();
    Ok(())
}

/// Polling interval of the WAL writer, and its back-off after a failed write.
#[cfg(windows)]
const WAL_WRITE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(500);
#[cfg(windows)]
const WAL_RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_secs(5);

/// Single background writer of `user.wal`: takes each persistence job under the dispatcher
/// lock (cheap, no I/O) and executes it outside, so no keystroke ever waits on disk or fsync.
/// Holding `wal_io` across take + execute keeps jobs ordered with the synchronous flushes at
/// shutdown (lock order everywhere: `wal_io` -> `dispatcher`).
#[cfg(windows)]
fn spawn_wal_writer(
    dispatcher: std::sync::Arc<std::sync::Mutex<mei_server::dispatcher::ServerDispatcher>>,
    wal_io: std::sync::Arc<std::sync::Mutex<()>>,
    shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> std::io::Result<()> {
    use std::sync::atomic::Ordering;
    std::thread::Builder::new()
        .name("mei-wal-writer".into())
        .spawn(move || {
            let mut wait = WAL_WRITE_INTERVAL;
            loop {
                std::thread::sleep(wait);
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                let _io = wal_io.lock().unwrap_or_else(|e| e.into_inner());
                let job = dispatcher
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .engine_mut()
                    .take_wal_job();
                let Some(job) = job else {
                    continue;
                };
                wait = match job.execute() {
                    Ok(()) => WAL_WRITE_INTERVAL,
                    Err(_) => {
                        dispatcher
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .engine_mut()
                            .restore_wal_job(job);
                        WAL_RETRY_BACKOFF
                    }
                };
            }
        })?;
    Ok(())
}

#[cfg(windows)]
fn main() -> std::process::ExitCode {
    match run_windows() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("mei-server: {err}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(not(windows))]
fn main() {
    println!("mei-server is the Windows TSF IME daemon (Named Pipe + Direct2D popup); run on Windows.");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_flags_and_defaults() {
        let empty = Args::parse(Vec::<String>::new()).unwrap();
        assert_eq!(empty.data_dir, None);
        assert_eq!(empty.wal, None);
        assert!(empty.ext_dicts.is_empty());
        assert_eq!(empty.page_size, None);
        assert!(!empty.show_help);

        let parsed = Args::parse([
            "--data-dir",
            "/tmp/compiled",
            "--wal=/tmp/user.wal",
            "--ext",
            "/tmp/a.meidict",
            "--ext=/tmp/b.meidict",
            "--page-size",
            "5",
        ])
        .unwrap();
        assert_eq!(parsed.data_dir, Some(PathBuf::from("/tmp/compiled")));
        assert_eq!(parsed.wal, Some(PathBuf::from("/tmp/user.wal")));
        assert_eq!(
            parsed.ext_dicts,
            vec![PathBuf::from("/tmp/a.meidict"), PathBuf::from("/tmp/b.meidict")]
        );
        assert_eq!(parsed.page_size, Some(5));

        assert!(Args::parse(["--page-size", "0"]).is_err());
        assert!(Args::parse(["--unknown"]).is_err());
    }

    #[test]
    fn resolves_paths_and_discovers_extension_dicts() {
        let base = std::env::temp_dir().join(format!("mei_server_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let exe_dir = base.join("bin");
        let prog_data = base.join("ProgramData");
        let app_data = base.join("AppData");

        let pd_compiled = prog_data.join("Mei").join("compiled");
        std::fs::create_dir_all(&pd_compiled).unwrap();
        std::fs::write(pd_compiled.join("zh_sys.meidict"), b"dummy").unwrap();

        // Exe dir has no dict, so falls through to %PROGRAMDATA%\Mei\compiled.
        let found = resolve_data_dir(None, Some(&exe_dir), Some(&prog_data));
        assert_eq!(found, pd_compiled);

        // Once exe dir has a dict, it wins over %PROGRAMDATA%.
        let exe_compiled = exe_dir.join("data").join("compiled");
        std::fs::create_dir_all(&exe_compiled).unwrap();
        std::fs::write(exe_compiled.join("zh_sys.meidict"), b"dummy").unwrap();
        let found_exe = resolve_data_dir(None, Some(&exe_dir), Some(&prog_data));
        assert_eq!(found_exe, exe_compiled);

        // Default WAL paths on Windows vs non-Windows.
        assert_eq!(
            resolve_wal_path(None, Some(&app_data), true),
            app_data.join("Mei").join("user.wal")
        );
        assert_eq!(
            resolve_wal_path(None, Some(&app_data), false),
            PathBuf::from("data").join("user.wal")
        );
        assert_eq!(
            resolve_config_path(Some(&app_data), true),
            app_data.join("Mei").join("config.toml")
        );
        assert_eq!(
            resolve_config_path(Some(&app_data), false),
            PathBuf::from("data").join("config.toml")
        );

        // Extension dict discovery picks only `.meidict` files, sorted.
        let ext_dir = app_data.join("Mei").join("dicts");
        std::fs::create_dir_all(&ext_dir).unwrap();
        std::fs::write(ext_dir.join("z.meidict"), b"z").unwrap();
        std::fs::write(ext_dir.join("a.MEIDICT"), b"a").unwrap();
        std::fs::write(ext_dir.join("readme.txt"), b"x").unwrap();
        let discovered = discover_auto_ext_dicts(Some(&app_data));
        assert_eq!(
            discovered,
            vec![ext_dir.join("a.MEIDICT"), ext_dir.join("z.meidict")]
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn loads_engine_with_production_config_and_ext_dicts() {
        use mei_core::syllable::parse_pinyin_sequence;
        use mei_dictc::{write_zh_dict, ZhBuildOptions, ZhEntry};

        let base = std::env::temp_dir().join(format!("mei_server_eng_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let compiled = base.join("compiled");
        let ext_dir = base.join("ext");
        std::fs::create_dir_all(&compiled).unwrap();
        std::fs::create_dir_all(&ext_dir).unwrap();

        let sys_entries = vec![ZhEntry {
            word: "你好".into(),
            syllables: parse_pinyin_sequence("ni hao").unwrap(),
            weight: 1000.0,
        }];
        write_zh_dict(
            compiled.join("zh_sys.meidict"),
            sys_entries,
            &ZhBuildOptions::default(),
        )
        .unwrap();

        let ext_entries = vec![ZhEntry {
            word: "水杉".into(),
            syllables: parse_pinyin_sequence("shui shan").unwrap(),
            weight: 500.0,
        }];
        let ext_path = ext_dir.join("custom.meidict");
        write_zh_dict(
            &ext_path,
            ext_entries,
            &ZhBuildOptions {
                is_extension: true,
                ..Default::default()
            },
        )
        .unwrap();

        let wal = base.join("user.wal");
        let engine = load_engine(
            &compiled,
            &wal,
            std::slice::from_ref(&ext_path),
            std::slice::from_ref(&ext_path),
        )
        .unwrap();
        assert!(!engine.config.include_trace);
        assert_eq!(engine.ext_dict_names().len(), 1);

        let _ = std::fs::remove_dir_all(&base);
    }
}
