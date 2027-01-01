//! Windows Named Pipe IPC server with AppContainer/LPAC DACL and single-instance guard.

use crate::dispatcher::ServerDispatcher;
use crate::ui_win::UiHandle;
use mei_ipc::{Request, Response};
use std::fs::File;
use std::io;
use std::os::windows::io::FromRawHandle;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use windows::Win32::Foundation::{
    CloseHandle, GetLastError, LocalFree, ERROR_ALREADY_EXISTS, ERROR_INSUFFICIENT_BUFFER,
    ERROR_PIPE_CONNECTED, FALSE, HANDLE, HLOCAL, INVALID_HANDLE_VALUE,
};
use windows::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
};
use windows::Win32::Security::{
    GetTokenInformation, TokenUser, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY,
    TOKEN_USER,
};
use windows::Win32::Storage::FileSystem::{FILE_FLAG_FIRST_PIPE_INSTANCE, PIPE_ACCESS_DUPLEX};
use windows::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, PIPE_READMODE_BYTE, PIPE_TYPE_BYTE,
    PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
};
use windows::Win32::System::Threading::{CreateMutexW, GetCurrentProcess, OpenProcessToken};
use windows_core::{PCWSTR, PWSTR};

/// Builds an SDDL with the user SID as explicit owner (so clients can verify who serves the
/// pipe), the user SID full access, AppContainer (`AC`) and LPAC (`S-1-15-2-2`) read/write,
/// and Low Mandatory Integrity Label (`ML;;NW;;;LW`) so Low-IL / AppContainer apps
/// (Win11 Notepad, Edge, Terminal) can write to the pipe.
fn appcontainer_pipe_sddl(sid: &str) -> String {
    format!("O:{sid}D:(A;;GA;;;{sid})(A;;GRGW;;;AC)(A;;GRGW;;;S-1-15-2-2)S:(ML;;NW;;;LW)")
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Returns the string SID (e.g. `S-1-5-21-...`) of the current process user token.
pub fn current_user_sid() -> io::Result<String> {
    let mut token = HANDLE::default();
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) }
        .map_err(io::Error::other)?;

    let res = (|| -> io::Result<String> {
        let mut needed = 0u32;
        match unsafe { GetTokenInformation(token, TokenUser, None, 0, &mut needed) } {
            Err(e) if e.code() == ERROR_INSUFFICIENT_BUFFER.to_hresult() && needed > 0 => {}
            Err(e) => return Err(io::Error::other(e)),
            Ok(()) => return Err(io::Error::other("unexpected empty TokenUser")),
        }

        // Allocate usize-aligned storage for `TOKEN_USER`.
        let word_count = (needed as usize).div_ceil(std::mem::size_of::<usize>());
        let mut buf = vec![0usize; word_count];
        let byte_len = (word_count * std::mem::size_of::<usize>()) as u32;
        unsafe {
            GetTokenInformation(
                token,
                TokenUser,
                Some(buf.as_mut_ptr().cast()),
                byte_len,
                &mut needed,
            )
        }
        .map_err(io::Error::other)?;

        let sid = unsafe { (*buf.as_ptr().cast::<TOKEN_USER>()).User.Sid };
        let mut sid_ptr = PWSTR::null();
        unsafe { ConvertSidToStringSidW(sid, &mut sid_ptr) }.map_err(io::Error::other)?;
        let sid_str = unsafe { sid_ptr.to_string() }.map_err(io::Error::other);
        unsafe {
            let _ = LocalFree(Some(HLOCAL(sid_ptr.0.cast())));
        }
        sid_str
    })();

    unsafe {
        let _ = CloseHandle(token);
    }
    res
}

/// Keeps the per-user named mutex alive for the lifetime of `mei-server.exe`.
pub struct SingleInstanceGuard(HANDLE);

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

/// Acquires the per-user single-instance mutex so two daemons never contend on `user.wal`.
/// Returns `Ok(None)` if another instance is already running for this user.
pub fn acquire_single_instance(sid: &str) -> io::Result<Option<SingleInstanceGuard>> {
    let name = to_wide(&mei_ipc::mutex_name_for_sid(sid));
    let handle = unsafe { CreateMutexW(None, false, PCWSTR(name.as_ptr())) }
        .map_err(io::Error::other)?;
    if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
        unsafe {
            let _ = CloseHandle(handle);
        }
        return Ok(None);
    }
    Ok(Some(SingleInstanceGuard(handle)))
}

/// Creates one pipe instance. The very first instance uses `FILE_FLAG_FIRST_PIPE_INSTANCE`,
/// so the server fails instead of silently joining a name pre-created by another process.
fn create_appcontainer_pipe(pipe_name: &str, sid: &str, first_instance: bool) -> io::Result<HANDLE> {
    let sddl_w = to_wide(&appcontainer_pipe_sddl(sid));
    let mut sd = PSECURITY_DESCRIPTOR::default();
    unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            PCWSTR(sddl_w.as_ptr()),
            SDDL_REVISION_1,
            &mut sd,
            None,
        )
    }
    .map_err(io::Error::other)?;

    let sa = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0,
        bInheritHandle: FALSE,
    };
    let pipe_w = to_wide(pipe_name);
    let open_mode = if first_instance {
        PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE
    } else {
        PIPE_ACCESS_DUPLEX
    };
    let handle = unsafe {
        CreateNamedPipeW(
            PCWSTR(pipe_w.as_ptr()),
            open_mode,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
            PIPE_UNLIMITED_INSTANCES,
            mei_ipc::MAX_FRAME_LEN as u32,
            mei_ipc::MAX_FRAME_LEN as u32,
            0,
            Some(&sa),
        )
    };
    let create_err = io::Error::last_os_error();
    unsafe {
        let _ = LocalFree(Some(HLOCAL(sd.0)));
    }
    if handle == INVALID_HANDLE_VALUE {
        return Err(create_err);
    }
    Ok(handle)
}

/// Accepts TSF client connections on the per-user Named Pipe until `shutdown` is signaled.
pub fn serve_forever(
    sid: String,
    dispatcher: Arc<Mutex<ServerDispatcher>>,
    ui: UiHandle,
    shutdown: Arc<AtomicBool>,
) {
    let pipe_name = mei_ipc::pipe_name_for_sid(&sid);
    let mut first_instance = true;
    while !shutdown.load(Ordering::Acquire) {
        let handle = match create_appcontainer_pipe(&pipe_name, &sid, first_instance) {
            Ok(h) => h,
            Err(e) if first_instance => {
                // Another process already owns our pipe name: serving would let it
                // intercept keystrokes, so refuse to start (nothing is pending yet).
                eprintln!("mei-server: pipe {pipe_name} is already owned by another process: {e}");
                std::process::exit(1);
            }
            Err(_) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
        };
        first_instance = false;

        let connected = match unsafe { ConnectNamedPipe(handle, None) } {
            Ok(()) => true,
            Err(e) => e.code() == ERROR_PIPE_CONNECTED.to_hresult(),
        };
        if !connected || shutdown.load(Ordering::Acquire) {
            unsafe {
                let _ = CloseHandle(handle);
            }
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            continue;
        }

        // Wrap into `File` before spawning so ownership always closes the handle on exit.
        let pipe = unsafe { File::from_raw_handle(handle.0) };
        let disp = Arc::clone(&dispatcher);
        let ui_clone = ui.clone();
        let stop = Arc::clone(&shutdown);
        let _ = std::thread::Builder::new()
            .name("mei-pipe-client".into())
            .stack_size(256 * 1024)
            .spawn(move || handle_client(pipe, disp, ui_clone, stop));
    }
}

fn handle_client(
    mut pipe: File,
    dispatcher: Arc<Mutex<ServerDispatcher>>,
    ui: UiHandle,
    shutdown: Arc<AtomicBool>,
) {
    let mut owned_sessions: Vec<u64> = Vec::new();
    while !shutdown.load(Ordering::Acquire) {
        let req = match mei_ipc::read_request(&mut pipe) {
            Ok(r) => r,
            Err(_) => break,
        };
        // A connection may only act on sessions it created (no cross-app reads or tampering).
        if req
            .session_id()
            .is_some_and(|id| !owned_sessions.contains(&id))
        {
            if mei_ipc::write_response(&mut pipe, &Response::Error("unknown session".into()))
                .is_err()
            {
                break;
            }
            continue;
        }
        let destroyed_id = match req {
            Request::DestroySession { session_id } => Some(session_id),
            _ => None,
        };
        let menu_action = match req {
            Request::ExecuteMenuCommand { cmd, .. } => Some((Some(cmd), None)),
            Request::OpenMenu { x, y, .. } => Some((None, Some((x, y)))),
            _ => None,
        };
        let key_ch = match &req {
            Request::KeyEvent {
                ch,
                is_key_up: false,
                ..
            } => *ch,
            _ => None,
        };
        let (resp, ui_state, warmup) = {
            let mut d = dispatcher.lock().unwrap_or_else(|e| e.into_inner());
            let (resp, ui_state) = d.handle(req);
            let warmup = match &resp {
                Response::Key(kr)
                    if kr.commit_text.is_some()
                        || (!kr.eaten
                            && kr.input_mode == mei_ipc::InputModeWire::Zh
                            && key_ch.is_some_and(|c| !c.is_control())) =>
                {
                    d.pending_neural_warmup()
                }
                _ => None,
            };
            (resp, ui_state, warmup)
        };
        if let Some(id) = destroyed_id {
            owned_sessions.retain(|&s| s != id);
        }
        if let Response::SessionCreated { session_id, .. } = resp {
            owned_sessions.push(session_id);
        }
        // Reply to the host TSF client before waking the Direct2D UI thread or pre-warming
        // `NeuralKvCache` so inline preedit / committed text lands with zero prefill blocking.
        let write_ok = mei_ipc::write_response(&mut pipe, &resp).is_ok();
        if let Some(state) = ui_state {
            ui.post_state(state);
        }
        if let Some((nlm, ctx)) = warmup {
            mei_core::decoder::warm_neural_context(&nlm, &ctx);
        }
        if matches!(resp, Response::Ack)
            && let Some((cmd_opt, open_opt)) = menu_action
        {
            if let Some(cmd) = cmd_opt {
                ui.post_menu_command(cmd);
            }
            if let Some((x, y)) = open_opt {
                ui.post_open_menu(x, y);
            }
        }
        if !write_ok {
            break;
        }
    }

    if !owned_sessions.is_empty() {
        let mut hide_state = None;
        {
            let mut d = dispatcher.lock().unwrap_or_else(|e| e.into_inner());
            for id in owned_sessions {
                if let Some(state) = d.cleanup_session(id) {
                    hide_state = Some(state);
                }
            }
        }
        if let Some(state) = hide_state {
            ui.post_state(state);
        }
    }
}
