//! Per-user Named Pipe IPC client connecting `mei_tsf.dll` to `mei-server.exe`.
//!
//! All failures degrade gracefully (`None`) so host applications never hang or lose
//! keyboard input if `mei-server.exe` is unavailable, stalls, or restarts mid-session:
//! every request/response exchange is bounded by `IPC_TIMEOUT` via overlapped I/O.

use std::ffi::OsString;
use std::io::{self, Read, Write};
use std::mem::size_of;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use mei_ipc::{
    CandidatePageWire, CaretRect, InputModeWire, KeyModifiers, KeyResponse, MenuStateWire,
    Request, Response,
};
use windows::Win32::Foundation::{
    CloseHandle, ERROR_IO_PENDING, GENERIC_READ, GENERIC_WRITE, HANDLE, HLOCAL, LocalFree,
    WAIT_OBJECT_0,
};
use windows::Win32::Security::Authorization::{
    ConvertSidToStringSidW, GetSecurityInfo, SE_KERNEL_OBJECT,
};
use windows::Win32::Security::{
    GetTokenInformation, OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID, TOKEN_QUERY,
    TOKEN_USER, TokenUser,
};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_FLAG_OVERLAPPED, FILE_SHARE_MODE, OPEN_EXISTING, ReadFile,
    SECURITY_IDENTIFICATION, SECURITY_SQOS_PRESENT, WriteFile,
};
use windows::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
use windows::Win32::System::LibraryLoader::GetModuleFileNameW;
use windows::Win32::System::Pipes::WaitNamedPipeW;
use windows::Win32::System::Threading::{
    CREATE_NO_WINDOW, CreateEventW, CreateProcessW, GetCurrentProcess, GetCurrentProcessId,
    OpenProcessToken, PROCESS_INFORMATION, STARTUPINFOW, WaitForSingleObject,
};
use windows_core::{PCWSTR, PWSTR};

use crate::dll_hmodule;

const PIPE_WAIT_MS: u32 = 150;
const SPAWN_COOLDOWN: Duration = Duration::from_secs(5);
const POST_SPAWN_RETRIES: usize = 3;
const POST_SPAWN_RETRY_DELAY: Duration = Duration::from_millis(50);
/// Upper bound for one request/response exchange on the host's UI thread. Normal
/// round trips take well under 2 ms; on timeout the connection is dropped and the
/// key passes through to the host.
const IPC_TIMEOUT: Duration = Duration::from_millis(500);

/// Overlapped (asynchronous) pipe handle whose reads and writes give up at `deadline`.
struct PipeConn {
    handle: HANDLE,
    event: HANDLE,
    deadline: Instant,
}

impl PipeConn {
    fn io(&mut self, buf_ptr: *mut u8, len: usize, write: bool) -> io::Result<usize> {
        let mut ov = OVERLAPPED {
            hEvent: self.event,
            ..Default::default()
        };
        let started = unsafe {
            if write {
                WriteFile(
                    self.handle,
                    Some(std::slice::from_raw_parts(buf_ptr, len)),
                    None,
                    Some(&mut ov),
                )
            } else {
                ReadFile(
                    self.handle,
                    Some(std::slice::from_raw_parts_mut(buf_ptr, len)),
                    None,
                    Some(&mut ov),
                )
            }
        };
        if let Err(e) = started
            && e.code() != ERROR_IO_PENDING.to_hresult()
        {
            return Err(io::Error::other(e));
        }
        let remaining_ms = self
            .deadline
            .saturating_duration_since(Instant::now())
            .as_millis() as u32;
        let mut transferred = 0u32;
        if unsafe { WaitForSingleObject(self.event, remaining_ms) } != WAIT_OBJECT_0 {
            unsafe {
                let _ = CancelIoEx(self.handle, Some(&ov));
                // Wait for the cancellation so `ov` and the buffer are no longer in use.
                let _ = GetOverlappedResult(self.handle, &ov, &mut transferred, true);
            }
            return Err(io::Error::new(io::ErrorKind::TimedOut, "mei-server IPC timeout"));
        }
        unsafe { GetOverlappedResult(self.handle, &ov, &mut transferred, false) }
            .map_err(io::Error::other)?;
        Ok(transferred as usize)
    }
}

impl Read for PipeConn {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.io(buf.as_mut_ptr(), buf.len(), false)
    }
}

impl Write for PipeConn {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.io(buf.as_ptr().cast_mut(), buf.len(), true)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for PipeConn {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.handle);
            let _ = CloseHandle(self.event);
        }
    }
}

/// One bounded request/response exchange.
fn exchange(pipe: &mut PipeConn, req: &Request) -> io::Result<Response> {
    pipe.deadline = Instant::now() + IPC_TIMEOUT;
    mei_ipc::write_request(pipe, req)?;
    mei_ipc::read_response(pipe)
}

/// Persistent per-TSF-instance IPC client for `mei-server.exe`.
pub struct IpcClient {
    pipe_name_wide: Option<Vec<u16>>,
    user_sid: Option<String>,
    pipe: Option<PipeConn>,
    session_id: Option<u64>,
    last_spawn_attempt: Option<Instant>,
    ui_less: bool,
    last_input_mode: InputModeWire,
}

impl Default for IpcClient {
    fn default() -> Self {
        Self {
            pipe_name_wide: None,
            user_sid: None,
            pipe: None,
            session_id: None,
            last_spawn_attempt: None,
            ui_less: false,
            last_input_mode: InputModeWire::Zh,
        }
    }
}

impl IpcClient {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sends a request bound to the active session, auto-connecting and creating a
    /// session if needed. Drops the connection and returns `None` on any IPC failure.
    pub fn roundtrip(&mut self, build_req: impl FnOnce(u64) -> Request) -> Option<Response> {
        let session_id = self.ensure_session()?;
        let req = build_req(session_id);
        let pipe = self.pipe.as_mut()?;

        match exchange(pipe, &req) {
            Ok(Response::Error(_)) => {
                self.session_id = None;
                None
            }
            Ok(resp) => Some(resp),
            Err(_) => {
                self.disconnect();
                None
            }
        }
    }

    pub fn send_key_event(
        &mut self,
        vk: u16,
        ch: Option<char>,
        modifiers: KeyModifiers,
        is_key_up: bool,
        test_only: bool,
    ) -> Option<KeyResponse> {
        match self.roundtrip(|session_id| Request::KeyEvent {
            session_id,
            vk,
            ch,
            modifiers,
            is_key_up,
            test_only,
        }) {
            Some(Response::Key(kr)) => {
                self.last_input_mode = kr.input_mode;
                Some(kr)
            }
            _ => None,
        }
    }

    pub fn last_input_mode(&self) -> InputModeWire {
        self.last_input_mode
    }

    pub fn set_input_mode(&mut self, mode: InputModeWire) -> bool {
        if self
            .roundtrip(|session_id| Request::SetInputMode { session_id, mode })
            .is_some()
        {
            self.last_input_mode = mode;
            true
        } else {
            false
        }
    }

    pub fn get_menu_state(&mut self) -> Option<MenuStateWire> {
        match self.roundtrip(|session_id| Request::GetMenuState { session_id }) {
            Some(Response::MenuState(st)) => {
                self.last_input_mode = st.input_mode;
                Some(st)
            }
            _ => None,
        }
    }

    pub fn execute_menu_command(&mut self, cmd: u32) -> bool {
        let ok = self
            .roundtrip(|session_id| Request::ExecuteMenuCommand { session_id, cmd })
            .is_some();
        if ok {
            match cmd {
                mei_ipc::menu_cmd::MODE_ZH => self.last_input_mode = InputModeWire::Zh,
                mei_ipc::menu_cmd::MODE_EN => self.last_input_mode = InputModeWire::En,
                _ => {}
            }
        }
        ok
    }

    pub fn open_menu(&mut self, x: i32, y: i32) -> bool {
        self.roundtrip(|session_id| Request::OpenMenu { session_id, x, y })
            .is_some()
    }

    pub fn update_caret_rect(&mut self, rect: CaretRect) {
        if self.session_id.is_none() {
            return;
        }
        let _ = self.roundtrip(|session_id| Request::UpdateCaretRect { session_id, rect });
    }

    pub fn focus_changed(&mut self, focused: bool) {
        // Avoid spawning the server merely to report focus loss on an unused instance.
        if !focused && self.session_id.is_none() {
            return;
        }
        let _ = self.roundtrip(|session_id| Request::FocusChanged {
            session_id,
            focused,
        });
    }

    pub fn committed_backspace(&mut self, deleted_utf16: u32) {
        if self.session_id.is_none() {
            return;
        }
        let _ = self.roundtrip(|session_id| Request::CommittedBackspace {
            session_id,
            deleted_utf16,
        });
    }

    pub fn context_reset(&mut self) {
        if self.session_id.is_none() {
            return;
        }
        let _ = self.roundtrip(|session_id| Request::ContextReset { session_id });
    }

    /// Records TSF UI-less mode and immediately notifies the server if a session is live.
    pub fn set_ui_less(&mut self, ui_less: bool) {
        let changed = self.ui_less != ui_less;
        self.ui_less = ui_less;
        if changed && self.session_id.is_some() {
            let _ = self.roundtrip(|session_id| Request::SetUiLess {
                session_id,
                ui_less,
            });
        }
    }

    /// Fetches the active candidate page for TSF UI-less (`ITfCandidateListUIElement`) rendering.
    pub fn get_candidates(&mut self) -> Option<CandidatePageWire> {
        self.session_id?;
        match self.roundtrip(|session_id| Request::GetCandidates { session_id }) {
            Some(Response::Candidates(page)) => Some(page),
            _ => None,
        }
    }

    /// Cleanly destroys the active server session (if any) and closes the pipe handle.
    pub fn destroy_session(&mut self) {
        if let (Some(mut pipe), Some(session_id)) = (self.pipe.take(), self.session_id.take()) {
            let _ = exchange(&mut pipe, &Request::DestroySession { session_id });
        } else {
            self.disconnect();
        }
    }

    fn disconnect(&mut self) {
        self.pipe = None;
        self.session_id = None;
    }

    fn ensure_session(&mut self) -> Option<u64> {
        if self.pipe.is_some()
            && let Some(id) = self.session_id
        {
            return Some(id);
        }

        if self.pipe.is_none() {
            self.connect_pipe()?;
        }

        let client_pid = unsafe { GetCurrentProcessId() };
        let req = Request::CreateSession { client_pid };
        let pipe = self.pipe.as_mut()?;

        match exchange(pipe, &req) {
            Ok(Response::SessionCreated {
                session_id,
                input_mode,
            }) => {
                self.session_id = Some(session_id);
                self.last_input_mode = input_mode;
                if self.ui_less {
                    let ui_req = Request::SetUiLess {
                        session_id,
                        ui_less: true,
                    };
                    if exchange(pipe, &ui_req).is_err() {
                        self.disconnect();
                        return None;
                    }
                }
                Some(session_id)
            }
            _ => {
                self.disconnect();
                None
            }
        }
    }

    fn connect_pipe(&mut self) -> Option<()> {
        if self.pipe_name_wide.is_none() {
            let sid = current_user_sid()?;
            let name = mei_ipc::pipe_name_for_sid(&sid);
            let mut wide: Vec<u16> = name.encode_utf16().collect();
            wide.push(0);
            self.pipe_name_wide = Some(wide);
            self.user_sid = Some(sid);
        }
        let pipe_wide = self.pipe_name_wide.as_deref()?;
        let user_sid = self.user_sid.as_deref()?;

        if let Some(conn) = open_pipe_with_wait(pipe_wide, user_sid) {
            self.pipe = Some(conn);
            return Some(());
        }

        let now = Instant::now();
        let can_spawn = self
            .last_spawn_attempt
            .is_none_or(|prev| now.duration_since(prev) >= SPAWN_COOLDOWN);
        if !can_spawn {
            return None;
        }
        self.last_spawn_attempt = Some(now);

        if !spawn_sibling_server() {
            return None;
        }

        for _ in 0..POST_SPAWN_RETRIES {
            thread::sleep(POST_SPAWN_RETRY_DELAY);
            if let Some(conn) = open_pipe_with_wait(pipe_wide, user_sid) {
                self.pipe = Some(conn);
                return Some(());
            }
        }

        None
    }
}

/// Opens the pipe for overlapped I/O with identification-only impersonation (the server
/// can never act as this client), and accepts it only if the pipe is owned by this user,
/// so a squatter that pre-created the name cannot receive keystrokes.
fn try_open_pipe(pipe_wide: &[u16], user_sid: &str) -> Option<PipeConn> {
    let handle = unsafe {
        CreateFileW(
            PCWSTR(pipe_wide.as_ptr()),
            GENERIC_READ.0 | GENERIC_WRITE.0,
            FILE_SHARE_MODE(0),
            None,
            OPEN_EXISTING,
            FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION,
            None,
        )
    }
    .ok()?;
    if handle.is_invalid() {
        return None;
    }
    let event = match unsafe { CreateEventW(None, true, false, PCWSTR::null()) } {
        Ok(ev) => ev,
        Err(_) => {
            let _ = unsafe { CloseHandle(handle) };
            return None;
        }
    };
    let conn = PipeConn {
        handle,
        event,
        deadline: Instant::now(),
    };
    (pipe_owner_sid(handle)?.as_str() == user_sid).then_some(conn)
}

fn pipe_owner_sid(handle: HANDLE) -> Option<String> {
    let mut owner = PSID::default();
    let mut sd = PSECURITY_DESCRIPTOR::default();
    let status = unsafe {
        GetSecurityInfo(
            handle,
            SE_KERNEL_OBJECT,
            OWNER_SECURITY_INFORMATION,
            Some(&mut owner),
            None,
            None,
            None,
            Some(&mut sd),
        )
    };
    if status.is_err() {
        return None;
    }
    let mut sid_pwstr = PWSTR::null();
    let sid = unsafe { ConvertSidToStringSidW(owner, &mut sid_pwstr) }
        .ok()
        .and_then(|()| unsafe { sid_pwstr.to_string() }.ok());
    unsafe {
        if !sid_pwstr.is_null() {
            let _ = LocalFree(Some(HLOCAL(sid_pwstr.0.cast())));
        }
        let _ = LocalFree(Some(HLOCAL(sd.0)));
    }
    sid
}

fn open_pipe_with_wait(pipe_wide: &[u16], user_sid: &str) -> Option<PipeConn> {
    if let Some(conn) = try_open_pipe(pipe_wide, user_sid) {
        return Some(conn);
    }
    if unsafe { WaitNamedPipeW(PCWSTR(pipe_wide.as_ptr()), PIPE_WAIT_MS) }.as_bool() {
        return try_open_pipe(pipe_wide, user_sid);
    }
    None
}

fn current_user_sid() -> Option<String> {
    let mut token = HANDLE::default();
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) }.ok()?;
    struct HandleGuard(HANDLE);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
    let _token_guard = HandleGuard(token);

    let mut needed = 0u32;
    let _ = unsafe { GetTokenInformation(token, TokenUser, None, 0, &mut needed) };
    if (needed as usize) < size_of::<TOKEN_USER>() {
        return None;
    }

    // Align buffer to 8 bytes so casting to `TOKEN_USER` is properly aligned.
    let mut buf = vec![0u64; (needed as usize).div_ceil(size_of::<u64>())];
    unsafe {
        GetTokenInformation(
            token,
            TokenUser,
            Some(buf.as_mut_ptr().cast()),
            needed,
            &mut needed,
        )
    }
    .ok()?;

    let token_user = unsafe { &*(buf.as_ptr().cast::<TOKEN_USER>()) };
    let mut sid_pwstr = PWSTR::null();
    unsafe { ConvertSidToStringSidW(token_user.User.Sid, &mut sid_pwstr) }.ok()?;
    if sid_pwstr.is_null() {
        return None;
    }
    let sid = unsafe { sid_pwstr.to_string() }.ok();
    let _ = unsafe { LocalFree(Some(HLOCAL(sid_pwstr.0.cast()))) };
    sid
}

fn spawn_sibling_server() -> bool {
    let Some(hmod) = dll_hmodule() else {
        return false;
    };

    let mut buf = vec![0u16; 512];
    let len = loop {
        let n = unsafe { GetModuleFileNameW(Some(hmod), &mut buf) } as usize;
        if n == 0 {
            return false;
        }
        if n < buf.len() {
            break n;
        }
        if buf.len() >= 32_768 {
            return false;
        }
        buf.resize(buf.len() * 2, 0);
    };

    let dll_path = PathBuf::from(OsString::from_wide(&buf[..len]));
    let Some(dir) = dll_path.parent() else {
        return false;
    };
    let server_path = dir.join("mei-server.exe");
    if !server_path.is_file() {
        return false;
    }

    let app_wide: Vec<u16> = server_path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let dir_wide: Vec<u16> = dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    let si = STARTUPINFOW {
        cb: size_of::<STARTUPINFOW>() as u32,
        ..Default::default()
    };
    let mut pi = PROCESS_INFORMATION::default();

    let ok = unsafe {
        CreateProcessW(
            PCWSTR(app_wide.as_ptr()),
            None,
            None,
            None,
            false,
            CREATE_NO_WINDOW,
            None,
            PCWSTR(dir_wide.as_ptr()),
            &si,
            &mut pi,
        )
    }
    .is_ok();

    if ok {
        let _ = unsafe { CloseHandle(pi.hProcess) };
        let _ = unsafe { CloseHandle(pi.hThread) };
    }
    ok
}
