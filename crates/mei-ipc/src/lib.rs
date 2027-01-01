//! Zero-dependency binary wire protocol shared between `mei-tsf.dll` (thin Windows
//! TSF COM client) and `mei-server.exe` (single per-user engine & candidate UI daemon).
//!
//! Frame format: `[u32 LE payload_len][u8 PROTOCOL_VERSION][u8 tag][fields...]`.

use std::io::{self, Read, Write};

pub const PROTOCOL_VERSION: u8 = 3;
pub const MAX_FRAME_LEN: usize = 64 * 1024;
/// Candidates-per-page range shared by config, CLI flags and the menu (5 / 7 / 9).
pub const MIN_CANDIDATES_PER_PAGE: usize = 5;
pub const MAX_CANDIDATES_PER_PAGE: usize = 9;

/// Marker placed in `SendInput` `dwExtraInfo` of the synthetic digit key injected when a
/// popup candidate is clicked. The click itself is armed server-side
/// (`ServerDispatcher::arm_candidate_click`), so that digit always selects the candidate.
pub const SYNTHETIC_CLICK_EXTRA_INFO: usize = 0x4D45_4931; // "MEI1"

// Standard Windows Virtual-Key codes (`winuser.h`) shared between `mei-tsf` and `mei-server`
// so unconsumed-key / navigation context rules stay strictly identical across client and server.
pub const VK_BACK: u16 = 0x08;
pub const VK_TAB: u16 = 0x09;
pub const VK_RETURN: u16 = 0x0D;
pub const VK_SHIFT: u16 = 0x10;
pub const VK_CONTROL: u16 = 0x11;
pub const VK_MENU: u16 = 0x12;
pub const VK_CAPITAL: u16 = 0x14;
pub const VK_PRIOR: u16 = 0x21; // PageUp
pub const VK_NEXT: u16 = 0x22; // PageDown
pub const VK_END: u16 = 0x23;
pub const VK_HOME: u16 = 0x24;
pub const VK_LEFT: u16 = 0x25;
pub const VK_UP: u16 = 0x26;
pub const VK_RIGHT: u16 = 0x27;
pub const VK_DOWN: u16 = 0x28;
pub const VK_DELETE: u16 = 0x2E;
pub const VK_LWIN: u16 = 0x5B;
pub const VK_RWIN: u16 = 0x5C;
pub const VK_LSHIFT: u16 = 0xA0;
pub const VK_RSHIFT: u16 = 0xA1;
pub const VK_LCONTROL: u16 = 0xA2;
pub const VK_RCONTROL: u16 = 0xA3;
pub const VK_LMENU: u16 = 0xA4;
pub const VK_RMENU: u16 = 0xA5;

#[inline]
pub const fn is_shift_vk(vk: u16) -> bool {
    matches!(vk, VK_SHIFT | VK_LSHIFT | VK_RSHIFT)
}

#[inline]
pub const fn is_non_shift_modifier_vk(vk: u16) -> bool {
    matches!(
        vk,
        VK_CONTROL
            | VK_LCONTROL
            | VK_RCONTROL
            | VK_MENU
            | VK_LMENU
            | VK_RMENU
            | VK_LWIN
            | VK_RWIN
            | VK_CAPITAL
    )
}

#[inline]
pub const fn is_modifier_vk(vk: u16) -> bool {
    is_shift_vk(vk) || is_non_shift_modifier_vk(vk)
}

#[inline]
pub const fn is_context_breaking_nav_vk(vk: u16) -> bool {
    matches!(
        vk,
        VK_RETURN
            | VK_TAB
            | VK_DELETE
            | VK_LEFT
            | VK_RIGHT
            | VK_UP
            | VK_DOWN
            | VK_HOME
            | VK_END
            | VK_PRIOR
            | VK_NEXT
    )
}

/// Shared command IDs for the Windows taskbar `中`/`英` right-click menu.
pub mod menu_cmd {
    pub const MODE_ZH: u32 = 1998;
    pub const MODE_EN: u32 = 1999;
    pub const OPEN_EMOJI: u32 = 2000;
    pub const PAGE_COMMA_PERIOD: u32 = 2001;
    pub const PAGE_MINUS_EQUAL: u32 = 2002;
    pub const PAGE_BOTH: u32 = 2003;
    pub const SIZE_5: u32 = 2011;
    pub const SIZE_7: u32 = 2012;
    pub const SIZE_9: u32 = 2013;
    pub const FUZZY_NONE: u32 = 2021;
    pub const FUZZY_COMMON: u32 = 2022;
    pub const FUZZY_ALL: u32 = 2023;
    pub const LM_NGRAM: u32 = 2026;
    pub const LM_NEURAL: u32 = 2027;
    pub const FULL_PUNCT: u32 = 2032;
    pub const OPEN_CONFIG_DIR: u32 = 2041;
    pub const EXIT: u32 = 2099;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PageKeysWire {
    CommaPeriod = 0,
    MinusEqual = 1,
    Both = 2,
}

impl PageKeysWire {
    fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            0 => Ok(Self::CommaPeriod),
            1 => Ok(Self::MinusEqual),
            2 => Ok(Self::Both),
            _ => Err(invalid_data("invalid PageKeysWire")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FuzzyWire {
    None = 0,
    Common = 1,
    All = 2,
}

impl FuzzyWire {
    fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Common),
            2 => Ok(Self::All),
            _ => Err(invalid_data("invalid FuzzyWire")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LmBackendWire {
    Ngram = 0,
    Neural = 1,
}

impl LmBackendWire {
    fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            0 => Ok(Self::Ngram),
            1 => Ok(Self::Neural),
            _ => Err(invalid_data("invalid LmBackendWire")),
        }
    }
}

/// Snapshot of live settings used to populate checkmarks in the taskbar `中`/`英` right-click menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MenuStateWire {
    pub input_mode: InputModeWire,
    pub page_keys: PageKeysWire,
    /// Candidates per page (`5..=9`).
    pub page_size: u8,
    pub fuzzy: FuzzyWire,
    pub lm_backend: LmBackendWire,
    pub neural_available: bool,
    pub full_width_punct: bool,
}

impl Default for MenuStateWire {
    fn default() -> Self {
        Self {
            input_mode: InputModeWire::Zh,
            page_keys: PageKeysWire::CommaPeriod,
            page_size: 7,
            fuzzy: FuzzyWire::None,
            lm_backend: LmBackendWire::Ngram,
            neural_available: false,
            full_width_punct: true,
        }
    }
}

/// Canonical per-user Windows Named Pipe path shared by server and TSF client.
pub fn pipe_name_for_sid(sid: &str) -> String {
    format!(r"\\.\pipe\mei-ime-{sid}")
}

/// Canonical per-user single-instance mutex name for `mei-server.exe`.
pub fn mutex_name_for_sid(sid: &str) -> String {
    format!(r"Local\MeiImeServer-{sid}")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum InputModeWire {
    Zh = 0,
    En = 1,
}

impl InputModeWire {
    fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            0 => Ok(Self::Zh),
            1 => Ok(Self::En),
            _ => Err(invalid_data("invalid InputModeWire")),
        }
    }
}

/// Bitflags describing keyboard modifier states at keystroke time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeyModifiers(pub u8);

impl KeyModifiers {
    pub const SHIFT: u8 = 1 << 0;
    pub const CTRL: u8 = 1 << 1;
    pub const ALT: u8 = 1 << 2;
    pub const WIN: u8 = 1 << 3;
    pub const CAPS_LOCK: u8 = 1 << 4;
    /// Set on `WM_KEYDOWN` when bit 30 of `lParam` indicates a keyboard auto-repeat
    /// (key was already down prior to this message).
    pub const KEY_REPEAT: u8 = 1 << 5;

    #[inline]
    pub const fn shift(self) -> bool {
        (self.0 & Self::SHIFT) != 0
    }

    #[inline]
    pub const fn ctrl(self) -> bool {
        (self.0 & Self::CTRL) != 0
    }

    #[inline]
    pub const fn alt(self) -> bool {
        (self.0 & Self::ALT) != 0
    }

    #[inline]
    pub const fn win(self) -> bool {
        (self.0 & Self::WIN) != 0
    }

    #[inline]
    pub const fn caps_lock(self) -> bool {
        (self.0 & Self::CAPS_LOCK) != 0
    }

    #[inline]
    pub const fn key_repeat(self) -> bool {
        (self.0 & Self::KEY_REPEAT) != 0
    }

    #[inline]
    pub const fn has_shortcut_mod(self) -> bool {
        (self.0 & (Self::CTRL | Self::ALT | Self::WIN)) != 0
    }
}

/// Screen-space caret rectangle reported by `ITfContextView::GetTextExt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CaretRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
    pub dpi: u32,
}

/// Inline TSF composition state returned to `mei-tsf.dll`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreeditPayload {
    pub text: String,
    pub cursor_utf16: u32,
    pub locked_utf16: u32,
}

/// Outcome of handling a single keyboard event (executed exactly once per key).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyResponse {
    pub eaten: bool,
    pub commit_text: Option<String>,
    pub preedit: Option<PreeditPayload>,
    pub input_mode: InputModeWire,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    CreateSession,
    DestroySession {
        session_id: u64,
    },
    KeyEvent {
        session_id: u64,
        vk: u16,
        ch: Option<char>,
        modifiers: KeyModifiers,
        is_key_up: bool,
    },
    UpdateCaretRect {
        session_id: u64,
        rect: CaretRect,
    },
    FocusChanged {
        session_id: u64,
        focused: bool,
    },
    CommittedBackspace {
        session_id: u64,
        deleted_utf16: u32,
    },
    ContextReset {
        session_id: u64,
    },
    SetInputMode {
        session_id: u64,
        mode: InputModeWire,
    },
    ForgetCandidate {
        session_id: u64,
        index_in_page: u8,
    },
    /// Marks a session as TSF UI-less (e.g. DirectX fullscreen game rendering candidates
    /// natively via `ITfCandidateListUIElement`), suppressing the server desktop popup.
    SetUiLess {
        session_id: u64,
        ui_less: bool,
    },
    /// Fetches the active candidate page for TSF UI-less (`ITfCandidateListUIElement`) clients.
    GetCandidates {
        session_id: u64,
    },
    /// Fetches live input mode & config state for populating the taskbar LangBar right-click menu.
    GetMenuState {
        session_id: u64,
    },
    /// Executes a `menu_cmd::*` command selected from the taskbar LangBar right-click menu.
    ExecuteMenuCommand {
        session_id: u64,
        cmd: u32,
    },
    /// Opens the server-side popup menu at screen coordinates `(x, y)` (fallback for `TF_LBI_CLK_RIGHT`).
    OpenMenu {
        session_id: u64,
        x: i32,
        y: i32,
    },
}

impl Request {
    /// Session this request acts on (`None` only for `CreateSession`). The server only
    /// serves sessions created on the same connection.
    pub fn session_id(&self) -> Option<u64> {
        match *self {
            Self::CreateSession => None,
            Self::DestroySession { session_id }
            | Self::KeyEvent { session_id, .. }
            | Self::UpdateCaretRect { session_id, .. }
            | Self::FocusChanged { session_id, .. }
            | Self::CommittedBackspace { session_id, .. }
            | Self::ContextReset { session_id }
            | Self::SetInputMode { session_id, .. }
            | Self::ForgetCandidate { session_id, .. }
            | Self::SetUiLess { session_id, .. }
            | Self::GetCandidates { session_id }
            | Self::GetMenuState { session_id }
            | Self::ExecuteMenuCommand { session_id, .. }
            | Self::OpenMenu { session_id, .. } => Some(session_id),
        }
    }
}

/// Compact active candidate page returned to TSF UI-less clients (`ITfCandidateListUIElement`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CandidatePageWire {
    pub visible: bool,
    pub page: u16,
    pub page_count: u16,
    pub highlighted: u8,
    pub items: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Response {
    SessionCreated {
        session_id: u64,
        input_mode: InputModeWire,
    },
    Key(KeyResponse),
    Ack,
    Error(String),
    Candidates(CandidatePageWire),
    MenuState(MenuStateWire),
}

/// Single candidate entry displayed in the server-side floating candidate bar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateItem {
    pub text: String,
    /// `true` when this is a single-word candidate that can be forgotten/tombstoned.
    pub can_forget: bool,
    /// `true` when this word is currently present in `UserMemory`.
    pub from_user: bool,
}

/// Server-side UI snapshot passed from the dispatcher to the Direct2D popup window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateWindowState {
    pub visible: bool,
    pub page: u16,
    pub page_count: u16,
    pub highlighted: u8,
    pub input_mode: InputModeWire,
    /// `true` only when `input_mode` was explicitly toggled (e.g. via `Shift`, tray menu,
    /// or taskbar indicator), signaling the UI to show the brief `中`/`英` mode toast.
    pub mode_changed: bool,
    pub items: Vec<CandidateItem>,
    pub caret: CaretRect,
}

impl Default for CandidateWindowState {
    fn default() -> Self {
        Self {
            visible: false,
            page: 0,
            page_count: 0,
            highlighted: 0,
            input_mode: InputModeWire::Zh,
            mode_changed: false,
            items: Vec::new(),
            caret: CaretRect::default(),
        }
    }
}

fn invalid_data(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

// ---------------------------------------------------------------------------
// Framing helpers
// ---------------------------------------------------------------------------

pub fn write_frame<W: Write>(w: &mut W, payload: &[u8]) -> io::Result<()> {
    if payload.is_empty() || payload.len() > MAX_FRAME_LEN {
        return Err(invalid_data("frame payload length out of bounds"));
    }
    let len = payload.len() as u32;
    let hdr = len.to_le_bytes();
    // Coalesce typical small IPC frames into one stack buffer so unbuffered Named Pipe
    // handles perform a single `WriteFile` syscall instead of two.
    if payload.len() <= 1020 {
        let mut stack = [0u8; 1024];
        stack[..4].copy_from_slice(&hdr);
        stack[4..4 + payload.len()].copy_from_slice(payload);
        w.write_all(&stack[..4 + payload.len()])?;
    } else {
        w.write_all(&hdr)?;
        w.write_all(payload)?;
    }
    w.flush()
}

pub fn read_frame<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_LEN {
        return Err(invalid_data("frame length out of bounds"));
    }
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload)?;
    Ok(payload)
}

pub fn write_request<W: Write>(w: &mut W, req: &Request) -> io::Result<()> {
    write_frame(w, &encode_request(req)?)
}

pub fn read_request<R: Read>(r: &mut R) -> io::Result<Request> {
    decode_request(&read_frame(r)?)
}

pub fn write_response<W: Write>(w: &mut W, resp: &Response) -> io::Result<()> {
    write_frame(w, &encode_response(resp)?)
}

pub fn read_response<R: Read>(r: &mut R) -> io::Result<Response> {
    decode_response(&read_frame(r)?)
}

// ---------------------------------------------------------------------------
// Primitive binary encoder / decoder
// ---------------------------------------------------------------------------

struct Encoder {
    buf: Vec<u8>,
}

impl Encoder {
    fn new(tag: u8) -> Self {
        let mut buf = Vec::with_capacity(64);
        buf.push(PROTOCOL_VERSION);
        buf.push(tag);
        Self { buf }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn str(&mut self, s: &str) -> io::Result<()> {
        let len = u16::try_from(s.len()).map_err(|_| invalid_data("string exceeds u16"))?;
        self.u16(len);
        self.buf.extend_from_slice(s.as_bytes());
        Ok(())
    }

    fn opt_str(&mut self, s: Option<&str>) -> io::Result<()> {
        match s {
            None => {
                self.u8(0);
                Ok(())
            }
            Some(v) => {
                self.u8(1);
                self.str(v)
            }
        }
    }

    fn finish(self) -> io::Result<Vec<u8>> {
        if self.buf.len() > MAX_FRAME_LEN {
            return Err(invalid_data("encoded message exceeds MAX_FRAME_LEN"));
        }
        Ok(self.buf)
    }
}

struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    fn new(buf: &'a [u8]) -> io::Result<(u8, Self)> {
        let mut d = Self { buf, pos: 0 };
        let ver = d.u8()?;
        if ver != PROTOCOL_VERSION {
            return Err(invalid_data("protocol version mismatch"));
        }
        let tag = d.u8()?;
        Ok((tag, d))
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| invalid_data("buffer length overflow"))?;
        if end > self.buf.len() {
            return Err(invalid_data("unexpected EOF in IPC frame"));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> io::Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid_data("invalid bool byte")),
        }
    }

    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> io::Result<String> {
        let len = self.u16()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| invalid_data("invalid UTF-8 string"))
    }

    fn opt_string(&mut self) -> io::Result<Option<String>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.string()?)),
            _ => Err(invalid_data("invalid Option tag")),
        }
    }

    fn expect_eof(&self) -> io::Result<()> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(invalid_data("trailing bytes in IPC frame"))
        }
    }
}

// ---------------------------------------------------------------------------
// Request / Response codecs
// ---------------------------------------------------------------------------

pub fn encode_request(req: &Request) -> io::Result<Vec<u8>> {
    match req {
        Request::CreateSession => Encoder::new(1).finish(),
        Request::DestroySession { session_id } => {
            let mut e = Encoder::new(2);
            e.u64(*session_id);
            e.finish()
        }
        Request::KeyEvent {
            session_id,
            vk,
            ch,
            modifiers,
            is_key_up,
        } => {
            let mut e = Encoder::new(3);
            e.u64(*session_id);
            e.u16(*vk);
            match ch {
                None => e.u32(u32::MAX),
                Some(c) => e.u32(*c as u32),
            }
            e.u8(modifiers.0);
            e.bool(*is_key_up);
            e.finish()
        }
        Request::UpdateCaretRect { session_id, rect } => {
            let mut e = Encoder::new(4);
            e.u64(*session_id);
            e.i32(rect.left);
            e.i32(rect.top);
            e.i32(rect.right);
            e.i32(rect.bottom);
            e.u32(rect.dpi);
            e.finish()
        }
        Request::FocusChanged {
            session_id,
            focused,
        } => {
            let mut e = Encoder::new(5);
            e.u64(*session_id);
            e.bool(*focused);
            e.finish()
        }
        Request::CommittedBackspace {
            session_id,
            deleted_utf16,
        } => {
            let mut e = Encoder::new(6);
            e.u64(*session_id);
            e.u32(*deleted_utf16);
            e.finish()
        }
        Request::ContextReset { session_id } => {
            let mut e = Encoder::new(7);
            e.u64(*session_id);
            e.finish()
        }
        Request::SetInputMode { session_id, mode } => {
            let mut e = Encoder::new(8);
            e.u64(*session_id);
            e.u8(*mode as u8);
            e.finish()
        }
        Request::ForgetCandidate {
            session_id,
            index_in_page,
        } => {
            let mut e = Encoder::new(9);
            e.u64(*session_id);
            e.u8(*index_in_page);
            e.finish()
        }
        Request::SetUiLess {
            session_id,
            ui_less,
        } => {
            let mut e = Encoder::new(10);
            e.u64(*session_id);
            e.bool(*ui_less);
            e.finish()
        }
        Request::GetCandidates { session_id } => {
            let mut e = Encoder::new(11);
            e.u64(*session_id);
            e.finish()
        }
        Request::GetMenuState { session_id } => {
            let mut e = Encoder::new(12);
            e.u64(*session_id);
            e.finish()
        }
        Request::ExecuteMenuCommand { session_id, cmd } => {
            let mut e = Encoder::new(13);
            e.u64(*session_id);
            e.u32(*cmd);
            e.finish()
        }
        Request::OpenMenu { session_id, x, y } => {
            let mut e = Encoder::new(14);
            e.u64(*session_id);
            e.i32(*x);
            e.i32(*y);
            e.finish()
        }
    }
}

pub fn decode_request(buf: &[u8]) -> io::Result<Request> {
    let (tag, mut d) = Decoder::new(buf)?;
    let req = match tag {
        1 => Request::CreateSession,
        2 => Request::DestroySession {
            session_id: d.u64()?,
        },
        3 => {
            let session_id = d.u64()?;
            let vk = d.u16()?;
            let raw_ch = d.u32()?;
            let ch = if raw_ch == u32::MAX {
                None
            } else {
                Some(char::from_u32(raw_ch).ok_or_else(|| invalid_data("invalid char codepoint"))?)
            };
            let modifiers = KeyModifiers(d.u8()?);
            let is_key_up = d.bool()?;
            Request::KeyEvent {
                session_id,
                vk,
                ch,
                modifiers,
                is_key_up,
            }
        }
        4 => Request::UpdateCaretRect {
            session_id: d.u64()?,
            rect: CaretRect {
                left: d.i32()?,
                top: d.i32()?,
                right: d.i32()?,
                bottom: d.i32()?,
                dpi: d.u32()?,
            },
        },
        5 => Request::FocusChanged {
            session_id: d.u64()?,
            focused: d.bool()?,
        },
        6 => Request::CommittedBackspace {
            session_id: d.u64()?,
            deleted_utf16: d.u32()?,
        },
        7 => Request::ContextReset {
            session_id: d.u64()?,
        },
        8 => Request::SetInputMode {
            session_id: d.u64()?,
            mode: InputModeWire::from_u8(d.u8()?)?,
        },
        9 => Request::ForgetCandidate {
            session_id: d.u64()?,
            index_in_page: d.u8()?,
        },
        10 => Request::SetUiLess {
            session_id: d.u64()?,
            ui_less: d.bool()?,
        },
        11 => Request::GetCandidates {
            session_id: d.u64()?,
        },
        12 => Request::GetMenuState {
            session_id: d.u64()?,
        },
        13 => Request::ExecuteMenuCommand {
            session_id: d.u64()?,
            cmd: d.u32()?,
        },
        14 => Request::OpenMenu {
            session_id: d.u64()?,
            x: d.i32()?,
            y: d.i32()?,
        },
        _ => return Err(invalid_data("unknown Request tag")),
    };
    d.expect_eof()?;
    Ok(req)
}

pub fn encode_response(resp: &Response) -> io::Result<Vec<u8>> {
    match resp {
        Response::SessionCreated {
            session_id,
            input_mode,
        } => {
            let mut e = Encoder::new(1);
            e.u64(*session_id);
            e.u8(*input_mode as u8);
            e.finish()
        }
        Response::Key(kr) => {
            let mut e = Encoder::new(2);
            e.bool(kr.eaten);
            e.opt_str(kr.commit_text.as_deref())?;
            match &kr.preedit {
                None => e.u8(0),
                Some(p) => {
                    e.u8(1);
                    e.str(&p.text)?;
                    e.u32(p.cursor_utf16);
                    e.u32(p.locked_utf16);
                }
            }
            e.u8(kr.input_mode as u8);
            e.finish()
        }
        Response::Ack => Encoder::new(3).finish(),
        Response::Error(msg) => {
            let mut e = Encoder::new(4);
            e.str(msg)?;
            e.finish()
        }
        Response::Candidates(c) => {
            let mut e = Encoder::new(5);
            e.bool(c.visible);
            e.u16(c.page);
            e.u16(c.page_count);
            e.u8(c.highlighted);
            let n = u8::try_from(c.items.len())
                .map_err(|_| invalid_data("too many candidate items"))?;
            e.u8(n);
            for item in &c.items {
                e.str(item)?;
            }
            e.finish()
        }
        Response::MenuState(m) => {
            let mut e = Encoder::new(6);
            e.u8(m.input_mode as u8);
            e.u8(m.page_keys as u8);
            e.u8(m.page_size);
            e.u8(m.fuzzy as u8);
            e.u8(m.lm_backend as u8);
            e.bool(m.neural_available);
            e.bool(m.full_width_punct);
            e.finish()
        }
    }
}

pub fn decode_response(buf: &[u8]) -> io::Result<Response> {
    let (tag, mut d) = Decoder::new(buf)?;
    let resp = match tag {
        1 => Response::SessionCreated {
            session_id: d.u64()?,
            input_mode: InputModeWire::from_u8(d.u8()?)?,
        },
        2 => {
            let eaten = d.bool()?;
            let commit_text = d.opt_string()?;
            let preedit = match d.u8()? {
                0 => None,
                1 => {
                    let text = d.string()?;
                    let cursor_utf16 = d.u32()?;
                    let locked_utf16 = d.u32()?;
                    Some(PreeditPayload {
                        text,
                        cursor_utf16,
                        locked_utf16,
                    })
                }
                _ => return Err(invalid_data("invalid Option<PreeditPayload> tag")),
            };
            let input_mode = InputModeWire::from_u8(d.u8()?)?;
            Response::Key(KeyResponse {
                eaten,
                commit_text,
                preedit,
                input_mode,
            })
        }
        3 => Response::Ack,
        4 => Response::Error(d.string()?),
        5 => {
            let visible = d.bool()?;
            let page = d.u16()?;
            let page_count = d.u16()?;
            let highlighted = d.u8()?;
            let n = d.u8()? as usize;
            let mut items = Vec::with_capacity(n.min(MAX_CANDIDATES_PER_PAGE));
            for _ in 0..n {
                items.push(d.string()?);
            }
            Response::Candidates(CandidatePageWire {
                visible,
                page,
                page_count,
                highlighted,
                items,
            })
        }
        6 => Response::MenuState(MenuStateWire {
            input_mode: InputModeWire::from_u8(d.u8()?)?,
            page_keys: PageKeysWire::from_u8(d.u8()?)?,
            page_size: d.u8()?,
            fuzzy: FuzzyWire::from_u8(d.u8()?)?,
            lm_backend: LmBackendWire::from_u8(d.u8()?)?,
            neural_available: d.bool()?,
            full_width_punct: d.bool()?,
        }),
        _ => return Err(invalid_data("unknown Response tag")),
    };
    d.expect_eof()?;
    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn roundtrip_all_requests_and_responses() {
        let requests = vec![
            Request::CreateSession,
            Request::DestroySession { session_id: 99 },
            Request::KeyEvent {
                session_id: 7,
                vk: 0x41,
                ch: Some('a'),
                modifiers: KeyModifiers(KeyModifiers::SHIFT | KeyModifiers::CAPS_LOCK),
                is_key_up: false,
            },
            Request::KeyEvent {
                session_id: 7,
                vk: 0x10,
                ch: None,
                modifiers: KeyModifiers::default(),
                is_key_up: true,
            },
            Request::UpdateCaretRect {
                session_id: 7,
                rect: CaretRect {
                    left: -100,
                    top: 240,
                    right: -98,
                    bottom: 262,
                    dpi: 144,
                },
            },
            Request::FocusChanged {
                session_id: 7,
                focused: false,
            },
            Request::CommittedBackspace {
                session_id: 7,
                deleted_utf16: 2,
            },
            Request::ContextReset { session_id: 7 },
            Request::SetInputMode {
                session_id: 7,
                mode: InputModeWire::En,
            },
            Request::ForgetCandidate {
                session_id: 7,
                index_in_page: 2,
            },
            Request::SetUiLess {
                session_id: 7,
                ui_less: true,
            },
            Request::GetCandidates { session_id: 7 },
            Request::GetMenuState { session_id: 7 },
            Request::ExecuteMenuCommand {
                session_id: 7,
                cmd: menu_cmd::OPEN_EMOJI,
            },
            Request::OpenMenu {
                session_id: 7,
                x: 1800,
                y: 1040,
            },
        ];

        for req in requests {
            let mut wire = Vec::new();
            write_request(&mut wire, &req).unwrap();
            let decoded = read_request(&mut Cursor::new(&wire)).unwrap();
            assert_eq!(decoded, req);
        }

        let responses = vec![
            Response::SessionCreated {
                session_id: 42,
                input_mode: InputModeWire::Zh,
            },
            Response::Key(KeyResponse {
                eaten: true,
                commit_text: Some("用 Rust 写输入法".into()),
                preedit: Some(PreeditPayload {
                    text: "直接 daziti".into(),
                    cursor_utf16: 9,
                    locked_utf16: 2,
                }),
                input_mode: InputModeWire::Zh,
            }),
            Response::Key(KeyResponse {
                eaten: false,
                commit_text: None,
                preedit: None,
                input_mode: InputModeWire::En,
            }),
            Response::Ack,
            Response::Error("session not found".into()),
            Response::Candidates(CandidatePageWire {
                visible: true,
                page: 0,
                page_count: 2,
                highlighted: 1,
                items: vec!["你好".into(), "拟好".into()],
            }),
            Response::MenuState(MenuStateWire {
                input_mode: InputModeWire::En,
                page_keys: PageKeysWire::Both,
                page_size: 9,
                fuzzy: FuzzyWire::Common,
                lm_backend: LmBackendWire::Neural,
                neural_available: true,
                full_width_punct: false,
            }),
        ];

        for resp in responses {
            let mut wire = Vec::new();
            write_response(&mut wire, &resp).unwrap();
            let decoded = read_response(&mut Cursor::new(&wire)).unwrap();
            assert_eq!(decoded, resp);
        }
    }

    #[test]
    fn rejects_corrupt_version_truncated_and_oversized_frames() {
        let mut bad_ver = encode_request(&Request::ContextReset { session_id: 1 }).unwrap();
        bad_ver[0] = PROTOCOL_VERSION + 1;
        assert!(decode_request(&bad_ver).is_err());

        let mut trailing = encode_request(&Request::ContextReset { session_id: 1 }).unwrap();
        trailing.push(0xFF);
        assert!(decode_request(&trailing).is_err());

        let truncated = &trailing[..4];
        assert!(decode_request(truncated).is_err());

        let oversized_hdr = ((MAX_FRAME_LEN as u32) + 1).to_le_bytes();
        assert!(read_frame(&mut Cursor::new(&oversized_hdr)).is_err());

        let zero_hdr = 0u32.to_le_bytes();
        assert!(read_frame(&mut Cursor::new(&zero_hdr)).is_err());
    }
}
