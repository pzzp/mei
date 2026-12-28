//! Minimalist Win11-style Direct2D + DirectWrite floating Emoji & Symbol picker
//! launched from the `mei` system tray icon.
//!
//! Uses `WS_EX_NOACTIVATE` so picking emojis never steals focus from the active editor;
//! when opened directly from the Windows taskbar tray, restores foreground to the last
//! non-shell target window before injecting UTF-16 code units via `SendInput(KEYEVENTF_UNICODE)`.

use std::cell::RefCell;
use std::ffi::c_void;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::time::Duration;
use windows::Win32::Foundation::{
    D2DERR_RECREATE_TARGET, ERROR_CLASS_ALREADY_EXISTS, GetLastError, HINSTANCE, HWND, LPARAM,
    LRESULT, POINT, RECT, WPARAM,
};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_IGNORE, D2D1_COLOR_F, D2D1_PIXEL_FORMAT, D2D_RECT_F, D2D_SIZE_U,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT, D2D1_DRAW_TEXT_OPTIONS_NONE,
    D2D1_FEATURE_LEVEL_DEFAULT, D2D1_HWND_RENDER_TARGET_PROPERTIES,
    D2D1_PRESENT_OPTIONS_IMMEDIATELY, D2D1_RENDER_TARGET_PROPERTIES,
    D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1_RENDER_TARGET_USAGE_NONE, D2D1_ROUNDED_RECT,
    ID2D1Factory, ID2D1HwndRenderTarget, ID2D1SolidColorBrush,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_NORMAL,
    DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_MEASURING_MODE_NATURAL, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_WORD_WRAPPING_NO_WRAP, IDWriteFactory, IDWriteTextFormat,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    BeginPaint, EndPaint, GetMonitorInfoW, InvalidateRect, MONITOR_DEFAULTTONEAREST, MONITORINFO,
    MonitorFromPoint, PAINTSTRUCT,
};
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, GetDpiForWindow, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    INPUT, INPUT_0, INPUT_KEYBOARD, KEYBD_EVENT_FLAGS, KEYBDINPUT, KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE, ReleaseCapture, SendInput, SetCapture, TME_LEAVE, TRACKMOUSEEVENT,
    TrackMouseEvent, VIRTUAL_KEY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CS_DROPSHADOW, CreateWindowExW, DefWindowProcW, DestroyWindow, GWLP_USERDATA, GetClassNameW,
    GetCursorPos, GetForegroundWindow, GetWindowLongPtrW, GetWindowRect, HWND_TOPMOST, IDC_ARROW,
    IsWindow, LoadCursorW, MA_NOACTIVATE, RegisterClassExW, SW_HIDE, SWP_NOACTIVATE,
    SWP_NOOWNERZORDER, SWP_NOSIZE, SWP_SHOWWINDOW, SetForegroundWindow, SetWindowLongPtrW,
    SetWindowPos, ShowWindow, WM_DPICHANGED, WM_ERASEBKGND, WM_LBUTTONDOWN, WM_LBUTTONUP,
    WM_MOUSEACTIVATE, WM_MOUSEMOVE, WM_NCDESTROY, WM_PAINT, WM_RBUTTONUP, WNDCLASSEXW,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};
use windows_core::PCWSTR;

const WM_MOUSELEAVE: u32 = 0x02A3;

const PANEL_W: f32 = 356.0;
const HEADER_H: f32 = 30.0;
const TABS_H: f32 = 30.0;
const GRID_TOP: f32 = HEADER_H + TABS_H + 6.0;
const PAD_X: f32 = 10.0;
const COLS: usize = 8;
const ROWS: usize = 5;
const CELL_W: f32 = (PANEL_W - PAD_X * 2.0) / COLS as f32;
const CELL_H: f32 = 42.0;
const PANEL_H: f32 = GRID_TOP + CELL_H * ROWS as f32 + 10.0;

const fn rgb(hex: u32) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: ((hex >> 16) & 0xFF) as f32 / 255.0,
        g: ((hex >> 8) & 0xFF) as f32 / 255.0,
        b: (hex & 0xFF) as f32 / 255.0,
        a: 1.0,
    }
}

const COLOR_BG: D2D1_COLOR_F = rgb(0xFCFCFC);
const COLOR_HEADER_BG: D2D1_COLOR_F = rgb(0xF4F6F9);
const COLOR_BORDER: D2D1_COLOR_F = rgb(0xD6DCE5);
const COLOR_TEXT: D2D1_COLOR_F = rgb(0x1B1F23);
const COLOR_MUTED: D2D1_COLOR_F = rgb(0x6E7781);
const COLOR_ACCENT: D2D1_COLOR_F = rgb(0x005FB8);
const COLOR_HOVER_BG: D2D1_COLOR_F = rgb(0xE3F0FC);
const COLOR_HOVER_BORDER: D2D1_COLOR_F = rgb(0xA6CCF0);
const COLOR_CLOSE_HOVER: D2D1_COLOR_F = rgb(0xFDE7E9);
const COLOR_DANGER: D2D1_COLOR_F = rgb(0xC42B1C);

struct TabSpec {
    icon: &'static str,
    is_symbol_font: bool,
    items: &'static [&'static str],
}

const DEFAULT_RECENT: &[&str] = &[
    "😂", "😄", "😊", "👍", "🔥", "❤️", "🙏", "🎉",
    "😭", "🤔", "😎", "🥳", "💪", "✨", "👌", "🚀",
];

const TABS: &[TabSpec] = &[
    TabSpec {
        icon: "🕒",
        is_symbol_font: false,
        items: &[], // dynamically populated from `recent`
    },
    TabSpec {
        icon: "😀",
        is_symbol_font: false,
        items: &[
            "😀", "😃", "😄", "😁", "😆", "😅", "😂", "🤣",
            "😊", "😇", "🙂", "😉", "😍", "🥰", "😘", "😋",
            "😜", "🤪", "🤨", "🧐", "🤓", "😎", "🥳", "😏",
            "😒", "😞", "😔", "😟", "😢", "😭", "😤", "😠",
            "😡", "🤯", "😳", "🥵", "🥶", "😱", "🤔", "😴",
        ],
    },
    TabSpec {
        icon: "👋",
        is_symbol_font: false,
        items: &[
            "👋", "🤚", "✋", "👌", "✌️", "🤞", "🤟", "🤘",
            "🤙", "👈", "👉", "👆", "👇", "👍", "👎", "✊",
            "👊", "👏", "🙌", "🤝", "🙏", "💪", "🫡", "🫶",
            "🤦", "🤷", "🙆", "🙅", "🙋", "🙇", "👀", "🧠",
            "👀", "💬", "💭", "💤", "💯", "💢", "💥", "💫",
        ],
    },
    TabSpec {
        icon: "❤️",
        is_symbol_font: false,
        items: &[
            "❤️", "🧡", "💛", "💚", "💙", "💜", "🖤", "🤍",
            "💔", "❤️‍🔥", "💕", "💖", "💗", "💘", "💝", "⭐",
            "🌟", "✨", "⚡", "🔥", "🎉", "🎊", "🎈", "🎁",
            "🏆", "🥇", "🎯", "🚀", "💡", "✅", "❌", "⚠️",
            "❗", "❓", "📌", "📍", "🔔", "🎵", "🎶", "👑",
        ],
    },
    TabSpec {
        icon: "🐱",
        is_symbol_font: false,
        items: &[
            "🐶", "🐱", "🐭", "🐹", "🐰", "🦊", "🐻", "🐼",
            "🐨", "🐯", "🦁", "🐮", "🐷", "🐸", "🐵", "🐔",
            "🐧", "🐦", "🦆", "🦅", "🦉", "🐴", "🦄", "🐝",
            "🦋", "🐢", "🐍", "🐳", "🐬", "🦈", "🌸", "🌹",
            "🌻", "🍀", "🌲", "☀️", "🌙", "☁️", "🌧️", "❄️",
        ],
    },
    TabSpec {
        icon: "🍔",
        is_symbol_font: false,
        items: &[
            "🍎", "🍊", "🍋", "🍉", "🍇", "🍓", "🍑", "🍒",
            "🥝", "🍅", "🥑", "🌽", "🥕", "🍞", "🥐", "🧀",
            "🥚", "🥓", "🍗", "🍔", "🍟", "🍕", "🌮", "🍜",
            "🍣", "🍱", "🥟", "🍦", "🍩", "🍪", "🎂", "🍰",
            "🍫", "☕", "🍵", "🧋", "🍺", "🍻", "🥂", "🍷",
        ],
    },
    TabSpec {
        icon: "αβ",
        is_symbol_font: true,
        items: &[
            "α", "β", "γ", "δ", "ε", "ζ", "η", "θ",
            "λ", "μ", "ν", "ξ", "π", "ρ", "σ", "τ",
            "φ", "χ", "ψ", "ω", "Γ", "Δ", "Θ", "Λ",
            "Π", "Σ", "Φ", "Ψ", "Ω", "√", "∞", "±",
            "≠", "≤", "≥", "≈", "×", "÷", "°", "→",
        ],
    },
];

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Checks whether `hwnd` belongs to the Windows taskbar/desktop shell or `mei-server` itself.
pub fn is_shell_or_self_window(hwnd: HWND, own_hwnds: &[HWND]) -> bool {
    if hwnd.0.is_null() {
        return true;
    }
    if own_hwnds.iter().any(|&h| h.0 == hwnd.0) {
        return true;
    }
    let mut cls = [0u16; 128];
    let len = unsafe { GetClassNameW(hwnd, &mut cls) } as usize;
    if len == 0 {
        return true;
    }
    let name = String::from_utf16_lossy(&cls[..len]);
    matches!(
        name.as_str(),
        "Shell_TrayWnd"
            | "Shell_SecondaryTrayWnd"
            | "NotifyIconOverflowWindow"
            | "TopLevelWindowForOverflowXamlIsland"
            | "Windows.UI.Core.CoreWindow"
            | "Progman"
            | "WorkerW"
    )
}

/// Captures the current foreground window into `slot` whenever it is a real user app window.
pub fn record_target_foreground(slot: &AtomicIsize, own_hwnds: &[HWND]) {
    let fg = unsafe { GetForegroundWindow() };
    if !is_shell_or_self_window(fg, own_hwnds) {
        slot.store(fg.0 as isize, Ordering::Release);
    }
}

fn create_format(
    dwrite: &IDWriteFactory,
    family: &str,
    size_dip: f32,
    weight: windows::Win32::Graphics::DirectWrite::DWRITE_FONT_WEIGHT,
    centered: bool,
) -> io::Result<IDWriteTextFormat> {
    let fam_w = to_wide(family);
    let loc_w = to_wide("zh-CN");
    let fmt = unsafe {
        dwrite.CreateTextFormat(
            PCWSTR(fam_w.as_ptr()),
            None,
            weight,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL,
            size_dip,
            PCWSTR(loc_w.as_ptr()),
        )
    }
    .map_err(io::Error::other)?;
    unsafe {
        let _ = fmt.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        let _ = fmt.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
        if centered {
            let _ = fmt.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
        }
    }
    Ok(fmt)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HoverTarget {
    None,
    Close,
    Tab(usize),
    Cell(usize),
}

struct PickerRender {
    target: ID2D1HwndRenderTarget,
    size: (u32, u32),
    header_bg: ID2D1SolidColorBrush,
    border: ID2D1SolidColorBrush,
    text: ID2D1SolidColorBrush,
    muted: ID2D1SolidColorBrush,
    accent: ID2D1SolidColorBrush,
    hover_bg: ID2D1SolidColorBrush,
    hover_border: ID2D1SolidColorBrush,
    close_hover: ID2D1SolidColorBrush,
    danger: ID2D1SolidColorBrush,
}

struct PickerInner {
    d2d: ID2D1Factory,
    header_fmt: IDWriteTextFormat,
    tab_fmt: IDWriteTextFormat,
    emoji_fmt: IDWriteTextFormat,
    sym_fmt: IDWriteTextFormat,
    render: Option<PickerRender>,
    dpi: u32,
    phys_size: (u32, u32),
    visible: bool,
    active_tab: usize,
    hover: HoverTarget,
    recent: Vec<String>,
    dragging: bool,
    drag_offset: (i32, i32),
}

struct PickerState {
    hwnd: HWND,
    own_main_hwnd: HWND,
    own_menu_hwnd: HWND,
    last_target_hwnd: Arc<AtomicIsize>,
    inner: RefCell<PickerInner>,
}

/// Handle to the floating Emoji & Symbol picker window owned by `CandidateWindow`.
pub struct EmojiPicker {
    hwnd: HWND,
}

impl EmojiPicker {
    pub fn create(
        hinstance: HINSTANCE,
        d2d: ID2D1Factory,
        dwrite: &IDWriteFactory,
        own_main_hwnd: HWND,
        own_menu_hwnd: HWND,
        last_target_hwnd: Arc<AtomicIsize>,
    ) -> io::Result<Self> {
        let class_name = to_wide("MeiEmojiPicker");
        let cursor = unsafe { LoadCursorW(None, IDC_ARROW) }.unwrap_or_default();
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_DROPSHADOW,
            lpfnWndProc: Some(picker_wnd_proc),
            hInstance: hinstance,
            hCursor: cursor,
            lpszClassName: PCWSTR(class_name.as_ptr()),
            ..Default::default()
        };
        if unsafe { RegisterClassExW(&wc) } == 0
            && unsafe { GetLastError() } != ERROR_CLASS_ALREADY_EXISTS
        {
            return Err(io::Error::last_os_error());
        }

        let header_fmt = create_format(dwrite, "Microsoft YaHei UI", 12.5, DWRITE_FONT_WEIGHT_SEMI_BOLD, false)?;
        let tab_fmt = create_format(dwrite, "Segoe UI Emoji", 14.5, DWRITE_FONT_WEIGHT_NORMAL, true)?;
        let emoji_fmt = create_format(dwrite, "Segoe UI Emoji", 21.0, DWRITE_FONT_WEIGHT_NORMAL, true)?;
        let sym_fmt = create_format(dwrite, "Cambria Math", 18.0, DWRITE_FONT_WEIGHT_NORMAL, true)
            .or_else(|_| create_format(dwrite, "Segoe UI", 17.0, DWRITE_FONT_WEIGHT_NORMAL, true))?;

        let title = to_wide("MEI Emoji");
        let hwnd = unsafe {
            CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                PCWSTR(class_name.as_ptr()),
                PCWSTR(title.as_ptr()),
                WS_POPUP,
                0,
                0,
                1,
                1,
                None,
                None,
                Some(hinstance),
                None,
            )
        }
        .map_err(io::Error::other)?;

        let dpi = {
            let d = unsafe { GetDpiForWindow(hwnd) };
            if d >= 96 { d } else { 96 }
        };

        let state = Box::new(PickerState {
            hwnd,
            own_main_hwnd,
            own_menu_hwnd,
            last_target_hwnd,
            inner: RefCell::new(PickerInner {
                d2d,
                header_fmt,
                tab_fmt,
                emoji_fmt,
                sym_fmt,
                render: None,
                dpi,
                phys_size: (1, 1),
                visible: false,
                active_tab: 1, // Open on 😀 Faces by default; Tab 0 is 🕒 Recent
                hover: HoverTarget::None,
                recent: DEFAULT_RECENT.iter().map(|&s| s.to_string()).collect(),
                dragging: false,
                drag_offset: (0, 0),
            }),
        });
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, Box::into_raw(state) as isize);
        }
        Ok(Self { hwnd })
    }

    pub fn hwnd(&self) -> HWND {
        self.hwnd
    }

    pub fn toggle(&self) {
        let ptr = unsafe { GetWindowLongPtrW(self.hwnd, GWLP_USERDATA) } as *mut PickerState;
        if ptr.is_null() {
            return;
        }
        let state = unsafe { &*ptr };
        let currently_visible = state
            .inner
            .try_borrow()
            .ok()
            .is_some_and(|inner| inner.visible);
        if currently_visible {
            hide_picker(state);
        } else {
            show_picker(state);
        }
    }

    pub fn show(&self) {
        let ptr = unsafe { GetWindowLongPtrW(self.hwnd, GWLP_USERDATA) } as *mut PickerState;
        if !ptr.is_null() {
            show_picker(unsafe { &*ptr });
        }
    }

    pub fn destroy(&self) {
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

fn hide_picker(state: &PickerState) {
    if let Ok(mut inner) = state.inner.try_borrow_mut() {
        inner.visible = false;
        inner.hover = HoverTarget::None;
        inner.dragging = false;
    }
    unsafe {
        let _ = ShowWindow(state.hwnd, SW_HIDE);
    }
}

fn show_picker(state: &PickerState) {
    let mut pt = POINT::default();
    unsafe {
        let _ = GetCursorPos(&mut pt);
    }
    let hmon = unsafe { MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST) };
    let mut mi = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    let work = if unsafe { GetMonitorInfoW(hmon, &mut mi) }.as_bool() {
        mi.rcWork
    } else {
        RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        }
    };

    let mut dpi_x = 0u32;
    let mut dpi_y = 0u32;
    let dpi = if unsafe { GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) }
        .is_ok()
        && dpi_x >= 96
    {
        dpi_x
    } else {
        let d = unsafe { GetDpiForWindow(state.hwnd) };
        if d >= 96 { d } else { 96 }
    };

    let scale = dpi as f32 / 96.0;
    let phys_w = (PANEL_W * scale).ceil() as i32;
    let phys_h = (PANEL_H * scale).ceil() as i32;
    let x = (work.right - phys_w - 12).clamp(work.left, (work.right - phys_w).max(work.left));
    let y = (work.bottom - phys_h - 12).clamp(work.top, (work.bottom - phys_h).max(work.top));

    if let Ok(mut inner) = state.inner.try_borrow_mut() {
        inner.dpi = dpi;
        inner.phys_size = (phys_w as u32, phys_h as u32);
        inner.visible = true;
        inner.hover = HoverTarget::None;
    }

    unsafe {
        let _ = SetWindowPos(
            state.hwnd,
            Some(HWND_TOPMOST),
            x,
            y,
            phys_w,
            phys_h,
            SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_SHOWWINDOW,
        );
        let _ = InvalidateRect(Some(state.hwnd), None, false);
    }
}

fn close_button_rect() -> D2D_RECT_F {
    D2D_RECT_F {
        left: PANEL_W - 32.0,
        top: 3.0,
        right: PANEL_W - 4.0,
        bottom: HEADER_H - 3.0,
    }
}

fn tab_rect(idx: usize) -> D2D_RECT_F {
    let tab_w = (PANEL_W - PAD_X * 2.0) / TABS.len() as f32;
    let left = PAD_X + idx as f32 * tab_w;
    D2D_RECT_F {
        left,
        top: HEADER_H + 2.0,
        right: left + tab_w,
        bottom: HEADER_H + TABS_H,
    }
}

fn cell_rect(idx: usize) -> D2D_RECT_F {
    let col = idx % COLS;
    let row = idx / COLS;
    let left = PAD_X + col as f32 * CELL_W;
    let top = GRID_TOP + row as f32 * CELL_H;
    D2D_RECT_F {
        left: left + 2.0,
        top: top + 2.0,
        right: left + CELL_W - 2.0,
        bottom: top + CELL_H - 2.0,
    }
}

fn rect_contains(r: D2D_RECT_F, x: f32, y: f32) -> bool {
    x >= r.left && x <= r.right && y >= r.top && y <= r.bottom
}

impl PickerInner {
    fn current_item_count(&self) -> usize {
        if self.active_tab == 0 {
            self.recent.len().min(COLS * ROWS)
        } else {
            TABS.get(self.active_tab)
                .map_or(0, |t| t.items.len().min(COLS * ROWS))
        }
    }

    fn current_item(&self, idx: usize) -> Option<&str> {
        if self.active_tab == 0 {
            self.recent.get(idx).map(String::as_str)
        } else {
            TABS.get(self.active_tab)
                .and_then(|t| t.items.get(idx).copied())
        }
    }

    fn push_recent(&mut self, sym: &str) {
        if let Some(pos) = self.recent.iter().position(|s| s == sym) {
            self.recent.remove(pos);
        }
        self.recent.insert(0, sym.to_string());
        self.recent.truncate(COLS * ROWS);
    }

    fn hit_test(&self, x: f32, y: f32) -> HoverTarget {
        if rect_contains(close_button_rect(), x, y) {
            return HoverTarget::Close;
        }
        for i in 0..TABS.len() {
            if rect_contains(tab_rect(i), x, y) {
                return HoverTarget::Tab(i);
            }
        }
        let count = self.current_item_count();
        for i in 0..count {
            if rect_contains(cell_rect(i), x, y) {
                return HoverTarget::Cell(i);
            }
        }
        HoverTarget::None
    }

    fn ensure_render(&mut self, hwnd: HWND) -> windows_core::Result<()> {
        if let Some(res) = &mut self.render {
            if res.size != self.phys_size {
                let sz = D2D_SIZE_U {
                    width: self.phys_size.0,
                    height: self.phys_size.1,
                };
                unsafe { res.target.Resize(&sz) }?;
                res.size = self.phys_size;
            }
            return Ok(());
        }

        let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_DEFAULT,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_IGNORE,
            },
            dpiX: self.dpi as f32,
            dpiY: self.dpi as f32,
            usage: D2D1_RENDER_TARGET_USAGE_NONE,
            minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
        };
        let hwnd_props = D2D1_HWND_RENDER_TARGET_PROPERTIES {
            hwnd,
            pixelSize: D2D_SIZE_U {
                width: self.phys_size.0,
                height: self.phys_size.1,
            },
            presentOptions: D2D1_PRESENT_OPTIONS_IMMEDIATELY,
        };
        let target = unsafe { self.d2d.CreateHwndRenderTarget(&rt_props, &hwnd_props) }?;
        let brush = |c: D2D1_COLOR_F| unsafe { target.CreateSolidColorBrush(&c, None) };
        self.render = Some(PickerRender {
            header_bg: brush(COLOR_HEADER_BG)?,
            border: brush(COLOR_BORDER)?,
            text: brush(COLOR_TEXT)?,
            muted: brush(COLOR_MUTED)?,
            accent: brush(COLOR_ACCENT)?,
            hover_bg: brush(COLOR_HOVER_BG)?,
            hover_border: brush(COLOR_HOVER_BORDER)?,
            close_hover: brush(COLOR_CLOSE_HOVER)?,
            danger: brush(COLOR_DANGER)?,
            target,
            size: self.phys_size,
        });
        Ok(())
    }

    fn paint(&mut self, hwnd: HWND) {
        if self.ensure_render(hwnd).is_err() {
            return;
        }
        let Some(res) = &self.render else {
            return;
        };
        let target = &res.target;
        unsafe {
            target.SetDpi(self.dpi as f32, self.dpi as f32);
            target.BeginDraw();
            target.Clear(Some(&COLOR_BG));

            // Header bar.
            let hdr = D2D_RECT_F {
                left: 1.0,
                top: 1.0,
                right: PANEL_W - 1.0,
                bottom: HEADER_H,
            };
            target.FillRectangle(&hdr, &res.header_bg);
            let title_u16: Vec<u16> = "MEI Emoji / 符号".encode_utf16().collect();
            let title_rc = D2D_RECT_F {
                left: PAD_X,
                top: 0.0,
                right: PANEL_W - 38.0,
                bottom: HEADER_H,
            };
            target.DrawText(
                &title_u16,
                &self.header_fmt,
                &title_rc,
                &res.text,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
                DWRITE_MEASURING_MODE_NATURAL,
            );

            // Close button `×`.
            let close_rc = close_button_rect();
            if self.hover == HoverTarget::Close {
                let rr = D2D1_ROUNDED_RECT {
                    rect: close_rc,
                    radiusX: 4.0,
                    radiusY: 4.0,
                };
                target.FillRoundedRectangle(&rr, &res.close_hover);
            }
            let x_u16: Vec<u16> = "×".encode_utf16().collect();
            let x_brush = if self.hover == HoverTarget::Close {
                &res.danger
            } else {
                &res.muted
            };
            target.DrawText(
                &x_u16,
                &self.tab_fmt,
                &close_rc,
                x_brush,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
                DWRITE_MEASURING_MODE_NATURAL,
            );

            // Category tabs.
            for (i, tab) in TABS.iter().enumerate() {
                let tr = tab_rect(i);
                let is_active = i == self.active_tab;
                let is_hovered = self.hover == HoverTarget::Tab(i);
                if is_active || is_hovered {
                    let rr = D2D1_ROUNDED_RECT {
                        rect: D2D_RECT_F {
                            left: tr.left + 2.0,
                            top: tr.top + 1.0,
                            right: tr.right - 2.0,
                            bottom: tr.bottom - 2.0,
                        },
                        radiusX: 5.0,
                        radiusY: 5.0,
                    };
                    target.FillRoundedRectangle(&rr, &res.hover_bg);
                }
                if is_active {
                    let underline = D2D_RECT_F {
                        left: tr.left + 10.0,
                        top: tr.bottom - 2.5,
                        right: tr.right - 10.0,
                        bottom: tr.bottom - 0.5,
                    };
                    target.FillRectangle(&underline, &res.accent);
                }
                let icon_u16: Vec<u16> = tab.icon.encode_utf16().collect();
                let (fmt, opts, brush) = if tab.is_symbol_font {
                    (&self.header_fmt, D2D1_DRAW_TEXT_OPTIONS_NONE, &res.accent)
                } else {
                    (
                        &self.tab_fmt,
                        D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
                        &res.text,
                    )
                };
                let draw_rc = if tab.is_symbol_font {
                    // Center short ASCII/Greek tab label `αβ` visually inside tab rect.
                    D2D_RECT_F {
                        left: tr.left + 14.0,
                        top: tr.top,
                        right: tr.right,
                        bottom: tr.bottom,
                    }
                } else {
                    tr
                };
                target.DrawText(
                    &icon_u16,
                    fmt,
                    &draw_rc,
                    brush,
                    opts,
                    DWRITE_MEASURING_MODE_NATURAL,
                );
            }

            // Separator under tabs.
            let sep = D2D_RECT_F {
                left: PAD_X,
                top: HEADER_H + TABS_H + 1.0,
                right: PANEL_W - PAD_X,
                bottom: HEADER_H + TABS_H + 2.0,
            };
            target.FillRectangle(&sep, &res.border);

            // Grid items (8x5).
            let count = self.current_item_count();
            let tab_is_sym = TABS.get(self.active_tab).is_some_and(|t| t.is_symbol_font);
            for i in 0..count {
                let Some(sym) = self.current_item(i) else {
                    continue;
                };
                let cr = cell_rect(i);
                if self.hover == HoverTarget::Cell(i) {
                    let rr = D2D1_ROUNDED_RECT {
                        rect: cr,
                        radiusX: 6.0,
                        radiusY: 6.0,
                    };
                    target.FillRoundedRectangle(&rr, &res.hover_bg);
                    target.DrawRoundedRectangle(&rr, &res.hover_border, 1.0, None);
                }
                let sym_u16: Vec<u16> = sym.encode_utf16().collect();
                let is_math_or_greek = tab_is_sym
                    || sym
                        .chars()
                        .next()
                        .is_some_and(|c| ('\u{0370}'..='\u{03FF}').contains(&c) || ('\u{2190}'..='\u{22FF}').contains(&c));
                let (fmt, opts) = if is_math_or_greek {
                    (&self.sym_fmt, D2D1_DRAW_TEXT_OPTIONS_NONE)
                } else {
                    (&self.emoji_fmt, D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT)
                };
                target.DrawText(
                    &sym_u16,
                    fmt,
                    &cr,
                    &res.text,
                    opts,
                    DWRITE_MEASURING_MODE_NATURAL,
                );
            }

            // Outer border.
            let border_rc = D2D_RECT_F {
                left: 0.5,
                top: 0.5,
                right: PANEL_W - 0.5,
                bottom: PANEL_H - 0.5,
            };
            target.DrawRectangle(&border_rc, &res.border, 1.0, None);
        }

        if let Err(e) = unsafe { target.EndDraw(None, None) }
            && e.code() == D2DERR_RECREATE_TARGET
        {
            self.render = None;
            unsafe {
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
        }
    }
}

fn inject_unicode_text(state: &PickerState, text: &str) {
    let own = [state.hwnd, state.own_main_hwnd, state.own_menu_hwnd];
    let cur_fg = unsafe { GetForegroundWindow() };
    if is_shell_or_self_window(cur_fg, &own) {
        let target_raw = state.last_target_hwnd.load(Ordering::Acquire);
        if target_raw != 0 {
            let target = HWND(target_raw as *mut c_void);
            if unsafe { IsWindow(Some(target)) }.as_bool() {
                unsafe {
                    let _ = SetForegroundWindow(target);
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }

    let utf16: Vec<u16> = text.encode_utf16().collect();
    let mut inputs: Vec<INPUT> = Vec::with_capacity(utf16.len() * 2);
    for code_unit in utf16 {
        let make = |flags: KEYBD_EVENT_FLAGS| INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(0),
                    wScan: code_unit,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        inputs.push(make(KEYEVENTF_UNICODE));
        inputs.push(make(KEYEVENTF_UNICODE | KEYEVENTF_KEYUP));
    }
    if !inputs.is_empty() {
        unsafe {
            let _ = SendInput(&inputs, std::mem::size_of::<INPUT>() as i32);
        }
    }
}

unsafe extern "system" fn picker_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut PickerState;
    if ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }

    match msg {
        WM_PAINT => {
            let state = unsafe { &*ptr };
            let mut ps = PAINTSTRUCT::default();
            unsafe {
                let _ = BeginPaint(hwnd, &mut ps);
            }
            if let Ok(mut inner) = state.inner.try_borrow_mut() {
                inner.paint(hwnd);
            }
            unsafe {
                let _ = EndPaint(hwnd, &ps);
            }
            LRESULT(0)
        }
        WM_ERASEBKGND => LRESULT(1),
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_MOUSEMOVE => {
            let state = unsafe { &*ptr };
            let drag_pos = state.inner.try_borrow().ok().and_then(|inner| {
                if inner.dragging {
                    let mut pt = POINT::default();
                    let _ = unsafe { GetCursorPos(&mut pt) };
                    Some((pt.x - inner.drag_offset.0, pt.y - inner.drag_offset.1))
                } else {
                    None
                }
            });
            if let Some((nx, ny)) = drag_pos {
                unsafe {
                    let _ = SetWindowPos(
                        hwnd,
                        Some(HWND_TOPMOST),
                        nx,
                        ny,
                        0,
                        0,
                        SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_NOSIZE,
                    );
                }
                return LRESULT(0);
            }

            let changed = state.inner.try_borrow_mut().ok().is_some_and(|mut inner| {
                let px = (lparam.0 & 0xFFFF) as i16 as f32;
                let py = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
                let scale = inner.dpi as f32 / 96.0;
                let next = inner.hit_test(px / scale, py / scale);
                if next != inner.hover {
                    inner.hover = next;
                    true
                } else {
                    false
                }
            });
            if changed {
                let mut tme = TRACKMOUSEEVENT {
                    cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                    dwFlags: TME_LEAVE,
                    hwndTrack: hwnd,
                    dwHoverTime: 0,
                };
                unsafe {
                    let _ = TrackMouseEvent(&mut tme);
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_MOUSELEAVE => {
            let state = unsafe { &*ptr };
            let changed = state.inner.try_borrow_mut().ok().is_some_and(|mut inner| {
                if inner.hover != HoverTarget::None {
                    inner.hover = HoverTarget::None;
                    true
                } else {
                    false
                }
            });
            if changed {
                unsafe {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            let state = unsafe { &*ptr };
            let action = state.inner.try_borrow_mut().ok().map(|mut inner| {
                let px = (lparam.0 & 0xFFFF) as i16 as f32;
                let py = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
                let scale = inner.dpi as f32 / 96.0;
                let x = px / scale;
                let y = py / scale;
                let hit = inner.hit_test(x, y);
                match hit {
                    HoverTarget::Close => (true, false, None, false),
                    HoverTarget::Tab(idx) => {
                        inner.active_tab = idx;
                        (false, true, None, false)
                    }
                    HoverTarget::Cell(idx) => {
                        let picked = inner.current_item(idx).map(str::to_owned);
                        if let Some(ref sym) = picked {
                            inner.push_recent(sym);
                        }
                        (false, true, picked, false)
                    }
                    HoverTarget::None if y <= HEADER_H => {
                        let mut pt = POINT::default();
                        let mut wr = RECT::default();
                        let _ = unsafe { GetCursorPos(&mut pt) };
                        let _ = unsafe { GetWindowRect(hwnd, &mut wr) };
                        inner.dragging = true;
                        inner.drag_offset = (pt.x - wr.left, pt.y - wr.top);
                        (false, false, None, true)
                    }
                    HoverTarget::None => (false, false, None, false),
                }
            });

            if let Some((close, repaint, picked, start_drag)) = action {
                if close {
                    hide_picker(state);
                } else if start_drag {
                    unsafe {
                        let _ = SetCapture(hwnd);
                    }
                } else {
                    if repaint {
                        unsafe {
                            let _ = InvalidateRect(Some(hwnd), None, false);
                        }
                    }
                    if let Some(sym) = picked {
                        inject_unicode_text(state, &sym);
                    }
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            let state = unsafe { &*ptr };
            let was_dragging = state.inner.try_borrow_mut().ok().is_some_and(|mut inner| {
                std::mem::replace(&mut inner.dragging, false)
            });
            if was_dragging {
                unsafe {
                    let _ = ReleaseCapture();
                }
            }
            LRESULT(0)
        }
        WM_RBUTTONUP => {
            hide_picker(unsafe { &*ptr });
            LRESULT(0)
        }
        WM_DPICHANGED => {
            let state = unsafe { &*ptr };
            let new_dpi = (wparam.0 & 0xFFFF) as u32;
            let resized = state.inner.try_borrow_mut().ok().and_then(|mut inner| {
                if new_dpi < 96 || new_dpi == inner.dpi {
                    return None;
                }
                inner.dpi = new_dpi;
                let scale = new_dpi as f32 / 96.0;
                let pw = (PANEL_W * scale).ceil() as u32;
                let ph = (PANEL_H * scale).ceil() as u32;
                inner.phys_size = (pw, ph);
                inner.visible.then_some((pw as i32, ph as i32))
            });
            if let Some((w, h)) = resized {
                unsafe {
                    let _ = SetWindowPos(
                        hwnd,
                        Some(HWND_TOPMOST),
                        0,
                        0,
                        w,
                        h,
                        SWP_NOACTIVATE | SWP_NOOWNERZORDER | windows::Win32::UI::WindowsAndMessaging::SWP_NOMOVE,
                    );
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_NCDESTROY => unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            let boxed = Box::from_raw(ptr);
            drop(boxed);
            DefWindowProcW(hwnd, msg, wparam, lparam)
        },
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}
