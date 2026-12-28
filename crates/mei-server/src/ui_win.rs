//! Minimalist Win11-style Direct2D + DirectWrite floating candidate bar
//! and system tray configuration menu for `mei-server`.
//!
//! Runs strictly on the main UI thread; pipe worker threads push snapshots via `UiHandle`.
//! Inline preedit text and underlines are rendered directly inside the host application
//! via TSF `ITfComposition`, so the floating popup shows only a clean single-row candidate list.

use crate::config::PageKeys;
use crate::dispatcher::ServerDispatcher;
use crate::emoji_win::{EmojiPicker, record_target_foreground};
use mei_core::session::InputMode;
use mei_core::syllable::FuzzyFlags;
use mei_ipc::{CandidateItem, CandidateWindowState, InputModeWire, MAX_CANDIDATES_PER_PAGE};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::io;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use windows::Win32::Foundation::{
    COLORREF, D2DERR_RECREATE_TARGET, ERROR_CLASS_ALREADY_EXISTS, GetLastError, HINSTANCE, HWND,
    LPARAM, LRESULT, POINT, RECT, S_FALSE, S_OK, TRUE, WPARAM,
};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_IGNORE, D2D1_COLOR_F, D2D1_PIXEL_FORMAT, D2D_RECT_F, D2D_SIZE_U,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT, D2D1_DRAW_TEXT_OPTIONS_NONE,
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_FEATURE_LEVEL_DEFAULT,
    D2D1_HWND_RENDER_TARGET_PROPERTIES, D2D1_PRESENT_OPTIONS_NONE, D2D1_RENDER_TARGET_PROPERTIES,
    D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1_RENDER_TARGET_USAGE_NONE, D2D1_ROUNDED_RECT,
    D2D1CreateFactory, ID2D1Factory, ID2D1HwndRenderTarget, ID2D1SolidColorBrush,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_MEASURING_MODE_NATURAL,
    DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_METRICS,
    DWRITE_WORD_WRAPPING_NO_WRAP, DWriteCreateFactory, IDWriteFactory, IDWriteFontCollection,
    IDWriteTextFormat,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BeginPaint, CLIP_DEFAULT_PRECIS,
    CreateBitmap, CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET,
    DEFAULT_PITCH, DIB_RGB_COLORS, DT_CENTER, DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject,
    DrawTextW, EndPaint, FF_SWISS, FW_BOLD, GetMonitorInfoW, HGDIOBJ, HMONITOR, InvalidateRect,
    MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromRect, OUT_DEFAULT_PRECIS, PAINTSTRUCT,
    SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows::Win32::System::Com::{COINIT_APARTMENTTHREADED, CoInitializeEx, CoUninitialize};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForMonitor, GetDpiForWindow,
    MDT_EFFECTIVE_DPI, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    INPUT, INPUT_0, INPUT_KEYBOARD, KEYBD_EVENT_FLAGS, KEYBDINPUT, KEYEVENTF_KEYUP, SendInput,
    TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent, VIRTUAL_KEY,
};
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    QUNS_RUNNING_D3D_FULL_SCREEN, SHQueryUserNotificationState, Shell_NotifyIconW, ShellExecuteW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CS_DROPSHADOW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW,
    DefWindowProcW, DestroyIcon, DestroyMenu, DestroyWindow, DispatchMessageW, GWLP_USERDATA,
    GetCursorPos, GetMessageW, GetWindowLongPtrW, HICON, HMENU, HWND_TOPMOST, ICONINFO, IDC_ARROW,
    IDI_APPLICATION, KillTimer, LoadCursorW, LoadIconW, MA_NOACTIVATE, MF_CHECKED, MF_POPUP,
    MF_SEPARATOR, MF_STRING, MF_UNCHECKED, MSG, PostMessageW, PostQuitMessage, RegisterClassExW,
    RegisterWindowMessageW, SW_HIDE, SW_SHOWNORMAL, SWP_NOACTIVATE, SWP_NOOWNERZORDER,
    SWP_SHOWWINDOW, SetForegroundWindow, SetTimer, SetWindowLongPtrW, SetWindowPos, ShowWindow,
    TPM_NONOTIFY, TPM_RETURNCMD, TPM_RIGHTBUTTON, TrackPopupMenuEx, TranslateMessage, WM_APP,
    WM_CLOSE, WM_CONTEXTMENU, WM_DESTROY, WM_DPICHANGED, WM_ENDSESSION, WM_ERASEBKGND,
    WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEACTIVATE, WM_MOUSEMOVE, WM_NCDESTROY, WM_NULL, WM_PAINT,
    WM_QUERYENDSESSION, WM_RBUTTONUP, WM_TIMER, WNDCLASSEXW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_POPUP,
};
use windows_core::{BOOL, PCWSTR};

const WM_MEI_UPDATE_UI: u32 = WM_APP + 1;
const WM_MEI_TRAY: u32 = WM_APP + 2;
const WM_MOUSELEAVE: u32 = 0x02A3;
const TRAY_ICON_ID: u32 = 1;
const TIMER_TOAST_HIDE: usize = 1;
const TOAST_DURATION_MS: u32 = 800;
const TOAST_SIZE_DIP: f32 = 34.0;

// Tray menu command IDs.
const IDM_OPEN_EMOJI: usize = 2000;
const IDM_MODE_ZH: usize = 1998;
const IDM_MODE_EN: usize = 1999;
const IDM_PAGE_COMMA_PERIOD: usize = 2001;
const IDM_PAGE_MINUS_EQUAL: usize = 2002;
const IDM_PAGE_BOTH: usize = 2003;
const IDM_SIZE_5: usize = 2011;
const IDM_SIZE_7: usize = 2012;
const IDM_SIZE_9: usize = 2013;
const IDM_FUZZY_NONE: usize = 2021;
const IDM_FUZZY_COMMON: usize = 2022;
const IDM_FUZZY_ALL: usize = 2023;
const IDM_FULL_PUNCT: usize = 2032;
const IDM_OPEN_CONFIG_DIR: usize = 2041;
const IDM_EXIT: usize = 2099;

const PAD_X: f32 = 8.0;
const PAD_Y: f32 = 5.0;
const ITEM_PAD_X: f32 = 7.0;
const ITEM_PAD_Y: f32 = 3.5;
const ITEM_GAP: f32 = 4.0;
const NUM_TEXT_GAP: f32 = 4.0;
const PAGER_GAP: f32 = 8.0;
const CARET_GAP_PX: i32 = 6;

const fn rgb(hex: u32) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: ((hex >> 16) & 0xFF) as f32 / 255.0,
        g: ((hex >> 8) & 0xFF) as f32 / 255.0,
        b: (hex & 0xFF) as f32 / 255.0,
        a: 1.0,
    }
}

const COLOR_BG: D2D1_COLOR_F = rgb(0xFCFCFC);
const COLOR_BORDER: D2D1_COLOR_F = rgb(0xD6DCE5);
const COLOR_TEXT: D2D1_COLOR_F = rgb(0x1B1F23);
const COLOR_MUTED: D2D1_COLOR_F = rgb(0x6E7781);
const COLOR_ACCENT: D2D1_COLOR_F = rgb(0x005FB8);
const COLOR_HIGHLIGHT_BG: D2D1_COLOR_F = rgb(0xE3F0FC);
const COLOR_HIGHLIGHT_BORDER: D2D1_COLOR_F = rgb(0xA6CCF0);
const COLOR_DANGER: D2D1_COLOR_F = rgb(0xC42B1C);
const COLOR_EN_BADGE_BG: D2D1_COLOR_F = rgb(0x4B5563);
const COLOR_WHITE: D2D1_COLOR_F = rgb(0xFFFFFF);
const MENU_PAD_X: f32 = 12.0;
const MENU_PAD_Y: f32 = 7.0;

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Thread-safe handle for pushing `CandidateWindowState` snapshots to the UI thread.
#[derive(Clone)]
pub struct UiHandle {
    hwnd: Arc<AtomicIsize>,
    state: Arc<Mutex<CandidateWindowState>>,
}

impl UiHandle {
    pub fn post_state(&self, mut state: CandidateWindowState) {
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.mode_changed |= guard.mode_changed;
            *guard = state;
        }
        let raw = self.hwnd.load(Ordering::Acquire);
        if raw != 0 {
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(raw as *mut c_void)),
                    WM_MEI_UPDATE_UI,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
    }
}

/// Owns the Win32 popup window, tray icon, and COM lifetime on the main UI thread.
pub struct CandidateWindow {
    hwnd: HWND,
    handle: UiHandle,
    com_initialized: bool,
}

impl CandidateWindow {
    /// Initializes Per-Monitor DPI v2, Direct2D/DirectWrite factories, the hidden popup,
    /// and the system tray configuration icon.
    pub fn create(
        dispatcher: Arc<Mutex<ServerDispatcher>>,
        shutdown: Arc<AtomicBool>,
        config_path: PathBuf,
    ) -> io::Result<Self> {
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }
        let com_hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        let com_initialized = com_hr == S_OK || com_hr == S_FALSE;

        let res = (|| -> io::Result<(HWND, UiHandle)> {
            let d2d: ID2D1Factory =
                unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }
                    .map_err(io::Error::other)?;
            let dwrite: IDWriteFactory = unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }
                .map_err(io::Error::other)?;

            let font_family = select_font_family(&dwrite);
            let cand_fmt =
                create_text_format(&dwrite, font_family, 15.0, DWRITE_FONT_WEIGHT_NORMAL)?;
            let meta_fmt =
                create_text_format(&dwrite, font_family, 11.5, DWRITE_FONT_WEIGHT_SEMI_BOLD)?;
            let toast_fmt =
                create_text_format(&dwrite, font_family, 16.0, DWRITE_FONT_WEIGHT_SEMI_BOLD)?;
            unsafe {
                let _ = meta_fmt.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
                let _ = toast_fmt.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
            }

            let hmodule = unsafe { GetModuleHandleW(PCWSTR::null()) }.map_err(io::Error::other)?;
            let hinstance = HINSTANCE(hmodule.0);
            let class_name = to_wide("MeiCandidatePopup");
            let cursor = unsafe { LoadCursorW(None, IDC_ARROW) }.unwrap_or_default();

            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_DROPSHADOW,
                lpfnWndProc: Some(wnd_proc),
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

            let title = to_wide("mei");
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

            let menu_class = to_wide("MeiCandidateMenu");
            let menu_wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_DROPSHADOW,
                lpfnWndProc: Some(menu_wnd_proc),
                hInstance: hinstance,
                hCursor: cursor,
                lpszClassName: PCWSTR(menu_class.as_ptr()),
                ..Default::default()
            };
            if unsafe { RegisterClassExW(&menu_wc) } == 0
                && unsafe { GetLastError() } != ERROR_CLASS_ALREADY_EXISTS
            {
                let _ = unsafe { DestroyWindow(hwnd) };
                return Err(io::Error::last_os_error());
            }

            let menu_hwnd = match unsafe {
                CreateWindowExW(
                    WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                    PCWSTR(menu_class.as_ptr()),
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
            } {
                Ok(h) => h,
                Err(e) => {
                    let _ = unsafe { DestroyWindow(hwnd) };
                    return Err(io::Error::other(e));
                }
            };

            let toast_class = to_wide("MeiModeToast");
            let toast_wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_DROPSHADOW,
                lpfnWndProc: Some(toast_wnd_proc),
                hInstance: hinstance,
                hCursor: cursor,
                lpszClassName: PCWSTR(toast_class.as_ptr()),
                ..Default::default()
            };
            if unsafe { RegisterClassExW(&toast_wc) } == 0
                && unsafe { GetLastError() } != ERROR_CLASS_ALREADY_EXISTS
            {
                let _ = unsafe { DestroyWindow(menu_hwnd) };
                let _ = unsafe { DestroyWindow(hwnd) };
                return Err(io::Error::last_os_error());
            }
            let toast_hwnd = match unsafe {
                CreateWindowExW(
                    WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                    PCWSTR(toast_class.as_ptr()),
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
            } {
                Ok(h) => h,
                Err(e) => {
                    let _ = unsafe { DestroyWindow(menu_hwnd) };
                    let _ = unsafe { DestroyWindow(hwnd) };
                    return Err(io::Error::other(e));
                }
            };

            let hwnd_atomic = Arc::new(AtomicIsize::new(hwnd.0 as isize));
            let shared_state = Arc::new(Mutex::new(CandidateWindowState::default()));
            let handle = UiHandle {
                hwnd: Arc::clone(&hwnd_atomic),
                state: Arc::clone(&shared_state),
            };
            let initial_dpi = {
                let d = unsafe { GetDpiForWindow(hwnd) };
                if d >= 96 { d } else { 96 }
            };

            let fallback_icon = unsafe { LoadIconW(None, IDI_APPLICATION) }.ok();
            let tray_icon_zh = create_tray_icon(InputModeWire::Zh).or(fallback_icon);
            let tray_icon_en = create_tray_icon(InputModeWire::En).or(tray_icon_zh);
            if let Some(icon) = tray_icon_zh {
                add_tray_icon(hwnd, icon, InputModeWire::Zh);
            }
            let taskbar_msg_w = to_wide("TaskbarCreated");
            let taskbar_created_msg =
                unsafe { RegisterWindowMessageW(PCWSTR(taskbar_msg_w.as_ptr())) };

            let last_target_hwnd = Arc::new(AtomicIsize::new(0));
            let emoji_picker = EmojiPicker::create(
                hinstance,
                d2d.clone(),
                &dwrite,
                hwnd,
                menu_hwnd,
                Arc::clone(&last_target_hwnd),
            )
            .ok();

            let state = Box::new(WindowState {
                hwnd_atomic,
                menu_hwnd,
                toast_hwnd,
                emoji_picker,
                last_target_hwnd,
                shared_state,
                dispatcher,
                shutdown,
                config_path,
                tray_icon_zh,
                tray_icon_en,
                tray_mode: Cell::new(InputModeWire::Zh),
                taskbar_created_msg,
                tray_menu_open: Cell::new(false),
                inner: RefCell::new(RenderState {
                    d2d,
                    dwrite,
                    cand_fmt,
                    meta_fmt,
                    toast_fmt,
                    render: None,
                    menu_render: None,
                    toast_render: None,
                    dpi: initial_dpi,
                    phys_size: (1, 1),
                    current: CandidateWindowState::default(),
                    layout: None,
                    hit_rects: Vec::new(),
                    cand_menu: None,
                    toast_state: None,
                    popup_shown: false,
                }),
            });
            let state_ptr = Box::into_raw(state) as isize;
            unsafe {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr);
                SetWindowLongPtrW(menu_hwnd, GWLP_USERDATA, state_ptr);
                SetWindowLongPtrW(toast_hwnd, GWLP_USERDATA, state_ptr);
            }
            Ok((hwnd, handle))
        })();

        match res {
            Ok((hwnd, handle)) => Ok(Self {
                hwnd,
                handle,
                com_initialized,
            }),
            Err(e) => {
                if com_initialized {
                    unsafe { CoUninitialize() };
                }
                Err(e)
            }
        }
    }

    pub fn handle(&self) -> UiHandle {
        self.handle.clone()
    }
}

impl Drop for CandidateWindow {
    fn drop(&mut self) {
        if self.handle.hwnd.load(Ordering::Acquire) != 0 {
            unsafe {
                let _ = DestroyWindow(self.hwnd);
            }
        }
        if self.com_initialized {
            unsafe { CoUninitialize() };
        }
    }
}

/// Runs the Win32 message loop on the main UI thread until exit (`WM_QUIT`).
pub fn run_message_loop(window: CandidateWindow) {
    let mut msg = MSG::default();
    while unsafe { GetMessageW(&mut msg, None, 0, 0) }.0 > 0 {
        unsafe {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    drop(window);
}

struct RenderResources {
    target: ID2D1HwndRenderTarget,
    size: (u32, u32),
    border: ID2D1SolidColorBrush,
    text: ID2D1SolidColorBrush,
    muted: ID2D1SolidColorBrush,
    accent: ID2D1SolidColorBrush,
    highlight_bg: ID2D1SolidColorBrush,
    highlight_border: ID2D1SolidColorBrush,
}

struct CandidateLayoutItem {
    rect: D2D_RECT_F,
    num_u16: [u16; 1],
    num_rect: D2D_RECT_F,
    text_u16: Vec<u16>,
    text_rect: D2D_RECT_F,
    highlighted: bool,
}

struct PopupLayout {
    width_dip: f32,
    height_dip: f32,
    page_u16: Vec<u16>,
    page_rect: D2D_RECT_F,
    items: Vec<CandidateLayoutItem>,
}

struct MenuRenderResources {
    target: ID2D1HwndRenderTarget,
    size: (u32, u32),
    border: ID2D1SolidColorBrush,
    hover_bg: ID2D1SolidColorBrush,
    danger: ID2D1SolidColorBrush,
    muted: ID2D1SolidColorBrush,
}

struct CandidateMenuAction {
    index_in_page: usize,
    can_forget: bool,
    label_u16: Vec<u16>,
    width_dip: f32,
    height_dip: f32,
    phys_size: (u32, u32),
    dpi: u32,
    hovered: bool,
}

struct ToastRenderResources {
    target: ID2D1HwndRenderTarget,
    size: (u32, u32),
    zh_bg: ID2D1SolidColorBrush,
    en_bg: ID2D1SolidColorBrush,
    white: ID2D1SolidColorBrush,
}

struct ModeToastState {
    mode: InputModeWire,
    phys_size: (u32, u32),
    dpi: u32,
}

struct RenderState {
    d2d: ID2D1Factory,
    dwrite: IDWriteFactory,
    cand_fmt: IDWriteTextFormat,
    meta_fmt: IDWriteTextFormat,
    toast_fmt: IDWriteTextFormat,
    render: Option<RenderResources>,
    menu_render: Option<MenuRenderResources>,
    toast_render: Option<ToastRenderResources>,
    dpi: u32,
    phys_size: (u32, u32),
    current: CandidateWindowState,
    layout: Option<PopupLayout>,
    hit_rects: Vec<D2D_RECT_F>,
    cand_menu: Option<CandidateMenuAction>,
    toast_state: Option<ModeToastState>,
    popup_shown: bool,
}

struct WindowState {
    hwnd_atomic: Arc<AtomicIsize>,
    menu_hwnd: HWND,
    toast_hwnd: HWND,
    emoji_picker: Option<EmojiPicker>,
    last_target_hwnd: Arc<AtomicIsize>,
    shared_state: Arc<Mutex<CandidateWindowState>>,
    dispatcher: Arc<Mutex<ServerDispatcher>>,
    shutdown: Arc<AtomicBool>,
    config_path: PathBuf,
    tray_icon_zh: Option<HICON>,
    tray_icon_en: Option<HICON>,
    tray_mode: Cell<InputModeWire>,
    taskbar_created_msg: u32,
    tray_menu_open: Cell<bool>,
    inner: RefCell<RenderState>,
}

impl WindowState {
    fn flush_shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        let _ = self
            .dispatcher
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shutdown();
    }
}

fn select_font_family(dwrite: &IDWriteFactory) -> &'static str {
    let mut collection: Option<IDWriteFontCollection> = None;
    if unsafe { dwrite.GetSystemFontCollection(&mut collection, false) }.is_ok()
        && let Some(col) = collection
    {
        let primary = to_wide("Microsoft YaHei UI");
        let mut idx = 0u32;
        let mut exists = BOOL(0);
        if unsafe { col.FindFamilyName(PCWSTR(primary.as_ptr()), &mut idx, &mut exists) }.is_ok()
            && exists.as_bool()
        {
            return "Microsoft YaHei UI";
        }
    }
    "Segoe UI"
}

fn create_text_format(
    dwrite: &IDWriteFactory,
    family: &str,
    size_dip: f32,
    weight: windows::Win32::Graphics::DirectWrite::DWRITE_FONT_WEIGHT,
) -> io::Result<IDWriteTextFormat> {
    let family_w = to_wide(family);
    let locale_w = to_wide("zh-CN");
    let fmt = unsafe {
        dwrite.CreateTextFormat(
            PCWSTR(family_w.as_ptr()),
            None,
            weight,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL,
            size_dip,
            PCWSTR(locale_w.as_ptr()),
        )
    }
    .map_err(io::Error::other)?;
    unsafe {
        let _ = fmt.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        let _ = fmt.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
    }
    Ok(fmt)
}

fn measure_text(dwrite: &IDWriteFactory, fmt: &IDWriteTextFormat, utf16: &[u16]) -> (f32, f32) {
    if utf16.is_empty() {
        return (0.0, 0.0);
    }
    let Ok(layout) = (unsafe { dwrite.CreateTextLayout(utf16, fmt, 4096.0, 512.0) }) else {
        return (0.0, 0.0);
    };
    let mut metrics = DWRITE_TEXT_METRICS::default();
    if unsafe { layout.GetMetrics(&mut metrics) }.is_err() {
        return (0.0, 0.0);
    }
    (
        metrics.widthIncludingTrailingWhitespace.ceil(),
        metrics.height.ceil(),
    )
}

impl RenderState {
    fn compute_layout(&self, state: &CandidateWindowState) -> PopupLayout {
        let mut measured_items = Vec::with_capacity(state.items.len().min(MAX_CANDIDATES_PER_PAGE));
        let mut cand_row_w = 0.0f32;
        let mut cand_row_h = 0.0f32;
        for (i, item) in state.items.iter().take(MAX_CANDIDATES_PER_PAGE).enumerate() {
            let num_u16 = [u16::from(b'1') + i as u16];
            let (num_w, num_h) = measure_text(&self.dwrite, &self.cand_fmt, &num_u16);
            let text_u16: Vec<u16> = item.text.encode_utf16().collect();
            let (text_w, text_h) = measure_text(&self.dwrite, &self.cand_fmt, &text_u16);
            let item_w = ITEM_PAD_X + num_w + NUM_TEXT_GAP + text_w + ITEM_PAD_X;
            let item_h = num_h.max(text_h) + ITEM_PAD_Y * 2.0;
            if i > 0 {
                cand_row_w += ITEM_GAP;
            }
            cand_row_w += item_w;
            cand_row_h = cand_row_h.max(item_h);
            measured_items.push((
                num_u16,
                num_w,
                text_u16,
                text_w,
                item_w,
                i == state.highlighted as usize,
            ));
        }

        let page_u16: Vec<u16> = if state.page_count > 1 {
            format!("{}/{}", state.page + 1, state.page_count)
                .encode_utf16()
                .collect()
        } else {
            Vec::new()
        };
        let (page_w, page_h) = measure_text(&self.dwrite, &self.meta_fmt, &page_u16);

        let row_h = cand_row_h.max(page_h).max(24.0);
        let pager_extra = if page_w > 0.0 {
            PAGER_GAP + page_w
        } else {
            0.0
        };
        let width_dip = PAD_X + cand_row_w + pager_extra + PAD_X;
        let height_dip = PAD_Y + row_h + PAD_Y;

        let mut items = Vec::with_capacity(measured_items.len());
        let mut x = PAD_X;
        for (num_u16, num_w, text_u16, text_w, item_w, highlighted) in measured_items {
            let rect = D2D_RECT_F {
                left: x,
                top: PAD_Y,
                right: x + item_w,
                bottom: PAD_Y + row_h,
            };
            let num_left = x + ITEM_PAD_X;
            let num_rect = D2D_RECT_F {
                left: num_left,
                top: PAD_Y,
                right: num_left + num_w + 1.0,
                bottom: PAD_Y + row_h,
            };
            let text_left = num_left + num_w + NUM_TEXT_GAP;
            let text_rect = D2D_RECT_F {
                left: text_left,
                top: PAD_Y,
                right: text_left + text_w + 2.0,
                bottom: PAD_Y + row_h,
            };
            items.push(CandidateLayoutItem {
                rect,
                num_u16,
                num_rect,
                text_u16,
                text_rect,
                highlighted,
            });
            x += item_w + ITEM_GAP;
        }

        let page_rect = D2D_RECT_F {
            left: width_dip - PAD_X - page_w,
            top: PAD_Y,
            right: width_dip - PAD_X + 1.0,
            bottom: PAD_Y + row_h,
        };

        PopupLayout {
            width_dip,
            height_dip,
            page_u16,
            page_rect,
            items,
        }
    }

    fn ensure_resources(&mut self, hwnd: HWND) -> windows_core::Result<()> {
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
            presentOptions: D2D1_PRESENT_OPTIONS_NONE,
        };
        let target = unsafe { self.d2d.CreateHwndRenderTarget(&rt_props, &hwnd_props) }?;
        let brush = |c: D2D1_COLOR_F| unsafe { target.CreateSolidColorBrush(&c, None) };
        self.render = Some(RenderResources {
            border: brush(COLOR_BORDER)?,
            text: brush(COLOR_TEXT)?,
            muted: brush(COLOR_MUTED)?,
            accent: brush(COLOR_ACCENT)?,
            highlight_bg: brush(COLOR_HIGHLIGHT_BG)?,
            highlight_border: brush(COLOR_HIGHLIGHT_BORDER)?,
            target,
            size: self.phys_size,
        });
        Ok(())
    }

    fn paint(&mut self, hwnd: HWND) {
        if self.layout.is_none() {
            return;
        }
        if self.ensure_resources(hwnd).is_err() {
            return;
        }
        let Some(layout) = &self.layout else {
            return;
        };
        let Some(res) = &self.render else {
            return;
        };

        let target = &res.target;
        unsafe {
            target.SetDpi(self.dpi as f32, self.dpi as f32);
            target.BeginDraw();
            target.Clear(Some(&COLOR_BG));

            let border_rect = D2D_RECT_F {
                left: 0.5,
                top: 0.5,
                right: layout.width_dip - 0.5,
                bottom: layout.height_dip - 0.5,
            };
            target.DrawRectangle(&border_rect, &res.border, 1.0, None);

            for item in &layout.items {
                if item.highlighted {
                    let rr = D2D1_ROUNDED_RECT {
                        rect: item.rect,
                        radiusX: 5.0,
                        radiusY: 5.0,
                    };
                    target.FillRoundedRectangle(&rr, &res.highlight_bg);
                    target.DrawRoundedRectangle(&rr, &res.highlight_border, 1.0, None);
                }
                let num_brush = if item.highlighted {
                    &res.accent
                } else {
                    &res.muted
                };
                target.DrawText(
                    &item.num_u16,
                    &self.cand_fmt,
                    &item.num_rect,
                    num_brush,
                    D2D1_DRAW_TEXT_OPTIONS_NONE,
                    DWRITE_MEASURING_MODE_NATURAL,
                );
                target.DrawText(
                    &item.text_u16,
                    &self.cand_fmt,
                    &item.text_rect,
                    &res.text,
                    D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
                    DWRITE_MEASURING_MODE_NATURAL,
                );
            }

            if !layout.page_u16.is_empty() {
                target.DrawText(
                    &layout.page_u16,
                    &self.meta_fmt,
                    &layout.page_rect,
                    &res.muted,
                    D2D1_DRAW_TEXT_OPTIONS_NONE,
                    DWRITE_MEASURING_MODE_NATURAL,
                );
            }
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

    fn ensure_menu_resources(
        &mut self,
        menu_hwnd: HWND,
        phys_size: (u32, u32),
        dpi: u32,
    ) -> windows_core::Result<()> {
        if let Some(res) = &mut self.menu_render {
            if res.size != phys_size {
                let sz = D2D_SIZE_U {
                    width: phys_size.0,
                    height: phys_size.1,
                };
                unsafe { res.target.Resize(&sz) }?;
                res.size = phys_size;
            }
            return Ok(());
        }

        let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_DEFAULT,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_IGNORE,
            },
            dpiX: dpi as f32,
            dpiY: dpi as f32,
            usage: D2D1_RENDER_TARGET_USAGE_NONE,
            minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
        };
        let hwnd_props = D2D1_HWND_RENDER_TARGET_PROPERTIES {
            hwnd: menu_hwnd,
            pixelSize: D2D_SIZE_U {
                width: phys_size.0,
                height: phys_size.1,
            },
            presentOptions: D2D1_PRESENT_OPTIONS_NONE,
        };
        let target = unsafe { self.d2d.CreateHwndRenderTarget(&rt_props, &hwnd_props) }?;
        let brush = |c: D2D1_COLOR_F| unsafe { target.CreateSolidColorBrush(&c, None) };
        self.menu_render = Some(MenuRenderResources {
            border: brush(COLOR_BORDER)?,
            hover_bg: brush(COLOR_HIGHLIGHT_BG)?,
            danger: brush(COLOR_DANGER)?,
            muted: brush(COLOR_MUTED)?,
            target,
            size: phys_size,
        });
        Ok(())
    }

    fn paint_menu(&mut self, menu_hwnd: HWND) {
        let Some((phys_size, dpi, width_dip, height_dip, hovered, can_forget)) = self
            .cand_menu
            .as_ref()
            .map(|m| (m.phys_size, m.dpi, m.width_dip, m.height_dip, m.hovered, m.can_forget))
        else {
            return;
        };
        if self.ensure_menu_resources(menu_hwnd, phys_size, dpi).is_err() {
            return;
        }
        let Some(menu) = &self.cand_menu else {
            return;
        };
        let Some(res) = &self.menu_render else {
            return;
        };

        let target = &res.target;
        unsafe {
            target.SetDpi(dpi as f32, dpi as f32);
            target.BeginDraw();
            target.Clear(Some(&COLOR_BG));

            if hovered && can_forget {
                let fill = D2D1_ROUNDED_RECT {
                    rect: D2D_RECT_F {
                        left: 3.0,
                        top: 3.0,
                        right: width_dip - 3.0,
                        bottom: height_dip - 3.0,
                    },
                    radiusX: 4.0,
                    radiusY: 4.0,
                };
                target.FillRoundedRectangle(&fill, &res.hover_bg);
            }

            let border_rect = D2D_RECT_F {
                left: 0.5,
                top: 0.5,
                right: width_dip - 0.5,
                bottom: height_dip - 0.5,
            };
            target.DrawRectangle(&border_rect, &res.border, 1.0, None);

            let text_rect = D2D_RECT_F {
                left: MENU_PAD_X,
                top: MENU_PAD_Y,
                right: width_dip - MENU_PAD_X + 2.0,
                bottom: height_dip - MENU_PAD_Y,
            };
            let brush = if can_forget { &res.danger } else { &res.muted };
            target.DrawText(
                &menu.label_u16,
                &self.cand_fmt,
                &text_rect,
                brush,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
                DWRITE_MEASURING_MODE_NATURAL,
            );
        }

        if let Err(e) = unsafe { target.EndDraw(None, None) }
            && e.code() == D2DERR_RECREATE_TARGET
        {
            self.menu_render = None;
            unsafe {
                let _ = InvalidateRect(Some(menu_hwnd), None, false);
            }
        }
    }

    fn ensure_toast_resources(
        &mut self,
        toast_hwnd: HWND,
        phys_size: (u32, u32),
        dpi: u32,
    ) -> windows_core::Result<()> {
        if let Some(res) = &mut self.toast_render {
            if res.size != phys_size {
                let sz = D2D_SIZE_U {
                    width: phys_size.0,
                    height: phys_size.1,
                };
                unsafe { res.target.Resize(&sz) }?;
                res.size = phys_size;
            }
            return Ok(());
        }

        let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_DEFAULT,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_IGNORE,
            },
            dpiX: dpi as f32,
            dpiY: dpi as f32,
            usage: D2D1_RENDER_TARGET_USAGE_NONE,
            minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
        };
        let hwnd_props = D2D1_HWND_RENDER_TARGET_PROPERTIES {
            hwnd: toast_hwnd,
            pixelSize: D2D_SIZE_U {
                width: phys_size.0,
                height: phys_size.1,
            },
            presentOptions: D2D1_PRESENT_OPTIONS_NONE,
        };
        let target = unsafe { self.d2d.CreateHwndRenderTarget(&rt_props, &hwnd_props) }?;
        let brush = |c: D2D1_COLOR_F| unsafe { target.CreateSolidColorBrush(&c, None) };
        self.toast_render = Some(ToastRenderResources {
            zh_bg: brush(COLOR_ACCENT)?,
            en_bg: brush(COLOR_EN_BADGE_BG)?,
            white: brush(COLOR_WHITE)?,
            target,
            size: phys_size,
        });
        Ok(())
    }

    fn paint_toast(&mut self, toast_hwnd: HWND) {
        let Some((mode, phys_size, dpi)) = self
            .toast_state
            .as_ref()
            .map(|t| (t.mode, t.phys_size, t.dpi))
        else {
            return;
        };
        if self.ensure_toast_resources(toast_hwnd, phys_size, dpi).is_err() {
            return;
        }
        let Some(res) = &self.toast_render else {
            return;
        };
        let (bg_color, bg_brush, label) = match mode {
            InputModeWire::Zh => (&COLOR_ACCENT, &res.zh_bg, "中"),
            InputModeWire::En => (&COLOR_EN_BADGE_BG, &res.en_bg, "英"),
        };
        let label_u16: Vec<u16> = label.encode_utf16().collect();
        let rect = D2D_RECT_F {
            left: 0.0,
            top: 0.0,
            right: TOAST_SIZE_DIP,
            bottom: TOAST_SIZE_DIP,
        };
        let target = &res.target;
        unsafe {
            target.SetDpi(dpi as f32, dpi as f32);
            target.BeginDraw();
            target.Clear(Some(bg_color));
            target.FillRectangle(&rect, bg_brush);
            target.DrawText(
                &label_u16,
                &self.toast_fmt,
                &rect,
                &res.white,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
                DWRITE_MEASURING_MODE_NATURAL,
            );
        }
        if let Err(e) = unsafe { target.EndDraw(None, None) }
            && e.code() == D2DERR_RECREATE_TARGET
        {
            self.toast_render = None;
            unsafe {
                let _ = InvalidateRect(Some(toast_hwnd), None, false);
            }
        }
    }
}

/// Renders a crisp 32x32 Win11-style rounded tile with white `"中"` (blue) or `"英"` (slate).
fn create_tray_icon(mode: InputModeWire) -> Option<HICON> {
    const SIZE: i32 = 32;
    const RADIUS: i32 = 6;
    let (bg_b, bg_g, bg_r, label_str) = match mode {
        InputModeWire::Zh => (0xB8u8, 0x5Fu8, 0x00u8, "中"),
        InputModeWire::En => (0x63u8, 0x55u8, 0x4Bu8, "英"),
    };
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: SIZE,
            biHeight: -SIZE, // top-down DIB
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };

    unsafe {
        let mut bits_ptr: *mut c_void = ptr::null_mut();
        let hbm_color = CreateDIBSection(None, &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0).ok()?;
        if bits_ptr.is_null() {
            let _ = DeleteObject(HGDIOBJ(hbm_color.0));
            return None;
        }
        let pixels = std::slice::from_raw_parts_mut(bits_ptr.cast::<u8>(), (SIZE * SIZE * 4) as usize);

        let inside_rounded = |x: i32, y: i32| -> bool {
            let dx = if x < RADIUS {
                RADIUS - x
            } else if x >= SIZE - RADIUS {
                x - (SIZE - RADIUS - 1)
            } else {
                0
            };
            let dy = if y < RADIUS {
                RADIUS - y
            } else if y >= SIZE - RADIUS {
                y - (SIZE - RADIUS - 1)
            } else {
                0
            };
            dx * dx + dy * dy <= RADIUS * RADIUS
        };

        for y in 0..SIZE {
            for x in 0..SIZE {
                let off = ((y * SIZE + x) * 4) as usize;
                if inside_rounded(x, y) {
                    pixels[off] = bg_b;
                    pixels[off + 1] = bg_g;
                    pixels[off + 2] = bg_r;
                    pixels[off + 3] = 0xFF;
                } else {
                    pixels[off..off + 4].fill(0);
                }
            }
        }

        let hdc = CreateCompatibleDC(None);
        if !hdc.is_invalid() {
            let old_bmp = SelectObject(hdc, HGDIOBJ(hbm_color.0));
            let font_name = to_wide("Microsoft YaHei UI");
            let hfont = CreateFontW(
                -20,
                0,
                0,
                0,
                FW_BOLD.0 as i32,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY,
                DEFAULT_PITCH.0 as u32 | FF_SWISS.0 as u32,
                PCWSTR(font_name.as_ptr()),
            );
            let old_font = if !hfont.is_invalid() {
                Some(SelectObject(hdc, HGDIOBJ(hfont.0)))
            } else {
                None
            };
            let _ = SetBkMode(hdc, TRANSPARENT);
            let _ = SetTextColor(hdc, COLORREF(0x00FFFFFF));
            let mut label: Vec<u16> = label_str.encode_utf16().collect();
            let mut rc = RECT {
                left: 0,
                top: 0,
                right: SIZE,
                bottom: SIZE,
            };
            let _ = DrawTextW(
                hdc,
                &mut label,
                &mut rc,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
            if let Some(of) = old_font {
                SelectObject(hdc, of);
            }
            if !hfont.is_invalid() {
                let _ = DeleteObject(HGDIOBJ(hfont.0));
            }
            SelectObject(hdc, old_bmp);
            let _ = DeleteDC(hdc);
        }

        // GDI DrawTextW zeroes alpha on touched pixels in 32bpp DIBs; restore alpha cleanly.
        for y in 0..SIZE {
            for x in 0..SIZE {
                let off = ((y * SIZE + x) * 4) as usize;
                pixels[off + 3] = if inside_rounded(x, y) { 0xFF } else { 0x00 };
            }
        }

        let hbm_mask = CreateBitmap(SIZE, SIZE, 1, 1, None);
        let icon = if !hbm_mask.is_invalid() {
            let ii = ICONINFO {
                fIcon: TRUE,
                xHotspot: 0,
                yHotspot: 0,
                hbmMask: hbm_mask,
                hbmColor: hbm_color,
            };
            let created = CreateIconIndirect(&ii).ok();
            let _ = DeleteObject(HGDIOBJ(hbm_mask.0));
            created
        } else {
            None
        };
        let _ = DeleteObject(HGDIOBJ(hbm_color.0));
        icon
    }
}

fn tray_tip_for_mode(mode: InputModeWire) -> &'static str {
    match mode {
        InputModeWire::Zh => "mei 输入法 — 中文拼音 (Shift 切换英文直出 / 左键 Emoji / 右键菜单)",
        InputModeWire::En => "mei 输入法 — 英文直接输入 (Shift 切换中文 / 左键 Emoji / 右键菜单)",
    }
}

fn add_tray_icon(hwnd: HWND, icon: HICON, mode: InputModeWire) {
    let mut nid = NOTIFYICONDATAW {
        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: TRAY_ICON_ID,
        uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
        uCallbackMessage: WM_MEI_TRAY,
        hIcon: icon,
        ..Default::default()
    };
    for (dst, src) in nid.szTip.iter_mut().zip(tray_tip_for_mode(mode).encode_utf16()) {
        *dst = src;
    }
    unsafe {
        let _ = Shell_NotifyIconW(NIM_ADD, &nid);
    }
}

fn update_tray_icon(state: &WindowState, hwnd: HWND, mode: InputModeWire) {
    if state.tray_mode.get() == mode {
        return;
    }
    state.tray_mode.set(mode);
    let icon = match mode {
        InputModeWire::Zh => state.tray_icon_zh,
        InputModeWire::En => state.tray_icon_en,
    };
    let Some(icon) = icon else {
        return;
    };
    let mut nid = NOTIFYICONDATAW {
        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: TRAY_ICON_ID,
        uFlags: NIF_ICON | NIF_TIP,
        hIcon: icon,
        ..Default::default()
    };
    for (dst, src) in nid.szTip.iter_mut().zip(tray_tip_for_mode(mode).encode_utf16()) {
        *dst = src;
    }
    unsafe {
        let _ = Shell_NotifyIconW(NIM_MODIFY, &nid);
    }
}

fn remove_tray_icon(hwnd: HWND) {
    let nid = NOTIFYICONDATAW {
        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: TRAY_ICON_ID,
        ..Default::default()
    };
    unsafe {
        let _ = Shell_NotifyIconW(NIM_DELETE, &nid);
    }
}

fn append_menu_item(hmenu: HMENU, id: usize, label: &str, checked: bool) {
    let w = to_wide(label);
    let flags = MF_STRING | if checked { MF_CHECKED } else { MF_UNCHECKED };
    unsafe {
        let _ = AppendMenuW(hmenu, flags, id, PCWSTR(w.as_ptr()));
    }
}

fn append_submenu(parent: HMENU, child: HMENU, label: &str) {
    let w = to_wide(label);
    unsafe {
        let _ = AppendMenuW(parent, MF_POPUP, child.0 as usize, PCWSTR(w.as_ptr()));
    }
}

fn append_separator(hmenu: HMENU) {
    unsafe {
        let _ = AppendMenuW(hmenu, MF_SEPARATOR, 0, PCWSTR::null());
    }
}

fn hide_candidate_menu(state: &WindowState) {
    if let Ok(mut inner) = state.inner.try_borrow_mut() {
        inner.cand_menu = None;
    }
    unsafe {
        let _ = ShowWindow(state.menu_hwnd, SW_HIDE);
    }
}

/// Shows a `WS_EX_NOACTIVATE` Direct2D candidate context popup on right-click.
/// Unlike Win32 `TrackPopupMenuEx` (`#32768`), clicking this popup NEVER steals foreground
/// focus from the host app, keeping the active TSF composition intact while deleting words.
fn show_candidate_menu(state: &WindowState, idx: usize, item: &CandidateItem) {
    let mut pt = POINT::default();
    unsafe {
        let _ = GetCursorPos(&mut pt);
    }
    let anchor = RECT {
        left: pt.x,
        top: pt.y,
        right: pt.x + 1,
        bottom: pt.y + 1,
    };
    let hmon = unsafe { MonitorFromRect(&anchor, MONITOR_DEFAULTTONEAREST) };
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

    let placement = {
        let Ok(mut inner) = state.inner.try_borrow_mut() else {
            return;
        };
        let label = if item.can_forget {
            if item.from_user {
                format!("删除用户词「{}」", item.text)
            } else {
                format!("隐藏词条「{}」", item.text)
            }
        } else {
            "多词整句暂不支持单独删除".to_string()
        };
        let label_u16: Vec<u16> = label.encode_utf16().collect();
        let (tw, th) = measure_text(&inner.dwrite, &inner.cand_fmt, &label_u16);
        let width_dip = (tw + MENU_PAD_X * 2.0).max(96.0);
        let height_dip = (th + MENU_PAD_Y * 2.0).max(28.0);
        let dpi = resolve_monitor_dpi(hmon, state.menu_hwnd, inner.dpi);
        let scale = dpi as f32 / 96.0;
        let phys_w = (width_dip * scale).ceil().max(1.0) as i32;
        let phys_h = (height_dip * scale).ceil().max(1.0) as i32;

        let max_x = (work.right - phys_w).max(work.left);
        let max_y = (work.bottom - phys_h).max(work.top);
        let x = pt.x.clamp(work.left, max_x);
        let y = (pt.y + 2).clamp(work.top, max_y);

        inner.cand_menu = Some(CandidateMenuAction {
            index_in_page: idx,
            can_forget: item.can_forget,
            label_u16,
            width_dip,
            height_dip,
            phys_size: (phys_w as u32, phys_h as u32),
            dpi,
            hovered: false,
        });
        (x, y, phys_w, phys_h)
    };

    let (x, y, w, h) = placement;
    unsafe {
        let _ = SetWindowPos(
            state.menu_hwnd,
            Some(HWND_TOPMOST),
            x,
            y,
            w,
            h,
            SWP_NOACTIVATE | SWP_SHOWWINDOW,
        );
        let _ = InvalidateRect(Some(state.menu_hwnd), None, false);
    }
}

/// Shows the minimalist configuration menu when right-clicking the system tray `mei` icon.
fn show_tray_menu(state: &WindowState, hwnd: HWND) {
    if state.tray_menu_open.get() {
        return;
    }
    let (mut cfg, cur_mode) = {
        let d = state.dispatcher.lock().unwrap_or_else(|e| e.into_inner());
        (d.config().clone(), d.input_mode())
    };

    let Ok(root) = (unsafe { CreatePopupMenu() }) else {
        return;
    };
    append_menu_item(
        root,
        IDM_MODE_ZH,
        "中文拼音模式  (Shift)",
        cur_mode == InputMode::Zh,
    );
    append_menu_item(
        root,
        IDM_MODE_EN,
        "英文直接输入模式  (Shift)",
        cur_mode == InputMode::En,
    );
    append_separator(root);
    append_menu_item(root, IDM_OPEN_EMOJI, "😀 Emoji / 符号面板", false);
    append_separator(root);
    if let Ok(sub_page) = unsafe { CreatePopupMenu() } {
        append_menu_item(
            sub_page,
            IDM_PAGE_COMMA_PERIOD,
            "逗号 / 句号  (, / .)",
            cfg.page_keys == PageKeys::CommaPeriod,
        );
        append_menu_item(
            sub_page,
            IDM_PAGE_MINUS_EQUAL,
            "减号 / 等号  (- / =)",
            cfg.page_keys == PageKeys::MinusEqual,
        );
        append_menu_item(
            sub_page,
            IDM_PAGE_BOTH,
            "两者同时启用  (,/. 与 -/=)",
            cfg.page_keys == PageKeys::Both,
        );
        append_submenu(root, sub_page, "翻页快捷键");
    }

    if let Ok(sub_size) = unsafe { CreatePopupMenu() } {
        append_menu_item(sub_size, IDM_SIZE_5, "5 个", cfg.page_size == 5);
        append_menu_item(sub_size, IDM_SIZE_7, "7 个", cfg.page_size == 7);
        append_menu_item(sub_size, IDM_SIZE_9, "9 个", cfg.page_size == 9);
        append_submenu(root, sub_size, "每页候选数");
    }

    if let Ok(sub_fuzzy) = unsafe { CreatePopupMenu() } {
        append_menu_item(
            sub_fuzzy,
            IDM_FUZZY_NONE,
            "关闭",
            cfg.fuzzy == FuzzyFlags::NONE,
        );
        append_menu_item(
            sub_fuzzy,
            IDM_FUZZY_COMMON,
            "常用 (zh/z, ch/c, sh/s, in/ing...)",
            cfg.fuzzy == FuzzyFlags::COMMON,
        );
        append_menu_item(
            sub_fuzzy,
            IDM_FUZZY_ALL,
            "全部",
            cfg.fuzzy == FuzzyFlags::ALL,
        );
        append_submenu(root, sub_fuzzy, "模糊音");
    }

    append_separator(root);
    append_menu_item(root, IDM_FULL_PUNCT, "中文全角标点", cfg.full_width_punct);
    append_separator(root);
    append_menu_item(root, IDM_OPEN_CONFIG_DIR, "打开配置与词库目录...", false);
    append_separator(root);
    append_menu_item(root, IDM_EXIT, "退出 mei 输入法", false);

    let mut pt = POINT::default();
    unsafe {
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(hwnd);
    }
    state.tray_menu_open.set(true);
    let cmd = unsafe {
        TrackPopupMenuEx(
            root,
            (TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_NONOTIFY).0,
            pt.x,
            pt.y,
            hwnd,
            None,
        )
    }
    .0 as usize;
    state.tray_menu_open.set(false);
    unsafe {
        let _ = PostMessageW(Some(hwnd), WM_NULL, WPARAM(0), LPARAM(0));
        let _ = DestroyMenu(root);
    }

    let mut changed = true;
    match cmd {
        IDM_MODE_ZH => {
            changed = false;
            let next_ui = state
                .dispatcher
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .set_global_input_mode(InputMode::Zh);
            apply_ui_state(state, hwnd, next_ui);
        }
        IDM_MODE_EN => {
            changed = false;
            let next_ui = state
                .dispatcher
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .set_global_input_mode(InputMode::En);
            apply_ui_state(state, hwnd, next_ui);
        }
        IDM_OPEN_EMOJI => {
            changed = false;
            if let Some(ref picker) = state.emoji_picker {
                picker.show();
            }
        }
        IDM_PAGE_COMMA_PERIOD => cfg.page_keys = PageKeys::CommaPeriod,
        IDM_PAGE_MINUS_EQUAL => cfg.page_keys = PageKeys::MinusEqual,
        IDM_PAGE_BOTH => cfg.page_keys = PageKeys::Both,
        IDM_SIZE_5 => cfg.page_size = 5,
        IDM_SIZE_7 => cfg.page_size = 7,
        IDM_SIZE_9 => cfg.page_size = 9,
        IDM_FUZZY_NONE => cfg.fuzzy = FuzzyFlags::NONE,
        IDM_FUZZY_COMMON => cfg.fuzzy = FuzzyFlags::COMMON,
        IDM_FUZZY_ALL => cfg.fuzzy = FuzzyFlags::ALL,
        IDM_FULL_PUNCT => cfg.full_width_punct = !cfg.full_width_punct,
        IDM_OPEN_CONFIG_DIR => {
            changed = false;
            if let Some(dir) = state.config_path.parent() {
                let _ = std::fs::create_dir_all(dir.join("dicts"));
                if !state.config_path.exists() {
                    let _ = cfg.save(&state.config_path);
                }
                let open_w = to_wide("open");
                let dir_w = to_wide(&dir.to_string_lossy());
                unsafe {
                    let _ = ShellExecuteW(
                        None,
                        PCWSTR(open_w.as_ptr()),
                        PCWSTR(dir_w.as_ptr()),
                        PCWSTR::null(),
                        PCWSTR::null(),
                        SW_SHOWNORMAL,
                    );
                }
            }
        }
        IDM_EXIT => {
            changed = false;
            unsafe {
                let _ = PostMessageW(Some(hwnd), WM_CLOSE, WPARAM(0), LPARAM(0));
            }
        }
        _ => changed = false,
    }

    if changed {
        let _ = cfg.save(&state.config_path);
        let next_ui = state
            .dispatcher
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .apply_config(cfg);
        if let Some(ui) = next_ui {
            apply_ui_state(state, hwnd, ui);
        }
    }
}

fn resolve_monitor_dpi(hmon: HMONITOR, hwnd: HWND, caret_dpi: u32) -> u32 {
    let mut dpi_x = 0u32;
    let mut dpi_y = 0u32;
    if unsafe { GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) }.is_ok()
        && dpi_x >= 96
    {
        return dpi_x;
    }
    if caret_dpi >= 96 {
        return caret_dpi;
    }
    let win_dpi = unsafe { GetDpiForWindow(hwnd) };
    if win_dpi >= 96 { win_dpi } else { 96 }
}

fn hide_mode_toast(state: &WindowState) {
    if let Ok(mut inner) = state.inner.try_borrow_mut() {
        inner.toast_state = None;
    }
    unsafe {
        let _ = KillTimer(Some(state.toast_hwnd), TIMER_TOAST_HIDE);
        let _ = ShowWindow(state.toast_hwnd, SW_HIDE);
    }
}

fn show_mode_toast(state: &WindowState, mode: InputModeWire, caret: mei_ipc::CaretRect) {
    let anchor = if caret.left == 0 && caret.top == 0 && caret.right == 0 && caret.bottom == 0 {
        let mut pt = POINT::default();
        let _ = unsafe { GetCursorPos(&mut pt) };
        RECT {
            left: pt.x,
            top: pt.y,
            right: pt.x + 1,
            bottom: pt.y + 1,
        }
    } else {
        RECT {
            left: caret.left,
            top: caret.top,
            right: caret.right.max(caret.left + 1),
            bottom: caret.bottom.max(caret.top + 1),
        }
    };

    let hmon = unsafe { MonitorFromRect(&anchor, MONITOR_DEFAULTTONEAREST) };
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

    let placement = {
        let Ok(mut inner) = state.inner.try_borrow_mut() else {
            return;
        };
        let dpi = resolve_monitor_dpi(hmon, state.toast_hwnd, caret.dpi);
        let scale = dpi as f32 / 96.0;
        let phys = (TOAST_SIZE_DIP * scale).ceil().max(1.0) as i32;
        let mut y = anchor.bottom + CARET_GAP_PX;
        if y + phys > work.bottom {
            y = (anchor.top - phys - CARET_GAP_PX).max(work.top);
        }
        let max_x = (work.right - phys).max(work.left);
        let x = anchor.left.clamp(work.left, max_x);

        inner.toast_state = Some(ModeToastState {
            mode,
            phys_size: (phys as u32, phys as u32),
            dpi,
        });
        (x, y, phys)
    };

    let (x, y, phys) = placement;
    unsafe {
        let _ = SetWindowPos(
            state.toast_hwnd,
            Some(HWND_TOPMOST),
            x,
            y,
            phys,
            phys,
            SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_SHOWWINDOW,
        );
        let _ = InvalidateRect(Some(state.toast_hwnd), None, false);
        let _ = SetTimer(Some(state.toast_hwnd), TIMER_TOAST_HIDE, TOAST_DURATION_MS, None);
    }
}

/// Computes popup screen rect, updates layout/hit rects, then moves or hides `hwnd`
/// without holding a `RefCell` borrow across re-entrant Win32 calls.
///
/// Suppresses showing the Win32 popup whenever a Direct3D exclusive fullscreen app
/// (`QUNS_RUNNING_D3D_FULL_SCREEN`) owns the display, preventing DXGI occlusion / game Alt-Tab.
fn apply_ui_state(state: &WindowState, hwnd: HWND, next: CandidateWindowState) {
    let mode_changed = next.mode_changed;
    let next_mode = next.input_mode;
    let next_caret = next.caret;
    let show_candidates = next.visible && !next.items.is_empty();

    update_tray_icon(state, hwnd, next_mode);

    let d3d_exclusive_fullscreen = unsafe { SHQueryUserNotificationState() }
        .is_ok_and(|s| s == QUNS_RUNNING_D3D_FULL_SCREEN);

    if show_candidates || d3d_exclusive_fullscreen {
        hide_mode_toast(state);
    } else if mode_changed {
        show_mode_toast(state, next_mode, next_caret);
    }

    let (placement, should_hide) = {
        let Ok(mut inner) = state.inner.try_borrow_mut() else {
            return;
        };
        inner.current = next;
        if d3d_exclusive_fullscreen || !inner.current.visible || inner.current.items.is_empty() {
            inner.layout = None;
            inner.hit_rects.clear();
            let was_shown = std::mem::replace(&mut inner.popup_shown, false);
            (None, was_shown)
        } else {
            let caret = inner.current.caret;
            let anchor =
                if caret.left == 0 && caret.top == 0 && caret.right == 0 && caret.bottom == 0 {
                    let mut pt = POINT::default();
                    let _ = unsafe { GetCursorPos(&mut pt) };
                    RECT {
                        left: pt.x,
                        top: pt.y,
                        right: pt.x + 1,
                        bottom: pt.y + 1,
                    }
                } else {
                    RECT {
                        left: caret.left,
                        top: caret.top,
                        right: caret.right.max(caret.left + 1),
                        bottom: caret.bottom.max(caret.top + 1),
                    }
                };

            let hmon = unsafe { MonitorFromRect(&anchor, MONITOR_DEFAULTTONEAREST) };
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

            let dpi = resolve_monitor_dpi(hmon, hwnd, caret.dpi);
            inner.dpi = dpi;
            let current_snapshot = inner.current.clone();
            let layout = inner.compute_layout(&current_snapshot);
            let scale = dpi as f32 / 96.0;
            let phys_w = (layout.width_dip * scale).ceil().max(1.0) as i32;
            let phys_h = (layout.height_dip * scale).ceil().max(1.0) as i32;

            let mut y = anchor.bottom + CARET_GAP_PX;
            if y + phys_h > work.bottom {
                y = (anchor.top - phys_h - CARET_GAP_PX).max(work.top);
            }
            if y < work.top {
                y = work.top;
            }
            let max_x = (work.right - phys_w).max(work.left);
            let x = anchor.left.clamp(work.left, max_x);

            inner.hit_rects = layout.items.iter().map(|it| it.rect).collect();
            inner.phys_size = (phys_w as u32, phys_h as u32);
            inner.layout = Some(layout);
            inner.popup_shown = true;
            (Some((x, y, phys_w, phys_h)), false)
        }
    };

    match placement {
        None => {
            if should_hide {
                unsafe {
                    let _ = ShowWindow(hwnd, SW_HIDE);
                }
            }
        }
        Some((x, y, w, h)) => unsafe {
            let _ = SetWindowPos(
                hwnd,
                Some(HWND_TOPMOST),
                x,
                y,
                w,
                h,
                SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_SHOWWINDOW,
            );
            let _ = InvalidateRect(Some(hwnd), None, false);
        },
    }
}

fn hit_test_candidate(state: &WindowState, lparam: LPARAM) -> Option<(usize, CandidateItem)> {
    state.inner.try_borrow().ok().and_then(|inner| {
        let px = (lparam.0 & 0xFFFF) as i16 as f32;
        let py = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
        let scale = inner.dpi as f32 / 96.0;
        let x = px / scale;
        let y = py / scale;
        let idx = inner
            .hit_rects
            .iter()
            .position(|r| x >= r.left && x <= r.right && y >= r.top && y <= r.bottom)?;
        let item = inner.current.items.get(idx)?.clone();
        Some((idx, item))
    })
}

fn send_synthetic_digit(idx: usize) {
    if idx >= MAX_CANDIDATES_PER_PAGE {
        return;
    }
    let vk = VIRTUAL_KEY(u16::from(b'1') + idx as u16);
    let make_input = |flags: KEYBD_EVENT_FLAGS| INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: mei_ipc::SYNTHETIC_CLICK_EXTRA_INFO,
            },
        },
    };
    let inputs = [
        make_input(KEYBD_EVENT_FLAGS(0)),
        make_input(KEYEVENTF_KEYUP),
    ];
    unsafe {
        let _ = SendInput(&inputs, std::mem::size_of::<INPUT>() as i32);
    }
}

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
    if ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }

    let taskbar_msg = unsafe { (*ptr).taskbar_created_msg };
    if taskbar_msg != 0 && msg == taskbar_msg {
        let state = unsafe { &*ptr };
        let mode = state.tray_mode.get();
        let icon = match mode {
            InputModeWire::Zh => state.tray_icon_zh,
            InputModeWire::En => state.tray_icon_en,
        };
        if let Some(icon) = icon {
            add_tray_icon(hwnd, icon, mode);
        }
        return LRESULT(0);
    }

    match msg {
        WM_MEI_UPDATE_UI => {
            let state = unsafe { &*ptr };
            let own = [
                hwnd,
                state.menu_hwnd,
                state.toast_hwnd,
                state
                    .emoji_picker
                    .as_ref()
                    .map_or(HWND::default(), EmojiPicker::hwnd),
            ];
            record_target_foreground(&state.last_target_hwnd, &own);
            hide_candidate_menu(state);
            let next = {
                let mut guard = state
                    .shared_state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let snap = guard.clone();
                guard.mode_changed = false;
                snap
            };
            apply_ui_state(state, hwnd, next);
            LRESULT(0)
        }
        WM_MEI_TRAY => {
            let state = unsafe { &*ptr };
            let event = (lparam.0 & 0xFFFF) as u32;
            let own = [
                hwnd,
                state.menu_hwnd,
                state.toast_hwnd,
                state
                    .emoji_picker
                    .as_ref()
                    .map_or(HWND::default(), EmojiPicker::hwnd),
            ];
            match event {
                WM_MOUSEMOVE => {
                    // Snapshot foreground editor before the user clicks the taskbar tray.
                    record_target_foreground(&state.last_target_hwnd, &own);
                }
                WM_LBUTTONUP => {
                    hide_candidate_menu(state);
                    if let Some(ref picker) = state.emoji_picker {
                        picker.toggle();
                    }
                }
                WM_RBUTTONUP | WM_CONTEXTMENU => {
                    hide_candidate_menu(state);
                    show_tray_menu(state, hwnd);
                }
                _ => {}
            }
            LRESULT(0)
        }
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
        WM_LBUTTONDOWN => {
            let state = unsafe { &*ptr };
            hide_candidate_menu(state);
            if let Some((idx, _)) = hit_test_candidate(state, lparam) {
                send_synthetic_digit(idx);
            }
            LRESULT(0)
        }
        WM_RBUTTONUP => {
            let state = unsafe { &*ptr };
            if let Some((idx, item)) = hit_test_candidate(state, lparam) {
                show_candidate_menu(state, idx, &item);
            } else {
                hide_candidate_menu(state);
            }
            LRESULT(0)
        }
        WM_DPICHANGED => {
            let state = unsafe { &*ptr };
            let new_dpi = (wparam.0 & 0xFFFF) as u32;
            let visible_snapshot = state.inner.try_borrow_mut().ok().and_then(|mut inner| {
                if new_dpi < 96 || new_dpi == inner.dpi {
                    return None;
                }
                inner.dpi = new_dpi;
                inner.current.visible.then(|| inner.current.clone())
            });
            if let Some(snap) = visible_snapshot {
                apply_ui_state(state, hwnd, snap);
            }
            LRESULT(0)
        }
        WM_QUERYENDSESSION => {
            unsafe { &*ptr }.flush_shutdown();
            LRESULT(1)
        }
        WM_ENDSESSION => {
            if wparam.0 != 0 {
                unsafe { &*ptr }.flush_shutdown();
                unsafe { PostQuitMessage(0) };
            }
            LRESULT(0)
        }
        WM_CLOSE => {
            unsafe { &*ptr }.flush_shutdown();
            // Do not keep any `&WindowState` alive across `DestroyWindow` -> `WM_NCDESTROY`.
            unsafe {
                let _ = DestroyWindow(hwnd);
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            remove_tray_icon(hwnd);
            let state = unsafe { &*ptr };
            let menu_hwnd = state.menu_hwnd;
            let toast_hwnd = state.toast_hwnd;
            if let Some(ref picker) = state.emoji_picker {
                picker.destroy();
            }
            unsafe {
                let _ = KillTimer(Some(toast_hwnd), TIMER_TOAST_HIDE);
                SetWindowLongPtrW(menu_hwnd, GWLP_USERDATA, 0);
                let _ = DestroyWindow(menu_hwnd);
                SetWindowLongPtrW(toast_hwnd, GWLP_USERDATA, 0);
                let _ = DestroyWindow(toast_hwnd);
                state.hwnd_atomic.store(0, Ordering::Release);
                PostQuitMessage(0);
            }
            LRESULT(0)
        }
        WM_NCDESTROY => unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            let boxed = Box::from_raw(ptr);
            boxed.hwnd_atomic.store(0, Ordering::Release);
            if let Some(icon) = boxed.tray_icon_zh {
                let _ = DestroyIcon(icon);
            }
            if let Some(icon) = boxed.tray_icon_en
                && Some(icon) != boxed.tray_icon_zh
            {
                let _ = DestroyIcon(icon);
            }
            drop(boxed);
            DefWindowProcW(hwnd, msg, wparam, lparam)
        },
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

unsafe extern "system" fn menu_wnd_proc(
    menu_hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = unsafe { GetWindowLongPtrW(menu_hwnd, GWLP_USERDATA) } as *mut WindowState;
    if ptr.is_null() {
        return unsafe { DefWindowProcW(menu_hwnd, msg, wparam, lparam) };
    }

    match msg {
        WM_PAINT => {
            let state = unsafe { &*ptr };
            let mut ps = PAINTSTRUCT::default();
            unsafe {
                let _ = BeginPaint(menu_hwnd, &mut ps);
            }
            if let Ok(mut inner) = state.inner.try_borrow_mut() {
                inner.paint_menu(menu_hwnd);
            }
            unsafe {
                let _ = EndPaint(menu_hwnd, &ps);
            }
            LRESULT(0)
        }
        WM_ERASEBKGND => LRESULT(1),
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_MOUSEMOVE => {
            let state = unsafe { &*ptr };
            let changed = state.inner.try_borrow_mut().ok().is_some_and(|mut inner| {
                let Some(menu) = inner.cand_menu.as_mut() else {
                    return false;
                };
                if menu.hovered {
                    return false;
                }
                menu.hovered = true;
                true
            });
            if changed {
                let mut tme = TRACKMOUSEEVENT {
                    cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                    dwFlags: TME_LEAVE,
                    hwndTrack: menu_hwnd,
                    dwHoverTime: 0,
                };
                unsafe {
                    let _ = TrackMouseEvent(&mut tme);
                    let _ = InvalidateRect(Some(menu_hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_MOUSELEAVE => {
            let state = unsafe { &*ptr };
            let changed = state.inner.try_borrow_mut().ok().is_some_and(|mut inner| {
                let Some(menu) = inner.cand_menu.as_mut() else {
                    return false;
                };
                if !menu.hovered {
                    return false;
                }
                menu.hovered = false;
                true
            });
            if changed {
                unsafe {
                    let _ = InvalidateRect(Some(menu_hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            let state = unsafe { &*ptr };
            let action = state
                .inner
                .try_borrow_mut()
                .ok()
                .and_then(|mut inner| inner.cand_menu.take());
            unsafe {
                let _ = ShowWindow(menu_hwnd, SW_HIDE);
            }
            if let Some(act) = action
                && act.can_forget
            {
                let next_ui = state
                    .dispatcher
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .forget_active_candidate(act.index_in_page);
                let main_raw = state.hwnd_atomic.load(Ordering::Acquire);
                if let Some(ui) = next_ui
                    && main_raw != 0
                {
                    apply_ui_state(state, HWND(main_raw as *mut c_void), ui);
                }
            }
            LRESULT(0)
        }
        WM_RBUTTONUP => {
            let state = unsafe { &*ptr };
            hide_candidate_menu(state);
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(menu_hwnd, msg, wparam, lparam) },
    }
}

unsafe extern "system" fn toast_wnd_proc(
    toast_hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = unsafe { GetWindowLongPtrW(toast_hwnd, GWLP_USERDATA) } as *mut WindowState;
    if ptr.is_null() {
        return unsafe { DefWindowProcW(toast_hwnd, msg, wparam, lparam) };
    }

    match msg {
        WM_PAINT => {
            let state = unsafe { &*ptr };
            let mut ps = PAINTSTRUCT::default();
            unsafe {
                let _ = BeginPaint(toast_hwnd, &mut ps);
            }
            if let Ok(mut inner) = state.inner.try_borrow_mut() {
                inner.paint_toast(toast_hwnd);
            }
            unsafe {
                let _ = EndPaint(toast_hwnd, &ps);
            }
            LRESULT(0)
        }
        WM_TIMER => {
            if wparam.0 == TIMER_TOAST_HIDE {
                let state = unsafe { &*ptr };
                hide_mode_toast(state);
            }
            LRESULT(0)
        }
        WM_ERASEBKGND => LRESULT(1),
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        _ => unsafe { DefWindowProcW(toast_hwnd, msg, wparam, lparam) },
    }
}
