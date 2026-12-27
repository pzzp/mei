//! Minimalist Win11-style Direct2D + DirectWrite floating candidate window.
//!
//! Runs strictly on the main UI thread; pipe worker threads push snapshots via `UiHandle`.

use crate::dispatcher::ServerDispatcher;
use mei_ipc::{CandidateWindowState, InputModeWire, MAX_CANDIDATES_PER_PAGE};
use std::cell::RefCell;
use std::ffi::c_void;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use windows::Win32::Foundation::{
    GetLastError, D2DERR_RECREATE_TARGET, ERROR_CLASS_ALREADY_EXISTS, HINSTANCE, HWND, LPARAM,
    LRESULT, POINT, RECT, S_FALSE, S_OK, WPARAM,
};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_IGNORE, D2D1_COLOR_F, D2D1_PIXEL_FORMAT, D2D_RECT_F, D2D_SIZE_U,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1CreateFactory, ID2D1Factory, ID2D1HwndRenderTarget, ID2D1SolidColorBrush,
    D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT, D2D1_DRAW_TEXT_OPTIONS_NONE,
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_FEATURE_LEVEL_DEFAULT,
    D2D1_HWND_RENDER_TARGET_PROPERTIES, D2D1_PRESENT_OPTIONS_NONE, D2D1_RENDER_TARGET_PROPERTIES,
    D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1_RENDER_TARGET_USAGE_NONE, D2D1_ROUNDED_RECT,
};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteFontCollection, IDWriteTextFormat,
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_MEASURING_MODE_NATURAL,
    DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_METRICS,
    DWRITE_WORD_WRAPPING_NO_WRAP,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    BeginPaint, EndPaint, GetMonitorInfoW, InvalidateRect, MonitorFromRect, HMONITOR, MONITORINFO,
    MONITOR_DEFAULTTONEAREST, PAINTSTRUCT,
};
use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_APARTMENTTHREADED};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    GetDpiForMonitor, GetDpiForWindow, SetProcessDpiAwarenessContext,
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, MDT_EFFECTIVE_DPI,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYBD_EVENT_FLAGS, KEYEVENTF_KEYUP,
    VIRTUAL_KEY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW,
    GetWindowLongPtrW, LoadCursorW, PostMessageW, PostQuitMessage, RegisterClassExW,
    SetWindowLongPtrW, SetWindowPos, ShowWindow, TranslateMessage, CS_DROPSHADOW, GWLP_USERDATA,
    HWND_TOPMOST, IDC_ARROW, MA_NOACTIVATE, MSG, SWP_NOACTIVATE, SWP_SHOWWINDOW, SW_HIDE, WM_APP,
    WM_CLOSE, WM_DESTROY, WM_DPICHANGED, WM_ENDSESSION, WM_ERASEBKGND, WM_LBUTTONDOWN,
    WM_MOUSEACTIVATE, WM_NCDESTROY, WM_PAINT, WM_QUERYENDSESSION, WNDCLASSEXW, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};
use windows_core::{BOOL, PCWSTR};

const WM_MEI_UPDATE_UI: u32 = WM_APP + 1;

const PAD_X: f32 = 10.0;
const PAD_Y: f32 = 7.0;
const ROW_GAP: f32 = 5.0;
const HEADER_GAP: f32 = 12.0;
const META_GAP: f32 = 6.0;
const BADGE_PAD_X: f32 = 5.0;
const BADGE_PAD_Y: f32 = 1.5;
const ITEM_PAD_X: f32 = 7.0;
const ITEM_PAD_Y: f32 = 3.5;
const ITEM_GAP: f32 = 4.0;
const NUM_TEXT_GAP: f32 = 4.0;
const MIN_WIDTH_DIP: f32 = 120.0;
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
const COLOR_SEP: D2D1_COLOR_F = rgb(0xEBEFF4);
const COLOR_TEXT: D2D1_COLOR_F = rgb(0x1B1F23);
const COLOR_MUTED: D2D1_COLOR_F = rgb(0x6E7781);
const COLOR_ACCENT: D2D1_COLOR_F = rgb(0x005FB8);
const COLOR_HIGHLIGHT_BG: D2D1_COLOR_F = rgb(0xE3F0FC);
const COLOR_HIGHLIGHT_BORDER: D2D1_COLOR_F = rgb(0xA6CCF0);
const COLOR_BADGE_ZH_BG: D2D1_COLOR_F = rgb(0xEBF3FC);
const COLOR_BADGE_EN_BG: D2D1_COLOR_F = rgb(0xF0F2F5);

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
    pub fn post_state(&self, state: CandidateWindowState) {
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = state;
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

/// Owns the Win32 popup window and COM lifetime on the main UI thread.
pub struct CandidateWindow {
    hwnd: HWND,
    handle: UiHandle,
    com_initialized: bool,
}

impl CandidateWindow {
    /// Initializes Per-Monitor DPI v2, Direct2D/DirectWrite factories, and creates the hidden popup.
    pub fn create(
        dispatcher: Arc<Mutex<ServerDispatcher>>,
        shutdown: Arc<AtomicBool>,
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
            let preedit_fmt = create_text_format(&dwrite, font_family, 14.0, DWRITE_FONT_WEIGHT_NORMAL)?;
            let cand_fmt = create_text_format(&dwrite, font_family, 15.0, DWRITE_FONT_WEIGHT_NORMAL)?;
            let meta_fmt =
                create_text_format(&dwrite, font_family, 11.5, DWRITE_FONT_WEIGHT_SEMI_BOLD)?;
            unsafe {
                let _ = meta_fmt.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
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

            let title = to_wide("Mei");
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

            let state = Box::new(WindowState {
                hwnd_atomic,
                shared_state,
                dispatcher,
                shutdown,
                inner: RefCell::new(RenderState {
                    d2d,
                    dwrite,
                    preedit_fmt,
                    cand_fmt,
                    meta_fmt,
                    render: None,
                    dpi: initial_dpi,
                    phys_size: (1, 1),
                    current: CandidateWindowState::default(),
                    layout: None,
                    hit_rects: Vec::new(),
                }),
            });
            unsafe {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, Box::into_raw(state) as isize);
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
    sep: ID2D1SolidColorBrush,
    text: ID2D1SolidColorBrush,
    muted: ID2D1SolidColorBrush,
    accent: ID2D1SolidColorBrush,
    highlight_bg: ID2D1SolidColorBrush,
    highlight_border: ID2D1SolidColorBrush,
    badge_zh_bg: ID2D1SolidColorBrush,
    badge_en_bg: ID2D1SolidColorBrush,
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
    preedit_u16: Vec<u16>,
    preedit_rect: D2D_RECT_F,
    badge_u16: Vec<u16>,
    badge_rect: D2D_RECT_F,
    badge_is_zh: bool,
    page_u16: Vec<u16>,
    page_rect: D2D_RECT_F,
    sep_y: f32,
    items: Vec<CandidateLayoutItem>,
}

struct RenderState {
    d2d: ID2D1Factory,
    dwrite: IDWriteFactory,
    preedit_fmt: IDWriteTextFormat,
    cand_fmt: IDWriteTextFormat,
    meta_fmt: IDWriteTextFormat,
    render: Option<RenderResources>,
    dpi: u32,
    phys_size: (u32, u32),
    current: CandidateWindowState,
    layout: Option<PopupLayout>,
    hit_rects: Vec<D2D_RECT_F>,
}

struct WindowState {
    hwnd_atomic: Arc<AtomicIsize>,
    shared_state: Arc<Mutex<CandidateWindowState>>,
    dispatcher: Arc<Mutex<ServerDispatcher>>,
    shutdown: Arc<AtomicBool>,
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
        let preedit_u16: Vec<u16> = state.preedit_text.encode_utf16().collect();
        let (preedit_w, preedit_h) = measure_text(&self.dwrite, &self.preedit_fmt, &preedit_u16);

        let badge_is_zh = state.input_mode == InputModeWire::Zh;
        let badge_u16: Vec<u16> = (if badge_is_zh { "中" } else { "En" })
            .encode_utf16()
            .collect();
        let (badge_tw, badge_th) = measure_text(&self.dwrite, &self.meta_fmt, &badge_u16);
        let badge_w = (badge_tw + BADGE_PAD_X * 2.0).max(22.0);
        let badge_h = (badge_th + BADGE_PAD_Y * 2.0).max(17.0);

        let page_u16: Vec<u16> = if state.page_count > 0 {
            format!("{}/{}", state.page + 1, state.page_count)
                .encode_utf16()
                .collect()
        } else {
            Vec::new()
        };
        let (page_w, page_h) = measure_text(&self.dwrite, &self.meta_fmt, &page_u16);

        let top_row_h = preedit_h.max(badge_h).max(page_h).max(18.0);
        let meta_w = badge_w + if page_w > 0.0 { META_GAP + page_w } else { 0.0 };
        let top_row_w = preedit_w + HEADER_GAP + meta_w;

        let mut measured_items = Vec::with_capacity(state.items.len().min(MAX_CANDIDATES_PER_PAGE));
        let mut cand_row_w = 0.0f32;
        let mut cand_row_h = 0.0f32;
        for (i, text) in state.items.iter().take(MAX_CANDIDATES_PER_PAGE).enumerate() {
            let num_u16 = [u16::from(b'1') + i as u16];
            let (num_w, num_h) = measure_text(&self.dwrite, &self.cand_fmt, &num_u16);
            let text_u16: Vec<u16> = text.encode_utf16().collect();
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

        let width_dip = (top_row_w.max(cand_row_w) + PAD_X * 2.0).max(MIN_WIDTH_DIP);
        let sep_y = PAD_Y + top_row_h + ROW_GAP;
        let cand_top = sep_y + 1.0 + ROW_GAP;
        let height_dip = if measured_items.is_empty() {
            PAD_Y + top_row_h + PAD_Y
        } else {
            cand_top + cand_row_h + PAD_Y
        };

        let right_edge = width_dip - PAD_X;
        let page_left = if page_w > 0.0 {
            right_edge - page_w
        } else {
            right_edge
        };
        let page_rect = D2D_RECT_F {
            left: page_left,
            top: PAD_Y,
            right: right_edge + 1.0,
            bottom: PAD_Y + top_row_h,
        };
        let badge_right = if page_w > 0.0 {
            page_left - META_GAP
        } else {
            right_edge
        };
        let badge_top = PAD_Y + (top_row_h - badge_h) * 0.5;
        let badge_rect = D2D_RECT_F {
            left: badge_right - badge_w,
            top: badge_top,
            right: badge_right,
            bottom: badge_top + badge_h,
        };
        let preedit_rect = D2D_RECT_F {
            left: PAD_X,
            top: PAD_Y,
            right: (PAD_X + preedit_w + 2.0).min(badge_rect.left - 4.0),
            bottom: PAD_Y + top_row_h,
        };

        let mut items = Vec::with_capacity(measured_items.len());
        let mut x = PAD_X;
        for (num_u16, num_w, text_u16, text_w, item_w, highlighted) in measured_items {
            let rect = D2D_RECT_F {
                left: x,
                top: cand_top,
                right: x + item_w,
                bottom: cand_top + cand_row_h,
            };
            let num_left = x + ITEM_PAD_X;
            let num_rect = D2D_RECT_F {
                left: num_left,
                top: cand_top,
                right: num_left + num_w + 1.0,
                bottom: cand_top + cand_row_h,
            };
            let text_left = num_left + num_w + NUM_TEXT_GAP;
            let text_rect = D2D_RECT_F {
                left: text_left,
                top: cand_top,
                right: text_left + text_w + 2.0,
                bottom: cand_top + cand_row_h,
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

        PopupLayout {
            width_dip,
            height_dip,
            preedit_u16,
            preedit_rect,
            badge_u16,
            badge_rect,
            badge_is_zh,
            page_u16,
            page_rect,
            sep_y,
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
            sep: brush(COLOR_SEP)?,
            text: brush(COLOR_TEXT)?,
            muted: brush(COLOR_MUTED)?,
            accent: brush(COLOR_ACCENT)?,
            highlight_bg: brush(COLOR_HIGHLIGHT_BG)?,
            highlight_border: brush(COLOR_HIGHLIGHT_BORDER)?,
            badge_zh_bg: brush(COLOR_BADGE_ZH_BG)?,
            badge_en_bg: brush(COLOR_BADGE_EN_BG)?,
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

            if !layout.preedit_u16.is_empty() {
                target.DrawText(
                    &layout.preedit_u16,
                    &self.preedit_fmt,
                    &layout.preedit_rect,
                    &res.text,
                    D2D1_DRAW_TEXT_OPTIONS_NONE,
                    DWRITE_MEASURING_MODE_NATURAL,
                );
            }

            let badge_rr = D2D1_ROUNDED_RECT {
                rect: layout.badge_rect,
                radiusX: 4.0,
                radiusY: 4.0,
            };
            let (badge_bg, badge_fg) = if layout.badge_is_zh {
                (&res.badge_zh_bg, &res.accent)
            } else {
                (&res.badge_en_bg, &res.muted)
            };
            target.FillRoundedRectangle(&badge_rr, badge_bg);
            target.DrawText(
                &layout.badge_u16,
                &self.meta_fmt,
                &layout.badge_rect,
                badge_fg,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
                DWRITE_MEASURING_MODE_NATURAL,
            );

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

            if !layout.items.is_empty() {
                let sep_rect = D2D_RECT_F {
                    left: PAD_X,
                    top: layout.sep_y,
                    right: layout.width_dip - PAD_X,
                    bottom: layout.sep_y + 1.0,
                };
                target.FillRectangle(&sep_rect, &res.sep);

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

/// Computes popup screen rect, updates layout/hit rects, then moves or hides `hwnd`
/// without holding a `RefCell` borrow across re-entrant Win32 calls.
fn apply_ui_state(state: &WindowState, hwnd: HWND, next: CandidateWindowState) {
    let placement = {
        let Ok(mut inner) = state.inner.try_borrow_mut() else {
            return;
        };
        inner.current = next;
        if !inner.current.visible {
            inner.layout = None;
            inner.hit_rects.clear();
            None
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
            Some((x, y, phys_w, phys_h))
        }
    };

    match placement {
        None => unsafe {
            let _ = ShowWindow(hwnd, SW_HIDE);
        },
        Some((x, y, w, h)) => unsafe {
            let _ = SetWindowPos(
                hwnd,
                Some(HWND_TOPMOST),
                x,
                y,
                w,
                h,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
            let _ = InvalidateRect(Some(hwnd), None, false);
        },
    }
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

    match msg {
        WM_MEI_UPDATE_UI => {
            let state = unsafe { &*ptr };
            let next = state
                .shared_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            apply_ui_state(state, hwnd, next);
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
            let hit = state.inner.try_borrow().ok().and_then(|inner| {
                let px = (lparam.0 & 0xFFFF) as i16 as f32;
                let py = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
                let scale = inner.dpi as f32 / 96.0;
                let x = px / scale;
                let y = py / scale;
                inner
                    .hit_rects
                    .iter()
                    .position(|r| x >= r.left && x <= r.right && y >= r.top && y <= r.bottom)
            });
            if let Some(idx) = hit {
                send_synthetic_digit(idx);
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
            unsafe { &*ptr }.hwnd_atomic.store(0, Ordering::Release);
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        WM_NCDESTROY => {
            unsafe {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                let boxed = Box::from_raw(ptr);
                boxed.hwnd_atomic.store(0, Ordering::Release);
                drop(boxed);
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}
