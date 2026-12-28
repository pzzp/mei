//! Windows Taskbar / Language Bar `中` / `英` input mode indicator button
//! (`ITfLangBarItemButton` + `ITfSource`, registered under `GUID_LBI_INPUTMODE`).
//!
//! Renders a crisp Win11-style `中` (blue) or `英` (slate) badge in the taskbar IME slot
//! and toggles between Chinese Pinyin and English direct keyboard input when clicked.

use std::ffi::c_void;
use std::ptr;
use std::rc::Rc;
use std::sync::Mutex;

use mei_ipc::InputModeWire;
use windows::Win32::Foundation::{COLORREF, E_FAIL, E_INVALIDARG, E_POINTER, POINT, RECT, TRUE};
use windows::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLIP_DEFAULT_PRECIS, CreateBitmap,
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DEFAULT_PITCH,
    DIB_RGB_COLORS, DT_CENTER, DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject, DrawTextW,
    FF_SWISS, FW_BOLD, HGDIOBJ, OUT_DEFAULT_PRECIS, SelectObject, SetBkMode, SetTextColor,
    TRANSPARENT,
};
use windows::Win32::UI::TextServices::{
    GUID_LBI_INPUTMODE, ITfLangBarItem_Impl, ITfLangBarItemButton, ITfLangBarItemButton_Impl,
    ITfLangBarItemSink, ITfMenu, ITfSource, ITfSource_Impl, TF_LANGBARITEMINFO, TF_LBI_CLK_LEFT,
    TF_LBI_ICON, TF_LBI_STYLE_BTN_BUTTON, TF_LBI_STYLE_SHOWNINTRAY, TF_LBI_TEXT, TF_LBI_TOOLTIP,
    TfLBIClick,
};
use windows::Win32::UI::WindowsAndMessaging::{CreateIconIndirect, HICON, ICONINFO};
use windows_core::{
    BOOL, BSTR, Error, GUID, HRESULT, IUnknown, Interface, PCWSTR, Ref, Result, implement,
};

use crate::guids::CLSID_MEI_TEXT_SERVICE;
use crate::{catch_unwind_res, dll_add_ref, dll_release, lock_or_recover};

const CONNECT_E_NOCONNECTION: HRESULT = HRESULT(0x8004_0200_u32 as i32);
const CONNECT_E_ADVISELIMIT: HRESULT = HRESULT(0x8004_0201_u32 as i32);
const SINK_COOKIE: u32 = 1;

/// Shared STA state between `MeiTextService` and its `MeiLangBarButton`.
pub struct LangBarState {
    pub mode: InputModeWire,
    sink: Option<ITfLangBarItemSink>,
    on_click: Option<Box<dyn Fn(InputModeWire)>>,
}

impl LangBarState {
    pub fn new(on_click: Box<dyn Fn(InputModeWire)>) -> Self {
        Self {
            mode: InputModeWire::Zh,
            sink: None,
            on_click: Some(on_click),
        }
    }

    pub fn detach_callback(&mut self) {
        self.on_click = None;
        self.sink = None;
    }

    /// Updates cached mode and returns the sink to notify *outside* the lock.
    pub fn set_mode_for_notify(&mut self, mode: InputModeWire) -> Option<ITfLangBarItemSink> {
        if self.mode == mode {
            return None;
        }
        self.mode = mode;
        self.sink.clone()
    }
}

pub fn notify_lang_bar_sink(sink: Option<ITfLangBarItemSink>) {
    if let Some(s) = sink {
        let _ = unsafe { s.OnUpdate(TF_LBI_ICON | TF_LBI_TEXT | TF_LBI_TOOLTIP) };
    }
}

#[implement(ITfLangBarItemButton, ITfSource)]
pub struct MeiLangBarButton {
    state: Rc<Mutex<LangBarState>>,
}

impl MeiLangBarButton {
    pub fn new(state: Rc<Mutex<LangBarState>>) -> Self {
        dll_add_ref();
        Self { state }
    }
}

impl Drop for MeiLangBarButton {
    fn drop(&mut self) {
        dll_release();
    }
}

impl ITfLangBarItem_Impl for MeiLangBarButton_Impl {
    fn GetInfo(&self, pinfo: *mut TF_LANGBARITEMINFO) -> Result<()> {
        catch_unwind_res(|| {
            if pinfo.is_null() {
                return Err(Error::from_hresult(E_POINTER));
            }
            let mut info = TF_LANGBARITEMINFO {
                clsidService: CLSID_MEI_TEXT_SERVICE,
                guidItem: GUID_LBI_INPUTMODE,
                dwStyle: TF_LBI_STYLE_BTN_BUTTON | TF_LBI_STYLE_SHOWNINTRAY,
                ulSort: 0,
                szDescription: [0u16; 32],
            };
            let desc = "mei 中/英输入模式";
            for (dst, src) in info.szDescription.iter_mut().take(31).zip(desc.encode_utf16()) {
                *dst = src;
            }
            unsafe { pinfo.write(info) };
            Ok(())
        })
    }

    fn GetStatus(&self) -> Result<u32> {
        catch_unwind_res(|| Ok(0))
    }

    fn Show(&self, _fshow: BOOL) -> Result<()> {
        Ok(())
    }

    fn GetTooltipString(&self) -> Result<BSTR> {
        catch_unwind_res(|| {
            let mode = lock_or_recover(&self.state).mode;
            let text = match mode {
                InputModeWire::Zh => "mei 输入法：中文拼音（按 Shift 或点击切换英文直接输入）",
                InputModeWire::En => "mei 输入法：英文直接输入（按 Shift 或点击切换中文拼音）",
            };
            Ok(BSTR::from(text))
        })
    }
}

impl ITfLangBarItemButton_Impl for MeiLangBarButton_Impl {
    fn OnClick(
        &self,
        click: TfLBIClick,
        _pt: &POINT,
        _prcarea: *const RECT,
    ) -> Result<()> {
        catch_unwind_res(|| {
            if click != TF_LBI_CLK_LEFT {
                return Ok(());
            }
            let (next_mode, sink) = {
                let mut st = lock_or_recover(&self.state);
                let next = match st.mode {
                    InputModeWire::Zh => InputModeWire::En,
                    InputModeWire::En => InputModeWire::Zh,
                };
                st.mode = next;
                (next, st.sink.clone())
            };
            // Trigger service callback outside `self.state` lock to stay deadlock-free.
            let cb_ptr: Option<*const dyn Fn(InputModeWire)> = {
                let st = lock_or_recover(&self.state);
                st.on_click.as_deref().map(|f| f as *const dyn Fn(InputModeWire))
            };
            if let Some(cb) = cb_ptr {
                // Safe: `on_click` lives inside `self.state` on this STA thread and is only
                // dropped during `Deactivate`, which cannot re-enter synchronously here.
                unsafe { (&*cb)(next_mode) };
            }
            notify_lang_bar_sink(sink);
            Ok(())
        })
    }

    fn InitMenu(&self, _pmenu: Ref<ITfMenu>) -> Result<()> {
        Ok(())
    }

    fn OnMenuSelect(&self, _wid: u32) -> Result<()> {
        Ok(())
    }

    fn GetIcon(&self) -> Result<HICON> {
        catch_unwind_res(|| {
            let mode = lock_or_recover(&self.state).mode;
            create_mode_icon(mode).ok_or_else(|| Error::from_hresult(E_FAIL))
        })
    }

    fn GetText(&self) -> Result<BSTR> {
        catch_unwind_res(|| {
            let mode = lock_or_recover(&self.state).mode;
            let text = match mode {
                InputModeWire::Zh => "中",
                InputModeWire::En => "英",
            };
            Ok(BSTR::from(text))
        })
    }
}

impl ITfSource_Impl for MeiLangBarButton_Impl {
    fn AdviseSink(&self, riid: *const GUID, punk: Ref<IUnknown>) -> Result<u32> {
        catch_unwind_res(|| {
            if riid.is_null() {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            if unsafe { *riid } != ITfLangBarItemSink::IID {
                return Err(Error::from_hresult(CONNECT_E_NOCONNECTION));
            }
            let sink: ITfLangBarItemSink = punk.ok()?.cast()?;
            let mut st = lock_or_recover(&self.state);
            if st.sink.is_some() {
                return Err(Error::from_hresult(CONNECT_E_ADVISELIMIT));
            }
            st.sink = Some(sink);
            Ok(SINK_COOKIE)
        })
    }

    fn UnadviseSink(&self, dwcookie: u32) -> Result<()> {
        catch_unwind_res(|| {
            if dwcookie != SINK_COOKIE {
                return Err(Error::from_hresult(CONNECT_E_NOCONNECTION));
            }
            let mut st = lock_or_recover(&self.state);
            if st.sink.is_none() {
                return Err(Error::from_hresult(CONNECT_E_NOCONNECTION));
            }
            st.sink = None;
            Ok(())
        })
    }
}

/// Renders a crisp 32x32 Win11-style rounded tile with white `"中"` (blue) or `"英"` (slate).
/// Caller (Windows LangBar) takes ownership of the returned `HICON`.
fn create_mode_icon(mode: InputModeWire) -> Option<HICON> {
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
            biHeight: -SIZE,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };

    unsafe {
        let mut bits_ptr: *mut c_void = ptr::null_mut();
        let hbm_color =
            CreateDIBSection(None, &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0).ok()?;
        if bits_ptr.is_null() {
            let _ = DeleteObject(HGDIOBJ(hbm_color.0));
            return None;
        }
        let pixels =
            std::slice::from_raw_parts_mut(bits_ptr.cast::<u8>(), (SIZE * SIZE * 4) as usize);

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
            let font_name: Vec<u16> = "Microsoft YaHei UI\0".encode_utf16().collect();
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
            let _ = SetTextColor(hdc, COLORREF(0x00FF_FFFF));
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

        // Restore alpha channel cleared by GDI DrawTextW.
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
