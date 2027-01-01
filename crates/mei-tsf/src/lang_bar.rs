//! Windows Taskbar / Language Bar `中` / `英` input mode indicator button
//! (`ITfLangBarItemButton` + `ITfSource`, registered under `GUID_LBI_INPUTMODE`).
//!
//! Renders a native Win11 theme-adaptive monochrome `"中"` / `"英"` glyph
//! (`TF_LBI_STYLE_TEXTCOLORICON`) directly in the taskbar IME slot:
//! - Left-click toggles Chinese Pinyin <-> English direct keyboard input.
//! - Right-click opens the full native IME menu (mode, Emoji panel, paging, page size,
//!   fuzzy pinyin, punctuation, config directory, exit).

use std::ffi::c_void;
use std::ptr;
use std::rc::Rc;
use std::sync::Mutex;

use mei_ipc::{FuzzyWire, InputModeWire, LmBackendWire, MenuStateWire, PageKeysWire, menu_cmd};
use windows::Win32::Foundation::{COLORREF, E_FAIL, E_INVALIDARG, E_POINTER, POINT, RECT, TRUE};
use windows::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLIP_DEFAULT_PRECIS, CreateBitmap,
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DEFAULT_PITCH,
    DIB_RGB_COLORS, DT_CENTER, DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject, DrawTextW,
    FF_SWISS, FW_SEMIBOLD, HBITMAP, HGDIOBJ, OUT_DEFAULT_PRECIS, SelectObject, SetBkMode,
    SetTextColor, TRANSPARENT,
};
use windows::Win32::UI::TextServices::{
    GUID_LBI_INPUTMODE, ITfLangBarItem_Impl, ITfLangBarItemButton, ITfLangBarItemButton_Impl,
    ITfLangBarItemSink, ITfMenu, ITfSource, ITfSource_Impl, TF_LANGBARITEMINFO, TF_LBI_CLK_LEFT,
    TF_LBI_CLK_RIGHT, TF_LBI_ICON, TF_LBI_STATUS, TF_LBI_STATUS_HIDDEN, TF_LBI_STYLE_BTN_BUTTON,
    TF_LBI_STYLE_BTN_MENU, TF_LBI_STYLE_SHOWNINTRAY, TF_LBI_STYLE_TEXTCOLORICON, TF_LBI_TEXT,
    TF_LBI_TOOLTIP, TF_LBMENUF_CHECKED, TF_LBMENUF_GRAYED, TF_LBMENUF_RADIOCHECKED,
    TF_LBMENUF_SEPARATOR, TF_LBMENUF_SUBMENU, TfLBIClick,
};
use windows::Win32::UI::WindowsAndMessaging::{CreateIconIndirect, HICON, ICONINFO};
use windows_core::{
    BOOL, BSTR, Error, GUID, HRESULT, IUnknown, Interface, PCWSTR, Ref, Result, implement,
};

use crate::guids::CLSID_MEI_TEXT_SERVICE;
use crate::{catch_unwind_res, dll_add_ref, dll_release, lock_or_recover};

const CONNECT_E_NOCONNECTION: HRESULT = HRESULT(0x8004_0200_u32 as i32);

/// Callbacks bridging `MeiLangBarButton` back to `MeiTextService` via weak state.
pub struct LangBarCallbacks {
    pub on_set_mode: Box<dyn Fn(InputModeWire)>,
    pub on_get_menu_state: Box<dyn Fn() -> MenuStateWire>,
    pub on_menu_cmd: Box<dyn Fn(u32)>,
    pub on_open_menu: Box<dyn Fn(i32, i32)>,
}

/// Shared STA state between `MeiTextService` and its `MeiLangBarButton`.
///
/// Tracks multiple `ITfLangBarItemSink` subscribers because on Windows 11 both
/// `msctf.dll` and the Taskbar InputIndicator register sinks independently.
pub struct LangBarState {
    pub mode: InputModeWire,
    status: u32,
    sinks: Vec<(u32, ITfLangBarItemSink)>,
    next_cookie: u32,
    callbacks: Option<Rc<LangBarCallbacks>>,
}

impl LangBarState {
    pub fn new(callbacks: LangBarCallbacks) -> Self {
        Self {
            mode: InputModeWire::Zh,
            status: 0,
            sinks: Vec::new(),
            next_cookie: 1,
            callbacks: Some(Rc::new(callbacks)),
        }
    }

    pub fn detach_callback(&mut self) {
        self.callbacks = None;
        self.sinks.clear();
    }

    /// Updates cached mode and returns all subscribed sinks to notify *outside* the lock.
    pub fn set_mode_for_notify(&mut self, mode: InputModeWire) -> Vec<ITfLangBarItemSink> {
        if self.mode == mode {
            return Vec::new();
        }
        self.mode = mode;
        self.sinks.iter().map(|(_, s)| s.clone()).collect()
    }
}

pub fn notify_lang_bar_sinks(sinks: Vec<ITfLangBarItemSink>) {
    let flags = TF_LBI_ICON | TF_LBI_TEXT | TF_LBI_TOOLTIP | TF_LBI_STATUS;
    for s in sinks {
        let _ = unsafe { s.OnUpdate(flags) };
    }
}

fn add_tf_item(menu: &ITfMenu, id: u32, label: &str, flags: u32) {
    let utf16: Vec<u16> = label.encode_utf16().collect();
    unsafe {
        let _ = menu.AddMenuItem(
            id,
            flags,
            HBITMAP::default(),
            HBITMAP::default(),
            &utf16,
            ptr::null_mut(),
        );
    }
}

fn add_tf_separator(menu: &ITfMenu) {
    unsafe {
        let _ = menu.AddMenuItem(
            0,
            TF_LBMENUF_SEPARATOR,
            HBITMAP::default(),
            HBITMAP::default(),
            &[],
            ptr::null_mut(),
        );
    }
}

fn add_tf_submenu(menu: &ITfMenu, label: &str) -> Option<ITfMenu> {
    let utf16: Vec<u16> = label.encode_utf16().collect();
    let mut sub: Option<ITfMenu> = None;
    let res = unsafe {
        menu.AddMenuItem(
            0,
            TF_LBMENUF_SUBMENU,
            HBITMAP::default(),
            HBITMAP::default(),
            &utf16,
            &mut sub,
        )
    };
    if res.is_ok() { sub } else { None }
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
                dwStyle: TF_LBI_STYLE_BTN_BUTTON
                    | TF_LBI_STYLE_BTN_MENU
                    | TF_LBI_STYLE_SHOWNINTRAY
                    | TF_LBI_STYLE_TEXTCOLORICON,
                ulSort: 0,
                szDescription: [0u16; 32],
            };
            let desc = "MEI 中/英输入模式";
            for (dst, src) in info.szDescription.iter_mut().take(31).zip(desc.encode_utf16()) {
                *dst = src;
            }
            unsafe { pinfo.write(info) };
            Ok(())
        })
    }

    fn GetStatus(&self) -> Result<u32> {
        catch_unwind_res(|| Ok(lock_or_recover(&self.state).status))
    }

    fn Show(&self, fshow: BOOL) -> Result<()> {
        catch_unwind_res(|| {
            let sinks = {
                let mut st = lock_or_recover(&self.state);
                let prev = st.status;
                if fshow.as_bool() {
                    st.status &= !TF_LBI_STATUS_HIDDEN;
                } else {
                    st.status |= TF_LBI_STATUS_HIDDEN;
                }
                if st.status != prev {
                    st.sinks.iter().map(|(_, s)| s.clone()).collect()
                } else {
                    Vec::new()
                }
            };
            notify_lang_bar_sinks(sinks);
            Ok(())
        })
    }

    fn GetTooltipString(&self) -> Result<BSTR> {
        catch_unwind_res(|| {
            let mode = lock_or_recover(&self.state).mode;
            let text = match mode {
                InputModeWire::Zh => "MEI 输入法：中文拼音（左键/Shift 切换中英，右键打开菜单）",
                InputModeWire::En => "MEI 输入法：英文直接输入（左键/Shift 切换中英，右键打开菜单）",
            };
            Ok(BSTR::from(text))
        })
    }
}

impl ITfLangBarItemButton_Impl for MeiLangBarButton_Impl {
    fn OnClick(
        &self,
        click: TfLBIClick,
        pt: &POINT,
        _prcarea: *const RECT,
    ) -> Result<()> {
        catch_unwind_res(|| {
            if click == TF_LBI_CLK_LEFT {
                let callbacks = lock_or_recover(&self.state).callbacks.clone();
                // Read authoritative live mode from server before toggling so clicking
                // always flips the actual active mode even after another window pressed Shift.
                let cur_mode = match callbacks.as_ref() {
                    Some(cb) => (cb.on_get_menu_state)().input_mode,
                    None => lock_or_recover(&self.state).mode,
                };
                let next_mode = match cur_mode {
                    InputModeWire::Zh => InputModeWire::En,
                    InputModeWire::En => InputModeWire::Zh,
                };
                let sinks = {
                    let mut st = lock_or_recover(&self.state);
                    st.mode = next_mode;
                    st.sinks.iter().map(|(_, s)| s.clone()).collect()
                };
                if let Some(cb) = callbacks {
                    (cb.on_set_mode)(next_mode);
                }
                notify_lang_bar_sinks(sinks);
            } else if click == TF_LBI_CLK_RIGHT {
                let callbacks = lock_or_recover(&self.state).callbacks.clone();
                if let Some(cb) = callbacks {
                    (cb.on_open_menu)(pt.x, pt.y);
                }
            }
            Ok(())
        })
    }

    fn InitMenu(&self, pmenu: Ref<ITfMenu>) -> Result<()> {
        catch_unwind_res(|| {
            let Ok(menu) = pmenu.ok() else {
                return Ok(());
            };
            let callbacks = lock_or_recover(&self.state).callbacks.clone();
            let ms = match callbacks {
                Some(cb) => (cb.on_get_menu_state)(),
                None => MenuStateWire {
                    input_mode: lock_or_recover(&self.state).mode,
                    ..MenuStateWire::default()
                },
            };

            add_tf_item(
                menu,
                menu_cmd::MODE_ZH,
                "中文拼音模式  (Shift)",
                if ms.input_mode == InputModeWire::Zh {
                    TF_LBMENUF_RADIOCHECKED
                } else {
                    0
                },
            );
            add_tf_item(
                menu,
                menu_cmd::MODE_EN,
                "英文直接输入模式  (Shift)",
                if ms.input_mode == InputModeWire::En {
                    TF_LBMENUF_RADIOCHECKED
                } else {
                    0
                },
            );
            add_tf_separator(menu);
            add_tf_item(menu, menu_cmd::OPEN_EMOJI, "😀 Emoji / 符号面板", 0);
            add_tf_separator(menu);

            if let Some(sub) = add_tf_submenu(menu, "翻页快捷键") {
                add_tf_item(
                    &sub,
                    menu_cmd::PAGE_COMMA_PERIOD,
                    "逗号 / 句号  (, / .)",
                    if ms.page_keys == PageKeysWire::CommaPeriod {
                        TF_LBMENUF_RADIOCHECKED
                    } else {
                        0
                    },
                );
                add_tf_item(
                    &sub,
                    menu_cmd::PAGE_MINUS_EQUAL,
                    "减号 / 等号  (- / =)",
                    if ms.page_keys == PageKeysWire::MinusEqual {
                        TF_LBMENUF_RADIOCHECKED
                    } else {
                        0
                    },
                );
                add_tf_item(
                    &sub,
                    menu_cmd::PAGE_BOTH,
                    "两者同时启用  (,/. 与 -/=)",
                    if ms.page_keys == PageKeysWire::Both {
                        TF_LBMENUF_RADIOCHECKED
                    } else {
                        0
                    },
                );
            }

            if let Some(sub) = add_tf_submenu(menu, "每页候选数") {
                add_tf_item(
                    &sub,
                    menu_cmd::SIZE_5,
                    "5 个",
                    if ms.page_size == 5 {
                        TF_LBMENUF_RADIOCHECKED
                    } else {
                        0
                    },
                );
                add_tf_item(
                    &sub,
                    menu_cmd::SIZE_7,
                    "7 个",
                    if ms.page_size == 7 {
                        TF_LBMENUF_RADIOCHECKED
                    } else {
                        0
                    },
                );
                add_tf_item(
                    &sub,
                    menu_cmd::SIZE_9,
                    "9 个",
                    if ms.page_size == 9 {
                        TF_LBMENUF_RADIOCHECKED
                    } else {
                        0
                    },
                );
            }

            if let Some(sub) = add_tf_submenu(menu, "模糊音") {
                add_tf_item(
                    &sub,
                    menu_cmd::FUZZY_NONE,
                    "关闭",
                    if ms.fuzzy == FuzzyWire::None {
                        TF_LBMENUF_RADIOCHECKED
                    } else {
                        0
                    },
                );
                add_tf_item(
                    &sub,
                    menu_cmd::FUZZY_COMMON,
                    "常用 (zh/z, ch/c, sh/s, in/ing...)",
                    if ms.fuzzy == FuzzyWire::Common {
                        TF_LBMENUF_RADIOCHECKED
                    } else {
                        0
                    },
                );
                add_tf_item(
                    &sub,
                    menu_cmd::FUZZY_ALL,
                    "全部",
                    if ms.fuzzy == FuzzyWire::All {
                        TF_LBMENUF_RADIOCHECKED
                    } else {
                        0
                    },
                );
            }

            if let Some(sub) = add_tf_submenu(menu, "语言模型") {
                add_tf_item(
                    &sub,
                    menu_cmd::LM_NGRAM,
                    "3-gram 统计模型 (默认)",
                    if ms.lm_backend == LmBackendWire::Ngram {
                        TF_LBMENUF_RADIOCHECKED
                    } else {
                        0
                    },
                );
                let (neural_label, neural_flags) = if ms.neural_available {
                    (
                        "Mei-15M 神经语言模型",
                        if ms.lm_backend == LmBackendWire::Neural {
                            TF_LBMENUF_RADIOCHECKED
                        } else {
                            0
                        },
                    )
                } else {
                    ("Mei-15M 神经语言模型 (未安装 zh_neural.gguf)", TF_LBMENUF_GRAYED)
                };
                add_tf_item(&sub, menu_cmd::LM_NEURAL, neural_label, neural_flags);
            }

            add_tf_separator(menu);
            add_tf_item(
                menu,
                menu_cmd::FULL_PUNCT,
                "中文全角标点",
                if ms.full_width_punct {
                    TF_LBMENUF_CHECKED
                } else {
                    0
                },
            );
            add_tf_separator(menu);
            add_tf_item(menu, menu_cmd::OPEN_CONFIG_DIR, "打开配置与词库目录...", 0);
            add_tf_separator(menu);
            add_tf_item(menu, menu_cmd::EXIT, "退出 MEI 输入法", 0);
            Ok(())
        })
    }

    fn OnMenuSelect(&self, wid: u32) -> Result<()> {
        catch_unwind_res(|| {
            let (callbacks, sinks) = {
                let mut st = lock_or_recover(&self.state);
                let sinks = match wid {
                    menu_cmd::MODE_ZH => st.set_mode_for_notify(InputModeWire::Zh),
                    menu_cmd::MODE_EN => st.set_mode_for_notify(InputModeWire::En),
                    _ => Vec::new(),
                };
                (st.callbacks.clone(), sinks)
            };
            if let Some(cb) = callbacks {
                (cb.on_menu_cmd)(wid);
            }
            notify_lang_bar_sinks(sinks);
            Ok(())
        })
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
            let cookie = st.next_cookie;
            st.next_cookie = st.next_cookie.wrapping_add(1).max(1);
            st.sinks.push((cookie, sink));
            Ok(cookie)
        })
    }

    fn UnadviseSink(&self, dwcookie: u32) -> Result<()> {
        catch_unwind_res(|| {
            let mut st = lock_or_recover(&self.state);
            let Some(pos) = st.sinks.iter().position(|(c, _)| *c == dwcookie) else {
                return Err(Error::from_hresult(CONNECT_E_NOCONNECTION));
            };
            st.sinks.swap_remove(pos);
            Ok(())
        })
    }
}

/// Renders a crisp 32x32 monochrome alpha-masked `"中"` or `"英"` glyph for
/// `TF_LBI_STYLE_TEXTCOLORICON`, so Windows 11 automatically tints it to match the
/// Light or Dark taskbar text color (identical to native Microsoft Pinyin).
fn create_mode_icon(mode: InputModeWire) -> Option<HICON> {
    const SIZE: i32 = 32;
    let label_str = match mode {
        InputModeWire::Zh => "中",
        InputModeWire::En => "英",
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
        pixels.fill(0);

        let hdc = CreateCompatibleDC(None);
        if !hdc.is_invalid() {
            let old_bmp = SelectObject(hdc, HGDIOBJ(hbm_color.0));
            let font_name: Vec<u16> = "Microsoft YaHei UI\0".encode_utf16().collect();
            let hfont = CreateFontW(
                -24,
                0,
                0,
                0,
                FW_SEMIBOLD.0 as i32,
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

        // Convert grayscale white-on-black rasterization into clean premultiplied ARGB
        // alpha mask so Windows `TF_LBI_STYLE_TEXTCOLORICON` tints the glyph smoothly.
        for chunk in pixels.chunks_exact_mut(4) {
            let luma = chunk[0].max(chunk[1]).max(chunk[2]);
            chunk[0] = luma;
            chunk[1] = luma;
            chunk[2] = luma;
            chunk[3] = luma;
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
