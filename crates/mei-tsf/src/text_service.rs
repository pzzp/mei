//! Core Windows TSF Text Input Processor (`MeiTextService`).
//!
//! Never holds internal mutexes across TSF COM callbacks (`RequestEditSession`,
//! `Advise*`, `Unadvise*`, etc.) to stay strictly deadlock-free under STA re-entrancy.

use std::rc::Rc;
use std::sync::{Arc, Mutex};

use mei_ipc::{InputModeWire, KeyModifiers, KeyResponse, MenuStateWire, menu_cmd};
use windows::Win32::Foundation::{E_INVALIDARG, FALSE, LPARAM, TRUE, WPARAM};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::System::Variant::{VARIANT, VT_I4};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, GetKeyboardState, ToUnicode, VK_BACK, VK_CAPITAL, VK_CONTROL, VK_LBUTTON,
    VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_LWIN, VK_MBUTTON, VK_MENU, VK_RBUTTON, VK_RCONTROL,
    VK_RMENU, VK_RSHIFT, VK_RWIN, VK_SHIFT,
};
use windows::Win32::UI::TextServices::{
    CLSID_TF_CategoryMgr, GUID_COMPARTMENT_EMPTYCONTEXT,
    GUID_COMPARTMENT_KEYBOARD_DISABLED, GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION,
    GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, IEnumTfDisplayAttributeInfo, ITfCategoryMgr,
    ITfCompartmentMgr, ITfComposition, ITfCompositionSink, ITfCompositionSink_Impl, ITfContext,
    ITfDisplayAttributeInfo, ITfDisplayAttributeProvider, ITfDisplayAttributeProvider_Impl,
    ITfDocumentMgr, ITfEditSession, ITfKeyEventSink, ITfKeyEventSink_Impl, ITfKeystrokeMgr,
    ITfLangBarItemButton, ITfLangBarItemMgr, ITfSource, ITfTextInputProcessor_Impl,
    ITfTextInputProcessorEx, ITfTextInputProcessorEx_Impl, ITfThreadMgr, ITfThreadMgrEventSink,
    ITfThreadMgrEventSink_Impl, ITfUIElement, ITfUIElementMgr, TF_CONVERSIONMODE_ALPHANUMERIC,
    TF_CONVERSIONMODE_NATIVE, TF_ES_ASYNCDONTCARE, TF_ES_READWRITE, TF_ES_SYNC, TF_INVALID_COOKIE,
    TF_TMAE_UIELEMENTENABLEDONLY,
};
use windows_core::{BOOL, Error, GUID, IUnknown, IUnknownImpl, Interface, Ref, Result, implement};

use crate::display_attr::{MeiDisplayAttributeInfo, MeiEnumDisplayAttributeInfo};
use crate::edit_session::{ApplyKeyEditSession, TF_INVALID_GUIDATOM};
use crate::guids::{GUID_MEI_DISPLAY_ATTR_INPUT, GUID_MEI_DISPLAY_ATTR_LOCKED};
use crate::ipc_client::IpcClient;
use crate::lang_bar::{LangBarCallbacks, LangBarState, MeiLangBarButton, notify_lang_bar_sinks};
use crate::ui_element::{CandidateSnapshot, MeiCandidateListUIElement};
use crate::{catch_unwind_bool, catch_unwind_res, dll_add_ref, dll_release, lock_or_recover};

#[inline]
fn is_shift_vk(vk: u16) -> bool {
    vk == VK_SHIFT.0 || vk == VK_LSHIFT.0 || vk == VK_RSHIFT.0
}

#[inline]
fn is_any_mouse_button_down() -> bool {
    unsafe {
        GetKeyState(VK_LBUTTON.0 as i32) < 0
            || GetKeyState(VK_RBUTTON.0 as i32) < 0
            || GetKeyState(VK_MBUTTON.0 as i32) < 0
    }
}

struct ServiceState {
    thread_mgr: Option<ITfThreadMgr>,
    lang_bar_mgr: Option<ITfLangBarItemMgr>,
    lang_bar_btn: Option<ITfLangBarItemButton>,
    lang_bar_state: Option<Rc<Mutex<LangBarState>>>,
    ui_element_mgr: Option<ITfUIElementMgr>,
    ui_element: Option<ITfUIElement>,
    ui_element_id: Option<u32>,
    ui_less: bool,
    client_id: u32,
    thread_mgr_sink_cookie: u32,
    input_atom: u32,
    locked_atom: u32,
    /// Last `InputModeWire` already pushed to TSF compartments & LangBar so repeated
    /// keystrokes never spam cross-process COM `SetValue` notifications.
    synced_mode: Option<InputModeWire>,
    /// Set when `OnTestKeyUp(VK_SHIFT)` already executed the bare-Shift toggle so the
    /// immediately following `OnKeyUp(VK_SHIFT)` returns `TRUE` with zero extra IPC.
    shift_up_handled: bool,
    /// Stashed `KeyResponse` computed in `OnTestKeyDown` (`test_only: false`) so `OnKeyDown`
    /// applies the document edit session strictly in `OnKeyDown` with zero second IPC.
    pending_key_response: Option<(u16, KeyResponse)>,
    /// Last popup anchor `(left, top, bottom, dpi)` sent via `UpdateCaretRect` during the
    /// active composition; suppresses redundant IPCs & repaints when only `right` grows.
    last_caret_anchor: Option<(i32, i32, i32, u32)>,
    ipc: IpcClient,
}

impl Default for ServiceState {
    fn default() -> Self {
        Self {
            thread_mgr: None,
            lang_bar_mgr: None,
            lang_bar_btn: None,
            lang_bar_state: None,
            ui_element_mgr: None,
            ui_element: None,
            ui_element_id: None,
            ui_less: false,
            client_id: 0,
            thread_mgr_sink_cookie: TF_INVALID_COOKIE,
            input_atom: TF_INVALID_GUIDATOM,
            locked_atom: TF_INVALID_GUIDATOM,
            synced_mode: None,
            shift_up_handled: false,
            pending_key_response: None,
            last_caret_anchor: None,
            ipc: IpcClient::new(),
        }
    }
}

#[implement(
    ITfTextInputProcessorEx,
    ITfKeyEventSink,
    ITfCompositionSink,
    ITfThreadMgrEventSink,
    ITfDisplayAttributeProvider
)]
pub struct MeiTextService {
    state: Rc<Mutex<ServiceState>>,
    composition: Rc<Mutex<Option<ITfComposition>>>,
    ui_snapshot: Rc<Mutex<CandidateSnapshot>>,
}

impl MeiTextService {
    pub fn new() -> Self {
        dll_add_ref();
        Self {
            state: Rc::new(Mutex::new(ServiceState::default())),
            composition: Rc::new(Mutex::new(None)),
            ui_snapshot: Rc::new(Mutex::new(CandidateSnapshot::default())),
        }
    }
}

impl Drop for MeiTextService {
    fn drop(&mut self) {
        dll_release();
    }
}

impl MeiTextService_Impl {
    /// Updates the TSF conversion-mode compartment (`中`/`英`) and taskbar LangBar button
    /// only when `mode` actually changed, avoiding cross-process COM spam on every keystroke.
    fn sync_input_mode_ui(&self, mode: InputModeWire) {
        let (thread_mgr, client_id, lb_state) = {
            let mut st = lock_or_recover(&self.state);
            if st.synced_mode == Some(mode) {
                return;
            }
            st.synced_mode = Some(mode);
            (
                st.thread_mgr.clone(),
                st.client_id,
                st.lang_bar_state.clone(),
            )
        };
        if let Some(tm) = thread_mgr {
            update_conversion_compartment(&tm, client_id, mode);
        }
        if let Some(lb) = lb_state {
            let sinks = lock_or_recover(&lb).set_mode_for_notify(mode);
            notify_lang_bar_sinks(sinks);
        }
    }

    fn apply_key_response(&self, context: &ITfContext, kr: KeyResponse) {
        self.sync_input_mode_ui(kr.input_mode);
        let composing = kr.preedit.is_some();
        let has_composition = lock_or_recover(&self.composition).is_some();
        let needs_edit =
            kr.commit_text.is_some() || composing || (kr.eaten && has_composition);
        if !needs_edit {
            return;
        }

        let (client_id, input_atom, locked_atom, ui_less) = {
            let st = lock_or_recover(&self.state);
            (st.client_id, st.input_atom, st.locked_atom, st.ui_less)
        };

        let caret_out = Arc::new(Mutex::new(None));
        let edit_session: ITfEditSession = ApplyKeyEditSession::new(
            context.clone(),
            Rc::clone(&self.composition),
            self.to_interface::<ITfCompositionSink>(),
            kr.commit_text,
            kr.preedit,
            (input_atom, locked_atom),
            Arc::clone(&caret_out),
        )
        .into();

        let sync_res = unsafe {
            context.RequestEditSession(client_id, &edit_session, TF_ES_SYNC | TF_ES_READWRITE)
        };
        if sync_res.is_err() {
            let _ = unsafe {
                context.RequestEditSession(
                    client_id,
                    &edit_session,
                    TF_ES_ASYNCDONTCARE | TF_ES_READWRITE,
                )
            };
        }

        if !composing {
            lock_or_recover(&self.state).last_caret_anchor = None;
        } else if !ui_less
            && let Some(caret) = *lock_or_recover(&caret_out)
        {
            let anchor = (caret.left, caret.top, caret.bottom, caret.dpi);
            let mut st = lock_or_recover(&self.state);
            if st.last_caret_anchor != Some(anchor) {
                st.last_caret_anchor = Some(anchor);
                st.ipc.update_caret_rect(caret);
            }
        }

        self.sync_ui_element(Some(context), composing);
    }

    /// Synchronizes TSF UI-less `ITfCandidateListUIElement` lifecycle without ever holding
    /// `self.state` across COM callbacks (`BeginUIElement` / `UpdateUIElement` / `EndUIElement`).
    fn sync_ui_element(&self, context: Option<&ITfContext>, composing: bool) {
        if !composing {
            let (mgr, elem_id) = {
                let mut st = lock_or_recover(&self.state);
                (st.ui_element_mgr.clone(), st.ui_element_id.take())
            };
            {
                let mut snap = lock_or_recover(&self.ui_snapshot);
                snap.items.clear();
                snap.selection = 0;
                snap.shown = false;
                snap.doc_mgr = None;
            }
            if let (Some(mgr), Some(id)) = (mgr, elem_id) {
                let _ = unsafe { mgr.EndUIElement(id) };
            }
            return;
        }

        let (mgr, elem, existing_id, was_ui_less) = {
            let st = lock_or_recover(&self.state);
            (
                st.ui_element_mgr.clone(),
                st.ui_element.clone(),
                st.ui_element_id,
                st.ui_less,
            )
        };
        let (Some(mgr), Some(elem)) = (mgr, elem) else {
            return;
        };

        let doc_mgr = context.and_then(|c| unsafe { c.GetDocumentMgr() }.ok());
        let mut fetched_candidates = false;
        if was_ui_less {
            if let Some(page) = lock_or_recover(&self.state).ipc.get_candidates() {
                let mut snap = lock_or_recover(&self.ui_snapshot);
                snap.doc_mgr = doc_mgr.clone();
                snap.items = page.items;
                snap.selection = u32::from(page.highlighted);
                snap.shown = page.visible;
                fetched_candidates = true;
            }
        } else {
            let mut snap = lock_or_recover(&self.ui_snapshot);
            snap.doc_mgr = doc_mgr.clone();
            snap.shown = true;
        }

        match existing_id {
            None => {
                let mut pb_show = TRUE;
                let mut new_id = 0u32;
                if unsafe { mgr.BeginUIElement(&elem, &mut pb_show, &mut new_id) }.is_ok() {
                    let ui_less_now = was_ui_less || !pb_show.as_bool();
                    {
                        let mut st = lock_or_recover(&self.state);
                        st.ui_element_id = Some(new_id);
                        if ui_less_now && !st.ui_less {
                            st.ui_less = true;
                            st.ipc.set_ui_less(true);
                        }
                    }
                    if ui_less_now {
                        if !fetched_candidates
                            && let Some(page) = lock_or_recover(&self.state).ipc.get_candidates()
                        {
                            let mut snap = lock_or_recover(&self.ui_snapshot);
                            snap.doc_mgr = doc_mgr;
                            snap.items = page.items;
                            snap.selection = u32::from(page.highlighted);
                            snap.shown = page.visible;
                        }
                        // Per TSF UI-less contract (e.g. DXUT / League of Legends),
                        // `BeginUIElement` only negotiates `*pbShow` while `UpdateUIElement`
                        // triggers reading `GetCount`/`GetString` for rendering — so always
                        // follow `BeginUIElement` with `UpdateUIElement` on keystroke #1.
                        let _ = unsafe { mgr.UpdateUIElement(new_id) };
                    }
                }
            }
            Some(id) => {
                if was_ui_less {
                    let _ = unsafe { mgr.UpdateUIElement(id) };
                }
            }
        }
    }

    fn deactivate_inner(&self) {
        self.sync_ui_element(None, false);

        let (thread_mgr, lang_bar_mgr, lang_bar_btn, lang_bar_state, client_id, cookie) = {
            let mut st = lock_or_recover(&self.state);
            let tm = st.thread_mgr.take();
            let lbm = st.lang_bar_mgr.take();
            let lbb = st.lang_bar_btn.take();
            let lbs = st.lang_bar_state.take();
            st.ui_element_mgr = None;
            st.ui_element = None;
            st.ui_element_id = None;
            st.ui_less = false;
            st.ipc.set_ui_less(false);
            let tid = std::mem::take(&mut st.client_id);
            let ck = std::mem::replace(&mut st.thread_mgr_sink_cookie, TF_INVALID_COOKIE);
            st.input_atom = TF_INVALID_GUIDATOM;
            st.locked_atom = TF_INVALID_GUIDATOM;
            st.synced_mode = None;
            st.shift_up_handled = false;
            st.pending_key_response = None;
            st.last_caret_anchor = None;
            (tm, lbm, lbb, lbs, tid, ck)
        };

        if let Some(lbs) = lang_bar_state {
            lock_or_recover(&lbs).detach_callback();
        }
        if let (Some(mgr), Some(btn)) = (lang_bar_mgr, lang_bar_btn) {
            let _ = unsafe { mgr.RemoveItem(&btn) };
        }

        let _ = lock_or_recover(&self.composition).take();

        if let Some(tm) = thread_mgr {
            if let Ok(keystroke_mgr) = tm.cast::<ITfKeystrokeMgr>() {
                let _ = unsafe { keystroke_mgr.UnadviseKeyEventSink(client_id) };
            }
            if cookie != TF_INVALID_COOKIE
                && let Ok(source) = tm.cast::<ITfSource>()
            {
                let _ = unsafe { source.UnadviseSink(cookie) };
            }
        }

        lock_or_recover(&self.state).ipc.destroy_session();
    }
}

impl ITfTextInputProcessor_Impl for MeiTextService_Impl {
    fn Activate(&self, ptim: Ref<ITfThreadMgr>, tid: u32) -> Result<()> {
        ITfTextInputProcessorEx_Impl::ActivateEx(self, ptim, tid, 0)
    }

    fn Deactivate(&self) -> Result<()> {
        catch_unwind_res(|| {
            self.deactivate_inner();
            Ok(())
        })
    }
}

impl ITfTextInputProcessorEx_Impl for MeiTextService_Impl {
    fn ActivateEx(&self, ptim: Ref<ITfThreadMgr>, tid: u32, dwflags: u32) -> Result<()> {
        catch_unwind_res(|| {
            let thread_mgr = ptim.ok()?.clone();

            // Clean any prior activation before re-advising sinks.
            if lock_or_recover(&self.state).thread_mgr.is_some() {
                self.deactivate_inner();
            }

            let source: ITfSource = thread_mgr.cast()?;
            let cookie = unsafe {
                source.AdviseSink(&ITfThreadMgrEventSink::IID, self.as_interface::<IUnknown>())
            }?;

            let keystroke_mgr: ITfKeystrokeMgr = match thread_mgr.cast() {
                Ok(km) => km,
                Err(err) => {
                    let _ = unsafe { source.UnadviseSink(cookie) };
                    return Err(err);
                }
            };
            if let Err(err) = unsafe {
                keystroke_mgr.AdviseKeyEventSink(tid, self.as_interface::<ITfKeyEventSink>(), true)
            } {
                let _ = unsafe { source.UnadviseSink(cookie) };
                return Err(err);
            }

            let (input_atom, locked_atom) =
                match unsafe { CoCreateInstance::<_, ITfCategoryMgr>(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER) } {
                    Ok(cat_mgr) => (
                        unsafe { cat_mgr.RegisterGUID(&GUID_MEI_DISPLAY_ATTR_INPUT) }
                            .unwrap_or(TF_INVALID_GUIDATOM),
                        unsafe { cat_mgr.RegisterGUID(&GUID_MEI_DISPLAY_ATTR_LOCKED) }
                            .unwrap_or(TF_INVALID_GUIDATOM),
                    ),
                    Err(_) => (TF_INVALID_GUIDATOM, TF_INVALID_GUIDATOM),
                };

            let ui_element_mgr = thread_mgr.cast::<ITfUIElementMgr>().ok();
            let ui_element: Option<ITfUIElement> = ui_element_mgr.as_ref().map(|_| {
                let cand: windows::Win32::UI::TextServices::ITfCandidateListUIElement =
                    MeiCandidateListUIElement::new(Rc::clone(&self.ui_snapshot)).into();
                cand.into()
            });
            let ui_less = (dwflags & TF_TMAE_UIELEMENTENABLEDONLY) != 0;

            let lang_bar_mgr = thread_mgr.cast::<ITfLangBarItemMgr>().ok();
            let (lang_bar_btn, lang_bar_state) = if let Some(ref mgr) = lang_bar_mgr {
                let w_mode = Rc::downgrade(&self.state);
                let w_state = Rc::downgrade(&self.state);
                let w_cmd = Rc::downgrade(&self.state);
                let w_open = Rc::downgrade(&self.state);
                let lb_state = Rc::new(Mutex::new(LangBarState::new(LangBarCallbacks {
                    on_set_mode: Box::new(move |next_mode| {
                        let Some(state_rc) = w_mode.upgrade() else {
                            return;
                        };
                        let (tm_opt, cid) = {
                            let mut st = lock_or_recover(&state_rc);
                            st.ipc.set_input_mode(next_mode);
                            st.synced_mode = Some(next_mode);
                            (st.thread_mgr.clone(), st.client_id)
                        };
                        if let Some(tm) = tm_opt {
                            update_conversion_compartment(&tm, cid, next_mode);
                        }
                    }),
                    on_get_menu_state: Box::new(move || {
                        let Some(state_rc) = w_state.upgrade() else {
                            return MenuStateWire::default();
                        };
                        let mut st = lock_or_recover(&state_rc);
                        st.ipc.get_menu_state().unwrap_or(MenuStateWire {
                            input_mode: st.ipc.last_input_mode(),
                            ..MenuStateWire::default()
                        })
                    }),
                    on_menu_cmd: Box::new(move |cmd| {
                        let Some(state_rc) = w_cmd.upgrade() else {
                            return;
                        };
                        let (tm_opt, cid, mode_opt) = {
                            let mut st = lock_or_recover(&state_rc);
                            st.ipc.execute_menu_command(cmd);
                            let mode_opt = match cmd {
                                menu_cmd::MODE_ZH => Some(InputModeWire::Zh),
                                menu_cmd::MODE_EN => Some(InputModeWire::En),
                                _ => None,
                            };
                            if let Some(m) = mode_opt {
                                st.synced_mode = Some(m);
                            }
                            (st.thread_mgr.clone(), st.client_id, mode_opt)
                        };
                        if let (Some(tm), Some(mode)) = (tm_opt, mode_opt) {
                            update_conversion_compartment(&tm, cid, mode);
                        }
                    }),
                    on_open_menu: Box::new(move |x, y| {
                        let Some(state_rc) = w_open.upgrade() else {
                            return;
                        };
                        lock_or_recover(&state_rc).ipc.open_menu(x, y);
                    }),
                })));
                let btn: ITfLangBarItemButton = MeiLangBarButton::new(Rc::clone(&lb_state)).into();
                if unsafe { mgr.AddItem(&btn) }.is_ok() {
                    (Some(btn), Some(lb_state))
                } else {
                    lock_or_recover(&lb_state).detach_callback();
                    (None, None)
                }
            } else {
                (None, None)
            };

            let initial_mode = {
                let mut st = lock_or_recover(&self.state);
                st.thread_mgr = Some(thread_mgr);
                st.lang_bar_mgr = lang_bar_mgr;
                st.lang_bar_btn = lang_bar_btn;
                st.lang_bar_state = lang_bar_state;
                st.ui_element_mgr = ui_element_mgr;
                st.ui_element = ui_element;
                st.ui_element_id = None;
                st.ui_less = ui_less;
                st.ipc.set_ui_less(ui_less);
                st.client_id = tid;
                st.thread_mgr_sink_cookie = cookie;
                st.input_atom = input_atom;
                st.locked_atom = locked_atom;
                st.synced_mode = None;
                st.shift_up_handled = false;
                st.pending_key_response = None;
                st.last_caret_anchor = None;
                st.ipc.last_input_mode()
            };
            self.sync_input_mode_ui(initial_mode);
            Ok(())
        })
    }
}

impl ITfKeyEventSink_Impl for MeiTextService_Impl {
    fn OnSetFocus(&self, fforeground: BOOL) -> Result<()> {
        catch_unwind_res(|| {
            let mode = {
                let mut st = lock_or_recover(&self.state);
                if !fforeground.as_bool() {
                    st.pending_key_response = None;
                    st.last_caret_anchor = None;
                }
                st.ipc.focus_changed(fforeground.as_bool());
                if fforeground.as_bool() {
                    st.ipc
                        .get_menu_state()
                        .map(|ms| ms.input_mode)
                        .unwrap_or_else(|| st.ipc.last_input_mode())
                } else {
                    st.ipc.last_input_mode()
                }
            };
            if fforeground.as_bool() {
                self.sync_input_mode_ui(mode);
            }
            Ok(())
        })
    }

    fn OnTestKeyDown(
        &self,
        pic: Ref<ITfContext>,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Result<BOOL> {
        catch_unwind_bool(|| {
            let Ok(context) = pic.ok() else {
                return Ok(FALSE);
            };
            if is_context_disabled(context) {
                return Ok(FALSE);
            }

            // Defensive flush if a non-standard host skipped `OnKeyDown` after `OnTestKeyDown`.
            let stale_kr = {
                let mut st = lock_or_recover(&self.state);
                st.shift_up_handled = false;
                st.pending_key_response.take()
            };
            if let Some((_, kr)) = stale_kr {
                self.apply_key_response(context, kr);
            }

            let vk = (wparam.0 & 0xFFFF) as u16;
            let modifiers = extract_modifiers_keydown(lparam);
            let ch = translate_key_char(vk, lparam, modifiers);

            // Execute once (`test_only: false`) so `OnKeyDown` avoids a redundant second IPC,
            // while stashing the `KeyResponse` so document edits still happen strictly inside
            // `OnKeyDown` per the TSF `ITfKeyEventSink` contract.
            let Some(kr) = lock_or_recover(&self.state)
                .ipc
                .send_key_event(vk, ch, modifiers, false, false)
            else {
                return Ok(FALSE);
            };

            self.sync_input_mode_ui(kr.input_mode);

            if kr.eaten {
                lock_or_recover(&self.state).pending_key_response = Some((vk, kr));
                return Ok(TRUE);
            }

            if vk == VK_BACK.0
                && !modifiers.shift()
                && !modifiers.has_shortcut_mod()
                && lock_or_recover(&self.composition).is_none()
            {
                lock_or_recover(&self.state).ipc.committed_backspace(1);
            }

            Ok(FALSE)
        })
    }

    fn OnKeyDown(&self, pic: Ref<ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<BOOL> {
        catch_unwind_bool(|| {
            let Ok(context) = pic.ok() else {
                return Ok(FALSE);
            };
            if is_context_disabled(context) {
                return Ok(FALSE);
            }

            let vk = (wparam.0 & 0xFFFF) as u16;
            let stashed = {
                let mut st = lock_or_recover(&self.state);
                st.shift_up_handled = false;
                match st.pending_key_response.take() {
                    Some((pvk, kr)) if pvk == vk => Some(kr),
                    _ => None,
                }
            };
            if let Some(kr) = stashed {
                self.apply_key_response(context, kr);
                return Ok(TRUE);
            }

            // Fallback when a host calls `OnKeyDown` directly without `OnTestKeyDown`.
            let modifiers = extract_modifiers_keydown(lparam);
            let ch = translate_key_char(vk, lparam, modifiers);

            let Some(kr) = lock_or_recover(&self.state)
                .ipc
                .send_key_event(vk, ch, modifiers, false, false)
            else {
                return Ok(FALSE);
            };

            let eaten = kr.eaten;
            self.apply_key_response(context, kr);
            Ok(BOOL::from(eaten))
        })
    }

    fn OnTestKeyUp(
        &self,
        pic: Ref<ITfContext>,
        wparam: WPARAM,
        _lparam: LPARAM,
    ) -> Result<BOOL> {
        catch_unwind_bool(|| {
            let Ok(context) = pic.ok() else {
                return Ok(FALSE);
            };
            if is_context_disabled(context) {
                return Ok(FALSE);
            }

            let vk = (wparam.0 & 0xFFFF) as u16;
            if !is_shift_vk(vk) {
                return Ok(FALSE);
            }
            if is_any_mouse_button_down() {
                return Ok(FALSE);
            }
            let modifiers = extract_modifiers();

            // Execute bare-Shift toggle immediately in `OnTestKeyUp` (matching WeaselTSF)
            // so hosts that omit `OnKeyUp` still toggle reliably, and normal hosts avoid
            // a redundant second IPC roundtrip in `OnKeyUp`.
            let Some(kr) = lock_or_recover(&self.state)
                .ipc
                .send_key_event(vk, None, modifiers, true, false)
            else {
                return Ok(FALSE);
            };

            let eaten = kr.eaten;
            if eaten {
                lock_or_recover(&self.state).shift_up_handled = true;
                self.apply_key_response(context, kr);
            }
            Ok(BOOL::from(eaten))
        })
    }

    fn OnKeyUp(&self, pic: Ref<ITfContext>, wparam: WPARAM, _lparam: LPARAM) -> Result<BOOL> {
        catch_unwind_bool(|| {
            let Ok(context) = pic.ok() else {
                return Ok(FALSE);
            };
            if is_context_disabled(context) {
                return Ok(FALSE);
            }

            let vk = (wparam.0 & 0xFFFF) as u16;
            if !is_shift_vk(vk) {
                return Ok(FALSE);
            }
            {
                let mut st = lock_or_recover(&self.state);
                if st.shift_up_handled {
                    st.shift_up_handled = false;
                    return Ok(TRUE);
                }
            }
            if is_any_mouse_button_down() {
                return Ok(FALSE);
            }
            let modifiers = extract_modifiers();

            let Some(kr) = lock_or_recover(&self.state)
                .ipc
                .send_key_event(vk, None, modifiers, true, false)
            else {
                return Ok(FALSE);
            };

            let eaten = kr.eaten;
            if eaten {
                self.apply_key_response(context, kr);
            }
            Ok(BOOL::from(eaten))
        })
    }

    fn OnPreservedKey(&self, _pic: Ref<ITfContext>, _rguid: *const GUID) -> Result<BOOL> {
        Ok(FALSE)
    }
}

impl ITfCompositionSink_Impl for MeiTextService_Impl {
    fn OnCompositionTerminated(
        &self,
        _ecwrite: u32,
        pcomposition: Ref<ITfComposition>,
    ) -> Result<()> {
        catch_unwind_res(|| {
            let should_reset = {
                let mut guard = lock_or_recover(&self.composition);
                match (guard.as_ref(), pcomposition.as_ref()) {
                    (Some(active), Some(terminated)) if active == terminated => {
                        *guard = None;
                        true
                    }
                    (Some(_), None) => {
                        *guard = None;
                        true
                    }
                    _ => false,
                }
            };
            if should_reset {
                self.sync_ui_element(None, false);
                let mut st = lock_or_recover(&self.state);
                st.pending_key_response = None;
                st.last_caret_anchor = None;
                st.ipc.context_reset();
            }
            Ok(())
        })
    }
}

impl ITfThreadMgrEventSink_Impl for MeiTextService_Impl {
    fn OnInitDocumentMgr(&self, _pdim: Ref<ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }

    fn OnUninitDocumentMgr(&self, _pdim: Ref<ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }

    fn OnSetFocus(
        &self,
        pdimfocus: Ref<ITfDocumentMgr>,
        pdimprevfocus: Ref<ITfDocumentMgr>,
    ) -> Result<()> {
        catch_unwind_res(|| {
            if lock_or_recover(&self.composition).is_some() {
                let client_id = lock_or_recover(&self.state).client_id;
                if let Some(prev_dim) = pdimprevfocus.as_ref()
                    && let Ok(prev_ctx) = unsafe { prev_dim.GetTop() }
                {
                    let cancel_session: ITfEditSession = ApplyKeyEditSession::new(
                        prev_ctx.clone(),
                        Rc::clone(&self.composition),
                        self.to_interface::<ITfCompositionSink>(),
                        None,
                        None,
                        (TF_INVALID_GUIDATOM, TF_INVALID_GUIDATOM),
                        Arc::new(Mutex::new(None)),
                    )
                    .into();
                    let _ = unsafe {
                        prev_ctx.RequestEditSession(
                            client_id,
                            &cancel_session,
                            TF_ES_SYNC | TF_ES_READWRITE,
                        )
                    };
                }
                let _ = lock_or_recover(&self.composition).take();
            }

            let switched_away = pdimprevfocus.is_some() && pdimfocus.as_ref() != pdimprevfocus.as_ref();
            if pdimfocus.is_none() || switched_away {
                self.sync_ui_element(None, false);
                let mut st = lock_or_recover(&self.state);
                st.pending_key_response = None;
                st.last_caret_anchor = None;
                st.ipc.focus_changed(false);
            }
            if pdimfocus.is_some() {
                let mode = {
                    let mut st = lock_or_recover(&self.state);
                    st.ipc.focus_changed(true);
                    st.ipc
                        .get_menu_state()
                        .map(|ms| ms.input_mode)
                        .unwrap_or_else(|| st.ipc.last_input_mode())
                };
                self.sync_input_mode_ui(mode);
            }
            Ok(())
        })
    }

    fn OnPushContext(&self, _pic: Ref<ITfContext>) -> Result<()> {
        Ok(())
    }

    fn OnPopContext(&self, _pic: Ref<ITfContext>) -> Result<()> {
        Ok(())
    }
}

impl ITfDisplayAttributeProvider_Impl for MeiTextService_Impl {
    fn EnumDisplayAttributeInfo(&self) -> Result<IEnumTfDisplayAttributeInfo> {
        catch_unwind_res(|| Ok(MeiEnumDisplayAttributeInfo::new().into()))
    }

    fn GetDisplayAttributeInfo(&self, guid: *const GUID) -> Result<ITfDisplayAttributeInfo> {
        catch_unwind_res(|| {
            if guid.is_null() {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            match unsafe { *guid } {
                GUID_MEI_DISPLAY_ATTR_INPUT => Ok(MeiDisplayAttributeInfo::new_input()),
                GUID_MEI_DISPLAY_ATTR_LOCKED => Ok(MeiDisplayAttributeInfo::new_locked()),
                _ => Err(Error::from_hresult(E_INVALIDARG)),
            }
        })
    }
}

fn update_conversion_compartment(
    thread_mgr: &ITfThreadMgr,
    client_id: u32,
    mode: InputModeWire,
) {
    let Ok(mgr) = thread_mgr.cast::<ITfCompartmentMgr>() else {
        return;
    };
    if let Ok(open_comp) = unsafe { mgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE) } {
        let var_open = VARIANT::from(1i32);
        let _ = unsafe { open_comp.SetValue(client_id, &var_open) };
    }
    let Ok(comp) = (unsafe { mgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION) })
    else {
        return;
    };
    let flags: i32 = match mode {
        InputModeWire::Zh => TF_CONVERSIONMODE_NATIVE as i32,
        InputModeWire::En => TF_CONVERSIONMODE_ALPHANUMERIC as i32,
    };
    let var = VARIANT::from(flags);
    let _ = unsafe { comp.SetValue(client_id, &var) };
}

fn is_context_disabled(context: &ITfContext) -> bool {
    is_compartment_nonzero(context, &GUID_COMPARTMENT_KEYBOARD_DISABLED)
        || is_compartment_nonzero(context, &GUID_COMPARTMENT_EMPTYCONTEXT)
}

fn is_compartment_nonzero(context: &ITfContext, guid: &GUID) -> bool {
    let Ok(mgr) = context.cast::<ITfCompartmentMgr>() else {
        return false;
    };
    let Ok(comp) = (unsafe { mgr.GetCompartment(guid) }) else {
        return false;
    };
    let Ok(val) = (unsafe { comp.GetValue() }) else {
        return false;
    };
    val.vt() == VT_I4 && unsafe { val.Anonymous.Anonymous.Anonymous.lVal != 0 }
}

fn extract_modifiers() -> KeyModifiers {
    let mut bits = 0u8;
    if unsafe { GetKeyState(VK_SHIFT.0 as i32) } < 0 {
        bits |= KeyModifiers::SHIFT;
    }
    if unsafe { GetKeyState(VK_CONTROL.0 as i32) } < 0 {
        bits |= KeyModifiers::CTRL;
    }
    if unsafe { GetKeyState(VK_MENU.0 as i32) } < 0 {
        bits |= KeyModifiers::ALT;
    }
    if unsafe { GetKeyState(VK_LWIN.0 as i32) } < 0 || unsafe { GetKeyState(VK_RWIN.0 as i32) } < 0
    {
        bits |= KeyModifiers::WIN;
    }
    if (unsafe { GetKeyState(VK_CAPITAL.0 as i32) } & 1) != 0 {
        bits |= KeyModifiers::CAPS_LOCK;
    }
    KeyModifiers(bits)
}

fn extract_modifiers_keydown(lparam: LPARAM) -> KeyModifiers {
    let mut mods = extract_modifiers();
    if (lparam.0 & (1 << 30)) != 0 {
        mods.0 |= KeyModifiers::KEY_REPEAT;
    }
    mods
}

fn translate_key_char(vk: u16, lparam: LPARAM, modifiers: KeyModifiers) -> Option<char> {
    if modifiers.has_shortcut_mod() {
        return None;
    }

    let mut key_state = [0u8; 256];
    if unsafe { GetKeyboardState(&mut key_state) }.is_err() {
        return None;
    }

    // Clear shortcut modifiers in our local copy so `ToUnicode` never synthesizes control chars.
    for clear_vk in [
        VK_CONTROL,
        VK_LCONTROL,
        VK_RCONTROL,
        VK_MENU,
        VK_LMENU,
        VK_RMENU,
        VK_LWIN,
        VK_RWIN,
    ] {
        key_state[clear_vk.0 as usize] = 0;
    }

    let scan_code = ((lparam.0 as u32) >> 16) & 0xFF;
    let mut buf = [0u16; 8];
    // Flag `0x4` (Windows 10 1607+): do not alter keyboard dead-key state during translation.
    let written = unsafe { ToUnicode(vk as u32, scan_code, Some(&key_state), &mut buf, 0x4) };
    if written <= 0 {
        return None;
    }

    let mut chars = char::decode_utf16(buf[..written as usize].iter().copied());
    let c = chars.next()?.ok()?;
    if chars.next().is_some() || c.is_control() {
        return None;
    }
    Some(c)
}
