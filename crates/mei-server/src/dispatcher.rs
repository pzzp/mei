//! Cross-platform multi-session IME dispatcher for `mei-server`.
//!
//! Owns the single shared `Engine` (read-only mmap dicts/LM + single-writer `UserMemory`)
//! and a map of per-client/per-window `Session`s. Runs and tests natively on both Linux
//! and Windows.

use crate::config::{PageKeys, ServerConfig};
use mei_core::memory::Lang;
use mei_core::session::{Engine, InputMode, Session};
use mei_core::syllable::FuzzyFlags;
use mei_ipc::{
    CandidateItem, CandidatePageWire, CandidateWindowState, CaretRect, FuzzyWire, InputModeWire,
    KeyModifiers, KeyResponse, MenuStateWire, PageKeysWire, PreeditPayload, Request, Response,
};
use std::collections::HashMap;
use std::path::PathBuf;

// Standard Windows Virtual-Key codes (winuser.h), kept as plain constants so
// `dispatcher.rs` compiles and tests identically on Linux and Windows.
pub const VK_BACK: u16 = 0x08;
pub const VK_TAB: u16 = 0x09;
pub const VK_RETURN: u16 = 0x0D;
pub const VK_SHIFT: u16 = 0x10;
pub const VK_CONTROL: u16 = 0x11;
pub const VK_MENU: u16 = 0x12;
pub const VK_ESCAPE: u16 = 0x1B;
pub const VK_SPACE: u16 = 0x20;
pub const VK_PRIOR: u16 = 0x21; // PageUp
pub const VK_NEXT: u16 = 0x22; // PageDown
pub const VK_END: u16 = 0x23;
pub const VK_HOME: u16 = 0x24;
pub const VK_LEFT: u16 = 0x25;
pub const VK_UP: u16 = 0x26;
pub const VK_RIGHT: u16 = 0x27;
pub const VK_DOWN: u16 = 0x28;
pub const VK_DELETE: u16 = 0x2E;
pub const VK_LSHIFT: u16 = 0xA0;
pub const VK_RSHIFT: u16 = 0xA1;
pub const VK_OEM_PLUS: u16 = 0xBB; // '=' / '+'
pub const VK_OEM_COMMA: u16 = 0xBC; // ',' / '<'
pub const VK_OEM_MINUS: u16 = 0xBD; // '-' / '_'
pub const VK_OEM_PERIOD: u16 = 0xBE; // '.' / '>'

#[inline]
fn is_shift_vk(vk: u16) -> bool {
    matches!(vk, VK_SHIFT | VK_LSHIFT | VK_RSHIFT)
}

#[inline]
fn is_context_breaking_nav_vk(vk: u16) -> bool {
    matches!(
        vk,
        VK_RETURN | VK_TAB | VK_LEFT | VK_RIGHT | VK_UP | VK_DOWN | VK_HOME | VK_END | VK_PRIOR | VK_NEXT
    )
}

#[inline]
fn mode_to_wire(mode: InputMode) -> InputModeWire {
    match mode {
        InputMode::Zh => InputModeWire::Zh,
        InputMode::En => InputModeWire::En,
    }
}

#[inline]
fn wire_to_mode(mode: InputModeWire) -> InputMode {
    match mode {
        InputModeWire::Zh => InputMode::Zh,
        InputModeWire::En => InputMode::En,
    }
}

struct ClientSession {
    session: Session,
    caret: CaretRect,
    /// Set on bare `Shift` down; cleared on any non-Shift key down or focus loss.
    bare_shift_pending: bool,
    /// `true` when host app runs in TSF UI-less mode (e.g. DirectX fullscreen game
    /// rendering candidates via `ITfCandidateListUIElement`).
    ui_less: bool,
}

impl ClientSession {
    fn new(page_size: usize) -> Self {
        Self {
            session: Session::new(page_size),
            caret: CaretRect::default(),
            bare_shift_pending: false,
            ui_less: false,
        }
    }
}

/// Authoritative single-writer dispatcher for all connected TSF clients.
pub struct ServerDispatcher {
    engine: Engine,
    sessions: HashMap<u64, ClientSession>,
    active_session: Option<u64>,
    next_session_id: u64,
    config: ServerConfig,
    /// Where `apply_config` persists the configuration (`None` in tests).
    config_path: Option<PathBuf>,
    /// Global synchronized input mode (`Zh` pinyin composition vs `En` direct keyboard pass-through),
    /// matching default Windows 11 Microsoft Pinyin behavior across windows and sessions.
    input_mode: InputMode,
    /// `(session_id, index_in_page)` armed by a popup click. The click reaches the host as a
    /// synthetic digit key (only the TSF client can edit the document), and this marker makes
    /// that digit select the candidate even when the buffer ends with a tech-token tail.
    armed_click: Option<(u64, usize)>,
}

impl ServerDispatcher {
    pub fn new(engine: Engine, page_size: usize) -> Self {
        Self::with_config(
            engine,
            ServerConfig {
                page_size,
                ..ServerConfig::default()
            },
            None,
        )
    }

    pub fn with_config(
        mut engine: Engine,
        mut config: ServerConfig,
        config_path: Option<PathBuf>,
    ) -> Self {
        config.page_size = config
            .page_size
            .clamp(mei_ipc::MIN_CANDIDATES_PER_PAGE, mei_ipc::MAX_CANDIDATES_PER_PAGE);
        engine.config.dag.fuzzy = config.fuzzy;
        Self {
            engine,
            sessions: HashMap::new(),
            active_session: None,
            next_session_id: 1,
            config,
            config_path,
            input_mode: InputMode::Zh,
            armed_click: None,
        }
    }

    pub fn input_mode(&self) -> InputMode {
        self.input_mode
    }

    pub fn menu_state(&self) -> MenuStateWire {
        let page_keys = match self.config.page_keys {
            PageKeys::CommaPeriod => PageKeysWire::CommaPeriod,
            PageKeys::MinusEqual => PageKeysWire::MinusEqual,
            PageKeys::Both => PageKeysWire::Both,
        };
        let fuzzy = if self.config.fuzzy == FuzzyFlags::ALL {
            FuzzyWire::All
        } else if self.config.fuzzy == FuzzyFlags::COMMON {
            FuzzyWire::Common
        } else {
            FuzzyWire::None
        };
        MenuStateWire {
            input_mode: mode_to_wire(self.input_mode),
            page_keys,
            page_size: self.config.page_size as u8,
            fuzzy,
            full_width_punct: self.config.full_width_punct,
        }
    }

    /// Updates global input mode across all active sessions and returns a UI snapshot
    /// with `mode_changed` set when the mode actually changed. Never discards text: an
    /// in-progress composition keeps composing until committed (only the keyboard Shift
    /// toggle additionally commits the raw letters first, like Microsoft Pinyin).
    pub fn set_global_input_mode(&mut self, mode: InputMode) -> CandidateWindowState {
        let changed = self.input_mode != mode;
        self.input_mode = mode;
        for cs in self.sessions.values_mut() {
            cs.bare_shift_pending = false;
            cs.session.set_input_mode(mode, &mut self.engine);
        }
        let mut ui = self
            .active_session
            .map(|sid| self.build_ui_state(sid))
            .unwrap_or_else(|| self.hidden_ui_state());
        ui.mode_changed = changed;
        ui
    }

    /// Toggles global input mode (`Zh` <-> `En`) and returns a UI snapshot.
    pub fn toggle_global_input_mode(&mut self) -> CandidateWindowState {
        let next = match self.input_mode {
            InputMode::Zh => InputMode::En,
            InputMode::En => InputMode::Zh,
        };
        self.set_global_input_mode(next)
    }

    fn hidden_ui_state(&self) -> CandidateWindowState {
        CandidateWindowState {
            input_mode: mode_to_wire(self.input_mode),
            ..CandidateWindowState::default()
        }
    }

    pub fn config(&self) -> &ServerConfig {
        &self.config
    }

    /// Applies updated configuration live to the engine and all active sessions, and
    /// persists it (single owner of the configuration file).
    pub fn apply_config(&mut self, mut config: ServerConfig) -> Option<CandidateWindowState> {
        config.page_size = config
            .page_size
            .clamp(mei_ipc::MIN_CANDIDATES_PER_PAGE, mei_ipc::MAX_CANDIDATES_PER_PAGE);
        if let Some(path) = &self.config_path {
            let _ = config.save(path);
        }
        let needs_redecode = self.config.fuzzy != config.fuzzy;
        self.engine.config.dag.fuzzy = config.fuzzy;
        for cs in self.sessions.values_mut() {
            cs.session.set_page_size(config.page_size);
            cs.session.set_full_width_punct(config.full_width_punct);
            if needs_redecode && cs.session.is_composing() {
                cs.session.redecode(&self.engine);
            }
        }
        self.config = config;
        self.active_session.map(|sid| self.build_ui_state(sid))
    }

    /// Forgets/tombstones candidate `index_in_page` of the currently active session.
    pub fn forget_active_candidate(
        &mut self,
        index_in_page: usize,
    ) -> Option<CandidateWindowState> {
        let sid = self.active_session?;
        self.forget_candidate(sid, index_in_page)
    }

    fn forget_candidate(
        &mut self,
        session_id: u64,
        index_in_page: usize,
    ) -> Option<CandidateWindowState> {
        let cs = self.sessions.get_mut(&session_id)?;
        if !cs.session.is_composing() {
            return None;
        }
        cs.session.forget_in_page(index_in_page, &mut self.engine)?;
        Some(self.build_ui_state(session_id))
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    pub fn active_session_id(&self) -> Option<u64> {
        self.active_session
    }

    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Flushes all active sessions and WAL cleanly (call on daemon shutdown).
    pub fn shutdown(&mut self) -> std::io::Result<()> {
        for cs in self.sessions.values_mut() {
            cs.session.on_focus_lost(&mut self.engine);
        }
        self.engine.flush_memory()
    }

    /// Persists confirmed user memory without touching live sessions (e.g. on
    /// `WM_QUERYENDSESSION`, where the user may still cancel the shutdown).
    pub fn flush_memory(&mut self) -> std::io::Result<()> {
        self.engine.flush_memory()
    }

    /// Arms the next digit key of the active session as a click on `index_in_page`.
    pub fn arm_candidate_click(&mut self, index_in_page: usize) {
        self.armed_click = self.active_session.map(|sid| (sid, index_in_page));
    }

    /// Destroys all sessions belonging to a disconnected client pipe / PID.
    pub fn cleanup_session(&mut self, session_id: u64) -> Option<CandidateWindowState> {
        if let Some(mut cs) = self.sessions.remove(&session_id) {
            cs.session.on_focus_lost(&mut self.engine);
            if self.active_session == Some(session_id) {
                self.active_session = None;
                return Some(self.hidden_ui_state());
            }
        }
        None
    }

    /// Handles one IPC request and optionally returns an updated candidate popup snapshot.
    pub fn handle(&mut self, req: Request) -> (Response, Option<CandidateWindowState>) {
        match req {
            Request::CreateSession { client_pid: _ } => {
                let id = self.next_session_id;
                self.next_session_id += 1;
                let mut cs = ClientSession::new(self.config.page_size);
                cs.session.set_full_width_punct(self.config.full_width_punct);
                cs.session.set_input_mode(self.input_mode, &mut self.engine);
                let mode = mode_to_wire(self.input_mode);
                self.sessions.insert(id, cs);
                (
                    Response::SessionCreated {
                        session_id: id,
                        input_mode: mode,
                    },
                    None,
                )
            }
            Request::DestroySession { session_id } => {
                let ui = self.cleanup_session(session_id);
                (Response::Ack, ui)
            }
            Request::UpdateCaretRect { session_id, rect } => {
                let Some(cs) = self.sessions.get_mut(&session_id) else {
                    return (Response::Error("unknown session".into()), None);
                };
                cs.caret = rect;
                let ui = if self.active_session == Some(session_id) && cs.session.is_composing() {
                    Some(self.build_ui_state(session_id))
                } else {
                    None
                };
                (Response::Ack, ui)
            }
            Request::FocusChanged {
                session_id,
                focused,
            } => {
                let Some(cs) = self.sessions.get_mut(&session_id) else {
                    return (Response::Error("unknown session".into()), None);
                };
                cs.bare_shift_pending = false;
                if focused {
                    self.active_session = Some(session_id);
                    let ui = Some(self.build_ui_state(session_id));
                    (Response::Ack, ui)
                } else {
                    cs.session.on_focus_lost(&mut self.engine);
                    let ui = if self.active_session == Some(session_id) {
                        self.active_session = None;
                        Some(self.hidden_ui_state())
                    } else {
                        None
                    };
                    (Response::Ack, ui)
                }
            }
            Request::CommittedBackspace {
                session_id,
                deleted_utf16,
            } => {
                let Some(cs) = self.sessions.get_mut(&session_id) else {
                    return (Response::Error("unknown session".into()), None);
                };
                if !cs.session.is_composing() {
                    cs.session
                        .on_committed_backspace_utf16(deleted_utf16 as usize, &mut self.engine);
                }
                (Response::Ack, None)
            }
            Request::ContextReset { session_id } => {
                let Some(cs) = self.sessions.get_mut(&session_id) else {
                    return (Response::Error("unknown session".into()), None);
                };
                cs.bare_shift_pending = false;
                cs.session.clear();
                cs.session.reset_context(&mut self.engine);
                let ui = if self.active_session == Some(session_id) {
                    Some(self.hidden_ui_state())
                } else {
                    None
                };
                (Response::Ack, ui)
            }
            Request::SetInputMode { session_id, mode } => {
                if !self.sessions.contains_key(&session_id) {
                    return (Response::Error("unknown session".into()), None);
                }
                let ui = self.set_global_input_mode(wire_to_mode(mode));
                (Response::Ack, Some(ui))
            }
            Request::ForgetCandidate {
                session_id,
                index_in_page,
            } => {
                if !self.sessions.contains_key(&session_id) {
                    return (Response::Error("unknown session".into()), None);
                }
                let ui = self.forget_candidate(session_id, index_in_page as usize);
                (Response::Ack, ui)
            }
            Request::SetUiLess {
                session_id,
                ui_less,
            } => {
                let Some(cs) = self.sessions.get_mut(&session_id) else {
                    return (Response::Error("unknown session".into()), None);
                };
                cs.ui_less = ui_less;
                let ui = if self.active_session == Some(session_id) {
                    Some(self.build_ui_state(session_id))
                } else {
                    None
                };
                (Response::Ack, ui)
            }
            Request::GetCandidates { session_id } => {
                let Some(cs) = self.sessions.get(&session_id) else {
                    return (Response::Error("unknown session".into()), None);
                };
                let visible = cs.session.is_composing();
                let items = if visible {
                    cs.session
                        .current_page_candidates()
                        .iter()
                        .map(|c| c.text.clone())
                        .collect()
                } else {
                    Vec::new()
                };
                (
                    Response::Candidates(CandidatePageWire {
                        visible,
                        page: cs.session.page() as u16,
                        page_count: cs.session.page_count() as u16,
                        highlighted: cs.session.highlighted_in_page() as u8,
                        items,
                    }),
                    None,
                )
            }
            Request::GetMenuState { session_id } => {
                if !self.sessions.contains_key(&session_id) {
                    return (Response::Error("unknown session".into()), None);
                }
                (Response::MenuState(self.menu_state()), None)
            }
            Request::ExecuteMenuCommand { session_id, .. }
            | Request::OpenMenu { session_id, .. } => {
                if !self.sessions.contains_key(&session_id) {
                    return (Response::Error("unknown session".into()), None);
                }
                (Response::Ack, None)
            }
            Request::KeyEvent {
                session_id,
                vk,
                ch,
                modifiers,
                is_key_up,
                test_only,
            } => self.handle_key_event(session_id, vk, ch, modifiers, is_key_up, test_only),
        }
    }

    fn handle_key_event(
        &mut self,
        session_id: u64,
        vk: u16,
        ch: Option<char>,
        modifiers: KeyModifiers,
        is_key_up: bool,
        test_only: bool,
    ) -> (Response, Option<CandidateWindowState>) {
        if !self.sessions.contains_key(&session_id) {
            return (Response::Error("unknown session".into()), None);
        }
        self.active_session = Some(session_id);
        // Any executed key-down consumes the click marker, so a click whose synthetic
        // digit never arrived cannot hijack a later real digit.
        let clicked_idx = if is_key_up || test_only {
            None
        } else {
            self.armed_click
                .take()
                .filter(|&(sid, _)| sid == session_id)
                .map(|(_, idx)| idx)
        };

        // 1. Bare Shift tap detection (Shift down -> Shift up with no intervening key).
        if is_shift_vk(vk) {
            let cs = self.sessions.get_mut(&session_id).unwrap();
            let mode = mode_to_wire(self.input_mode);
            if !is_key_up {
                // Never eat Shift down so apps keep Shift+Click / Shift+Key semantics.
                // Ignore keyboard auto-repeat so holding Shift after `Shift+Key` never
                // falsely re-arms the bare-Shift toggle. Arm regardless of `test_only`
                // so hosts that invoke `OnKeyDown` without `OnTestKeyDown` still work.
                if !modifiers.key_repeat() {
                    cs.bare_shift_pending = !modifiers.has_shortcut_mod();
                }
                return (
                    Response::Key(KeyResponse {
                        eaten: false,
                        commit_text: None,
                        preedit: None,
                        input_mode: mode,
                    }),
                    None,
                );
            }
            // Shift key up: eat only when this completes a clean bare Shift tap.
            if !cs.bare_shift_pending {
                return (
                    Response::Key(KeyResponse {
                        eaten: false,
                        commit_text: None,
                        preedit: None,
                        input_mode: mode,
                    }),
                    None,
                );
            }
            if test_only {
                return (
                    Response::Key(KeyResponse {
                        eaten: true,
                        commit_text: None,
                        preedit: None,
                        input_mode: mode,
                    }),
                    None,
                );
            }
            cs.bare_shift_pending = false;
            // When switching Zh -> En while composing, commit the typed raw letters verbatim
            // (preserving any already-locked prefix) and close the candidate popup, matching
            // Windows Microsoft Pinyin's Shift behavior.
            let commit_text = cs.session.commit_raw_without_learning(&mut self.engine);
            let new_mode = match self.input_mode {
                InputMode::Zh => InputMode::En,
                InputMode::En => InputMode::Zh,
            };
            let ui = self.set_global_input_mode(new_mode);
            return (
                Response::Key(KeyResponse {
                    eaten: true,
                    commit_text,
                    preedit: None,
                    input_mode: mode_to_wire(new_mode),
                }),
                Some(ui),
            );
        }

        // Any non-Shift keydown cancels pending bare-Shift tap.
        if !is_key_up {
            self.sessions
                .get_mut(&session_id)
                .unwrap()
                .bare_shift_pending = false;
        } else {
            // Non-Shift key-up events are never consumed.
            let mode = mode_to_wire(self.input_mode);
            return (
                Response::Key(KeyResponse {
                    eaten: false,
                    commit_text: None,
                    preedit: None,
                    input_mode: mode,
                }),
                None,
            );
        }

        // 2. Ctrl+. toggles full/half-width Chinese punctuation (only in Zh mode; in En direct
        //    input mode, pass Ctrl+. straight through to host apps such as IDE Quick Fix).
        if self.input_mode == InputMode::Zh
            && vk == VK_OEM_PERIOD
            && modifiers.ctrl()
            && !modifiers.alt()
            && !modifiers.win()
        {
            let mode = mode_to_wire(self.sessions[&session_id].session.input_mode());
            // Global setting with one source of truth (menu checkmark, new windows, config file).
            let ui = if test_only {
                None
            } else {
                let mut cfg = self.config.clone();
                cfg.full_width_punct = !cfg.full_width_punct;
                self.apply_config(cfg)
            };
            return (
                Response::Key(KeyResponse {
                    eaten: true,
                    commit_text: None,
                    preedit: self.build_preedit(session_id),
                    input_mode: mode,
                }),
                ui,
            );
        }

        let composing = self.sessions[&session_id].session.is_composing();
        if composing {
            self.handle_composing_key(session_id, vk, ch, modifiers, test_only, clicked_idx)
        } else {
            self.handle_idle_key(session_id, vk, ch, modifiers, test_only)
        }
    }

    fn handle_idle_key(
        &mut self,
        session_id: u64,
        vk: u16,
        ch: Option<char>,
        modifiers: KeyModifiers,
        test_only: bool,
    ) -> (Response, Option<CandidateWindowState>) {
        let mode = self.sessions[&session_id].session.input_mode();
        let mode_w = mode_to_wire(mode);

        // Pass through shortcut combos, CapsLock, or En direct mode.
        if modifiers.has_shortcut_mod() || modifiers.caps_lock() || mode == InputMode::En {
            if is_context_breaking_nav_vk(vk) {
                let cs = self.sessions.get_mut(&session_id).unwrap();
                cs.session.reset_context(&mut self.engine);
            }
            return (
                Response::Key(KeyResponse {
                    eaten: false,
                    commit_text: None,
                    preedit: None,
                    input_mode: mode_w,
                }),
                None,
            );
        }

        // Start Chinese composition on lowercase ASCII letters (no Shift held).
        if let Some(c) = ch {
            if c.is_ascii_lowercase() && !modifiers.shift() {
                if test_only {
                    return (
                        Response::Key(KeyResponse {
                            eaten: true,
                            commit_text: None,
                            preedit: None,
                            input_mode: mode_w,
                        }),
                        None,
                    );
                }
                let cs = self.sessions.get_mut(&session_id).unwrap();
                cs.session.push_char(c, &self.engine);
                let preedit = self.build_preedit(session_id);
                let ui = Some(self.build_ui_state(session_id));
                return (
                    Response::Key(KeyResponse {
                        eaten: true,
                        commit_text: None,
                        preedit,
                        input_mode: mode_w,
                    }),
                    ui,
                );
            }

            // Chinese punctuation mapping when idle in Zh mode.
            let would_map = self.sessions[&session_id].session.would_map_punctuation(c);
            if would_map {
                if test_only {
                    return (
                        Response::Key(KeyResponse {
                            eaten: true,
                            commit_text: None,
                            preedit: None,
                            input_mode: mode_w,
                        }),
                        None,
                    );
                }
                let cs = self.sessions.get_mut(&session_id).unwrap();
                let mapped = cs
                    .session
                    .map_punctuation(c)
                    .map(str::to_owned)
                    .unwrap_or_else(|| c.to_string());
                cs.session.reset_context(&mut self.engine);
                return (
                    Response::Key(KeyResponse {
                        eaten: true,
                        commit_text: Some(mapped),
                        preedit: None,
                        input_mode: mode_w,
                    }),
                    None,
                );
            }

            // Direct pass-through char (digits, uppercase via Shift, spaces, half-width symbols):
            // `eaten == false` means this event arrives once (either via `test_only` or 1-IPC direct).
            let cs = self.sessions.get_mut(&session_id).unwrap();
            cs.session.reset_context(&mut self.engine);
            cs.session.note_direct_char(c);
        } else if is_context_breaking_nav_vk(vk) {
            let cs = self.sessions.get_mut(&session_id).unwrap();
            cs.session.reset_context(&mut self.engine);
        }

        (
            Response::Key(KeyResponse {
                eaten: false,
                commit_text: None,
                preedit: None,
                input_mode: mode_w,
            }),
            None,
        )
    }

    fn handle_composing_key(
        &mut self,
        session_id: u64,
        vk: u16,
        ch: Option<char>,
        modifiers: KeyModifiers,
        test_only: bool,
        clicked_idx: Option<usize>,
    ) -> (Response, Option<CandidateWindowState>) {
        let mode_w = mode_to_wire(self.sessions[&session_id].session.input_mode());

        // Ctrl+Delete forgets highlighted single-word user memory entry.
        if vk == VK_DELETE && modifiers.ctrl() && !modifiers.alt() && !modifiers.win() {
            if !test_only {
                let cs = self.sessions.get_mut(&session_id).unwrap();
                let _ = cs.session.forget_highlighted(&mut self.engine);
                let preedit = self.build_preedit(session_id);
                let ui = Some(self.build_ui_state(session_id));
                return (
                    Response::Key(KeyResponse {
                        eaten: true,
                        commit_text: None,
                        preedit,
                        input_mode: mode_w,
                    }),
                    ui,
                );
            }
            return (
                Response::Key(KeyResponse {
                    eaten: true,
                    commit_text: None,
                    preedit: None,
                    input_mode: mode_w,
                }),
                None,
            );
        }

        // Ctrl+Left / Ctrl+Right moves preedit cursor (and Left/Right also moves preedit cursor).
        if modifiers.has_shortcut_mod() {
            if modifiers.ctrl()
                && !modifiers.alt()
                && !modifiers.win()
                && matches!(vk, VK_LEFT | VK_RIGHT)
            {
                if !test_only {
                    let cs = self.sessions.get_mut(&session_id).unwrap();
                    cs.session
                        .move_cursor(if vk == VK_LEFT { -1 } else { 1 });
                    let preedit = self.build_preedit(session_id);
                    let ui = Some(self.build_ui_state(session_id));
                    return (
                        Response::Key(KeyResponse {
                            eaten: true,
                            commit_text: None,
                            preedit,
                            input_mode: mode_w,
                        }),
                        ui,
                    );
                }
                return (
                    Response::Key(KeyResponse {
                        eaten: true,
                        commit_text: None,
                        preedit: None,
                        input_mode: mode_w,
                    }),
                    None,
                );
            }
            return (
                Response::Key(KeyResponse {
                    eaten: false,
                    commit_text: None,
                    preedit: None,
                    input_mode: mode_w,
                }),
                None,
            );
        }

        // Special editing & candidate navigation keys while composing.
        match vk {
            VK_SPACE => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                let commit_text = self
                    .sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .select_highlighted(&mut self.engine);
                return self.finish_composing_response(session_id, commit_text);
            }
            VK_RETURN => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                let commit_text = self
                    .sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .commit_raw(&mut self.engine);
                return self.finish_composing_response(session_id, commit_text);
            }
            VK_ESCAPE => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                self.sessions.get_mut(&session_id).unwrap().session.clear();
                return self.finish_composing_response(session_id, None);
            }
            VK_BACK => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .backspace(&self.engine);
                return self.finish_composing_response(session_id, None);
            }
            VK_DELETE => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .delete_forward(&self.engine);
                return self.finish_composing_response(session_id, None);
            }
            VK_LEFT | VK_RIGHT => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .move_cursor(if vk == VK_LEFT { -1 } else { 1 });
                return self.finish_composing_response(session_id, None);
            }
            VK_HOME | VK_END => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                let cs = self.sessions.get_mut(&session_id).unwrap();
                if vk == VK_HOME {
                    cs.session.move_cursor_home();
                } else {
                    cs.session.move_cursor_end();
                }
                return self.finish_composing_response(session_id, None);
            }
            VK_UP | VK_DOWN => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .move_highlight(if vk == VK_UP { -1 } else { 1 });
                return self.finish_composing_response(session_id, None);
            }
            VK_PRIOR => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .prev_page();
                return self.finish_composing_response(session_id, None);
            }
            VK_NEXT => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .next_page();
                return self.finish_composing_response(session_id, None);
            }
            VK_TAB => {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .move_highlight(if modifiers.shift() { -1 } else { 1 });
                return self.finish_composing_response(session_id, None);
            }
            _ => {}
        }

        // Character-based composing actions.
        let Some(c) = ch else {
            return (
                Response::Key(KeyResponse {
                    eaten: false,
                    commit_text: None,
                    preedit: None,
                    input_mode: mode_w,
                }),
                None,
            );
        };

        // Page navigation with `,` / `.` (when enabled in ServerConfig; Shift+, / Shift+. stay `<`/`>`).
        if self.config.page_keys.allows_comma_period()
            && ((vk == VK_OEM_COMMA && c == ',') || (vk == VK_OEM_PERIOD && c == '.'))
        {
            if test_only {
                return Self::eaten_test(mode_w);
            }
            let cs = self.sessions.get_mut(&session_id).unwrap();
            if c == ',' {
                cs.session.prev_page();
            } else {
                cs.session.next_page();
            }
            return self.finish_composing_response(session_id, None);
        }

        // Page navigation with `-` / `=` (when enabled and NOT continuing a tech token like `utf-8`).
        if self.config.page_keys.allows_minus_equal()
            && ((vk == VK_OEM_MINUS && c == '-') || (vk == VK_OEM_PLUS && c == '='))
        {
            let cs = &self.sessions[&session_id];
            let tech_hyphen = c == '-' && is_tech_token_continuation(cs.session.raw_input());
            if !tech_hyphen {
                if test_only {
                    return Self::eaten_test(mode_w);
                }
                let cs = self.sessions.get_mut(&session_id).unwrap();
                if c == '-' {
                    cs.session.prev_page();
                } else {
                    cs.session.next_page();
                }
                return self.finish_composing_response(session_id, None);
            }
        }

        // Digit keys `1..=9` / `0`: continue tech tokens (e.g. `utf-16`, `x86_64`), otherwise
        // select candidate `1..=page_size` (ignoring out-of-range digits cleanly).
        if c.is_ascii_digit() {
            if test_only {
                return Self::eaten_test(mode_w);
            }
            let cs = self.sessions.get_mut(&session_id).unwrap();
            let clicked = c != '0' && clicked_idx == Some((c as u8 - b'1') as usize);
            let continue_digit = !clicked
                && cs
                    .session
                    .raw_input()
                    .as_bytes()
                    .last()
                    .is_some_and(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'_' | b'#'));
            if continue_digit {
                cs.session.push_char(c, &self.engine);
                return self.finish_composing_response(session_id, None);
            }
            if c != '0' {
                let idx = (c as u8 - b'1') as usize;
                if idx < cs.session.current_page_candidates().len() {
                    let commit_text = cs.session.select_in_page(idx, &mut self.engine);
                    return self.finish_composing_response(session_id, commit_text);
                }
            }
            return self.finish_composing_response(session_id, None);
        }

        // Standard composing characters (ASCII letters, apostrophe separator, tech symbols).
        if c.is_ascii_alphabetic() || matches!(c, '\'' | '+' | '#' | '_' | '-') {
            if test_only {
                return Self::eaten_test(mode_w);
            }
            self.sessions
                .get_mut(&session_id)
                .unwrap()
                .session
                .push_char(c, &self.engine);
            return self.finish_composing_response(session_id, None);
        }

        // Punctuation while composing commits the complete phrase + mapped punctuation.
        if c.is_ascii_punctuation() {
            if test_only {
                return Self::eaten_test(mode_w);
            }
            let cs = self.sessions.get_mut(&session_id).unwrap();
            let mut committed = cs
                .session
                .commit_complete(&mut self.engine)
                .unwrap_or_default();
            cs.session.reset_context(&mut self.engine);
            if let Some(mapped) = cs.session.map_punctuation(c) {
                committed.push_str(mapped);
            } else {
                committed.push(c);
            }
            return self.finish_composing_response(session_id, Some(committed));
        }

        (
            Response::Key(KeyResponse {
                eaten: false,
                commit_text: None,
                preedit: None,
                input_mode: mode_w,
            }),
            None,
        )
    }

    fn eaten_test(mode: InputModeWire) -> (Response, Option<CandidateWindowState>) {
        (
            Response::Key(KeyResponse {
                eaten: true,
                commit_text: None,
                preedit: None,
                input_mode: mode,
            }),
            None,
        )
    }

    fn finish_composing_response(
        &self,
        session_id: u64,
        commit_text: Option<String>,
    ) -> (Response, Option<CandidateWindowState>) {
        let mode_w = mode_to_wire(self.sessions[&session_id].session.input_mode());
        let preedit = self.build_preedit(session_id);
        let ui = Some(self.build_ui_state(session_id));
        (
            Response::Key(KeyResponse {
                eaten: true,
                commit_text,
                preedit,
                input_mode: mode_w,
            }),
            ui,
        )
    }

    fn build_preedit(&self, session_id: u64) -> Option<PreeditPayload> {
        let cs = self.sessions.get(&session_id)?;
        if !cs.session.is_composing() {
            return None;
        }
        let view = cs.session.preedit_view();
        Some(PreeditPayload {
            text: view.text,
            cursor_utf16: view.cursor_utf16 as u32,
            locked_utf16: view.locked_utf16 as u32,
            segment_spans_utf16: view
                .remaining_segment_spans_utf16
                .into_iter()
                .map(|(s, e)| (s as u32, e as u32))
                .collect(),
        })
    }

    fn build_ui_state(&self, session_id: u64) -> CandidateWindowState {
        let Some(cs) = self.sessions.get(&session_id) else {
            return self.hidden_ui_state();
        };
        if cs.ui_less {
            return self.hidden_ui_state();
        }
        let visible = cs.session.is_composing();
        let items = if visible {
            let mem = self.engine.memory();
            cs.session
                .current_page_candidates()
                .iter()
                .map(|c| {
                    let can_forget = c.segments.len() == 1;
                    let from_user = if can_forget {
                        let seg = &c.segments[0];
                        match seg.lang {
                            Lang::Zh => {
                                !seg.syllables.is_empty()
                                    && mem.zh_unigram_count(&seg.syllables, &seg.word) > 0.0
                            }
                            Lang::En => mem.en_unigram_count(&seg.word) > 0.0,
                        }
                    } else {
                        false
                    };
                    CandidateItem {
                        text: c.text.clone(),
                        can_forget,
                        from_user,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        CandidateWindowState {
            visible,
            page: cs.session.page() as u16,
            page_count: cs.session.page_count() as u16,
            highlighted: cs.session.highlighted_in_page() as u8,
            input_mode: mode_to_wire(self.input_mode),
            mode_changed: false,
            preedit_text: if visible {
                cs.session.preedit_display()
            } else {
                String::new()
            },
            items,
            caret: cs.caret,
        }
    }
}

/// Returns `true` when `-` should join an English/code token (e.g. `utf-8`, `x86-64`)
/// rather than paging candidates backward.
fn is_tech_token_continuation(raw: &str) -> bool {
    raw.bytes().any(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        || matches!(raw.to_ascii_lowercase().as_str(), "utf" | "x86" | "arm" | "win")
}

#[cfg(test)]
mod tests {
    use super::*;
    use mei_core::decoder::DecoderConfig;
    use mei_core::dict::ZhDict;
    use mei_core::memory::{MemoryConfig, UserMemory};
    use mei_core::syllable::parse_pinyin_sequence;
    use mei_dictc::{build_zh_dict, ZhBuildOptions, ZhEntry};

    fn make_dispatcher() -> ServerDispatcher {
        make_dispatcher_with_page_size(7)
    }

    fn make_dispatcher_with_page_size(page_size: usize) -> ServerDispatcher {
        let entries = vec![
            ZhEntry {
                word: "你好".into(),
                syllables: parse_pinyin_sequence("ni hao").unwrap(),
                weight: 50000.0,
            },
            ZhEntry {
                word: "世界".into(),
                syllables: parse_pinyin_sequence("shi jie").unwrap(),
                weight: 40000.0,
            },
            ZhEntry {
                word: "你".into(),
                syllables: parse_pinyin_sequence("ni").unwrap(),
                weight: 10000.0,
            },
            ZhEntry {
                word: "好".into(),
                syllables: parse_pinyin_sequence("hao").unwrap(),
                weight: 10000.0,
            },
        ];
        let (bytes, _) = build_zh_dict(entries, &ZhBuildOptions::default()).unwrap();
        let zh = ZhDict::from_bytes(&bytes).unwrap();
        let engine = Engine::new(
            zh,
            None,
            None,
            UserMemory::in_memory(MemoryConfig::default()),
            DecoderConfig::default(),
        );
        ServerDispatcher::new(engine, page_size)
    }

    fn send_key(
        d: &mut ServerDispatcher,
        sid: u64,
        vk: u16,
        ch: Option<char>,
        mods: KeyModifiers,
    ) -> (KeyResponse, Option<CandidateWindowState>) {
        // Mirror real Windows TSF flow: OnTestKeyDown -> if eaten, OnKeyDown.
        let (test_resp, _) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk,
            ch,
            modifiers: mods,
            is_key_up: false,
            test_only: true,
        });
        let Response::Key(tk) = test_resp else {
            panic!("expected KeyResponse");
        };
        if !tk.eaten {
            return (tk, None);
        }
        let (resp, ui) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk,
            ch,
            modifiers: mods,
            is_key_up: false,
            test_only: false,
        });
        let Response::Key(kr) = resp else {
            panic!("expected KeyResponse");
        };
        (kr, ui)
    }

    #[test]
    fn candidate_click_selects_even_after_tech_token_tail() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 150 })
        else {
            panic!();
        };
        let digit = |c: char| (c as u16, Some(c));
        for c in "ni-".chars() {
            let vk = if c == '-' { VK_OEM_MINUS } else { c.to_ascii_uppercase() as u16 };
            send_key(&mut d, sid, vk, Some(c), KeyModifiers::default());
        }

        // A real digit after a tech-token tail continues the token (`ni-1`).
        let (vk1, ch1) = digit('1');
        send_key(&mut d, sid, vk1, ch1, KeyModifiers::default());
        assert!(d.sessions[&sid].session.raw_input().ends_with("-1"));

        // An armed click whose synthetic digit is preempted by another key-down is dropped.
        d.arm_candidate_click(0);
        send_key(&mut d, sid, VK_OEM_MINUS, Some('-'), KeyModifiers::default());
        let (vk2, ch2) = digit('2');
        send_key(&mut d, sid, vk2, ch2, KeyModifiers::default());
        assert!(d.sessions[&sid].session.raw_input().ends_with("-1-2"));

        // A popup click arrives as the synthetic digit `idx + 1` and must select, not append.
        let raw_before = d.sessions[&sid].session.raw_input().to_string();
        d.arm_candidate_click(0);
        let (vk3, ch3) = digit('1');
        let (kr, _) = send_key(&mut d, sid, vk3, ch3, KeyModifiers::default());
        assert!(kr.eaten);
        let raw_after = d.sessions[&sid].session.raw_input().to_string();
        assert!(
            kr.commit_text.is_some() || d.sessions[&sid].session.remaining_input().len() < raw_before.len(),
            "click must select candidate 1, raw before={raw_before:?} after={raw_after:?}"
        );
        assert_ne!(raw_after, format!("{raw_before}1"));
    }

    #[test]
    fn menu_mode_switch_keeps_composition_and_punct_toggle_is_global() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: s1, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 40 })
        else {
            panic!();
        };

        // Ctrl+. flips the one global setting: menu state, live sessions and new sessions.
        assert!(d.menu_state().full_width_punct);
        send_key(&mut d, s1, VK_OEM_PERIOD, Some('.'), KeyModifiers(KeyModifiers::CTRL));
        assert!(!d.menu_state().full_width_punct);
        assert!(!d.sessions[&s1].session.full_width_punct());
        let (Response::SessionCreated { session_id: s2, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 41 })
        else {
            panic!();
        };
        assert!(!d.sessions[&s2].session.full_width_punct());

        // Language-bar / menu mode switch never discards an in-progress composition.
        for c in "nihao".chars() {
            send_key(&mut d, s1, c.to_ascii_uppercase() as u16, Some(c), KeyModifiers::default());
        }
        d.set_global_input_mode(InputMode::En);
        assert!(d.sessions[&s1].session.is_composing());
        let (kr, _) = send_key(&mut d, s1, VK_SPACE, Some(' '), KeyModifiers::default());
        assert_eq!(kr.commit_text.as_deref(), Some("你好"));
        let (k_a, _) = send_key(&mut d, s1, b'A' as u16, Some('a'), KeyModifiers::default());
        assert!(!k_a.eaten, "after the composition ends, En mode passes keys through");
    }

    #[test]
    fn page_size_uses_one_shared_range() {
        let d = make_dispatcher_with_page_size(3);
        assert_eq!(usize::from(d.menu_state().page_size), mei_ipc::MIN_CANDIDATES_PER_PAGE);
    }

    #[test]
    fn full_tsf_composing_commit_and_ui_visibility() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 100 })
        else {
            panic!();
        };

        for c in "nihao".chars() {
            let vk = c.to_ascii_uppercase() as u16;
            let (kr, ui) = send_key(&mut d, sid, vk, Some(c), KeyModifiers::default());
            assert!(kr.eaten);
            assert!(kr.preedit.is_some());
            assert!(ui.unwrap().visible);
        }

        let (kr, ui) = send_key(&mut d, sid, VK_SPACE, Some(' '), KeyModifiers::default());
        assert!(kr.eaten);
        assert_eq!(kr.commit_text.as_deref(), Some("你好"));
        assert!(kr.preedit.is_none());
        assert!(!ui.unwrap().visible);
    }

    #[test]
    fn bare_shift_toggles_mode_but_shift_plus_key_does_not() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 200 })
        else {
            panic!();
        };

        // 1. Shift down + 'A' + Shift up -> must NOT toggle mode.
        let (Response::Key(sd), _) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers(KeyModifiers::SHIFT),
            is_key_up: false,
            test_only: true,
        }) else {
            panic!();
        };
        assert!(!sd.eaten);
        let (ka, _) = send_key(
            &mut d,
            sid,
            b'A' as u16,
            Some('A'),
            KeyModifiers(KeyModifiers::SHIFT),
        );
        assert!(!ka.eaten);
        let (Response::Key(su), _) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers::default(),
            is_key_up: true,
            test_only: true,
        }) else {
            panic!();
        };
        assert!(!su.eaten);
        assert_eq!(su.input_mode, InputModeWire::Zh);

        // 2. Bare Shift down -> Shift up -> toggles Zh -> En.
        let _ = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers(KeyModifiers::SHIFT),
            is_key_up: false,
            test_only: true,
        });
        let (Response::Key(su_test), _) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers::default(),
            is_key_up: true,
            test_only: true,
        }) else {
            panic!();
        };
        assert!(su_test.eaten);
        let (Response::Key(su_exec), _) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers::default(),
            is_key_up: true,
            test_only: false,
        }) else {
            panic!();
        };
        assert_eq!(su_exec.input_mode, InputModeWire::En);

        // In En mode, lowercase 'a' passes straight through.
        let (ka_en, _) = send_key(&mut d, sid, b'A' as u16, Some('a'), KeyModifiers::default());
        assert!(!ka_en.eaten);
    }

    #[test]
    fn capslock_passes_through_and_punctuation_pairs_with_decimal_guard() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 300 })
        else {
            panic!();
        };

        let (k_caps, _) = send_key(
            &mut d,
            sid,
            b'A' as u16,
            Some('A'),
            KeyModifiers(KeyModifiers::CAPS_LOCK),
        );
        assert!(!k_caps.eaten);

        // Paired quotes: `"` alternates `“` / `”`.
        let (q1, _) = send_key(&mut d, sid, 0xDE, Some('"'), KeyModifiers(KeyModifiers::SHIFT));
        assert_eq!(q1.commit_text.as_deref(), Some("“"));
        let (q2, _) = send_key(&mut d, sid, 0xDE, Some('"'), KeyModifiers(KeyModifiers::SHIFT));
        assert_eq!(q2.commit_text.as_deref(), Some("”"));

        // Digit followed by `.` stays ASCII (not `。`).
        let (d3, _) = send_key(&mut d, sid, b'3' as u16, Some('3'), KeyModifiers::default());
        assert!(!d3.eaten);
        let (dot, _) = send_key(
            &mut d,
            sid,
            VK_OEM_PERIOD,
            Some('.'),
            KeyModifiers::default(),
        );
        assert!(!dot.eaten);
    }

    #[test]
    fn multi_session_isolation_and_backspace_undo() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: s1, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 1 })
        else {
            panic!();
        };
        let (Response::SessionCreated { session_id: s2, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 2 })
        else {
            panic!();
        };

        for c in "nihao".chars() {
            send_key(&mut d, s1, c.to_ascii_uppercase() as u16, Some(c), KeyModifiers::default());
        }
        let (kr, _) = send_key(&mut d, s1, VK_SPACE, Some(' '), KeyModifiers::default());
        assert_eq!(kr.commit_text.as_deref(), Some("你好"));
        let syls = parse_pinyin_sequence("ni hao").unwrap();
        assert!(d.engine().memory().zh_unigram_count(&syls, "你好") > 0.5);

        // Session 2 backspacing must NOT undo session 1's commit!
        d.handle(Request::CommittedBackspace {
            session_id: s2,
            deleted_utf16: 1,
        });
        assert!(d.engine().memory().zh_unigram_count(&syls, "你好") > 0.5);

        // Session 1 backspacing DOES undo its own commit.
        d.handle(Request::CommittedBackspace {
            session_id: s1,
            deleted_utf16: 1,
        });
        assert_eq!(d.engine().memory().zh_unigram_count(&syls, "你好"), 0.0);
    }

    #[test]
    fn comma_period_and_minus_equal_paging_respects_config() {
        use crate::config::PageKeys;

        let mut entries = Vec::new();
        for (i, w) in ["施", "时", "事", "是", "市", "使", "师", "十", "实"]
            .iter()
            .enumerate()
        {
            entries.push(ZhEntry {
                word: (*w).into(),
                syllables: parse_pinyin_sequence("shi").unwrap(),
                weight: 50000.0 - (i as f64) * 1000.0,
            });
        }
        let (bytes, _) = build_zh_dict(entries, &ZhBuildOptions::default()).unwrap();
        let zh = ZhDict::from_bytes(&bytes).unwrap();
        let engine = Engine::new(
            zh,
            None,
            None,
            UserMemory::in_memory(MemoryConfig::default()),
            DecoderConfig::default(),
        );
        let cfg = ServerConfig {
            page_keys: PageKeys::CommaPeriod,
            page_size: 5,
            ..ServerConfig::default()
        };
        let mut d = ServerDispatcher::with_config(engine, cfg, None);
        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 1 })
        else {
            panic!();
        };

        for c in "shi".chars() {
            send_key(&mut d, sid, c.to_ascii_uppercase() as u16, Some(c), KeyModifiers::default());
        }

        // Default CommaPeriod: `.` goes to page 1, `,` returns to page 0.
        let (kr_next, ui_next) =
            send_key(&mut d, sid, VK_OEM_PERIOD, Some('.'), KeyModifiers::default());
        assert!(kr_next.eaten);
        assert!(kr_next.commit_text.is_none());
        assert_eq!(ui_next.unwrap().page, 1);

        let (kr_prev, ui_prev) =
            send_key(&mut d, sid, VK_OEM_COMMA, Some(','), KeyModifiers::default());
        assert!(kr_prev.eaten);
        assert_eq!(ui_prev.unwrap().page, 0);

        // Live-switch to MinusEqual: `=` pages forward, `.` commits + `。`.
        d.apply_config(ServerConfig {
            page_keys: PageKeys::MinusEqual,
            page_size: 5,
            ..ServerConfig::default()
        });
        let (_, ui_eq) = send_key(&mut d, sid, VK_OEM_PLUS, Some('='), KeyModifiers::default());
        assert_eq!(ui_eq.unwrap().page, 1);
        let (_, ui_min) = send_key(&mut d, sid, VK_OEM_MINUS, Some('-'), KeyModifiers::default());
        assert_eq!(ui_min.unwrap().page, 0);

        let (kr_dot, _) = send_key(&mut d, sid, VK_OEM_PERIOD, Some('.'), KeyModifiers::default());
        assert_eq!(kr_dot.commit_text.as_deref(), Some("施。"));
    }

    #[test]
    fn forget_candidate_removes_user_word_and_marks_from_user() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 42 })
        else {
            panic!();
        };

        // Learn a custom English word via Enter.
        for c in "tokio".chars() {
            send_key(&mut d, sid, c.to_ascii_uppercase() as u16, Some(c), KeyModifiers::default());
        }
        let (kr, _) = send_key(&mut d, sid, VK_RETURN, Some('\r'), KeyModifiers::default());
        assert_eq!(kr.commit_text.as_deref(), Some("tokio"));

        // Re-type `tokio`: candidate 0 must be marked `can_forget && from_user`.
        let mut last_ui = None;
        for c in "tokio".chars() {
            let (_, ui) =
                send_key(&mut d, sid, c.to_ascii_uppercase() as u16, Some(c), KeyModifiers::default());
            last_ui = ui;
        }
        let ui = last_ui.unwrap();
        let idx = ui
            .items
            .iter()
            .position(|it| it.text == "tokio")
            .expect("tokio should be in candidates");
        assert!(ui.items[idx].can_forget);
        assert!(ui.items[idx].from_user);

        // Right-click forget deletes it from UserMemory and refreshes UI snapshot.
        let refreshed = d.forget_active_candidate(idx).expect("forget refreshes UI");
        assert!(refreshed.visible);
        assert_eq!(d.engine().memory().en_unigram_count("tokio"), 0.0);
        assert!(d.engine().memory().is_tombstoned("tokio"));
    }

    #[test]
    fn ui_less_session_suppresses_popup_and_serves_candidates_over_ipc() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 777 })
        else {
            panic!();
        };
        d.handle(Request::SetUiLess {
            session_id: sid,
            ui_less: true,
        });

        for c in "nihao".chars() {
            let (kr, ui) =
                send_key(&mut d, sid, c.to_ascii_uppercase() as u16, Some(c), KeyModifiers::default());
            assert!(kr.eaten);
            assert!(kr.preedit.is_some());
            // Server desktop popup must stay strictly hidden in UI-less fullscreen game mode.
            assert!(!ui.unwrap().visible);
        }

        let (Response::Candidates(page), _) = d.handle(Request::GetCandidates { session_id: sid })
        else {
            panic!("expected Candidates response");
        };
        assert!(page.visible);
        assert_eq!(page.items.first().map(String::as_str), Some("你好"));
    }

    fn tap_shift(d: &mut ServerDispatcher, sid: u64) -> (KeyResponse, Option<CandidateWindowState>) {
        let (Response::Key(sd), _) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers(KeyModifiers::SHIFT),
            is_key_up: false,
            test_only: true,
        }) else {
            panic!();
        };
        assert!(!sd.eaten);
        let (Response::Key(su_test), _) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers::default(),
            is_key_up: true,
            test_only: true,
        }) else {
            panic!();
        };
        assert!(su_test.eaten);
        let (Response::Key(su_exec), ui) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers::default(),
            is_key_up: true,
            test_only: false,
        }) else {
            panic!();
        };
        (su_exec, ui)
    }

    #[test]
    fn shift_while_composing_commits_raw_letters_and_enters_direct_en_mode() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: s1, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 10 })
        else {
            panic!();
        };
        let (Response::SessionCreated { session_id: s2, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 20 })
        else {
            panic!();
        };

        // Type "nihao" so the candidate popup is active.
        for c in "nihao".chars() {
            let (kr, ui) =
                send_key(&mut d, s1, c.to_ascii_uppercase() as u16, Some(c), KeyModifiers::default());
            assert!(kr.eaten);
            assert!(ui.unwrap().visible);
        }

        // Tap Shift: commits exact raw letters "nihao", hides candidates, enters En mode globally.
        let (kr, ui) = tap_shift(&mut d, s1);
        assert!(kr.eaten);
        assert_eq!(kr.commit_text.as_deref(), Some("nihao"));
        assert!(kr.preedit.is_none());
        assert_eq!(kr.input_mode, InputModeWire::En);
        let ui = ui.unwrap();
        assert!(!ui.visible);
        assert_eq!(ui.input_mode, InputModeWire::En);
        assert!(ui.mode_changed);

        // Direct input mode passes lowercase letters, punctuation, and Ctrl+. straight through.
        let (k_a, _) = send_key(&mut d, s1, b'A' as u16, Some('a'), KeyModifiers::default());
        assert!(!k_a.eaten);
        let (k_comma, _) = send_key(&mut d, s1, VK_OEM_COMMA, Some(','), KeyModifiers::default());
        assert!(!k_comma.eaten);
        let (k_ctrl_dot, _) = send_key(
            &mut d,
            s1,
            VK_OEM_PERIOD,
            Some('.'),
            KeyModifiers(KeyModifiers::CTRL),
        );
        assert!(!k_ctrl_dot.eaten);

        // Existing session s2 and newly created session s3 inherit En direct-input mode.
        let (k_s2, _) = send_key(&mut d, s2, b'A' as u16, Some('a'), KeyModifiers::default());
        assert!(!k_s2.eaten);
        assert_eq!(k_s2.input_mode, InputModeWire::En);
        let (Response::SessionCreated { session_id: s3, input_mode }, _) =
            d.handle(Request::CreateSession { client_pid: 30 })
        else {
            panic!();
        };
        assert_eq!(input_mode, InputModeWire::En);
        let (k_s3, _) = send_key(&mut d, s3, b'B' as u16, Some('b'), KeyModifiers::default());
        assert!(!k_s3.eaten);

        // Focus loss preserves En mode in UI snapshot.
        let (_, blur_ui) = d.handle(Request::FocusChanged {
            session_id: s3,
            focused: false,
        });
        assert_eq!(blur_ui.unwrap().input_mode, InputModeWire::En);

        // Tap Shift again returns to Zh mode and resumes Chinese composition.
        let (kr_back, ui_back) = tap_shift(&mut d, s1);
        assert_eq!(kr_back.input_mode, InputModeWire::Zh);
        assert!(kr_back.commit_text.is_none());
        let ui_back = ui_back.unwrap();
        assert_eq!(ui_back.input_mode, InputModeWire::Zh);
        assert!(ui_back.mode_changed);
        let (k_zh, ui_zh) = send_key(&mut d, s1, b'N' as u16, Some('n'), KeyModifiers::default());
        assert!(k_zh.eaten);
        assert!(ui_zh.unwrap().visible);
    }

    #[test]
    fn shift_key_repeat_after_combo_does_not_toggle_mode() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 99 })
        else {
            panic!();
        };

        // Initial Shift down -> Shift+A -> auto-repeat Shift down -> Shift up.
        let _ = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers(KeyModifiers::SHIFT),
            is_key_up: false,
            test_only: true,
        });
        let _ = send_key(
            &mut d,
            sid,
            b'A' as u16,
            Some('A'),
            KeyModifiers(KeyModifiers::SHIFT),
        );
        // Key-repeat WM_KEYDOWN for Shift must NOT re-arm bare_shift_pending.
        let _ = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers(KeyModifiers::SHIFT | KeyModifiers::KEY_REPEAT),
            is_key_up: false,
            test_only: true,
        });
        let (Response::Key(su), _) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers::default(),
            is_key_up: true,
            test_only: true,
        }) else {
            panic!();
        };
        assert!(!su.eaten);
        assert_eq!(su.input_mode, InputModeWire::Zh);
    }

    #[test]
    fn single_ipc_direct_keydown_preserves_decimal_guard_and_commit() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession { client_pid: 101 })
        else {
            panic!();
        };

        let mut direct = |vk: u16, ch: Option<char>, mods: KeyModifiers| -> KeyResponse {
            let (Response::Key(kr), _) = d.handle(Request::KeyEvent {
                session_id: sid,
                vk,
                ch,
                modifiers: mods,
                is_key_up: false,
                test_only: false,
            }) else {
                panic!("expected KeyResponse");
            };
            kr
        };

        // Direct 1-IPC idle digit followed by `.` keeps decimal `.` (not `。`).
        assert!(!direct(b'3' as u16, Some('3'), KeyModifiers::default()).eaten);
        assert!(!direct(VK_OEM_PERIOD, Some('.'), KeyModifiers::default()).eaten);

        // Direct 1-IPC composition and Space commit.
        for c in "nihao".chars() {
            let kr = direct(c.to_ascii_uppercase() as u16, Some(c), KeyModifiers::default());
            assert!(kr.eaten);
            assert!(kr.preedit.is_some());
        }
        let committed = direct(VK_SPACE, Some(' '), KeyModifiers::default());
        assert!(committed.eaten);
        assert_eq!(committed.commit_text.as_deref(), Some("你好"));
        assert!(committed.preedit.is_none());
    }
}
