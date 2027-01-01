//! Cross-platform multi-session IME dispatcher for `mei-server`.
//!
//! Owns the single shared `Engine` (read-only mmap dicts/LM + single-writer `UserMemory`)
//! and a map of per-client/per-window `Session`s. Runs and tests natively on both Linux
//! and Windows.

use crate::config::{PageKeys, ServerConfig};
use mei_core::decoder::{CandidateKind, LmBackend};
use mei_core::memory::Lang;
use mei_core::session::{Engine, InputMode, Session};
use mei_core::syllable::FuzzyFlags;
use mei_ipc::{
    is_context_breaking_nav_vk, is_non_shift_modifier_vk, is_shift_vk, menu_cmd, CandidateItem,
    CandidatePageWire, CandidateWindowState, CaretRect, FuzzyWire, InputModeWire, KeyModifiers,
    KeyResponse, LmBackendWire, MenuStateWire, PageKeysWire, PreeditPayload, Request, Response,
};
use std::collections::HashMap;
use std::path::PathBuf;

// Standard Windows Virtual-Key codes (`winuser.h`) re-exported from `mei-ipc` so
// `dispatcher.rs` compiles and tests identically on Linux and Windows.
pub use mei_ipc::{
    VK_BACK, VK_CAPITAL, VK_CONTROL, VK_DELETE, VK_DOWN, VK_END, VK_HOME, VK_LCONTROL, VK_LEFT,
    VK_LMENU, VK_LSHIFT, VK_LWIN, VK_MENU, VK_NEXT, VK_PRIOR, VK_RCONTROL, VK_RETURN, VK_RIGHT,
    VK_RMENU, VK_RSHIFT, VK_RWIN, VK_SHIFT, VK_TAB, VK_UP,
};
pub const VK_ESCAPE: u16 = 0x1B;
pub const VK_SPACE: u16 = 0x20;
pub const VK_OEM_PLUS: u16 = 0xBB; // '=' / '+'
pub const VK_OEM_COMMA: u16 = 0xBC; // ',' / '<'
pub const VK_OEM_MINUS: u16 = 0xBD; // '-' / '_'
pub const VK_OEM_PERIOD: u16 = 0xBE; // '.' / '>'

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
        engine.set_lm_backend(config.lm_backend);
        config.lm_backend = engine.lm_backend();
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

    /// Returns `(Arc<NeuralLm>, active_neural_context)` when `LmBackend::Neural` is active so
    /// `pipe_win` can pre-warm the KV-Cache *after* sending the IPC reply without holding the
    /// `ServerDispatcher` mutex.
    pub fn pending_neural_warmup(
        &self,
    ) -> Option<(std::sync::Arc<mei_core::neural::NeuralLm>, String)> {
        if self.engine.lm_backend() != LmBackend::Neural {
            return None;
        }
        let nlm = self.engine.neural_lm.as_ref()?;
        let sid = self.active_session?;
        let ctx = self.sessions.get(&sid)?.session.neural_context();
        if ctx.is_empty() {
            return None;
        }
        Some((std::sync::Arc::clone(nlm), ctx.to_owned()))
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
        let lm_backend = match self.engine.lm_backend() {
            LmBackend::Ngram => LmBackendWire::Ngram,
            LmBackend::Neural => LmBackendWire::Neural,
        };
        MenuStateWire {
            input_mode: mode_to_wire(self.input_mode),
            page_keys,
            page_size: self.config.page_size as u8,
            fuzzy,
            lm_backend,
            neural_available: self.engine.has_neural_lm(),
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
        let prev_lm = self.engine.lm_backend();
        self.engine.set_lm_backend(config.lm_backend);
        let next_lm = self.engine.lm_backend();
        config.lm_backend = next_lm;
        if let Some(path) = &self.config_path {
            let _ = config.save(path);
        }
        let needs_redecode = self.config.fuzzy != config.fuzzy || prev_lm != next_lm;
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

    /// Executes a mode/configuration `menu_cmd::*` command and persists any changed setting.
    pub fn apply_menu_command(&mut self, cmd: u32) -> Option<CandidateWindowState> {
        match cmd {
            menu_cmd::MODE_ZH => return Some(self.set_global_input_mode(InputMode::Zh)),
            menu_cmd::MODE_EN => return Some(self.set_global_input_mode(InputMode::En)),
            _ => {}
        }
        let mut cfg = self.config.clone();
        match cmd {
            menu_cmd::PAGE_COMMA_PERIOD => cfg.page_keys = PageKeys::CommaPeriod,
            menu_cmd::PAGE_MINUS_EQUAL => cfg.page_keys = PageKeys::MinusEqual,
            menu_cmd::PAGE_BOTH => cfg.page_keys = PageKeys::Both,
            menu_cmd::SIZE_5 => cfg.page_size = 5,
            menu_cmd::SIZE_7 => cfg.page_size = 7,
            menu_cmd::SIZE_9 => cfg.page_size = 9,
            menu_cmd::FUZZY_NONE => cfg.fuzzy = FuzzyFlags::NONE,
            menu_cmd::FUZZY_COMMON => cfg.fuzzy = FuzzyFlags::COMMON,
            menu_cmd::FUZZY_ALL => cfg.fuzzy = FuzzyFlags::ALL,
            menu_cmd::LM_NGRAM => cfg.lm_backend = LmBackend::Ngram,
            menu_cmd::LM_NEURAL => {
                if !self.engine.has_neural_lm() {
                    return None;
                }
                cfg.lm_backend = LmBackend::Neural;
            }
            menu_cmd::FULL_PUNCT => cfg.full_width_punct = !cfg.full_width_punct,
            _ => return None,
        }
        self.apply_config(cfg)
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

    pub fn session(&self, session_id: u64) -> Option<&Session> {
        self.sessions.get(&session_id).map(|cs| &cs.session)
    }

    pub fn redecode_session(&mut self, session_id: u64) {
        if let Some(cs) = self.sessions.get_mut(&session_id)
            && cs.session.is_composing()
        {
            cs.session.redecode(&self.engine);
        }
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
            Request::CreateSession => {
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
            } => self.handle_key_event(session_id, vk, ch, modifiers, is_key_up),
        }
    }

    fn handle_key_event(
        &mut self,
        session_id: u64,
        vk: u16,
        ch: Option<char>,
        modifiers: KeyModifiers,
        is_key_up: bool,
    ) -> (Response, Option<CandidateWindowState>) {
        if !self.sessions.contains_key(&session_id) {
            return (Response::Error("unknown session".into()), None);
        }
        self.active_session = Some(session_id);
        // Any key-down consumes the click marker, so a click whose synthetic
        // digit never arrived cannot hijack a later real digit.
        let clicked_idx = if is_key_up {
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
                // falsely re-arms the bare-Shift toggle.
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

        // Pure non-Shift modifier keydowns (Ctrl / Alt / Win / CapsLock) never consume or alter
        // composition, rollback window, or rolling context.
        if is_non_shift_modifier_vk(vk) {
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
            let mut cfg = self.config.clone();
            cfg.full_width_punct = !cfg.full_width_punct;
            let ui = self.apply_config(cfg);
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
            self.handle_composing_key(session_id, vk, ch, modifiers, clicked_idx)
        } else {
            self.handle_idle_key(session_id, vk, ch, modifiers)
        }
    }

    fn handle_idle_key(
        &mut self,
        session_id: u64,
        vk: u16,
        ch: Option<char>,
        modifiers: KeyModifiers,
    ) -> (Response, Option<CandidateWindowState>) {
        let mode = self.sessions[&session_id].session.input_mode();
        let mode_w = mode_to_wire(mode);

        // Pass through shortcut combos, CapsLock, or En direct mode. Document mutations from
        // shortcuts (`Ctrl+Backspace` / `Ctrl+Z` rollback vs `Ctrl+V` / `Ctrl+X` / `Ctrl+A` reset)
        // are observed authoritatively via TSF `ITfTextEditSink::OnEndEdit` (`CommittedSpan`),
        // so non-mutating chords (`Ctrl+S`, `Ctrl+C`, `Ctrl+.`) preserve rolling context & undo.
        if modifiers.has_shortcut_mod() {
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
        if modifiers.caps_lock() || mode == InputMode::En {
            if let Some(c) = ch {
                if mode == InputMode::Zh {
                    // CapsLock printable characters inserted while in Zh mode extend `neural_context`
                    // so subsequent Backspaces trim the typed uppercase letters instead of prior Zh words.
                    let cs = self.sessions.get_mut(&session_id).unwrap();
                    cs.session.note_direct_text(c, &mut self.engine);
                }
            } else if is_context_breaking_nav_vk(vk) {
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
                let cs = self.sessions.get_mut(&session_id).unwrap();
                let mapped = cs
                    .session
                    .map_punctuation(c)
                    .map(str::to_owned)
                    .unwrap_or_else(|| c.to_string());
                cs.session.note_committed_punct(&mapped, &mut self.engine);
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

            // Direct pass-through char (digits, uppercase via Shift, spaces, half-width symbols).
            let cs = self.sessions.get_mut(&session_id).unwrap();
            cs.session.note_direct_text(c, &mut self.engine);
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
        clicked_idx: Option<usize>,
    ) -> (Response, Option<CandidateWindowState>) {
        let mode_w = mode_to_wire(self.sessions[&session_id].session.input_mode());

        // Ctrl+Delete forgets highlighted single-word user memory entry.
        if vk == VK_DELETE && modifiers.ctrl() && !modifiers.alt() && !modifiers.win() {
            let cs = self.sessions.get_mut(&session_id).unwrap();
            let _ = cs.session.forget_highlighted(&mut self.engine);
            return self.finish_composing_response(session_id, None);
        }

        // Ctrl+Left / Ctrl+Right moves preedit cursor (and Left/Right also moves preedit cursor).
        if modifiers.has_shortcut_mod() {
            if modifiers.ctrl()
                && !modifiers.alt()
                && !modifiers.win()
                && matches!(vk, VK_LEFT | VK_RIGHT)
            {
                let cs = self.sessions.get_mut(&session_id).unwrap();
                cs.session
                    .move_cursor(if vk == VK_LEFT { -1 } else { 1 });
                return self.finish_composing_response(session_id, None);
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
                let commit_text = self
                    .sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .select_highlighted(&mut self.engine);
                return self.finish_composing_response(session_id, commit_text);
            }
            VK_RETURN => {
                let commit_text = self
                    .sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .commit_raw(&mut self.engine);
                return self.finish_composing_response(session_id, commit_text);
            }
            VK_ESCAPE => {
                self.sessions.get_mut(&session_id).unwrap().session.clear();
                return self.finish_composing_response(session_id, None);
            }
            VK_BACK => {
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .backspace(&self.engine);
                return self.finish_composing_response(session_id, None);
            }
            VK_DELETE => {
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .delete_forward(&self.engine);
                return self.finish_composing_response(session_id, None);
            }
            VK_LEFT | VK_RIGHT => {
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .move_cursor(if vk == VK_LEFT { -1 } else { 1 });
                return self.finish_composing_response(session_id, None);
            }
            VK_HOME | VK_END => {
                let cs = self.sessions.get_mut(&session_id).unwrap();
                if vk == VK_HOME {
                    cs.session.move_cursor_home();
                } else {
                    cs.session.move_cursor_end();
                }
                return self.finish_composing_response(session_id, None);
            }
            VK_UP | VK_DOWN => {
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .move_highlight(if vk == VK_UP { -1 } else { 1 });
                return self.finish_composing_response(session_id, None);
            }
            VK_PRIOR => {
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .prev_page();
                return self.finish_composing_response(session_id, None);
            }
            VK_NEXT => {
                self.sessions
                    .get_mut(&session_id)
                    .unwrap()
                    .session
                    .next_page();
                return self.finish_composing_response(session_id, None);
            }
            VK_TAB => {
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
                let cs = self.sessions.get_mut(&session_id).unwrap();
                if c == '-' {
                    cs.session.prev_page();
                } else {
                    cs.session.next_page();
                }
                return self.finish_composing_response(session_id, None);
            }
        }

        // Digit keys `1..=9` / `0`: continue tech tokens (e.g. `utf-16`, `x86_64`, `mp3`),
        // otherwise select candidate `1..=page_size` (ignoring out-of-range digits cleanly).
        if c.is_ascii_digit() {
            let cs = self.sessions.get_mut(&session_id).unwrap();
            let clicked = c != '0' && clicked_idx == Some((c as u8 - b'1') as usize);
            let consumed = cs.session.raw_input().len() - cs.session.remaining_input().len();
            let prev_byte = cs
                .session
                .cursor()
                .checked_sub(1)
                .filter(|&pos| pos >= consumed)
                .and_then(|pos| cs.session.raw_input().as_bytes().get(pos).copied());
            let continue_digit = !clicked
                && (prev_byte.is_some_and(|b| {
                    b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'_' | b'#')
                }) || (cs.session.candidates().len() == 1
                    && cs.session.candidates()[0].kind == CandidateKind::RawAscii));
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
            self.sessions
                .get_mut(&session_id)
                .unwrap()
                .session
                .push_char(c, &self.engine);
            return self.finish_composing_response(session_id, None);
        }

        // Punctuation while composing commits the complete phrase + mapped punctuation.
        if c.is_ascii_punctuation() {
            let cs = self.sessions.get_mut(&session_id).unwrap();
            let mut committed = cs
                .session
                .commit_complete(&mut self.engine)
                .unwrap_or_default();
            if let Some(mapped) = cs.session.map_punctuation(c) {
                committed.push_str(mapped);
                cs.session.note_committed_punct(mapped, &mut self.engine);
            } else {
                committed.push(c);
                cs.session.note_direct_text(c, &mut self.engine);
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
        // Production TSF flow: each key-down is executed exactly once.
        let (resp, ui) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk,
            ch,
            modifiers: mods,
            is_key_up: false,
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
            d.handle(Request::CreateSession)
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
            d.handle(Request::CreateSession)
        else {
            panic!();
        };

        // Ctrl+. flips the one global setting: menu state, live sessions and new sessions.
        assert!(d.menu_state().full_width_punct);
        send_key(&mut d, s1, VK_OEM_PERIOD, Some('.'), KeyModifiers(KeyModifiers::CTRL));
        assert!(!d.menu_state().full_width_punct);
        assert!(!d.sessions[&s1].session.full_width_punct());
        let (Response::SessionCreated { session_id: s2, .. }, _) =
            d.handle(Request::CreateSession)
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
            d.handle(Request::CreateSession)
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
            d.handle(Request::CreateSession)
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
        }) else {
            panic!();
        };
        assert!(!su.eaten);
        assert_eq!(su.input_mode, InputModeWire::Zh);

        // 2. Bare Shift down -> Shift up -> toggles Zh -> En.
        let (su, _) = tap_shift(&mut d, sid);
        assert!(su.eaten);
        assert_eq!(su.input_mode, InputModeWire::En);

        // In En mode, lowercase 'a' passes straight through.
        let (ka_en, _) = send_key(&mut d, sid, b'A' as u16, Some('a'), KeyModifiers::default());
        assert!(!ka_en.eaten);
    }

    #[test]
    fn capslock_passes_through_and_punctuation_pairs_with_decimal_guard() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession)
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
            d.handle(Request::CreateSession)
        else {
            panic!();
        };
        let (Response::SessionCreated { session_id: s2, .. }, _) =
            d.handle(Request::CreateSession)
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
            d.handle(Request::CreateSession)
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
            d.handle(Request::CreateSession)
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
            d.handle(Request::CreateSession)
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
        }) else {
            panic!();
        };
        assert!(!sd.eaten);
        let (Response::Key(su), ui) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers::default(),
            is_key_up: true,
        }) else {
            panic!();
        };
        (su, ui)
    }

    #[test]
    fn shift_while_composing_commits_raw_letters_and_enters_direct_en_mode() {
        let mut d = make_dispatcher();
        let (Response::SessionCreated { session_id: s1, .. }, _) =
            d.handle(Request::CreateSession)
        else {
            panic!();
        };
        let (Response::SessionCreated { session_id: s2, .. }, _) =
            d.handle(Request::CreateSession)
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
            d.handle(Request::CreateSession)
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
            d.handle(Request::CreateSession)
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
        });
        let (Response::Key(su), _) = d.handle(Request::KeyEvent {
            session_id: sid,
            vk: VK_SHIFT,
            ch: None,
            modifiers: KeyModifiers::default(),
            is_key_up: true,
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
            d.handle(Request::CreateSession)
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

    fn tiny_server_neural_lm() -> std::sync::Arc<mei_core::neural::NeuralLm> {
        let mut tokens = vec![
            "<unk>".to_string(),
            "<s>".into(),
            "</s>".into(),
            "<pad>".into(),
        ];
        let mut types = vec![2i32, 3, 3, 3];
        for b in 0..=255u8 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(6);
        }
        tokens.push("\u{2581}".into());
        types.push(1);
        let n_vocab = tokens.len();
        let n_embd = 64usize;
        let n_ff = 64usize;

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let f32_bytes = |v: f32, n: usize| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for _ in 0..n {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };

        let tensors: Vec<(&str, Vec<u64>, Vec<u8>)> = vec![
            ("token_embd.weight", vec![n_embd as u64, n_vocab as u64], f32_bytes(0.01, n_vocab * n_embd)),
            ("output_norm.weight", vec![n_embd as u64], f32_bytes(1.0, n_embd)),
            ("blk.0.attn_norm.weight", vec![n_embd as u64], f32_bytes(1.0, n_embd)),
            ("blk.0.attn_q.weight", vec![n_embd as u64, n_embd as u64], f32_bytes(0.0, n_embd * n_embd)),
            ("blk.0.attn_k.weight", vec![n_embd as u64, 32], f32_bytes(0.0, 32 * n_embd)),
            ("blk.0.attn_v.weight", vec![n_embd as u64, 32], f32_bytes(0.0, 32 * n_embd)),
            ("blk.0.attn_q_norm.weight", vec![32], f32_bytes(1.0, 32)),
            ("blk.0.attn_k_norm.weight", vec![32], f32_bytes(1.0, 32)),
            ("blk.0.attn_output.weight", vec![n_embd as u64, n_embd as u64], f32_bytes(0.0, n_embd * n_embd)),
            ("blk.0.ffn_norm.weight", vec![n_embd as u64], f32_bytes(1.0, n_embd)),
            ("blk.0.ffn_gate.weight", vec![n_embd as u64, n_ff as u64], f32_bytes(0.0, n_ff * n_embd)),
            ("blk.0.ffn_up.weight", vec![n_embd as u64, n_ff as u64], f32_bytes(0.0, n_ff * n_embd)),
            ("blk.0.ffn_down.weight", vec![n_ff as u64, n_embd as u64], f32_bytes(0.0, n_ff * n_embd)),
        ];

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&12u64.to_le_bytes());
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "qwen3");
        push_kv_u32(&mut out, "qwen3.block_count", 1);
        push_kv_u32(&mut out, "qwen3.embedding_length", n_embd as u32);
        push_kv_u32(&mut out, "qwen3.feed_forward_length", n_ff as u32);
        push_kv_u32(&mut out, "qwen3.attention.head_count", 2);
        push_kv_u32(&mut out, "qwen3.attention.head_count_kv", 1);
        push_kv_u32(&mut out, "qwen3.attention.key_length", 32);
        push_kv_u32(&mut out, "qwen3.context_length", 128);
        push_kv_u32(&mut out, "tokenizer.ggml.bos_token_id", 1);
        push_kv_u32(&mut out, "tokenizer.ggml.eos_token_id", 2);
        push_str(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            push_str(&mut out, t);
        }
        push_str(&mut out, "tokenizer.ggml.token_type");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&(types.len() as u64).to_le_bytes());
        for &ty in &types {
            out.extend_from_slice(&ty.to_le_bytes());
        }
        let mut data_blob = Vec::new();
        for (name, dims, raw) in &tensors {
            while !data_blob.len().is_multiple_of(32) {
                data_blob.push(0);
            }
            let rel_off = data_blob.len() as u64;
            data_blob.extend_from_slice(raw);
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&rel_off.to_le_bytes());
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.extend_from_slice(&data_blob);
        std::sync::Arc::new(mei_core::neural::NeuralLm::from_bytes(&out).unwrap())
    }

    #[test]
    fn menu_switches_lm_backend_persists_config_and_keeps_clause_context() {
        let dir = std::env::temp_dir().join(format!("mei_disp_lm_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg_path = dir.join("config.toml");

        let mut d = make_dispatcher();
        // Without a loaded neural model, `neural_available` is false and `LM_NEURAL` is a no-op.
        assert!(!d.menu_state().neural_available);
        assert_eq!(d.menu_state().lm_backend, LmBackendWire::Ngram);
        assert!(d.apply_menu_command(menu_cmd::LM_NEURAL).is_none());
        assert_eq!(d.engine().lm_backend(), LmBackend::Ngram);

        // Attach a neural model and bind `config_path`: menu switches live and persists `lm_backend`.
        let mut eng = make_dispatcher().engine;
        eng.set_neural_lm(Some(tiny_server_neural_lm()));
        let mut d = ServerDispatcher::with_config(eng, ServerConfig::default(), Some(cfg_path.clone()));
        assert!(d.menu_state().neural_available);
        assert_eq!(d.menu_state().lm_backend, LmBackendWire::Ngram);

        let (Response::SessionCreated { session_id: sid, .. }, _) =
            d.handle(Request::CreateSession)
        else {
            panic!();
        };
        d.handle(Request::FocusChanged {
            session_id: sid,
            focused: true,
        });

        // Start composing, then switch LM via menu -> live redecode + persisted config!
        for c in "nihao".chars() {
            send_key(&mut d, sid, c.to_ascii_uppercase() as u16, Some(c), KeyModifiers::default());
        }
        let ui = d.apply_menu_command(menu_cmd::LM_NEURAL).unwrap();
        assert!(ui.visible);
        assert_eq!(d.engine().lm_backend(), LmBackend::Neural);
        assert_eq!(d.menu_state().lm_backend, LmBackendWire::Neural);
        assert_eq!(ServerConfig::load(&cfg_path).lm_backend, LmBackend::Neural);

        // Commit with `!` while composing -> `neural_context` retains `"你好！"` across punctuation!
        let (kr_bang, _) = send_key(&mut d, sid, b'1' as u16, Some('!'), KeyModifiers(KeyModifiers::SHIFT));
        assert_eq!(kr_bang.commit_text.as_deref(), Some("你好！"));
        assert_eq!(d.session(sid).unwrap().neural_context(), "你好！");

        // Idle comma `,` maps to `，` and extends `neural_context` to `"你好！，"`, while idle Return resets it.
        let (kr_comma, _) = send_key(&mut d, sid, VK_OEM_COMMA, Some(','), KeyModifiers::default());
        assert_eq!(kr_comma.commit_text.as_deref(), Some("，"));
        assert_eq!(d.session(sid).unwrap().neural_context(), "你好！，");

        send_key(&mut d, sid, VK_RETURN, None, KeyModifiers::default());
        assert!(d.session(sid).unwrap().neural_context().is_empty());

        // CapsLock uppercase characters in Zh mode append to `neural_context` so subsequent
        // Backspaces delete the uppercase letters rather than prior Chinese context, while
        // shortcut chords (`Ctrl+V`) and idle `VK_DELETE` reset context cleanly.
        for c in "nihao".chars() {
            send_key(&mut d, sid, c.to_ascii_uppercase() as u16, Some(c), KeyModifiers::default());
        }
        send_key(&mut d, sid, VK_SPACE, Some(' '), KeyModifiers::default());
        assert_eq!(d.session(sid).unwrap().neural_context(), "你好");
        send_key(&mut d, sid, b'A' as u16, Some('A'), KeyModifiers(KeyModifiers::CAPS_LOCK));
        send_key(&mut d, sid, b'B' as u16, Some('B'), KeyModifiers(KeyModifiers::CAPS_LOCK));
        assert_eq!(d.session(sid).unwrap().neural_context(), "你好AB");
        d.handle(Request::CommittedBackspace {
            session_id: sid,
            deleted_utf16: 2,
        });
        assert_eq!(d.session(sid).unwrap().neural_context(), "你好");
        // Bare `VK_CONTROL` down + `Ctrl+.` punctuation toggle + `Ctrl+Backspace` (`CommittedBackspace`)
        // must NOT prematurely clear `neural_context` or `recent_commit`; paste/cut `OnEndEdit`
        // (`Request::ContextReset`) resets rolling context cleanly.
        send_key(&mut d, sid, VK_CONTROL, None, KeyModifiers(KeyModifiers::CTRL));
        send_key(&mut d, sid, VK_OEM_PERIOD, Some('.'), KeyModifiers(KeyModifiers::CTRL));
        assert_eq!(d.session(sid).unwrap().neural_context(), "你好");
        send_key(&mut d, sid, VK_OEM_PERIOD, Some('.'), KeyModifiers(KeyModifiers::CTRL));
        send_key(&mut d, sid, VK_CONTROL, None, KeyModifiers(KeyModifiers::CTRL));
        send_key(&mut d, sid, VK_BACK, None, KeyModifiers(KeyModifiers::CTRL));
        d.handle(Request::CommittedBackspace {
            session_id: sid,
            deleted_utf16: 1,
        });
        assert_eq!(d.session(sid).unwrap().neural_context(), "你");
        d.handle(Request::ContextReset { session_id: sid });
        assert!(d.session(sid).unwrap().neural_context().is_empty());

        // Switching back to Ngram updates both runtime and persisted config.
        d.apply_menu_command(menu_cmd::LM_NGRAM);
        assert_eq!(d.engine().lm_backend(), LmBackend::Ngram);
        assert_eq!(ServerConfig::load(&cfg_path).lm_backend, LmBackend::Ngram);

        // Corrupt lazy GGUF path: default Ngram startup succeeds lazily, and a failed switch to
        // Neural rolls back both runtime and persisted `config.toml` to `LmBackend::Ngram`.
        let bad_gguf = dir.join("corrupt.gguf");
        std::fs::write(&bad_gguf, b"CORRUPT_GGUF_HEADER").unwrap();
        d.engine_mut().set_neural_lm(None);
        d.engine_mut().set_neural_model_path(Some(bad_gguf));
        assert!(d.engine().has_neural_lm());
        d.apply_menu_command(menu_cmd::LM_NEURAL);
        assert_eq!(d.engine().lm_backend(), LmBackend::Ngram);
        assert_eq!(d.config().lm_backend, LmBackend::Ngram);
        assert_eq!(ServerConfig::load(&cfg_path).lm_backend, LmBackend::Ngram);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
