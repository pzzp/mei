//! Interactive TUI IME simulator (`mei-cli tui`) using `ratatui` + `crossterm`.
//!
//! Lets you experience typing feel directly in the terminal: inline preedit,
//! live candidate bar with horizontal viewport tracking, pagination, partial commits,
//! mid-edit preedit cursor, raw English Enter commit, Ctrl+D/Delete user-memory
//! forgetting, live fuzzy/typo/auto-space toggles, and real-time latency & causal telemetry.

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use mei_core::decoder::{CandidateKind, LmBackend};
use mei_core::memory::Lang;
use mei_core::session::{Engine, InputMode, Session};
use mei_core::syllable::FuzzyFlags;
use mei_ipc::{KeyModifiers as IpcMods, Request, Response};
use mei_server::config::ServerConfig;
use mei_server::dispatcher::{
    ServerDispatcher, VK_BACK, VK_DELETE, VK_DOWN, VK_END, VK_ESCAPE, VK_HOME, VK_LEFT, VK_NEXT,
    VK_OEM_COMMA, VK_OEM_MINUS, VK_OEM_PERIOD, VK_OEM_PLUS, VK_PRIOR, VK_RETURN, VK_RIGHT,
    VK_SHIFT, VK_SPACE, VK_TAB, VK_UP,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Terminal;
use std::io;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// RAII guard guaranteeing terminal raw mode & alternate screen are restored on exit or panic.
struct TerminalGuard {
    in_alt_screen: bool,
}

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut guard = Self {
            in_alt_screen: false,
        };
        execute!(io::stdout(), EnterAlternateScreen)?;
        guard.in_alt_screen = true;
        Ok(guard)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        if self.in_alt_screen {
            let _ = execute!(io::stdout(), LeaveAlternateScreen);
        }
    }
}

struct TuiApp {
    document: String,
    dispatcher: ServerDispatcher,
    session_id: u64,
    show_debug: bool,
    status_toast: String,
    should_quit: bool,
}

impl TuiApp {
    fn new(engine: Engine) -> Self {
        let config = ServerConfig {
            fuzzy: engine.config.dag.fuzzy,
            lm_backend: engine.lm_backend(),
            ..ServerConfig::default()
        };
        let mut dispatcher = ServerDispatcher::with_config(engine, config, None);
        let (Response::SessionCreated { session_id, .. }, _) =
            dispatcher.handle(Request::CreateSession)
        else {
            unreachable!("CreateSession always returns SessionCreated");
        };
        dispatcher.handle(Request::FocusChanged {
            session_id,
            focused: true,
        });
        Self {
            document: String::new(),
            dispatcher,
            session_id,
            show_debug: true,
            status_toast: "就绪 — 直接打字体验全拼与中英混输 (Ctrl+Q 退出)".into(),
            should_quit: false,
        }
    }

    fn session(&self) -> &Session {
        self.dispatcher
            .session(self.session_id)
            .expect("TUI session exists")
    }

    fn engine(&self) -> &Engine {
        self.dispatcher.engine()
    }

    fn handle_key(&mut self, key: KeyEvent) {
        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            return;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);

        // TUI-only shell commands (quit / clear / forget alias / telemetry / live toggles).
        if ctrl
            && !alt
            && let KeyCode::Char(c) = key.code
        {
            match c.to_ascii_lowercase() {
                'c' | 'q' => {
                    self.should_quit = true;
                    return;
                }
                'l' => {
                    self.document.clear();
                    self.dispatcher.handle(Request::ContextReset {
                        session_id: self.session_id,
                    });
                    self.status_toast = "已清空文本区".into();
                    return;
                }
                'd' => {
                    self.forget_highlighted();
                    return;
                }
                _ => {}
            }
        }
        if !ctrl && !alt {
            match key.code {
                KeyCode::F(1) => {
                    // Terminals do not deliver bare Shift key-up events; drive the exact
                    // production bare-Shift toggle sequence through ServerDispatcher.
                    let _ = self.dispatcher.handle(Request::KeyEvent {
                        session_id: self.session_id,
                        vk: VK_SHIFT,
                        ch: None,
                        modifiers: IpcMods::default(),
                        is_key_up: false,
                    });
                    if let (Response::Key(kr), _) = self.dispatcher.handle(Request::KeyEvent {
                        session_id: self.session_id,
                        vk: VK_SHIFT,
                        ch: None,
                        modifiers: IpcMods::default(),
                        is_key_up: true,
                    }) && let Some(text) = kr.commit_text
                    {
                        self.document.push_str(&text);
                    }
                    self.status_toast = match self.session().input_mode() {
                        InputMode::En => "已切换为：纯英文直出模式".into(),
                        InputMode::Zh => "已切换为：全拼 + 中英混输模式".into(),
                    };
                    return;
                }
                KeyCode::F(2) => {
                    self.show_debug = !self.show_debug;
                    self.dispatcher.engine_mut().config.include_trace = self.show_debug;
                    if self.show_debug {
                        self.dispatcher.redecode_session(self.session_id);
                    }
                    return;
                }
                KeyCode::F(3) => {
                    let cur = self.dispatcher.config().fuzzy;
                    let next = if cur.is_empty() {
                        FuzzyFlags::COMMON
                    } else if cur == FuzzyFlags::ALL {
                        FuzzyFlags::NONE
                    } else {
                        FuzzyFlags::ALL
                    };
                    let mut cfg = self.dispatcher.config().clone();
                    cfg.fuzzy = next;
                    self.dispatcher.apply_config(cfg);
                    self.status_toast = format!(
                        "模糊音已切换为：{}",
                        if next.is_empty() {
                            "关闭"
                        } else if next == FuzzyFlags::ALL {
                            "全部 (含 l/n, f/h, r/l)"
                        } else {
                            "常用 (z/zh, c/ch, s/sh, an/ang, en/eng, in/ing...)"
                        }
                    );
                    return;
                }
                KeyCode::F(4) => {
                    let eng = self.dispatcher.engine_mut();
                    eng.config.dag.enable_typo_repair = !eng.config.dag.enable_typo_repair;
                    let enabled = eng.config.dag.enable_typo_repair;
                    self.dispatcher.redecode_session(self.session_id);
                    self.status_toast = format!(
                        "手误容错：{}",
                        if enabled { "开启" } else { "关闭" }
                    );
                    return;
                }
                KeyCode::F(5) => {
                    if !self.engine().has_neural_lm() {
                        self.status_toast =
                            "未检测到 zh_neural.gguf — 请放入 data/compiled/zh_neural.gguf 或传 --neural-model".into();
                        return;
                    }
                    let next = match self.engine().lm_backend() {
                        LmBackend::Ngram => LmBackend::Neural,
                        LmBackend::Neural => LmBackend::Ngram,
                    };
                    let mut cfg = self.dispatcher.config().clone();
                    cfg.lm_backend = next;
                    self.dispatcher.apply_config(cfg);
                    let actual = self.engine().lm_backend();
                    self.status_toast = if actual != next {
                        match next {
                            LmBackend::Neural => {
                                "神经语言模型加载失败 — 已保持 3-gram 统计模型".into()
                            }
                            LmBackend::Ngram => {
                                "3-gram 统计模型加载失败 — 已保持 Mei-15M 神经语言模型".into()
                            }
                        }
                    } else {
                        match actual {
                            LmBackend::Ngram => "语言模型已切换为：3-gram 统计模型 (默认)".into(),
                            LmBackend::Neural => "语言模型已切换为：Mei-15M 神经语言模型".into(),
                        }
                    };
                    return;
                }
                _ => {}
            }
        }

        // Everything else runs through the exact production ServerDispatcher key path.
        let Some((vk, ch, mods)) = crossterm_to_ipc_key(key) else {
            return;
        };
        if vk == VK_DELETE && mods.ctrl() && !mods.alt() {
            self.forget_highlighted();
            return;
        }
        let was_composing = self.session().is_composing();
        let (Response::Key(kr), _) = self.dispatcher.handle(Request::KeyEvent {
            session_id: self.session_id,
            vk,
            ch,
            modifiers: mods,
            is_key_up: false,
        }) else {
            return;
        };

        if let Some(text) = kr.commit_text {
            self.document.push_str(&text);
            self.status_toast = format!("上屏: {text}");
        } else if was_composing && !self.session().is_composing() && vk == VK_ESCAPE {
            self.status_toast = "已取消当前输入".into();
        }

        if kr.eaten || ctrl || alt {
            return;
        }

        // Unconsumed key: simulate the host text editor (mirrors TSF pass-through + edit sink).
        match key.code {
            KeyCode::Char(c) => self.document.push(c),
            KeyCode::Enter => self.document.push('\n'),
            KeyCode::Tab => self.document.push_str("    "),
            KeyCode::Backspace => {
                if let Some(deleted) = self.document.pop() {
                    self.dispatcher.handle(Request::CommittedBackspace {
                        session_id: self.session_id,
                        deleted_utf16: deleted.len_utf16() as u32,
                    });
                }
            }
            _ => {}
        }
    }

    fn forget_highlighted(&mut self) {
        if !self.session().is_composing() {
            return;
        }
        let idx = self.session().highlighted_in_page();
        let target = self
            .session()
            .current_page_candidates()
            .get(idx)
            .filter(|c| c.segments.len() == 1)
            .map(|c| c.text.clone());
        self.dispatcher.handle(Request::KeyEvent {
            session_id: self.session_id,
            vk: VK_DELETE,
            ch: None,
            modifiers: IpcMods(IpcMods::CTRL),
            is_key_up: false,
        });
        if let Some(word) = target {
            self.status_toast = format!("已遗忘/降权: 「{word}」");
        } else {
            self.status_toast = "仅支持对单个词条忘词，请用 ↑/↓/Tab 选中具体词条".into();
        }
    }
}

fn crossterm_to_ipc_key(key: KeyEvent) -> Option<(u16, Option<char>, IpcMods)> {
    let mut bits = 0u8;
    if key.modifiers.contains(KeyModifiers::SHIFT) || matches!(key.code, KeyCode::BackTab) {
        bits |= IpcMods::SHIFT;
    }
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        bits |= IpcMods::CTRL;
    }
    if key.modifiers.contains(KeyModifiers::ALT) {
        bits |= IpcMods::ALT;
    }
    if key.kind == KeyEventKind::Repeat {
        bits |= IpcMods::KEY_REPEAT;
    }
    let mods = IpcMods(bits);
    let (vk, ch) = match key.code {
        KeyCode::Backspace => (VK_BACK, None),
        KeyCode::Tab | KeyCode::BackTab => (VK_TAB, None),
        KeyCode::Enter => (VK_RETURN, None),
        KeyCode::Esc => (VK_ESCAPE, None),
        KeyCode::PageUp => (VK_PRIOR, None),
        KeyCode::PageDown => (VK_NEXT, None),
        KeyCode::End => (VK_END, None),
        KeyCode::Home => (VK_HOME, None),
        KeyCode::Left => (VK_LEFT, None),
        KeyCode::Up => (VK_UP, None),
        KeyCode::Right => (VK_RIGHT, None),
        KeyCode::Down => (VK_DOWN, None),
        KeyCode::Delete => (VK_DELETE, None),
        KeyCode::Char(c) => {
            let vk = match c {
                ' ' => VK_SPACE,
                ',' | '<' => VK_OEM_COMMA,
                '.' | '>' => VK_OEM_PERIOD,
                '-' | '_' => VK_OEM_MINUS,
                '=' | '+' => VK_OEM_PLUS,
                'a'..='z' | 'A'..='Z' | '0'..='9' => c.to_ascii_uppercase() as u16,
                _ => 0,
            };
            (vk, Some(c))
        }
        _ => return None,
    };
    Some((vk, ch, mods))
}

/// Counts wrapped visual rows for a line under character-aware wrapping (handling
/// 2-column CJK characters that cannot split across the right edge on odd widths).
fn wrapped_line_rows(text: &str, max_width: usize) -> usize {
    if max_width == 0 {
        return 1;
    }
    let mut rows = 1usize;
    let mut col = 0usize;
    // Track spaces so word-boundary wrapping matches Paragraph::wrap closely.
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        let cw = ch.width().unwrap_or(0);
        if ch.is_ascii_alphanumeric() {
            // Measure contiguous ASCII word token.
            let mut tok_w = cw;
            while let Some(&next) = chars.peek() {
                if next.is_ascii_alphanumeric() {
                    tok_w += next.width().unwrap_or(0);
                    chars.next();
                } else {
                    break;
                }
            }
            if col > 0 && col + tok_w > max_width {
                rows += 1;
                col = 0;
            }
            let w = col + tok_w;
            rows += (w - 1) / max_width;
            col = ((w - 1) % max_width) + 1;
        } else if col + cw > max_width && col > 0 {
            rows += 1;
            col = cw;
        } else {
            col += cw;
        }
    }
    rows
}

/// Computes a horizontal candidate window `(start_idx..end_idx)` within the current page
/// guaranteed to keep `highlighted` visible within `max_cols`.
fn visible_candidate_window(
    labels: &[String],
    highlighted: usize,
    max_cols: usize,
) -> std::ops::Range<usize> {
    let n = labels.len();
    if n == 0 {
        return 0..0;
    }
    let hl = highlighted.min(n - 1);
    let item_width = |i: usize| labels[i].width() + 3; // " {label} " + " "
    let budget = max_cols.saturating_sub(6).max(item_width(hl));

    let mut lo = hl;
    let mut hi = hl + 1;
    let mut used = item_width(hl);

    // Expand greedily left first, then right, so leading items stay visible whenever space permits.
    loop {
        let mut grew = false;
        if lo > 0 && used + item_width(lo - 1) <= budget {
            lo -= 1;
            used += item_width(lo);
            grew = true;
        }
        if hi < n && used + item_width(hi) <= budget {
            used += item_width(hi);
            hi += 1;
            grew = true;
        }
        if !grew {
            break;
        }
    }
    lo..hi
}

pub fn run_tui(engine: Engine) -> io::Result<()> {
    let _guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;

    let mut app = TuiApp::new(engine);
    app.dispatcher.engine_mut().config.include_trace = app.show_debug;

    let loop_res = (|| -> io::Result<()> {
        while !app.should_quit {
            terminal.draw(|f| draw_ui(f, &app))?;
            if let Event::Key(key) = event::read()? {
                app.handle_key(key);
            }
        }
        Ok(())
    })();

    let _ = terminal.show_cursor();
    drop(_guard);

    if let Err(e) = app.dispatcher.engine_mut().compact_memory() {
        eprintln!("warning: failed to compact user memory WAL: {e}");
        if loop_res.is_ok() {
            return Err(e);
        }
    }
    loop_res
}

fn draw_ui(f: &mut ratatui::Frame<'_>, app: &TuiApp) {
    let session = app.session();
    let engine = app.engine();
    let area = f.area();
    let chunks = if app.show_debug {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(6),
                Constraint::Length(5),
                Constraint::Length(6),
                Constraint::Length(3),
            ])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(6),
                Constraint::Length(5),
                Constraint::Length(3),
            ])
            .split(area)
    };

    // 1. Document Editor Area with inline preedit and word/CJK-aware auto-scroll.
    let mode_tag = match session.input_mode() {
        InputMode::En => "EN 直出",
        InputMode::Zh => "全拼 + 中英混输",
    };
    let lm_tag = match engine.lm_backend() {
        LmBackend::Ngram => "3-gram",
        LmBackend::Neural => "Mei-15M",
    };
    let title = format!(
        " MEI 输入法模拟器 [{mode_tag} | {lm_tag}]  |  主库: {} 词  扩展库: {}  用户记忆: {} 词 ",
        engine.sys_zh.posting_count(),
        engine.ext_dict_names().len(),
        engine.memory().zh_word_count() + engine.memory().en_word_count(),
    );

    let mut doc_lines: Vec<Line<'_>> = app
        .document
        .split('\n')
        .map(|s| Line::from(Span::raw(s.to_string())))
        .collect();
    if doc_lines.is_empty() {
        doc_lines.push(Line::default());
    }
    let last_line = doc_lines.last_mut().unwrap();
    if session.is_composing() {
        let preedit = session.preedit_display();
        last_line.spans.push(Span::styled(
            format!(" {preedit}"),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::UNDERLINED | Modifier::BOLD),
        ));
    }
    last_line.spans.push(Span::styled(
        "▏",
        Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
    ));

    let inner_w = chunks[0].width.saturating_sub(2).max(1) as usize;
    let inner_h = chunks[0].height.saturating_sub(2).max(1) as usize;
    let total_visual_lines: usize = doc_lines
        .iter()
        .map(|line| {
            let joined: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
            wrapped_line_rows(&joined, inner_w)
        })
        .sum();
    let scroll_y = total_visual_lines
        .saturating_sub(inner_h)
        .min(u16::MAX as usize) as u16;

    let editor = Paragraph::new(doc_lines)
        .block(Block::default().borders(Borders::ALL).title(title))
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    f.render_widget(editor, chunks[0]);

    // 2. Candidate Bar with horizontal viewport tracking around highlighted item.
    let preedit_line = if session.is_composing() {
        let locked = session.locked_text();
        let rem = session.remaining_input();
        let consumed = session.raw_input().len() - rem.len();
        let cursor_in_rem = session.cursor().saturating_sub(consumed).min(rem.len());
        let mut spans = vec![Span::styled(" 拼音: ", Style::default().fg(Color::DarkGray))];
        if !locked.is_empty() {
            spans.push(Span::styled(
                locked,
                Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::raw(" "));
        }
        if cursor_in_rem < rem.len() {
            spans.push(Span::styled(
                rem[..cursor_in_rem].to_string(),
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(
                "|",
                Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(
                rem[cursor_in_rem..].to_string(),
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ));
        } else {
            spans.push(Span::styled(
                rem.to_string(),
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ));
        }
        if session.page_count() > 0 {
            spans.push(Span::styled(
                format!(
                    "   [{}/{} 页 | {} 候选]",
                    session.page() + 1,
                    session.page_count(),
                    session.candidates().len()
                ),
                Style::default().fg(Color::DarkGray),
            ));
        }
        Line::from(spans)
    } else {
        Line::from(Span::styled(
            format!(" {}", app.status_toast),
            Style::default().fg(Color::Gray),
        ))
    };

    let cand_line = if session.is_composing() {
        let page_cands = session.current_page_candidates();
        let labels: Vec<String> = page_cands
            .iter()
            .enumerate()
            .map(|(i, cand)| {
                let badge = if cand.kind == CandidateKind::RawAscii {
                    " [原文]"
                } else {
                    ""
                };
                format!("{}. {}{badge}", i + 1, cand.text)
            })
            .collect();
        let cand_inner_w = chunks[1].width.saturating_sub(2) as usize;
        let win = visible_candidate_window(&labels, session.highlighted_in_page(), cand_inner_w);

        let mut spans: Vec<Span<'_>> = vec![Span::raw(" ")];
        if win.start > 0 {
            spans.push(Span::styled("‹ ", Style::default().fg(Color::DarkGray)));
        }
        for i in win.clone() {
            let is_hl = i == session.highlighted_in_page();
            let style = if is_hl {
                Style::default()
                    .bg(Color::Blue)
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::White)
            };
            spans.push(Span::styled(format!(" {} ", labels[i]), style));
            spans.push(Span::raw(" "));
        }
        if win.end < labels.len() {
            spans.push(Span::styled("›", Style::default().fg(Color::DarkGray)));
        }
        Line::from(spans)
    } else {
        Line::from(Span::styled(
            " 开始键入全拼（如 woxihuanzhegeshurufa / yongrustxieyigeshurufa / zgrm / nihoa）",
            Style::default().fg(Color::DarkGray),
        ))
    };

    let cand_block = Paragraph::new(vec![preedit_line, Line::default(), cand_line])
        .block(Block::default().borders(Borders::ALL).title(" 候选栏 "));
    f.render_widget(cand_block, chunks[1]);

    // 3. Optional Telemetry & Causal Trace Panel.
    let help_chunk = if app.show_debug {
        let fuzzy_str = if engine.config.dag.fuzzy.is_empty() {
            "关"
        } else if engine.config.dag.fuzzy == FuzzyFlags::ALL {
            "全部"
        } else {
            "常用"
        };
        let stats = Line::from(vec![
            Span::styled(" 模型: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                match engine.lm_backend() {
                    LmBackend::Ngram => "3-gram",
                    LmBackend::Neural => "Mei-15M",
                },
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled("  |  延迟: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{} µs", session.last_elapsed_us()),
                Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "  |  词图边数: {}  |  模糊音: {}  |  手误容错: {}  |  上文窗: {} 字  |  2-gram记忆: {}",
                    session.last_lattice_edges(),
                    fuzzy_str,
                    if engine.config.dag.enable_typo_repair { "开" } else { "关" },
                    session.neural_context().chars().count(),
                    engine.memory().bigram_count(),
                ),
                Style::default().fg(Color::Gray),
            ),
        ]);

        let mut trace_parts = Vec::new();
        for step in session.last_trace() {
            let lang = match step.lang {
                Lang::Zh => "ZH",
                Lang::En => "EN",
            };
            trace_parts.push(format!(
                "{}[{lang} lm={:.1} adj={:.1} py={:.1} sw={:.1} u={:.1}+{:.1}]",
                step.text,
                step.lm_score,
                step.reading_adj,
                step.pinyin_penalty,
                step.switch_penalty,
                step.user_unigram,
                step.user_bigram
            ));
        }
        let trace_text = if trace_parts.is_empty() {
            " (无解码路径)".to_string()
        } else {
            format!(" 路径: {}", trace_parts.join(" → "))
        };
        let trace_line = Line::from(Span::styled(trace_text, Style::default().fg(Color::Yellow)));

        let info = Paragraph::new(vec![
            stats,
            trace_line,
            Line::from(Span::styled(
                format!(" 状态: {} (文本宽: {})", app.status_toast, app.document.width()),
                Style::default().fg(Color::DarkGray),
            )),
        ])
        .block(Block::default().borders(Borders::ALL).title(" 引擎遥测 (F2 隐藏) "))
        .wrap(Wrap { trim: false });
        f.render_widget(info, chunks[2]);
        chunks[3]
    } else {
        chunks[2]
    };

    // 4. Footer Keybindings Help.
    let help = Paragraph::new(Line::from(Span::styled(
        " Space/1-7 选词 | Enter 原文 | ↑↓/Tab 高亮 | ←→/Home/End 光标 | ,/./PgUp/PgDn 翻页 | Ctrl+Del/Ctrl+D 忘词 | F1 中英 | F2 遥测 | F3 模糊音 | F4 纠错 | F5 切模型 | Ctrl+L 清屏 | Ctrl+Q 退出 ",
        Style::default().fg(Color::DarkGray),
    )))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(help, help_chunk);
}

#[cfg(test)]
mod tests {
    use super::*;
    use mei_core::decoder::DecoderConfig;
    use mei_core::dict::{EnDict, ZhDict};
    use mei_core::memory::{MemoryConfig, UserMemory};
    use mei_core::syllable::parse_pinyin_sequence;
    use mei_dictc::{build_en_dict, build_zh_dict, EnBuildOptions, EnEntry, ZhBuildOptions, ZhEntry};

    fn test_engine() -> Engine {
        let zh_entries = vec![
            ZhEntry { word: "你好".into(), syllables: parse_pinyin_sequence("ni hao").unwrap(), weight: 50000.0 },
            ZhEntry { word: "你".into(), syllables: parse_pinyin_sequence("ni").unwrap(), weight: 80000.0 },
            ZhEntry { word: "好".into(), syllables: parse_pinyin_sequence("hao").unwrap(), weight: 70000.0 },
            ZhEntry { word: "支持".into(), syllables: parse_pinyin_sequence("zhi chi").unwrap(), weight: 50000.0 },
            ZhEntry { word: "编码".into(), syllables: parse_pinyin_sequence("bian ma").unwrap(), weight: 40000.0 },
            ZhEntry { word: "程序".into(), syllables: parse_pinyin_sequence("cheng xu").unwrap(), weight: 40000.0 },
            ZhEntry { word: "直尺".into(), syllables: parse_pinyin_sequence("zhi chi").unwrap(), weight: 1000.0 },
            ZhEntry { word: "智齿".into(), syllables: parse_pinyin_sequence("zhi chi").unwrap(), weight: 900.0 },
            ZhEntry { word: "制止".into(), syllables: parse_pinyin_sequence("zhi zhi").unwrap(), weight: 800.0 },
            ZhEntry { word: "知识".into(), syllables: parse_pinyin_sequence("zhi shi").unwrap(), weight: 700.0 },
            ZhEntry { word: "指示".into(), syllables: parse_pinyin_sequence("zhi shi").unwrap(), weight: 600.0 },
            ZhEntry { word: "只是".into(), syllables: parse_pinyin_sequence("zhi shi").unwrap(), weight: 500.0 },
        ];
        let (zh_bytes, _) = build_zh_dict(zh_entries, &ZhBuildOptions::default()).unwrap();
        let en_entries = vec![
            EnEntry { word: "UTF-8".into(), code: "utf-8".into(), weight: 1.0 },
            EnEntry { word: "C++".into(), code: "c++".into(), weight: 1.0 },
            EnEntry { word: "utf".into(), code: "utf".into(), weight: 1.0 },
        ];
        let (en_bytes, _) = build_en_dict(en_entries, &EnBuildOptions::default()).unwrap();
        Engine::new(
            ZhDict::from_bytes(&zh_bytes).unwrap(),
            Some(EnDict::from_bytes(&en_bytes).unwrap()),
            None,
            UserMemory::in_memory(MemoryConfig::default()),
            DecoderConfig::default(),
        )
    }

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn type_chars(app: &mut TuiApp, s: &str) {
        for c in s.chars() {
            app.handle_key(press(KeyCode::Char(c)));
        }
    }

    #[test]
    fn tui_punctuation_paired_quotes_digits_and_unmapped_chars() {
        let mut app = TuiApp::new(test_engine());

        // Under production default PageKeys::CommaPeriod, `.` pages while composing and
        // non-paging punctuation (`!`) commits the phrase + mapped Chinese punctuation.
        type_chars(&mut app, "nihao!");
        assert!(!app.session().is_composing());
        assert_eq!(app.document, "你好！");

        // Idle `.` maps to `。`, unrecognized Ctrl chord is ignored, unmapped ASCII passes through.
        type_chars(&mut app, ".");
        app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL));
        type_chars(&mut app, "{}");
        assert_eq!(app.document, "你好！。{}");

        // Paired quotes alternate open/close across commits; decimals & times stay half-width.
        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL));
        type_chars(&mut app, "\"nihao\"3.14 12:30");
        assert_eq!(app.document, "“你好”3.14 12:30");
    }

    #[test]
    fn tui_types_multidigit_tech_tokens_and_ignores_oob_digits_in_pinyin() {
        let mut app = TuiApp::new(test_engine());

        type_chars(&mut app, "zhichiutf-16bianma ");
        assert_eq!(app.document, "支持utf-16编码");

        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL));
        type_chars(&mut app, "x86_64");
        app.handle_key(press(KeyCode::Enter));
        assert_eq!(app.document, "x86_64");

        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL));
        type_chars(&mut app, "mp3");
        app.handle_key(press(KeyCode::Enter));
        assert_eq!(app.document, "mp3");

        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL));
        type_chars(&mut app, "c++ ");
        type_chars(&mut app, "chengxu ");
        assert_eq!(app.document, "C++程序");

        // Out-of-bounds digit keys (beyond candidate count or 8/9/0) must NOT pollute pinyin.
        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL));
        type_chars(&mut app, "nihao");
        let oob = app.session().current_page_candidates().len() + 1;
        if oob <= 7 {
            app.handle_key(press(KeyCode::Char((b'0' + oob as u8) as char)));
        }
        app.handle_key(press(KeyCode::Char('8')));
        app.handle_key(press(KeyCode::Char('9')));
        app.handle_key(press(KeyCode::Char('0')));
        assert_eq!(app.session().raw_input(), "nihao");
        app.handle_key(press(KeyCode::Char(' ')));
        assert_eq!(app.document, "你好");
    }

    #[test]
    fn tui_f1_switch_resets_context_without_polluting_memory_and_caps_ctrl_q_quits() {
        let mut app = TuiApp::new(test_engine());

        // Composing F1 commits raw without learning.
        type_chars(&mut app, "nihao");
        app.handle_key(press(KeyCode::F(1)));
        assert_eq!(app.session().input_mode(), InputMode::En);
        assert_eq!(app.engine().memory().en_word_count(), 0);

        // Switch back to Zh, commit "你好", then idle F1 -> En and Backspace must NOT undo ZH memory.
        app.handle_key(press(KeyCode::F(1)));
        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL));
        type_chars(&mut app, "nihao ");
        let nihao_syls = parse_pinyin_sequence("ni hao").unwrap();
        assert!(app.engine().memory().zh_unigram_count(&nihao_syls, "你好") > 0.5);

        app.handle_key(press(KeyCode::F(1)));
        assert_eq!(app.session().input_mode(), InputMode::En);
        app.handle_key(press(KeyCode::Backspace));
        assert!(
            app.engine().memory().zh_unigram_count(&nihao_syls, "你好") > 0.5,
            "idle F1 to En must reset context so subsequent Backspace does not undo ZH memory"
        );

        // Caps Lock Ctrl+Q must still quit.
        app.handle_key(KeyEvent::new(KeyCode::Char('Q'), KeyModifiers::CONTROL));
        assert!(app.should_quit);
    }

    #[test]
    fn tui_mid_edit_cursor_and_wrapped_rows_boundaries() {
        let mut app = TuiApp::new(test_engine());

        // Fix typo mid-preedit using Ctrl+Left, Home, End, and Delete.
        type_chars(&mut app, "nhao");
        app.handle_key(KeyEvent::new(KeyCode::Left, KeyModifiers::CONTROL));
        app.handle_key(KeyEvent::new(KeyCode::Left, KeyModifiers::CONTROL));
        app.handle_key(KeyEvent::new(KeyCode::Left, KeyModifiers::CONTROL));
        app.handle_key(press(KeyCode::Char('i')));
        assert_eq!(app.session().raw_input(), "nihao");

        app.handle_key(press(KeyCode::Home));
        app.handle_key(press(KeyCode::Char('x')));
        app.handle_key(press(KeyCode::Home));
        app.handle_key(press(KeyCode::Delete));
        app.handle_key(press(KeyCode::End));
        assert_eq!(app.session().raw_input(), "nihao");
        app.handle_key(press(KeyCode::Char(' ')));
        assert_eq!(app.document, "你好");

        // Exact-width ASCII token followed by another char must wrap to the next row.
        assert_eq!(wrapped_line_rows("abcdefghij", 10), 1);
        assert_eq!(wrapped_line_rows("abcdefghij!", 10), 2);
        assert_eq!(wrapped_line_rows("ab abcdefghij", 10), 2);
        assert_eq!(wrapped_line_rows("ab abcdefghij!", 10), 3);
        assert_eq!(wrapped_line_rows("abcdefghijklmnopqrst", 10), 2);
        assert_eq!(wrapped_line_rows("abcdefghijklmnopqrst!", 10), 3);
        assert_eq!(wrapped_line_rows("中中中", 5), 2);
    }

    #[test]
    fn tui_candidate_window_keeps_highlighted_visible_on_narrow_terminal() {
        let labels: Vec<String> = (1..=7)
            .map(|i| format!("{i}. 这是一个很长的候选句子{i}"))
            .collect();
        let win = visible_candidate_window(&labels, 5, 60);
        assert!(win.contains(&5));
        assert!(win.len() < labels.len());
    }

    #[test]
    fn tui_backspace_undoes_last_commit_memory_and_punctuation_confirms_it() {
        let mut app = TuiApp::new(test_engine());

        // Commit OOV English typo, then press Backspace -> memory rolled back immediately.
        type_chars(&mut app, "daachrse");
        app.handle_key(press(KeyCode::Enter));
        assert_eq!(app.document, "daachrse");
        assert!(app.engine().memory().en_unigram_count("daachrse") > 0.5);

        app.handle_key(press(KeyCode::Backspace));
        assert_eq!(app.document, "daachrs");
        assert_eq!(app.engine().memory().en_unigram_count("daachrse"), 0.0);

        // Commit a good word followed by punctuation, then Backspace the punctuation:
        // the word before punctuation must stay learned.
        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL));
        type_chars(&mut app, "nihao!");
        assert_eq!(app.document, "你好！");
        let nihao_syls = parse_pinyin_sequence("ni hao").unwrap();
        assert!(app.engine().memory().zh_unigram_count(&nihao_syls, "你好") > 0.5);

        app.handle_key(press(KeyCode::Backspace));
        assert_eq!(app.document, "你好");
        assert!(app.engine().memory().zh_unigram_count(&nihao_syls, "你好") > 0.5);
    }

    #[test]
    fn tui_uses_production_comma_period_paging() {
        let mut app = TuiApp::new(test_engine());
        type_chars(&mut app, "zhishi");
        assert!(app.session().candidates().len() >= 2);
        // Typing `.` while composing stays in composition (paging) rather than committing `。`.
        app.handle_key(press(KeyCode::Char('.')));
        assert!(app.session().is_composing());
        assert!(app.document.is_empty());
        app.handle_key(press(KeyCode::Char(',')));
        assert_eq!(app.session().page(), 0);
    }

    #[test]
    fn tui_f5_warns_when_neural_model_absent() {
        let mut app = TuiApp::new(test_engine());
        assert_eq!(app.engine().lm_backend(), LmBackend::Ngram);
        app.handle_key(press(KeyCode::F(5)));
        assert_eq!(app.engine().lm_backend(), LmBackend::Ngram);
        assert!(app.status_toast.contains("zh_neural.gguf"));

        // Corrupt deferred GGUF path: Ngram -> Neural reports neural load failure.
        let bad_dir =
            std::env::temp_dir().join(format!("mei_tui_f5_err_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&bad_dir);
        std::fs::create_dir_all(&bad_dir).unwrap();
        let bad_gguf = bad_dir.join("bad.gguf");
        let bad_meilm = bad_dir.join("bad.meilm");
        std::fs::write(&bad_gguf, b"NOT_GGUF").unwrap();
        std::fs::write(&bad_meilm, b"NOT_MEILM").unwrap();

        let mut eng_bad_neural = test_engine();
        eng_bad_neural.set_neural_model_path(Some(bad_gguf));
        let mut app_bad_neural = TuiApp::new(eng_bad_neural);
        app_bad_neural.handle_key(press(KeyCode::F(5)));
        assert_eq!(app_bad_neural.engine().lm_backend(), LmBackend::Ngram);
        assert!(app_bad_neural.status_toast.contains("神经语言模型加载失败"));

        // Corrupt deferred 3-gram path while booted in Neural mode: Neural -> Ngram reports 3-gram load failure.
        let mut mini_gguf = Vec::new();
        {
            let push_str = |buf: &mut Vec<u8>, s: &str| {
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            };
            let push_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
                push_str(buf, k);
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            };
            let push_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
                push_str(buf, k);
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            };
            let mut toks = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string(), "<pad>".to_string()];
            let mut tys = vec![2i32, 3, 3, 3];
            for b in 0..=255u8 {
                toks.push(format!("<0x{b:02X}>"));
                tys.push(6);
            }
            let nv = toks.len();
            let ne = 64usize;
            let tspecs = [
                ("token_embd.weight", vec![ne as u64, nv as u64]),
                ("output_norm.weight", vec![ne as u64]),
                ("blk.0.attn_norm.weight", vec![ne as u64]),
                ("blk.0.attn_q.weight", vec![ne as u64, ne as u64]),
                ("blk.0.attn_k.weight", vec![ne as u64, ne as u64]),
                ("blk.0.attn_v.weight", vec![ne as u64, ne as u64]),
                ("blk.0.attn_output.weight", vec![ne as u64, ne as u64]),
                ("blk.0.attn_q_norm.weight", vec![32u64]),
                ("blk.0.attn_k_norm.weight", vec![32u64]),
                ("blk.0.ffn_norm.weight", vec![ne as u64]),
                ("blk.0.ffn_gate.weight", vec![ne as u64, ne as u64]),
                ("blk.0.ffn_up.weight", vec![ne as u64, ne as u64]),
                ("blk.0.ffn_down.weight", vec![ne as u64, ne as u64]),
            ];
            mini_gguf.extend_from_slice(b"GGUF");
            mini_gguf.extend_from_slice(&3u32.to_le_bytes());
            mini_gguf.extend_from_slice(&(tspecs.len() as u64).to_le_bytes());
            mini_gguf.extend_from_slice(&13u64.to_le_bytes());
            push_str(&mut mini_gguf, "general.architecture");
            mini_gguf.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut mini_gguf, "qwen3");
            push_u32(&mut mini_gguf, "qwen3.block_count", 1);
            push_u32(&mut mini_gguf, "qwen3.embedding_length", ne as u32);
            push_u32(&mut mini_gguf, "qwen3.feed_forward_length", ne as u32);
            push_u32(&mut mini_gguf, "qwen3.attention.head_count", 2);
            push_u32(&mut mini_gguf, "qwen3.attention.head_count_kv", 2);
            push_u32(&mut mini_gguf, "qwen3.attention.key_length", 32);
            push_f32(&mut mini_gguf, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
            push_f32(&mut mini_gguf, "qwen3.rope.freq_base", 10000.0);
            push_u32(&mut mini_gguf, "tokenizer.ggml.bos_token_id", 1);
            push_u32(&mut mini_gguf, "tokenizer.ggml.eos_token_id", 2);
            push_str(&mut mini_gguf, "tokenizer.ggml.tokens");
            mini_gguf.extend_from_slice(&9u32.to_le_bytes());
            mini_gguf.extend_from_slice(&8u32.to_le_bytes());
            mini_gguf.extend_from_slice(&(toks.len() as u64).to_le_bytes());
            for t in &toks {
                push_str(&mut mini_gguf, t);
            }
            push_str(&mut mini_gguf, "tokenizer.ggml.token_type");
            mini_gguf.extend_from_slice(&9u32.to_le_bytes());
            mini_gguf.extend_from_slice(&5u32.to_le_bytes());
            mini_gguf.extend_from_slice(&(tys.len() as u64).to_le_bytes());
            for &ty in &tys {
                mini_gguf.extend_from_slice(&ty.to_le_bytes());
            }
            let mut off = 0u64;
            for (name, dims) in &tspecs {
                push_str(&mut mini_gguf, name);
                mini_gguf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    mini_gguf.extend_from_slice(&d.to_le_bytes());
                }
                mini_gguf.extend_from_slice(&0u32.to_le_bytes());
                mini_gguf.extend_from_slice(&off.to_le_bytes());
                let elem: u64 = dims.iter().product();
                off = (off + elem * 4).div_ceil(32) * 32;
            }
            let data_start = mini_gguf.len().div_ceil(32) * 32;
            mini_gguf.resize(data_start + off as usize, 0);
        }
        let nlm = std::sync::Arc::new(mei_core::neural::NeuralLm::from_bytes(&mini_gguf).unwrap());
        let mut eng_bad_static = test_engine();
        eng_bad_static.set_neural_lm(Some(nlm));
        eng_bad_static.config.lm_backend = LmBackend::Neural;
        eng_bad_static.set_static_lm_path(Some(bad_meilm));
        let mut app_bad_static = TuiApp::new(eng_bad_static);
        app_bad_static.handle_key(press(KeyCode::F(5)));
        assert_eq!(app_bad_static.engine().lm_backend(), LmBackend::Neural);
        assert!(app_bad_static.status_toast.contains("3-gram 统计模型加载失败"));

        let _ = std::fs::remove_dir_all(&bad_dir);
    }
}
