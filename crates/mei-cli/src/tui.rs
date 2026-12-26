//! Interactive TUI IME simulator (`mei-cli tui`) using `ratatui` + `crossterm`.
//!
//! Lets you experience typing feel directly in the terminal: inline preedit,
//! live candidate bar, pagination, partial commits, raw English Enter commit,
//! Ctrl+D/Delete user-memory forgetting, live fuzzy/typo/auto-space toggles,
//! and real-time latency & causal score telemetry.

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use mei_core::decoder::{needs_zh_en_space, CandidateKind};
use mei_core::memory::Lang;
use mei_core::session::{Engine, Session};
use mei_core::syllable::FuzzyFlags;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Terminal;
use std::io;
use unicode_width::UnicodeWidthStr;

struct TuiApp {
    document: String,
    session: Session,
    en_direct_mode: bool,
    show_debug: bool,
    fuzzy_level: u8, // 0 = OFF, 1 = COMMON, 2 = ALL
    status_toast: String,
    should_quit: bool,
}

impl TuiApp {
    fn new(engine: &Engine) -> Self {
        let fuzzy_level = if engine.config.dag.fuzzy.is_empty() {
            0
        } else if engine.config.dag.fuzzy == FuzzyFlags::ALL {
            2
        } else {
            1
        };
        Self {
            document: String::new(),
            session: Session::new(7),
            en_direct_mode: false,
            show_debug: true,
            fuzzy_level,
            status_toast: "就绪 — 直接打字体验全拼与中英混输 (Ctrl+Q 退出)".into(),
            should_quit: false,
        }
    }

    fn handle_key(&mut self, key: KeyEvent, engine: &mut Engine) {
        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            return;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);

        // Handle Ctrl/Alt chords explicitly and ignore unrecognized chords so they never
        // leak as literal text into the editor.
        if ctrl {
            match key.code {
                KeyCode::Char('c') | KeyCode::Char('q') => self.should_quit = true,
                KeyCode::Char('l') => {
                    self.document.clear();
                    self.session.clear();
                    engine.reset_context();
                    self.status_toast = "已清空文本区".into();
                }
                KeyCode::Char('d') => self.forget_highlighted(engine),
                _ => {}
            }
            return;
        }
        if alt {
            return;
        }

        match key.code {
            KeyCode::F(1) | KeyCode::BackTab => {
                if self.session.is_composing()
                    && let Some(raw) = self.session.commit_raw(engine)
                {
                    self.append_committed(&raw, engine.config.auto_space_zh_en);
                }
                self.en_direct_mode = !self.en_direct_mode;
                self.status_toast = if self.en_direct_mode {
                    "已切换为：纯英文直出模式".into()
                } else {
                    "已切换为：全拼 + 中英混输模式".into()
                };
                return;
            }
            KeyCode::F(2) => {
                self.show_debug = !self.show_debug;
                return;
            }
            KeyCode::F(3) => {
                self.fuzzy_level = (self.fuzzy_level + 1) % 3;
                let flags = match self.fuzzy_level {
                    0 => FuzzyFlags::NONE,
                    1 => FuzzyFlags::COMMON,
                    _ => FuzzyFlags::ALL,
                };
                engine.set_fuzzy(flags);
                self.session.redecode(engine);
                self.status_toast = format!(
                    "模糊音已切换为：{}",
                    match self.fuzzy_level {
                        0 => "关闭",
                        1 => "常用 (z/zh, c/ch, s/sh, an/ang, en/eng, in/ing...)",
                        _ => "全部 (含 l/n, f/h, r/l)",
                    }
                );
                return;
            }
            KeyCode::F(4) => {
                engine.config.dag.enable_typo_repair = !engine.config.dag.enable_typo_repair;
                self.session.redecode(engine);
                self.status_toast = format!(
                    "手误容错：{}",
                    if engine.config.dag.enable_typo_repair { "开启" } else { "关闭" }
                );
                return;
            }
            KeyCode::F(5) => {
                let next = !engine.config.auto_space_zh_en;
                engine.set_auto_space(next);
                self.session.redecode(engine);
                self.status_toast = format!(
                    "中英自动空格：{}",
                    if next { "开启" } else { "关闭" }
                );
                return;
            }
            _ => {}
        }

        // Direct English mode bypasses IME composition.
        if self.en_direct_mode {
            match key.code {
                KeyCode::Char(c) => {
                    self.document.push(c);
                    engine.reset_context();
                }
                KeyCode::Enter => {
                    self.document.push('\n');
                    engine.reset_context();
                }
                KeyCode::Backspace => {
                    self.document.pop();
                    engine.reset_context();
                }
                KeyCode::Tab => self.document.push_str("    "),
                _ => {}
            }
            return;
        }

        // Composing vs Idle key routing.
        if self.session.is_composing() {
            match key.code {
                KeyCode::Esc => {
                    self.session.clear();
                    self.status_toast = "已取消当前输入".into();
                }
                KeyCode::Backspace => {
                    self.session.backspace(engine);
                }
                KeyCode::Enter => {
                    if let Some(raw) = self.session.commit_raw(engine) {
                        self.append_committed(&raw, engine.config.auto_space_zh_en);
                        self.status_toast = format!("原样上屏: {raw}");
                    }
                }
                KeyCode::Char(' ') => {
                    if let Some(text) = self.session.select_highlighted(engine) {
                        self.append_committed(&text, engine.config.auto_space_zh_en);
                        self.status_toast = format!("上屏: {text}");
                    }
                }
                KeyCode::Char(d @ '1'..='9') => {
                    let after_code_sym = self
                        .session
                        .remaining_input()
                        .bytes()
                        .last()
                        .is_some_and(|b| matches!(b, b'-' | b'_' | b'+' | b'#'));
                    let idx = (d as u8 - b'1') as usize;
                    if !after_code_sym
                        && idx < self.session.page_size()
                        && idx < self.session.current_page_candidates().len()
                    {
                        if let Some(text) = self.session.select_in_page(idx, engine) {
                            self.append_committed(&text, engine.config.auto_space_zh_en);
                            self.status_toast = format!("上屏: {text}");
                        }
                    } else {
                        // Digit outside page range (8/9) or immediately after code symbol (`utf-8`, `v_1`).
                        self.session.push_char(d, engine);
                    }
                }
                KeyCode::Char('0') => {
                    self.session.push_char('0', engine);
                }
                KeyCode::PageUp => self.session.prev_page(),
                KeyCode::PageDown | KeyCode::Char('=') => self.session.next_page(),
                KeyCode::Char('-') => {
                    // On page > 0, `-` steps back a page (MS Pinyin habit);
                    // on page 0 it cannot page back further, so pass `-` into the buffer (`utf-8`).
                    if self.session.page() > 0 {
                        self.session.prev_page();
                    } else {
                        self.session.push_char('-', engine);
                    }
                }
                KeyCode::Left | KeyCode::Up => self.session.move_highlight(-1),
                KeyCode::Right | KeyCode::Down | KeyCode::Tab => self.session.move_highlight(1),
                KeyCode::Delete => self.forget_highlighted(engine),
                KeyCode::Char(c) if is_composing_char(c) => {
                    self.session.push_char(c, engine);
                }
                KeyCode::Char(c) => {
                    // Commit the complete remaining composition before appending punctuation so
                    // punctuation never jumps ahead of an unfinished partial selection.
                    if let Some(text) = self.session.commit_complete(engine) {
                        self.append_committed(&text, engine.config.auto_space_zh_en);
                    }
                    self.push_zh_char(c);
                    engine.reset_context();
                }
                _ => {}
            }
        } else {
            match key.code {
                KeyCode::Char(c) if c.is_ascii_alphabetic() => {
                    self.session.push_char(c, engine);
                }
                KeyCode::Char(c) => {
                    self.push_zh_char(c);
                    engine.reset_context();
                }
                KeyCode::Enter => {
                    self.document.push('\n');
                    engine.reset_context();
                }
                KeyCode::Backspace => {
                    self.document.pop();
                    engine.reset_context();
                }
                KeyCode::Tab => {
                    self.document.push_str("    ");
                    engine.reset_context();
                }
                _ => {}
            }
        }
    }

    fn forget_highlighted(&mut self, engine: &mut Engine) {
        if let Some(word) = self.session.forget_highlighted(engine) {
            self.status_toast = format!("已遗忘/降权: 「{word}」");
        } else if self.session.is_composing() {
            self.status_toast = "仅支持对单个词条忘词，请用 ←/→ 选中具体词条".into();
        }
    }

    fn push_zh_char(&mut self, c: char) {
        if let Some(mapped) = map_zh_punctuation(c) {
            self.document.push_str(mapped);
        } else {
            self.document.push(c);
        }
    }

    fn append_committed(&mut self, text: &str, auto_space: bool) {
        if auto_space
            && let (Some(last_ch), Some(first_ch)) =
                (self.document.chars().last(), text.chars().next())
            && needs_zh_en_space(last_ch, first_ch)
        {
            self.document.push(' ');
        }
        self.document.push_str(text);
    }
}

fn is_composing_char(c: char) -> bool {
    c.is_ascii_alphabetic() || matches!(c, '\'' | '+' | '#' | '_')
}

fn map_zh_punctuation(c: char) -> Option<&'static str> {
    Some(match c {
        ',' => "，",
        '.' => "。",
        '?' => "？",
        '!' => "！",
        ';' => "；",
        ':' => "：",
        '(' => "（",
        ')' => "）",
        '<' => "《",
        '>' => "》",
        '\\' => "、",
        '[' => "【",
        ']' => "】",
        '"' => "“",
        '\'' => "’",
        '$' => "￥",
        '^' => "……",
        _ => return None,
    })
}

pub fn run_tui(engine: &mut Engine) -> io::Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut app = TuiApp::new(engine);

    let result = (|| -> io::Result<()> {
        while !app.should_quit {
            terminal.draw(|f| draw_ui(f, &app, engine))?;
            if let Event::Key(key) = event::read()? {
                app.handle_key(key, engine);
            }
        }
        Ok(())
    })();

    let _ = engine.memory.compact();
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    result
}

fn draw_ui(f: &mut ratatui::Frame<'_>, app: &TuiApp, engine: &Engine) {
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

    // 1. Document Editor Area with inline preedit and auto-scroll.
    let mode_tag = if app.en_direct_mode { "EN 直出" } else { "全拼 + 中英混输" };
    let title = format!(
        " Mei 输入法模拟器 [{mode_tag}]  |  主库: {} 词  扩展库: {}  用户记忆: {} 词 ",
        engine.sys_zh.posting_count(),
        engine.ext_dict_names().len(),
        engine.memory.zh_word_count() + engine.memory.en_word_count(),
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
    if app.session.is_composing() {
        let preedit = app.session.preedit_display(engine.config.auto_space_zh_en);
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

    // Estimate wrapped visual lines so the cursor stays visible as the document grows.
    let inner_w = chunks[0].width.saturating_sub(2).max(1) as usize;
    let inner_h = chunks[0].height.saturating_sub(2).max(1) as usize;
    let total_visual_lines: usize = doc_lines
        .iter()
        .map(|line| {
            let w: usize = line.spans.iter().map(|s| s.content.width()).sum();
            w.max(1).div_ceil(inner_w)
        })
        .sum();
    let scroll_y = total_visual_lines.saturating_sub(inner_h) as u16;

    let editor = Paragraph::new(doc_lines)
        .block(Block::default().borders(Borders::ALL).title(title))
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    f.render_widget(editor, chunks[0]);

    // 2. Candidate Bar (MS Pinyin / Weasel minimalist style).
    let preedit_line = if app.session.is_composing() {
        let locked = app.session.locked_text(engine.config.auto_space_zh_en);
        let rem = app.session.remaining_input();
        let mut spans = vec![Span::styled(" 拼音: ", Style::default().fg(Color::DarkGray))];
        if !locked.is_empty() {
            spans.push(Span::styled(
                locked,
                Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::raw(" "));
        }
        spans.push(Span::styled(
            rem.to_string(),
            Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
        ));
        if app.session.page_count() > 0 {
            spans.push(Span::styled(
                format!(
                    "   [{}/{} 页 | {} 候选]",
                    app.session.page() + 1,
                    app.session.page_count(),
                    app.session.candidates().len()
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

    let cand_line = if app.session.is_composing() {
        let mut spans: Vec<Span<'_>> = vec![Span::raw(" ")];
        for (i, cand) in app.session.current_page_candidates().iter().enumerate() {
            let is_hl = i == app.session.highlighted_in_page();
            let badge = if cand.kind == CandidateKind::RawAscii {
                " [原文]"
            } else {
                ""
            };
            let label = format!("{}. {}{badge}", i + 1, cand.text);
            let style = if is_hl {
                Style::default()
                    .bg(Color::Blue)
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::White)
            };
            spans.push(Span::styled(format!(" {label} "), style));
            spans.push(Span::raw(" "));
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
        let fuzzy_str = match app.fuzzy_level {
            0 => "关",
            1 => "常用",
            _ => "全部",
        };
        let stats = Line::from(vec![
            Span::styled(" 延迟: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{} µs", app.session.last_elapsed_us()),
                Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "  |  词图边数: {}  |  模糊音: {}  |  手误容错: {}  |  中英空格: {}  |  2-gram记忆: {}",
                    app.session.last_lattice_edges(),
                    fuzzy_str,
                    if engine.config.dag.enable_typo_repair { "开" } else { "关" },
                    if engine.config.auto_space_zh_en { "开" } else { "关" },
                    engine.memory.bigram_count(),
                ),
                Style::default().fg(Color::Gray),
            ),
        ]);

        let mut trace_parts = Vec::new();
        for step in app.session.last_trace() {
            let lang = match step.lang {
                Lang::Zh => "ZH",
                Lang::En => "EN",
            };
            trace_parts.push(format!(
                "{}[{lang} lm={:.1} py={:.1} sw={:.1} u={:.1}+{:.1}]",
                step.text,
                step.lm_score + step.reading_adj,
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
        " Space/1-7 选词 | Enter 原文 | ←→ 高亮 | -/=/PgUp/PgDn 翻页 | Del/Ctrl+D 忘词 | F1 中英 | F2 遥测 | F3 模糊音 | F4 纠错 | F5 空格 | Ctrl+L 清屏 | Ctrl+Q 退出 ",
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
    use mei_dictc::{build_en_dict, build_zh_dict, EnBuildOptions, EnEntry, ZhBuildOptions, ZhEntry};
    use mei_core::syllable::parse_pinyin_sequence;

    fn test_engine() -> Engine {
        let zh_entries = vec![
            ZhEntry { word: "你好".into(), syllables: parse_pinyin_sequence("ni hao").unwrap(), weight: 50000.0 },
            ZhEntry { word: "你".into(), syllables: parse_pinyin_sequence("ni").unwrap(), weight: 80000.0 },
            ZhEntry { word: "好".into(), syllables: parse_pinyin_sequence("hao").unwrap(), weight: 70000.0 },
            ZhEntry { word: "支持".into(), syllables: parse_pinyin_sequence("zhi chi").unwrap(), weight: 50000.0 },
            ZhEntry { word: "编码".into(), syllables: parse_pinyin_sequence("bian ma").unwrap(), weight: 40000.0 },
            ZhEntry { word: "程序".into(), syllables: parse_pinyin_sequence("cheng xu").unwrap(), weight: 40000.0 },
        ];
        let (zh_bytes, _) = build_zh_dict(zh_entries, &ZhBuildOptions::default()).unwrap();
        let en_entries = vec![
            EnEntry { word: "UTF-8".into(), code: "utf-8".into(), weight: 20.0 },
            EnEntry { word: "C++".into(), code: "c++".into(), weight: 20.0 },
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

    #[test]
    fn tui_punctuation_commits_cleanly_and_preserves_unmapped_chars() {
        let mut engine = test_engine();
        let mut app = TuiApp::new(&engine);

        for c in "nihao.".chars() {
            app.handle_key(press(KeyCode::Char(c)), &mut engine);
        }
        assert!(!app.session.is_composing());
        assert_eq!(app.document, "你好。");

        // Unmapped symbols like `{}` must not be dropped, and Ctrl+A must not leak.
        app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL), &mut engine);
        app.handle_key(press(KeyCode::Char('{')), &mut engine);
        app.handle_key(press(KeyCode::Char('}')), &mut engine);
        assert_eq!(app.document, "你好。{}");
    }

    #[test]
    fn tui_types_utf8_and_cpp_mixed_and_spaces_across_commits() {
        let mut engine = test_engine();
        let mut app = TuiApp::new(&engine);

        for c in "zhichiutf-8bianma ".chars() {
            app.handle_key(press(KeyCode::Char(c)), &mut engine);
        }
        assert_eq!(app.document, "支持 UTF-8 编码");

        // Separate commits `C++` then `程序` must apply identical ZH-EN spacing rule (`+` + CJK).
        app.document.clear();
        for c in "c++ ".chars() {
            app.handle_key(press(KeyCode::Char(c)), &mut engine);
        }
        for c in "chengxu ".chars() {
            app.handle_key(press(KeyCode::Char(c)), &mut engine);
        }
        assert_eq!(app.document, "C++ 程序");
    }

    #[test]
    fn tui_punctuation_while_highlighting_prefix_does_not_misplace_punctuation() {
        let mut engine = test_engine();
        let mut app = TuiApp::new(&engine);

        for c in "nihao".chars() {
            app.handle_key(press(KeyCode::Char(c)), &mut engine);
        }
        // Move highlight to single-char prefix "你".
        if let Some(pos) = app.session.current_page_candidates().iter().position(|c| c.text == "你") {
            for _ in 0..pos {
                app.handle_key(press(KeyCode::Right), &mut engine);
            }
        }
        app.handle_key(press(KeyCode::Char(',')), &mut engine);
        assert!(!app.session.is_composing());
        assert_eq!(app.document, "你好，");
    }
}
