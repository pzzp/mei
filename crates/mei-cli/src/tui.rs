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
use mei_core::decoder::CandidateKind;
use mei_core::memory::Lang;
use mei_core::session::{Engine, InputMode, Session};
use mei_core::syllable::FuzzyFlags;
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
    session: Session,
    show_debug: bool,
    status_toast: String,
    should_quit: bool,
}

impl TuiApp {
    fn new() -> Self {
        Self {
            document: String::new(),
            session: Session::new(7),
            show_debug: true,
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

        // Handle Ctrl/Alt chords case-insensitively (Caps Lock safe) and ignore unrecognized chords.
        if ctrl {
            match key.code {
                KeyCode::Char(c) => match c.to_ascii_lowercase() {
                    'c' | 'q' => self.should_quit = true,
                    'l' => {
                        self.document.clear();
                        self.session.clear();
                        self.session.reset_context(engine);
                        self.status_toast = "已清空文本区".into();
                    }
                    'd' => self.forget_highlighted(engine),
                    _ => {}
                },
                KeyCode::Left if self.session.is_composing() => self.session.move_cursor(-1),
                KeyCode::Right if self.session.is_composing() => self.session.move_cursor(1),
                _ => {}
            }
            return;
        }
        if alt {
            return;
        }

        match key.code {
            KeyCode::F(1) | KeyCode::BackTab => {
                // Switching modes commits unfinished raw buffer WITHOUT learning it as English
                // and resets session context so subsequent Backspace cannot undo prior ZH memory.
                if self.session.is_composing()
                    && let Some(raw) = self.session.commit_raw_without_learning(engine)
                {
                    self.document.push_str(&raw);
                }
                let mode = self.session.toggle_input_mode(engine);
                self.status_toast = match mode {
                    InputMode::En => "已切换为：纯英文直出模式".into(),
                    InputMode::Zh => "已切换为：全拼 + 中英混输模式".into(),
                };
                return;
            }
            KeyCode::F(2) => {
                self.show_debug = !self.show_debug;
                engine.config.include_trace = self.show_debug;
                if self.show_debug && self.session.is_composing() {
                    self.session.redecode(engine);
                }
                return;
            }
            KeyCode::F(3) => {
                let next = if engine.config.dag.fuzzy.is_empty() {
                    FuzzyFlags::COMMON
                } else if engine.config.dag.fuzzy == FuzzyFlags::ALL {
                    FuzzyFlags::NONE
                } else {
                    FuzzyFlags::ALL
                };
                engine.set_fuzzy(next);
                self.session.redecode(engine);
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
        if self.session.input_mode() == InputMode::En {
            match key.code {
                KeyCode::Char(c) => {
                    self.document.push(c);
                    self.session.reset_context(engine);
                    self.session.note_direct_char(c);
                }
                KeyCode::Enter => {
                    self.document.push('\n');
                    self.session.reset_context(engine);
                }
                KeyCode::Backspace => {
                    if self.document.pop().is_some()
                        && let Some(undone) = self.session.on_committed_backspace(1, engine)
                    {
                        self.status_toast = format!("已撤销上一轮记忆: 「{undone}」");
                    }
                }
                KeyCode::Tab => {
                    self.document.push_str("    ");
                    self.session.reset_context(engine);
                }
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
                KeyCode::Home => self.session.move_cursor_home(),
                KeyCode::End => self.session.move_cursor_end(),
                KeyCode::Enter => {
                    if let Some(raw) = self.session.commit_raw(engine) {
                        self.document.push_str(&raw);
                        self.status_toast = format!("原样上屏: {raw}");
                    }
                }
                KeyCode::Char(' ') => {
                    if let Some(text) = self.session.select_highlighted(engine) {
                        self.document.push_str(&text);
                        self.status_toast = format!("上屏: {text}");
                    }
                }
                KeyCode::Char(d @ '0'..='9') => {
                    // Continue digit entry only after a digit/code symbol (`utf-16`, `x86_64`,
                    // `c++20`) or when no lexicon candidate exists (`RawAscii`-only like `mp3`).
                    // Out-of-range digits during normal pinyin composition are ignored cleanly.
                    let consumed = self.session.raw_input().len() - self.session.remaining_input().len();
                    let prev_byte = self
                        .session
                        .cursor()
                        .checked_sub(1)
                        .filter(|&pos| pos >= consumed)
                        .and_then(|pos| self.session.raw_input().as_bytes().get(pos).copied());
                    let continue_digit_token = prev_byte.is_some_and(|b| {
                        b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'+' | b'#')
                    }) || (self.session.candidates().len() == 1
                        && self.session.candidates()[0].kind == CandidateKind::RawAscii);
                    if continue_digit_token {
                        self.session.push_char(d, engine);
                    } else if d != '0' {
                        let idx = (d as u8 - b'1') as usize;
                        if idx < self.session.page_size()
                            && idx < self.session.current_page_candidates().len()
                            && let Some(text) = self.session.select_in_page(idx, engine)
                        {
                            self.document.push_str(&text);
                            self.status_toast = format!("上屏: {text}");
                        }
                    }
                }
                KeyCode::PageUp => self.session.prev_page(),
                KeyCode::PageDown | KeyCode::Char('=') => self.session.next_page(),
                KeyCode::Char('-') => {
                    // On page > 0, `-` pages back (MS Pinyin habit); on page 0 it enters `-` (`utf-8`).
                    if self.session.page() > 0 {
                        self.session.prev_page();
                    } else {
                        self.session.push_char('-', engine);
                    }
                }
                KeyCode::Left | KeyCode::Up => self.session.move_highlight(-1),
                KeyCode::Right | KeyCode::Down | KeyCode::Tab => self.session.move_highlight(1),
                KeyCode::Delete => {
                    if self.session.cursor() < self.session.raw_input().len() {
                        self.session.delete_forward(engine);
                    } else {
                        self.forget_highlighted(engine);
                    }
                }
                KeyCode::Char(c) if is_composing_char(c) => {
                    self.session.push_char(c, engine);
                }
                KeyCode::Char(c) => {
                    if let Some(text) = self.session.commit_complete(engine) {
                        self.document.push_str(&text);
                    }
                    self.push_direct_zh_char(c, engine);
                }
                _ => {}
            }
        } else {
            match key.code {
                KeyCode::Char(c) if c.is_ascii_alphabetic() => {
                    self.session.push_char(c, engine);
                }
                KeyCode::Char(c) => {
                    self.push_direct_zh_char(c, engine);
                }
                KeyCode::Enter => {
                    self.document.push('\n');
                    self.session.reset_context(engine);
                }
                KeyCode::Backspace => {
                    if self.document.pop().is_some()
                        && let Some(undone) = self.session.on_committed_backspace(1, engine)
                    {
                        self.status_toast = format!("已撤销上一轮记忆: 「{undone}」");
                    }
                }
                KeyCode::Tab => {
                    self.document.push_str("    ");
                    self.session.reset_context(engine);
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

    fn push_direct_zh_char(&mut self, c: char, engine: &mut Engine) {
        if let Some(mapped) = self.session.map_punctuation(c) {
            self.document.push_str(mapped);
            self.session.reset_context(engine);
        } else {
            self.document.push(c);
            self.session.reset_context(engine);
            self.session.note_direct_char(c);
        }
    }
}

fn is_composing_char(c: char) -> bool {
    c.is_ascii_alphabetic() || matches!(c, '\'' | '+' | '#' | '_')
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

pub fn run_tui(engine: &mut Engine) -> io::Result<()> {
    let _guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;

    let mut app = TuiApp::new();
    let saved_trace = engine.config.include_trace;
    engine.config.include_trace = app.show_debug;

    let loop_res = (|| -> io::Result<()> {
        while !app.should_quit {
            terminal.draw(|f| draw_ui(f, &app, engine))?;
            if let Event::Key(key) = event::read()? {
                app.handle_key(key, engine);
            }
        }
        Ok(())
    })();

    engine.config.include_trace = saved_trace;
    let _ = terminal.show_cursor();
    drop(_guard);

    if let Err(e) = engine.compact_memory() {
        eprintln!("warning: failed to compact user memory WAL: {e}");
        if loop_res.is_ok() {
            return Err(e);
        }
    }
    loop_res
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

    // 1. Document Editor Area with inline preedit and word/CJK-aware auto-scroll.
    let mode_tag = match app.session.input_mode() {
        InputMode::En => "EN 直出",
        InputMode::Zh => "全拼 + 中英混输",
    };
    let title = format!(
        " Mei 输入法模拟器 [{mode_tag}]  |  主库: {} 词  扩展库: {}  用户记忆: {} 词 ",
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
    let preedit_line = if app.session.is_composing() {
        let locked = app.session.locked_text(engine.config.auto_space_zh_en);
        let rem = app.session.remaining_input();
        let consumed = app.session.raw_input().len() - rem.len();
        let cursor_in_rem = app.session.cursor().saturating_sub(consumed).min(rem.len());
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
        let page_cands = app.session.current_page_candidates();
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
        let win = visible_candidate_window(&labels, app.session.highlighted_in_page(), cand_inner_w);

        let mut spans: Vec<Span<'_>> = vec![Span::raw(" ")];
        if win.start > 0 {
            spans.push(Span::styled("‹ ", Style::default().fg(Color::DarkGray)));
        }
        for i in win.clone() {
            let is_hl = i == app.session.highlighted_in_page();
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
                    engine.memory().bigram_count(),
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
        " Space/1-7 选词 | Enter 原文 | ←→ 高亮 | Ctrl+←→/Home/End 光标 | -/=/PgUp/PgDn 翻页 | Del/Ctrl+D 忘词 | F1 中英 | F2 遥测 | F3 模糊音 | F4 纠错 | F5 空格 | Ctrl+L 清屏 | Ctrl+Q 退出 ",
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

    fn type_chars(app: &mut TuiApp, engine: &mut Engine, s: &str) {
        for c in s.chars() {
            app.handle_key(press(KeyCode::Char(c)), engine);
        }
    }

    #[test]
    fn tui_punctuation_paired_quotes_digits_and_unmapped_chars() {
        let mut engine = test_engine();
        let mut app = TuiApp::new();

        type_chars(&mut app, &mut engine, "nihao.");
        assert!(!app.session.is_composing());
        assert_eq!(app.document, "你好。");

        // Unrecognized Ctrl chord ignored; unmapped ASCII chars pass through.
        app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL), &mut engine);
        type_chars(&mut app, &mut engine, "{}");
        assert_eq!(app.document, "你好。{}");

        // Paired quotes alternate open/close across commits; decimals & times stay half-width.
        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &mut engine);
        type_chars(&mut app, &mut engine, "\"nihao\"3.14 12:30");
        assert_eq!(app.document, "“你好”3.14 12:30");
    }

    #[test]
    fn tui_types_multidigit_tech_tokens_and_ignores_oob_digits_in_pinyin() {
        let mut engine = test_engine();
        let mut app = TuiApp::new();

        type_chars(&mut app, &mut engine, "zhichiutf-16bianma ");
        assert_eq!(app.document, "支持 utf-16 编码");

        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &mut engine);
        type_chars(&mut app, &mut engine, "x86_64");
        app.handle_key(press(KeyCode::Enter), &mut engine);
        assert_eq!(app.document, "x86_64");

        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &mut engine);
        type_chars(&mut app, &mut engine, "mp3");
        app.handle_key(press(KeyCode::Enter), &mut engine);
        assert_eq!(app.document, "mp3");

        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &mut engine);
        type_chars(&mut app, &mut engine, "c++ ");
        type_chars(&mut app, &mut engine, "chengxu ");
        assert_eq!(app.document, "C++ 程序");

        // Out-of-bounds digit keys (beyond candidate count or 8/9/0) must NOT pollute pinyin.
        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &mut engine);
        type_chars(&mut app, &mut engine, "nihao");
        let oob = app.session.current_page_candidates().len() + 1;
        if oob <= 7 {
            app.handle_key(press(KeyCode::Char((b'0' + oob as u8) as char)), &mut engine);
        }
        app.handle_key(press(KeyCode::Char('8')), &mut engine);
        app.handle_key(press(KeyCode::Char('9')), &mut engine);
        app.handle_key(press(KeyCode::Char('0')), &mut engine);
        assert_eq!(app.session.raw_input(), "nihao");
        app.handle_key(press(KeyCode::Char(' ')), &mut engine);
        assert_eq!(app.document, "你好");
    }

    #[test]
    fn tui_f1_switch_resets_context_without_polluting_memory_and_caps_ctrl_q_quits() {
        let mut engine = test_engine();
        let mut app = TuiApp::new();

        // Composing F1 commits raw without learning.
        type_chars(&mut app, &mut engine, "nihao");
        app.handle_key(press(KeyCode::F(1)), &mut engine);
        assert_eq!(app.session.input_mode(), InputMode::En);
        assert_eq!(engine.memory().en_word_count(), 0);

        // Switch back to Zh, commit "你好", then idle F1 -> En and Backspace must NOT undo ZH memory.
        app.handle_key(press(KeyCode::F(1)), &mut engine);
        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &mut engine);
        type_chars(&mut app, &mut engine, "nihao ");
        let nihao_syls = parse_pinyin_sequence("ni hao").unwrap();
        assert!(engine.memory().zh_unigram_count(&nihao_syls, "你好") > 0.5);

        app.handle_key(press(KeyCode::F(1)), &mut engine);
        assert_eq!(app.session.input_mode(), InputMode::En);
        app.handle_key(press(KeyCode::Backspace), &mut engine);
        assert!(
            engine.memory().zh_unigram_count(&nihao_syls, "你好") > 0.5,
            "idle F1 to En must reset context so subsequent Backspace does not undo ZH memory"
        );

        // Caps Lock Ctrl+Q must still quit.
        app.handle_key(KeyEvent::new(KeyCode::Char('Q'), KeyModifiers::CONTROL), &mut engine);
        assert!(app.should_quit);
    }

    #[test]
    fn tui_mid_edit_cursor_and_wrapped_rows_boundaries() {
        let mut engine = test_engine();
        let mut app = TuiApp::new();

        // Fix typo mid-preedit using Ctrl+Left, Home, End, and Delete.
        type_chars(&mut app, &mut engine, "nhao");
        app.handle_key(KeyEvent::new(KeyCode::Left, KeyModifiers::CONTROL), &mut engine);
        app.handle_key(KeyEvent::new(KeyCode::Left, KeyModifiers::CONTROL), &mut engine);
        app.handle_key(KeyEvent::new(KeyCode::Left, KeyModifiers::CONTROL), &mut engine);
        app.handle_key(press(KeyCode::Char('i')), &mut engine);
        assert_eq!(app.session.raw_input(), "nihao");

        app.handle_key(press(KeyCode::Home), &mut engine);
        app.handle_key(press(KeyCode::Char('x')), &mut engine);
        app.handle_key(press(KeyCode::Home), &mut engine);
        app.handle_key(press(KeyCode::Delete), &mut engine);
        app.handle_key(press(KeyCode::End), &mut engine);
        assert_eq!(app.session.raw_input(), "nihao");
        app.handle_key(press(KeyCode::Char(' ')), &mut engine);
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
        let mut engine = test_engine();
        let mut app = TuiApp::new();

        // Commit OOV English typo, then press Backspace -> memory rolled back immediately.
        type_chars(&mut app, &mut engine, "daachrse");
        app.handle_key(press(KeyCode::Enter), &mut engine);
        assert_eq!(app.document, "daachrse");
        assert!(engine.memory().en_unigram_count("daachrse") > 0.5);

        app.handle_key(press(KeyCode::Backspace), &mut engine);
        assert_eq!(app.document, "daachrs");
        assert_eq!(engine.memory().en_unigram_count("daachrse"), 0.0);
        assert!(app.status_toast.contains("daachrse"));

        // Commit a good word followed by punctuation, then Backspace the punctuation:
        // the word before punctuation must stay learned.
        app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &mut engine);
        type_chars(&mut app, &mut engine, "nihao.");
        assert_eq!(app.document, "你好。");
        let nihao_syls = parse_pinyin_sequence("ni hao").unwrap();
        assert!(engine.memory().zh_unigram_count(&nihao_syls, "你好") > 0.5);

        app.handle_key(press(KeyCode::Backspace), &mut engine);
        assert_eq!(app.document, "你好");
        assert!(engine.memory().zh_unigram_count(&nihao_syls, "你好") > 0.5);
    }
}
