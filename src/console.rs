//! Lightweight `crossterm` console UI: scrolling API log on top, persistent
//! bottom panel for active tool calls, foldable reasoning blocks, and a
//! clickable `[ Clear Chat ]` button.

use std::io::{self, Write};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crossterm::cursor::{self, MoveUp};
use crossterm::event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyModifiers, MouseButton, MouseEventKind};
use crossterm::execute;
use crossterm::queue;
use crossterm::style::{Attribute, Color, ResetColor, SetAttribute, SetForegroundColor};
use crossterm::terminal::{self, Clear, ClearType};

const MAX_BLOCKS: usize = 20;
const MAX_LINES_PER_BLOCK: usize = 6;
const DOUBLE_CLICK_MS: u64 = 450;
const CLEAR_BTN_LABEL: &str = "[ Clear Chat ]";

struct ReasoningBlock {
    id: usize,
    text: String,
    tools: Vec<String>,
    collapsed: bool,
}

struct ConsoleState {
    show_reasoning: bool,
    mouse_active: bool,
    next_block_id: usize,
    blocks: Vec<ReasoningBlock>,
    turn_active: bool,
    current_block_open: bool,
    panel_lines: u16,
    /// Terminal row (from top of screen, 0-based) for each block header.
    header_rows: Vec<(u16, usize)>,
    /// `(row, col_start, col_end_inclusive)` for `[ Clear Chat ]`.
    clear_btn_rect: Option<(u16, u16, u16)>,
    last_click: Option<(Instant, u16, u16)>,
}

static STATE: OnceLock<Mutex<ConsoleState>> = OnceLock::new();

fn state() -> &'static Mutex<ConsoleState> {
    STATE.get_or_init(|| {
        Mutex::new(ConsoleState {
            show_reasoning: false,
            mouse_active: false,
            next_block_id: 1,
            blocks: Vec::new(),
            turn_active: false,
            current_block_open: false,
            panel_lines: 0,
            header_rows: Vec::new(),
            clear_btn_rect: None,
            last_click: None,
        })
    })
}

/// Initializes the console renderer with the `Show Reasoning` setting.
pub fn init(show_reasoning: bool) {
    if let Ok(mut s) = state().lock() {
        s.show_reasoning = show_reasoning;
    }
}

/// Enables mouse capture + raw mode in a background thread so users can
/// double-click reasoning headers to fold/unfold them and click `[ Clear Chat ]`.
/// Only called when `Show Reasoning` is enabled.
pub fn start_mouse_listener() {
    let enabled = state().lock().map(|s| s.show_reasoning).unwrap_or(false);
    if !enabled {
        return;
    }
    if terminal::enable_raw_mode().is_err() {
        return;
    }
    if execute!(io::stdout(), EnableMouseCapture).is_err() {
        let _ = terminal::disable_raw_mode();
        return;
    }
    if let Ok(mut s) = state().lock() {
        s.mouse_active = true;
    }

    std::thread::spawn(|| {
        loop {
            let Ok(ev) = event::read() else {
                break;
            };
            match ev {
                Event::Mouse(m) if matches!(m.kind, MouseEventKind::Down(MouseButton::Left)) => {
                    handle_left_click(m.column, m.row);
                }
                Event::Key(k)
                    if k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    shutdown();
                    print!("\r\nProxy stopped.\r\n");
                    let _ = io::stdout().flush();
                    std::process::exit(0);
                }
                Event::Key(k) if k.code == KeyCode::Char('c') && k.modifiers.is_empty() => {
                    clear_chat();
                }
                _ => {}
            }
        }
    });
}

/// Restores terminal mode cleanly before exiting.
pub fn shutdown() {
    let was_active = state()
        .lock()
        .map(|mut s| {
            let was = s.mouse_active;
            s.mouse_active = false;
            was
        })
        .unwrap_or(false);
    if was_active {
        let _ = execute!(io::stdout(), DisableMouseCapture);
        let _ = terminal::disable_raw_mode();
    }
}

/// Prints a normal scrolling log line above the persistent bottom panel.
pub fn log_line(msg: impl AsRef<str>) {
    let mut out = io::stdout();
    let Ok(mut s) = state().lock() else {
        println!("{}", msg.as_ref());
        return;
    };
    clear_panel(&mut out, &mut s);
    let _ = write!(out, "{}\r\n", msg.as_ref());
    draw_panel(&mut out, &mut s);
    let _ = out.flush();
}

/// Starts a fresh generation turn (creates a new persistent block when needed).
pub fn start_turn() {
    let Ok(mut s) = state().lock() else {
        return;
    };
    s.turn_active = true;
    s.current_block_open = false;
}

/// Appends a streaming reasoning delta to the current turn's persistent block.
pub fn append_reasoning(delta: &str) {
    if delta.is_empty() {
        return;
    }
    let mut out = io::stdout();
    let Ok(mut s) = state().lock() else {
        return;
    };
    if !s.show_reasoning {
        return;
    }
    ensure_current_block(&mut s);
    if let Some(block) = s.blocks.last_mut() {
        block.text.push_str(delta);
    }
    redraw(&mut out, &mut s);
}

/// Records a tool call on the current turn's block (or transient status when
/// reasoning display is off).
pub fn set_tool(name: Option<&str>) {
    let Some(name) = name else {
        return;
    };
    let mut out = io::stdout();
    let Ok(mut s) = state().lock() else {
        return;
    };
    ensure_current_block(&mut s);
    if let Some(block) = s.blocks.last_mut() {
        if !block.tools.iter().any(|t| t == name) {
            block.tools.push(name.to_string());
        }
    }
    redraw(&mut out, &mut s);
}

/// Marks the active turn complete **without** erasing reasoning blocks.
pub fn finish_turn() {
    let mut out = io::stdout();
    let Ok(mut s) = state().lock() else {
        return;
    };
    s.turn_active = false;
    s.current_block_open = false;
    // If reasoning is off, only show active tool calls transiently.
    if !s.show_reasoning {
        s.blocks.clear();
    }
    redraw(&mut out, &mut s);
}

/// Clears all stored reasoning & tool blocks.
pub fn clear_chat() {
    let mut out = io::stdout();
    let Ok(mut s) = state().lock() else {
        return;
    };
    clear_panel(&mut out, &mut s);
    s.blocks.clear();
    s.header_rows.clear();
    s.clear_btn_rect = None;
    let _ = out.flush();
}

fn ensure_current_block(s: &mut ConsoleState) {
    if !s.current_block_open {
        let id = s.next_block_id;
        s.next_block_id += 1;
        s.blocks.push(ReasoningBlock {
            id,
            text: String::new(),
            tools: Vec::new(),
            collapsed: false,
        });
        s.current_block_open = true;
        if s.blocks.len() > MAX_BLOCKS {
            let extra = s.blocks.len() - MAX_BLOCKS;
            s.blocks.drain(..extra);
        }
    }
}

fn handle_left_click(col: u16, row: u16) {
    let mut out = io::stdout();
    let Ok(mut s) = state().lock() else {
        return;
    };

    // Single click on `[ Clear Chat ]` clears all blocks immediately.
    if let Some((btn_row, c0, c1)) = s.clear_btn_rect {
        if row == btn_row && col >= c0 && col <= c1 {
            clear_panel(&mut out, &mut s);
            s.blocks.clear();
            s.header_rows.clear();
            s.clear_btn_rect = None;
            s.last_click = None;
            let _ = out.flush();
            return;
        }
    }

    // Double-click on a block header folds / unfolds that reasoning block.
    let now = Instant::now();
    let is_double = s.last_click.is_some_and(|(t, _, last_row)| {
        last_row == row && now.duration_since(t) <= Duration::from_millis(DOUBLE_CLICK_MS)
    });
    s.last_click = Some((now, col, row));

    if is_double {
        if let Some((_, block_id)) = s.header_rows.iter().find(|(r, _)| *r == row).copied() {
            if let Some(block) = s.blocks.iter_mut().find(|b| b.id == block_id) {
                block.collapsed = !block.collapsed;
                s.last_click = None;
                redraw(&mut out, &mut s);
            }
        }
    }
}

fn redraw(out: &mut io::Stdout, s: &mut ConsoleState) {
    clear_panel(out, s);
    draw_panel(out, s);
    let _ = out.flush();
}

fn clear_panel(out: &mut io::Stdout, s: &mut ConsoleState) {
    if s.panel_lines == 0 {
        return;
    }
    for _ in 0..s.panel_lines {
        let _ = queue!(out, MoveUp(1), Clear(ClearType::CurrentLine));
    }
    s.panel_lines = 0;
    s.header_rows.clear();
    s.clear_btn_rect = None;
}

fn draw_panel(out: &mut io::Stdout, s: &mut ConsoleState) {
    if s.blocks.is_empty() {
        return;
    }

    let (term_w, term_h) = terminal::size().unwrap_or((80, 24));
    let width = (term_w as usize).saturating_sub(2).max(20);
    let mut lines: Vec<(Option<usize>, bool, Color, String)> = Vec::new();
    // tuple: (header_block_id, is_clear_btn_row, color, text)

    lines.push((None, false, Color::DarkGrey, "─".repeat(width.min(80))));

    for block in &s.blocks {
        let has_text = s.show_reasoning && !block.text.trim().is_empty();
        let has_tools = !block.tools.is_empty();
        if !has_text && !has_tools {
            continue;
        }

        let arrow = if block.collapsed { "▶" } else { "▼" };
        let preview = if block.collapsed && has_text {
            let one_line = block.text.replace(['\r', '\n'], " ");
            format!(" \"{}\"", truncate(one_line.trim(), width.saturating_sub(32)))
        } else {
            String::new()
        };
        let tool_tag = if has_tools {
            format!(" [{}]", block.tools.join(", "))
        } else {
            String::new()
        };
        let header = truncate(
            &format!("  {arrow} [thinking #{}]{tool_tag}{preview}", block.id),
            width,
        );
        lines.push((Some(block.id), false, Color::DarkCyan, header));

        if !block.collapsed && has_text {
            for wrapped in wrap_tail(&block.text, width.saturating_sub(6), MAX_LINES_PER_BLOCK) {
                lines.push((None, false, Color::Grey, format!("      {wrapped}")));
            }
        }
    }

    lines.push((None, true, Color::Red, format!("  {CLEAR_BTN_LABEL}")));

    // Reserve at most 60% of the terminal height so the top API log stays visible.
    let max_rows = ((term_h as usize) * 3 / 5).max(4);
    let start = if lines.len() > max_rows {
        lines.len() - max_rows
    } else {
        0
    };
    let visible = &lines[start..];

    let cursor_row_start = cursor::position().map(|(_, r)| r).unwrap_or(0);
    let mut drawn: u16 = 0;

    for (header_id, is_clear_btn, color, text) in visible {
        let _ = queue!(out, Clear(ClearType::CurrentLine), SetForegroundColor(*color));
        if *is_clear_btn {
            let _ = queue!(out, SetAttribute(Attribute::Bold));
        }
        let _ = write!(out, "{text}\r\n");
        if *is_clear_btn {
            let _ = queue!(out, SetAttribute(Attribute::Reset));
        }
        let _ = queue!(out, ResetColor);

        let est_row = (cursor_row_start + drawn).min(term_h.saturating_sub(1));
        if let Some(id) = header_id {
            s.header_rows.push((est_row, *id));
        }
        if *is_clear_btn {
            let c0 = 2u16;
            let c1 = c0 + CLEAR_BTN_LABEL.chars().count() as u16 - 1;
            s.clear_btn_rect = Some((est_row, c0, c1));
        }
        drawn += 1;
    }

    // If the terminal scrolled while printing, recompute absolute rows from current cursor.
    if let Ok((_, end_row)) = cursor::position() {
        let actual_start = end_row.saturating_sub(drawn);
        if actual_start != cursor_row_start {
            let delta = cursor_row_start.saturating_sub(actual_start);
            for (r, _) in &mut s.header_rows {
                *r = r.saturating_sub(delta);
            }
            if let Some((ref mut r, _, _)) = s.clear_btn_rect {
                *r = r.saturating_sub(delta);
            }
        }
    }

    s.panel_lines = drawn;
}

fn wrap_tail(text: &str, max_width: usize, max_lines: usize) -> Vec<String> {
    let mut out = Vec::new();
    for raw_line in text.replace('\r', "").lines() {
        let mut cur = String::new();
        for ch in raw_line.chars() {
            cur.push(ch);
            if cur.chars().count() >= max_width {
                out.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() || out.is_empty() {
            out.push(cur);
        }
    }
    if out.len() > max_lines {
        out.drain(..out.len() - max_lines);
    }
    out
}

fn truncate(s: &str, max_width: usize) -> String {
    if s.chars().count() <= max_width {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(max_width.saturating_sub(3)).collect();
        t.push_str("...");
        t
    }
}
