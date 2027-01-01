//! Console output. Two modes:
//!
//! - **Plain** (default): ordinary scrolling log lines.
//! - **Panel** (`Show Reasoning`): full-screen `crossterm` UI on the alternate
//!   screen. Title row with the version, API log, scrollable reasoning below it, and a fixed bottom
//!   row with `[ Clear Chat ]`, `[ Return To Start ]`, and the context bar.
//!
//! In panel mode one thread owns the screen: it handles input and redraws at
//! most every [`FRAME`]. Everything else only changes the state and sets
//! `dirty`, so a fast model never waits for the terminal. Every frame places
//! every row itself, which is what keeps click positions exact.

use std::collections::VecDeque;
use std::io::{self, Write};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use tokio::sync::oneshot;

use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton,
    MouseEventKind,
};
use crossterm::style::{Attribute, Color, ResetColor, SetAttribute, SetForegroundColor};
use crossterm::terminal::{
    self, BeginSynchronizedUpdate, Clear, ClearType, DisableLineWrap, EnableLineWrap, EndSynchronizedUpdate,
    EnterAlternateScreen, LeaveAlternateScreen,
};
use crossterm::{execute, queue};

const MAX_BLOCKS: usize = 20;
const MAX_LOG_LINES: usize = 1000;
const FRAME: Duration = Duration::from_millis(33);
const DOUBLE_CLICK: Duration = Duration::from_millis(450);
const WHEEL_LINES: isize = 3;
const TITLE: &str = "LlaMasquerade";
const CLEAR_BTN_LABEL: &str = "[ Clear Chat ]";
const CLEAR_BTN_COL: usize = 2;
const RESTART_BTN_LABEL: &str = "[ Return To Start ]";
const RESTART_BTN_GAP: usize = 2;
const RESTART_BTN_COL: usize = CLEAR_BTN_COL + CLEAR_BTN_LABEL.len() + RESTART_BTN_GAP;
const BAR_CELLS: usize = 20;

struct ReasoningBlock {
    id: usize,
    text: String,
    tools: Vec<String>,
    collapsed: bool,
    /// `text` wrapped to a width, rebuilt when either changes.
    wrapped: Option<(usize, Vec<String>)>,
}

/// Scroll position of one area. `top: None` follows the newest line.
#[derive(Default)]
struct Scroll {
    top: Option<usize>,
    /// Largest useful `top`, from the last frame.
    max: usize,
}

impl Scroll {
    /// First line to show, given the current sizes.
    fn start(&mut self, total: usize, height: usize) -> usize {
        self.max = total.saturating_sub(height);
        if self.top.is_some_and(|t| t >= self.max) {
            self.top = None;
        }
        self.top.unwrap_or(self.max)
    }

    fn by(&mut self, lines: isize) {
        let new = self.top.unwrap_or(self.max).saturating_add_signed(lines);
        self.top = (new < self.max).then_some(new);
    }
}

#[derive(Default)]
struct ConsoleState {
    show_reasoning: bool,
    /// Panel mode is on screen.
    ui: bool,
    dirty: bool,
    log: VecDeque<String>,
    /// How many of `log`'s first lines were already printed before the panel opened.
    log_printed: usize,
    blocks: Vec<ReasoningBlock>,
    last_block_id: usize,
    current_block_open: bool,
    /// Tokens in the last request: prompt plus reply.
    context_used: Option<u64>,
    context_max: Option<u64>,
    log_scroll: Scroll,
    pane_scroll: Scroll,
    // Where things are on screen, from the last frame.
    /// First row of the reasoning pane (its separator); `None` if there is none.
    pane_row: Option<usize>,
    header_rows: Vec<(usize, usize)>,
    clear_btn_row: Option<usize>,
    last_click: Option<(Instant, usize)>,
    restarting: bool,
    restart_tx: Option<oneshot::Sender<()>>,
}

/// A colored piece of a row.
#[derive(Clone)]
struct Span(Color, bool, String);
type Row = Vec<Span>;

fn plain(color: Color, text: impl Into<String>) -> Row {
    vec![Span(color, false, text.into())]
}

static STATE: OnceLock<Mutex<ConsoleState>> = OnceLock::new();
static UI_THREAD: OnceLock<Mutex<Option<JoinHandle<()>>>> = OnceLock::new();

fn state() -> MutexGuard<'static, ConsoleState> {
    STATE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

fn ui_thread() -> MutexGuard<'static, Option<JoinHandle<()>>> {
    UI_THREAD.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// Initializes the console renderer with the `Show Reasoning` setting.
pub fn init(show_reasoning: bool) {
    state().show_reasoning = show_reasoning;
}

/// Opens the panel if `Show Reasoning` is enabled. Returns a receiver that fires
/// when the user clicks `[ Return To Start ]`. Falls back to plain mode if the
/// terminal can't do it.
pub fn start_panel() -> Option<oneshot::Receiver<()>> {
    let mut s = state();
    if !s.show_reasoning || terminal::enable_raw_mode().is_err() {
        return None;
    }
    if execute!(io::stdout(), EnterAlternateScreen, EnableMouseCapture, DisableLineWrap, Hide).is_err() {
        let _ = execute!(io::stdout(), Show, EnableLineWrap, DisableMouseCapture, LeaveAlternateScreen);
        let _ = terminal::disable_raw_mode();
        return None;
    }
    let (tx, rx) = oneshot::channel();
    s.ui = true;
    s.dirty = true;
    s.restarting = false;
    s.restart_tx = Some(tx);
    s.log_printed = s.log.len();
    drop(s);
    *ui_thread() = Some(std::thread::spawn(ui_loop));
    Some(rx)
}

fn ui_loop() {
    loop {
        let mut pending = event::poll(FRAME).unwrap_or(false);
        while pending {
            let Ok(ev) = event::read() else { return };
            if is_ctrl_c(&ev) {
                shutdown();
                println!("Proxy stopped.");
                std::process::exit(0);
            }
            state().handle(&ev);
            pending = event::poll(Duration::ZERO).unwrap_or(false);
        }

        let mut s = state();
        if s.restarting {
            leave_terminal(&mut s);
            return;
        }
        if !s.ui {
            return;
        }
        if s.dirty {
            s.dirty = false;
            let (w, h) = terminal::size().unwrap_or((80, 24));
            let rows = s.frame(w as usize, h as usize);
            let _ = draw(&rows);
        }
    }
}

fn is_ctrl_c(ev: &Event) -> bool {
    matches!(ev, Event::Key(k) if k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL))
}

/// Writes a whole frame at once. Rows are overwritten in place, so nothing flickers.
fn draw(rows: &[Row]) -> io::Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    queue!(buf, BeginSynchronizedUpdate)?;
    for (y, row) in rows.iter().enumerate() {
        queue!(buf, MoveTo(0, y as u16))?;
        for Span(color, bold, text) in row {
            queue!(buf, SetForegroundColor(*color))?;
            if *bold {
                queue!(buf, SetAttribute(Attribute::Bold))?;
            }
            buf.extend_from_slice(text.as_bytes());
            queue!(buf, SetAttribute(Attribute::Reset), ResetColor)?;
        }
        queue!(buf, Clear(ClearType::UntilNewLine))?;
    }
    queue!(buf, EndSynchronizedUpdate)?;
    let mut out = io::stdout().lock();
    out.write_all(&buf)?;
    out.flush()
}

fn leave_terminal(s: &mut ConsoleState) {
    if !s.ui {
        return;
    }
    s.ui = false;
    s.restart_tx = None;
    let _ = execute!(io::stdout(), Show, EnableLineWrap, DisableMouseCapture, LeaveAlternateScreen);
    let _ = terminal::disable_raw_mode();
}

/// Closes the panel and prints its log to the normal screen, so it isn't lost.
pub fn shutdown() {
    let mut s = state();
    if !s.ui {
        return;
    }
    leave_terminal(&mut s);
    for line in s.log.iter().skip(s.log_printed) {
        println!("{line}");
    }
}

/// Waits for the panel thread to finish restoring the terminal before returning
/// to the startup selection screen.
pub fn wait_for_panel() {
    let handle = ui_thread().take();
    if let Some(h) = handle {
        let _ = h.join();
    }
    let mut s = state();
    leave_terminal(&mut s);
}

/// Clears session state (logs, reasoning, context) before a fresh startup cycle.
pub fn reset() {
    let mut s = state();
    let show_reasoning = s.show_reasoning;
    *s = ConsoleState { show_reasoning, ..Default::default() };
}

/// One line in the log.
pub fn log_line(msg: impl AsRef<str>) {
    state().log(msg.as_ref());
}

/// Starts a fresh generation turn: its reasoning goes to a new block.
pub fn start_turn() {
    state().current_block_open = false;
}

/// Appends a streaming reasoning delta to the current turn's block.
pub fn append_reasoning(delta: &str) {
    let mut s = state();
    if s.ui && !delta.is_empty() {
        let block = s.current_block();
        block.text.push_str(delta);
        block.wrapped = None;
        s.dirty = true;
    }
}

/// Records a tool call on the current turn's block, or in the log in plain mode.
pub fn set_tool(name: &str) {
    let mut s = state();
    if !s.ui {
        s.log(&format!("  tool call: {name}"));
        return;
    }
    let block = s.current_block();
    if !block.tools.iter().any(|t| t == name) {
        block.tools.push(name.to_string());
    }
    s.dirty = true;
}

/// Marks the active turn complete. Its reasoning stays visible.
pub fn finish_turn() {
    state().current_block_open = false;
}

/// How big the model's context is, if the server says.
pub fn set_context_max(max: Option<u64>) {
    let mut s = state();
    s.context_max = max;
    s.dirty = true;
}

/// How much context the last request took up, prompt and reply together.
pub fn set_context_used(tokens: u64) {
    if tokens == 0 {
        return;
    }
    let mut s = state();
    s.context_used = Some(tokens);
    s.dirty = true;
    if !s.ui {
        let text = context_text(tokens, s.context_max);
        s.log(&format!("  context {text}"));
    }
}

impl ConsoleState {
    fn log(&mut self, msg: &str) {
        if !self.ui {
            println!("{msg}");
        }
        self.log.extend(msg.lines().map(clean));
        while self.log.len() > MAX_LOG_LINES {
            self.log.pop_front();
            self.log_printed = self.log_printed.saturating_sub(1);
        }
        self.dirty = true;
    }

    fn current_block(&mut self) -> &mut ReasoningBlock {
        if !self.current_block_open || self.blocks.is_empty() {
            self.last_block_id += 1;
            self.current_block_open = true;
            if self.blocks.len() == MAX_BLOCKS {
                self.blocks.remove(0);
            }
            self.blocks.push(ReasoningBlock {
                id: self.last_block_id,
                text: String::new(),
                tools: Vec::new(),
                collapsed: false,
                wrapped: None,
            });
        }
        self.blocks.last_mut().unwrap()
    }

    /// Removes all reasoning blocks. A reply still being written continues in a new one.
    fn clear_chat(&mut self) {
        self.blocks.clear();
        self.current_block_open = false;
        self.pane_scroll = Scroll::default();
        self.last_click = None;
        self.dirty = true;
    }

    fn handle(&mut self, ev: &Event) {
        match ev {
            Event::Mouse(m) => {
                let (col, row) = (m.column as usize, m.row as usize);
                match m.kind {
                    MouseEventKind::Down(MouseButton::Left) => self.click(col, row),
                    MouseEventKind::ScrollUp => self.wheel(row, -WHEEL_LINES),
                    MouseEventKind::ScrollDown => self.wheel(row, WHEEL_LINES),
                    _ => {}
                }
            }
            Event::Key(k) if k.kind != KeyEventKind::Release => self.key(k),
            Event::Resize(..) => self.dirty = true,
            _ => {}
        }
    }

    fn key(&mut self, k: &KeyEvent) {
        match k.code {
            KeyCode::Char('c') if k.modifiers.is_empty() => self.clear_chat(),
            KeyCode::Up => self.pane_scroll.by(-1),
            KeyCode::Down => self.pane_scroll.by(1),
            KeyCode::PageUp => self.pane_scroll.by(-10),
            KeyCode::PageDown => self.pane_scroll.by(10),
            KeyCode::Home => self.pane_scroll.by(isize::MIN),
            KeyCode::End => self.pane_scroll.top = None,
            _ => return,
        }
        self.dirty = true;
    }

    /// Scrolls whichever area the mouse is over.
    fn wheel(&mut self, row: usize, lines: isize) {
        if self.pane_row.is_some_and(|r| row >= r) {
            self.pane_scroll.by(lines);
        } else {
            self.log_scroll.by(lines);
        }
        self.dirty = true;
    }

    fn click(&mut self, col: usize, row: usize) {
        if self.clear_btn_row == Some(row) {
            let clear_cols = CLEAR_BTN_COL..CLEAR_BTN_COL + CLEAR_BTN_LABEL.len();
            if clear_cols.contains(&col) {
                self.clear_chat();
                return;
            }
            let restart_cols = RESTART_BTN_COL..RESTART_BTN_COL + RESTART_BTN_LABEL.len();
            if restart_cols.contains(&col) {
                if let Some(tx) = self.restart_tx.take() {
                    self.restarting = true;
                    let _ = tx.send(());
                }
                return;
            }
        }

        // Double-click on a block header folds / unfolds that block;
        // double-click anywhere else in the reasoning pane collapses all blocks.
        let now = Instant::now();
        let double = self.last_click.is_some_and(|(t, r)| r == row && now.duration_since(t) <= DOUBLE_CLICK);
        self.last_click = Some((now, row));
        if !double {
            return;
        }
        if let Some(id) = self.header_rows.iter().find(|(r, _)| *r == row).map(|(_, id)| *id) {
            if let Some(block) = self.blocks.iter_mut().find(|b| b.id == id) {
                block.collapsed = !block.collapsed;
                self.last_click = None;
                self.dirty = true;
            }
            return;
        }
        if self.pane_row.is_some_and(|r| row >= r) && self.clear_btn_row.is_some_and(|btn| row < btn) {
            if self.blocks.iter().any(|b| !b.collapsed) {
                for block in &mut self.blocks {
                    block.collapsed = true;
                }
                self.pane_scroll = Scroll::default();
                self.last_click = None;
                self.dirty = true;
            }
        }
    }

    /// Lays out the whole screen: exactly `height` rows. Remembers where the
    /// clickable things ended up.
    fn frame(&mut self, width: usize, height: usize) -> Vec<Row> {
        let mut rows: Vec<Row> = Vec::with_capacity(height);
        self.header_rows.clear();
        self.pane_row = None;
        self.clear_btn_row = None;
        if height == 0 {
            return rows;
        }

        // The bottom row is always the status row; the title gives way on tiny screens.
        let title_h = usize::from(height >= 6);
        let body = height - 1 - title_h;
        if title_h > 0 {
            let version = crate::version();
            let gap = width.saturating_sub(TITLE.len() + version.len() + 3);
            rows.push(plain(Color::DarkGrey, truncate(&format!("  {TITLE}{}{version}", " ".repeat(gap)), width)));
        }
        let pane = self.pane_lines(width);
        // The reasoning gets at most 60% of the height (plus its separator).
        let pane_h = pane.len().min(body * 3 / 5);
        let log_h = if pane_h > 0 { body - pane_h - 1 } else { body };

        let log: Vec<String> = self.log.iter().flat_map(|l| wrap(l, width)).collect();
        let start = self.log_scroll.start(log.len(), log_h);
        rows.extend(log.into_iter().skip(start).take(log_h).map(|l| plain(Color::Reset, l)));
        rows.resize(title_h + log_h, Row::new());

        if pane_h > 0 {
            let start = self.pane_scroll.start(pane.len(), pane_h);
            self.pane_row = Some(rows.len());
            let label = if self.pane_scroll.top.is_some() { "─ scrolled up, press End to follow " } else { "" };
            let line = "─".repeat(width.saturating_sub(label.chars().count()));
            rows.push(plain(Color::DarkGrey, format!("{label}{line}")));
            for (header, row) in pane.into_iter().skip(start).take(pane_h) {
                if let Some(id) = header {
                    self.header_rows.push((rows.len(), id));
                }
                rows.push(row);
            }
        }

        self.clear_btn_row = Some(rows.len());
        rows.push(self.status_row(width));
        rows
    }

    /// Every line of the reasoning pane; headers carry their block's id.
    fn pane_lines(&mut self, width: usize) -> Vec<(Option<usize>, Row)> {
        let mut lines = Vec::new();
        for block in &mut self.blocks {
            let has_text = !block.text.trim().is_empty();
            if !has_text && block.tools.is_empty() {
                continue;
            }

            let arrow = if block.collapsed { "▶" } else { "▼" };
            let mut header = format!("  {arrow} [thinking #{}]", block.id);
            if !block.tools.is_empty() {
                header.push_str(&format!(" [{}]", block.tools.join(", ")));
            }
            if block.collapsed && has_text {
                let preview: String = block.text.trim().chars().take(width).collect();
                header.push_str(&format!(" \"{}\"", clean(&preview.replace('\n', " "))));
            }
            lines.push((Some(block.id), plain(Color::DarkCyan, truncate(&header, width))));

            if !block.collapsed && has_text {
                let text_width = width.saturating_sub(7).max(10);
                if block.wrapped.as_ref().is_none_or(|(w, _)| *w != text_width) {
                    let text = block.text.trim().lines().flat_map(|l| wrap(&clean(l), text_width)).collect();
                    block.wrapped = Some((text_width, text));
                }
                let (_, text) = block.wrapped.as_ref().unwrap();
                lines.extend(text.iter().map(|l| (None, plain(Color::Grey, format!("      {l}")))));
            }
        }
        lines
    }

    /// `[ Clear Chat ]  [ Return To Start ]` on the left, the context bar on the right.
    fn status_row(&self, width: usize) -> Row {
        let mut row = vec![
            Span(Color::Red, true, format!("{}{CLEAR_BTN_LABEL}", " ".repeat(CLEAR_BTN_COL))),
            Span(Color::Yellow, true, format!("{}{RESTART_BTN_LABEL}", " ".repeat(RESTART_BTN_GAP))),
        ];
        let Some(used) = self.context_used else { return row };
        let left = RESTART_BTN_COL + RESTART_BTN_LABEL.len();

        let text = context_text(used, self.context_max);
        let mut right = vec![Span(Color::Grey, false, format!(" {text}"))];
        let mut right_len = text.chars().count() + 1;
        if let Some(max) = self.context_max.filter(|_| left + right_len + BAR_CELLS + 12 <= width) {
            let share = (used as f64 / max as f64).min(1.0);
            // Any use at all shows at least one cell.
            let full = ((share * BAR_CELLS as f64).round() as usize).max(1);
            let color = match share {
                s if s >= 0.9 => Color::Red,
                s if s >= 0.7 => Color::Yellow,
                _ => Color::Green,
            };
            right.insert(0, Span(Color::DarkGrey, false, "░".repeat(BAR_CELLS - full)));
            right.insert(0, Span(color, false, "█".repeat(full)));
            right.insert(0, Span(Color::Grey, false, "context ".into()));
            right_len += BAR_CELLS + 8;
        }
        if left + right_len + 2 <= width {
            row.push(Span(Color::Reset, false, " ".repeat(width - left - right_len - 1)));
            row.extend(right);
        }
        row
    }
}

/// `24,801 / 131,072 (19%)`, or just the count if the maximum is unknown.
fn context_text(used: u64, max: Option<u64>) -> String {
    match max {
        Some(max) => format!("{} / {} ({}%)", thousands(used), thousands(max), used * 100 / max.max(1)),
        None => format!("{} tokens", thousands(used)),
    }
}

fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Model output can contain anything; control characters would break the layout.
fn clean(line: &str) -> String {
    line.replace('\t', "    ").chars().filter(|c| !c.is_control()).collect()
}

/// Wraps one line at spaces, or mid-word if a word is too long. Never empty.
fn wrap(line: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut out = Vec::new();
    let mut rest: Vec<char> = line.chars().collect();
    while rest.len() > width {
        let cut = rest[..=width].iter().rposition(|c| *c == ' ').filter(|p| *p > width / 2);
        let tail = rest.split_off(cut.map_or(width, |p| p + 1));
        out.push(rest.iter().collect::<String>().trim_end().to_string());
        rest = tail;
    }
    out.push(rest.into_iter().collect());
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

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::MouseEvent;

    fn text(rows: &[Row]) -> Vec<String> {
        rows.iter().map(|r| r.iter().map(|s| s.2.as_str()).collect()).collect()
    }

    fn mouse(s: &mut ConsoleState, kind: MouseEventKind, col: usize, row: usize) {
        let (column, row) = (col as u16, row as u16);
        s.handle(&Event::Mouse(MouseEvent { kind, column, row, modifiers: KeyModifiers::NONE }));
    }

    /// Panel state with 30 log lines and `blocks` blocks of 40 lines each.
    fn sample(blocks: usize) -> ConsoleState {
        let mut s = ConsoleState { show_reasoning: true, ui: true, ..Default::default() };
        for i in 0..30 {
            s.log(&format!("log {i}"));
        }
        for b in 1..=blocks {
            s.current_block_open = false;
            s.current_block().text = (0..40).map(|i| format!("b{b} line {i}\n")).collect();
        }
        s.context_used = Some(24_801);
        s.context_max = Some(131_072);
        s
    }

    fn find(rows: &[Row], needle: &str) -> Option<(usize, usize)> {
        text(rows).iter().enumerate().find_map(|(y, l)| l.find(needle).map(|b| (l[..b].chars().count(), y)))
    }

    #[test]
    fn frame_fits_the_screen() {
        for blocks in 0..3 {
            for (w, h) in [(120, 30), (80, 24), (40, 10), (20, 3), (5, 1), (1, 2), (0, 0)] {
                assert_eq!(sample(blocks).frame(w, h).len(), h, "{w}x{h}, {blocks} blocks");
            }
        }
        for row in text(&sample(2).frame(100, 30)) {
            assert!(row.chars().count() <= 100, "{row}");
        }
    }

    #[test]
    fn clear_button_works_wherever_it_is_drawn() {
        // Several frames and sizes: the click must hit what is on screen.
        for h in [10, 24, 50] {
            let mut s = sample(3);
            for i in 0..5 {
                s.current_block().text.push_str(&format!("more {i}\n"));
                let rows = s.frame(100, h);
                let (x, y) = find(&rows, CLEAR_BTN_LABEL).unwrap();
                if i == 4 {
                    mouse(&mut s, MouseEventKind::Down(MouseButton::Left), x, y - 1);
                    assert_eq!(s.blocks.len(), 3);
                    mouse(&mut s, MouseEventKind::Down(MouseButton::Left), x + CLEAR_BTN_LABEL.len() - 1, y);
                }
            }
            assert!(s.blocks.is_empty());
        }
    }

    #[test]
    fn clearing_mid_reply_keeps_showing_the_rest() {
        let mut s = sample(1);
        s.clear_chat();
        s.current_block().text.push_str("the rest");
        assert!(find(&s.frame(100, 30), "the rest").is_some());
    }

    #[test]
    fn wheel_scrolls_the_area_under_the_mouse() {
        let mut s = sample(1);
        let rows = s.frame(100, 24);
        let (_, pane) = find(&rows, "b1 line 39").expect("follows the newest line");
        for _ in 0..100 {
            mouse(&mut s, MouseEventKind::ScrollUp, 5, pane);
        }
        // New text must not move what the user is reading.
        let block = s.current_block();
        block.text.push_str("newest\n");
        block.wrapped = None;
        let rows = s.frame(100, 24);
        assert!(find(&rows, "[thinking #1]").is_some());
        assert!(find(&rows, "newest").is_none());
        assert!(find(&rows, "log 29").is_some(), "the log stays put");

        for _ in 0..100 {
            mouse(&mut s, MouseEventKind::ScrollDown, 5, pane);
        }
        assert!(find(&s.frame(100, 24), "newest").is_some());

        mouse(&mut s, MouseEventKind::ScrollUp, 5, 0);
        assert!(find(&s.frame(100, 24), "log 29").is_none());
    }

    #[test]
    fn double_click_folds() {
        let mut s = sample(2);
        s.frame(100, 24);
        s.key(&KeyEvent::new(KeyCode::Home, KeyModifiers::NONE));
        let (x, y) = find(&s.frame(100, 24), "[thinking #1]").unwrap();
        mouse(&mut s, MouseEventKind::Down(MouseButton::Left), x, y);
        mouse(&mut s, MouseEventKind::Down(MouseButton::Left), x, y);
        assert!(s.blocks[0].collapsed && !s.blocks[1].collapsed);
        assert!(find(&s.frame(100, 24), "▶ [thinking #1] \"b1 line 0").is_some());
    }

    #[test]
    fn double_click_in_pane_collapses_all() {
        let mut s = sample(2);
        let rows = s.frame(100, 24);
        let (x, y) = find(&rows, "b2 line 39").unwrap();
        mouse(&mut s, MouseEventKind::Down(MouseButton::Left), x, y);
        mouse(&mut s, MouseEventKind::Down(MouseButton::Left), x, y);
        assert!(s.blocks.iter().all(|b| b.collapsed));
    }

    #[test]
    fn return_to_start_button_fires_signal() {
        let mut s = sample(1);
        let (tx, mut rx) = oneshot::channel();
        s.restart_tx = Some(tx);
        let rows = s.frame(100, 24);
        let (x, y) = find(&rows, RESTART_BTN_LABEL).unwrap();
        mouse(&mut s, MouseEventKind::Down(MouseButton::Left), x, y);
        assert!(s.restarting);
        assert!(rx.try_recv().is_ok());
    }

    #[test]
    fn context_bar() {
        let mut s = sample(0);
        let row = text(&s.frame(100, 24)).pop().unwrap();
        assert!(row.ends_with("context ████░░░░░░░░░░░░░░░░ 24,801 / 131,072 (18%)"), "{row}");
        assert_eq!(row.chars().count(), 99);
        s.context_max = None;
        assert!(text(&s.frame(100, 24)).pop().unwrap().ends_with(" 24,801 tokens"));
        s.context_used = None;
        assert!(text(&s.frame(100, 24)).pop().unwrap().ends_with(RESTART_BTN_LABEL));
    }

    #[test]
    fn version_is_top_right() {
        let row = text(&sample(1).frame(100, 24)).remove(0);
        assert!(row.starts_with("  LlaMasquerade ") && row.ends_with(&crate::version()), "{row}");
        assert_eq!(row.chars().count(), 99);
        assert!(crate::version().starts_with("v1."));
    }

    #[test]
    fn wrapping() {
        assert_eq!(wrap("the quick brown fox", 10), ["the quick", "brown fox"]);
        assert_eq!(wrap("abcdefghij", 4), ["abcd", "efgh", "ij"]);
        assert_eq!(wrap("", 4), [""]);
        assert_eq!(clean("a\tb\x1b[31m\r"), "a    b[31m");
    }
}
