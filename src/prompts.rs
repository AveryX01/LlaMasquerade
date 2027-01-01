//! System prompt override discovery (`Masquerade_System_*.txt` next to the exe),
//! startup arrow-key picker, request injection, and optional original-prompt dumps.

use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crossterm::cursor::{Hide, MoveUp, Show};
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::queue;
use crossterm::style::{Attribute, Color, ResetColor, SetAttribute, SetForegroundColor};
use crossterm::terminal::{self, Clear, ClearType};
use serde_json::{Value, json};

const PREFIX: &str = "Masquerade_System_";
const SUFFIX: &str = ".txt";

pub struct PromptOverride {
    pub name: String,
    pub text: String,
}

fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Finds `Masquerade_System_*.txt` files next to the exe, sorted by name.
pub fn discover() -> Vec<(String, PathBuf)> {
    discover_in(&exe_dir())
}

fn discover_in(dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter_map(|e| {
            let path = e.path();
            if !path.is_file() {
                return None;
            }
            let file_name = path.file_name()?.to_str()?;
            let label = extract_label(file_name)?;
            Some((label.to_string(), path))
        })
        .collect();
    found.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
    found
}

fn extract_label(file_name: &str) -> Option<&str> {
    let rest = file_name.strip_prefix(PREFIX)?;
    let label = rest.strip_suffix(SUFFIX)?;
    (!label.is_empty()).then_some(label)
}

/// Writes all original system/developer messages (or the first readable
/// message) to the next available `Dump_SystemN.txt` next to the exe.
/// Identical consecutive prompts are skipped. Call before applying an override.
pub fn dump_request(req: &Value, last_dumped: &Mutex<Option<String>>) {
    dump_request_in(&exe_dir(), req, last_dumped);
}

fn dump_request_in(dir: &Path, req: &Value, last_dumped: &Mutex<Option<String>>) {
    let Some(text) = request_dump_text(req) else { return };
    let mut last_dumped = last_dumped.lock().unwrap_or_else(|e| e.into_inner());
    if last_dumped.as_deref() == Some(text.as_str()) {
        return;
    }
    match write_next_dump(dir, &text) {
        Ok(path) => {
            *last_dumped = Some(text);
            crate::console::log_line(format!("  [debug] saved {}", path.display()));
        }
        Err(e) => crate::console::log_line(format!("  [debug] could not write system prompt dump: {e}")),
    }
}

fn request_dump_text(req: &Value) -> Option<String> {
    if let Some(system) = req.get("system").and_then(content_text) {
        return Some(system);
    }

    if let Some(messages) = req.get("messages").and_then(Value::as_array) {
        return combine_prompt_text(messages.iter().filter(|message| is_prompt_message(message)))
            .or_else(|| messages.iter().find_map(message_text));
    }

    if let Some(input) = req.get("input").and_then(Value::as_array) {
        return combine_prompt_text(
            input
                .iter()
                .filter(|item| is_responses_message(item) && is_prompt_message(item)),
        )
        .or_else(|| {
            input
                .iter()
                .filter(|item| is_responses_message(item))
                .find_map(message_text)
        });
    }

    for key in ["system", "prompt", "input"] {
        if let Some(text) = req.get(key).and_then(Value::as_str).filter(|s| !s.is_empty()) {
            return Some(text.to_string());
        }
    }
    None
}

fn combine_prompt_text<'a>(messages: impl Iterator<Item = &'a Value>) -> Option<String> {
    let texts = messages.filter_map(message_text).collect::<Vec<_>>();
    if texts.is_empty() {
        None
    } else {
        Some(texts.join("\n\n---\n\n"))
    }
}

fn is_prompt_message(message: &Value) -> bool {
    matches!(
        message.get("role").and_then(Value::as_str),
        Some("system") | Some("developer")
    )
}

fn is_responses_message(item: &Value) -> bool {
    item.get("type").and_then(Value::as_str) == Some("message")
}

fn message_text(message: &Value) -> Option<String> {
    message
        .get("content")
        .and_then(content_text)
        .or_else(|| {
            message
                .get("text")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
}

fn content_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) if !text.is_empty() => Some(text.clone()),
        Value::Array(parts) => {
            let text = parts
                .iter()
                .filter_map(|part| {
                    part.get("text")
                        .and_then(Value::as_str)
                        .or_else(|| part.get("content").and_then(Value::as_str))
                })
                .collect::<Vec<_>>()
                .join("\n");
            (!text.is_empty()).then_some(text)
        }
        _ => None,
    }
}

fn write_next_dump(dir: &Path, text: &str) -> io::Result<PathBuf> {
    let mut number = 1u64;
    loop {
        let path = dir.join(format!("Dump_System{number}.txt"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                file.write_all(text.as_bytes())?;
                return Ok(path);
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => number += 1,
            Err(e) => return Err(e),
        }
    }
}

/// Shows an interactive Up/Down arrow menu if any override files exist.
/// Returns `None` if no files exist or the user picks the default option.
pub fn pick_interactive(found: &[(String, PathBuf)]) -> Option<PromptOverride> {
    if found.is_empty() {
        return None;
    }

    let mut labels: Vec<String> = Vec::with_capacity(found.len() + 1);
    labels.push("Default (no override)".to_string());
    for (name, _) in found {
        labels.push(name.clone());
    }

    println!();
    println!("System Prompt overrides found, which one would you like to use?");
    println!("(Use ↑/↓ arrow keys and Enter to select, Esc for default)");
    println!();

    let selected = run_picker(&labels).unwrap_or(0);
    if selected == 0 {
        println!("Using default system prompt.");
        return None;
    }

    let (name, path) = &found[selected - 1];
    match std::fs::read_to_string(path) {
        Ok(text) => {
            println!("Using system prompt override: {name} ({})", path.display());
            Some(PromptOverride { name: name.clone(), text })
        }
        Err(e) => {
            eprintln!("Could not read {}: {e}. Using default system prompt.", path.display());
            None
        }
    }
}

/// Arrow-key menu. Returns the chosen index; Esc picks the first item.
pub fn run_picker(items: &[String]) -> io::Result<usize> {
    let mut stdout = io::stdout();
    terminal::enable_raw_mode()?;
    let res = (|| -> io::Result<usize> {
        let mut idx: usize = 0;
        let _ = queue!(stdout, Hide);
        draw_items(&mut stdout, items, idx)?;

        loop {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        idx = if idx == 0 { items.len() - 1 } else { idx - 1 };
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        idx = (idx + 1) % items.len();
                    }
                    KeyCode::Enter => {
                        println!();
                        return Ok(idx);
                    }
                    KeyCode::Esc => {
                        println!();
                        return Ok(0);
                    }
                    KeyCode::Char('c') if key.modifiers.contains(event::KeyModifiers::CONTROL) => {
                        let _ = queue!(stdout, Show);
                        let _ = stdout.flush();
                        let _ = terminal::disable_raw_mode();
                        std::process::exit(0);
                    }
                    _ => continue,
                }
                let _ = queue!(stdout, MoveUp(items.len() as u16));
                draw_items(&mut stdout, items, idx)?;
            }
        }
    })();
    let _ = queue!(stdout, Show);
    let _ = stdout.flush();
    let _ = terminal::disable_raw_mode();
    res
}

fn draw_items(stdout: &mut io::Stdout, items: &[String], selected: usize) -> io::Result<()> {
    for (i, item) in items.iter().enumerate() {
        let _ = queue!(stdout, Clear(ClearType::CurrentLine));
        if i == selected {
            let _ = queue!(
                stdout,
                SetForegroundColor(Color::Cyan),
                SetAttribute(Attribute::Bold)
            );
            write!(stdout, "  > {item}\r\n")?;
            let _ = queue!(stdout, SetAttribute(Attribute::Reset), ResetColor);
        } else {
            write!(stdout, "    {item}\r\n")?;
        }
    }
    stdout.flush()
}

/// Replaces `system`/`developer` message items in a `/v1/responses` request
/// while keeping user/assistant/tool messages intact.
pub fn apply_to_responses(req: &mut Value, override_text: &str) {
    let Some(input) = req.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    input.retain(|item| {
        let is_msg = item.get("type").and_then(Value::as_str) == Some("message");
        let role = item.get("role").and_then(Value::as_str).unwrap_or("");
        !(is_msg && matches!(role, "system" | "developer"))
    });
    input.insert(
        0,
        json!({
            "type": "message",
            "role": "developer",
            "content": [{ "type": "input_text", "text": override_text }]
        }),
    );
}

/// Replaces `system` messages in a `/v1/chat/completions` request.
pub fn apply_to_chat(req: &mut Value, override_text: &str) {
    let Some(messages) = req.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    messages.retain(|m| m.get("role").and_then(Value::as_str) != Some("system"));
    messages.insert(
        0,
        json!({
            "role": "system",
            "content": override_text
        }),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_override_filename() {
        assert_eq!(extract_label("Masquerade_System_SomeName.txt"), Some("SomeName"));
        assert_eq!(extract_label("Masquerade_System_Prompt2.txt"), Some("Prompt2"));
        assert_eq!(extract_label("Masquerade_System_.txt"), None);
        assert_eq!(extract_label("other.txt"), None);
    }

    #[test]
    fn extracts_anthropic_system_array() {
        let req = json!({
            "system": [
                { "type": "text", "text": "Part one." },
                { "type": "text", "text": "Part two." }
            ],
            "messages": [
                { "role": "user", "content": "hello" }
            ]
        });
        assert_eq!(request_dump_text(&req).as_deref(), Some("Part one.\nPart two."));
    }

    #[test]
    fn replaces_responses_developer_messages() {
        let mut req = json!({
            "input": [
                { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "old" }] },
                { "type": "message", "role": "system", "content": [{ "type": "input_text", "text": "old2" }] },
                { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "hi" }] }
            ]
        });
        apply_to_responses(&mut req, "new system prompt");
        let input = req["input"].as_array().unwrap();
        assert_eq!(input.len(), 2);
        assert_eq!(input[0]["role"], "developer");
        assert_eq!(input[0]["content"][0]["text"], "new system prompt");
        assert_eq!(input[1]["role"], "user");
    }

    #[test]
    fn replaces_chat_system_messages() {
        let mut req = json!({
            "messages": [
                { "role": "system", "content": "old" },
                { "role": "user", "content": "hi" }
            ]
        });
        apply_to_chat(&mut req, "new");
        let msgs = req["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "new");
        assert_eq!(msgs[1]["role"], "user");
    }

    #[test]
    fn extracts_prompt_or_first_message() {
        let chat = json!({
            "messages": [
                { "role": "system", "content": "system prompt" },
                { "role": "user", "content": "hello" }
            ]
        });
        assert_eq!(request_dump_text(&chat).as_deref(), Some("system prompt"));

        let responses = json!({
            "input": [
                { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "developer prompt" }] },
                { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "hello" }] }
            ]
        });
        assert_eq!(request_dump_text(&responses).as_deref(), Some("developer prompt"));

        let fallback = json!({ "messages": [{ "role": "user", "content": "first message" }] });
        assert_eq!(request_dump_text(&fallback).as_deref(), Some("first message"));

        let empty_system = json!({
            "messages": [
                { "role": "system", "content": "" },
                { "role": "user", "content": "fallback message" }
            ]
        });
        assert_eq!(request_dump_text(&empty_system).as_deref(), Some("fallback message"));

        let generate = json!({ "system": "generate prompt", "prompt": "user prompt" });
        assert_eq!(request_dump_text(&generate).as_deref(), Some("generate prompt"));
    }

    #[test]
    fn dump_files_do_not_overwrite() {
        let dir = std::env::temp_dir().join(format!("llamasquerade-dump-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Dump_System1.txt"), "keep").unwrap();

        let path = write_next_dump(&dir, "new").unwrap();
        assert_eq!(path.file_name().unwrap(), "Dump_System2.txt");
        assert_eq!(std::fs::read_to_string(dir.join("Dump_System1.txt")).unwrap(), "keep");
        assert_eq!(std::fs::read_to_string(path).unwrap(), "new");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
