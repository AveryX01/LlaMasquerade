//! `proxy_settings.txt`, kept next to the exe. Created with defaults on first run.
//!
//! Format: one `Name:[value]` per line, `//` lines are comments.

use std::io::ErrorKind;
use std::path::PathBuf;

const FILE_NAME: &str = "proxy_settings.txt";

const KEY_OLLAMA: &str = "Default Ollama Address";
const KEY_BACKEND: &str = "Output Port";
const KEY_SHOW_REASONING: &str = "Show Reasoning";
const KEY_DEBUG_CAPTURES: &str = "Debug Captures";
const KEY_DUMP_SYSTEM_PROMPT: &str = "Dump_SystemPrompt";

const DEFAULT_OLLAMA: &str = "http://localhost:11434";
const DEFAULT_BACKEND: &str = "http://127.0.0.1:2950";
const DEFAULT_SHOW_REASONING: bool = false;
const DEFAULT_DEBUG_CAPTURES: bool = false;
const DEFAULT_DUMP_SYSTEM_PROMPT: bool = false;

const TEMPLATE: &str = "\
// LlaMasquerade settings. Edit the values inside [ ], then restart the proxy.
// Delete this file to get the defaults back.

// Where apps look for Ollama. Ollama's default is http://localhost:11434, so most apps find it on their own.
// Use http://0.0.0.0:11434 to let other devices on your network connect (there's no password, so only on a trusted network).
Default Ollama Address:[http://localhost:11434]

// The llama.cpp server (llama serve / llama-server) that actually answers the requests.
// Add more Output Port lines to be asked which one to use at startup. Text after the ] is shown as its name:
//   Output Port:[http://127.0.0.1:8080] Other server
Output Port:[http://127.0.0.1:2950]

// Show live reasoning traces from the model in the bottom area of the console.
// When enabled, double-click a reasoning header to fold/unfold it, or click Clear Chat.
Show Reasoning:[false]

// Save raw /v1/models and /v1/responses payloads into debug_captures/ (debug builds only).
Debug Captures:[false]

// Dump all original system/developer messages to Dump_SystemN.txt next to the exe.
// Existing dumps are kept; identical consecutive prompts are skipped.
Dump_SystemPrompt:[false]
";

#[derive(Debug, PartialEq)]
pub struct Backend {
    /// Base URL, no trailing slash.
    pub url: String,
    /// Optional text after the `]`, shown in the startup picker.
    pub name: String,
}

pub struct Settings {
    /// As written in the file, for display.
    pub ollama_url: String,
    /// `host:port` to bind.
    pub bind_addr: String,
    /// One per `Output Port` line, never empty. More than one means: ask at startup.
    pub backends: Vec<Backend>,
    /// Whether to display live reasoning deltas in the console.
    pub show_reasoning: bool,
    /// Whether to write raw request/response debug captures.
    #[cfg_attr(not(debug_assertions), allow(dead_code))]
    pub debug_captures: bool,
    /// Whether to write the original system prompt to numbered dump files.
    pub dump_system_prompt: bool,
}

pub fn load() -> Settings {
    let path = settings_path();
    let mut ollama = DEFAULT_OLLAMA.to_string();
    let mut backends = Vec::new();
    let mut show_reasoning = DEFAULT_SHOW_REASONING;
    let mut debug_captures = DEFAULT_DEBUG_CAPTURES;
    let mut dump_system_prompt = DEFAULT_DUMP_SYSTEM_PROMPT;

    match std::fs::read_to_string(&path) {
        Ok(text) => {
            for line in text.lines() {
                let Some((key, value)) = parse_line(line) else { continue };
                if key.eq_ignore_ascii_case(KEY_OLLAMA) {
                    ollama = value;
                } else if key.eq_ignore_ascii_case(KEY_BACKEND) {
                    backends.push(Backend { url: to_backend_url(&value), name: trailing_name(line) });
                } else if key.eq_ignore_ascii_case(KEY_SHOW_REASONING) {
                    show_reasoning = parse_bool(&value).unwrap_or(DEFAULT_SHOW_REASONING);
                } else if key.eq_ignore_ascii_case(KEY_DEBUG_CAPTURES) {
                    debug_captures = parse_bool(&value).unwrap_or(DEFAULT_DEBUG_CAPTURES);
                } else if key.eq_ignore_ascii_case(KEY_DUMP_SYSTEM_PROMPT) {
                    dump_system_prompt = parse_bool(&value).unwrap_or(DEFAULT_DUMP_SYSTEM_PROMPT);
                } else {
                    println!("Ignoring unknown setting \"{key}\" in {FILE_NAME}");
                }
            }
            println!("Settings loaded from {}", path.display());
        }
        Err(e) if e.kind() == ErrorKind::NotFound => match std::fs::write(&path, TEMPLATE) {
            Ok(()) => println!("Created settings file {}", path.display()),
            Err(e) => println!(
                "Permissions may not allow me to place my file here ({}): {e}\nUsing the default settings.",
                path.display()
            ),
        },
        Err(e) => println!(
            "Couldn't read {} ({e}). Permissions may not allow me to read my file here.\nUsing the default settings.",
            path.display()
        ),
    }

    if backends.is_empty() {
        backends.push(Backend { url: DEFAULT_BACKEND.to_string(), name: String::new() });
    }

    Settings {
        bind_addr: to_bind_addr(&ollama),
        ollama_url: ollama,
        backends,
        show_reasoning,
        debug_captures,
        dump_system_prompt,
    }
}

fn parse_bool(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn settings_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
        .join(FILE_NAME)
}

/// `Name:[value]` -> (Name, value). Brackets are optional; without them a
/// trailing ` // comment` is cut off.
fn parse_line(line: &str) -> Option<(String, String)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with("//") || line.starts_with('#') {
        return None;
    }
    let (key, rest) = line.split_once(':')?;
    let value = match (rest.find('['), rest.rfind(']')) {
        (Some(a), Some(b)) if b > a => &rest[a + 1..b],
        _ => rest.split(" //").next().unwrap_or(""),
    };
    let value = value.trim();
    (!value.is_empty()).then(|| (key.trim().to_string(), value.to_string()))
}

/// The text after the closing `]`: `Output Port:[7410] // Strata` -> `Strata`.
fn trailing_name(line: &str) -> String {
    let rest = line.rsplit_once(']').map_or("", |(_, r)| r);
    rest.trim().trim_start_matches('/').trim().to_string()
}

/// `http://localhost:11434/` -> `127.0.0.1:11434`.
/// `localhost` is pinned to IPv4 because many apps connect to 127.0.0.1 specifically.
fn to_bind_addr(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let host_port = rest.split('/').next().unwrap_or(rest);
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) if !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()) => (h, p),
        _ => (host_port, "11434"),
    };
    let host = if host.is_empty() || host.eq_ignore_ascii_case("localhost") { "127.0.0.1" } else { host };
    format!("{host}:{port}")
}

/// Accepts a full URL, `host:port`, or just a port number.
fn to_backend_url(value: &str) -> String {
    let value = value.trim().trim_end_matches('/');
    if value.contains("://") {
        value.to_string()
    } else if value.chars().all(|c| c.is_ascii_digit()) {
        format!("http://127.0.0.1:{value}")
    } else {
        format!("http://{value}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lines() {
        let kv = |k: &str, v: &str| Some((k.to_string(), v.to_string()));
        assert_eq!(parse_line("Output Port:[http://127.0.0.1:2950]"), kv("Output Port", "http://127.0.0.1:2950"));
        assert_eq!(parse_line("Output Port:http://127.0.0.1:2950 // comment"), kv("Output Port", "http://127.0.0.1:2950"));
        assert_eq!(parse_line("// Output Port:[x]"), None);
        assert_eq!(parse_line("Output Port:[]"), None);
    }

    #[test]
    fn output_port_names() {
        assert_eq!(trailing_name("Output Port:[7410] Strata"), "Strata");
        assert_eq!(trailing_name("Output Port:[7410] // Strata"), "Strata");
        assert_eq!(trailing_name("Output Port:[7410]"), "");
        assert_eq!(trailing_name("Output Port:7410"), "");
        assert_eq!(parse_line("Output Port:[7410] Strata"), Some(("Output Port".into(), "7410".into())));
    }

    #[test]
    fn addresses() {
        assert_eq!(to_bind_addr("http://localhost:11434/"), "127.0.0.1:11434");
        assert_eq!(to_bind_addr("0.0.0.0:11500"), "0.0.0.0:11500");
        assert_eq!(to_bind_addr("http://localhost"), "127.0.0.1:11434");
        assert_eq!(to_backend_url("2950"), "http://127.0.0.1:2950");
        assert_eq!(to_backend_url("192.168.1.5:8080/"), "http://192.168.1.5:8080");
        assert_eq!(to_backend_url("http://127.0.0.1:2950"), "http://127.0.0.1:2950");
    }

    #[test]
    fn template_round_trips() {
        let pairs: Vec<_> = TEMPLATE.lines().filter_map(parse_line).collect();
        assert_eq!(
            pairs,
            vec![
                (KEY_OLLAMA.to_string(), DEFAULT_OLLAMA.to_string()),
                (KEY_BACKEND.to_string(), DEFAULT_BACKEND.to_string()),
                (KEY_SHOW_REASONING.to_string(), "false".to_string()),
                (KEY_DEBUG_CAPTURES.to_string(), "false".to_string()),
                (KEY_DUMP_SYSTEM_PROMPT.to_string(), "false".to_string()),
            ]
        );
    }
}
