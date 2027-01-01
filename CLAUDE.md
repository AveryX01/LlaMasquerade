# LlaMasquerade: notes for Claude

A personal, minimal Rust (axum + reqwest) proxy that speaks the Ollama API and forwards to the user's llama.cpp router (`llama serve` on `127.0.0.1:2950`, started by `..\LocalLlama\Launchers\llamastart.bat`). Code layout and design decisions are in the **Architecture** section of `README.md`; read that rather than re-deriving them.

Keep project notes and preferences in this file, not in Claude's per-user memory folder.

## Rules

- **Stay minimal.** Translate the Ollama endpoints clients actually call; no database, web UI or model management.
- **License is GPL-3.0-or-later.** New dependencies must be GPL-compatible (MIT/Apache/BSD are fine).
- **Default listen address stays `http://localhost:11434`.** There's no auth, so LAN access is opt-in via `proxy_settings.txt`.
- **No GUI and no launcher scripts.** The exe is the app: a console window (`crossterm` panel when `Show Reasoning` is on), configured by `proxy_settings.txt` next to it. The user explicitly didn't want a `.bat`.

## Protocol Quirks Learned (don't re-derive)

- **Claude Desktop 3P gateway discovery (`GET /v1/models?limit=1000` with `anthropic-version: 2023-06-01`):**
  - Requires Anthropic's schema (`type: "model"`, `created_at` RFC3339, `has_more`, `first_id`, `last_id`) **plus** `"anthropic_family_tier": "sonnet"` and `"is_family_default": true`, or discovery reports *"Gateway returned no usable models"* without probing `/v1/messages`.
  - After discovery, Claude sends a `max_tokens: 1` probe (`"content": "."`) to `POST /v1/messages`.
  - Claude silently hides model `id`s containing competitor names (`qwen`, `gemma`, `gpt`, etc.) from the picker even with a `claude-` prefix, `anthropic_family_tier`, and a passing HTTP 200 probe. Slashes and colons (`org/model:Q4_K_M`) do *not* cause hiding.
  - Because of this, `src/anthropic.rs` intentionally exposes **one** model (`claude-sonnet-4-5`, display name `Sonnet (Local)`) controlled by the optional startup picker in `main.rs`, and `handlers::messages` echoes back the requested `claude-*` model ID instead of the backend model ID.
- **Anthropic Messages translation (`src/anthropic.rs`):**
  - `system` can be an array of `{ "type": "text", "text": "..." }` blocks (not just a string); `prompts::request_dump_text` handles both via `content_text`.
  - `role: "tool"` messages must be emitted *before* any trailing `role: "user"` text/image message for OpenAI Chat Completions adjacency.
  - SSE responses require both `event: <type>` and `data: <json>` lines.
  - Sub-agent reminders, the `Agent` tool, and desktop-UI deferred tools are trimmed from user text only (leave assistant text untouched).
- **Interactive pickers vs. the reasoning panel:** never run `prompts::run_picker` after `console::start_panel()` (raw mode + alternate screen fight stdin/stdout). Run pickers at startup; `[ Return To Start ]` aborts the server, joins the panel thread (`console::wait_for_panel`), resets state, and loops back to startup.
- **Debug captures:** `target/debug/proxy_settings.txt` is gitignored and holds local runtime overrides (e.g., `0.0.0.0:11434` for Hyper-V VM access, multiple `Output Port` lines, `Debug Captures:[true]`). Never commit `target/`, `debug_captures/`, or `Dump_System*.txt`.

## Workflow

- Iterate in debug builds (`cargo build`) while testing; run `cargo test` and `cargo build --release` when finalizing.
- **Don't run the proxy to test it.** The user runs it and tries it in their apps (JetBrains, Codex Desktop, Claude Desktop in VM, etc.) themselves, then reports back with the console output or `debug_captures/`.
- Commit or push only when asked.
- PowerShell 5.1 shell: avoid `&&`/`||` and POSIX utilities (`grep`/`head`/`tail`/`rm -rf`).
