# LlaMasquerade: notes for Claude

A personal, minimal Rust (axum + reqwest) proxy that speaks the Ollama API and forwards to the user's llama.cpp router (`llama serve` on `127.0.0.1:2950`, started by `..\LocalLlama\Launchers\llamastart.bat`). Code layout and design decisions are in the **Architecture** section of `README.md`; read that rather than re-deriving them.

Keep project notes and preferences in this file, not in Claude's per-user memory folder.

## Rules

- **Stay minimal.** Translate the Ollama endpoints clients actually call; no database, web UI or model management.
- **License is GPL-3.0-or-later.** New dependencies must be GPL-compatible (MIT/Apache/BSD are fine).
- **Default listen address stays `http://localhost:11434`.** There's no auth, so LAN access is opt-in via `proxy_settings.txt`.
- **No GUI and no launcher scripts.** The exe is the app: a console window, configured by `proxy_settings.txt` next to it. The user explicitly didn't want a `.bat`.

## Workflow

- After every change, run `cargo build --release` and confirm it succeeded.
- **Don't run the proxy to test it.** The user runs it and tries it in their apps (JetBrains, etc.) themselves, then reports back with the console output, which shows one line per request.
- Commit or push only when asked.
