# LlaMasquerade

llama.cpp in an Ollama costume: a tiny Rust proxy that speaks the Ollama API and forwards to a llama.cpp server.

```mermaid
flowchart LR
    A["🧩 Apps that only speak Ollama"]
    B["🎭 LlaMasquerade<br/>pretends to be Ollama"]
    C["🦙 llama.cpp<br/>+ your GGUF models"]

    A -- "Ollama API<br/>localhost:11434" --> B
    B -- "OpenAI API<br/>127.0.0.1:2950" --> C
```

## Why

An unnecessary amount of CLI, IDE plugins, and code tools would only support Ollama and I wasn't trying to download and use their specific `modelfile` format just to use the weights I already had installed.
This lets any plugin that asks for Ollama to use models served by llama.cpp's `llama serve` (including router mode with many GGUFs) without installing Ollama or converting models. It listens on Ollama's port, 11434, so those apps find it automatically.

## Features

- **Model discovery:** `/api/tags`, `/api/show` and `/api/ps` list the llama.cpp router's models. The reported context length is the router's `--ctx-size` for that model.
- **Chat:** `/api/chat`, streaming or not, with tool calls, images (vision models) and thinking/reasoning output.
- **Generate:** `/api/generate` uses the model's chat template (like Ollama). With `raw: true` it does plain text completion.
- **Fill-in-the-middle:** `/api/generate` with a `suffix` goes to llama.cpp's `/infill`. This only works with FIM-trained models (Qwen2.5-Coder, Seed-Coder and similar).
- **OpenAI passthrough:** anything under `/v1/` goes to llama.cpp untouched.
- **Codex Desktop compatibility:** `GET /v1/models?client_version=...` (and requests identifying as Codex) returns Codex's catalog format so local models appear in the picker; `POST /v1/responses` flattens `additional_tools`, `type: "namespace"`, and `type: "custom"` tools into flat function tools for llama.cpp and maps tool calls back on the response. Normal Ollama and OpenAI clients are unaffected.
- **Claude / Anthropic compatibility:** `POST /v1/messages` and `POST /v1/messages/count_tokens` translate Anthropic Messages requests (streaming and non-streaming, images, tool calls/results) to `/v1/chat/completions`, with Anthropic-aware `/v1/models` exposing a single `claude-sonnet-4-5` entry (`Sonnet (Local)`) that routes to whichever backend model you choose at startup (or the first model if skipped). Strips sub-agent reminders, the `Agent` tool, and desktop-only deferred tool clutter while keeping skills and environment info.
- **System prompt overrides:** drop any `Masquerade_System_<Name>.txt` files next to the exe to pick one with ↑/↓ arrow keys on startup.
- **Live reasoning & tool panel (optional):** enable `Show Reasoning:[true]` in `proxy_settings.txt` to see thinking traces and tool names below the log. Scroll either area with the mouse wheel, double-click a header to fold/unfold it, double-click anywhere else in the reasoning pane to collapse all blocks, click `[ Clear Chat ]` (or press `c`) to clear, or click `[ Return To Start ]` to stop the current proxy and go back to the startup pickers.
- **Context usage:** after each reply, how full the model's context is, e.g. `24,801 / 131,072 (18%)`. A bar at the bottom right of the panel, or a log line without it.
- **One log line per request**, so you can see exactly what a client calls.

Not supported: pulling, deleting or creating models, embeddings, and Ollama's per-request `num_ctx` / `keep_alive` (llama.cpp's own settings decide those).

## Usage

Run `LlaMasquerade.exe` (double-click it or start it from a terminal). It opens a console window:

```
Settings loaded from ...\proxy_settings.txt

Started LlaMasquerade v1.04 proxy server
Listening for Ollama requests on http://localhost:11434
Server found on http://127.0.0.1:2950 (5 models)
Press Ctrl+C to stop.

GET /api/tags -> 200 (7 ms)
  chat with Gemma4-12b-Uncensored (streaming)
POST /api/chat -> 200 (412 ms)
```

In any Ollama client, pick Ollama with the default address. Your llama.cpp models show up on their own. The llama.cpp server can be started before or after the proxy.

### Settings

On first run the proxy creates `proxy_settings.txt` next to the exe (if it can't, it says so and uses the defaults):

```
Default Ollama Address:[http://localhost:11434]
Output Port:[http://127.0.0.1:2950]
Show Reasoning:[false]
Debug Captures:[false]
Dump_SystemPrompt:[false]
```

- **Default Ollama Address:** where apps look for Ollama. Use `http://0.0.0.0:11434` to allow other devices on your network. There's no password, so only do that on a trusted network.
- **Output Port:** the llama.cpp server that answers the requests. A full URL, `host:port`, or just a port number. Add more `Output Port` lines to pick one with ↑/↓ at startup; text after the `]` is shown as its name:

  ```
  Output Port:[http://127.0.0.1:2950] llama.cpp
  Output Port:[http://127.0.0.1:7410] Strata
  ```

- **Show Reasoning:** turns the console into a full-screen panel with the log on top, reasoning and tool names below it, and a context bar. Scroll with the mouse wheel, or the arrow keys, `PgUp`/`PgDn`, `Home` and `End` for the reasoning. Hold `Shift` to select text normally. Double-click a header to toggle one block, or double-click anywhere else in the reasoning pane to collapse all. `[ Clear Chat ]` only clears the panel, not the chat in your app. `[ Return To Start ]` stops the active listener/streams, reloads `proxy_settings.txt`, and returns to the startup selection prompts.
- **Debug Captures:** saves raw `/v1/models` and `/v1/responses` traffic into `debug_captures/` next to the exe (debug builds only).
- **Dump_SystemPrompt:** when `true`, writes all original system/developer messages together (or the first readable message if there aren't any) to `Dump_System1.txt`, `Dump_System2.txt`, and so on next to the exe. Existing dumps are never overwritten, and identical consecutive prompts are skipped until the prompt changes. The original prompt is captured before any `Masquerade_System` override is applied.

Edit the values inside `[ ]` and restart the proxy. Lines starting with `//` or `#` are ignored. Delete the file to get the defaults back.

### Other backends

It's built for llama.cpp, but under the hood it mostly talks plain OpenAI API (`/v1/models` and `/v1/chat/completions`). So technically you can point `Output Port` at any local OpenAI-compatible server (LM Studio, vLLM, KoboldCpp, TabbyAPI, LocalAI, Strata, and so on), and model discovery and chat should work. A few things are llama.cpp-only though:

- **Fill-in-the-middle** uses llama.cpp's own `/infill` endpoint.
- **Accurate tokens/sec** comes from llama.cpp's `timings`. Other servers fall back to plain token counts, if they send any.
- **Context length** is read from the llama.cpp router's settings. Other servers get whatever their model list reports.
- **Extra sampler options** (`top_k`, `min_p`, `repeat_penalty`, ...) are passed through as-is. Some servers might ignore or reject them.

Cloud APIs (OpenAI, OpenRouter, ...) won't work, it's intended to be used with local models for now: the proxy doesn't send an API key.

## Build from source

Install the [Rust toolchain](https://rustup.rs), then:

```
cargo build --release      # target\release\LlaMasquerade.exe
```

## Architecture (for contributors and AI agents)

| File | Role |
|---|---|
| `src/main.rs` | Startup (settings, prompt picker, bind, llama.cpp check), routes, request logging, Ctrl+C. |
| `src/settings.rs` | `proxy_settings.txt` next to the exe: creates it with defaults, parses `Name:[value]` lines, normalizes addresses and booleans. |
| `src/handlers.rs` | One handler per Ollama endpoint, Codex-aware `/v1/models` and `/v1/responses`, Anthropic `/v1/messages`, the `/v1/*` passthrough, and Ollama response rendering. |
| `src/anthropic.rs` | Anthropic Messages compatibility: single `claude-sonnet-4-5` alias routing, `/v1/messages` request/tool/image translation, SSE event sequence, reminder trimming, and estimated `count_tokens`. |
| `src/responses.rs` | Codex Desktop compatibility: `/v1/models` catalog translation, `/v1/responses` tool flattening/restoration, and SSE event observation for the live panel. |
| `src/prompts.rs` | Discovers `Masquerade_System_*.txt` files next to the exe, runs the ↑/↓ startup picker, and replaces system/developer messages when selected. |
| `src/console.rs` | Console output: plain log lines, or the full-screen `crossterm` panel (log, foldable reasoning/tool blocks, `[ Clear Chat ]`, `[ Return To Start ]`, context bar). |
| `src/convert.rs` | Translation: Ollama request bodies to llama.cpp ones, and llama.cpp's SSE stream to a stream of `Event`s. |
| `src/icon.rs` | The 🎭 icon (gold smiling mask in front of a purple frowning one), drawn in code. Only used by `build.rs`. |
| `build.rs` | Embeds the icon in the Windows exe (needs the Windows SDK's `rc.exe`). |

Non-obvious decisions worth knowing before changing things:

- **llama.cpp is always asked to stream.** If the client didn't want a stream, `handlers::reply` collects the events into one response. This keeps one response path.
- **Ollama streams by default.** A request without `"stream"` gets NDJSON (`application/x-ndjson`), one JSON object per line.
- **Request bodies are parsed as JSON whatever the Content-Type**, because some clients don't set it.
- **`model:latest` is stripped to `model`.** Ollama clients add `:latest`, llama.cpp ids don't have it. Other tags (e.g. `:Q4_K_M`) are kept because they're part of llama.cpp ids.
- **Tool calls:** Ollama sends `arguments` as an object and has no call ids. They're converted to OpenAI's string form with generated ids, and `tool` results are matched to calls in order.
- **Stats** (`eval_count`, `eval_duration`, ...) come from llama.cpp's `timings`, so tokens/sec in clients is real.
- **`/api/show` is partly made up:** it reports a generic `llama` architecture and the capabilities `completion`, `tools` and (if the model takes images) `vision`. The digest in `/api/tags` is a stable hash of the name, not a real sha256.
- **`/api/version` reports `0.13.0`.** Bump `OLLAMA_VERSION` in `handlers.rs` if a client complains that Ollama is too old.
- **`localhost` in the settings binds to 127.0.0.1**, not IPv6 `::1`, because many apps connect to 127.0.0.1 specifically.
- **The panel redraws the whole screen from its state**, at most 30 times a second and on its own thread. Rows are never tracked across redraws, so clicks can't land on stale positions, and streaming doesn't wait for the terminal. While it's open, print with `console::log_line`: a bare `println!` would garble it.
- **The context bar is prompt plus reply of the latest request**, from `usage` or `timings` (`cache_n` included). `/v1/*` passthrough requests are forwarded unread, so they don't update it or show reasoning; `/v1/responses` does.
- **Anthropic `/v1/models` exposes a single `claude-sonnet-4-5` entry (`anthropic_family_tier: "sonnet"`, `is_family_default: true`).** Claude Desktop rejects models without `anthropic_family_tier` during discovery and silently filters out `id`s containing competitor names (`qwen`, `gemma`, `gpt`, etc.), even with a `claude-` prefix and after passing the `max_tokens: 1` probe. Keeping one `claude-sonnet-4-5` alias controlled by the startup picker (and echoing that requested ID back in `/v1/messages` responses) avoids per-model aliasing clutter.
- **`[ Return To Start ]` aborts the `axum::serve` task immediately** instead of graceful shutdown, so open SSE streams don't block returning to the startup pickers or keep the port bound.
- **The version shown in the app comes from `Cargo.toml`:** `1.4.0` is shown as `v1.04`. Bump it before tagging a release.
- **It's a plain console app, no GUI.** Double-clicking the exe opens a console; on a startup error it waits for Enter so the message can be read. Ctrl+C exits immediately (no waiting for open streams).
- **An empty `/api/generate` prompt** is Ollama's "load the model" request; it returns `done_reason: "load"` right away without contacting llama.cpp.

Reference: [stevelittlefish/llm_proxy](https://github.com/stevelittlefish/llm_proxy) (Go) was used as a reference for the API translation.

## Notes

- Not affiliated with Ollama or llama.cpp.

## License

Licensed under the [GNU GPL v3.0](LICENSE) or later.
