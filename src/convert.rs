//! Translation between Ollama's JSON and llama.cpp's.
//!
//! Requests: Ollama `/api/chat` and `/api/generate` bodies become llama.cpp
//! `/v1/chat/completions`, `/v1/completions` or `/infill` bodies. We always ask
//! llama.cpp to stream, and the handlers re-assemble if the client didn't want
//! a stream, so there is only one response path.
//!
//! Responses: llama.cpp's SSE (`data: {...}` lines) is turned into a stream of
//! [`Event`]s that the handlers render as Ollama NDJSON.

use std::collections::{BTreeMap, VecDeque};

use futures_util::{Stream, StreamExt};
use serde_json::{Map, Value, json};

/// Which llama.cpp endpoint a response stream comes from.
#[derive(Clone, Copy)]
pub enum Kind {
    /// `/v1/chat/completions`
    Chat,
    /// `/v1/completions`
    Completion,
    /// `/infill` (llama.cpp's native fill-in-the-middle endpoint)
    Infill,
}

pub enum Event {
    Text(String),
    Thinking(String),
    ToolCalls(Vec<Value>),
    Done(Stats),
}

/// Numbers for Ollama's final `done: true` message. Durations are nanoseconds.
#[derive(Default)]
pub struct Stats {
    pub reason: String,
    pub prompt_tokens: u64,
    pub prompt_ns: u64,
    pub eval_tokens: u64,
    pub eval_ns: u64,
    /// Everything in the context after this reply, cached prompt tokens included.
    pub context_tokens: u64,
}

/// Ollama sometimes sends `name:latest`; llama.cpp ids never have that tag.
pub fn model_name(req: &Value) -> String {
    let name = req["model"].as_str().or(req["name"].as_str()).unwrap_or("");
    name.strip_suffix(":latest").unwrap_or(name).to_string()
}

// ---------------------------------------------------------------- requests

/// Ollama `/api/chat` -> llama.cpp `/v1/chat/completions`.
pub fn chat_request(req: &Value, model: &str) -> Value {
    let messages = req["messages"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let mut out = json!({
        "model": model,
        "messages": convert_messages(messages),
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(tools) = req.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty())) {
        out["tools"] = tools.clone();
    }
    apply_options(&mut out, req, "max_tokens");
    apply_format_and_think(&mut out, req);
    out
}

/// Ollama `/api/generate` (non-raw) -> a one-turn chat, so llama.cpp applies
/// the model's chat template, like Ollama does.
pub fn generate_as_chat(req: &Value, model: &str) -> Value {
    let mut messages = Vec::new();
    if let Some(system) = req["system"].as_str().filter(|s| !s.is_empty()) {
        messages.push(json!({ "role": "system", "content": system }));
    }
    let mut user = json!({ "role": "user", "content": req["prompt"] });
    if let Some(images) = req.get("images") {
        user["images"] = images.clone();
    }
    messages.push(user);

    let mut chat = req.clone();
    chat["messages"] = Value::Array(messages);
    chat_request(&chat, model)
}

/// Ollama `/api/generate` with `raw: true` -> plain text completion, no template.
pub fn completion_request(req: &Value, model: &str) -> Value {
    let mut out = json!({
        "model": model,
        "prompt": req["prompt"],
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    apply_options(&mut out, req, "max_tokens");
    out
}

/// Ollama `/api/generate` with a `suffix` -> llama.cpp `/infill` (FIM).
/// Only works with models trained for FIM (Qwen2.5-Coder, Seed-Coder, ...).
pub fn infill_request(req: &Value, model: &str) -> Value {
    let mut out = json!({
        "model": model,
        "input_prefix": req["prompt"],
        "input_suffix": req["suffix"],
        "stream": true,
    });
    apply_options(&mut out, req, "n_predict");
    out
}

/// Copies Ollama `options` that llama.cpp understands under the same meaning.
fn apply_options(out: &mut Value, req: &Value, max_tokens_key: &str) {
    let Some(opts) = req["options"].as_object() else { return };
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "typical_p",
        "seed",
        "stop",
        "repeat_penalty",
        "repeat_last_n",
        "presence_penalty",
        "frequency_penalty",
    ] {
        if let Some(v) = opts.get(key) {
            out[key] = v.clone();
        }
    }
    // Ollama uses -1 (infinite) and -2 (fill context); llama.cpp's default is fine for those.
    if let Some(n) = opts.get("num_predict").and_then(Value::as_i64).filter(|n| *n > 0) {
        out[max_tokens_key] = n.into();
    }
    // num_ctx, num_gpu, keep_alive etc. are decided by the llama.cpp server, so they're ignored.
}

fn apply_format_and_think(out: &mut Value, req: &Value) {
    match &req["format"] {
        Value::String(s) if s == "json" => out["response_format"] = json!({ "type": "json_object" }),
        schema @ Value::Object(_) => {
            out["response_format"] =
                json!({ "type": "json_schema", "json_schema": { "name": "schema", "schema": schema } })
        }
        _ => {}
    }
    match &req["think"] {
        Value::Bool(false) => out["chat_template_kwargs"] = json!({ "enable_thinking": false }),
        // gpt-oss style levels: "low" / "medium" / "high"
        Value::String(level) => out["reasoning_effort"] = level.clone().into(),
        _ => {}
    }
}

/// Ollama messages -> OpenAI messages:
/// - `images` (bare base64) become `image_url` content parts
/// - tool call `arguments` objects become JSON strings, and get ids
/// - `tool` results get the matching `tool_call_id`, assigned in order
fn convert_messages(messages: &[Value]) -> Vec<Value> {
    let mut pending_ids: VecDeque<String> = VecDeque::new();
    let mut out = Vec::with_capacity(messages.len());

    for (mi, msg) in messages.iter().enumerate() {
        let role = msg["role"].as_str().unwrap_or("user");
        let text = msg["content"].as_str().unwrap_or("");
        let mut o = json!({ "role": role });

        let images: Vec<&str> = msg["images"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if images.is_empty() {
            o["content"] = text.into();
        } else {
            let mut parts = Vec::new();
            if !text.is_empty() {
                parts.push(json!({ "type": "text", "text": text }));
            }
            for img in images {
                parts.push(json!({ "type": "image_url", "image_url": { "url": data_url(img) } }));
            }
            o["content"] = parts.into();
        }

        match role {
            "assistant" => {
                pending_ids.clear();
                let calls = msg["tool_calls"].as_array().map(Vec::as_slice).unwrap_or(&[]);
                let mut converted = Vec::new();
                for (ci, call) in calls.iter().enumerate() {
                    let id = call["id"]
                        .as_str()
                        .map(String::from)
                        .unwrap_or_else(|| format!("call_{mi}_{ci}"));
                    let args = match &call["function"]["arguments"] {
                        Value::String(s) => s.clone(),
                        Value::Null => "{}".to_string(),
                        v => v.to_string(),
                    };
                    converted.push(json!({
                        "id": id,
                        "type": "function",
                        "function": { "name": call["function"]["name"], "arguments": args },
                    }));
                    pending_ids.push_back(id);
                }
                if !converted.is_empty() {
                    o["tool_calls"] = converted.into();
                }
            }
            "tool" => {
                let id = msg["tool_call_id"].as_str().map(String::from).or_else(|| pending_ids.pop_front());
                if let Some(id) = id {
                    o["tool_call_id"] = id.into();
                }
            }
            _ => pending_ids.clear(),
        }
        out.push(o);
    }
    out
}

/// Ollama sends bare base64; OpenAI wants a data URL. Guess the type from the magic bytes.
fn data_url(b64: &str) -> String {
    if b64.starts_with("data:") {
        return b64.to_string();
    }
    let mime = if b64.starts_with("/9j/") {
        "image/jpeg"
    } else if b64.starts_with("R0lG") {
        "image/gif"
    } else if b64.starts_with("UklGR") {
        "image/webp"
    } else {
        "image/png"
    };
    format!("data:{mime};base64,{b64}")
}

// ---------------------------------------------------------------- responses

/// Reads llama.cpp's SSE stream and yields [`Event`]s, always ending with `Done`.
pub fn events(resp: reqwest::Response, kind: Kind) -> impl Stream<Item = Event> + Send + 'static {
    async_stream::stream! {
        let mut body = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        let mut stats = Stats { reason: "stop".into(), ..Default::default() };
        // index -> (id, name, arguments so far)
        let mut tools: BTreeMap<u64, (String, String, String)> = BTreeMap::new();
        let mut text_chunks = 0u64;

        'read: while let Some(chunk) = body.next().await {
            let Ok(chunk) = chunk else { break };
            buf.extend_from_slice(&chunk);

            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let raw: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&raw);
                let Some(data) = line.trim().strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    break 'read;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else { continue };

                read_stats(&v, &mut stats);

                match kind {
                    Kind::Chat => {
                        let choice = &v["choices"][0];
                        let delta = &choice["delta"];
                        if let Some(s) = non_empty(&delta["reasoning_content"]) {
                            yield Event::Thinking(s);
                        }
                        if let Some(s) = non_empty(&delta["content"]) {
                            text_chunks += 1;
                            yield Event::Text(s);
                        }
                        for call in delta["tool_calls"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
                            let entry = tools.entry(call["index"].as_u64().unwrap_or(0)).or_default();
                            if let Some(id) = non_empty(&call["id"]) { entry.0 = id; }
                            if let Some(name) = non_empty(&call["function"]["name"]) { entry.1 = name; }
                            if let Some(args) = call["function"]["arguments"].as_str() { entry.2.push_str(args); }
                        }
                        if let Some(r) = choice["finish_reason"].as_str() {
                            stats.reason = done_reason(r);
                        }
                    }
                    Kind::Completion => {
                        let choice = &v["choices"][0];
                        if let Some(s) = non_empty(&choice["text"]) {
                            text_chunks += 1;
                            yield Event::Text(s);
                        }
                        if let Some(r) = choice["finish_reason"].as_str() {
                            stats.reason = done_reason(r);
                        }
                    }
                    Kind::Infill => {
                        if let Some(s) = non_empty(&v["content"]) {
                            text_chunks += 1;
                            yield Event::Text(s);
                        }
                        if v["stop"] == true {
                            stats.reason = if v["stop_type"] == "limit" { "length".into() } else { "stop".into() };
                        }
                    }
                }
            }
        }

        if !tools.is_empty() {
            let calls = tools
                .into_values()
                .map(|(id, name, args)| {
                    // Ollama sends arguments as an object, not a string.
                    let args = serde_json::from_str::<Value>(&args).unwrap_or(Value::Object(Map::new()));
                    json!({ "id": id, "function": { "name": name, "arguments": args } })
                })
                .collect();
            yield Event::ToolCalls(calls);
        }
        if stats.eval_tokens == 0 {
            stats.eval_tokens = text_chunks;
        }
        yield Event::Done(stats);
    }
}

/// llama.cpp puts real timings in `timings`; OpenAI-style `usage` is the fallback.
fn read_stats(v: &Value, stats: &mut Stats) {
    let t = &v["timings"];
    if t.is_object() {
        let ns = |ms: &Value| (ms.as_f64().unwrap_or(0.0) * 1_000_000.0) as u64;
        stats.prompt_tokens = t["prompt_n"].as_u64().unwrap_or(stats.prompt_tokens);
        stats.prompt_ns = ns(&t["prompt_ms"]);
        stats.eval_tokens = t["predicted_n"].as_u64().unwrap_or(stats.eval_tokens);
        stats.eval_ns = ns(&t["predicted_ms"]);
        // `prompt_n` leaves out the part of the prompt that was already cached.
        stats.context_tokens = t["cache_n"].as_u64().unwrap_or(0) + stats.prompt_tokens + stats.eval_tokens;
    }
    let u = &v["usage"];
    if u.is_object() {
        if stats.prompt_tokens == 0 {
            stats.prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(0);
        }
        if stats.eval_tokens == 0 {
            stats.eval_tokens = u["completion_tokens"].as_u64().unwrap_or(0);
        }
        if let (Some(p), Some(c)) = (u["prompt_tokens"].as_u64(), u["completion_tokens"].as_u64()) {
            stats.context_tokens = p + c;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_counts_cached_prompt_tokens() {
        let timings = json!({ "timings": { "cache_n": 900, "prompt_n": 100, "predicted_n": 50 } });
        let usage = json!({ "usage": { "prompt_tokens": 1000, "completion_tokens": 50 } });
        for chunks in [vec![&timings], vec![&usage], vec![&usage, &timings], vec![&timings, &usage]] {
            let mut stats = Stats::default();
            chunks.iter().for_each(|c| read_stats(c, &mut stats));
            assert_eq!(stats.context_tokens, 1050);
        }
    }
}

fn done_reason(openai: &str) -> String {
    match openai {
        "length" => "length".into(),
        _ => "stop".into(), // "stop", "tool_calls", ...
    }
}

fn non_empty(v: &Value) -> Option<String> {
    v.as_str().filter(|s| !s.is_empty()).map(String::from)
}
