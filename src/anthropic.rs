//! Anthropic Messages API compatibility for local OpenAI-compatible backends.
//!
//! Requests are translated to `/v1/chat/completions`; responses are rendered
//! as either one Anthropic message or the corresponding SSE event sequence.

use std::sync::atomic::{AtomicU64, Ordering};

use futures_util::{Stream, StreamExt};
use serde_json::{Value, json};

use crate::convert::{self, Event, Kind, Stats};
use crate::console;

/// A stable name for clients which only offer Claude-branded models.
pub const MODEL_ALIAS: &str = "claude-sonnet-4-5";

static NEXT_MESSAGE_ID: AtomicU64 = AtomicU64::new(1);

pub fn is_anthropic_model(model: &str) -> bool {
    model.starts_with("claude-")
}

/// Maps Claude-style requests (`claude-sonnet-4-5`, any `claude-*`, or empty)
/// to the pinned model when set, otherwise a model known by the backend.
pub fn resolve_model(requested: &str, models: &[Value], pinned: Option<&str>) -> String {
    let requested = requested.strip_suffix(":latest").unwrap_or(requested);
    if models.iter().any(|m| m["id"].as_str() == Some(requested)) {
        return requested.to_string();
    }
    if is_anthropic_model(requested) || requested.is_empty() || models.len() == 1 {
        if let Some(pinned) = pinned.filter(|s| !s.is_empty()) {
            if models.is_empty() || models.iter().any(|m| m["id"].as_str() == Some(pinned)) {
                return pinned.to_string();
            }
        }
        if let Some(id) = models.first().and_then(|m| m["id"].as_str()) {
            return id.to_string();
        }
    }
    if let Some(stripped) = requested.strip_prefix("claude-") {
        if let Some(id) = models
            .iter()
            .filter_map(|m| m["id"].as_str())
            .find(|id| id.eq_ignore_ascii_case(stripped))
        {
            return id.to_string();
        }
    }
    requested.to_string()
}

/// Exposes a single `claude-sonnet-4-5` entry using Anthropic's `/v1/models`
/// schema so Claude Desktop never hides local models by family name.
/// Which real backend model answers it is controlled by the proxy.
pub fn models_catalog(models: &[Value], pinned: Option<&str>) -> Value {
    let active = pinned
        .filter(|s| !s.is_empty())
        .and_then(|name| models.iter().find(|m| m["id"].as_str() == Some(name)))
        .or_else(|| models.first());

    let created_secs = active.and_then(|m| m["created"].as_u64()).unwrap_or(0);
    let created_at = humantime::format_rfc3339_seconds(
        std::time::UNIX_EPOCH + std::time::Duration::from_secs(created_secs),
    )
    .to_string();

    let mut entry = json!({
        "type": "model",
        "id": MODEL_ALIAS,
        "display_name": "Sonnet (Local)",
        "created_at": created_at,
        "anthropic_family_tier": "sonnet",
        "is_family_default": true,
    });
    if let Some(ctx) = active.and_then(|m| {
        m["context_length"]
            .as_u64()
            .or_else(|| m["meta"]["n_ctx"].as_u64())
    }) {
        entry["context_length"] = ctx.into();
    }

    json!({
        "data": [entry],
        "has_more": false,
        "first_id": MODEL_ALIAS,
        "last_id": MODEL_ALIAS,
    })
}

/// Converts an Anthropic Messages request to a streaming chat completion.
pub fn rewrite_request(req: &Value, model: &str) -> Value {
    let mut messages = Vec::new();
    if let Some(system) = system_text(&req["system"]) {
        messages.push(json!({ "role": "system", "content": system }));
    }
    if let Some(input) = req["messages"].as_array() {
        for (index, message) in input.iter().enumerate() {
            convert_message(message, index, &mut messages);
        }
    }

    let mut out = json!({
        "model": model,
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(max_tokens) = req["max_tokens"].as_u64().filter(|n| *n > 0) {
        out["max_tokens"] = max_tokens.into();
    }
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "repeat_penalty",
    ] {
        if let Some(value) = req.get(key) {
            out[key] = value.clone();
        }
    }
    if let Some(stop) = req["stop_sequences"].as_array().filter(|a| !a.is_empty()) {
        out["stop"] = Value::Array(stop.clone());
    }
    if let Some(tools) = req["tools"].as_array().filter(|a| !a.is_empty()) {
        out["tools"] = Value::Array(convert_tools(tools));
    }
    if let Some(choice) = req.get("tool_choice") {
        match choice {
            Value::String(name) if name == "auto" => out["tool_choice"] = "auto".into(),
            Value::String(name) if name == "any" => out["tool_choice"] = "required".into(),
            Value::String(name) if name == "none" => out["tool_choice"] = "none".into(),
            Value::Object(_) => match choice["type"].as_str().unwrap_or("") {
                "auto" => out["tool_choice"] = "auto".into(),
                "any" => out["tool_choice"] = "required".into(),
                "none" => out["tool_choice"] = "none".into(),
                _ => {
                    if let Some(name) = choice["name"].as_str() {
                        out["tool_choice"] = json!({
                            "type": "function",
                            "function": { "name": name }
                        });
                    }
                }
            },
            _ => {}
        }
    }
    out
}

fn system_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) if !text.is_empty() => Some(text.clone()),
        Value::Array(blocks) => {
            let text = blocks
                .iter()
                .filter_map(|block| {
                    block
                        .get("text")
                        .and_then(Value::as_str)
                        .or_else(|| block.get("content").and_then(Value::as_str))
                })
                .collect::<Vec<_>>()
                .join("\n");
            (!text.is_empty()).then_some(text)
        }
        _ => None,
    }
}

fn convert_message(message: &Value, index: usize, out: &mut Vec<Value>) {
    let role = message["role"].as_str().unwrap_or("user");
    if matches!(role, "system" | "developer") {
        if let Some(text) = system_text(&message["content"]) {
            out.push(json!({ "role": "system", "content": text }));
        }
        return;
    }

    match &message["content"] {
        Value::String(text) => {
            let cleaned = if role == "user" { trim_claude_reminders(text) } else { text.clone() };
            out.push(json!({ "role": role, "content": cleaned }));
        }
        Value::Array(blocks) if role == "assistant" => convert_assistant_blocks(blocks, index, out),
        Value::Array(blocks) => convert_user_blocks(blocks, index, out),
        _ => out.push(json!({ "role": role, "content": "" })),
    }
}

fn convert_assistant_blocks(blocks: &[Value], index: usize, out: &mut Vec<Value>) {
    let mut parts = Vec::new();
    let mut calls = Vec::new();
    for (block_index, block) in blocks.iter().enumerate() {
        match block["type"].as_str().unwrap_or("") {
            "text" => {
                if let Some(text) = block["text"].as_str() {
                    parts.push(json!({ "type": "text", "text": text }));
                }
            }
            "tool_use" => {
                let id = block["id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| format!("call_{index}_{block_index}"));
                let arguments = match &block["input"] {
                    Value::String(arguments) => arguments.clone(),
                    Value::Null => "{}".to_string(),
                    value => value.to_string(),
                };
                calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": block["name"].as_str().unwrap_or(""),
                        "arguments": arguments,
                    }
                }));
            }
            _ => {
                if let Some(text) = block["text"].as_str() {
                    parts.push(json!({ "type": "text", "text": text }));
                }
            }
        }
    }
    let mut converted = json!({ "role": "assistant" });
    converted["content"] = collapse_parts(parts);
    if !calls.is_empty() {
        converted["tool_calls"] = calls.into();
    }
    out.push(converted);
}

fn convert_user_blocks(blocks: &[Value], index: usize, out: &mut Vec<Value>) {
    let mut parts = Vec::new();
    let mut results = Vec::new();
    for (block_index, block) in blocks.iter().enumerate() {
        match block["type"].as_str().unwrap_or("") {
            "text" => {
                if let Some(text) = block["text"].as_str() {
                    let cleaned = trim_claude_reminders(text);
                    if !cleaned.is_empty() {
                        parts.push(json!({ "type": "text", "text": cleaned }));
                    }
                }
            }
            "image" => {
                if let Some(part) = image_part(block) {
                    parts.push(part);
                }
            }
            "tool_result" => {
                let id = block["tool_use_id"]
                    .as_str()
                    .or_else(|| block["id"].as_str())
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| format!("call_{index}_{block_index}"));
                results.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": content_text(&block["content"]),
                }));
            }
            _ => {
                if let Some(text) = block["text"].as_str() {
                    parts.push(json!({ "type": "text", "text": text }));
                }
            }
        }
    }

    // OpenAI Chat Completions requires `role: "tool"` messages immediately
    // after the assistant's `tool_calls` message, so results must come first.
    out.extend(results);
    // Only emit a user turn when there is user content, or when there were no tool results.
    if !parts.is_empty() || out.last().is_none_or(|m| m["role"] != "tool") {
        out.push(json!({ "role": "user", "content": collapse_parts(parts) }));
    }
}

/// Collapses text-only content blocks into a plain string so strict chat templates stay happy.
fn collapse_parts(parts: Vec<Value>) -> Value {
    if parts.is_empty() {
        return "".into();
    }
    if parts.iter().all(|p| p["type"] == "text") {
        let joined = parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n");
        Value::String(joined)
    } else {
        Value::Array(parts)
    }
}

fn content_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|block| block["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn image_part(block: &Value) -> Option<Value> {
    let source = &block["source"];
    let url = match source["type"].as_str().unwrap_or("") {
        "base64" => {
            let data = source["data"].as_str()?;
            let media_type = source["media_type"].as_str().unwrap_or("image/png");
            data_url(data, media_type)
        }
        "url" => source["url"].as_str()?.to_string(),
        _ if source["data"].as_str().is_some() => {
            let data = source["data"].as_str()?;
            let media_type = source["media_type"].as_str().unwrap_or("image/png");
            data_url(data, media_type)
        }
        _ => return None,
    };
    Some(json!({ "type": "image_url", "image_url": { "url": url } }))
}

fn data_url(data: &str, media_type: &str) -> String {
    if data.starts_with("data:") {
        data.to_string()
    } else {
        format!("data:{media_type};base64,{data}")
    }
}

/// Strips sub-agent boilerplate and condenses desktop-UI deferred tools from
/// Claude `<system-reminder>` blocks while keeping skills, environment, and date.
fn trim_claude_reminders(text: &str) -> String {
    if !text.contains("<system-reminder>") {
        return text.to_string();
    }
    const OPEN: &str = "<system-reminder>";
    const CLOSE: &str = "</system-reminder>";

    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(OPEN) {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + OPEN.len()..];
        let Some(end) = after_open.find(CLOSE) else {
            // Unclosed tag: keep as-is and stop.
            out.push_str(&rest[start..]);
            return out.trim().to_string();
        };
        let body = after_open[..end].trim();
        if let Some(kept) = filter_reminder_body(body) {
            out.push_str(OPEN);
            out.push('\n');
            out.push_str(&kept);
            out.push('\n');
            out.push_str(CLOSE);
        }
        rest = &after_open[end + CLOSE.len()..];
    }
    out.push_str(rest);
    out.trim().to_string()
}

fn filter_reminder_body(body: &str) -> Option<String> {
    if body.starts_with("Available agent types for the Agent tool:") {
        return None;
    }
    if body.starts_with("Attribution for git commits") {
        return None;
    }
    if body.starts_with("# MCP Server Instructions") {
        return Some(
            "# MCP Server Instructions\nUse list_plugins for plugins, list_skills for enabled skills, and claude-artifacts for standalone web-page artifacts.".to_string(),
        );
    }
    if body.starts_with("The following deferred tools are now available via ToolSearch.") {
        let mut lines = body.lines();
        let header = lines.next().unwrap_or("");
        let kept: Vec<&str> = lines
            .filter(|line| {
                let t = line.trim();
                !t.is_empty()
                    && !t.starts_with("mcp__ccd_")
                    && !t.starts_with("mcp__claude-artifacts__")
                    && !t.starts_with("mcp__cowork")
                    && !t.starts_with("mcp__scheduled-tasks__")
            })
            .collect();
        if kept.is_empty() {
            return None;
        }
        let mut s = String::from(header);
        for line in kept {
            s.push('\n');
            s.push_str(line);
        }
        return Some(s);
    }
    Some(body.to_string())
}

fn convert_tools(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .filter_map(|tool| {
            let name = tool["name"].as_str()?;
            // Drop the sub-agent launcher so local models don't try to spawn agents.
            if name == "Agent" {
                return None;
            }
            let parameters = if tool["input_schema"].is_object() {
                tool["input_schema"].clone()
            } else if tool["parameters"].is_object() {
                tool["parameters"].clone()
            } else {
                json!({ "type": "object", "properties": {} })
            };
            Some(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool["description"].as_str().unwrap_or(""),
                    "parameters": parameters,
                }
            }))
        })
        .collect()
}

/// Accumulates a non-streaming Anthropic response.
#[derive(Default)]
pub struct Message {
    text: String,
    tool_calls: Vec<Value>,
    stats: Stats,
}

impl Message {
    pub fn push(&mut self, event: Event) {
        match event {
            Event::Text(text) => self.text.push_str(&text),
            Event::Thinking(text) => console::append_reasoning(&text),
            Event::ToolCalls(calls) => {
                for call in &calls {
                    if let Some(name) = call["function"]["name"].as_str() {
                        console::set_tool(name);
                    }
                }
                self.tool_calls.extend(calls);
            }
            Event::Done(stats) => self.stats = stats,
        }
    }

    pub fn response(&self, model: &str) -> Value {
        let mut content = Vec::new();
        if !self.text.is_empty() {
            content.push(json!({ "type": "text", "text": self.text }));
        }
        for (index, call) in self.tool_calls.iter().enumerate() {
            let (id, name, input) = tool_call_parts(call, index);
            content.push(json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": input,
            }));
        }
        json!({
            "id": message_id(),
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason(!self.tool_calls.is_empty(), &self.stats.reason),
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": self.stats.prompt_tokens,
                "output_tokens": self.stats.eval_tokens,
            },
        })
    }
}

/// Turns backend SSE into Anthropic's Messages SSE event sequence.
pub fn stream_events(resp: reqwest::Response, model: String) -> impl Stream<Item = Value> + Send + 'static {
    async_stream::stream! {
        let id = message_id();
        yield message_start(&id, &model);

        let mut events = std::pin::pin!(convert::events(resp, Kind::Chat));
        let mut next_block = 0usize;
        let mut text_block = None;
        let mut has_tools = false;

        while let Some(event) = events.next().await {
            match event {
                Event::Text(text) => {
                    if text_block.is_none() {
                        let index = next_block;
                        next_block += 1;
                        text_block = Some(index);
                        yield content_block_start(index, json!({ "type": "text", "text": "" }));
                    }
                    let index = text_block.unwrap();
                    yield content_block_delta(index, json!({ "type": "text_delta", "text": text }));
                }
                Event::Thinking(text) => {
                    // Keep reasoning in the local console; unsigned backend
                    // reasoning cannot be emitted as signed Anthropic thinking.
                    console::append_reasoning(&text);
                }
                Event::ToolCalls(calls) => {
                    if let Some(index) = text_block.take() {
                        yield content_block_stop(index);
                    }
                    for (index, call) in calls.iter().enumerate() {
                        has_tools = true;
                        let block_index = next_block;
                        next_block += 1;
                        let (id, name, input) = tool_call_parts(call, index);
                        console::set_tool(&name);
                        yield content_block_start(
                            block_index,
                            json!({ "type": "tool_use", "id": id, "name": name, "input": {} }),
                        );
                        let partial_json = serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
                        yield content_block_delta(
                            block_index,
                            json!({ "type": "input_json_delta", "partial_json": partial_json }),
                        );
                        yield content_block_stop(block_index);
                    }
                }
                Event::Done(done) => {
                    let stats = done;
                    if let Some(index) = text_block.take() {
                        yield content_block_stop(index);
                    }
                    let reason = stop_reason(has_tools, &stats.reason);
                    console::set_context_used(stats.context_tokens);
                    console::finish_turn();
                    yield json!({
                        "type": "message_delta",
                        "usage": { "output_tokens": stats.eval_tokens },
                        "delta": { "stop_reason": reason, "stop_sequence": Value::Null },
                    });
                    yield json!({ "type": "message_stop" });
                }
            }
        }
    }
}

fn message_id() -> String {
    format!("msg_{}", NEXT_MESSAGE_ID.fetch_add(1, Ordering::Relaxed))
}

fn message_start(id: &str, model: &str) -> Value {
    json!({
        "type": "message_start",
        "message": {
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": Value::Null,
            "stop_sequence": Value::Null,
            "usage": { "input_tokens": 0, "output_tokens": 1 },
        }
    })
}

fn content_block_start(index: usize, block: Value) -> Value {
    json!({ "type": "content_block_start", "index": index, "content_block": block })
}

fn content_block_delta(index: usize, delta: Value) -> Value {
    json!({ "type": "content_block_delta", "index": index, "delta": delta })
}

fn content_block_stop(index: usize) -> Value {
    json!({ "type": "content_block_stop", "index": index })
}

fn tool_call_parts(call: &Value, index: usize) -> (String, String, Value) {
    let id = call["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("toolu_{index}"));
    let name = call["function"]["name"].as_str().unwrap_or("tool").to_string();
    let input = match &call["function"]["arguments"] {
        Value::String(arguments) => serde_json::from_str(arguments).unwrap_or_else(|_| json!({})),
        Value::Null => json!({}),
        value => value.clone(),
    };
    (id, name, input)
}

fn stop_reason(has_tools: bool, backend_reason: &str) -> &'static str {
    if has_tools {
        "tool_use"
    } else if backend_reason == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

/// The count_tokens endpoint is only an estimate; the backend does not expose
/// a tokenizer through this proxy. It is sufficient for client preflight checks.
pub fn count_tokens(req: &Value) -> Value {
    let characters = req.to_string().chars().count() as u64;
    json!({ "input_tokens": ((characters + 3) / 4).max(1) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_system_content_images_and_tool_results() {
        let req = json!({
            "model": MODEL_ALIAS,
            "max_tokens": 256,
            "system": "Be concise",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Look at this" },
                        { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "aGVsbG8=" } }
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "tool_use", "id": "toolu_1", "name": "lookup", "input": { "q": "rust" } }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "tool_result", "tool_use_id": "toolu_1", "content": "found it" }
                    ]
                }
            ],
            "tools": [
                { "name": "lookup", "description": "Look up", "input_schema": { "type": "object", "properties": { "q": { "type": "string" } } } }
            ],
            "stop_sequences": ["DONE"]
        });
        let rewritten = rewrite_request(&req, "qwen4-35b-a3b-ud-q4_k_m");
        assert_eq!(rewritten["model"], "qwen4-35b-a3b-ud-q4_k_m");
        assert_eq!(rewritten["max_tokens"], 256);
        assert_eq!(rewritten["messages"][0]["role"], "system");
        assert_eq!(rewritten["messages"][1]["content"][1]["type"], "image_url");
        assert_eq!(rewritten["messages"][1]["content"][1]["image_url"]["url"], "data:image/png;base64,aGVsbG8=");
        assert_eq!(rewritten["messages"][2]["tool_calls"][0]["function"]["arguments"], "{\"q\":\"rust\"}");
        assert_eq!(rewritten["messages"][3]["role"], "tool");
        assert_eq!(rewritten["messages"][3]["tool_call_id"], "toolu_1");
        assert_eq!(rewritten["messages"][3]["content"], "found it");
        assert_eq!(rewritten["tools"][0]["type"], "function");
        assert_eq!(rewritten["tools"][0]["function"]["name"], "lookup");
        assert_eq!(rewritten["tools"][0]["function"]["parameters"]["properties"]["q"]["type"], "string");
        assert_eq!(rewritten["stop"], json!(["DONE"]));
    }

    #[test]
    fn handles_object_tool_choice_and_mixed_tool_result_order() {
        let req = json!({
            "model": MODEL_ALIAS,
            "tool_choice": { "type": "any" },
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        { "type": "text", "text": "Checking." },
                        { "type": "tool_use", "id": "t1", "name": "lookup", "input": {} }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Now summarize." },
                        { "type": "tool_result", "tool_use_id": "t1", "content": "result body" }
                    ]
                }
            ]
        });
        let rewritten = rewrite_request(&req, "local");
        assert_eq!(rewritten["tool_choice"], "required");
        assert_eq!(rewritten["messages"][0]["content"], "Checking.");
        assert_eq!(rewritten["messages"][1]["role"], "tool");
        assert_eq!(rewritten["messages"][1]["tool_call_id"], "t1");
        assert_eq!(rewritten["messages"][2]["role"], "user");
        assert_eq!(rewritten["messages"][2]["content"], "Now summarize.");

        let auto_req = json!({ "model": MODEL_ALIAS, "tool_choice": { "type": "auto" }, "messages": [] });
        assert_eq!(rewrite_request(&auto_req, "local")["tool_choice"], "auto");

        let named_req = json!({ "model": MODEL_ALIAS, "tool_choice": { "type": "tool", "name": "lookup" }, "messages": [] });
        assert_eq!(
            rewrite_request(&named_req, "local")["tool_choice"],
            json!({ "type": "function", "function": { "name": "lookup" } })
        );
    }

    #[test]
    fn renders_text_and_tool_use_response() {
        let mut message = Message::default();
        message.push(Event::Text("I'll check.".into()));
        message.push(Event::ToolCalls(vec![json!({
            "id": "call_1",
            "function": { "name": "lookup", "arguments": { "q": "rust" } }
        })]));
        message.push(Event::Done(Stats {
            reason: "stop".into(),
            prompt_tokens: 12,
            eval_tokens: 7,
            context_tokens: 19,
            ..Default::default()
        }));
        let response = message.response("local-model");
        assert_eq!(response["type"], "message");
        assert_eq!(response["content"][0]["type"], "text");
        assert_eq!(response["content"][1]["type"], "tool_use");
        assert_eq!(response["content"][1]["input"]["q"], "rust");
        assert_eq!(response["stop_reason"], "tool_use");
        assert_eq!(response["usage"]["input_tokens"], 12);
        assert_eq!(response["usage"]["output_tokens"], 7);
    }

    #[test]
    fn maps_length_and_aliases() {
        let mut message = Message::default();
        message.push(Event::Text("too long".into()));
        message.push(Event::Done(Stats { reason: "length".into(), ..Default::default() }));
        assert_eq!(message.response("local-model")["stop_reason"], "max_tokens");

        let models = vec![
            json!({ "id": "default-model", "context_length": 65536 }),
            json!({ "id": "qwen4-test", "context_length": 131072 }),
        ];
        assert_eq!(resolve_model(MODEL_ALIAS, &models, None), "default-model");
        assert_eq!(resolve_model(MODEL_ALIAS, &models, Some("qwen4-test")), "qwen4-test");
        assert_eq!(resolve_model("claude-haiku-4-5", &models, Some("qwen4-test")), "qwen4-test");
        assert_eq!(resolve_model("qwen4-test", &models, Some("default-model")), "qwen4-test");
        assert_eq!(resolve_model(MODEL_ALIAS, &models, Some("missing-model")), "default-model");

        let catalog = models_catalog(&models, Some("qwen4-test"));
        assert_eq!(catalog["has_more"], false);
        assert_eq!(catalog["first_id"], MODEL_ALIAS);
        assert_eq!(catalog["last_id"], MODEL_ALIAS);
        assert_eq!(catalog["data"].as_array().unwrap().len(), 1);
        assert_eq!(catalog["data"][0]["type"], "model");
        assert_eq!(catalog["data"][0]["id"], MODEL_ALIAS);
        assert_eq!(catalog["data"][0]["display_name"], "Sonnet (Local)");
        assert_eq!(catalog["data"][0]["anthropic_family_tier"], "sonnet");
        assert_eq!(catalog["data"][0]["is_family_default"], true);
        assert_eq!(catalog["data"][0]["context_length"], 131072);
    }

    #[test]
    fn trims_subagent_and_ui_reminder_bloat_but_keeps_skills() {
        let input = "\
<system-reminder>
# Environment
Platform: win32
</system-reminder>
<system-reminder>
Available agent types for the Agent tool:
- Explore: fast search
</system-reminder>
<system-reminder>
The following deferred tools are now available via ToolSearch.
WebSearch
mcp__ccd_sidebar__rename_section
mcp__claude-artifacts__open_artifact
mcp__terminal__run_in_terminal
</system-reminder>
<system-reminder>
The following skills are available for use with the Skill tool:
- pdf: read PDFs
</system-reminder>
hello";
        let trimmed = trim_claude_reminders(input);
        assert!(trimmed.contains("# Environment"));
        assert!(trimmed.contains("The following skills are available"));
        assert!(trimmed.contains("WebSearch"));
        assert!(trimmed.contains("mcp__terminal__run_in_terminal"));
        assert!(trimmed.contains("hello"));
        assert!(!trimmed.contains("Available agent types"));
        assert!(!trimmed.contains("mcp__ccd_sidebar__rename_section"));
        assert!(!trimmed.contains("mcp__claude-artifacts__open_artifact"));

        let tools = convert_tools(&[
            json!({ "name": "Agent", "description": "spawn subagent", "input_schema": { "type": "object" } }),
            json!({ "name": "Read", "description": "read file", "input_schema": { "type": "object" } }),
        ]);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], "Read");
    }

    #[test]
    fn counts_tokens_for_preflight() {
        let response = count_tokens(&json!({ "messages": [{ "role": "user", "content": "hello" }] }));
        assert!(response["input_tokens"].as_u64().unwrap() > 0);
    }
}
