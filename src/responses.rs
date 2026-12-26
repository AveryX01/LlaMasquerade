//! Translates Codex Desktop's Responses-Lite `/v1/responses` payloads into the
//! standard flat-tool `/v1/responses` format that `llama.cpp` accepts.

use std::collections::HashMap;

use serde_json::{Value, json};

/// Original tool metadata so responses can be mapped back to what Codex expects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolMeta {
    pub namespace: Option<String>,
    pub name: String,
    pub is_custom: bool,
}

/// Flattens `additional_tools` (and any `type: "namespace"` / `type: "custom"`
/// tools) into top-level flat `type: "function"` tools.
pub fn rewrite_request(req: &Value) -> (Value, HashMap<String, ToolMeta>) {
    let mut out = req.clone();
    let mut map: HashMap<String, ToolMeta> = HashMap::new();
    let mut flat_tools: Vec<Value> = Vec::new();

    // Flatten any existing top-level tools first.
    if let Some(tools) = out.get("tools").and_then(Value::as_array).cloned() {
        for tool in tools {
            flatten_tool(&tool, None, &mut flat_tools, &mut map);
        }
    }

    // Pull `additional_tools` out of `input[]`, and keep normal items.
    if let Some(input) = out.get("input").and_then(Value::as_array).cloned() {
        let mut new_input = Vec::with_capacity(input.len());
        for item in input {
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            match item_type {
                "additional_tools" => {
                    if let Some(tools) = item.get("tools").and_then(Value::as_array) {
                        for tool in tools {
                            flatten_tool(tool, None, &mut flat_tools, &mut map);
                        }
                    }
                }
                "custom_tool_call" => {
                    let mut fc = item.clone();
                    fc["type"] = "function_call".into();
                    let raw = fc.get("input").and_then(Value::as_str).unwrap_or("");
                    fc["arguments"] = json!({ "input": raw }).to_string().into();
                    if let Some(obj) = fc.as_object_mut() {
                        obj.remove("input");
                    }
                    new_input.push(fc);
                }
                "custom_tool_call_output" => {
                    let mut fco = item.clone();
                    fco["type"] = "function_call_output".into();
                    new_input.push(fco);
                }
                _ => new_input.push(item),
            }
        }
        out["input"] = Value::Array(new_input);
    }

    if !flat_tools.is_empty() {
        out["tools"] = Value::Array(flat_tools);
    }

    (out, map)
}

fn flatten_tool(
    tool: &Value,
    namespace: Option<&str>,
    out_tools: &mut Vec<Value>,
    map: &mut HashMap<String, ToolMeta>,
) {
    match tool.get("type").and_then(Value::as_str).unwrap_or("") {
        "namespace" => {
            let ns = tool.get("name").and_then(Value::as_str).unwrap_or("");
            let ns_opt = (!ns.is_empty()).then_some(ns);
            if let Some(inner) = tool.get("tools").and_then(Value::as_array) {
                for t in inner {
                    flatten_tool(t, ns_opt, out_tools, map);
                }
            }
        }
        "function" => {
            let Some(name) = tool.get("name").and_then(Value::as_str) else {
                return;
            };
            let flat_name = make_flat_name(namespace, name);
            let mut f = json!({
                "type": "function",
                "name": flat_name,
                "description": tool.get("description").and_then(Value::as_str).unwrap_or(""),
                "parameters": tool.get("parameters").cloned().unwrap_or_else(|| json!({
                    "type": "object",
                    "properties": {}
                })),
                "strict": false,
            });
            if let Some(desc) = tool.get("description").and_then(Value::as_str) {
                f["description"] = desc.into();
            }
            map.insert(
                flat_name,
                ToolMeta {
                    namespace: namespace.map(String::from),
                    name: name.to_string(),
                    is_custom: false,
                },
            );
            out_tools.push(f);
        }
        "custom" => {
            let Some(name) = tool.get("name").and_then(Value::as_str) else {
                return;
            };
            let flat_name = make_flat_name(namespace, name);
            let desc = tool.get("description").and_then(Value::as_str).unwrap_or("");
            let f = json!({
                "type": "function",
                "name": flat_name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "description": "Raw text input for this tool."
                        }
                    },
                    "required": ["input"],
                    "additionalProperties": false
                },
                "strict": false,
            });
            map.insert(
                flat_name,
                ToolMeta {
                    namespace: namespace.map(String::from),
                    name: name.to_string(),
                    is_custom: true,
                },
            );
            out_tools.push(f);
        }
        _ => {
            // Skip unsupported hosted tool types so llama.cpp doesn't reject the whole request.
        }
    }
}

fn make_flat_name(namespace: Option<&str>, name: &str) -> String {
    match namespace {
        Some(ns) if !ns.is_empty() => format!("{ns}__{name}"),
        _ => name.to_string(),
    }
}

/// Restores original `{ namespace, name }` on any `function_call` item inside
/// a Responses API JSON payload or SSE event object.
pub fn rewrite_response_value(v: &mut Value, map: &HashMap<String, ToolMeta>) {
    if map.is_empty() {
        return;
    }
    if let Some(item) = v.get_mut("item") {
        restore_item(item, map);
    }
    if let Some(output) = v.get_mut("output").and_then(Value::as_array_mut) {
        for item in output {
            restore_item(item, map);
        }
    }
    if let Some(response) = v.get_mut("response") {
        rewrite_response_value(response, map);
    }
}

fn restore_item(item: &mut Value, map: &HashMap<String, ToolMeta>) {
    if item.get("type").and_then(Value::as_str) != Some("function_call") {
        return;
    }
    let Some(flat_name) = item.get("name").and_then(Value::as_str).map(String::from) else {
        return;
    };
    let Some(meta) = map.get(&flat_name) else {
        return;
    };
    item["name"] = meta.name.clone().into();
    if let Some(ns) = &meta.namespace {
        item["namespace"] = ns.clone().into();
    }
    if meta.is_custom {
        item["type"] = "custom_tool_call".into();
        let raw_input = item
            .get("arguments")
            .and_then(Value::as_str)
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .and_then(|v| v.get("input").and_then(Value::as_str).map(String::from))
            .or_else(|| item.get("arguments").and_then(Value::as_str).map(String::from))
            .unwrap_or_default();
        item["input"] = raw_input.into();
        if let Some(obj) = item.as_object_mut() {
            obj.remove("arguments");
        }
    }
}

/// Rewrites `data: {...}` lines in an SSE chunk when they contain tool calls.
pub fn rewrite_sse_data_line(line: &str, map: &HashMap<String, ToolMeta>) -> String {
    let Some(rest) = line.strip_prefix("data:") else {
        return line.to_string();
    };
    let trimmed = rest.trim();
    if trimmed.is_empty() || trimmed == "[DONE]" {
        return line.to_string();
    }
    let Ok(mut v) = serde_json::from_str::<Value>(trimmed) else {
        return line.to_string();
    };
    let before = v.clone();
    rewrite_response_value(&mut v, map);
    if v == before {
        line.to_string()
    } else {
        format!("data: {}", serde_json::to_string(&v).unwrap_or_else(|_| trimmed.to_string()))
    }
}

/// Sends a response object's token counts to the context bar.
pub fn observe_usage(response: &Value) {
    let count = |key: &str| response["usage"][key].as_u64().unwrap_or(0);
    crate::console::set_context_used(count("input_tokens") + count("output_tokens"));
}

/// Inspects a `/v1/responses` SSE `data:` line for live reasoning deltas
/// and tool call activity, forwarding them to the console UI.
pub fn observe_sse_event(line: &str) {
    let Some(rest) = line.strip_prefix("data:") else {
        return;
    };
    let trimmed = rest.trim();
    let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
        return;
    };
    match v.get("type").and_then(Value::as_str).unwrap_or("") {
        "response.reasoning_text.delta" => {
            if let Some(delta) = v.get("delta").and_then(Value::as_str) {
                crate::console::append_reasoning(delta);
            }
        }
        "response.output_item.added" => {
            let item = &v["item"];
            match item.get("type").and_then(Value::as_str).unwrap_or("") {
                "function_call" | "custom_tool_call" => {
                    let ns = item.get("namespace").and_then(Value::as_str).unwrap_or("");
                    let name = item.get("name").and_then(Value::as_str).unwrap_or("tool");
                    let label = if ns.is_empty() {
                        name.to_string()
                    } else {
                        format!("{ns}.{name}")
                    };
                    crate::console::set_tool(&label);
                }
                _ => {}
            }
        }
        // "incomplete" is a reply cut off by its token limit
        "response.completed" | "response.incomplete" => {
            observe_usage(&v["response"]);
            crate::console::finish_turn();
        }
        _ => {}
    }
}

/// Converts `llama.cpp`'s OpenAI-style `/v1/models` list into the Codex
/// catalog schema (`{ "models": [...] }`) so the Desktop picker can show them.
pub fn codex_models_catalog(models: &[Value], context_length_of: impl Fn(&Value) -> u64) -> Value {
    let entries: Vec<Value> = models
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let id = m.get("id").and_then(Value::as_str)?;
            let ctx = context_length_of(m);
            let mut input_modalities = vec![Value::from("text")];
            if m["architecture"]["input_modalities"]
                .as_array()
                .is_some_and(|a| a.iter().any(|x| x == "image"))
            {
                input_modalities.push(Value::from("image"));
            }
            Some(json!({
                "slug": id,
                "display_name": id,
                "description": format!("Local llama.cpp model ({ctx} ctx)"),
                "default_reasoning_level": "medium",
                "supported_reasoning_levels": [
                    { "effort": "low", "description": "Low reasoning effort" },
                    { "effort": "medium", "description": "Medium reasoning effort" },
                    { "effort": "high", "description": "High reasoning effort" }
                ],
                "shell_type": "shell_command",
                "visibility": "list",
                "supported_in_api": true,
                "priority": i,
                "base_instructions": "You are a helpful coding assistant.",
                "supports_reasoning_summaries": true,
                "support_verbosity": false,
                "truncation_policy": {
                    "mode": "tokens",
                    "limit": ctx
                },
                "context_window": ctx,
                "input_modalities": input_modalities,
                "supports_parallel_tool_calls": false,
                "experimental_supported_tools": []
            }))
        })
        .collect();
    json!({ "models": entries })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flattens_additional_tools_and_restores_calls() {
        let req = json!({
            "model": "gpt-6.3-astra",
            "input": [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "functions",
                            "tools": [
                                { "type": "custom", "name": "exec", "description": "Run JS" },
                                {
                                    "type": "function",
                                    "name": "wait",
                                    "description": "Wait",
                                    "parameters": { "type": "object", "properties": { "cell_id": { "type": "string" } } }
                                }
                            ]
                        },
                        {
                            "type": "namespace",
                            "name": "clock",
                            "tools": [
                                { "type": "function", "name": "sleep", "parameters": { "type": "object" } }
                            ]
                        }
                    ]
                },
                { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "hi" }] }
            ]
        });

        let (rewritten, map) = rewrite_request(&req);
        assert_eq!(rewritten["input"].as_array().unwrap().len(), 1);
        let tools = rewritten["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 3);
        assert_eq!(tools[0]["name"], "functions__exec");
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[1]["name"], "functions__wait");
        assert_eq!(tools[2]["name"], "clock__sleep");

        let mut evt = json!({
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "name": "functions__exec",
                "arguments": "{\"input\":\"text(1)\"}"
            }
        });
        rewrite_response_value(&mut evt, &map);
        assert_eq!(evt["item"]["type"], "custom_tool_call");
        assert_eq!(evt["item"]["namespace"], "functions");
        assert_eq!(evt["item"]["name"], "exec");
        assert_eq!(evt["item"]["input"], "text(1)");
        assert!(evt["item"].get("arguments").is_none());

        let mut fn_evt = json!({
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "name": "clock__sleep",
                "arguments": "{\"duration_ms\":10}"
            }
        });
        rewrite_response_value(&mut fn_evt, &map);
        assert_eq!(fn_evt["item"]["type"], "function_call");
        assert_eq!(fn_evt["item"]["namespace"], "clock");
        assert_eq!(fn_evt["item"]["name"], "sleep");
    }
}
