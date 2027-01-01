//! HTTP handlers for the Ollama endpoints, plus a raw `/v1/*` passthrough.

use std::collections::hash_map::DefaultHasher;
use std::convert::Infallible;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
#[cfg(debug_assertions)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::{Stream, StreamExt};
use serde_json::{Value, json};

use crate::AppState;
use crate::anthropic;
use crate::console;
use crate::convert::{self, Event, Kind, Stats};
use crate::prompts;
use crate::responses as resp_tx;

type St = State<Arc<AppState>>;

/// Reported by `/api/version`. Some clients refuse "too old" Ollama versions,
/// so this just needs to be recent enough.
const OLLAMA_VERSION: &str = "0.13.0";

/// Reported when the server doesn't say how big a model's context is.
const DEFAULT_CONTEXT: u64 = 4096;

pub async fn root() -> &'static str {
    "Ollama is running"
}

pub async fn version() -> Json<Value> {
    Json(json!({ "version": OLLAMA_VERSION }))
}

pub async fn not_found() -> Response {
    error(StatusCode::NOT_FOUND, "not supported by LlaMasquerade")
}

// ---------------------------------------------------------------- models

/// GET /api/tags: every model the llama.cpp router knows about.
pub async fn tags(State(st): St) -> Response {
    match backend_models(&st).await {
        Ok(models) => Json(json!({ "models": models.iter().map(model_entry).collect::<Vec<_>>() })).into_response(),
        Err(e) => e,
    }
}

/// GET /api/ps: the models llama.cpp currently has loaded.
pub async fn ps(State(st): St) -> Response {
    match backend_models(&st).await {
        Ok(models) => {
            let loaded: Vec<Value> = models
                .iter()
                .filter(|m| m["status"]["value"] == "loaded")
                .map(|m| {
                    let mut e = model_entry(m);
                    e["expires_at"] = "2099-01-01T00:00:00Z".into();
                    e["size_vram"] = 0.into();
                    e["context_length"] = context_length(m).unwrap_or(DEFAULT_CONTEXT).into();
                    e
                })
                .collect();
            Json(json!({ "models": loaded })).into_response()
        }
        Err(e) => e,
    }
}

/// POST /api/show: details for one model. Clients mostly read the context
/// length and the capabilities list from this.
pub async fn show(State(st): St, body: Bytes) -> Response {
    let req = match parse(&body) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let name = convert::model_name(&req);
    let models = match backend_models(&st).await {
        Ok(m) => m,
        Err(e) => return e,
    };
    let Some(m) = models.iter().find(|m| m["id"] == name.as_str()) else {
        return error(StatusCode::NOT_FOUND, format!("model '{name}' not found"));
    };

    let mut capabilities = vec!["completion", "tools"];
    let inputs = &m["architecture"]["input_modalities"];
    if inputs.as_array().is_some_and(|a| a.iter().any(|x| x == "image")) {
        capabilities.push("vision");
    }
    let ctx = context_length(m).unwrap_or(DEFAULT_CONTEXT);
    Json(json!({
        "license": "",
        "modelfile": "",
        "parameters": "",
        "template": "",
        "details": details(),
        // We don't know the real architecture, so report a generic one;
        // clients look up "<architecture>.context_length".
        "model_info": {
            "general.architecture": "llama",
            "general.basename": name,
            "llama.context_length": ctx,
        },
        "capabilities": capabilities,
        "modified_at": created_at(m),
    }))
    .into_response()
}

async fn backend_models(st: &AppState) -> Result<Vec<Value>, Response> {
    let resp = st
        .client
        .get(format!("{}/v1/models", st.backend))
        .send()
        .await
        .map_err(|e| unreachable(&st.backend, e))?;
    let v: Value = resp.json().await.map_err(|e| error(StatusCode::BAD_GATEWAY, e))?;
    Ok(v["data"].as_array().cloned().unwrap_or_default())
}

fn model_entry(m: &Value) -> Value {
    let id = m["id"].as_str().unwrap_or("");
    json!({
        "name": id,
        "model": id,
        "modified_at": created_at(m),
        "size": 0,
        "digest": fake_digest(id),
        "details": details(),
    })
}

fn details() -> Value {
    json!({
        "parent_model": "",
        "format": "gguf",
        "family": "llama",
        "families": ["llama"],
        "parameter_size": "",
        "quantization_level": "",
    })
}

/// The context size the router actually starts the model with (`--ctx-size`),
/// falling back to what the server reports for the model.
fn context_length(m: &Value) -> Option<u64> {
    let args = m["status"]["args"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    args.iter()
        .position(|a| a == "--ctx-size" || a == "-c")
        .and_then(|i| args.get(i + 1))
        .and_then(Value::as_str)
        .and_then(|s| s.parse().ok())
        .filter(|n| *n > 0)
        .or_else(|| m["context_length"].as_u64())
        .or_else(|| m["meta"]["n_ctx"].as_u64())
}

/// Looks up the model's context size for the context bar, without holding up the request.
fn track_context_max(st: &Arc<AppState>, model: &str) {
    let (st, model) = (st.clone(), model.to_string());
    tokio::spawn(async move {
        let models = backend_models(&st).await.unwrap_or_default();
        // A one-model server answers to any name.
        let m = models.iter().find(|m| m["id"] == model.as_str()).or(models.first().filter(|_| models.len() == 1));
        console::set_context_max(m.and_then(context_length));
    });
}

fn created_at(m: &Value) -> String {
    let secs = m["created"].as_u64().unwrap_or(0);
    humantime::format_rfc3339_seconds(UNIX_EPOCH + Duration::from_secs(secs)).to_string()
}

/// Ollama clients expect a sha256-looking digest; any stable hex works.
fn fake_digest(id: &str) -> String {
    (0..4u8)
        .map(|seed| {
            let mut h = DefaultHasher::new();
            (seed, id).hash(&mut h);
            format!("{:016x}", h.finish())
        })
        .collect()
}

// ---------------------------------------------------------------- generation

#[derive(Clone, Copy)]
enum Shape {
    Chat,
    Generate,
}

/// POST /api/chat
pub async fn chat(State(st): St, body: Bytes) -> Response {
    let start = Instant::now();
    let req = match parse(&body) {
        Ok(r) => r,
        Err(e) => return e,
    };
    if st.dump_system_prompt {
        prompts::dump_request(&req, &st.last_dumped_prompt);
    }
    let model = convert::model_name(&req);
    let stream = req["stream"].as_bool().unwrap_or(true); // Ollama streams by default
    log_model("chat", &model, stream);

    let mut backend_req = convert::chat_request(&req, &model);
    if let Some(ref text) = st.system_override {
        prompts::apply_to_chat(&mut backend_req, text);
    }
    console::start_turn();
    track_context_max(&st, &model);
    match post(&st, "/v1/chat/completions", &backend_req).await {
        Ok(resp) => reply(convert::events(resp, Kind::Chat), model, Shape::Chat, stream, start).await,
        Err(e) => {
            console::finish_turn();
            e
        }
    }
}

/// POST /api/generate
pub async fn generate(State(st): St, body: Bytes) -> Response {
    let start = Instant::now();
    let req = match parse(&body) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let model = convert::model_name(&req);
    let stream = req["stream"].as_bool().unwrap_or(true);
    let prompt = req["prompt"].as_str().unwrap_or("");
    let suffix = req["suffix"].as_str().unwrap_or("");

    // An empty prompt is Ollama's "load this model" request.
    if prompt.is_empty() && suffix.is_empty() {
        return Json(json!({
            "model": model,
            "created_at": now(),
            "response": "",
            "done": true,
            "done_reason": "load",
        }))
        .into_response();
    }

    if st.dump_system_prompt {
        prompts::dump_request(&req, &st.last_dumped_prompt);
    }
    let (path, backend_req, kind) = if !suffix.is_empty() {
        ("/infill", convert::infill_request(&req, &model), Kind::Infill)
    } else if req["raw"] == true {
        ("/v1/completions", convert::completion_request(&req, &model), Kind::Completion)
    } else {
        ("/v1/chat/completions", convert::generate_as_chat(&req, &model), Kind::Chat)
    };
    let what = match kind {
        Kind::Infill => "fill-in-the-middle",
        Kind::Completion => "raw completion",
        Kind::Chat => "generate",
    };
    log_model(what, &model, stream);
    console::start_turn();
    track_context_max(&st, &model);
    match post(&st, path, &backend_req).await {
        Ok(resp) => reply(convert::events(resp, kind), model, Shape::Generate, stream, start).await,
        Err(e) => e,
    }
}

/// Streams NDJSON if the client asked for a stream, otherwise collects
/// everything into one Ollama response.
async fn reply(
    events: impl Stream<Item = Event> + Send + 'static,
    model: String,
    shape: Shape,
    stream: bool,
    start: Instant,
) -> Response {
    if stream {
        let lines = events.map(move |ev| {
            let v = match ev {
                Event::Text(t) => chunk(&model, shape, &t, None, None, None, start),
                Event::Thinking(t) => {
                    console::append_reasoning(&t);
                    chunk(&model, shape, "", Some(&t), None, None, start)
                }
                Event::ToolCalls(c) => {
                    if let Some(name) = c.first().and_then(|v| v["function"]["name"].as_str()) {
                        console::set_tool(name);
                    }
                    chunk(&model, shape, "", None, Some(c), None, start)
                }
                Event::Done(s) => {
                    console::set_context_used(s.context_tokens);
                    console::finish_turn();
                    chunk(&model, shape, "", None, None, Some(&s), start)
                }
            };
            let mut line = serde_json::to_vec(&v).unwrap_or_default();
            line.push(b'\n');
            Ok::<_, Infallible>(Bytes::from(line))
        });
        return Response::builder()
            .header(header::CONTENT_TYPE, "application/x-ndjson")
            .body(Body::from_stream(lines))
            .unwrap();
    }

    let mut text = String::new();
    let mut thinking = String::new();
    let mut tools = None;
    let mut stats = Stats::default();
    let mut events = std::pin::pin!(events);
    while let Some(ev) = events.next().await {
        match ev {
            Event::Text(t) => text.push_str(&t),
            Event::Thinking(t) => {
                console::append_reasoning(&t);
                thinking.push_str(&t);
            }
            Event::ToolCalls(c) => tools = Some(c),
            Event::Done(s) => stats = s,
        }
    }
    console::set_context_used(stats.context_tokens);
    console::finish_turn();
    let thinking = (!thinking.is_empty()).then_some(thinking.as_str());
    Json(chunk(&model, shape, &text, thinking, tools, Some(&stats), start)).into_response()
}

/// One Ollama response object (a stream chunk, or the final/whole response).
fn chunk(
    model: &str,
    shape: Shape,
    text: &str,
    thinking: Option<&str>,
    tool_calls: Option<Vec<Value>>,
    done: Option<&Stats>,
    start: Instant,
) -> Value {
    let mut o = json!({ "model": model, "created_at": now() });
    match shape {
        Shape::Chat => {
            let mut msg = json!({ "role": "assistant", "content": text });
            if let Some(t) = thinking {
                msg["thinking"] = t.into();
            }
            if let Some(c) = tool_calls {
                msg["tool_calls"] = c.into();
            }
            o["message"] = msg;
        }
        Shape::Generate => {
            o["response"] = text.into();
            if let Some(t) = thinking {
                o["thinking"] = t.into();
            }
        }
    }
    o["done"] = done.is_some().into();
    if let Some(s) = done {
        o["done_reason"] = s.reason.clone().into();
        o["total_duration"] = (start.elapsed().as_nanos() as u64).into();
        o["load_duration"] = 0.into();
        o["prompt_eval_count"] = s.prompt_tokens.into();
        o["prompt_eval_duration"] = s.prompt_ns.into();
        o["eval_count"] = s.eval_tokens.into();
        o["eval_duration"] = s.eval_ns.into();
    }
    o
}

// ---------------------------------------------------------------- /v1/models (Codex catalog)

/// GET /v1/models: Codex Desktop sends `?client_version=...` and expects its
/// catalog schema (`{ "models": [...] }`); other clients get raw llama.cpp JSON.
pub async fn v1_models(State(st): St, req: Request) -> Response {
    let query = req.uri().query().unwrap_or("");
    let user_agent = req
        .headers()
        .get(header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_anthropic = req.headers().contains_key("anthropic-version")
        || user_agent.contains("Claude")
        || user_agent.contains("Anthropic");
    let is_codex = query.contains("client_version=")
        || req
            .headers()
            .get("originator")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| s.contains("Codex"))
        || req
            .headers()
            .get(header::USER_AGENT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| s.contains("Codex"));

    if is_anthropic {
        return match backend_models(&st).await {
            Ok(models) => {
                let catalog = anthropic::models_catalog(&models, st.anthropic_model.as_deref());
                #[cfg(debug_assertions)]
                if st.debug_captures {
                    let id = debug_capture::next_id();
                    let dir = debug_capture::capture_dir();
                    let name = format!("{id:03}_GET_v1_models_anthropic_catalog.json");
                    let req_meta = json!({
                        "path": req.uri().path_and_query().map(|p| p.as_str()).unwrap_or("/v1/models"),
                        "headers": debug_capture::dump_headers(req.headers()),
                        "response": catalog,
                    });
                    let text = serde_json::to_string_pretty(&req_meta).unwrap_or_default();
                    if let Some(p) = debug_capture::write_file(&dir, &name, &text) {
                        console::log_line(format!("  [debug] saved {}", p.display()));
                    }
                }
                Json(catalog).into_response()
            }
            Err(e) => e,
        };
    }

    if !is_codex {
        return passthrough(State(st), req).await;
    }

    match backend_models(&st).await {
        Ok(models) => {
            let catalog = resp_tx::codex_models_catalog(&models, |m| context_length(m).unwrap_or(DEFAULT_CONTEXT));
            #[cfg(debug_assertions)]
            if st.debug_captures {
                let id = debug_capture::next_id();
                let dir = debug_capture::capture_dir();
                let name = format!("{id:03}_GET_v1_models_codex_catalog.json");
                let text = serde_json::to_string_pretty(&catalog).unwrap_or_default();
                if let Some(p) = debug_capture::write_file(&dir, &name, &text) {
                    console::log_line(format!("  [debug] saved {}", p.display()));
                }
            }
            Json(catalog).into_response()
        }
        Err(e) => e,
    }
}

// ---------------------------------------------------------------- /v1/responses translator

/// POST /v1/responses: translates Codex Desktop's `additional_tools` /
/// namespaced / `custom` tools into flat function tools for llama.cpp, then
/// maps tool calls back to the original namespace/name on the way out.
pub async fn responses(State(st): St, req: Request) -> Response {
    let url = format!("{}/v1/responses", st.backend);

    #[cfg(debug_assertions)]
    let capture_id = st.debug_captures.then(debug_capture::next_id);
    #[cfg(debug_assertions)]
    let req_headers = capture_id.map(|_| debug_capture::dump_headers(req.headers()));

    let mut out = st.client.post(&url);
    for name in [header::CONTENT_TYPE, header::ACCEPT, header::AUTHORIZATION] {
        if let Some(v) = req.headers().get(&name) {
            out = out.header(name, v);
        }
    }

    let bytes = match axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("failed to read body: {e}")),
    };

    #[cfg(debug_assertions)]
    if let (Some(id), Some(headers)) = (capture_id, req_headers) {
        debug_capture::save_req(id, "POST", "/v1/responses", &headers, &bytes);
    }

    let (send_body, tool_map) = match serde_json::from_slice::<Value>(&bytes) {
        Ok(parsed) => {
            if st.dump_system_prompt {
                prompts::dump_request(&parsed, &st.last_dumped_prompt);
            }
            track_context_max(&st, parsed["model"].as_str().unwrap_or(""));
            let (mut rewritten, map) = resp_tx::rewrite_request(&parsed);
            if let Some(ref text) = st.system_override {
                prompts::apply_to_responses(&mut rewritten, text);
            }
            #[cfg(debug_assertions)]
            if let Some(id) = capture_id {
                let dir = debug_capture::capture_dir();
                let name = format!("{id:03}_POST_v1_responses_rewritten.json");
                let text = serde_json::to_string_pretty(&rewritten).unwrap_or_default();
                if let Some(p) = debug_capture::write_file(&dir, &name, &text) {
                    console::log_line(format!("  [debug] saved {}", p.display()));
                }
            }
            let encoded = serde_json::to_vec(&rewritten).unwrap_or_else(|_| bytes.to_vec());
            (Bytes::from(encoded), map)
        }
        Err(_) => (bytes, std::collections::HashMap::new()),
    };

    console::start_turn();
    match out.body(send_body).send().await {
        Ok(resp) => {
            let status = resp.status();
            let content_type = resp
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            let is_sse = content_type.contains("text/event-stream");

            let mut b = Response::builder().status(status);
            if let Some(ct) = resp.headers().get(header::CONTENT_TYPE) {
                b = b.header(header::CONTENT_TYPE, ct);
            }

            #[cfg(debug_assertions)]
            let resp_path = capture_id.map(|id| {
                let headers = debug_capture::dump_headers(resp.headers());
                debug_capture::save_resp_meta(id, "POST", "/v1/responses", status, &headers)
            });

            if is_sse {
                let mut stream = resp.bytes_stream();
                let out_stream = async_stream::stream! {
                    let mut pending = String::new();
                    #[cfg(debug_assertions)]
                    let mut raw_buf: Vec<u8> = Vec::new();
                    while let Some(item) = stream.next().await {
                        match item {
                            Ok(chunk) => {
                                #[cfg(debug_assertions)]
                                raw_buf.extend_from_slice(&chunk);
                                pending.push_str(&String::from_utf8_lossy(&chunk));
                                while let Some(pos) = pending.find('\n') {
                                    let line = pending[..pos].trim_end_matches('\r').to_string();
                                    pending.drain(..=pos);
                                    let rewritten = resp_tx::rewrite_sse_data_line(&line, &tool_map);
                                    resp_tx::observe_sse_event(&rewritten);
                                    yield Ok::<_, std::io::Error>(Bytes::from(format!("{rewritten}\n")));
                                }
                            }
                            Err(e) => {
                                console::finish_turn();
                                yield Err(std::io::Error::new(std::io::ErrorKind::Other, e));
                                break;
                            }
                        }
                    }
                    if !pending.is_empty() {
                        let rewritten = resp_tx::rewrite_sse_data_line(&pending, &tool_map);
                        resp_tx::observe_sse_event(&rewritten);
                        yield Ok::<_, std::io::Error>(Bytes::from(rewritten));
                    }
                    console::finish_turn();
                    #[cfg(debug_assertions)]
                    if let Some(ref p) = resp_path {
                        debug_capture::save_resp_body(p, &raw_buf);
                    }
                };
                b.body(Body::from_stream(out_stream)).unwrap()
            } else {
                let resp_bytes = resp.bytes().await.unwrap_or_default();
                #[cfg(debug_assertions)]
                if let Some(ref p) = resp_path {
                    debug_capture::save_resp_body(p, &resp_bytes);
                }
                let final_bytes = if let Ok(mut v) = serde_json::from_slice::<Value>(&resp_bytes) {
                    resp_tx::rewrite_response_value(&mut v, &tool_map);
                    resp_tx::observe_usage(&v);
                    Bytes::from(serde_json::to_vec(&v).unwrap_or_else(|_| resp_bytes.to_vec()))
                } else {
                    resp_bytes
                };
                console::finish_turn();
                b.body(Body::from(final_bytes)).unwrap()
            }
        }
        Err(e) => {
            console::finish_turn();
            unreachable(&st.backend, e)
        }
    }
}

// ---------------------------------------------------------------- /v1/messages translator

/// POST /v1/messages: translates Anthropic Messages requests to chat completions.
pub async fn messages(State(st): St, req: Request) -> Response {
    #[cfg(debug_assertions)]
    let capture_id = st.debug_captures.then(debug_capture::next_id);
    #[cfg(debug_assertions)]
    let capture_headers = capture_id.map(|_| debug_capture::dump_headers(req.headers()));

    let bytes = match axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, format!("failed to read body: {e}")),
    };
    #[cfg(debug_assertions)]
    if let (Some(id), Some(headers)) = (capture_id, capture_headers) {
        debug_capture::save_req(id, "POST", "/v1/messages", &headers, &bytes);
    }

    let parsed = match serde_json::from_slice::<Value>(&bytes) {
        Ok(parsed) => parsed,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    if st.dump_system_prompt {
        prompts::dump_request(&parsed, &st.last_dumped_prompt);
    }

    let requested = parsed["model"].as_str().unwrap_or("");
    let model = if anthropic::is_anthropic_model(requested) || requested.is_empty() {
        match backend_models(&st).await {
            Ok(models) => anthropic::resolve_model(requested, &models, st.anthropic_model.as_deref()),
            Err(e) => return e,
        }
    } else {
        requested.to_string()
    };
    let response_model = if requested.is_empty() { model.clone() } else { requested.to_string() };
    if model.is_empty() {
        return anthropic_error(StatusCode::BAD_REQUEST, "model is required");
    }

    let stream = parsed["stream"].as_bool().unwrap_or(false);
    let mut backend_req = anthropic::rewrite_request(&parsed, &model);
    if let Some(ref text) = st.system_override {
        prompts::apply_to_chat(&mut backend_req, text);
    }
    #[cfg(debug_assertions)]
    if let Some(id) = capture_id {
        let dir = debug_capture::capture_dir();
        let name = format!("{id:03}_POST_v1_messages_rewritten.json");
        let text = serde_json::to_string_pretty(&backend_req).unwrap_or_default();
        if let Some(p) = debug_capture::write_file(&dir, &name, &text) {
            console::log_line(format!("  [debug] saved {}", p.display()));
        }
    }

    log_model("anthropic messages", &model, stream);
    console::start_turn();
    track_context_max(&st, &model);
    match post_json(&st, "/v1/chat/completions", &backend_req).await {
        Ok(resp) => {
            #[cfg(debug_assertions)]
            let capture_path = capture_id.map(|id| {
                let headers = debug_capture::dump_headers(resp.headers());
                debug_capture::save_resp_meta(id, "POST", "/v1/messages", resp.status(), &headers)
            });
            #[cfg(not(debug_assertions))]
            let capture_path: Option<std::path::PathBuf> = None;

            if stream {
                return anthropic_stream_reply(resp, response_model, capture_path).await;
            }

            let mut message = anthropic::Message::default();
            let mut events = std::pin::pin!(convert::events(resp, Kind::Chat));
            while let Some(event) = events.next().await {
                message.push(event);
            }
            let response = message.response(&response_model);
            console::set_context_used(
                response["usage"]["input_tokens"].as_u64().unwrap_or(0)
                    + response["usage"]["output_tokens"].as_u64().unwrap_or(0),
            );
            console::finish_turn();
            #[cfg(debug_assertions)]
            if let Some(path) = capture_path {
                let body = serde_json::to_vec(&response).unwrap_or_default();
                debug_capture::save_resp_body(&path, &body);
            }
            Json(response).into_response()
        }
        Err((status, msg)) => {
            console::finish_turn();
            anthropic_error(status, msg)
        }
    }
}

/// POST /v1/messages/count_tokens: a local preflight estimate.
pub async fn count_tokens(State(_st): St, body: Bytes) -> Response {
    let req = match parse(&body) {
        Ok(req) => req,
        Err(_) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid JSON"),
    };
    Json(anthropic::count_tokens(&req)).into_response()
}

async fn anthropic_stream_reply(
    resp: reqwest::Response,
    model: String,
    #[cfg_attr(not(debug_assertions), allow(unused_variables))]
    capture_path: Option<std::path::PathBuf>,
) -> Response {
    let events = anthropic::stream_events(resp, model);
    let out_stream = async_stream::stream! {
        #[cfg(debug_assertions)]
        let mut capture_buf: Vec<u8> = Vec::new();
        let mut events = std::pin::pin!(events);
        while let Some(event) = events.next().await {
            let event_name = event["type"].as_str().unwrap_or("message");
            let json = serde_json::to_string(&event).unwrap_or_else(|_| "{}".into());
            let line = format!("event: {event_name}\ndata: {json}\n\n");
            #[cfg(debug_assertions)]
            if let Some(ref path) = capture_path {
                let _ = path;
                capture_buf.extend_from_slice(line.as_bytes());
            }
            yield Ok::<_, Infallible>(Bytes::from(line));
        }
        console::finish_turn();
        #[cfg(debug_assertions)]
        if let Some(path) = capture_path {
            debug_capture::save_resp_body(&path, &capture_buf);
        }
    };
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(out_stream))
        .unwrap()
}

// ---------------------------------------------------------------- /v1 passthrough

/// Anything under /v1 goes to llama.cpp untouched (it already speaks OpenAI).
/// In debug builds, `/v1/models` and `/v1/responses` traffic is saved under `debug_captures/`.
/// With `Dump_SystemPrompt`, chat/completion bodies are inspected without changing them.
pub async fn passthrough(State(st): St, req: Request) -> Response {
    let method = req.method().clone();
    let path = req.uri().path_and_query().map(|p| p.as_str()).unwrap_or("/").to_string();
    let url = format!("{}{}", st.backend, path);

    #[cfg(debug_assertions)]
    let capture_id = (st.debug_captures && debug_capture::should_capture(&path)).then(debug_capture::next_id);
    let base_path = path.split('?').next().unwrap_or(path.as_str());
    let dump = st.dump_system_prompt && matches!(base_path, "/v1/chat/completions" | "/v1/completions");

    let mut out = st.client.request(method.clone(), url);
    for name in [header::CONTENT_TYPE, header::ACCEPT, header::AUTHORIZATION] {
        if let Some(v) = req.headers().get(&name) {
            out = out.header(name, v);
        }
    }

    #[cfg(debug_assertions)]
    let capture_headers = capture_id.map(|_| debug_capture::dump_headers(req.headers()));
    #[cfg(debug_assertions)]
    let read_body = capture_id.is_some() || dump;
    #[cfg(not(debug_assertions))]
    let read_body = dump;

    let body = if read_body {
        let bytes = match axum::body::to_bytes(req.into_body(), 256 * 1024 * 1024).await {
            Ok(b) => b,
            Err(e) => return error(StatusCode::BAD_REQUEST, format!("failed to read body: {e}")),
        };
        #[cfg(debug_assertions)]
        if let (Some(id), Some(headers)) = (capture_id, capture_headers) {
            debug_capture::save_req(id, method.as_str(), &path, &headers, &bytes);
        }
        if dump {
            if let Ok(parsed) = serde_json::from_slice::<Value>(&bytes) {
                prompts::dump_request(&parsed, &st.last_dumped_prompt);
            }
        }
        reqwest::Body::from(bytes)
    } else {
        reqwest::Body::wrap_stream(req.into_body().into_data_stream())
    };

    match out.body(body).send().await {
        Ok(resp) => {
            let status = resp.status();
            let mut b = Response::builder().status(status);
            if let Some(ct) = resp.headers().get(header::CONTENT_TYPE) {
                b = b.header(header::CONTENT_TYPE, ct);
            }
            #[cfg(debug_assertions)]
            if let Some(id) = capture_id {
                let headers = debug_capture::dump_headers(resp.headers());
                let resp_path = debug_capture::save_resp_meta(id, method.as_str(), &path, status, &headers);
                let mut stream = resp.bytes_stream();
                let tapped = async_stream::stream! {
                    let mut buf: Vec<u8> = Vec::new();
                    while let Some(item) = stream.next().await {
                        if let Ok(ref chunk) = item {
                            buf.extend_from_slice(chunk);
                        }
                        yield item;
                    }
                    debug_capture::save_resp_body(&resp_path, &buf);
                };
                return b.body(Body::from_stream(tapped)).unwrap();
            }
            b.body(Body::from_stream(resp.bytes_stream())).unwrap()
        }
        Err(e) => {
            console::finish_turn();
            unreachable(&st.backend, e)
        }
    }
}

#[cfg(debug_assertions)]
mod debug_capture {
    use super::*;
    use axum::http::HeaderMap;
    use std::path::{Path, PathBuf};

    static COUNTER: AtomicUsize = AtomicUsize::new(1);

    pub fn should_capture(path: &str) -> bool {
        let base = path.split('?').next().unwrap_or(path);
        matches!(base, "/v1/models" | "/v1/responses")
    }

    pub fn next_id() -> usize {
        COUNTER.fetch_add(1, Ordering::Relaxed)
    }

    pub fn capture_dir() -> PathBuf {
        std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("debug_captures")
    }

    fn slug(path: &str) -> String {
        path.split('?')
            .next()
            .unwrap_or(path)
            .trim_matches('/')
            .replace('/', "_")
    }

    pub fn dump_headers(headers: &HeaderMap) -> serde_json::Map<String, Value> {
        let mut map = serde_json::Map::new();
        for (k, v) in headers {
            let key = k.as_str().to_string();
            let val = if key.eq_ignore_ascii_case("authorization") {
                "<redacted>".to_string()
            } else {
                v.to_str().unwrap_or("<non-utf8>").to_string()
            };
            map.insert(key, Value::String(val));
        }
        map
    }

    fn format_body(bytes: &[u8]) -> String {
        if let Ok(v) = serde_json::from_slice::<Value>(bytes) {
            serde_json::to_string_pretty(&v).unwrap_or_else(|_| String::from_utf8_lossy(bytes).into_owned())
        } else {
            String::from_utf8_lossy(bytes).into_owned()
        }
    }

    pub fn write_file(dir: &Path, name: &str, contents: &str) -> Option<PathBuf> {
        if let Err(e) = std::fs::create_dir_all(dir) {
            console::log_line(format!("  [debug] could not create {}: {e}", dir.display()));
            return None;
        }
        let path = dir.join(name);
        match std::fs::write(&path, contents) {
            Ok(()) => Some(path),
            Err(e) => {
                console::log_line(format!("  [debug] could not write {}: {e}", path.display()));
                None
            }
        }
    }

    pub fn save_req(id: usize, method: &str, path: &str, headers: &serde_json::Map<String, Value>, body: &[u8]) {
        let dir = capture_dir();
        let name = format!("{id:03}_{method}_{}_req.json", slug(path));
        let payload = json!({
            "method": method,
            "path": path,
            "headers": headers,
            "body": serde_json::from_slice::<Value>(body).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(body).into_owned())),
        });
        if let Some(p) = write_file(&dir, &name, &serde_json::to_string_pretty(&payload).unwrap_or_default()) {
            console::log_line(format!("  [debug] saved {}", p.display()));
        }
    }

    pub fn save_resp_meta(
        id: usize,
        method: &str,
        path: &str,
        status: StatusCode,
        headers: &serde_json::Map<String, Value>,
    ) -> PathBuf {
        let dir = capture_dir();
        let base = format!("{id:03}_{method}_{}_resp_{}", slug(path), status.as_u16());
        let meta = json!({
            "status": status.as_u16(),
            "headers": headers,
        });
        let _ = write_file(&dir, &format!("{base}.meta.json"), &serde_json::to_string_pretty(&meta).unwrap_or_default());
        dir.join(format!("{base}.body.txt"))
    }

    pub fn save_resp_body(path: &Path, body: &[u8]) {
        let formatted = format_body(body);
        match std::fs::write(path, formatted) {
            Ok(()) => console::log_line(format!("  [debug] saved {}", path.display())),
            Err(e) => console::log_line(format!("  [debug] could not write {}: {e}", path.display())),
        }
    }
}

// ---------------------------------------------------------------- helpers

/// Parses the body as JSON regardless of Content-Type (curl and some clients don't set it).
fn parse(body: &Bytes) -> Result<Value, Response> {
    serde_json::from_slice(body).map_err(|e| error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")))
}

/// POSTs JSON to llama.cpp and returns `(status, message)` on failure.
async fn post_json(st: &AppState, path: &str, body: &Value) -> Result<reqwest::Response, (StatusCode, String)> {
    let resp = st
        .client
        .post(format!("{}{}", st.backend, path))
        .json(body)
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("can't reach llama.cpp at {}: {e}", st.backend)))?;
    if resp.status().is_success() {
        return Ok(resp);
    }
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    let msg = serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(String::from))
        .unwrap_or(text);
    console::log_line(format!("Server answered {path} with {status}: {msg}"));
    Err((status, msg))
}

/// POSTs to llama.cpp and turns a non-2xx answer into an Ollama-style error.
async fn post(st: &AppState, path: &str, body: &Value) -> Result<reqwest::Response, Response> {
    post_json(st, path, body).await.map_err(|(status, msg)| error(status, msg))
}

fn error(status: StatusCode, msg: impl std::fmt::Display) -> Response {
    (status, Json(json!({ "error": msg.to_string() }))).into_response()
}

fn anthropic_error(status: StatusCode, msg: impl std::fmt::Display) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": { "type": "api_error", "message": msg.to_string() }
        })),
    )
        .into_response()
}

fn unreachable(backend: &str, e: reqwest::Error) -> Response {
    error(StatusCode::BAD_GATEWAY, format!("can't reach llama.cpp at {backend}: {e}"))
}

fn log_model(what: &str, model: &str, stream: bool) {
    console::log_line(format!("  {what} with {model}{}", if stream { " (streaming)" } else { "" }));
}

fn now() -> String {
    humantime::format_rfc3339_millis(SystemTime::now()).to_string()
}
