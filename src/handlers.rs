//! HTTP handlers for the Ollama endpoints, plus a raw `/v1/*` passthrough.

use std::collections::hash_map::DefaultHasher;
use std::convert::Infallible;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::{Stream, StreamExt};
use serde_json::{Value, json};

use crate::AppState;
use crate::convert::{self, Event, Kind, Stats};

type St = State<Arc<AppState>>;

/// Reported by `/api/version`. Some clients refuse "too old" Ollama versions,
/// so this just needs to be recent enough.
const OLLAMA_VERSION: &str = "0.13.0";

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
                    e["context_length"] = context_length(m).into();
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
    let ctx = context_length(m);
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
/// falling back to the model's trained maximum.
fn context_length(m: &Value) -> u64 {
    let args = m["status"]["args"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    args.iter()
        .position(|a| a == "--ctx-size" || a == "-c")
        .and_then(|i| args.get(i + 1))
        .and_then(Value::as_str)
        .and_then(|s| s.parse().ok())
        .filter(|n| *n > 0)
        .or_else(|| m["context_length"].as_u64())
        .unwrap_or(4096)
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
    let model = convert::model_name(&req);
    let stream = req["stream"].as_bool().unwrap_or(true); // Ollama streams by default
    log_model("chat", &model, stream);

    let backend_req = convert::chat_request(&req, &model);
    match post(&st, "/v1/chat/completions", &backend_req).await {
        Ok(resp) => reply(convert::events(resp, Kind::Chat), model, Shape::Chat, stream, start).await,
        Err(e) => e,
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
                Event::Thinking(t) => chunk(&model, shape, "", Some(&t), None, None, start),
                Event::ToolCalls(c) => chunk(&model, shape, "", None, Some(c), None, start),
                Event::Done(s) => chunk(&model, shape, "", None, None, Some(&s), start),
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
            Event::Thinking(t) => thinking.push_str(&t),
            Event::ToolCalls(c) => tools = Some(c),
            Event::Done(s) => stats = s,
        }
    }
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

// ---------------------------------------------------------------- /v1 passthrough

/// Anything under /v1 goes to llama.cpp untouched (it already speaks OpenAI).
pub async fn passthrough(State(st): St, req: Request) -> Response {
    let path = req.uri().path_and_query().map(|p| p.as_str()).unwrap_or("/");
    let url = format!("{}{}", st.backend, path);
    let mut out = st.client.request(req.method().clone(), url);
    for name in [header::CONTENT_TYPE, header::ACCEPT, header::AUTHORIZATION] {
        if let Some(v) = req.headers().get(&name) {
            out = out.header(name, v);
        }
    }
    let body = reqwest::Body::wrap_stream(req.into_body().into_data_stream());
    match out.body(body).send().await {
        Ok(resp) => {
            let mut b = Response::builder().status(resp.status());
            if let Some(ct) = resp.headers().get(header::CONTENT_TYPE) {
                b = b.header(header::CONTENT_TYPE, ct);
            }
            b.body(Body::from_stream(resp.bytes_stream())).unwrap()
        }
        Err(e) => unreachable(&st.backend, e),
    }
}

// ---------------------------------------------------------------- helpers

/// Parses the body as JSON regardless of Content-Type (curl and some clients don't set it).
fn parse(body: &Bytes) -> Result<Value, Response> {
    serde_json::from_slice(body).map_err(|e| error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")))
}

/// POSTs to llama.cpp and turns a non-2xx answer into an Ollama-style error.
async fn post(st: &AppState, path: &str, body: &Value) -> Result<reqwest::Response, Response> {
    let resp = st
        .client
        .post(format!("{}{}", st.backend, path))
        .json(body)
        .send()
        .await
        .map_err(|e| unreachable(&st.backend, e))?;
    if resp.status().is_success() {
        return Ok(resp);
    }
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    let msg = serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(String::from))
        .unwrap_or(text);
    eprintln!("llama.cpp {path} answered {status}: {msg}");
    Err(error(status, msg))
}

fn error(status: StatusCode, msg: impl std::fmt::Display) -> Response {
    (status, Json(json!({ "error": msg.to_string() }))).into_response()
}

fn unreachable(backend: &str, e: reqwest::Error) -> Response {
    error(StatusCode::BAD_GATEWAY, format!("can't reach llama.cpp at {backend}: {e}"))
}

fn log_model(what: &str, model: &str, stream: bool) {
    println!("  {what} with {model}{}", if stream { " (streaming)" } else { "" });
}

fn now() -> String {
    humantime::format_rfc3339_millis(SystemTime::now()).to_string()
}
