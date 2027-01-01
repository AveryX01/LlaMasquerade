mod anthropic;
mod console;
mod convert;
mod handlers;
mod prompts;
mod responses;
mod settings;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::{DefaultBodyLimit, Request};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{any, get, post};

pub struct AppState {
    pub client: reqwest::Client,
    pub backend: String,
    pub anthropic_model: Option<String>,
    pub system_override: Option<String>,
    #[cfg(debug_assertions)]
    pub debug_captures: bool,
    pub dump_system_prompt: bool,
    pub last_dumped_prompt: Mutex<Option<String>>,
}

/// Cargo's `1.4.0`, written like the release tags: `v1.04`.
pub fn version() -> String {
    format!("v{}.{:0>2}", env!("CARGO_PKG_VERSION_MAJOR"), env!("CARGO_PKG_VERSION_MINOR"))
}

#[tokio::main]
async fn main() {
    print!("\x1b]0;LlaMasquerade\x07"); // console window title

    loop {
        let settings = settings::load();
        console::init(settings.show_reasoning);

        // No overall timeout: long generations are normal.
        let client = reqwest::Client::new();
        let backend = pick_backend(&settings.backends);
        let anthropic_model = pick_anthropic_model(&client, &backend).await;

        let found_prompts = prompts::discover();
        let picked_prompt = prompts::pick_interactive(&found_prompts);
        let system_prompt_name = picked_prompt.as_ref().map(|p| p.name.clone());
        let system_override = picked_prompt.map(|p| p.text);

        let state = Arc::new(AppState {
            client,
            backend,
            anthropic_model,
            system_override,
            #[cfg(debug_assertions)]
            debug_captures: settings.debug_captures,
            dump_system_prompt: settings.dump_system_prompt,
            last_dumped_prompt: Mutex::new(None),
        });

        let app = Router::new()
            .route("/", get(handlers::root).head(handlers::root))
            .route("/api/version", get(handlers::version))
            .route("/api/tags", get(handlers::tags))
            .route("/api/ps", get(handlers::ps))
            .route("/api/show", post(handlers::show))
            .route("/api/chat", post(handlers::chat))
            .route("/api/generate", post(handlers::generate))
            .route("/v1/models", get(handlers::v1_models))
            .route("/v1/responses", post(handlers::responses))
            .route("/v1/messages/count_tokens", post(handlers::count_tokens))
            .route("/v1/messages", post(handlers::messages))
            .route("/v1/{*rest}", any(handlers::passthrough))
            .fallback(handlers::not_found)
            .layer(DefaultBodyLimit::max(256 * 1024 * 1024)) // big base64 images
            .layer(middleware::from_fn(log_requests))
            .with_state(state.clone());

        let listener = match tokio::net::TcpListener::bind(&settings.bind_addr).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("Could not listen on {} ({}): {e}", settings.ollama_url, settings.bind_addr);
                eprintln!("Is real Ollama (or another copy of LlaMasquerade) already running on that port?");
                exit_after_enter(1);
            }
        };

        console::log_line("");
        console::log_line(format!("Started LlaMasquerade {} proxy server", version()));
        console::log_line(format!("Listening for Ollama requests on {}", settings.ollama_url));
        console::log_line(format!("Show Reasoning: {}", settings.show_reasoning));
        console::log_line(format!("Dump System Prompt: {}", settings.dump_system_prompt));
        if let Some(ref name) = system_prompt_name {
            console::log_line(format!("System Prompt Override: {name}"));
        }
        if let Some(ref model) = state.anthropic_model {
            console::log_line(format!("Anthropic Sonnet Route: {model}"));
        }
        check_backend(&state).await;
        console::log_line("Press Ctrl+C to stop.");
        console::log_line("-----------------");
        let restart_rx = console::start_panel();

        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let restart = tokio::select! {
            res = async {
                match restart_rx {
                    Some(rx) => rx.await.is_ok(),
                    None => std::future::pending().await,
                }
            } => res,
            _ = tokio::signal::ctrl_c() => false,
        };

        // Abort immediately drops the listener and cancels any open streams.
        server.abort();
        let _ = server.await;
        drop(state);

        if restart {
            console::wait_for_panel();
            console::reset();
            println!();
            println!("Returned to start.");
            continue;
        }

        console::shutdown();
        println!("Proxy stopped.");
        std::process::exit(0);
    }
}

/// Asks which server to use when the settings list more than one `Output Port`.
fn pick_backend(backends: &[settings::Backend]) -> String {
    if backends.len() == 1 {
        return backends[0].url.clone();
    }
    let labels: Vec<String> = backends
        .iter()
        .map(|b| if b.name.is_empty() { b.url.clone() } else { format!("{} ({})", b.name, b.url) })
        .collect();

    println!();
    println!("Multiple Output Ports found, which one do you want to proxy?");
    println!("(Use ↑/↓ arrow keys and Enter to select, Esc for the first)");
    println!();

    let selected = prompts::run_picker(&labels).unwrap_or(0);
    println!("Using {}", labels[selected]);
    backends[selected].url.clone()
}

/// Optionally pins a single backend model to serve as `claude-sonnet-4-5`.
/// Skipping still routes Anthropic requests to the backend's first model.
async fn pick_anthropic_model(client: &reqwest::Client, backend: &str) -> Option<String> {
    println!();
    println!("Proxying Anthropic (Claude) this session?");
    println!("(Use ↑/↓ arrow keys and Enter to select, Esc for No)");
    println!();
    let choices = vec!["No".to_string(), "Yes".to_string()];
    if prompts::run_picker(&choices).unwrap_or(0) == 0 {
        return None;
    }

    let url = format!("{backend}/v1/models");
    let ids: Vec<String> = match client.get(&url).timeout(Duration::from_secs(3)).send().await {
        Ok(r) if r.status().is_success() => r
            .json::<serde_json::Value>()
            .await
            .ok()
            .and_then(|v| v["data"].as_array().cloned())
            .unwrap_or_default()
            .into_iter()
            .filter_map(|m| m["id"].as_str().map(String::from))
            .collect(),
        _ => Vec::new(),
    };

    match ids.len() {
        0 => {
            println!("No models reachable yet; the first backend model will route as Sonnet.");
            None
        }
        1 => {
            println!("Routing {} as Sonnet ({})", ids[0], anthropic::MODEL_ALIAS);
            Some(ids[0].clone())
        }
        _ => {
            println!();
            println!("Which model do you want to route as Sonnet ({})?", anthropic::MODEL_ALIAS);
            println!("(Use ↑/↓ arrow keys and Enter to select, Esc for the first)");
            println!();
            let selected = prompts::run_picker(&ids).unwrap_or(0);
            println!("Routing {} as Sonnet ({})", ids[selected], anthropic::MODEL_ALIAS);
            Some(ids[selected].clone())
        }
    }
}

/// Tells the user whether llama.cpp is up. Not fatal: requests work as soon as it starts.
async fn check_backend(state: &AppState) {
    let url = format!("{}/v1/models", state.backend);
    let resp = state.client.get(&url).timeout(Duration::from_secs(3)).send().await;
    match resp {
        Ok(r) if r.status().is_success() => {
            let count = r
                .json::<serde_json::Value>()
                .await
                .ok()
                .and_then(|v| v["data"].as_array().map(Vec::len))
                .unwrap_or(0);
            console::log_line(format!("Server found on {} ({count} models)", state.backend));
        }
        Ok(r) => console::log_line(format!("Something answered on {} but not like a model server (HTTP {})", state.backend, r.status())),
        Err(_) => {
            console::log_line(format!("Server NOT found on {}", state.backend));
            console::log_line("  Start it whenever; requests will work as soon as it's up.");
        }
    }
}

/// Keeps a double-clicked console open long enough to read the error.
fn exit_after_enter(code: i32) -> ! {
    eprintln!("Press Enter to close.");
    let _ = std::io::stdin().read_line(&mut String::new());
    std::process::exit(code)
}

/// One line per request, so it's easy to see what a client is calling.
async fn log_requests(req: Request, next: Next) -> Response {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let start = Instant::now();
    let resp = next.run(req).await;
    console::log_line(format!(
        "{method} {path} -> {} ({} ms)",
        resp.status().as_u16(),
        start.elapsed().as_millis()
    ));
    resp
}
