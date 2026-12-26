mod console;
mod convert;
mod handlers;
mod prompts;
mod responses;
mod settings;

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::{DefaultBodyLimit, Request};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{any, get, post};

pub struct AppState {
    pub client: reqwest::Client,
    pub backend: String,
    pub system_override: Option<String>,
    #[cfg(debug_assertions)]
    pub debug_captures: bool,
}

/// Cargo's `1.4.0`, written like the release tags: `v1.04`.
pub fn version() -> String {
    format!("v{}.{:0>2}", env!("CARGO_PKG_VERSION_MAJOR"), env!("CARGO_PKG_VERSION_MINOR"))
}

#[tokio::main]
async fn main() {
    print!("\x1b]0;LlaMasquerade\x07"); // console window title

    let settings = settings::load();
    console::init(settings.show_reasoning);

    let backend = pick_backend(&settings.backends);

    let found_prompts = prompts::discover();
    let picked_prompt = prompts::pick_interactive(&found_prompts);
    let system_prompt_name = picked_prompt.as_ref().map(|p| p.name.clone());
    let system_override = picked_prompt.map(|p| p.text);

    let state = Arc::new(AppState {
        // No overall timeout: long generations are normal.
        client: reqwest::Client::new(),
        backend,
        system_override,
        #[cfg(debug_assertions)]
        debug_captures: settings.debug_captures,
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
    if let Some(ref name) = system_prompt_name {
        console::log_line(format!("System Prompt Override: {name}"));
    }
    check_backend(&state).await;
    console::log_line("Press Ctrl+C to stop.");
    console::log_line("-----------------");
    console::start_panel();

    tokio::spawn(async {
        if tokio::signal::ctrl_c().await.is_ok() {
            console::shutdown();
            println!("Proxy stopped.");
            std::process::exit(0);
        }
    });

    if let Err(e) = axum::serve(listener, app).await {
        console::shutdown();
        eprintln!("Server error: {e}");
        exit_after_enter(1);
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
