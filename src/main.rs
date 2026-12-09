mod convert;
mod handlers;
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
}

#[tokio::main]
async fn main() {
    print!("\x1b]0;LlaMasquerade\x07"); // console window title

    let settings = settings::load();
    let state = Arc::new(AppState {
        // No overall timeout: long generations are normal.
        client: reqwest::Client::new(),
        backend: settings.backend.clone(),
    });

    let app = Router::new()
        .route("/", get(handlers::root).head(handlers::root))
        .route("/api/version", get(handlers::version))
        .route("/api/tags", get(handlers::tags))
        .route("/api/ps", get(handlers::ps))
        .route("/api/show", post(handlers::show))
        .route("/api/chat", post(handlers::chat))
        .route("/api/generate", post(handlers::generate))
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

    println!();
    println!("Started LlaMasquerade proxy server");
    println!("Listening for Ollama requests on {}", settings.ollama_url);
    check_backend(&state).await;
    println!("Press Ctrl+C to stop.");
    println!();

    tokio::spawn(async {
        if tokio::signal::ctrl_c().await.is_ok() {
            println!("\nProxy stopped.");
            std::process::exit(0);
        }
    });

    if let Err(e) = axum::serve(listener, app).await {
        eprintln!("Server error: {e}");
        exit_after_enter(1);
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
            println!("LLama.cpp server found on {} ({count} models)", state.backend);
        }
        Ok(r) => println!("Something answered on {} but not like llama.cpp (HTTP {})", state.backend, r.status()),
        Err(_) => {
            println!("LLama.cpp server NOT found on {}", state.backend);
            println!("  Start it whenever; requests will work as soon as it's up.");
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
    println!(
        "{method} {path} -> {} ({} ms)",
        resp.status().as_u16(),
        start.elapsed().as_millis()
    );
    resp
}
