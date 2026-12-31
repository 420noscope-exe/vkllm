//! Ollama-compatible HTTP server.
//!
//! Serves Ollama's native API (`/api/generate`, `/api/chat`, `/api/tags`,
//! `/api/pull`, ...) and the OpenAI-compatible routes (`/v1/chat/completions`,
//! ...) on Ollama's default address, so existing clients work unchanged.

mod request;
mod http;
mod image;
mod manager;
mod ollama;
mod openai;
mod util;

use std::net::{TcpListener, ToSocketAddrs};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use engine::gpu::Instance;
use registry::Store;
use serde_json::{Value, json};

pub use manager::ServerConfig;
use manager::{ApiError, Manager};
pub use util::{KeepAlive, parse_duration};

/// The Ollama version we report; clients use it to detect features.
pub const OLLAMA_VERSION: &str = "0.12.6";

/// Where vkllm's source code is: the workspace `repository` in `Cargo.toml`.
///
/// `GET /api/version` reports it (with [`LICENSE`]) so that everyone using a
/// server over the network can find the source of what they use, as the
/// AGPL-3.0 (section 13) requires of modified versions. A modified version
/// run for others should set `repository` to its own source.
pub const SOURCE_URL: &str = env!("CARGO_PKG_REPOSITORY");

/// vkllm's license as an SPDX expression (the workspace `license`), reported
/// by `GET /api/version`.
pub const LICENSE: &str = env!("CARGO_PKG_LICENSE");

type Job = Box<dyn FnOnce(&mut Manager) + Send>;

/// The body of `GET /api/version`: Ollama's `version` (the API level clients
/// check, [`OLLAMA_VERSION`]) plus vkllm's own version, [`LICENSE`] and
/// [`SOURCE_URL`]. Ollama clients read only `version` and ignore the rest.
pub fn version_info() -> Value {
    json!({
        "version": OLLAMA_VERSION,
        "vkllm": env!("CARGO_PKG_VERSION"),
        "license": LICENSE,
        "source": SOURCE_URL,
    })
}

/// Shared state of the HTTP threads: the model store and the queue of jobs
/// for the single model worker thread.
pub struct Server {
    /// Where models are read from and pulled to.
    pub store: Store,
    jobs: mpsc::Sender<Job>,
    ps: Arc<Mutex<Vec<Value>>>,
    origins: Vec<String>,
}

impl Server {
    fn submit(&self, job: Job) {
        let _ = self.jobs.send(job);
    }
}

/// `OLLAMA_HOST`-style address: `host`, `host:port`, `:port`, with optional scheme.
pub fn parse_host(s: &str) -> String {
    let s = s.trim().trim_start_matches("http://").trim_start_matches("https://").trim_end_matches('/');
    if s.is_empty() {
        return "127.0.0.1:11434".into();
    }
    if let Some(p) = s.strip_prefix(':') {
        return format!("127.0.0.1:{p}");
    }
    let has_port = if s.starts_with('[') { s.contains("]:") } else { s.matches(':').count() == 1 };
    if has_port { s.to_owned() } else { format!("{s}:11434") }
}

/// Response helper with Ollama's streaming formats.
pub struct Reply<'a> {
    resp: http::Response<'a>,
}

impl Reply<'_> {
    fn json(&mut self, code: u16, v: &Value) -> std::io::Result<()> {
        self.resp.json(code, v)
    }
    fn text(&mut self, code: u16, s: &str) -> std::io::Result<()> {
        self.resp.send(code, "text/plain; charset=utf-8", s.as_bytes())
    }
    fn error(&mut self, e: &ApiError) -> std::io::Result<()> {
        self.resp.json(e.status, &json!({ "error": e.msg }))
    }
    fn start_ndjson(&mut self) -> std::io::Result<()> {
        self.resp.stream(200, "application/x-ndjson")
    }
    fn line(&mut self, v: &Value) -> std::io::Result<()> {
        let mut s = serde_json::to_string(v).unwrap();
        s.push('\n');
        self.resp.chunk(s.as_bytes())
    }
    fn start_sse(&mut self) -> std::io::Result<()> {
        self.resp.extra.push(("Cache-Control".into(), "no-cache".into()));
        self.resp.stream(200, "text/event-stream")
    }
    fn sse(&mut self, v: &Value) -> std::io::Result<()> {
        self.resp.chunk(format!("data: {}\n\n", serde_json::to_string(v).unwrap()).as_bytes())
    }
    fn sse_done(&mut self) -> std::io::Result<()> {
        self.resp.chunk(b"data: [DONE]\n\n")?;
        self.resp.finish()
    }
    fn end(&mut self) -> std::io::Result<()> {
        self.resp.finish()
    }
}

/// Starts the worker thread and serves HTTP on `addr` until the process exits.
pub fn serve(addr: &str, store: Store, cfg: ServerConfig, validation: bool) -> Result<()> {
    let ro = if store.writable() { "" } else { ", read-only here: pull, create, copy, delete and blob uploads fail" };
    runlog::note!("models: {} ({}{ro})", store.root.display(), store.origin.describe());
    for d in &store.extra_roots {
        runlog::note!("        {} (read-only)", d.display());
    }
    let instance = Instance::new(validation)?;
    let ps = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = mpsc::channel::<Job>();
    let mut mgr = Manager::new(store.clone(), instance, cfg, ps.clone());
    std::thread::Builder::new().name("model-worker".into()).spawn(move || {
        loop {
            let wait = mgr.deadline().map(|d| d.saturating_duration_since(Instant::now())).unwrap_or(Duration::from_secs(3600));
            match rx.recv_timeout(wait) {
                Ok(job) => {
                    // A panic inside a request must not take the server down.
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(&mut mgr)));
                    if r.is_err() {
                        runlog::note!("request panicked; unloading the model to reset state");
                        mgr.unload();
                    }
                }
                Err(RecvTimeoutError::Timeout) => mgr.expire(),
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
    })?;

    let origins = std::env::var("OLLAMA_ORIGINS")
        .map(|s| s.split(',').map(|o| o.trim().to_owned()).filter(|o| !o.is_empty()).collect())
        .unwrap_or_default();
    let server = Arc::new(Server { store, jobs: tx, ps, origins });
    let sock = addr.to_socket_addrs().with_context(|| format!("resolving {addr}"))?.next().context("no address")?;
    let listener = TcpListener::bind(sock).with_context(|| format!("listening on {sock} (is Ollama already running?)"))?;
    runlog::note!("Listening on {sock} (Ollama API {OLLAMA_VERSION} compatible)");
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let srv = server.clone();
        let _ = std::thread::Builder::new().name("http".into()).spawn(move || {
            if let Ok(conn) = http::Conn::new(stream) {
                handle_conn(&srv, conn);
            }
        });
    }
    Ok(())
}

fn origin_allowed(srv: &Server, origin: &str) -> bool {
    let o = origin.to_ascii_lowercase();
    if srv.origins.iter().any(|a| a == "*" || a.eq_ignore_ascii_case(&o) || (a.ends_with('*') && o.starts_with(&a[..a.len() - 1]))) {
        return true;
    }
    let host = o.split("://").nth(1).unwrap_or("");
    let host = host.split('/').next().unwrap_or("");
    let bare = if host.starts_with('[') { host.split(']').next().map(|h| format!("{h}]")).unwrap_or_default() } else { host.split(':').next().unwrap_or("").to_owned() };
    ["localhost", "127.0.0.1", "0.0.0.0", "[::1]"].contains(&bare.as_str())
        || ["app://", "file://", "tauri://", "vscode-webview://", "vscode-file://"].iter().any(|s| o.starts_with(s))
}

fn handle_conn(srv: &Server, mut conn: http::Conn) {
    loop {
        let head = match conn.read_head() {
            Ok(Some(h)) => h,
            _ => return,
        };
        let keep_alive = head.keep_alive();
        let mut extra = Vec::new();
        if let Some(origin) = head.header("origin") {
            if !origin_allowed(srv, origin) {
                let body = match conn.read_body(&head, http::MAX_BODY) {
                    Ok(_) => {}
                    Err(_) => return,
                };
                let _ = body;
                let mut r = http::Response { out: conn.writer(), keep_alive, extra, head_only: false };
                let _ = r.send(403, "text/plain", b"forbidden origin");
                if !keep_alive {
                    return;
                }
                continue;
            }
            extra.push(("Access-Control-Allow-Origin".into(), origin.to_owned()));
            extra.push(("Vary".into(), "Origin".into()));
            extra.push(("Access-Control-Allow-Credentials".into(), "true".into()));
        }
        if head.method == "OPTIONS" {
            extra.push(("Access-Control-Allow-Methods".into(), "GET, POST, PUT, DELETE, HEAD, OPTIONS".into()));
            extra.push((
                "Access-Control-Allow-Headers".into(),
                head.header("access-control-request-headers").unwrap_or("Authorization, Content-Type, User-Agent, Accept, X-Requested-With").to_owned(),
            ));
            let _ = conn.read_body(&head, http::MAX_BODY);
            let mut r = http::Response { out: conn.writer(), keep_alive, extra, head_only: false };
            let _ = r.send(204, "", b"");
            if !keep_alive {
                return;
            }
            continue;
        }
        let ok = route(srv, &head, &mut conn, keep_alive, extra);
        if !ok || !keep_alive {
            return;
        }
    }
}

/// Handles one request. Returns false if the connection should close.
fn route(srv: &Server, head: &http::Head, conn: &mut http::Conn, keep_alive: bool, extra: Vec<(String, String)>) -> bool {
    let path = head.path.trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path };
    let method = head.method.as_str();

    // Blob uploads stream straight to disk.
    if let Some(digest) = path.strip_prefix("/api/blobs/") {
        let digest = digest.to_owned();
        if method == "POST" {
            let result = match conn.body(head) {
                Ok(body) => srv
                    .store
                    .check_writable("upload into")
                    .and_then(|()| srv.store.write_blob(&digest, body))
                    .map_err(|e| ApiError::bad(format!("{e:#}"))),
                Err(e) => Err(ApiError::bad(e.to_string())),
            };
            let mut reply = Reply { resp: http::Response { out: conn.writer(), keep_alive, extra, head_only: false } };
            return match result {
                Ok(_) => reply.resp.send(201, "", b"").is_ok(),
                Err(e) => reply.error(&e).is_ok() && false,
            };
        }
        if method == "HEAD" || method == "GET" {
            let _ = conn.read_body(head, http::MAX_BODY);
            let exists = srv.store.blob_path(&digest).ok().flatten().is_some();
            let mut r = http::Response { out: conn.writer(), keep_alive, extra, head_only: method == "HEAD" };
            return r.send(if exists { 200 } else { 404 }, "", b"").is_ok();
        }
    }

    let body = match conn.read_body(head, http::MAX_BODY) {
        Ok(b) => b,
        Err(e) => {
            let mut r = http::Response { out: conn.writer(), keep_alive: false, extra, head_only: false };
            let _ = r.json(413, &json!({ "error": e.to_string() }));
            return false;
        }
    };
    // $VKLLM_LOG_REQUESTS: print each request (for debugging clients).
    if std::env::var_os("VKLLM_LOG_REQUESTS").is_some() {
        let text = String::from_utf8_lossy(&body);
        let shown: String = text.chars().take(4000).collect();
        eprintln!("--> {method} {path} {shown}{}", if text.len() > shown.len() { " …" } else { "" });
    }
    let mut reply = Reply { resp: http::Response { out: conn.writer(), keep_alive, extra, head_only: method == "HEAD" } };
    let is_v1 = path.starts_with("/v1/");
    let parse = |body: &[u8]| -> Result<Value, ApiError> {
        if body.is_empty() {
            return Ok(json!({}));
        }
        serde_json::from_slice(body).map_err(|e| ApiError::bad(format!("invalid JSON: {e}")))
    };
    let req = match (method, path) {
        ("POST", _) | ("DELETE", _) => match parse(&body) {
            Ok(v) => v,
            Err(e) => {
                let r = if is_v1 { reply.json(400, &openai::error_body(&e)) } else { reply.error(&e) };
                return r.is_ok();
            }
        },
        _ => json!({}),
    };
    let respond = |reply: &mut Reply, r: Result<Value, ApiError>| -> std::io::Result<()> {
        match r {
            Ok(v) => reply.json(200, &v),
            Err(e) if is_v1 => reply.json(e.status, &openai::error_body(&e)),
            Err(e) => reply.error(&e),
        }
    };
    let result = match (method, path) {
        ("GET" | "HEAD", "/") => reply.text(200, "Ollama is running"),
        ("GET" | "HEAD", "/api/version") => reply.json(200, &version_info()),
        ("GET" | "HEAD", "/api/tags") => respond(&mut reply, ollama::tags(srv)),
        ("GET" | "HEAD", "/api/ps") => reply.json(200, &ollama::ps(srv)),
        ("POST", "/api/show") => respond(&mut reply, ollama::show(srv, &req)),
        ("POST", "/api/pull") => ollama::pull(srv, &req, &mut reply),
        ("POST", "/api/push") => reply.error(&ApiError { status: 501, msg: "push is not supported".into() }),
        ("POST", "/api/create") => ollama::create(srv, &req, &mut reply),
        ("POST", "/api/copy") => match ollama::copy(srv, &req) {
            Ok(()) => reply.json(200, &json!({})),
            Err(e) => reply.error(&e),
        },
        ("DELETE", "/api/delete") => match ollama::delete(srv, &req) {
            Ok(()) => reply.json(200, &json!({})),
            Err(e) => reply.error(&e),
        },
        ("POST", "/api/generate") => ollama::generate(srv, &req, &mut reply),
        ("POST", "/api/chat") => ollama::chat(srv, &req, &mut reply),
        ("POST", "/api/embed") => respond(&mut reply, ollama::embed(srv, &req, false)),
        ("POST", "/api/embeddings") => respond(&mut reply, ollama::embed(srv, &req, true)),
        ("POST", "/v1/chat/completions") => openai::chat_completions(srv, &req, &mut reply),
        ("POST", "/v1/completions") => openai::completions(srv, &req, &mut reply),
        ("POST", "/v1/embeddings") => openai::embeddings(srv, &req, &mut reply),
        ("GET", "/v1/models") => respond(&mut reply, openai::models(srv)),
        ("GET", p) if p.starts_with("/v1/models/") => respond(&mut reply, openai::model(srv, &p["/v1/models/".len()..])),
        (_, "/" | "/api/version" | "/api/tags" | "/api/ps" | "/api/show" | "/api/pull" | "/api/push" | "/api/create" | "/api/copy"
            | "/api/delete" | "/api/generate" | "/api/chat" | "/api/embed" | "/api/embeddings" | "/v1/chat/completions"
            | "/v1/completions" | "/v1/embeddings" | "/v1/models") => reply.text(405, "405 method not allowed"),
        _ => reply.text(404, "404 page not found"),
    };
    result.is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_info_names_license_and_source() {
        let v = version_info();
        assert_eq!(v["version"], OLLAMA_VERSION);
        assert_eq!(v["vkllm"], env!("CARGO_PKG_VERSION"));
        assert_eq!(v["license"], "AGPL-3.0-or-later");
        assert!(v["source"].as_str().is_some_and(|s| s.starts_with("https://")), "{v}");
    }
}
