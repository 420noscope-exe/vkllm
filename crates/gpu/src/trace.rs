//! Crash-proof load tracing: with `$VKLLM_LOAD_TRACE=<file>` set, each
//! [`trace`] call appends one line to that file and flushes it to disk before
//! returning, so the last line survives even if the next GPU operation takes
//! the whole system down (a driver bugcheck). Used around model loading to
//! find which allocation or copy a driver crash happens on. Off (and free)
//! when the variable is unset; slow when set (one disk flush per line).

use std::fs::File;
use std::io::Write;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

struct Sink {
    file: File,
    t0: Instant,
}

fn sink() -> Option<&'static Mutex<Sink>> {
    static SINK: OnceLock<Option<Mutex<Sink>>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = std::env::var_os("VKLLM_LOAD_TRACE")?;
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&path).ok()?;
        Some(Mutex::new(Sink { file, t0: Instant::now() }))
    })
    .as_ref()
}

/// Whether `$VKLLM_LOAD_TRACE` is set (lets callers skip building messages).
pub fn enabled() -> bool {
    sink().is_some()
}

/// Appends `msg()` with the seconds since the first trace line, and flushes
/// the file to disk. Does nothing unless `$VKLLM_LOAD_TRACE` is set; write
/// errors are ignored (tracing must never fail a load).
pub fn trace(msg: impl FnOnce() -> String) {
    let Some(s) = sink() else { return };
    let mut s = s.lock().unwrap_or_else(|e| e.into_inner());
    let line = format!("{:9.3} {}\n", s.t0.elapsed().as_secs_f64(), msg());
    let _ = s.file.write_all(line.as_bytes());
    let _ = s.file.sync_data();
}
