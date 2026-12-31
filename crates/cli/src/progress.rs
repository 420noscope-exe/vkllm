//! Terminal progress output.

use std::io::Write;
use std::time::{Instant, SystemTime};

pub fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1000.0 && u < UNITS.len() - 1 {
        v /= 1000.0;
        u += 1;
    }
    if u == 0 { format!("{n} B") } else { format!("{v:.1} {}", UNITS[u]) }
}

pub fn ago(t: SystemTime) -> String {
    let s = SystemTime::now().duration_since(t).map(|d| d.as_secs()).unwrap_or(0);
    match s {
        0..60 => "just now".into(),
        60..3600 => format!("{} minutes ago", s / 60),
        3600..86400 => format!("{} hours ago", s / 3600),
        _ => format!("{} days ago", s / 86400),
    }
}

/// Renders `registry::Progress` updates (downloads, and files read by `link`)
/// like `ollama pull` does.
#[derive(Default)]
pub struct PullProgress {
    current: Option<String>,
    start: Option<(Instant, u64)>,
}

impl PullProgress {
    pub fn update(&mut self, p: &registry::Progress) {
        let mut err = std::io::stderr().lock();
        if p.digest.is_none() && p.total == 0 {
            if self.current.take().is_some() {
                let _ = writeln!(err);
            }
            let _ = writeln!(err, "{}", p.status);
            return;
        }
        if self.current.as_deref() != Some(p.status.as_str()) {
            if self.current.is_some() {
                let _ = writeln!(err);
            }
            self.current = Some(p.status.clone());
            self.start = Some((Instant::now(), p.completed));
        }
        let pct = if p.total > 0 { p.completed as f64 * 100.0 / p.total as f64 } else { 100.0 };
        let rate = self.start.map(|(t, c0)| {
            let secs = t.elapsed().as_secs_f64();
            if secs > 0.5 { (p.completed - c0) as f64 / secs } else { 0.0 }
        });
        let rate = match rate {
            Some(r) if r > 0.0 => format!("  {}/s", human_bytes(r as u64)),
            _ => String::new(),
        };
        let _ = write!(
            err,
            "\r{}: {:>5.1}%  {} / {}{rate}   ",
            p.status,
            pct,
            human_bytes(p.completed),
            human_bytes(p.total)
        );
        let _ = err.flush();
    }

    pub fn finish(&mut self) {
        if self.current.take().is_some() {
            eprintln!();
        }
    }
}
