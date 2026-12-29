//! The folder the logs are in: their names, which are kept, and how the run
//! of each ended.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::{CRASHED, ENDED, FAILED, system};

/// How many logs are kept: the newest this many, and of the older ones the
/// newest this many with a crash in them. The rest are deleted when a new log
/// is created, except those of programs that still run.
pub const KEEP: usize = 10;

/// The folder logs are written to: `$VKLLM_LOGS`, else
/// `%LOCALAPPDATA%\vkllm\logs` on Windows, else `$XDG_STATE_HOME/vkllm/logs`
/// (`~/.local/state/vkllm/logs`). `None` if `$VKLLM_LOGS` is `0`, which turns
/// logs off, or if there is no such folder on this system.
pub fn dir() -> Option<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(d) = var("VKLLM_LOGS") {
        return (d.as_os_str() != "0").then(|| std::path::absolute(&d).unwrap_or(d));
    }
    let base = if cfg!(windows) { var("LOCALAPPDATA") } else { var("XDG_STATE_HOME").or_else(|| Some(std::env::home_dir()?.join(".local/state"))) };
    Some(base?.join("vkllm").join("logs"))
}

/// The name of a log: `vkllm-<date>-<time>-<run>-<process id>.log`, in UTC,
/// so that names sort by age.
pub(crate) fn name(run: &str, now: SystemTime) -> String {
    let (y, mo, d, h, mi, s) = system::utc(now);
    format!("vkllm-{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}-{run}-{}.log", std::process::id())
}

/// The process id in a log's name; `None` for any other file, which is then
/// left alone whatever folder `$VKLLM_LOGS` names.
fn pid(name: &str) -> Option<u32> {
    let mut parts = name.strip_prefix("vkllm-")?.strip_suffix(".log")?.split('-');
    let digits = |p: Option<&str>, n: usize| p.is_some_and(|p| p.len() == n && p.bytes().all(|b| b.is_ascii_digit()));
    if !digits(parts.next(), 8) || !digits(parts.next(), 6) {
        return None;
    }
    parts.next()?;
    parts.next()?.parse().ok().filter(|_| parts.next().is_none())
}

/// How the run of a log ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// There is a crash in it (a server may have gone on after it).
    Crashed,
    /// It stopped with an error.
    Failed,
    /// It ended as it should, or was stopped by the user.
    Ended,
    /// It is still running.
    Running,
    /// It just stops: the process was killed, or the computer went down.
    Cut,
}

impl End {
    /// As `vkllm logs` shows it.
    pub fn describe(self) -> &'static str {
        match self {
            End::Crashed => "crashed",
            End::Failed => "stopped with an error",
            End::Ended => "ended normally",
            End::Running => "still running",
            End::Cut => "cut off (killed, or the computer went down)",
        }
    }
}

/// A log in the folder.
#[derive(Debug, Clone)]
pub struct LogFile {
    pub path: PathBuf,
    pub modified: SystemTime,
    /// Bytes.
    pub size: u64,
    pub end: End,
}

/// The logs in `dir`, newest first.
pub fn list(dir: &Path) -> Vec<LogFile> {
    let entry = |(path, pid): (PathBuf, u32)| {
        let meta = fs::metadata(&path).ok()?;
        let end = end(&fs::read(&path).ok()?, || running(&path, pid));
        Some(LogFile { modified: meta.modified().ok()?, size: meta.len(), end, path })
    };
    paths(dir).into_iter().filter_map(entry).collect()
}

/// The logs in `dir` with their process ids, newest first.
fn paths(dir: &Path) -> Vec<(PathBuf, u32)> {
    let mut all: Vec<(PathBuf, u32)> =
        fs::read_dir(dir).into_iter().flatten().flatten().filter_map(|e| Some((e.path(), pid(e.file_name().to_str()?)?))).collect();
    all.sort_by(|a, b| b.0.cmp(&a.0));
    all
}

/// Reads off how a run ended. Only lines that start with a time count, so
/// that no other text can pass for one.
fn end(log: &[u8], running: impl FnOnce() -> bool) -> End {
    let text = String::from_utf8_lossy(log);
    let marks = || text.lines().filter_map(|l| l.strip_prefix('[')?.split_once("] ").map(|(_, m)| m));
    if marks().any(|m| m.starts_with(CRASHED)) {
        return End::Crashed;
    }
    match marks().last() {
        Some(m) if m.starts_with(FAILED) => End::Failed,
        Some(m) if m.starts_with(ENDED) => End::Ended,
        _ if running() => End::Running,
        _ => End::Cut,
    }
}

/// Whether the process that writes the log at `path` still runs.
#[cfg(unix)]
fn running(_path: &Path, pid: u32) -> bool {
    // SAFETY: signal 0 only checks whether the process exists.
    let found = unsafe { libc::kill(pid as libc::pid_t, 0) } == 0;
    found || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// Whether the process that writes the log at `path` still runs: a file that
/// is open elsewhere can't be opened for one's own use alone.
#[cfg(windows)]
fn running(path: &Path, _pid: u32) -> bool {
    use std::os::windows::fs::OpenOptionsExt;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    fs::File::options().read(true).share_mode(0).open(path).is_err_and(|e| e.raw_os_error() == Some(ERROR_SHARING_VIOLATION))
}

/// Deletes old logs, to leave room for a new one (see [`KEEP`]).
pub(crate) fn prune(dir: &Path) {
    let mut crashes = 0;
    for (path, pid) in paths(dir).into_iter().skip(KEEP - 1) {
        if running(&path, pid) {
            continue;
        }
        if fs::read(&path).is_ok_and(|log| end(&log, || false) == End::Crashed) {
            crashes += 1;
            if crashes <= KEEP {
                continue;
            }
        }
        let _ = fs::remove_file(path);
    }
}

/// Cuts lines out of the middle of the log at `path`: the first `head` bytes
/// and the last `tail` stay, to whole lines. Returns the new size.
pub(crate) fn shorten(path: &Path, head: usize, tail: usize) -> std::io::Result<u64> {
    let log = fs::read(path)?;
    // The end of the last whole line in `log[..i]`.
    let line = |i: usize| log[..i.min(log.len())].iter().rposition(|&b| b == b'\n').map_or(0, |p| p + 1);
    let (head, tail) = (line(head), line(log.len().saturating_sub(tail)));
    if head >= tail {
        return Ok(log.len() as u64);
    }
    let gap = format!("... {} bytes of older lines were taken out here ...\n", tail - head);
    let new = [&log[..head], gap.as_bytes(), &log[tail..]].concat();
    fs::write(path, &new)?;
    Ok(new.len() as u64)
}

/// The log of the process `pid`, if it has written one.
pub fn of(pid: u32) -> Option<PathBuf> {
    paths(&dir()?).into_iter().find(|(_, p)| *p == pid).map(|(path, _)| path)
}

/// Ends the log of the process `pid`, which this one has stopped, with the
/// reason `why`: a process that is killed can't do that itself.
pub fn stopped(pid: u32, why: &str) {
    if let Some(path) = of(pid)
        && let Ok(mut f) = fs::File::options().append(true).open(path)
    {
        let _ = writeln!(f, "[{:>10}] {ENDED}: {why}", "-");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty folder of its own for a test.
    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vkllm-runlog-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn only_logs_are_taken_for_logs() {
        assert_eq!(pid(&name("serve", SystemTime::now())), Some(std::process::id()));
        assert_eq!(pid("vkllm-20261229-181823-ui-77.log"), Some(77));
        for other in ["notes.log", "vkllm-ui.log", "vkllm-20261229-181823-serve.log", "vkllm-2026-181823-serve-1.log", "vkllm-20261229-181823-serve-1.txt"] {
            assert_eq!(pid(other), None, "{other}");
        }
    }

    #[test]
    fn tells_how_a_run_ended() {
        let is = |log: &str| end(log.as_bytes(), || false);
        assert_eq!(is("top\n\n[     0.001] loading\n[     0.002] *** ended normally\n"), End::Ended);
        assert_eq!(is("[     0.002] *** failed: no memory\n             because\n"), End::Failed);
        assert_eq!(is("[     0.002] *** crashed: panic\n             0: main\n[     9.000] loading\n[    10.000] *** ended normally\n"), End::Crashed);
        assert_eq!(is("[     0.001] loading\n"), End::Cut);
        assert_eq!(is("[     0.001] loading x*** crashed\n             *** crashed\n"), End::Cut);
        assert_eq!(end(b"[     0.001] loading\n", || true), End::Running);
    }

    #[test]
    fn keeps_new_logs_and_older_crashes() {
        let d = folder("prune");
        // A process id that is never in use.
        let log = |i: usize| d.join(format!("vkllm-20260101-{i:06}-run-{}.log", i32::MAX));
        for i in 0..40 {
            let text = if i % 2 == 0 { "[     1.000] *** crashed: x\n" } else { "[     1.000] *** ended normally\n" };
            fs::write(log(i), text).unwrap();
        }
        fs::write(d.join("other.log"), "mine").unwrap();
        fs::write(d.join(format!("vkllm-20250101-000000-serve-{}.log", std::process::id())), "[     1.000] loading\n").unwrap();
        prune(&d);
        let left: Vec<usize> = (0..40).filter(|&i| log(i).exists()).collect();
        // The newest nine (the new log is the tenth), and ten crashes before them.
        let expected: Vec<usize> = (0..31).filter(|i| i % 2 == 0).skip(6).chain(31..40).collect();
        assert_eq!(left, expected);
        assert!(d.join("other.log").exists());
        assert_eq!(list(&d).last().unwrap().end, End::Running);
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_shortened_log_keeps_both_ends() {
        let d = folder("shorten");
        let path = d.join("a.log");
        let lines: Vec<String> = (0..1000).map(|i| format!("line {i}\n")).collect();
        fs::write(&path, lines.concat()).unwrap();
        let size = shorten(&path, 100, 200).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(size, text.len() as u64);
        assert!(text.len() < 400 && text.starts_with("line 0\nline 1\n") && text.ends_with("line 998\nline 999\n"), "{text}");
        assert!(text.lines().all(|l| l.starts_with("line ") || l.starts_with("... ")), "{text}");
        // Nothing to take out.
        assert_eq!(shorten(&path, 1 << 20, 1 << 20).unwrap(), size);
        fs::remove_dir_all(d).unwrap();
    }
}
