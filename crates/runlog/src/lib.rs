//! The log file of a run, for bug reports.
//!
//! A program calls [`start`] once. From then on [`note!`] prints a line to
//! standard error and adds it to the log, [`record!`] adds a line without
//! printing it, and a crash adds itself:
//!
//! * a Rust panic, with its backtrace, on any thread, also when the program
//!   goes on (the server catches a panic inside a request);
//! * a crash in native code, which with vkllm mostly means the graphics
//!   driver: the signal on Linux, the exception on Windows, with the library
//!   and offset of each stack frame.
//!
//! Every line is written to the file as it comes, so the log of a process
//! that was killed holds everything up to then.
//!
//! The file is created by its first line, so commands that log nothing leave
//! none behind. It starts with the version, the command, the system and the
//! `VKLLM_…` and `OLLAMA_…` variables that are set. A log stays under
//! [`MAX_BYTES`]; how many are kept is described at [`KEEP`].
//!
//! # What must not be in it
//!
//! People attach the file to a public issue. **Never log prompts, replies,
//! images, request bodies or keys**: use `eprintln!` for output that shows
//! them, such as `$VKLLM_DEBUG_PROMPT`'s. Every line also goes through
//! [`scrub`], which takes out what gets into messages by itself: home folders
//! and user names in paths, network addresses, tokens and the signed part of
//! download links.

mod crash;
mod files;
mod scrub;
mod system;

use std::fmt::Arguments;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime};

pub use files::{End, KEEP, LogFile, dir, list, of, stopped};
pub use scrub::{hide, plain, scrub};
pub use system::civil;

/// Largest log in bytes (GitHub takes attachments up to 25 MB). A log that
/// reaches it loses its middle: the start, with the system and the devices,
/// and the newest half stay. After a crash nothing is taken out any more, and
/// the log takes only further crashes once it is full.
pub const MAX_BYTES: u64 = 4 << 20;

/// How much of the start a shortened log keeps.
const HEAD_BYTES: usize = 16 << 10;

/// The start of the line a crash writes, after the time.
pub(crate) const CRASHED: &str = "*** crashed";
/// The start of the last line of a run that ended with an error.
pub(crate) const FAILED: &str = "*** failed";
/// The start of the last line of a run that ended as it should.
pub(crate) const ENDED: &str = "*** ended";

/// Where users report problems: the issue forms of the workspace's
/// `repository`.
pub const ISSUES: &str = concat!(env!("CARGO_PKG_REPOSITORY"), "/issues/new/choose");

/// What a log says about the program at its top.
pub struct Run {
    /// Short name of what runs, for the file's name: `serve`, `run`, `ui`.
    pub name: String,
    /// Version, with the commit where it is known.
    pub version: String,
    /// The command as it may be published: without prompts and the like
    /// (see [`plain`]).
    pub command: String,
    /// Total and available system memory in bytes.
    pub memory: Option<(u64, u64)>,
}

struct Log {
    path: PathBuf,
    run: Run,
    started: Instant,
    /// `started`, as the clock showed it.
    date: SystemTime,
    out: Mutex<Out>,
    /// A crash is in the log.
    crashed: AtomicBool,
}

/// The file, from the first line on.
#[derive(Default)]
struct Out {
    file: Option<File>,
    size: u64,
    /// It couldn't be created, or it is full: nothing more is written.
    closed: bool,
}

static LOG: OnceLock<Log> = OnceLock::new();

/// Sets up the log of this process and starts watching for crashes. The file
/// is created when there is something to write. Without a folder for it
/// ([`dir`]) this does nothing, and [`note!`] only prints.
///
/// Call it once, before other threads start.
pub fn start(run: Run) {
    let Some(dir) = dir() else { return };
    // A crash before the first line can't create folders any more.
    let _ = std::fs::create_dir_all(&dir);
    let date = SystemTime::now();
    let path = dir.join(files::name(&run.name, date));
    let log = Log { path, run, started: Instant::now(), date, out: Mutex::default(), crashed: AtomicBool::new(false) };
    if LOG.set(log).is_ok()
        && let Some(log) = LOG.get()
    {
        crash::watch(log);
    }
}

/// Prints a line to standard error and adds it to the log, like `eprintln!`
/// for what is worth having in a bug report. Not for anything private: see
/// the [crate's documentation](crate).
#[macro_export]
macro_rules! note {
    ($($arg:tt)*) => { $crate::note(::std::format_args!($($arg)*)) };
}

/// Adds a line to the log without printing it. Not for anything private: see
/// the [crate's documentation](crate).
#[macro_export]
macro_rules! record {
    ($($arg:tt)*) => { $crate::record(::std::format_args!($($arg)*)) };
}

/// What [`note!`] calls.
#[doc(hidden)]
pub fn note(text: Arguments) {
    if LOG.get().is_none() {
        // As before, which tests capture.
        return eprintln!("{text}");
    }
    record(text);
    // Unlike `eprintln!` this doesn't panic when nobody reads the output any
    // more, as when the window that started the server is gone.
    let _ = writeln!(std::io::stderr(), "{text}");
}

/// What [`record!`] calls.
#[doc(hidden)]
pub fn record(text: Arguments) {
    if let Some(log) = LOG.get() {
        log.write(&text.to_string(), false);
    }
}

/// Has the system write the log to the disk now, so that it survives the
/// whole computer going down. For the moment before something that has done
/// that: loading a model.
pub fn sync() {
    if let Some(log) = LOG.get()
        && let Some(f) = &log.lock().file
    {
        let _ = f.sync_data();
    }
}

/// Ends the log of a run that did what it should.
pub fn ended() {
    end(format_args!("{ENDED} normally"));
}

/// Ends the log of a run that stops with the error `why`.
pub fn failed(why: &str) {
    end(format_args!("{FAILED}: {why}"));
}

/// Writes the last line, if there is a log.
fn end(line: Arguments) {
    if path().is_some() {
        record(line);
    }
}

/// The log file of this process, once something has been written to it.
pub fn path() -> Option<&'static Path> {
    LOG.get().filter(|l| l.lock().file.is_some()).map(|l| l.path.as_path())
}

impl Log {
    fn lock(&self) -> std::sync::MutexGuard<'_, Out> {
        self.out.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Adds `text` with the seconds since the start. Errors are ignored: the
    /// log must never be why something fails. `crash` lines are written even
    /// when the log is full.
    fn write(&self, text: &str, crash: bool) {
        let t = self.started.elapsed().as_secs_f64();
        let line = format!("[{t:10.3}] {}\n", scrub(text).trim_end().replace('\n', "\n             "));
        let mut out = self.lock();
        if out.file.is_none() && !out.closed {
            match self.create() {
                Ok((f, size)) => (out.file, out.size) = (Some(f), size),
                Err(_) => out.closed = true,
            }
        }
        if out.closed && !crash {
            return;
        }
        if out.size + line.len() as u64 > MAX_BYTES && !crash {
            if self.crashed.load(Ordering::Relaxed) {
                out.closed = true;
                self.append(&mut out, "The log is full: only crashes are added from here on.\n");
                return;
            }
            if let Ok(size) = files::shorten(&self.path, HEAD_BYTES, MAX_BYTES as usize / 2) {
                out.size = size;
            }
        }
        self.append(&mut out, &line);
    }

    fn append(&self, out: &mut Out, text: &str) {
        if let Some(f) = &mut out.file
            && f.write_all(text.as_bytes()).is_ok()
        {
            out.size += text.len() as u64;
        }
    }

    /// Creates the file with its header, and deletes logs that are too old.
    /// Returns its size too. The header takes a few milliseconds to put
    /// together, which commands that log nothing are spared.
    fn create(&self) -> std::io::Result<(File, u64)> {
        if let Some(dir) = self.path.parent() {
            files::prune(dir);
        }
        let mut f = File::options().create(true).append(true).open(&self.path)?;
        let header = system::header(&self.run, self.date);
        f.write_all(header.as_bytes())?;
        crash::opened(&f);
        Ok((f, header.len() as u64))
    }
}
