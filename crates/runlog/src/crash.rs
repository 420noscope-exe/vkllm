//! Writing a crash to the log: Rust panics here, crashes in native code (the
//! graphics driver, mostly) in one module for each kind of system.
//!
//! A program that crashed in native code may hold any lock and have a broken
//! heap, so the code that runs then allocates nothing, locks nothing and
//! writes to the file itself: what it needs is prepared by [`watch`] and
//! [`opened`].

use std::backtrace::Backtrace;
use std::fmt::{self, Write as _};
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::{CRASHED, ISSUES, Log, scrub::panic_message};

#[cfg(unix)]
use unix as native;
#[cfg(windows)]
use windows as native;

/// Starts writing crashes to `log`.
pub(crate) fn watch(log: &'static Log) {
    let print = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        print(info);
        let thread = std::thread::current();
        let place = info.location().map_or("an unknown place".into(), |l| l.to_string());
        let payload = info.payload();
        let message = payload.downcast_ref::<&str>().copied().or_else(|| payload.downcast_ref::<String>().map(String::as_str));
        let message = message.map_or("(no message)".into(), panic_message);
        let trace = Backtrace::force_capture();
        log.crashed.store(true, Ordering::Relaxed);
        log.write(&format!("{CRASHED}: panic in thread {:?} at {place}: {message}\n{trace}", thread.name().unwrap_or("unnamed")), true);
        // Once is enough: a server can go on and panic again.
        static TOLD: AtomicBool = AtomicBool::new(false);
        if !TOLD.swap(true, Ordering::Relaxed) {
            let _ = std::io::stderr().write_all(told(log, "vkllm hit a bug").as_bytes());
        }
    }));
    #[cfg(any(unix, windows))]
    native::watch(log);
}

/// The log file has been created: crashes in native code go there.
pub(crate) fn opened(file: &std::fs::File) {
    #[cfg(any(unix, windows))]
    native::opened(file);
    #[cfg(not(any(unix, windows)))]
    let _ = file;
}

/// What a crash prints for the user, after the words `what`.
fn told(log: &Log, what: &str) -> String {
    format!(
        "\n{what}. What happened is in this log:\n  {}\nPlease report it, with the log, at {ISSUES}\n\
         (the log has no prompts or replies in it; see \"Reporting a problem\" in the README).\n",
        log.path.display()
    )
}

/// A line put together without allocating; what doesn't fit is dropped.
struct Line {
    bytes: [u8; 256],
    len: usize,
}

impl Line {
    fn new() -> Self {
        Line { bytes: [0; 256], len: 0 }
    }

    /// The start of a crash's first line, as [`Log::write`] writes it.
    fn crash(started: std::time::Instant) -> Self {
        let mut l = Line::new();
        let t = started.elapsed();
        let _ = write!(l, "[{:6}.{:03}] {CRASHED}: ", t.as_secs(), t.subsec_millis());
        l
    }

    fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

impl fmt::Write for Line {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let n = s.len().min(self.bytes.len() - self.len);
        self.bytes[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

/// Most stack frames a crash in native code lists.
const FRAMES: usize = 48;

/// Crashes in native code are signals. Everything called here may be called
/// in a signal handler, except `backtrace` and `dladdr`, which come last,
/// when what matters has been written.
#[cfg(unix)]
mod unix {
    use std::ffi::{CStr, CString, c_int, c_void};
    use std::fmt::Write;
    use std::mem::zeroed;
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::ptr::null_mut;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
    use std::time::Instant;

    use super::{FRAMES, Line};
    use crate::{ENDED, Log};

    /// Signals that mean a crash.
    const CRASHES: [(c_int, &str); 5] = [
        (libc::SIGSEGV, "SIGSEGV, invalid memory access"),
        (libc::SIGBUS, "SIGBUS, memory that can't be read (a file whose drive is gone?)"),
        (libc::SIGILL, "SIGILL, invalid instruction"),
        (libc::SIGFPE, "SIGFPE, arithmetic error"),
        (libc::SIGABRT, "SIGABRT, the program gave up"),
    ];
    /// Signals that stop the program.
    const STOPS: [(c_int, &str); 3] =
        [(libc::SIGINT, "stopped with Ctrl+C"), (libc::SIGTERM, "stopped by SIGTERM"), (libc::SIGHUP, "its terminal was closed")];

    /// The log file, once there is one.
    static FILE: AtomicI32 = AtomicI32::new(-1);
    static READY: OnceLock<Ready> = OnceLock::new();

    /// What the handlers need.
    struct Ready {
        path: CString,
        /// The top of the log if the crash is the first thing in it.
        header: String,
        started: Instant,
        told: String,
        /// What was to happen on each of [`CRASHES`] before: Rust tells a
        /// stack overflow from other invalid memory accesses there.
        before: [libc::sigaction; CRASHES.len()],
    }

    pub fn opened(file: &std::fs::File) {
        FILE.store(file.as_raw_fd(), Ordering::Relaxed);
    }

    pub fn watch(log: &Log) {
        let Ok(path) = CString::new(log.path.as_os_str().as_bytes()) else { return };
        // SAFETY: all-zero bytes are a valid value of this plain C struct.
        let mut before: [libc::sigaction; CRASHES.len()] = unsafe { zeroed() };
        for (old, (sig, _)) in before.iter_mut().zip(CRASHES) {
            // SAFETY: only asks for the current action.
            unsafe { libc::sigaction(sig, std::ptr::null(), old) };
        }
        let ready = Ready { path, header: format!("{}\n\n", crate::system::version(&log.run)), started: log.started, told: super::told(log, "vkllm crashed"), before };
        if READY.set(ready).is_err() {
            return;
        }
        // The first call loads a library, which a handler had better not do.
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        // SAFETY: there is room for the one address asked for.
        unsafe {
            libc::backtrace([null_mut::<c_void>(); 1].as_mut_ptr(), 1);
        }
        // SAFETY: the handlers have the signature `SA_SIGINFO` asks for.
        unsafe {
            let mut act: libc::sigaction = zeroed();
            act.sa_sigaction = crashed as *const () as usize;
            // On the stack Rust sets aside for this: the normal one may have
            // overflowed.
            act.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            for (sig, _) in CRASHES {
                libc::sigaction(sig, &act, null_mut());
            }
            act.sa_sigaction = stopped as *const () as usize;
            for (sig, _) in STOPS {
                let mut old: libc::sigaction = zeroed();
                libc::sigaction(sig, std::ptr::null(), &mut old);
                // `nohup` ignores SIGHUP, and that must stay so.
                if old.sa_sigaction == libc::SIG_DFL {
                    libc::sigaction(sig, &act, null_mut());
                }
            }
        }
    }

    fn write(fd: c_int, bytes: &[u8]) {
        // SAFETY: the pointer and length are those of `bytes`.
        unsafe { libc::write(fd, bytes.as_ptr().cast(), bytes.len()) };
    }

    /// Lets the system deal with `sig` as if there were no handler, once this
    /// one returns.
    fn default(sig: c_int) {
        // SAFETY: both may be called in a signal handler.
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
    }

    extern "C" fn stopped(sig: c_int, _: *mut libc::siginfo_t, _: *mut c_void) {
        let fd = FILE.load(Ordering::Relaxed);
        if let Some(ready) = READY.get()
            && fd >= 0
        {
            let mut l = Line::new();
            let t = ready.started.elapsed();
            let what = STOPS.iter().find(|s| s.0 == sig).map_or("", |s| s.1);
            let _ = writeln!(l, "[{:6}.{:03}] {ENDED}: {what}", t.as_secs(), t.subsec_millis());
            write(fd, l.as_bytes());
        }
        default(sig);
    }

    extern "C" fn crashed(sig: c_int, info: *mut libc::siginfo_t, _: *mut c_void) {
        let Some(ready) = READY.get() else { return default(sig) };
        let mut fd = FILE.load(Ordering::Relaxed);
        if fd < 0 {
            // Nothing was logged until now.
            // SAFETY: the path ends in a NUL.
            fd = unsafe { libc::open(ready.path.as_ptr(), libc::O_WRONLY | libc::O_CREAT | libc::O_APPEND | libc::O_CLOEXEC, 0o644) };
            write(fd, ready.header.as_bytes());
        }
        let i = CRASHES.iter().position(|s| s.0 == sig).unwrap_or(0);
        let mut l = Line::crash(ready.started);
        let _ = write!(l, "{}", CRASHES[i].1);
        // SAFETY: the system passes valid information about the signal.
        let (code, address) = unsafe { ((*info).si_code, (*info).si_addr()) };
        // Positive codes: the program did it, no other process sent the signal.
        if code > 0 && sig != libc::SIGABRT {
            let _ = write!(l, " at address {address:p}");
        }
        #[cfg(target_os = "linux")]
        {
            let mut name = [0u8; 16];
            // SAFETY: the name takes at most 16 bytes, with its NUL.
            unsafe { libc::prctl(libc::PR_GET_NAME, name.as_mut_ptr()) };
            if let Some(name) = CStr::from_bytes_until_nul(&name).ok().and_then(|n| n.to_str().ok()) {
                let _ = write!(l, ", thread {name:?}");
            }
        }
        let _ = l.write_str("\n");
        write(fd, l.as_bytes());
        // Rust's handler ends a stack overflow with SIGABRT, which comes here again.
        static TOLD: AtomicBool = AtomicBool::new(false);
        if !TOLD.swap(true, Ordering::Relaxed) {
            write(libc::STDERR_FILENO, ready.told.as_bytes());
        }
        if code > 0 && sig != libc::SIGABRT {
            // The instruction runs, and fails, again when this returns: then
            // Rust's handler looks for a stack overflow, and after it the
            // system ends the program, with a core dump where those are on.
            // SAFETY: this is the action the signal had before.
            unsafe { libc::sigaction(sig, &ready.before[i], null_mut()) };
        } else {
            default(sig);
        }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        frames(fd);
    }

    /// Lists the stack as `library+offset`. The library shows whose code
    /// crashed, and `addr2line` finds the function in a vkllm built the same.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn frames(fd: c_int) {
        let mut stack = [null_mut::<c_void>(); FRAMES];
        // SAFETY: there is room for as many addresses as asked for.
        let n = unsafe { libc::backtrace(stack.as_mut_ptr(), FRAMES as c_int) };
        for (i, &address) in stack.iter().take(n.max(0) as usize).enumerate() {
            // SAFETY: all-zero bytes are a valid value of this plain C struct.
            let mut lib: libc::Dl_info = unsafe { zeroed() };
            let mut l = Line::new();
            // SAFETY: `dladdr` takes any address, and the name it returns
            // lives as long as the library is loaded.
            let name = unsafe { (libc::dladdr(address, &mut lib) != 0 && !lib.dli_fname.is_null()).then(|| CStr::from_ptr(lib.dli_fname)) };
            // Without the folder, which can hold the user's name.
            let name = name.and_then(|n| n.to_bytes().rsplit(|&b| b == b'/').next()).and_then(|n| std::str::from_utf8(n).ok());
            let _ = match name {
                Some(name) => writeln!(l, "             {i:4}: {name}+{:#x}", address as usize - lib.dli_fbase as usize),
                None => writeln!(l, "             {i:4}: {address:p}"),
            };
            write(fd, l.as_bytes());
        }
    }
}

/// Crashes in native code are exceptions that nothing handles.
#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::fmt::Write;
    use std::os::windows::io::AsRawHandle;
    use std::ptr::null_mut;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicPtr, Ordering};

    use super::{FRAMES, Line};
    use crate::{ENDED, Log};

    /// The log file, once there is one.
    static FILE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static READY: OnceLock<Ready> = OnceLock::new();

    /// What the handlers need.
    struct Ready {
        log: &'static Log,
        told: String,
    }

    /// `EXCEPTION_RECORD`.
    #[repr(C)]
    struct Record {
        code: u32,
        flags: u32,
        next: *mut Record,
        address: *mut c_void,
        parameters: u32,
        information: [usize; 15],
    }

    /// `EXCEPTION_POINTERS`.
    #[repr(C)]
    struct Pointers {
        record: *const Record,
        context: *mut c_void,
    }

    type Filter = unsafe extern "system" fn(*const Pointers) -> i32;
    type ConsoleHandler = unsafe extern "system" fn(u32) -> i32;

    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    /// Takes an address in the module instead of its name, and doesn't keep it loaded.
    const FROM_ADDRESS_UNCHANGED: u32 = 4 | 2;
    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetUnhandledExceptionFilter(filter: Option<Filter>) -> Option<Filter>;
        fn SetConsoleCtrlHandler(handler: Option<ConsoleHandler>, add: i32) -> i32;
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn WriteFile(file: *mut c_void, bytes: *const u8, len: u32, written: *mut u32, overlapped: *mut c_void) -> i32;
        fn RtlCaptureStackBackTrace(skip: u32, count: u32, stack: *mut *mut c_void, hash: *mut u32) -> u16;
        fn GetModuleHandleExW(flags: u32, address: *const c_void, module: *mut *mut c_void) -> i32;
        fn GetModuleFileNameW(module: *mut c_void, name: *mut u16, len: u32) -> u32;
    }

    pub fn opened(file: &std::fs::File) {
        FILE.store(file.as_raw_handle(), Ordering::Relaxed);
    }

    pub fn watch(log: &'static Log) {
        if READY.set(Ready { log, told: super::told(log, "vkllm crashed") }).is_ok() {
            // SAFETY: both handlers have the signatures asked for.
            unsafe {
                SetUnhandledExceptionFilter(Some(crashed));
                SetConsoleCtrlHandler(Some(stopped), 1);
            }
        }
    }

    fn write(file: *mut c_void, bytes: &[u8]) {
        let mut written = 0;
        // SAFETY: the pointer and length are those of `bytes`.
        unsafe { WriteFile(file, bytes.as_ptr(), bytes.len() as u32, &mut written, null_mut()) };
    }

    /// Ctrl+C, or the console window is closed. Runs on a thread of its own,
    /// so it can log as usual.
    unsafe extern "system" fn stopped(event: u32) -> i32 {
        if let Some(ready) = READY.get()
            && !FILE.load(Ordering::Relaxed).is_null()
        {
            let what = if event <= 1 { "stopped with Ctrl+C" } else { "its console window was closed" };
            ready.log.write(&format!("{ENDED}: {what}"), false);
        }
        // Not handled: the program ends as it would have.
        0
    }

    unsafe extern "system" fn crashed(info: *const Pointers) -> i32 {
        let Some(ready) = READY.get() else { return EXCEPTION_CONTINUE_SEARCH };
        if FILE.load(Ordering::Relaxed).is_null() {
            // Nothing was logged until now. This allocates, which can fail
            // here; there would be no log otherwise.
            ready.log.write("(first line)", true);
        }
        let file = FILE.load(Ordering::Relaxed);
        // SAFETY: the system passes valid information about the exception.
        let (code, address, kind, at) = unsafe {
            let r = &*(*info).record;
            (r.code, r.address, r.information[0], r.information[1])
        };
        let mut l = Line::crash(ready.log.started);
        let _ = match code {
            0xC000_0005 => write!(l, "invalid memory access ({} address {at:#x})", ["reading", "writing"].get(kind).unwrap_or(&"running")),
            0xC000_0006 => write!(l, "memory that can't be read (a file whose drive is gone?)"),
            0xC000_001D => write!(l, "invalid instruction"),
            0xC000_00FD => write!(l, "stack overflow"),
            _ => write!(l, "exception"),
        };
        let _ = write!(l, ", code {code:#x}, in ");
        module(&mut l, address);
        write(file, l.as_bytes());
        // SAFETY: only asks for a handle.
        write(unsafe { GetStdHandle(STD_ERROR_HANDLE) }, ready.told.as_bytes());

        // The stack from here on, which has the crash some frames further up.
        let mut stack = [null_mut::<c_void>(); FRAMES];
        // SAFETY: there is room for as many addresses as asked for.
        let n = unsafe { RtlCaptureStackBackTrace(0, FRAMES as u32, stack.as_mut_ptr(), null_mut()) };
        for (i, &address) in stack.iter().take(n as usize).enumerate() {
            let mut l = Line::new();
            let _ = write!(l, "             {i:4}: ");
            module(&mut l, address);
            write(file, l.as_bytes());
        }
        // The program ends as it would have.
        EXCEPTION_CONTINUE_SEARCH
    }

    /// Adds `library+offset` for an address, and ends the line.
    fn module(l: &mut Line, address: *mut c_void) {
        let mut base = null_mut();
        let mut path = [0u16; 260];
        // SAFETY: any address may be asked about; `path` has the length given.
        let len = unsafe {
            if GetModuleHandleExW(FROM_ADDRESS_UNCHANGED, address, &mut base) == 0 {
                let _ = writeln!(l, "{address:p}");
                return;
            }
            GetModuleFileNameW(base, path.as_mut_ptr(), path.len() as u32) as usize
        };
        // Without the folder, which can hold the user's name.
        let path = &path[..len.min(path.len())];
        let name = path.rsplit(|&c| c == u16::from(b'\\')).next().unwrap_or(path);
        for c in char::decode_utf16(name.iter().copied()) {
            let _ = l.write_char(c.unwrap_or('?'));
        }
        let _ = writeln!(l, "+{:#x}", address as usize - base as usize);
    }
}
