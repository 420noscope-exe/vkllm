//! Crashes programs in every way there is, and reads what their logs say.
//! Each program is this test itself, started again to run only [`child`].

use std::path::PathBuf;
use std::process::{Command, ExitStatus};

use runlog::End;

/// The variable that tells the program how to crash.
const HOW: &str = "RUNLOG_TEST_CRASH";

#[expect(unconditional_recursion)]
fn overflow(n: u64) -> u64 {
    std::hint::black_box([n; 64]);
    overflow(n + 1) + 1
}

fn invalid_access() {
    // SAFETY: none, this is meant to crash.
    unsafe { std::ptr::without_provenance::<u8>(8).read_volatile() };
}

/// The program that crashes; as a test of its own it does nothing.
#[test]
fn child() {
    let Ok(how) = std::env::var(HOW) else { return };
    #[cfg(target_os = "linux")]
    // No core dumps, nor the system's own crash reports.
    // SAFETY: only sets a flag of this process.
    unsafe {
        libc::prctl(libc::PR_SET_DUMPABLE, 0);
    }
    let run = runlog::Run { name: "test".into(), version: "1.2.3".into(), command: "vkllm test".into(), memory: None };
    runlog::start(run);
    if how != "early" {
        runlog::record!("working");
    }
    let named = |f: fn()| std::thread::Builder::new().name("worker".into()).spawn(f).unwrap().join();
    match how.as_str() {
        "ended" => runlog::ended(),
        "failed" => runlog::failed("no memory\nat all"),
        "panic" => panic!("broken for 192.0.2.2:80"),
        "caught" => {
            let _ = std::panic::catch_unwind(|| panic!("in a request"));
            runlog::record!("went on");
            runlog::ended();
        }
        "early" | "access" => invalid_access(),
        "thread" => drop(named(invalid_access)),
        "overflow" => drop(named(|| {
            std::hint::black_box(overflow(0));
        })),
        "abort" => std::process::abort(),
        "exit" => {}
        _ => unreachable!(),
    }
    // Not back to the test harness, which prints and exits by itself.
    std::process::exit(0);
}

/// Runs a program that crashes as `how` says: how it ended, what its log says
/// about that, the log and what it printed.
fn crash(how: &str) -> (ExitStatus, End, String, String) {
    let dir: PathBuf = std::env::temp_dir().join(format!("vkllm-runlog-{how}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child", "--nocapture", "--test-threads=1"])
        .env(HOW, how)
        .env("VKLLM_LOGS", &dir)
        .output()
        .unwrap();
    let logs = runlog::list(&dir);
    assert_eq!(logs.len(), 1, "{how}: {logs:?}");
    let text = std::fs::read_to_string(&logs[0].path).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(text.starts_with("vkllm 1.2.3"), "{how}: {text}");
    (out.status, logs[0].end, text, String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
fn a_run_without_a_crash() {
    let (status, end, text, printed) = crash("ended");
    assert!(status.success() && end == End::Ended && !printed.contains("report"), "{text}{printed}");
    assert_eq!(crash("failed").1, End::Failed);
    // The process is gone, and didn't say why.
    assert_eq!(crash("exit").1, End::Cut);
}

#[test]
fn panics() {
    let (status, end, text, printed) = crash("panic");
    assert!(!status.success());
    assert_eq!(end, End::Crashed);
    assert!(text.contains("] working\n") && text.contains("crashes.rs:") && text.contains("broken for ") && text.contains("crashes::child"), "{text}");
    assert!(!text.contains("192.0"), "{text}");
    assert!(printed.contains("vkllm hit a bug") && printed.contains("/issues/new"), "{printed}");
    let (_, end, text, _) = crash("caught");
    assert_eq!(end, End::Crashed);
    assert!(text.contains("went on"), "{text}");
}

#[test]
#[cfg(any(windows, all(target_os = "linux", target_env = "gnu")))]
fn native_crashes() {
    for how in ["early", "access", "thread", "overflow", "abort"] {
        // `abort` ends a program on Windows without a word to anyone.
        if cfg!(windows) && how == "abort" {
            continue;
        }
        let (status, end, text, printed) = crash(how);
        assert!(!status.success(), "{how}");
        assert_eq!(end, End::Crashed, "{how}: {text}");
        assert_eq!(printed.matches("vkllm crashed").count(), 1, "{how}: {printed}");
        // Stack frames, as library+offset and without the folder.
        assert!(text.lines().last().unwrap().contains("+0x") && !text.contains("/target/"), "{how}: {text}");
        if how == "thread" && cfg!(unix) {
            assert!(text.contains("at address 0x8, thread \"worker\""), "{text}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            // The program still ends as it would have without a log.
            let signal = if matches!(how, "overflow" | "abort") { libc::SIGABRT } else { libc::SIGSEGV };
            assert_eq!(status.signal(), Some(signal), "{how}");
            assert_eq!(printed.contains("has overflowed its stack"), how == "overflow", "{how}: {printed}");
        }
    }
}
