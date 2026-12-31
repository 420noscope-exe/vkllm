//! The top of a log: what ran, and on what system.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::{Run, plain, scrub};

/// Year, month and day (UTC) of a day counted from 1970-01-01.
pub fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// `t` in UTC as (year, month, day, hour, minute, second).
pub(crate) fn utc(t: SystemTime) -> (i64, u32, u32, u64, u64, u64) {
    let secs = t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (y, m, d) = civil((secs / 86400) as i64);
    (y, m, d, secs % 86400 / 3600, secs % 3600 / 60, secs % 60)
}

/// The first line of a log.
pub(crate) fn version(run: &Run) -> String {
    format!("vkllm {}, {} build", run.version, if cfg!(debug_assertions) { "debug" } else { "release" })
}

/// The lines a log starts with.
pub(crate) fn header(run: &Run, now: SystemTime) -> String {
    let (y, mo, d, h, mi, s) = utc(now);
    let gb = |b: u64| b as f64 / 1e9;
    let memory = run.memory.map_or("unknown".to_owned(), |(all, free)| format!("{:.1} GB, {:.1} GB available", gb(all), gb(free)));
    let threads = std::thread::available_parallelism().map_or(0, |n| n.get());
    let lines = [
        version(run),
        format!("command: {}", run.command),
        format!("started: {y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02} UTC"),
        format!("system: {} {}", os(), std::env::consts::ARCH),
        format!("processor: {}, {threads} threads", cpu().unwrap_or_else(|| "unknown".into())),
        format!("memory: {memory}"),
        format!("variables: {}", variables(std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.to_string_lossy().into_owned()))))),
        "Prompts, replies and images are not logged, and home folders, user names and addresses are replaced.".into(),
        "Please still read this file before you post it. Times are seconds since the start.".into(),
    ];
    scrub(&lines.join("\n")) + "\n\n"
}

/// The variables that change what vkllm does: with their values where those
/// are [`plain`], else only that they are set.
fn variables(all: impl Iterator<Item = (String, String)>) -> String {
    let mut set: Vec<String> = all
        .filter(|(k, _)| ["VKLLM_", "OLLAMA_"].iter().any(|p| k.starts_with(p)))
        .map(|(k, v)| if plain(&v) { format!("{k}={v}") } else { format!("{k} (set)") })
        .collect();
    set.sort();
    if set.is_empty() { "none set".into() } else { set.join(", ") }
}

/// The system's name and version, e.g. `Ubuntu 24.04.3 LTS, Linux 6.8.0-90-generic`.
#[cfg(not(windows))]
fn os() -> String {
    let read = |path: &str| std::fs::read_to_string(path).unwrap_or_default();
    let release = read("/etc/os-release");
    let name = release.lines().find_map(|l| l.strip_prefix("PRETTY_NAME=")).map(|v| v.trim_matches('"').to_owned());
    let kernel = format!("{} {}", if cfg!(target_os = "linux") { "Linux" } else { std::env::consts::OS }, read("/proc/sys/kernel/osrelease").trim());
    match name {
        Some(n) => format!("{n}, {}", kernel.trim()),
        None => kernel.trim().to_owned(),
    }
}

/// The system's name and version, e.g. `Windows 10.0.26100`.
#[cfg(windows)]
fn os() -> String {
    /// `OSVERSIONINFOW`.
    #[repr(C)]
    struct Version {
        size: u32,
        major: u32,
        minor: u32,
        build: u32,
        platform: u32,
        service_pack: [u16; 128],
    }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        // Unlike `GetVersionExW` it doesn't answer "Windows 8" to programs
        // without a manifest.
        fn RtlGetVersion(version: *mut Version) -> i32;
    }
    let mut v = Version { size: size_of::<Version>() as u32, major: 0, minor: 0, build: 0, platform: 0, service_pack: [0; 128] };
    // SAFETY: `v` is an OSVERSIONINFOW with its size filled in.
    unsafe { RtlGetVersion(&mut v) };
    format!("Windows {}.{}.{}", v.major, v.minor, v.build)
}

/// The processor's name, where the system tells it without asking around.
fn cpu() -> Option<String> {
    if cfg!(windows) {
        return std::env::var("PROCESSOR_IDENTIFIER").ok();
    }
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let name = info.lines().find(|l| l.starts_with("model name"))?.split_once(':')?.1;
    Some(name.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variables_show_only_plain_values() {
        let vars = [("PATH", "/bin"), ("VKLLM_INT8", "0"), ("VKLLM_UI_PROMPT", "a secret"), ("OLLAMA_HOST", "192.0.2.2"), ("HF_TOKEN", "hf_x")];
        let vars = vars.iter().map(|(k, v)| (k.to_string(), v.to_string()));
        assert_eq!(variables(vars), "OLLAMA_HOST (set), VKLLM_INT8=0, VKLLM_UI_PROMPT (set)");
        assert_eq!(variables(std::iter::empty()), "none set");
    }

    #[test]
    fn dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(19_782), (2024, 2, 29));
        assert_eq!(utc(UNIX_EPOCH + std::time::Duration::from_secs(86400 * 365 + 3661)), (1971, 1, 1, 1, 1, 1));
    }
}
