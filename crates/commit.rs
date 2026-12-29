//! Build script of the two programs (`vkllm` and `vkllm-ui`): their version
//! as `$VKLLM_VERSION`, with the commit they are built from, for `--version`
//! and the logs users attach to bug reports. There is no commit when the
//! source isn't a clone of the repository (a downloaded archive).

use std::process::Command;

fn main() {
    let git = |args: &[&str]| {
        let out = Command::new("git").args(args).output().ok().filter(|o| o.status.success())?;
        Some(String::from_utf8(out.stdout).ok()?.trim().to_owned())
    };
    println!("cargo::rerun-if-changed=../commit.rs");
    // Only in vkllm's own repository, not in one that holds a copy of it.
    let own = git(&["rev-parse", "--show-prefix"]).is_some_and(|p| p.starts_with("crates/"));
    let commit = own.then(|| git(&["rev-parse", "--short=9", "HEAD"])).flatten().unwrap_or_default();
    // Changes with every commit and checkout.
    if own && let Some(log) = git(&["rev-parse", "--git-path", "logs/HEAD"]) {
        println!("cargo::rerun-if-changed={log}");
    }
    let version = std::env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let commit = if commit.is_empty() { commit } else { format!(" ({commit})") };
    println!("cargo::rustc-env=VKLLM_VERSION={version}{commit}");
}
