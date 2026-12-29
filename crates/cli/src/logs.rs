//! `vkllm logs`, and what a log says about the command it is of.

use std::ffi::OsStr;

use anyhow::Result;
use clap::parser::ValueSource;
use clap::{ArgMatches, Command};

use crate::progress::{ago, human_bytes};

/// Arguments whose values are shown in a log: names (and files) of models.
/// Values of others are only shown where [`runlog::plain`] says that they
/// give nothing away, so a new argument needs nothing done here.
const SHOWN: [&str; 5] = ["model", "models", "name", "source", "destination"];

/// The command line as it goes into the log: every flag, but `…` for a value
/// that could be private, such as the prompt.
pub fn command_line(cmd: &Command, matches: &ArgMatches) -> String {
    let mut out = cmd.get_name().to_owned();
    for arg in cmd.get_arguments() {
        let id = arg.get_id().as_str();
        if matches.try_contains_id(id).is_err() || matches.value_source(id) != Some(ValueSource::CommandLine) {
            continue;
        }
        if let Some(long) = arg.get_long() {
            out += &format!(" --{long}");
        }
        if !arg.get_action().takes_values() {
            continue;
        }
        let shown = |v: &OsStr| {
            let v = v.to_string_lossy();
            // A model's name has no spaces: this is a prompt without a model.
            let show = runlog::plain(&v) && id != "prompt" || SHOWN.contains(&id) && !v.contains(char::is_whitespace);
            if show { v.into_owned() } else { "…".into() }
        };
        for v in matches.get_raw(id).into_iter().flatten() {
            out += &format!(" {}", shown(v));
        }
    }
    if let Some((name, sub)) = matches.subcommand()
        && let Some(cmd) = cmd.find_subcommand(name)
    {
        out += &format!(" {}", command_line(cmd, sub));
    }
    out
}

/// An error that can quote the conversation, as a chat template's can: it is
/// shown to the user, but not logged.
#[derive(Debug)]
pub struct Quoting(pub anyhow::Error);

impl std::fmt::Display for Quoting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#}", self.0)
    }
}

impl std::error::Error for Quoting {}

/// Why a command failed, as it goes into the log.
pub fn reason(e: &anyhow::Error) -> String {
    match e.downcast_ref::<Quoting>() {
        Some(_) => "the prompt could not be put together (the reason is left out, as it can quote the conversation)".into(),
        None => format!("{e:#}"),
    }
}

/// `vkllm logs`: where the logs are, and how the run of each ended.
pub fn cmd_logs() -> Result<()> {
    let Some(dir) = runlog::dir() else {
        println!("vkllm writes no logs: $VKLLM_LOGS is 0, or there is no folder for them (set $VKLLM_LOGS to one)");
        return Ok(());
    };
    println!("log folder: {}", dir.display());
    let logs = runlog::list(&dir);
    for l in &logs {
        let name = l.path.file_name().unwrap_or_default().display().to_string();
        println!("  {name:<44} {:>9}  {:<15} {}", human_bytes(l.size), ago(l.modified), l.end.describe());
    }
    if logs.is_empty() {
        println!("  no logs yet");
    }
    println!("To report a problem, attach the log of the run it happened in at {}", runlog::ISSUES);
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::{Quoting, command_line, reason};
    use crate::Cli;

    fn logged(line: &[&str]) -> String {
        let cmd = Cli::command();
        let matches = cmd.clone().try_get_matches_from(line).unwrap();
        command_line(&cmd, &matches)
    }

    #[test]
    fn a_logged_command_holds_nothing_private() {
        let line = logged(&["vkllm", "run", "qwen3:8b", "tell me a secret", "-g", "0,1", "--ctx", "8192", "--system", "You are Bob", "-v", "--image", "/home/me/x.png"]);
        assert_eq!(line, "vkllm run qwen3:8b … --gpu 0,1 --ctx 8192 --system … --verbose --image …");
        // Even a prompt that looks like a setting, or stands where the model should.
        assert_eq!(logged(&["vkllm", "run", "qwen3:8b", "42"]), "vkllm run qwen3:8b …");
        assert_eq!(logged(&["vkllm", "run", "tell me a secret"]), "vkllm run …");
        assert_eq!(logged(&["vkllm", "serve", "--host", "192.0.2.2", "--ctx", "4096", "--max-models", "2"]), "vkllm serve --host … --ctx 4096 --max-models 2");
        assert_eq!(logged(&["vkllm", "--models", "/mnt/x", "list"]), "vkllm --models … list");
        assert_eq!(logged(&["vkllm", "config", "models", "/mnt/x"]), "vkllm config models …");
    }

    #[test]
    fn a_logged_error_quotes_no_conversation() {
        let e = anyhow::Error::from(Quoting(anyhow::anyhow!("bad message: my secret")));
        assert!(format!("{e:?}").contains("my secret") && !reason(&e).contains("secret"));
        assert_eq!(reason(&anyhow::anyhow!("no such device").context("loading")), "loading: no such device");
    }
}
