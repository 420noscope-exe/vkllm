//! `vkllm` command-line interface.

mod link;
mod logs;
mod progress;
mod run;
mod stream;

pub use run::RunArgs;

use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use registry::{ModelName, Store};

#[derive(Parser)]
#[command(name = "vkllm", version = env!("VKLLM_VERSION"), about = "Run LLMs on any Vulkan GPU, pooled across devices")]
struct Cli {
    /// Model directory for this run (repeatable; the first receives downloads).
    /// Overrides $VKLLM_MODELS and `vkllm config models`.
    #[arg(long = "models", id = "models_dir", global = true, value_name = "DIR")]
    models_dir: Vec<std::path::PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List Vulkan devices, with the speeds automatic placement uses.
    Devices {
        /// Also show memory types and limits, and every measured speed.
        #[arg(short, long)]
        verbose: bool,
        /// Measure every usable GPU's speeds again and save them (see
        /// `vkllm place`); otherwise the cached ones are shown.
        #[arg(long)]
        measure: bool,
    },
    /// Chat with a model, or complete one prompt.
    Run(RunArgs),
    /// Measure prompt-processing and generation speed.
    Bench(run::BenchArgs),
    /// Show where a model's layers would go on the selected devices, and
    /// why: every candidate set of devices with its memory, predicted
    /// speeds and the reason it lost (nothing is loaded).
    Place(run::PlaceArgs),
    /// Serve the Ollama-compatible API (default 127.0.0.1:11434, or $OLLAMA_HOST).
    Serve(ServeArgs),
    /// Remove a model.
    Rm { models: Vec<String> },
    /// Copy a model under a new name.
    Cp { source: String, destination: String },
    /// Download a model from Ollama's registry (e.g. `qwen2.5:0.5b`) or Hugging Face
    /// (e.g. `hf.co/unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M`, or the page's address).
    Pull {
        /// Model name, or the address of a Hugging Face repository or GGUF file.
        model: String,
        /// List the quantizations a Hugging Face repository has instead.
        #[arg(long)]
        list: bool,
    },
    /// Name a GGUF file kept anywhere, so that the server and `run` find it
    /// (the file isn't copied).
    Link(link::LinkArgs),
    /// List downloaded models.
    #[command(alias = "ls")]
    List,
    /// Show or change saved settings (where models are stored).
    Config {
        #[command(subcommand)]
        action: Option<ConfigAction>,
    },
    /// Show where the logs for bug reports are, and how each run ended.
    Logs,
    /// Show a model's GGUF metadata and tensors.
    Inspect {
        /// Model name or path to a .gguf file.
        model: String,
        /// Also print every tensor.
        #[arg(long)]
        tensors: bool,
    },
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Set the model directories. The first receives downloads (an existing
    /// Ollama store works as-is); any others are only read from.
    Models {
        #[arg(required_unless_present = "reset", value_name = "DIR")]
        dirs: Vec<std::path::PathBuf>,
        /// Go back to the default directory.
        #[arg(long, conflicts_with = "dirs")]
        reset: bool,
    },
}

fn main() -> ExitCode {
    let command = Cli::command();
    let matches = command.clone().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    runlog::start(runlog::Run {
        name: matches.subcommand_name().unwrap_or("vkllm").to_owned(),
        version: env!("VKLLM_VERSION").to_owned(),
        command: logs::command_line(&command, &matches),
        memory: engine::system_memory(),
    });
    match run(cli) {
        Ok(()) => {
            runlog::ended();
            ExitCode::SUCCESS
        }
        Err(e) => {
            runlog::failed(&logs::reason(&e));
            eprintln!("Error: {e:?}");
            if let Some(log) = runlog::path() {
                eprintln!("\nThe log of this run, for a bug report: {}", log.display());
            }
            ExitCode::FAILURE
        }
    }
}

/// Does what the command line says.
fn run(cli: Cli) -> Result<()> {
    // Let `vkllm list | head` end quietly instead of panicking on a closed
    // pipe. The server keeps Rust's default (ignore SIGPIPE), because a client
    // hanging up mid-stream must not kill it.
    #[cfg(unix)]
    if !matches!(cli.command, Command::Serve(_)) {
        // SAFETY: called once at start-up, before any other threads exist.
        unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) };
    }
    match cli.command {
        Command::Config { action } => return cmd_config(action, &cli.models_dir),
        Command::Logs => return logs::cmd_logs(),
        _ => {}
    }
    let store = Store::open(&cli.models_dir)?;
    match cli.command {
        Command::Devices { verbose, measure } => cmd_devices(verbose, measure),
        Command::Pull { model, list: false } => cmd_pull(&store, &model),
        Command::Pull { model, list: true } => cmd_variants(&model),
        Command::Run(args) => run::cmd_run(&store, args),
        Command::Serve(args) => cmd_serve(store, args),
        Command::Bench(args) => run::cmd_bench(&store, args),
        Command::Place(args) => run::cmd_place(&store, args),
        Command::Config { .. } | Command::Logs => unreachable!(),
        Command::Rm { models } => {
            for m in models {
                store.delete(&ModelName::parse(&m)?)?;
                println!("deleted '{m}'");
            }
            Ok(())
        }
        Command::Cp { source, destination } => {
            store.copy(&ModelName::parse(&source)?, &ModelName::parse(&destination)?)?;
            println!("copied '{source}' to '{destination}'");
            Ok(())
        }
        Command::Link(args) => link::cmd_link(&store, args),
        Command::List => cmd_list(&store),
        Command::Inspect { model, tensors } => cmd_inspect(&store, &model, tensors),
    }
}

#[derive(clap::Args)]
struct ServeArgs {
    /// Address to listen on (default: $OLLAMA_HOST, else 127.0.0.1:11434).
    #[arg(long)]
    host: Option<String>,
    /// Devices to run on: indices (`0,1`), vendor or name (`nvidia`), UUID prefix, `all`, `cpu`
    /// (default: $VKLLM_DEVICES, else the devices saved by `vkllm-ui`, else every GPU).
    #[arg(long, short = 'g')]
    gpu: Option<String>,
    /// Relative share of layers per device, e.g. `3,1` (default: $VKLLM_SPLIT, else the saved split, else by `--placement`).
    #[arg(long, value_delimiter = ',')]
    split: Option<Vec<f32>>,
    /// How layers go onto two or more devices without a split: `auto`,
    /// `fewest` or `legacy`, as for `run` (default: $VKLLM_PLACEMENT, else
    /// the saved setting, else `auto`).
    #[arg(long)]
    placement: Option<engine::placement::Placement>,
    /// Default context length (default: $OLLAMA_CONTEXT_LENGTH, else by VRAM: 4K under 24 GiB, 32K under 48 GiB, else 256K).
    #[arg(long)]
    ctx: Option<usize>,
    /// Default prompt batch size (requests can override it with `num_batch`).
    #[arg(long, default_value_t = 512)]
    batch: usize,
    /// How long idle models stay loaded (default: $OLLAMA_KEEP_ALIVE, else 5m).
    #[arg(long)]
    keep_alive: Option<String>,
    /// Models loaded at once, each answering its own requests: 0 for as many as fit in VRAM, 1 to
    /// unload one before the next loads, 2 or more to share the VRAM out between that many from the
    /// start (default: $VKLLM_MAX_MODELS, else $OLLAMA_MAX_LOADED_MODELS, else the saved setting, else 0).
    #[arg(long)]
    max_models: Option<usize>,
    /// Never put weights in system memory; fail if they don't fit in VRAM.
    #[arg(long)]
    no_host_memory: bool,
    /// Enable the Vulkan validation layer.
    #[arg(long)]
    validate: bool,
    #[command(flatten)]
    stream: stream::StreamArgs,
}

/// `vkllm serve`: resolves each setting (flag, then environment, then the
/// saved config, then the default) and runs the server until killed.
fn cmd_serve(store: Store, a: ServeArgs) -> Result<()> {
    // Flags win, then the environment, then the saved config (`vkllm-ui`).
    let saved = registry::Config::load().unwrap_or_default();
    let host = a.host.or_else(|| std::env::var("OLLAMA_HOST").ok()).or(saved.host).unwrap_or_default();
    let addr = server::parse_host(&host);
    // Errors can name the host, and logs are posted in public.
    let name = addr.rsplit_once(':').map_or(addr.as_str(), |a| a.0);
    if !["localhost", "127.0.0.1", "0.0.0.0", "[::]", "[::1]"].contains(&name) {
        runlog::hide(name);
    }
    let ctx = a
        .ctx
        .or_else(|| std::env::var("OLLAMA_CONTEXT_LENGTH").ok().and_then(|v| v.parse().ok()))
        .or(saved.num_ctx)
        .unwrap_or(0);
    let ka = a.keep_alive.or_else(|| std::env::var("OLLAMA_KEEP_ALIVE").ok()).or(saved.keep_alive).unwrap_or_else(|| "5m".into());
    let keep_alive = server::parse_duration(&ka).with_context(|| format!("invalid keep-alive {ka:?}"))?;
    let max_models = match (a.max_models, std::env::var("VKLLM_MAX_MODELS")) {
        (Some(n), _) => Some(n),
        (None, Ok(v)) => Some(v.trim().parse().with_context(|| format!("VKLLM_MAX_MODELS={v:?}: expected a number of models"))?),
        (None, Err(_)) => std::env::var("OLLAMA_MAX_LOADED_MODELS").ok().and_then(|v| v.trim().parse().ok()).or(saved.max_models),
    };
    let spec = a.gpu.or_else(|| std::env::var("VKLLM_DEVICES").ok()).or(saved.devices).unwrap_or_default();
    let instance = gpu::Instance::new(false)?;
    let devices = engine::devices::select(&instance.devices()?, &spec)?;
    drop(instance);
    let split = match a.split {
        Some(s) => Some(s),
        None => match std::env::var("VKLLM_SPLIT") {
            Ok(v) => Some(v.split(',').map(|x| x.trim().parse::<f32>()).collect::<Result<Vec<_>, _>>().context("VKLLM_SPLIT")?),
            Err(_) => saved.split,
        },
    };
    let placement = engine::placement::Placement::resolve(a.placement, saved.placement.as_deref())?;
    let cfg = server::ServerConfig {
        devices,
        split,
        placement,
        num_ctx: ctx,
        num_batch: a.batch,
        keep_alive,
        allow_host_memory: !a.no_host_memory,
        stream: a.stream.options()?,
        max_models: max_models.unwrap_or(0),
    };
    server::serve(&addr, store, cfg, a.validate)
}

fn cmd_pull(store: &Store, model: &str) -> Result<()> {
    let name = ModelName::parse(model)?;
    let mut bar = progress::PullProgress::default();
    registry::pull(store, &name, &engine::check, &mut |p| bar.update(p), &AtomicBool::new(false))?;
    bar.finish();
    Ok(())
}

/// `vkllm pull --list`: what a Hugging Face repository has to pull.
fn cmd_variants(model: &str) -> Result<()> {
    let name = ModelName::parse(model)?;
    let variants = registry::huggingface::variants(&name)?;
    anyhow::ensure!(!variants.is_empty(), "{model} holds no GGUF files");
    println!("{:>9}  {:>5}  MODEL", "SIZE", "FILES");
    let mut unsupported = false;
    for v in variants {
        let mark = if engine::runs_quantization(&v.tag) { "" } else { " *" };
        unsupported |= !mark.is_empty();
        println!("{:>9}  {:>5}  {}{mark}", progress::human_bytes(v.size), v.files.len(), ModelName { tag: v.tag, ..name.clone() });
    }
    if unsupported {
        println!("* quantization not supported yet");
    }
    Ok(())
}

fn cmd_list(store: &Store) -> Result<()> {
    let models = store.list()?;
    // Names from Hugging Face are long.
    let width = models.iter().map(|m| m.name.display().chars().count()).max().unwrap_or(0).max(40);
    println!("{:<width$} {:<14} {:<14} {:>9}  {}", "NAME", "ARCH", "ID", "SIZE", "MODIFIED");
    let mut unsupported = false;
    for m in models {
        let arch = if m.is_tensor_model() {
            m.pipeline(store).unwrap_or_else(|| "?".into())
        } else {
            m.model_path(store).and_then(gguf::read_architecture).unwrap_or_else(|_| "?".into())
        };
        let mark = if engine::can_run(&arch) {
            ""
        } else {
            unsupported = true;
            " *"
        };
        println!(
            "{:<width$} {:<14} {:<14} {:>9}  {}",
            m.name.display(),
            format!("{arch}{mark}"),
            &m.digest[..12],
            progress::human_bytes(m.size()),
            progress::ago(m.modified)
        );
    }
    if unsupported {
        println!("* architecture not supported yet");
    }
    Ok(())
}

/// `model` as a path, if it is a file or looks like one rather than a name.
/// Names on Hugging Face can end in a file's (`hf.co/a/b:c.gguf`).
pub(crate) fn file_path(model: &str) -> Option<&std::path::Path> {
    let p = std::path::Path::new(model);
    let named = || ModelName::parse(model).is_ok_and(|n| n.is_hugging_face());
    (p.is_file() || p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && !named()).then_some(p)
}

/// Resolves a model name (or a direct .gguf path) to the weights file and,
/// for a split model from the store, its other files.
pub(crate) fn resolve_gguf(store: &Store, model: &str) -> Result<(std::path::PathBuf, Vec<std::path::PathBuf>)> {
    if let Some(p) = file_path(model) {
        return Ok((p.to_owned(), Vec::new()));
    }
    let name = ModelName::parse(model)?;
    let local = store.get(&name)?.with_context(|| format!("model {name} not found; run `vkllm pull {model}`"))?;
    Ok((local.model_path(store)?, local.model_parts(store)?))
}

fn cmd_inspect(store: &Store, model: &str, tensors: bool) -> Result<()> {
    let (path, parts) = resolve_gguf(store, model)?;
    let f = gguf::GgufFile::open_split(&path, &parts)?;
    println!("file: {} (GGUF v{})", path.display(), f.version);
    for (k, v) in &f.metadata {
        let shown = match v {
            gguf::Value::Array(a) => format!("[{} items]", a.len()),
            gguf::Value::String(s) if s.len() > 120 => format!("{:?}... ({} chars)", &s[..s.floor_char_boundary(120)], s.len()),
            other => format!("{other:?}"),
        };
        println!("  {k} = {shown}");
    }
    let mut by_type = std::collections::BTreeMap::<&str, (usize, u64)>::new();
    for t in &f.tensors {
        let e = by_type.entry(t.ty.name()).or_default();
        e.0 += 1;
        e.1 += t.n_bytes();
    }
    println!("tensors: {} ({})", f.tensors.len(), progress::human_bytes(f.tensor_bytes()));
    for (ty, (n, bytes)) in by_type {
        println!("  {ty:<6} {n:>5} tensors  {}", progress::human_bytes(bytes));
    }
    if tensors {
        for t in &f.tensors {
            println!("  {:<40} {:<6} {:?}", t.name, t.ty.name(), t.dims);
        }
    }
    Ok(())
}

/// `vkllm devices [-v] [--measure]`.
fn cmd_devices(verbose: bool, measure: bool) -> Result<()> {
    let instance = gpu::Instance::new(false)?;
    let devices = instance.devices()?;
    println!("{:<3} {:<44} {:<10} {:<7} {:>18}  {}", "#", "NAME", "TYPE", "VENDOR", "VRAM free / total", "DRIVER");
    for d in &devices {
        let vram = format!(
            "{} / {}",
            progress::human_bytes(d.device_local_available()),
            progress::human_bytes(d.device_local_total())
        );
        println!(
            "{:<3} {:<44} {:<10} {:<7} {:>18}  {}{}",
            d.index,
            d.name,
            d.device_type.name(),
            d.vendor.name(),
            vram,
            d.driver,
            d.unsupported.as_ref().map(|w| format!("  [unusable: {w}]")).unwrap_or_default()
        );
        if verbose {
            println!("    uuid {}  Vulkan {}.{}.{}", d.uuid_string(), d.api_version.0, d.api_version.1, d.api_version.2);
            println!(
                "    subgroup {}  max workgroup {}  shared mem {} KiB  max storage range {}  max alloc {}",
                d.subgroup_size,
                d.max_workgroup_invocations,
                d.max_shared_memory / 1024,
                progress::human_bytes(d.max_storage_buffer_range),
                progress::human_bytes(d.max_allocation_size)
            );
            println!(
                "    int8 dot product: {}",
                match d.int8_dot {
                    (_, true) => "accelerated",
                    (true, false) => "supported, not accelerated",
                    _ => "not supported",
                }
            );
            for (i, h) in d.heaps.iter().enumerate() {
                println!(
                    "    heap {i}: {} (budget {}, used {}){}",
                    progress::human_bytes(h.size),
                    progress::human_bytes(h.budget),
                    progress::human_bytes(h.usage),
                    if h.device_local { " device-local" } else { "" }
                );
            }
            for (i, (flags, heap)) in d.memory_types.iter().enumerate() {
                println!("    type {i}: heap {heap} {flags:?}");
            }
        }
        if d.unsupported.is_some() || d.is_cpu() {
            continue;
        }
        let profile = if measure {
            eprint!("    measuring...\r");
            let dev = gpu::Device::new(&instance, d)?;
            match engine::placement::probe::measure(&dev) {
                Ok(p) => {
                    engine::placement::probe::store(d, &p);
                    Some(p)
                }
                Err(e) => {
                    println!("    speeds: couldn't measure: {e:#}");
                    None
                }
            }
        } else {
            engine::placement::probe::cached(d)
        };
        match profile {
            Some(p) => print_profile(&p, verbose),
            None if !measure => println!("    speeds: not measured yet (measured at the first multi-device load, or with --measure)"),
            None => {}
        }
    }
    Ok(())
}

/// Prints a device's speed profile: the common weight types, or every one with `verbose`.
fn print_profile(p: &engine::placement::DeviceProfile, verbose: bool) {
    const COMMON: [&str; 6] = ["Q4_K", "Q6_K", "Q8_0", "MXFP4", "IQ4_NL", "F16"];
    let shown = |name: &str| verbose || COMMON.contains(&name);
    let read: Vec<String> = p.read.iter().filter(|(t, _)| shown(t)).map(|(t, r)| format!("{t} {:.0}", r / 1e9)).collect();
    println!("    read GB/s (one token): {}", read.join(", "));
    let last = engine::placement::PROBE_TOKENS.len() - 1;
    if verbose {
        let tokens: Vec<String> = engine::placement::PROBE_TOKENS.iter().map(|t| t.to_string()).collect();
        println!("    prompt products, G multiply-adds/s at {} tokens (dense | experts):", tokens.join("/"));
        for (t, v) in &p.dense {
            let e = p.expert.get(t).map(|e| e.iter().map(|x| format!("{:.0}", x / 1e9)).collect::<Vec<_>>().join("/")).unwrap_or_default();
            println!("      {t:<7} {} | {e}", v.iter().map(|x| format!("{:.0}", x / 1e9)).collect::<Vec<_>>().join("/"));
        }
    } else {
        let prompt: Vec<String> = p.dense.iter().filter(|(t, _)| shown(t)).map(|(t, v)| format!("{t} {:.0}", v[last] / 1e9)).collect();
        println!("    prompt G multiply-adds/s (512 tokens): {}", prompt.join(", "));
    }
    println!(
        "    attention {:.0} G multiply-adds/s, kernel launch {:.1} µs, submission {:.0} µs, host copies {:.1} / {:.1} GB/s (out / in)",
        p.attention / 1e9,
        p.dispatch * 1e6,
        p.submit * 1e6,
        p.host_write / 1e9,
        p.host_read / 1e9
    );
}

/// `vkllm config [models ...]`: applies the change, then shows what is in effect.
fn cmd_config(action: Option<ConfigAction>, flag_dirs: &[std::path::PathBuf]) -> Result<()> {
    let mut cfg = registry::Config::load()?;
    match action {
        Some(ConfigAction::Models { reset: true, .. }) => {
            cfg.models.clear();
            let path = cfg.save()?;
            println!("model directories reset to the default (saved in {})", path.display());
        }
        Some(ConfigAction::Models { dirs, .. }) => {
            let mut saved = Vec::new();
            for (i, d) in dirs.iter().enumerate() {
                let d = std::path::absolute(d).unwrap_or_else(|_| d.clone());
                let n = registry::normalize_dir(&d);
                if n != d {
                    println!("using {} (the model store inside {})", n.display(), d.display());
                }
                if i == 0 && !n.exists() {
                    std::fs::create_dir_all(&n).with_context(|| format!("creating {}", n.display()))?;
                    println!("created {}", n.display());
                } else if !n.is_dir() {
                    anyhow::bail!("{} is not a directory", n.display());
                }
                hint_loose_gguf(&n);
                saved.push(n);
            }
            cfg.models = saved;
            let path = cfg.save()?;
            println!("saved to {}", path.display());
        }
        None => {}
    }
    // Show what is in effect now.
    let store = Store::open(flag_dirs)?;
    println!("config file: {}", registry::Config::path().map_or("(none)".into(), |p| p.display().to_string()));
    println!("model directories ({}):", store.origin.describe());
    let (chosen, _) = registry::chosen_dirs(flag_dirs)?;
    let ollama = registry::ollama_stores();
    for (i, dir) in store.dirs().into_iter().enumerate() {
        let n = registry::count_models(dir);
        let role = if i > 0 {
            if ollama.iter().any(|o| o == dir) && !chosen.iter().any(|c| c == dir) { "Ollama's, read-only" } else { "read-only" }
        } else if store.writable() {
            "downloads go here"
        } else {
            "first, but read-only here: pull, cp and rm fail; models still run"
        };
        println!("  {}  ({n} models, {role})", dir.display());
    }
    if std::env::var_os("VKLLM_MODELS").is_some() && store.origin == registry::Origin::Env {
        println!("note: $VKLLM_MODELS is set and takes precedence over the config file");
    }
    Ok(())
}

/// Points out .gguf files that aren't in Ollama's layout (they can be run by path).
fn hint_loose_gguf(dir: &std::path::Path) {
    let ggufs = registry::loose_gguf_count(dir);
    if ggufs > 0 {
        println!(
            "note: {} has {ggufs} loose .gguf file(s) but no Ollama manifests; they won't show in `vkllm list`, \
             but `vkllm run <path\\to\\file.gguf>` runs them directly",
            dir.display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::file_path;

    #[test]
    fn tells_files_from_names() {
        for file in ["model.gguf", "/mnt/models/a.gguf", "D:\\models\\a.GGUF", "hf.co/a.gguf"] {
            assert!(file_path(file).is_some(), "{file}");
        }
        for name in ["qwen3:8b", "hf.co/a/b", "hf.co/a/b:b-q8_0-00001-of-00003.gguf", "https://huggingface.co/a/b/blob/main/b.gguf"] {
            assert!(file_path(name).is_none(), "{name}");
        }
    }
}
