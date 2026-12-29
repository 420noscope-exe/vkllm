//! `vkllm run`: interactive chat or one-shot generation.

use std::io::{BufRead, Write};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result};
use clap::Args;
use engine::chat::Message;
use engine::generate::{GenerateParams, generate};
use engine::placement::Placement;
use engine::{LoadOptions, Model};
use registry::{ModelName, Store};

use crate::stream::StreamArgs;

#[derive(Args)]
pub struct RunArgs {
    /// Model name (e.g. `qwen2.5:0.5b`) or path to a .gguf file.
    pub model: String,
    /// Prompt; omit for an interactive chat.
    pub prompt: Option<String>,
    /// Devices to run on: indices (`0,1`), vendor or name (`nvidia`), UUID prefix, `all`, `cpu`
    /// (`auto`: the devices saved by `vkllm-ui`, else every GPU).
    #[arg(long, short = 'g', default_value = "auto")]
    pub gpu: String,
    /// Relative share of layers per device, e.g. `3,1` (default: by `--placement`).
    #[arg(long, value_delimiter = ',')]
    pub split: Option<Vec<f32>>,
    /// How layers go onto two or more devices without `--split`: `auto` (the
    /// set of devices predicted fastest for a 2,000-token prompt and 200
    /// generated tokens; fewer devices when within 3% of it), `fewest`, or
    /// `legacy` (default: $VKLLM_PLACEMENT, else the saved setting, else
    /// `auto`; see `vkllm place`).
    #[arg(long)]
    pub placement: Option<Placement>,
    /// Context length (0: by VRAM, 4K under 24 GiB, 32K under 48 GiB, else 256K).
    #[arg(long, default_value_t = 0)]
    pub ctx: usize,
    /// Prompt batch size.
    #[arg(long, default_value_t = 512)]
    pub batch: usize,
    /// Sampling temperature (0: greedy; default: the model's, else 0.8).
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Random seed for sampling, or for an image's noise.
    #[arg(long)]
    pub seed: Option<u64>,
    /// Most tokens to generate.
    #[arg(long, short = 'n')]
    pub num_predict: Option<usize>,
    /// System prompt.
    #[arg(long)]
    pub system: Option<String>,
    /// Treat the prompt as raw text (no chat template).
    #[arg(long)]
    pub raw: bool,
    /// Thinking models: `true`, `false`, or a level (`low`/`medium`/`high` for gpt-oss).
    #[arg(long)]
    pub think: Option<String>,
    /// Print timings after each response.
    #[arg(long, short)]
    pub verbose: bool,
    /// Print per-kernel GPU time after each response.
    #[arg(long)]
    pub profile: bool,
    /// Enable the Vulkan validation layer.
    #[arg(long)]
    pub validate: bool,
    /// Image models: width in pixels.
    #[arg(long, default_value_t = 1024)]
    pub width: usize,
    /// Image models: height in pixels.
    #[arg(long, default_value_t = 1024)]
    pub height: usize,
    /// Image models: denoising steps (default: the model's, 4 for FLUX.2 [klein], 9 for Z-Image-Turbo).
    // `[klein]` is part of the model's name, not a doc link; the comment is also the `--help` text.
    #[allow(rustdoc::broken_intra_doc_links)]
    #[arg(long)]
    pub steps: Option<usize>,
    /// Image models: where to save the PNG (default: a name from the prompt).
    #[arg(long, short)]
    pub output: Option<std::path::PathBuf>,
    /// Llama 3.2 Vision, and Qwen 3.5/3.6, Qwen 4, Gemma 3 and 4, LLaVA and Inkling 2
    /// with the projector the model store holds for them: an image (PNG, JPEG
    /// or WebP) to ask about; for Gemma 4 E2B and E4B also a sound file (WAV,
    /// MP3 or FLAC). It goes with the first message (and the first after
    /// `/clear`).
    #[arg(long, short = 'i', visible_alias = "audio")]
    pub image: Option<std::path::PathBuf>,
    /// Draft model for speculative decoding, for a model given as a .gguf
    /// file (models from the store bring their own).
    #[arg(long, value_name = "FILE")]
    pub draft: Option<std::path::PathBuf>,
    #[command(flatten)]
    pub stream: StreamArgs,
}

/// Runs an image generation model: one prompt in, one PNG out.
fn run_image(store: &Store, a: &RunArgs, local: &registry::LocalModel) -> Result<()> {
    let pipeline = local.pipeline(store).unwrap_or_default();
    anyhow::ensure!(engine::image::supported(&pipeline), "{} ({pipeline}) is not supported yet", a.model);
    let prompt = a.prompt.clone().context("image models need a prompt")?;
    let instance = engine::gpu::Instance::new(a.validate)?;
    let infos = instance.devices()?;
    let saved = registry::Config::load().unwrap_or_default();
    let spec = if a.gpu == "auto" { saved.devices.unwrap_or_default() } else { a.gpu.clone() };
    let chosen = engine::devices::select(&infos, &spec)?;
    let files = engine::image::ModelFiles::new(local.tensor_files(store)?);
    let t = std::time::Instant::now();
    let (mut model, placed) = engine::image::ImageModel::load(&instance, &infos, &chosen, &pipeline, &files)?;
    runlog::note!("loaded {} in {:.1}s on {placed}", a.model, t.elapsed().as_secs_f64());
    let req = engine::image::ImageRequest {
        prompt: &prompt,
        width: a.width,
        height: a.height,
        steps: a.steps.unwrap_or_else(|| engine::image::default_steps(&pipeline)),
        seed: a.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)),
    };
    let img = model.generate(&req, &mut |i, n| eprint!("\rstep {i}/{n}"))?;
    eprintln!();
    let png = engine::image::png::encode_rgb(img.width, img.height, &img.rgb);
    let path = a.output.clone().unwrap_or_else(|| {
        let stem: String = prompt.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).take(40).collect();
        format!("{}.png", stem.trim_matches('-')).into()
    });
    std::fs::write(&path, png).with_context(|| format!("writing {}", path.display()))?;
    println!("Image saved to {}", path.display());
    if a.verbose {
        runlog::note!(
            "{}x{}, {} steps: prompt {:.2}s, denoise {:.2}s ({:.2}s/step), decode {:.2}s",
            img.width,
            img.height,
            req.steps,
            img.encode_time,
            img.denoise_time,
            img.denoise_time / req.steps as f64,
            img.decode_time
        );
    }
    Ok(())
}

/// Where and how `run`, `bench` and `place` load a model (their flags).
pub struct Target<'a> {
    pub model: &'a str,
    pub gpu: &'a str,
    pub split: Option<Vec<f32>>,
    pub placement: Option<Placement>,
    pub ctx: usize,
    pub batch: usize,
    pub profile: bool,
    /// Draft model file, overriding the store's.
    pub draft: Option<&'a std::path::Path>,
    pub stream: engine::model::StreamOptions,
}

/// The load options for `t`, pulling the model first if it is a name that
/// isn't downloaded: `gpu` `auto` falls back to the devices (and split) saved
/// in the config file, the placement to $VKLLM_PLACEMENT, then the saved one.
pub fn options(store: &Store, instance: &engine::gpu::Instance, t: &Target) -> Result<(std::path::PathBuf, Option<registry::LocalModel>, LoadOptions)> {
    let (model, split, ctx, batch, profile) = (t.model, t.split.clone(), t.ctx, t.batch, t.profile);
    let local = if crate::file_path(model).is_some() {
        None
    } else {
        let name = ModelName::parse(model)?;
        if store.get(&name)?.is_none() {
            let mut bar = crate::progress::PullProgress::default();
            registry::pull(store, &name, &engine::check, &mut |p| bar.update(p), &AtomicBool::new(false))?;
            bar.finish();
        }
        store.get(&name)?
    };
    let (path, parts) = crate::resolve_gguf(store, model)?;
    // `auto` (no --gpu) uses the devices and split saved in the config, if any.
    let saved = registry::Config::load().unwrap_or_default();
    let placement = Placement::resolve(t.placement, saved.placement.as_deref())?;
    let (gpu, split) = match (t.gpu, saved.devices) {
        ("auto", Some(d)) => (d, split.or(saved.split)),
        (g, _) => (g.to_owned(), split),
    };
    let devices = engine::devices::select(&instance.devices()?, &gpu)?;
    // Gemma 4's draft model for speculative decoding ($VKLLM_DRAFT=0: don't load it).
    let draft = if std::env::var("VKLLM_DRAFT").as_deref() == Ok("0") {
        None
    } else if let Some(d) = t.draft {
        Some(d.to_owned())
    } else {
        local.as_ref().map(|l| l.draft_path(store)).transpose()?.flatten()
    };
    // Multi-token prediction heads: Qwen 3.5/3.6's unless $VKLLM_DRAFT is 0,
    // Nemotron 3.5's only when it asks for drafts.
    let nextn = engine::model::nextn_from_env();
    // The image encoder in the vision projector, for the families that have
    // one (Qwen, Gemma, LLaVA, Inkling 2; $VKLLM_VISION=0: don't load it).
    let projector = if std::env::var("VKLLM_VISION").as_deref() == Ok("0") {
        None
    } else {
        local.as_ref().map(|l| l.projector_path(store)).transpose()?.flatten()
    };
    let opts = LoadOptions { devices, split, n_ctx: ctx, n_batch: batch, profile, draft, nextn, projector, placement, stream: t.stream.clone(), parts, ..Default::default() };
    Ok((path, local, opts))
}

/// Loads a model for `run`/`bench` (see [`options`]) and prints where each
/// layer range went, with the planner's predicted speeds when it placed them.
pub fn load(store: &Store, target: &Target, validate: bool) -> Result<(Model, Option<registry::LocalModel>)> {
    let instance = engine::gpu::Instance::new(validate)?;
    let (path, local, opts) = options(store, &instance, target)?;
    let model = target.model;
    let t = std::time::Instant::now();
    let mut m = Model::load(&instance, &path, &opts)?;
    runlog::note!("loaded {} in {:.1}s", model, t.elapsed().as_secs_f64());
    if let Some(c) = m.placement() {
        runlog::note!("  {}", c.summary());
    }
    if let Some(dp) = opts.draft.clone() {
        match m.load_draft(&dp) {
            Ok(()) => runlog::note!("  draft model loaded (speculative decoding)"),
            Err(e) => runlog::note!("  draft model not used: {e:#}"),
        }
    }
    for s in m.shards() {
        runlog::note!(
            "  [{}] {}: layers {}..{}{}  weights {}  kv {}  scratch {}{}{}",
            s.device.index,
            s.device.name,
            s.layers.start,
            s.layers.end,
            if s.output { " + output" } else { "" },
            crate::progress::human_bytes(s.weight_bytes),
            crate::progress::human_bytes(s.cache_bytes),
            crate::progress::human_bytes(s.scratch_bytes),
            {
                let host: Vec<&str> = [(s.weights_in_host_memory, "weights"), (s.cache_in_host_memory, "kv"), (s.scratch_in_host_memory, "scratch")]
                    .into_iter()
                    .filter_map(|(h, what)| h.then_some(what))
                    .collect();
                if host.is_empty() { String::new() } else { format!("  ({} in system memory)", host.join(", ")) }
            },
            // Matrix-vector kernels tuned to more than one row per subgroup.
            {
                let wide: Vec<String> = s
                    .gemv_layout
                    .iter()
                    .filter(|g| g.1 > 1)
                    .map(|g| format!("{}={}", g.0.name(), g.1))
                    .collect();
                if wide.is_empty() { String::new() } else { format!("  gemv {}", wide.join(" ")) }
            },
        );
    }
    Ok((m, local))
}

/// Generation defaults from the model's Ollama params layer, then overrides.
pub fn params_from_layer(local: Option<&registry::LocalModel>, store: &Store) -> GenerateParams {
    let mut p = GenerateParams::default();
    if let Some(map) = local.and_then(|l| l.params(store).ok().flatten()) {
        engine::generate::apply_options(&mut p, &serde_json::Value::Object(map));
    }
    p
}

/// `vkllm run`: image models generate one PNG; LLMs answer `prompt` or chat
/// interactively (`/bye`, `/clear`, `"""` for multi-line input).
pub fn cmd_run(store: &Store, a: RunArgs) -> Result<()> {
    if crate::file_path(&a.model).is_none()
        && let Some(local) = store.get(&ModelName::parse(&a.model)?)?
        && local.is_tensor_model()
    {
        return run_image(store, &a, &local);
    }
    let target = Target { model: &a.model, gpu: &a.gpu, split: a.split.clone(), placement: a.placement, ctx: a.ctx, batch: a.batch, profile: a.profile, draft: a.draft.as_deref(), stream: a.stream.options()? };
    let (mut model, local) = load(store, &target, a.validate)?;
    if let Some(path) = &a.image {
        anyhow::ensure!(model.supports_images(), "{} does not take images", a.model);
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        model.set_image(Some(&bytes)).with_context(|| format!("reading {}", path.display()))?;
    }
    // The next message carries the image: Llama 3.2 Vision's `<|image|>`
    // marks its place; for the others an `[img-0]` tag goes before the text.
    let mut with_image = a.image.is_some();
    let image_tags = model.image_tags();
    let tagged = |with_image: &mut bool, text: &str| -> (String, bool) {
        match std::mem::take(with_image) {
            true if !image_tags => (format!("<|image|>{text}"), false),
            image => (text.to_owned(), image),
        }
    };
    let mut params = params_from_layer(local.as_ref(), store);
    if local.is_none() {
        engine::generate::apply_options(&mut params, &model.info.sampling);
    }
    if let Some(t) = a.temperature {
        params.sampler.temperature = t;
    }
    if a.seed.is_some() {
        params.sampler.seed = a.seed;
    }
    if a.num_predict.is_some() {
        params.num_predict = a.num_predict;
    }
    let go_template = local.as_ref().and_then(|l| l.template(store).ok().flatten());
    let config = local.as_ref().map(|l| l.config(store)).unwrap_or_default();
    let format = engine::prompt::PromptFormat::for_model(&model, go_template.as_deref(), config.renderer.as_deref(), config.parser.as_deref())?;
    let parser_name = config.parser;
    let output = engine::output::OutputFormat::for_prompt(&model.info.architecture, parser_name.as_deref(), &format);
    let special_format = output.needs_special();
    let thinking_model = ["<think>", "enable_thinking", ".Thinking", "reasoning_content"].iter().any(|k| format.source.contains(k));
    let think = a.think.as_deref().and_then(|t| engine::prompt::Think::from_json(Some(&serde_json::Value::String(t.into()))));
    if a.verbose {
        runlog::note!("prompt template: {}", format.kind());
    }
    let system = a.system.clone().or_else(|| local.as_ref().and_then(|l| l.system(store).ok().flatten()));
    let mut messages: Vec<Message> = system.iter().map(|s| Message::new("system", s)).collect();
    params.special = special_format && !a.raw;

    let respond = |model: &mut Model, messages: &mut Vec<Message>, (user, image): (String, bool)| -> Result<()> {
        let (tokens, text) = if a.raw {
            (engine::prompt::encode_prompt(model, &user)?, String::new())
        } else {
            let mut m = Message::new("user", &user);
            if image {
                // Only counted (as the image given to `set_images`).
                m.images.push(String::new());
            }
            messages.push(m);
            let text = format.chat(messages, None, if thinking_model { think.as_ref() } else { None }).map_err(crate::logs::Quoting)?;
            if std::env::var_os("VKLLM_DEBUG_PROMPT").is_some() {
                eprintln!("----- prompt ({}) -----\n{text}\n-----", format.kind());
            }
            (engine::prompt::encode_prompt(model, &text)?, text)
        };
        let mut out = std::io::stdout().lock();
        // Reasoning is shown dimmed (on a terminal); the answer normally.
        let tty = std::io::IsTerminal::is_terminal(&out);
        let (dim, reset) = if tty { ("\x1b[2m", "\x1b[0m") } else { ("", "") };
        let splitting = !a.raw && (special_format || thinking_model);
        let format = if a.raw { engine::output::OutputFormat::Plain } else { output };
        let mut parser = engine::output::OutputParser::with_format(format, splitting, engine::output::OutputFormat::think_open(&text), false);
        let mut thinking_shown = false;
        let mut answer = String::new();
        let mut show = |out: &mut std::io::StdoutLock, thinking: &str, content: &str, answer: &mut String| {
            if !thinking.is_empty() {
                if !thinking_shown {
                    let _ = write!(out, "{dim}Thinking...\n");
                    thinking_shown = true;
                }
                let _ = write!(out, "{dim}{thinking}{reset}");
            }
            if !content.is_empty() {
                if thinking_shown && answer.is_empty() {
                    let _ = write!(out, "{reset}\n\n");
                }
                answer.push_str(content);
                let _ = out.write_all(content.as_bytes());
            }
            let _ = out.flush();
        };
        let before = model.stream_stats();
        let g = generate(model, &tokens, &params, &mut |t| {
            if splitting {
                let (th, co) = parser.push(t);
                show(&mut out, &th, &co, &mut answer);
            } else {
                show(&mut out, "", t, &mut answer);
            }
            true
        })?;
        if splitting {
            let (th, co, calls) = parser.finish();
            show(&mut out, &th, &co, &mut answer);
            for c in calls {
                let _ = write!(out, "\n[tool call] {}({})", c.function.name, c.function.arguments);
            }
        }
        let _ = write!(out, "{reset}");
        println!();
        if !a.raw {
            messages.push(Message::new("assistant", &answer));
        }
        if a.verbose {
            let s = &g.stats;
            let new = s.prompt_tokens - s.prompt_cached;
            runlog::note!(
                "prompt: {} tokens ({} cached) in {:.0} ms, {} tok/s | generated: {} tokens in {:.0} ms, {} tok/s | {}",
                s.prompt_tokens,
                s.prompt_cached,
                s.prompt_time.as_secs_f64() * 1e3,
                rate(new as f64 / s.prompt_time.as_secs_f64().max(1e-9)),
                s.gen_tokens,
                s.gen_time.as_secs_f64() * 1e3,
                rate(s.gen_tokens as f64 / s.gen_time.as_secs_f64().max(1e-9)),
                g.reason.as_str(),
            );
            if s.drafted > 0 {
                runlog::note!("draft: {} of {} drafted tokens accepted ({:.0}%)", s.accepted, s.drafted, 100.0 * s.accepted as f64 / s.drafted as f64);
            }
            if let (Some(before), Some(now)) = (&before, &model.stream_stats()) {
                runlog::note!("{}", now.since(before));
            }
        }
        if a.profile && model.profile_steps() > 0 {
            let prof = model.profile_summary(None);
            let total: f64 = prof.iter().map(|p| p.1).sum();
            eprintln!("GPU time per generated token (average of {}): {total:.2} ms", model.profile_steps());
            let [rec, wait, step] = model.profile_host();
            runlog::note!(
                "host time per generated token: {step:.2} ms forward pass ({rec:.2} recording, {wait:.2} submit + wait, {:.2} other)",
                step - rec - wait
            );
            let shards = model.shards();
            if shards.len() > 1 {
                for (i, (s, ms)) in shards.iter().zip(model.profile_by_shard()).enumerate() {
                    eprintln!("  [{}] {:<29} {ms:>8.3} ms  layers {}..{}", s.device.index, s.device.name, s.layers.start, s.layers.end);
                    let top: Vec<String> = model.profile_summary(Some(i)).iter().take(3).map(|(n, ms, _)| format!("{n} {ms:.3}")).collect();
                    eprintln!("        {}", top.join("  "));
                }
            }
            for (name, ms, count) in prof.iter().take(12) {
                eprintln!("  {name:<24} {ms:>8.3} ms  {count:>4.0}x  {:>5.1}%", ms / total * 100.0);
            }
        }
        Ok(())
    };

    if let Some(p) = &a.prompt {
        return respond(&mut model, &mut messages, tagged(&mut with_image, p));
    }
    eprintln!("Type a message (/bye to quit, /clear to reset, \"\"\" for multi-line).");
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        eprint!(">>> ");
        let Some(line) = lines.next() else { break };
        let mut line = line.context("reading stdin")?;
        if line.trim() == "\"\"\"" || line.trim_start().starts_with("\"\"\"") {
            let mut buf = line.trim_start().trim_start_matches("\"\"\"").to_owned();
            for l in lines.by_ref() {
                let l = l?;
                if let Some(end) = l.strip_suffix("\"\"\"") {
                    buf.push('\n');
                    buf.push_str(end);
                    break;
                }
                buf.push('\n');
                buf.push_str(&l);
            }
            line = buf.trim().to_owned();
        }
        match line.trim() {
            "" => continue,
            "/bye" | "/exit" | "/quit" => break,
            "/clear" => {
                messages.retain(|m| m.role == "system");
                eprintln!("cleared");
                with_image = a.image.is_some();
                continue;
            }
            _ => {}
        }
        respond(&mut model, &mut messages, tagged(&mut with_image, &line))?;
    }
    Ok(())
}

#[derive(Args)]
pub struct BenchArgs {
    /// Model name or .gguf path.
    pub model: String,
    /// Devices to run on, as for `run`.
    #[arg(long, short = 'g', default_value = "auto")]
    pub gpu: String,
    /// Relative share of layers per device, as for `run`.
    #[arg(long, value_delimiter = ',')]
    pub split: Option<Vec<f32>>,
    /// Layer placement, as for `run`.
    #[arg(long)]
    pub placement: Option<Placement>,
    /// Prompt tokens per run.
    #[arg(long, short = 'p', default_value_t = 512)]
    pub prompt: usize,
    /// Generated tokens per run.
    #[arg(long = "gen", short = 'n', default_value_t = 128)]
    pub generate: usize,
    /// Repetitions (best and median are reported).
    #[arg(long, short = 'r', default_value_t = 5)]
    pub reps: usize,
    /// Prompt batch size.
    #[arg(long, default_value_t = 512)]
    pub batch: usize,
    /// Draft model, as for `run` (loaded, but this measures plain decoding).
    #[arg(long, value_name = "FILE")]
    pub draft: Option<std::path::PathBuf>,
    #[command(flatten)]
    pub stream: StreamArgs,
}

/// `vkllm bench`: one warm-up pass, then `reps` passes of a fixed
/// pseudo-random prompt followed by greedy generation (argmax on the GPU);
/// prints the best and median speeds.
pub fn cmd_bench(store: &Store, a: BenchArgs) -> Result<()> {
    let ctx = (a.prompt + a.generate + 16).max(256);
    let target = Target { model: &a.model, gpu: &a.gpu, split: a.split.clone(), placement: a.placement, ctx, batch: a.batch, profile: false, draft: a.draft.as_deref(), stream: a.stream.options()? };
    let (mut model, _) = load(store, &target, false)?;
    // Deterministic pseudo-random tokens from the normal vocabulary.
    let n_vocab = model.hp.n_vocab as u64;
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut tokens = Vec::with_capacity(a.prompt);
    while tokens.len() < a.prompt {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let t = (x % n_vocab.min(32000)) as u32;
        if !model.tokenizer.is_control(t) {
            tokens.push(t);
        }
    }
    let stats = |v: &mut Vec<f64>| -> (f64, f64) {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[v.len() - 1], v[v.len() / 2])
    };
    let mut pp = Vec::new();
    let mut tg = Vec::new();
    let mut before = model.stream_stats();
    // One warm-up run, then measured runs.
    for rep in 0..=a.reps {
        model.truncate(0);
        let t = std::time::Instant::now();
        // Greedy, with the argmax taken on the GPU as in generation.
        let none = engine::sampler::Penalties::default();
        let mut next = model.eval_top(&tokens, 1, &none)?[0].0;
        let pp_rate = a.prompt as f64 / t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        for _ in 0..a.generate {
            next = model.eval_top(&[next], 1, &none)?[0].0;
        }
        let tg_rate = a.generate as f64 / t.elapsed().as_secs_f64();
        if rep > 0 {
            pp.push(pp_rate);
            tg.push(tg_rate);
        } else {
            before = model.stream_stats();
        }
    }
    let (pp_best, pp_med) = stats(&mut pp);
    let (tg_best, tg_med) = stats(&mut tg);
    println!("prompt processing (pp{}): best {:>8} tok/s   median {:>8} tok/s", a.prompt, rate(pp_best), rate(pp_med));
    println!("text generation   (tg{}): best {:>8} tok/s   median {:>8} tok/s", a.generate, rate(tg_best), rate(tg_med));
    if let Some(c) = model.placement() {
        println!(
            "planner predicted (pp{}/tg{}):       {:8.1} tok/s            {:8.1} tok/s",
            c.request.prompt, c.request.generate, c.prompt_rate, c.gen_rate
        );
    }
    if let (Some(before), Some(now)) = (&before, &model.stream_stats()) {
        println!("{}", now.since(before));
    }
    Ok(())
}

#[derive(Args)]
pub struct PlaceArgs {
    /// Model name or .gguf path.
    pub model: String,
    /// Devices to choose from, as for `run`.
    #[arg(long, short = 'g', default_value = "auto")]
    pub gpu: String,
    /// The rule to pick by, as for `run`.
    #[arg(long)]
    pub placement: Option<Placement>,
    /// Context length, as for `run` (0: automatic).
    #[arg(long, default_value_t = 0)]
    pub ctx: usize,
    /// Prompt batch size, as for `run`.
    #[arg(long, default_value_t = 512)]
    pub batch: usize,
    /// Plan it as the first of this many models that share the devices, as
    /// `serve --max-models` does.
    #[arg(long, default_value_t = 0)]
    pub max_models: usize,
}

/// `vkllm place`: plans where the model would go and prints every
/// candidate (devices, layers, context, memory per device, predicted
/// speeds, why it lost), uploading nothing. A device without a speed
/// profile yet is measured first.
pub fn cmd_place(store: &Store, a: PlaceArgs) -> Result<()> {
    let instance = engine::gpu::Instance::new(false)?;
    let target = Target { model: &a.model, gpu: &a.gpu, split: None, placement: a.placement, ctx: a.ctx, batch: a.batch, profile: false, draft: None, stream: Default::default() };
    let (path, _, mut opts) = options(store, &instance, &target)?;
    opts.sharing.models = a.max_models;
    let report = Model::place(&instance, &path, &opts)?;
    for line in report.lines() {
        println!("{line}");
    }
    Ok(())
}

/// A speed with one decimal, or three below 1 (experts read from disk).
fn rate(tokens_per_second: f64) -> String {
    if tokens_per_second < 1.0 { format!("{tokens_per_second:.3}") } else { format!("{tokens_per_second:.1}") }
}
