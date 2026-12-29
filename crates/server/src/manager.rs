//! Owns the loaded model on a single worker thread. Requests run one at a
//! time (like Ollama with OLLAMA_NUM_PARALLEL=1); switching models unloads
//! the previous one first so two never compete for VRAM, and idle models are
//! unloaded after their keep-alive expires.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use engine::generate::{GenerateParams, apply_options};
use engine::prompt::PromptFormat;
use engine::gpu::Instance;
use engine::{LoadOptions, Model};
use registry::{LocalModel, ModelName, Store};
use serde_json::{Value, json};

use crate::util::{KeepAlive, rfc3339};

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub msg: String,
}

impl ApiError {
    pub fn bad(msg: impl Into<String>) -> Self {
        ApiError { status: 400, msg: msg.into() }
    }
    pub fn not_found(msg: impl Into<String>) -> Self {
        ApiError { status: 404, msg: msg.into() }
    }
    /// Something went wrong here, not in the request. It is also noted in the
    /// server's log, so `e` must not quote what the request holds.
    pub fn internal(e: impl std::fmt::Display) -> Self {
        runlog::note!("error: {e}");
        ApiError { status: 500, msg: e.to_string() }
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        ApiError::internal(format!("{e:#}"))
    }
}

/// Server-wide load defaults (from `vkllm serve` flags, environment and config).
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Device indices (empty: every usable GPU).
    pub devices: Vec<usize>,
    /// Layer shares per device (`None`: by `placement`).
    pub split: Option<Vec<f32>>,
    /// How layers go onto two or more devices without `split` (see
    /// [`engine::placement`]).
    pub placement: engine::placement::Placement,
    /// Default context length (0: by VRAM); requests may override it.
    pub num_ctx: usize,
    /// Default prompt batch size; requests may override it.
    pub num_batch: usize,
    /// How long idle models stay loaded.
    pub keep_alive: KeepAlive,
    /// Allow weights and KV cache in system memory when VRAM is full.
    pub allow_host_memory: bool,
    /// Reading experts from disk when a model doesn't fit in VRAM.
    pub stream: engine::model::StreamOptions,
}

pub struct Loaded {
    pub name: ModelName,
    pub local: LocalModel,
    pub model: Model,
    /// How prompts are rendered (Ollama template, else the GGUF's Jinja).
    pub format: PromptFormat,
    /// Special output format (gpt-oss harmony, Gemma 4 channels), if any.
    pub output: engine::output::OutputFormat,
    pub defaults: GenerateParams,
    pub system: Option<String>,
    pub capabilities: Vec<&'static str>,
    pub n_ctx: usize,
    pub expires: Option<Instant>,
    pub expires_at: SystemTime,
    /// Bytes of weights, KV cache and scratch (`size` in /api/ps).
    pub size: u64,
    /// The part of `size` in VRAM; the rest went to system memory because VRAM was full.
    pub size_vram: u64,
}

/// A loaded image generation model.
pub struct LoadedImage {
    pub name: ModelName,
    pub digest: String,
    pub model: engine::image::ImageModel,
    pub expires: Option<Instant>,
    pub expires_at: SystemTime,
}

pub struct Manager {
    pub store: Store,
    instance: Arc<Instance>,
    pub cfg: ServerConfig,
    pub loaded: Option<Loaded>,
    /// At most one of `loaded` and `image` is set.
    pub image: Option<LoadedImage>,
    ps: Arc<Mutex<Vec<Value>>>,
}

/// What a model can do, from its templates and vocabulary (Ollama's
/// `capabilities`), plus what its Ollama output parser handles (`parser`:
/// `nemotron-3-nano`, `nemotron-3.5-nano`, `qwen3.5` and `qwen4` read reasoning and tool calls).
/// `renderer` is the config's renderer, which with `parser` decides whether
/// the GGUF's template replaces Ollama's ([`engine::prompt::prefers_gguf_template`]).
pub fn capabilities(
    jinja: Option<&str>,
    go: Option<&str>,
    tok: Option<&engine::tokenizer::Tokenizer>,
    renderer: Option<&str>,
    parser: Option<&str>,
) -> Vec<&'static str> {
    // Like Ollama: the template in use decides (Ollama's, else the GGUF's).
    // A bare `{{ .Prompt }}` (Gemma 4's tags, which Ollama renders in code)
    // leaves it to the GGUF's, as `PromptFormat::for_model` does.
    let gguf_preferred = engine::prompt::prefers_gguf_template(go, jinja, renderer, parser);
    let go = go.filter(|_| !gguf_preferred);
    let t = go.filter(|g| !g.trim().is_empty() && g.trim() != "{{ .Prompt }}").or(jinja).unwrap_or("");
    let mut caps = vec!["completion"];
    let parsed = matches!(parser, Some("nemotron-3-nano" | "nemotron-3.5-nano" | "qwen3.5" | "qwen4"));
    if t.contains("tools") || t.contains(".Tools") || parsed {
        caps.push("tools");
    }
    if t.contains("<think>") || t.contains("enable_thinking") || t.contains(".Thinking") || t.contains("reasoning_content") || parsed {
        caps.push("thinking");
    }
    // Ollama reports insert when the prompt template handles a suffix (not
    // through llama.cpp's server, which it uses for a preferred GGUF template).
    let insert = match go {
        Some(g) => g.contains(".Suffix"),
        None => !gguf_preferred && tok.is_some_and(|t| fim_tokens(t).is_some()),
    };
    if insert {
        caps.push("insert");
    }
    caps
}

/// (prefix, suffix, middle) fill-in-the-middle markers, if the vocabulary has them.
pub fn fim_tokens(tok: &engine::tokenizer::Tokenizer) -> Option<(&'static str, &'static str, &'static str)> {
    const SETS: &[(&str, &str, &str)] = &[
        ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
        ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
        ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"),
        ("<PRE>", "<SUF>", "<MID>"),
    ];
    SETS.iter().copied().find(|(p, s, m)| [p, s, m].iter().all(|t| tok.token_id(t).is_some()))
}

impl Manager {
    pub fn new(store: Store, instance: Arc<Instance>, cfg: ServerConfig, ps: Arc<Mutex<Vec<Value>>>) -> Self {
        Manager { store, instance, cfg, loaded: None, image: None, ps }
    }

    pub fn resolve(&self, model: &str) -> Result<(ModelName, LocalModel), ApiError> {
        let name = ModelName::parse(model).map_err(|e| ApiError::bad(format!("{e:#}")))?;
        let local = self
            .store
            .get(&name)?
            .ok_or_else(|| ApiError::not_found(format!("model \"{model}\" not found, try pulling it first")))?;
        Ok((name, local))
    }

    /// Makes `model` the loaded model (loading it if needed). Returns the load time.
    pub fn load(&mut self, model: &str, options: &Value) -> Result<Duration, ApiError> {
        let (name, local) = self.resolve(model)?;
        let num_ctx = options.get("num_ctx").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(self.cfg.num_ctx);
        let num_batch = options.get("num_batch").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(self.cfg.num_batch);
        // 0: automatic, so whatever the loaded model got is right.
        let ctx_ok = |n: usize| num_ctx == 0 || n == num_ctx.max(16);
        if let Some(l) = &self.loaded
            && l.name == name
            && l.local.digest == local.digest
            && ctx_ok(l.n_ctx)
        {
            return Ok(Duration::ZERO);
        }
        let weights = |m: &LocalModel| m.manifest.layer(registry::MEDIA_MODEL).map(|l| l.digest.clone());
        let t = Instant::now();
        // Same weights under another name (e.g. made with /api/create): keep
        // the GPU copy and KV cache, swap only templates and defaults.
        if let Some(prev) = self.loaded.take() {
            if weights(&prev.local) == weights(&local) && ctx_ok(prev.n_ctx) {
                let l = self.describe(name, local, prev.model)?;
                self.loaded = Some(l);
                self.touch(None);
                return Ok(t.elapsed());
            }
            self.loaded = Some(prev);
        }
        // Free the previous model's memory before loading the next.
        self.unload();
        let path = local.model_path(&self.store)?;
        // Gemma 4's draft model for speculative decoding ($VKLLM_DRAFT=0: don't load it).
        let draft = if std::env::var("VKLLM_DRAFT").as_deref() == Ok("0") { None } else { local.draft_path(&self.store)? };
        let opts = LoadOptions {
            devices: self.cfg.devices.clone(),
            split: self.cfg.split.clone(),
            n_ctx: num_ctx,
            n_batch: num_batch,
            allow_host_memory: self.cfg.allow_host_memory,
            profile: false,
            reserve_last: 0,
            draft: draft.clone(),
            // Multi-token prediction heads: Qwen 3.5/3.6's unless $VKLLM_DRAFT is 0,
            // Nemotron 3.5's only when it asks for drafts.
            nextn: engine::model::nextn_from_env(),
            // The image encoder in the vision projector, for the families that
            // have one (Qwen, Gemma, LLaVA, Inkling 2; $VKLLM_VISION=0: don't load it).
            projector: if std::env::var("VKLLM_VISION").as_deref() == Ok("0") { None } else { local.projector_path(&self.store)? },
            placement: self.cfg.placement,
            stream: self.cfg.stream.clone(),
            parts: local.model_parts(&self.store)?,
        };
        runlog::record!("loading {}", name.display());
        let mut model = Model::load(&self.instance, &path, &opts).map_err(|e| ApiError::internal(format!("loading {model}: {e:#}")))?;
        if let Some(dp) = &draft {
            match model.load_draft(dp) {
                Ok(()) => runlog::note!("draft model loaded (speculative decoding)"),
                Err(e) => runlog::note!("draft model not used: {e:#}"),
            }
        }
        let on: Vec<String> = model.shards().iter().map(|s| s.device.index.to_string()).collect();
        runlog::note!(
            "loaded {} in {:.2}s on device{} {}, context {}",
            name.display(),
            t.elapsed().as_secs_f64(),
            if on.len() == 1 { "" } else { "s" },
            on.join(", "),
            model.n_ctx
        );
        let l = self.describe(name, local, model)?;
        self.loaded = Some(l);
        self.touch(None);
        Ok(t.elapsed())
    }

    /// Makes the image model `model` the loaded one. Returns the load time.
    pub fn load_image(&mut self, model: &str) -> Result<Duration, ApiError> {
        let (name, local) = self.resolve(model)?;
        if self.image.as_ref().is_some_and(|i| i.name == name && i.digest == local.digest) {
            return Ok(Duration::ZERO);
        }
        let pipeline = local.pipeline(&self.store).unwrap_or_default();
        if !engine::image::supported(&pipeline) {
            return Err(ApiError::bad(format!("{model} ({pipeline}) is not supported yet")));
        }
        self.unload();
        let t = Instant::now();
        let infos = self.instance.devices()?;
        runlog::record!("loading {}", name.display());
        let files = engine::image::ModelFiles::new(local.tensor_files(&self.store)?);
        let (img, placed) = engine::image::ImageModel::load(&self.instance, &infos, &self.cfg.devices, &pipeline, &files)
            .map_err(|e| ApiError::internal(format!("loading {model}: {e:#}")))?;
        runlog::note!("loaded {} in {:.2}s on {placed}", name.display(), t.elapsed().as_secs_f64());
        self.image = Some(LoadedImage { name, digest: local.digest, model: img, expires: None, expires_at: SystemTime::now() });
        self.touch(None);
        Ok(t.elapsed())
    }

    /// Wraps a loaded model with the templates and defaults of `local`.
    fn describe(&self, name: ModelName, local: LocalModel, model: Model) -> Result<Loaded, ApiError> {
        let go_template = local.template(&self.store)?;
        let config = local.config(&self.store);
        let format = PromptFormat::for_model(&model, go_template.as_deref(), config.renderer.as_deref(), config.parser.as_deref())
            .map_err(|e| ApiError::internal(format!("{e:#}")))?;
        let parser = config.parser;
        let output = engine::output::OutputFormat::for_prompt(&model.info.architecture, parser.as_deref(), &format);
        let mut defaults = GenerateParams::default();
        if let Some(p) = local.params(&self.store)? {
            apply_options(&mut defaults, &Value::Object(p));
        }
        let mut caps =
            capabilities(model.info.chat_template.as_deref(), go_template.as_deref(), Some(&model.tokenizer), config.renderer.as_deref(), parser.as_deref());
        for c in format.renderer_capabilities() {
            if !caps.contains(c) {
                caps.push(c);
            }
        }
        if model.supports_images() {
            caps.push("vision");
        }
        if model.supports_audio() {
            caps.push("audio");
        }
        let (size, size_vram) = model.shards().iter().fold((0, 0), |(all, vram), s| {
            let parts = [(s.weight_bytes, s.weights_in_host_memory), (s.cache_bytes, s.cache_in_host_memory), (s.scratch_bytes, s.scratch_in_host_memory)];
            (all + parts.iter().map(|p| p.0).sum::<u64>(), vram + parts.iter().filter(|p| !p.1).map(|p| p.0).sum::<u64>())
        });
        Ok(Loaded {
            system: local.system(&self.store)?,
            n_ctx: model.n_ctx,
            name,
            local,
            model,
            format,
            output,
            defaults,
            capabilities: caps,
            expires: None,
            expires_at: SystemTime::now(),
            size,
            size_vram,
        })
    }

    pub fn current(&mut self) -> &mut Loaded {
        self.loaded.as_mut().expect("no model loaded")
    }

    /// Restarts the keep-alive timer (`None`: the server default). Zero unloads now.
    pub fn touch(&mut self, ka: Option<KeepAlive>) {
        let ka = ka.unwrap_or(self.cfg.keep_alive);
        if ka == KeepAlive::For(Duration::ZERO) {
            self.unload();
            return;
        }
        let (expires, expires_at) = match ka {
            KeepAlive::Forever => (None, SystemTime::UNIX_EPOCH + Duration::from_secs(253_402_300_799)), // year 9999
            KeepAlive::For(d) => (Some(Instant::now() + d), SystemTime::now() + d),
        };
        if let Some(l) = &mut self.loaded {
            (l.expires, l.expires_at) = (expires, expires_at);
        }
        if let Some(i) = &mut self.image {
            (i.expires, i.expires_at) = (expires, expires_at);
        }
        self.update_ps();
    }

    pub fn unload(&mut self) {
        if let Some(l) = self.loaded.take() {
            runlog::note!("unloading {}", l.name.display());
            drop(l);
        }
        if let Some(i) = self.image.take() {
            runlog::note!("unloading {}", i.name.display());
            drop(i);
        }
        self.update_ps();
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.loaded.as_ref().and_then(|l| l.expires).or(self.image.as_ref().and_then(|i| i.expires))
    }

    /// Unloads the model if its keep-alive has passed.
    pub fn expire(&mut self) {
        if self.deadline().is_some_and(|d| d <= Instant::now()) {
            self.unload();
        }
    }

    fn update_ps(&self) {
        let mut ps = self.ps.lock().unwrap_or_else(|e| e.into_inner());
        ps.clear();
        if let Some(l) = &self.loaded {
            let cfg = l.local.config(&self.store);
            ps.push(json!({
                "name": l.name.display(),
                "model": l.name.display(),
                "size": l.size,
                "digest": l.local.digest,
                "details": crate::ollama::details(&cfg, Some(&l.model)),
                "expires_at": rfc3339(l.expires_at),
                "size_vram": l.size_vram,
                "context_length": l.n_ctx,
            }));
        }
        if let Some(i) = &self.image {
            let cfg = self.store.get(&i.name).ok().flatten().map(|m| m.config(&self.store)).unwrap_or_default();
            ps.push(json!({
                "name": i.name.display(),
                "model": i.name.display(),
                "size": 0,
                "digest": i.digest,
                "details": crate::ollama::details(&cfg, None),
                "expires_at": rfc3339(i.expires_at),
                "size_vram": 0,
            }));
        }
    }
}
