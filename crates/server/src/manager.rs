//! What the server loads: language and image models with the templates and
//! defaults they are asked with, for the [`crate::scheduler`], which decides
//! when.

use std::path::PathBuf;
use std::sync::Arc;

use engine::generate::{GenerateParams, apply_options};
use engine::gpu::Instance;
use engine::model::StreamMode;
use engine::prompt::PromptFormat;
use engine::{LoadOptions, Model, NoRoom, Sharing};
use registry::{LocalModel, ModelName, Store};
use serde_json::{Value, json};

use crate::scheduler::{Host, LoadError, Status, Want};
use crate::util::KeepAlive;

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
    /// How many models may be loaded at once (0: as many as fit in VRAM).
    /// From two up, each is loaded for its share of the VRAM (see
    /// [`engine::Sharing`]).
    pub max_models: usize,
}

/// A loaded language model and how it is asked.
pub struct Loaded {
    pub model: Model,
    /// From the model's name in the store; another name for the same weights
    /// changes only this.
    pub about: About,
}

/// What a language model's entry in the store says about it: templates,
/// defaults and what it can do.
pub struct About {
    pub name: ModelName,
    pub local: LocalModel,
    /// How prompts are rendered (Ollama template, else the GGUF's Jinja).
    pub format: PromptFormat,
    /// Special output format (gpt-oss harmony, Gemma 4 channels), if any.
    pub output: engine::output::OutputFormat,
    pub defaults: GenerateParams,
    pub system: Option<String>,
    pub capabilities: Vec<&'static str>,
}

/// A loaded image generation model.
pub struct LoadedImage {
    pub name: ModelName,
    pub digest: String,
    pub model: engine::image::ImageModel,
}

/// Any loaded model.
pub enum AnyModel {
    Text(Box<Loaded>),
    Image(Box<LoadedImage>),
}

impl AnyModel {
    /// The language model it is.
    pub fn text(&mut self) -> Result<&mut Loaded, ApiError> {
        match self {
            AnyModel::Text(l) => Ok(l),
            AnyModel::Image(i) => Err(ApiError::bad(format!("{} generates images, not text", i.name.display()))),
        }
    }

    /// The image model it is.
    pub fn image(&mut self) -> Result<&mut LoadedImage, ApiError> {
        match self {
            AnyModel::Image(i) => Ok(i),
            AnyModel::Text(l) => Err(ApiError::bad(format!("{} does not generate images", l.about.name.display()))),
        }
    }
}

/// What a request's model is loaded from.
#[derive(Clone)]
pub struct Source {
    name: ModelName,
    local: LocalModel,
    num_batch: usize,
    /// An image model's pipeline.
    pipeline: Option<String>,
}

/// Loads models from the store onto the devices.
pub struct Models {
    store: Store,
    instance: Arc<Instance>,
    cfg: ServerConfig,
    /// The devices' VRAM in all.
    vram: u64,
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

/// The model called `model` in the store.
fn resolve(store: &Store, model: &str) -> Result<(ModelName, LocalModel), ApiError> {
    let name = ModelName::parse(model).map_err(|e| ApiError::bad(format!("{e:#}")))?;
    let local = store.get(&name)?.ok_or_else(|| ApiError::not_found(format!("model \"{model}\" not found, try pulling it first")))?;
    Ok((name, local))
}

/// What a request for the language model `model` with `options`
/// (`num_ctx` and `num_batch` count here) needs loaded.
pub fn want(store: &Store, cfg: &ServerConfig, model: &str, options: &Value) -> Result<Want<Source>, ApiError> {
    let (name, local) = resolve(store, model)?;
    let option = |key: &str| options.get(key).and_then(Value::as_u64).map(|v| v as usize);
    let weights = local.manifest.layer(registry::MEDIA_MODEL).map_or_else(|| local.digest.clone(), |l| l.digest.clone());
    Ok(Want {
        name: name.display(),
        weights,
        num_ctx: option("num_ctx").unwrap_or(cfg.num_ctx),
        // Told to read experts from disk, it takes what VRAM there is to keep them in.
        exclusive: cfg.stream.mode == StreamMode::On,
        local: Source { name, local, num_batch: option("num_batch").unwrap_or(cfg.num_batch), pipeline: None },
    })
}

/// What a request for the image model `model` needs loaded.
pub fn want_image(store: &Store, model: &str) -> Result<Want<Source>, ApiError> {
    let (name, local) = resolve(store, model)?;
    let pipeline = local.pipeline(store).unwrap_or_default();
    if !engine::image::supported(&pipeline) {
        return Err(ApiError::bad(format!("{model} ({pipeline}) is not supported yet")));
    }
    Ok(Want {
        name: name.display(),
        weights: local.digest.clone(),
        num_ctx: 0,
        // Its parts go wherever there is room, system memory included.
        exclusive: true,
        local: Source { name, local, num_batch: 0, pipeline: Some(pipeline) },
    })
}

impl Models {
    /// Models from `store`, loaded as `cfg` says.
    pub fn new(store: Store, instance: Arc<Instance>, cfg: ServerConfig) -> anyhow::Result<Self> {
        let picked = |d: &engine::gpu::DeviceInfo| {
            if cfg.devices.is_empty() { d.unsupported.is_none() && !d.is_cpu() } else { cfg.devices.contains(&d.index) }
        };
        let vram = instance.devices()?.iter().filter(|d| picked(d)).map(|d| d.device_local_total()).sum();
        Ok(Models { store, instance, cfg, vram })
    }

    /// The file of the language model `want` and how to load it.
    fn load_options(&self, want: &Want<Source>, sharing: &Sharing) -> anyhow::Result<(PathBuf, LoadOptions)> {
        let Source { local, num_batch, .. } = &want.local;
        // A variable set to 0 turns a feature off.
        let off = |var: &str| std::env::var(var).as_deref() == Ok("0");
        let opts = LoadOptions {
            devices: self.cfg.devices.clone(),
            split: self.cfg.split.clone(),
            n_ctx: want.num_ctx,
            n_batch: *num_batch,
            allow_host_memory: self.cfg.allow_host_memory,
            profile: false,
            reserve_last: 0,
            // Gemma 4's draft model for speculative decoding ($VKLLM_DRAFT=0: don't load it).
            draft: if off("VKLLM_DRAFT") { None } else { local.draft_path(&self.store)? },
            // Multi-token prediction heads: Qwen 3.5/3.6's unless $VKLLM_DRAFT is 0,
            // Nemotron 3.5's only when it asks for drafts.
            nextn: engine::model::nextn_from_env(),
            // The image encoder in the vision projector, for the families that
            // have one (Qwen, Gemma, LLaVA, Inkling 2; $VKLLM_VISION=0: don't load it).
            projector: if off("VKLLM_VISION") { None } else { local.projector_path(&self.store)? },
            placement: self.cfg.placement,
            stream: self.cfg.stream.clone(),
            parts: local.model_parts(&self.store)?,
            sharing: sharing.clone(),
        };
        Ok((local.model_path(&self.store)?, opts))
    }

    fn load_text(&self, want: &Want<Source>, sharing: &Sharing) -> Result<Loaded, LoadError> {
        let (path, opts) = self.load_options(want, sharing).map_err(|e| LoadError::Failed(e.into()))?;
        runlog::record!("loading {}", want.name);
        let mut model = Model::load(&self.instance, &path, &opts).map_err(|e| match e.downcast_ref::<NoRoom>() {
            Some(_) => LoadError::NoRoom(format!("{e:#}")),
            None => LoadError::Failed(ApiError::internal(format!("loading {}: {e:#}", want.name))),
        })?;
        if let Some(dp) = &opts.draft {
            match model.load_draft(dp) {
                Ok(()) => runlog::note!("draft model loaded (speculative decoding)"),
                Err(e) => runlog::note!("draft model not used: {e:#}"),
            }
        }
        let about = self.about(want.local.name.clone(), want.local.local.clone(), &model).map_err(LoadError::Failed)?;
        Ok(Loaded { model, about })
    }

    fn load_image(&self, want: &Want<Source>, pipeline: &str) -> Result<LoadedImage, ApiError> {
        let Source { name, local, .. } = &want.local;
        let infos = self.instance.devices()?;
        runlog::record!("loading {}", want.name);
        let files = engine::image::ModelFiles::new(local.tensor_files(&self.store)?);
        let (model, placed) = engine::image::ImageModel::load(&self.instance, &infos, &self.cfg.devices, pipeline, &files)
            .map_err(|e| ApiError::internal(format!("loading {}: {e:#}", want.name)))?;
        runlog::note!("{} is on {placed}", want.name);
        Ok(LoadedImage { name: name.clone(), digest: local.digest.clone(), model })
    }

    /// The templates and defaults of `local`, for a loaded `model`.
    fn about(&self, name: ModelName, local: LocalModel, model: &Model) -> Result<About, ApiError> {
        let go_template = local.template(&self.store)?;
        let config = local.config(&self.store);
        let format = PromptFormat::for_model(model, go_template.as_deref(), config.renderer.as_deref(), config.parser.as_deref())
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
        Ok(About { system: local.system(&self.store)?, name, local, format, output, defaults, capabilities: caps })
    }
}

impl Host for Models {
    type Local = Source;
    type Loaded = AnyModel;

    fn load(&self, want: &Want<Source>, sharing: &Sharing) -> Result<AnyModel, LoadError> {
        match &want.local.pipeline {
            Some(p) => self.load_image(want, p).map(|i| AnyModel::Image(Box::new(i))).map_err(LoadError::Failed),
            None => self.load_text(want, sharing).map(|l| AnyModel::Text(Box::new(l))),
        }
    }

    fn adopt(&self, loaded: &mut AnyModel, want: &Want<Source>) -> Result<bool, ApiError> {
        let Source { name, local, .. } = &want.local;
        let AnyModel::Text(l) = loaded else { return Ok(false) };
        if l.about.name == *name && l.about.local.digest == local.digest {
            return Ok(false);
        }
        l.about = self.about(name.clone(), local.clone(), &l.model)?;
        Ok(true)
    }

    fn status(&self, loaded: &AnyModel) -> Status {
        match loaded {
            AnyModel::Text(l) => {
                // Bytes of weights, KV cache and scratch, and the part of them
                // in VRAM; the rest went to system memory because it was full.
                let shards = l.model.shards();
                let (size, size_vram) = shards.iter().fold((0, 0), |(all, vram), s| {
                    let parts = [(s.weight_bytes, s.weights_in_host_memory), (s.cache_bytes, s.cache_in_host_memory), (s.scratch_bytes, s.scratch_in_host_memory)];
                    (all + parts.iter().map(|p| p.0).sum::<u64>(), vram + parts.iter().filter(|p| !p.1).map(|p| p.0).sum::<u64>())
                });
                let name = l.about.name.display();
                Status {
                    n_ctx: l.model.n_ctx,
                    weight_bytes: shards.iter().map(|s| s.weight_bytes).sum(),
                    in_vram: size == size_vram && l.model.stream_stats().is_none(),
                    devices: l.model.device_shares(),
                    ps: json!({
                        "name": name,
                        "model": name,
                        "size": size,
                        "digest": l.about.local.digest,
                        "details": crate::ollama::details(&l.about.local.config(&self.store), Some(&l.model)),
                        "size_vram": size_vram,
                        "context_length": l.model.n_ctx,
                    }),
                    name,
                }
            }
            AnyModel::Image(i) => {
                let name = i.name.display();
                let cfg = self.store.get(&i.name).ok().flatten().map(|m| m.config(&self.store)).unwrap_or_default();
                Status {
                    ps: json!({
                        "name": name,
                        "model": name,
                        "size": 0,
                        "digest": i.digest,
                        "details": crate::ollama::details(&cfg, None),
                        "size_vram": 0,
                    }),
                    name,
                    ..Status::default()
                }
            }
        }
    }

    fn trim(&self, loaded: &mut AnyModel) -> u64 {
        match loaded {
            AnyModel::Text(l) => l.model.drop_snapshots(),
            AnyModel::Image(_) => 0,
        }
    }

    fn vram(&self) -> u64 {
        self.vram
    }
}
