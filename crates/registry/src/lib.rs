//! Model downloads (Ollama's registry and Hugging Face) and the local model store.
//!
//! Models are OCI-style images: a JSON *manifest* listing *layers*, each a
//! content-addressed blob (`sha256:<hex>`). The GGUF weights are the layer
//! with media type `application/vnd.ollama.image.model`; others hold the
//! prompt template, default parameters, system prompt and license.
//!
//! The store uses exactly Ollama's directory layout
//! (`manifests/<host>/<namespace>/<model>/<tag>` + `blobs/sha256-<hex>`), so a
//! store can be shared with Ollama, and models Ollama already downloaded are
//! found without downloading them again.

mod config;
pub mod huggingface;
mod link;
mod name;
mod pull;
mod store;

pub use config::Config;
pub use link::{LinkFiles, link, suggest_name};
pub use name::ModelName;
pub use pull::{Check, Progress, pull};
pub use store::{
    LocalModel, Origin, Store, chosen_dirs, count_models, default_root, dir_writable, free_space, loose_gguf_count,
    normalize_dir, ollama_stores, resolve_dir,
};

use serde::{Deserialize, Serialize};

/// Layer media type: GGUF weights. A split model from Ollama's registry has
/// one such layer for each of its files, in order (see
/// [`LocalModel::model_parts`]).
pub const MEDIA_MODEL: &str = "application/vnd.ollama.image.model";
/// Layer media type: one more file of a model split into several, whose first
/// is the [`MEDIA_MODEL`] layer. They follow it in order. vkllm's own, written
/// for split models from Hugging Face and linked ones.
pub const MEDIA_MODEL_PART: &str = "application/vnd.vkllm.image.model.part";
/// Layer media type: Go prompt template.
pub const MEDIA_TEMPLATE: &str = "application/vnd.ollama.image.template";
/// Layer media type: default generation options (JSON).
pub const MEDIA_PARAMS: &str = "application/vnd.ollama.image.params";
/// Layer media type: system prompt.
pub const MEDIA_SYSTEM: &str = "application/vnd.ollama.image.system";
/// Layer media type: license text.
pub const MEDIA_LICENSE: &str = "application/vnd.ollama.image.license";
/// Layer media type: vision projector (an image encoder; vkllm runs Qwen
/// 3.5/3.6's, see `LocalModel::projector_path`).
pub const MEDIA_PROJECTOR: &str = "application/vnd.ollama.image.projector";
/// Layer media type: a draft model for speculative decoding (Gemma 4's
/// multi-token-prediction "assistant", GGUF arch `gemma4-assistant`).
pub const MEDIA_DRAFT: &str = "application/vnd.ollama.image.draft";
/// Layer media type: LoRA adapter (not supported yet).
pub const MEDIA_ADAPTER: &str = "application/vnd.ollama.image.adapter";
/// Layer media type: preset chat messages (JSON).
pub const MEDIA_MESSAGES: &str = "application/vnd.ollama.image.messages";
/// Layer media type: one named tensor file of a tensor model (image generation).
pub const MEDIA_TENSOR: &str = "application/vnd.ollama.image.tensor";
/// Layer media type: one named JSON file of a tensor model.
pub const MEDIA_JSON: &str = "application/vnd.ollama.image.json";
/// Manifest media type (Docker distribution v2).
pub const MEDIA_MANIFEST: &str = "application/vnd.docker.distribution.manifest.v2+json";
/// Config blob media type.
pub const MEDIA_CONFIG: &str = "application/vnd.docker.container.image.v1+json";

/// An Ollama model manifest (Docker distribution v2 format): a config blob
/// plus layers (weights, template, params, ...), all addressed by sha256.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    /// Always 2.
    pub schema_version: u32,
    /// [`MEDIA_MANIFEST`].
    #[serde(default)]
    pub media_type: String,
    /// The config blob ([`ImageConfig`]).
    pub config: Layer,
    /// Content layers.
    pub layers: Vec<Layer>,
}

/// One blob of a manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Layer {
    /// What the blob holds (`MEDIA_*`).
    pub media_type: String,
    /// `sha256:<hex>`.
    pub digest: String,
    /// Bytes.
    pub size: u64,
    /// File name inside the model, for models stored as separate tensor
    /// files (`application/vnd.ollama.image.tensor`, e.g. image generation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Manifest {
    /// The first layer of a media type.
    pub fn layer(&self, media_type: &str) -> Option<&Layer> {
        self.layers.iter().find(|l| l.media_type == media_type)
    }

    /// Total bytes of all blobs.
    pub fn total_size(&self) -> u64 {
        self.config.size + self.layers.iter().map(|l| l.size).sum::<u64>()
    }
}

/// The image config blob. Ollama shows parts of it in `/api/show` and `/api/tags`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ImageConfig {
    /// Weights format, e.g. `gguf`.
    #[serde(default)]
    pub model_format: String,
    /// Architecture family, e.g. `qwen2`.
    #[serde(default)]
    pub model_family: String,
    /// All families involved.
    #[serde(default)]
    pub model_families: Option<Vec<String>>,
    /// Parameter count label, e.g. `494.03M`.
    #[serde(default)]
    pub model_type: String,
    /// Quantization label, e.g. `Q4_K_M`.
    #[serde(default)]
    pub file_type: String,
    /// Ollama's built-in prompt renderer, if the model uses one.
    #[serde(default)]
    pub renderer: Option<String>,
    /// Ollama's output parser (`harmony` for gpt-oss).
    #[serde(default)]
    pub parser: Option<String>,
    /// Capabilities declared by the publisher.
    #[serde(default)]
    pub capabilities: Option<Vec<String>>,
}

impl ImageConfig {
    /// Describes a GGUF model: its architecture, parameter count and quantization.
    pub fn from_gguf(f: &gguf::GgufFile) -> ImageConfig {
        ImageConfig {
            model_format: "gguf".into(),
            model_family: f.architecture().unwrap_or("").to_owned(),
            model_type: param_size(f.tensors.iter().map(|t| t.n_elements()).sum()),
            file_type: f.get_u64("general.file_type").map_or("unknown", gguf::GgmlType::file_type_name).to_owned(),
            ..Default::default()
        }
    }
}

/// "494.03M", "7.6B": Ollama's parameter_size.
pub fn param_size(n: u64) -> String {
    let n = n as f64;
    if n >= 1e9 {
        format!("{:.1}B", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.2}M", n / 1e6)
    } else {
        format!("{:.0}K", n / 1e3)
    }
}

/// Turns `sha256:abcd…` into the blob file name `sha256-abcd…`, rejecting
/// anything that isn't a well-formed digest (digests come from the network
/// and end up in file paths).
pub fn digest_file_name(digest: &str) -> anyhow::Result<String> {
    let hex = digest
        .strip_prefix("sha256:")
        .or_else(|| digest.strip_prefix("sha256-"))
        .ok_or_else(|| anyhow::anyhow!("unsupported digest {digest:?}"))?;
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        anyhow::bail!("malformed digest {digest:?}");
    }
    Ok(format!("sha256-{}", hex.to_ascii_lowercase()))
}
