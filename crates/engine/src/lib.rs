//! LLM inference on Vulkan compute.

pub mod arch;
pub mod devices;
pub mod generate;
pub mod image;
pub mod gotmpl;
pub mod json;
pub mod kernels;
pub mod chat;
pub mod clip_vision;
pub mod gemma_audio;
pub mod gemma_vision;
pub mod inkling_vision;
pub mod model;
pub mod output;
pub mod placement;
pub mod prompt;
pub mod qwen_vision;
pub mod reference;
pub mod sampler;
mod stream_io;
pub mod repack;
pub mod tokenizer;
pub mod vision_prep;
pub mod vision;

pub use arch::{Activation, Arch, Gating, HParams, RopeScaling};
pub use model::{LoadOptions, Model, ModelInfo, ShardInfo};
pub use gpu;
