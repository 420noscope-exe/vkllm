//! The options for reading a mixture-of-experts model's experts from disk
//! while it runs, shared by `run`, `bench` and `serve`.

use anyhow::Result;
use clap::Args;
use engine::model::{CoreWeights, StreamMode, StreamOptions, parse_size};

#[derive(Args, Clone, Default)]
#[command(next_help_heading = "Models larger than VRAM (mixture-of-experts models read from disk as they run)")]
pub struct StreamArgs {
    /// Read experts from disk as they are needed: `auto` (when the model
    /// doesn't fit in VRAM), `on`, or `off` (what doesn't fit goes to system
    /// memory) (default: $VKLLM_STREAM_EXPERTS, else `auto`).
    #[arg(long, value_name = "MODE")]
    pub stream_experts: Option<StreamMode>,
    /// Most system memory to cache experts in, e.g. `16G` (default:
    /// $VKLLM_STREAM_RAM, else three quarters of what is free, less while
    /// other programs need it; `0` turns this cache off).
    #[arg(long, value_name = "SIZE", value_parser = parse_size)]
    pub stream_ram: Option<u64>,
    /// Most VRAM per device to keep experts in (default:
    /// $VKLLM_STREAM_VRAM, else all that the rest of the model leaves free).
    #[arg(long, value_name = "SIZE", value_parser = parse_size)]
    pub stream_vram: Option<u64>,
    /// How the weights every token needs are kept: `q8` (16- and 32-bit
    /// matrices as 8-bit, leaving more VRAM to experts), `file` (as they are
    /// in the file) or `auto` (`q8` for Ergo, `file` for others) (default:
    /// $VKLLM_STREAM_CORE, else `auto`).
    #[arg(long, value_name = "TYPE")]
    pub stream_core: Option<CoreWeights>,
    /// A copy of the model file on another drive, to read from both at once
    /// (repeatable; of a split model, the first file) (default:
    /// $VKLLM_STREAM_MIRRORS, separated like $PATH).
    #[arg(long, value_name = "FILE")]
    pub stream_mirror: Vec<std::path::PathBuf>,
}

impl StreamArgs {
    /// The flags, with the environment for those not given.
    pub fn options(&self) -> Result<StreamOptions> {
        let env = StreamOptions::from_env()?;
        Ok(StreamOptions {
            mode: self.stream_experts.unwrap_or(env.mode),
            ram: self.stream_ram.or(env.ram),
            vram: self.stream_vram.or(env.vram),
            core: self.stream_core.unwrap_or(env.core),
            mirrors: if self.stream_mirror.is_empty() { env.mirrors } else { self.stream_mirror.clone() },
        })
    }
}
