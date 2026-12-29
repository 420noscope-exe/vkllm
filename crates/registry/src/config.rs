//! Persistent user settings, in `$VKLLM_CONFIG`, else
//! `$XDG_CONFIG_HOME/vkllm/config.json` (`~/.config/vkllm/config.json`) on
//! Linux and `%APPDATA%\vkllm\config.json` on Windows.

use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Saved settings: model directories (`vkllm config models`, or the Models
/// tab of `vkllm-ui`) and the defaults `vkllm-ui` saves for `serve` and
/// `run`. Flags and environment variables win over all of them.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    /// Model directories. New models are written to the first; all are read.
    /// Written by `vkllm config models` and by the Models tab of `vkllm-ui`;
    /// `--models` and `$VKLLM_MODELS` win over it (see [`crate::chosen_dirs`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<PathBuf>,
    /// Default device spec for `serve` and `run` (as `--gpu`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub devices: Option<String>,
    /// Default layer shares per device (as `--split`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<Vec<f32>>,
    /// Default layer placement on two or more devices without a split (as
    /// `--placement`: `auto`, `fewest` or `legacy`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<String>,
    /// Default server address (as `serve --host`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// Default server context length (as `serve --ctx`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<usize>,
    /// Default keep-alive (as `serve --keep-alive`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<String>,
    /// Default number of models loaded at once (as `serve --max-models`; 0
    /// or not set: as many as fit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_models: Option<usize>,
}

impl Config {
    /// Where the config file is (whether or not it exists).
    pub fn path() -> Option<PathBuf> {
        if let Some(p) = std::env::var_os("VKLLM_CONFIG") {
            return Some(PathBuf::from(p));
        }
        let base = if cfg!(windows) {
            std::env::var_os("APPDATA").map(PathBuf::from)
        } else {
            std::env::var_os("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        };
        base.map(|b| b.join("vkllm").join("config.json"))
    }

    /// The saved settings (defaults if there is no config file yet).
    pub fn load() -> Result<Config> {
        let Some(path) = Self::path() else { return Ok(Config::default()) };
        match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Config::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// Writes the settings atomically and returns the file path.
    pub fn save(&self) -> Result<PathBuf> {
        let path = Self::path().context("cannot determine a config directory")?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(path)
    }
}
