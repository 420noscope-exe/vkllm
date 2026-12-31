//! Adding GGUF files kept outside the store to it, without copying them.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};

use crate::huggingface::{quant, split_name};
use crate::name::ModelName;
use crate::pull::{Check, Progress, status};
use crate::store::Store;
use crate::{ImageConfig, Layer, MEDIA_DRAFT, MEDIA_MANIFEST, MEDIA_MODEL, MEDIA_MODEL_PART, MEDIA_PROJECTOR, Manifest};

/// The files that make up a model.
#[derive(Debug, Clone, Default)]
pub struct LinkFiles {
    /// The model's GGUF file; for a model split into several, the first
    /// (`…-00001-of-00003.gguf`), with the others beside it.
    pub model: PathBuf,
    /// A vision projector that goes with it.
    pub projector: Option<PathBuf>,
    /// A draft model for speculative decoding that goes with it.
    pub draft: Option<PathBuf>,
    /// The SHA-256 of the model's file, if it is known, so that it needn't be
    /// computed. It is not checked. Not for a split model.
    pub digest: Option<String>,
}

/// Gives GGUF files kept anywhere a name in the store, which gets links to
/// them (see [`Store::link_blob`]) and a manifest: the server, `vkllm run` and
/// the desktop app then find the model by that name. Replaces a model that has
/// the name already.
///
/// The store names files by their SHA-256, so all of every file is read once,
/// which `cb` follows and `cancel` stops. Before that, `check` is asked whether
/// the model can be run.
pub fn link(store: &Store, name: &ModelName, files: &LinkFiles, check: Check, cb: &mut dyn FnMut(&Progress), cancel: &AtomicBool) -> Result<()> {
    store.check_writable("link a model into")?;
    let gguf = gguf::GgufFile::open(&files.model)?;
    ensure!(gguf.architecture() != Some("clip"), "{} is a vision projector, not a model. Add the model it belongs to, with this file as its projector", files.model.display());
    check(&gguf.contents()).map_err(|e| anyhow::anyhow!("vkllm can't run {}: {e:#}", files.model.display()))?;
    let config = ImageConfig::from_gguf(&gguf);
    let model: Vec<PathBuf> = gguf.parts.iter().map(|p| p.path.clone()).collect();
    ensure!(files.digest.is_none() || model.len() == 1, "{} is split into {} files, so one SHA-256 isn't enough", files.model.display(), model.len());
    drop(gguf);
    // Before hours of reading, not after.
    for f in files.projector.iter().chain(&files.draft) {
        gguf::GgufFile::open(f)?;
    }

    let parts = model.iter().enumerate().map(|(i, f)| (if i == 0 { MEDIA_MODEL } else { MEDIA_MODEL_PART }, f));
    let extra = [(MEDIA_PROJECTOR, &files.projector), (MEDIA_DRAFT, &files.draft)];
    let mut layers = Vec::new();
    for (media, file) in parts.chain(extra.iter().filter_map(|(m, f)| Some((*m, f.as_ref()?)))) {
        let digest = match &files.digest {
            Some(d) if media == MEDIA_MODEL => format!("sha256:{}", d.trim().trim_start_matches("sha256:").to_ascii_lowercase()),
            _ => digest_of(file, cb, cancel)?,
        };
        store.link_blob(&digest, file)?;
        let name = (model.len() > 1 && matches!(media, MEDIA_MODEL | MEDIA_MODEL_PART)).then(|| file_name(file));
        layers.push(Layer { media_type: media.into(), digest, size: std::fs::metadata(file)?.len(), name });
    }
    let config = store.write_config(&config)?;
    store.write_manifest(name, &Manifest { schema_version: 2, media_type: MEDIA_MANIFEST.into(), config, layers })?;
    status(cb, "success");
    Ok(())
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The SHA-256 of a file, reporting how far it is.
fn digest_of(file: &Path, cb: &mut dyn FnMut(&Progress), cancel: &AtomicBool) -> Result<String> {
    let mut f = std::fs::File::open(file).with_context(|| format!("opening {}", file.display()))?;
    let mut p = Progress { status: format!("reading {}", file_name(file)), total: f.metadata()?.len(), ..Default::default() };
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    let mut shown = Instant::now();
    cb(&p);
    loop {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let n = f.read(&mut buf).with_context(|| format!("reading {}", file.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        p.completed += n as u64;
        if shown.elapsed() >= Duration::from_millis(100) || p.completed >= p.total {
            shown = Instant::now();
            cb(&p);
        }
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

/// A name for the model in `file`: its file name in lower case, with the
/// quantization as the tag (`Qwen3.5-0.8B-Q4_K_M.gguf`: `qwen3.5-0.8b:q4_k_m`).
pub fn suggest_name(file: &Path) -> String {
    let stem = file.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = split_name(&stem).map_or(stem.as_str(), |s| s.0);
    let (model, tag) = match quant(stem) {
        Some(q) if q.len() < stem.len() => (&stem[..stem.len() - q.len()], Some(q)),
        _ => (stem, None),
    };
    let clean = |s: &str| {
        let s: String = s.to_ascii_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '-' }).collect();
        s.trim_matches(['-', '.', '_']).to_owned()
    };
    let model = Some(clean(model)).filter(|m| !m.is_empty()).unwrap_or_else(|| "model".into());
    match tag {
        Some(t) => format!("{model}:{}", clean(t)),
        None => model,
    }
}
