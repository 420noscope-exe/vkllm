//! `vkllm link`: gives a GGUF file kept outside the model store a name in it,
//! without copying it.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Args;
use registry::{ImageConfig, Layer, MEDIA_DRAFT, MEDIA_MODEL, MEDIA_PROJECTOR, Manifest, ModelName, Store};
use sha2::{Digest, Sha256};

use crate::progress::human_bytes;

#[derive(Args)]
pub struct LinkArgs {
    /// Name to give the model, e.g. `ergo` or `ergo:q2`.
    name: String,
    /// The model's GGUF file. It stays where it is; the store gets a link to it.
    file: PathBuf,
    /// Draft model for speculative decoding that goes with it.
    #[arg(long, value_name = "FILE")]
    draft: Option<PathBuf>,
    /// Vision projector that goes with it.
    #[arg(long, value_name = "FILE")]
    projector: Option<PathBuf>,
    /// The SHA-256 of the model file, if you know it (64 hex digits), instead of reading
    /// the whole file to compute it. It is not checked.
    #[arg(long, value_name = "SHA256")]
    digest: Option<String>,
}

/// `vkllm link`: links the files into the store under their digests and
/// writes the model's manifest.
pub fn cmd_link(store: &Store, a: LinkArgs) -> Result<()> {
    let name = ModelName::parse(&a.name)?;
    store.check_writable("link a model into")?;
    let gguf = gguf::GgufFile::open(&a.file)?;
    ensure!(gguf.parts.len() == 1, "{} is split into {} files, which the store can't hold; run it by its path", a.file.display(), gguf.parts.len());
    let config = ImageConfig {
        model_format: "gguf".into(),
        model_family: gguf.architecture().unwrap_or("").to_owned(),
        model_type: server::param_size(gguf.tensors.iter().map(|t| t.n_elements()).sum()),
        file_type: gguf.get_u64("general.file_type").map_or("unknown", gguf::GgmlType::file_type_name).to_owned(),
        ..Default::default()
    };
    drop(gguf);

    let mut layers = vec![link(store, MEDIA_MODEL, &a.file, a.digest.as_deref())?];
    for (media, file) in [(MEDIA_PROJECTOR, &a.projector), (MEDIA_DRAFT, &a.draft)] {
        if let Some(f) = file {
            gguf::GgufFile::open(f)?;
            layers.push(link(store, media, f, None)?);
        }
    }
    let bytes = serde_json::to_vec(&config)?;
    let digest = format!("sha256:{:x}", Sha256::digest(&bytes));
    store.write_blob(&digest, bytes.as_slice())?;
    let config = Layer { media_type: registry::MEDIA_CONFIG.into(), digest, size: bytes.len() as u64, name: None };
    store.write_manifest(&name, &Manifest { schema_version: 2, media_type: registry::MEDIA_MANIFEST.into(), config, layers })?;
    println!("linked '{}' to {}", name.display(), a.file.display());
    Ok(())
}

/// Links one file into the store and describes it for the manifest.
fn link(store: &Store, media: &str, file: &Path, known: Option<&str>) -> Result<Layer> {
    let digest = match known {
        Some(d) => format!("sha256:{}", d.trim().trim_start_matches("sha256:").to_ascii_lowercase()),
        None => digest_of(file)?,
    };
    store.link_blob(&digest, file)?;
    Ok(Layer { media_type: media.into(), digest, size: std::fs::metadata(file)?.len(), name: None })
}

/// The SHA-256 of a file, showing how far it is.
fn digest_of(file: &Path) -> Result<String> {
    let mut f = std::fs::File::open(file).with_context(|| format!("opening {}", file.display()))?;
    let total = f.metadata()?.len();
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    let (mut done, start) = (0u64, Instant::now());
    let mut shown = start;
    loop {
        let n = f.read(&mut buf).with_context(|| format!("reading {}", file.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        done += n as u64;
        if shown.elapsed().as_millis() >= 500 {
            shown = Instant::now();
            let rate = done as f64 / start.elapsed().as_secs_f64();
            let left = (total.saturating_sub(done) as f64 / rate) as u64;
            eprint!("\rcomputing the SHA-256: {:.0}% of {}  {}/s  {}:{:02} left \x1b[K", 100.0 * done as f64 / total as f64, human_bytes(total), human_bytes(rate as u64), left / 60, left % 60);
            let _ = std::io::stderr().flush();
        }
    }
    if shown != start {
        eprint!("\r\x1b[K");
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}
