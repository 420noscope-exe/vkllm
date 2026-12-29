//! Downloading models from a registry.

use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};

use crate::huggingface::Hub;
use crate::name::{DEFAULT_HOST, DEFAULT_NAMESPACE, ModelName};
use crate::store::Store;
use crate::{Layer, MEDIA_MANIFEST, Manifest};

/// Progress report, shaped like the lines of Ollama's `/api/pull` stream.
#[derive(Debug, Clone, Default)]
pub struct Progress {
    /// What is happening (`pulling manifest`, `pulling <digest>`, `verifying sha256 digest`, `success`, ...).
    pub status: String,
    /// The blob being downloaded.
    pub digest: Option<String>,
    /// Bytes of that blob, or of the file being read ([`link`](crate::link())).
    pub total: u64,
    /// Bytes downloaded or read so far.
    pub completed: u64,
}

/// The settings of every connection.
pub(crate) fn agent_config() -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    ureq::Agent::config_builder()
        .user_agent(concat!("vkllm/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        // A connection that went quiet: the download tries again.
        .timeout_per_read(Some(Duration::from_secs(60)))
}

pub(crate) fn status(cb: &mut dyn FnMut(&Progress), s: &str) {
    cb(&Progress { status: s.to_owned(), ..Default::default() });
}

/// Says whether a model with these contents can be run, and if not, why.
pub type Check<'a> = &'a dyn Fn(&gguf::Contents) -> Result<()>;

/// Pulls `name` into the store, from Hugging Face (`hf.co/...`, see
/// [`huggingface`](crate::huggingface)) or an Ollama registry. Blobs already
/// present (in any store root) are skipped, interrupted downloads resume, and
/// every blob is sha256-verified before it is moved into place.
///
/// `check` says whether a model can be run. It is asked about models from
/// Hugging Face, which has plenty of others, before they are downloaded.
/// `cancel` stops the download, whose next try goes on where it stopped.
///
/// Fails before contacting the registry when the store's download directory
/// is read-only (see [`Store::check_writable`]), and before the download when
/// the drive has too little room for it.
pub fn pull(store: &Store, name: &ModelName, check: Check, cb: &mut dyn FnMut(&Progress), cancel: &AtomicBool) -> Result<()> {
    store.check_writable("download into")?;
    if name.is_hugging_face() {
        return Hub::new().pull(store, name, check, cb, cancel);
    }
    let agent: ureq::Agent = agent_config().build().into();
    status(cb, "pulling manifest");
    let url = format!("{}/manifests/{}", name.repo_url(), name.tag);
    let mut resp = agent
        .get(&url)
        .header("Accept", MEDIA_MANIFEST)
        .call()
        .map_err(|e| match e {
            ureq::Error::StatusCode(404) if name.host == DEFAULT_HOST && name.namespace != DEFAULT_NAMESPACE => {
                anyhow::anyhow!("model {name} not found in Ollama's registry. If it is on Hugging Face, pull hf.co/{}/{}", name.namespace, name.model)
            }
            ureq::Error::StatusCode(404) => anyhow::anyhow!("model {name} not found in the registry"),
            e => anyhow::anyhow!("fetching manifest for {name}: {e}"),
        })?;
    let body = resp.body_mut().read_to_string()?;
    let manifest: Manifest = serde_json::from_str(&body).context("parsing manifest")?;

    let blobs: Vec<Download> = manifest
        .layers
        .iter()
        .chain([&manifest.config])
        .map(|l| Download { layer: l.clone(), url: format!("{}/blobs/{}", name.repo_url(), l.digest), token: None, note: String::new() })
        .collect();
    download_all(&agent, store, name, &blobs, cb, cancel)?;

    status(cb, "verifying sha256 digest");
    status(cb, "writing manifest");
    store.write_manifest(name, &manifest)?;
    status(cb, "success");
    Ok(())
}

/// A blob to download.
pub(crate) struct Download<'a> {
    pub layer: Layer,
    pub url: String,
    /// The access token to send along.
    pub token: Option<&'a str>,
    /// Follows the blob's digest in the progress: what it is.
    pub note: String,
}

/// Downloads the blobs that no store root has yet, if there is room for them.
pub(crate) fn download_all(
    agent: &ureq::Agent,
    store: &Store,
    name: &ModelName,
    blobs: &[Download],
    cb: &mut dyn FnMut(&Progress),
    cancel: &AtomicBool,
) -> Result<()> {
    check_room(store, name, blobs, crate::store::free_space(&store.root))?;
    for b in blobs {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        download_blob(agent, store, b, cb, cancel)?;
    }
    Ok(())
}

/// Fails if what is left to download is more than the `free` bytes.
fn check_room(store: &Store, name: &ModelName, blobs: &[Download], free: Option<u64>) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    let mut left = 0;
    for l in blobs.iter().map(|b| &b.layer) {
        if seen.insert(&l.digest) && !store.has_blob(&l.digest, l.size)? {
            let have = fs::metadata(partial_path(&store.blob_dest(&l.digest)?)).map_or(0, |m| m.len());
            left += l.size.saturating_sub(have);
        }
    }
    match free {
        Some(free) if left > free => {
            let gb = |n: u64| n as f64 / 1e9;
            bail!("not enough room for {name}: {:.1} GB are left to download, and {} has {:.1} GB free", gb(left), store.root.display(), gb(free))
        }
        _ => Ok(()),
    }
}

/// Where a blob is while it is downloaded.
fn partial_path(dest: &std::path::Path) -> std::path::PathBuf {
    dest.with_file_name(format!("{}-partial", dest.file_name().unwrap().to_string_lossy()))
}

fn download_blob(agent: &ureq::Agent, store: &Store, blob: &Download, cb: &mut dyn FnMut(&Progress), cancel: &AtomicBool) -> Result<()> {
    let layer = &blob.layer;
    let short = layer.digest.trim_start_matches("sha256:");
    let short = &short[..short.len().min(12)];
    let mut report = Progress {
        status: format!("pulling {short}{}", blob.note),
        digest: Some(layer.digest.clone()),
        total: layer.size,
        completed: 0,
    };
    if store.has_blob(&layer.digest, layer.size)? {
        report.completed = layer.size;
        cb(&report);
        return Ok(());
    }

    let dest = store.blob_dest(&layer.digest)?;
    fs::create_dir_all(dest.parent().unwrap())?;
    let partial = partial_path(&dest);

    // Resume: hash what we already have, then ask for the rest.
    let mut hasher = Sha256::new();
    let mut have = 0u64;
    if let Ok(mut f) = fs::File::open(&partial) {
        let len = f.metadata()?.len();
        if len <= layer.size {
            let mut buf = vec![0u8; 1 << 20];
            loop {
                if cancel.load(Ordering::Relaxed) {
                    bail!("cancelled");
                }
                let n = f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                have += n as u64;
            }
        }
        if have != len {
            have = 0;
            hasher = Sha256::new();
        }
    }

    let mut attempt = 0;
    loop {
        attempt += 1;
        match fetch_range(agent, blob, &partial, &mut have, &mut hasher, &mut report, cb, cancel) {
            Ok(()) => break,
            Err(e) if attempt < 5 && !cancel.load(Ordering::Relaxed) => {
                runlog::note!("download error ({e:#}), retrying...");
                let until = Instant::now() + Duration::from_secs(1 << attempt.min(4));
                while Instant::now() < until && !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
            Err(e) => return Err(e),
        }
    }

    let got = format!("sha256:{:x}", hasher.finalize());
    if !got.eq_ignore_ascii_case(&layer.digest) {
        let _ = fs::remove_file(&partial);
        bail!("digest mismatch for {}: got {got}", layer.digest);
    }
    fs::rename(&partial, &dest)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fetch_range(
    agent: &ureq::Agent,
    blob: &Download,
    partial: &std::path::Path,
    have: &mut u64,
    hasher: &mut Sha256,
    report: &mut Progress,
    cb: &mut dyn FnMut(&Progress),
    cancel: &AtomicBool,
) -> Result<()> {
    let (url, size) = (&blob.url, blob.layer.size);
    if *have >= size {
        report.completed = size;
        cb(report);
        return Ok(());
    }
    let mut req = agent.get(url);
    if *have > 0 {
        req = req.header("Range", format!("bytes={}-", *have));
    }
    if let Some(t) = blob.token {
        req = req.header("Authorization", format!("Bearer {t}"));
    }
    let resp = req.call().with_context(|| format!("downloading {url}"))?;
    let status = resp.status().as_u16();
    ensure!(matches!(status, 200 | 206), "downloading {url}: status {status}");
    let resumed = status == 206;
    if !resumed && *have > 0 {
        // Server ignored the range; start over.
        *have = 0;
        *hasher = Sha256::new();
    }
    let mut file = OpenOptions::new().create(true).write(true).truncate(false).open(partial)?;
    file.set_len(*have)?;
    file.seek(SeekFrom::Start(*have))?;
    let mut out = BufWriter::with_capacity(4 << 20, file);
    let mut reader = resp.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut last_report = Instant::now();
    report.completed = *have;
    cb(report);
    while *have < size {
        if cancel.load(Ordering::Relaxed) {
            out.flush()?;
            bail!("cancelled");
        }
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let n = n.min((size - *have) as usize);
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])?;
        *have += n as u64;
        if last_report.elapsed() >= Duration::from_millis(100) {
            report.completed = *have;
            cb(report);
            last_report = Instant::now();
        }
    }
    out.flush()?;
    report.completed = *have;
    cb(report);
    if *have < size {
        bail!("connection closed after {} of {} bytes", *have, size);
    }
    Ok(())
}
