//! Downloading models from a registry.

use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use crate::name::ModelName;
use crate::store::Store;
use crate::{Layer, MEDIA_MANIFEST, Manifest};

/// Progress report, shaped like the lines of Ollama's `/api/pull` stream.
#[derive(Debug, Clone, Default)]
pub struct Progress {
    /// What is happening (`pulling manifest`, `pulling <digest>`, `verifying sha256 digest`, `success`, ...).
    pub status: String,
    /// The blob being downloaded.
    pub digest: Option<String>,
    /// Bytes of that blob.
    pub total: u64,
    /// Bytes downloaded so far.
    pub completed: u64,
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .user_agent(concat!("vkllm/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build()
        .into()
}

fn status(cb: &mut dyn FnMut(&Progress), s: &str) {
    cb(&Progress { status: s.to_owned(), ..Default::default() });
}

/// Pulls `name` into the store. Blobs already present (in any store root) are
/// skipped, interrupted downloads resume, and every blob is sha256-verified
/// before it is moved into place.
///
/// Fails before contacting the registry when the store's download directory
/// is read-only (see [`Store::check_writable`]).
pub fn pull(store: &Store, name: &ModelName, cb: &mut dyn FnMut(&Progress), cancel: &AtomicBool) -> Result<()> {
    store.check_writable("download into")?;
    let agent = agent();
    status(cb, "pulling manifest");
    let url = format!("{}/manifests/{}", name.repo_url(), name.tag);
    let mut resp = agent
        .get(&url)
        .header("Accept", MEDIA_MANIFEST)
        .call()
        .map_err(|e| match e {
            ureq::Error::StatusCode(404) => anyhow::anyhow!("model {name} not found in the registry"),
            e => anyhow::anyhow!("fetching manifest for {name}: {e}"),
        })?;
    let body = resp.body_mut().read_to_string()?;
    let manifest: Manifest = serde_json::from_str(&body).context("parsing manifest")?;

    let mut layers: Vec<&Layer> = manifest.layers.iter().collect();
    layers.push(&manifest.config);
    for layer in layers {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        download_blob(&agent, store, name, layer, cb, cancel)?;
    }

    status(cb, "verifying sha256 digest");
    status(cb, "writing manifest");
    store.write_manifest(name, &manifest)?;
    status(cb, "success");
    Ok(())
}

fn download_blob(
    agent: &ureq::Agent,
    store: &Store,
    name: &ModelName,
    layer: &Layer,
    cb: &mut dyn FnMut(&Progress),
    cancel: &AtomicBool,
) -> Result<()> {
    let short = layer.digest.trim_start_matches("sha256:");
    let short = &short[..short.len().min(12)];
    let mut report = Progress {
        status: format!("pulling {short}"),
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
    let partial = dest.with_file_name(format!("{}-partial", dest.file_name().unwrap().to_string_lossy()));

    // Resume: hash what we already have, then ask for the rest.
    let mut hasher = Sha256::new();
    let mut have = 0u64;
    if let Ok(mut f) = fs::File::open(&partial) {
        let len = f.metadata()?.len();
        if len <= layer.size {
            let mut buf = vec![0u8; 1 << 20];
            loop {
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

    let url = format!("{}/blobs/{}", name.repo_url(), layer.digest);
    let mut attempt = 0;
    loop {
        attempt += 1;
        match fetch_range(agent, &url, &partial, layer.size, &mut have, &mut hasher, &mut report, cb, cancel) {
            Ok(()) => break,
            Err(e) if attempt < 5 && !cancel.load(Ordering::Relaxed) => {
                eprintln!("download error ({e:#}), retrying...");
                std::thread::sleep(Duration::from_secs(1 << attempt.min(4)));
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
    url: &str,
    partial: &std::path::Path,
    size: u64,
    have: &mut u64,
    hasher: &mut Sha256,
    report: &mut Progress,
    cb: &mut dyn FnMut(&Progress),
    cancel: &AtomicBool,
) -> Result<()> {
    if *have >= size {
        report.completed = size;
        cb(report);
        return Ok(());
    }
    let mut req = agent.get(url);
    if *have > 0 {
        req = req.header("Range", format!("bytes={}-", *have));
    }
    let resp = req.call().with_context(|| format!("downloading {url}"))?;
    let resumed = resp.status().as_u16() == 206;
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
    let mut last_report = std::time::Instant::now();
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
            last_report = std::time::Instant::now();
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
