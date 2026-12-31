//! On-disk model store (Ollama layout).

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use crate::name::ModelName;
use crate::{
    ImageConfig, Layer, MEDIA_CONFIG, MEDIA_LICENSE, MEDIA_MODEL, MEDIA_MODEL_PART, MEDIA_PARAMS, MEDIA_SYSTEM, MEDIA_TEMPLATE,
    MEDIA_TENSOR, Manifest, digest_file_name,
};

/// The model store. `root` is where we write; `extra_roots` are other stores
/// (more user directories, and Ollama's own) that we read models and blobs from.
#[derive(Debug, Clone)]
pub struct Store {
    /// The writable store (downloads, copies and deletions go here).
    pub root: PathBuf,
    /// Read-only stores searched after `root`, including Ollama's.
    pub extra_roots: Vec<PathBuf>,
    /// Where the directory choice came from.
    pub origin: Origin,
}

/// A model present in a store.
#[derive(Debug, Clone)]
pub struct LocalModel {
    /// The model's name.
    pub name: ModelName,
    /// Its manifest.
    pub manifest: Manifest,
    /// sha256 (hex) of the manifest file; Ollama shows its first 12 chars as the ID.
    pub digest: String,
    /// When the manifest was last written.
    pub modified: SystemTime,
    /// The store root the manifest lives in.
    pub root: PathBuf,
}

pub(crate) fn home() -> Option<PathBuf> {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from)
}

/// Which setting chose the model directories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// `--models` on the command line.
    Flag,
    /// The `VKLLM_MODELS` environment variable.
    Env,
    /// The config file (`vkllm config models ...`).
    Config,
    /// The built-in default.
    Default,
}

impl Origin {
    /// How `vkllm config` and `serve` name the origin.
    pub fn describe(self) -> &'static str {
        match self {
            Origin::Flag => "--models",
            Origin::Env => "VKLLM_MODELS",
            Origin::Config => "config file",
            Origin::Default => "default",
        }
    }
}

/// Our default store: `$XDG_DATA_HOME/vkllm/models` (`~/.local/share/...`),
/// `%LOCALAPPDATA%\vkllm\models` on Windows.
pub fn default_root() -> Result<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from).or_else(home)
    } else {
        std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).or_else(|| home().map(|h| h.join(".local").join("share")))
    };
    Ok(base.context("cannot determine a data directory")?.join("vkllm").join("models"))
}

/// Accepts the store itself, Ollama's `.ollama` folder (store in `models/`),
/// or the store's `blobs` / `manifests` folder; expands a leading `~`.
pub fn normalize_dir(p: &Path) -> PathBuf {
    let mut p = p.to_owned();
    if let Ok(rest) = p.strip_prefix("~")
        && let Some(h) = home()
    {
        p = h.join(rest);
    }
    let is_store = |d: &Path| d.join("manifests").is_dir() || d.join("blobs").is_dir();
    if is_store(&p) {
        return p;
    }
    if is_store(&p.join("models")) {
        return p.join("models");
    }
    let named = p.file_name().is_some_and(|n| n == "blobs" || n == "manifests");
    match p.parent() {
        Some(parent) if named && is_store(parent) => parent.to_owned(),
        _ => p,
    }
}

/// [`normalize_dir`], then made absolute: how `vkllm-ui` turns a typed or
/// picked folder into a model directory to save.
pub fn resolve_dir(p: &Path) -> PathBuf {
    let n = normalize_dir(p);
    std::path::absolute(&n).unwrap_or(n)
}

/// The model directories the user's settings choose, each passed through
/// [`normalize_dir`], and which setting chose them: `flag` (the `--models`
/// values) if it is not empty, else `$VKLLM_MODELS` (a path list), else the
/// config file's `models`, else [`default_root`]. Never empty; the first
/// entry is the one downloads go to. Ollama's stores are not included (see
/// [`ollama_stores`]), and duplicates are not removed ([`Store::open`] does).
pub fn chosen_dirs(flag: &[PathBuf]) -> Result<(Vec<PathBuf>, Origin)> {
    let env: Vec<PathBuf> = std::env::var_os("VKLLM_MODELS")
        .map(|v| std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()).collect())
        .unwrap_or_default();
    let (dirs, origin) = if !flag.is_empty() {
        (flag.to_vec(), Origin::Flag)
    } else if !env.is_empty() {
        (env, Origin::Env)
    } else {
        let cfg = crate::Config::load()?;
        if cfg.models.is_empty() { (vec![default_root()?], Origin::Default) } else { (cfg.models, Origin::Config) }
    };
    Ok((dirs.iter().map(|d| normalize_dir(d)).collect(), origin))
}

/// Ollama's own stores on this machine, which every [`Store`] also reads
/// (never writes): `$OLLAMA_MODELS`, `~/.ollama/models` and, on Linux, the
/// service's `/usr/share/ollama/.ollama/models`. Only those that have a
/// `manifests` folder are returned.
pub fn ollama_stores() -> Vec<PathBuf> {
    let mut ollama = Vec::new();
    if let Some(p) = std::env::var_os("OLLAMA_MODELS") {
        ollama.push(PathBuf::from(p));
    }
    if let Some(h) = home() {
        ollama.push(h.join(".ollama").join("models"));
    }
    if cfg!(target_os = "linux") {
        ollama.push(PathBuf::from("/usr/share/ollama/.ollama/models"));
    }
    ollama.retain(|p| p.join("manifests").is_dir());
    ollama
}

/// Whether vkllm can create files in `dir`. It tries: it creates an empty,
/// uniquely named file there and removes it again, so a read-only mount, a
/// read-only network share or drive, and missing permissions all count as
/// not writable (permission bits alone can't tell a read-only mount). A
/// directory that doesn't exist yet is writable if its nearest existing
/// parent is, since vkllm creates it on the first download.
pub fn dir_writable(dir: &Path) -> bool {
    let mut d = dir;
    while !d.exists() {
        match d.parent() {
            Some(p) if !p.as_os_str().is_empty() => d = p,
            _ => return false,
        }
    }
    if !d.is_dir() {
        return false;
    }
    let nanos = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |t| t.subsec_nanos());
    let probe = d.join(format!(".vkllm-write-test-{}-{nanos}", std::process::id()));
    match fs::OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(f) => {
            drop(f);
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Number of models in the one store at `dir` (no other directory searched).
pub fn count_models(dir: &Path) -> usize {
    let one = Store { root: dir.to_owned(), extra_roots: Vec::new(), origin: Origin::Flag };
    one.list().map(|l| l.len()).unwrap_or(0)
}

/// Bytes free for new files on the drive that holds `dir`, or where it would
/// be created. `None` if the system doesn't say.
pub fn free_space(dir: &Path) -> Option<u64> {
    let dir = std::path::absolute(dir).ok()?;
    let there = dir.ancestors().find(|p| p.is_dir())?;
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(there.as_os_str().as_bytes()).ok()?;
        // SAFETY: all-zero bytes are a valid value of this plain C struct.
        let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: `path` ends in a NUL, and `s` is a struct for the call to fill.
        let ok = unsafe { libc::statvfs(path.as_ptr(), &mut s) } == 0;
        // The types differ between systems.
        #[allow(clippy::unnecessary_cast)]
        ok.then(|| s.f_bavail as u64 * s.f_frsize as u64)
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetDiskFreeSpaceExW(dir: *const u16, available: *mut u64, total: *mut u64, free: *mut u64) -> i32;
        }
        let path: Vec<u16> = there.as_os_str().encode_wide().chain([0]).collect();
        let mut available = 0;
        // SAFETY: `path` ends in a NUL, `available` is written, and the other two may be null.
        let ok = unsafe { GetDiskFreeSpaceExW(path.as_ptr(), &mut available, std::ptr::null_mut(), std::ptr::null_mut()) } != 0;
        ok.then_some(available)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = there;
        None
    }
}

/// Number of `.gguf` files directly in `dir` when it is not an Ollama-layout
/// store (no `manifests` folder), else 0. Such loose files don't show up in
/// model lists, but `vkllm run <file.gguf>` runs them by path.
pub fn loose_gguf_count(dir: &Path) -> usize {
    if dir.join("manifests").is_dir() {
        return 0;
    }
    fs::read_dir(dir)
        .map(|it| it.flatten().filter(|e| e.path().extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf"))).count())
        .unwrap_or(0)
}

impl Store {
    /// The store chosen by the user's settings (see [`Store::open`]).
    pub fn open_default() -> Result<Self> {
        Self::open(&[])
    }

    /// Opens the store. Directories come from `dirs` (the `--models` flag),
    /// else `$VKLLM_MODELS` (a path list), else the config file, else the
    /// default (see [`chosen_dirs`]). The first directory receives downloads;
    /// the rest, plus [Ollama's stores](ollama_stores), are only read. The
    /// first directory may itself be read-only (a read-only drive): models
    /// in it still run, only downloads, copies and deletions fail (see
    /// [`Store::writable`]).
    pub fn open(dirs: &[PathBuf]) -> Result<Self> {
        let (dirs, origin) = chosen_dirs(dirs)?;
        let root = dirs[0].clone();

        let canon = |p: &Path| fs::canonicalize(p).unwrap_or_else(|_| p.to_owned());
        let mut seen = vec![canon(&root)];
        let mut extra = Vec::new();
        for p in dirs.into_iter().skip(1).chain(ollama_stores()) {
            let c = canon(&p);
            if !seen.contains(&c) {
                seen.push(c);
                extra.push(p);
            }
        }
        Ok(Store { root, extra_roots: extra, origin })
    }

    /// Whether downloads, copies and deletions can write to [`Store::root`]
    /// (its `blobs` folder if that exists, else the root itself; see
    /// [`dir_writable`]). Reading and running models never needs this.
    pub fn writable(&self) -> bool {
        let blobs = self.root.join("blobs");
        dir_writable(if blobs.is_dir() { &blobs } else { &self.root })
    }

    /// Fails with a message that says what to do when [`Store::writable`]
    /// is false. `what` names the operation ("download into", "delete from").
    pub fn check_writable(&self, what: &str) -> Result<()> {
        if self.writable() {
            return Ok(());
        }
        let root = self.root.display();
        bail!(
            "cannot {what} {root}: it is read-only here (a read-only drive, or no permission). Models in it still run. \
             To download, copy or delete models, put a writable directory first: `vkllm config models <writable dir> {root}`, \
             or \"Use for downloads\" on one in vkllm-ui's Models tab"
        )
    }

    /// Every directory models are read from, the writable one first.
    pub fn dirs(&self) -> Vec<&Path> {
        self.roots().map(|p| p.as_path()).collect()
    }

    fn roots(&self) -> impl Iterator<Item = &PathBuf> {
        std::iter::once(&self.root).chain(self.extra_roots.iter())
    }

    fn manifest_path(root: &Path, name: &ModelName) -> PathBuf {
        root.join("manifests").join(&name.host).join(&name.namespace).join(&name.model).join(&name.tag)
    }

    /// Where a blob is (in any root), if present.
    pub fn blob_path(&self, digest: &str) -> Result<Option<PathBuf>> {
        let file = digest_file_name(digest)?;
        Ok(self.roots().map(|r| r.join("blobs").join(&file)).find(|p| p.is_file()))
    }

    /// Where a new blob gets written.
    pub fn blob_dest(&self, digest: &str) -> Result<PathBuf> {
        Ok(self.root.join("blobs").join(digest_file_name(digest)?))
    }

    /// Whether a blob of exactly `size` bytes exists in any store.
    pub fn has_blob(&self, digest: &str, size: u64) -> Result<bool> {
        Ok(match self.blob_path(digest)? {
            Some(p) => fs::metadata(p).map(|m| m.len() == size).unwrap_or(false),
            None => false,
        })
    }

    /// Reads a whole blob from whichever store has it.
    pub fn read_blob(&self, digest: &str) -> Result<Vec<u8>> {
        let path = self.blob_path(digest)?.with_context(|| format!("blob {digest} is missing"))?;
        fs::read(&path).with_context(|| format!("reading {}", path.display()))
    }

    /// A blob as (lossy) UTF-8 text.
    pub fn read_blob_string(&self, digest: &str) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.read_blob(digest)?).into_owned())
    }

    /// Stores a blob from a reader, verifying its digest (Ollama's `POST /api/blobs`).
    pub fn write_blob(&self, digest: &str, mut reader: impl Read) -> Result<PathBuf> {
        let dest = self.blob_dest(digest)?;
        let dir = dest.parent().unwrap();
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let tmp = dest.with_extension("upload");
        let mut file = fs::File::create(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            file.write_all(&buf[..n])?;
        }
        file.sync_all()?;
        let got = format!("sha256:{:x}", hasher.finalize());
        if !got.eq_ignore_ascii_case(digest) {
            let _ = fs::remove_file(&tmp);
            bail!("digest mismatch: expected {digest}, got {got}");
        }
        fs::rename(&tmp, &dest)?;
        Ok(dest)
    }

    /// Stores a model's description and returns the layer that names it.
    pub fn write_config(&self, config: &ImageConfig) -> Result<Layer> {
        let bytes = serde_json::to_vec(config)?;
        let digest = format!("sha256:{:x}", Sha256::digest(&bytes));
        self.write_blob(&digest, bytes.as_slice())?;
        Ok(Layer { media_type: MEDIA_CONFIG.into(), digest, size: bytes.len() as u64, name: None })
    }

    /// Puts `file`, kept elsewhere, into the store without copying it: as a
    /// link named after `digest`, its SHA-256 (which isn't checked here). A
    /// symbolic link, or on Windows, where making one needs a privilege, else a
    /// hard one (same drive only). Deleting the model removes just the link.
    pub fn link_blob(&self, digest: &str, file: &Path) -> Result<PathBuf> {
        let target = std::path::absolute(file)?;
        let size = fs::metadata(&target).with_context(|| format!("reading {}", target.display()))?.len();
        let dest = self.blob_dest(digest)?;
        if self.has_blob(digest, size)? {
            return Ok(dest);
        }
        // What is there now is a link to a file that moved or changed.
        if fs::symlink_metadata(&dest).is_ok() {
            fs::remove_file(&dest).with_context(|| format!("replacing {}", dest.display()))?;
        }
        let dir = dest.parent().unwrap();
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        #[cfg(unix)]
        let made = std::os::unix::fs::symlink(&target, &dest);
        #[cfg(windows)]
        let made = std::os::windows::fs::symlink_file(&target, &dest).or_else(|_| fs::hard_link(&target, &dest));
        made.with_context(|| format!("linking {} to {}", dest.display(), target.display()))?;
        Ok(dest)
    }

    /// Writes `name`'s manifest into the writable store (atomically).
    pub fn write_manifest(&self, name: &ModelName, manifest: &Manifest) -> Result<()> {
        let path = Self::manifest_path(&self.root, name);
        let dir = path.parent().unwrap();
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, serde_json::to_vec(manifest)?).with_context(|| format!("writing {}", tmp.display()))?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    fn load(root: &Path, name: &ModelName) -> Result<Option<LocalModel>> {
        let path = Self::manifest_path(root, name);
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let manifest: Manifest =
            serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
        let modified = fs::metadata(&path).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
        Ok(Some(LocalModel {
            name: name.clone(),
            manifest,
            digest: format!("{:x}", Sha256::digest(&bytes)),
            modified,
            root: root.to_owned(),
        }))
    }

    /// Finds a model by name in any root (ours first).
    pub fn get(&self, name: &ModelName) -> Result<Option<LocalModel>> {
        for root in self.roots() {
            if let Some(m) = Self::load(root, name)? {
                return Ok(Some(m));
            }
        }
        Ok(None)
    }

    /// All models, newest first. A name present in several roots is listed once.
    pub fn list(&self) -> Result<Vec<LocalModel>> {
        let mut out: Vec<LocalModel> = Vec::new();
        for root in self.roots() {
            let base = root.join("manifests");
            let Ok(hosts) = fs::read_dir(&base) else { continue };
            for host in hosts.flatten() {
                for ns in read_dirs(&host.path()) {
                    for model in read_dirs(&ns) {
                        let Ok(tags) = fs::read_dir(&model) else { continue };
                        for tag in tags.flatten() {
                            if !tag.path().is_file() {
                                continue;
                            }
                            let name = ModelName {
                                host: file_name(&host.path()),
                                namespace: file_name(&ns),
                                model: file_name(&model),
                                tag: file_name(&tag.path()),
                            };
                            if out.iter().any(|m| m.name == name) {
                                continue;
                            }
                            // Skip anything unparsable rather than failing the whole listing.
                            if let Ok(Some(m)) = Self::load(root, &name)
                                && (m.manifest.layer(MEDIA_MODEL).is_some() || m.is_tensor_model())
                            {
                                out.push(m);
                            }
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| b.modified.cmp(&a.modified));
        Ok(out)
    }

    /// Copies a model under a new name (manifest only; blobs are shared).
    pub fn copy(&self, src: &ModelName, dst: &ModelName) -> Result<()> {
        let m = self.get(src)?.with_context(|| format!("model {src} not found"))?;
        self.check_writable("copy into")?;
        self.write_manifest(dst, &m.manifest)
    }

    /// Deletes a model from our own store and removes blobs nothing else uses.
    /// Models that only exist in a read-only root (e.g. Ollama's) are left alone.
    pub fn delete(&self, name: &ModelName) -> Result<()> {
        let path = Self::manifest_path(&self.root, name);
        if !path.is_file() {
            if let Some(m) = self.get(name)? {
                bail!("{name} is in {}, which is read-only here; delete it there (or make it the first models directory)", m.root.display());
            }
            bail!("model {name} not found");
        }
        self.check_writable("delete from")?;
        fs::remove_file(&path).with_context(|| format!("deleting {}", path.display()))?;
        // Prune now-empty directories up to manifests/.
        let stop = self.root.join("manifests");
        let mut dir = path.parent().map(Path::to_owned);
        while let Some(d) = dir {
            if d == stop || fs::remove_dir(&d).is_err() {
                break;
            }
            dir = d.parent().map(Path::to_owned);
        }
        self.prune_blobs()
    }

    /// Removes blobs in our root that no manifest in our root references.
    pub fn prune_blobs(&self) -> Result<()> {
        let mut used = std::collections::HashSet::new();
        let ours = Store { root: self.root.clone(), extra_roots: Vec::new(), origin: self.origin };
        for m in ours.list()? {
            used.insert(digest_file_name(&m.manifest.config.digest)?);
            for l in &m.manifest.layers {
                used.insert(digest_file_name(&l.digest)?);
            }
        }
        let Ok(blobs) = fs::read_dir(self.root.join("blobs")) else { return Ok(()) };
        for b in blobs.flatten() {
            let name = b.file_name().to_string_lossy().into_owned();
            // Leave partial downloads alone so interrupted pulls can resume.
            if name.starts_with("sha256-") && name.len() == 71 && !used.contains(&name) {
                let _ = fs::remove_file(b.path());
            }
        }
        Ok(())
    }
}

fn read_dirs(p: &Path) -> Vec<PathBuf> {
    fs::read_dir(p)
        .map(|it| it.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect())
        .unwrap_or_default()
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

impl LocalModel {
    /// Total size of the model's blobs.
    pub fn size(&self) -> u64 {
        self.manifest.total_size()
    }

    fn layer_string(&self, store: &Store, media: &str) -> Result<Option<String>> {
        match self.manifest.layer(media) {
            Some(l) => Ok(Some(store.read_blob_string(&l.digest)?)),
            None => Ok(None),
        }
    }

    /// Stored as separate named tensor and JSON files (Ollama's format for
    /// image generation models) rather than one GGUF.
    pub fn is_tensor_model(&self) -> bool {
        self.manifest.layer(MEDIA_TENSOR).is_some()
    }

    /// Path of the file called `name` (e.g. `transformer/config.json`) in a
    /// tensor model.
    pub fn file_path(&self, store: &Store, name: &str) -> Result<PathBuf> {
        let layer = self
            .manifest
            .layers
            .iter()
            .find(|l| l.name.as_deref() == Some(name))
            .with_context(|| format!("model has no file {name}"))?;
        store.blob_path(&layer.digest)?.with_context(|| format!("blob for {name} is missing"))
    }

    /// Every named file of a tensor model and where its blob is.
    pub fn tensor_files(&self, store: &Store) -> Result<std::collections::HashMap<String, PathBuf>> {
        let mut out = std::collections::HashMap::new();
        for l in &self.manifest.layers {
            if let Some(name) = &l.name {
                let path = store.blob_path(&l.digest)?.with_context(|| format!("blob for {name} is missing"))?;
                out.insert(name.clone(), path);
            }
        }
        Ok(out)
    }

    /// The pipeline class of a tensor model (`architecture` in its
    /// `model_index.json`, e.g. `Flux2KleinPipeline`).
    pub fn pipeline(&self, store: &Store) -> Option<String> {
        let bytes = std::fs::read(self.file_path(store, "model_index.json").ok()?).ok()?;
        let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
        v.get("architecture")?.as_str().map(str::to_owned)
    }

    /// Path to the GGUF weights, or to the first file of a split model (see
    /// [`LocalModel::model_parts`]).
    pub fn model_path(&self, store: &Store) -> Result<PathBuf> {
        let layer = self.manifest.layer(MEDIA_MODEL).context("manifest has no model layer")?;
        store.blob_path(&layer.digest)?.with_context(|| format!("model blob {} is missing", layer.digest))
    }

    /// Paths to the files after the first of a split model, in order (for
    /// `gguf::GgufFile::open_split`); empty for a model in one file. They are
    /// [`MEDIA_MODEL_PART`] layers in our own manifests; Ollama's have a
    /// [`MEDIA_MODEL`] layer for every file, the first file's first.
    pub fn model_parts(&self, store: &Store) -> Result<Vec<PathBuf>> {
        let files = self.manifest.layers.iter().filter(|l| matches!(l.media_type.as_str(), MEDIA_MODEL | MEDIA_MODEL_PART));
        files.skip(1).map(|l| store.blob_path(&l.digest)?.with_context(|| format!("model blob {} is missing", l.digest))).collect()
    }

    /// Path to the vision projector's GGUF (an image encoder kept beside the
    /// model's weights), if the manifest has one and it was downloaded.
    pub fn projector_path(&self, store: &Store) -> Result<Option<PathBuf>> {
        match self.manifest.layer(crate::MEDIA_PROJECTOR) {
            Some(layer) => store.blob_path(&layer.digest),
            None => Ok(None),
        }
    }

    /// Path to the draft model's GGUF, if the manifest has one and it was downloaded.
    pub fn draft_path(&self, store: &Store) -> Result<Option<PathBuf>> {
        match self.manifest.layer(crate::MEDIA_DRAFT) {
            Some(layer) => store.blob_path(&layer.digest),
            None => Ok(None),
        }
    }

    /// Ollama's Go-template prompt template.
    pub fn template(&self, store: &Store) -> Result<Option<String>> {
        self.layer_string(store, MEDIA_TEMPLATE)
    }

    /// The default system prompt.
    pub fn system(&self, store: &Store) -> Result<Option<String>> {
        self.layer_string(store, MEDIA_SYSTEM)
    }

    /// License texts.
    pub fn license(&self, store: &Store) -> Result<Vec<String>> {
        let mut out = Vec::new();
        for l in self.manifest.layers.iter().filter(|l| l.media_type == MEDIA_LICENSE) {
            out.push(store.read_blob_string(&l.digest)?);
        }
        Ok(out)
    }

    /// Default generation parameters (`temperature`, `stop`, ...).
    pub fn params(&self, store: &Store) -> Result<Option<serde_json::Map<String, serde_json::Value>>> {
        match self.layer_string(store, MEDIA_PARAMS)? {
            Some(s) => Ok(serde_json::from_str::<serde_json::Value>(&s)?.as_object().cloned()),
            None => Ok(None),
        }
    }

    /// The config blob (defaults if unreadable).
    pub fn config(&self, store: &Store) -> ImageConfig {
        let mut config: ImageConfig = store
            .read_blob(&self.manifest.config.digest)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        // Hugging Face says this of every model. The GGUF knows better.
        if config.file_type == "unknown" {
            config.file_type.clear();
        }
        config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vkllm-store-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn writable_probe_leaves_nothing_behind() {
        let d = scratch("probe");
        assert!(dir_writable(&d));
        // A folder that doesn't exist yet counts as its parent.
        assert!(dir_writable(&d.join("not").join("yet")));
        assert_eq!(fs::read_dir(&d).unwrap().count(), 0, "the probe file must be removed");
        let store = Store { root: d.join("store"), extra_roots: Vec::new(), origin: Origin::Flag };
        assert!(store.writable());
        store.check_writable("download into").unwrap();
        fs::remove_dir_all(&d).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn linked_blobs_leave_the_file_alone() {
        let d = scratch("link");
        let store = Store { root: d.join("store"), extra_roots: Vec::new(), origin: Origin::Flag };
        let digest = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let (old, new) = (d.join("old.gguf"), d.join("new.gguf"));
        fs::write(&old, b"weights").unwrap();
        fs::write(&new, b"weights").unwrap();
        store.link_blob(&digest('a'), &old).unwrap();
        assert!(store.has_blob(&digest('a'), 7).unwrap());
        assert_eq!(store.read_blob(&digest('a')).unwrap(), b"weights");
        // The file moved: linking it again repairs the link.
        fs::remove_file(&old).unwrap();
        assert!(!store.has_blob(&digest('a'), 7).unwrap());
        store.link_blob(&digest('a'), &new).unwrap();
        assert!(store.has_blob(&digest('a'), 7).unwrap());
        // Nothing refers to it: pruned, without touching the file.
        store.prune_blobs().unwrap();
        assert!(store.blob_path(&digest('a')).unwrap().is_none());
        assert_eq!(fs::read(&new).unwrap(), b"weights");
        assert!(store.link_blob(&digest('b'), &old).is_err());
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn files_of_split_models() {
        let d = scratch("split");
        let store = Store { root: d.join("store"), extra_roots: Vec::new(), origin: Origin::Flag };
        let blob = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        fs::create_dir_all(d.join("store/blobs")).unwrap();
        for c in ['a', 'b', 'c', 'd'] {
            fs::write(store.blob_dest(&blob(c)).unwrap(), [c as u8]).unwrap();
        }
        let files = |layers: &[(&str, char)]| {
            let layer = |&(media, c): &(&str, char)| Layer { media_type: media.into(), digest: blob(c), size: 1, name: None };
            let manifest = Manifest { schema_version: 2, media_type: String::new(), config: layer(&(MEDIA_CONFIG, 'd')), layers: layers.iter().map(layer).collect() };
            let name = ModelName::parse("m").unwrap();
            store.write_manifest(&name, &manifest).unwrap();
            let m = store.get(&name).unwrap().unwrap();
            let read = |p: PathBuf| fs::read_to_string(p).unwrap();
            (read(m.model_path(&store).unwrap()), m.model_parts(&store).map(|v| v.into_iter().map(read).collect::<String>()))
        };
        let (one, parts) = files(&[(crate::MEDIA_PROJECTOR, 'd'), (MEDIA_MODEL, 'a')]);
        assert_eq!((one.as_str(), parts.unwrap().as_str()), ("a", ""));
        // Ollama's registry gives every file the same type, vkllm all but the first its own.
        for rest in [MEDIA_MODEL, MEDIA_MODEL_PART] {
            let (first, parts) = files(&[(MEDIA_MODEL, 'b'), (rest, 'a'), (crate::MEDIA_PROJECTOR, 'd'), (rest, 'c')]);
            assert_eq!((first.as_str(), parts.unwrap().as_str()), ("b", "ac"));
        }
        // A file that isn't there is named.
        fs::remove_file(store.blob_dest(&blob('c')).unwrap()).unwrap();
        let (_, parts) = files(&[(MEDIA_MODEL, 'b'), (MEDIA_MODEL, 'c')]);
        assert!(parts.unwrap_err().to_string().contains(&blob('c')));
        fs::remove_dir_all(&d).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn read_only_folder_is_reported() {
        use std::os::unix::fs::PermissionsExt;
        let d = scratch("ro");
        fs::create_dir_all(d.join("blobs")).unwrap();
        fs::create_dir_all(d.join("manifests")).unwrap();
        for p in [d.join("blobs"), d.clone()] {
            fs::set_permissions(&p, fs::Permissions::from_mode(0o555)).unwrap();
        }
        // Root ignores permission bits; the check only means something for other users.
        let as_root = fs::File::create(d.join("blobs").join("x")).is_ok();
        let store = Store { root: d.clone(), extra_roots: Vec::new(), origin: Origin::Flag };
        if !as_root {
            assert!(!dir_writable(&d));
            assert!(!dir_writable(&d.join("missing")));
            assert!(!store.writable());
            let e = store.check_writable("download into").unwrap_err().to_string();
            assert!(e.contains("read-only") && e.contains("vkllm config models"), "{e}");
            let e = store.copy(&ModelName::parse("a").unwrap(), &ModelName::parse("b").unwrap()).unwrap_err().to_string();
            assert!(e.contains("not found"), "a missing source is reported first: {e}");
        }
        assert_eq!(count_models(&d), 0);
        for p in [d.clone(), d.join("blobs")] {
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
        }
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn loose_gguf_files_are_counted_outside_stores_only() {
        let d = scratch("loose");
        fs::write(d.join("a.gguf"), b"").unwrap();
        fs::write(d.join("B.GGUF"), b"").unwrap();
        fs::write(d.join("notes.txt"), b"").unwrap();
        assert_eq!(loose_gguf_count(&d), 2);
        fs::create_dir(d.join("manifests")).unwrap();
        assert_eq!(loose_gguf_count(&d), 0);
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn flag_dirs_win_and_are_normalized() {
        let d = scratch("flag");
        fs::create_dir_all(d.join("models").join("manifests")).unwrap();
        // `.ollama`-style folder: the store is its `models` subfolder.
        let (dirs, origin) = chosen_dirs(std::slice::from_ref(&d)).unwrap();
        assert_eq!(origin, Origin::Flag);
        assert_eq!(dirs, vec![d.join("models")]);
        assert_eq!(resolve_dir(&d.join("models").join("blobs")), d.join("models"), "a store's blobs folder means the store");
        fs::remove_dir_all(&d).unwrap();
    }
}
