//! Models from Hugging Face: `hf.co/<owner>/<repository>[:<quantization>]`.
//!
//! Hugging Face answers like a model registry for the GGUF files in its
//! repositories: it picks the file for a quantization (`Q4_K_M` where there is
//! one, when none is asked for), adds the repository's vision projector, and
//! turns the chat template into Ollama's form. [`pull`](crate::pull()) takes
//! that answer when it gets one. It gets none for
//!
//! * models split into several files (`…-00001-of-00003.gguf`), and
//! * gated and private repositories, which need an access token.
//!
//! For those it lists the repository's files and makes the manifest itself:
//! one layer for each file of a split model ([`MEDIA_MODEL_PART`]), and the
//! GGUF's own chat template. Either way, every file is checked against the
//! SHA-256 that Hugging Face gives for it, and interrupted downloads resume.
//!
//! The token is the one Hugging Face's own tools use: `$HF_TOKEN`, else the
//! file that `hf auth login` writes. It is sent to huggingface.co only, and only
//! after an answer without it was refused; it is never stored, and never part
//! of a message.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, ensure};
use gguf::Contents;
use serde::Deserialize;

use crate::name::ModelName;
use crate::pull::{Check, Download, Progress, download_all, status};
use crate::store::Store;
use crate::{ImageConfig, Layer, MEDIA_MANIFEST, MEDIA_MODEL, MEDIA_MODEL_PART, MEDIA_PROJECTOR, Manifest};

const SITE: &str = "https://huggingface.co";

/// One model of a repository in one quantization: what a tag names.
#[derive(Debug, Clone, PartialEq)]
pub struct Variant {
    /// The tag to pull it by: its quantization (`Q4_K_M`), or its file name
    /// where that doesn't tell it from the others.
    pub tag: String,
    /// Bytes to download, without a vision projector.
    pub size: u64,
    /// Its files: one, or all of a split model's in order.
    pub files: Vec<RepoFile>,
}

/// A file of a repository.
#[derive(Debug, Clone, PartialEq)]
pub struct RepoFile {
    /// Where it is in the repository.
    pub path: String,
    /// Bytes.
    pub size: u64,
    /// Its SHA-256, in hex.
    pub sha256: String,
}

impl RepoFile {
    fn name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }

    fn layer(&self, media_type: &str) -> Layer {
        Layer { media_type: media_type.into(), digest: format!("sha256:{}", self.sha256), size: self.size, name: None }
    }
}

/// The GGUF models in `name`'s repository, smallest first. `name`'s tag
/// doesn't matter.
pub fn variants(name: &ModelName) -> Result<Vec<Variant>> {
    ensure!(name.is_hugging_face(), "{name} is not a Hugging Face repository (hf.co/<owner>/<repository>)");
    Ok(Hub::new().list(name)?.variants)
}

/// An access token and where it came from.
struct Token {
    secret: String,
    source: String,
}

impl Token {
    /// The token Hugging Face's own tools would use: `$HF_TOKEN`, else the
    /// file that `hf auth login` writes: `$HF_TOKEN_PATH`, `$HF_HOME/token`,
    /// or `huggingface/token` in `$XDG_CACHE_HOME` or `~/.cache`.
    fn find(var: impl Fn(&str) -> Option<String>, home: Option<PathBuf>) -> Option<Token> {
        let var = |k: &str| var(k).filter(|v| !v.trim().is_empty());
        let (text, source) = match var("HF_TOKEN") {
            Some(t) => (t, "$HF_TOKEN".to_owned()),
            None => {
                let file = var("HF_TOKEN_PATH")
                    .map(PathBuf::from)
                    .or_else(|| var("HF_HOME").map(|h| PathBuf::from(h).join("token")))
                    .or_else(|| var("XDG_CACHE_HOME").map(|c| PathBuf::from(c).join("huggingface/token")))
                    .or_else(|| home.map(|h| h.join(".cache/huggingface/token")))?;
                (std::fs::read_to_string(&file).ok()?, file.display().to_string())
            }
        };
        let secret = text.trim().to_owned();
        // Anything else can't be sent in a header.
        (!secret.is_empty() && secret.bytes().all(|b| b.is_ascii_graphic())).then_some(Token { secret, source })
    }
}

/// Hugging Face, or a stand-in for it in the tests.
pub(crate) struct Hub {
    site: String,
    agent: ureq::Agent,
    token: Option<Token>,
}

/// What a repository holds.
#[derive(Debug)]
struct Repo {
    variants: Vec<Variant>,
    projectors: Vec<RepoFile>,
    /// Whether it was listed only with the token.
    private: bool,
}

#[derive(Deserialize)]
struct TreeEntry {
    path: String,
    size: u64,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    oid: String,
}

impl Hub {
    pub(crate) fn new() -> Hub {
        Hub::at(SITE, Token::find(|k| std::env::var(k).ok(), crate::store::home()))
    }

    fn at(site: &str, token: Option<Token>) -> Hub {
        let agent = crate::pull::agent_config()
            .http_status_as_error(false)
            // A redirect to the servers that hold the files must not carry
            // the token along; one to a repository's new name may.
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::SameHost)
            .build()
            .into();
        Hub { site: site.to_owned(), agent, token }
    }

    /// GET with, if `auth`, the token.
    fn get(&self, url: &str, auth: bool) -> Result<ureq::http::Response<ureq::Body>> {
        let mut req = self.agent.get(url).header("Accept", format!("{MEDIA_MANIFEST}, application/json, */*"));
        if let Some(t) = self.token.as_ref().filter(|_| auth) {
            req = req.header("Authorization", format!("Bearer {}", t.secret));
        }
        req.call().with_context(|| format!("asking {} for {url}", self.host()))
    }

    /// [`Hub::get`] without the token, then with it if that was refused.
    /// Returns whether the token was needed.
    fn get_or_login(&self, url: &str) -> Result<(ureq::http::Response<ureq::Body>, bool)> {
        let resp = self.get(url, false)?;
        if self.token.is_some() && matches!(resp.status().as_u16(), 401 | 403 | 404) {
            return Ok((self.get(url, true)?, true));
        }
        Ok((resp, false))
    }

    fn host(&self) -> &str {
        self.site.split("//").last().unwrap_or(&self.site)
    }

    fn page(&self, name: &ModelName) -> String {
        format!("{}/{}/{}", self.site, name.namespace, name.model)
    }

    /// What to do about a repository that can't be read.
    fn refused(&self, name: &ModelName, status: u16, listed: bool) -> anyhow::Error {
        let (page, host) = (self.page(name), self.host());
        let login = "log in with `hf auth login` or set $HF_TOKEN";
        match (&self.token, listed, status) {
            (_, false, 404) => anyhow::anyhow!("{page} does not exist"),
            (None, false, 401 | 403) => anyhow::anyhow!("{page} does not exist, or is private. If it is yours, {login}, then pull again"),
            (Some(t), false, 401 | 403) => anyhow::anyhow!("{page} does not exist, or the access token in {} may not read it", t.source),
            (None, true, 401 | 403) => anyhow::anyhow!("{page} is gated: accept its terms there, {login}, then pull again"),
            (Some(t), true, 401 | 403) => {
                anyhow::anyhow!("{page} is gated, and the access token in {} may not read it: accept its terms there with that account, and check that the token allows it", t.source)
            }
            (_, _, 429) => anyhow::anyhow!("{host} allows no more requests for now (too many in a short time). Try again in a few minutes"),
            _ => anyhow::anyhow!("{host} answered with status {status} for {page}"),
        }
    }

    /// Lists the GGUF files of `name`'s repository.
    fn list(&self, name: &ModelName) -> Result<Repo> {
        let mut url = format!("{}/api/models/{}/{}/tree/main?recursive=true", self.site, name.namespace, name.model);
        let (mut files, mut private) = (Vec::new(), false);
        loop {
            let (mut resp, auth) = if private { (self.get(&url, true)?, true) } else { self.get_or_login(&url)? };
            let status = resp.status().as_u16();
            if status != 200 {
                return Err(self.refused(name, status, false));
            }
            private |= auth;
            let next = resp.headers().get("link").and_then(|v| v.to_str().ok()).and_then(next_page).filter(|u| u.starts_with(&format!("{}/", self.site)));
            let page: Vec<serde_json::Value> = serde_json::from_str(&resp.body_mut().read_to_string()?).with_context(|| format!("reading the files of {}", self.page(name)))?;
            // Folders and small text files have no `lfs`: no model is among them.
            files.extend(page.into_iter().filter_map(|v| serde_json::from_value::<TreeEntry>(v).ok()).filter_map(|e| {
                let sha256 = e.lfs?.oid;
                e.path.to_ascii_lowercase().ends_with(".gguf").then_some(RepoFile { path: e.path, size: e.size, sha256 })
            }));
            match next {
                Some(n) => url = n,
                None => break,
            }
        }
        let (variants, projectors) = group(files);
        Ok(Repo { variants, projectors, private })
    }

    fn file_url(&self, name: &ModelName, f: &RepoFile) -> String {
        format!("{}/resolve/main/{}", self.page(name), escape(&f.path))
    }

    /// What the model file at `url` holds, from its start alone, and whether
    /// reading it takes the token (which `auth` says to send at once).
    fn contents(&self, name: &ModelName, url: &str, auth: bool) -> Result<(Contents, bool)> {
        let (resp, auth) = if auth { (self.get(url, true)?, true) } else { self.get_or_login(url)? };
        let status = resp.status().as_u16();
        if status != 200 {
            return Err(self.refused(name, status, true));
        }
        let contents = Contents::read(resp.into_body().into_reader()).with_context(|| format!("reading the start of {url}"))?;
        Ok((contents, auth))
    }

    /// Pulls `name` into the store (see the [module](self)).
    pub(crate) fn pull(&self, store: &Store, name: &ModelName, check: Check, cb: &mut dyn FnMut(&Progress), cancel: &AtomicBool) -> Result<()> {
        status(cb, "pulling manifest");
        let registry = format!("{}/v2/{}/{}", self.site, name.namespace, name.model);
        let mut resp = self.get(&format!("{registry}/manifests/{}", name.tag), false)?;
        if resp.status().as_u16() != 200 {
            return self.pull_files(store, name, check, cb, cancel);
        }
        let manifest: Manifest = serde_json::from_str(&resp.body_mut().read_to_string()?).context("parsing manifest")?;
        let url = |l: &Layer| format!("{registry}/blobs/{}", l.digest);
        let model = manifest.layer(MEDIA_MODEL).with_context(|| format!("{name} has no model file"))?;
        run_check(name, check, &self.contents(name, &url(model), false)?.0)?;
        let blobs: Vec<Download> = manifest.layers.iter().chain([&manifest.config]).map(|l| Download { layer: l.clone(), url: url(l), token: None, note: String::new() }).collect();
        download_all(&self.agent, store, name, &blobs, cb, cancel)?;
        finish(store, name, &manifest, cb)
    }

    /// Pulls a model by its files, for what the registry doesn't serve.
    fn pull_files(&self, store: &Store, name: &ModelName, check: Check, cb: &mut dyn FnMut(&Progress), cancel: &AtomicBool) -> Result<()> {
        let repo = self.list(name)?;
        let v = pick(&repo.variants, &name.tag).ok_or_else(|| self.no_such_tag(name, &repo.variants))?;
        let (mut contents, mut auth) = (Contents::default(), repo.private);
        for (i, f) in v.files.iter().enumerate() {
            let (c, a) = self.contents(name, &self.file_url(name, f), auth)?;
            auth = a;
            for t in c.types {
                if !contents.types.contains(&t) {
                    contents.types.push(t);
                }
            }
            // The others of a split model don't say.
            if i == 0 {
                contents.architecture = c.architecture;
            }
        }
        run_check(name, check, &contents)?;

        let split = v.files.len() > 1;
        let mut files: Vec<(&RepoFile, Layer, String)> = v
            .files
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let mut layer = f.layer(if i == 0 { MEDIA_MODEL } else { MEDIA_MODEL_PART });
                // Which file of the model it is, for whoever reads the manifest.
                layer.name = split.then(|| f.name().to_owned());
                (f, layer, if split { format!(" (file {} of {})", i + 1, v.files.len()) } else { String::new() })
            })
            .collect();
        files.extend(projector(&repo.projectors).map(|p| (p, p.layer(MEDIA_PROJECTOR), " (vision projector)".to_owned())));
        let token = self.token.as_ref().filter(|_| auth).map(|t| t.secret.as_str());
        let blobs: Vec<Download> = files.into_iter().map(|(f, layer, note)| Download { url: self.file_url(name, f), layer, token, note }).collect();
        download_all(&self.agent, store, name, &blobs, cb, cancel)?;

        let layers: Vec<Layer> = blobs.into_iter().map(|b| b.layer).collect();
        let blob = |l: &Layer| store.blob_path(&l.digest)?.with_context(|| format!("model blob {} is missing", l.digest));
        let parts = layers.iter().filter(|l| l.media_type == MEDIA_MODEL_PART).map(blob).collect::<Result<Vec<_>>>()?;
        let config = store.write_config(&ImageConfig::from_gguf(&gguf::GgufFile::open_split(blob(&layers[0])?, &parts)?))?;
        finish(store, name, &Manifest { schema_version: 2, media_type: MEDIA_MANIFEST.into(), config, layers }, cb)
    }

    fn no_such_tag(&self, name: &ModelName, variants: &[Variant]) -> anyhow::Error {
        let page = self.page(name);
        if variants.is_empty() {
            return anyhow::anyhow!("{page} holds no GGUF files, the only format vkllm runs. Look for a version of the model with GGUF in its name");
        }
        let have: Vec<String> = variants.iter().map(|v| format!("{} ({:.1} GB)", v.tag, v.size as f64 / 1e9)).collect();
        anyhow::anyhow!("{page} has no {}. It has: {}", name.tag, have.join(", "))
    }
}

/// Stops before a long download of something that can't be run.
fn run_check(name: &ModelName, check: Check, contents: &Contents) -> Result<()> {
    check(contents).map_err(|e| anyhow::anyhow!("vkllm can't run {name}: {e:#}. Nothing was downloaded"))
}

fn finish(store: &Store, name: &ModelName, manifest: &Manifest, cb: &mut dyn FnMut(&Progress)) -> Result<()> {
    status(cb, "writing manifest");
    store.write_manifest(name, manifest)?;
    status(cb, "success");
    Ok(())
}

/// The next page's address in a `Link` header.
fn next_page(link: &str) -> Option<String> {
    link.split(',').find(|l| l.contains("rel=\"next\"")).and_then(|l| Some(l.split_once('<')?.1.split_once('>')?.0.to_owned()))
}

/// `path` as part of a URL.
fn escape(path: &str) -> String {
    let mut out = String::new();
    for b in path.bytes() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => out.push(b as char),
            _ => out += &format!("%{b:02X}"),
        }
    }
    out
}

/// `name` without the `-00002-of-00003` of a split model's file, and that
/// file's number and count (from 1).
pub(crate) fn split_name(stem: &str) -> Option<(&str, usize, usize)> {
    let (rest, count) = stem.rsplit_once("-of-")?;
    let (base, no) = rest.rsplit_once('-')?;
    let digits = |s: &str| (s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse::<usize>().ok()).flatten();
    Some((base, digits(no)?, digits(count)?))
}

/// The quantization at the end of a GGUF file's name (without `.gguf`), such
/// as `Q4_K_M`, `UD-Q4_K_XL` or `bf16`.
pub(crate) fn quant(stem: &str) -> Option<&str> {
    let is_quant = |s: &str| {
        let s = s.to_ascii_uppercase();
        let digit = |p: &str| s.strip_prefix(p).is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()));
        (digit("Q") || digit("IQ") || digit("TQ") || digit("MXFP") || matches!(s.as_str(), "F16" | "F32" | "BF16"))
            && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    };
    let start = stem.rfind(['-', '.']).map_or(0, |i| i + 1);
    let last = &stem[start..];
    if is_quant(last) {
        // Unsloth's dynamic quantizations carry a prefix.
        let before = stem[..start].strip_suffix("UD-").filter(|b| b.is_empty() || b.ends_with(['-', '.']));
        return Some(&stem[before.map_or(start, str::len)..]);
    }
    // `Some_Model_Q4_K_M`
    last.match_indices('_').map(|(i, _)| &last[i + 1..]).find(|s| is_quant(s))
}

/// Sorts a repository's GGUF files into models (split ones put together,
/// smallest first) and vision projectors.
fn group(files: Vec<RepoFile>) -> (Vec<Variant>, Vec<RepoFile>) {
    let mut projectors = Vec::new();
    // (path without the split and `.gguf`, number of files, files by number)
    let mut models: Vec<(String, usize, Vec<(usize, RepoFile)>)> = Vec::new();
    for f in files {
        let lower = f.name().to_ascii_lowercase();
        if lower.contains("mmproj") {
            projectors.push(f);
            continue;
        }
        // Statistics for quantizing, not a model.
        if lower.contains("imatrix") {
            continue;
        }
        let stem = &f.path[..f.path.len() - ".gguf".len()];
        let (base, no, count) = split_name(stem).unwrap_or((stem, 1, 1));
        match models.iter_mut().find(|m| m.0 == base && m.1 == count) {
            Some(m) => m.2.push((no, f)),
            None => models.push((base.to_owned(), count, vec![(no, f)])),
        }
    }
    let mut variants: Vec<Variant> = Vec::new();
    for (base, count, mut files) in models {
        files.sort_by_key(|f| f.0);
        // A file is missing: it can't be run.
        if files.len() != count || files.iter().enumerate().any(|(i, f)| f.0 != i + 1) {
            continue;
        }
        let files: Vec<RepoFile> = files.into_iter().map(|f| f.1).collect();
        let stem = base.rsplit('/').next().unwrap_or(&base);
        let tag = quant(stem).unwrap_or(files[0].name()).to_owned();
        variants.push(Variant { tag, size: files.iter().map(|f| f.size).sum(), files });
    }
    // Several models of one quantization: only their names tell them apart.
    let tags: Vec<String> = variants.iter().map(|v| v.tag.to_ascii_uppercase()).collect();
    for (v, t) in variants.iter_mut().zip(&tags) {
        if tags.iter().filter(|o| *o == t).count() > 1 {
            v.tag = v.files[0].name().to_owned();
        }
    }
    variants.sort_by(|a, b| (a.size, &a.tag).cmp(&(b.size, &b.tag)));
    (variants, projectors)
}

/// The model `tag` names: by quantization or by (any of its) file names,
/// whatever the case. For `latest`, `Q4_K_M` or what is nearest to it.
fn pick<'a>(variants: &'a [Variant], tag: &str) -> Option<&'a Variant> {
    let named = |t: &str| variants.iter().find(|v| v.tag.eq_ignore_ascii_case(t) || v.files.iter().any(|f| f.name().eq_ignore_ascii_case(t)));
    if tag != crate::name::DEFAULT_TAG {
        return named(tag);
    }
    let bits = |v: &Variant| v.tag.chars().find(char::is_ascii_digit);
    named("Q4_K_M").or_else(|| ['4', '5', '6', '8', '3', '2'].iter().find_map(|&d| variants.iter().rev().find(|v| bits(v) == Some(d)))).or(variants.first())
}

/// The projector to take of those in a repository: 16-bit, like Hugging Face does.
fn projector(all: &[RepoFile]) -> Option<&RepoFile> {
    let of = |q: &str| all.iter().find(|f| f.name().strip_suffix(".gguf").and_then(quant).is_some_and(|t| t.eq_ignore_ascii_case(q)));
    of("F16").or_else(|| of("BF16")).or(all.first())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use sha2::{Digest, Sha256};

    use super::*;
    use crate::{LinkFiles, Origin, link, suggest_name};

    /// A GGUF file with one 4-element F32 tensor, as file `no` of `count`.
    fn model(arch: &str, no: u32, count: u32) -> Vec<u8> {
        fn string(b: &mut Vec<u8>, s: &str) {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(if count > 1 { 4u64 } else { 1 }.to_le_bytes());
        string(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        string(&mut b, arch);
        if count > 1 {
            for (k, v) in [("split.no", no), ("split.count", count), ("split.tensors.count", count)] {
                string(&mut b, k);
                b.extend(4u32.to_le_bytes());
                b.extend(v.to_le_bytes());
            }
        }
        string(&mut b, &format!("t{no}"));
        b.extend(1u32.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().div_ceil(32) * 32, 0);
        b.extend([no as f32; 4].iter().flat_map(|v| v.to_le_bytes()));
        b
    }

    fn sha(b: &[u8]) -> String {
        format!("{:x}", Sha256::digest(b))
    }

    /// What a stand-in server answers: status, a header line (`SITE` in it
    /// stands for the server's address), body.
    #[derive(Clone, Default)]
    struct Answer {
        status: u16,
        header: String,
        body: Vec<u8>,
        /// Answered with a 401 without this token.
        token: Option<&'static str>,
        /// Only this many bytes of the first answer arrive, and of the second.
        cut: Option<usize>,
        then_cut: Option<usize>,
    }

    fn ok(body: impl Into<Vec<u8>>) -> Answer {
        Answer { status: 200, body: body.into(), ..Default::default() }
    }

    /// The requests a server got: (path, `Authorization`, `Range`).
    type Seen = Arc<Mutex<Vec<(String, String, String)>>>;

    /// Serves `pages` by path until the tests end. Returns its address.
    fn serve(mut pages: HashMap<String, Answer>) -> (String, Seen) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}", listener.local_addr().unwrap());
        let seen = Seen::default();
        let (log, site) = (seen.clone(), addr.clone());
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let mut conn = conn.unwrap();
                let mut lines = BufReader::new(conn.try_clone().unwrap()).lines().map_while(Result::ok);
                let Some(path) = lines.next().and_then(|l| l.split(' ').nth(1).map(str::to_owned)) else { continue };
                let (mut auth, mut range) = (String::new(), String::new());
                for l in lines.take_while(|l| !l.is_empty()) {
                    let (k, v) = l.split_once(": ").unwrap();
                    match k.to_ascii_lowercase().as_str() {
                        "authorization" => auth = v.to_owned(),
                        "range" => range = v.to_owned(),
                        _ => {}
                    }
                }
                log.lock().unwrap().push((path.clone(), auth.clone(), range.clone()));
                let mut a = pages.get(&path).cloned().unwrap_or(Answer { status: 404, ..ok("{}") });
                if a.token.is_some_and(|t| auth != format!("Bearer {t}")) {
                    a = Answer { status: 401, ..ok("{\"error\":\"log in\"}") };
                }
                if a.status == 200 && !range.is_empty() {
                    let (from, to) = range.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
                    let to = to.parse::<usize>().map_or(a.body.len(), |t| (t + 1).min(a.body.len()));
                    a.body = a.body[from.parse::<usize>().unwrap()..to].to_vec();
                    a.status = 206;
                }
                let head = format!("HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n{}\r\n", a.status, a.body.len(), a.header.replace("SITE", &site));
                conn.write_all(head.as_bytes()).unwrap();
                // Whoever reads only the start of a file closes the connection early.
                let _ = conn.write_all(&a.body[..a.cut.unwrap_or(a.body.len())]);
                // Each file's start is read first, then the file.
                if let Some(p) = pages.get_mut(&path).filter(|p| p.cut.is_some()) {
                    (p.cut, p.then_cut) = (p.then_cut, None);
                }
            }
        });
        (addr, seen)
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vkllm-hf-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn store(dir: &Path) -> Store {
        Store { root: dir.to_owned(), extra_roots: Vec::new(), origin: Origin::Flag }
    }

    fn tree(files: &[(&str, &[u8])]) -> String {
        let of = |(p, b): &(&str, &[u8])| serde_json::json!({ "type": "file", "path": p, "size": b.len(), "lfs": { "oid": sha(b) } });
        serde_json::to_string(&files.iter().map(of).collect::<Vec<_>>()).unwrap()
    }

    const LIST: &str = "/api/models/me/M-GGUF/tree/main?recursive=true";

    fn only_llama(c: &Contents) -> Result<()> {
        ensure!(c.architecture == "llama" && c.types == [gguf::GgmlType::F32], "{c:?} is something else");
        Ok(())
    }

    fn pull(hub: &Hub, store: &Store, name: &str) -> Result<Vec<String>> {
        let mut said = Vec::new();
        let name = ModelName::parse(name).unwrap();
        hub.pull(store, &name, &only_llama, &mut |p| said.push(p.status.clone()), &AtomicBool::new(false))?;
        Ok(said)
    }

    #[test]
    fn takes_the_registrys_answer() {
        let (gguf, template) = (model("llama", 0, 1), b"{{ .Prompt }}".to_vec());
        let config = br#"{"model_format":"gguf","model_family":"llama"}"#.to_vec();
        let layer = |media: &str, b: &[u8]| serde_json::json!({ "mediaType": media, "digest": format!("sha256:{}", sha(b)), "size": b.len() });
        let manifest = serde_json::json!({
            "schemaVersion": 2, "mediaType": MEDIA_MANIFEST, "config": layer(crate::MEDIA_CONFIG, &config),
            "layers": [layer(MEDIA_MODEL, &gguf), layer(crate::MEDIA_TEMPLATE, &template)],
        });
        let mut pages = HashMap::from([("/v2/me/M-GGUF/manifests/latest".to_owned(), ok(manifest.to_string()))]);
        for b in [&gguf, &template, &config] {
            pages.insert(format!("/v2/me/M-GGUF/blobs/sha256:{}", sha(b)), ok(b.clone()));
        }
        let (site, seen) = serve(pages);
        let d = scratch("registry");
        let s = store(&d);
        // A token that isn't needed isn't sent.
        let hub = Hub::at(&site, Some(Token { secret: "hf_secret".into(), source: "a test".into() }));
        pull(&hub, &s, "hf.co/me/M-GGUF").unwrap();
        assert!(seen.lock().unwrap().iter().all(|r| r.1.is_empty()));
        let m = s.get(&ModelName::parse("hf.co/me/M-GGUF").unwrap()).unwrap().unwrap();
        assert_eq!(std::fs::read(m.model_path(&s).unwrap()).unwrap(), gguf);
        assert_eq!(m.template(&s).unwrap().unwrap(), "{{ .Prompt }}");
        assert_eq!(m.config(&s).model_family, "llama");
        // An architecture that can't be run stops before the download.
        let n = ModelName::parse("hf.co/me/M-GGUF").unwrap();
        let e = hub.pull(&store(&d.join("other")), &n, &|_| anyhow::bail!("no llamas"), &mut |_| {}, &AtomicBool::new(false)).unwrap_err().to_string();
        assert!(e.contains("no llamas. Nothing was downloaded"), "{e}");
        assert!(!d.join("other").exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn split_gated_model() {
        let parts: Vec<Vec<u8>> = (0..3).map(|i| model("llama", i, 3)).collect();
        let mmproj = model("clip", 0, 1);
        let names: Vec<String> = (1..=3).map(|i| format!("Q4 K/M-Q4_K_M-{i:05}-of-00003.gguf")).collect();
        // The servers that hold the files are others than the site.
        let mut held: HashMap<String, Answer> = parts.iter().enumerate().map(|(i, p)| (format!("/{i}"), ok(p.clone()))).collect();
        let second = held.get_mut("/1").unwrap();
        (second.cut, second.then_cut) = (Some(second.body.len()), Some(100));
        held.insert("/v".into(), ok(mmproj.clone()));
        let (files, files_seen) = serve(held);
        let files = files.replace("127.0.0.1", "localhost");
        let to = |p: &str| Answer { status: 302, header: format!("Location: {files}/{p}\r\n"), token: Some("hf_secret"), ..Default::default() };
        // Listed out of order.
        let list = tree(&[(&names[2], &parts[2]), (&names[0], &parts[0]), (&names[1], &parts[1]), ("mmproj-F16.gguf", &mmproj)]);
        let mut pages = HashMap::from([(LIST.to_owned(), ok(list)), ("/me/M-GGUF/resolve/main/mmproj-F16.gguf".into(), to("v"))]);
        for (i, n) in names.iter().enumerate() {
            pages.insert(format!("/me/M-GGUF/resolve/main/{}", n.replace(' ', "%20")), to(&i.to_string()));
        }
        let (site, seen) = serve(pages);
        let d = scratch("split");
        let s = store(&d);

        let e = pull(&Hub::at(&site, None), &s, "hf.co/me/M-GGUF:Q4_K_M").unwrap_err().to_string();
        assert!(e.contains("is gated: accept its terms") && e.contains("HF_TOKEN"), "{e}");
        let wrong = Hub::at(&site, Some(Token { secret: "hf_wrong".into(), source: "a test".into() }));
        let e = pull(&wrong, &s, "hf.co/me/M-GGUF:Q4_K_M").unwrap_err().to_string();
        assert!(e.contains("the access token in a test may not read it") && !e.contains("hf_wrong"), "{e}");

        let hub = Hub::at(&site, Some(Token { secret: "hf_secret".into(), source: "a test".into() }));
        let said = pull(&hub, &s, "hf.co/me/M-GGUF:q4_k_m").unwrap();
        for what in ["(file 1 of 3)", "(file 3 of 3)", "(vision projector)"] {
            assert!(said.iter().any(|s| s.ends_with(what)), "{said:?}");
        }
        let m = s.get(&ModelName::parse("hf.co/me/M-GGUF:q4_k_m").unwrap()).unwrap().unwrap();
        let f = gguf::GgufFile::open_split(m.model_path(&s).unwrap(), &m.model_parts(&s).unwrap()).unwrap();
        assert_eq!(f.tensors.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["t0", "t1", "t2"]);
        assert_eq!(std::fs::read(m.projector_path(&s).unwrap().unwrap()).unwrap(), mmproj);
        assert_eq!((m.config(&s).model_family.as_str(), m.config(&s).model_type.as_str()), ("llama", "0K"));
        // The download that broke off went on where it stopped.
        assert!(files_seen.lock().unwrap().iter().any(|r| r.0 == "/1" && r.2 == "bytes=100-"));
        // The site got the token only where it had refused without, and the
        // servers it redirects to never did.
        assert!(files_seen.lock().unwrap().iter().all(|r| r.1.is_empty()));
        assert!(seen.lock().unwrap().iter().filter(|r| r.0 == LIST || r.0.starts_with("/v2")).all(|r| r.1.is_empty()));
        // Deleting the model deletes all of its files.
        s.delete(&m.name).unwrap();
        assert_eq!(std::fs::read_dir(d.join("blobs")).unwrap().count(), 0);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn says_what_a_repository_has() {
        let (a, b) = (model("llama", 0, 1), model("bert", 0, 1));
        // In two pages.
        let mut pages = HashMap::new();
        pages.insert("/api/models/me/None/tree/main?recursive=true".to_owned(), ok(r#"[{"type":"directory","path":"x","size":0},{"type":"file","path":"README.md","size":3}]"#));
        pages.insert(LIST.to_owned(), Answer { header: "Link: <SITE/next>; rel=\"next\"\r\n".into(), ..ok(tree(&[("M-Q8_0.gguf", &a), ("imatrix.gguf", &a)])) });
        pages.insert("/next".to_owned(), ok(tree(&[("M-UD-Q2_K_XL.gguf", &b)])));
        pages.insert("/me/M-GGUF/resolve/main/M-UD-Q2_K_XL.gguf".to_owned(), ok(b));
        let (site, _) = serve(pages);
        let hub = Hub::at(&site, None);
        let d = scratch("tags");
        let s = store(&d);
        let e = pull(&hub, &s, "hf.co/me/M-GGUF:Q4_K_M").unwrap_err().to_string();
        assert!(e.contains("has no Q4_K_M. It has: Q8_0 (0.0 GB), UD-Q2_K_XL (0.0 GB)"), "{e}");
        let e = pull(&hub, &s, "hf.co/me/M-GGUF:UD-Q2_K_XL").unwrap_err().to_string();
        assert!(e.contains("bert") && e.contains("is something else"), "{e}");
        let e = pull(&hub, &s, "hf.co/me/None").unwrap_err().to_string();
        assert!(e.contains("holds no GGUF files"), "{e}");
        let e = pull(&hub, &s, "hf.co/me/Missing").unwrap_err().to_string();
        assert!(e.contains("does not exist"), "{e}");
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0, "nothing was downloaded");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn groups_files_into_models() {
        let f = |p: &str, size: u64| RepoFile { path: p.into(), size, sha256: String::new() };
        let tags = |files: &[RepoFile]| group(files.to_vec()).0.into_iter().map(|v| v.tag).collect::<Vec<_>>();
        let repo = [
            f("M-F16.gguf", 90),
            f("Q8_0/M-Q8_0-00002-of-00002.gguf", 30),
            f("Q8_0/M-Q8_0-00001-of-00002.gguf", 20),
            f("Q6_K/M-Q6_K-00001-of-00002.gguf", 20), // the second is missing
            f("M.UD-Q4_K_XL.gguf", 25),
            f("M.i1-IQ4_NL.gguf", 24),
            f("mmproj-BF16.gguf", 1),
            f("mmproj-F16.gguf", 1),
        ];
        let (v, p) = group(repo.to_vec());
        assert_eq!(v.iter().map(|v| (v.tag.as_str(), v.size, v.files.len())).collect::<Vec<_>>(), [("IQ4_NL", 24, 1), ("UD-Q4_K_XL", 25, 1), ("Q8_0", 50, 2), ("F16", 90, 1)]);
        assert_eq!(projector(&p).unwrap().path, "mmproj-F16.gguf");
        // No Q4_K_M: the largest 4-bit one.
        assert_eq!(pick(&v, "latest").unwrap().tag, "UD-Q4_K_XL");
        assert_eq!(pick(&v, "M-Q8_0-00001-of-00002.gguf").unwrap().tag, "Q8_0");
        assert!(pick(&v, "Q4_K_M").is_none());
        // One quantization of two models, and a file that names none.
        assert_eq!(tags(&[f("a-q4_0.gguf", 1), f("b-Q4_0.gguf", 2), f("c.gguf", 3)]), ["a-q4_0.gguf", "b-Q4_0.gguf", "c.gguf"]);
        for (stem, q) in [("Some_Model_Q4_K_M", Some("Q4_K_M")), ("m-mxfp4", Some("mxfp4")), ("Qwen3-8B", None), ("CLOUD-Q4_0", Some("Q4_0")), ("Q4_0", Some("Q4_0"))] {
            assert_eq!(quant(stem), q, "{stem}");
        }
    }

    #[test]
    fn finds_the_token() {
        let d = scratch("token");
        std::fs::write(d.join("token"), "hf_file\n").unwrap();
        let home = d.display().to_string();
        let find = |vars: &[(&str, &str)]| {
            let vars: HashMap<String, String> = vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            Token::find(|k| vars.get(k).cloned(), Some(d.join("nowhere"))).map(|t| t.secret)
        };
        assert_eq!(find(&[("HF_HOME", &home)]).as_deref(), Some("hf_file"));
        assert_eq!(find(&[("HF_TOKEN", " hf_env "), ("HF_HOME", &home)]).as_deref(), Some("hf_env"));
        assert_eq!(find(&[("HF_TOKEN", "two\nlines")]), None);
        assert_eq!(find(&[]), None);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn links_a_split_model() {
        let d = scratch("link");
        for i in 0..2 {
            std::fs::write(d.join(format!("Tiny-Q8_0-{:05}-of-00002.gguf", i + 1)), model("llama", i, 2)).unwrap();
        }
        std::fs::write(d.join("mmproj.gguf"), model("clip", 0, 1)).unwrap();
        let first = d.join("Tiny-Q8_0-00001-of-00002.gguf");
        let s = store(&d.join("store"));
        let name = suggest_name(&first);
        assert_eq!(name, "tiny:q8_0");
        assert_eq!(suggest_name(Path::new("/x/My Model (v2).gguf")), "my-model--v2");
        assert_eq!(suggest_name(Path::new("Q4_0.gguf")), "q4_0");
        let name = ModelName::parse(&name).unwrap();
        let go = |files: &LinkFiles, stop: bool| link(&s, &name, files, &only_llama, &mut |_| {}, &AtomicBool::new(stop));
        let files = LinkFiles { model: first.clone(), projector: Some(d.join("mmproj.gguf")), ..Default::default() };
        assert!(go(&files, true).unwrap_err().to_string().contains("cancelled"));
        assert!(s.get(&name).unwrap().is_none());
        go(&files, false).unwrap();
        let m = s.get(&name).unwrap().unwrap();
        assert_eq!(gguf::GgufFile::open_split(m.model_path(&s).unwrap(), &m.model_parts(&s).unwrap()).unwrap().tensors.len(), 2);
        assert!(m.projector_path(&s).unwrap().is_some());
        // The projector alone isn't a model.
        let e = go(&LinkFiles { model: d.join("mmproj.gguf"), ..Default::default() }, false).unwrap_err().to_string();
        assert!(e.contains("vision projector, not a model"), "{e}");
        s.delete(&name).unwrap();
        assert!(first.exists(), "deleting the model leaves its files alone");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
