//! Model names: `[host/][namespace/]model[:tag]`.

use anyhow::{Result, bail};

pub const DEFAULT_HOST: &str = "registry.ollama.ai";
pub const DEFAULT_NAMESPACE: &str = "library";
pub const DEFAULT_TAG: &str = "latest";
/// Names of Hugging Face's site.
const HF_HOSTS: [&str; 2] = ["hf.co", "huggingface.co"];

/// A fully qualified model name. Missing parts default to
/// `registry.ollama.ai`, `library` and `latest`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelName {
    /// Registry host (with port, if any).
    pub host: String,
    /// User or organisation (`library` for official models).
    pub namespace: String,
    /// Model name.
    pub model: String,
    /// Tag (size or quantization variant).
    pub tag: String,
}

impl ModelName {
    /// Parses names the way Ollama does: `qwen2.5:0.5b`, `user/model`,
    /// `hf.co/bartowski/Some-Model-GGUF:Q4_K_M`, `http://host:port/ns/model:tag`.
    /// Links to a Hugging Face repository or a GGUF file in one work too.
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim();
        let link = s.strip_prefix("https://").or_else(|| s.strip_prefix("http://"));
        let from_link = link.unwrap_or(s);
        if let Some(path) = HF_HOSTS.iter().find_map(|h| from_link.strip_prefix(h)?.strip_prefix('/'))
            && (link.is_some() || path.split('/').count() > 2)
        {
            return Self::parse(&hf_link(path)?);
        }
        let s = from_link;
        if s.is_empty() {
            bail!("empty model name");
        }
        // A ':' after the last '/' starts the tag (a ':' before it is a port).
        let last_slash = s.rfind('/');
        let (path, tag) = match s.rfind(':') {
            Some(c) if last_slash.is_none_or(|sl| c > sl) => (&s[..c], &s[c + 1..]),
            _ => (s, DEFAULT_TAG),
        };
        let parts: Vec<&str> = path.split('/').collect();
        let (host, namespace, model) = match parts.as_slice() {
            [m] => (DEFAULT_HOST, DEFAULT_NAMESPACE, *m),
            [ns, m] => (DEFAULT_HOST, *ns, *m),
            [h, ns, m] => (*h, *ns, *m),
            _ => bail!("invalid model name {s:?}"),
        };
        let tag = if tag.is_empty() { DEFAULT_TAG } else { tag };
        let name = ModelName {
            host: host.to_owned(),
            namespace: namespace.to_owned(),
            model: model.to_owned(),
            tag: tag.to_owned(),
        };
        for part in [&name.host, &name.namespace, &name.model, &name.tag] {
            let ok = !part.is_empty()
                && part != "."
                && part != ".."
                && part.chars().all(|c| c.is_ascii_alphanumeric() || "._-:".contains(c));
            if !ok {
                bail!("invalid model name {s:?}");
            }
        }
        Ok(name)
    }

    /// The short form Ollama displays (`qwen2.5:0.5b`, `user/model:tag`).
    pub fn display(&self) -> String {
        if self.host == DEFAULT_HOST && self.namespace == DEFAULT_NAMESPACE {
            format!("{}:{}", self.model, self.tag)
        } else if self.host == DEFAULT_HOST {
            format!("{}/{}:{}", self.namespace, self.model, self.tag)
        } else {
            format!("{}/{}/{}:{}", self.host, self.namespace, self.model, self.tag)
        }
    }

    /// Whether this is a Hugging Face repository.
    pub fn is_hugging_face(&self) -> bool {
        HF_HOSTS.contains(&self.host.as_str())
    }

    /// Base URL of the registry API for this repository.
    pub fn repo_url(&self) -> String {
        // Plain HTTP only for local registries, like Ollama's `--insecure`.
        let scheme = if self.host.starts_with("localhost") || self.host.starts_with("127.0.0.1") {
            "http"
        } else {
            "https"
        };
        format!("{scheme}://{}/v2/{}/{}", self.host, self.namespace, self.model)
    }
}

/// The name for a Hugging Face link without its host: `owner/repository`,
/// `owner/repository/tree/main`, or, for one file,
/// `owner/repository/blob/main/file.gguf` (`resolve` in download links).
fn hf_link(path: &str) -> Result<String> {
    let (path, query) = path.split_once('?').unwrap_or((path, ""));
    let path = path.split('#').next().unwrap_or("").trim_end_matches('/');
    // A repository's page, with a file's details open.
    let shown = query.split('&').find_map(|q| q.strip_prefix("show_file_info=")).and_then(|f| f.rsplit("%2F").next());
    let parts: Vec<&str> = path.split('/').collect();
    Ok(match parts.as_slice() {
        [owner, repo] => match shown {
            Some(file) => format!("hf.co/{owner}/{repo}:{file}"),
            None => format!("hf.co/{owner}/{repo}"),
        },
        [owner, repo, "tree" | "blob" | "resolve", "main", rest @ ..] => match rest.last() {
            Some(file) => format!("hf.co/{owner}/{repo}:{file}"),
            None => format!("hf.co/{owner}/{repo}"),
        },
        [_, _, "tree" | "blob" | "resolve", branch, ..] => bail!("only files on a Hugging Face repository's main branch can be pulled, not on {branch:?}"),
        _ => bail!("{path:?} is not a Hugging Face model: expected hf.co/<owner>/<repository>, with :<quantization> if you like"),
    })
}

impl std::fmt::Display for ModelName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.display())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ollama_names() {
        let n = ModelName::parse("qwen2.5:0.5b").unwrap();
        assert_eq!((n.host.as_str(), n.namespace.as_str(), n.model.as_str(), n.tag.as_str()),
            ("registry.ollama.ai", "library", "qwen2.5", "0.5b"));
        assert_eq!(n.display(), "qwen2.5:0.5b");

        let n = ModelName::parse("hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M").unwrap();
        assert_eq!(n.host, "hf.co");
        assert_eq!(n.tag, "Q4_K_M");

        let n = ModelName::parse("localhost:5000/me/model").unwrap();
        assert_eq!(n.host, "localhost:5000");
        assert_eq!(n.tag, "latest");

        for (link, name) in [
            ("https://huggingface.co/bartowski/Some-GGUF", "hf.co/bartowski/Some-GGUF:latest"),
            ("https://huggingface.co/bartowski/Some-GGUF:Q8_0", "hf.co/bartowski/Some-GGUF:Q8_0"),
            ("https://huggingface.co/bartowski/Some-GGUF/tree/main", "hf.co/bartowski/Some-GGUF:latest"),
            ("https://hf.co/a/B/tree/main/Q4_K_M/", "hf.co/a/B:Q4_K_M"),
            ("https://huggingface.co/a/B/blob/main/B-Q4_0.gguf", "hf.co/a/B:B-Q4_0.gguf"),
            ("huggingface.co/a/B/resolve/main/sub/B-Q4_0.gguf?download=true", "hf.co/a/B:B-Q4_0.gguf"),
            ("https://huggingface.co/a/B?show_file_info=sub%2FB-Q4_0.gguf", "hf.co/a/B:B-Q4_0.gguf"),
            // Typed as a name, it keeps the host: a store may have it under either.
            ("huggingface.co/a/B:q4_0", "huggingface.co/a/B:q4_0"),
        ] {
            let n = ModelName::parse(link).unwrap();
            assert_eq!(n.display(), name, "{link}");
            assert!(n.is_hugging_face());
            assert_eq!(ModelName::parse(&n.display()).unwrap(), n);
        }
        assert!(!ModelName::parse("someone/hf.co").unwrap().is_hugging_face());
        assert!(ModelName::parse("https://huggingface.co/a/B/tree/v2").unwrap_err().to_string().contains("main branch"));
        assert!(ModelName::parse("https://huggingface.co/datasets/a/B").is_err());
        assert!(ModelName::parse("https://huggingface.co/a").is_err());

        assert!(ModelName::parse("../../etc/passwd").is_err());
        assert!(ModelName::parse("a/b/c/d").is_err());
    }
}
