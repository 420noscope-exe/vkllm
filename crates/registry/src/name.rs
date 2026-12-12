//! Model names: `[host/][namespace/]model[:tag]`.

use anyhow::{Result, bail};

pub const DEFAULT_HOST: &str = "registry.ollama.ai";
pub const DEFAULT_NAMESPACE: &str = "library";
pub const DEFAULT_TAG: &str = "latest";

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
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim();
        let s = s.strip_prefix("https://").or_else(|| s.strip_prefix("http://")).unwrap_or(s);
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

        assert!(ModelName::parse("../../etc/passwd").is_err());
        assert!(ModelName::parse("a/b/c/d").is_err());
    }
}
