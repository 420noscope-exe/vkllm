//! Ollama's native API (`/api/*`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, mpsc};

use engine::chat::Message;
use registry::{ImageConfig, Layer, MEDIA_LICENSE, MEDIA_MESSAGES, MEDIA_MODEL, MEDIA_PARAMS, MEDIA_SYSTEM, MEDIA_TEMPLATE, Manifest, ModelName};
use serde_json::{Map, Value, json};
use sha2_like::digest_bytes;

use crate::request::{self, Done, Event, GenRequest, Input};
use crate::manager::{ApiError, capabilities, want};
use crate::util::{now_rfc3339, parse_keep_alive, rfc3339};
use crate::{Reply, Server};

/// sha256 for blobs we create (template/system/params layers).
mod sha2_like {
    pub fn digest_bytes(b: &[u8]) -> String {
        use sha2::Digest;
        format!("sha256:{:x}", sha2::Sha256::digest(b))
    }
}

fn str_field(v: &Value, k: &str) -> String {
    v.get(k).and_then(Value::as_str).unwrap_or("").to_owned()
}

fn model_field(v: &Value) -> Result<String, ApiError> {
    let m = v.get("model").or_else(|| v.get("name")).and_then(Value::as_str).unwrap_or("");
    if m.is_empty() {
        return Err(ApiError::bad("model is required"));
    }
    Ok(m.to_owned())
}

pub fn details(cfg: &ImageConfig, model: Option<&engine::Model>) -> Value {
    let family = if cfg.model_family.is_empty() { model.map(|m| m.info.architecture.clone()).unwrap_or_default() } else { cfg.model_family.clone() };
    let families = cfg.model_families.clone().unwrap_or_else(|| if family.is_empty() { vec![] } else { vec![family.clone()] });
    json!({
        "parent_model": "",
        "format": if cfg.model_format.is_empty() { "gguf" } else { &cfg.model_format },
        "family": family,
        "families": families,
        "parameter_size": if cfg.model_type.is_empty() { model.map(|m| registry::param_size(m.info.parameters)).unwrap_or_default() } else { cfg.model_type.clone() },
        "quantization_level": if cfg.file_type.is_empty() { model.map(|m| m.info.file_type.clone()).unwrap_or_default() } else { cfg.file_type.clone() },
    })
}

/// Opens a model's GGUF, with all of its files if it is split.
fn open_model(srv: &Server, m: &registry::LocalModel) -> anyhow::Result<gguf::GgufFile> {
    gguf::GgufFile::open_split(m.model_path(&srv.store)?, &m.model_parts(&srv.store)?)
}

/// Details for a model that isn't loaded, read from its GGUF header when the
/// config blob is sparse, as Hugging Face's are. Reading a header takes some
/// 20 ms, so what it says is remembered, by the manifest's digest.
fn details_from_store(srv: &Server, m: &registry::LocalModel) -> Value {
    static READ: Mutex<BTreeMap<String, ImageConfig>> = Mutex::new(BTreeMap::new());
    let mut cfg = m.config(&srv.store);
    if cfg.model_family.is_empty() || cfg.model_type.is_empty() || cfg.file_type.is_empty() {
        let mut known = READ.lock().unwrap_or_else(|e| e.into_inner());
        let read = known.get(&m.digest).cloned().or_else(|| {
            let read = ImageConfig::from_gguf(&open_model(srv, m).ok()?);
            known.insert(m.digest.clone(), read.clone());
            Some(read)
        });
        drop(known);
        if let Some(read) = read {
            for (field, read) in [(&mut cfg.model_family, read.model_family), (&mut cfg.model_type, read.model_type), (&mut cfg.file_type, read.file_type)] {
                if field.is_empty() {
                    *field = read;
                }
            }
        }
    }
    details(&cfg, None)
}

pub fn tags(srv: &Server) -> Result<Value, ApiError> {
    let models: Vec<Value> = srv
        .store
        .list()?
        .iter()
        .map(|m| {
            json!({
                "name": m.name.display(),
                "model": m.name.display(),
                "modified_at": rfc3339(m.modified),
                "size": m.manifest.layers.iter().map(|l| l.size).sum::<u64>(),
                "digest": m.digest,
                "details": details_from_store(srv, m),
            })
        })
        .collect();
    Ok(json!({ "models": models }))
}

fn gguf_value(v: &gguf::Value, verbose: bool) -> Value {
    use gguf::{Array, Value as G};
    match v {
        G::U8(x) => json!(x),
        G::I8(x) => json!(x),
        G::U16(x) => json!(x),
        G::I16(x) => json!(x),
        G::U32(x) => json!(x),
        G::I32(x) => json!(x),
        G::U64(x) => json!(x),
        G::I64(x) => json!(x),
        G::F32(x) => json!(x),
        G::F64(x) => json!(x),
        G::Bool(x) => json!(x),
        G::String(s) => json!(s),
        G::Array(a) if !verbose && a.len() > 16 => Value::Null,
        G::Array(a) => match a {
            Array::String(v) => json!(v),
            Array::F32(v) => json!(v),
            other => other.as_i64_vec().map_or(Value::Null, |v| json!(v)),
        },
    }
}

fn format_params(map: &Map<String, Value>) -> String {
    let mut out = String::new();
    for (k, v) in map {
        let vals: Vec<&Value> = match v {
            Value::Array(a) => a.iter().collect(),
            other => vec![other],
        };
        for val in vals {
            let shown = match val {
                Value::String(s) => format!("\"{s}\""),
                other => other.to_string(),
            };
            out.push_str(&format!("{k:<30} {shown}\n"));
        }
    }
    out
}

/// Whether `f` (Qwen 3.5/3.6, Qwen 4, Gemma 3 or 4, LLaVA, Inkling 2) has a vision
/// projector in the store holding an image encoder vkllm runs, which it
/// loads with the model (so it takes images), unless `VKLLM_VISION=0`; and
/// whether that projector also holds Gemma 4's audio encoder (so it takes
/// sound files).
fn image_projector(f: &gguf::GgufFile, local: &registry::LocalModel, store: &registry::Store) -> Result<(bool, bool), ApiError> {
    let text = matches!(f.architecture(), Some("qwen35" | "qwen35moe" | "qwen4exp" | "gemma3" | "gemma4" | "llama" | "inkling2" | "inkling2_loop"));
    if std::env::var("VKLLM_VISION").as_deref() == Ok("0") || !text {
        return Ok((false, false));
    }
    Ok(match local.projector_path(store)? {
        Some(p) => match gguf::GgufFile::open(&p) {
            Ok(g) if engine::model::projector_kind(&g).is_some() => (true, engine::gemma_audio::is_projector(&g)),
            _ => (false, false),
        },
        None => (false, false),
    })
}

pub fn show(srv: &Server, req: &Value) -> Result<Value, ApiError> {
    let model = model_field(req)?;
    let verbose = req.get("verbose").and_then(Value::as_bool).unwrap_or(false);
    let name = ModelName::parse(&model).map_err(|e| ApiError::bad(e.to_string()))?;
    let local = srv.store.get(&name)?.ok_or_else(|| ApiError::not_found(format!("model '{model}' not found")))?;
    if local.is_tensor_model() {
        let pipeline = local.pipeline(&srv.store).unwrap_or_default();
        return Ok(json!({
            "modelfile": format!("# Modelfile generated by \"ollama show\"\nFROM {}\n", name.display()),
            "parameters": "",
            "template": "",
            "details": details_from_store(srv, &local),
            "model_info": { "general.architecture": pipeline },
            "capabilities": ["image"],
            "modified_at": rfc3339(local.modified),
        }));
    }
    let f = open_model(srv, &local)?;
    let mut info = Map::new();
    for (k, v) in &f.metadata {
        info.insert(k.clone(), gguf_value(v, verbose));
    }
    info.insert("general.parameter_count".into(), json!(f.tensors.iter().map(|t| t.n_elements()).sum::<u64>()));
    let template = local.template(&srv.store)?;
    let jinja = f.get_str("tokenizer.chat_template");
    let system = local.system(&srv.store)?;
    let params = local.params(&srv.store)?.unwrap_or_default();
    let license = local.license(&srv.store)?;
    let tok = engine::tokenizer::Tokenizer::from_gguf(&f).ok();
    let config = local.config(&srv.store);
    let mut caps = capabilities(jinja, template.as_deref(), tok.as_ref(), config.renderer.as_deref(), config.parser.as_deref());
    let (vision, audio) = image_projector(&f, &local, &srv.store)?;
    if engine::vision::has_encoder(&f) || vision {
        caps.push("vision");
    }
    if audio {
        caps.push("audio");
    }
    let mut modelfile = format!(
        "# Modelfile generated by \"ollama show\"\n# To build a new Modelfile based on this, replace FROM with:\n# FROM {}\n\nFROM {}\n",
        name.display(),
        f.path.display()
    );
    if let Some(t) = &template {
        modelfile.push_str(&format!("TEMPLATE \"\"\"{t}\"\"\"\n"));
    }
    if let Some(s) = &system {
        modelfile.push_str(&format!("SYSTEM \"\"\"{s}\"\"\"\n"));
    }
    for line in format_params(&params).lines() {
        let mut it = line.splitn(2, ' ');
        let (k, v) = (it.next().unwrap_or(""), it.next().unwrap_or("").trim());
        modelfile.push_str(&format!("PARAMETER {k} {v}\n"));
    }
    for l in &license {
        modelfile.push_str(&format!("LICENSE \"\"\"{l}\"\"\"\n"));
    }
    let mut out = json!({
        "modelfile": modelfile,
        "parameters": format_params(&params),
        "template": template.clone().or(jinja.map(str::to_owned)).unwrap_or_default(),
        "details": details_from_store(srv, &local),
        "model_info": info,
        "capabilities": caps,
        "modified_at": rfc3339(local.modified),
    });
    if let Some(s) = system {
        out["system"] = json!(s);
    }
    if !license.is_empty() {
        out["license"] = json!(license.join("\n"));
    }
    Ok(out)
}

pub fn copy(srv: &Server, req: &Value) -> Result<(), ApiError> {
    let src = ModelName::parse(&str_field(req, "source")).map_err(|e| ApiError::bad(e.to_string()))?;
    let dst = ModelName::parse(&str_field(req, "destination")).map_err(|e| ApiError::bad(e.to_string()))?;
    if srv.store.get(&src)?.is_none() {
        return Err(ApiError::not_found(format!("model '{}' not found", src.display())));
    }
    srv.store.copy(&src, &dst)?;
    Ok(())
}

pub fn delete(srv: &Server, req: &Value) -> Result<(), ApiError> {
    let model = model_field(req)?;
    let name = ModelName::parse(&model).map_err(|e| ApiError::bad(e.to_string()))?;
    if srv.store.get(&name)?.is_none() {
        return Err(ApiError::not_found(format!("model '{model}' not found")));
    }
    // Unload it first if it's running.
    srv.models.unload(&name.display());
    srv.store.delete(&name).map_err(|e| ApiError::bad(format!("{e:#}")))?;
    Ok(())
}

pub fn pull(srv: &Server, req: &Value, reply: &mut Reply) -> std::io::Result<()> {
    let model = match model_field(req) {
        Ok(m) => m,
        Err(e) => return reply.error(&e),
    };
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(true);
    let name = match ModelName::parse(&model) {
        Ok(n) => n,
        Err(e) => return reply.error(&ApiError::bad(e.to_string())),
    };
    let cancel = AtomicBool::new(false);
    if stream {
        reply.start_ndjson()?;
        let mut last_err = None;
        let r = registry::pull(&srv.store, &name, &engine::check, &mut |p| {
            let mut v = json!({ "status": p.status });
            if let Some(d) = &p.digest {
                v["digest"] = json!(d);
                v["total"] = json!(p.total);
                v["completed"] = json!(p.completed);
            }
            if let Err(e) = reply.line(&v) {
                last_err = Some(e);
                cancel.store(true, Ordering::Relaxed);
            }
        }, &cancel);
        if let Err(e) = r {
            if last_err.is_none() {
                reply.line(&json!({ "error": format!("{e:#}") }))?;
            }
        }
        reply.end()
    } else {
        match registry::pull(&srv.store, &name, &engine::check, &mut |_| {}, &cancel) {
            Ok(()) => reply.json(200, &json!({ "status": "success" })),
            Err(e) => reply.error(&ApiError::internal(format!("{e:#}"))),
        }
    }
}

/// `POST /api/create`: a new model from an existing one (or uploaded GGUF
/// blobs) with its own template, system prompt, parameters or license.
pub fn create(srv: &Server, req: &Value, reply: &mut Reply) -> std::io::Result<()> {
    let result = (|| -> Result<Vec<String>, ApiError> {
        let model = model_field(req)?;
        let name = ModelName::parse(&model).map_err(|e| ApiError::bad(e.to_string()))?;
        if req.get("quantize").and_then(Value::as_str).is_some_and(|q| !q.is_empty()) {
            return Err(ApiError::bad("quantize is not supported"));
        }
        srv.store.check_writable("create a model in").map_err(|e| ApiError::bad(format!("{e:#}")))?;
        let mut statuses = Vec::new();
        let mut layers: Vec<Layer> = Vec::new();
        let mut config = registry::ImageConfig::default();
        if let Some(from) = req.get("from").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            let src = ModelName::parse(from).map_err(|e| ApiError::bad(e.to_string()))?;
            let base = srv.store.get(&src)?.ok_or_else(|| ApiError::not_found(format!("base model '{from}' not found")))?;
            config = base.config(&srv.store);
            layers = base.manifest.layers.clone();
            statuses.push("using existing layers".to_owned());
        }
        if let Some(files) = req.get("files").and_then(Value::as_object) {
            for (fname, digest) in files {
                let digest = digest.as_str().unwrap_or("");
                let path = srv.store.blob_path(digest)?.ok_or_else(|| ApiError::bad(format!("blob {digest} for {fname} not found")))?;
                if fname.ends_with(".gguf") {
                    let size = std::fs::metadata(&path).map_err(ApiError::internal)?.len();
                    let f = gguf::GgufFile::open(&path).map_err(|e| ApiError::bad(format!("{fname}: {e:#}")))?;
                    let read = ImageConfig::from_gguf(&f);
                    config = ImageConfig { model_format: read.model_format, model_family: read.model_family, model_type: read.model_type, file_type: read.file_type, ..config };
                    layers.retain(|l| !matches!(l.media_type.as_str(), MEDIA_MODEL | registry::MEDIA_MODEL_PART));
                    layers.insert(0, Layer { media_type: MEDIA_MODEL.into(), digest: digest.into(), size, name: None });
                    statuses.push("parsing GGUF".to_owned());
                }
            }
        }
        if !layers.iter().any(|l| l.media_type == MEDIA_MODEL) {
            return Err(ApiError::bad("neither 'from' nor a GGUF in 'files' was given"));
        }
        let mut put = |media: &str, data: Vec<u8>, replace: bool| -> Result<(), ApiError> {
            let digest = digest_bytes(&data);
            srv.store.write_blob(&digest, data.as_slice())?;
            if replace {
                layers.retain(|l| l.media_type != media);
            }
            layers.push(Layer { media_type: media.into(), digest, size: data.len() as u64, name: None });
            Ok(())
        };
        if let Some(t) = req.get("template").and_then(Value::as_str) {
            put(MEDIA_TEMPLATE, t.as_bytes().to_vec(), true)?;
        }
        if let Some(s) = req.get("system").and_then(Value::as_str) {
            put(MEDIA_SYSTEM, s.as_bytes().to_vec(), true)?;
        }
        if let Some(p) = req.get("parameters").and_then(Value::as_object) {
            put(MEDIA_PARAMS, serde_json::to_vec(p).unwrap(), true)?;
        }
        if let Some(m) = req.get("messages").and_then(Value::as_array) {
            put(MEDIA_MESSAGES, serde_json::to_vec(m).unwrap(), true)?;
        }
        match req.get("license") {
            Some(Value::String(s)) => put(MEDIA_LICENSE, s.as_bytes().to_vec(), true)?,
            Some(Value::Array(a)) => {
                for s in a.iter().filter_map(Value::as_str) {
                    put(MEDIA_LICENSE, s.as_bytes().to_vec(), false)?;
                }
            }
            _ => {}
        }
        let cfg_bytes = serde_json::to_vec(&config).unwrap();
        let cfg_digest = digest_bytes(&cfg_bytes);
        srv.store.write_blob(&cfg_digest, cfg_bytes.as_slice())?;
        let manifest = Manifest {
            schema_version: 2,
            media_type: registry::MEDIA_MANIFEST.into(),
            config: Layer { media_type: registry::MEDIA_CONFIG.into(), digest: cfg_digest, size: cfg_bytes.len() as u64, name: None },
            layers,
        };
        statuses.push("writing manifest".to_owned());
        srv.store.write_manifest(&name, &manifest)?;
        statuses.push("success".to_owned());
        Ok(statuses)
    })();
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(true);
    match result {
        Err(e) => reply.error(&e),
        Ok(statuses) if stream => {
            reply.start_ndjson()?;
            for s in statuses {
                reply.line(&json!({ "status": s }))?;
            }
            reply.end()
        }
        Ok(_) => reply.json(200, &json!({ "status": "success" })),
    }
}

/// Parses the fields shared by /api/generate and /api/chat.
fn gen_request(req: &Value, input: Input) -> Result<GenRequest, ApiError> {
    // /api/generate's images; chat messages carry their own.
    let images = match req.get("images") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => {
            a.iter().map(|i| i.as_str().map(str::to_owned).ok_or_else(|| ApiError::bad("images must be base64 strings"))).collect::<Result<_, _>>()?
        }
        Some(_) => return Err(ApiError::bad("images must be an array")),
    };
    Ok(GenRequest {
        model: model_field(req)?,
        input,
        options: req.get("options").cloned().unwrap_or(Value::Null),
        format: req.get("format").cloned().filter(|f| !f.is_null() && f != ""),
        think: engine::prompt::Think::from_json(req.get("think")),
        keep_alive: req.get("keep_alive").and_then(parse_keep_alive),
        images,
    })
}

pub fn messages_from(v: &Value) -> Result<Vec<Message>, ApiError> {
    let Some(arr) = v.as_array() else { return Ok(Vec::new()) };
    arr.iter().map(|m| serde_json::from_value::<Message>(m.clone()).map_err(|e| ApiError::bad(format!("invalid message: {e}")))).collect()
}

fn done_fields(v: &mut Value, d: &Done) {
    v["done"] = json!(true);
    v["done_reason"] = json!(d.reason);
    v["total_duration"] = json!(d.total.as_nanos() as u64);
    v["load_duration"] = json!(d.load.as_nanos() as u64);
    if d.reason != "load" && d.reason != "unload" {
        v["prompt_eval_count"] = json!(d.prompt_eval_count);
        v["prompt_eval_duration"] = json!(d.prompt_eval_duration.as_nanos() as u64);
        v["eval_count"] = json!(d.eval_count);
        v["eval_duration"] = json!(d.eval_duration.as_nanos() as u64);
    }
}

/// Runs a generation on its model's thread and relays its events to `on_event`.
pub fn run_gen(srv: &Server, req: GenRequest, mut on_event: impl FnMut(Event) -> bool) -> Result<(), ApiError> {
    let want = want(&srv.store, &srv.cfg, &req.model, &req.options)?;
    if req.unloads() {
        let t0 = std::time::Instant::now();
        srv.models.unload(&want.name);
        on_event(Event::Done(Done { reason: "unload".into(), total: t0.elapsed(), ..Default::default() }));
        return Ok(());
    }
    let (tx, rx) = mpsc::channel::<Result<Event, ApiError>>();
    srv.models.submit(
        want,
        Box::new(move |model| {
            let keep_alive = req.keep_alive;
            let r = model.and_then(|(m, load)| request::run(m.text()?, load, req, &mut |ev| tx.send(Ok(ev)).is_ok()));
            if let Err(e) = r {
                let _ = tx.send(Err(e));
            }
            keep_alive
        }),
    );
    for ev in rx {
        let ev = ev?;
        if !on_event(ev) {
            break;
        }
    }
    Ok(())
}

/// Whether `req` names an image generation model.
fn is_image_model(srv: &Server, req: &Value) -> bool {
    let Some(name) = req.get("model").and_then(Value::as_str).and_then(|m| ModelName::parse(m).ok()) else { return false };
    srv.store.get(&name).ok().flatten().is_some_and(|m| m.is_tensor_model())
}

pub fn generate(srv: &Server, req: &Value, reply: &mut Reply) -> std::io::Result<()> {
    if is_image_model(srv, req) {
        return crate::image::generate(srv, req, str_field(req, "prompt"), reply, false);
    }
    let input = Input::Prompt {
        prompt: str_field(req, "prompt"),
        suffix: str_field(req, "suffix"),
        system: req.get("system").and_then(Value::as_str).map(str::to_owned),
        template: req.get("template").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned),
        raw: req.get("raw").and_then(Value::as_bool).unwrap_or(false),
        context: req
            .get("context")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|t| t.as_u64().map(|t| t as u32)).collect())
            .unwrap_or_default(),
    };
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(true);
    stream_or_collect(srv, req, input, reply, stream, false)
}

pub fn chat(srv: &Server, req: &Value, reply: &mut Reply) -> std::io::Result<()> {
    let messages = match messages_from(req.get("messages").unwrap_or(&Value::Null)) {
        Ok(m) => m,
        Err(e) => return reply.error(&e),
    };
    if is_image_model(srv, req) {
        // The last user message is the prompt.
        let prompt = req["messages"]
            .as_array()
            .and_then(|m| m.iter().rev().find(|m| m["role"] == "user"))
            .and_then(|m| m["content"].as_str())
            .unwrap_or_default()
            .to_owned();
        return crate::image::generate(srv, req, prompt, reply, true);
    }
    let tools = req.get("tools").cloned().filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(true);
    stream_or_collect(srv, req, Input::Chat { messages, tools }, reply, stream, true)
}

fn stream_or_collect(srv: &Server, req: &Value, input: Input, reply: &mut Reply, stream: bool, chat: bool) -> std::io::Result<()> {
    let g = match gen_request(req, input) {
        Ok(g) => g,
        Err(e) => return reply.error(&e),
    };
    let model = g.model.clone();
    let base = |model: &str| json!({ "model": model, "created_at": now_rfc3339() });
    let delta = |content: &str, thinking: &str, calls: Option<&Vec<engine::chat::ToolCall>>| -> Value {
        let mut v = base(&model);
        if chat {
            let mut msg = json!({ "role": "assistant", "content": content });
            if !thinking.is_empty() {
                msg["thinking"] = json!(thinking);
            }
            if let Some(c) = calls {
                msg["tool_calls"] = json!(c);
            }
            v["message"] = msg;
        } else {
            v["response"] = json!(content);
            if !thinking.is_empty() {
                v["thinking"] = json!(thinking);
            }
        }
        v["done"] = json!(false);
        v
    };

    if stream {
        let mut started = false;
        let mut io_err = None;
        let r = run_gen(srv, g, |ev| {
            if !started {
                if let Err(e) = reply.start_ndjson() {
                    io_err = Some(e);
                    return false;
                }
                started = true;
            }
            let line = match &ev {
                Event::Delta { content, thinking } => delta(content, thinking, None),
                Event::ToolCalls(calls) => delta("", "", Some(calls)),
                Event::Done(d) => {
                    let mut v = delta("", "", None);
                    done_fields(&mut v, d);
                    if !chat && d.reason != "load" && d.reason != "unload" {
                        v["context"] = json!(d.context);
                    }
                    v
                }
            };
            match reply.line(&line) {
                Ok(()) => true,
                Err(e) => {
                    io_err = Some(e);
                    false
                }
            }
        });
        if let Some(e) = io_err {
            return Err(e);
        }
        match r {
            Err(e) if !started => reply.error(&e),
            Err(e) => {
                reply.line(&json!({ "error": e.msg }))?;
                reply.end()
            }
            Ok(()) if started => reply.end(),
            Ok(()) => reply.error(&ApiError::internal("generation produced no output")),
        }
    } else {
        let mut content = String::new();
        let mut thinking = String::new();
        let mut calls = Vec::new();
        let mut done = None;
        let r = run_gen(srv, g, |ev| {
            match ev {
                Event::Delta { content: c, thinking: t } => {
                    content.push_str(&c);
                    thinking.push_str(&t);
                }
                Event::ToolCalls(c) => calls.extend(c),
                Event::Done(d) => done = Some(d),
            }
            true
        });
        if let Err(e) = r {
            return reply.error(&e);
        }
        let d = done.unwrap_or_default();
        let mut v = delta(&content, &thinking, (!calls.is_empty()).then_some(&calls));
        done_fields(&mut v, &d);
        if !chat && d.reason != "load" && d.reason != "unload" {
            v["context"] = json!(d.context);
        }
        reply.json(200, &v)
    }
}

fn inputs_from(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect(),
        _ => Vec::new(),
    }
}

pub fn embed(srv: &Server, req: &Value, legacy: bool) -> Result<Value, ApiError> {
    let model = model_field(req)?;
    let inputs = if legacy { inputs_from(req.get("prompt")) } else { inputs_from(req.get("input")) };
    let options = req.get("options").cloned().unwrap_or(Value::Null);
    let truncate = req.get("truncate").and_then(Value::as_bool).unwrap_or(true);
    let keep_alive = req.get("keep_alive").and_then(parse_keep_alive);
    let dims = req.get("dimensions").and_then(Value::as_u64).map(|d| d as usize);
    let t0 = std::time::Instant::now();
    let want = want(&srv.store, &srv.cfg, &model, &options)?;
    let (tx, rx) = mpsc::channel();
    // Like Ollama: an empty input just loads the model.
    let empty = inputs.is_empty();
    srv.models.submit(
        want,
        Box::new(move |model| {
            let r = model.and_then(|(m, load)| request::embed(m.text()?, &inputs, truncate).map(|(vecs, tokens)| (vecs, tokens, load)));
            let _ = tx.send(r);
            keep_alive
        }),
    );
    let (mut vecs, tokens, load) = rx.recv().map_err(ApiError::internal)??;
    if empty {
        return Ok(if legacy {
            json!({ "embedding": [] })
        } else {
            json!({ "model": model, "embeddings": [], "load_duration": load.as_nanos() as u64, "total_duration": t0.elapsed().as_nanos() as u64 })
        });
    }
    if legacy {
        return Ok(json!({ "embedding": vecs.pop().unwrap_or_default() }));
    }
    for v in &mut vecs {
        if let Some(d) = dims {
            v.truncate(d);
        }
        request::normalize(v);
    }
    Ok(json!({
        "model": model,
        "embeddings": vecs,
        "total_duration": t0.elapsed().as_nanos() as u64,
        "load_duration": load.as_nanos() as u64,
        "prompt_eval_count": tokens,
    }))
}

pub fn ps(srv: &Server) -> Value {
    json!({ "models": srv.models.running() })
}
