//! OpenAI-compatible routes (`/v1/*`), mapped onto the same engine.

use engine::chat::{Message, ToolCall, ToolCallFunction};
use serde_json::{Map, Value, json};

use crate::request::{Event, GenRequest, Input};
use crate::manager::ApiError;
use crate::ollama::run_gen;
use crate::util::{parse_keep_alive, short_id, unix_now};
use crate::{Reply, Server};

pub fn error_body(e: &ApiError) -> Value {
    let kind = if e.status < 500 { "invalid_request_error" } else { "api_error" };
    json!({ "error": { "message": e.msg, "type": kind, "param": null, "code": if e.status == 404 { json!("model_not_found") } else { Value::Null } } })
}

fn oerr(reply: &mut Reply, e: &ApiError) -> std::io::Result<()> {
    reply.json(e.status, &error_body(e))
}

/// A message's text and images. Images come as `image_url` parts
/// (`{"url": ...}` or the URL itself) or `input_image` parts, and must be
/// `data:` URLs: remote images are not fetched. Sound files come as
/// `input_audio` parts (`{"data": <base64>, "format": ...}`) and join the
/// images, as Ollama does (models with an audio encoder tell them apart).
fn content_parts(c: &Value) -> Result<(String, Vec<String>), ApiError> {
    match c {
        Value::String(s) => Ok((s.clone(), Vec::new())),
        Value::Array(parts) => {
            let mut text = String::new();
            let mut images = Vec::new();
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") | Some("input_text") => text.push_str(p.get("text").and_then(Value::as_str).unwrap_or("")),
                    Some("image_url") | Some("input_image") => {
                        let u = p.get("image_url").map(|u| u.get("url").unwrap_or(u)).and_then(Value::as_str).unwrap_or("");
                        if !u.starts_with("data:") {
                            return Err(ApiError::bad("images must be given as base64 data: URLs"));
                        }
                        images.push(u.to_owned());
                    }
                    Some("input_audio") => {
                        let d = p.get("input_audio").and_then(|a| a.get("data")).and_then(Value::as_str);
                        images.push(d.ok_or_else(|| ApiError::bad("invalid input_audio format: missing data"))?.to_owned());
                    }
                    _ => {}
                }
            }
            Ok((text, images))
        }
        _ => Ok((String::new(), Vec::new())),
    }
}

fn messages(v: &Value) -> Result<Vec<Message>, ApiError> {
    let arr = v.as_array().ok_or_else(|| ApiError::bad("messages must be an array"))?;
    let mut out = Vec::new();
    for m in arr {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let (content, images) = content_parts(m.get("content").unwrap_or(&Value::Null))?;
        let mut msg = Message::new(if role == "developer" { "system" } else { role }, &content);
        msg.images = images;
        if let Some(r) = m.get("reasoning").or_else(|| m.get("reasoning_content")).and_then(Value::as_str) {
            msg.thinking = Some(r.to_owned());
        }
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
            for c in calls {
                let f = c.get("function").unwrap_or(c);
                let args = match f.get("arguments") {
                    Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::String(s.clone())),
                    Some(v) => v.clone(),
                    None => json!({}),
                };
                msg.tool_calls.push(ToolCall {
                    function: ToolCallFunction { name: f.get("name").and_then(Value::as_str).unwrap_or("").into(), arguments: args },
                });
            }
        }
        if let Some(n) = m.get("name").and_then(Value::as_str) {
            msg.tool_name = Some(n.into());
        }
        out.push(msg);
    }
    Ok(out)
}

/// OpenAI sampling fields → Ollama options.
fn options(req: &Value) -> Value {
    let mut o = Map::new();
    for (from, to) in [
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("seed", "seed"),
        ("frequency_penalty", "frequency_penalty"),
        ("presence_penalty", "presence_penalty"),
        ("max_tokens", "num_predict"),
        ("max_completion_tokens", "num_predict"),
        ("top_k", "top_k"),
        ("min_p", "min_p"),
        ("repeat_penalty", "repeat_penalty"),
    ] {
        if let Some(v) = req.get(from).filter(|v| !v.is_null()) {
            o.insert(to.into(), v.clone());
        }
    }
    if let Some(s) = req.get("stop").filter(|v| !v.is_null()) {
        o.insert("stop".into(), s.clone());
    }
    if let Some(extra) = req.get("options").and_then(Value::as_object) {
        for (k, v) in extra {
            o.insert(k.clone(), v.clone());
        }
    }
    Value::Object(o)
}

fn format(req: &Value) -> Option<Value> {
    let rf = req.get("response_format")?;
    match rf.get("type").and_then(Value::as_str)? {
        "json_object" => Some(json!("json")),
        "json_schema" => Some(rf.pointer("/json_schema/schema").cloned().unwrap_or(json!("json"))),
        _ => None,
    }
}

fn think(req: &Value) -> Option<engine::prompt::Think> {
    let effort = req.get("reasoning_effort").or_else(|| req.pointer("/reasoning/effort"))?;
    engine::prompt::Think::from_json(Some(effort))
}

fn tool_calls_json(calls: &[ToolCall], with_index: bool) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut v = json!({
                    "id": format!("call_{}", &short_id()[..8]),
                    "type": "function",
                    "function": { "name": c.function.name, "arguments": c.function.arguments.to_string() },
                });
                if with_index {
                    v["index"] = json!(i);
                }
                v
            })
            .collect(),
    )
}

pub fn chat_completions(srv: &Server, req: &Value, reply: &mut Reply) -> std::io::Result<()> {
    let model = req.get("model").and_then(Value::as_str).unwrap_or("").to_owned();
    if model.is_empty() {
        return oerr(reply, &ApiError::bad("model is required"));
    }
    let msgs = match messages(req.get("messages").unwrap_or(&Value::Null)) {
        Ok(m) => m,
        Err(e) => return oerr(reply, &e),
    };
    let tools = req.get("tools").cloned().filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    let g = GenRequest {
        model: model.clone(),
        input: Input::Chat { messages: msgs, tools },
        options: options(req),
        format: format(req),
        think: think(req),
        keep_alive: req.get("keep_alive").and_then(parse_keep_alive),
        images: Vec::new(),
    };
    let id = format!("chatcmpl-{}", &short_id()[..12]);
    let created = unix_now();
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let usage_chunk = req.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);

    if stream {
        let chunk = |delta: Value, finish: Value| {
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "system_fingerprint": "fp_vkllm",
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
            })
        };
        let mut started = false;
        let mut io_err = None;
        let mut had_calls = false;
        let r = run_gen(srv, g, |ev| {
            if !started {
                if let Err(e) = reply.start_sse() {
                    io_err = Some(e);
                    return false;
                }
                started = true;
                if let Err(e) = reply.sse(&chunk(json!({ "role": "assistant", "content": "" }), Value::Null)) {
                    io_err = Some(e);
                    return false;
                }
            }
            let out = match &ev {
                Event::Delta { content, thinking } => {
                    let mut d = json!({ "role": "assistant", "content": content });
                    if !thinking.is_empty() {
                        d["reasoning"] = json!(thinking);
                    }
                    reply.sse(&chunk(d, Value::Null))
                }
                Event::ToolCalls(calls) => {
                    had_calls = true;
                    reply.sse(&chunk(json!({ "role": "assistant", "tool_calls": tool_calls_json(calls, true) }), Value::Null))
                }
                Event::Done(d) => {
                    let finish = if had_calls { "tool_calls" } else if d.reason == "length" { "length" } else { "stop" };
                    reply.sse(&chunk(json!({}), json!(finish))).and_then(|_| {
                        if usage_chunk {
                            reply.sse(&json!({
                                "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                                "system_fingerprint": "fp_vkllm", "choices": [],
                                "usage": usage(d),
                            }))
                        } else {
                            Ok(())
                        }
                    })
                }
            };
            match out {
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
        return match r {
            Err(e) if !started => oerr(reply, &e),
            Err(e) => {
                reply.sse(&error_body(&e))?;
                reply.sse_done()
            }
            Ok(()) => reply.sse_done(),
        };
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let mut done = None;
    if let Err(e) = run_gen(srv, g, |ev| {
        match ev {
            Event::Delta { content: c, thinking } => {
                content.push_str(&c);
                reasoning.push_str(&thinking);
            }
            Event::ToolCalls(c) => calls.extend(c),
            Event::Done(d) => done = Some(d),
        }
        true
    }) {
        return oerr(reply, &e);
    }
    let d = done.unwrap_or_default();
    let mut message = json!({ "role": "assistant", "content": content });
    if !reasoning.is_empty() {
        message["reasoning"] = json!(reasoning);
    }
    let finish = if !calls.is_empty() {
        message["tool_calls"] = tool_calls_json(&calls, false);
        "tool_calls"
    } else if d.reason == "length" {
        "length"
    } else {
        "stop"
    };
    reply.json(200, &json!({
        "id": id, "object": "chat.completion", "created": created, "model": model,
        "system_fingerprint": "fp_vkllm",
        "choices": [{ "index": 0, "message": message, "finish_reason": finish }],
        "usage": usage(&d),
    }))
}

fn usage(d: &crate::request::Done) -> Value {
    json!({ "prompt_tokens": d.prompt_eval_count, "completion_tokens": d.eval_count, "total_tokens": d.prompt_eval_count + d.eval_count })
}

pub fn completions(srv: &Server, req: &Value, reply: &mut Reply) -> std::io::Result<()> {
    let model = req.get("model").and_then(Value::as_str).unwrap_or("").to_owned();
    if model.is_empty() {
        return oerr(reply, &ApiError::bad("model is required"));
    }
    let prompt = match req.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.len() == 1 => a[0].as_str().unwrap_or("").to_owned(),
        Some(Value::Array(_)) => return oerr(reply, &ApiError::bad("only one prompt is supported")),
        _ => String::new(),
    };
    let g = GenRequest {
        model: model.clone(),
        input: Input::Prompt {
            prompt,
            suffix: req.get("suffix").and_then(Value::as_str).unwrap_or("").to_owned(),
            system: None,
            template: None,
            raw: true,
            context: Vec::new(),
        },
        options: options(req),
        format: None,
        think: None,
        keep_alive: req.get("keep_alive").and_then(parse_keep_alive),
        images: Vec::new(),
    };
    let id = format!("cmpl-{}", &short_id()[..12]);
    let created = unix_now();
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let usage_chunk = req.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);
    let chunk = |text: &str, finish: Value| {
        json!({
            "id": id, "object": "text_completion", "created": created, "model": model, "system_fingerprint": "fp_vkllm",
            "choices": [{ "text": text, "index": 0, "logprobs": null, "finish_reason": finish }],
        })
    };
    if stream {
        let mut started = false;
        let mut io_err = None;
        let r = run_gen(srv, g, |ev| {
            if !started {
                if let Err(e) = reply.start_sse() {
                    io_err = Some(e);
                    return false;
                }
                started = true;
            }
            let out = match &ev {
                Event::Delta { content, .. } => reply.sse(&chunk(content, Value::Null)),
                Event::ToolCalls(_) => Ok(()),
                Event::Done(d) => {
                    let finish = if d.reason == "length" { "length" } else { "stop" };
                    let mut c = chunk("", json!(finish));
                    if usage_chunk {
                        c["usage"] = usage(d);
                    }
                    reply.sse(&c)
                }
            };
            match out {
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
        return match r {
            Err(e) if !started => oerr(reply, &e),
            Err(e) => {
                reply.sse(&error_body(&e))?;
                reply.sse_done()
            }
            Ok(()) => reply.sse_done(),
        };
    }
    let mut text = String::new();
    let mut done = None;
    if let Err(e) = run_gen(srv, g, |ev| {
        match ev {
            Event::Delta { content, .. } => text.push_str(&content),
            Event::Done(d) => done = Some(d),
            Event::ToolCalls(_) => {}
        }
        true
    }) {
        return oerr(reply, &e);
    }
    let d = done.unwrap_or_default();
    let mut v = chunk(&text, json!(if d.reason == "length" { "length" } else { "stop" }));
    v["usage"] = usage(&d);
    reply.json(200, &v)
}

pub fn models(srv: &Server) -> Result<Value, ApiError> {
    let data: Vec<Value> = srv
        .store
        .list()?
        .iter()
        .map(|m| {
            let created = m.modified.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
            json!({ "id": m.name.display(), "object": "model", "created": created, "owned_by": m.name.namespace })
        })
        .collect();
    Ok(json!({ "object": "list", "data": data }))
}

pub fn model(srv: &Server, id: &str) -> Result<Value, ApiError> {
    let name = registry::ModelName::parse(id).map_err(|e| ApiError::bad(e.to_string()))?;
    let m = srv.store.get(&name)?.ok_or_else(|| ApiError::not_found(format!("model \"{id}\" not found")))?;
    let created = m.modified.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    Ok(json!({ "id": m.name.display(), "object": "model", "created": created, "owned_by": m.name.namespace }))
}

pub fn embeddings(srv: &Server, req: &Value, reply: &mut Reply) -> std::io::Result<()> {
    let model = req.get("model").and_then(Value::as_str).unwrap_or("");
    let input = match req.get("input") {
        Some(Value::String(s)) => json!([s]),
        Some(Value::Array(a)) if a.iter().all(Value::is_string) => Value::Array(a.clone()),
        Some(Value::Array(_)) => return oerr(reply, &ApiError::bad("token-array inputs are not supported; send strings")),
        _ => return oerr(reply, &ApiError::bad("input is required")),
    };
    let mut body = json!({ "model": model, "input": input });
    if let Some(d) = req.get("dimensions") {
        body["dimensions"] = d.clone();
    }
    match crate::ollama::embed(srv, &body, false) {
        Err(e) => oerr(reply, &e),
        Ok(v) => {
            let data: Vec<Value> = v["embeddings"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .enumerate()
                .map(|(i, e)| json!({ "object": "embedding", "embedding": e, "index": i }))
                .collect();
            let n = v["prompt_eval_count"].as_u64().unwrap_or(0);
            reply.json(200, &json!({ "object": "list", "data": data, "model": model, "usage": { "prompt_tokens": n, "total_tokens": n } }))
        }
    }
}
