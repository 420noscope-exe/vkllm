//! Running one generation request (shared by the Ollama and OpenAI routes).

use std::time::{Duration, Instant};

use engine::chat::{Message, ToolCall};
use engine::generate::{DoneReason, apply_options, generate};
use engine::output::OutputParser;
use engine::prompt::Think;
use serde_json::Value;

use crate::manager::{ApiError, Loaded, Manager, fim_tokens};
use crate::util::KeepAlive;

pub enum Input {
    Chat { messages: Vec<Message>, tools: Option<Value> },
    Prompt { prompt: String, suffix: String, system: Option<String>, template: Option<String>, raw: bool, context: Vec<u32> },
}

pub struct GenRequest {
    pub model: String,
    pub input: Input,
    pub options: Value,
    pub format: Option<Value>,
    pub think: Option<Think>,
    pub keep_alive: Option<KeepAlive>,
    /// Base64 images given beside a prompt (`/api/generate`); chat messages
    /// carry their own.
    pub images: Vec<String>,
}

pub enum Event {
    Delta { content: String, thinking: String },
    ToolCalls(Vec<ToolCall>),
    Done(Done),
}

#[derive(Debug, Clone, Default)]
pub struct Done {
    pub reason: String,
    pub context: Vec<u32>,
    pub total: Duration,
    pub load: Duration,
    pub prompt_eval_count: usize,
    pub prompt_eval_duration: Duration,
    pub eval_count: usize,
    pub eval_duration: Duration,
}

fn bad(e: anyhow::Error) -> ApiError {
    ApiError::bad(format!("{e:#}"))
}

/// Marks where an image goes in prompts for Llama 3.2 Vision.
const IMAGE_TAG: &str = "<|image|>";

/// Marks where the request's images go in the prompt for Llama 3.2
/// Vision, as Ollama does: every message's images (or `/api/generate`'s
/// `images`), with one `<|image|>` per image put before that message's text
/// unless the text has as many already. Returns the images' bytes in the
/// order of their tags (the text from each tag to the next sees its image;
/// tags in a row see all of theirs).
fn place_images(input: &mut Input, images: &[String]) -> Result<Vec<Vec<u8>>, ApiError> {
    let mut out = Vec::new();
    let mut place = |list: &[String], text: &mut String| -> Result<(), ApiError> {
        let have = text.matches(IMAGE_TAG).count();
        if have < list.len() {
            text.insert_str(0, &IMAGE_TAG.repeat(list.len() - have));
        }
        for b in list {
            out.push(crate::util::decode_base64(b).ok_or_else(|| ApiError::bad("invalid image: expected base64 data"))?);
        }
        Ok(())
    };
    match input {
        Input::Chat { messages, .. } => {
            for m in messages.iter_mut().filter(|m| !m.images.is_empty()) {
                place(&m.images, &mut m.content)?;
            }
        }
        Input::Prompt { prompt, .. } => place(images, prompt)?,
    }
    Ok(out)
}

/// The request's images for models that place them with `[img-N]` tags
/// (those with a projector: Qwen, Gemma, LLaVA, Inkling 2), in the order the tags number them, as Ollama sends them:
/// every message's images in turn (`/api/chat`), or `/api/generate`'s.
fn tagged_images(input: &Input, images: &[String]) -> Result<Vec<Vec<u8>>, ApiError> {
    let list: Vec<&String> = match input {
        Input::Chat { messages, .. } => messages.iter().flat_map(|m| &m.images).collect(),
        Input::Prompt { .. } => images.iter().collect(),
    };
    list.into_iter()
        .map(|b| crate::util::decode_base64(b).ok_or_else(|| ApiError::bad("invalid image: expected base64 data")))
        .collect()
}

/// Builds prompt text for the request. Returns (text, extra leading tokens).
/// `images` are `/api/generate`'s (base64), for templates that place them.
fn build_prompt(l: &Loaded, input: &Input, think: Option<&Think>, images: &[String]) -> Result<(String, Vec<u32>), ApiError> {
    match input {
        Input::Chat { messages, tools } => {
            let mut msgs = messages.clone();
            if !msgs.iter().any(|m| m.role == "system")
                && let Some(s) = &l.system
            {
                msgs.insert(0, Message::new("system", s));
            }
            Ok((l.format.chat(&msgs, tools.as_ref(), think).map_err(bad)?, Vec::new()))
        }
        Input::Prompt { prompt, suffix, system, template, raw, context } => {
            if *raw {
                return Ok((prompt.clone(), context.clone()));
            }
            let system = system.clone().or_else(|| l.system.clone()).unwrap_or_default();
            if let Some(t) = template {
                let f = engine::prompt::PromptFormat::new(Some(t), None, "", "").map_err(bad)?;
                return Ok((f.generate(&system, prompt, suffix, think, images).map_err(bad)?, context.clone()));
            }
            if !suffix.is_empty() && !l.format.supports_suffix() {
                // No template support: use the vocabulary's fill-in-the-middle tokens.
                let Some((p, s, m)) = fim_tokens(&l.model.tokenizer) else {
                    return Err(ApiError::bad(format!("{} does not support insert", l.name.display())));
                };
                return Ok((format!("{p}{prompt}{s}{suffix}{m}"), context.clone()));
            }
            Ok((l.format.generate(&system, prompt, suffix, think, images).map_err(bad)?, context.clone()))
        }
    }
}

/// Runs the request, reporting progress through `send` (which returns false
/// once the client has gone away, cancelling generation).
pub fn run(mgr: &mut Manager, mut req: GenRequest, send: &mut dyn FnMut(Event) -> bool) -> Result<(), ApiError> {
    let t0 = Instant::now();
    let empty = match &req.input {
        Input::Chat { messages, .. } => messages.is_empty(),
        Input::Prompt { prompt, suffix, .. } => prompt.is_empty() && suffix.is_empty(),
    };
    // An empty request only loads (or, with keep_alive 0, unloads) the model.
    if empty && req.keep_alive == Some(KeepAlive::For(Duration::ZERO)) {
        mgr.resolve(&req.model)?;
        if mgr.loaded.as_ref().is_some_and(|l| l.name.display() == registry::ModelName::parse(&req.model).map(|n| n.display()).unwrap_or_default()) {
            mgr.unload();
        }
        send(Event::Done(Done { reason: "unload".into(), total: t0.elapsed(), ..Default::default() }));
        return Ok(());
    }
    let load = mgr.load(&req.model, &req.options)?;
    if empty {
        mgr.touch(req.keep_alive);
        send(Event::Done(Done { reason: "load".into(), load, total: t0.elapsed(), ..Default::default() }));
        return Ok(());
    }
    let result = (|| -> Result<(), ApiError> {
        let l = mgr.current();
        if l.model.image_tags() {
            // Models with a projector: any number of images, placed by `[img-N]` tags.
            let images = tagged_images(&req.input, &req.images)?;
            l.model.set_images(&images.iter().map(Vec::as_slice).collect::<Vec<_>>()).map_err(bad)?;
        } else {
            let images = place_images(&mut req.input, &req.images)?;
            if !images.is_empty() && !l.model.supports_images() {
                return Err(ApiError::bad(format!("{} does not support images", req.model)));
            }
            l.model.set_images(&images.iter().map(Vec::as_slice).collect::<Vec<_>>()).map_err(bad)?;
        }
        let caps_think = l.capabilities.contains(&"thinking");
        if req.think.as_ref().is_some_and(Think::enabled) && !caps_think {
            return Err(ApiError::bad(format!("\"{}\" does not support thinking", req.model)));
        }
        let think = if caps_think { req.think.clone() } else { None };
        let gen_images = if l.model.image_tags() { &req.images[..] } else { &[] };
        let (text, mut tokens) = build_prompt(l, &req.input, think.as_ref(), gen_images)?;
        let raw = matches!(req.input, Input::Prompt { raw: true, .. });
        let encoded = if tokens.is_empty() || l.model.image_tags() {
            engine::prompt::encode_prompt(&l.model, &text).map_err(bad)?
        } else {
            l.model.tokenizer.encode(&text, false, true)
        };
        tokens.extend(encoded);

        let mut params = l.defaults.clone();
        apply_options(&mut params, &req.options);
        params.json = matches!(&req.format, Some(Value::String(s)) if s == "json") || matches!(&req.format, Some(Value::Object(_)));

        let has_tools = matches!(&req.input, Input::Chat { tools: Some(Value::Array(a)), .. } if !a.is_empty());
        let output = if raw { engine::output::OutputFormat::Plain } else { l.output };
        params.special = output.needs_special();
        let tool_defs = match &req.input {
            Input::Chat { tools, .. } => tools.as_ref(),
            _ => None,
        };
        let mut parser = OutputParser::with_format(
            output,
            caps_think && think.as_ref() != Some(&Think::Off) && !raw,
            engine::output::OutputFormat::think_open(&text),
            has_tools,
        )
        .with_tool_schemas(tool_defs);
        let mut alive = true;
        let streamed = l.model.stream_stats();
        let g = generate(&mut l.model, &tokens, &params, &mut |s| {
            let (thinking, content) = parser.push(s);
            if !thinking.is_empty() || !content.is_empty() {
                alive = send(Event::Delta { content, thinking });
            }
            alive
        })?;
        if !alive {
            runlog::note!("{}: client stopped reading after {} tokens; generation cancelled", req.model, g.stats.gen_tokens);
            return Ok(());
        }
        runlog::note!(
            "{}: {} prompt tokens ({} cached), {} generated, stopped by {:?}",
            req.model, g.stats.prompt_tokens, g.stats.prompt_cached, g.stats.gen_tokens, g.reason
        );
        if let (Some(before), Some(now)) = (&streamed, &l.model.stream_stats()) {
            runlog::note!("{}: {}", req.model, now.since(before));
        }
        let (thinking, content, calls) = parser.finish();
        if (!thinking.is_empty() || !content.is_empty()) && !send(Event::Delta { content, thinking }) {
            return Ok(());
        }
        if !calls.is_empty() && !send(Event::ToolCalls(calls)) {
            return Ok(());
        }
        let s = &g.stats;
        send(Event::Done(Done {
            reason: match g.reason {
                DoneReason::Length => "length".into(),
                _ => "stop".into(),
            },
            context: g.context,
            total: t0.elapsed(),
            load,
            prompt_eval_count: s.prompt_tokens - s.prompt_cached,
            prompt_eval_duration: s.prompt_time,
            eval_count: s.gen_tokens,
            eval_duration: s.gen_time,
        }));
        Ok(())
    })();
    mgr.touch(req.keep_alive);
    result
}

/// Embeds each input (mean pooling). Returns (vectors, total tokens, load time).
pub fn embed(
    mgr: &mut Manager,
    model: &str,
    inputs: &[String],
    options: &Value,
    truncate: bool,
    keep_alive: Option<KeepAlive>,
) -> Result<(Vec<Vec<f32>>, usize, Duration), ApiError> {
    let load = mgr.load(model, options)?;
    let result = (|| {
        let l = mgr.current();
        runlog::record!("{}: embedding {} texts", l.name.display(), inputs.len());
        let mut out = Vec::with_capacity(inputs.len());
        let mut total = 0;
        for text in inputs {
            let mut tokens = engine::prompt::encode(&l.model, text);
            if tokens.len() > l.n_ctx {
                if !truncate {
                    return Err(ApiError::bad("input length exceeds the context length"));
                }
                tokens.truncate(l.n_ctx);
            }
            if tokens.is_empty() {
                return Err(ApiError::bad("empty input"));
            }
            total += tokens.len();
            out.push(l.model.embed(&tokens)?);
        }
        Ok((out, total, load))
    })();
    mgr.touch(keep_alive);
    result
}

pub fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_images(role: &str, text: &str, images: &[&str]) -> Message {
        let mut m = Message::new(role, text);
        m.images = images.iter().map(|s| s.to_string()).collect();
        m
    }

    #[test]
    fn every_message_gets_a_tag_per_image() {
        let messages = vec![
            with_images("user", "first", &["Zm9v"]),
            Message::new("assistant", "ok"),
            with_images("user", "second", &["YmFy", "YmF6"]),
            Message::new("assistant", "ok"),
            Message::new("user", "third"),
        ];
        let mut input = Input::Chat { messages, tools: None };
        let images = place_images(&mut input, &[]).unwrap();
        assert_eq!(images, [&b"foo"[..], b"bar", b"baz"]);
        let Input::Chat { messages, .. } = &input else { unreachable!() };
        let texts: Vec<&str> = messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(texts, ["<|image|>first", "ok", "<|image|><|image|>second", "ok", "third"]);
        // Placing them again (a retried request) keeps the tags.
        assert_eq!(place_images(&mut input, &[]).unwrap().len(), 3);
        let Input::Chat { messages, .. } = &input else { unreachable!() };
        assert_eq!(messages[2].content, "<|image|><|image|>second");
        // A message with one of its tags placed gets the other.
        let mut one = Input::Chat { messages: vec![with_images("user", "a <|image|> b", &["Zm9v", "YmFy"])], tools: None };
        place_images(&mut one, &[]).unwrap();
        let Input::Chat { messages, .. } = &one else { unreachable!() };
        assert_eq!(messages[0].content, "<|image|>a <|image|> b");

        let mut none = Input::Chat { messages: vec![Message::new("user", "hi")], tools: None };
        assert!(place_images(&mut none, &[]).unwrap().is_empty());
        let mut bad = Input::Chat { messages: vec![with_images("user", "hi", &["not base64!"])], tools: None };
        assert!(place_images(&mut bad, &[]).is_err());
    }

    #[test]
    fn generate_images_go_before_the_prompt() {
        let prompt = |text: &str| Input::Prompt {
            prompt: text.into(),
            suffix: String::new(),
            system: None,
            template: None,
            raw: false,
            context: Vec::new(),
        };
        let mut p = prompt("What is this?");
        assert_eq!(place_images(&mut p, &["data:image/png;base64,Zm9v".into()]).unwrap(), [b"foo"]);
        assert!(matches!(&p, Input::Prompt { prompt, .. } if prompt == "<|image|>What is this?"));
        let mut tagged = prompt("Look: <|image|> what is it?");
        place_images(&mut tagged, &["Zm9v".into()]).unwrap();
        assert!(matches!(&tagged, Input::Prompt { prompt, .. } if prompt == "Look: <|image|> what is it?"));
        let mut plain = prompt("hi");
        assert!(place_images(&mut plain, &[]).unwrap().is_empty());
        assert!(matches!(&plain, Input::Prompt { prompt, .. } if prompt == "hi"));
    }
}
