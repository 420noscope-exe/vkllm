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

/// Picks the request's image and marks its place in the prompt, as Ollama
/// does for Llama 3.2 Vision: the image of the latest message that has one
/// (or `/api/generate`'s `images`), with `<|image|>` put before that
/// message's text unless the text has it already. Images of earlier
/// messages are dropped: the model sees one image per conversation.
/// Returns the image's bytes.
fn place_image(input: &mut Input, images: &[String]) -> Result<Option<Vec<u8>>, ApiError> {
    let (list, text) = match input {
        Input::Chat { messages, .. } => match messages.iter_mut().rev().find(|m| !m.images.is_empty()) {
            Some(m) => (m.images.clone(), &mut m.content),
            None => return Ok(None),
        },
        Input::Prompt { prompt, .. } if !images.is_empty() => (images.to_vec(), prompt),
        Input::Prompt { .. } => return Ok(None),
    };
    if list.len() > 1 {
        return Err(ApiError::bad("only one image per message is supported"));
    }
    let bytes = crate::util::decode_base64(&list[0]).ok_or_else(|| ApiError::bad("invalid image: expected base64 data"))?;
    if !text.contains(IMAGE_TAG) {
        text.insert_str(0, IMAGE_TAG);
    }
    Ok(Some(bytes))
}

/// The request's images for models that place them with `[img-N]` tags
/// (Qwen 3.5/3.6), in the order the tags number them, as Ollama sends them:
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
            // Qwen 3.5/3.6: any number of images, placed by `[img-N]` tags.
            let images = tagged_images(&req.input, &req.images)?;
            l.model.set_images(&images.iter().map(Vec::as_slice).collect::<Vec<_>>()).map_err(bad)?;
        } else {
            let image = place_image(&mut req.input, &req.images)?;
            if image.is_some() && !l.model.supports_images() {
                return Err(ApiError::bad(format!("{} does not support images", req.model)));
            }
            l.model.set_image(image.as_deref()).map_err(bad)?;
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
        let mut parser = OutputParser::with_format(
            output,
            caps_think && think.as_ref() != Some(&Think::Off) && !raw,
            text.trim_end().ends_with("<think>"),
            has_tools,
        );
        let mut alive = true;
        let g = generate(&mut l.model, &tokens, &params, &mut |s| {
            let (thinking, content) = parser.push(s);
            if !thinking.is_empty() || !content.is_empty() {
                alive = send(Event::Delta { content, thinking });
            }
            alive
        })?;
        if !alive {
            eprintln!("{}: client stopped reading after {} tokens; generation cancelled", req.model, g.stats.gen_tokens);
            return Ok(());
        }
        eprintln!(
            "{}: {} prompt tokens ({} cached), {} generated, stopped by {:?}",
            req.model, g.stats.prompt_tokens, g.stats.prompt_cached, g.stats.gen_tokens, g.reason
        );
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
    fn image_goes_with_the_latest_message_that_has_one() {
        let messages = vec![
            with_images("user", "first", &["Zm9v"]),
            Message::new("assistant", "ok"),
            with_images("user", "second", &["YmFy"]),
            Message::new("assistant", "ok"),
            Message::new("user", "third"),
        ];
        let mut input = Input::Chat { messages, tools: None };
        assert_eq!(place_image(&mut input, &[]).unwrap().as_deref(), Some(&b"bar"[..]));
        let Input::Chat { messages, .. } = &input else { unreachable!() };
        let texts: Vec<&str> = messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(texts, ["first", "ok", "<|image|>second", "ok", "third"]);
        // Placing it again (a retried request) keeps one tag.
        assert!(place_image(&mut input, &[]).unwrap().is_some());
        let Input::Chat { messages, .. } = &input else { unreachable!() };
        assert_eq!(messages[2].content, "<|image|>second");

        let mut none = Input::Chat { messages: vec![Message::new("user", "hi")], tools: None };
        assert!(place_image(&mut none, &[]).unwrap().is_none());
        let mut two = Input::Chat { messages: vec![with_images("user", "hi", &["Zm9v", "YmFy"])], tools: None };
        assert!(place_image(&mut two, &[]).is_err());
        let mut bad = Input::Chat { messages: vec![with_images("user", "hi", &["not base64!"])], tools: None };
        assert!(place_image(&mut bad, &[]).is_err());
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
        assert_eq!(place_image(&mut p, &["data:image/png;base64,Zm9v".into()]).unwrap().as_deref(), Some(&b"foo"[..]));
        assert!(matches!(&p, Input::Prompt { prompt, .. } if prompt == "<|image|>What is this?"));
        let mut tagged = prompt("Look: <|image|> what is it?");
        place_image(&mut tagged, &["Zm9v".into()]).unwrap();
        assert!(matches!(&tagged, Input::Prompt { prompt, .. } if prompt == "Look: <|image|> what is it?"));
        let mut plain = prompt("hi");
        assert!(place_image(&mut plain, &[]).unwrap().is_none());
        assert!(matches!(&plain, Input::Prompt { prompt, .. } if prompt == "hi"));
    }
}
