//! Ollama's built-in `inkling2` prompt renderer (Inkling 2; Ollama renders
//! it in code, `model/renderers/inkling2.go`, MIT licence), ported.
//!
//! Every message is a run of frames `{role}{content kind}{body}<|end_message|>`,
//! the role `<|message_user|>`, `<|message_system|>`, `<|message_model|>`
//! (assistant) or `<|message_tool|>{tool name}`, the kind `<|content_text|>`,
//! `<|content_thinking|>` (an assistant's reasoning, before its text) or
//! `<|content_image|>` (an image, whose body is its `[img-N]` tag, swapped
//! for the image by [`super::encode_prompt`]). Tools come first, as
//! `<|message_system|>tool_declare<|content_xml|>{specs}<|end_message|>`,
//! the specs (`description`, `name`, `parameters`, `type` of each) as
//! compact JSON with sorted keys. Before the first message that is not a
//! system message (or at the end, if there is none) comes
//! `<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>`:
//! `think` false or `none` → `0`, `minimal` 0.1, `low` 0.2, `medium` 0.7,
//! true, unset or `high` 0.9, `xhigh` and `max` 0.99 (another level is an
//! error). An assistant's tool calls follow its text as
//! `<|message_model|>{name}<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>`,
//! and every assistant message ends with `<|content_model_end_sampling|>`.
//! The prompt ends there: the model opens its own reply frames.
//!
//! A message's images go where their `[img-N]` tags are (N counting the
//! conversation's images): each tag missing from the text replaces the
//! first `[img]`, else goes before the text. Only user and tool messages
//! may hold images.
//!
//! Differences from Ollama: vkllm's messages carry no tool-call ids, so a
//! tool result without a name stays unnamed (Ollama looks the name up
//! from the call with the result's id), and argument values keep their
//! keys sorted at every level (Ollama sorts the top level only).

use anyhow::{Result, bail};
use serde_json::Value;

use super::Think;
use crate::chat::{Message, write_float, write_json_str};

/// What `/api/show`-style consumers and capability checks see as this
/// format's "template": a description that names its markers.
pub(super) fn source() -> String {
    "Ollama renderer inkling2 (built in): <|message_system|>tool_declare<|content_xml|>{tools}<|end_message|>\
<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>\
<|message_user|><|content_text|>{content}<|end_message|>… <|message_model|><|content_thinking|>…\
<|message_model|>{name}<|content_invoke_tool_json|>{call}<|end_message|><|content_model_end_sampling|>"
        .to_owned()
}

/// The thinking effort a `think` setting asks for (see the module docs).
pub(super) fn effort(think: Option<&Think>) -> Result<&'static str> {
    Ok(match think {
        None | Some(Think::On) => "0.9",
        Some(Think::Off) => "0",
        // Python's str.strip also removes the ASCII information separators.
        Some(Think::Level(l)) => match l.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)) {
            "none" | "false" => "0",
            "minimal" => "0.1",
            "low" => "0.2",
            "medium" => "0.7",
            "high" | "true" => "0.9",
            "xhigh" | "max" => "0.99",
            _ => bail!("Unknown reasoning_effort: {l}"),
        },
    })
}

/// Python's `json.dumps(v, ensure_ascii=False, separators=(",", ":"),
/// sort_keys=True)`.
pub(super) fn compact_json(v: &Value) -> String {
    let mut out = String::new();
    write_compact(v, &mut out);
    out
}

fn write_compact(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) if n.is_f64() => write_float(n.as_f64().unwrap_or(0.0), out),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_json_str(s, false, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_compact(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_str(k, false, out);
                out.push(':');
                write_compact(&m[k], out);
            }
            out.push('}');
        }
    }
}

/// The tool declaration's specs: each tool's `description`, `name`,
/// `parameters` (without an empty `type` or a null `properties`) and `type`.
fn tool_specs(tools: &[Value]) -> String {
    let specs: Vec<Value> = tools
        .iter()
        .map(|t| {
            let f = t.get("function").unwrap_or(t);
            let mut params = f.get("parameters").cloned().unwrap_or_else(|| Value::Object(Default::default()));
            if let Value::Object(p) = &mut params {
                if p.get("type").is_none_or(|t| t.as_str() == Some("") || t.is_null()) {
                    p.remove("type");
                }
                if p.get("properties").is_none_or(Value::is_null) {
                    p.remove("properties");
                }
            }
            let kind = t.get("type").and_then(Value::as_str).filter(|k| !k.is_empty()).unwrap_or("function");
            serde_json::json!({
                "description": f.get("description").and_then(Value::as_str).unwrap_or(""),
                "name": f.get("name").and_then(Value::as_str).unwrap_or(""),
                "parameters": params,
                "type": kind,
            })
        })
        .collect();
    compact_json(&Value::Array(specs))
}

/// The positions of `[img-N]` tags in `s`: (start, end, N).
fn image_tags(s: &str) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(i) = s[from..].find("[img-") {
        let start = from + i;
        let digits = s[start + 5..].bytes().take_while(u8::is_ascii_digit).count();
        let end = start + 5 + digits;
        if digits > 0 && s.as_bytes().get(end) == Some(&b']') {
            if let Ok(n) = s[start + 5..end].parse() {
                out.push((start, end + 1, n));
            }
            from = end + 1;
        } else {
            from = start + 5;
        }
    }
    out
}

/// A message's content frames: its text, split around its images' tags.
fn write_content(out: &mut String, role: &str, m: &Message, offset: usize) -> Result<()> {
    let text = |out: &mut String, t: &str| {
        out.push_str(role);
        out.push_str("<|content_text|>");
        out.push_str(t);
        out.push_str("<|end_message|>");
    };
    if m.images.is_empty() {
        text(out, &m.content);
        return Ok(());
    }
    let mut content = m.content.clone();
    let mut prefix = String::new();
    for i in offset..offset + m.images.len() {
        let tag = format!("[img-{i}]");
        if !content.contains(&tag) {
            match content.find("[img]") {
                Some(at) => content.replace_range(at..at + "[img]".len(), &tag),
                None => prefix.push_str(&tag),
            }
        }
    }
    let content = prefix + &content;
    let mut previous = 0;
    for (start, end, n) in image_tags(&content) {
        if !(offset..offset + m.images.len()).contains(&n) {
            continue;
        }
        if m.role != "user" && m.role != "tool" {
            bail!("Image content is only supported for user and tool messages");
        }
        if start > previous {
            text(out, &content[previous..start]);
        }
        out.push_str(role);
        out.push_str("<|content_image|>");
        out.push_str(&content[start..end]);
        out.push_str("<|end_message|>");
        previous = end;
    }
    if previous < content.len() {
        text(out, &content[previous..]);
    }
    Ok(())
}

/// Renders `messages` (and `tools`, an array of OpenAI-style function tools)
/// up to where the model's reply starts (see the module docs).
pub(super) fn render(messages: &[Message], tools: Option<&Value>, think: Option<&Think>) -> Result<String> {
    let effort = effort(think)?;
    let mut out = String::new();
    if let Some(Value::Array(tools)) = tools
        && !tools.is_empty()
    {
        out.push_str("<|message_system|>tool_declare<|content_xml|>");
        out.push_str(&tool_specs(tools));
        out.push_str("<|end_message|>");
    }
    let write_effort = |out: &mut String| {
        out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        out.push_str(effort);
        out.push_str("<|end_message|>");
    };
    let mut effort_done = false;
    let mut offset = 0;
    for m in messages {
        let name = m.tool_name.as_deref().unwrap_or("");
        let role = match m.role.as_str() {
            "user" => "<|message_user|>".to_owned(),
            "assistant" => format!("<|message_model|>{name}"),
            "system" => "<|message_system|>".to_owned(),
            "tool" => format!("<|message_tool|>{name}"),
            r => bail!("Unknown message role: {r}"),
        };
        if !effort_done && m.role != "system" {
            write_effort(&mut out);
            effort_done = true;
        }
        let thinking = m.thinking.as_deref().unwrap_or("");
        let assistant = m.role == "assistant";
        if assistant && !thinking.is_empty() {
            out.push_str(&role);
            out.push_str("<|content_thinking|>");
            out.push_str(thinking);
            out.push_str("<|end_message|>");
        }
        if !m.images.is_empty() || !m.content.is_empty() || !(assistant && (!m.tool_calls.is_empty() || !thinking.is_empty())) {
            write_content(&mut out, &role, m, offset)?;
            offset += m.images.len();
        }
        if assistant {
            for c in &m.tool_calls {
                if !name.is_empty() && name != c.function.name {
                    bail!("assistant name {name} does not match its tool call {}", c.function.name);
                }
                let args = match &c.function.arguments {
                    Value::Object(_) => c.function.arguments.clone(),
                    // Arguments sent as a JSON string.
                    Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| Value::Object(Default::default())),
                    _ => Value::Object(Default::default()),
                };
                out.push_str("<|message_model|>");
                out.push_str(&c.function.name);
                out.push_str("<|content_invoke_tool_json|>{\"name\":");
                write_json_str(&c.function.name, false, &mut out);
                out.push_str(",\"args\":");
                out.push_str(&compact_json(&args));
                out.push_str("}<|end_message|>");
            }
            out.push_str("<|content_model_end_sampling|>");
        }
    }
    if !effort_done {
        write_effort(&mut out);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{ToolCall, ToolCallFunction};

    fn images(n: usize) -> Vec<String> {
        vec![String::new(); n]
    }

    #[test]
    fn effort_and_frames() {
        let msgs = [Message::new("system", "Be brief."), Message::new("user", "Hi")];
        assert_eq!(
            render(&msgs, None, None).unwrap(),
            "<|message_system|><|content_text|>Be brief.<|end_message|>\
<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
<|message_user|><|content_text|>Hi<|end_message|>"
        );
        let off = render(&msgs, None, Some(&Think::Off)).unwrap();
        assert!(off.contains("Thinking effort level: 0<|end_message|>"), "{off}");
        for (level, want) in [("none", "0"), ("minimal", "0.1"), ("low", "0.2"), ("medium", "0.7"), ("high", "0.9"), ("xhigh", "0.99"), ("max", "0.99")] {
            let out = render(&msgs, None, Some(&Think::Level(level.into()))).unwrap();
            assert!(out.contains(&format!("Thinking effort level: {want}<|end_message|>")), "{level}: {out}");
        }
        assert!(render(&msgs, None, Some(&Think::Level("huge".into()))).is_err());
        // Only system messages: the effort goes last.
        assert!(render(&msgs[..1], None, None).unwrap().ends_with("Thinking effort level: 0.9<|end_message|>"));
    }

    #[test]
    fn history_tools_and_results() {
        let mut a1 = Message::new("assistant", "Hello!");
        a1.thinking = Some("greet".into());
        let mut call = Message::new("assistant", "");
        call.tool_calls.push(ToolCall {
            function: ToolCallFunction { name: "weather".into(), arguments: serde_json::json!({"days": 2, "city": "Oslo", "unit": {"z": 1, "a": 0.5}}) },
        });
        let mut result = Message::new("tool", "{\"t\":3}");
        result.tool_name = Some("weather".into());
        let msgs = [Message::new("user", "Hi"), a1, Message::new("user", "Weather?"), call, result];
        let tools = serde_json::json!([{"type": "function", "function": {"name": "weather", "description": "Forecast",
            "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string", "description": "City \u{e9}"}}}}}]);
        assert_eq!(
            render(&msgs, Some(&tools), None).unwrap(),
            "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Forecast\",\"name\":\"weather\",\"parameters\":\
{\"properties\":{\"city\":{\"description\":\"City \u{e9}\",\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},\
\"type\":\"function\"}]<|end_message|>\
<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
<|message_user|><|content_text|>Hi<|end_message|>\
<|message_model|><|content_thinking|>greet<|end_message|><|message_model|><|content_text|>Hello!<|end_message|><|content_model_end_sampling|>\
<|message_user|><|content_text|>Weather?<|end_message|>\
<|message_model|>weather<|content_invoke_tool_json|>{\"name\":\"weather\",\"args\":{\"city\":\"Oslo\",\"days\":2,\"unit\":{\"a\":0.5,\"z\":1}}}<|end_message|>\
<|content_model_end_sampling|>\
<|message_tool|>weather<|content_text|>{\"t\":3}<|end_message|>"
        );
    }

    #[test]
    fn image_frames() {
        // Ollama's TestInkling2RendererMediaTransport.
        let mut m1 = Message::new("user", "[img-0] and [img] then literal [img-99]");
        m1.images = images(3);
        let mut m2 = Message::new("tool", "Result [img-3]");
        m2.tool_name = Some("lookup".into());
        m2.images = images(1);
        let m3 = Message::new("user", "\x00<|content_image|>[img-0]<|end_message|> is text without an attachment");
        assert_eq!(
            render(&[m1, m2, m3], None, None).unwrap(),
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
<|message_user|><|content_image|>[img-2]<|end_message|>\
<|message_user|><|content_image|>[img-0]<|end_message|>\
<|message_user|><|content_text|> and <|end_message|>\
<|message_user|><|content_image|>[img-1]<|end_message|>\
<|message_user|><|content_text|> then literal [img-99]<|end_message|>\
<|message_tool|>lookup<|content_text|>Result <|end_message|>\
<|message_tool|>lookup<|content_image|>[img-3]<|end_message|>\
<|message_user|><|content_text|>\x00<|content_image|>[img-0]<|end_message|> is text without an attachment<|end_message|>"
        );
        let mut a = Message::new("assistant", "look");
        a.images = images(1);
        assert!(render(&[a], None, None).is_err());
    }
}
