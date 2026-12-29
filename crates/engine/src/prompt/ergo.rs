//! Amazon Ergo's chat format, as the template in its GGUF files writes it.
//! That template leans on Jinja features (namespaces handed to macros,
//! `dict(…, **{…})`, `break`) beyond what vkllm's template engine runs, so
//! the format is built in.
//!
//! Turns are `{Label}<ctrl0>{content}<ctrl100>` joined by a newline, the
//! label `System`, `User`, `Assistant` or `CodeExecutor` (a tool's result).
//! A conversation without a system message starts with Ergo's default one,
//! and the first system turn ends with the tool definitions, if any, as
//! compact JSON in a code block. An assistant turn is
//! `<ctrl1>{reasoning}<ctrl2>{content}` (the reasoning block present even
//! when empty), then a `<ctrl3>{"name":…,"arguments":{…}}<ctrl4>` per tool
//! call. The prompt ends `Assistant<ctrl0><ctrl1>`, with the reasoning
//! closed right away (`<ctrl2>`) when `think` is off; levels count as on.
//!
//! Differences from the template: a conversation that ends in an assistant
//! turn leaves that turn open for the model to go on (as vkllm's other
//! built-in formats do); tool results keep their order (messages carry no
//! call ids); and since vkllm doesn't keep the order of JSON keys, a schema's
//! are written `type`, `description`, `enum`, `items`, `properties`,
//! `required`, then the rest by name.

use anyhow::{Result, bail};
use serde_json::Value;

use super::Think;
use crate::chat::Message;

const DEFAULT_SYSTEM: &str = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. \
Do not present yourself as a real human being; act as a helpful assistant.";

/// What `/api/show`-style consumers and capability checks see as this
/// format's "template": a description that names its markers.
pub(super) fn source() -> String {
    "Ergo's chat format (built in): System<ctrl0>{content}{tools}<ctrl100>\\nUser<ctrl0>{content}<ctrl100>\\n\
Assistant<ctrl0><ctrl1>{reasoning_content}<ctrl2>{content}<ctrl3>{call}<ctrl4><ctrl100>\\n\
CodeExecutor<ctrl0>{tool result}<ctrl100>\\n… Assistant<ctrl0><ctrl1>"
        .to_owned()
}

/// Renders `messages` (and `tools`, an array of OpenAI-style function tools)
/// up to where the assistant's reply starts (see the module docs).
pub(super) fn render(messages: &[Message], tools: Option<&Value>, think: Option<&Think>) -> Result<String> {
    let mut tools = match tools {
        Some(Value::Array(a)) if !a.is_empty() => Some(definitions(a)),
        _ => None,
    };
    let label = |m: &Message| {
        Ok(match m.role.as_str() {
            "system" | "developer" => "System",
            "user" => "User",
            "assistant" => "Assistant",
            "tool" | "function" => "CodeExecutor",
            r => bail!("Unsupported Ergo chat role: {r}"),
        })
    };
    let mut out = String::new();
    if !messages.iter().any(|m| matches!(m.role.as_str(), "system" | "developer")) {
        out = format!("System<ctrl0>{DEFAULT_SYSTEM}{}<ctrl100>", tools.take().unwrap_or_default());
    }
    for (i, m) in messages.iter().enumerate() {
        let label = label(m)?;
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(label);
        out.push_str("<ctrl0>");
        if label != "Assistant" {
            out.push_str(&m.content);
            if label == "System" {
                out.push_str(&tools.take().unwrap_or_default());
            }
            out.push_str("<ctrl100>");
            continue;
        }
        out.push_str(&format!("<ctrl1>{}<ctrl2>{}", m.thinking.as_deref().unwrap_or(""), m.content));
        for c in &m.tool_calls {
            let args = match &c.function.arguments {
                Value::Null => "{}".to_owned(),
                Value::String(s) if s.is_empty() => "{}".to_owned(),
                Value::String(s) => s.clone(),
                v => v.to_string(),
            };
            out.push_str(&format!("<ctrl3>{{\"name\":{},\"arguments\":{args}}}<ctrl4>", Value::from(c.function.name.as_str())));
        }
        if i + 1 == messages.len() {
            return Ok(out);
        }
        out.push_str("<ctrl100>");
    }
    out.push_str("\nAssistant<ctrl0><ctrl1>");
    if think == Some(&Think::Off) {
        out.push_str("<ctrl2>");
    }
    Ok(out)
}

/// The text that ends the first system turn.
fn definitions(tools: &[Value]) -> String {
    let defs: Vec<String> = tools
        .iter()
        .map(|t| {
            let f = t.get("function").unwrap_or(t);
            let text = |k: &str| f.get(k).filter(|v| v.is_string()).cloned().unwrap_or_else(|| "".into());
            let mut params = String::new();
            match f.get("parameters") {
                Some(Value::Object(p)) => {
                    // Missing at the root: an object without properties.
                    let mut p = p.clone();
                    if !p.contains_key("type") {
                        p.insert("type".into(), "object".into());
                    }
                    if !p.contains_key("properties") {
                        p.insert("properties".into(), Value::Object(Default::default()));
                    }
                    write_schema(&Value::Object(p), &mut params);
                }
                _ => params.push_str("{\"type\":\"object\",\"properties\":{}}"),
            }
            format!("{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{params}}}}}", text("name"), text("description"))
        })
        .collect();
    format!("\nThe tool definition is:\n\n```json\n[{}]\n```", defs.join(","))
}

/// A JSON schema as compact JSON, its keys in the order of the module docs.
fn write_schema(v: &Value, out: &mut String) {
    const FIRST: [&str; 6] = ["type", "description", "enum", "items", "properties", "required"];
    let Value::Object(m) = v else {
        out.push_str(&v.to_string());
        return;
    };
    let keys = FIRST.into_iter().filter(|k| m.contains_key(*k)).chain(m.keys().map(String::as_str).filter(|k| !FIRST.contains(k)));
    out.push('{');
    for (i, k) in keys.enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{}:", Value::from(k)));
        match (k, &m[k]) {
            ("properties" | "$defs", Value::Object(props)) => {
                out.push('{');
                for (i, (name, p)) in props.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&format!("{}:", Value::from(name.as_str())));
                    write_schema(p, out);
                }
                out.push('}');
            }
            ("anyOf" | "oneOf" | "allOf", Value::Array(a)) => {
                out.push('[');
                for (i, s) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_schema(s, out);
                }
                out.push(']');
            }
            ("items" | "additionalProperties", s) => write_schema(s, out),
            (_, v) => out.push_str(&v.to_string()),
        }
    }
    out.push('}');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{ToolCall, ToolCallFunction};

    #[test]
    fn default_system_turn_and_thinking() {
        let msgs = [Message::new("user", "Hi")];
        let on = render(&msgs, None, None).unwrap();
        assert_eq!(on, format!("System<ctrl0>{DEFAULT_SYSTEM}<ctrl100>\nUser<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1>"));
        assert_eq!(render(&msgs, None, Some(&Think::Off)).unwrap(), format!("{on}<ctrl2>"));
        assert_eq!(render(&msgs, None, Some(&Think::Level("low".into()))).unwrap(), on);
        assert!(render(&[Message::new("critic", "Hi")], None, None).is_err());
    }

    #[test]
    fn history_tools_and_results() {
        let mut a1 = Message::new("assistant", "Hello!");
        a1.thinking = Some("greet".into());
        let mut call = Message::new("assistant", "");
        call.tool_calls.push(ToolCall {
            function: ToolCallFunction { name: "weather".into(), arguments: serde_json::json!({"city": "Oslo", "days": 2}) },
        });
        let msgs = [Message::new("system", "Be brief."), Message::new("user", "Hi"), a1, Message::new("user", "Weather?"), call, Message::new("tool", "{\"t\":3}")];
        let tools = serde_json::json!([
            {"type": "function", "function": {"name": "weather", "description": "Forecast", "parameters": {"type": "object",
                "properties": {"city": {"type": "string", "description": "City"}, "days": {"type": "integer"}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "now"}}]);
        assert_eq!(
            render(&msgs, Some(&tools), None).unwrap(),
            "System<ctrl0>Be brief.\nThe tool definition is:\n\n```json\n\
[{\"type\":\"function\",\"function\":{\"name\":\"weather\",\"description\":\"Forecast\",\"parameters\":{\"type\":\"object\",\
\"properties\":{\"city\":{\"type\":\"string\",\"description\":\"City\"},\"days\":{\"type\":\"integer\"}},\"required\":[\"city\"]}}},\
{\"type\":\"function\",\"function\":{\"name\":\"now\",\"description\":\"\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]\n```<ctrl100>\n\
User<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1>greet<ctrl2>Hello!<ctrl100>\nUser<ctrl0>Weather?<ctrl100>\n\
Assistant<ctrl0><ctrl1><ctrl2><ctrl3>{\"name\":\"weather\",\"arguments\":{\"city\":\"Oslo\",\"days\":2}}<ctrl4><ctrl100>\n\
CodeExecutor<ctrl0>{\"t\":3}<ctrl100>\nAssistant<ctrl0><ctrl1>"
        );
    }

    #[test]
    fn prefill_leaves_the_last_turn_open() {
        let msgs = [Message::new("system", "S"), Message::new("user", "Hi"), Message::new("assistant", "Sure")];
        assert!(render(&msgs, None, None).unwrap().ends_with("\nAssistant<ctrl0><ctrl1><ctrl2>Sure"));
    }
}
