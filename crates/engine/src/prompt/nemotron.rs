//! Ollama's built-in `nemotron-3-nano` and `nemotron-3.5-nano` prompt
//! renderers (Nemotron-H models such as nemotron-3-nano, nemotron-cascade-2
//! and nemotron-3.5-lightning; Ollama renders them in code,
//! `model/renderers/nemotron3nano.go`, MIT licence), ported.
//!
//! ChatML turns with a system turn always first (holding the system prompt
//! and the tool list); assistant turns carry `<think>…</think>` (emptied for
//! turns before the last user message); tool results go in a user turn as
//! `<tool_response>` blocks; tool calls are Qwen3-Coder-style XML
//! (`<tool_call><function=NAME><parameter=ARG>value</parameter>…`). The
//! prompt ends `<|im_start|>assistant\n<think>\n` with thinking on (the
//! default, or `/think` in a user or system message) and
//! `<|im_start|>assistant\n<think></think>` with it off (`think: false` or
//! `/no_think`). Tool parameters are listed in key order (Ollama keeps the
//! request's order).
//!
//! The `nemotron-3.5-nano` variant (`v35`, Nemotron 3.5 models, named by the
//! model's config) differs in three ways: only the request's `think` setting
//! switches thinking (`/think` and `/no_think` are ordinary text, and user
//! and system messages are passed through untrimmed); `think: "medium"`
//! appends `\n\n{reasoning effort: efficient}` to the last user message; and
//! an assistant turn's reasoning is written `<think>\n{reasoning}</think>`
//! with no newline before or after the closing tag.

use serde_json::Value;

use super::Think;
use crate::chat::Message;

/// What `/api/show`-style consumers and capability checks see as this
/// format's "template": a description that names its markers (`v35`: the
/// `nemotron-3.5-nano` variant).
pub(super) fn source(v35: bool) -> String {
    format!(
        "Ollama renderer {} (built in): \
<|im_start|>system\\n{{system}}{{tools}}<|im_end|>\\n<|im_start|>{{role}}\\n{{content}}<|im_end|>\\n… \
<|im_start|>assistant\\n<think>\\n",
        if v35 { "nemotron-3.5-nano" } else { "nemotron-3-nano" }
    )
}

/// Renders `messages` (and `tools`, an array of OpenAI-style function tools)
/// up to where the assistant's reply starts; `v35` selects the
/// `nemotron-3.5-nano` variant (see the module docs).
pub(super) fn render(messages: &[Message], tools: Option<&Value>, think: Option<&Think>, v35: bool) -> String {
    let mut thinking = think.is_none_or(Think::enabled);
    // `/think` and `/no_think` in user or system messages switch it, the last
    // one winning (not in the 3.5 layout, where only the request decides).
    for m in messages.iter().filter(|m| !v35 && (m.role == "user" || m.role == "system")) {
        if m.content.replace("</think>", "").contains("/think") {
            thinking = true;
        } else if m.content.contains("/no_think") {
            thinking = false;
        }
    }
    let medium = v35 && matches!(think, Some(Think::Level(l)) if l == "medium");
    let (system, rest) = match messages.first() {
        Some(m) if m.role == "system" && v35 => (m.content.clone(), &messages[1..]),
        Some(m) if m.role == "system" => (strip_think_toggles(&m.content), &messages[1..]),
        _ => (String::new(), messages),
    };
    let last_user = rest.iter().rposition(|m| m.role == "user");
    let tools: &[Value] = match tools {
        Some(Value::Array(a)) => a,
        _ => &[],
    };

    let mut out = String::from("<|im_start|>system\n");
    out.push_str(&system);
    if !tools.is_empty() {
        if !system.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&render_tools(tools));
    }
    out.push_str("<|im_end|>\n");

    for (i, m) in rest.iter().enumerate() {
        match m.role.as_str() {
            "assistant" => {
                let content = assistant_content(m, v35);
                // Reasoning of turns before the last user message is dropped.
                let truncate = last_user.is_some_and(|u| i < u);
                out.push_str("<|im_start|>assistant\n");
                if m.tool_calls.is_empty() {
                    out.push_str(&format_assistant(&content, truncate));
                } else {
                    out.push_str(&format_tool_call_content(&content, truncate));
                    for c in &m.tool_calls {
                        out.push_str(&format!("<tool_call>\n<function={}>\n", c.function.name));
                        if let Value::Object(args) = &c.function.arguments {
                            for (name, v) in args {
                                out.push_str(&format!("<parameter={name}>\n{}\n</parameter>\n", template_value(v)));
                            }
                        }
                        out.push_str("</function>\n</tool_call>\n");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "user" | "system" => {
                out.push_str(&format!("<|im_start|>{}\n", m.role));
                if !v35 {
                    out.push_str(strip_think_toggles(&m.content).trim());
                } else {
                    out.push_str(&m.content);
                    if medium && m.role == "user" && Some(i) == last_user {
                        out.push_str("\n\n{reasoning effort: efficient}");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_tool = i > 0 && rest[i - 1].role == "tool";
                let next_tool = rest.get(i + 1).is_some_and(|n| n.role == "tool");
                // A tool message with nothing before it opens no user block.
                if i > 0 && !prev_tool {
                    out.push_str("<|im_start|>user\n");
                }
                out.push_str(&format!("<tool_response>\n{}\n</tool_response>\n", m.content));
                if !next_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            role => out.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", m.content)),
        }
    }
    out.push_str(if thinking { "<|im_start|>assistant\n<think>\n" } else { "<|im_start|>assistant\n<think></think>" });
    out
}

/// An assistant turn's text with its reasoning in `<think>` tags (empty tags without reasoning).
fn assistant_content(m: &Message, v35: bool) -> String {
    match m.thinking.as_deref().filter(|t| !t.is_empty()) {
        Some(t) if v35 => format!("<think>\n{t}</think>{}", m.content),
        Some(t) => format!("<think>\n{t}\n</think>\n{}", m.content),
        None if !m.content.contains("<think>") && !m.content.contains("</think>") => format!("<think></think>{}", m.content),
        None => m.content.clone(),
    }
}

fn format_assistant(content: &str, truncate: bool) -> String {
    if truncate && content.contains("<think>") && content.contains("</think>") {
        let after = content.rsplit("</think>").next().unwrap_or("");
        return format!("<think></think>{after}").trim().to_owned();
    }
    content.trim().to_owned()
}

fn format_tool_call_content(content: &str, truncate: bool) -> String {
    if content.trim().is_empty() {
        return "<think></think>".to_owned();
    }
    if !truncate {
        return format!("{}\n", content.trim());
    }
    let c = if content.contains("</think>") {
        content.rsplit("</think>").next().unwrap_or("")
    } else if let Some(i) = content.find("<think>") {
        &content[..i]
    } else {
        content
    };
    format!("{}\n", format!("<think></think>{}", c.trim()).trim())
}

/// Drops the `/think` and `/no_think` switches (keeping real `</think>` tags).
fn strip_think_toggles(s: &str) -> String {
    s.replace("</think>", "<_end_think>").replace("/think", "").replace("/no_think", "").replace("<_end_think>", "</think>")
}

fn render_tools(tools: &[Value]) -> String {
    let mut out = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
        out.push_str(&format!("\n<function>\n<name>{name}</name>"));
        if let Some(d) = f.get("description").and_then(Value::as_str).filter(|d| !d.is_empty()) {
            out.push_str(&format!("\n<description>{}</description>", d.trim()));
        }
        out.push_str("\n<parameters>");
        let params = f.get("parameters").unwrap_or(&Value::Null);
        if let Some(Value::Object(props)) = params.get("properties") {
            for (pname, prop) in props {
                out.push_str(&format!("\n<parameter>\n<name>{pname}</name>"));
                match prop.get("type") {
                    Some(Value::String(ty)) => out.push_str(&format!("\n<type>{ty}</type>")),
                    Some(Value::Array(tys)) if tys.len() == 1 => out.push_str(&format!("\n<type>{}</type>", tys[0].as_str().unwrap_or(""))),
                    Some(Value::Array(tys)) if !tys.is_empty() => {
                        let quoted: Vec<String> = tys.iter().map(|t| format!("'{}'", t.as_str().unwrap_or(""))).collect();
                        out.push_str(&format!("\n<type>[{}]</type>", quoted.join(", ")));
                    }
                    _ => {}
                }
                if let Some(d) = prop.get("description").and_then(Value::as_str).filter(|d| !d.is_empty()) {
                    out.push_str(&format!("\n<description>{}</description>", d.trim()));
                }
                if let Some(Value::Array(e)) = prop.get("enum").filter(|e| e.as_array().is_some_and(|a| !a.is_empty())) {
                    out.push_str(&format!("\n<enum>{}</enum>", python_json(&Value::Array(e.clone()))));
                }
                for key in ["anyOf", "items", "properties"] {
                    if let Some(v) = prop.get(key).filter(|v| !v.is_null()) {
                        out.push_str(&format!("\n<{key}>{}</{key}>", python_json(v)));
                    }
                }
                if let Some(Value::Array(r)) = prop.get("required").filter(|r| r.as_array().is_some_and(|a| !a.is_empty())) {
                    out.push_str(&format!("\n<required>{}</required>", python_json(&Value::Array(r.clone()))));
                }
                extra_keys(&mut out, prop, &["type", "description", "enum", "anyOf", "items", "properties", "required"]);
                out.push_str("\n</parameter>");
            }
        }
        for key in ["$defs", "items"] {
            if let Some(v) = params.get(key).filter(|v| !v.is_null()) {
                out.push_str(&format!("\n<{key}>{}</{key}>", template_value(v)));
            }
        }
        extra_keys(&mut out, params, &["type", "$defs", "items", "required", "properties"]);
        if let Some(Value::Array(r)) = params.get("required").filter(|r| r.as_array().is_some_and(|a| !a.is_empty())) {
            out.push_str(&format!("\n<required>{}</required>", python_json(&Value::Array(r.clone()))));
        }
        out.push_str("\n</parameters>\n</function>");
    }
    out.push_str("\n</tools>");
    out.push_str(
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n\
</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n\
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>",
    );
    out
}

/// Keys of `obj` other than `known`, in order, as `<key>value</key>` lines.
fn extra_keys(out: &mut String, obj: &Value, known: &[&str]) {
    if let Value::Object(m) = obj {
        for (k, v) in m.iter().filter(|(k, _)| !known.contains(&k.as_str())) {
            out.push_str(&format!("\n<{k}>{}</{k}>", template_value(v)));
        }
    }
}

/// A value as the template prints it: JSON for objects and arrays, Python's
/// `str()` for the rest (`True`, `False`, `None`, bare strings).
fn template_value(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Object(_) | Value::Array(_) => python_json(v),
    }
}

/// JSON with Python's `json.dumps` separators (`, ` and `: `).
fn python_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(python_json).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => {
            let parts: Vec<String> = m.iter().map(|(k, v)| format!("{}: {}", Value::String(k.clone()), python_json(v))).collect();
            format!("{{{}}}", parts.join(", "))
        }
        v => v.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{ToolCall, ToolCallFunction};

    #[test]
    fn plain_chat_and_thinking_switches() {
        let msgs = [Message::new("system", "Be brief."), Message::new("user", "Hi")];
        assert_eq!(render(&msgs, None, None, false), "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n");
        assert!(render(&msgs, None, Some(&Think::Off), false).ends_with("<|im_start|>assistant\n<think></think>"));
        let off = [Message::new("user", "Hi /no_think")];
        assert_eq!(render(&off, None, None, false), "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>");
    }

    #[test]
    fn history_tools_and_results() {
        let mut a1 = Message::new("assistant", "Hello!");
        a1.thinking = Some("greet".into());
        let mut call = Message::new("assistant", "");
        call.tool_calls.push(ToolCall { function: ToolCallFunction { name: "weather".into(), arguments: serde_json::json!({"city": "Oslo", "days": 2}) } });
        let msgs = [Message::new("user", "Hi"), a1, Message::new("user", "Weather?"), call, Message::new("tool", "{\"t\":3}")];
        let tools = serde_json::json!([{"type": "function", "function": {"name": "weather", "description": "Forecast",
            "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string", "description": "City"}}}}}]);
        let out = render(&msgs, Some(&tools), None, false);
        // Earlier reasoning is dropped; the last call keeps its (empty) think block.
        assert!(out.contains("<|im_start|>assistant\n<think></think>\nHello!<|im_end|>\n"), "{out}");
        assert!(out.contains("<|im_start|>assistant\n<think></think>\n<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n"), "{out}");
        assert!(out.contains("<|im_start|>user\n<tool_response>\n{\"t\":3}\n</tool_response>\n<|im_end|>\n"), "{out}");
        assert!(out.contains("<function>\n<name>weather</name>\n<description>Forecast</description>\n<parameters>\n<parameter>\n<name>city</name>\n<type>string</type>\n<description>City</description>\n</parameter>\n<required>[\"city\"]</required>\n</parameters>\n</function>"), "{out}");
        assert!(out.starts_with("<|im_start|>system\n# Tools\n\nYou have access to the following functions:"));
    }

    #[test]
    fn nemotron_3_5_layout() {
        // Only the request switches thinking; content is kept as written.
        let msgs = [Message::new("system", " Be brief /no_think "), Message::new("user", " Hi /no_think ")];
        assert_eq!(
            render(&msgs, None, None, true),
            "<|im_start|>system\n Be brief /no_think <|im_end|>\n<|im_start|>user\n Hi /no_think <|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert!(render(&msgs, None, Some(&Think::Off), true).ends_with("<|im_start|>assistant\n<think></think>"));
        // "medium" asks for efficient reasoning in the last user turn only.
        let mut a = Message::new("assistant", "Hello!");
        a.thinking = Some("greet".into());
        let msgs = [Message::new("user", "Hi"), a.clone(), Message::new("user", "Again")];
        let out = render(&msgs, None, Some(&Think::Level("medium".into())), true);
        assert_eq!(
            out,
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n\
<|im_start|>user\nAgain\n\n{reasoning effort: efficient}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        // The reasoning of the turn after the last user message is kept, without newlines around </think>.
        let msgs = [Message::new("user", "Hi"), a];
        assert!(render(&msgs, None, None, true).contains("<|im_start|>assistant\n<think>\ngreet</think>Hello!<|im_end|>\n"));
    }
}
