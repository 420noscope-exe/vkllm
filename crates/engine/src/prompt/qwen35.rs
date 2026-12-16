//! Ollama's built-in `qwen3.5` prompt renderer (Qwen 3.5 and 3.6 models;
//! Ollama renders them in code, `model/renderers/qwen35.go`, MIT licence),
//! ported.
//!
//! ChatML turns. With tools, the first turn is a system turn listing them
//! (`# Tools` … `<tools>`, one JSON object per line as Go's `json.Marshal`
//! writes it, with `", "` and `": "` separators, then the instructions for
//! Qwen3-Coder-style `<tool_call>` XML), followed by the caller's leading
//! system message if there is one; without tools a leading system message
//! is the system turn. Later system messages are ordinary turns. Message
//! text is trimmed. Assistant turns after the last real user query (one
//! that isn't only a `<tool_response>`) carry their reasoning while
//! thinking is on: `<think>\n{reasoning}\n</think>\n\n{content}`, the
//! reasoning taken from the message's `thinking` or else from a
//! `<think>…</think>` block in its content; earlier ones are content only.
//! Their tool calls follow as `<tool_call>\n<function=NAME>\n<parameter=ARG>
//! \nvalue\n</parameter>\n</function>\n</tool_call>` (strings verbatim,
//! objects and arrays as compact JSON, other values as Go prints them).
//! Consecutive tool results share one `user` turn, each in
//! `<tool_response>` tags. The prompt ends `<|im_start|>assistant\n<think>\n`
//! when thinking is on (the default) or with an empty closed think block
//! (`<think>\n\n</think>\n\n`) with `think: false`; a conversation that ends
//! in an assistant turn leaves that turn open instead (prefill).
//!
//! A message's images are placed with Ollama's image tags (as its server
//! renders them, `RenderImgTags`): unless the text already holds `[img-`,
//! each `[img]` in it becomes `[img-N]`, N counting the conversation's images
//! from 0, and images left over go before the text as tags (then a space,
//! if the text starts with something else). [`crate::prompt::encode`] turns
//! the tags into the images' placeholders.
//!
//! Differences from Ollama: `developer` messages count as `system` ones
//! (Ollama drops them), and the arguments of a tool call are listed in key
//! order (Ollama keeps the request's order).

use serde_json::Value;

use super::Think;
use super::qwen4::{ordered_json, tool_value};
use crate::chat::Message;

const TOOL_PREAMBLE: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOL_POSTAMBLE: &str = "\n</tools>\n\n\
If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n\
</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n\
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
</IMPORTANT>";

/// What `/api/show`-style consumers and capability checks see as this
/// format's "template": a description that names its markers.
pub(super) fn source() -> String {
    "Ollama renderer qwen3.5 (built in): <|im_start|>system\\n{tools}{system}<|im_end|>\\n\
<|im_start|>{role}\\n{content}<|im_end|>\\n… <|im_start|>assistant\\n<think>\\n"
        .to_owned()
}

/// Renders `messages` (and `tools`, an array of OpenAI-style function tools)
/// up to where the assistant's reply starts (see the module docs).
pub(super) fn render(messages: &[Message], tools: Option<&Value>, think: Option<&Think>) -> String {
    let thinking = think.is_none_or(Think::enabled);
    let tools: &[Value] = match tools {
        Some(Value::Array(a)) => a,
        _ => &[],
    };
    let rendered = |m: &Message, offset: usize| render_content(&m.content, m.images.len(), offset);
    let leading_system = messages.first().filter(|m| role(m) == "system").map(|m| rendered(m, 0));
    let leading_system = leading_system.as_deref().map(str::trim);
    let mut out = String::new();
    if !tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(TOOL_PREAMBLE);
        for t in tools {
            out.push('\n');
            out.push_str(&go_escape(&ordered_json(&tool_value(t))));
        }
        out.push_str(TOOL_POSTAMBLE);
        if let Some(sys) = leading_system.filter(|s| !s.is_empty()) {
            out.push_str("\n\n");
            out.push_str(sys);
        }
        out.push_str("<|im_end|>\n");
    } else if let Some(sys) = leading_system {
        out.push_str(&format!("<|im_start|>system\n{sys}<|im_end|>\n"));
    }

    // The last user message that is a real query, not only tool results.
    let is_query = |m: &Message| {
        let c = rendered(m, 0);
        let c = c.trim();
        role(m) == "user" && !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
    };
    let last_query = messages.iter().rposition(is_query).unwrap_or(messages.len().saturating_sub(1));

    let mut offset = 0;
    for (i, m) in messages.iter().enumerate() {
        let content = rendered(m, offset);
        offset += m.images.len();
        let content = content.trim();
        let last = i + 1 == messages.len();
        let prefill = last && role(m) == "assistant";
        match role(m) {
            "user" => out.push_str(&format!("<|im_start|>user\n{content}<|im_end|>\n")),
            "system" if i > 0 => out.push_str(&format!("<|im_start|>system\n{content}<|im_end|>\n")),
            "assistant" => {
                let with_think = thinking && i > last_query;
                let (reasoning, content) = split_reasoning(content, m.thinking.as_deref().unwrap_or(""), with_think);
                if with_think {
                    out.push_str(&format!("<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}"));
                } else {
                    out.push_str(&format!("<|im_start|>assistant\n{content}"));
                }
                for (j, c) in m.tool_calls.iter().enumerate() {
                    if j > 0 {
                        out.push('\n');
                    } else if !content.trim().is_empty() {
                        out.push_str("\n\n");
                    }
                    out.push_str(&format!("<tool_call>\n<function={}>\n", c.function.name));
                    if let Value::Object(args) = &c.function.arguments {
                        for (name, v) in args {
                            out.push_str(&format!("<parameter={name}>\n{}\n</parameter>\n", argument(v)));
                        }
                    }
                    out.push_str("</function>\n</tool_call>");
                }
                if !prefill {
                    out.push_str("<|im_end|>\n");
                }
            }
            "tool" => {
                if i == 0 || role(&messages[i - 1]) != "tool" {
                    out.push_str("<|im_start|>user");
                }
                out.push_str(&format!("\n<tool_response>\n{content}\n</tool_response>"));
                if last || role(&messages[i + 1]) != "tool" {
                    out.push_str("<|im_end|>\n");
                }
            }
            // The leading system message went into the first turn; other roles are dropped.
            _ => {}
        }
        if last && !prefill {
            out.push_str("<|im_start|>assistant\n");
            out.push_str(if thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" });
        }
    }
    out
}

/// A message's text with its `images` images placed as tags (Ollama's
/// `renderContentWithImageTags`), numbered from `offset`.
fn render_content(content: &str, images: usize, offset: usize) -> String {
    if images == 0 || content.contains("[img-") {
        return content.to_owned();
    }
    let mut content = content.to_owned();
    let mut prefix = String::new();
    for i in offset..offset + images {
        let tag = format!("[img-{i}]");
        match content.find("[img]") {
            Some(at) => content.replace_range(at..at + "[img]".len(), &tag),
            None => prefix.push_str(&tag),
        }
    }
    // Go's utf8.DecodeRuneInString gives U+FFFD (RuneError) for it too.
    if !prefix.is_empty() && content.chars().next().is_some_and(|c| c != '\u{FFFD}' && !c.is_whitespace()) {
        prefix.push(' ');
    }
    prefix + &content
}

/// A message's role, `developer` read as `system`.
fn role(m: &Message) -> &str {
    if m.role == "developer" { "system" } else { &m.role }
}

/// An assistant message's reasoning (trimmed) and the content left to show:
/// its `thinking` field when the think block is rendered and the field is
/// set, else what a `<think>…</think>` block in `content` holds (the block
/// is cut from the content either way).
fn split_reasoning<'a>(content: &'a str, thinking: &'a str, with_think: bool) -> (&'a str, &'a str) {
    if with_think && !thinking.is_empty() {
        return (thinking.trim(), content);
    }
    match content.find("</think>") {
        Some(idx) => {
            let before = &content[..idx];
            let reasoning = before.rfind("<think>").map_or(before, |open| &before[open + "<think>".len()..]);
            (reasoning.trim(), content[idx + "</think>".len()..].trim_start_matches('\n'))
        }
        None => ("", content),
    }
}

/// A tool-call argument as Ollama's `formatToolCallArgument` writes it:
/// strings verbatim, objects and arrays as Go's compact `json.Marshal`,
/// other values as Go's `%v` (numbers are float64 there).
fn argument(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Object(_) | Value::Array(_) => go_escape(&v.to_string()),
        Value::Number(n) => match n.as_f64() {
            Some(f) if !(n.is_u64() || n.is_i64()) || f.abs() >= 1e6 => go_float(f),
            _ => n.to_string(),
        },
        v => v.to_string(),
    }
}

/// Go's `%v` of a float64 (`strconv.FormatFloat(f, 'g', -1, 64)`): the
/// shortest digits, in exponent form (`1e+06`, `1.5e-05`) when the decimal
/// exponent is below -4 or at least 6 (where Go's shortest `%g` switches).
fn go_float(f: f64) -> String {
    if !f.is_finite() {
        return if f.is_nan() { "NaN".into() } else if f > 0.0 { "+Inf".into() } else { "-Inf".into() };
    }
    // Rust's `{:e}` gives the shortest digits that round-trip, as Go does.
    let sci = format!("{f:e}");
    let (mant, exp) = sci.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent");
    if (-4..6).contains(&exp) {
        return format!("{f}");
    }
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{mant}e{sign}{:02}", exp.abs())
}

/// Go's `json.Marshal` escapes `<`, `>` and `&` (and U+2028/U+2029) inside
/// strings; they can only occur inside strings of serialised JSON.
fn go_escape(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    for c in json.chars() {
        match c {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{ToolCall, ToolCallFunction};

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall { function: ToolCallFunction { name: name.into(), arguments: args } }
    }

    fn with_images(role: &str, text: &str, n: usize) -> Message {
        let mut m = Message::new(role, text);
        m.images = vec!["aW1n".into(); n];
        m
    }

    /// Ollama's image tags, numbered across the conversation.
    #[test]
    fn images_become_tags() {
        assert_eq!(render_content("What is this?", 1, 0), "[img-0] What is this?");
        assert_eq!(render_content(" spaced", 2, 3), "[img-3][img-4] spaced");
        assert_eq!(render_content("", 1, 0), "[img-0]");
        assert_eq!(render_content("a [img] b [img] c", 3, 0), "[img-2] a [img-0] b [img-1] c");
        assert_eq!(render_content("mine: [img-7]", 2, 0), "mine: [img-7]");
        assert_eq!(render_content("no images [img]", 0, 0), "no images [img]");
        let msgs = [
            with_images("user", "First?", 1),
            Message::new("assistant", "A cat."),
            with_images("user", "\nAnd these? ", 2),
        ];
        assert_eq!(
            render(&msgs, None, Some(&Think::Off)),
            "<|im_start|>user\n[img-0] First?<|im_end|>\n<|im_start|>assistant\nA cat.<|im_end|>\n\
             <|im_start|>user\n[img-1][img-2]\nAnd these?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn plain_chat_think_on_and_off() {
        let msgs = [Message::new("system", " Be brief. "), Message::new("user", "Hi\n")];
        assert_eq!(
            render(&msgs, None, None),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert_eq!(
            render(&msgs[1..], None, Some(&Think::Off)),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn reasoning_only_after_the_last_query() {
        let mut a1 = Message::new("assistant", "<think>old</think>\n\nHello!");
        a1.thinking = None;
        let mut a2 = Message::new("assistant", "Sunny.");
        a2.thinking = Some("\nlook it up\n".into());
        let msgs = [Message::new("user", "Hi"), a1, Message::new("user", "Weather?"), a2, Message::new("user", "Thanks")];
        let out = render(&msgs, None, None);
        // Before the last query: content only, think block cut.
        assert!(out.contains("<|im_start|>assistant\nHello!<|im_end|>\n"), "{out}");
        assert!(out.contains("<|im_start|>assistant\nSunny.<|im_end|>\n"), "{out}");
        // After it (a tool loop): reasoning kept.
        let msgs = [Message::new("user", "Weather?"), msgs[3].clone(), Message::new("tool", "{\"t\":3}")];
        let out = render(&msgs, None, None);
        assert!(out.contains("<|im_start|>assistant\n<think>\nlook it up\n</think>\n\nSunny.<|im_end|>\n"), "{out}");
    }

    #[test]
    fn tools_calls_and_results() {
        let mut c = Message::new("assistant", "");
        c.tool_calls.push(call("weather", serde_json::json!({"city": "Oslo", "days": 2, "opts": {"units": "c"}})));
        c.tool_calls.push(call("time", serde_json::json!({"tz": "CET"})));
        let msgs = [Message::new("system", "Sys"), Message::new("user", "Weather?"), c, Message::new("tool", "6C"), Message::new("tool", "12:00")];
        let tools = serde_json::json!([{"type": "function", "function": {"name": "weather", "description": "Forecast <3 days & more",
            "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string", "description": "City"}}}}}]);
        let out = render(&msgs, Some(&tools), None);
        assert!(out.starts_with(
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n\
{\"type\": \"function\", \"function\": {\"name\": \"weather\", \"description\": \"Forecast \\u003c3 days \\u0026 more\", \"parameters\": \
{\"type\": \"object\", \"required\": [\"city\"], \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City\"}}}}}\n</tools>\n\n\
If you choose to call a function ONLY reply"
        ), "{out}");
        assert!(out.contains("</IMPORTANT>\n\nSys<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n"), "{out}");
        assert!(out.contains(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n\
<parameter=days>\n2\n</parameter>\n<parameter=opts>\n{\"units\":\"c\"}\n</parameter>\n</function>\n</tool_call>\n\
<tool_call>\n<function=time>\n<parameter=tz>\nCET\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>user\n<tool_response>\n6C\n</tool_response>\n<tool_response>\n12:00\n</tool_response><|im_end|>\n\
<|im_start|>assistant\n<think>\n"
        ), "{out}");
        assert!(out.ends_with("</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn prefill_leaves_the_last_turn_open() {
        let msgs = [Message::new("user", "Hi"), Message::new("assistant", "Sure")];
        // After the last query with thinking on, the (empty) think block is rendered.
        assert!(render(&msgs, None, None).ends_with("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nSure"));
        assert!(render(&msgs, None, Some(&Think::Off)).ends_with("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nSure"));
    }

    #[test]
    fn go_number_formats() {
        let n = |s: &str| argument(&serde_json::from_str(s).unwrap());
        assert_eq!(n("3"), "3");
        assert_eq!(n("-12"), "-12");
        assert_eq!(n("2.5"), "2.5");
        assert_eq!(n("3.0"), "3");
        assert_eq!(n("1000000"), "1e+06");
        assert_eq!(n("123456"), "123456");
        assert_eq!(n("0.00001"), "1e-05");
        assert_eq!(n("0.0001"), "0.0001");
        assert_eq!(n("true"), "true");
        assert_eq!(n("null"), "null");
        assert_eq!(n("[1,\"<a>\"]"), "[1,\"\\u003ca\\u003e\"]");
    }
}
