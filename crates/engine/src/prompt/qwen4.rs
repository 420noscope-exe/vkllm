//! Ollama's built-in `qwen4` prompt renderer (Qwen 4 models; Ollama renders
//! them in code, `model/renderers/qwen4.go`, MIT licence), ported.
//!
//! ChatML turns behind a system turn that always comes first and says
//! `Reasoning effort is set to {effort}.` (then the tool list, if any):
//! `think` picks the effort, `high` by default, `false` → `off`, and the
//! strings `off`, `low`, `high` and `xhigh` as given (anything else is
//! `high`). Caller system messages follow as ordinary turns. Assistant turns
//! are `<think>{reasoning}</think>{content}` (both stripped, the think block
//! present even when empty) followed by their tool calls as
//! Qwen3-Coder-style XML (`<tool_call>\n<function=NAME>\n<parameter=ARG>\n
//! value\n</parameter>\n</function>\n</tool_call>`, string values verbatim,
//! others as Python-style JSON). Tool results are `tool` turns. The prompt
//! ends `<|im_start|>assistant\n<think>`, closed right away
//! (`<think></think>`) when the effort is `off`; a conversation that ends in
//! an assistant turn leaves that turn open instead (prefill).
//!
//! A message's images are placed with Ollama's image tags (as its server
//! renders them, `RenderImgTags`; see [`super::render_image_tags`]), which
//! [`super::encode_prompt`] turns into the images' placeholders.
//!
//! Differences from Ollama: vkllm's messages carry no tool-call ids, so tool
//! results keep their input order (Ollama sorts a run of them into the
//! order of the calls when every result names its call), and object keys are
//! listed in key order (Ollama keeps the request's order).

use serde_json::Value;

use super::{Think, render_image_tags};
use crate::chat::Message;

const TOOL_PREAMBLE: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOL_POSTAMBLE: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n\
<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

/// What `/api/show`-style consumers and capability checks see as this
/// format's "template": a description that names its markers.
pub(super) fn source() -> String {
    "Ollama renderer qwen4 (built in): <|im_start|>system\\nReasoning effort is set to {effort}.{tools}<|im_end|>\\n\
<|im_start|>{role}\\n{content}<|im_end|>\\n… <|im_start|>assistant\\n<think>"
        .to_owned()
}

/// The reasoning effort a `think` setting asks for.
pub(super) fn effort(think: Option<&Think>) -> &str {
    match think {
        None | Some(Think::On) => "high",
        Some(Think::Off) => "off",
        Some(Think::Level(l)) if matches!(l.as_str(), "off" | "low" | "high" | "xhigh") => l,
        Some(Think::Level(_)) => "high",
    }
}

/// Renders `messages` (and `tools`, an array of OpenAI-style function tools)
/// up to where the assistant's reply starts (see the module docs).
pub(super) fn render(messages: &[Message], tools: Option<&Value>, think: Option<&Think>) -> String {
    let effort = effort(think);
    let tools: &[Value] = match tools {
        Some(Value::Array(a)) => a,
        _ => &[],
    };
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if !tools.is_empty() {
        out.push_str("\n\n");
        out.push_str(TOOL_PREAMBLE);
        for t in tools {
            out.push_str(&ordered_json(&tool_value(t)));
            out.push('\n');
        }
        out.push_str(TOOL_POSTAMBLE);
    }
    out.push_str("<|im_end|>\n");

    let role = |m: &Message| if m.role == "developer" { "system".to_owned() } else { m.role.clone() };
    let open_turn = messages.last().is_some_and(|m| role(m) == "assistant");
    let mut offset = 0;
    for (i, m) in messages.iter().enumerate() {
        let content = render_image_tags(&m.content, m.images.len(), offset);
        offset += m.images.len();
        match role(m).as_str() {
            "assistant" => {
                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(strip(m.thinking.as_deref().unwrap_or("")));
                out.push_str("</think>");
                out.push_str(strip(&content));
                for c in &m.tool_calls {
                    out.push_str(&format!("<tool_call>\n<function={}>\n", c.function.name));
                    if let Value::Object(args) = &c.function.arguments {
                        for (name, v) in args {
                            let text = match v {
                                Value::String(s) => s.clone(),
                                v => python_json(v),
                            };
                            out.push_str(&format!("<parameter={name}>\n{text}\n</parameter>\n"));
                        }
                    }
                    out.push_str("</function>\n</tool_call>");
                }
                if i + 1 < messages.len() {
                    out.push_str("<|im_end|>\n");
                }
            }
            "tool" => out.push_str(&format!("<|im_start|>tool\n{content}\n<|im_end|>\n")),
            r => out.push_str(&format!("<|im_start|>{r}\n{content}<|im_end|>\n")),
        }
    }
    if !open_turn {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }
    out
}

/// Python's `str.strip()`: whitespace and U+001C..U+001F.
fn strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// A tool as Ollama's `api.Tool` serialises it: `type` then `function`
/// (`name`, `description` if any, `parameters` with `type`, `$defs`,
/// `items`, `required`, `properties` first), as an ordered list of pairs.
pub(super) fn tool_value(t: &Value) -> Ordered {
    let f = t.get("function").unwrap_or(t);
    let mut func = vec![("name".to_owned(), Ordered::Plain(f.get("name").cloned().unwrap_or(Value::String(String::new()))))];
    if let Some(d) = f.get("description").filter(|d| d.as_str().is_some_and(|s| !s.is_empty())) {
        func.push(("description".to_owned(), Ordered::Plain(d.clone())));
    }
    let params = f.get("parameters").cloned().unwrap_or(Value::Null);
    func.push(("parameters".to_owned(), ordered(&params, &["type", "$defs", "items", "required", "properties"], true)));
    let ty = t.get("type").cloned().unwrap_or_else(|| Value::String("function".into()));
    Ordered::Object(vec![("type".to_owned(), Ordered::Plain(ty)), ("function".to_owned(), Ordered::Object(func))])
}

/// A JSON object with some keys first (in `first` order, absent ones
/// skipped), the rest after in key order; with `props`, the values of its
/// `properties` object are tool properties, ordered like Ollama's
/// `ToolProperty` (`anyOf`, `type`, `items`, `description`, `enum`,
/// `properties`, `required`).
fn ordered(v: &Value, first: &[&str], props: bool) -> Ordered {
    const PROP_KEYS: &[&str] = &["anyOf", "type", "items", "description", "enum", "properties", "required"];
    let Value::Object(m) = v else { return Ordered::Plain(v.clone()) };
    let mut keys: Vec<&String> = first.iter().filter_map(|k| m.get_key_value(*k).map(|(k, _)| k)).collect();
    keys.extend(m.keys().filter(|k| !first.contains(&k.as_str())));
    let pairs = keys
        .into_iter()
        .map(|k| {
            let v = &m[k];
            let o = match (k.as_str(), v) {
                ("properties", Value::Object(ps)) if props => {
                    Ordered::Object(ps.iter().map(|(name, p)| (name.clone(), property(p, PROP_KEYS))).collect())
                }
                _ => Ordered::Plain(v.clone()),
            };
            (k.clone(), o)
        })
        .collect();
    Ordered::Object(pairs)
}

/// A tool property: its keys in Ollama's order, a one-element type list as
/// a plain string, nested properties ordered the same way.
fn property(p: &Value, keys: &[&str]) -> Ordered {
    let Value::Object(m) = p else { return Ordered::Plain(p.clone()) };
    let mut m = m.clone();
    if let Some(Value::Array(tys)) = m.get("type")
        && tys.len() == 1
    {
        let t = tys[0].clone();
        m.insert("type".into(), t);
    }
    ordered(&Value::Object(m), keys, true)
}

/// JSON whose object keys keep a chosen order.
pub(super) enum Ordered {
    Plain(Value),
    Object(Vec<(String, Ordered)>),
}

/// Python's `json.dumps(v, ensure_ascii=False)`: `", "` and `": "` separators.
fn python_json(v: &Value) -> String {
    ordered_json(&Ordered::Plain(v.clone()))
}

/// [`python_json`] with chosen key orders.
pub(super) fn ordered_json(v: &Ordered) -> String {
    let mut out = String::new();
    write_json(v, &mut out);
    out
}

fn write_json(v: &Ordered, out: &mut String) {
    match v {
        Ordered::Object(pairs) => {
            out.push('{');
            for (i, (k, v)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push_str(": ");
                write_json(v, out);
            }
            out.push('}');
        }
        Ordered::Plain(Value::Array(a)) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(&Ordered::Plain(x.clone()), out);
            }
            out.push(']');
        }
        Ordered::Plain(Value::Object(m)) => {
            let pairs = m.iter().map(|(k, v)| (k.clone(), Ordered::Plain(v.clone()))).collect();
            write_json(&Ordered::Object(pairs), out);
        }
        Ordered::Plain(v) => out.push_str(&v.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{ToolCall, ToolCallFunction};

    #[test]
    fn plain_chat_and_effort() {
        let msgs = [Message::new("system", "Be brief."), Message::new("user", "Hi")];
        assert_eq!(
            render(&msgs, None, None),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n\
<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        let off = render(&msgs, None, Some(&Think::Off));
        assert!(off.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"), "{off}");
        assert!(off.ends_with("<|im_start|>assistant\n<think></think>"), "{off}");
        assert!(render(&msgs, None, Some(&Think::Level("xhigh".into()))).contains("set to xhigh."));
        assert!(render(&msgs, None, Some(&Think::Level("medium".into()))).contains("set to high."));
    }

    #[test]
    fn history_tools_and_results() {
        let mut a1 = Message::new("assistant", " Hello! ");
        a1.thinking = Some("\ngreet\n".into());
        let mut call = Message::new("assistant", "");
        call.tool_calls.push(ToolCall {
            function: ToolCallFunction { name: "weather".into(), arguments: serde_json::json!({"city": "Oslo", "days": 2}) },
        });
        let msgs = [Message::new("user", "Hi"), a1, Message::new("user", "Weather?"), call, Message::new("tool", "{\"t\":3}")];
        let tools = serde_json::json!([{"type": "function", "function": {"name": "weather", "description": "Forecast",
            "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string", "description": "City"}}}}}]);
        let out = render(&msgs, Some(&tools), None);
        assert!(out.starts_with(
            "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n\
{\"type\": \"function\", \"function\": {\"name\": \"weather\", \"description\": \"Forecast\", \"parameters\": \
{\"type\": \"object\", \"required\": [\"city\"], \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City\"}}}}}\n</tools>"
        ), "{out}");
        assert!(out.contains("<|im_start|>assistant\n<think>greet</think>Hello!<|im_end|>\n"), "{out}");
        assert!(out.contains(
            "<|im_start|>assistant\n<think></think><tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n\
<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n{\"t\":3}\n<|im_end|>\n"
        ), "{out}");
        assert!(out.ends_with("<|im_start|>assistant\n<think>"));
    }

    #[test]
    fn prefill_leaves_the_last_turn_open() {
        let msgs = [Message::new("user", "Hi"), Message::new("assistant", "Sure")];
        assert!(render(&msgs, None, None).ends_with("<|im_start|>assistant\n<think></think>Sure"));
    }
}
