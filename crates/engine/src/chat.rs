//! Chat prompt templates.
//!
//! Models ship a Jinja template in GGUF metadata (`tokenizer.chat_template`,
//! the same one Hugging Face uses). We render it with minijinja using the
//! settings `transformers` uses (trim_blocks, lstrip_blocks) plus the Python
//! string methods templates rely on, and with `tojson` working as Python's
//! `json.dumps` (the `tojson` filter below), as in `transformers` and llama.cpp.

use anyhow::{Context, Result};
use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde::{Deserialize, Serialize};

/// The function part of a tool call (Ollama's and OpenAI's shape).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ToolCallFunction {
    /// Function name.
    pub name: String,
    /// Arguments as a JSON object.
    #[serde(default)]
    pub arguments: serde_json::Value,
}

/// A tool call made by the model.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    /// Which function, with what arguments.
    pub function: ToolCallFunction,
}

/// A chat message as Ollama's `/api/chat` sends it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Message {
    /// `system`, `user`, `assistant` or `tool`.
    pub role: String,
    /// Text.
    #[serde(default)]
    pub content: String,
    /// The assistant's reasoning, for templates that render it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    /// Tool calls made by the assistant.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// For `tool` messages: the tool that produced the result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Base64 images (PNG, JPEG or WebP). Llama 3.2 Vision sees the image of
    /// the latest message that has one; other models reject images.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
}

impl Message {
    /// A message with just a role and text.
    pub fn new(role: &str, content: &str) -> Self {
        Message { role: role.into(), content: content.into(), ..Default::default() }
    }
}

/// A Jinja chat template (the GGUF's `tokenizer.chat_template`, else ChatML)
/// run by minijinja with the Python-compatible helpers models expect.
pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
    /// The template text.
    pub source: String,
}

/// ChatML, used when a model has no template.
const CHATML: &str = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

impl ChatTemplate {
    /// Compiles `source` (ChatML if `None`); `bos`/`eos` are exposed as
    /// `bos_token`/`eos_token`.
    pub fn new(source: Option<&str>, bos: &str, eos: &str) -> Result<Self> {
        let source = source.unwrap_or(CHATML).to_owned();
        let mut env = Environment::new();
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().expect("syntax config"),
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        minijinja_contrib::add_to_environment(&mut env);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |fmt: String| -> String { strftime_now(&fmt) });
        env.add_filter("tojson", tojson);
        env.add_template_owned("chat", source.clone()).context("parsing chat template")?;
        Ok(ChatTemplate { env, bos: bos.into(), eos: eos.into(), source })
    }

    /// Renders the conversation. `think` sets `enable_thinking` for models
    /// that support it. `tools` reach the template as Ollama passes them on
    /// to llama.cpp (see [`tool_value`]).
    pub fn render(
        &self,
        messages: &[Message],
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
        think: Option<bool>,
    ) -> Result<String> {
        let tmpl = self.env.get_template("chat")?;
        let msgs: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| {
                let mut v = serde_json::to_value(m).unwrap();
                // Templates read tool-call arguments as a mapping.
                if let Some(calls) = v.get_mut("tool_calls").and_then(|c| c.as_array_mut()) {
                    for c in calls {
                        c["type"] = "function".into();
                    }
                }
                v
            })
            .collect();
        let mut ctx = vec![
            ("messages", serde_value(&msgs)),
            ("add_generation_prompt", Value::from(add_generation_prompt)),
            ("bos_token", Value::from(self.bos.as_str())),
            ("eos_token", Value::from(self.eos.as_str())),
        ];
        if let Some(serde_json::Value::Array(t)) = tools.filter(|t| t.as_array().is_some_and(|a| !a.is_empty())) {
            ctx.push(("tools", t.iter().map(tool_value).collect()));
        }
        if let Some(th) = think {
            ctx.push(("enable_thinking", Value::from(th)));
        }
        tmpl.render(Value::from_pairs(ctx)).map_err(|e| anyhow::anyhow!("rendering chat template: {e:#}"))
    }
}

/// A tool definition as Ollama hands it to llama.cpp's server for a template
/// (its `api.Tool` marshalled to JSON), so a template that prints tools
/// with `tojson` writes what Ollama's would: `type`, then `function` with
/// `name`, `description` (if not empty) and `parameters` (`type`, `$defs`,
/// `items`, `required` (if not empty), `properties`, then any other schema
/// keywords sorted by name); each property `anyOf`, `type` (one type as a
/// string), `items`, `description`, `enum`, `properties`, `required`, then
/// other keywords sorted. Ollama keeps the request's order of the properties
/// themselves; vkllm's JSON values keep object keys sorted, so they come in
/// name order. Other keys of the tool and of `function` are dropped, as
/// Ollama drops them.
pub fn tool_value(t: &serde_json::Value) -> Value {
    let f = t.get("function").unwrap_or(&serde_json::Value::Null);
    let mut tool = vec![("type".to_owned(), Value::from(t.get("type").and_then(|v| v.as_str()).unwrap_or("")))];
    push_some(&mut tool, "items", t.get("items"));
    let mut func = vec![("name".to_owned(), Value::from(f.get("name").and_then(|v| v.as_str()).unwrap_or("")))];
    if let Some(d) = f.get("description").and_then(|v| v.as_str()).filter(|d| !d.is_empty()) {
        func.push(("description".to_owned(), Value::from(d)));
    }
    func.push(("parameters".to_owned(), parameters_value(f.get("parameters").unwrap_or(&serde_json::Value::Null))));
    tool.push(("function".to_owned(), Value::from_pairs(func)));
    Value::from_pairs(tool)
}

fn serde_value<T: Serialize>(v: &T) -> Value {
    Value::from(minijinja::value::Serde(v))
}

/// `Some` and not JSON `null` (Go's `omitempty` on an `any` field).
fn push_some(out: &mut Vec<(String, Value)>, key: &str, v: Option<&serde_json::Value>) {
    if let Some(v) = v.filter(|v| !v.is_null()) {
        out.push((key.to_owned(), serde_value(v)));
    }
}

/// `required` unless absent or empty.
fn push_required(out: &mut Vec<(String, Value)>, v: Option<&serde_json::Value>) {
    if let Some(serde_json::Value::Array(a)) = v.filter(|v| v.as_array().is_some_and(|a| !a.is_empty())) {
        out.push(("required".to_owned(), serde_value(a)));
    }
}

/// The keys of `v` not in `known`, sorted (Ollama's `marshalWithExtra`).
fn push_extra(out: &mut Vec<(String, Value)>, v: &serde_json::Value, known: &[&str]) {
    if let Some(o) = v.as_object() {
        // serde_json's maps are already sorted by key.
        for (k, val) in o.iter().filter(|(k, _)| !known.contains(&k.as_str())) {
            out.push((k.clone(), serde_value(val)));
        }
    }
}

/// A `properties` object (`null` if absent, as Ollama writes a missing one).
fn properties_value(v: Option<&serde_json::Value>) -> Value {
    match v.and_then(|v| v.as_object()) {
        Some(o) => Value::from_pairs(o.iter().map(|(k, p)| (k.clone(), property_value(p))).collect::<Vec<_>>()),
        None => Value::from(()),
    }
}

fn parameters_value(p: &serde_json::Value) -> Value {
    let mut out = vec![("type".to_owned(), Value::from(p.get("type").and_then(|v| v.as_str()).unwrap_or("")))];
    push_some(&mut out, "$defs", p.get("$defs"));
    push_some(&mut out, "items", p.get("items"));
    push_required(&mut out, p.get("required"));
    out.push(("properties".to_owned(), properties_value(p.get("properties"))));
    push_extra(&mut out, p, &["type", "$defs", "items", "required", "properties"]);
    Value::from_pairs(out)
}

fn property_value(p: &serde_json::Value) -> Value {
    let mut out = Vec::new();
    if let Some(serde_json::Value::Array(a)) = p.get("anyOf").filter(|v| v.as_array().is_some_and(|a| !a.is_empty())) {
        out.push(("anyOf".to_owned(), a.iter().map(property_value).collect()));
    }
    match p.get("type") {
        Some(serde_json::Value::Array(a)) if a.len() == 1 => out.push(("type".to_owned(), serde_value(&a[0]))),
        Some(serde_json::Value::Array(a)) if a.is_empty() => {}
        Some(t) if !t.is_null() => out.push(("type".to_owned(), serde_value(t))),
        _ => {}
    }
    push_some(&mut out, "items", p.get("items"));
    if let Some(d) = p.get("description").and_then(|v| v.as_str()).filter(|d| !d.is_empty()) {
        out.push(("description".to_owned(), Value::from(d)));
    }
    if let Some(serde_json::Value::Array(a)) = p.get("enum").filter(|v| v.as_array().is_some_and(|a| !a.is_empty())) {
        out.push(("enum".to_owned(), serde_value(a)));
    }
    if p.get("properties").is_some_and(|v| v.is_object()) {
        out.push(("properties".to_owned(), properties_value(p.get("properties"))));
    }
    push_required(&mut out, p.get("required"));
    push_extra(&mut out, p, &["anyOf", "type", "items", "description", "enum", "properties", "required"]);
    Value::from_pairs(out)
}

/// How [`tojson`] lays JSON out.
struct JsonStyle {
    ensure_ascii: bool,
    /// Per-level indentation; `None` writes everything on one line.
    indent: Option<String>,
    item_sep: String,
    key_sep: String,
    sort_keys: bool,
}

/// The `tojson` filter as `transformers` (through Python's `json.dumps`)
/// and llama.cpp's template engine run it: `tojson(value,
/// ensure_ascii=false, indent=none, separators=none, sort_keys=false)`, by
/// position in that order or by name (`ensure_ascii` defaults to false in
/// both, unlike `json.dumps` itself). Items are
/// separated by `", "` (`","` when indenting) and keys by `": "` unless
/// `separators` says otherwise; strings escape only `"`, `\` and control
/// characters (and everything outside ASCII with `ensure_ascii`). Templates
/// such as MiniCPM5's call `tojson(ensure_ascii=False)`, which minijinja's
/// own filter refuses; it would also escape `<`, `>`, `&` and `'` for HTML.
fn tojson(value: &Value, ensure_ascii: Option<Value>, indent: Option<Value>, kwargs: Kwargs) -> Result<Value, Error> {
    let ensure_ascii = match ensure_ascii {
        Some(v) => v,
        None => kwargs.get::<Option<Value>>("ensure_ascii")?.unwrap_or(Value::from(false)),
    };
    let indent = match indent {
        Some(v) => Some(v),
        None => kwargs.get::<Option<Value>>("indent")?,
    };
    let separators: Option<Value> = kwargs.get("separators")?;
    let sort_keys: Option<Value> = kwargs.get("sort_keys")?;
    kwargs.assert_all_used()?;
    let indent = match indent.filter(|v| !v.is_none() && !v.is_undefined()) {
        None => None,
        Some(v) if v.kind() == ValueKind::String => Some(v.as_str().unwrap_or("").to_owned()),
        // Python: `" " * n`, which is empty for n <= 0 (still one item per line).
        Some(v) => Some(" ".repeat(i64::try_from(v)?.max(0) as usize)),
    };
    let (mut item_sep, mut key_sep) = (if indent.is_some() { "," } else { ", " }.to_owned(), ": ".to_owned());
    if let Some(s) = separators.filter(|v| !v.is_none() && !v.is_undefined()) {
        let parts: Vec<Value> = s.try_iter()?.collect();
        if parts.len() != 2 {
            return Err(Error::new(ErrorKind::InvalidOperation, "tojson: separators must be a pair"));
        }
        item_sep = parts[0].as_str().unwrap_or(",").to_owned();
        key_sep = parts[1].as_str().unwrap_or(":").to_owned();
    }
    let style = JsonStyle { ensure_ascii: ensure_ascii.is_true(), indent, item_sep, key_sep, sort_keys: sort_keys.is_some_and(|v| v.is_true()) };
    let mut out = String::new();
    write_json(value, &style, 0, &mut out)?;
    Ok(Value::from_safe_string(out))
}

fn write_json(v: &Value, st: &JsonStyle, depth: usize, out: &mut String) -> Result<(), Error> {
    let newline = |out: &mut String, depth: usize| {
        if let Some(ind) = &st.indent {
            out.push('\n');
            for _ in 0..depth {
                out.push_str(ind);
            }
        }
    };
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number if v.is_integer() => out.push_str(&i128::try_from(v.clone())?.to_string()),
        ValueKind::Number => write_float(f64::try_from(v.clone())?, out),
        ValueKind::String => write_json_str(v.as_str().unwrap_or(""), st.ensure_ascii, out),
        ValueKind::Map => {
            let mut keys: Vec<Value> = v.try_iter()?.collect();
            if keys.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            if st.sort_keys {
                keys.sort_by(|a, b| a.to_string().cmp(&b.to_string()));
            }
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(&st.item_sep);
                }
                newline(out, depth + 1);
                // Python writes non-string keys as their string form.
                write_json_str(&k.as_str().map_or_else(|| k.to_string(), str::to_owned), st.ensure_ascii, out);
                out.push_str(&st.key_sep);
                write_json(&v.get_item(k)?, st, depth + 1, out)?;
            }
            newline(out, depth);
            out.push('}');
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = v.try_iter()?.collect();
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(&st.item_sep);
                }
                newline(out, depth + 1);
                write_json(item, st, depth + 1, out)?;
            }
            newline(out, depth);
            out.push(']');
        }
        _ => return Err(Error::new(ErrorKind::InvalidOperation, format!("tojson: cannot write a {} as JSON", v.kind()))),
    }
    Ok(())
}

/// A float as Python's `repr` writes it: always with a fraction or an
/// exponent (`1.0`, `1e+16`, `1.5e-07`), `NaN` and `Infinity` as
/// `json.dumps` writes them.
pub(crate) fn write_float(f: f64, out: &mut String) {
    if f.is_nan() {
        out.push_str("NaN");
    } else if f.is_infinite() {
        out.push_str(if f > 0.0 { "Infinity" } else { "-Infinity" });
    } else if f == 0.0 || (1e-4..1e16).contains(&f.abs()) {
        // The shortest digits that round-trip, as Python's repr picks them.
        let s = format!("{f}");
        out.push_str(&s);
        if !s.contains('.') {
            out.push_str(".0");
        }
    } else {
        // Python switches to an exponent outside [1e-4, 1e16): `1e+16`, `1.5e-07`.
        let s = format!("{f:e}");
        let (mant, exp) = s.split_once('e').unwrap_or((&s, "0"));
        let exp: i32 = exp.parse().unwrap_or(0);
        out.push_str(mant);
        out.push_str(&format!("e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs()));
    }
}

/// A JSON string: `"` and `\\` escaped, `\n` `\r` `\t` `\b` `\f` by name,
/// other control characters (and, with `ascii`, anything past `~`) as `\uXXXX`.
pub(crate) fn write_json_str(s: &str, ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (ascii && (c as u32) > 0x7e) => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `strftime` subset used by templates (LLaMA 3.x puts today's date in the system prompt).
fn strftime_now(fmt: &str) -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let days = secs.div_euclid(86400);
    // Civil-from-days (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let month = MONTHS[(m - 1) as usize];
    let mut out = String::new();
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('m') => out.push_str(&format!("{m:02}")),
            Some('Y') => out.push_str(&y.to_string()),
            Some('y') => out.push_str(&format!("{:02}", y % 100)),
            Some('b') => out.push_str(&month[..3]),
            Some('B') => out.push_str(month),
            Some('%') => out.push('%'),
            Some(o) => {
                out.push('%');
                out.push(o);
            }
            None => out.push('%'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_fallback() {
        let t = ChatTemplate::new(None, "", "").unwrap();
        let s = t.render(&[Message::new("user", "hi")], None, true, None).unwrap();
        assert_eq!(s, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn python_methods_and_exceptions() {
        let src = "{% if messages[0].role != 'user' %}{{ raise_exception('bad') }}{% endif %}{{ messages[0].content.strip().upper() }}";
        let t = ChatTemplate::new(Some(src), "", "").unwrap();
        assert_eq!(t.render(&[Message::new("user", "  hi ")], None, false, None).unwrap(), "HI");
        assert!(t.render(&[Message::new("system", "x")], None, false, None).is_err());
    }

    /// `tojson` writes what Python's `json.dumps` writes, as llama.cpp's and
    /// Hugging Face's template engines do (expected strings from Python's
    /// `json.dumps` with the same arguments).
    #[test]
    fn tojson_like_python() {
        let render = |src: &str| ChatTemplate::new(Some(src), "", "").unwrap().render(&[], None, false, None).unwrap();
        let v = "{'b': 1, 'a': [1.5, 2.0, 1e20, 1e-5, true, none, 'é<>&\n'], 'c': {}, 'd': []}";
        assert_eq!(
            render(&format!("{{{{ {v} | tojson(ensure_ascii=true, sort_keys=true) }}}}")),
            r#"{"a": [1.5, 2.0, 1e+20, 1e-05, true, null, "\u00e9<>&\n"], "b": 1, "c": {}, "d": []}"#
        );
        // ensure_ascii defaults to false, as in transformers' and llama.cpp's filter.
        assert_eq!(
            render(&format!("{{{{ {v} | tojson(sort_keys=true) }}}}")),
            r#"{"a": [1.5, 2.0, 1e+20, 1e-05, true, null, "é<>&\n"], "b": 1, "c": {}, "d": []}"#
        );
        assert_eq!(render("{{ [1, {'a': 2}, []] | tojson(indent=2) }}"), "[\n  1,\n  {\n    \"a\": 2\n  },\n  []\n]");
        assert_eq!(render("{{ [1, {'a': 2}] | tojson(separators=(',', ':')) }}"), "[1,{\"a\":2}]");
        assert_eq!(render("{{ 'x' | tojson(false) }}"), "\"x\"");
        assert!(ChatTemplate::new(Some("{{ 1 | tojson(bogus=1) }}"), "", "").unwrap().render(&[], None, false, None).is_err());
    }

    /// Tools go to templates in the key order of Ollama's `api.Tool`.
    #[test]
    fn tool_key_order() {
        let t = serde_json::json!({"function": {"parameters": {"properties": {"x": {"description": "d", "type": "string"}}, "type": "object", "required": ["x"]},
            "name": "f", "description": "D"}, "type": "function"});
        let src = "{{ tools[0] | tojson }}";
        let out = ChatTemplate::new(Some(src), "", "").unwrap().render(&[], Some(&serde_json::json!([t])), false, None).unwrap();
        assert_eq!(
            out,
            r#"{"type": "function", "function": {"name": "f", "description": "D", "parameters": {"type": "object", "required": ["x"], "properties": {"x": {"type": "string", "description": "d"}}}}}"#
        );
    }
}
