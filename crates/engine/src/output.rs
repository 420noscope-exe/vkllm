//! Post-processing of generated text: splitting `<think>` reasoning from the
//! answer, pulling tool calls out of the common formats models use,
//! gpt-oss's "harmony" channels, Gemma 4's and Ergo's control tokens, and
//! MiniCPM5's XML tool calls.

use crate::chat::{ToolCall, ToolCallFunction};
use serde_json::Value;

/// Holds back the end of `buf` that could be the start of `tag`.
fn partial_suffix(buf: &str, tag: &str) -> usize {
    (1..tag.len().min(buf.len() + 1))
        .rev()
        .find(|&n| buf.is_char_boundary(buf.len() - n) && tag.starts_with(&buf[buf.len() - n..]))
        .unwrap_or(0)
}

#[derive(Debug, PartialEq)]
enum ThinkState {
    Start,
    Thinking,
    Content,
}

/// Splits `<think>...</think>` reasoning from the answer as text streams in.
pub struct ThinkSplitter {
    state: ThinkState,
    buf: String,
    open: &'static str,
    close: &'static str,
    /// Drop whitespace at the start of the next section (after a tag).
    trim_next: bool,
}

impl ThinkSplitter {
    /// `in_thinking`: the prompt already opened the think block.
    pub fn new(in_thinking: bool) -> Self {
        ThinkSplitter {
            state: if in_thinking { ThinkState::Thinking } else { ThinkState::Start },
            buf: String::new(),
            open: "<think>",
            close: "</think>",
            trim_next: true,
        }
    }

    /// Returns (thinking, content) text that is ready.
    pub fn push(&mut self, s: &str) -> (String, String) {
        self.buf.push_str(s);
        let mut thinking = String::new();
        let mut content = String::new();
        loop {
            match self.state {
                ThinkState::Start => {
                    let t = self.buf.trim_start();
                    if t.is_empty() {
                        return (thinking, content);
                    }
                    if let Some(rest) = t.strip_prefix(self.open) {
                        self.buf = rest.to_owned();
                        self.state = ThinkState::Thinking;
                        self.trim_next = true;
                    } else if self.open.starts_with(t) {
                        return (thinking, content);
                    } else {
                        self.state = ThinkState::Content;
                    }
                }
                ThinkState::Thinking => {
                    if self.trim_next {
                        let t = self.buf.trim_start();
                        if t.is_empty() {
                            self.buf.clear();
                            return (thinking, content);
                        }
                        self.buf = t.to_owned();
                        self.trim_next = false;
                    }
                    if let Some(i) = self.buf.find(self.close) {
                        thinking.push_str(&self.buf[..i]);
                        self.buf = self.buf[i + self.close.len()..].to_owned();
                        self.state = ThinkState::Content;
                        self.trim_next = true;
                        continue;
                    }
                    let hold = partial_suffix(&self.buf, self.close);
                    let cut = self.buf.len() - hold;
                    thinking.push_str(&self.buf[..cut]);
                    self.buf.drain(..cut);
                    return (thinking, content);
                }
                ThinkState::Content => {
                    if self.trim_next {
                        let t = self.buf.trim_start().to_owned();
                        if t.is_empty() {
                            self.buf.clear();
                            return (thinking, content);
                        }
                        self.buf = t;
                        self.trim_next = false;
                    }
                    content.push_str(&self.buf);
                    self.buf.clear();
                    return (thinking, content);
                }
            }
        }
    }

    /// Flushes held-back text as (thinking, content).
    pub fn finish(&mut self) -> (String, String) {
        let rest = std::mem::take(&mut self.buf);
        match self.state {
            ThinkState::Thinking => (rest, String::new()),
            _ => (String::new(), rest),
        }
    }
}

const TOOL_OPENERS: &[&str] = &["<tool_call>", "[TOOL_CALLS]", "<|python_tag|>", "<function_call>", "```json", "{", "["];

/// Holds back text that looks like a tool call and parses it at the end.
pub struct ToolSplitter {
    buf: String,
    /// Text seen so far is plain content.
    content_mode: bool,
    tool_mode: bool,
}

impl ToolSplitter {
    /// A splitter that hasn't seen any text yet.
    pub fn new() -> Self {
        ToolSplitter { buf: String::new(), content_mode: false, tool_mode: false }
    }

    /// Returns content that is safe to emit now.
    pub fn push(&mut self, s: &str) -> String {
        self.buf.push_str(s);
        if self.tool_mode {
            return String::new();
        }
        if !self.content_mode {
            let t = self.buf.trim_start();
            if t.is_empty() {
                return String::new();
            }
            if TOOL_OPENERS.iter().any(|o| t.starts_with(o)) {
                self.tool_mode = true;
                return String::new();
            }
            if TOOL_OPENERS.iter().any(|o| o.starts_with(t)) {
                return String::new();
            }
            self.content_mode = true;
        }
        // Content so far; a <tool_call> may still start mid-text.
        if let Some(i) = self.buf.find("<tool_call>") {
            let out = self.buf[..i].to_owned();
            self.buf.drain(..i);
            self.tool_mode = true;
            return out;
        }
        let hold = partial_suffix(&self.buf, "<tool_call>");
        let cut = self.buf.len() - hold;
        let out = self.buf[..cut].to_owned();
        self.buf.drain(..cut);
        out
    }

    /// Parses any held-back tool calls. Returns (remaining content, calls).
    pub fn finish(&mut self) -> (String, Vec<ToolCall>) {
        let text = std::mem::take(&mut self.buf);
        if !self.tool_mode {
            return (text, Vec::new());
        }
        let calls = parse_tool_calls(&text);
        if calls.is_empty() { (text, calls) } else { (String::new(), calls) }
    }
}

impl Default for ToolSplitter {
    fn default() -> Self {
        Self::new()
    }
}

fn call_from(v: &Value) -> Option<ToolCall> {
    let f = v.get("function").filter(|f| f.is_object()).unwrap_or(v);
    let name = f.get("name")?.as_str()?.to_owned();
    let mut args = f.get("arguments").or_else(|| f.get("parameters")).cloned().unwrap_or(Value::Object(Default::default()));
    if let Value::String(s) = &args {
        args = serde_json::from_str(s).unwrap_or(Value::String(s.clone()));
    }
    Some(ToolCall { function: ToolCallFunction { name, arguments: args } })
}

/// Every JSON value embedded in `s`, in order.
fn json_values(s: &str) -> Vec<Value> {
    let mut out = Vec::new();
    let mut i = 0;
    let b = s.as_bytes();
    while i < b.len() {
        if b[i] == b'{' || b[i] == b'[' {
            let mut de = serde_json::Deserializer::from_str(&s[i..]).into_iter::<Value>();
            if let Some(Ok(v)) = de.next() {
                i += de.byte_offset();
                out.push(v);
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Extracts tool calls from text in the formats models use (`<tool_call>`
/// tags around JSON or around Qwen3-Coder-style XML (`<function=NAME>` with
/// `<parameter=ARG>` blocks; Nemotron-H), `[TOOL_CALLS]`, `<|python_tag|>`,
/// fenced or bare JSON objects and arrays with `name` and `arguments`/`parameters`).
pub fn parse_tool_calls(text: &str) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let push_value = |v: Value, calls: &mut Vec<ToolCall>| match v {
        Value::Array(a) => calls.extend(a.iter().filter_map(call_from)),
        v => calls.extend(call_from(&v)),
    };
    if text.contains("<tool_call>") {
        for part in text.split("<tool_call>").skip(1) {
            let body = part.split("</tool_call>").next().unwrap_or(part);
            if body.contains("<function=") {
                calls.extend(xml_function_calls(body));
                continue;
            }
            for v in json_values(body) {
                push_value(v, &mut calls);
            }
        }
        return calls;
    }
    let body = text
        .trim()
        .trim_start_matches("[TOOL_CALLS]")
        .trim_start_matches("<|python_tag|>")
        .trim_start_matches("<function_call>")
        .trim_start_matches("```json")
        .trim_end_matches("```");
    for v in json_values(body) {
        push_value(v, &mut calls);
    }
    calls
}

/// Calls written as `<function=NAME>` followed by `<parameter=ARG>\nvalue\n</parameter>`
/// blocks up to `</function>`. A value that reads as JSON other than a
/// string (a number, `true`, an object, ...) becomes that; anything else stays text.
fn xml_function_calls(body: &str) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    for f in body.split("<function=").skip(1) {
        let Some(gt) = f.find('>') else { continue };
        let name = f[..gt].trim().to_owned();
        let inner = f[gt + 1..].split("</function>").next().unwrap_or("");
        let mut args = serde_json::Map::new();
        for p in inner.split("<parameter=").skip(1) {
            let Some(gt) = p.find('>') else { continue };
            let key = p[..gt].trim().to_owned();
            let raw = p[gt + 1..].split("</parameter>").next().unwrap_or("");
            let raw = raw.strip_prefix('\n').unwrap_or(raw);
            let raw = raw.strip_suffix('\n').unwrap_or(raw);
            let value = match serde_json::from_str::<Value>(raw.trim()) {
                Ok(Value::String(_)) | Err(_) => Value::String(raw.to_owned()),
                Ok(v) => v,
            };
            args.insert(key, value);
        }
        if !name.is_empty() {
            calls.push(ToolCall { function: ToolCallFunction { name, arguments: Value::Object(args) } });
        }
    }
    calls
}

/// MiniCPM5's tool calls, read as llama.cpp's MiniCPM5 chat format does:
/// text up to the first `<function` is content, then one or more
/// `<function name="NAME"><param name="ARG">value</param>...</function>`
/// (whitespace between tags allowed). A value may be wrapped in
/// `<![CDATA[...]]>` to hold `<`, `&` or `</param>`; its inner text is used.
/// A parameter whose schema allows a string (llama.cpp's `may_be_string`:
/// type `string`, a string `const` or `enum` value, or an `anyOf`/`oneOf`
/// branch that allows one) keeps its text as is, other parameters are read
/// as JSON (text that isn't JSON stays a string). Where llama.cpp would
/// reject output with a grammar (unknown tools or parameters, text after
/// the calls), this keeps what it can: unknown parameters are read as
/// JSON when they parse, trailing text and anything that doesn't parse as
/// a call go to the content.
pub struct MiniCpm5Tools {
    buf: String,
    /// A `<function` was seen: everything from there is held back.
    calls: bool,
    /// The request's tool definitions (Ollama/OpenAI `{"type": "function", "function": {...}}`).
    schemas: Vec<Value>,
}

const MINICPM5_CALL: &str = "<function";

impl MiniCpm5Tools {
    /// A splitter for a request with these tool definitions.
    pub fn new(schemas: Vec<Value>) -> Self {
        MiniCpm5Tools { buf: String::new(), calls: false, schemas }
    }

    /// Returns content that is safe to emit now.
    pub fn push(&mut self, s: &str) -> String {
        self.buf.push_str(s);
        if self.calls {
            return String::new();
        }
        if let Some(i) = self.buf.find(MINICPM5_CALL) {
            self.calls = true;
            let out = self.buf[..i].to_owned();
            self.buf.drain(..i);
            return out;
        }
        let cut = self.buf.len() - partial_suffix(&self.buf, MINICPM5_CALL);
        let out = self.buf[..cut].to_owned();
        self.buf.drain(..cut);
        out
    }

    /// Parses the held-back calls. Returns (remaining content, calls).
    pub fn finish(&mut self) -> (String, Vec<ToolCall>) {
        let text = std::mem::take(&mut self.buf);
        if !self.calls {
            return (text, Vec::new());
        }
        let mut calls = Vec::new();
        let mut rest = text.as_str();
        while let Some((call, after)) = self.parse_call(rest.trim_start()) {
            calls.push(call);
            rest = after;
        }
        if calls.is_empty() {
            return (text, calls);
        }
        let rest = rest.trim_start();
        (rest.to_owned(), calls)
    }

    /// One `<function ...>...</function>` at the start of `s`, and the text after it.
    fn parse_call<'a>(&self, s: &'a str) -> Option<(ToolCall, &'a str)> {
        let s = s.strip_prefix("<function name=\"")?;
        let q = s.find("\">")?;
        let name = &s[..q];
        let mut s = &s[q + 2..];
        let params = self.parameters(name);
        let mut args = serde_json::Map::new();
        loop {
            s = s.trim_start();
            if let Some(after) = s.strip_prefix("</function>") {
                let call = ToolCall { function: ToolCallFunction { name: name.to_owned(), arguments: Value::Object(args) } };
                return Some((call, after));
            }
            s = s.strip_prefix("<param name=\"")?;
            let q = s.find("\">")?;
            let key = &s[..q];
            s = &s[q + 2..];
            let raw = if let Some(inner) = s.strip_prefix("<![CDATA[") {
                let end = inner.find("]]></param>")?;
                s = &inner[end + "]]></param>".len()..];
                &inner[..end]
            } else {
                let end = s.find("</param>")?;
                let raw = &s[..end];
                s = &s[end + "</param>".len()..];
                raw
            };
            let schema = params.and_then(|p| p.get(key));
            let value = match schema {
                Some(sc) if may_be_string(sc, self.root(name), 0) => Value::String(raw.to_owned()),
                _ => serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_owned())),
            };
            args.insert(key.to_owned(), value);
        }
    }

    /// The `parameters` schema of tool `name`.
    fn root(&self, name: &str) -> Option<&Value> {
        self.schemas
            .iter()
            .map(|t| t.get("function").unwrap_or(t))
            .find(|f| f.get("name").and_then(Value::as_str) == Some(name))
            .and_then(|f| f.get("parameters"))
    }

    /// The `properties` of tool `name`'s parameters.
    fn parameters(&self, name: &str) -> Option<&serde_json::Map<String, Value>> {
        self.root(name)?.get("properties")?.as_object()
    }
}

/// llama.cpp's `may_be_string`: whether a JSON schema admits a string, so
/// that a MiniCPM5 parameter value is taken as raw text. `root` resolves
/// local `$ref`s (`#/$defs/...`, `#/definitions/...`).
fn may_be_string(s: &Value, root: Option<&Value>, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(o) = s.as_object() else { return false };
    let any_branch = |v: &Value| v.as_array().is_some_and(|a| a.iter().any(|c| may_be_string(c, root, depth + 1)));
    if let Some(r) = o.get("$ref").and_then(Value::as_str) {
        let target = r.strip_prefix("#/").and_then(|path| path.split('/').try_fold(root?, |v, k| v.get(k)));
        return target.is_some_and(|t| may_be_string(t, root, depth + 1));
    }
    if !o.contains_key("properties") {
        if let Some(alts) = o.get("oneOf").or_else(|| o.get("anyOf")) {
            return any_branch(alts);
        }
    }
    let ty = o.get("type");
    if let Some(Value::Array(types)) = ty {
        return types.iter().any(|t| {
            let mut alt = o.clone();
            alt.insert("type".into(), t.clone());
            may_be_string(&Value::Object(alt), root, depth + 1)
        });
    }
    if let Some(c) = o.get("const") {
        return c.is_string();
    }
    if let Some(e) = o.get("enum") {
        return e.as_array().is_some_and(|a| a.iter().any(Value::is_string));
    }
    let all_of = || {
        // Every branch must allow a string; one that constrains nothing doesn't count.
        let mut any = false;
        for c in o.get("allOf").and_then(Value::as_array).into_iter().flatten() {
            if schema_is_any(c) {
                continue;
            }
            if !may_be_string(c, root, depth + 1) {
                return false;
            }
            any = true;
        }
        any
    };
    let has_properties = o.contains_key("properties") || o.get("additionalProperties").is_some_and(|a| a != &Value::Bool(true));
    match ty.and_then(Value::as_str).unwrap_or("") {
        "" => {
            if has_properties {
                false
            } else if o.contains_key("allOf") {
                all_of()
            } else if o.contains_key("items") || o.contains_key("prefixItems") {
                false
            } else {
                ["pattern", "minLength", "maxLength", "format"].iter().any(|k| o.contains_key(*k))
            }
        }
        "string" => !o.contains_key("allOf") || all_of(),
        "object" => !has_properties && o.contains_key("allOf") && all_of(),
        _ => false,
    }
}

/// Whether a schema constrains nothing (llama.cpp builds it as "any").
fn schema_is_any(s: &Value) -> bool {
    match s {
        Value::Bool(b) => *b,
        Value::Object(o) => {
            const KEYS: &[&str] = &[
                "$ref", "oneOf", "anyOf", "allOf", "type", "const", "enum", "properties", "items", "prefixItems", "pattern", "minLength",
                "maxLength", "format",
            ];
            !KEYS.iter().any(|k| o.contains_key(*k)) && o.get("additionalProperties").is_none_or(|a| a == &Value::Bool(true))
        }
        _ => false,
    }
}

/// Parses gpt-oss "harmony" output (generated with special tokens shown):
/// `<|channel|>analysis<|message|>…<|end|>` is reasoning, `final` is the
/// answer, and a message addressed `to=functions.NAME` is a tool call.
pub struct Harmony {
    buf: String,
    in_message: bool,
    channel: String,
    recipient: Option<String>,
    args: String,
    calls: Vec<ToolCall>,
}

const HARMONY_ENDS: &[&str] = &["<|end|>", "<|call|>", "<|return|>", "<|start|>"];

impl Harmony {
    /// A parser at the start of the output.
    pub fn new() -> Self {
        Harmony { buf: String::new(), in_message: false, channel: String::new(), recipient: None, args: String::new(), calls: Vec::new() }
    }

    fn parse_header(&mut self, h: &str) {
        let word = |after: &str| -> Option<String> {
            let rest = &h[h.find(after)? + after.len()..];
            let end = rest.find(|c: char| c.is_whitespace() || c == '<').unwrap_or(rest.len());
            Some(rest[..end].trim().to_owned()).filter(|w| !w.is_empty())
        };
        self.channel = word("<|channel|>").unwrap_or_default();
        self.recipient = word("to=");
    }

    fn emit(&mut self, text: &str, thinking: &mut String, content: &mut String) {
        if self.recipient.is_some() {
            self.args.push_str(text);
        } else if self.channel == "analysis" {
            thinking.push_str(text);
        } else {
            content.push_str(text);
        }
    }

    fn end_message(&mut self) {
        if let Some(r) = self.recipient.take() {
            let args = std::mem::take(&mut self.args);
            let arguments = serde_json::from_str(args.trim()).unwrap_or(Value::String(args));
            let name = r.strip_prefix("functions.").unwrap_or(&r).to_owned();
            self.calls.push(ToolCall { function: ToolCallFunction { name, arguments } });
        }
        self.in_message = false;
    }

    /// Returns (thinking, content) ready to show.
    pub fn push(&mut self, s: &str) -> (String, String) {
        self.buf.push_str(s);
        let mut thinking = String::new();
        let mut content = String::new();
        loop {
            if !self.in_message {
                let Some(i) = self.buf.find("<|message|>") else {
                    // Headers are short; anything long without one is plain text.
                    if self.buf.len() > 512 && !self.buf.contains("<|") {
                        content.push_str(&std::mem::take(&mut self.buf));
                    }
                    break;
                };
                let header = self.buf[..i].to_owned();
                self.parse_header(&header);
                self.buf.drain(..i + "<|message|>".len());
                self.in_message = true;
                continue;
            }
            let end = HARMONY_ENDS.iter().filter_map(|t| self.buf.find(t).map(|i| (i, *t))).min();
            if let Some((i, tag)) = end {
                let text = self.buf[..i].to_owned();
                self.emit(&text, &mut thinking, &mut content);
                // `<|start|>` begins the next header; keep it for parsing.
                let skip = if tag == "<|start|>" { i } else { i + tag.len() };
                self.buf.drain(..skip);
                self.end_message();
                continue;
            }
            let hold = HARMONY_ENDS.iter().map(|t| partial_suffix(&self.buf, t)).max().unwrap_or(0);
            let cut = self.buf.len() - hold;
            let text = self.buf[..cut].to_owned();
            self.emit(&text, &mut thinking, &mut content);
            self.buf.drain(..cut);
            break;
        }
        (thinking, content)
    }

    /// Flushes held-back text as (thinking, content) and returns the tool calls.
    pub fn finish(&mut self) -> (String, String, Vec<ToolCall>) {
        let mut thinking = String::new();
        let mut content = String::new();
        if self.in_message {
            let rest = std::mem::take(&mut self.buf);
            self.emit(&rest, &mut thinking, &mut content);
            self.end_message();
        }
        (thinking, content, std::mem::take(&mut self.calls))
    }
}

impl Default for Harmony {
    fn default() -> Self {
        Self::new()
    }
}

/// Parses Gemma 4 output (generated with special tokens shown):
/// `<|channel>thought\n…<channel|>` is reasoning, `<|tool_call>call:NAME{…}<tool_call|>`
/// is a tool call (arguments in Gemma's notation, see [`gemma4_args`]), and
/// everything else is the answer.
pub struct Gemma4 {
    buf: String,
    state: GemmaState,
    calls: Vec<ToolCall>,
}

#[derive(Clone, Copy, PartialEq)]
enum GemmaState {
    Content,
    /// Just after `<|channel>`: the channel name (`thought`) comes first.
    ChannelName,
    Thought,
    Call,
}

const GEMMA_TAGS: &[&str] = &["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"];

impl Gemma4 {
    /// A parser at the start of the output.
    pub fn new() -> Self {
        Gemma4 { buf: String::new(), state: GemmaState::Content, calls: Vec::new() }
    }

    fn emit(&mut self, text: &str, thinking: &mut String, content: &mut String) {
        match self.state {
            GemmaState::Thought => thinking.push_str(text),
            GemmaState::Content => content.push_str(text),
            _ => {}
        }
    }

    fn end_call(&mut self, body: &str) {
        let body = body.trim();
        let body = body.strip_prefix("call:").unwrap_or(body);
        let (name, args) = match body.find('{') {
            Some(i) => (&body[..i], &body[i..]),
            None => (body, "{}"),
        };
        let arguments = gemma4_args(args).unwrap_or_else(|| Value::String(args.to_owned()));
        self.calls.push(ToolCall { function: ToolCallFunction { name: name.trim().to_owned(), arguments } });
    }

    /// Returns (thinking, content) ready to show.
    pub fn push(&mut self, s: &str) -> (String, String) {
        self.buf.push_str(s);
        let mut thinking = String::new();
        let mut content = String::new();
        loop {
            if self.state == GemmaState::ChannelName {
                // `thought\n`, then the reasoning.
                let Some(i) = self.buf.find('\n') else {
                    if self.buf.len() < 32 && !self.buf.contains('<') {
                        break;
                    }
                    self.state = GemmaState::Thought;
                    continue;
                };
                self.buf.drain(..=i);
                self.state = GemmaState::Thought;
                continue;
            }
            if self.state == GemmaState::Call {
                let Some(i) = self.buf.find("<tool_call|>") else { break };
                let body = self.buf[..i].to_owned();
                self.buf.drain(..i + "<tool_call|>".len());
                self.end_call(&body);
                self.state = GemmaState::Content;
                continue;
            }
            let next = GEMMA_TAGS.iter().filter_map(|t| self.buf.find(t).map(|i| (i, *t))).min();
            if let Some((i, tag)) = next {
                let text = self.buf[..i].to_owned();
                self.emit(&text, &mut thinking, &mut content);
                self.buf.drain(..i + tag.len());
                self.state = match tag {
                    "<|channel>" => GemmaState::ChannelName,
                    "<|tool_call>" => GemmaState::Call,
                    _ => GemmaState::Content,
                };
                continue;
            }
            let hold = GEMMA_TAGS.iter().map(|t| partial_suffix(&self.buf, t)).max().unwrap_or(0);
            let cut = self.buf.len() - hold;
            let text = self.buf[..cut].to_owned();
            self.emit(&text, &mut thinking, &mut content);
            self.buf.drain(..cut);
            break;
        }
        (thinking, content)
    }

    /// Flushes held-back text as (thinking, content) and returns the tool calls.
    pub fn finish(&mut self) -> (String, String, Vec<ToolCall>) {
        let mut thinking = String::new();
        let mut content = String::new();
        let rest = std::mem::take(&mut self.buf);
        match self.state {
            GemmaState::Call => self.end_call(&rest),
            GemmaState::ChannelName => {}
            _ => self.emit(&rest, &mut thinking, &mut content),
        }
        (thinking, content, std::mem::take(&mut self.calls))
    }
}

impl Default for Gemma4 {
    fn default() -> Self {
        Self::new()
    }
}

/// Inkling 2's frame markers (see [`Inkling2`]).
const INK_MODEL: &str = "<|message_model|>";
const INK_TEXT: &str = "<|content_text|>";
const INK_THOUGHT: &str = "<|content_thinking|>";
const INK_TOOL: &str = "<|content_invoke_tool_json|>";
const INK_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
const INK_TOOL_ERROR: &str = "<|content_tool_error|>";
const INK_END: &str = "<|end_message|>";
const INK_END_SAMPLE: &str = "<|content_model_end_sampling|>";
const INK_MARKERS: [&str; 8] = [INK_MODEL, INK_TEXT, INK_THOUGHT, INK_TOOL, INK_TOOL_TEXT, INK_TOOL_ERROR, INK_END, INK_END_SAMPLE];

/// Where an [`Inkling2`] parser is: before any frame, in text outside the
/// frames, or after a marker (the frame it opened, or the end of one).
#[derive(Clone, Copy, PartialEq, Debug)]
enum InkMode {
    Start,
    Unframed,
    After(&'static str),
}

/// Parses Inkling 2 output (generated with special tokens shown), as
/// Ollama's `inkling2` parser does (`model/parsers/inkling2.go`, MIT
/// licence): frames `<|message_model|>{name}{kind}{body}<|end_message|>`,
/// where `<|content_thinking|>` bodies are reasoning (dropped when thinking
/// is off), `<|content_invoke_tool_json|>` bodies tool calls
/// (`{"name":…,"args":{…}}`, the name matching the header's if it has one),
/// `<|content_tool_error|>` bodies dropped, and everything else (text
/// frames, raw tool text, text outside any frame) the answer.
///
/// Differences from Ollama: a tool call that doesn't parse, or names
/// another tool than its header, is shown as text instead of failing the
/// request, and integers past 2^53 in arguments keep their digits only as
/// far as JSON numbers do.
pub struct Inkling2 {
    buf: String,
    mode: InkMode,
    name: String,
    suppress_thinking: bool,
    calls: Vec<ToolCall>,
}

impl Inkling2 {
    /// A parser at the start of the output; `think` false drops reasoning.
    pub fn new(think: bool) -> Self {
        Inkling2 { buf: String::new(), mode: InkMode::Start, name: String::new(), suppress_thinking: !think, calls: Vec::new() }
    }

    /// Returns (thinking, content) ready to show.
    pub fn push(&mut self, s: &str) -> (String, String) {
        self.buf.push_str(s);
        let (mut thinking, mut content) = (String::new(), String::new());
        self.run(false, &mut thinking, &mut content);
        (thinking, content)
    }

    /// Flushes held-back text as (thinking, content) and returns the tool calls.
    pub fn finish(&mut self) -> (String, String, Vec<ToolCall>) {
        let (mut thinking, mut content) = (String::new(), String::new());
        self.run(true, &mut thinking, &mut content);
        (thinking, content, std::mem::take(&mut self.calls))
    }

    fn run(&mut self, done: bool, thinking: &mut String, content: &mut String) {
        while !self.buf.is_empty() {
            let at_boundary = matches!(self.mode, InkMode::Start | InkMode::After(INK_END) | InkMode::After(INK_END_SAMPLE));
            let in_tool = self.mode == InkMode::After(INK_TOOL);
            let in_header = self.mode == InkMode::After(INK_MODEL);
            let mut markers: &[&'static str] = &INK_MARKERS;
            let mut search_from = 0;
            if in_tool {
                // Control-token spellings may appear inside the call's JSON
                // strings: look for the frame's end after the object only.
                markers = &[INK_END, INK_END_SAMPLE];
                match json_end(&self.buf) {
                    Some(i) => search_from = i + 1,
                    None if !done => break,
                    None => {
                        // Out of tokens inside a call: nothing to show.
                        let t = self.buf.trim_start();
                        if t.is_empty() || t.starts_with('{') {
                            self.buf.clear();
                            break;
                        }
                    }
                }
            }
            let (mut marker, mut index, mut keep) = ("", self.buf.len(), 0);
            for &m in markers {
                // A raw tool-text or error opener starts a frame by itself or
                // follows a header; elsewhere its spelling is text.
                if (m == INK_TOOL_TEXT || m == INK_TOOL_ERROR) && !in_header && (!at_boundary || !(self.buf.starts_with(m) || m.starts_with(self.buf.as_str()))) {
                    continue;
                }
                if let Some(i) = self.buf[search_from..].find(m)
                    && search_from + i < index
                {
                    (marker, index) = (m, search_from + i);
                }
                keep = keep.max(partial_suffix(&self.buf, m));
            }
            if marker.is_empty() && !done {
                if in_tool || in_header {
                    break;
                }
                index -= keep;
            }
            let body: String = self.buf[..index].to_owned();
            self.buf.drain(..index + marker.len());
            match self.mode {
                InkMode::After(INK_MODEL) => self.name = body.clone(),
                InkMode::After(INK_THOUGHT) => {
                    if !self.suppress_thinking {
                        thinking.push_str(&body);
                    }
                }
                InkMode::After(INK_TOOL_ERROR) => {}
                InkMode::After(INK_TOOL) => match self.tool_call(&body) {
                    Some(c) => self.calls.push(c),
                    None => content.push_str(&body),
                },
                _ => content.push_str(&body),
            }
            if marker.is_empty() {
                if at_boundary && !body.is_empty() {
                    self.mode = InkMode::Unframed;
                }
                break;
            }
            if marker != INK_TOOL {
                self.name.clear();
            }
            self.mode = InkMode::After(marker);
        }
    }

    /// A `{"name":…,"args":{…}}` invocation, if it is one (and names the
    /// header's tool, if the header names one).
    fn tool_call(&self, body: &str) -> Option<ToolCall> {
        let v: Value = serde_json::from_str(body.trim()).ok()?;
        let name = v.get("name")?.as_str()?;
        if !self.name.is_empty() && self.name != name {
            return None;
        }
        let arguments = match v.get("args") {
            Some(a @ Value::Object(_)) => a.clone(),
            None | Some(Value::Null) => Value::Object(Default::default()),
            Some(_) => return None,
        };
        Some(ToolCall { function: ToolCallFunction { name: name.to_owned(), arguments } })
    }
}

/// Parses Amazon Ergo's output (generated with special tokens shown):
/// `<ctrl1>…<ctrl2>` is reasoning, `<ctrl3>{"name":…,"arguments":{…}}<ctrl4>`
/// a tool call, everything else the answer.
pub struct Ergo {
    buf: String,
    state: ErgoState,
    calls: Vec<ToolCall>,
}

#[derive(Clone, Copy, PartialEq)]
enum ErgoState {
    Thought,
    Content,
    Call,
}

/// Start and end of the reasoning, start and end of a tool call.
const ERGO_TAGS: [&str; 4] = ["<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>"];

impl Ergo {
    /// `in_thinking`: the prompt already opened the reasoning.
    pub fn new(in_thinking: bool) -> Self {
        Ergo { buf: String::new(), state: if in_thinking { ErgoState::Thought } else { ErgoState::Content }, calls: Vec::new() }
    }

    /// Returns (thinking, content) ready to show.
    pub fn push(&mut self, s: &str) -> (String, String) {
        self.buf.push_str(s);
        let (mut thinking, mut content) = (String::new(), String::new());
        loop {
            if self.state == ErgoState::Call {
                // The end's spelling may also appear in the call's strings.
                let from = json_end(&self.buf).unwrap_or(0);
                let Some(i) = self.buf[from..].find(ERGO_TAGS[3]).filter(|_| from > 0 || !self.buf.trim_start().starts_with('{')) else { break };
                let body = self.buf[..from + i].to_owned();
                self.buf.drain(..from + i + ERGO_TAGS[3].len());
                self.end_call(&body, &mut content);
                self.state = ErgoState::Content;
                continue;
            }
            let next = ERGO_TAGS.iter().filter_map(|t| self.buf.find(t).map(|i| (i, *t))).min();
            let cut = match next {
                Some((i, _)) => i,
                None => self.buf.len() - ERGO_TAGS.iter().map(|t| partial_suffix(&self.buf, t)).max().unwrap_or(0),
            };
            if self.state == ErgoState::Thought { &mut thinking } else { &mut content }.push_str(&self.buf[..cut]);
            let Some((i, tag)) = next else {
                self.buf.drain(..cut);
                break;
            };
            self.buf.drain(..i + tag.len());
            self.state = match tag {
                "<ctrl1>" => ErgoState::Thought,
                "<ctrl3>" => ErgoState::Call,
                _ => ErgoState::Content,
            };
        }
        (thinking, content)
    }

    /// Reads a call's JSON; text that isn't one stays in the answer.
    fn end_call(&mut self, body: &str, content: &mut String) {
        let calls: Vec<ToolCall> = json_values(body).iter().filter_map(call_from).collect();
        if calls.is_empty() {
            content.push_str(body);
        }
        self.calls.extend(calls);
    }

    /// Flushes held-back text as (thinking, content) and returns the tool calls.
    pub fn finish(&mut self) -> (String, String, Vec<ToolCall>) {
        let (mut thinking, mut content) = (String::new(), String::new());
        let rest = std::mem::take(&mut self.buf);
        match self.state {
            ErgoState::Call => self.end_call(&rest, &mut content),
            ErgoState::Thought => thinking = rest,
            ErgoState::Content => content = rest,
        }
        (thinking, content, std::mem::take(&mut self.calls))
    }
}

/// The byte index of the end of the first complete JSON object or array in
/// `s` (Ollama's `findJSONEnd`), if it is complete.
fn json_end(s: &str) -> Option<usize> {
    let (mut depth, mut in_str, mut esc) = (0i32, false, false);
    for (i, c) in s.char_indices() {
        if in_str {
            match c {
                _ if esc => esc = false,
                '\\' => esc = true,
                '"' => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' | '[' => depth += 1,
            '}' | ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Converts Gemma 4's tool-call arguments to JSON: bare keys, strings between
/// `<|"|>` markers, and JSON numbers, booleans, null, objects and arrays, e.g.
/// `{city:<|"|>Paris<|"|>,days:3}` → `{"city":"Paris","days":3}`.
pub fn gemma4_args(s: &str) -> Option<Value> {
    const Q: &str = "<|\"|>";
    let mut out = String::with_capacity(s.len() + 16);
    let mut rest = s.trim();
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix(Q) {
            let end = r.find(Q)?;
            out.push_str(&serde_json::to_string(&r[..end]).ok()?);
            rest = &r[end + Q.len()..];
            continue;
        }
        let c = rest.chars().next()?;
        if "{}[],:".contains(c) || c.is_whitespace() {
            out.push(c);
            rest = &rest[c.len_utf8()..];
            continue;
        }
        if c == '"' {
            // Already JSON-quoted: copy the string as is.
            let mut de = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
            let v = de.next()?.ok()?;
            out.push_str(&v.to_string());
            rest = &rest[de.byte_offset()..];
            continue;
        }
        // A bare word: a key (before ':'), else a literal (number, true, ...), else a string.
        let end = rest.find(|c: char| "{}[],:".contains(c) || rest.starts_with(Q)).unwrap_or(rest.len());
        let end = rest[..end].find(Q).unwrap_or(end);
        let word = rest[..end].trim();
        let is_key = rest[end..].starts_with(':');
        if !is_key && serde_json::from_str::<Value>(word).is_ok_and(|v| !v.is_object() && !v.is_array()) {
            out.push_str(word);
        } else {
            out.push_str(&serde_json::to_string(word).ok()?);
        }
        rest = &rest[end..];
    }
    serde_json::from_str(&out).ok()
}

/// Which special output format a model writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    /// Plain text (optionally `<think>` blocks and tool-call JSON).
    Plain,
    /// gpt-oss "harmony" channels.
    Harmony,
    /// Gemma 4 channels and tool calls.
    Gemma4,
    /// Qwen 4 (Ollama's `qwen4` parser): plain text with `<think>` blocks
    /// and Qwen3-Coder-style `<tool_call>` XML, parsed like [`Self::Plain`],
    /// except that those tags are control tokens in its vocabulary, so the
    /// generated text must keep control tokens' text.
    Qwen4,
    /// Inkling 2's frames (Ollama's `inkling2` parser, see [`Inkling2`]).
    Inkling2,
    /// MiniCPM5 through its own GGUF template (see
    /// [`PromptFormat::minicpm5`](crate::prompt::PromptFormat::minicpm5)):
    /// `<think>` blocks and [`MiniCpm5Tools`] calls, whose `<function`
    /// tag is a control token.
    MiniCpm5,
    /// Amazon Ergo's control tokens (see [`Ergo`]).
    Ergo,
}

impl OutputFormat {
    /// The format for a model's GGUF architecture and Ollama `parser` setting.
    pub fn for_model(architecture: &str, parser: Option<&str>) -> Self {
        match (architecture, parser.unwrap_or("")) {
            (_, "harmony") | ("gpt-oss" | "gptoss", _) => OutputFormat::Harmony,
            (_, "gemma4") | ("gemma4", _) => OutputFormat::Gemma4,
            (_, "qwen4") | ("qwen4exp", _) => OutputFormat::Qwen4,
            (_, "inkling2") | ("inkling2" | "inkling2_loop", _) => OutputFormat::Inkling2,
            ("ergo", _) => OutputFormat::Ergo,
            _ => OutputFormat::Plain,
        }
    }

    /// The format for a model whose prompts come from `format`: MiniCPM5's
    /// for its GGUF template, else [`Self::for_model`].
    pub fn for_prompt(architecture: &str, parser: Option<&str>, format: &crate::prompt::PromptFormat) -> Self {
        if format.minicpm5 { OutputFormat::MiniCpm5 } else { Self::for_model(architecture, parser) }
    }

    /// Whether a prompt leaves the model inside its reasoning: it ends with
    /// `<think>`, or with Ergo's `<ctrl1>`.
    pub fn think_open(prompt: &str) -> bool {
        let end = prompt.trim_end();
        end.ends_with("<think>") || end.ends_with(ERGO_TAGS[0])
    }

    /// Whether the parser needs special tokens in the generated text.
    pub fn needs_special(self) -> bool {
        self != OutputFormat::Plain
    }
}

/// Everything that post-processes a model's raw output for display/API use.
pub struct OutputParser {
    harmony: Option<Harmony>,
    gemma4: Option<Gemma4>,
    ergo: Option<Ergo>,
    inkling2: Option<Inkling2>,
    think: Option<ThinkSplitter>,
    tools: Option<ToolSplitter>,
    minicpm5: Option<MiniCpm5Tools>,
}

impl OutputParser {
    /// `harmony`: gpt-oss format (needs special tokens in the text).
    /// `think`: split `<think>` blocks (`think_open`: the prompt already opened one).
    /// `tools`: look for tool calls in the text.
    pub fn new(harmony: bool, think: bool, think_open: bool, tools: bool) -> Self {
        let format = if harmony { OutputFormat::Harmony } else { OutputFormat::Plain };
        Self::with_format(format, think, think_open, tools)
    }

    /// Like [`OutputParser::new`] for any [`OutputFormat`] (the special
    /// formats split reasoning and tool calls themselves).
    pub fn with_format(format: OutputFormat, think: bool, think_open: bool, tools: bool) -> Self {
        match format {
            OutputFormat::Harmony => {
                return OutputParser { harmony: Some(Harmony::new()), gemma4: None, ergo: None, inkling2: None, think: None, tools: None, minicpm5: None };
            }
            OutputFormat::Gemma4 => {
                return OutputParser { harmony: None, gemma4: Some(Gemma4::new()), ergo: None, inkling2: None, think: None, tools: None, minicpm5: None };
            }
            OutputFormat::Inkling2 => {
                return OutputParser { harmony: None, gemma4: None, ergo: None, inkling2: Some(Inkling2::new(think)), think: None, tools: None, minicpm5: None };
            }
            OutputFormat::Ergo => {
                return OutputParser { harmony: None, gemma4: None, ergo: Some(Ergo::new(think_open)), inkling2: None, think: None, tools: None, minicpm5: None };
            }
            OutputFormat::Plain | OutputFormat::Qwen4 | OutputFormat::MiniCpm5 => {}
        }
        let minicpm5 = format == OutputFormat::MiniCpm5;
        OutputParser {
            harmony: None,
            gemma4: None, ergo: None,
            inkling2: None,
            think: think.then(|| ThinkSplitter::new(think_open)),
            tools: (tools && !minicpm5).then(ToolSplitter::new),
            minicpm5: (tools && minicpm5).then(|| MiniCpm5Tools::new(Vec::new())),
        }
    }

    /// Gives the request's tool definitions (a JSON array) to a parser
    /// whose format reads arguments by their schemas ([`OutputFormat::MiniCpm5`]).
    pub fn with_tool_schemas(mut self, tools: Option<&Value>) -> Self {
        if let (Some(m), Some(Value::Array(t))) = (&mut self.minicpm5, tools) {
            m.schemas = t.clone();
        }
        self
    }

    /// Returns (thinking, content).
    pub fn push(&mut self, s: &str) -> (String, String) {
        if let Some(h) = &mut self.harmony {
            return h.push(s);
        }
        if let Some(g) = &mut self.gemma4 {
            return g.push(s);
        }
        if let Some(p) = &mut self.inkling2 {
            return p.push(s);
        }
        if let Some(p) = &mut self.ergo {
            return p.push(s);
        }
        let (thinking, content) = match &mut self.think {
            Some(t) => t.push(s),
            None => (String::new(), s.to_owned()),
        };
        let content = match (&mut self.tools, &mut self.minicpm5) {
            (Some(t), _) => t.push(&content),
            (_, Some(m)) => m.push(&content),
            _ => content,
        };
        (thinking, content)
    }

    /// Flushes held-back text. Returns (thinking, content, tool calls).
    pub fn finish(&mut self) -> (String, String, Vec<ToolCall>) {
        if let Some(h) = &mut self.harmony {
            return h.finish();
        }
        if let Some(g) = &mut self.gemma4 {
            return g.finish();
        }
        if let Some(p) = &mut self.inkling2 {
            return p.finish();
        }
        if let Some(p) = &mut self.ergo {
            return p.finish();
        }
        let (thinking, mut content) = match &mut self.think {
            Some(t) => t.finish(),
            None => (String::new(), String::new()),
        };
        let mut calls = Vec::new();
        if let Some(t) = &mut self.tools {
            let mut c = t.push(&content);
            let (rest, found) = t.finish();
            c.push_str(&rest);
            content = c;
            calls = found;
        } else if let Some(m) = &mut self.minicpm5 {
            let mut c = m.push(&content);
            let (rest, found) = m.finish();
            c.push_str(&rest);
            content = c;
            calls = found;
        }
        (thinking, content, calls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ergo_reasoning_and_calls() {
        let text = "Look it up.<ctrl2>Sure, <b>one</b> <ctrl moment.<ctrl3>{\"name\":\"find\",\"arguments\":{\"q\":\"a <ctrl4> b\"}}<ctrl4><ctrl3>{\"name\":\"now\",\"arguments\":{}}<ctrl4>";
        for size in [1, 3, 200] {
            let mut p = OutputParser::with_format(OutputFormat::Ergo, true, OutputFormat::think_open("Assistant<ctrl0><ctrl1>"), true);
            let (mut th, mut co) = (String::new(), String::new());
            for piece in text.as_bytes().chunks(size) {
                let (a, b) = p.push(std::str::from_utf8(piece).unwrap());
                th += &a;
                co += &b;
            }
            let (a, b, calls) = p.finish();
            assert_eq!((th + &a, co + &b), ("Look it up.".to_owned(), "Sure, <b>one</b> <ctrl moment.".to_owned()));
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].function.arguments, serde_json::json!({"q": "a <ctrl4> b"}));
            assert_eq!(calls[1].function.name, "now");
        }
        // Thinking off, and an answer cut off inside a call.
        let mut p = OutputParser::with_format(OutputFormat::Ergo, false, false, true);
        assert_eq!(p.push("Hi<ctrl3>{\"name\":\"no").1, "Hi");
        let (_, rest, calls) = p.finish();
        assert_eq!((rest.as_str(), calls.len()), ("{\"name\":\"no", 0));
    }

    #[test]
    fn harmony_channels_and_calls() {
        let mut h = Harmony::new();
        let mut th = String::new();
        let mut co = String::new();
        let text = "<|channel|>analysis<|message|>User wants weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}";
        for piece in text.as_bytes().chunks(7) {
            let (a, b) = h.push(std::str::from_utf8(piece).unwrap());
            th += &a;
            co += &b;
        }
        let (a, b, calls) = h.finish();
        th += &a;
        co += &b;
        assert_eq!(th, "User wants weather.");
        assert_eq!(co, "");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments["city"], "Paris");

        let mut h = Harmony::new();
        let (t, c) = h.push("<|channel|>analysis<|message|>Hmm.<|end|><|start|>assistant<|channel|>final<|message|>Hi there");
        assert_eq!((t.as_str(), c.as_str()), ("Hmm.", "Hi there"));
    }

    #[test]
    fn gemma4_channels_and_calls() {
        let text = "<|channel>thought\nUser wants weather.<channel|>Let me check.<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3,metric:true,tags:[<|\"|>a,b<|\"|>]}<tool_call|>";
        for step in [1, 3, 7, 200] {
            let mut g = Gemma4::new();
            let (mut th, mut co) = (String::new(), String::new());
            let bytes = text.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                let mut j = (i + step).min(bytes.len());
                while !text.is_char_boundary(j) {
                    j += 1;
                }
                let (a, b) = g.push(&text[i..j]);
                th += &a;
                co += &b;
                i = j;
            }
            let (a, b, calls) = g.finish();
            th += &a;
            co += &b;
            assert_eq!(th, "User wants weather.", "step {step}");
            assert_eq!(co, "Let me check.", "step {step}");
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].function.name, "get_weather");
            assert_eq!(calls[0].function.arguments, serde_json::json!({"city": "Paris", "days": 3, "metric": true, "tags": ["a,b"]}));
        }
        // Thinking off: the prompt closed the channel, so it's all answer.
        let mut g = Gemma4::new();
        assert_eq!(g.push("Hello there"), (String::new(), "Hello there".into()));
        assert_eq!(gemma4_args("{q:<|\"|>x: \"y\"<|\"|>,n:{a:-1.5}}").unwrap(), serde_json::json!({"q": "x: \"y\"", "n": {"a": -1.5}}));
    }

    #[test]
    fn think_split_streaming() {
        let mut t = ThinkSplitter::new(false);
        let mut th = String::new();
        let mut co = String::new();
        for piece in ["<th", "ink>\nLet me", " think.</thi", "nk>\n\nAnswer", " here"] {
            let (a, b) = t.push(piece);
            th += &a;
            co += &b;
        }
        let (a, b) = t.finish();
        th += &a;
        co += &b;
        assert_eq!(th, "Let me think.");
        assert_eq!(co, "Answer here");

        let mut t = ThinkSplitter::new(false);
        assert_eq!(t.push("Hello"), (String::new(), "Hello".into()));

        let mut t = ThinkSplitter::new(false);
        assert_eq!(t.push("<think>"), (String::new(), String::new()));
        assert_eq!(t.push("\n"), (String::new(), String::new()));
        assert_eq!(t.push("Hmm"), ("Hmm".into(), String::new()));
    }

    #[test]
    fn xml_tool_calls() {
        let text = "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"metric\": true}\n</parameter>\n</function>\n</tool_call>";
        let calls = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, serde_json::json!({"city": "New York", "days": 3, "opts": {"metric": true}}));
        let mut t = ToolSplitter::new();
        assert_eq!(t.push(text), "Let me check.\n");
        let (rest, calls) = t.finish();
        assert_eq!((rest.as_str(), calls.len()), ("", 1));
    }

    #[test]
    fn tool_calls() {
        let mut t = ToolSplitter::new();
        assert_eq!(t.push("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"), "");
        let (rest, calls) = t.finish();
        assert_eq!(rest, "");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments["city"], "Paris");

        let calls = parse_tool_calls(r#"{"name": "f", "parameters": {"x": 1}}"#);
        assert_eq!(calls[0].function.arguments["x"], 1);
        let calls = parse_tool_calls(r#"[TOOL_CALLS] [{"name": "a", "arguments": {}}, {"name": "b", "arguments": "{\"y\":2}"}]"#);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].function.arguments["y"], 2);

        let mut t = ToolSplitter::new();
        assert_eq!(t.push("Sure, the answer is 4."), "Sure, the answer is 4.");
        assert_eq!(t.finish().1.len(), 0);
    }

    /// Qwen 4 keeps control tokens (its think and tool-call tags are ones)
    /// and parses them like plain text.
    #[test]
    fn qwen4_keeps_control_tokens() {
        let f = OutputFormat::for_model("qwen4exp", Some("qwen4"));
        assert_eq!(f, OutputFormat::Qwen4);
        assert!(f.needs_special());
        assert_eq!(OutputFormat::for_model("qwen2", None), OutputFormat::Plain);
        let mut p = OutputParser::with_format(f, true, true, true);
        let (mut th, mut co) = (String::new(), String::new());
        let text = "Check the weather.</think>Let me look.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
        for piece in text.as_bytes().chunks(5) {
            let (a, b) = p.push(std::str::from_utf8(piece).unwrap());
            th.push_str(&a);
            co.push_str(&b);
        }
        let (a, b, calls) = p.finish();
        th.push_str(&a);
        co.push_str(&b);
        assert_eq!(th, "Check the weather.");
        assert_eq!(co.trim(), "Let me look.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments["city"], "Oslo");
    }

    /// Runs `text` through a parser in 3-byte pieces; returns (thinking, content, calls).
    fn parse_stream(mut p: OutputParser, text: &str) -> (String, String, Vec<ToolCall>) {
        let (mut th, mut co) = (String::new(), String::new());
        let mut i = 0;
        while i < text.len() {
            let mut j = (i + 3).min(text.len());
            while !text.is_char_boundary(j) {
                j += 1;
            }
            let (a, b) = p.push(&text[i..j]);
            th.push_str(&a);
            co.push_str(&b);
            i = j;
        }
        let (a, b, calls) = p.finish();
        th.push_str(&a);
        co.push_str(&b);
        (th, co, calls)
    }

    /// Every split of `text` into two pushes (at character boundaries) parses
    /// like the whole: returns that parse.
    fn inkling_splits(think: bool, text: &str) -> (String, String, Vec<ToolCall>) {
        let mut whole = Inkling2::new(think);
        let (t0, c0) = whole.push(text);
        let (t1, c1, calls) = whole.finish();
        let want = (t0 + &t1, c0 + &c1, calls);
        for split in (0..=text.len()).filter(|&i| text.is_char_boundary(i)) {
            let mut p = Inkling2::new(think);
            let (a, b) = p.push(&text[..split]);
            let (c, d) = p.push(&text[split..]);
            let (e, f, calls) = p.finish();
            assert_eq!((a + &c + &e, b + &d + &f, calls), want, "split at {split}");
        }
        want
    }

    /// Ollama's inkling2 parser tests, ported (`model/parsers/inkling2_test.go`).
    #[test]
    fn inkling2_frames_and_calls() {
        let text = "<|message_model|><|content_thinking|>check the source 🦉<|end_message|>\
<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"id\":17,\"parts\":[true,null,\"café\"]}}<|end_message|>\
<|message_model|>save<|content_invoke_tool_json|>{\"name\":\"save\",\"args\":{}}<|end_message|>\
<|message_model|><|content_text|>The answer is 17.<|end_message|><|content_model_end_sampling|>";
        let (thinking, content, calls) = inkling_splits(true, text);
        assert_eq!((thinking.as_str(), content.as_str()), ("check the source 🦉", "The answer is 17."));
        assert_eq!(calls.len(), 2);
        assert_eq!((calls[0].function.name.as_str(), &calls[0].function.arguments), ("lookup", &serde_json::json!({"id": 17, "parts": [true, null, "café"]})));
        assert_eq!((calls[1].function.name.as_str(), &calls[1].function.arguments), ("save", &serde_json::json!({})));

        // Control-token spellings inside a call's JSON strings, and a call without a name.
        let text = "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"text\":\"before \\\"quoted\\\" <|end_message|> <|content_model_end_sampling|> after\"}}<|end_message|>\
<|message_model|><|content_invoke_tool_json|>{\"name\":\"\",\"args\":{}}<|end_message|>\
<|message_model|><|content_text|>Done.<|end_message|><|content_model_end_sampling|>";
        let (thinking, content, calls) = inkling_splits(true, text);
        assert_eq!((thinking.as_str(), content.as_str(), calls.len()), ("", "Done.", 2));
        assert_eq!(calls[0].function.arguments["text"], "before \"quoted\" <|end_message|> <|content_model_end_sampling|> after");
        assert_eq!(calls[1].function.name, "");

        // Thinking off drops the thought frame, not the calls.
        let text = "<|message_model|><|content_thinking|>checking<|end_message|>\
<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{}}<|end_message|>\
<|message_model|><|content_text|>Tokyo<|end_message|><|content_model_end_sampling|>";
        let (thinking, content, calls) = inkling_splits(false, text);
        assert_eq!((thinking.as_str(), content.as_str(), calls.len()), ("", "Tokyo", 1));
    }

    #[test]
    fn inkling2_tool_text_error_and_truncated_frames() {
        let literal = "quote <|content_tool_error|> and <|content_invoke_tool_text|> here";
        for (input, want) in [
            ("<|content_invoke_tool_text|>lookup x=1<|end_message|>".to_owned(), "lookup x=1".to_owned()),
            ("<|message_model|>lookup<|content_invoke_tool_text|>lookup x=1<|end_message|>".to_owned(), "lookup x=1".to_owned()),
            ("<|message_model|><|content_tool_error|>failed<|end_message|><|content_invoke_tool_text|>retry".to_owned(), "retry".to_owned()),
            (format!("<|message_model|><|content_thinking|>{literal}<|end_message|><|message_model|><|content_text|>answer"), "answer".to_owned()),
            (format!("\n<|message_model|><|content_thinking|>{literal}<|end_message|><|content_invoke_tool_text|>answer"), "\nanswer".to_owned()),
            (literal.to_owned(), literal.to_owned()),
            (format!("<|message_model|><|content_text|>{literal}<|end_message|>"), literal.to_owned()),
            (format!("<|content_invoke_tool_text|>{literal}<|end_message|>"), literal.to_owned()),
        ] {
            let (thinking, content, calls) = inkling_splits(false, &input);
            assert_eq!((thinking.as_str(), content.as_str(), calls.len()), ("", want.as_str(), 0), "{input}");
        }
        // A call cut off by the token limit shows nothing; a complete one before it stays.
        let complete = "<|message_model|>save<|content_invoke_tool_json|>{\"name\":\"save\",\"args\":{}}<|end_message|>";
        let payload = "{\"name\":\"lookup\",\"args\":{\"text\":\"before <|end_message|> after\",\"id\":[17]}}";
        for end in 0..=payload.len() {
            let mut p = Inkling2::new(true);
            let (_, c) = p.push(&format!("{complete}<|message_model|>lookup<|content_invoke_tool_json|>{}", &payload[..end]));
            let (t, c2, calls) = p.finish();
            assert_eq!((c.as_str(), t.as_str(), c2.as_str()), ("", "", ""), "offset {end}");
            let names: Vec<&str> = calls.iter().map(|c| c.function.name.as_str()).collect();
            assert_eq!(names, if end == payload.len() { vec!["save", "lookup"] } else { vec!["save"] }, "offset {end}");
        }
    }

    /// MiniCPM5 outputs parsed as llama.cpp's MiniCPM5 format does (the
    /// expected values are its `common_chat_parse` results; the prompt
    /// ended with `<think>\n`).
    #[test]
    fn minicpm5_tool_calls() {
        let tools = serde_json::json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "required": ["city"], "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"}, "zip": {"type": "string"}, "opts": {"type": "object"}, "flag": {"type": "boolean"}}}}},
            {"type": "function", "function": {"name": "note", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}}
        ]);
        let parser = |tools_on: bool| {
            OutputParser::with_format(OutputFormat::MiniCpm5, true, true, tools_on).with_tool_schemas(tools_on.then_some(&tools))
        };
        let args = |c: &ToolCall| (c.function.name.clone(), c.function.arguments.clone());
        use serde_json::json;

        let (th, co, calls) = parse_stream(parser(true), "The user wants weather.\n</think>\n\n<function name=\"get_weather\"><param name=\"city\">Oslo</param><param name=\"days\">3</param></function>");
        assert_eq!((th.as_str(), co.as_str()), ("The user wants weather.\n", ""));
        assert_eq!(calls.iter().map(args).collect::<Vec<_>>(), [("get_weather".into(), json!({"city": "Oslo", "days": 3}))]);

        let text = "Thinking here.\n</think>\n\nLet me check.\n<function name=\"get_weather\"><param name=\"city\">New York</param><param name=\"zip\">10001</param><param name=\"opts\">{\"units\": \"metric\"}</param><param name=\"flag\">true</param></function>\n<function name=\"note\"><param name=\"text\"><![CDATA[a < b & c\nline2 </param>]]></param></function>";
        let (th, co, calls) = parse_stream(parser(true), text);
        assert_eq!((th.as_str(), co.as_str()), ("Thinking here.\n", "Let me check.\n"));
        assert_eq!(
            calls.iter().map(args).collect::<Vec<_>>(),
            [
                ("get_weather".into(), json!({"city": "New York", "zip": "10001", "opts": {"units": "metric"}, "flag": true})),
                ("note".into(), json!({"text": "a < b & c\nline2 </param>"}))
            ]
        );

        // String values are kept as written, newlines included.
        let (_, co, calls) = parse_stream(parser(true), "Hmm.\n</think>\n\n<function name=\"get_weather\"><param name=\"city\">\nOslo\n</param></function>");
        assert_eq!(co, "");
        assert_eq!(calls[0].function.arguments, json!({"city": "\nOslo\n"}));

        // Without tools in the request, `<function` is plain content.
        let (th, co, calls) = parse_stream(parser(false), "Short.\n</think>\n\nParis");
        assert_eq!((th.as_str(), co.as_str(), calls.len()), ("Short.\n", "Paris", 0));
        let (_, co, calls) = parse_stream(parser(false), "x</think><function name=\"note\"></function>");
        assert_eq!((co.as_str(), calls.len()), ("<function name=\"note\"></function>", 0));

        // A call that doesn't parse stays content; text after the calls is content.
        let (_, co, calls) = parse_stream(parser(true), "x</think>Hi <function name=\"note\"><param name=\"text\">y");
        assert_eq!((co.as_str(), calls.len()), ("Hi <function name=\"note\"><param name=\"text\">y", 0));
        let (_, co, calls) = parse_stream(parser(true), "x</think><function name=\"note\"><param name=\"text\">y</param></function>\nDone.");
        assert_eq!((co.as_str(), calls.len()), ("Done.", 1));
    }

    /// Which schemas keep a MiniCPM5 parameter's text (llama.cpp's `may_be_string`).
    #[test]
    fn minicpm5_string_schemas() {
        use serde_json::json;
        let root = json!({"$defs": {"s": {"type": "string"}, "n": {"type": "integer"}}});
        let yes = [
            json!({"type": "string"}),
            json!({"type": ["integer", "string"]}),
            json!({"anyOf": [{"type": "null"}, {"type": "string"}]}),
            json!({"oneOf": [{"type": "integer"}, {"enum": [1, "a"]}]}),
            json!({"const": "x"}),
            json!({"enum": ["a", "b"]}),
            json!({"$ref": "#/$defs/s"}),
            json!({"maxLength": 3}),
            json!({"allOf": [{}, {"type": "string"}]}),
        ];
        let no = [
            json!({}),
            json!({"type": "integer"}),
            json!({"type": ["integer", "null"]}),
            json!({"type": "object"}),
            json!({"type": "array", "items": {"type": "string"}}),
            json!({"enum": [1, 2]}),
            json!({"const": 3}),
            json!({"$ref": "#/$defs/n"}),
            json!({"$ref": "#/$defs/missing"}),
            json!({"allOf": [{}, {}]}),
        ];
        for s in &yes {
            assert!(may_be_string(s, Some(&root), 0), "{s}");
        }
        for s in &no {
            assert!(!may_be_string(s, Some(&root), 0), "{s}");
        }
        let f = crate::prompt::PromptFormat::new(None, Some("{{ bos_token }}Tool usage guidelines: <function name=\"x\"><param name=\"y\">"), "", "")
            .unwrap();
        assert_eq!(OutputFormat::for_prompt("llama", None, &f), OutputFormat::MiniCpm5);
        assert!(OutputFormat::MiniCpm5.needs_special());
        let plain = crate::prompt::PromptFormat::new(None, Some("{{ bos_token }}"), "", "").unwrap();
        assert_eq!(OutputFormat::for_prompt("llama", None, &plain), OutputFormat::Plain);
    }
}
