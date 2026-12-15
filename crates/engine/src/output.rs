//! Post-processing of generated text: splitting `<think>` reasoning from the
//! answer, pulling tool calls out of the common formats models use,
//! gpt-oss's "harmony" channels and Gemma 4's channels and tool calls.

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
}

impl OutputFormat {
    /// The format for a model's GGUF architecture and Ollama `parser` setting.
    pub fn for_model(architecture: &str, parser: Option<&str>) -> Self {
        match (architecture, parser.unwrap_or("")) {
            (_, "harmony") | ("gpt-oss" | "gptoss", _) => OutputFormat::Harmony,
            (_, "gemma4") | ("gemma4", _) => OutputFormat::Gemma4,
            (_, "qwen4") | ("qwen4exp", _) => OutputFormat::Qwen4,
            _ => OutputFormat::Plain,
        }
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
    think: Option<ThinkSplitter>,
    tools: Option<ToolSplitter>,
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
            OutputFormat::Harmony => return OutputParser { harmony: Some(Harmony::new()), gemma4: None, think: None, tools: None },
            OutputFormat::Gemma4 => return OutputParser { harmony: None, gemma4: Some(Gemma4::new()), think: None, tools: None },
            OutputFormat::Plain | OutputFormat::Qwen4 => {}
        }
        OutputParser {
            harmony: None,
            gemma4: None,
            think: think.then(|| ThinkSplitter::new(think_open)),
            tools: tools.then(ToolSplitter::new),
        }
    }

    /// Returns (thinking, content).
    pub fn push(&mut self, s: &str) -> (String, String) {
        if let Some(h) = &mut self.harmony {
            return h.push(s);
        }
        if let Some(g) = &mut self.gemma4 {
            return g.push(s);
        }
        let (thinking, content) = match &mut self.think {
            Some(t) => t.push(s),
            None => (String::new(), s.to_owned()),
        };
        let content = match &mut self.tools {
            Some(t) => t.push(&content),
            None => content,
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
        }
        (thinking, content, calls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
