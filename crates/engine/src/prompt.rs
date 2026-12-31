//! Turning chat messages / raw prompts into tokens.
//!
//! The prompt format follows Ollama: a model's Ollama template (Go
//! `text/template`, from its template layer) wins (except where Ollama
//! prefers the GGUF's template, see [`prefers_gguf_template`]); otherwise
//! the Jinja chat template embedded in the GGUF; otherwise one of Ollama's built-in
//! renderers for models that ship neither or name one in their config
//! (gpt-oss's harmony format, Nemotron-H's `nemotron-3-nano` and
//! `nemotron-3.5-nano`, Qwen 3.5/3.6's `qwen3.5`, Qwen 4's `qwen4`);
//! otherwise ChatML. Amazon Ergo's own format is built in too. Go templates are
//! executed the way Ollama's `template.Execute` does it (message collation,
//! `.System`, classic per-turn rendering for templates without `.Messages`).

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::chat::{ChatTemplate, Message};
use crate::gotmpl::{GoTemplate, V};
use crate::model::{IMAGE_EMBD, Model};

mod ergo;
mod inkling2;
mod nemotron;
mod qwen35;
mod qwen4;

/// The `think` request setting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Think {
    /// Thinking disabled.
    Off,
    /// Thinking enabled.
    On,
    /// "low" / "medium" / "high" (gpt-oss).
    Level(String),
}

impl Think {
    /// From Ollama's `think` field (bool or level string).
    pub fn from_json(v: Option<&Value>) -> Option<Think> {
        match v? {
            Value::Bool(true) => Some(Think::On),
            Value::Bool(false) => Some(Think::Off),
            Value::String(s) if s == "true" => Some(Think::On),
            Value::String(s) if s.is_empty() || s == "false" || s == "none" => Some(Think::Off),
            Value::String(s) => Some(Think::Level(s.clone())),
            _ => None,
        }
    }

    /// Whether thinking is on (any level counts).
    pub fn enabled(&self) -> bool {
        *self != Think::Off
    }
}

/// gpt-oss "harmony" prompt format, used when a gpt-oss model comes without a
/// usable template of its own.
const HARMONY: &str = r#"<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.
Knowledge cutoff: 2024-06
Current date: {{ currentDate }}

Reasoning: {{ if and .IsThinkSet .Think (ne .ThinkLevel "") }}{{ .ThinkLevel }}{{ else }}medium{{ end }}

# Valid channels: analysis, commentary, final. Channel must be included for every message.
{{- if .Tools }}
Calls to these tools must go to the commentary channel: 'functions'.
{{- end }}<|end|>
{{- if or .Tools .System }}<|start|>developer<|message|>
{{- if .Tools }}# Tools

## functions

namespace functions {
{{- range .Tools }}
{{ if .Function.Description }}
// {{ .Function.Description }}
{{- end }}
{{- if .Function.Parameters.Properties }}
type {{ .Function.Name }} = (_: {
{{- range $name, $prop := .Function.Parameters.Properties }}
{{- if $prop.Description }}
  // {{ $prop.Description }}
{{- end }}
  {{ $name }}: {{ $prop | toTypeScriptType }},
{{- end }}
}) => any;
{{- else }}
type {{ .Function.Name }} = () => any;
{{- end }}
{{- end }}

} // namespace functions
{{- end }}
{{- if .System }}

# Instructions

{{ .System }}
{{- end }}<|end|>
{{- end }}
{{- $lastUser := -1 }}
{{- range $i, $m := .Messages }}{{ if eq $m.Role "user" }}{{ $lastUser = $i }}{{ end }}{{ end }}
{{- range $i, $m := .Messages }}
{{- if eq $m.Role "user" }}<|start|>user<|message|>{{ $m.Content }}<|end|>
{{- else if eq $m.Role "assistant" }}
{{- if and $m.Thinking (gt $i $lastUser) }}<|start|>assistant<|channel|>analysis<|message|>{{ $m.Thinking }}<|end|>{{ end }}
{{- if $m.Content }}<|start|>assistant<|channel|>final<|message|>{{ $m.Content }}<|end|>{{ end }}
{{- range $m.ToolCalls }}<|start|>assistant<|channel|>commentary to=functions.{{ .Function.Name }} <|constrain|>json<|message|>{{ .Function.Arguments }}<|call|>{{ end }}
{{- else if eq $m.Role "tool" }}<|start|>functions.{{ $m.ToolName }} to=assistant<|message|>{{ $m.Content }}<|end|>
{{- end }}
{{- end }}<|start|>assistant"#;

enum Format {
    Go(GoTemplate),
    Jinja(ChatTemplate),
    /// Ollama's `nemotron-3-nano` renderer, or with `v35` its
    /// `nemotron-3.5-nano` variant, ported (see [`nemotron`]).
    Nemotron3Nano { v35: bool },
    /// Ollama's `qwen4` renderer, ported (see [`qwen4`]).
    Qwen4,
    /// Ollama's `qwen3.5` renderer (Qwen 3.5 and 3.6), ported (see [`qwen35`]).
    Qwen35,
    /// Ollama's `inkling2` renderer (Inkling 2), ported (see [`inkling2`]).
    Inkling2,
    /// Amazon Ergo's own format (see [`ergo`]).
    Ergo,
}

/// How a model's prompts are rendered: its Ollama Go template if it has one
/// that parses (and is more than a bare `{{ .Prompt }}`), else the GGUF's
/// Jinja template, else ChatML (gpt-oss without either gets a built-in
/// harmony template, Nemotron-H Ollama's `nemotron-3-nano` renderer). A
/// built-in renderer the model's config names (`nemotron-3-nano`,
/// `nemotron-3.5-nano`, `qwen3.5`, `qwen4`) wins over the Jinja template,
/// as in Ollama; Qwen 3.5/3.6, Qwen 4 and Ergo GGUFs get their renderer even
/// without a config.
pub struct PromptFormat {
    format: Format,
    /// The template source (for capability detection and `/api/show`).
    pub source: String,
    /// For models with [`Model::image_tags`]: how a Go or Jinja template's
    /// messages get their images' `[img-N]` tags (built-in renderers place
    /// them themselves).
    pub image_tags: Option<ImageTags>,
    /// The prompt comes from MiniCPM5's GGUF template (see
    /// [`minicpm5_template`]), which Ollama hands to llama.cpp's server: an
    /// unset `think` renders as `enable_thinking` true, as that server
    /// passes it, and output is read as
    /// [`OutputFormat::MiniCpm5`](crate::output::OutputFormat::MiniCpm5).
    pub minicpm5: bool,
}

/// Whether a GGUF chat template is MiniCPM5's, by what llama.cpp's chat
/// code looks for to pick its MiniCPM5 format: the template's tool
/// instructions ("Tool usage guidelines:") and its call syntax,
/// `<function name="NAME"><param name="ARG">value</param></function>`.
pub fn minicpm5_template(src: &str) -> bool {
    src.contains("Tool usage guidelines:") && src.contains("<function name=\"") && src.contains("<param name=\"")
}

/// Whether a Go template refers to the field `.NAME` (not a longer name
/// starting with it), a stand-in for Ollama's `Template.Vars`.
fn go_field(src: &str, name: &str) -> bool {
    let pat = format!(".{name}");
    src.match_indices(&pat).any(|(i, _)| !src[i + pat.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_'))
}

/// Ollama's `shouldPreferChatTemplate`: whether it renders a model's prompts
/// with the GGUF's chat template rather than its Ollama (Go) template,
/// comparing what each can do. The GGUF's supports tools if it mentions
/// `tools` or `tool_call`, and thinking if it holds `<think>` and
/// `</think>` (or splits content on `</think>` without
/// `reasoning_content`); the Go template supports tools if it uses
/// `.Tools`, insert with `.Suffix`, thinking with `.Thinking`. The GGUF's
/// wins with more capabilities (unless only the Go template replays tool
/// results), or with the same ones including tools when it carries tool
/// call ids (`[CALL_ID]`) or replays tool results and the Go template doesn't.
fn ollama_prefers_chat_template(go: &str, jinja: &str) -> bool {
    let chat_tools = jinja.contains("tools") || jinja.contains("tool_call");
    let chat_think = (jinja.contains("<think>") && jinja.contains("</think>"))
        || ((jinja.contains("content.split('</think>')") || jinja.contains("content.split(\"</think>\")"))
            && !jinja.contains("reasoning_content")
            && !jinja.contains("<SPECIAL_12>"));
    let chat_round_trip = chat_tools
        && (jinja.contains("tool_calls") || jinja.contains("assistant_tool_call"))
        && (jinja.contains("tool_response")
            || jinja.contains("tool_results")
            || jinja.contains("role'] == 'tool'")
            || jinja.contains("role'] == \"tool\"")
            || jinja.contains("role\"] == 'tool'")
            || jinja.contains("role\"] == \"tool\"")
            || jinja.contains("message.role == 'tool'")
            || jinja.contains("message.role == \"tool\"")
            || jinja.contains("ipython"));
    let go_tools = go_field(go, "Tools");
    let go_insert = go_field(go, "Suffix");
    let go_think = go_field(go, "Thinking");
    let go_round_trip =
        go_tools && go_field(go, "ToolCalls") && (go.contains("eq .Role \"tool\"") || go.contains("tool_response") || go.contains("TOOL_RESULTS"));
    let chat_caps = [chat_tools, chat_think].iter().filter(|&&c| c).count();
    let go_caps = [go_tools, go_insert, go_think].iter().filter(|&&c| c).count();
    if chat_caps > go_caps {
        return !go_round_trip || chat_round_trip;
    }
    let same = chat_caps == go_caps && chat_tools == go_tools && chat_think == go_think;
    if !same || !chat_tools {
        return false;
    }
    if jinja.contains("[CALL_ID]") && jinja.contains("tool_call.id") {
        return true;
    }
    chat_round_trip && !go_round_trip
}

/// Whether a model's prompts come from its GGUF chat template (`jinja`)
/// although it has an Ollama template (`go`), as Ollama does when the
/// GGUF's template can do more (Ollama's `shouldPreferChatTemplate`) and
/// the model's config names no `renderer` or `parser` (Ollama's
/// `OLLAMA_GO_TEMPLATE`, which overrides that choice, is not read). Ollama then runs the model through llama.cpp's
/// server, which renders the template and reads the reply with a parser
/// it picks for that template. vkllm does this where it has that parser:
/// MiniCPM5's template ([`minicpm5_template`]; its Ollama template is plain
/// ChatML with neither tools nor thinking). Other models Ollama would
/// switch (DeepSeek-R1, Llama 3.2 Vision) keep their Ollama template.
pub fn prefers_gguf_template(go: Option<&str>, jinja: Option<&str>, renderer: Option<&str>, parser: Option<&str>) -> bool {
    let (Some(go), Some(jinja)) = (go, jinja) else { return false };
    renderer.is_none_or(str::is_empty)
        && parser.is_none_or(str::is_empty)
        && !go.trim().is_empty()
        && minicpm5_template(jinja)
        && ollama_prefers_chat_template(go, jinja)
}

/// How [`PromptFormat::chat`] puts tags for a message's images into its
/// text before a Go or Jinja template renders it, as Ollama does; the tags
/// N count the conversation's images in order, and [`encode_prompt`] swaps
/// them for the images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageTags {
    /// Ollama's template path (its server's `imageTaggedMessages`; Gemma 3,
    /// LLaVA): each `[img]` in the text becomes a tag, the rest go before the
    /// text with nothing between.
    Template,
    /// A renderer's (`renderContentWithImageTags`; Gemma 4, whose Ollama
    /// renderer vkllm stands in for with the GGUF's template): see
    /// [`render_image_tags`].
    Renderer,
}

impl PromptFormat {
    /// `go`: Ollama's template layer; `jinja`: the GGUF's chat template. A
    /// bare `{{ .Prompt }}` Go template (models Ollama renders in code, such as
    /// Gemma 4) gives way to the Jinja template when there is one.
    pub fn new(go: Option<&str>, jinja: Option<&str>, bos: &str, eos: &str) -> Result<Self> {
        let passthrough = |s: &str| s.trim() == "{{ .Prompt }}";
        if let Some(src) = go.filter(|s| !s.trim().is_empty() && !(passthrough(s) && jinja.is_some())) {
            match GoTemplate::parse(src) {
                Ok(t) => return Ok(PromptFormat { format: Format::Go(t), source: src.to_owned(), image_tags: None, minicpm5: false }),
                Err(e) => {
                    // The error can quote the template, which may be from a request.
                    eprintln!("warning: can't use the model's Ollama template ({e:#}); falling back");
                    runlog::record!("warning: the Ollama template can't be used; falling back");
                }
            }
        }
        let t = ChatTemplate::new(jinja, bos, eos)?;
        Ok(PromptFormat { minicpm5: minicpm5_template(&t.source), source: t.source.clone(), format: Format::Jinja(t), image_tags: None })
    }

    /// For a model: its Ollama template if given (unless Ollama would
    /// prefer the GGUF's, see [`prefers_gguf_template`]), else a built-in
    /// renderer that `renderer` (the `renderer` field of its Ollama config)
    /// names, else the GGUF's template. `parser` is the config's `parser`.
    pub fn for_model(model: &Model, go: Option<&str>, renderer: Option<&str>, parser: Option<&str>) -> Result<Self> {
        let go = go.filter(|g| !prefers_gguf_template(Some(g), model.info.chat_template.as_deref(), renderer, parser));
        if matches!(model.info.architecture.as_str(), "gpt-oss" | "gptoss") && model.info.chat_template.is_none() {
            let usable = go.filter(|g| GoTemplate::parse(g).is_ok());
            return Self::new(Some(usable.unwrap_or(HARMONY)), None, "", "");
        }
        let usable_go = go.is_some_and(|g| !g.trim().is_empty() && g.trim() != "{{ .Prompt }}" && GoTemplate::parse(g).is_ok());
        let nemotron = |v35: bool| Ok(PromptFormat { format: Format::Nemotron3Nano { v35 }, source: nemotron::source(v35), image_tags: None, minicpm5: false });
        let qwen4 = || Ok(PromptFormat { format: Format::Qwen4, source: qwen4::source(), image_tags: None, minicpm5: false });
        let qwen35 = || Ok(PromptFormat { format: Format::Qwen35, source: qwen35::source(), image_tags: None, minicpm5: false });
        let inkling2 = || Ok(PromptFormat { format: Format::Inkling2, source: inkling2::source(), image_tags: None, minicpm5: false });
        match renderer {
            _ if usable_go => {}
            // Qwen 4's GGUF template is "for compatibility only"; Ollama renders it in code.
            Some("qwen4") => return qwen4(),
            _ if model.info.architecture == "qwen4exp" => return qwen4(),
            // Qwen 3.5/3.6 tags ship a bare `{{ .Prompt }}` template (or none)
            // and name this renderer; a GGUF without a config gets it too.
            Some("qwen3.5") => return qwen35(),
            _ if matches!(model.info.architecture.as_str(), "qwen35" | "qwen35moe") => return qwen35(),
            // Inkling 2's GGUF template is Hugging Face's (with `{% generation %}`
            // blocks); Ollama renders it in code.
            Some("inkling2") => return inkling2(),
            _ if matches!(model.info.architecture.as_str(), "inkling2" | "inkling2_loop") => return inkling2(),
            _ if model.info.architecture == "ergo" => {
                return Ok(PromptFormat { format: Format::Ergo, source: ergo::source(), image_tags: None, minicpm5: false });
            }
            Some("nemotron-3-nano") => return nemotron(false),
            Some("nemotron-3.5-nano") => return nemotron(true),
            _ if matches!(model.info.architecture.as_str(), "nemotron_h" | "nemotron_h_moe") && model.info.chat_template.is_none() => {
                return nemotron(false);
            }
            _ => {}
        }
        let tok = &model.tokenizer;
        let text = |id: Option<u32>| id.map(|i| tok.token_text(i).to_owned()).unwrap_or_default();
        let mut f = Self::new(go, model.info.chat_template.as_deref(), &text(tok.bos), &text(tok.eos))?;
        if model.image_tags() {
            f.image_tags = Some(if renderer.is_some() { ImageTags::Renderer } else { ImageTags::Template });
        }
        Ok(f)
    }

    /// `ollama` (Go template), `jinja`, or `renderer` (built in).
    pub fn kind(&self) -> &'static str {
        match self.format {
            Format::Go(_) => "ollama",
            Format::Jinja(_) => "jinja",
            Format::Nemotron3Nano { .. } | Format::Qwen4 | Format::Qwen35 | Format::Inkling2 | Format::Ergo => "renderer",
        }
    }

    /// Capabilities a built-in renderer adds to what the template text shows
    /// (Ollama takes them from the renderer and parser).
    pub fn renderer_capabilities(&self) -> &'static [&'static str] {
        match self.format {
            Format::Nemotron3Nano { .. } | Format::Qwen4 | Format::Qwen35 | Format::Inkling2 | Format::Ergo => &["tools", "thinking"],
            _ => &[],
        }
    }

    /// Whether the template can place a suffix (fill-in-the-middle).
    pub fn supports_suffix(&self) -> bool {
        matches!(&self.format, Format::Go(_)) && self.source.contains(".Suffix")
    }

    /// Renders a conversation, ending where the assistant's reply starts.
    pub fn chat(&self, messages: &[Message], tools: Option<&Value>, think: Option<&Think>) -> Result<String> {
        match &self.format {
            // llama.cpp's server passes `enable_thinking` (true unless told otherwise).
            Format::Jinja(t) => t.render(&self.tagged(messages), tools, true, think.map(Think::enabled).or(self.minicpm5.then_some(true))),
            Format::Go(t) => go_execute(t, &self.tagged(messages), tools, think),
            Format::Nemotron3Nano { v35 } => Ok(nemotron::render(messages, tools, think, *v35)),
            Format::Qwen4 => Ok(qwen4::render(messages, tools, think)),
            Format::Qwen35 => Ok(qwen35::render(messages, tools, think)),
            Format::Inkling2 => inkling2::render(messages, tools, think),
            Format::Ergo => ergo::render(messages, tools, think),
        }
    }

    /// The messages with their images' tags in their text (see [`ImageTags`]).
    fn tagged<'a>(&self, messages: &'a [Message]) -> std::borrow::Cow<'a, [Message]> {
        let Some(style) = self.image_tags.filter(|_| messages.iter().any(|m| !m.images.is_empty())) else {
            return std::borrow::Cow::Borrowed(messages);
        };
        let mut out = messages.to_vec();
        let mut offset = 0;
        for m in &mut out {
            let n = m.images.len();
            m.content = match style {
                ImageTags::Renderer => render_image_tags(&m.content, n, offset),
                ImageTags::Template => template_image_tags(&m.content, n, offset),
            };
            offset += n;
        }
        std::borrow::Cow::Owned(out)
    }

    /// `/api/generate`: a system prompt and one user prompt (and optional
    /// suffix), with the request's `images` (base64) on the user message (as
    /// Ollama does for renderers; templates mostly ignore them).
    pub fn generate(&self, system: &str, prompt: &str, suffix: &str, think: Option<&Think>, images: &[String]) -> Result<String> {
        if !suffix.is_empty() {
            let Format::Go(t) = &self.format else { bail!("template does not support insert") };
            if !self.supports_suffix() {
                bail!("template does not support insert");
            }
            let data = values(&[], None, think, &[("Prompt", prompt), ("Suffix", suffix), ("Response", "")], "");
            return t.execute(&data);
        }
        let mut msgs = Vec::new();
        if !system.is_empty() {
            msgs.push(Message::new("system", system));
        }
        let mut user = Message::new("user", prompt);
        user.images = images.to_vec();
        msgs.push(user);
        self.chat(&msgs, None, think)
    }
}

fn s(v: &str) -> V {
    V::str(v)
}

fn tool_call_v(c: &crate::chat::ToolCall) -> V {
    let f = V::Struct(Arc::new(vec![
        ("Name", "name", s(&c.function.name)),
        ("Arguments", "arguments", V::from_json(&c.function.arguments)),
    ]));
    V::Struct(Arc::new(vec![("Function", "function", f)]))
}

fn message_v(m: &Message) -> V {
    V::Struct(Arc::new(vec![
        ("Role", "role", s(&m.role)),
        ("Content", "content", s(&m.content)),
        ("Thinking", "thinking", s(m.thinking.as_deref().unwrap_or(""))),
        ("Images", "images", V::List(Arc::new(m.images.iter().map(|i| s(i)).collect()))),
        ("ToolCalls", "tool_calls", V::List(Arc::new(m.tool_calls.iter().map(tool_call_v).collect()))),
        ("ToolName", "tool_name", s(m.tool_name.as_deref().unwrap_or(""))),
    ]))
}

fn property_v(p: &Value) -> V {
    let get = |k: &str| p.get(k).map(V::from_json).unwrap_or(V::Nil);
    let any_of = match p.get("anyOf") {
        Some(Value::Array(a)) => V::List(Arc::new(a.iter().map(property_v).collect())),
        _ => V::Nil,
    };
    V::Struct(Arc::new(vec![
        ("AnyOf", "anyOf", any_of),
        ("Type", "type", get("type")),
        ("Items", "items", get("items")),
        ("Description", "description", get("description")),
        ("Enum", "enum", get("enum")),
    ]))
}

/// Ollama's api.Tool, from the request's JSON.
fn tool_v(t: &Value) -> V {
    let f = t.get("function").unwrap_or(&Value::Null);
    let params = f.get("parameters").unwrap_or(&Value::Null);
    let props = match params.get("properties") {
        Some(Value::Object(o)) => V::Map(Arc::new(o.iter().map(|(k, v)| (k.clone(), property_v(v))).collect())),
        _ => V::Nil,
    };
    let get = |v: &Value, k: &str| v.get(k).map(V::from_json).unwrap_or(V::Nil);
    let parameters = V::Struct(Arc::new(vec![
        ("Type", "type", get(params, "type")),
        ("Defs", "$defs", get(params, "$defs")),
        ("Items", "items", get(params, "items")),
        ("Required", "required", get(params, "required")),
        ("Properties", "properties", props),
    ]));
    let function = V::Struct(Arc::new(vec![
        ("Name", "name", get(f, "name")),
        ("Description", "description", get(f, "description")),
        ("Parameters", "parameters", parameters),
    ]));
    V::Struct(Arc::new(vec![("Type", "type", get(t, "type")), ("Function", "function", function)]))
}

/// The value map Ollama passes to templates.
fn values(messages: &[Message], tools: Option<&Value>, think: Option<&Think>, extra: &[(&'static str, &str)], system: &str) -> V {
    let tools = match tools {
        Some(Value::Array(a)) if !a.is_empty() => V::List(Arc::new(a.iter().map(tool_v).collect())),
        _ => V::Nil,
    };
    let mut fields: Vec<(&'static str, &'static str, V)> = vec![
        ("System", "", s(system)),
        ("Messages", "", V::List(Arc::new(messages.iter().map(message_v).collect()))),
        ("Tools", "", tools),
        ("Response", "", s("")),
        ("Think", "", V::Bool(think.is_some_and(Think::enabled))),
        ("ThinkLevel", "", s(match think {
            Some(Think::Level(l)) => l,
            _ => "",
        })),
        ("IsThinkSet", "", V::Bool(think.is_some())),
    ];
    for (k, v) in extra {
        match fields.iter_mut().find(|f| f.0 == *k) {
            Some(f) => f.2 = s(v),
            None => fields.push((k, "", s(v))),
        }
    }
    V::Struct(Arc::new(fields))
}

/// Ollama's `collate`: merges consecutive same-role messages and gathers the system prompt.
fn collate(messages: &[Message]) -> (String, Vec<Message>) {
    let system: Vec<&str> = messages.iter().filter(|m| m.role == "system").map(|m| m.content.as_str()).collect();
    let mut out: Vec<Message> = Vec::new();
    for m in messages {
        match out.last_mut() {
            Some(last) if last.role == m.role => {
                last.content.push_str("\n\n");
                last.content.push_str(&m.content);
            }
            _ => out.push(m.clone()),
        }
    }
    (system.join("\n\n"), out)
}

fn go_execute(t: &GoTemplate, messages: &[Message], tools: Option<&Value>, think: Option<&Think>) -> Result<String> {
    let (system, msgs) = collate(messages);
    if t.uses_messages {
        return t.execute(&values(&msgs, tools, think, &[], &system));
    }
    // Classic templates: one render per (system, prompt, response) turn; the
    // last one stops where the response would go.
    const MARK: &str = "\u{0}RESPONSE\u{0}";
    let mut out = String::new();
    let (mut sys, mut prompt, mut response) = (String::new(), String::new(), String::new());
    let flush = |sys: &mut String, prompt: &mut String, response: &mut String, out: &mut String| -> Result<()> {
        let v = values(&[], tools, think, &[("Prompt", prompt), ("Response", response)], sys);
        out.push_str(&t.execute(&v)?);
        // Ollama appends {{ .Response }} to templates that mention neither it nor .Messages.
        if !t.uses_response {
            out.push_str(response);
        }
        sys.clear();
        prompt.clear();
        response.clear();
        Ok(())
    };
    for m in &msgs {
        match m.role.as_str() {
            "system" => {
                if !prompt.is_empty() || !response.is_empty() {
                    flush(&mut sys, &mut prompt, &mut response, &mut out)?;
                }
                sys = m.content.clone();
            }
            "user" => {
                if !response.is_empty() {
                    flush(&mut sys, &mut prompt, &mut response, &mut out)?;
                }
                prompt = m.content.clone();
            }
            "assistant" => response = m.content.clone(),
            _ => {}
        }
    }
    let v = values(&[], tools, think, &[("Prompt", &prompt), ("Response", MARK)], &sys);
    let mut last = t.execute(&v)?;
    if let Some(cut) = last.find(MARK) {
        last.truncate(cut);
    }
    out.push_str(&last);
    Ok(out)
}

/// A message's text with its `images` images placed as Ollama's image tags
/// (its `renderContentWithImageTags`, which its server's built-in renderers
/// use): unless the text already holds `[img-`, each `[img]` in it becomes
/// `[img-N]`, N counting the conversation's images from `offset`, and
/// images left over go before the text as tags (then a space, unless the
/// text is empty or starts with whitespace). [`encode_prompt`] swaps the
/// tags for the images' placeholders.
fn render_image_tags(content: &str, images: usize, offset: usize) -> String {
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

/// A message's text with its `images` images placed as Ollama's server
/// does for templates (`imageTaggedMessages`): each `[img]` becomes
/// `[img-N]`, N counting the conversation's images from `offset`, and
/// images left over go before the text as tags, with nothing between.
fn template_image_tags(content: &str, images: usize, offset: usize) -> String {
    let mut content = content.to_owned();
    let mut prefix = String::new();
    for i in offset..offset + images {
        let tag = format!("[img-{i}]");
        match content.find("[img]") {
            Some(at) => content.replace_range(at..at + "[img]".len(), &tag),
            None => prefix.push_str(&tag),
        }
    }
    prefix + &content
}

/// Tokenizes an already-templated prompt, adding BOS if the model wants it
/// and the template didn't include it.
pub fn encode(model: &Model, text: &str) -> Vec<u32> {
    let tok = &model.tokenizer;
    let mut ids = tok.encode(text, false, true);
    if tok.add_bos
        && let Some(b) = tok.bos
        && ids.first() != Some(&b)
    {
        ids.insert(0, b);
    }
    ids
}

/// [`encode`] for a prompt that may place images: for a model with
/// [`Model::image_tags`] and images given ([`Model::set_images`]), the first
/// `[img-N]` tag of each image N marks a place for an image (the tags
/// Ollama's runner swaps for llama.cpp's media marker, first occurrence each),
/// and the images fill those places in text order (as llama.cpp's
/// `mtmd_tokenize` pairs markers and images): each as [`Model::image_len`]
/// [`IMAGE_EMBD`] placeholders between the family's [`Model::image_wrap`]
/// tokens (`<|vision_start|>` and `<|vision_end|>` for Qwen; none for
/// LLaVA and Inkling 2; `<|audio>` and `<audio|>` around a sound file for Gemma 4
/// E2B/E4B, see [`Model::media_wrap`]), the text around them tokenized as
/// before. An image without a tag
/// is an error.
pub fn encode_prompt(model: &Model, text: &str) -> Result<Vec<u32>> {
    if !model.image_tags() || model.image_len(0).is_none() {
        return Ok(encode(model, text));
    }
    let mut places = Vec::new();
    for i in 0.. {
        if model.image_len(i).is_none() {
            break;
        }
        let tag = format!("[img-{i}]");
        let at = text.find(&tag).with_context(|| format!("image {i} has no {tag} tag in the prompt"))?;
        places.push((at, at + tag.len()));
    }
    places.sort();
    let tok = &model.tokenizer;
    let mut out = Vec::new();
    let mut from = 0;
    // The k-th place in the text takes image k.
    for (k, &(start, end)) in places.iter().enumerate() {
        let wrap = model.media_wrap(k);
        out.extend(tok.encode(&text[from..start], false, true));
        out.extend(wrap.map(|w| w.0));
        out.extend(std::iter::repeat_n(IMAGE_EMBD, model.image_len(k).unwrap_or(0)));
        out.extend(wrap.map(|w| w.1));
        from = end;
    }
    out.extend(tok.encode(&text[from..], false, true));
    if tok.add_bos
        && let Some(b) = tok.bos
        && out.first() != Some(&b)
    {
        out.insert(0, b);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classic_template_turns() {
        let f = PromptFormat::new(Some("{{ .System }}\nUSER: {{ .Prompt }}\nASSISTANT:{{ .Response }}</s>"), None, "", "").unwrap();
        let msgs = vec![Message::new("system", "Be nice."), Message::new("user", "Hi"), Message::new("assistant", "Hello!"), Message::new("user", "Bye")];
        assert_eq!(f.chat(&msgs, None, None).unwrap(), "Be nice.\nUSER: Hi\nASSISTANT:Hello!</s>\nUSER: Bye\nASSISTANT:");
    }

    #[test]
    fn builtin_harmony() {
        let f = PromptFormat::new(Some(HARMONY), None, "", "").unwrap();
        let tools = serde_json::json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City"}}}}}]);
        let mut a = Message::new("assistant", "");
        a.tool_calls.push(crate::chat::ToolCall { function: crate::chat::ToolCallFunction { name: "get_weather".into(), arguments: serde_json::json!({"city": "Oslo"}) } });
        let mut t = Message::new("tool", "{\"t\":3}");
        t.tool_name = Some("get_weather".into());
        let out = f.chat(&[Message::new("system", "Be brief."), Message::new("user", "Weather?"), a, t], Some(&tools), Some(&Think::Level("high".into()))).unwrap();
        assert!(out.contains("Reasoning: high"));
        assert!(out.contains("type get_weather = (_: {\n  // City\n  city: string,\n}) => any;"), "{out}");
        assert!(out.contains("# Instructions\n\nBe brief.<|end|><|start|>user<|message|>Weather?<|end|>"));
        assert!(out.contains("<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Oslo\"}<|call|>"));
        assert!(out.ends_with("<|start|>functions.get_weather to=assistant<|message|>{\"t\":3}<|end|><|start|>assistant"));
    }

    #[test]
    fn template_without_response_keeps_history() {
        // llava's Ollama template.
        let f = PromptFormat::new(Some("{{ .System }}\nUSER: {{ .Prompt }}\nASSSISTANT:"), None, "", "").unwrap();
        let msgs = vec![Message::new("user", "Hi"), Message::new("assistant", "Hello!"), Message::new("user", "Bye")];
        assert_eq!(f.chat(&msgs, None, None).unwrap(), "\nUSER: Hi\nASSSISTANT:Hello!\nUSER: Bye\nASSSISTANT:");
    }

    #[test]
    fn messages_template_with_tools() {
        let src = "{{- if .Tools }}T:{{ range .Tools }}{{ .Function }}{{ end }};{{ end }}{{- range $i, $_ := .Messages }}{{ .Role }}={{ .Content }}{{ range .ToolCalls }}[{{ .Function.Name }} {{ .Function.Arguments }}]{{ end }};{{ end }}";
        let f = PromptFormat::new(Some(src), None, "", "").unwrap();
        let tools = serde_json::json!([{"type": "function", "function": {"name": "w", "description": "d", "parameters": {"type": "object", "required": ["c"], "properties": {"c": {"type": "string"}}}}}]);
        let mut call = Message::new("assistant", "");
        call.tool_calls.push(crate::chat::ToolCall { function: crate::chat::ToolCallFunction { name: "w".into(), arguments: serde_json::json!({"c": "Paris"}) } });
        let out = f.chat(&[Message::new("user", "hi"), Message::new("user", "there"), call], Some(&tools), None).unwrap();
        assert_eq!(
            out,
            "T:{\"name\":\"w\",\"description\":\"d\",\"parameters\":{\"type\":\"object\",\"required\":[\"c\"],\"properties\":{\"c\":{\"type\":\"string\"}}}};user=hi\n\nthere;assistant=[w {\"c\":\"Paris\"}];"
        );
    }
}
