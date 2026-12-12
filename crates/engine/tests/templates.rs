//! Renders real Ollama templates. With `VKLLM_TEMPLATE_DIR` set, every
//! `*.template` file in it is rendered and printed; for downloaded models with
//! both an Ollama and a GGUF template, both renderings are printed.

use engine::chat::{Message, ToolCall, ToolCallFunction};
use engine::prompt::{PromptFormat, Think};

fn conversation() -> Vec<Message> {
    let mut call = Message::new("assistant", "");
    call.tool_calls.push(ToolCall { function: ToolCallFunction { name: "get_weather".into(), arguments: serde_json::json!({"city": "Paris"}) } });
    let mut tool = Message::new("tool", "{\"temp\": 21}");
    tool.tool_name = Some("get_weather".into());
    vec![
        Message::new("system", "You are helpful."),
        Message::new("user", "Hi!"),
        Message::new("assistant", "Hello! How can I help?"),
        Message::new("user", "Weather in Paris?"),
        call,
        tool,
    ]
}

fn tools() -> serde_json::Value {
    serde_json::json!([{"type": "function", "function": {"name": "get_weather", "description": "Get the weather",
        "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string", "description": "City name"}}}}}])
}

#[test]
fn render_template_files() {
    let Ok(dir) = std::env::var("VKLLM_TEMPLATE_DIR") else { return };
    let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "template")).collect();
    paths.sort();
    for p in paths {
        let src = std::fs::read_to_string(&p).unwrap();
        let f = PromptFormat::new(Some(&src), None, "", "").unwrap();
        assert_eq!(f.kind(), "ollama", "{} did not parse", p.display());
        let msgs = conversation();
        let out = f.chat(&msgs, Some(&tools()), Some(&Think::On)).unwrap_or_else(|e| panic!("{}: {e:#}", p.display()));
        println!("===== {} (tools, think)\n{out}", p.file_name().unwrap().to_string_lossy());
        let out = f.chat(&msgs[..2], None, None).unwrap();
        println!("----- (first turn, no tools)\n{out}");
    }
}

#[test]
fn ollama_vs_gguf_templates() {
    let Ok(store) = registry::Store::open_default() else { return };
    for name in ["qwen2.5:0.5b", "qwen3:0.6b", "llama3.2:1b", "smollm2:135m", "tinyllama"] {
        let Some(m) = store.get(&registry::ModelName::parse(name).unwrap()).unwrap() else { continue };
        let go = m.template(&store).unwrap();
        let f = gguf::GgufFile::open(m.model_path(&store).unwrap()).unwrap();
        let jinja = f.get_str("tokenizer.chat_template").map(str::to_owned);
        let msgs = &conversation()[..4];
        let a = PromptFormat::new(go.as_deref(), None, "", "").unwrap();
        let b = PromptFormat::new(None, jinja.as_deref(), "<s>", "</s>").unwrap();
        let ra = a.chat(msgs, None, None).unwrap();
        let rb = b.chat(msgs, None, None).unwrap();
        println!("===== {name}: ollama ({}) {} gguf ({})", a.kind(), if ra == rb { "==" } else { "!=" }, b.kind());
        if ra != rb {
            println!("--- ollama:\n{ra}\n--- gguf:\n{rb}");
        }
    }
}

/// Gemma 4's GGUF template (`tests/data/gemma4.jinja`): Ollama's template for
/// it is a bare `{{ .Prompt }}` (Ollama renders Gemma 4 in Go code), so the
/// Jinja template is used instead.
#[test]
fn gemma4_template() {
    let jinja = include_str!("data/gemma4.jinja");
    let f = PromptFormat::new(Some("{{ .Prompt }}"), Some(jinja), "<bos>", "<eos>").unwrap();
    assert_eq!(f.kind(), "jinja");
    let msgs = conversation();
    let plain = f.chat(&msgs[..2], None, None).unwrap();
    println!("===== gemma4 (plain)\n{plain}");
    assert_eq!(plain, "<bos><|turn>system\nYou are helpful.<turn|>\n<|turn>user\nHi!<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
    let think = f.chat(&msgs[..2], None, Some(&Think::On)).unwrap();
    assert!(think.ends_with("<|turn>model\n") && think.contains("<|think|>"), "{think}");
    let tools = f.chat(&msgs, Some(&tools()), Some(&Think::On)).unwrap();
    println!("===== gemma4 (tools, think)\n{tools}");
    assert!(tools.contains("<|tool>declaration:get_weather{") && tools.contains("<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>"), "{tools}");
}
