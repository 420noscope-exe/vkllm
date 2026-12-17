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

/// MiniCPM5's GGUF template (`tests/data/minicpm5.jinja`), which Ollama
/// prefers to its own plain ChatML template and renders through llama.cpp:
/// the expected prompts are llama.cpp's (`common_chat_templates_apply`, with
/// `enable_thinking` unset, false, and with tools).
#[test]
fn minicpm5_template() {
    let jinja = include_str!("data/minicpm5.jinja");
    let go = "<s>{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}{{ range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n";
    assert!(engine::prompt::minicpm5_template(jinja));
    assert!(engine::prompt::prefers_gguf_template(Some(go), Some(jinja), None, None));
    assert!(!engine::prompt::prefers_gguf_template(Some(go), Some(jinja), None, Some("qwen3")));
    assert!(!engine::prompt::prefers_gguf_template(Some(go), Some("{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}"), None, None));
    let f = PromptFormat::new(None, Some(jinja), "<s>", "</s>").unwrap();
    assert!(f.minicpm5);
    let msgs = conversation();
    // llama.cpp's server passes enable_thinking=true unless told otherwise.
    assert_eq!(f.chat(&msgs[..2], None, None).unwrap(), "<s><|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n");
    assert_eq!(f.chat(&msgs[..2], None, Some(&Think::On)).unwrap(), "<s><|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n");
    assert_eq!(f.chat(&msgs[..2], None, Some(&Think::Off)).unwrap(), "<s><|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    assert_eq!(f.chat(&msgs, Some(&tools()), None).unwrap(), "<s><|im_start|>system\nYou are helpful.\n\n# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather\", \"parameters\": {\"type\": \"object\", \"required\": [\"city\"], \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name\"}}}}}\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param><|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\nHello! How can I help?<|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<function name=\"get_weather\"><param name=\"city\">Paris</param></function><|im_end|>\n<|im_start|>user\n<tool_response>\n{\"temp\": 21}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n");
    // tojson(ensure_ascii=False): non-ASCII text kept, floats as Python writes them.
    let uni = serde_json::json!([{"type": "function", "function": {"name": "wetter", "description": "Wetter für Zürich — ✓ \"quoted\"",
        "parameters": {"type": "object", "properties": {"t": {"type": "number", "description": "Temp 1.5e-7"}}}}}]);
    assert_eq!(f.chat(&[Message::new("user", "Hi")], Some(&uni), None).unwrap(), "<s><|im_start|>system\n# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"wetter\", \"description\": \"Wetter für Zürich — ✓ \\\"quoted\\\"\", \"parameters\": {\"type\": \"object\", \"properties\": {\"t\": {\"type\": \"number\", \"description\": \"Temp 1.5e-7\"}}}}}\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param><|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n");
}
