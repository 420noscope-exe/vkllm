//! Compiles the WGSL kernels in `shaders/` to SPIR-V with naga at build time,
//! so neither the build nor the user needs a shader compiler or Vulkan SDK.
//!
//! Shaders can pull in other files with a `//!include name` line
//! (`shaders/name.wgsl`). Templated shaders include `quant`, which is replaced
//! by each weight format in turn (`shaders/quant/<format>.wgsl`), producing
//! one kernel per format, e.g. `mul_mat_vec_q4_k`. Lines between `//!if
//! <flag>` and `//!endif` are compiled only into a `<name>_<flag>` variant
//! (see [`FLAGS`]); the plain kernel leaves them out.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::{env, fs};

/// Weight formats with matmul kernels.
const QUANTS: &[&str] = &["f32", "f16", "bf16", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "iq2_xxs", "iq4_nl", "mxfp4", "nvfp4", "q8_a"];
/// Shaders compiled once per weight format.
const PER_QUANT: &[&str] = &["mul_mat_vec", "mul_mat", "mul_mat_vec_id", "mul_mat_small", "mul_mat_vec_mt"];
/// Rows per subgroup compiled for the matrix-vector kernels (NR in the
/// shaders); the NR = 1 kernels have no suffix, the others end in `_r<NR>`.
const GEMV_ROWS: &[u32] = &[1, 2, 4];
/// Formats with an 8-bit decoder (quant8/) for mul_mat_q8.
const QUANTS8: &[&str] = &["q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q4_k", "q6_k", "iq4_nl", "mxfp4", "nvfp4", "q8_a"];
/// Shaders compiled once.
const PLAIN: &[&str] = &[
    "rms_norm", "rms_resid", "rms_expert", "rope", "kv_store", "attn_scores", "softmax", "attn_values", "attn_merge", "glu", "add", "scale", "moe_route",
    "moe_combine", "penalize", "topk", "flash_attn", "ln_mod", "gate_add", "rope_tab", "swiglu", "ew", "group_norm",
    "group_norm_apply", "conv2d", "softmax_rows", "flash_prefill", "qk_rope_store", "flash_decode",
    "flash_decode_merge", "quantize_q8", "glu_fused", "moe_wscale", "ssm_conv", "ssm_scan", "ssm_scan_r4", "ssm_norm", "moe_sort",
    "moe_route_sigmoid", "nextn_concat", "layer_norm", "hc_norm", "hc_split", "hc_pre", "hc_post", "attn_gate", "gdn_prep",
    "gdn_scan", "gdn_norm", "ple_gate", "ple_conv", "qsa_pool", "qsa_score", "qsa_select", "qsa_mask", "shexp_add", "ple_mul",
    "audio_attn", "glu_dwconv", "ink_mix", "ink_cat_norm", "ink_ctrl", "ink_conv", "ink_qkv", "ink_softmax", "ink_situ", "ink_gate",
    "spark_mix", "spark_gather", "spark_gate",
];

/// Flags for `//!if <flag>` … `//!endif` blocks: a plain shader that has
/// such a block is also compiled as `<name>_<flag>` with the block kept
/// (`snap`: Mamba2 kernels that save state snapshots for speculative decoding;
/// `mrope`: `qk_rope_store`, `rope` and `qsa_pool` with per-token M-RoPE
/// positions, for Qwen 3.5/3.6 and Qwen 4 prompts with images).
const FLAGS: &[&str] = &["snap", "mrope"];

/// Keeps the lines between `//!if <f>` and `//!endif` only when `f` is
/// `flag` (blocks don't nest), and drops the marker lines.
fn select(src: &str, flag: Option<&str>) -> String {
    let mut out = String::new();
    let mut block: Option<&str> = None;
    for line in src.lines() {
        let t = line.trim();
        if let Some(f) = t.strip_prefix("//!if ") {
            assert!(block.is_none(), "nested //!if");
            block = Some(f.trim());
        } else if t == "//!endif" {
            assert!(block.take().is_some(), "//!endif without //!if");
        } else if block.is_none() || block == flag {
            out.push_str(line);
            out.push('\n');
        }
    }
    assert!(block.is_none(), "//!if without //!endif");
    out
}

fn expand(dir: &Path, src: &str, vars: &HashMap<&str, &str>, depth: u32) -> String {
    assert!(depth < 8, "include nesting too deep");
    let mut out = String::new();
    for line in src.lines() {
        if let Some(name) = line.trim().strip_prefix("//!include ") {
            let name = name.trim();
            let path = match vars.get(name) {
                // `quant` → quant/<format>.wgsl, `quant8` → quant8/<format>.wgsl.
                Some(q) => dir.join(name).join(format!("{q}.wgsl")),
                None => dir.join(format!("{name}.wgsl")),
            };
            println!("cargo:rerun-if-changed={}", path.display());
            let inc = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            out.push_str(&expand(dir, &inc, vars, depth + 1));
            // Formats with a lookup table in workgroup memory fill it in
            // `quant_init`, which every matmul kernel calls first; the rest
            // get an empty one.
            if name == "quant" && !inc.contains("fn quant_init") {
                out.push_str("fn quant_init(li: u32) {}\n");
            }
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

fn compile(name: &str, source: &str, out_dir: &Path) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}:\n{}", e.emit_to_string_with_path(source, name)));
    // FLOAT16_IN_FLOAT32 only covers pack/unpack2x16float (GLSL.std.450
    // PackHalf2x16), which needs no device feature.
    let caps = naga::valid::Capabilities::SUBGROUP
        | naga::valid::Capabilities::IMMEDIATES
        | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}:\n{}", e.emit_to_string_with_path(source, name)));
    let unchecked = naga::proc::BoundsCheckPolicy::Unchecked;
    let options = naga::back::spv::Options {
        // SPIR-V 1.3 = Vulkan 1.1, which has subgroup operations.
        lang_version: (1, 3),
        flags: naga::back::spv::WriterFlags::empty(),
        // Kernels index buffers with sizes they are dispatched for; skipping
        // naga's per-access clamping keeps the inner loops tight.
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: unchecked,
            buffer: unchecked,
            image_load: unchecked,
            binding_array: unchecked,
        },
        zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None,
        force_loop_bounding: false,
        ..Default::default()
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, None)
        .unwrap_or_else(|e| panic!("{name}: SPIR-V generation failed: {e}"));
    check_capabilities(name, &words);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    fs::write(out_dir.join(format!("{name}.spv")), bytes).unwrap();
    if env::var_os("VKLLM_DUMP_WGSL").is_some() {
        fs::write(out_dir.join(format!("{name}.wgsl")), source).unwrap();
    }
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let dir = Path::new("shaders");
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=VKLLM_DUMP_WGSL");

    let mut names = Vec::new();
    for shader in PLAIN {
        let path = dir.join(format!("{shader}.wgsl"));
        println!("cargo:rerun-if-changed={}", path.display());
        let full = expand(dir, &fs::read_to_string(&path).unwrap(), &HashMap::new(), 0);
        let src = select(&full, None);
        compile(shader, &src, &out_dir);
        names.push(shader.to_string());
        for flag in FLAGS {
            if full.lines().any(|l| l.trim() == format!("//!if {flag}")) {
                let name = format!("{shader}_{flag}");
                compile(&name, &select(&full, Some(flag)), &out_dir);
                names.push(name);
            }
        }
        // Head-size variants: `{shader}_d64` from `const D: u32 = 128u;`.
        if src.contains("const D: u32 = 128u;") && *shader != "flash_attn" {
            let name = format!("{shader}_d64");
            compile(&name, &src.replace("const D: u32 = 128u;", "const D: u32 = 64u;"), &out_dir);
            names.push(name);
        }
        // Prompt attention for 256-wide heads (Gemma 3 and Gemma 4's
        // sliding-window layers): half as many keys per V slab, same shared memory.
        if *shader == "flash_prefill" {
            let wide = src.replace("const D: u32 = 128u;", "const D: u32 = 256u;").replace("const VS: u32 = 16u;", "const VS: u32 = 8u;");
            assert!(wide.contains("const D: u32 = 256u;") && wide.contains("const VS: u32 = 8u;"), "flash_prefill_d256 template");
            compile("flash_prefill_d256", &wide, &out_dir);
            names.push("flash_prefill_d256".to_string());
        }
        // Vision encoders' other head widths: 80 (Llama 3.2 Vision,
        // `flash_attn_d80`), 64 and 72 (Qwen 3.5/3.6's, `flash_attn_d64` and
        // `flash_attn_d72`; 72 is no multiple of 16, so it takes the
        // `ragged` lines, which keep the last output dimensions in bounds).
        if *shader == "flash_attn" {
            for (d, dc, ragged) in [(80, 16, false), (64, 32, false), (72, 8, true)] {
                let base = if ragged { select(&full, Some("ragged")) } else { src.clone() };
                let v = base.replace("const D: u32 = 128u;", &format!("const D: u32 = {d}u;")).replace("const DC: u32 = 32u;", &format!("const DC: u32 = {dc}u;"));
                assert!(v.contains(&format!("const D: u32 = {d}u;")) && v.contains(&format!("const DC: u32 = {dc}u;")), "flash_attn: head size constants not found");
                let name = format!("flash_attn_d{d}");
                compile(&name, &v, &out_dir);
                names.push(name);
            }
        }
        // Attention variants with 4 query heads per workgroup (heads up to 512 wide): `{shader}_rep4`.
        if src.contains("const REP: u32 = 8u;") {
            let name = format!("{shader}_rep4");
            compile(&name, &src.replace("const REP: u32 = 8u;", "const REP: u32 = 4u;"), &out_dir);
            names.push(name);
        }
    }
    for shader in PER_QUANT {
        let path = dir.join(format!("{shader}.wgsl"));
        println!("cargo:rerun-if-changed={}", path.display());
        let template = fs::read_to_string(&path).unwrap();
        for q in QUANTS {
            let vars = HashMap::from([("quant", *q)]);
            let src = expand(dir, &template, &vars, 0);
            let rows: &[u32] = if src.contains("const NR: u32 = 1u;") { GEMV_ROWS } else { &[1] };
            for &nr in rows {
                let name = if nr == 1 { format!("{shader}_{q}") } else { format!("{shader}_{q}_r{nr}") };
                compile(&name, &src.replace("const NR: u32 = 1u;", &format!("const NR: u32 = {nr}u;")), &out_dir);
                names.push(name);
            }
        }
    }

    for shader in ["mul_mat_q8", "mul_mat_id_q8"] {
        let path = dir.join(format!("{shader}.wgsl"));
        println!("cargo:rerun-if-changed={}", path.display());
        let template = fs::read_to_string(&path).unwrap();
        for q in QUANTS8 {
            let src = expand(dir, &template, &HashMap::from([("quant8", *q)]), 0);
            let name = format!("{shader}_{q}");
            compile(&name, &src, &out_dir);
            names.push(name);
        }
    }

    let mut rs = String::from("// Generated by build.rs.\npub static SPIRV: &[(&str, &[u8])] = &[\n");
    for n in &names {
        writeln!(rs, "    ({n:?}, include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.spv\"))),").unwrap();
    }
    rs.push_str("];\n");
    fs::write(out_dir.join("spirv.rs"), rs).unwrap();
}

/// Fails the build if a kernel would need a SPIR-V capability (and so a
/// device feature) beyond core Vulkan 1.1 compute with subgroup arithmetic.
fn check_capabilities(name: &str, words: &[u32]) {
    // Shader, GroupNonUniform, GroupNonUniformArithmetic, DotProduct*.
    const ALLOWED: &[u32] = &[1, 61, 63, 6019, 6018, 6016, 6017];
    let mut i = 5;
    while i < words.len() {
        let (len, op) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        if op == 17 && !ALLOWED.contains(&words[i + 1]) {
            panic!("{name}: needs SPIR-V capability {}", words[i + 1]);
        }
        i += len.max(1);
    }
}
