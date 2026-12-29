//! LLM inference on Vulkan compute.

pub mod arch;
pub mod devices;
pub mod generate;
pub mod image;
pub mod gotmpl;
pub mod json;
pub mod kernels;
pub mod chat;
pub mod clip_vision;
pub mod gemma_audio;
pub mod gemma_vision;
pub mod inkling_vision;
pub mod model;
pub mod output;
pub mod placement;
pub mod prompt;
mod quiet;
pub mod qwen_vision;
pub mod reference;
pub mod sampler;
mod stream_io;
pub use stream_io::system_memory;
pub mod repack;
pub mod tokenizer;
pub mod vision_prep;
pub mod vision;

pub use arch::{Activation, Arch, Gating, HParams, RopeScaling};
pub use model::{LoadOptions, Model, ModelInfo, NoRoom, ShardInfo, Sharing};
pub use gpu;

/// Whether this engine runs models of `architecture`: the
/// `general.architecture` of a GGUF file, or an image model's pipeline.
pub fn can_run(architecture: &str) -> bool {
    Arch::from_name(architecture).is_some() || image::supported(architecture)
}

/// Fails, with the reason, if this engine doesn't run a GGUF model with these
/// contents: its architecture, or the format of some of its weights.
pub fn check(model: &gguf::Contents) -> anyhow::Result<()> {
    use gguf::GgmlType::{F64, I8, I16, I32, I64};
    anyhow::ensure!(can_run(&model.architecture), "the {:?} architecture is not supported yet", model.architecture);
    // Integers aren't weights.
    let mut types = model.types.iter().filter(|t| !kernels::GPU_TYPES.contains(t) && !matches!(t, F64 | I8 | I16 | I32 | I64));
    if let Some(t) = types.next() {
        anyhow::bail!("weights in the {t} format are not supported yet. Try another quantization of the model, such as Q4_K_M");
    }
    Ok(())
}

/// Whether files of a quantization, by its name (`Q4_K_M`, `UD-IQ3_XXS`), are
/// usually in formats this engine runs. [`check`] knows for a certain file.
pub fn runs_quantization(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    let name = name.strip_prefix("UD-").unwrap_or(&name);
    !["IQ1", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3", "TQ", "Q4_0_"].iter().any(|p| name.starts_with(p))
}

#[cfg(test)]
mod tests {
    use gguf::{Contents, GgmlType};

    #[test]
    fn says_what_runs() {
        let model = |arch: &str, types: &[GgmlType]| Contents { architecture: arch.into(), types: types.to_vec() };
        super::check(&model("llama", &[GgmlType::Q4_K, GgmlType::F32, GgmlType::I32])).unwrap();
        assert!(super::check(&model("clip", &[])).unwrap_err().to_string().contains("\"clip\" architecture"));
        assert!(super::check(&model("llama", &[GgmlType::F32, GgmlType::IQ3_S])).unwrap_err().to_string().contains("IQ3_S"));
        for (name, runs) in [("Q4_K_M", true), ("UD-Q4_K_XL", true), ("IQ4_NL", true), ("IQ2_XXS", true), ("Q4_0", true), ("ud-iq3_xxs", false), ("IQ4_XS", true), ("Q4_0_8_8", false)] {
            assert_eq!(super::runs_quantization(name), runs, "{name}");
        }
    }
}
