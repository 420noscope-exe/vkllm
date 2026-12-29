//! Image generation (diffusion) models stored as tensor files.
//!
//! Supported pipelines (`model_index.json`'s `architecture`):
//! `Flux2KleinPipeline` ([`Flux2`], one device) and `ZImagePipeline`
//! ([`ZImage`], placed across devices). [`ImageModel`] loads either.

pub mod flux2;
pub mod ops;
pub mod png;
pub mod qwen3;
pub mod tensors;
pub mod vae;
pub mod zimage;

use anyhow::{Context, Result, bail};
use gpu::{Device, DeviceInfo, Instance};

pub use flux2::Flux2;
pub use tensors::ModelFiles;
pub use zimage::ZImage;

/// Pipelines (`model_index.json` architectures) this engine can run.
pub fn supported(pipeline: &str) -> bool {
    matches!(pipeline, "Flux2KleinPipeline" | "ZImagePipeline")
}

/// Denoising steps a pipeline uses when the request doesn't say: FLUX.2
/// \[klein\] is distilled for 4, Z-Image-Turbo for 9 (Ollama's default; 8
/// of them do most of the work).
pub fn default_steps(pipeline: &str) -> usize {
    match pipeline {
        "ZImagePipeline" => 9,
        _ => 4,
    }
}

/// One text-to-image request.
pub struct ImageRequest<'a> {
    /// Text prompt.
    pub prompt: &'a str,
    /// Width in pixels (64..=2048; rounded to a multiple of 16).
    pub width: usize,
    /// Height in pixels (64..=2048; rounded to a multiple of 16).
    pub height: usize,
    /// Denoising steps (clamped to 1..=100); through [`ImageModel`], 0
    /// means the pipeline's default ([`default_steps`]).
    pub steps: usize,
    /// Seed of the initial noise.
    pub seed: u64,
}

/// A generated image with stage timings.
pub struct Image {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// RGB, row-major.
    pub rgb: Vec<u8>,
    /// Text encoding time, with the per-image timestep work (s).
    pub encode_time: f64,
    /// Denoising time for all steps (s).
    pub denoise_time: f64,
    /// VAE decoding time (s).
    pub decode_time: f64,
}

/// The device an image model runs on: the first of `chosen`, else the GPU
/// with the most free memory (else any usable device).
pub fn pick_device<'a>(infos: &'a [DeviceInfo], chosen: &[usize]) -> Option<&'a DeviceInfo> {
    pick_devices(infos, chosen).into_iter().next()
}

/// The devices an image model may use, in the order to fill them: `chosen`
/// as given, else every usable GPU by free memory, most first (else any
/// usable device, e.g. a CPU driver).
pub fn pick_devices<'a>(infos: &'a [DeviceInfo], chosen: &[usize]) -> Vec<&'a DeviceInfo> {
    if !chosen.is_empty() {
        return chosen.iter().filter_map(|&i| infos.iter().find(|d| d.index == i)).collect();
    }
    let mut gpus: Vec<&DeviceInfo> = infos.iter().filter(|d| d.unsupported.is_none() && !d.is_cpu()).collect();
    gpus.sort_by_key(|d| std::cmp::Reverse(d.device_local_available()));
    if gpus.is_empty() {
        gpus.extend(infos.iter().find(|d| d.unsupported.is_none()));
    }
    gpus
}

/// A loaded image model of any supported pipeline.
#[allow(clippy::large_enum_variant)]
pub enum ImageModel {
    /// FLUX.2 \[klein\].
    Flux2(Box<Flux2>),
    /// Z-Image (Turbo).
    ZImage(Box<ZImage>),
}

impl ImageModel {
    /// Loads the `pipeline` model in `files` onto devices of `infos`:
    /// `chosen` (Vulkan indices, in order; empty for automatic, see
    /// [`pick_devices`]). FLUX.2 uses the first device; Z-Image is placed
    /// across them by [`ZImage::plan`] and opens only the ones it uses.
    /// Returns the model and a one-line description of where it went.
    pub fn load(instance: &std::sync::Arc<Instance>, infos: &[DeviceInfo], chosen: &[usize], pipeline: &str, files: &ModelFiles) -> Result<(ImageModel, String)> {
        let devs = pick_devices(infos, chosen);
        let first = *devs.first().context("no usable Vulkan device")?;
        runlog::record!("loading the image model {pipeline}, asked for devices {chosen:?}");
        runlog::sync();
        match pipeline {
            "Flux2KleinPipeline" => {
                let dev = Device::new(instance, first)?;
                Ok((ImageModel::Flux2(Box::new(Flux2::load(&dev, files)?)), format!("[{}] {}", first.index, first.name)))
            }
            "ZImagePipeline" => {
                let plan = ZImage::plan(files, &devs)?;
                let mut used: Vec<usize> = vec![plan.encoder, plan.vae];
                used.extend(plan.stages.iter().map(|s| s.0));
                used.sort_unstable();
                used.dedup();
                let opened = used.iter().map(|&i| Device::new(instance, infos.iter().find(|d| d.index == i).context("planned device vanished")?)).collect::<Result<Vec<_>>>()?;
                let z = ZImage::load(&opened, files, plan)?;
                let desc = describe(&z, infos);
                Ok((ImageModel::ZImage(Box::new(z)), desc))
            }
            other => bail!("{other} is not a supported image pipeline"),
        }
    }

    /// The pipeline (`model_index.json` architecture).
    pub fn pipeline(&self) -> &'static str {
        match self {
            ImageModel::Flux2(_) => "Flux2KleinPipeline",
            ImageModel::ZImage(_) => "ZImagePipeline",
        }
    }

    /// Generates an image (`req.steps` 0: the pipeline's default).
    /// `progress(step, steps)` is called after each denoising step.
    pub fn generate(&mut self, req: &ImageRequest, progress: &mut dyn FnMut(usize, usize)) -> Result<Image> {
        let steps = if req.steps == 0 { default_steps(self.pipeline()) } else { req.steps };
        let req = ImageRequest { steps, ..*req };
        runlog::record!("generating an image: {}x{}, {steps} steps", req.width, req.height);
        match self {
            ImageModel::Flux2(m) => m.generate(&req, progress),
            ImageModel::ZImage(m) => m.generate(&req, progress),
        }
    }
}

/// Where a Z-Image model's parts are, e.g. `text encoder [0], layers 0-11
/// [0], 12-29 [2], VAE [2]` (with host memory use if any).
fn describe(z: &ZImage, infos: &[DeviceInfo]) -> String {
    let p = &z.plan;
    let name = |i: usize| infos.iter().find(|d| d.index == i).map_or(String::new(), |d| format!(" {}", d.name));
    let stages: Vec<String> = p.stages.iter().map(|(d, r)| format!("{}-{} [{d}]", r.start, r.end - 1)).collect();
    let mut s = format!("text encoder [{}], layers {}, VAE [{}]", p.encoder, stages.join(", "), p.vae);
    for (i, dev, host) in z.memory() {
        s.push_str(&format!("; [{i}]{}: {:.1} GB", name(i), dev as f64 / 1e9));
        if host > 0 {
            s.push_str(&format!(" + {:.1} GB in host memory", host as f64 / 1e9));
        }
    }
    s
}

/// Standard normal noise from a seed (xorshift + Box-Muller).
pub(crate) fn gaussian(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n + 1);
    while out.len() < n {
        let (u1, u2) = (next(), next());
        let r = (-2.0 * u1.ln()).sqrt();
        out.push((r * (std::f64::consts::TAU * u2).cos()) as f32);
        out.push((r * (std::f64::consts::TAU * u2).sin()) as f32);
    }
    out.truncate(n);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_is_standard_normal() {
        let v = gaussian(7, 100_000);
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / v.len() as f32;
        assert!(mean.abs() < 0.02 && (var - 1.0).abs() < 0.03, "{mean} {var}");
    }
}
