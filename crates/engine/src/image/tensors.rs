//! Tensors stored one per file in safetensors format (Ollama's layout for
//! image generation models: each manifest layer is a small safetensors file
//! holding a single tensor), and conversion of MLX-quantized linear weights
//! to formats the matmul kernels read.

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use gguf::GgmlType;
use half::{bf16, f16};
use memmap2::Mmap;

/// One tensor, memory-mapped.
pub struct TensorFile {
    map: Mmap,
    start: usize,
    end: usize,
    /// safetensors dtype (`F32`, `BF16`, `U32`, ...).
    pub dtype: String,
    /// Dimensions, outermost first.
    pub shape: Vec<usize>,
}

impl TensorFile {
    /// Maps a single-tensor safetensors file.
    pub fn open(path: &std::path::Path) -> Result<TensorFile> {
        let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: blobs are content-addressed and never modified in place.
        let map = unsafe { Mmap::map(&f)? };
        ensure!(map.len() >= 8, "{} is too short for safetensors", path.display());
        let hlen = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        ensure!(8 + hlen <= map.len(), "{}: bad safetensors header length", path.display());
        let header: serde_json::Value = serde_json::from_slice(&map[8..8 + hlen]).context("parsing safetensors header")?;
        let obj = header.as_object().context("safetensors header is not an object")?;
        let (_, t) = obj.iter().find(|(k, _)| *k != "__metadata__").context("safetensors file holds no tensor")?;
        let dtype = t["dtype"].as_str().context("tensor has no dtype")?.to_owned();
        let shape: Vec<usize> = t["shape"].as_array().context("tensor has no shape")?.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect();
        let off = t["data_offsets"].as_array().context("tensor has no data_offsets")?;
        let (a, b) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
        let (start, end) = (8 + hlen + a, 8 + hlen + b);
        ensure!(a <= b && end <= map.len(), "{}: tensor data out of range", path.display());
        Ok(TensorFile { map, start, end, dtype, shape })
    }

    /// The tensor's raw data.
    pub fn bytes(&self) -> &[u8] {
        &self.map[self.start..self.end]
    }

    /// Element count.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// The values as f32 (from F32, F16 or BF16).
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let b = self.bytes();
        Ok(match self.dtype.as_str() {
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "F16" => b.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            "BF16" => b.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            d => bail!("cannot convert {d} tensor to f32"),
        })
    }
}

/// The files of a model by name (`transformer/x_embedder.weight`, ...).
#[derive(Clone)]
pub struct ModelFiles {
    /// File name → blob path.
    pub files: HashMap<String, PathBuf>,
    /// Bits of the MLX-quantized weights, from `model_index.json`.
    bits: std::sync::OnceLock<Result<u32, String>>,
}

impl ModelFiles {
    /// The model whose files (by name) are the blobs `files`.
    pub fn new(files: HashMap<String, PathBuf>) -> ModelFiles {
        ModelFiles { files, bits: std::sync::OnceLock::new() }
    }

    /// The blob holding file `name`.
    pub fn path(&self, name: &str) -> Result<&PathBuf> {
        self.files.get(name).with_context(|| format!("model has no file {name}"))
    }

    /// Whether the model has file `name`.
    pub fn has(&self, name: &str) -> bool {
        self.files.contains_key(name)
    }

    /// Opens the tensor file `name`.
    pub fn tensor(&self, name: &str) -> Result<TensorFile> {
        TensorFile::open(self.path(name)?)
    }

    /// Parses the JSON file `name` (configs, `model_index.json`).
    pub fn json(&self, name: &str) -> Result<serde_json::Value> {
        let bytes = std::fs::read(self.path(name)?)?;
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {name}"))
    }

    /// Tensor `name` converted to f32.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        self.tensor(name)?.to_f32().with_context(|| name.to_owned())
    }

    /// Bits per quantized weight: `model_index.json`'s `quantization`
    /// (Ollama's name for the MLX `affine` mode it used) `FP4`/`INT4`/`Q4`
    /// → 4, `FP8`/`INT8`/`Q8` → 8. The weight's packed width alone can't tell
    /// 4-bit weights in groups of 64 from 8-bit ones in groups of 32.
    pub fn quant_bits(&self) -> Result<u32> {
        let r = self.bits.get_or_init(|| {
            let q = self.json("model_index.json").ok().and_then(|v| v["quantization"].as_str().map(str::to_ascii_uppercase)).unwrap_or_default();
            match q.as_str() {
                "FP4" | "INT4" | "Q4" => Ok(4),
                "FP8" | "INT8" | "Q8" => Ok(8),
                "" => Err("model_index.json does not say how the weights are quantized".into()),
                other => Err(format!("{other} weights are not supported (only MLX affine 4- and 8-bit)")),
            }
        });
        r.clone().map_err(anyhow::Error::msg)
    }

    /// Bytes [`ModelFiles::linear`] makes of the layer `name` on the GPU
    /// (with its bias), read from the tensor headers only.
    pub fn linear_bytes(&self, name: &str) -> Result<u64> {
        let w = self.tensor(&format!("{name}.weight"))?;
        ensure!(w.shape.len() == 2, "{name}: expected a 2-D weight, got {:?}", w.shape);
        let rows = w.shape[0] as u64;
        let bias = if self.has(&format!("{name}.bias")) { rows * 4 } else { 0 };
        let elems = if self.has(&format!("{name}.weight_scale")) { rows * w.shape[1] as u64 * 32 / self.quant_bits()? as u64 } else { rows * w.shape[1] as u64 };
        let bytes = match (w.dtype.as_str(), self.has(&format!("{name}.weight_scale"))) {
            (_, true) if self.quant_bits()? == 4 => GgmlType::Q4_1.row_bytes(elems),
            (_, true) => GgmlType::Q8_A.row_bytes(elems),
            ("BF16", false) => elems * 2,
            _ => elems * 4,
        };
        Ok(bytes + bias)
    }

    /// A linear layer's weight `[out][in]` in a GPU format. MLX affine
    /// quantization (`weight` packed in u32 words, low bits first;
    /// `weight_scale` and `weight_qbias` per group, value = q · scale + bias)
    /// becomes Q4_1 for 4-bit weights and [`GgmlType::Q8_A`] for 8-bit ones,
    /// both exact up to rounding the scales to f16 (groups must be a multiple
    /// of 32). BF16 stays BF16, F16 and F32 become F32.
    pub fn linear(&self, name: &str) -> Result<HostMatrix> {
        let w = self.tensor(&format!("{name}.weight"))?;
        let scale_name = format!("{name}.weight_scale");
        if !self.has(&scale_name) {
            ensure!(w.shape.len() == 2, "{name}: expected a 2-D weight, got {:?}", w.shape);
            let (m, k) = (w.shape[0], w.shape[1]);
            return Ok(match w.dtype.as_str() {
                "BF16" => HostMatrix { ty: GgmlType::BF16, m, k, data: w.bytes().to_vec() },
                _ => HostMatrix { ty: GgmlType::F32, m, k, data: w.to_f32()?.iter().flat_map(|v| v.to_le_bytes()).collect() },
            });
        }
        let s = self.tensor(&scale_name)?.to_f32()?;
        let b = self.tensor(&format!("{name}.weight_qbias"))?.to_f32()?;
        ensure!(w.dtype == "U32" && w.shape.len() == 2, "{name}: unexpected quantized weight {} {:?}", w.dtype, w.shape);
        let bits = self.quant_bits()? as usize;
        let m = w.shape[0];
        let k = w.shape[1] * 32 / bits;
        let groups = s.len() / m;
        ensure!(groups > 0 && k % groups == 0 && b.len() == s.len() && s.len() == m * groups, "{name}: scales don't match the weight");
        let gs = k / groups;
        ensure!(gs % 32 == 0, "{name}: group size {gs} is not a multiple of 32");
        let raw = w.bytes();
        let (ty, bb) = if bits == 4 { (GgmlType::Q4_1, 20) } else { (GgmlType::Q8_A, 36) };
        let nb = k / 32;
        let mut data = vec![0u8; m * nb * bb];
        // One output row per `nb * bb` bytes; rows convert independently.
        let convert = |r0: usize, out: &mut [u8]| {
            for (ri, row) in out.chunks_exact_mut(nb * bb).enumerate() {
                let r = r0 + ri;
                let src = &raw[r * k * bits / 8..(r + 1) * k * bits / 8];
                for (blk, o) in row.chunks_exact_mut(bb).enumerate() {
                    let g = r * groups + blk * 32 / gs;
                    if bits == 4 {
                        o[0..2].copy_from_slice(&f16::from_f32(s[g]).to_le_bytes());
                        o[2..4].copy_from_slice(&f16::from_f32(b[g]).to_le_bytes());
                        // Byte j holds element j (low nibble) and j + 16 (high), as in Q4_1.
                        let q = |e: usize| (src[(blk * 32 + e) / 2] >> (4 * (e % 2))) & 0xf;
                        for j in 0..16 {
                            o[4 + j] = q(j) | (q(j + 16) << 4);
                        }
                    } else {
                        // q in 0..=255 → q - 128 in a signed byte; the minimum absorbs the 128.
                        o[0..2].copy_from_slice(&f16::from_f32(s[g]).to_le_bytes());
                        o[2..4].copy_from_slice(&f16::from_f32(b[g] + 128.0 * s[g]).to_le_bytes());
                        for (d, &q) in o[4..36].iter_mut().zip(&src[blk * 32..blk * 32 + 32]) {
                            *d = q ^ 0x80;
                        }
                    }
                }
            }
        };
        let threads = if data.len() > (8 << 20) { std::thread::available_parallelism().map_or(1, |n| n.get().min(8)) } else { 1 };
        let rows_per = m.div_ceil(threads);
        std::thread::scope(|sc| {
            for (i, chunk) in data.chunks_mut(rows_per * nb * bb).enumerate() {
                let convert = &convert;
                sc.spawn(move || convert(i * rows_per, chunk));
            }
        });
        Ok(HostMatrix { ty, m, k, data })
    }
}

/// A weight matrix in host memory, `m` rows of `k`, in GGUF layout of `ty`.
pub struct HostMatrix {
    /// Format of `data`.
    pub ty: GgmlType,
    /// Rows.
    pub m: usize,
    /// Elements per row.
    pub k: usize,
    /// The rows in GGUF block layout.
    pub data: Vec<u8>,
}

impl HostMatrix {
    fn row_bytes(&self) -> usize {
        self.data.len() / self.m
    }

    /// Rows `r0..r1`.
    pub fn rows(&self, r0: usize, r1: usize) -> HostMatrix {
        let rb = self.row_bytes();
        HostMatrix { ty: self.ty, m: r1 - r0, k: self.k, data: self.data[r0 * rb..r1 * rb].to_vec() }
    }

    /// Columns `c0..c1` (on block boundaries).
    pub fn cols(&self, c0: usize, c1: usize) -> HostMatrix {
        let bs = self.ty.block_size() as usize;
        let bb = self.ty.block_bytes();
        assert!(c0 % bs == 0 && c1 % bs == 0, "column split inside a block");
        let rb = self.row_bytes();
        let (b0, b1) = (c0 / bs * bb, c1 / bs * bb);
        let mut data = Vec::with_capacity(self.m * (b1 - b0));
        for r in 0..self.m {
            data.extend_from_slice(&self.data[r * rb + b0..r * rb + b1]);
        }
        HostMatrix { ty: self.ty, m: self.m, k: c1 - c0, data }
    }

    /// Dequantized to f32 (for tests and CPU references).
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.m * self.k];
        gguf::dequant::dequantize(self.ty, &self.data, &mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a single-tensor safetensors file.
    fn write_tensor(dir: &std::path::Path, name: &str, dtype: &str, shape: &[usize], data: &[u8]) -> PathBuf {
        let header = serde_json::json!({ "t": { "dtype": dtype, "shape": shape, "data_offsets": [0, data.len()] } }).to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        let path = dir.join(name.replace('/', "_"));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// MLX affine weights (4 and 8 bits, groups of 32 and 64) convert to
    /// Q4_1 / Q8_A that decode to q · scale + bias up to f16 rounding.
    #[test]
    fn mlx_affine_weights_convert_exactly() {
        let dir = std::env::temp_dir().join(format!("vkllm-mlx-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for (bits, gs, quant) in [(8usize, 32usize, "FP8"), (8, 64, "INT8"), (4, 32, "FP4"), (4, 64, "Q4")] {
            let (m, k) = (6usize, 128usize);
            let q: Vec<u32> = (0..m * k).map(|_| rnd() % (1 << bits)).collect();
            let mut words = vec![0u32; m * k * bits / 32];
            for (i, &v) in q.iter().enumerate() {
                words[i * bits / 32] |= v << (bits * (i % (32 / bits)));
            }
            let groups = m * k / gs;
            let scale: Vec<f32> = (0..groups).map(|_| (rnd() % 1000) as f32 * 1e-5 + 1e-4).collect();
            let bias: Vec<f32> = (0..groups).map(|i| -(1 << (bits - 1)) as f32 * scale[i] + (rnd() % 100) as f32 * 1e-5).collect();
            let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let mut files = HashMap::new();
            let w_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            files.insert("l.weight".into(), write_tensor(&dir, &format!("{bits}-{gs}-w"), "U32", &[m, k * bits / 32], &w_bytes));
            files.insert("l.weight_scale".into(), write_tensor(&dir, &format!("{bits}-{gs}-s"), "F32", &[m, k / gs], &f32s(&scale)));
            files.insert("l.weight_qbias".into(), write_tensor(&dir, &format!("{bits}-{gs}-b"), "F32", &[m, k / gs], &f32s(&bias)));
            let index = serde_json::json!({ "quantization": quant }).to_string();
            let ip = dir.join(format!("{bits}-{gs}-index"));
            std::fs::write(&ip, index).unwrap();
            files.insert("model_index.json".into(), ip);
            let mf = ModelFiles::new(files);
            let hm = mf.linear("l").unwrap();
            assert_eq!((hm.ty, hm.m, hm.k), (if bits == 4 { GgmlType::Q4_1 } else { GgmlType::Q8_A }, m, k));
            assert_eq!(mf.linear_bytes("l").unwrap(), hm.data.len() as u64);
            let got = hm.to_f32().unwrap();
            for i in 0..m * k {
                let g = i / gs;
                let want = q[i] as f32 * scale[g] + bias[g];
                // f16 scale and minimum: relative 2^-11 of each term.
                let tol = (q[i] as f32 * scale[g] + bias[g].abs() + 128.0 * scale[g]) * 1e-3;
                assert!((got[i] - want).abs() <= tol, "{bits}-bit, group {gs}, element {i}: {} vs {want}", got[i]);
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
