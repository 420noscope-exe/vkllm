//! GGUF reader.
//!
//! A GGUF file is a small header (metadata key/values + tensor descriptions)
//! followed by one big blob of tensor data. We memory-map the file so tensor
//! data is never copied into our own heap: the OS pages it in on demand while
//! weights are uploaded to the GPU, and can drop those pages again afterwards.

mod reader;
pub mod types;
pub mod dequant;

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use memmap2::Mmap;

pub use types::GgmlType;

/// Reads only `general.architecture` from a GGUF file, without mapping it or
/// parsing the (often multi-megabyte) vocabulary. Fast enough for listings.
pub fn read_architecture(path: impl AsRef<Path>) -> Result<String> {
    use std::io::{BufReader, Read, Seek, SeekFrom};
    let mut r = BufReader::with_capacity(64 << 10, File::open(path.as_ref())?);
    let mut u32b = [0u8; 4];
    let mut u64b = [0u8; 8];
    let mut read_u32 = |r: &mut BufReader<File>| -> Result<u32> {
        r.read_exact(&mut u32b)?;
        Ok(u32::from_le_bytes(u32b))
    };
    let read_u64 = |r: &mut BufReader<File>, b: &mut [u8; 8]| -> Result<u64> {
        r.read_exact(b)?;
        Ok(u64::from_le_bytes(*b))
    };
    if read_u32(&mut r)? != 0x4655_4747 {
        bail!("not a GGUF file");
    }
    let _version = read_u32(&mut r)?;
    let _tensors = read_u64(&mut r, &mut u64b)?;
    let n_kv = read_u64(&mut r, &mut u64b)?;
    // Size of a fixed-width value type, None for strings/arrays.
    fn width(ty: u32) -> Option<u64> {
        Some(match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4 | 5 | 6 => 4,
            10 | 11 | 12 => 8,
            _ => return None,
        })
    }
    fn skip(r: &mut BufReader<File>, ty: u32, depth: u32) -> Result<()> {
        let mut b8 = [0u8; 8];
        let mut b4 = [0u8; 4];
        match ty {
            8 => {
                r.read_exact(&mut b8)?;
                r.seek(SeekFrom::Current(i64::try_from(u64::from_le_bytes(b8))?))?;
            }
            9 => {
                anyhow::ensure!(depth < 4, "nested arrays too deep");
                r.read_exact(&mut b4)?;
                let et = u32::from_le_bytes(b4);
                r.read_exact(&mut b8)?;
                let n = u64::from_le_bytes(b8);
                match width(et) {
                    Some(w) => {
                        r.seek(SeekFrom::Current(i64::try_from(n * w)?))?;
                    }
                    None => {
                        for _ in 0..n {
                            skip(r, et, depth + 1)?;
                        }
                    }
                }
            }
            t => {
                let w = width(t).ok_or_else(|| anyhow::anyhow!("bad metadata type {t}"))?;
                r.seek(SeekFrom::Current(w as i64))?;
            }
        }
        Ok(())
    }
    for _ in 0..n_kv {
        let len = read_u64(&mut r, &mut u64b)?;
        anyhow::ensure!(len < 1 << 16, "metadata key too long");
        let mut key = vec![0u8; len as usize];
        r.read_exact(&mut key)?;
        let ty = read_u32(&mut r)?;
        if key == b"general.architecture" && ty == 8 {
            let n = read_u64(&mut r, &mut u64b)?;
            anyhow::ensure!(n < 1 << 10, "architecture name too long");
            let mut v = vec![0u8; n as usize];
            r.read_exact(&mut v)?;
            return Ok(String::from_utf8_lossy(&v).into_owned());
        }
        skip(&mut r, ty, 0)?;
    }
    bail!("no general.architecture")
}

/// A metadata value.
#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Array),
}

/// Typed metadata arrays. Vocabularies hold 100k+ entries, so arrays keep
/// their element type instead of boxing every element as a `Value`.
#[derive(Debug, Clone)]
pub enum Array {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Bool(Vec<bool>),
    String(Vec<String>),
    Array(Vec<Array>),
}

impl Array {
    /// Number of elements.
    pub fn len(&self) -> usize {
        match self {
            Array::U8(v) => v.len(),
            Array::I8(v) => v.len(),
            Array::U16(v) => v.len(),
            Array::I16(v) => v.len(),
            Array::U32(v) => v.len(),
            Array::I32(v) => v.len(),
            Array::U64(v) => v.len(),
            Array::I64(v) => v.len(),
            Array::F32(v) => v.len(),
            Array::F64(v) => v.len(),
            Array::Bool(v) => v.len(),
            Array::String(v) => v.len(),
            Array::Array(v) => v.len(),
        }
    }

    /// Whether the array has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Integer arrays as i64 (token types, per-layer head counts, ...).
    pub fn as_i64_vec(&self) -> Option<Vec<i64>> {
        Some(match self {
            Array::U8(v) => v.iter().map(|&x| x as i64).collect(),
            Array::I8(v) => v.iter().map(|&x| x as i64).collect(),
            Array::U16(v) => v.iter().map(|&x| x as i64).collect(),
            Array::I16(v) => v.iter().map(|&x| x as i64).collect(),
            Array::U32(v) => v.iter().map(|&x| x as i64).collect(),
            Array::I32(v) => v.iter().map(|&x| x as i64).collect(),
            Array::U64(v) => v.iter().map(|&x| x as i64).collect(),
            Array::I64(v) => v.clone(),
            Array::Bool(v) => v.iter().map(|&x| x as i64).collect(),
            _ => return None,
        })
    }

    /// Numeric and bool arrays as f32; `None` for strings or nested arrays.
    pub fn as_f32_vec(&self) -> Option<Vec<f32>> {
        Some(match self {
            Array::F32(v) => v.clone(),
            Array::F64(v) => v.iter().map(|&x| x as f32).collect(),
            other => other.as_i64_vec()?.into_iter().map(|x| x as f32).collect(),
        })
    }
}

impl Value {
    /// Any non-negative integer or bool as u64.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64),
            Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64),
            Value::I64(v) if v >= 0 => Some(v as u64),
            Value::Bool(v) => Some(v as u64),
            _ => None,
        }
    }

    /// Any integer or bool as i64.
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Value::I8(v) => Some(v as i64),
            Value::I16(v) => Some(v as i64),
            Value::I32(v) => Some(v as i64),
            Value::I64(v) => Some(v),
            _ => self.as_u64().map(|v| v as i64),
        }
    }

    /// Any number as f32.
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            Value::F64(v) => Some(v as f32),
            _ => self.as_i64().map(|v| v as f32),
        }
    }

    /// A bool, or an integer (non-zero is true).
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(v) => Some(v),
            _ => self.as_u64().map(|v| v != 0),
        }
    }

    /// The string, if this is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    /// The array, if this is one.
    pub fn as_array(&self) -> Option<&Array> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// Description of one tensor stored in the file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Tensor name, e.g. `blk.0.attn_q.weight`.
    pub name: String,
    /// Dimensions in ggml order: `dims[0]` is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    /// Element type (block format).
    pub ty: GgmlType,
    /// Byte offset relative to the start of the tensor data section.
    pub offset: u64,
}

impl TensorInfo {
    /// Total elements.
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Elements per row (the contiguous dimension).
    pub fn row_len(&self) -> u64 {
        self.dims.first().copied().unwrap_or(1)
    }

    /// Rows (all dimensions after the first, multiplied).
    pub fn n_rows(&self) -> u64 {
        self.n_elements() / self.row_len().max(1)
    }

    /// Bytes of one row in the file.
    pub fn row_bytes(&self) -> u64 {
        self.ty.row_bytes(self.row_len())
    }

    /// Bytes of the whole tensor in the file.
    pub fn n_bytes(&self) -> u64 {
        self.row_bytes() * self.n_rows()
    }
}

/// A memory-mapped GGUF file.
pub struct GgufFile {
    /// Where the file was opened from.
    pub path: PathBuf,
    /// GGUF format version.
    pub version: u32,
    /// Tensor data alignment (`general.alignment`, default 32).
    pub alignment: u64,
    /// Metadata in file order.
    pub metadata: Vec<(String, Value)>,
    /// Tensor descriptions in file order.
    pub tensors: Vec<TensorInfo>,
    meta_index: HashMap<String, usize>,
    tensor_index: HashMap<String, usize>,
    data_offset: usize,
    mmap: Mmap,
}

impl GgufFile {
    /// Maps and parses `path`, checking that every tensor lies inside the file
    /// and has whole blocks per row.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the mapping is read-only. Model files are not expected to be
        // modified while loaded; if one is truncated underneath us the OS
        // raises SIGBUS, the same trade-off every mmap-based loader makes.
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        let header = reader::parse(&mmap).with_context(|| format!("parsing {}", path.display()))?;

        let meta_index = header.metadata.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
        let tensor_index = header.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();

        let file = GgufFile {
            path: path.to_owned(),
            version: header.version,
            alignment: header.alignment,
            metadata: header.metadata,
            tensors: header.tensors,
            meta_index,
            tensor_index,
            data_offset: header.data_offset,
            mmap,
        };
        for t in &file.tensors {
            let end = file.data_offset as u64 + t.offset + t.n_bytes();
            if end > file.mmap.len() as u64 {
                bail!("tensor {} extends past the end of the file", t.name);
            }
            if t.row_len() % t.ty.block_size() as u64 != 0 {
                bail!("tensor {} has a row length not divisible by its block size", t.name);
            }
        }
        Ok(file)
    }

    /// A metadata value by key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta_index.get(key).map(|&i| &self.metadata[i].1)
    }

    /// A string metadata value.
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    /// An integer metadata value (see [`Value::as_u64`]).
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }

    /// A numeric metadata value as f32.
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key)?.as_f32()
    }

    /// A bool metadata value (integers accepted).
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key)?.as_bool()
    }

    /// An array metadata value.
    pub fn get_array(&self, key: &str) -> Option<&Array> {
        self.get(key)?.as_array()
    }

    /// `general.architecture`, e.g. "llama" or "qwen2".
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// A tensor's description by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Raw bytes of a tensor, borrowed from the mapping.
    pub fn tensor_data(&self, t: &TensorInfo) -> &[u8] {
        let start = self.data_offset + t.offset as usize;
        &self.mmap[start..start + t.n_bytes() as usize]
    }

    /// Total bytes of tensor data.
    pub fn tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.n_bytes()).sum()
    }

    /// Tells the OS we no longer need the cached pages of these tensors
    /// (after they were uploaded to the GPU). Purely advisory.
    pub fn release_pages(&self, t: &TensorInfo) {
        #[cfg(unix)]
        {
            let start = self.data_offset + t.offset as usize;
            let page = 4096usize;
            let aligned = start.div_ceil(page) * page;
            let end = (start + t.n_bytes() as usize) / page * page;
            if end > aligned {
                // SAFETY: the mapping is read-only and file-backed, so dropped
                // pages are simply re-read from the file if touched again.
                let _ = unsafe {
                    self.mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, aligned, end - aligned)
                };
            }
        }
        #[cfg(not(unix))]
        let _ = t;
    }
}
