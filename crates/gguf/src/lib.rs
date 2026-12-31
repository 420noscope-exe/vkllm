//! GGUF reader.
//!
//! A GGUF file is a small header (metadata key/values + tensor descriptions)
//! followed by one big blob of tensor data. We memory-map the file so tensor
//! data is never copied into our own heap: the OS pages it in on demand while
//! weights are uploaded to the GPU, and can drop those pages again afterwards.
//!
//! Large models come split into several files (`name-00001-of-00007.gguf`,
//! llama.cpp's `gguf-split`): the first holds the metadata, and each holds
//! some of the tensors. Opening the first one opens them all, and the rest of
//! the program sees one file (see [`GgufFile::parts`]).
//!
//! Reading a mapped page that the drive can't deliver kills the process
//! (SIGBUS). A model that keeps reading its file while it runs (expert
//! streaming) uses [`GgufFile::read_range`] with
//! [`GgufFile::set_checked_reads`] instead, which turns that into an error.

pub mod iq2;
mod reader;
pub mod types;
pub mod dequant;
pub mod quant;

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use anyhow::{Context, Result, bail, ensure};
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

/// What it takes to run a GGUF file, as far as its header says.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Contents {
    /// `general.architecture`; empty if there is none.
    pub architecture: String,
    /// Every format among its tensors, once.
    pub types: Vec<GgmlType>,
}

impl Contents {
    /// Reads the header at the start of `r`, and little more: for files that
    /// are still on a server. A split model's metadata, and so its
    /// architecture, is in its first file.
    pub fn read(mut r: impl Read) -> Result<Contents> {
        // The vocabulary makes most of a header: a few megabytes.
        const FIRST: u64 = 1 << 20;
        const MOST: u64 = 1 << 28;
        let mut buf = Vec::new();
        let mut size = FIRST;
        loop {
            let got = r.by_ref().take(size - buf.len() as u64).read_to_end(&mut buf)?;
            match reader::parse(&buf) {
                Ok(h) => {
                    let arch = h.metadata.iter().find(|(k, _)| k == "general.architecture").and_then(|(_, v)| v.as_str()).unwrap_or("");
                    return Ok(Contents::new(arch, &h.tensors));
                }
                Err(e) if got > 0 && size < MOST && e.is::<reader::UnexpectedEnd>() => size *= 2,
                Err(e) => return Err(e),
            }
        }
    }

    fn new(architecture: &str, tensors: &[TensorInfo]) -> Contents {
        let mut types = Vec::new();
        for t in tensors {
            if !types.contains(&t.ty) {
                types.push(t.ty);
            }
        }
        Contents { architecture: architecture.to_owned(), types }
    }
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
    /// Which file of a split model holds it (0 for a single file; see
    /// [`GgufFile::parts`]).
    pub part: usize,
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

/// One file of a model: the whole model, or one of a split model's files.
pub struct GgufPart {
    /// Where it was opened from.
    pub path: PathBuf,
    /// The open file, for reads that must not go through the mapping.
    file: File,
    data_offset: usize,
    mmap: Mmap,
}

impl GgufPart {
    /// Maps and parses the file at `path`, checking that every tensor lies
    /// inside it and has whole blocks per row.
    fn open(path: &Path) -> Result<(GgufPart, reader::Header)> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the mapping is read-only. Model files are not expected to be
        // modified while loaded; if one is truncated underneath us the OS
        // raises SIGBUS, the same trade-off every mmap-based loader makes.
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        let header = reader::parse(&mmap).with_context(|| format!("parsing {}", path.display()))?;
        for t in &header.tensors {
            let end = header.data_offset as u64 + t.offset + t.n_bytes();
            if end > mmap.len() as u64 {
                bail!("{}: tensor {} extends past the end of the file", path.display(), t.name);
            }
            if t.row_len() % t.ty.block_size() as u64 != 0 {
                bail!("{}: tensor {} has a row length not divisible by its block size", path.display(), t.name);
            }
        }
        Ok((GgufPart { path: path.to_owned(), file, data_offset: header.data_offset, mmap }, header))
    }

    /// Fills `out` from byte `at` of the file, without the mapping.
    fn read_exact_at(&self, out: &mut [u8], at: u64) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            std::os::unix::fs::FileExt::read_exact_at(&self.file, out, at)
        }
        #[cfg(windows)]
        {
            let (mut done, mut at) = (0, at);
            while done < out.len() {
                match std::os::windows::fs::FileExt::seek_read(&self.file, &mut out[done..], at)? {
                    0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                    n => (done, at) = (done + n, at + n as u64),
                }
            }
            Ok(())
        }
    }
}

/// Bytes [`ReadAhead`] stays ahead of its user, and reads at a time.
const READ_AHEAD: u64 = 256 << 20;
const READ_AHEAD_PIECE: u64 = 4 << 20;

/// Reads tensors into the operating system's cache in the order they will be
/// used, so that the drive goes on while its user converts and uploads what
/// it has (see [`GgufFile::read_ahead`]). Dropping it stops the reading.
pub struct ReadAhead {
    used: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ReadAhead {
    fn new(ranges: Vec<(PathBuf, u64, u64)>) -> Self {
        let (used, stop) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
        let (u, st) = (used.clone(), stop.clone());
        // An error ends the reading: whoever needs the data meets it again,
        // and reports it.
        let read = move || -> std::io::Result<()> {
            let mut piece = vec![0u8; READ_AHEAD_PIECE as usize];
            let mut done = 0;
            let mut open: Option<(PathBuf, File)> = None;
            for (path, start, len) in ranges {
                if open.as_ref().is_none_or(|(p, _)| *p != path) {
                    open = Some((path.clone(), File::open(&path)?));
                }
                let file = &mut open.as_mut().unwrap().1;
                file.seek(SeekFrom::Start(start))?;
                let mut left = len;
                while left > 0 {
                    while done > u.load(Relaxed) + READ_AHEAD && !st.load(Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    if st.load(Relaxed) {
                        return Ok(());
                    }
                    let n = left.min(READ_AHEAD_PIECE);
                    file.read_exact(&mut piece[..n as usize])?;
                    (left, done) = (left - n, done + n);
                }
            }
            Ok(())
        };
        let thread = std::thread::Builder::new().name("read-ahead".into()).spawn(move || drop(read())).ok();
        ReadAhead { used, stop, thread }
    }

    /// Notes that `bytes` more (as they are in the file) were used.
    pub fn used(&self, bytes: u64) {
        self.used.fetch_add(bytes, Relaxed);
    }
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The path of file `no` (from 0) of the split model whose first file is
/// `first` (`name-00001-of-00007.gguf`), or `None` when `first` isn't named
/// that way for a split into `count` files.
pub fn split_path(first: &Path, no: usize, count: usize) -> Option<PathBuf> {
    let name = first.file_name()?.to_str()?;
    let base = name.strip_suffix(&format!("-00001-of-{count:05}.gguf"))?;
    Some(first.with_file_name(format!("{base}-{:05}-of-{count:05}.gguf", no + 1)))
}

/// A memory-mapped GGUF model: one file, or all the files of a split one.
pub struct GgufFile {
    /// Where the file (the first one of a split model) was opened from.
    pub path: PathBuf,
    /// GGUF format version.
    pub version: u32,
    /// Tensor data alignment (`general.alignment`, default 32).
    pub alignment: u64,
    /// Metadata in file order (a split model's first file holds it).
    pub metadata: Vec<(String, Value)>,
    /// Tensor descriptions in file order, one file after another.
    pub tensors: Vec<TensorInfo>,
    /// The files behind it, in order ([`TensorInfo::part`] counts these).
    pub parts: Vec<GgufPart>,
    meta_index: HashMap<String, usize>,
    tensor_index: HashMap<String, usize>,
    /// Tensors whose data were replaced (see [`GgufFile::replace_f32`]).
    replaced: HashMap<String, Vec<u8>>,
    /// Tensors converted as they are read, and the type the file has them in
    /// (see [`GgufFile::store_as_q8_0`]).
    converted: HashMap<String, GgmlType>,
    checked: bool,
}

impl GgufFile {
    /// Maps and parses `path`, checking that every tensor lies inside the file
    /// and has whole blocks per row. For a split model `path` is its first
    /// file; the others are opened from the same directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_split(path, &[])
    }

    /// [`GgufFile::open`] for a split model whose files don't have the names
    /// it was split into, such as the blobs of a model store: `rest` are the
    /// files after the first, in order. With none, they are found by name.
    pub fn open_split(path: impl AsRef<Path>, rest: &[PathBuf]) -> Result<Self> {
        let path = path.as_ref();
        let (part, header) = GgufPart::open(path)?;
        let mut parts = vec![part];
        let mut tensors = header.tensors;
        let int = |h: &[(String, Value)], key: &str| h.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_u64());
        let count = int(&header.metadata, "split.count").unwrap_or(1) as usize;
        ensure!(rest.is_empty() || rest.len() + 1 == count, "{} is split into {count} files, not {}", path.display(), rest.len() + 1);
        if count > 1 {
            let no = int(&header.metadata, "split.no").unwrap_or(0);
            if no != 0 {
                bail!("{} is file {} of a split model; open its first file (…-00001-of-{count:05}.gguf)", path.display(), no + 1);
            }
            for i in 1..count {
                let p = rest
                    .get(i - 1)
                    .cloned()
                    .or_else(|| split_path(path, i, count))
                    .with_context(|| format!("{} is the first of {count} files, but isn't named …-00001-of-{count:05}.gguf, so the others can't be found", path.display()))?;
                let (part, h) = GgufPart::open(&p).with_context(|| format!("file {} of {count} of a split model", i + 1))?;
                ensure!(
                    int(&h.metadata, "split.no") == Some(i as u64) && int(&h.metadata, "split.count") == Some(count as u64),
                    "{} doesn't belong to {}",
                    p.display(),
                    path.display()
                );
                tensors.extend(h.tensors.into_iter().map(|t| TensorInfo { part: i, ..t }));
                parts.push(part);
            }
            if let Some(n) = int(&header.metadata, "split.tensors.count") {
                ensure!(n == tensors.len() as u64, "{}: the {count} files hold {} tensors, expected {n}", path.display(), tensors.len());
            }
        }
        let meta_index = header.metadata.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
        let mut file = GgufFile {
            path: path.to_owned(),
            version: header.version,
            alignment: header.alignment,
            metadata: header.metadata,
            tensors,
            parts,
            meta_index,
            tensor_index: HashMap::new(),
            replaced: HashMap::new(),
            converted: HashMap::new(),
            checked: false,
        };
        file.index_tensors()?;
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

    /// The architecture and the tensors' formats.
    pub fn contents(&self) -> Contents {
        Contents::new(self.architecture().unwrap_or(""), &self.tensors)
    }

    /// `general.architecture`, e.g. "llama" or "qwen2".
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// A tensor's description by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Renames one tensor.
    pub fn rename_tensor(&mut self, name: &str, to: &str) -> Result<()> {
        self.rename_tensors(|n| (n == name).then(|| to.to_owned()))
    }

    /// Renames the tensors for which `f` gives a new name.
    pub fn rename_tensors(&mut self, f: impl Fn(&str) -> Option<String>) -> Result<()> {
        for t in &mut self.tensors {
            if let Some(name) = f(&t.name) {
                if let Some(b) = self.replaced.remove(&t.name) {
                    self.replaced.insert(name.clone(), b);
                }
                if let Some(ty) = self.converted.remove(&t.name) {
                    self.converted.insert(name.clone(), ty);
                }
                t.name = name;
            }
        }
        self.index_tensors()
    }

    /// Replaces the tensor `name` by several that each take the next so many
    /// of its rows: (name, rows).
    pub fn split_tensor(&mut self, name: &str, pieces: &[(String, u64)]) -> Result<()> {
        let i = *self.tensor_index.get(name).with_context(|| format!("no tensor {name}"))?;
        let t = self.tensors[i].clone();
        let rows: u64 = pieces.iter().map(|p| p.1).sum();
        ensure!(t.dims.len() == 2 && rows == t.n_rows(), "{name} has {:?} rows, not {rows}", &t.dims[1..]);
        ensure!(!self.converted.contains_key(name) && !self.replaced.contains_key(name), "{name} was changed before it was split");
        let mut offset = t.offset;
        let pieces: Vec<TensorInfo> = pieces
            .iter()
            .map(|(name, rows)| {
                let p = TensorInfo { name: name.clone(), dims: vec![t.dims[0], *rows], offset, ..t.clone() };
                offset += p.n_bytes();
                p
            })
            .collect();
        self.tensors.splice(i..=i, pieces);
        self.index_tensors()
    }

    /// Gives an F32 tensor other values than the file's, for the rest of
    /// this process (for files that store them in another form).
    pub fn replace_f32(&mut self, name: &str, values: &[f32]) -> Result<()> {
        let t = self.tensor(name).with_context(|| format!("no tensor {name}"))?;
        ensure!(t.ty == GgmlType::F32 && t.n_elements() == values.len() as u64, "{name} doesn't hold {} F32 values", values.len());
        self.replaced.insert(name.to_owned(), values.iter().flat_map(|v| v.to_le_bytes()).collect());
        Ok(())
    }

    /// Makes a tensor of 16- or 32-bit weights look like an 8-bit one
    /// (`Q8_0`) from here on: its bytes, sizes and type are those of the
    /// converted weights, which [`GgufFile::read_range`] converts as it reads
    /// them. ([`GgufFile::tensor_data`] can't deliver such a tensor.)
    pub fn store_as_q8_0(&mut self, name: &str) -> Result<()> {
        let i = *self.tensor_index.get(name).with_context(|| format!("no tensor {name}"))?;
        let t = &mut self.tensors[i];
        ensure!(matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16), "{name} is {}, not 16- or 32-bit", t.ty);
        ensure!(t.row_len().is_multiple_of(32) && !self.replaced.contains_key(name), "{name} can't be stored as Q8_0");
        self.converted.insert(name.to_owned(), t.ty);
        t.ty = GgmlType::Q8_0;
        Ok(())
    }

    /// The bytes a tensor takes in the file.
    pub fn file_bytes(&self, t: &TensorInfo) -> usize {
        self.converted.get(&t.name).unwrap_or(&t.ty).row_bytes(t.row_len()) as usize * t.n_rows() as usize
    }

    fn index_tensors(&mut self) -> Result<()> {
        self.tensor_index = self.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        ensure!(self.tensor_index.len() == self.tensors.len(), "{}: two tensors have the same name", self.path.display());
        Ok(())
    }

    /// Raw bytes of a tensor, borrowed from the mapping. Panics for a tensor
    /// that is converted as it is read ([`GgufFile::store_as_q8_0`]).
    pub fn tensor_data(&self, t: &TensorInfo) -> &[u8] {
        assert!(!self.converted.contains_key(&t.name), "{} is converted as it is read", t.name);
        if let Some(b) = self.replaced.get(&t.name) {
            return b;
        }
        let part = &self.parts[t.part];
        let start = part.data_offset + t.offset as usize;
        &part.mmap[start..start + t.n_bytes() as usize]
    }

    /// Makes [`GgufFile::read_range`] read from the file instead of the
    /// mapping, so that a read the drive can't complete is an error and not
    /// a crash.
    pub fn set_checked_reads(&mut self, on: bool) {
        self.checked = on;
    }

    /// `len` raw bytes of a tensor from byte `at` of it: borrowed from the
    /// mapping, or read from the file (see [`GgufFile::set_checked_reads`]),
    /// and converted if it is to be ([`GgufFile::store_as_q8_0`]; whole
    /// blocks only). Panics if the range isn't inside the tensor.
    pub fn read_range(&self, t: &TensorInfo, at: usize, len: usize) -> Result<Cow<'_, [u8]>> {
        assert!(at + len <= t.n_bytes() as usize, "{}: {at}+{len} is out of bounds", t.name);
        if let Some(&ty) = self.converted.get(&t.name) {
            let (block, bytes) = (t.ty.block_bytes(), t.ty.block_size() * ty.block_bytes());
            assert!(at.is_multiple_of(block) && len.is_multiple_of(block), "{}: {at}+{len} isn't whole blocks", t.name);
            let src = self.read_file(t, at / block * bytes, len / block * bytes)?;
            return Ok(Cow::Owned(quant::to_q8_0(ty, &src)?));
        }
        self.read_file(t, at, len)
    }

    /// `len` bytes of a tensor as the file has them.
    fn read_file(&self, t: &TensorInfo, at: usize, len: usize) -> Result<Cow<'_, [u8]>> {
        if !self.checked || self.replaced.contains_key(&t.name) {
            if let Some(b) = self.replaced.get(&t.name) {
                return Ok(Cow::Borrowed(&b[at..at + len]));
            }
            let part = &self.parts[t.part];
            let start = part.data_offset + t.offset as usize + at;
            return Ok(Cow::Borrowed(&part.mmap[start..start + len]));
        }
        let mut out = vec![0u8; len];
        let (path, start) = self.tensor_location(t);
        self.parts[t.part]
            .read_exact_at(&mut out, start + at as u64)
            .with_context(|| format!("reading {} from {} (byte {})", t.name, path.display(), start + at as u64))?;
        Ok(Cow::Owned(out))
    }

    /// Starts reading `tensors` ahead of their use, in this order, when
    /// weights are read from the file ([`GgufFile::set_checked_reads`]; a
    /// mapping's pages are read ahead by the system). The caller reports each
    /// tensor's [`GgufFile::file_bytes`] as it is done with it.
    pub fn read_ahead<'a>(&self, tensors: impl IntoIterator<Item = &'a TensorInfo>) -> Option<ReadAhead> {
        let ranges = || tensors.into_iter().filter(|t| !self.replaced.contains_key(&t.name)).map(|t| {
            let (path, start) = self.tensor_location(t);
            (path.to_owned(), start, self.file_bytes(t) as u64)
        });
        self.checked.then(|| ReadAhead::new(ranges().collect()))
    }

    /// The file that holds a tensor's data, and where in it they start.
    pub fn tensor_location(&self, t: &TensorInfo) -> (&Path, u64) {
        let part = &self.parts[t.part];
        (&part.path, part.data_offset as u64 + t.offset)
    }

    /// Total bytes of tensor data.
    pub fn tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| self.file_bytes(t) as u64).sum()
    }

    /// Tells the OS we no longer need the cached pages of these tensors
    /// (after they were uploaded to the GPU). Purely advisory.
    pub fn release_pages(&self, t: &TensorInfo) {
        #[cfg(unix)]
        {
            let part = &self.parts[t.part];
            let start = part.data_offset + t.offset as usize;
            let page = 4096usize;
            let aligned = start.div_ceil(page) * page;
            let end = (start + self.file_bytes(t)) / page * page;
            if end > aligned {
                // SAFETY: the mapping is read-only and file-backed, so dropped
                // pages are simply re-read from the file if touched again.
                let _ = unsafe {
                    part.mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, aligned, end - aligned)
                };
            }
        }
        #[cfg(not(unix))]
        let _ = t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    /// Writes a GGUF file with integer metadata and one-dimensional F32 tensors.
    fn write(path: &Path, meta: &[(&str, u32)], tensors: &[(&str, &[f32])]) {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((meta.len() as u64).to_le_bytes());
        for (k, v) in meta {
            string(&mut b, k);
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
        let mut data: Vec<u8> = Vec::new();
        for (name, v) in tensors {
            string(&mut b, name);
            b.extend(1u32.to_le_bytes());
            b.extend((v.len() as u64).to_le_bytes());
            b.extend(0u32.to_le_bytes());
            b.extend((data.len() as u64).to_le_bytes());
            data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            data.resize(data.len().div_ceil(32) * 32, 0);
        }
        b.resize(b.len().div_ceil(32) * 32, 0);
        b.extend(data);
        std::fs::write(path, b).unwrap();
    }

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vkllm-gguf-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn contents_need_only_the_header() {
        let d = dir("contents");
        let p = d.join("m.gguf");
        write(&p, &[("x.block_count", 1)], &[("a", &[1.0; 64]), ("b", &[2.0; 64])]);
        let file = std::fs::read(&p).unwrap();
        let want = Contents { architecture: String::new(), types: vec![GgmlType::F32] };
        assert_eq!(GgufFile::open(&p).unwrap().contents(), want);
        // The tensors' data are missing, and it comes in small pieces.
        let head = &file[..file.len() - 512];
        assert_eq!(Contents::read(head.chunks(7).fold(Box::new(std::io::empty()) as Box<dyn Read>, |r, c| Box::new(r.chain(c)))).unwrap(), want);
        // A header cut short, and something else.
        assert!(Contents::read(&file[..60]).unwrap_err().is::<reader::UnexpectedEnd>());
        assert!(Contents::read(&b"<html>not a model"[..]).unwrap_err().to_string().contains("not a GGUF file"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn split_files_open_as_one() {
        let d = dir("split");
        let p = |i: usize| d.join(format!("m-{i:05}-of-00002.gguf"));
        let part = |no: u32| [("split.no", no), ("split.count", 2), ("split.tensors.count", 3)];
        write(&p(1), &[&part(0)[..], &[("general.file_type", 7)]].concat(), &[("a", &[1.0, 2.0])]);
        write(&p(2), &part(1), &[("b", &[3.0]), ("c", &[4.0, 5.0, 6.0])]);
        let mut f = GgufFile::open(p(1)).unwrap();
        assert_eq!((f.parts.len(), f.tensors.len(), f.get_u64("general.file_type")), (2, 3, Some(7)));
        // Mapped and read from the file, the bytes are the same.
        for checked in [false, true] {
            f.set_checked_reads(checked);
            let c = f.tensor("c").unwrap();
            assert_eq!(c.part, 1);
            assert_eq!(f.read_range(c, 4, 8).unwrap()[..], [5f32.to_le_bytes(), 6f32.to_le_bytes()].concat());
            assert_eq!(f.tensor_location(c).0, p(2));
        }
        // Under other names, the files are given in order.
        let (first, second) = (d.join("one"), d.join("two"));
        std::fs::copy(p(1), &first).unwrap();
        std::fs::copy(p(2), &second).unwrap();
        assert_eq!(GgufFile::open_split(&first, std::slice::from_ref(&second)).unwrap().tensors.len(), 3);
        assert!(GgufFile::open(&first).err().unwrap().to_string().contains("can't be found"));
        assert!(GgufFile::open_split(&first, &[second.clone(), second]).err().unwrap().to_string().contains("split into 2 files, not 3"));
        // Only the first file opens the model.
        let e = GgufFile::open(p(2)).err().unwrap().to_string();
        assert!(e.contains("open its first file"), "{e}");
        // A file cut short, one of another model, and a missing one are errors.
        write(&p(2), &part(1), &[("b", &[3.0])]);
        assert!(GgufFile::open(p(1)).err().unwrap().to_string().contains("hold 2 tensors, expected 3"));
        write(&p(2), &[("split.no", 1), ("split.count", 3)], &[("b", &[3.0])]);
        assert!(GgufFile::open(p(1)).err().unwrap().to_string().contains("doesn't belong to"));
        std::fs::remove_file(p(2)).unwrap();
        assert!(format!("{:#}", GgufFile::open(p(1)).err().unwrap()).contains("m-00002-of-00002.gguf"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn weights_convert_as_they_are_read() {
        let d = dir("convert");
        let p = d.join("m.gguf");
        let x: Vec<f32> = (0..96).map(|i| (i as f32 - 40.0) / 8.0).collect();
        write(&p, &[], &[("a", &x), ("b", &[7.0])]);
        let mut f = GgufFile::open(&p).unwrap();
        let before = f.tensor_bytes();
        f.store_as_q8_0("a").unwrap();
        for checked in [false, true] {
            f.set_checked_reads(checked);
            let ahead = f.read_ahead(&f.tensors);
            assert_eq!(ahead.is_some(), checked);
            let a = f.tensor("a").unwrap();
            assert_eq!((a.ty, a.n_bytes(), f.tensor_bytes()), (GgmlType::Q8_0, 3 * 34, before));
            let mut y = [0f32; 64];
            dequant::dequantize(a.ty, &f.read_range(a, 34, 68).unwrap(), &mut y).unwrap();
            assert!(x[32..].iter().zip(&y).all(|(a, b)| (a - b).abs() < 0.03), "{y:?}");
        }
        assert!(f.store_as_q8_0("b").is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn checked_reads_fail_cleanly() {
        let d = dir("short");
        let p = d.join("m.gguf");
        write(&p, &[], &[("a", &[1.0; 4096])]);
        let mut f = GgufFile::open(&p).unwrap();
        f.set_checked_reads(true);
        // The file shrinks underneath the open model (mapped, this would be a SIGBUS).
        std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(200).unwrap();
        let a = f.tensor("a").unwrap();
        // Reading ahead leaves the error to the reader.
        let ahead = f.read_ahead([a]).unwrap();
        ahead.used(f.file_bytes(a) as u64);
        drop(ahead);
        let e = f.read_range(a, 8192, 64).err().unwrap().to_string();
        assert!(e.starts_with("reading a from "), "{e}");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
