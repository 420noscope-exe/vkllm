//! Binary GGUF header parser (versions 2 and 3, little-endian).

use anyhow::{Result, bail, ensure};

use crate::{Array, GgmlType, TensorInfo, Value};

const MAGIC: u32 = 0x4655_4747; // "GGUF"
/// Sanity limits so a corrupt header can't make us allocate gigabytes.
const MAX_STRING: u64 = 1 << 30;
const MAX_ARRAY: u64 = 1 << 32;
const MAX_DIMS: u32 = 8;

pub(crate) struct Header {
    pub version: u32,
    pub alignment: u64,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: usize,
}

/// The file ends (at this offset) before its header does.
#[derive(Debug)]
pub(crate) struct UnexpectedEnd(usize);

impl std::fmt::Display for UnexpectedEnd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unexpected end of file at offset {}", self.0)
    }
}

impl std::error::Error for UnexpectedEnd {}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.buf.len() - self.pos < n {
            return Err(UnexpectedEnd(self.pos).into());
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        ensure!(len <= MAX_STRING, "string too long ({len} bytes)");
        let bytes = self.take(len as usize)?;
        // Some vocabularies contain invalid UTF-8 fragments; keep them lossily.
        Ok(match std::str::from_utf8(bytes) {
            Ok(s) => s.to_owned(),
            Err(_) => String::from_utf8_lossy(bytes).into_owned(),
        })
    }

    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::String(self.string()?),
            9 => Value::Array(self.array_value()?),
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            _ => bail!("unknown metadata value type {ty}"),
        })
    }

    fn array_value(&mut self) -> Result<Array> {
        let ty = self.u32()?;
        let n = self.u64()?;
        ensure!(n <= MAX_ARRAY, "array too long ({n} elements)");
        let n = n as usize;
        macro_rules! prim {
            ($variant:ident, $read:expr) => {{
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push($read(self)?);
                }
                Array::$variant(v)
            }};
        }
        Ok(match ty {
            0 => Array::U8(self.take(n)?.to_vec()),
            1 => Array::I8(self.take(n)?.iter().map(|&b| b as i8).collect()),
            2 => prim!(U16, Self::u16),
            3 => prim!(I16, |c: &mut Self| c.u16().map(|v| v as i16)),
            4 => prim!(U32, Self::u32),
            5 => prim!(I32, |c: &mut Self| c.u32().map(|v| v as i32)),
            6 => prim!(F32, |c: &mut Self| c.u32().map(f32::from_bits)),
            7 => Array::Bool(self.take(n)?.iter().map(|&b| b != 0).collect()),
            8 => prim!(String, Self::string),
            9 => prim!(Array, Self::array_value),
            10 => prim!(U64, Self::u64),
            11 => prim!(I64, |c: &mut Self| c.u64().map(|v| v as i64)),
            12 => prim!(F64, |c: &mut Self| c.u64().map(f64::from_bits)),
            _ => bail!("unknown array element type {ty}"),
        })
    }
}

pub(crate) fn parse(buf: &[u8]) -> Result<Header> {
    let mut c = Cursor { buf, pos: 0 };
    let magic = c.u32()?;
    if magic.swap_bytes() == MAGIC {
        bail!("big-endian GGUF files are not supported");
    }
    ensure!(magic == MAGIC, "not a GGUF file");
    let version = c.u32()?;
    ensure!(version == 2 || version == 3, "unsupported GGUF version {version}");

    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;
    ensure!(n_tensors < 1 << 24 && n_kv < 1 << 24, "implausible header counts");

    let mut metadata = Vec::with_capacity(n_kv as usize);
    for _ in 0..n_kv {
        let key = c.string()?;
        let ty = c.u32()?;
        let value = c.value(ty)?;
        metadata.push((key, value));
    }

    let alignment = metadata
        .iter()
        .find(|(k, _)| k == "general.alignment")
        .and_then(|(_, v)| v.as_u64())
        .unwrap_or(32);
    ensure!(alignment.is_power_of_two(), "general.alignment must be a power of two");

    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = c.string()?;
        let n_dims = c.u32()?;
        ensure!((1..=MAX_DIMS).contains(&n_dims), "tensor {name} has {n_dims} dimensions");
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(c.u64()?);
        }
        let raw_ty = c.u32()?;
        let ty = GgmlType::from_id(raw_ty)
            .ok_or_else(|| anyhow::anyhow!("tensor {name} has unknown ggml type {raw_ty}"))?;
        let offset = c.u64()?;
        ensure!(offset % alignment == 0, "tensor {name} data is misaligned");
        let elements = dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
        ensure!(elements.is_some_and(|e| e < 1 << 40), "tensor {name} is implausibly large");
        tensors.push(TensorInfo { name, dims, ty, offset, part: 0 });
    }

    let data_offset = (c.pos as u64).div_ceil(alignment) * alignment;
    if data_offset as usize > buf.len() {
        return Err(UnexpectedEnd(c.pos).into());
    }

    Ok(Header { version, alignment, metadata, tensors, data_offset: data_offset as usize })
}
