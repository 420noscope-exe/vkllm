//! Buffers and device memory.
//!
//! Buffers are sub-allocated from a few large `vkDeviceMemory` blocks (drivers
//! limit the number of allocations, and big blocks avoid fragmentation), of at
//! most [`BLOCK_LIMIT`] bytes unless `$VKLLM_BLOCK_MB` says otherwise. Each
//! buffer holds an `Arc` to its block, so a block is freed exactly when the
//! last buffer in it is dropped.

use std::ptr::NonNull;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use ash::vk;

use crate::device::{Device, DeviceShared};

/// Where a buffer lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryKind {
    /// GPU memory (VRAM). Mapped only when the driver exposes it as host
    /// visible (integrated GPUs, resizable BAR), which lets uploads skip staging.
    Device,
    /// System memory the GPU reads over the bus: staging buffers, inputs, and
    /// the fallback for weights that don't fit in VRAM. CPU-cached, because
    /// cards were seen to read old zeros from uncached memory (see `pick_type`).
    Host,
    /// System memory the CPU reads results back from (cached when possible).
    Readback,
}

const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// Largest block buffers are packed into (64 MiB), unless `$VKLLM_BLOCK_MB`
/// sets another size (see [`block_limit`]); never more than the device's
/// `maxMemoryAllocationSize`.
///
/// Blocks were 1 GiB until 2026-12. With NVIDIA's Windows driver (581.80, GTX
/// 1070 and 1660 SUPER), loading 20 GB models across four cards then killed a
/// card on the first copy into a fresh block, sometimes taking the system down
/// (bugcheck 0x10E, video memory manager). 256 MiB blocks fixed gemma4:31b
/// until Q4_K/Q6_K were widened on upload, which changed the block sizes and
/// brought the failure back; 64 MiB blocks load it cleanly again, at the same
/// speed. Each block is allocated at the size of what it holds, so a smaller
/// limit wastes no memory, and a buffer larger than the limit still gets a
/// block of its own. The engine keeps expert tensors' chunks within one block
/// ([`Device::block_limit`]): 120-320 MiB blocks of their own crashed the
/// same driver loading qwen3-coder:30b and gemma4:26b (2026-12-02).
const BLOCK_LIMIT: u64 = 64 << 20;

/// The block size in bytes: `$VKLLM_BLOCK_MB` MiB if set, else
/// [`BLOCK_LIMIT`]. Fails on anything but a positive whole number of MiB.
fn block_limit() -> Result<u64> {
    let Ok(v) = std::env::var("VKLLM_BLOCK_MB") else { return Ok(BLOCK_LIMIT) };
    match v.trim().parse::<u64>() {
        Ok(mb) if mb > 0 => Ok(mb.saturating_mul(1 << 20)),
        _ => bail!("VKLLM_BLOCK_MB={v}: expected a positive number of MiB"),
    }
}

pub(crate) struct Block {
    dev: Arc<DeviceShared>,
    raw: vk::DeviceMemory,
    size: u64,
    flags: vk::MemoryPropertyFlags,
    mapped: Option<NonNull<u8>>,
}

// SAFETY: the mapped pointer is only dereferenced through `Buffer` methods,
// which hand out access according to Rust borrowing rules.
unsafe impl Send for Block {}
unsafe impl Sync for Block {}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: no buffer references this block any more (they hold Arcs).
        // Freeing implicitly unmaps.
        unsafe { self.dev.raw.free_memory(self.raw, None) };
    }
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A storage buffer.
pub struct Buffer {
    dev: Arc<DeviceShared>,
    pub(crate) raw: vk::Buffer,
    /// Unique for the life of the process, unlike `raw`, which drivers reuse
    /// once a buffer is destroyed (so cached descriptor sets key on this).
    pub(crate) id: u64,
    size: u64,
    block: Arc<Block>,
    offset: u64,
    kind: MemoryKind,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the buffer is owned; callers guarantee the GPU is done with it
        // (recorders wait for their fences before buffers can be dropped).
        unsafe { self.dev.raw.destroy_buffer(self.raw, None) };
    }
}

/// A range of a buffer, used as a kernel binding or copy operand.
#[derive(Clone, Copy)]
pub struct BufferSlice<'a> {
    pub(crate) buffer: &'a Buffer,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

impl<'a> BufferSlice<'a> {
    /// Bytes in the slice.
    pub fn size(&self) -> u64 {
        self.size
    }
    /// Byte offset into the buffer.
    pub fn offset(&self) -> u64 {
        self.offset
    }
    /// `size` bytes from `offset` within this slice.
    pub fn sub(&self, offset: u64, size: u64) -> BufferSlice<'a> {
        assert!(offset + size <= self.size, "sub-slice {offset}+{size} out of bounds ({})", self.size);
        BufferSlice { buffer: self.buffer, offset: self.offset + offset, size }
    }
}

impl Buffer {
    /// Bytes in the buffer.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The kind of memory requested for it.
    pub fn kind(&self) -> MemoryKind {
        self.kind
    }

    /// True when the buffer ended up in device-local memory.
    pub fn is_device_local(&self) -> bool {
        self.block.flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }

    /// Whether the CPU can read and write it directly (host-visible memory).
    pub fn is_mapped(&self) -> bool {
        self.block.mapped.is_some()
    }

    /// The whole buffer as a slice.
    pub fn whole(&self) -> BufferSlice<'_> {
        BufferSlice { buffer: self, offset: 0, size: self.size }
    }

    /// `size` bytes from `offset`; panics if out of bounds.
    pub fn slice(&self, offset: u64, size: u64) -> BufferSlice<'_> {
        assert!(offset + size <= self.size, "slice {offset}+{size} out of bounds ({})", self.size);
        BufferSlice { buffer: self, offset, size }
    }

    fn coherent(&self) -> bool {
        self.block.flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
    }

    /// Mapped range rounded out to the non-coherent atom size, clamped to the block.
    fn atom_range(&self, offset: u64, len: u64) -> vk::MappedMemoryRange<'static> {
        let atom = self.dev.info.non_coherent_atom_size;
        let start = (self.offset + offset) / atom * atom;
        let end = ((self.offset + offset + len).div_ceil(atom) * atom).min(self.block.size);
        vk::MappedMemoryRange::default().memory(self.block.raw).offset(start).size(end - start)
    }

    /// The buffer's mapped memory, for filling it directly (e.g. repacking
    /// weights straight into upload memory). Call [`Buffer::flush`] afterwards.
    pub fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        let ptr = self.block.mapped?;
        // SAFETY: the range lies inside the mapped block and belongs to this
        // buffer alone; `&mut self` makes the borrow exclusive on the CPU side.
        Some(unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr().add(self.offset as usize), self.size as usize) })
    }

    /// Makes CPU writes visible to the GPU (no-op for coherent memory).
    pub fn flush(&self, offset: u64, len: u64) -> Result<()> {
        if self.is_mapped() && !self.coherent() && len > 0 {
            unsafe { self.dev.raw.flush_mapped_memory_ranges(&[self.atom_range(offset, len)]) }?;
        }
        Ok(())
    }

    /// Copies `data` into the buffer at `offset` (mapped buffers only).
    pub fn write(&mut self, offset: u64, data: &[u8]) -> Result<()> {
        ensure!(offset + data.len() as u64 <= self.size, "write out of bounds");
        let dst = self.mapped_mut().context("buffer is not host visible")?;
        dst[offset as usize..offset as usize + data.len()].copy_from_slice(data);
        self.flush(offset, data.len() as u64)
    }

    /// Copies from the buffer into `out` (mapped buffers only). The caller
    /// must have waited for GPU work writing this range.
    pub fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        ensure!(offset + out.len() as u64 <= self.size, "read out of bounds");
        let ptr = self.block.mapped.context("buffer is not host visible")?;
        if !self.coherent() && !out.is_empty() {
            unsafe { self.dev.raw.invalidate_mapped_memory_ranges(&[self.atom_range(offset, out.len() as u64)]) }?;
        }
        // SAFETY: in-bounds range of the mapped block; GPU writes are complete (caller contract).
        let src = unsafe { std::slice::from_raw_parts(ptr.as_ptr().add((self.offset + offset) as usize), out.len()) };
        out.copy_from_slice(src);
        Ok(())
    }

    /// Reads `out.len()` f32 values starting at byte `offset`.
    pub fn read_f32(&self, offset: u64, out: &mut [f32]) -> Result<()> {
        // SAFETY: f32 has no invalid bit patterns; the byte view covers exactly `out`.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        self.read(offset, bytes)
    }

    /// Writes floats at byte `offset` (see `write`).
    pub fn write_f32(&mut self, offset: u64, data: &[f32]) -> Result<()> {
        // SAFETY: plain f32 data viewed as bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.write(offset, bytes)
    }
}

/// Chooses a memory type for `kind` among `type_bits`.
fn pick_type(dev: &DeviceShared, type_bits: u32, kind: MemoryKind) -> Option<u32> {
    use vk::MemoryPropertyFlags as F;
    let heaps = &dev.info.heaps;
    let mut best: Option<(i64, u32)> = None;
    for (i, &(flags, heap)) in dev.info.memory_types.iter().enumerate() {
        // AMD's device-coherent types need an extra device feature and are slow; skip them.
        let excluded = F::PROTECTED | F::DEVICE_COHERENT_AMD | F::DEVICE_UNCACHED_AMD;
        if type_bits & (1 << i) == 0 || flags.intersects(excluded) {
            continue;
        }
        let device_local = flags.contains(F::DEVICE_LOCAL);
        let visible = flags.contains(F::HOST_VISIBLE);
        let heap_size = heaps.get(heap as usize).map_or(0, |h| h.size);
        // Bigger heaps win ties; scores dominate the heap term.
        let heap_score = (heap_size >> 30) as i64;
        let score = match kind {
            MemoryKind::Device => {
                if !device_local {
                    continue;
                }
                // Discrete GPUs: plain VRAM first (BAR-visible VRAM is often a small
                // window). Integrated GPUs share system RAM, so a host-visible type
                // costs nothing and lets uploads write weights in place.
                let uma = dev.info.device_type == crate::DeviceType::Integrated;
                1000 + match (uma, visible) {
                    (true, true) | (false, false) => 100,
                    _ => 0,
                }
            }
            MemoryKind::Host => {
                if !visible || !flags.contains(F::HOST_COHERENT) {
                    continue;
                }
                // Uncached (write-combined) system memory isn't safe to rely on.
                // Cards read it without asking the CPU's cache, and on a Ryzen
                // 1700 with Linux 7.0 bytes the CPU had just written could still
                // be in there: a Radeon RX 590 and Tesla P40s then read the zeros
                // the pages held before, in whole 64-byte cache lines, which
                // silently corrupted weights and inputs (2026-12). Reads of
                // cached memory do ask, and never went wrong.
                let cached = flags.contains(F::HOST_CACHED);
                1000 + if cached { 100 } else { 0 } - if device_local { 500 } else { 0 }
            }
            MemoryKind::Readback => {
                if !visible {
                    continue;
                }
                1000 + if flags.contains(F::HOST_CACHED) { 200 } else { 0 }
                    + if flags.contains(F::HOST_COHERENT) { 50 } else { 0 }
                    - if device_local { 500 } else { 0 }
            }
        };
        let score = score * 1000 + heap_score;
        if best.is_none_or(|(s, _)| score > s) {
            best = Some((score, i as u32));
        }
    }
    best.map(|(_, i)| i)
}

impl Device {
    /// The largest block this device packs buffers into: the smaller of
    /// `BLOCK_LIMIT` (or `$VKLLM_BLOCK_MB`) and `maxMemoryAllocationSize`.
    /// Fails if `$VKLLM_BLOCK_MB` is set to something other than a number of MiB.
    pub fn block_limit(&self) -> Result<u64> {
        Ok(self.0.info.max_allocation_size.min(block_limit()?))
    }

    /// Creates one buffer with its own allocation.
    pub fn create_buffer(&self, size: u64, kind: MemoryKind) -> Result<Buffer> {
        Ok(self.create_buffers(&[size], kind)?.pop().unwrap())
    }

    /// Creates buffers packed into as few allocations as possible.
    /// Fails up front if the memory heap's budget can't hold them, or if
    /// `$VKLLM_BLOCK_MB` is set to something other than a number of MiB.
    pub fn create_buffers(&self, sizes: &[u64], kind: MemoryKind) -> Result<Vec<Buffer>> {
        let dev = &self.0;
        let raw = &dev.raw;
        let limit = dev.info.max_allocation_size.min(block_limit()?);

        // Create the VkBuffers first; their requirements decide the packing.
        struct Pending {
            raw: vk::Buffer,
            size: u64,
            req: vk::MemoryRequirements,
        }
        let mut pending: Vec<Pending> = Vec::with_capacity(sizes.len());
        let cleanup = |pending: &[Pending]| {
            for p in pending {
                unsafe { raw.destroy_buffer(p.raw, None) };
            }
        };
        for &size in sizes {
            if size > dev.info.max_storage_buffer_range {
                cleanup(&pending);
                bail!("buffer of {size} bytes exceeds the device's maxStorageBufferRange");
            }
            let info = vk::BufferCreateInfo::default()
                .size(size.max(4))
                .usage(USAGE)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let b = match unsafe { raw.create_buffer(&info, None) } {
                Ok(b) => b,
                Err(e) => {
                    cleanup(&pending);
                    return Err(e).context("vkCreateBuffer");
                }
            };
            let req = unsafe { raw.get_buffer_memory_requirements(b) };
            pending.push(Pending { raw: b, size, req });
        }

        let type_bits = pending.iter().fold(u32::MAX, |acc, p| acc & p.req.memory_type_bits);
        let Some(type_index) = pick_type(dev, type_bits, kind) else {
            cleanup(&pending);
            bail!("no suitable memory type for {kind:?} buffers on {}", dev.info.name);
        };
        let (flags, heap) = dev.info.memory_types[type_index as usize];

        // Pack into blocks.
        let mut plan: Vec<(u64, Vec<(usize, u64)>)> = Vec::new(); // (block size, [(buffer, offset)])
        for (i, p) in pending.iter().enumerate() {
            let align = p.req.alignment.max(dev.info.min_storage_offset_alignment).max(dev.info.non_coherent_atom_size);
            let fits = plan.last().map(|(used, _)| used.div_ceil(align) * align + p.req.size <= limit);
            if fits != Some(true) {
                plan.push((0, Vec::new()));
            }
            let (used, members) = plan.last_mut().unwrap();
            let off = used.div_ceil(align) * align;
            members.push((i, off));
            *used = off + p.req.size;
        }

        let total: u64 = plan.iter().map(|(s, _)| s).sum();
        let heaps = self.heaps();
        if let Some(h) = heaps.get(heap as usize)
            && dev.info.has_memory_budget
            && total > h.available()
        {
            cleanup(&pending);
            bail!(
                "not enough memory on {} heap {heap}: need {:.1} MiB, {:.1} MiB available",
                dev.info.name,
                total as f64 / 1048576.0,
                h.available() as f64 / 1048576.0
            );
        }

        crate::trace::trace(|| {
            let h = heaps.get(heap as usize);
            format!(
                "alloc {} {kind:?}: {} buffers, {:.1} MiB in {} blocks (largest {:.1} MiB); heap {heap} usage {:.1} / budget {:.1} MiB",
                dev.info.name,
                pending.len(),
                total as f64 / 1048576.0,
                plan.len(),
                plan.iter().map(|p| p.0).max().unwrap_or(0) as f64 / 1048576.0,
                h.map_or(0, |h| h.usage) as f64 / 1048576.0,
                h.map_or(0, |h| h.budget) as f64 / 1048576.0
            )
        });
        let mut out: Vec<Option<Buffer>> = (0..pending.len()).map(|_| None).collect();
        for (block_size, members) in plan {
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(block_size).memory_type_index(type_index);
            let mem = match unsafe { raw.allocate_memory(&alloc, None) } {
                Ok(m) => m,
                Err(e) => {
                    // Buffers already wrapped in `out` clean themselves up; destroy the rest.
                    for (i, p) in pending.iter().enumerate() {
                        if out[i].is_none() {
                            unsafe { raw.destroy_buffer(p.raw, None) };
                        }
                    }
                    return Err(e).with_context(|| {
                        format!("allocating {:.1} MiB of {kind:?} memory on {}", block_size as f64 / 1048576.0, dev.info.name)
                    });
                }
            };
            let mapped = if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                match unsafe { raw.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
                    Ok(p) => NonNull::new(p as *mut u8),
                    Err(_) => None,
                }
            } else {
                None
            };
            let block = Arc::new(Block { dev: dev.clone(), raw: mem, size: block_size, flags, mapped });
            for (i, off) in members {
                let p = &pending[i];
                if let Err(e) = unsafe { raw.bind_buffer_memory(p.raw, mem, off) } {
                    for (j, p) in pending.iter().enumerate() {
                        if out[j].is_none() {
                            unsafe { raw.destroy_buffer(p.raw, None) };
                        }
                    }
                    return Err(e).context("vkBindBufferMemory");
                }
                out[i] = Some(Buffer { dev: dev.clone(), raw: p.raw, id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed), size: p.size, block: block.clone(), offset: off, kind });
            }
        }
        Ok(out.into_iter().map(|b| b.unwrap()).collect())
    }
}
