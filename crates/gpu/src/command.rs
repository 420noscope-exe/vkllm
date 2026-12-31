//! Command recording with automatic barriers and cached descriptor sets.
//!
//! A forward pass is written as a plain sequence of `dispatch` calls. The
//! recorder tracks which buffers have been written since the last barrier and
//! inserts a barrier only before a dispatch that touches one of them, so
//! independent kernels (e.g. the Q, K and V projections) can overlap.
//!
//! Descriptor sets are cached by (kernel layout, bound ranges). The buffers of
//! a loaded model never change, so after the first token every set is reused.
//! The cache holds raw handles: a recorder must be dropped (or `clear_cache`d)
//! before buffers it has bound are destroyed, which owners ensure by keeping
//! the recorder next to the buffers it uses.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use ash::vk;

use crate::device::{Device, DeviceShared};
use crate::kernel::Kernel;
use crate::memory::BufferSlice;

/// Most buffers a kernel binds (Qwen 3.5's M-RoPE rope-and-store kernel binds 9).
pub(crate) const MAX_BINDINGS: usize = 9;
const SETS_PER_POOL: u32 = 1024;
/// Cached descriptor sets kept before the cache is emptied.
const CACHE_LIMIT: usize = 16 * SETS_PER_POOL as usize;

#[derive(Clone, Copy, PartialEq, Eq)]
struct SetKey {
    layout: vk::DescriptorSetLayout,
    n: u8,
    bindings: [(u64, u64, u64); MAX_BINDINGS], // (buffer id, offset, size); unused ones zero
}

/// Hashes only the `n` bindings in use (most kernels bind 2 to 5 buffers):
/// the lookup runs for every dispatch. Hashing all `MAX_BINDINGS` slots made
/// single-token generation 0.3–0.9% slower on two Tesla P40s once the limit
/// went from 8 to 9; hashing the used ones is 0.3–1% faster than all 8 were.
impl std::hash::Hash for SetKey {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.layout.hash(h);
        self.n.hash(h);
        self.bindings[..self.n as usize].hash(h);
    }
}

#[derive(PartialEq, Eq)]
enum State {
    Idle,
    Recording,
    Submitted,
}

struct Profiler {
    pool: vk::QueryPool,
    capacity: u32,
    used: u32,
    labels: Vec<String>,
}

/// Records compute work for one device and submits it to its queue.
///
/// Between `begin` and `submit`, `dispatch` and `copy` record commands and the
/// recorder inserts a pipeline barrier only where a binding reads or writes a
/// buffer an earlier, unbarriered command wrote (or writes one it read).
/// Descriptor sets are created once per (kernel, bindings) and cached, keyed
/// by buffer ids that are never reused. `split` ends the current command buffer
/// and submits it (unless `hold_splits`), so one step can be several GPU jobs.
/// With `enable_profiling`, every dispatch gets timestamps, read back with
/// `profile_results`. Dropping the recorder waits for its work first.
pub struct Recorder {
    dev: Arc<DeviceShared>,
    pool: vk::CommandPool,
    /// Command buffers of the current step; `split` moves on to the next one.
    cmds: Vec<vk::CommandBuffer>,
    cur: usize,
    /// Command buffers of this step before this one are already submitted.
    submitted: usize,
    /// When set, `split` ends command buffers without submitting them; they
    /// go out (still one job each) at `submit`. For recording ahead while the
    /// input isn't ready yet.
    pub hold_splits: bool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    desc_pools: Vec<vk::DescriptorPool>,
    pool_left: u32,
    cache: HashMap<SetKey, vk::DescriptorSet>,
    state: State,
    written: HashSet<vk::Buffer>,
    read: HashSet<vk::Buffer>,
    bound_pipeline: vk::Pipeline,
    profiler: Option<Profiler>,
    /// Appended to the next dispatch's profiler label.
    pub label_suffix: Option<String>,
    /// Dispatches recorded since `begin`.
    pub dispatches: u32,
    /// Barriers inserted since `begin`.
    pub barriers: u32,
}

impl Device {
    /// A new recorder on this device's compute queue.
    pub fn recorder(&self) -> Result<Recorder> {
        let dev = &self.0;
        let raw = &dev.raw;
        let pool = unsafe {
            raw.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(dev.queue_family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }?;
        let cmd = match unsafe {
            raw.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        } {
            Ok(c) => c[0],
            Err(e) => {
                unsafe { raw.destroy_command_pool(pool, None) };
                return Err(e.into());
            }
        };
        let fence = match unsafe { raw.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(f) => f,
            Err(e) => {
                unsafe { raw.destroy_command_pool(pool, None) };
                return Err(e.into());
            }
        };
        Ok(Recorder {
            dev: dev.clone(),
            pool,
            cmds: vec![cmd],
            cur: 0,
            submitted: 0,
            hold_splits: false,
            cmd,
            fence,
            desc_pools: Vec::new(),
            pool_left: 0,
            cache: HashMap::new(),
            state: State::Idle,
            written: HashSet::new(),
            read: HashSet::new(),
            bound_pipeline: vk::Pipeline::null(),
            profiler: None,
            label_suffix: None,
            dispatches: 0,
            barriers: 0,
        })
    }
}

impl Recorder {
    /// Starts a new command buffer. Waits for the previous submission first.
    pub fn begin(&mut self) -> Result<()> {
        if self.state == State::Submitted {
            self.wait()?;
        }
        ensure!(self.state == State::Idle, "begin() while already recording");
        // Sets of destroyed buffers are never used again: drop them all now
        // and then (the GPU is idle here) so the cache does not grow forever.
        if self.cache.len() > CACHE_LIMIT {
            self.clear_cache()?;
        }
        let raw = &self.dev.raw;
        self.cur = 0;
        self.submitted = 0;
        self.cmd = self.cmds[0];
        unsafe {
            raw.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            raw.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        self.state = State::Recording;
        self.written.clear();
        self.read.clear();
        self.bound_pipeline = vk::Pipeline::null();
        self.dispatches = 0;
        self.barriers = 0;
        if let Some(p) = &mut self.profiler {
            p.used = 0;
            p.labels.clear();
            unsafe { raw.cmd_reset_query_pool(self.cmd, p.pool, 0, p.capacity) };
            unsafe { raw.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, p.pool, 0) };
            p.used = 1;
        }
        Ok(())
    }

    /// Whether dispatches are timestamped.
    pub fn is_profiling(&self) -> bool {
        self.profiler.is_some()
    }

    /// Whether `begin` was called and the work not yet submitted.
    pub fn is_recording(&self) -> bool {
        self.state == State::Recording
    }

    /// Records per-dispatch GPU timestamps (serialises dispatches).
    pub fn enable_profiling(&mut self, max_dispatches: u32) -> Result<()> {
        ensure!(self.dev.info.timestamps, "device doesn't support timestamps on its compute queue");
        if self.profiler.is_some() {
            return Ok(());
        }
        let capacity = max_dispatches + 1;
        let pool = unsafe {
            self.dev.raw.create_query_pool(
                &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(capacity),
                None,
            )
        }?;
        self.profiler = Some(Profiler { pool, capacity, used: 0, labels: Vec::new() });
        Ok(())
    }

    /// After `wait`: (label, nanoseconds) for each dispatch of the last submission.
    pub fn profile_results(&self) -> Result<Vec<(String, f64)>> {
        let Some(p) = &self.profiler else { return Ok(Vec::new()) };
        if p.used < 2 {
            return Ok(Vec::new());
        }
        let mut ts = vec![0u64; p.used as usize];
        unsafe {
            self.dev.raw.get_query_pool_results(p.pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
        }?;
        let period = self.dev.info.timestamp_period_ns as f64;
        Ok(p.labels.iter().enumerate().map(|(i, l)| (l.clone(), (ts[i + 1].wrapping_sub(ts[i])) as f64 * period)).collect())
    }

    fn barrier(&mut self) {
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        unsafe {
            self.dev.raw.cmd_pipeline_barrier(self.cmd, stages, stages, vk::DependencyFlags::empty(), &[mb], &[], &[])
        };
        self.written.clear();
        self.read.clear();
        self.barriers += 1;
    }

    /// Inserts a barrier if accessing these buffers conflicts with work since
    /// the last one. With `disjoint`, buffers this command writes are exempt:
    /// the caller promises it touches only parts of them that no unbarriered
    /// earlier command touched.
    fn hazard(&mut self, reads: &[vk::Buffer], writes: &[vk::Buffer], disjoint: bool) {
        let conflict = if disjoint {
            reads.iter().any(|b| !writes.contains(b) && self.written.contains(b))
        } else {
            reads.iter().any(|b| self.written.contains(b))
                || writes.iter().any(|b| self.written.contains(b) || self.read.contains(b))
        };
        if conflict {
            self.barrier();
        }
        self.read.extend(reads.iter().copied());
        self.written.extend(writes.iter().copied());
    }

    fn descriptor_set(&mut self, kernel: &Kernel, bindings: &[BufferSlice]) -> Result<vk::DescriptorSet> {
        let mut key = SetKey {
            layout: kernel.set_layout,
            n: bindings.len() as u8,
            bindings: [(0, 0, 0); MAX_BINDINGS],
        };
        for (k, b) in key.bindings.iter_mut().zip(bindings) {
            *k = (b.buffer.id, b.offset, b.size);
        }
        if let Some(&set) = self.cache.get(&key) {
            return Ok(set);
        }
        let raw = &self.dev.raw;
        if self.pool_left == 0 {
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(SETS_PER_POOL * MAX_BINDINGS as u32)];
            let pool = unsafe {
                raw.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default().max_sets(SETS_PER_POOL).pool_sizes(&sizes),
                    None,
                )
            }?;
            self.desc_pools.push(pool);
            self.pool_left = SETS_PER_POOL;
        }
        let layouts = [kernel.set_layout];
        let set = unsafe {
            raw.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(*self.desc_pools.last().unwrap())
                    .set_layouts(&layouts),
            )
        }
        .context("allocating descriptor set")?[0];
        self.pool_left -= 1;

        let infos: Vec<_> = bindings
            .iter()
            .map(|b| [vk::DescriptorBufferInfo::default().buffer(b.buffer.raw).offset(b.offset).range(b.size)])
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { raw.update_descriptor_sets(&writes, &[]) };
        self.cache.insert(key, set);
        Ok(set)
    }

    /// Records a dispatch. `push` must be exactly the kernel's push-constant size.
    pub fn dispatch(&mut self, kernel: &Kernel, bindings: &[BufferSlice], push: &[u8], groups: [u32; 3]) -> Result<()> {
        self.dispatch_inner(kernel, bindings, push, groups, false)
    }

    /// Records a dispatch that needs no barrier before it on account of the
    /// buffers it writes: the caller promises it touches only parts of them
    /// that no command since the last barrier touched, such as the outputs of
    /// other pairs written by an earlier chunk of the same expert tensor.
    /// Reading a buffer that earlier work wrote still gets a barrier.
    pub fn dispatch_disjoint(&mut self, kernel: &Kernel, bindings: &[BufferSlice], push: &[u8], groups: [u32; 3]) -> Result<()> {
        self.dispatch_inner(kernel, bindings, push, groups, true)
    }

    fn dispatch_inner(&mut self, kernel: &Kernel, bindings: &[BufferSlice], push: &[u8], groups: [u32; 3], disjoint: bool) -> Result<()> {
        ensure!(self.state == State::Recording, "dispatch outside begin()/submit()");
        ensure!(bindings.len() == kernel.access.len(), "{}: expected {} bindings", kernel.name, kernel.access.len());
        ensure!(push.len() as u32 == kernel.push_bytes, "{}: push constants are {} bytes", kernel.name, kernel.push_bytes);
        let max = self.dev.info.max_workgroup_count;
        if groups.iter().zip(max).any(|(&g, m)| g > m) {
            bail!("{}: dispatch {groups:?} exceeds device limits {max:?}", kernel.name);
        }
        if groups.contains(&0) {
            return Ok(());
        }
        let align = self.dev.info.min_storage_offset_alignment;
        let mut reads = [vk::Buffer::null(); MAX_BINDINGS];
        let mut writes = [vk::Buffer::null(); MAX_BINDINGS];
        let (mut nr, mut nw) = (0, 0);
        for (b, a) in bindings.iter().zip(&kernel.access) {
            ensure!(b.offset % align == 0, "{}: binding offset {} is not aligned to {align}", kernel.name, b.offset);
            if a.writes() {
                writes[nw] = b.buffer.raw;
                nw += 1;
            }
            if *a != crate::Access::Write {
                reads[nr] = b.buffer.raw;
                nr += 1;
            }
        }
        if self.profiler.is_some() {
            // Timing one dispatch at a time; the tracking below still sees
            // this dispatch's buffers so later copies wait for it.
            self.barrier();
        }
        self.hazard(&reads[..nr], &writes[..nw], disjoint);

        let set = self.descriptor_set(kernel, bindings)?;
        let raw = &self.dev.raw;
        unsafe {
            if self.bound_pipeline != kernel.pipeline {
                raw.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
                self.bound_pipeline = kernel.pipeline;
            }
            raw.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::COMPUTE, kernel.layout, 0, &[set], &[]);
            if !push.is_empty() {
                raw.cmd_push_constants(self.cmd, kernel.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            raw.cmd_dispatch(self.cmd, groups[0], groups[1], groups[2]);
        }
        self.dispatches += 1;
        if let Some(p) = &mut self.profiler
            && p.used < p.capacity
        {
            unsafe { raw.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, p.pool, p.used) };
            p.used += 1;
            match self.label_suffix.take() {
                Some(sfx) => p.labels.push(format!("{} {sfx}", kernel.name)),
                None => p.labels.push(kernel.name.clone()),
            }
        }
        Ok(())
    }

    /// Records a buffer-to-buffer copy.
    pub fn copy(&mut self, src: BufferSlice, dst: BufferSlice) -> Result<()> {
        ensure!(self.state == State::Recording, "copy outside begin()/submit()");
        ensure!(src.size == dst.size, "copy size mismatch");
        if src.size == 0 {
            return Ok(());
        }
        self.hazard(&[src.buffer.raw], &[dst.buffer.raw], false);
        let region = vk::BufferCopy::default().src_offset(src.offset).dst_offset(dst.offset).size(src.size);
        unsafe { self.dev.raw.cmd_copy_buffer(self.cmd, src.buffer.raw, dst.buffer.raw, &[region]) };
        Ok(())
    }

    /// Fills a range with a repeated 32-bit value (size must be a multiple of 4).
    pub fn fill(&mut self, dst: BufferSlice, value: u32) -> Result<()> {
        ensure!(self.state == State::Recording, "fill outside begin()/submit()");
        self.hazard(&[], &[dst.buffer.raw], false);
        unsafe { self.dev.raw.cmd_fill_buffer(self.cmd, dst.buffer.raw, dst.offset, dst.size, value) };
        Ok(())
    }

    /// Submits what has been recorded so far and continues in a new command
    /// buffer, without waiting. Long steps are split this way so no single
    /// GPU job runs long enough to trip the driver's hang detection. Barrier
    /// tracking carries over: barriers order work across submissions on the
    /// same queue, and the final fence covers everything submitted before it.
    pub fn split(&mut self) -> Result<()> {
        ensure!(self.state == State::Recording, "split() outside begin()/submit()");
        let dev = self.dev.clone();
        let raw = &dev.raw;
        unsafe { raw.end_command_buffer(self.cmd)? };
        self.cur += 1;
        if !self.hold_splits {
            self.submit_held()?;
        }
        self.next_cmd()
    }

    /// Begins command buffer `cur` of the step (allocating it the first time).
    fn next_cmd(&mut self) -> Result<()> {
        let raw = &self.dev.raw;
        if self.cur == self.cmds.len() {
            let more = unsafe {
                raw.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }?;
            self.cmds.push(more[0]);
        }
        self.cmd = self.cmds[self.cur];
        unsafe {
            raw.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?
        };
        self.bound_pipeline = vk::Pipeline::null();
        Ok(())
    }

    /// Makes everything recorded from here on wait for everything submitted
    /// to this device's queue before it, by any recorder. Barriers are
    /// otherwise tracked per recorder, so this is needed where one uses what
    /// another writes (weights streamed in while a step is being recorded).
    pub fn order(&mut self) -> Result<()> {
        ensure!(self.state == State::Recording, "order() outside begin()/submit()");
        self.barrier();
        Ok(())
    }

    /// Submits what has been recorded so far, waits for it, and continues in
    /// a new command buffer: for steps whose later parts depend on results
    /// the CPU has to look at first. Those are host-visible on return.
    pub fn sync(&mut self) -> Result<()> {
        ensure!(self.state == State::Recording && !self.hold_splits, "sync() while recording ahead");
        self.submit()?;
        self.wait()?;
        self.cur += 1;
        self.submitted = self.cur;
        self.next_cmd()?;
        self.state = State::Recording;
        // The wait belongs to no kernel.
        if let Some(p) = &mut self.profiler
            && p.used < p.capacity
        {
            unsafe { self.dev.raw.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, p.pool, p.used) };
            p.used += 1;
            p.labels.push("(waiting for the CPU)".to_owned());
        }
        Ok(())
    }

    /// Ends recording and submits. Results are host-visible after `wait`.
    pub fn submit(&mut self) -> Result<()> {
        ensure!(self.state == State::Recording, "submit() without begin()");
        let dev = self.dev.clone();
        let raw = &dev.raw;
        // Make every write visible to host reads after the fence.
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            raw.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
            raw.end_command_buffer(self.cmd)?;
        }
        if let Err(e) = self.submit_held() {
            self.state = State::Idle;
            return Err(e);
        }
        let cmds = [self.cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        let queue = self.dev.queue.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = unsafe { raw.queue_submit(*queue, &[submit], self.fence) } {
            self.dev.mark_if_lost(e);
            self.state = State::Idle;
            return Err(e).context("vkQueueSubmit");
        }
        self.state = State::Submitted;
        Ok(())
    }

    /// Submits the ended command buffers before the current one, one job each.
    fn submit_held(&mut self) -> Result<()> {
        let queue = self.dev.queue.lock().unwrap_or_else(|e| e.into_inner());
        while self.submitted < self.cur {
            let cmds = [self.cmds[self.submitted]];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            if let Err(e) = unsafe { self.dev.raw.queue_submit(*queue, &[submit], vk::Fence::null()) } {
                self.dev.mark_if_lost(e);
                return Err(e).context("vkQueueSubmit");
            }
            self.submitted += 1;
        }
        Ok(())
    }

    /// Waits for the last submission to finish.
    pub fn wait(&mut self) -> Result<()> {
        if self.state != State::Submitted {
            return Ok(());
        }
        let raw = &self.dev.raw;
        let r = unsafe { raw.wait_for_fences(&[self.fence], true, u64::MAX) };
        self.state = State::Idle;
        if let Err(e) = r {
            self.dev.mark_if_lost(e);
            anyhow::bail!("GPU work failed: {e} (the GPU was reset; a kernel ran too long or faulted)");
        }
        unsafe { raw.reset_fences(&[self.fence]) }?;
        Ok(())
    }

    /// `submit`, then `wait`.
    pub fn submit_and_wait(&mut self) -> Result<()> {
        self.submit()?;
        self.wait()
    }

    /// Forgets cached descriptor sets (call before destroying buffers this
    /// recorder has bound if the recorder itself stays alive).
    pub fn clear_cache(&mut self) -> Result<()> {
        self.wait()?;
        let raw = &self.dev.raw;
        for p in self.desc_pools.drain(..) {
            unsafe { raw.destroy_descriptor_pool(p, None) };
        }
        self.pool_left = 0;
        self.cache.clear();
        Ok(())
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let raw = &self.dev.raw;
        unsafe {
            let lost = self.dev.lost.load(std::sync::atomic::Ordering::Relaxed);
            if self.state == State::Submitted && !lost {
                let _ = raw.wait_for_fences(&[self.fence], true, u64::MAX);
            } else if self.state == State::Recording {
                let _ = raw.end_command_buffer(self.cmd);
            }
            for p in self.desc_pools.drain(..) {
                raw.destroy_descriptor_pool(p, None);
            }
            if let Some(p) = self.profiler.take() {
                raw.destroy_query_pool(p.pool, None);
            }
            raw.destroy_fence(self.fence, None);
            raw.destroy_command_pool(self.pool, None);
        }
    }
}
