//! Logical device: one compute queue plus a persistent pipeline cache.

use std::ffi::c_char;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use ash::{ext, vk};

use crate::instance::{DeviceInfo, HeapInfo, Instance};

/// How often to try creating a device that the driver says it can't initialize,
/// or that it says is lost before there is one: NVIDIA's 580.178.04 Linux
/// driver failed up to one time in twelve on Tesla P40s that worked on the next
/// try (2026-12).
const DEVICE_TRIES: usize = 4;

/// Opens the device `info` with `open`, up to [`DEVICE_TRIES`] times.
fn retry<T>(info: &str, mut open: impl FnMut() -> Result<T, vk::Result>) -> Result<T, vk::Result> {
    let mut tries = 1;
    loop {
        match open() {
            Err(e @ (vk::Result::ERROR_INITIALIZATION_FAILED | vk::Result::ERROR_DEVICE_LOST)) if tries < DEVICE_TRIES => {
                tries += 1;
                crate::trace::trace(|| format!("vkCreateDevice failed for {info} ({e:?}), try {tries} of {DEVICE_TRIES}"));
                runlog::record!("{info} failed to open ({e:?}), try {tries} of {DEVICE_TRIES}");
            }
            r => return r,
        }
    }
}

pub(crate) struct DeviceShared {
    pub instance: Arc<Instance>,
    pub raw: ash::Device,
    pub info: DeviceInfo,
    pub queue: Mutex<vk::Queue>,
    pub queue_family: u32,
    pub pipeline_cache: vk::PipelineCache,
    cache_path: Option<PathBuf>,
    /// Set once the driver reports VK_ERROR_DEVICE_LOST (GPU reset); teardown
    /// then skips calls that some drivers mishandle on a lost device.
    pub lost: AtomicBool,
}

/// A Vulkan logical device. Cheap to clone; the device is destroyed when the
/// last clone and the last object created from it are dropped.
#[derive(Clone)]
pub struct Device(pub(crate) Arc<DeviceShared>);

/// vkllm's cache directory: `$VKLLM_CACHE`, else `%LOCALAPPDATA%\vkllm\cache`
/// on Windows, else `$XDG_CACHE_HOME/vkllm` (`~/.cache/vkllm`). Holds the
/// pipeline caches and the device speed profiles (`devices.json`).
pub fn cache_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("VKLLM_CACHE") {
        return Some(PathBuf::from(p));
    }
    if cfg!(windows) {
        return std::env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("vkllm").join("cache"));
    }
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .map(|p| p.join("vkllm"))
}

impl Device {
    /// Creates a logical device with one compute queue, enabling the memory
    /// budget, portability subset and integer dot product features it has, and
    /// loads the on-disk pipeline cache (`$VKLLM_CACHE`, else the user cache dir).
    pub fn new(instance: &Arc<Instance>, info: &DeviceInfo) -> Result<Device> {
        if let Some(why) = &info.unsupported {
            bail!("device {} ({}) can't be used: {why}", info.index, info.name);
        }
        let family = info.compute_queue_family.unwrap();
        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
        let mut exts: Vec<*const c_char> = Vec::new();
        if info.has_memory_budget {
            exts.push(ext::memory_budget::NAME.as_ptr());
        }
        let available = unsafe { instance.raw.enumerate_device_extension_properties(info.physical) }?;
        if available.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::portability_subset::NAME)) {
            exts.push(ash::khr::portability_subset::NAME.as_ptr());
        }
        let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default().shader_integer_dot_product(true);
        if info.int8_dot.0 && info.int8_dot_ext {
            exts.push(ash::khr::shader_integer_dot_product::NAME.as_ptr());
        }
        let mut create = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info).enabled_extension_names(&exts);
        if info.int8_dot.0 {
            create = create.push_next(&mut dot);
        }
        // SAFETY: the physical device belongs to `instance`; pointers reference locals.
        let raw = retry(&format!("device {} ({})", info.index, info.name), || unsafe { instance.raw.create_device(info.physical, &create, None) })
            .with_context(|| format!("vkCreateDevice failed for {}", info.name))?;
        let queue = unsafe { raw.get_device_queue(family, 0) };

        let cache_path = cache_dir().map(|d| d.join(format!("pipelines-{}.bin", info.uuid_string())));
        let initial = cache_path.as_ref().and_then(|p| std::fs::read(p).ok()).filter(|d| cache_header_ok(d, info));
        let cache_info = vk::PipelineCacheCreateInfo::default().initial_data(initial.as_deref().unwrap_or(&[]));
        let pipeline_cache = match unsafe { raw.create_pipeline_cache(&cache_info, None) } {
            Ok(c) => c,
            // A rejected cache blob is not fatal; start empty.
            Err(_) => unsafe { raw.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }?,
        };

        Ok(Device(Arc::new(DeviceShared {
            instance: instance.clone(),
            raw,
            info: info.clone(),
            queue: Mutex::new(queue),
            queue_family: family,
            pipeline_cache,
            cache_path,
            lost: AtomicBool::new(false),
        })))
    }

    /// What was known about the device when it was opened.
    pub fn info(&self) -> &DeviceInfo {
        &self.0.info
    }

    /// Current per-heap budget and usage (live; the `DeviceInfo` copy is a snapshot).
    pub fn heaps(&self) -> Vec<HeapInfo> {
        let inst = &self.0.instance.raw;
        let pd = self.0.info.physical;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem2 = vk::PhysicalDeviceMemoryProperties2::default();
        if self.0.info.has_memory_budget {
            mem2 = mem2.push_next(&mut budget);
        }
        unsafe { inst.get_physical_device_memory_properties2(pd, &mut mem2) };
        let mem = mem2.memory_properties;
        (0..mem.memory_heap_count as usize)
            .map(|h| {
                let heap = mem.memory_heaps[h];
                let (b, u) = if self.0.info.has_memory_budget {
                    (budget.heap_budget[h], budget.heap_usage[h])
                } else {
                    (heap.size, 0)
                };
                HeapInfo {
                    size: heap.size,
                    budget: if b == 0 { heap.size } else { b.min(heap.size) },
                    usage: u,
                    device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                }
            })
            .collect()
    }

    /// True after the GPU was reset under us; the device can't be used again.
    pub fn is_lost(&self) -> bool {
        self.0.lost.load(Ordering::Relaxed)
    }

    /// Waits until the device has finished all submitted work.
    pub fn wait_idle(&self) -> Result<()> {
        unsafe { self.0.raw.device_wait_idle() }?;
        Ok(())
    }

    /// Writes the pipeline cache to disk so the next start skips shader compilation.
    pub fn save_pipeline_cache(&self) {
        self.0.save_cache();
    }
}

/// Checks the standard pipeline-cache header against this device before
/// handing the blob to the driver.
fn cache_header_ok(data: &[u8], info: &DeviceInfo) -> bool {
    if data.len() < 32 {
        return false;
    }
    let u = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
    let vendor_id = match info.vendor {
        crate::Vendor::Amd => 0x1002,
        crate::Vendor::Nvidia => 0x10DE,
        crate::Vendor::Intel => 0x8086,
        crate::Vendor::Other(id) => id,
        _ => u(8),
    };
    u(0) >= 32 && u(4) == 1 && u(8) == vendor_id && u(12) == info.device_id && data[16..32] == info.pipeline_cache_uuid
}

impl DeviceShared {
    pub(crate) fn mark_if_lost(&self, r: vk::Result) {
        if r == vk::Result::ERROR_DEVICE_LOST && !self.lost.swap(true, Ordering::Relaxed) {
            runlog::record!("device {} ({}) was lost: the driver reset it", self.info.index, self.info.name);
        }
    }

    /// Writes the pipeline cache to disk, with the pipelines another device
    /// saved there since this one was opened: two models on one card have a
    /// device each, and neither should have to compile again what the other
    /// did.
    fn save_cache(&self) {
        /// One device at a time reads, merges and replaces a file.
        static SAVING: Mutex<()> = Mutex::new(());
        if self.lost.load(Ordering::Relaxed) {
            return;
        }
        let Some(path) = &self.cache_path else { return };
        let _saving = SAVING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(data) = std::fs::read(path).ok().filter(|d| cache_header_ok(d, &self.info)) {
            let info = vk::PipelineCacheCreateInfo::default().initial_data(&data);
            // SAFETY: both caches belong to this device. The cache merged
            // into is only used by pipeline creation, which the driver
            // synchronizes, and by the thread that holds this device's model.
            unsafe {
                if let Ok(saved) = self.raw.create_pipeline_cache(&info, None) {
                    let _ = self.raw.merge_pipeline_caches(self.pipeline_cache, &[saved]);
                    self.raw.destroy_pipeline_cache(saved, None);
                }
            }
        }
        if let Ok(data) = unsafe { self.raw.get_pipeline_cache_data(self.pipeline_cache) }
            && !data.is_empty()
        {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            // Another vkllm process may be saving too.
            let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
            if std::fs::write(&tmp, &data).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            }
        }
    }
}

impl Drop for DeviceShared {
    fn drop(&mut self) {
        self.save_cache();
        // SAFETY: all objects created from this device hold an Arc to it, so
        // by the time this runs they are all destroyed.
        unsafe {
            if !self.lost.load(Ordering::Relaxed) {
                let _ = self.raw.device_wait_idle();
            }
            self.raw.destroy_pipeline_cache(self.pipeline_cache, None);
            self.raw.destroy_device(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_that_fails_to_start_is_tried_again() {
        // How often the device is tried when each try ends as `errors` say, and
        // works after them.
        let open = |errors: &[vk::Result]| {
            let mut n = 0;
            let r = retry("a test's device", || {
                n += 1;
                errors.get(n - 1).map_or(Ok(()), |&e| Err(e))
            });
            (n, r)
        };
        let (init, lost) = (vk::Result::ERROR_INITIALIZATION_FAILED, vk::Result::ERROR_DEVICE_LOST);
        assert_eq!(open(&[]), (1, Ok(())));
        assert_eq!(open(&[lost]), (2, Ok(())));
        assert_eq!(open(&[init, lost, init]), (4, Ok(())));
        assert_eq!(open(&[lost; 9]), (DEVICE_TRIES, Err(lost)));
        // Trying again doesn't help here.
        let full = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        assert_eq!(open(&[full]), (1, Err(full)));
    }
}
