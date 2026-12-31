//! Vulkan instance and physical-device discovery.

use std::ffi::{CStr, c_char, c_void};
use std::sync::{Arc, Once};

use anyhow::{Context, Result, bail};
use ash::{ext, vk};

/// Owns the Vulkan loader and instance.
pub struct Instance {
    /// Keeps the Vulkan loader library loaded while the instance exists.
    #[allow(dead_code)]
    pub(crate) entry: ash::Entry,
    pub(crate) raw: ash::Instance,
    pub(crate) api_version: u32,
    debug: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}

/// GPU vendor, from the PCI vendor id (`Mesa` for Mesa's software drivers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vendor {
    Amd,
    Nvidia,
    Intel,
    Apple,
    Arm,
    Qualcomm,
    ImgTec,
    Microsoft,
    Mesa,
    Other(u32),
}

impl Vendor {
    fn from_id(id: u32) -> Self {
        match id {
            0x1002 => Vendor::Amd,
            0x10DE => Vendor::Nvidia,
            0x8086 => Vendor::Intel,
            0x106B => Vendor::Apple,
            0x13B5 => Vendor::Arm,
            0x5143 => Vendor::Qualcomm,
            0x1010 => Vendor::ImgTec,
            0x1414 => Vendor::Microsoft,
            0x10005 => Vendor::Mesa,
            other => Vendor::Other(other),
        }
    }

    /// Display name (`AMD`, `NVIDIA`, ...; unknown ids in hex). `--gpu` matches it
    /// case-insensitively.
    pub fn name(self) -> String {
        match self {
            Vendor::Amd => "AMD".into(),
            Vendor::Nvidia => "NVIDIA".into(),
            Vendor::Intel => "Intel".into(),
            Vendor::Apple => "Apple".into(),
            Vendor::Arm => "ARM".into(),
            Vendor::Qualcomm => "Qualcomm".into(),
            Vendor::ImgTec => "ImgTec".into(),
            Vendor::Microsoft => "Microsoft".into(),
            Vendor::Mesa => "Mesa".into(),
            Vendor::Other(id) => format!("{id:#06x}"),
        }
    }
}

/// Vulkan physical device type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    /// A separate GPU card.
    Discrete,
    /// A GPU sharing system memory (APUs, laptops).
    Integrated,
    /// A virtualised GPU.
    Virtual,
    /// A CPU implementation (lavapipe/llvmpipe); excluded unless asked for.
    Cpu,
    /// Anything else.
    Other,
}

impl DeviceType {
    /// Lower-case name as shown by `vkllm devices`.
    pub fn name(self) -> &'static str {
        match self {
            DeviceType::Discrete => "discrete",
            DeviceType::Integrated => "integrated",
            DeviceType::Virtual => "virtual",
            DeviceType::Cpu => "cpu",
            DeviceType::Other => "other",
        }
    }
}

/// One memory heap of a device.
#[derive(Debug, Clone)]
pub struct HeapInfo {
    /// Heap size in bytes.
    pub size: u64,
    /// Bytes this process may still allocate from the heap
    /// (`VK_EXT_memory_budget`; falls back to the heap size).
    pub budget: u64,
    /// Bytes in use by all processes, per `VK_EXT_memory_budget` (0 without it).
    pub usage: u64,
    /// Whether this is VRAM (device-local).
    pub device_local: bool,
}

impl HeapInfo {
    /// Bytes still allocatable: budget minus usage.
    pub fn available(&self) -> u64 {
        self.budget.saturating_sub(self.usage)
    }
}

/// Everything we need to know about a physical device to list it, pick it,
/// and tune kernels for it.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    /// Position in `vkEnumeratePhysicalDevices` order.
    pub index: usize,
    pub(crate) physical: vk::PhysicalDevice,
    /// Driver-reported device name.
    pub name: String,
    /// Vendor from the PCI id.
    pub vendor: Vendor,
    /// PCI device id.
    pub device_id: u32,
    /// Discrete, integrated, CPU, ...
    pub device_type: DeviceType,
    /// Driver name and version info.
    pub driver: String,
    /// Vulkan version the device supports (major, minor, patch).
    pub api_version: (u32, u32, u32),
    /// Stable identity across reboots and enumeration-order changes.
    pub uuid: [u8; 16],
    /// Memory heaps with budget and usage at enumeration time.
    pub heaps: Vec<HeapInfo>,
    /// Memory types: property flags and heap index.
    pub memory_types: Vec<(vk::MemoryPropertyFlags, u32)>,
    /// Subgroup (wave/warp) width the kernels are tuned for.
    pub subgroup_size: u32,
    /// Packed 4x8-bit integer dot products: (supported, hardware-accelerated).
    pub int8_dot: (bool, bool),
    /// The dot product needs VK_KHR_shader_integer_dot_product (before Vulkan 1.3).
    pub(crate) int8_dot_ext: bool,
    /// Most invocations per workgroup.
    pub max_workgroup_invocations: u32,
    /// Most workgroups per dispatch in each dimension.
    pub max_workgroup_count: [u32; 3],
    /// Workgroup shared memory in bytes.
    pub max_shared_memory: u32,
    /// Largest storage-buffer binding in bytes; weight tensors are chunked to fit.
    pub max_storage_buffer_range: u64,
    /// Largest single allocation in bytes.
    pub max_allocation_size: u64,
    /// Alignment required for storage-buffer binding offsets.
    pub min_storage_offset_alignment: u64,
    /// Granularity for flushing non-coherent mapped memory.
    pub non_coherent_atom_size: u64,
    /// Push-constant bytes available.
    pub max_push_constants: u32,
    /// Queue family used for compute (`None`: the device is unusable).
    pub compute_queue_family: Option<u32>,
    /// Whether `VK_EXT_memory_budget` is available.
    pub has_memory_budget: bool,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period_ns: f32,
    /// Whether the compute queue supports timestamps (needed for profiling,
    /// matrix-vector tuning and speed-aware placement).
    pub timestamps: bool,
    pub(crate) pipeline_cache_uuid: [u8; 16],
    /// Why this device can't be used, if it can't.
    pub unsupported: Option<String>,
}

impl DeviceInfo {
    /// The device UUID as `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` (what `--gpu` UUID prefixes match).
    pub fn uuid_string(&self) -> String {
        let h: String = self.uuid.iter().map(|b| format!("{b:02x}")).collect();
        format!("{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
    }

    /// Total VRAM: the sum of device-local heaps.
    pub fn device_local_total(&self) -> u64 {
        self.heaps.iter().filter(|h| h.device_local).map(|h| h.size).sum()
    }

    /// Free VRAM: what this process may still allocate from device-local heaps.
    pub fn device_local_available(&self) -> u64 {
        self.heaps.iter().filter(|h| h.device_local).map(|h| h.available()).sum()
    }

    /// The device as the log lists it, without its UUID, which would identify
    /// the user's card.
    fn log_line(&self) -> String {
        let gb = |b: u64| b as f64 / 1e9;
        let (major, minor, patch) = self.api_version;
        let int8 = match self.int8_dot {
            (_, true) => "accelerated",
            (true, false) => "emulated",
            _ => "none",
        };
        let unusable = self.unsupported.as_ref().map(|why| format!(", unusable: {why}")).unwrap_or_default();
        format!(
            "device {}: {} ({}, {}), driver {}, Vulkan {major}.{minor}.{patch}, {:.1} GB of VRAM, {:.1} GB available, subgroups of {}, int8 dot product {int8}{unusable}",
            self.index,
            self.name,
            self.vendor.name(),
            self.device_type.name(),
            self.driver,
            gb(self.device_local_total()),
            gb(self.device_local_available()),
            self.subgroup_size,
        )
    }

    /// Whether this is a CPU driver.
    pub fn is_cpu(&self) -> bool {
        self.device_type == DeviceType::Cpu
    }
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the loader passes a valid callback-data pointer for the duration of the call.
    let msg = unsafe { data.as_ref() }
        .and_then(|d| (!d.p_message.is_null()).then(|| unsafe { CStr::from_ptr(d.p_message) }))
        .map(|m| m.to_string_lossy())
        .unwrap_or_default();
    runlog::note!("[vulkan {severity:?}] {msg}");
    vk::FALSE
}

impl Instance {
    /// Loads the Vulkan loader and creates an instance. `validation` enables
    /// the Khronos validation layer (if installed) for debugging.
    pub fn new(validation: bool) -> Result<Arc<Self>> {
        runlog::record!("opening Vulkan");
        // SAFETY: loading the system Vulkan loader; it stays loaded for as long as `entry` lives.
        let entry = unsafe { ash::Entry::load() }.context("could not load the Vulkan loader (libvulkan)")?;
        let loader_version =
            unsafe { entry.try_enumerate_instance_version() }?.unwrap_or(vk::make_api_version(0, 1, 0, 0));
        if loader_version < vk::make_api_version(0, 1, 1, 0) {
            bail!("Vulkan 1.1 or newer is required");
        }
        let api_version = loader_version.min(vk::make_api_version(0, 1, 3, 0));

        let available_layers = unsafe { entry.enumerate_instance_layer_properties() }?;
        let available_exts = unsafe { entry.enumerate_instance_extension_properties(None) }?;
        let has_ext = |name: &CStr| available_exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name));

        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        let mut layers: Vec<*const c_char> = Vec::new();
        let mut exts: Vec<*const c_char> = Vec::new();
        let mut debug = false;
        if validation {
            if available_layers.iter().any(|l| l.layer_name_as_c_str() == Ok(validation_layer)) {
                layers.push(validation_layer.as_ptr());
            } else {
                runlog::note!("warning: VK_LAYER_KHRONOS_validation is not installed");
            }
            if has_ext(ext::debug_utils::NAME) {
                exts.push(ext::debug_utils::NAME.as_ptr());
                debug = true;
            }
        }
        let mut flags = vk::InstanceCreateFlags::empty();
        if has_ext(ash::khr::portability_enumeration::NAME) {
            exts.push(ash::khr::portability_enumeration::NAME.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }

        let app = vk::ApplicationInfo::default()
            .application_name(c"vkllm")
            .engine_name(c"vkllm")
            .api_version(api_version);
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&exts)
            .flags(flags);
        // SAFETY: all pointers in `info` reference locals that outlive the call.
        let raw = unsafe { entry.create_instance(&info, None) }.context("vkCreateInstance failed")?;

        let debug = if debug {
            let loader = ext::debug_utils::Instance::new(&entry, &raw);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback));
            let messenger = unsafe { loader.create_debug_utils_messenger(&info, None) }?;
            Some((loader, messenger))
        } else {
            None
        };

        Ok(Arc::new(Instance { entry, raw, api_version, debug }))
    }

    /// All physical devices, in driver enumeration order. The first call
    /// adds them to the [log](runlog).
    pub fn devices(&self) -> Result<Vec<DeviceInfo>> {
        static LOGGED: Once = Once::new();
        let physicals = unsafe { self.raw.enumerate_physical_devices() }?;
        let all: Vec<DeviceInfo> = physicals.into_iter().enumerate().map(|(i, pd)| self.describe(i, pd)).collect::<Result<_>>()?;
        LOGGED.call_once(|| all.iter().for_each(|d| runlog::record!("{}", d.log_line())));
        Ok(all)
    }

    fn describe(&self, index: usize, pd: vk::PhysicalDevice) -> Result<DeviceInfo> {
        let inst = &self.raw;
        let props = unsafe { inst.get_physical_device_properties(pd) };
        let api = props.api_version.min(self.api_version);
        let exts = unsafe { inst.enumerate_device_extension_properties(pd) }?;
        let has_ext = |name: &CStr| exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name));

        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut maint3 = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let has_driver_props = api >= vk::make_api_version(0, 1, 2, 0) || has_ext(ash::khr::driver_properties::NAME);
        let has_dot = api >= vk::make_api_version(0, 1, 3, 0) || has_ext(ash::khr::shader_integer_dot_product::NAME);
        let mut dot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        {
            let mut props2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup).push_next(&mut maint3).push_next(&mut id);
            if has_driver_props {
                props2 = props2.push_next(&mut driver);
            }
            if has_dot {
                props2 = props2.push_next(&mut dot);
            }
            unsafe { inst.get_physical_device_properties2(pd, &mut props2) };
        }

        // The shader feature, not just the properties, decides whether kernels may use it.
        let dot_feature = has_dot && {
            let mut f = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            unsafe { inst.get_physical_device_features2(pd, &mut f2) };
            f.shader_integer_dot_product != 0
        };
        let int8_dot_ext = api < vk::make_api_version(0, 1, 3, 0);

        let has_budget = has_ext(ext::memory_budget::NAME);
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mem = {
            let mut mem2 = vk::PhysicalDeviceMemoryProperties2::default();
            if has_budget {
                mem2 = mem2.push_next(&mut budget);
            }
            unsafe { inst.get_physical_device_memory_properties2(pd, &mut mem2) };
            mem2.memory_properties
        };
        let heaps = (0..mem.memory_heap_count as usize)
            .map(|h| {
                let heap = mem.memory_heaps[h];
                let (b, u) = if has_budget { (budget.heap_budget[h], budget.heap_usage[h]) } else { (heap.size, 0) };
                HeapInfo {
                    size: heap.size,
                    budget: if b == 0 { heap.size } else { b.min(heap.size) },
                    usage: u,
                    device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                }
            })
            .collect();
        let memory_types = (0..mem.memory_type_count as usize)
            .map(|t| (mem.memory_types[t].property_flags, mem.memory_types[t].heap_index))
            .collect();

        let queues = unsafe { inst.get_physical_device_queue_family_properties(pd) };
        // Prefer a compute-only (async compute) family, else any family with compute.
        let compute_queue_family = queues
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| queues.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)))
            .map(|i| i as u32);
        let timestamps = compute_queue_family
            .is_some_and(|f| queues[f as usize].timestamp_valid_bits > 0 && props.limits.timestamp_period > 0.0);

        let name = props.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let driver_name = if has_driver_props {
            let n = driver.driver_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let i = driver.driver_info_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            if i.is_empty() { n } else { format!("{n} {i}") }
        } else {
            String::new()
        };

        let device_type = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => DeviceType::Discrete,
            vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceType::Integrated,
            vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceType::Virtual,
            vk::PhysicalDeviceType::CPU => DeviceType::Cpu,
            _ => DeviceType::Other,
        };

        let needed_ops = vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC;
        let unsupported = if api < vk::make_api_version(0, 1, 1, 0) {
            Some("needs Vulkan 1.1".to_owned())
        } else if compute_queue_family.is_none() {
            Some("no compute queue".to_owned())
        } else if !subgroup.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
            || !subgroup.supported_operations.contains(needed_ops)
        {
            Some("no subgroup arithmetic in compute shaders".to_owned())
        } else if props.limits.max_compute_work_group_invocations < 256
            || props.limits.max_compute_shared_memory_size < 16384
        {
            Some("compute limits too small".to_owned())
        } else {
            None
        };

        Ok(DeviceInfo {
            index,
            physical: pd,
            name,
            vendor: Vendor::from_id(props.vendor_id),
            device_id: props.device_id,
            device_type,
            driver: driver_name,
            api_version: (vk::api_version_major(api), vk::api_version_minor(api), vk::api_version_patch(api)),
            uuid: id.device_uuid,
            heaps,
            memory_types,
            subgroup_size: subgroup.subgroup_size.max(1),
            int8_dot: (dot_feature, dot_feature && dot.integer_dot_product4x8_bit_packed_signed_accelerated != 0),
            int8_dot_ext,
            max_workgroup_invocations: props.limits.max_compute_work_group_invocations,
            max_workgroup_count: props.limits.max_compute_work_group_count,
            max_shared_memory: props.limits.max_compute_shared_memory_size,
            max_storage_buffer_range: props.limits.max_storage_buffer_range as u64,
            max_allocation_size: if maint3.max_memory_allocation_size > 0 {
                maint3.max_memory_allocation_size
            } else {
                1 << 30
            },
            min_storage_offset_alignment: props.limits.min_storage_buffer_offset_alignment.max(1),
            non_coherent_atom_size: props.limits.non_coherent_atom_size.max(1),
            max_push_constants: props.limits.max_push_constants_size,
            compute_queue_family,
            has_memory_budget: has_budget,
            timestamp_period_ns: props.limits.timestamp_period,
            timestamps,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
            unsupported,
        })
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: every child object holds an Arc<Instance>, so none are left.
        unsafe {
            if let Some((loader, messenger)) = self.debug.take() {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.raw.destroy_instance(None);
        }
    }
}
