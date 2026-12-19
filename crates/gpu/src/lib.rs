//! Vulkan compute layer.
//!
//! Every Vulkan object is owned by a Rust value whose `Drop` destroys it, and
//! every such value holds an `Arc` to the device it came from, so a device can
//! never be destroyed while something still uses it and nothing outlives its
//! owner. Dropping a model therefore returns all of its VRAM.
//!
//! Only compute is used: no surfaces, swapchains or graphics pipelines, so any
//! Vulkan 1.1+ driver works (AMD, NVIDIA, Intel, and CPU drivers like lavapipe).

mod command;
mod device;
mod instance;
mod kernel;
mod memory;
pub mod trace;

pub use ash::vk;
pub use command::Recorder;
pub use device::{Device, cache_dir};
pub use instance::{DeviceInfo, DeviceType, HeapInfo, Instance, Vendor};
pub use kernel::{Access, Kernel, KernelDesc};
pub use memory::{Buffer, BufferSlice, MemoryKind};
