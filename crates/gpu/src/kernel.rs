//! Compute kernels: shader module + pipeline + layouts.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use ash::vk;

use crate::device::{Device, DeviceShared};

/// How a kernel uses one of its storage-buffer bindings. Used to place
/// barriers only where a later dispatch depends on an earlier one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Only read.
    Read,
    /// Only written.
    Write,
    /// Read and written.
    ReadWrite,
}

impl Access {
    /// Whether the binding is written.
    pub fn writes(self) -> bool {
        self != Access::Read
    }
}

/// What [`Device::create_kernel`] needs to build a compute pipeline.
pub struct KernelDesc<'a> {
    /// Name for errors and profiles.
    pub name: &'a str,
    /// SPIR-V words with a `main` compute entry point.
    pub spirv: &'a [u32],
    /// Binding `i` of set 0 is a storage buffer used as `bindings[i]`.
    pub bindings: &'a [Access],
    /// Size of the push-constant block.
    pub push_constant_bytes: u32,
}

/// A compute pipeline with its layouts; destroyed on drop.
pub struct Kernel {
    dev: Arc<DeviceShared>,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) access: Vec<Access>,
    pub(crate) push_bytes: u32,
    /// Name for errors and profiles.
    pub name: String,
}

impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: recorders wait for their work before kernels can be dropped.
        unsafe {
            self.dev.raw.destroy_pipeline(self.pipeline, None);
            self.dev.raw.destroy_pipeline_layout(self.layout, None);
            self.dev.raw.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

impl Device {
    /// Builds a compute pipeline (through the device's pipeline cache).
    pub fn create_kernel(&self, desc: &KernelDesc) -> Result<Kernel> {
        let dev = &self.0;
        let raw = &dev.raw;
        ensure!(desc.push_constant_bytes <= dev.info.max_push_constants, "{}: push constants too large", desc.name);
        ensure!(desc.bindings.len() <= crate::command::MAX_BINDINGS, "{}: too many bindings", desc.name);

        let bindings: Vec<_> = (0..desc.bindings.len() as u32)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout =
            unsafe { raw.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }?;

        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(desc.push_constant_bytes)];
        let set_layouts = [set_layout];
        let mut layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        if desc.push_constant_bytes > 0 {
            layout_info = layout_info.push_constant_ranges(&ranges);
        }
        let layout = match unsafe { raw.create_pipeline_layout(&layout_info, None) } {
            Ok(l) => l,
            Err(e) => {
                unsafe { raw.destroy_descriptor_set_layout(set_layout, None) };
                return Err(e).context("vkCreatePipelineLayout");
            }
        };

        let module = match unsafe { raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(desc.spirv), None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    raw.destroy_pipeline_layout(layout, None);
                    raw.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(e).with_context(|| format!("creating shader module {}", desc.name));
            }
        };
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let result = unsafe { raw.create_compute_pipelines(dev.pipeline_cache, &info, None) };
        unsafe { raw.destroy_shader_module(module, None) };
        let pipeline = match result {
            Ok(p) => p[0],
            Err((_, e)) => {
                unsafe {
                    raw.destroy_pipeline_layout(layout, None);
                    raw.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(e).with_context(|| format!("creating compute pipeline {}", desc.name));
            }
        };

        Ok(Kernel {
            dev: dev.clone(),
            pipeline,
            layout,
            set_layout,
            access: desc.bindings.to_vec(),
            push_bytes: desc.push_constant_bytes,
            name: desc.name.to_owned(),
        })
    }
}
