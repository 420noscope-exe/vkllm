//! Choosing devices from a user-supplied spec.

use anyhow::{Result, bail};
use gpu::DeviceInfo;

/// Resolves a device spec to device indices. A spec is a comma-separated
/// list of indices (`0,2`), UUID prefixes, vendor names (`amd`, `nvidia`,
/// `intel`) or name substrings; `all` means every usable GPU and `cpu`
/// adds CPU Vulkan drivers (lavapipe/llvmpipe), which are excluded otherwise.
pub fn select(devices: &[DeviceInfo], spec: &str) -> Result<Vec<usize>> {
    let spec = spec.trim();
    if spec.is_empty() || spec.eq_ignore_ascii_case("auto") {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let lower = part.to_ascii_lowercase();
        let matches: Vec<&DeviceInfo> = if lower == "all" {
            devices.iter().filter(|d| d.unsupported.is_none() && !d.is_cpu()).collect()
        } else if lower == "cpu" {
            devices.iter().filter(|d| d.unsupported.is_none() && d.is_cpu()).collect()
        } else if let Ok(i) = part.parse::<usize>() {
            devices.iter().filter(|d| d.index == i).collect()
        } else {
            devices
                .iter()
                .filter(|d| {
                    d.vendor.name().eq_ignore_ascii_case(part)
                        || d.name.to_ascii_lowercase().contains(&lower)
                        || (lower.len() >= 4 && d.uuid_string().starts_with(&lower))
                })
                .collect()
        };
        if matches.is_empty() {
            bail!("no Vulkan device matches {part:?} (see `vkllm devices`)");
        }
        for d in matches {
            if let Some(why) = &d.unsupported {
                bail!("device {} ({}) can't be used: {why}", d.index, d.name);
            }
            if !out.contains(&d.index) {
                out.push(d.index);
            }
        }
    }
    Ok(out)
}
