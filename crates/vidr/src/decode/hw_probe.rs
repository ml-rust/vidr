//! Cross-OS hardware decode backend capability probing.

use crate::route::FrameRoute;

/// Video decode backend candidates across Linux, macOS, and Windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HwDecodeBackend {
    /// NVIDIA NVDEC via `libnvcuvid`.
    Nvdec,
    /// Cross-vendor Vulkan Video decode.
    VulkanVideo,
    /// Linux VA-API over DRM render nodes.
    VaApi,
    /// Apple VideoToolbox on macOS.
    VideoToolbox,
    /// Windows Media Foundation.
    MediaFoundation,
    /// Software CPU fallback.
    Cpu,
}

/// Availability and memory-route report for one decode backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HwBackendInfo {
    /// Backend identifier.
    pub backend: HwDecodeBackend,
    /// How decoded frames move between host and device memory.
    pub route: FrameRoute,
    /// Whether this backend can be used on the current host and build.
    pub available: bool,
    /// Human-readable status or reason why the backend is unavailable.
    pub reason: String,
}

fn probe_nvdec() -> HwBackendInfo {
    #[cfg(feature = "nvdec")]
    {
        match crate::decode::nvdec::ffi::library::cuvid() {
            Ok(_) => HwBackendInfo {
                backend: HwDecodeBackend::Nvdec,
                route: FrameRoute::Device,
                available: true,
                reason: "libnvcuvid loaded".to_string(),
            },
            Err(error) => HwBackendInfo {
                backend: HwDecodeBackend::Nvdec,
                route: FrameRoute::Device,
                available: false,
                reason: error.to_string(),
            },
        }
    }
    #[cfg(not(feature = "nvdec"))]
    {
        HwBackendInfo {
            backend: HwDecodeBackend::Nvdec,
            route: FrameRoute::Device,
            available: false,
            reason: "feature \"nvdec\" is not enabled".to_string(),
        }
    }
}

fn probe_vulkan_video() -> HwBackendInfo {
    #[cfg(feature = "vulkan-video")]
    {
        HwBackendInfo {
            backend: HwDecodeBackend::VulkanVideo,
            route: FrameRoute::Device,
            available: false,
            reason: "Vulkan Video availability requires opening a Vulkan device".to_string(),
        }
    }
    #[cfg(not(feature = "vulkan-video"))]
    {
        HwBackendInfo {
            backend: HwDecodeBackend::VulkanVideo,
            route: FrameRoute::Device,
            available: false,
            reason: "feature \"vulkan-video\" is not enabled".to_string(),
        }
    }
}

fn probe_vaapi() -> HwBackendInfo {
    #[cfg(feature = "vaapi")]
    {
        match crate::decode::vaapi::vaapi_probe() {
            Ok(info) => HwBackendInfo {
                backend: HwDecodeBackend::VaApi,
                route: FrameRoute::Device,
                available: true,
                reason: format!(
                    "VA-API {}.{} ready on {}",
                    info.major_version, info.minor_version, info.path
                ),
            },
            Err(error) => HwBackendInfo {
                backend: HwDecodeBackend::VaApi,
                route: FrameRoute::Device,
                available: false,
                reason: error.to_string(),
            },
        }
    }
    #[cfg(not(feature = "vaapi"))]
    {
        HwBackendInfo {
            backend: HwDecodeBackend::VaApi,
            route: FrameRoute::Device,
            available: false,
            reason: "feature \"vaapi\" is not enabled".to_string(),
        }
    }
}

fn probe_videotoolbox() -> HwBackendInfo {
    #[cfg(feature = "videotoolbox")]
    {
        match crate::decode::videotoolbox::videotoolbox_available() {
            Ok(()) => HwBackendInfo {
                backend: HwDecodeBackend::VideoToolbox,
                route: FrameRoute::Device,
                available: true,
                reason: "VideoToolbox framework available".to_string(),
            },
            Err(error) => HwBackendInfo {
                backend: HwDecodeBackend::VideoToolbox,
                route: FrameRoute::Device,
                available: false,
                reason: error.to_string(),
            },
        }
    }
    #[cfg(not(feature = "videotoolbox"))]
    {
        HwBackendInfo {
            backend: HwDecodeBackend::VideoToolbox,
            route: FrameRoute::Device,
            available: false,
            reason: "feature \"videotoolbox\" is not enabled".to_string(),
        }
    }
}

fn probe_mediafoundation() -> HwBackendInfo {
    #[cfg(feature = "mediafoundation")]
    {
        match crate::decode::mediafoundation::mediafoundation_available() {
            Ok(()) => HwBackendInfo {
                backend: HwDecodeBackend::MediaFoundation,
                route: FrameRoute::Device,
                available: true,
                reason: "Media Foundation (mfplat.dll) available".to_string(),
            },
            Err(error) => HwBackendInfo {
                backend: HwDecodeBackend::MediaFoundation,
                route: FrameRoute::Device,
                available: false,
                reason: error.to_string(),
            },
        }
    }
    #[cfg(not(feature = "mediafoundation"))]
    {
        HwBackendInfo {
            backend: HwDecodeBackend::MediaFoundation,
            route: FrameRoute::Device,
            available: false,
            reason: "feature \"mediafoundation\" is not enabled".to_string(),
        }
    }
}

fn cpu_info() -> HwBackendInfo {
    HwBackendInfo {
        backend: HwDecodeBackend::Cpu,
        route: FrameRoute::HostOnly,
        available: true,
        reason: "software fallback always available".to_string(),
    }
}

/// Probes all known decode backends in preference order, ending with CPU.
pub fn probe_hw_backends() -> Vec<HwBackendInfo> {
    vec![
        probe_nvdec(),
        probe_vulkan_video(),
        probe_vaapi(),
        probe_videotoolbox(),
        probe_mediafoundation(),
        cpu_info(),
    ]
}

/// Returns the highest-priority available decode backend, falling back to CPU.
pub fn best_hw_backend() -> HwBackendInfo {
    probe_hw_backends()
        .into_iter()
        .find(|info| info.available)
        .unwrap_or_else(cpu_info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_includes_all_backends_and_cpu_is_available() {
        let backends = probe_hw_backends();
        assert_eq!(backends.len(), 6);
        assert_eq!(
            backends.last().map(|b| b.backend),
            Some(HwDecodeBackend::Cpu)
        );
        assert_eq!(backends.last().map(|b| b.available), Some(true));
        assert_eq!(backends.last().map(|b| b.route), Some(FrameRoute::HostOnly));
    }

    #[test]
    fn best_backend_is_always_available() {
        let best = best_hw_backend();
        assert!(best.available);
    }
}
