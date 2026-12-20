//! Linux VA-API DRM render-node discovery and availability probe.

#[cfg(target_os = "linux")]
use std::fs::{self, File};
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;
#[cfg(target_os = "linux")]
use std::path::PathBuf;

use crate::decode::{ChromaFormat, DecodeCodec};
use crate::error::DecodeError;

#[cfg(target_os = "linux")]
use super::ffi::library::{VaLib, va_lib};
#[cfg(target_os = "linux")]
use super::ffi::types::{VA_STATUS_SUCCESS, VaDisplay};

/// RAII guard that calls `vaTerminate` when dropped.
#[cfg(target_os = "linux")]
struct VaDisplayGuard {
    lib: &'static VaLib,
    display: VaDisplay,
    _file: File,
}

#[cfg(target_os = "linux")]
impl Drop for VaDisplayGuard {
    fn drop(&mut self) {
        if !self.display.is_null() {
            // SAFETY: `self.display` was returned by `vaGetDisplayDRM` and
            // initialized by `vaInitialize`. Dropping this guard terminates it
            // exactly once before `_file` closes the DRM fd.
            let _ = unsafe { (self.lib.terminate)(self.display) };
        }
    }
}

/// Information about a probed VA-API DRM render node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaApiDeviceInfo {
    /// Device node path, for example `/dev/dri/renderD128`.
    pub path: String,
    /// VA-API major version reported by `vaInitialize`.
    pub major_version: i32,
    /// VA-API minor version reported by `vaInitialize`.
    pub minor_version: i32,
}

/// Checks whether VA-API is usable on this host and returns the first working
/// DRM render node when available.
///
/// # Errors
///
/// - On non-Linux targets, returns [`DecodeError::Unsupported`].
/// - On Linux, returns [`DecodeError::LibraryMissing`] or
///   [`DecodeError::SymbolMissing`] when `libva.so.2` or `libva-drm.so.2`
///   cannot be loaded.
/// - Returns [`DecodeError::Unsupported`] when no `/dev/dri/renderD*` node can
///   be initialized.
pub fn vaapi_probe() -> Result<VaApiDeviceInfo, DecodeError> {
    #[cfg(not(target_os = "linux"))]
    {
        Err(DecodeError::Unsupported {
            codec: DecodeCodec::H264,
            bit_depth: 8,
            chroma: ChromaFormat::Yuv420,
            reason: "VA-API is only available on Linux".to_string(),
        })
    }

    #[cfg(target_os = "linux")]
    {
        let lib = va_lib()?;
        let mut nodes: Vec<PathBuf> = fs::read_dir("/dev/dri")
            .map_err(|error| DecodeError::Unsupported {
                codec: DecodeCodec::H264,
                bit_depth: 8,
                chroma: ChromaFormat::Yuv420,
                reason: format!("cannot read /dev/dri: {error}"),
            })?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("renderD"))
            })
            .collect();
        nodes.sort();

        if nodes.is_empty() {
            return Err(DecodeError::Unsupported {
                codec: DecodeCodec::H264,
                bit_depth: 8,
                chroma: ChromaFormat::Yuv420,
                reason: "no /dev/dri/renderD* nodes found".to_string(),
            });
        }

        let mut last_reason = String::from("no usable render node");
        for path in nodes {
            let file = match File::open(&path) {
                Ok(file) => file,
                Err(error) => {
                    last_reason = format!("cannot open {}: {error}", path.display());
                    continue;
                }
            };

            let fd = file.as_raw_fd();
            // SAFETY: `fd` is a valid open DRM render-node descriptor owned by `file`.
            let display = unsafe { (lib.get_display_drm)(fd) };
            if display.is_null() {
                last_reason = format!("vaGetDisplayDRM returned null for {}", path.display());
                continue;
            }

            let mut major: i32 = 0;
            let mut minor: i32 = 0;
            // SAFETY: `display` is non-null from `vaGetDisplayDRM`, and `major`/`minor`
            // are valid writable stack pointers.
            let status = unsafe { (lib.initialize)(display, &mut major, &mut minor) };
            if status != VA_STATUS_SUCCESS {
                last_reason = format!(
                    "vaInitialize failed for {} with VAStatus 0x{status:x}",
                    path.display()
                );
                // SAFETY: `vaGetDisplayDRM` returned a non-null display that must be
                // released with `vaTerminate` even when `vaInitialize` fails.
                let _ = unsafe { (lib.terminate)(display) };
                continue;
            }

            let _guard = VaDisplayGuard {
                lib,
                display,
                _file: file,
            };
            return Ok(VaApiDeviceInfo {
                path: path.display().to_string(),
                major_version: major,
                minor_version: minor,
            });
        }

        Err(DecodeError::Unsupported {
            codec: DecodeCodec::H264,
            bit_depth: 8,
            chroma: ChromaFormat::Yuv420,
            reason: last_reason,
        })
    }
}

/// Returns `Ok(())` when VA-API can initialize a DRM render node on this host.
///
/// # Errors
///
/// Returns the error from [`vaapi_probe`].
pub fn vaapi_available() -> Result<(), DecodeError> {
    vaapi_probe().map(|_| ())
}
