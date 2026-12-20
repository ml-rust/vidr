//! Linux VA-API dynamic library loader and DRM render-node capability probe.

#[cfg(target_os = "linux")]
pub(crate) mod ffi;
mod probe;

pub use probe::{VaApiDeviceInfo, vaapi_available, vaapi_probe};
