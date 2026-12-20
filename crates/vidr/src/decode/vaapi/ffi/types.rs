//! C ABI types and status constants for `libva.so.2` and `libva-drm.so.2`.

use std::ffi::{c_int, c_void};

/// Opaque VA-API display handle (`VADisplay`).
pub(crate) type VaDisplay = *mut c_void;

/// VA-API status code (`VAStatus`).
pub(crate) type VaStatus = c_int;

/// `VA_STATUS_SUCCESS`.
pub(crate) const VA_STATUS_SUCCESS: VaStatus = 0x0000_0000;
