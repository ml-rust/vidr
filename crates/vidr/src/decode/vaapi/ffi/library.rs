//! `libva.so.2` and `libva-drm.so.2` loaded at run time via `libloading`.

use std::ffi::c_int;
use std::sync::OnceLock;

use libloading::Library;

use super::types::{VaDisplay, VaStatus};
use crate::error::DecodeError;

/// The core VA-API library file name.
pub(crate) const LIBVA: &str = "libva.so.2";
/// The VA-API DRM backend library file name.
pub(crate) const LIBVA_DRM: &str = "libva-drm.so.2";

/// The VA-API entry points needed for device probing, resolved once per process.
pub(crate) struct VaLib {
    pub(crate) get_display_drm: unsafe extern "C" fn(c_int) -> VaDisplay,
    pub(crate) initialize: unsafe extern "C" fn(VaDisplay, *mut c_int, *mut c_int) -> VaStatus,
    pub(crate) terminate: unsafe extern "C" fn(VaDisplay) -> VaStatus,
    /// Keeps `libva-drm.so.2` mapped while `get_display_drm` may be called.
    _libva_drm: Library,
    /// Keeps `libva.so.2` mapped while `initialize` and `terminate` may be called.
    _libva: Library,
}

/// Returns the process-wide VA-API library table, loading on first call.
///
/// # Errors
///
/// Returns [`DecodeError::LibraryMissing`] if either shared library fails to load,
/// or [`DecodeError::SymbolMissing`] if a required entry point is absent.
pub(crate) fn va_lib() -> Result<&'static VaLib, DecodeError> {
    static VA_LIB: OnceLock<Result<VaLib, DecodeError>> = OnceLock::new();
    VA_LIB.get_or_init(load).as_ref().map_err(Clone::clone)
}

fn load() -> Result<VaLib, DecodeError> {
    // SAFETY: loading `libva.so.2` runs the library's initialisers, which have
    // no caller preconditions on Linux systems with libva installed.
    let libva = unsafe { Library::new(LIBVA) }.map_err(|error| DecodeError::LibraryMissing {
        library: LIBVA,
        reason: error.to_string(),
    })?;
    // SAFETY: loading `libva-drm.so.2` runs the library's initialisers, which
    // have no caller preconditions on Linux systems with libva-drm installed.
    let libva_drm =
        unsafe { Library::new(LIBVA_DRM) }.map_err(|error| DecodeError::LibraryMissing {
            library: LIBVA_DRM,
            reason: error.to_string(),
        })?;

    // SAFETY: `vaGetDisplayDRM` has C signature `VADisplay (int fd)` in `va/va_drm.h`.
    // The symbol stays valid while `_libva_drm` remains loaded for the process lifetime.
    let get_display_drm = *unsafe { libva_drm.get(b"vaGetDisplayDRM") }.map_err(|error| {
        DecodeError::SymbolMissing {
            library: LIBVA_DRM,
            symbol: "vaGetDisplayDRM",
            reason: error.to_string(),
        }
    })?;

    // SAFETY: `vaInitialize` has C signature `VAStatus (VADisplay, int*, int*)` in `va/va.h`.
    // The symbol stays valid while `_libva` remains loaded for the process lifetime.
    let initialize =
        *unsafe { libva.get(b"vaInitialize") }.map_err(|error| DecodeError::SymbolMissing {
            library: LIBVA,
            symbol: "vaInitialize",
            reason: error.to_string(),
        })?;

    // SAFETY: `vaTerminate` has C signature `VAStatus (VADisplay)` in `va/va.h`.
    // The symbol stays valid while `_libva` remains loaded for the process lifetime.
    let terminate =
        *unsafe { libva.get(b"vaTerminate") }.map_err(|error| DecodeError::SymbolMissing {
            library: LIBVA,
            symbol: "vaTerminate",
            reason: error.to_string(),
        })?;

    Ok(VaLib {
        get_display_drm,
        initialize,
        terminate,
        _libva_drm: libva_drm,
        _libva: libva,
    })
}
