//! Windows Media Foundation availability probe.

use crate::decode::{ChromaFormat, DecodeCodec};
use crate::error::DecodeError;

/// Checks whether Windows Media Foundation (`mfplat.dll`) is available on this host.
///
/// # Errors
///
/// Returns [`DecodeError::Unsupported`] on non-Windows targets or when
/// `mfplat.dll` is not found in the system directory.
pub fn mediafoundation_available() -> Result<(), DecodeError> {
    #[cfg(target_os = "windows")]
    {
        let system_root = std::env::var_os("SystemRoot")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
        let mfplat = system_root.join("System32").join("mfplat.dll");
        if mfplat.exists() {
            Ok(())
        } else {
            Err(DecodeError::Unsupported {
                codec: DecodeCodec::H264,
                bit_depth: 8,
                chroma: ChromaFormat::Yuv420,
                reason: format!("Media Foundation library not found at {}", mfplat.display()),
            })
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        Err(DecodeError::Unsupported {
            codec: DecodeCodec::H264,
            bit_depth: 8,
            chroma: ChromaFormat::Yuv420,
            reason: "Media Foundation is only available on Windows".to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn non_windows_returns_unsupported() {
        let err = mediafoundation_available();
        assert!(matches!(err, Err(DecodeError::Unsupported { .. })));
    }
}
