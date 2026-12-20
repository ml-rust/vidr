//! macOS VideoToolbox availability probe.

use crate::decode::{ChromaFormat, DecodeCodec};
use crate::error::DecodeError;

/// Checks whether Apple VideoToolbox hardware decode is available on this host.
///
/// # Errors
///
/// Returns [`DecodeError::Unsupported`] on non-macOS targets or when the
/// VideoToolbox framework is not present.
pub fn videotoolbox_available() -> Result<(), DecodeError> {
    #[cfg(target_os = "macos")]
    {
        const FRAMEWORK: &str = "/System/Library/Frameworks/VideoToolbox.framework/VideoToolbox";
        if std::path::Path::new(FRAMEWORK).exists() {
            Ok(())
        } else {
            Err(DecodeError::Unsupported {
                codec: DecodeCodec::H264,
                bit_depth: 8,
                chroma: ChromaFormat::Yuv420,
                reason: format!("VideoToolbox framework not found at {FRAMEWORK}"),
            })
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        Err(DecodeError::Unsupported {
            codec: DecodeCodec::H264,
            bit_depth: 8,
            chroma: ChromaFormat::Yuv420,
            reason: "VideoToolbox is only available on macOS".to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn non_macos_returns_unsupported() {
        let err = videotoolbox_available();
        assert!(matches!(err, Err(DecodeError::Unsupported { .. })));
    }
}
