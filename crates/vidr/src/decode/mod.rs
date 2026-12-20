//! Video decoding into numr tensors.
//!
//! [`Decoder`] is the interface every backend implements. Each backend is a
//! Cargo feature:
//!
//! | Backend | Feature | Type |
//! | --- | --- | --- |
//! | NVDEC | `nvdec` | `nvdec::NvdecDecoder` |
//! | dav1d, AV1 on the CPU | `dav1d` | `dav1d::Dav1dDecoder` |
//! | OpenH264, H.264 Baseline on the CPU | `openh264`, `openh264-cisco` | `openh264::Openh264Decoder` |
//! | rusty_vp9, VP9 on the CPU | `cpu-vp9` | `rusty_vp9::RustyVp9Decoder` |
//! | This crate's own HEVC core, Main and Main 10 on the CPU | `cpu-hevc` | `hevc::HevcDecoder` |
//! | Vulkan Video, H.264, HEVC, VP9, and AV1 on numr's WebGPU device | `vulkan-video` | `crate::vulkan::VulkanDecoder` |
//!
//! Frames come out as [`DecodedFrame`]: NV12 or P010 planes on the decoder's
//! device, as samples or packed words, ready for numr's `ColorOps::yuv_to_rgb`.
//!
//! No decoder applies a container crop. [`Cropped`] wraps any decoder and
//! applies a [`CropRect`] to each frame on the frame's device.

mod codec;
mod color;
mod crop;
pub(crate) mod frame;
mod hw_probe;
mod traits;

#[cfg(any(feature = "dav1d", feature = "vulkan-video"))]
pub(crate) mod av1_frame;
#[cfg(feature = "cpu-hevc")]
pub(crate) mod cpu;
#[cfg(feature = "dav1d")]
pub mod dav1d;
#[cfg(feature = "cpu-hevc")]
pub mod hevc;
#[cfg(any(feature = "cpu-hevc", feature = "vulkan-video"))]
pub(crate) mod hevc_order;
#[cfg(feature = "mediafoundation")]
pub mod mediafoundation;
#[cfg(feature = "nvdec")]
pub mod nvdec;
#[cfg(any(feature = "openh264", feature = "openh264-cisco"))]
pub mod openh264;
#[cfg(feature = "cpu-vp9")]
pub mod rusty_vp9;
#[cfg(feature = "vaapi")]
pub mod vaapi;
#[cfg(feature = "videotoolbox")]
pub mod videotoolbox;
#[cfg(any(feature = "cpu-vp9", feature = "vulkan-video"))]
pub(crate) mod vp9_frame;

pub use codec::{ChromaFormat, DecodeCodec, PixelFormat};
#[cfg(any(feature = "openh264", feature = "openh264-cisco"))]
pub(crate) use color::unspecified_color;
#[cfg(any(feature = "nvdec", feature = "cpu-vp9", feature = "vulkan-video"))]
pub(crate) use color::vp9_matrix;
#[cfg(any(
    feature = "openh264",
    feature = "openh264-cisco",
    feature = "cpu-hevc",
    feature = "vulkan-video"
))]
pub(crate) use color::vui_color;
pub use color::{
    ChromaLocation, ColorFacts, ColorPrimaries, ColorTransfer, MATRIX_BT470BG, MATRIX_BT709,
    MATRIX_BT2020_CL, MATRIX_BT2020_NCL, MATRIX_FCC, MATRIX_SMPTE170M, MATRIX_SMPTE240M,
    MATRIX_UNSPECIFIED, PRIMARIES_BT709, PRIMARIES_BT2020, PRIMARIES_UNSPECIFIED, TRANSFER_BT709,
    TRANSFER_HLG, TRANSFER_PQ, TRANSFER_UNSPECIFIED,
};
pub use crop::{CropRect, Cropped};
pub use frame::{DecodedFrame, PlaneForm};
pub use hw_probe::{HwBackendInfo, HwDecodeBackend, best_hw_backend, probe_hw_backends};
pub use traits::Decoder;
