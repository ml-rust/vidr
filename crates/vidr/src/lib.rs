//! Video for Rust. This release holds the exact frame timing model, frame
//! geometry, output checks, and, behind the `h264`, `hevc`, `av1`, and `vp9`
//! features, the bitstream filters between container samples and hardware
//! codecs. Behind `nvdec`, `decode::nvdec::NvdecDecoder` decodes H.264,
//! HEVC, AV1, and VP9 on NVDEC into numr CUDA tensors. Behind `nvenc`,
//! `encode::nvenc::NvencEncoder` encodes numr CUDA tensors to H.264, HEVC, and
//! AV1 samples on NVENC. Behind `frame`, `frame::to_rgb` and `frame::from_rgb`
//! convert between NV12 or P010 planes and float RGB. Behind `decode`, `color`
//! holds the colour policy. Behind `mp4` and `mkv`, `media::Input` opens a file
//! through containr and reads its track facts, and `media::OutputMux` writes an
//! encoded video with every other stream copied. Behind `pipeline`,
//! `pipeline::run` pumps a whole video through decode, transform, and encode on
//! three threads. `pipeline::PumpControl` is in every build. `route::FrameRoute`
//! states how a codec backend moves frames, and the pump counts each host copy
//! from it. Behind `dav1d`, `decode::dav1d::Dav1dDecoder` decodes AV1 on the CPU.
//! Behind `openh264` or `openh264-cisco`, `decode::openh264::Openh264Decoder`
//! decodes H.264 Baseline on the CPU, and `encode::openh264::Openh264Encoder`
//! encodes it. Behind `vulkan-video`, `vulkan::VulkanDecoder` decodes H.264, HEVC, VP9, and AV1
//! on Vulkan Video into numr WebGPU tensors, and `vulkan::VulkanEncoder` encodes those tensors to
//! H.264, HEVC, and AV1 samples. Other software codecs, other hardware codecs, and the filter
//! graph are roadmap items.

#[cfg(any(feature = "h264", feature = "hevc", feature = "av1", feature = "vp9"))]
pub mod bitstream;
pub mod check;
#[cfg(feature = "decode")]
pub mod color;
#[cfg(feature = "decode")]
pub mod decode;
#[cfg(feature = "encode")]
pub mod encode;
pub mod error;
#[cfg(feature = "frame")]
pub mod frame;
pub mod geometry;
#[cfg(any(feature = "mp4", feature = "mkv"))]
pub mod media;
pub mod pipeline;
pub mod route;
pub mod time;
#[cfg(feature = "vulkan-video")]
pub mod vulkan;

pub use check::{
    CheckError, DURATION_TOLERANCE, Deviation, Side, StreamFacts, TrackClass, TrackFacts,
    TrackPacketCount, check_output, check_tracks,
};
#[cfg(feature = "decode")]
pub use color::{
    BT2020_TO_BT709, HdrParams, HdrPlan, PQ_PEAK_NITS, ToneMapOperator, bt2020_to_bt709_tensor,
    hdr_plan, hlg_eotf, hlg_eotf_tensor, hlg_oetf, hlg_ootf, hlg_ootf_tensor, hlg_system_gamma,
    pq_eotf_tensor, pq_st2084_eotf, pq_st2084_oetf, tone_map, tone_map_scalar,
};
#[cfg(feature = "decode")]
pub use decode::{HwBackendInfo, HwDecodeBackend, best_hw_backend, probe_hw_backends};
#[cfg(any(feature = "h264", feature = "hevc", feature = "av1", feature = "vp9"))]
pub use error::BitstreamError;
#[cfg(feature = "encode")]
pub use error::EncodeError;
#[cfg(feature = "frame")]
pub use error::FrameError;
#[cfg(any(feature = "mp4", feature = "mkv"))]
pub use error::MediaError;
#[cfg(feature = "decode")]
pub use error::{ColorError, DecodeError};
pub use error::{EditListError, Error, GeometryError, Operation, TimeError, TimingError};
#[cfg(feature = "pipeline")]
pub use error::{PipelineError, PumpStage};
pub use geometry::{Dimensions, Geometry, Rotation, SampleAspectRatio};
pub use route::FrameRoute;
pub use time::{
    DurationHints, EditEntry, EditTimeline, FrameTiming, LastDurationSource, OrderViolation,
    Rational, Rounding, StartOffset, TrackTiming, presentation_order_violations, rescale,
};
