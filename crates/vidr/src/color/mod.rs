//! Colour policy: which facts a stream has, whether vidr takes them, and
//! which conversion and tags each frame gets.

mod hdr;
mod policy;

pub use hdr::{
    BT2020_TO_BT709, HdrParams, PQ_PEAK_NITS, ToneMapOperator, bt2020_to_bt709_tensor, hlg_eotf,
    hlg_eotf_tensor, hlg_oetf, hlg_ootf, hlg_ootf_tensor, hlg_system_gamma, pq_eotf_tensor,
    pq_st2084_eotf, pq_st2084_oetf, tone_map, tone_map_scalar,
};
#[cfg(any(feature = "mp4", feature = "mkv"))]
pub use policy::merge_container;
pub use policy::{ColorPlan, HdrPlan, check_sdr, color_plan, hdr_plan};
