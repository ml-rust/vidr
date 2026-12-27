//! HDR10 transfer functions (SMPTE ST 2084 PQ, ARIB STD-B67 HLG), BT.2020 to
//! BT.709 gamut conversion, and tone mapping.
//!
//! Scalar functions are pure Rust and operate on single `f32` values. Tensor
//! functions run on any [`numr::runtime::Runtime`] through numr's ops traits,
//! keeping GPU tensors on the device with zero host copies.

use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{
    BinaryOps, CompareOps, ConditionalOps, ConvLayout, MatmulOps, ScalarOps, UnaryOps, UtilityOps,
};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

// SMPTE ST 2084 (PQ) constants.
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = (2523.0 / 4096.0) * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = (2413.0 / 4096.0) * 32.0;
const PQ_C3: f64 = (2392.0 / 4096.0) * 32.0;

/// Luminance in cd/m² of a linear value of `1.0` from [`pq_st2084_eotf`].
pub const PQ_PEAK_NITS: f32 = 10_000.0;

// ARIB STD-B67 (HLG) constants.
const HLG_A: f64 = 0.178_832_77;
const HLG_B: f64 = 1.0 - 4.0 * HLG_A;
// 0.5 - a * ln(4 * a)
const HLG_C: f64 = 0.559_910_73;

// Uncharted 2 (Hable) filmic curve constants.
const HABLE_A: f64 = 0.15;
const HABLE_B: f64 = 0.50;
const HABLE_C: f64 = 0.10;
const HABLE_D: f64 = 0.20;
const HABLE_E: f64 = 0.02;
const HABLE_F: f64 = 0.30;
const HABLE_W: f64 = 11.2;

// Upper bound for clamping non-negative HDR values in tensor ops (safe against quadratic overflow in ACES/Hable).
const HDR_CLAMP_MAX: f64 = 1.0e6;

/// Linear RGB gamut conversion matrix from ITU-R BT.2020 to ITU-R BT.709 (D65).
///
/// Each row sums to `1.0`, so neutral white `[1.0, 1.0, 1.0]` is preserved.
pub const BT2020_TO_BT709: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_9],
    [-0.124_550_5, 1.132_899_9, -0.008_349_4],
    [-0.018_150_8, -0.100_578_9, 1.118_729_7],
];

/// Tone-mapping operator used to compress HDR linear luminance into SDR `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ToneMapOperator {
    /// Simple Reinhard curve: `x / (1 + x)`.
    Reinhard,
    /// Narkowicz ACES filmic approximation.
    Aces,
    /// Hable (Uncharted 2) filmic curve normalized to white point `11.2`.
    Hable,
}

/// Parameters controlling HDR-to-SDR tone mapping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrParams {
    /// Luminance in cd/m² (nits) of a linear value of `1.0`: the display peak for
    /// HLG, and [`PQ_PEAK_NITS`] for PQ whatever the content's own peak is.
    pub peak_nits: f32,
    /// Target SDR display peak luminance in cd/m² (nits).
    pub target_nits: f32,
    /// Linear exposure multiplier applied before the tone-mapping curve.
    pub exposure: f32,
}

impl Default for HdrParams {
    fn default() -> Self {
        Self {
            peak_nits: 1000.0,
            target_nits: 100.0,
            exposure: 1.0,
        }
    }
}

/// SMPTE ST 2084 (PQ) electro-optical transfer function.
///
/// Maps a normalized non-linear PQ signal in `[0, 1]` to normalized display
/// luminance in `[0, 1]` (where `1.0` represents `10_000 cd/m²`).
pub fn pq_st2084_eotf(e: f32) -> f32 {
    let e = f64::from(e).clamp(0.0, 1.0);
    let p = e.powf(1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = PQ_C2 - PQ_C3 * p;
    (num / den).max(0.0).powf(1.0 / PQ_M1) as f32
}

/// SMPTE ST 2084 (PQ) opto-electronic transfer function (inverse of [`pq_st2084_eotf`]).
///
/// Maps normalized display luminance in `[0, 1]` (where `1.0` represents
/// `10_000 cd/m²`) to a non-linear PQ signal in `[0, 1]`.
pub fn pq_st2084_oetf(l: f32) -> f32 {
    let l = f64::from(l).clamp(0.0, 1.0);
    let p = l.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p)).powf(PQ_M2) as f32
}

/// ARIB STD-B67 (HLG) opto-electronic transfer function.
///
/// Maps scene-linear light in `[0, 1]` to a non-linear HLG signal in `[0, 1]`.
pub fn hlg_oetf(l: f32) -> f32 {
    let l = f64::from(l).clamp(0.0, 1.0);
    let v = if l <= 1.0 / 12.0 {
        (3.0 * l).sqrt()
    } else {
        HLG_A * (12.0 * l - HLG_B).ln() + HLG_C
    };
    v as f32
}

/// ARIB STD-B67 (HLG) inverse opto-electronic transfer function.
///
/// Maps a non-linear HLG signal in `[0, 1]` back to scene-linear light in `[0, 1]`.
pub fn hlg_eotf(e: f32) -> f32 {
    let e = f64::from(e).clamp(0.0, 1.0);
    let v = if e <= 0.5 {
        (e * e) / 3.0
    } else {
        (((e - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
    };
    v as f32
}

fn hable_curve(x: f64) -> f64 {
    let num = x * (HABLE_A * x + HABLE_C * HABLE_B) + HABLE_D * HABLE_E;
    let den = x * (HABLE_A * x + HABLE_B) + HABLE_D * HABLE_F;
    num / den - HABLE_E / HABLE_F
}

fn hdr_scale(params: HdrParams) -> f64 {
    f64::from(params.exposure) * f64::from(params.peak_nits)
        / f64::from(params.target_nits.max(1.0))
}

/// Applies `op` to a single linear HDR value `x`, returning a value in `[0, 1]`.
pub fn tone_map_scalar(x: f32, op: ToneMapOperator, params: HdrParams) -> f32 {
    let s = (f64::from(x).max(0.0) * hdr_scale(params)).max(0.0);
    let mapped = match op {
        ToneMapOperator::Reinhard => s / (1.0 + s),
        ToneMapOperator::Aces => {
            let num = s * (2.51 * s + 0.03);
            let den = s * (2.43 * s + 0.59) + 0.14;
            num / den
        }
        ToneMapOperator::Hable => hable_curve(s) / hable_curve(HABLE_W),
    };
    mapped.clamp(0.0, 1.0) as f32
}

/// Applies the SMPTE ST 2084 (PQ) EOTF element-wise on `input` without host copies.
///
/// # Errors
///
/// Returns any numr backend error from the underlying tensor operations.
pub fn pq_eotf_tensor<R, C>(client: &C, input: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: BinaryOps<R> + ScalarOps<R> + UtilityOps<R>,
{
    let e = client.clamp(input, 0.0, 1.0)?;
    let p = client.pow_scalar(&e, 1.0 / PQ_M2)?;
    let shifted = client.sub_scalar(&p, PQ_C1)?;
    let num = client.clamp(&shifted, 0.0, 1.0)?;
    let den = client.fused_mul_add_scalar(&p, -PQ_C3, PQ_C2)?;
    let ratio = client.div(&num, &den)?;
    let clamped = client.clamp(&ratio, 0.0, 1.0)?;
    client.pow_scalar(&clamped, 1.0 / PQ_M1)
}

/// Applies the ARIB STD-B67 (HLG) inverse OETF element-wise on `input` without host copies.
///
/// # Errors
///
/// Returns any numr backend error from the underlying tensor operations.
pub fn hlg_eotf_tensor<R, C>(client: &C, input: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: UnaryOps<R> + ScalarOps<R> + CompareOps<R> + ConditionalOps<R> + UtilityOps<R>,
{
    let e = client.clamp(input, 0.0, 1.0)?;
    let sq = client.square(&e)?;
    let low = client.div_scalar(&sq, 3.0)?;
    let exp_arg = client.fused_mul_add_scalar(&e, 1.0 / HLG_A, -HLG_C / HLG_A)?;
    let exp_val = client.exp(&exp_arg)?;
    let high = client.fused_mul_add_scalar(&exp_val, 1.0 / 12.0, HLG_B / 12.0)?;
    let half = client.fill(e.shape(), 0.5, e.dtype())?;
    let mask = client.le(&e, &half)?;
    client.where_cond(&mask, &low, &high)
}

/// Converts linear BT.2020 RGB to linear BT.709 RGB on the device without host copies
/// of the image tensor.
///
/// Expects an `F32` tensor in `layout` (`[1, 3, H, W]` for `Nchw` or
/// `[1, H, W, 3]` for `Nhwc`).
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] if `input` is not `F32`, [`Error::InvalidArgument`]
/// if the shape does not match `layout`, or any numr backend error.
pub fn bt2020_to_bt709_tensor<R, C>(
    client: &C,
    input: &Tensor<R>,
    layout: ConvLayout,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: MatmulOps<R>,
{
    if input.dtype() != DType::F32 {
        return Err(Error::UnsupportedDType {
            dtype: input.dtype(),
            op: "bt2020_to_bt709_tensor",
        });
    }
    match (layout, input.shape()) {
        (ConvLayout::Nhwc, &[batch, height, width, 3]) => {
            let m_t: [f32; 9] = [
                BT2020_TO_BT709[0][0],
                BT2020_TO_BT709[1][0],
                BT2020_TO_BT709[2][0],
                BT2020_TO_BT709[0][1],
                BT2020_TO_BT709[1][1],
                BT2020_TO_BT709[2][1],
                BT2020_TO_BT709[0][2],
                BT2020_TO_BT709[1][2],
                BT2020_TO_BT709[2][2],
            ];
            let mat = Tensor::<R>::from_slice(&m_t, &[3, 3], input.device())?;
            let pixels = input.contiguous()?.reshape(&[batch * height * width, 3])?;
            let mapped = client.matmul(&pixels, &mat)?;
            mapped.reshape(&[batch, height, width, 3])
        }
        (ConvLayout::Nchw, &[1, 3, height, width]) => {
            let m: [f32; 9] = [
                BT2020_TO_BT709[0][0],
                BT2020_TO_BT709[0][1],
                BT2020_TO_BT709[0][2],
                BT2020_TO_BT709[1][0],
                BT2020_TO_BT709[1][1],
                BT2020_TO_BT709[1][2],
                BT2020_TO_BT709[2][0],
                BT2020_TO_BT709[2][1],
                BT2020_TO_BT709[2][2],
            ];
            let mat = Tensor::<R>::from_slice(&m, &[3, 3], input.device())?;
            let pixels = input.contiguous()?.reshape(&[3, height * width])?;
            let mapped = client.matmul(&mat, &pixels)?;
            mapped.reshape(&[1, 3, height, width])
        }
        (_, shape) => Err(Error::InvalidArgument {
            arg: "input",
            reason: format!("expected {layout:?} RGB tensor with 3 channels, got {shape:?}"),
        }),
    }
}

/// Applies `op` with `params` element-wise to a linear HDR tensor, returning
/// values clamped to `[0, 1]` without host copies.
///
/// # Errors
///
/// Returns any numr backend error from the underlying tensor operations.
pub fn tone_map<R, C>(
    client: &C,
    input: &Tensor<R>,
    op: ToneMapOperator,
    params: HdrParams,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: BinaryOps<R> + ScalarOps<R> + UtilityOps<R>,
{
    let non_neg = client.clamp(input, 0.0, HDR_CLAMP_MAX)?;
    let s = client.mul_scalar(&non_neg, hdr_scale(params))?;
    let mapped = match op {
        ToneMapOperator::Reinhard => {
            let den = client.add_scalar(&s, 1.0)?;
            client.div(&s, &den)?
        }
        ToneMapOperator::Aces => {
            let num_inner = client.fused_mul_add_scalar(&s, 2.51, 0.03)?;
            let num = client.mul(&s, &num_inner)?;
            let den_inner = client.fused_mul_add_scalar(&s, 2.43, 0.59)?;
            let den_term = client.mul(&s, &den_inner)?;
            let den = client.add_scalar(&den_term, 0.14)?;
            client.div(&num, &den)?
        }
        ToneMapOperator::Hable => {
            let num_inner = client.fused_mul_add_scalar(&s, HABLE_A, HABLE_C * HABLE_B)?;
            let num_term = client.mul(&s, &num_inner)?;
            let num = client.add_scalar(&num_term, HABLE_D * HABLE_E)?;
            let den_inner = client.fused_mul_add_scalar(&s, HABLE_A, HABLE_B)?;
            let den_term = client.mul(&s, &den_inner)?;
            let den = client.add_scalar(&den_term, HABLE_D * HABLE_F)?;
            let ratio = client.div(&num, &den)?;
            let shifted = client.sub_scalar(&ratio, HABLE_E / HABLE_F)?;
            client.div_scalar(&shifted, hable_curve(HABLE_W))?
        }
    };
    client.clamp(&mapped, 0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::*;

    #[test]
    fn pq_st2084_round_trip_and_endpoints() {
        assert!((pq_st2084_eotf(0.0) - 0.0).abs() < 1e-7);
        assert!((pq_st2084_eotf(1.0) - 1.0).abs() < 1e-6);
        assert!((pq_st2084_oetf(0.0) - 0.0).abs() < 1e-6);
        assert!((pq_st2084_oetf(1.0) - 1.0).abs() < 1e-6);

        for i in 0..=100 {
            let e = i as f32 / 100.0;
            let l = pq_st2084_eotf(e);
            let round = pq_st2084_oetf(l);
            assert!(
                (round - e).abs() < 1e-5,
                "PQ round-trip failed at e={e}: l={l}, round={round}"
            );
        }
    }

    #[test]
    fn hlg_round_trip_and_knee_continuity() {
        assert!((hlg_oetf(0.0) - 0.0).abs() < 1e-7);
        assert!((hlg_oetf(1.0) - 1.0).abs() < 1e-5);
        assert!((hlg_eotf(0.0) - 0.0).abs() < 1e-7);
        assert!((hlg_eotf(1.0) - 1.0).abs() < 1e-5);

        let knee = 1.0_f32 / 12.0;
        let eps = 1e-6_f32;
        assert!((hlg_oetf(knee - eps) - hlg_oetf(knee + eps)).abs() < 1e-4);
        assert!((hlg_eotf(0.5 - eps) - hlg_eotf(0.5 + eps)).abs() < 1e-4);

        for i in 0..=100 {
            let l = i as f32 / 100.0;
            let e = hlg_oetf(l);
            let round = hlg_eotf(e);
            assert!(
                (round - l).abs() < 1e-5,
                "HLG round-trip failed at l={l}: e={e}, round={round}"
            );
        }
    }

    #[test]
    fn bt2020_to_bt709_preserves_white_and_rows_sum_to_one() {
        for (row_idx, row) in BT2020_TO_BT709.iter().enumerate() {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "row {row_idx} sum {sum} != 1.0");
        }
        let white = [1.0_f32, 1.0, 1.0];
        for row in BT2020_TO_BT709 {
            let out = row[0] * white[0] + row[1] * white[1] + row[2] * white[2];
            assert!((out - 1.0).abs() < 1e-5, "white not preserved: {out}");
        }
    }

    #[test]
    fn tone_map_operators_are_monotonic_and_bounded() {
        let params = HdrParams::default();
        let samples = [0.0_f32, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0];
        for op in [
            ToneMapOperator::Reinhard,
            ToneMapOperator::Aces,
            ToneMapOperator::Hable,
        ] {
            let mut prev = -1.0_f32;
            for &x in &samples {
                let y = tone_map_scalar(x, op, params);
                assert!((0.0..=1.0).contains(&y), "{op:?}({x}) = {y} out of [0, 1]");
                assert!(y >= prev, "{op:?} not monotonic at x={x}: {y} < {prev}");
                prev = y;
            }
        }
    }

    #[test]
    fn cpu_tensor_ops_match_scalar_references() -> Result<()> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let vals = [0.0_f32, 0.1, 0.25, 0.5, 0.75, 1.0];
        let input = Tensor::<CpuRuntime>::from_slice(&vals, &[6], &device)?;

        let pq_out = pq_eotf_tensor(&client, &input)?.to_vec::<f32>();
        for (v, actual) in vals.iter().zip(pq_out) {
            let expected = pq_st2084_eotf(*v);
            assert!(
                (actual - expected).abs() < 1e-5,
                "PQ tensor mismatch at {v}: {actual} vs {expected}"
            );
        }

        let hlg_out = hlg_eotf_tensor(&client, &input)?.to_vec::<f32>();
        for (v, actual) in vals.iter().zip(hlg_out) {
            let expected = hlg_eotf(*v);
            assert!(
                (actual - expected).abs() < 1e-5,
                "HLG tensor mismatch at {v}: {actual} vs {expected}"
            );
        }

        let params = HdrParams::default();
        for op in [
            ToneMapOperator::Reinhard,
            ToneMapOperator::Aces,
            ToneMapOperator::Hable,
        ] {
            let tm_out = tone_map(&client, &input, op, params)?.to_vec::<f32>();
            for (v, actual) in vals.iter().zip(tm_out) {
                let expected = tone_map_scalar(*v, op, params);
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "{op:?} tensor mismatch at {v}: {actual} vs {expected}"
                );
            }
        }

        let white_nhwc =
            Tensor::<CpuRuntime>::from_slice(&[1.0_f32, 1.0, 1.0], &[1, 1, 1, 3], &device)?;
        let mapped_nhwc =
            bt2020_to_bt709_tensor(&client, &white_nhwc, ConvLayout::Nhwc)?.to_vec::<f32>();
        for c in mapped_nhwc {
            assert!((c - 1.0).abs() < 1e-5, "NHWC white mismatch: {c}");
        }

        let white_nchw =
            Tensor::<CpuRuntime>::from_slice(&[1.0_f32, 1.0, 1.0], &[1, 3, 1, 1], &device)?;
        let mapped_nchw =
            bt2020_to_bt709_tensor(&client, &white_nchw, ConvLayout::Nchw)?.to_vec::<f32>();
        for c in mapped_nchw {
            assert!((c - 1.0).abs() < 1e-5, "NCHW white mismatch: {c}");
        }
        Ok(())
    }
}
