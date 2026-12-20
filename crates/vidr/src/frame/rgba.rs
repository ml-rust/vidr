//! Zero-allocation fixed-point integer RGBA8 to 8-bit 4:2:0 (`Nv12` I420) conversion.

use numr::ops::ColorMatrix;

use super::host::HostFrame;
use crate::error::FrameError;

/// Studio-range (`Y: 16..=235`, `Cb/Cr: 16..=240`) 16-bit fixed-point RGB-to-YCbCr coefficients.
///
/// Luma weights scale `(219 / 255) * 65536`; chroma weights scale
/// `(112 / (255 * (1 - K))) * 65536`.
#[derive(Clone, Copy)]
struct FixedYuvCoeffs {
    y_r: i32,
    y_g: i32,
    y_b: i32,
    u_r: i32,
    u_g: i32,
    u_b: i32,
    v_r: i32,
    v_g: i32,
    v_b: i32,
}

impl FixedYuvCoeffs {
    const fn for_matrix(matrix: ColorMatrix) -> Self {
        match matrix {
            ColorMatrix::Bt601 => Self {
                y_r: 16_828,
                y_g: 33_037,
                y_b: 6_416,
                u_r: -9_714,
                u_g: -19_070,
                u_b: 28_784,
                v_r: 28_784,
                v_g: -24_103,
                v_b: -4_681,
            },
            ColorMatrix::Bt709 => Self {
                y_r: 11_965,
                y_g: 40_252,
                y_b: 4_063,
                u_r: -6_596,
                u_g: -22_189,
                u_b: 28_785,
                v_r: 28_784,
                v_g: -26_145,
                v_b: -2_639,
            },
            ColorMatrix::Fcc => Self {
                y_r: 16_884,
                y_g: 33_206,
                y_b: 6_191,
                u_r: -9_702,
                u_g: -19_081,
                u_b: 28_783,
                v_r: 28_784,
                v_g: -24_261,
                v_b: -4_523,
            },
            ColorMatrix::Smpte240m => Self {
                y_r: 11_932,
                y_g: 39_453,
                y_b: 4_896,
                u_r: -6_684,
                u_g: -22_100,
                u_b: 28_784,
                v_r: 28_784,
                v_g: -25_607,
                v_b: -3_177,
            },
            _ => Self::for_matrix(ColorMatrix::Bt709),
        }
    }

    #[inline]
    fn luma(self, r: i32, g: i32, b: i32) -> u8 {
        let y = ((self.y_r * r + self.y_g * g + self.y_b * b + 32_768) >> 16) + 16;
        y.clamp(16, 235) as u8
    }

    #[inline]
    fn chroma(self, r_sum: i32, g_sum: i32, b_sum: i32) -> (u8, u8) {
        let u = ((self.u_r * r_sum + self.u_g * g_sum + self.u_b * b_sum + 131_072) >> 18) + 128;
        let v = ((self.v_r * r_sum + self.v_g * g_sum + self.v_b * b_sum + 131_072) >> 18) + 128;
        (u.clamp(16, 240) as u8, v.clamp(16, 240) as u8)
    }
}

/// Converts packed straight-alpha `rgba` (`width * height * 4` bytes) into studio-range
/// 8-bit 4:2:0 (`Nv12` I420) planes inside `dst` without heap reallocation when `dst` capacity fits.
///
/// Uses exact 16-bit fixed-point integer math and 2x2 box-averaged chroma downsampling.
///
/// # Errors
///
/// - [`FrameError::HostFrameSize`] when `width` or `height` is zero or exceeds `u32::MAX` / `usize`.
/// - [`FrameError::OddRgbSize`] when `width` or `height` is odd.
/// - [`FrameError::HostPlaneShort`] when `rgba.len()` does not equal `width * height * 4`.
pub fn rgba8_to_nv12_into(
    rgba: &[u8],
    width: usize,
    height: usize,
    matrix: ColorMatrix,
    dst: &mut HostFrame,
) -> Result<(), FrameError> {
    let rgba_stride = width
        .checked_mul(4)
        .ok_or(FrameError::HostFrameSize { width, height })?;
    let expected_len = height
        .checked_mul(rgba_stride)
        .ok_or(FrameError::HostFrameSize { width, height })?;
    if width == 0 || height == 0 {
        return Err(FrameError::HostFrameSize { width, height });
    }
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(FrameError::OddRgbSize { width, height });
    }
    if rgba.len() != expected_len {
        return Err(FrameError::HostPlaneShort {
            plane: "rgba",
            needed: expected_len,
            found: rgba.len(),
        });
    }

    dst.prepare_nv12(width, height)?;
    let coeffs = FixedYuvCoeffs::for_matrix(matrix);
    let chroma_w = width / 2;
    let (y_plane, u_plane, v_plane) = dst.planes_mut();

    let rgba_row_pairs = rgba.chunks_exact(rgba_stride * 2);
    let y_row_pairs = y_plane.chunks_exact_mut(width * 2);
    let u_rows = u_plane.chunks_exact_mut(chroma_w);
    let v_rows = v_plane.chunks_exact_mut(chroma_w);

    for (((rgba_pair, y_pair), u_row), v_row) in
        rgba_row_pairs.zip(y_row_pairs).zip(u_rows).zip(v_rows)
    {
        let (rgba_top, rgba_bot) = rgba_pair.split_at(rgba_stride);
        let (y_top, y_bot) = y_pair.split_at_mut(width);
        let top_pairs = rgba_top.as_chunks::<8>().0.iter();
        let bot_pairs = rgba_bot.as_chunks::<8>().0.iter();
        let y_top_pairs = y_top.as_chunks_mut::<2>().0.iter_mut();
        let y_bot_pairs = y_bot.as_chunks_mut::<2>().0.iter_mut();

        for ((((px_top, px_bot), yt), yb), (u_dst, v_dst)) in top_pairs
            .zip(bot_pairs)
            .zip(y_top_pairs)
            .zip(y_bot_pairs)
            .zip(u_row.iter_mut().zip(v_row.iter_mut()))
        {
            let (r00, g00, b00) = (
                i32::from(px_top[0]),
                i32::from(px_top[1]),
                i32::from(px_top[2]),
            );
            let (r01, g01, b01) = (
                i32::from(px_top[4]),
                i32::from(px_top[5]),
                i32::from(px_top[6]),
            );
            let (r10, g10, b10) = (
                i32::from(px_bot[0]),
                i32::from(px_bot[1]),
                i32::from(px_bot[2]),
            );
            let (r11, g11, b11) = (
                i32::from(px_bot[4]),
                i32::from(px_bot[5]),
                i32::from(px_bot[6]),
            );

            yt[0] = coeffs.luma(r00, g00, b00);
            yt[1] = coeffs.luma(r01, g01, b01);
            yb[0] = coeffs.luma(r10, g10, b10);
            yb[1] = coeffs.luma(r11, g11, b11);

            let r_sum = r00 + r01 + r10 + r11;
            let g_sum = g00 + g01 + g10 + g11;
            let b_sum = b00 + b01 + b10 + b11;
            let (u, v) = coeffs.chroma(r_sum, g_sum, b_sum);
            *u_dst = u;
            *v_dst = v;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_rgba(width: usize, height: usize, r: u8, g: u8, b: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 4);
        for _ in 0..(width * height) {
            out.extend_from_slice(&[r, g, b, 255]);
        }
        out
    }

    fn expected_studio_yuv(r: u8, g: u8, b: u8, matrix: ColorMatrix) -> (u8, u8, u8) {
        let (kr, kb) = matrix.kr_kb();
        let kg = 1.0 - kr - kb;
        let rf = f64::from(r) / 255.0;
        let gf = f64::from(g) / 255.0;
        let bf = f64::from(b) / 255.0;
        let y_norm = kr * rf + kg * gf + kb * bf;
        let cb_norm = 0.5 * (bf - y_norm) / (1.0 - kb);
        let cr_norm = 0.5 * (rf - y_norm) / (1.0 - kr);
        let y = (16.0 + 219.0 * y_norm).round().clamp(16.0, 235.0) as u8;
        let u = (128.0 + 224.0 * cb_norm).round().clamp(16.0, 240.0) as u8;
        let v = (128.0 + 224.0 * cr_norm).round().clamp(16.0, 240.0) as u8;
        (y, u, v)
    }

    #[test]
    fn rgba8_to_nv12_into_matches_bt709_and_bt601_studio_range() {
        let colors = [
            (0, 0, 0),
            (255, 255, 255),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (128, 128, 128),
        ];
        let mut dst = HostFrame::new();
        for matrix in [ColorMatrix::Bt709, ColorMatrix::Bt601] {
            for (r, g, b) in colors {
                let rgba = solid_rgba(4, 4, r, g, b);
                let res = rgba8_to_nv12_into(&rgba, 4, 4, matrix, &mut dst);
                assert!(res.is_ok(), "{matrix:?} ({r},{g},{b}): {res:?}");
                let (ey, eu, ev) = expected_studio_yuv(r, g, b, matrix);
                for &y in dst.y() {
                    assert!(
                        y.abs_diff(ey) <= 1,
                        "{matrix:?} ({r},{g},{b}) y={y} vs {ey}"
                    );
                }
                for &u in dst.u() {
                    assert!(
                        u.abs_diff(eu) <= 1,
                        "{matrix:?} ({r},{g},{b}) u={u} vs {eu}"
                    );
                }
                for &v in dst.v() {
                    assert!(
                        v.abs_diff(ev) <= 1,
                        "{matrix:?} ({r},{g},{b}) v={v} vs {ev}"
                    );
                }
            }
        }
    }

    #[test]
    fn rgba8_to_nv12_into_averages_2x2_chroma_and_reuses_buffers() {
        // 2x2 block: black, white, black, white -> average RGB = 127.5
        let rgba = [
            0, 0, 0, 255, 255, 255, 255, 255, // row 0
            0, 0, 0, 255, 255, 255, 255, 255, // row 1
        ];
        let mut dst = HostFrame::new();
        assert!(rgba8_to_nv12_into(&rgba, 2, 2, ColorMatrix::Bt709, &mut dst).is_ok());
        assert_eq!(dst.y(), &[16, 235, 16, 235]);
        assert_eq!(dst.u(), &[128]);
        assert_eq!(dst.v(), &[128]);

        let large = solid_rgba(16, 16, 64, 128, 192);
        assert!(rgba8_to_nv12_into(&large, 16, 16, ColorMatrix::Bt709, &mut dst).is_ok());
        let ptrs = (dst.y().as_ptr(), dst.u().as_ptr(), dst.v().as_ptr());
        let caps = (dst.y().len(), dst.u().len(), dst.v().len());

        let large2 = solid_rgba(16, 16, 200, 100, 50);
        assert!(rgba8_to_nv12_into(&large2, 16, 16, ColorMatrix::Bt601, &mut dst).is_ok());
        assert_eq!((dst.y().as_ptr(), dst.u().as_ptr(), dst.v().as_ptr()), ptrs);
        assert_eq!((dst.y().len(), dst.u().len(), dst.v().len()), caps);
    }

    #[test]
    fn rgba8_to_nv12_into_validates_dimensions_and_byte_length() {
        let mut dst = HostFrame::new();
        assert!(matches!(
            rgba8_to_nv12_into(&[], 0, 4, ColorMatrix::Bt709, &mut dst),
            Err(FrameError::HostFrameSize { .. })
        ));
        assert!(matches!(
            rgba8_to_nv12_into(&[0; 36], 3, 3, ColorMatrix::Bt709, &mut dst),
            Err(FrameError::OddRgbSize {
                width: 3,
                height: 3
            })
        ));
        assert!(matches!(
            rgba8_to_nv12_into(&[0; 12], 2, 2, ColorMatrix::Bt709, &mut dst),
            Err(FrameError::HostPlaneShort {
                plane: "rgba",
                needed: 16,
                found: 12,
            })
        ));
    }
}
