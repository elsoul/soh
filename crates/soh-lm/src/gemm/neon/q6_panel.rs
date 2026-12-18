//! `4×4` row-unrolled micro-kernel for fused in-register `aarch64` NEON `Q6_0 × FP32` GEMM.

use core::arch::aarch64::{
    float32x4x4_t, vaddvq_f32, vandq_u32, vcvtq_f32_u32, vdupq_n_f32, vdupq_n_u32, vfmaq_f32,
    vfmaq_laneq_f32, vld1q_u8, vld4q_f32, vmulq_f32, vqtbl1q_u8, vreinterpretq_u32_u8, vshrq_n_u32,
    vsubq_f32,
};

use super::decode_4_f16_scales_neon;
use crate::format::Q6_BLOCK_BYTES;

pub(super) const Q6_IDX_FIRST: [u8; 16] =
    [0, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF];
pub(super) const Q6_IDX_SECOND: [u8; 16] = [
    4, 5, 6, 0xFF, 7, 8, 9, 0xFF, 10, 11, 12, 0xFF, 13, 14, 15, 0xFF,
];

/// Evaluates full `4`-row batches of `A` against 4 `Q6_0` weight rows `(b0, b1, b2, b3)`
/// (`29/32` NEON registers, zero spills) and returns the next row index `i` (`m & !3`).
///
/// # Safety
/// Caller must ensure `neon` is available, `a_base` holds `m * k` floats, each `b*`
/// holds `n_blocks * Q6_BLOCK_BYTES` bytes (`k == n_blocks * 32`), and `c_ptr`
/// exclusively owns columns `out_col..out_col + 4` across rows `0..m` with stride `ldc`.
#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sgemm_q6_4x4_rows_neon(
    m: usize,
    n_blocks: usize,
    k: usize,
    ldc: usize,
    out_col: usize,
    a_base: *const f32,
    b0: *const u8,
    b1: *const u8,
    b2: *const u8,
    b3: *const u8,
    c_ptr: *mut f32,
) -> usize {
    // SAFETY: Caller guarantees valid pointers and NEON availability.
    unsafe {
        let idx0 = vld1q_u8(Q6_IDX_FIRST.as_ptr());
        let idx1 = vld1q_u8(Q6_IDX_SECOND.as_ptr());
        let mask6 = vdupq_n_u32(0x3F);
        let bias32 = vdupq_n_f32(32.0);
        let mut i = 0usize;

        while i + 4 <= m {
            let a0 = a_base.add(i * k);
            let a1 = a_base.add((i + 1) * k);
            let a2 = a_base.add((i + 2) * k);
            let a3 = a_base.add((i + 3) * k);
            let mut c00 = vdupq_n_f32(0.0);
            let mut c01 = vdupq_n_f32(0.0);
            let mut c02 = vdupq_n_f32(0.0);
            let mut c03 = vdupq_n_f32(0.0);
            let mut c10 = vdupq_n_f32(0.0);
            let mut c11 = vdupq_n_f32(0.0);
            let mut c12 = vdupq_n_f32(0.0);
            let mut c13 = vdupq_n_f32(0.0);
            let mut c20 = vdupq_n_f32(0.0);
            let mut c21 = vdupq_n_f32(0.0);
            let mut c22 = vdupq_n_f32(0.0);
            let mut c23 = vdupq_n_f32(0.0);
            let mut c30 = vdupq_n_f32(0.0);
            let mut c31 = vdupq_n_f32(0.0);
            let mut c32 = vdupq_n_f32(0.0);
            let mut c33 = vdupq_n_f32(0.0);

            for blk in 0..n_blocks {
                let p = blk * 32;
                let boff = blk * Q6_BLOCK_BYTES;
                let p0 = b0.add(boff);
                let p1 = b1.add(boff);
                let p2 = b2.add(boff);
                let p3 = b3.add(boff);
                let scales = decode_4_f16_scales_neon(
                    u16::from_le_bytes([*p0, *p0.add(1)]),
                    u16::from_le_bytes([*p1, *p1.add(1)]),
                    u16::from_le_bytes([*p2, *p2.add(1)]),
                    u16::from_le_bytes([*p3, *p3.add(1)]),
                );

                macro_rules! accum_half_4rows {
                    ($ptr:expr, $byte_off:expr, $idx:ident, $a_off:expr, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $lane:tt) => {{
                        let w =
                            vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(($ptr).add($byte_off)), $idx));
                        let bf0 = vsubq_f32(vcvtq_f32_u32(vandq_u32(w, mask6)), bias32);
                        let bf1 =
                            vsubq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w), mask6)), bias32);
                        let bf2 = vsubq_f32(
                            vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w), mask6)),
                            bias32,
                        );
                        let bf3 = vsubq_f32(vcvtq_f32_u32(vshrq_n_u32::<18>(w)), bias32);

                        {
                            let float32x4x4_t(x0, x1, x2, x3) = vld4q_f32(a0.add($a_off));
                            let s = vfmaq_f32(
                                vfmaq_f32(vfmaq_f32(vmulq_f32(x0, bf0), x1, bf1), x2, bf2),
                                x3,
                                bf3,
                            );
                            $c0 = vfmaq_laneq_f32::<$lane>($c0, s, scales);
                        }
                        {
                            let float32x4x4_t(x0, x1, x2, x3) = vld4q_f32(a1.add($a_off));
                            let s = vfmaq_f32(
                                vfmaq_f32(vfmaq_f32(vmulq_f32(x0, bf0), x1, bf1), x2, bf2),
                                x3,
                                bf3,
                            );
                            $c1 = vfmaq_laneq_f32::<$lane>($c1, s, scales);
                        }
                        {
                            let float32x4x4_t(x0, x1, x2, x3) = vld4q_f32(a2.add($a_off));
                            let s = vfmaq_f32(
                                vfmaq_f32(vfmaq_f32(vmulq_f32(x0, bf0), x1, bf1), x2, bf2),
                                x3,
                                bf3,
                            );
                            $c2 = vfmaq_laneq_f32::<$lane>($c2, s, scales);
                        }
                        {
                            let float32x4x4_t(x0, x1, x2, x3) = vld4q_f32(a3.add($a_off));
                            let s = vfmaq_f32(
                                vfmaq_f32(vfmaq_f32(vmulq_f32(x0, bf0), x1, bf1), x2, bf2),
                                x3,
                                bf3,
                            );
                            $c3 = vfmaq_laneq_f32::<$lane>($c3, s, scales);
                        }
                    }};
                }

                accum_half_4rows!(p0, 2, idx0, p, c00, c10, c20, c30, 0);
                accum_half_4rows!(p1, 2, idx0, p, c01, c11, c21, c31, 1);
                accum_half_4rows!(p2, 2, idx0, p, c02, c12, c22, c32, 2);
                accum_half_4rows!(p3, 2, idx0, p, c03, c13, c23, c33, 3);

                let p16 = p + 16;
                accum_half_4rows!(p0, 10, idx1, p16, c00, c10, c20, c30, 0);
                accum_half_4rows!(p1, 10, idx1, p16, c01, c11, c21, c31, 1);
                accum_half_4rows!(p2, 10, idx1, p16, c02, c12, c22, c32, 2);
                accum_half_4rows!(p3, 10, idx1, p16, c03, c13, c23, c33, 3);
            }

            let dst0 = c_ptr.add(i * ldc + out_col);
            *dst0 = vaddvq_f32(c00);
            *dst0.add(1) = vaddvq_f32(c01);
            *dst0.add(2) = vaddvq_f32(c02);
            *dst0.add(3) = vaddvq_f32(c03);

            let dst1 = c_ptr.add((i + 1) * ldc + out_col);
            *dst1 = vaddvq_f32(c10);
            *dst1.add(1) = vaddvq_f32(c11);
            *dst1.add(2) = vaddvq_f32(c12);
            *dst1.add(3) = vaddvq_f32(c13);

            let dst2 = c_ptr.add((i + 2) * ldc + out_col);
            *dst2 = vaddvq_f32(c20);
            *dst2.add(1) = vaddvq_f32(c21);
            *dst2.add(2) = vaddvq_f32(c22);
            *dst2.add(3) = vaddvq_f32(c23);

            let dst3 = c_ptr.add((i + 3) * ldc + out_col);
            *dst3 = vaddvq_f32(c30);
            *dst3.add(1) = vaddvq_f32(c31);
            *dst3.add(2) = vaddvq_f32(c32);
            *dst3.add(3) = vaddvq_f32(c33);
            i += 4;
        }
        i
    }
}
