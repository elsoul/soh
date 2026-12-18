//! `4×4` row-unrolled micro-kernel for fused in-register `aarch64` NEON `Q5_0 × FP32` GEMM.

use core::arch::aarch64::{
    vaddvq_f32, vandq_u8, vcombine_u8, vcvtq_f32_s32, vdup_n_u8, vdupq_n_f32, vdupq_n_s8,
    vdupq_n_u8, vfmaq_f32, vfmaq_n_f32, vget_high_s16, vget_high_s8, vget_low_s16, vget_low_s8,
    vld1q_f32, vld1q_u8, vmovl_s16, vmovl_s8, vmulq_f32, vorrq_u8, vreinterpretq_s8_u8, vshrq_n_u8,
    vsubq_s8, vtstq_u8,
};

use super::f16_scale_inline;
use crate::format::Q5_BLOCK_BYTES;

pub(super) const Q5_BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Evaluates full `4`-row batches of `A` against 4 `Q5_0` weight rows `(b0, b1, b2, b3)`
/// and returns the next row index `i` (`m & !3`).
///
/// # Safety
/// Caller must ensure `neon` is available, `a_base` holds `m * k` floats, each `b*`
/// holds `n_blocks * Q5_BLOCK_BYTES` bytes (`k == n_blocks * 32`), and `c_ptr`
/// exclusively owns columns `out_col..out_col + 4` across rows `0..m` with stride `ldc`.
#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sgemm_q5_4x4_rows_neon(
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
        let mask_0f = vdupq_n_u8(0x0F);
        let bit_mask = vld1q_u8(Q5_BIT_MASK.as_ptr());
        let bit4_val = vdupq_n_u8(0x10);
        let sixteen_s8 = vdupq_n_s8(16);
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
                let boff = blk * Q5_BLOCK_BYTES;

                macro_rules! accum_q5_4rows {
                    ($bp:expr, $r0:ident, $r1:ident, $r2:ident, $r3:ident) => {{
                        let ptr = $bp.add(boff);
                        let sc = f16_scale_inline(*ptr, *ptr.add(1));
                        let qh_lo = vcombine_u8(vdup_n_u8(*ptr.add(2)), vdup_n_u8(*ptr.add(3)));
                        let qh_hi = vcombine_u8(vdup_n_u8(*ptr.add(4)), vdup_n_u8(*ptr.add(5)));
                        let hi_bits_lo = vandq_u8(vtstq_u8(qh_lo, bit_mask), bit4_val);
                        let hi_bits_hi = vandq_u8(vtstq_u8(qh_hi, bit_mask), bit4_val);
                        let raw = vld1q_u8(ptr.add(6));
                        let lo_s8 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw, mask_0f), hi_bits_lo)),
                            sixteen_s8,
                        );
                        let hi_s8 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(raw), hi_bits_hi)),
                            sixteen_s8,
                        );

                        let lo0 = vmovl_s8(vget_low_s8(lo_s8));
                        let lo1 = vmovl_s8(vget_high_s8(lo_s8));
                        let bf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0)));
                        let bf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0)));
                        let bf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1)));
                        let bf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1)));

                        let mut s0 = vfmaq_f32(
                            vmulq_f32(vld1q_f32(a0.add(p)), bf0),
                            vld1q_f32(a0.add(p + 4)),
                            bf1,
                        );
                        s0 = vfmaq_f32(
                            vfmaq_f32(s0, vld1q_f32(a0.add(p + 8)), bf2),
                            vld1q_f32(a0.add(p + 12)),
                            bf3,
                        );
                        let mut s1 = vfmaq_f32(
                            vmulq_f32(vld1q_f32(a1.add(p)), bf0),
                            vld1q_f32(a1.add(p + 4)),
                            bf1,
                        );
                        s1 = vfmaq_f32(
                            vfmaq_f32(s1, vld1q_f32(a1.add(p + 8)), bf2),
                            vld1q_f32(a1.add(p + 12)),
                            bf3,
                        );
                        let mut s2 = vfmaq_f32(
                            vmulq_f32(vld1q_f32(a2.add(p)), bf0),
                            vld1q_f32(a2.add(p + 4)),
                            bf1,
                        );
                        s2 = vfmaq_f32(
                            vfmaq_f32(s2, vld1q_f32(a2.add(p + 8)), bf2),
                            vld1q_f32(a2.add(p + 12)),
                            bf3,
                        );
                        let mut s3 = vfmaq_f32(
                            vmulq_f32(vld1q_f32(a3.add(p)), bf0),
                            vld1q_f32(a3.add(p + 4)),
                            bf1,
                        );
                        s3 = vfmaq_f32(
                            vfmaq_f32(s3, vld1q_f32(a3.add(p + 8)), bf2),
                            vld1q_f32(a3.add(p + 12)),
                            bf3,
                        );

                        let hi0 = vmovl_s8(vget_low_s8(hi_s8));
                        let hi1 = vmovl_s8(vget_high_s8(hi_s8));
                        let bf4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0)));
                        let bf5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0)));
                        let bf6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1)));
                        let bf7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1)));

                        s0 = vfmaq_f32(
                            vfmaq_f32(s0, vld1q_f32(a0.add(p + 16)), bf4),
                            vld1q_f32(a0.add(p + 20)),
                            bf5,
                        );
                        s0 = vfmaq_f32(
                            vfmaq_f32(s0, vld1q_f32(a0.add(p + 24)), bf6),
                            vld1q_f32(a0.add(p + 28)),
                            bf7,
                        );
                        s1 = vfmaq_f32(
                            vfmaq_f32(s1, vld1q_f32(a1.add(p + 16)), bf4),
                            vld1q_f32(a1.add(p + 20)),
                            bf5,
                        );
                        s1 = vfmaq_f32(
                            vfmaq_f32(s1, vld1q_f32(a1.add(p + 24)), bf6),
                            vld1q_f32(a1.add(p + 28)),
                            bf7,
                        );
                        s2 = vfmaq_f32(
                            vfmaq_f32(s2, vld1q_f32(a2.add(p + 16)), bf4),
                            vld1q_f32(a2.add(p + 20)),
                            bf5,
                        );
                        s2 = vfmaq_f32(
                            vfmaq_f32(s2, vld1q_f32(a2.add(p + 24)), bf6),
                            vld1q_f32(a2.add(p + 28)),
                            bf7,
                        );
                        s3 = vfmaq_f32(
                            vfmaq_f32(s3, vld1q_f32(a3.add(p + 16)), bf4),
                            vld1q_f32(a3.add(p + 20)),
                            bf5,
                        );
                        s3 = vfmaq_f32(
                            vfmaq_f32(s3, vld1q_f32(a3.add(p + 24)), bf6),
                            vld1q_f32(a3.add(p + 28)),
                            bf7,
                        );

                        $r0 = vfmaq_n_f32($r0, s0, sc);
                        $r1 = vfmaq_n_f32($r1, s1, sc);
                        $r2 = vfmaq_n_f32($r2, s2, sc);
                        $r3 = vfmaq_n_f32($r3, s3, sc);
                    }};
                }

                accum_q5_4rows!(b0, c00, c10, c20, c30);
                accum_q5_4rows!(b1, c01, c11, c21, c31);
                accum_q5_4rows!(b2, c02, c12, c22, c32);
                accum_q5_4rows!(b3, c03, c13, c23, c33);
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
