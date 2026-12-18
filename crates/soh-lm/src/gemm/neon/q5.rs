//! Fused in-register `aarch64` NEON `Q5_0 × FP32` GEMM dispatch (`4×4` / `2×4` / `1×4` / `1×1`).

use core::arch::aarch64::{
    vaddvq_f32, vandq_u8, vcombine_u8, vcvtq_f32_s32, vdup_n_u8, vdupq_n_f32, vdupq_n_s8,
    vdupq_n_u8, vfmaq_f32, vfmaq_n_f32, vget_high_s16, vget_high_s8, vget_low_s16, vget_low_s8,
    vld1q_f32, vld1q_u8, vmovl_s16, vmovl_s8, vmulq_f32, vorrq_u8, vreinterpretq_s8_u8, vshrq_n_u8,
    vsubq_s8, vtstq_u8,
};

use super::f16_scale_inline;
use super::q5_panel::{sgemm_q5_4x4_rows_neon, Q5_BIT_MASK};
use crate::format::{Q5_BLOCK_BYTES, Q5_BLOCK_ELEMS};

/// Fused in-register `aarch64` NEON Q5_0 × FP32 GEMM writing columns
/// `col_start..col_end` of `C[m, ldc]` with zero `w_tile` memory traffic.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_nt_q5_cols_neon(
    m: usize,
    col_start: usize,
    col_end: usize,
    ldc: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    c_ptr: *mut f32,
) {
    let cols = col_end - col_start;
    if m == 0 || cols == 0 {
        return;
    }
    assert!(k > 0 && k.is_multiple_of(Q5_BLOCK_ELEMS));
    let n_blocks = k / Q5_BLOCK_ELEMS;
    let row_bytes = n_blocks * Q5_BLOCK_BYTES;
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), cols * row_bytes);

    let a_base = a.as_ptr();
    let b_base = b_raw.as_ptr();

    // SAFETY: NEON is architectural on `aarch64`; bounds verified above.
    unsafe {
        let mask_0f = vdupq_n_u8(0x0F);
        let bit_mask = vld1q_u8(Q5_BIT_MASK.as_ptr());
        let bit4_val = vdupq_n_u8(0x10);
        let sixteen_s8 = vdupq_n_s8(16);

        let mut local_j = 0usize;
        while local_j + 4 <= cols {
            let out_col = col_start + local_j;
            let b0 = b_base.add(local_j * row_bytes);
            let b1 = b_base.add((local_j + 1) * row_bytes);
            let b2 = b_base.add((local_j + 2) * row_bytes);
            let b3 = b_base.add((local_j + 3) * row_bytes);

            let mut i =
                sgemm_q5_4x4_rows_neon(m, n_blocks, k, ldc, out_col, a_base, b0, b1, b2, b3, c_ptr);

            while i + 2 <= m {
                let a0 = a_base.add(i * k);
                let a1 = a_base.add((i + 1) * k);
                let mut c00 = vdupq_n_f32(0.0);
                let mut c01 = vdupq_n_f32(0.0);
                let mut c02 = vdupq_n_f32(0.0);
                let mut c03 = vdupq_n_f32(0.0);
                let mut c10 = vdupq_n_f32(0.0);
                let mut c11 = vdupq_n_f32(0.0);
                let mut c12 = vdupq_n_f32(0.0);
                let mut c13 = vdupq_n_f32(0.0);

                for blk in 0..n_blocks {
                    let p = blk * 32;
                    let boff = blk * Q5_BLOCK_BYTES;
                    let a0_0 = vld1q_f32(a0.add(p));
                    let a0_1 = vld1q_f32(a0.add(p + 4));
                    let a0_2 = vld1q_f32(a0.add(p + 8));
                    let a0_3 = vld1q_f32(a0.add(p + 12));
                    let a0_4 = vld1q_f32(a0.add(p + 16));
                    let a0_5 = vld1q_f32(a0.add(p + 20));
                    let a0_6 = vld1q_f32(a0.add(p + 24));
                    let a0_7 = vld1q_f32(a0.add(p + 28));

                    let a1_0 = vld1q_f32(a1.add(p));
                    let a1_1 = vld1q_f32(a1.add(p + 4));
                    let a1_2 = vld1q_f32(a1.add(p + 8));
                    let a1_3 = vld1q_f32(a1.add(p + 12));
                    let a1_4 = vld1q_f32(a1.add(p + 16));
                    let a1_5 = vld1q_f32(a1.add(p + 20));
                    let a1_6 = vld1q_f32(a1.add(p + 24));
                    let a1_7 = vld1q_f32(a1.add(p + 28));

                    macro_rules! accum_q5_col {
                        ($bp:expr, $c0:ident, $c1:ident) => {{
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
                            let mut s0 = vfmaq_f32(vmulq_f32(a0_0, bf0), a0_1, bf1);
                            s0 = vfmaq_f32(vfmaq_f32(s0, a0_2, bf2), a0_3, bf3);
                            let mut s1 = vfmaq_f32(vmulq_f32(a1_0, bf0), a1_1, bf1);
                            s1 = vfmaq_f32(vfmaq_f32(s1, a1_2, bf2), a1_3, bf3);

                            let hi0 = vmovl_s8(vget_low_s8(hi_s8));
                            let hi1 = vmovl_s8(vget_high_s8(hi_s8));
                            let bf4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0)));
                            let bf5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0)));
                            let bf6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1)));
                            let bf7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1)));
                            s0 = vfmaq_f32(vfmaq_f32(s0, a0_4, bf4), a0_5, bf5);
                            s0 = vfmaq_f32(vfmaq_f32(s0, a0_6, bf6), a0_7, bf7);
                            s1 = vfmaq_f32(vfmaq_f32(s1, a1_4, bf4), a1_5, bf5);
                            s1 = vfmaq_f32(vfmaq_f32(s1, a1_6, bf6), a1_7, bf7);

                            $c0 = vfmaq_n_f32($c0, s0, sc);
                            $c1 = vfmaq_n_f32($c1, s1, sc);
                        }};
                    }

                    accum_q5_col!(b0, c00, c10);
                    accum_q5_col!(b1, c01, c11);
                    accum_q5_col!(b2, c02, c12);
                    accum_q5_col!(b3, c03, c13);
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
                i += 2;
            }

            if i < m {
                let a0 = a_base.add(i * k);
                let mut c00 = vdupq_n_f32(0.0);
                let mut c01 = vdupq_n_f32(0.0);
                let mut c02 = vdupq_n_f32(0.0);
                let mut c03 = vdupq_n_f32(0.0);

                for blk in 0..n_blocks {
                    let p = blk * 32;
                    let boff = blk * Q5_BLOCK_BYTES;
                    let a0_0 = vld1q_f32(a0.add(p));
                    let a0_1 = vld1q_f32(a0.add(p + 4));
                    let a0_2 = vld1q_f32(a0.add(p + 8));
                    let a0_3 = vld1q_f32(a0.add(p + 12));
                    let a0_4 = vld1q_f32(a0.add(p + 16));
                    let a0_5 = vld1q_f32(a0.add(p + 20));
                    let a0_6 = vld1q_f32(a0.add(p + 24));
                    let a0_7 = vld1q_f32(a0.add(p + 28));

                    macro_rules! accum_q5_1row {
                        ($bp:expr, $c0:ident) => {{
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
                            let hi0 = vmovl_s8(vget_low_s8(hi_s8));
                            let hi1 = vmovl_s8(vget_high_s8(hi_s8));
                            let mut s0 = vfmaq_f32(
                                vmulq_f32(a0_0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0)))),
                                a0_1,
                                vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))),
                            );
                            s0 = vfmaq_f32(
                                vfmaq_f32(s0, a0_2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1)))),
                                a0_3,
                                vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))),
                            );
                            s0 = vfmaq_f32(
                                vfmaq_f32(s0, a0_4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0)))),
                                a0_5,
                                vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))),
                            );
                            s0 = vfmaq_f32(
                                vfmaq_f32(s0, a0_6, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1)))),
                                a0_7,
                                vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))),
                            );
                            $c0 = vfmaq_n_f32($c0, s0, sc);
                        }};
                    }

                    accum_q5_1row!(b0, c00);
                    accum_q5_1row!(b1, c01);
                    accum_q5_1row!(b2, c02);
                    accum_q5_1row!(b3, c03);
                }

                let dst0 = c_ptr.add(i * ldc + out_col);
                *dst0 = vaddvq_f32(c00);
                *dst0.add(1) = vaddvq_f32(c01);
                *dst0.add(2) = vaddvq_f32(c02);
                *dst0.add(3) = vaddvq_f32(c03);
            }

            local_j += 4;
        }

        while local_j < cols {
            let out_col = col_start + local_j;
            let b0 = b_base.add(local_j * row_bytes);
            for i in 0..m {
                let a0 = a_base.add(i * k);
                let mut c00 = vdupq_n_f32(0.0);
                for blk in 0..n_blocks {
                    let p = blk * 32;
                    let ptr = b0.add(blk * Q5_BLOCK_BYTES);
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
                    let hi0 = vmovl_s8(vget_low_s8(hi_s8));
                    let hi1 = vmovl_s8(vget_high_s8(hi_s8));
                    let mut s0 = vfmaq_f32(
                        vmulq_f32(
                            vld1q_f32(a0.add(p)),
                            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),
                        ),
                        vld1q_f32(a0.add(p + 4)),
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))),
                    );
                    s0 = vfmaq_f32(
                        vfmaq_f32(
                            s0,
                            vld1q_f32(a0.add(p + 8)),
                            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),
                        ),
                        vld1q_f32(a0.add(p + 12)),
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))),
                    );
                    s0 = vfmaq_f32(
                        vfmaq_f32(
                            s0,
                            vld1q_f32(a0.add(p + 16)),
                            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),
                        ),
                        vld1q_f32(a0.add(p + 20)),
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))),
                    );
                    s0 = vfmaq_f32(
                        vfmaq_f32(
                            s0,
                            vld1q_f32(a0.add(p + 24)),
                            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),
                        ),
                        vld1q_f32(a0.add(p + 28)),
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))),
                    );
                    c00 = vfmaq_n_f32(c00, s0, sc);
                }
                *c_ptr.add(i * ldc + out_col) = vaddvq_f32(c00);
            }
            local_j += 1;
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn sgemm_nt_q5_neon(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    c: &mut [f32],
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(c.len() >= m * n);
    // SAFETY: `c` holds at least `m * n` elements.
    unsafe {
        sgemm_nt_q5_cols_neon(m, 0, n, n, k, a, b_raw, c.as_mut_ptr());
    }
}
