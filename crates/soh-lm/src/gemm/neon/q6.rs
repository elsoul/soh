//! Fused in-register `aarch64` NEON `Q6_0 × FP32` GEMM dispatch (`4×4` / `2×4` / `1×4` / `1×1`).

use core::arch::aarch64::{
    float32x4x4_t, vaddvq_f32, vandq_u32, vcvtq_f32_u32, vdupq_n_f32, vdupq_n_u32, vfmaq_f32,
    vfmaq_laneq_f32, vfmaq_n_f32, vld1q_u8, vld4q_f32, vmulq_f32, vqtbl1q_u8, vreinterpretq_u32_u8,
    vshrq_n_u32, vsubq_f32,
};

use super::q6_panel::{sgemm_q6_4x4_rows_neon, Q6_IDX_FIRST, Q6_IDX_SECOND};
use super::{decode_4_f16_scales_neon, f16_scale_inline};
use crate::format::{Q6_BLOCK_BYTES, Q6_BLOCK_ELEMS};

/// Fused in-register `aarch64` NEON `4×4` / `2×4` / `1×4` Q6_0 × FP32 GEMM
/// (`26` bytes / `32` weights, `0.8125 B/w`) using `vqtbl1q_u8` + `vld4q_f32`
/// de-interleaving and 4-lane SIMD `f16` scale decoding (`<= 29/32` NEON
/// registers, zero stack spills, zero `w_tile` memory traffic).
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_nt_q6_cols_neon(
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
    assert!(k > 0 && k.is_multiple_of(Q6_BLOCK_ELEMS));
    let n_blocks = k / Q6_BLOCK_ELEMS;
    let row_bytes = n_blocks * Q6_BLOCK_BYTES;
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), cols * row_bytes);

    let a_base = a.as_ptr();
    let b_base = b_raw.as_ptr();

    // SAFETY: NEON is architectural on `aarch64`; bounds verified above.
    unsafe {
        let idx0 = vld1q_u8(Q6_IDX_FIRST.as_ptr());
        let idx1 = vld1q_u8(Q6_IDX_SECOND.as_ptr());
        let mask6 = vdupq_n_u32(0x3F);
        let bias32 = vdupq_n_f32(32.0);

        let mut local_j = 0usize;
        while local_j + 4 <= cols {
            let out_col = col_start + local_j;
            let b0 = b_base.add(local_j * row_bytes);
            let b1 = b_base.add((local_j + 1) * row_bytes);
            let b2 = b_base.add((local_j + 2) * row_bytes);
            let b3 = b_base.add((local_j + 3) * row_bytes);

            // `4×4` micro-kernel (`29/32` NEON registers, zero spills: unpacks each
            // 26-byte Q6_0 block from DRAM once across 4 L1d-resident rows of `A`).
            let mut i =
                sgemm_q6_4x4_rows_neon(m, n_blocks, k, ldc, out_col, a_base, b0, b1, b2, b3, c_ptr);

            // `2×4` micro-kernel (`25/32` NEON registers, zero spills, 4 `ld4` per block).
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

                    macro_rules! accum_half_2rows {
                        ($ptr:expr, $byte_off:expr, $idx:ident, $x0:ident, $x1:ident, $x2:ident, $x3:ident, $z0:ident, $z1:ident, $z2:ident, $z3:ident, $c0:ident, $c1:ident, $lane:tt) => {{
                            let w = vreinterpretq_u32_u8(vqtbl1q_u8(
                                vld1q_u8(($ptr).add($byte_off)),
                                $idx,
                            ));
                            let bf0 = vsubq_f32(vcvtq_f32_u32(vandq_u32(w, mask6)), bias32);
                            let bf1 = vsubq_f32(
                                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w), mask6)),
                                bias32,
                            );
                            let mut s0 = vfmaq_f32(vmulq_f32($x0, bf0), $x1, bf1);
                            let mut s1 = vfmaq_f32(vmulq_f32($z0, bf0), $z1, bf1);
                            let bf2 = vsubq_f32(
                                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w), mask6)),
                                bias32,
                            );
                            let bf3 = vsubq_f32(vcvtq_f32_u32(vshrq_n_u32::<18>(w)), bias32);
                            s0 = vfmaq_f32(vfmaq_f32(s0, $x2, bf2), $x3, bf3);
                            s1 = vfmaq_f32(vfmaq_f32(s1, $z2, bf2), $z3, bf3);
                            $c0 = vfmaq_laneq_f32::<$lane>($c0, s0, scales);
                            $c1 = vfmaq_laneq_f32::<$lane>($c1, s1, scales);
                        }};
                    }

                    // Half 0 (`0..16`)
                    {
                        let float32x4x4_t(x00, x01, x02, x03) = vld4q_f32(a0.add(p));
                        let float32x4x4_t(x10, x11, x12, x13) = vld4q_f32(a1.add(p));
                        accum_half_2rows!(
                            p0, 2, idx0, x00, x01, x02, x03, x10, x11, x12, x13, c00, c10, 0
                        );
                        accum_half_2rows!(
                            p1, 2, idx0, x00, x01, x02, x03, x10, x11, x12, x13, c01, c11, 1
                        );
                        accum_half_2rows!(
                            p2, 2, idx0, x00, x01, x02, x03, x10, x11, x12, x13, c02, c12, 2
                        );
                        accum_half_2rows!(
                            p3, 2, idx0, x00, x01, x02, x03, x10, x11, x12, x13, c03, c13, 3
                        );
                    }

                    // Half 1 (`16..32`)
                    {
                        let float32x4x4_t(y00, y01, y02, y03) = vld4q_f32(a0.add(p + 16));
                        let float32x4x4_t(y10, y11, y12, y13) = vld4q_f32(a1.add(p + 16));
                        accum_half_2rows!(
                            p0, 10, idx1, y00, y01, y02, y03, y10, y11, y12, y13, c00, c10, 0
                        );
                        accum_half_2rows!(
                            p1, 10, idx1, y00, y01, y02, y03, y10, y11, y12, y13, c01, c11, 1
                        );
                        accum_half_2rows!(
                            p2, 10, idx1, y00, y01, y02, y03, y10, y11, y12, y13, c02, c12, 2
                        );
                        accum_half_2rows!(
                            p3, 10, idx1, y00, y01, y02, y03, y10, y11, y12, y13, c03, c13, 3
                        );
                    }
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
                    let float32x4x4_t(x00, x01, x02, x03) = vld4q_f32(a0.add(p));
                    let float32x4x4_t(y00, y01, y02, y03) = vld4q_f32(a0.add(p + 16));

                    macro_rules! accum_q6_1row {
                        ($ptr:expr, $c0:ident, $lane:tt) => {{
                            let w0 =
                                vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(($ptr).add(2)), idx0));
                            let w1 =
                                vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(($ptr).add(10)), idx1));
                            let mut s0 = vfmaq_f32(
                                vmulq_f32(
                                    x00,
                                    vsubq_f32(vcvtq_f32_u32(vandq_u32(w0, mask6)), bias32),
                                ),
                                x01,
                                vsubq_f32(
                                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w0), mask6)),
                                    bias32,
                                ),
                            );
                            s0 = vfmaq_f32(
                                vfmaq_f32(
                                    s0,
                                    x02,
                                    vsubq_f32(
                                        vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w0), mask6)),
                                        bias32,
                                    ),
                                ),
                                x03,
                                vsubq_f32(vcvtq_f32_u32(vshrq_n_u32::<18>(w0)), bias32),
                            );
                            s0 = vfmaq_f32(
                                vfmaq_f32(
                                    s0,
                                    y00,
                                    vsubq_f32(vcvtq_f32_u32(vandq_u32(w1, mask6)), bias32),
                                ),
                                y01,
                                vsubq_f32(
                                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w1), mask6)),
                                    bias32,
                                ),
                            );
                            s0 = vfmaq_f32(
                                vfmaq_f32(
                                    s0,
                                    y02,
                                    vsubq_f32(
                                        vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w1), mask6)),
                                        bias32,
                                    ),
                                ),
                                y03,
                                vsubq_f32(vcvtq_f32_u32(vshrq_n_u32::<18>(w1)), bias32),
                            );
                            $c0 = vfmaq_laneq_f32::<$lane>($c0, s0, scales);
                        }};
                    }

                    accum_q6_1row!(p0, c00, 0);
                    accum_q6_1row!(p1, c01, 1);
                    accum_q6_1row!(p2, c02, 2);
                    accum_q6_1row!(p3, c03, 3);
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
                    let ptr = b0.add(blk * Q6_BLOCK_BYTES);
                    let sc = f16_scale_inline(*ptr, *ptr.add(1));
                    let float32x4x4_t(x00, x01, x02, x03) = vld4q_f32(a0.add(p));
                    let float32x4x4_t(y00, y01, y02, y03) = vld4q_f32(a0.add(p + 16));
                    let w0 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(ptr.add(2)), idx0));
                    let w1 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(ptr.add(10)), idx1));
                    let mut s0 = vfmaq_f32(
                        vmulq_f32(x00, vsubq_f32(vcvtq_f32_u32(vandq_u32(w0, mask6)), bias32)),
                        x01,
                        vsubq_f32(
                            vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w0), mask6)),
                            bias32,
                        ),
                    );
                    s0 = vfmaq_f32(
                        vfmaq_f32(
                            s0,
                            x02,
                            vsubq_f32(
                                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w0), mask6)),
                                bias32,
                            ),
                        ),
                        x03,
                        vsubq_f32(vcvtq_f32_u32(vshrq_n_u32::<18>(w0)), bias32),
                    );
                    s0 = vfmaq_f32(
                        vfmaq_f32(
                            s0,
                            y00,
                            vsubq_f32(vcvtq_f32_u32(vandq_u32(w1, mask6)), bias32),
                        ),
                        y01,
                        vsubq_f32(
                            vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w1), mask6)),
                            bias32,
                        ),
                    );
                    s0 = vfmaq_f32(
                        vfmaq_f32(
                            s0,
                            y02,
                            vsubq_f32(
                                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w1), mask6)),
                                bias32,
                            ),
                        ),
                        y03,
                        vsubq_f32(vcvtq_f32_u32(vshrq_n_u32::<18>(w1)), bias32),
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
pub(crate) unsafe fn sgemm_nt_q6_neon(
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
        sgemm_nt_q6_cols_neon(m, 0, n, n, k, a, b_raw, c.as_mut_ptr());
    }
}
