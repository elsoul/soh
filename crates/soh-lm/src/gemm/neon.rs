//! Zero-dependency `aarch64` NEON kernels for macOS Apple Silicon, Linux ARM64,
//! and Windows ARM64.
//!
//! Design:
//! - Direct in-register `i8 -> f32` Q8_0 × FP32 (`sgemm_nt_q8_cols_neon` /
//!   `sgemm_nt_q8_neon`) streams 16-byte `i8` weight vectors straight from mmap
//!   into NEON registers, widens `i8 -> i16 -> i32 -> f32` in registers without
//!   writing or reading any `4×` larger `f32` `w_tile` buffer in L2/DRAM, and
//!   accumulates exact IEEE-754 FP32 FMAs (`22/32` NEON registers, zero spills,
//!   `< 1e-5` nat parity with FP32 reference).
//! - Architectural on 100% of `aarch64` CPUs (ARMv8.0+), covering macOS Apple
//!   Silicon, Linux ARM64, and Windows ARM64 uniformly.

use core::arch::aarch64::{
    float32x4_t, float32x4x4_t, vaddq_u32, vaddvq_f32, vandq_u32, vandq_u8, vbslq_f32, vcgeq_u32,
    vcombine_u8, vcreate_u16, vcvtq_f32_s32, vcvtq_f32_u32, vdup_n_u8, vdupq_laneq_f32,
    vdupq_n_f32, vdupq_n_s8, vdupq_n_u32, vdupq_n_u8, vfmaq_f32, vfmaq_laneq_f32, vfmaq_n_f32,
    vget_high_s16, vget_high_s8, vget_low_s16, vget_low_s8, vld1q_f32, vld1q_s8, vld1q_u8,
    vld4q_f32, vmovl_s16, vmovl_s8, vmovl_u16, vmulq_f32, vmulq_laneq_f32, vmulq_n_f32, vorrq_u32,
    vorrq_u8, vqtbl1q_u8, vreinterpretq_f32_u32, vreinterpretq_s8_u8, vreinterpretq_u32_u8,
    vshlq_n_u32, vshrq_n_u32, vshrq_n_u8, vst1q_f32, vst4q_f32, vsubq_f32, vsubq_s8, vtstq_u8,
};

use crate::format::{
    Q4_BLOCK_BYTES, Q4_BLOCK_ELEMS, Q5_BLOCK_BYTES, Q5_BLOCK_ELEMS, Q6_BLOCK_BYTES, Q6_BLOCK_ELEMS,
};

/// Computes columns `col_start..col_end` (`cols = col_end - col_start`) of
/// `C[m, ldc] = A[m, k] @ (i8_to_f32(B_q8[cols, k]))^T` directly in NEON
/// registers with exact FP32 accumulation and zero `w_tile` memory traffic.
///
/// # Safety
/// Caller must ensure `neon` is available (architectural on `aarch64`),
/// `col_start <= col_end <= ldc`, `a.len() >= m * k`, `b_raw.len() == cols * k`,
/// and `c_ptr` points to at least `m * ldc` writable `f32`s whose columns
/// `col_start..col_end` are exclusively owned by this call across rows `0..m`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_nt_q8_cols_neon(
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
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), cols * k);
    if k == 0 {
        for i in 0..m {
            for local_j in 0..cols {
                // SAFETY: `col_start + local_j < col_end <= ldc`.
                unsafe {
                    *c_ptr.add(i * ldc + col_start + local_j) = 0.0;
                }
            }
        }
        return;
    }

    let a_base = a.as_ptr();
    let b_base = b_raw.as_ptr().cast::<i8>();
    let k16 = k & !15;

    let mut local_j = 0usize;
    while local_j + 4 <= cols {
        let out_col = col_start + local_j;
        // SAFETY: `local_j + 3 < cols` and `b_raw.len() == cols * k`.
        let (b0, b1, b2, b3) = unsafe {
            (
                b_base.add(local_j * k),
                b_base.add((local_j + 1) * k),
                b_base.add((local_j + 2) * k),
                b_base.add((local_j + 3) * k),
            )
        };

        let mut i = 0usize;
        // `2×4` micro-kernel (`2` rows of `A` × `4` rows of `B_q8`, 22/32 NEON regs).
        while i + 2 <= m {
            // SAFETY: `i + 1 < m`, `out_col + 3 < col_end <= ldc`, `k16 <= k`.
            unsafe {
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

                let mut p = 0usize;
                while p < k16 {
                    let a0_0 = vld1q_f32(a0.add(p));
                    let a0_1 = vld1q_f32(a0.add(p + 4));
                    let a0_2 = vld1q_f32(a0.add(p + 8));
                    let a0_3 = vld1q_f32(a0.add(p + 12));

                    let a1_0 = vld1q_f32(a1.add(p));
                    let a1_1 = vld1q_f32(a1.add(p + 4));
                    let a1_2 = vld1q_f32(a1.add(p + 8));
                    let a1_3 = vld1q_f32(a1.add(p + 12));

                    let r0 = vld1q_s8(b0.add(p));
                    let lo0 = vmovl_s8(vget_low_s8(r0));
                    let hi0 = vmovl_s8(vget_high_s8(r0));
                    let bf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0)));
                    let bf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0)));
                    let bf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0)));
                    let bf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0)));
                    c00 = vfmaq_f32(vfmaq_f32(c00, a0_0, bf0), a0_1, bf1);
                    c00 = vfmaq_f32(vfmaq_f32(c00, a0_2, bf2), a0_3, bf3);
                    c10 = vfmaq_f32(vfmaq_f32(c10, a1_0, bf0), a1_1, bf1);
                    c10 = vfmaq_f32(vfmaq_f32(c10, a1_2, bf2), a1_3, bf3);

                    let r1 = vld1q_s8(b1.add(p));
                    let lo1 = vmovl_s8(vget_low_s8(r1));
                    let hi1 = vmovl_s8(vget_high_s8(r1));
                    let bf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1)));
                    let bf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1)));
                    let bf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1)));
                    let bf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1)));
                    c01 = vfmaq_f32(vfmaq_f32(c01, a0_0, bf0), a0_1, bf1);
                    c01 = vfmaq_f32(vfmaq_f32(c01, a0_2, bf2), a0_3, bf3);
                    c11 = vfmaq_f32(vfmaq_f32(c11, a1_0, bf0), a1_1, bf1);
                    c11 = vfmaq_f32(vfmaq_f32(c11, a1_2, bf2), a1_3, bf3);

                    let r2 = vld1q_s8(b2.add(p));
                    let lo2 = vmovl_s8(vget_low_s8(r2));
                    let hi2 = vmovl_s8(vget_high_s8(r2));
                    let bf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo2)));
                    let bf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo2)));
                    let bf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi2)));
                    let bf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi2)));
                    c02 = vfmaq_f32(vfmaq_f32(c02, a0_0, bf0), a0_1, bf1);
                    c02 = vfmaq_f32(vfmaq_f32(c02, a0_2, bf2), a0_3, bf3);
                    c12 = vfmaq_f32(vfmaq_f32(c12, a1_0, bf0), a1_1, bf1);
                    c12 = vfmaq_f32(vfmaq_f32(c12, a1_2, bf2), a1_3, bf3);

                    let r3 = vld1q_s8(b3.add(p));
                    let lo3 = vmovl_s8(vget_low_s8(r3));
                    let hi3 = vmovl_s8(vget_high_s8(r3));
                    let bf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo3)));
                    let bf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo3)));
                    let bf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi3)));
                    let bf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi3)));
                    c03 = vfmaq_f32(vfmaq_f32(c03, a0_0, bf0), a0_1, bf1);
                    c03 = vfmaq_f32(vfmaq_f32(c03, a0_2, bf2), a0_3, bf3);
                    c13 = vfmaq_f32(vfmaq_f32(c13, a1_0, bf0), a1_1, bf1);
                    c13 = vfmaq_f32(vfmaq_f32(c13, a1_2, bf2), a1_3, bf3);

                    p += 16;
                }

                let (mut s00, mut s01, mut s02, mut s03) = (
                    vaddvq_f32(c00),
                    vaddvq_f32(c01),
                    vaddvq_f32(c02),
                    vaddvq_f32(c03),
                );
                let (mut s10, mut s11, mut s12, mut s13) = (
                    vaddvq_f32(c10),
                    vaddvq_f32(c11),
                    vaddvq_f32(c12),
                    vaddvq_f32(c13),
                );
                while p < k {
                    let x0 = *a0.add(p);
                    let x1 = *a1.add(p);
                    let (y0, y1, y2, y3) = (
                        f32::from(*b0.add(p)),
                        f32::from(*b1.add(p)),
                        f32::from(*b2.add(p)),
                        f32::from(*b3.add(p)),
                    );
                    s00 += x0 * y0;
                    s01 += x0 * y1;
                    s02 += x0 * y2;
                    s03 += x0 * y3;
                    s10 += x1 * y0;
                    s11 += x1 * y1;
                    s12 += x1 * y2;
                    s13 += x1 * y3;
                    p += 1;
                }

                let dst0 = c_ptr.add(i * ldc + out_col);
                *dst0 = s00;
                *dst0.add(1) = s01;
                *dst0.add(2) = s02;
                *dst0.add(3) = s03;

                let dst1 = c_ptr.add((i + 1) * ldc + out_col);
                *dst1 = s10;
                *dst1.add(1) = s11;
                *dst1.add(2) = s12;
                *dst1.add(3) = s13;
            }
            i += 2;
        }

        // `1×4` tail when `m` is odd.
        if i < m {
            // SAFETY: `i < m`, `out_col + 3 < col_end <= ldc`, `k16 <= k`.
            unsafe {
                let a0 = a_base.add(i * k);
                let mut c00 = vdupq_n_f32(0.0);
                let mut c01 = vdupq_n_f32(0.0);
                let mut c02 = vdupq_n_f32(0.0);
                let mut c03 = vdupq_n_f32(0.0);

                let mut p = 0usize;
                while p < k16 {
                    let a0_0 = vld1q_f32(a0.add(p));
                    let a0_1 = vld1q_f32(a0.add(p + 4));
                    let a0_2 = vld1q_f32(a0.add(p + 8));
                    let a0_3 = vld1q_f32(a0.add(p + 12));

                    let r0 = vld1q_s8(b0.add(p));
                    let lo0 = vmovl_s8(vget_low_s8(r0));
                    let hi0 = vmovl_s8(vget_high_s8(r0));
                    c00 = vfmaq_f32(
                        vfmaq_f32(c00, a0_0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0)))),
                        a0_1,
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))),
                    );
                    c00 = vfmaq_f32(
                        vfmaq_f32(c00, a0_2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0)))),
                        a0_3,
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))),
                    );

                    let r1 = vld1q_s8(b1.add(p));
                    let lo1 = vmovl_s8(vget_low_s8(r1));
                    let hi1 = vmovl_s8(vget_high_s8(r1));
                    c01 = vfmaq_f32(
                        vfmaq_f32(c01, a0_0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1)))),
                        a0_1,
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))),
                    );
                    c01 = vfmaq_f32(
                        vfmaq_f32(c01, a0_2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1)))),
                        a0_3,
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))),
                    );

                    let r2 = vld1q_s8(b2.add(p));
                    let lo2 = vmovl_s8(vget_low_s8(r2));
                    let hi2 = vmovl_s8(vget_high_s8(r2));
                    c02 = vfmaq_f32(
                        vfmaq_f32(c02, a0_0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo2)))),
                        a0_1,
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo2))),
                    );
                    c02 = vfmaq_f32(
                        vfmaq_f32(c02, a0_2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi2)))),
                        a0_3,
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi2))),
                    );

                    let r3 = vld1q_s8(b3.add(p));
                    let lo3 = vmovl_s8(vget_low_s8(r3));
                    let hi3 = vmovl_s8(vget_high_s8(r3));
                    c03 = vfmaq_f32(
                        vfmaq_f32(c03, a0_0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo3)))),
                        a0_1,
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo3))),
                    );
                    c03 = vfmaq_f32(
                        vfmaq_f32(c03, a0_2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi3)))),
                        a0_3,
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi3))),
                    );

                    p += 16;
                }

                let (mut s00, mut s01, mut s02, mut s03) = (
                    vaddvq_f32(c00),
                    vaddvq_f32(c01),
                    vaddvq_f32(c02),
                    vaddvq_f32(c03),
                );
                while p < k {
                    let x0 = *a0.add(p);
                    s00 += x0 * f32::from(*b0.add(p));
                    s01 += x0 * f32::from(*b1.add(p));
                    s02 += x0 * f32::from(*b2.add(p));
                    s03 += x0 * f32::from(*b3.add(p));
                    p += 1;
                }

                let dst0 = c_ptr.add(i * ldc + out_col);
                *dst0 = s00;
                *dst0.add(1) = s01;
                *dst0.add(2) = s02;
                *dst0.add(3) = s03;
            }
        }

        local_j += 4;
    }

    // Remaining `1..=3` output columns when `cols % 4 != 0`.
    while local_j < cols {
        let out_col = col_start + local_j;
        // SAFETY: `local_j < cols` and `out_col < col_end <= ldc`.
        unsafe {
            let b0 = b_base.add(local_j * k);
            for i in 0..m {
                let a0 = a_base.add(i * k);
                let mut c00 = vdupq_n_f32(0.0);
                let mut p = 0usize;
                while p < k16 {
                    let r0 = vld1q_s8(b0.add(p));
                    let lo0 = vmovl_s8(vget_low_s8(r0));
                    let hi0 = vmovl_s8(vget_high_s8(r0));
                    c00 = vfmaq_f32(
                        vfmaq_f32(
                            c00,
                            vld1q_f32(a0.add(p)),
                            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),
                        ),
                        vld1q_f32(a0.add(p + 4)),
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))),
                    );
                    c00 = vfmaq_f32(
                        vfmaq_f32(
                            c00,
                            vld1q_f32(a0.add(p + 8)),
                            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),
                        ),
                        vld1q_f32(a0.add(p + 12)),
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))),
                    );
                    p += 16;
                }
                let mut s00 = vaddvq_f32(c00);
                while p < k {
                    s00 += *a0.add(p) * f32::from(*b0.add(p));
                    p += 1;
                }
                *c_ptr.add(i * ldc + out_col) = s00;
            }
        }
        local_j += 1;
    }
}

/// Full-width `C[m, n] = A[m, k] @ (i8_to_f32(B_q8[n, k]))^T` via in-register
/// NEON FP32 FMAs.
///
/// # Safety
/// Caller must ensure `neon` is available (architectural on `aarch64`).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn sgemm_nt_q8_neon(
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
        sgemm_nt_q8_cols_neon(m, 0, n, n, k, a, b_raw, c.as_mut_ptr());
    }
}

/// Branchless fast IEEE-754 binary16 -> binary32 scale decoder for validated
/// non-negative finite block scales (`exp in 0..31`), inlined directly inside
/// NEON loops so zero cross-module calls or register spills occur.
#[inline(always)]
fn f16_scale_inline(lo: u8, hi: u8) -> f32 {
    let h = u32::from(u16::from_le_bytes([lo, hi]));
    let shifted = h << 13;
    if h >= 0x0400 {
        f32::from_bits(shifted + 0x3800_0000)
    } else {
        f32::from_bits(shifted | 0x3880_0000) - f32::from_bits(0x3880_0000)
    }
}

/// Branchless 4-lane SIMD IEEE-754 binary16 -> binary32 decoder for validated
/// non-negative finite block scales (`0..=0x7BFF`), exact to 0 ULPs across zero,
/// subnormal, and normal scales with zero branches.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn decode_4_f16_scales_neon(h0: u16, h1: u16, h2: u16, h3: u16) -> float32x4_t {
    let packed =
        u64::from(h0) | (u64::from(h1) << 16) | (u64::from(h2) << 32) | (u64::from(h3) << 48);
    let h32 = vmovl_u16(vcreate_u16(packed));
    let shifted = vshlq_n_u32::<13>(h32);
    let norm = vreinterpretq_f32_u32(vaddq_u32(shifted, vdupq_n_u32(0x3800_0000)));
    let sub_magic = vdupq_n_u32(0x3880_0000);
    let sub = vsubq_f32(
        vreinterpretq_f32_u32(vorrq_u32(shifted, sub_magic)),
        vreinterpretq_f32_u32(sub_magic),
    );
    let is_norm = vcgeq_u32(h32, vdupq_n_u32(0x0400));
    vbslq_f32(is_norm, norm, sub)
}

/// ARM64 NEON vectorized Q4_0 block-32 unpacker (`18` bytes -> `32` `f32`s),
/// unrolled 4 blocks (`128` `f32`s) per iteration with SIMD `f16` scale decoding.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_q4_0_to_f32_neon(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    assert!(cols > 0 && cols.is_multiple_of(Q4_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q4_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q4_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    // SAFETY: NEON is architectural on `aarch64`; `src` has `total_blocks * 18`
    // bytes and `dst` has `total_blocks * 32` `f32`s.
    unsafe {
        let mask_0f = vdupq_n_u8(0x0F);
        let eight_s8 = vdupq_n_s8(8);
        let mut sptr = src.as_ptr();
        let mut dptr = dst.as_mut_ptr();
        let mut blk = 0usize;

        macro_rules! unpack_one_q4_lane {
            ($sp:expr, $dp:expr, $scales:expr, $lane:tt) => {{
                let raw = vld1q_u8(($sp).add(2));
                let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight_s8);
                let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight_s8);
                let lo0 = vmovl_s8(vget_low_s8(lo_s8));
                let lo1 = vmovl_s8(vget_high_s8(lo_s8));
                let hi0 = vmovl_s8(vget_low_s8(hi_s8));
                let hi1 = vmovl_s8(vget_high_s8(hi_s8));
                vst1q_f32(
                    $dp,
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(4),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(8),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(12),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(16),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(20),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(24),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(28),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), $scales),
                );
            }};
        }

        while blk + 4 <= total_blocks {
            let h0 = u16::from_le_bytes([*sptr, *sptr.add(1)]);
            let h1 = u16::from_le_bytes([*sptr.add(18), *sptr.add(19)]);
            let h2 = u16::from_le_bytes([*sptr.add(36), *sptr.add(37)]);
            let h3 = u16::from_le_bytes([*sptr.add(54), *sptr.add(55)]);
            let scales = decode_4_f16_scales_neon(h0, h1, h2, h3);

            unpack_one_q4_lane!(sptr, dptr, scales, 0);
            unpack_one_q4_lane!(sptr.add(18), dptr.add(32), scales, 1);
            unpack_one_q4_lane!(sptr.add(36), dptr.add(64), scales, 2);
            unpack_one_q4_lane!(sptr.add(54), dptr.add(96), scales, 3);

            sptr = sptr.add(4 * Q4_BLOCK_BYTES);
            dptr = dptr.add(4 * Q4_BLOCK_ELEMS);
            blk += 4;
        }

        while blk < total_blocks {
            let scale = f16_scale_inline(*sptr, *sptr.add(1));
            let vscale = vdupq_n_f32(scale);
            let raw = vld1q_u8(sptr.add(2));
            let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight_s8);
            let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight_s8);

            let lo0 = vmovl_s8(vget_low_s8(lo_s8));
            let lo1 = vmovl_s8(vget_high_s8(lo_s8));
            let hi0 = vmovl_s8(vget_low_s8(hi_s8));
            let hi1 = vmovl_s8(vget_high_s8(hi_s8));

            vst1q_f32(
                dptr,
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vscale),
            );
            vst1q_f32(
                dptr.add(4),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vscale),
            );
            vst1q_f32(
                dptr.add(8),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vscale),
            );
            vst1q_f32(
                dptr.add(12),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vscale),
            );
            vst1q_f32(
                dptr.add(16),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vscale),
            );
            vst1q_f32(
                dptr.add(20),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vscale),
            );
            vst1q_f32(
                dptr.add(24),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vscale),
            );
            vst1q_f32(
                dptr.add(28),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vscale),
            );
            sptr = sptr.add(Q4_BLOCK_BYTES);
            dptr = dptr.add(Q4_BLOCK_ELEMS);
            blk += 1;
        }
    }
}

/// ARM64 NEON vectorized Q5_0 block-32 unpacker (`22` bytes -> `32` `f32`s),
/// unrolled 4 blocks (`128` `f32`s) per iteration with SIMD `f16` scale decoding.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_q5_0_to_f32_neon(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    assert!(cols > 0 && cols.is_multiple_of(Q5_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q5_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q5_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    // SAFETY: NEON is architectural on `aarch64`; `src` has `total_blocks * 22`
    // bytes and `dst` has `total_blocks * 32` `f32`s.
    unsafe {
        let mask_0f = vdupq_n_u8(0x0F);
        let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
        let bit4_val = vdupq_n_u8(0x10);
        let sixteen_s8 = vdupq_n_s8(16);
        let mut sptr = src.as_ptr();
        let mut dptr = dst.as_mut_ptr();
        let mut blk = 0usize;

        macro_rules! unpack_one_q5_lane {
            ($sp:expr, $dp:expr, $scales:expr, $lane:tt) => {{
                let qh_lo = vcombine_u8(vdup_n_u8(*($sp).add(2)), vdup_n_u8(*($sp).add(3)));
                let qh_hi = vcombine_u8(vdup_n_u8(*($sp).add(4)), vdup_n_u8(*($sp).add(5)));
                let hi_bits_lo = vandq_u8(vtstq_u8(qh_lo, bit_mask), bit4_val);
                let hi_bits_hi = vandq_u8(vtstq_u8(qh_hi, bit_mask), bit4_val);

                let raw = vld1q_u8(($sp).add(6));
                let lo_u8 = vorrq_u8(vandq_u8(raw, mask_0f), hi_bits_lo);
                let hi_u8 = vorrq_u8(vshrq_n_u8::<4>(raw), hi_bits_hi);
                let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(lo_u8), sixteen_s8);
                let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(hi_u8), sixteen_s8);

                let lo0 = vmovl_s8(vget_low_s8(lo_s8));
                let lo1 = vmovl_s8(vget_high_s8(lo_s8));
                let hi0 = vmovl_s8(vget_low_s8(hi_s8));
                let hi1 = vmovl_s8(vget_high_s8(hi_s8));

                vst1q_f32(
                    $dp,
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(4),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(8),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(12),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(16),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(20),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(24),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(28),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), $scales),
                );
            }};
        }

        while blk + 4 <= total_blocks {
            let h0 = u16::from_le_bytes([*sptr, *sptr.add(1)]);
            let h1 = u16::from_le_bytes([*sptr.add(22), *sptr.add(23)]);
            let h2 = u16::from_le_bytes([*sptr.add(44), *sptr.add(45)]);
            let h3 = u16::from_le_bytes([*sptr.add(66), *sptr.add(67)]);
            let scales = decode_4_f16_scales_neon(h0, h1, h2, h3);

            unpack_one_q5_lane!(sptr, dptr, scales, 0);
            unpack_one_q5_lane!(sptr.add(22), dptr.add(32), scales, 1);
            unpack_one_q5_lane!(sptr.add(44), dptr.add(64), scales, 2);
            unpack_one_q5_lane!(sptr.add(66), dptr.add(96), scales, 3);

            sptr = sptr.add(4 * Q5_BLOCK_BYTES);
            dptr = dptr.add(4 * Q5_BLOCK_ELEMS);
            blk += 4;
        }

        while blk < total_blocks {
            let scale = f16_scale_inline(*sptr, *sptr.add(1));
            let vscale = vdupq_n_f32(scale);
            let qh_lo = vcombine_u8(vdup_n_u8(*sptr.add(2)), vdup_n_u8(*sptr.add(3)));
            let qh_hi = vcombine_u8(vdup_n_u8(*sptr.add(4)), vdup_n_u8(*sptr.add(5)));
            let hi_bits_lo = vandq_u8(vtstq_u8(qh_lo, bit_mask), bit4_val);
            let hi_bits_hi = vandq_u8(vtstq_u8(qh_hi, bit_mask), bit4_val);

            let raw = vld1q_u8(sptr.add(6));
            let lo_u8 = vorrq_u8(vandq_u8(raw, mask_0f), hi_bits_lo);
            let hi_u8 = vorrq_u8(vshrq_n_u8::<4>(raw), hi_bits_hi);
            let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(lo_u8), sixteen_s8);
            let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(hi_u8), sixteen_s8);

            let lo0 = vmovl_s8(vget_low_s8(lo_s8));
            let lo1 = vmovl_s8(vget_high_s8(lo_s8));
            let hi0 = vmovl_s8(vget_low_s8(hi_s8));
            let hi1 = vmovl_s8(vget_high_s8(hi_s8));

            vst1q_f32(
                dptr,
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vscale),
            );
            vst1q_f32(
                dptr.add(4),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vscale),
            );
            vst1q_f32(
                dptr.add(8),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vscale),
            );
            vst1q_f32(
                dptr.add(12),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vscale),
            );
            vst1q_f32(
                dptr.add(16),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vscale),
            );
            vst1q_f32(
                dptr.add(20),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vscale),
            );
            vst1q_f32(
                dptr.add(24),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vscale),
            );
            vst1q_f32(
                dptr.add(28),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vscale),
            );
            sptr = sptr.add(Q5_BLOCK_BYTES);
            dptr = dptr.add(Q5_BLOCK_ELEMS);
            blk += 1;
        }
    }
}

/// ARM64 NEON vectorized Q6_0 block-32 unpacker (`26` bytes -> `32` `f32`s),
/// unrolled 4 blocks (`128` `f32`s) per iteration with branchless 4-lane SIMD
/// `f16` scale decoding and zero GPR->FPR transfers inside the loop.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_q6_0_to_f32_neon(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    assert!(cols > 0 && cols.is_multiple_of(Q6_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q6_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q6_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    const IDX_FIRST: [u8; 16] = [0, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF];
    const IDX_SECOND: [u8; 16] = [
        4, 5, 6, 0xFF, 7, 8, 9, 0xFF, 10, 11, 12, 0xFF, 13, 14, 15, 0xFF,
    ];

    // SAFETY: NEON is architectural on `aarch64`; `src` has `total_blocks * 26`
    // bytes (`add(2)` reads `[2..18]`, `add(10)` reads `[10..26]`, both within
    // each 26-byte block) and `dst` has `total_blocks * 32` `f32`s.
    unsafe {
        let idx0 = vld1q_u8(IDX_FIRST.as_ptr());
        let idx1 = vld1q_u8(IDX_SECOND.as_ptr());
        let mask6 = vdupq_n_u32(0x3F);
        let mut sptr = src.as_ptr();
        let mut dptr = dst.as_mut_ptr();
        let mut blk = 0usize;

        macro_rules! unpack_one_q6_lane {
            ($sp:expr, $dp:expr, $scales:expr, $biases:expr, $lane:tt) => {{
                let vbias = vdupq_laneq_f32::<$lane>($biases);
                let w0 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(($sp).add(2)), idx0));
                let f00 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vandq_u32(w0, mask6)),
                    $scales,
                );
                let f01 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w0), mask6)),
                    $scales,
                );
                let f02 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w0), mask6)),
                    $scales,
                );
                let f03 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vshrq_n_u32::<18>(w0)),
                    $scales,
                );
                vst4q_f32($dp, float32x4x4_t(f00, f01, f02, f03));

                let w1 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(($sp).add(10)), idx1));
                let f10 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vandq_u32(w1, mask6)),
                    $scales,
                );
                let f11 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w1), mask6)),
                    $scales,
                );
                let f12 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w1), mask6)),
                    $scales,
                );
                let f13 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vshrq_n_u32::<18>(w1)),
                    $scales,
                );
                vst4q_f32(($dp).add(16), float32x4x4_t(f10, f11, f12, f13));
            }};
        }

        while blk + 4 <= total_blocks {
            let h0 = u16::from_le_bytes([*sptr, *sptr.add(1)]);
            let h1 = u16::from_le_bytes([*sptr.add(26), *sptr.add(27)]);
            let h2 = u16::from_le_bytes([*sptr.add(52), *sptr.add(53)]);
            let h3 = u16::from_le_bytes([*sptr.add(78), *sptr.add(79)]);
            let scales = decode_4_f16_scales_neon(h0, h1, h2, h3);
            let biases = vmulq_n_f32(scales, -32.0);

            unpack_one_q6_lane!(sptr, dptr, scales, biases, 0);
            unpack_one_q6_lane!(sptr.add(26), dptr.add(32), scales, biases, 1);
            unpack_one_q6_lane!(sptr.add(52), dptr.add(64), scales, biases, 2);
            unpack_one_q6_lane!(sptr.add(78), dptr.add(96), scales, biases, 3);

            sptr = sptr.add(4 * Q6_BLOCK_BYTES);
            dptr = dptr.add(4 * Q6_BLOCK_ELEMS);
            blk += 4;
        }

        while blk < total_blocks {
            let scale = f16_scale_inline(*sptr, *sptr.add(1));
            let vscale = vdupq_n_f32(scale);
            let vbias = vdupq_n_f32(-32.0 * scale);

            let w0 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(sptr.add(2)), idx0));
            let f00 = vfmaq_f32(vbias, vcvtq_f32_u32(vandq_u32(w0, mask6)), vscale);
            let f01 = vfmaq_f32(
                vbias,
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w0), mask6)),
                vscale,
            );
            let f02 = vfmaq_f32(
                vbias,
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w0), mask6)),
                vscale,
            );
            let f03 = vfmaq_f32(vbias, vcvtq_f32_u32(vshrq_n_u32::<18>(w0)), vscale);
            vst4q_f32(dptr, float32x4x4_t(f00, f01, f02, f03));

            let w1 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(sptr.add(10)), idx1));
            let f10 = vfmaq_f32(vbias, vcvtq_f32_u32(vandq_u32(w1, mask6)), vscale);
            let f11 = vfmaq_f32(
                vbias,
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w1), mask6)),
                vscale,
            );
            let f12 = vfmaq_f32(
                vbias,
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w1), mask6)),
                vscale,
            );
            let f13 = vfmaq_f32(vbias, vcvtq_f32_u32(vshrq_n_u32::<18>(w1)), vscale);
            vst4q_f32(dptr.add(16), float32x4x4_t(f10, f11, f12, f13));

            sptr = sptr.add(Q6_BLOCK_BYTES);
            dptr = dptr.add(Q6_BLOCK_ELEMS);
            blk += 1;
        }
    }
}

/// Fused in-register `aarch64` NEON `4×4` / `2×4` / `1×4` Q4_0 × FP32 GEMM
/// writing columns `col_start..col_end` of `C[m, ldc]` with zero `w_tile` traffic.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_nt_q4_cols_neon(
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
    assert!(k > 0 && k.is_multiple_of(Q4_BLOCK_ELEMS));
    let n_blocks = k / Q4_BLOCK_ELEMS;
    let row_bytes = n_blocks * Q4_BLOCK_BYTES;
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), cols * row_bytes);

    let a_base = a.as_ptr();
    let b_base = b_raw.as_ptr();

    // SAFETY: NEON is architectural on `aarch64`; bounds verified above.
    unsafe {
        let mask_0f = vdupq_n_u8(0x0F);
        let eight_s8 = vdupq_n_s8(8);

        let mut local_j = 0usize;
        while local_j + 4 <= cols {
            let out_col = col_start + local_j;
            let b0 = b_base.add(local_j * row_bytes);
            let b1 = b_base.add((local_j + 1) * row_bytes);
            let b2 = b_base.add((local_j + 2) * row_bytes);
            let b3 = b_base.add((local_j + 3) * row_bytes);

            let mut i = 0usize;
            // `4×4` micro-kernel: unpacks each Q4_0 block ONCE across 4 rows of `A`.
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
                    let boff = blk * Q4_BLOCK_BYTES;

                    macro_rules! accum_q4_4rows {
                        ($bp:expr, $r0:ident, $r1:ident, $r2:ident, $r3:ident) => {{
                            let ptr = $bp.add(boff);
                            let sc = f16_scale_inline(*ptr, *ptr.add(1));
                            let raw = vld1q_u8(ptr.add(2));
                            let lo_s8 =
                                vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight_s8);
                            let hi_s8 =
                                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight_s8);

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

                    accum_q4_4rows!(b0, c00, c10, c20, c30);
                    accum_q4_4rows!(b1, c01, c11, c21, c31);
                    accum_q4_4rows!(b2, c02, c12, c22, c32);
                    accum_q4_4rows!(b3, c03, c13, c23, c33);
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
                    let boff = blk * Q4_BLOCK_BYTES;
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

                    macro_rules! accum_q4_col {
                        ($bp:expr, $c0:ident, $c1:ident) => {{
                            let ptr = $bp.add(boff);
                            let sc = f16_scale_inline(*ptr, *ptr.add(1));
                            let raw = vld1q_u8(ptr.add(2));
                            let lo_s8 =
                                vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight_s8);
                            let hi_s8 =
                                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight_s8);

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

                    accum_q4_col!(b0, c00, c10);
                    accum_q4_col!(b1, c01, c11);
                    accum_q4_col!(b2, c02, c12);
                    accum_q4_col!(b3, c03, c13);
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
                    let boff = blk * Q4_BLOCK_BYTES;
                    let a0_0 = vld1q_f32(a0.add(p));
                    let a0_1 = vld1q_f32(a0.add(p + 4));
                    let a0_2 = vld1q_f32(a0.add(p + 8));
                    let a0_3 = vld1q_f32(a0.add(p + 12));
                    let a0_4 = vld1q_f32(a0.add(p + 16));
                    let a0_5 = vld1q_f32(a0.add(p + 20));
                    let a0_6 = vld1q_f32(a0.add(p + 24));
                    let a0_7 = vld1q_f32(a0.add(p + 28));

                    macro_rules! accum_q4_1row {
                        ($bp:expr, $c0:ident) => {{
                            let ptr = $bp.add(boff);
                            let sc = f16_scale_inline(*ptr, *ptr.add(1));
                            let raw = vld1q_u8(ptr.add(2));
                            let lo_s8 =
                                vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight_s8);
                            let hi_s8 =
                                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight_s8);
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

                    accum_q4_1row!(b0, c00);
                    accum_q4_1row!(b1, c01);
                    accum_q4_1row!(b2, c02);
                    accum_q4_1row!(b3, c03);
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
                    let ptr = b0.add(blk * Q4_BLOCK_BYTES);
                    let sc = f16_scale_inline(*ptr, *ptr.add(1));
                    let raw = vld1q_u8(ptr.add(2));
                    let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight_s8);
                    let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight_s8);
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
pub(crate) unsafe fn sgemm_nt_q4_neon(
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
        sgemm_nt_q4_cols_neon(m, 0, n, n, k, a, b_raw, c.as_mut_ptr());
    }
}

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

    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    let a_base = a.as_ptr();
    let b_base = b_raw.as_ptr();

    // SAFETY: NEON is architectural on `aarch64`; bounds verified above.
    unsafe {
        let mask_0f = vdupq_n_u8(0x0F);
        let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
        let bit4_val = vdupq_n_u8(0x10);
        let sixteen_s8 = vdupq_n_s8(16);

        let mut local_j = 0usize;
        while local_j + 4 <= cols {
            let out_col = col_start + local_j;
            let b0 = b_base.add(local_j * row_bytes);
            let b1 = b_base.add((local_j + 1) * row_bytes);
            let b2 = b_base.add((local_j + 2) * row_bytes);
            let b3 = b_base.add((local_j + 3) * row_bytes);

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

    const IDX_FIRST: [u8; 16] = [0, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF];
    const IDX_SECOND: [u8; 16] = [
        4, 5, 6, 0xFF, 7, 8, 9, 0xFF, 10, 11, 12, 0xFF, 13, 14, 15, 0xFF,
    ];

    let a_base = a.as_ptr();
    let b_base = b_raw.as_ptr();

    // SAFETY: NEON is architectural on `aarch64`; bounds verified above.
    unsafe {
        let idx0 = vld1q_u8(IDX_FIRST.as_ptr());
        let idx1 = vld1q_u8(IDX_SECOND.as_ptr());
        let mask6 = vdupq_n_u32(0x3F);
        let bias32 = vdupq_n_f32(32.0);

        let mut local_j = 0usize;
        while local_j + 4 <= cols {
            let out_col = col_start + local_j;
            let b0 = b_base.add(local_j * row_bytes);
            let b1 = b_base.add((local_j + 1) * row_bytes);
            let b2 = b_base.add((local_j + 2) * row_bytes);
            let b3 = b_base.add((local_j + 3) * row_bytes);

            let mut i = 0usize;
            // `4×4` micro-kernel (`29/32` NEON registers, zero spills: unpacks each
            // 26-byte Q6_0 block from DRAM once across 4 L1d-resident rows of `A`).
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
                            let w = vreinterpretq_u32_u8(vqtbl1q_u8(
                                vld1q_u8(($ptr).add($byte_off)),
                                $idx,
                            ));
                            let bf0 = vsubq_f32(vcvtq_f32_u32(vandq_u32(w, mask6)), bias32);
                            let bf1 = vsubq_f32(
                                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w), mask6)),
                                bias32,
                            );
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
                            let w0 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(($ptr).add(2)), idx0));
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

// ============================================================================
// Architectural NEON kernels for non-macOS `aarch64` targets (Linux ARM64 &
// Windows ARM64 without `cblas`), eliminating all scalar pure-Rust fallbacks.
// ============================================================================

#[cfg(any(not(target_os = "macos"), test))]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_i8_to_f32_neon(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    let s_ptr = src.as_ptr().cast::<i8>();
    let d_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == src.len() == dst.len()`.
        unsafe {
            let v8 = vld1q_s8(s_ptr.add(i));
            let lo16 = vmovl_s8(vget_low_s8(v8));
            let hi16 = vmovl_s8(vget_high_s8(v8));
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
            let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
            let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
            vst1q_f32(d_ptr.add(i), f0);
            vst1q_f32(d_ptr.add(i + 4), f1);
            vst1q_f32(d_ptr.add(i + 8), f2);
            vst1q_f32(d_ptr.add(i + 12), f3);
        }
        i += 16;
    }
    while i < n {
        dst[i] = f32::from(src[i] as i8);
        i += 1;
    }
}

#[cfg(any(not(target_os = "macos"), test))]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vmul_f32_neon(a: &[f32], b: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut j = 0usize;
    while j + 4 <= n {
        // SAFETY: `j + 4 <= n`.
        unsafe {
            vst1q_f32(
                d_ptr.add(j),
                vmulq_f32(vld1q_f32(a_ptr.add(j)), vld1q_f32(b_ptr.add(j))),
            );
        }
        j += 4;
    }
    while j < n {
        dst[j] = a[j] * b[j];
        j += 1;
    }
}

#[cfg(any(not(target_os = "macos"), test))]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vmul_inplace_f32_neon(dst: &mut [f32], scales: &[f32]) {
    let n = dst.len();
    assert_eq!(scales.len(), n);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = scales.as_ptr();
    let mut j = 0usize;
    while j + 4 <= n {
        // SAFETY: `j + 4 <= n`.
        unsafe {
            vst1q_f32(
                d_ptr.add(j),
                vmulq_f32(vld1q_f32(d_ptr.add(j)), vld1q_f32(s_ptr.add(j))),
            );
        }
        j += 4;
    }
    while j < n {
        dst[j] *= scales[j];
        j += 1;
    }
}

#[cfg(any(not(target_os = "macos"), test))]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vma_inplace_f32_neon(dst: &mut [f32], scales: &[f32], biases: &[f32]) {
    let n = dst.len();
    assert_eq!(scales.len(), n);
    assert_eq!(biases.len(), n);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = scales.as_ptr();
    let b_ptr = biases.as_ptr();
    let mut j = 0usize;
    while j + 4 <= n {
        // SAFETY: `j + 4 <= n`.
        unsafe {
            let vd = vld1q_f32(d_ptr.add(j));
            let vs = vld1q_f32(s_ptr.add(j));
            let vb = vld1q_f32(b_ptr.add(j));
            vst1q_f32(d_ptr.add(j), vfmaq_f32(vb, vd, vs));
        }
        j += 4;
    }
    while j < n {
        dst[j] = dst[j].mul_add(scales[j], biases[j]);
        j += 1;
    }
}

#[cfg(any(not(target_os = "macos"), test))]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vma_f32_neon(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut j = 0usize;
    while j + 4 <= n {
        // SAFETY: `j + 4 <= n`.
        unsafe {
            let va = vld1q_f32(a_ptr.add(j));
            let vb = vld1q_f32(b_ptr.add(j));
            let vc = vld1q_f32(c_ptr.add(j));
            vst1q_f32(d_ptr.add(j), vfmaq_f32(vc, va, vb));
        }
        j += 4;
    }
    while j < n {
        dst[j] = a[j].mul_add(b[j], c[j]);
        j += 1;
    }
}

#[cfg(any(all(not(target_os = "macos"), not(feature = "cblas")), test))]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn sgemm_nt_neon(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    assert!(a.len() >= m * k);
    assert!(b.len() >= n * k);
    assert!(c.len() >= m * n);

    let a_base = a.as_ptr();
    let b_base = b.as_ptr();
    let c_base = c.as_mut_ptr();
    let k4 = k & !3;

    let mut j = 0usize;
    while j + 4 <= n {
        // SAFETY: `j + 3 < n` and `b.len() >= n * k`.
        let (b0, b1, b2, b3) = unsafe {
            (
                b_base.add(j * k),
                b_base.add((j + 1) * k),
                b_base.add((j + 2) * k),
                b_base.add((j + 3) * k),
            )
        };
        let mut i = 0usize;
        while i + 2 <= m {
            // SAFETY: `i + 1 < m`, `j + 3 < n`, and `k4 <= k`.
            unsafe {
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

                let mut p = 0usize;
                while p < k4 {
                    let va0 = vld1q_f32(a0.add(p));
                    let va1 = vld1q_f32(a1.add(p));
                    let vb0 = vld1q_f32(b0.add(p));
                    let vb1 = vld1q_f32(b1.add(p));
                    let vb2 = vld1q_f32(b2.add(p));
                    let vb3 = vld1q_f32(b3.add(p));
                    c00 = vfmaq_f32(c00, va0, vb0);
                    c01 = vfmaq_f32(c01, va0, vb1);
                    c02 = vfmaq_f32(c02, va0, vb2);
                    c03 = vfmaq_f32(c03, va0, vb3);
                    c10 = vfmaq_f32(c10, va1, vb0);
                    c11 = vfmaq_f32(c11, va1, vb1);
                    c12 = vfmaq_f32(c12, va1, vb2);
                    c13 = vfmaq_f32(c13, va1, vb3);
                    p += 4;
                }
                let (mut s00, mut s01, mut s02, mut s03) = (
                    vaddvq_f32(c00),
                    vaddvq_f32(c01),
                    vaddvq_f32(c02),
                    vaddvq_f32(c03),
                );
                let (mut s10, mut s11, mut s12, mut s13) = (
                    vaddvq_f32(c10),
                    vaddvq_f32(c11),
                    vaddvq_f32(c12),
                    vaddvq_f32(c13),
                );
                while p < k {
                    let x0 = *a0.add(p);
                    let x1 = *a1.add(p);
                    let (y0, y1, y2, y3) = (*b0.add(p), *b1.add(p), *b2.add(p), *b3.add(p));
                    s00 += x0 * y0;
                    s01 += x0 * y1;
                    s02 += x0 * y2;
                    s03 += x0 * y3;
                    s10 += x1 * y0;
                    s11 += x1 * y1;
                    s12 += x1 * y2;
                    s13 += x1 * y3;
                    p += 1;
                }
                let d0 = c_base.add(i * n + j);
                *d0 = s00;
                *d0.add(1) = s01;
                *d0.add(2) = s02;
                *d0.add(3) = s03;
                let d1 = c_base.add((i + 1) * n + j);
                *d1 = s10;
                *d1.add(1) = s11;
                *d1.add(2) = s12;
                *d1.add(3) = s13;
            }
            i += 2;
        }
        if i < m {
            // SAFETY: `i < m` and `j + 3 < n`.
            unsafe {
                let a0 = a_base.add(i * k);
                let mut c00 = vdupq_n_f32(0.0);
                let mut c01 = vdupq_n_f32(0.0);
                let mut c02 = vdupq_n_f32(0.0);
                let mut c03 = vdupq_n_f32(0.0);
                let mut p = 0usize;
                while p < k4 {
                    let va0 = vld1q_f32(a0.add(p));
                    c00 = vfmaq_f32(c00, va0, vld1q_f32(b0.add(p)));
                    c01 = vfmaq_f32(c01, va0, vld1q_f32(b1.add(p)));
                    c02 = vfmaq_f32(c02, va0, vld1q_f32(b2.add(p)));
                    c03 = vfmaq_f32(c03, va0, vld1q_f32(b3.add(p)));
                    p += 4;
                }
                let (mut s00, mut s01, mut s02, mut s03) = (
                    vaddvq_f32(c00),
                    vaddvq_f32(c01),
                    vaddvq_f32(c02),
                    vaddvq_f32(c03),
                );
                while p < k {
                    let x0 = *a0.add(p);
                    s00 += x0 * *b0.add(p);
                    s01 += x0 * *b1.add(p);
                    s02 += x0 * *b2.add(p);
                    s03 += x0 * *b3.add(p);
                    p += 1;
                }
                let d0 = c_base.add(i * n + j);
                *d0 = s00;
                *d0.add(1) = s01;
                *d0.add(2) = s02;
                *d0.add(3) = s03;
            }
        }
        j += 4;
    }
    while j < n {
        // SAFETY: `j < n`.
        unsafe {
            let b0 = b_base.add(j * k);
            for i in 0..m {
                let a0 = a_base.add(i * k);
                let mut c00 = vdupq_n_f32(0.0);
                let mut p = 0usize;
                while p < k4 {
                    c00 = vfmaq_f32(c00, vld1q_f32(a0.add(p)), vld1q_f32(b0.add(p)));
                    p += 4;
                }
                let mut s = vaddvq_f32(c00);
                while p < k {
                    s += *a0.add(p) * *b0.add(p);
                    p += 1;
                }
                *c_base.add(i * n + j) = s;
            }
        }
        j += 1;
    }
}
