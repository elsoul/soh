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
    vaddvq_f32, vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vget_high_s16, vget_high_s8, vget_low_s16,
    vget_low_s8, vld1q_f32, vld1q_s8, vmovl_s16, vmovl_s8,
};

#[cfg(any(not(target_os = "macos"), test))]
use core::arch::aarch64::{vmulq_f32, vst1q_f32};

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
