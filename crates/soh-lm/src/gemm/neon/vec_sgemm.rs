//! Architectural NEON vector arithmetic and `FP32` `SGEMM` kernels for
//! non-macOS `aarch64` targets (Linux ARM64 & Windows ARM64 without `cblas`).

#[cfg(any(all(not(target_os = "macos"), not(feature = "cblas")), test))]
use core::arch::aarch64::{vaddvq_f32, vdupq_n_f32};
use core::arch::aarch64::{vfmaq_f32, vld1q_f32, vmulq_f32, vst1q_f32};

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
