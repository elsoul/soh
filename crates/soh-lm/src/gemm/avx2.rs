//! Zero-dependency runtime-dispatched `x86_64` AVX2+FMA kernels for non-macOS
//! builds. Every function here requires `avx2` + `fma` verified at runtime by
//! its caller and performs explicit slice bounds checks before any raw pointer
//! operation.

use core::arch::x86_64::{
    __m128i, _mm256_add_epi32, _mm256_and_si256, _mm256_broadcastsi128_si256, _mm256_castsi256_ps,
    _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32, _mm256_cvtps_epi32, _mm256_fmadd_ps,
    _mm256_fnmadd_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_mul_ps, _mm256_round_ps,
    _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi32, _mm256_setr_epi8, _mm256_setzero_ps,
    _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_srlv_epi32, _mm256_storeu_ps, _mm256_sub_ps,
    _mm_and_si128, _mm_cmpeq_epi8, _mm_loadl_epi64, _mm_loadu_si128, _mm_or_si128, _mm_set1_epi8,
    _mm_set_epi64x, _mm_setr_epi8, _mm_srli_epi16, _mm_srli_si128, _mm_sub_epi8, _MM_FROUND_NO_EXC,
    _MM_FROUND_TO_NEAREST_INT,
};

use crate::format::{
    Q4_BLOCK_BYTES, Q4_BLOCK_ELEMS, Q5_BLOCK_BYTES, Q5_BLOCK_ELEMS, Q6_BLOCK_BYTES, Q6_BLOCK_ELEMS,
};

#[cfg(not(feature = "cblas"))]
use core::arch::x86_64::{
    __m256, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32,
    _mm_movehl_ps, _mm_shuffle_ps,
};

/// 32-byte unrolled AVX2 signed `i8` (stored as `u8`) to `f32` unpacking + tail.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn unpack_i8_to_f32_avx2(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n == src.len() == dst.len()`, so four 8-byte
        // unaligned loads via `_mm_loadl_epi64` and four 8-float unaligned
        // stores via `_mm256_storeu_ps` are strictly in bounds.
        unsafe {
            let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                src_ptr.add(i).cast::<__m128i>(),
            )));
            let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                src_ptr.add(i + 8).cast::<__m128i>(),
            )));
            let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                src_ptr.add(i + 16).cast::<__m128i>(),
            )));
            let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                src_ptr.add(i + 24).cast::<__m128i>(),
            )));
            _mm256_storeu_ps(dst_ptr.add(i), v0);
            _mm256_storeu_ps(dst_ptr.add(i + 8), v1);
            _mm256_storeu_ps(dst_ptr.add(i + 16), v2);
            _mm256_storeu_ps(dst_ptr.add(i + 24), v3);
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n == src.len() == dst.len()`.
        unsafe {
            let v_i8 = _mm_loadl_epi64(src_ptr.add(i).cast::<__m128i>());
            let v_f32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_i8));
            _mm256_storeu_ps(dst_ptr.add(i), v_f32);
        }
        i += 8;
    }
    while i < n {
        dst[i] = f32::from(src[i] as i8);
        i += 1;
    }
}

/// 8-wide AVX2 multiply: `dst[j] = a[j] * b[j]`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn vmul_f32_avx2(a: &[f32], b: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n` and `a`, `b`, `dst` all have length `n`.
        unsafe {
            let va = _mm256_loadu_ps(a_ptr.add(j));
            let vb = _mm256_loadu_ps(b_ptr.add(j));
            let vd = _mm256_mul_ps(va, vb);
            _mm256_storeu_ps(d_ptr.add(j), vd);
        }
        j += 8;
    }
    while j < n {
        dst[j] = a[j] * b[j];
        j += 1;
    }
}

/// 8-wide AVX2 in-place multiply: `dst[j] *= scales[j]`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn vmul_inplace_f32_avx2(dst: &mut [f32], scales: &[f32]) {
    let n = dst.len();
    assert_eq!(scales.len(), n);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = scales.as_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n` and `dst`, `scales` both have length `n`.
        unsafe {
            let vd = _mm256_loadu_ps(d_ptr.add(j));
            let vs = _mm256_loadu_ps(s_ptr.add(j));
            _mm256_storeu_ps(d_ptr.add(j), _mm256_mul_ps(vd, vs));
        }
        j += 8;
    }
    while j < n {
        dst[j] *= scales[j];
        j += 1;
    }
}

/// 8-wide AVX2+FMA in-place fused multiply-add: `dst[j] = dst[j] * scales[j] + biases[j]`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn vma_inplace_f32_avx2(dst: &mut [f32], scales: &[f32], biases: &[f32]) {
    let n = dst.len();
    assert_eq!(scales.len(), n);
    assert_eq!(biases.len(), n);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = scales.as_ptr();
    let b_ptr = biases.as_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n` and `dst`, `scales`, `biases` all have length `n`.
        unsafe {
            let vd = _mm256_loadu_ps(d_ptr.add(j));
            let vs = _mm256_loadu_ps(s_ptr.add(j));
            let vb = _mm256_loadu_ps(b_ptr.add(j));
            _mm256_storeu_ps(d_ptr.add(j), _mm256_fmadd_ps(vd, vs, vb));
        }
        j += 8;
    }
    while j < n {
        dst[j] = dst[j].mul_add(scales[j], biases[j]);
        j += 1;
    }
}

/// 8-wide AVX2+FMA fused multiply-add: `dst[j] = a[j] * b[j] + c[j]`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn vma_f32_avx2(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n` and `a`, `b`, `c`, `dst` all have length `n`,
        // so `j..j + 8` is strictly in bounds for every slice; `_mm256_loadu_ps`
        // and `_mm256_storeu_ps` accept any `f32` alignment.
        unsafe {
            let va = _mm256_loadu_ps(a_ptr.add(j));
            let vb = _mm256_loadu_ps(b_ptr.add(j));
            let vc = _mm256_loadu_ps(c_ptr.add(j));
            let vd = _mm256_fmadd_ps(va, vb, vc);
            _mm256_storeu_ps(d_ptr.add(j), vd);
        }
        j += 8;
    }
    while j < n {
        dst[j] = a[j].mul_add(b[j], c[j]);
        j += 1;
    }
}

/// Register-only horizontal sum of 8 `f32` lanes in an AVX2 register
/// (avoids stack store-to-load forwarding stalls).
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum128 = _mm_add_ps(lo, hi);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_shuffle_ps::<0x55>(sum64, sum64);
    _mm_cvtss_f32(_mm_add_ss(sum64, hi32))
}

/// Computes columns `j..j+4` of `C[m, n]` from 4 contiguous rows of `B`
/// (`b0..b3`, each of length `k`) using a `3×4` register-blocked AVX2+FMA
/// micro-kernel (12 YMM accumulators + 3 `A` + 1 `B` = 16 YMM registers),
/// with `2×4` and `1×4` tails.
///
/// # Safety
/// Caller must ensure `avx2` + `fma` are enabled, `j + 4 <= n`, `k > 0`,
/// `a_ptr` points to at least `m * k` valid `f32`s, each `b*_ptr` points to
/// at least `k` valid `f32`s, and `c_ptr` points to a writable matrix of at
/// least `m * n` `f32`s whose columns `j..j+4` are exclusively owned by this
/// call for every row `0..m`.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_4rows_avx2(
    m: usize,
    n: usize,
    j: usize,
    k: usize,
    a_ptr: *const f32,
    b0_ptr: *const f32,
    b1_ptr: *const f32,
    b2_ptr: *const f32,
    b3_ptr: *const f32,
    c_ptr: *mut f32,
) {
    let k8 = k & !7;
    let mut i = 0usize;

    // 1a. `3×4` micro-kernel (3 rows of `A` × 4 rows of `B`).
    while i + 3 <= m {
        // SAFETY: `i + 2 < m`, `j + 3 < n`, and `k8 <= k`; every `p..p+8`
        // and scalar tail `p < k` load is strictly in bounds per contract.
        let sums = unsafe {
            let a0_ptr = a_ptr.add(i * k);
            let a1_ptr = a_ptr.add((i + 1) * k);
            let a2_ptr = a_ptr.add((i + 2) * k);
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c02 = _mm256_setzero_ps();
            let mut c03 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c12 = _mm256_setzero_ps();
            let mut c13 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c22 = _mm256_setzero_ps();
            let mut c23 = _mm256_setzero_ps();

            let mut p = 0usize;
            while p < k8 {
                let va0 = _mm256_loadu_ps(a0_ptr.add(p));
                let va1 = _mm256_loadu_ps(a1_ptr.add(p));
                let va2 = _mm256_loadu_ps(a2_ptr.add(p));

                let vb0 = _mm256_loadu_ps(b0_ptr.add(p));
                c00 = _mm256_fmadd_ps(va0, vb0, c00);
                c10 = _mm256_fmadd_ps(va1, vb0, c10);
                c20 = _mm256_fmadd_ps(va2, vb0, c20);

                let vb1 = _mm256_loadu_ps(b1_ptr.add(p));
                c01 = _mm256_fmadd_ps(va0, vb1, c01);
                c11 = _mm256_fmadd_ps(va1, vb1, c11);
                c21 = _mm256_fmadd_ps(va2, vb1, c21);

                let vb2 = _mm256_loadu_ps(b2_ptr.add(p));
                c02 = _mm256_fmadd_ps(va0, vb2, c02);
                c12 = _mm256_fmadd_ps(va1, vb2, c12);
                c22 = _mm256_fmadd_ps(va2, vb2, c22);

                let vb3 = _mm256_loadu_ps(b3_ptr.add(p));
                c03 = _mm256_fmadd_ps(va0, vb3, c03);
                c13 = _mm256_fmadd_ps(va1, vb3, c13);
                c23 = _mm256_fmadd_ps(va2, vb3, c23);

                p += 8;
            }

            let mut s = [
                hsum256(c00),
                hsum256(c01),
                hsum256(c02),
                hsum256(c03),
                hsum256(c10),
                hsum256(c11),
                hsum256(c12),
                hsum256(c13),
                hsum256(c20),
                hsum256(c21),
                hsum256(c22),
                hsum256(c23),
            ];

            while p < k {
                let a0s = *a0_ptr.add(p);
                let a1s = *a1_ptr.add(p);
                let a2s = *a2_ptr.add(p);
                let b0s = *b0_ptr.add(p);
                let b1s = *b1_ptr.add(p);
                let b2s = *b2_ptr.add(p);
                let b3s = *b3_ptr.add(p);
                s[0] = a0s.mul_add(b0s, s[0]);
                s[1] = a0s.mul_add(b1s, s[1]);
                s[2] = a0s.mul_add(b2s, s[2]);
                s[3] = a0s.mul_add(b3s, s[3]);
                s[4] = a1s.mul_add(b0s, s[4]);
                s[5] = a1s.mul_add(b1s, s[5]);
                s[6] = a1s.mul_add(b2s, s[6]);
                s[7] = a1s.mul_add(b3s, s[7]);
                s[8] = a2s.mul_add(b0s, s[8]);
                s[9] = a2s.mul_add(b1s, s[9]);
                s[10] = a2s.mul_add(b2s, s[10]);
                s[11] = a2s.mul_add(b3s, s[11]);
                p += 1;
            }
            s
        };
        // SAFETY: Caller guarantees `i + 2 < m`, `j + 3 < n`, and exclusive
        // write access to columns `j..j+4` of rows `i..i+3` in `c_ptr`.
        unsafe {
            let row0 = c_ptr.add(i * n + j);
            *row0 = sums[0];
            *row0.add(1) = sums[1];
            *row0.add(2) = sums[2];
            *row0.add(3) = sums[3];
            let row1 = c_ptr.add((i + 1) * n + j);
            *row1 = sums[4];
            *row1.add(1) = sums[5];
            *row1.add(2) = sums[6];
            *row1.add(3) = sums[7];
            let row2 = c_ptr.add((i + 2) * n + j);
            *row2 = sums[8];
            *row2.add(1) = sums[9];
            *row2.add(2) = sums[10];
            *row2.add(3) = sums[11];
        }
        i += 3;
    }

    // 1b. `2×4` tail.
    if i + 2 <= m {
        // SAFETY: `i + 1 < m`, `j + 3 < n`, and `k8 <= k`.
        let sums = unsafe {
            let a0_ptr = a_ptr.add(i * k);
            let a1_ptr = a_ptr.add((i + 1) * k);
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c02 = _mm256_setzero_ps();
            let mut c03 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c12 = _mm256_setzero_ps();
            let mut c13 = _mm256_setzero_ps();

            let mut p = 0usize;
            while p < k8 {
                let va0 = _mm256_loadu_ps(a0_ptr.add(p));
                let va1 = _mm256_loadu_ps(a1_ptr.add(p));

                let vb0 = _mm256_loadu_ps(b0_ptr.add(p));
                c00 = _mm256_fmadd_ps(va0, vb0, c00);
                c10 = _mm256_fmadd_ps(va1, vb0, c10);

                let vb1 = _mm256_loadu_ps(b1_ptr.add(p));
                c01 = _mm256_fmadd_ps(va0, vb1, c01);
                c11 = _mm256_fmadd_ps(va1, vb1, c11);

                let vb2 = _mm256_loadu_ps(b2_ptr.add(p));
                c02 = _mm256_fmadd_ps(va0, vb2, c02);
                c12 = _mm256_fmadd_ps(va1, vb2, c12);

                let vb3 = _mm256_loadu_ps(b3_ptr.add(p));
                c03 = _mm256_fmadd_ps(va0, vb3, c03);
                c13 = _mm256_fmadd_ps(va1, vb3, c13);

                p += 8;
            }

            let mut s = [
                hsum256(c00),
                hsum256(c01),
                hsum256(c02),
                hsum256(c03),
                hsum256(c10),
                hsum256(c11),
                hsum256(c12),
                hsum256(c13),
            ];

            while p < k {
                let a0s = *a0_ptr.add(p);
                let a1s = *a1_ptr.add(p);
                let b0s = *b0_ptr.add(p);
                let b1s = *b1_ptr.add(p);
                let b2s = *b2_ptr.add(p);
                let b3s = *b3_ptr.add(p);
                s[0] = a0s.mul_add(b0s, s[0]);
                s[1] = a0s.mul_add(b1s, s[1]);
                s[2] = a0s.mul_add(b2s, s[2]);
                s[3] = a0s.mul_add(b3s, s[3]);
                s[4] = a1s.mul_add(b0s, s[4]);
                s[5] = a1s.mul_add(b1s, s[5]);
                s[6] = a1s.mul_add(b2s, s[6]);
                s[7] = a1s.mul_add(b3s, s[7]);
                p += 1;
            }
            s
        };
        // SAFETY: Caller guarantees `i + 1 < m`, `j + 3 < n`, and exclusive
        // write access to columns `j..j+4` of rows `i..i+2` in `c_ptr`.
        unsafe {
            let row0 = c_ptr.add(i * n + j);
            *row0 = sums[0];
            *row0.add(1) = sums[1];
            *row0.add(2) = sums[2];
            *row0.add(3) = sums[3];
            let row1 = c_ptr.add((i + 1) * n + j);
            *row1 = sums[4];
            *row1.add(1) = sums[5];
            *row1.add(2) = sums[6];
            *row1.add(3) = sums[7];
        }
        i += 2;
    }

    // 1c. Odd `m` tail: `1×4` micro-kernel.
    if i < m {
        // SAFETY: `i < m`, `j + 3 < n`, and `k8 <= k`.
        let sums = unsafe {
            let a0_ptr = a_ptr.add(i * k);
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            let mut c2 = _mm256_setzero_ps();
            let mut c3 = _mm256_setzero_ps();

            let mut p = 0usize;
            while p < k8 {
                let va0 = _mm256_loadu_ps(a0_ptr.add(p));
                c0 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b0_ptr.add(p)), c0);
                c1 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b1_ptr.add(p)), c1);
                c2 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b2_ptr.add(p)), c2);
                c3 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b3_ptr.add(p)), c3);
                p += 8;
            }

            let mut s = [hsum256(c0), hsum256(c1), hsum256(c2), hsum256(c3)];
            while p < k {
                let a0s = *a0_ptr.add(p);
                s[0] = a0s.mul_add(*b0_ptr.add(p), s[0]);
                s[1] = a0s.mul_add(*b1_ptr.add(p), s[1]);
                s[2] = a0s.mul_add(*b2_ptr.add(p), s[2]);
                s[3] = a0s.mul_add(*b3_ptr.add(p), s[3]);
                p += 1;
            }
            s
        };
        // SAFETY: Caller guarantees `i < m`, `j + 3 < n`, and exclusive
        // write access to columns `j..j+4` of row `i` in `c_ptr`.
        unsafe {
            let row0 = c_ptr.add(i * n + j);
            *row0 = sums[0];
            *row0.add(1) = sums[1];
            *row0.add(2) = sums[2];
            *row0.add(3) = sums[3];
        }
    }
}

/// Computes column `j` of `C[m, n]` from 1 row of `B` (`bj_ptr`, length `k`).
///
/// # Safety
/// Caller must ensure `avx2` + `fma` are enabled, `j < n`, `k > 0`, `a_ptr`
/// points to at least `m * k` valid `f32`s, `bj_ptr` points to at least `k`
/// valid `f32`s, and `c_ptr` points to a writable matrix of at least `m * n`
/// `f32`s whose column `j` is exclusively owned by this call for every row `0..m`.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn sgemm_1row_avx2(
    m: usize,
    n: usize,
    j: usize,
    k: usize,
    a_ptr: *const f32,
    bj_ptr: *const f32,
    c_ptr: *mut f32,
) {
    let k8 = k & !7;
    for i in 0..m {
        // SAFETY: `i < m`, `j < n`, `k8 <= k`, and column `j` of row `i`
        // is exclusively writable per contract.
        unsafe {
            let ai_ptr = a_ptr.add(i * k);
            let mut acc = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k8 {
                let va = _mm256_loadu_ps(ai_ptr.add(p));
                let vb = _mm256_loadu_ps(bj_ptr.add(p));
                acc = _mm256_fmadd_ps(va, vb, acc);
                p += 8;
            }
            let mut s = hsum256(acc);
            while p < k {
                s = (*ai_ptr.add(p)).mul_add(*bj_ptr.add(p), s);
                p += 1;
            }
            *c_ptr.add(i * n + j) = s;
        }
    }
}

/// Zero-allocation AVX2+FMA `3×4` register-blocked `C[m, n] = A[m, k] @ B[n, k]^T`.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sgemm_nt_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(a.len() >= m * k, "sgemm_nt_avx2: A too small");
    assert!(b.len() >= n * k, "sgemm_nt_avx2: B too small");
    assert!(c.len() >= m * n, "sgemm_nt_avx2: C too small");
    if k == 0 {
        c[..m * n].fill(0.0);
        return;
    }

    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_mut_ptr();
    let mut j = 0usize;
    while j + 4 <= n {
        // SAFETY: `j + 3 < n`, `a.len() >= m * k`, `b.len() >= n * k`,
        // and `c.len() >= m * n`.
        unsafe {
            sgemm_4rows_avx2(
                m,
                n,
                j,
                k,
                a_ptr,
                b_ptr.add(j * k),
                b_ptr.add((j + 1) * k),
                b_ptr.add((j + 2) * k),
                b_ptr.add((j + 3) * k),
                c_ptr,
            );
        }
        j += 4;
    }
    while j < n {
        // SAFETY: `j < n`, `a.len() >= m * k`, `b.len() >= n * k`,
        // and `c.len() >= m * n`.
        unsafe {
            sgemm_1row_avx2(m, n, j, k, a_ptr, b_ptr.add(j * k), c_ptr);
        }
        j += 1;
    }
}

/// L1d-resident Q8_0 fused unpack + `3×4` register-blocked AVX2+FMA GEMM
/// writing columns `col_start..col_end` into row-major `C[m, ldc]`.
///
/// # Safety
/// Caller must ensure `avx2` + `fma` are active, `col_start <= col_end <= ldc`,
/// `a.len() >= m * k`, `b_raw.len() == (col_end - col_start) * k`,
/// `w_tile.len() >= (col_end - col_start).min(4) * k`, and `c_ptr` points to
/// a writable matrix of at least `m * ldc` `f32`s whose columns
/// `col_start..col_end` are exclusively owned by this call across rows `0..m`.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sgemm_nt_q8_cols_avx2(
    m: usize,
    col_start: usize,
    col_end: usize,
    ldc: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    w_tile: &mut [f32],
    c_ptr: *mut f32,
) {
    let cols = col_end - col_start;
    if m == 0 || cols == 0 {
        return;
    }
    assert!(col_end <= ldc, "sgemm_nt_q8_cols_avx2: col_end > ldc");
    assert!(a.len() >= m * k, "sgemm_nt_q8_cols_avx2: A too small");
    assert_eq!(
        b_raw.len(),
        cols * k,
        "sgemm_nt_q8_cols_avx2: B_q8 size mismatch"
    );
    assert!(
        w_tile.len() >= cols.min(4) * k,
        "sgemm_nt_q8_cols_avx2: w_tile too small"
    );
    if k == 0 {
        for i in 0..m {
            // SAFETY: Columns `col_start..col_end` of row `i` are exclusively owned.
            unsafe {
                std::ptr::write_bytes(c_ptr.add(i * ldc + col_start), 0, cols);
            }
        }
        return;
    }

    let a_ptr = a.as_ptr();
    let mut local_j = 0usize;
    while local_j + 4 <= cols {
        let chunk_elems = 4 * k;
        let raw_slice = &b_raw[local_j * k..local_j * k + chunk_elems];
        let dst_slice = &mut w_tile[..chunk_elems];
        // SAFETY: `avx2` + `fma` are active; `raw_slice` and `dst_slice`
        // both have exact length `4 * k`, and `col_start + local_j + 4 <= col_end <= ldc`.
        unsafe {
            unpack_i8_to_f32_avx2(raw_slice, dst_slice);
            let b_ptr = dst_slice.as_ptr();
            sgemm_4rows_avx2(
                m,
                ldc,
                col_start + local_j,
                k,
                a_ptr,
                b_ptr,
                b_ptr.add(k),
                b_ptr.add(2 * k),
                b_ptr.add(3 * k),
                c_ptr,
            );
        }
        local_j += 4;
    }
    while local_j < cols {
        let raw_slice = &b_raw[local_j * k..(local_j + 1) * k];
        let dst_slice = &mut w_tile[..k];
        // SAFETY: `avx2` + `fma` are active; `raw_slice` and `dst_slice`
        // both have exact length `k`, and `col_start + local_j < col_end <= ldc`.
        unsafe {
            unpack_i8_to_f32_avx2(raw_slice, dst_slice);
            sgemm_1row_avx2(
                m,
                ldc,
                col_start + local_j,
                k,
                a_ptr,
                dst_slice.as_ptr(),
                c_ptr,
            );
        }
        local_j += 1;
    }
}

/// L1d-resident Q8_0 fused unpack + `3×4` register-blocked AVX2+FMA GEMM:
/// unpacks only 4 rows of `B_q8` (`4 * k` floats = 8 KiB at `k=512`) into
/// `w_tile` at a time and immediately consumes them across all `m` rows of
/// `A`, eliminating multi-megabyte `w_tile` L2/L3 round-trips while keeping
/// exact FP32 arithmetic.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sgemm_nt_q8_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    w_tile: &mut [f32],
    c: &mut [f32],
) {
    assert!(c.len() >= m * n, "sgemm_nt_q8_avx2: C too small");
    // SAFETY: `c` is exclusively borrowed with length `>= m * n`, covering
    // all columns `0..n` across rows `0..m`.
    unsafe {
        sgemm_nt_q8_cols_avx2(m, 0, n, n, k, a, b_raw, w_tile, c.as_mut_ptr());
    }
}

/// 8-wide AVX2+FMA online log-sum-exp tile update (scale multiply + max
/// reduction + vectorized shifted `fast_exp_neg` sum).
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn lm_head_tile_lse_row_avx2(
    row: &mut [f32],
    scales: &[f32],
    row_max: &mut f32,
    row_sum_exp: &mut f32,
) -> bool {
    let n = row.len();
    assert_eq!(n, scales.len());
    if n == 0 {
        return true;
    }

    // Pass 1: scale `row` in-place and reduce tile maximum.
    let mut max_lanes = [f32::NEG_INFINITY; 8];
    let mut j = 0usize;
    {
        let row_ptr = row.as_mut_ptr();
        let scales_ptr = scales.as_ptr();
        // SAFETY: `row` and `scales` have equal length `n`, every
        // `j + 8 <= n` load/store is strictly in bounds, and `max_lanes`
        // holds 8 writable `f32` elements.
        unsafe {
            let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
            while j + 8 <= n {
                let vr = _mm256_loadu_ps(row_ptr.add(j));
                let vs = _mm256_loadu_ps(scales_ptr.add(j));
                let v = _mm256_mul_ps(vr, vs);
                _mm256_storeu_ps(row_ptr.add(j), v);
                vmax = _mm256_max_ps(vmax, v);
                j += 8;
            }
            _mm256_storeu_ps(max_lanes.as_mut_ptr(), vmax);
        }
    }
    let mut tile_max = f32::NEG_INFINITY;
    for &lane in &max_lanes {
        if lane > tile_max {
            tile_max = lane;
        }
    }
    while j < n {
        let v = row[j] * scales[j];
        row[j] = v;
        if v > tile_max {
            tile_max = v;
        }
        j += 1;
    }
    if !tile_max.is_finite() {
        return false;
    }

    let old_max = *row_max;
    let new_max = old_max.max(tile_max);
    let carry = if old_max.is_finite() {
        *row_sum_exp * super::fast_exp_neg(old_max - new_max)
    } else {
        0.0f32
    };

    // Pass 2: vectorized 8-wide shifted `fast_exp_neg(row[j] - new_max)` sum.
    let mut sum_lanes = [0.0f32; 8];
    let mut j2 = 0usize;
    {
        // Re-derive a fresh shared pointer after the Pass 1 scalar tail
        // mutated `row` so aliasing rules (Stacked/Tree Borrows) stay clean.
        let row_ptr = row.as_ptr();
        // SAFETY: `row` has length `n`, every `j2 + 8 <= n` load is strictly
        // in bounds, and `sum_lanes` holds 8 writable `f32` elements.
        unsafe {
            let v_new_max = _mm256_set1_ps(new_max);
            let v_min_x = _mm256_set1_ps(-88.0);
            let v_log2e = _mm256_set1_ps(core::f32::consts::LOG2_E);
            let v_ln2_hi = _mm256_set1_ps(0.693_145_75);
            let v_ln2_lo = _mm256_set1_ps(1.428_606_8e-6);
            let v_c5 = _mm256_set1_ps(0.008_333_334);
            let v_c4 = _mm256_set1_ps(0.041_666_668);
            let v_c3 = _mm256_set1_ps(0.166_666_67);
            let v_c2 = _mm256_set1_ps(0.5);
            let v_one = _mm256_set1_ps(1.0);
            let v_bias = _mm256_set1_epi32(127);
            let mut v_sum = _mm256_setzero_ps();

            while j2 + 8 <= n {
                let v = _mm256_loadu_ps(row_ptr.add(j2));
                let diff = _mm256_sub_ps(v, v_new_max);
                // Put `v_min_x` first so `VMAXPS(-88.0, NaN)` propagates `NaN`
                // while clamping `-Inf` / very negative values to `-88.0`.
                let xc = _mm256_max_ps(v_min_x, diff);
                let kf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_ps(xc, v_log2e),
                );
                let r = _mm256_fnmadd_ps(kf, v_ln2_lo, _mm256_fnmadd_ps(kf, v_ln2_hi, xc));
                let mut p = _mm256_fmadd_ps(v_c5, r, v_c4);
                p = _mm256_fmadd_ps(p, r, v_c3);
                p = _mm256_fmadd_ps(p, r, v_c2);
                p = _mm256_fmadd_ps(p, r, v_one);
                p = _mm256_fmadd_ps(p, r, v_one);
                let ki = _mm256_cvtps_epi32(kf);
                let exp_bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(ki, v_bias));
                let pow2 = _mm256_castsi256_ps(exp_bits);
                v_sum = _mm256_fmadd_ps(p, pow2, v_sum);
                j2 += 8;
            }
            _mm256_storeu_ps(sum_lanes.as_mut_ptr(), v_sum);
        }
    }

    let mut tile_sum = ((sum_lanes[0] + sum_lanes[4]) + (sum_lanes[1] + sum_lanes[5]))
        + ((sum_lanes[2] + sum_lanes[6]) + (sum_lanes[3] + sum_lanes[7]));
    while j2 < n {
        tile_sum += super::fast_exp_neg(row[j2] - new_max);
        j2 += 1;
    }
    if !tile_sum.is_finite() {
        return false;
    }

    *row_max = new_max;
    *row_sum_exp = carry + tile_sum;
    true
}

/// AVX2+FMA vectorized Q4_0 block-32 unpacker (`18` bytes -> `32` `f32`s).
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn unpack_q4_0_to_f32_avx2(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    assert!(cols > 0 && cols.is_multiple_of(Q4_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q4_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q4_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    let (src_blocks, _) = src.as_chunks::<Q4_BLOCK_BYTES>();
    let (dst_blocks, _) = dst.as_chunks_mut::<Q4_BLOCK_ELEMS>();

    // SAFETY: `avx2` + `fma` verified by caller; every block is fixed-size
    // `[u8; 18]` -> `[f32; 32]`.
    unsafe {
        let mask_0f = _mm_set1_epi8(0x0F);
        let eight = _mm_set1_epi8(8);
        for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
            let scale = super::fast_f16_scale_to_f32(u16::from_le_bytes([blk_src[0], blk_src[1]]));
            let vscale = _mm256_set1_ps(scale);
            let raw = _mm_loadu_si128(blk_src.as_ptr().add(2).cast::<__m128i>());
            let lo_s8 = _mm_sub_epi8(_mm_and_si128(raw, mask_0f), eight);
            let hi_s8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f), eight);

            let dptr = blk_dst.as_mut_ptr();
            _mm256_storeu_ps(
                dptr,
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_s8)), vscale),
            );
            _mm256_storeu_ps(
                dptr.add(8),
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_s8))),
                    vscale,
                ),
            );
            _mm256_storeu_ps(
                dptr.add(16),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_s8)), vscale),
            );
            _mm256_storeu_ps(
                dptr.add(24),
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_s8))),
                    vscale,
                ),
            );
        }
    }
}

/// AVX2+FMA vectorized Q5_0 block-32 unpacker (`22` bytes -> `32` `f32`s).
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn unpack_q5_0_to_f32_avx2(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    assert!(cols > 0 && cols.is_multiple_of(Q5_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q5_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q5_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    let (src_blocks, _) = src.as_chunks::<Q5_BLOCK_BYTES>();
    let (dst_blocks, _) = dst.as_chunks_mut::<Q5_BLOCK_ELEMS>();

    // SAFETY: `avx2` + `fma` verified by caller; every block is fixed-size
    // `[u8; 22]` -> `[f32; 32]`.
    unsafe {
        let mask_0f = _mm_set1_epi8(0x0F);
        let bit4 = _mm_set1_epi8(0x10);
        let sixteen = _mm_set1_epi8(16);
        let bit_mask = _mm_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
        );
        for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
            let scale = super::fast_f16_scale_to_f32(u16::from_le_bytes([blk_src[0], blk_src[1]]));
            let vscale = _mm256_set1_ps(scale);
            let qh_lo = _mm_set_epi64x(
                0x0101_0101_0101_0101u64.wrapping_mul(u64::from(blk_src[3])) as i64,
                0x0101_0101_0101_0101u64.wrapping_mul(u64::from(blk_src[2])) as i64,
            );
            let qh_hi = _mm_set_epi64x(
                0x0101_0101_0101_0101u64.wrapping_mul(u64::from(blk_src[5])) as i64,
                0x0101_0101_0101_0101u64.wrapping_mul(u64::from(blk_src[4])) as i64,
            );
            let hi_lo = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_and_si128(qh_lo, bit_mask), bit_mask),
                bit4,
            );
            let hi_hi = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_and_si128(qh_hi, bit_mask), bit_mask),
                bit4,
            );

            let raw = _mm_loadu_si128(blk_src.as_ptr().add(6).cast::<__m128i>());
            let lo_s8 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw, mask_0f), hi_lo), sixteen);
            let hi_s8 = _mm_sub_epi8(
                _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f), hi_hi),
                sixteen,
            );

            let dptr = blk_dst.as_mut_ptr();
            _mm256_storeu_ps(
                dptr,
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_s8)), vscale),
            );
            _mm256_storeu_ps(
                dptr.add(8),
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_s8))),
                    vscale,
                ),
            );
            _mm256_storeu_ps(
                dptr.add(16),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_s8)), vscale),
            );
            _mm256_storeu_ps(
                dptr.add(24),
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_s8))),
                    vscale,
                ),
            );
        }
    }
}

/// L1d-resident Q4_0 fused unpack + `3×4` register-blocked AVX2+FMA GEMM.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sgemm_nt_q4_cols_avx2(
    m: usize,
    col_start: usize,
    col_end: usize,
    ldc: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    w_tile: &mut [f32],
    c_ptr: *mut f32,
) {
    let cols = col_end - col_start;
    if m == 0 || cols == 0 {
        return;
    }
    assert!(col_end <= ldc && k > 0 && k.is_multiple_of(Q4_BLOCK_ELEMS));
    let row_bytes = (k / Q4_BLOCK_ELEMS) * Q4_BLOCK_BYTES;
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), cols * row_bytes);
    assert!(w_tile.len() >= cols.min(4) * k);

    let a_ptr = a.as_ptr();
    let mut local_j = 0usize;
    while local_j + 4 <= cols {
        let raw_slice = &b_raw[local_j * row_bytes..(local_j + 4) * row_bytes];
        let dst_slice = &mut w_tile[..4 * k];
        // SAFETY: `avx2` + `fma` active; bounds verified above.
        unsafe {
            unpack_q4_0_to_f32_avx2(raw_slice, dst_slice, 4, k);
            let b_ptr = dst_slice.as_ptr();
            sgemm_4rows_avx2(
                m,
                ldc,
                col_start + local_j,
                k,
                a_ptr,
                b_ptr,
                b_ptr.add(k),
                b_ptr.add(2 * k),
                b_ptr.add(3 * k),
                c_ptr,
            );
        }
        local_j += 4;
    }
    while local_j < cols {
        let raw_slice = &b_raw[local_j * row_bytes..(local_j + 1) * row_bytes];
        let dst_slice = &mut w_tile[..k];
        // SAFETY: `avx2` + `fma` active; bounds verified above.
        unsafe {
            unpack_q4_0_to_f32_avx2(raw_slice, dst_slice, 1, k);
            sgemm_1row_avx2(
                m,
                ldc,
                col_start + local_j,
                k,
                a_ptr,
                dst_slice.as_ptr(),
                c_ptr,
            );
        }
        local_j += 1;
    }
}

#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sgemm_nt_q4_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    w_tile: &mut [f32],
    c: &mut [f32],
) {
    assert!(c.len() >= m * n);
    // SAFETY: `c` holds at least `m * n` elements.
    unsafe {
        sgemm_nt_q4_cols_avx2(m, 0, n, n, k, a, b_raw, w_tile, c.as_mut_ptr());
    }
}

/// L1d-resident Q5_0 fused unpack + `3×4` register-blocked AVX2+FMA GEMM.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sgemm_nt_q5_cols_avx2(
    m: usize,
    col_start: usize,
    col_end: usize,
    ldc: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    w_tile: &mut [f32],
    c_ptr: *mut f32,
) {
    let cols = col_end - col_start;
    if m == 0 || cols == 0 {
        return;
    }
    assert!(col_end <= ldc && k > 0 && k.is_multiple_of(Q5_BLOCK_ELEMS));
    let row_bytes = (k / Q5_BLOCK_ELEMS) * Q5_BLOCK_BYTES;
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), cols * row_bytes);
    assert!(w_tile.len() >= cols.min(4) * k);

    let a_ptr = a.as_ptr();
    let mut local_j = 0usize;
    while local_j + 4 <= cols {
        let raw_slice = &b_raw[local_j * row_bytes..(local_j + 4) * row_bytes];
        let dst_slice = &mut w_tile[..4 * k];
        // SAFETY: `avx2` + `fma` active; bounds verified above.
        unsafe {
            unpack_q5_0_to_f32_avx2(raw_slice, dst_slice, 4, k);
            let b_ptr = dst_slice.as_ptr();
            sgemm_4rows_avx2(
                m,
                ldc,
                col_start + local_j,
                k,
                a_ptr,
                b_ptr,
                b_ptr.add(k),
                b_ptr.add(2 * k),
                b_ptr.add(3 * k),
                c_ptr,
            );
        }
        local_j += 4;
    }
    while local_j < cols {
        let raw_slice = &b_raw[local_j * row_bytes..(local_j + 1) * row_bytes];
        let dst_slice = &mut w_tile[..k];
        // SAFETY: `avx2` + `fma` active; bounds verified above.
        unsafe {
            unpack_q5_0_to_f32_avx2(raw_slice, dst_slice, 1, k);
            sgemm_1row_avx2(
                m,
                ldc,
                col_start + local_j,
                k,
                a_ptr,
                dst_slice.as_ptr(),
                c_ptr,
            );
        }
        local_j += 1;
    }
}

#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sgemm_nt_q5_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    w_tile: &mut [f32],
    c: &mut [f32],
) {
    assert!(c.len() >= m * n);
    // SAFETY: `c` holds at least `m * n` elements.
    unsafe {
        sgemm_nt_q5_cols_avx2(m, 0, n, n, k, a, b_raw, w_tile, c.as_mut_ptr());
    }
}

/// 8-wide AVX2+FMA online log-sum-exp tile update on an already-scaled row.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn lm_head_tile_lse_row_unscaled_avx2(
    row: &mut [f32],
    row_max: &mut f32,
    row_sum_exp: &mut f32,
) -> bool {
    let n = row.len();
    if n == 0 {
        return true;
    }
    let mut max_lanes = [f32::NEG_INFINITY; 8];
    let mut j = 0usize;
    {
        let row_ptr = row.as_ptr();
        // SAFETY: `j + 8 <= n == row.len()` for every load.
        unsafe {
            let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
            while j + 8 <= n {
                let v = _mm256_loadu_ps(row_ptr.add(j));
                vmax = _mm256_max_ps(vmax, v);
                j += 8;
            }
            _mm256_storeu_ps(max_lanes.as_mut_ptr(), vmax);
        }
    }
    let mut tile_max = f32::NEG_INFINITY;
    for &lane in &max_lanes {
        if lane > tile_max {
            tile_max = lane;
        }
    }
    while j < n {
        let v = row[j];
        if v > tile_max {
            tile_max = v;
        }
        j += 1;
    }
    if !tile_max.is_finite() {
        return false;
    }

    let old_max = *row_max;
    let new_max = old_max.max(tile_max);
    let carry = if old_max.is_finite() {
        *row_sum_exp * super::fast_exp_neg(old_max - new_max)
    } else {
        0.0f32
    };

    let mut sum_lanes = [0.0f32; 8];
    let mut j2 = 0usize;
    {
        let row_ptr = row.as_ptr();
        // SAFETY: `j2 + 8 <= n == row.len()` for every load.
        unsafe {
            let v_new_max = _mm256_set1_ps(new_max);
            let v_min_x = _mm256_set1_ps(-88.0);
            let v_log2e = _mm256_set1_ps(core::f32::consts::LOG2_E);
            let v_ln2_hi = _mm256_set1_ps(0.693_145_75);
            let v_ln2_lo = _mm256_set1_ps(1.428_606_8e-6);
            let v_c5 = _mm256_set1_ps(0.008_333_334);
            let v_c4 = _mm256_set1_ps(0.041_666_668);
            let v_c3 = _mm256_set1_ps(0.166_666_67);
            let v_c2 = _mm256_set1_ps(0.5);
            let v_one = _mm256_set1_ps(1.0);
            let v_bias = _mm256_set1_epi32(127);
            let mut v_sum = _mm256_setzero_ps();

            while j2 + 8 <= n {
                let v = _mm256_loadu_ps(row_ptr.add(j2));
                let diff = _mm256_sub_ps(v, v_new_max);
                let xc = _mm256_max_ps(v_min_x, diff);
                let kf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_ps(xc, v_log2e),
                );
                let r = _mm256_fnmadd_ps(kf, v_ln2_lo, _mm256_fnmadd_ps(kf, v_ln2_hi, xc));
                let mut p = _mm256_fmadd_ps(v_c5, r, v_c4);
                p = _mm256_fmadd_ps(p, r, v_c3);
                p = _mm256_fmadd_ps(p, r, v_c2);
                p = _mm256_fmadd_ps(p, r, v_one);
                p = _mm256_fmadd_ps(p, r, v_one);
                let ki = _mm256_cvtps_epi32(kf);
                let exp_bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(ki, v_bias));
                let pow2 = _mm256_castsi256_ps(exp_bits);
                v_sum = _mm256_fmadd_ps(p, pow2, v_sum);
                j2 += 8;
            }
            _mm256_storeu_ps(sum_lanes.as_mut_ptr(), v_sum);
        }
    }
    let mut tile_sum = ((sum_lanes[0] + sum_lanes[4]) + (sum_lanes[1] + sum_lanes[5]))
        + ((sum_lanes[2] + sum_lanes[6]) + (sum_lanes[3] + sum_lanes[7]));
    while j2 < n {
        tile_sum += super::fast_exp_neg(row[j2] - new_max);
        j2 += 1;
    }
    if !tile_sum.is_finite() {
        return false;
    }
    *row_max = new_max;
    *row_sum_exp = carry + tile_sum;
    true
}

/// AVX2+FMA vectorized Q6_0 block-32 unpacker (`26` bytes -> `32` `f32`s).
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn unpack_q6_0_to_f32_avx2(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    assert!(cols > 0 && cols.is_multiple_of(Q6_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q6_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q6_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    let (src_blocks, _) = src.as_chunks::<Q6_BLOCK_BYTES>();
    let (dst_blocks, _) = dst.as_chunks_mut::<Q6_BLOCK_ELEMS>();

    // SAFETY: `avx2` + `fma` verified by caller; every 8-byte `_mm_loadl_epi64`
    // read (`2..10`, `8..16`, `14..22`, `18..26`) stays strictly inside each
    // 26-byte block `[u8; 26]` and writes 32 `f32`s into `[f32; 32]`.
    unsafe {
        let shuf012 = _mm256_setr_epi8(
            0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, // weights 0..4
            3, 4, 5, -1, 3, 4, 5, -1, 3, 4, 5, -1, 3, 4, 5, -1, // weights 4..8
        );
        let shuf_last = _mm256_setr_epi8(
            2, 3, 4, -1, 2, 3, 4, -1, 2, 3, 4, -1, 2, 3, 4, -1, // weights 24..28
            5, 6, 7, -1, 5, 6, 7, -1, 5, 6, 7, -1, 5, 6, 7, -1, // weights 28..32
        );
        let shifts = _mm256_setr_epi32(0, 6, 12, 18, 0, 6, 12, 18);
        let mask_3f = _mm256_set1_epi32(0x3F);

        for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
            let scale = super::fast_f16_scale_to_f32(u16::from_le_bytes([blk_src[0], blk_src[1]]));
            let vscale = _mm256_set1_ps(scale);
            let vbias = _mm256_set1_ps(-32.0 * scale);
            let sptr = blk_src.as_ptr();
            let dptr = blk_dst.as_mut_ptr();

            macro_rules! unpack_8_q6 {
                ($byte_off:expr, $shuf:ident, $dst_off:expr) => {{
                    let b64 = _mm_loadl_epi64(sptr.add($byte_off).cast::<__m128i>());
                    let words = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b64), $shuf);
                    let u6 = _mm256_and_si256(_mm256_srlv_epi32(words, shifts), mask_3f);
                    _mm256_storeu_ps(
                        dptr.add($dst_off),
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(u6), vscale, vbias),
                    );
                }};
            }

            unpack_8_q6!(2, shuf012, 0);
            unpack_8_q6!(8, shuf012, 8);
            unpack_8_q6!(14, shuf012, 16);
            unpack_8_q6!(18, shuf_last, 24);
        }
    }
}

/// L1d-resident Q6_0 fused unpack + `3×4` register-blocked AVX2+FMA GEMM.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sgemm_nt_q6_cols_avx2(
    m: usize,
    col_start: usize,
    col_end: usize,
    ldc: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    w_tile: &mut [f32],
    c_ptr: *mut f32,
) {
    let cols = col_end - col_start;
    if m == 0 || cols == 0 {
        return;
    }
    assert!(col_end <= ldc && k > 0 && k.is_multiple_of(Q6_BLOCK_ELEMS));
    let row_bytes = (k / Q6_BLOCK_ELEMS) * Q6_BLOCK_BYTES;
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), cols * row_bytes);
    assert!(w_tile.len() >= cols.min(4) * k);

    let a_ptr = a.as_ptr();
    let mut local_j = 0usize;
    while local_j + 4 <= cols {
        let raw_slice = &b_raw[local_j * row_bytes..(local_j + 4) * row_bytes];
        let dst_slice = &mut w_tile[..4 * k];
        // SAFETY: `avx2` + `fma` active; bounds verified above.
        unsafe {
            unpack_q6_0_to_f32_avx2(raw_slice, dst_slice, 4, k);
            let b_ptr = dst_slice.as_ptr();
            sgemm_4rows_avx2(
                m,
                ldc,
                col_start + local_j,
                k,
                a_ptr,
                b_ptr,
                b_ptr.add(k),
                b_ptr.add(2 * k),
                b_ptr.add(3 * k),
                c_ptr,
            );
        }
        local_j += 4;
    }
    while local_j < cols {
        let raw_slice = &b_raw[local_j * row_bytes..(local_j + 1) * row_bytes];
        let dst_slice = &mut w_tile[..k];
        // SAFETY: `avx2` + `fma` active; bounds verified above.
        unsafe {
            unpack_q6_0_to_f32_avx2(raw_slice, dst_slice, 1, k);
            sgemm_1row_avx2(
                m,
                ldc,
                col_start + local_j,
                k,
                a_ptr,
                dst_slice.as_ptr(),
                c_ptr,
            );
        }
        local_j += 1;
    }
}

#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sgemm_nt_q6_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    w_tile: &mut [f32],
    c: &mut [f32],
) {
    assert!(c.len() >= m * n);
    // SAFETY: `c` holds at least `m * n` elements.
    unsafe {
        sgemm_nt_q6_cols_avx2(m, 0, n, n, k, a, b_raw, w_tile, c.as_mut_ptr());
    }
}
