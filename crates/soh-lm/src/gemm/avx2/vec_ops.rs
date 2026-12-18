#![allow(unused_imports)]
use core::arch::x86_64::{
    __m128i, _mm256_add_epi32, _mm256_add_ps, _mm256_and_si256, _mm256_broadcastsi128_si256,
    _mm256_castsi256_ps, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32, _mm256_cvtps_epi32,
    _mm256_div_ps, _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_loadu_ps, _mm256_max_ps,
    _mm256_min_ps, _mm256_mul_ps, _mm256_round_ps, _mm256_set1_epi32, _mm256_set1_ps,
    _mm256_setr_epi32, _mm256_setr_epi8, _mm256_setzero_ps, _mm256_shuffle_epi8, _mm256_slli_epi32,
    _mm256_srlv_epi32, _mm256_storeu_ps, _mm256_sub_ps, _mm256_xor_ps, _mm_and_si128,
    _mm_cmpeq_epi8, _mm_loadl_epi64, _mm_loadu_si128, _mm_or_si128, _mm_set1_epi8, _mm_set_epi64x,
    _mm_setr_epi8, _mm_srli_epi16, _mm_srli_si128, _mm_sub_epi8, _MM_FROUND_NO_EXC,
    _MM_FROUND_TO_NEAREST_INT,
};

use crate::format::{
    Q4_BLOCK_BYTES, Q4_BLOCK_ELEMS, Q5_BLOCK_BYTES, Q5_BLOCK_ELEMS, Q6_BLOCK_BYTES, Q6_BLOCK_ELEMS,
};

#[cfg(not(feature = "cblas"))]
use core::arch::x86_64::{
    __m128, __m256, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_shuffle_ps,
    _mm256_unpackhi_ps, _mm256_unpacklo_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadu_ps,
    _mm_movehl_ps, _mm_shuffle_ps, _mm_storeu_ps,
};

/// 32-byte unrolled AVX2 signed `i8` (stored as `u8`) to `f32` unpacking + tail.
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemm) unsafe fn unpack_i8_to_f32_avx2(src: &[u8], dst: &mut [f32]) {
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
pub(in crate::gemm) unsafe fn vmul_f32_avx2(a: &[f32], b: &[f32], dst: &mut [f32]) {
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
pub(in crate::gemm) unsafe fn vmul_inplace_f32_avx2(dst: &mut [f32], scales: &[f32]) {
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
pub(in crate::gemm) unsafe fn vma_inplace_f32_avx2(
    dst: &mut [f32],
    scales: &[f32],
    biases: &[f32],
) {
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
pub(in crate::gemm) unsafe fn vma_f32_avx2(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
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

/// 8-wide AVX2 elementwise RMSNorm row scaling (`dst[j] = (row[j] * inv_rms) * weight[j]`),
/// preserving exact 0-ULP IEEE-754 parity with scalar left-to-right multiplication.
#[target_feature(enable = "avx2")]
pub(in crate::gemm) unsafe fn rms_norm_scale_row_avx2(
    row: &[f32],
    inv_rms: f32,
    weight: &[f32],
    dst: &mut [f32],
) {
    let n = dst.len();
    assert!(row.len() >= n && weight.len() >= n);
    let r_ptr = row.as_ptr();
    let w_ptr = weight.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let v_inv = _mm256_set1_ps(inv_rms);
    let mut j = 0usize;
    while j + 32 <= n {
        // SAFETY: `j + 32 <= n <= row.len(), weight.len(), dst.len()`.
        unsafe {
            let r0 = _mm256_mul_ps(_mm256_loadu_ps(r_ptr.add(j)), v_inv);
            let r1 = _mm256_mul_ps(_mm256_loadu_ps(r_ptr.add(j + 8)), v_inv);
            let r2 = _mm256_mul_ps(_mm256_loadu_ps(r_ptr.add(j + 16)), v_inv);
            let r3 = _mm256_mul_ps(_mm256_loadu_ps(r_ptr.add(j + 24)), v_inv);
            _mm256_storeu_ps(
                d_ptr.add(j),
                _mm256_mul_ps(r0, _mm256_loadu_ps(w_ptr.add(j))),
            );
            _mm256_storeu_ps(
                d_ptr.add(j + 8),
                _mm256_mul_ps(r1, _mm256_loadu_ps(w_ptr.add(j + 8))),
            );
            _mm256_storeu_ps(
                d_ptr.add(j + 16),
                _mm256_mul_ps(r2, _mm256_loadu_ps(w_ptr.add(j + 16))),
            );
            _mm256_storeu_ps(
                d_ptr.add(j + 24),
                _mm256_mul_ps(r3, _mm256_loadu_ps(w_ptr.add(j + 24))),
            );
        }
        j += 32;
    }
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n`.
        unsafe {
            let r0 = _mm256_mul_ps(_mm256_loadu_ps(r_ptr.add(j)), v_inv);
            _mm256_storeu_ps(
                d_ptr.add(j),
                _mm256_mul_ps(r0, _mm256_loadu_ps(w_ptr.add(j))),
            );
        }
        j += 8;
    }
    while j < n {
        dst[j] = (row[j] * inv_rms) * weight[j];
        j += 1;
    }
}

/// 8-wide AVX2 in-place residual addition (`dst[j] += src[j]`, 0-ULP IEEE-754 parity).
#[target_feature(enable = "avx2")]
pub(in crate::gemm) unsafe fn add_inplace_f32_avx2(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    assert_eq!(n, src.len());
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut j = 0usize;
    while j + 32 <= n {
        // SAFETY: `j + 32 <= n == dst.len() == src.len()`.
        unsafe {
            let d0 = _mm256_add_ps(_mm256_loadu_ps(d_ptr.add(j)), _mm256_loadu_ps(s_ptr.add(j)));
            let d1 = _mm256_add_ps(
                _mm256_loadu_ps(d_ptr.add(j + 8)),
                _mm256_loadu_ps(s_ptr.add(j + 8)),
            );
            let d2 = _mm256_add_ps(
                _mm256_loadu_ps(d_ptr.add(j + 16)),
                _mm256_loadu_ps(s_ptr.add(j + 16)),
            );
            let d3 = _mm256_add_ps(
                _mm256_loadu_ps(d_ptr.add(j + 24)),
                _mm256_loadu_ps(s_ptr.add(j + 24)),
            );
            _mm256_storeu_ps(d_ptr.add(j), d0);
            _mm256_storeu_ps(d_ptr.add(j + 8), d1);
            _mm256_storeu_ps(d_ptr.add(j + 16), d2);
            _mm256_storeu_ps(d_ptr.add(j + 24), d3);
        }
        j += 32;
    }
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n`.
        unsafe {
            let d0 = _mm256_add_ps(_mm256_loadu_ps(d_ptr.add(j)), _mm256_loadu_ps(s_ptr.add(j)));
            _mm256_storeu_ps(d_ptr.add(j), d0);
        }
        j += 8;
    }
    while j < n {
        dst[j] += src[j];
        j += 1;
    }
}

/// Register-only horizontal sum of 8 `f32` lanes in an AVX2 register.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum256(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum128 = _mm_add_ps(lo, hi);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_shuffle_ps::<0x55>(sum64, sum64);
    _mm_cvtss_f32(_mm_add_ss(sum64, hi32))
}

/// Simultaneous 4-vector horizontal reduction: reduces four 8-lane `__m256`
/// accumulators `(v0, v1, v2, v3)` into one 4-lane `__m128` `[sum(v0), sum(v1), sum(v2), sum(v3)]`
/// using only single-uop unpack/shuffle/add instructions (4× fewer instructions than 4× `hsum256`).
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum4x256_ps(v0: __m256, v1: __m256, v2: __m256, v3: __m256) -> __m128 {
    let t0 = _mm256_add_ps(_mm256_unpacklo_ps(v0, v1), _mm256_unpackhi_ps(v0, v1));
    let t1 = _mm256_add_ps(_mm256_unpacklo_ps(v2, v3), _mm256_unpackhi_ps(v2, v3));
    let s256 = _mm256_add_ps(
        _mm256_shuffle_ps::<0x44>(t0, t1),
        _mm256_shuffle_ps::<0xEE>(t0, t1),
    );
    _mm_add_ps(
        _mm256_castps256_ps128(s256),
        _mm256_extractf128_ps::<1>(s256),
    )
}
