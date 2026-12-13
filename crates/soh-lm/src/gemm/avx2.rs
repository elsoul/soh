//! Zero-dependency runtime-dispatched `x86_64` AVX2+FMA kernels for non-macOS
//! builds. Every function here requires `avx2` + `fma` verified at runtime by
//! its caller and performs explicit slice bounds checks before any raw pointer
//! operation.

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

/// 8-wide AVX2 elementwise RMSNorm row scaling (`dst[j] = (row[j] * inv_rms) * weight[j]`),
/// preserving exact 0-ULP IEEE-754 parity with scalar left-to-right multiplication.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn rms_norm_scale_row_avx2(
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
pub(super) unsafe fn add_inplace_f32_avx2(dst: &mut [f32], src: &[f32]) {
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
unsafe fn hsum256(v: __m256) -> f32 {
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
unsafe fn hsum4x256_ps(v0: __m256, v1: __m256, v2: __m256, v3: __m256) -> __m128 {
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

/// L1d-resident K-panel width (`256` floats = `8` blocks of 32 = `1 KiB` per row)
/// and N-panel width (`16` rows × `1 KiB` = `16 KiB` in `w_tile`, leaving `16 KiB`
/// of a 32 KiB L1d cache free for the `3 × 256` = `3 KiB` active `A` micro-panel).
#[cfg(not(feature = "cblas"))]
pub(super) const AVX2_K_PANEL: usize = 256;
#[cfg(not(feature = "cblas"))]
pub(super) const AVX2_N_PANEL: usize = 16;

/// `2×`-unrolled `3×4` (+ `2×4` + `1×4`) AVX2+FMA panel micro-kernel over rows
/// `i0..i_end` of `A` with simultaneous 4-wide `hsum4x256_ps` + `_mm_storeu_ps`.
///
/// # Safety
/// Caller must ensure `avx2` + `fma` are enabled, `i0 <= i_end <= m`, `j + 4 <= n`,
/// `0 < kt <= lda`, `a_base` points to `[m, lda]` sliced at `k_off`, each `b*_ptr`
/// points to at least `kt` valid `f32`s, and `c_ptr` exclusively owns columns
/// `j..j+4` for rows `i0..i_end` of `[m, n]`.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_4rows_panel_avx2<const ACCUM: bool>(
    i0: usize,
    i_end: usize,
    n: usize,
    j: usize,
    kt: usize,
    lda: usize,
    a_base: *const f32,
    b0_ptr: *const f32,
    b1_ptr: *const f32,
    b2_ptr: *const f32,
    b3_ptr: *const f32,
    c_ptr: *mut f32,
) {
    let k16 = kt & !15;
    let k8 = kt & !7;
    let mut i = i0;

    while i + 3 <= i_end {
        // SAFETY: `i + 2 < m`, `j + 3 < n`, `k16 <= k8 <= kt <= lda`.
        unsafe {
            let a0_ptr = a_base.add(i * lda);
            let a1_ptr = a_base.add((i + 1) * lda);
            let a2_ptr = a_base.add((i + 2) * lda);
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
            while p < k16 {
                macro_rules! step3x4 {
                    ($off:expr) => {{
                        let va0 = _mm256_loadu_ps(a0_ptr.add(p + $off));
                        let va1 = _mm256_loadu_ps(a1_ptr.add(p + $off));
                        let va2 = _mm256_loadu_ps(a2_ptr.add(p + $off));

                        let vb0 = _mm256_loadu_ps(b0_ptr.add(p + $off));
                        c00 = _mm256_fmadd_ps(va0, vb0, c00);
                        c10 = _mm256_fmadd_ps(va1, vb0, c10);
                        c20 = _mm256_fmadd_ps(va2, vb0, c20);

                        let vb1 = _mm256_loadu_ps(b1_ptr.add(p + $off));
                        c01 = _mm256_fmadd_ps(va0, vb1, c01);
                        c11 = _mm256_fmadd_ps(va1, vb1, c11);
                        c21 = _mm256_fmadd_ps(va2, vb1, c21);

                        let vb2 = _mm256_loadu_ps(b2_ptr.add(p + $off));
                        c02 = _mm256_fmadd_ps(va0, vb2, c02);
                        c12 = _mm256_fmadd_ps(va1, vb2, c12);
                        c22 = _mm256_fmadd_ps(va2, vb2, c22);

                        let vb3 = _mm256_loadu_ps(b3_ptr.add(p + $off));
                        c03 = _mm256_fmadd_ps(va0, vb3, c03);
                        c13 = _mm256_fmadd_ps(va1, vb3, c13);
                        c23 = _mm256_fmadd_ps(va2, vb3, c23);
                    }};
                }
                step3x4!(0);
                step3x4!(8);
                p += 16;
            }
            if p < k8 {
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

            let mut s0 = hsum4x256_ps(c00, c01, c02, c03);
            let mut s1 = hsum4x256_ps(c10, c11, c12, c13);
            let mut s2 = hsum4x256_ps(c20, c21, c22, c23);

            if p < kt {
                let mut t0 = [0.0f32; 4];
                let mut t1 = [0.0f32; 4];
                let mut t2 = [0.0f32; 4];
                _mm_storeu_ps(t0.as_mut_ptr(), s0);
                _mm_storeu_ps(t1.as_mut_ptr(), s1);
                _mm_storeu_ps(t2.as_mut_ptr(), s2);
                while p < kt {
                    let a0s = *a0_ptr.add(p);
                    let a1s = *a1_ptr.add(p);
                    let a2s = *a2_ptr.add(p);
                    let b0s = *b0_ptr.add(p);
                    let b1s = *b1_ptr.add(p);
                    let b2s = *b2_ptr.add(p);
                    let b3s = *b3_ptr.add(p);
                    t0[0] = a0s.mul_add(b0s, t0[0]);
                    t0[1] = a0s.mul_add(b1s, t0[1]);
                    t0[2] = a0s.mul_add(b2s, t0[2]);
                    t0[3] = a0s.mul_add(b3s, t0[3]);
                    t1[0] = a1s.mul_add(b0s, t1[0]);
                    t1[1] = a1s.mul_add(b1s, t1[1]);
                    t1[2] = a1s.mul_add(b2s, t1[2]);
                    t1[3] = a1s.mul_add(b3s, t1[3]);
                    t2[0] = a2s.mul_add(b0s, t2[0]);
                    t2[1] = a2s.mul_add(b1s, t2[1]);
                    t2[2] = a2s.mul_add(b2s, t2[2]);
                    t2[3] = a2s.mul_add(b3s, t2[3]);
                    p += 1;
                }
                s0 = _mm_loadu_ps(t0.as_ptr());
                s1 = _mm_loadu_ps(t1.as_ptr());
                s2 = _mm_loadu_ps(t2.as_ptr());
            }

            let row0 = c_ptr.add(i * n + j);
            let row1 = c_ptr.add((i + 1) * n + j);
            let row2 = c_ptr.add((i + 2) * n + j);
            if ACCUM {
                _mm_storeu_ps(row0, _mm_add_ps(_mm_loadu_ps(row0), s0));
                _mm_storeu_ps(row1, _mm_add_ps(_mm_loadu_ps(row1), s1));
                _mm_storeu_ps(row2, _mm_add_ps(_mm_loadu_ps(row2), s2));
            } else {
                _mm_storeu_ps(row0, s0);
                _mm_storeu_ps(row1, s1);
                _mm_storeu_ps(row2, s2);
            }
        }
        i += 3;
    }

    if i + 2 <= i_end {
        // SAFETY: `i + 1 < m`, `j + 3 < n`, `k8 <= kt <= lda`.
        unsafe {
            let a0_ptr = a_base.add(i * lda);
            let a1_ptr = a_base.add((i + 1) * lda);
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
                let vb1 = _mm256_loadu_ps(b1_ptr.add(p));
                let vb2 = _mm256_loadu_ps(b2_ptr.add(p));
                let vb3 = _mm256_loadu_ps(b3_ptr.add(p));
                c00 = _mm256_fmadd_ps(va0, vb0, c00);
                c10 = _mm256_fmadd_ps(va1, vb0, c10);
                c01 = _mm256_fmadd_ps(va0, vb1, c01);
                c11 = _mm256_fmadd_ps(va1, vb1, c11);
                c02 = _mm256_fmadd_ps(va0, vb2, c02);
                c12 = _mm256_fmadd_ps(va1, vb2, c12);
                c03 = _mm256_fmadd_ps(va0, vb3, c03);
                c13 = _mm256_fmadd_ps(va1, vb3, c13);
                p += 8;
            }
            let mut s0 = hsum4x256_ps(c00, c01, c02, c03);
            let mut s1 = hsum4x256_ps(c10, c11, c12, c13);
            if p < kt {
                let mut t0 = [0.0f32; 4];
                let mut t1 = [0.0f32; 4];
                _mm_storeu_ps(t0.as_mut_ptr(), s0);
                _mm_storeu_ps(t1.as_mut_ptr(), s1);
                while p < kt {
                    let a0s = *a0_ptr.add(p);
                    let a1s = *a1_ptr.add(p);
                    let b0s = *b0_ptr.add(p);
                    let b1s = *b1_ptr.add(p);
                    let b2s = *b2_ptr.add(p);
                    let b3s = *b3_ptr.add(p);
                    t0[0] = a0s.mul_add(b0s, t0[0]);
                    t0[1] = a0s.mul_add(b1s, t0[1]);
                    t0[2] = a0s.mul_add(b2s, t0[2]);
                    t0[3] = a0s.mul_add(b3s, t0[3]);
                    t1[0] = a1s.mul_add(b0s, t1[0]);
                    t1[1] = a1s.mul_add(b1s, t1[1]);
                    t1[2] = a1s.mul_add(b2s, t1[2]);
                    t1[3] = a1s.mul_add(b3s, t1[3]);
                    p += 1;
                }
                s0 = _mm_loadu_ps(t0.as_ptr());
                s1 = _mm_loadu_ps(t1.as_ptr());
            }
            let row0 = c_ptr.add(i * n + j);
            let row1 = c_ptr.add((i + 1) * n + j);
            if ACCUM {
                _mm_storeu_ps(row0, _mm_add_ps(_mm_loadu_ps(row0), s0));
                _mm_storeu_ps(row1, _mm_add_ps(_mm_loadu_ps(row1), s1));
            } else {
                _mm_storeu_ps(row0, s0);
                _mm_storeu_ps(row1, s1);
            }
        }
        i += 2;
    }

    if i < i_end {
        // SAFETY: `i < m`, `j + 3 < n`, `k8 <= kt <= lda`.
        unsafe {
            let a0_ptr = a_base.add(i * lda);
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
            let mut s0 = hsum4x256_ps(c0, c1, c2, c3);
            if p < kt {
                let mut t0 = [0.0f32; 4];
                _mm_storeu_ps(t0.as_mut_ptr(), s0);
                while p < kt {
                    let a0s = *a0_ptr.add(p);
                    t0[0] = a0s.mul_add(*b0_ptr.add(p), t0[0]);
                    t0[1] = a0s.mul_add(*b1_ptr.add(p), t0[1]);
                    t0[2] = a0s.mul_add(*b2_ptr.add(p), t0[2]);
                    t0[3] = a0s.mul_add(*b3_ptr.add(p), t0[3]);
                    p += 1;
                }
                s0 = _mm_loadu_ps(t0.as_ptr());
            }
            let row0 = c_ptr.add(i * n + j);
            if ACCUM {
                _mm_storeu_ps(row0, _mm_add_ps(_mm_loadu_ps(row0), s0));
            } else {
                _mm_storeu_ps(row0, s0);
            }
        }
    }
}

/// Fast single-column (`1` unpacked row of `B`) 4-way unrolled AVX2+FMA helper
/// over rows `i0..i_end` of `A`.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_1col_panel_avx2(
    accum: bool,
    i0: usize,
    i_end: usize,
    j_col: usize,
    ldc: usize,
    k: usize,
    k_off: usize,
    kt: usize,
    a: &[f32],
    bj: &[f32],
    c_ptr: *mut f32,
) {
    let k32 = kt & !31;
    let k8 = kt & !7;
    // SAFETY: `k_off + kt <= k`, `a.len() >= i_end * k`, `bj.len() >= kt`.
    let a_base = unsafe { a.as_ptr().add(k_off) };
    let b_ptr = bj.as_ptr();
    for i in i0..i_end {
        // SAFETY: `i < i_end`, `j_col < ldc`, `k32 <= k8 <= kt <= k - k_off`.
        unsafe {
            let ai = a_base.add(i * k);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k32 {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ai.add(p)),
                    _mm256_loadu_ps(b_ptr.add(p)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ai.add(p + 8)),
                    _mm256_loadu_ps(b_ptr.add(p + 8)),
                    acc1,
                );
                acc2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ai.add(p + 16)),
                    _mm256_loadu_ps(b_ptr.add(p + 16)),
                    acc2,
                );
                acc3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ai.add(p + 24)),
                    _mm256_loadu_ps(b_ptr.add(p + 24)),
                    acc3,
                );
                p += 32;
            }
            acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            while p < k8 {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ai.add(p)),
                    _mm256_loadu_ps(b_ptr.add(p)),
                    acc0,
                );
                p += 8;
            }
            let mut s = hsum256(acc0);
            while p < kt {
                s = (*ai.add(p)).mul_add(*b_ptr.add(p), s);
                p += 1;
            }
            let dst = c_ptr.add(i * ldc + j_col);
            if accum {
                *dst += s;
            } else {
                *dst = s;
            }
        }
    }
}

/// Dispatches an unpacked `[nb, kt]` panel (`nb <= 16, kt <= 256`, `16 KiB` L1d-resident)
/// in `w_tile` across all `m` rows of `A[m, k]` in `3`-row M-outer micro-panels
/// (`3 × 256` = `3 KiB` pinned in L1d across all `16` columns -> `4×` less L2->L1d `A` traffic).
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn consume_panel_avx2(
    accum: bool,
    m: usize,
    j_base: usize,
    nb: usize,
    ldc: usize,
    k: usize,
    k_off: usize,
    kt: usize,
    a: &[f32],
    w_tile: &[f32],
    c_ptr: *mut f32,
) {
    // SAFETY: `k_off + kt <= k`, `a.len() >= m * k`, `w_tile.len() >= nb * kt`.
    unsafe {
        let a_base = a.as_ptr().add(k_off);
        let b_base = w_tile.as_ptr();
        let mut i0 = 0usize;
        while i0 < m {
            let i_end = (i0 + 3).min(m);
            let mut r = 0usize;
            while r + 4 <= nb {
                let b0 = b_base.add(r * kt);
                let b1 = b_base.add((r + 1) * kt);
                let b2 = b_base.add((r + 2) * kt);
                let b3 = b_base.add((r + 3) * kt);
                if accum {
                    sgemm_4rows_panel_avx2::<true>(
                        i0,
                        i_end,
                        ldc,
                        j_base + r,
                        kt,
                        k,
                        a_base,
                        b0,
                        b1,
                        b2,
                        b3,
                        c_ptr,
                    );
                } else {
                    sgemm_4rows_panel_avx2::<false>(
                        i0,
                        i_end,
                        ldc,
                        j_base + r,
                        kt,
                        k,
                        a_base,
                        b0,
                        b1,
                        b2,
                        b3,
                        c_ptr,
                    );
                }
                r += 4;
            }
            while r < nb {
                sgemm_1col_panel_avx2(
                    accum,
                    i0,
                    i_end,
                    j_base + r,
                    ldc,
                    k,
                    k_off,
                    kt,
                    a,
                    &w_tile[r * kt..(r + 1) * kt],
                    c_ptr,
                );
                r += 1;
            }
            i0 = i_end;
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
        // SAFETY: `j + 3 < n`, `a.len() >= m * k`, `b.len() >= n * k`.
        unsafe {
            sgemm_4rows_panel_avx2::<false>(
                0,
                m,
                n,
                j,
                k,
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
        // SAFETY: `j < n`, `b.len() >= (j + 1) * k`.
        unsafe {
            sgemm_1col_panel_avx2(false, 0, m, j, n, k, 0, k, a, &b[j * k..(j + 1) * k], c_ptr);
        }
        j += 1;
    }
}

/// L1d-resident Q8_0 fused unpack + `3×4` register-blocked AVX2+FMA GEMM
/// writing columns `col_start..col_end` into row-major `C[m, ldc]`.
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
    if k == 0 {
        for i in 0..m {
            // SAFETY: Columns `col_start..col_end` of row `i` are exclusively owned.
            unsafe {
                std::ptr::write_bytes(c_ptr.add(i * ldc + col_start), 0, cols);
            }
        }
        return;
    }

    let panel_k = k.min(AVX2_K_PANEL);
    let panel_n = cols.min(AVX2_N_PANEL);
    assert!(
        w_tile.len() >= panel_n * panel_k,
        "sgemm_nt_q8_cols_avx2: w_tile too small"
    );

    let mut local_j = 0usize;
    while local_j < cols {
        let nb = (cols - local_j).min(AVX2_N_PANEL);
        let mut k_off = 0usize;
        while k_off < k {
            let kt = (k - k_off).min(AVX2_K_PANEL);
            for r in 0..nb {
                let row_start = (local_j + r) * k + k_off;
                let raw_slice = &b_raw[row_start..row_start + kt];
                let dst_slice = &mut w_tile[r * kt..(r + 1) * kt];
                // SAFETY: `avx2` + `fma` active; slices both have exact length `kt`.
                unsafe {
                    unpack_i8_to_f32_avx2(raw_slice, dst_slice);
                }
            }
            // SAFETY: `w_tile[..nb * kt]` populated and columns `col_start + local_j..+nb` owned.
            unsafe {
                consume_panel_avx2(
                    k_off > 0,
                    m,
                    col_start + local_j,
                    nb,
                    ldc,
                    k,
                    k_off,
                    kt,
                    a,
                    w_tile,
                    c_ptr,
                );
            }
            k_off += kt;
        }
        local_j += nb;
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
pub(super) unsafe fn unpack_q4_0_to_f32_avx2(
    src: &[u8],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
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
pub(super) unsafe fn unpack_q5_0_to_f32_avx2(
    src: &[u8],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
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

    let panel_k = k.min(AVX2_K_PANEL);
    let panel_n = cols.min(AVX2_N_PANEL);
    assert!(w_tile.len() >= panel_n * panel_k);

    let mut local_j = 0usize;
    while local_j < cols {
        let nb = (cols - local_j).min(AVX2_N_PANEL);
        let mut k_off = 0usize;
        while k_off < k {
            let kt = (k - k_off).min(AVX2_K_PANEL);
            let b_off = (k_off / Q4_BLOCK_ELEMS) * Q4_BLOCK_BYTES;
            let b_len = (kt / Q4_BLOCK_ELEMS) * Q4_BLOCK_BYTES;
            for r in 0..nb {
                let row_byte_start = (local_j + r) * row_bytes + b_off;
                let raw_slice = &b_raw[row_byte_start..row_byte_start + b_len];
                let dst_slice = &mut w_tile[r * kt..(r + 1) * kt];
                // SAFETY: `avx2` + `fma` active; bounds verified above.
                unsafe {
                    unpack_q4_0_to_f32_avx2(raw_slice, dst_slice, 1, kt);
                }
            }
            // SAFETY: `w_tile[..nb * kt]` populated and columns `col_start + local_j..+nb` owned.
            unsafe {
                consume_panel_avx2(
                    k_off > 0,
                    m,
                    col_start + local_j,
                    nb,
                    ldc,
                    k,
                    k_off,
                    kt,
                    a,
                    w_tile,
                    c_ptr,
                );
            }
            k_off += kt;
        }
        local_j += nb;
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

    let panel_k = k.min(AVX2_K_PANEL);
    let panel_n = cols.min(AVX2_N_PANEL);
    assert!(w_tile.len() >= panel_n * panel_k);

    let mut local_j = 0usize;
    while local_j < cols {
        let nb = (cols - local_j).min(AVX2_N_PANEL);
        let mut k_off = 0usize;
        while k_off < k {
            let kt = (k - k_off).min(AVX2_K_PANEL);
            let b_off = (k_off / Q5_BLOCK_ELEMS) * Q5_BLOCK_BYTES;
            let b_len = (kt / Q5_BLOCK_ELEMS) * Q5_BLOCK_BYTES;
            for r in 0..nb {
                let row_byte_start = (local_j + r) * row_bytes + b_off;
                let raw_slice = &b_raw[row_byte_start..row_byte_start + b_len];
                let dst_slice = &mut w_tile[r * kt..(r + 1) * kt];
                // SAFETY: `avx2` + `fma` active; bounds verified above.
                unsafe {
                    unpack_q5_0_to_f32_avx2(raw_slice, dst_slice, 1, kt);
                }
            }
            // SAFETY: `w_tile[..nb * kt]` populated and columns `col_start + local_j..+nb` owned.
            unsafe {
                consume_panel_avx2(
                    k_off > 0,
                    m,
                    col_start + local_j,
                    nb,
                    ldc,
                    k,
                    k_off,
                    kt,
                    a,
                    w_tile,
                    c_ptr,
                );
            }
            k_off += kt;
        }
        local_j += nb;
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
pub(super) unsafe fn unpack_q6_0_to_f32_avx2(
    src: &[u8],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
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

    let panel_k = k.min(AVX2_K_PANEL);
    let panel_n = cols.min(AVX2_N_PANEL);
    assert!(w_tile.len() >= panel_n * panel_k);

    let mut local_j = 0usize;
    while local_j < cols {
        let nb = (cols - local_j).min(AVX2_N_PANEL);
        let mut k_off = 0usize;
        while k_off < k {
            let kt = (k - k_off).min(AVX2_K_PANEL);
            let b_off = (k_off / Q6_BLOCK_ELEMS) * Q6_BLOCK_BYTES;
            let b_len = (kt / Q6_BLOCK_ELEMS) * Q6_BLOCK_BYTES;
            for r in 0..nb {
                let row_byte_start = (local_j + r) * row_bytes + b_off;
                let raw_slice = &b_raw[row_byte_start..row_byte_start + b_len];
                let dst_slice = &mut w_tile[r * kt..(r + 1) * kt];
                // SAFETY: `avx2` + `fma` active; bounds verified above.
                unsafe {
                    unpack_q6_0_to_f32_avx2(raw_slice, dst_slice, 1, kt);
                }
            }
            // SAFETY: `w_tile[..nb * kt]` populated and columns `col_start + local_j..+nb` owned.
            unsafe {
                consume_panel_avx2(
                    k_off > 0,
                    m,
                    col_start + local_j,
                    nb,
                    ldc,
                    k,
                    k_off,
                    kt,
                    a,
                    w_tile,
                    c_ptr,
                );
            }
            k_off += kt;
        }
        local_j += nb;
    }
}

/// 8-wide AVX2+FMA SwiGLU activation (`gate[j] = (gate[j] * up[j]) / (1 + exp(-gate[j]))`).
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn swiglu_inplace_avx2(gate: &mut [f32], up: &[f32]) {
    let n = gate.len();
    assert_eq!(n, up.len());
    let mut j = 0usize;
    {
        let g_ptr = gate.as_mut_ptr();
        let u_ptr = up.as_ptr();
        // SAFETY: `avx2` + `fma` verified by caller; `j + 8 <= n` on all SIMD loads/stores.
        unsafe {
            let v_neg_zero = _mm256_set1_ps(-0.0);
            let v_min_x = _mm256_set1_ps(-87.0);
            let v_max_x = _mm256_set1_ps(87.0);
            let v_log2e = _mm256_set1_ps(core::f32::consts::LOG2_E);
            let v_ln2_hi = _mm256_set1_ps(0.693_145_75);
            let v_ln2_lo = _mm256_set1_ps(1.428_606_8e-6);
            let v_c5 = _mm256_set1_ps(0.008_333_334);
            let v_c4 = _mm256_set1_ps(0.041_666_668);
            let v_c3 = _mm256_set1_ps(0.166_666_67);
            let v_c2 = _mm256_set1_ps(0.5);
            let v_one = _mm256_set1_ps(1.0);
            let v_bias = _mm256_set1_epi32(127);

            while j + 8 <= n {
                let vg = _mm256_loadu_ps(g_ptr.add(j));
                let vu = _mm256_loadu_ps(u_ptr.add(j));
                let neg_g = _mm256_xor_ps(vg, v_neg_zero);
                let xc = _mm256_min_ps(v_max_x, _mm256_max_ps(v_min_x, neg_g));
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
                let exp_val = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
                let out = _mm256_div_ps(_mm256_mul_ps(vg, vu), _mm256_add_ps(v_one, exp_val));
                _mm256_storeu_ps(g_ptr.add(j), out);
                j += 8;
            }
        }
    }
    while j < n {
        let e = super::fast_exp_clamped(-gate[j]);
        gate[j] = (gate[j] * up[j]) / (1.0 + e);
        j += 1;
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
