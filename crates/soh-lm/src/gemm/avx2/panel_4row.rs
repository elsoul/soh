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
use super::vec_ops::{hsum256, hsum4x256_ps};
#[cfg(not(feature = "cblas"))]
use core::arch::x86_64::{
    __m128, __m256, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_shuffle_ps,
    _mm256_unpackhi_ps, _mm256_unpacklo_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadu_ps,
    _mm_movehl_ps, _mm_shuffle_ps, _mm_storeu_ps,
};

/// L1d-resident K-panel width (`256` floats = `8` blocks of 32 = `1 KiB` per row)
/// and N-panel width (`16` rows × `1 KiB` = `16 KiB` in `w_tile`, leaving `16 KiB`
/// of a 32 KiB L1d cache free for the `3 × 256` = `3 KiB` active `A` micro-panel).
#[cfg(not(feature = "cblas"))]
pub(in crate::gemm) const AVX2_K_PANEL: usize = 256;
#[cfg(not(feature = "cblas"))]
pub(in crate::gemm) const AVX2_N_PANEL: usize = 16;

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
pub(super) unsafe fn sgemm_4rows_panel_avx2<const ACCUM: bool>(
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
