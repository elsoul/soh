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
use super::panel_4row::{sgemm_4rows_panel_avx2, AVX2_K_PANEL, AVX2_N_PANEL};
#[cfg(not(feature = "cblas"))]
use super::vec_ops::hsum256;
#[cfg(not(feature = "cblas"))]
use core::arch::x86_64::{
    __m128, __m256, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_shuffle_ps,
    _mm256_unpackhi_ps, _mm256_unpacklo_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadu_ps,
    _mm_movehl_ps, _mm_shuffle_ps, _mm_storeu_ps,
};

/// Fast single-column (`1` unpacked row of `B`) 4-way unrolled AVX2+FMA helper
/// over rows `i0..i_end` of `A`.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sgemm_1col_panel_avx2(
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
pub(super) unsafe fn consume_panel_avx2(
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
pub(in crate::gemm) unsafe fn sgemm_nt_avx2(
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
