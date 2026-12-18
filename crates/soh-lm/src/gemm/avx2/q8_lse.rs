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
use super::panel_4row::{AVX2_K_PANEL, AVX2_N_PANEL};
#[cfg(not(feature = "cblas"))]
use super::panel_tail::consume_panel_avx2;
use super::vec_ops::unpack_i8_to_f32_avx2;
#[cfg(not(feature = "cblas"))]
use core::arch::x86_64::{
    __m128, __m256, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_shuffle_ps,
    _mm256_unpackhi_ps, _mm256_unpacklo_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadu_ps,
    _mm_movehl_ps, _mm_shuffle_ps, _mm_storeu_ps,
};

/// L1d-resident Q8_0 fused unpack + `3×4` register-blocked AVX2+FMA GEMM
/// writing columns `col_start..col_end` into row-major `C[m, ldc]`.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(in crate::gemm) unsafe fn sgemm_nt_q8_cols_avx2(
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
pub(in crate::gemm) unsafe fn sgemm_nt_q8_avx2(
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
pub(in crate::gemm) unsafe fn lm_head_tile_lse_row_avx2(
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
        *row_sum_exp * crate::gemm::fast_exp_neg(old_max - new_max)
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
        tile_sum += crate::gemm::fast_exp_neg(row[j2] - new_max);
        j2 += 1;
    }
    if !tile_sum.is_finite() {
        return false;
    }

    *row_max = new_max;
    *row_sum_exp = carry + tile_sum;
    true
}
