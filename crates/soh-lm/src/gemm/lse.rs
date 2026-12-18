//! Vectorized online log-sum-exp tile updates for `lm_head` vocabulary sweeps.

use super::*;

/// Unrolled sum of `exp(v - max_val)` for auto-vectorized NEON/SSE execution.
#[cfg(any(not(target_os = "macos"), test))]
#[inline]
pub(super) fn sum_exp_shifted(row: &[f32], max_val: f32) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let (chunks, rem) = row.as_chunks::<4>();
    for ch in chunks {
        s0 += fast_exp_neg(ch[0] - max_val);
        s1 += fast_exp_neg(ch[1] - max_val);
        s2 += fast_exp_neg(ch[2] - max_val);
        s3 += fast_exp_neg(ch[3] - max_val);
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for &v in rem {
        total += fast_exp_neg(v - max_val);
    }
    total
}

/// Pure-Rust fallback updating online log-sum-exp `(row_max, row_sum_exp)`
/// from one unscaled `lm_head` tile row and its per-vocabulary `scales`.
/// Overwrites `row` in-place. Returns `false` if any non-finite value occurs.
#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn lm_head_tile_lse_row_fallback(
    row: &mut [f32],
    scales: &[f32],
    row_max: &mut f32,
    row_sum_exp: &mut f32,
) -> bool {
    assert_eq!(row.len(), scales.len());
    if row.is_empty() {
        return true;
    }
    let mut tile_max = f32::NEG_INFINITY;
    for j in 0..row.len() {
        let v = row[j] * scales[j];
        row[j] = v;
        if v > tile_max {
            tile_max = v;
        }
    }
    if !tile_max.is_finite() {
        return false;
    }
    let old_max = *row_max;
    let new_max = old_max.max(tile_max);
    let carry = if old_max.is_finite() {
        *row_sum_exp * fast_exp_neg(old_max - new_max)
    } else {
        0.0f32
    };
    *row_max = new_max;
    *row_sum_exp = carry + sum_exp_shifted(row, new_max);
    true
}

/// Updates online log-sum-exp `(row_max, row_sum_exp)` from one unscaled
/// `lm_head` tile row and its per-vocabulary `scales`, overwriting `row`
/// in-place. Returns `false` if the tile produces a non-finite maximum.
#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn lm_head_tile_lse_row(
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
    let n_i32 = i32::try_from(n).expect("lm_head_tile_lse_row: n exceeds i32");
    let mut tile_max = f32::NEG_INFINITY;
    let ptr = row.as_mut_ptr();
    // SAFETY: `row` and `scales` have equal length `n`; `vDSP_vmul` supports
    // in-place output (`C == A`) via a single mutable pointer, and `vDSP_maxv`
    // reads `n` contiguous `f32`s.
    unsafe {
        vDSP_vmul(ptr, 1, scales.as_ptr(), 1, ptr, 1, n);
        vDSP_maxv(ptr, 1, &mut tile_max, n);
    }
    if !tile_max.is_finite() {
        return false;
    }
    let old_max = *row_max;
    let new_max = old_max.max(tile_max);
    let carry = if old_max.is_finite() {
        *row_sum_exp * (old_max - new_max).exp()
    } else {
        0.0f32
    };
    let neg_new_max = -new_max;
    let mut tile_sum = 0.0f32;
    // SAFETY: `row` has length `n == n_i32 as usize`; `vDSP_vsadd` and `vvexpf`
    // both support in-place operation (`y == x`) via a single mutable pointer,
    // and `vDSP_sve` sums `n` items.
    unsafe {
        vDSP_vsadd(ptr, 1, &neg_new_max, ptr, 1, n);
        vvexpf(ptr, ptr, &n_i32);
        vDSP_sve(ptr, 1, &mut tile_sum, n);
    }
    *row_max = new_max;
    *row_sum_exp = carry + tile_sum;
    true
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn lm_head_tile_lse_row(
    row: &mut [f32],
    scales: &[f32],
    row_max: &mut f32,
    row_sum_exp: &mut f32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection just verified both `avx2`
            // and `fma` on this `x86_64` CPU.
            return unsafe { avx2::lm_head_tile_lse_row_avx2(row, scales, row_max, row_sum_exp) };
        }
    }
    lm_head_tile_lse_row_fallback(row, scales, row_max, row_sum_exp)
}

/// Pure-Rust fallback updating online log-sum-exp `(row_max, row_sum_exp)`
/// from one already-scaled `lm_head` tile row (e.g. Q6_0). Returns `false` if
/// any non-finite value occurs.
#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn lm_head_tile_lse_row_unscaled_fallback(
    row: &mut [f32],
    row_max: &mut f32,
    row_sum_exp: &mut f32,
) -> bool {
    if row.is_empty() {
        return true;
    }
    let mut tile_max = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > tile_max {
            tile_max = v;
        }
    }
    if !tile_max.is_finite() {
        return false;
    }
    let old_max = *row_max;
    let new_max = old_max.max(tile_max);
    let carry = if old_max.is_finite() {
        *row_sum_exp * fast_exp_neg(old_max - new_max)
    } else {
        0.0f32
    };
    *row_max = new_max;
    *row_sum_exp = carry + sum_exp_shifted(row, new_max);
    true
}

/// Updates online log-sum-exp `(row_max, row_sum_exp)` from one already-scaled
/// `lm_head` tile row (e.g. Q6_0), overwriting `row` in-place. Returns `false`
/// if the tile produces a non-finite maximum.
#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn lm_head_tile_lse_row_unscaled(
    row: &mut [f32],
    row_max: &mut f32,
    row_sum_exp: &mut f32,
) -> bool {
    let n = row.len();
    if n == 0 {
        return true;
    }
    let n_i32 = i32::try_from(n).expect("lm_head_tile_lse_row_unscaled: n exceeds i32");
    let mut tile_max = f32::NEG_INFINITY;
    let ptr = row.as_mut_ptr();
    // SAFETY: `row` has length `n` contiguous `f32`s.
    unsafe {
        vDSP_maxv(ptr, 1, &mut tile_max, n);
    }
    if !tile_max.is_finite() {
        return false;
    }
    let old_max = *row_max;
    let new_max = old_max.max(tile_max);
    let carry = if old_max.is_finite() {
        *row_sum_exp * (old_max - new_max).exp()
    } else {
        0.0f32
    };
    let neg_new_max = -new_max;
    let mut tile_sum = 0.0f32;
    // SAFETY: `row` has length `n == n_i32 as usize`; `vDSP_vsadd` and `vvexpf`
    // both support in-place operation (`y == x`) via a single mutable pointer,
    // and `vDSP_sve` sums `n` items.
    unsafe {
        vDSP_vsadd(ptr, 1, &neg_new_max, ptr, 1, n);
        vvexpf(ptr, ptr, &n_i32);
        vDSP_sve(ptr, 1, &mut tile_sum, n);
    }
    *row_max = new_max;
    *row_sum_exp = carry + tile_sum;
    true
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn lm_head_tile_lse_row_unscaled(
    row: &mut [f32],
    row_max: &mut f32,
    row_sum_exp: &mut f32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection just verified both `avx2`
            // and `fma` on this `x86_64` CPU.
            return unsafe { avx2::lm_head_tile_lse_row_unscaled_avx2(row, row_max, row_sum_exp) };
        }
    }
    lm_head_tile_lse_row_unscaled_fallback(row, row_max, row_sum_exp)
}
