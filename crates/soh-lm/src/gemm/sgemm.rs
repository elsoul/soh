//! Dense `SGEMM` (`A @ B^T`) and fused/tiled `Q8_0` matrix multiplication dispatchers.

use super::*;

/// Computes `C[m, n] = A[m, k] @ B[n, k]^T` (all row-major, overwriting `C`).
///
/// `A` has shape `[m, k]`, `B` has shape `[n, k]`, and `C` has shape `[m, n]`.
#[cfg(target_os = "macos")]
pub(crate) fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    assert!(a.len() >= m * k, "sgemm_nt: A too small");
    assert!(b.len() >= n * k, "sgemm_nt: B too small");
    assert!(c.len() >= m * n, "sgemm_nt: C too small");
    let mi = i32::try_from(m).expect("sgemm_nt: m exceeds i32");
    let ni = i32::try_from(n).expect("sgemm_nt: n exceeds i32");
    let ki = i32::try_from(k).expect("sgemm_nt: k exceeds i32");
    // SAFETY: All three slices have been bounds-checked for at least `m*k`,
    // `n*k`, and `m*n` contiguous `f32` elements respectively, `a` and `b` are
    // immutable borrows, `c` is an exclusive mutable borrow (non-aliasing),
    // and row-major leading dimensions match `k`, `k`, and `n`.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            mi,
            ni,
            ki,
            1.0,
            a.as_ptr(),
            ki,
            b.as_ptr(),
            ki,
            0.0,
            c.as_mut_ptr(),
            ni,
        );
    }
}

/// Computes `C[m, n] = A[m, k] @ B[n, k]^T` via OpenBLAS on non-macOS targets
/// when `feature = "cblas"` is enabled.
#[cfg(all(not(target_os = "macos"), feature = "cblas"))]
pub(crate) fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    assert!(a.len() >= m * k, "sgemm_nt: A too small");
    assert!(b.len() >= n * k, "sgemm_nt: B too small");
    assert!(c.len() >= m * n, "sgemm_nt: C too small");
    let mi = i32::try_from(m).expect("sgemm_nt: m exceeds i32");
    let ni = i32::try_from(n).expect("sgemm_nt: n exceeds i32");
    let ki = i32::try_from(k).expect("sgemm_nt: k exceeds i32");
    // SAFETY: All three slices have been bounds-checked for at least `m*k`,
    // `n*k`, and `m*n` contiguous `f32` elements respectively, `a` and `b` are
    // immutable borrows, `c` is an exclusive mutable borrow (non-aliasing),
    // and row-major leading dimensions match `k`, `k`, and `n`.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            mi,
            ni,
            ki,
            1.0,
            a.as_ptr(),
            ki,
            b.as_ptr(),
            ki,
            0.0,
            c.as_mut_ptr(),
            ni,
        );
    }
}

/// Pure-Rust fallback for `C[m, n] = A[m, k] @ B[n, k]^T` (row-major).
#[cfg(any(all(not(target_os = "macos"), not(feature = "cblas")), test))]
pub(crate) fn sgemm_nt_fallback(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert!(a.len() >= m * k, "sgemm_nt_fallback: A too small");
    assert!(b.len() >= n * k, "sgemm_nt_fallback: B too small");
    assert!(c.len() >= m * n, "sgemm_nt_fallback: C too small");
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for (j, out) in c_row.iter_mut().enumerate() {
            let b_row = &b[j * k..(j + 1) * k];
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            let mut sum2 = 0.0f32;
            let mut sum3 = 0.0f32;
            let chunks = k / 4;
            for ch in 0..chunks {
                let idx = ch * 4;
                sum0 += a_row[idx] * b_row[idx];
                sum1 += a_row[idx + 1] * b_row[idx + 1];
                sum2 += a_row[idx + 2] * b_row[idx + 2];
                sum3 += a_row[idx + 3] * b_row[idx + 3];
            }
            let mut sum = (sum0 + sum1) + (sum2 + sum3);
            for idx in (chunks * 4)..k {
                sum += a_row[idx] * b_row[idx];
            }
            *out = sum;
        }
    }
}

#[cfg(all(not(target_os = "macos"), not(feature = "cblas")))]
#[inline]
pub(crate) fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection just verified both `avx2`
            // and `fma` on this `x86_64` CPU.
            unsafe {
                avx2::sgemm_nt_avx2(m, n, k, a, b, c);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on all `aarch64` targets.
        unsafe {
            neon::sgemm_nt_neon(m, n, k, a, b, c);
        }
        return;
    }
    #[allow(unreachable_code)]
    sgemm_nt_fallback(m, n, k, a, b, c);
}

/// Computes `C[m, n] = A[m, k] @ (i8_to_f32(B_q8[n, k]))^T` (unscaled Q8_0 rows).
///
/// - On `aarch64` targets (architectural NEON: `m <= 3` incremental decode steps on
///   macOS Apple Silicon while keeping Apple `Accelerate` AMX for `m >= 4`, and all
///   `m` on Linux/Windows ARM64 without `cblas`), streams raw `i8` weights directly
///   into exact IEEE-754 FP32 NEON registers without unpacking `w_tile`.
/// - On non-macOS `x86_64` builds without `cblas` (AVX2+FMA), streams 4-row
///   L1d-resident micro-tiles through a `3×4` register-blocked FMA kernel.
/// - Otherwise unpacks `b_raw` into `w_tile[..n * k]` and delegates to `sgemm_nt`.
#[inline]
pub(crate) fn sgemm_nt_q8(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    w_tile: &mut [f32],
    c: &mut [f32],
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(a.len() >= m * k, "sgemm_nt_q8: A too small");
    assert_eq!(b_raw.len(), n * k, "sgemm_nt_q8: B_q8 size mismatch");
    assert!(c.len() >= m * n, "sgemm_nt_q8: C too small");
    if k == 0 {
        c[..m * n].fill(0.0);
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(all(not(target_os = "macos"), not(feature = "cblas"))) || m <= 3 {
            // SAFETY: NEON is architectural on `aarch64`. For `m <= 3` on macOS
            // Apple Silicon (and all `m` on Linux/Windows ARM64), streaming `i8`
            // weights directly in NEON registers avoids unpacking a `4×` FP32
            // `w_tile` while keeping Apple AMX (`cblas_sgemm`) for `m >= 4`.
            unsafe {
                neon::sgemm_nt_q8_neon(m, n, k, a, b_raw, c);
            }
            return;
        }
    }
    #[cfg(all(
        not(target_os = "macos"),
        not(feature = "cblas"),
        target_arch = "x86_64"
    ))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection just verified both `avx2`
            // and `fma` on this `x86_64` CPU.
            unsafe {
                avx2::sgemm_nt_q8_avx2(m, n, k, a, b_raw, w_tile, c);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        assert!(w_tile.len() >= n * k, "sgemm_nt_q8: w_tile too small");
        unpack_i8_to_f32(b_raw, &mut w_tile[..n * k]);
        sgemm_nt(m, n, k, a, &w_tile[..n * k], c);
    }
}
