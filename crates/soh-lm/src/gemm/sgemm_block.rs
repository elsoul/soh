//! Sub-byte block-quantized (`Q6_0`, `Q4_0`, `Q5_0`) matrix multiplication dispatchers.

use super::*;

/// Computes `C[m, n] = A[m, k] @ B_q6[n, k]^T` (already block-scaled `Q6_0` rows).
#[inline]
pub(crate) fn sgemm_nt_q6(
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
    assert!(k > 0 && k.is_multiple_of(Q6_BLOCK_ELEMS));
    let row_bytes = (k / Q6_BLOCK_ELEMS) * Q6_BLOCK_BYTES;
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), n * row_bytes);
    assert!(c.len() >= m * n);

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
            || m <= MACOS_FUSED_NEON_Q6_MAX_M
        {
            // SAFETY: NEON is architectural on `aarch64`.
            unsafe {
                neon::sgemm_nt_q6_neon(m, n, k, a, b_raw, c);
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
            // SAFETY: Runtime check verified `avx2` + `fma`.
            unsafe {
                avx2::sgemm_nt_q6_avx2(m, n, k, a, b_raw, w_tile, c);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        assert!(w_tile.len() >= n * k);
        unpack_q6_0_to_f32(b_raw, &mut w_tile[..n * k], n, k);
        sgemm_nt(m, n, k, a, &w_tile[..n * k], c);
    }
}

/// Computes `C[m, n] = A[m, k] @ B_q4[n, k]^T` (already block-scaled `Q4_0` rows).
#[inline]
pub(crate) fn sgemm_nt_q4(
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
    assert!(k > 0 && k.is_multiple_of(Q4_BLOCK_ELEMS));
    let row_bytes = (k / Q4_BLOCK_ELEMS) * Q4_BLOCK_BYTES;
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), n * row_bytes);
    assert!(c.len() >= m * n);

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
            || m <= MACOS_FUSED_NEON_MAX_M
        {
            // SAFETY: NEON is architectural on `aarch64`.
            unsafe {
                neon::sgemm_nt_q4_neon(m, n, k, a, b_raw, c);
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
            // SAFETY: Runtime check verified `avx2` + `fma`.
            unsafe {
                avx2::sgemm_nt_q4_avx2(m, n, k, a, b_raw, w_tile, c);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        assert!(w_tile.len() >= n * k);
        unpack_q4_0_to_f32(b_raw, &mut w_tile[..n * k], n, k);
        sgemm_nt(m, n, k, a, &w_tile[..n * k], c);
    }
}

/// Computes `C[m, n] = A[m, k] @ B_q5[n, k]^T` (already block-scaled `Q5_0` rows).
#[inline]
pub(crate) fn sgemm_nt_q5(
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
    assert!(k > 0 && k.is_multiple_of(Q5_BLOCK_ELEMS));
    let row_bytes = (k / Q5_BLOCK_ELEMS) * Q5_BLOCK_BYTES;
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), n * row_bytes);
    assert!(c.len() >= m * n);

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
            || m <= MACOS_FUSED_NEON_Q5_MAX_M
        {
            // SAFETY: NEON is architectural on `aarch64`.
            unsafe {
                neon::sgemm_nt_q5_neon(m, n, k, a, b_raw, c);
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
            // SAFETY: Runtime check verified `avx2` + `fma`.
            unsafe {
                avx2::sgemm_nt_q5_avx2(m, n, k, a, b_raw, w_tile, c);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        assert!(w_tile.len() >= n * k);
        unpack_q5_0_to_f32(b_raw, &mut w_tile[..n * k], n, k);
        sgemm_nt(m, n, k, a, &w_tile[..n * k], c);
    }
}
