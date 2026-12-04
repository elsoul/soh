//! Matrix multiplication (`SGEMM`), tiled Q8_0 linear projections, and
//! vectorized `lm_head` log-sum-exp helpers.
//!
//! Backend selection:
//! - On macOS, delegates dense `F32` matrix multiplication, `i8 -> f32` weight
//!   unpacking, scale+bias fusion, and `lm_head` online log-sum-exp to Apple's
//!   system `Accelerate` framework (`cblas_sgemm`, `vDSP_*`, `vvexpf` — all
//!   available since macOS 10.4, preserving our macOS 12.0+ deployment target).
//! - On non-macOS targets with the optional `cblas` feature enabled, links
//!   `openblas` (`cblas_sgemm`) for `SGEMM`.
//! - On non-macOS `x86_64` targets, dispatches at runtime (`avx2` + `fma`) to
//!   zero-dependency AVX2+FMA kernels (`unpack_i8_to_f32`, `vma_f32`,
//!   `lm_head_tile_lse_row`, and `2×4` register-blocked `sgemm_nt` when `cblas`
//!   is disabled), falling back cleanly on CPUs without AVX2/FMA.
//! - On all other non-macOS targets (e.g. Linux `aarch64` without `cblas`),
//!   runs pure-Rust fallbacks without external dependencies.
//!
//! This module is the only place in `soh-lm` that contains `unsafe` code
//! (strictly bounds-checked `Accelerate` / `openblas` calls and runtime-checked
//! `x86_64` AVX2+FMA kernels).

use std::time::Instant;

use crate::format::Q8MatrixRef;

/// Target number of `f32` elements per dequantized weight tile (`1M * 4 = 4 MiB`,
/// staying L2-hot on Apple Silicon while cutting BLAS dispatch calls ~4x).
const TARGET_TILE_ELEMS: usize = 1024 * 1024;

/// Maximum output rows dequantized per tile during Q8_0 layer linear projections.
pub(crate) const LAYER_TILE_ROWS: usize = 1024;

/// Maximum vocabulary rows dequantized per tile during `lm_head`
/// (`2048 * 512 * 4 = 4 MiB` for `n_embd = 512`).
pub(crate) const LM_HEAD_TILE_ROWS: usize = 2048;

#[cfg(any(target_os = "macos", feature = "cblas"))]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(any(target_os = "macos", feature = "cblas"))]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(any(target_os = "macos", feature = "cblas"))]
const CBLAS_TRANS: i32 = 112;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );

    fn vDSP_vflt8(a: *const i8, ia: isize, c: *mut f32, ic: isize, n: usize);

    fn vDSP_vmul(
        a: *const f32,
        ia: isize,
        b: *const f32,
        ib: isize,
        c: *mut f32,
        ic: isize,
        n: usize,
    );

    fn vDSP_vma(
        a: *const f32,
        ia: isize,
        b: *const f32,
        ib: isize,
        c: *const f32,
        ic: isize,
        d: *mut f32,
        id: isize,
        n: usize,
    );

    fn vDSP_maxv(a: *const f32, ia: isize, c: *mut f32, n: usize);

    fn vDSP_vsadd(a: *const f32, ia: isize, b: *const f32, c: *mut f32, ic: isize, n: usize);

    fn vDSP_sve(a: *const f32, i: isize, c: *mut f32, n: usize);

    fn vvexpf(y: *mut f32, x: *const f32, n: *const i32);
}

#[cfg(all(not(target_os = "macos"), feature = "cblas"))]
#[link(name = "openblas")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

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
    sgemm_nt_fallback(m, n, k, a, b, c);
}

/// Pure-Rust fallback for signed `i8` (stored as `u8`) to `f32` unpacking.
#[cfg(any(not(target_os = "macos"), test))]
#[inline]
pub(crate) fn unpack_i8_to_f32_fallback(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    for (out, &byte) in dst.iter_mut().zip(src.iter()) {
        *out = f32::from(byte as i8);
    }
}

/// Converts raw `i8` bytes (stored as `u8`) to `f32` without applying row
/// scales; multiplying the much smaller output matrix by `scales[row]` after
/// `sgemm_nt` is algebraically identical and cuts scale multiplications by ~K.
#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn unpack_i8_to_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    // SAFETY: `src` and `dst` have equal length `src.len()`, `src` is an
    // immutable byte slice reinterpreted as `i8` (same size/alignment = 1),
    // and `dst` is an exclusive mutable `f32` slice (non-aliasing).
    unsafe {
        vDSP_vflt8(src.as_ptr().cast::<i8>(), 1, dst.as_mut_ptr(), 1, src.len());
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn unpack_i8_to_f32(src: &[u8], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection just verified both `avx2`
            // and `fma` on this `x86_64` CPU.
            unsafe {
                avx2::unpack_i8_to_f32_avx2(src, dst);
            }
            return;
        }
    }
    unpack_i8_to_f32_fallback(src, dst);
}

/// Computes `dst[j] = a[j] * b[j] + c[j]` for all `j` in `0..dst.len()`.
#[cfg(any(not(target_os = "macos"), test))]
#[inline]
fn vma_f32_fallback(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    for j in 0..n {
        dst[j] = a[j] * b[j] + c[j];
    }
}

#[cfg(target_os = "macos")]
#[inline]
fn vma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    if n == 0 {
        return;
    }
    // SAFETY: `a`, `b`, `c`, and `dst` all have length `n`, with unit stride
    // and non-aliasing `dst`.
    unsafe {
        vDSP_vma(
            a.as_ptr(),
            1,
            b.as_ptr(),
            1,
            c.as_ptr(),
            1,
            dst.as_mut_ptr(),
            1,
            n,
        );
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
fn vma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection just verified both `avx2`
            // and `fma` on this `x86_64` CPU.
            unsafe {
                avx2::vma_f32_avx2(a, b, c, dst);
            }
            return;
        }
    }
    vma_f32_fallback(a, b, c, dst);
}

/// Fast, auto-vectorizable `exp(x)` for `x <= 0.0` (relative error `< 4e-6`).
/// Clamps at `-88.0` where `exp(x)` underflows to zero in `f32`.
#[inline(always)]
pub(crate) fn fast_exp_neg(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let xc = x.max(-88.0);
    let kf = (xc * core::f32::consts::LOG2_E).round();
    let r = (xc - kf * LN2_HI) - kf * LN2_LO;
    let p =
        1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let ki = kf as i32;
    let pow2 = f32::from_bits(((ki + 127) as u32) << 23);
    p * pow2
}

/// Unrolled sum of `exp(v - max_val)` for auto-vectorized NEON/SSE execution.
#[cfg(any(not(target_os = "macos"), test))]
#[inline]
fn sum_exp_shifted(row: &[f32], max_val: f32) -> f32 {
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
    // SAFETY: `row` and `scales` have equal length `n`; `vDSP_vmul` supports
    // in-place output (`C == A`), and `vDSP_maxv` reads `n` contiguous `f32`s.
    unsafe {
        vDSP_vmul(row.as_ptr(), 1, scales.as_ptr(), 1, row.as_mut_ptr(), 1, n);
        vDSP_maxv(row.as_ptr(), 1, &mut tile_max, n);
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
    // both support in-place operation (`y == x`), and `vDSP_sve` sums `n` items.
    unsafe {
        vDSP_vsadd(row.as_ptr(), 1, &neg_new_max, row.as_mut_ptr(), 1, n);
        vvexpf(row.as_mut_ptr(), row.as_ptr(), &n_i32);
        vDSP_sve(row.as_ptr(), 1, &mut tile_sum, n);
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

/// Zero-dependency runtime-dispatched `x86_64` AVX2+FMA kernels for non-macOS
/// builds. Every function here requires `avx2` + `fma` verified at runtime by
/// its caller and performs explicit slice bounds checks before any raw pointer
/// operation.
#[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
mod avx2 {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_castsi256_ps, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32,
        _mm256_cvtps_epi32, _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_loadu_ps, _mm256_max_ps,
        _mm256_mul_ps, _mm256_round_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_slli_epi32, _mm256_storeu_ps, _mm256_sub_ps, _mm_cvtsi64_si128, _MM_FROUND_NO_EXC,
        _MM_FROUND_TO_NEAREST_INT,
    };

    #[cfg(not(feature = "cblas"))]
    use core::arch::x86_64::__m256;

    /// 8-wide AVX2 signed `i8` (stored as `u8`) to `f32` unpacking + scalar tail.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn unpack_i8_to_f32_avx2(src: &[u8], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        let n = src.len();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let raw8 = i64::from_ne_bytes([
                src[i],
                src[i + 1],
                src[i + 2],
                src[i + 3],
                src[i + 4],
                src[i + 5],
                src[i + 6],
                src[i + 7],
            ]);
            // SAFETY: `i + 8 <= n == dst.len()`, so `dst_ptr.add(i)` points to
            // 8 contiguous writable `f32` elements; `avx2` is enabled by
            // `#[target_feature]`.
            unsafe {
                let v_i8 = _mm_cvtsi64_si128(raw8);
                let v_i32 = _mm256_cvtepi8_epi32(v_i8);
                let v_f32 = _mm256_cvtepi32_ps(v_i32);
                _mm256_storeu_ps(dst_ptr.add(i), v_f32);
            }
            i += 8;
        }
        while i < n {
            dst[i] = f32::from(src[i] as i8);
            i += 1;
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

    /// Horizontal sum of 8 `f32` lanes in an AVX2 register.
    #[cfg(not(feature = "cblas"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum256(v: __m256) -> f32 {
        let mut lanes = [0.0f32; 8];
        // SAFETY: `lanes` is a valid writable 8-element `f32` stack array.
        unsafe {
            _mm256_storeu_ps(lanes.as_mut_ptr(), v);
        }
        ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
            + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]))
    }

    /// Zero-allocation AVX2+FMA `2×4` register-blocked `C[m, n] = A[m, k] @ B[n, k]^T`.
    ///
    /// Keeps 8 YMM accumulators (`2` rows of `A` × `4` rows of `B`) plus 3
    /// working vectors (`a0`, `a1`, `b`), staying well inside the 16 YMM
    /// architectural registers without spilling. Outer-looping over `j` (4 rows
    /// of `B`) streams the large `B` tile through L1 once while reusing the
    /// compact `A` matrix across all `m` rows.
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
        let k8 = k & !7;

        // 1. Main `n` loop: blocks of 4 rows of `B`.
        let mut j = 0usize;
        while j + 4 <= n {
            // SAFETY: `j + 3 < n` and `b.len() >= n * k`, so each row pointer
            // spans `k` valid `f32` elements.
            let (b0_ptr, b1_ptr, b2_ptr, b3_ptr) = unsafe {
                (
                    b_ptr.add(j * k),
                    b_ptr.add((j + 1) * k),
                    b_ptr.add((j + 2) * k),
                    b_ptr.add((j + 3) * k),
                )
            };

            // 1a. `2×4` micro-kernel (2 rows of `A` × 4 rows of `B`).
            let mut i = 0usize;
            while i + 2 <= m {
                // SAFETY: `i + 1 < m`, `j + 3 < n`, `a.len() >= m * k`,
                // `b.len() >= n * k`, and `k8 <= k`; every `p..p + 8` and
                // tail `p < k` access is strictly in bounds.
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
                let row0 = i * n + j;
                c[row0] = sums[0];
                c[row0 + 1] = sums[1];
                c[row0 + 2] = sums[2];
                c[row0 + 3] = sums[3];
                let row1 = (i + 1) * n + j;
                c[row1] = sums[4];
                c[row1 + 1] = sums[5];
                c[row1 + 2] = sums[6];
                c[row1 + 3] = sums[7];
                i += 2;
            }

            // 1b. Odd `m` tail: `1×4` micro-kernel.
            if i < m {
                // SAFETY: `i < m`, `j + 3 < n`, `a.len() >= m * k`,
                // `b.len() >= n * k`, and `k8 <= k`.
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
                let row0 = i * n + j;
                c[row0] = sums[0];
                c[row0 + 1] = sums[1];
                c[row0 + 2] = sums[2];
                c[row0 + 3] = sums[3];
            }

            j += 4;
        }

        // 2. Remainder `n` loop (`1..3` trailing rows of `B`).
        while j < n {
            // SAFETY: `j < n` and `b.len() >= n * k`.
            let bj_ptr = unsafe { b_ptr.add(j * k) };
            for i in 0..m {
                // SAFETY: `i < m`, `j < n`, `a.len() >= m * k`,
                // `b.len() >= n * k`, and `k8 <= k`.
                let sum = unsafe {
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
                    s
                };
                c[i * n + j] = sum;
            }
            j += 1;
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
}

/// Chooses the row tile size for a layer matrix of width `cols` so the
/// dequantized tile stays compact in L2 cache while minimizing BLAS calls.
#[inline]
pub(crate) fn tile_rows_for_layer(cols: usize) -> usize {
    if cols == 0 {
        return 1;
    }
    (TARGET_TILE_ELEMS / cols).clamp(1, LAYER_TILE_ROWS)
}

/// Chooses the row tile size for `lm_head` of width `cols`.
#[inline]
pub(crate) fn tile_rows_for_lm_head(cols: usize) -> usize {
    if cols == 0 {
        return 1;
    }
    (TARGET_TILE_ELEMS / cols).clamp(1, LM_HEAD_TILE_ROWS)
}

/// Computes `out[m, n] = x[m, k] @ weight[n, k]^T + bias[n]` using row tiles
/// into reusable `w_tile` and `y_tile` buffers. Returns `false` immediately
/// when `deadline` has elapsed between tiles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q8_0(
    buf: &[u8],
    x: &[f32],
    m: usize,
    weight: &Q8MatrixRef,
    bias: &[f32],
    out: &mut [f32],
    w_tile: &mut Vec<f32>,
    y_tile: &mut Vec<f32>,
    deadline: Option<Instant>,
) -> bool {
    let n = weight.rows;
    let k = weight.cols;
    assert_eq!(bias.len(), n);
    assert!(x.len() >= m * k);
    assert!(out.len() >= m * n);
    if m == 0 || n == 0 {
        return true;
    }

    let tile_n = tile_rows_for_layer(k).min(n);
    if w_tile.len() < tile_n * k {
        w_tile.resize(tile_n * k, 0.0);
    }
    if y_tile.len() < m * tile_n {
        y_tile.resize(m * tile_n, 0.0);
    }

    let mut row = 0usize;
    while row < n {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return false;
            }
        }
        let end = (row + tile_n).min(n);
        let tn = end - row;
        let raw = weight.row_bytes(buf, row, end);
        unpack_i8_to_f32(raw, &mut w_tile[..tn * k]);
        sgemm_nt(m, tn, k, x, &w_tile[..tn * k], &mut y_tile[..m * tn]);

        let scales = &weight.scales[row..end];
        let biases = &bias[row..end];
        for i in 0..m {
            let src_row = &y_tile[i * tn..(i + 1) * tn];
            let dst_row = &mut out[i * n + row..i * n + end];
            vma_f32(src_row, scales, biases, dst_row);
        }
        row = end;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgemm_nt_matches_pure_rust_fallback() {
        for &(m, n, k) in &[
            (0, 5, 3),
            (5, 0, 3),
            (5, 3, 0),
            (1, 1, 1),
            (1, 1, 7),
            (1, 1, 8),
            (1, 1, 9),
            (2, 4, 8),
            (3, 5, 17),
            (7, 13, 19),
            (11, 29, 67),
        ] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
            let b: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32 - 3.0) * 0.3).collect();
            let mut c_fast = vec![0.0f32; m * n];
            let mut c_ref = vec![0.0f32; m * n];
            sgemm_nt(m, n, k, &a, &b, &mut c_fast);
            sgemm_nt_fallback(m, n, k, &a, &b, &mut c_ref);
            for (i, (x, y)) in c_fast.iter().zip(c_ref.iter()).enumerate() {
                assert!(
                    (x - y).abs() < 1e-4,
                    "shape=({m},{n},{k}) idx {i}: fast={x} ref={y}"
                );
            }
        }
    }

    #[test]
    fn unpack_i8_to_f32_is_bit_exact_for_all_256_bytes() {
        for &len in &[0usize, 1, 7, 8, 9, 15, 19, 256] {
            let src: Vec<u8> = (0..len).map(|i| (i & 0xFF) as u8).collect();
            let mut fast = vec![0.0f32; len];
            let mut ref_out = vec![0.0f32; len];
            unpack_i8_to_f32(&src, &mut fast);
            unpack_i8_to_f32_fallback(&src, &mut ref_out);
            assert_eq!(fast, ref_out, "len={len}");
        }
    }

    #[test]
    fn vma_f32_matches_pure_rust_fallback() {
        for &len in &[0usize, 1, 7, 8, 9, 37, 67] {
            let a: Vec<f32> = (0..len).map(|i| (i as f32 - 18.0) * 0.37).collect();
            let b: Vec<f32> = (0..len).map(|i| ((i % 9) as f32 - 4.0) * 0.13).collect();
            let c: Vec<f32> = (0..len).map(|i| (i as f32) * -0.05).collect();
            let mut fast = vec![0.0f32; len];
            let mut ref_out = vec![0.0f32; len];
            vma_f32(&a, &b, &c, &mut fast);
            vma_f32_fallback(&a, &b, &c, &mut ref_out);
            for (i, (x, y)) in fast.iter().zip(ref_out.iter()).enumerate() {
                assert!((x - y).abs() < 1e-5, "len={len} idx {i}: fast={x} ref={y}");
            }
        }
    }

    #[test]
    fn lm_head_tile_lse_matches_pure_rust_fallback_across_multiple_tiles() {
        // Empty tile is a no-op returning true.
        let (mut m0, mut s0) = (f32::NEG_INFINITY, 0.0f32);
        assert!(lm_head_tile_lse_row(&mut [], &[], &mut m0, &mut s0));
        assert_eq!(m0, f32::NEG_INFINITY);
        assert_eq!(s0, 0.0);

        // Multiple tile sizes including len=1 and non-multiples of 8.
        for &(len1, len2) in &[(1usize, 1usize), (7, 13), (29, 67), (64, 64)] {
            let total = len1 + len2;
            let scales: Vec<f32> = (0..total).map(|i| 0.01 + (i % 7) as f32 * 0.002).collect();
            let tile1: Vec<f32> = (0..len1).map(|i| (i as f32 - 30.0) * 1.7).collect();
            let tile2: Vec<f32> = (0..len2).map(|i| (i as f32 - 10.0) * 2.1).collect();

            let (mut m_fast, mut s_fast) = (f32::NEG_INFINITY, 0.0f32);
            let (mut m_ref, mut s_ref) = (f32::NEG_INFINITY, 0.0f32);

            let mut r1a = tile1.clone();
            let mut r1b = tile1;
            assert!(lm_head_tile_lse_row(
                &mut r1a,
                &scales[..len1],
                &mut m_fast,
                &mut s_fast
            ));
            assert!(lm_head_tile_lse_row_fallback(
                &mut r1b,
                &scales[..len1],
                &mut m_ref,
                &mut s_ref
            ));

            let mut r2a = tile2.clone();
            let mut r2b = tile2;
            assert!(lm_head_tile_lse_row(
                &mut r2a,
                &scales[len1..],
                &mut m_fast,
                &mut s_fast
            ));
            assert!(lm_head_tile_lse_row_fallback(
                &mut r2b,
                &scales[len1..],
                &mut m_ref,
                &mut s_ref
            ));

            let lse_fast = f64::from(m_fast) + f64::from(s_fast).ln();
            let lse_ref = f64::from(m_ref) + f64::from(s_ref).ln();
            assert!(
                (lse_fast - lse_ref).abs() < 1e-4,
                "lens=({len1},{len2}) lse_fast={lse_fast} lse_ref={lse_ref}"
            );
        }

        // Non-finite values are rejected cleanly.
        let mut bad_row = vec![1.0, 2.0, f32::INFINITY, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let scales = vec![1.0f32; bad_row.len()];
        let (mut m_bad, mut s_bad) = (f32::NEG_INFINITY, 0.0f32);
        assert!(!lm_head_tile_lse_row(
            &mut bad_row,
            &scales,
            &mut m_bad,
            &mut s_bad
        ));
    }
}
