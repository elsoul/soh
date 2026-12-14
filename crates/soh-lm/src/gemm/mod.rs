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
//!   `lm_head_tile_lse_row`, and `3×4` register-blocked `sgemm_nt` / L1-tiled
//!   `sgemm_nt_q8` when `cblas` is disabled), falling back cleanly on CPUs without AVX2/FMA.
//! - On all other non-macOS targets (e.g. Linux `aarch64` without `cblas`),
//!   runs pure-Rust fallbacks without external dependencies.
//!
//! This module and [`crate::pool`] are the only places in `soh-lm` that contain
//! `unsafe` code (strictly bounds-checked `Accelerate` / `openblas` calls,
//! runtime-checked `x86_64` AVX2+FMA kernels, disjoint output column stripes,
//! and the stack-scoped worker-pool trampoline).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[cfg(any(not(all(target_arch = "aarch64", target_endian = "little")), test))]
use crate::format::f16_to_f32;
use crate::format::{
    QuantMatrixRef, Q4_BLOCK_BYTES, Q4_BLOCK_ELEMS, Q5_BLOCK_BYTES, Q5_BLOCK_ELEMS, Q6_BLOCK_BYTES,
    Q6_BLOCK_ELEMS,
};
use crate::pool::{LmPool, WorkerScratch};

/// Minimum FMA operations (`m * total_n * k`) required before dispatching a
/// `linear_quant_group` across worker threads.
/// - On macOS (`Accelerate` AMX + zero busy-spin `Condvar` barriers), keeps
///   `< 8M`-MAC projections on the caller's hot AMX unit so `2–15 µs` GEMMs do
///   not pay `48` XNU `psynch_cvwait` round-trips per conversion under load,
///   while parallelizing wide prefills and `49k`-vocab `lm_head` across P-cores.
/// - On Linux/Windows (`PAUSE` micro-spin, no AMX), dispatches at `>= 1M` MACs.
#[cfg(all(not(test), target_os = "macos"))]
const PARALLEL_LINEAR_MIN_OPS: usize = 8 * 1024 * 1024;
#[cfg(all(not(test), not(target_os = "macos")))]
const PARALLEL_LINEAR_MIN_OPS: usize = 1024 * 1024;
#[cfg(test)]
const PARALLEL_LINEAR_MIN_OPS: usize = 64 * 1024;

/// Target `f32` elements per single-threaded layer linear-projection tile
/// (`1280K * 4 = 5 MiB`), sized so `d = 512, n_inner = 2432` (`1.216M` elems)
/// executes in one zero-copy pass without `y_tile -> out` memcpy splits.
const LAYER_TARGET_TILE_ELEMS: usize = 1280 * 1024;

/// Maximum batch rows `m` on `aarch64` macOS where fused in-register NEON
/// `Q4_0` GEMM (`4×4` + `2×4` + `1×4`, `0.56 B/w` single-read, zero `w_tile`
/// traffic) beats `unpack_q4_0_to_f32` (`4 B/w` write) + `cblas_sgemm` (`4 B/w` read).
pub(crate) const MACOS_FUSED_NEON_MAX_M: usize = 12;

/// Maximum batch rows `m` on `aarch64` macOS where single-pass fused in-register
/// NEON `Q5_0` GEMM (`4×4` / `1×4`, single memory read, zero `w_tile`
/// traffic) beats L2-tiled SIMD unpack + Apple AMX `cblas_sgemm`.
pub(crate) const MACOS_FUSED_NEON_Q5_MAX_M: usize = 4;

/// Maximum batch rows `m` on `aarch64` macOS where single-pass fused in-register
/// NEON `Q6_0` GEMM (`2×4` / `1×4`, `0.8125 B/w` read-only, zero `w_tile`
/// traffic) beats L2-tiled SIMD unpack (`4 B/w` write) + Apple AMX `cblas_sgemm`
/// (AMX activates at `m >= 4` with `256` FP32 FMAs/cycle).
pub(crate) const MACOS_FUSED_NEON_Q6_MAX_M: usize = 3;

/// Target `f32` elements per parallel worker sub-stripe in `linear_quant_group`
/// (`384K * 4 = 1.5 MiB` per worker = `6 MiB` total across 4 workers in one
/// `16 MiB` L2 P-cluster) so `n_inner = 2432` stripes execute in a single BLAS
/// call per worker without tail-stripe splits.
#[cfg(any(target_os = "macos", feature = "cblas"))]
const PARALLEL_STRIPE_TILE_ELEMS: usize = 384 * 1024;

/// Target `f32` elements per `lm_head` vocabulary tile.
///
/// - On macOS, `512K * 4 = 2 MiB` (`512` rows at `d = 1024`, `1,024` rows at `d = 512`)
///   halves `cblas_sgemm` / `vDSP` call overhead across 49k-vocabulary sweeps while
///   keeping all 4 workers per P-cluster (`8 MiB` total) inside the `16 MiB` L2 cache.
/// - On non-macOS zero-dependency `x86_64` AVX2+FMA builds, `256K * 4 = 1 MiB`
///   keeps tiles L2-hot on smaller per-core L2 caches.
/// - On non-macOS multi-threaded OpenBLAS builds (`feature = "cblas"`),
///   `1024K * 4 = 4 MiB` cuts OpenBLAS thread-pool barrier synchronizations by 4×.
#[cfg(target_os = "macos")]
const LM_HEAD_TARGET_TILE_ELEMS: usize = 512 * 1024;
#[cfg(all(not(target_os = "macos"), feature = "cblas"))]
const LM_HEAD_TARGET_TILE_ELEMS: usize = 1024 * 1024;
#[cfg(all(not(target_os = "macos"), not(feature = "cblas")))]
const LM_HEAD_TARGET_TILE_ELEMS: usize = 256 * 1024;

/// Maximum output rows dequantized per tile during layer linear projections.
pub(crate) const LAYER_TILE_ROWS: usize = 4096;

/// Maximum vocabulary rows dequantized per tile during `lm_head`.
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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::unpack_i8_to_f32_neon(src, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    unpack_i8_to_f32_fallback(src, dst);
}

/// Fast path for finite non-negative IEEE-754 f16 scales (validated at load time).
#[cfg(any(not(all(target_arch = "aarch64", target_endian = "little")), test))]
#[inline(always)]
fn fast_f16_scale_to_f32(bits: u16) -> f32 {
    let exp = u32::from(bits >> 10);
    if exp != 0 && exp < 31 {
        f32::from_bits(((exp + 112) << 23) | (u32::from(bits & 0x03FF) << 13))
    } else if bits == 0 {
        0.0
    } else {
        f16_to_f32(bits)
    }
}

#[cfg(any(not(all(target_arch = "aarch64", target_endian = "little")), test))]
#[inline(always)]
fn fast_q6_scale_to_f32(bits: u16) -> f32 {
    fast_f16_scale_to_f32(bits)
}

/// Pure-Rust fallback for unpacking block-32 symmetric Q6_0 weights into `f32`.
#[cfg(any(not(all(target_arch = "aarch64", target_endian = "little")), test))]
#[inline]
pub(crate) fn unpack_q6_0_to_f32_fallback(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    assert!(cols > 0 && cols.is_multiple_of(Q6_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q6_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q6_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    let (src_blocks, src_rem) = src.as_chunks::<Q6_BLOCK_BYTES>();
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<Q6_BLOCK_ELEMS>();
    debug_assert!(src_rem.is_empty() && dst_rem.is_empty());

    for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let scale = fast_q6_scale_to_f32(u16::from_le_bytes([blk_src[0], blk_src[1]]));
        let mut q = 0usize;
        while q < 8 {
            let p = 2 + q * 3;
            let b0 = blk_src[p];
            let b1 = blk_src[p + 1];
            let b2 = blk_src[p + 2];
            let u0 = i32::from(b0 & 0x3F) - 32;
            let u1 = i32::from((b0 >> 6) | ((b1 & 0x0F) << 2)) - 32;
            let u2 = i32::from((b1 >> 4) | ((b2 & 0x03) << 4)) - 32;
            let u3 = i32::from(b2 >> 2) - 32;
            let o = q * 4;
            blk_dst[o] = (u0 as f32) * scale;
            blk_dst[o + 1] = (u1 as f32) * scale;
            blk_dst[o + 2] = (u2 as f32) * scale;
            blk_dst[o + 3] = (u3 as f32) * scale;
            q += 1;
        }
    }
}

/// ARM64 NEON vectorized Q6_0 block-32 unpacker (4-block unrolled with SIMD `f16` scale decode).
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(crate) fn unpack_q6_0_to_f32(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    // SAFETY: NEON is architectural on `aarch64`.
    unsafe {
        neon::unpack_q6_0_to_f32_neon(src, dst, rows, cols);
    }
}

/// Unpacks `rows` rows of block-32 symmetric Q6_0 weights (`cols % 32 == 0`,
/// 26 bytes per 32-element block: 2-byte `f16` scale + 24 packed 6-bit values)
/// directly into scaled `f32` values in `dst` with zero heap allocations.
#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
#[inline]
pub(crate) fn unpack_q6_0_to_f32(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU check verified `avx2` + `fma`.
            unsafe {
                avx2::unpack_q6_0_to_f32_avx2(src, dst, rows, cols);
            }
            return;
        }
    }
    unpack_q6_0_to_f32_fallback(src, dst, rows, cols);
}

/// Pure-Rust fallback for unpacking block-32 symmetric Q4_0 weights (`18 B/block`) into `f32`.
#[cfg(any(not(all(target_arch = "aarch64", target_endian = "little")), test))]
#[inline]
pub(crate) fn unpack_q4_0_to_f32_fallback(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    assert!(cols > 0 && cols.is_multiple_of(Q4_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q4_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q4_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    let (src_blocks, src_rem) = src.as_chunks::<Q4_BLOCK_BYTES>();
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<Q4_BLOCK_ELEMS>();
    debug_assert!(src_rem.is_empty() && dst_rem.is_empty());

    for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let scale = fast_f16_scale_to_f32(u16::from_le_bytes([blk_src[0], blk_src[1]]));
        for j in 0..16 {
            let byte = blk_src[2 + j];
            let q0 = (i32::from(byte & 0x0F) - 8) as f32;
            let q1 = (i32::from(byte >> 4) - 8) as f32;
            blk_dst[j] = q0 * scale;
            blk_dst[j + 16] = q1 * scale;
        }
    }
}

#[inline]
pub(crate) fn unpack_q4_0_to_f32(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::unpack_q4_0_to_f32_neon(src, dst, rows, cols);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU check verified `avx2` + `fma`.
            unsafe {
                avx2::unpack_q4_0_to_f32_avx2(src, dst, rows, cols);
            }
            return;
        }
        unpack_q4_0_to_f32_fallback(src, dst, rows, cols);
    }
}

/// Pure-Rust fallback for unpacking block-32 symmetric Q5_0 weights (`22 B/block`) into `f32`.
#[cfg(any(not(all(target_arch = "aarch64", target_endian = "little")), test))]
#[inline]
pub(crate) fn unpack_q5_0_to_f32_fallback(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    assert!(cols > 0 && cols.is_multiple_of(Q5_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q5_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q5_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    let (src_blocks, src_rem) = src.as_chunks::<Q5_BLOCK_BYTES>();
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<Q5_BLOCK_ELEMS>();
    debug_assert!(src_rem.is_empty() && dst_rem.is_empty());

    for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let scale = fast_f16_scale_to_f32(u16::from_le_bytes([blk_src[0], blk_src[1]]));
        let qh = u32::from_le_bytes([blk_src[2], blk_src[3], blk_src[4], blk_src[5]]);
        for j in 0..16 {
            let byte = blk_src[6 + j];
            let u0 = i32::from(byte & 0x0F) | (((qh >> j) & 1) as i32) << 4;
            let u1 = i32::from(byte >> 4) | (((qh >> (j + 16)) & 1) as i32) << 4;
            blk_dst[j] = ((u0 - 16) as f32) * scale;
            blk_dst[j + 16] = ((u1 - 16) as f32) * scale;
        }
    }
}

#[inline]
pub(crate) fn unpack_q5_0_to_f32(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::unpack_q5_0_to_f32_neon(src, dst, rows, cols);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU check verified `avx2` + `fma`.
            unsafe {
                avx2::unpack_q5_0_to_f32_avx2(src, dst, rows, cols);
            }
            return;
        }
        unpack_q5_0_to_f32_fallback(src, dst, rows, cols);
    }
}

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

/// Computes `dst[j] = a[j] * b[j]` for all `j` in `0..dst.len()`.
#[cfg(any(not(target_os = "macos"), test))]
#[inline]
fn vmul_f32_fallback(a: &[f32], b: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    for j in 0..n {
        dst[j] = a[j] * b[j];
    }
}

#[cfg(target_os = "macos")]
#[inline]
fn vmul_f32(a: &[f32], b: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    if n == 0 {
        return;
    }
    // SAFETY: `a`, `b`, and `dst` all have length `n`, with unit stride and
    // non-aliasing `dst`.
    unsafe {
        vDSP_vmul(a.as_ptr(), 1, b.as_ptr(), 1, dst.as_mut_ptr(), 1, n);
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
fn vmul_f32(a: &[f32], b: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection just verified both `avx2`
            // and `fma` on this `x86_64` CPU.
            unsafe {
                avx2::vmul_f32_avx2(a, b, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::vmul_f32_neon(a, b, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    vmul_f32_fallback(a, b, dst);
}

/// Computes `dst[j] *= scales[j]` in-place for all `j` in `0..dst.len()`.
#[cfg(target_os = "macos")]
#[inline]
fn vmul_inplace_f32(dst: &mut [f32], scales: &[f32]) {
    let n = dst.len();
    assert_eq!(scales.len(), n);
    if n == 0 {
        return;
    }
    // SAFETY: `dst` and `scales` have equal length `n`, and `vDSP_vmul`
    // supports in-place output (`C == A`) via a single mutable pointer.
    let ptr = dst.as_mut_ptr();
    unsafe {
        vDSP_vmul(ptr, 1, scales.as_ptr(), 1, ptr, 1, n);
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
fn vmul_inplace_f32(dst: &mut [f32], scales: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection verified `avx2` + `fma`.
            unsafe {
                avx2::vmul_inplace_f32_avx2(dst, scales);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::vmul_inplace_f32_neon(dst, scales);
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let n = dst.len();
        assert_eq!(scales.len(), n);
        for j in 0..n {
            dst[j] *= scales[j];
        }
    }
}

/// Computes `dst[j] = dst[j] * scales[j] + biases[j]` in-place for all `j`.
#[cfg(target_os = "macos")]
#[inline]
fn vma_inplace_f32(dst: &mut [f32], scales: &[f32], biases: &[f32]) {
    let n = dst.len();
    assert_eq!(scales.len(), n);
    assert_eq!(biases.len(), n);
    if n == 0 {
        return;
    }
    // SAFETY: `dst`, `scales`, and `biases` all have length `n`, and `vDSP_vma`
    // supports in-place output (`D == A`) via a single mutable pointer.
    let ptr = dst.as_mut_ptr();
    unsafe {
        vDSP_vma(ptr, 1, scales.as_ptr(), 1, biases.as_ptr(), 1, ptr, 1, n);
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
fn vma_inplace_f32(dst: &mut [f32], scales: &[f32], biases: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection verified `avx2` + `fma`.
            unsafe {
                avx2::vma_inplace_f32_avx2(dst, scales, biases);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::vma_inplace_f32_neon(dst, scales, biases);
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let n = dst.len();
        assert_eq!(scales.len(), n);
        assert_eq!(biases.len(), n);
        for j in 0..n {
            dst[j] = dst[j].mul_add(scales[j], biases[j]);
        }
    }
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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::vma_f32_neon(a, b, c, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    vma_f32_fallback(a, b, c, dst);
}

/// Fast, auto-vectorizable `exp(x)` for arbitrary `x` clamped to `[-87.0, 87.0]`
/// so `exp(x)` never overflows `f32::MAX` (relative error `< 4e-6` inside range).
#[cfg(not(target_os = "macos"))]
#[inline(always)]
pub(crate) fn fast_exp_clamped(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let xc = x.clamp(-87.0, 87.0);
    let kf = (xc * core::f32::consts::LOG2_E).round();
    let r = (xc - kf * LN2_HI) - kf * LN2_LO;
    let p =
        1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let ki = kf as i32;
    let pow2 = f32::from_bits(((ki + 127) as u32) << 23);
    p * pow2
}

/// Pure-Rust branchless SwiGLU (`gate[i] = (gate[i] * up[i]) / (1 + exp(-gate[i]))`).
#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn swiglu_inplace_fallback(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    let (g_chunks, g_rem) = gate.as_chunks_mut::<4>();
    let (u_chunks, u_rem) = up.as_chunks::<4>();
    for (gc, uc) in g_chunks.iter_mut().zip(u_chunks.iter()) {
        let e0 = fast_exp_clamped(-gc[0]);
        let e1 = fast_exp_clamped(-gc[1]);
        let e2 = fast_exp_clamped(-gc[2]);
        let e3 = fast_exp_clamped(-gc[3]);
        gc[0] = (gc[0] * uc[0]) / (1.0 + e0);
        gc[1] = (gc[1] * uc[1]) / (1.0 + e1);
        gc[2] = (gc[2] * uc[2]) / (1.0 + e2);
        gc[3] = (gc[3] * uc[3]) / (1.0 + e3);
    }
    for (g, &u) in g_rem.iter_mut().zip(u_rem.iter()) {
        let e = fast_exp_clamped(-*g);
        *g = (*g * u) / (1.0 + e);
    }
}

/// Vectorized in-place SwiGLU activation (`gate = silu(gate) * up`).
///
/// Uses `Accelerate` `vvexpf` over L1-resident stack chunks on macOS and
/// branchless 4-way unrolled `fast_exp_clamped` on non-macOS targets.
#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn swiglu_inplace_fast(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    const CHUNK: usize = 512;
    let mut tmp = [0.0f32; CHUNK];
    let mut offset = 0usize;
    while offset < gate.len() {
        let n = (gate.len() - offset).min(CHUNK);
        let g_slice = &mut gate[offset..offset + n];
        let u_slice = &up[offset..offset + n];
        for j in 0..n {
            tmp[j] = (-g_slice[j]).clamp(-87.0, 87.0);
        }
        let n_i32 = n as i32;
        let ptr = tmp.as_mut_ptr();
        // SAFETY: `tmp` has `CHUNK >= n` contiguous `f32` elements and `vvexpf`
        // supports in-place operation (`y == x`) via a single mutable pointer.
        unsafe {
            vvexpf(ptr, ptr, &n_i32);
        }
        for j in 0..n {
            g_slice[j] = (g_slice[j] * u_slice[j]) / (1.0 + tmp[j]);
        }
        offset += n;
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn swiglu_inplace_fast(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check verified `avx2` + `fma`.
            unsafe {
                avx2::swiglu_inplace_avx2(gate, up);
            }
            return;
        }
    }
    swiglu_inplace_fallback(gate, up);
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

#[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
mod avx2;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) mod neon;

/// Chooses the row tile size for a layer matrix of width `cols` so GPT-2 and
/// Llama projections fit in one zero-copy tile without tail remainders.
#[inline]
pub(crate) fn tile_rows_for_layer(cols: usize) -> usize {
    if cols == 0 {
        return 1;
    }
    (LAYER_TARGET_TILE_ELEMS / cols).clamp(1, LAYER_TILE_ROWS)
}

/// Chooses the row tile size for `lm_head` of width `cols` so the dequantized
/// tile stays compact in L2 cache without triggering large BLAS scratch allocs.
#[inline]
pub(crate) fn tile_rows_for_lm_head(cols: usize) -> usize {
    if cols == 0 {
        return 1;
    }
    (LM_HEAD_TARGET_TILE_ELEMS / cols).clamp(1, LM_HEAD_TILE_ROWS)
}

/// Computes `out[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])` for either Q8_0
/// or Q6_0 weight matrices using row tiles into reusable `w_tile` and `y_tile`
/// buffers. Returns `false` immediately when `deadline` has elapsed between tiles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_quant(
    buf: &[u8],
    x: &[f32],
    m: usize,
    weight: &QuantMatrixRef,
    bias: Option<&[f32]>,
    out: &mut [f32],
    w_tile: &mut Vec<f32>,
    y_tile: &mut Vec<f32>,
    deadline: Option<Instant>,
) -> bool {
    let n = weight.rows();
    let k = weight.cols();
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    assert!(x.len() >= m * k);
    assert!(out.len() >= m * n);
    if m == 0 || n == 0 {
        return true;
    }

    let tile_n = tile_rows_for_layer(k).min(n);
    if w_tile.len() < tile_n * k {
        w_tile.resize(tile_n * k, 0.0);
    }

    match weight {
        QuantMatrixRef::Q8(w) => {
            // Fast single-tile path: write SGEMM output directly into `out` and
            // scale/bias in-place, skipping `y_tile` copy overhead.
            if tile_n == n {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let raw = w.row_bytes(buf, 0, n);
                sgemm_nt_q8(m, n, k, x, raw, w_tile, &mut out[..m * n]);
                let scales = &w.scales[..n];
                if let Some(b) = bias {
                    for i in 0..m {
                        vma_inplace_f32(&mut out[i * n..(i + 1) * n], scales, b);
                    }
                } else {
                    for i in 0..m {
                        vmul_inplace_f32(&mut out[i * n..(i + 1) * n], scales);
                    }
                }
                return true;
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
                let raw = w.row_bytes(buf, row, end);
                sgemm_nt_q8(m, tn, k, x, raw, w_tile, &mut y_tile[..m * tn]);

                let scales = &w.scales[row..end];
                if let Some(b) = bias {
                    let biases = &b[row..end];
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        vma_f32(src_row, scales, biases, dst_row);
                    }
                } else {
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        vmul_f32(src_row, scales, dst_row);
                    }
                }
                row = end;
            }
        }
        QuantMatrixRef::Q6(w) => {
            let direct_neon = cfg!(all(target_arch = "aarch64", target_endian = "little"))
                && (cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
                    || m <= MACOS_FUSED_NEON_Q6_MAX_M);
            if !direct_neon && w_tile.len() < tile_n * k {
                w_tile.resize(tile_n * k, 0.0);
            }
            if tile_n == n && bias.is_none() {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let raw = w.row_bytes(buf, 0, n);
                sgemm_nt_q6(m, n, k, x, raw, w_tile, &mut out[..m * n]);
                return true;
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
                let raw = w.row_bytes(buf, row, end);
                sgemm_nt_q6(m, tn, k, x, raw, w_tile, &mut y_tile[..m * tn]);

                if let Some(b) = bias {
                    let biases = &b[row..end];
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        for j in 0..tn {
                            dst_row[j] = src_row[j] + biases[j];
                        }
                    }
                } else {
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        dst_row.copy_from_slice(src_row);
                    }
                }
                row = end;
            }
        }
        QuantMatrixRef::Q4(w) => {
            let direct_neon = cfg!(all(target_arch = "aarch64", target_endian = "little"))
                && (cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
                    || m <= MACOS_FUSED_NEON_MAX_M);
            if !direct_neon && w_tile.len() < tile_n * k {
                w_tile.resize(tile_n * k, 0.0);
            }
            if tile_n == n && bias.is_none() {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let raw = w.row_bytes(buf, 0, n);
                sgemm_nt_q4(m, n, k, x, raw, w_tile, &mut out[..m * n]);
                return true;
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
                let raw = w.row_bytes(buf, row, end);
                sgemm_nt_q4(m, tn, k, x, raw, w_tile, &mut y_tile[..m * tn]);
                if let Some(b) = bias {
                    let biases = &b[row..end];
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        for j in 0..tn {
                            dst_row[j] = src_row[j] + biases[j];
                        }
                    }
                } else {
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        dst_row.copy_from_slice(src_row);
                    }
                }
                row = end;
            }
        }
        QuantMatrixRef::Q5(w) => {
            let direct_neon = cfg!(all(target_arch = "aarch64", target_endian = "little"))
                && (cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
                    || m <= MACOS_FUSED_NEON_Q5_MAX_M);
            if !direct_neon && w_tile.len() < tile_n * k {
                w_tile.resize(tile_n * k, 0.0);
            }
            if tile_n == n && bias.is_none() {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let raw = w.row_bytes(buf, 0, n);
                sgemm_nt_q5(m, n, k, x, raw, w_tile, &mut out[..m * n]);
                return true;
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
                let raw = w.row_bytes(buf, row, end);
                sgemm_nt_q5(m, tn, k, x, raw, w_tile, &mut y_tile[..m * tn]);
                if let Some(b) = bias {
                    let biases = &b[row..end];
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        for j in 0..tn {
                            dst_row[j] = src_row[j] + biases[j];
                        }
                    }
                } else {
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        dst_row.copy_from_slice(src_row);
                    }
                }
                row = end;
            }
        }
    }
    true
}

/// Raw writable matrix base pointer passed to scoped worker threads operating
/// on strictly disjoint column ranges `[col_start..col_end)` of each row.
#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);

impl SyncMutPtr {
    #[inline(always)]
    fn ptr(self) -> *mut f32 {
        self.0
    }
}

// SAFETY: Only sent across `LmPool::execute` where each worker exclusively
// accesses strictly non-overlapping column ranges `col_start..col_end` of rows
// `0..m` and `JoinGuard` waits for all workers before `&mut [f32]` is re-used.
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

/// One `(weight, bias, out)` target in a fused [`linear_quant_group`] dispatch
/// sharing the same input activation matrix `x[m, k]`.
pub(crate) struct LinearTarget<'a> {
    pub weight: &'a QuantMatrixRef,
    pub bias: Option<&'a [f32]>,
    pub out: &'a mut [f32],
}

/// Writes columns `col_start..col_end` of `C[m, ldc] = A[m, k] @ (i8_to_f32(B_q8))^T`
/// directly into `c_ptr` and applies per-column `scales` (+ optional `bias`) in-place.
///
/// # Safety
/// Caller must ensure `col_start <= col_end <= ldc`, `a.len() >= m * k`,
/// `b_raw.len() == (col_end - col_start) * k`, `scales.len() == col_end - col_start`,
/// `bias` (if `Some`) has length `col_end - col_start`, and `c_ptr` points to a
/// writable matrix of at least `m * ldc` `f32`s whose columns `col_start..col_end`
/// are exclusively owned by this call across all rows `0..m`.
#[allow(clippy::too_many_arguments)]
unsafe fn linear_q8_cols_inplace(
    m: usize,
    col_start: usize,
    col_end: usize,
    ldc: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    scales: &[f32],
    bias: Option<&[f32]>,
    w_tile: &mut Vec<f32>,
    c_ptr: *mut f32,
) {
    let cols = col_end - col_start;
    if m == 0 || cols == 0 {
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(all(not(target_os = "macos"), not(feature = "cblas"))) || m <= 3 {
            // SAFETY: NEON is architectural on `aarch64`, and caller guarantees
            // exclusive ownership of columns `col_start..col_end`.
            unsafe {
                neon::sgemm_nt_q8_cols_neon(m, col_start, col_end, ldc, k, a, b_raw, c_ptr);
            }
            for i in 0..m {
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(c_ptr.add(i * ldc + col_start), cols) };
                if let Some(b) = bias {
                    vma_inplace_f32(dst, scales, b);
                } else {
                    vmul_inplace_f32(dst, scales);
                }
            }
            return;
        }
    }

    #[cfg(any(target_os = "macos", feature = "cblas"))]
    let ran_fast = {
        let raw_tile = PARALLEL_STRIPE_TILE_ELEMS / k.max(1);
        let tile_cols = (raw_tile & !15).max(16).min(cols);
        let need = tile_cols * k;
        if w_tile.len() < need {
            w_tile.resize(need, 0.0);
        }
        let mi = i32::try_from(m).expect("linear_q8_cols_inplace: m exceeds i32");
        let ki = i32::try_from(k).expect("linear_q8_cols_inplace: k exceeds i32");
        let ldci = i32::try_from(ldc).expect("linear_q8_cols_inplace: ldc exceeds i32");
        let mut sub_off = 0usize;
        while sub_off < cols {
            let sub_cols = (cols - sub_off).min(tile_cols);
            let sub_need = sub_cols * k;
            unpack_i8_to_f32(
                &b_raw[sub_off * k..(sub_off + sub_cols) * k],
                &mut w_tile[..sub_need],
            );
            let ni = i32::try_from(sub_cols).expect("linear_q8_cols_inplace: sub_cols exceeds i32");
            // SAFETY: `a` has >= `m * k` f32s (`lda = k`), `w_tile` has >= `sub_cols * k`
            // f32s (`ldb = k`), and caller guarantees exclusive ownership of columns
            // `col_start..col_start + cols` across rows `0..m` with stride `ldc >= col_end`.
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
                    w_tile.as_ptr(),
                    ki,
                    0.0,
                    c_ptr.add(col_start + sub_off),
                    ldci,
                );
            }
            sub_off += sub_cols;
        }
        true
    };
    #[cfg(all(
        not(target_os = "macos"),
        not(feature = "cblas"),
        target_arch = "x86_64"
    ))]
    let ran_fast = if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    {
        let need = cols.min(avx2::AVX2_N_PANEL) * k.min(avx2::AVX2_K_PANEL);
        if w_tile.len() < need {
            w_tile.resize(need, 0.0);
        }
        // SAFETY: Runtime check verified `avx2` + `fma`; `w_tile` holds at
        // least `cols.min(AVX2_N_PANEL) * k.min(AVX2_K_PANEL)` floats, and
        // caller guarantees exclusive ownership of columns `col_start..col_end`.
        unsafe {
            avx2::sgemm_nt_q8_cols_avx2(m, col_start, col_end, ldc, k, a, b_raw, w_tile, c_ptr);
        }
        true
    } else {
        false
    };
    #[cfg(all(
        not(target_os = "macos"),
        not(feature = "cblas"),
        not(target_arch = "x86_64")
    ))]
    let ran_fast = false;

    if !ran_fast {
        // Pure-Rust fallback (used on Linux `aarch64` without `cblas` and in
        // macOS unit tests exercising the parallel worker pool).
        if w_tile.len() < k {
            w_tile.resize(k, 0.0);
        }
        for local_j in 0..cols {
            let raw_row = &b_raw[local_j * k..(local_j + 1) * k];
            for (dst, &byte) in w_tile[..k].iter_mut().zip(raw_row.iter()) {
                *dst = f32::from(byte as i8);
            }
            let b_row = &w_tile[..k];
            let col = col_start + local_j;
            for i in 0..m {
                let a_row = &a[i * k..(i + 1) * k];
                let mut sum0 = 0.0f32;
                let mut sum1 = 0.0f32;
                let mut sum2 = 0.0f32;
                let mut sum3 = 0.0f32;
                let chunks = k / 4;
                for ch in 0..chunks {
                    let p = ch * 4;
                    sum0 += a_row[p] * b_row[p];
                    sum1 += a_row[p + 1] * b_row[p + 1];
                    sum2 += a_row[p + 2] * b_row[p + 2];
                    sum3 += a_row[p + 3] * b_row[p + 3];
                }
                let mut sum = (sum0 + sum1) + (sum2 + sum3);
                for p in (chunks * 4)..k {
                    sum += a_row[p] * b_row[p];
                }
                // SAFETY: Caller guarantees exclusive ownership of column `col`.
                unsafe {
                    *c_ptr.add(i * ldc + col) = sum;
                }
            }
        }
    }

    // Apply per-column Q8 scale (+ optional bias) in-place on our strictly
    // disjoint sub-row slice while hot in L1/L2 cache.
    for i in 0..m {
        // SAFETY: Columns `col_start..col_end` of row `i` are exclusively owned
        // by this worker and valid for `cols` contiguous `f32` elements.
        let dst = unsafe { std::slice::from_raw_parts_mut(c_ptr.add(i * ldc + col_start), cols) };
        if let Some(b) = bias {
            vma_inplace_f32(dst, scales, b);
        } else {
            vmul_inplace_f32(dst, scales);
        }
    }
}

#[derive(Clone, Copy)]
enum BlockQuantKind {
    Q6,
    Q4,
    Q5,
}

/// Writes columns `col_start..col_end` of `C[m, ldc] = A[m, k] @ B_block_quant^T (+ bias)`
/// directly into `c_ptr` for `Q6_0`, `Q4_0`, or `Q5_0` matrices across parallel workers.
///
/// # Safety
/// Caller must ensure `col_start <= col_end <= ldc`, `a.len() >= m * k`,
/// `b_raw` matches `(col_end - col_start)` rows of `kind`, `bias` (if `Some`)
/// has length `col_end - col_start`, and `c_ptr` points to at least `m * ldc`
/// writable `f32`s with exclusive ownership of `col_start..col_end`.
#[allow(clippy::too_many_arguments)]
unsafe fn linear_block_quant_cols_inplace(
    kind: BlockQuantKind,
    m: usize,
    col_start: usize,
    col_end: usize,
    ldc: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    bias: Option<&[f32]>,
    w_tile: &mut Vec<f32>,
    c_ptr: *mut f32,
) {
    let cols = col_end - col_start;
    if m == 0 || cols == 0 {
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        let max_m = match kind {
            BlockQuantKind::Q4 => MACOS_FUSED_NEON_MAX_M,
            BlockQuantKind::Q5 => MACOS_FUSED_NEON_Q5_MAX_M,
            BlockQuantKind::Q6 => MACOS_FUSED_NEON_Q6_MAX_M,
        };
        let use_fused_neon =
            cfg!(all(not(target_os = "macos"), not(feature = "cblas"))) || m <= max_m;
        if use_fused_neon {
            // SAFETY: NEON is architectural on `aarch64` and `col_start..col_end` is owned.
            unsafe {
                match kind {
                    BlockQuantKind::Q4 => {
                        neon::sgemm_nt_q4_cols_neon(m, col_start, col_end, ldc, k, a, b_raw, c_ptr);
                    }
                    BlockQuantKind::Q5 => {
                        neon::sgemm_nt_q5_cols_neon(m, col_start, col_end, ldc, k, a, b_raw, c_ptr);
                    }
                    BlockQuantKind::Q6 => {
                        neon::sgemm_nt_q6_cols_neon(m, col_start, col_end, ldc, k, a, b_raw, c_ptr);
                    }
                }
                if let Some(b) = bias {
                    for i in 0..m {
                        let dst =
                            std::slice::from_raw_parts_mut(c_ptr.add(i * ldc + col_start), cols);
                        for (d, &bv) in dst.iter_mut().zip(b.iter()) {
                            *d += bv;
                        }
                    }
                }
            }
            return;
        }
    }

    #[cfg(any(target_os = "macos", feature = "cblas"))]
    let ran_fast = {
        let row_bytes = match kind {
            BlockQuantKind::Q6 => (k / Q6_BLOCK_ELEMS) * Q6_BLOCK_BYTES,
            BlockQuantKind::Q4 => (k / Q4_BLOCK_ELEMS) * Q4_BLOCK_BYTES,
            BlockQuantKind::Q5 => (k / Q5_BLOCK_ELEMS) * Q5_BLOCK_BYTES,
        };
        let raw_tile = PARALLEL_STRIPE_TILE_ELEMS / k.max(1);
        let tile_cols = (raw_tile & !15).max(16).min(cols);
        let need = tile_cols * k;
        if w_tile.len() < need {
            w_tile.resize(need, 0.0);
        }
        let mi = i32::try_from(m).expect("linear_block_quant_cols_inplace: m exceeds i32");
        let ki = i32::try_from(k).expect("linear_block_quant_cols_inplace: k exceeds i32");
        let ldci = i32::try_from(ldc).expect("linear_block_quant_cols_inplace: ldc exceeds i32");
        let mut sub_off = 0usize;
        while sub_off < cols {
            let sub_cols = (cols - sub_off).min(tile_cols);
            let sub_need = sub_cols * k;
            let sub_raw = &b_raw[sub_off * row_bytes..(sub_off + sub_cols) * row_bytes];
            match kind {
                BlockQuantKind::Q6 => {
                    unpack_q6_0_to_f32(sub_raw, &mut w_tile[..sub_need], sub_cols, k);
                }
                BlockQuantKind::Q4 => {
                    unpack_q4_0_to_f32(sub_raw, &mut w_tile[..sub_need], sub_cols, k);
                }
                BlockQuantKind::Q5 => {
                    unpack_q5_0_to_f32(sub_raw, &mut w_tile[..sub_need], sub_cols, k);
                }
            }
            let ni = i32::try_from(sub_cols)
                .expect("linear_block_quant_cols_inplace: sub_cols exceeds i32");
            // SAFETY: `a`, `w_tile`, and disjoint `c_ptr.add(col_start + sub_off)` columns are valid.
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
                    w_tile.as_ptr(),
                    ki,
                    0.0,
                    c_ptr.add(col_start + sub_off),
                    ldci,
                );
            }
            sub_off += sub_cols;
        }
        true
    };
    #[cfg(all(
        not(target_os = "macos"),
        not(feature = "cblas"),
        target_arch = "x86_64"
    ))]
    let ran_fast = if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    {
        let need = cols.min(avx2::AVX2_N_PANEL) * k.min(avx2::AVX2_K_PANEL);
        if w_tile.len() < need {
            w_tile.resize(need, 0.0);
        }
        // SAFETY: Runtime check verified `avx2` + `fma` and disjoint columns are owned.
        unsafe {
            match kind {
                BlockQuantKind::Q6 => {
                    avx2::sgemm_nt_q6_cols_avx2(
                        m, col_start, col_end, ldc, k, a, b_raw, w_tile, c_ptr,
                    );
                }
                BlockQuantKind::Q4 => {
                    avx2::sgemm_nt_q4_cols_avx2(
                        m, col_start, col_end, ldc, k, a, b_raw, w_tile, c_ptr,
                    );
                }
                BlockQuantKind::Q5 => {
                    avx2::sgemm_nt_q5_cols_avx2(
                        m, col_start, col_end, ldc, k, a, b_raw, w_tile, c_ptr,
                    );
                }
            }
        }
        true
    } else {
        false
    };
    #[cfg(all(
        not(target_os = "macos"),
        not(feature = "cblas"),
        not(target_arch = "x86_64")
    ))]
    let ran_fast = false;

    if !ran_fast {
        let need = cols * k;
        if w_tile.len() < need {
            w_tile.resize(need, 0.0);
        }
        match kind {
            BlockQuantKind::Q6 => unpack_q6_0_to_f32(b_raw, &mut w_tile[..need], cols, k),
            BlockQuantKind::Q4 => unpack_q4_0_to_f32(b_raw, &mut w_tile[..need], cols, k),
            BlockQuantKind::Q5 => unpack_q5_0_to_f32(b_raw, &mut w_tile[..need], cols, k),
        }
        for local_j in 0..cols {
            let b_row = &w_tile[local_j * k..(local_j + 1) * k];
            let col = col_start + local_j;
            for i in 0..m {
                let a_row = &a[i * k..(i + 1) * k];
                let mut sum0 = 0.0f32;
                let mut sum1 = 0.0f32;
                let mut sum2 = 0.0f32;
                let mut sum3 = 0.0f32;
                let chunks = k / 4;
                for ch in 0..chunks {
                    let p = ch * 4;
                    sum0 += a_row[p] * b_row[p];
                    sum1 += a_row[p + 1] * b_row[p + 1];
                    sum2 += a_row[p + 2] * b_row[p + 2];
                    sum3 += a_row[p + 3] * b_row[p + 3];
                }
                let mut sum = (sum0 + sum1) + (sum2 + sum3);
                for p in (chunks * 4)..k {
                    sum += a_row[p] * b_row[p];
                }
                // SAFETY: Column `col` is exclusively owned by this worker.
                unsafe {
                    *c_ptr.add(i * ldc + col) = sum;
                }
            }
        }
    }

    if let Some(b) = bias {
        for i in 0..m {
            // SAFETY: Columns `col_start..col_end` of row `i` are exclusively owned.
            let dst =
                unsafe { std::slice::from_raw_parts_mut(c_ptr.add(i * ldc + col_start), cols) };
            for (d, &bv) in dst.iter_mut().zip(b.iter()) {
                *d += bv;
            }
        }
    }
}

/// Evaluates one or more linear projections sharing the same input `x[m, k]`
/// (for example `[q_proj, k_proj, v_proj]` or `[gate_proj, up_proj]`).
///
/// When `pool` has multiple threads and every target shares width `k` with
/// sufficient work (`>= PARALLEL_LINEAR_MIN_OPS`), partitions the combined
/// output columns into 16-column (64-byte cache-line) aligned stripes across
/// all workers in a single pool dispatch (`Q8_0`, `Q6_0`, `Q4_0`, and `Q5_0`).
pub(crate) fn linear_quant_group(
    buf: &[u8],
    x: &[f32],
    m: usize,
    targets: &mut [LinearTarget<'_>],
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
    deadline: Option<Instant>,
) -> bool {
    if targets.is_empty() || m == 0 {
        return true;
    }

    let threads = pool.total_threads();
    let k = targets[0].weight.cols();
    let mut total_n = 0usize;
    let mut all_same_k = true;
    for t in targets.iter() {
        let n = t.weight.rows();
        assert!(x.len() >= m * t.weight.cols());
        assert!(t.out.len() >= m * n);
        if let Some(b) = t.bias {
            assert_eq!(b.len(), n);
        }
        total_n = total_n.saturating_add(n);
        if t.weight.cols() != k {
            all_same_k = false;
        }
    }

    let total_ops = m.saturating_mul(total_n).saturating_mul(k);
    if threads <= 1 || !all_same_k || total_n < 64 || total_ops < PARALLEL_LINEAR_MIN_OPS {
        for t in targets.iter_mut() {
            if !linear_quant(
                buf,
                x,
                m,
                t.weight,
                t.bias,
                t.out,
                &mut caller_scratch.w_tile,
                &mut caller_scratch.y_tile,
                deadline,
            ) {
                return false;
            }
        }
        return true;
    }

    if let Some(dl) = deadline {
        if Instant::now() >= dl {
            return false;
        }
    }

    struct TargetDesc<'a> {
        weight: &'a QuantMatrixRef,
        bias: Option<&'a [f32]>,
        out_ptr: SyncMutPtr,
        n: usize,
        offset: usize,
    }
    let mut descs: Vec<TargetDesc<'_>> = Vec::with_capacity(targets.len());
    let mut running_offset = 0usize;
    for t in targets.iter_mut() {
        let n = t.weight.rows();
        descs.push(TargetDesc {
            weight: t.weight,
            bias: t.bias,
            out_ptr: SyncMutPtr(t.out.as_mut_ptr()),
            n,
            offset: running_offset,
        });
        running_offset += n;
    }

    // Partition `0..total_n` into up to `threads` contiguous ranges aligned to
    // 16 columns (64 bytes = 1 cache line) so sibling workers never share a
    // cache line on any row of any output matrix.
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    let blocks = total_n.div_ceil(16);
    for tid in 0..threads {
        let b0 = (tid * blocks) / threads;
        let b1 = ((tid + 1) * blocks) / threads;
        let g0 = (b0 * 16).min(total_n);
        let g1 = (b1 * 16).min(total_n);
        if g0 < g1 {
            ranges.push((g0, g1));
        }
    }

    let timed_out = AtomicBool::new(false);
    let task_count = ranges.len();
    pool.execute(task_count, caller_scratch, |tid, scratch| {
        if let Some(dl) = deadline {
            if timed_out.load(Ordering::Relaxed) || Instant::now() >= dl {
                timed_out.store(true, Ordering::Relaxed);
                return;
            }
        }
        let (g0, g1) = ranges[tid];
        for desc in &descs {
            let t_start = desc.offset;
            let t_end = desc.offset + desc.n;
            let ov_start = g0.max(t_start);
            let ov_end = g1.min(t_end);
            if ov_start >= ov_end {
                continue;
            }
            let col_start = ov_start - t_start;
            let col_end = ov_end - t_start;
            let bias_slice = desc.bias.map(|b| &b[col_start..col_end]);
            // SAFETY: `ranges` partitions `0..total_n` into strictly disjoint
            // intervals, so `(desc, col_start..col_end)` is exclusively owned
            // by worker `tid`, and `desc.out_ptr` is valid for `m * desc.n`.
            unsafe {
                match desc.weight {
                    QuantMatrixRef::Q8(q8) => {
                        let raw = q8.row_bytes(buf, col_start, col_end);
                        let scales = &q8.scales[col_start..col_end];
                        linear_q8_cols_inplace(
                            m,
                            col_start,
                            col_end,
                            desc.n,
                            k,
                            x,
                            raw,
                            scales,
                            bias_slice,
                            &mut scratch.w_tile,
                            desc.out_ptr.0,
                        );
                    }
                    QuantMatrixRef::Q6(q6) => {
                        let raw = q6.row_bytes(buf, col_start, col_end);
                        linear_block_quant_cols_inplace(
                            BlockQuantKind::Q6,
                            m,
                            col_start,
                            col_end,
                            desc.n,
                            k,
                            x,
                            raw,
                            bias_slice,
                            &mut scratch.w_tile,
                            desc.out_ptr.0,
                        );
                    }
                    QuantMatrixRef::Q4(q4) => {
                        let raw = q4.row_bytes(buf, col_start, col_end);
                        linear_block_quant_cols_inplace(
                            BlockQuantKind::Q4,
                            m,
                            col_start,
                            col_end,
                            desc.n,
                            k,
                            x,
                            raw,
                            bias_slice,
                            &mut scratch.w_tile,
                            desc.out_ptr.0,
                        );
                    }
                    QuantMatrixRef::Q5(q5) => {
                        let raw = q5.row_bytes(buf, col_start, col_end);
                        linear_block_quant_cols_inplace(
                            BlockQuantKind::Q5,
                            m,
                            col_start,
                            col_end,
                            desc.n,
                            k,
                            x,
                            raw,
                            bias_slice,
                            &mut scratch.w_tile,
                            desc.out_ptr.0,
                        );
                    }
                }
            }
        }
    });

    !timed_out.load(Ordering::Relaxed)
}

#[inline(always)]
fn dot_f32_4way(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vgetq_lane_f32, vld1q_f32, vmulq_f32};
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        // SAFETY: NEON is architectural on `aarch64` and `i + 16 <= n` / `i + 4 <= n`
        // stays strictly within both slices. Using `vmulq_f32` + `vaddq_f32`
        // preserves exact 0-ULP IEEE-754 parity with 4-way scalar accumulation.
        unsafe {
            let mut acc = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                let p0 = vmulq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
                let p1 = vmulq_f32(vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
                let p2 = vmulq_f32(vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
                let p3 = vmulq_f32(vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
                acc = vaddq_f32(acc, p0);
                acc = vaddq_f32(acc, p1);
                acc = vaddq_f32(acc, p2);
                acc = vaddq_f32(acc, p3);
                i += 16;
            }
            while i + 4 <= n {
                acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))));
                i += 4;
            }
            let mut total = (vgetq_lane_f32::<0>(acc) + vgetq_lane_f32::<1>(acc))
                + (vgetq_lane_f32::<2>(acc) + vgetq_lane_f32::<3>(acc));
            while i < n {
                total += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            return total;
        }
    }
    #[allow(unreachable_code)]
    {
        let (ac, ar) = a.as_chunks::<4>();
        let (bc, br) = b.as_chunks::<4>();
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for (x, y) in ac.iter().zip(bc.iter()) {
            s0 += x[0] * y[0];
            s1 += x[1] * y[1];
            s2 += x[2] * y[2];
            s3 += x[3] * y[3];
        }
        let mut total = (s0 + s1) + (s2 + s3);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            total += x * y;
        }
        total
    }
}

#[inline(always)]
fn axpy_f32_4way(dst: &mut [f32], src: &[f32], w: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::{vaddq_f32, vld1q_f32, vmulq_n_f32, vst1q_f32};
        let n = dst.len().min(src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        // SAFETY: NEON is architectural on `aarch64` and indices stay `< n`.
        unsafe {
            let mut i = 0usize;
            while i + 16 <= n {
                let d0 = vaddq_f32(vld1q_f32(dp.add(i)), vmulq_n_f32(vld1q_f32(sp.add(i)), w));
                let d1 = vaddq_f32(
                    vld1q_f32(dp.add(i + 4)),
                    vmulq_n_f32(vld1q_f32(sp.add(i + 4)), w),
                );
                let d2 = vaddq_f32(
                    vld1q_f32(dp.add(i + 8)),
                    vmulq_n_f32(vld1q_f32(sp.add(i + 8)), w),
                );
                let d3 = vaddq_f32(
                    vld1q_f32(dp.add(i + 12)),
                    vmulq_n_f32(vld1q_f32(sp.add(i + 12)), w),
                );
                vst1q_f32(dp.add(i), d0);
                vst1q_f32(dp.add(i + 4), d1);
                vst1q_f32(dp.add(i + 8), d2);
                vst1q_f32(dp.add(i + 12), d3);
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(
                    dp.add(i),
                    vaddq_f32(vld1q_f32(dp.add(i)), vmulq_n_f32(vld1q_f32(sp.add(i)), w)),
                );
                i += 4;
            }
            while i < n {
                *dp.add(i) += w * *sp.add(i);
                i += 1;
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        let (dc, dr) = dst.as_chunks_mut::<4>();
        let (sc, sr) = src.as_chunks::<4>();
        for (d, s) in dc.iter_mut().zip(sc.iter()) {
            d[0] += w * s[0];
            d[1] += w * s[1];
            d[2] += w * s[2];
            d[3] += w * s[3];
        }
        for (d, &s) in dr.iter_mut().zip(sr.iter()) {
            *d += w * s;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn causal_attention_gqa_node_slice(
    q_slice: &[f32],
    k: &[f32],
    v: &[f32],
    anc_flat: &[usize],
    anc_slice: &[(usize, usize)],
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    scores: &mut [f32],
    out_slice: &mut [f32],
) {
    let q_dim = n_head * head_dim;
    let kv_dim = n_kv_head * head_dim;
    let group_size = n_head / n_kv_head;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    for (local_u, &(a_start, a_end)) in anc_slice.iter().enumerate() {
        let chain = &anc_flat[a_start..a_end];
        let len = chain.len();
        for h in 0..n_head {
            let kv_h = h / group_size;
            let q_base = local_u * q_dim + h * head_dim;
            let q_vec = &q_slice[q_base..q_base + head_dim];
            let kv_off = kv_h * head_dim;

            let mut max_sc = f32::NEG_INFINITY;
            for (s, &anc) in chain.iter().enumerate() {
                let k_base = anc * kv_dim + kv_off;
                let k_vec = &k[k_base..k_base + head_dim];
                let sc = dot_f32_4way(q_vec, k_vec) * scale;
                scores[s] = sc;
                if sc > max_sc {
                    max_sc = sc;
                }
            }

            let mut sum_exp = 0.0f32;
            for sc in &mut scores[..len] {
                let e = fast_exp_neg(*sc - max_sc);
                *sc = e;
                sum_exp += e;
            }
            let inv_sum = 1.0f32 / sum_exp;

            let out_base = local_u * q_dim + h * head_dim;
            let dst = &mut out_slice[out_base..out_base + head_dim];
            dst.fill(0.0);
            for (&anc, &prob_unnorm) in chain.iter().zip(scores[..len].iter()) {
                let w = prob_unnorm * inv_sum;
                let v_base = anc * kv_dim + kv_off;
                let v_vec = &v[v_base..v_base + head_dim];
                axpy_f32_4way(dst, v_vec, w);
            }
        }
    }
}

/// Evaluates grouped-query tree causal attention across `anc_ranges` (`delta`
/// nodes), dispatching work-balanced disjoint node intervals across `pool`
/// when `delta * n_head` is large enough while preserving exact bit-identical
/// per-node outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_attention_tree_gqa_parallel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    anc_flat: &[usize],
    anc_ranges: &[(usize, usize)],
    max_active_len: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let delta = anc_ranges.len();
    if delta == 0 || n_head == 0 || head_dim == 0 {
        return;
    }
    let q_dim = n_head * head_dim;
    assert!(q.len() >= delta * q_dim);
    assert!(out.len() >= delta * q_dim);
    assert!(scores.len() >= max_active_len);

    let threads = pool.total_threads();
    let total_chain_len: usize = anc_ranges.iter().map(|&(s, e)| e - s).sum();
    if threads <= 1 || delta < 48 || total_chain_len.saturating_mul(n_head) < 16_384 {
        causal_attention_gqa_node_slice(
            &q[..delta * q_dim],
            k,
            v,
            anc_flat,
            anc_ranges,
            n_head,
            n_kv_head,
            head_dim,
            scores,
            &mut out[..delta * q_dim],
        );
        return;
    }

    // Partition `0..delta` into up to `threads` contiguous node intervals
    // balanced by cumulative ancestor-chain length.
    let mut node_ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    let target_per_worker = total_chain_len.div_ceil(threads).max(1);
    let mut u_start = 0usize;
    let mut acc = 0usize;
    for (u, &(s, e)) in anc_ranges.iter().enumerate() {
        acc += e - s;
        let rem_nodes = delta - (u + 1);
        let rem_slots = threads.saturating_sub(node_ranges.len() + 1);
        if (acc >= target_per_worker && rem_slots > 0 && rem_nodes >= rem_slots) || rem_nodes == 0 {
            node_ranges.push((u_start, u + 1));
            u_start = u + 1;
            acc = 0;
        }
    }
    if u_start < delta {
        if let Some(last) = node_ranges.last_mut() {
            last.1 = delta;
        } else {
            node_ranges.push((u_start, delta));
        }
    }

    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    let task_count = node_ranges.len();
    pool.execute(task_count, caller_scratch, |tid, ws| {
        let (u0, u1) = node_ranges[tid];
        if ws.y_tile.len() < max_active_len {
            ws.y_tile.resize(max_active_len, 0.0);
        }
        // SAFETY: `node_ranges` partitions `0..delta` into strictly disjoint
        // intervals `[u0, u1)` with `u1 <= delta` and `out.len() >= delta * q_dim`,
        // so `[u0 * q_dim .. u1 * q_dim)` is exclusively owned by worker `tid`.
        let dst_slice = unsafe {
            std::slice::from_raw_parts_mut(out_ptr.ptr().add(u0 * q_dim), (u1 - u0) * q_dim)
        };
        causal_attention_gqa_node_slice(
            &q[u0 * q_dim..u1 * q_dim],
            k,
            v,
            anc_flat,
            &anc_ranges[u0..u1],
            n_head,
            n_kv_head,
            head_dim,
            &mut ws.y_tile[..max_active_len],
            dst_slice,
        );
    });
}

/// Parallelized in-place SwiGLU (`gate = silu(gate) * up`) partitioned on
/// 512-element boundaries matching [`swiglu_inplace_fast`]'s internal chunking
/// so outputs are bit-for-bit identical to single-threaded execution.
pub(crate) fn swiglu_inplace_parallel(
    gate: &mut [f32],
    up: &[f32],
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
) {
    let total = gate.len();
    assert_eq!(total, up.len());
    let threads = pool.total_threads();
    let min_swiglu_elems = if cfg!(all(target_os = "macos", not(test))) {
        131_072
    } else {
        16_384
    };
    if threads <= 1 || total < min_swiglu_elems {
        swiglu_inplace_fast(gate, up);
        return;
    }

    let blocks = total.div_ceil(512);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    for tid in 0..threads {
        let b0 = (tid * blocks) / threads;
        let b1 = ((tid + 1) * blocks) / threads;
        let s = (b0 * 512).min(total);
        let e = (b1 * 512).min(total);
        if s < e {
            ranges.push((s, e));
        }
    }

    let gate_ptr = SyncMutPtr(gate.as_mut_ptr());
    let task_count = ranges.len();
    pool.execute(task_count, caller_scratch, |tid, _ws| {
        let (s, e) = ranges[tid];
        // SAFETY: `ranges` partitions `0..total` into strictly disjoint
        // 512-float (2 KiB, 32-cache-line) aligned intervals `[s, e)`.
        let g_slice = unsafe { std::slice::from_raw_parts_mut(gate_ptr.ptr().add(s), e - s) };
        swiglu_inplace_fast(g_slice, &up[s..e]);
    });
}

#[inline(always)]
fn rms_norm_rows_slice(
    x: &[f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let inv_cols = 1.0f32 / (cols as f32);
    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
    let use_avx2 = std::is_x86_feature_detected!("avx2");
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        let sq_sum = dot_f32_4way(row, row);
        let inv_rms = 1.0f32 / (sq_sum * inv_cols + eps).sqrt();
        #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
        if use_avx2 {
            // SAFETY: Runtime check verified `avx2`; `row`, `weight`, `dst` have length >= `cols`.
            unsafe {
                avx2::rms_norm_scale_row_avx2(row, inv_rms, weight, dst);
            }
            continue;
        }
        for c in 0..cols {
            dst[c] = row[c] * inv_rms * weight[c];
        }
    }
}

/// Parallelized row-wise RMSNorm producing bit-for-bit identical rows to
/// single-threaded RMSNorm.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rms_norm_parallel(
    x: &[f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    assert!(x.len() >= rows * cols);
    assert!(out.len() >= rows * cols);
    assert!(weight.len() >= cols);

    let threads = pool.total_threads();
    if threads <= 1 || rows < 96 || rows.saturating_mul(cols) < 98_304 {
        rms_norm_rows_slice(
            &x[..rows * cols],
            rows,
            cols,
            weight,
            eps,
            &mut out[..rows * cols],
        );
        return;
    }

    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    for tid in 0..threads {
        let r0 = (tid * rows) / threads;
        let r1 = ((tid + 1) * rows) / threads;
        if r0 < r1 {
            ranges.push((r0, r1));
        }
    }

    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    let task_count = ranges.len();
    pool.execute(task_count, caller_scratch, |tid, _ws| {
        let (r0, r1) = ranges[tid];
        let n_rows = r1 - r0;
        // SAFETY: `ranges` partitions `0..rows` into strictly disjoint row
        // intervals `[r0, r1)` and `out.len() >= rows * cols`.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(r0 * cols), n_rows * cols) };
        rms_norm_rows_slice(&x[r0 * cols..r1 * cols], n_rows, cols, weight, eps, dst);
    });
}

fn apply_rope_split_half_slice(
    tensor: &mut [f32],
    node_pos: &[usize],
    n_heads: usize,
    head_dim: usize,
    cos_table: &[f32],
    sin_table: &[f32],
) {
    let half = head_dim / 2;
    let row_dim = n_heads * head_dim;
    for (u, &pos) in node_pos.iter().enumerate() {
        let cos = &cos_table[pos * half..(pos + 1) * half];
        let sin = &sin_table[pos * half..(pos + 1) * half];
        let u_base = u * row_dim;
        for h in 0..n_heads {
            let h_base = u_base + h * head_dim;
            let head = &mut tensor[h_base..h_base + head_dim];
            for i in 0..half {
                let x0 = head[i];
                let x1 = head[i + half];
                let c = cos[i];
                let s = sin[i];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x1 * c + x0 * s;
            }
        }
    }
}

/// Parallelized split-half RoPE rotation across nodes `node_pos` (`0.0` ULP drift).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_rope_split_half_parallel(
    tensor: &mut [f32],
    node_pos: &[usize],
    n_heads: usize,
    head_dim: usize,
    cos_table: &[f32],
    sin_table: &[f32],
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
) {
    let rows = node_pos.len();
    let row_dim = n_heads * head_dim;
    if rows == 0 || row_dim == 0 {
        return;
    }
    assert!(tensor.len() >= rows * row_dim);

    let threads = pool.total_threads();
    if threads <= 1 || rows < 96 || rows.saturating_mul(row_dim) < 98_304 {
        apply_rope_split_half_slice(
            &mut tensor[..rows * row_dim],
            node_pos,
            n_heads,
            head_dim,
            cos_table,
            sin_table,
        );
        return;
    }

    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    for tid in 0..threads {
        let r0 = (tid * rows) / threads;
        let r1 = ((tid + 1) * rows) / threads;
        if r0 < r1 {
            ranges.push((r0, r1));
        }
    }

    let ptr = SyncMutPtr(tensor.as_mut_ptr());
    let task_count = ranges.len();
    pool.execute(task_count, caller_scratch, |tid, _ws| {
        let (r0, r1) = ranges[tid];
        // SAFETY: `ranges` partitions `0..rows` into strictly disjoint node
        // intervals `[r0, r1)` and `tensor.len() >= rows * row_dim`.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(ptr.ptr().add(r0 * row_dim), (r1 - r0) * row_dim)
        };
        apply_rope_split_half_slice(
            slice,
            &node_pos[r0..r1],
            n_heads,
            head_dim,
            cos_table,
            sin_table,
        );
    });
}

#[inline(always)]
fn add_inplace_slice(dst: &mut [f32], src: &[f32]) {
    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check verified `avx2`.
            unsafe {
                avx2::add_inplace_f32_avx2(dst, src);
            }
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

/// Parallelized residual addition `dst[i] += src[i]` (`0.0` ULP drift).
pub(crate) fn add_inplace_parallel(
    dst: &mut [f32],
    src: &[f32],
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
) {
    let total = dst.len();
    assert_eq!(total, src.len());
    let threads = pool.total_threads();
    if threads <= 1 || total < 98_304 {
        add_inplace_slice(dst, src);
        return;
    }

    let blocks = total.div_ceil(64);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    for tid in 0..threads {
        let b0 = (tid * blocks) / threads;
        let b1 = ((tid + 1) * blocks) / threads;
        let s = (b0 * 64).min(total);
        let e = (b1 * 64).min(total);
        if s < e {
            ranges.push((s, e));
        }
    }

    let dst_ptr = SyncMutPtr(dst.as_mut_ptr());
    let task_count = ranges.len();
    pool.execute(task_count, caller_scratch, |tid, _ws| {
        let (s, e) = ranges[tid];
        // SAFETY: `ranges` partitions `0..total` into strictly disjoint 64-float
        // (256-byte, 4-cache-line) aligned intervals `[s, e)`.
        let d_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr.ptr().add(s), e - s) };
        add_inplace_slice(d_slice, &src[s..e]);
    });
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
    fn sgemm_nt_q8_matches_unpack_plus_fallback() {
        for &(m, n, k) in &[
            (0, 5, 3),
            (5, 0, 3),
            (5, 3, 0),
            (1, 1, 1),
            (1, 4, 8),
            (2, 4, 9),
            (3, 4, 16),
            (4, 7, 17),
            (7, 13, 19),
            (11, 29, 67),
        ] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
            let b_raw: Vec<u8> = (0..n * k)
                .map(|i| (((i * 37 + 13) % 255) as i32 - 127) as i8 as u8)
                .collect();
            let mut b_f32 = vec![0.0f32; n * k];
            unpack_i8_to_f32_fallback(&b_raw, &mut b_f32);
            let mut w_tile = vec![0.0f32; n * k];
            let mut c_fast = vec![0.0f32; m * n];
            let mut c_ref = vec![0.0f32; m * n];
            sgemm_nt_q8(m, n, k, &a, &b_raw, &mut w_tile, &mut c_fast);
            sgemm_nt_fallback(m, n, k, &a, &b_f32, &mut c_ref);
            for (i, (x, y)) in c_fast.iter().zip(c_ref.iter()).enumerate() {
                assert!(
                    (x - y).abs() < 1e-3,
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

    #[test]
    fn q6_0_pack_unpack_roundtrips_all_63_levels_and_zero_blocks() {
        use crate::format::{push_q6_matrix, Q6MatrixRef};

        let rows = 3usize;
        let cols = 64usize;
        let mut mat = vec![0.0f32; rows * cols];
        // Row 0, block 0: exact values -31..=0 (scale = 1.0 -> exact roundtrip!)
        for (j, slot) in mat.iter_mut().enumerate().take(32) {
            *slot = (j as i32 - 31) as f32;
        }
        // Row 0, block 1: exact values 0..=31 (scale = 1.0 -> exact roundtrip!)
        for j in 0..32 {
            mat[32 + j] = j as f32;
        }
        // Row 1, block 0: all zeros
        // Row 1, block 1: small fractional values
        for j in 0..32 {
            mat[cols + 32 + j] = ((j as f32) - 15.5) * 0.02;
        }
        // Row 2: alternating extreme signed values
        for j in 0..64 {
            mat[2 * cols + j] = if j % 2 == 0 { 1.55 } else { -1.55 };
        }

        let mut raw = Vec::new();
        push_q6_matrix(&mut raw, &mat, rows, cols, 1);
        assert_eq!(raw.len(), rows * (cols / 32) * Q6_BLOCK_BYTES);

        let mut unpacked = vec![0.0f32; rows * cols];
        let mut unpacked_ref = vec![0.0f32; rows * cols];
        unpack_q6_0_to_f32(&raw, &mut unpacked, rows, cols);
        unpack_q6_0_to_f32_fallback(&raw, &mut unpacked_ref, rows, cols);
        for j in 0..rows * cols {
            assert!(
                (unpacked[j] - unpacked_ref[j]).abs() <= 1e-6,
                "NEON vs fallback mismatch at {j}: fast={} ref={}",
                unpacked[j],
                unpacked_ref[j]
            );
        }

        // Row 0 (scale = 1.0 exactly representable in f16) must be exact!
        for j in 0..64 {
            assert_eq!(
                unpacked[j], mat[j],
                "exact q6 roundtrip failed at col {j}: got={} want={}",
                unpacked[j], mat[j]
            );
        }
        // Row 1 block 0 all zeros
        for j in 0..32 {
            assert_eq!(unpacked[cols + j], 0.0);
        }
        // Row 1 block 1 fractional values within half quantization step + f16 rounding
        for j in 32..64 {
            let err = (unpacked[cols + j] - mat[cols + j]).abs();
            assert!(
                err < 0.015,
                "fractional q6 error too large at col {j}: err={err}"
            );
        }
        // Row 2 extreme values within f16 scale tolerance
        for j in 0..64 {
            let err = (unpacked[2 * cols + j] - mat[2 * cols + j]).abs();
            assert!(err < 0.01, "row 2 q6 error too large at col {j}: err={err}");
        }

        // Verify linear_quant with Q6 matches direct sgemm_nt on unpacked matrix
        let m = 3usize;
        let x: Vec<f32> = (0..m * cols)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let q6_ref = QuantMatrixRef::Q6(Q6MatrixRef {
            data_offset: 0,
            rows,
            cols,
            row_bytes: (cols / 32) * Q6_BLOCK_BYTES,
        });
        let mut out_q6 = vec![0.0f32; m * rows];
        let mut out_ref = vec![0.0f32; m * rows];
        let mut w_tile = Vec::new();
        let mut y_tile = Vec::new();
        assert!(linear_quant(
            &raw,
            &x,
            m,
            &q6_ref,
            None,
            &mut out_q6,
            &mut w_tile,
            &mut y_tile,
            None
        ));
        sgemm_nt(m, rows, cols, &x, &unpacked, &mut out_ref);
        for (a, b) in out_q6.iter().zip(out_ref.iter()) {
            assert!((a - b).abs() < 1e-5, "a={a} b={b}");
        }

        // Also verify m=1, 2, 4, 5, 7 across non-multiple-of-4 rows (`7`) for sgemm_nt_q6 directly!
        let rows7 = 7usize;
        let mat7: Vec<f32> = (0..rows7 * cols)
            .map(|i| (((i * 23 + 7) % 63) as f32 - 31.0) * 0.05)
            .collect();
        let mut raw7 = Vec::new();
        push_q6_matrix(&mut raw7, &mat7, rows7, cols, 1);
        let mut unp7 = vec![0.0f32; rows7 * cols];
        unpack_q6_0_to_f32(&raw7, &mut unp7, rows7, cols);
        for &m_t in &[1usize, 2, 3, 4, 5, 9] {
            let xt: Vec<f32> = (0..m_t * cols)
                .map(|i| ((i * 19 + 3) % 17) as f32 * 0.11 - 0.8)
                .collect();
            let mut wt = vec![0.0f32; rows7 * cols];
            let mut got = vec![0.0f32; m_t * rows7];
            let mut want = vec![0.0f32; m_t * rows7];
            sgemm_nt_q6(m_t, rows7, cols, &xt, &raw7, &mut wt, &mut got);
            sgemm_nt_fallback(m_t, rows7, cols, &xt, &unp7, &mut want);
            for (g, w) in got.iter().zip(want.iter()) {
                assert!((g - w).abs() < 1e-4, "m={m_t}: got={g} want={w}");
            }
        }
    }

    #[test]
    fn vmul_and_unscaled_lse_match_fallbacks() {
        for &len in &[0usize, 1, 7, 8, 9, 37, 67] {
            let a: Vec<f32> = (0..len).map(|i| (i as f32 - 18.0) * 0.37).collect();
            let b: Vec<f32> = (0..len).map(|i| ((i % 9) as f32 - 4.0) * 0.13).collect();
            let mut fast = vec![0.0f32; len];
            let mut ref_out = vec![0.0f32; len];
            vmul_f32(&a, &b, &mut fast);
            vmul_f32_fallback(&a, &b, &mut ref_out);
            for (x, y) in fast.iter().zip(ref_out.iter()) {
                assert!((x - y).abs() < 1e-5);
            }
        }

        for &(len1, len2) in &[(1usize, 1usize), (7, 13), (29, 67), (64, 64)] {
            let tile1: Vec<f32> = (0..len1).map(|i| (i as f32 - 30.0) * 0.17).collect();
            let tile2: Vec<f32> = (0..len2).map(|i| (i as f32 - 10.0) * 0.21).collect();
            let (mut m_fast, mut s_fast) = (f32::NEG_INFINITY, 0.0f32);
            let (mut m_ref, mut s_ref) = (f32::NEG_INFINITY, 0.0f32);
            let mut r1a = tile1.clone();
            let mut r1b = tile1;
            assert!(lm_head_tile_lse_row_unscaled(
                &mut r1a,
                &mut m_fast,
                &mut s_fast
            ));
            assert!(lm_head_tile_lse_row_unscaled_fallback(
                &mut r1b, &mut m_ref, &mut s_ref
            ));
            let mut r2a = tile2.clone();
            let mut r2b = tile2;
            assert!(lm_head_tile_lse_row_unscaled(
                &mut r2a,
                &mut m_fast,
                &mut s_fast
            ));
            assert!(lm_head_tile_lse_row_unscaled_fallback(
                &mut r2b, &mut m_ref, &mut s_ref
            ));
            let lse_fast = f64::from(m_fast) + f64::from(s_fast).ln();
            let lse_ref = f64::from(m_ref) + f64::from(s_ref).ln();
            assert!((lse_fast - lse_ref).abs() < 1e-4);
        }
    }

    #[test]
    fn vmul_and_vma_inplace_match_reference() {
        for &len in &[0usize, 1, 7, 8, 9, 31, 67] {
            let orig: Vec<f32> = (0..len).map(|i| (i as f32 - 15.0) * 0.31).collect();
            let scales: Vec<f32> = (0..len).map(|i| ((i % 7) as f32 - 3.0) * 0.17).collect();
            let biases: Vec<f32> = (0..len).map(|i| (i as f32) * -0.07).collect();

            let mut mul_dst = orig.clone();
            vmul_inplace_f32(&mut mul_dst, &scales);
            let mut mul_ref = vec![0.0f32; len];
            vmul_f32_fallback(&orig, &scales, &mut mul_ref);
            for (i, (got, want)) in mul_dst.iter().zip(mul_ref.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1e-5,
                    "vmul len={len} i={i}: {got} vs {want}"
                );
            }

            let mut ma_dst = orig.clone();
            vma_inplace_f32(&mut ma_dst, &scales, &biases);
            let mut ma_ref = vec![0.0f32; len];
            vma_f32_fallback(&orig, &scales, &biases, &mut ma_ref);
            for (i, (got, want)) in ma_dst.iter().zip(ma_ref.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1e-5,
                    "vma len={len} i={i}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn linear_quant_group_parallel_matches_single_threaded_reference() {
        use crate::format::Q8MatrixRef;

        // Combined ops = 19 * (144 + 176 + 195) * 96 = 939_360 >= PARALLEL_LINEAR_MIN_OPS,
        // exercising multi-target 16-column-aligned parallel dispatch including
        // non-multiple-of-16 tail columns (`195`).
        let m = 19usize;
        let k = 96usize;
        let ns = [144usize, 176usize, 195usize];

        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.08)
            .collect();

        let mut buf: Vec<u8> = Vec::new();
        let mut weights: Vec<QuantMatrixRef> = Vec::new();
        let mut biases: Vec<Vec<f32>> = Vec::new();
        for (t_idx, &n) in ns.iter().enumerate() {
            let offset = buf.len();
            for idx in 0..n * k {
                let v = ((((idx * (31 + t_idx * 7) + 11) % 251) as i32) - 125) as i8;
                buf.push(v as u8);
            }
            let scales: Vec<f32> = (0..n)
                .map(|r| 0.01 + ((r + t_idx * 13) % 19) as f32 * 0.004)
                .collect();
            let bias: Vec<f32> = (0..n)
                .map(|r| ((r % 11) as f32 - 5.0) * 0.03 * (t_idx + 1) as f32)
                .collect();
            weights.push(QuantMatrixRef::Q8(Q8MatrixRef {
                rows: n,
                cols: k,
                data_offset: offset,
                scales,
            }));
            biases.push(bias);
        }

        for with_bias in [false, true] {
            let mut out_par: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0.0; m * n]).collect();
            let mut out_ref: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0.0; m * n]).collect();

            {
                let mut pool = LmPool::new(4);
                let mut ws = WorkerScratch::default();
                let (o0, rest) = out_par.split_at_mut(1);
                let (o1, o2) = rest.split_at_mut(1);
                let mut targets = [
                    LinearTarget {
                        weight: &weights[0],
                        bias: with_bias.then_some(biases[0].as_slice()),
                        out: &mut o0[0],
                    },
                    LinearTarget {
                        weight: &weights[1],
                        bias: with_bias.then_some(biases[1].as_slice()),
                        out: &mut o1[0],
                    },
                    LinearTarget {
                        weight: &weights[2],
                        bias: with_bias.then_some(biases[2].as_slice()),
                        out: &mut o2[0],
                    },
                ];
                assert!(linear_quant_group(
                    &buf,
                    &x,
                    m,
                    &mut targets,
                    &mut pool,
                    &mut ws,
                    None
                ));
            }

            {
                let mut w_tile = Vec::new();
                let mut y_tile = Vec::new();
                for t_idx in 0..ns.len() {
                    assert!(linear_quant(
                        &buf,
                        &x,
                        m,
                        &weights[t_idx],
                        with_bias.then_some(biases[t_idx].as_slice()),
                        &mut out_ref[t_idx],
                        &mut w_tile,
                        &mut y_tile,
                        None
                    ));
                }
            }

            for t_idx in 0..ns.len() {
                for (i, (&got, &want)) in
                    out_par[t_idx].iter().zip(out_ref[t_idx].iter()).enumerate()
                {
                    assert!(
                        (got - want).abs() < 1e-4,
                        "with_bias={with_bias} target={t_idx} idx={i}: par={got} ref={want}"
                    );
                }
            }
        }
    }

    #[test]
    fn swiglu_inplace_fast_matches_reference_across_chunks_and_extremes() {
        let len = 1105usize; // spans >2 chunks of 512 + tail remainder
        let mut gate: Vec<f32> = (0..len)
            .map(|i| match i {
                0 => -120.0,
                1 => -88.0,
                2 => 0.0,
                3 => 88.0,
                4 => 120.0,
                _ => ((i as f32) - 550.0) * 0.03,
            })
            .collect();
        let up: Vec<f32> = (0..len).map(|i| ((i % 23) as f32 - 11.0) * 0.25).collect();
        let expected: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let sig = if g >= 0.0 {
                    1.0 / (1.0 + (-g).exp())
                } else {
                    let e = g.exp();
                    e / (1.0 + e)
                };
                g * sig * u
            })
            .collect();
        swiglu_inplace_fast(&mut gate, &up);
        for (i, (&got, &want)) in gate.iter().zip(expected.iter()).enumerate() {
            assert!(
                got.is_finite() && (got - want).abs() < 1e-4,
                "idx={i}: got={got} want={want}"
            );
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn neon_kernels_match_reference_across_odd_and_even_shapes() {
        for &(m, n, k) in &[
            (1usize, 1usize, 1usize),
            (1, 5, 16),
            (2, 7, 33),
            (3, 11, 67),
        ] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
            let b_raw: Vec<u8> = (0..n * k)
                .map(|i| (((i * 29 + 7) % 255) as i32 - 127) as i8 as u8)
                .collect();
            let mut b_f32_neon = vec![0.0f32; n * k];
            let mut b_f32_ref = vec![0.0f32; n * k];
            unsafe {
                neon::unpack_i8_to_f32_neon(&b_raw, &mut b_f32_neon);
            }
            unpack_i8_to_f32_fallback(&b_raw, &mut b_f32_ref);
            assert_eq!(b_f32_neon, b_f32_ref);

            let mut c_q8_neon = vec![0.0f32; m * n];
            let mut c_fp_neon = vec![0.0f32; m * n];
            let mut c_ref = vec![0.0f32; m * n];
            unsafe {
                neon::sgemm_nt_q8_neon(m, n, k, &a, &b_raw, &mut c_q8_neon);
                neon::sgemm_nt_neon(m, n, k, &a, &b_f32_ref, &mut c_fp_neon);
            }
            sgemm_nt_fallback(m, n, k, &a, &b_f32_ref, &mut c_ref);
            for i in 0..m * n {
                assert!((c_q8_neon[i] - c_ref[i]).abs() < 1e-3);
                assert!((c_fp_neon[i] - c_ref[i]).abs() < 1e-3);
            }
        }

        let len = 19usize;
        let x: Vec<f32> = (0..len).map(|i| (i as f32 - 9.0) * 0.3).collect();
        let sc: Vec<f32> = (0..len).map(|i| 0.05 + (i % 5) as f32 * 0.02).collect();
        let bi: Vec<f32> = (0..len).map(|i| (i as f32) * -0.1).collect();
        let mut mul_out = vec![0.0f32; len];
        let mut vma_out = vec![0.0f32; len];
        let mut mul_ip = x.clone();
        let mut vma_ip = x.clone();
        unsafe {
            neon::vmul_f32_neon(&x, &sc, &mut mul_out);
            neon::vma_f32_neon(&x, &sc, &bi, &mut vma_out);
            neon::vmul_inplace_f32_neon(&mut mul_ip, &sc);
            neon::vma_inplace_f32_neon(&mut vma_ip, &sc, &bi);
        }
        for i in 0..len {
            assert!((mul_out[i] - x[i] * sc[i]).abs() < 1e-5);
            assert!((mul_ip[i] - x[i] * sc[i]).abs() < 1e-5);
            assert!((vma_out[i] - x[i].mul_add(sc[i], bi[i])).abs() < 1e-5);
            assert!((vma_ip[i] - x[i].mul_add(sc[i], bi[i])).abs() < 1e-5);
        }
    }

    #[test]
    fn q4_and_q5_unpack_gemm_and_parallel_group_match_pure_rust_reference() {
        use crate::format::{push_q4_matrix, push_q5_matrix, Q4MatrixRef, Q5MatrixRef};

        for &(m, n, k) in &[
            (1usize, 5usize, 32usize),
            (2, 9, 64),
            (3, 13, 96),
            (4, 17, 64),
            (7, 19, 96),
        ] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| (((i * 19 + 7) % 31) as f32 - 15.0) * 0.11)
                .collect();
            let w_src: Vec<f32> = (0..n * k)
                .map(|i| (((i * 23 + 11) % 41) as f32 - 20.0) * 0.04)
                .collect();

            // Q4_0
            let mut q4_buf = Vec::new();
            push_q4_matrix(&mut q4_buf, &w_src, n, k, 1);
            let mut q4_fast_f32 = vec![0.0f32; n * k];
            let mut q4_ref_f32 = vec![0.0f32; n * k];
            unpack_q4_0_to_f32(&q4_buf, &mut q4_fast_f32, n, k);
            unpack_q4_0_to_f32_fallback(&q4_buf, &mut q4_ref_f32, n, k);
            for i in 0..n * k {
                assert!(
                    (q4_fast_f32[i] - q4_ref_f32[i]).abs() < 1e-6,
                    "q4 unpack mismatch at {i}: fast={} ref={}",
                    q4_fast_f32[i],
                    q4_ref_f32[i]
                );
            }
            let mut w_tile = vec![0.0f32; n * k];
            let mut c_q4 = vec![0.0f32; m * n];
            let mut c_q4_ref = vec![0.0f32; m * n];
            sgemm_nt_q4(m, n, k, &a, &q4_buf, &mut w_tile, &mut c_q4);
            sgemm_nt_fallback(m, n, k, &a, &q4_ref_f32, &mut c_q4_ref);
            for i in 0..m * n {
                assert!(
                    (c_q4[i] - c_q4_ref[i]).abs() < 1e-3,
                    "q4 gemm shape=({m},{n},{k}) idx {i}: got={} want={}",
                    c_q4[i],
                    c_q4_ref[i]
                );
            }

            // Q5_0
            let mut q5_buf = Vec::new();
            push_q5_matrix(&mut q5_buf, &w_src, n, k, 1);
            let mut q5_fast_f32 = vec![0.0f32; n * k];
            let mut q5_ref_f32 = vec![0.0f32; n * k];
            unpack_q5_0_to_f32(&q5_buf, &mut q5_fast_f32, n, k);
            unpack_q5_0_to_f32_fallback(&q5_buf, &mut q5_ref_f32, n, k);
            for i in 0..n * k {
                assert!(
                    (q5_fast_f32[i] - q5_ref_f32[i]).abs() < 1e-6,
                    "q5 unpack mismatch at {i}: fast={} ref={}",
                    q5_fast_f32[i],
                    q5_ref_f32[i]
                );
            }
            let mut c_q5 = vec![0.0f32; m * n];
            let mut c_q5_ref = vec![0.0f32; m * n];
            sgemm_nt_q5(m, n, k, &a, &q5_buf, &mut w_tile, &mut c_q5);
            sgemm_nt_fallback(m, n, k, &a, &q5_ref_f32, &mut c_q5_ref);
            for i in 0..m * n {
                assert!(
                    (c_q5[i] - c_q5_ref[i]).abs() < 1e-3,
                    "q5 gemm shape=({m},{n},{k}) idx {i}: got={} want={}",
                    c_q5[i],
                    c_q5_ref[i]
                );
            }
        }

        // Parallel 4-thread `linear_quant_group` for Q4_0 and Q5_0 across both
        // fused NEON (`m = 3`) and AMX/BLAS (`m = 19`) batch sizes.
        let k = 96usize;
        let ns = [144usize, 177usize];
        let mut buf = Vec::new();
        let w0_src: Vec<f32> = (0..ns[0] * k)
            .map(|i| (((i * 13 + 3) % 37) as f32 - 18.0) * 0.03)
            .collect();
        let w1_src: Vec<f32> = (0..ns[1] * k)
            .map(|i| (((i * 29 + 9) % 43) as f32 - 21.0) * 0.03)
            .collect();
        let off0 = buf.len();
        push_q4_matrix(&mut buf, &w0_src, ns[0], k, 8);
        let off1 = buf.len();
        push_q5_matrix(&mut buf, &w1_src, ns[1], k, 8);
        let w0 = QuantMatrixRef::Q4(Q4MatrixRef {
            data_offset: off0,
            rows: ns[0],
            cols: k,
            row_bytes: (k / 32) * Q4_BLOCK_BYTES,
        });
        let w1 = QuantMatrixRef::Q5(Q5MatrixRef {
            data_offset: off1,
            rows: ns[1],
            cols: k,
            row_bytes: (k / 32) * Q5_BLOCK_BYTES,
        });

        for m in [3usize, 21usize] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.08)
                .collect();
            let mut out0_par = vec![0.0f32; m * ns[0]];
            let mut out1_par = vec![0.0f32; m * ns[1]];
            let mut out0_ref = vec![0.0f32; m * ns[0]];
            let mut out1_ref = vec![0.0f32; m * ns[1]];

            let mut pool = LmPool::new(4);
            let mut ws = WorkerScratch::default();
            let mut targets = [
                LinearTarget {
                    weight: &w0,
                    bias: None,
                    out: &mut out0_par,
                },
                LinearTarget {
                    weight: &w1,
                    bias: None,
                    out: &mut out1_par,
                },
            ];
            assert!(linear_quant_group(
                &buf,
                &x,
                m,
                &mut targets,
                &mut pool,
                &mut ws,
                None
            ));
            let mut wt = Vec::new();
            let mut yt = Vec::new();
            assert!(linear_quant(
                &buf,
                &x,
                m,
                &w0,
                None,
                &mut out0_ref,
                &mut wt,
                &mut yt,
                None
            ));
            assert!(linear_quant(
                &buf,
                &x,
                m,
                &w1,
                None,
                &mut out1_ref,
                &mut wt,
                &mut yt,
                None
            ));
            for i in 0..out0_par.len() {
                assert!(
                    (out0_par[i] - out0_ref[i]).abs() < 1e-3,
                    "m={m} q4 par vs seq idx {i}"
                );
            }
            for i in 0..out1_par.len() {
                assert!(
                    (out1_par[i] - out1_ref[i]).abs() < 1e-3,
                    "m={m} q5 par vs seq idx {i}"
                );
            }
        }

        // Parallel 4-thread `linear_quant_group` for Q6_0 across fused NEON (`m = 1, 2, 3`)
        // and AMX/BLAS (`m = 21`) batch sizes.
        use crate::format::{push_q6_matrix, Q6MatrixRef};
        let mut q6_buf = Vec::new();
        let off_q6_0 = q6_buf.len();
        push_q6_matrix(&mut q6_buf, &w0_src, ns[0], k, 8);
        let off_q6_1 = q6_buf.len();
        push_q6_matrix(&mut q6_buf, &w1_src, ns[1], k, 8);
        let wq6_0 = QuantMatrixRef::Q6(Q6MatrixRef {
            data_offset: off_q6_0,
            rows: ns[0],
            cols: k,
            row_bytes: (k / 32) * Q6_BLOCK_BYTES,
        });
        let wq6_1 = QuantMatrixRef::Q6(Q6MatrixRef {
            data_offset: off_q6_1,
            rows: ns[1],
            cols: k,
            row_bytes: (k / 32) * Q6_BLOCK_BYTES,
        });
        for m in [1usize, 2, 3, 21] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.08)
                .collect();
            let mut out0_par = vec![0.0f32; m * ns[0]];
            let mut out1_par = vec![0.0f32; m * ns[1]];
            let mut out0_ref = vec![0.0f32; m * ns[0]];
            let mut out1_ref = vec![0.0f32; m * ns[1]];
            let mut pool = LmPool::new(4);
            let mut ws = WorkerScratch::default();
            let mut targets = [
                LinearTarget {
                    weight: &wq6_0,
                    bias: None,
                    out: &mut out0_par,
                },
                LinearTarget {
                    weight: &wq6_1,
                    bias: None,
                    out: &mut out1_par,
                },
            ];
            assert!(linear_quant_group(
                &q6_buf,
                &x,
                m,
                &mut targets,
                &mut pool,
                &mut ws,
                None
            ));
            let mut wt = Vec::new();
            let mut yt = Vec::new();
            assert!(linear_quant(
                &q6_buf,
                &x,
                m,
                &wq6_0,
                None,
                &mut out0_ref,
                &mut wt,
                &mut yt,
                None
            ));
            assert!(linear_quant(
                &q6_buf,
                &x,
                m,
                &wq6_1,
                None,
                &mut out1_ref,
                &mut wt,
                &mut yt,
                None
            ));
            for i in 0..out0_par.len() {
                assert!(
                    (out0_par[i] - out0_ref[i]).abs() < 1e-4,
                    "m={m} q6 par vs seq target0 idx {i}"
                );
            }
            for i in 0..out1_par.len() {
                assert!(
                    (out1_par[i] - out1_ref[i]).abs() < 1e-4,
                    "m={m} q6 par vs seq target1 idx {i}"
                );
            }
        }
    }
}
