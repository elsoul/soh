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

use crate::format::{f16_to_f32, QuantMatrixRef, Q6_BLOCK_BYTES, Q6_BLOCK_ELEMS};
use crate::pool::{LmPool, WorkerScratch};

/// Minimum FMA operations (`m * total_n * k`) required before dispatching a
/// `linear_quant_group` across worker threads (avoids wake overhead on tiny
/// matrices while parallelizing every real Transformer projection).
const PARALLEL_LINEAR_MIN_OPS: usize = 512 * 1024;

/// Target `f32` elements per layer linear-projection tile (`1024K * 4 = 4 MiB`).
/// Sized so every GPT-2 (`1536 × 512`, `1024 × 512`) and Llama (`2048 × 512`,
/// `512 × 2048`) projection executes in one single zero-copy tile without
/// remainder-tile tail dispatch or `y_tile -> out` copies.
const LAYER_TARGET_TILE_ELEMS: usize = 1024 * 1024;

/// Target `f32` elements per `lm_head` vocabulary tile.
///
/// - On macOS and zero-dependency `x86_64` AVX2+FMA builds, `256K * 4 = 1 MiB`
///   keeps tiles L2-hot and avoids Apple `libBLAS` large-buffer `posix_memalign`
///   churn across 49k-vocabulary sweeps.
/// - On non-macOS multi-threaded OpenBLAS builds (`feature = "cblas"`),
///   `1024K * 4 = 4 MiB` (2,048 rows at `d=512`) cuts OpenBLAS thread-pool
///   barrier synchronizations by 4× (96 → 24 tiles on 49k vocab).
#[cfg(all(not(target_os = "macos"), feature = "cblas"))]
const LM_HEAD_TARGET_TILE_ELEMS: usize = 1024 * 1024;
#[cfg(not(all(not(target_os = "macos"), feature = "cblas")))]
const LM_HEAD_TARGET_TILE_ELEMS: usize = 256 * 1024;

/// Maximum output rows dequantized per tile during layer linear projections.
pub(crate) const LAYER_TILE_ROWS: usize = 2048;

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
#[inline(always)]
fn fast_q6_scale_to_f32(bits: u16) -> f32 {
    let exp = u32::from(bits >> 10);
    if exp != 0 && exp < 31 {
        f32::from_bits(((exp + 112) << 23) | (u32::from(bits & 0x03FF) << 13))
    } else if bits == 0 {
        0.0
    } else {
        f16_to_f32(bits)
    }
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

/// ARM64 NEON vectorized Q6_0 block-32 unpacker.
///
/// Unpacks each 26-byte block (2-byte `f16` scale + 24 packed 6-bit bytes) into
/// 32 `f32` outputs using two 16-float NEON passes (`vqtbl1q_u8` into 4×24-bit
/// `u32` lanes -> shifts/masks -> `vcvtq_f32_u32` + `vfmaq_f32` -> `vst4q_f32`).
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(crate) fn unpack_q6_0_to_f32(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    use core::arch::aarch64::{
        float32x4x4_t, vandq_u32, vcvtq_f32_u32, vdupq_n_f32, vdupq_n_u32, vfmaq_f32, vld1q_u8,
        vqtbl1q_u8, vreinterpretq_u32_u8, vshrq_n_u32, vst4q_f32,
    };

    assert!(cols > 0 && cols.is_multiple_of(Q6_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q6_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q6_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    const IDX_FIRST: [u8; 16] = [0, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF];
    const IDX_SECOND: [u8; 16] = [
        4, 5, 6, 0xFF, 7, 8, 9, 0xFF, 10, 11, 12, 0xFF, 13, 14, 15, 0xFF,
    ];

    let (src_blocks, src_rem) = src.as_chunks::<Q6_BLOCK_BYTES>();
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<Q6_BLOCK_ELEMS>();
    debug_assert!(src_rem.is_empty() && dst_rem.is_empty());

    // SAFETY: NEON is architectural on all `aarch64` targets. Every `blk_src`
    // is a fixed `[u8; 26]` array so `blk_src.as_ptr().add(2)` (16 bytes: 2..18)
    // and `blk_src.as_ptr().add(10)` (16 bytes: 10..26) are strictly in bounds.
    // Every `blk_dst` is a fixed `[f32; 32]` array so writing 16 `f32`s at
    // offset 0 and offset 16 via `vst4q_f32` is strictly in bounds and non-aliasing.
    unsafe {
        let idx0 = vld1q_u8(IDX_FIRST.as_ptr());
        let idx1 = vld1q_u8(IDX_SECOND.as_ptr());
        let mask6 = vdupq_n_u32(0x3F);

        for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
            let scale = fast_q6_scale_to_f32(u16::from_le_bytes([blk_src[0], blk_src[1]]));
            let vscale = vdupq_n_f32(scale);
            let vbias = vdupq_n_f32(-32.0 * scale);
            let sptr = blk_src.as_ptr();
            let dptr = blk_dst.as_mut_ptr();

            // Half 0: packed bytes [2..14] inside 16-byte load [2..18] -> 16 floats [0..16]
            let raw0 = vld1q_u8(sptr.add(2));
            let w0 = vreinterpretq_u32_u8(vqtbl1q_u8(raw0, idx0));
            let f00 = vfmaq_f32(vbias, vcvtq_f32_u32(vandq_u32(w0, mask6)), vscale);
            let f01 = vfmaq_f32(
                vbias,
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w0), mask6)),
                vscale,
            );
            let f02 = vfmaq_f32(
                vbias,
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w0), mask6)),
                vscale,
            );
            let f03 = vfmaq_f32(vbias, vcvtq_f32_u32(vshrq_n_u32::<18>(w0)), vscale);
            vst4q_f32(dptr, float32x4x4_t(f00, f01, f02, f03));

            // Half 1: packed bytes [14..26] inside 16-byte load [10..26] -> 16 floats [16..32]
            let raw1 = vld1q_u8(sptr.add(10));
            let w1 = vreinterpretq_u32_u8(vqtbl1q_u8(raw1, idx1));
            let f10 = vfmaq_f32(vbias, vcvtq_f32_u32(vandq_u32(w1, mask6)), vscale);
            let f11 = vfmaq_f32(
                vbias,
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w1), mask6)),
                vscale,
            );
            let f12 = vfmaq_f32(
                vbias,
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w1), mask6)),
                vscale,
            );
            let f13 = vfmaq_f32(vbias, vcvtq_f32_u32(vshrq_n_u32::<18>(w1)), vscale);
            vst4q_f32(dptr.add(16), float32x4x4_t(f10, f11, f12, f13));
        }
    }
}

/// Unpacks `rows` rows of block-32 symmetric Q6_0 weights (`cols % 32 == 0`,
/// 26 bytes per 32-element block: 2-byte `f16` scale + 24 packed 6-bit values)
/// directly into scaled `f32` values in `dst` with zero heap allocations.
#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
#[inline]
pub(crate) fn unpack_q6_0_to_f32(src: &[u8], dst: &mut [f32], rows: usize, cols: usize) {
    unpack_q6_0_to_f32_fallback(src, dst, rows, cols);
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
            if w_tile.len() < tile_n * k {
                w_tile.resize(tile_n * k, 0.0);
            }
            // Fast single-tile bias-free path: write SGEMM output directly into `out`.
            if tile_n == n && bias.is_none() {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let raw = w.row_bytes(buf, 0, n);
                unpack_q6_0_to_f32(raw, &mut w_tile[..n * k], n, k);
                sgemm_nt(m, n, k, x, &w_tile[..n * k], &mut out[..m * n]);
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
                unpack_q6_0_to_f32(raw, &mut w_tile[..tn * k], tn, k);
                sgemm_nt(m, tn, k, x, &w_tile[..tn * k], &mut y_tile[..m * tn]);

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
        let need = cols * k;
        if w_tile.len() < need {
            w_tile.resize(need, 0.0);
        }
        unpack_i8_to_f32(b_raw, &mut w_tile[..need]);
        let mi = i32::try_from(m).expect("linear_q8_cols_inplace: m exceeds i32");
        let ni = i32::try_from(cols).expect("linear_q8_cols_inplace: cols exceeds i32");
        let ki = i32::try_from(k).expect("linear_q8_cols_inplace: k exceeds i32");
        let ldci = i32::try_from(ldc).expect("linear_q8_cols_inplace: ldc exceeds i32");
        // SAFETY: `a` has >= `m * k` f32s (`lda = k`), `w_tile` has >= `cols * k`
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
                c_ptr.add(col_start),
                ldci,
            );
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
        let need = cols.min(4) * k;
        if w_tile.len() < need {
            w_tile.resize(need, 0.0);
        }
        // SAFETY: Runtime check verified `avx2` + `fma`; `w_tile` holds at
        // least `cols.min(4) * k` floats, and caller guarantees exclusive
        // ownership of columns `col_start..col_end`.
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

/// Evaluates one or more linear projections sharing the same input `x[m, k]`
/// (for example `[q_proj, k_proj, v_proj]` or `[gate_proj, up_proj]`).
///
/// When `pool` has multiple threads and every target is `Q8_0` with sufficient
/// work (`>= PARALLEL_LINEAR_MIN_OPS`), partitions the combined output columns
/// into 16-column (64-byte cache-line) aligned stripes across all workers in a
/// single pool dispatch with zero `y_tile` copies. Otherwise runs [`linear_quant`]
/// sequentially on the caller thread.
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
    let mut all_q8_same_k = true;
    for t in targets.iter() {
        let n = t.weight.rows();
        assert!(x.len() >= m * t.weight.cols());
        assert!(t.out.len() >= m * n);
        if let Some(b) = t.bias {
            assert_eq!(b.len(), n);
        }
        total_n = total_n.saturating_add(n);
        if !matches!(t.weight, QuantMatrixRef::Q8(_)) || t.weight.cols() != k {
            all_q8_same_k = false;
        }
    }

    let total_ops = m.saturating_mul(total_n).saturating_mul(k);
    if threads <= 1 || !all_q8_same_k || total_n < 64 || total_ops < PARALLEL_LINEAR_MIN_OPS {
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

    // Extract immutable weight metadata and disjoint writable base pointers once
    // before dispatching to workers.
    struct TargetDesc<'a> {
        q8: &'a crate::format::Q8MatrixRef,
        bias: Option<&'a [f32]>,
        out_ptr: SyncMutPtr,
        n: usize,
        offset: usize,
    }
    let mut descs: Vec<TargetDesc<'_>> = Vec::with_capacity(targets.len());
    let mut running_offset = 0usize;
    for t in targets.iter_mut() {
        let QuantMatrixRef::Q8(q8) = t.weight else {
            unreachable!("checked all_q8_same_k");
        };
        let n = q8.rows;
        descs.push(TargetDesc {
            q8,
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
            let raw = desc.q8.row_bytes(buf, col_start, col_end);
            let scales = &desc.q8.scales[col_start..col_end];
            let bias_slice = desc.bias.map(|b| &b[col_start..col_end]);
            // SAFETY: `ranges` partitions `0..total_n` into strictly disjoint
            // intervals, so `(desc, col_start..col_end)` is exclusively owned
            // by worker `tid`, and `desc.out_ptr` is valid for `m * desc.n`.
            unsafe {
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
        }
    });

    !timed_out.load(Ordering::Relaxed)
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
}
