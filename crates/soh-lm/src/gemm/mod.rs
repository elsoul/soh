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

mod linear;
mod linear_block;
mod linear_group;
mod linear_q8;
mod lse;
mod parallel_attn;
mod parallel_norm;
mod sgemm;
mod sgemm_block;
#[cfg(test)]
mod tests;
mod unpack;
mod vec_math;

pub(crate) use linear::linear_quant;
pub(crate) use linear_group::linear_quant_group;
pub(crate) use linear_q8::LinearTarget;
pub(crate) use lse::{lm_head_tile_lse_row, lm_head_tile_lse_row_unscaled};
#[cfg(test)]
use lse::{lm_head_tile_lse_row_fallback, lm_head_tile_lse_row_unscaled_fallback};
pub(crate) use parallel_attn::causal_attention_tree_gqa_parallel;
pub(crate) use parallel_norm::{
    add_inplace_parallel, apply_rope_split_half_parallel, rms_norm_parallel,
    swiglu_inplace_parallel,
};
#[cfg(test)]
use sgemm::sgemm_nt_fallback;
pub(crate) use sgemm::{sgemm_nt, sgemm_nt_q8};
pub(crate) use sgemm_block::{sgemm_nt_q4, sgemm_nt_q5, sgemm_nt_q6};
pub(crate) use unpack::{
    unpack_i8_to_f32, unpack_q4_0_to_f32, unpack_q5_0_to_f32, unpack_q6_0_to_f32,
};
#[cfg(test)]
use unpack::{
    unpack_i8_to_f32_fallback, unpack_q4_0_to_f32_fallback, unpack_q5_0_to_f32_fallback,
    unpack_q6_0_to_f32_fallback,
};
pub(crate) use vec_math::{fast_exp_neg, swiglu_inplace_fast};
use vec_math::{vma_f32, vma_inplace_f32, vmul_f32, vmul_inplace_f32};
#[cfg(test)]
use vec_math::{vma_f32_fallback, vmul_f32_fallback};
