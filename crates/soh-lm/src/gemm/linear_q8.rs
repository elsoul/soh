//! Disjoint-column in-place `Q8_0` linear projection worker stripe kernel.

use super::*;

/// Raw writable matrix base pointer passed to scoped worker threads operating
/// on strictly disjoint column ranges `[col_start..col_end)` of each row.
#[derive(Clone, Copy)]
pub(super) struct SyncMutPtr(pub(super) *mut f32);

impl SyncMutPtr {
    #[inline(always)]
    pub(super) fn ptr(self) -> *mut f32 {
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
pub(super) unsafe fn linear_q8_cols_inplace(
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
