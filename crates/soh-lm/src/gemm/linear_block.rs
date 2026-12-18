//! Disjoint-column in-place block-quantized (`Q6_0`/`Q4_0`/`Q5_0`) linear projection worker stripe kernel.

use super::*;

#[derive(Clone, Copy)]
pub(super) enum BlockQuantKind {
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
pub(super) unsafe fn linear_block_quant_cols_inplace(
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
