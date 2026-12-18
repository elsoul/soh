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
#[cfg(not(feature = "cblas"))]
use core::arch::x86_64::{
    __m128, __m256, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_shuffle_ps,
    _mm256_unpackhi_ps, _mm256_unpacklo_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadu_ps,
    _mm_movehl_ps, _mm_shuffle_ps, _mm_storeu_ps,
};

/// 8-wide AVX2+FMA online log-sum-exp tile update on an already-scaled row.
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemm) unsafe fn lm_head_tile_lse_row_unscaled_avx2(
    row: &mut [f32],
    row_max: &mut f32,
    row_sum_exp: &mut f32,
) -> bool {
    let n = row.len();
    if n == 0 {
        return true;
    }
    let mut max_lanes = [f32::NEG_INFINITY; 8];
    let mut j = 0usize;
    {
        let row_ptr = row.as_ptr();
        // SAFETY: `j + 8 <= n == row.len()` for every load.
        unsafe {
            let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
            while j + 8 <= n {
                let v = _mm256_loadu_ps(row_ptr.add(j));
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
        let v = row[j];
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

    let mut sum_lanes = [0.0f32; 8];
    let mut j2 = 0usize;
    {
        let row_ptr = row.as_ptr();
        // SAFETY: `j2 + 8 <= n == row.len()` for every load.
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

/// AVX2+FMA vectorized Q6_0 block-32 unpacker (`26` bytes -> `32` `f32`s).
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemm) unsafe fn unpack_q6_0_to_f32_avx2(
    src: &[u8],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
    assert!(cols > 0 && cols.is_multiple_of(Q6_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q6_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q6_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    let (src_blocks, _) = src.as_chunks::<Q6_BLOCK_BYTES>();
    let (dst_blocks, _) = dst.as_chunks_mut::<Q6_BLOCK_ELEMS>();

    // SAFETY: `avx2` + `fma` verified by caller; every 8-byte `_mm_loadl_epi64`
    // read (`2..10`, `8..16`, `14..22`, `18..26`) stays strictly inside each
    // 26-byte block `[u8; 26]` and writes 32 `f32`s into `[f32; 32]`.
    unsafe {
        let shuf012 = _mm256_setr_epi8(
            0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, // weights 0..4
            3, 4, 5, -1, 3, 4, 5, -1, 3, 4, 5, -1, 3, 4, 5, -1, // weights 4..8
        );
        let shuf_last = _mm256_setr_epi8(
            2, 3, 4, -1, 2, 3, 4, -1, 2, 3, 4, -1, 2, 3, 4, -1, // weights 24..28
            5, 6, 7, -1, 5, 6, 7, -1, 5, 6, 7, -1, 5, 6, 7, -1, // weights 28..32
        );
        let shifts = _mm256_setr_epi32(0, 6, 12, 18, 0, 6, 12, 18);
        let mask_3f = _mm256_set1_epi32(0x3F);

        for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
            let scale = crate::gemm::unpack::fast_f16_scale_to_f32(u16::from_le_bytes([
                blk_src[0], blk_src[1],
            ]));
            let vscale = _mm256_set1_ps(scale);
            let vbias = _mm256_set1_ps(-32.0 * scale);
            let sptr = blk_src.as_ptr();
            let dptr = blk_dst.as_mut_ptr();

            macro_rules! unpack_8_q6 {
                ($byte_off:expr, $shuf:ident, $dst_off:expr) => {{
                    let b64 = _mm_loadl_epi64(sptr.add($byte_off).cast::<__m128i>());
                    let words = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b64), $shuf);
                    let u6 = _mm256_and_si256(_mm256_srlv_epi32(words, shifts), mask_3f);
                    _mm256_storeu_ps(
                        dptr.add($dst_off),
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(u6), vscale, vbias),
                    );
                }};
            }

            unpack_8_q6!(2, shuf012, 0);
            unpack_8_q6!(8, shuf012, 8);
            unpack_8_q6!(14, shuf012, 16);
            unpack_8_q6!(18, shuf_last, 24);
        }
    }
}

/// L1d-resident Q6_0 fused unpack + `3×4` register-blocked AVX2+FMA GEMM.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(in crate::gemm) unsafe fn sgemm_nt_q6_cols_avx2(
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
    assert!(col_end <= ldc && k > 0 && k.is_multiple_of(Q6_BLOCK_ELEMS));
    let row_bytes = (k / Q6_BLOCK_ELEMS) * Q6_BLOCK_BYTES;
    assert!(a.len() >= m * k);
    assert_eq!(b_raw.len(), cols * row_bytes);

    let panel_k = k.min(AVX2_K_PANEL);
    let panel_n = cols.min(AVX2_N_PANEL);
    assert!(w_tile.len() >= panel_n * panel_k);

    let mut local_j = 0usize;
    while local_j < cols {
        let nb = (cols - local_j).min(AVX2_N_PANEL);
        let mut k_off = 0usize;
        while k_off < k {
            let kt = (k - k_off).min(AVX2_K_PANEL);
            let b_off = (k_off / Q6_BLOCK_ELEMS) * Q6_BLOCK_BYTES;
            let b_len = (kt / Q6_BLOCK_ELEMS) * Q6_BLOCK_BYTES;
            for r in 0..nb {
                let row_byte_start = (local_j + r) * row_bytes + b_off;
                let raw_slice = &b_raw[row_byte_start..row_byte_start + b_len];
                let dst_slice = &mut w_tile[r * kt..(r + 1) * kt];
                // SAFETY: `avx2` + `fma` active; bounds verified above.
                unsafe {
                    unpack_q6_0_to_f32_avx2(raw_slice, dst_slice, 1, kt);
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

/// 8-wide AVX2+FMA SwiGLU activation (`gate[j] = (gate[j] * up[j]) / (1 + exp(-gate[j]))`).
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemm) unsafe fn swiglu_inplace_avx2(gate: &mut [f32], up: &[f32]) {
    let n = gate.len();
    assert_eq!(n, up.len());
    let mut j = 0usize;
    {
        let g_ptr = gate.as_mut_ptr();
        let u_ptr = up.as_ptr();
        // SAFETY: `avx2` + `fma` verified by caller; `j + 8 <= n` on all SIMD loads/stores.
        unsafe {
            let v_neg_zero = _mm256_set1_ps(-0.0);
            let v_min_x = _mm256_set1_ps(-87.0);
            let v_max_x = _mm256_set1_ps(87.0);
            let v_log2e = _mm256_set1_ps(core::f32::consts::LOG2_E);
            let v_ln2_hi = _mm256_set1_ps(0.693_145_75);
            let v_ln2_lo = _mm256_set1_ps(1.428_606_8e-6);
            let v_c5 = _mm256_set1_ps(0.008_333_334);
            let v_c4 = _mm256_set1_ps(0.041_666_668);
            let v_c3 = _mm256_set1_ps(0.166_666_67);
            let v_c2 = _mm256_set1_ps(0.5);
            let v_one = _mm256_set1_ps(1.0);
            let v_bias = _mm256_set1_epi32(127);

            while j + 8 <= n {
                let vg = _mm256_loadu_ps(g_ptr.add(j));
                let vu = _mm256_loadu_ps(u_ptr.add(j));
                let neg_g = _mm256_xor_ps(vg, v_neg_zero);
                let xc = _mm256_min_ps(v_max_x, _mm256_max_ps(v_min_x, neg_g));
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
                let exp_val = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
                let out = _mm256_div_ps(_mm256_mul_ps(vg, vu), _mm256_add_ps(v_one, exp_val));
                _mm256_storeu_ps(g_ptr.add(j), out);
                j += 8;
            }
        }
    }
    while j < n {
        let e = crate::gemm::vec_math::fast_exp_clamped(-gate[j]);
        gate[j] = (gate[j] * up[j]) / (1.0 + e);
        j += 1;
    }
}

#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemm) unsafe fn sgemm_nt_q6_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_raw: &[u8],
    w_tile: &mut [f32],
    c: &mut [f32],
) {
    assert!(c.len() >= m * n);
    // SAFETY: `c` holds at least `m * n` elements.
    unsafe {
        sgemm_nt_q6_cols_avx2(m, 0, n, n, k, a, b_raw, w_tile, c.as_mut_ptr());
    }
}
