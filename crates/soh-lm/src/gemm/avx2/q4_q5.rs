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

/// AVX2+FMA vectorized Q4_0 block-32 unpacker (`18` bytes -> `32` `f32`s).
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemm) unsafe fn unpack_q4_0_to_f32_avx2(
    src: &[u8],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
    assert!(cols > 0 && cols.is_multiple_of(Q4_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q4_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q4_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    let (src_blocks, _) = src.as_chunks::<Q4_BLOCK_BYTES>();
    let (dst_blocks, _) = dst.as_chunks_mut::<Q4_BLOCK_ELEMS>();

    // SAFETY: `avx2` + `fma` verified by caller; every block is fixed-size
    // `[u8; 18]` -> `[f32; 32]`.
    unsafe {
        let mask_0f = _mm_set1_epi8(0x0F);
        let eight = _mm_set1_epi8(8);
        for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
            let scale = crate::gemm::unpack::fast_f16_scale_to_f32(u16::from_le_bytes([
                blk_src[0], blk_src[1],
            ]));
            let vscale = _mm256_set1_ps(scale);
            let raw = _mm_loadu_si128(blk_src.as_ptr().add(2).cast::<__m128i>());
            let lo_s8 = _mm_sub_epi8(_mm_and_si128(raw, mask_0f), eight);
            let hi_s8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f), eight);

            let dptr = blk_dst.as_mut_ptr();
            _mm256_storeu_ps(
                dptr,
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_s8)), vscale),
            );
            _mm256_storeu_ps(
                dptr.add(8),
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_s8))),
                    vscale,
                ),
            );
            _mm256_storeu_ps(
                dptr.add(16),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_s8)), vscale),
            );
            _mm256_storeu_ps(
                dptr.add(24),
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_s8))),
                    vscale,
                ),
            );
        }
    }
}

/// AVX2+FMA vectorized Q5_0 block-32 unpacker (`22` bytes -> `32` `f32`s).
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemm) unsafe fn unpack_q5_0_to_f32_avx2(
    src: &[u8],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
    assert!(cols > 0 && cols.is_multiple_of(Q5_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q5_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q5_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    let (src_blocks, _) = src.as_chunks::<Q5_BLOCK_BYTES>();
    let (dst_blocks, _) = dst.as_chunks_mut::<Q5_BLOCK_ELEMS>();

    // SAFETY: `avx2` + `fma` verified by caller; every block is fixed-size
    // `[u8; 22]` -> `[f32; 32]`.
    unsafe {
        let mask_0f = _mm_set1_epi8(0x0F);
        let bit4 = _mm_set1_epi8(0x10);
        let sixteen = _mm_set1_epi8(16);
        let bit_mask = _mm_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
        );
        for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
            let scale = crate::gemm::unpack::fast_f16_scale_to_f32(u16::from_le_bytes([
                blk_src[0], blk_src[1],
            ]));
            let vscale = _mm256_set1_ps(scale);
            let qh_lo = _mm_set_epi64x(
                0x0101_0101_0101_0101u64.wrapping_mul(u64::from(blk_src[3])) as i64,
                0x0101_0101_0101_0101u64.wrapping_mul(u64::from(blk_src[2])) as i64,
            );
            let qh_hi = _mm_set_epi64x(
                0x0101_0101_0101_0101u64.wrapping_mul(u64::from(blk_src[5])) as i64,
                0x0101_0101_0101_0101u64.wrapping_mul(u64::from(blk_src[4])) as i64,
            );
            let hi_lo = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_and_si128(qh_lo, bit_mask), bit_mask),
                bit4,
            );
            let hi_hi = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_and_si128(qh_hi, bit_mask), bit_mask),
                bit4,
            );

            let raw = _mm_loadu_si128(blk_src.as_ptr().add(6).cast::<__m128i>());
            let lo_s8 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw, mask_0f), hi_lo), sixteen);
            let hi_s8 = _mm_sub_epi8(
                _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f), hi_hi),
                sixteen,
            );

            let dptr = blk_dst.as_mut_ptr();
            _mm256_storeu_ps(
                dptr,
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_s8)), vscale),
            );
            _mm256_storeu_ps(
                dptr.add(8),
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_s8))),
                    vscale,
                ),
            );
            _mm256_storeu_ps(
                dptr.add(16),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_s8)), vscale),
            );
            _mm256_storeu_ps(
                dptr.add(24),
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_s8))),
                    vscale,
                ),
            );
        }
    }
}

/// L1d-resident Q4_0 fused unpack + `3×4` register-blocked AVX2+FMA GEMM.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(in crate::gemm) unsafe fn sgemm_nt_q4_cols_avx2(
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
    assert!(col_end <= ldc && k > 0 && k.is_multiple_of(Q4_BLOCK_ELEMS));
    let row_bytes = (k / Q4_BLOCK_ELEMS) * Q4_BLOCK_BYTES;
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
            let b_off = (k_off / Q4_BLOCK_ELEMS) * Q4_BLOCK_BYTES;
            let b_len = (kt / Q4_BLOCK_ELEMS) * Q4_BLOCK_BYTES;
            for r in 0..nb {
                let row_byte_start = (local_j + r) * row_bytes + b_off;
                let raw_slice = &b_raw[row_byte_start..row_byte_start + b_len];
                let dst_slice = &mut w_tile[r * kt..(r + 1) * kt];
                // SAFETY: `avx2` + `fma` active; bounds verified above.
                unsafe {
                    unpack_q4_0_to_f32_avx2(raw_slice, dst_slice, 1, kt);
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

#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemm) unsafe fn sgemm_nt_q4_avx2(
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
        sgemm_nt_q4_cols_avx2(m, 0, n, n, k, a, b_raw, w_tile, c.as_mut_ptr());
    }
}

/// L1d-resident Q5_0 fused unpack + `3×4` register-blocked AVX2+FMA GEMM.
#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(in crate::gemm) unsafe fn sgemm_nt_q5_cols_avx2(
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
    assert!(col_end <= ldc && k > 0 && k.is_multiple_of(Q5_BLOCK_ELEMS));
    let row_bytes = (k / Q5_BLOCK_ELEMS) * Q5_BLOCK_BYTES;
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
            let b_off = (k_off / Q5_BLOCK_ELEMS) * Q5_BLOCK_BYTES;
            let b_len = (kt / Q5_BLOCK_ELEMS) * Q5_BLOCK_BYTES;
            for r in 0..nb {
                let row_byte_start = (local_j + r) * row_bytes + b_off;
                let raw_slice = &b_raw[row_byte_start..row_byte_start + b_len];
                let dst_slice = &mut w_tile[r * kt..(r + 1) * kt];
                // SAFETY: `avx2` + `fma` active; bounds verified above.
                unsafe {
                    unpack_q5_0_to_f32_avx2(raw_slice, dst_slice, 1, kt);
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

#[cfg(not(feature = "cblas"))]
#[target_feature(enable = "avx2,fma")]
pub(in crate::gemm) unsafe fn sgemm_nt_q5_avx2(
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
        sgemm_nt_q5_cols_avx2(m, 0, n, n, k, a, b_raw, w_tile, c.as_mut_ptr());
    }
}
