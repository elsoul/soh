//! Quantized weight row/block unpackers (`i8`, `Q6_0`, `Q4_0`, `Q5_0`) across SIMD and scalar backends.

use super::*;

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
pub(in crate::gemm) fn fast_f16_scale_to_f32(bits: u16) -> f32 {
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
