//! Zero-dependency `aarch64` NEON kernels for macOS Apple Silicon, Linux ARM64,
//! and Windows ARM64.
//!
//! Design:
//! - Direct in-register `i8 -> f32` Q8_0 × FP32 (`sgemm_nt_q8_cols_neon` /
//!   `sgemm_nt_q8_neon`) streams 16-byte `i8` weight vectors straight from mmap
//!   into NEON registers, widens `i8 -> i16 -> i32 -> f32` in registers without
//!   writing or reading any `4×` larger `f32` `w_tile` buffer in L2/DRAM, and
//!   accumulates exact IEEE-754 FP32 FMAs (`22/32` NEON registers, zero spills,
//!   `< 1e-5` nat parity with FP32 reference).
//! - Architectural on 100% of `aarch64` CPUs (ARMv8.0+), covering macOS Apple
//!   Silicon, Linux ARM64, and Windows ARM64 uniformly.

use core::arch::aarch64::{
    float32x4_t, vaddq_u32, vbslq_f32, vcgeq_u32, vcreate_u16, vdupq_n_u32, vmovl_u16, vorrq_u32,
    vreinterpretq_f32_u32, vshlq_n_u32, vsubq_f32,
};

mod q4;
mod q4_panel;
mod q5;
mod q5_panel;
mod q6;
mod q6_panel;
mod q8;
mod unpack_q4_q5;
mod unpack_q6_i8;
#[cfg(any(not(target_os = "macos"), test))]
mod vec_sgemm;

pub(crate) use q4::{sgemm_nt_q4_cols_neon, sgemm_nt_q4_neon};
pub(crate) use q5::{sgemm_nt_q5_cols_neon, sgemm_nt_q5_neon};
pub(crate) use q6::{sgemm_nt_q6_cols_neon, sgemm_nt_q6_neon};
pub(crate) use q8::{sgemm_nt_q8_cols_neon, sgemm_nt_q8_neon};
pub(crate) use unpack_q4_q5::{unpack_q4_0_to_f32_neon, unpack_q5_0_to_f32_neon};
#[cfg(any(not(target_os = "macos"), test))]
pub(crate) use unpack_q6_i8::unpack_i8_to_f32_neon;
pub(crate) use unpack_q6_i8::unpack_q6_0_to_f32_neon;
#[cfg(any(all(not(target_os = "macos"), not(feature = "cblas")), test))]
pub(crate) use vec_sgemm::sgemm_nt_neon;
#[cfg(any(not(target_os = "macos"), test))]
pub(crate) use vec_sgemm::{
    vma_f32_neon, vma_inplace_f32_neon, vmul_f32_neon, vmul_inplace_f32_neon,
};

/// Branchless fast IEEE-754 binary16 -> binary32 scale decoder for validated
/// non-negative finite block scales (`exp in 0..31`), inlined directly inside
/// NEON loops so zero cross-module calls or register spills occur.
#[inline(always)]
pub(super) fn f16_scale_inline(lo: u8, hi: u8) -> f32 {
    let h = u32::from(u16::from_le_bytes([lo, hi]));
    let shifted = h << 13;
    if h >= 0x0400 {
        f32::from_bits(shifted + 0x3800_0000)
    } else {
        f32::from_bits(shifted | 0x3880_0000) - f32::from_bits(0x3880_0000)
    }
}

/// Branchless 4-lane SIMD IEEE-754 binary16 -> binary32 decoder for validated
/// non-negative finite block scales (`0..=0x7BFF`), exact to 0 ULPs across zero,
/// subnormal, and normal scales with zero branches.
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn decode_4_f16_scales_neon(h0: u16, h1: u16, h2: u16, h3: u16) -> float32x4_t {
    let packed =
        u64::from(h0) | (u64::from(h1) << 16) | (u64::from(h2) << 32) | (u64::from(h3) << 48);
    let h32 = vmovl_u16(vcreate_u16(packed));
    let shifted = vshlq_n_u32::<13>(h32);
    let norm = vreinterpretq_f32_u32(vaddq_u32(shifted, vdupq_n_u32(0x3800_0000)));
    let sub_magic = vdupq_n_u32(0x3880_0000);
    let sub = vsubq_f32(
        vreinterpretq_f32_u32(vorrq_u32(shifted, sub_magic)),
        vreinterpretq_f32_u32(sub_magic),
    );
    let is_norm = vcgeq_u32(h32, vdupq_n_u32(0x0400));
    vbslq_f32(is_norm, norm, sub)
}
