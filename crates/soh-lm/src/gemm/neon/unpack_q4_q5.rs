//! ARM64 NEON vectorized `Q4_0` and `Q5_0` block-32 weight unpackers.

use core::arch::aarch64::{
    vandq_u8, vcombine_u8, vcvtq_f32_s32, vdup_n_u8, vdupq_n_f32, vdupq_n_s8, vdupq_n_u8,
    vget_high_s16, vget_high_s8, vget_low_s16, vget_low_s8, vld1q_u8, vmovl_s16, vmovl_s8,
    vmulq_f32, vmulq_laneq_f32, vorrq_u8, vreinterpretq_s8_u8, vshrq_n_u8, vst1q_f32, vsubq_s8,
    vtstq_u8,
};

use super::{decode_4_f16_scales_neon, f16_scale_inline};
use crate::format::{Q4_BLOCK_BYTES, Q4_BLOCK_ELEMS, Q5_BLOCK_BYTES, Q5_BLOCK_ELEMS};

/// ARM64 NEON vectorized Q4_0 block-32 unpacker (`18` bytes -> `32` `f32`s),
/// unrolled 4 blocks (`128` `f32`s) per iteration with SIMD `f16` scale decoding.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_q4_0_to_f32_neon(
    src: &[u8],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
    assert!(cols > 0 && cols.is_multiple_of(Q4_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q4_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q4_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    // SAFETY: NEON is architectural on `aarch64`; `src` has `total_blocks * 18`
    // bytes and `dst` has `total_blocks * 32` `f32`s.
    unsafe {
        let mask_0f = vdupq_n_u8(0x0F);
        let eight_s8 = vdupq_n_s8(8);
        let mut sptr = src.as_ptr();
        let mut dptr = dst.as_mut_ptr();
        let mut blk = 0usize;

        macro_rules! unpack_one_q4_lane {
            ($sp:expr, $dp:expr, $scales:expr, $lane:tt) => {{
                let raw = vld1q_u8(($sp).add(2));
                let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight_s8);
                let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight_s8);
                let lo0 = vmovl_s8(vget_low_s8(lo_s8));
                let lo1 = vmovl_s8(vget_high_s8(lo_s8));
                let hi0 = vmovl_s8(vget_low_s8(hi_s8));
                let hi1 = vmovl_s8(vget_high_s8(hi_s8));
                vst1q_f32(
                    $dp,
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(4),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(8),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(12),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(16),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(20),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(24),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(28),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), $scales),
                );
            }};
        }

        while blk + 4 <= total_blocks {
            let h0 = u16::from_le_bytes([*sptr, *sptr.add(1)]);
            let h1 = u16::from_le_bytes([*sptr.add(18), *sptr.add(19)]);
            let h2 = u16::from_le_bytes([*sptr.add(36), *sptr.add(37)]);
            let h3 = u16::from_le_bytes([*sptr.add(54), *sptr.add(55)]);
            let scales = decode_4_f16_scales_neon(h0, h1, h2, h3);

            unpack_one_q4_lane!(sptr, dptr, scales, 0);
            unpack_one_q4_lane!(sptr.add(18), dptr.add(32), scales, 1);
            unpack_one_q4_lane!(sptr.add(36), dptr.add(64), scales, 2);
            unpack_one_q4_lane!(sptr.add(54), dptr.add(96), scales, 3);

            sptr = sptr.add(4 * Q4_BLOCK_BYTES);
            dptr = dptr.add(4 * Q4_BLOCK_ELEMS);
            blk += 4;
        }

        while blk < total_blocks {
            let scale = f16_scale_inline(*sptr, *sptr.add(1));
            let vscale = vdupq_n_f32(scale);
            let raw = vld1q_u8(sptr.add(2));
            let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight_s8);
            let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight_s8);

            let lo0 = vmovl_s8(vget_low_s8(lo_s8));
            let lo1 = vmovl_s8(vget_high_s8(lo_s8));
            let hi0 = vmovl_s8(vget_low_s8(hi_s8));
            let hi1 = vmovl_s8(vget_high_s8(hi_s8));

            vst1q_f32(
                dptr,
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vscale),
            );
            vst1q_f32(
                dptr.add(4),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vscale),
            );
            vst1q_f32(
                dptr.add(8),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vscale),
            );
            vst1q_f32(
                dptr.add(12),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vscale),
            );
            vst1q_f32(
                dptr.add(16),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vscale),
            );
            vst1q_f32(
                dptr.add(20),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vscale),
            );
            vst1q_f32(
                dptr.add(24),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vscale),
            );
            vst1q_f32(
                dptr.add(28),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vscale),
            );
            sptr = sptr.add(Q4_BLOCK_BYTES);
            dptr = dptr.add(Q4_BLOCK_ELEMS);
            blk += 1;
        }
    }
}

/// ARM64 NEON vectorized Q5_0 block-32 unpacker (`22` bytes -> `32` `f32`s),
/// unrolled 4 blocks (`128` `f32`s) per iteration with SIMD `f16` scale decoding.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_q5_0_to_f32_neon(
    src: &[u8],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
    assert!(cols > 0 && cols.is_multiple_of(Q5_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q5_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q5_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    // SAFETY: NEON is architectural on `aarch64`; `src` has `total_blocks * 22`
    // bytes and `dst` has `total_blocks * 32` `f32`s.
    unsafe {
        let mask_0f = vdupq_n_u8(0x0F);
        let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
        let bit4_val = vdupq_n_u8(0x10);
        let sixteen_s8 = vdupq_n_s8(16);
        let mut sptr = src.as_ptr();
        let mut dptr = dst.as_mut_ptr();
        let mut blk = 0usize;

        macro_rules! unpack_one_q5_lane {
            ($sp:expr, $dp:expr, $scales:expr, $lane:tt) => {{
                let qh_lo = vcombine_u8(vdup_n_u8(*($sp).add(2)), vdup_n_u8(*($sp).add(3)));
                let qh_hi = vcombine_u8(vdup_n_u8(*($sp).add(4)), vdup_n_u8(*($sp).add(5)));
                let hi_bits_lo = vandq_u8(vtstq_u8(qh_lo, bit_mask), bit4_val);
                let hi_bits_hi = vandq_u8(vtstq_u8(qh_hi, bit_mask), bit4_val);

                let raw = vld1q_u8(($sp).add(6));
                let lo_u8 = vorrq_u8(vandq_u8(raw, mask_0f), hi_bits_lo);
                let hi_u8 = vorrq_u8(vshrq_n_u8::<4>(raw), hi_bits_hi);
                let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(lo_u8), sixteen_s8);
                let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(hi_u8), sixteen_s8);

                let lo0 = vmovl_s8(vget_low_s8(lo_s8));
                let lo1 = vmovl_s8(vget_high_s8(lo_s8));
                let hi0 = vmovl_s8(vget_low_s8(hi_s8));
                let hi1 = vmovl_s8(vget_high_s8(hi_s8));

                vst1q_f32(
                    $dp,
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(4),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(8),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(12),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(16),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(20),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), $scales),
                );
                vst1q_f32(
                    ($dp).add(24),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), $scales),
                );
                vst1q_f32(
                    ($dp).add(28),
                    vmulq_laneq_f32::<$lane>(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), $scales),
                );
            }};
        }

        while blk + 4 <= total_blocks {
            let h0 = u16::from_le_bytes([*sptr, *sptr.add(1)]);
            let h1 = u16::from_le_bytes([*sptr.add(22), *sptr.add(23)]);
            let h2 = u16::from_le_bytes([*sptr.add(44), *sptr.add(45)]);
            let h3 = u16::from_le_bytes([*sptr.add(66), *sptr.add(67)]);
            let scales = decode_4_f16_scales_neon(h0, h1, h2, h3);

            unpack_one_q5_lane!(sptr, dptr, scales, 0);
            unpack_one_q5_lane!(sptr.add(22), dptr.add(32), scales, 1);
            unpack_one_q5_lane!(sptr.add(44), dptr.add(64), scales, 2);
            unpack_one_q5_lane!(sptr.add(66), dptr.add(96), scales, 3);

            sptr = sptr.add(4 * Q5_BLOCK_BYTES);
            dptr = dptr.add(4 * Q5_BLOCK_ELEMS);
            blk += 4;
        }

        while blk < total_blocks {
            let scale = f16_scale_inline(*sptr, *sptr.add(1));
            let vscale = vdupq_n_f32(scale);
            let qh_lo = vcombine_u8(vdup_n_u8(*sptr.add(2)), vdup_n_u8(*sptr.add(3)));
            let qh_hi = vcombine_u8(vdup_n_u8(*sptr.add(4)), vdup_n_u8(*sptr.add(5)));
            let hi_bits_lo = vandq_u8(vtstq_u8(qh_lo, bit_mask), bit4_val);
            let hi_bits_hi = vandq_u8(vtstq_u8(qh_hi, bit_mask), bit4_val);

            let raw = vld1q_u8(sptr.add(6));
            let lo_u8 = vorrq_u8(vandq_u8(raw, mask_0f), hi_bits_lo);
            let hi_u8 = vorrq_u8(vshrq_n_u8::<4>(raw), hi_bits_hi);
            let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(lo_u8), sixteen_s8);
            let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(hi_u8), sixteen_s8);

            let lo0 = vmovl_s8(vget_low_s8(lo_s8));
            let lo1 = vmovl_s8(vget_high_s8(lo_s8));
            let hi0 = vmovl_s8(vget_low_s8(hi_s8));
            let hi1 = vmovl_s8(vget_high_s8(hi_s8));

            vst1q_f32(
                dptr,
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vscale),
            );
            vst1q_f32(
                dptr.add(4),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vscale),
            );
            vst1q_f32(
                dptr.add(8),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vscale),
            );
            vst1q_f32(
                dptr.add(12),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vscale),
            );
            vst1q_f32(
                dptr.add(16),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vscale),
            );
            vst1q_f32(
                dptr.add(20),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vscale),
            );
            vst1q_f32(
                dptr.add(24),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vscale),
            );
            vst1q_f32(
                dptr.add(28),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vscale),
            );
            sptr = sptr.add(Q5_BLOCK_BYTES);
            dptr = dptr.add(Q5_BLOCK_ELEMS);
            blk += 1;
        }
    }
}
