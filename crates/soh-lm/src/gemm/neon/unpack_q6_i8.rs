//! ARM64 NEON vectorized `Q6_0` block-32 and `i8` weight unpackers.

use core::arch::aarch64::{
    float32x4x4_t, vandq_u32, vcvtq_f32_u32, vdupq_laneq_f32, vdupq_n_f32, vdupq_n_u32, vfmaq_f32,
    vfmaq_laneq_f32, vld1q_u8, vmulq_n_f32, vqtbl1q_u8, vreinterpretq_u32_u8, vshrq_n_u32,
    vst4q_f32,
};
#[cfg(any(not(target_os = "macos"), test))]
use core::arch::aarch64::{
    vcvtq_f32_s32, vget_high_s16, vget_high_s8, vget_low_s16, vget_low_s8, vld1q_s8, vmovl_s16,
    vmovl_s8, vst1q_f32,
};

use super::{decode_4_f16_scales_neon, f16_scale_inline};
use crate::format::{Q6_BLOCK_BYTES, Q6_BLOCK_ELEMS};

/// ARM64 NEON vectorized Q6_0 block-32 unpacker (`26` bytes -> `32` `f32`s),
/// unrolled 4 blocks (`128` `f32`s) per iteration with branchless 4-lane SIMD
/// `f16` scale decoding and zero GPR->FPR transfers inside the loop.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_q6_0_to_f32_neon(
    src: &[u8],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
    assert!(cols > 0 && cols.is_multiple_of(Q6_BLOCK_ELEMS));
    let total_blocks = rows * (cols / Q6_BLOCK_ELEMS);
    assert_eq!(src.len(), total_blocks * Q6_BLOCK_BYTES);
    assert_eq!(dst.len(), rows * cols);

    const IDX_FIRST: [u8; 16] = [0, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF];
    const IDX_SECOND: [u8; 16] = [
        4, 5, 6, 0xFF, 7, 8, 9, 0xFF, 10, 11, 12, 0xFF, 13, 14, 15, 0xFF,
    ];

    // SAFETY: NEON is architectural on `aarch64`; `src` has `total_blocks * 26`
    // bytes (`add(2)` reads `[2..18]`, `add(10)` reads `[10..26]`, both within
    // each 26-byte block) and `dst` has `total_blocks * 32` `f32`s.
    unsafe {
        let idx0 = vld1q_u8(IDX_FIRST.as_ptr());
        let idx1 = vld1q_u8(IDX_SECOND.as_ptr());
        let mask6 = vdupq_n_u32(0x3F);
        let mut sptr = src.as_ptr();
        let mut dptr = dst.as_mut_ptr();
        let mut blk = 0usize;

        macro_rules! unpack_one_q6_lane {
            ($sp:expr, $dp:expr, $scales:expr, $biases:expr, $lane:tt) => {{
                let vbias = vdupq_laneq_f32::<$lane>($biases);
                let w0 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(($sp).add(2)), idx0));
                let f00 =
                    vfmaq_laneq_f32::<$lane>(vbias, vcvtq_f32_u32(vandq_u32(w0, mask6)), $scales);
                let f01 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w0), mask6)),
                    $scales,
                );
                let f02 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w0), mask6)),
                    $scales,
                );
                let f03 =
                    vfmaq_laneq_f32::<$lane>(vbias, vcvtq_f32_u32(vshrq_n_u32::<18>(w0)), $scales);
                vst4q_f32($dp, float32x4x4_t(f00, f01, f02, f03));

                let w1 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(($sp).add(10)), idx1));
                let f10 =
                    vfmaq_laneq_f32::<$lane>(vbias, vcvtq_f32_u32(vandq_u32(w1, mask6)), $scales);
                let f11 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<6>(w1), mask6)),
                    $scales,
                );
                let f12 = vfmaq_laneq_f32::<$lane>(
                    vbias,
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<12>(w1), mask6)),
                    $scales,
                );
                let f13 =
                    vfmaq_laneq_f32::<$lane>(vbias, vcvtq_f32_u32(vshrq_n_u32::<18>(w1)), $scales);
                vst4q_f32(($dp).add(16), float32x4x4_t(f10, f11, f12, f13));
            }};
        }

        while blk + 4 <= total_blocks {
            let h0 = u16::from_le_bytes([*sptr, *sptr.add(1)]);
            let h1 = u16::from_le_bytes([*sptr.add(26), *sptr.add(27)]);
            let h2 = u16::from_le_bytes([*sptr.add(52), *sptr.add(53)]);
            let h3 = u16::from_le_bytes([*sptr.add(78), *sptr.add(79)]);
            let scales = decode_4_f16_scales_neon(h0, h1, h2, h3);
            let biases = vmulq_n_f32(scales, -32.0);

            unpack_one_q6_lane!(sptr, dptr, scales, biases, 0);
            unpack_one_q6_lane!(sptr.add(26), dptr.add(32), scales, biases, 1);
            unpack_one_q6_lane!(sptr.add(52), dptr.add(64), scales, biases, 2);
            unpack_one_q6_lane!(sptr.add(78), dptr.add(96), scales, biases, 3);

            sptr = sptr.add(4 * Q6_BLOCK_BYTES);
            dptr = dptr.add(4 * Q6_BLOCK_ELEMS);
            blk += 4;
        }

        while blk < total_blocks {
            let scale = f16_scale_inline(*sptr, *sptr.add(1));
            let vscale = vdupq_n_f32(scale);
            let vbias = vdupq_n_f32(-32.0 * scale);

            let w0 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(sptr.add(2)), idx0));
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

            let w1 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(sptr.add(10)), idx1));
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

            sptr = sptr.add(Q6_BLOCK_BYTES);
            dptr = dptr.add(Q6_BLOCK_ELEMS);
            blk += 1;
        }
    }
}

#[cfg(any(not(target_os = "macos"), test))]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_i8_to_f32_neon(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    let s_ptr = src.as_ptr().cast::<i8>();
    let d_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == src.len() == dst.len()`.
        unsafe {
            let v8 = vld1q_s8(s_ptr.add(i));
            let lo16 = vmovl_s8(vget_low_s8(v8));
            let hi16 = vmovl_s8(vget_high_s8(v8));
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
            let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
            let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
            vst1q_f32(d_ptr.add(i), f0);
            vst1q_f32(d_ptr.add(i + 4), f1);
            vst1q_f32(d_ptr.add(i + 8), f2);
            vst1q_f32(d_ptr.add(i + 12), f3);
        }
        i += 16;
    }
    while i < n {
        dst[i] = f32::from(src[i] as i8);
        i += 1;
    }
}
