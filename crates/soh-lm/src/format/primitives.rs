//! Little-endian scalar readers, `.sohlm` FNV-1a/SplitMix64 checksum, and IEEE-754 F16/F32 conversions.

#[inline]
pub(crate) fn u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
    let raw = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes(raw.try_into().ok()?))
}

#[inline]
pub(crate) fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let raw = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes(raw.try_into().ok()?))
}

#[inline]
pub(crate) fn f32_at(bytes: &[u8], offset: usize) -> Option<f32> {
    let raw = bytes.get(offset..offset.checked_add(4)?)?;
    Some(f32::from_le_bytes(raw.try_into().ok()?))
}

#[inline]
pub(crate) fn u64_at(bytes: &[u8], offset: usize) -> Option<u64> {
    let raw = bytes.get(offset..offset.checked_add(8)?)?;
    Some(u64::from_le_bytes(raw.try_into().ok()?))
}

/// Deterministic 64-bit integrity checksum over `bytes` (matches
/// `soh_core::dict::format::checksum`: 8 bytes per step, little-endian).
pub fn checksum(bytes: &[u8]) -> u64 {
    const MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut state = (bytes.len() as u64) ^ MULTIPLIER;
    let mut mix = |word: u64| {
        state = (state ^ word).wrapping_mul(MULTIPLIER);
        state ^= state >> 29;
    };
    let (words, rest) = bytes.as_chunks::<8>();
    for word in words {
        mix(u64::from_le_bytes(*word));
    }
    if !rest.is_empty() {
        let mut word = [0u8; 8];
        for (to, from) in word.iter_mut().zip(rest) {
            *to = *from;
        }
        mix(u64::from_le_bytes(word));
    }
    state
}

/// Converts an IEEE-754 binary16 bit pattern to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize mantissa
            let shift = mant.leading_zeros() - 21; // mant has 10 bits -> leading_zeros in 22..=31
            let norm_mant = (mant << shift) & 0x03FF;
            let norm_exp = 127 - 14 - shift;
            sign | (norm_exp << 23) | (norm_mant << 13)
        }
    } else if exp == 31 {
        // Inf or NaN
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Converts an `f32` to IEEE-754 binary16 (round-to-nearest-even).
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
        }
        return sign | 0x7C00;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // overflow -> inf
    }
    if unbiased < -24 {
        return sign; // underflow -> signed zero
    }
    if unbiased < -14 {
        // Subnormal f16
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_lsb = 1u32 << (shift - 1);
        let remainder = full_mant & ((1u32 << shift) - 1);
        let mut sub = full_mant >> shift;
        if remainder > half_lsb || (remainder == half_lsb && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let biased = (unbiased + 15) as u32;
    let round_bit = 1u32 << 12;
    let rem = mant & 0x1FFF;
    let mut h_mant = mant >> 13;
    if rem > round_bit || (rem == round_bit && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            let next_exp = biased + 1;
            if next_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((biased as u16) << 10) | (h_mant as u16)
}
