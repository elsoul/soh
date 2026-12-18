//! Elementwise vector multiply/FMA, fast clamped `exp`, and SwiGLU activation kernels.

use super::*;

/// Computes `dst[j] = a[j] * b[j]` for all `j` in `0..dst.len()`.
#[cfg(any(not(target_os = "macos"), test))]
#[inline]
pub(super) fn vmul_f32_fallback(a: &[f32], b: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    for j in 0..n {
        dst[j] = a[j] * b[j];
    }
}

#[cfg(target_os = "macos")]
#[inline]
pub(super) fn vmul_f32(a: &[f32], b: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    if n == 0 {
        return;
    }
    // SAFETY: `a`, `b`, and `dst` all have length `n`, with unit stride and
    // non-aliasing `dst`.
    unsafe {
        vDSP_vmul(a.as_ptr(), 1, b.as_ptr(), 1, dst.as_mut_ptr(), 1, n);
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(super) fn vmul_f32(a: &[f32], b: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection just verified both `avx2`
            // and `fma` on this `x86_64` CPU.
            unsafe {
                avx2::vmul_f32_avx2(a, b, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::vmul_f32_neon(a, b, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    vmul_f32_fallback(a, b, dst);
}

/// Computes `dst[j] *= scales[j]` in-place for all `j` in `0..dst.len()`.
#[cfg(target_os = "macos")]
#[inline]
pub(super) fn vmul_inplace_f32(dst: &mut [f32], scales: &[f32]) {
    let n = dst.len();
    assert_eq!(scales.len(), n);
    if n == 0 {
        return;
    }
    // SAFETY: `dst` and `scales` have equal length `n`, and `vDSP_vmul`
    // supports in-place output (`C == A`) via a single mutable pointer.
    let ptr = dst.as_mut_ptr();
    unsafe {
        vDSP_vmul(ptr, 1, scales.as_ptr(), 1, ptr, 1, n);
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(super) fn vmul_inplace_f32(dst: &mut [f32], scales: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection verified `avx2` + `fma`.
            unsafe {
                avx2::vmul_inplace_f32_avx2(dst, scales);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::vmul_inplace_f32_neon(dst, scales);
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let n = dst.len();
        assert_eq!(scales.len(), n);
        for j in 0..n {
            dst[j] *= scales[j];
        }
    }
}

/// Computes `dst[j] = dst[j] * scales[j] + biases[j]` in-place for all `j`.
#[cfg(target_os = "macos")]
#[inline]
pub(super) fn vma_inplace_f32(dst: &mut [f32], scales: &[f32], biases: &[f32]) {
    let n = dst.len();
    assert_eq!(scales.len(), n);
    assert_eq!(biases.len(), n);
    if n == 0 {
        return;
    }
    // SAFETY: `dst`, `scales`, and `biases` all have length `n`, and `vDSP_vma`
    // supports in-place output (`D == A`) via a single mutable pointer.
    let ptr = dst.as_mut_ptr();
    unsafe {
        vDSP_vma(ptr, 1, scales.as_ptr(), 1, biases.as_ptr(), 1, ptr, 1, n);
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(super) fn vma_inplace_f32(dst: &mut [f32], scales: &[f32], biases: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection verified `avx2` + `fma`.
            unsafe {
                avx2::vma_inplace_f32_avx2(dst, scales, biases);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::vma_inplace_f32_neon(dst, scales, biases);
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let n = dst.len();
        assert_eq!(scales.len(), n);
        assert_eq!(biases.len(), n);
        for j in 0..n {
            dst[j] = dst[j].mul_add(scales[j], biases[j]);
        }
    }
}

/// Computes `dst[j] = a[j] * b[j] + c[j]` for all `j` in `0..dst.len()`.
#[cfg(any(not(target_os = "macos"), test))]
#[inline]
pub(super) fn vma_f32_fallback(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    for j in 0..n {
        dst[j] = a[j] * b[j] + c[j];
    }
}

#[cfg(target_os = "macos")]
#[inline]
pub(super) fn vma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    assert_eq!(c.len(), n);
    if n == 0 {
        return;
    }
    // SAFETY: `a`, `b`, `c`, and `dst` all have length `n`, with unit stride
    // and non-aliasing `dst`.
    unsafe {
        vDSP_vma(
            a.as_ptr(),
            1,
            b.as_ptr(),
            1,
            c.as_ptr(),
            1,
            dst.as_mut_ptr(),
            1,
            n,
        );
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(super) fn vma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPU feature detection just verified both `avx2`
            // and `fma` on this `x86_64` CPU.
            unsafe {
                avx2::vma_f32_avx2(a, b, c, dst);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is architectural on `aarch64`.
        unsafe {
            neon::vma_f32_neon(a, b, c, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    vma_f32_fallback(a, b, c, dst);
}

/// Fast, auto-vectorizable `exp(x)` for arbitrary `x` clamped to `[-87.0, 87.0]`
/// so `exp(x)` never overflows `f32::MAX` (relative error `< 4e-6` inside range).
#[cfg(not(target_os = "macos"))]
#[inline(always)]
pub(crate) fn fast_exp_clamped(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let xc = x.clamp(-87.0, 87.0);
    let kf = (xc * core::f32::consts::LOG2_E).round();
    let r = (xc - kf * LN2_HI) - kf * LN2_LO;
    let p =
        1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let ki = kf as i32;
    let pow2 = f32::from_bits(((ki + 127) as u32) << 23);
    p * pow2
}

/// Pure-Rust branchless SwiGLU (`gate[i] = (gate[i] * up[i]) / (1 + exp(-gate[i]))`).
#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn swiglu_inplace_fallback(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    let (g_chunks, g_rem) = gate.as_chunks_mut::<4>();
    let (u_chunks, u_rem) = up.as_chunks::<4>();
    for (gc, uc) in g_chunks.iter_mut().zip(u_chunks.iter()) {
        let e0 = fast_exp_clamped(-gc[0]);
        let e1 = fast_exp_clamped(-gc[1]);
        let e2 = fast_exp_clamped(-gc[2]);
        let e3 = fast_exp_clamped(-gc[3]);
        gc[0] = (gc[0] * uc[0]) / (1.0 + e0);
        gc[1] = (gc[1] * uc[1]) / (1.0 + e1);
        gc[2] = (gc[2] * uc[2]) / (1.0 + e2);
        gc[3] = (gc[3] * uc[3]) / (1.0 + e3);
    }
    for (g, &u) in g_rem.iter_mut().zip(u_rem.iter()) {
        let e = fast_exp_clamped(-*g);
        *g = (*g * u) / (1.0 + e);
    }
}

/// Vectorized in-place SwiGLU activation (`gate = silu(gate) * up`).
///
/// Uses `Accelerate` `vvexpf` over L1-resident stack chunks on macOS and
/// branchless 4-way unrolled `fast_exp_clamped` on non-macOS targets.
#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn swiglu_inplace_fast(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    const CHUNK: usize = 512;
    let mut tmp = [0.0f32; CHUNK];
    let mut offset = 0usize;
    while offset < gate.len() {
        let n = (gate.len() - offset).min(CHUNK);
        let g_slice = &mut gate[offset..offset + n];
        let u_slice = &up[offset..offset + n];
        for j in 0..n {
            tmp[j] = (-g_slice[j]).clamp(-87.0, 87.0);
        }
        let n_i32 = n as i32;
        let ptr = tmp.as_mut_ptr();
        // SAFETY: `tmp` has `CHUNK >= n` contiguous `f32` elements and `vvexpf`
        // supports in-place operation (`y == x`) via a single mutable pointer.
        unsafe {
            vvexpf(ptr, ptr, &n_i32);
        }
        for j in 0..n {
            g_slice[j] = (g_slice[j] * u_slice[j]) / (1.0 + tmp[j]);
        }
        offset += n;
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
pub(crate) fn swiglu_inplace_fast(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check verified `avx2` + `fma`.
            unsafe {
                avx2::swiglu_inplace_avx2(gate, up);
            }
            return;
        }
    }
    swiglu_inplace_fallback(gate, up);
}

/// Fast, auto-vectorizable `exp(x)` for `x <= 0.0` (relative error `< 4e-6`).
/// Clamps at `-88.0` where `exp(x)` underflows to zero in `f32`.
#[inline(always)]
pub(crate) fn fast_exp_neg(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let xc = x.max(-88.0);
    let kf = (xc * core::f32::consts::LOG2_E).round();
    let r = (xc - kf * LN2_HI) - kf * LN2_LO;
    let p =
        1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let ki = kf as i32;
    let pow2 = f32::from_bits(((ki + 127) as u32) << 23);
    p * pow2
}
