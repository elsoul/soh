//! Zero-dependency runtime-dispatched `x86_64` AVX2+FMA kernels for non-macOS
//! builds. Every function here requires `avx2` + `fma` verified at runtime by
//! its caller and performs explicit slice bounds checks before any raw pointer
//! operation.

mod panel_4row;
mod panel_tail;
mod q4_q5;
mod q6_lse;
mod q8_lse;
mod vec_ops;

#[cfg(not(feature = "cblas"))]
pub(in crate::gemm) use panel_4row::{AVX2_K_PANEL, AVX2_N_PANEL};
#[cfg(not(feature = "cblas"))]
pub(in crate::gemm) use panel_tail::sgemm_nt_avx2;
#[cfg(not(feature = "cblas"))]
pub(in crate::gemm) use q4_q5::{
    sgemm_nt_q4_avx2, sgemm_nt_q4_cols_avx2, sgemm_nt_q5_avx2, sgemm_nt_q5_cols_avx2,
};
pub(in crate::gemm) use q4_q5::{unpack_q4_0_to_f32_avx2, unpack_q5_0_to_f32_avx2};
pub(in crate::gemm) use q6_lse::{
    lm_head_tile_lse_row_unscaled_avx2, swiglu_inplace_avx2, unpack_q6_0_to_f32_avx2,
};
#[cfg(not(feature = "cblas"))]
pub(in crate::gemm) use q6_lse::{sgemm_nt_q6_avx2, sgemm_nt_q6_cols_avx2};
pub(in crate::gemm) use q8_lse::lm_head_tile_lse_row_avx2;
#[cfg(not(feature = "cblas"))]
pub(in crate::gemm) use q8_lse::{sgemm_nt_q8_avx2, sgemm_nt_q8_cols_avx2};
pub(in crate::gemm) use vec_ops::{
    add_inplace_f32_avx2, rms_norm_scale_row_avx2, unpack_i8_to_f32_avx2, vma_f32_avx2,
    vma_inplace_f32_avx2, vmul_f32_avx2, vmul_inplace_f32_avx2,
};
