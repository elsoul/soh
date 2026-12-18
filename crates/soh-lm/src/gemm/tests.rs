#![cfg(test)]

use super::*;

#[test]
fn sgemm_nt_matches_pure_rust_fallback() {
    for &(m, n, k) in &[
        (0, 5, 3),
        (5, 0, 3),
        (5, 3, 0),
        (1, 1, 1),
        (1, 1, 7),
        (1, 1, 8),
        (1, 1, 9),
        (2, 4, 8),
        (3, 5, 17),
        (7, 13, 19),
        (11, 29, 67),
    ] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32 - 3.0) * 0.3).collect();
        let mut c_fast = vec![0.0f32; m * n];
        let mut c_ref = vec![0.0f32; m * n];
        sgemm_nt(m, n, k, &a, &b, &mut c_fast);
        sgemm_nt_fallback(m, n, k, &a, &b, &mut c_ref);
        for (i, (x, y)) in c_fast.iter().zip(c_ref.iter()).enumerate() {
            assert!(
                (x - y).abs() < 1e-4,
                "shape=({m},{n},{k}) idx {i}: fast={x} ref={y}"
            );
        }
    }
}

#[test]
fn sgemm_nt_q8_matches_unpack_plus_fallback() {
    for &(m, n, k) in &[
        (0, 5, 3),
        (5, 0, 3),
        (5, 3, 0),
        (1, 1, 1),
        (1, 4, 8),
        (2, 4, 9),
        (3, 4, 16),
        (4, 7, 17),
        (7, 13, 19),
        (11, 29, 67),
    ] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
        let b_raw: Vec<u8> = (0..n * k)
            .map(|i| (((i * 37 + 13) % 255) as i32 - 127) as i8 as u8)
            .collect();
        let mut b_f32 = vec![0.0f32; n * k];
        unpack_i8_to_f32_fallback(&b_raw, &mut b_f32);
        let mut w_tile = vec![0.0f32; n * k];
        let mut c_fast = vec![0.0f32; m * n];
        let mut c_ref = vec![0.0f32; m * n];
        sgemm_nt_q8(m, n, k, &a, &b_raw, &mut w_tile, &mut c_fast);
        sgemm_nt_fallback(m, n, k, &a, &b_f32, &mut c_ref);
        for (i, (x, y)) in c_fast.iter().zip(c_ref.iter()).enumerate() {
            assert!(
                (x - y).abs() < 1e-3,
                "shape=({m},{n},{k}) idx {i}: fast={x} ref={y}"
            );
        }
    }
}

#[test]
fn unpack_i8_to_f32_is_bit_exact_for_all_256_bytes() {
    for &len in &[0usize, 1, 7, 8, 9, 15, 19, 256] {
        let src: Vec<u8> = (0..len).map(|i| (i & 0xFF) as u8).collect();
        let mut fast = vec![0.0f32; len];
        let mut ref_out = vec![0.0f32; len];
        unpack_i8_to_f32(&src, &mut fast);
        unpack_i8_to_f32_fallback(&src, &mut ref_out);
        assert_eq!(fast, ref_out, "len={len}");
    }
}

#[test]
fn vma_f32_matches_pure_rust_fallback() {
    for &len in &[0usize, 1, 7, 8, 9, 37, 67] {
        let a: Vec<f32> = (0..len).map(|i| (i as f32 - 18.0) * 0.37).collect();
        let b: Vec<f32> = (0..len).map(|i| ((i % 9) as f32 - 4.0) * 0.13).collect();
        let c: Vec<f32> = (0..len).map(|i| (i as f32) * -0.05).collect();
        let mut fast = vec![0.0f32; len];
        let mut ref_out = vec![0.0f32; len];
        vma_f32(&a, &b, &c, &mut fast);
        vma_f32_fallback(&a, &b, &c, &mut ref_out);
        for (i, (x, y)) in fast.iter().zip(ref_out.iter()).enumerate() {
            assert!((x - y).abs() < 1e-5, "len={len} idx {i}: fast={x} ref={y}");
        }
    }
}

#[test]
fn lm_head_tile_lse_matches_pure_rust_fallback_across_multiple_tiles() {
    // Empty tile is a no-op returning true.
    let (mut m0, mut s0) = (f32::NEG_INFINITY, 0.0f32);
    assert!(lm_head_tile_lse_row(&mut [], &[], &mut m0, &mut s0));
    assert_eq!(m0, f32::NEG_INFINITY);
    assert_eq!(s0, 0.0);

    // Multiple tile sizes including len=1 and non-multiples of 8.
    for &(len1, len2) in &[(1usize, 1usize), (7, 13), (29, 67), (64, 64)] {
        let total = len1 + len2;
        let scales: Vec<f32> = (0..total).map(|i| 0.01 + (i % 7) as f32 * 0.002).collect();
        let tile1: Vec<f32> = (0..len1).map(|i| (i as f32 - 30.0) * 1.7).collect();
        let tile2: Vec<f32> = (0..len2).map(|i| (i as f32 - 10.0) * 2.1).collect();

        let (mut m_fast, mut s_fast) = (f32::NEG_INFINITY, 0.0f32);
        let (mut m_ref, mut s_ref) = (f32::NEG_INFINITY, 0.0f32);

        let mut r1a = tile1.clone();
        let mut r1b = tile1;
        assert!(lm_head_tile_lse_row(
            &mut r1a,
            &scales[..len1],
            &mut m_fast,
            &mut s_fast
        ));
        assert!(lm_head_tile_lse_row_fallback(
            &mut r1b,
            &scales[..len1],
            &mut m_ref,
            &mut s_ref
        ));

        let mut r2a = tile2.clone();
        let mut r2b = tile2;
        assert!(lm_head_tile_lse_row(
            &mut r2a,
            &scales[len1..],
            &mut m_fast,
            &mut s_fast
        ));
        assert!(lm_head_tile_lse_row_fallback(
            &mut r2b,
            &scales[len1..],
            &mut m_ref,
            &mut s_ref
        ));

        let lse_fast = f64::from(m_fast) + f64::from(s_fast).ln();
        let lse_ref = f64::from(m_ref) + f64::from(s_ref).ln();
        assert!(
            (lse_fast - lse_ref).abs() < 1e-4,
            "lens=({len1},{len2}) lse_fast={lse_fast} lse_ref={lse_ref}"
        );
    }

    // Non-finite values are rejected cleanly.
    let mut bad_row = vec![1.0, 2.0, f32::INFINITY, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let scales = vec![1.0f32; bad_row.len()];
    let (mut m_bad, mut s_bad) = (f32::NEG_INFINITY, 0.0f32);
    assert!(!lm_head_tile_lse_row(
        &mut bad_row,
        &scales,
        &mut m_bad,
        &mut s_bad
    ));
}

#[test]
fn q6_0_pack_unpack_roundtrips_all_63_levels_and_zero_blocks() {
    use crate::format::{push_q6_matrix, Q6MatrixRef};

    let rows = 3usize;
    let cols = 64usize;
    let mut mat = vec![0.0f32; rows * cols];
    // Row 0, block 0: exact values -31..=0 (scale = 1.0 -> exact roundtrip!)
    for (j, slot) in mat.iter_mut().enumerate().take(32) {
        *slot = (j as i32 - 31) as f32;
    }
    // Row 0, block 1: exact values 0..=31 (scale = 1.0 -> exact roundtrip!)
    for j in 0..32 {
        mat[32 + j] = j as f32;
    }
    // Row 1, block 0: all zeros
    // Row 1, block 1: small fractional values
    for j in 0..32 {
        mat[cols + 32 + j] = ((j as f32) - 15.5) * 0.02;
    }
    // Row 2: alternating extreme signed values
    for j in 0..64 {
        mat[2 * cols + j] = if j % 2 == 0 { 1.55 } else { -1.55 };
    }

    let mut raw = Vec::new();
    push_q6_matrix(&mut raw, &mat, rows, cols, 1);
    assert_eq!(raw.len(), rows * (cols / 32) * Q6_BLOCK_BYTES);

    let mut unpacked = vec![0.0f32; rows * cols];
    let mut unpacked_ref = vec![0.0f32; rows * cols];
    unpack_q6_0_to_f32(&raw, &mut unpacked, rows, cols);
    unpack_q6_0_to_f32_fallback(&raw, &mut unpacked_ref, rows, cols);
    for j in 0..rows * cols {
        assert!(
            (unpacked[j] - unpacked_ref[j]).abs() <= 1e-6,
            "NEON vs fallback mismatch at {j}: fast={} ref={}",
            unpacked[j],
            unpacked_ref[j]
        );
    }

    // Row 0 (scale = 1.0 exactly representable in f16) must be exact!
    for j in 0..64 {
        assert_eq!(
            unpacked[j], mat[j],
            "exact q6 roundtrip failed at col {j}: got={} want={}",
            unpacked[j], mat[j]
        );
    }
    // Row 1 block 0 all zeros
    for j in 0..32 {
        assert_eq!(unpacked[cols + j], 0.0);
    }
    // Row 1 block 1 fractional values within half quantization step + f16 rounding
    for j in 32..64 {
        let err = (unpacked[cols + j] - mat[cols + j]).abs();
        assert!(
            err < 0.015,
            "fractional q6 error too large at col {j}: err={err}"
        );
    }
    // Row 2 extreme values within f16 scale tolerance
    for j in 0..64 {
        let err = (unpacked[2 * cols + j] - mat[2 * cols + j]).abs();
        assert!(err < 0.01, "row 2 q6 error too large at col {j}: err={err}");
    }

    // Verify linear_quant with Q6 matches direct sgemm_nt on unpacked matrix
    let m = 3usize;
    let x: Vec<f32> = (0..m * cols)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    let q6_ref = QuantMatrixRef::Q6(Q6MatrixRef {
        data_offset: 0,
        rows,
        cols,
        row_bytes: (cols / 32) * Q6_BLOCK_BYTES,
    });
    let mut out_q6 = vec![0.0f32; m * rows];
    let mut out_ref = vec![0.0f32; m * rows];
    let mut w_tile = Vec::new();
    let mut y_tile = Vec::new();
    assert!(linear_quant(
        &raw,
        &x,
        m,
        &q6_ref,
        None,
        &mut out_q6,
        &mut w_tile,
        &mut y_tile,
        None
    ));
    sgemm_nt(m, rows, cols, &x, &unpacked, &mut out_ref);
    for (a, b) in out_q6.iter().zip(out_ref.iter()) {
        assert!((a - b).abs() < 1e-5, "a={a} b={b}");
    }

    // Also verify m=1, 2, 4, 5, 7 across non-multiple-of-4 rows (`7`) for sgemm_nt_q6 directly!
    let rows7 = 7usize;
    let mat7: Vec<f32> = (0..rows7 * cols)
        .map(|i| (((i * 23 + 7) % 63) as f32 - 31.0) * 0.05)
        .collect();
    let mut raw7 = Vec::new();
    push_q6_matrix(&mut raw7, &mat7, rows7, cols, 1);
    let mut unp7 = vec![0.0f32; rows7 * cols];
    unpack_q6_0_to_f32(&raw7, &mut unp7, rows7, cols);
    for &m_t in &[1usize, 2, 3, 4, 5, 9] {
        let xt: Vec<f32> = (0..m_t * cols)
            .map(|i| ((i * 19 + 3) % 17) as f32 * 0.11 - 0.8)
            .collect();
        let mut wt = vec![0.0f32; rows7 * cols];
        let mut got = vec![0.0f32; m_t * rows7];
        let mut want = vec![0.0f32; m_t * rows7];
        sgemm_nt_q6(m_t, rows7, cols, &xt, &raw7, &mut wt, &mut got);
        sgemm_nt_fallback(m_t, rows7, cols, &xt, &unp7, &mut want);
        for (g, w) in got.iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-4, "m={m_t}: got={g} want={w}");
        }
    }
}

#[test]
fn vmul_and_unscaled_lse_match_fallbacks() {
    for &len in &[0usize, 1, 7, 8, 9, 37, 67] {
        let a: Vec<f32> = (0..len).map(|i| (i as f32 - 18.0) * 0.37).collect();
        let b: Vec<f32> = (0..len).map(|i| ((i % 9) as f32 - 4.0) * 0.13).collect();
        let mut fast = vec![0.0f32; len];
        let mut ref_out = vec![0.0f32; len];
        vmul_f32(&a, &b, &mut fast);
        vmul_f32_fallback(&a, &b, &mut ref_out);
        for (x, y) in fast.iter().zip(ref_out.iter()) {
            assert!((x - y).abs() < 1e-5);
        }
    }

    for &(len1, len2) in &[(1usize, 1usize), (7, 13), (29, 67), (64, 64)] {
        let tile1: Vec<f32> = (0..len1).map(|i| (i as f32 - 30.0) * 0.17).collect();
        let tile2: Vec<f32> = (0..len2).map(|i| (i as f32 - 10.0) * 0.21).collect();
        let (mut m_fast, mut s_fast) = (f32::NEG_INFINITY, 0.0f32);
        let (mut m_ref, mut s_ref) = (f32::NEG_INFINITY, 0.0f32);
        let mut r1a = tile1.clone();
        let mut r1b = tile1;
        assert!(lm_head_tile_lse_row_unscaled(
            &mut r1a,
            &mut m_fast,
            &mut s_fast
        ));
        assert!(lm_head_tile_lse_row_unscaled_fallback(
            &mut r1b, &mut m_ref, &mut s_ref
        ));
        let mut r2a = tile2.clone();
        let mut r2b = tile2;
        assert!(lm_head_tile_lse_row_unscaled(
            &mut r2a,
            &mut m_fast,
            &mut s_fast
        ));
        assert!(lm_head_tile_lse_row_unscaled_fallback(
            &mut r2b, &mut m_ref, &mut s_ref
        ));
        let lse_fast = f64::from(m_fast) + f64::from(s_fast).ln();
        let lse_ref = f64::from(m_ref) + f64::from(s_ref).ln();
        assert!((lse_fast - lse_ref).abs() < 1e-4);
    }
}

#[test]
fn vmul_and_vma_inplace_match_reference() {
    for &len in &[0usize, 1, 7, 8, 9, 31, 67] {
        let orig: Vec<f32> = (0..len).map(|i| (i as f32 - 15.0) * 0.31).collect();
        let scales: Vec<f32> = (0..len).map(|i| ((i % 7) as f32 - 3.0) * 0.17).collect();
        let biases: Vec<f32> = (0..len).map(|i| (i as f32) * -0.07).collect();

        let mut mul_dst = orig.clone();
        vmul_inplace_f32(&mut mul_dst, &scales);
        let mut mul_ref = vec![0.0f32; len];
        vmul_f32_fallback(&orig, &scales, &mut mul_ref);
        for (i, (got, want)) in mul_dst.iter().zip(mul_ref.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "vmul len={len} i={i}: {got} vs {want}"
            );
        }

        let mut ma_dst = orig.clone();
        vma_inplace_f32(&mut ma_dst, &scales, &biases);
        let mut ma_ref = vec![0.0f32; len];
        vma_f32_fallback(&orig, &scales, &biases, &mut ma_ref);
        for (i, (got, want)) in ma_dst.iter().zip(ma_ref.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "vma len={len} i={i}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn linear_quant_group_parallel_matches_single_threaded_reference() {
    use crate::format::Q8MatrixRef;

    // Combined ops = 19 * (144 + 176 + 195) * 96 = 939_360 >= PARALLEL_LINEAR_MIN_OPS,
    // exercising multi-target 16-column-aligned parallel dispatch including
    // non-multiple-of-16 tail columns (`195`).
    let m = 19usize;
    let k = 96usize;
    let ns = [144usize, 176usize, 195usize];

    let x: Vec<f32> = (0..m * k)
        .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.08)
        .collect();

    let mut buf: Vec<u8> = Vec::new();
    let mut weights: Vec<QuantMatrixRef> = Vec::new();
    let mut biases: Vec<Vec<f32>> = Vec::new();
    for (t_idx, &n) in ns.iter().enumerate() {
        let offset = buf.len();
        for idx in 0..n * k {
            let v = ((((idx * (31 + t_idx * 7) + 11) % 251) as i32) - 125) as i8;
            buf.push(v as u8);
        }
        let scales: Vec<f32> = (0..n)
            .map(|r| 0.01 + ((r + t_idx * 13) % 19) as f32 * 0.004)
            .collect();
        let bias: Vec<f32> = (0..n)
            .map(|r| ((r % 11) as f32 - 5.0) * 0.03 * (t_idx + 1) as f32)
            .collect();
        weights.push(QuantMatrixRef::Q8(Q8MatrixRef {
            rows: n,
            cols: k,
            data_offset: offset,
            scales,
        }));
        biases.push(bias);
    }

    for with_bias in [false, true] {
        let mut out_par: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0.0; m * n]).collect();
        let mut out_ref: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0.0; m * n]).collect();

        {
            let mut pool = LmPool::new(4);
            let mut ws = WorkerScratch::default();
            let (o0, rest) = out_par.split_at_mut(1);
            let (o1, o2) = rest.split_at_mut(1);
            let mut targets = [
                LinearTarget {
                    weight: &weights[0],
                    bias: with_bias.then_some(biases[0].as_slice()),
                    out: &mut o0[0],
                },
                LinearTarget {
                    weight: &weights[1],
                    bias: with_bias.then_some(biases[1].as_slice()),
                    out: &mut o1[0],
                },
                LinearTarget {
                    weight: &weights[2],
                    bias: with_bias.then_some(biases[2].as_slice()),
                    out: &mut o2[0],
                },
            ];
            assert!(linear_quant_group(
                &buf,
                &x,
                m,
                &mut targets,
                &mut pool,
                &mut ws,
                None
            ));
        }

        {
            let mut w_tile = Vec::new();
            let mut y_tile = Vec::new();
            for t_idx in 0..ns.len() {
                assert!(linear_quant(
                    &buf,
                    &x,
                    m,
                    &weights[t_idx],
                    with_bias.then_some(biases[t_idx].as_slice()),
                    &mut out_ref[t_idx],
                    &mut w_tile,
                    &mut y_tile,
                    None
                ));
            }
        }

        for t_idx in 0..ns.len() {
            for (i, (&got, &want)) in out_par[t_idx].iter().zip(out_ref[t_idx].iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1e-4,
                    "with_bias={with_bias} target={t_idx} idx={i}: par={got} ref={want}"
                );
            }
        }
    }
}

#[test]
fn swiglu_inplace_fast_matches_reference_across_chunks_and_extremes() {
    let len = 1105usize; // spans >2 chunks of 512 + tail remainder
    let mut gate: Vec<f32> = (0..len)
        .map(|i| match i {
            0 => -120.0,
            1 => -88.0,
            2 => 0.0,
            3 => 88.0,
            4 => 120.0,
            _ => ((i as f32) - 550.0) * 0.03,
        })
        .collect();
    let up: Vec<f32> = (0..len).map(|i| ((i % 23) as f32 - 11.0) * 0.25).collect();
    let expected: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let sig = if g >= 0.0 {
                1.0 / (1.0 + (-g).exp())
            } else {
                let e = g.exp();
                e / (1.0 + e)
            };
            g * sig * u
        })
        .collect();
    swiglu_inplace_fast(&mut gate, &up);
    for (i, (&got, &want)) in gate.iter().zip(expected.iter()).enumerate() {
        assert!(
            got.is_finite() && (got - want).abs() < 1e-4,
            "idx={i}: got={got} want={want}"
        );
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[test]
fn neon_kernels_match_reference_across_odd_and_even_shapes() {
    for &(m, n, k) in &[
        (1usize, 1usize, 1usize),
        (1, 5, 16),
        (2, 7, 33),
        (3, 11, 67),
    ] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
        let b_raw: Vec<u8> = (0..n * k)
            .map(|i| (((i * 29 + 7) % 255) as i32 - 127) as i8 as u8)
            .collect();
        let mut b_f32_neon = vec![0.0f32; n * k];
        let mut b_f32_ref = vec![0.0f32; n * k];
        unsafe {
            neon::unpack_i8_to_f32_neon(&b_raw, &mut b_f32_neon);
        }
        unpack_i8_to_f32_fallback(&b_raw, &mut b_f32_ref);
        assert_eq!(b_f32_neon, b_f32_ref);

        let mut c_q8_neon = vec![0.0f32; m * n];
        let mut c_fp_neon = vec![0.0f32; m * n];
        let mut c_ref = vec![0.0f32; m * n];
        unsafe {
            neon::sgemm_nt_q8_neon(m, n, k, &a, &b_raw, &mut c_q8_neon);
            neon::sgemm_nt_neon(m, n, k, &a, &b_f32_ref, &mut c_fp_neon);
        }
        sgemm_nt_fallback(m, n, k, &a, &b_f32_ref, &mut c_ref);
        for i in 0..m * n {
            assert!((c_q8_neon[i] - c_ref[i]).abs() < 1e-3);
            assert!((c_fp_neon[i] - c_ref[i]).abs() < 1e-3);
        }
    }

    let len = 19usize;
    let x: Vec<f32> = (0..len).map(|i| (i as f32 - 9.0) * 0.3).collect();
    let sc: Vec<f32> = (0..len).map(|i| 0.05 + (i % 5) as f32 * 0.02).collect();
    let bi: Vec<f32> = (0..len).map(|i| (i as f32) * -0.1).collect();
    let mut mul_out = vec![0.0f32; len];
    let mut vma_out = vec![0.0f32; len];
    let mut mul_ip = x.clone();
    let mut vma_ip = x.clone();
    unsafe {
        neon::vmul_f32_neon(&x, &sc, &mut mul_out);
        neon::vma_f32_neon(&x, &sc, &bi, &mut vma_out);
        neon::vmul_inplace_f32_neon(&mut mul_ip, &sc);
        neon::vma_inplace_f32_neon(&mut vma_ip, &sc, &bi);
    }
    for i in 0..len {
        assert!((mul_out[i] - x[i] * sc[i]).abs() < 1e-5);
        assert!((mul_ip[i] - x[i] * sc[i]).abs() < 1e-5);
        assert!((vma_out[i] - x[i].mul_add(sc[i], bi[i])).abs() < 1e-5);
        assert!((vma_ip[i] - x[i].mul_add(sc[i], bi[i])).abs() < 1e-5);
    }
}

#[test]
fn q4_and_q5_unpack_gemm_and_parallel_group_match_pure_rust_reference() {
    use crate::format::{push_q4_matrix, push_q5_matrix, Q4MatrixRef, Q5MatrixRef};

    for &(m, n, k) in &[
        (1usize, 5usize, 32usize),
        (2, 9, 64),
        (3, 13, 96),
        (4, 17, 64),
        (7, 19, 96),
    ] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 7) % 31) as f32 - 15.0) * 0.11)
            .collect();
        let w_src: Vec<f32> = (0..n * k)
            .map(|i| (((i * 23 + 11) % 41) as f32 - 20.0) * 0.04)
            .collect();

        // Q4_0
        let mut q4_buf = Vec::new();
        push_q4_matrix(&mut q4_buf, &w_src, n, k, 1);
        let mut q4_fast_f32 = vec![0.0f32; n * k];
        let mut q4_ref_f32 = vec![0.0f32; n * k];
        unpack_q4_0_to_f32(&q4_buf, &mut q4_fast_f32, n, k);
        unpack_q4_0_to_f32_fallback(&q4_buf, &mut q4_ref_f32, n, k);
        for i in 0..n * k {
            assert!(
                (q4_fast_f32[i] - q4_ref_f32[i]).abs() < 1e-6,
                "q4 unpack mismatch at {i}: fast={} ref={}",
                q4_fast_f32[i],
                q4_ref_f32[i]
            );
        }
        let mut w_tile = vec![0.0f32; n * k];
        let mut c_q4 = vec![0.0f32; m * n];
        let mut c_q4_ref = vec![0.0f32; m * n];
        sgemm_nt_q4(m, n, k, &a, &q4_buf, &mut w_tile, &mut c_q4);
        sgemm_nt_fallback(m, n, k, &a, &q4_ref_f32, &mut c_q4_ref);
        for i in 0..m * n {
            assert!(
                (c_q4[i] - c_q4_ref[i]).abs() < 1e-3,
                "q4 gemm shape=({m},{n},{k}) idx {i}: got={} want={}",
                c_q4[i],
                c_q4_ref[i]
            );
        }

        // Q5_0
        let mut q5_buf = Vec::new();
        push_q5_matrix(&mut q5_buf, &w_src, n, k, 1);
        let mut q5_fast_f32 = vec![0.0f32; n * k];
        let mut q5_ref_f32 = vec![0.0f32; n * k];
        unpack_q5_0_to_f32(&q5_buf, &mut q5_fast_f32, n, k);
        unpack_q5_0_to_f32_fallback(&q5_buf, &mut q5_ref_f32, n, k);
        for i in 0..n * k {
            assert!(
                (q5_fast_f32[i] - q5_ref_f32[i]).abs() < 1e-6,
                "q5 unpack mismatch at {i}: fast={} ref={}",
                q5_fast_f32[i],
                q5_ref_f32[i]
            );
        }
        let mut c_q5 = vec![0.0f32; m * n];
        let mut c_q5_ref = vec![0.0f32; m * n];
        sgemm_nt_q5(m, n, k, &a, &q5_buf, &mut w_tile, &mut c_q5);
        sgemm_nt_fallback(m, n, k, &a, &q5_ref_f32, &mut c_q5_ref);
        for i in 0..m * n {
            assert!(
                (c_q5[i] - c_q5_ref[i]).abs() < 1e-3,
                "q5 gemm shape=({m},{n},{k}) idx {i}: got={} want={}",
                c_q5[i],
                c_q5_ref[i]
            );
        }
    }

    // Parallel 4-thread `linear_quant_group` for Q4_0 and Q5_0 across both
    // fused NEON (`m = 3`) and AMX/BLAS (`m = 19`) batch sizes.
    let k = 96usize;
    let ns = [144usize, 177usize];
    let mut buf = Vec::new();
    let w0_src: Vec<f32> = (0..ns[0] * k)
        .map(|i| (((i * 13 + 3) % 37) as f32 - 18.0) * 0.03)
        .collect();
    let w1_src: Vec<f32> = (0..ns[1] * k)
        .map(|i| (((i * 29 + 9) % 43) as f32 - 21.0) * 0.03)
        .collect();
    let off0 = buf.len();
    push_q4_matrix(&mut buf, &w0_src, ns[0], k, 8);
    let off1 = buf.len();
    push_q5_matrix(&mut buf, &w1_src, ns[1], k, 8);
    let w0 = QuantMatrixRef::Q4(Q4MatrixRef {
        data_offset: off0,
        rows: ns[0],
        cols: k,
        row_bytes: (k / 32) * Q4_BLOCK_BYTES,
    });
    let w1 = QuantMatrixRef::Q5(Q5MatrixRef {
        data_offset: off1,
        rows: ns[1],
        cols: k,
        row_bytes: (k / 32) * Q5_BLOCK_BYTES,
    });

    for m in [3usize, 21usize] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.08)
            .collect();
        let mut out0_par = vec![0.0f32; m * ns[0]];
        let mut out1_par = vec![0.0f32; m * ns[1]];
        let mut out0_ref = vec![0.0f32; m * ns[0]];
        let mut out1_ref = vec![0.0f32; m * ns[1]];

        let mut pool = LmPool::new(4);
        let mut ws = WorkerScratch::default();
        let mut targets = [
            LinearTarget {
                weight: &w0,
                bias: None,
                out: &mut out0_par,
            },
            LinearTarget {
                weight: &w1,
                bias: None,
                out: &mut out1_par,
            },
        ];
        assert!(linear_quant_group(
            &buf,
            &x,
            m,
            &mut targets,
            &mut pool,
            &mut ws,
            None
        ));
        let mut wt = Vec::new();
        let mut yt = Vec::new();
        assert!(linear_quant(
            &buf,
            &x,
            m,
            &w0,
            None,
            &mut out0_ref,
            &mut wt,
            &mut yt,
            None
        ));
        assert!(linear_quant(
            &buf,
            &x,
            m,
            &w1,
            None,
            &mut out1_ref,
            &mut wt,
            &mut yt,
            None
        ));
        for i in 0..out0_par.len() {
            assert!(
                (out0_par[i] - out0_ref[i]).abs() < 1e-3,
                "m={m} q4 par vs seq idx {i}"
            );
        }
        for i in 0..out1_par.len() {
            assert!(
                (out1_par[i] - out1_ref[i]).abs() < 1e-3,
                "m={m} q5 par vs seq idx {i}"
            );
        }
    }

    // Parallel 4-thread `linear_quant_group` for Q6_0 across fused NEON (`m = 1, 2, 3`)
    // and AMX/BLAS (`m = 21`) batch sizes.
    use crate::format::{push_q6_matrix, Q6MatrixRef};
    let mut q6_buf = Vec::new();
    let off_q6_0 = q6_buf.len();
    push_q6_matrix(&mut q6_buf, &w0_src, ns[0], k, 8);
    let off_q6_1 = q6_buf.len();
    push_q6_matrix(&mut q6_buf, &w1_src, ns[1], k, 8);
    let wq6_0 = QuantMatrixRef::Q6(Q6MatrixRef {
        data_offset: off_q6_0,
        rows: ns[0],
        cols: k,
        row_bytes: (k / 32) * Q6_BLOCK_BYTES,
    });
    let wq6_1 = QuantMatrixRef::Q6(Q6MatrixRef {
        data_offset: off_q6_1,
        rows: ns[1],
        cols: k,
        row_bytes: (k / 32) * Q6_BLOCK_BYTES,
    });
    for m in [1usize, 2, 3, 21] {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.08)
            .collect();
        let mut out0_par = vec![0.0f32; m * ns[0]];
        let mut out1_par = vec![0.0f32; m * ns[1]];
        let mut out0_ref = vec![0.0f32; m * ns[0]];
        let mut out1_ref = vec![0.0f32; m * ns[1]];
        let mut pool = LmPool::new(4);
        let mut ws = WorkerScratch::default();
        let mut targets = [
            LinearTarget {
                weight: &wq6_0,
                bias: None,
                out: &mut out0_par,
            },
            LinearTarget {
                weight: &wq6_1,
                bias: None,
                out: &mut out1_par,
            },
        ];
        assert!(linear_quant_group(
            &q6_buf,
            &x,
            m,
            &mut targets,
            &mut pool,
            &mut ws,
            None
        ));
        let mut wt = Vec::new();
        let mut yt = Vec::new();
        assert!(linear_quant(
            &q6_buf,
            &x,
            m,
            &wq6_0,
            None,
            &mut out0_ref,
            &mut wt,
            &mut yt,
            None
        ));
        assert!(linear_quant(
            &q6_buf,
            &x,
            m,
            &wq6_1,
            None,
            &mut out1_ref,
            &mut wt,
            &mut yt,
            None
        ));
        for i in 0..out0_par.len() {
            assert!(
                (out0_par[i] - out0_ref[i]).abs() < 1e-4,
                "m={m} q6 par vs seq target0 idx {i}"
            );
        }
        for i in 0..out1_par.len() {
            assert!(
                (out1_par[i] - out1_ref[i]).abs() < 1e-4,
                "m={m} q6 par vs seq target1 idx {i}"
            );
        }
    }
}
