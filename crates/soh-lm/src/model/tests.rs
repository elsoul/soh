#![cfg(test)]

use crate::gemm::{
    add_inplace_parallel, apply_rope_split_half_parallel, causal_attention_tree_gqa_parallel,
    fast_exp_neg, rms_norm_parallel, swiglu_inplace_parallel,
};
use crate::pool::{LmPool, WorkerScratch};

use super::ops::{
    add_inplace, apply_rope_split_half, causal_attention_tree_gqa, fill_rope_tables,
    gelu_new_inplace, rms_norm, swiglu_inplace, SQRT_2_OVER_PI,
};
use super::{score_sequences, ScratchBuffers};

#[test]
fn fast_exp_neg_and_gelu_match_libm_accurately() {
    for i in 0..=2000 {
        let x = -(i as f32) * 0.04;
        let exact = x.exp();
        let approx = fast_exp_neg(x);
        if exact > 1e-35 {
            let rel = (exact - approx).abs() / exact;
            assert!(rel < 5e-6, "x={x}: exact={exact} approx={approx} rel={rel}");
        }
    }
    let mut vals = [-5.0f32, -1.5, -0.2, 0.0, 0.2, 1.5, 5.0];
    let expected: Vec<f32> = vals
        .iter()
        .map(|&x| 0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh()))
        .collect();
    gelu_new_inplace(&mut vals);
    for (got, exp) in vals.iter().zip(expected.iter()) {
        assert!((got - exp).abs() < 1e-5, "got={got} exp={exp}");
    }
}

#[test]
fn rms_norm_rope_and_swiglu_match_reference_formulas() {
    // RMSNorm
    let x = [1.0f32, -2.0, 3.0, -4.0];
    let w = [0.5f32, 1.0, 1.5, 2.0];
    let mut out = [0.0f32; 4];
    rms_norm(&x, 1, 4, &w, 1e-5, &mut out);
    let inv_rms = 1.0f32 / ((1.0f32 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-5).sqrt();
    for i in 0..4 {
        assert!((out[i] - x[i] * inv_rms * w[i]).abs() < 1e-6);
    }

    // RoPE split-half: pos 0 is identity; pos 1 rotates (i, i+half) by angle freq_i
    let head_dim = 4;
    let mut cos = vec![0.0f32; 2 * 2];
    let mut sin = vec![0.0f32; 2 * 2];
    fill_rope_tables(2, head_dim, 10_000.0, &mut cos, &mut sin);
    let orig = [1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
    let mut rot = orig;
    apply_rope_split_half(&mut rot, &[0, 1], 1, head_dim, &cos, &sin);
    for d in 0..4 {
        assert!((rot[d] - orig[d]).abs() < 1e-6, "pos 0 must be identity");
    }
    // pos 1, i=0 -> freq = 1.0, angle = 1.0 rad
    let c0 = 1.0f32.cos();
    let s0 = 1.0f32.sin();
    assert!((rot[4] - (1.0 * c0 - 3.0 * s0)).abs() < 1e-6);
    assert!((rot[6] - (3.0 * c0 + 1.0 * s0)).abs() < 1e-6);
    // pos 1, i=1 -> freq = 1/100 = 0.01, angle = 0.01 rad
    let c1 = 0.01f32.cos();
    let s1 = 0.01f32.sin();
    assert!((rot[5] - (2.0 * c1 - 4.0 * s1)).abs() < 1e-6);
    assert!((rot[7] - (4.0 * c1 + 2.0 * s1)).abs() < 1e-6);

    // SwiGLU across negative, zero, and positive values including large magnitudes
    let mut gate = [-100.0f32, -5.0, -1.0, 0.0, 1.0, 5.0, 100.0];
    let up = [2.0f32, -1.5, 0.5, 3.0, -2.0, 1.0, 0.25];
    let expected: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let s = if g >= 0.0 {
                g / (1.0 + (-g).exp())
            } else {
                let e = g.exp();
                (g * e) / (1.0 + e)
            };
            s * u
        })
        .collect();
    swiglu_inplace(&mut gate, &up);
    for (got, exp) in gate.iter().zip(expected.iter()) {
        assert!(
            (got - exp).abs() < 1e-5,
            "swiglu mismatch: got={got} exp={exp}"
        );
    }
}

#[test]
fn parallel_attention_rmsnorm_rope_swiglu_and_add_are_bit_exact() {
    let mut pool = LmPool::new(4);
    let mut ws = WorkerScratch::default();

    // 1. RMSNorm parallel == single-threaded
    let rows = 128usize;
    let cols = 1024usize;
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.05)
        .collect();
    let w: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 19) as f32 * 0.05).collect();
    let mut out_ref = vec![0.0f32; rows * cols];
    let mut out_par = vec![0.0f32; rows * cols];
    rms_norm(&x, rows, cols, &w, 1e-5, &mut out_ref);
    rms_norm_parallel(&x, rows, cols, &w, 1e-5, &mut out_par, &mut pool, &mut ws);
    assert_eq!(out_ref, out_par);

    // 2. RoPE split-half parallel == single-threaded
    let n_head = 16usize;
    let head_dim = 64usize;
    let mut cos = vec![0.0f32; rows * (head_dim / 2)];
    let mut sin = vec![0.0f32; rows * (head_dim / 2)];
    fill_rope_tables(rows, head_dim, 10_000.0, &mut cos, &mut sin);
    let node_pos: Vec<usize> = (0..rows).map(|u| u % 37).collect();
    let mut rope_ref = x.clone();
    let mut rope_par = x.clone();
    apply_rope_split_half(&mut rope_ref, &node_pos, n_head, head_dim, &cos, &sin);
    apply_rope_split_half_parallel(
        &mut rope_par,
        &node_pos,
        n_head,
        head_dim,
        &cos,
        &sin,
        &mut pool,
        &mut ws,
    );
    assert_eq!(rope_ref, rope_par);

    // 3. Tree GQA causal attention parallel == single-threaded
    let n_kv = 8usize;
    let kv_dim = n_kv * head_dim;
    let k: Vec<f32> = (0..rows * kv_dim)
        .map(|i| ((i % 53) as f32 - 26.0) * 0.04)
        .collect();
    let v: Vec<f32> = (0..rows * kv_dim)
        .map(|i| ((i % 41) as f32 - 20.0) * 0.06)
        .collect();
    let mut anc_flat = Vec::new();
    let mut anc_ranges = Vec::with_capacity(rows);
    for u in 0..rows {
        let s = anc_flat.len();
        for a in 0..=u {
            anc_flat.push(a);
        }
        anc_ranges.push((s, anc_flat.len()));
    }
    let mut scores_buf = vec![0.0f32; rows];
    let mut attn_ref = vec![0.0f32; rows * cols];
    let mut attn_par = vec![0.0f32; rows * cols];
    causal_attention_tree_gqa(
        &rope_ref,
        &k,
        &v,
        &anc_flat,
        &anc_ranges,
        n_head,
        n_kv,
        head_dim,
        &mut scores_buf,
        &mut attn_ref,
    );
    causal_attention_tree_gqa_parallel(
        &rope_par,
        &k,
        &v,
        &anc_flat,
        &anc_ranges,
        rows,
        n_head,
        n_kv,
        head_dim,
        &mut pool,
        &mut ws,
        &mut scores_buf,
        &mut attn_par,
    );
    assert_eq!(attn_ref, attn_par);

    // 4. SwiGLU & residual add parallel == single-threaded
    let mut gate_ref: Vec<f32> = (0..110_000)
        .map(|i| ((i % 61) as f32 - 30.0) * 0.1)
        .collect();
    let mut gate_par = gate_ref.clone();
    let up_vec: Vec<f32> = (0..110_000)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.2)
        .collect();
    swiglu_inplace(&mut gate_ref, &up_vec);
    swiglu_inplace_parallel(&mut gate_par, &up_vec, &mut pool, &mut ws);
    assert_eq!(gate_ref, gate_par);

    add_inplace(&mut gate_ref, &up_vec);
    add_inplace_parallel(&mut gate_par, &up_vec, &mut pool, &mut ws);
    assert_eq!(gate_ref, gate_par);
}

#[test]
fn parallel_lm_head_and_forward_match_single_threaded_scores() {
    use crate::format::{
        encode_sohlm_v2, parse_file, LlamaLayerSpec, LlamaModelSpec, FLAG_UNTIED_LM_HEAD,
        PIECE_TYPE_CONTROL, PIECE_TYPE_NORMAL, PIECE_TYPE_UNKNOWN, QUANT_Q8_0,
    };

    // Construct a synthetic Q8_0 Llama model with vocab=4096 so
    // `lm_u_count * vocab_size >= PARALLEL_LM_HEAD_MIN_ELEMS` (65_536) and
    // `linear_quant_group` exercises the 4-thread pool on both macOS and Linux.
    let vocab = 4096usize;
    let c = 64usize;
    let i_dim = 128usize;
    let mut pieces: Vec<(String, u8, f32)> = Vec::with_capacity(vocab);
    pieces.push(("<unk>".to_owned(), PIECE_TYPE_UNKNOWN, 0.0));
    pieces.push(("<s>".to_owned(), PIECE_TYPE_CONTROL, 0.0));
    for idx in 2..vocab {
        pieces.push((format!("t{idx}"), PIECE_TYPE_NORMAL, -(idx as f32) * 0.001));
    }

    let make_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|j| (((j * (seed * 13 + 7) + seed) % 31) as f32 - 15.0) * 0.015)
            .collect()
    };
    let layer = LlamaLayerSpec {
        input_layernorm_weight: vec![1.0; c],
        q_proj: make_mat(c, c, 1),
        k_proj: make_mat(c, c, 2),
        v_proj: make_mat(c, c, 3),
        o_proj: make_mat(c, c, 4),
        post_attention_layernorm_weight: vec![1.0; c],
        gate_proj: make_mat(i_dim, c, 5),
        up_proj: make_mat(i_dim, c, 6),
        down_proj: make_mat(c, i_dim, 7),
    };
    let spec = LlamaModelSpec {
        label: "par-test-llama",
        vocab_size: vocab as u32,
        n_positions: 64,
        n_embd: c as u32,
        n_layer: 1,
        n_head: 4,
        n_kv_head: 4,
        n_inner: i_dim as u32,
        quant_kind: QUANT_Q8_0,
        flags: FLAG_UNTIED_LM_HEAD,
        bos_id: 1,
        unk_id: 0,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        score_scale: 1.15,
        pieces,
        charsmap: Vec::new(),
        embed_tokens: make_mat(vocab, c, 8),
        layers: vec![layer],
        norm_weight: vec![1.0; c],
        lm_head: Some(make_mat(vocab, c, 9)),
    };
    let bytes = encode_sohlm_v2(&spec).unwrap();
    let parsed = parse_file(&bytes).unwrap();

    // 4 distinct sequences -> >= 20 unique scored nodes (`20 * 4096 = 81_920 >= 65_536`).
    let sequences: Vec<Vec<u32>> = vec![
        vec![1, 10, 20, 30, 40, 50, 60, 70],
        vec![1, 10, 21, 31, 41, 51, 61, 71],
        vec![1, 10, 22, 32, 42, 52, 62, 72],
        vec![1, 10, 23, 33, 43, 53, 63, 73],
    ];

    let mut single = ScratchBuffers::with_threads(1);
    let mut parallel = ScratchBuffers::with_threads(4);
    let s1 = score_sequences(
        &bytes,
        &parsed.header,
        &parsed.weights,
        &sequences,
        0,
        None,
        &mut single,
    )
    .expect("single-threaded score");
    let s4 = score_sequences(
        &bytes,
        &parsed.header,
        &parsed.weights,
        &sequences,
        0,
        None,
        &mut parallel,
    )
    .expect("parallel score");

    assert_eq!(s1.len(), s4.len());
    for (idx, (&a, &b)) in s1.iter().zip(s4.iter()).enumerate() {
        assert!((a - b).abs() < 1e-4, "seq {idx}: single={a} parallel={b}");
    }
}
