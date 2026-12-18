//! Tiny deterministic synthetic `.sohlm` v1 (GPT-2) and v2/v3 (Llama) builders for tests.

use super::*;

/// Builds a tiny valid synthetic `.sohlm` v2 (Llama + byte-fallback Unigram)
/// image for unit tests. Supports both `QUANT_Q8_0` and `QUANT_Q6_0`, GQA
/// (`n_kv_head` dividing `n_head = 4`), untied `lm_head`, and custom `score_scale`.
pub fn tiny_synthetic_llama_sohlm(
    label: &str,
    quant_kind: u16,
    n_kv_head: u16,
    untied_lm_head: bool,
    score_scale: f32,
) -> Vec<u8> {
    let n_embd = 32u32;
    let n_layer = 2u16;
    let n_head = 4u16;
    let n_inner = 64u32;
    let n_positions = 32u32;
    let c = n_embd as usize;
    let i_dim = n_inner as usize;
    let head_dim = c / usize::from(n_head);
    let kv_dim = usize::from(n_kv_head) * head_dim;

    let mut pieces: Vec<(String, u8, f32)> = Vec::with_capacity(266);
    pieces.push(("<unk>".to_owned(), PIECE_TYPE_UNKNOWN, -127.5));
    pieces.push(("<s>".to_owned(), PIECE_TYPE_CONTROL, -127.5));
    pieces.push(("</s>".to_owned(), PIECE_TYPE_CONTROL, -127.5));
    for b in 0u16..256 {
        pieces.push((format!("<0x{b:02X}>"), PIECE_TYPE_BYTE, -127.5));
    }
    pieces.push(("▁".to_owned(), PIECE_TYPE_NORMAL, -1.0));
    pieces.push(("あ".to_owned(), PIECE_TYPE_NORMAL, -1.5));
    pieces.push(("い".to_owned(), PIECE_TYPE_NORMAL, -1.5));
    pieces.push(("漢".to_owned(), PIECE_TYPE_NORMAL, -1.2));
    pieces.push(("字".to_owned(), PIECE_TYPE_NORMAL, -1.2));
    pieces.push(("漢字".to_owned(), PIECE_TYPE_NORMAL, -1.8));
    pieces.push(("a".to_owned(), PIECE_TYPE_NORMAL, -2.0));
    let vocab_size = pieces.len() as u32;
    let v = vocab_size as usize;

    let det_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for col in 0..cols {
                let x = (((r * 31 + col * 17 + seed * 13) % 29) as f32 - 14.0) * 0.015;
                out.push(x);
            }
        }
        out
    };

    let embed_tokens = det_mat(v, c, 1);
    let mut layers = Vec::with_capacity(n_layer as usize);
    for l in 0..n_layer as usize {
        layers.push(LlamaLayerSpec {
            input_layernorm_weight: (0..c).map(|d| 0.9 + (d % 5) as f32 * 0.05).collect(),
            q_proj: det_mat(c, c, 10 + l * 7),
            k_proj: det_mat(kv_dim, c, 11 + l * 7),
            v_proj: det_mat(kv_dim, c, 12 + l * 7),
            o_proj: det_mat(c, c, 13 + l * 7),
            post_attention_layernorm_weight: (0..c).map(|d| 0.95 + (d % 4) as f32 * 0.04).collect(),
            gate_proj: det_mat(i_dim, c, 14 + l * 7),
            up_proj: det_mat(i_dim, c, 15 + l * 7),
            down_proj: det_mat(c, i_dim, 16 + l * 7),
        });
    }
    let norm_weight = (0..c).map(|d| 1.0 + (d % 3) as f32 * 0.02).collect();
    let lm_head = if untied_lm_head {
        Some(det_mat(v, c, 99))
    } else {
        None
    };

    let mut flags = FLAG_ADD_DUMMY_PREFIX | FLAG_ESCAPE_WHITESPACES | FLAG_BYTE_FALLBACK;
    if untied_lm_head {
        flags |= FLAG_UNTIED_LM_HEAD;
    }

    let spec = LlamaModelSpec {
        label,
        vocab_size,
        n_positions,
        n_embd,
        n_layer,
        n_head,
        n_kv_head,
        n_inner,
        quant_kind,
        flags,
        bos_id: 1,
        unk_id: 0,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        score_scale,
        pieces,
        charsmap: Vec::new(),
        embed_tokens,
        layers,
        norm_weight,
        lm_head,
    };
    if matches!(quant_kind, QUANT_Q8_0 | QUANT_Q6_0) {
        encode_sohlm_v2(&spec).expect("synthetic v2 llama model must encode cleanly")
    } else {
        encode_sohlm_v3(&spec).expect("synthetic v3 llama model must encode cleanly")
    }
}

/// Builds a tiny valid synthetic `.sohlm` v1 image for unit and FFI tests.
pub fn tiny_synthetic_sohlm(label: &str) -> Vec<u8> {
    let vocab_size = 8u32;
    let n_positions = 16u32;
    let n_embd = 8u32;
    let n_layer = 1u16;
    let n_head = 2u16;
    let n_inner = 16u32;
    let c = n_embd as usize;
    let i_dim = n_inner as usize;

    let pieces = vec![
        ("<unk>".to_owned(), PIECE_TYPE_UNKNOWN, 0.0),
        ("<s>".to_owned(), PIECE_TYPE_CONTROL, 0.0),
        ("</s>".to_owned(), PIECE_TYPE_CONTROL, 0.0),
        ("▁".to_owned(), PIECE_TYPE_NORMAL, -1.0),
        ("あ".to_owned(), PIECE_TYPE_NORMAL, -1.5),
        ("い".to_owned(), PIECE_TYPE_NORMAL, -1.5),
        ("漢".to_owned(), PIECE_TYPE_NORMAL, -1.2),
        ("字".to_owned(), PIECE_TYPE_NORMAL, -1.2),
    ];

    let mut wte = vec![0.0f32; vocab_size as usize * c];
    for r in 0..vocab_size as usize {
        for col in 0..c {
            wte[r * c + col] =
                ((r as f32 + 1.0) * 0.05) * if (r + col) % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let mut wpe = vec![0.0f32; n_positions as usize * c];
    for p in 0..n_positions as usize {
        for col in 0..c {
            wpe[p * c + col] = (p as f32 * 0.01) * ((col as f32 - 3.5) * 0.1);
        }
    }
    let layer = LayerSpec {
        ln_1_weight: vec![1.0; c],
        ln_1_bias: vec![0.0; c],
        c_attn_weight: vec![0.02; 3 * c * c],
        c_attn_bias: vec![0.0; 3 * c],
        c_proj_weight: vec![0.02; c * c],
        c_proj_bias: vec![0.0; c],
        ln_2_weight: vec![1.0; c],
        ln_2_bias: vec![0.0; c],
        c_fc_weight: vec![0.02; i_dim * c],
        c_fc_bias: vec![0.0; i_dim],
        mlp_proj_weight: vec![0.02; c * i_dim],
        mlp_proj_bias: vec![0.0; c],
    };

    encode_sohlm(&ModelSpec {
        label,
        vocab_size,
        n_positions,
        n_embd,
        n_layer,
        n_head,
        n_inner,
        flags: FLAG_DO_LOWER_CASE
            | FLAG_ADD_DUMMY_PREFIX
            | FLAG_REMOVE_EXTRA_WHITESPACES
            | FLAG_ESCAPE_WHITESPACES
            | FLAG_WPE_F16,
        bos_id: 1,
        unk_id: 0,
        pieces,
        charsmap: Vec::new(),
        wte,
        wpe,
        layers: vec![layer],
        ln_f_weight: vec![1.0; c],
        ln_f_bias: vec![0.0; c],
    })
    .expect("synthetic model must encode cleanly")
}
