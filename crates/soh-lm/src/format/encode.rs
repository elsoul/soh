//! `.sohlm` v1 (GPT-2) and v2/v3 (Llama) model specification structs and binary encoders.

use super::encode_quant::{
    build_tokenizer_section_bytes, push_f32_slice, push_pad, push_q8_matrix, push_quant_matrix,
};
use super::*;

/// Input specification for [`encode_sohlm`]. Used by tests and synthetic checks.
pub struct ModelSpec<'a> {
    pub label: &'a str,
    pub vocab_size: u32,
    pub n_positions: u32,
    pub n_embd: u32,
    pub n_layer: u16,
    pub n_head: u16,
    pub n_inner: u32,
    pub flags: u16,
    pub bos_id: u32,
    pub unk_id: u32,
    /// `(piece_text, piece_type, score)` of length `vocab_size`.
    pub pieces: Vec<(String, u8, f32)>,
    /// Optional raw SentencePiece `precompiled_charsmap` bytes.
    pub charsmap: Vec<u8>,
    /// Row-major `f32` matrices; quantized to Q8_0 on encoding.
    pub wte: Vec<f32>,
    pub wpe: Vec<f32>,
    pub layers: Vec<LayerSpec>,
    pub ln_f_weight: Vec<f32>,
    pub ln_f_bias: Vec<f32>,
}

pub struct LayerSpec {
    pub ln_1_weight: Vec<f32>,
    pub ln_1_bias: Vec<f32>,
    pub c_attn_weight: Vec<f32>,
    pub c_attn_bias: Vec<f32>,
    pub c_proj_weight: Vec<f32>,
    pub c_proj_bias: Vec<f32>,
    pub ln_2_weight: Vec<f32>,
    pub ln_2_bias: Vec<f32>,
    pub c_fc_weight: Vec<f32>,
    pub c_fc_bias: Vec<f32>,
    pub mlp_proj_weight: Vec<f32>,
    pub mlp_proj_bias: Vec<f32>,
}

/// Encodes a [`ModelSpec`] into a valid `.sohlm` v1 byte vector.
pub fn encode_sohlm(spec: &ModelSpec<'_>) -> Result<Vec<u8>, LmError> {
    let v = spec.vocab_size as usize;
    let p = spec.n_positions as usize;
    let c = spec.n_embd as usize;
    let i_dim = spec.n_inner as usize;
    if spec.pieces.len() != v || spec.layers.len() != spec.n_layer as usize {
        return Err(LmError::BadHeader);
    }

    // Build tokenizer section.
    let tok_sec = build_tokenizer_section_bytes(spec.vocab_size, &spec.pieces, &spec.charsmap)?;

    // Build weights section.
    let mut w_sec = Vec::new();
    push_q8_matrix(&mut w_sec, &spec.wte, v, c, 4);
    assert_eq!(spec.wpe.len(), p * c);
    if spec.flags & FLAG_WPE_F16 != 0 {
        for &val in &spec.wpe {
            w_sec.extend_from_slice(&f32_to_f16(val).to_le_bytes());
        }
        push_pad(&mut w_sec, 4);
    } else {
        push_f32_slice(&mut w_sec, &spec.wpe);
    }
    for layer in &spec.layers {
        push_f32_slice(&mut w_sec, &layer.ln_1_weight);
        push_f32_slice(&mut w_sec, &layer.ln_1_bias);
        push_q8_matrix(&mut w_sec, &layer.c_attn_weight, 3 * c, c, 4);
        push_f32_slice(&mut w_sec, &layer.c_attn_bias);
        push_q8_matrix(&mut w_sec, &layer.c_proj_weight, c, c, 4);
        push_f32_slice(&mut w_sec, &layer.c_proj_bias);
        push_f32_slice(&mut w_sec, &layer.ln_2_weight);
        push_f32_slice(&mut w_sec, &layer.ln_2_bias);
        push_q8_matrix(&mut w_sec, &layer.c_fc_weight, i_dim, c, 4);
        push_f32_slice(&mut w_sec, &layer.c_fc_bias);
        push_q8_matrix(&mut w_sec, &layer.mlp_proj_weight, c, i_dim, 4);
        push_f32_slice(&mut w_sec, &layer.mlp_proj_bias);
    }
    push_f32_slice(&mut w_sec, &spec.ln_f_weight);
    push_f32_slice(&mut w_sec, &spec.ln_f_bias);

    let mut out = vec![0u8; FIRST_SECTION_MIN_OFFSET];

    // Section 0: label
    push_pad(&mut out, SECTION_ALIGNMENT);
    let lbl_off = out.len() as u64;
    let lbl_len = spec.label.len() as u64;
    out.extend_from_slice(spec.label.as_bytes());

    // Section 1: tokenizer
    push_pad(&mut out, SECTION_ALIGNMENT);
    let tok_off = out.len() as u64;
    let tok_len = tok_sec.len() as u64;
    out.extend_from_slice(&tok_sec);

    // Section 2: weights
    push_pad(&mut out, SECTION_ALIGNMENT);
    let w_off = out.len() as u64;
    let w_len = w_sec.len() as u64;
    out.extend_from_slice(&w_sec);

    let file_size = out.len() as u64;

    // Write header fields.
    out[at::MAGIC..at::MAGIC + 8].copy_from_slice(&MAGIC);
    out[at::VERSION..at::VERSION + 4].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    out[at::HEADER_SIZE..at::HEADER_SIZE + 4].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
    out[at::FILE_SIZE..at::FILE_SIZE + 8].copy_from_slice(&file_size.to_le_bytes());
    out[at::VOCAB_SIZE..at::VOCAB_SIZE + 4].copy_from_slice(&spec.vocab_size.to_le_bytes());
    out[at::N_POSITIONS..at::N_POSITIONS + 4].copy_from_slice(&spec.n_positions.to_le_bytes());
    out[at::N_EMBD..at::N_EMBD + 4].copy_from_slice(&spec.n_embd.to_le_bytes());
    out[at::N_LAYER..at::N_LAYER + 2].copy_from_slice(&spec.n_layer.to_le_bytes());
    out[at::N_HEAD..at::N_HEAD + 2].copy_from_slice(&spec.n_head.to_le_bytes());
    out[at::N_INNER..at::N_INNER + 4].copy_from_slice(&spec.n_inner.to_le_bytes());
    out[at::QUANT_KIND..at::QUANT_KIND + 2].copy_from_slice(&QUANT_Q8_0.to_le_bytes());
    out[at::FLAGS..at::FLAGS + 2].copy_from_slice(&spec.flags.to_le_bytes());
    out[at::BOS_ID..at::BOS_ID + 4].copy_from_slice(&spec.bos_id.to_le_bytes());
    out[at::UNK_ID..at::UNK_ID + 4].copy_from_slice(&spec.unk_id.to_le_bytes());

    // Section table.
    let sec_desc = [(lbl_off, lbl_len), (tok_off, tok_len), (w_off, w_len)];
    for (idx, (off, len)) in sec_desc.iter().enumerate() {
        let base = SECTION_TABLE_OFFSET + idx * 16;
        out[base..base + 8].copy_from_slice(&off.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&len.to_le_bytes());
    }

    // Checksum over [32..file_size).
    let sum = checksum(&out[at::CHECKSUM_START..]);
    out[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());

    // Verify self-consistency.
    parse_file(&out)?;
    Ok(out)
}

/// Layer weights specification for [`LlamaModelSpec`].
pub struct LlamaLayerSpec {
    pub input_layernorm_weight: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub post_attention_layernorm_weight: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

/// Input specification for [`encode_sohlm_v2`] (Llama architecture).
pub struct LlamaModelSpec<'a> {
    pub label: &'a str,
    pub vocab_size: u32,
    pub n_positions: u32,
    pub n_embd: u32,
    pub n_layer: u16,
    pub n_head: u16,
    pub n_kv_head: u16,
    pub n_inner: u32,
    pub quant_kind: u16,
    pub flags: u16,
    pub bos_id: u32,
    pub unk_id: u32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub score_scale: f32,
    pub pieces: Vec<(String, u8, f32)>,
    pub charsmap: Vec<u8>,
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<LlamaLayerSpec>,
    pub norm_weight: Vec<f32>,
    /// Present iff `flags & FLAG_UNTIED_LM_HEAD != 0`.
    pub lm_head: Option<Vec<f32>>,
}

fn encode_sohlm_llama_with_version(
    spec: &LlamaModelSpec<'_>,
    version: u32,
) -> Result<Vec<u8>, LmError> {
    let v = spec.vocab_size as usize;
    let c = spec.n_embd as usize;
    let i_dim = spec.n_inner as usize;
    if spec.pieces.len() != v
        || spec.layers.len() != spec.n_layer as usize
        || spec.n_head == 0
        || !c.is_multiple_of(usize::from(spec.n_head))
    {
        return Err(LmError::BadHeader);
    }
    if version == FORMAT_VERSION_V2 && !matches!(spec.quant_kind, QUANT_Q8_0 | QUANT_Q6_0) {
        return Err(LmError::BadHeader);
    }
    let head_dim = c / usize::from(spec.n_head);
    let kv_dim = usize::from(spec.n_kv_head) * head_dim;
    let untied = (spec.flags & FLAG_UNTIED_LM_HEAD) != 0;
    if untied != spec.lm_head.is_some() {
        return Err(LmError::BadHeader);
    }
    let (head_qk, layer_qk) = if spec.quant_kind == QUANT_Q4_Q5_HEAD {
        (QUANT_Q5_0, QUANT_Q4_0)
    } else {
        (spec.quant_kind, spec.quant_kind)
    };

    let tok_sec = build_tokenizer_section_bytes(spec.vocab_size, &spec.pieces, &spec.charsmap)?;

    let mut w_sec = Vec::new();
    push_quant_matrix(&mut w_sec, &spec.embed_tokens, v, c, head_qk, 8)?;
    for layer in &spec.layers {
        push_f32_slice(&mut w_sec, &layer.input_layernorm_weight);
        push_pad(&mut w_sec, 8);
        push_quant_matrix(&mut w_sec, &layer.q_proj, c, c, layer_qk, 8)?;
        push_quant_matrix(&mut w_sec, &layer.k_proj, kv_dim, c, layer_qk, 8)?;
        push_quant_matrix(&mut w_sec, &layer.v_proj, kv_dim, c, layer_qk, 8)?;
        push_quant_matrix(&mut w_sec, &layer.o_proj, c, c, layer_qk, 8)?;
        push_f32_slice(&mut w_sec, &layer.post_attention_layernorm_weight);
        push_pad(&mut w_sec, 8);
        push_quant_matrix(&mut w_sec, &layer.gate_proj, i_dim, c, layer_qk, 8)?;
        push_quant_matrix(&mut w_sec, &layer.up_proj, i_dim, c, layer_qk, 8)?;
        push_quant_matrix(&mut w_sec, &layer.down_proj, c, i_dim, layer_qk, 8)?;
    }
    push_f32_slice(&mut w_sec, &spec.norm_weight);
    push_pad(&mut w_sec, 8);
    if let Some(lm_head) = &spec.lm_head {
        push_quant_matrix(&mut w_sec, lm_head, v, c, head_qk, 8)?;
    }

    let mut out = vec![0u8; FIRST_SECTION_MIN_OFFSET_V2];

    push_pad(&mut out, SECTION_ALIGNMENT);
    let lbl_off = out.len() as u64;
    let lbl_len = spec.label.len() as u64;
    out.extend_from_slice(spec.label.as_bytes());

    push_pad(&mut out, SECTION_ALIGNMENT);
    let tok_off = out.len() as u64;
    let tok_len = tok_sec.len() as u64;
    out.extend_from_slice(&tok_sec);

    push_pad(&mut out, SECTION_ALIGNMENT);
    let w_off = out.len() as u64;
    let w_len = w_sec.len() as u64;
    out.extend_from_slice(&w_sec);

    let file_size = out.len() as u64;

    out[at::MAGIC..at::MAGIC + 8].copy_from_slice(&MAGIC);
    out[at::VERSION..at::VERSION + 4].copy_from_slice(&version.to_le_bytes());
    out[at::HEADER_SIZE..at::HEADER_SIZE + 4]
        .copy_from_slice(&(HEADER_SIZE_V2 as u32).to_le_bytes());
    out[at::FILE_SIZE..at::FILE_SIZE + 8].copy_from_slice(&file_size.to_le_bytes());
    out[at::VOCAB_SIZE..at::VOCAB_SIZE + 4].copy_from_slice(&spec.vocab_size.to_le_bytes());
    out[at::N_POSITIONS..at::N_POSITIONS + 4].copy_from_slice(&spec.n_positions.to_le_bytes());
    out[at::N_EMBD..at::N_EMBD + 4].copy_from_slice(&spec.n_embd.to_le_bytes());
    out[at::N_LAYER..at::N_LAYER + 2].copy_from_slice(&spec.n_layer.to_le_bytes());
    out[at::N_HEAD..at::N_HEAD + 2].copy_from_slice(&spec.n_head.to_le_bytes());
    out[at::N_INNER..at::N_INNER + 4].copy_from_slice(&spec.n_inner.to_le_bytes());
    out[at::QUANT_KIND..at::QUANT_KIND + 2].copy_from_slice(&spec.quant_kind.to_le_bytes());
    out[at::FLAGS..at::FLAGS + 2].copy_from_slice(&spec.flags.to_le_bytes());
    out[at::BOS_ID..at::BOS_ID + 4].copy_from_slice(&spec.bos_id.to_le_bytes());
    out[at::UNK_ID..at::UNK_ID + 4].copy_from_slice(&spec.unk_id.to_le_bytes());
    out[at::N_KV_HEAD..at::N_KV_HEAD + 2].copy_from_slice(&spec.n_kv_head.to_le_bytes());
    out[at::ARCH_KIND..at::ARCH_KIND + 2].copy_from_slice(&ARCH_LLAMA.to_le_bytes());
    out[at::ROPE_THETA..at::ROPE_THETA + 4].copy_from_slice(&spec.rope_theta.to_le_bytes());
    out[at::RMS_NORM_EPS..at::RMS_NORM_EPS + 4].copy_from_slice(&spec.rms_norm_eps.to_le_bytes());
    out[at::SCORE_SCALE..at::SCORE_SCALE + 4].copy_from_slice(&spec.score_scale.to_le_bytes());

    let sec_desc = [(lbl_off, lbl_len), (tok_off, tok_len), (w_off, w_len)];
    for (idx, (off, len)) in sec_desc.iter().enumerate() {
        let base = SECTION_TABLE_OFFSET_V2 + idx * 16;
        out[base..base + 8].copy_from_slice(&off.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&len.to_le_bytes());
    }

    let sum = checksum(&out[at::CHECKSUM_START..]);
    out[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());

    parse_file(&out)?;
    Ok(out)
}

/// Encodes a [`LlamaModelSpec`] into a valid `.sohlm` v2 byte vector (`Q8_0` / `Q6_0`).
pub fn encode_sohlm_v2(spec: &LlamaModelSpec<'_>) -> Result<Vec<u8>, LmError> {
    encode_sohlm_llama_with_version(spec, FORMAT_VERSION_V2)
}

/// Encodes a [`LlamaModelSpec`] into a valid `.sohlm` v3 byte vector
/// (`Q8_0` / `Q6_0` / `Q4_0` / `Q5_0` / `Q4_Q5_HEAD`).
pub fn encode_sohlm_v3(spec: &LlamaModelSpec<'_>) -> Result<Vec<u8>, LmError> {
    encode_sohlm_llama_with_version(spec, FORMAT_VERSION_V3)
}
