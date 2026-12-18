//! `.sohlm` v1/v2/v3 GPT-2 and Llama weight-section validator and loader.

use super::cursor::WeightCursor;
use super::*;

pub(super) fn parse_weights_section(
    buf: &[u8],
    start: usize,
    end: usize,
    header: &Header,
) -> Result<ModelWeights, LmError> {
    let v = header.vocab_size as usize;
    let c = header.n_embd as usize;
    let i_dim = header.n_inner as usize;
    let qk = header.quant_kind;
    let (head_qk, layer_qk) = if qk == QUANT_Q4_Q5_HEAD {
        (QUANT_Q5_0, QUANT_Q4_0)
    } else {
        (qk, qk)
    };
    let mut cur = WeightCursor::new(buf, start, end);

    if header.arch_kind == ARCH_LLAMA {
        let head_dim = c / usize::from(header.n_head);
        let kv_dim = usize::from(header.n_kv_head) * head_dim;
        let align = 8usize;

        let embed_tokens = cur.read_quant_matrix(v, c, head_qk, align)?;
        let mut layers = Vec::with_capacity(header.n_layer as usize);
        for _ in 0..header.n_layer {
            let input_layernorm_weight = cur.read_f32_vec(c, align)?;
            let q_proj = cur.read_quant_matrix(c, c, layer_qk, align)?;
            let k_proj = cur.read_quant_matrix(kv_dim, c, layer_qk, align)?;
            let v_proj = cur.read_quant_matrix(kv_dim, c, layer_qk, align)?;
            let o_proj = cur.read_quant_matrix(c, c, layer_qk, align)?;
            let post_attention_layernorm_weight = cur.read_f32_vec(c, align)?;
            let gate_proj = cur.read_quant_matrix(i_dim, c, layer_qk, align)?;
            let up_proj = cur.read_quant_matrix(i_dim, c, layer_qk, align)?;
            let down_proj = cur.read_quant_matrix(c, i_dim, layer_qk, align)?;
            layers.push(LlamaLayerWeights {
                input_layernorm_weight,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                post_attention_layernorm_weight,
                gate_proj,
                up_proj,
                down_proj,
            });
        }
        let norm_weight = cur.read_f32_vec(c, align)?;
        let lm_head = if header.untied_lm_head() {
            Some(cur.read_quant_matrix(v, c, head_qk, align)?)
        } else {
            None
        };

        if cur.pos != end {
            return Err(LmError::BadWeights);
        }

        return Ok(ModelWeights::Llama(LlamaWeights {
            embed_tokens,
            layers,
            norm_weight,
            lm_head,
        }));
    }

    let p = header.n_positions as usize;
    let c3 = c.checked_mul(3).ok_or(LmError::BadWeights)?;
    let mat_align = if header.version >= FORMAT_VERSION_V2 {
        8usize
    } else {
        4usize
    };
    let vec_align = if header.version >= FORMAT_VERSION_V2 {
        8usize
    } else {
        1usize
    };

    let wte = cur.read_quant_matrix(v, c, head_qk, mat_align)?;
    let wpe_f16 = header.wpe_f16();
    let wpe_offset = cur.read_wpe(p, c, wpe_f16, mat_align)?;

    let mut layers = Vec::with_capacity(header.n_layer as usize);
    for _ in 0..header.n_layer {
        let ln_1_weight = cur.read_f32_vec(c, vec_align)?;
        let ln_1_bias = cur.read_f32_vec(c, vec_align)?;
        let c_attn_weight = cur.read_quant_matrix(c3, c, layer_qk, mat_align)?;
        let c_attn_bias = cur.read_f32_vec(c3, vec_align)?;
        let c_proj_weight = cur.read_quant_matrix(c, c, layer_qk, mat_align)?;
        let c_proj_bias = cur.read_f32_vec(c, vec_align)?;
        let ln_2_weight = cur.read_f32_vec(c, vec_align)?;
        let ln_2_bias = cur.read_f32_vec(c, vec_align)?;
        let c_fc_weight = cur.read_quant_matrix(i_dim, c, layer_qk, mat_align)?;
        let c_fc_bias = cur.read_f32_vec(i_dim, vec_align)?;
        let mlp_proj_weight = cur.read_quant_matrix(c, i_dim, layer_qk, mat_align)?;
        let mlp_proj_bias = cur.read_f32_vec(c, vec_align)?;
        layers.push(LayerWeights {
            ln_1_weight,
            ln_1_bias,
            c_attn_weight,
            c_attn_bias,
            c_proj_weight,
            c_proj_bias,
            ln_2_weight,
            ln_2_bias,
            c_fc_weight,
            c_fc_bias,
            mlp_proj_weight,
            mlp_proj_bias,
        });
    }

    let ln_f_weight = cur.read_f32_vec(c, vec_align)?;
    let ln_f_bias = cur.read_f32_vec(c, vec_align)?;

    if cur.pos != end {
        return Err(LmError::BadWeights);
    }

    Ok(ModelWeights::Gpt2(Gpt2Weights {
        wte,
        wpe_offset,
        wpe_f16,
        layers,
        ln_f_weight,
        ln_f_bias,
    }))
}

// ---------------------------------------------------------------------------
