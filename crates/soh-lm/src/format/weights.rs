//! Zero-copy quantized weight matrix descriptors (`Q8_0`/`Q6_0`/`Q5_0`/`Q4_0`) and parsed `.sohlm` views.

use super::Header;

/// Zero-copy descriptor of a row-wise Q8_0 matrix `[rows, cols]` whose `i8`
/// weight bytes stay inside the model's single file buffer.
#[derive(Clone, Debug)]
pub(crate) struct Q8MatrixRef {
    pub scales: Vec<f32>,
    pub data_offset: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Q8MatrixRef {
    /// Returns the raw `i8` bytes (stored as `u8`) of rows `row_start..row_end`.
    #[inline]
    pub(crate) fn row_bytes<'a>(
        &self,
        buf: &'a [u8],
        row_start: usize,
        row_end: usize,
    ) -> &'a [u8] {
        let start = self.data_offset + row_start * self.cols;
        let end = self.data_offset + row_end * self.cols;
        &buf[start..end]
    }
}

/// Zero-copy descriptor of a block-32 symmetric Q6_0 matrix `[rows, cols]`
/// (`cols % 32 == 0`, 26 bytes per 32-element block) inside the file buffer.
#[derive(Clone, Debug)]
pub(crate) struct Q6MatrixRef {
    pub data_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
}

impl Q6MatrixRef {
    /// Returns the raw Q6_0 block bytes of rows `row_start..row_end`.
    #[inline]
    pub(crate) fn row_bytes<'a>(
        &self,
        buf: &'a [u8],
        row_start: usize,
        row_end: usize,
    ) -> &'a [u8] {
        let start = self.data_offset + row_start * self.row_bytes;
        let end = self.data_offset + row_end * self.row_bytes;
        &buf[start..end]
    }
}

/// Zero-copy descriptor of a block-32 symmetric Q4_0 matrix `[rows, cols]`
/// (`cols % 32 == 0`, 18 bytes per 32-element block: 2-byte `f16` scale +
/// 16 packed nibble bytes `(u[j] & 0x0F) | (u[j + 16] << 4)`, `w = (u - 8) * scale`).
#[derive(Clone, Debug)]
pub(crate) struct Q4MatrixRef {
    pub data_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
}

impl Q4MatrixRef {
    #[inline]
    pub(crate) fn row_bytes<'a>(
        &self,
        buf: &'a [u8],
        row_start: usize,
        row_end: usize,
    ) -> &'a [u8] {
        let start = self.data_offset + row_start * self.row_bytes;
        let end = self.data_offset + row_end * self.row_bytes;
        &buf[start..end]
    }
}

/// Zero-copy descriptor of a block-32 symmetric Q5_0 matrix `[rows, cols]`
/// (`cols % 32 == 0`, 22 bytes per 32-element block: 2-byte `f16` scale +
/// 4-byte `u32` high-bit mask + 16 packed low-nibble bytes, `w = (u - 16) * scale`).
#[derive(Clone, Debug)]
pub(crate) struct Q5MatrixRef {
    pub data_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
}

impl Q5MatrixRef {
    #[inline]
    pub(crate) fn row_bytes<'a>(
        &self,
        buf: &'a [u8],
        row_start: usize,
        row_end: usize,
    ) -> &'a [u8] {
        let start = self.data_offset + row_start * self.row_bytes;
        let end = self.data_offset + row_end * self.row_bytes;
        &buf[start..end]
    }
}

/// Zero-copy descriptor of a quantized weight matrix (`Q8_0`, `Q6_0`, `Q4_0`, or `Q5_0`).
#[derive(Clone, Debug)]
pub(crate) enum QuantMatrixRef {
    Q8(Q8MatrixRef),
    Q6(Q6MatrixRef),
    Q4(Q4MatrixRef),
    Q5(Q5MatrixRef),
}

impl QuantMatrixRef {
    #[inline]
    pub(crate) fn rows(&self) -> usize {
        match self {
            QuantMatrixRef::Q8(m) => m.rows,
            QuantMatrixRef::Q6(m) => m.rows,
            QuantMatrixRef::Q4(m) => m.rows,
            QuantMatrixRef::Q5(m) => m.rows,
        }
    }

    #[inline]
    pub(crate) fn cols(&self) -> usize {
        match self {
            QuantMatrixRef::Q8(m) => m.cols,
            QuantMatrixRef::Q6(m) => m.cols,
            QuantMatrixRef::Q4(m) => m.cols,
            QuantMatrixRef::Q5(m) => m.cols,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LayerWeights {
    pub ln_1_weight: Vec<f32>,
    pub ln_1_bias: Vec<f32>,
    pub c_attn_weight: QuantMatrixRef,
    pub c_attn_bias: Vec<f32>,
    pub c_proj_weight: QuantMatrixRef,
    pub c_proj_bias: Vec<f32>,
    pub ln_2_weight: Vec<f32>,
    pub ln_2_bias: Vec<f32>,
    pub c_fc_weight: QuantMatrixRef,
    pub c_fc_bias: Vec<f32>,
    pub mlp_proj_weight: QuantMatrixRef,
    pub mlp_proj_bias: Vec<f32>,
}

#[derive(Clone, Debug)]
pub(crate) struct Gpt2Weights {
    pub wte: QuantMatrixRef,
    pub wpe_offset: usize,
    pub wpe_f16: bool,
    pub layers: Vec<LayerWeights>,
    pub ln_f_weight: Vec<f32>,
    pub ln_f_bias: Vec<f32>,
}

#[derive(Clone, Debug)]
pub(crate) struct LlamaLayerWeights {
    pub input_layernorm_weight: Vec<f32>,
    pub q_proj: QuantMatrixRef,
    pub k_proj: QuantMatrixRef,
    pub v_proj: QuantMatrixRef,
    pub o_proj: QuantMatrixRef,
    pub post_attention_layernorm_weight: Vec<f32>,
    pub gate_proj: QuantMatrixRef,
    pub up_proj: QuantMatrixRef,
    pub down_proj: QuantMatrixRef,
}

#[derive(Clone, Debug)]
pub(crate) struct LlamaWeights {
    pub embed_tokens: QuantMatrixRef,
    pub layers: Vec<LlamaLayerWeights>,
    pub norm_weight: Vec<f32>,
    pub lm_head: Option<QuantMatrixRef>,
}

#[derive(Clone, Debug)]
pub(crate) enum ModelWeights {
    Gpt2(Gpt2Weights),
    Llama(LlamaWeights),
}

#[derive(Clone, Debug)]
pub(crate) struct RawPiece<'a> {
    pub id: u32,
    pub text: &'a str,
    pub piece_type: u8,
    pub score: f32,
}

pub(crate) struct ParsedFile<'a> {
    pub header: Header,
    pub label: &'a str,
    pub pieces: Vec<RawPiece<'a>>,
    pub charsmap: &'a [u8],
    pub weights: ModelWeights,
}
