//! Binary `.sohlm` v1 / v2 / v3 format parser, validator, and encoder.
//!
//! Layout (all little-endian):
//!
//! ```text
//! header v1 (64 bytes) / header v2 & v3 (80 bytes)
//!   0   8  magic "SOHLM\0\0\0"
//!   8   4  version (1, 2, or 3)
//!  12   4  header_size (64 for v1, 80 for v2/v3)
//!  16   8  file_size (exact total bytes)
//!  24   8  checksum of bytes [32..file_size)
//!  32   4  vocab_size
//!  36   4  n_positions
//!  40   4  n_embd
//!  44   2  n_layer
//!  46   2  n_head
//!  48   4  n_inner
//!  52   2  quant_kind (1 = Q8_0 row-wise i8 + f32 scale,
//!                      2 = Q6_0 block-32 symmetric 6-bit + f16 scale [v2/v3],
//!                      3 = Q4_0 block-32 symmetric 4-bit + f16 scale [v3],
//!                      4 = Q5_0 block-32 symmetric 5-bit + f16 scale [v3],
//!                      5 = Q4_Q5_HEAD Q4_0 blocks with Q5_0 embeddings/lm_head [v3])
//!  54   2  flags:
//!            bit0 = do_lower_case
//!            bit1 = add_dummy_prefix
//!            bit2 = remove_extra_whitespaces
//!            bit3 = escape_whitespaces
//!            bit4 = wpe_f16 (0 = F32, 1 = IEEE-754 F16)
//!            bit5 = byte_fallback (v2: Unigram 256-byte fallback pieces)
//!            bit6 = untied_lm_head (v2: separate lm_head matrix after final norm)
//!            bit7 = reading_conditioned (v2: dual-mode `<CLS>` reading `<SEP>` prefix trunk)
//!  56   4  bos_id
//!  60   4  unk_id
//!  --- v2 extension (bytes 64..80) ---
//!  64   2  n_kv_head (1 <= n_kv_head <= n_head, n_head % n_kv_head == 0)
//!  66   2  arch_kind (0 = GPT-2, 1 = Llama)
//!  68   4  rope_theta (f32, finite > 0)
//!  72   4  rms_norm_eps (f32, finite > 0)
//!  76   4  score_scale (f32, finite > 0)
//!
//! section table (48 bytes at offset header_size..header_size+48): 3 x (offset u64, length u64)
//!   0  label      ASCII printable text (1..=128 bytes)
//!   1  tokenizer  SentencePiece/Unigram pieces + scores + optional Darts charsmap
//!   2  weights    v1 GPT-2 weights (4-byte padded) or v2 GPT-2/Llama weights (8-byte aligned)
//! ```
//!
//! Every section starts at an 8-byte aligned offset >= `header_size + 48` and does not overlap
//! another section. All quantized weight matrices remain in-place inside the single
//! file buffer (`Vec<u8>`) so loading never duplicates the weight bytes.

use std::fmt;

pub const MAGIC: [u8; 8] = *b"SOHLM\0\0\0";
pub const FORMAT_VERSION: u32 = 1;
pub const FORMAT_VERSION_V2: u32 = 2;
pub const FORMAT_VERSION_V3: u32 = 3;
pub const HEADER_SIZE: usize = 64;
pub const HEADER_SIZE_V2: usize = 80;
pub const HEADER_SIZE_V3: usize = 80;
pub const SECTION_TABLE_OFFSET: usize = 64;
pub const SECTION_TABLE_OFFSET_V2: usize = 80;
pub const SECTION_COUNT: usize = 3;
pub const SECTION_TABLE_BYTES: usize = SECTION_COUNT * 16;
pub const FIRST_SECTION_MIN_OFFSET: usize = HEADER_SIZE + SECTION_TABLE_BYTES;
pub const FIRST_SECTION_MIN_OFFSET_V2: usize = HEADER_SIZE_V2 + SECTION_TABLE_BYTES;
pub const SECTION_ALIGNMENT: usize = 8;
pub const MAX_LABEL_BYTES: usize = 128;
pub const MAX_MODEL_BYTES: u64 = 512 * 1024 * 1024;

pub const QUANT_Q8_0: u16 = 1;
pub const QUANT_Q6_0: u16 = 2;
pub const QUANT_Q4_0: u16 = 3;
pub const QUANT_Q5_0: u16 = 4;
pub const QUANT_Q4_Q5_HEAD: u16 = 5;

pub const Q6_BLOCK_ELEMS: usize = 32;
pub const Q6_BLOCK_BYTES: usize = 26;
pub const Q4_BLOCK_ELEMS: usize = 32;
pub const Q4_BLOCK_BYTES: usize = 18;
pub const Q5_BLOCK_ELEMS: usize = 32;
pub const Q5_BLOCK_BYTES: usize = 22;

pub const ARCH_GPT2: u16 = 0;
pub const ARCH_LLAMA: u16 = 1;

pub const FLAG_DO_LOWER_CASE: u16 = 1 << 0;
pub const FLAG_ADD_DUMMY_PREFIX: u16 = 1 << 1;
pub const FLAG_REMOVE_EXTRA_WHITESPACES: u16 = 1 << 2;
pub const FLAG_ESCAPE_WHITESPACES: u16 = 1 << 3;
pub const FLAG_WPE_F16: u16 = 1 << 4;
pub const FLAG_BYTE_FALLBACK: u16 = 1 << 5;
pub const FLAG_UNTIED_LM_HEAD: u16 = 1 << 6;
pub const FLAG_READING_CONDITIONED: u16 = 1 << 7;
pub const READING_PREFIX_START_ID: u32 = 5;
pub const READING_PREFIX_END_ID: u32 = 6;
pub const KNOWN_FLAGS_V1: u16 = FLAG_DO_LOWER_CASE
    | FLAG_ADD_DUMMY_PREFIX
    | FLAG_REMOVE_EXTRA_WHITESPACES
    | FLAG_ESCAPE_WHITESPACES
    | FLAG_WPE_F16;
pub const KNOWN_FLAGS: u16 =
    KNOWN_FLAGS_V1 | FLAG_BYTE_FALLBACK | FLAG_UNTIED_LM_HEAD | FLAG_READING_CONDITIONED;

pub const MAX_VOCAB_SIZE: u32 = 262_144;
pub const MAX_POSITIONS: u32 = 4_096;
pub const MAX_EMBD: u32 = 4_096;
pub const MAX_LAYER: u16 = 64;
pub const MAX_INNER: u32 = 16_384;

pub const PIECE_RECORD_BYTES: usize = 12;
pub const PIECE_TYPE_NORMAL: u8 = 1;
pub const PIECE_TYPE_UNKNOWN: u8 = 2;
pub const PIECE_TYPE_CONTROL: u8 = 3;
pub const PIECE_TYPE_USER_DEFINED: u8 = 4;
pub const PIECE_TYPE_UNUSED: u8 = 5;
pub const PIECE_TYPE_BYTE: u8 = 6;

mod at {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 8;
    pub const HEADER_SIZE: usize = 12;
    pub const FILE_SIZE: usize = 16;
    pub const CHECKSUM: usize = 24;
    pub const CHECKSUM_START: usize = 32;
    pub const VOCAB_SIZE: usize = 32;
    pub const N_POSITIONS: usize = 36;
    pub const N_EMBD: usize = 40;
    pub const N_LAYER: usize = 44;
    pub const N_HEAD: usize = 46;
    pub const N_INNER: usize = 48;
    pub const QUANT_KIND: usize = 52;
    pub const FLAGS: usize = 54;
    pub const BOS_ID: usize = 56;
    pub const UNK_ID: usize = 60;
    // v2 extension (bytes 64..80)
    pub const N_KV_HEAD: usize = 64;
    pub const ARCH_KIND: usize = 66;
    pub const ROPE_THETA: usize = 68;
    pub const RMS_NORM_EPS: usize = 72;
    pub const SCORE_SCALE: usize = 76;
}

/// Errors produced when opening or validating a `.sohlm` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LmError {
    Io,
    TooSmall,
    TooLarge,
    BadMagic,
    UnsupportedVersion(u32),
    BadHeader,
    SizeMismatch,
    BadChecksum,
    BadSection,
    BadLabel,
    BadTokenizer,
    BadWeights,
}

impl fmt::Display for LmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            LmError::Io => "could not read model file",
            LmError::TooSmall => "model file is smaller than header",
            LmError::TooLarge => "model file exceeds size limit",
            LmError::BadMagic => "model file has wrong magic bytes",
            LmError::UnsupportedVersion(v) => return write!(f, "unsupported .sohlm version {v}"),
            LmError::BadHeader => "model header contains invalid parameters",
            LmError::SizeMismatch => "model file size does not match header",
            LmError::BadChecksum => "model checksum mismatch",
            LmError::BadSection => "model section table is invalid",
            LmError::BadLabel => "model label is empty, overlong, or non-ASCII",
            LmError::BadTokenizer => "model tokenizer section is invalid",
            LmError::BadWeights => "model weights section is invalid",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for LmError {}

/// Metadata parsed from the `.sohlm` v1 (64-byte) or v2 (80-byte) header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Header {
    pub version: u32,
    pub file_size: u64,
    pub checksum: u64,
    pub vocab_size: u32,
    pub n_positions: u32,
    pub n_embd: u32,
    pub n_layer: u16,
    pub n_head: u16,
    pub n_inner: u32,
    pub quant_kind: u16,
    pub flags: u16,
    pub bos_id: u32,
    pub unk_id: u32,
    pub n_kv_head: u16,
    pub arch_kind: u16,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub score_scale: f32,
}

impl Header {
    pub const fn do_lower_case(&self) -> bool {
        self.flags & FLAG_DO_LOWER_CASE != 0
    }

    pub const fn add_dummy_prefix(&self) -> bool {
        self.flags & FLAG_ADD_DUMMY_PREFIX != 0
    }

    pub const fn remove_extra_whitespaces(&self) -> bool {
        self.flags & FLAG_REMOVE_EXTRA_WHITESPACES != 0
    }

    pub const fn escape_whitespaces(&self) -> bool {
        self.flags & FLAG_ESCAPE_WHITESPACES != 0
    }

    pub const fn wpe_f16(&self) -> bool {
        self.flags & FLAG_WPE_F16 != 0
    }

    pub const fn byte_fallback(&self) -> bool {
        self.flags & FLAG_BYTE_FALLBACK != 0
    }

    pub const fn untied_lm_head(&self) -> bool {
        self.flags & FLAG_UNTIED_LM_HEAD != 0
    }

    pub const fn reading_conditioned(&self) -> bool {
        self.flags & FLAG_READING_CONDITIONED != 0
    }

    pub const fn header_size(&self) -> usize {
        if self.version >= FORMAT_VERSION_V2 {
            HEADER_SIZE_V2
        } else {
            HEADER_SIZE
        }
    }

    pub const fn section_table_offset(&self) -> usize {
        self.header_size()
    }

    pub const fn first_section_min_offset(&self) -> usize {
        self.header_size() + SECTION_TABLE_BYTES
    }
}

/// Public summary of a loaded `.sohlm` model.
#[derive(Clone, Debug, PartialEq)]
pub struct LmInfo {
    pub version: u32,
    pub file_size: u64,
    pub vocab_size: u32,
    pub n_positions: u32,
    pub n_embd: u32,
    pub n_layer: u16,
    pub n_head: u16,
    pub n_kv_head: u16,
    pub n_inner: u32,
    pub quant_kind: u16,
    pub arch_kind: u16,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub score_scale: f32,
    pub bos_id: u32,
    pub unk_id: u32,
    pub do_lower_case: bool,
    pub add_dummy_prefix: bool,
    pub wpe_f16: bool,
    pub byte_fallback: bool,
    pub untied_lm_head: bool,
    pub reading_conditioned: bool,
}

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

/// Inspects the first 64 bytes of a `.sohlm` image and returns the expected
/// header size (`64` for v1, `80` for v2), validating magic, version, and
/// `header_size`. Used by [`crate::SohLm::open`] before reading the v2 tail.
pub(crate) fn inspect_header_prefix(bytes: &[u8]) -> Result<(u32, usize), LmError> {
    if bytes.len() < HEADER_SIZE {
        return Err(LmError::TooSmall);
    }
    if bytes[at::MAGIC..at::MAGIC + 8] != MAGIC {
        return Err(LmError::BadMagic);
    }
    let version = u32_at(bytes, at::VERSION).ok_or(LmError::BadHeader)?;
    let expected_header_size = match version {
        FORMAT_VERSION => HEADER_SIZE,
        FORMAT_VERSION_V2 | FORMAT_VERSION_V3 => HEADER_SIZE_V2,
        other => return Err(LmError::UnsupportedVersion(other)),
    };
    let header_size = u32_at(bytes, at::HEADER_SIZE).ok_or(LmError::BadHeader)?;
    if header_size as usize != expected_header_size {
        return Err(LmError::BadHeader);
    }
    Ok((version, expected_header_size))
}

/// Validates the `.sohlm` v1 (64-byte) or v2 (80-byte) header without reading
/// the rest of the file.
pub fn parse_header(bytes: &[u8]) -> Result<Header, LmError> {
    let (version, expected_header_size) = inspect_header_prefix(bytes)?;
    if bytes.len() < expected_header_size {
        return Err(LmError::TooSmall);
    }
    let min_first_section = expected_header_size + SECTION_TABLE_BYTES;
    let file_size = u64_at(bytes, at::FILE_SIZE).ok_or(LmError::BadHeader)?;
    if file_size < min_first_section as u64 {
        return Err(LmError::BadHeader);
    }
    if file_size > MAX_MODEL_BYTES {
        return Err(LmError::TooLarge);
    }
    let saved_checksum = u64_at(bytes, at::CHECKSUM).ok_or(LmError::BadHeader)?;
    let vocab_size = u32_at(bytes, at::VOCAB_SIZE).ok_or(LmError::BadHeader)?;
    let n_positions = u32_at(bytes, at::N_POSITIONS).ok_or(LmError::BadHeader)?;
    let n_embd = u32_at(bytes, at::N_EMBD).ok_or(LmError::BadHeader)?;
    let n_layer = u16_at(bytes, at::N_LAYER).ok_or(LmError::BadHeader)?;
    let n_head = u16_at(bytes, at::N_HEAD).ok_or(LmError::BadHeader)?;
    let n_inner = u32_at(bytes, at::N_INNER).ok_or(LmError::BadHeader)?;
    let quant_kind = u16_at(bytes, at::QUANT_KIND).ok_or(LmError::BadHeader)?;
    let flags = u16_at(bytes, at::FLAGS).ok_or(LmError::BadHeader)?;
    let bos_id = u32_at(bytes, at::BOS_ID).ok_or(LmError::BadHeader)?;
    let unk_id = u32_at(bytes, at::UNK_ID).ok_or(LmError::BadHeader)?;

    if vocab_size == 0
        || vocab_size > MAX_VOCAB_SIZE
        || n_positions == 0
        || n_positions > MAX_POSITIONS
        || n_embd == 0
        || n_embd > MAX_EMBD
        || n_layer == 0
        || n_layer > MAX_LAYER
        || n_head == 0
        || !n_embd.is_multiple_of(u32::from(n_head))
        || n_inner == 0
        || n_inner > MAX_INNER
        || bos_id >= vocab_size
        || unk_id >= vocab_size
    {
        return Err(LmError::BadHeader);
    }

    let (n_kv_head, arch_kind, rope_theta, rms_norm_eps, score_scale) = if version == FORMAT_VERSION
    {
        if quant_kind != QUANT_Q8_0 || (flags & !KNOWN_FLAGS_V1) != 0 {
            return Err(LmError::BadHeader);
        }
        (n_head, ARCH_GPT2, 10_000.0f32, 1e-5f32, 1.0f32)
    } else {
        let valid_qk = if version == FORMAT_VERSION_V2 {
            matches!(quant_kind, QUANT_Q8_0 | QUANT_Q6_0)
        } else {
            matches!(
                quant_kind,
                QUANT_Q8_0 | QUANT_Q6_0 | QUANT_Q4_0 | QUANT_Q5_0 | QUANT_Q4_Q5_HEAD
            )
        };
        if !valid_qk || (flags & !KNOWN_FLAGS) != 0 {
            return Err(LmError::BadHeader);
        }
        let needs_block32 = matches!(
            quant_kind,
            QUANT_Q6_0 | QUANT_Q4_0 | QUANT_Q5_0 | QUANT_Q4_Q5_HEAD
        );
        if needs_block32 && (!n_embd.is_multiple_of(32) || !n_inner.is_multiple_of(32)) {
            return Err(LmError::BadHeader);
        }
        let n_kv_head = u16_at(bytes, at::N_KV_HEAD).ok_or(LmError::BadHeader)?;
        let arch_kind = u16_at(bytes, at::ARCH_KIND).ok_or(LmError::BadHeader)?;
        let rope_theta = f32_at(bytes, at::ROPE_THETA).ok_or(LmError::BadHeader)?;
        let rms_norm_eps = f32_at(bytes, at::RMS_NORM_EPS).ok_or(LmError::BadHeader)?;
        let score_scale = f32_at(bytes, at::SCORE_SCALE).ok_or(LmError::BadHeader)?;

        if n_kv_head == 0
            || n_kv_head > n_head
            || !n_head.is_multiple_of(n_kv_head)
            || (arch_kind != ARCH_GPT2 && arch_kind != ARCH_LLAMA)
            || !rope_theta.is_finite()
            || rope_theta <= 0.0
            || !rms_norm_eps.is_finite()
            || rms_norm_eps <= 0.0
            || !score_scale.is_finite()
            || score_scale <= 0.0
        {
            return Err(LmError::BadHeader);
        }
        if arch_kind == ARCH_LLAMA {
            let head_dim = n_embd / u32::from(n_head);
            if head_dim < 2 || !head_dim.is_multiple_of(2) {
                return Err(LmError::BadHeader);
            }
        } else if n_kv_head != n_head || (flags & FLAG_UNTIED_LM_HEAD) != 0 {
            return Err(LmError::BadHeader);
        }
        (n_kv_head, arch_kind, rope_theta, rms_norm_eps, score_scale)
    };

    Ok(Header {
        version,
        file_size,
        checksum: saved_checksum,
        vocab_size,
        n_positions,
        n_embd,
        n_layer,
        n_head,
        n_inner,
        quant_kind,
        flags,
        bos_id,
        unk_id,
        n_kv_head,
        arch_kind,
        rope_theta,
        rms_norm_eps,
        score_scale,
    })
}

/// Validates and parses an entire `.sohlm` image in memory. Never panics.
pub(crate) fn parse_file(bytes: &[u8]) -> Result<ParsedFile<'_>, LmError> {
    let header = parse_header(bytes)?;
    if bytes.len() as u64 != header.file_size {
        return Err(LmError::SizeMismatch);
    }
    let computed = checksum(&bytes[at::CHECKSUM_START..]);
    if computed != header.checksum {
        return Err(LmError::BadChecksum);
    }

    let section_table_offset = header.section_table_offset();
    let first_section_min_offset = header.first_section_min_offset();

    // Parse and validate 3 section descriptors: non-overlapping, 8-byte aligned, in bounds.
    let mut sections = [(0usize, 0usize); SECTION_COUNT];
    for (idx, slot) in sections.iter_mut().enumerate() {
        let base = section_table_offset + idx * 16;
        let off = u64_at(bytes, base).ok_or(LmError::BadSection)?;
        let len = u64_at(bytes, base + 8).ok_or(LmError::BadSection)?;
        let off = usize::try_from(off).map_err(|_| LmError::BadSection)?;
        let len = usize::try_from(len).map_err(|_| LmError::BadSection)?;
        let end = off.checked_add(len).ok_or(LmError::BadSection)?;
        if off < first_section_min_offset
            || !off.is_multiple_of(SECTION_ALIGNMENT)
            || end > bytes.len()
        {
            return Err(LmError::BadSection);
        }
        *slot = (off, end);
    }
    for i in 0..SECTION_COUNT {
        for j in (i + 1)..SECTION_COUNT {
            let (a0, a1) = sections[i];
            let (b0, b1) = sections[j];
            if a0 < b1 && b0 < a1 {
                return Err(LmError::BadSection);
            }
        }
    }

    // Section 0: ASCII printable label (1..=128 bytes).
    let (lbl_start, lbl_end) = sections[0];
    let lbl_bytes = &bytes[lbl_start..lbl_end];
    if lbl_bytes.is_empty()
        || lbl_bytes.len() > MAX_LABEL_BYTES
        || !lbl_bytes.iter().all(|&b| (0x20..=0x7E).contains(&b))
    {
        return Err(LmError::BadLabel);
    }
    let label = core::str::from_utf8(lbl_bytes).map_err(|_| LmError::BadLabel)?;

    // Section 1: tokenizer.
    let (tok_start, tok_end) = sections[1];
    let tok_bytes = &bytes[tok_start..tok_end];
    let (pieces, charsmap) = parse_tokenizer_section(tok_bytes, header.vocab_size)?;
    if header.reading_conditioned() {
        let s_idx = READING_PREFIX_START_ID as usize;
        let e_idx = READING_PREFIX_END_ID as usize;
        if pieces.len() <= e_idx
            || pieces[s_idx].piece_type != PIECE_TYPE_CONTROL
            || pieces[e_idx].piece_type != PIECE_TYPE_CONTROL
        {
            return Err(LmError::BadTokenizer);
        }
    }

    // Section 2: weights.
    let (w_start, w_end) = sections[2];
    let weights = parse_weights_section(bytes, w_start, w_end, &header)?;

    Ok(ParsedFile {
        header,
        label,
        pieces,
        charsmap,
        weights,
    })
}

fn align_up(offset: usize, align: usize) -> Option<usize> {
    let rem = offset % align;
    if rem == 0 {
        Some(offset)
    } else {
        offset.checked_add(align - rem)
    }
}

fn parse_tokenizer_section<'a>(
    sec: &'a [u8],
    vocab_size: u32,
) -> Result<(Vec<RawPiece<'a>>, &'a [u8]), LmError> {
    if sec.len() < 16 {
        return Err(LmError::BadTokenizer);
    }
    let vocab_count = u32_at(sec, 0).ok_or(LmError::BadTokenizer)?;
    let normalizer_len = u32_at(sec, 4).ok_or(LmError::BadTokenizer)? as usize;
    let piece_pool_len = u32_at(sec, 8).ok_or(LmError::BadTokenizer)? as usize;
    let reserved = u32_at(sec, 12).ok_or(LmError::BadTokenizer)?;
    if vocab_count != vocab_size || reserved != 0 {
        return Err(LmError::BadTokenizer);
    }
    let records_bytes = (vocab_count as usize)
        .checked_mul(PIECE_RECORD_BYTES)
        .ok_or(LmError::BadTokenizer)?;
    let pool_start = 16usize
        .checked_add(records_bytes)
        .ok_or(LmError::BadTokenizer)?;
    let pool_end = pool_start
        .checked_add(piece_pool_len)
        .ok_or(LmError::BadTokenizer)?;
    let norm_start = align_up(pool_end, 4).ok_or(LmError::BadTokenizer)?;
    let norm_end = norm_start
        .checked_add(normalizer_len)
        .ok_or(LmError::BadTokenizer)?;
    if norm_end != sec.len() {
        return Err(LmError::BadTokenizer);
    }
    if sec[pool_end..norm_start].iter().any(|&b| b != 0) {
        return Err(LmError::BadTokenizer);
    }
    let pool = &sec[pool_start..pool_end];
    let mut pieces = Vec::with_capacity(vocab_count as usize);
    for id in 0..vocab_count {
        let rec = 16 + (id as usize) * PIECE_RECORD_BYTES;
        let off = u32_at(sec, rec).ok_or(LmError::BadTokenizer)? as usize;
        let len = u16_at(sec, rec + 4).ok_or(LmError::BadTokenizer)? as usize;
        let piece_type = *sec.get(rec + 6).ok_or(LmError::BadTokenizer)?;
        let pad = *sec.get(rec + 7).ok_or(LmError::BadTokenizer)?;
        let score = f32_at(sec, rec + 8).ok_or(LmError::BadTokenizer)?;
        if pad != 0 || !score.is_finite() || !(1..=6).contains(&piece_type) {
            return Err(LmError::BadTokenizer);
        }
        let end = off.checked_add(len).ok_or(LmError::BadTokenizer)?;
        let slice = pool.get(off..end).ok_or(LmError::BadTokenizer)?;
        let text = core::str::from_utf8(slice).map_err(|_| LmError::BadTokenizer)?;
        pieces.push(RawPiece {
            id,
            text,
            piece_type,
            score,
        });
    }
    let charsmap = &sec[norm_start..norm_end];
    Ok((pieces, charsmap))
}

struct WeightCursor<'a> {
    buf: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> WeightCursor<'a> {
    fn new(buf: &'a [u8], start: usize, end: usize) -> Self {
        Self {
            buf,
            pos: start,
            end,
        }
    }

    fn read_f32_vec(&mut self, count: usize, pad_align: usize) -> Result<Vec<f32>, LmError> {
        let nbytes = count.checked_mul(4).ok_or(LmError::BadWeights)?;
        let next = self.pos.checked_add(nbytes).ok_or(LmError::BadWeights)?;
        let padded_end = align_up(next, pad_align).ok_or(LmError::BadWeights)?;
        if padded_end > self.end {
            return Err(LmError::BadWeights);
        }
        let slice = &self.buf[self.pos..next];
        let mut out = Vec::with_capacity(count);
        for &chunk in slice.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            if !v.is_finite() {
                return Err(LmError::BadWeights);
            }
            out.push(v);
        }
        if self.buf[next..padded_end].iter().any(|&b| b != 0) {
            return Err(LmError::BadWeights);
        }
        self.pos = padded_end;
        Ok(out)
    }

    fn read_q8_matrix(
        &mut self,
        rows: usize,
        cols: usize,
        pad_align: usize,
    ) -> Result<Q8MatrixRef, LmError> {
        let scales = self.read_f32_vec(rows, 1)?;
        if scales.iter().any(|&s| s < 0.0) {
            return Err(LmError::BadWeights);
        }
        let elem_count = rows.checked_mul(cols).ok_or(LmError::BadWeights)?;
        let data_offset = self.pos;
        let data_end = data_offset
            .checked_add(elem_count)
            .ok_or(LmError::BadWeights)?;
        let padded_end = align_up(data_end, pad_align).ok_or(LmError::BadWeights)?;
        if padded_end > self.end {
            return Err(LmError::BadWeights);
        }
        if self.buf[data_end..padded_end].iter().any(|&b| b != 0) {
            return Err(LmError::BadWeights);
        }
        self.pos = padded_end;
        Ok(Q8MatrixRef {
            scales,
            data_offset,
            rows,
            cols,
        })
    }

    fn read_q6_matrix(
        &mut self,
        rows: usize,
        cols: usize,
        pad_align: usize,
    ) -> Result<Q6MatrixRef, LmError> {
        if cols == 0 || !cols.is_multiple_of(Q6_BLOCK_ELEMS) {
            return Err(LmError::BadWeights);
        }
        let blocks_per_row = cols / Q6_BLOCK_ELEMS;
        let row_bytes = blocks_per_row
            .checked_mul(Q6_BLOCK_BYTES)
            .ok_or(LmError::BadWeights)?;
        let total_bytes = rows.checked_mul(row_bytes).ok_or(LmError::BadWeights)?;
        let data_offset = self.pos;
        let data_end = data_offset
            .checked_add(total_bytes)
            .ok_or(LmError::BadWeights)?;
        let padded_end = align_up(data_end, pad_align).ok_or(LmError::BadWeights)?;
        if padded_end > self.end {
            return Err(LmError::BadWeights);
        }
        // Validate every block's f16 scale is finite and non-negative.
        let raw = &self.buf[data_offset..data_end];
        let (blocks, rem) = raw.as_chunks::<Q6_BLOCK_BYTES>();
        if !rem.is_empty() {
            return Err(LmError::BadWeights);
        }
        for blk in blocks {
            // IEEE-754 binary16 `0x0000..=0x7BFF` covers every finite, non-negative scale
            // (rejecting `-0.0` [`0x8000`], negative values, `+-Inf`, and `NaN`, matching
            // branchless NEON `(bits + 0x1C000) << 13` decoding).
            if u16::from_le_bytes([blk[0], blk[1]]) > 0x7BFF {
                return Err(LmError::BadWeights);
            }
        }
        if self.buf[data_end..padded_end].iter().any(|&b| b != 0) {
            return Err(LmError::BadWeights);
        }
        self.pos = padded_end;
        Ok(Q6MatrixRef {
            data_offset,
            rows,
            cols,
            row_bytes,
        })
    }

    fn read_q4_matrix(
        &mut self,
        rows: usize,
        cols: usize,
        pad_align: usize,
    ) -> Result<Q4MatrixRef, LmError> {
        if cols == 0 || !cols.is_multiple_of(Q4_BLOCK_ELEMS) {
            return Err(LmError::BadWeights);
        }
        let blocks_per_row = cols / Q4_BLOCK_ELEMS;
        let row_bytes = blocks_per_row
            .checked_mul(Q4_BLOCK_BYTES)
            .ok_or(LmError::BadWeights)?;
        let total_bytes = rows.checked_mul(row_bytes).ok_or(LmError::BadWeights)?;
        let data_offset = self.pos;
        let data_end = data_offset
            .checked_add(total_bytes)
            .ok_or(LmError::BadWeights)?;
        let padded_end = align_up(data_end, pad_align).ok_or(LmError::BadWeights)?;
        if padded_end > self.end {
            return Err(LmError::BadWeights);
        }
        let raw = &self.buf[data_offset..data_end];
        let (blocks, rem) = raw.as_chunks::<Q4_BLOCK_BYTES>();
        if !rem.is_empty() {
            return Err(LmError::BadWeights);
        }
        for blk in blocks {
            // IEEE-754 binary16 `0x0000..=0x7BFF` covers every finite, non-negative scale
            // (rejecting `-0.0` [`0x8000`], negative values, `+-Inf`, and `NaN`, matching
            // branchless NEON `(bits + 0x1C000) << 13` decoding).
            if u16::from_le_bytes([blk[0], blk[1]]) > 0x7BFF {
                return Err(LmError::BadWeights);
            }
        }
        if self.buf[data_end..padded_end].iter().any(|&b| b != 0) {
            return Err(LmError::BadWeights);
        }
        self.pos = padded_end;
        Ok(Q4MatrixRef {
            data_offset,
            rows,
            cols,
            row_bytes,
        })
    }

    fn read_q5_matrix(
        &mut self,
        rows: usize,
        cols: usize,
        pad_align: usize,
    ) -> Result<Q5MatrixRef, LmError> {
        if cols == 0 || !cols.is_multiple_of(Q5_BLOCK_ELEMS) {
            return Err(LmError::BadWeights);
        }
        let blocks_per_row = cols / Q5_BLOCK_ELEMS;
        let row_bytes = blocks_per_row
            .checked_mul(Q5_BLOCK_BYTES)
            .ok_or(LmError::BadWeights)?;
        let total_bytes = rows.checked_mul(row_bytes).ok_or(LmError::BadWeights)?;
        let data_offset = self.pos;
        let data_end = data_offset
            .checked_add(total_bytes)
            .ok_or(LmError::BadWeights)?;
        let padded_end = align_up(data_end, pad_align).ok_or(LmError::BadWeights)?;
        if padded_end > self.end {
            return Err(LmError::BadWeights);
        }
        let raw = &self.buf[data_offset..data_end];
        let (blocks, rem) = raw.as_chunks::<Q5_BLOCK_BYTES>();
        if !rem.is_empty() {
            return Err(LmError::BadWeights);
        }
        for blk in blocks {
            // IEEE-754 binary16 `0x0000..=0x7BFF` covers every finite, non-negative scale
            // (rejecting `-0.0` [`0x8000`], negative values, `+-Inf`, and `NaN`, matching
            // branchless NEON `(bits + 0x1C000) << 13` decoding).
            if u16::from_le_bytes([blk[0], blk[1]]) > 0x7BFF {
                return Err(LmError::BadWeights);
            }
        }
        if self.buf[data_end..padded_end].iter().any(|&b| b != 0) {
            return Err(LmError::BadWeights);
        }
        self.pos = padded_end;
        Ok(Q5MatrixRef {
            data_offset,
            rows,
            cols,
            row_bytes,
        })
    }

    fn read_quant_matrix(
        &mut self,
        rows: usize,
        cols: usize,
        quant_kind: u16,
        pad_align: usize,
    ) -> Result<QuantMatrixRef, LmError> {
        match quant_kind {
            QUANT_Q8_0 => self
                .read_q8_matrix(rows, cols, pad_align)
                .map(QuantMatrixRef::Q8),
            QUANT_Q6_0 => self
                .read_q6_matrix(rows, cols, pad_align)
                .map(QuantMatrixRef::Q6),
            QUANT_Q4_0 => self
                .read_q4_matrix(rows, cols, pad_align)
                .map(QuantMatrixRef::Q4),
            QUANT_Q5_0 => self
                .read_q5_matrix(rows, cols, pad_align)
                .map(QuantMatrixRef::Q5),
            _ => Err(LmError::BadWeights),
        }
    }

    fn read_wpe(
        &mut self,
        rows: usize,
        cols: usize,
        is_f16: bool,
        pad_align: usize,
    ) -> Result<usize, LmError> {
        let count = rows.checked_mul(cols).ok_or(LmError::BadWeights)?;
        let offset = self.pos;
        if is_f16 {
            let nbytes = count.checked_mul(2).ok_or(LmError::BadWeights)?;
            let data_end = offset.checked_add(nbytes).ok_or(LmError::BadWeights)?;
            let padded_end = align_up(data_end, pad_align).ok_or(LmError::BadWeights)?;
            if padded_end > self.end {
                return Err(LmError::BadWeights);
            }
            for &chunk in self.buf[offset..data_end].as_chunks::<2>().0 {
                let v = f16_to_f32(u16::from_le_bytes(chunk));
                if !v.is_finite() {
                    return Err(LmError::BadWeights);
                }
            }
            if self.buf[data_end..padded_end].iter().any(|&b| b != 0) {
                return Err(LmError::BadWeights);
            }
            self.pos = padded_end;
        } else {
            let nbytes = count.checked_mul(4).ok_or(LmError::BadWeights)?;
            let data_end = offset.checked_add(nbytes).ok_or(LmError::BadWeights)?;
            let padded_end = align_up(data_end, pad_align).ok_or(LmError::BadWeights)?;
            if padded_end > self.end {
                return Err(LmError::BadWeights);
            }
            for &chunk in self.buf[offset..data_end].as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                if !v.is_finite() {
                    return Err(LmError::BadWeights);
                }
            }
            if self.buf[data_end..padded_end].iter().any(|&b| b != 0) {
                return Err(LmError::BadWeights);
            }
            self.pos = padded_end;
        }
        Ok(offset)
    }
}

fn parse_weights_section(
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
// Synthetic / test encoder (lets unit and FFI tests create valid `.sohlm`
// images in memory or temp files without touching third-party weights).
// ---------------------------------------------------------------------------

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

fn push_pad(out: &mut Vec<u8>, align: usize) {
    let rem = out.len() % align;
    if rem != 0 {
        out.resize(out.len() + (align - rem), 0);
    }
}

fn push_f32_slice(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_q8_matrix(out: &mut Vec<u8>, mat: &[f32], rows: usize, cols: usize, pad_align: usize) {
    assert_eq!(mat.len(), rows * cols);
    let mut scales = Vec::with_capacity(rows);
    let mut qdata = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        scales.push(scale);
        if scale == 0.0 {
            qdata.resize(qdata.len() + cols, 0u8);
        } else {
            let inv = 1.0 / scale;
            for &x in row {
                let q = (x * inv).round().clamp(-127.0, 127.0) as i8;
                qdata.push(q as u8);
            }
        }
    }
    push_f32_slice(out, &scales);
    out.extend_from_slice(&qdata);
    push_pad(out, pad_align);
}

/// Encodes a row-major `f32` matrix `[rows, cols]` (`cols % 32 == 0`) into
/// block-32 symmetric Q6_0 format (26 bytes per 32-element block) with trailing
/// `pad_align`-byte zero padding.
pub(crate) fn push_q6_matrix(
    out: &mut Vec<u8>,
    mat: &[f32],
    rows: usize,
    cols: usize,
    pad_align: usize,
) {
    assert_eq!(mat.len(), rows * cols);
    assert!(cols > 0 && cols.is_multiple_of(Q6_BLOCK_ELEMS));
    let n_blocks = cols / Q6_BLOCK_ELEMS;
    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        for b in 0..n_blocks {
            let blk = &row[b * Q6_BLOCK_ELEMS..(b + 1) * Q6_BLOCK_ELEMS];
            let max_abs = blk.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
            let scale_raw = if max_abs == 0.0 { 0.0 } else { max_abs / 31.0 };
            let scale_f16 = f32_to_f16(scale_raw);
            let scale = f16_to_f32(scale_f16);
            out.extend_from_slice(&scale_f16.to_le_bytes());

            let mut uvals = [32u8; Q6_BLOCK_ELEMS];
            if scale > 0.0 {
                let inv = 1.0 / scale;
                for (dst, &x) in uvals.iter_mut().zip(blk.iter()) {
                    let q = (x * inv).round().clamp(-31.0, 31.0) as i32;
                    *dst = (q + 32) as u8;
                }
            }
            for q in 0..8 {
                let u0 = uvals[q * 4];
                let u1 = uvals[q * 4 + 1];
                let u2 = uvals[q * 4 + 2];
                let u3 = uvals[q * 4 + 3];
                let b0 = (u0 & 0x3F) | ((u1 & 0x03) << 6);
                let b1 = ((u1 >> 2) & 0x0F) | ((u2 & 0x0F) << 4);
                let b2 = ((u2 >> 4) & 0x03) | ((u3 & 0x3F) << 2);
                out.push(b0);
                out.push(b1);
                out.push(b2);
            }
        }
    }
    push_pad(out, pad_align);
}

/// Encodes a row-major `f32` matrix `[rows, cols]` (`cols % 32 == 0`) into
/// block-32 symmetric Q4_0 format (`[-8, 7]`, 18 bytes per 32-element block)
/// with trailing `pad_align`-byte zero padding.
pub(crate) fn push_q4_matrix(
    out: &mut Vec<u8>,
    mat: &[f32],
    rows: usize,
    cols: usize,
    pad_align: usize,
) {
    assert_eq!(mat.len(), rows * cols);
    assert!(cols > 0 && cols.is_multiple_of(Q4_BLOCK_ELEMS));
    let n_blocks = cols / Q4_BLOCK_ELEMS;
    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        for b in 0..n_blocks {
            let blk = &row[b * Q4_BLOCK_ELEMS..(b + 1) * Q4_BLOCK_ELEMS];
            let mut max_pos = 0.0f32;
            let mut max_neg = 0.0f32;
            for &x in blk {
                if x > max_pos {
                    max_pos = x;
                } else if -x > max_neg {
                    max_neg = -x;
                }
            }
            let scale_raw = (max_pos / 7.0).max(max_neg / 8.0);
            let scale_f16 = f32_to_f16(scale_raw);
            let scale = f16_to_f32(scale_f16);
            out.extend_from_slice(&scale_f16.to_le_bytes());

            let mut uvals = [8u8; Q4_BLOCK_ELEMS];
            if scale > 0.0 {
                let inv = 1.0 / scale;
                for (dst, &x) in uvals.iter_mut().zip(blk.iter()) {
                    let q = (x * inv).round().clamp(-8.0, 7.0) as i32;
                    *dst = (q + 8) as u8;
                }
            }
            for j in 0..16 {
                out.push((uvals[j] & 0x0F) | ((uvals[j + 16] & 0x0F) << 4));
            }
        }
    }
    push_pad(out, pad_align);
}

/// Encodes a row-major `f32` matrix `[rows, cols]` (`cols % 32 == 0`) into
/// block-32 symmetric Q5_0 format (`[-16, 15]`, 22 bytes per 32-element block)
/// with trailing `pad_align`-byte zero padding.
pub(crate) fn push_q5_matrix(
    out: &mut Vec<u8>,
    mat: &[f32],
    rows: usize,
    cols: usize,
    pad_align: usize,
) {
    assert_eq!(mat.len(), rows * cols);
    assert!(cols > 0 && cols.is_multiple_of(Q5_BLOCK_ELEMS));
    let n_blocks = cols / Q5_BLOCK_ELEMS;
    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        for b in 0..n_blocks {
            let blk = &row[b * Q5_BLOCK_ELEMS..(b + 1) * Q5_BLOCK_ELEMS];
            let mut max_pos = 0.0f32;
            let mut max_neg = 0.0f32;
            for &x in blk {
                if x > max_pos {
                    max_pos = x;
                } else if -x > max_neg {
                    max_neg = -x;
                }
            }
            let scale_raw = (max_pos / 15.0).max(max_neg / 16.0);
            let scale_f16 = f32_to_f16(scale_raw);
            let scale = f16_to_f32(scale_f16);
            out.extend_from_slice(&scale_f16.to_le_bytes());

            let mut uvals = [16u8; Q5_BLOCK_ELEMS];
            if scale > 0.0 {
                let inv = 1.0 / scale;
                for (dst, &x) in uvals.iter_mut().zip(blk.iter()) {
                    let q = (x * inv).round().clamp(-16.0, 15.0) as i32;
                    *dst = (q + 16) as u8;
                }
            }
            let mut qh = 0u32;
            let mut qs = [0u8; 16];
            for j in 0..16 {
                let u0 = uvals[j];
                let u1 = uvals[j + 16];
                if (u0 & 0x10) != 0 {
                    qh |= 1u32 << j;
                }
                if (u1 & 0x10) != 0 {
                    qh |= 1u32 << (j + 16);
                }
                qs[j] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
            }
            out.extend_from_slice(&qh.to_le_bytes());
            out.extend_from_slice(&qs);
        }
    }
    push_pad(out, pad_align);
}

fn push_quant_matrix(
    out: &mut Vec<u8>,
    mat: &[f32],
    rows: usize,
    cols: usize,
    quant_kind: u16,
    pad_align: usize,
) -> Result<(), LmError> {
    match quant_kind {
        QUANT_Q8_0 => {
            push_q8_matrix(out, mat, rows, cols, pad_align);
            Ok(())
        }
        QUANT_Q6_0 => {
            if cols == 0 || !cols.is_multiple_of(Q6_BLOCK_ELEMS) {
                return Err(LmError::BadWeights);
            }
            push_q6_matrix(out, mat, rows, cols, pad_align);
            Ok(())
        }
        QUANT_Q4_0 => {
            if cols == 0 || !cols.is_multiple_of(Q4_BLOCK_ELEMS) {
                return Err(LmError::BadWeights);
            }
            push_q4_matrix(out, mat, rows, cols, pad_align);
            Ok(())
        }
        QUANT_Q5_0 => {
            if cols == 0 || !cols.is_multiple_of(Q5_BLOCK_ELEMS) {
                return Err(LmError::BadWeights);
            }
            push_q5_matrix(out, mat, rows, cols, pad_align);
            Ok(())
        }
        _ => Err(LmError::BadHeader),
    }
}

fn build_tokenizer_section_bytes(
    vocab_size: u32,
    pieces: &[(String, u8, f32)],
    charsmap: &[u8],
) -> Result<Vec<u8>, LmError> {
    let mut piece_pool = Vec::new();
    let mut records = Vec::with_capacity(vocab_size as usize * PIECE_RECORD_BYTES);
    for (text, ptype, score) in pieces {
        let off = u32::try_from(piece_pool.len()).map_err(|_| LmError::BadTokenizer)?;
        let len = u16::try_from(text.len()).map_err(|_| LmError::BadTokenizer)?;
        piece_pool.extend_from_slice(text.as_bytes());
        records.extend_from_slice(&off.to_le_bytes());
        records.extend_from_slice(&len.to_le_bytes());
        records.push(*ptype);
        records.push(0);
        records.extend_from_slice(&score.to_le_bytes());
    }
    let mut tok_sec = Vec::new();
    tok_sec.extend_from_slice(&vocab_size.to_le_bytes());
    tok_sec.extend_from_slice(
        &u32::try_from(charsmap.len())
            .map_err(|_| LmError::BadTokenizer)?
            .to_le_bytes(),
    );
    tok_sec.extend_from_slice(
        &u32::try_from(piece_pool.len())
            .map_err(|_| LmError::BadTokenizer)?
            .to_le_bytes(),
    );
    tok_sec.extend_from_slice(&0u32.to_le_bytes());
    tok_sec.extend_from_slice(&records);
    tok_sec.extend_from_slice(&piece_pool);
    push_pad(&mut tok_sec, 4);
    tok_sec.extend_from_slice(charsmap);
    Ok(tok_sec)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrips_normal_zero_and_subnormal_values() {
        for v in [
            0.0f32, -0.0, 1.0, -1.0, 0.5, -0.25, 0.125, 42.0, -100.5, 65504.0,
        ] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= 1e-2, "v={v} h={h:#06x} back={back}");
        }
        // Small subnormal (2^-24)
        let tiny = f16_to_f32(0x0001);
        assert!((tiny - 5.960_464_5e-8).abs() < 1e-12);
        assert_eq!(f32_to_f16(tiny), 0x0001);
        // Inf and NaN
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn synthetic_sohlm_roundtrips_and_rejects_corruption() {
        let bytes = tiny_synthetic_sohlm("synthetic-lm+000000000001");
        let parsed = parse_file(&bytes).expect("valid synthetic image");
        assert_eq!(parsed.label, "synthetic-lm+000000000001");
        assert_eq!(parsed.header.vocab_size, 8);
        assert_eq!(parsed.header.n_layer, 1);

        // Truncated
        assert_eq!(parse_file(&bytes[..32]).err(), Some(LmError::TooSmall));
        assert_eq!(
            parse_file(&bytes[..bytes.len() - 1]).err(),
            Some(LmError::SizeMismatch)
        );

        // Bad magic
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert_eq!(parse_file(&bad).err(), Some(LmError::BadMagic));

        // Unsupported version
        let mut bad = bytes.clone();
        bad[at::VERSION..at::VERSION + 4].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(parse_file(&bad).err(), Some(LmError::UnsupportedVersion(4)));

        // Version 2 or 3 with v1 header_size (64) rejected as BadHeader
        let mut bad = bytes.clone();
        bad[at::VERSION..at::VERSION + 4].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(parse_file(&bad).err(), Some(LmError::BadHeader));
        let mut bad3 = bytes.clone();
        bad3[at::VERSION..at::VERSION + 4].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(parse_file(&bad3).err(), Some(LmError::BadHeader));

        // Bad checksum (flip a byte in weights)
        let mut bad = bytes.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0xFF;
        assert_eq!(parse_file(&bad).err(), Some(LmError::BadChecksum));

        // Corrupt checksum updated, but non-ASCII label rejected
        let mut bad = bytes.clone();
        let lbl_off = u64_at(&bad, SECTION_TABLE_OFFSET).unwrap() as usize;
        bad[lbl_off] = 0x80;
        let sum = checksum(&bad[at::CHECKSUM_START..]);
        bad[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
        assert_eq!(parse_file(&bad).err(), Some(LmError::BadLabel));
    }

    #[test]
    fn v2_llama_header_and_weights_roundtrip_and_reject_invalid_fields() {
        for &(qk, n_kv, untied, scale) in &[
            (QUANT_Q8_0, 4u16, true, 1.19f32),
            (QUANT_Q6_0, 4u16, true, 1.19f32),
            (QUANT_Q6_0, 2u16, false, 1.0f32),
        ] {
            let bytes =
                tiny_synthetic_llama_sohlm("synthetic-llama+000000000001", qk, n_kv, untied, scale);
            let parsed = parse_file(&bytes).expect("valid v2 llama image");
            assert_eq!(parsed.header.version, FORMAT_VERSION_V2);
            assert_eq!(parsed.header.quant_kind, qk);
            assert_eq!(parsed.header.n_kv_head, n_kv);
            assert_eq!(parsed.header.arch_kind, ARCH_LLAMA);
            assert_eq!(parsed.header.untied_lm_head(), untied);
            assert!(parsed.header.byte_fallback());
            assert!((parsed.header.score_scale - scale).abs() < 1e-6);
            assert!((parsed.header.rope_theta - 10_000.0).abs() < 1e-6);
            assert!((parsed.header.rms_norm_eps - 1e-5).abs() < 1e-9);
            match &parsed.weights {
                ModelWeights::Llama(w) => {
                    assert_eq!(w.lm_head.is_some(), untied);
                    assert_eq!(w.layers.len(), 2);
                }
                ModelWeights::Gpt2(_) => panic!("expected llama weights"),
            }
        }

        let bytes = tiny_synthetic_llama_sohlm("v2-reject+0001", QUANT_Q6_0, 4, true, 1.19);
        // Truncated inside v2 header tail (bytes 64..80) -> TooSmall
        assert_eq!(parse_header(&bytes[..70]).err(), Some(LmError::TooSmall));

        // Invalid n_kv_head (0 or non-divisor 3 of n_head=4)
        for bad_kv in [0u16, 3u16, 8u16] {
            let mut bad = bytes.clone();
            bad[at::N_KV_HEAD..at::N_KV_HEAD + 2].copy_from_slice(&bad_kv.to_le_bytes());
            assert_eq!(parse_header(&bad).err(), Some(LmError::BadHeader));
        }
        // Invalid arch_kind
        let mut bad = bytes.clone();
        bad[at::ARCH_KIND..at::ARCH_KIND + 2].copy_from_slice(&9u16.to_le_bytes());
        assert_eq!(parse_header(&bad).err(), Some(LmError::BadHeader));

        // Invalid rope_theta / rms_norm_eps / score_scale (0, negative, NaN, Inf)
        for offset in [at::ROPE_THETA, at::RMS_NORM_EPS, at::SCORE_SCALE] {
            for bad_val in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
                let mut bad = bytes.clone();
                bad[offset..offset + 4].copy_from_slice(&bad_val.to_le_bytes());
                assert_eq!(parse_header(&bad).err(), Some(LmError::BadHeader));
            }
        }

        // Invalid Q6_0 block f16 scale (NaN / +Inf / -0.0 / negative) rejected as BadWeights
        for bad_f16 in [0xBC00u16, 0x8000u16, 0x7C00u16, 0x7E00u16] {
            let mut bad = bytes.clone();
            let w_off = u64_at(&bad, SECTION_TABLE_OFFSET_V2 + 32).unwrap() as usize;
            bad[w_off..w_off + 2].copy_from_slice(&bad_f16.to_le_bytes());
            let sum = checksum(&bad[at::CHECKSUM_START..]);
            bad[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
            assert_eq!(parse_file(&bad).err(), Some(LmError::BadWeights));
        }

        // v3 Q4_0, Q5_0, and mixed Q4_Q5_HEAD roundtrip and reject v2 header version + -0.0 f16 scale
        for &(qk, n_kv, untied) in &[
            (QUANT_Q4_0, 4u16, true),
            (QUANT_Q5_0, 4u16, true),
            (QUANT_Q4_Q5_HEAD, 4u16, true),
            (QUANT_Q4_0, 4u16, false),
        ] {
            let v3_bytes =
                tiny_synthetic_llama_sohlm("synthetic-v3+000000000001", qk, n_kv, untied, 1.23);
            let parsed = parse_file(&v3_bytes).expect("valid v3 llama image");
            assert_eq!(parsed.header.version, FORMAT_VERSION_V3);
            assert_eq!(parsed.header.quant_kind, qk);
            assert_eq!(parsed.header.untied_lm_head(), untied);

            // Reject `-0.0` (`0x8000`) f16 scale in v3 Q4_0 / Q5_0 weights
            let mut neg_zero = v3_bytes.clone();
            let w_off = u64_at(&neg_zero, SECTION_TABLE_OFFSET_V2 + 32).unwrap() as usize;
            neg_zero[w_off..w_off + 2].copy_from_slice(&0x8000u16.to_le_bytes());
            let sum = checksum(&neg_zero[at::CHECKSUM_START..]);
            neg_zero[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
            assert_eq!(parse_file(&neg_zero).err(), Some(LmError::BadWeights));

            // Downgrading version field to v2 with v3 quant_kind must reject as BadHeader
            let mut v2_downgraded = v3_bytes.clone();
            v2_downgraded[at::VERSION..at::VERSION + 4]
                .copy_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
            assert_eq!(parse_header(&v2_downgraded).err(), Some(LmError::BadHeader));
        }
    }
}
