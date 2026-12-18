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

pub(super) mod at {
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

mod cursor;
mod encode;
mod encode_quant;
mod parse;
mod primitives;
mod synthetic;
#[cfg(test)]
mod tests;
mod weights;
mod weights_parse;

pub use encode::{
    encode_sohlm, encode_sohlm_v2, encode_sohlm_v3, LayerSpec, LlamaLayerSpec, LlamaModelSpec,
    ModelSpec,
};
#[cfg(test)]
pub(crate) use encode_quant::{push_q4_matrix, push_q5_matrix, push_q6_matrix};
pub use parse::parse_header;
pub(crate) use parse::{inspect_header_prefix, parse_file};
pub use primitives::{checksum, f16_to_f32, f32_to_f16};
pub(crate) use primitives::{f32_at, u16_at, u32_at, u64_at};
pub use synthetic::{tiny_synthetic_llama_sohlm, tiny_synthetic_sohlm};
pub(crate) use weights::{
    Gpt2Weights, LayerWeights, LlamaLayerWeights, LlamaWeights, ModelWeights, ParsedFile,
    Q4MatrixRef, Q5MatrixRef, Q6MatrixRef, Q8MatrixRef, QuantMatrixRef, RawPiece,
};
