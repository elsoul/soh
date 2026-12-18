//! `.sohlm` header, section-table, and SentencePiece/Unigram tokenizer section parsers.

use super::weights_parse::parse_weights_section;
use super::*;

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

pub(super) fn align_up(offset: usize, align: usize) -> Option<usize> {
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
