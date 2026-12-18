//! Quantized matrix (`Q8_0`/`Q6_0`/`Q5_0`/`Q4_0`) and tokenizer-section binary encoders.

use super::*;

pub(super) fn push_pad(out: &mut Vec<u8>, align: usize) {
    let rem = out.len() % align;
    if rem != 0 {
        out.resize(out.len() + (align - rem), 0);
    }
}

pub(super) fn push_f32_slice(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

pub(super) fn push_q8_matrix(
    out: &mut Vec<u8>,
    mat: &[f32],
    rows: usize,
    cols: usize,
    pad_align: usize,
) {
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

pub(super) fn push_quant_matrix(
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

pub(super) fn build_tokenizer_section_bytes(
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
