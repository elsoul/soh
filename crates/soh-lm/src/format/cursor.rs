//! Bounds-checked cursor for zero-copy `.sohlm` quantized matrix & F16/F32 vector deserialization.

use super::parse::align_up;
use super::*;

pub(super) struct WeightCursor<'a> {
    buf: &'a [u8],
    pub(super) pos: usize,
    end: usize,
}

impl<'a> WeightCursor<'a> {
    pub(super) fn new(buf: &'a [u8], start: usize, end: usize) -> Self {
        Self {
            buf,
            pos: start,
            end,
        }
    }

    pub(super) fn read_f32_vec(
        &mut self,
        count: usize,
        pad_align: usize,
    ) -> Result<Vec<f32>, LmError> {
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

    pub(super) fn read_q8_matrix(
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

    pub(super) fn read_q6_matrix(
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

    pub(super) fn read_q4_matrix(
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

    pub(super) fn read_q5_matrix(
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

    pub(super) fn read_quant_matrix(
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

    pub(super) fn read_wpe(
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
