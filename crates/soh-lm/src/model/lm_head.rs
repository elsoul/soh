//! Online tiled `lm_head` vocabulary sweeps, CSR tile-edge bucketing, and
//! single-row quantized dot products for cached-LSE prefix nodes.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::format::QuantMatrixRef;
use crate::gemm::{
    lm_head_tile_lse_row, lm_head_tile_lse_row_unscaled, sgemm_nt_q4, sgemm_nt_q5, sgemm_nt_q6,
    sgemm_nt_q8,
};
use crate::pool::WorkerScratch;

/// CSR-bucketed unswept `(edge_idx, r, tid)` targets indexed by `tid / tile_n`
/// so each `lm_head` tile inspects only the `O(1)` targets falling in its span
/// instead of linearly scanning every target on every vocabulary tile.
pub(super) struct TileEdgeBuckets<'a> {
    tile_n: usize,
    offsets: Vec<usize>,
    bucketed: Vec<(usize, usize, usize)>,
    raw: &'a [(usize, usize, usize)],
}

impl<'a> TileEdgeBuckets<'a> {
    pub(super) fn build(
        vocab_size: usize,
        tile_n: usize,
        raw: &'a [(usize, usize, usize)],
    ) -> Self {
        let tile_n = tile_n.max(1);
        let num_tiles = vocab_size.div_ceil(tile_n);
        let mut counts = vec![0usize; num_tiles];
        for &(_edge_idx, _r, tid) in raw {
            if let Some(slot) = counts.get_mut(tid / tile_n) {
                *slot += 1;
            }
        }
        let mut offsets = Vec::with_capacity(num_tiles + 1);
        offsets.push(0);
        let mut running = 0usize;
        for &cnt in &counts {
            running += cnt;
            offsets.push(running);
        }
        let mut cursors = offsets[..num_tiles].to_vec();
        let mut bucketed = vec![(0usize, 0usize, 0usize); running];
        for &(edge_idx, r, tid) in raw {
            let t = tid / tile_n;
            if let Some(cursor) = cursors.get_mut(t) {
                let dst = *cursor;
                bucketed[dst] = (edge_idx, r, tid);
                *cursor = dst + 1;
            }
        }
        Self {
            tile_n,
            offsets,
            bucketed,
            raw,
        }
    }

    #[inline]
    pub(super) fn num_tiles(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    fn record_hits_in_tile(
        &self,
        tile_start: usize,
        tile_end: usize,
        tn: usize,
        y_tile: &[f32],
        scales: Option<&[f32]>,
        target_hits: &mut Vec<(usize, f32)>,
    ) {
        if tile_start.is_multiple_of(self.tile_n)
            && (tile_end - tile_start == self.tile_n
                || tile_end >= self.num_tiles() * self.tile_n
                || (tile_start / self.tile_n) + 1 == self.num_tiles())
        {
            let t_idx = tile_start / self.tile_n;
            let slice = &self.bucketed[self.offsets[t_idx]..self.offsets[t_idx + 1]];
            match scales {
                Some(sc) => {
                    for &(edge_idx, lm_u, tid) in slice {
                        if tid >= tile_start && tid < tile_end {
                            let local = tid - tile_start;
                            target_hits.push((edge_idx, y_tile[lm_u * tn + local] * sc[local]));
                        }
                    }
                }
                None => {
                    for &(edge_idx, lm_u, tid) in slice {
                        if tid >= tile_start && tid < tile_end {
                            let local = tid - tile_start;
                            target_hits.push((edge_idx, y_tile[lm_u * tn + local]));
                        }
                    }
                }
            }
        } else {
            match scales {
                Some(sc) => {
                    for &(edge_idx, lm_u, tid) in self.raw {
                        if tid >= tile_start && tid < tile_end {
                            let local = tid - tile_start;
                            target_hits.push((edge_idx, y_tile[lm_u * tn + local] * sc[local]));
                        }
                    }
                }
                None => {
                    for &(edge_idx, lm_u, tid) in self.raw {
                        if tid >= tile_start && tid < tile_end {
                            let local = tid - tile_start;
                            target_hits.push((edge_idx, y_tile[lm_u * tn + local]));
                        }
                    }
                }
            }
        }
    }
}

/// Sweeps vocabulary rows `vocab_start..vocab_end` in L2-hot tiles of `tile_n`
/// rows, accumulating online log-sum-exp into `(row_max, row_sum_exp)` and
/// recording target logits for any target inside `vocab_start..vocab_end`.
#[allow(clippy::too_many_arguments)]
pub(super) fn sweep_lm_head_shard(
    buf: &[u8],
    lm_head_weight: &QuantMatrixRef,
    lm_norm: &[f32],
    lm_u_count: usize,
    c: usize,
    vocab_start: usize,
    vocab_end: usize,
    tile_n: usize,
    targets: &TileEdgeBuckets<'_>,
    deadline: Option<Instant>,
    aborted: Option<&AtomicBool>,
    ws: &mut WorkerScratch,
    row_max: &mut [f32],
    row_sum_exp: &mut [f32],
    target_hits: &mut Vec<(usize, f32)>,
) -> bool {
    let span = vocab_end - vocab_start;
    let max_tn = tile_n.min(span);
    let neon_direct = cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && (cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
            || (matches!(lm_head_weight, QuantMatrixRef::Q8(_)) && lm_u_count <= 3)
            || (matches!(lm_head_weight, QuantMatrixRef::Q6(_))
                && lm_u_count <= crate::gemm::MACOS_FUSED_NEON_Q6_MAX_M)
            || (matches!(lm_head_weight, QuantMatrixRef::Q4(_))
                && lm_u_count <= crate::gemm::MACOS_FUSED_NEON_MAX_M)
            || (matches!(lm_head_weight, QuantMatrixRef::Q5(_))
                && lm_u_count <= crate::gemm::MACOS_FUSED_NEON_Q5_MAX_M));

    if !neon_direct && ws.w_tile.len() < max_tn * c {
        ws.w_tile.resize(max_tn * c, 0.0);
    }
    if ws.y_tile.len() < lm_u_count * max_tn {
        ws.y_tile.resize(lm_u_count * max_tn, 0.0);
    }

    let mut tile_start = vocab_start;
    while tile_start < vocab_end {
        if let Some(flag) = aborted {
            if flag.load(Ordering::Relaxed) {
                return false;
            }
        }
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return false;
            }
        }
        let tile_end = (tile_start + tile_n).min(vocab_end);
        let tn = tile_end - tile_start;
        match lm_head_weight {
            QuantMatrixRef::Q8(w) => {
                let raw = w.row_bytes(buf, tile_start, tile_end);
                sgemm_nt_q8(
                    lm_u_count,
                    tn,
                    c,
                    lm_norm,
                    raw,
                    &mut ws.w_tile,
                    &mut ws.y_tile[..lm_u_count * tn],
                );

                let y_tile = &mut ws.y_tile;
                let scales = &w.scales[tile_start..tile_end];
                // Capture scaled target logits before `lm_head_tile_lse_row`
                // overwrites `y_tile` in-place with shifted exponentials.
                targets.record_hits_in_tile(
                    tile_start,
                    tile_end,
                    tn,
                    y_tile,
                    Some(scales),
                    target_hits,
                );
                for lm_u in 0..lm_u_count {
                    let row = &mut y_tile[lm_u * tn..(lm_u + 1) * tn];
                    if !lm_head_tile_lse_row(
                        row,
                        scales,
                        &mut row_max[lm_u],
                        &mut row_sum_exp[lm_u],
                    ) {
                        return false;
                    }
                }
            }
            QuantMatrixRef::Q6(w) => {
                let raw = w.row_bytes(buf, tile_start, tile_end);
                sgemm_nt_q6(
                    lm_u_count,
                    tn,
                    c,
                    lm_norm,
                    raw,
                    &mut ws.w_tile,
                    &mut ws.y_tile[..lm_u_count * tn],
                );
                let y_tile = &mut ws.y_tile;
                targets.record_hits_in_tile(tile_start, tile_end, tn, y_tile, None, target_hits);
                for lm_u in 0..lm_u_count {
                    let row = &mut y_tile[lm_u * tn..(lm_u + 1) * tn];
                    if !lm_head_tile_lse_row_unscaled(
                        row,
                        &mut row_max[lm_u],
                        &mut row_sum_exp[lm_u],
                    ) {
                        return false;
                    }
                }
            }
            QuantMatrixRef::Q4(w) => {
                let raw = w.row_bytes(buf, tile_start, tile_end);
                sgemm_nt_q4(
                    lm_u_count,
                    tn,
                    c,
                    lm_norm,
                    raw,
                    &mut ws.w_tile,
                    &mut ws.y_tile[..lm_u_count * tn],
                );
                let y_tile = &mut ws.y_tile;
                targets.record_hits_in_tile(tile_start, tile_end, tn, y_tile, None, target_hits);
                for lm_u in 0..lm_u_count {
                    let row = &mut y_tile[lm_u * tn..(lm_u + 1) * tn];
                    if !lm_head_tile_lse_row_unscaled(
                        row,
                        &mut row_max[lm_u],
                        &mut row_sum_exp[lm_u],
                    ) {
                        return false;
                    }
                }
            }
            QuantMatrixRef::Q5(w) => {
                let raw = w.row_bytes(buf, tile_start, tile_end);
                sgemm_nt_q5(
                    lm_u_count,
                    tn,
                    c,
                    lm_norm,
                    raw,
                    &mut ws.w_tile,
                    &mut ws.y_tile[..lm_u_count * tn],
                );
                let y_tile = &mut ws.y_tile;
                targets.record_hits_in_tile(tile_start, tile_end, tn, y_tile, None, target_hits);
                for lm_u in 0..lm_u_count {
                    let row = &mut y_tile[lm_u * tn..(lm_u + 1) * tn];
                    if !lm_head_tile_lse_row_unscaled(
                        row,
                        &mut row_max[lm_u],
                        &mut row_sum_exp[lm_u],
                    ) {
                        return false;
                    }
                }
            }
        }
        tile_start = tile_end;
    }
    true
}

#[inline]
pub(super) fn dot_quant_row(
    buf: &[u8],
    mat: &QuantMatrixRef,
    row_id: usize,
    x_norm_row: &[f32],
    q6_tmp: &mut [f32],
) -> f32 {
    match mat {
        QuantMatrixRef::Q8(w) => {
            let scale = w.scales[row_id];
            let raw = w.row_bytes(buf, row_id, row_id + 1);
            let (xc, xr) = x_norm_row.as_chunks::<4>();
            let (rc, rr) = raw.as_chunks::<4>();
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for (x, r) in xc.iter().zip(rc.iter()) {
                s0 += x[0] * f32::from(r[0] as i8);
                s1 += x[1] * f32::from(r[1] as i8);
                s2 += x[2] * f32::from(r[2] as i8);
                s3 += x[3] * f32::from(r[3] as i8);
            }
            let mut total = (s0 + s1) + (s2 + s3);
            for (&x, &r) in xr.iter().zip(rr.iter()) {
                total += x * f32::from(r as i8);
            }
            total * scale
        }
        QuantMatrixRef::Q6(w) => {
            let raw = w.row_bytes(buf, row_id, row_id + 1);
            let mut out = [0.0f32; 1];
            sgemm_nt_q6(1, 1, w.cols, x_norm_row, raw, q6_tmp, &mut out);
            out[0]
        }
        QuantMatrixRef::Q4(w) => {
            let raw = w.row_bytes(buf, row_id, row_id + 1);
            let mut out = [0.0f32; 1];
            sgemm_nt_q4(1, 1, w.cols, x_norm_row, raw, q6_tmp, &mut out);
            out[0]
        }
        QuantMatrixRef::Q5(w) => {
            let raw = w.row_bytes(buf, row_id, row_id + 1);
            let mut out = [0.0f32; 1];
            sgemm_nt_q5(1, 1, w.cols, x_norm_row, raw, q6_tmp, &mut out);
            out[0]
        }
    }
}
