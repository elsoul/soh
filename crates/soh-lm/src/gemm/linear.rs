//! Single-matrix tiled quantized linear projection (`Q8_0`/`Q6_0`/`Q4_0`/`Q5_0`).

use super::*;

/// Computes `out[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])` for either Q8_0
/// or Q6_0 weight matrices using row tiles into reusable `w_tile` and `y_tile`
/// buffers. Returns `false` immediately when `deadline` has elapsed between tiles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_quant(
    buf: &[u8],
    x: &[f32],
    m: usize,
    weight: &QuantMatrixRef,
    bias: Option<&[f32]>,
    out: &mut [f32],
    w_tile: &mut Vec<f32>,
    y_tile: &mut Vec<f32>,
    deadline: Option<Instant>,
) -> bool {
    let n = weight.rows();
    let k = weight.cols();
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    assert!(x.len() >= m * k);
    assert!(out.len() >= m * n);
    if m == 0 || n == 0 {
        return true;
    }

    let tile_n = tile_rows_for_layer(k).min(n);
    if w_tile.len() < tile_n * k {
        w_tile.resize(tile_n * k, 0.0);
    }

    match weight {
        QuantMatrixRef::Q8(w) => {
            // Fast single-tile path: write SGEMM output directly into `out` and
            // scale/bias in-place, skipping `y_tile` copy overhead.
            if tile_n == n {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let raw = w.row_bytes(buf, 0, n);
                sgemm_nt_q8(m, n, k, x, raw, w_tile, &mut out[..m * n]);
                let scales = &w.scales[..n];
                if let Some(b) = bias {
                    for i in 0..m {
                        vma_inplace_f32(&mut out[i * n..(i + 1) * n], scales, b);
                    }
                } else {
                    for i in 0..m {
                        vmul_inplace_f32(&mut out[i * n..(i + 1) * n], scales);
                    }
                }
                return true;
            }

            if y_tile.len() < m * tile_n {
                y_tile.resize(m * tile_n, 0.0);
            }
            let mut row = 0usize;
            while row < n {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let end = (row + tile_n).min(n);
                let tn = end - row;
                let raw = w.row_bytes(buf, row, end);
                sgemm_nt_q8(m, tn, k, x, raw, w_tile, &mut y_tile[..m * tn]);

                let scales = &w.scales[row..end];
                if let Some(b) = bias {
                    let biases = &b[row..end];
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        vma_f32(src_row, scales, biases, dst_row);
                    }
                } else {
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        vmul_f32(src_row, scales, dst_row);
                    }
                }
                row = end;
            }
        }
        QuantMatrixRef::Q6(w) => {
            let direct_neon = cfg!(all(target_arch = "aarch64", target_endian = "little"))
                && (cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
                    || m <= MACOS_FUSED_NEON_Q6_MAX_M);
            if !direct_neon && w_tile.len() < tile_n * k {
                w_tile.resize(tile_n * k, 0.0);
            }
            if tile_n == n && bias.is_none() {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let raw = w.row_bytes(buf, 0, n);
                sgemm_nt_q6(m, n, k, x, raw, w_tile, &mut out[..m * n]);
                return true;
            }

            if y_tile.len() < m * tile_n {
                y_tile.resize(m * tile_n, 0.0);
            }
            let mut row = 0usize;
            while row < n {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let end = (row + tile_n).min(n);
                let tn = end - row;
                let raw = w.row_bytes(buf, row, end);
                sgemm_nt_q6(m, tn, k, x, raw, w_tile, &mut y_tile[..m * tn]);

                if let Some(b) = bias {
                    let biases = &b[row..end];
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        for j in 0..tn {
                            dst_row[j] = src_row[j] + biases[j];
                        }
                    }
                } else {
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        dst_row.copy_from_slice(src_row);
                    }
                }
                row = end;
            }
        }
        QuantMatrixRef::Q4(w) => {
            let direct_neon = cfg!(all(target_arch = "aarch64", target_endian = "little"))
                && (cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
                    || m <= MACOS_FUSED_NEON_MAX_M);
            if !direct_neon && w_tile.len() < tile_n * k {
                w_tile.resize(tile_n * k, 0.0);
            }
            if tile_n == n && bias.is_none() {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let raw = w.row_bytes(buf, 0, n);
                sgemm_nt_q4(m, n, k, x, raw, w_tile, &mut out[..m * n]);
                return true;
            }
            if y_tile.len() < m * tile_n {
                y_tile.resize(m * tile_n, 0.0);
            }
            let mut row = 0usize;
            while row < n {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let end = (row + tile_n).min(n);
                let tn = end - row;
                let raw = w.row_bytes(buf, row, end);
                sgemm_nt_q4(m, tn, k, x, raw, w_tile, &mut y_tile[..m * tn]);
                if let Some(b) = bias {
                    let biases = &b[row..end];
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        for j in 0..tn {
                            dst_row[j] = src_row[j] + biases[j];
                        }
                    }
                } else {
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        dst_row.copy_from_slice(src_row);
                    }
                }
                row = end;
            }
        }
        QuantMatrixRef::Q5(w) => {
            let direct_neon = cfg!(all(target_arch = "aarch64", target_endian = "little"))
                && (cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
                    || m <= MACOS_FUSED_NEON_Q5_MAX_M);
            if !direct_neon && w_tile.len() < tile_n * k {
                w_tile.resize(tile_n * k, 0.0);
            }
            if tile_n == n && bias.is_none() {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let raw = w.row_bytes(buf, 0, n);
                sgemm_nt_q5(m, n, k, x, raw, w_tile, &mut out[..m * n]);
                return true;
            }
            if y_tile.len() < m * tile_n {
                y_tile.resize(m * tile_n, 0.0);
            }
            let mut row = 0usize;
            while row < n {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let end = (row + tile_n).min(n);
                let tn = end - row;
                let raw = w.row_bytes(buf, row, end);
                sgemm_nt_q5(m, tn, k, x, raw, w_tile, &mut y_tile[..m * tn]);
                if let Some(b) = bias {
                    let biases = &b[row..end];
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        for j in 0..tn {
                            dst_row[j] = src_row[j] + biases[j];
                        }
                    }
                } else {
                    for i in 0..m {
                        let src_row = &y_tile[i * tn..(i + 1) * tn];
                        let dst_row = &mut out[i * n + row..i * n + end];
                        dst_row.copy_from_slice(src_row);
                    }
                }
                row = end;
            }
        }
    }
    true
}
