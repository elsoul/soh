//! Zero-extra-LM-pass coordinate-ascent node-span splicing across scored
//! lattice paths (`Pass 1` / `Pass 2` / `Pass 3`).

use std::ops::Range;

use crate::candidate::SentencePath;
use crate::lattice::Lattice;

use super::lm_rerank::{is_auxiliary_kanji_inflation, should_clamp_to_base_score_with_context};
use super::{sentence_path, Engine};

pub(super) struct SplicedNodePath {
    pub(super) path: SentencePath,
    pub(super) nodes: Vec<u32>,
    pub(super) pre_cost: i64,
    pub(super) eff_cost: i64,
    pub(super) score: Option<f64>,
}

type AnchorSpanDiff = (Range<usize>, Range<usize>, Vec<u32>);

impl Engine {
    /// Synthesizes an exact lattice-validated `SentencePath` by splicing
    /// mutually disjoint LM-improving node-span replacements from scored
    /// paths (across Pass 1 and Pass 2) onto `winner_idx`, covering cross-bunsetsu
    /// boundary edits and multi-pass coordinate-ascent combinations at zero extra
    /// LM passes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_splice_disjoint_node_edits(
        &self,
        lattice: &Lattice<'_>,
        paths: &[SentencePath],
        path_nodes: &[Vec<u32>],
        pre_lm_costs: &[i64],
        post_lm_costs: &[i64],
        scores: &[Option<f64>],
        winner_idx: usize,
        extra_anchors: &[usize],
        lm_left_context: Option<&str>,
        max_net_delta: i64,
    ) -> Option<SplicedNodePath> {
        let (p0_idx, &p0_pre) = pre_lm_costs
            .iter()
            .enumerate()
            .filter(|&(idx, _)| scores.get(idx).copied().flatten().is_some())
            .min_by_key(|&(idx, &c)| (c, idx))?;
        let winner_post = *post_lm_costs.get(winner_idx)?;
        let winner_nodes = path_nodes.get(winner_idx)?;
        if winner_nodes.len() < 2 {
            return None;
        }

        #[derive(Clone)]
        struct NodeEdit {
            w_range: Range<usize>,
            replacement: Vec<u32>,
            net_delta: i64,
        }

        let diff_against_anchor =
            |anchor_nodes: &[u32], cand_nodes: &[u32]| -> Option<Vec<AnchorSpanDiff>> {
                let mut edits = Vec::new();
                let mut bi = 0usize;
                let mut ci = 0usize;
                while bi < anchor_nodes.len() && ci < cand_nodes.len() {
                    if anchor_nodes[bi] == cand_nodes[ci] {
                        bi += 1;
                        ci += 1;
                        continue;
                    }
                    let b_start = bi;
                    let c_start = ci;
                    let mut b_end_char = lattice.node(anchor_nodes[bi])?.end;
                    let mut c_end_char = lattice.node(cand_nodes[ci])?.end;
                    bi += 1;
                    ci += 1;
                    loop {
                        while b_end_char != c_end_char {
                            if b_end_char < c_end_char && bi < anchor_nodes.len() {
                                b_end_char = lattice.node(anchor_nodes[bi])?.end;
                                bi += 1;
                            } else if c_end_char < b_end_char && ci < cand_nodes.len() {
                                c_end_char = lattice.node(cand_nodes[ci])?.end;
                                ci += 1;
                            } else {
                                return None;
                            }
                        }
                        if bi < anchor_nodes.len()
                            && ci < cand_nodes.len()
                            && anchor_nodes[bi] != cand_nodes[ci]
                        {
                            b_end_char = lattice.node(anchor_nodes[bi])?.end;
                            c_end_char = lattice.node(cand_nodes[ci])?.end;
                            bi += 1;
                            ci += 1;
                        } else {
                            break;
                        }
                    }
                    if b_end_char != c_end_char {
                        return None;
                    }
                    edits.push((b_start..bi, c_start..ci, cand_nodes[c_start..ci].to_vec()));
                }
                if bi != anchor_nodes.len() || ci != cand_nodes.len() {
                    return None;
                }
                Some(edits)
            };

        let find_exact_node_subslice = |haystack: &[u32], needle: &[u32]| -> Option<Range<usize>> {
            if needle.is_empty() || needle.len() > haystack.len() {
                return None;
            }
            haystack
                .windows(needle.len())
                .position(|w| w == needle)
                .map(|pos| pos..pos + needle.len())
        };

        let mut anchors = vec![winner_idx];
        if p0_idx != winner_idx {
            anchors.push(p0_idx);
        }
        for &a in extra_anchors {
            if scores.get(a).copied().flatten().is_some() && !anchors.contains(&a) {
                anchors.push(a);
            }
        }

        let mut single_edits: Vec<NodeEdit> = Vec::new();
        for &anchor_idx in &anchors {
            let Some(&anchor_post) = post_lm_costs.get(anchor_idx) else {
                continue;
            };
            let Some(anchor_nodes) = path_nodes.get(anchor_idx) else {
                continue;
            };
            for (idx, post_cost) in post_lm_costs.iter().copied().enumerate() {
                if idx == anchor_idx
                    || idx == winner_idx
                    || scores.get(idx).copied().flatten().is_none()
                {
                    continue;
                }
                let net_delta = post_cost.saturating_sub(anchor_post);
                if net_delta > max_net_delta {
                    continue;
                }
                let Some(c_nodes) = path_nodes.get(idx) else {
                    continue;
                };
                let Some(mut diffs) = diff_against_anchor(anchor_nodes, c_nodes) else {
                    continue;
                };
                if diffs.len() == 1 {
                    let (a_range, c_range, replacement) = diffs.pop().unwrap();
                    if a_range.is_empty() || replacement.is_empty() {
                        continue;
                    }
                    if let (Some(a_path), Some(c_path)) = (paths.get(anchor_idx), paths.get(idx)) {
                        if let (Some(a_words), Some(c_words)) =
                            (a_path.words.get(a_range.clone()), c_path.words.get(c_range))
                        {
                            let r_slice: String =
                                a_words.iter().map(|w| w.reading.as_str()).collect();
                            let b_surf: String =
                                a_words.iter().map(|w| w.surface.as_str()).collect();
                            let c_surf: String =
                                c_words.iter().map(|w| w.surface.as_str()).collect();
                            let mixed_nado_dup = r_slice == "など"
                                && b_surf == "など"
                                && c_surf == "等"
                                && ((a_range.start > 0
                                    && a_path.words[a_range.start - 1].reading == "など")
                                    || a_path
                                        .words
                                        .get(a_range.end)
                                        .is_some_and(|w| w.reading == "など"));
                            if mixed_nado_dup
                                || is_auxiliary_kanji_inflation(&r_slice, &b_surf, &c_surf)
                            {
                                continue;
                            }
                        }
                    }
                    let needle = &anchor_nodes[a_range];
                    if let Some(w_range) = find_exact_node_subslice(winner_nodes, needle) {
                        if &winner_nodes[w_range.clone()] != replacement.as_slice() {
                            single_edits.push(NodeEdit {
                                w_range,
                                replacement,
                                net_delta,
                            });
                        }
                    }
                }
            }
        }
        if single_edits.is_empty() {
            return None;
        }
        single_edits.sort_by(|a, b| {
            a.net_delta
                .cmp(&b.net_delta)
                .then_with(|| a.w_range.start.cmp(&b.w_range.start))
        });

        let mut chosen: Vec<NodeEdit> = Vec::new();
        let mut total_gain = 0i64;
        for ed in single_edits {
            let overlaps = chosen
                .iter()
                .any(|c| ed.w_range.start < c.w_range.end && c.w_range.start < ed.w_range.end);
            if !overlaps {
                total_gain = total_gain.saturating_add(ed.net_delta);
                chosen.push(ed);
            }
        }
        let min_edits = if winner_idx == p0_idx { 2 } else { 1 };
        if chosen.len() < min_edits || total_gain >= 0 {
            return None;
        }

        chosen.sort_by_key(|e| e.w_range.start);
        let mut spliced: Vec<u32> = Vec::with_capacity(winner_nodes.len());
        let mut cursor = 0usize;
        for ed in &chosen {
            if ed.w_range.start < cursor || ed.w_range.end > winner_nodes.len() {
                return None;
            }
            spliced.extend_from_slice(&winner_nodes[cursor..ed.w_range.start]);
            spliced.extend_from_slice(&ed.replacement);
            cursor = ed.w_range.end;
        }
        spliced.extend_from_slice(&winner_nodes[cursor..]);

        let specials = *self.dictionary.specials();
        let full_cost =
            lattice.path_cost(&spliced, Some(specials.bos_right), Some(specials.eos_left))?;
        let sentence = sentence_path(lattice, full_cost, &spliced);
        let surf = sentence.surface();
        if paths
            .iter()
            .enumerate()
            .any(|(idx, p)| scores.get(idx).copied().flatten().is_some() && p.surface() == surf)
        {
            return None;
        }
        let view = self.dictionary.view();
        if should_clamp_to_base_score_with_context(view, &paths[p0_idx], &sentence, lm_left_context)
        {
            return None;
        }
        let eff_cost = winner_post
            .saturating_add(total_gain)
            .min(winner_post.saturating_sub(1));
        let approx_score = scores.get(winner_idx).copied().flatten();
        let pre_cost = p0_pre.max(full_cost);
        Some(SplicedNodePath {
            path: sentence,
            nodes: spliced,
            pre_cost,
            eff_cost,
            score: approx_score,
        })
    }
}
