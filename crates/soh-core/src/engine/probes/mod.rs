//! Stage-4 Pass-1 local morpheme-window confusion-set probe synthesis and
//! active-bias priority path selection (`B2`/`M3`/`M4`).

mod multiword;
mod word1;

use std::collections::HashSet;
use std::ops::Range;

use crate::candidate::{SentencePath, SentenceRequest};
use crate::context::{
    base_right_transitions, segment_reading_spans, ConversionBias, CONTEXT_WORD_BONUS,
};
use crate::dict::View;
use crate::lattice::Lattice;

use crate::engine::segments::sentence_path;
use crate::engine::Engine;

pub(super) struct ProbeExpandCtx<'a> {
    pub(super) lattice: &'a Lattice<'a>,
    pub(super) p0_idx: usize,
    pub(super) p0_nodes: &'a [u32],
    pub(super) bos: Option<u16>,
    pub(super) eos: Option<u16>,
    pub(super) is_multi_clause_p0: bool,
    pub(super) is_long_5p_p0: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_spliced_probe(
    lattice: &Lattice<'_>,
    p0_nodes: &[u32],
    replace_range: Range<usize>,
    sub_nodes: &[u32],
    bos: Option<u16>,
    eos: Option<u16>,
    paths: &mut Vec<SentencePath>,
    path_nodes: &mut Vec<Vec<u32>>,
    seen: &mut HashSet<String>,
) -> bool {
    let n_words = p0_nodes.len();
    let mut spliced = Vec::with_capacity(n_words - replace_range.len() + sub_nodes.len());
    spliced.extend_from_slice(&p0_nodes[..replace_range.start]);
    spliced.extend_from_slice(sub_nodes);
    spliced.extend_from_slice(&p0_nodes[replace_range.end..]);
    if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
        let sentence = sentence_path(lattice, full_cost, &spliced);
        if seen.insert(sentence.surface()) {
            paths.push(sentence);
            path_nodes.push(spliced);
            return true;
        }
    }
    false
}

impl Engine {
    /// Enriches `paths` and `path_nodes` with local 1-word, 2-word, bunsetsu, and
    /// 3-word morpheme-window confusion-set probes around the `PairRanker`-best
    /// base path (`P_0`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine) fn expand_local_confusion_probes(
        &self,
        reading_text: &str,
        lm_left_context: Option<&str>,
        bias: Option<&ConversionBias>,
        lattice: &Lattice<'_>,
        paths: &mut Vec<SentencePath>,
        path_nodes: &mut Vec<Vec<u32>>,
        seen: &mut HashSet<String>,
    ) {
        let specials = *self.dictionary.specials();
        let init_req = SentenceRequest {
            reading: reading_text,
            paths,
        };
        let mut init_costs = self.sentence_costs_with_left_context(&init_req, lm_left_context);
        if init_costs.len() != paths.len() {
            init_costs = paths.iter().map(|p| p.cost).collect();
        }
        let Some((p0_idx, _)) = init_costs
            .iter()
            .enumerate()
            .min_by_key(|&(idx, &cost)| (cost, idx))
        else {
            return;
        };
        let Some(p0_nodes) = path_nodes.get(p0_idx).cloned() else {
            return;
        };
        let n_words = p0_nodes.len();
        if n_words == 0 || (n_words == 1 && paths[p0_idx].words[0].reading.chars().count() > 12) {
            return;
        }
        let p0_char_len: usize = paths[p0_idx]
            .words
            .iter()
            .map(|w| w.reading.chars().count())
            .sum();
        let left_ctx_chars_p0 = lm_left_context
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map_or(0, |c| c.chars().count());
        let is_multi_clause_p0 = (paths[p0_idx].segments.len() >= 3 && p0_char_len >= 21)
            || (left_ctx_chars_p0 >= 15
                && p0_char_len.saturating_add(left_ctx_chars_p0.div_ceil(2)) > 20);
        let is_long_5p_p0 = paths[p0_idx].segments.len() >= 5 && p0_char_len >= 25;
        let ctx = ProbeExpandCtx {
            lattice,
            p0_idx,
            p0_nodes: &p0_nodes,
            bos: Some(specials.bos_right),
            eos: Some(specials.eos_left),
            is_multi_clause_p0,
            is_long_5p_p0,
        };

        if let Some(active_bias) = bias.filter(|b| b.has_ranking_bias()) {
            self.expand_context_term_probes(
                reading_text,
                active_bias,
                &ctx,
                paths,
                path_nodes,
                seen,
            );
        }
        self.expand_word1_confusion_probes(&ctx, paths, path_nodes, seen);
        self.expand_word2_confusion_probes(&ctx, paths, path_nodes, seen);
        self.expand_bunsetsu_confusion_probes(&ctx, paths, path_nodes, seen);
        self.expand_word3_confusion_probes(&ctx, paths, path_nodes, seen);
    }

    /// Selects active-bias-boosted path indices across `paths` (including local
    /// morpheme confusion-set probes within a bounded base-cost margin) so `B2`
    /// work-context, `M3` session-adaptation, and `M4` personal-learning contenders
    /// are guaranteed direct LM evaluation inside Stage 4 `top_k` without widening
    /// Stage 5's `natural_limit` override surface.
    pub(in crate::engine) fn select_bias_priority_paths(
        view: View<'_>,
        reading_text: &str,
        paths: &[SentencePath],
        base_costs: &[i64],
        active_bias: &ConversionBias,
    ) -> (Vec<usize>, Vec<usize>) {
        let Some((p0_idx, &p0_cost)) = base_costs
            .iter()
            .enumerate()
            .min_by_key(|&(idx, &cost)| (cost, idx))
        else {
            return (Vec::new(), Vec::new());
        };
        let base_spans = segment_reading_spans(reading_text, &paths[p0_idx]);
        let base_transitions = base_right_transitions(view, reading_text, &paths[p0_idx]);
        let mut boosted: Vec<(i64, usize)> = Vec::new();
        let mut sub_boosted: Vec<(i64, usize)> = Vec::new();
        for (idx, path) in paths.iter().enumerate() {
            if idx == p0_idx {
                continue;
            }
            let raw = base_costs.get(idx).copied().unwrap_or(path.cost);
            let breakdown = active_bias.sentence_bonus_breakdown(
                view,
                reading_text,
                &paths[p0_idx],
                path,
                &base_spans,
                &base_transitions,
            );
            if breakdown.total > 0 {
                let max_passive_gap =
                    if active_bias.path_introduces_exact_context_term(&paths[p0_idx], path) {
                        7_500
                    } else {
                        4_000
                    };
                if breakdown.explicit_or_ephemeral > 0
                    || raw.saturating_sub(p0_cost) <= max_passive_gap
                {
                    boosted.push((raw.saturating_sub(breakdown.total), idx));
                    continue;
                }
            }
            if active_bias.path_introduces_context_subterm(&paths[p0_idx], path)
                && raw.saturating_sub(p0_cost) <= 9_500
            {
                sub_boosted.push((raw.saturating_sub(CONTEXT_WORD_BONUS), idx));
            }
        }
        boosted.sort_by_key(|&(eff, idx)| (eff, idx));
        sub_boosted.sort_by_key(|&(eff, idx)| (eff, idx));
        let has_exact_wc = boosted.iter().any(|&(_, idx)| {
            active_bias.path_introduces_exact_context_term(&paths[p0_idx], &paths[idx])
        });
        let stage5_prio: Vec<usize> = if !has_exact_wc {
            boosted.into_iter().take(3).map(|(_, idx)| idx).collect()
        } else {
            let mut selected_prio: Vec<usize> = Vec::with_capacity(8);
            let mut seen_diff_sigs: HashSet<Vec<String>> = HashSet::new();
            for &(_, idx) in &boosted {
                if selected_prio.len() >= 8 {
                    break;
                }
                let sig: Vec<String> = paths[idx]
                    .words
                    .iter()
                    .filter(|cw| !paths[p0_idx].words.iter().any(|bw| bw == *cw))
                    .map(|cw| cw.surface.clone())
                    .collect();
                if seen_diff_sigs.insert(sig) {
                    selected_prio.push(idx);
                }
            }
            for &(_, idx) in &boosted {
                if selected_prio.len() >= 8 {
                    break;
                }
                if !selected_prio.contains(&idx) {
                    selected_prio.push(idx);
                }
            }
            selected_prio
        };
        let mut shortlist_prio = stage5_prio.clone();
        if !sub_boosted.is_empty() && shortlist_prio.len() < 8 {
            let mut seen_sigs: HashSet<Vec<String>> = HashSet::new();
            let mut added = 0usize;
            for &(_, idx) in &sub_boosted {
                if shortlist_prio.len() >= 8 || added >= 5 {
                    break;
                }
                if shortlist_prio.contains(&idx) {
                    continue;
                }
                let sig: Vec<String> = paths[idx]
                    .words
                    .iter()
                    .filter(|cw| !paths[p0_idx].words.iter().any(|bw| bw == *cw))
                    .map(|cw| cw.surface.clone())
                    .collect();
                if seen_sigs.insert(sig) {
                    shortlist_prio.push(idx);
                    added += 1;
                }
            }
        }
        (shortlist_prio, stage5_prio)
    }
}
