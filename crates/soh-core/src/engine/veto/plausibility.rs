//! Lexical override plausibility, POS-shift detection, clause lexical-repetition
//! detection, and exact multi-word surface cost DP for bias contenders.

use std::collections::HashMap;

use crate::candidate::SentencePath;
use crate::context::{personal_oov_cost_for_reading, ConversionBias, RIGHT_CONN_CLASH_THRESHOLD};
use crate::dict::{IndexKind, View};
use crate::lattice::{Lattice, NodeKind};
use crate::ranking::is_decomposable_in_dictionary;
use crate::text::{is_emoji_surface, is_hiragana_or_prolonged};

use super::SINGLE_CHAR_UNIGRAM_MAX_COST_GAP;

/// True when any differing segment between `base` and `cand` changes the
/// `(left, right)` POS pair of its words (e.g. `平気 1931 -> 兵器 1851`),
/// or when segment counts/boundaries differ.
pub(in crate::engine) fn path_changes_segment_pos(
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    if base.segments.len() != cand.segments.len() {
        return true;
    }
    for (b_range, c_range) in base.segments.iter().zip(cand.segments.iter()) {
        let (Some(b_words), Some(c_words)) = (
            base.words.get(b_range.clone()),
            cand.words.get(c_range.clone()),
        ) else {
            return true;
        };
        let b_read: String = b_words.iter().map(|w| w.reading.as_str()).collect();
        let c_read: String = c_words.iter().map(|w| w.reading.as_str()).collect();
        if b_read != c_read {
            return true;
        }
        let b_surf: String = b_words.iter().map(|w| w.surface.as_str()).collect();
        let c_surf: String = c_words.iter().map(|w| w.surface.as_str()).collect();
        if b_surf != c_surf {
            if b_words.len() != c_words.len() {
                return true;
            }
            for (bw, cw) in b_words.iter().zip(c_words.iter()) {
                if bw.surface != cw.surface && (bw.left != cw.left || bw.right != cw.right) {
                    return true;
                }
            }
        }
    }
    false
}

/// True when `clause` already contains the surface of any word that `cand`
/// introduces relative to `base` (indicating literal lexical repetition that
/// can trigger Transformer induction-head score compression).
pub(in crate::engine) fn path_has_lexical_repetition_in_clause(
    base: &SentencePath,
    cand: &SentencePath,
    clause: &str,
) -> bool {
    if clause.is_empty() {
        return false;
    }
    let mut base_spans: Vec<(usize, usize, &str)> = Vec::with_capacity(base.words.len());
    let mut pos = 0usize;
    for bw in &base.words {
        let end = pos + bw.reading.len();
        base_spans.push((pos, end, bw.surface.as_str()));
        pos = end;
    }
    let mut c_pos = 0usize;
    for cw in &cand.words {
        let c_end = c_pos + cw.reading.len();
        let unchanged = base_spans
            .iter()
            .any(|&(bs, be, bsurf)| bs == c_pos && be == c_end && bsurf == cw.surface);
        if !unchanged && !cw.surface.is_empty() && clause.contains(&cw.surface) {
            return true;
        }
        c_pos = c_end;
    }
    false
}

/// True when `preferred` is a plausible non-emoji exact-reading candidate for
/// `seg_reading` in its segment context `(left_context, right_context)`.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn is_plausible_override(
    view: View<'_>,
    bias: &ConversionBias,
    prev_surface: Option<&str>,
    seg_reading: &str,
    preferred: &str,
    max_bonus: i64,
    left_context: Option<u16>,
    right_context: Option<u16>,
    base_right_conn: Option<i64>,
    check_right_clash: bool,
    is_multi_segment: bool,
) -> bool {
    if bias
        .ephemeral_entries()
        .iter()
        .any(|e| e.reading == seg_reading && e.surface == preferred)
    {
        return true;
    }
    if is_emoji_surface(preferred) {
        return false;
    }
    let effective_max_bonus = if is_multi_segment
        && check_right_clash
        && seg_reading.chars().count() == 1
        && seg_reading.chars().all(is_hiragana_or_prolonged)
    {
        max_bonus.min(SINGLE_CHAR_UNIGRAM_MAX_COST_GAP)
    } else {
        max_bonus
    };
    let eos_left = view.specials().eos_left;
    let has_internal_right = right_context.is_some_and(|r| r != eos_left);
    let is_personal_oov = bias.is_personal_oov_for(view, prev_surface, seg_reading, preferred);
    let mut best_non_emoji = i64::MAX;
    let mut preferred_cost = None;
    if let Some(key) = view.find(IndexKind::Reading, seg_reading) {
        view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
            let Some(class) = view.entry_class(entry) else {
                return;
            };
            let lc = left_context.map_or(0, |l| i64::from(view.connection(l, class.left)));
            let rc = right_context.map_or(0, |r| i64::from(view.connection(class.right, r)));
            let cost = lc.saturating_add(i64::from(class.cost)).saturating_add(rc);
            let surf = view.entry_surface(entry);
            if !is_emoji_surface(surf) && cost < best_non_emoji {
                best_non_emoji = cost;
            }
            if surf == preferred {
                let clashes_right = check_right_clash
                    && has_internal_right
                    && base_right_conn.is_some_and(|base_rc| {
                        rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD
                    });
                if !clashes_right {
                    preferred_cost = Some(preferred_cost.map_or(cost, |prev: i64| prev.min(cost)));
                }
            }
        });
    } else if is_personal_oov {
        let unknown = view.specials().unknown_kana;
        let rc = right_context.map_or(0, |r| i64::from(view.connection(unknown.right, r)));
        let clashes_right = check_right_clash
            && has_internal_right
            && base_right_conn
                .is_some_and(|base_rc| rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD);
        return !clashes_right;
    }
    if preferred_cost.is_none() && is_personal_oov {
        let unknown = view.specials().unknown_kana;
        let lc = left_context.map_or(0, |l| i64::from(view.connection(l, unknown.left)));
        let rc = right_context.map_or(0, |r| i64::from(view.connection(unknown.right, r)));
        let clashes_right = check_right_clash
            && has_internal_right
            && base_right_conn
                .is_some_and(|base_rc| rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD);
        if !clashes_right {
            preferred_cost = Some(
                lc.saturating_add(i64::from(personal_oov_cost_for_reading(seg_reading)))
                    .saturating_add(rc),
            );
        }
    }
    if preferred_cost.is_none()
        && !is_personal_oov
        && !check_right_clash
        && seg_reading.chars().count() <= 16
        && is_decomposable_in_dictionary(view, preferred, seg_reading)
    {
        let lat = Lattice::build(view, seg_reading, IndexKind::Reading);
        let fwd = lat.forward(left_context);
        let mut vis_best = 0usize;
        let mut best_surf = String::new();
        lat.next_best(&fwd, right_context, None, &mut |cost, path| {
            vis_best += 1;
            let all_dict = path.iter().all(|&nid| {
                lat.node(nid)
                    .is_some_and(|n| matches!(n.kind, NodeKind::Entry(_)))
            });
            if all_dict {
                best_surf.clear();
                for &nid in path {
                    if let Some(n) = lat.node(nid) {
                        lat.write_output(n, &mut best_surf);
                    }
                }
                if !is_emoji_surface(&best_surf) {
                    best_non_emoji = best_non_emoji.min(cost);
                    return false;
                }
            }
            vis_best < 16
        });
        preferred_cost = exact_multiword_entry_surface_cost(
            view,
            &lat,
            preferred,
            left_context,
            right_context,
            base_right_conn,
            check_right_clash && has_internal_right,
        );
    }
    match preferred_cost {
        Some(cost) if best_non_emoji < i64::MAX => {
            cost.saturating_sub(best_non_emoji) < effective_max_bonus
        }
        Some(_) => true,
        None => false,
    }
}

fn exact_multiword_entry_surface_cost(
    view: View<'_>,
    lat: &Lattice<'_>,
    target_surface: &str,
    left_context: Option<u16>,
    right_context: Option<u16>,
    base_right_conn: Option<i64>,
    enforce_right_clash: bool,
) -> Option<i64> {
    let r_len = lat.len();
    let s_len = target_surface.len();
    if r_len < 2 || s_len == 0 {
        return None;
    }
    type SurfaceNodeStep<'a> = (usize, &'a str, u16, u16, i32);
    let mut states: Vec<HashMap<(usize, u16, bool), i64>> = vec![HashMap::new(); r_len + 1];
    let mut by_start: Vec<Vec<SurfaceNodeStep<'_>>> = vec![Vec::new(); r_len];
    let mut nid = 0u32;
    while let Some(n) = lat.node(nid) {
        nid += 1;
        if let NodeKind::Entry(eid) = n.kind {
            let es = view.entry_surface(eid);
            if !es.is_empty() && es.len() <= s_len && target_surface.contains(es) && n.start < r_len
            {
                by_start[n.start].push((n.end, es, n.left, n.right, n.cost));
            }
        }
    }
    for &(end, es, l_id, r_id, w_cost) in &by_start[0] {
        if target_surface.starts_with(es) && !(end == r_len && es.len() == s_len) {
            let lc = left_context.map_or(0, |l| i64::from(view.connection(l, l_id)));
            let c = lc.saturating_add(i64::from(w_cost));
            let entry = states[end]
                .entry((es.len(), r_id, false))
                .or_insert(i64::MAX);
            *entry = (*entry).min(c);
        }
    }
    for pos in 1..r_len {
        if states[pos].is_empty() || by_start[pos].is_empty() {
            continue;
        }
        let prev_states: Vec<((usize, u16, bool), i64)> =
            states[pos].iter().map(|(&k, &v)| (k, v)).collect();
        for ((s_off, prev_r, _), prev_cost) in prev_states {
            let rem_surf = &target_surface[s_off..];
            for &(end, es, l_id, r_id, w_cost) in &by_start[pos] {
                if rem_surf.starts_with(es) {
                    let step = prev_cost
                        .saturating_add(i64::from(view.connection(prev_r, l_id)))
                        .saturating_add(i64::from(w_cost));
                    let entry = states[end]
                        .entry((s_off + es.len(), r_id, true))
                        .or_insert(i64::MAX);
                    *entry = (*entry).min(step);
                }
            }
        }
    }
    let mut best: Option<i64> = None;
    for (&(s_off, last_r, multi), cost) in &states[r_len] {
        if !multi || s_off != s_len {
            continue;
        }
        let rc = right_context.map_or(0, |r| i64::from(view.connection(last_r, r)));
        if enforce_right_clash
            && base_right_conn
                .is_some_and(|base_rc| rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD)
        {
            continue;
        }
        let total = cost.saturating_add(rc);
        best = Some(best.map_or(total, |b| b.min(total)));
    }
    best
}
