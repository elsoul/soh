//! Per-segment candidate generation for keystroke-proven romaji `n`/`nn`
//! omission sites (`きにゅう` -> `金融`, `たに` -> `単位`, `しんゆう` -> `侵入`/`新入`,
//! `きんえん` -> `近年`, `ぜにん` -> `全員`, `こんやく` -> `こんにゃく`).

use std::collections::HashSet;
use std::ops::Range;

use crate::candidate::{Candidate, CandidateGenerator, CandidateSource, SegmentRequest};
use crate::composer::{apply_n_omission_sites, has_lexical_anchor_at_site, NOmissionSite, Reading};
use crate::dict::Dictionary;

use super::{LatticeGenerator, MAX_READING_CHARS};

/// Continuous noisy-channel cost penalty per omitted `'n'` keystroke (`~13.9 nats * 280`).
pub(crate) const N_OMISSION_PRIOR_COST: i64 = 3_900;

/// Maximum number of penalized `'n'`-restored candidates emitted per subset.
const MAX_N_OMISSION_SEGMENT_CANDIDATES: usize = 4;

/// Generates penalized single-word dictionary candidates for any keystroke-proven
/// romaji `n`/`nn` omission sites inside `range`.
pub(crate) fn generate_n_omission_candidates(
    dictionary: &Dictionary,
    reading: &Reading,
    range: Range<usize>,
    left_context: Option<u16>,
    right_context: Option<u16>,
) -> Vec<Candidate> {
    if !reading.has_n_omission_site() || range.is_empty() || range.len() > MAX_READING_CHARS {
        return Vec::new();
    }
    let sites = reading.n_omission_sites_in(range.clone());
    if sites.is_empty() {
        return Vec::new();
    }
    let view = dictionary.view();
    let specials = *view.specials();
    let raw_seg_text = reading.slice(range);

    let mut subsets: Vec<Vec<NOmissionSite>> = vec![vec![sites[0]]];
    if sites.len() >= 2 {
        subsets.push(vec![sites[1]]);
        if sites[1].local_start <= sites[0].local_start + sites[0].local_len + 2 {
            subsets.push(vec![sites[0], sites[1]]);
        }
    }

    let mut out: Vec<Candidate> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for sub in subsets {
        let m_i64 = sub.len() as i64;
        let (restored, _, anchors) = apply_n_omission_sites(raw_seg_text, &sub);
        if !sub.iter().zip(anchors.iter()).all(|(s, &(n_c, v_c, v_e))| {
            has_lexical_anchor_at_site(view, &restored, s.kind, n_c, v_c, v_e)
        }) {
            continue;
        }
        let req = SegmentRequest {
            reading: &restored,
            spelling: "",
            left_context: left_context.or(Some(specials.bos_right)),
            right_context: right_context.or(Some(specials.eos_left)),
            with_words: true,
            sentence: None,
        };
        let mut raw_gen: Vec<Candidate> = Vec::new();
        LatticeGenerator.generate(dictionary, &req, &mut raw_gen);
        let mut kept: Vec<Candidate> = Vec::new();
        for c in raw_gen {
            if c.surface.is_empty()
                || c.source.is_script_form()
                || c.inner_boundaries != 0
                || c.words.len() != 1
                || !c.words[0].from_dictionary
                || (c.surface == restored && c.cost >= 7_800)
            {
                continue;
            }
            if let Some(existing) = kept.iter_mut().find(|k| k.surface == c.surface) {
                if c.cost < existing.cost {
                    *existing = c;
                }
            } else {
                kept.push(c);
            }
        }
        kept.sort_by_key(|c| c.cost);

        let mut added = 0usize;
        for mut cand in kept {
            if added >= MAX_N_OMISSION_SEGMENT_CANDIDATES {
                break;
            }
            if seen.insert(cand.surface.clone()) {
                cand.cost = cand.cost.saturating_add(N_OMISSION_PRIOR_COST * m_i64);
                cand.source = CandidateSource::Composed;
                out.push(cand);
                added += 1;
            }
        }
    }
    out
}
