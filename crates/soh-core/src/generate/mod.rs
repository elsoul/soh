//! The M2 candidate generators.
//!
//! - [`LatticeGenerator`]: the conversions of a segment's reading that the
//!   dictionary supports, from paths through the word lattice and from
//!   entries that match the reading exactly, and the best conversion with
//!   its numbers in other notations.
//! - [`ScriptFormGenerator`] ([`forms`]): the reading itself and its other
//!   scripts and widths, so that a segment always has a candidate and the
//!   "change the script" keys always have something to select.
//!
//! Costs are in the unit of the dictionary and say nothing about conversion
//! quality.

mod budget;
mod forms;
#[cfg(test)]
mod tests;

use std::collections::HashSet;

use crate::candidate::{Candidate, CandidateGenerator, CandidateSource, SegmentRequest, Word};
use crate::context::is_shredded_katakana_chimera_surface;
use crate::dict::{Dictionary, IndexKind};
use crate::lattice::{Lattice, Node, NodeKind};
use crate::text::is_hiragana;

use budget::{PathBudgets, BASE_BEST_MULTI3_COMPOSED_MARGIN};
pub use budget::{
    MAX_COMPOSED_PATH_CANDIDATES, MAX_COMPOSED_WITH_BASE_BEST, MAX_EXACT_ENTRY_CANDIDATES,
    MAX_PATH_CANDIDATES, MAX_READING_CHARS, MAX_SPLIT_COMPOSED_CANDIDATES,
    MAX_SPLIT_PATH_CANDIDATES,
};
pub use forms::{number_forms, ScriptFormGenerator};

/// The word a node stands for, for a ranker that asked for words.
pub(crate) fn word_of(lattice: &Lattice<'_>, node: &Node) -> Word {
    let mut surface = String::new();
    lattice.write_output(node, &mut surface);
    Word {
        reading: lattice.covered(node).to_owned(),
        surface,
        left: node.left,
        right: node.right,
        cost: node.cost,
        from_dictionary: matches!(node.kind, NodeKind::Entry(_)),
    }
}

fn reading_ends_with_case_particle(reading: &str) -> bool {
    [
        "から", "まで", "より", "が", "は", "を", "の", "に", "へ", "で", "と", "も", "や", "か",
    ]
    .iter()
    .any(|p| reading.len() > p.len() && reading.ends_with(p))
}

fn is_case_particle_tail(
    lattice: &Lattice<'_>,
    view: crate::dict::View<'_>,
    node_idx: u32,
) -> bool {
    lattice.node(node_idx).is_some_and(|n1| {
        let cov = lattice.covered(n1);
        matches!(
            cov,
            "が" | "は"
                | "を"
                | "の"
                | "に"
                | "へ"
                | "で"
                | "と"
                | "も"
                | "や"
                | "か"
                | "から"
                | "まで"
                | "より"
        ) && matches!(n1.kind, NodeKind::Entry(eid) if view.entry_surface(eid) == cov)
    })
}

/// Candidates from the dictionary.
#[derive(Clone, Copy, Debug, Default)]
pub struct LatticeGenerator;

impl CandidateGenerator for LatticeGenerator {
    fn generate(
        &self,
        dictionary: &Dictionary,
        request: &SegmentRequest<'_>,
        out: &mut Vec<Candidate>,
    ) {
        let reading_chars = request.reading.chars().count();
        if reading_chars == 0 || reading_chars > MAX_READING_CHARS {
            return;
        }
        let view = dictionary.view();
        let lattice = Lattice::build(view, request.reading, IndexKind::Reading);
        let forward = lattice.forward(request.left_context);
        let margin = match view.specials().path_cost_margin {
            0 => None,
            margin => Some(i64::from(margin)),
        };

        let has_particle_tail_reading = reading_ends_with_case_particle(request.reading);
        let mut emitted: HashSet<String> = HashSet::new();
        let mut pruned_over_margin: HashSet<String> = HashSet::new();
        let mut kept = 0usize;
        let mut kept_composed = 0usize;
        let mut kept_stem_particle = 0usize;
        let mut kept_split = 0usize;
        let mut budgets: Option<PathBudgets> = None;
        let listed = &mut *out;
        lattice.next_best(
            &forward,
            request.right_context,
            margin,
            &mut |cost, path| {
                if let Some(b) = budgets.as_ref() {
                    let delta = cost.saturating_sub(b.best_cost);
                    let want_composed = kept_composed < b.composed_cap
                        && b.composed_margin.is_none_or(|m| delta <= m);
                    let want_stem_particle = has_particle_tail_reading
                        && b.best_single_word
                        && kept_stem_particle < MAX_COMPOSED_PATH_CANDIDATES
                        && b.composed_margin.is_none_or(|m| delta <= m);
                    let want_split =
                        kept_split < b.split_cap && b.split_margin.is_none_or(|m| delta <= m);
                    if !want_composed && !want_stem_particle && !want_split {
                        return false;
                    }
                }

                let mut surface = String::new();
                let mut boundaries = 0u32;
                let mut entries = 0usize;
                let mut has_unknown_katakana = false;
                let mut before: Option<&Node> = None;
                for &index in path {
                    let Some(node) = lattice.node(index) else {
                        continue;
                    };
                    if before.is_some_and(|before| lattice.is_boundary(before, node)) {
                        boundaries += 1;
                    }
                    match node.kind {
                        NodeKind::Entry(_) => entries += 1,
                        NodeKind::UnknownKatakana => has_unknown_katakana = true,
                        _ => {}
                    }
                    lattice.write_output(node, &mut surface);
                    before = Some(node);
                }
                let source = match (entries, path.len()) {
                    (0, _) if surface == request.reading => CandidateSource::KanaFallback,
                    (0, _) if has_unknown_katakana => CandidateSource::KatakanaFallback,
                    (0, _) => CandidateSource::Composed,
                    (_, 1) => CandidateSource::BaseVocabulary,
                    _ => CandidateSource::Composed,
                };
                let is_first = budgets.is_none();
                let b = budgets.get_or_insert_with(|| {
                    PathBudgets::from_first_path(
                        cost,
                        boundaries,
                        source,
                        &surface,
                        reading_chars,
                        margin,
                    )
                });
                let split = boundaries > b.usual_boundaries;
                let is_stem_particle = !split
                    && b.best_single_word
                    && entries == 2
                    && path.len() == 2
                    && is_case_particle_tail(&lattice, view, path[1]);
                if !is_first {
                    if b.best_pure_katakana
                        && source == CandidateSource::Composed
                        && is_shredded_katakana_chimera_surface(&surface)
                    {
                        if !surface.is_empty() {
                            pruned_over_margin.insert(surface);
                        }
                        return true;
                    }
                    let delta = cost.saturating_sub(b.best_cost);
                    if split {
                        if kept_split >= b.split_cap || b.split_margin.is_some_and(|m| delta > m) {
                            return true;
                        }
                    } else if is_stem_particle {
                        if b.composed_margin.is_some_and(|m| delta > m) {
                            if !surface.is_empty() {
                                pruned_over_margin.insert(surface);
                            }
                            return true;
                        }
                        if kept_stem_particle >= MAX_COMPOSED_PATH_CANDIDATES {
                            return true;
                        }
                    } else if source == CandidateSource::Composed {
                        let over_margin = b.composed_margin.is_some_and(|m| delta > m)
                            || (b.best_single_word
                                && path.len() >= 3
                                && !request.reading.bytes().any(|ch| ch.is_ascii_digit())
                                && !surface
                                    .chars()
                                    .any(|ch| ch.is_ascii_digit() || is_hiragana(ch))
                                && delta > BASE_BEST_MULTI3_COMPOSED_MARGIN);
                        if over_margin {
                            if !surface.is_empty() {
                                pruned_over_margin.insert(surface);
                            }
                            return true;
                        }
                        if kept_composed >= b.composed_cap {
                            return true;
                        }
                    }
                }
                if !surface.is_empty()
                    && !pruned_over_margin.contains(&surface)
                    && emitted.insert(surface.clone())
                {
                    let words = if request.with_words {
                        path.iter()
                            .filter_map(|&index| lattice.node(index))
                            .map(|node| word_of(&lattice, node))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let number_forms = if listed.is_empty() {
                        number_forms(request.reading, &surface)
                    } else {
                        Vec::new()
                    };
                    listed.push(Candidate {
                        surface,
                        source,
                        cost,
                        inner_boundaries: boundaries,
                        words,
                    });
                    for form in number_forms {
                        if emitted.insert(form.clone()) {
                            listed.push(Candidate::form(form, CandidateSource::CharacterForm));
                        }
                    }
                    if split {
                        kept_split += 1;
                    } else {
                        kept += 1;
                        if is_stem_particle {
                            kept_stem_particle += 1;
                        } else if source == CandidateSource::Composed {
                            kept_composed += 1;
                        }
                    }
                }
                kept < MAX_PATH_CANDIDATES
            },
        );

        append_exact_reading_entries(view, request, out);
    }
}

/// Appends exact single-word entries for `request.reading` so a homophone is
/// never missing solely because lattice path enumeration stopped before it.
fn append_exact_reading_entries(
    view: crate::dict::View<'_>,
    request: &SegmentRequest<'_>,
    out: &mut Vec<Candidate>,
) {
    let Some(key) = view.find(IndexKind::Reading, request.reading) else {
        return;
    };
    let mut exact = 0usize;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if exact >= MAX_EXACT_ENTRY_CANDIDATES {
            return;
        }
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        let surface = view.entry_surface(entry);
        if surface.is_empty() {
            return;
        }
        let enter = request
            .left_context
            .map_or(0, |right| i64::from(view.connection(right, class.left)));
        let exit = request
            .right_context
            .map_or(0, |left| i64::from(view.connection(class.right, left)));
        let words = if request.with_words {
            vec![Word {
                reading: request.reading.to_owned(),
                surface: surface.to_owned(),
                left: class.left,
                right: class.right,
                cost: class.cost,
                from_dictionary: true,
            }]
        } else {
            Vec::new()
        };
        out.push(Candidate {
            surface: surface.to_owned(),
            source: CandidateSource::BaseVocabulary,
            cost: enter + i64::from(class.cost) + exit,
            inner_boundaries: 0,
            words,
        });
        exact += 1;
    });
}
