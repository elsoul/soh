//! Passive `B2` work-context signals (`WorkBiasSignal`): content-term,
//! subterm, stem, and ephemeral-vocabulary queries and Stage-4 anchors.

use crate::candidate::SentencePath;
use crate::dict::View;
use crate::lattice::{LatticeExtraWord, MAX_EXTRA_LATTICE_WORDS};
use crate::text::is_cjk_ideograph;

use super::super::oov_guard::{
    is_eligible_personal_oov_surface, personal_oov_cost_for_reading, MAX_PERSONAL_OOV_READING_CHARS,
};
use super::super::{extract_kanji_stem, EphemeralEntry, WorkContext, EPHEMERAL_CANDIDATE_COST};
use super::lexicon::{has_base_entry, surface_reading_decompositions};
use super::ConversionBias;

/// Frozen passive `B2` surrounding-text work-context snapshot owned by
/// [`ConversionBias`]. Isolated from explicit `M3`/`M4` user-learning state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct WorkBiasSignal {
    terms: Vec<String>,
    subterms: Vec<String>,
    stems: Vec<String>,
    ephemeral: Vec<EphemeralEntry>,
    derived_oov: Vec<EphemeralEntry>,
}

impl WorkBiasSignal {
    pub(super) fn from_work_context(context: &WorkContext) -> WorkBiasSignal {
        WorkBiasSignal {
            terms: context.terms.clone(),
            subterms: context.subterms.clone(),
            stems: context.stems.clone(),
            ephemeral: context.ephemeral.clone(),
            derived_oov: context.derived_oov.clone(),
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.terms.is_empty()
            && self.subterms.is_empty()
            && self.stems.is_empty()
            && self.ephemeral.is_empty()
            && self.derived_oov.is_empty()
    }
}

impl ConversionBias {
    pub(crate) fn ephemeral_entries(&self) -> &[EphemeralEntry] {
        &self.work.ephemeral
    }

    pub(crate) fn ephemeral_for(&self, reading: &str) -> Option<&EphemeralEntry> {
        self.work.ephemeral.iter().find(|e| e.reading == reading)
    }

    pub(crate) fn is_ephemeral(&self, reading: &str, surface: &str) -> bool {
        self.work
            .ephemeral
            .iter()
            .any(|e| e.reading == reading && e.surface == surface)
    }

    /// Appends out-of-base-dictionary `WorkContext` ephemeral/derived entries
    /// after active `M3`/`M4` personal OOV words for whole-sentence LM scoring.
    pub(crate) fn extra_lattice_words_for_lm<'a>(
        &'a self,
        view: View<'_>,
        text: &str,
    ) -> Vec<LatticeExtraWord<'a>> {
        let mut out = self.personal_oov_words(view, text, false);
        if text.is_empty() {
            return out;
        }
        for (entries, is_eph) in [
            (&self.work.ephemeral, true),
            (&self.work.derived_oov, false),
        ] {
            for e in entries {
                if out.len() >= MAX_EXTRA_LATTICE_WORDS {
                    break;
                }
                let r_chars = e.reading.chars().count();
                if (2..=MAX_PERSONAL_OOV_READING_CHARS).contains(&r_chars)
                    && is_eligible_personal_oov_surface(&e.surface)
                    && text.contains(&e.reading)
                    && !has_base_entry(view, &e.reading, &e.surface)
                    && !out
                        .iter()
                        .any(|x| x.reading == e.reading && x.surface == e.surface)
                {
                    let cost = if is_eph {
                        EPHEMERAL_CANDIDATE_COST as i32
                    } else {
                        personal_oov_cost_for_reading(&e.reading)
                    };
                    out.push(LatticeExtraWord {
                        reading: &e.reading,
                        surface: &e.surface,
                        cost,
                    });
                }
            }
        }
        out
    }

    /// Collects `(full_reading, sub_words)` from active `WorkContext` terms,
    /// ephemeral entries, and learned context pairs occurring inside `reading_text`.
    pub(crate) fn matching_context_terms(
        &self,
        view: View<'_>,
        reading_text: &str,
    ) -> Vec<(String, Vec<(String, String)>)> {
        if reading_text.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<(String, Vec<(String, String)>)> = Vec::new();
        let mut push_unique = |full_r: String, sub_words: Vec<(String, String)>| {
            if full_r.chars().count() >= 2
                && !sub_words.is_empty()
                && reading_text.contains(&full_r)
                && !out.iter().any(|(er, ew)| er == &full_r && ew == &sub_words)
            {
                out.push((full_r, sub_words));
            }
        };
        let mut emit_surface_term = |term_surf: &str, allow_multi_decomp: bool| {
            for subs in surface_reading_decompositions(view, term_surf, allow_multi_decomp) {
                let full_r: String = subs.iter().map(|(r, _)| r.as_str()).collect();
                push_unique(full_r, subs);
            }
        };
        for term_surf in &self.work.terms {
            emit_surface_term(term_surf, true);
        }
        for sub_surf in &self.work.subterms {
            emit_surface_term(sub_surf, false);
        }
        for e in self.work.ephemeral.iter().chain(&self.work.derived_oov) {
            push_unique(
                e.reading.clone(),
                vec![(e.reading.clone(), e.surface.clone())],
            );
        }
        self.append_matching_learner_pair_terms(view, reading_text, &mut push_unique);
        out
    }

    /// True when `cand_path` introduces at least one exact `WorkContext` term
    /// or ephemeral surface not already present in `base_path`.
    pub(crate) fn path_introduces_exact_context_term(
        &self,
        base_path: &SentencePath,
        cand_path: &SentencePath,
    ) -> bool {
        if cand_path.words.iter().any(|cw| {
            let is_synth_derived =
                !cw.from_dictionary && self.is_derived_oov_only(&cw.reading, &cw.surface);
            !is_synth_derived
                && (self.has_exact_term(&cw.surface) || self.is_ephemeral(&cw.reading, &cw.surface))
                && !base_path.words.iter().any(|bw| bw.surface == cw.surface)
        }) {
            return true;
        }
        if cand_path.words.len() >= 2 && !self.work.terms.is_empty() {
            let base_full = base_path.surface();
            for a in 0..cand_path.words.len() {
                let mut acc = String::new();
                for (offset, w) in cand_path.words[a..cand_path.words.len().min(a + 4)]
                    .iter()
                    .enumerate()
                {
                    if !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface) {
                        break;
                    }
                    acc.push_str(&w.surface);
                    if offset > 0 && self.has_exact_term(&acc) && !base_full.contains(&acc) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// True when `cand_path` introduces a symmetric 2-kanji sub-compound anchor
    /// with `WorkContext` not already in `base_path` (Stage-4 shortlist only).
    pub(crate) fn path_introduces_context_subterm(
        &self,
        base_path: &SentencePath,
        cand_path: &SentencePath,
    ) -> bool {
        if self.work.terms.is_empty()
            && self.work.subterms.is_empty()
            && self.work.derived_oov.is_empty()
        {
            return false;
        }
        let base_full = base_path.surface();
        let matches_2kanji_anchor = |stem2: &str| -> bool {
            !base_full.contains(stem2)
                && (self.work.terms.iter().any(|t| t == stem2)
                    || self.work.subterms.iter().any(|st| st == stem2))
        };
        if cand_path.words.iter().any(|cw| {
            if base_full.contains(&cw.surface) {
                return false;
            }
            if self.work.subterms.iter().any(|st| st == &cw.surface)
                || self
                    .work
                    .derived_oov
                    .iter()
                    .any(|e| e.reading == cw.reading && e.surface == cw.surface)
            {
                return true;
            }
            if cw.from_dictionary {
                let k_chars: Vec<(usize, char)> = cw.surface.char_indices().collect();
                if (3..=5).contains(&k_chars.len())
                    && k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch))
                {
                    let prefix2 = &cw.surface[..k_chars[2].0];
                    let suffix2 = &cw.surface[k_chars[k_chars.len() - 2].0..];
                    if matches_2kanji_anchor(prefix2)
                        || (suffix2 != prefix2 && matches_2kanji_anchor(suffix2))
                    {
                        return true;
                    }
                }
            }
            false
        }) {
            return true;
        }
        if cand_path.words.len() >= 2 && !self.work.subterms.is_empty() {
            for pair in cand_path.words.windows(2) {
                let acc = format!("{}{}", pair[0].surface, pair[1].surface);
                if self.work.subterms.iter().any(|st| st == &acc) && !base_full.contains(&acc) {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn has_exact_term(&self, surface: &str) -> bool {
        self.work.terms.iter().any(|term| term == surface)
    }

    pub(super) fn is_derived_oov_only(&self, reading: &str, surface: &str) -> bool {
        !self.is_ephemeral(reading, surface)
            && self
                .work
                .derived_oov
                .iter()
                .any(|e| e.reading == reading && e.surface == surface)
    }

    pub(super) fn matches_stem(&self, surface: &str) -> bool {
        !self.work.stems.is_empty()
            && extract_kanji_stem(surface)
                .is_some_and(|stem| self.work.stems.iter().any(|s| s == stem))
    }
}
