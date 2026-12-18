use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use crate::candidate::SentenceReranker;
use crate::composer::{apply_n_omission_sites, Reading};
use crate::context::{
    extract_lm_left_context, has_base_entry, is_shredded_katakana_chimera_surface,
    is_single_char_particle, ConversionBias,
};
use crate::dict::View;
use crate::text::is_emoji_surface;

use super::segment::Segment;
use super::types::State;
use super::Session;

impl Session {
    pub(super) fn record_recent_committed(&mut self, text: &str) {
        if !self.features.work_context() || text.is_empty() {
            return;
        }
        self.recent_committed.push_str(text);
        self.recent_committed = extract_lm_left_context(&self.recent_committed);
    }

    pub(super) fn record_current_commit(&mut self) {
        if !self.features.work_context() || self.commit.is_empty() {
            return;
        }
        self.recent_committed.push_str(&self.commit);
        self.recent_committed = extract_lm_left_context(&self.recent_committed);
    }

    pub(super) fn current_bias_for(&self, reading_text: &str) -> Option<Arc<ConversionBias>> {
        self.current_bias_with_recent(reading_text, &self.recent_committed)
    }

    pub(super) fn current_bias_with_recent(
        &self,
        reading_text: &str,
        recent_committed: &str,
    ) -> Option<Arc<ConversionBias>> {
        let fallback_left = if self.features.lm_rerank() && self.lm.is_some() {
            recent_committed
        } else {
            ""
        };
        ConversionBias::from_session(
            self.features,
            &self.context,
            fallback_left,
            &self.adaptation,
            self.learner.as_deref(),
            reading_text,
        )
        .map(Arc::new)
    }

    pub(super) fn current_lm(&self) -> Option<Arc<dyn SentenceReranker>> {
        if self.features.lm_rerank() {
            self.lm.clone()
        } else {
            None
        }
    }

    /// Moves the composition into the commit buffer and returns to idle.
    /// Leaves an empty commit when already idle.
    ///
    /// When `record_adaptation` is true and `SESSION_ADAPTATION` is enabled,
    /// segments where the user explicitly chose a non-script-form candidate
    /// are recorded in the session's in-memory short-term adaptation table.
    pub(super) fn commit_composition(&mut self, record_adaptation: bool) {
        self.commit.clear();
        match self.state {
            State::Idle => {}
            State::Composing => {
                self.composer.finish();
                self.composer.write_display(&mut self.commit);
                self.record_current_commit();
                self.go_idle();
            }
            State::Converting => {
                if let Some(conversion) = &self.conversion {
                    let adapt = record_adaptation && self.features.session_adaptation();
                    let learn = record_adaptation && self.features.personal_learning();
                    let view = self.engine.dictionary().view();
                    let segs = &conversion.segments;
                    let mut prev_surface: Option<String> = None;
                    let mut idx = 0usize;
                    while idx < segs.len() {
                        let seg = &segs[idx];
                        let shown = seg.selected_surface();
                        self.commit.push_str(shown);

                        // Detect adjacent explicitly-chosen bound-morpheme OOV
                        // compounds (e.g. `未` + `達` -> `みたつ -> 未達`,
                        // `疎` + `結合` -> `そけつごう -> 疎結合`) and record
                        // them atomically as one compound entry rather than
                        // polluting single-character unigrams (`み -> 未`).
                        if let Some(next) = segs.get(idx + 1) {
                            if let Some((comp_reading, comp_surface)) =
                                eligible_oov_bound_compound(view, &conversion.reading, seg, next)
                            {
                                self.commit.push_str(next.selected_surface());
                                if adapt {
                                    self.adaptation.record(&comp_reading, &comp_surface);
                                }
                                if learn {
                                    if let Some(learner) = &self.learner {
                                        let _ = learner.record_explicit_choice(
                                            prev_surface.as_deref(),
                                            &comp_reading,
                                            &comp_surface,
                                        );
                                    }
                                }
                                prev_surface = Some(comp_surface);
                                idx += 2;
                                continue;
                            }
                        }

                        if seg.explicitly_chosen
                            && !conversion.reading.has_stray_romaji_in(seg.start..seg.end)
                        {
                            if let Some(item) = seg.items.get(seg.selected) {
                                if !item.typo_recovered
                                    && !item.source.is_script_form()
                                    && !is_emoji_surface(&item.surface)
                                    && !is_shredded_katakana_chimera_surface(&item.surface)
                                {
                                    if adapt {
                                        self.adaptation.record(&seg.reading, &item.surface);
                                    }
                                    if learn {
                                        if let Some(learner) = &self.learner {
                                            let _ = learner.record_explicit_choice(
                                                prev_surface.as_deref(),
                                                &seg.reading,
                                                &item.surface,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        prev_surface = Some(shown.to_owned());
                        idx += 1;
                    }
                }
                self.record_current_commit();
                self.go_idle();
            }
        }
    }
}

pub(super) fn stray_aware_bias_query(reading: &Reading, range: Range<usize>) -> Cow<'_, str> {
    let raw_slice = reading.slice(range.clone());
    let mut extras: Vec<String> = Vec::new();
    if reading.has_recoverable_stray_romaji() {
        let stray_indices = reading.stray_romaji_in(range.clone());
        if !stray_indices.is_empty() {
            let clean_query: String = raw_slice
                .chars()
                .enumerate()
                .filter(|(i, _)| !stray_indices.iter().any(|s| s.local_idx == *i))
                .map(|(_, c)| c)
                .collect();
            if !clean_query.is_empty() && clean_query != raw_slice {
                extras.push(clean_query);
            }
        }
    }
    if reading.has_n_omission_site() {
        let n_sites = reading.n_omission_sites_in(range);
        if !n_sites.is_empty() {
            let (expanded, _, _) = apply_n_omission_sites(raw_slice, &n_sites);
            if !expanded.is_empty() && expanded != raw_slice {
                extras.push(expanded);
            }
        }
    }
    if extras.is_empty() {
        Cow::Borrowed(raw_slice)
    } else {
        let mut out = String::from(raw_slice);
        for extra in extras {
            out.push('\0');
            out.push_str(&extra);
        }
        Cow::Owned(out)
    }
}

fn is_compound_morpheme_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
            | '々'
            | '\u{30A1}'..='\u{30F6}'
            | 'ー'
    )
}

fn is_compound_morpheme_surface(surface: &str) -> bool {
    !surface.is_empty() && surface.chars().all(is_compound_morpheme_char)
}

/// Detects an adjacent pair of explicitly-chosen non-script-form segments
/// where at least one side is a 1-character bound kanji/katakana morpheme and
/// their concatenation forms a compact out-of-base-dictionary compound word
/// (e.g. `未` + `達` -> `みたつ -> 未達`, `疎` + `結合` -> `そけつごう -> 疎結合`).
fn eligible_oov_bound_compound(
    view: View<'_>,
    reading: &Reading,
    first: &Segment,
    second: &Segment,
) -> Option<(String, String)> {
    if !first.explicitly_chosen || !second.explicitly_chosen {
        return None;
    }
    if first.end != second.start
        || reading.has_stray_romaji_in(first.start..first.end)
        || reading.has_stray_romaji_in(second.start..second.end)
    {
        return None;
    }
    if is_single_char_particle(&first.reading) || is_single_char_particle(&second.reading) {
        return None;
    }
    let item_a = first.items.get(first.selected)?;
    let item_b = second.items.get(second.selected)?;
    if item_a.typo_recovered
        || item_b.typo_recovered
        || item_a.source.is_script_form()
        || item_b.source.is_script_form()
    {
        return None;
    }
    if !is_compound_morpheme_surface(&item_a.surface)
        || !is_compound_morpheme_surface(&item_b.surface)
    {
        return None;
    }
    let a_chars = item_a.surface.chars().count();
    let b_chars = item_b.surface.chars().count();
    let total_surface_chars = a_chars + b_chars;
    if !(a_chars == 1 || b_chars == 1) || !(2..=5).contains(&total_surface_chars) {
        return None;
    }
    let total_reading_chars = first.reading.chars().count() + second.reading.chars().count();
    if !(2..=12).contains(&total_reading_chars) {
        return None;
    }
    let mut comp_reading = String::with_capacity(first.reading.len() + second.reading.len());
    comp_reading.push_str(&first.reading);
    comp_reading.push_str(&second.reading);
    let mut comp_surface = String::with_capacity(item_a.surface.len() + item_b.surface.len());
    comp_surface.push_str(&item_a.surface);
    comp_surface.push_str(&item_b.surface);
    if has_base_entry(view, &comp_reading, &comp_surface) {
        return None;
    }
    Some((comp_reading, comp_surface))
}
