use std::sync::Arc;

use crate::composer::Reading;
use crate::context::ConversionBias;

use super::learning::stray_aware_bias_query;
use super::segment::{Conversion, Segment};
use super::types::{InputMode, Response, StaleSelection, State, Unsupported, MAX_RECONVERT_CHARS};
use super::Session;

impl Session {
    /// Selects a candidate of the focused segment by id. The session stays
    /// in the converting state, the focus does not move and no list changes.
    pub fn select_candidate(
        &mut self,
        list_id: u64,
        candidate_id: u64,
    ) -> Result<Response<'_>, StaleSelection> {
        let index = self.find_candidate(list_id, candidate_id)?;
        self.commit.clear();
        if let Some(conversion) = &mut self.conversion {
            if let Some(segment) = conversion.segments.get_mut(conversion.focus) {
                segment.selected = index;
                segment.explicitly_chosen = true;
            }
            conversion.show_candidates = true;
        }
        self.changed();
        Ok(self.response(true, true))
    }

    /// Selects a candidate of the focused segment by id and moves on: the
    /// focus goes to the next segment, or the whole composition is committed
    /// when the focused segment is the last one.
    pub fn choose_candidate(
        &mut self,
        list_id: u64,
        candidate_id: u64,
    ) -> Result<Response<'_>, StaleSelection> {
        let index = self.find_candidate(list_id, candidate_id)?;
        self.commit.clear();
        let mut last = true;
        if let Some(conversion) = &mut self.conversion {
            if let Some(segment) = conversion.segments.get_mut(conversion.focus) {
                segment.selected = index;
                segment.explicitly_chosen = true;
            }
            last = conversion.focus + 1 >= conversion.segments.len();
            if !last {
                conversion.focus += 1;
                conversion.show_candidates = false;
            }
        }
        if last {
            self.commit_composition(true);
        } else {
            self.changed();
        }
        Ok(self.response(true, true))
    }

    /// Starts converting text that is already in the client (contract
    /// section 4.7). Fails, changing nothing, unless the session is idle and
    /// in hiragana mode, the text is 1 to [`MAX_RECONVERT_CHARS`] scalar
    /// values without control characters or line breaks, and a reading can
    /// be derived for all of it.
    pub fn reconvert(&mut self, text: &str) -> Result<Response<'_>, Unsupported> {
        if self.state != State::Idle || self.mode != InputMode::Hiragana {
            return Err(Unsupported);
        }
        let chars = text.chars().count();
        let breaks_line = |c: char| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}');
        if chars == 0 || chars > MAX_RECONVERT_CHARS || text.chars().any(breaks_line) {
            return Err(Unsupported);
        }
        let reading = self.engine.reading_of(text).ok_or(Unsupported)?;
        let reading = Reading::untyped(&reading);
        let lm = self.current_lm();
        let reconvert_recent = self
            .recent_committed
            .strip_suffix(text)
            .unwrap_or("")
            .to_owned();
        let bias =
            self.current_bias_with_recent(reading.slice(0..reading.len()), &reconvert_recent);
        let plan = self
            .engine
            .plan_with(&reading, 0..reading.len(), bias, lm.as_deref());
        if plan.segments.is_empty() {
            return Err(Unsupported);
        }
        self.recent_committed = reconvert_recent;
        self.commit.clear();
        self.composer.clear();
        let segments = Segment::planned(&reading, plan, &mut self.next_list_id);
        self.begin_conversion(reading, segments, Some(text.to_owned()));
        Ok(self.response(true, true))
    }

    /// The display index of a candidate of the focused segment's list.
    fn find_candidate(&self, list_id: u64, candidate_id: u64) -> Result<usize, StaleSelection> {
        let segment = self.focused().ok_or(StaleSelection)?;
        if list_id == 0 || segment.list_id != list_id {
            return Err(StaleSelection);
        }
        segment
            .items
            .iter()
            .position(|item| item.id == candidate_id)
            .ok_or(StaleSelection)
    }

    /// Replaces the composition by a conversion with the given segments,
    /// focused on the first one, every segment on its first candidate.
    pub(super) fn begin_conversion(
        &mut self,
        reading: Reading,
        segments: Vec<Segment>,
        original: Option<String>,
    ) {
        self.conversion = Some(Conversion {
            reading,
            segments,
            focus: 0,
            show_candidates: false,
            original,
        });
        self.state = State::Converting;
        self.changed();
    }

    /// Makes the focused segment one scalar value longer or shorter, fixes
    /// that extent, and converts everything after it again (contract section
    /// 4.5). Segments before the focus keep their lists and selections.
    pub(super) fn resize_focused(&mut self, grow: bool) {
        let lm = self.current_lm();
        let (
            focus,
            start,
            new_end,
            total,
            tail_text,
            prev_focus_surface,
            left_neighbors,
            right_neighbors,
        ) = {
            let Some(conversion) = &self.conversion else {
                return;
            };
            let focus = conversion.focus;
            let Some(segment) = conversion.segments.get(focus) else {
                return;
            };
            let (start, end) = (segment.start, segment.end);
            let total = conversion.reading.len();
            let new_end = if grow {
                if focus + 1 >= conversion.segments.len() || end >= total {
                    return;
                }
                end + 1
            } else {
                if end.saturating_sub(start) <= 1 {
                    return;
                }
                end - 1
            };
            let tail_text = stray_aware_bias_query(&conversion.reading, start..total).into_owned();
            let prev_focus_surface = focus
                .checked_sub(1)
                .and_then(|p| conversion.segments.get(p))
                .map(|s| s.selected_surface().to_owned());
            let left_neighbors: Vec<(String, String)> = conversion.segments
                [focus.saturating_sub(4)..focus]
                .iter()
                .map(|s| (s.selected_surface().to_owned(), s.reading.clone()))
                .collect();
            let mut right_neighbors: Vec<(String, String)> = Vec::new();
            if new_end < end {
                let rem = conversion.reading.slice(new_end..end).to_owned();
                if !rem.is_empty() {
                    right_neighbors.push((rem.clone(), rem));
                }
            }
            for seg in conversion.segments.iter().skip(focus + 1) {
                if right_neighbors.len() >= 4 {
                    break;
                }
                if seg.end <= new_end {
                    continue;
                }
                if seg.start < new_end {
                    let rem = conversion.reading.slice(new_end..seg.end).to_owned();
                    if !rem.is_empty() {
                        right_neighbors.push((rem.clone(), rem));
                    }
                } else {
                    right_neighbors.push((seg.selected_surface().to_owned(), seg.reading.clone()));
                }
            }
            (
                focus,
                start,
                new_end,
                total,
                tail_text,
                prev_focus_surface,
                left_neighbors,
                right_neighbors,
            )
        };
        let bias = self.current_bias_for(&tail_text);
        let work_context_enabled = self.features.work_context();
        let Some(conversion) = &mut self.conversion else {
            return;
        };
        let left_refs: Vec<(&str, &str)> = left_neighbors
            .iter()
            .map(|(s, r)| (s.as_str(), r.as_str()))
            .collect();
        let right_refs: Vec<(&str, &str)> = right_neighbors
            .iter()
            .map(|(s, r)| (s.as_str(), r.as_str()))
            .collect();
        let fixed = self.engine.convert_as_one_with_neighbors(
            &conversion.reading,
            start..new_end,
            prev_focus_surface.as_deref(),
            &left_refs,
            &right_refs,
            bias.clone(),
        );
        let rest_bias = if work_context_enabled {
            let mut prefix = String::new();
            for seg in &conversion.segments[..focus] {
                prefix.push_str(seg.selected_surface());
            }
            if let Some(first) = fixed.candidates.first() {
                prefix.push_str(&first.surface);
            }
            match &bias {
                Some(b) => Some(Arc::new(b.with_appended_lm_left_context(&prefix))),
                None => ConversionBias::from_lm_left_context(&prefix).map(Arc::new),
            }
        } else {
            bias.clone()
        };
        let rest = self.engine.plan_with(
            &conversion.reading,
            new_end..total,
            rest_bias,
            lm.as_deref(),
        );
        conversion.segments.truncate(focus);
        conversion.segments.push(Segment::listed(
            &conversion.reading,
            fixed,
            &mut self.next_list_id,
        ));
        conversion.segments.append(&mut Segment::planned(
            &conversion.reading,
            rest,
            &mut self.next_list_id,
        ));
        conversion.show_candidates = false;
        self.changed();
    }
}
