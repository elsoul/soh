//! Explicit-choice recording, LRU eviction, 1-step undo (`forget_last`), and deletion.

use std::collections::HashMap;

use super::{
    LearnerError, LearningEvent, PairEntry, PersonalLearner, UnigramEntry, MAX_LEARNER_COUNT,
    MAX_LEARNER_HISTORY, MAX_LEARNER_PAIRS, MAX_LEARNER_TEXT_CHARS, MAX_LEARNER_UNIGRAMS,
};

impl PersonalLearner {
    /// Records one explicit non-script-form user candidate selection.
    ///
    /// Strictly separates context-conditioned pairs from standalone/leading
    /// unigrams:
    /// - When `prev_surface` is `Some(prev)` (a 2nd+ segment), records ONLY
    ///   `pairs[(prev, reading)] -> surface` and never writes to `unigrams`
    ///   (zero unigram contamination of unrelated sentences).
    /// - When `prev_surface` is `None` (standalone or leading segment),
    ///   records ONLY `unigrams[reading] -> surface`.
    ///
    /// Invalid or overlong (`> 32` scalar values, empty, or containing control
    /// characters) inputs are ignored without changing state.
    pub fn record_explicit_choice(
        &self,
        prev_surface: Option<&str>,
        reading: &str,
        surface: &str,
    ) -> Result<(), LearnerError> {
        if !is_valid_text(reading) || !is_valid_text(surface) {
            return Ok(());
        }
        let valid_prev = match prev_surface {
            Some(prev) if is_valid_text(prev) => Some(prev),
            Some(_) => return Ok(()),
            None => None,
        };
        let mut state = self.lock()?;

        state.seq = state.seq.saturating_add(1);
        let seq = state.seq;

        let event = if let Some(prev) = valid_prev {
            let key = (prev.to_owned(), reading.to_owned());
            let old = state.pairs.get(&key).cloned();
            if let Some(entry) = state.pairs.get_mut(&key) {
                if entry.surface == surface {
                    entry.count = entry.count.saturating_add(1).min(MAX_LEARNER_COUNT);
                    entry.last_seq = seq;
                } else {
                    // Instant 1-step recovery overwrite when user chooses a new surface.
                    entry.surface = surface.to_owned();
                    entry.count = 1;
                    entry.last_seq = seq;
                }
            } else {
                if state.pairs.len() >= MAX_LEARNER_PAIRS {
                    evict_lru_pair(&mut state.pairs);
                }
                state.pairs.insert(
                    key,
                    PairEntry {
                        surface: surface.to_owned(),
                        count: 1,
                        last_seq: seq,
                    },
                );
            }
            LearningEvent {
                reading: reading.to_owned(),
                wrote_unigram: false,
                prev_unigram: None,
                prev_surface: Some(prev.to_owned()),
                prev_pair: old,
            }
        } else {
            let prev_unigram = state.unigrams.get(reading).cloned();
            if let Some(entry) = state.unigrams.get_mut(reading) {
                if entry.surface == surface {
                    entry.count = entry.count.saturating_add(1).min(MAX_LEARNER_COUNT);
                    entry.last_seq = seq;
                } else {
                    // Instant 1-step recovery overwrite when user chooses a new surface.
                    entry.surface = surface.to_owned();
                    entry.count = 1;
                    entry.last_seq = seq;
                }
            } else {
                if state.unigrams.len() >= MAX_LEARNER_UNIGRAMS {
                    evict_lru_unigram(&mut state.unigrams);
                }
                state.unigrams.insert(
                    reading.to_owned(),
                    UnigramEntry {
                        surface: surface.to_owned(),
                        count: 1,
                        last_seq: seq,
                    },
                );
            }
            LearningEvent {
                reading: reading.to_owned(),
                wrote_unigram: true,
                prev_unigram,
                prev_surface: None,
                prev_pair: None,
            }
        };

        state.history.push_back(event);
        while state.history.len() > MAX_LEARNER_HISTORY {
            state.history.pop_front();
        }
        state.revision = state.revision.saturating_add(1);
        Ok(())
    }

    /// Undoes the most recently recorded learning event, restoring the prior
    /// unigram and/or pair state cleanly. Returns `true` if an event was undone.
    pub fn forget_last(&self) -> Result<bool, LearnerError> {
        let mut state = self.lock()?;
        let Some(event) = state.history.pop_back() else {
            return Ok(false);
        };
        if event.wrote_unigram {
            match event.prev_unigram {
                Some(old) => {
                    if !state.unigrams.contains_key(&event.reading)
                        && state.unigrams.len() >= MAX_LEARNER_UNIGRAMS
                    {
                        evict_lru_unigram(&mut state.unigrams);
                    }
                    state.unigrams.insert(event.reading.clone(), old);
                }
                None => {
                    state.unigrams.remove(&event.reading);
                }
            }
        }
        if let Some(prev_surface) = event.prev_surface {
            let key = (prev_surface, event.reading);
            match event.prev_pair {
                Some(old) => {
                    if !state.pairs.contains_key(&key) && state.pairs.len() >= MAX_LEARNER_PAIRS {
                        evict_lru_pair(&mut state.pairs);
                    }
                    state.pairs.insert(key, old);
                }
                None => {
                    state.pairs.remove(&key);
                }
            }
        }
        state.revision = state.revision.saturating_add(1);
        Ok(true)
    }

    /// Removes every learned unigram and context pair matching `reading`, and
    /// purges matching entries from undo history so `forget_last` cannot
    /// resurrect forgotten entries. Returns the total count of removed entries.
    pub fn forget_reading(&self, reading: &str) -> Result<u32, LearnerError> {
        if reading.is_empty() {
            return Ok(0);
        }
        let mut state = self.lock()?;
        let mut removed = 0u32;
        if state.unigrams.remove(reading).is_some() {
            removed = removed.saturating_add(1);
        }
        let before_pairs = state.pairs.len();
        state.pairs.retain(|(_, r), _| r != reading);
        let removed_pairs = before_pairs.saturating_sub(state.pairs.len());
        removed = removed.saturating_add(u32::try_from(removed_pairs).unwrap_or(u32::MAX));

        state.history.retain(|ev| ev.reading != reading);
        if removed > 0 {
            state.revision = state.revision.saturating_add(1);
        }
        Ok(removed)
    }

    /// Removes every entry and undo event from the store.
    pub fn clear(&self) -> Result<(), LearnerError> {
        let mut state = self.lock()?;
        if !state.unigrams.is_empty() || !state.pairs.is_empty() || !state.history.is_empty() {
            state.unigrams.clear();
            state.pairs.clear();
            state.history.clear();
            state.revision = state.revision.saturating_add(1);
        }
        Ok(())
    }
}

pub(super) fn is_valid_text(s: &str) -> bool {
    !s.is_empty()
        && s.chars().count() <= MAX_LEARNER_TEXT_CHARS
        && !s
            .chars()
            .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
}

fn evict_lru_unigram(map: &mut HashMap<String, UnigramEntry>) {
    if let Some(victim) = map
        .iter()
        .min_by(|(ka, va), (kb, vb)| va.last_seq.cmp(&vb.last_seq).then_with(|| ka.cmp(kb)))
        .map(|(k, _)| k.clone())
    {
        map.remove(&victim);
    }
}

fn evict_lru_pair(map: &mut HashMap<(String, String), PairEntry>) {
    if let Some(victim) = map
        .iter()
        .min_by(|(ka, va), (kb, vb)| va.last_seq.cmp(&vb.last_seq).then_with(|| ka.cmp(kb)))
        .map(|(k, _)| k.clone())
    {
        map.remove(&victim);
    }
}
