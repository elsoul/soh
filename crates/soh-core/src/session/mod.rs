//! One input session: the state machine of contract section 4.1.
//!
//! The session is the single owner of the reading, the caret, the preedit,
//! the segments, their candidate lists and selections, and the input mode.
//! The host renders the [`Response`] of each call and keeps no state machine
//! of its own.

mod convert;
mod keys;
mod learning;
mod segment;
#[cfg(test)]
mod tests;
mod types;

use std::sync::Arc;

use crate::candidate::SentenceReranker;
use crate::composer::Composer;
use crate::context::{AdaptationTable, SessionFeatures, WorkContext};
use crate::engine::Engine;
use crate::learner::PersonalLearner;
use crate::text::utf16_len;

use segment::{Conversion, Segment};
pub use types::{
    CandidateView, InputMode, Response, SegmentView, StaleSelection, State, Unsupported,
    MAX_RECONVERT_CHARS,
};

pub struct Session {
    engine: Arc<Engine>,
    mode: InputMode,
    state: State,
    /// The text being composed. While converting it still holds what was
    /// typed; Escape puts the reading back into it.
    composer: Composer,
    /// `Some` exactly while `state` is `Converting`.
    conversion: Option<Conversion>,
    generation: u64,
    /// The id the next segment's list gets. Starts at 1 and only grows, so
    /// an id is never reused and 0 always means "no list".
    next_list_id: u64,
    /// Text committed by the latest mutating call; lent out by `Response`.
    commit: String,
    /// The displayed text and caret, kept in sync by `changed`.
    preedit: String,
    preedit_utf16: u32,
    caret_utf16: u32,
    /// Optional M3 features enabled for this session (default: NONE).
    features: SessionFeatures,
    /// Work-context snapshot kept strictly in session memory.
    context: WorkContext,
    /// Ephemeral in-memory trailing text committed in this session (bounded to
    /// `MAX_LM_LEFT_CONTEXT_CHARS`, paragraph-isolated, never persisted, never
    /// exposed to B2 term/ephemeral extraction). Used strictly as a fallback
    /// `lm_left_context` for B3-Ctx when `WORK_CONTEXT` is enabled and the host
    /// supplies no surrounding text.
    recent_committed: String,
    /// Short-term explicit-selection adaptation kept strictly in session memory.
    adaptation: AdaptationTable,
    /// Optional immutable local small language model reranker (contract 4.11).
    lm: Option<Arc<dyn SentenceReranker>>,
    /// Optional shared controllable on-device personal learner (contract 4.12).
    learner: Option<Arc<PersonalLearner>>,
}

impl Session {
    /// A new session, idle and in hiragana mode. It keeps the engine alive
    /// on its own.
    pub fn new(engine: Arc<Engine>) -> Session {
        Session {
            engine,
            mode: InputMode::Hiragana,
            state: State::Idle,
            composer: Composer::new(),
            conversion: None,
            generation: 0,
            next_list_id: 1,
            commit: String::new(),
            preedit: String::new(),
            preedit_utf16: 0,
            caret_utf16: 0,
            features: SessionFeatures::NONE,
            context: WorkContext::default(),
            recent_committed: String::new(),
            adaptation: AdaptationTable::default(),
            lm: None,
            learner: None,
        }
    }

    pub fn state(&self) -> State {
        self.state
    }

    pub fn input_mode(&self) -> InputMode {
        self.mode
    }

    pub fn features(&self) -> SessionFeatures {
        self.features
    }

    /// Enables or disables optional M3 session features (contract sections
    /// 4.9 and 4.10). Never alters an open conversion.
    pub fn set_features(&mut self, features: SessionFeatures) {
        self.features = features;
        if !features.work_context() {
            self.recent_committed.clear();
        }
    }

    /// Replaces the session's in-memory work-context snapshot for `scope_id`
    /// (contract section 4.9). Empty text clears context; overlong text is
    /// truncated to a bounded trailing suffix on UTF-8 scalar boundaries.
    /// Never alters an open conversion.
    pub fn set_context(&mut self, scope_id: u64, text: &str) {
        if text.is_empty() {
            self.clear_context();
        } else {
            self.context = WorkContext::extract(self.engine.dictionary().view(), scope_id, text);
            self.recent_committed.clear();
        }
    }

    /// Clears any work context stored in the session (contract section 4.9).
    /// Never alters an open conversion.
    ///
    /// When the session currently holds host-supplied surrounding context,
    /// also clears `recent_committed`. When `self.context` is already empty
    /// (e.g. hosts such as Linux IBus calling `soh_session_clear_context`
    /// before every `Space` when the client returns `NULL`/empty surrounding
    /// text), `recent_committed` is preserved as the B3-Ctx left-context
    /// fallback; Secure Input (`set_features(0)`), focus loss/reset
    /// (`cancel`/`reset`/idle `commit`), and IDLE/Direct navigation, Enter,
    /// Escape, Tab, or shortcut keys always clear `recent_committed`
    /// unconditionally.
    pub fn clear_context(&mut self) {
        if !self.context.is_empty() {
            self.context.clear();
            self.recent_committed.clear();
        }
    }

    /// Clears any short-term explicit-selection adaptation stored in the
    /// session (contract section 4.10). Never alters an open conversion.
    pub fn clear_adaptation(&mut self) {
        self.adaptation.clear();
    }

    /// Attaches an immutable local small language model reranker to the
    /// session, or detaches any attached model when `None` (contract section
    /// 4.11). Used only on subsequent conversions when
    /// `SessionFeatures::LM_RERANK` is enabled. Never alters an open
    /// conversion.
    pub fn set_lm(&mut self, lm: Option<Arc<dyn SentenceReranker>>) {
        self.lm = lm;
    }

    /// Attaches a shared controllable on-device personal learner to the
    /// session, or detaches when `None` (contract section 4.12). Used only on
    /// subsequent conversions and commits when
    /// `SessionFeatures::PERSONAL_LEARNING` is enabled. Never alters an open
    /// conversion.
    pub fn set_learner(&mut self, learner: Option<Arc<PersonalLearner>>) {
        self.learner = learner;
    }

    /// Commits the composition and returns to idle. While composing, the
    /// pending spelling is settled as Enter does (a trailing `n` is ん).
    /// While converting, the selected candidate of every segment is
    /// committed. The commit is empty when the session was idle.
    pub fn commit(&mut self) -> Response<'_> {
        if self.state == State::Idle {
            // Host-side focus loss or click-elsewhere commit while idle
            // invalidates any tracked caret-adjacent commit history.
            self.recent_committed.clear();
        }
        self.commit_composition(false);
        self.response(true, true)
    }

    /// Discards the composition without committing and returns to idle. The
    /// input mode is kept.
    pub fn cancel(&mut self) -> Response<'_> {
        self.commit.clear();
        self.recent_committed.clear();
        if self.state != State::Idle {
            self.go_idle();
        }
        self.response(true, true)
    }

    /// Returns to idle without relying on any invariant of the current
    /// state. Used to recover a session after a fault was caught at the
    /// boundary. Counters and the input mode are kept, so the generation
    /// still never decreases and list ids are still never reused.
    pub fn reset(&mut self) -> Response<'_> {
        self.commit.clear();
        self.recent_committed.clear();
        self.go_idle();
        self.response(true, true)
    }

    /// The current state, without changing anything.
    pub fn snapshot(&self) -> Response<'_> {
        self.response(false, false)
    }

    /// Switches the input mode. A composition in progress is committed
    /// first, as by [`Session::commit`]. Setting the current mode changes
    /// nothing. Preserves `recent_committed` across inline Hiragana <-> Direct
    /// mode switches within the same field so preceding Japanese, digits, and
    /// English words stay available to B3-Ctx when host surrounding text is
    /// unavailable.
    pub fn set_input_mode(&mut self, mode: InputMode) -> Response<'_> {
        if mode == self.mode {
            return self.response(true, false);
        }
        self.commit_composition(false);
        self.mode = mode;
        self.changed();
        self.response(true, true)
    }

    /// The candidate at a display index of the focused segment's list.
    pub fn candidate(&self, index: usize) -> Option<CandidateView<'_>> {
        let segment = self.focused()?;
        let item = segment.items.get(index)?;
        Some(CandidateView {
            id: item.id,
            text: &item.surface,
            reading: &segment.reading,
            source: item.source,
        })
    }

    /// The segment at an index, left to right.
    pub fn segment(&self, index: usize) -> Option<SegmentView<'_>> {
        if self.state != State::Converting {
            return None;
        }
        let segment = self.conversion.as_ref()?.segments.get(index)?;
        Some(SegmentView {
            text: segment.selected_surface(),
            reading: &segment.reading,
            start_utf16: segment.start_utf16,
            len_utf16: segment.len_utf16,
        })
    }

    fn focused(&self) -> Option<&Segment> {
        if self.state != State::Converting {
            return None;
        }
        let conversion = self.conversion.as_ref()?;
        conversion.segments.get(conversion.focus)
    }

    fn go_idle(&mut self) {
        self.conversion = None;
        self.composer.clear();
        self.state = State::Idle;
        self.changed();
    }

    /// Rebuilds the displayed text from the state and advances the
    /// generation. Called after every change.
    fn changed(&mut self) {
        self.preedit.clear();
        self.caret_utf16 = 0;
        match self.state {
            State::Idle => {}
            State::Composing => {
                self.composer.write_display(&mut self.preedit);
                self.caret_utf16 = self.composer.caret_utf16();
            }
            State::Converting => {
                let mut position = 0u32;
                if let Some(conversion) = &mut self.conversion {
                    // The focused segment always has its list: it is what
                    // the response and the candidate calls read.
                    if let Some(segment) = conversion.segments.get_mut(conversion.focus) {
                        segment.ensure_listed(&self.engine, &conversion.reading);
                    }
                    for segment in &mut conversion.segments {
                        let len = utf16_len(segment.selected_surface());
                        self.preedit.push_str(segment.selected_surface());
                        segment.start_utf16 = position;
                        segment.len_utf16 = len;
                        position = position.saturating_add(len);
                    }
                }
                self.caret_utf16 = position;
            }
        }
        self.preedit_utf16 = utf16_len(&self.preedit);
        self.generation = self.generation.saturating_add(1);
    }

    /// Builds the response. `with_commit` lends the commit buffer; without
    /// it the response carries an empty commit and the buffer is not looked
    /// at (a snapshot, or a call that changed nothing).
    fn response(&self, handled: bool, with_commit: bool) -> Response<'_> {
        let mut response = Response {
            handled,
            state: self.state,
            generation: self.generation,
            commit: if with_commit { &self.commit } else { "" },
            preedit: &self.preedit,
            preedit_len_utf16: self.preedit_utf16,
            caret_utf16: self.caret_utf16,
            focus_start_utf16: 0,
            focus_len_utf16: 0,
            candidate_list_id: 0,
            candidate_count: 0,
            selected_index: 0,
            segment_count: 0,
            focused_segment: 0,
            input_mode: self.mode,
            show_candidates: false,
            reconverting: false,
        };
        let narrow = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        if let (State::Converting, Some(conversion)) = (self.state, &self.conversion) {
            if let Some(segment) = conversion.segments.get(conversion.focus) {
                response.focus_start_utf16 = segment.start_utf16;
                response.focus_len_utf16 = segment.len_utf16;
                response.candidate_list_id = segment.list_id;
                response.candidate_count = narrow(segment.items.len());
                response.selected_index = narrow(segment.selected);
            }
            response.segment_count = narrow(conversion.segments.len());
            response.focused_segment = narrow(conversion.focus);
            response.show_candidates = conversion.show_candidates;
            response.reconverting = conversion.original.is_some();
        }
        response
    }
}
