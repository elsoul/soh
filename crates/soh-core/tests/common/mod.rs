//! Shared helpers for the integration tests. All text is synthetic.
#![allow(dead_code)]

use std::sync::{Arc, OnceLock};

use soh_core::{
    CandidateSource, Engine, InputMode, Key, KeyEvent, Modifiers, Response, Session, State,
};

/// An owned copy of a response, taken the way a host must copy borrowed text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seen {
    pub handled: bool,
    pub state: State,
    pub generation: u64,
    pub commit: String,
    pub preedit: String,
    pub preedit_len_utf16: u32,
    pub caret_utf16: u32,
    pub focus_start_utf16: u32,
    pub focus_len_utf16: u32,
    pub candidate_list_id: u64,
    pub candidate_count: u32,
    pub selected_index: u32,
    pub segment_count: u32,
    pub focused_segment: u32,
    pub input_mode: InputMode,
    pub show_candidates: bool,
    pub reconverting: bool,
}

/// Copies a response and checks the relations every response must satisfy.
pub fn own(response: Response<'_>) -> Seen {
    assert_eq!(
        response.preedit_len_utf16 as usize,
        response.preedit.encode_utf16().count(),
        "preedit_len_utf16 must equal the UTF-16 length of the preedit"
    );
    assert!(response.caret_utf16 <= response.preedit_len_utf16);
    assert!(
        response.focus_start_utf16 + response.focus_len_utf16 <= response.preedit_len_utf16,
        "the focus is inside the preedit"
    );
    match response.state {
        State::Idle => {
            assert!(response.preedit.is_empty(), "idle has no preedit");
            assert_eq!(response.caret_utf16, 0);
        }
        State::Composing => {
            assert!(!response.preedit.is_empty(), "composing shows a preedit");
            assert_eq!(response.input_mode, InputMode::Hiragana);
        }
        State::Converting => {
            assert!(!response.preedit.is_empty(), "converting shows a preedit");
            assert_eq!(response.input_mode, InputMode::Hiragana);
            assert_ne!(response.candidate_list_id, 0);
            assert!(response.candidate_count >= 1, "a list is never empty");
            assert!(response.selected_index < response.candidate_count);
            assert!(response.segment_count >= 1);
            assert!(response.focused_segment < response.segment_count);
            assert!(response.focus_len_utf16 > 0);
            assert_eq!(
                response.caret_utf16, response.preedit_len_utf16,
                "while converting the caret is at the end"
            );
        }
    }
    if response.state != State::Converting {
        assert_eq!(response.candidate_list_id, 0);
        assert_eq!(response.candidate_count, 0);
        assert_eq!(response.selected_index, 0);
        assert_eq!(response.focus_start_utf16, 0);
        assert_eq!(response.focus_len_utf16, 0);
        assert_eq!(response.segment_count, 0);
        assert_eq!(response.focused_segment, 0);
        assert!(!response.show_candidates);
        assert!(!response.reconverting);
    }
    if !response.handled && !response.commit.is_empty() {
        // The unhandled responses that carry a commit: a shortcut during a
        // composition, or a character that cannot start a composition while
        // converting. Both commit first and leave the session idle.
        assert_eq!(
            response.state,
            State::Idle,
            "an unhandled event that commits leaves the session idle"
        );
    }
    Seen {
        handled: response.handled,
        state: response.state,
        generation: response.generation,
        commit: response.commit.to_owned(),
        preedit: response.preedit.to_owned(),
        preedit_len_utf16: response.preedit_len_utf16,
        caret_utf16: response.caret_utf16,
        focus_start_utf16: response.focus_start_utf16,
        focus_len_utf16: response.focus_len_utf16,
        candidate_list_id: response.candidate_list_id,
        candidate_count: response.candidate_count,
        selected_index: response.selected_index,
        segment_count: response.segment_count,
        focused_segment: response.focused_segment,
        input_mode: response.input_mode,
        show_candidates: response.show_candidates,
        reconverting: response.reconverting,
    }
}

/// A candidate copied out of the session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Listed {
    pub id: u64,
    pub text: String,
    pub reading: String,
    pub source: CandidateSource,
}

/// A segment copied out of the session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub text: String,
    pub reading: String,
    pub start_utf16: u32,
    pub len_utf16: u32,
}

/// Drives one session with key events and checks every response.
pub struct Typist {
    pub session: Session,
    last_generation: u64,
}

impl Typist {
    /// A session on the built-in engine. The tests of one program share one
    /// engine, as the sessions of a host do.
    pub fn new() -> Typist {
        static ENGINE: OnceLock<Arc<Engine>> = OnceLock::new();
        Typist::with_engine(Arc::clone(ENGINE.get_or_init(|| Arc::new(Engine::new()))))
    }

    pub fn with_engine(engine: Arc<Engine>) -> Typist {
        Typist {
            session: Session::new(engine),
            last_generation: 0,
        }
    }

    /// A new session that has typed `keys`.
    pub fn typed(keys: &str) -> Typist {
        let mut typist = Typist::new();
        typist.type_str(keys);
        typist
    }

    /// A new session that has typed `keys` and pressed Space.
    pub fn converted(keys: &str) -> Typist {
        let mut typist = Typist::typed(keys);
        let seen = typist.key(Key::Space);
        assert_eq!(seen.state, State::Converting, "{keys}");
        typist
    }

    fn track(&mut self, seen: Seen) -> Seen {
        assert!(
            seen.generation >= self.last_generation,
            "the generation never decreases"
        );
        self.last_generation = seen.generation;
        self.check_segments(&seen);
        seen
    }

    /// The segment invariants of contract section 5: no overlap, no gap,
    /// the lengths add up to the preedit, the focus is one of them.
    fn check_segments(&self, seen: &Seen) {
        let mut next = 0u32;
        let mut text = String::new();
        for index in 0..seen.segment_count as usize {
            let segment = self
                .session
                .segment(index)
                .expect("every index below segment_count has a segment");
            assert_eq!(segment.start_utf16, next, "segments leave no gap");
            assert_eq!(
                segment.len_utf16 as usize,
                segment.text.encode_utf16().count()
            );
            assert!(segment.len_utf16 > 0);
            assert!(!segment.reading.is_empty());
            if index == seen.focused_segment as usize {
                assert_eq!(seen.focus_start_utf16, segment.start_utf16);
                assert_eq!(seen.focus_len_utf16, segment.len_utf16);
            }
            next += segment.len_utf16;
            text.push_str(segment.text);
        }
        assert!(self.session.segment(seen.segment_count as usize).is_none());
        if seen.state == State::Converting {
            assert_eq!(next, seen.preedit_len_utf16, "segments cover the preedit");
            assert_eq!(text, seen.preedit);
        }
    }

    pub fn event(&mut self, event: KeyEvent) -> Seen {
        let seen = own(self.session.handle_key(event));
        self.track(seen)
    }

    /// An unmodified key.
    pub fn key(&mut self, key: Key) -> Seen {
        self.event(KeyEvent::plain(key))
    }

    pub fn key_with(&mut self, key: Key, modifiers: Modifiers) -> Seen {
        self.event(KeyEvent::with(key, modifiers))
    }

    /// A key with Shift.
    pub fn shift(&mut self, key: Key) -> Seen {
        self.key_with(key, Modifiers::SHIFT)
    }

    /// Control with a character key.
    pub fn control(&mut self, c: char) -> Seen {
        self.key_with(Key::Char(c), Modifiers::CONTROL)
    }

    /// One unmodified character key.
    pub fn char(&mut self, c: char) -> Seen {
        self.key(Key::Char(c))
    }

    /// Types every character of `keys` and returns the last response.
    pub fn type_str(&mut self, keys: &str) -> Seen {
        let mut last = self.snapshot();
        for c in keys.chars() {
            last = self.char(c);
            assert!(last.handled, "a typed character is handled");
        }
        last
    }

    pub fn snapshot(&self) -> Seen {
        let seen = own(self.session.snapshot());
        assert!(!seen.handled, "a snapshot is never 'handled'");
        assert!(seen.commit.is_empty(), "a snapshot never commits");
        self.check_segments(&seen);
        seen
    }

    pub fn commit(&mut self) -> Seen {
        let seen = own(self.session.commit());
        assert!(seen.handled);
        assert_eq!(seen.state, State::Idle);
        self.track(seen)
    }

    pub fn cancel(&mut self) -> Seen {
        let seen = own(self.session.cancel());
        assert!(seen.handled);
        assert_eq!(seen.state, State::Idle);
        assert!(seen.commit.is_empty());
        self.track(seen)
    }

    pub fn set_mode(&mut self, mode: InputMode) -> Seen {
        let seen = own(self.session.set_input_mode(mode));
        assert!(seen.handled);
        assert_eq!(seen.input_mode, mode);
        assert_eq!(seen.state, State::Idle);
        self.track(seen)
    }

    pub fn select(&mut self, list_id: u64, candidate_id: u64) -> Option<Seen> {
        let seen = own(self.session.select_candidate(list_id, candidate_id).ok()?);
        assert!(seen.handled);
        Some(self.track(seen))
    }

    pub fn choose(&mut self, list_id: u64, candidate_id: u64) -> Option<Seen> {
        let seen = own(self.session.choose_candidate(list_id, candidate_id).ok()?);
        assert!(seen.handled);
        Some(self.track(seen))
    }

    pub fn reconvert(&mut self, text: &str) -> Option<Seen> {
        let seen = own(self.session.reconvert(text).ok()?);
        assert!(seen.handled);
        assert!(seen.reconverting);
        assert_eq!(seen.state, State::Converting);
        Some(self.track(seen))
    }

    /// The list of the focused segment in display order; empty when not
    /// converting.
    pub fn candidates(&self) -> Vec<Listed> {
        let count = self.snapshot().candidate_count as usize;
        let listed: Vec<Listed> = (0..count)
            .map(|index| {
                let candidate = self
                    .session
                    .candidate(index)
                    .expect("every index below candidate_count has a candidate");
                Listed {
                    id: candidate.id,
                    text: candidate.text.to_owned(),
                    reading: candidate.reading.to_owned(),
                    source: candidate.source,
                }
            })
            .collect();
        assert!(
            self.session.candidate(count).is_none(),
            "no candidate past the end"
        );
        let mut ids: Vec<u64> = listed.iter().map(|c| c.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), listed.len(), "ids are unique in a list");
        let mut texts: Vec<&str> = listed.iter().map(|c| c.text.as_str()).collect();
        texts.sort_unstable();
        texts.dedup();
        assert_eq!(texts.len(), listed.len(), "no surface appears twice");
        listed
    }

    /// The texts of the focused segment's list in display order.
    pub fn texts(&self) -> Vec<String> {
        self.candidates().into_iter().map(|c| c.text).collect()
    }

    /// Every segment, left to right.
    pub fn segments(&self) -> Vec<Part> {
        let count = self.snapshot().segment_count as usize;
        (0..count)
            .map(|index| {
                let segment = self.session.segment(index).expect("segment in range");
                Part {
                    text: segment.text.to_owned(),
                    reading: segment.reading.to_owned(),
                    start_utf16: segment.start_utf16,
                    len_utf16: segment.len_utf16,
                }
            })
            .collect()
    }

    /// The displayed segments joined with the mark the contract uses for a
    /// segment boundary: `今日は｜医者に｜行く`.
    pub fn shown(&self) -> String {
        let texts: Vec<String> = self.segments().into_iter().map(|part| part.text).collect();
        texts.join("｜")
    }

    /// The readings of the segments, joined the same way.
    pub fn readings(&self) -> String {
        let readings: Vec<String> = self
            .segments()
            .into_iter()
            .map(|part| part.reading)
            .collect();
        readings.join("｜")
    }

    /// Moves the focus to a segment with → and ←.
    pub fn focus(&mut self, segment: u32) -> Seen {
        let mut seen = self.snapshot();
        while seen.focused_segment < segment {
            seen = self.key(Key::Right);
        }
        while seen.focused_segment > segment {
            seen = self.key(Key::Left);
        }
        assert_eq!(seen.focused_segment, segment);
        seen
    }
}

/// The preedit after typing `keys` into a new session.
pub fn preedit_of(keys: &str) -> String {
    Typist::new().type_str(keys).preedit
}

/// What Enter commits after typing `keys` into a new session.
pub fn enter_commits(keys: &str) -> String {
    let mut typist = Typist::typed(keys);
    let committed = typist.key(Key::Enter);
    assert_eq!(committed.state, State::Idle);
    committed.commit
}
