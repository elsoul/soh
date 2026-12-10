//! One input session: the state machine of contract section 4.1.
//!
//! The session is the single owner of the reading, the caret, the preedit,
//! the segments, their candidate lists and selections, and the input mode.
//! The host renders the [`Response`] of each call and keeps no state machine
//! of its own.

use std::sync::Arc;

use crate::candidate::{CandidateSource, ScriptForm, SentenceReranker, UNRANKED_COST};
use crate::composer::{Composer, Reading};
use crate::context::{
    extract_lm_left_context, has_base_entry, is_shredded_katakana_chimera_surface,
    is_single_char_particle, AdaptationTable, ConversionBias, SessionFeatures, WorkContext,
};
use crate::dict::View;
use crate::engine::{ConversionPlan, ConvertedSegment, Engine, ListedCandidate};
use crate::key::{Key, KeyEvent};
use crate::learner::PersonalLearner;
use crate::text::{is_emoji_surface, utf16_len};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
    /// No composition; the preedit is empty.
    Idle,
    /// Romaji/kana preedit with a caret, no segments.
    Composing,
    /// One or more converted segments are shown.
    Converting,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputMode {
    /// Romaji input that composes Japanese text.
    Hiragana,
    /// Every key is left to the client application.
    Direct,
}

/// Longest text `reconvert` accepts, in Unicode scalar values (contract
/// section 4.7).
pub const MAX_RECONVERT_CHARS: usize = 64;

/// The complete composition state after a call. Borrowed from the session;
/// valid until the session is next mutated.
///
/// Every `*_utf16` field counts UTF-16 code units of `preedit`. No UTF-8 byte
/// offset is exposed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Response<'a> {
    /// False when the event was not consumed. The host applies the rest of
    /// the response as usual and then passes the original event to the client
    /// application. While idle such a response changes nothing. While
    /// composing or converting it means the composition was committed first
    /// (`commit` is not empty, the state is idle).
    pub handled: bool,
    pub state: State,
    /// Increases whenever anything in the response changes. Never decreases
    /// within a session.
    pub generation: u64,
    /// Text to insert into the client before applying `preedit`.
    pub commit: &'a str,
    /// The complete text to display as marked text.
    pub preedit: &'a str,
    pub preedit_len_utf16: u32,
    /// While composing, where the next character is inserted. While
    /// converting, the end of the preedit.
    pub caret_utf16: u32,
    /// The focused segment. The length is 0 unless converting.
    pub focus_start_utf16: u32,
    pub focus_len_utf16: u32,
    /// The list of the focused segment; nonzero exactly while converting.
    pub candidate_list_id: u64,
    pub candidate_count: u32,
    /// Display index of the selected candidate of the focused segment.
    pub selected_index: u32,
    pub segment_count: u32,
    pub focused_segment: u32,
    pub input_mode: InputMode,
    /// The host should show the candidate list of the focused segment.
    pub show_candidates: bool,
    /// The conversion was started by [`Session::reconvert`].
    pub reconverting: bool,
}

/// One candidate of the focused segment, borrowed from the session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateView<'a> {
    pub id: u64,
    pub text: &'a str,
    /// The reading of the focused segment.
    pub reading: &'a str,
    pub source: CandidateSource,
}

/// One segment, borrowed from the session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentView<'a> {
    /// The selected candidate, as shown.
    pub text: &'a str,
    /// The part of the reading the segment covers.
    pub reading: &'a str,
    pub start_utf16: u32,
    pub len_utf16: u32,
}

/// `select_candidate` or `choose_candidate` named a list that is not the
/// focused segment's or an id that is not in it. Nothing changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaleSelection;

/// `reconvert` could not start. Nothing changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsupported;

/// A segment of the current conversion. Its list (content, order, ids) does
/// not change while the segment exists; only `selected` moves.
///
/// The list is built when the segment is first focused, from the plan the
/// segment came from. A plan fixes everything the list depends on, so the
/// list is the same whenever it is built, and one key never builds more than
/// one list. Until then the segment shows the text the plan gave it, which
/// is the first candidate of the list.
#[derive(Debug)]
struct Segment {
    /// The scalar values of the reading this segment covers.
    start: usize,
    end: usize,
    reading: String,
    /// The alphanumeric spelling of `reading`, for the script forms. Filled
    /// in with the list.
    spelling: String,
    list_id: u64,
    /// Empty until the list is built.
    items: Vec<ListedCandidate>,
    selected: usize,
    /// What the segment shows while its list is not built.
    shown: String,
    /// The plan the list is built from and the segment's place in it.
    /// `None` once the list is built.
    pending: Option<(Arc<ConversionPlan>, usize)>,
    /// Where the selected candidate sits in the preedit; kept by `changed`.
    start_utf16: u32,
    len_utf16: u32,
    /// True when the user explicitly selected or stepped candidates in this
    /// segment (not via script-form keys). Used by `SESSION_ADAPTATION`.
    explicitly_chosen: bool,
}

fn next_id(next_list_id: &mut u64) -> u64 {
    let id = *next_list_id;
    *next_list_id = next_list_id.saturating_add(1);
    id
}

impl Segment {
    /// A segment whose list is built already.
    fn listed(reading: &Reading, converted: ConvertedSegment, next_list_id: &mut u64) -> Segment {
        Segment {
            start: converted.range.start,
            end: converted.range.end,
            reading: reading.slice(converted.range).to_owned(),
            spelling: converted.spelling,
            list_id: next_id(next_list_id),
            items: converted.candidates,
            selected: 0,
            shown: String::new(),
            pending: None,
            start_utf16: 0,
            len_utf16: 0,
            explicitly_chosen: false,
        }
    }

    /// The segments of a plan, their lists still to be built.
    fn planned(reading: &Reading, plan: ConversionPlan, next_list_id: &mut u64) -> Vec<Segment> {
        let plan = Arc::new(plan);
        plan.segments
            .iter()
            .enumerate()
            .map(|(index, planned)| Segment {
                start: planned.range.start,
                end: planned.range.end,
                reading: reading.slice(planned.range.clone()).to_owned(),
                spelling: String::new(),
                list_id: next_id(next_list_id),
                items: Vec::new(),
                selected: 0,
                shown: planned.shown.clone(),
                pending: Some((Arc::clone(&plan), index)),
                start_utf16: 0,
                len_utf16: 0,
                explicitly_chosen: false,
            })
            .collect()
    }

    /// Builds the list if it is not built yet.
    fn ensure_listed(&mut self, engine: &Engine, reading: &Reading) {
        let Some((plan, index)) = self.pending.take() else {
            return;
        };
        match engine.list(reading, &plan, index) {
            Some(converted) => {
                self.spelling = converted.spelling;
                self.items = converted.candidates;
            }
            // The plan always has the segment; should it not, the segment
            // keeps what it shows as its only candidate.
            None => {
                self.items = vec![ListedCandidate {
                    id: 1,
                    surface: self.shown.clone(),
                    source: CandidateSource::KanaFallback,
                    cost: UNRANKED_COST,
                }];
            }
        }
        self.selected = 0;
    }

    fn selected_surface(&self) -> &str {
        match self.items.get(self.selected) {
            Some(item) => &item.surface,
            None => &self.shown,
        }
    }

    /// Selects the candidate that is the given script form of the reading.
    /// Nothing moves when the reading has no such form (contract section
    /// 4.2) or the list does not contain it.
    fn select_form(&mut self, form: ScriptForm) {
        let Some(wanted) = form.for_reading(&self.reading, &self.spelling) else {
            return;
        };
        if let Some(index) = self.items.iter().position(|item| item.surface == wanted) {
            self.selected = index;
        }
    }
}

/// The state that exists exactly while converting.
#[derive(Debug)]
struct Conversion {
    reading: Reading,
    /// Left to right, covering the reading without gaps. Never empty.
    segments: Vec<Segment>,
    focus: usize,
    show_candidates: bool,
    /// The client's text when the conversion was started by `reconvert`.
    /// Escape commits it back.
    original: Option<String>,
}

/// What a key event asks for, after the modifier rules of section 4.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Insert(char),
    Space {
        shift: bool,
    },
    Enter,
    Escape,
    Backspace,
    DeleteForward,
    Tab,
    Left {
        shift: bool,
    },
    Right {
        shift: bool,
    },
    Up,
    Down,
    Home,
    End,
    /// Control+I and Control+O.
    Shrink,
    Extend,
    Script(ScriptForm),
    Other,
    /// A Control, Option or Command event the core does not map to an
    /// operation. It belongs to the client application.
    Shortcut,
}

fn classify(event: KeyEvent) -> Action {
    let key = event.key.normalized();
    let modifiers = event.modifiers;
    if modifiers.option || modifiers.command {
        return Action::Shortcut;
    }
    if modifiers.control {
        let Key::Char(c) = key else {
            return Action::Shortcut;
        };
        // The symbols count with or without Shift: `:` is Shift+`;` on some
        // layouts and a key of its own on others.
        match c {
            ';' => return Action::Script(ScriptForm::HalfWidthKatakana),
            ':' => return Action::Script(ScriptForm::HalfWidthAlphanumeric),
            _ => {}
        }
        if modifiers.shift {
            return Action::Shortcut;
        }
        return match c.to_ascii_lowercase() {
            'h' => Action::Backspace,
            'd' => Action::DeleteForward,
            'b' => Action::Left { shift: false },
            'f' => Action::Right { shift: false },
            'a' => Action::Home,
            'e' => Action::End,
            'p' => Action::Up,
            'n' => Action::Down,
            'm' => Action::Enter,
            'i' => Action::Shrink,
            'o' => Action::Extend,
            'j' => Action::Script(ScriptForm::Hiragana),
            'k' => Action::Script(ScriptForm::Katakana),
            'l' => Action::Script(ScriptForm::FullWidthAlphanumeric),
            _ => Action::Shortcut,
        };
    }
    let shift = modifiers.shift;
    match key {
        Key::Char(c) => Action::Insert(c),
        Key::Space => Action::Space { shift },
        Key::Enter => Action::Enter,
        Key::Escape => Action::Escape,
        Key::Backspace => Action::Backspace,
        Key::Tab => Action::Tab,
        Key::Left => Action::Left { shift },
        Key::Right => Action::Right { shift },
        Key::Up => Action::Up,
        Key::Down => Action::Down,
        Key::DeleteForward => Action::DeleteForward,
        Key::Home => Action::Home,
        Key::End => Action::End,
        Key::Other => Action::Other,
    }
}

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

    fn record_recent_committed(&mut self, text: &str) {
        if !self.features.work_context() || text.is_empty() {
            return;
        }
        self.recent_committed.push_str(text);
        self.recent_committed = extract_lm_left_context(&self.recent_committed);
    }

    fn record_current_commit(&mut self) {
        if !self.features.work_context() || self.commit.is_empty() {
            return;
        }
        self.recent_committed.push_str(&self.commit);
        self.recent_committed = extract_lm_left_context(&self.recent_committed);
    }

    fn current_bias_for(&self, reading_text: &str) -> Option<Arc<ConversionBias>> {
        self.current_bias_with_recent(reading_text, &self.recent_committed)
    }

    fn current_bias_with_recent(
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

    fn current_lm(&self) -> Option<Arc<dyn SentenceReranker>> {
        if self.features.lm_rerank() {
            self.lm.clone()
        } else {
            None
        }
    }

    /// Feeds one key event.
    ///
    /// An event that is not handled while idle leaves the session exactly as
    /// it was, including the text lent by the previous response.
    pub fn handle_key(&mut self, event: KeyEvent) -> Response<'_> {
        if self.mode == InputMode::Direct {
            // Direct mode never intercepts keys (`handled = false`), but when
            // `WORK_CONTEXT` is active (never in Secure Event Input) it records
            // plain printable text and spaces into the ephemeral 48-char
            // `recent_committed` fallback so inline half-width digits (`2` ->
            // `2週間`) and English words (`main` -> `mainに追いついて`) survive
            // switching back to Hiragana in apps that do not report surrounding
            // text. Navigation, Enter, Escape, Tab, and shortcuts clear it.
            match classify(event) {
                Action::Space { .. } => {
                    self.record_recent_committed(" ");
                }
                Action::Insert(c) if !c.is_control() && !matches!(c, '\u{2028}' | '\u{2029}') => {
                    let mut buf = [0u8; 4];
                    self.record_recent_committed(c.encode_utf8(&mut buf));
                }
                Action::Backspace if event.key == Key::Backspace && !event.modifiers.control => {
                    self.recent_committed.pop();
                }
                _ => {
                    self.recent_committed.clear();
                }
            }
            return self.response(false, false);
        }
        let action = classify(event);
        match self.state {
            State::Idle => match action {
                Action::Insert(c) if self.engine.romaji().can_start(c) => {
                    self.commit.clear();
                    self.composer.insert(c, self.engine.romaji());
                    self.state = State::Composing;
                    self.changed();
                    self.response(true, true)
                }
                Action::Space { shift: false } => {
                    self.record_recent_committed(" ");
                    self.response(false, false)
                }
                Action::Insert(c) if !c.is_control() && !matches!(c, '\u{2028}' | '\u{2029}') => {
                    let mut buf = [0u8; 4];
                    self.record_recent_committed(c.encode_utf8(&mut buf));
                    self.response(false, false)
                }
                // Everything else while idle (navigation/editing keys, Enter,
                // Escape, Tab, shortcuts, modified keys, line breaks, control
                // chars) may move the caret, edit text, or break paragraphs.
                _ => {
                    self.recent_committed.clear();
                    self.response(false, false)
                }
            },
            State::Composing | State::Converting => {
                if action == Action::Shortcut {
                    // A composition is on screen. Real clients drop marked
                    // text when such a key reaches them and then refuse the
                    // late commit (contract 4.1), so commit first; the host
                    // inserts it and then passes the event on.
                    self.commit_composition(false);
                    self.recent_committed.clear();
                    return self.response(false, true);
                }
                self.commit.clear();
                let handled = if self.state == State::Composing {
                    self.key_while_composing(action);
                    true
                } else {
                    self.key_while_converting(action)
                };
                self.response(handled, true)
            }
        }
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

    fn focused(&self) -> Option<&Segment> {
        if self.state != State::Converting {
            return None;
        }
        let conversion = self.conversion.as_ref()?;
        conversion.segments.get(conversion.focus)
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

    fn key_while_composing(&mut self, action: Action) {
        match action {
            Action::Insert(c) => {
                self.composer.insert(c, self.engine.romaji());
                self.changed();
            }
            Action::Backspace => {
                if self.composer.delete_backward() {
                    self.after_deletion();
                }
            }
            Action::DeleteForward => {
                if self.composer.delete_forward() {
                    self.after_deletion();
                }
            }
            // Shift makes no difference to the arrows while composing.
            Action::Left { .. } => {
                self.composer.move_left();
                self.changed();
            }
            Action::Right { .. } => {
                self.composer.move_right();
                self.changed();
            }
            Action::Home => {
                self.composer.move_home();
                self.changed();
            }
            Action::End => {
                self.composer.move_end();
                self.changed();
            }
            Action::Space { .. } => {
                let reading = self.composer.reading();
                let lm = self.current_lm();
                let query = stray_aware_bias_query(&reading, 0..reading.len());
                let bias = self.current_bias_for(&query);
                let plan = self
                    .engine
                    .plan_with(&reading, 0..reading.len(), bias, lm.as_deref());
                if !plan.segments.is_empty() {
                    let segments = Segment::planned(&reading, plan, &mut self.next_list_id);
                    self.begin_conversion(reading, segments, None);
                }
            }
            Action::Script(form) => {
                let reading = self.composer.reading();
                if !reading.is_empty() {
                    let bias = self.current_bias_for(reading.slice(0..reading.len()));
                    let whole =
                        self.engine
                            .convert_as_one_with(&reading, 0..reading.len(), None, bias);
                    let segment = Segment::listed(&reading, whole, &mut self.next_list_id);
                    self.begin_conversion(reading, vec![segment], None);
                    self.select_form(form);
                }
            }
            Action::Enter => {
                // A trailing `n` is ん at this point (`hon` + Enter -> ほん).
                self.composer.finish();
                self.composer.write_display(&mut self.commit);
                self.record_current_commit();
                self.go_idle();
            }
            Action::Escape => self.go_idle(),
            // Consumed and ignored: there is nothing to step through or
            // resize before a conversion.
            Action::Tab
            | Action::Up
            | Action::Down
            | Action::Shrink
            | Action::Extend
            | Action::Other
            | Action::Shortcut => {}
        }
    }

    fn after_deletion(&mut self) {
        if self.composer.is_empty() {
            self.go_idle();
        } else {
            self.changed();
        }
    }

    /// Returns false when the event must still go to the client application.
    fn key_while_converting(&mut self, action: Action) -> bool {
        match action {
            Action::Space { shift: false } | Action::Down => self.step_selection(true),
            Action::Space { shift: true } | Action::Up => self.step_selection(false),
            Action::Left { shift: false } => self.move_focus(|focus, _| focus.saturating_sub(1)),
            Action::Right { shift: false } => {
                self.move_focus(|focus, last| focus.saturating_add(1).min(last));
            }
            Action::Home => self.move_focus(|_, _| 0),
            Action::End => self.move_focus(|_, last| last),
            Action::Left { shift: true } | Action::Shrink => self.resize_focused(false),
            Action::Right { shift: true } | Action::Extend => self.resize_focused(true),
            Action::Script(form) => self.select_form(form),
            Action::Enter => self.commit_composition(true),
            Action::Escape | Action::Backspace => self.leave_conversion(),
            Action::Insert(c) => {
                // Commit every segment, then let the character start a new
                // composition, or hand it to the client when it cannot.
                let starts = self.engine.romaji().can_start(c);
                self.commit_composition(true);
                if !starts {
                    if !c.is_control() && !matches!(c, '\u{2028}' | '\u{2029}') {
                        let mut buf = [0u8; 4];
                        self.record_recent_committed(c.encode_utf8(&mut buf));
                    } else {
                        self.recent_committed.clear();
                    }
                    return false;
                }
                self.composer.insert(c, self.engine.romaji());
                self.state = State::Composing;
                self.changed();
            }
            Action::Tab | Action::DeleteForward | Action::Other | Action::Shortcut => {}
        }
        true
    }

    /// Replaces the composition by a conversion with the given segments,
    /// focused on the first one, every segment on its first candidate.
    fn begin_conversion(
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

    fn step_selection(&mut self, forward: bool) {
        let Some(conversion) = &mut self.conversion else {
            return;
        };
        if let Some(segment) = conversion.segments.get_mut(conversion.focus) {
            let count = segment.items.len();
            if count > 0 {
                let step = if forward { 1 } else { count - 1 };
                segment.selected = (segment.selected + step) % count;
                segment.explicitly_chosen = true;
            }
        }
        conversion.show_candidates = true;
        self.changed();
    }

    fn move_focus(&mut self, target: impl FnOnce(usize, usize) -> usize) {
        let Some(conversion) = &mut self.conversion else {
            return;
        };
        let last = conversion.segments.len().saturating_sub(1);
        conversion.focus = target(conversion.focus, last).min(last);
        conversion.show_candidates = false;
        self.changed();
    }

    /// Makes the focused segment one scalar value longer or shorter, fixes
    /// that extent, and converts everything after it again (contract section
    /// 4.5). Segments before the focus keep their lists and selections.
    fn resize_focused(&mut self, grow: bool) {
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

    /// Selects a script form of the reading in the focused segment and hides
    /// the candidate list (contract section 4.1). The list itself and the
    /// other segments are left alone.
    fn select_form(&mut self, form: ScriptForm) {
        let Some(conversion) = &mut self.conversion else {
            return;
        };
        if let Some(segment) = conversion.segments.get_mut(conversion.focus) {
            segment.select_form(form);
            segment.explicitly_chosen = false;
        }
        conversion.show_candidates = false;
        self.changed();
    }

    /// Escape or Backspace while converting: back to the kana reading with
    /// the caret at its end, or, for a reconversion, the original text back
    /// into the client.
    fn leave_conversion(&mut self) {
        let Some(conversion) = self.conversion.take() else {
            return;
        };
        match conversion.original {
            Some(original) => {
                self.commit = original;
                self.recent_committed.clear();
                self.go_idle();
            }
            None => {
                self.composer.restore(&conversion.reading);
                self.state = State::Composing;
                self.changed();
            }
        }
    }

    /// Moves the composition into the commit buffer and returns to idle.
    /// Leaves an empty commit when already idle.
    ///
    /// When `record_adaptation` is true and `SESSION_ADAPTATION` is enabled,
    /// segments where the user explicitly chose a non-script-form candidate
    /// are recorded in the session's in-memory short-term adaptation table.
    fn commit_composition(&mut self, record_adaptation: bool) {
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
                                if !item.source.is_script_form()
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

fn stray_aware_bias_query(
    reading: &Reading,
    range: std::ops::Range<usize>,
) -> std::borrow::Cow<'_, str> {
    let raw_slice = reading.slice(range.clone());
    if reading.has_recoverable_stray_romaji() {
        let stray_indices = reading.stray_romaji_in(range);
        if !stray_indices.is_empty() {
            let clean_query: String = raw_slice
                .chars()
                .enumerate()
                .filter(|(i, _)| !stray_indices.iter().any(|s| s.local_idx == *i))
                .map(|(_, c)| c)
                .collect();
            return std::borrow::Cow::Owned(format!("{raw_slice}\0{clean_query}"));
        }
    }
    std::borrow::Cow::Borrowed(raw_slice)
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
    if item_a.source.is_script_form() || item_b.source.is_script_form() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::Modifiers;

    #[test]
    fn session_can_move_between_threads() {
        fn assert_send<T: Send>() {}
        assert_send::<Session>();
    }

    #[test]
    fn control_keys_map_to_operations() {
        let control = |c: char| classify(KeyEvent::with(Key::Char(c), Modifiers::CONTROL));
        assert_eq!(control('h'), Action::Backspace);
        assert_eq!(control('H'), Action::Backspace);
        assert_eq!(control('d'), Action::DeleteForward);
        assert_eq!(control('b'), Action::Left { shift: false });
        assert_eq!(control('f'), Action::Right { shift: false });
        assert_eq!(control('a'), Action::Home);
        assert_eq!(control('e'), Action::End);
        assert_eq!(control('p'), Action::Up);
        assert_eq!(control('n'), Action::Down);
        assert_eq!(control('m'), Action::Enter);
        assert_eq!(control('i'), Action::Shrink);
        assert_eq!(control('o'), Action::Extend);
        assert_eq!(control('j'), Action::Script(ScriptForm::Hiragana));
        assert_eq!(control('k'), Action::Script(ScriptForm::Katakana));
        assert_eq!(
            control('l'),
            Action::Script(ScriptForm::FullWidthAlphanumeric)
        );
        assert_eq!(control(';'), Action::Script(ScriptForm::HalfWidthKatakana));
        assert_eq!(
            control(':'),
            Action::Script(ScriptForm::HalfWidthAlphanumeric)
        );
        for c in ['c', 'g', 'q', 'r', 'z', '1', '.', 'あ'] {
            assert_eq!(control(c), Action::Shortcut, "{c:?}");
        }

        // Shift keeps the symbols and turns the letters into shortcuts.
        let shifted = Modifiers {
            shift: true,
            ..Modifiers::CONTROL
        };
        let control_shift = |c: char| classify(KeyEvent::with(Key::Char(c), shifted));
        assert_eq!(
            control_shift(':'),
            Action::Script(ScriptForm::HalfWidthAlphanumeric)
        );
        assert_eq!(
            control_shift(';'),
            Action::Script(ScriptForm::HalfWidthKatakana)
        );
        assert_eq!(control_shift('K'), Action::Shortcut);
        assert_eq!(control_shift('h'), Action::Shortcut);

        // Caps Lock is not a modifier for this purpose; Option and Command
        // always make a shortcut.
        let caps = Modifiers {
            caps_lock: true,
            ..Modifiers::CONTROL
        };
        assert_eq!(
            classify(KeyEvent::with(Key::Char('K'), caps)),
            Action::Script(ScriptForm::Katakana)
        );
        for modifiers in [
            Modifiers {
                option: true,
                ..Modifiers::CONTROL
            },
            Modifiers {
                command: true,
                ..Modifiers::CONTROL
            },
            Modifiers {
                option: true,
                ..Modifiers::NONE
            },
        ] {
            assert_eq!(
                classify(KeyEvent::with(Key::Char('k'), modifiers)),
                Action::Shortcut
            );
        }
        // Control with a key that is not a character.
        assert_eq!(
            classify(KeyEvent::with(Key::Left, Modifiers::CONTROL)),
            Action::Shortcut
        );
        assert_eq!(
            classify(KeyEvent::with(Key::Char(' '), Modifiers::CONTROL)),
            Action::Shortcut
        );
    }
}
