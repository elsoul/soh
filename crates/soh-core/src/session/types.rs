use crate::candidate::CandidateSource;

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
    /// The conversion was started by [`super::Session::reconvert`].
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
