use std::sync::Arc;

use crate::candidate::{CandidateSource, ScriptForm, UNRANKED_COST};
use crate::composer::Reading;
use crate::engine::{ConversionPlan, ConvertedSegment, Engine, ListedCandidate};
use crate::key::{Key, KeyEvent};

/// A segment of the current conversion. Its list (content, order, ids) does
/// not change while the segment exists; only `selected` moves.
///
/// The list is built when the segment is first focused, from the plan the
/// segment came from. A plan fixes everything the list depends on, so the
/// list is the same whenever it is built, and one key never builds more than
/// one list. Until then the segment shows the text the plan gave it, which
/// is the first candidate of the list.
#[derive(Debug)]
pub(super) struct Segment {
    /// The scalar values of the reading this segment covers.
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) reading: String,
    /// The alphanumeric spelling of `reading`, for the script forms. Filled
    /// in with the list.
    pub(super) spelling: String,
    pub(super) list_id: u64,
    /// Empty until the list is built.
    pub(super) items: Vec<ListedCandidate>,
    pub(super) selected: usize,
    /// What the segment shows while its list is not built.
    pub(super) shown: String,
    /// The plan the list is built from and the segment's place in it.
    /// `None` once the list is built.
    pub(super) pending: Option<(Arc<ConversionPlan>, usize)>,
    /// Where the selected candidate sits in the preedit; kept by `changed`.
    pub(super) start_utf16: u32,
    pub(super) len_utf16: u32,
    /// True when the user explicitly selected or stepped candidates in this
    /// segment (not via script-form keys). Used by `SESSION_ADAPTATION`.
    pub(super) explicitly_chosen: bool,
}

fn next_id(next_list_id: &mut u64) -> u64 {
    let id = *next_list_id;
    *next_list_id = next_list_id.saturating_add(1);
    id
}

impl Segment {
    /// A segment whose list is built already.
    pub(super) fn listed(
        reading: &Reading,
        converted: ConvertedSegment,
        next_list_id: &mut u64,
    ) -> Segment {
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
    pub(super) fn planned(
        reading: &Reading,
        plan: ConversionPlan,
        next_list_id: &mut u64,
    ) -> Vec<Segment> {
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
    pub(super) fn ensure_listed(&mut self, engine: &Engine, reading: &Reading) {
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
                    typo_recovered: false,
                }];
            }
        }
        self.selected = 0;
    }

    pub(super) fn selected_surface(&self) -> &str {
        match self.items.get(self.selected) {
            Some(item) => &item.surface,
            None => &self.shown,
        }
    }

    /// Selects the candidate that is the given script form of the reading.
    /// Nothing moves when the reading has no such form (contract section
    /// 4.2) or the list does not contain it.
    pub(super) fn select_form(&mut self, form: ScriptForm) {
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
pub(super) struct Conversion {
    pub(super) reading: Reading,
    /// Left to right, covering the reading without gaps. Never empty.
    pub(super) segments: Vec<Segment>,
    pub(super) focus: usize,
    pub(super) show_candidates: bool,
    /// The client's text when the conversion was started by `reconvert`.
    /// Escape commits it back.
    pub(super) original: Option<String>,
}

/// What a key event asks for, after the modifier rules of section 4.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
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

pub(super) fn classify(event: KeyEvent) -> Action {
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
