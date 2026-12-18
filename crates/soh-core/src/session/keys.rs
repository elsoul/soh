use crate::candidate::ScriptForm;
use crate::key::{Key, KeyEvent};

use super::learning::stray_aware_bias_query;
use super::segment::{classify, Action, Segment};
use super::types::{InputMode, Response, State};
use super::Session;

impl Session {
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
}
