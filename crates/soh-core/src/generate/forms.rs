//! Number notation alternatives ([`number_forms`]) and fixed-order script
//! conversions ([`ScriptFormGenerator`]) for a segment reading.

use crate::candidate::{Candidate, CandidateGenerator, ScriptForm, SegmentRequest};
use crate::dict::Dictionary;
use crate::text::{kanji_digits, kanji_number, to_full_width};

/// The maximal runs of ASCII digits in `text`, as byte ranges.
fn digit_runs(text: &str) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for (offset, c) in text.char_indices() {
        match (c.is_ascii_digit(), start) {
            (true, None) => start = Some(offset),
            (false, Some(from)) => {
                runs.push((from, offset));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(from) = start {
        runs.push((from, text.len()));
    }
    runs
}

/// A conversion with its numbers in other notations: full-width digits,
/// kanji numerals as a number (百二十三), kanji numerals digit by digit
/// (一二三). Empty unless the digits of the reading stand in `surface`
/// exactly as they were typed; a surface whose digits came from somewhere
/// else is left alone.
pub fn number_forms(reading: &str, surface: &str) -> Vec<String> {
    let typed = digit_runs(reading);
    let shown = digit_runs(surface);
    let same = !typed.is_empty()
        && typed.len() == shown.len()
        && typed.iter().zip(&shown).all(|(&(a, b), &(c, d))| {
            reading.get(a..b).is_some() && reading.get(a..b) == surface.get(c..d)
        });
    if !same {
        return Vec::new();
    }
    type Notation = fn(&str) -> Option<String>;
    let notations: [Notation; 3] = [
        |digits| Some(to_full_width(digits)),
        kanji_number,
        kanji_digits,
    ];
    let mut forms: Vec<String> = Vec::new();
    for notation in notations {
        let mut form = String::with_capacity(surface.len() * 2);
        let mut copied = 0usize;
        let mut complete = true;
        for &(from, to) in &shown {
            let (Some(between), Some(written)) = (
                surface.get(copied..from),
                surface.get(from..to).and_then(notation),
            ) else {
                complete = false;
                break;
            };
            form.push_str(between);
            form.push_str(&written);
            copied = to;
        }
        if !complete {
            continue;
        }
        form.push_str(surface.get(copied..).unwrap_or(""));
        if form != surface && !forms.contains(&form) {
            forms.push(form);
        }
    }
    forms
}

/// The script forms of the reading (contract section 4.2): for a reading with
/// kana, all five forms (hiragana, katakana, half-width katakana, full-width
/// and half-width alphanumerics); for a reading without kana (digits, letters
/// or symbols), only full-width and half-width alphanumerics.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScriptFormGenerator;

impl CandidateGenerator for ScriptFormGenerator {
    fn generate(
        &self,
        _dictionary: &Dictionary,
        request: &SegmentRequest<'_>,
        out: &mut Vec<Candidate>,
    ) {
        if request.reading.is_empty() {
            return;
        }
        for form in ScriptForm::ALL {
            if let Some(surface) = form.for_reading(request.reading, request.spelling) {
                if !surface.is_empty() {
                    out.push(Candidate::form(surface, form.source()));
                }
            }
        }
    }
}
