//! No typed character is lost or doubled (contract sections 4.1 and 4.5):
//! whatever was typed ends up, exactly once, either in a commit or in the
//! preedit. Pseudo-random key sequences with fixed seeds; all text is
//! synthetic.

mod common;

use common::Typist;
use soh_core::{InputMode, Key, Modifiers, State};

/// A small deterministic generator (a linear congruential one): the tests
/// must not depend on a clock or on an external crate.
struct Sequence(u64);

impl Sequence {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

/// What typing `keys` into a fresh composition reads as.
fn reading_of(keys: &str) -> String {
    common::enter_commits(keys)
}

/// Words and fragments to type: entries of the built-in dictionary, text no
/// entry covers, digits, symbols, spellings that never become kana.
const PIECES: &[&str] = &[
    "kyouha",
    "ishani",
    "iku",
    "kanji",
    "sushi",
    "henyo",
    "watashino",
    "namaeha",
    "nakanodesu",
    "kousuru",
    "hitsuyouga",
    "aru",
    "posuta-wo",
    "suru",
    "yoshinoya",
    "nihongo",
    "3nin",
    "123",
    "3.5",
    "1,000",
    "n",
    "nn",
    "ky",
    "k",
    "xts",
    "qq",
    "matcha",
    "kitte",
    ",",
    ".",
    "-",
    "!",
    "(",
    ")",
    "hon",
    "shinbun",
    "a",
    "i",
    "u",
    "@",
    "#",
    "ny",
    "tt",
];

#[test]
fn converted_text_committed_in_hiragana_is_exactly_the_reading() {
    for seed in 0..40u64 {
        let mut random = Sequence(seed * 7919 + 1);
        let mut typist = Typist::new();
        let mut committed = String::new();
        let mut expected = String::new();
        for _ in 0..12 {
            // One composition: a few pieces typed one after another.
            let mut keys = String::new();
            for _ in 0..1 + random.below(4) {
                keys.push_str(random.pick(PIECES));
            }
            if !typist.session.state().eq(&State::Idle) {
                panic!("seed {seed}: a round starts idle");
            }
            // The first key must be able to start a composition.
            if keys.starts_with(['@', '#']) {
                keys.insert(0, 'a');
            }
            for c in keys.chars() {
                let seen = typist.char(c);
                committed.push_str(&seen.commit);
            }
            expected.push_str(&reading_of(&keys));

            // Leave the composition by one of the ways that keep the text.
            match random.below(6) {
                0 => committed.push_str(&typist.key(Key::Enter).commit),
                1 => committed.push_str(&typist.commit().commit),
                2 => {
                    let command = Modifiers {
                        command: true,
                        ..Modifiers::NONE
                    };
                    committed.push_str(&typist.key_with(Key::Char('v'), command).commit);
                }
                3 => {
                    committed.push_str(&typist.set_mode(InputMode::Direct).commit);
                    typist.set_mode(InputMode::Hiragana);
                }
                _ => {
                    // Convert, wander and resize at random, then put every
                    // segment back into hiragana and commit.
                    let mut seen = typist.key(Key::Space);
                    assert_eq!(seen.state, State::Converting, "seed {seed}");
                    for _ in 0..random.below(12) {
                        seen = match random.below(9) {
                            0 => typist.key(Key::Space),
                            1 => typist.key(Key::Up),
                            2 => typist.key(Key::Left),
                            3 => typist.key(Key::Right),
                            4 => typist.shift(Key::Left),
                            5 => typist.shift(Key::Right),
                            6 => typist.control(random.pick(&['k', 'l', ';', ':'])),
                            7 => {
                                // Out to the kana and back in.
                                typist.key(Key::Escape);
                                typist.key(Key::Space)
                            }
                            _ => typist.key(Key::End),
                        };
                        assert_eq!(seen.state, State::Converting, "seed {seed}");
                        // The readings of the segments are always the whole
                        // reading, in order.
                        assert_eq!(
                            typist.readings().replace('｜', ""),
                            reading_of(&keys),
                            "seed {seed}"
                        );
                    }
                    // Put every segment back on its reading and commit:
                    // Control+J selects the reading for segments with kana;
                    // segments without kana have no hiragana form (contract
                    // section 4.2), so select their reading candidate by id.
                    for segment in 0..seen.segment_count {
                        let focused = typist.focus(segment);
                        let list = typist.candidates();
                        let reading = list[0].reading.clone();
                        if soh_core::text::has_kana(&reading) {
                            typist.control('j');
                        } else {
                            let id = list.iter().find(|c| c.text == reading).unwrap().id;
                            typist.select(focused.candidate_list_id, id).unwrap();
                        }
                    }
                    committed.push_str(&typist.key(Key::Enter).commit);
                }
            }
            assert_eq!(typist.snapshot().state, State::Idle, "seed {seed}");
            assert_eq!(committed, expected, "seed {seed}, after {keys:?}");
        }
    }
}

#[test]
fn the_next_key_after_a_conversion_commits_it_and_keeps_itself() {
    for seed in 0..20u64 {
        let mut random = Sequence(seed * 104_729 + 3);
        let mut typist = Typist::new();
        let mut committed = String::new();
        let mut expected = String::new();
        let mut current = String::new();
        for _ in 0..30 {
            let piece = random.pick(PIECES);
            for c in piece.chars() {
                if typist.snapshot().state == State::Converting {
                    // The next key ends the conversion. Hiragana first, so
                    // that what it commits is the reading.
                    let count = typist.snapshot().segment_count;
                    for segment in 0..count {
                        typist.focus(segment);
                        typist.control('j');
                    }
                    expected.push_str(&reading_of(&current));
                    current.clear();
                }
                let before = typist.snapshot().state;
                let seen = typist.char(c);
                committed.push_str(&seen.commit);
                if seen.handled {
                    current.push(c);
                } else {
                    // A character that cannot start a composition: while
                    // converting it committed the conversion, and in both
                    // cases the character itself goes to the application.
                    assert!(matches!(c, '@' | '#'), "seed {seed}: {c:?}");
                    assert_ne!(before, State::Composing);
                    assert_eq!(seen.state, State::Idle);
                }
            }
            if random.below(3) == 0 && typist.snapshot().state == State::Composing {
                typist.key(Key::Space);
            }
        }
        // Whatever is left is still on screen.
        let left = typist.snapshot();
        match left.state {
            State::Idle => assert!(current.is_empty()),
            State::Composing => committed.push_str(&typist.key(Key::Enter).commit),
            State::Converting => {
                for segment in 0..left.segment_count {
                    typist.focus(segment);
                    typist.control('j');
                }
                committed.push_str(&typist.key(Key::Enter).commit);
            }
        }
        expected.push_str(&reading_of(&current));
        assert_eq!(committed, expected, "seed {seed}");
    }
}

#[test]
fn editing_with_the_caret_matches_a_plain_text_buffer() {
    // After an uppercase letter every character is kept as typed, so the
    // preedit must behave exactly like a text buffer with a caret.
    let characters: Vec<char> = "abcxyzKN019.,-!?@#'あ漢é🍣𠮷".chars().collect();
    for seed in 0..60u64 {
        let mut random = Sequence(seed * 31_337 + 11);
        let mut typist = Typist::new();
        let mut model: Vec<char> = vec!['Q'];
        let mut caret = 1usize;
        typist.char('Q');
        for step in 0..120 {
            match random.below(10) {
                0 => {
                    typist.key(Key::Left);
                    caret = caret.saturating_sub(1);
                }
                1 => {
                    typist.key(Key::Right);
                    caret = (caret + 1).min(model.len());
                }
                2 => {
                    typist.key(Key::Backspace);
                    if caret > 0 {
                        caret -= 1;
                        model.remove(caret);
                    }
                }
                3 => {
                    typist.key(Key::DeleteForward);
                    if caret < model.len() {
                        model.remove(caret);
                    }
                }
                4 => {
                    if random.below(2) == 0 {
                        typist.key(Key::Home);
                        caret = 0;
                    } else {
                        typist.key(Key::End);
                        caret = model.len();
                    }
                }
                _ => {
                    let c = random.pick(&characters);
                    typist.char(c);
                    model.insert(caret, c);
                    caret += 1;
                }
            }
            if model.is_empty() {
                // The composition ended, and with it the as-typed mode.
                assert_eq!(typist.snapshot().state, State::Idle, "seed {seed}");
                typist.char('Q');
                model.push('Q');
                caret = 1;
            }
            let seen = typist.snapshot();
            let text: String = model.iter().collect();
            assert_eq!(seen.preedit, text, "seed {seed}, step {step}");
            let caret_utf16: usize = model[..caret].iter().map(|c| c.len_utf16()).sum();
            assert_eq!(
                seen.caret_utf16 as usize, caret_utf16,
                "seed {seed}, step {step}"
            );
        }
        let text: String = model.iter().collect();
        assert_eq!(typist.key(Key::Enter).commit, text, "seed {seed}");
    }
}

#[test]
fn kana_typed_around_the_caret_is_all_kept() {
    // Kana inserted at random caret positions: the preedit always has every
    // kana that was typed, each once.
    let syllables = [
        "ka", "ki", "ku", "sa", "shi", "ta", "chi", "na", "ni", "ha", "ma", "ya",
    ];
    for seed in 0..30u64 {
        let mut random = Sequence(seed * 271 + 5);
        let mut typist = Typist::new();
        let mut typed: Vec<char> = Vec::new();
        for _ in 0..40 {
            match random.below(5) {
                0 => drop(typist.key(Key::Left)),
                1 => drop(typist.key(Key::Right)),
                2 => drop(typist.key(random.pick(&[Key::Home, Key::End]))),
                _ => {
                    let keys = random.pick(&syllables);
                    let seen = typist.type_str(keys);
                    assert!(seen.commit.is_empty());
                    typed.extend(reading_of(keys).chars());
                }
            }
        }
        let mut shown: Vec<char> = typist.snapshot().preedit.chars().collect();
        shown.sort_unstable();
        typed.sort_unstable();
        assert_eq!(shown, typed, "seed {seed}");
        // A conversion and its way back lose nothing either.
        if !typed.is_empty() {
            let before = typist.snapshot().preedit;
            typist.key(Key::Space);
            assert_eq!(typist.readings().replace('｜', ""), before, "seed {seed}");
            assert_eq!(typist.key(Key::Escape).preedit, before, "seed {seed}");
        }
    }
}
