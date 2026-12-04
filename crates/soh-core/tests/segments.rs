//! Segments (contract sections 4.2 and 4.5): fixed lists, focus, resizing,
//! choosing, and the range invariants of section 5. The helper in `common`
//! checks on every response that the segments do not overlap, leave no gap
//! and add up to the preedit.

mod common;

use common::{Listed, Typist};
use soh_core::limits::MAX_READING_CHARS;
use soh_core::{CandidateSource, Key, State};

/// The list id, the selection and the whole list of every segment.
fn lists(typist: &mut Typist) -> Vec<(u64, u32, Vec<Listed>)> {
    let start = typist.snapshot().focused_segment;
    let count = typist.snapshot().segment_count;
    let mut all = Vec::new();
    for segment in 0..count {
        let seen = typist.focus(segment);
        all.push((
            seen.candidate_list_id,
            seen.selected_index,
            typist.candidates(),
        ));
    }
    typist.focus(start);
    all
}

#[test]
fn a_conversion_starts_on_the_first_candidates_with_the_focus_on_the_first_segment() {
    let mut typist = Typist::typed("watashinonamaehanakanodesu");
    let seen = typist.key(Key::Space);
    assert_eq!(seen.segment_count, 3);
    assert_eq!(seen.focused_segment, 0);
    assert_eq!(typist.shown(), "私の｜名前は｜中野です");
    assert_eq!(typist.readings(), "わたしの｜なまえは｜なかのです");
    let all = lists(&mut typist);
    let mut ids: Vec<u64> = all.iter().map(|(id, _, _)| *id).collect();
    assert!(all.iter().all(|(_, selected, _)| *selected == 0));
    ids.dedup();
    assert_eq!(ids.len(), 3, "every segment has its own list");
    // The candidates of a segment all have that segment's reading.
    for ((_, _, list), reading) in all.iter().zip(["わたしの", "なまえは", "なかのです"])
    {
        assert!(list.iter().all(|candidate| candidate.reading == reading));
    }
}

#[test]
fn a_list_keeps_its_id_content_order_and_selection_while_its_segment_exists() {
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    let before = lists(&mut typist);

    // Select something in every segment, in a scrambled order.
    for (segment, steps) in [(2u32, 2usize), (0, 1), (3, 3), (1, 1)] {
        typist.focus(segment);
        for _ in 0..steps {
            typist.key(Key::Space);
        }
    }
    // Wander around, with every kind of focus movement.
    for key in [
        Key::Home,
        Key::End,
        Key::Left,
        Key::Left,
        Key::Right,
        Key::Home,
    ] {
        typist.key(key);
    }
    let after = lists(&mut typist);
    for (index, ((old_id, _, old_list), (new_id, new_selected, new_list))) in
        before.iter().zip(&after).enumerate()
    {
        assert_eq!(old_id, new_id, "segment {index} kept its list id");
        assert_eq!(
            old_list, new_list,
            "segment {index} kept content, order and ids"
        );
        let expected = [1, 1, 2, 3][index] % old_list.len() as u32;
        assert_eq!(
            *new_selected, expected,
            "segment {index} kept its selection"
        );
    }
    // Moving away and straight back gives the same list and selection.
    let here = typist.focus(2);
    typist.key(Key::Right);
    let back = typist.key(Key::Left);
    assert_eq!(back.candidate_list_id, here.candidate_list_id);
    assert_eq!(back.selected_index, here.selected_index);
    assert_eq!(back.preedit, here.preedit);
}

#[test]
fn shrinking_fixes_the_focused_reading_and_converts_the_rest_again() {
    let mut typist = Typist::converted("kyouhaishaniiku");
    typist.key(Key::Space);
    assert!(typist.snapshot().show_candidates);
    let before = lists(&mut typist);
    let highest = before.iter().map(|(id, _, _)| *id).max().unwrap();

    let seen = typist.shift(Key::Left);
    assert!(seen.handled);
    assert_eq!(seen.focused_segment, 0, "the focus does not move");
    assert!(!seen.show_candidates, "the list is hidden after a resize");
    assert_eq!(typist.readings(), "きょう｜はいしゃに｜いく");
    let after = lists(&mut typist);
    for (id, selected, _) in &after {
        assert!(
            *id > highest,
            "the focused and later segments have new lists"
        );
        assert_eq!(*selected, 0, "and are back on their first candidate");
    }
    // Every list has the reading of its new segment.
    for ((_, _, list), reading) in after.iter().zip(["きょう", "はいしゃに", "いく"]) {
        assert!(list.iter().all(|candidate| candidate.reading == reading));
        assert!(list.iter().any(|candidate| candidate.text == reading));
    }
}

#[test]
fn resizing_leaves_the_segments_before_the_focus_alone() {
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    // Select the second candidate in the first two segments.
    typist.key(Key::Space);
    typist.key(Key::Right);
    typist.key(Key::Space);
    typist.key(Key::Right);
    assert_eq!(typist.shown(), "高｜刷る｜必要が｜ある");
    let before = lists(&mut typist);

    // Shrink the third segment: ひつようが -> ひつよう.
    let seen = typist.shift(Key::Left);
    assert_eq!(seen.focused_segment, 2);
    assert_eq!(typist.readings(), "こう｜する｜ひつよう｜が｜ある");
    let after = lists(&mut typist);
    assert_eq!(after[0], before[0], "list and selection unchanged");
    assert_eq!(after[1], before[1], "list and selection unchanged");
    assert!(after[2].0 > before[3].0);
    assert!(typist.shown().starts_with("高｜刷る｜必要｜"));

    // Extend it twice: it takes one unit at a time from what follows.
    typist.shift(Key::Right);
    assert_eq!(typist.readings(), "こう｜する｜ひつようが｜ある");
    typist.shift(Key::Right);
    assert_eq!(typist.readings(), "こう｜する｜ひつようがあ｜る");
    let grown = lists(&mut typist);
    assert_eq!(grown[0], before[0]);
    assert_eq!(grown[1], before[1]);
    assert_eq!(typist.snapshot().focused_segment, 2);
    // Everything is still committed, in order.
    let committed = typist.key(Key::Enter).commit;
    assert!(committed.starts_with("高刷る"), "{committed}");
}

#[test]
fn resizing_stops_at_one_unit_and_at_the_last_segment() {
    let mut typist = Typist::converted("kousuru");
    assert_eq!(typist.readings(), "こう｜する");
    typist.shift(Key::Left);
    assert_eq!(typist.readings(), "こ｜う｜する");
    // One unit: shrinking changes nothing at all.
    typist.key(Key::Space);
    let before = typist.snapshot();
    let seen = typist.shift(Key::Left);
    assert!(seen.handled);
    assert_eq!(seen.generation, before.generation);
    assert_eq!(seen.candidate_list_id, before.candidate_list_id);
    assert_eq!(seen.selected_index, before.selected_index);
    assert!(seen.show_candidates);
    assert_eq!(typist.readings(), "こ｜う｜する");

    // The last segment: extending changes nothing at all.
    typist.key(Key::End);
    typist.key(Key::Space);
    let before = typist.snapshot();
    let seen = typist.shift(Key::Right);
    assert_eq!(seen.generation, before.generation);
    assert_eq!(seen.candidate_list_id, before.candidate_list_id);
    assert!(seen.show_candidates);
    // Extending the first segment to the end leaves one segment.
    typist.key(Key::Home);
    for _ in 0..3 {
        typist.shift(Key::Right);
    }
    assert_eq!(typist.readings(), "こうする");
    assert_eq!(typist.snapshot().segment_count, 1);
    let before = typist.snapshot();
    assert_eq!(typist.shift(Key::Right).generation, before.generation);
    // A unit is a scalar value: a small kana is one of its own.
    let mut typist = Typist::converted("kyou");
    typist.shift(Key::Left);
    typist.shift(Key::Left);
    assert_eq!(typist.readings(), "き｜ょう");
}

#[test]
fn a_fixed_boundary_lasts_for_one_conversion_only() {
    let mut typist = Typist::converted("kyouhaishaniiku");
    typist.shift(Key::Left);
    assert_eq!(typist.shown(), "今日｜歯医者に｜行く");
    // Back to the reading and convert again: the natural segments return.
    let composing = typist.key(Key::Escape);
    assert_eq!(composing.state, State::Composing);
    assert_eq!(composing.preedit, "きょうはいしゃにいく");
    typist.key(Key::Space);
    assert_eq!(typist.shown(), "今日は｜医者に｜行く");
    // Resizing an earlier segment drops a boundary fixed after it.
    typist.key(Key::Right);
    typist.shift(Key::Left);
    assert_eq!(typist.readings(), "きょうは｜いしゃ｜に｜いく");
    typist.key(Key::Left);
    typist.shift(Key::Left);
    assert_eq!(typist.readings(), "きょう｜はいしゃに｜いく");
}

#[test]
fn a_resized_segment_offers_its_reading_in_every_script() {
    let mut typist = Typist::converted("kyouhaishaniiku");
    typist.shift(Key::Left);
    typist.shift(Key::Left);
    // きょ: no entry has this reading, so the kana leads.
    let readings = typist.readings();
    assert!(readings.starts_with("きょ｜う"), "{readings}");
    assert_eq!(readings.replace('｜', ""), "きょうはいしゃにいく");
    let texts = typist.texts();
    assert_eq!(texts[0], "きょ");
    for form in ["キョ", "ｷｮ", "ｋｙｏ", "kyo"] {
        assert!(texts.iter().any(|text| text == form), "{form} in {texts:?}");
    }
    // The preedit is still the concatenation of the selected candidates.
    let seen = typist.control('k');
    assert!(seen.preedit.starts_with("キョ"));
}

#[test]
fn choosing_moves_to_the_next_segment_and_commits_after_the_last() {
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    typist.key(Key::Right);
    let open = typist.key(Key::Space);
    assert!(open.show_candidates);
    let id = typist
        .candidates()
        .iter()
        .find(|c| c.text == "擦る")
        .unwrap()
        .id;
    let seen = typist.choose(open.candidate_list_id, id).unwrap();
    assert_eq!(seen.state, State::Converting);
    assert_eq!(seen.focused_segment, 2, "the focus moved on");
    assert!(!seen.show_candidates, "and the list is hidden again");
    assert_eq!(seen.commit, "");
    assert_eq!(typist.shown(), "こう｜擦る｜必要が｜ある");

    // Choose the current candidate of each remaining segment.
    let seen = typist.snapshot();
    let id = typist.candidates()[0].id;
    let seen = typist.choose(seen.candidate_list_id, id).unwrap();
    assert_eq!(seen.focused_segment, 3);
    let id = typist
        .candidates()
        .iter()
        .find(|c| c.text == "アル")
        .unwrap()
        .id;
    let done = typist.choose(seen.candidate_list_id, id).unwrap();
    assert_eq!(
        done.state,
        State::Idle,
        "the last segment commits everything"
    );
    assert_eq!(done.commit, "こう擦る必要がアル");
    assert_eq!(done.preedit, "");
    assert!(typist.choose(seen.candidate_list_id, id).is_none());
}

#[test]
fn selecting_only_selects() {
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    typist.key(Key::Right);
    let before = typist.snapshot();
    let id = typist
        .candidates()
        .iter()
        .find(|c| c.text == "刷る")
        .unwrap()
        .id;
    let seen = typist.select(before.candidate_list_id, id).unwrap();
    assert_eq!(seen.state, State::Converting);
    assert_eq!(seen.focused_segment, 1);
    assert_eq!(seen.candidate_list_id, before.candidate_list_id);
    assert!(seen.show_candidates, "selecting asks for the list");
    assert_eq!(typist.shown(), "こう｜刷る｜必要が｜ある");
    // Selecting what is already selected is fine.
    let again = typist.select(before.candidate_list_id, id).unwrap();
    assert_eq!(again.selected_index, seen.selected_index);
    // Ids are not display positions: the list still reads the same.
    assert_eq!(typist.candidates()[0].text, "する");
}

#[test]
fn stale_selections_change_nothing() {
    let mut typist = Typist::new();
    assert!(typist.select(1, 1).is_none(), "not converting");
    assert!(typist.choose(1, 1).is_none());
    typist.type_str("kousuru");
    assert!(typist.select(1, 1).is_none(), "composing");
    let converting = typist.key(Key::Space);
    let first_list = converting.candidate_list_id;
    let first_id = typist.candidates()[1].id;
    typist.key(Key::Right);
    let before = typist.snapshot();
    let second_id = typist.candidates()[1].id;
    for (list, id) in [
        (0, second_id),
        (first_list, first_id),
        (before.candidate_list_id + 50, second_id),
        (before.candidate_list_id, 0),
        (before.candidate_list_id, 9_999),
    ] {
        assert!(typist.select(list, id).is_none(), "select {list} {id}");
        assert!(typist.choose(list, id).is_none(), "choose {list} {id}");
        assert_eq!(typist.snapshot(), before);
    }
    // A resize makes the old list of the focused segment stale.
    typist.shift(Key::Left);
    assert!(typist.select(before.candidate_list_id, second_id).is_none());
    // After the conversion ended everything is stale.
    typist.key(Key::Enter);
    assert!(typist.select(first_list, first_id).is_none());
}

#[test]
fn list_ids_are_never_reused_in_a_session() {
    let mut typist = Typist::new();
    let mut seen_ids: Vec<u64> = Vec::new();
    for round in 0..4 {
        typist.type_str("kyouhaishaniiku");
        typist.key(Key::Space);
        for (id, _, _) in lists(&mut typist) {
            assert!(!seen_ids.contains(&id), "round {round}: id {id} came back");
            assert_ne!(id, 0);
            seen_ids.push(id);
        }
        typist.shift(Key::Left);
        for (id, _, _) in lists(&mut typist) {
            assert!(!seen_ids.contains(&id), "round {round}: id {id} came back");
            seen_ids.push(id);
        }
        match round {
            0 => drop(typist.key(Key::Enter)),
            1 => drop(typist.cancel()),
            2 => {
                typist.key(Key::Escape);
                typist.key(Key::Escape);
            }
            _ => drop(typist.commit()),
        }
    }
    // A second session has its own counter and does not share lists.
    let other = Typist::converted("kanji");
    let id = other.snapshot().candidate_list_id;
    assert!(typist.select(id, 1).is_none());
}

#[test]
fn the_list_is_shown_only_after_stepping_or_selecting() {
    let mut typist = Typist::typed("kousuruhitsuyougaaru");
    assert!(
        !typist.key(Key::Space).show_candidates,
        "first Space: no list"
    );
    assert!(
        typist.key(Key::Space).show_candidates,
        "second Space: the list"
    );
    assert!(!typist.key(Key::Right).show_candidates, "focus moved");
    assert!(typist.key(Key::Down).show_candidates);
    assert!(!typist.shift(Key::Right).show_candidates, "resized");
    assert!(typist.key(Key::Up).show_candidates);
    assert!(!typist.key(Key::End).show_candidates);
    assert!(typist.shift(Key::Space).show_candidates);
    assert!(!typist.key(Key::Home).show_candidates);
    // Back to composing and into a new conversion: hidden again.
    typist.key(Key::Space);
    typist.key(Key::Escape);
    assert!(!typist.snapshot().show_candidates);
    assert!(!typist.key(Key::Space).show_candidates);
}

#[test]
fn a_reading_over_the_limit_is_one_segment_with_the_reading_and_its_katakana() {
    let syllables = MAX_READING_CHARS + 1;
    let mut typist = Typist::new();
    for _ in 0..syllables {
        typist.type_str("ka");
    }
    let seen = typist.key(Key::Space);
    assert_eq!(seen.state, State::Converting);
    assert_eq!(seen.segment_count, 1);
    let hiragana = "か".repeat(syllables);
    let katakana = "カ".repeat(syllables);
    let list = typist.candidates();
    assert_eq!(list.len(), 2);
    assert_eq!(list[0].text, hiragana);
    assert_eq!(list[0].source, CandidateSource::KanaFallback);
    assert_eq!(list[1].text, katakana);
    assert_eq!(list[1].source, CandidateSource::KatakanaFallback);
    assert_eq!(seen.preedit_len_utf16 as usize, syllables);
    // Katakana and hiragana can be selected; the other forms are not there.
    assert_eq!(typist.control('k').selected_index, 1);
    assert_eq!(typist.control(';').selected_index, 1);
    assert_eq!(typist.control('j').selected_index, 0);
    // Shrinking by one unit brings the first part under the limit, where it
    // is searched again; nothing is lost.
    typist.shift(Key::Left);
    assert_eq!(typist.snapshot().segment_count, 2);
    assert!(typist.candidates().len() > 2);
    assert_eq!(typist.readings().replace('｜', ""), hiragana);
    typist.key(Key::Escape);
    assert_eq!(typist.key(Key::Enter).commit, hiragana);

    // Without kana there is no katakana to offer.
    let mut typist = Typist::new();
    typist.type_str(&"A".repeat(syllables));
    typist.key(Key::Space);
    assert_eq!(typist.candidates().len(), 1);
}

#[test]
fn ranges_hold_with_surrogate_pairs_and_combining_marks_in_any_segment() {
    // 𠮷野家の｜ポスターを｜する, with 🍣 selected later on.
    let mut typist = Typist::converted("yoshinoyanoposuta-wosuru");
    assert_eq!(typist.shown(), "𠮷野家の｜ポスターを｜する");
    let parts = typist.segments();
    assert_eq!(
        parts
            .iter()
            .map(|p| (p.start_utf16, p.len_utf16))
            .collect::<Vec<_>>(),
        [(0, 5), (5, 5), (10, 2)]
    );
    // Selecting a shorter candidate in the first segment shifts the others.
    typist.control(':');
    let parts = typist.segments();
    assert_eq!(parts[0].text, "yoshinoyano");
    assert_eq!((parts[1].start_utf16, parts[1].len_utf16), (11, 5));
    typist.control('j');
    assert_eq!(typist.segments()[1].start_utf16, 5);

    // A sentence whose middle segment is 🍣.
    let mut typist = Typist::converted("kyouhasushiwotaberu");
    assert_eq!(typist.shown(), "今日は｜寿司を｜食べる");
    typist.key(Key::Right);
    typist.shift(Key::Left);
    assert_eq!(typist.readings(), "きょうは｜すし｜を｜たべる");
    let position = typist.texts().iter().position(|t| t == "🍣").unwrap();
    for _ in 0..position {
        typist.key(Key::Space);
    }
    let seen = typist.snapshot();
    assert_eq!(typist.shown(), "今日は｜🍣｜を｜食べる");
    assert_eq!((seen.focus_start_utf16, seen.focus_len_utf16), (3, 2));
    assert_eq!(typist.segments()[2].start_utf16, 5);
    assert_eq!(seen.preedit_len_utf16, 9);
    assert_eq!(typist.key(Key::Enter).commit, "今日は🍣を食べる");

    // Characters typed as they are: a combining mark and a wide character.
    let mut typist = Typist::typed("ka");
    typist.char('\u{3099}');
    typist.char('𠮷');
    typist.type_str("nosushi");
    let seen = typist.key(Key::Space);
    assert_eq!(seen.state, State::Converting);
    assert_eq!(typist.readings().replace('｜', ""), "か\u{3099}𠮷のすし");
    typist.key(Key::End);
    typist.key(Key::Home);
}
