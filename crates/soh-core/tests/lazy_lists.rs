//! A segment's candidate list is built when the segment is first focused,
//! and is the same whenever that happens (contract section 4.2: the list of
//! a segment is fixed while the segment exists; section 4.8: the work of one
//! key is bounded).

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use common::{Listed, Typist};
use soh_core::generate::{LatticeGenerator, ScriptFormGenerator};
use soh_core::{
    Candidate, CandidateGenerator, Dictionary, DictionaryFirstRanker, Engine, Key, Reading,
    SegmentRequest,
};

/// Counts how many lists were asked for.
struct Counting(Arc<AtomicUsize>);

impl CandidateGenerator for Counting {
    fn generate(
        &self,
        dictionary: &Dictionary,
        request: &SegmentRequest<'_>,
        out: &mut Vec<Candidate>,
    ) {
        self.0.fetch_add(1, Ordering::Relaxed);
        LatticeGenerator.generate(dictionary, request, out);
    }
}

fn counting_typist() -> (Typist, Arc<AtomicUsize>) {
    let lists = Arc::new(AtomicUsize::new(0));
    let engine = Engine::with_parts(
        Dictionary::builtin(),
        vec![
            Box::new(Counting(Arc::clone(&lists))),
            Box::new(ScriptFormGenerator),
        ],
        Box::new(DictionaryFirstRanker),
    );
    (Typist::with_engine(Arc::new(engine)), lists)
}

#[test]
fn one_key_builds_at_most_one_list() {
    let (mut typist, lists) = counting_typist();
    let built = || lists.load(Ordering::Relaxed);
    typist.type_str("kousuruhitsuyougaaru");
    assert_eq!(built(), 0, "typing builds no list");

    // Four segments are shown; only the focused one has its list.
    typist.key(Key::Space);
    assert_eq!(typist.shown(), "こう｜する｜必要が｜ある");
    assert_eq!(built(), 1);
    // Stepping, snapshots and reads build nothing.
    typist.key(Key::Space);
    typist.key(Key::Up);
    typist.candidates();
    typist.segments();
    typist.snapshot();
    assert_eq!(built(), 1);

    // Each segment gets its list when the focus first reaches it.
    typist.key(Key::Right);
    assert_eq!(built(), 2);
    typist.key(Key::Left);
    typist.key(Key::Right);
    assert_eq!(built(), 2, "a list that exists is not built again");
    typist.key(Key::End);
    assert_eq!(built(), 3, "the segment that was skipped still has none");
    typist.key(Key::Left);
    assert_eq!(built(), 4);

    // A resize builds the list of the resized segment; what follows it
    // waits again.
    typist.key(Key::Home);
    typist.shift(Key::Right);
    assert_eq!(built(), 5);
    assert!(typist.snapshot().segment_count >= 2);
    typist.key(Key::Right);
    assert_eq!(built(), 6);

    // Committing reads the text every segment shows and builds nothing.
    let committed = typist.key(Key::Enter);
    assert!(!committed.commit.is_empty());
    assert_eq!(built(), 6);
}

#[test]
fn a_long_reading_costs_one_list_at_the_first_space() {
    let (mut typist, lists) = counting_typist();
    for _ in 0..20 {
        typist.type_str("kyouhaishaniiku");
    }
    let seen = typist.key(Key::Space);
    assert_eq!(seen.segment_count, 60);
    assert_eq!(lists.load(Ordering::Relaxed), 1);
    assert_eq!(typist.key(Key::Enter).commit, "今日は医者に行く".repeat(20));
    assert_eq!(lists.load(Ordering::Relaxed), 1);
}

fn list_of(typist: &mut Typist, segment: u32) -> (u64, Vec<Listed>) {
    let seen = typist.focus(segment);
    (seen.candidate_list_id, typist.candidates())
}

#[test]
fn a_list_is_the_same_whenever_it_is_built() {
    let keys = "watashinonamaehanakanodesu";
    // The whole conversion listed at once, as a tool would.
    let engine = Engine::new();
    let reading = Reading::untyped("わたしのなまえはなかのです");
    let eager: Vec<Vec<String>> = engine
        .convert(&reading, 0..reading.len())
        .into_iter()
        .map(|segment| segment.candidates.into_iter().map(|c| c.surface).collect())
        .collect();
    assert_eq!(eager.len(), 3);

    // Sessions that reach the segments in different orders, with other
    // work in between.
    let orders: [&[u32]; 4] = [&[0, 1, 2], &[2, 1, 0], &[1, 2, 0], &[2, 0, 1]];
    let mut seen: Vec<Vec<(u64, Vec<Listed>)>> = Vec::new();
    for order in orders {
        let mut typist = Typist::converted(keys);
        let mut lists: Vec<(u32, (u64, Vec<Listed>))> = Vec::new();
        for &segment in order {
            typist.focus(segment);
            typist.key(Key::Space);
            typist.key(Key::Up);
            lists.push((segment, list_of(&mut typist, segment)));
        }
        lists.sort_by_key(|(segment, _)| *segment);
        seen.push(lists.into_iter().map(|(_, list)| list).collect());
    }
    for lists in &seen {
        assert_eq!(lists, &seen[0], "the order of focusing makes no difference");
        for (list, expected) in lists.iter().zip(&eager) {
            // Apart from the alphanumeric forms, which follow the typed
            // keys, the lists are those of the engine.
            let texts: Vec<&str> = list.1.iter().map(|c| c.text.as_str()).collect();
            assert_eq!(texts.len(), expected.len());
            assert_eq!(texts[..texts.len() - 2], expected[..expected.len() - 2]);
        }
    }
    // List ids are given when the segments are made, left to right, not
    // when the lists are built.
    let ids: Vec<u64> = seen[1].iter().map(|(id, _)| *id).collect();
    assert!(ids.windows(2).all(|pair| pair[0] < pair[1]), "{ids:?}");
}

#[test]
fn a_segment_that_was_never_focused_commits_what_it_shows() {
    let mut typist = Typist::converted("kyouhaishaniiku");
    // Change the first segment only; the other two never get a list.
    typist.control('k');
    assert_eq!(typist.shown(), "キョウハ｜医者に｜行く");
    let parts = typist.segments();
    assert_eq!(parts[1].text, "医者に");
    assert_eq!(parts[1].reading, "いしゃに");
    assert_eq!((parts[1].start_utf16, parts[1].len_utf16), (4, 3));
    assert_eq!(typist.commit().commit, "キョウハ医者に行く");

    // The same through a resize: the segments after the resized one are
    // shown and committed without being focused.
    let mut typist = Typist::converted("kyouhaishaniiku");
    typist.shift(Key::Left);
    assert_eq!(typist.shown(), "今日｜歯医者に｜行く");
    assert_eq!(typist.key(Key::Enter).commit, "今日歯医者に行く");
}
