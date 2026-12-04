//! The hooks a ranker can use to look beyond one segment: the best few
//! paths over the whole reading, the choice of the path that is shown, and
//! the words behind the candidates. The M2 ranker uses none of them; these
//! tests keep the shape in place for a ranker that will.

use std::sync::{Arc, Mutex};

use soh_core::generate::{LatticeGenerator, ScriptFormGenerator};
use soh_core::{
    Candidate, Dictionary, DictionaryFirstRanker, Engine, Key, KeyEvent, Ranker, RankerNeeds,
    Reading, SegmentRequest, SentenceRequest, Session,
};

/// What the probe saw of one `rank` call.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Ranked {
    reading: String,
    /// (number of listed paths, chosen path, segment) when a sentence was
    /// given.
    sentence: Option<(usize, usize, usize)>,
    /// The words of the first candidate.
    first_words: Vec<String>,
}

#[derive(Default)]
struct Seen {
    sentences: Vec<Vec<String>>,
    ranked: Vec<Ranked>,
}

/// Asks for paths and words, chooses the path with a given text when it is
/// listed, and otherwise ranks as the reference ranker does.
struct Probe {
    paths: usize,
    choose: Option<&'static str>,
    seen: Arc<Mutex<Seen>>,
}

impl Ranker for Probe {
    fn needs(&self) -> RankerNeeds {
        RankerNeeds {
            sentence_paths: self.paths,
            words: true,
        }
    }

    fn choose_sentence(&self, sentence: &SentenceRequest<'_>) -> usize {
        let texts: Vec<String> = sentence.paths.iter().map(|path| path.surface()).collect();
        let choice = self
            .choose
            .and_then(|wanted| texts.iter().position(|text| text == wanted));
        self.seen.lock().unwrap().sentences.push(texts);
        // An index that is out of range falls back to the best path.
        choice.unwrap_or(usize::MAX)
    }

    fn rank(&self, request: &SegmentRequest<'_>, candidates: &[Candidate]) -> Vec<usize> {
        self.seen.lock().unwrap().ranked.push(Ranked {
            reading: request.reading.to_owned(),
            sentence: request
                .sentence
                .map(|sentence| (sentence.paths.len(), sentence.chosen, sentence.segment)),
            first_words: candidates
                .first()
                .map(|candidate| {
                    candidate
                        .words
                        .iter()
                        .map(|word| word.surface.clone())
                        .collect()
                })
                .unwrap_or_default(),
        });
        DictionaryFirstRanker.rank(request, candidates)
    }
}

fn probed(paths: usize, choose: Option<&'static str>) -> (Engine, Arc<Mutex<Seen>>) {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let engine = Engine::with_parts(
        Dictionary::builtin(),
        vec![Box::new(LatticeGenerator), Box::new(ScriptFormGenerator)],
        Box::new(Probe {
            paths,
            choose,
            seen: Arc::clone(&seen),
        }),
    );
    (engine, seen)
}

fn shown(engine: &Engine, text: &str) -> String {
    let reading = Reading::untyped(text);
    let segments = engine.convert(&reading, 0..reading.len());
    let texts: Vec<&str> = segments
        .iter()
        .map(|segment| segment.candidates[0].surface.as_str())
        .collect();
    texts.join("｜")
}

#[test]
fn a_ranker_gets_the_best_paths_with_their_words_and_segments() {
    let (engine, seen) = probed(5, None);
    let reading = Reading::untyped("きょうはいしゃにいく");
    let plan = engine.plan(&reading, 0..reading.len());
    assert_eq!(plan.segments.len(), 3);
    let seen = seen.lock().unwrap();
    let listed = &seen.sentences[0];
    assert_eq!(listed.len(), 5, "as many as were asked for");
    assert_eq!(listed[0], "今日は医者に行く", "lowest cost first");
    let mut distinct = listed.clone();
    distinct.sort();
    distinct.dedup();
    assert_eq!(distinct.len(), 5, "each with a different text");
    assert!(seen.ranked.is_empty(), "planning ranks no segment");
}

#[test]
fn each_segment_is_ranked_with_its_place_in_the_sentence_and_the_words_of_its_candidates() {
    let (engine, seen) = probed(3, None);
    assert_eq!(
        shown(&engine, "きょうはいしゃにいく"),
        "今日は｜医者に｜行く"
    );
    let seen = seen.lock().unwrap();
    assert_eq!(
        seen.ranked,
        [
            Ranked {
                reading: "きょうは".to_owned(),
                sentence: Some((3, 0, 0)),
                first_words: vec!["今日".to_owned(), "は".to_owned()],
            },
            Ranked {
                reading: "いしゃに".to_owned(),
                sentence: Some((3, 0, 1)),
                first_words: vec!["医者".to_owned(), "に".to_owned()],
            },
            Ranked {
                reading: "いく".to_owned(),
                sentence: Some((3, 0, 2)),
                first_words: vec!["行く".to_owned()],
            },
        ]
    );
}

#[test]
fn the_chosen_path_decides_the_segments_and_what_they_show() {
    // The reference result first.
    let (reference, _) = probed(8, None);
    assert_eq!(
        shown(&reference, "きょうはいしゃにいく"),
        "今日は｜医者に｜行く"
    );

    // Another listed path with another segmentation.
    let (engine, seen) = probed(8, Some("今日歯医者に行く"));
    {
        let reading = Reading::untyped("きょうはいしゃにいく");
        let plan = engine.plan(&reading, 0..reading.len());
        let listed = seen.lock().unwrap().sentences[0].clone();
        assert!(
            listed.contains(&"今日歯医者に行く".to_owned()),
            "the test needs this path among the listed ones: {listed:?}"
        );
        let texts: Vec<&str> = plan.segments.iter().map(|s| s.shown.as_str()).collect();
        assert_eq!(texts, ["今日", "歯医者に", "行く"]);
    }
    assert_eq!(
        shown(&engine, "きょうはいしゃにいく"),
        "今日｜歯医者に｜行く"
    );
    let ranked = seen.lock().unwrap().ranked.clone();
    let chosen: Vec<Option<(usize, usize, usize)>> =
        ranked.iter().map(|ranked| ranked.sentence).collect();
    let position = chosen[0].unwrap().1;
    assert!(position > 0, "not the lowest-cost path");
    assert_eq!(
        chosen,
        [
            Some((8, position, 0)),
            Some((8, position, 1)),
            Some((8, position, 2))
        ]
    );

    // A path with the same segments and another word: the word that was
    // chosen leads its segment, and the rest of the list is as before.
    let (engine, _) = probed(8, Some("京は医者に行く"));
    let reading = Reading::untyped("きょうはいしゃにいく");
    let segments = engine.convert(&reading, 0..reading.len());
    let first: Vec<&str> = segments[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    assert_eq!(first[0], "京は");
    assert_eq!(first[1], "今日は");
    let reference_segments = reference.convert(&reading, 0..reading.len());
    let mut expected: Vec<&str> = reference_segments[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    expected.retain(|text| *text != "京は");
    assert_eq!(first[1..], expected[..]);
}

#[test]
fn a_session_shows_the_chosen_path_and_a_fixed_segment_has_no_sentence() {
    let (engine, seen) = probed(8, Some("今日歯医者に行く"));
    let mut session = Session::new(Arc::new(engine));
    for c in "kyouhaishaniiku".chars() {
        session.handle_key(KeyEvent::plain(Key::Char(c)));
    }
    let converted = session.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(converted.preedit, "今日歯医者に行く");
    assert_eq!(converted.segment_count, 3);
    assert_eq!(session.segment(1).unwrap().text, "歯医者に");
    // Only the focused segment was ranked so far.
    assert_eq!(seen.lock().unwrap().ranked.len(), 1);

    // A resized segment is ranked on its own; what follows it is planned
    // again, with paths listed for the rest of the reading.
    let before = seen.lock().unwrap().sentences.len();
    session.handle_key(KeyEvent::with(Key::Right, soh_core::Modifiers::SHIFT));
    let seen = seen.lock().unwrap();
    let resized = seen.ranked.last().unwrap();
    assert_eq!(resized.reading, "きょうは");
    assert_eq!(resized.sentence, None);
    assert_eq!(seen.sentences.len(), before + 1);
}

#[test]
fn a_ranker_that_asks_for_nothing_is_given_nothing() {
    let (engine, seen) = probed(0, None);
    assert_eq!(
        shown(&engine, "きょうはいしゃにいく"),
        "今日は｜医者に｜行く"
    );
    let seen = seen.lock().unwrap();
    assert!(seen.sentences.is_empty(), "no choice without listed paths");
    assert!(seen.ranked.iter().all(|ranked| ranked.sentence.is_none()));
    // Words were asked for and are there all the same.
    assert_eq!(seen.ranked[0].first_words, ["今日", "は"]);
}
