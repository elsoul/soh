//! Integration tests for M3-A work context, ephemeral vocabulary, and
//! in-memory short-term explicit-selection adaptation (contract sections
//! 4.9 and 4.10). All text is synthetic.

use std::sync::Arc;

use soh_core::limits::{MAX_CONTEXT_BYTES, MAX_CONTEXT_CHARS};
use soh_core::{
    CandidateSource, Engine, InputMode, Key, KeyEvent, Modifiers, PersonalLearner,
    SentenceReranker, Session, SessionFeatures, State,
};

fn session() -> Session {
    Session::new(Arc::new(Engine::new()))
}

fn type_str(session: &mut Session, keys: &str) {
    for c in keys.chars() {
        let r = session.handle_key(KeyEvent::plain(Key::Char(c)));
        assert!(r.handled, "key {c:?} should be handled");
    }
}

fn candidates_of(session: &Session) -> Vec<(u64, String, CandidateSource)> {
    let snap = session.snapshot();
    (0..snap.candidate_count as usize)
        .map(|i| {
            let c = session.candidate(i).expect("candidate in range");
            (c.id, c.text.to_owned(), c.source)
        })
        .collect()
}

fn shown_segments(session: &Session) -> Vec<String> {
    let snap = session.snapshot();
    (0..snap.segment_count as usize)
        .map(|i| {
            session
                .segment(i)
                .expect("segment in range")
                .text
                .to_owned()
        })
        .collect()
}

#[test]
fn default_features_are_off_and_ignore_context_and_adaptation() {
    let mut s = session();
    assert_eq!(s.features(), SessionFeatures::NONE);

    // Supplying context while WORK_CONTEXT is off has zero effect.
    s.set_context(1, "ポスターを印刷所で刷る作業、新しいIMEのソウを開発");
    type_str(&mut s, "posuta-wosuru");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ポスターをする");
    s.cancel();

    type_str(&mut s, "sou");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "そう");
    assert!(
        candidates_of(&s)
            .iter()
            .all(|(_, _, src)| *src != CandidateSource::EphemeralVocabulary),
        "ephemeral source must not appear when WORK_CONTEXT is off"
    );
    s.cancel();

    // Explicitly selecting a candidate while SESSION_ADAPTATION is off does not adapt.
    type_str(&mut s, "kanji");
    s.handle_key(KeyEvent::plain(Key::Space));
    s.handle_key(KeyEvent::plain(Key::Space)); // 漢字 -> 感じ
    assert_eq!(s.snapshot().preedit, "感じ");
    s.handle_key(KeyEvent::plain(Key::Enter));

    type_str(&mut s, "kanji");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "漢字");
}

#[test]
fn work_context_boosts_matching_homophone_and_clears_or_replaces_scope() {
    let mut s = session();
    s.set_features(SessionFeatures::WORK_CONTEXT);

    // Context mentions 刷る -> ポスターを刷る becomes #1.
    s.set_context(10, "ポスターを印刷所で刷る作業");
    type_str(&mut s, "posuta-wosuru");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ポスターを刷る");
    assert_eq!(shown_segments(&s), ["ポスターを", "刷る"]);
    // Moving focus to segment 1 shows 刷る first and する still selectable.
    s.handle_key(KeyEvent::plain(Key::Right));
    let list = candidates_of(&s);
    assert_eq!(list[0].1, "刷る");
    assert!(list.iter().any(|(_, text, _)| text == "する"));
    s.cancel();

    // Changing scope_id replaces the prior scope completely.
    s.set_context(20, "今日は天気がいい");
    type_str(&mut s, "posuta-wosuru");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ポスターをする");
    s.cancel();

    // Empty text clears context.
    s.set_context(20, "ポスターを刷る");
    s.set_context(20, "");
    type_str(&mut s, "posuta-wosuru");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ポスターをする");
    s.cancel();

    // clear_context clears context.
    s.set_context(30, "ポスターを刷る");
    s.clear_context();
    type_str(&mut s, "posuta-wosuru");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ポスターをする");
}

#[test]
fn work_context_emits_ephemeral_vocabulary_before_script_forms() {
    let mut s = session();
    s.set_features(SessionFeatures::WORK_CONTEXT);
    s.set_context(1, "新しい日本語IMEのソウとソフラボと漢字日本を開発");

    // On built-in dictionary, ソウ is OOV -> emitted as EphemeralVocabulary.
    type_str(&mut s, "sou");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ソウ");
    let list = candidates_of(&s);
    assert_eq!(list[0].1, "ソウ");
    assert_eq!(list[0].2, CandidateSource::EphemeralVocabulary);
    assert!(list.iter().any(|(_, t, _)| t == "そう"));
    // No duplicate ソウ from KatakanaFallback.
    assert_eq!(list.iter().filter(|(_, t, _)| t == "ソウ").count(), 1);
    // Ephemeral candidate precedes script forms.
    let eph_pos = list
        .iter()
        .position(|(_, _, src)| *src == CandidateSource::EphemeralVocabulary)
        .unwrap();
    let first_form = list
        .iter()
        .position(|(_, _, src)| src.is_script_form())
        .unwrap();
    assert!(eph_pos < first_form);
    s.cancel();

    // OOV katakana compound ソフラボ -> EphemeralVocabulary #1.
    type_str(&mut s, "sofurabo");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ソフラボ");
    let list = candidates_of(&s);
    assert_eq!(list[0].1, "ソフラボ");
    assert_eq!(list[0].2, CandidateSource::EphemeralVocabulary);
    s.cancel();

    // OOV kanji compound 漢字日本 -> EphemeralVocabulary #1.
    type_str(&mut s, "kanjinihon");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "漢字日本");
    let list = candidates_of(&s);
    assert_eq!(list[0].1, "漢字日本");
    assert_eq!(list[0].2, CandidateSource::EphemeralVocabulary);
}

#[test]
fn overlong_context_truncates_to_trailing_suffix_without_error() {
    let mut s = session();
    s.set_features(SessionFeatures::WORK_CONTEXT);

    // Put 刷る far before the truncation window, and 幹事 at the trailing end.
    let prefix = "ポスターを刷る。";
    let padding = "あ".repeat(MAX_CONTEXT_CHARS + 500);
    let suffix = "幹事とソフラボ";
    let text = format!("{prefix}{padding}{suffix}");
    assert!(text.len() > MAX_CONTEXT_BYTES);

    s.set_context(1, &text);

    // 刷る was dropped by trailing-suffix truncation.
    type_str(&mut s, "posuta-wosuru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "ポスターをする"
    );
    s.cancel();

    // 幹事 and ソフラボ near the caret were retained.
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "幹事");
    s.cancel();

    type_str(&mut s, "sofurabo");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ソフラボ");
    assert_eq!(candidates_of(&s)[0].2, CandidateSource::EphemeralVocabulary);
}

#[test]
fn session_adaptation_records_only_explicit_normal_commits() {
    let mut s = session();
    s.set_features(SessionFeatures::SESSION_ADAPTATION);

    // 1. Forced commit() must NOT adapt.
    type_str(&mut s, "kanji");
    s.handle_key(KeyEvent::plain(Key::Space));
    s.handle_key(KeyEvent::plain(Key::Space)); // 感じ
    assert_eq!(s.snapshot().preedit, "感じ");
    assert_eq!(s.commit().commit, "感じ");
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "漢字");
    s.cancel();

    // 2. Escape cancel must NOT adapt.
    type_str(&mut s, "kanji");
    s.handle_key(KeyEvent::plain(Key::Space));
    s.handle_key(KeyEvent::plain(Key::Space)); // 感じ
    s.handle_key(KeyEvent::plain(Key::Escape));
    s.cancel();
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "漢字");
    s.cancel();

    // 3. Input mode switch commit must NOT adapt.
    type_str(&mut s, "kanji");
    s.handle_key(KeyEvent::plain(Key::Space));
    s.handle_key(KeyEvent::plain(Key::Space)); // 感じ
    assert_eq!(s.set_input_mode(InputMode::Direct).commit, "感じ");
    s.set_input_mode(InputMode::Hiragana);
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "漢字");
    s.cancel();

    // 4. Shortcut commit (Cmd+C) must NOT adapt.
    type_str(&mut s, "kanji");
    s.handle_key(KeyEvent::plain(Key::Space));
    s.handle_key(KeyEvent::plain(Key::Space)); // 感じ
    let shortcut = s.handle_key(KeyEvent::with(
        Key::Char('c'),
        Modifiers {
            command: true,
            ..Modifiers::NONE
        },
    ));
    assert!(!shortcut.handled);
    assert_eq!(shortcut.commit, "感じ");
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "漢字");
    s.cancel();

    // 5. Script-form key (Ctrl+K) + Enter must NOT adapt.
    type_str(&mut s, "kanji");
    s.handle_key(KeyEvent::plain(Key::Space));
    s.handle_key(KeyEvent::with(Key::Char('k'), Modifiers::CONTROL));
    assert_eq!(s.snapshot().preedit, "カンジ");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Enter)).commit, "カンジ");
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "漢字");
    s.cancel();

    // 6. Explicit selection + Enter DOES adapt.
    type_str(&mut s, "kanji");
    s.handle_key(KeyEvent::plain(Key::Space));
    s.handle_key(KeyEvent::plain(Key::Down)); // 感じ
    s.handle_key(KeyEvent::plain(Key::Down)); // 幹事
    assert_eq!(s.snapshot().preedit, "幹事");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Enter)).commit, "幹事");

    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "幹事");
    s.cancel();

    // 7. Later explicit choice via choose_candidate overwrites the old choice.
    type_str(&mut s, "kanji");
    let list_id = s.handle_key(KeyEvent::plain(Key::Space)).candidate_list_id;
    let kanji_id = candidates_of(&s)
        .into_iter()
        .find(|(_, t, _)| t == "感じ")
        .unwrap()
        .0;
    let chosen = s.choose_candidate(list_id, kanji_id).unwrap();
    assert_eq!(chosen.state, State::Idle);
    assert_eq!(chosen.commit, "感じ");

    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "感じ");
    s.cancel();

    // 8. Explicit selection + next character typing DOES adapt.
    type_str(&mut s, "posuta-wosuru");
    s.handle_key(KeyEvent::plain(Key::Space));
    s.handle_key(KeyEvent::plain(Key::Right));
    s.handle_key(KeyEvent::plain(Key::Space)); // 刷る
    assert_eq!(s.snapshot().preedit, "ポスターを刷る");
    let next = s.handle_key(KeyEvent::plain(Key::Char('a')));
    assert_eq!(next.commit, "ポスターを刷る");
    assert_eq!(next.preedit, "あ");
    s.cancel();

    type_str(&mut s, "posuta-wosuru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "ポスターを刷る"
    );
    s.cancel();

    // 9. clear_adaptation returns to baseline.
    s.clear_adaptation();
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "漢字");
    s.cancel();
    type_str(&mut s, "posuta-wosuru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "ポスターをする"
    );
}

#[test]
fn open_conversion_stays_frozen_when_features_context_or_adaptation_change() {
    let mut s = session();
    // Start converting posuta-wosuru with default features (0).
    // Segment 1 ("する") has NOT been lazily listed yet.
    type_str(&mut s, "posuta-wosuru");
    let open = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(open.preedit, "ポスターをする");
    let list_id_before = open.candidate_list_id;
    let gen_before = open.generation;
    let seg0_before = candidates_of(&s);

    // Mutate features, context, and clear calls mid-conversion.
    s.set_features(SessionFeatures::ALL);
    s.set_context(1, "ポスターを印刷所で刷る作業");
    let snap = s.snapshot();
    assert_eq!(snap.generation, gen_before);
    assert_eq!(snap.candidate_list_id, list_id_before);
    assert_eq!(snap.preedit, "ポスターをする");
    assert_eq!(candidates_of(&s), seg0_before);

    // Focusing the previously unvisited segment 1 MUST still use the frozen
    // plan snapshot from conversion start ("する" first, NOT "刷る"!).
    s.handle_key(KeyEvent::plain(Key::Right));
    assert_eq!(s.snapshot().preedit, "ポスターをする");
    assert_eq!(candidates_of(&s)[0].1, "する");

    // Calling clear_context / clear_adaptation mid-conversion also changes nothing.
    let seg1_id = s.snapshot().candidate_list_id;
    let seg1_list = candidates_of(&s);
    s.clear_context();
    s.clear_adaptation();
    assert_eq!(s.snapshot().candidate_list_id, seg1_id);
    assert_eq!(candidates_of(&s), seg1_list);
    s.cancel();

    // Next conversion picks up the new context cleanly.
    s.set_context(1, "ポスターを印刷所で刷る作業");
    type_str(&mut s, "posuta-wosuru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "ポスターを刷る"
    );
}

#[test]
fn session_context_and_adaptation_are_isolated_per_session() {
    let engine = Arc::new(Engine::new());
    let mut a = Session::new(Arc::clone(&engine));
    let mut b = Session::new(engine);

    a.set_features(SessionFeatures::ALL);
    b.set_features(SessionFeatures::ALL);
    a.set_context(1, "ポスターを印刷所で刷る作業、ソフラボ");

    // Adapt 幹事 only in session A.
    type_str(&mut a, "kanji");
    a.handle_key(KeyEvent::plain(Key::Space));
    a.handle_key(KeyEvent::plain(Key::Down));
    a.handle_key(KeyEvent::plain(Key::Down));
    assert_eq!(a.handle_key(KeyEvent::plain(Key::Enter)).commit, "幹事");

    // Session B is unaffected by session A's context or adaptation.
    type_str(&mut b, "posuta-wosuru");
    assert_eq!(
        b.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "ポスターをする"
    );
    b.cancel();

    type_str(&mut b, "kanji");
    assert_eq!(b.handle_key(KeyEvent::plain(Key::Space)).preedit, "漢字");
    b.cancel();

    type_str(&mut b, "sofurabo");
    b.handle_key(KeyEvent::plain(Key::Space));
    assert!(candidates_of(&b)
        .iter()
        .all(|(_, _, src)| *src != CandidateSource::EphemeralVocabulary));
}

#[test]
fn ephemeral_and_base_word_in_same_context_agree_between_space_and_ctrl_j() {
    let mut s = session();
    s.set_features(SessionFeatures::WORK_CONTEXT);

    // Context mentions both OOV ephemeral カンジ and base word 漢字:
    // Space (plan_with) and Ctrl+J (convert_as_one_with) must agree on rank #1 = 漢字.
    s.set_context(1, "カンジと漢字");
    type_str(&mut s, "kanji");
    let space_r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(space_r.preedit, "漢字");
    let space_list = candidates_of(&s);
    assert_eq!(space_list[0].1, "漢字");
    assert_eq!(space_list[0].2, CandidateSource::BaseVocabulary);
    assert!(space_list
        .iter()
        .any(|(_, t, src)| t == "カンジ" && *src == CandidateSource::EphemeralVocabulary));
    s.cancel();

    type_str(&mut s, "kanji");
    let ctrl_j = s.handle_key(KeyEvent::with(Key::Char('j'), Modifiers::CONTROL));
    assert_eq!(ctrl_j.preedit, "かんじ");
    let ctrl_j_list = candidates_of(&s);
    assert_eq!(ctrl_j_list[0].1, "漢字");
    assert_eq!(ctrl_j_list[0].2, CandidateSource::BaseVocabulary);
    assert!(ctrl_j_list
        .iter()
        .any(|(_, t, src)| t == "カンジ" && *src == CandidateSource::EphemeralVocabulary));
    s.cancel();

    // Context with ONLY カンジ (no 漢字) promotes カンジ to #1 in both Space and Ctrl+J.
    s.set_context(1, "カンジ");
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "カンジ");
    let space_list = candidates_of(&s);
    assert_eq!(space_list[0].1, "カンジ");
    assert_eq!(space_list[0].2, CandidateSource::EphemeralVocabulary);
    s.cancel();

    type_str(&mut s, "kanji");
    let ctrl_j = s.handle_key(KeyEvent::with(Key::Char('j'), Modifiers::CONTROL));
    assert_eq!(ctrl_j.preedit, "かんじ");
    let ctrl_j_list = candidates_of(&s);
    assert_eq!(ctrl_j_list[0].1, "カンジ");
    assert_eq!(ctrl_j_list[0].2, CandidateSource::EphemeralVocabulary);
}

#[test]
fn lm_rerank_respects_feature_flag_fallback_and_freezes_open_conversion() {
    struct PreferLm(&'static str);
    impl SentenceReranker for PreferLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| if s == self.0 { 50.0 } else { -20.0 })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "prefer-lm"
        }
    }

    let mut s = session();
    let lm: Arc<dyn SentenceReranker> = Arc::new(PreferLm("ポスターを刷る"));

    // Attached LM with LM_RERANK flag OFF -> baseline unchanged.
    s.set_lm(Some(Arc::clone(&lm)));
    type_str(&mut s, "posuta-wosuru");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ポスターをする");
    let open_list_id = r.candidate_list_id;
    let open_list = candidates_of(&s);

    // Toggling LM_RERANK ON and swapping/detaching LM while CONVERTING must
    // NOT alter the open conversion's preedit, candidate_list_id, or order.
    s.set_features(SessionFeatures::LM_RERANK);
    s.set_lm(None);
    s.set_lm(Some(Arc::clone(&lm)));
    let snap = s.snapshot();
    assert_eq!(snap.state, State::Converting);
    assert_eq!(snap.preedit, "ポスターをする");
    assert_eq!(snap.candidate_list_id, open_list_id);
    assert_eq!(candidates_of(&s), open_list);
    s.cancel();

    // Next conversion with LM_RERANK ON uses the attached LM.
    type_str(&mut s, "posuta-wosuru");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ポスターを刷る");
    assert_eq!(shown_segments(&s), ["ポスターを", "刷る"]);
    s.handle_key(KeyEvent::plain(Key::Right));
    let seg1 = candidates_of(&s);
    assert_eq!(seg1[0].1, "刷る");
    assert!(seg1.iter().any(|(_, t, _)| t == "する"));
    s.cancel();

    // Detaching LM (None) while LM_RERANK is ON falls back cleanly to baseline.
    s.set_lm(None);
    type_str(&mut s, "posuta-wosuru");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "ポスターをする");
}

#[test]
fn personal_learning_shares_persists_respects_hygiene_and_freezes_open_conversion() {
    let engine = Arc::new(Engine::new());
    let learner = Arc::new(PersonalLearner::new());

    let mut a = Session::new(Arc::clone(&engine));
    let mut b = Session::new(Arc::clone(&engine));
    a.set_learner(Some(Arc::clone(&learner)));
    b.set_learner(Some(Arc::clone(&learner)));
    a.set_features(SessionFeatures::PERSONAL_LEARNING);
    b.set_features(SessionFeatures::PERSONAL_LEARNING);

    // 1. Signal hygiene: forced commit, Escape, mode switch, Cmd+C, Ctrl+K,
    // and flag-OFF must never record anything.
    type_str(&mut a, "kanji");
    a.handle_key(KeyEvent::plain(Key::Space));
    a.handle_key(KeyEvent::plain(Key::Down)); // 感じ
    assert_eq!(a.commit().commit, "感じ");
    assert_eq!(learner.stats().unwrap().unigram_count, 0);

    type_str(&mut a, "kanji");
    a.handle_key(KeyEvent::plain(Key::Space));
    a.handle_key(KeyEvent::plain(Key::Down));
    a.handle_key(KeyEvent::plain(Key::Escape));
    a.cancel();
    assert_eq!(learner.stats().unwrap().unigram_count, 0);

    type_str(&mut a, "kanji");
    a.handle_key(KeyEvent::plain(Key::Space));
    a.handle_key(KeyEvent::plain(Key::Down));
    assert_eq!(a.set_input_mode(InputMode::Direct).commit, "感じ");
    a.set_input_mode(InputMode::Hiragana);
    assert_eq!(learner.stats().unwrap().unigram_count, 0);

    type_str(&mut a, "kanji");
    a.handle_key(KeyEvent::plain(Key::Space));
    a.handle_key(KeyEvent::plain(Key::Down));
    let shortcut = a.handle_key(KeyEvent::with(
        Key::Char('c'),
        Modifiers {
            command: true,
            ..Modifiers::NONE
        },
    ));
    assert!(!shortcut.handled);
    assert_eq!(shortcut.commit, "感じ");
    assert_eq!(learner.stats().unwrap().unigram_count, 0);

    type_str(&mut a, "kanji");
    a.handle_key(KeyEvent::with(Key::Char('k'), Modifiers::CONTROL));
    assert_eq!(a.handle_key(KeyEvent::plain(Key::Enter)).commit, "カンジ");
    assert_eq!(learner.stats().unwrap().unigram_count, 0);

    // Flag OFF -> explicit selection + Enter must NOT record.
    a.set_features(SessionFeatures::NONE);
    type_str(&mut a, "kanji");
    a.handle_key(KeyEvent::plain(Key::Space));
    a.handle_key(KeyEvent::plain(Key::Down));
    assert_eq!(a.handle_key(KeyEvent::plain(Key::Enter)).commit, "感じ");
    assert_eq!(learner.stats().unwrap().unigram_count, 0);
    a.set_features(SessionFeatures::PERSONAL_LEARNING);

    // 2. Explicit choice on 2nd segment + Enter in Session A records ONLY the
    // left-context pair (zero unigram contamination of unrelated contexts).
    type_str(&mut a, "posuta-wosuru");
    a.handle_key(KeyEvent::plain(Key::Space)); // ポスターを｜する
    a.handle_key(KeyEvent::plain(Key::Right));
    a.handle_key(KeyEvent::plain(Key::Space)); // 刷る
    assert_eq!(
        a.handle_key(KeyEvent::plain(Key::Enter)).commit,
        "ポスターを刷る"
    );
    let st = learner.stats().unwrap();
    assert_eq!(st.unigram_count, 0);
    assert_eq!(st.pair_count, 1);

    // Unrelated preceding context ("こう") must NOT be polluted by ("ポスターを", "する").
    type_str(&mut b, "kousuruhitsuyougaaru");
    assert_eq!(
        b.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "こうする必要がある"
    );
    b.cancel();

    // 3. Serialize & reload into a fresh PersonalLearner + brand-new Session C.
    let bytes = learner.to_bytes().unwrap();
    let reloaded = Arc::new(PersonalLearner::from_bytes(&bytes).unwrap());
    let mut c = Session::new(Arc::clone(&engine));
    c.set_learner(Some(Arc::clone(&reloaded)));
    c.set_features(SessionFeatures::PERSONAL_LEARNING);

    type_str(&mut c, "posuta-wosuru");
    let open = c.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(open.preedit, "ポスターを刷る");
    let open_list_id = open.candidate_list_id;

    // 4. Open-conversion freeze: mutating/clearing the learner mid-conversion
    // must NOT disturb the open conversion or its unvisited segment 1.
    reloaded.clear().unwrap();
    let snap = c.snapshot();
    assert_eq!(snap.candidate_list_id, open_list_id);
    assert_eq!(snap.preedit, "ポスターを刷る");
    c.handle_key(KeyEvent::plain(Key::Right));
    assert_eq!(candidates_of(&c)[0].1, "刷る");
    c.cancel();

    // Next conversion reflects clear().
    type_str(&mut c, "posuta-wosuru");
    assert_eq!(
        c.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "ポスターをする"
    );
    c.cancel();

    // 5. Session B sees Session A's live shared learner; forget_last reverts it.
    type_str(&mut b, "posuta-wosuru");
    assert_eq!(
        b.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "ポスターを刷る"
    );
    b.cancel();

    assert!(learner.forget_last().unwrap());
    type_str(&mut b, "posuta-wosuru");
    assert_eq!(
        b.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "ポスターをする"
    );
    b.cancel();

    // 6. Standalone unigram learning (unigram_count=1, pair_count=0),
    // 1-step recovery overwrite (even under an adversarial LM penalty), and forget_reading.
    struct PenalizeLearned;
    impl SentenceReranker for PenalizeLearned {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| if s == "漢字" { 20.0 } else { -15.0 })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "penalize-learned"
        }
    }
    let lm: Arc<dyn SentenceReranker> = Arc::new(PenalizeLearned);
    b.set_lm(Some(Arc::clone(&lm)));
    b.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);

    type_str(&mut a, "kanji");
    a.handle_key(KeyEvent::plain(Key::Space));
    a.handle_key(KeyEvent::plain(Key::Down));
    a.handle_key(KeyEvent::plain(Key::Down)); // 幹事
    assert_eq!(a.handle_key(KeyEvent::plain(Key::Enter)).commit, "幹事");
    let st_uni = learner.stats().unwrap();
    assert_eq!(st_uni.unigram_count, 1);
    assert_eq!(st_uni.pair_count, 0);

    type_str(&mut b, "kanji");
    assert_eq!(b.handle_key(KeyEvent::plain(Key::Space)).preedit, "幹事");
    b.cancel();

    // 1-step overwrite to 感じ immediately beats both prior 幹事 and LM preference for 漢字.
    type_str(&mut a, "kanji");
    let list_id = a.handle_key(KeyEvent::plain(Key::Space)).candidate_list_id;
    let kanji_id = candidates_of(&a)
        .into_iter()
        .find(|(_, t, _)| t == "感じ")
        .unwrap()
        .0;
    assert_eq!(
        a.choose_candidate(list_id, kanji_id).unwrap().commit,
        "感じ"
    );
    type_str(&mut b, "kanji");
    assert_eq!(b.handle_key(KeyEvent::plain(Key::Space)).preedit, "感じ");
    b.cancel();

    assert_eq!(learner.forget_reading("かんじ").unwrap(), 1);
    assert_eq!(learner.stats().unwrap().unigram_count, 0);
}

#[test]
fn left_context_lm_rerank_respects_flags_paragraph_breaks_and_resize() {
    use std::sync::Mutex;

    struct RecordingContextLm {
        seen: Mutex<Vec<Option<String>>>,
    }
    impl RecordingContextLm {
        fn new() -> Self {
            Self {
                seen: Mutex::new(Vec::new()),
            }
        }
        fn take_seen(&self) -> Vec<Option<String>> {
            std::mem::take(&mut *self.seen.lock().unwrap())
        }
    }
    impl SentenceReranker for RecordingContextLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.seen.lock().unwrap().push(None);
            Some(vec![0.0; surfaces.len()])
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.seen
                .lock()
                .unwrap()
                .push(Some(left_context.to_owned()));
            Some(
                surfaces
                    .iter()
                    .map(|&s| {
                        if (left_context.contains("印刷所で") && s.contains("刷る"))
                            || (left_context.contains("幹事役") && s == "幹事")
                        {
                            40.0
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "recording-ctx-lm"
        }
    }

    let lm = Arc::new(RecordingContextLm::new());
    let mut s = session();
    s.set_lm(Some(lm.clone()));

    // 1. LM_RERANK alone (WORK_CONTEXT off) must NEVER pass left_context.
    s.set_features(SessionFeatures::LM_RERANK);
    s.set_context(1, "印刷所でポスターを");
    type_str(&mut s, "posuta-wosuru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "ポスターをする"
    );
    assert_eq!(lm.take_seen(), vec![None]);
    s.cancel();

    // 2. WORK_CONTEXT | LM_RERANK passes only the trailing paragraph (after \n).
    s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
    s.set_context(1, "無関係な前段落。\n  印刷所で作業中、");
    type_str(&mut s, "posuta-wosuru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "ポスターを刷る"
    );
    assert_eq!(lm.take_seen(), vec![Some("印刷所で作業中、".to_owned())]);
    s.cancel();

    // 3. Trailing newline means empty current paragraph -> falls back to stateless score_candidates.
    s.set_context(1, "印刷所で作業中。\n");
    type_str(&mut s, "kanji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![None]);
    s.cancel();

    // 4. clear_context removes left_context cleanly.
    s.set_context(2, "忘年会の幹事役として");
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "幹事");
    assert_eq!(
        lm.take_seen(),
        vec![Some("忘年会の幹事役として".to_owned())]
    );
    s.cancel();

    s.clear_context();
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "漢字");
    assert_eq!(lm.take_seen(), vec![None]);
    s.cancel();

    // 5. Resizing the focused segment appends the resized prefix onto left_context
    // when re-planning the tail so the LM never sees a broken gap.
    s.set_context(3, "今から");
    type_str(&mut s, "kyouhaishaniiku");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![Some("今から".to_owned())]);
    // Shrink first segment ("今日は" -> "今日"): tail re-plan ("はいしゃにいく")
    // must receive "今から今日" as its left_context.
    let _ = s.handle_key(KeyEvent::with(Key::Left, Modifiers::SHIFT));
    assert_eq!(lm.take_seen(), vec![Some("今から今日".to_owned())]);
}

#[test]
fn recent_committed_fallback_conditions_lm_without_leaking_to_b2_and_clears_safely() {
    use std::sync::Mutex;

    struct CaptureContextLm {
        seen: Mutex<Vec<Option<String>>>,
    }
    impl CaptureContextLm {
        fn new() -> Self {
            Self {
                seen: Mutex::new(Vec::new()),
            }
        }
        fn take_seen(&self) -> Vec<Option<String>> {
            std::mem::take(&mut *self.seen.lock().unwrap())
        }
    }
    impl SentenceReranker for CaptureContextLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.seen.lock().unwrap().push(None);
            Some(vec![0.0; surfaces.len()])
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.seen
                .lock()
                .unwrap()
                .push(Some(left_context.to_owned()));
            Some(
                surfaces
                    .iter()
                    .map(|&s| {
                        if left_context.contains("今日は") && s == "幹事" {
                            40.0
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "capture-ctx-lm"
        }
    }

    let lm = Arc::new(CaptureContextLm::new());
    let mut s = session();
    s.set_lm(Some(lm.clone()));
    s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);

    // 1. No host set_context: normal Enter commit populates recent_committed fallback for B3-Ctx.
    type_str(&mut s, "kyouha");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "今日は");
    let _ = lm.take_seen();
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Enter)).commit, "今日は");

    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "幹事");
    assert_eq!(lm.take_seen(), vec![Some("今日は".to_owned())]);
    // Escape back to composing and then Escape to idle does NOT lose recent_committed.
    s.handle_key(KeyEvent::plain(Key::Escape));
    s.handle_key(KeyEvent::plain(Key::Escape));
    assert_eq!(s.state(), State::Idle);

    // 2. Host clear_context() when work_context is already empty (e.g. Linux IBus
    // polling unavailable surrounding text before every Space) preserves recent_committed.
    s.clear_context();
    type_str(&mut s, "kanji");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "幹事");
    assert_eq!(lm.take_seen(), vec![Some("今日は".to_owned())]);

    // Typing-through commit appends to recent_committed.
    let next = s.handle_key(KeyEvent::plain(Key::Char('k')));
    assert_eq!(next.commit, "幹事");
    type_str(&mut s, "anji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![Some("今日は幹事".to_owned())]);
    // choose_candidate on the last segment also appends.
    let snap = s.snapshot();
    let cand0 = s.candidate(0).unwrap().id;
    let chosen = s.choose_candidate(snap.candidate_list_id, cand0).unwrap();
    assert_eq!(chosen.commit, "幹事");

    // Unhandled Space while IDLE appends ' '; printable ASCII appends too.
    let sp = s.handle_key(KeyEvent::plain(Key::Space));
    assert!(!sp.handled);
    type_str(&mut s, "kanji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![Some("今日は幹事幹事 ".to_owned())]);
    s.handle_key(KeyEvent::plain(Key::Escape));
    s.handle_key(KeyEvent::plain(Key::Escape));

    // 3. recent_committed NEVER leaks into B2 term boosting or ephemeral vocabulary.
    type_str(&mut s, "sofurabo");
    s.handle_key(KeyEvent::with(Key::Char('k'), Modifiers::CONTROL));
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Enter)).commit, "ソフラボ");
    type_str(&mut s, "sofurabo");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert!(
        candidates_of(&s)
            .iter()
            .all(|(_, _, src)| *src != CandidateSource::EphemeralVocabulary),
        "recent_committed must never feed B2 ephemeral vocabulary"
    );
    s.handle_key(KeyEvent::plain(Key::Escape));
    s.handle_key(KeyEvent::plain(Key::Escape));
    let _ = lm.take_seen();

    // 4. Host set_context takes precedence and clears recent_committed;
    // subsequent clear_context clears BOTH work_context and recent_committed.
    s.set_context(1, "ホスト文脈");
    type_str(&mut s, "kanji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![Some("ホスト文脈".to_owned())]);
    s.handle_key(KeyEvent::plain(Key::Escape));
    s.handle_key(KeyEvent::plain(Key::Escape));

    s.clear_context();
    type_str(&mut s, "kanji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![None]);
    s.handle_key(KeyEvent::plain(Key::Escape));
    s.handle_key(KeyEvent::plain(Key::Escape));

    // 5. Reconvert strips the reconverted trailing text from recent_committed
    // and leaves recent_committed untouched if reconvert fails.
    type_str(&mut s, "kyouha");
    s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Enter)).commit, "今日は");
    type_str(&mut s, "kanji");
    s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Enter)).commit, "幹事");
    let _ = lm.take_seen();
    assert!(s.reconvert("鬱").is_err());
    let _ = s.reconvert("幹事").expect("reconvert succeeds");
    assert_eq!(lm.take_seen(), vec![Some("今日は".to_owned())]);
    s.cancel();

    // 6. All safety/isolation triggers clear recent_committed unconditionally:
    // IDLE navigation/editing/Enter/Escape/Tab/Shortcut, cancel(), reset(),
    // idle commit(), set_input_mode(), and disabling WORK_CONTEXT (Secure Input).
    let idle_clear_keys = [
        KeyEvent::plain(Key::Enter),
        KeyEvent::plain(Key::Backspace),
        KeyEvent::plain(Key::DeleteForward),
        KeyEvent::plain(Key::Left),
        KeyEvent::plain(Key::Right),
        KeyEvent::plain(Key::Up),
        KeyEvent::plain(Key::Down),
        KeyEvent::plain(Key::Home),
        KeyEvent::plain(Key::End),
        KeyEvent::plain(Key::Escape),
        KeyEvent::plain(Key::Tab),
        KeyEvent::with(
            Key::Char('a'),
            Modifiers {
                command: true,
                ..Modifiers::NONE
            },
        ),
    ];
    for key in idle_clear_keys {
        type_str(&mut s, "kyouha");
        s.handle_key(KeyEvent::plain(Key::Space));
        assert_eq!(s.handle_key(KeyEvent::plain(Key::Enter)).commit, "今日は");
        let _ = lm.take_seen();

        let idle_resp = s.handle_key(key);
        assert!(!idle_resp.handled);
        type_str(&mut s, "kanji");
        let _ = s.handle_key(KeyEvent::plain(Key::Space));
        assert_eq!(
            lm.take_seen(),
            vec![None],
            "IDLE key {key:?} must clear recent_committed"
        );
        s.cancel();
    }

    // Secure Event Input (set_features(0)) clears recent_committed even if WORK_CONTEXT is re-enabled.
    type_str(&mut s, "kyouha");
    s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Enter)).commit, "今日は");
    s.set_features(SessionFeatures::NONE);
    s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
    let _ = lm.take_seen();
    type_str(&mut s, "kanji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![None]);
    s.cancel();

    // Idle commit() (macOS deactivateServer / click elsewhere) and mode switch clear recent_committed.
    type_str(&mut s, "kyouha");
    assert_eq!(s.commit().commit, "きょうは"); // non-idle commit() records
    let _ = lm.take_seen();
    type_str(&mut s, "kanji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![Some("きょうは".to_owned())]);
    s.handle_key(KeyEvent::plain(Key::Escape));
    s.handle_key(KeyEvent::plain(Key::Escape));

    assert_eq!(s.commit().commit, ""); // idle commit() clears
    type_str(&mut s, "kanji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![None]);
    s.cancel();

    // Inline Hiragana <-> Direct mode switch preserves recent_committed and records
    // plain printable ASCII/spaces (e.g. digits "2", English "main") in Direct mode
    // when WORK_CONTEXT is enabled, while navigation/Enter/shortcuts/Secure Input clear it.
    type_str(&mut s, "kyouha");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Enter)).commit, "きょうは");
    s.set_input_mode(InputMode::Direct);
    for ch in ['m', 'a', 'i', 'm'] {
        assert!(!s.handle_key(KeyEvent::plain(Key::Char(ch))).handled);
    }
    assert!(!s.handle_key(KeyEvent::plain(Key::Backspace)).handled);
    assert!(!s.handle_key(KeyEvent::plain(Key::Char('n'))).handled);
    assert!(!s.handle_key(KeyEvent::plain(Key::Space)).handled);
    s.set_input_mode(InputMode::Hiragana);
    let _ = lm.take_seen();
    type_str(&mut s, "kanji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![Some("きょうはmain ".to_owned())]);
    s.cancel();

    // Direct-mode navigation, Enter, Escape, Tab, and shortcuts clear recent_committed.
    let direct_clear_keys = [
        KeyEvent::plain(Key::Enter),
        KeyEvent::plain(Key::Escape),
        KeyEvent::plain(Key::Tab),
        KeyEvent::plain(Key::Left),
        KeyEvent::plain(Key::Right),
        KeyEvent::plain(Key::Up),
        KeyEvent::plain(Key::Down),
        KeyEvent::plain(Key::Home),
        KeyEvent::plain(Key::End),
        KeyEvent::plain(Key::DeleteForward),
        KeyEvent::with(
            Key::Char('h'),
            Modifiers {
                control: true,
                ..Modifiers::NONE
            },
        ),
        KeyEvent::with(
            Key::Char('v'),
            Modifiers {
                command: true,
                ..Modifiers::NONE
            },
        ),
    ];
    for key in direct_clear_keys {
        s.set_input_mode(InputMode::Direct);
        assert!(!s.handle_key(KeyEvent::plain(Key::Char('2'))).handled);
        assert!(!s.handle_key(key).handled);
        s.set_input_mode(InputMode::Hiragana);
        let _ = lm.take_seen();
        type_str(&mut s, "kanji");
        let _ = s.handle_key(KeyEvent::plain(Key::Space));
        assert_eq!(
            lm.take_seen(),
            vec![None],
            "Direct key {key:?} must clear recent_committed"
        );
        s.cancel();
    }

    // Secure Event Input (WORK_CONTEXT disabled) records ZERO Direct-mode characters.
    s.set_input_mode(InputMode::Direct);
    s.set_features(SessionFeatures::NONE);
    for ch in ['p', 'a', 's', 's'] {
        assert!(!s.handle_key(KeyEvent::plain(Key::Char(ch))).handled);
    }
    s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
    s.set_input_mode(InputMode::Hiragana);
    let _ = lm.take_seen();
    type_str(&mut s, "kanji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(lm.take_seen(), vec![None]);
    s.cancel();

    // Bounded to MAX_LM_LEFT_CONTEXT_CHARS Unicode scalar values.
    for _ in 0..64 {
        type_str(&mut s, "kyouha");
        assert_eq!(s.handle_key(KeyEvent::plain(Key::Enter)).commit, "きょうは");
    }
    let _ = lm.take_seen();
    type_str(&mut s, "kanji");
    let _ = s.handle_key(KeyEvent::plain(Key::Space));
    let seen = lm.take_seen();
    let ctx_str = seen[0].as_deref().expect("bounded fallback context");
    assert_eq!(
        ctx_str.chars().count(),
        soh_core::limits::MAX_LM_LEFT_CONTEXT_CHARS
    );
    s.cancel();
}

#[test]
fn right_neighbor_connection_guard_blocks_cross_pos_overrides_while_preserving_same_pos_and_pairs()
{
    use soh_core::dict::compile::{compile, Source};
    use soh_core::{Dictionary, Image};

    // Tiny synthetic dictionary with 7 context IDs:
    //   0: BOS/EOS
    //   1: Verb ren'youkei (書き, 描き)
    //   2: Noun (下記)
    //   3: Bound compound verb V2 (終えてる) - cheap after Verb(1), huge clash (+7000) after Noun(2)
    //   4: Independent verb fallback (終えてる) - higher word cost, accepts Noun(2) to mimic Mozc
    //   5: Particle (について) - cheap after Noun(2) and Verb(1)
    //   6: Leading topic word (論文も)
    let meta = "\
label\tsynthetic-pos-guard
bos_right_id\t0
eos_left_id\t0
unknown_kana\t2\t2\t4000\t1200
number\t2\t2\t3000
literal\t2\t2\t3000
symbol\t2\t2\t2500
path_cost_margin\t10000
";
    let entries = "\
かき\t書き\t1\t1\t1600
かき\t描き\t1\t1\t2200
かき\t下記\t2\t2\t2500
おえてる\t終えてる\t3\t3\t500
おえてる\t終えてる\t4\t4\t3200
について\tについて\t5\t5\t200
ろんぶんも\t論文も\t6\t6\t1000
";
    // Connection matrix (7x7): rows = right id of before, cols = left id of after
    // Key deltas:
    //   Verb(1) -> V2(3) = 1000 vs Noun(2) -> V2(3) = 9000 (delta = +8000 > RIGHT_CONN_CLASH_THRESHOLD)
    //   Verb(1) -> IndepV(4) = 1500, Noun(2) -> IndepV(4) = 1200 (lattice dodge path!)
    //   Noun(2) -> Particle(5) = 200 vs Verb(1) -> Particle(5) = 1200 (noun preferred before particle)
    let connection = "\
7 7
row 0  0 1000  800 5000 2000 5000  500
row 1  0 2000 2000 1000 1500 1200 2000
row 2  0 2000 2000 9000 1200  200 2000
row 3  0 2000 2000 5000 2000 2000 2000
row 4  0 2000 2000 5000 2000 2000 2000
row 5  0 1000 1000 5000 1500 5000 1000
row 6  0 1000  900 5000 1500 5000 2000
";
    // Segment boundary between Verb/Noun (1,2) and V2/IndepV (3,4), and after Topic(6);
    // NO boundary before Particle(5).
    let boundary = "\
* * 1
* 5 0
";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile synthetic pos guard dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).expect("open synthetic dict");
    let engine = Arc::new(Engine::with_dictionary(dict));

    // Baseline: kakioeteru -> 書き|終えてる; kaki -> 下記 (cheaper at BOS/EOS: 800+2500=3300 vs 1000+1600=2600 -> 書き).
    let mut s = Session::new(Arc::clone(&engine));
    type_str(&mut s, "kakioeteru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "書き終えてる"
    );
    s.cancel();

    // 1. B2 work context with Noun "下記": blocked before V2 "終えてる" (cross-POS +8000 clash),
    // but works cleanly standalone ("kaki") and before particle ("kakinitsuite")!
    s.set_features(SessionFeatures::WORK_CONTEXT);
    s.set_context(1, "下記");
    type_str(&mut s, "kakioeteru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "書き終えてる"
    );
    // "下記" remains selectable (never banned) while grammatical verb candidates stay on top.
    let cands = candidates_of(&s);
    assert_eq!(cands[0].1, "書き");
    assert_eq!(cands[1].1, "描き");
    assert!(cands.iter().any(|(_, t, _)| t == "下記"));
    s.cancel();

    type_str(&mut s, "kaki");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "下記");
    s.cancel();

    type_str(&mut s, "kakinitsuite");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "下記について"
    );
    s.cancel();

    // 2. B2 work context with same-POS Verb "描き": allowed before V2 "終えてる"!
    s.set_context(2, "描き");
    type_str(&mut s, "kakioeteru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "描き終えてる"
    );
    s.cancel();
    s.clear_context();

    // 3. M4 personal unigram "かき -> 下記": blocked before V2 "終えてる", allowed standalone!
    let learner = Arc::new(PersonalLearner::new());
    learner
        .record_explicit_choice(None, "かき", "下記")
        .unwrap();
    s.set_learner(Some(Arc::clone(&learner)));
    s.set_features(SessionFeatures::PERSONAL_LEARNING);

    type_str(&mut s, "kakioeteru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "書き終えてる"
    );
    s.cancel();

    type_str(&mut s, "ronbunmokakioeteru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "論文も書き終えてる"
    );
    s.cancel();

    type_str(&mut s, "kaki");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "下記");
    s.cancel();

    // 4. M3 session adaptation "かき -> 下記": also blocked before V2 "終えてる", allowed standalone!
    s.set_features(SessionFeatures::SESSION_ADAPTATION);
    type_str(&mut s, "kaki");
    s.handle_key(KeyEvent::plain(Key::Space));
    let list_id = s.snapshot().candidate_list_id;
    let kaki_id = candidates_of(&s)
        .into_iter()
        .find(|(_, t, _)| t == "下記")
        .unwrap()
        .0;
    assert_eq!(s.choose_candidate(list_id, kaki_id).unwrap().commit, "下記");

    type_str(&mut s, "kakioeteru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "書き終えてる"
    );
    s.cancel();

    type_str(&mut s, "kaki");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "下記");
    s.cancel();

    // 5. M4 explicit (prev_surface, reading) pair learning is preserved!
    learner.clear().unwrap();
    learner
        .record_explicit_choice(Some("論文も"), "かき", "描き")
        .unwrap();
    s.set_features(SessionFeatures::PERSONAL_LEARNING);
    type_str(&mut s, "ronbunmokakioeteru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "論文も描き終えてる"
    );
    s.cancel();
}

#[test]
fn single_char_particle_guard_blocks_uncontextualized_b2_m3_m4_overrides() {
    use soh_core::dict::compile::{compile, Source};
    use soh_core::{Dictionary, Image};
    use std::path::Path;

    // Synthetic dictionary where Noun "都" -> Verb "思ってるの？" has a small
    // connection delta (< RIGHT_CONN_CLASH_THRESHOLD), mimicking Mozc's lattice
    // where single-char particle "と" before "思ってるの？" is otherwise vulnerable
    // to uncontextualized B2 / M3 / M4-unigram overrides ("都思ってるの？").
    let meta = "\
label\tsynthetic-particle-guard
bos_right_id\t0
eos_left_id\t0
unknown_kana\t2\t2\t4000\t1200
number\t2\t2\t3000
literal\t2\t2\t3000
symbol\t2\t2\t2500
path_cost_margin\t10000
";
    let entries = "\
と\tと\t1\t1\t800
と\t都\t2\t2\t2200
おもってるの\t思ってるの\t3\t3\t1000
とうきょう\t東京\t4\t4\t900
";
    // Connection delta Noun(2)->Verb(3) (1800) vs Particle(1)->Verb(3) (1000) is only +800 (< 3000).
    let connection = "\
5 5
row 0  0 1000 1200 2000 1000
row 1  0 2000 2000 1000 2000
row 2  0 2000 2000 1800 2000
row 3  0 2000 2000 2000 2000
row 4  0 1000  900 2000 2000
";
    let boundary = "* * 1\n";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile particle-guard dict");
    let engine = Arc::new(Engine::with_dictionary(
        Dictionary::from_image(Image::new(compiled.image)).expect("open particle-guard dict"),
    ));

    // 1. B2 work context containing "都" must NOT turn non-final particle "と" into "都".
    let mut s = Session::new(Arc::clone(&engine));
    s.set_features(SessionFeatures::WORK_CONTEXT);
    s.set_context(1, "都");
    type_str(&mut s, "toomotteruno");
    let resp = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(resp.preedit, "と思ってるの");
    // Candidate "都" must remain selectable (never banned).
    assert!(candidates_of(&s).iter().any(|(_, t, _)| t == "都"));
    s.cancel();

    // Standalone 1-segment "と" still promotes "都" under B2.
    type_str(&mut s, "to");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "都");
    s.cancel();

    // 2. M3 session adaptation ("と" -> "都") must NOT corrupt "とおもってるの",
    //    while standalone "と" still adapts to "都".
    s.clear_context();
    s.set_features(SessionFeatures::SESSION_ADAPTATION);
    type_str(&mut s, "to");
    s.handle_key(KeyEvent::plain(Key::Space));
    let list_id = s.snapshot().candidate_list_id;
    let to_id = candidates_of(&s)
        .into_iter()
        .find(|(_, t, _)| t == "都")
        .unwrap()
        .0;
    assert_eq!(s.choose_candidate(list_id, to_id).unwrap().commit, "都");
    type_str(&mut s, "toomotteruno");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "と思ってるの"
    );
    s.cancel();
    type_str(&mut s, "to");
    assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "都");
    s.cancel();

    // 3. M4 personal unigram ("と" -> "都") must NOT corrupt "とおもってるの",
    //    while standalone "と" still yields "都" AND explicit pair ("東京", "と") -> "都" still works!
    let learner = Arc::new(PersonalLearner::new());
    learner.record_explicit_choice(None, "と", "都").unwrap();
    let mut s_lrn = Session::new(Arc::clone(&engine));
    s_lrn.set_learner(Some(Arc::clone(&learner)));
    s_lrn.set_features(SessionFeatures::PERSONAL_LEARNING);
    type_str(&mut s_lrn, "toomotteruno");
    assert_eq!(
        s_lrn.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "と思ってるの"
    );
    s_lrn.cancel();
    type_str(&mut s_lrn, "to");
    assert_eq!(s_lrn.handle_key(KeyEvent::plain(Key::Space)).preedit, "都");
    s_lrn.cancel();

    learner
        .record_explicit_choice(Some("東京"), "と", "都")
        .unwrap();
    type_str(&mut s_lrn, "toukyoutoomotteruno");
    assert_eq!(
        s_lrn.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "東京都思ってるの"
    );
    s_lrn.cancel();

    // 4. Real system.sohdict verification when available (fast, no LM required).
    let dict_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
    if dict_path.is_file() {
        let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
        let sys_engine = Arc::new(Engine::with_dictionary(
            Dictionary::from_image(Image::new(dict_bytes)).expect("open system.sohdict"),
        ));
        let sys_learner = Arc::new(PersonalLearner::new());
        sys_learner
            .record_explicit_choice(None, "と", "都")
            .unwrap();
        let mut s_sys = Session::new(sys_engine);
        s_sys.set_learner(Some(sys_learner));
        s_sys.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::PERSONAL_LEARNING);
        s_sys.set_context(1, "都");
        type_str(&mut s_sys, "toomotteruno?");
        assert_eq!(
            s_sys.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "と思ってるの？"
        );
        s_sys.cancel();
        type_str(&mut s_sys, "to");
        assert_eq!(s_sys.handle_key(KeyEvent::plain(Key::Space)).preedit, "都");
        s_sys.cancel();
    }
}

#[test]
fn stray_romaji_session_reversibility_no_loss_resize_and_learning_hygiene() {
    use soh_core::dict::compile::{compile, Source};
    use soh_core::{Dictionary, Image, PersonalLearner};

    let meta = "\
label\tsynthetic-stray-session
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t4000\t1200
number\t1\t1\t3000
literal\t2\t2\t3000
symbol\t1\t1\t2500
path_cost_margin\t10000
";
    let entries = "\
たとえば\t例えば\t1\t1\t1000
たとえば\t譬えば\t1\t1\t1500
このように\tこのように\t1\t1\t1000
";
    let connection = "\
3 3
row 0  0 500 500
row 1  0 500 500
row 2  0 500 500
";
    let boundary = "* * 1\n";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .unwrap();
    let engine = Arc::new(Engine::with_dictionary(
        Dictionary::from_image(Image::new(compiled.image)).unwrap(),
    ));

    struct CleanMockLm;
    impl SentenceReranker for CleanMockLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "例えばこのように" => -10.0,
                        "譬えばこのように" => -14.0,
                        "例えばsこのように"
                        | "例えばSこのように"
                        | "例えばAこのように"
                        | "例えばXこのように" => -26.0,
                        _ => -40.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "clean-mock-lm"
        }
    }

    let learner = Arc::new(PersonalLearner::new());
    let mut s = Session::new(Arc::clone(&engine));
    s.set_lm(Some(Arc::new(CleanMockLm)));
    s.set_learner(Some(Arc::clone(&learner)));
    s.set_features(
        SessionFeatures::LM_RERANK
            | SessionFeatures::SESSION_ADAPTATION
            | SessionFeatures::PERSONAL_LEARNING,
    );

    // 1. Space converts `tatoebaskonoyouni` to clean Top-1 `例えばこのように`.
    type_str(&mut s, "tatoebaskonoyouni");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(r.preedit, "例えばこのように");
    assert_eq!(s.candidate(0).unwrap().text, "例えば");
    assert_eq!(s.candidate(1).unwrap().text, "例えばs");

    // 2. Escape restores the exact raw reading (`no_loss`).
    let esc = s.handle_key(KeyEvent::plain(Key::Escape));
    assert_eq!(esc.state, State::Composing);
    assert_eq!(esc.preedit, "たとえばsこのように");

    // 3. Space again -> one more Space restores `例えばs` -> Enter commits `例えばsこのように`,
    //    WITHOUT polluting M4 personal learning or M3 adaptation with `たとえばs`.
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "例えばこのように"
    );
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "例えばsこのように"
    );
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Enter)).commit,
        "例えばsこのように"
    );
    assert_eq!(
        learner.stats().unwrap().unigram_count,
        0,
        "stray-containing segment reading must never pollute personal learning"
    );

    // 4. Shrinking the recovered segment exposes `s` cleanly without panic or gap.
    type_str(&mut s, "tatoebaskonoyouni");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "例えばこのように"
    );
    let shrunk = s.handle_key(KeyEvent {
        key: Key::Left,
        modifiers: Modifiers {
            shift: true,
            ..Modifiers::NONE
        },
    });
    assert_eq!(shrunk.state, State::Converting);
    assert_eq!(shrunk.preedit, "例えばsこのように");
    s.cancel();
}

#[test]
fn passive_work_context_does_not_split_single_base_dictionary_word() {
    use soh_core::dict::compile::{compile, Source};
    use soh_core::{Dictionary, Image};

    let meta = "\
label\tb2-split-guard
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t8000\t2000
number\t1\t1\t3000
literal\t1\t1\t6000
symbol\t1\t1\t3000
path_cost_margin\t7000
";
    // `この` (1) + `非効率` (2, cost 1000) beats `この` (1) + `日` (3, cost 600)
    // + `効率` (2, cost 600) by only 200 points on baseline (1000 vs 1200).
    // Meanwhile `移動` (cost 1000) vs `異動` (cost 1400) share the exact same
    // single-word span `いどう`.
    let entries = "\
この\tこの\t1\t1\t100
ひこうりつ\t非効率\t2\t2\t1000
ひ\t日\t3\t3\t600
こうりつ\t効率\t2\t2\t600
いどう\t移動\t2\t2\t1000
いどう\t異動\t2\t2\t1400
";
    let connection = "\
4 4
row 0  0 0 0 0
row 1  0 0 0 0
row 2  0 0 0 0
row 3  0 0 0 0
";
    // Boundary between `この` (1) and `非効率`/`効率` (2), and between `日` (3)
    // and `効率` (2), while `この` (1) + `日` (3) join as `この日` so `この日 | 効率`
    // forms two segments while `この | 非効率` has a single `from_dictionary` word
    // `非効率` spanning `6..21`.
    let boundary = "\
* * 1
1 3 0
";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .unwrap();
    let engine = Arc::new(Engine::with_dictionary(
        Dictionary::from_image(Image::new(compiled.image)).unwrap(),
    ));

    let mut s = Session::new(Arc::clone(&engine));
    s.set_features(SessionFeatures::WORK_CONTEXT);

    // Context mentions BOTH `日` and `効率` across a newline; passive B2 must
    // NOT split the single base dictionary word `非効率` into `この日効率`.
    s.set_context(1, "12月5日の効率を確認。\n");
    type_str(&mut s, "konohikouritsu");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(
        r.preedit, "この非効率",
        "passive B2 context must not split single base dictionary word 非効率"
    );
    s.cancel();

    // True same-span homophone disambiguation in B2 context remains intact.
    s.set_context(2, "来月の異動を確認。\n");
    type_str(&mut s, "idou");
    let r = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(
        r.preedit, "異動",
        "same-span homophone B2 disambiguation must remain active"
    );
    s.cancel();
}

#[test]
fn passive_b2_budget_and_cross_pos_veto_protect_strong_lm_preference() {
    use soh_core::dict::compile::{compile, Source};
    use soh_core::{Dictionary, Image};

    struct CrossPosMockLm;
    impl SentenceReranker for CrossPosMockLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "けど平気？" => -41.43,
                        "けど兵器？" => -49.89, // -8.46 nats context-free
                        "交渉を" => -20.0,
                        "高商を" => -22.5, // -2.5 nats legitimate same-POS domain homophone
                        _ => -60.0,
                    })
                    .collect(),
            )
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "けど平気？" => -41.43,
                        // Simulate induction-head repetition when `兵器` is in left_context:
                        // compresses -8.46 nats to -3.5 nats.
                        "けど兵器？" if left_context.contains("兵器") => -44.93,
                        "けど兵器？" => -49.89,
                        "交渉を" => -20.0,
                        "高商を" => -22.0,
                        _ => -60.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "cross-pos-b2-mock"
        }
    }

    // POS ids: 0=BOS/EOS, 1=conj(けど), 2=na-adj(平気), 3=noun(兵器/交渉/高商), 4=punct(？), 5=particle(を)
    let meta = "\
label\tb2-cross-pos-guard
bos_right_id\t0
eos_left_id\t0
unknown_kana\t3\t3\t8000\t2000
number\t3\t3\t3000
literal\t3\t3\t6000
symbol\t4\t4\t3000
path_cost_margin\t7000
";
    let entries = "\
けど\tけど\t1\t1\t500
へいき\t平気\t2\t2\t3677
へいき\t兵器\t3\t3\t4751
？\t？\t4\t4\t0
こうしょう\t交渉\t3\t3\t3000
こうしょう\t高商\t3\t3\t5200
を\tを\t5\t5\t500
";
    let connection = "\
6 6
* * 500
";
    let boundary = "\
* * 1
";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .unwrap();
    let engine = Arc::new(Engine::with_dictionary(
        Dictionary::from_image(Image::new(compiled.image)).unwrap(),
    ));
    let lm: Arc<dyn SentenceReranker> = Arc::new(CrossPosMockLm);

    let mut s = Session::new(Arc::clone(&engine));
    s.set_lm(Some(Arc::clone(&lm)));
    s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);

    // 1. Cross-paragraph passive B2 `兵器` must NOT flip `けど平気？` (-8.46 nats).
    s.set_context(1, "通常兵器の議論。\n");
    type_str(&mut s, "kedoheiki?");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "けど平気？",
        "cross-paragraph passive B2 兵器 must not override +8.46 nat LM certainty for 平気？"
    );
    s.cancel();

    // 2. Same-paragraph verbatim `けど兵器？` (induction-head masking to -3.5 nats)
    //    must STILL be blocked by the cross-POS context-free sanity check.
    s.set_context(2, "こうなってたけど兵器？");
    type_str(&mut s, "kedoheiki?");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "けど平気？",
        "same-paragraph induction-head masking must not flip cross-POS 平気？ to 兵器？"
    );
    s.cancel();

    // 3. Legitimate same-POS rare domain homophone (`高商` +2,200 lattice gap, -2.0 nats LM)
    //    must STILL win cleanly under B2 + LM.
    s.set_context(3, "高商のOB会で");
    type_str(&mut s, "koushouwo");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "高商を",
        "rare same-POS domain homophone in B2 must still win"
    );
    s.cancel();
}

#[test]
fn m4_inflected_bunsetsu_and_rare_single_char_cannot_corrupt_unrelated_verb() {
    use soh_core::dict::compile::{compile, Source};
    use soh_core::{Dictionary, Image};

    // Reproduces the exact Item 5 failure chain:
    // User previously chose inflected bunsetsu `すんでいますか -> 済んでいますか`
    // and rare 1-char kanji `す -> 簾` (cost 6861 vs `す` 4355, gap 2506).
    // Typing `うまくすすんでいますか` MUST stay `うまく進んでいますか`, never
    // `うまくす済んでいますか` or `うまく簾済んでいますか`.
    // POS ids: 0=BOS/EOS, 1=noun/unknown, 2=adv(うまく), 3=verb(進ん/済ん), 4=aux(でいますか)
    let meta = "\
label\tm4-item5-guard
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t3000
literal\t1\t1\t6000
symbol\t1\t1\t3000
path_cost_margin\t7000
";
    let entries = "\
うまく\tうまく\t2\t2\t1500
すすん\t進ん\t3\t3\t2340
すん\t済ん\t3\t3\t3492
すん\t住ん\t3\t3\t3100
でいますか\tでいますか\t4\t4\t1800
す\tす\t1\t1\t4355
す\t簾\t1\t1\t6861
まえご\t前語\t1\t1\t1500
しんご\t信号\t1\t1\t2000
";
    let connection = "\
5 5
* * 1200
3 4 200
2 3 800
";
    let boundary = "\
* * 1
3 4 0
";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .unwrap();
    let engine = Arc::new(Engine::with_dictionary(
        Dictionary::from_image(Image::new(compiled.image)).unwrap(),
    ));

    let learner = Arc::new(PersonalLearner::new());
    // Poison learner with the inflected bunsetsu AND rare 1-char kanji `す -> 簾`,
    // plus a context-specific OOV pair `("前語", "しんご") -> "新語X"`.
    learner
        .record_explicit_choice(None, "すんでいますか", "済んでいますか")
        .unwrap();
    learner.record_explicit_choice(None, "す", "簾").unwrap();
    learner
        .record_explicit_choice(Some("前語"), "しんご", "新語X")
        .unwrap();

    let mut s = Session::new(Arc::clone(&engine));
    s.set_learner(Some(Arc::clone(&learner)));
    s.set_features(SessionFeatures::PERSONAL_LEARNING);

    // 1. `うまくすすんでいますか` must NOT be sliced by `済んでいますか` or `簾`.
    type_str(&mut s, "umakususundeimasuka");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "うまく進んでいますか",
        "inflected bunsetsu 済んでいますか and rare 1-char 簾 must never slice 進んでいますか"
    );
    s.cancel();

    // 2. Context-specific OOV pair `("前語", "しんご") -> "新語X"` must NOT leak
    //    into standalone `しんご` (zero pair contamination).
    type_str(&mut s, "shingo");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "信号",
        "M4 pair OOV must not leak into standalone reading without matching prev_surface"
    );
    s.cancel();

    // 3. When prev_surface DOES match (`前語`), the pair OOV activates cleanly.
    type_str(&mut s, "maegoshingo");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "前語新語X",
        "M4 pair OOV activates when prev_surface matches"
    );
    s.cancel();
}

#[test]
fn personal_learning_does_not_treat_in_vocab_composed_chimera_as_veto_exempt_oov() {
    use soh_core::dict::compile::{compile, Source};
    use soh_core::{Dictionary, Image};

    struct RonbunMockLm;
    impl SentenceReranker for RonbunMockLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "研究論文" | "研究論文。" => -22.3,
                        "研究論分" | "研究論分。" => -36.3, // -14.0 nats suffix-stack chimera
                        "研究論文とか" | "研究論文とか。" => -25.0,
                        "研究論分とか" | "研究論分とか。" => -39.0,
                        "この論文" | "この論文。" => -14.1,
                        "この論分" | "この論分。" => -22.3, // -8.2 nats
                        "論文" | "論文。" => -15.3,
                        "論分" | "論分。" => -22.4, // -7.1 nats
                        "日本" | "日本。" => -7.4,
                        "2本" | "2本。" => -14.6, // -7.2 nats digit+counter Composed (allowed)
                        "柿" | "柿。" => -18.0,
                        "下記" | "下記。" => -26.0, // 1-word BaseVocabulary homophone (allowed standalone)
                        "新語X" | "新語X。" => -45.0, // genuine OOV (allowed)
                        _ => -50.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "ronbun-mock-lm"
        }
    }

    let meta = "label composed-false-oov-test\nbos_right_id 0\neos_left_id 0\n\
        unknown_kana 4 4 3500 2300\nnumber 5 5 500\nliteral 4 4 6000\nsymbol 4 4 3000\n\
        path_cost_margin 7000\n";
    let entries = "けんきゅうろんぶん\t研究論文\t1\t1\t6200\n\
        けんきゅう\t研究\t1\t1\t2900\n\
        ろんぶん\t論文\t1\t1\t4200\n\
        ろん\t論\t2\t2\t2300\n\
        ぶん\t分\t2\t2\t2100\n\
        この\tこの\t3\t3\t2200\n\
        とか\tとか\t2\t2\t2000\n\
        にほん\t日本\t1\t1\t3000\n\
        に\t2\t5\t5\t2500\n\
        ほん\t本\t2\t2\t2000\n\
        かき\t柿\t1\t1\t3500\n\
        かき\t下記\t1\t1\t4500\n\
        しんご\t信号\t1\t1\t3500\n";
    let connection = "6 6\n* * 0\n";
    let boundary = "1 1 1\n3 1 1\n* * 0\n";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .unwrap();
    let engine = Arc::new(Engine::with_dictionary(
        Dictionary::from_image(Image::new(compiled.image)).unwrap(),
    ));
    let lm: Arc<dyn SentenceReranker> = Arc::new(RonbunMockLm);
    let learner = Arc::new(PersonalLearner::new());

    // Simulate an already-polluted learner (`研究論分` and `論分`), alongside
    // legitimate digit-Composed (`2本`), 1-word homophone (`下記`), and true OOV (`新語X`).
    learner
        .record_explicit_choice(None, "けんきゅうろんぶん", "研究論分")
        .unwrap();
    learner
        .record_explicit_choice(None, "ろんぶん", "論分")
        .unwrap();
    learner
        .record_explicit_choice(None, "にほん", "2本")
        .unwrap();
    learner
        .record_explicit_choice(None, "かき", "下記")
        .unwrap();
    learner
        .record_explicit_choice(None, "しんご", "新語X")
        .unwrap();

    let mut s = Session::new(Arc::clone(&engine));
    s.set_lm(Some(lm));
    s.set_learner(Some(learner));
    s.set_features(SessionFeatures::ALL);

    // 1. In-vocabulary Composed suffix chimeras over BaseVocabulary readings are
    //    self-healed both standalone and in multi-word/multi-segment phrases.
    for (keys, expected) in [
        ("kenkyuuronbun", "研究論文"),
        ("kenkyuuronbuntoka", "研究論文とか"),
        ("ronbun", "論文"),
        ("konoronbun", "この論文"),
    ] {
        type_str(&mut s, keys);
        assert_eq!(
            s.handle_key(KeyEvent::plain(Key::Space)).preedit,
            expected,
            "keys={keys} must self-heal to {expected}"
        );
        s.cancel();
    }

    // 2. Legitimate digit+counter Composed (`2本`), 1-word homophone (`下記`),
    //    and genuine OOV (`新語X`) choices remain honored.
    for (keys, expected) in [("nihon", "2本"), ("kaki", "下記"), ("shingo", "新語X")] {
        type_str(&mut s, keys);
        assert_eq!(
            s.handle_key(KeyEvent::plain(Key::Space)).preedit,
            expected,
            "legitimate personal choice keys={keys} must produce {expected}"
        );
        s.cancel();
    }
}
