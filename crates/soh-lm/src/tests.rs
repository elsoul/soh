#![cfg(test)]

use super::*;

struct GenerousLm(std::sync::Arc<SohLm>);
impl SentenceReranker for GenerousLm {
    fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
        self.0.score_candidates_relative(surfaces, 5_000)
    }
    fn score_candidates_with_context(
        &self,
        left_context: &str,
        surfaces: &[&str],
        _budget_ms: u32,
    ) -> Option<Vec<f32>> {
        self.0
            .score_candidates_with_context(left_context, surfaces, 5_000)
    }
    fn score_candidates_with_reading(
        &self,
        left_context: Option<&str>,
        reading: &str,
        surfaces: &[&str],
        _budget_ms: u32,
    ) -> Option<Vec<f32>> {
        self.0
            .score_candidates_with_reading(left_context, reading, surfaces, 5_000)
    }
    fn begin_conversion_scope(&self) {
        SentenceReranker::begin_conversion_scope(self.0.as_ref());
    }
    fn end_conversion_scope(&self) {
        SentenceReranker::end_conversion_scope(self.0.as_ref());
    }
    fn conversion_deadline_override_ms(&self) -> Option<u32> {
        Some(5_000)
    }
    fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
        SentenceReranker::bos_dummy_prefix_content_chars(self.0.as_ref(), surface)
    }
    fn label(&self) -> &str {
        self.0.label()
    }
}

#[test]
fn soh_lm_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SohLm>();
}

#[test]
fn synthetic_model_scores_batched_identically_to_unbatched_and_respects_zero_budget() {
    let bytes = tiny_synthetic_sohlm("test-lm+123456789abc");
    let lm = SohLm::from_bytes(bytes).expect("open synthetic");
    assert_eq!(lm.label(), "test-lm+123456789abc");
    assert_eq!(lm.info().version, 1);

    let surfaces = ["漢字", "あい", "漢あい", ""];
    // budget_ms == 0 must immediately fall back with None.
    assert_eq!(lm.score_candidates(&surfaces, 0), None);

    let batched = lm
        .score_candidates(&surfaces, 5_000)
        .expect("batched score");
    assert_eq!(batched.len(), surfaces.len());
    assert_eq!(batched[3], 0.0); // empty string -> 0.0

    // Unbatched scores must match batched scores (verifies packing and
    // causal-prefix deduplication exactness!).
    for (idx, &surf) in surfaces.iter().enumerate() {
        let single = lm.score_candidates(&[surf], 5_000).expect("single score");
        assert!(
            (batched[idx] - single[0]).abs() < 1e-4,
            "idx={idx} surf={surf:?}: batched={} single={}",
            batched[idx],
            single[0]
        );
    }

    // Duplicate candidates produce identical finite scores.
    let dup = lm.score_candidates(&["漢字", "漢字"], 5_000).unwrap();
    assert!((dup[0] - dup[1]).abs() < 1e-6);
}

#[test]
fn open_rejects_missing_and_corrupt_files_without_panicking() {
    let missing = std::env::temp_dir().join("soh-lm-nonexistent-999999.sohlm");
    assert_eq!(SohLm::open(&missing).err(), Some(LmError::Io));

    let corrupt_path =
        std::env::temp_dir().join(format!("soh-lm-corrupt-{}.sohlm", std::process::id()));
    std::fs::write(&corrupt_path, b"not a model").unwrap();
    assert_eq!(SohLm::open(&corrupt_path).err(), Some(LmError::TooSmall));
    let _ = std::fs::remove_file(&corrupt_path);
}

#[test]
fn context_scoring_matches_full_deltas_and_skips_shared_prefix_in_lm_head() {
    let bytes = tiny_synthetic_sohlm("test-ctx-lm+abcdef012345");
    let lm = SohLm::from_bytes(bytes).expect("open synthetic");

    let ctx = "あい漢あい";
    let surfaces = ["漢字", "あい", "漢", "漢字あ", ""];
    let joined: Vec<String> = surfaces.iter().map(|s| format!("{ctx}{s}")).collect();
    let joined_refs: Vec<&str> = joined.iter().map(String::as_str).collect();

    let full = lm
        .score_candidates(&joined_refs, 5_000)
        .expect("full context scores");
    let ctx_scores = lm
        .score_candidates_with_context(ctx, &surfaces, 5_000)
        .expect("conditional context scores");
    assert_eq!(ctx_scores.len(), surfaces.len());

    // Pairwise deltas MUST match full log P(ctx + s) within 1e-4 for every pair!
    for i in 0..surfaces.len() {
        for j in 0..surfaces.len() {
            let d_full = full[i] - full[j];
            let d_ctx = ctx_scores[i] - ctx_scores[j];
            assert!(
                (d_full - d_ctx).abs() < 1e-4,
                "pair ({i},{j}) ({:?},{:?}): d_full={d_full} d_ctx={d_ctx}",
                surfaces[i],
                surfaces[j]
            );
        }
    }

    // Directly verify that `lm_head` genuinely skipped all shared prefix nodes.
    let sequences = fit_left_context_sequences(
        &lm.tokenizer,
        ctx,
        &surfaces,
        lm.header.n_positions as usize,
    )
    .unwrap();
    let lcp_len = longest_common_prefix_len(&sequences);
    assert!(lcp_len >= 5, "expected shared prefix >= 5, got {lcp_len}");
    let mut scratch = model::ScratchBuffers::default();
    let (raw_scores, stats) = model::score_sequences_with_stats(
        &lm.bytes,
        &lm.header,
        &lm.weights,
        &sequences,
        lcp_len.saturating_sub(1),
        None,
        &mut scratch,
    )
    .expect("stats score");
    assert_eq!(raw_scores, ctx_scores);
    assert!(
        stats.lm_head_nodes < stats.total_nodes,
        "expected lm_head_nodes ({}) < total_nodes ({})",
        stats.lm_head_nodes,
        stats.total_nodes
    );
    assert_eq!(
        stats.total_nodes - stats.lm_head_nodes,
        lcp_len - 1,
        "every shared prefix node before lcp_len - 1 must be skipped in lm_head"
    );
}

#[test]
fn context_scoring_handles_empty_single_duplicates_utf8_truncation_and_zero_budget() {
    let bytes = tiny_synthetic_sohlm("test-ctx-edge+001122334455");
    let lm = SohLm::from_bytes(bytes).expect("open synthetic");

    // budget == 0 -> immediate None fallback.
    assert_eq!(
        lm.score_candidates_with_context("あい", &["漢字", "あい"], 0),
        None
    );

    // Empty surfaces -> empty vec.
    assert_eq!(
        lm.score_candidates_with_context("あい", &[], 5_000),
        Some(Vec::new())
    );

    // Empty context -> identical to score_candidates.
    let base = lm.score_candidates(&["漢字", "あい"], 5_000).unwrap();
    let empty_ctx = lm
        .score_candidates_with_context("", &["漢字", "あい"], 5_000)
        .unwrap();
    assert_eq!(base, empty_ctx);

    // Single candidate -> delegates cleanly to score_candidates.
    let single_base = lm.score_candidates(&["漢字"], 5_000).unwrap();
    let single_ctx = lm
        .score_candidates_with_context("あい漢", &["漢字"], 5_000)
        .unwrap();
    assert_eq!(single_base, single_ctx);

    // Duplicate identical candidates -> finite equal scores (delta 0).
    let dup = lm
        .score_candidates_with_context("あい漢", &["漢字", "漢字"], 5_000)
        .unwrap();
    assert_eq!(dup.len(), 2);
    assert!((dup[0] - dup[1]).abs() < 1e-6);

    // Overlong multibyte UTF-8 context (> n_positions = 16 on tiny_synthetic_sohlm)
    // truncates cleanly from the left on valid UTF-8 boundaries without panicking.
    let overlong_ctx = "漢字あい漢字あい漢字あい漢字あい漢字あい";
    let truncated = lm
        .score_candidates_with_context(overlong_ctx, &["漢字", "あい"], 5_000)
        .expect("overlong multibyte context should truncate cleanly");
    assert_eq!(truncated.len(), 2);
    assert!(truncated.iter().all(|s| s.is_finite()));
}

#[test]
fn real_model_left_context_disambiguates_synthetic_cases_and_matches_full_deltas() {
    use soh_core::{Dictionary, Engine, Image, Key, KeyEvent, Session, SessionFeatures};
    use std::sync::Arc;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dict_path = manifest_dir.join("../../target/dict/system.sohdict");
    let lm_path = manifest_dir.join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }

    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
    let dict = Dictionary::from_image(Image::new(dict_bytes)).expect("open system.sohdict");
    let engine = Arc::new(Engine::with_dictionary(dict));
    let lm = Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
    let reranker: Arc<dyn SentenceReranker> = Arc::new(GenerousLm(Arc::clone(&lm)));

    // 1. Exact delta equivalence & shared-prefix lm_head skip on the real model.
    let check_ctx = "新しい論文を";
    let check_cands = ["書き", "下記", "夏季", "牡蠣", "柿"];
    let joined: Vec<String> = check_cands
        .iter()
        .map(|c| format!("{check_ctx}{c}"))
        .collect();
    let joined_refs: Vec<&str> = joined.iter().map(String::as_str).collect();
    let full = lm.score_candidates(&joined_refs, 5_000).expect("full");
    let cond = lm
        .score_candidates_with_context(check_ctx, &check_cands, 5_000)
        .expect("cond");
    for i in 0..check_cands.len() {
        for j in 0..check_cands.len() {
            let d_full = full[i] - full[j];
            let d_cond = cond[i] - cond[j];
            assert!(
                (d_full - d_cond).abs() < 1e-4,
                "real model pair ({i},{j}): d_full={d_full} d_cond={d_cond}"
            );
        }
    }
    let seqs = fit_left_context_sequences(
        &lm.tokenizer,
        check_ctx,
        &check_cands,
        lm.header.n_positions as usize,
    )
    .unwrap();
    let lcp = longest_common_prefix_len(&seqs);
    let mut scratch = model::ScratchBuffers::default();
    let (_s, stats) = model::score_sequences_with_stats(
        &lm.bytes,
        &lm.header,
        &lm.weights,
        &seqs,
        lcp.saturating_sub(1),
        None,
        &mut scratch,
    )
    .unwrap();
    assert!(
        stats.lm_head_nodes < stats.total_nodes,
        "real model must skip shared prefix in lm_head: {} vs {}",
        stats.lm_head_nodes,
        stats.total_nodes
    );

    // 2. End-to-end Session disambiguation across the 4 synthetic acceptance cases.
    let convert_with_ctx = |ctx: &str, romaji: &str| -> (String, Vec<String>) {
        let mut s = Session::new(Arc::clone(&engine));
        s.set_lm(Some(Arc::clone(&reranker)));
        s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        s.set_context(1, ctx);
        for ch in romaji.chars() {
            s.handle_key(KeyEvent::plain(Key::Char(ch)));
        }
        let r = s.handle_key(KeyEvent::plain(Key::Space));
        let preedit = r.preedit.to_owned();
        let cands: Vec<String> = (0..r.candidate_count as usize)
            .filter_map(|i| s.candidate(i).map(|c| c.text.to_owned()))
            .collect();
        (preedit, cands)
    };

    let (p1, c1) = convert_with_ctx("新しい論文を", "kaki");
    assert_eq!(p1, "書き");
    assert!(
        c1.iter().any(|c| c == "下記"),
        "下記 must remain selectable"
    );

    let (p2, c2) = convert_with_ctx("詳細は", "kaki");
    assert_eq!(p2, "下記");
    assert!(
        c2.iter().any(|c| c == "書き"),
        "書き must remain selectable"
    );

    let (p3, c3) = convert_with_ctx("宇宙開発の採掘ミッションで珍しい", "kouseki");
    assert_eq!(p3, "鉱石");
    assert!(
        c3.iter().any(|c| c == "功績"),
        "功績 must remain selectable"
    );

    let (p4, c4) = convert_with_ctx("長年の努力で大きな", "kouseki");
    assert_eq!(p4, "功績");
    assert!(
        c4.iter().any(|c| c == "鉱石"),
        "鉱石 must remain selectable"
    );
}

#[test]
fn real_model_right_neighbor_guard_and_recent_committed_fallback() {
    use soh_core::{
        Dictionary, Engine, Image, Key, KeyEvent, PersonalLearner, Session, SessionFeatures,
    };
    use std::sync::Arc;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dict_path = manifest_dir.join("../../target/dict/system.sohdict");
    let lm_path = manifest_dir.join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }

    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
    let dict = Dictionary::from_image(Image::new(dict_bytes)).expect("open system.sohdict");
    let engine = Arc::new(Engine::with_dictionary(dict));
    let lm = Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
    let reranker: Arc<dyn SentenceReranker> = Arc::new(GenerousLm(lm));

    let type_keys = |s: &mut Session, romaji: &str| {
        for ch in romaji.chars() {
            s.handle_key(KeyEvent::plain(Key::Char(ch)));
        }
    };

    // --- Fix B: Right-neighbor morphosyntactic connection guard ---
    // 1. B2 ctx = "下記" must NOT corrupt compound verbs ("下記終えてる",
    //    "下記始める"), while standalone "下記", "下記に", "下記の",
    //    "下記について", realistic sentence ctx "下記を参照してください。",
    //    and same-POS "描き終えてる" all work.
    let mut s = Session::new(Arc::clone(&engine));
    s.set_lm(Some(Arc::clone(&reranker)));
    s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
    s.set_context(1, "下記");

    // Bare unpunctuated "下記" directly before "書き終えてる" / "書き始める"
    // may nudge a strong LM toward same-POS verb variants ("描き終えてる" /
    // "かき始める") to avoid adjacent kanji repetition ("下記書"), but must
    // never allow Noun "下記終えてる" / "下記始める".
    type_keys(&mut s, "kakioeteru");
    let bare_kaki_preedit = s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned();
    assert!(
        bare_kaki_preedit == "書き終えてる" || bare_kaki_preedit == "描き終えてる",
        "B2 ctx=下記 must block Noun 下記終えてる on kakioeteru, got {bare_kaki_preedit:?}"
    );
    s.cancel();

    type_keys(&mut s, "kakihajimeru");
    let bare_hajimeru_preedit = s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned();
    assert!(
        bare_hajimeru_preedit == "書き始める"
            || bare_hajimeru_preedit == "かき始める"
            || bare_hajimeru_preedit == "描き始める",
        "B2 ctx=下記 must block Noun 下記始める on kakihajimeru, got {bare_hajimeru_preedit:?}"
    );
    s.cancel();

    for (romaji, want) in [
        ("ronbunmokakioeteru?", "論文も書き終えてる？"),
        ("kaki", "下記"),
        ("kakini", "下記に"),
        ("kakino", "下記の"),
        ("kakinitsuite", "下記について"),
    ] {
        type_keys(&mut s, romaji);
        let preedit = s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned();
        assert_eq!(preedit, want, "B2 ctx=下記 on {romaji}");
        s.cancel();
    }

    // Realistic sentence context containing "下記" yields exact "書き終えてる" & "書き始める".
    s.set_context(1, "下記を参照してください。");
    for (romaji, want) in [
        ("kakioeteru", "書き終えてる"),
        ("kakihajimeru", "書き始める"),
    ] {
        type_keys(&mut s, romaji);
        assert_eq!(
            s.handle_key(KeyEvent::plain(Key::Space)).preedit,
            want,
            "B2 sentence ctx=下記を参照してください。 on {romaji}"
        );
        s.cancel();
    }

    // Same-POS verb homophone "描き" in B2 context still promotes "描き終えてる".
    s.set_context(2, "描き");
    type_keys(&mut s, "kakioeteru");
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "描き終えてる"
    );
    s.cancel();

    // 2. M4 personal unigram "かき -> 下記" must NOT corrupt "書き終えてる"
    //    or "論文も書き終えてる？", while standalone "kaki" still promotes "下記".
    let learner = Arc::new(PersonalLearner::new());
    learner
        .record_explicit_choice(None, "かき", "下記")
        .unwrap();
    let mut s_lrn = Session::new(Arc::clone(&engine));
    s_lrn.set_lm(Some(Arc::clone(&reranker)));
    s_lrn.set_learner(Some(Arc::clone(&learner)));
    s_lrn.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);

    for (romaji, want) in [
        ("kakioeteru", "書き終えてる"),
        ("ronbunmokakioeteru?", "論文も書き終えてる？"),
        ("kaki", "下記"),
    ] {
        type_keys(&mut s_lrn, romaji);
        let preedit = s_lrn
            .handle_key(KeyEvent::plain(Key::Space))
            .preedit
            .to_owned();
        assert_eq!(preedit, want, "M4 unigram kaki->下記 on {romaji}");
        s_lrn.cancel();
    }

    // --- Fix A: Ephemeral recent_committed fallback for B3-Ctx ---
    // Without any host set_context (simulating Electron / Linux terminals),
    // committing "論文も" or "論文を" and then converting "kaki" disambiguates
    // to "書き", even when clear_context() is called before Space (Linux IBus pattern).
    let mut s_fb = Session::new(Arc::clone(&engine));
    s_fb.set_lm(Some(Arc::clone(&reranker)));
    s_fb.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);

    for (prefix_romaji, prefix_surface) in [("ronbunmo", "論文も"), ("ronbunwo", "論文を")] {
        type_keys(&mut s_fb, prefix_romaji);
        assert_eq!(
            s_fb.handle_key(KeyEvent::plain(Key::Space)).preedit,
            prefix_surface
        );
        assert_eq!(
            s_fb.handle_key(KeyEvent::plain(Key::Enter)).commit,
            prefix_surface
        );

        // Linux IBus calls clear_context() when surrounding text is NULL right before Space.
        s_fb.clear_context();
        type_keys(&mut s_fb, "kaki");
        let r = s_fb.handle_key(KeyEvent::plain(Key::Space));
        assert_eq!(
            r.preedit, "書き",
            "recent_committed fallback should pick 書き after {prefix_surface}"
        );
        s_fb.handle_key(KeyEvent::plain(Key::Escape));
        s_fb.handle_key(KeyEvent::plain(Key::Escape));

        // Pressing Enter while IDLE breaks paragraph and clears recent_committed -> back to stateless "下記".
        let idle_enter = s_fb.handle_key(KeyEvent::plain(Key::Enter));
        assert!(!idle_enter.handled);
        type_keys(&mut s_fb, "kaki");
        assert_eq!(
            s_fb.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "下記",
            "IDLE Enter must clear recent_committed fallback after {prefix_surface}"
        );
        s_fb.cancel();
    }

    // --- Direct-mode inline digit & English left-context fallback ("2週間", "mainに追いついて") ---
    for (direct_text, hiragana_romaji, want, expected_stateless) in [
        ("2", "shuukan", "週間", Some("習慣")),
        ("main", "nioitsuite", "に追いついて", None),
        ("main ", "nioitsuite", "に追いついて", None),
    ] {
        let mut s_base = Session::new(Arc::clone(&engine));
        s_base.set_lm(Some(Arc::clone(&reranker)));
        s_base.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        type_keys(&mut s_base, hiragana_romaji);
        let stateless_want = s_base
            .handle_key(KeyEvent::plain(Key::Space))
            .preedit
            .to_owned();
        if let Some(exact) = expected_stateless {
            assert_eq!(stateless_want, exact);
        }

        let mut s_dir = Session::new(Arc::clone(&engine));
        s_dir.set_lm(Some(Arc::clone(&reranker)));
        s_dir.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        s_dir.set_input_mode(soh_core::InputMode::Direct);
        for ch in direct_text.chars() {
            let key = if ch == ' ' {
                KeyEvent::plain(Key::Space)
            } else {
                KeyEvent::plain(Key::Char(ch))
            };
            assert!(!s_dir.handle_key(key).handled);
        }
        s_dir.set_input_mode(soh_core::InputMode::Hiragana);
        s_dir.clear_context();
        type_keys(&mut s_dir, hiragana_romaji);
        assert_eq!(
            s_dir.handle_key(KeyEvent::plain(Key::Space)).preedit,
            want,
            "Direct-mode left context {direct_text:?} should steer {hiragana_romaji} to {want}"
        );
        s_dir.handle_key(KeyEvent::plain(Key::Escape));
        s_dir.handle_key(KeyEvent::plain(Key::Escape));

        // Direct-mode Enter clears recent_committed -> back to stateless conversion.
        s_dir.set_input_mode(soh_core::InputMode::Direct);
        assert!(!s_dir.handle_key(KeyEvent::plain(Key::Enter)).handled);
        s_dir.set_input_mode(soh_core::InputMode::Hiragana);
        type_keys(&mut s_dir, hiragana_romaji);
        assert_eq!(
            s_dir.handle_key(KeyEvent::plain(Key::Space)).preedit,
            stateless_want,
            "Direct Enter must clear left context before {hiragana_romaji}"
        );
        s_dir.cancel();
    }

    // --- Colloquial long sentence "...してたの..." must not fall back to "...して他の..." ---
    // Also verifies valid "他の人" (tanohito) is preserved (no word banning).
    let mut s_col = Session::new(Arc::clone(&engine));
    s_col.set_lm(Some(Arc::clone(&reranker)));
    s_col.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
    for (romaji, want) in [
        (
            "zuttonokottetarishitetanonandattandaro",
            "ずっと残ってたりしてたのなんだったんだろ",
        ),
        ("ninatteta", "になってた"),
        ("tanohito", "他の人"),
    ] {
        type_keys(&mut s_col, romaji);
        assert_eq!(
            s_col.handle_key(KeyEvent::plain(Key::Space)).preedit,
            want,
            "colloquial LM check failed for {romaji}"
        );
        s_col.cancel();
    }
}

#[test]
fn real_model_heteronym_prior_prevents_false_reading_promotion() {
    use soh_core::{Dictionary, Engine, Image, Reading};
    use std::sync::Arc;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dict_path = manifest_dir.join("../../target/dict/system.sohdict");
    let lm_path = manifest_dir.join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }

    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
    let dict = Dictionary::from_image(Image::new(dict_bytes)).expect("open system.sohdict");
    let engine = Engine::with_dictionary(dict);
    let lm = Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));

    // Use a generous test budget so concurrent host load never masks the real LM result.
    let reranker = GenerousLm(lm);

    // "これけがしそう" must stay "これ怪我しそう" (not falsely promoted to "これ汚しそう"
    // by surface-only LM scoring of the much commoner "よごしそう" reading).
    let r_kega = Reading::untyped("これけがしそう");
    let plan_kega =
        engine.plan_with_context_and_lm(&r_kega, 0..r_kega.len(), None, Some(&reranker));
    let hyp_kega: String = plan_kega
        .segments
        .iter()
        .map(|s| s.shown.as_str())
        .collect();
    assert_eq!(hyp_kega, "これ怪我しそう");

    // Common reading "くちまわりのぶぶん" stays "口周りの部分" (no word banning).
    let r_kuchi = Reading::untyped("くちまわりのぶぶん");
    let plan_kuchi =
        engine.plan_with_context_and_lm(&r_kuchi, 0..r_kuchi.len(), None, Some(&reranker));
    let hyp_kuchi: String = plan_kuchi
        .segments
        .iter()
        .map(|s| s.shown.as_str())
        .collect();
    assert_eq!(hyp_kuchi, "口周りの部分");
}

#[test]
fn real_model_lm_sanity_veto_blocks_cross_pos_bias_overrides() {
    use soh_core::{
        Dictionary, Engine, Image, Key, KeyEvent, PersonalLearner, Session, SessionFeatures,
    };
    use std::sync::Arc;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dict_path = manifest_dir.join("../../target/dict/system.sohdict");
    let lm_path = manifest_dir.join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }

    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
    let dict = Dictionary::from_image(Image::new(dict_bytes)).expect("open system.sohdict");
    let engine = Arc::new(Engine::with_dictionary(dict));
    let lm = std::sync::Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
    let reranker: Arc<dyn SentenceReranker> = Arc::new(GenerousLm(lm));

    let type_str = |s: &mut Session, text: &str| {
        for ch in text.chars() {
            s.handle_key(KeyEvent::plain(Key::Char(ch)));
        }
    };

    // 1. B2 work context containing "沿う" must not corrupt "そう感じましたか？" / "そう感じた".
    for ctx in ["沿う", "方針に沿う", "方針に沿う。"] {
        for (romaji, want) in [
            ("soukanjimashitaka?", "そう感じましたか？"),
            ("soukanjita", "そう感じた"),
        ] {
            let mut s = Session::new(Arc::clone(&engine));
            s.set_lm(Some(Arc::clone(&reranker)));
            s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
            s.set_context(1, ctx);
            type_str(&mut s, romaji);
            let (preedit, count) = {
                let resp = s.handle_key(KeyEvent::plain(Key::Space));
                (resp.preedit.to_owned(), resp.candidate_count as usize)
            };
            assert_eq!(preedit, want, "B2 ctx={ctx} must not corrupt {romaji}");
            assert!(
                (0..count)
                    .filter_map(|i| s.candidate(i))
                    .any(|c| c.text == "沿う"),
                "沿う must remain selectable in seg[0] candidates"
            );
        }
    }

    // 2. M3 session adaptation & M4 personal unigram ("そう" -> "沿う"):
    let learner = Arc::new(PersonalLearner::new());
    let mut s_m3 = Session::new(Arc::clone(&engine));
    s_m3.set_lm(Some(Arc::clone(&reranker)));
    s_m3.set_learner(Some(Arc::clone(&learner)));
    s_m3.set_features(
        SessionFeatures::SESSION_ADAPTATION
            | SessionFeatures::PERSONAL_LEARNING
            | SessionFeatures::LM_RERANK,
    );
    type_str(&mut s_m3, "sou");
    let (list_id, count) = {
        let resp = s_m3.handle_key(KeyEvent::plain(Key::Space));
        (resp.candidate_list_id, resp.candidate_count as usize)
    };
    let sou_id = (0..count)
        .filter_map(|i| s_m3.candidate(i))
        .find(|c| c.text == "沿う")
        .expect("沿う candidate")
        .id;
    s_m3.select_candidate(list_id, sou_id).expect("select 沿う");
    s_m3.handle_key(KeyEvent::plain(Key::Enter));

    // Standalone "そう" still promotes "沿う", and "ほうしんにそうかたち" -> "方針に沿う形".
    type_str(&mut s_m3, "sou");
    assert_eq!(s_m3.handle_key(KeyEvent::plain(Key::Space)).preedit, "沿う");
    s_m3.cancel();

    type_str(&mut s_m3, "houshinnnisoukatachi");
    assert_eq!(
        s_m3.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "方針に沿う形"
    );
    s_m3.cancel();

    // Multi-segment "そうかんじましたか？" & "そうかんじた" stay clean under M3+M4.
    for (romaji, want) in [
        ("soukanjimashitaka?", "そう感じましたか？"),
        ("soukanjita", "そう感じた"),
    ] {
        type_str(&mut s_m3, romaji);
        assert_eq!(
            s_m3.handle_key(KeyEvent::plain(Key::Space)).preedit,
            want,
            "M3+M4 must not corrupt {romaji}"
        );
        s_m3.cancel();
    }

    // Fresh session with M4 personal unigram only (no M3) stays clean.
    let mut s_m4 = Session::new(Arc::clone(&engine));
    s_m4.set_lm(Some(Arc::clone(&reranker)));
    s_m4.set_learner(Some(Arc::clone(&learner)));
    s_m4.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);
    type_str(&mut s_m4, "soukanjimashitaka?");
    assert_eq!(
        s_m4.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "そう感じましたか？"
    );

    // 3. Legitimate same-POS homophone B2 overrides that flip defaults still succeed.
    for (ctx, romaji, want) in [
        ("使用", "shiyouwokakuninnsuru", "使用を確認する"),
        ("制度", "seidogatakai", "制度が高い"),
    ] {
        let mut s_hom = Session::new(Arc::clone(&engine));
        s_hom.set_lm(Some(Arc::clone(&reranker)));
        s_hom.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        s_hom.set_context(1, ctx);
        type_str(&mut s_hom, romaji);
        assert_eq!(
            s_hom.handle_key(KeyEvent::plain(Key::Space)).preedit,
            want,
            "legitimate same-POS homophone B2 ctx={ctx} must still flip {romaji}"
        );
    }
}

#[test]
fn synthetic_v2_llama_q8_and_q6_score_scale_context_gqa_and_open_checks() {
    for &(qk, n_kv, untied, expected_ver) in &[
        (QUANT_Q8_0, 4u16, true, FORMAT_VERSION_V2),
        (QUANT_Q6_0, 4u16, true, FORMAT_VERSION_V2),
        (QUANT_Q6_0, 2u16, false, FORMAT_VERSION_V2),
        (QUANT_Q4_0, 4u16, true, FORMAT_VERSION_V3),
        (QUANT_Q5_0, 2u16, false, FORMAT_VERSION_V3),
        (QUANT_Q4_Q5_HEAD, 4u16, true, FORMAT_VERSION_V3),
    ] {
        let bytes_s1 = tiny_synthetic_llama_sohlm("v2-llama-s1+0001", qk, n_kv, untied, 1.0);
        let bytes_s2 = tiny_synthetic_llama_sohlm("v2-llama-s2+0001", qk, n_kv, untied, 1.19);
        let lm1 = SohLm::from_bytes(bytes_s1).expect("open v2/v3 scale=1.0");
        let lm2 = SohLm::from_bytes(bytes_s2.clone()).expect("open v2/v3 scale=1.19");

        assert_eq!(lm2.info().version, expected_ver);
        assert_eq!(lm2.info().arch_kind, ARCH_LLAMA);
        assert_eq!(lm2.info().quant_kind, qk);
        assert_eq!(lm2.info().n_kv_head, n_kv);
        assert_eq!(lm2.info().untied_lm_head, untied);
        assert!(lm2.info().byte_fallback);
        assert!((lm2.info().score_scale - 1.19).abs() < 1e-6);

        let surfaces = ["漢字", "あい", "漢あい", "🍣漢字", ""];
        // budget_ms == 0 must immediately fall back with None.
        assert_eq!(lm2.score_candidates(&surfaces, 0), None);
        assert_eq!(
            lm2.score_candidates_with_context("あい", &surfaces, 0),
            None
        );

        let batched1 = lm1.score_candidates(&surfaces, 5_000).expect("batched s1");
        let batched2 = lm2.score_candidates(&surfaces, 5_000).expect("batched s2");
        assert_eq!(batched1.len(), surfaces.len());
        assert_eq!(batched1[4], 0.0);
        assert_eq!(batched2[4], 0.0);

        // score_scale must scale every score linearly with tight tolerance.
        for idx in 0..surfaces.len() {
            assert!(
                (batched2[idx] - batched1[idx] * 1.19).abs() < 1e-4,
                "qk={qk} idx={idx}: s1={} s2={}",
                batched1[idx],
                batched2[idx]
            );
            // Batched == unbatched (verifies causal prefix tree + RoPE + GQA).
            let single = lm2
                .score_candidates(&[surfaces[idx]], 5_000)
                .expect("single");
            assert!(
                (batched2[idx] - single[0]).abs() < 1e-4,
                "qk={qk} idx={idx}: batched={} single={}",
                batched2[idx],
                single[0]
            );
        }

        // Context scoring pairwise deltas must match full log P(ctx + s) * score_scale.
        let ctx = "あい漢あい";
        let joined: Vec<String> = surfaces.iter().map(|s| format!("{ctx}{s}")).collect();
        let joined_refs: Vec<&str> = joined.iter().map(String::as_str).collect();
        let full = lm2.score_candidates(&joined_refs, 5_000).expect("full");
        let cond = lm2
            .score_candidates_with_context(ctx, &surfaces, 5_000)
            .expect("cond");
        for i in 0..surfaces.len() {
            for j in 0..surfaces.len() {
                let d_full = full[i] - full[j];
                let d_cond = cond[i] - cond[j];
                assert!(
                    (d_full - d_cond).abs() < 1e-4,
                    "qk={qk} pair ({i},{j}): d_full={d_full} d_cond={d_cond}"
                );
            }
        }

        // Roundtrip through SohLm::open on disk + truncated 70-byte v2 header rejection.
        let ok_path = std::env::temp_dir().join(format!(
            "soh-lm-v2-ok-{}-{qk}-{n_kv}.sohlm",
            std::process::id()
        ));
        std::fs::write(&ok_path, &bytes_s2).unwrap();
        let opened = SohLm::open(&ok_path).expect("open v2 from file");
        assert_eq!(opened.label(), lm2.label());
        assert_eq!(opened.score_candidates(&surfaces, 5_000).unwrap(), batched2);
        let _ = std::fs::remove_file(&ok_path);

        let trunc_path = std::env::temp_dir().join(format!(
            "soh-lm-v2-trunc-{}-{qk}-{n_kv}.sohlm",
            std::process::id()
        ));
        std::fs::write(&trunc_path, &bytes_s2[..70]).unwrap();
        assert_eq!(SohLm::open(&trunc_path).err(), Some(LmError::TooSmall));
        let _ = std::fs::remove_file(&trunc_path);
    }
}

#[test]
fn score_candidates_relative_matches_exact_deltas_and_skips_shared_prefix() {
    for qk in [
        QUANT_Q8_0,
        QUANT_Q6_0,
        QUANT_Q4_0,
        QUANT_Q5_0,
        QUANT_Q4_Q5_HEAD,
    ] {
        let lm = SohLm::from_bytes(tiny_synthetic_llama_sohlm("test-rel", qk, 2, true, 1.19))
            .expect("load synthetic llama v2");

        // Edge cases: empty, zero budget, single candidate, identical pair.
        assert_eq!(lm.score_candidates_relative(&[], 5_000), Some(Vec::new()));
        assert_eq!(lm.score_candidates_relative(&["漢字", "あい"], 0), None);
        let single_full = lm.score_candidates(&["漢字"], 5_000).unwrap();
        let single_rel = lm.score_candidates_relative(&["漢字"], 5_000).unwrap();
        assert_eq!(single_rel, single_full);
        let dup = lm
            .score_candidates_relative(&["漢字", "漢字"], 5_000)
            .unwrap();
        assert_eq!(dup, vec![0.0, 0.0]);

        // Candidates sharing a multi-token prefix ("あい漢") plus strict prefix pair.
        let surfaces = ["あい漢あ", "あい漢い", "あい漢漢字", "あい漢"];
        let full = lm.score_candidates(&surfaces, 5_000).expect("full");
        let rel = lm
            .score_candidates_relative(&surfaces, 5_000)
            .expect("relative");
        assert_eq!(rel.len(), surfaces.len());
        for i in 0..surfaces.len() {
            for j in 0..surfaces.len() {
                let d_full = full[i] - full[j];
                let d_rel = rel[i] - rel[j];
                assert!(
                    (d_full - d_rel).abs() < 1e-4,
                    "qk={qk} pair ({i},{j}): d_full={d_full} d_rel={d_rel}"
                );
            }
        }

        // Verify shared prefix actually reduces `lm_head_nodes` below `total_nodes`.
        let sequences: Vec<Vec<u32>> = surfaces
            .iter()
            .map(|&s| lm.tokenizer.encode(s, true))
            .collect();
        let lcp = longest_common_prefix_len(&sequences);
        assert!(lcp >= 2, "expected shared prefix lcp >= 2, got {lcp}");
        let mut scratch = model::ScratchBuffers::default();
        let (_scores, stats) = model::score_sequences_with_stats(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &sequences,
            lcp.saturating_sub(1),
            None,
            &mut scratch,
        )
        .expect("stats");
        assert!(
            stats.lm_head_nodes < stats.total_nodes,
            "qk={qk}: shared prefix must skip lm_head nodes: {stats:?}"
        );
    }
}

#[test]
fn real_soh_lm_v2_stray_consonant_recovery_and_protection() {
    let dict_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
    let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }
    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
    let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
        .expect("open system.sohdict");
    let engine = soh_core::Engine::with_dictionary(dict);
    let raw_lm = SohLm::open(&lm_path).expect("open system.sohlm");
    struct GenerousReadingLm(SohLm);
    impl soh_core::SentenceReranker for GenerousReadingLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.0.score_candidates(surfaces, 5_000)
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.0
                .score_candidates_with_context(left_context, surfaces, 5_000)
        }
        fn score_candidates_with_reading(
            &self,
            left_context: Option<&str>,
            reading: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            soh_core::SentenceReranker::score_candidates_with_reading(
                &self.0,
                left_context,
                reading,
                surfaces,
                5_000,
            )
        }
        fn begin_conversion_scope(&self) {
            soh_core::SentenceReranker::begin_conversion_scope(&self.0);
        }
        fn end_conversion_scope(&self) {
            soh_core::SentenceReranker::end_conversion_scope(&self.0);
        }
        fn conversion_deadline_override_ms(&self) -> Option<u32> {
            Some(5_000)
        }
        fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
            soh_core::SentenceReranker::bos_dummy_prefix_content_chars(&self.0, surface)
        }
        fn label(&self) -> &str {
            self.0.label()
        }
    }
    let glm = GenerousReadingLm(raw_lm);

    let convert = |keys: &str| -> (String, soh_core::ConversionPlan, soh_core::Reading) {
        let mut c = soh_core::composer::Composer::new();
        for ch in keys.chars() {
            c.insert(ch, engine.romaji());
        }
        let reading = c.reading();
        let plan = engine.plan_with_lm(&reading, 0..reading.len(), Some(&glm));
        let text: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
        (text, plan, reading)
    };

    // 1. Typo recovery (intra-word + QWERTY-adjacent boundary) + candidate #2 reversibility.
    let (shown, plan, reading) = convert("tatoebaskonoyouni");
    assert_eq!(shown, "例えばこのように");
    let seg0 = engine.list(&reading, &plan, 0).expect("seg 0");
    assert_eq!(seg0.candidates[0].surface, "例えば");
    assert_eq!(seg0.candidates[1].surface, "例えばs");

    for (keys, expected) in [
        ("kakuninshikmashita", "確認しました"),
        ("onegairshimasu", "お願いします"),
        ("yoroshikuornegaishimasu", "よろしくお願いします"),
        ("arigatoufgozaimasu", "ありがとうございます"),
        ("kyouhartenkigaii", "今日は天気がいい"),
        ("korekarajkakuninshimasu", "これから確認します"),
        ("chottokmatte", "ちょっと待って"),
    ] {
        let (got, _, _) = convert(keys);
        assert_eq!(got, expected, "keys={keys}");
    }

    // 2. Mixed 2-stray sentence: preserves intentional `l` while fixing stray `k`.
    let (mixed, _, _) = convert("konolsaizuwokakuninshikmashita");
    assert_eq!(mixed, "このlサイズを確認しました");

    // 3. Protected intentional 1-letter Latin tokens: 0 false deletions.
    for (keys, expected_letter) in [
        ("pchiga0.05miman", 'p'),
        ("cgengodekaku", 'c'),
        ("tkenteiwookonau", 't'),
        ("xjikunisotte", 'x'),
        ("yzahyouwomotomeru", 'y'),
        ("fki-woosu", 'f'),
        ("jki-woosu", 'j'),
        ("konoxjikunisotte", 'x'),
        ("konotkenteiwookonau", 't'),
        ("konolsaizuwoerabu", 'l'),
        ("konojki-woosu", 'j'),
        ("hensuukwofuyasu", 'k'),
        ("hensuujwofuyasu", 'j'),
        ("taipubnoseihin", 'b'),
        ("reberubnomondai", 'b'),
        ("gyouretsumnoseki", 'm'),
    ] {
        let (got, _, _) = convert(keys);
        assert!(
            got.contains(expected_letter),
            "false deletion on protected keys={keys}: got={got}"
        );
    }
}

#[test]
fn real_soh_lm_v2_unpunctuated_clause_final_disambiguation() {
    let dict_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
    let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }
    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
    let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
        .expect("open system.sohdict");
    let engine = soh_core::Engine::with_dictionary(dict);
    let lm = std::sync::Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
    let glm = GenerousLm(lm);

    let convert = |ctx: Option<&str>, reading_str: &str| -> String {
        let reading = soh_core::Reading::untyped(reading_str);
        let plan = match ctx {
            Some(c) => {
                engine.plan_with_context_and_lm(&reading, 0..reading.len(), Some(c), Some(&glm))
            }
            None => engine.plan_with_lm(&reading, 0..reading.len(), Some(&glm)),
        };
        plan.segments.iter().map(|s| s.shown.as_str()).collect()
    };

    // 1. Unpunctuated clause-final verb predicates rescued from phantom-`する` noun bias.
    for (ctx, reading, expected) in [
        (Some("Skeet"), "とおなじにしよう", "と同じにしよう"),
        (Some("Skeetと"), "おなじにしよう", "同じにしよう"),
        (None, "おなじにしよう", "同じにしよう"),
        (None, "それにしよう", "それにしよう"),
        (None, "これにしよう", "これにしよう"),
        (None, "べつにしよう", "別にしよう"),
        (None, "そのままにしよう", "そのままにしよう"),
        (None, "いっしょにしよう", "一緒にしよう"),
        (None, "ほんばんにしよう", "本番にしよう"),
        (None, "かわりにしよう", "代わりにしよう"),
        (None, "めもにしよう", "メモにしよう"),
        (None, "ちゅうしにしよう", "中止にしよう"),
        (None, "ひかえめにしよう", "控えめにしよう"),
        (None, "きほんにしよう", "基本にしよう"),
        (None, "テストをしよう", "テストをしよう"),
        (None, "かいぎをしよう", "会議をしよう"),
        (None, "あとでしよう", "後でしよう"),
        (None, "いましよう", "今しよう"),
        (None, "それにしそう", "それにしそう"),
    ] {
        let got = convert(ctx, reading);
        assert_eq!(got, expected, "ctx={ctx:?} reading={reading}");
    }

    // 2. Legitimate noun/headline/compound `使用` and `仕様` phrases stay intact.
    for (reading, expected) in [
        ("しよう", "使用"),
        ("しようする", "使用する"),
        ("しようほうほう", "使用方法"),
        ("しようをへんこうする", "仕様を変更する"),
        ("かいぎしつをしようする", "会議室を使用する"),
        ("かいぎしつをしよう", "会議室を使用"),
        ("このツールをしよう", "このツールを使用"),
        ("ほんばんかんきょうでしよう", "本番環境で使用"),
        ("きほんしよう", "基本仕様"),
        ("きのうしよう", "機能仕様"),
        ("せいひんしよう", "製品仕様"),
        ("ひょうじゅんしよう", "標準仕様"),
        ("かれは", "彼は"),
        ("きのうのてんき", "昨日の天気"),
    ] {
        let got = convert(None, reading);
        assert_eq!(got, expected, "protected reading={reading}");
    }
}

#[test]
fn real_soh_lm_v2_v034_kidou_prompt_and_dev_lexicon() {
    let dict_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
    let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }
    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
    let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
        .expect("open system.sohdict");
    let engine = soh_core::Engine::with_dictionary(dict);
    let lm = std::sync::Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
    let glm = GenerousLm(lm);

    let convert = |ctx: Option<&str>, reading_str: &str| -> String {
        let reading = soh_core::Reading::untyped(reading_str);
        let plan = match ctx {
            Some(c) => {
                engine.plan_with_context_and_lm(&reading, 0..reading.len(), Some(c), Some(&glm))
            }
            None => engine.plan_with_lm(&reading, 0..reading.len(), Some(&glm)),
        };
        plan.segments.iter().map(|s| s.shown.as_str()).collect()
    };

    // 1. 起動 (startup) software/AI cues win over 軌道 (orbit), with and without left context.
    for (ctx, reading, expected) in [
        (None, "きどうぷろんぷと", "起動プロンプト"),
        (Some("エージェントの"), "きどうぷろんぷと", "起動プロンプト"),
        (None, "きどうぷろんぷとをさくせい", "起動プロンプトを作成"),
        (
            Some("まずは"),
            "きどうぷろんぷとをさくせい",
            "起動プロンプトを作成",
        ),
        (None, "きどうぷろんぷとをかく", "起動プロンプトを書く"),
        (None, "きどうぷろんぷとをつくる", "起動プロンプトを作る"),
        (None, "きどうぷろんぷとをしゅうせい", "起動プロンプトを修正"),
        (
            Some("新しい"),
            "きどうぷろんぷとをしゅうせい",
            "起動プロンプトを修正",
        ),
        (None, "きどうぷろんぷとのしゅうせい", "起動プロンプトの修正"),
        (
            Some("今回は"),
            "きどうぷろんぷとのしゅうせい",
            "起動プロンプトの修正",
        ),
        (None, "きどうぷろんぷとをへんこう", "起動プロンプトを変更"),
        (
            Some("まずは"),
            "きどうぷろんぷとをへんこう",
            "起動プロンプトを変更",
        ),
        (None, "きどうせっていをしゅうせい", "起動設定を修正"),
        (None, "きどうせっていのへんこう", "起動設定の変更"),
        (None, "きどうしょりをしゅうせい", "起動処理を修正"),
        (None, "きどうすくりぷとをしゅうせい", "起動スクリプトを修正"),
        (None, "きどうかくにん", "起動確認"),
        (None, "きどうえらー", "起動エラー"),
        (None, "じどうきどう", "自動起動"),
        (None, "きどうふぁいる", "起動ファイル"),
        (None, "えーじぇんとのきどう", "エージェントの起動"),
        (None, "せっしょんのきどう", "セッションの起動"),
        (None, "こんてなのきどう", "コンテナの起動"),
        // 軌道 / 機動 / 気道 protections remain intact (including compound status/action phrases).
        (None, "きどうしゅうせい", "軌道修正"),
        (Some("方針の"), "きどうしゅうせい", "軌道修正"),
        (None, "きどうをしゅうせいする", "軌道を修正する"),
        (None, "きどうにのる", "軌道に乗る"),
        (None, "きどうにのせる", "軌道に乗せる"),
        (None, "えいせいのきどう", "衛星の軌道"),
        (None, "えいせいのきどうしゅうせい", "衛星の軌道修正"),
        (None, "えいせいのきどうえらー", "衛星の軌道エラー"),
        (None, "ろけっとのきどうせってい", "ロケットの軌道設定"),
        (Some("衛星の"), "きどうせってい", "軌道設定"),
        (None, "じぎょうのきどうしゅうせい", "事業の軌道修正"),
        (None, "きどうけいさん", "軌道計算"),
        (None, "きどうけいさんのかくにん", "軌道計算の確認"),
        (None, "きどうけいさんがかんりょう", "軌道計算が完了"),
        (None, "きどうけいさんにしっぱい", "軌道計算に失敗"),
        (None, "きどうけいさんのえらー", "軌道計算のエラー"),
        (None, "きどうけいさんのぱらめーた", "軌道計算のパラメータ"),
        (None, "きどうけいさんのふぁいる", "軌道計算のファイル"),
        (None, "きどうけいさんのしょり", "軌道計算の処理"),
        (None, "じどうきどうけいさん", "自動軌道計算"),
        (None, "きどうへんこう", "軌道変更"),
        (None, "きどうへんこうのかくにん", "軌道変更の確認"),
        (None, "きどうへんこうのてじゅん", "軌道変更の手順"),
        (None, "きどうへんこうがかんりょう", "軌道変更が完了"),
        (None, "きどうへんこうにしっぱい", "軌道変更に失敗"),
        (None, "きどうへんこうのえらー", "軌道変更のエラー"),
        (None, "きどうへんこうちょくご", "軌道変更直後"),
        (None, "きどうへんこうのぱらめーた", "軌道変更のパラメータ"),
        (None, "きどうぶたい", "機動部隊"),
        (None, "きどうかくほ", "気道確保"),
    ] {
        let got = convert(ctx, reading);
        assert_eq!(got, expected, "ctx={ctx:?} reading={reading}");
    }

    // 2. Modern developer lexicon direct conversions.
    for (reading, expected) in [
        ("じゃばすくりぷと", "JavaScript"),
        ("じぇいえす", "JS"),
        ("ぱいそん", "Python"),
        ("すうぃふと", "Swift"),
        ("ことりん", "Kotlin"),
        ("じゃば", "Java"),
        ("らすとげんご", "Rust言語"),
        ("ごーげんご", "Go言語"),
        ("しーしゃーぷ", "C#"),
        ("しーぷらすぷらす", "C++"),
        ("しーぷらぷら", "C++"),
        ("ぴーえいちぴー", "PHP"),
        ("えいちてぃーえむえる", "HTML"),
        ("しーえすえす", "CSS"),
        ("のーどじぇいえす", "Node.js"),
        ("うぇぶあせんぶり", "WebAssembly"),
        ("わすむ", "Wasm"),
        ("わずむ", "Wasm"),
        ("えすきゅーらいと", "SQLite"),
        ("えすきゅーえるらいと", "SQLite"),
        ("ぽすとぐれす", "PostgreSQL"),
        ("だっくでぃーびー", "DuckDB"),
        ("ぷろとばふ", "Protobuf"),
        ("とむる", "TOML"),
        ("りあくと", "React"),
        ("びゅーじぇいえす", "Vue.js"),
        ("なっくすと", "Nuxt"),
        ("あんぎゅらー", "Angular"),
        ("ふらったー", "Flutter"),
        ("てーるうぃんど", "Tailwind"),
        ("うぇぶぱっく", "Webpack"),
        ("ぷれいらいと", "Playwright"),
        ("ぎっと", "Git"),
        ("ぎっとらぶ", "GitLab"),
        ("びっとばけっと", "Bitbucket"),
        ("ぶいえすこーど", "VS Code"),
        ("ずぃーしぇる", "Zsh"),
        ("ぜっどしぇる", "Zsh"),
        ("じら", "Jira"),
        ("ふぃぐま", "Figma"),
        ("でぃすこーど", "Discord"),
        ("のーしょん", "Notion"),
        ("くらうどふれあ", "Cloudflare"),
        ("ばーせる", "Vercel"),
        ("すぱべーす", "Supabase"),
        ("すーぱーべーす", "Supabase"),
        ("ふぁいあべーす", "Firebase"),
        ("ふぁいやべーす", "Firebase"),
        ("じーしーぴー", "GCP"),
        ("あじゅーる", "Azure"),
        ("くりっくはうす", "ClickHouse"),
        ("まいえすきゅーえる", "MySQL"),
        ("もんごでぃーびー", "MongoDB"),
        ("えぬじんえっくす", "Nginx"),
        ("ぽっどまん", "Podman"),
        ("だたどっぐ", "Datadog"),
        ("でーたどっぐ", "Datadog"),
        ("えむしーぴー", "MCP"),
        ("じーぴーてぃー", "GPT"),
        ("おーぷんえーあい", "OpenAI"),
        ("あんすろぴっく", "Anthropic"),
        ("きゅーうぇん", "Qwen"),
        ("でぃーぷしーく", "DeepSeek"),
        ("こぱいろっと", "Copilot"),
        ("ぱいとーち", "PyTorch"),
        ("てんそるふろー", "TensorFlow"),
        ("はぎんぐふぇいす", "Hugging Face"),
        ("はぎんぐふぇーす", "Hugging Face"),
        ("くーだ", "CUDA"),
        ("てぃーぴーゆー", "TPU"),
        ("えぬぴーゆー", "NPU"),
        ("うぇぶそけっと", "WebSocket"),
        ("おーおーす", "OAuth"),
        ("じぇいだぶりゅーてぃー", "JWT"),
        ("えすえすえいち", "SSH"),
        ("でぃーえぬえす", "DNS"),
        ("てぃーえるえす", "TLS"),
        ("えすえすえる", "SSL"),
        ("あいえーえむ", "IAM"),
        ("えすえすおー", "SSO"),
        ("えいちてぃーてぃーぴー", "HTTP"),
        ("えいちてぃーてぃーぴーえす", "HTTPS"),
        ("ゆーあい", "UI"),
        ("でぃーえっくす", "DX"),
        ("れすとえーぴーあい", "REST API"),
        ("しーでぃーえぬ", "CDN"),
        ("ぶいぴーしー", "VPC"),
        ("あーるぴーしー", "RPC"),
        ("ふぇいるおーぷん", "フェイルオープン"),
        ("ふぇいるくろーず", "フェイルクローズ"),
    ] {
        let got = convert(None, reading);
        assert_eq!(got, expected, "dev lexicon reading={reading}");
    }

    // 3. Normal Japanese homophones remain #1 while developer terms are selectable candidates.
    for (reading, expected_top, expected_cand) in [
        ("らすと", "ラスト", Some("Rust")),
        ("すべると", "滑ると", Some("Svelte")),
        ("るびー", "ルビー", Some("Ruby")),
        ("ばっしゅ", "バッシュ", Some("Bash")),
        ("かふか", "カフカ", Some("Kafka")),
        ("こーでっくす", "コーデックス", Some("Codex")),
        ("くろーど", "クロード", Some("Claude")),
        ("じぇみに", "双子座", Some("Gemini")),
        ("じぇいそん", "ジェイソン", Some("JSON")),
        ("れでぃす", "レディス", Some("Redis")),
        ("らぐ", "ラグ", Some("RAG")),
        ("ぷろめてうす", "プロメテウス", Some("Prometheus")),
        ("まーくだうん", "マークダウン", Some("Markdown")),
        ("えれくとろん", "エレクトロン", Some("Electron")),
        ("すらっく", "スラック", Some("Slack")),
        ("あんそろぴっく", "アンソロピック", Some("Anthropic")),
        ("そらな", "ソラナ", Some("Solana")),
        ("ぱいそんがら", "パイソン柄", None),
    ] {
        let r = soh_core::Reading::untyped(reading);
        let segs = engine.convert_with_lm(&r, 0..r.len(), Some(&glm));
        let got: String = segs
            .iter()
            .map(|s| s.candidates[0].surface.as_str())
            .collect();
        assert_eq!(got, expected_top, "homophone protection reading={reading}");
        if let Some(cand) = expected_cand {
            let cands = &segs[0].candidates;
            assert!(
                cands.iter().any(|c| c.surface == cand),
                "expected selectable candidate {cand:?} for reading={reading}, got {:?}",
                cands
                    .iter()
                    .take(6)
                    .map(|c| c.surface.as_str())
                    .collect::<Vec<_>>()
            );
        }
    }
}

/// Real-model regression for v0.3.5:
/// 1. Uncontextualized M4 personal unigrams (`よんで -> 呼んで`, `おく -> 置く`,
///    `いきたい -> 生きたい`, `いきたいです -> 生きたいです`, `こうせき -> 鉱石`)
///    are vetoed when they strongly contradict multi-segment or unfinished
///    left-context continuations (`論文も読んでもらっておく？`, `進めていきたいです。`,
///    `大きな功績を残す`).
/// 2. Cross-sentence induction-head contamination (`進めて生きたいです。進めて` +
///    `いきたいです。` / `いきたい`) is caught by clause-stripped LM re-check.
/// 3. Standalone empty-context unigrams, explicit M4 `(prev, reading)` pairs,
///    and legitimate domain homophones remain intact.
/// 4. Modern developer document cues (`コード`, `仕様書`, `設計書`, `ドキュメント`,
///    `ログ`, `プロンプト`) rank `読む` first.
#[test]
fn real_soh_lm_v2_v035_unigram_left_context_veto_and_yomu() {
    use std::sync::Arc;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let dict_path = root.join("target/dict/system.sohdict");
    let lm_path = root.join("target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        eprintln!(
            "skipping real_soh_lm_v2_v035_unigram_left_context_veto_and_yomu: dict or lm absent"
        );
        return;
    }
    let image = soh_core::Image::new(std::fs::read(&dict_path).expect("read dict image"));
    let dict = soh_core::Dictionary::from_image(image).expect("open dict");
    let engine = Arc::new(soh_core::Engine::with_dictionary(dict));
    let lm = SohLm::open(&lm_path).expect("open lm");
    struct GenerousLm(SohLm);
    impl soh_core::SentenceReranker for GenerousLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.0.score_candidates(surfaces, 5_000)
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.0
                .score_candidates_with_context(left_context, surfaces, 5_000)
        }
        fn begin_conversion_scope(&self) {
            soh_core::SentenceReranker::begin_conversion_scope(&self.0);
        }
        fn end_conversion_scope(&self) {
            soh_core::SentenceReranker::end_conversion_scope(&self.0);
        }
        fn conversion_deadline_override_ms(&self) -> Option<u32> {
            Some(5_000)
        }
        fn label(&self) -> &str {
            self.0.label()
        }
    }
    let reranker: Arc<dyn soh_core::SentenceReranker> = Arc::new(GenerousLm(lm));
    let learner = Arc::new(soh_core::PersonalLearner::new());
    for (reading, surface) in [
        ("よんで", "呼んで"),
        ("おく", "置く"),
        ("いきたい", "生きたい"),
        ("いきたいです", "生きたいです"),
        ("こうせき", "鉱石"),
        ("そう", "沿う"),
    ] {
        learner
            .record_explicit_choice(None, reading, surface)
            .expect("record unigram");
    }

    let type_str = |s: &mut soh_core::Session, text: &str| {
        for ch in text.chars() {
            s.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
        }
    };
    let run = |ctx: Option<&str>, keys: &str, use_learner: bool| -> String {
        let mut s = soh_core::Session::new(Arc::clone(&engine));
        s.set_lm(Some(Arc::clone(&reranker)));
        let flags = if use_learner {
            s.set_learner(Some(Arc::clone(&learner)));
            soh_core::SessionFeatures::WORK_CONTEXT
                | soh_core::SessionFeatures::SESSION_ADAPTATION
                | soh_core::SessionFeatures::LM_RERANK
                | soh_core::SessionFeatures::PERSONAL_LEARNING
        } else {
            soh_core::SessionFeatures::WORK_CONTEXT
                | soh_core::SessionFeatures::SESSION_ADAPTATION
                | soh_core::SessionFeatures::LM_RERANK
        };
        s.set_features(flags);
        if let Some(c) = ctx {
            s.set_context(1, c);
        }
        type_str(&mut s, keys);
        s.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
            .preedit
            .to_string()
    };

    // 1. M4 unigram vetoes on multi-segment and unfinished-clause continuations
    //    (including out-of-top-K / Stage 7 multi-segment continuations).
    for (ctx, keys, expected) in [
        (
            None,
            "ronnbunnmoyonndemoratteoku?",
            "論文も読んでもらっておく？",
        ),
        (Some("論文も"), "yonndemoratteoku?", "読んでもらっておく？"),
        (Some("論文も"), "yonnde", "読んで"),
        (Some("論文も"), "yonndeokitaidesu", "読んでおきたいです"),
        (Some("論文も読んでもらって"), "oku?", "おく？"),
        (Some("やって"), "oku", "おく"),
        (Some("確認して"), "oku", "おく"),
        (Some("進めて"), "ikitaidesu.", "いきたいです。"),
        (Some("進めて"), "ikitai", "いきたい"),
        (
            Some("進めて"),
            "ikitaitokanngaeteimasu",
            "いきたいと考えています",
        ),
        (
            Some("進めて"),
            "ikitaitoomotteimasu",
            "いきたいと思っています",
        ),
        (Some("進めて"), "ikitainode", "いきたいので"),
        (None, "susumeteikitaidesu.", "進めていきたいです。"),
        (None, "ookinakousekiwonokosu", "大きな功績を残す"),
        (
            Some("担当者に確認してもらいますか？\n"),
            "ronnbunnmoyonndemoratteoku?",
            "論文も読んでもらっておく？",
        ),
    ] {
        assert_eq!(
            run(ctx, keys, true),
            expected,
            "M4 unigram veto ctx={ctx:?} keys={keys}"
        );
    }

    // 2. Cross-sentence induction-head & Unicode-whitespace contamination (B2-only and B2+M4).
    for (ctx, keys, use_learner, expected) in [
        (
            Some("沿う\u{3000}"),
            "soukannjimashitaka?",
            false,
            "そう感じましたか？",
        ),
        (
            Some("方針を確認した。沿う"),
            "soukannjimashitaka?",
            false,
            "そう感じましたか？",
        ),
        (
            Some("方針を確認した。沿う"),
            "soukannjimashitaka?",
            true,
            "そう感じましたか？",
        ),
        (
            Some("方針に沿う。"),
            "soukannjimashitaka?",
            true,
            "そう感じましたか？",
        ),
        (
            Some("進めて生きたいです。進めて"),
            "ikitaidesu.",
            false,
            "いきたいです。",
        ),
        (
            Some("進めて生きたいです。進めて"),
            "ikitaidesu.",
            true,
            "いきたいです。",
        ),
        (
            Some("進めて生きたいです。進めて"),
            "ikitai",
            false,
            "いきたい",
        ),
        (
            Some("進めて生きたいです。進めて"),
            "ikitai",
            true,
            "いきたい",
        ),
    ] {
        assert_eq!(
            run(ctx, keys, use_learner),
            expected,
            "cross-sentence induction veto ctx={ctx:?} keys={keys} m4={use_learner}"
        );
    }

    // 3. Protections: standalone empty-context unigrams, legitimate homophones, and explicit M4 pair.
    for (ctx, keys, expected) in [
        (None, "yonnde", "呼んで"),
        (None, "oku", "置く"),
        (None, "ikitai", "生きたい"),
        (Some("名前を"), "yonnde", "呼んで"),
        (Some("Fixed bug. "), "yonnde", "呼んで"),
        (Some("Updated README.md. "), "oku", "置く"),
        (Some("机に"), "oku", "置く"),
        (Some("ここに"), "oku", "置く"),
        (Some("自由に"), "ikitai", "生きたい"),
    ] {
        assert_eq!(
            run(ctx, keys, true),
            expected,
            "protection ctx={ctx:?} keys={keys}"
        );
    }
    let pair_learner = Arc::new(soh_core::PersonalLearner::new());
    pair_learner
        .record_explicit_choice(Some("論文も"), "よんで", "呼んで")
        .expect("record explicit pair");
    let mut s_pair = soh_core::Session::new(Arc::clone(&engine));
    s_pair.set_lm(Some(Arc::clone(&reranker)));
    s_pair.set_learner(Some(pair_learner));
    s_pair.set_features(
        soh_core::SessionFeatures::PERSONAL_LEARNING | soh_core::SessionFeatures::LM_RERANK,
    );
    type_str(&mut s_pair, "ronnbunnmoyonnde");
    assert_eq!(
        s_pair
            .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
            .preedit,
        "論文も呼んで",
        "explicit M4 (prev_surface, reading) pair must not be vetoed"
    );

    // 4. Modern developer document cues for 読む.
    for (keys, expected) in [
        ("ko-dowoyomu", "コードを読む"),
        ("shiyoushowoyonnde", "仕様書を読んで"),
        ("sekkeishowoyomu", "設計書を読む"),
        ("dokyumenntowoyonnde", "ドキュメントを読んで"),
        ("roguwoyonnde", "ログを読んで"),
        ("puronnputowoyomu", "プロンプトを読む"),
        ("senseijkonnnichiha", "先生こんにちは"),
    ] {
        assert_eq!(run(None, keys, false), expected, "dev yomu cue keys={keys}");
    }
    assert_eq!(
        run(None, "ronnbunnmoyonndesmoratteoku?", true),
        "論文も読んでもらっておく？",
        "post-stray-recovery Stage 7 must still enforce 5.5-nat LM veto on M4 unigrams"
    );
}

#[test]
fn reading_conditioned_v2_skips_shared_reading_trunk_in_lm_head_and_matches_full_deltas() {
    let n_embd = 32u32;
    let n_layer = 2u16;
    let n_head = 4u16;
    let n_inner = 64u32;
    let c = n_embd as usize;
    let i_dim = n_inner as usize;

    let mut pieces: Vec<(String, u8, f32)> = vec![
        ("<unk>".to_owned(), PIECE_TYPE_UNKNOWN, -127.5),
        ("<s>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
        ("</s>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
        ("<MASK>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
        ("<PAD>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
        ("<CLS>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
        ("<SEP>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
        ("<EOD>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
    ];
    for b in 0u16..256 {
        pieces.push((format!("<0x{b:02X}>"), PIECE_TYPE_BYTE, -127.5));
    }
    for (txt, sc) in [
        ("▁", -1.0),
        ("あ", -1.5),
        ("い", -1.5),
        ("漢", -1.2),
        ("字", -1.2),
        ("漢字", -1.8),
    ] {
        pieces.push((txt.to_owned(), PIECE_TYPE_NORMAL, sc));
    }
    let v = pieces.len();
    let det = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|k| (((k * 29 + seed * 17) % 31) as f32 - 15.0) * 0.015)
            .collect()
    };
    let spec = LlamaModelSpec {
        label: "test-v3-read+123456789abc",
        vocab_size: v as u32,
        n_positions: 32,
        n_embd,
        n_layer,
        n_head,
        n_kv_head: n_head,
        n_inner,
        quant_kind: QUANT_Q8_0,
        flags: FLAG_ADD_DUMMY_PREFIX
            | FLAG_ESCAPE_WHITESPACES
            | FLAG_BYTE_FALLBACK
            | FLAG_UNTIED_LM_HEAD
            | FLAG_READING_CONDITIONED,
        bos_id: 1,
        unk_id: 0,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        score_scale: 1.15,
        pieces,
        charsmap: Vec::new(),
        embed_tokens: det(v, c, 1),
        layers: (0..n_layer as usize)
            .map(|l| LlamaLayerSpec {
                input_layernorm_weight: vec![1.0; c],
                q_proj: det(c, c, 10 + l),
                k_proj: det(c, c, 20 + l),
                v_proj: det(c, c, 30 + l),
                o_proj: det(c, c, 40 + l),
                post_attention_layernorm_weight: vec![1.0; c],
                gate_proj: det(i_dim, c, 50 + l),
                up_proj: det(i_dim, c, 60 + l),
                down_proj: det(c, i_dim, 70 + l),
            })
            .collect(),
        norm_weight: vec![1.0; c],
        lm_head: Some(det(v, c, 99)),
    };
    let bytes = encode_sohlm_v2(&spec).expect("encode reading-conditioned v2");
    let lm = SohLm::from_bytes(bytes).expect("open reading-conditioned v2");
    assert!(lm.info().reading_conditioned);

    let ctx = "あい";
    let reading = "あいあい";
    let surfaces = ["漢字", "漢", "あい", "漢字あ"];
    let cond_scores = lm
        .score_candidates_with_reading(Some(ctx), reading, &surfaces, 5_000)
        .expect("reading-conditioned scores");
    assert_eq!(cond_scores.len(), surfaces.len());

    // Verify exact equivalence against full unskipped sequence scores (`score_from_pos = 0`).
    let seqs = fit_reading_conditioned_sequences(
        &lm.tokenizer,
        lm.header.bos_id,
        ctx,
        reading,
        &surfaces,
        lm.header.n_positions as usize,
    )
    .unwrap();
    let lcp = longest_common_prefix_len(&seqs);
    assert!(
        lcp >= 8,
        "shared trunk [BOS, ctx..., <CLS>, reading..., <SEP>] must be >= 8 tokens, got {lcp}"
    );
    let mut scratch = model::ScratchBuffers::default();
    let full_scores = model::score_sequences(
        &lm.bytes,
        &lm.header,
        &lm.weights,
        &seqs,
        0,
        None,
        &mut scratch,
    )
    .unwrap();
    let (skipped_scores, stats) = model::score_sequences_with_stats(
        &lm.bytes,
        &lm.header,
        &lm.weights,
        &seqs,
        lcp.saturating_sub(1),
        None,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(skipped_scores, cond_scores);
    assert_eq!(stats.total_nodes - stats.lm_head_nodes, lcp - 1);
    for i in 0..surfaces.len() {
        for j in 0..surfaces.len() {
            let d_full = full_scores[i] - full_scores[j];
            let d_cond = cond_scores[i] - cond_scores[j];
            assert!(
                (d_full - d_cond).abs() < 1e-4,
                "pair ({i},{j}): d_full={d_full} d_cond={d_cond}"
            );
        }
    }
}

#[test]
fn conversion_scoped_prefix_kv_cache_matches_uncached_deltas_and_zeroizes_on_exit() {
    for quant in [
        QUANT_Q8_0,
        QUANT_Q6_0,
        QUANT_Q4_0,
        QUANT_Q5_0,
        QUANT_Q4_Q5_HEAD,
    ] {
        let bytes = tiny_synthetic_llama_sohlm("test-kv-cache+123456789abc", quant, 1, true, 1.19);
        let lm = SohLm::from_bytes(bytes).expect("open synthetic llama");

        let ctx = "あい漢字あい";
        let pass1 = ["漢字あい漢", "漢字ああい", "あい漢字漢"];
        // Include both shared-prefix edits and a word-0 divergent probe ("あ漢字あい").
        let pass2 = ["漢字あい漢", "漢字あい字", "あ漢字あい"];
        // Stage-7 veto pair: both candidates already visited in Pass 1 / Pass 2!
        let veto_pair = ["漢字あい漢", "漢字あい字"];

        // 1. Standalone uncached reference scores (outside any conversion scope).
        let ref_p1 = lm
            .score_candidates_with_context(ctx, &pass1, 5_000)
            .expect("uncached pass 1");
        let ref_p2 = lm
            .score_candidates_with_context(ctx, &pass2, 5_000)
            .expect("uncached pass 2");
        let ref_veto = lm
            .score_candidates_with_context(ctx, &veto_pair, 5_000)
            .expect("uncached veto");
        {
            let guard = lm.scratch.lock().unwrap();
            assert_eq!(guard.kv_cache.cached_token_count(), 0);
            assert!(!guard.kv_cache.has_nonzero_kv());
        }

        // 2. Direct low-level stats check: full-trie KV + LSE reuse across Pass 1 -> Pass 2 -> Veto.
        let seqs1 =
            fit_left_context_sequences(&lm.tokenizer, ctx, &pass1, lm.header.n_positions as usize)
                .unwrap();
        let seqs2 =
            fit_left_context_sequences(&lm.tokenizer, ctx, &pass2, lm.header.n_positions as usize)
                .unwrap();
        let seqs_veto = fit_left_context_sequences(
            &lm.tokenizer,
            ctx,
            &veto_pair,
            lm.header.n_positions as usize,
        )
        .unwrap();
        let lcp1 = longest_common_prefix_len(&seqs1);
        let lcp2 = longest_common_prefix_len(&seqs2);
        let lcp_v = longest_common_prefix_len(&seqs_veto);
        let mut local_scratch = model::ScratchBuffers::default();
        let (_s1, st1) = model::score_sequences_with_stats_cached(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &seqs1,
            lcp1.saturating_sub(1),
            None,
            &mut local_scratch,
            true,
        )
        .unwrap();
        assert_eq!(st1.cached_prefix_nodes, 0);
        assert_eq!(st1.cached_lse_nodes, 0);
        assert_eq!(local_scratch.kv_cache.cached_token_count(), st1.total_nodes);

        let (s2_cached, st2) = model::score_sequences_with_stats_cached(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &seqs2,
            lcp2.saturating_sub(1),
            None,
            &mut local_scratch,
            true,
        )
        .unwrap();
        assert!(
            st2.cached_prefix_nodes > lcp2.saturating_sub(1),
            "full-trie KV cache must reuse nodes beyond batch LCP"
        );
        assert!(
            st2.cached_lse_nodes > 0,
            "LSE cache must reuse already-swept lm_head parent nodes"
        );
        for i in 0..pass2.len() {
            for j in 0..pass2.len() {
                let d_ref = ref_p2[i] - ref_p2[j];
                let d_got = s2_cached[i] - s2_cached[j];
                assert!(
                    (d_ref - d_got).abs() < 1e-4,
                    "synthetic quant={quant} pair ({i},{j}): d_ref={d_ref} d_got={d_got}"
                );
            }
        }

        // Stage-7 veto pair hits 100% of KV nodes (0 Llama layers) and 100% of LSE nodes (0 lm_head sweeps).
        let (sv_cached, st_v) = model::score_sequences_with_stats_cached(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &seqs_veto,
            lcp_v.saturating_sub(1),
            None,
            &mut local_scratch,
            true,
        )
        .unwrap();
        assert_eq!(st_v.cached_prefix_nodes, st_v.total_nodes);
        assert_eq!(st_v.cached_lse_nodes, st_v.lm_head_nodes);
        assert!(
            ((ref_veto[0] - ref_veto[1]) - (sv_cached[0] - sv_cached[1])).abs() < 1e-4,
            "veto delta mismatch for quant={quant}"
        );

        // 2b. `no_ctx` word-0 (`k = 0`) divergence check (`lcp == 1`, just `[BOS]`).
        local_scratch.clear_kv_cache();
        let noctx_p1: Vec<Vec<u32>> = pass1.iter().map(|s| lm.tokenizer.encode(s, true)).collect();
        let noctx_p2: Vec<Vec<u32>> = pass2.iter().map(|s| lm.tokenizer.encode(s, true)).collect();
        let ref_noctx_p2 = lm
            .score_candidates_relative(&pass2, 5_000)
            .expect("uncached noctx p2");
        let lcp_np1 = longest_common_prefix_len(&noctx_p1);
        let lcp_np2 = longest_common_prefix_len(&noctx_p2);
        assert!(
                lcp_np2 <= 2,
                "word-0 edit collapses no_ctx batch LCP to [BOS] (plus optional dummy prefix), got {lcp_np2}"
            );
        let _ = model::score_sequences_with_stats_cached(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &noctx_p1,
            lcp_np1.saturating_sub(1),
            None,
            &mut local_scratch,
            true,
        )
        .unwrap();
        let (s_np2, st_np2) = model::score_sequences_with_stats_cached(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &noctx_p2,
            lcp_np2.saturating_sub(1),
            None,
            &mut local_scratch,
            true,
        )
        .unwrap();
        assert!(
            st_np2.cached_prefix_nodes >= noctx_p2[0].len().saturating_sub(1),
            "no_ctx word-0 edit must still reuse 100% of pass1_best's trie nodes"
        );
        for i in 0..pass2.len() {
            for j in 0..pass2.len() {
                let d_ref = ref_noctx_p2[i] - ref_noctx_p2[j];
                let d_got = s_np2[i] - s_np2[j];
                assert!(
                    (d_ref - d_got).abs() < 1e-4,
                    "no_ctx quant={quant} pair ({i},{j}): d_ref={d_ref} d_got={d_got}"
                );
            }
        }

        // Mid-pass expired deadline aborts cleanly without poisoning existing cached nodes.
        let expired = Instant::now().checked_sub(Duration::from_millis(1));
        assert!(model::score_sequences_with_stats_cached(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &seqs2,
            lcp2.saturating_sub(1),
            expired,
            &mut local_scratch,
            true,
        )
        .is_none());

        // 3. End-to-end SentenceReranker scope lifecycle + zeroization check.
        SentenceReranker::begin_conversion_scope(&lm);
        let scoped_p1 = lm
            .score_candidates_with_context(ctx, &pass1, 5_000)
            .expect("scoped pass 1");
        {
            let guard = lm.scratch.lock().unwrap();
            assert!(guard.kv_cache.cached_token_count() > 0);
            assert!(guard.kv_cache.has_nonzero_kv());
        }
        let scoped_p2 = lm
            .score_candidates_with_context(ctx, &pass2, 5_000)
            .expect("scoped pass 2");
        let scoped_veto = lm
            .score_candidates_with_context(ctx, &veto_pair, 5_000)
            .expect("scoped veto");
        SentenceReranker::end_conversion_scope(&lm);
        {
            let guard = lm.scratch.lock().unwrap();
            assert_eq!(
                guard.kv_cache.cached_token_count(),
                0,
                "token IDs must be cleared immediately on scope exit"
            );
            assert!(
                !guard.kv_cache.has_nonzero_kv(),
                "KV/hidden/LSE buffers must be zeroized immediately on scope exit"
            );
        }
        for i in 0..pass1.len() {
            for j in 0..pass1.len() {
                assert!(((ref_p1[i] - ref_p1[j]) - (scoped_p1[i] - scoped_p1[j])).abs() < 1e-4);
            }
        }
        for i in 0..pass2.len() {
            for j in 0..pass2.len() {
                assert!(((ref_p2[i] - ref_p2[j]) - (scoped_p2[i] - scoped_p2[j])).abs() < 1e-4);
            }
        }
        assert!(((ref_veto[0] - ref_veto[1]) - (scoped_veto[0] - scoped_veto[1])).abs() < 1e-4);
    }

    // 4. Real 102.4 MB `Soh-LM v2` multi-pass (including word-0 divergence + veto) parity & zeroization check.
    let real_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
    if real_path.is_file() {
        let real_lm = SohLm::open(&real_path).expect("open system.sohlm");
        if real_lm.info().arch_kind == ARCH_LLAMA {
            {
                let guard = real_lm.scratch.lock().unwrap();
                assert!(
                    guard.kv_cache.is_preallocated(),
                    "SohLm::open must pre-allocate and pre-fault PrefixKvCache off the typing path"
                );
                assert_eq!(guard.kv_cache.cached_token_count(), 0);
                assert!(
                    !guard.kv_cache.has_nonzero_kv(),
                    "SohLm::open warmup must leave zero residual KV/token state"
                );
            }
            let r_ctx = "今回のリリースに向けて社内で設計書と仕様書を確認したうえで、";
            let r_p1 = [
                "機関の記録を更新する方針とした。",
                "期間の記録を更新する方針とした。",
                "機関の記録を行進する方針とした。",
            ];
            let r_p2 = [
                "期間の記録を更新する方針とした。",
                "貴館の記録を更新する方針とした。",
                "期間の記録を更新する方針にした。",
            ];
            let r_veto = [
                "期間の記録を更新する方針とした。",
                "機関の記録を更新する方針とした。",
            ];
            let uncached_p2 = real_lm
                .score_candidates_with_context(r_ctx, &r_p2, 5_000)
                .expect("real uncached p2");
            let uncached_noctx_p2 = real_lm
                .score_candidates_relative(&r_p2, 5_000)
                .expect("real uncached noctx p2");
            let uncached_veto = real_lm
                .score_candidates_with_context(r_ctx, &r_veto, 5_000)
                .expect("real uncached veto");

            SentenceReranker::begin_conversion_scope(&real_lm);
            let _ = real_lm
                .score_candidates_with_context(r_ctx, &r_p1, 5_000)
                .expect("real scoped p1");
            let cached_p2 = real_lm
                .score_candidates_with_context(r_ctx, &r_p2, 5_000)
                .expect("real scoped p2");
            let cached_veto = real_lm
                .score_candidates_with_context(r_ctx, &r_veto, 5_000)
                .expect("real scoped veto");
            SentenceReranker::end_conversion_scope(&real_lm);
            {
                let guard = real_lm.scratch.lock().unwrap();
                assert_eq!(guard.kv_cache.cached_token_count(), 0);
                assert!(!guard.kv_cache.has_nonzero_kv());
            }

            SentenceReranker::begin_conversion_scope(&real_lm);
            let _ = real_lm
                .score_candidates_relative(&r_p1, 5_000)
                .expect("real scoped noctx p1");
            let cached_noctx_p2 = real_lm
                .score_candidates_relative(&r_p2, 5_000)
                .expect("real scoped noctx p2");
            SentenceReranker::end_conversion_scope(&real_lm);
            {
                let guard = real_lm.scratch.lock().unwrap();
                assert_eq!(guard.kv_cache.cached_token_count(), 0);
                assert!(!guard.kv_cache.has_nonzero_kv());
            }

            for i in 0..r_p2.len() {
                for j in 0..r_p2.len() {
                    let d_u = uncached_p2[i] - uncached_p2[j];
                    let d_c = cached_p2[i] - cached_p2[j];
                    assert!(
                        (d_u - d_c).abs() < 1e-3,
                        "real Soh-LM v2 ctx pair ({i},{j}): d_u={d_u} d_c={d_c}"
                    );
                    let dn_u = uncached_noctx_p2[i] - uncached_noctx_p2[j];
                    let dn_c = cached_noctx_p2[i] - cached_noctx_p2[j];
                    assert!(
                        (dn_u - dn_c).abs() < 1e-3,
                        "real Soh-LM v2 noctx word-0 pair ({i},{j}): dn_u={dn_u} dn_c={dn_c}"
                    );
                }
            }
            assert!(
                ((uncached_veto[0] - uncached_veto[1]) - (cached_veto[0] - cached_veto[1])).abs()
                    < 1e-3
            );

            // End-to-end Engine::plan_with_context_and_lm RAII zeroization & val500 homophone check.
            let dict_path =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
            if dict_path.is_file() {
                let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
                let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
                    .expect("open system.sohdict");
                let engine = soh_core::Engine::with_dictionary(dict);
                for (reading_str, want) in [
                    (
                        "ひじょうにせんえいながぞうがえられます。",
                        "非常に鮮鋭な画像が得られます。",
                    ),
                    ("せんえいかするたいりつ", "先鋭化する対立"),
                    ("ごうほうおよびほうきゅう", "号俸及び俸給"),
                    ("ごうほうてきなてつづき", "合法的な手続き"),
                ] {
                    let r = soh_core::Reading::untyped(reading_str);
                    let plan =
                        engine.plan_with_context_and_lm(&r, 0..r.len(), None, Some(&real_lm));
                    let got: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
                    assert_eq!(got, want, "reading={reading_str}");
                    let guard = real_lm.scratch.lock().unwrap();
                    assert_eq!(
                        guard.kv_cache.cached_token_count(),
                        0,
                        "Engine::plan_with RAII guard must clear cached tokens on exit"
                    );
                    assert!(
                        !guard.kv_cache.has_nonzero_kv(),
                        "Engine::plan_with RAII guard must zeroize KV/LSE buffers on exit"
                    );
                }
            }
        }
    }
}

#[test]
fn concurrent_scopes_and_poisoned_scratch_isolate_and_zeroize_kv_cache() {
    use std::sync::{Arc, Barrier};

    let bytes =
        tiny_synthetic_llama_sohlm("test-concurrent-kv+12345678", QUANT_Q8_0, 1, true, 1.19);
    let lm = Arc::new(SohLm::from_bytes(bytes).expect("open synthetic llama"));

    let ctx_a = "あい漢字あい";
    let cands_a = ["漢字あい漢", "漢字あい字", "あ漢字あい"];
    let ctx_b = "字漢字あいあ";
    let cands_b = ["あい漢字漢", "漢字ああい", "字あい漢字"];
    let ref_a = lm
        .score_candidates_with_context(ctx_a, &cands_a, 5_000)
        .unwrap();
    let ref_b = lm
        .score_candidates_with_context(ctx_b, &cands_b, 5_000)
        .unwrap();

    // 1. Two threads sharing one `Arc<SohLm>` with interleaved scope lifecycles.
    let barrier = Arc::new(Barrier::new(2));
    let lm_a = Arc::clone(&lm);
    let bar_a = Arc::clone(&barrier);
    let t_a = std::thread::spawn(move || {
        SentenceReranker::begin_conversion_scope(lm_a.as_ref());
        let _ = lm_a
            .score_candidates_with_context(ctx_a, &cands_a, 5_000)
            .unwrap();
        bar_a.wait();
        let s2 = lm_a
            .score_candidates_with_context(ctx_a, &cands_a, 5_000)
            .unwrap();
        SentenceReranker::end_conversion_scope(lm_a.as_ref());
        bar_a.wait();
        s2
    });

    let lm_b = Arc::clone(&lm);
    let bar_b = Arc::clone(&barrier);
    let t_b = std::thread::spawn(move || {
        SentenceReranker::begin_conversion_scope(lm_b.as_ref());
        bar_b.wait();
        let s1 = lm_b
            .score_candidates_with_context(ctx_b, &cands_b, 5_000)
            .unwrap();
        bar_b.wait();
        let s2 = lm_b
            .score_candidates_with_context(ctx_b, &cands_b, 5_000)
            .unwrap();
        SentenceReranker::end_conversion_scope(lm_b.as_ref());
        (s1, s2)
    });

    let got_a = t_a.join().unwrap();
    let (got_b1, got_b2) = t_b.join().unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!(((ref_a[i] - ref_a[j]) - (got_a[i] - got_a[j])).abs() < 1e-4);
            assert!(((ref_b[i] - ref_b[j]) - (got_b1[i] - got_b1[j])).abs() < 1e-4);
            assert!(((ref_b[i] - ref_b[j]) - (got_b2[i] - got_b2[j])).abs() < 1e-4);
        }
    }
    {
        let guard = lm.scratch.lock().unwrap();
        assert_eq!(guard.kv_cache.cached_token_count(), 0);
        assert!(!guard.kv_cache.has_nonzero_kv());
    }

    // 2. Poisoned `scratch` mutex must still be recovered and zeroized on `end_conversion_scope`.
    struct ScopeDrop<'a>(&'a SohLm);
    impl Drop for ScopeDrop<'_> {
        fn drop(&mut self) {
            SentenceReranker::end_conversion_scope(self.0);
        }
    }
    let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        SentenceReranker::begin_conversion_scope(lm.as_ref());
        let _guard_drop = ScopeDrop(lm.as_ref());
        let _ = lm
            .score_candidates_with_context(ctx_a, &cands_a, 5_000)
            .unwrap();
        let _lock_while_panicking = lm.scratch.lock().unwrap();
        panic!("synthetic panic while holding scratch mutex");
    }));
    assert!(unwind_res.is_err());
    assert!(lm.scratch.is_poisoned());
    let recovered = lm.scratch.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(
        recovered.kv_cache.cached_token_count(),
        0,
        "poisoned scratch mutex must still clear cached tokens during unwind"
    );
    assert!(
        !recovered.kv_cache.has_nonzero_kv(),
        "poisoned scratch mutex must still zeroize KV/LSE buffers during unwind"
    );
}

#[test]
fn real_soh_lm_v2_v060_setsu_nai_euro_symbols_and_work_context_compounds() {
    let dict_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
    let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }
    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
    let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
        .expect("open system.sohdict");
    let engine = soh_core::Engine::with_dictionary(dict);
    let raw_lm = SohLm::open(&lm_path).expect("open system.sohlm");
    struct GenerousReadingLm(SohLm);
    impl soh_core::SentenceReranker for GenerousReadingLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.0.score_candidates(surfaces, 5_000)
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.0
                .score_candidates_with_context(left_context, surfaces, 5_000)
        }
        fn score_candidates_with_reading(
            &self,
            left_context: Option<&str>,
            reading: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            soh_core::SentenceReranker::score_candidates_with_reading(
                &self.0,
                left_context,
                reading,
                surfaces,
                5_000,
            )
        }
        fn begin_conversion_scope(&self) {
            soh_core::SentenceReranker::begin_conversion_scope(&self.0);
        }
        fn end_conversion_scope(&self) {
            soh_core::SentenceReranker::end_conversion_scope(&self.0);
        }
        fn conversion_deadline_override_ms(&self) -> Option<u32> {
            Some(5_000)
        }
        fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
            soh_core::SentenceReranker::bos_dummy_prefix_content_chars(&self.0, surface)
        }
        fn label(&self) -> &str {
            self.0.label()
        }
    }
    let lm = GenerousReadingLm(raw_lm);

    let convert = |ctx: Option<&str>, reading_str: &str| -> String {
        let reading = soh_core::Reading::untyped(reading_str);
        let plan = engine.plan_with_context_and_lm(&reading, 0..reading.len(), ctx, Some(&lm));
        plan.segments.iter().map(|s| s.shown.as_str()).collect()
    };

    // 1. Bound suffix `〜説` + predicate `ないの？` disambiguated from single-word
    // adjective `切ない`, while preserving genuine `胸が切ないの？`.
    assert_eq!(
        convert(
            None,
            "このじゃまがはいらなければ、もう90こえてるせつないの？"
        ),
        "この邪魔が入らなければ、もう90超えてる説ないの？"
    );
    assert_eq!(
        convert(
            Some("この邪魔が入らなければ、"),
            "もう90こえてるせつないの？"
        ),
        "もう90超えてる説ないの？"
    );
    assert_eq!(convert(None, "むねがせつないの？"), "胸が切ないの？");

    // 2. Multi-morpheme `WorkContext` compound (`ワードフリック`) and `ワード文書` default.
    assert_eq!(
        convert(
            Some("スマートフォンではワードフリック入力が便利だ。"),
            "わーどふりっくをつかう"
        ),
        "ワードフリックを使う"
    );
    assert_eq!(convert(None, "わーどぶんしょをひらく"), "ワード文書を開く");

    // 3. Deverbal noun / suffix `〜被り` (`タスク被り`) vs 1-kanji nanori heteronym
    // `たすく -> 佐` + archaic `かぶり -> 頭` (`佐頭`), while keeping verb `を被り`.
    assert_eq!(convert(None, "たすくかぶり"), "タスク被り");
    assert_eq!(
        convert(None, "たすくかぶりになってた"),
        "タスク被りになってた"
    );
    assert_eq!(convert(None, "これはたすくかぶり"), "これはタスク被り");
    assert_eq!(convert(None, "きゃらかぶりをさける"), "キャラ被りを避ける");
    assert_eq!(convert(None, "かくにんぬけをふせぐ"), "確認抜けを防ぐ");
    assert_eq!(
        convert(None, "ぼうしをかぶり、でかけた"),
        "帽子を被り、出かけた"
    );

    // 4. Euro (`€`) and everyday symbols convertible via `ゆーろ`, `ゆーろきごう`,
    // `やじるし`, `こめじるし`, `ぷらまい` without hijacking normal 1-best prose,
    // and with `€` strictly ahead of emoji `💶` on `ゆーろ`.
    assert_eq!(
        convert(None, "ゆーろきごうがへんかんできない"),
        "ユーロ記号が変換できない"
    );
    {
        let r_euro = soh_core::Reading::untyped("ゆーろ");
        let seg_euro = engine.convert_as_one(&r_euro, 0..r_euro.len());
        let euro_pos = seg_euro
            .candidates
            .iter()
            .position(|c| c.surface == "€")
            .expect("€ in ゆーろ candidates");
        let bill_pos = seg_euro
            .candidates
            .iter()
            .position(|c| c.surface == "💶")
            .expect("💶 in ゆーろ candidates");
        assert!(euro_pos < bill_pos);
    }
    for (reading_str, top1, sym) in [
        ("ゆーろ", "ユーロ", "€"),
        ("ゆーろきごう", "ユーロ記号", "€"),
        ("やじるし", "矢印", "→"),
        ("こめじるし", "米印", "※"),
        ("ぷらまい", "プラマイ", "±"),
    ] {
        let r = soh_core::Reading::untyped(reading_str);
        let plan = engine.plan_with_lm(&r, 0..r.len(), Some(&lm));
        let shown: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
        assert_eq!(shown, top1, "1-best prose preserved for {reading_str}");
        let seg = engine.convert_as_one(&r, 0..r.len());
        assert!(
            seg.candidates.iter().any(|c| c.surface == sym),
            "expected symbol {sym} in candidates for {reading_str}: {:?}",
            seg.candidates
                .iter()
                .take(8)
                .map(|c| &c.surface)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn bos_dummy_prefix_asymmetry_calibration_rescues_pruned_compound_verbs() {
    let dict_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
    let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }
    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
    let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
        .expect("open system.sohdict");
    let engine = soh_core::Engine::with_dictionary(dict);
    let lm = std::sync::Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
    assert_eq!(
        SentenceReranker::bos_dummy_prefix_content_chars(lm.as_ref(), "退役する"),
        Some(0)
    );
    assert_eq!(
        SentenceReranker::bos_dummy_prefix_content_chars(lm.as_ref(), "体液する"),
        Some(1)
    );
    assert_eq!(
        SentenceReranker::bos_dummy_prefix_content_chars(lm.as_ref(), "起動設定の変更"),
        Some(2)
    );
    let glm = GenerousLm(lm);
    for (ctx, reading_str, expected) in [
        (None, "たいえきする", "退役する"),
        (None, "たいえきする。", "退役する。"),
        (None, "たいえきした。", "退役した。"),
        (None, "たいえきさせる", "退役させる"),
        (None, "たいえきをおねがいします", "退役をお願いします"),
        (
            None,
            "たいえきだけおねがいできませんか",
            "退役だけお願いできませんか",
        ),
        (Some("このスレッドの、旧SWQoS "), "たいえきだけ", "退役だけ"),
        (Some("旧 v0.7.2 "), "たいえきだけ", "退役だけ"),
        (Some("旧v0.7.2の"), "たいえき", "退役"),
        (Some("旧 .sohlm の"), "たいえき", "退役"),
        (Some("旧 API-v2.1 "), "たいえきだけ", "退役だけ"),
        (
            Some("このスレッドの、旧SWQoS "),
            "たいえきだけおねがいできませんか",
            "退役だけお願いできませんか",
        ),
        (Some("- "), "たいえきする", "退役する"),
        (Some("1. "), "たいえきする", "退役する"),
        (
            Some("PR #145 "),
            "きどうせっていのへんこう",
            "起動設定の変更",
        ),
        (None, "たいえきをさいしゅする", "体液を採取する"),
        (
            None,
            "たいえきのけんさをおねがいします",
            "体液の検査をお願いします",
        ),
        (
            None,
            "たいえきのさいしゅだけおねがいできませんか",
            "体液の採取だけお願いできませんか",
        ),
        (Some("患者の"), "たいえきだけ", "体液だけ"),
    ] {
        let r = soh_core::Reading::untyped(reading_str);
        let plan = engine.plan_with_context_and_lm(&r, 0..r.len(), ctx, Some(&glm));
        let shown: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
        assert_eq!(shown, expected, "ctx={ctx:?} reading={reading_str}");
    }
}

#[test]
fn prefix_kv_cache_grows_across_256_to_1536_boundary_saturates_and_shrinks_zeroized() {
    let bytes = tiny_synthetic_llama_sohlm("test-kv-grow+123456789abc", QUANT_Q8_0, 1, true, 1.15);
    let lm = SohLm::from_bytes(bytes).expect("open synthetic llama");

    // Build distinct `<= n_positions` sequences diverging right after BOS so
    // multi-pass trie insertion crosses `256 -> 512 -> 1024 -> 1536` and
    // overflows past `1536`.
    let vocab = lm.header.vocab_size;
    let seq_tokens = (lm.header.n_positions as usize).min(25);
    let body_len = seq_tokens - 1;
    let mk_batch = |batch_offset: usize, count: usize| -> Vec<Vec<u32>> {
        (0..count)
            .map(|i| {
                let mut seq = Vec::with_capacity(seq_tokens);
                seq.push(lm.header.bos_id);
                for t in 0..body_len {
                    let id = 4
                        + (((batch_offset + i) * 13 + t * 7 + ((batch_offset + i) ^ t)) as u32)
                            % (vocab - 4);
                    seq.push(id);
                }
                seq
            })
            .collect()
    };
    let batch1 = mk_batch(0, 16); // > 300 unique nodes -> crosses 256 -> 512
    let batch2 = mk_batch(100, 32); // + > 600 nodes -> crosses 512 -> 1024
    let batch3 = mk_batch(300, 48); // + > 900 nodes -> crosses 1024 -> 1536 and saturates past 1536

    let mut uncached_scratch = model::ScratchBuffers::default();
    let ref1 = model::score_sequences_with_stats_cached(
        lm.bytes.as_slice(),
        &lm.header,
        &lm.weights,
        &batch1,
        0,
        None,
        &mut uncached_scratch,
        false,
    )
    .unwrap()
    .0;
    let ref2 = model::score_sequences_with_stats_cached(
        lm.bytes.as_slice(),
        &lm.header,
        &lm.weights,
        &batch2,
        0,
        None,
        &mut uncached_scratch,
        false,
    )
    .unwrap()
    .0;
    let ref3 = model::score_sequences_with_stats_cached(
        lm.bytes.as_slice(),
        &lm.header,
        &lm.weights,
        &batch3,
        0,
        None,
        &mut uncached_scratch,
        false,
    )
    .unwrap()
    .0;

    let mut cached_scratch = model::ScratchBuffers::default();
    let got1 = model::score_sequences_with_stats_cached(
        lm.bytes.as_slice(),
        &lm.header,
        &lm.weights,
        &batch1,
        0,
        None,
        &mut cached_scratch,
        true,
    )
    .unwrap()
    .0;
    assert_eq!(cached_scratch.kv_cache.allocated_node_capacity(), 512);
    assert!(cached_scratch.kv_cache.cached_token_count() > 256);

    let got2 = model::score_sequences_with_stats_cached(
        lm.bytes.as_slice(),
        &lm.header,
        &lm.weights,
        &batch2,
        0,
        None,
        &mut cached_scratch,
        true,
    )
    .unwrap()
    .0;
    assert!(cached_scratch.kv_cache.allocated_node_capacity() >= 1024);

    let got3 = model::score_sequences_with_stats_cached(
        lm.bytes.as_slice(),
        &lm.header,
        &lm.weights,
        &batch3,
        0,
        None,
        &mut cached_scratch,
        true,
    )
    .unwrap()
    .0;
    assert_eq!(cached_scratch.kv_cache.allocated_node_capacity(), 1536);
    assert_eq!(cached_scratch.kv_cache.cached_token_count(), 1536);

    // Re-scoring a cross-batch subset spanning nodes `< 256`, `256..1536`, and `> 1536`
    // must match uncached log-likelihoods within floating-point tolerance.
    let mixed = vec![batch1[0].clone(), batch2[5].clone(), batch3[47].clone()];
    let ref_mixed = model::score_sequences_with_stats_cached(
        lm.bytes.as_slice(),
        &lm.header,
        &lm.weights,
        &mixed,
        0,
        None,
        &mut uncached_scratch,
        false,
    )
    .unwrap()
    .0;
    let (got_mixed, st_mixed) = model::score_sequences_with_stats_cached(
        lm.bytes.as_slice(),
        &lm.header,
        &lm.weights,
        &mixed,
        0,
        None,
        &mut cached_scratch,
        true,
    )
    .unwrap();
    assert!(st_mixed.cached_prefix_nodes >= 45);
    for (a, b) in ref1
        .iter()
        .zip(&got1)
        .chain(ref2.iter().zip(&got2))
        .chain(ref3.iter().zip(&got3))
        .chain(ref_mixed.iter().zip(&got_mixed))
    {
        assert!((a - b).abs() < 1e-4, "ref={a} got={b}");
    }

    // Scope exit must zeroize all 1,536 slots and shrink back to 256 warm nodes.
    cached_scratch.clear_kv_cache();
    assert_eq!(cached_scratch.kv_cache.allocated_node_capacity(), 256);
    assert_eq!(cached_scratch.kv_cache.cached_token_count(), 0);
    assert!(!cached_scratch.kv_cache.has_nonzero_kv());
}

#[test]
fn real_soh_lm_v5_continuous_heteronym_sahen_and_kai_calibration() {
    let dict_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
    let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }
    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
    let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
        .expect("open system.sohdict");
    let engine = std::sync::Arc::new(soh_core::Engine::with_dictionary(dict));
    let raw_lm = SohLm::open(&lm_path).expect("open system.sohlm");
    struct GenerousReadingLm(SohLm);
    impl soh_core::SentenceReranker for GenerousReadingLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.0.score_candidates(surfaces, 5_000)
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.0
                .score_candidates_with_context(left_context, surfaces, 5_000)
        }
        fn score_candidates_with_reading(
            &self,
            left_context: Option<&str>,
            reading: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            soh_core::SentenceReranker::score_candidates_with_reading(
                &self.0,
                left_context,
                reading,
                surfaces,
                5_000,
            )
        }
        fn begin_conversion_scope(&self) {
            soh_core::SentenceReranker::begin_conversion_scope(&self.0);
        }
        fn end_conversion_scope(&self) {
            soh_core::SentenceReranker::end_conversion_scope(&self.0);
        }
        fn conversion_deadline_override_ms(&self) -> Option<u32> {
            Some(5_000)
        }
        fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
            soh_core::SentenceReranker::bos_dummy_prefix_content_chars(&self.0, surface)
        }
        fn label(&self) -> &str {
            self.0.label()
        }
    }
    let lm = std::sync::Arc::new(GenerousReadingLm(raw_lm));

    let cases: &[(Option<&str>, &str, &str)] = &[
        // Pre-predicate adverbial & particle-dropped common-noun slots
        (None, "きょうたした", "今日足した"),
        (
            None,
            "しくみもりかいできるりょうくめている？",
            "仕組みも理解できる量組めている？",
        ),
        (None, "このりょうくめている？", "この量組めている？"),
        (
            None,
            "のこっているりょうくめている？",
            "残っている量組めている？",
        ),
        (Some("コンパクトな"), "りょうくめている？", "量組めている？"),
        (None, "1じかんきょうかかった", "1時間強かかった"),
        (None, "5ふんきょういただいた", "5分強いただいた"),
        (None, "すうじかんきょうかかった", "数時間強かかった"),
        (None, "じゅうぶんきょうたした", "十分今日足した"),
        (None, "いちばんきょうたした", "一番今日足した"),
        (None, "なんかいきょうためした", "何回今日試した"),
        (None, "ふたりきょうきた", "二人今日来た"),
        (None, "ひろしまのくれいった", "広島の呉行った"),
        (Some("呉港に寄った。"), "くれいった", "呉行った"),
        (None, "おおさかのさかいいった", "大阪の堺いった"),
        (None, "かわをさかいにわかれている", "川を境に分かれている"),
        (None, "すはだにじかにふれる", "素肌に直に触れる"),
        (Some("船で"), "りょうにでる", "漁に出る"),
        (None, "かくがちがう", "格が違う"),
        (None, "さとうりょうきた？", "佐藤亮きた？"),
        // Technical *解 mathematical/scientific compounds & neighbor compound controls
        (None, "かんぜんかい", "完全解"),
        (None, "かんぜんかいが", "完全解が"),
        (None, "かんぜんかいは", "完全解は"),
        (None, "かんぜんかいを", "完全解を"),
        (None, "かんぜんかいの", "完全解の"),
        (None, "かんぜんかいに", "完全解に"),
        (None, "かんぜんかいです", "完全解です"),
        (None, "きんじかいをもとめる", "近似解を求める"),
        (None, "いっぱんかいととくしゅかい", "一般解と特殊解"),
        (None, "げんみつかいとかいせきかい", "厳密解と解析解"),
        (None, "すうちかいとたいいきかい", "数値解と大域解"),
        (None, "ゆいいつかいとしょきかい", "唯一解と初期解"),
        (None, "すうちかいせき", "数値解析"),
        (None, "しょきかいはつ", "初期開発"),
        (None, "きほんかいけい", "基本会計"),
        (None, "かんぜんかいけつ", "完全解決"),
        // 1-kanji heteronyms, サ変接続 nominal frames, & first-choice calibration
        (None, "ずも", "図も"),
        (None, "ずも、ぜんぜん", "図も、全然"),
        (None, "ずが", "図が"),
        (Some("確認した。\n"), "ずが", "図が"),
        (Some("確認した。"), "ずが", "図が"),
        (Some("。"), "ずが", "図が"),
        (Some("この"), "ずが", "図が"),
        (None, "ずがおおきい", "図が大きい"),
        (Some("確認した。\n"), "ずがおおきい", "図が大きい"),
        (None, "ずがたかい", "図が高い"),
        (Some("確認した。\n"), "ずがたかい", "図が高い"),
        (None, "ずがみえない", "図が見えない"),
        (None, "しゃが", "社が"),
        (Some("確認した。\n"), "しゃが", "社が"),
        (None, "しゃは", "社は"),
        (None, "しゃがおおきい", "社が大きい"),
        (None, "へきが", "壁画"),
        (None, "へきがある", "癖がある"),
        (None, "へきがでる", "癖が出る"),
        (None, "しんがつよい", "芯が強い"),
        (None, "じゅくが", "塾が"),
        (None, "がいが", "害が"),
        (None, "とうかくをあらわす", "頭角を現す"),
        (None, "ずつうがする", "頭痛がする"),
        (None, "じどうしゃがとおる", "自動車が通る"),
        (None, "へきがをみる", "壁画を見る"),
        (None, "にんげんのかんけい", "人間の関係"),
        (None, "ふそくしている", "不足している"),
        (None, "3にんきた", "3人来た"),
        (Some("3"), "にん", "人"),
        (None, "たんとうしゃがきた", "担当者が来た"),
        (None, "このなかで", "この中で"),
        (None, "きょうじゅうにおねがいします", "今日中にお願いします"),
        (None, "ことしじゅうにおわらせる", "今年中に終わらせる"),
        (None, "せかいじゅうで", "世界中で"),
        (None, "にほんじゅうが", "日本中が"),
        (None, "そういうていで", "そういう体で"),
        (None, "しちにいれる", "質に入れる"),
        (None, "いとでした", "意図でした"),
        (None, "このいとでした", "この意図でした"),
        (None, "せつめいのいとでした。", "説明の意図でした。"),
        (None, "そういういとでした", "そういう意図でした"),
        (None, "あかいいとでした", "赤い糸でした"),
        (None, "ほそいいとでした", "細い糸でした"),
        (None, "きぬのいとでした", "絹の糸でした"),
        (None, "け", "毛"),
        (None, "けを", "毛を"),
        (None, "けも", "毛も"),
        (None, "このけも", "この毛も"),
        (None, "ねこのけがぬける", "猫の毛が抜ける"),
        (None, "えも", "絵も"),
        (None, "わは", "和は"),
        (None, "わを", "和を"),
        (None, "このわは", "この和は"),
        (None, "みは", "身は"),
        (Some("。"), "ずも", "図も"),
        (None, "ぴ", "ぴ"),
        (None, "ぴが", "ぴが"),
        (None, "ぐち", "愚痴"),
        (None, "ぐちをこぼす", "愚痴をこぼす"),
        // Honorific / colloquial prefix & post-quantity counter boundary invariants
        (None, "おうつくしい", "お美しい"),
        (None, "おやさしい", "お優しい"),
        (None, "ちょううれしい", "超嬉しい"),
        (None, "ちょうわかる", "超わかる"),
        (None, "いっしゅうかんきょうかかった", "一週間強かかった"),
        (None, "はんとしきょうかかった", "半年強かかった"),
        (None, "3わりじゃくへった", "3割弱減った"),
        (None, "すうじきょうなおした", "数字今日直した"),
        (None, "すうがくきょうべんきょうした", "数学今日勉強した"),
        (None, "1いきょうとった", "1位今日取った"),
        (None, "3にんきょうきた", "3人今日来た"),
        (None, "1ばんきょうたした", "1番今日足した"),
        (None, "2ばんきょうたした", "2番今日足した"),
        (None, "1ばんめきょうたした", "1番目今日足した"),
        (None, "2めきょうたした", "2目今日足した"),
        (None, "1こきょうたした", "1個強足した"),
        (None, "2こきょうたした", "2個強足した"),
        (None, "いっしゅうかんきょう", "一週間強"),
        (None, "はんぶんきょう", "半分強"),
        (None, "はんぶんきょうの", "半分強の"),
        (None, "すうじかんきょう", "数時間強"),
        (None, "にしぐち", "西口"),
        (None, "いっぱんかいけい", "一般会計"),
        (None, "いっぱんかいいん", "一般会員"),
        (None, "いっぱんかいぎ", "一般会議"),
        (None, "しょきかいいん", "初期会員"),
        // Post-ordinal 第N + 今日足した across Arabic-digit & Kanji-numeral ordinals + controls
        (None, "だい1きょうたした", "第1今日足した"),
        (None, "だい2きょうたした", "第2今日足した"),
        (None, "だい3きょうたした", "第3今日足した"),
        (None, "だい4きょうたした", "第4今日足した"),
        (None, "だい5きょうたした", "第5今日足した"),
        (None, "だい6きょうたした", "第6今日足した"),
        (None, "だい7きょうたした", "第7今日足した"),
        (None, "だい8きょうたした", "第8今日足した"),
        (None, "だい9きょうたした", "第9今日足した"),
        (None, "だい10きょうたした", "第10今日足した"),
        (None, "だいいちきょうたした", "第一今日足した"),
        (None, "だいにきょうたした", "第二今日足した"),
        (None, "だいさんきょうたした", "第三今日足した"),
        (None, "だいよんきょうたした", "第四今日足した"),
        (None, "だいろくきょうたした", "第六今日足した"),
        (None, "だいななきょうたした", "第七今日足した"),
        (None, "だいはちきょうたした", "第八今日足した"),
        (None, "だいきゅうきょうたした", "第九今日足した"),
        (None, "だいじゅうきょうたした", "第十今日足した"),
        (None, "だいごきょうたした", "第五今日足した"),
        (None, "だいごきょうやった", "第五今日やった"),
        (None, "だいきゅうきょうやった", "第九今日やった"),
        (None, "だいじゅういちきょうたした", "第十一今日足した"),
        (None, "だいじゅうよんきょうたした", "第十四今日足した"),
        (None, "だいじゅうごきょうたした", "第十五今日足した"),
        (None, "だいじゅうななきょうたした", "第十七今日足した"),
        (None, "だいじゅうはちきょうたした", "第十八今日足した"),
        (None, "だいじゅうきゅうきょうたした", "第十九今日足した"),
        (None, "だいにじゅうきょうたした", "第二十今日足した"),
        (None, "だいにじゅういちきょうたした", "第二十一今日足した"),
        (None, "だいにじゅうさんきょうたした", "第二十三今日足した"),
        (None, "だいにじゅうよんきょうたした", "第二十四今日足した"),
        (None, "だいにじゅうごきょうたした", "第二十五今日足した"),
        (None, "だいにじゅうきゅうきょうたした", "第二十九今日足した"),
        (None, "だいさんじゅうきょうたした", "第三十今日足した"),
        (None, "だいさんじゅうごきょうたした", "第三十五今日足した"),
        (None, "だいよんじゅうきょうたした", "第四十今日足した"),
        (None, "だいごじゅうきょうたした", "第五十今日足した"),
        (None, "だいろくじゅうきょうたした", "第六十今日足した"),
        (None, "だいななじゅうきょうたした", "第七十今日足した"),
        (None, "だいはちじゅうきょうたした", "第八十今日足した"),
        (None, "だいきゅうじゅうきょうたした", "第九十今日足した"),
        (None, "だいひゃくきょうたした", "第百今日足した"),
        (None, "だいきゅう", "代休"),
        (None, "だいご", "大子"),
        (Some("第"), "1きょうたした", "1今日足した"),
        (Some("第1"), "きょうたした", "今日足した"),
        (Some("第十"), "きょうたした", "今日足した"),
        (Some("第三十"), "きょうたした", "今日足した"),
        (None, "だい1きょうをわたる", "第1橋を渡る"),
        (None, "だい1かいかいさいした", "第1回開催した"),
        (None, "だい2しょうよんだ", "第2章読んだ"),
        (None, "だい3わみた", "第3話見た"),
        (None, "だい3きゅうなげた", "第3球投げた"),
        (None, "だい2れつならんだ", "第2列並んだ"),
        (None, "にきょうのたいけつ", "二強の対決"),
        (None, "さんきょうのたたかい", "三強の戦い"),
        (None, "さんきょうのたいけつ", "三強の対決"),
        (None, "よんきょうのたたかい", "四強の戦い"),
        (None, "だいいちさんきょう", "第一三共"),
        (None, "さんきょうせいやく", "三共製薬"),
        (None, "にきょうそろった", "二強揃った"),
        (None, "にきょうたたかった", "二強戦った"),
        (None, "さんきょうそろった", "三強揃った"),
        (None, "さんきょうたたかった", "三強戦った"),
        (None, "よんきょうそろった", "四強揃った"),
        (None, "よんきょうたたかった", "四強戦った"),
        (None, "えきにきょういった", "駅に今日行った"),
        (None, "たなかさんきょうきた", "田中さん今日来た"),
        (None, "きのうこいした", "昨日恋した"),
        (None, "すぐこいした", "すぐ恋した"),
        (None, "めぐろみた", "目黒三田"),
        (None, "かってくる", "買ってくる"),
        (None, "おわってしまった", "終わってしまった"),
        (None, "おくっていただいた", "送っていただいた"),
        (None, "かくにんしてください", "確認してください"),
        // Cross-commit suffix hosting & context-conditioned unhosted suffix priors
        (Some("東京"), "ぴ", "ぴ"),
        (Some("東京"), "ぴが", "ぴが"),
        (Some("メール"), "ぴが", "ぴが"),
        (Some("東京に"), "ぴが", "ぴが"),
        (Some("東京。"), "ぴが", "ぴが"),
        (Some("統一"), "ぴが", "ぴが"),
        (Some("同一"), "ぴが", "ぴが"),
        (Some("唯一"), "ぴが", "ぴが"),
        (Some("万一"), "ぴが", "ぴが"),
        (Some("第1"), "ぴが", "ぴが"),
        (Some("確認"), "ぐち", "愚痴"),
        (Some("メール"), "ぐち", "愚痴"),
        (Some("東京 "), "ぐち", "愚痴"),
        (Some("東京"), "け", "毛"),
        (Some("東京"), "けも", "毛も"),
        (Some("東京に"), "けも", "毛も"),
        (Some("東京。"), "けも", "毛も"),
        (Some("第1"), "わ", "話"),
        (Some("第1"), "わは", "話は"),
        (Some("第一"), "わ", "話"),
        (Some("第一"), "わは", "話は"),
        (Some("徳川"), "け", "家"),
        (Some("徳川"), "けは", "家は"),
        (Some("江戸幕府の徳川"), "け", "家"),
        (Some("3"), "へや", "部屋"),
        (Some("3"), "ぺや", "部屋"),
        (Some("6"), "ぺや", "部屋"),
        (Some("8"), "ぺや", "部屋"),
        (Some("10"), "ぺや", "部屋"),
        (Some("三"), "ぺや", "部屋"),
        (Some("四"), "ぺや", "部屋"),
        (Some("1"), "ぽん", "本"),
        (Some("6"), "ぽん", "本"),
        (Some("8"), "ぽん", "本"),
        (Some("6"), "ぷん", "分"),
        // Short [1-mora stem + particle] bunsetsus vs genuine 2-mora katakana words across contexts
        (Some("メール"), "けも", "毛も"),
        (Some("データ"), "けも", "毛も"),
        (Some("ファイル"), "けも", "毛も"),
        (Some("API"), "けも", "毛も"),
        (Some("東京 "), "えも", "絵も"),
        (Some("メール"), "えも", "絵も"),
        (Some("API"), "えも", "絵も"),
        (Some("メール"), "みは", "身は"),
        (Some("データ"), "みは", "身は"),
        (Some("API"), "みは", "身は"),
        (Some("メール"), "めも", "メモ"),
        (Some("メール"), "でも", "でも"),
        (Some("メール"), "けあ", "ケア"),
        (Some("メール"), "ぺあ", "ペア"),
        (Some("API"), "めも", "メモ"),
        (Some("データ"), "けあ", "ケア"),
        (Some("ファイル"), "ぺあ", "ペア"),
        (Some("食べ"), "ては", "ては"),
        (Some("見"), "ては", "ては"),
        (Some("書い"), "ては", "ては"),
        (Some("食べ"), "たが", "たが"),
        (Some("東京"), "へは", "へは"),
    ];

    let mut mismatches = Vec::new();
    for &(ctx, reading_str, expected) in cases {
        let r = soh_core::Reading::untyped(reading_str);
        let p0 = engine.plan(&r, 0..r.len());
        let p0_shown: String = p0.segments.iter().map(|s| s.shown.as_str()).collect();
        let plan = engine.plan_with_context_and_lm(&r, 0..r.len(), ctx, Some(lm.as_ref()));
        let shown: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
        if shown != expected {
            let mut detail = String::new();
            if let Some(insp) = engine.inspect_lm_shortlist(&r, 0..r.len(), ctx) {
                let s_refs: Vec<&str> = insp
                    .candidates
                    .iter()
                    .map(|c| c.scoring_surface.as_str())
                    .collect();
                let lm_ctx =
                    (!insp.lm_left_context.is_empty()).then_some(insp.lm_left_context.as_str());
                let sc = lm
                    .score_candidates_with_reading(lm_ctx, &insp.scoring_reading, &s_refs, 0)
                    .unwrap_or_default();
                for (ci, c) in insp.candidates.iter().enumerate() {
                    let ls = sc.get(ci).copied().unwrap_or(0.0) as f64;
                    let adj = ls + c.prior_offset;
                    let net = c.effective_base_cost - (adj * insp.alpha).round() as i64;
                    detail.push_str(&format!(
                            "\n      [{ci}] {:?} raw={} eff={} prior={:+.2} lm={:+.2} net={} clamp={} edit={:?}",
                            c.surface, c.raw_base_cost, c.effective_base_cost, c.prior_offset, ls, net, c.splits_kana_heteronym, c.single_span_edit
                        ));
                }
            }
            mismatches.push(format!(
                    "  ctx={ctx:?} reading={reading_str}: P0={p0_shown:?} LM={shown:?} != expected={expected:?}{detail}"
                ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "conversion mismatches ({}/{}):\n{}",
        mismatches.len(),
        cases.len(),
        mismatches.join("\n")
    );

    // Static P_0 parity (`lm == None`) for honorific/degree prefixes before adjectives.
    for (r_str, expected_p0) in [
        ("おうつくしい", "お美しい"),
        ("おやさしい", "お優しい"),
        ("ちょううれしい", "超嬉しい"),
        ("ちょうおもしろい", "超面白い"),
    ] {
        let r = soh_core::Reading::untyped(r_str);
        let p0 = engine.plan(&r, 0..r.len());
        let p0_shown: String = p0.segments.iter().map(|s| s.shown.as_str()).collect();
        assert_eq!(
            p0_shown, expected_p0,
            "P_0 prefix-adjective parity broken for {r_str:?}"
        );
    }

    // Systemic first-choice check: standalone `し*`, `ぺや`, and unquantified `じかんきょう*`
    // never hijack to secondary/bound `歯*`, `部屋`, or `時間強*`.
    for (r_str, forbidden_prefix) in [
        ("し", "歯"),
        ("しが", "歯"),
        ("しも", "歯"),
        ("ずが", "頭"),
        ("つむりが", "頭"),
        ("つぶりが", "頭"),
        ("しゃが", "車"),
        ("しゃが", "者"),
        ("しゃと", "者"),
        ("へきが", "壁が"),
        ("じょが", "女"),
        ("じょは", "女"),
        ("にんが", "人"),
        ("にんに", "人"),
        ("にんと", "人"),
        ("じゅう", "中"),
        ("じゅうの", "中"),
        ("じゅうで", "中"),
        ("じゅうも", "中"),
        ("じゅうです", "中"),
        ("そくが", "足"),
        ("しんが", "心"),
        ("らんが", "卵"),
        ("がいが", "外"),
        ("じょうが", "場"),
        ("こうが", "光"),
        ("こうが", "口"),
        ("こうが", "後"),
        ("ぺや", "部屋"),
        ("じかんきょうたした", "時間強"),
        ("だい1きょうたした", "第1強"),
        ("だいにきょう", "第二強"),
        ("だいさんきょう", "第三強"),
        ("だいよんきょう", "第四強"),
        ("だいご", "第五"),
        ("だいきゅう", "第九"),
        ("ふたりきょうたした", "二人協"),
    ] {
        let r = soh_core::Reading::untyped(r_str);
        let plan = engine.plan_with_context_and_lm(&r, 0..r.len(), None, Some(lm.as_ref()));
        let shown: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
        assert!(
            !shown.starts_with(forbidden_prefix),
            "reading={r_str} unexpectedly selected bound/secondary {forbidden_prefix:?}: {shown:?}"
        );
    }

    // Candidate reachability (zero word banning) & [stem + particle] recall behind `絵画`.
    let r_kaiga = soh_core::Reading::untyped("かいが");
    let plan_kaiga = engine.plan(&r_kaiga, 0..r_kaiga.len());
    let seg_kaiga = engine
        .list(&r_kaiga, &plan_kaiga, 0)
        .expect("kaiga segment");
    assert!(
        seg_kaiga.candidates.iter().any(|c| c.surface == "解が"),
        "解が must remain reachable behind single-word 絵画 in かいが candidates"
    );
    for (r_str, seg_i, must_have) in [
        ("ずも", 0usize, "頭も"),
        ("ずが", 0usize, "頭が"),
        ("ずがたかい", 0usize, "頭が"),
        ("しゃが", 0usize, "車が"),
        ("しゃが", 0usize, "者が"),
        ("へきが", 0usize, "癖が"),
        ("きょうたした", 0usize, "強"),
        ("このいとでした", 1usize, "糸でした"),
    ] {
        let r = soh_core::Reading::untyped(r_str);
        let plan = engine.plan_with_context_and_lm(&r, 0..r.len(), None, Some(lm.as_ref()));
        let seg = engine.list(&r, &plan, seg_i).expect("segment list");
        assert!(
            seg.candidates.iter().any(|c| c.surface == must_have),
            "{must_have:?} must remain reachable in segment {seg_i} of {r_str:?}"
        );
    }

    // 2-segment M4 PersonalLearner pair generalization across case particles without unigram pollution.
    let learner = std::sync::Arc::new(soh_core::PersonalLearner::new());
    // Record both with an attached particle ("この" + "かいが" -> "解が") and bare stem ("次の" + "かい" -> "解").
    learner
        .record_explicit_choice(Some("この"), "かいが", "解が")
        .expect("record M4 pair with particle");
    learner
        .record_explicit_choice(Some("次の"), "かい", "解")
        .expect("record M4 bare-stem pair");
    learner
        .record_explicit_choice(Some("この"), "まち", "街")
        .expect("record M4 bare-stem pair for machi");
    assert_eq!(learner.stats().expect("stats").unigram_count, 0);

    let convert_via_session = |romaji: &str| -> String {
        let mut session = soh_core::Session::new(engine.clone());
        session.set_learner(Some(learner.clone()));
        session.set_lm(Some(lm.clone()));
        session.set_features(
            soh_core::SessionFeatures::PERSONAL_LEARNING | soh_core::SessionFeatures::LM_RERANK,
        );
        for ch in romaji.chars() {
            session.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
        }
        session
            .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
            .preedit
            .to_string()
    };

    for (romaji, expected) in [
        ("konokai", "この解"),
        ("konokaiga", "この解が"),
        ("konokaiha", "この解は"),
        ("konokaiwo", "この解を"),
        ("konokaino", "この解の"),
        ("konokaini", "この解に"),
        ("konokaidesu", "この解です"),
        ("konokaida", "この解だ"),
        ("konokaidatta", "この解だった"),
        ("konokaikaramo", "この解からも"),
        ("konokaideha", "この解では"),
        ("tsuginokaiga", "次の解が"),
        ("tsuginokaiwo", "次の解を"),
        ("tsuginokaino", "次の解の"),
        // Non-leakage across unrelated multi-mora nouns + particles & unrelated sentences:
        ("konokaikamotanosimi", "この開花も楽しみ"),
        ("konokaikawomatsu", "この開花を待つ"),
        ("konokaigawomita", "この絵画を見た"),
        ("konokaihaniiru", "この会派にいる"),
        ("konomachidaniikitai", "この町田に行きたい"),
        ("kaiga", "絵画"),
        ("bijutsukandekaigawomita", "美術館で絵画を見た"),
    ] {
        let got = convert_via_session(romaji);
        assert_eq!(
            got, expected,
            "M4 pair particle generalization mismatch for romaji={romaji:?}"
        );
    }

    // Multi-commit `Session` SEQ (`WORK_CONTEXT | LM_RERANK`) & unhosted `ぺや`.
    for ctx_peya in [
        None,
        Some("東京"),
        Some("東京に"),
        Some("昨日は友達と"),
        Some("東京。"),
        Some("統一"),
        Some("同一"),
        Some("唯一"),
        Some("万一"),
        Some("第1"),
        Some("第3"),
        Some("第三"),
        Some("2"),
        Some("5"),
    ] {
        let r = soh_core::Reading::untyped("ぺや");
        let pl = engine.plan_with_context_and_lm(&r, 0..r.len(), ctx_peya, Some(lm.as_ref()));
        let shown: String = pl.segments.iter().map(|s| s.shown.as_str()).collect();
        assert!(
            matches!(shown.as_str(), "ペヤ" | "ぺや" | "ペや"),
            "ctx={ctx_peya:?} reading=\"ぺや\" hijacked to bound suffix: {shown:?}"
        );
    }
    let convert_seq = |seq: &[&str]| -> String {
        let mut session = soh_core::Session::new(engine.clone());
        session.set_lm(Some(lm.clone()));
        session.set_features(
            soh_core::SessionFeatures::WORK_CONTEXT | soh_core::SessionFeatures::LM_RERANK,
        );
        let mut last = String::new();
        for &romaji in seq {
            for ch in romaji.chars() {
                session.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
            }
            last = session
                .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
                .preedit
                .to_string();
            session.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Enter));
        }
        last
    };
    for (seq, expected) in [
        (&["toukyou", "pi"][..], "ぴ"),
        (&["toukyou", "piga"][..], "ぴが"),
        (&["me-ru", "piga"][..], "ぴが"),
        (&["toukyouni", "piga"][..], "ぴが"),
        (&["kakunin", "guchi"][..], "愚痴"),
        (&["me-ru", "guchi"][..], "愚痴"),
        (&["toukyou", "kemo"][..], "毛も"),
        (&["toukyouni", "kemo"][..], "毛も"),
        (&["touitsu", "piga"][..], "ぴが"),
        (&["douitsu", "piga"][..], "ぴが"),
        (&["dai1", "piga"][..], "ぴが"),
        (&["dai1", "wa"][..], "話"),
        (&["dai1", "waha"][..], "話は"),
        (&["daiichi", "wa"][..], "話"),
        (&["daiichi", "waha"][..], "話は"),
        (&["tokugawa", "ke"][..], "家"),
        (&["tokugawa", "keha"][..], "家は"),
        (&["1", "pon"][..], "本"),
        (&["6", "pon"][..], "本"),
        (&["8", "pon"][..], "本"),
        (&["6", "pun"][..], "分"),
        (&["3", "peya"][..], "部屋"),
        (&["6", "peya"][..], "部屋"),
        (&["8", "peya"][..], "部屋"),
        (&["10", "peya"][..], "部屋"),
        (&["me-ru", "kemo"][..], "毛も"),
        (&["de-ta", "kemo"][..], "毛も"),
        (&["fairu", "kemo"][..], "毛も"),
        (&["me-ru", "emo"][..], "絵も"),
        (&["me-ru", "miha"][..], "身は"),
        (&["me-ru", "memo"][..], "メモ"),
        (&["me-ru", "kea"][..], "ケア"),
        (&["me-ru", "pea"][..], "ペア"),
        (&["tabe", "teha"][..], "ては"),
        (&["mi", "teha"][..], "ては"),
        (&["toukyou", "heha"][..], "へは"),
        (&["dai1", "kyoutashita"][..], "今日足した"),
    ] {
        assert_eq!(
            convert_seq(seq),
            expected,
            "multi-commit SEQ {seq:?} mismatch"
        );
    }
    for seq in [
        &["toukyou", "peya"][..],
        &["toukyouni", "peya"][..],
        &["dai1", "peya"][..],
        &["dai3", "peya"][..],
        &["2", "peya"][..],
    ] {
        let got = convert_seq(seq);
        assert_ne!(got, "部屋", "multi-commit SEQ {seq:?} hijacked to 部屋");
    }

    // All 14 `*解` entries in `supplement.tsv` standalone & across particles/copulas/adnominals.
    for &(r_base, s_base) in &[
        ("かんぜんかい", "完全解"),
        ("きんじかい", "近似解"),
        ("いっぱんかい", "一般解"),
        ("げんみつかい", "厳密解"),
        ("とくしゅかい", "特殊解"),
        ("とくいかい", "特異解"),
        ("すうちかい", "数値解"),
        ("かいせきかい", "解析解"),
        ("たいいきかい", "大域解"),
        ("じめいかい", "自明解"),
        ("ゆいいつかい", "唯一解"),
        ("しょきかい", "初期解"),
        ("じっこうかのうかい", "実行可能解"),
        ("きほんかい", "基本解"),
        ("いっぱんかいけい", "一般会計"),
        ("いっぱんかいいん", "一般会員"),
        ("しょきかいいん", "初期会員"),
    ] {
        for &(pre_r, pre_s, suf) in &[
            ("", "", ""),
            ("", "", "が"),
            ("", "", "は"),
            ("", "", "を"),
            ("", "", "の"),
            ("", "", "に"),
            ("", "", "です"),
            ("", "", "でした"),
            ("", "", "だった"),
            ("", "", "では"),
            ("", "", "でも"),
            ("", "", "として"),
            ("この", "この", "が"),
        ] {
            let full_r = format!("{pre_r}{r_base}{suf}");
            let exp_s = format!("{pre_s}{s_base}{suf}");
            let r = soh_core::Reading::untyped(&full_r);
            let pl = engine.plan_with_context_and_lm(&r, 0..r.len(), None, Some(lm.as_ref()));
            let got: String = pl.segments.iter().map(|s| s.shown.as_str()).collect();
            assert_eq!(got, exp_s, "*解 frame mismatch on {full_r:?}");
        }
    }

    // 2-segment M4 okurigana base entries never mutilate okurigana or fabricate OOV stems.
    let convert_p0_with_learner = |romaji: &str| -> String {
        let mut session = soh_core::Session::new(engine.clone());
        session.set_learner(Some(learner.clone()));
        session.set_features(soh_core::SessionFeatures::PERSONAL_LEARNING);
        for ch in romaji.chars() {
            session.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
        }
        session
            .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
            .preedit
            .to_string()
    };
    let convert_lm_without_learner = |romaji: &str| -> String {
        let mut session = soh_core::Session::new(engine.clone());
        session.set_lm(Some(lm.clone()));
        session.set_features(soh_core::SessionFeatures::LM_RERANK);
        for ch in romaji.chars() {
            session.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
        }
        session
            .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
            .preedit
            .to_string()
    };
    for (r_base, s_base) in [
        ("はなやか", "華やか"),
        ("すみやか", "速やか"),
        ("たしか", "確か"),
        ("しずか", "静か"),
        ("めもと", "目もと"),
        ("とてもしずか", "とても静か"),
        ("あきらか", "明か"),
        ("はるか", "遙か"),
        ("ふたしか", "不慥か"),
    ] {
        learner
            .record_explicit_choice(Some("この"), r_base, s_base)
            .expect("record 2nd-seg okurigana base word");
    }
    assert_eq!(convert_p0_with_learner("konohanayani"), "この花屋に");
    assert_eq!(convert_p0_with_learner("konomemowo"), "このメモを");
    assert_eq!(convert_via_session("konohanayani"), "この花屋に");
    assert_eq!(convert_via_session("konomemowo"), "このメモを");
    for (romaji, forbidden) in [
        ("konohanaya", "この華や"),
        ("konosumiyani", "この速やに"),
        ("konotashiha", "この確は"),
        ("konoshizuwo", "この静を"),
        ("konomemowo", "この目もを"),
        ("konoakirani", "この明に"),
        ("konoharuha", "この遙は"),
        ("konofutashiha", "この不慥は"),
    ] {
        let got = convert_via_session(romaji);
        assert_ne!(
            got, forbidden,
            "okurigana mutilation leaked into {romaji:?}"
        );
        assert_eq!(
            got,
            convert_lm_without_learner(romaji),
            "inert okurigana pair perturbed LM output on {romaji:?}"
        );
    }

    // Zero-shot collocation + Soh-LM disambiguation for rescued A-unit compounds & operational antonyms.
    let convert_lm_with_ctx = |left_ctx: Option<&str>, romaji: &str| -> String {
        let mut session = soh_core::Session::new(engine.clone());
        session.set_lm(Some(lm.clone()));
        session.set_features(
            soh_core::SessionFeatures::WORK_CONTEXT | soh_core::SessionFeatures::LM_RERANK,
        );
        if let Some(ctx) = left_ctx {
            session.set_context(1, ctx);
        }
        for ch in romaji.chars() {
            session.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
        }
        session
            .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
            .preedit
            .to_string()
    };
    assert_eq!(
        convert_lm_with_ctx(Some("フランクフルトリージョン"), "zoudai"),
        "増台"
    );
    assert_eq!(convert_seq(&["furankufurutori-jon", "zoudai"]), "増台");
    for (romaji, expected) in [
        ("furankufurutori-jonzoudai", "フランクフルトリージョン増台"),
        ("sa-ba-wozoudaisuru", "サーバーを増台する"),
        ("no-dowogendaisuru", "ノードを減台する"),
        ("byoushouwozoushousuru", "病床を増床する"),
        ("byoutouwogenshousuru", "病棟を減床する"),
        ("kanjanoyoutaigakyuuhenshita", "患者の容態が急変した"),
        ("kankeifushoutochouseisuru", "関係府省と調整する"),
        ("fukagazoudaishita", "負荷が増大した"),
        ("sa-ba-nofukagazoudaishita", "サーバーの負荷が増大した"),
        ("torafikkugazoudaisuru", "トラフィックが増大する"),
        ("gendaishakai", "現代社会"),
        ("jikodefushoushita", "事故で負傷した"),
        ("jinkougagenshoushita", "人口が減少した"),
    ] {
        assert_eq!(
            convert_lm_with_ctx(None, romaji),
            expected,
            "zero-shot LM conversion mismatch on {romaji:?}"
        );
    }

    // Continuous noisy-channel romaji `n`/`nn` omission recovery (Pattern A & B,
    // chained multi-site, candidate-list augmentation, literal protection, and M3/M4 hygiene).
    let inspect_session_conversion =
        |left_ctx: Option<&str>, use_lm: bool, romaji: &str| -> (String, Vec<String>) {
            let mut session = soh_core::Session::new(engine.clone());
            if use_lm {
                session.set_lm(Some(lm.clone()));
                session.set_features(
                    soh_core::SessionFeatures::WORK_CONTEXT | soh_core::SessionFeatures::LM_RERANK,
                );
            }
            if let Some(ctx) = left_ctx {
                session.set_context(1, ctx);
            }
            for ch in romaji.chars() {
                session.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
            }
            let resp = session.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space));
            let preedit = resp.preedit.to_string();
            let count = session
                .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
                .candidate_count;
            let cands: Vec<String> = (0..count)
                .filter_map(|i| session.candidate(i as usize).map(|c| c.text.to_string()))
                .collect();
            (preedit, cands)
        };

    // 1. Rank-1 rescue across Pattern A (`nn -> n`), chained 2-site omissions, and Pattern B (`nnn -> nn`).
    let mut mismatches: Vec<String> = Vec::new();
    for (romaji, expected) in [
        ("unyou", "運用"),
        ("unei", "運営"),
        ("senyou", "専用"),
        ("hanyou", "汎用"),
        ("konya", "今夜"),
        ("hanei", "反映"),
        ("sa-ba-nounyou", "サーバーの運用"),
        ("unyouwokaishisuru", "運用を開始する"),
        ("shikenunyou", "試験運用"),
        ("honbanunyou", "本番運用"),
        ("anzenunyou", "安全運用"),
        ("ri-jonunyou", "リージョン運用"),
        ("kakuninonegaishimasu", "確認お願いします"),
        ("geninwoshiraberu", "原因を調べる"),
        ("taishounohaniwokimeru", "対象の範囲を決める"),
        ("zeningasankashita", "全員が参加した"),
        ("kinyuukikandehataraku", "金融機関で働く"),
        ("annai", "案内"),
        ("hannou", "反応"),
        ("kannai", "館内"),
        ("honnewohanasu", "本音を話す"),
        ("gamenni", "画面に"),
        ("kantanni", "簡単に"),
        ("fubenna", "不便な"),
        ("gomenne", "ごめんね"),
        ("shinnyuushain", "新入社員"),
        ("cgengonounyou", "c言語の運用"),
        ("pdfnoannai", "pdfの案内"),
    ] {
        let (got, _) = inspect_session_conversion(None, true, romaji);
        if got != expected {
            mismatches.push(format!("rank1 {romaji}: got={got:?} expected={expected:?}"));
        }
    }
    // Dictionary-only fallback (`use_lm = false`) also rescues shredded OOV omissions (`unyou`, `annai`, `shikenunyou`).
    for (romaji, expected) in [
        ("unyou", "運用"),
        ("senyou", "専用"),
        ("annai", "案内"),
        ("shikenunyou", "試験運用"),
    ] {
        let (got, cands) = inspect_session_conversion(None, false, romaji);
        if got != expected || cands.len() < 2 {
            mismatches.push(format!("no_lm {romaji}: got={got:?} cands={cands:?}"));
        }
    }
    if inspect_session_conversion(Some("フランクフルトリージョン"), true, "unyou").0 != "運用"
    {
        mismatches.push("ctx+unyou failed".to_owned());
    }

    // 2. Literal protection + candidate-list rescue on established valid Japanese words.
    for (romaji, expected_rank1, expected_in_menu) in [
        ("kinyuu", "記入", "金融"),
        ("kanyuu", "加入", "勧誘"),
        ("zenin", "是認", "全員"),
        ("shinnyuu", "親友", "侵入"),
        ("kinnen", "禁煙", "近年"),
        ("konnyaku", "婚約", "こんにゃく"),
        ("tani", "他に", "単位"),
        ("honne", "本絵", "本音"),
    ] {
        let (got, cands) = inspect_session_conversion(None, true, romaji);
        if got != expected_rank1 {
            mismatches.push(format!(
                "protect1 {romaji}: got={got:?} expected={expected_rank1:?}"
            ));
        }
        if !cands.iter().any(|c| c == expected_in_menu) {
            mismatches.push(format!(
                "menu {romaji}: missing {expected_in_menu:?} in {cands:?}"
            ));
        }
    }
    {
        let mut comp = soh_core::composer::Composer::new();
        for ch in "tani".chars() {
            comp.insert(ch, engine.romaji());
        }
        let r_tani = comp.reading();
        let seg_tani = engine.convert_as_one(&r_tani, 0..r_tani.len());
        if !seg_tani.candidates.iter().any(|c| c.surface == "谷")
            || !seg_tani.candidates.iter().any(|c| c.surface == "単位")
        {
            mismatches.push(format!("convert_as_one tani: {:?}", seg_tani.candidates));
        }
    }
    for (romaji, expected) in [
        ("kinouhaamedatta", "昨日は雨だった"),
        ("shoruinikinyuusuru", "書類に記入する"),
        ("fukaitaniwowataru", "深い谷を渡る"),
        ("genjouwozeninsuru", "現状を是認する"),
        ("shinnyuutoasobu", "親友と遊ぶ"),
        ("kinnennnokeikou", "禁煙の傾向"),
        ("konnyakuwohappyousuru", "婚約を発表する"),
        ("kinenshashinwotoru", "記念写真を撮る"),
        ("onajinaiyoukakuninsuru", "同じ内容確認する"),
        ("kanarazukakuninshimasu", "必ず確認します"),
        ("konokinousukidesu", "この機能好きです"),
        ("henyo", "へにょ"),
    ] {
        let (got, _) = inspect_session_conversion(None, true, romaji);
        if got != expected {
            mismatches.push(format!(
                "protect_sent {romaji}: got={got:?} expected={expected:?}"
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "romaji n/nn omission mismatches:\n{}",
        mismatches.join("\n")
    );
    // Untyped / reconverted reading `"うにょう"` must never trigger keystroke `n`-omission rescue.
    let untyped_unyou = soh_core::Reading::untyped("うにょう");
    let untyped_segs =
        engine.convert_with_lm(&untyped_unyou, 0..untyped_unyou.len(), Some(lm.as_ref()));
    let untyped_surf: String = untyped_segs
        .iter()
        .filter_map(|s| s.candidates.first().map(|c| c.surface.as_str()))
        .collect();
    assert_ne!(
        untyped_surf, "運用",
        "Reading::untyped must not trigger keystroke n-omission"
    );

    // 3. M3/M4 learning hygiene: explicitly selecting an `n`-omission candidate (`金融` on `kinyuu`
    //    or `運用` on `unyou`) must NEVER pollute M3 adaptation or M4 personal learning.
    let hygiene_learner = std::sync::Arc::new(soh_core::PersonalLearner::new());
    let mut h_sess = soh_core::Session::new(engine.clone());
    h_sess.set_lm(Some(lm.clone()));
    h_sess.set_learner(Some(hygiene_learner.clone()));
    h_sess.set_features(soh_core::SessionFeatures::ALL);
    for ch in "kinyuu".chars() {
        h_sess.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
    }
    h_sess.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space));
    let open_resp = h_sess.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space));
    let list_id = open_resp.candidate_list_id;
    let kinyuu_id = (0..open_resp.candidate_count)
        .filter_map(|i| h_sess.candidate(i as usize))
        .find(|c| c.text == "金融")
        .expect("金融 in kinyuu list")
        .id;
    let commit_resp = h_sess
        .choose_candidate(list_id, kinyuu_id)
        .expect("choose 金融");
    assert_eq!(commit_resp.commit, "金融");
    assert_eq!(
        hygiene_learner.stats().unwrap().unigram_count,
        0,
        "selecting typo-recovered 金融 on kinyuu must not record M4 entry"
    );
    // Next clean typing of `kinyuu` in the same session still yields `記入` (M3 also unpolluted).
    for ch in "kinyuu".chars() {
        h_sess.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
    }
    assert_eq!(
        h_sess
            .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
            .preedit,
        "記入"
    );
    h_sess.cancel();

    // 4. B2 check: 0-entry raw hiragana `#2` (`みんあ` on `minna` over `Dictionary::builtin()`)
    //    must carry `CandidateSource::KanaFallback` (`is_script_form() == true`) and never pollute M3/M4.
    {
        let builtin_engine = std::sync::Arc::new(soh_core::Engine::new());
        let mut b_sess = soh_core::Session::new(builtin_engine);
        b_sess.set_learner(Some(hygiene_learner.clone()));
        b_sess.set_features(soh_core::SessionFeatures::ALL);
        for ch in "minna".chars() {
            b_sess.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
        }
        assert_eq!(
            b_sess
                .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
                .preedit,
            "みんな"
        );
        let minna_list_id = b_sess
            .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
            .candidate_list_id;
        let (minna_fb_id, minna_fb_text, minna_fb_src) = {
            let fb = b_sess.candidate(1).expect("#2 raw fallback on minna");
            (fb.id, fb.text.to_string(), fb.source)
        };
        assert_eq!(minna_fb_text, "みんあ");
        assert_eq!(minna_fb_src, soh_core::CandidateSource::KanaFallback);
        b_sess
            .choose_candidate(minna_list_id, minna_fb_id)
            .expect("choose #2 みんあ");
        assert_eq!(hygiene_learner.stats().unwrap().unigram_count, 0);
        for ch in "minna".chars() {
            b_sess.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
        }
        assert_eq!(
            b_sess
                .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
                .preedit,
            "みんな"
        );
    }

    // 5. B1 check: explicitly selecting a dictionary-backed `#2` raw restore candidate
    //    (e.g. `#2 あん愛` on `annai`) MUST record M3/M4 and win `#1` on subsequent
    //    conversions (both M3 in-session and M4 fresh session).
    for ch in "annai".chars() {
        h_sess.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
    }
    h_sess.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space));
    let annai_list_id = h_sess
        .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
        .candidate_list_id;
    let (annai_fb_id, annai_fb_text, annai_fb_src) = {
        let fb = h_sess.candidate(1).expect("#2 raw fallback on annai");
        (fb.id, fb.text.to_string(), fb.source)
    };
    assert_eq!(annai_fb_text, "あん愛");
    assert_eq!(annai_fb_src, soh_core::CandidateSource::Composed);
    h_sess
        .choose_candidate(annai_list_id, annai_fb_id)
        .expect("choose #2 あん愛");
    assert_eq!(hygiene_learner.stats().unwrap().unigram_count, 1);
    for ch in "annai".chars() {
        h_sess.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
    }
    assert_eq!(
        h_sess
            .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
            .preedit,
        "あん愛",
        "M3 adaptation on #2 raw restore must win #1 over n-omission"
    );
    h_sess.cancel();

    let mut m4_only = soh_core::Session::new(engine.clone());
    m4_only.set_lm(Some(lm.clone()));
    m4_only.set_learner(Some(hygiene_learner.clone()));
    m4_only.set_features(
        soh_core::SessionFeatures::PERSONAL_LEARNING | soh_core::SessionFeatures::LM_RERANK,
    );
    for ch in "annai".chars() {
        m4_only.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
    }
    assert_eq!(
        m4_only
            .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
            .preedit,
        "あん愛",
        "M4 personal learner on #2 raw restore must win #1 in fresh session"
    );
}

#[test]
fn real_soh_lm_v5_prenominal_kyou_and_teaching_suffix_guards() {
    let dict_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
    let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        return;
    }
    let dict = soh_core::Dictionary::from_image(soh_core::Image::new(
        std::fs::read(&dict_path).expect("read system.sohdict"),
    ))
    .expect("open system.sohdict");
    let engine = soh_core::Engine::with_dictionary(dict);
    let lm = std::sync::Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
    let glm = GenerousLm(lm);

    let convert = |reading_str: &str| -> String {
        let reading = soh_core::Reading::untyped(reading_str);
        let plan = engine.plan_with_lm(&reading, 0..reading.len(), Some(&glm));
        plan.segments.iter().map(|s| s.shown.as_str()).collect()
    };

    for (reading, expected) in [
        ("このきょう", "この今日"),
        ("このきょうの", "この今日の"),
        ("そのきょう", "その今日"),
        ("あのきょう", "あの今日"),
        ("どのきょう", "どの今日"),
        ("こんなきょう", "こんな今日"),
        ("そんなきょう", "そんな今日"),
        ("どんなきょう", "どんな今日"),
        ("おなじきょう", "同じ今日"),
        ("とくべつなきょう", "特別な今日"),
        ("だいじなきょう", "大事な今日"),
        ("きのうのきょう", "昨日の今日"),
        ("このきょうかしょ", "この教科書"),
        ("このきょうしつ", "この教室"),
        ("このきょういく", "この教育"),
        ("このきょうだい", "この兄弟"),
        ("このおしえ", "この教え"),
        ("きりすときょう", "キリスト教"),
        ("ぶっきょう", "仏教"),
        ("いすらむきょう", "イスラム教"),
        ("かとりっくきょう", "カトリック教"),
        ("はんぶんきょう", "半分強"),
        ("1じかんきょう", "1時間強"),
        ("3わりきょう", "3割強"),
    ] {
        assert_eq!(convert(reading), expected, "reading={reading}");
    }

    // `教` remains selectable in single-word candidates for `きょう` (no word banning).
    let kyou_r = soh_core::Reading::untyped("きょう");
    let one = engine.convert_as_one(&kyou_r, 0..kyou_r.len());
    assert_eq!(one.candidates[0].surface, "今日");
    assert!(
        one.candidates.iter().any(|c| c.surface == "教"),
        "教 must remain selectable in きょう candidates"
    );
}
