//! Reproducible evaluation harness for `v0.2.2` noisy-channel isolated stray
//! romaji consonant recovery (counterfactual Latin-slot LM gate + QWERTY prior).
//!
//! Usage:
//!   cargo run --release -p soh-lm --example eval_stray_typo -- \
//!     --dict target/dict/system.sohdict \
//!     --lm target/lm/system.sohlm \
//!     [--out-json /tmp/stray-typo-eval.json]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use soh_core::composer::Composer;
use soh_core::{Dictionary, Engine, Image, Reading, SentenceReranker};
use soh_lm::SohLm;

struct BudgetOverrideLm {
    inner: SohLm,
    budget_ms: u32,
}

impl SentenceReranker for BudgetOverrideLm {
    fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
        self.inner
            .score_candidates_relative(surfaces, self.budget_ms)
    }

    fn score_candidates_with_context(
        &self,
        left_context: &str,
        surfaces: &[&str],
        _budget_ms: u32,
    ) -> Option<Vec<f32>> {
        self.inner
            .score_candidates_with_context(left_context, surfaces, self.budget_ms)
    }

    fn score_candidates_with_reading(
        &self,
        left_context: Option<&str>,
        reading: &str,
        surfaces: &[&str],
        _budget_ms: u32,
    ) -> Option<Vec<f32>> {
        self.inner
            .score_candidates_with_reading(left_context, reading, surfaces, self.budget_ms)
    }

    fn begin_conversion_scope(&self) {
        self.inner.begin_conversion_scope();
    }

    fn end_conversion_scope(&self) {
        self.inner.end_conversion_scope();
    }

    fn conversion_deadline_override_ms(&self) -> Option<u32> {
        Some(self.budget_ms.saturating_mul(3))
    }

    fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
        SentenceReranker::bos_dummy_prefix_content_chars(&self.inner, surface)
    }

    fn label(&self) -> &str {
        self.inner.label()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Category {
    IntraWordTypo,
    BoundaryTypo,
    VcTranspositionTypo,
    ProtectedLeading,
    ProtectedMidSentence,
    ProtectedVowelSlot,
    MixedAndImmunity,
}

impl Category {
    fn as_str(self) -> &'static str {
        match self {
            Category::IntraWordTypo => "intra_word_typo",
            Category::BoundaryTypo => "boundary_typo",
            Category::VcTranspositionTypo => "vc_transposition_typo",
            Category::ProtectedLeading => "protected_leading",
            Category::ProtectedMidSentence => "protected_mid_sentence",
            Category::ProtectedVowelSlot => "protected_vowel_slot",
            Category::MixedAndImmunity => "mixed_and_immunity",
        }
    }
}

struct Case {
    category: Category,
    keys: &'static str,
    expected: &'static str,
    /// When `Some(ch)`, verifies the output STILL preserves `ch` (no false deletion).
    must_preserve_char: Option<char>,
    /// When `true`, verifies candidate #2 of the absorbed segment restores the raw stray char.
    check_reversibility: bool,
    /// When `true`, builds `Reading::untyped` instead of typing via `Composer`.
    untyped: bool,
}

fn cases() -> Vec<Case> {
    vec![
        // 1. Intra-word typos (20 cases — accidental consonant splitting a word/conjugation)
        Case {
            category: Category::IntraWordTypo,
            keys: "kakuninshikmashita",
            expected: "確認しました",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "kakuninshidmashita",
            expected: "確認しました",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "onegairshimasu",
            expected: "お願いします",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "yoroshikuornegaishimasu",
            expected: "よろしくお願いします",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "arigatoufgozaimasu",
            expected: "ありがとうございます",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "moushiwaketgozaimasen",
            expected: "申し訳ございません",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "otsukaresamasdesu",
            expected: "お疲れ様です",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "kentoushikmasu",
            expected: "検討します",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "jissoushikmashita",
            expected: "実装しました",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "henkansakremashita",
            expected: "変換されました",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "setsumeishidmasu",
            expected: "説明します",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "renrakushikmasu",
            expected: "連絡します",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "kaihatsushirteimasu",
            expected: "開発しています",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "henkoushikmashita",
            expected: "変更しました",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "taioushirteimasu",
            expected: "対応しています",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "gokakuninwooknegaishimasu",
            expected: "ご確認をお願いします",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "kakuninshikta",
            expected: "確認した",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "yokattardesu",
            expected: "良かったです",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "daijouburdesu",
            expected: "大丈夫です",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::IntraWordTypo,
            keys: "chottokmatte",
            expected: "ちょっと待って",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        // 2. Clause-boundary QWERTY-adjacent typos (20 cases — d_min <= 1.35)
        Case {
            category: Category::BoundaryTypo,
            keys: "tatoebaskonoyouni",
            expected: "例えばこのように",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "tatoebaskore",
            expected: "例えばこれ",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "kyouhartenkigaii",
            expected: "今日は天気がいい",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "korekarajkakuninshimasu",
            expected: "これから確認します",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "mazuhaskakuninshimasu",
            expected: "まずは確認します",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "korehawbenridesu",
            expected: "これは便利です",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "korehasmondainaidesu",
            expected: "これは問題ないです",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "tsugihasdoushimasuka",
            expected: "次はどうしますか",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "sorededmondainaidesu",
            expected: "それで問題ないです",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "tokunijkankeinai",
            expected: "特に関係ない",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "imamoktsukatteimasu",
            expected: "今も使っています",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "kokodedmondaigademashita",
            expected: "ここで問題が出ました",
            must_preserve_char: None,
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "korederdaijoubudesu",
            expected: "これで大丈夫です",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "imajkaigichuudesu",
            expected: "今会議中です",
            must_preserve_char: None,
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "sakihodolrenrakushimashita",
            expected: "先ほど連絡しました",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "tsuginojkanousei",
            expected: "次の可能性",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "hayakujshite",
            expected: "早くして",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "hontouniksuge-",
            expected: "本当にすげー",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "tadasmatsudake",
            expected: "ただ待つだけ",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::BoundaryTypo,
            keys: "saranijkaihatsushimasu",
            expected: "さらに開発します",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        // 3. Protected leading 1-letter Latin tokens (8 cases — must preserve letter)
        Case {
            category: Category::ProtectedLeading,
            keys: "pchiga0.05miman",
            expected: "p値が0.05未満",
            must_preserve_char: Some('p'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedLeading,
            keys: "cgengodekaku",
            expected: "c言語で書く",
            must_preserve_char: Some('c'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedLeading,
            keys: "tkenteiwookonau",
            expected: "t検定を行う",
            must_preserve_char: Some('t'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedLeading,
            keys: "xjikunisotte",
            expected: "x軸に沿って",
            must_preserve_char: Some('x'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedLeading,
            keys: "yzahyouwomotomeru",
            expected: "y座標を求める",
            must_preserve_char: Some('y'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedLeading,
            keys: "fki-woosu",
            expected: "fキーを押す",
            must_preserve_char: Some('f'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedLeading,
            keys: "jki-woosu",
            expected: "jキーを押す",
            must_preserve_char: Some('j'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedLeading,
            keys: "hki-demodoru",
            expected: "hキーで戻る",
            must_preserve_char: Some('h'),
            check_reversibility: false,
            untyped: false,
        },
        // 4. Protected mid-sentence 1-letter Latin tokens (34 cases — including QWERTY-adjacent traps!)
        Case {
            category: Category::ProtectedMidSentence,
            keys: "konoxjikunisotte",
            expected: "このx軸に沿って",
            must_preserve_char: Some('x'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "konotkenteiwookonau",
            expected: "このt検定を行う",
            must_preserve_char: Some('t'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "konopchigachiisai",
            expected: "このp値が小さい",
            must_preserve_char: Some('p'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "konocgengonoshiyou",
            expected: "このc言語の仕様",
            must_preserve_char: Some('c'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "konomsaizuwoerabu",
            expected: "このmサイズを選ぶ",
            must_preserve_char: Some('m'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "konolsaizuwoerabu",
            expected: "このlサイズを選ぶ",
            must_preserve_char: Some('l'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "konojki-woosu",
            expected: "このjキーを押す",
            must_preserve_char: Some('j'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "konofki-woosu",
            expected: "このfキーを押す",
            must_preserve_char: Some('f'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "konohki-demodoru",
            expected: "このhキーで戻る",
            must_preserve_char: Some('h'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "nyuuryokuxwouketoru",
            expected: "入力xを受け取る",
            must_preserve_char: Some('x'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "hensuukwofuyasu",
            expected: "変数kを増やす",
            must_preserve_char: Some('k'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "hensuutwofuyasu",
            expected: "変数tを増やす",
            must_preserve_char: Some('t'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "hensuujwofuyasu",
            expected: "変数jを増やす",
            must_preserve_char: Some('j'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "hensuuhwofuyasu",
            expected: "変数hを増やす",
            must_preserve_char: Some('h'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "daikbanmenoyouso",
            expected: "大k番目の要素",
            must_preserve_char: Some('k'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "taipubnoseihin",
            expected: "タイプbの製品",
            must_preserve_char: Some('b'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "kurasucnosekkei",
            expected: "クラスcの設計",
            must_preserve_char: Some('c'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "reberubnomondai",
            expected: "レベルbの問題",
            must_preserve_char: Some('b'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "gyouretsumnoseki",
            expected: "行列mの席",
            must_preserve_char: Some('m'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "bekutoruvnonagasa",
            expected: "ベクトルvの長さ",
            must_preserve_char: Some('v'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "shuugousnoyouso",
            expected: "集合sの要素",
            must_preserve_char: Some('s'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "kansuugnobibun",
            expected: "関数gの微分",
            must_preserve_char: Some('g'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "choutenvkara",
            expected: "頂点vから",
            must_preserve_char: Some('v'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "chi-mubnoshouri",
            expected: "チームbの勝利",
            must_preserve_char: Some('b'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "puransnoryoukin",
            expected: "プランsの料金",
            must_preserve_char: Some('s'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "saizumnofuku",
            expected: "サイズmの服",
            must_preserve_char: Some('m'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "ki-jwoosu",
            expected: "キーjを押す",
            must_preserve_char: Some('j'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "botanfwoosu",
            expected: "ボタンfを押す",
            must_preserve_char: Some('f'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "komandoqdeshuuryou",
            expected: "コマンドqで終了",
            must_preserve_char: Some('q'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "opushonvwotsukeru",
            expected: "オプションvをつける",
            must_preserve_char: Some('v'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "furagudwoyuukounisuru",
            expected: "フラグdを有効にする",
            must_preserve_char: Some('d'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "ko-subwoerabu",
            expected: "コースbを選ぶ",
            must_preserve_char: Some('b'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "pasumwohiraku",
            expected: "パスmを開く",
            must_preserve_char: Some('m'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedMidSentence,
            keys: "do-rukno",
            expected: "ドールkの",
            must_preserve_char: Some('k'),
            check_reversibility: false,
            untyped: false,
        },
        // 5. Mixed 2-stray & provenance immunity (5 cases)
        Case {
            category: Category::MixedAndImmunity,
            keys: "konolsaizuwokakuninshikmashita",
            expected: "このlサイズを確認しました",
            must_preserve_char: Some('l'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::MixedAndImmunity,
            keys: "tatoebaskonoyounikakuninshikmashita",
            expected: "例えばこのように確認しました",
            must_preserve_char: None,
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::MixedAndImmunity,
            keys: "tatoebaSkonoyouni",
            expected: "例えばSkonoyouni",
            must_preserve_char: Some('S'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::MixedAndImmunity,
            keys: "korehapdfwohiraku",
            expected: "これはpdfを開く",
            must_preserve_char: Some('p'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::MixedAndImmunity,
            keys: "たとえばsこのように",
            expected: "例えばsこのように",
            must_preserve_char: Some('s'),
            check_reversibility: false,
            untyped: true,
        },
        // 6. Vowel-Consonant (V-C) Transposition Typos (20 cases: mid-clause, pre-punct, clause-final)
        Case {
            category: Category::VcTranspositionTypo,
            keys: "kochirasaikaikanouninatteimasuak?",
            expected: "こちら再開可能になっていますか？",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "kochirasaikaikanouninatteimasuak",
            expected: "こちら再開可能になっていますか",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "sounandesuak?",
            expected: "そうなんですか？",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "daijoubudesuak?",
            expected: "大丈夫ですか？",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "mondainaideshouak?",
            expected: "問題ないでしょうか？",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "kakuninshimasuak?",
            expected: "確認しますか？",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "kakuninshiat",
            expected: "確認した",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "kakuninshimashiat.",
            expected: "確認しました。",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "onegaishietkudasai",
            expected: "お願いしてください",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "arigatouogzaimasu",
            expected: "ありがとうございます",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "yoroshikuonegaiismasu",
            expected: "よろしくお願いします",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "korekaarhajimemasu",
            expected: "これから始めます",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "hontoudesuak!",
            expected: "本当ですか！",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "douomoimasuak?",
            expected: "どう思いますか？",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "susumeteikimasuak?",
            expected: "進めていきますか？",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "owarimashiat!",
            expected: "終わりました！",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "henkoushietmashita",
            expected: "変更してました",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "jissousuurhitsuyougaaru",
            expected: "実装する必要がある",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "sounanodedaijoubuedsu.",
            expected: "そうなので大丈夫です。",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        Case {
            category: Category::VcTranspositionTypo,
            keys: "ikagadeshouak?",
            expected: "如何でしょうか？",
            must_preserve_char: None,
            check_reversibility: true,
            untyped: false,
        },
        // 7. Adversarial vowel-ending protected Latin slots (10 cases — MUST preserve Latin char)
        Case {
            category: Category::ProtectedVowelSlot,
            keys: "shiryoukwomiru",
            expected: "資料kを見る",
            must_preserve_char: Some('k'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedVowelSlot,
            keys: "shiryouk",
            expected: "資料k",
            must_preserve_char: Some('k'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedVowelSlot,
            keys: "hensuuk",
            expected: "変数k",
            must_preserve_char: Some('k'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedVowelSlot,
            keys: "kansuufwoteigisuru",
            expected: "関数fを定義する",
            must_preserve_char: Some('f'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedVowelSlot,
            keys: "mondaijwotoku",
            expected: "問題jを解く",
            must_preserve_char: Some('j'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedVowelSlot,
            keys: "keisuukwomotomeru",
            expected: "係数kを求める",
            must_preserve_char: Some('k'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedVowelSlot,
            keys: "meidaipwoshimesu",
            expected: "命題pを示す",
            must_preserve_char: Some('p'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedVowelSlot,
            keys: "eigabwomiru",
            expected: "映画bを見る",
            must_preserve_char: Some('b'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedVowelSlot,
            keys: "hyoukaswoeru",
            expected: "評価sを得る",
            must_preserve_char: Some('s'),
            check_reversibility: false,
            untyped: false,
        },
        Case {
            category: Category::ProtectedVowelSlot,
            keys: "bunruicniwakeru",
            expected: "分類cに分ける",
            must_preserve_char: Some('c'),
            check_reversibility: false,
            untyped: false,
        },
    ]
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn main() {
    let mut dict_path = PathBuf::from("target/dict/system.sohdict");
    let mut lm_path = PathBuf::from("target/lm/system.sohlm");
    let mut out_json: Option<PathBuf> = None;
    let mut budget_ms: Option<u32> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dict" => dict_path = PathBuf::from(args.next().expect("--dict value")),
            "--lm" => lm_path = PathBuf::from(args.next().expect("--lm value")),
            "--out-json" => out_json = Some(PathBuf::from(args.next().expect("--out-json value"))),
            "--budget-ms" => {
                budget_ms = Some(
                    args.next()
                        .expect("--budget-ms value")
                        .parse::<u32>()
                        .expect("valid u32 --budget-ms"),
                );
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let dict = Dictionary::from_image(Image::new(
        fs::read(&dict_path).expect("read system.sohdict"),
    ))
    .expect("open system.sohdict");
    let engine = Engine::with_dictionary(dict);
    let raw_lm = SohLm::open(&lm_path).expect("open system.sohlm");
    let lm_box: Box<dyn SentenceReranker> = match budget_ms {
        Some(ms) => Box::new(BudgetOverrideLm {
            inner: raw_lm,
            budget_ms: ms,
        }),
        None => Box::new(raw_lm),
    };
    let lm: &dyn SentenceReranker = &*lm_box;

    let all = cases();
    // Warm up allocator / caches.
    {
        let warm = Reading::untyped("たとえばこのように");
        let _ = engine.plan_with_lm(&warm, 0..warm.len(), Some(lm));
    }

    let mut intra_ok = 0usize;
    let mut intra_n = 0usize;
    let mut bound_ok = 0usize;
    let mut bound_n = 0usize;
    let mut vctrans_ok = 0usize;
    let mut vctrans_n = 0usize;
    let mut prot0_ok = 0usize;
    let mut prot0_n = 0usize;
    let mut protm_ok = 0usize;
    let mut protm_n = 0usize;
    let mut protvc_ok = 0usize;
    let mut protvc_n = 0usize;
    let mut mixed_ok = 0usize;
    let mut mixed_n = 0usize;
    let mut rev_ok = 0usize;
    let mut rev_n = 0usize;
    let mut latencies_ms: Vec<f64> = Vec::with_capacity(all.len());
    let mut rows_json: Vec<String> = Vec::with_capacity(all.len());

    for case in &all {
        let reading = if case.untyped {
            Reading::untyped(case.keys)
        } else {
            let mut c = Composer::new();
            for ch in case.keys.chars() {
                c.insert(ch, engine.romaji());
            }
            c.reading()
        };
        let t0 = Instant::now();
        let plan = engine.plan_with_lm(&reading, 0..reading.len(), Some(lm));
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        latencies_ms.push(ms);
        let got: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();

        let passed = match case.category {
            Category::IntraWordTypo => {
                intra_n += 1;
                let ok = got == case.expected;
                if ok {
                    intra_ok += 1;
                }
                ok
            }
            Category::BoundaryTypo => {
                bound_n += 1;
                let ok = got == case.expected;
                if ok {
                    bound_ok += 1;
                }
                ok
            }
            Category::VcTranspositionTypo => {
                vctrans_n += 1;
                let ok = got == case.expected;
                if ok {
                    vctrans_ok += 1;
                }
                ok
            }
            Category::ProtectedLeading => {
                prot0_n += 1;
                let ok = case.must_preserve_char.is_some_and(|ch| got.contains(ch));
                if ok {
                    prot0_ok += 1;
                }
                ok
            }
            Category::ProtectedMidSentence => {
                protm_n += 1;
                let ok = case.must_preserve_char.is_some_and(|ch| got.contains(ch));
                if ok {
                    protm_ok += 1;
                }
                ok
            }
            Category::ProtectedVowelSlot => {
                protvc_n += 1;
                let ok = case.must_preserve_char.is_some_and(|ch| got.contains(ch));
                if ok {
                    protvc_ok += 1;
                }
                ok
            }
            Category::MixedAndImmunity => {
                mixed_n += 1;
                let ok = got == case.expected
                    && case.must_preserve_char.is_none_or(|ch| got.contains(ch));
                if ok {
                    mixed_ok += 1;
                }
                ok
            }
        };

        let mut reversible = true;
        if case.check_reversibility && got == case.expected {
            rev_n += 1;
            // Verify at least one segment absorbed the stray char and puts raw fallback at index 1.
            let mut found_fb = false;
            for seg_idx in 0..plan.segments.len() {
                let raw_slice = reading.slice(plan.segments[seg_idx].range.clone());
                if raw_slice.chars().any(|c| c.is_ascii_lowercase()) {
                    let listed = engine.list(&reading, &plan, seg_idx).expect("list segment");
                    if listed.candidates.len() >= 2
                        && listed.candidates[0].surface == plan.segments[seg_idx].shown
                        && listed.candidates[1]
                            .surface
                            .chars()
                            .any(|c| c.is_ascii_lowercase())
                    {
                        found_fb = true;
                    }
                }
            }
            reversible = found_fb;
            if reversible {
                rev_ok += 1;
            }
        }

        println!(
            "{:<22} {:<36} {:<5} {:>6.2}ms | {} (exp: {})",
            case.category.as_str(),
            case.keys,
            if passed && reversible { "PASS" } else { "MISS" },
            ms,
            got,
            case.expected
        );
        rows_json.push(format!(
            "    {{\"category\": {}, \"keys\": {}, \"reading\": {}, \"expected\": {}, \"got\": {}, \"passed\": {}, \"reversible\": {}, \"ms\": {:.3}}}",
            json_escape(case.category.as_str()),
            json_escape(case.keys),
            json_escape(reading.text()),
            json_escape(case.expected),
            json_escape(&got),
            passed,
            reversible,
            ms
        ));
    }

    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = percentile(&latencies_ms, 0.50);
    let p95 = percentile(&latencies_ms, 0.95);
    let p99 = percentile(&latencies_ms, 0.99);
    let max_ms = latencies_ms.last().copied().unwrap_or(0.0);

    let total_typo_ok = intra_ok + bound_ok;
    let total_typo_n = intra_n + bound_n;
    let all_typo_ok = total_typo_ok + vctrans_ok;
    let all_typo_n = total_typo_n + vctrans_n;
    let total_prot_ok = prot0_ok + protm_ok + protvc_ok;
    let total_prot_n = prot0_n + protm_n + protvc_n;

    println!("\n=== Stray Consonant & V-C Transposition Recovery Summary ===");
    println!(
        "Intra-word typos:      {intra_ok}/{intra_n} ({:.1}%)",
        100.0 * intra_ok as f64 / intra_n as f64
    );
    println!(
        "Boundary typos:        {bound_ok}/{bound_n} ({:.1}%)",
        100.0 * bound_ok as f64 / bound_n as f64
    );
    println!(
        "Insertion typo rescue: {total_typo_ok}/{total_typo_n} ({:.1}%)",
        100.0 * total_typo_ok as f64 / total_typo_n as f64
    );
    println!(
        "V-C transpositions:    {vctrans_ok}/{vctrans_n} ({:.1}%)",
        100.0 * vctrans_ok as f64 / vctrans_n.max(1) as f64
    );
    println!(
        "Combined typo rescue:  {all_typo_ok}/{all_typo_n} ({:.1}%)",
        100.0 * all_typo_ok as f64 / all_typo_n.max(1) as f64
    );
    println!(
        "Protected leading:     {prot0_ok}/{prot0_n} ({:.1}%)",
        100.0 * prot0_ok as f64 / prot0_n as f64
    );
    println!(
        "Protected mid-sent:    {protm_ok}/{protm_n} ({:.1}%)",
        100.0 * protm_ok as f64 / protm_n as f64
    );
    println!(
        "Protected vowel-slot:  {protvc_ok}/{protvc_n} ({:.1}%)",
        100.0 * protvc_ok as f64 / protvc_n.max(1) as f64
    );
    println!(
        "Combined protection:   {total_prot_ok}/{total_prot_n} ({:.1}%, false deletions/transpositions: {})",
        100.0 * total_prot_ok as f64 / total_prot_n as f64,
        total_prot_n - total_prot_ok
    );
    println!("Mixed & immunity:      {mixed_ok}/{mixed_n}");
    println!("Candidate #2 restore:  {rev_ok}/{rev_n}");
    println!(
        "Latency (stray cases): p50={p50:.2}ms p95={p95:.2}ms p99={p99:.2}ms max={max_ms:.2}ms"
    );

    if let Some(path) = out_json {
        let json = format!(
            "{{\n  \"summary\": {{\n    \"intra_ok\": {intra_ok}, \"intra_n\": {intra_n},\n    \"bound_ok\": {bound_ok}, \"bound_n\": {bound_n},\n    \"total_typo_ok\": {total_typo_ok}, \"total_typo_n\": {total_typo_n},\n    \"vctrans_ok\": {vctrans_ok}, \"vctrans_n\": {vctrans_n},\n    \"all_typo_ok\": {all_typo_ok}, \"all_typo_n\": {all_typo_n},\n    \"prot0_ok\": {prot0_ok}, \"prot0_n\": {prot0_n},\n    \"protm_ok\": {protm_ok}, \"protm_n\": {protm_n},\n    \"protvc_ok\": {protvc_ok}, \"protvc_n\": {protvc_n},\n    \"total_prot_ok\": {total_prot_ok}, \"total_prot_n\": {total_prot_n},\n    \"false_deletions\": {},\n    \"mixed_ok\": {mixed_ok}, \"mixed_n\": {mixed_n},\n    \"rev_ok\": {rev_ok}, \"rev_n\": {rev_n},\n    \"p50_ms\": {p50:.3}, \"p95_ms\": {p95:.3}, \"p99_ms\": {p99:.3}, \"max_ms\": {max_ms:.3}\n  }},\n  \"cases\": [\n{}\n  ]\n}}\n",
            total_prot_n - total_prot_ok,
            rows_json.join(",\n")
        );
        fs::write(&path, json).expect("write --out-json");
    }

    assert_eq!(
        total_prot_ok, total_prot_n,
        "ZERO false deletions allowed on protected cases!"
    );
    assert_eq!(
        protvc_ok, protvc_n,
        "ZERO false V-C transpositions allowed on vowel-ending Latin slots!"
    );
    assert_eq!(
        mixed_ok, mixed_n,
        "all mixed & immunity invariants must pass!"
    );
    assert_eq!(
        rev_ok, rev_n,
        "all rescued typos must keep candidate #2 reversible!"
    );
}
