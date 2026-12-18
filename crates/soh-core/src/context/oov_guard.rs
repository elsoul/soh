//! Surface-shape and closed-class guards for personal/ephemeral OOV lattice
//! injection and passive/explicit conversion bias (`B2`, `M3`, `M4`).

use crate::learner::PERSONAL_OOV_COST;
use crate::text::{is_cjk_ideograph, is_emoji_surface, is_hiragana, is_katakana, LONG_VOWEL_MARK};

/// Maximum reading length (Unicode scalar values) eligible for dynamic
/// `NodeKind::Personal` OOV lattice injection. Prevents whole multi-word
/// clauses from being injected as flat-cost proper nouns.
pub(in crate::context) const MAX_PERSONAL_OOV_READING_CHARS: usize = 16;

/// Additional lattice-cost slope per reading character beyond 2 for dynamic
/// `NodeKind::Personal` entries so un-boosted OOV nodes never unfairly beat
/// multi-morpheme dictionary paths in raw Viterbi before bonuses/guards run.
const PERSONAL_OOV_COST_PER_EXTRA_CHAR: i32 = 600;

/// True when `surface` (`>= 4` chars) consists solely of katakana letters and
/// `ー` (`LONG_VOWEL_MARK`) with at least two katakana letters (e.g. `レビュワー`).
pub(crate) fn is_pure_katakana_loanword(surface: &str) -> bool {
    let mut count = 0usize;
    let mut kata = 0usize;
    for c in surface.chars() {
        if is_katakana(c) {
            kata += 1;
        } else if c != LONG_VOWEL_MARK {
            return false;
        }
        count += 1;
    }
    count >= 4 && kata >= 2
}

/// True when `surface` is a shredded Hiragana+Katakana loanword chimera with
/// zero kanji/ASCII (such as `れビュワー` from `れ[動詞接尾]` + `ビュワー`, or
/// `レビュわー` / `インタビューわー`), while keeping polite/emphatic prefixes
/// (`お`/`ご`/`ど` + katakana) and katakana stems + grammatical hiragana
/// inflections/particles (`コピーする`, `レビュワーが`) untouched.
pub(crate) fn is_shredded_katakana_chimera_surface(surface: &str) -> bool {
    let chars: Vec<char> = surface.chars().collect();
    if chars.len() < 4 {
        return false;
    }
    let mut hira_count = 0usize;
    let mut kata_count = 0usize;
    let mut has_loan_marker = false;
    for &c in &chars {
        if is_hiragana(c) {
            hira_count += 1;
        } else if is_katakana(c) {
            kata_count += 1;
            if matches!(
                c,
                'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ' | 'ャ' | 'ュ' | 'ョ' | 'ヮ' | 'ヴ'
            ) {
                has_loan_marker = true;
            }
        } else if c == LONG_VOWEL_MARK {
            has_loan_marker = true;
        } else {
            return false;
        }
    }
    if hira_count == 0 || kata_count < 2 || !has_loan_marker {
        return false;
    }
    // Pattern 1: single non-prefix hiragana + >=3 consecutive katakana/ー loanword
    // characters (optionally followed by trailing hiragana particles such as `が`/`を`/`に`),
    // e.g. `れビュワー`, `れビュワーが` (while 2-char words like `これ` have `is_hiragana(chars[1])`).
    let first = chars[0];
    if is_hiragana(first) && !matches!(first, 'お' | 'ご' | 'ど') {
        let kata_run = chars[1..]
            .iter()
            .take_while(|&&c| is_katakana(c) || c == LONG_VOWEL_MARK)
            .count();
        if kata_run >= 3 && chars[1 + kata_run..].iter().all(|&c| is_hiragana(c)) {
            return true;
        }
    }
    // Pattern 2: >=2 katakana/ー head + non-`い` hiragana + trailing `ー`
    // (`レビュわー`, `インタビューわー`), excluding colloquial elongated inflections
    // such as `エモいー` or `コピーするー`.
    chars.last() == Some(&LONG_VOWEL_MARK)
        && chars.len() >= 4
        && is_hiragana(chars[chars.len() - 2])
        && chars[chars.len() - 2] != 'い'
        && (is_katakana(chars[chars.len() - 3]) || chars[chars.len() - 3] == LONG_VOWEL_MARK)
        && (is_katakana(chars[0]) || chars[0] == LONG_VOWEL_MARK)
        && (is_katakana(chars[1]) || chars[1] == LONG_VOWEL_MARK)
}

/// True when `surface` has the shape of a compact content word / compound /
/// proper name eligible for dynamic `NodeKind::Personal` lattice injection and
/// OOV LM-veto exemption, rather than a multi-word inflected Japanese bunsetsu
/// or clause (such as `済んでいますか`, `確認しました`, `ポスターを`) or a shredded
/// Hiragana+Katakana loanword chimera (`れビュワー`, `レビュわー`).
pub(crate) fn is_eligible_personal_oov_surface(surface: &str) -> bool {
    if surface.is_empty()
        || is_emoji_surface(surface)
        || is_shredded_katakana_chimera_surface(surface)
    {
        return false;
    }
    let has_content_script = surface
        .chars()
        .any(|c| is_cjk_ideograph(c) || is_katakana(c) || c.is_ascii_alphanumeric());
    if !has_content_script {
        return false;
    }
    let trailing_hiragana = surface
        .chars()
        .rev()
        .take_while(|&c| is_hiragana(c))
        .count();
    if trailing_hiragana >= 3 {
        return false;
    }
    if trailing_hiragana > 0 {
        if let Some(last) = surface.chars().next_back() {
            if matches!(
                last,
                'は' | 'が'
                    | 'を'
                    | 'に'
                    | 'へ'
                    | 'で'
                    | 'と'
                    | 'も'
                    | 'の'
                    | 'か'
                    | 'よ'
                    | 'ね'
                    | 'た'
                    | 'だ'
            ) {
                return false;
            }
        }
        for tail in ["です", "ます", "ない", "てる", "でる", "てた", "でた"] {
            if surface.ends_with(tail) {
                return false;
            }
        }
    }
    true
}

/// Length-scaled lattice cost assigned to a dynamic `NodeKind::Personal` node.
pub(crate) fn personal_oov_cost_for_reading(reading: &str) -> i32 {
    let extra_chars = i32::try_from(reading.chars().count().saturating_sub(2)).unwrap_or(0);
    PERSONAL_OOV_COST.saturating_add(PERSONAL_OOV_COST_PER_EXTRA_CHAR.saturating_mul(extra_chars))
}

/// True when `(reading, surface)` inflates a closed-class hiragana auxiliary/formal
/// noun (`ある -> 有る`, `いる -> 居る`, `こと -> 事`, `もの -> 物`, `ため -> 為`).
pub(in crate::context) fn is_closed_class_aux_kanji_surface(reading: &str, surface: &str) -> bool {
    matches!(
        (reading, surface),
        ("ある", "有る")
            | ("あった", "有った")
            | ("あって", "有って")
            | ("いる", "居る")
            | ("いた", "居た")
            | ("いて", "居て")
            | ("こと", "事")
            | ("もの", "物")
            | ("ため", "為")
            | ("できる", "出来る")
            | ("できた", "出来た")
            | ("ない", "無い")
            | ("もらう", "貰う")
            | ("もらって", "貰って")
    )
}

/// True when `reading` is a single-character Japanese case/binding particle
/// whose non-final hiragana occurrence should not be overridden by
/// uncontextualized `B2`, `M3`, or `M4`-unigram content-noun bonuses (e.g.
/// `と -> 都` turning `とおもってるの？` into `都思ってるの？`).
pub(crate) fn is_single_char_particle(reading: &str) -> bool {
    matches!(
        reading,
        "は" | "が" | "を" | "に" | "へ" | "で" | "と" | "も" | "の"
    )
}
