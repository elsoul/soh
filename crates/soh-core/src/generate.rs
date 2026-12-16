//! The M2 candidate generators.
//!
//! - [`LatticeGenerator`]: the conversions of a segment's reading that the
//!   dictionary supports, from paths through the word lattice and from
//!   entries that match the reading exactly, and the best conversion with
//!   its numbers in other notations.
//! - [`ScriptFormGenerator`]: the reading itself and its other scripts and
//!   widths, so that a segment always has a candidate and the "change the
//!   script" keys always have something to select.
//!
//! Costs are in the unit of the dictionary and say nothing about conversion
//! quality.

use std::collections::HashSet;

use crate::candidate::{
    Candidate, CandidateGenerator, CandidateSource, ScriptForm, SegmentRequest, Word,
};
use crate::context::{is_pure_katakana_loanword, is_shredded_katakana_chimera_surface};
use crate::dict::{Dictionary, IndexKind};
use crate::lattice::{Lattice, Node, NodeKind};
use crate::text::{kanji_digits, kanji_number, to_full_width};

/// Limit 256 characters: a longer reading is not searched and gets the reading and its katakana only (contract section 4.5), which bounds the lattice of one conversion.
pub const MAX_READING_CHARS: usize = 256;

/// Limit 32: distinct surfaces taken from paths through the lattice for one segment, not counting the split paths below. Provisional, not measured.
pub const MAX_PATH_CANDIDATES: usize = 32;

/// Limit 24: non-split multi-word (`Composed`) paths kept when the best conversion is itself multi-word. Bounds tail combinations on multi-word segments while keeping genuine homophone+particle alternatives (e.g. `調の`, `プレスリリース調の`). Provisional, not measured.
pub const MAX_COMPOSED_PATH_CANDIDATES: usize = 24;

/// Limit 4: non-split multi-word (`Composed`) paths kept when a single-word `BaseVocabulary` entry is already the best conversion. Exact single-word entries are always listed separately up to [`MAX_EXACT_ENTRY_CANDIDATES`]. Provisional, not measured.
pub const MAX_COMPOSED_WITH_BASE_BEST: usize = 4;

/// Limit 8: hard cap on split paths (`inner_boundaries > usual`) kept for one segment (applied to 4+-character readings whose best conversion is a single-word entry). Provisional, not measured.
pub const MAX_SPLIT_PATH_CANDIDATES: usize = 8;

/// Limit 4: split paths kept when the best conversion is already multi-word (`Composed`) or a short (`<= 3`-character) single-word entry. Provisional, not measured.
pub const MAX_SPLIT_COMPOSED_CANDIDATES: usize = 4;

/// Limit 256: dictionary entries that match a segment's reading exactly and are listed whether or not a path reached them. Provisional, not measured.
pub const MAX_EXACT_ENTRY_CANDIDATES: usize = 256;

/// Cost margin (relative to the best path) for non-split multi-word `Composed`
/// paths when the best path is itself multi-word (capped by the dictionary's
/// `path_cost_margin`). Provisional.
const COMPOSED_PATH_COST_MARGIN: i64 = 4_500;

/// Cost margin for non-split multi-word `Composed` paths when the best path is
/// a single-word `BaseVocabulary` entry. Keeps close-cost alternatives (`2本`,
/// `1語`, `見ず`) while pruning high-cost 2-word noise (`巣し`, `す死`, `5版`,
/// `2本語`). Provisional.
const BASE_BEST_COMPOSED_MARGIN: i64 = 3_200;

/// Tighter cost margin for 3+-morpheme non-digit, non-hiragana non-split
/// `Composed` paths when the best path is already a single-word `BaseVocabulary`
/// entry on a digit-free reading. Prunes stacked bound-suffix chimeras
/// (`研究 + 論 + 分` -> `研究論分`, `卒業 + 論 + 分` -> `卒業論分`) while leaving
/// 2-word `Composed` alternatives (`素し`, `航する`, `見ず`, `2本`), inflected
/// hiragana-bearing phrases, and digit-composed paths (`2千年`) intact.
const BASE_BEST_MULTI3_COMPOSED_MARGIN: i64 = 800;

/// Cost margin for split paths when the best path is a short (`<= 3`-char)
/// single-word `BaseVocabulary` entry (prunes `す氏`, `5半`, `感時`, `は死`).
/// Provisional.
const SHORT_BASE_SPLIT_MARGIN: i64 = 3_000;

/// Cost margin for split paths when the best path is a single-segment
/// (`usual_boundaries == 0`) multi-word `Composed` conversion (prunes
/// `売って入る`/`打って要る`, keeps `仕方が無い`, `やって見る`, `今日歯`).
/// Provisional.
const COMPOSED_BEST_SPLIT_MARGIN: i64 = 3_800;

/// Cost margin for split paths when the best path already crosses at least one
/// segment boundary (`usual_boundaries >= 1`, e.g., a stretched or whole-reading
/// single-segment conversion; prunes `結構よく鳴ってる`, `時々く森`). Provisional.
const STRETCHED_SPLIT_MARGIN: i64 = 3_000;

/// The word a node stands for, for a ranker that asked for words.
pub(crate) fn word_of(lattice: &Lattice<'_>, node: &Node) -> Word {
    let mut surface = String::new();
    lattice.write_output(node, &mut surface);
    Word {
        reading: lattice.covered(node).to_owned(),
        surface,
        left: node.left,
        right: node.right,
        cost: node.cost,
        from_dictionary: matches!(node.kind, NodeKind::Entry(_)),
    }
}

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

/// Candidates from the dictionary.
///
/// Paths through the lattice of the segment's reading are listed from the
/// cheapest upwards, up to the dictionary's cost margin. The first one is
/// always kept, so the first candidate is the lowest-cost conversion in the
/// segment's context. A path made only of words the core made up leaves the
/// reading as it is and is reported as [`CandidateSource::KanaFallback`];
/// one entry is [`CandidateSource::BaseVocabulary`]; anything longer is
/// [`CandidateSource::Composed`]. When the best conversion shows the digits
/// of the reading, the same conversion with the numbers in other notations
/// follows as [`CandidateSource::CharacterForm`].
#[derive(Clone, Copy, Debug, Default)]
pub struct LatticeGenerator;

impl CandidateGenerator for LatticeGenerator {
    fn generate(
        &self,
        dictionary: &Dictionary,
        request: &SegmentRequest<'_>,
        out: &mut Vec<Candidate>,
    ) {
        let reading_chars = request.reading.chars().count();
        if reading_chars == 0 || reading_chars > MAX_READING_CHARS {
            return;
        }
        let view = dictionary.view();
        let lattice = Lattice::build(view, request.reading, IndexKind::Reading);
        let forward = lattice.forward(request.left_context);
        let margin = match view.specials().path_cost_margin {
            0 => None,
            margin => Some(i64::from(margin)),
        };

        struct PathBudgets {
            best_cost: i64,
            usual_boundaries: u32,
            best_single_word: bool,
            best_pure_katakana: bool,
            composed_cap: usize,
            composed_margin: Option<i64>,
            split_cap: usize,
            split_margin: Option<i64>,
        }

        let mut seen: HashSet<String> = HashSet::new();
        let mut kept = 0usize;
        let mut kept_composed = 0usize;
        let mut kept_stem_particle = 0usize;
        let mut kept_split = 0usize;
        // Established from the very first (best) path; bounds multi-word tail
        // paths without affecting exact 1-word `BaseVocabulary` enumeration.
        let mut budgets: Option<PathBudgets> = None;
        let listed = &mut *out;
        lattice.next_best(
            &forward,
            request.right_context,
            margin,
            &mut |cost, path| {
                if let Some(b) = budgets.as_ref() {
                    let delta = cost.saturating_sub(b.best_cost);
                    let want_composed = kept_composed < b.composed_cap
                        && b.composed_margin.is_none_or(|m| delta <= m);
                    let want_stem_particle = b.best_single_word
                        && kept_stem_particle < MAX_COMPOSED_PATH_CANDIDATES
                        && b.composed_margin.is_none_or(|m| delta <= m);
                    let want_split =
                        kept_split < b.split_cap && b.split_margin.is_none_or(|m| delta <= m);
                    if !want_composed && !want_stem_particle && !want_split {
                        return false;
                    }
                }

                let mut surface = String::new();
                let mut boundaries = 0u32;
                let mut entries = 0usize;
                let mut has_unknown_katakana = false;
                let mut before: Option<&Node> = None;
                for &index in path {
                    let Some(node) = lattice.node(index) else {
                        continue;
                    };
                    if before.is_some_and(|before| lattice.is_boundary(before, node)) {
                        boundaries += 1;
                    }
                    match node.kind {
                        NodeKind::Entry(_) => entries += 1,
                        NodeKind::UnknownKatakana => has_unknown_katakana = true,
                        _ => {}
                    }
                    lattice.write_output(node, &mut surface);
                    before = Some(node);
                }
                let source = match (entries, path.len()) {
                    (0, _) if surface == request.reading => CandidateSource::KanaFallback,
                    (0, _) if has_unknown_katakana => CandidateSource::KatakanaFallback,
                    (0, _) => CandidateSource::Composed,
                    (_, 1) => CandidateSource::BaseVocabulary,
                    _ => CandidateSource::Composed,
                };
                let is_first = budgets.is_none();
                let b = budgets.get_or_insert_with(|| {
                    let best_single_word = source == CandidateSource::BaseVocabulary;
                    let composed_cap = if best_single_word {
                        MAX_COMPOSED_WITH_BASE_BEST
                    } else {
                        MAX_COMPOSED_PATH_CANDIDATES
                    };
                    let composed_margin = margin.map(|m| {
                        let cap = if best_single_word {
                            BASE_BEST_COMPOSED_MARGIN
                        } else {
                            COMPOSED_PATH_COST_MARGIN
                        };
                        m.min(cap)
                    });
                    let split_cap = if best_single_word && reading_chars >= 4 {
                        MAX_SPLIT_PATH_CANDIDATES
                    } else {
                        MAX_SPLIT_COMPOSED_CANDIDATES
                    };
                    let split_margin = margin.map(|m| {
                        let cap = if best_single_word {
                            if reading_chars <= 3 {
                                SHORT_BASE_SPLIT_MARGIN
                            } else {
                                m
                            }
                        } else if boundaries == 0 {
                            COMPOSED_BEST_SPLIT_MARGIN
                        } else {
                            STRETCHED_SPLIT_MARGIN
                        };
                        m.min(cap)
                    });
                    PathBudgets {
                        best_cost: cost,
                        usual_boundaries: boundaries,
                        best_single_word,
                        best_pure_katakana: best_single_word && is_pure_katakana_loanword(&surface),
                        composed_cap,
                        composed_margin,
                        split_cap,
                        split_margin,
                    }
                });
                let split = boundaries > b.usual_boundaries;
                let is_stem_particle = !split
                    && b.best_single_word
                    && entries == 2
                    && path.len() == 2
                    && lattice.node(path[1]).is_some_and(|n1| {
                        let cov = lattice.covered(n1);
                        matches!(
                            cov,
                            "が" | "は"
                                | "を"
                                | "の"
                                | "に"
                                | "へ"
                                | "で"
                                | "と"
                                | "も"
                                | "や"
                                | "か"
                                | "から"
                                | "まで"
                                | "より"
                        ) && matches!(n1.kind, NodeKind::Entry(eid) if view.entry_surface(eid) == cov)
                    });
                if !is_first {
                    if b.best_pure_katakana
                        && source == CandidateSource::Composed
                        && is_shredded_katakana_chimera_surface(&surface)
                    {
                        if !surface.is_empty() {
                            seen.insert(surface);
                        }
                        return true;
                    }
                    let delta = cost.saturating_sub(b.best_cost);
                    if split {
                        if kept_split >= b.split_cap || b.split_margin.is_some_and(|m| delta > m) {
                            return true;
                        }
                    } else if is_stem_particle {
                        if kept_stem_particle >= MAX_COMPOSED_PATH_CANDIDATES
                            || b.composed_margin.is_some_and(|m| delta > m)
                        {
                            if !surface.is_empty() {
                                seen.insert(surface);
                            }
                            return true;
                        }
                    } else if source == CandidateSource::Composed
                        && (kept_composed >= b.composed_cap
                            || b.composed_margin.is_some_and(|m| delta > m)
                            || (b.best_single_word
                                && path.len() >= 3
                                && !request.reading.bytes().any(|ch| ch.is_ascii_digit())
                                && !surface.chars().any(|ch| {
                                    ch.is_ascii_digit() || ('\u{3041}'..='\u{3096}').contains(&ch)
                                })
                                && delta > BASE_BEST_MULTI3_COMPOSED_MARGIN))
                    {
                        // Remember the skipped non-split surface so an even
                        // higher-cost split path for the exact same surface
                        // cannot slip into the split budget later.
                        if !surface.is_empty() {
                            seen.insert(surface);
                        }
                        return true;
                    }
                }
                if !surface.is_empty() && seen.insert(surface.clone()) {
                    let words = if request.with_words {
                        path.iter()
                            .filter_map(|&index| lattice.node(index))
                            .map(|node| word_of(&lattice, node))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    // Right after the best conversion: the same with its
                    // numbers written otherwise (3人: ３人, 三人).
                    let number_forms = if listed.is_empty() {
                        number_forms(request.reading, &surface)
                    } else {
                        Vec::new()
                    };
                    listed.push(Candidate {
                        surface,
                        source,
                        cost,
                        inner_boundaries: boundaries,
                        words,
                    });
                    for form in number_forms {
                        if seen.insert(form.clone()) {
                            listed.push(Candidate::form(form, CandidateSource::CharacterForm));
                        }
                    }
                    if split {
                        kept_split += 1;
                    } else {
                        kept += 1;
                        if is_stem_particle {
                            kept_stem_particle += 1;
                        } else if source == CandidateSource::Composed {
                            kept_composed += 1;
                        }
                    }
                }
                kept < MAX_PATH_CANDIDATES
            },
        );

        // Entries for exactly this reading, so that a homophone is never
        // missing only because the path listing stopped before it.
        let Some(key) = view.find(IndexKind::Reading, request.reading) else {
            return;
        };
        let mut exact = 0usize;
        view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
            if exact >= MAX_EXACT_ENTRY_CANDIDATES {
                return;
            }
            let Some(class) = view.entry_class(entry) else {
                return;
            };
            let surface = view.entry_surface(entry);
            if surface.is_empty() {
                return;
            }
            let enter = request
                .left_context
                .map_or(0, |right| i64::from(view.connection(right, class.left)));
            let exit = request
                .right_context
                .map_or(0, |left| i64::from(view.connection(class.right, left)));
            let words = if request.with_words {
                vec![Word {
                    reading: request.reading.to_owned(),
                    surface: surface.to_owned(),
                    left: class.left,
                    right: class.right,
                    cost: class.cost,
                    from_dictionary: true,
                }]
            } else {
                Vec::new()
            };
            out.push(Candidate {
                surface: surface.to_owned(),
                source: CandidateSource::BaseVocabulary,
                cost: enter + i64::from(class.cost) + exit,
                inner_boundaries: 0,
                words,
            });
            exact += 1;
        });
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidate::UNRANKED_COST;

    fn generate_with(
        generator: &dyn CandidateGenerator,
        reading: &str,
        spelling: &str,
        with_words: bool,
    ) -> Vec<Candidate> {
        let dictionary = Dictionary::builtin();
        let specials = *dictionary.specials();
        let mut out = Vec::new();
        generator.generate(
            &dictionary,
            &SegmentRequest {
                left_context: Some(specials.bos_right),
                right_context: Some(specials.eos_left),
                with_words,
                ..SegmentRequest::new(reading, spelling)
            },
            &mut out,
        );
        out
    }

    fn generate(
        generator: &dyn CandidateGenerator,
        reading: &str,
        spelling: &str,
    ) -> Vec<Candidate> {
        generate_with(generator, reading, spelling, false)
    }

    fn surfaces(candidates: &[Candidate]) -> Vec<&str> {
        candidates.iter().map(|c| c.surface.as_str()).collect()
    }

    #[test]
    fn exact_entries_are_base_vocabulary_candidates_in_cost_order() {
        let candidates = generate(&LatticeGenerator, "かんじ", "kanji");
        let entries: Vec<&Candidate> = candidates
            .iter()
            .filter(|c| c.source == CandidateSource::BaseVocabulary)
            .collect();
        assert_eq!(entries.first().map(|c| c.surface.as_str()), Some("漢字"));
        for name in ["漢字", "感じ", "幹事"] {
            assert!(entries.iter().any(|c| c.surface == name), "{name}");
        }
        // The first candidate is the cheapest of all.
        let lowest = candidates.iter().map(|c| c.cost).min().unwrap();
        assert_eq!(candidates[0].cost, lowest);
        assert!(candidates.iter().all(|c| c.words.is_empty()));
    }

    #[test]
    fn a_reading_no_entry_covers_gives_only_itself() {
        let candidates = generate(&LatticeGenerator, "へにょ", "henyo");
        assert_eq!(surfaces(&candidates), ["へにょ"]);
        assert_eq!(candidates[0].source, CandidateSource::KanaFallback);
        assert!(candidates[0].cost < UNRANKED_COST);
        assert!(generate(&LatticeGenerator, "", "").is_empty());
    }

    #[test]
    fn joined_words_give_composed_candidates_with_their_words_on_request() {
        let candidates = generate(&LatticeGenerator, "ぽすたーを", "posuta-wo");
        assert_eq!(candidates[0].surface, "ポスターを");
        assert_eq!(candidates[0].source, CandidateSource::Composed);
        assert_eq!(candidates[0].inner_boundaries, 0);
        assert!(candidates[0].words.is_empty());

        let candidates = generate_with(&LatticeGenerator, "ぽすたーを", "posuta-wo", true);
        let words: Vec<(&str, &str, bool)> = candidates[0]
            .words
            .iter()
            .map(|w| (w.reading.as_str(), w.surface.as_str(), w.from_dictionary))
            .collect();
        assert_eq!(words, [("ぽすたー", "ポスター", true), ("を", "を", true)]);
        // An unknown word is marked as such.
        let candidates = generate_with(&LatticeGenerator, "へにょがある", "henyogaaru", true);
        let words: Vec<(&str, bool)> = candidates[0]
            .words
            .iter()
            .map(|w| (w.surface.as_str(), w.from_dictionary))
            .collect();
        assert_eq!(words, [("へにょ", false), ("が", true), ("ある", true)]);
    }

    #[test]
    fn paths_split_into_more_segments_than_the_best_are_marked_and_limited() {
        // きょうはいしゃに as one segment: the best path is two segments
        // (今日は|医者に), so one boundary is the usual number here.
        let candidates = generate(&LatticeGenerator, "きょうはいしゃに", "");
        assert_eq!(candidates[0].surface, "今日は医者に");
        assert_eq!(candidates[0].inner_boundaries, 1);
        let more: Vec<&Candidate> = candidates
            .iter()
            .filter(|c| c.inner_boundaries > 1)
            .collect();
        assert!(more.len() <= MAX_SPLIT_PATH_CANDIDATES);
        // In a natural segment whole candidates have no boundary inside.
        let candidates = generate(&LatticeGenerator, "きょうは", "kyouha");
        assert_eq!(candidates[0].surface, "今日は");
        assert_eq!(candidates[0].inner_boundaries, 0);
        let split: Vec<&str> = candidates
            .iter()
            .filter(|c| c.inner_boundaries > 0)
            .map(|c| c.surface.as_str())
            .collect();
        assert!(split.len() <= MAX_SPLIT_PATH_CANDIDATES);
        assert!(split.contains(&"今日歯"), "{split:?}");
    }

    #[test]
    fn paths_beyond_the_cost_margin_are_not_listed_but_exact_entries_are() {
        let dictionary = Dictionary::builtin();
        let margin = i64::from(dictionary.specials().path_cost_margin);
        assert!(margin > 0, "the built-in dictionary sets a margin");
        for reading in ["きょうは", "かんじ", "わたしの", "なかのです", "する"] {
            let candidates = generate(&LatticeGenerator, reading, "");
            let best = candidates[0].cost;
            for candidate in &candidates {
                let exact = candidate.source == CandidateSource::BaseVocabulary;
                assert!(
                    exact || candidate.cost <= best + margin,
                    "{reading}: {} costs {} against {best}",
                    candidate.surface,
                    candidate.cost
                );
            }
        }
        // 🍣 costs far more than 寿司 and is still offered: it is an entry
        // for exactly this reading.
        let candidates = generate(&LatticeGenerator, "すし", "sushi");
        assert!(surfaces(&candidates).contains(&"🍣"));
    }

    #[test]
    fn a_reading_over_the_length_limit_is_not_searched() {
        let at_limit = "あ".repeat(MAX_READING_CHARS);
        let over_limit = "あ".repeat(MAX_READING_CHARS + 1);
        assert!(!generate(&LatticeGenerator, &at_limit, "").is_empty());
        assert!(generate(&LatticeGenerator, &over_limit, "").is_empty());
    }

    #[test]
    fn numbers_in_other_notations() {
        assert_eq!(number_forms("123", "123"), ["１２３", "百二十三", "一二三"]);
        assert_eq!(number_forms("3にん", "3人"), ["３人", "三人"]);
        assert_eq!(
            number_forms("2026ねん11がつ", "2026年11月"),
            ["２０２６年１１月", "二千二十六年十一月", "二〇二六年一一月"]
        );
        // A number that is not written the usual way has no 百二十三 form.
        assert_eq!(number_forms("007", "007"), ["００７", "〇〇七"]);
        assert_eq!(number_forms("0", "0"), ["０", "〇"]);
        // Separators are not part of a number.
        assert_eq!(number_forms("3.5", "3.5"), ["３.５", "三.五"]);
        // Nothing when there is no digit, or when the conversion does not
        // show the digits as they were typed.
        assert!(number_forms("にん", "人").is_empty());
        assert!(number_forms("3にん", "三人").is_empty());
        assert!(number_forms("3にん", "3人2").is_empty());
        assert!(number_forms("12", "1２").is_empty());
        assert!(number_forms("にわ", "2羽").is_empty());

        // From the generator: after the path candidates, as character forms.
        let candidates = generate(&LatticeGenerator, "3にん", "3nin");
        assert_eq!(candidates[0].surface, "3人");
        let forms: Vec<&str> = candidates
            .iter()
            .filter(|c| c.source == CandidateSource::CharacterForm)
            .map(|c| c.surface.as_str())
            .collect();
        assert_eq!(forms, ["３人", "三人"]);
        let candidates = generate(&LatticeGenerator, "123", "123");
        assert_eq!(
            surfaces(&candidates),
            ["123", "１２３", "百二十三", "一二三"]
        );
    }

    #[test]
    fn script_forms_are_generated_in_their_fixed_order() {
        let candidates = generate(&ScriptFormGenerator, "へにょ", "henyo");
        assert_eq!(
            surfaces(&candidates),
            ["へにょ", "ヘニョ", "ﾍﾆｮ", "ｈｅｎｙｏ", "henyo"]
        );
        assert_eq!(candidates[0].source, CandidateSource::KanaFallback);
        assert_eq!(candidates[1].source, CandidateSource::KatakanaFallback);
        assert!(candidates[2..]
            .iter()
            .all(|c| c.source == CandidateSource::CharacterForm));
        assert!(candidates.iter().all(|c| c.cost == UNRANKED_COST));
        assert!(generate(&ScriptFormGenerator, "", "").is_empty());
    }

    #[test]
    fn non_kana_readings_omit_kana_and_half_width_katakana_forms() {
        for (reading, spelling, expected) in [
            (".", ".", vec!["．", "."]),
            ("。", ".", vec!["．", "."]),
            ("-", "-", vec!["－", "-"]),
            ("ー", "-", vec!["－", "-"]),
            ("123", "123", vec!["１２３", "123"]),
            ("Mac", "Mac", vec!["Ｍａｃ", "Mac"]),
            ("\u{301C}", "~", vec!["\u{FF5E}", "~"]),
            ("§", "§", vec!["§", "§"]),
        ] {
            let candidates = generate(&ScriptFormGenerator, reading, spelling);
            assert_eq!(surfaces(&candidates), expected, "{reading}/{spelling}");
            assert!(
                candidates
                    .iter()
                    .all(|c| c.source == CandidateSource::CharacterForm),
                "{reading}/{spelling}"
            );
            assert!(
                !surfaces(&candidates)
                    .iter()
                    .any(|s| s.contains('｡') || s.contains('ｰ')),
                "{reading}/{spelling}: no half-width katakana punctuation"
            );
        }
    }

    #[test]
    fn tail_composed_noise_is_pruned_without_dropping_exact_entries_or_valid_splits() {
        use crate::dict::compile::{build, PartEntry, Parts};
        use crate::dict::{Image, Specials, WordClass};

        // POS ids: 0 BOS/EOS, 1 noun, 2 suffix (joins noun without boundary),
        // 3 verb/split-target (boundary after noun), 4 unknown.
        let n = 5;
        let connection = vec![0i16; n * n];
        let mut boundary = vec![true; n * n];
        boundary[n + 2] = false; // noun (1) + suffix (2): no boundary

        let specials = Specials {
            bos_right: 0,
            eos_left: 0,
            unknown_kana: WordClass {
                left: 4,
                right: 4,
                cost: 5000,
            },
            unknown_kana_per_char: 2000,
            unknown_kana_max_chars: 6,
            number: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            literal: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            symbol: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            path_cost_margin: 7000,
        };

        let mut entries: Vec<(&str, &str, u16, i16)> = vec![
            // Case 1: short (2-char) Base-best (`すし`): keep exact entries (including high-cost
            // rare word and emoji) and close-cost 2-word Composed; prune high-cost 2-word noise.
            ("すし", "寿司", 1, 1000),
            ("すし", "鮨", 1, 2000),
            ("すし", "酸し", 1, 5500), // exact entry beyond margin -> kept!
            ("すし", "🍣", 1, 31000),  // exact emoji -> kept!
            ("す", "素", 1, 1500),     // 素+し = 3500 (+2500 <= 3200, b=0) -> kept!
            ("す", "巣", 1, 3000),     // 巣+し = 5000 (+4000 > 3200, b=0) -> pruned!
            ("し", "し", 2, 2000),
            ("し", "氏", 3, 2500), // 素+氏 = 4000 (+3000), 巣+氏 = 5500 (+4500 > 3000) -> pruned!
            // Case 2: 4-char Base-best (`こうする`): prune high-cost non-split Composed while
            // still reaching split path `こう刷る` (+5500 <= 7000). Even if `口する` also has
            // a higher-cost split parse, the skipped non-split surface must not re-enter as
            // a split candidate.
            ("こうする", "こうする", 1, 1000),
            ("こう", "航", 1, 1500), // 航+する(2) = 2500 (+1500 <= 3200) -> kept
            ("こう", "口", 1, 4500), // 口+する(2) = 5500 (+4500 > 3200) -> pruned
            ("する", "する", 2, 1000),
            ("する", "する", 3, 1200), // 口+する(3) = 5700 (b=1) -> must NOT slip in!
            ("こう", "こう", 1, 1000),
            ("する", "刷る", 3, 5500), // こう+刷る(3) = 6500 (+5500, b=1) -> kept!
            // Case 3: Composed-best (`うっている`): cap non-split Composed and prune high-cost
            // split noise (`売って入る` +4800 > 3800) while keeping close split (`売って居` +2000).
            ("てい", "てい", 2, 0),
            ("る", "る", 2, 0),
            ("うっ", "売っ", 1, 1000), // best: 売っ+てい+る = 1000 (b=0)
            ("うっ", "打っ", 1, 1500), // +500 -> kept
            ("うっ", "撃っ", 1, 2000), // +1000 -> kept
            ("うっ", "賣っ", 1, 6000), // +5000 > 4500 -> pruned
            ("て", "て", 2, 0),
            ("いる", "居", 3, 2000), // 売っ+て+居 = 3000 (+2000 <= 3800, b=1) -> kept
            ("いる", "入る", 3, 4800), // 売っ+て+入る = 5800 (+4800 > 3800, b=1) -> pruned
        ];
        // Add 25 extra close-cost stems for `うっ` to verify MAX_COMPOSED_PATH_CANDIDATES cap.
        let extra_stems = [
            "あ", "い", "う", "え", "お", "か", "き", "く", "け", "こ", "さ", "し", "す", "せ",
            "そ", "た", "ち", "つ", "て", "と", "な", "に", "ぬ", "ね", "の",
        ];
        for (idx, stem) in extra_stems.iter().enumerate() {
            entries.push(("うっ", stem, 1, 2100 + idx as i16 * 10));
        }
        boundary[2 * n + 2] = false; // suffix + suffix: no boundary

        let parts = Parts {
            label: "prune-test".to_owned(),
            specials,
            right_count: n,
            left_count: n,
            connection,
            boundary,
            entries: entries
                .iter()
                .map(|&(r, s, id, cost)| PartEntry {
                    reading: r.to_owned(),
                    surface: s.to_owned(),
                    left: id,
                    right: id,
                    cost,
                })
                .collect(),
            ranking: None,
        };
        let compiled = build(parts).unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let gen_for = |reading: &str| {
            let mut out = Vec::new();
            LatticeGenerator.generate(
                &dict,
                &SegmentRequest {
                    left_context: Some(0),
                    right_context: Some(0),
                    ..SegmentRequest::new(reading, reading)
                },
                &mut out,
            );
            out
        };

        // Case 1: `すし`
        let sushi = gen_for("すし");
        let s = surfaces(&sushi);
        assert!(s.contains(&"寿司"), "{s:?}");
        assert!(s.contains(&"鮨"), "{s:?}");
        assert!(s.contains(&"酸し"), "{s:?}");
        assert!(s.contains(&"🍣"), "{s:?}");
        assert!(s.contains(&"素し"), "{s:?}");
        assert!(!s.contains(&"巣し"), "high-cost CompNS pruned: {s:?}");
        assert!(
            !s.contains(&"巣氏"),
            "high-cost short-Base split pruned: {s:?}"
        );

        // Case 2: `こうする`
        let kousuru = gen_for("こうする");
        let k = surfaces(&kousuru);
        assert!(k.contains(&"こうする"), "{k:?}");
        assert!(k.contains(&"航する"), "{k:?}");
        assert!(
            !k.contains(&"口する"),
            "high-cost Base-best CompNS pruned: {k:?}"
        );
        assert!(
            k.contains(&"こう刷る"),
            "4-char Base-best split preserved: {k:?}"
        );

        // Case 3: `うっている`
        let utteiru = gen_for("うっている");
        let u = surfaces(&utteiru);
        let non_split_composed = utteiru
            .iter()
            .filter(|c| c.source == CandidateSource::Composed && c.inner_boundaries == 0)
            .count();
        assert_eq!(non_split_composed, MAX_COMPOSED_PATH_CANDIDATES, "{u:?}");
        assert!(u.contains(&"売っている"), "{u:?}");
        assert!(u.contains(&"打っている"), "{u:?}");
        assert!(u.contains(&"撃っている"), "{u:?}");
        assert!(
            !u.contains(&"賣っている"),
            "beyond COMPOSED_PATH_COST_MARGIN pruned: {u:?}"
        );
        assert!(u.contains(&"売って居"), "close split kept: {u:?}");
        assert!(!u.contains(&"売って入る"), "high-cost split pruned: {u:?}");
    }

    #[test]
    fn pure_katakana_loanword_suppresses_shredded_hiragana_katakana_chimeras() {
        use crate::context::{
            is_eligible_personal_oov_surface, is_shredded_katakana_chimera_surface,
        };
        use crate::dict::compile::{compile, Source};
        use crate::Image;

        let meta = "label generate-chimera-test\nbos_right_id 0\neos_left_id 0\n\
            unknown_kana 3 3 3000 1000\nnumber 3 3 500\nliteral 3 3 500\nsymbol 3 3 500\n";
        let compiled = compile(&Source {
            meta,
            entries: &["れびゅわー\tレビュワー\t1\t1\t5200\n\
                 れ\tれ\t2\t2\t0\n\
                 びゅわー\tビュワー\t1\t1\t5400\n\
                 れびゅ\tレビュ\t1\t1\t6000\n\
                 わー\tわー\t1\t1\t4000\n"],
            connection: "4 4\n* * 300\n",
            boundary: "* * 0\n",
        })
        .unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let mut out = Vec::new();
        LatticeGenerator.generate(
            &dict,
            &SegmentRequest::new("れびゅわー", "rebyuwa-"),
            &mut out,
        );
        let s = surfaces(&out);
        assert!(s.contains(&"レビュワー"), "{s:?}");
        assert!(
            !s.contains(&"れビュワー"),
            "chimera `れビュワー` must be suppressed: {s:?}"
        );
        assert!(
            !s.contains(&"レビュわー"),
            "chimera `レビュわー` must be suppressed: {s:?}"
        );

        assert!(is_shredded_katakana_chimera_surface("れビュワー"));
        assert!(is_shredded_katakana_chimera_surface("れビュワーが"));
        assert!(is_shredded_katakana_chimera_surface("レビュわー"));
        assert!(is_shredded_katakana_chimera_surface("インタビューわー"));
        assert!(!is_eligible_personal_oov_surface("れビュワー"));
        assert!(!is_eligible_personal_oov_surface("れビュワーが"));
        assert!(!is_shredded_katakana_chimera_surface("これビュワー"));
        assert!(!is_shredded_katakana_chimera_surface("レビュワー"));
        assert!(!is_shredded_katakana_chimera_surface("レビュワーが"));
        assert!(!is_shredded_katakana_chimera_surface("コピーする"));
        assert!(!is_shredded_katakana_chimera_surface("おパーティー"));
        assert!(!is_shredded_katakana_chimera_surface("どストレート"));
    }

    #[test]
    fn base_best_prunes_three_morpheme_suffix_stack_chimera_while_keeping_two_word_composed() {
        use crate::dict::compile::{compile, Source};
        use crate::Image;

        let meta = "label generate-multi3-suffix-test\nbos_right_id 0\neos_left_id 0\n\
            unknown_kana 3 3 3000 1000\nnumber 3 3 500\nliteral 3 3 500\nsymbol 3 3 500\n\
            path_cost_margin 7000\n";
        let compiled = compile(&Source {
            meta,
            entries: &["けんきゅうろんぶん\t研究論文\t1\t1\t6200\n\
                 けんきゅう\t研究\t1\t1\t2900\n\
                 ろん\t論\t2\t2\t2300\n\
                 ぶん\t分\t2\t2\t2100\n\
                 ろんぶん\t論文\t1\t1\t4200\n"],
            connection: "4 4\n* * 0\n",
            boundary: "1 1 1\n* * 0\n",
        })
        .unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let mut out = Vec::new();
        LatticeGenerator.generate(
            &dict,
            &SegmentRequest {
                left_context: Some(0),
                right_context: Some(0),
                ..SegmentRequest::new("けんきゅうろんぶん", "kenkyuuronbun")
            },
            &mut out,
        );
        let s = surfaces(&out);
        assert!(s.contains(&"研究論文"), "{s:?}");
        assert!(
            !s.contains(&"研究論分"),
            "3-morpheme stacked-suffix chimera `研究論分` (+1100 > 800) must be pruned: {s:?}"
        );
    }

    #[test]
    fn base_best_retains_two_word_stem_plus_particle_behind_homophone_noun() {
        use crate::dict::compile::{compile, Source};
        use crate::Image;

        // `絵画` (POS 1851) is the single-word BaseVocabulary winner for `かいが`.
        // Six cheaper non-particle 2-word noun compounds fill MAX_COMPOSED_WITH_BASE_BEST (4),
        // while `[stem + POS_PART_CASE (147)]` (`解が`, `界が`) must still survive pruning.
        let meta = "label generate-stem-particle-test\nbos_right_id 0\neos_left_id 0\n\
            unknown_kana 3 3 3000 1000\nnumber 3 3 500\nliteral 3 3 500\nsymbol 3 3 500\n\
            path_cost_margin 7000\n";
        let compiled = compile(&Source {
            meta,
            entries: &["かいが\t絵画\t1851\t1851\t3000\n\
                 かい\t甲\t1851\t1851\t2100\n\
                 かい\t乙\t1851\t1851\t2150\n\
                 かい\t丙\t1851\t1851\t2200\n\
                 かい\t丁\t1851\t1851\t2250\n\
                 かい\t戊\t1851\t1851\t2300\n\
                 かい\t己\t1851\t1851\t2350\n\
                 が\t雅\t1851\t1851\t1400\n\
                 かい\t解\t1851\t1851\t3600\n\
                 が\tが\t147\t147\t2200\n"],
            connection: "2000 2000\n* * 0\n",
            boundary: "* * 0\n",
        })
        .unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let mut out = Vec::new();
        LatticeGenerator.generate(
            &dict,
            &SegmentRequest {
                left_context: Some(0),
                right_context: Some(0),
                ..SegmentRequest::new("かいが", "kaiga")
            },
            &mut out,
        );
        let s = surfaces(&out);
        assert_eq!(s.first().copied(), Some("絵画"), "{s:?}");
        assert!(
            s.contains(&"解が"),
            "`[stem + case particle]` `解が` must not be pruned behind 4 non-particle chimeras: {s:?}"
        );
        assert!(
            !s.contains(&"戊雅") && !s.contains(&"己雅"),
            "5th/6th non-particle 2-word chimeras must stay capped at MAX_COMPOSED_WITH_BASE_BEST=4: {s:?}"
        );
    }
}
