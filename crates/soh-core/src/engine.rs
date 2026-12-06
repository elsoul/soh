//! The engine: the dictionary, the tables and the conversion pipeline
//! shared by every session. Immutable after creation.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::candidate::{
    Candidate, CandidateGenerator, CandidateSource, DictionaryFirstRanker, Ranker, ScriptForm,
    SegmentRequest, SentenceContext, SentencePath, SentenceRequest, SentenceReranker,
    UNRANKED_COST,
};
use crate::composer::{Reading, StrayRomaji};
use crate::context::{
    base_right_transitions, is_single_char_particle, personal_oov_cost_for_reading,
    segment_reading_spans, ConversionBias, EphemeralVocabularyGenerator, ADAPTATION_BONUS,
    CONTEXT_PLAN_PATHS, EPHEMERAL_CANDIDATE_COST, RIGHT_CONN_CLASH_THRESHOLD,
};
use crate::dict::{Dictionary, IndexKind, View};
use crate::generate::{word_of, LatticeGenerator, ScriptFormGenerator, MAX_READING_CHARS};
use crate::lattice::{Lattice, Node, NodeKind};
use crate::ranking::PairRanker;
use crate::romaji::RomajiTable;
use crate::text::{is_emoji_surface, to_katakana};

/// Number of top base-ranked whole-sentence lattice paths scored by a local
/// language model when `SessionFeatures::LM_RERANK` is enabled (M3-B).
pub const LM_RERANK_TOP_K: usize = 8;

/// Time budget in milliseconds passed to [`SentenceReranker::score_candidates`]
/// on each conversion before falling back immediately to base ranking.
///
/// Sized at 80 ms so total key-to-glass latency (including ~15–20 ms of OS key
/// event, InputMethodKit/IBus IPC, and 60/120 Hz display composition) stays
/// within the 100 ms HCI instantaneous-response threshold, while giving
/// comfortable headroom for longer sentences and busy laptops so conversions
/// rarely abort mid-`lm_head` and drop back to non-LM lattice output.
pub const LM_RERANK_BUDGET_MS: u32 = 80;

/// Interpolation weight converting LM log-likelihood delta (natural log) into
/// lattice cost units (`delta_logp * LM_RERANK_ALPHA`) when no left context is
/// active (M3-B). Calibrated at `0.56x` of Mozc's `-500 * ln(p)` scale for
/// `Soh-LM v2` (strictly below [`LM_CTX_RERANK_ALPHA`]), letting strong
/// grammatical and homophone preferences overcome noisy unigram/BOS-particle
/// lattice priors (e.g. `になってた` vs `担ってた`, `画像を盗用し`, `表面板`)
/// while preserving lattice reading priors and `100%` adversarial non-pollution.
pub const LM_RERANK_ALPHA: f64 = 280.0;

/// Interpolation weight converting left-context-conditioned LM log-likelihood
/// delta (natural log) into lattice cost units (B3-Ctx). Because the lattice
/// is blind to preceding text and applies a `BOS` boundary prior, a weight
/// closer to Mozc's natural `-500 * ln(p)` scale (`0.7x`) lets strong
/// left-context disambiguation overcome false `BOS` priors while staying well
/// below verbatim work-context (`4,500`) and adaptation/learning (`6,000`).
pub const LM_CTX_RERANK_ALPHA: f64 = 350.0;

/// Natural-log cost scale of Mozc/Soh dictionary unigram costs (`-500 * ln(p)`).
const MOZC_COST_SCALE: f64 = 500.0;

/// Damping weight on the Bayesian same-POS reading-given-surface prior
/// `log P(reading | surface, left, right)` added to surface-only LM log-scores.
/// Half-damped (`0.5`) cancels false heteronym inflation (e.g. `けがし -> 汚し`
/// boosted by `よごし` on `これけがしそう`) while preserving genuine literary
/// context wins (`名誉を汚しそう`) and avoiding CRF feature over-sharpening.
const LM_HETERONYM_PRIOR_GAMMA: f64 = 0.5;

/// Maximum LM log-likelihood drop tolerated when an uncontextualized `M3`
/// session-adaptation or `M4` personal-unigram override (`reading -> surface`,
/// not an explicit `(prev_surface, reading)` pair and not an OOV/ephemeral
/// entry) tries to override the LM-approved baseline in a multi-segment
/// sentence or after an unfinished left-context clause.
///
/// Set to `5.5 nats` (~245x less probable): stops uncontextualized unigrams
/// learned in isolation (e.g. `よんで -> 呼んで`, `おく -> 置く`,
/// `いきたい -> 生きたい`, `こうせき -> 鉱石`) from hijacking clear
/// sentence/clause continuations (`論文も読んでもらっておく？` `-6.27`,
/// `読んでもらって` + `おく？` `-6.14`, `進めて` + `いきたい` `-7.48`,
/// `進めて` + `いきたいです。` `-8.87`, `大きな功績を残す` `-6.31`) while
/// preserving standalone empty-context unigrams, explicit `M4` pairs,
/// OOV/ephemeral terms, and legitimate domain homophones (`>= -4.0 nats`).
const LM_UNIGRAM_OVERRIDE_VETO_NATS: f64 = 5.5;

/// Suspicious context-conditioned log-likelihood drop (`-4.0 nats`, ~55x less
/// probable even with left context) above which an uncontextualized override
/// is re-checked against the stripped clause/context-free baseline to defeat
/// induction-head repetition without adding a second LM pass on normal wins.
const LM_CTX_VETO_SUSPECT_NATS: f64 = 4.0;

/// Tighter suspect threshold (`-2.0 nats`, ~7.4x less probable) used when
/// `left_context` contains a preceding completed sentence before an unfinished
/// current clause (e.g. `進めて生きたいです。進めて`), because cross-sentence
/// induction heads can compress an `-8.9 nat` grammatical drop up to `-3.0 nats`.
const LM_PRECEDING_SENTENCE_VETO_SUSPECT_NATS: f64 = 2.0;

/// Maximum number of out-of-top-K 2-candidate LM sanity checks run when
/// verifying uncontextualized bias overrides per conversion.
const MAX_LM_BIAS_VETO_CHECKS: usize = 2;

/// Maximum LM-penalty cost points a purely passive `B2` work-context term
/// (not `ephemeral`, `M3`, or `M4`) may overcome on top of pre-LM Mozc
/// dictionary rarity compensation when `Soh-LM` scored both paths.
///
/// Allows rare domain homophones (`pre_lm_gap` + up to `~5.1–6.4 nats` of LM
/// preference) to win cleanly while stopping near-tied background words
/// (`ctx="兵器"` against `こうなってたけど平気？` at `+8.46 nats`) from
/// overriding decisive LM semantic/grammatical certainty.
const B2_LM_OVERRIDE_BUDGET: i64 = 2_200;

/// Maximum LM log-likelihood drop tolerated for a purely passive `B2`
/// work-context override that shifts segment POS IDs (e.g. `平気 1931 -> 兵器 1851`).
const LM_B2_CROSS_POS_VETO_NATS: f64 = 7.2;

/// Maximum LM log-likelihood drop tolerated for a purely passive `B2`
/// work-context override that keeps the same segment POS IDs.
const LM_B2_SAME_POS_VETO_NATS: f64 = 8.2;

/// Context-conditioned drop threshold above which a purely passive cross-POS
/// `B2` override is re-checked context-free to defeat induction-head masking
/// (same-POS passive `B2` keeps [`LM_CTX_VETO_SUSPECT_NATS`] so normal
/// same-POS homophones at `-3.0 nats` pay zero extra LM calls).
const LM_B2_CROSS_POS_CTX_SUSPECT_NATS: f64 = 3.0;

/// Total wall-clock LM budget across all stages of a single conversion
/// (primary Stage 4 rerank plus any secondary veto or multi-slot stray-consonant
/// follow-up calls). Primary Stage 4 remains strictly capped at
/// [`LM_RERANK_BUDGET_MS`] (`80 ms`), and each individual secondary call is
/// capped at `min(remaining, LM_RERANK_BUDGET_MS)`, preventing unbounded
/// multi-stage latency while giving slower 4-vCPU hosts headroom for 1 veto
/// check or a 2-slot stray-consonant sentence.
const LM_CONVERSION_DEADLINE_MS: u32 = 200;

/// Minimum remaining milliseconds inside a conversion's
/// [`LM_CONVERSION_DEADLINE_MS`] deadline required to launch a secondary LM call
/// (veto sanity check or follow-up stray-consonant pass).
const MIN_SECONDARY_LM_BUDGET_MS: u32 = 10;

/// Maximum contextual dictionary cost gap above `best_non_emoji` allowed when
/// an uncontextualized single-character hiragana unigram (`M3`/`M4` non-pair)
/// tries to override a segment in a multi-segment sentence (prevents rare
/// single-kanji entries like `す -> 簾` at `+2,506` from hijacking sentences
/// while keeping common 1-char homophones like `気/木`, `目/芽`, `歯/葉`).
const SINGLE_CHAR_UNIGRAM_MAX_COST_GAP: i64 = 2_200;

/// Minimum `conn(r, 。) - conn(r, EOS)` connection-cost gap identifying a
/// clause-final kanji noun (e.g. `使用` +1,791, `仕様` +1,393, `思想` +1,918,
/// `以降` +2,398) that strongly dislikes terminating a Japanese sentence before
/// `。` despite Mozc's query-biased cheap `EOS` transition (`300`).
const UNPUNCTUATED_NOUN_PERIOD_GAP_MIN: i64 = 1_300;

/// Maximum `conn(r, 。) - conn(r, EOS)` connection-cost gap identifying a
/// finite hiragana predicate/auxiliary ending (e.g. `ます` -108, `です` +30,
/// `た` +437, `う` in `しよう`/`行こう` +589, `ない` +839, `そう` +907)
/// that cleanly terminates a Japanese clause while excluding incomplete
/// particles (`に` +2,648, `は` +3,379, `を` +3,409, `の` +12,828).
const UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX: i64 = 1_000;

/// Maximum number of isolated orphaned Hiragana romaji consonants inspected
/// per conversion range by the noisy-channel stray-consonant recovery pass.
/// More than two suggests garbled or non-Japanese input and is left untouched.
const MAX_STRAY_RECOVERIES: usize = 2;

/// Number of top base-ranked clean lattice paths scored alongside the raw
/// surface and counterfactual Latin-slot probes inside a single `K <= 8` LM
/// batch (`up to 3 raw + 2 clean + 3 probes <= 8`).
const STRAY_CLEAN_PATHS: usize = 2;

/// Number of top base-ranked raw lattice paths scored alongside clean paths and
/// counterfactual probes in the single-pass 1-stray fast path (`3 + 2 + 3 = 8`).
const STRAY_RAW_FAST_PATHS: usize = 3;

/// Maximum staggered-QWERTY Euclidean key distance (in key pitches) treated as
/// an accidental adjacent-key motor slip (e.g. `a<->s = 1.00`, `r<->t = 1.00`,
/// `j<->k = 1.00`, `e<->d = 1.03`, `i<->k = 1.03`, `o<->k = 1.25`).
const STRAY_ADJACENT_MAX_DIST: f64 = 1.35;

/// Minimum counterfactual Latin-slot log-likelihood margin (`Δ_slot`, nats)
/// required to promote a stray-consonant deletion when the stray key is a
/// QWERTY neighbor (`d_min <= 1.35`) of an immediately adjacent typed key.
const STRAY_ADJACENT_MIN_NATS: f64 = 13.0;

/// Minimum counterfactual Latin-slot log-likelihood margin (`Δ_slot`, nats)
/// required to promote a stray-consonant deletion when the stray key is not
/// QWERTY-adjacent (`d_min > 1.35`, e.g. cross-hand intra-word slips such as
/// `お願いrします` or `確認しdました`).
const STRAY_NON_ADJACENT_MIN_NATS: f64 = 18.0;

/// A candidate as it appears in a segment's list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedCandidate {
    /// Identifies the candidate inside its list. Assigned in generation
    /// order starting at 1, before ranking, so it is unrelated to the
    /// display position. Hosts must not rely on this numbering (contract
    /// section 4.2); only uniqueness within the list is promised.
    pub id: u64,
    pub surface: String,
    pub source: CandidateSource,
    pub cost: i64,
}

/// One segment of a conversion: a range of the reading, counted in scalar
/// values, and its candidates in display order. Never empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvertedSegment {
    pub range: Range<usize>,
    /// The alphanumeric spelling of the range (typed keys or romaji).
    pub spelling: String,
    pub candidates: Vec<ListedCandidate>,
}

/// A segment of a planned conversion, before its candidates are listed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentPlan {
    /// The scalar values of the reading the segment covers.
    pub range: Range<usize>,
    /// Right id of the word before the segment and left id of the word after
    /// it on the path the conversion shows.
    pub left_context: Option<u16>,
    pub right_context: Option<u16>,
    /// The text the conversion shows for the segment. It is the first
    /// candidate of the segment's list.
    pub shown: String,
    /// False for a range that is too long to search.
    searched: bool,
    /// Clean reading (with recovered stray romaji consonant(s) removed) when
    /// this segment absorbed a stray consonant; `None` for all normal segments.
    clean_reading: Option<String>,
    /// Raw stray-preserving surface over `range` so [`Engine::list`] always
    /// keeps the original conversion immediately reachable at candidate #2.
    raw_fallback: Option<String>,
}

/// How a range of a reading is split into segments and what each segment
/// shows first. The candidate list of a segment is built from the plan when
/// it is needed ([`Engine::list`]); it depends on nothing else, so it is the
/// same whenever it is built.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversionPlan {
    /// Left to right, covering the range without gaps. Empty only for an
    /// empty range.
    pub segments: Vec<SegmentPlan>,
    /// For a ranker that asked for them: the lowest-cost paths over the
    /// range, and the one the plan follows.
    paths: Vec<SentencePath>,
    chosen: usize,
    /// Immutable snapshot of session context/adaptation signals captured when
    /// this plan was created. Keeps lazily listed segments frozen and
    /// consistent with `SegmentPlan::shown`.
    bias: Option<Arc<ConversionBias>>,
}

/// Romaji table, dictionary, candidate generators and ranker. Immutable
/// after creation, so one engine can serve sessions on several threads.
pub struct Engine {
    romaji: RomajiTable,
    dictionary: Dictionary,
    generators: Vec<Box<dyn CandidateGenerator>>,
    ranker: Box<dyn Ranker>,
}

impl Engine {
    /// The engine on the built-in synthetic dictionary. Performs no I/O.
    pub fn new() -> Engine {
        Engine::with_dictionary(Dictionary::builtin())
    }

    /// The same pipeline on another dictionary. Uses [`PairRanker`] when the
    /// dictionary carries a ranking section and [`DictionaryFirstRanker`]
    /// otherwise.
    pub fn with_dictionary(dictionary: Dictionary) -> Engine {
        let ranker: Box<dyn Ranker> = if dictionary.has_ranking() {
            Box::new(PairRanker::new(dictionary.clone()))
        } else {
            Box::new(DictionaryFirstRanker)
        };
        Engine::with_parts(
            dictionary,
            vec![Box::new(LatticeGenerator), Box::new(ScriptFormGenerator)],
            ranker,
        )
    }

    /// An engine with the given generators (asked in order) and ranker. This
    /// is where another generator, such as a later ephemeral vocabulary, or a
    /// different ranker is plugged in.
    pub fn with_parts(
        dictionary: Dictionary,
        generators: Vec<Box<dyn CandidateGenerator>>,
        ranker: Box<dyn Ranker>,
    ) -> Engine {
        Engine {
            romaji: RomajiTable::new(),
            dictionary,
            generators,
            ranker,
        }
    }

    pub fn romaji(&self) -> &RomajiTable {
        &self.romaji
    }

    pub fn dictionary(&self) -> &Dictionary {
        &self.dictionary
    }

    /// The short name of the dictionary this engine runs on.
    pub fn dictionary_label(&self) -> &str {
        self.dictionary.label()
    }

    /// Splits a range of a reading into segments (contract sections 4.5 and
    /// 4.8) without listing their candidates.
    ///
    /// The range is treated as the start of a sentence: the lowest-cost path
    /// from the sentence start to the sentence end is found, and a segment
    /// starts wherever the dictionary's boundary table says so for two
    /// neighbouring words of that path. The text of the path is what each
    /// segment shows.
    ///
    /// A ranker that asks for it gets the best few paths instead of one and
    /// chooses the path that is followed ([`Ranker::choose_sentence`]).
    ///
    /// The plan of an empty range has no segments. A range of more than
    /// [`MAX_READING_CHARS`] scalar values is one segment that shows the
    /// reading.
    pub fn plan(&self, reading: &Reading, range: Range<usize>) -> ConversionPlan {
        self.plan_with(reading, range, None, None)
    }

    /// Like [`Engine::plan`], optionally reranking the top-K base-ranked
    /// whole-sentence paths with a local small language model (M3-B).
    pub fn plan_with_lm(
        &self,
        reading: &Reading,
        range: Range<usize>,
        lm: Option<&dyn SentenceReranker>,
    ) -> ConversionPlan {
        self.plan_with(reading, range, None, lm)
    }

    /// Like [`Engine::plan_with_lm`], optionally extracting an ephemeral work
    /// context (`B2` + `B3-Ctx`) from `context` when `Some` and non-empty.
    /// Stateless and zero-learning: never mutates or persists any state.
    pub fn plan_with_context_and_lm(
        &self,
        reading: &Reading,
        range: Range<usize>,
        context: Option<&str>,
        lm: Option<&dyn SentenceReranker>,
    ) -> ConversionPlan {
        let bias = context.filter(|c| !c.is_empty()).and_then(|ctx| {
            let wc = crate::context::WorkContext::extract(self.dictionary.view(), 1, ctx);
            let empty_adapt = crate::context::AdaptationTable::default();
            let features = if lm.is_some() {
                crate::context::SessionFeatures::WORK_CONTEXT
                    | crate::context::SessionFeatures::LM_RERANK
            } else {
                crate::context::SessionFeatures::WORK_CONTEXT
            };
            ConversionBias::from_session(
                features,
                &wc,
                "",
                &empty_adapt,
                None,
                reading.slice(range.clone()),
            )
            .map(Arc::new)
        });
        self.plan_with(reading, range, bias, lm)
    }

    /// Plans a conversion using an optional frozen snapshot of session work
    /// context and short-term adaptation and an optional whole-sentence
    /// language model reranker. When both are `None`, runs the exact stateless
    /// M2 baseline path.
    pub(crate) fn plan_with(
        &self,
        reading: &Reading,
        range: Range<usize>,
        bias: Option<Arc<ConversionBias>>,
        lm: Option<&dyn SentenceReranker>,
    ) -> ConversionPlan {
        let text = reading.slice(range.clone());
        if text.is_empty() {
            return ConversionPlan::default();
        }
        let view = self.dictionary.view();
        let specials = *view.specials();
        // What is used when the range is not searched, or no path covers it
        // (which a reading cannot cause): one segment that shows the reading.
        let unconverted =
            |searched: bool, saved_bias: Option<Arc<ConversionBias>>| ConversionPlan {
                segments: vec![SegmentPlan {
                    range: range.clone(),
                    left_context: Some(specials.bos_right),
                    right_context: None,
                    shown: text.to_owned(),
                    searched,
                    clean_reading: None,
                    raw_fallback: None,
                }],
                paths: Vec::new(),
                chosen: 0,
                bias: saved_bias,
            };
        if range.len() > MAX_READING_CHARS {
            return unconverted(false, bias);
        }
        let needs = self.ranker.needs();
        let has_ranking_bias = bias
            .as_deref()
            .is_some_and(ConversionBias::has_ranking_bias);
        let want_paths = if has_ranking_bias {
            needs.sentence_paths.max(CONTEXT_PLAN_PATHS)
        } else if lm.is_some() {
            needs.sentence_paths.max(LM_RERANK_TOP_K)
        } else {
            needs.sentence_paths
        };
        let extra_words = bias
            .as_deref()
            .filter(|b| b.has_ranking_bias())
            .map(|b| b.personal_oov_words(view, text, false))
            .unwrap_or_default();
        let lattice = Lattice::build_with_extras(view, text, IndexKind::Reading, &extra_words);
        let forward = lattice.forward(Some(specials.bos_right));
        let sentence_end = Some(specials.eos_left);

        // The path that is followed, as nodes; and, for a ranker, LM reranker,
        // or session bias that wants to choose, the best few paths as words.
        let mut paths: Vec<SentencePath> = Vec::new();
        let mut path_nodes: Vec<Vec<u32>> = Vec::new();
        if want_paths > 0 {
            let margin = match specials.path_cost_margin {
                0 => None,
                margin => Some(i64::from(margin)),
            };
            let mut seen: HashSet<String> = HashSet::new();
            lattice.next_best(&forward, sentence_end, margin, &mut |cost, path| {
                let sentence = sentence_path(&lattice, cost, path);
                if seen.insert(sentence.surface()) {
                    paths.push(sentence);
                    path_nodes.push(path.to_vec());
                }
                paths.len() < want_paths
            });
        }

        let mut chosen_effective_cost = i64::MAX;
        let lm_left_context = bias.as_deref().and_then(ConversionBias::lm_left_context);
        // Single-pass `K <= 8` fast path for the common 1-stray-consonant case
        // without ranking bias (`3 raw + 2 clean + 3 counterfactual probes <= 8`):
        // runs both raw LM reranking and counterfactual stray recovery in ONE
        // single LM forward pass (~20 ms, matching normal Japanese latency).
        if let Some(reranker) = lm {
            if !has_ranking_bias && reading.has_stray_romaji() && !paths.is_empty() {
                let stray_list = reading.stray_romaji_in(range.clone());
                if stray_list.len() == 1 {
                    let sentence_req = SentenceRequest {
                        reading: text,
                        paths: &paths,
                    };
                    let mut base_costs = self.ranker.sentence_costs(&sentence_req);
                    if base_costs.len() != paths.len() {
                        base_costs = paths.iter().map(|path| path.cost).collect();
                    }
                    if let Some(plan) = self.plan_single_stray_single_pass(
                        reading,
                        range.clone(),
                        &paths,
                        &path_nodes,
                        &base_costs,
                        &lattice,
                        stray_list[0],
                        bias.clone(),
                        reranker,
                        lm_left_context,
                    ) {
                        return plan;
                    }
                }
            }
        }

        let mut lm_outcome = LmRerankOutcome::Skipped;
        let mut factorized_override: Option<FactorizedOverride> = None;
        let mut lm_veto_checks = 0usize;
        let mut lm_veto_timed_out = false;
        let mut lm_vetoed_surfaces: Vec<String> = Vec::new();
        let mut lm_deadline =
            Instant::now() + Duration::from_millis(u64::from(LM_CONVERSION_DEADLINE_MS));
        let chosen = if paths.is_empty() {
            0
        } else if bias.is_some() || lm.is_some() {
            let sentence_req = SentenceRequest {
                reading: text,
                paths: &paths,
            };
            let mut base_costs = self.ranker.sentence_costs(&sentence_req);
            let valid_costs = base_costs.len() == paths.len();
            if !valid_costs && lm.is_some() {
                base_costs = paths.iter().map(|path| path.cost).collect();
            }
            let pre_lm_costs = base_costs.clone();
            if let Some(reranker) = lm {
                lm_deadline =
                    Instant::now() + Duration::from_millis(u64::from(LM_CONVERSION_DEADLINE_MS));
                let (outcome, fact) = apply_lm_rerank_factorized(
                    view,
                    &mut base_costs,
                    &paths,
                    reranker,
                    lm_left_context,
                    true,
                );
                lm_outcome = outcome;
                factorized_override = fact;
                if matches!(lm_outcome, LmRerankOutcome::TimedOut) {
                    lm_veto_timed_out = true;
                }
            }
            let base_chosen = if base_costs.len() == paths.len() {
                base_costs
                    .iter()
                    .enumerate()
                    .min_by_key(|&(idx, &cost)| (cost, idx))
                    .map_or(0, |(idx, _)| idx)
            } else {
                let choice = self.ranker.choose_sentence(&sentence_req);
                if choice < paths.len() {
                    choice
                } else {
                    0
                }
            };
            if let Some(active_bias) = bias.as_deref().filter(|b| b.has_ranking_bias()) {
                let base_spans = segment_reading_spans(text, &paths[base_chosen]);
                let base_transitions = base_right_transitions(view, text, &paths[base_chosen]);
                let lm_scores_ref = match &lm_outcome {
                    LmRerankOutcome::Scored { scores, .. } => Some(scores.as_slice()),
                    _ => None,
                };
                let mut scored: Vec<(i64, usize, bool)> = paths
                    .iter()
                    .enumerate()
                    .map(|(index, path)| {
                        let base = base_costs.get(index).copied().unwrap_or(path.cost);
                        let breakdown = active_bias.sentence_bonus_breakdown(
                            view,
                            text,
                            &paths[base_chosen],
                            path,
                            &base_spans,
                            &base_transitions,
                        );
                        let is_passive_b2_only =
                            breakdown.b2_passive > 0 && breakdown.explicit_or_ephemeral == 0;
                        let both_lm_scored = lm_scores_ref.is_some_and(|scores| {
                            scores.get(base_chosen).copied().flatten().is_some()
                                && scores.get(index).copied().flatten().is_some()
                        });
                        let extra = if index != base_chosen && is_passive_b2_only && both_lm_scored
                        {
                            let pre_lm_gap = pre_lm_costs
                                .get(index)
                                .copied()
                                .unwrap_or(path.cost)
                                .saturating_sub(
                                    pre_lm_costs
                                        .get(base_chosen)
                                        .copied()
                                        .unwrap_or(paths[base_chosen].cost),
                                )
                                .max(0);
                            breakdown
                                .b2_passive
                                .min(pre_lm_gap.saturating_add(B2_LM_OVERRIDE_BUDGET))
                        } else {
                            breakdown.total
                        };
                        (base.saturating_sub(extra), index, is_passive_b2_only)
                    })
                    .collect();
                scored.sort_by_key(|&(effective, index, _)| (effective, index));
                let mut best_index = base_chosen;
                let clause_left_ctx = current_clause_left_context(lm_left_context);
                if let (
                    Some(reranker),
                    LmRerankOutcome::Scored {
                        ref scores,
                        virtual_period,
                    },
                ) = (lm, &lm_outcome)
                {
                    if paths[base_chosen].segments.len() >= 2 || clause_left_ctx.is_some() {
                        let mut base_surface_cache: Option<(String, f64)> = None;
                        let recheck_ctx = veto_recheck_left_context(
                            paths[base_chosen].segments.len(),
                            lm_left_context,
                            clause_left_ctx,
                        );
                        for (effective, idx, is_passive_b2_only) in scored {
                            if idx == base_chosen {
                                chosen_effective_cost = effective;
                                best_index = idx;
                                break;
                            }
                            if active_bias.path_has_contextualized_override(
                                view,
                                text,
                                &paths[base_chosen],
                                &paths[idx],
                            ) {
                                chosen_effective_cost = effective;
                                best_index = idx;
                                break;
                            }
                            let left_ctx_active = lm_left_context.is_some_and(|c| !c.is_empty());
                            let cross_pos = is_passive_b2_only
                                && path_changes_segment_pos(&paths[base_chosen], &paths[idx]);
                            let veto_nats = if is_passive_b2_only {
                                if cross_pos {
                                    LM_B2_CROSS_POS_VETO_NATS
                                } else {
                                    LM_B2_SAME_POS_VETO_NATS
                                }
                            } else {
                                LM_UNIGRAM_OVERRIDE_VETO_NATS
                            };
                            let has_preceding_sentence = recheck_ctx.is_some()
                                && recheck_ctx != lm_left_context.map(str::trim);
                            let suspect_nats = if has_preceding_sentence {
                                LM_PRECEDING_SENTENCE_VETO_SUSPECT_NATS
                            } else if is_passive_b2_only && cross_pos {
                                LM_B2_CROSS_POS_CTX_SUSPECT_NATS
                            } else {
                                LM_CTX_VETO_SUSPECT_NATS
                            };
                            let cached_delta = match (
                                scores.get(base_chosen).copied().flatten(),
                                scores.get(idx).copied().flatten(),
                            ) {
                                (Some(s_base), Some(s_cand)) => Some(s_cand - s_base),
                                _ => None,
                            };
                            let vetoed = match cached_delta {
                                Some(delta) if delta < -veto_nats => true,
                                Some(delta)
                                    if !left_ctx_active
                                        || delta >= -suspect_nats
                                        || recheck_ctx == lm_left_context.map(str::trim) =>
                                {
                                    false
                                }
                                // Either the candidate was outside top-K or a context-conditioned
                                // score dropped below `-suspect_nats`, where a stronger LM's
                                // induction head can mask a grammatical break (`沿う感じましたか？`,
                                // `こうなってたけど兵器？`, or previous-sentence `進めて生きたいです。`
                                // followed by `進めて` + `いきたいです。`).
                                // First-time evaluation of an unscored M3/M4 unigram override
                                // (`cached_delta.is_none() && !is_passive_b2_only`) preserves the
                                // active unfinished clause (`clause_left_ctx`); suspect re-checks
                                // and passive-B2 out-of-top-K checks use `recheck_ctx`.
                                _ => {
                                    if lm_veto_timed_out {
                                        false
                                    } else if lm_veto_checks >= MAX_LM_BIAS_VETO_CHECKS {
                                        true
                                    } else if let Some(budget_ms) =
                                        remaining_secondary_budget_ms(lm_deadline)
                                    {
                                        lm_veto_checks += 1;
                                        let (base_surf, base_prior) = base_surface_cache
                                            .get_or_insert_with(|| {
                                                let mut s = paths[base_chosen].surface();
                                                if virtual_period.is_some() {
                                                    s.push('。');
                                                }
                                                (
                                                    s,
                                                    heteronym_log_reading_prior(
                                                        view,
                                                        &paths[base_chosen],
                                                    ),
                                                )
                                            });
                                        let mut cand_surf = paths[idx].surface();
                                        if virtual_period.is_some() {
                                            cand_surf.push('。');
                                        }
                                        let cand_prior =
                                            heteronym_log_reading_prior(view, &paths[idx]);
                                        let eval_ctx =
                                            if cached_delta.is_none() && !is_passive_b2_only {
                                                clause_left_ctx
                                            } else {
                                                recheck_ctx
                                            };
                                        match lm_check_override_with_threshold(
                                            reranker,
                                            eval_ctx,
                                            base_surf,
                                            &cand_surf,
                                            *base_prior,
                                            cand_prior,
                                            veto_nats,
                                            budget_ms,
                                        ) {
                                            LmVetoCheck::Veto => true,
                                            LmVetoCheck::Allow => false,
                                            LmVetoCheck::TimedOut => {
                                                lm_veto_timed_out = true;
                                                false
                                            }
                                        }
                                    } else {
                                        lm_veto_timed_out = true;
                                        false
                                    }
                                }
                            };
                            if !vetoed {
                                chosen_effective_cost = effective;
                                best_index = idx;
                                break;
                            }
                            lm_vetoed_surfaces.push(paths[idx].surface());
                        }
                    } else if let Some(&(effective, idx, _)) = scored.first() {
                        chosen_effective_cost = effective;
                        best_index = idx;
                    }
                } else if let Some(&(effective, idx, _)) = scored.first() {
                    chosen_effective_cost = effective;
                    best_index = idx;
                }
                if best_index != base_chosen {
                    // Preserve explicit B2/M3/M4 whole-sentence bias override.
                    factorized_override = None;
                }
                best_index
            } else {
                base_chosen
            }
        } else {
            let choice = self.ranker.choose_sentence(&SentenceRequest {
                reading: text,
                paths: &paths,
            });
            if choice < paths.len() {
                choice
            } else {
                0
            }
        };

        // If the entire reading matches an ephemeral vocabulary entry whose
        // effective cost beats the best lattice path, plan it as one segment
        // showing that ephemeral surface.
        if let Some(active_bias) = bias.as_deref() {
            if let Some(ephemeral) = active_bias.ephemeral_for(text) {
                let eph_bonus =
                    active_bias.segment_bonus(None, text, &ephemeral.surface, &[], true);
                let eph_cost = EPHEMERAL_CANDIDATE_COST.saturating_sub(eph_bonus);
                if eph_cost < chosen_effective_cost {
                    return ConversionPlan {
                        segments: vec![SegmentPlan {
                            range: range.clone(),
                            left_context: Some(specials.bos_right),
                            right_context: Some(specials.eos_left),
                            shown: ephemeral.surface.clone(),
                            searched: true,
                            clean_reading: None,
                            raw_fallback: None,
                        }],
                        paths: Vec::new(),
                        chosen: 0,
                        bias,
                    };
                }
            }
        }

        let effective_path_idx = factorized_override
            .as_ref()
            .map_or(chosen, |ov| ov.base_path_idx);
        let best;
        let path: &[u32] = match path_nodes.get(effective_path_idx) {
            Some(path) => path,
            None => match lattice.best_path(&forward, sentence_end) {
                Some(path) => {
                    best = path;
                    &best
                }
                None => return unconverted(true, bias),
            },
        };

        let mut segments = Vec::new();
        let mut seg_lattice_costs = Vec::new();
        let mut seg_last_right_ids = Vec::new();
        let mut segment_start = 0usize;
        let mut left_context = Some(specials.bos_right);
        let mut prev_right = specials.bos_right;
        let mut seg_cost = 0i64;
        let mut shown = String::new();
        let mut nodes = path
            .iter()
            .filter_map(|&index| lattice.node(index))
            .peekable();
        while let Some(node) = nodes.next() {
            seg_cost = seg_cost
                .saturating_add(i64::from(view.connection(prev_right, node.left)))
                .saturating_add(i64::from(node.cost));
            prev_right = node.right;
            lattice.write_output(node, &mut shown);
            let next = nodes.peek().copied();
            if next.is_some_and(|next| !lattice.is_boundary(node, next)) {
                continue;
            }
            let right_id = next.map_or(specials.eos_left, |next| next.left);
            let full_seg_cost =
                seg_cost.saturating_add(i64::from(view.connection(node.right, right_id)));
            segments.push(SegmentPlan {
                range: range.start + segment_start..range.start + node.end,
                left_context,
                right_context: Some(right_id),
                shown: std::mem::take(&mut shown),
                searched: true,
                clean_reading: None,
                raw_fallback: None,
            });
            seg_lattice_costs.push(full_seg_cost);
            seg_last_right_ids.push(node.right);
            segment_start = node.end;
            left_context = Some(node.right);
            seg_cost = 0;
        }
        if segment_start != lattice.len() || segments.is_empty() {
            // Cannot happen with a path that covers the text; never return
            // segments that lose part of the reading.
            return unconverted(true, bias);
        }

        let used_factorized = if let Some(ref ov) = factorized_override {
            let mut applied = false;
            for (seg_idx, alt_surface) in &ov.replacements {
                if let Some(seg) = segments.get_mut(*seg_idx) {
                    seg.shown = alt_surface.clone();
                    applied = true;
                }
            }
            applied
        } else {
            false
        };

        // Per-segment promotion for an ephemeral entry, a long-tail adapted
        // entry, or a long-tail personal-learning entry whose reading equals a
        // planned segment's reading even when it fell outside the top-N lattice
        // paths.
        if let Some(active_bias) = bias.as_deref().filter(|b| b.has_ranking_bias()) {
            let chosen_path = paths.get(effective_path_idx);
            let clause_left_ctx = current_clause_left_context(lm_left_context);
            let veto_reranker = lm.filter(|_| segments.len() >= 2 || clause_left_ctx.is_some());
            let mut prev_shown: Option<String> = None;
            for seg_idx in 0..segments.len() {
                let seg_range = segments[seg_idx].range.clone();
                let seg_left_ctx = segments[seg_idx].left_context;
                let seg_right_ctx = segments[seg_idx].right_context;
                let seg_reading = reading.slice(seg_range);
                let prev = prev_shown.as_deref();
                let base_right_conn = seg_right_ctx
                    .filter(|&right_id| right_id != specials.eos_left)
                    .and_then(|right_id| {
                        seg_last_right_ids
                            .get(seg_idx)
                            .map(|&last_right| i64::from(view.connection(last_right, right_id)))
                    });
                let base_particle_guard = seg_right_ctx
                    .is_some_and(|right_id| right_id != specials.eos_left)
                    && segments[seg_idx].shown == seg_reading
                    && is_single_char_particle(seg_reading);
                let is_multi_segment = segments.len() >= 2;
                if let Some(adapted) = active_bias.adapted_surface(seg_reading) {
                    if segments[seg_idx].shown != adapted
                        && !base_particle_guard
                        && is_plausible_override(
                            view,
                            active_bias,
                            prev,
                            seg_reading,
                            adapted,
                            ADAPTATION_BONUS,
                            seg_left_ctx,
                            seg_right_ctx,
                            base_right_conn,
                            true,
                            is_multi_segment,
                        )
                        && !segment_override_vetoed_by_lm(
                            veto_reranker,
                            view,
                            prev,
                            lm_left_context,
                            active_bias,
                            &segments,
                            seg_idx,
                            seg_reading,
                            adapted,
                            lm_deadline,
                            &lm_vetoed_surfaces,
                            &mut lm_veto_checks,
                            &mut lm_veto_timed_out,
                        )
                    {
                        segments[seg_idx].shown = adapted.to_owned();
                        prev_shown = Some(segments[seg_idx].shown.clone());
                        continue;
                    }
                }
                if let Some((preferred, max_bonus, is_pair)) =
                    active_bias.personal_preferred(prev, seg_reading)
                {
                    if segments[seg_idx].shown != preferred
                        && (is_pair || !base_particle_guard)
                        && active_bias.adapted_surface(seg_reading)
                            != Some(segments[seg_idx].shown.as_str())
                        && is_plausible_override(
                            view,
                            active_bias,
                            prev,
                            seg_reading,
                            preferred,
                            max_bonus,
                            seg_left_ctx,
                            seg_right_ctx,
                            base_right_conn,
                            !is_pair,
                            is_multi_segment,
                        )
                        && (is_pair
                            || !segment_override_vetoed_by_lm(
                                veto_reranker,
                                view,
                                prev,
                                lm_left_context,
                                active_bias,
                                &segments,
                                seg_idx,
                                seg_reading,
                                preferred,
                                lm_deadline,
                                &lm_vetoed_surfaces,
                                &mut lm_veto_checks,
                                &mut lm_veto_timed_out,
                            ))
                    {
                        segments[seg_idx].shown = preferred.to_owned();
                        prev_shown = Some(segments[seg_idx].shown.clone());
                        continue;
                    }
                }
                if let Some(ephemeral) = active_bias.ephemeral_for(seg_reading) {
                    if segments[seg_idx].shown != ephemeral.surface
                        && active_bias.adapted_surface(seg_reading)
                            != Some(segments[seg_idx].shown.as_str())
                    {
                        let seg_words = chosen_path
                            .and_then(|p| {
                                p.segments.get(seg_idx).and_then(|r| p.words.get(r.clone()))
                            })
                            .unwrap_or(&[]);
                        let seg_bonus = active_bias.segment_bonus(
                            prev,
                            seg_reading,
                            &segments[seg_idx].shown,
                            seg_words,
                            true,
                        );
                        let seg_base_cost =
                            seg_lattice_costs.get(seg_idx).copied().unwrap_or(i64::MAX);
                        let seg_effective_cost = seg_base_cost.saturating_sub(seg_bonus);
                        let eph_bonus = active_bias.segment_bonus(
                            prev,
                            seg_reading,
                            &ephemeral.surface,
                            &[],
                            true,
                        );
                        let eph_cost = EPHEMERAL_CANDIDATE_COST.saturating_sub(eph_bonus);
                        if eph_cost < seg_effective_cost {
                            segments[seg_idx].shown = ephemeral.surface.clone();
                        }
                    }
                }
                prev_shown = Some(segments[seg_idx].shown.clone());
            }
        }

        if let Some(reranker) = lm {
            if !lm_veto_timed_out && reading.has_stray_romaji() {
                if let Some(recovered_segments) = self.try_recover_stray_consonants(
                    reading,
                    range,
                    &segments,
                    path,
                    &lattice,
                    bias.as_deref(),
                    reranker,
                    lm_left_context,
                    lm_deadline,
                ) {
                    return ConversionPlan {
                        segments: recovered_segments,
                        paths: Vec::new(),
                        chosen: 0,
                        bias,
                    };
                }
            }
        }

        ConversionPlan {
            segments,
            paths: if used_factorized { Vec::new() } else { paths },
            chosen: if used_factorized { 0 } else { chosen },
            bias,
        }
    }

    /// Evaluates isolated orphaned Hiragana romaji consonants inside `range`
    /// using a counterfactual Latin-slot likelihood test against the local LM.
    ///
    /// Returns `Some(segments)` covering `range` without gaps when at least one
    /// stray consonant passes the two-tier QWERTY-motor + LM gate; returns
    /// `None` (zero mutation) otherwise or on timeout.
    #[allow(clippy::too_many_arguments)]
    fn try_recover_stray_consonants(
        &self,
        reading: &Reading,
        range: Range<usize>,
        raw_segments: &[SegmentPlan],
        raw_path: &[u32],
        raw_lattice: &Lattice<'_>,
        bias: Option<&ConversionBias>,
        reranker: &dyn SentenceReranker,
        lm_left_context: Option<&str>,
        lm_deadline: Instant,
    ) -> Option<Vec<SegmentPlan>> {
        let stray_list = reading.stray_romaji_in(range.clone());
        if stray_list.is_empty() || stray_list.len() > MAX_STRAY_RECOVERIES {
            return None;
        }
        let view = self.dictionary.view();
        let specials = *view.specials();
        let raw_text = reading.slice(range.clone());
        let raw_len = range.len();

        let mut working_chars: Vec<(usize, char)> = raw_text.chars().enumerate().collect();
        if working_chars.len() != raw_len {
            return None;
        }
        let mut working_surface: String =
            raw_segments.iter().map(|seg| seg.shown.as_str()).collect();
        let mut working_clean_state: Option<(String, Vec<u32>, Vec<SegmentPlan>)> = None;
        let mut approved: Vec<(usize, bool)> = Vec::new();
        let alpha = if lm_left_context.is_some_and(|c| !c.is_empty()) {
            LM_CTX_RERANK_ALPHA
        } else {
            LM_RERANK_ALPHA
        };

        for stray in stray_list.into_iter().rev() {
            let Some(working_pos) = working_chars
                .iter()
                .position(|&(raw_i, _)| raw_i == stray.local_idx)
            else {
                continue;
            };
            let stray_byte_offset = match &working_clean_state {
                None => find_literal_stray_byte_offset(
                    raw_segments,
                    raw_path,
                    raw_lattice,
                    range.start,
                    working_pos,
                    stray.ch,
                ),
                Some((ref w_text, ref w_path, ref w_segs)) => {
                    let w_lattice = Lattice::build(view, w_text, IndexKind::Reading);
                    find_literal_stray_byte_offset(
                        w_segs,
                        w_path,
                        &w_lattice,
                        0,
                        working_pos,
                        stray.ch,
                    )
                }
            };
            let Some(byte_offset) = stray_byte_offset else {
                continue;
            };
            let (d_prev, d_next) = stray_neighbor_distances(&stray);
            let d_min = d_prev.min(d_next);
            let threshold = if d_min <= STRAY_ADJACENT_MAX_DIST {
                STRAY_ADJACENT_MIN_NATS
            } else {
                STRAY_NON_ADJACENT_MIN_NATS
            };

            let cand_text: String = working_chars
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != working_pos)
                .map(|(_, &(_, c))| c)
                .collect();
            if cand_text.is_empty() {
                continue;
            }
            let cand_lattice = Lattice::build(view, &cand_text, IndexKind::Reading);
            let cand_forward = cand_lattice.forward(Some(specials.bos_right));
            let sentence_end = Some(specials.eos_left);

            let want_clean = self.ranker.needs().sentence_paths.max(STRAY_CLEAN_PATHS);
            let mut cand_paths: Vec<SentencePath> = Vec::new();
            let mut cand_path_nodes: Vec<Vec<u32>> = Vec::new();
            let margin = match specials.path_cost_margin {
                0 => None,
                m => Some(i64::from(m)),
            };
            let mut seen: HashSet<String> = HashSet::new();
            cand_lattice.next_best(&cand_forward, sentence_end, margin, &mut |cost, path| {
                let sentence = sentence_path(&cand_lattice, cost, path);
                if seen.insert(sentence.surface()) {
                    cand_paths.push(sentence);
                    cand_path_nodes.push(path.to_vec());
                }
                cand_paths.len() < want_clean
            });
            if cand_paths.is_empty() {
                continue;
            }
            let cand_req = SentenceRequest {
                reading: &cand_text,
                paths: &cand_paths,
            };
            let mut cand_base_costs = self.ranker.sentence_costs(&cand_req);
            if cand_base_costs.len() != cand_paths.len() {
                cand_base_costs = cand_paths.iter().map(|p| p.cost).collect();
            }
            let mut cand_order: Vec<usize> = (0..cand_paths.len()).collect();
            cand_order.sort_by_key(|&idx| (cand_base_costs[idx], idx));
            let n_clean = cand_order.len().min(STRAY_CLEAN_PATHS);
            let top_clean = &cand_order[..n_clean];

            // Build deduplicated single-batch LM inputs (strictly <= 8):
            // up to 4 clean lattice paths + 1 raw surface + up to 3
            // counterfactual Latin-slot probes (`upper(c)`, `'A'`, `'X'`).
            let mut batch: Vec<String> = Vec::with_capacity(LM_RERANK_TOP_K);
            let mut push_unique = |s: String| -> usize {
                if let Some(pos) = batch.iter().position(|existing| existing == &s) {
                    pos
                } else {
                    batch.push(s);
                    batch.len() - 1
                }
            };
            let clean_batch_indices: Vec<usize> = top_clean
                .iter()
                .map(|&idx| push_unique(cand_paths[idx].surface()))
                .collect();
            let raw_batch_idx = push_unique(working_surface.clone());
            let mut keep_batch_indices = vec![raw_batch_idx];
            for probe_char in [stray.ch.to_ascii_uppercase(), 'A', 'X'] {
                let mut probe = String::with_capacity(working_surface.len());
                probe.push_str(&working_surface[..byte_offset]);
                probe.push(probe_char);
                probe.push_str(&working_surface[byte_offset + 1..]);
                let idx = push_unique(probe);
                if !keep_batch_indices.contains(&idx) {
                    keep_batch_indices.push(idx);
                }
            }

            let Some(budget_ms) = remaining_secondary_budget_ms(lm_deadline) else {
                break;
            };
            let batch_refs: Vec<&str> = batch.iter().map(String::as_str).collect();
            let scores = match lm_left_context {
                Some(ctx) if !ctx.is_empty() => {
                    reranker.score_candidates_with_context(ctx, &batch_refs, budget_ms)
                }
                _ => reranker.score_candidates(&batch_refs, budget_ms),
            };
            let Some(scores) = scores else {
                // Timeout: fail closed and stop further LM work in this pass.
                break;
            };
            if scores.len() != batch.len() || !scores.iter().all(|s| s.is_finite()) {
                break;
            }

            let clean_adjusted: Vec<f64> = top_clean
                .iter()
                .zip(clean_batch_indices.iter())
                .map(|(&path_idx, &b_idx)| {
                    f64::from(scores[b_idx])
                        + LM_HETERONYM_PRIOR_GAMMA
                            * heteronym_log_reading_prior(view, &cand_paths[path_idx])
                })
                .collect();
            let max_clean = clean_adjusted
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut best_clean_rank = 0usize;
            let mut best_clean_cost = i64::MAX;
            for (rank, (&path_idx, &adj_score)) in
                top_clean.iter().zip(clean_adjusted.iter()).enumerate()
            {
                let diff = (max_clean - adj_score).max(0.0);
                let scaled = (diff * alpha).round();
                let penalty = if scaled >= i64::MAX as f64 {
                    i64::MAX
                } else {
                    scaled as i64
                };
                let eff = cand_base_costs[path_idx].saturating_add(penalty);
                if eff < best_clean_cost {
                    best_clean_cost = eff;
                    best_clean_rank = rank;
                }
            }

            let s_clean = clean_adjusted[best_clean_rank];
            let best_keep = keep_batch_indices
                .iter()
                .map(|&b_idx| f64::from(scores[b_idx]))
                .fold(f64::NEG_INFINITY, f64::max);
            let delta_slot = s_clean - best_keep;
            if delta_slot < threshold {
                continue;
            }

            let winning_path_idx = top_clean[best_clean_rank];
            let winning_nodes = cand_path_nodes[winning_path_idx].clone();
            let Some(clean_segs) = build_plain_segments(&cand_lattice, &winning_nodes, 0, view)
            else {
                continue;
            };
            approved.push((stray.local_idx, d_prev <= d_next));
            working_chars.remove(working_pos);
            working_surface = clean_segs.iter().map(|s| s.shown.as_str()).collect();
            working_clean_state = Some((cand_text, winning_nodes, clean_segs));
        }

        if approved.is_empty() {
            return None;
        }
        let (final_clean_text, _final_nodes, clean_segments) = working_clean_state?;
        if clean_segments.is_empty() {
            return None;
        }
        let clean_len = working_chars.len();
        let clean_to_raw: Vec<usize> = working_chars.iter().map(|&(raw_i, _)| raw_i).collect();
        let attach_left_by_raw: HashMap<usize, bool> = approved.into_iter().collect();

        // Map clean segment boundaries back onto `0..=raw_len` without gaps.
        let m = clean_segments.len();
        let mut boundaries: Vec<usize> = Vec::with_capacity(m + 1);
        boundaries.push(0);
        for k in 1..m {
            let prev_end = clean_segments[k - 1].range.end;
            let next_start = clean_segments[k].range.start;
            if prev_end == 0 || prev_end != next_start || next_start >= clean_len {
                return None;
            }
            let left_raw_end = clean_to_raw[prev_end - 1] + 1;
            let right_raw_start = clean_to_raw[next_start];
            let boundary = if left_raw_end == right_raw_start {
                left_raw_end
            } else {
                // One approved stray consonant sits strictly between segment
                // `k - 1` and segment `k`; attach it to whichever side was
                // closer on QWERTY (defaulting to left).
                let attach_left = attach_left_by_raw
                    .get(&left_raw_end)
                    .copied()
                    .unwrap_or(true);
                if attach_left {
                    right_raw_start
                } else {
                    left_raw_end
                }
            };
            boundaries.push(boundary);
        }
        boundaries.push(raw_len);

        let clean_char_offsets: Vec<usize> = final_clean_text
            .char_indices()
            .map(|(byte_idx, _)| byte_idx)
            .chain(std::iter::once(final_clean_text.len()))
            .collect();

        let mut mapped_segments: Vec<SegmentPlan> = Vec::with_capacity(m);
        for (k, clean_seg) in clean_segments.into_iter().enumerate() {
            let raw_start = boundaries[k];
            let raw_end = boundaries[k + 1];
            if raw_start >= raw_end {
                return None;
            }
            let raw_seg_range = (range.start + raw_start)..(range.start + raw_end);
            let absorbed_stray = (raw_end - raw_start) > clean_seg.range.len();
            let (clean_reading, raw_fallback) = if absorbed_stray {
                let c_from = *clean_char_offsets.get(clean_seg.range.start)?;
                let c_to = *clean_char_offsets.get(clean_seg.range.end)?;
                let clean_slice = final_clean_text.get(c_from..c_to)?.to_owned();
                let raw_slice = reading.slice(raw_seg_range.clone());
                let fallback = self.best_surface_for_span(
                    raw_slice,
                    clean_seg.left_context,
                    clean_seg.right_context,
                );
                (Some(clean_slice), Some(fallback))
            } else {
                (None, None)
            };
            mapped_segments.push(SegmentPlan {
                range: raw_seg_range,
                left_context: clean_seg.left_context,
                right_context: clean_seg.right_context,
                shown: clean_seg.shown,
                searched: true,
                clean_reading,
                raw_fallback,
            });
        }

        // Preserve any non-stray ephemeral / adaptation / personal-learning
        // exact-reading preference on unaffected segments of the same sentence.
        if let Some(active_bias) = bias.filter(|b| b.has_ranking_bias()) {
            let is_multi_segment = mapped_segments.len() >= 2;
            let mut prev_shown: Option<String> = None;
            for seg in &mut mapped_segments {
                if seg.clean_reading.is_none() {
                    let seg_reading = reading.slice(seg.range.clone());
                    let prev = prev_shown.as_deref();
                    let base_particle_guard = seg
                        .right_context
                        .is_some_and(|right_id| right_id != specials.eos_left)
                        && seg.shown == seg_reading
                        && is_single_char_particle(seg_reading);
                    if let Some(adapted) = active_bias.adapted_surface(seg_reading) {
                        if seg.shown != adapted
                            && !base_particle_guard
                            && is_plausible_override(
                                view,
                                active_bias,
                                prev,
                                seg_reading,
                                adapted,
                                ADAPTATION_BONUS,
                                seg.left_context,
                                seg.right_context,
                                None,
                                true,
                                is_multi_segment,
                            )
                        {
                            seg.shown = adapted.to_owned();
                        }
                    } else if let Some((preferred, max_bonus, is_pair)) =
                        active_bias.personal_preferred(prev, seg_reading)
                    {
                        if seg.shown != preferred
                            && (is_pair || !base_particle_guard)
                            && is_plausible_override(
                                view,
                                active_bias,
                                prev,
                                seg_reading,
                                preferred,
                                max_bonus,
                                seg.left_context,
                                seg.right_context,
                                None,
                                !is_pair,
                                is_multi_segment,
                            )
                        {
                            seg.shown = preferred.to_owned();
                        }
                    } else if let Some(ephemeral) = active_bias.ephemeral_for(seg_reading) {
                        if seg.shown != ephemeral.surface && !base_particle_guard {
                            let eph_bonus = active_bias.segment_bonus(
                                prev,
                                seg_reading,
                                &ephemeral.surface,
                                &[],
                                true,
                            );
                            let eph_cost = EPHEMERAL_CANDIDATE_COST.saturating_sub(eph_bonus);
                            let seg_cost = self.best_cost_for_span(
                                seg_reading,
                                seg.left_context,
                                seg.right_context,
                            );
                            if eph_cost < seg_cost {
                                seg.shown = ephemeral.surface.clone();
                            }
                        }
                    }
                }
                prev_shown = Some(seg.shown.clone());
            }
        }

        Some(mapped_segments)
    }

    /// Single-pass `K <= 8` fast path for the common 1-stray-consonant case
    /// without ranking bias: scores up to 3 raw paths, 2 clean paths, and 3
    /// counterfactual Latin-slot probes (`upper`, `'A'`, `'X'`) in ONE single
    /// `score_candidates` call (~20 ms), returning either the recovered clean
    /// [`ConversionPlan`] or the LM-reranked raw [`ConversionPlan`].
    #[allow(clippy::too_many_arguments)]
    fn plan_single_stray_single_pass(
        &self,
        reading: &Reading,
        range: Range<usize>,
        raw_paths: &[SentencePath],
        raw_path_nodes: &[Vec<u32>],
        raw_base_costs: &[i64],
        raw_lattice: &Lattice<'_>,
        stray: StrayRomaji,
        bias: Option<Arc<ConversionBias>>,
        reranker: &dyn SentenceReranker,
        lm_left_context: Option<&str>,
    ) -> Option<ConversionPlan> {
        let view = self.dictionary.view();
        let specials = *view.specials();
        let raw_text = reading.slice(range.clone());
        let raw_len = range.len();

        let mut raw_order: Vec<usize> = (0..raw_paths.len()).collect();
        raw_order.sort_by_key(|&idx| (raw_base_costs[idx], idx));
        let n_raw = raw_order.len().min(STRAY_RAW_FAST_PATHS);
        let top_raw = &raw_order[..n_raw];
        let raw0_idx = top_raw[0];
        let raw0_nodes = raw_path_nodes.get(raw0_idx)?;
        let raw0_segs = build_plain_segments(raw_lattice, raw0_nodes, range.start, view)?;
        let raw0_surface: String = raw0_segs.iter().map(|s| s.shown.as_str()).collect();
        let raw0_byte_offset = find_literal_stray_byte_offset(
            &raw0_segs,
            raw0_nodes,
            raw_lattice,
            range.start,
            stray.local_idx,
            stray.ch,
        )?;

        let cand_text: String = raw_text
            .chars()
            .enumerate()
            .filter(|&(i, _)| i != stray.local_idx)
            .map(|(_, c)| c)
            .collect();
        if cand_text.is_empty() {
            return None;
        }
        let cand_lattice = Lattice::build(view, &cand_text, IndexKind::Reading);
        let cand_forward = cand_lattice.forward(Some(specials.bos_right));
        let sentence_end = Some(specials.eos_left);
        let want_clean = self.ranker.needs().sentence_paths.max(STRAY_CLEAN_PATHS);
        let mut cand_paths: Vec<SentencePath> = Vec::new();
        let mut cand_path_nodes: Vec<Vec<u32>> = Vec::new();
        let margin = match specials.path_cost_margin {
            0 => None,
            m => Some(i64::from(m)),
        };
        let mut seen: HashSet<String> = HashSet::new();
        cand_lattice.next_best(&cand_forward, sentence_end, margin, &mut |cost, path| {
            let sentence = sentence_path(&cand_lattice, cost, path);
            if seen.insert(sentence.surface()) {
                cand_paths.push(sentence);
                cand_path_nodes.push(path.to_vec());
            }
            cand_paths.len() < want_clean
        });
        if cand_paths.is_empty() {
            return None;
        }
        let cand_req = SentenceRequest {
            reading: &cand_text,
            paths: &cand_paths,
        };
        let mut cand_base_costs = self.ranker.sentence_costs(&cand_req);
        if cand_base_costs.len() != cand_paths.len() {
            cand_base_costs = cand_paths.iter().map(|p| p.cost).collect();
        }
        let mut cand_order: Vec<usize> = (0..cand_paths.len()).collect();
        cand_order.sort_by_key(|&idx| (cand_base_costs[idx], idx));
        let n_clean = cand_order.len().min(STRAY_CLEAN_PATHS);
        let top_clean = &cand_order[..n_clean];

        let mut batch: Vec<String> = Vec::with_capacity(LM_RERANK_TOP_K);
        let mut push_unique = |s: String| -> usize {
            if let Some(pos) = batch.iter().position(|existing| existing == &s) {
                pos
            } else {
                batch.push(s);
                batch.len() - 1
            }
        };
        let raw_batch_indices: Vec<usize> = top_raw
            .iter()
            .map(|&idx| push_unique(raw_paths[idx].surface()))
            .collect();
        let clean_batch_indices: Vec<usize> = top_clean
            .iter()
            .map(|&idx| push_unique(cand_paths[idx].surface()))
            .collect();
        let mut probe_batch_indices: Vec<usize> = vec![raw_batch_indices[0]];
        for probe_char in [stray.ch.to_ascii_uppercase(), 'A', 'X'] {
            let mut probe = String::with_capacity(raw0_surface.len());
            probe.push_str(&raw0_surface[..raw0_byte_offset]);
            probe.push(probe_char);
            probe.push_str(&raw0_surface[raw0_byte_offset + 1..]);
            let idx = push_unique(probe);
            if !probe_batch_indices.contains(&idx) {
                probe_batch_indices.push(idx);
            }
        }

        let lm_deadline =
            Instant::now() + Duration::from_millis(u64::from(LM_CONVERSION_DEADLINE_MS));
        let batch_refs: Vec<&str> = batch.iter().map(String::as_str).collect();
        let (scores, alpha) = match lm_left_context {
            Some(ctx) if !ctx.is_empty() => (
                reranker.score_candidates_with_context(ctx, &batch_refs, LM_RERANK_BUDGET_MS),
                LM_CTX_RERANK_ALPHA,
            ),
            _ => (
                reranker.score_candidates(&batch_refs, LM_RERANK_BUDGET_MS),
                LM_RERANK_ALPHA,
            ),
        };
        let Some(scores) = scores else {
            // Timeout: return base-ranked raw conversion immediately without
            // attempting another LM call.
            return Some(ConversionPlan {
                segments: raw0_segs,
                paths: raw_paths.to_vec(),
                chosen: raw0_idx,
                bias,
            });
        };
        if scores.len() != batch.len() || !scores.iter().all(|s| s.is_finite()) {
            return Some(ConversionPlan {
                segments: raw0_segs,
                paths: raw_paths.to_vec(),
                chosen: raw0_idx,
                bias,
            });
        }

        // 1. Pick best LM-reranked raw path among `top_raw`.
        let raw_adjusted: Vec<f64> = top_raw
            .iter()
            .zip(raw_batch_indices.iter())
            .map(|(&path_idx, &b_idx)| {
                f64::from(scores[b_idx])
                    + LM_HETERONYM_PRIOR_GAMMA
                        * heteronym_log_reading_prior(view, &raw_paths[path_idx])
            })
            .collect();
        let max_raw = raw_adjusted
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut best_raw_rank = 0usize;
        let mut best_raw_cost = i64::MAX;
        for (rank, (&path_idx, &adj)) in top_raw.iter().zip(raw_adjusted.iter()).enumerate() {
            let penalty = (((max_raw - adj).max(0.0)) * alpha).round() as i64;
            let eff = raw_base_costs[path_idx].saturating_add(penalty);
            if eff < best_raw_cost {
                best_raw_cost = eff;
                best_raw_rank = rank;
            }
        }
        let best_raw_idx = top_raw[best_raw_rank];
        let best_raw_score = f64::from(scores[raw_batch_indices[best_raw_rank]]);

        // 2. Pick best LM-reranked clean path among `top_clean`.
        let clean_adjusted: Vec<f64> = top_clean
            .iter()
            .zip(clean_batch_indices.iter())
            .map(|(&path_idx, &b_idx)| {
                f64::from(scores[b_idx])
                    + LM_HETERONYM_PRIOR_GAMMA
                        * heteronym_log_reading_prior(view, &cand_paths[path_idx])
            })
            .collect();
        let max_clean = clean_adjusted
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut best_clean_rank = 0usize;
        let mut best_clean_cost = i64::MAX;
        for (rank, (&path_idx, &adj)) in top_clean.iter().zip(clean_adjusted.iter()).enumerate() {
            let penalty = (((max_clean - adj).max(0.0)) * alpha).round() as i64;
            let eff = cand_base_costs[path_idx].saturating_add(penalty);
            if eff < best_clean_cost {
                best_clean_cost = eff;
                best_clean_rank = rank;
            }
        }
        let s_clean = clean_adjusted[best_clean_rank];

        // 3. Evaluate counterfactual Latin-slot margin against `raw0` probes and `best_raw`.
        let (d_prev, d_next) = stray_neighbor_distances(&stray);
        let d_min = d_prev.min(d_next);
        let threshold = if d_min <= STRAY_ADJACENT_MAX_DIST {
            STRAY_ADJACENT_MIN_NATS
        } else {
            STRAY_NON_ADJACENT_MIN_NATS
        };
        let mut best_keep = probe_batch_indices
            .iter()
            .map(|&b_idx| f64::from(scores[b_idx]))
            .fold(best_raw_score, f64::max);
        let mut approved = (s_clean - best_keep) >= threshold;

        // If a secondary raw path beat `raw0` AND clean still cleared threshold,
        // verify counterfactual probes on `best_raw`'s exact surface before approving.
        if approved && best_raw_idx != raw0_idx {
            approved = false;
            if let Some(best_raw_nodes) = raw_path_nodes.get(best_raw_idx) {
                if let Some(best_raw_segs) =
                    build_plain_segments(raw_lattice, best_raw_nodes, range.start, view)
                {
                    if let Some(off) = find_literal_stray_byte_offset(
                        &best_raw_segs,
                        best_raw_nodes,
                        raw_lattice,
                        range.start,
                        stray.local_idx,
                        stray.ch,
                    ) {
                        let best_raw_surf: String =
                            best_raw_segs.iter().map(|s| s.shown.as_str()).collect();
                        let clean_surf = cand_paths[top_clean[best_clean_rank]].surface();
                        let mut confirm: Vec<String> = vec![clean_surf, best_raw_surf.clone()];
                        for probe_char in [stray.ch.to_ascii_uppercase(), 'A', 'X'] {
                            let mut probe = String::with_capacity(best_raw_surf.len());
                            probe.push_str(&best_raw_surf[..off]);
                            probe.push(probe_char);
                            probe.push_str(&best_raw_surf[off + 1..]);
                            if !confirm.contains(&probe) {
                                confirm.push(probe);
                            }
                        }
                        let refs: Vec<&str> = confirm.iter().map(String::as_str).collect();
                        let confirm_scores =
                            if let Some(budget_ms) = remaining_secondary_budget_ms(lm_deadline) {
                                match lm_left_context {
                                    Some(ctx) if !ctx.is_empty() => reranker
                                        .score_candidates_with_context(ctx, &refs, budget_ms),
                                    _ => reranker.score_candidates(&refs, budget_ms),
                                }
                            } else {
                                None
                            };
                        if let Some(cs) = confirm_scores {
                            if cs.len() == confirm.len() && cs.iter().all(|s| s.is_finite()) {
                                let c_prior = heteronym_log_reading_prior(
                                    view,
                                    &cand_paths[top_clean[best_clean_rank]],
                                );
                                let sc = f64::from(cs[0]) + LM_HETERONYM_PRIOR_GAMMA * c_prior;
                                best_keep = cs[1..]
                                    .iter()
                                    .map(|&s| f64::from(s))
                                    .fold(f64::NEG_INFINITY, f64::max);
                                approved = (sc - best_keep) >= threshold;
                            }
                        }
                    }
                }
            }
        }

        if !approved {
            let best_raw_segs = if best_raw_idx == raw0_idx {
                raw0_segs
            } else {
                build_plain_segments(
                    raw_lattice,
                    raw_path_nodes.get(best_raw_idx)?,
                    range.start,
                    view,
                )?
            };
            return Some(ConversionPlan {
                segments: best_raw_segs,
                paths: raw_paths.to_vec(),
                chosen: best_raw_idx,
                bias,
            });
        }

        // Approved: map clean segments back onto `range` without gaps and attach
        // raw stray-preserving fallback surface for candidate #2.
        let winning_clean_nodes = &cand_path_nodes[top_clean[best_clean_rank]];
        let clean_segments = build_plain_segments(&cand_lattice, winning_clean_nodes, 0, view)?;
        let clean_to_raw: Vec<usize> = (0..raw_len).filter(|&i| i != stray.local_idx).collect();
        let attach_left = d_prev <= d_next;
        let m = clean_segments.len();
        let mut boundaries: Vec<usize> = Vec::with_capacity(m + 1);
        boundaries.push(0);
        for k in 1..m {
            let prev_end = clean_segments[k - 1].range.end;
            let next_start = clean_segments[k].range.start;
            if prev_end == 0 || prev_end != next_start || next_start >= clean_to_raw.len() {
                return None;
            }
            let left_raw_end = clean_to_raw[prev_end - 1] + 1;
            let right_raw_start = clean_to_raw[next_start];
            let boundary = if left_raw_end == right_raw_start {
                left_raw_end
            } else if attach_left {
                right_raw_start
            } else {
                left_raw_end
            };
            boundaries.push(boundary);
        }
        boundaries.push(raw_len);

        let clean_char_offsets: Vec<usize> = cand_text
            .char_indices()
            .map(|(byte_idx, _)| byte_idx)
            .chain(std::iter::once(cand_text.len()))
            .collect();
        let mut mapped_segments: Vec<SegmentPlan> = Vec::with_capacity(m);
        for (k, clean_seg) in clean_segments.into_iter().enumerate() {
            let raw_start = boundaries[k];
            let raw_end = boundaries[k + 1];
            if raw_start >= raw_end {
                return None;
            }
            let raw_seg_range = (range.start + raw_start)..(range.start + raw_end);
            let absorbed_stray = (raw_end - raw_start) > clean_seg.range.len();
            let (clean_reading, raw_fallback) = if absorbed_stray {
                let c_from = *clean_char_offsets.get(clean_seg.range.start)?;
                let c_to = *clean_char_offsets.get(clean_seg.range.end)?;
                let clean_slice = cand_text.get(c_from..c_to)?.to_owned();
                let raw_slice = reading.slice(raw_seg_range.clone());
                let fallback = self.best_surface_for_span(
                    raw_slice,
                    clean_seg.left_context,
                    clean_seg.right_context,
                );
                (Some(clean_slice), Some(fallback))
            } else {
                (None, None)
            };
            mapped_segments.push(SegmentPlan {
                range: raw_seg_range,
                left_context: clean_seg.left_context,
                right_context: clean_seg.right_context,
                shown: clean_seg.shown,
                searched: true,
                clean_reading,
                raw_fallback,
            });
        }

        Some(ConversionPlan {
            segments: mapped_segments,
            paths: Vec::new(),
            chosen: 0,
            bias,
        })
    }

    /// Computes the lowest lattice cost for a single segment span, used to
    /// guard ephemeral promotion on non-stray segments of a recovered plan.
    fn best_cost_for_span(
        &self,
        text: &str,
        left_context: Option<u16>,
        right_context: Option<u16>,
    ) -> i64 {
        let view = self.dictionary.view();
        let lattice = Lattice::build(view, text, IndexKind::Reading);
        let forward = lattice.forward(left_context);
        let Some(path) = lattice.best_path(&forward, right_context) else {
            return i64::MAX;
        };
        let mut cost = 0i64;
        let mut prev_right = left_context;
        for node in path.iter().filter_map(|&idx| lattice.node(idx)) {
            if let Some(prev) = prev_right {
                cost = cost.saturating_add(i64::from(view.connection(prev, node.left)));
            }
            cost = cost.saturating_add(i64::from(node.cost));
            prev_right = Some(node.right);
        }
        if let (Some(prev), Some(right)) = (prev_right, right_context) {
            cost = cost.saturating_add(i64::from(view.connection(prev, right)));
        }
        cost
    }

    /// Computes the lowest-cost dictionary/lattice surface for a single segment
    /// reading span, used as the raw stray-preserving fallback candidate (#2).
    fn best_surface_for_span(
        &self,
        text: &str,
        left_context: Option<u16>,
        right_context: Option<u16>,
    ) -> String {
        let view = self.dictionary.view();
        let lattice = Lattice::build(view, text, IndexKind::Reading);
        let forward = lattice.forward(left_context);
        let Some(path) = lattice.best_path(&forward, right_context) else {
            return text.to_owned();
        };
        let mut out = String::new();
        for node in path.iter().filter_map(|&idx| lattice.node(idx)) {
            lattice.write_output(node, &mut out);
        }
        if out.is_empty() {
            text.to_owned()
        } else {
            out
        }
    }

    /// Builds the candidate list of one segment of a plan. `None` when the
    /// plan has no such segment.
    pub fn list(
        &self,
        reading: &Reading,
        plan: &ConversionPlan,
        index: usize,
    ) -> Option<ConvertedSegment> {
        let segment = plan.segments.get(index)?;
        if !segment.searched {
            return Some(self.unsearched_segment(reading, segment.range.clone()));
        }
        let prev_surface = index
            .checked_sub(1)
            .and_then(|prev| plan.segments.get(prev))
            .map(|prev| prev.shown.as_str());
        if let Some(clean_reading) = segment.clean_reading.as_deref() {
            return Some(self.stray_recovered_segment(
                reading,
                segment,
                clean_reading,
                prev_surface,
                plan.bias.as_deref(),
            ));
        }
        let sentence = (!plan.paths.is_empty()).then_some(SentenceContext {
            paths: &plan.paths,
            chosen: plan.chosen,
            segment: index,
        });
        Some(self.segment_with(
            reading,
            segment.range.clone(),
            segment.left_context,
            segment.right_context,
            Some(&segment.shown),
            prev_surface,
            sentence,
            plan.bias.as_deref(),
        ))
    }

    /// Builds the candidate list for a segment that absorbed an approved stray
    /// romaji consonant: clean conversion candidates lead (with `segment.shown`
    /// at index 0), the raw stray-preserving surface is guaranteed right at
    /// index 1 (one Space tap away), and all raw script forms remain available.
    fn stray_recovered_segment(
        &self,
        reading: &Reading,
        segment: &SegmentPlan,
        clean_reading: &str,
        prev_surface: Option<&str>,
        bias: Option<&ConversionBias>,
    ) -> ConvertedSegment {
        let raw_reading = reading.slice(segment.range.clone());
        let raw_spelling = reading.spelling(segment.range.clone(), &self.romaji);
        let clean_spelling = self.romaji.romanize(clean_reading);
        let clean_request = SegmentRequest {
            reading: clean_reading,
            spelling: &clean_spelling,
            left_context: segment.left_context,
            right_context: segment.right_context,
            with_words: self.ranker.needs().words || bias.is_some(),
            sentence: None,
        };
        let mut candidates = self.candidates_with(&clean_request, prev_surface, bias);
        // Contract C07: `KanaFallback` must strictly match `segment.reading` (`raw_reading`).
        for cand in &mut candidates {
            if cand.source == CandidateSource::KanaFallback && cand.surface != raw_reading {
                cand.source = CandidateSource::Composed;
            }
        }
        put_first(&mut candidates, &segment.shown);
        if let Some(raw_fb) = segment.raw_fallback.as_deref() {
            if !raw_fb.is_empty() && raw_fb != segment.shown {
                put_at_index(&mut candidates, 1, raw_fb, CandidateSource::Composed);
            }
        }
        let mut next_id = candidates.iter().map(|c| c.id).max().unwrap_or(0) + 1;
        for form in ScriptForm::ALL {
            if let Some(surface) = form.for_reading(raw_reading, &raw_spelling) {
                if !surface.is_empty() && !candidates.iter().any(|c| c.surface == surface) {
                    candidates.push(ListedCandidate {
                        id: next_id,
                        surface,
                        source: form.source(),
                        cost: UNRANKED_COST,
                    });
                    next_id += 1;
                }
            }
        }
        ConvertedSegment {
            range: segment.range.clone(),
            spelling: raw_spelling,
            candidates,
        }
    }

    /// Plans a conversion and lists every segment at once. A session lists
    /// a segment only when the user reaches it; this is for tools and tests
    /// that want the whole result.
    pub fn convert(&self, reading: &Reading, range: Range<usize>) -> Vec<ConvertedSegment> {
        let plan = self.plan(reading, range);
        (0..plan.segments.len())
            .filter_map(|index| self.list(reading, &plan, index))
            .collect()
    }

    /// Like [`Engine::convert`], optionally reranking whole-sentence paths
    /// with a local small language model (M3-B).
    pub fn convert_with_lm(
        &self,
        reading: &Reading,
        range: Range<usize>,
        lm: Option<&dyn SentenceReranker>,
    ) -> Vec<ConvertedSegment> {
        let plan = self.plan_with_lm(reading, range, lm);
        (0..plan.segments.len())
            .filter_map(|index| self.list(reading, &plan, index))
            .collect()
    }

    /// Converts a range of a reading as one segment whose extent the user
    /// fixed (contract section 4.5). It is treated as the start of a
    /// sentence, with nothing assumed about what follows.
    pub fn convert_as_one(&self, reading: &Reading, range: Range<usize>) -> ConvertedSegment {
        self.convert_as_one_with(reading, range, None, None)
    }

    /// Like [`Engine::convert_as_one`], applying an optional frozen snapshot
    /// of session work context, short-term adaptation, and personal learning.
    pub(crate) fn convert_as_one_with(
        &self,
        reading: &Reading,
        range: Range<usize>,
        prev_surface: Option<&str>,
        bias: Option<Arc<ConversionBias>>,
    ) -> ConvertedSegment {
        if range.len() > MAX_READING_CHARS {
            return self.unsearched_segment(reading, range);
        }
        let left_context = Some(self.dictionary.specials().bos_right);
        self.segment_with(
            reading,
            range,
            left_context,
            None,
            None,
            prev_surface,
            None,
            bias.as_deref(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn segment_with(
        &self,
        reading: &Reading,
        range: Range<usize>,
        left_context: Option<u16>,
        right_context: Option<u16>,
        shown: Option<&str>,
        prev_surface: Option<&str>,
        sentence: Option<SentenceContext<'_>>,
        bias: Option<&ConversionBias>,
    ) -> ConvertedSegment {
        let spelling = reading.spelling(range.clone(), &self.romaji);
        let request = SegmentRequest {
            reading: reading.slice(range.clone()),
            spelling: &spelling,
            left_context,
            right_context,
            with_words: self.ranker.needs().words || bias.is_some(),
            sentence,
        };
        let mut candidates = self.candidates_with(&request, prev_surface, bias);
        if let Some(shown) = shown {
            put_first(&mut candidates, shown);
        }
        ConvertedSegment {
            range,
            spelling,
            candidates,
        }
    }

    /// A segment that is too long to search: the reading, and its katakana
    /// when that differs.
    fn unsearched_segment(&self, reading: &Reading, range: Range<usize>) -> ConvertedSegment {
        let text = reading.slice(range.clone());
        let mut candidates = vec![ListedCandidate {
            id: 1,
            surface: text.to_owned(),
            source: CandidateSource::KanaFallback,
            cost: UNRANKED_COST,
        }];
        let katakana = to_katakana(text);
        if katakana != text {
            candidates.push(ListedCandidate {
                id: 2,
                surface: katakana,
                source: CandidateSource::KatakanaFallback,
                cost: UNRANKED_COST,
            });
        }
        ConvertedSegment {
            spelling: reading.spelling(range.clone(), &self.romaji),
            range,
            candidates,
        }
    }

    /// Builds the candidate list for one segment, in display order.
    ///
    /// Steps: every generator adds candidates; candidates with the same
    /// surface are merged into one; the ranker orders the result. The list is
    /// never empty: when nothing was generated, the reading itself is the
    /// only candidate.
    pub fn candidates(&self, request: &SegmentRequest<'_>) -> Vec<ListedCandidate> {
        self.candidates_with(request, None, None)
    }

    fn candidates_with(
        &self,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        bias: Option<&ConversionBias>,
    ) -> Vec<ListedCandidate> {
        let mut generated: Vec<Candidate> = Vec::new();
        for generator in &self.generators {
            generator.generate(&self.dictionary, request, &mut generated);
        }
        if let Some(bias) = bias {
            EphemeralVocabularyGenerator::new(bias.ephemeral_entries())
                .generate(request, &mut generated);
            bias.generate_personal_oov_candidates(
                self.dictionary.view(),
                request,
                prev_surface,
                &mut generated,
            );
        }

        let mut unique = merge_duplicates(generated);
        if unique.is_empty() {
            unique.push(Candidate::form(
                request.reading.to_owned(),
                CandidateSource::KanaFallback,
            ));
        }

        let mut order = if let Some(bias) = bias {
            let bonuses =
                bias.candidate_bonuses(self.dictionary.view(), request, prev_surface, &unique);
            self.ranker.rank_with_bonuses(request, &unique, &bonuses)
        } else {
            self.ranker.rank(request, &unique)
        };
        if !is_permutation(&order, unique.len()) {
            order = (0..unique.len()).collect();
        }

        let mut slots: Vec<Option<Candidate>> = unique.into_iter().map(Some).collect();
        let mut listed = Vec::with_capacity(slots.len());
        for index in order {
            if let Some(candidate) = slots.get_mut(index).and_then(Option::take) {
                listed.push(ListedCandidate {
                    id: index as u64 + 1,
                    surface: candidate.surface,
                    source: candidate.source,
                    cost: candidate.cost,
                });
            }
        }
        listed
    }

    /// Derives a reading for committed text (contract section 4.7): kana
    /// passes through as hiragana, digits, letters and symbols pass through
    /// as they are, and everything else is read off dictionary surfaces
    /// along the lowest-cost path. `None` when some part has no reading.
    pub fn reading_of(&self, text: &str) -> Option<String> {
        let view = self.dictionary.view();
        let specials = *view.specials();
        let lattice = Lattice::build(view, text, IndexKind::Surface);
        let forward = lattice.forward(Some(specials.bos_right));
        let path = lattice.best_path(&forward, Some(specials.eos_left))?;
        let mut reading = String::new();
        for node in path.iter().filter_map(|&index| lattice.node(index)) {
            lattice.write_output(node, &mut reading);
        }
        (!reading.is_empty()).then_some(reading)
    }
}

impl Default for Engine {
    fn default() -> Engine {
        Engine::new()
    }
}

fn contains_kanji(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '\u{3400}'..='\u{4DBF}'
                | '\u{4E00}'..='\u{9FFF}'
                | '\u{F900}'..='\u{FAFF}'
                | '\u{20000}'..='\u{2FA1F}'
                | '々'
        )
    })
}

/// Computes the same-POS relative reading log-odds
/// `log(P(w.reading | w.surface, l, r) / max_{r'} P(r' | w.surface, l, r)) <= 0`
/// for a single kanji dictionary word `word`.
fn word_heteronym_log_reading_prior(view: View<'_>, word: &crate::candidate::Word) -> f64 {
    if !word.from_dictionary || word.surface == word.reading || !contains_kanji(&word.surface) {
        return 0.0;
    }
    let Some(surface_key) = view.find(IndexKind::Surface, &word.surface) else {
        return 0.0;
    };
    let mut min_cost: Option<i32> = None;
    let mut target_cost: Option<i32> = None;
    view.for_each_entry(IndexKind::Surface, surface_key, &mut |entry| {
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        if class.left != word.left || class.right != word.right {
            return;
        }
        min_cost = Some(min_cost.map_or(class.cost, |m| m.min(class.cost)));
        if view.entry_reading(entry) == word.reading {
            target_cost = Some(target_cost.map_or(class.cost, |t| t.min(class.cost)));
        }
    });
    let Some(min_cost) = min_cost else {
        return 0.0;
    };
    let target_cost = target_cost.unwrap_or(word.cost);
    let delta = i64::from(target_cost) - i64::from(min_cost);
    if delta > 0 {
        -(delta as f64) / MOZC_COST_SCALE
    } else {
        0.0
    }
}

/// Computes the same-POS relative reading log-odds
/// `sum_w log(P(w.reading | w.surface, l, r) / max_{r'} P(r' | w.surface, l, r)) <= 0`
/// over all kanji dictionary words in `path`.
///
/// A surface-only LM scores `log P_LM(surface | ctx) = log sum_{r'} P(r', surface | ctx)`,
/// which inflates rare secondary readings of common heteronyms (e.g.
/// `けがし -> 汚し` boosted by `よごし`, or `こう -> 口` boosted by `くち`).
/// Restricting to entries with the exact same `(left, right)` POS cancels CRF
/// transition costs identically, and normalizing against the primary reading
/// (`min_cost`) guarantees zero allocation and exact `0.0` penalty for both
/// monosemous words and primary readings of rendaku/heteronym surfaces (e.g.
/// `書き (かき)`, `口 (くち)`).
fn heteronym_log_reading_prior(view: View<'_>, path: &SentencePath) -> f64 {
    path.words
        .iter()
        .map(|word| word_heteronym_log_reading_prior(view, word))
        .sum()
}

/// True when `cand` splits a multi-character lexicalized kana dictionary word
/// from `base` (e.g. `こんにちは`) across multiple words containing a
/// secondary-reading kanji heteronym (e.g. `今日(こんにち) + は`).
///
/// A surface-only LM reads `今日は` under its dominant primary reading
/// (`きょうは`), assigning a huge spurious log-probability advantage over the
/// lexicalized greeting `こんにちは`. Clamping `cand`'s LM advantage against
/// `base` preserves `こんにちは` as #1 while keeping `今日は` reachable in the
/// candidate list and leaving genuine `今日(こんにち)` phrases (where `base` is
/// already `今日`) completely untouched.
fn splits_kana_word_into_secondary_heteronym(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    let mut b_pos = 0usize;
    for bw in &base.words {
        let b_start = b_pos;
        let b_end = b_pos + bw.reading.len();
        b_pos = b_end;
        if !bw.from_dictionary || bw.surface != bw.reading || bw.reading.chars().count() < 2 {
            continue;
        }
        let mut c_pos = 0usize;
        let mut exact_single = false;
        let mut has_secondary_heteronym = false;
        for cw in &cand.words {
            let c_start = c_pos;
            let c_end = c_pos + cw.reading.len();
            c_pos = c_end;
            if c_start == b_start && c_end == b_end {
                exact_single = true;
                break;
            }
            if c_end > b_start
                && c_start < b_end
                && word_heteronym_log_reading_prior(view, cw) < 0.0
            {
                has_secondary_heteronym = true;
            }
        }
        if !exact_single && has_secondary_heteronym {
            return true;
        }
    }
    false
}

fn is_kanji_char(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

fn is_hiragana_char(ch: char) -> bool {
    matches!(ch, '\u{3041}'..='\u{3096}' | 'ー')
}

fn is_sentence_closing_punct(ch: char) -> bool {
    matches!(
        ch,
        '。' | '、'
            | '！'
            | '？'
            | '．'
            | '，'
            | '.'
            | ','
            | '!'
            | '?'
            | '…'
            | '」'
            | '』'
            | '）'
            | ')'
            | '】'
            | ']'
    )
}

/// Looks up the dictionary's lowest-cost left-context ID for the Japanese
/// sentence-final period (`。`). Returns `None` on minimal synthetic
/// dictionaries that contain no `。` entry.
fn lookup_period_left_id(view: View<'_>) -> Option<u16> {
    let key = view.find(IndexKind::Reading, "。")?;
    let mut best: Option<(i32, u16)> = None;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if view.entry_surface(entry) == "。" {
            if let Some(cls) = view.entry_class(entry) {
                if best.is_none_or(|(best_cost, _)| cls.cost < best_cost) {
                    best = Some((cls.cost, cls.left));
                }
            }
        }
    });
    best.map(|(_, left)| left)
}

fn period_vs_eos_gap(view: View<'_>, right: u16, period_left: u16) -> i64 {
    let eos_left = view.specials().eos_left;
    i64::from(view.connection(right, period_left)) - i64::from(view.connection(right, eos_left))
}

/// Returns the dictionary's left-context ID for `。` when an unpunctuated
/// multi-word conversion exhibits the classic Japanese IME clause-final trap:
/// - the base lattice winner (`top_k[0]`) ends in a dictionary kanji noun whose
///   `conn(r, 。) - conn(r, EOS)` gap is high (`>= 1_300`, e.g. bare sahen noun
///   `使用`/`思想`/`以降` that expects `する`/`される`/`できる` to follow), AND
/// - at least one competing multi-word path inside `top_k` ends in a dictionary
///   hiragana finite predicate/auxiliary (`gap <= 1_000`, e.g. `しよ+う`,
///   `し+そう`, `行こ+う`).
///
/// Standalone 1-word lookups (`しよう -> 使用`), already-punctuated sentences,
/// particle-ending fragments (`彼は`, `今日の`), and readings whose base winner
/// is already a predicate (`きのうしよう`) return `None` with zero extra work.
fn unpunctuated_clause_final_period_id(
    view: View<'_>,
    paths: &[SentencePath],
    top_k: &[usize],
) -> Option<u16> {
    let base_path = &paths[top_k[0]];
    if base_path.words.len() < 2 {
        return None;
    }
    let base_last = base_path.words.last()?;
    if !base_last.from_dictionary {
        return None;
    }
    let base_last_char = base_last.surface.chars().next_back()?;
    if is_sentence_closing_punct(base_last_char) {
        return None;
    }
    if !base_last.surface.chars().any(is_kanji_char) {
        return None;
    }

    let period_left = lookup_period_left_id(view)?;
    if period_vs_eos_gap(view, base_last.right, period_left) < UNPUNCTUATED_NOUN_PERIOD_GAP_MIN {
        return None;
    }

    let has_competing_predicate = top_k.iter().skip(1).any(|&idx| {
        let p = &paths[idx];
        if p.words.len() < 2 {
            return false;
        }
        let Some(last) = p.words.last() else {
            return false;
        };
        last.from_dictionary
            && !last.surface.is_empty()
            && last.surface.chars().all(is_hiragana_char)
            && period_vs_eos_gap(view, last.right, period_left)
                <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
    });

    has_competing_predicate.then_some(period_left)
}

enum LmRerankOutcome {
    Skipped,
    TimedOut,
    Scored {
        scores: Vec<Option<f64>>,
        virtual_period: Option<u16>,
    },
}

enum LmVetoCheck {
    Allow,
    Veto,
    TimedOut,
}

fn remaining_secondary_budget_ms(deadline: Instant) -> Option<u32> {
    let rem = deadline
        .saturating_duration_since(Instant::now())
        .as_millis()
        .min(u128::from(LM_RERANK_BUDGET_MS)) as u32;
    (rem >= MIN_SECONDARY_LM_BUDGET_MS).then_some(rem)
}

/// True when any differing segment between `base` and `cand` changes the
/// `(left, right)` POS pair of its words (e.g. `平気 1931 -> 兵器 1851`),
/// or when segment counts/boundaries differ.
fn path_changes_segment_pos(base: &SentencePath, cand: &SentencePath) -> bool {
    if base.segments.len() != cand.segments.len() {
        return true;
    }
    for (b_range, c_range) in base.segments.iter().zip(cand.segments.iter()) {
        let (Some(b_words), Some(c_words)) = (
            base.words.get(b_range.clone()),
            cand.words.get(c_range.clone()),
        ) else {
            return true;
        };
        let b_read: String = b_words.iter().map(|w| w.reading.as_str()).collect();
        let c_read: String = c_words.iter().map(|w| w.reading.as_str()).collect();
        if b_read != c_read {
            return true;
        }
        let b_surf: String = b_words.iter().map(|w| w.surface.as_str()).collect();
        let c_surf: String = c_words.iter().map(|w| w.surface.as_str()).collect();
        if b_surf != c_surf {
            if b_words.len() != c_words.len() {
                return true;
            }
            for (bw, cw) in b_words.iter().zip(c_words.iter()) {
                if bw.surface != cw.surface && (bw.left != cw.left || bw.right != cw.right) {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns the trailing unfinished clause after the last sentence terminator
/// (`。`, `！`, `？`, `!`, `?`, `\n`, `\r`), trimmed of surrounding whitespace
/// (including Unicode spaces such as `\u{3000}` and `\u{00A0}`) and any closing
/// quote/bracket immediately following a sentence terminator. Returns `None`
/// when `left_context` is absent, empty, or already ends with a sentence
/// terminator.
fn current_clause_left_context(left_context: Option<&str>) -> Option<&str> {
    let ctx =
        left_context?.trim_end_matches(|c: char| c.is_whitespace() && !matches!(c, '\n' | '\r'));
    if ctx.is_empty() {
        return None;
    }
    let trimmed = match ctx.rfind(['。', '！', '？', '!', '?', '\n', '\r']) {
        Some(pos) => {
            let after = pos + ctx[pos..].chars().next().map_or(1, char::len_utf8);
            ctx[after..].trim_start_matches(|c: char| {
                c.is_whitespace()
                    || matches!(
                        c,
                        '」' | '』' | '）' | ')' | '】' | '》' | '”' | '"' | '’' | '\'' | ']'
                    )
            })
        }
        None => ctx.trim_start(),
    };
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// Chooses the left context used for a secondary induction-head / out-of-top-K
/// LM sanity re-check:
/// - Single-segment continuations (`segments_len == 1`) require `clause_left_ctx`
///   because standalone words have no internal syntactic conflict.
/// - Multi-segment conversions with a preceding completed sentence before an
///   unfinished clause (`clause_left_ctx != left_context`, e.g.
///   `"進めて生きたいです。進めて"` -> `Some("進めて")`) strip the preceding
///   sentence to defeat induction-head repetition while preserving clause attachment.
/// - Multi-segment conversions whose context is a single unfinished phrase or
///   already ends at a sentence boundary re-check context-free (`None`),
///   defeating same-clause bare-word repetition (`"沿う"` -> `"沿う感じましたか？"`).
fn veto_recheck_left_context<'a>(
    segments_len: usize,
    left_context: Option<&'a str>,
    clause_left_ctx: Option<&'a str>,
) -> Option<&'a str> {
    if segments_len <= 1 {
        return clause_left_ctx;
    }
    match (left_context.map(str::trim), clause_left_ctx) {
        (Some(full), Some(tail)) if full != tail => Some(tail),
        _ => None,
    }
}

/// Evaluates whether the local LM decisively vetoes replacing `base_surface`
/// with `cand_surface` (`adjusted_cand - adjusted_base < -veto_nats`).
/// Reports [`LmVetoCheck::TimedOut`] on timeout or non-finite scores so callers
/// fail open and short-circuit any further veto checks in the same conversion.
#[allow(clippy::too_many_arguments)]
fn lm_check_override_with_threshold(
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    base_surface: &str,
    cand_surface: &str,
    base_prior: f64,
    cand_prior: f64,
    veto_nats: f64,
    budget_ms: u32,
) -> LmVetoCheck {
    let candidates = [base_surface, cand_surface];
    let scores = match left_context {
        Some(ctx) if !ctx.is_empty() => {
            reranker.score_candidates_with_context(ctx, &candidates, budget_ms)
        }
        _ => reranker.score_candidates(&candidates, budget_ms),
    };
    let Some(scores) = scores else {
        return LmVetoCheck::TimedOut;
    };
    if scores.len() != 2 || !scores.iter().all(|s| s.is_finite()) {
        return LmVetoCheck::TimedOut;
    }
    let s_base = f64::from(scores[0]) + LM_HETERONYM_PRIOR_GAMMA * base_prior;
    let s_cand = f64::from(scores[1]) + LM_HETERONYM_PRIOR_GAMMA * cand_prior;
    if s_cand - s_base < -veto_nats {
        LmVetoCheck::Veto
    } else {
        LmVetoCheck::Allow
    }
}

#[allow(clippy::too_many_arguments)]
fn segment_override_vetoed_by_lm(
    veto_reranker: Option<&dyn SentenceReranker>,
    view: View<'_>,
    prev_surface: Option<&str>,
    left_context: Option<&str>,
    bias: &ConversionBias,
    segments: &[SegmentPlan],
    seg_idx: usize,
    seg_reading: &str,
    override_surface: &str,
    lm_deadline: Instant,
    already_vetoed_surfaces: &[String],
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
) -> bool {
    let Some(reranker) = veto_reranker else {
        return false;
    };
    if *lm_veto_timed_out
        || bias.is_ephemeral(seg_reading, override_surface)
        || bias.is_personal_oov_for(view, prev_surface, seg_reading, override_surface)
    {
        return false;
    }
    let mut base_sentence = String::new();
    let mut cand_sentence = String::new();
    for (idx, seg) in segments.iter().enumerate() {
        base_sentence.push_str(&seg.shown);
        if idx == seg_idx {
            cand_sentence.push_str(override_surface);
        } else {
            cand_sentence.push_str(&seg.shown);
        }
    }
    if already_vetoed_surfaces.iter().any(|s| s == &cand_sentence) {
        return true;
    }
    if *lm_veto_checks >= MAX_LM_BIAS_VETO_CHECKS {
        return true;
    }
    let Some(budget_ms) = remaining_secondary_budget_ms(lm_deadline) else {
        *lm_veto_timed_out = true;
        return false;
    };
    *lm_veto_checks += 1;
    let clause_ctx = current_clause_left_context(left_context);
    match lm_check_override_with_threshold(
        reranker,
        clause_ctx,
        &base_sentence,
        &cand_sentence,
        0.0,
        0.0,
        LM_UNIGRAM_OVERRIDE_VETO_NATS,
        budget_ms,
    ) {
        LmVetoCheck::Veto => true,
        LmVetoCheck::Allow => false,
        LmVetoCheck::TimedOut => {
            *lm_veto_timed_out = true;
            false
        }
    }
}

struct FactorizedOverride {
    base_path_idx: usize,
    replacements: Vec<(usize, String)>,
}

/// Checks whether `cand` shares exact segment count and per-segment reading
/// boundaries with `base` and differs on strictly one segment, returning
/// `(seg_idx, cand_segment_surface)`.
fn single_segment_diff(base: &SentencePath, cand: &SentencePath) -> Option<(usize, String)> {
    if base.segments.len() != cand.segments.len() || base.segments.len() < 2 {
        return None;
    }
    let mut diff: Option<(usize, String)> = None;
    for (seg_idx, (b_range, c_range)) in base.segments.iter().zip(cand.segments.iter()).enumerate()
    {
        let b_words = base.words.get(b_range.clone())?;
        let c_words = cand.words.get(c_range.clone())?;
        let b_read: String = b_words.iter().map(|w| w.reading.as_str()).collect();
        let c_read: String = c_words.iter().map(|w| w.reading.as_str()).collect();
        if b_read != c_read {
            return None;
        }
        let b_surf: String = b_words.iter().map(|w| w.surface.as_str()).collect();
        let c_surf: String = c_words.iter().map(|w| w.surface.as_str()).collect();
        if b_surf != c_surf {
            if diff.is_some() {
                return None;
            }
            diff = Some((seg_idx, c_surf));
        }
    }
    diff
}

#[cfg_attr(not(test), allow(dead_code))]
fn apply_lm_rerank(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
) -> LmRerankOutcome {
    apply_lm_rerank_factorized(view, base_costs, paths, reranker, left_context, false).0
}

/// Applies local LM log-likelihood penalties (with Bayesian same-POS heteronym
/// reading-prior correction) to the top [`LM_RERANK_TOP_K`] base-ranked
/// whole-sentence paths, floors unscored paths outside top-K above the best
/// scored top-K path, and performs zero-extra-latency first-order
/// recombination over non-overlapping improving single-segment neighbors
/// already present inside top-K when their combined gain beats every flat
/// top-K whole-sentence path.
fn apply_lm_rerank_factorized(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    enable_recombination: bool,
) -> (LmRerankOutcome, Option<FactorizedOverride>) {
    if paths.len() <= 1 || base_costs.len() != paths.len() {
        return (LmRerankOutcome::Skipped, None);
    }
    let mut order: Vec<usize> = (0..paths.len()).collect();
    order.sort_by_key(|&idx| (base_costs[idx], idx));
    let k = order.len().min(LM_RERANK_TOP_K);
    let top_k = &order[..k];
    let base_idx = top_k[0];
    let base_path = &paths[base_idx];

    let mut orig_base_costs: Vec<i64> = top_k.iter().map(|&idx| base_costs[idx]).collect();
    let owned_surfaces: Vec<String> = top_k.iter().map(|&idx| paths[idx].surface()).collect();

    // When an unpunctuated multi-word clause pits a base-rank-1 non-final kanji
    // noun (e.g. `と同じに使用` / `それに使用` / `会議を使用`) against a competing
    // finite hiragana predicate (`と同じにしよう` / `それにしよう` / `会議をしよう`),
    // both the dictionary's `EOS` cost and an autoregressive LM without a
    // sentence-end token suffer from phantom-continuation bias (`〜使用する`).
    // Evaluating the same single `K <= 8` LM batch with a virtual trailing `。`
    // and replacing each path's `EOS` edge with its relative `。` edge removes
    // both distortions with zero extra LM calls while keeping legitimate noun
    // clauses (`会議室を使用`, `このツールを使用`, `基本仕様`) intact.
    let virtual_period = unpunctuated_clause_final_period_id(view, paths, top_k);
    let scoring_surfaces: Vec<String> = if virtual_period.is_some() {
        owned_surfaces.iter().map(|s| format!("{s}。")).collect()
    } else {
        Vec::new()
    };
    let surface_refs: Vec<&str> = if virtual_period.is_some() {
        scoring_surfaces.iter().map(String::as_str).collect()
    } else {
        owned_surfaces.iter().map(String::as_str).collect()
    };
    let (scores, alpha) = match left_context {
        Some(ctx) if !ctx.is_empty() => (
            reranker.score_candidates_with_context(ctx, &surface_refs, LM_RERANK_BUDGET_MS),
            LM_CTX_RERANK_ALPHA,
        ),
        _ => (
            reranker.score_candidates(&surface_refs, LM_RERANK_BUDGET_MS),
            LM_RERANK_ALPHA,
        ),
    };
    let Some(scores) = scores else {
        return (LmRerankOutcome::TimedOut, None);
    };
    if scores.len() != k || !scores.iter().all(|s| s.is_finite()) {
        return (LmRerankOutcome::TimedOut, None);
    }

    if let Some(period_left) = virtual_period {
        let all_gaps: Vec<i64> = paths
            .iter()
            .map(|p| {
                p.words
                    .last()
                    .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left))
            })
            .collect();
        let min_gap = top_k
            .iter()
            .filter_map(|&idx| all_gaps.get(idx).copied())
            .min()
            .unwrap_or(0);
        for (idx, &gap) in all_gaps.iter().enumerate() {
            let delta = gap.saturating_sub(min_gap).max(0);
            base_costs[idx] = base_costs[idx].saturating_add(delta);
        }
        for (rank, &idx) in top_k.iter().enumerate() {
            orig_base_costs[rank] = base_costs[idx];
        }
    }

    let mut adjusted_scores: Vec<f64> = top_k
        .iter()
        .zip(scores.iter())
        .map(|(&idx, &score)| {
            f64::from(score)
                + LM_HETERONYM_PRIOR_GAMMA * heteronym_log_reading_prior(view, &paths[idx])
        })
        .collect();
    let base_adjusted = adjusted_scores[0];
    for (rank, &idx) in top_k.iter().enumerate().skip(1) {
        if splits_kana_word_into_secondary_heteronym(view, base_path, &paths[idx]) {
            adjusted_scores[rank] = adjusted_scores[rank].min(base_adjusted);
        }
    }
    let max_score = adjusted_scores
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut scored_by_path: Vec<Option<f64>> = vec![None; paths.len()];
    let mut best_topk = i64::MAX;
    let mut best_normal_rank = 0usize;
    for (rank, (&idx, &score)) in top_k.iter().zip(adjusted_scores.iter()).enumerate() {
        scored_by_path[idx] = Some(score);
        let diff = (max_score - score).max(0.0);
        let scaled = (diff * alpha).round();
        let lm_penalty = if scaled >= i64::MAX as f64 {
            i64::MAX
        } else {
            scaled as i64
        };
        base_costs[idx] = base_costs[idx].saturating_add(lm_penalty);
        if base_costs[idx] < best_topk {
            best_topk = base_costs[idx];
            best_normal_rank = rank;
        }
    }
    let floor = best_topk.saturating_add(1);
    for (j, cost) in base_costs.iter_mut().enumerate() {
        if scored_by_path[j].is_none() {
            *cost = (*cost).max(floor);
        }
    }

    if !enable_recombination {
        return (
            LmRerankOutcome::Scored {
                scores: scored_by_path,
                virtual_period,
            },
            None,
        );
    }

    // Zero-cost first-order factorized recombination across non-overlapping
    // single-segment neighbors already present inside `top_k`.
    let mut best_edit_by_seg: HashMap<usize, (i64, String)> = HashMap::new();
    let p0_orig_cost = orig_base_costs[0];

    for rank in 1..k {
        if let Some((seg_idx, alt_surf)) = single_segment_diff(base_path, &paths[top_k[rank]]) {
            let delta_cost = orig_base_costs[rank].saturating_sub(p0_orig_cost);
            let delta_lm = adjusted_scores[rank] - base_adjusted;
            let net_delta = delta_cost.saturating_sub((delta_lm * alpha).round() as i64);
            if net_delta < 0 {
                let replace = best_edit_by_seg
                    .get(&seg_idx)
                    .is_none_or(|&(prev, _)| net_delta < prev);
                if replace {
                    best_edit_by_seg.insert(seg_idx, (net_delta, alt_surf));
                }
            }
        }
    }

    let factorized = if best_edit_by_seg.len() >= 2 {
        let best_normal_gain = orig_base_costs[best_normal_rank]
            .saturating_sub(p0_orig_cost)
            .saturating_sub(
                ((adjusted_scores[best_normal_rank] - base_adjusted) * alpha).round() as i64,
            );
        let recomb_gain: i64 = best_edit_by_seg
            .values()
            .fold(0i64, |acc, &(d, _)| acc.saturating_add(d));
        if recomb_gain < best_normal_gain {
            // Reconstruct the combined sentence surface and never override an
            // exact joint LM evaluation when the combined candidate was already
            // present inside `top_k`.
            let mut recombined_surface = String::new();
            for (seg_idx, range) in base_path.segments.iter().enumerate() {
                if let Some((_, alt_surf)) = best_edit_by_seg.get(&seg_idx) {
                    recombined_surface.push_str(alt_surf);
                } else if let Some(words) = base_path.words.get(range.clone()) {
                    for w in words {
                        recombined_surface.push_str(&w.surface);
                    }
                }
            }
            if owned_surfaces.iter().any(|s| s == &recombined_surface) {
                None
            } else {
                let mut replacements: Vec<(usize, String)> = best_edit_by_seg
                    .into_iter()
                    .map(|(seg_idx, (_, surf))| (seg_idx, surf))
                    .collect();
                replacements.sort_by_key(|&(seg_idx, _)| seg_idx);
                Some(FactorizedOverride {
                    base_path_idx: base_idx,
                    replacements,
                })
            }
        } else {
            None
        }
    } else {
        None
    };

    (
        LmRerankOutcome::Scored {
            scores: scored_by_path,
            virtual_period,
        },
        factorized,
    )
}

/// True when `preferred` is a plausible non-emoji exact-reading candidate for
/// `seg_reading` in its segment context `(left_context, right_context)`:
/// - Ephemeral vocabulary entries always pass (no base dictionary POS).
/// - Otherwise, evaluates each dictionary entry's full contextual cost
///   `connection(left, entry.left) + entry.cost + connection(entry.right, right)`
///   against the best non-emoji contextual entry (`< effective_max_bonus`).
/// - When `check_right_clash` is true and `right_context` is an internal
///   following word (`!= eos_left`), also rejects entries whose right-neighbor
///   connection degrades by more than [`RIGHT_CONN_CLASH_THRESHOLD`] relative
///   to `base_right_conn`, preventing cross-POS unigram overrides (e.g. Noun
///   `下記` before V2 `終えてる`) while preserving same-POS homophones.
/// - On multi-segment sentences, uncontextualized single-character hiragana
///   overrides (`check_right_clash && is_multi_segment`) cap `effective_max_bonus`
///   at [`SINGLE_CHAR_UNIGRAM_MAX_COST_GAP`] so rare single-kanji entries
///   (`す -> 簾`) never hijack unrelated sentences.
#[allow(clippy::too_many_arguments)]
fn is_plausible_override(
    view: View<'_>,
    bias: &ConversionBias,
    prev_surface: Option<&str>,
    seg_reading: &str,
    preferred: &str,
    max_bonus: i64,
    left_context: Option<u16>,
    right_context: Option<u16>,
    base_right_conn: Option<i64>,
    check_right_clash: bool,
    is_multi_segment: bool,
) -> bool {
    if bias
        .ephemeral_entries()
        .iter()
        .any(|e| e.reading == seg_reading && e.surface == preferred)
    {
        return true;
    }
    if is_emoji_surface(preferred) {
        return false;
    }
    let effective_max_bonus = if is_multi_segment
        && check_right_clash
        && seg_reading.chars().count() == 1
        && seg_reading.chars().all(is_hiragana_char)
    {
        max_bonus.min(SINGLE_CHAR_UNIGRAM_MAX_COST_GAP)
    } else {
        max_bonus
    };
    let eos_left = view.specials().eos_left;
    let has_internal_right = right_context.is_some_and(|r| r != eos_left);
    let is_personal_oov = bias.is_personal_oov_for(view, prev_surface, seg_reading, preferred);
    let Some(key) = view.find(IndexKind::Reading, seg_reading) else {
        if !is_personal_oov {
            return false;
        }
        let unknown = view.specials().unknown_kana;
        let rc = right_context.map_or(0, |r| i64::from(view.connection(unknown.right, r)));
        let clashes_right = check_right_clash
            && has_internal_right
            && base_right_conn
                .is_some_and(|base_rc| rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD);
        return !clashes_right;
    };
    let mut best_non_emoji = i64::MAX;
    let mut preferred_cost = None;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        let lc = left_context.map_or(0, |l| i64::from(view.connection(l, class.left)));
        let rc = right_context.map_or(0, |r| i64::from(view.connection(class.right, r)));
        let cost = lc.saturating_add(i64::from(class.cost)).saturating_add(rc);
        let surf = view.entry_surface(entry);
        if !is_emoji_surface(surf) && cost < best_non_emoji {
            best_non_emoji = cost;
        }
        if surf == preferred {
            let clashes_right = check_right_clash
                && has_internal_right
                && base_right_conn
                    .is_some_and(|base_rc| rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD);
            if !clashes_right {
                preferred_cost = Some(preferred_cost.map_or(cost, |prev: i64| prev.min(cost)));
            }
        }
    });
    if preferred_cost.is_none() && is_personal_oov {
        let unknown = view.specials().unknown_kana;
        let lc = left_context.map_or(0, |l| i64::from(view.connection(l, unknown.left)));
        let rc = right_context.map_or(0, |r| i64::from(view.connection(unknown.right, r)));
        let clashes_right = check_right_clash
            && has_internal_right
            && base_right_conn
                .is_some_and(|base_rc| rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD);
        if !clashes_right {
            preferred_cost = Some(
                lc.saturating_add(i64::from(personal_oov_cost_for_reading(seg_reading)))
                    .saturating_add(rc),
            );
        }
    }
    match preferred_cost {
        Some(cost) if best_non_emoji < i64::MAX => {
            cost.saturating_sub(best_non_emoji) < effective_max_bonus
        }
        Some(_) => true,
        None => false,
    }
}

/// A path over a whole reading as a ranker sees it: its words, and where the
/// dictionary's boundary table starts a segment.
fn sentence_path(lattice: &Lattice<'_>, cost: i64, path: &[u32]) -> SentencePath {
    let nodes: Vec<&Node> = path
        .iter()
        .filter_map(|&index| lattice.node(index))
        .collect();
    let mut segments = Vec::new();
    let mut start = 0usize;
    for (index, pair) in nodes.windows(2).enumerate() {
        if let [before, after] = pair {
            if lattice.is_boundary(before, after) {
                segments.push(start..index + 1);
                start = index + 1;
            }
        }
    }
    if start < nodes.len() {
        segments.push(start..nodes.len());
    }
    SentencePath {
        cost,
        words: nodes.iter().map(|node| word_of(lattice, node)).collect(),
        segments,
    }
}

/// Makes `shown` the first candidate of a list, keeping the order of the
/// others. The text of the path a conversion shows is always generated for
/// its segments; should it be missing, it is added.
fn put_first(candidates: &mut Vec<ListedCandidate>, shown: &str) {
    match candidates.iter().position(|c| c.surface == shown) {
        Some(0) => {}
        Some(position) => {
            let candidate = candidates.remove(position);
            candidates.insert(0, candidate);
        }
        None => {
            let id = candidates.iter().map(|c| c.id).max().unwrap_or(0) + 1;
            candidates.insert(
                0,
                ListedCandidate {
                    id,
                    surface: shown.to_owned(),
                    source: CandidateSource::Composed,
                    cost: UNRANKED_COST,
                },
            );
        }
    }
}

/// Moves `surface` to display index `target_idx` (or appends/inserts it there
/// with a fresh unique candidate id), preserving the relative order of all
/// other candidates.
fn put_at_index(
    candidates: &mut Vec<ListedCandidate>,
    target_idx: usize,
    surface: &str,
    source: CandidateSource,
) {
    let idx = target_idx.min(candidates.len());
    match candidates.iter().position(|c| c.surface == surface) {
        Some(pos) if pos == idx => {}
        Some(pos) => {
            let item = candidates.remove(pos);
            let insert_at = target_idx.min(candidates.len());
            candidates.insert(insert_at, item);
        }
        None => {
            let id = candidates.iter().map(|c| c.id).max().unwrap_or(0) + 1;
            candidates.insert(
                idx,
                ListedCandidate {
                    id,
                    surface: surface.to_owned(),
                    source,
                    cost: UNRANKED_COST,
                },
            );
        }
    }
}

/// Staggered-QWERTY `(row, col)` coordinates in key pitches for ASCII letters.
fn qwerty_key_pos(c: char) -> Option<(f64, f64)> {
    let c = c.to_ascii_lowercase();
    if let Some(col) = "qwertyuiop".find(c) {
        return Some((0.0, col as f64));
    }
    if let Some(col) = "asdfghjkl".find(c) {
        return Some((1.0, col as f64 + 0.25));
    }
    if let Some(col) = "zxcvbnm".find(c) {
        return Some((2.0, col as f64 + 0.75));
    }
    None
}

/// Euclidean distance in key pitches between two ASCII letters on standard
/// staggered QWERTY, or `f64::INFINITY` when either key is outside `a..=z`.
fn qwerty_key_distance(a: char, b: char) -> f64 {
    match (qwerty_key_pos(a), qwerty_key_pos(b)) {
        (Some((r1, c1)), Some((r2, c2))) => ((r1 - r2).powi(2) + (c1 - c2).powi(2)).sqrt(),
        _ => f64::INFINITY,
    }
}

fn stray_neighbor_distances(stray: &StrayRomaji) -> (f64, f64) {
    let d_prev = stray
        .prev_key
        .map_or(f64::INFINITY, |k| qwerty_key_distance(k, stray.ch));
    let d_next = stray
        .next_key
        .map_or(f64::INFINITY, |k| qwerty_key_distance(stray.ch, k));
    (d_prev, d_next)
}

/// Builds plain [`SegmentPlan`] entries from a lattice path covering `0..lattice.len()`.
fn build_plain_segments(
    lattice: &Lattice<'_>,
    path: &[u32],
    range_start: usize,
    view: View<'_>,
) -> Option<Vec<SegmentPlan>> {
    let specials = *view.specials();
    let mut segments = Vec::new();
    let mut segment_start = 0usize;
    let mut left_context = Some(specials.bos_right);
    let mut shown = String::new();
    let mut nodes = path
        .iter()
        .filter_map(|&index| lattice.node(index))
        .peekable();
    while let Some(node) = nodes.next() {
        lattice.write_output(node, &mut shown);
        let next = nodes.peek().copied();
        if next.is_some_and(|next| !lattice.is_boundary(node, next)) {
            continue;
        }
        let right_id = next.map_or(specials.eos_left, |next| next.left);
        segments.push(SegmentPlan {
            range: range_start + segment_start..range_start + node.end,
            left_context,
            right_context: Some(right_id),
            shown: std::mem::take(&mut shown),
            searched: true,
            clean_reading: None,
            raw_fallback: None,
        });
        segment_start = node.end;
        left_context = Some(node.right);
    }
    if segment_start != lattice.len() || segments.is_empty() {
        return None;
    }
    Some(segments)
}

/// Locates the exact byte offset of an unconsumed 1-character stray consonant
/// node at `local_idx` inside the concatenated `segments` surface.
///
/// Accepts either `NodeKind::Literal` or a 1-character identity dictionary
/// entry (e.g. `w -> w`) covering strictly `local_idx..local_idx + 1` whose
/// emitted surface is `ch`. Returns `None` if `local_idx` was consumed by a
/// multi-character dictionary/ephemeral word or rewritten to another surface.
fn find_literal_stray_byte_offset(
    segments: &[SegmentPlan],
    path: &[u32],
    lattice: &Lattice<'_>,
    range_start: usize,
    local_idx: usize,
    ch: char,
) -> Option<usize> {
    let is_stray_node = |node: &Node| -> bool {
        if node.start != local_idx || node.end != local_idx + 1 {
            return false;
        }
        if node.kind == NodeKind::Literal {
            return true;
        }
        let mut out = String::new();
        lattice.write_output(node, &mut out);
        out.len() == 1 && out.as_bytes()[0] == ch as u8
    };
    let has_stray_node = path
        .iter()
        .filter_map(|&idx| lattice.node(idx))
        .any(is_stray_node);
    if !has_stray_node {
        return None;
    }
    let abs_idx = range_start + local_idx;
    let mut byte_offset = 0usize;
    for seg in segments {
        if seg.range.start <= abs_idx && abs_idx < seg.range.end {
            if seg.range.start == abs_idx && seg.range.end == abs_idx + 1 {
                if seg.shown.len() == 1 && seg.shown.as_bytes()[0] == ch as u8 {
                    return Some(byte_offset);
                }
                return None;
            }
            // Multi-char segment containing the stray node: reconstruct from
            // path nodes first for exact byte positioning.
            let seg_local_start = seg.range.start.saturating_sub(range_start);
            let seg_local_end = seg.range.end.saturating_sub(range_start);
            let mut reconstructed = String::new();
            let mut literal_offset_in_seg: Option<usize> = None;
            for node in path.iter().filter_map(|&idx| lattice.node(idx)) {
                if node.start >= seg_local_start && node.end <= seg_local_end {
                    if is_stray_node(node) {
                        literal_offset_in_seg = Some(reconstructed.len());
                    }
                    lattice.write_output(node, &mut reconstructed);
                }
            }
            if reconstructed == seg.shown {
                return literal_offset_in_seg.map(|off| byte_offset + off);
            }
            // Segment surface was replaced by bias/recombination: only accept
            // when `ch` appears uniquely inside `seg.shown`.
            let mut matches = seg.shown.match_indices(ch);
            if let (Some((first, _)), None) = (matches.next(), matches.next()) {
                return Some(byte_offset + first);
            }
            return None;
        }
        byte_offset += seg.shown.len();
    }
    None
}

/// Keeps one candidate per surface, at the position of its first occurrence.
/// When the same surface was generated more than once, the lowest cost and
/// what came with it (source, boundaries, words) are kept. A candidate with an empty surface would
/// commit nothing and is dropped.
fn merge_duplicates(generated: Vec<Candidate>) -> Vec<Candidate> {
    let mut unique: Vec<Candidate> = Vec::with_capacity(generated.len());
    let mut position: HashMap<String, usize> = HashMap::with_capacity(generated.len());
    for candidate in generated {
        if candidate.surface.is_empty() {
            continue;
        }
        match position.get(&candidate.surface) {
            Some(&index) => {
                if let Some(kept) = unique.get_mut(index) {
                    if candidate.cost < kept.cost {
                        *kept = candidate;
                    }
                }
            }
            None => {
                position.insert(candidate.surface.clone(), unique.len());
                unique.push(candidate);
            }
        }
    }
    unique
}

fn is_permutation(order: &[usize], len: usize) -> bool {
    if order.len() != len {
        return false;
    }
    let mut seen = vec![false; len];
    for &index in order {
        match seen.get_mut(index) {
            Some(slot) if !*slot => *slot = true,
            _ => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(Vec<(&'static str, CandidateSource, i64)>);

    impl CandidateGenerator for Fixed {
        fn generate(
            &self,
            _dictionary: &Dictionary,
            _request: &SegmentRequest<'_>,
            out: &mut Vec<Candidate>,
        ) {
            for &(surface, source, cost) in &self.0 {
                out.push(Candidate {
                    cost,
                    ..Candidate::form(surface.to_owned(), source)
                });
            }
        }
    }

    struct FixedOrder(Vec<usize>);

    impl Ranker for FixedOrder {
        fn rank(&self, _request: &SegmentRequest<'_>, _candidates: &[Candidate]) -> Vec<usize> {
            self.0.clone()
        }
    }

    const REQUEST: SegmentRequest<'static> = SegmentRequest {
        reading: "よみ",
        spelling: "yomi",
        left_context: None,
        right_context: None,
        with_words: false,
        sentence: None,
    };

    fn engine(generators: Vec<Box<dyn CandidateGenerator>>, ranker: Box<dyn Ranker>) -> Engine {
        Engine::with_parts(Dictionary::builtin(), generators, ranker)
    }

    fn summary(listed: &[ListedCandidate]) -> Vec<(u64, &str)> {
        listed.iter().map(|c| (c.id, c.surface.as_str())).collect()
    }

    fn displayed(engine: &Engine, reading: &str) -> String {
        let reading = Reading::untyped(reading);
        let segments = engine.convert(&reading, 0..reading.len());
        let texts: Vec<&str> = segments
            .iter()
            .map(|segment| segment.candidates[0].surface.as_str())
            .collect();
        texts.join("|")
    }

    #[test]
    fn engine_is_shareable_between_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Engine>();
    }

    #[test]
    fn duplicates_are_merged_keeping_the_lowest_cost_and_its_source() {
        let engine = engine(
            vec![
                Box::new(Fixed(vec![
                    ("甲", CandidateSource::Composed, 300),
                    ("乙", CandidateSource::BaseVocabulary, 200),
                ])),
                Box::new(Fixed(vec![
                    ("甲", CandidateSource::BaseVocabulary, 100),
                    ("乙", CandidateSource::KanaFallback, 900),
                    ("", CandidateSource::KanaFallback, 0),
                ])),
            ],
            Box::new(DictionaryFirstRanker),
        );
        let listed = engine.candidates(&REQUEST);
        assert_eq!(summary(&listed), [(1, "甲"), (2, "乙")]);
        assert_eq!(listed[0].source, CandidateSource::BaseVocabulary);
        assert_eq!(listed[0].cost, 100);
        assert_eq!(listed[1].source, CandidateSource::BaseVocabulary);
        assert_eq!(listed[1].cost, 200);
    }

    #[test]
    fn ids_follow_generation_order_not_display_order() {
        let engine = engine(
            vec![Box::new(Fixed(vec![
                ("高", CandidateSource::BaseVocabulary, 3),
                ("低", CandidateSource::BaseVocabulary, 1),
                ("中", CandidateSource::BaseVocabulary, 2),
            ]))],
            Box::new(DictionaryFirstRanker),
        );
        assert_eq!(
            summary(&engine.candidates(&REQUEST)),
            [(2, "低"), (3, "中"), (1, "高")]
        );
    }

    #[test]
    fn the_list_is_never_empty() {
        let engine = engine(Vec::new(), Box::new(DictionaryFirstRanker));
        let listed = engine.candidates(&REQUEST);
        assert_eq!(summary(&listed), [(1, "よみ")]);
        assert_eq!(listed[0].source, CandidateSource::KanaFallback);
    }

    #[test]
    fn a_ranker_cannot_add_drop_or_repeat_candidates() {
        let generators = || -> Vec<Box<dyn CandidateGenerator>> {
            vec![Box::new(Fixed(vec![
                ("一", CandidateSource::BaseVocabulary, 0),
                ("二", CandidateSource::BaseVocabulary, 0),
                ("三", CandidateSource::BaseVocabulary, 0),
            ]))]
        };
        // A valid permutation is applied.
        let valid = engine(generators(), Box::new(FixedOrder(vec![2, 0, 1])));
        assert_eq!(
            summary(&valid.candidates(&REQUEST)),
            [(3, "三"), (1, "一"), (2, "二")]
        );
        // Anything else falls back to generation order.
        for bad in [
            vec![],
            vec![0, 1],
            vec![0, 0, 1],
            vec![0, 1, 3],
            vec![0, 1, 2, 2],
        ] {
            let invalid = engine(generators(), Box::new(FixedOrder(bad)));
            assert_eq!(
                summary(&invalid.candidates(&REQUEST)),
                [(1, "一"), (2, "二"), (3, "三")]
            );
        }
    }

    #[test]
    fn segments_cover_the_reading_without_gaps() {
        let engine = Engine::new();
        for text in [
            "きょうはいしゃにいく",
            "へにょ",
            "3にん",
            "Mac",
            "。",
            "へにょがあるMac123。きょう",
        ] {
            let reading = Reading::untyped(text);
            let segments = engine.convert(&reading, 0..reading.len());
            assert!(!segments.is_empty());
            let mut next = 0;
            for segment in &segments {
                assert_eq!(segment.range.start, next, "{text}");
                assert!(segment.range.end > segment.range.start);
                assert!(!segment.candidates.is_empty());
                next = segment.range.end;
            }
            assert_eq!(next, reading.len(), "{text}");
        }
        let empty = Reading::untyped("");
        assert!(engine.convert(&empty, 0..0).is_empty());
    }

    #[test]
    fn a_plan_names_the_segments_and_what_they_show_without_listing_candidates() {
        let engine = Engine::new();
        let reading = Reading::untyped("きょうはいしゃにいく");
        let plan = engine.plan(&reading, 0..reading.len());
        let planned: Vec<(Range<usize>, &str)> = plan
            .segments
            .iter()
            .map(|segment| (segment.range.clone(), segment.shown.as_str()))
            .collect();
        assert_eq!(
            planned,
            [(0..4, "今日は"), (4..8, "医者に"), (8..10, "行く")]
        );
        // Each list starts with what the plan shows, and listing is the
        // same as converting at once.
        let at_once = engine.convert(&reading, 0..reading.len());
        for (index, segment) in plan.segments.iter().enumerate() {
            let listed = engine.list(&reading, &plan, index).unwrap();
            assert_eq!(listed.candidates[0].surface, segment.shown);
            assert_eq!(listed, at_once[index]);
            assert_eq!(engine.list(&reading, &plan, index).unwrap(), listed);
        }
        assert!(engine.list(&reading, &plan, 3).is_none());

        // A part of the reading: ranges are positions in the whole reading.
        let plan = engine.plan(&reading, 4..10);
        let ranges: Vec<Range<usize>> = plan.segments.iter().map(|s| s.range.clone()).collect();
        assert_eq!(ranges, [4..8, 8..10]);
        assert!(engine.plan(&reading, 3..3).segments.is_empty());

        // Too long to search: one segment that shows the reading.
        let text = "か".repeat(MAX_READING_CHARS + 1);
        let long = Reading::untyped(&text);
        let plan = engine.plan(&long, 0..long.len());
        assert_eq!(plan.segments.len(), 1);
        assert_eq!(plan.segments[0].shown, text);
        assert_eq!(engine.list(&long, &plan, 0).unwrap().candidates.len(), 2);
    }

    #[test]
    fn the_same_reading_gives_the_same_segments_and_lists() {
        let engine = Engine::new();
        let reading = Reading::untyped("わたしのなまえはなかのです");
        let first = engine.convert(&reading, 0..reading.len());
        for _ in 0..3 {
            assert_eq!(engine.convert(&reading, 0..reading.len()), first);
        }
        // A second engine too: nothing depends on the instance.
        assert_eq!(Engine::new().convert(&reading, 0..reading.len()), first);
    }

    #[test]
    fn a_reading_over_the_limit_is_one_segment_with_the_reading_and_its_katakana() {
        let engine = Engine::new();
        let text = "か".repeat(MAX_READING_CHARS + 1);
        let reading = Reading::untyped(&text);
        let segments = engine.convert(&reading, 0..reading.len());
        assert_eq!(segments.len(), 1);
        assert_eq!(
            summary(&segments[0].candidates),
            [(1, text.as_str()), (2, to_katakana(&text).as_str())]
        );
        let latin = Reading::untyped(&"A".repeat(MAX_READING_CHARS + 1));
        let segments = engine.convert(&latin, 0..latin.len());
        assert_eq!(segments[0].candidates.len(), 1);
        // At the limit the reading is still searched.
        let at_limit = Reading::untyped(&"か".repeat(MAX_READING_CHARS));
        let segments = engine.convert(&at_limit, 0..at_limit.len());
        assert!(segments.iter().all(|s| s.range.len() <= MAX_READING_CHARS));
        assert!(segments[0].candidates.len() > 2);
    }

    #[test]
    fn a_fixed_range_is_one_segment_whatever_the_boundary_rules_say() {
        let engine = Engine::new();
        let reading = Reading::untyped("きょうはいしゃにいく");
        let one = engine.convert_as_one(&reading, 0..8);
        assert_eq!(one.range, 0..8);
        assert_eq!(one.candidates[0].surface, "今日は医者に");
        assert_eq!(
            displayed(&engine, "きょうはいしゃにいく"),
            "今日は|医者に|行く"
        );
    }

    #[test]
    fn readings_are_derived_from_committed_text() {
        let engine = Engine::new();
        assert_eq!(
            engine.reading_of("今日は医者に行く").as_deref(),
            Some("きょうはいしゃにいく")
        );
        assert_eq!(engine.reading_of("ポスター").as_deref(), Some("ぽすたー"));
        assert_eq!(
            engine.reading_of("3人でMac。").as_deref(),
            Some("3にんでMac。")
        );
        assert_eq!(engine.reading_of("𠮷野家").as_deref(), Some("よしのや"));
        // A character no entry has, and nothing at all.
        assert_eq!(engine.reading_of("鬱"), None);
        assert_eq!(engine.reading_of(""), None);
    }

    #[test]
    fn the_builtin_engine_never_emits_the_reserved_ephemeral_source() {
        let engine = Engine::new();
        for text in [
            "にほんご",
            "かんじ",
            "こうするひつようがある",
            "すし",
            "へにょ",
            "123",
        ] {
            let reading = Reading::untyped(text);
            for segment in engine.convert(&reading, 0..reading.len()) {
                assert!(segment
                    .candidates
                    .iter()
                    .all(|c| c.source != CandidateSource::EphemeralVocabulary));
            }
        }
    }

    #[test]
    fn non_kana_segments_keep_reading_and_widths_without_half_width_katakana_symbols() {
        let engine = Engine::new();
        for (reading, spelling, expected_present) in [
            (".", ".", vec![".", "．"]),
            ("。", ".", vec!["。", "．", "."]),
            ("-", "-", vec!["-", "－"]),
            ("ー", "-", vec!["ー", "－", "-"]),
            ("123", "123", vec!["123", "１２３"]),
            ("Mac", "Mac", vec!["Mac", "Ｍａｃ"]),
            ("\u{301C}", "~", vec!["\u{301C}", "\u{FF5E}", "~"]),
            ("§", "§", vec!["§"]),
        ] {
            let listed = engine.candidates(&SegmentRequest::new(reading, spelling));
            let surfs: Vec<&str> = listed.iter().map(|c| c.surface.as_str()).collect();
            for wanted in expected_present {
                assert!(
                    surfs.contains(&wanted),
                    "{reading}/{spelling}: missing {wanted} in {surfs:?}"
                );
            }
            assert!(
                !surfs.iter().any(|s| s.contains('｡') || s.contains('ｰ')),
                "{reading}/{spelling}: unexpected half-width katakana symbol in {surfs:?}"
            );
        }
    }

    #[test]
    fn ephemeral_promotion_compares_effective_costs_consistently_in_plan_and_one_segment() {
        use crate::context::{AdaptationTable, SessionFeatures, WorkContext};

        let engine = Engine::new();
        let reading = Reading::untyped("かんじ");
        let multi = Reading::untyped("きょうはかんじ");

        // Context has BOTH base word 漢字 (cheaper) and OOV ephemeral カンジ:
        // plan_with (Space) and convert_as_one_with (Ctrl+J) must agree on 漢字 #1,
        // both for a single segment and inside a multi-segment sentence.
        let both_ctx = WorkContext::extract(engine.dictionary().view(), 1, "カンジと漢字");
        let both_bias = ConversionBias::from_session(
            SessionFeatures::WORK_CONTEXT,
            &both_ctx,
            "",
            &AdaptationTable::default(),
            None,
            "きょうはかんじ",
        )
        .map(Arc::new);

        let plan = engine.plan_with(&reading, 0..reading.len(), both_bias.clone(), None);
        let listed = engine.list(&reading, &plan, 0).unwrap();
        let one = engine.convert_as_one_with(&reading, 0..reading.len(), None, both_bias.clone());
        assert_eq!(plan.segments[0].shown, "漢字");
        assert_eq!(listed.candidates[0].surface, "漢字");
        assert_eq!(one.candidates[0].surface, "漢字");
        assert!(listed
            .candidates
            .iter()
            .any(|c| c.surface == "カンジ" && c.source == CandidateSource::EphemeralVocabulary));

        // Multi-segment case exercises the per-segment loop directly.
        let multi_plan = engine.plan_with(&multi, 0..multi.len(), both_bias, None);
        assert_eq!(multi_plan.segments.len(), 2);
        assert_eq!(multi_plan.segments[1].shown, "漢字");
        let seg1_list = engine.list(&multi, &multi_plan, 1).unwrap();
        assert_eq!(seg1_list.candidates[0].surface, "漢字");

        // Context has ONLY OOV ephemeral カンジ (without 漢字):
        // both plan_with and convert_as_one_with promote カンジ cleanly to #1.
        let eph_only_ctx = WorkContext::extract(engine.dictionary().view(), 1, "カンジ");
        let eph_only_bias = ConversionBias::from_session(
            SessionFeatures::WORK_CONTEXT,
            &eph_only_ctx,
            "",
            &AdaptationTable::default(),
            None,
            "きょうはかんじ",
        )
        .map(Arc::new);

        let plan = engine.plan_with(&reading, 0..reading.len(), eph_only_bias.clone(), None);
        let listed = engine.list(&reading, &plan, 0).unwrap();
        let one =
            engine.convert_as_one_with(&reading, 0..reading.len(), None, eph_only_bias.clone());
        assert_eq!(plan.segments[0].shown, "カンジ");
        assert_eq!(listed.candidates[0].surface, "カンジ");
        assert_eq!(
            listed.candidates[0].source,
            CandidateSource::EphemeralVocabulary
        );
        assert_eq!(one.candidates[0].surface, "カンジ");
        assert_eq!(
            one.candidates[0].source,
            CandidateSource::EphemeralVocabulary
        );

        let multi_plan = engine.plan_with(&multi, 0..multi.len(), eph_only_bias, None);
        assert_eq!(multi_plan.segments.len(), 2);
        assert_eq!(multi_plan.segments[1].shown, "カンジ");
        let seg1_list = engine.list(&multi, &multi_plan, 1).unwrap();
        assert_eq!(seg1_list.candidates[0].surface, "カンジ");
        assert_eq!(
            seg1_list.candidates[0].source,
            CandidateSource::EphemeralVocabulary
        );
    }

    #[test]
    fn lm_reranker_promotes_preferred_path_falls_back_on_error_and_floors_unscored_paths() {
        struct MockLm {
            mode: MockMode,
        }
        enum MockMode {
            Prefer(&'static str, f32),
            Timeout,
            BadLen,
            NonFinite,
        }
        impl SentenceReranker for MockLm {
            fn score_candidates(&self, surfaces: &[&str], budget_ms: u32) -> Option<Vec<f32>> {
                assert_eq!(budget_ms, LM_RERANK_BUDGET_MS);
                assert!(surfaces.len() <= LM_RERANK_TOP_K);
                match self.mode {
                    MockMode::Prefer(target, boost) => Some(
                        surfaces
                            .iter()
                            .map(|&s| if s == target { boost } else { -20.0 })
                            .collect(),
                    ),
                    MockMode::Timeout => None,
                    MockMode::BadLen => Some(vec![0.0]),
                    MockMode::NonFinite => Some(vec![f32::NAN; surfaces.len()]),
                }
            }

            fn label(&self) -> &str {
                "mock-lm"
            }
        }

        let engine = Engine::new();
        let reading = Reading::untyped("ぽすたーをする");
        // Baseline chooses ポスターをする.
        assert_eq!(displayed(&engine, "ぽすたーをする"), "ポスターを|する");

        // Mock LM strongly prefers ポスターを刷る -> promoted to top1!
        let prefer = MockLm {
            mode: MockMode::Prefer("ポスターを刷る", 50.0),
        };
        let segs = engine.convert_with_lm(&reading, 0..reading.len(), Some(&prefer));
        let shown: Vec<&str> = segs
            .iter()
            .map(|s| s.candidates[0].surface.as_str())
            .collect();
        assert_eq!(shown, ["ポスターを", "刷る"]);

        // Timeout / wrong length / NaN fall back cleanly to baseline.
        for mode in [MockMode::Timeout, MockMode::BadLen, MockMode::NonFinite] {
            let lm = MockLm { mode };
            let segs = engine.convert_with_lm(&reading, 0..reading.len(), Some(&lm));
            let shown: Vec<&str> = segs
                .iter()
                .map(|s| s.candidates[0].surface.as_str())
                .collect();
            assert_eq!(shown, ["ポスターを", "する"]);
        }

        // Direct check of unscored-path floor: 10 paths where top-8 get LM
        // penalties and paths 8..10 are unscored. Unscored paths must stay
        // strictly worse than best_topk.
        let make_path = |cost: i64, name: &str| SentencePath {
            cost,
            words: vec![crate::candidate::Word {
                reading: name.to_owned(),
                surface: name.to_owned(),
                left: 0,
                right: 0,
                cost: cost as i32,
                from_dictionary: true,
            }],
            segments: std::iter::once(0..1).collect(),
        };
        let paths: Vec<SentencePath> = (0..10)
            .map(|i| make_path(1000 + i as i64 * 10, &format!("p{i}")))
            .collect();
        let mut costs: Vec<i64> = paths.iter().map(|p| p.cost).collect();
        // Make p7 score highest (0.0) while p0..p6 score -50.0 (penalty 10000).
        // Best top-K becomes p7 = 1070 + 0 = 1070.
        // Without flooring, unscored p8 (1080) would beat p0..p6, and if p7
        // had cost 1090 while p8 had 1085 (Wait: p8 >= p7 initially, but if
        // p7 also gets a non-zero penalty because p0 had higher LM score but
        // higher base cost, e.g. p0=1000 score=-2.0 -> 1400, p7=1070 score=0 ->
        // 1070, or p0=1000 score=-10 -> 3000 and p7=1070 score=-9 -> 2870? No,
        // max is -9 so p7 penalty is 0; try p0=1000 score=-10 (pen 2000 -> 3000),
        // p7=1070 score=-5 (pen 1000 -> 2070) vs max=0 at p6=1060? No max=0 gives
        // p6 cost 1060 <= 1080. What if p7=1070 has score=0 and p0..p6 have -5,
        // OR what if p6 has base=1060, p7 has base=1070, p8 has base=1075, and
        // p7 has score=0 (cost 1070)? Wait: when can unscored p8 beat best_topk?
        // When best_topk > base[8]! Example: p0..p7 have base 1000..1070, p8 has
        // base 1080; p7 (1070) gets score=0 -> 1070, still < 1080! Wait: what if
        // p7 has base 1070, score -1 (penalty 200 -> 1270), and p0 has base 1000,
        // score -2 (penalty 400 -> 1400), and max is at p6 (base 1060, score 0 -> 1060)?
        // Wait: max_score always has penalty 0! So best_topk <= base[argmax] <= base[unscored]!
        // Actually if base[argmax] == base[unscored] (tie at boundary), flooring
        // raises unscored to best_topk + 1 so top-K strictly wins ties too!
        let engine = Engine::new();
        let view = engine.dictionary().view();
        let mut tied_costs = vec![1000i64; 10];
        let tie_lm = MockLm {
            mode: MockMode::Prefer("p3", 10.0),
        };
        apply_lm_rerank(view, &mut tied_costs, &paths, &tie_lm, None);
        assert_eq!(tied_costs[3], 1000);
        assert!(tied_costs[8] >= 1001);
        assert!(tied_costs[9] >= 1001);

        let lm = MockLm {
            mode: MockMode::Prefer("p7", 10.0),
        };
        apply_lm_rerank(view, &mut costs, &paths, &lm, None);
        let winner = costs
            .iter()
            .enumerate()
            .min_by_key(|&(i, &c)| (c, i))
            .unwrap()
            .0;
        assert_eq!(winner, 7);
    }

    #[test]
    fn heteronym_reading_prior_penalizes_rare_same_pos_readings_only() {
        use crate::dict::compile::{compile, Source};
        use crate::dict::Image;

        let meta = "label\theteronym-test\nbos_right_id\t0\neos_left_id\t0\n\
            unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
        let connection = "3 3\n* * 100\n";
        let boundary = "* * 1\n";
        // Surface "汚し" has two POS=(1,1) readings ("よごし" common cost 2000,
        // "けがし" rarer cost 3500) plus an unrelated POS=(2,2) reading
        // ("きたなし" cost 100) that MUST NOT pollute POS=(1,1).
        // Surface "怪我" is monosemous under POS=(1,1).
        let entries = "よごし\t汚し\t1\t1\t2000\n\
            けがし\t汚し\t1\t1\t3500\n\
            きたなし\t汚し\t2\t2\t100\n\
            けが\t怪我\t1\t1\t2500\n";
        let bytes = compile(&Source {
            meta,
            entries: &[entries],
            connection,
            boundary,
        })
        .expect("compile heteronym test dict")
        .image;
        let dict = Dictionary::from_image(Image::new(bytes)).expect("open heteronym test dict");
        let view = dict.view();

        let word_path =
            |reading: &str, surface: &str, pos: u16, cost: i32, from_dict: bool| SentencePath {
                cost: i64::from(cost),
                words: vec![crate::candidate::Word {
                    reading: reading.to_owned(),
                    surface: surface.to_owned(),
                    left: pos,
                    right: pos,
                    cost,
                    from_dictionary: from_dict,
                }],
                segments: std::iter::once(0..1).collect(),
            };

        // 1. Monosemous kanji word, kana word, and non-dictionary word -> exact 0.0.
        let p_kega = word_path("けが", "怪我", 1, 2500, true);
        let p_kana = word_path("けが", "けが", 1, 2500, true);
        let p_synth = word_path("けがし", "汚し", 1, 3500, false);
        assert_eq!(heteronym_log_reading_prior(view, &p_kega), 0.0);
        assert_eq!(heteronym_log_reading_prior(view, &p_kana), 0.0);
        assert_eq!(heteronym_log_reading_prior(view, &p_synth), 0.0);

        // 2. Same-POS heteronym "汚し" at POS=(1,1): ignores cross-POS "きたなし" (cost 100);
        //    primary reading "よごし" pays exact 0.0 (zero rendaku/primary bias),
        //    while rarer secondary reading "けがし" pays -(3500 - 2000)/500 = -3.0.
        let p_yogoshi = word_path("よごし", "汚し", 1, 2000, true);
        let p_kegashi = word_path("けがし", "汚し", 1, 3500, true);
        let lp_yogoshi = heteronym_log_reading_prior(view, &p_yogoshi);
        let lp_kegashi = heteronym_log_reading_prior(view, &p_kegashi);
        assert_eq!(lp_yogoshi, 0.0);
        assert!((lp_kegashi - (-3.0)).abs() < 1e-6);

        // 3. Through apply_lm_rerank: moderate surface-LM boost (+1.2 nats) to rare-reading
        //    "汚し" is offset by the Bayesian reading prior -> "怪我" stays top-1;
        //    a genuinely strong contextual boost (+10.0 nats) still promotes "汚し" (no banning).
        struct FixedScores(Vec<f32>);
        impl SentenceReranker for FixedScores {
            fn score_candidates(&self, _surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                Some(self.0.clone())
            }
            fn label(&self) -> &str {
                "fixed"
            }
        }
        let paths = vec![
            word_path("けが", "怪我", 1, 2500, true),
            word_path("けがし", "汚し", 1, 3500, true),
        ];
        let mut moderate_costs = vec![2500i64, 2550i64];
        apply_lm_rerank(
            view,
            &mut moderate_costs,
            &paths,
            &FixedScores(vec![-20.0, -18.8]),
            None,
        );
        assert!(
            moderate_costs[0] < moderate_costs[1],
            "moderate surface-only heteronym inflation must not override monosemous candidate: {moderate_costs:?}"
        );

        let mut strong_costs = vec![2500i64, 2550i64];
        apply_lm_rerank(
            view,
            &mut strong_costs,
            &paths,
            &FixedScores(vec![-20.0, -10.0]),
            None,
        );
        assert!(
            strong_costs[1] < strong_costs[0],
            "strong contextual LM evidence must still promote valid heteronym reading: {strong_costs:?}"
        );
    }

    #[test]
    fn kana_word_split_into_secondary_heteronym_is_not_lm_promoted() {
        use crate::dict::compile::{compile, Source};
        use crate::dict::Image;

        let meta = "label\tkana-split-test\nbos_right_id\t0\neos_left_id\t0\n\
            unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
        let connection = "3 3\n* * 100\n";
        let boundary = "* * 1\n";
        // "今日" has primary reading "きょう" (cost 121) and secondary reading
        // "こんにち" (cost 785) at the same POS=(1,1).
        // "こんにちは" is a lexicalized kana entry at POS=(2,2).
        let entries = "きょう\t今日\t1\t1\t121\n\
            こんにち\t今日\t1\t1\t785\n\
            は\tは\t2\t2\t500\n\
            こんにちは\tこんにちは\t2\t2\t1316\n\
            の\tの\t2\t2\t500\n";
        let bytes = compile(&Source {
            meta,
            entries: &[entries],
            connection,
            boundary,
        })
        .expect("compile kana-split test dict")
        .image;
        let dict = Dictionary::from_image(Image::new(bytes)).expect("open kana-split test dict");
        let view = dict.view();

        let make_word =
            |reading: &str, surface: &str, pos: u16, cost: i32| crate::candidate::Word {
                reading: reading.to_owned(),
                surface: surface.to_owned(),
                left: pos,
                right: pos,
                cost,
                from_dictionary: true,
            };

        // 1. Standalone "こんにちは": splitting the base #1 lexicalized kana word
        //    into secondary heteronym "今日(こんにち) + は" must not be promoted
        //    by a surface-only LM scoring "きょうは", while keeping "今日は" in paths.
        let p_greet = SentencePath {
            cost: 1500,
            words: vec![make_word("こんにちは", "こんにちは", 2, 1316)],
            segments: std::iter::once(0..1).collect(),
        };
        let p_kyouwa = SentencePath {
            cost: 2200,
            words: vec![
                make_word("こんにち", "今日", 1, 785),
                make_word("は", "は", 2, 500),
            ],
            segments: std::iter::once(0..2).collect(),
        };
        assert!(splits_kana_word_into_secondary_heteronym(
            view, &p_greet, &p_kyouwa
        ));
        struct FixedScores(Vec<f32>);
        impl SentenceReranker for FixedScores {
            fn score_candidates(&self, _surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                Some(self.0.clone())
            }
            fn label(&self) -> &str {
                "fixed"
            }
        }
        let mut costs = vec![1500i64, 2200i64];
        apply_lm_rerank(
            view,
            &mut costs,
            &[p_greet, p_kyouwa],
            &FixedScores(vec![-19.25, -7.12]),
            None,
        );
        assert!(
            costs[0] < costs[1],
            "surface-only LM must not replace base #1 こんにちは with split heteronym 今日は: {costs:?}"
        );

        // 2. Primary reading "きょうは" -> "今日(きょう) + は" has prior 0.0 -> never clamped.
        let p_kyou_kana = SentencePath {
            cost: 1800,
            words: vec![
                make_word("きょう", "きょう", 1, 1200),
                make_word("は", "は", 2, 500),
            ],
            segments: std::iter::once(0..2).collect(),
        };
        let p_kyou_kanji = SentencePath {
            cost: 1900,
            words: vec![
                make_word("きょう", "今日", 1, 121),
                make_word("は", "は", 2, 500),
            ],
            segments: std::iter::once(0..2).collect(),
        };
        assert!(!splits_kana_word_into_secondary_heteronym(
            view,
            &p_kyou_kana,
            &p_kyou_kanji
        ));

        // 3. Genuine "こんにちの" where base is already "今日(こんにち) + の" is untouched.
        let p_konnichi_kanji = SentencePath {
            cost: 1400,
            words: vec![
                make_word("こんにち", "今日", 1, 785),
                make_word("の", "の", 2, 500),
            ],
            segments: std::iter::once(0..2).collect(),
        };
        let p_konnichi_kana = SentencePath {
            cost: 1900,
            words: vec![
                make_word("こんにち", "こんにち", 1, 1400),
                make_word("の", "の", 2, 500),
            ],
            segments: std::iter::once(0..2).collect(),
        };
        assert!(!splits_kana_word_into_secondary_heteronym(
            view,
            &p_konnichi_kanji,
            &p_konnichi_kana
        ));
    }

    #[test]
    fn lm_sanity_veto_blocks_catastrophic_uncontextualized_bias_only() {
        use crate::dict::compile::{compile, Source};
        use crate::dict::Image;
        use crate::key::{Key, KeyEvent};
        use crate::learner::PersonalLearner;
        use crate::session::Session;
        use crate::SessionFeatures;

        let meta = "label\tveto-test\nbos_right_id\t0\neos_left_id\t0\n\
            unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
        let connection = "3 3\n* * 100\n";
        let boundary = "* * 1\n";
        // Two readings: "そう" -> "そう" (cost 1000) / "沿う" (cost 2000),
        //               "かんじ" -> "感じ" (cost 1000),
        //               "しよう" -> "仕様" (cost 1000) / "使用" (cost 1500),
        //               "を" -> "を" (cost 500).
        let entries = "そう\tそう\t1\t1\t1000\n\
            そう\t沿う\t2\t2\t2000\n\
            かんじ\t感じ\t1\t1\t1000\n\
            しよう\t仕様\t1\t1\t1000\n\
            しよう\t使用\t1\t1\t1500\n\
            を\tを\t1\t1\t500\n";
        let bytes = compile(&Source {
            meta,
            entries: &[entries],
            connection,
            boundary,
        })
        .expect("compile veto test dict")
        .image;
        let dict = Dictionary::from_image(Image::new(bytes)).expect("open veto test dict");
        let engine = Arc::new(Engine::with_dictionary(dict));

        struct ScoreTableLm;
        impl SentenceReranker for ScoreTableLm {
            fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                Some(
                    surfaces
                        .iter()
                        .map(|&s| match s {
                            "そう感じ" => -10.0,
                            "沿う感じ" => -25.0, // -15.0 nats -> catastrophic veto
                            "感じそう" => -10.0,
                            "感じ沿う" => -25.0, // -15.0 nats -> allowed when explicit M4 pair
                            "仕様を" => -10.0,
                            "使用を" => -13.0, // -3.0 nats -> legitimate homophone
                            "そう" => -5.0,
                            "沿う" => -20.0, // standalone single segment -> never vetoed
                            _ => -15.0,
                        })
                        .collect(),
                )
            }
            fn label(&self) -> &str {
                "score-table"
            }
        }
        let lm: Arc<dyn SentenceReranker> = Arc::new(ScoreTableLm);

        let type_str = |s: &mut Session, text: &str| {
            for ch in text.chars() {
                s.handle_key(KeyEvent::plain(Key::Char(ch)));
            }
        };

        // 1. B2 work-context ("沿う") on multi-segment "そうかんじ" is vetoed by LM (-15 nats).
        let mut s_b2 = Session::new(Arc::clone(&engine));
        s_b2.set_lm(Some(Arc::clone(&lm)));
        s_b2.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        s_b2.set_context(1, "沿う");
        type_str(&mut s_b2, "soukanji");
        let (b2_preedit, b2_count) = {
            let b2_resp = s_b2.handle_key(KeyEvent::plain(Key::Space));
            (b2_resp.preedit.to_owned(), b2_resp.candidate_count as usize)
        };
        assert_eq!(b2_preedit, "そう感じ");
        assert!(
            (0..b2_count)
                .filter_map(|i| s_b2.candidate(i))
                .any(|c| c.text == "沿う"),
            "vetoed candidate must remain selectable (never banned)"
        );

        // 2. Legitimate same-POS homophone B2 ("使用") at -3 nats STILL succeeds.
        let mut s_ok = Session::new(Arc::clone(&engine));
        s_ok.set_lm(Some(Arc::clone(&lm)));
        s_ok.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        s_ok.set_context(1, "使用");
        type_str(&mut s_ok, "shiyouwo");
        assert_eq!(
            s_ok.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "使用を"
        );

        // 3. M3 session adaptation + M4 unigram learning ("そう" -> "沿う"):
        //    - Standalone single-segment "そう" still promotes "沿う".
        //    - Multi-segment "そうかんじ" is vetoed back to "そう感じ".
        let learner = Arc::new(PersonalLearner::new());
        let mut s_learn = Session::new(Arc::clone(&engine));
        s_learn.set_lm(Some(Arc::clone(&lm)));
        s_learn.set_learner(Some(Arc::clone(&learner)));
        s_learn.set_features(
            SessionFeatures::SESSION_ADAPTATION
                | SessionFeatures::PERSONAL_LEARNING
                | SessionFeatures::LM_RERANK,
        );
        type_str(&mut s_learn, "sou");
        let (list_id, count) = {
            let resp = s_learn.handle_key(KeyEvent::plain(Key::Space));
            (resp.candidate_list_id, resp.candidate_count as usize)
        };
        let sou_id = (0..count)
            .filter_map(|i| s_learn.candidate(i))
            .find(|c| c.text == "沿う")
            .expect("沿う candidate")
            .id;
        s_learn
            .select_candidate(list_id, sou_id)
            .expect("select 沿う");
        s_learn.handle_key(KeyEvent::plain(Key::Enter));

        // Standalone single-segment still honors M3/M4 choice.
        type_str(&mut s_learn, "sou");
        assert_eq!(
            s_learn.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "沿う"
        );
        s_learn.cancel();

        // Multi-segment under M3+M4 is vetoed back to "そう感じ".
        type_str(&mut s_learn, "soukanji");
        assert_eq!(
            s_learn.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "そう感じ"
        );

        // Fresh session with M4 personal unigram only (no M3) is also vetoed.
        let mut s_m4 = Session::new(Arc::clone(&engine));
        s_m4.set_lm(Some(Arc::clone(&lm)));
        s_m4.set_learner(Some(Arc::clone(&learner)));
        s_m4.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);
        type_str(&mut s_m4, "soukanji");
        assert_eq!(
            s_m4.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "そう感じ"
        );

        // 4. Explicit M4 (prev_surface="感じ", reading="そう") -> "沿う" pair is NOT vetoed.
        let pair_learner = Arc::new(PersonalLearner::new());
        let mut s_pair = Session::new(Arc::clone(&engine));
        s_pair.set_lm(Some(Arc::clone(&lm)));
        s_pair.set_learner(Some(Arc::clone(&pair_learner)));
        s_pair.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);
        type_str(&mut s_pair, "kanjisou");
        s_pair.handle_key(KeyEvent::plain(Key::Space));
        let (pair_list_id, pair_count) = {
            let r = s_pair.handle_key(KeyEvent::plain(Key::Right));
            (r.candidate_list_id, r.candidate_count as usize)
        };
        let pair_sou_id = (0..pair_count)
            .filter_map(|i| s_pair.candidate(i))
            .find(|c| c.text == "沿う")
            .expect("沿う candidate on second segment")
            .id;
        s_pair
            .select_candidate(pair_list_id, pair_sou_id)
            .expect("select 沿う");
        s_pair.handle_key(KeyEvent::plain(Key::Enter));

        type_str(&mut s_pair, "kanjisou");
        assert_eq!(
            s_pair.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "感じ沿う"
        );
    }

    #[test]
    fn context_free_veto_fast_path_catches_induction_head_and_skips_normal_homophones() {
        use crate::dict::compile::{compile, Source};
        use crate::{Image, Key, KeyEvent, Session, SessionFeatures};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let meta = "label\tveto-ctx-test\nbos_right_id\t0\neos_left_id\t0\n\
            unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
        let connection = "3 3\n* * 100\n";
        let boundary = "* * 1\n";
        let entries = "そう\tそう\t1\t1\t1000\n\
            そう\t沿う\t2\t2\t2000\n\
            かんじ\t感じ\t1\t1\t1000\n\
            しよう\t仕様\t1\t1\t1000\n\
            しよう\t使用\t1\t1\t1500\n\
            を\tを\t1\t1\t500\n";
        let bytes = compile(&Source {
            meta,
            entries: &[entries],
            connection,
            boundary,
        })
        .expect("compile veto ctx test dict")
        .image;
        let dict = Dictionary::from_image(Image::new(bytes)).expect("open veto ctx test dict");
        let engine = Arc::new(Engine::with_dictionary(dict));

        struct InductionHeadMockLm {
            ctx_free_calls: AtomicUsize,
        }
        impl SentenceReranker for InductionHeadMockLm {
            fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                self.ctx_free_calls.fetch_add(1, Ordering::Relaxed);
                Some(
                    surfaces
                        .iter()
                        .map(|&s| match s {
                            "そう感じ" => -10.0,
                            "沿う感じ" => -26.0, // -16.0 nats context-free -> vetoed!
                            "仕様を" => -10.0,
                            "使用を" => -13.0,
                            _ => -15.0,
                        })
                        .collect(),
                )
            }
            fn score_candidates_with_context(
                &self,
                _left_context: &str,
                surfaces: &[&str],
                _budget_ms: u32,
            ) -> Option<Vec<f32>> {
                Some(
                    surfaces
                        .iter()
                        .map(|&s| match s {
                            "そう感じ" => -10.0,
                            // Induction head compresses -16.0 nats to -7.0 nats (< -4.0 suspect, >= -9.0 veto).
                            "沿う感じ" => -17.0,
                            "仕様を" => -10.0,
                            // Normal same-POS homophone at -3.0 nats (>= -4.0) skips extra pass.
                            "使用を" => -13.0,
                            _ => -15.0,
                        })
                        .collect(),
                )
            }
            fn label(&self) -> &str {
                "induction-mock"
            }
        }

        let mock = Arc::new(InductionHeadMockLm {
            ctx_free_calls: AtomicUsize::new(0),
        });
        let lm: Arc<dyn SentenceReranker> = Arc::clone(&mock) as Arc<dyn SentenceReranker>;
        let type_str = |s: &mut Session, text: &str| {
            for ch in text.chars() {
                s.handle_key(KeyEvent::plain(Key::Char(ch)));
            }
        };

        // (a1) Passive B2 cross-POS -7.0 nat drop is now rejected immediately by
        // B2's bounded LM-override budget / cross-POS veto with zero extra LM calls!
        let mut s_veto = Session::new(Arc::clone(&engine));
        s_veto.set_lm(Some(Arc::clone(&lm)));
        s_veto.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        s_veto.set_context(1, "沿う");
        type_str(&mut s_veto, "soukanji");
        assert_eq!(
            s_veto.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "そう感じ"
        );
        assert_eq!(
            mock.ctx_free_calls.load(Ordering::Relaxed),
            0,
            "passive B2 -7.0 nat cross-POS drop should be blocked without an extra LM call"
        );

        // (a2) Explicit M4 unigram with -7.0 nat drop under left context
        // (< -LM_UNIGRAM_OVERRIDE_VETO_NATS) is rejected immediately from the
        // primary Stage 4 LM score with zero extra LM calls.
        let learner = Arc::new(crate::learner::PersonalLearner::new());
        learner
            .record_explicit_choice(None, "そう", "沿う")
            .expect("record unigram");
        let mut s_veto_m4 = Session::new(Arc::clone(&engine));
        s_veto_m4.set_lm(Some(Arc::clone(&lm)));
        s_veto_m4.set_learner(Some(Arc::clone(&learner)));
        s_veto_m4.set_features(
            SessionFeatures::WORK_CONTEXT
                | SessionFeatures::LM_RERANK
                | SessionFeatures::PERSONAL_LEARNING,
        );
        s_veto_m4.set_context(1, "直前文脈");
        type_str(&mut s_veto_m4, "soukanji");
        assert_eq!(
            s_veto_m4.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "そう感じ"
        );
        assert_eq!(
            mock.ctx_free_calls.load(Ordering::Relaxed),
            0,
            "decisive -7.0 nat M4 drop (< -5.5 nats) should be vetoed directly from cached score"
        );

        // (b) Context-conditioned -3.0 nats (>= -LM_CTX_VETO_SUSPECT_NATS) skips the
        // extra context-free pass completely and allows the legitimate homophone.
        mock.ctx_free_calls.store(0, Ordering::Relaxed);
        let mut s_ok = Session::new(Arc::clone(&engine));
        s_ok.set_lm(Some(Arc::clone(&lm)));
        s_ok.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        s_ok.set_context(1, "使用");
        type_str(&mut s_ok, "shiyouwo");
        assert_eq!(
            s_ok.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "使用を"
        );
        assert_eq!(
            mock.ctx_free_calls.load(Ordering::Relaxed),
            0,
            "normal -3.0 nat homophone must not trigger a second LM pass"
        );
    }

    #[test]
    fn v035_unigram_veto_clause_recheck_and_single_segment_boundaries() {
        use crate::dict::compile::{compile, Source};
        use crate::{Image, Key, KeyEvent, Session, SessionFeatures};
        use std::sync::Mutex;

        let meta = "label\tv035-veto-test\nbos_right_id\t0\neos_left_id\t0\n\
            path_cost_margin\t4000\n\
            unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
        let connection = "3 3\n* * 100\n";
        let boundary = "* * 1\n";
        let entries = "よんで\t読んで\t1\t1\t1000\n\
            よんで\t呼んで\t1\t1\t1200\n\
            いきたい\tいきたい\t1\t1\t1000\n\
            いきたい\t生きたい\t1\t1\t1500\n\
            いきたい\t活きたい\t1\t1\t5500\n\
            そう\tそう\t1\t1\t1000\n\
            そう\t沿う\t2\t2\t2000\n\
            かんじ\t感じ\t1\t1\t1000\n\
            ため\tため\t1\t1\t1000\n\
            ため\t為\t1\t1\t1010\n\
            ため\t溜め\t1\t1\t1020\n\
            ため\t矯め\t1\t1\t1030\n\
            ため\t溜\t1\t1\t1040\n\
            ため\t貯め\t1\t1\t1050\n\
            ため\t田目\t1\t1\t1060\n\
            ため\t多目\t1\t1\t1070\n";
        let bytes = compile(&Source {
            meta,
            entries: &[entries],
            connection,
            boundary,
        })
        .expect("compile v035 veto test dict")
        .image;
        let dict = Dictionary::from_image(Image::new(bytes)).expect("open v035 veto test dict");
        let engine = Arc::new(Engine::with_dictionary(dict));

        // Pure helper unit assertions (including Unicode whitespace & quoted sentence boundaries).
        assert_eq!(current_clause_left_context(None), None);
        assert_eq!(
            current_clause_left_context(Some("   \u{3000}\u{00A0}")),
            None
        );
        assert_eq!(current_clause_left_context(Some("確認した。")), None);
        assert_eq!(current_clause_left_context(Some("質問？\n\u{3000}")), None);
        assert_eq!(current_clause_left_context(Some("「確認した。」")), None);
        assert_eq!(
            current_clause_left_context(Some("「確認した。」\u{3000}")),
            None
        );
        assert_eq!(
            current_clause_left_context(Some("「確認した。」進めて\u{3000}")),
            Some("進めて")
        );
        assert_eq!(
            current_clause_left_context(Some("論文も\u{3000}")),
            Some("論文も")
        );
        assert_eq!(
            current_clause_left_context(Some("論文も\u{00A0}")),
            Some("論文も")
        );
        assert_eq!(
            current_clause_left_context(Some("進めて生きたいです。進めて\u{3000}")),
            Some("進めて")
        );
        assert_eq!(
            veto_recheck_left_context(1, Some("論文も\u{3000}"), Some("論文も")),
            Some("論文も")
        );
        assert_eq!(
            veto_recheck_left_context(
                1,
                Some("進めて生きたいです。進めて\u{3000}"),
                Some("進めて")
            ),
            Some("進めて")
        );
        assert_eq!(
            veto_recheck_left_context(2, Some("進めて生きたいです。進めて"), Some("進めて")),
            Some("進めて")
        );
        assert_eq!(
            veto_recheck_left_context(2, Some("沿う\u{3000}"), Some("沿う")),
            None
        );
        assert_eq!(
            veto_recheck_left_context(2, Some("沿う\u{00A0}"), Some("沿う")),
            None
        );

        struct ClauseMockLm {
            calls: Mutex<Vec<Option<String>>>,
        }
        impl SentenceReranker for ClauseMockLm {
            fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                self.calls.lock().unwrap().push(None);
                Some(
                    surfaces
                        .iter()
                        .map(|&s| match s {
                            "そう感じ" => -10.0,
                            // Context-free drop is -8.0 nats (< -5.5 veto).
                            "沿う感じ" => -18.0,
                            // Context-free gives +1.0 nats so stripping "進めて" -> None would fail!
                            "いきたいため" => -10.0,
                            s if s.starts_with("生きたい") || s.starts_with("活きたい") => {
                                -9.0
                            }
                            _ => -10.0,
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
                self.calls
                    .lock()
                    .unwrap()
                    .push(Some(left_context.to_string()));
                Some(
                    surfaces
                        .iter()
                        .map(|&s| match (left_context, s) {
                            // Multi-segment induction-head: -4.5 nats under ctx (suspect), -8.0 context-free.
                            ("沿う", "そう感じ") | ("沿う\u{3000}", "そう感じ") => {
                                -10.0
                            }
                            ("沿う", "沿う感じ") | ("沿う\u{3000}", "沿う感じ") => {
                                -14.5
                            }
                            // Single-segment unfinished clause: -6.5 nats -> vetoed directly.
                            ("論文も", "読んで") => -10.0,
                            ("論文も", "呼んで") => -16.5,
                            // Single-segment unfinished clause with -4.5 nats (same ctx): must NOT re-check redundantly.
                            ("名前も", "読んで") | ("名前も\u{3000}", "読んで") => {
                                -10.0
                            }
                            ("名前も", "呼んで") | ("名前も\u{3000}", "呼んで") => {
                                -14.5
                            }
                            // Unscored multi-segment M4 override (Stage 5 out-of-top-K & Stage 7)
                            // after single unfinished clause: -8.0 nats under "進めて",
                            // +1.0 context-free -> must keep "進めて" and veto!
                            ("進めて", "いきたいため") => -10.0,
                            ("進めて", s)
                                if s.starts_with("生きたい") || s.starts_with("活きたい") =>
                            {
                                -18.0
                            }
                            // Cross-sentence induction head: -4.5 nats under full ctx, -7.5 nats under stripped "進めて".
                            ("進めて生きたいです。進めて", "いきたい") => -10.0,
                            ("進めて生きたいです。進めて", "生きたい") => -14.5,
                            ("進めて", "いきたい") => -10.0,
                            ("進めて", "生きたい") => -17.5,
                            // Sentence-terminated context: standalone unigram must stay unvetoed.
                            ("確認した。", "読んで") => -10.0,
                            ("確認した。", "呼んで") => -18.0,
                            _ => -10.0,
                        })
                        .collect(),
                )
            }
            fn label(&self) -> &str {
                "v035-clause-mock"
            }
        }

        let mock = Arc::new(ClauseMockLm {
            calls: Mutex::new(Vec::new()),
        });
        let lm: Arc<dyn SentenceReranker> = Arc::clone(&mock) as Arc<dyn SentenceReranker>;
        let learner = Arc::new(crate::learner::PersonalLearner::new());
        learner
            .record_explicit_choice(None, "そう", "沿う")
            .expect("record そう->沿う");
        learner
            .record_explicit_choice(None, "よんで", "呼んで")
            .expect("record よんで->呼んで");
        learner
            .record_explicit_choice(None, "いきたい", "生きたい")
            .expect("record いきたい->生きたい");

        let type_str = |s: &mut Session, text: &str| {
            for ch in text.chars() {
                s.handle_key(KeyEvent::plain(Key::Char(ch)));
            }
        };
        let run = |ctx: Option<&str>, input: &str| -> (String, Vec<Option<String>>) {
            mock.calls.lock().unwrap().clear();
            let mut s = Session::new(Arc::clone(&engine));
            s.set_lm(Some(Arc::clone(&lm)));
            s.set_learner(Some(Arc::clone(&learner)));
            s.set_features(
                SessionFeatures::WORK_CONTEXT
                    | SessionFeatures::LM_RERANK
                    | SessionFeatures::PERSONAL_LEARNING,
            );
            if let Some(c) = ctx {
                s.set_context(1, c);
            }
            type_str(&mut s, input);
            let preedit = s
                .handle_key(KeyEvent::plain(Key::Space))
                .preedit
                .to_string();
            let calls = mock.calls.lock().unwrap().clone();
            (preedit, calls)
        };

        // 1. Multi-segment -4.5 nat suspect drop triggers 1 context-free recheck and vetoes
        //    (including with trailing Unicode fullwidth space U+3000).
        let (out, calls) = run(Some("沿う"), "soukanji");
        assert_eq!(out, "そう感じ");
        assert_eq!(calls, vec![Some("沿う".to_string()), None]);

        let (out, calls) = run(Some("沿う\u{3000}"), "soukanji");
        assert_eq!(out, "そう感じ");
        assert_eq!(calls, vec![Some("沿う\u{3000}".to_string()), None]);

        // 2. Single-segment unfinished clause with -6.5 nat drop vetoes immediately (1 LM call).
        let (out, calls) = run(Some("論文も"), "yonnde");
        assert_eq!(out, "読んで");
        assert_eq!(calls, vec![Some("論文も".to_string())]);

        // 3. Single-segment unfinished clause with -4.5 nat drop does NOT re-call LM with identical ctx
        //    (including when trailing fullwidth space U+3000 is present).
        let (out, calls) = run(Some("名前も"), "yonnde");
        assert_eq!(out, "呼んで");
        assert_eq!(calls, vec![Some("名前も".to_string())]);

        let (out, calls) = run(Some("名前も\u{3000}"), "yonnde");
        assert_eq!(out, "呼んで");
        assert_eq!(calls, vec![Some("名前も\u{3000}".to_string())]);

        // 3b. Stage 5 out-of-top-K (cached_delta == None) multi-segment M4 override after a
        //     single unfinished clause ("進めて") preserves clause_left_ctx rather than stripping
        //     to None (where context-free delta is +1.0 and would erroneously allow).
        let (out, calls) = run(Some("進めて"), "ikitaitame");
        assert_eq!(out, "いきたいため");
        assert!(calls.len() >= 2 && calls.iter().all(|c| c.as_deref() == Some("進めて")));

        // 3c. Stage 7 (outside lattice path margin -> segment_override_vetoed_by_lm) also
        //     preserves clause_left_ctx ("進めて") on multi-segment M4 unigram overrides.
        let stage7_learner = Arc::new(crate::learner::PersonalLearner::new());
        stage7_learner
            .record_explicit_choice(None, "いきたい", "活きたい")
            .expect("record いきたい->活きたい");
        mock.calls.lock().unwrap().clear();
        let mut s_stage7 = Session::new(Arc::clone(&engine));
        s_stage7.set_lm(Some(Arc::clone(&lm)));
        s_stage7.set_learner(Some(stage7_learner));
        s_stage7.set_features(
            SessionFeatures::WORK_CONTEXT
                | SessionFeatures::LM_RERANK
                | SessionFeatures::PERSONAL_LEARNING,
        );
        s_stage7.set_context(1, "進めて");
        type_str(&mut s_stage7, "ikitaitame");
        assert_eq!(
            s_stage7.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "いきたいため"
        );
        assert_eq!(
            *mock.calls.lock().unwrap(),
            vec![Some("進めて".to_string()), Some("進めて".to_string())]
        );

        // 4. Cross-sentence induction head re-checks against stripped trailing clause "進めて" and vetoes.
        let (out, calls) = run(Some("進めて生きたいです。進めて"), "ikitai");
        assert_eq!(out, "いきたい");
        assert_eq!(
            calls,
            vec![
                Some("進めて生きたいです。進めて".to_string()),
                Some("進めて".to_string()),
            ]
        );

        // 5. Standalone empty context, sentence-terminated, and quoted sentence-terminated contexts
        //    still honor learned unigrams.
        let (out, _) = run(None, "yonnde");
        assert_eq!(out, "呼んで");
        let (out, _) = run(Some("確認した。"), "yonnde");
        assert_eq!(out, "呼んで");
        let (out, _) = run(Some("「確認した。」"), "yonnde");
        assert_eq!(out, "呼んで");
    }

    #[test]
    fn top_k_single_segment_recombination_combines_non_overlapping_lm_winners() {
        use crate::candidate::Word;

        let dict = Dictionary::builtin();

        let make_path = |a: &str, b: &str, cost: i64| SentencePath {
            words: vec![
                Word {
                    reading: "じき".into(),
                    surface: a.into(),
                    left: 1,
                    right: 1,
                    cost: 1000,
                    from_dictionary: true,
                },
                Word {
                    reading: "こうてい".into(),
                    surface: b.into(),
                    left: 1,
                    right: 1,
                    cost: 1000,
                    from_dictionary: true,
                },
            ],
            segments: vec![0..1, 1..2],
            cost,
        };

        // Suppose Top-K contains baseline (時期+工程) plus two single-segment
        // neighbors (次期+工程) and (時期+皇帝), while the combined (次期+皇帝)
        // fell outside Top-K.
        let paths = vec![
            make_path("時期", "工程", 2000),
            make_path("次期", "工程", 2300),
            make_path("時期", "皇帝", 2400),
        ];
        let mut costs = vec![2000, 2300, 2400];

        struct RecombMock;
        impl SentenceReranker for RecombMock {
            fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                Some(
                    surfaces
                        .iter()
                        .map(|&s| match s {
                            "時期工程" => -20.0,
                            // +4.0 nats -> net_delta = +300 - 280*4 = -820 < 0
                            "次期工程" => -16.0,
                            // +5.0 nats -> net_delta = +400 - 280*5 = -1000 < 0
                            "時期皇帝" => -15.0,
                            // Joint candidate present with conflicting low score
                            "次期皇帝" => -25.0,
                            _ => -30.0,
                        })
                        .collect(),
                )
            }
            fn label(&self) -> &str {
                "recomb-mock"
            }
        }

        let (_outcome, override_plan) =
            apply_lm_rerank_factorized(dict.view(), &mut costs, &paths, &RecombMock, None, true);
        let ov = override_plan.expect("two non-overlapping single-segment winners must recombine");
        assert_eq!(ov.base_path_idx, 0);
        assert_eq!(
            ov.replacements,
            vec![(0, "次期".to_owned()), (1, "皇帝".to_owned())]
        );

        // When the combined sentence is ALREADY inside top_k and directly
        // scored worse by the LM, never override the exact joint evaluation.
        let paths_with_joint = vec![
            make_path("時期", "工程", 2000),
            make_path("次期", "工程", 2300),
            make_path("時期", "皇帝", 2400),
            make_path("次期", "皇帝", 2700),
        ];
        let mut costs_with_joint = vec![2000, 2300, 2400, 2700];
        let (_outcome2, override_plan2) = apply_lm_rerank_factorized(
            dict.view(),
            &mut costs_with_joint,
            &paths_with_joint,
            &RecombMock,
            None,
            true,
        );
        assert!(
            override_plan2.is_none(),
            "must not synthesize a combination already directly evaluated inside top_k"
        );
    }

    #[test]
    fn stray_romaji_recovery_gates_counterfactual_probes_and_keeps_raw_fallback() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::composer::Composer;
        use crate::dict::compile::{compile, Source};
        use crate::dict::Image;

        let meta = "\
label\tsynthetic-stray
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
この\tこの\t1\t1\t1000
さいず\tサイズ\t1\t1\t1000
かくにん\t確認\t1\t1\t1000
しました\tしました\t1\t1\t1000
かくにんしました\t確認しました\t1\t1\t800
";
        let connection = "\
3 3
row 0  0 500 500
row 1  0 500 500
row 2  0 500 500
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
        .expect("compile synthetic stray dict");
        let dict = Dictionary::from_image(Image::new(compiled.image)).expect("open");
        let engine = Engine::with_dictionary(dict);

        let compose = |keys: &str| -> Reading {
            let mut c = Composer::new();
            for ch in keys.chars() {
                c.insert(ch, engine.romaji());
            }
            c.reading()
        };

        struct MockStrayLm {
            calls: AtomicUsize,
            timeout_on_second: bool,
        }
        impl SentenceReranker for MockStrayLm {
            fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if self.timeout_on_second && n >= 1 {
                    return None;
                }
                assert!(
                    surfaces.len() <= LM_RERANK_TOP_K,
                    "stray batch must stay within K={LM_RERANK_TOP_K}, got {}",
                    surfaces.len()
                );
                Some(
                    surfaces
                        .iter()
                        .map(|&s| match s {
                            // 1. Adjacent prose typo (`tatoebaskonoyouni`): clean beats all probes by +16 nats.
                            "例えばこのように" => -10.0,
                            "譬えばこのように" => -15.0,
                            "例えばsこのように"
                            | "例えばSこのように"
                            | "例えばAこのように"
                            | "例えばXこのように" => -26.0,
                            // 2. Protected adjacent label (`konolsaizu`): `L` probe scores high -> delta_slot = +8 < 13.
                            "このサイズ" => -10.0,
                            "このlサイズ" => -27.0,
                            "このLサイズ" => -18.0,
                            "このAサイズ" | "このXサイズ" => -20.0,
                            // 3. Non-adjacent intra-word (`kakuninshidmashita`, d=4.61): clean beats all probes by +22 >= 18.
                            "確認しました" => -8.0,
                            "確認しdました"
                            | "確認しDました"
                            | "確認しAました"
                            | "確認しXました" => -30.0,
                            // 4. Non-adjacent moderate delta (`tatoebapkonoyouni`, d>1.35): delta_slot = +15 < 18 -> blocked.
                            "例えばpこのように" | "例えばPこのように" => -25.0,
                            // 5. Mixed 2-stray sentence (`konolsaizukakuninshikmashita`): keep `l`, delete `k`.
                            "このlサイズ確認しkました" => -40.0,
                            "このサイズ確認しkました" => -24.0,
                            "このLサイズ確認しkました" => -31.0,
                            "このAサイズ確認しkました" | "このXサイズ確認しkました" => {
                                -33.0
                            }
                            "このlサイズ確認しました" => -14.0,
                            "このlサイズ確認しKました"
                            | "このlサイズ確認しAました"
                            | "このlサイズ確認しXました" => -39.0,
                            _ => -50.0,
                        })
                        .collect(),
                )
            }
            fn label(&self) -> &str {
                "mock-stray-lm"
            }
        }

        let lm = MockStrayLm {
            calls: AtomicUsize::new(0),
            timeout_on_second: false,
        };

        // 0. Normal clean Japanese triggers ZERO stray passes (only 1 LM call for raw rerank).
        let clean = compose("tatoebakonoyouni");
        let clean_plan = engine.plan_with_lm(&clean, 0..clean.len(), Some(&lm));
        assert_eq!(
            clean_plan
                .segments
                .iter()
                .map(|s| s.shown.as_str())
                .collect::<String>(),
            "例えばこのように"
        );
        assert_eq!(lm.calls.load(Ordering::SeqCst), 1);

        // 1. Adjacent prose typo (`tatoebaskonoyouni`) is recovered AND keeps `例えばs` at index 1.
        let typo = compose("tatoebaskonoyouni");
        let plan = engine.plan_with_lm(&typo, 0..typo.len(), Some(&lm));
        let shown: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
        assert_eq!(shown, "例えばこのように");
        // Segments cover 0..typo.len() without gaps.
        assert_eq!(plan.segments.first().unwrap().range.start, 0);
        assert_eq!(plan.segments.last().unwrap().range.end, typo.len());
        for pair in plan.segments.windows(2) {
            assert_eq!(pair[0].range.end, pair[1].range.start);
        }
        // `Engine::list` on segment 0 puts clean #1, raw stray-preserving #2, unique IDs & surfaces.
        let seg0 = engine.list(&typo, &plan, 0).expect("segment 0");
        assert_eq!(seg0.candidates[0].surface, "例えば");
        assert_eq!(seg0.candidates[1].surface, "例えばs");
        assert!(seg0.candidates.iter().any(|c| c.surface == "譬えば"));
        assert!(seg0.candidates.iter().any(|c| c.surface == "たとえばs"));
        assert!(seg0.candidates.iter().any(|c| c.surface == "tatoebas"));
        let mut ids = HashSet::new();
        let mut surfs = HashSet::new();
        for c in &seg0.candidates {
            assert!(c.id > 0 && ids.insert(c.id));
            assert!(surfs.insert(&c.surface));
        }

        // 2. Counterfactual uppercase probe protects `konolsaizu` (d=1.03, raw delta=+17, L delta=+8 < 13).
        let label = compose("konolsaizu");
        let plan_label = engine.plan_with_lm(&label, 0..label.len(), Some(&lm));
        assert_eq!(
            plan_label
                .segments
                .iter()
                .map(|s| s.shown.as_str())
                .collect::<String>(),
            "このlサイズ"
        );

        // 3. Non-adjacent intra-word typo (`kakuninshidmashita`, d=4.61, delta=+22 >= 18) is recovered.
        let intra = compose("kakuninshidmashita");
        let plan_intra = engine.plan_with_lm(&intra, 0..intra.len(), Some(&lm));
        assert_eq!(
            plan_intra
                .segments
                .iter()
                .map(|s| s.shown.as_str())
                .collect::<String>(),
            "確認しました"
        );
        let intra_seg = engine.list(&intra, &plan_intra, 0).expect("intra seg");
        assert_eq!(intra_seg.candidates[0].surface, "確認しました");
        assert_eq!(intra_seg.candidates[1].surface, "確認しdました");

        // 4. Non-adjacent moderate delta (`tatoebapkonoyouni`, d>1.35, delta=+15 < 18) stays untouched.
        let non_adj = compose("tatoebapkonoyouni");
        let plan_non_adj = engine.plan_with_lm(&non_adj, 0..non_adj.len(), Some(&lm));
        assert_eq!(
            plan_non_adj
                .segments
                .iter()
                .map(|s| s.shown.as_str())
                .collect::<String>(),
            "例えばpこのように"
        );

        // 5. Mixed 2-stray sentence: keeps protected `l`, deletes typo `k`.
        let mixed = compose("konolsaizukakuninshikmashita");
        let plan_mixed = engine.plan_with_lm(&mixed, 0..mixed.len(), Some(&lm));
        assert_eq!(
            plan_mixed
                .segments
                .iter()
                .map(|s| s.shown.as_str())
                .collect::<String>(),
            "このlサイズ確認しました"
        );

        // 6. Reconverted / untyped reading is 100% immune.
        let untyped = Reading::untyped("たとえばsこのように");
        let plan_untyped = engine.plan_with_lm(&untyped, 0..untyped.len(), Some(&lm));
        assert_eq!(
            plan_untyped
                .segments
                .iter()
                .map(|s| s.shown.as_str())
                .collect::<String>(),
            "例えばsこのように"
        );

        // 7. Timeout during single-pass stray rerank fails closed cleanly.
        let lm_timeout = MockStrayLm {
            calls: AtomicUsize::new(0),
            timeout_on_second: true,
        };
        let _ = engine.plan_with_lm(&clean, 0..clean.len(), Some(&lm_timeout));
        let plan_to = engine.plan_with_lm(&typo, 0..typo.len(), Some(&lm_timeout));
        assert_eq!(
            plan_to
                .segments
                .iter()
                .map(|s| s.shown.as_str())
                .collect::<String>(),
            "例えばsこのように"
        );
    }

    #[test]
    fn unpunctuated_clause_final_virtual_period_disambiguates_noun_vs_predicate() {
        // Synthetic dictionary reproducing Mozc's EOS-vs-period distortion:
        // - `使用` (id 2): cheap EOS (300), expensive `。` (2091) -> gap = +1,791
        // - `しよ` (id 3) + `う` (id 4): EOS (259), `。` (848) -> gap = +589
        // - `おなじに` (id 1): connects cheaper to `使用` (3199) than `しよ` (3629)
        //   so without `。`, base lattice puts `同じに使用` ahead by 389 points.
        use crate::dict::compile::{compile, Source};
        use crate::dict::Image;

        let meta = "label\tclause-final-test\nbos_right_id\t0\neos_left_id\t0\n\
            unknown_kana\t1\t1\t15000\t500\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
        let entries = "\
            おなじに\t同じに\t1\t1\t0\n\
            しよう\t使用\t2\t2\t0\n\
            しよ\tしよ\t3\t3\t26\n\
            う\tう\t4\t4\t0\n\
            。\t。\t5\t5\t0\n";
        let connection = "\
            6 6\n\
            * * 9000\n\
            0 1 1000\n\
            0 2 1000\n\
            0 3 1200\n\
            1 2 3199\n\
            1 3 3629\n\
            3 4 0\n\
            2 0 300\n\
            2 5 2091\n\
            4 0 259\n\
            4 5 848\n\
            5 0 0\n";
        let boundary = "* * 1\n3 4 0\n";
        let bytes = compile(&Source {
            meta,
            entries: &[entries],
            connection,
            boundary,
        })
        .expect("compile clause-final dict")
        .image;
        let dict = Dictionary::from_image(Image::new(bytes)).expect("open clause-final dict");
        let engine = Engine::with_dictionary(dict);

        struct PeriodAwareLm {
            seen_surfaces: std::sync::Mutex<Vec<String>>,
            timeout: bool,
        }
        impl SentenceReranker for PeriodAwareLm {
            fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                *self.seen_surfaces.lock().unwrap() =
                    surfaces.iter().map(|s| (*s).to_owned()).collect();
                if self.timeout {
                    return None;
                }
                // Bare prefix suffers phantom-`する` bias (`同じに使用` > `同じにしよう`),
                // while virtual period flips decisively to `同じにしよう。`.
                Some(
                    surfaces
                        .iter()
                        .map(|&s| match s {
                            "同じに使用" => -20.0,
                            "同じにしよう" => -21.0,
                            "同じに使用。" => -28.0,
                            "同じにしよう。" => -24.0,
                            "使用" => -7.0,
                            "しよう" => -17.0,
                            _ => -40.0,
                        })
                        .collect(),
                )
            }
            fn label(&self) -> &str {
                "period-aware-mock"
            }
        }

        // 1. Base lattice (no LM) still prefers `同じに使用` due to EOS bias.
        let r = Reading::untyped("おなじにしよう");
        let base_plan = engine.plan(&r, 0..r.len());
        let base_str: String = base_plan
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect();
        assert_eq!(base_str, "同じに使用");

        // 2. With LM, virtual `。` is passed to the single LM call and rescues `同じにしよう`.
        let lm = PeriodAwareLm {
            seen_surfaces: std::sync::Mutex::new(Vec::new()),
            timeout: false,
        };
        let lm_plan = engine.plan_with_lm(&r, 0..r.len(), Some(&lm));
        let lm_str: String = lm_plan.segments.iter().map(|s| s.shown.as_str()).collect();
        assert_eq!(lm_str, "同じにしよう");
        let seen = lm.seen_surfaces.lock().unwrap().clone();
        assert!(
            seen.iter().all(|s| s.ends_with('。')),
            "expected virtual trailing period on scored surfaces, got {seen:?}"
        );

        // 3. Standalone 1-word lookup (`しよう`) must NOT trigger virtual `。` and stays `使用`.
        let solo = Reading::untyped("しよう");
        let solo_plan = engine.plan_with_lm(&solo, 0..solo.len(), Some(&lm));
        let solo_str: String = solo_plan
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect();
        assert_eq!(solo_str, "使用");
        let solo_seen = lm.seen_surfaces.lock().unwrap().clone();
        assert!(
            solo_seen.iter().all(|s| !s.ends_with('。')),
            "standalone 1-word lookup must stay unpunctuated, got {solo_seen:?}"
        );

        // 4. Already-punctuated reading (`おなじにしよう。`) must NOT double-append `。`.
        let punct = Reading::untyped("おなじにしよう。");
        let _ = engine.plan_with_lm(&punct, 0..punct.len(), Some(&lm));
        let punct_seen = lm.seen_surfaces.lock().unwrap().clone();
        assert!(
            punct_seen.iter().all(|s| !s.ends_with("。。")),
            "already-punctuated reading must never double-append period: {punct_seen:?}"
        );

        // 5. LM timeout fails closed cleanly to base lattice without mutating base costs.
        let lm_to = PeriodAwareLm {
            seen_surfaces: std::sync::Mutex::new(Vec::new()),
            timeout: true,
        };
        let to_plan = engine.plan_with_lm(&r, 0..r.len(), Some(&lm_to));
        let to_str: String = to_plan.segments.iter().map(|s| s.shown.as_str()).collect();
        assert_eq!(to_str, "同じに使用");
    }

    #[test]
    fn personal_learning_oov_lattice_injection_bunsetsu_head_and_compound_fusion() {
        use crate::dict::compile::{compile, Source};
        use crate::key::Modifiers;
        use crate::learner::PersonalLearner;
        use crate::{Image, Key, KeyEvent, Session, SessionFeatures};

        // Synthetic dictionary where `みたつ -> 未達` is strictly OOV:
        // POS ids: 0=BOS/EOS, 1=noun/unknown_kana, 2=verb, 3=particle/aux, 4=prefix.
        // Bunsetsu boundary: noun(1) -> particle(3) stays ONE segment (`0`),
        // noun(1) -> noun(1) starts a new segment (`1`).
        let meta = "label\tm4-oov-test\nbos_right_id\t0\neos_left_id\t0\n\
            unknown_kana\t1\t1\t9000\t2000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
        let connection = "5 5\n* * 500\n1 3 100\n3 1 100\n";
        let boundary = "* * 1\n1 3 0\n";
        let entries = "\
            み\t見\t1\t1\t1500\n\
            み\t未\t4\t4\t4200\n\
            たつ\t立つ\t2\t2\t1500\n\
            たつ\t達\t1\t1\t4200\n\
            みた\t見た\t2\t2\t1200\n\
            つか\t柄\t1\t1\t1200\n\
            なにが\t何が\t3\t3\t1000\n\
            か\tか\t3\t3\t1000\n\
            か\t禍\t1\t1\t5000\n\
            です\tです\t3\t3\t1000\n\
            です\tデス\t1\t1\t5000\n\
            みなみたつみ\t南巽\t1\t1\t1500\n";
        let bytes = compile(&Source {
            meta,
            entries: &[entries],
            connection,
            boundary,
        })
        .expect("compile m4 oov test dict")
        .image;
        let dict = Dictionary::from_image(Image::new(bytes)).expect("open m4 oov test dict");
        let engine = Arc::new(Engine::with_dictionary(dict));

        let type_str = |s: &mut Session, text: &str| {
            for ch in text.chars() {
                s.handle_key(KeyEvent::plain(Key::Char(ch)));
            }
        };
        let pick_cand = |s: &mut Session, target: &str| -> String {
            let (lid, cnt) = {
                let r = s.handle_key(KeyEvent::plain(Key::Space));
                (r.candidate_list_id, r.candidate_count as usize)
            };
            let cid = (0..cnt)
                .filter_map(|i| s.candidate(i))
                .find(|c| c.text == target)
                .unwrap_or_else(|| panic!("candidate {target:?} missing"))
                .id;
            s.choose_candidate(lid, cid)
                .expect("choose candidate")
                .commit
                .to_owned()
        };
        let convert_fresh =
            |learner: &Arc<PersonalLearner>, features: SessionFeatures, input: &str| {
                let mut s = Session::new(Arc::clone(&engine));
                s.set_features(features);
                s.set_learner(Some(Arc::clone(learner)));
                type_str(&mut s, input);
                let out = s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned();
                s.cancel();
                out
            };

        // 1. Baseline without learning splits `みたつ` and `なにがみたつか`.
        let learner = Arc::new(PersonalLearner::new());
        assert_eq!(
            convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mitatsu"),
            "見立つ"
        );
        assert_eq!(
            convert_fresh(
                &learner,
                SessionFeatures::PERSONAL_LEARNING,
                "nanigamitatsuka"
            ),
            "何が見た柄"
        );

        // 2. Fixing adjacent 1-char bound morphemes `見|立つ` -> `未` + `達`
        //    fuses atomically into 1 unigram `みたつ -> 未達` (zero `み -> 未` pollution).
        {
            let mut s = Session::new(Arc::clone(&engine));
            s.set_features(SessionFeatures::PERSONAL_LEARNING);
            s.set_learner(Some(Arc::clone(&learner)));
            type_str(&mut s, "mitatsu");
            assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "見立つ");
            let _ = pick_cand(&mut s, "未");
            assert_eq!(pick_cand(&mut s, "達"), "未達");
        }
        let st = learner.stats().expect("stats");
        assert_eq!(st.unigram_count, 1);
        assert_eq!(st.pair_count, 0);

        // Recalls standalone, in-sentence bunsetsu (without breaking particles!),
        // never splits longer base dictionary word `南巽`, and never pollutes `み`.
        assert_eq!(
            convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mitatsu"),
            "未達"
        );
        assert_eq!(
            convert_fresh(
                &learner,
                SessionFeatures::PERSONAL_LEARNING,
                "nanigamitatsuka"
            ),
            "何が未達か"
        );
        assert_eq!(
            convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mitatsudesu"),
            "未達です"
        );
        assert_eq!(
            convert_fresh(
                &learner,
                SessionFeatures::PERSONAL_LEARNING,
                "minamitatsumi"
            ),
            "南巽"
        );
        assert_eq!(
            convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mi"),
            "見"
        );

        // 3. Disabling PERSONAL_LEARNING (e.g. secure input) disables OOV injection.
        assert_eq!(
            convert_fresh(&learner, SessionFeatures::NONE, "mitatsu"),
            "見立つ"
        );
        assert_eq!(
            convert_fresh(&learner, SessionFeatures::NONE, "nanigamitatsuka"),
            "何が見た柄"
        );

        // 4. Single-segment candidate list exposes learned OOV as non-script Composed.
        {
            let mut s = Session::new(Arc::clone(&engine));
            s.set_features(SessionFeatures::PERSONAL_LEARNING);
            s.set_learner(Some(Arc::clone(&learner)));
            type_str(&mut s, "mitatsu");
            let r = s.handle_key(KeyEvent::plain(Key::Space));
            assert_eq!(r.preedit, "未達");
            let first = s.candidate(0).expect("first candidate");
            assert_eq!(first.text, "未達");
            assert_eq!(first.source, CandidateSource::Composed);
        }

        // 5. One `forget_last()` cleanly undoes the fused compound entry.
        assert!(learner.forget_last().expect("forget_last"));
        assert_eq!(learner.stats().expect("stats").unigram_count, 0);
        assert_eq!(
            convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mitatsu"),
            "見立つ"
        );
        assert_eq!(
            convert_fresh(
                &learner,
                SessionFeatures::PERSONAL_LEARNING,
                "nanigamitatsuka"
            ),
            "何が見た柄"
        );

        // 6. Resizing `みたつ` to 1 segment and selecting composed `未達` also
        //    learns and recalls identically across fresh sessions.
        {
            let mut s = Session::new(Arc::clone(&engine));
            s.set_features(SessionFeatures::PERSONAL_LEARNING);
            s.set_learner(Some(Arc::clone(&learner)));
            type_str(&mut s, "mitatsu");
            s.handle_key(KeyEvent::plain(Key::Space));
            let shift_right = KeyEvent {
                key: Key::Right,
                modifiers: Modifiers {
                    shift: true,
                    ..Modifiers::NONE
                },
            };
            s.handle_key(shift_right);
            s.handle_key(shift_right);
            assert_eq!(pick_cand(&mut s, "未達"), "未達");
        }
        assert_eq!(
            convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mitatsu"),
            "未達"
        );
        assert_eq!(
            convert_fresh(
                &learner,
                SessionFeatures::PERSONAL_LEARNING,
                "nanigamitatsuka"
            ),
            "何が未達か"
        );

        // 7. Accumulating >= MAX_EXTRA_LATTICE_WORDS (32) unrelated session
        //    adaptations must NEVER crowd out matching persisted M4 OOV words
        //    in either lattice injection or single-segment candidate listing.
        {
            let mut adapt_table = crate::context::AdaptationTable::default();
            for i in 0..40usize {
                adapt_table.record(&format!("むかんけい{i}"), &format!("無関係{i}"));
            }
            let empty_wc = crate::context::WorkContext::default();
            let bias = ConversionBias::from_session(
                SessionFeatures::SESSION_ADAPTATION | SessionFeatures::PERSONAL_LEARNING,
                &empty_wc,
                "",
                &adapt_table,
                Some(learner.as_ref()),
                "なにがみたつか",
            )
            .expect("bias with adaptations + learner");
            let oov = bias.personal_oov_words(engine.dictionary().view(), "なにがみたつか", false);
            assert_eq!(oov.len(), 1);
            assert_eq!(oov[0].reading, "みたつ");
            assert_eq!(oov[0].surface, "未達");

            let plan = engine.plan_with(
                &Reading::untyped("なにがみたつか"),
                0..7,
                Some(Arc::new(bias)),
                None,
            );
            let shown: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
            assert_eq!(shown, "何が未達か");
        }
    }
}
