//! The engine: the dictionary, the tables and the conversion pipeline
//! shared by every session. Immutable after creation.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use crate::candidate::{
    Candidate, CandidateGenerator, CandidateSource, DictionaryFirstRanker, Ranker, SegmentRequest,
    SentenceContext, SentencePath, SentenceRequest, SentenceReranker, UNRANKED_COST,
};
use crate::composer::Reading;
use crate::context::{
    base_right_transitions, is_single_char_particle, segment_reading_spans, ConversionBias,
    EphemeralVocabularyGenerator, ADAPTATION_BONUS, CONTEXT_PLAN_PATHS, EPHEMERAL_CANDIDATE_COST,
    RIGHT_CONN_CLASH_THRESHOLD,
};
use crate::dict::{Dictionary, IndexKind, View};
use crate::generate::{word_of, LatticeGenerator, ScriptFormGenerator, MAX_READING_CHARS};
use crate::lattice::{Lattice, Node};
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

/// Maximum LM log-likelihood drop (natural log, `s_cand - s_base < -9.0`,
/// over 8,100x less probable) tolerated when an uncontextualized `B2`
/// work-context, `M3` session-adaptation, or `M4` personal-unigram bias tries
/// to override the LM-approved baseline on a multi-segment sentence.
///
/// Blocks catastrophic cross-POS overrides (e.g. `そう感じましたか？` ->
/// `沿う感じましたか？` at `-9.5..-17.9 nats` or `書き終えてる` -> `下記終えてる`
/// at `-10.3..-11.4 nats`) while preserving legitimate same-POS homophones
/// (`-0.9..-7.6 nats`), ephemeral OOV entries, and explicit `M4` pairs.
const LM_BIAS_OVERRIDE_VETO_NATS: f64 = 9.0;

/// Suspicious context-conditioned log-likelihood drop (`-4.0 nats`, ~55x less
/// probable even with left context) above which an uncontextualized override
/// is re-checked context-free to defeat induction-head repetition from bare
/// context words without adding a second LM pass on normal homophone wins.
const LM_CTX_VETO_SUSPECT_NATS: f64 = 4.0;

/// Maximum number of out-of-top-K 2-candidate LM sanity checks run when
/// verifying uncontextualized bias overrides per conversion.
const MAX_LM_BIAS_VETO_CHECKS: usize = 2;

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
        let lattice = Lattice::build(view, text, IndexKind::Reading);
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
        let mut lm_outcome = LmRerankOutcome::Skipped;
        let mut factorized_override: Option<FactorizedOverride> = None;
        let mut lm_veto_checks = 0usize;
        let mut lm_veto_timed_out = false;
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
            if let Some(reranker) = lm {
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
                let mut scored: Vec<(i64, usize)> = paths
                    .iter()
                    .enumerate()
                    .map(|(index, path)| {
                        let base = base_costs.get(index).copied().unwrap_or(path.cost);
                        let extra = active_bias.sentence_bonus(
                            view,
                            text,
                            path,
                            &base_spans,
                            &base_transitions,
                        );
                        (base.saturating_sub(extra), index)
                    })
                    .collect();
                scored.sort_by_key(|&(effective, index)| (effective, index));
                let mut best_index = base_chosen;
                if let (Some(reranker), LmRerankOutcome::Scored(ref scores)) = (lm, &lm_outcome) {
                    if paths[base_chosen].segments.len() >= 2 {
                        let mut base_surface_cache: Option<(String, f64)> = None;
                        for (effective, idx) in scored {
                            if idx == base_chosen {
                                chosen_effective_cost = effective;
                                best_index = idx;
                                break;
                            }
                            if active_bias.path_has_contextualized_override(
                                text,
                                &paths[base_chosen],
                                &paths[idx],
                            ) {
                                chosen_effective_cost = effective;
                                best_index = idx;
                                break;
                            }
                            let left_ctx_active = lm_left_context.is_some_and(|c| !c.is_empty());
                            let cached_delta = match (
                                scores.get(base_chosen).copied().flatten(),
                                scores.get(idx).copied().flatten(),
                            ) {
                                (Some(s_base), Some(s_cand)) => Some(s_cand - s_base),
                                _ => None,
                            };
                            let vetoed = match cached_delta {
                                Some(delta) if delta < -LM_BIAS_OVERRIDE_VETO_NATS => true,
                                Some(delta)
                                    if !left_ctx_active || delta >= -LM_CTX_VETO_SUSPECT_NATS =>
                                {
                                    false
                                }
                                // Either the candidate was outside top-K or a context-conditioned
                                // score dropped below `-LM_CTX_VETO_SUSPECT_NATS`, where a
                                // stronger LM's induction head can mask a catastrophic grammatical
                                // break (`沿う感じましたか？` at -7.14 with ctx vs -16.84 without).
                                // Re-check grammatical sanity context-free (`None`).
                                _ => {
                                    if lm_veto_timed_out {
                                        false
                                    } else if lm_veto_checks >= MAX_LM_BIAS_VETO_CHECKS {
                                        true
                                    } else {
                                        lm_veto_checks += 1;
                                        let (base_surf, base_prior) = base_surface_cache
                                            .get_or_insert_with(|| {
                                                (
                                                    paths[base_chosen].surface(),
                                                    heteronym_log_reading_prior(
                                                        view,
                                                        &paths[base_chosen],
                                                    ),
                                                )
                                            });
                                        let cand_surf = paths[idx].surface();
                                        let cand_prior =
                                            heteronym_log_reading_prior(view, &paths[idx]);
                                        match lm_check_override(
                                            reranker,
                                            None,
                                            base_surf,
                                            &cand_surf,
                                            *base_prior,
                                            cand_prior,
                                        ) {
                                            LmVetoCheck::Veto => true,
                                            LmVetoCheck::Allow => false,
                                            LmVetoCheck::TimedOut => {
                                                lm_veto_timed_out = true;
                                                false
                                            }
                                        }
                                    }
                                }
                            };
                            if !vetoed {
                                chosen_effective_cost = effective;
                                best_index = idx;
                                break;
                            }
                        }
                    } else if let Some(&(effective, idx)) = scored.first() {
                        chosen_effective_cost = effective;
                        best_index = idx;
                    }
                } else if let Some(&(effective, idx)) = scored.first() {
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
            let veto_reranker = lm.filter(|_| segments.len() >= 2);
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
                if let Some(adapted) = active_bias.adapted_surface(seg_reading) {
                    if segments[seg_idx].shown != adapted
                        && !base_particle_guard
                        && is_plausible_override(
                            view,
                            active_bias,
                            seg_reading,
                            adapted,
                            ADAPTATION_BONUS,
                            seg_left_ctx,
                            seg_right_ctx,
                            base_right_conn,
                            true,
                        )
                        && !segment_override_vetoed_by_lm(
                            veto_reranker,
                            lm_left_context,
                            active_bias,
                            &segments,
                            seg_idx,
                            seg_reading,
                            adapted,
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
                            seg_reading,
                            preferred,
                            max_bonus,
                            seg_left_ctx,
                            seg_right_ctx,
                            base_right_conn,
                            !is_pair,
                        )
                        && (is_pair
                            || !segment_override_vetoed_by_lm(
                                veto_reranker,
                                lm_left_context,
                                active_bias,
                                &segments,
                                seg_idx,
                                seg_reading,
                                preferred,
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

        ConversionPlan {
            segments,
            paths: if used_factorized { Vec::new() } else { paths },
            chosen: if used_factorized { 0 } else { chosen },
            bias,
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

enum LmRerankOutcome {
    Skipped,
    TimedOut,
    Scored(Vec<Option<f64>>),
}

enum LmVetoCheck {
    Allow,
    Veto,
    TimedOut,
}

/// Evaluates whether the local LM decisively vetoes replacing `base_surface`
/// with `cand_surface` (`adjusted_cand - adjusted_base < -LM_BIAS_OVERRIDE_VETO_NATS`).
/// Reports [`LmVetoCheck::TimedOut`] on timeout or non-finite scores so callers
/// fail open and short-circuit any further veto checks in the same conversion.
fn lm_check_override(
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    base_surface: &str,
    cand_surface: &str,
    base_prior: f64,
    cand_prior: f64,
) -> LmVetoCheck {
    let candidates = [base_surface, cand_surface];
    let scores = match left_context {
        Some(ctx) if !ctx.is_empty() => {
            reranker.score_candidates_with_context(ctx, &candidates, LM_RERANK_BUDGET_MS)
        }
        _ => reranker.score_candidates(&candidates, LM_RERANK_BUDGET_MS),
    };
    let Some(scores) = scores else {
        return LmVetoCheck::TimedOut;
    };
    if scores.len() != 2 || !scores.iter().all(|s| s.is_finite()) {
        return LmVetoCheck::TimedOut;
    }
    let s_base = f64::from(scores[0]) + LM_HETERONYM_PRIOR_GAMMA * base_prior;
    let s_cand = f64::from(scores[1]) + LM_HETERONYM_PRIOR_GAMMA * cand_prior;
    if s_cand - s_base < -LM_BIAS_OVERRIDE_VETO_NATS {
        LmVetoCheck::Veto
    } else {
        LmVetoCheck::Allow
    }
}

#[allow(clippy::too_many_arguments)]
fn segment_override_vetoed_by_lm(
    veto_reranker: Option<&dyn SentenceReranker>,
    left_context: Option<&str>,
    bias: &ConversionBias,
    segments: &[SegmentPlan],
    seg_idx: usize,
    seg_reading: &str,
    override_surface: &str,
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
) -> bool {
    let Some(reranker) = veto_reranker else {
        return false;
    };
    if *lm_veto_timed_out || bias.is_ephemeral(seg_reading, override_surface) {
        return false;
    }
    if *lm_veto_checks >= MAX_LM_BIAS_VETO_CHECKS {
        return true;
    }
    *lm_veto_checks += 1;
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
    let _ = left_context;
    match lm_check_override(reranker, None, &base_sentence, &cand_sentence, 0.0, 0.0) {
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

    let orig_base_costs: Vec<i64> = top_k.iter().map(|&idx| base_costs[idx]).collect();
    let owned_surfaces: Vec<String> = top_k.iter().map(|&idx| paths[idx].surface()).collect();
    let surface_refs: Vec<&str> = owned_surfaces.iter().map(String::as_str).collect();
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
        return (LmRerankOutcome::Scored(scored_by_path), None);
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

    (LmRerankOutcome::Scored(scored_by_path), factorized)
}

/// True when `preferred` is a plausible non-emoji exact-reading candidate for
/// `seg_reading` in its segment context `(left_context, right_context)`:
/// - Ephemeral vocabulary entries always pass (no base dictionary POS).
/// - Otherwise, evaluates each dictionary entry's full contextual cost
///   `connection(left, entry.left) + entry.cost + connection(entry.right, right)`
///   against the best non-emoji contextual entry (`< max_bonus`).
/// - When `check_right_clash` is true and `right_context` is an internal
///   following word (`!= eos_left`), also rejects entries whose right-neighbor
///   connection degrades by more than [`RIGHT_CONN_CLASH_THRESHOLD`] relative
///   to `base_right_conn`, preventing cross-POS unigram overrides (e.g. Noun
///   `下記` before V2 `終えてる`) while preserving same-POS homophones.
#[allow(clippy::too_many_arguments)]
fn is_plausible_override(
    view: View<'_>,
    bias: &ConversionBias,
    seg_reading: &str,
    preferred: &str,
    max_bonus: i64,
    left_context: Option<u16>,
    right_context: Option<u16>,
    base_right_conn: Option<i64>,
    check_right_clash: bool,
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
    let Some(key) = view.find(IndexKind::Reading, seg_reading) else {
        return false;
    };
    let eos_left = view.specials().eos_left;
    let has_internal_right = right_context.is_some_and(|r| r != eos_left);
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
    match preferred_cost {
        Some(cost) if best_non_emoji < i64::MAX => cost.saturating_sub(best_non_emoji) < max_bonus,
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

        // (a) Context-conditioned -7.0 nats (< -LM_CTX_VETO_SUSPECT_NATS) triggers one
        // context-free check (-16.0 < -9.0) and vetoes the ungrammatical override.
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
            1,
            "suspicious -7.0 nat drop under left context must run one context-free check"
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
}
