use super::{Candidate, SegmentRequest, SentenceRequest};

/// What a ranker wants the engine to prepare. Everything is off by default,
/// so a ranker that does not look beyond one segment costs nothing extra.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankerNeeds {
    /// How many of the lowest-cost whole-reading paths to list for
    /// [`Ranker::choose_sentence`] and [`SegmentRequest::sentence`]. 0: none.
    pub sentence_paths: usize,
    /// Fill in [`Candidate::words`].
    pub words: bool,
}

/// Orders generated candidates.
pub trait Ranker: Send + Sync {
    /// What this ranker wants prepared for it.
    fn needs(&self) -> RankerNeeds {
        RankerNeeds::default()
    }

    /// Scores each whole-reading path with an effective cost (lower is
    /// preferred). Used when session work context or adaptation combines
    /// bounded bonuses with the ranker's own sentence scores.
    ///
    /// The default returns each path's lattice cost.
    fn sentence_costs(&self, sentence: &SentenceRequest<'_>) -> Vec<i64> {
        sentence.paths.iter().map(|path| path.cost).collect()
    }

    /// Chooses the whole-reading path the conversion shows: its segments
    /// become the segments, and its text becomes the first candidate of each
    /// of them. Returns an index into `sentence.paths`; the engine uses the
    /// lowest-cost path when the index is out of range. Only called when
    /// [`RankerNeeds::sentence_paths`] is not 0.
    fn choose_sentence(&self, _sentence: &SentenceRequest<'_>) -> usize {
        0
    }

    /// Returns the display order as indices into `candidates`, best first.
    /// The result must be a permutation of `0..candidates.len()`; the engine
    /// falls back to generation order when it is not.
    fn rank(&self, request: &SegmentRequest<'_>, candidates: &[Candidate]) -> Vec<usize>;

    /// Like [`Ranker::rank`], applying per-candidate bounded cost reductions
    /// (`bonuses`, positive values reduce effective cost) from active session
    /// context or adaptation before ordering.
    ///
    /// The default ignores `bonuses` and delegates to [`Ranker::rank`].
    fn rank_with_bonuses(
        &self,
        request: &SegmentRequest<'_>,
        candidates: &[Candidate],
        bonuses: &[i64],
    ) -> Vec<usize> {
        let _ = bonuses;
        self.rank(request, candidates)
    }
}

/// Scores a small shortlist of reading-constrained whole-sentence candidate
/// surfaces (M3-B, contract section 4.11).
///
/// Implementations must be immutable and thread-safe (`Send + Sync`), perform
/// no file or network I/O during scoring, never log or store text, and honor
/// `budget_ms` (returning `None` immediately on budget expiry or error so the
/// core falls back to the base lattice + ranking result).
pub trait SentenceReranker: Send + Sync {
    /// Returns one finite log-likelihood score per candidate surface (higher
    /// is more likely) within `budget_ms` milliseconds, or `None` to fall back
    /// immediately to the base ranking.
    ///
    /// Callers only inspect pairwise deltas `scores[i] - scores[j]`, so
    /// implementations may omit constant shared-prefix log-probabilities.
    fn score_candidates(&self, surfaces: &[&str], budget_ms: u32) -> Option<Vec<f32>>;

    /// Like [`SentenceReranker::score_candidates`], conditioning scores on
    /// immediate preceding-paragraph `left_context` from the active work
    /// context (B3-Ctx).
    ///
    /// Implementations should return conditional log-likelihoods whose pairwise
    /// deltas `scores[i] - scores[j]` match full
    /// `log P(left_context + surfaces[i]) - log P(left_context + surfaces[j])`.
    /// The default ignores `left_context` and delegates to
    /// [`SentenceReranker::score_candidates`].
    fn score_candidates_with_context(
        &self,
        _left_context: &str,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        self.score_candidates(surfaces, budget_ms)
    }

    /// Like [`SentenceReranker::score_candidates_with_context`], additionally
    /// supplying the shared input `reading` when scoring reading-exact
    /// whole-sentence conversion shortlists (`Soh-LM v3`).
    ///
    /// Non-reading-conditioned models (`Soh-LM v1` / `v2`) ignore `reading` via
    /// the default delegation, while `stray` and `veto` probes (whose
    /// candidates do not share one reading) keep calling
    /// [`SentenceReranker::score_candidates`] /
    /// [`SentenceReranker::score_candidates_with_context`] directly.
    fn score_candidates_with_reading(
        &self,
        left_context: Option<&str>,
        reading: &str,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        let _ = reading;
        match left_context {
            Some(ctx) if !ctx.is_empty() => {
                self.score_candidates_with_context(ctx, surfaces, budget_ms)
            }
            _ => self.score_candidates(surfaces, budget_ms),
        }
    }

    /// Marks the beginning of a single discrete conversion call (`Engine::plan_with`).
    ///
    /// Stateful on-device accelerators (such as `SohLm`'s ephemeral intra-conversion
    /// prefix KV cache) may reuse shared prefix activations across Pass-1 shortlist
    /// scoring, Pass-2 beam refinement, and Stage-5/7 sanity vetoes while the scope
    /// is active, and MUST zeroize and drop all cached prefix state when the matching
    /// [`SentenceReranker::end_conversion_scope`] runs.
    fn begin_conversion_scope(&self) {}

    /// Marks the end of a single discrete conversion call (`Engine::plan_with`),
    /// paired via RAII `Drop` with [`SentenceReranker::begin_conversion_scope`].
    fn end_conversion_scope(&self) {}

    /// Optional override for the engine's outer conversion wall-clock deadline
    /// (in milliseconds), used by deterministic offline evaluation harnesses and
    /// parallel unit tests so OS thread contention cannot nondeterministically
    /// skip multi-pass refinement or Stage 5/7 sanity vetoes. Production
    /// rerankers return `None`.
    fn conversion_deadline_override_ms(&self) -> Option<u32> {
        None
    }

    /// When this reranker's subword tokenizer prepends a dummy sentence-initial
    /// whitespace prefix (`add_dummy_prefix`), returns the number of content
    /// characters absorbed after `"▁"` in the leading `BOS` token of `surface`:
    /// - `Some(0)` when `surface` splits off a bare standalone `"▁"` token
    ///   (e.g. `["▁", "退役"]`),
    /// - `Some(k)` (`k >= 1`) when `surface` starts with a fused `"▁{k chars}"`
    ///   token (e.g. `Some(1)` for `["▁体", "液"]`, `Some(2)` for `["▁起動", ...]`).
    ///
    /// Returns `None` for non-subword or non-dummy-prefix rerankers.
    fn bos_dummy_prefix_content_chars(&self, _surface: &str) -> Option<usize> {
        None
    }

    /// Short ASCII label identifying the model (safe to log; never user text).
    fn label(&self) -> &str;
}
