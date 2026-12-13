//! Reproducible AJIMEE-Bench (200 cases: 100 context-free + 100 left-context)
//! evaluator for Soh (`B0+P+SysA`, `+B2`, `+B3`, `+B2+B3-Ctx`).
//!
//! Uses AJIMEE-Bench's official metrics (`utils.py`):
//! - `accuracy@1`: exact match against any reference in `expected_output`
//! - `MinCER`: `min(levenshtein(ref, hyp) / len(ref) for ref in expected_output)`
//!
//! Usage:
//!   cargo run --release -p soh-lm --example eval_ajimee -- \
//!     --dict target/dict/system.sohdict \
//!     --lm target/lm/system.sohlm \
//!     --items downloads/ajimee-bench/JWTD_v2/v1/evaluation_items.json \
//!     [--out-json /tmp/ajimee-soh.json]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use soh_core::dict::{IndexKind, View};
use soh_core::text::to_katakana;
use soh_core::{Dictionary, Engine, Image, Reading, SentenceReranker};
use soh_lm::SohLm;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn kata_to_hira(s: &str) -> String {
    s.chars()
        .map(|c| {
            let cp = c as u32;
            if (0x30A1..=0x30F6).contains(&cp) {
                char::from_u32(cp - 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

fn levenshtein_chars(a: &str, b: &str) -> usize {
    let sa: Vec<char> = a.chars().collect();
    let sb: Vec<char> = b.chars().collect();
    let mut dp: Vec<usize> = (0..=sb.len()).collect();
    for (i, &ca) in sa.iter().enumerate() {
        let mut prev = dp[0];
        dp[0] = i + 1;
        for (j, &cb) in sb.iter().enumerate() {
            let cur = dp[j + 1];
            dp[j + 1] = if ca == cb {
                prev
            } else {
                1 + prev.min(dp[j + 1]).min(dp[j])
            };
            prev = cur;
        }
    }
    dp[sb.len()]
}

fn min_cer(refs: &[String], hyp: &str) -> (f64, usize, usize) {
    let mut best_cer = f64::INFINITY;
    let mut best_ed = 0usize;
    let mut best_len = 1usize;
    for r in refs {
        let rlen = r.chars().count();
        if rlen == 0 {
            continue;
        }
        let ed = levenshtein_chars(r, hyp);
        let cer = (ed as f64) / (rlen as f64);
        if cer < best_cer {
            best_cer = cer;
            best_ed = ed;
            best_len = rlen;
        }
    }
    if !best_cer.is_finite() {
        (1.0, 1, 1)
    } else {
        (best_cer, best_ed, best_len)
    }
}

fn wilson_ci(passed: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (0.0, 0.0);
    }
    let z = 1.959963984540054_f64;
    let n = total as f64;
    let p = (passed as f64) / n;
    let denom = 1.0 + (z * z) / n;
    let center = (p + (z * z) / (2.0 * n)) / denom;
    let half = (z * ((p * (1.0 - p) + (z * z) / (4.0 * n)) / n).sqrt()) / denom;
    (
        (center - half).max(0.0) * 100.0,
        (center + half).min(1.0) * 100.0,
    )
}

#[derive(Clone)]
struct Item {
    index: String,
    context_text: String,
    input: String,
    expected_output: Vec<String>,
}

struct ModeStats {
    name: &'static str,
    pass_all: usize,
    pass_no_ctx: usize,
    pass_with_ctx: usize,
    macro_cer_all: f64,
    macro_cer_no_ctx: f64,
    macro_cer_with_ctx: f64,
    micro_cer_all: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    per_item_pass: Vec<bool>,
    per_item_hyp: Vec<String>,
}

fn eval_mode(
    name: &'static str,
    engine: &Engine,
    lm: Option<&dyn SentenceReranker>,
    use_ctx: bool,
    items: &[Item],
) -> ModeStats {
    let mut pass_all = 0usize;
    let mut pass_no_ctx = 0usize;
    let mut pass_with_ctx = 0usize;
    let mut cer_sum_all = 0.0f64;
    let mut cer_sum_no = 0.0f64;
    let mut cer_sum_ctx = 0.0f64;
    let mut ed_all = 0usize;
    let mut len_all = 0usize;
    let mut n_no = 0usize;
    let mut n_ctx = 0usize;
    let mut lats = Vec::with_capacity(items.len());
    let mut per_item_pass = Vec::with_capacity(items.len());
    let mut per_item_hyp = Vec::with_capacity(items.len());

    // Warmup one short call so page cache / ScratchBuffers are warm.
    if lm.is_some() {
        let w = Reading::untyped("きょうはいいてんきです");
        let _ = engine.plan_with_context_and_lm(&w, 0..w.len(), None, lm);
    }

    for item in items {
        let hira = kata_to_hira(&item.input);
        let reading = Reading::untyped(&hira);
        let ctx = if use_ctx && !item.context_text.is_empty() {
            Some(item.context_text.as_str())
        } else {
            None
        };
        let t0 = Instant::now();
        let plan = engine.plan_with_context_and_lm(&reading, 0..reading.len(), ctx, lm);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        lats.push(ms);

        let hyp: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
        let ok = item.expected_output.iter().any(|r| r == &hyp);
        let (cer, ed, rlen) = min_cer(&item.expected_output, &hyp);

        if ok {
            pass_all += 1;
        }
        cer_sum_all += cer;
        ed_all += ed;
        len_all += rlen;
        if item.context_text.is_empty() {
            n_no += 1;
            if ok {
                pass_no_ctx += 1;
            }
            cer_sum_no += cer;
        } else {
            n_ctx += 1;
            if ok {
                pass_with_ctx += 1;
            }
            cer_sum_ctx += cer;
        }
        per_item_pass.push(ok);
        per_item_hyp.push(hyp);
    }

    lats.sort_by(|a, b| a.total_cmp(b));
    let n = lats.len().max(1);
    ModeStats {
        name,
        pass_all,
        pass_no_ctx,
        pass_with_ctx,
        macro_cer_all: cer_sum_all / (items.len().max(1) as f64),
        macro_cer_no_ctx: cer_sum_no / (n_no.max(1) as f64),
        macro_cer_with_ctx: cer_sum_ctx / (n_ctx.max(1) as f64),
        micro_cer_all: (ed_all as f64) / (len_all.max(1) as f64),
        p50_ms: lats[n / 2],
        p95_ms: lats[(n * 95) / 100],
        p99_ms: lats[((n * 99) / 100).min(n - 1)],
        per_item_pass,
        per_item_hyp,
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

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

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let mut dict_path: Option<PathBuf> = None;
    let mut lm_path: Option<PathBuf> = None;
    let mut items_path: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;
    let mut budget_ms: Option<u32> = None;
    let mut oracle_summary = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dict" => {
                i += 1;
                dict_path = Some(PathBuf::from(args.get(i).ok_or("--dict needs PATH")?));
            }
            "--lm" => {
                i += 1;
                lm_path = Some(PathBuf::from(args.get(i).ok_or("--lm needs PATH")?));
            }
            "--items" => {
                i += 1;
                items_path = Some(PathBuf::from(args.get(i).ok_or("--items needs PATH")?));
            }
            "--out-json" => {
                i += 1;
                out_json = Some(PathBuf::from(args.get(i).ok_or("--out-json needs PATH")?));
            }
            "--budget-ms" => {
                i += 1;
                let raw = args.get(i).ok_or("--budget-ms needs MS")?;
                budget_ms = Some(
                    raw.parse::<u32>()
                        .map_err(|e| format!("--budget-ms: {e}"))?,
                );
            }
            "--oracle-summary" => {
                oracle_summary = true;
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }

    let dict_path = dict_path.ok_or("missing --dict")?;
    let lm_path = lm_path.ok_or("missing --lm")?;
    let items_path = items_path.ok_or("missing --items")?;

    let dict_bytes = fs::read(&dict_path).map_err(|e| format!("read dict: {e}"))?;
    let dict = Dictionary::from_image(Image::new(dict_bytes)).map_err(|e| format!("{e:?}"))?;
    let engine = Engine::with_dictionary(dict);
    let raw_lm = SohLm::open(&lm_path).map_err(|e| format!("open lm: {e}"))?;
    let lm: Arc<dyn SentenceReranker> = match budget_ms {
        Some(ms) => Arc::new(BudgetOverrideLm {
            inner: raw_lm,
            budget_ms: ms,
        }),
        None => Arc::new(raw_lm),
    };

    let text = fs::read_to_string(&items_path).map_err(|e| format!("read items: {e}"))?;
    let root = Json::parse(&text)?;
    let arr = root.as_arr().ok_or("expected JSON array")?;
    let mut items = Vec::with_capacity(arr.len());
    for obj in arr {
        let index = obj
            .get("index")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned();
        let context_text = obj
            .get("context_text")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned();
        let input = obj
            .get("input")
            .and_then(Json::as_str)
            .ok_or("missing input")?
            .to_owned();
        let expected_output: Vec<String> = obj
            .get("expected_output")
            .and_then(Json::as_arr)
            .ok_or("missing expected_output")?
            .iter()
            .filter_map(Json::as_str)
            .map(str::to_owned)
            .collect();
        items.push(Item {
            index,
            context_text,
            input,
            expected_output,
        });
    }

    let total = items.len();
    let n_no = items.iter().filter(|x| x.context_text.is_empty()).count();
    let n_ctx = total - n_no;
    println!(
        "AJIMEE-Bench: total={total} (no_ctx={n_no}, with_ctx={n_ctx}), dict={}, lm={}",
        engine.dictionary().label(),
        lm.label()
    );

    let modes = [
        eval_mode("B0+P+SysA", &engine, None, false, &items),
        eval_mode("B0+P+SysA+B2", &engine, None, true, &items),
        eval_mode("B0+P+SysA+B3", &engine, Some(lm.as_ref()), false, &items),
        eval_mode(
            "B0+P+SysA+B2+B3-Ctx",
            &engine,
            Some(lm.as_ref()),
            true,
            &items,
        ),
    ];

    for m in &modes {
        let (lo_all, hi_all) = wilson_ci(m.pass_all, total);
        let (lo_no, hi_no) = wilson_ci(m.pass_no_ctx, n_no);
        let (lo_ctx, hi_ctx) = wilson_ci(m.pass_with_ctx, n_ctx);
        println!(
            "{:<20} ALL={:3}/{} ({:5.1}%, CI {:4.1}-{:4.1}%, MinCER={:.4}, Micro={:.4}) | no_ctx={:3}/{} ({:5.1}%, CI {:4.1}-{:4.1}%, MinCER={:.4}) | with_ctx={:3}/{} ({:5.1}%, CI {:4.1}-{:4.1}%, MinCER={:.4}) | p50={:.2} p95={:.2} p99={:.2}ms",
            m.name,
            m.pass_all, total, 100.0 * m.pass_all as f64 / total as f64, lo_all, hi_all, m.macro_cer_all, m.micro_cer_all,
            m.pass_no_ctx, n_no, 100.0 * m.pass_no_ctx as f64 / n_no as f64, lo_no, hi_no, m.macro_cer_no_ctx,
            m.pass_with_ctx, n_ctx, 100.0 * m.pass_with_ctx as f64 / n_ctx as f64, lo_ctx, hi_ctx, m.macro_cer_with_ctx,
            m.p50_ms, m.p95_ms, m.p99_ms
        );
    }

    if oracle_summary {
        print_aggregate_oracle_summary(&engine, lm.as_ref(), &items, &modes[2], &modes[3]);
    }

    if let Some(out) = out_json {
        let mut s = String::from("{\n  \"modes\": {\n");
        for (mi, m) in modes.iter().enumerate() {
            if mi > 0 {
                s.push_str(",\n");
            }
            s.push_str(&format!(
                "    {}: {{\n      \"pass\": [",
                json_escape(m.name)
            ));
            for (k, &ok) in m.per_item_pass.iter().enumerate() {
                if k > 0 {
                    s.push(',');
                }
                s.push_str(if ok { "true" } else { "false" });
            }
            s.push_str("],\n      \"hyps\": [");
            for (k, h) in m.per_item_hyp.iter().enumerate() {
                if k > 0 {
                    s.push(',');
                }
                s.push_str(&json_escape(h));
            }
            s.push_str("]\n    }");
        }
        s.push_str("\n  }\n}\n");
        let _ = items.first().map(|x| &x.index);
        fs::write(&out, s).map_err(|e| format!("write {}: {e}", out.display()))?;
    }

    Ok(())
}

fn is_dict_dp_reachable(view: View<'_>, hira: &str, gold: &str, allow_kata_fallback: bool) -> bool {
    let h_chars: Vec<char> = hira.chars().collect();
    let g_chars: Vec<char> = gold.chars().collect();
    let hn = h_chars.len();
    let gn = g_chars.len();
    let mut h_byte_at = Vec::with_capacity(hn + 1);
    let mut acc = 0usize;
    h_byte_at.push(0);
    for &ch in &h_chars {
        acc += ch.len_utf8();
        h_byte_at.push(acc);
    }
    let mut g_byte_at = Vec::with_capacity(gn + 1);
    acc = 0;
    g_byte_at.push(0);
    for &ch in &g_chars {
        acc += ch.len_utf8();
        g_byte_at.push(acc);
    }

    let mut dp = vec![vec![false; gn + 1]; hn + 1];
    dp[0][0] = true;
    for i in 0..hn {
        let row_has_true = dp[i].iter().any(|&v| v);
        if !row_has_true {
            continue;
        }
        let h_tail = &hira[h_byte_at[i]..];
        let mut dict_spans: Vec<(usize, &str)> = Vec::new();
        view.walk_prefixes(IndexKind::Reading, h_tail, &mut |r_chars, key| {
            view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
                let surf = view.entry_surface(entry);
                if !surf.is_empty() {
                    dict_spans.push((r_chars, surf));
                }
            });
        });

        for j in 0..gn {
            if !dp[i][j] {
                continue;
            }
            let g_tail = &gold[g_byte_at[j]..];
            // 1. Dictionary entry match
            for &(r_chars, surf) in &dict_spans {
                if i + r_chars <= hn && g_tail.starts_with(surf) {
                    let s_chars = surf.chars().count();
                    if j + s_chars <= gn {
                        dp[i + r_chars][j + s_chars] = true;
                    }
                }
            }
            // 2. Same character (hiragana / ASCII / digit / punctuation pass-through)
            if h_chars[i] == g_chars[j] {
                dp[i + 1][j + 1] = true;
            }
            // 3. Loanword katakana match (`to_katakana` up to 16 chars)
            if allow_kata_fallback {
                let max_k = (hn - i).min(gn - j).min(16);
                for klen in 1..=max_k {
                    let sub_h = &hira[h_byte_at[i]..h_byte_at[i + klen]];
                    let kata = to_katakana(sub_h);
                    if g_tail.starts_with(&kata) {
                        let k_chars = kata.chars().count();
                        if j + k_chars <= gn {
                            dp[i + klen][j + k_chars] = true;
                        }
                    }
                }
            }
        }
    }
    dp[hn][gn]
}

fn seg_list_decomposition(
    engine: &Engine,
    reading: &Reading,
    plan: &soh_core::ConversionPlan,
    snap_surfaces: &[String],
    gold: &str,
) -> Option<Vec<(usize, soh_core::CandidateSource, bool)>> {
    type SegStep = (usize, usize, soh_core::CandidateSource, bool);
    let n_seg = plan.segments.len();
    let g_len = gold.len();
    let mut prev: Vec<Vec<Option<SegStep>>> = vec![vec![None; g_len + 1]; n_seg + 1];
    prev[0][0] = Some((0, 0, soh_core::CandidateSource::BaseVocabulary, true));
    for seg_idx in 0..n_seg {
        let seg = engine.list(reading, plan, seg_idx)?;
        for pos in 0..=g_len {
            if prev[seg_idx][pos].is_none() {
                continue;
            }
            let tail = &gold[pos..];
            for (rank, cand) in seg.candidates.iter().enumerate() {
                if !cand.surface.is_empty() && tail.starts_with(&cand.surface) {
                    let next_pos = pos + cand.surface.len();
                    let in_snap = snap_surfaces.iter().any(|sc| sc.contains(&cand.surface));
                    if prev[seg_idx + 1][next_pos].is_none_or(|(_, old_rank, _, _)| rank < old_rank)
                    {
                        prev[seg_idx + 1][next_pos] = Some((pos, rank, cand.source, in_snap));
                    }
                }
            }
        }
    }
    prev[n_seg][g_len]?;
    let mut diffs = Vec::new();
    let mut cur = g_len;
    for seg_idx in (0..n_seg).rev() {
        let (p_pos, rank, src, in_snap) = prev[seg_idx + 1][cur]?;
        if rank > 0 {
            diffs.push((rank, src, in_snap));
        }
        cur = p_pos;
    }
    Some(diffs)
}

fn is_seg_list_reachable(
    engine: &Engine,
    reading: &Reading,
    plan: &soh_core::ConversionPlan,
    gold: &str,
) -> bool {
    seg_list_decomposition(engine, reading, plan, &[], gold).is_some()
}

/// Prints strictly aggregate integer counts only (never individual items, IDs,
/// readings, or surfaces).
fn print_aggregate_oracle_summary(
    engine: &Engine,
    lm: &dyn SentenceReranker,
    items: &[Item],
    b3_only_stats: &ModeStats,
    full_stats: &ModeStats,
) {
    let view = engine.dictionary().view();
    let mut snap_k_sum_46p = 0usize;
    let mut snap_k_cnt_46p = 0usize;
    let mut b3_pass_full_fail = [0usize; 2];
    let mut in_pass1 = [0usize; 2]; // [no_ctx, with_ctx]
    let mut in_seg_list = [0usize; 2];
    let mut in_dict_dp = [0usize; 2];
    let mut miss_total = [0usize; 2];
    let mut miss_in_pass1 = [0usize; 2];
    let mut miss_in_seg_only = [0usize; 2];
    let mut miss_in_dict_reseg = [0usize; 2];
    let mut miss_true_oov = [0usize; 2];
    let mut miss_lm_pref_pass1 = 0usize;
    let mut miss_pass1_clamped = 0usize;
    let mut miss_pass1_prior = 0usize;
    let mut miss_pass1_untapered = 0usize;
    let mut miss_pass1_tapered_cost = 0usize;
    let mut miss_pass1_overridden = 0usize;
    let mut miss_lm_pref_seg = 0usize;
    let mut miss_lm_pref_reseg = 0usize;
    let mut miss_lm_pref_oov = 0usize;
    let mut miss_lm_strong_2nat = 0usize;
    let mut miss_segs_1_2 = 0usize;
    let mut miss_segs_3_4 = 0usize;
    let mut miss_segs_5p = 0usize;
    let mut miss_chars_le20 = 0usize;
    let mut miss_chars_21_45 = 0usize;
    let mut miss_chars_46p = 0usize;
    let mut seg_miss_diff1 = 0usize;
    let mut seg_miss_diff2 = 0usize;
    let mut seg_miss_diff3p = 0usize;
    let mut seg_miss_src_base = 0usize;
    let mut seg_miss_src_comp = 0usize;
    let mut seg_miss_src_kata = 0usize;
    let mut seg_miss_src_eph = 0usize;
    let mut seg_miss_src_other = 0usize;
    let mut seg_miss_rank_2_3 = 0usize;
    let mut seg_miss_rank_4_6 = 0usize;
    let mut seg_miss_rank_7p = 0usize;
    let mut seg_miss_all_in_paths = 0usize;
    let mut seg_miss_in_final_plan = 0usize;
    let mut seg_lmpref_diff1 = 0usize;
    let mut seg_lmpref_diff2 = 0usize;
    let mut seg_lmpref_diff3p = 0usize;
    let mut seg_lmpref_in_final = 0usize;
    let mut seg_lmpref_src_base = 0usize;
    let mut seg_lmpref_src_comp = 0usize;
    let mut seg_lmpref_rank_2_3 = 0usize;
    let mut seg_lmpref_rank_4_6 = 0usize;
    let mut seg_lmpref_rank_7p = 0usize;
    let mut pass1_gap_le250 = 0usize;
    let mut pass1_gap_le600 = 0usize;
    let mut pass1_gap_le1200 = 0usize;
    let mut pass1_gap_gt1200 = 0usize;
    let mut pass1_ovr_b3_won = 0usize;
    let mut reseg_dict_only = 0usize;
    let mut reseg_needs_kata = 0usize;

    for (idx, item) in items.iter().enumerate() {
        let bucket = usize::from(!item.context_text.is_empty());
        let hira = kata_to_hira(&item.input);
        let reading = Reading::untyped(&hira);
        let ctx = (!item.context_text.is_empty()).then_some(item.context_text.as_str());

        let snap = engine.inspect_lm_shortlist(&reading, 0..reading.len(), ctx);
        if hira.chars().count() >= 46 {
            if let Some(ref s) = snap {
                snap_k_sum_46p += s.candidates.len();
                snap_k_cnt_46p += 1;
            }
        }
        if b3_only_stats.per_item_pass[idx] && !full_stats.per_item_pass[idx] {
            b3_pass_full_fail[bucket] += 1;
        }
        let has_pass1 = snap.as_ref().is_some_and(|s| {
            s.candidates
                .iter()
                .any(|c| item.expected_output.iter().any(|r| r == &c.surface))
        });
        if has_pass1 {
            in_pass1[bucket] += 1;
        }

        let plan = engine.plan_with_context_and_lm(&reading, 0..reading.len(), ctx, Some(lm));
        let has_seg = item
            .expected_output
            .iter()
            .any(|g| is_seg_list_reachable(engine, &reading, &plan, g));
        if has_seg {
            in_seg_list[bucket] += 1;
        }

        let has_dp_strict = item
            .expected_output
            .iter()
            .any(|g| is_dict_dp_reachable(view, &hira, g, false));
        let has_dp = has_seg
            || has_pass1
            || has_dp_strict
            || item
                .expected_output
                .iter()
                .any(|g| is_dict_dp_reachable(view, &hira, g, true));
        if has_dp {
            in_dict_dp[bucket] += 1;
        }

        if !full_stats.per_item_pass[idx] {
            miss_total[bucket] += 1;
            let n_segs = plan.segments.len();
            if n_segs <= 2 {
                miss_segs_1_2 += 1;
            } else if n_segs <= 4 {
                miss_segs_3_4 += 1;
            } else {
                miss_segs_5p += 1;
            }
            let n_chars = hira.chars().count();
            if n_chars <= 20 {
                miss_chars_le20 += 1;
            } else if n_chars <= 45 {
                miss_chars_21_45 += 1;
            } else {
                miss_chars_46p += 1;
            }

            let hyp = &full_stats.per_item_hyp[idx];
            let mut lm_prefers = false;
            let mut best_delta = f32::NEG_INFINITY;
            for g in &item.expected_output {
                let pair = [hyp.as_str(), g.as_str()];
                let sc = match ctx {
                    Some(c) if !c.is_empty() => lm.score_candidates_with_context(c, &pair, 5000),
                    _ => lm.score_candidates(&pair, 5000),
                };
                if let Some(s) = sc {
                    if s.len() == 2 && s[1] > s[0] {
                        lm_prefers = true;
                        best_delta = best_delta.max(s[1] - s[0]);
                    }
                }
            }
            if best_delta >= 2.0 {
                miss_lm_strong_2nat += 1;
            }

            if has_pass1 {
                miss_in_pass1[bucket] += 1;
                if lm_prefers {
                    miss_lm_pref_pass1 += 1;
                    if let Some(ref s) = snap {
                        if let Some(gc) = s
                            .candidates
                            .iter()
                            .find(|c| item.expected_output.iter().any(|r| r == &c.surface))
                        {
                            let p0 = &s.candidates[0];
                            if gc.splits_kana_heteronym {
                                miss_pass1_clamped += 1;
                            } else if gc.prior_offset < p0.prior_offset - 0.25 {
                                miss_pass1_prior += 1;
                            } else {
                                let hyp_eff = s
                                    .candidates
                                    .iter()
                                    .find(|c| c.surface == *hyp)
                                    .map_or(p0.effective_base_cost, |hc| hc.effective_base_cost);
                                let lm_gain_cost =
                                    (best_delta.max(0.0) as f64 * s.alpha).round() as i64;
                                let cost_diff = gc.effective_base_cost.saturating_sub(hyp_eff);
                                if cost_diff <= lm_gain_cost {
                                    miss_pass1_overridden += 1;
                                    if b3_only_stats.per_item_pass[idx] {
                                        pass1_ovr_b3_won += 1;
                                    }
                                } else {
                                    let resid = cost_diff.saturating_sub(lm_gain_cost);
                                    if resid <= 250 {
                                        pass1_gap_le250 += 1;
                                    } else if resid <= 600 {
                                        pass1_gap_le600 += 1;
                                    } else if resid <= 1200 {
                                        pass1_gap_le1200 += 1;
                                    } else {
                                        pass1_gap_gt1200 += 1;
                                    }
                                    if gc.effective_base_cost == gc.raw_base_cost {
                                        miss_pass1_untapered += 1;
                                    } else {
                                        miss_pass1_tapered_cost += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            } else if has_seg {
                miss_in_seg_only[bucket] += 1;
                let in_final = item
                    .expected_output
                    .iter()
                    .any(|g| plan.has_path_surface(g));
                if in_final {
                    seg_miss_in_final_plan += 1;
                }
                if lm_prefers {
                    miss_lm_pref_seg += 1;
                    if in_final {
                        seg_lmpref_in_final += 1;
                    }
                }
                let snap_surfs: Vec<String> = snap
                    .as_ref()
                    .map(|s| s.candidates.iter().map(|c| c.surface.clone()).collect())
                    .unwrap_or_default();
                if let Some(diffs) = item
                    .expected_output
                    .iter()
                    .find_map(|g| seg_list_decomposition(engine, &reading, &plan, &snap_surfs, g))
                {
                    match diffs.len() {
                        0 | 1 => {
                            seg_miss_diff1 += 1;
                            if lm_prefers {
                                seg_lmpref_diff1 += 1;
                            }
                        }
                        2 => {
                            seg_miss_diff2 += 1;
                            if lm_prefers {
                                seg_lmpref_diff2 += 1;
                            }
                        }
                        _ => {
                            seg_miss_diff3p += 1;
                            if lm_prefers {
                                seg_lmpref_diff3p += 1;
                            }
                        }
                    }
                    if diffs.iter().all(|&(_, _, inp)| inp) {
                        seg_miss_all_in_paths += 1;
                    }
                    for (rank, src, _) in diffs {
                        match src {
                            soh_core::CandidateSource::BaseVocabulary => {
                                seg_miss_src_base += 1;
                                if lm_prefers {
                                    seg_lmpref_src_base += 1;
                                }
                            }
                            soh_core::CandidateSource::Composed => {
                                seg_miss_src_comp += 1;
                                if lm_prefers {
                                    seg_lmpref_src_comp += 1;
                                }
                            }
                            soh_core::CandidateSource::KatakanaFallback
                            | soh_core::CandidateSource::CharacterForm => seg_miss_src_kata += 1,
                            soh_core::CandidateSource::EphemeralVocabulary => seg_miss_src_eph += 1,
                            _ => seg_miss_src_other += 1,
                        }
                        if rank <= 2 {
                            seg_miss_rank_2_3 += 1;
                            if lm_prefers {
                                seg_lmpref_rank_2_3 += 1;
                            }
                        } else if rank <= 5 {
                            seg_miss_rank_4_6 += 1;
                            if lm_prefers {
                                seg_lmpref_rank_4_6 += 1;
                            }
                        } else {
                            seg_miss_rank_7p += 1;
                            if lm_prefers {
                                seg_lmpref_rank_7p += 1;
                            }
                        }
                    }
                }
            } else if has_dp {
                miss_in_dict_reseg[bucket] += 1;
                if lm_prefers {
                    miss_lm_pref_reseg += 1;
                }
                if has_dp_strict {
                    reseg_dict_only += 1;
                } else {
                    reseg_needs_kata += 1;
                }
            } else {
                miss_true_oov[bucket] += 1;
                if lm_prefers {
                    miss_lm_pref_oov += 1;
                }
            }
        }
    }

    println!("=== Aggregate Oracle & Miss Decomposition (0 items printed) ===");
    println!(
        "Oracle reachability: pass1_topk={}/{} (no={}, ctx={}) | seg_list={}/{} (no={}, ctx={}) | dict_dp={}/{} (no={}, ctx={})",
        in_pass1[0] + in_pass1[1],
        items.len(),
        in_pass1[0],
        in_pass1[1],
        in_seg_list[0] + in_seg_list[1],
        items.len(),
        in_seg_list[0],
        in_seg_list[1],
        in_dict_dp[0] + in_dict_dp[1],
        items.len(),
        in_dict_dp[0],
        in_dict_dp[1],
    );
    println!(
        "Miss breakdown (total={}: no={}, ctx={}): in_pass1={} (no={}, ctx={}, lm_pref={}) | in_seg_not_pass1={} (no={}, ctx={}, lm_pref={}) | dict_reseg={} (no={}, ctx={}, lm_pref={}) | true_oov={} (no={}, ctx={}, lm_pref={}) | lm_pref>=2.0nats={}",
        miss_total[0] + miss_total[1],
        miss_total[0],
        miss_total[1],
        miss_in_pass1[0] + miss_in_pass1[1],
        miss_in_pass1[0],
        miss_in_pass1[1],
        miss_lm_pref_pass1,
        miss_in_seg_only[0] + miss_in_seg_only[1],
        miss_in_seg_only[0],
        miss_in_seg_only[1],
        miss_lm_pref_seg,
        miss_in_dict_reseg[0] + miss_in_dict_reseg[1],
        miss_in_dict_reseg[0],
        miss_in_dict_reseg[1],
        miss_lm_pref_reseg,
        miss_true_oov[0] + miss_true_oov[1],
        miss_true_oov[0],
        miss_true_oov[1],
        miss_lm_pref_oov,
        miss_lm_strong_2nat,
    );
    println!(
        "Miss geometry: segs(1..2={}, 3..4={}, 5+={}) | reading_chars(<=20={}, 21..45={}, 46+={})",
        miss_segs_1_2,
        miss_segs_3_4,
        miss_segs_5p,
        miss_chars_le20,
        miss_chars_21_45,
        miss_chars_46p,
    );
    println!(
        "Pass1 LM-pref blocker buckets (n={}): clamped={}, prior={}, untapered_cost={}, tapered_cost={}, overridden_after_pass1={}",
        miss_lm_pref_pass1,
        miss_pass1_clamped,
        miss_pass1_prior,
        miss_pass1_untapered,
        miss_pass1_tapered_cost,
        miss_pass1_overridden,
    );
    println!(
        "Seg-not-Pass1 anatomy: diff_segs(1={}, 2={}, 3+={}), all_segs_in_plan_paths={}, in_final_paths={} | seg_src(base={}, comp={}, kata={}, eph={}, other={}) | list_rank(2..3={}, 4..6={}, 7+={})",
        seg_miss_diff1,
        seg_miss_diff2,
        seg_miss_diff3p,
        seg_miss_all_in_paths,
        seg_miss_in_final_plan,
        seg_miss_src_base,
        seg_miss_src_comp,
        seg_miss_src_kata,
        seg_miss_src_eph,
        seg_miss_src_other,
        seg_miss_rank_2_3,
        seg_miss_rank_4_6,
        seg_miss_rank_7p,
    );
    println!(
        "Pass1 LM-pref detail: resid_cost(<=250={}, 251..600={}, 601..1200={}, 1201+={}) | ovr_b3_won={}",
        pass1_gap_le250, pass1_gap_le600, pass1_gap_le1200, pass1_gap_gt1200, pass1_ovr_b3_won
    );
    println!(
        "Seg-not-Pass1 LM-pref detail (n={}): diff(1={}, 2={}, 3+={}), in_final_paths={} | src(base={}, comp={}) | rank(2..3={}, 4..6={}, 7+={})",
        miss_lm_pref_seg,
        seg_lmpref_diff1,
        seg_lmpref_diff2,
        seg_lmpref_diff3p,
        seg_lmpref_in_final,
        seg_lmpref_src_base,
        seg_lmpref_src_comp,
        seg_lmpref_rank_2_3,
        seg_lmpref_rank_4_6,
        seg_lmpref_rank_7p,
    );
    println!(
        "Reseg anatomy: dict_only={}, needs_kata_loanword={} | avg_pass1_k_46p={:.1} | b3_pass_full_fail=(no={}, ctx={})",
        reseg_dict_only,
        reseg_needs_kata,
        snap_k_sum_46p as f64 / snap_k_cnt_46p.max(1) as f64,
        b3_pass_full_fail[0],
        b3_pass_full_fail[1],
    );
}

// Minimal dependency-free JSON parser (same pattern as bench_lm.rs).
#[derive(Debug)]
enum Json {
    Null,
    Bool,
    Num,
    Str(String),
    Arr(Vec<Json>),
    Obj(HashMap<String, Json>),
}

impl Json {
    fn parse(input: &str) -> Result<Json, String> {
        let mut p = Parser {
            b: input.as_bytes(),
            pos: 0,
        };
        p.value()
    }
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(key),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
}

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
            self.pos += 1;
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        if self.pos >= self.b.len() {
            return Err("unexpected EOF".into());
        }
        match self.b[self.pos] {
            b'"' => self.string().map(Json::Str),
            b'[' => self.array(),
            b'{' => self.object(),
            b't' => {
                self.pos += 4;
                Ok(Json::Bool)
            }
            b'f' => {
                self.pos += 5;
                Ok(Json::Bool)
            }
            b'n' => {
                self.pos += 4;
                Ok(Json::Null)
            }
            _ => {
                while self.pos < self.b.len()
                    && !matches!(
                        self.b[self.pos],
                        b',' | b']' | b'}' | b' ' | b'\n' | b'\r' | b'\t'
                    )
                {
                    self.pos += 1;
                }
                Ok(Json::Num)
            }
        }
    }
    fn string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.b.len() {
            let byte = self.b[self.pos];
            if byte == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if byte == b'\\' {
                self.pos += 1;
                if self.pos >= self.b.len() {
                    return Err("unterminated escape".into());
                }
                match self.b[self.pos] {
                    b'"' => {
                        out.push('"');
                        self.pos += 1;
                    }
                    b'\\' => {
                        out.push('\\');
                        self.pos += 1;
                    }
                    b'/' => {
                        out.push('/');
                        self.pos += 1;
                    }
                    b'n' => {
                        out.push('\n');
                        self.pos += 1;
                    }
                    b'r' => {
                        out.push('\r');
                        self.pos += 1;
                    }
                    b't' => {
                        out.push('\t');
                        self.pos += 1;
                    }
                    b'u' => {
                        self.pos += 1;
                        let hex = std::str::from_utf8(&self.b[self.pos..self.pos + 4])
                            .map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("bad escape {other}")),
                }
            } else {
                let s = std::str::from_utf8(&self.b[self.pos..]).map_err(|e| e.to_string())?;
                let ch = s.chars().next().ok_or("eof")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated string".into())
    }
    fn array(&mut self) -> Result<Json, String> {
        self.pos += 1; // '['
        let mut out = Vec::new();
        self.ws();
        if self.pos < self.b.len() && self.b[self.pos] == b']' {
            self.pos += 1;
            return Ok(Json::Arr(out));
        }
        loop {
            out.push(self.value()?);
            self.ws();
            if self.pos >= self.b.len() {
                return Err("unterminated array".into());
            }
            match self.b[self.pos] {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Ok(Json::Arr(out));
                }
                other => return Err(format!("unexpected byte {other} in array")),
            }
        }
    }
    fn object(&mut self) -> Result<Json, String> {
        self.pos += 1; // '{'
        let mut map = HashMap::new();
        self.ws();
        if self.pos < self.b.len() && self.b[self.pos] == b'}' {
            self.pos += 1;
            return Ok(Json::Obj(map));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            if self.pos >= self.b.len() || self.b[self.pos] != b':' {
                return Err("expected ':'".into());
            }
            self.pos += 1;
            let v = self.value()?;
            map.insert(k, v);
            self.ws();
            if self.pos >= self.b.len() {
                return Err("unterminated object".into());
            }
            match self.b[self.pos] {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Ok(Json::Obj(map));
                }
                other => return Err(format!("unexpected byte {other} in object")),
            }
        }
    }
}
