//! Benchmark, verification, and aggregate accuracy harness for `soh-lm`.
//!
//! Anti-leak invariant: for any case with `tier == "measured"`, this program
//! NEVER prints individual case IDs, readings, surfaces, or accepted answers
//! — strictly aggregate counts only.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use soh_core::{Engine, Key, KeyEvent, Reading, SentenceReranker, Session, SessionFeatures};
use soh_lm::SohLm;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let mut model_path: Option<PathBuf> = None;
    let mut dict_path: Option<PathBuf> = None;
    let mut dev_path: Option<PathBuf> = None;
    let mut cases_dir: Option<PathBuf> = None;
    let mut mode_info = false;
    let mut mode_verify_stdin = false;
    let mut mode_tokenize_jsonl = false;
    let mut mode_score_jsonl = false;
    let mut mode_bench_k8 = false;
    let mut mode_eval = false;
    let mut rounds: usize = 50;
    let mut budget_ms: u32 = soh_core::limits::LM_RERANK_BUDGET_MS;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = Some(PathBuf::from(args.get(i).ok_or("--model needs PATH")?));
            }
            "--dict" => {
                i += 1;
                dict_path = Some(PathBuf::from(args.get(i).ok_or("--dict needs PATH")?));
            }
            "--dev" => {
                i += 1;
                dev_path = Some(PathBuf::from(args.get(i).ok_or("--dev needs PATH")?));
            }
            "--cases" => {
                i += 1;
                cases_dir = Some(PathBuf::from(args.get(i).ok_or("--cases needs DIR")?));
            }
            "--info" => mode_info = true,
            "--verify-stdin" => mode_verify_stdin = true,
            "--tokenize-jsonl" => mode_tokenize_jsonl = true,
            "--score-jsonl" => mode_score_jsonl = true,
            "--bench-k8" => mode_bench_k8 = true,
            "--eval" => mode_eval = true,
            "--rounds" => {
                i += 1;
                rounds = args
                    .get(i)
                    .ok_or("--rounds needs N")?
                    .parse()
                    .map_err(|_| "invalid --rounds")?;
            }
            "--budget-ms" => {
                i += 1;
                budget_ms = args
                    .get(i)
                    .ok_or("--budget-ms needs MS")?
                    .parse()
                    .map_err(|_| "invalid --budget-ms")?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let model_path = model_path.ok_or("missing --model PATH")?;
    let t0 = Instant::now();
    let lm = Arc::new(
        SohLm::open(&model_path).map_err(|e| format!("open {}: {e}", model_path.display()))?,
    );
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if mode_info
        || (!mode_verify_stdin
            && !mode_tokenize_jsonl
            && !mode_score_jsonl
            && !mode_bench_k8
            && !mode_eval)
    {
        let info = lm.info();
        println!("label: {}", lm.label());
        println!("load_ms: {load_ms:.2}");
        println!("lm_mmap: {}", lm.is_memory_mapped());
        if let Some(dp) = dict_path.as_deref() {
            if !mode_bench_k8 && !mode_eval {
                let dt0 = Instant::now();
                let (dict, dict_mapped) = soh_lm::open_dictionary_readonly(dp)
                    .ok_or_else(|| format!("open dict {} failed", dp.display()))?;
                println!(
                    "dict: {} (load {:.2}ms, mmap: {dict_mapped})",
                    dict.label(),
                    dt0.elapsed().as_secs_f64() * 1000.0
                );
                let engine = Engine::with_dictionary(dict);
                let r = Reading::untyped("このすれっどのきゅうたいえきだけおねがいします");
                let _ = engine.plan_with_lm(&r, 0..r.len(), Some(lm.as_ref()));
                report_process_footprint();
            }
        } else {
            report_process_footprint();
        }
        println!(
            "version: {}, arch: {}, bytes: {}, vocab: {}, n_positions: {}, n_embd: {}, n_layer: {}, n_head: {}, n_kv_head: {}, n_inner: {}, quant: {}, bos: {}, unk: {}, rope_theta: {}, rms_norm_eps: {}, score_scale: {}, lower: {}, dummy_prefix: {}, wpe_f16: {}, byte_fallback: {}, untied_lm_head: {}, reading_conditioned: {}",
            info.version,
            info.arch_kind,
            info.file_size,
            info.vocab_size,
            info.n_positions,
            info.n_embd,
            info.n_layer,
            info.n_head,
            info.n_kv_head,
            info.n_inner,
            info.quant_kind,
            info.bos_id,
            info.unk_id,
            info.rope_theta,
            info.rms_norm_eps,
            info.score_scale,
            info.do_lower_case,
            info.add_dummy_prefix,
            info.wpe_f16,
            info.byte_fallback,
            info.untied_lm_head,
            info.reading_conditioned
        );
    }

    if mode_verify_stdin {
        run_verify_stdin(&lm)?;
    }

    if mode_tokenize_jsonl {
        run_tokenize_jsonl(&lm)?;
    }

    if mode_score_jsonl {
        run_score_jsonl(&lm)?;
    }

    if mode_bench_k8 {
        run_bench_k8(
            &lm,
            dict_path.as_deref(),
            dev_path.as_deref(),
            rounds,
            budget_ms,
        )?;
    }

    if mode_eval {
        let dict_path = dict_path.ok_or("--eval requires --dict PATH")?;
        run_eval(
            &lm,
            &dict_path,
            dev_path.as_deref(),
            cases_dir.as_deref(),
            budget_ms,
        )?;
    }

    Ok(())
}

/// Reads UTF-8 lines from stdin; for each line prints `ids_csv\tscore` using
/// batched scoring so `compile_sohlm.py` can compare exact tokenization and
/// Q8_0 vs PyTorch FP32 log-likelihoods.
fn run_verify_stdin(lm: &SohLm) -> Result<(), String> {
    let stdin = io::stdin();
    let lines: Vec<String> = stdin
        .lock()
        .lines()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    if lines.is_empty() {
        return Ok(());
    }
    let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
    let scores = lm
        .score_candidates_unbounded(&refs)
        .ok_or_else(|| "scoring returned None".to_owned())?;
    let mut stdout = io::stdout().lock();
    for (text, score) in lines.iter().zip(scores.iter()) {
        let ids = lm.tokenize(text, false);
        let ids_str: Vec<String> = ids.iter().map(u32::to_string).collect();
        writeln!(stdout, "{}\t{score:.6}", ids_str.join(",")).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Reads JSON-encoded strings (one per line) from stdin and prints
/// `{"ids": [...], "ids_bos": [...]}` per line, safely supporting embedded
/// newlines and control characters for exact tokenizer parity tests.
fn run_tokenize_jsonl(lm: &SohLm) -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = Json::parse(trimmed)?;
        let text = val
            .as_str()
            .ok_or_else(|| "expected JSON string line".to_owned())?;
        let ids = lm.tokenize(text, false);
        let ids_bos = lm.tokenize(text, true);
        let fmt_ids =
            |xs: &[u32]| -> String { xs.iter().map(u32::to_string).collect::<Vec<_>>().join(",") };
        writeln!(
            stdout,
            "{{\"ids\":[{}],\"ids_bos\":[{}]}}",
            fmt_ids(&ids),
            fmt_ids(&ids_bos)
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Reads JSON-lines `{"left_context": "...", "surfaces": [...]}` from stdin
/// and outputs `{"scores": [...]}` using unbounded budget for exact numerical
/// log-likelihood parity checks against PyTorch.
fn run_score_jsonl(lm: &SohLm) -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let doc = Json::parse(trimmed)?;
        let left_ctx = doc.get("left_context").and_then(Json::as_str).unwrap_or("");
        let arr = doc
            .get("surfaces")
            .and_then(Json::as_arr)
            .ok_or_else(|| "missing surfaces array".to_owned())?;
        let surfaces: Vec<String> = arr
            .iter()
            .map(|x| {
                x.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| "surface must be string".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<&str> = surfaces.iter().map(String::as_str).collect();
        let scores = if left_ctx.is_empty() {
            lm.score_candidates_unbounded(&refs)
        } else {
            lm.score_candidates_with_context(left_ctx, &refs, 60_000)
        }
        .ok_or_else(|| "scoring returned None".to_owned())?;
        let scores_s: Vec<String> = scores.iter().map(|s| format!("{s:.7}")).collect();
        writeln!(stdout, "{{\"scores\":[{}]}}", scores_s.join(",")).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn run_bench_k8(
    lm: &SohLm,
    dict_path: Option<&Path>,
    dev_path: Option<&Path>,
    rounds: usize,
    budget_ms: u32,
) -> Result<(), String> {
    // Build realistic K=8 shortlists (from dev cases + system dict when given,
    // otherwise synthetic Japanese IME shortlists).
    let batches: Vec<Vec<String>> = if let (Some(dp), Some(devp)) = (dict_path, dev_path) {
        let (dict, _) = soh_lm::open_dictionary_readonly(dp)
            .ok_or_else(|| format!("open dict {} failed", dp.display()))?;
        let engine = Engine::with_dictionary(dict);
        let cases = load_cases(devp)?;
        let mut out = Vec::new();
        for c in &cases {
            let reading = Reading::untyped(&c.reading);
            let segs = engine.convert(&reading, 0..reading.len());
            let base: String = segs
                .iter()
                .map(|s| s.candidates[0].surface.as_str())
                .collect();
            let mut list = vec![base];
            for acc in &c.accept {
                if !list.contains(acc) {
                    list.push(acc.clone());
                }
            }
            while list.len() < 8 {
                let variant = format!("{}{}", c.reading, list.len());
                list.push(variant);
            }
            list.truncate(8);
            out.push(list);
        }
        out
    } else {
        vec![
            vec![
                "効果てた".to_owned(),
                "こう勝てた".to_owned(),
                "降下てた".to_owned(),
                "効果手た".to_owned(),
                "効果でた".to_owned(),
                "高価てた".to_owned(),
                "硬化てた".to_owned(),
                "公課てた".to_owned(),
            ],
            vec![
                "で楽しってる？".to_owned(),
                "出たの知ってる？".to_owned(),
                "出たの湿ってる？".to_owned(),
                "出たのしってる？".to_owned(),
                "出た野知ってる？".to_owned(),
                "出た能知ってる？".to_owned(),
                "で田の知ってる？".to_owned(),
                "でたの知ってる？".to_owned(),
            ],
            vec![
                "今日はいい天気です".to_owned(),
                "今日は良い天気です".to_owned(),
                "今日這いい天気です".to_owned(),
                "協和いい天気です".to_owned(),
                "今日は良い転機です".to_owned(),
                "今日はいい転機です".to_owned(),
                "京はいい天気です".to_owned(),
                "今日は言いてんきです".to_owned(),
            ],
            vec![
                "会議の資料を明日までに提出してください".to_owned(),
                "会議の史料を明日までに提出してください".to_owned(),
                "会議の飼料を明日までに提出してください".to_owned(),
                "会議の資料を明日迄に提出してください".to_owned(),
                "懐疑の資料を明日までに提出してください".to_owned(),
                "会議の資料を明日に提出してください".to_owned(),
                "会議の資料を明日までに定出してください".to_owned(),
                "会議の資料を明日までにていしゅつしてください".to_owned(),
            ],
        ]
    };

    // Warmup (exercises the same SentenceReranker shared-prefix lm_head path
    // used during live Space conversions).
    for batch in batches.iter().take(4) {
        let refs: Vec<&str> = batch.iter().map(String::as_str).collect();
        let _ = <SohLm as SentenceReranker>::score_candidates(lm, &refs, budget_ms.max(1000));
    }

    let mut samples_ms = Vec::with_capacity(rounds * batches.len());
    let mut timeouts = 0usize;
    for _ in 0..rounds {
        for batch in &batches {
            let refs: Vec<&str> = batch.iter().map(String::as_str).collect();
            let t = Instant::now();
            let res = <SohLm as SentenceReranker>::score_candidates(lm, &refs, budget_ms);
            let elapsed = t.elapsed().as_secs_f64() * 1000.0;
            if res.is_none() {
                timeouts += 1;
            }
            samples_ms.push(elapsed);
        }
    }
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let n = samples_ms.len();
    let p50 = samples_ms[n / 2];
    let p95 = samples_ms[(n * 95) / 100];
    let p99 = samples_ms[((n * 99) / 100).min(n - 1)];
    let mean = samples_ms.iter().sum::<f64>() / (n as f64);
    let max = *samples_ms.last().unwrap_or(&0.0);
    println!(
        "bench_k8: samples={n}, budget_ms={budget_ms}, timeouts={timeouts}, p50={p50:.2}ms, p95={p95:.2}ms, p99={p99:.2}ms, mean={mean:.2}ms, max={max:.2}ms"
    );
    Ok(())
}

struct TimedLm {
    inner: Arc<SohLm>,
    budget_override: u32,
    calls: AtomicUsize,
    timeouts: AtomicUsize,
    latencies_ms: Mutex<Vec<f64>>,
}

impl TimedLm {
    fn new(inner: Arc<SohLm>, budget_override: u32) -> Self {
        Self {
            inner,
            budget_override,
            calls: AtomicUsize::new(0),
            timeouts: AtomicUsize::new(0),
            latencies_ms: Mutex::new(Vec::new()),
        }
    }
}

impl SentenceReranker for TimedLm {
    fn score_candidates(&self, surfaces: &[&str], budget_ms: u32) -> Option<Vec<f32>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let eff_budget = if self.budget_override == 0 {
            budget_ms
        } else {
            self.budget_override
        };
        let t = Instant::now();
        let res = self.inner.score_candidates_relative(surfaces, eff_budget);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if res.is_none() {
            self.timeouts.fetch_add(1, Ordering::Relaxed);
        }
        if let Ok(mut guard) = self.latencies_ms.lock() {
            guard.push(ms);
        }
        res
    }

    fn score_candidates_with_context(
        &self,
        left_context: &str,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let eff_budget = if self.budget_override == 0 {
            budget_ms
        } else {
            self.budget_override
        };
        let t = Instant::now();
        let res = self
            .inner
            .score_candidates_with_context(left_context, surfaces, eff_budget);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if res.is_none() {
            self.timeouts.fetch_add(1, Ordering::Relaxed);
        }
        if let Ok(mut guard) = self.latencies_ms.lock() {
            guard.push(ms);
        }
        res
    }

    fn score_candidates_with_reading(
        &self,
        left_context: Option<&str>,
        reading: &str,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let eff_budget = if self.budget_override == 0 {
            budget_ms
        } else {
            self.budget_override
        };
        let t = Instant::now();
        let res =
            self.inner
                .score_candidates_with_reading(left_context, reading, surfaces, eff_budget);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if res.is_none() {
            self.timeouts.fetch_add(1, Ordering::Relaxed);
        }
        if let Ok(mut guard) = self.latencies_ms.lock() {
            guard.push(ms);
        }
        res
    }

    fn begin_conversion_scope(&self) {
        self.inner.begin_conversion_scope();
    }

    fn end_conversion_scope(&self) {
        self.inner.end_conversion_scope();
    }

    fn conversion_deadline_override_ms(&self) -> Option<u32> {
        self.inner.conversion_deadline_override_ms()
    }

    fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
        SentenceReranker::bos_dummy_prefix_content_chars(self.inner.as_ref(), surface)
    }

    fn label(&self) -> &str {
        self.inner.label()
    }
}

fn convert_sentence(
    engine: &Arc<Engine>,
    lm: Option<&Arc<dyn SentenceReranker>>,
    case: &Case,
) -> String {
    if let Some(keys) = &case.keys {
        let mut s = Session::new(Arc::clone(engine));
        if let Some(model) = lm {
            s.set_lm(Some(Arc::clone(model)));
            s.set_features(SessionFeatures::LM_RERANK);
        }
        for c in keys.chars() {
            let _ = s.handle_key(KeyEvent::plain(Key::Char(c)));
        }
        let r = s.handle_key(KeyEvent::plain(Key::Space));
        r.preedit.to_owned()
    } else {
        let reading = Reading::untyped(&case.reading);
        let segs = engine.convert_with_lm(&reading, 0..reading.len(), lm.map(|m| m.as_ref()));
        segs.iter()
            .map(|s| s.candidates[0].surface.as_str())
            .collect()
    }
}

fn check_reachable(engine: &Engine, case: &Case) -> bool {
    if case.segments.is_empty() {
        return false;
    }
    let reading = Reading::untyped(&case.reading);
    let mut start = 0usize;
    for seg in &case.segments {
        let len = seg.reading.chars().count();
        let end = start + len;
        if end > reading.len() {
            return false;
        }
        let converted = engine.convert_as_one(&reading, start..end);
        let hit = converted
            .candidates
            .iter()
            .any(|c| seg.accept.iter().any(|acc| acc == &c.surface));
        if !hit {
            return false;
        }
        start = end;
    }
    start == reading.len()
}

fn eval_tier(
    engine: &Arc<Engine>,
    lm: &Arc<SohLm>,
    tier_name: &str,
    cases: &[Case],
    budget_ms: u32,
    allow_details: bool,
) {
    assert!(
        !(tier_name == "measured" && allow_details),
        "anti-leak invariant: details forbidden for measured"
    );
    // Warmup page cache & thread-local scratch buffers once before timing.
    let _ = <SohLm as SentenceReranker>::score_candidates(
        lm.as_ref(),
        &["今日は良い天気です", "今日はいい天気です"],
        1000,
    );
    let timed = Arc::new(TimedLm::new(Arc::clone(lm), budget_ms));
    let lm_dyn: Arc<dyn SentenceReranker> = timed.clone();
    let mut base_pass = 0usize;
    let mut lm_pass = 0usize;
    let mut improved = 0usize;
    let mut worsened = 0usize;
    let mut conv_times_ms = Vec::with_capacity(cases.len());

    for case in cases {
        let base_ok = if case.require == "reachable" {
            check_reachable(engine, case)
        } else {
            let base_out = convert_sentence(engine, None, case);
            case.accept.iter().any(|a| a == &base_out)
        };

        let t = Instant::now();
        let lm_out = convert_sentence(engine, Some(&lm_dyn), case);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        conv_times_ms.push(ms);

        let lm_ok = if case.require == "reachable" {
            check_reachable(engine, case)
        } else {
            case.accept.iter().any(|a| a == &lm_out)
        };

        if base_ok {
            base_pass += 1;
        }
        if lm_ok {
            lm_pass += 1;
        }
        if lm_ok && !base_ok {
            improved += 1;
        } else if base_ok && !lm_ok {
            worsened += 1;
        }

        if allow_details {
            let base_out = convert_sentence(engine, None, case);
            let highlight = matches!(
                case.reading.as_str(),
                "こうかてた"
                    | "でたのしってる？"
                    | "こうかでた"
                    | "こうかあった"
                    | "はやくいかなきゃ"
            );
            if highlight || !lm_ok || base_out != lm_out {
                println!(
                    "  [{}] {} ({}) base={} lm={} ok={} ({:.2}ms)",
                    case.id,
                    case.reading,
                    if lm_ok { "PASS" } else { "FAIL" },
                    base_out,
                    lm_out,
                    lm_ok,
                    ms
                );
            }
        }
    }

    conv_times_ms.sort_by(|a, b| a.total_cmp(b));
    let n = conv_times_ms.len().max(1);
    let cp50 = conv_times_ms.get(n / 2).copied().unwrap_or(0.0);
    let cp95 = conv_times_ms.get((n * 95) / 100).copied().unwrap_or(0.0);
    let cp99 = conv_times_ms
        .get(((n * 99) / 100).min(n - 1))
        .copied()
        .unwrap_or(0.0);

    let mut lm_times = timed.latencies_ms.lock().unwrap().clone();
    lm_times.sort_by(|a, b| a.total_cmp(b));
    let ln = lm_times.len().max(1);
    let lp50 = lm_times.get(ln / 2).copied().unwrap_or(0.0);
    let lp95 = lm_times.get((ln * 95) / 100).copied().unwrap_or(0.0);
    let lp99 = lm_times
        .get(((ln * 99) / 100).min(ln - 1))
        .copied()
        .unwrap_or(0.0);
    let calls = timed.calls.load(Ordering::Relaxed);
    let timeouts = timed.timeouts.load(Ordering::Relaxed);

    let delta = lm_pass as isize - base_pass as isize;
    println!(
        "tier={tier_name}: total={}, base={base_pass}/{}, lm={lm_pass}/{} (delta={delta:+}, +{improved}/-{worsened}), lm_calls={calls}, lm_timeouts={timeouts}, lm_p50={lp50:.2}ms, lm_p95={lp95:.2}ms, lm_p99={lp99:.2}ms, conv_p50={cp50:.2}ms, conv_p95={cp95:.2}ms, conv_p99={cp99:.2}ms",
        cases.len(),
        cases.len(),
        cases.len()
    );
}

fn run_eval(
    lm: &Arc<SohLm>,
    dict_path: &Path,
    dev_path: Option<&Path>,
    cases_dir: Option<&Path>,
    budget_ms: u32,
) -> Result<(), String> {
    let t0 = Instant::now();
    let (dict, dict_mapped) = soh_lm::open_dictionary_readonly(dict_path)
        .ok_or_else(|| format!("open dict {} failed", dict_path.display()))?;
    println!(
        "dict: {} (load {:.2}ms, dict_mmap={dict_mapped}, lm_mmap={})",
        dict.label(),
        t0.elapsed().as_secs_f64() * 1000.0,
        lm.is_memory_mapped()
    );
    let engine = Arc::new(Engine::with_dictionary(dict));

    if let Some(dp) = dev_path {
        let dev_cases = load_cases(dp)?;
        eval_tier(&engine, lm, "dev", &dev_cases, budget_ms, true);
    }

    if let Some(cd) = cases_dir {
        let all = load_cases(cd)?;
        let required: Vec<Case> = all
            .iter()
            .filter(|c| c.tier == "required")
            .cloned()
            .collect();
        let measured: Vec<Case> = all
            .iter()
            .filter(|c| c.tier == "measured")
            .cloned()
            .collect();
        eval_tier(&engine, lm, "required", &required, budget_ms, false);
        eval_tier(&engine, lm, "measured", &measured, budget_ms, false);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Minimal dependency-free JSON parser for case files
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct CaseSegment {
    reading: String,
    accept: Vec<String>,
}

#[derive(Clone)]
struct Case {
    id: String,
    tier: String,
    require: String,
    keys: Option<String>,
    reading: String,
    accept: Vec<String>,
    segments: Vec<CaseSegment>,
}

fn load_cases(path: &Path) -> Result<Vec<Case>, String> {
    let mut files = Vec::new();
    if path.is_dir() {
        for entry in fs::read_dir(path).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|e| e == "json") {
                files.push(p);
            }
        }
        files.sort();
    } else {
        files.push(path.to_path_buf());
    }
    let mut out = Vec::new();
    for file in files {
        let text = fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let doc = Json::parse(&text).map_err(|e| format!("{}: {e}", file.display()))?;
        let list = doc
            .get("cases")
            .and_then(Json::as_arr)
            .ok_or_else(|| format!("{}: missing cases", file.display()))?;
        for c in list {
            let id = c.get("id").and_then(Json::as_str).unwrap_or("").to_owned();
            let tier = c
                .get("tier")
                .and_then(Json::as_str)
                .unwrap_or("dev")
                .to_owned();
            let require = c
                .get("require")
                .and_then(Json::as_str)
                .unwrap_or("top1")
                .to_owned();
            let keys = c.get("keys").and_then(Json::as_str).map(str::to_owned);
            let reading = c
                .get("reading")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("{}: missing reading", file.display()))?
                .to_owned();
            let accept = c
                .get("accept")
                .and_then(Json::as_arr)
                .map(|a| {
                    a.iter()
                        .filter_map(Json::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let segments = c
                .get("segments")
                .and_then(Json::as_arr)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|seg| {
                            let r = seg.get("reading").and_then(Json::as_str)?.to_owned();
                            let acc = seg
                                .get("accept")
                                .and_then(Json::as_arr)?
                                .iter()
                                .filter_map(Json::as_str)
                                .map(str::to_owned)
                                .collect();
                            Some(CaseSegment {
                                reading: r,
                                accept: acc,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            out.push(Case {
                id,
                tier,
                require,
                keys,
                reading,
                accept,
                segments,
            });
        }
    }
    Ok(out)
}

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
        let mut p = JsonParser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_val()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err("trailing characters in JSON".to_owned());
        }
        Ok(val)
    }

    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(map) => map.get(key),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(Json::Str),
            Some(b't') => self.expect_lit(b"true", Json::Bool),
            Some(b'f') => self.expect_lit(b"false", Json::Bool),
            Some(b'n') => self.expect_lit(b"null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            _ => Err(format!("unexpected token at byte {}", self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: Json) -> Result<Json, String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at byte {}", self.pos))
        }
    }

    fn parse_num(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        let _: f64 = s.parse().map_err(|_| format!("bad number {s:?}"))?;
        Ok(Json::Num)
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "truncated \\u escape".to_owned())?;
        let s = core::str::from_utf8(slice).map_err(|e| e.to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("bad \\u escape {s:?}"))
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("expected '\"'".to_owned());
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "unterminated escape".to_owned())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("unpaired high surrogate".to_owned());
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err("invalid low surrogate".to_owned());
                            }
                            let cp = 0x10000
                                + ((u32::from(u1) - 0xD800) << 10)
                                + (u32::from(u2) - 0xDC00);
                            out.push(char::from_u32(cp).ok_or("bad surrogate")?);
                        } else {
                            out.push(char::from_u32(u32::from(u1)).ok_or("bad unicode")?);
                        }
                    }
                    _ => return Err(format!("unknown escape \\{}", esc as char)),
                }
            } else {
                let tail =
                    core::str::from_utf8(&self.bytes[self.pos..]).map_err(|e| e.to_string())?;
                let ch = tail.chars().next().ok_or("eof in string")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated string".to_owned())
    }

    fn parse_arr(&mut self) -> Result<Json, String> {
        self.pos += 1; // '['
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Arr(out));
        }
        loop {
            out.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Arr(out));
                }
                _ => return Err("expected ',' or ']'".to_owned()),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<Json, String> {
        self.pos += 1; // '{'
        let mut out = HashMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Obj(out));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected ':'".to_owned());
            }
            self.pos += 1;
            let val = self.parse_val()?;
            out.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Obj(out));
                }
                _ => return Err("expected ',' or '}'".to_owned()),
            }
        }
    }
}

fn report_process_footprint() {
    #[cfg(target_os = "macos")]
    {
        const TASK_VM_INFO: u32 = 22;
        const PHYS_FOOTPRINT_BYTE_OFFSET: usize = 144;
        unsafe extern "C" {
            fn mach_task_self() -> u32;
            fn task_info(
                target_task: u32,
                flavor: u32,
                task_info_out: *mut i32,
                task_info_out_cnt: *mut u32,
            ) -> i32;
        }
        #[repr(align(8))]
        struct AlignedVmBuf([u8; 512]);
        let mut buf = AlignedVmBuf([0u8; 512]);
        let mut count: u32 = 93;
        let kr = unsafe {
            task_info(
                mach_task_self(),
                TASK_VM_INFO,
                buf.0.as_mut_ptr().cast::<i32>(),
                &mut count,
            )
        };
        if kr == 0 && (count as usize) * 4 >= PHYS_FOOTPRINT_BYTE_OFFSET + 8 {
            let mut raw = [0u8; 8];
            raw.copy_from_slice(&buf.0[PHYS_FOOTPRINT_BYTE_OFFSET..PHYS_FOOTPRINT_BYTE_OFFSET + 8]);
            let bytes = u64::from_le_bytes(raw);
            println!(
                "phys_footprint_bytes: {bytes} ({:.2} MiB)",
                (bytes as f64) / (1024.0 * 1024.0)
            );
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(rollup) = fs::read_to_string("/proc/self/smaps_rollup") {
            for line in rollup.lines() {
                if line.starts_with("Rss:")
                    || line.starts_with("Pss:")
                    || line.starts_with("Private_Dirty:")
                    || line.starts_with("Private_Clean:")
                    || line.starts_with("Shared_Clean:")
                {
                    println!("smaps_rollup: {}", line.trim());
                }
            }
        }
    }
}
