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
