# Soh Roadmap & Vision

> **Japanese input that reads intent — local-first Japanese IME in Rust with a 39 MB on-device LM for macOS & Linux.**

We build strictly in **priority order of highest user value and engineering leverage**, shipping each verified milestone before expanding scope. Items marked **Planned** are architectural goals, not yet implemented or benchmarked.

---

## Why now? — Input purity in the AI era

People often ask: *"Why build a new Japanese IME when modern LLMs tolerate typos and many developers dictate prompts by voice?"*

Our design thesis is the exact opposite: **the AI era makes clean, fast, strictly local Japanese input more important, not less.**

1. **Conversion noise compounds across daily AI workflows**:
   - Writing or dictating hundreds of Japanese instructions per day to coding agents, search tools, and LLMs turns homophone mistakes (`仕様` vs `使用`, `検証` vs `現象`, domain terms, and project names) into silent friction: fragmented tokenization, extra reasoning tokens spent disambiguating garbled text, and subtle intent drift.
2. **Your prompts are your source code and confidential thinking**:
   - Cloud-based IME rewriting or cloud LLM voice post-processing sends sensitive work directly off-device. A local-first architecture (`0 B` network calls) removes that tradeoff completely.
3. **Human cognitive flow still matters**:
   - Pausing mid-thought to fix a misconverted homophone — or tolerating garbled text — breaks focus every single time.

Soh addresses this by keeping **candidate generation, contextual ranking, and pollution-free personal learning** inside one fast, decoupled Rust core (`soh-core` + `soh-lm`) that starts with keyboard input today and naturally extends to local voice input tomorrow.

---

## Priority Roadmap (Highest Value First)

| Priority | Milestone | Scope | Status |
| --- | --- | --- | --- |
| **P0** | **v0.1.0 — Local Japanese IME (macOS & Linux)** | Single memory-safe Rust core (`#![forbid(unsafe_code)]`), compiled Japanese lattice + morphosyntactic filtering, 39.2 MB Q8_0 prefix-tree local LM, pair-separated personal learning, native macOS IMKit (`.pkg`) & Ubuntu 26.04 IBus (`.deb`) hosts, Apache-2.0 OSS release, and `soh.elsoul.nl`. | **Active (Core hardened: heteronym prior, LM sanity veto, Direct left-context, Linux OpenBLAS thread cap)** |
| **P1** | **v0.2 — `Soh-LM v1` (Distilled 39 MB Ranker)** | Two-teacher Apache-2.0 8B (`llm-jp-4-8b-base` + `Qwen3-Swallow-8B-CPT-v0.2`) `centered_logprob` distillation + lattice-aligned KD & soft teacher-gated ranking into the exact same **39.2 MB / 10 ms `.sohlm` v1** binary (`AJIMEE` `73.0% / 146/200`, `MinCER 0.0339` [`-50.0%` vs Mozc, `p = 0.0391`], `Δp50 = +0.025 ms`, `0` blind-holdout regressions). | **Shipping as default LM (`soh-lm-v1` on GitHub Releases; optional `v1.1` 160k–200k scale-up)** |
| **P2** | **v0.3 — `Soh Voice` & Embedded App SDK** | Local ASR second-pass **N-best contextual rescoring** sharing ephemeral vocabulary and personal learning across keyboard and voice. Exposes `libsoh_ffi` (C ABI) as an embeddable in-process SDK for desktop and mobile apps. | **Planned** |
| **P3** | **v0.4+ — Standalone `Soh for iOS` Keyboard** | Native iOS Keyboard Extension (`UIInputViewController`) with **Q4_0 (~20 MB)** quantization and **`mmap` memory optimization** tailored to iOS's strict Keyboard Extension memory ceiling. | **Planned (Later)** |

---

## Why Voice Input fits Soh's architecture naturally

Modern local speech recognition (Whisper, SenseVoice, Zipformer, etc.) often hears Japanese phonemes accurately, yet fails on the exact same three problems as statistical keyboard IMEs:
- **Homophones** that depend on the preceding paragraph (`≤48 chars`)
- **Ephemeral project vocabulary / proper nouns**
- **Personal domain terms** that should be learned without corrupting unrelated sentences

Instead of sending audio or transcripts to a slow cloud LLM (which adds seconds of latency and can hallucinate rewrites), `Soh Voice` is planned to pass local ASR N-best hypotheses straight into Soh's **15 ms, zero-network prefix-tree reranker** — giving keyboard and voice users one shared, private, on-device Japanese brain.
