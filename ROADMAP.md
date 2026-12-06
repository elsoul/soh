# Soh Roadmap & Vision

> **Japanese input that reads intent — local-first Japanese IME in Rust with an on-device contextual LM for macOS, Linux & Windows.**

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
| **P0** | **v0.1.0 — Local Japanese IME (`Soh-LM v1`, macOS & Linux)** | Single memory-safe Rust core (`#![forbid(unsafe_code)]`), compiled Japanese lattice + morphosyntactic filtering, 2-teacher distilled 39.2 MB Q8\_0 **`Soh-LM v1`** (`AJIMEE` `73.0%`, `MinCER 0.0339` [`-50.0%` vs Mozc, `p = 0.0391`]), pair-separated personal learning, macOS `.pkg` (unsigned OSS preview) & Ubuntu 26.04 IBus `.deb`, `soh.elsoul.nl`. | **Shipped (`v0.1.0` + `soh-lm-v1` on GitHub Releases)** |
| **P1** | **v0.2.0 / v0.2.1 / v0.2.2 — `Soh-LM v2` (102.4 MB, 100% Apache-2.0 Llama), Apple-Notarized `.dmg`, SIMD Hardening, Zero-Latency Decoder & Stray-Consonant Recovery** | `.sohlm` v2 Llama runtime (RoPE+SwiGLU+GQA+RMSNorm), 49,152 Japanese frequency-pruned `llm-jp-3-150m` (`100.7M`, `102.4 MB Q8_0`, 100% Apache-2.0), HCI-grounded 80 ms core budget, cross-POS heteronym & context-free LM bias veto guards, Apple Developer ID signed & notarized `.dmg` / `.pkg`, Apple M2 Max L2-tiled AMX (`19.9–20.9 ms` p50), Linux zero-dep L1-tiled `3×4` AVX2+FMA Q8 `.deb` (`25.0 ms` p50 idle / `35.0 ms` under heavy load), `v0.2.1` zero-latency decoder upgrades (OOV loanword katakana nodes, first-order `Top-8` single-segment recombination, `LM_RERANK_ALPHA = 280` — `AJIMEE` **`77.5%` [155/200, `MinCER 0.0297`, `-56.2%` vs Mozc]**, unseen `measured` **`98.5%` [601/610]**, blind `work-context` **`95.0%` [38/40, `p = 0.0313`]** & `100%` adversarial non-pollution), plus `v0.2.2` **counterfactual-slot noisy-channel stray romaji consonant recovery** (`38/40 = 95.0%` typo rescue, `42/42 = 100.0%` protection / `0` false deletions on intentional 1-letter Latin tokens, candidate-#2 raw restoration, single-pass `K ≤ 8` `27.7 ms` p50, `+0.00 ms` on normal Japanese). | **Shipped (`v0.2.2` + `soh-lm-v2` on GitHub Releases)** |
| **P2** | **v0.3.0–v0.3.6 — Unpunctuated Clause-Final Disambiguation, OOV/Compound Personal Learning, Full-Stack 3-OS Host & Core Hardening, Modern Developer/AI Lexicon, Context-Aware Unigram LM Veto, Engine/GEMM Modularization, Multi-Threaded Linux/Windows `Soh-LM` & Native Windows 10/11 (x64) TSF IME** | Dictionary-grounded unpunctuated clause-final virtual-period disambiguation (`しよう` vs `使用`, improving `AJIMEE-Bench` `MinCER` to `0.0293` / `Micro 0.0268`), `v0.3.1` dynamic lattice injection + bunsetsu-head suffix matching + atomic bound-morpheme compound fusion for out-of-dictionary personal learning plus a clean Apache-2.0 modern business & engineering supplementary lexicon (`data/dictionary/supplement.tsv`), `v0.3.2` passive B2 single-word split guard (`この非効率`), adnominal-to-prefix connection normalization (`この非効率的`/`その非効率`/`この未対応`), `編`/`変+なる・なっ` calibration (`ログイン変になってる`), and zero-dep bounded multi-threaded AVX2+FMA `Soh-LM` execution (`13.65 ms` p50 idle / `23.46 ms` p50 & `0/100` timeouts under 16-thread CPU saturation on Ryzen 9 5950X), `v0.3.3` full-stack 3-OS secure-field & focus lifecycle hardening (Linux IBus `IBUS_INPUT_PURPOSE`/`HINT` constant fixes with `_Static_assert`s + `focus_out`/`disable` reset + surrounding-text isolation, Windows TSF `TS_SS_NOHIDDENTEXT` removal + `GUID_PROP_INPUTSCOPE` + unlatched `entry->secure` + same-user pipe SID checks + popup owner tracking, macOS resize interactive QoS + cross-focus/reconversion context cleanup), M4 inflected-bunsetsu/single-char safety guards, bounded passive B2 LM-override budget + bounded conversion-level LM deadline, fullwidth `？`/`！` POS mirroring, `になっ`/`担っ` & `平気`/`兵器` calibrations, `週次` + modern lexicon & `フリート`/`フリー` collocations, and stem-level `check.py` enforcement, `v0.3.4` modern programming language, framework, cloud/DB, AI/LLM, and protocol supplementary lexicon (+107 Apache-2.0 entries to 159 total, calibrated to protect normal Japanese homophones while keeping developer terms selectable) plus `起動`/`修正` software/AI collocations & `軌道↔修正` rebalancing (`起動プロンプト` / `起動設定` without regressing `軌道修正` / `軌道変更`), `v0.3.5` context-aware `M3`/`M4` unigram LM sanity veto (`LM_UNIGRAM_OVERRIDE_VETO_NATS = 5.5` nats across multi-segment and unfinished-clause left-context continuations, clause-stripped cross-sentence induction-head re-checking with `-2.0` nat suspect guard, preserving standalone unigrams, explicit `M4` pairs, and OOV/ephemeral entries, plus modern developer document cues for `読む` — maintaining blind `adversarial-context` at `28/30 = 93.3%`, `0%` pollution `30/30`, Micro CER `0.0068`), and `v0.3.6` `soh-core` (`engine/{mod,lm_rerank,veto,stray}`) & `soh-lm` (`gemm/{mod,avx2}`) modularization, interpersonal/directional `向こう` vs `無効` collocation disambiguation (`21,456` pairs, `0` warnings), Linux IBus `.deb` `/usr/share/soh` priority + multi-path `.sohdict`/`.sohlm` fallback (`273/273` host harness checks), boundary invariant unification (English sentence-ending periods, intra-clause repetition stripping, Stage 7 virtual-period + heteronym reading priors, `Shift+←/→` resize neighbor collocations + LM prefix forwarding + detached kana-digit demotion, and stray-consonant M4 OOV + Stage 7 LM veto recovery), and hardened Linux/Windows static zero-network audits — plus native Windows 10/11 x64 Text Services Framework COM DLL (`soh_tsf.dll`) + per-user background engine & Per-Monitor-DPI-v2 candidate popup (`soh-server.exe`) with AppContainer-compatible overlapped Named Pipe IPC, static CRT (zero VC++ Redistributable), static PE zero-network import verification, official Soh multi-size `.ico`, and bilingual Inno Setup 6 one-click installer (`Soh-0.3.6-x64-setup.exe`). | **Shipped (`v0.3.6` macOS `.dmg`/`.pkg` + Ubuntu `.deb`; signed Windows `.exe` attaching upon Azure Artifact Signing approval)** |
| **P3** | **v0.4 — `Soh Voice` & Embedded App SDK** | Local ASR second-pass **N-best contextual rescoring** sharing ephemeral vocabulary and personal learning across keyboard and voice. Exposes `libsoh_ffi` (C ABI) as an embeddable in-process SDK for desktop and mobile apps. | **Planned** |
| **P4** | **v0.5+ — Standalone `Soh for iOS` Keyboard** | Native iOS Keyboard Extension (`UIInputViewController`) with **Q4_0 (~20 MB)** quantization and **`mmap` memory optimization** tailored to iOS's strict Keyboard Extension memory ceiling. | **Planned (Later)** |

---

## Why Voice Input fits Soh's architecture naturally

Modern local speech recognition (Whisper, SenseVoice, Zipformer, etc.) often hears Japanese phonemes accurately, yet fails on the exact same three problems as statistical keyboard IMEs:
- **Homophones** that depend on the preceding paragraph (`≤48 chars`)
- **Ephemeral project vocabulary / proper nouns**
- **Personal domain terms** that should be learned without corrupting unrelated sentences

Instead of sending audio or transcripts to a slow cloud LLM (which adds seconds of latency and can hallucinate rewrites), `Soh Voice` is planned to pass local ASR N-best hypotheses straight into Soh's **15 ms, zero-network prefix-tree reranker** — giving keyboard and voice users one shared, private, on-device Japanese brain.
