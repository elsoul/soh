# Soh

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/soh-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/soh-hero-light.png">
  <img alt="Soh — Japanese input that reads intent. Available for macOS and Linux." src="assets/brand/soh-hero-light.png" width="100%">
</picture>

> **Language:** **English** | **[日本語 (Japanese)](README.ja.md)**  
> **Website:** https://soh.elsoul.nl &nbsp;·&nbsp; **Roadmap:** [ROADMAP.md](ROADMAP.md) &nbsp;·&nbsp; **License:** [Apache-2.0](LICENSE) ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md))

**Japanese input that reads intent — local-first Japanese IME in Rust with a 39 MB on-device LM for macOS & Linux.**  
Fast, zero-network, open-source Japanese input method for **macOS (Apple Silicon / InputMethodKit)** and **Linux (Ubuntu 26.04 / IBus)** — powered by a single memory-safe Rust core (`#![forbid(unsafe_code)]`), a 39.2 MB Q8_0 local language model, and controllable, pollution-free personal learning.

---

## Why Soh

1. **Reading-exact Rust lattice (zero reading hallucinations)**: Extracts top-8 reading-exact candidate paths in `~0.3 ms` from a compiled Japanese dictionary lattice plus lightweight morphosyntactic filtering and a zero-allocation Bayesian same-POS heteronym reading prior.
2. **39.2 MB on-device contextual language model (`Soh-LM v1`)**: Scores candidate paths together as a single causal prefix tree conditioned on up to 48 preceding paragraph characters (preserved across inline `Hiragana ↔ Direct` mode switches) — running 100% locally in **15–19 ms** on Apple Silicon (and ~19–25 ms on modern x86_64 Linux) with zero network calls.
3. **Pollution-free, controllable personal learning**: Learns only from explicit candidate choices, isolates context-dependent pairs from standalone words, guards multi-segment conversions with an LM sanity veto so one unusual pick never corrupts unrelated sentences, and provides menu controls for **ON/OFF, 1-step undo, and full reset**.

---

## Privacy & Security Guarantees

- **Zero network calls, zero telemetry, zero text logs**: Verified on every build by static binary and symbol checks (`macos/scripts/check.sh`, `linux/scripts/check.sh`).
- **No Accessibility or screen-capture permission required**: Reads only standard IME text-input APIs.
- **Secure-field isolation**: Password and secure input fields automatically disable context reading, adaptation, LM reranking, and personal learning.
- **Local-only personal learning**: Stored strictly on-device (`0700` directory / `0600` file) with instant undo and full wipe controls.

---

## Install & Build

Prebuilt installers (`.pkg` for macOS Apple Silicon, `.deb` for Ubuntu Linux) are distributed via [GitHub Releases](https://github.com/elsoul/soh/releases) and https://soh.elsoul.nl/download.

### macOS (Apple Silicon, macOS 12+)

**Build and install for the current user** (`./scripts/build-lm.sh --fetch` downloads the SHA-256 verified **39.2 MB `Soh-LM v1`** prebuilt model by default; pass `--from-fp32` to recompile from FP32 `safetensors` with Python 3, or `--baseline-rinna` to reproduce `v0.1.0`):

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./macos/scripts/build.sh --release
./macos/scripts/check.sh && ./macos/scripts/test-host.sh
./macos/scripts/install.sh
```

Then enable **Soh** (and **Soh 英数**) in **System Settings → Keyboard → Text Input → Input Sources → Edit… → + → Japanese**.

**Build a distributable `.pkg` installer (`target/packages/Soh-0.1.0-arm64.pkg`):**

```bash
./macos/scripts/package-pkg.sh
```

### Linux (Ubuntu 26.04 / IBus)

Install build dependencies (`sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev libopenblas-dev`), then build and install:

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./linux/scripts/build.sh --cblas     # omit --cblas for zero-dependency AVX2+FMA
./linux/scripts/check.sh && ./linux/scripts/test-host.sh
sudo ./linux/scripts/install.sh
ibus write-cache && ibus restart
```

Then add **Japanese → Soh** in **Ubuntu Settings → Keyboard → Input Sources**. See [linux/README.md](linux/README.md) and [docs/architecture/linux-ibus.md](docs/architecture/linux-ibus.md).

**Build an Ubuntu `.deb` package (`target/packages/soh-ibus_0.1.0_<arch>.deb`):**

```bash
./linux/scripts/package-deb.sh
```

---

## Benchmarks (Reproducible)

All numbers below are measured with personal learning disabled (zero-learning baseline).

### External Public Benchmark: [`AJIMEE-Bench`](https://github.com/azooKey/AJIMEE-Bench) (`JWTD_v2/v1`, 200 cases)

| System | Overall Acc@1 (200) | Without Context (100) | With Left Context (100) | MinCER (Micro) | Core Latency (p50 / p95) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mozc (OSS CLI, `NO_HISTORY`) | 52.0% (104/200) | 59.0% | 45.0% | `0.0678` (`0.0569`) | — |
| Soh (Lattice + Static only) | 52.5% (105/200) | 55.0% | 50.0% | `0.0647` (`0.0541`) | `0.40 / 1.14 ms` |
| Soh `v0.1.0` (+ 39.2 MB `rinna` LM) | 64.5% (129/200) | 72.0% | 57.0% | `0.0486` (`0.0391`) | `10.47 / 22.69 ms` |
| Soh `v0.1.0` (+ Left Context, Full) | 71.0% (142/200) | 72.0% | 70.0% | `0.0364` (`0.0339`) | `10.62 / 22.45 ms` |
| Soh `v0.2` (+ 39.2 MB `Soh-LM v1`) | 67.0% (134/200) | **74.0%** | 60.0% | `0.0456` (`0.0370`) | `10.91 / 23.14 ms` |
| **Soh `v0.2` (+ `Soh-LM v1` + Left Context, Full)** | **73.0% (146/200)** | **74.0%** | **72.0%** | **`0.0339` (`0.0315`)** | **`11.45 / 25.56 ms`** |

*Measured on Apple M2 Max (`VECLIB_MAXIMUM_THREADS=1`, 0 timeouts at 60 ms budget; official `AJIMEE-Bench` `Acc@1` / `MinCER`). `Soh-LM v1` keeps the exact same 39.2 MB Q8_0 `.sohlm` v1 format and latency (`Δp50 = +0.025 ms` interleaved A/B/A/B), distilled from two Apache-2.0 8B teachers (`llm-jp-4-8b-base` + `Qwen3-Swallow-8B-CPT-v0.2`) over 100% permissive non-Wikipedia/non-CC-BY-SA corpora with zero eval overlap. Versus `v0.1.0`, `Soh-LM v1` achieves statistically significant per-item `MinCER` reductions on both standalone `B3` (`8/1`, exact sign `p = 0.0391`) and full `B2+B3-Ctx` (`8/1`, `p = 0.0391`, cutting MinCER by **50.0%** vs Mozc OSS: `0.0678 → 0.0339`), with Exact Match gains of `+5` (`+6/-1`, `p = 0.125`) and `+4` (`+5/-1`, `p = 0.219`) and zero regressions across all 5 blind holdout suites. Note that `Soh-LM v1` is initialized from `rinna/japanese-gpt2-xsmall` (whose pretraining included Japanese Wikipedia), so we report both the distillation delta on fixed weights and non-Wikipedia blind holdout parity. `./scripts/build-lm.sh --fetch` downloads **`Soh-LM v1`** by default (pass `--from-fp32` to recompile from FP32 weights, or `--baseline-rinna` to reproduce `v0.1.0`).*

Reproduce locally:

```bash
git clone https://github.com/azooKey/AJIMEE-Bench downloads/ajimee-bench
git -C downloads/ajimee-bench checkout 401666cd
VECLIB_MAXIMUM_THREADS=1 cargo run --release -p soh-lm --example eval_ajimee -- \
  --dict target/dict/system.sohdict \
  --lm target/lm/system.sohlm \
  --items downloads/ajimee-bench/JWTD_v2/v1/evaluation_items.json
```

### Real-Mac End-to-End Evaluation (786 cases, Apple M2 Max, `v0.1.0` baseline)

- **Overall Top-1 accuracy (0-learning):** **97.8% (769/786)** across general Japanese, colloquial segmentation, work-context, and adversarial-context suites (all 5 blind holdout suites independently verified at exact parity with `Soh-LM v1` at `Space p99 <= 19.9 ms`).
- **Active end-to-end latency:** **15.4–18.8 ms** p50 on Apple M2 Max (`19.1–25.1 ms` p50 on AMD Ryzen 9 5950X / Ubuntu 26.04 Linux).
- **Network traffic:** **0 bytes**.

---

## Roadmap

We build in strict priority order of user value — starting with the local macOS & Linux IME (`v0.1.0`), followed by our 2-teacher distilled 39.2 MB **`Soh-LM v1`** ranker (`v0.2`, independently verified `SHIP_V1`), local voice N-best rescoring & embedded SDK (`v0.3`), and iOS keyboard support (`v0.4+`).

See **[ROADMAP.md](ROADMAP.md)** for full details.

---

## License

Soh source code is licensed under the **[Apache License 2.0](LICENSE)** (see [NOTICE](NOTICE)).  
System dictionary data (Mozc OSS, BSD-3-Clause), local LM weights (`rinna/japanese-gpt2-xsmall` MIT base; `Soh-LM v1` Apache-2.0 fine-tuned weights distilled from Apache-2.0 teachers over permissive corpora), and optional Linux OpenBLAS (BSD-3-Clause) retain their own licenses and verbatim notices — see **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.
