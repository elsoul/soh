# Soh

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/soh-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/soh-hero-light.png">
  <img alt="Soh — Japanese input that reads intent. Available for macOS, Linux, and Windows." src="assets/brand/soh-hero-light.png" width="100%">
</picture>

> **Language:** **English** | **[日本語 (Japanese)](README.ja.md)**  
> **Website:** https://soh.elsoul.nl &nbsp;·&nbsp; **Roadmap:** [ROADMAP.md](ROADMAP.md) &nbsp;·&nbsp; **License:** [Apache-2.0](LICENSE) ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md))

**Japanese input that reads intent — local-first Japanese IME in Rust with an on-device contextual LM for macOS, Linux & Windows.**  
Fast, zero-network, open-source Japanese input method for **macOS (Apple Silicon / InputMethodKit)**, **Linux (Ubuntu 26.04 / IBus)**, and **Windows 10/11 (x64 / TSF)** — powered by a single memory-safe Rust core (`#![forbid(unsafe_code)]`), a local Q8\_0 causal language model (**102.4 MB 100% Apache-2.0 `Soh-LM v2`** default, plus compact **39.2 MB `Soh-LM v1`** via `--v1`), and controllable, pollution-free personal learning.

---

## Why Soh

1. **Sub-millisecond typing + HCI-grounded conversion speed**: Character typing (`romaji → hiragana`) never invokes the LM (`< 1 ms` end-to-end). Discrete `Space` conversion runs inside an ergonomics-grounded **80 ms core budget** (below the 100 ms key-to-glass instantaneous perception limit in Miller 1968 / Card et al. 1983 / Nielsen 1993 / Deber et al. 2015), completing in **~11–21 ms** on Apple Silicon and **~13.7 ms** p50 idle (**~23.5 ms** p50 / `35.1 ms` max even under 16-thread CPU saturation, `0` timeouts) on zero-dependency multi-threaded x86\_64 AVX2+FMA Linux (`v0.3.2`) with immediate `< 1 ms` lattice fallback if exceeded.
2. **Reading-exact Rust lattice, zero-latency `Top-8` recombination, stray-consonant recovery & clause-final disambiguation (`v0.3.0`)**: Extracts top-8 reading-exact candidate paths in `~0.3 ms` from a compiled Japanese dictionary lattice (including OOV loanword katakana nodes), lightweight morphosyntactic filtering, Bayesian same-POS / cross-POS heteronym safeguards, and zero-overhead first-order `Top-8` single-segment recombination (without banning valid words). Accidental isolated stray romaji consonants ejected mid-typing (e.g., `tatoebaskonoyouni` → `たとえばsこのように` → **`例えばこのように`**, `kakuninshikmashita` → **`確認しました`**) are safely recovered in a single `K ≤ 8` `Soh-LM v2` pass via a **counterfactual Latin-slot LM gate** (`+0.00 ms` on normal Japanese, **38/40 = 95.0%** typo rescue, **42/42 = 100.0%** protection / 0 false deletions on intentional 1-letter Latin tokens like `p値`, `c言語`, `t検定`, `x軸`, `このlサイズ`, `変数j`, with the raw stray-preserving surface always kept at candidate #2 and `no_loss` Escape intact). In `v0.3.0`, dictionary-grounded **unpunctuated clause-final virtual-period disambiguation** eliminates the classic unpunctuated `しよう → 使用` misconversion (`Skeetと同じに使用` → **`Skeetと同じにしよう`**, `それに使用` → **`それにしよう`**, `テストを使用` → **`テストをしよう`**) in a single `K ≤ 8` pass without banning `使用`/`仕様` or regressing any benchmark.
3. **Context-aware on-device LM (`Soh-LM v1` / `v2`) + `Soh 英数` dual benefit**: Scores candidate paths together as a single causal prefix tree conditioned on up to 48 preceding paragraph characters — **including English/code text typed via `Soh 英数` (Direct mode)**, so switching between `Soh` and `Soh 英数` (instead of macOS ABC) both preserves mixed Japanese/English context (e.g., `main に追いついて`) and guarantees 100% provenance exclusion for intentional Latin tokens, with zero network calls.
4. **Pollution-free, controllable personal learning with OOV/compound lattice injection (`v0.3.1`)**: Learns only from explicit candidate choices, isolates context-dependent pairs from standalone words, dynamically injects learned out-of-dictionary / compound words into the conversion lattice with bunsetsu-head suffix matching and atomic bound-morpheme compound fusion (`v0.3.1`, plus a self-authored Apache-2.0 modern business & engineering supplementary lexicon), guards multi-segment conversions with an LM sanity veto so one unusual pick never corrupts unrelated sentences, and provides menu controls for **ON/OFF, 1-step undo, and full reset**.

---

## Privacy & Security Guarantees

- **Zero network calls, zero telemetry, zero text logs**: Verified on every build by static binary and symbol/import checks (`macos/scripts/check.sh`, `linux/scripts/check.sh`, `windows/scripts/build.ps1`).
- **No Accessibility or screen-capture permission required**: Reads only standard IME text-input APIs.
- **Secure-field isolation**: Password and secure input fields automatically disable context reading, adaptation, LM reranking, and personal learning.
- **Local-only personal learning**: Stored strictly on-device (`0700` directory / `0600` file) with instant undo and full wipe controls.

---

## Install & Build

Prebuilt installers (**Apple Developer ID signed & notarized `.dmg` / `.pkg`** for macOS Apple Silicon and **zero-dependency AVX2+FMA `.deb`** for Ubuntu Linux; **Authenticode-signed Windows 10/11 x64 `.exe`** attaching upon Microsoft Azure Artifact Signing approval) are distributed via [GitHub Releases](https://github.com/elsoul/soh/releases) and https://soh.elsoul.nl/download.

### macOS (Apple Silicon, macOS 12+)

**Build and install for the current user** (`./scripts/build-lm.sh --fetch` downloads the SHA-256 verified **102.4 MB 100% Apache-2.0 `Soh-LM v2`** default; pass `--from-fp32` to recompile bit-for-bit from FP32 `safetensors` with Python 3, `--v1` for the compact 39.2 MB `Soh-LM v1`, or `--baseline-rinna` to reproduce the initial `rinna` baseline):

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./macos/scripts/build.sh --release
./macos/scripts/check.sh && ./macos/scripts/test-host.sh
./macos/scripts/install.sh
```

Then enable **both `Soh` and `Soh 英数`** in **System Settings → Keyboard → Text Input → Input Sources → Edit… → + → Japanese**.  
> **Tip:** Using **`Soh 英数`** for alphanumeric input (instead of switching out to macOS `ABC`) keeps your preceding English/code tokens in Soh's ephemeral 48-character paragraph buffer, improving conversion accuracy on the Japanese phrase immediately following English text.

**Build a distributable `.pkg` / `.dmg` installer (`target/packages/Soh-0.3.7-arm64.{pkg,dmg}`):**

```bash
./macos/scripts/package-pkg.sh
./macos/scripts/package-dmg.sh
```

### Linux (Ubuntu 26.04 / IBus)

Install build dependencies (`sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev`), then build and install:

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./linux/scripts/build.sh             # default: zero-dep multi-threaded 3x4 AVX2+FMA (up to 4T, or --cblas for OpenBLAS)
./linux/scripts/check.sh && ./linux/scripts/test-host.sh
sudo ./linux/scripts/install.sh
ibus write-cache && ibus restart
```

Then add **Japanese → Soh** in **Ubuntu Settings → Keyboard → Input Sources**. See [linux/README.md](linux/README.md) and [docs/architecture/linux-ibus.md](docs/architecture/linux-ibus.md).

**Build an Ubuntu `.deb` package (`target/packages/soh-ibus_0.3.7_<arch>.deb`):**

```bash
./linux/scripts/package-deb.sh
```

### Windows 10/11 (x64 / TSF)

> **Release status (`v0.3.7`):** Full native Windows 10/11 (x64) TSF source code, CI verification, and branded HiDPI Inno Setup packaging are included in `v0.3.7`. The prebuilt Authenticode-signed **`Soh-0.3.7-x64-setup.exe`** (`ELSOUL LABO B.V.`) will be attached to the GitHub Release as soon as Microsoft Azure Artifact Signing identity validation completes; in the meantime you can build and package locally from source below.

Once published, run **`Soh-0.3.7-x64-setup.exe`** from [GitHub Releases](https://github.com/elsoul/soh/releases) (bundles `soh_tsf.dll`, `soh-server.exe` with static CRT / zero VC++ Redistributable required, `system.sohdict`, and `Soh-LM v2`), then switch to **日本語 (Soh)** via `Win + Space`.

**Build and package from source on Windows x64 (MSVC Build Tools + Rust + Inno Setup 6):**

```powershell
bash -lc "./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh && ./scripts/build-lm.sh --fetch"
pwsh -File windows/scripts/build.ps1
pwsh -File windows/scripts/package-installer.ps1 -Version 0.3.7
```

See [windows/README.md](windows/README.md) and [docs/architecture/windows-tsf.md](docs/architecture/windows-tsf.md).

---

## Benchmarks (Reproducible)

All numbers below are measured with personal learning disabled (zero-learning baseline).

### External Public Benchmark: [`AJIMEE-Bench`](https://github.com/azooKey/AJIMEE-Bench) (`JWTD_v2/v1`, 200 cases)

| System | Overall Acc@1 (200) | Without Context (100) | With Left Context (100) | MinCER (Micro) | Core Latency (p50 / p95) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Anthy-Unicode `1.0.0.20260213` (OSS CLI, 0-learning) | 17.5% (35/200) | 20.0% | 15.0% | `0.1894` (`0.1649`) | — |
| `AzooKeyKanaKanjiConverter` `6da8174` (Dict only, Zenzai OFF) | 45.5% (91/200) | 51.0% | 40.0% | `0.0765` (`0.0651`) | — |
| Mozc (OSS CLI, `NO_HISTORY`) | 52.0% (104/200) | 59.0% | 45.0% | `0.0678` (`0.0569`) | — |
| Soh (Lattice + Static only) | 52.5% (105/200) | 55.0% | 50.0% | `0.0647` (`0.0541`) | `0.40 / 1.14 ms` |
| Soh `v0.1.0-rinna` (+ 39.2 MB `rinna` LM) | 64.5% (129/200) | 72.0% | 57.0% | `0.0486` (`0.0391`) | `10.47 / 22.69 ms` |
| Soh `v0.1.0-rinna` (+ Left Context, Full) | 71.0% (142/200) | 72.0% | 70.0% | `0.0364` (`0.0339`) | `10.62 / 22.45 ms` |
| Soh `v0.1.0` (`Soh-LM v1` 39.2 MB, `+B3`) | 67.0% (134/200) | 74.0% | 60.0% | `0.0456` (`0.0370`) | `10.91 / 23.14 ms` |
| Soh `v0.1.0` (`Soh-LM v1` + Left Ctx, Full) | 73.0% (146/200) | 74.0% | 72.0% | `0.0339` (`0.0315`) | `11.45 / 25.56 ms` |
| Soh `v0.2.0` (`Soh-LM v2` 102.4 MB Apache-2.0, `+B3`) | 68.5% (137/200) | 76.0% | 61.0% | `0.0453` (`0.0365`) | `22.31 / 60.18 ms` |
| Soh `v0.2.0` (`Soh-LM v2` + Left Ctx, Full) | 75.0% (150/200) | 76.0% | 74.0% | `0.0330` (`0.0313`) | `25.03 / 62.12 ms` |
| Soh `v0.2.1` / `v0.2.2` (`Soh-LM v2` + Zero-Lat Decoder, `+B3`) | 71.0% (142/200) | **79.0%** | 63.0% | `0.0423` (`0.0327`) | `22.3 ms`* |
| Soh `v0.2.1` / `v0.2.2` (`Soh-LM v2` + Zero-Lat Decoder, Full) | **77.5% (155/200)** | **79.0%** | **76.0%** | `0.0297` (`0.0271`) | `25.0 ms`* |
| **Soh `v0.3.0`–`v0.3.7` (`Soh-LM v2` + Clause-Final Disambiguation, Full)** | **77.5% (155/200)** | **79.0%** | **76.0%** | **`0.0293` (`0.0268`)** | **`25.0 ms`*** |

> **Published third-party reference points on identical `AJIMEE-Bench` (`JWTD_v2/v1`, 200 cases, Micro CER = `sum(EditDistance) / sum(Length)` vs. Soh `2.68%` [`0.0268`]):** Miwa & Takahashi ([NLP2025 `P1-19`](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P1-19.pdf); [Sakura Knowledge 2025](https://knowledge.sakura.ad.jp/42901/)) report `gpt-4o-mini` (`19.0%` Acc@1, `21.8%` Micro CER), `Google Japanese Input` via CGI API with punctuation splitting and no left context (`54.0%`, `6.7%`), `gpt-4o-2024-08-06` 1-shot cloud LLM (`56.0%`, `7.7%`), `Zenzai xsmall` 19.9 MB GPU CC BY-SA 4.0 (`66.5%`, `4.6%`), `Zenzai small` 72.3 MB GPU CC BY-SA 4.0 under bounded speculative steps `L=1/2/3` (`69.5%` / `75.5%` / `77.0%`, Micro CER `3.9%` / `3.8%` / `3.3%`, `4.2–5.8 ms/char` on M2 Pro GPU) and unbounded `L=∞` (`80.0%`, `2.6%`, `6.0 ms/char`, trained directly on Japanese Wikipedia), `gpt-4.5-preview` cloud LLM (`80.5%`, `2.8%`), and 237 MB GPU `Zenzai medium` (`86.5%`, `1.7%`); Elvez ([IXV-LM 2026](https://github.com/elvezjp/ixv-lm), 91.6M CC BY-SA 4.0) self-reports `73.0%` (`64.5%` dictionary-only). Paired on the same Apple M2 Max, `Soh v0.3.7` outperforms `Anthy-Unicode` (`+122/-2`, exact McNemar `p = 7.29e-34`), `AzooKeyKanaKanjiConverter` dict-only (`+68/-4`, `p = 4.62e-16`), and `Mozc OSS` (`+54/-3`, `p = 4.29e-13`) in a single 100% Apache-2.0 CPU pass (`p50 ~25 ms/sentence` ≈ `1.1 ms/char`, 80 ms ceiling, 0 network bytes).

*Measured on Apple M2 Max (`VECLIB_MAXIMUM_THREADS=1`, official `AJIMEE-Bench` `Acc@1` / `MinCER`; \*`v0.2.1`–`v0.3.7` keep identical `Soh-LM v2` weights and strict `K = 8` prefix-tree batch with `+0.00 ms` algorithmic overhead on normal kana — M2 Max `measured` 610 `conv_p50 = 19.94 ms` / `p99 = 41.23 ms`; on Ryzen 9 5950X Linux, `v0.3.2`'s zero-dep bounded 4-thread AVX2+FMA pool cuts `bench_k8` latency from `44.66 ms` to **`13.65 ms` p50 / `20.28 ms` p95 / `21.03 ms` p99** idle and **`23.46 ms` p50 / `35.14 ms` max (`0/100` timeouts)** under 16-thread CPU saturation). **`v0.3.7`** overhauls cross-platform installer UX across macOS (144 DPI Retina Light/Dark `.pkg` sidebar lockups, localized `ja.lproj`/`en.lproj` Dark-Mode-clean pages with zero broken attachments, and a branded Retina `.dmg` backdrop with deterministic headless Finder `.DS_Store` layout), Windows (2x HiDPI Inno Setup wizard artwork, license step, and localized EN/JA quick-start messaging), and Ubuntu Linux (validated bilingual AppStream MetaInfo XML `/usr/share/metainfo/nl.elsoul.soh.ibus.metainfo.xml` and quick-setup `DEBIAN/control` guidance). **`v0.3.6`** modularizes the `soh-core` ranking engine (`engine/{mod,lm_rerank,veto,stray}`) and `soh-lm` GEMM kernels (`gemm/{mod,avx2}`), hardens Linux/Windows static zero-network symbol/import audits, adds Linux IBus executable-relative `/usr/share/soh` priority for `.deb` installs + multi-path `.sohdict`/`.sohlm` fallback (`273/273` host harness checks), adds interpersonal/communicative/directional collocations for `向こう` vs `無効` (`向こうにお願いすることある？`, `向こうに連絡する`, `向こうと調整する`, `21,456` pairs, `0` warnings), and unifies boundary invariants across English sentence-ending periods, intra-clause lexical repetition stripping (`方針を確認した。沿う` + `そう感じましたか？`), Stage 7 virtual-period + heteronym reading priors, `Shift+←/→` segment resize (preserving neighbor `PairRanker` collocations, in-conversion LM left-context prefixes, and detached kana-to-ASCII-digit demotion so particle `に` never corrupts into `2`), and stray-consonant personal OOV + 5.5-nat LM sanity veto recovery. **`v0.3.5`** upgrades the LM personal-learning sanity veto (`LM_UNIGRAM_OVERRIDE_VETO_NATS = 5.5` nats) so uncontextualized `M3`/`M4` unigrams learned in isolation (`よんで→呼んで`, `おく→置く`, `いきたい→生きたい`, `こうせき→鉱石`) no longer hijack multi-segment sentences or unfinished left-context continuations (`論文も読んでもらっておく？`, `進めていきたいです。`, `やっておく`, `大きな功績を残す`), adds clause-stripped cross-sentence re-checking (`-2.0` nat suspect guard when a preceding completed sentence can trigger induction-head repetition, e.g. `進めて生きたいです。進めて` + `いきたいです。`) while preserving standalone unigrams, explicit `M4` pairs, OOV/ephemeral terms, and legitimate domain homophones (`名前を呼んで`, `机に置く`, `自由に生きたい`), and adds modern developer document cues (`コード`, `仕様書`, `設計書`, `ドキュメント`, `ログ`, `プロンプト`) for `読む` — maintaining blind `adversarial-context` accuracy at **93.3% (28/30, 0% pollution 30/30, Micro CER `0.0068`)** while holding `work-context` **95.0% (38/40)**, `colloquial` **98.0% (49/50)**, `session-adaptation` **20/20**, `personal-learning` **20/20**, and `AJIMEE-Bench` **77.5% (155/200, MinCER `0.0293`)**. Builds on `v0.3.4` modern developer & AI lexicon (`data/dictionary/supplement.tsv`, +107 entries to 159 total) & `起動`/`軌道` collocation balancing, `v0.3.3` full-stack 3-OS host secure-field & focus lifecycle hardening, M4 personal-learning guards, and bounded passive `B2`/LM budgets, `v0.3.2` passive B2 split protection and multi-threaded AVX2+FMA `Soh-LM`, `v0.3.1` M4 OOV/compound learning, `v0.3.0` Windows TSF & clause-final disambiguation (`AJIMEE-Bench` **77.5%, 155/200, MinCER `0.0293` [`Micro 0.0268`], −56.8% MinCER vs Mozc**), and `v0.2.2` counterfactual-slot stray-consonant recovery (`eval_stray_typo`: **38/40 [95.0%]** typo rescue, **42/42 [100.0%, 0 false deletions]** protected 1-letter Latin tokens). Compact **`Soh-LM v1` (39.2 MB, `--v1`)** remains available at `11.45 ms` p50 (`73.0%`, MinCER `0.0339`, −50.0% vs Mozc). Both `rinna` and `llm-jp-3-150m` include Japanese Wikipedia in upstream pretraining, so we report both external benchmarks and non-Wikipedia blind holdouts together.*

Reproduce locally:

```bash
git clone https://github.com/azooKey/AJIMEE-Bench downloads/ajimee-bench
git -C downloads/ajimee-bench checkout 401666cd
VECLIB_MAXIMUM_THREADS=1 cargo run --release -p soh-lm --example eval_ajimee -- \
  --dict target/dict/system.sohdict \
  --lm target/lm/system.sohlm \
  --items downloads/ajimee-bench/JWTD_v2/v1/evaluation_items.json
```

### Real-Mac End-to-End Evaluation (786 cases, Apple M2 Max, `v0.1.0-rinna` baseline)

- **Overall Top-1 accuracy (0-learning):** **97.8% (769/786)** across all 5 suites (**97.5% [676/693]** on the strictly unseen+blind 4-suite pool excluding developer-visible `cases-required`; all 5 blind holdout suites independently verified at exact parity with `Soh-LM v1` at `Space p99 <= 19.9 ms`).
- **Active end-to-end GUI latency (`v0.1.0-rinna`):** **15.4–18.8 ms** p50 across the four active-session macOS GUI suites on Apple M2 Max (`23.4 ms` on `cases-measured`; on Ubuntu 26.04 / AMD Ryzen 9 5950X C-ABI harness, core conversion p50 is **`13.65 ms` idle / `23.46 ms` 16T-saturated** on 4-thread `Soh-LM v2` and `19.12 ms` on `Soh-LM v1`).
- **Network traffic:** **0 bytes**.

---

## Roadmap

We build in strict priority order of user value — starting with the local macOS & Linux IME with **`Soh-LM v1`** (`v0.1.0`), advancing to the 100% Apache-2.0 **`Soh-LM v2`** 102.4 MB Llama ranker with Apple-notarized `.dmg`/`.pkg` and zero-dep AVX2 Ubuntu `.deb` (`v0.2.0`), zero-latency decoder & noisy-channel stray-consonant recovery (`v0.2.1`–`v0.2.2`), and **Windows 10/11 (x64) native TSF IME + unpunctuated clause-final disambiguation (`v0.3.0`, 3-OS milestone)**, next targeting local voice N-best rescoring & embedded SDK (`v0.4`) and iOS keyboard support (`v0.5+`).

See **[ROADMAP.md](ROADMAP.md)** for full details.

---

## License

Soh source code is licensed under the **[Apache License 2.0](LICENSE)** (see [NOTICE](NOTICE)).  
System dictionary data (Mozc OSS, BSD-3-Clause), local LM weights (`Soh-LM v2` 100% Apache-2.0 initialized from `llm-jp/llm-jp-3-150m` Apache-2.0; optional `Soh-LM v1` Apache-2.0 + `rinna/japanese-gpt2-xsmall` MIT), and optional Linux OpenBLAS (BSD-3-Clause) retain their own licenses and verbatim notices — see **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.
