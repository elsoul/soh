# Soh

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/soh-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/soh-hero-light.png">
  <img alt="Soh — Japanese input that reads intent. Available for macOS, Linux, and Windows." src="assets/brand/soh-hero-light.png" width="100%">
</picture>

> **Language:** **English** | **[日本語 (Japanese)](README.ja.md)**  
> **Website:** https://soh.elsoul.nl &nbsp;·&nbsp; **Roadmap:** [ROADMAP.md](ROADMAP.md) &nbsp;·&nbsp; **License:** [Apache-2.0](LICENSE) ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md))

**Japanese input that reads intent — local-first Japanese IME in Rust with an on-device contextual LM for macOS, Linux & Windows.**  
Fast, zero-network, open-source Japanese input method for **macOS (Apple Silicon / InputMethodKit)**, **Linux (Ubuntu 26.04 / IBus)**, and **Windows 10/11 (x64 / TSF)** — powered by a single memory-safe Rust core (`#![forbid(unsafe_code)]`), a `1,391,662`-entry reading-exact dictionary (`rules 15`), a local `102.4 MB` **100% Apache-2.0** quantized Llama language model (**`Soh-LM v5`** default; compact **`39.2 MB Soh-LM v1`** via `--v1`), and controllable, pollution-free personal learning.

---

## Why Soh (`v0.8.3`)

1. **Highest reported accuracy & lowest character error rate on [`AJIMEE-Bench`](https://github.com/azooKey/AJIMEE-Bench) — on pure CPU under 100% Apache-2.0**:
   - Reaches **`87.0%` Acc@1 (`174/200`; `91.0%` context-free, `83.0%` with left context; `+B3` context-free `80.5%` [`161/200`])** and **`1.39%` Micro CER (`0.0136` MinCER, `−79.9%` vs. Mozc OSS)** at a strict zero-learning baseline — surpassing reproduced OSS engines (`17.5%–52.0%`), Google CGI API (`54.0%`), cloud `GPT-4o` (`56.0%`), cloud `gpt-4.5-preview` (`80.5%`, `2.8%` CER), GPU `Zenzai small L=∞` (`80.0%`, `2.6%` CER), and `237.2 MB` Wikipedia-trained GPU `Zenzai medium` (`86.5%`, `1.7%` CER; `−18.2%` relative CER reduction at `< 44%` model footprint on pure CPU).
   - Outperforms commercial Google Japanese Input (`77.9% → 97.8%`, `p = 1.23e-43`) and Apple Kotoeri (`90.2% → 97.8%`, `p = 3.16e-12`) across 786 controlled live macOS GUI conversions (`SohGuiBench`), while holding **`98.7%` (`602/610`)** on unseen general Japanese (`measured`) and **`100%` (`98/98`, `0` timeouts)** on `required`.
2. **Sub-millisecond typing + ergonomics-grounded `80 ms` SIMD conversion**:
   - Character typing (`romaji → hiragana`) never invokes the LM (`< 1 ms` end-to-end).
   - Discrete `Space` conversion keeps everyday `≤ 20`-char phrases inside an HCI-grounded **`80 ms` core budget** (below the `100 ms` key-to-glass instantaneous threshold; scaling linearly up to `900 ms` on long multi-clause paragraphs), completing in **`~10.8–11.7 ms` `conv_p50` (`0/840` timeouts & `42.7 ms` `lm_p99` even at `vm.loadavg = 14.3–17.9`)** on Apple Silicon (2-worker P-core `TASK_FOREGROUND_APPLICATION` + `QOS_CLASS_USER_INTERACTIVE` hybrid `aarch64` NEON + Apple `Accelerate` AMX) and **`~13.3–15.4 ms` p50 (`0/820` timeouts at `loadavg = 13.0`)** on zero-dependency multi-threaded `x86_64` AVX2+FMA & `aarch64` NEON Linux/Windows, with immediate `< 1 ms` lattice fallback on expiry.
   - Cross-platform zero-copy read-only `mmap` (`PROT_READ` / `PAGE_READONLY` with clean PTE warm-up and automatic heap fallback, while keeping `#![forbid(unsafe_code)]` in `soh-core`) + a node-major dynamic-warm (`256 → 1,536`-node) `PrefixKvCache` reduces steady-state Dirty RAM by **`−83.9%` to `−89.6%`** (**`47.4 MiB`** macOS kernel `phys_footprint`, **`30.7 MiB`** Linux `Private_Dirty`) while sharing the `202.2 MiB` `.sohdict` + `.sohlm` image across clean OS page-cache pages.
3. **Zero-hallucination reading-exact lattice (`rules 15`) + unified `ScoringContext` multi-pass `K ≤ 40 → 28 → 24` prefix-tree beam**:
   - Combines `1,391,662` entries (Mozc OSS + `159,968` collision-safe & boundary-energy-guarded Tier-1/2/3 `SudachiDict 20261015` entries incl. `12,955` attested A-unit short lexical compounds [`99.0%` `AJIMEE-Bench` DP recall] + `4,827` hiragana-indexed symbols [`€`, `→`, `±`] ranked ahead of emoji + `316`-entry Apache-2.0 technical/geographical/operational lexicon + `22,234` `PairRanker` collocations across `843` groups, including direct compound-noun commit-boundary forwarding such as `フランクフルトリージョン｜増台` and grammar-table-driven inline ASCII identifier bridging such as `旧SWQoS 退役`) without ever banning valid words.
   - Folds exact `BOS`/`EOS` CRF transitions into gauge-invariant nominal (`POS 12`) and single-kanji proper-noun (`POS 13`) heteronym priors, enumerates boundary-straddling compounds via two-state forward-backward DP, splices disjoint improving spans across unscored paths, deduplicates `(lm_u, target)` tree edges with CSR tile bucketing, skips Final Norm and `lm_head` across shared prefix tokens with an ephemeral RAII node-major `256 → 1,536`-node trie KV+LSE cache (`0` bytes retained on `Drop`), and resolves unpunctuated clause-final `しよう` vs. `使用` (`Skeetと同じにしよう`, while protecting `状況下` / `スポーツ化`).
4. **192-char paragraph context, `Soh 英数` Direct-mode continuity & counterfactual typo recovery**:
   - Conditions **`Soh-LM v5`** (rank-`17` activation-covariance Null-Space 4-teacher `33B+13.7B+2×8B` Pure-Base PoE Llama) on up to `192` trailing paragraph characters — **including English/code typed via `Soh 英数` (Direct mode)** (`main に追いついて`) — while guarding against prior-sentence stale-topic echoes (`100%` blind adversarial non-pollution, `30/30`).
   - Recovers accidental mid-typing stray consonants (`tatoebaskonoyouni` → **`例えばこのように`**), adjacent vowel+consonant reverse-order transpositions (`...imasuak` / `あk` → **`…いますか`**), and omitted romaji `n`/`nn` keystrokes (`unyou` → **`運用`**, `shikenunyou` → **`試験運用`**, `annai` → **`案内`**, `gamenni` → **`画面に`**) via keystroke-provenance counterfactual-slot & continuous noisy-channel LM gating (`+0.00 ms` on normal kana & reconversion, **`58/60 = 96.7%`** stray/V-C rescued incl. **`20/20`** V-C, **`52/52 = 100.0%`** protection / `0` false conversions on `p値`, `c言語`, `t検定`, `あっk`, literal-word rank-1 protection with candidate-menu supplementation, candidate-#2 raw restoration respecting `M3`/`M4` adaptation, and `typo_recovered` learning non-pollution).
5. **Pollution-free, controllable personal learning (`M4`)**:
   - Learns exclusively from explicit non-emoji candidate choices, isolates `(prev_surface, reading) -> surface` context pairs from standalone words, dynamically injects learned OOV/compound nouns into the lattice while blocking inflected-bunsetsu slicing and kana-loanword chimeras (`れビュワー`), enforces a `5.5`-nat clause-aware LM sanity veto (`20/20` blind `M4` & session-adaptation suites), and exposes **ON/OFF, 1-step undo, and full reset** across macOS, Linux, and Windows.

---

## Privacy & Security Guarantees

- **Zero network calls, zero telemetry, zero text logs**: Mechanically verified on every build by static binary and symbol/import audits (`macos/scripts/check.sh`, `linux/scripts/check.sh`, `windows/scripts/build.ps1`).
- **No Accessibility or screen-capture permission required**: Reads only standard IME text-input APIs (`≤ 256` UTF-16 code units on conversion trigger).
- **Secure-field isolation**: Password, PIN, and secure input fields automatically disable surrounding-text reads, adaptation, LM reranking, and personal learning across all 3 OSes.
- **Local-only personal learning**: Stored strictly on-device (`0700` directory / `0600` file or same-user SID DACL) with instant undo and full wipe controls.

---

## Install & Build

Prebuilt installers with **1-Click Easy Setup Wizards** (**Apple Developer ID signed & notarized `.dmg` / `.pkg`** with auto-launching `Soh Easy Setup` for macOS Apple Silicon, **zero-dependency AVX2+FMA `.deb`** with `Soh Easy Setup` / `soh-setup --yes` for Ubuntu Linux, and **Windows 10/11 x64 `.exe`** with automatic active-IME Finish switch, attaching upon Microsoft Azure Artifact Signing approval) are distributed via [GitHub Releases](https://github.com/elsoul/soh/releases) and https://soh.elsoul.nl/download.

### Option A: One-Step Install via AI Agent (Claude Code / Cowork / Antigravity / Cursor / Codex)

Copy and paste this prompt into your desktop coding agent to download, verify SHA-256, install, and activate Soh automatically:

```text
Install Soh (100% on-device Japanese IME, https://github.com/elsoul/soh/releases/latest) on this computer and make it ready to type:
1. Detect my OS and architecture (macOS Apple Silicon arm64, Ubuntu/Debian Linux x86_64, or Windows 10/11 x64).
2. Download the matching latest release installer and its .sha256 checksum file from https://github.com/elsoul/soh/releases/latest, and verify the SHA-256 hash before running anything.
3. Install and activate Soh:
   - macOS (arm64): run `sudo installer -pkg Soh-*-arm64.pkg -target /`, then run `"/Library/Input Methods/Soh.app/Contents/Helpers/Soh Setup.app/Contents/MacOS/SohSetup" --activate` (if macOS opens Keyboard Input Sources Settings for one-time confirmation, guide me to add "Japanese -> Soh" and "Soh 英数").
   - Ubuntu / Debian (x86_64): run `sudo apt install -y ./soh-ibus_*_amd64.deb`, then run `soh-setup --yes` as my normal desktop user (not root).
   - Windows 10/11 (x64): run `.\Soh-*-x64-setup.exe /VERYSILENT /NORESTART`.
4. Confirm registration status and tell me the shortcut to switch to Soh.
```

### Option B: GUI Installer + Easy Setup Wizard (or Build from Source)

#### macOS (Apple Silicon, macOS 12+)

Double-clicking **`Install Soh.pkg`** inside `Soh-0.8.3-arm64.dmg` installs `/Library/Input Methods/Soh.app` (upgrading any older release in place while preserving personal learning) and automatically opens **`Soh Easy Setup`** (`Soh かんたん初期設定`), which guides input-source activation, auto-detects when `Soh` is added, switches your active input to Soh, and provides an inline test typing box. Existing installs can also upgrade via `./scripts/upgrade-soh.sh --install` (enforcing SHA-256, Apple Team ID `WQKVF95A8W` notarization, and pre-install zero-network binary air-gap verification; see [docs/architecture/secure-updates.md](docs/architecture/secure-updates.md)).

**Build and install from source** (`./scripts/build-lm.sh --fetch` downloads the SHA-256 verified **102.4 MB 100% Apache-2.0 `Soh-LM v5`** default [falling back cleanly to `Soh-LM v4` / `Soh-LM v2` prior to `soh-lm-v5` release tag publication]; pass `--from-fp32` to recompile bit-for-bit from FP32 `safetensors` with Python 3, `--v4` for `Soh-LM v4`, `--v2` for `Soh-LM v2`, `--v1` for the compact 39.2 MB `Soh-LM v1`, or `--baseline-rinna` to reproduce the initial `rinna` baseline):

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./macos/scripts/build.sh --release
./macos/scripts/check.sh && ./macos/scripts/test-host.sh
./macos/scripts/install.sh
```

Then enable **both `Soh` and `Soh 英数`** in **System Settings → Keyboard → Text Input → Input Sources → Edit… → + → Japanese**.  
> **Tip:** Using **`Soh 英数`** for alphanumeric input (instead of switching out to macOS `ABC`) keeps your preceding English/code tokens in Soh's ephemeral 192-character paragraph buffer, improving conversion accuracy on the Japanese phrase immediately following English text.

**Build universal installers on Apple silicon (`target/packages/Soh-<version>-universal.{pkg,dmg}`)**

The source build packages the IME, setup app and control tool for Intel and Apple silicon (macOS 12+). The published v0.8.3 installers above remain arm64-only.

```bash
# Use full Xcode for macOS 12. For CLT without Intel compatibility libraries,
# export SOH_INTEL_MIN=14.0 for a macOS 14+ Intel preview.
rustup target add aarch64-apple-darwin x86_64-apple-darwin
./macos/scripts/package-pkg.sh
./macos/scripts/package-dmg.sh
```

#### Linux (Ubuntu 26.04 / IBus)

After installing `soh-ibus_0.8.3_amd64.deb`, click **"Soh Easy Setup" (`Soh かんたん初期設定`)** in Ubuntu Applications (or run `soh-setup --yes` as your normal desktop user) to append Soh to GNOME Input Sources and activate IBus in one click.

To build from source (`sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev`):

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./linux/scripts/build.sh             # default: zero-dep multi-threaded 3x4 AVX2+FMA (up to 4T, or --cblas for OpenBLAS)
./linux/scripts/check.sh && ./linux/scripts/test-host.sh
sudo ./linux/scripts/install.sh
soh-setup --yes
```

See [linux/README.md](linux/README.md) and [docs/architecture/linux-ibus.md](docs/architecture/linux-ibus.md). Package `.deb` (`target/packages/soh-ibus_0.8.3_<arch>.deb`) via `./linux/scripts/package-deb.sh`.

#### Windows 10/11 (x64 / TSF)

> **Release status (`v0.8.3`):** Full native Windows 10/11 (x64) TSF source code, CI verification, branded HiDPI Inno Setup packaging, and 1-click Finish-page active-IME switching (`ActivateSohImeW`) are included in `v0.8.3`. The prebuilt Authenticode-signed **`Soh-0.8.3-x64-setup.exe`** (`ELSOUL LABO B.V.`) will be attached to the GitHub Release as soon as Microsoft Azure Artifact Signing identity validation completes; in the meantime you can build and package locally from source below.

Once published, run **`Soh-0.8.3-x64-setup.exe`** from [GitHub Releases](https://github.com/elsoul/soh/releases) (bundles `soh_tsf.dll`, `soh-server.exe` with static CRT / zero VC++ Redistributable required, `system.sohdict`, and `Soh-LM v5`) and click **Finish** with *"Set Soh as my active Japanese input method now"* checked (`Win + Space` switches anytime).

```powershell
bash -lc "./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh && ./scripts/build-lm.sh --fetch"
pwsh -File windows/scripts/build.ps1
pwsh -File windows/scripts/package-installer.ps1 -Version 0.8.3
```

See [windows/README.md](windows/README.md) and [docs/architecture/windows-tsf.md](docs/architecture/windows-tsf.md).

---

## Benchmarks (Reproducible)

All conversion benchmarks below run with personal learning disabled (strict zero-learning baseline).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/soh-progression-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks/soh-progression-light.png">
  <img alt="Soh v0.1.0 to v0.8.3 Stepwise Accuracy and MinCER Trajectory on AJIMEE-Bench under <= 102.4 MB / <= 80 ms CPU budget" src="assets/benchmarks/soh-progression-light.png" width="100%">
</picture>

### 1. External Public Benchmark: [`AJIMEE-Bench`](https://github.com/azooKey/AJIMEE-Bench) (`JWTD_v2/v1`, 200 cases)

| System / Milestone | License & Regime | Overall Acc@1 (200) | `no_ctx` (100) | `with_ctx` (100) | MinCER (`Micro CER`) | Core Latency (p50 / p95) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Anthy-Unicode `1.0.0.20260213` | LGPL/GPL · CPU CLI | 17.5% (35/200) | 20.0% | 15.0% | `0.1894` (`16.49%`) | — |
| `AzooKeyKanaKanjiConverter` `6da8174` | MIT/Apache · Dict CLI | 45.5% (91/200) | 51.0% | 40.0% | `0.0765` (`6.51%`) | — |
| Mozc (`add20269`, `NO_HISTORY`) | BSD-3 · CPU CLI | 52.0% (104/200) | 59.0% | 45.0% | `0.0678` (`5.69%`) | — |
| Soh Static (`B0+P+SysA`, no LM) | BSD-3/Apache · CPU | 52.5% (105/200) | 55.0% | 50.0% | `0.0647` (`5.41%`) | `0.40 / 1.14 ms` |
| Soh `v0.1.0-rinna` (39.2 MB, Full) | MIT · CPU `K=8` | 71.0% (142/200) | 72.0% | 70.0% | `0.0364` (`3.39%`) | `10.62 / 22.45 ms` |
| Soh `v0.1.0` (`Soh-LM v1` 39.2 MB, Full) | Apache+MIT · CPU `K=8` | 73.0% (146/200) | 74.0% | 72.0% | `0.0339` (`3.15%`) | `11.45 / 25.56 ms` |
| Soh `v0.2.0` (`Soh-LM v2` 102.4 MB, Full) | 100% Apache-2.0 · CPU `K=8` | 75.0% (150/200) | 76.0% | 74.0% | `0.0330` (`3.13%`) | `25.03 / 62.12 ms` |
| Soh `v0.3.7` (+ OOV Kata, Recomb & Virt. `。`) | 100% Apache-2.0 · CPU `K≤8` | 77.5% (155/200) | 79.0% | 76.0% | `0.0293` (`2.68%`) | `25.0 ms` p50 |
| Soh `v0.4.0` (+ Diverse `K≤13` Tree, `v2`) | 100% Apache-2.0 · CPU `K≤13` | 80.5% (161/200) | 85.0% | 76.0% | `0.0265` (`2.31%`) | `28.78 / 59.13 ms` |
| Soh `v0.5.0` (+ Gauge CRF & 2-Stage Beam, `v2`) | 100% Apache-2.0 · CPU `K≤16/9` | 83.5% (167/200) | 86.0% | 81.0% | `0.0177` (`1.93%`) | `42.41 / 65.85 ms` |
| Soh `v0.6.0` (`Soh-LM v2` + `K≤40/28/24` Beam) | 100% Apache-2.0 · CPU Beam | 86.0% (172/200) | 89.0% | 83.0% | `0.0148` (`1.51%`) | `63.12 / 283.65 ms` |
| Soh `v0.6.0` (`Soh-LM v4` 33B-PoE + `rules 14`) | 100% Apache-2.0 · CPU Beam | 86.5% (173/200) | 90.0% | 83.0% | `0.0138` (`1.46%`) | `58.18 / 244.02 ms` |
| Soh `v0.8.3` (`Soh-LM v5` + `rules 15`, `+B3` no ctx) | 100% Apache-2.0 · CPU Beam | 80.5% (161/200) | **91.0%** | 70.0% | `0.0289` (`2.07%`) | `54.6 / 220.3 ms` |
| **Soh `v0.8.3` (`Soh-LM v5` 102.4 MB + `rules 15`, Full)** | **100% Apache-2.0 · CPU Beam** | **87.0% (174/200)** | **91.0%** | **83.0%** | **`0.0136` (`1.39%`)** | **`57.4 / 225.7 ms`** |

> **Comparison against published external systems on identical `AJIMEE-Bench` (`JWTD_v2/v1`, `n = 200`, `Micro CER = sum(EditDistance) / sum(Length)`):**  
> Miwa & Takahashi ([NLP2025 `P1-19`](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P1-19.pdf); [Sakura Knowledge 2025](https://knowledge.sakura.ad.jp/42901/)) report `gpt-4o-mini` (`19.0%` Acc@1, `21.8%` Micro CER), `Google Japanese Input` Web CGI API (`54.0%`, `6.7%`), `gpt-4o-2024-08-06` (`56.0%`, `7.7%`), `Zenzai xsmall` 19.9 MB GPU CC BY-SA 4.0 (`66.5%`, `4.6%`), `Zenzai small` 72.3 MB GPU CC BY-SA 4.0 (`L=1/2/3`: `69.5% / 75.5% / 77.0%`, `3.9–3.3%` CER; unbounded `L=∞`: `80.0%`, `2.6%` CER, `6.0 ms/char`, trained directly on Japanese Wikipedia), `gpt-4.5-preview` frontier cloud LLM (`80.5%`, `2.8%`), and `237.2 MB` GPU `Zenzai medium L=∞` (`86.5%`, `1.7%` CER); Elvez ([IXV-LM 2026](https://github.com/elvezjp/ixv-lm), 91.6M CC BY-SA 4.0) self-reports `73.0%`.  
> Under **100% Apache-2.0 licensing, pure CPU execution (`0 B` network, `0` Wikipedia in distillation)**, **`Soh v0.8.3`** (`102.4 MB` `Soh-LM v5` + `rules 15`) reaches **`87.0%` Acc@1 (`174/200`, 95% CI `81.6–91.0%`; `no_ctx` `91.0%` [`0.0108`], `with_ctx` `83.0%` [`0.0163`]; `+B3` `80.5%` [`161/200`])** and **`1.39%` Micro CER (`0.0136` MinCER, `−79.9%` vs. Mozc OSS)** — **achieving the highest reported Acc@1 and lowest Micro CER across all published `AJIMEE-Bench` evaluations, surpassing `237.2 MB` GPU `Zenzai medium` (`86.5%`, `1.7%` CER; `−18.2%` relative CER) at `< 44%` model footprint on pure CPU** (noting `n = 200` binomial CIs, distinct Apache-2.0 CPU lattice vs. CC BY-SA 4.0 GPU generative regimes, and upstream base-model Wikipedia pretraining).

Reproduce locally on Apple Silicon / Linux / Windows:

```bash
git clone https://github.com/azooKey/AJIMEE-Bench downloads/ajimee-bench
git -C downloads/ajimee-bench checkout 401666cd
VECLIB_MAXIMUM_THREADS=1 cargo run --release -p soh-lm --example eval_ajimee -- \
  --dict target/dict/system.sohdict \
  --lm target/lm/system.sohlm \
  --items downloads/ajimee-bench/JWTD_v2/v1/evaluation_items.json
```

### 2. Companion Non-Regression, Typo-Safety & Blind Holdout Gates (`v0.8.3`, `Soh-LM v5`)

| Suite (`C ABI v6`, Apple M2 Max & Linux x86\_64) | `v0.8.3` Result | Key Verified Invariant |
| --- | ---: | --- |
| `required` general grammar (`n = 98`) | **`98/98` (`100.0%`)** | `0` LM timeouts, `~11.7 ms` idle `conv_p50` |
| `measured` unseen general Japanese (`n = 610`) | **`602/610` (`98.7%`)** | `+31/-1` over static base (`572/610`), `0` timeouts even at `loadavg = 11–13` |
| Live Dirty RAM (`phys_footprint` / `Private_Dirty`) | **`47.4 MiB` / `30.7 MiB`** | `−83.9%` macOS / `−89.6%` Linux vs. `294 MiB` heap (`#forbid(unsafe_code)` core) |
| `eval_stray_typo` rescue & immunity (`n = 117`) | **`58/60` (`96.7%`) / `52/52` (`100%`)** | `20/20` V-C transpositions, `0` false conversions, `58/58` cand-#2 restore |
| Blind `colloquial-segmentation` (`n = 50`) | **`50/50` (`100.0%`)** | `0.0000` Micro CER |
| Blind `work-context` (`n = 40`) | **`38/40` (`95.0%`)** | `15/15` (`100%`) ephemeral OOV, `0.0165` Micro CER (`p = 0.0313` vs. `B2`) |
| Blind `adversarial-context` (`n = 30`) | **`29/30` (`96.7%`)** | **`30/30` (`100.0%`) non-pollution** (`mislead 9/10`, `unrel 10/10`, `stale 10/10`) |
| Blind `session-adaptation` & `personal-learning` (`20 + 20`) | **`20/20` & `20/20` (`100.0%`)** | Zero cross-context pair pollution, 1-step overwrite, undo/reset controls |

### 3. Controlled Real-Mac Three-Product Live GUI Benchmark (`SohGuiBench`, 786 cases)

- **Overall Top-1 accuracy (`v0.1.0-rinna`, 0-learning, 2,358 live conversions, `0` anomalies):** **`97.8%` (`769/786`; `97.5%` [`676/693`] on the strictly unseen+blind pool)** vs. Apple Kotoeri OFF **`90.2%`** (`+70/-10`, `p = 3.16e-12`) and commercial Google Japanese Input **`77.9%`** (`+160/-3`, `p = 1.23e-43`).
- **End-to-end `Space` latency:** **`15.4–18.8 ms` p50** across the four active-session macOS GUI suites (`23.4 ms` on `cases-measured`; on Ubuntu 26.04 / AMD Ryzen 9 5950X, 4-thread zero-dep AVX2+FMA runs `102.4 MB` Llama at **`13.65 ms` p50 idle / `23.46 ms` p50 under 16-thread CPU saturation** with `0/100` timeouts).
- **Network traffic:** **`0` bytes**.

---

## Roadmap

We ship in strict priority order of user value:
- **`v0.1.0`–`v0.5.0` (Shipped)**: Memory-safe Rust core + `39.2 MB` `Soh-LM v1` (`73.0%` `AJIMEE`), `102.4 MB` 100% Apache-2.0 `Soh-LM v2` + Apple-notarized `.dmg`/`.pkg` + Ubuntu `.deb` + stray-consonant recovery (`77.5%`), native Windows 10/11 TSF IME + clause-final disambiguation + 3-OS security/UX hardening (`v0.3.x`), diverse `K ≤ 13` confusion-set decoder + 3-OS 1-Click Easy Setup Wizards (`80.5%`, `v0.4.0`), and gauge-invariant CRF priors + 2-stage coupled beam + V-C reverse-typo rescue + zero-network update channels (`83.5%`, `v0.5.0`).
- **`v0.6.0` (Shipped)**: Cross-platform hybrid NEON/AMX + AVX2+FMA `LmPool` (`11.7 ms` p50), 192-char `K ≤ 40 → 28 → 24` paragraph beam, boundary-crossing DP, subterm/sibling `WorkContext`, 1,536-node trie KV+LSE cache, `rules 14`, and 4-teacher 33B-PoE `Soh-LM v4` (`86.5%` / `1.46%` CER).
- **`v0.7.0`–`v0.7.2` (Shipped)**: `rules 15` energy-guarded `SudachiDict` Tier-3 recall (`1.38M` entries, `99.0%` DP recall), `.sohlm v3` sub-byte fused SIMD kernels (L1d-resident `x86_64` AVX2+FMA `3×4` M-outer panels + `aarch64` NEON), prior-clause passive-`B2` guard, rank-`17` activation-covariance Null-Space **`Soh-LM v5`** (**`87.0%` `AJIMEE-Bench` [`91.0%` `no_ctx`] / `1.36%` Micro CER — #1 across all published systems**), candidate hygiene, and BOS `▁` subword-heteronym hijack calibration (`+B3` `79.5%`).
- **`v0.8.0`–`v0.8.3` (Current)**: Cross-platform 3-OS zero-copy read-only `mmap` (`PROT_READ` / `PAGE_READONLY` with `#![forbid(unsafe_code)]` preserved in `soh-core`) + node-major dynamic-warm (`256 → 1,536`-node) `PrefixKvCache` cutting Dirty RAM from `294 MiB` to **`47.4 MiB`** on macOS (`−83.9%`) and **`30.7 MiB`** on Linux (`−89.6%`); unified `ScoringContext` across Stage-4 beam, Stage-5/7 vetoes, and counterfactual typo rescue; grammar-table-driven inline ASCII identifier collocation bridging (`旧SWQoS 退役`, `旧 v0.7.2 退役`, `旧 .sohlm の退役`); dual-P-core AMX `Soh-LM v5` scheduling (`TASK_FOREGROUND_APPLICATION`) + `(lm_u, target)` tree-edge deduplication & CSR tile bucketing + load-adaptive multi-pass beam budgets achieving **`0` timeouts** under heavy workstation CPU saturation (`vm.loadavg = 13–17.9`); `v0.8.1` continuous `SudachiDict`-anchored 1-kanji heteronym/unigram cost calibration (`+B3` `AJIMEE-Bench` `80.5%` [`161/200`]); `v0.8.2` `SudachiDict` A-unit short lexical compound recall (`+12,955` `2..=3`-kanji compounds incl. `増台`, `容態`, `中食`, `府省`, `内海` → `1,391,662` entries) + symmetric operational antonyms (`減台`, `減枠`, `増席`, `減席`, `減床`) + zero-shot collocations & direct compound-noun commit-boundary bridging (`フランクフルトリージョン｜増台`, `AJIMEE-Bench` **`87.0%` [`174/200`] / `1.39%` Micro CER**) & signal-clean `B2` vs. `M3`/`M4` separation; and in **`v0.8.3`**, continuous keystroke-provenance romaji `n`/`nn` omission recovery (`unyou` → **`運用`**, `shikenunyou` → **`試験運用`**, `annai` → **`案内`**, `gamenni` → **`画面に`**) with literal-word rank-1 protection & candidate-#2 raw restoration respecting `M3`/`M4` adaptation, gauge-invariant prenominal-modifier → `今日` CRF sparsity normalization (`この今日`, `どの今日`, `特別な今日`), and unified `stray`/`Lattice` typo-mapping across **`100%` `≤ 400`-line production modularization (`245` Rust core & 3-OS host files)**.
- **Next (`v0.8.x+` → `v0.9` → `v1.0+`)**: Next-gen Apache-2.0 Pure-Base Japanese-CPT teacher distillation & QAT 4–5 bit `d = 1024` vessels toward `90%+` overall `AJIMEE-Bench` (`v0.8.x+`), **`Soh Voice` & Embedded App SDK (`v0.9`)**, and **Standalone `Soh for iOS` Keyboard (`v1.0+`)**. See **[ROADMAP.md](ROADMAP.md)**.

---

## License

Soh source code is licensed under the **[Apache License 2.0](LICENSE)** (see [NOTICE](NOTICE)).  
System dictionary data (Mozc OSS, BSD-3-Clause; SudachiDict, Apache-2.0 + UniDic BSD-3-Clause notices), local LM weights (`Soh-LM v5`, `Soh-LM v4` & `Soh-LM v2` 100% Apache-2.0 initialized from `llm-jp/llm-jp-3-150m` Apache-2.0; optional `Soh-LM v1` Apache-2.0 + `rinna/japanese-gpt2-xsmall` MIT), and optional Linux OpenBLAS (BSD-3-Clause) retain their own licenses and verbatim notices — see **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.
