# Third-party data, model weights, and notices

Updated: 2026-12-18.

Soh separates licenses across four distinct categories so that source code, dictionary data, language model weights, and optional native math libraries remain independently auditable and replaceable. No third-party source code, dictionary archive, model checkpoint, or external benchmark dataset is committed to this repository.

> This document is an engineering attribution record for builds and releases, not legal advice.

## Four-way license summary

| Layer | Artifact | License | Source / Pin |
| --- | --- | --- | --- |
| **1. Source code** | Rust core (`soh-core`, `soh-dict`, `soh-lm`, `soh-ffi`), C ABI header, macOS Swift/IMKit host, Linux C11/IBus host, Windows C++17/TSF host (`soh_tsf.dll`, `soh-server.exe`), Apache-2.0 supplementary lexicon (`data/dictionary/supplement.tsv`, 316 entries), evaluation harnesses | **Apache-2.0** | `LICENSE` & `NOTICE` (Copyright 2026 ELSOUL LABO B.V.) |
| **2. System dictionary data** | Compiled `system.sohdict` (from Mozc OSS dictionary data & segmentation rules + collision-safe SudachiDict `20261015` modern & domain vocabulary; **data only**, neither Mozc's C++ engine nor Sudachi's tokenizer is used) | **BSD-3-Clause** + IPAdic (NAIST / ICOT) + Okinawa (Public Domain) + Unicode CLDR (Unicode License v3) + **Apache-2.0** (`WorksApplications/SudachiDict` + UniDic **BSD-3-Clause** / NEologd Apache-2.0 notices) | [`scripts/dictionary/manifest.tsv`](scripts/dictionary/manifest.tsv) (`google/mozc@add20269`) & [`scripts/dictionary/sudachi-manifest.tsv`](scripts/dictionary/sudachi-manifest.tsv) (`SudachiDict 20261015`) |
| **3. Local LM weights** | Quantized `system.sohlm`: default **`Soh-LM v5`** / **`Soh-LM v4`** / **`Soh-LM v2`** (`100.7M` params, Q8\_0, `102.4 MB`, `.sohlm` v2 Llama, 49,152 Japanese-pruned vocab, initialized from `llm-jp/llm-jp-3-150m` and distilled from Apache-2.0 `33B+13.7B+2×8B` Pure-Base teachers over permissive Japanese corpora; `.sohlm` v3 runtime also supports `Q6_0`/`Q5_0`/`Q4_0`); optional compact **`Soh-LM v1`** (`37.4M`, `39.2 MB`, `--v1`) or legacy `v0.1.0-rinna` baseline (`--baseline-rinna`) | **100% Apache-2.0** (`Soh-LM v5` / `Soh-LM v4` / `Soh-LM v2` weights + `llm-jp/llm-jp-3-150m` base & tokenizer; ODC-By-1.0 / Apache-2.0 / CC-BY-4.0 / CC-BY-2.5 distillation corpora); `Soh-LM v1` uses Apache-2.0 + **MIT** (`rinna/japanese-gpt2-xsmall`) | [`scripts/lm/manifest-soh-lm-v5.tsv`](scripts/lm/manifest-soh-lm-v5.tsv) (`soh-lm-v5`) / [`scripts/lm/manifest-soh-lm-v4.tsv`](scripts/lm/manifest-soh-lm-v4.tsv) (`soh-lm-v4`) / [`scripts/lm/manifest.tsv`](scripts/lm/manifest.tsv) (`soh-lm-v2`) / [`scripts/lm/manifest-soh-lm-v1.tsv`](scripts/lm/manifest-soh-lm-v1.tsv) (`soh-lm-v1`) / [`scripts/lm/manifest-rinna-v0.1.0.tsv`](scripts/lm/manifest-rinna-v0.1.0.tsv) (`8e91527b`) |
| **4. Optional Linux BLAS** | Zero-dependency multi-threaded L1-tiled `3×4` AVX2+FMA Q8 GEMM (`LmPool`) is the x86\_64 default on Linux and Windows; optional dynamic linkage to `libopenblas` on Linux when explicitly compiled with `--cblas` (`--features cblas`) | **BSD-3-Clause** (only when `--cblas` is enabled) | OS package (`libopenblas-dev` / `libopenblas0`) |

---

## 1. System dictionary: data of the Mozc OSS dictionary

| | |
| --- | --- |
| What is used | Words with their costs and part-of-speech IDs, the connection cost matrix, the segmentation rules, the symbol reading table (`src/data/symbol/symbol.tsv`), and the emoji reading table (`src/data/emoji/emoji_data.tsv`). Soh converts them into its own dictionary image (`system.sohdict`) at build time. Mozc's C++ conversion engine is not used. |
| Upstream | https://github.com/google/mozc at the revision pinned in [`scripts/dictionary/manifest.tsv`](scripts/dictionary/manifest.tsv) (with exact file sizes and SHA-256 hashes). |
| How it is obtained | `scripts/fetch-dictionary.sh` downloads the listed files into `downloads/` (gitignored) and verifies hashes. `scripts/build-dictionary.sh` compiles `target/dict/system.sohdict`. |
| License terms, as read from upstream files | Google's portion (including `src/data/emoji/`): BSD-3-Clause. The vocabulary derives from IPAdic (NAIST / ICOT notice must accompany copies, modified or not). The Okinawa dictionary is declared public domain. Emoji readings in `emoji_data.tsv` incorporate Unicode CLDR readings (Unicode License v3). No share-alike or source-disclosure condition was found. |
| Notices shipped with binaries | Upstream `LICENSE` and `src/data/dictionary_oss/README.txt` (from Mozc OSS), plus `LICENSE-2.0.txt` and `LEGAL` (from `WorksApplications/SudachiDict`), copied unchanged by `scripts/build-dictionary.sh` into `target/dict/notices/` (`mozc-LICENSE`, `mozc-src_data_dictionary_oss_README.txt`, `sudachi-LICENSE-2.0.txt`, `sudachi-LEGAL`) and bundled into macOS (`Soh.app`), Linux (`ibus-engine-soh`), and Windows (`Soh-*-x64-setup.exe`) distributions. |
| Changes made by Soh | Format conversion to `.sohdict` v2 (`rules 15`, `1,391,662` entries, `109.6 MB`); duplicate entries merged; boundary penalties folded into the connection matrix; counter-segmentation and adnominal-to-prefix rules added; U+FF5E readings normalized to U+301C; fullwidth `？`/`！` POS mirrors, 316-entry Apache-2.0 `supplement.tsv`, `159,968` collision-safe non-redundant modern/domain and energy-guarded Tier-3 secondary-homophone / A-unit short-compound / proper-compound entries from Apache-2.0 `SudachiDict` (`20261015`), and `4,827` hiragana-indexed currency/math/arrow/unit symbols from Mozc OSS `symbol.tsv` merged; high-cost kana emoji entries appended; static `PairRanker` section (+705 KB, 22,234 pairs across 843 groups) and 2.6 KB System A POS-class table appended. |
| Naming | Mozc is not commercial Google Japanese Input and is not an officially supported Google product; SudachiDict is developed by Works Applications Co., Ltd. (and contributors). Do not describe Soh as based on or endorsed by Google, Mozc, Works Applications, or UniDic. |

### 1b. Supplementary modern & domain vocabulary: `SudachiDict` (`20261015`)

| | |
| --- | --- |
| What is used | `159,968` non-redundant, collision-safe modern Japanese nouns, technical/brand identifiers (`AI推論`, `AI駆動`, `SDGs`, `1on1`, `Web決済`, etc.), energy-guarded Tier-3 secondary homophones/readings, attested A-unit short lexical compounds (`増台`, `府省`, `容態`, `中食`, `内海`, etc.), and proper facility/place compounds extracted at build time from `small_lex.csv`, `core_lex.csv`, and `notcore_lex.csv` (`20261015`) into `system.sohdict`. Sudachi's tokenizer runtime and connection matrix are not used. |
| Upstream | https://github.com/WorksApplications/SudachiDict and raw CSV archives (`v1/20261015`) pinned with exact byte sizes and SHA-256 hashes in [`scripts/dictionary/sudachi-manifest.tsv`](scripts/dictionary/sudachi-manifest.tsv). |
| How it is obtained | `scripts/fetch-dictionary.sh` downloads the pinned `.zip` archives and notice files into gitignored `downloads/dict/sudachi/`, verifies archive and extracted CSV SHA-256 digests, and `scripts/build-dictionary.sh` imports them via `soh-dict from-mozc --sudachi-csv`. No third-party dictionary archive or CSV is committed to Git. |
| License terms, as read from upstream `LICENSE-2.0.txt` & `LEGAL` | **Apache License 2.0** (Copyright Works Applications Co., Ltd.), incorporating portions of **UniDic** (`small_lex.csv`, **BSD-3-Clause**, Copyright 2011–2013 The UniDic Consortium) and **NEologd** (`core_lex.csv` / `notcore_lex.csv`, **Apache License 2.0**, Copyright 2015–2019 Toshinori Sato, with upstream source acknowledgments reproduced verbatim in `sudachi-LEGAL`). Zero share-alike or copyleft terms. |
| Notices shipped with binaries | Verbatim `sudachi-LICENSE-2.0.txt` and `sudachi-LEGAL` staged in `target/dict/notices/` and verified by `macos/scripts/check.sh`, `linux/scripts/package-deb.sh`, and `windows/scripts/package-installer.ps1`. |

A build without fetched data still operates using Soh's small synthetic built-in dictionary (`crates/soh-core/data/builtin/`), which contains zero third-party entries.

---

## 2. Local language model weights: `Soh-LM v5`, `Soh-LM v4`, `Soh-LM v2`, `Soh-LM v1`, and `rinna/japanese-gpt2-xsmall`

### 2a-00. `v0.7.0` activation-covariance Null-Space model (`Soh-LM v5`, `soh-lm-v5+f75b8e8a0251`, 100% Apache-2.0)

| | |
| --- | --- |
| Artifact & digest | Primary `v0.7.0` LM (`scripts/lm/manifest-soh-lm-v5.tsv`, selectable via `scripts/build-lm.sh` / `--v5`, release tag `soh-lm-v5`): compiled `soh-lm-v5.sohlm` (`102,394,192` bytes, Q8\_0 `.sohlm` v2 Llama, 100.7M parameters, 49,152 Japanese-priority Unigram vocab, `score_scale=1.23`, SHA-256 `44cc40ece0bf714c971f4214fcaa8ff574ee234264310c7a94ff6055e8026dfd`) and full FP32 `model.safetensors` (`402,716,672` bytes, SHA-256 `46c309edfc2d3585e4f03da030169bdc5a31f3867ef385077099084b11b48e67`) reproducing `soh-lm-v5.sohlm` bit-for-bit via `scripts/build-lm.sh --v5 --from-fp32`. Prior to `soh-lm-v5` GitHub Release asset publication, `scripts/build-lm.sh --fetch` on clean CI runners falls back cleanly to verified `Soh-LM v4` / `Soh-LM v2` (`--v4` / `--v2`). |
| Base initialization | Activation-covariance Null-Space WiSE-FT (`r = 17` principal activation eigenvectors across `layers.0..11`, `beta_body = 0.67`, `gamma = 0.95`, `head_keep = 0.78`) anchored directly to `Soh-LM v4` / `Soh-LM v2` (initialized from `llm-jp/llm-jp-3-150m`, **Apache License 2.0**, LLM-jp / NII; verbatim `notices/llm-jp-3-Apache-2.0-LICENSE` retained in all distributions), locking all 11,661 SentencePiece `▁`-prefixed & raw Latin/ASCII/byte vocabulary rows to `Soh-LM v4`. |
| Offline distillation teachers | 4-teacher Pure-Base Product-of-Experts (**100% Apache-2.0**): `llm-jp/llm-jp-4-33b-base` (**Apache-2.0**), `llm-jp/llm-jp-3.1-13b` (**Apache-2.0**), `llm-jp/llm-jp-4-8b-base` (**Apache-2.0**), and `tokyotech-llm/Qwen3-Swallow-8B-CPT-v0.2` (**Apache-2.0**), distilled over `rules 15` 192-char paragraph-context shortlists and projected orthogonal to `Soh-LM v4`'s top-17 principal input activation directions per linear layer so everyday unigram calibration, `。`-boundary non-pollution, and 4-regime counterfactual typo margins remain intact. |
| Distillation corpora | 100% permissive non-Wikipedia sources (zero CC-BY-SA / NC / Wikipedia / eval-set overlap): FineWeb-2 Japanese & FineWeb-2 Edu Japanese (**ODC-By-1.0**), e-Gov Laws JP (**CC-BY-4.0**), Wikinews JP (**CC-BY-2.5**), and synthetic colloquial/homophone & 4-regime counterfactual typo/immunity anchors (**Apache-2.0**). |
| Notices shipped with binaries | Both `notices/llm-jp-3-Apache-2.0-LICENSE` (Apache-2.0) and `notices/soh-lm-v5-NOTICE.txt` (Soh-LM v5 provenance & attribution) are staged in `target/lm/notices/` and verified by `macos/scripts/check.sh`, `linux/scripts/package-deb.sh`, and `windows/scripts/package-installer.ps1`. |

### 2a-0. `v0.6.0` surgical decoder-matched model (`Soh-LM v4`, `soh-lm-v4+fef827e7b454`, 100% Apache-2.0, `--v4`)

| | |
| --- | --- |
| Artifact & digest | Primary `v0.6.0` LM (`scripts/lm/manifest-soh-lm-v4.tsv`, selectable via `scripts/build-lm.sh` / `--v4`, release tag `soh-lm-v4`): compiled `soh-lm-v4.sohlm` (`102,394,192` bytes, Q8\_0 `.sohlm` v2 Llama, 100.7M parameters, 49,152 Japanese-priority Unigram vocab, `score_scale=1.23`, SHA-256 `4900f749260137d730368006e14fbab83870ac32c8e8d34f8fa27e24ee971e90`) and full FP32 `model.safetensors` (`402,716,672` bytes, SHA-256 `465743226f3fc58fac8a61d39332b567d8648bd29c4174e8224a8f066b14b275`) reproducing `soh-lm-v4.sohlm` bit-for-bit via `scripts/build-lm.sh --v4 --from-fp32`. Prior to `soh-lm-v4` GitHub Release asset publication, `scripts/build-lm.sh --fetch` on clean CI runners falls back cleanly to verified `Soh-LM v2` (`--v2`). |
| Base initialization | Continual surgical & linearly mode-connected WiSE-FT distillation (`0.80` anchor + `0.20` 192-char contextual trajectory) directly from bit-exact `Soh-LM v2` (initialized from `llm-jp/llm-jp-3-150m`, **Apache License 2.0**, LLM-jp / NII; verbatim `notices/llm-jp-3-Apache-2.0-LICENSE` retained in all distributions), freezing all 9,478 ASCII and byte-fallback vocabulary rows bit-for-bit. |
| Offline distillation teachers | 4-teacher Pure-Base Product-of-Experts (**100% Apache-2.0**): `llm-jp/llm-jp-4-33b-base` (**Apache-2.0**), `llm-jp/llm-jp-3.1-13b` (**Apache-2.0**), `llm-jp/llm-jp-4-8b-base` (**Apache-2.0**), and `tokyotech-llm/Qwen3-Swallow-8B-CPT-v0.2` (**Apache-2.0**), combined via validation-selected regime-aware (`no_ctx` / `with_ctx`) simplex weights (`with_ctx` teacher oracle ceiling `82.80%`; selected after controlled ablations showed raw multilingual `Qwen/Qwen3-14B-Base` and instruct-derived `tokyotech-llm/Qwen3-Swallow-32B-CPT-v0.2` [`53.41%` `no_ctx` collapse] receive optimal weight `0.00`), paired with shared-prefix KV-cached teacher scoring (`3.81e-5` nat parity), Pareto-confidence `192`-char shortlist KL (`tau=1.5`), 4-regime counterfactual `v2` typo-margin anchoring, and token-level frozen-`v2` full-document forward KL. |
| Distillation corpora | 100% permissive non-Wikipedia sources (zero CC-BY-SA / NC / Wikipedia / eval-set overlap): FineWeb-2 Japanese & FineWeb-2 Edu Japanese (**ODC-By-1.0**), e-Gov Laws JP (**CC-BY-4.0**), Wikinews JP (**CC-BY-2.5**), and synthetic colloquial/homophone & 4-regime counterfactual typo/immunity anchors (**Apache-2.0**). |
| Notices shipped with binaries | Both `notices/llm-jp-3-Apache-2.0-LICENSE` (Apache-2.0) and `notices/soh-lm-v4-NOTICE.txt` (Soh-LM v4 provenance & attribution) are staged in `target/lm/notices/` and verified by `macos/scripts/check.sh`. |

### 2a. Published `v0.2.0`–`v0.5.0` model (`Soh-LM v2`, `soh-lm-v2+0fb3aae1ad8c`, 100% Apache-2.0, `--v2`)

| | |
| --- | --- |
| Artifact & digest | Primary public LM (`scripts/lm/manifest.tsv`, release tag `soh-lm-v2` on `https://github.com/elsoul/soh/releases/tag/soh-lm-v2`): compiled `soh-lm-v2.sohlm` (`102,394,192` bytes, Q8\_0 `.sohlm` v2 Llama, 100.7M parameters, 49,152 Japanese-priority Unigram vocab, `score_scale=1.19`, SHA-256 `27f137a588f3d3182fbcc0aeab0e437a3e5a33888a5bb16eb4b055a369cfbd8f`) and full FP32 `model.safetensors` (`402,716,704` bytes, SHA-256 `488b34d5b0fd32fab169be7df80ab8f3d5cba2365b992444623aa2a9eb51e776`) reproducing `soh-lm-v2.sohlm` bit-for-bit via `scripts/build-lm.sh --fetch --from-fp32`. |
| Base initialization | `llm-jp/llm-jp-3-150m` (**Apache License 2.0**, LLM-jp / NII; verbatim `notices/llm-jp-3-Apache-2.0-LICENSE` retained in all distributions). Upstream documents Japanese Wikipedia among pretraining corpora; Soh reports both external benchmarks and non-Wikipedia blind holdouts. |
| Offline distillation teachers | `llm-jp/llm-jp-4-8b-base` (**Apache-2.0**) and `tokyotech-llm/Qwen3-Swallow-8B-CPT-v0.2` (**Apache-2.0**), combined via `centered_logprob (0.5, 0.5)` ensemble over 80,000 train / 8,000 val reading-constrained shortlists. |
| Distillation corpora | 100% permissive sources (`108,902` deduplicated docs, zero CC-BY-SA / NC / Wikipedia / eval-set overlap): FineWeb-2 Japanese & FineWeb-2 Edu Japanese (**ODC-By-1.0**), synthetic colloquial & homophone corpus generated with `tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2` (**Apache-2.0**), e-Gov Laws JP (**CC-BY-4.0**), and Wikinews JP (**CC-BY-2.5**). Follow-up offline `Soh-LM v3.2`/`v3.3`/`v3.4` calibration ablations (`65,222` train / `4,360` val `K ≤ 32` `rules 14` shortlists) draw exclusively from the same non-Wikipedia permissive corpora (`ODC-By-1.0`, `CC-BY-4.0`, `CC-BY-2.5`) and are not bundled; `v0.6.0` promoted `Soh-LM v4` and `v0.7.0` promotes `Soh-LM v5` as the default shipping weight while retaining `Soh-LM v2` reproducibly via `--v2`. |
| Notices shipped with binaries | Both `notices/llm-jp-3-Apache-2.0-LICENSE` (Apache-2.0) and `notices/soh-lm-v2-NOTICE.txt` (Soh-LM v2 provenance & attribution) are staged in `target/lm/notices/` and bundled into macOS (`Soh.app` / `SohDev.app`), Linux (`ibus-engine-soh`), and Windows (`Soh-*-x64-setup.exe`) distributions. |

### 2b. Compact `v0.1.0` model (`Soh-LM v1`, `soh-lm-v1-phase-b-s1b-ens+2b15850df006`, `--v1`)

| | |
| --- | --- |
| Artifact & digest | Compact 39.2 MB LM (`scripts/lm/manifest-soh-lm-v1.tsv`, selectable via `scripts/build-lm.sh --fetch --v1`, release tag `soh-lm-v1` on `https://github.com/elsoul/soh/releases/tag/soh-lm-v1`): compiled `soh-lm-v1.sohlm` (`39,195,456` bytes, Q8\_0 `.sohlm` v1, SHA-256 `08d223ab76293daeac675edc154da9ffcbf8ad5b9ac51f77d6ef7bf4b3818972`) and full FP32 `model.safetensors` (`149,599,592` bytes, SHA-256 `7a057c7b39399e9ffb9387b76fc2fd525d903f048a8cb4edff438a90a46c3357`) reproducing `soh-lm-v1.sohlm` bit-for-bit via `scripts/build-lm.sh --fetch --v1 --from-fp32`. |
| Base initialization | `rinna/japanese-gpt2-xsmall` (MIT License; verbatim `notices/rinna-LICENSE` retained when bundled). |
| Offline distillation teachers | `llm-jp/llm-jp-4-8b-base` (**Apache-2.0**) and `tokyotech-llm/Qwen3-Swallow-8B-CPT-v0.2` (**Apache-2.0**), combined via `centered_logprob (0.5, 0.5)` ensemble over 80,000 train / 8,000 val reading-constrained shortlists. |
| Distillation corpora | Same 100% permissive non-Wikipedia corpora as `Soh-LM v2`. |
| Notices shipped with binaries | Both `notices/rinna-LICENSE` (MIT) and `notices/soh-lm-v1-NOTICE.txt` are staged in `target/lm/notices/` when built with `--v1`. |

### 2c. Legacy baseline (`v0.1.0-rinna`, `--baseline-rinna`): `rinna/japanese-gpt2-xsmall`

| | |
| --- | --- |
| What is used | Pretrained weights (`model.safetensors`, 37.40M trainable parameters) and SentencePiece Unigram vocabulary (`spiece.model`, 32,000 tokens), quantized offline by `scripts/lm/compile_sohlm.py` into `system.sohlm` (Q8\_0 per-row affine, 39.2 MB). |
| Upstream | https://huggingface.co/rinna/japanese-gpt2-xsmall at the revision pinned in [`scripts/lm/manifest-rinna-v0.1.0.tsv`](scripts/lm/manifest-rinna-v0.1.0.tsv) (`8e91527b3276e0565154935e84a08bf0137ed99f`). |
| License terms, as read from upstream model card | **MIT License** (Copyright rinna Co., Ltd.). |
| Training corpus disclosure | Upstream documents that `rinna/japanese-gpt2-xsmall` was pretrained on Japanese CC-100 and Japanese Wikipedia. Because `.sohlm` is decoupled from `soh-core`, model weights are independently replaceable without changing the engine. |
| Notices shipped with binaries | Upstream MIT license/model notice copied by `scripts/build-lm.sh --baseline-rinna` into `target/lm/notices/`. |

---

## 3. Optional Linux runtime math library: OpenBLAS

| | |
| --- | --- |
| What is used | Optional dynamic linkage to system `libopenblas` when compiling `soh-lm` with `--features cblas` on Linux x86_64. Pure zero-dependency x86_64 AVX2+FMA kernels are built in and require no third-party library. |
| License | **BSD-3-Clause** (bundled notice via OS package / `/usr/share/doc/libopenblas0/copyright`). |

---

## 4. External benchmark datasets (evaluation-only, never bundled)

- **`AJIMEE-Bench`** (`https://github.com/azooKey/AJIMEE-Bench`, `JWTD_v2/v1`, derived from Kyoto University Japanese Wikipedia Typo Dataset v2) carries **CC BY-SA 3.0**. It is **never committed or distributed** by Soh; users who wish to reproduce our Table 3 results download it locally into gitignored `downloads/` and run our Apache-2.0 evaluator (`crates/soh-lm/examples/eval_ajimee.rs`).

## Release verification checklist

- Re-verify upstream license texts at every pinned revision before tagging a release.
- Ensure verbatim notices for Apache-2.0, Mozc/IPAdic/Unicode CLDR (`mozc-LICENSE`, `mozc-src_data_dictionary_oss_README.txt`), SudachiDict/UniDic (`sudachi-LICENSE-2.0.txt`, `sudachi-LEGAL`), and the bundled LM (`llm-jp-3-Apache-2.0-LICENSE` + `soh-lm-v5-NOTICE.txt` for `Soh-LM v5`, `llm-jp-3-Apache-2.0-LICENSE` + `soh-lm-v4-NOTICE.txt` for `--v4`, `llm-jp-3-Apache-2.0-LICENSE` + `soh-lm-v2-NOTICE.txt` for `--v2`, or `rinna-LICENSE` + `soh-lm-v1-NOTICE.txt` for `--v1`) are installed and reachable by end users in `.dmg`/`.pkg`, `.deb`, and Windows `x64-setup.exe` packages.
- Have final commercial/distribution notice packaging reviewed by qualified counsel when needed.
