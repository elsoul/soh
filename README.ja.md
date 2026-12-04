# Soh（ソウ）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/soh-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/soh-hero-light.png">
  <img alt="Soh — 意図を読む、日本語入力。macOS・Linux対応。" src="assets/brand/soh-hero-light.png" width="100%">
</picture>

> **言語 / Language:** [English](README.md) | **日本語**  
> **Website:** https://soh.elsoul.nl &nbsp;·&nbsp; **ロードマップ:** [ROADMAP.md](ROADMAP.md) &nbsp;·&nbsp; **ライセンス:** [Apache-2.0](LICENSE)（[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）

**意図を読む、日本語入力。**  
単一のメモリ安全な Rust 変換コア（`#![forbid(unsafe_code)]`）、39.2 MB の超軽量ローカル言語モデル（Q8_0）、誤学習で他文脈を壊さない個人学習を統合した、**完全オフライン・オープンソースの日本語 IME**（**macOS Apple Silicon / InputMethodKit** ・ **Ubuntu 26.04 / IBus** 対応）。

---

## Soh の特長

1. **読みに 100% 忠実な Rust 辞書ラティス（ハルシネーション 0）**: 独自の Rust ラティスと軽量な形態統語フィルタ・ゼロ確保のベイズ同品詞異読プライアが、打った読みと厳密一致する上位 8 候補を約 `0.3 ms` で生成します。
2. **39.2 MB ローカル言語モデル（`Soh-LM v1`）による文脈選択**: 上位 8 候補を直前段落（最大 48 文字・英数切替を跨いで保持）ごと 1 本のプレフィックス木に束ねて端末内で 1 回推論。Apple Silicon で **15–19 ms**（x86_64 Linux で約 19–25 ms）、通信ゼロで文脈に合う変換を選びます。
3. **誤学習で壊れない、制御できる個人学習**: 明示的な候補選択のみを学習し、文脈依存ペアと単独語の分離＋複文節 LM サニティ拒否ガードにより他文脈への誤汚染を防止。メニューから **ON/OFF・直前の学習を 1 ステップ取消・全リセット** が可能です。

---

## プライバシーとセキュリティ設計

- **通信ゼロ・テレメトリゼロ・テキストログゼロ**: 毎ビルド時に静的バイナリ・シンボル監査（`macos/scripts/check.sh`、`linux/scripts/check.sh`）で検証。
- **アクセシビリティ権限・画面収録権限は不要**: 標準の IME テキスト入力 API のみを使用します。
- **セキュア入力欄の自動遮断**: パスワード欄では文脈参照・適応・LM 再順位付け・個人学習をすべて自動停止します。
- **端末内完結の個人学習**: ローカル専用ファイル（`0700` ディレクトリ / `0600` ファイル）のみに保存し、いつでも取消・消去できます。

---

## インストールとビルド

ビルド済みインストーラー（macOS Apple Silicon 用 `.pkg` / Ubuntu Linux 用 `.deb`）は [GitHub Releases](https://github.com/elsoul/soh/releases) および https://soh.elsoul.nl/download から入手できます。

### macOS（Apple Silicon / macOS 12+）

**ソースからビルドして現ユーザーへ導入**（`./scripts/build-lm.sh --fetch` は SHA-256 検証済みの **39.2 MB `Soh-LM v1`** を既定取得するため Python 不要；FP32 `safetensors` からの再ビルド検証は `--from-fp32`、旧 `v0.1.0` ベースライン再現は `--baseline-rinna`）：

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./macos/scripts/build.sh --release
./macos/scripts/check.sh && ./macos/scripts/test-host.sh
./macos/scripts/install.sh
```

導入後、**システム設定 → キーボード → テキスト入力 → 入力ソース → 編集… → + → 日本語** から **Soh** と **Soh 英数** を追加してください。

**配布用 `.pkg` インストーラーのビルド（`target/packages/Soh-0.1.0-arm64.pkg`）：**

```bash
./macos/scripts/package-pkg.sh
```

### Linux（Ubuntu 26.04 / IBus）

依存パッケージ（`sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev libopenblas-dev`）を導入後、ビルドしてインストールします：

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./linux/scripts/build.sh --cblas     # ゼロ依存 AVX2+FMA の場合は --cblas を省略
./linux/scripts/check.sh && ./linux/scripts/test-host.sh
sudo ./linux/scripts/install.sh
ibus write-cache && ibus restart
```

Ubuntu の **設定 → キーボード → 入力ソース → + → 日本語 → Soh** を追加してください。詳細は [linux/README.md](linux/README.md) と [docs/architecture/linux-ibus.md](docs/architecture/linux-ibus.md) を参照してください。

**配布用 `.deb` パッケージのビルド（`target/packages/soh-ibus_0.1.0_<arch>.deb`）：**

```bash
./linux/scripts/package-deb.sh
```

---

## ベンチマーク（再現可能）

以下はすべて**個人学習ゼロ基準**での実測値です。

### 外部公開ベンチマーク：[`AJIMEE-Bench`](https://github.com/azooKey/AJIMEE-Bench)（`JWTD_v2/v1`、200 件）

| システム／構成 | 総合 Acc@1 (200) | 無文脈 (100) | 左文脈あり (100) | MinCER (Micro) | コア遅延 (p50 / p95) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mozc（OSS CLI, `NO_HISTORY`） | 52.0% (104/200) | 59.0% | 45.0% | `0.0678` (`0.0569`) | — |
| Soh（辞書ラティス＋静的規則のみ） | 52.5% (105/200) | 55.0% | 50.0% | `0.0647` (`0.0541`) | `0.40 / 1.14 ms` |
| Soh `v0.1.0`（＋ 39.2 MB `rinna` LM） | 64.5% (129/200) | 72.0% | 57.0% | `0.0486` (`0.0391`) | `10.47 / 22.69 ms` |
| Soh `v0.1.0`（＋ 左文脈条件付け・フル） | 71.0% (142/200) | 72.0% | 70.0% | `0.0364` (`0.0339`) | `10.62 / 22.45 ms` |
| Soh `v0.2`（＋ 39.2 MB `Soh-LM v1`） | 67.0% (134/200) | **74.0%** | 60.0% | `0.0456` (`0.0370`) | `10.91 / 23.14 ms` |
| **Soh `v0.2`（＋ `Soh-LM v1` ＋ 左文脈・フル）** | **73.0% (146/200)** | **74.0%** | **72.0%** | **`0.0339` (`0.0315`)** | **`11.45 / 25.56 ms`** |

*Apple M2 Max（`VECLIB_MAXIMUM_THREADS=1`、60 ms 予算でタイムアウト 0、公式 `AJIMEE-Bench` `Acc@1` / `MinCER`）で計測。`Soh-LM v1` は `v0.1.0` と完全同一の 39.2 MB Q8_0 `.sohlm` v1 形式・同遅延（交互 A/B/A/B `Δp50 = +0.025 ms`）のまま、2 本の Apache-2.0 8B 教師（`llm-jp-4-8b-base` + `Qwen3-Swallow-8B-CPT-v0.2`）から許容ライセンス・非 Wikipedia・評価重複 0 のコーパスで蒸留した独自モデルです。`v0.1.0` 比で項目別 `MinCER` を `B3`（`8/1`, 符号検定 `p = 0.0391`）・`B2+B3-Ctx`（`8/1`, `p = 0.0391`、Mozc OSS 比で MinCER を **50.0% 半減**: `0.0678 → 0.0339`）の双方で有意削減し、Acc@1 も `+5 (+6/-1, p = 0.125)` / `+4 (+5/-1, p = 0.219)` 改善、全 5 ブラインドホールドアウトで 0 劣化を確認しています。初期化元の `rinna/japanese-gpt2-xsmall` に日本語 Wikipedia が含まれる点は引き続き明示し、同一器での蒸留純増および非 Wikipedia ブラインド評価と併記しています。`./scripts/build-lm.sh --fetch` は既定で **`Soh-LM v1`** を取得します（FP32 からの再ビルドは `--from-fp32`、旧 `v0.1.0` 再現は `--baseline-rinna`）。*

### 実機エンドツーエンド評価（786 件、Apple M2 Max、`v0.1.0` 基準）

- **総合 Top-1 精度（学習ゼロ）:** **97.8%（769/786）**（一般文・口語・作業文脈・誤文脈耐性の 5 評価セット総合；`Soh-LM v1` でもブラインド全 5 スイート完全一致・`Space p99 <= 19.9 ms` を独立検証済み）
- **アクティブ応答時間:** **15.4–18.8 ms** p50（Apple M2 Max）／ **19.1–25.1 ms** p50（AMD Ryzen 9 5950X / Ubuntu 26.04）
- **外部通信量:** **0 バイト**

---

## ロードマップ

Soh はユーザー価値の高い順に、ローカル macOS・Linux IME（`v0.1.0`）を起点として、2 教師蒸留 39.2 MB モデル **`Soh-LM v1`**（`v0.2`・独立検証 `SHIP_V1` 完了）、ローカル音声入力の N-best 再順位付け＆組み込み SDK（`v0.3`）、iOS キーボード（`v0.4+`）へと段階的に拡張します。

詳細は **[ROADMAP.md](ROADMAP.md)** を参照してください。

---

## ライセンス

Soh のソースコードは **[Apache License 2.0](LICENSE)**（[NOTICE](NOTICE) 参照）で公開しています。  
システム辞書データ（Mozc OSS, BSD-3-Clause）、ローカル LM 重み（`rinna/japanese-gpt2-xsmall` MIT ベース・`Soh-LM v1` Apache-2.0 蒸留重み）、任意 Linux OpenBLAS（BSD-3-Clause）はそれぞれ独立したライセンスと通知を保持しています（詳細は **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**）。
