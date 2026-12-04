# Soh（ソウ）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/soh-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/soh-hero-light.png">
  <img alt="Soh — 意図を読む、日本語入力。macOS・Linux対応。" src="assets/brand/soh-hero-light.png" width="100%">
</picture>

> **言語 / Language:** [English](README.md) | **日本語**  
> **Website:** https://soh.elsoul.nl &nbsp;·&nbsp; **ロードマップ:** [ROADMAP.md](ROADMAP.md) &nbsp;·&nbsp; **ライセンス:** [Apache-2.0](LICENSE)（[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）

**意図を読む、日本語入力。**  
単一のメモリ安全な Rust 変換コア（`#![forbid(unsafe_code)]`）、オンデバイス量子化ローカル言語モデル（`v0.2.x` 既定 **102.4 MB・100% Apache-2.0 `Soh-LM v2`**、軽量版 **39.2 MB `Soh-LM v1`** も `--v1` で選択可）、誤学習で他文脈を壊さない個人学習を統合した、**完全オフライン・オープンソースの日本語 IME**（**macOS Apple Silicon / InputMethodKit** ・ **Ubuntu 26.04 / IBus** 対応）。

---

## Soh の特長

1. **毎打鍵 `< 1 ms` ＋ 人間工学に基づく高速変換（80 ms コア予算）**: ローマ字→かな入力中は LM を一切呼ばず `< 1 ms` で追従。離散的な `Space` 変換は人間工学（HCI）の「即時応答」限界である **100 ms key-to-glass**（Miller 1968 / Card ら 1983 / Nielsen 1993 / Deber ら 2015）の内側に収まる **80 ms コア予算** で動作し、Apple Silicon で **約 11–21 ms**、Linux ゼロ依存 AVX2+FMA でも **アイドル時 25 ms（高負荷時 35 ms）** で完了します（超過時は即座に `< 1 ms` 辞書へフォールバック）。
2. **読みに 100% 忠実な Rust 辞書ラティス＋ゼロ遅延 `Top-8` 再結合（ハルシネーション 0）**: 独自の Rust ラティス（未知外来語カタカナノード込み）と軽量形態統語フィルタ、同品詞・品詞跨ぎ異読みガード、さらに追加推論ゼロの `Top-8` 単一文節再結合により、打った読みと厳密一致する自然な変換を出力します（正当な単語の禁止は行いません）。
3. **文脈を読むオンデバイス LM（`Soh-LM v1` / `v2`）＋ `Soh 英数` 活用のコツ**: 上位 8 候補を直前段落（最大 48 文字）ごと 1 本のプレフィックス木に束ねて通信ゼロで推論します。**英数入力に macOS 標準の ABC ではなく `Soh 英数` を使うと、直前に打った英語・コード文脈を保持したまま直後の日本語変換精度が上がります**（例: `main に追いついて`）。
4. **誤学習で壊れない、制御できる個人学習**: 明示的な候補選択のみを学習し、文脈依存ペアと単独語の分離＋複文節 LM サニティ拒否ガードにより他文脈への誤汚染を防止。メニューから **ON/OFF・直前の学習を 1 ステップ取消・全リセット** が可能です。

---

## プライバシーとセキュリティ設計

- **通信ゼロ・テレメトリゼロ・テキストログゼロ**: 毎ビルド時に静的バイナリ・シンボル監査（`macos/scripts/check.sh`、`linux/scripts/check.sh`）で検証。
- **アクセシビリティ権限・画面収録権限は不要**: 標準の IME テキスト入力 API のみを使用します。
- **セキュア入力欄の自動遮断**: パスワード欄では文脈参照・適応・LM 再順位付け・個人学習をすべて自動停止します。
- **端末内完結の個人学習**: ローカル専用ファイル（`0700` ディレクトリ / `0600` ファイル）のみに保存し、いつでも取消・消去できます。

---

## インストールとビルド

ビルド済みインストーラー（macOS Apple Silicon 用 **Apple Developer ID 署名・公証済み `.dmg` / `.pkg`** および Ubuntu Linux 用 **ゼロ依存 AVX2+FMA `.deb`**）は [GitHub Releases](https://github.com/elsoul/soh/releases) および https://soh.elsoul.nl/download から入手できます。

### macOS（Apple Silicon / macOS 12+）

**ソースからビルドして現ユーザーへ導入**（`./scripts/build-lm.sh --fetch` は SHA-256 検証済みの **102.4 MB・100% Apache-2.0 `Soh-LM v2`** を既定取得するため Python 不要；FP32 `safetensors` からのビット一致再ビルド検証は `--from-fp32`、軽量 39.2 MB 版は `--v1`、初期 `rinna` ベースライン再現は `--baseline-rinna`）：

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./macos/scripts/build.sh --release
./macos/scripts/check.sh && ./macos/scripts/test-host.sh
./macos/scripts/install.sh
```

導入後、**システム設定 → キーボード → テキスト入力 → 入力ソース → 編集… → + → 日本語** から **`Soh` と `Soh 英数` の両方** を追加してください。  
> **活用のコツ:** 英数字の入力に macOS の `ABC` ではなく **`Soh 英数`** を使うと、Soh 内の揮発バッファ（直前最大 48 文字）に英語・コード文脈がそのまま残るため、直後に続く日本語の変換精度がさらに上がります。

**配布用 `.pkg` / `.dmg` インストーラーのビルド（`target/packages/Soh-0.2.1-arm64.{pkg,dmg}`）：**

```bash
./macos/scripts/package-pkg.sh
./macos/scripts/package-dmg.sh
```

### Linux（Ubuntu 26.04 / IBus）

依存パッケージ（`sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev`）を導入後、ビルドしてインストールします：

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./linux/scripts/build.sh             # 既定: ゼロ依存 L1 タイル 3x4 AVX2+FMA 1T（OpenBLAS 利用時は --cblas）
./linux/scripts/check.sh && ./linux/scripts/test-host.sh
sudo ./linux/scripts/install.sh
ibus write-cache && ibus restart
```

Ubuntu の **設定 → キーボード → 入力ソース → + → 日本語 → Soh** を追加してください。詳細は [linux/README.md](linux/README.md) と [docs/architecture/linux-ibus.md](docs/architecture/linux-ibus.md) を参照してください。

**配布用 `.deb` パッケージのビルド（`target/packages/soh-ibus_0.2.1_<arch>.deb`）：**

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
| Soh `v0.1.0-rinna`（＋ 39.2 MB `rinna` LM） | 64.5% (129/200) | 72.0% | 57.0% | `0.0486` (`0.0391`) | `10.47 / 22.69 ms` |
| Soh `v0.1.0-rinna`（＋ 左文脈条件付け・フル） | 71.0% (142/200) | 72.0% | 70.0% | `0.0364` (`0.0339`) | `10.62 / 22.45 ms` |
| Soh `v0.1.0`（`Soh-LM v1` 39.2 MB, `+B3`） | 67.0% (134/200) | 74.0% | 60.0% | `0.0456` (`0.0370`) | `10.91 / 23.14 ms` |
| Soh `v0.1.0`（`Soh-LM v1` ＋ 左文脈・フル） | 73.0% (146/200) | 74.0% | 72.0% | `0.0339` (`0.0315`) | `11.45 / 25.56 ms` |
| Soh `v0.2.0`（`Soh-LM v2` 102.4 MB Apache-2.0, `+B3`） | 68.5% (137/200) | 76.0% | 61.0% | `0.0453` (`0.0365`) | `22.31 / 60.18 ms` |
| Soh `v0.2.0`（`Soh-LM v2` ＋ 左文脈・フル） | 75.0% (150/200) | 76.0% | 74.0% | `0.0330` (`0.0313`) | `25.03 / 62.12 ms` |
| Soh `v0.2.1`（`Soh-LM v2` ＋ ゼロ遅延デコーダ, `+B3`） | 71.0% (142/200) | **79.0%** | 63.0% | `0.0423` (`0.0327`) | `22.3 ms`* |
| **Soh `v0.2.1`（`Soh-LM v2` ＋ ゼロ遅延デコーダ・フル）** | **77.5% (155/200)** | **79.0%** | **76.0%** | **`0.0297` (`0.0271`)** | **`25.0 ms`*** |

*Apple M2 Max（`VECLIB_MAXIMUM_THREADS=1`、公式 `AJIMEE-Bench` `Acc@1` / `MinCER`）で計測（\*`v0.2.1` は `Soh-LM v2` 重みと厳格 `K=8` プレフィックス木を完全維持し理論追加遅延 `+0.00 ms` — M2 Max `measured` 610 件 `conv_p50 = 19.94 ms` / `p99 = 41.23 ms`、アイドル時 Linux Ryzen 9 5950X ゼロ依存 L1 タイル `3×4` AVX2+FMA 1T でも日常 51 文 `lm_p50 = 25.01 ms` / `p95 = 37.46 ms`・`0/51` タイムアウト）。**出荷版 `v0.2.1`** は **102.4 MB・100% Apache-2.0 `Soh-LM v2`** に未知外来語カタカナ格子ノード・ゼロ遅延 `Top-8` 単一文節再結合・文脈なし係数較正（`LM_RERANK_ALPHA = 280`）を加え、`AJIMEE-Bench` **77.5%（155/200, MinCER `0.0297`, 対 Mozc −56.2% [`+54/-3`, `p = 4.29e-13`], 対 `v0.2.0` `+5/-0` EM・項目別 MinCER `11/0` [`p = 9.77e-4`], 対 `Soh-LM v1` `+11/-2` EM [`p = 0.0225`], 左文脈純増 `+13/-0` [`p = 2.44e-4`]）**、未閲覧一般 `measured` **98.5%（601/610, ベース比 `+30`）**、独立ブラインド `work-context` **95.0%（38/40, `p = 0.0313` vs `B2`）**、誤文脈非汚染 **100%（30/30）** を達成しています。軽量 **39.2 MB `Soh-LM v1`（`--v1`）** も `11.45 ms` p50（73.0%, MinCER `0.0339`, 対 Mozc −50.0%）で引き続き利用可能です。なお `rinna`・`llm-jp-3-150m` いずれの初期重みも事前学習に日本語 Wikipedia を含むため、非 Wikipedia ブラインド評価と併記しています。*

### 実機エンドツーエンド評価（786 件、Apple M2 Max、`v0.1.0-rinna` 基準）

- **総合 Top-1 精度（学習ゼロ）:** **97.8%（769/786）**（一般文・口語・作業文脈・誤文脈耐性の 5 評価セット総合；`Soh-LM v1` でもブラインド全 5 スイート完全一致・`Space p99 <= 19.9 ms` を独立検証済み）
- **アクティブ応答時間:** **15.4–18.8 ms** p50（Apple M2 Max）／ **19.1–25.1 ms** p50（AMD Ryzen 9 5950X / Ubuntu 26.04）
- **外部通信量:** **0 バイト**

---

## ロードマップ

Soh はユーザー価値の高い順に、macOS `.pkg`・Ubuntu `.deb`・**`Soh-LM v1`**（39.2 MB）を含むローカル IME（`v0.1.0`）、100% Apache-2.0 の 102.4 MB Llama モデル **`Soh-LM v2`** と Apple 公証 `.dmg`/`.pkg`・ゼロ依存 AVX2 Ubuntu `.deb`（`v0.2.0`）およびゼロ遅延デコーダ改善（`v0.2.1` 出荷済み）を経て、ローカル音声入力の N-best 再順位付け＆組み込み SDK（`v0.3`）、iOS キーボード（`v0.4+`）へと段階的に拡張します。

詳細は **[ROADMAP.md](ROADMAP.md)** を参照してください。

---

## ライセンス

Soh のソースコードは **[Apache License 2.0](LICENSE)**（[NOTICE](NOTICE) 参照）で公開しています。  
システム辞書データ（Mozc OSS, BSD-3-Clause）、ローカル LM 重み（`Soh-LM v2` `llm-jp/llm-jp-3-150m` 由来 100% Apache-2.0；任意選択の `Soh-LM v1` Apache-2.0 ＋ `rinna/japanese-gpt2-xsmall` MIT）、任意 Linux OpenBLAS（BSD-3-Clause）はそれぞれ独立したライセンスと通知を保持しています（詳細は **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**）。
