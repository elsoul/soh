# Soh（ソウ）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/soh-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/soh-hero-light.png">
  <img alt="Soh — 意図を読む、日本語入力。macOS・Linux・Windows対応。" src="assets/brand/soh-hero-light.png" width="100%">
</picture>

> **言語 / Language:** [English](README.md) | **日本語**  
> **Website:** https://soh.elsoul.nl &nbsp;·&nbsp; **ロードマップ:** [ROADMAP.md](ROADMAP.md) &nbsp;·&nbsp; **ライセンス:** [Apache-2.0](LICENSE)（[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）

**意図を読む、日本語入力。**  
単一のメモリ安全な Rust 変換コア（`#![forbid(unsafe_code)]`）、オンデバイス量子化ローカル言語モデル（既定 **102.4 MB・100% Apache-2.0 `Soh-LM v2`**、軽量版 **39.2 MB `Soh-LM v1`** も `--v1` で選択可）、誤学習で他文脈を壊さない個人学習を統合した、**完全オフライン・オープンソースの日本語 IME**（**macOS Apple Silicon / InputMethodKit** ・ **Ubuntu 26.04 / IBus** ・ **Windows 10/11 x64 / TSF** 対応）。

---

## Soh の特長

1. **毎打鍵 `< 1 ms` ＋ 人間工学に基づく高速変換（80 ms コア予算）**: ローマ字→かな入力中は LM を一切呼ばず `< 1 ms` で追従。離散的な `Space` 変換は人間工学（HCI）の「即時応答」限界である **100 ms key-to-glass**（Miller 1968 / Card ら 1983 / Nielsen 1993 / Deber ら 2015）の内側に収まる **80 ms コア予算** で動作し、Apple Silicon で **約 11–21 ms**、Linux ゼロ依存マルチスレッド AVX2+FMA（`v0.3.2`、最大 4 スレッド）でも **アイドル時約 13.7 ms（16 スレッド飽和の高負荷時でも p50 23.5 ms / max 35.1 ms、タイムアウト 0）** で完了します（超過時は即座に `< 1 ms` 辞書へフォールバック）。
2. **読みに忠実な Rust 辞書ラティス＋ゼロ遅延 `Top-8` 再結合＋誤混入ローマ字子音の安全回復＋無句点文末の述語・名詞識別（`v0.3.0`）**: 独自の Rust ラティス（未知外来語カタカナノード込み）と軽量形態統語フィルタ、同品詞・品詞跨ぎ異読みガード、追加推論ゼロの `Top-8` 単一文節再結合により、通常かな入力では読みに 100% 忠実な変換を行います（正当な単語の禁止は行いません）。かな入力中にうっかり混入した孤立ローマ字子音（例: `tatoebaskonoyouni` → `たとえばsこのように` → **`例えばこのように`**、`kakuninshikmashita` → **`確認しました`**）は単一 `K ≤ 8` パスの **`Soh-LM v2` 反実仮想スロット判定**で安全に回復します（通常入力への追加遅延 `+0.00 ms`、誤打鍵救済 **38/40 [95.0%]**、意図的な 1 文字英字 `p値`/`c言語`/`t検定`/`x軸`/`このlサイズ`/`変数j` 等の保護 **42/42 [100.0%, 誤削除 0 件]**、元表記を常に第 2 候補へ保持・`Escape` 無損失復元）。さらに `v0.3.0` では、辞書接続コストに基づく**無句点文末・仮想句点判定**により、`Skeetと同じに使用` → **`Skeetと同じにしよう`**、`それに使用` → **`それにしよう`**、`テストを使用` → **`テストをしよう`** といった文末「しよう→使用」誤変換を `使用`/`仕様` を禁止せず単一パスで解消しました。
3. **文脈を読むオンデバイス LM（`Soh-LM v1` / `v2`）＋ `Soh 英数` の二重メリット**: 上位 8 候補を直前段落（最大 48 文字）ごと 1 本のプレフィックス木に束ねて通信ゼロで推論します。**英数入力に macOS 標準の ABC ではなく `Soh 英数` を使うと、直前の英語・コード文脈を保持して直後の日本語変換精度が上がるだけでなく（例: `main に追いついて`）、意図的な英字入力の誤補正除外も 100% 保証されます。**
4. **誤学習で壊れない、辞書外語・複合語対応の個人学習（`v0.3.1`）**: 明示的な候補選択のみを学習し、文脈依存ペアと単独語の分離＋複文節 LM サニティ拒否ガードにより他文脈への誤汚染を防止。`v0.3.1` では学習済みの辞書外語・複合語（造語・固有名詞・ビジネス語等）の動的ラティス注入・文節頭ボーナス対応・隣接 1 文字形態素のアトミック複合語学習に加え、同音競合のない独自 Apache-2.0 現代ビジネス・技術補助語彙を収録しました。メニューから **ON/OFF・直前の学習を 1 ステップ取消・全リセット** が可能です。

---

## プライバシーとセキュリティ設計

- **通信ゼロ・テレメトリゼロ・テキストログゼロ**: 毎ビルド時に静的バイナリ・シンボル／インポート監査（`macos/scripts/check.sh`、`linux/scripts/check.sh`、`windows/scripts/build.ps1`）で検証。
- **アクセシビリティ権限・画面収録権限は不要**: 標準の IME テキスト入力 API のみを使用します。
- **セキュア入力欄の自動遮断**: パスワード欄では文脈参照・適応・LM 再順位付け・個人学習をすべて自動停止します。
- **端末内完結の個人学習**: ローカル専用ファイル（`0700` ディレクトリ / `0600` ファイル）のみに保存し、いつでも取消・消去できます。

---

## インストールとビルド

ビルド済みインストーラー（macOS Apple Silicon 用 **Apple Developer ID 署名・公証済み `.dmg` / `.pkg`** および Ubuntu Linux 用 **ゼロ依存 AVX2+FMA `.deb`**；**Windows 10/11 x64 用公式署名 `.exe`** は Microsoft Azure Artifact Signing 審査完了次第追加）は [GitHub Releases](https://github.com/elsoul/soh/releases) および https://soh.elsoul.nl/download から入手できます。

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

**配布用 `.pkg` / `.dmg` インストーラーのビルド（`target/packages/Soh-0.3.7-arm64.{pkg,dmg}`）：**

```bash
./macos/scripts/package-pkg.sh
./macos/scripts/package-dmg.sh
```

### Linux（Ubuntu 26.04 / IBus）

依存パッケージ（`sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev`）を導入後、ビルドしてインストールします：

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./linux/scripts/build.sh             # 既定: ゼロ依存マルチスレッド 3x4 AVX2+FMA（最大 4T、OpenBLAS 利用時は --cblas）
./linux/scripts/check.sh && ./linux/scripts/test-host.sh
sudo ./linux/scripts/install.sh
ibus write-cache && ibus restart
```

Ubuntu の **設定 → キーボード → 入力ソース → + → 日本語 → Soh** を追加してください。詳細は [linux/README.md](linux/README.md) と [docs/architecture/linux-ibus.md](docs/architecture/linux-ibus.md) を参照してください。

**配布用 `.deb` パッケージのビルド（`target/packages/soh-ibus_0.3.7_<arch>.deb`）：**

```bash
./linux/scripts/package-deb.sh
```

### Windows 10/11（x64 / TSF）

> **公開状況（`v0.3.7`）:** Windows 10/11（x64）ネイティブ TSF 実装・CI 検証・HiDPI ブランドデザイン Inno Setup 梱包一式は `v0.3.7` に収録済みです。ビルド済みの **`ELSOUL LABO B.V.` 公式 Authenticode 署名版 `Soh-0.3.7-x64-setup.exe`** は Microsoft Azure Artifact Signing 審査完了次第 GitHub Release へ追加添付します（ソースからのローカルビルドは今すぐ利用可能です）。

公開後は [GitHub Releases](https://github.com/elsoul/soh/releases) から **`Soh-0.3.7-x64-setup.exe`** をダウンロードして実行するだけで導入できます（`soh_tsf.dll`、静的 CRT の `soh-server.exe`［VC++ 再頒布パッケージ不要］、`system.sohdict`、`Soh-LM v2` を同梱）。導入後は `Win + Space` で **日本語（Soh）** を選択してください。

**Windows x64 でのソースビルド＆パッケージング（MSVC Build Tools + Rust + Inno Setup 6）：**

```powershell
bash -lc "./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh && ./scripts/build-lm.sh --fetch"
pwsh -File windows/scripts/build.ps1
pwsh -File windows/scripts/package-installer.ps1 -Version 0.3.7
```

詳細は [windows/README.md](windows/README.md) と [docs/architecture/windows-tsf.md](docs/architecture/windows-tsf.md) を参照してください。

---

## ベンチマーク（再現可能）

以下はすべて**個人学習ゼロ基準**での実測値です。

### 外部公開ベンチマーク：[`AJIMEE-Bench`](https://github.com/azooKey/AJIMEE-Bench)（`JWTD_v2/v1`、200 件）

| システム／構成 | 総合 Acc@1 (200) | 無文脈 (100) | 左文脈あり (100) | MinCER (Micro) | コア遅延 (p50 / p95) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Anthy-Unicode `1.0.0.20260213`（OSS CLI・学習ゼロ） | 17.5% (35/200) | 20.0% | 15.0% | `0.1894` (`0.1649`) | — |
| `AzooKeyKanaKanjiConverter` `6da8174`（辞書単体・Zenzai OFF） | 45.5% (91/200) | 51.0% | 40.0% | `0.0765` (`0.0651`) | — |
| Mozc（OSS CLI, `NO_HISTORY`） | 52.0% (104/200) | 59.0% | 45.0% | `0.0678` (`0.0569`) | — |
| Soh（辞書ラティス＋静的規則のみ） | 52.5% (105/200) | 55.0% | 50.0% | `0.0647` (`0.0541`) | `0.40 / 1.14 ms` |
| Soh `v0.1.0-rinna`（＋ 39.2 MB `rinna` LM） | 64.5% (129/200) | 72.0% | 57.0% | `0.0486` (`0.0391`) | `10.47 / 22.69 ms` |
| Soh `v0.1.0-rinna`（＋ 左文脈条件付け・フル） | 71.0% (142/200) | 72.0% | 70.0% | `0.0364` (`0.0339`) | `10.62 / 22.45 ms` |
| Soh `v0.1.0`（`Soh-LM v1` 39.2 MB, `+B3`） | 67.0% (134/200) | 74.0% | 60.0% | `0.0456` (`0.0370`) | `10.91 / 23.14 ms` |
| Soh `v0.1.0`（`Soh-LM v1` ＋ 左文脈・フル） | 73.0% (146/200) | 74.0% | 72.0% | `0.0339` (`0.0315`) | `11.45 / 25.56 ms` |
| Soh `v0.2.0`（`Soh-LM v2` 102.4 MB Apache-2.0, `+B3`） | 68.5% (137/200) | 76.0% | 61.0% | `0.0453` (`0.0365`) | `22.31 / 60.18 ms` |
| Soh `v0.2.0`（`Soh-LM v2` ＋ 左文脈・フル） | 75.0% (150/200) | 76.0% | 74.0% | `0.0330` (`0.0313`) | `25.03 / 62.12 ms` |
| Soh `v0.2.1` / `v0.2.2`（`Soh-LM v2` ＋ ゼロ遅延デコーダ, `+B3`） | 71.0% (142/200) | **79.0%** | 63.0% | `0.0423` (`0.0327`) | `22.3 ms`* |
| Soh `v0.2.1` / `v0.2.2`（`Soh-LM v2` ＋ ゼロ遅延デコーダ・フル） | **77.5% (155/200)** | **79.0%** | **76.0%** | `0.0297` (`0.0271`) | `25.0 ms`* |
| **Soh `v0.3.0`–`v0.3.7`（`Soh-LM v2` ＋ 無句点文末識別・フル）** | **77.5% (155/200)** | **79.0%** | **76.0%** | **`0.0293` (`0.0268`)** | **`25.0 ms`*** |

> **同一 `AJIMEE-Bench`（`JWTD_v2/v1`、200 件）における外部一次文献の公開参考値（Micro CER = `sum(EditDistance) / sum(Length)` 対 Soh `2.68%` [`0.0268`]）:** 三輪・高橋（[言語処理学会年次大会 NLP2025 `P1-19`](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P1-19.pdf)・[さくらのナレッジ 2025](https://knowledge.sakura.ad.jp/42901/)）の報告値は `gpt-4o-mini`（`19.0%` Acc@1, Micro CER `21.8%`）、`Google 日本語入力`（CGI API 句読点分割・左文脈非対応: `54.0%`, `6.7%`）、`gpt-4o-2024-08-06` 1-shot クラウド LLM（`56.0%`, `7.7%`）、`Zenzai xsmall` 19.9 MB GPU CC BY-SA 4.0（`66.5%`, `4.6%`）、`Zenzai small` 72.3 MB GPU CC BY-SA 4.0 の推論回数制約 `L=1/2/3`（`69.5%` / `75.5%` / `77.0%`, Micro CER `3.9%` / `3.8%` / `3.3%`, M2 Pro GPU 平均 `4.2–5.8 ms/文字`）および反復無制限 `L=∞`（`80.0%`, `2.6%`, `6.0 ms/文字`, 日本語 Wikipedia 直接学習込み）、`gpt-4.5-preview` クラウド LLM（`80.5%`, `2.8%`）、237 MB GPU `Zenzai medium`（`86.5%`, `1.7%`）。また Elvez（[IXV-LM 2026](https://github.com/elvezjp/ixv-lm), 91.6M CC BY-SA 4.0）の自己報告値は `73.0%`（辞書のみ `64.5%`）。同一 Apple M2 Max 実測のペア比較で、`Soh v0.3.7` は `Anthy-Unicode`（`+122/-2`, 正確 McNemar `p = 7.29e-34`）・`AzooKeyKanaKanjiConverter` 辞書単体（`+68/-4`, `p = 4.62e-16`）・`Mozc OSS`（`+54/-3`, `p = 4.29e-13`）を 100% Apache-2.0・CPU 単一パス（文全体 `p50 ~25 ms` ≒ `1.1 ms/文字`、80 ms 上限、外部通信 0 B）で有意に上回ります。

*Apple M2 Max（`VECLIB_MAXIMUM_THREADS=1`、公式 `AJIMEE-Bench` `Acc@1` / `MinCER`）で計測（\*`v0.2.1`〜`v0.3.7` は通常かな入力で `Soh-LM v2` 重みと厳格 `K=8` プレフィックス木を完全維持し理論追加遅延 `+0.00 ms` — M2 Max `measured` 610 件 `conv_p50 = 19.94 ms` / `p99 = 41.23 ms`；Linux Ryzen 9 5950X では `v0.3.2` のゼロ依存 4 スレッド AVX2+FMA プールにより `bench_k8` が `44.66 ms` から **アイドル時 `13.65 ms` p50 / `20.28 ms` p95 / `21.03 ms` p99**、16 スレッド CPU 飽和時でも **`23.46 ms` p50 / `35.14 ms` max（タイムアウト `0/100`）** に短縮）。**`v0.3.7`** は 3 OS すべてのインストーラ UX を刷新し、macOS（144 DPI Retina ライト／ダーク専用 `.pkg` サイドバーバッジ、ダークモード白抜き崩れ・画像リンク切れゼロの `ja.lproj`/`en.lproj` ネイティブ多言語画面、および決定的 `.DS_Store` 配置付きの Retina ブランド背景 `.dmg`）、Windows（2x HiDPI Inno Setup ウィザードバナー・ライセンス画面・日英クイックスタート案内）、Ubuntu Linux（`appstreamcli` 検証済み多言語 AppStream MetaInfo XML `/usr/share/metainfo/nl.elsoul.soh.ibus.metainfo.xml` 同梱および `DEBIAN/control` 導入手順明記）に対応しました。**`v0.3.6`** は `soh-core` ランキングエンジン（`engine/{mod,lm_rerank,veto,stray}`）および `soh-lm` GEMM カーネル（`gemm/{mod,avx2}`）のモジュール分割、Linux/Windows 静的ゼロ通信シンボル／DLL 監査の強化、Linux IBus `.deb` 導入時の `/usr/share/soh` 最優先解決および壊れた／旧版 `.sohdict`・`.sohlm` を自動スキップする多段フォールバック（ホストハーネス `273/273`）、`向こう` vs `無効` の対人・連絡・移動共起拡充（`向こうにお願いすることある？`・`向こうに連絡する`・`向こうと調整する` 等、`21,456` ペア・警告 `0`）、ならびに英語文末ピリオド／Unicode 改行節抽出・節内語彙反復ストリップ・Stage 7 仮想句点＋異読み事前確率・`Shift+←/→` 文節伸縮（前後文節共起維持・変換中プレフィックス LM 左文脈伝播・切り離しかな数字抑制による助詞 `に→2` 化け防止）・孤立子音回復時の個人学習 OOV 注入＆5.5 nat LM 拒否権の境界不変条件統一を行いました。**`v0.3.5`** は個人学習ユニグラムに対する LM 健全性 veto を強化（`LM_UNIGRAM_OVERRIDE_VETO_NATS = 5.5` nats）し、単体で学習された無文脈ユニグラム（`よんで→呼んで`, `おく→置く`, `いきたい→生きたい`, `こうせき→鉱石`）が複数文節や未完結左文脈の自然な後続（`論文も読んでもらっておく？`・`進めていきたいです。`・`やっておく`・`大きな功績を残す`）を上書きする事故を防止しました。あわせて直前完結文による induction-head 反復を抑える現在節ストリップ再検証（`-2.0` nat 疑義ガード、`進めて生きたいです。進めて` + `いきたいです。`）を導入しつつ、単体無文脈の個人学習・明示的 `M4` ペア・OOV/揮発語・正当な同音語（`名前を呼んで`・`机に置く`・`自由に生きたい`）は完全保護しています。さらに `読む` 向けの現代開発ドキュメント共起（`コード`・`仕様書`・`設計書`・`ドキュメント`・`ログ`・`プロンプト`）を追加し、独立ブラインド `adversarial-context` **93.3%（28/30, 誤文脈非汚染 100% [30/30], Micro CER `0.0068`）** をはじめ、`work-context` **95.0%（38/40）**・`colloquial` **98.0%（49/50）**・`session-adaptation` **20/20**・`personal-learning` **20/20**・`AJIMEE-Bench` **77.5%（155/200, MinCER `0.0293`）** を完全維持しています。`v0.3.4` の現代開発・AI 補助語彙（`data/dictionary/supplement.tsv`、+107 語・計 159 語）＆ `起動`/`軌道` 共起調整、`v0.3.3` の 3 OS ホストセキュア入力・フォーカス遷移刷新、M4 個人学習安全化・有界 B2/LM 予算、`v0.3.2` の受動的 B2 単一語分断ガード・並列 AVX2+FMA、`v0.3.1` の辞書外語・複合語個人学習、`v0.3.0` の Windows TSF・無句点文末識別（`AJIMEE-Bench` **77.5% [155/200], MinCER `0.0293` [`Micro 0.0268`], 対 Mozc −56.8%**）、`v0.2.2` の誤混入ローマ字子音回復（`eval_stray_typo`: 誤打鍵救済 **38/40 [95.0%]**、意図的 1 文字英字保護 **42/42 [100.0%, 誤削除 0]**）を包含します。軽量 **39.2 MB `Soh-LM v1`（`--v1`）** も `11.45 ms` p50（73.0%, MinCER `0.0339`, 対 Mozc −50.0%）で引き続き利用可能です。なお `rinna`・`llm-jp-3-150m` いずれの初期重みも事前学習に日本語 Wikipedia を含むため、非 Wikipedia ブラインド評価と併記しています。*

### 実機エンドツーエンド評価（786 件、Apple M2 Max、`v0.1.0-rinna` 基準）

- **総合 Top-1 精度（学習ゼロ）:** **97.8%（769/786）**（開発可視 `cases-required` を除いた未閲覧＋盲検 4 セット 693 件でも **97.5%［676/693］**；`Soh-LM v1` でもブラインド全 5 スイート完全一致・`Space p99 <= 19.9 ms` を独立検証済み）
- **アクティブ E2E GUI 応答時間（`v0.1.0-rinna`）:** **15.4–18.8 ms** p50（Apple M2 Max アクティブ 4 セット、`cases-measured` は `23.4 ms`；Ubuntu 26.04 / AMD Ryzen 9 5950X の C ABI コア計測では 4 スレッド `Soh-LM v2` アイドル **`13.65 ms`** / 16T 飽和 **`23.46 ms`** p50、`Soh-LM v1` `19.12 ms` p50）
- **外部通信量:** **0 バイト**

---

## ロードマップ

Soh はユーザー価値の高い順に、macOS `.pkg`・Ubuntu `.deb`・**`Soh-LM v1`**（39.2 MB）を含むローカル IME（`v0.1.0`）、100% Apache-2.0 の 102.4 MB Llama モデル **`Soh-LM v2`** と Apple 公証 `.dmg`/`.pkg`・ゼロ依存 AVX2 Ubuntu `.deb`（`v0.2.0`）、ゼロ遅延デコーダ＆誤混入ローマ字子音回復（`v0.2.1`〜`v0.2.2`）、そして **Windows 10/11（x64）ネイティブ TSF IME・無句点文末識別（`v0.3.0`・3 OS 対応）** を経て、ローカル音声入力の N-best 再順位付け＆組み込み SDK（`v0.4`）、iOS キーボード（`v0.5+`）へと段階的に拡張します。

詳細は **[ROADMAP.md](ROADMAP.md)** を参照してください。

---

## ライセンス

Soh のソースコードは **[Apache License 2.0](LICENSE)**（[NOTICE](NOTICE) 参照）で公開しています。  
システム辞書データ（Mozc OSS, BSD-3-Clause）、ローカル LM 重み（`Soh-LM v2` `llm-jp/llm-jp-3-150m` 由来 100% Apache-2.0；任意選択の `Soh-LM v1` Apache-2.0 ＋ `rinna/japanese-gpt2-xsmall` MIT）、任意 Linux OpenBLAS（BSD-3-Clause）はそれぞれ独立したライセンスと通知を保持しています（詳細は **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**）。
