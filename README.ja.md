# Soh（ソウ）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/soh-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/soh-hero-light.png">
  <img alt="Soh — 意図を読む、日本語入力。macOS・Linux・Windows対応。" src="assets/brand/soh-hero-light.png" width="100%">
</picture>

> **言語 / Language:** [English](README.md) | **日本語**  
> **Website:** https://soh.elsoul.nl &nbsp;·&nbsp; **ロードマップ:** [ROADMAP.md](ROADMAP.md) &nbsp;·&nbsp; **ライセンス:** [Apache-2.0](LICENSE)（[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）

**意図を読む、日本語入力。**  
単一のメモリ安全な Rust 変換コア（`#![forbid(unsafe_code)]`）、`1,391,662` エントリの読み厳密一致辞書（`rules 15`）、オンデバイス量子化ローカル言語モデル（既定 **102.4 MB・100% Apache-2.0 `Soh-LM v5`**、軽量版 **39.2 MB `Soh-LM v1`** も `--v1` で選択可）、誤学習で他文脈を壊さない個人学習を統合した、**完全オフライン・オープンソースの日本語 IME**（**macOS Apple Silicon / InputMethodKit** ・ **Ubuntu 26.04 / IBus** ・ **Windows 10/11 x64 / TSF** 対応）。

---

## Soh の特長（`v0.8.3`）

1. **公開ベンチマーク [`AJIMEE-Bench`](https://github.com/azooKey/AJIMEE-Bench) で全公開システム中 1 位の変換精度・最小文字誤り率を純 CPU・100% Apache-2.0 で達成**:
   - 個人学習ゼロ基準で **`Acc@1 87.0%`（`174/200`；無文脈 `91.0%`、左文脈あり `83.0%`；`+B3` 無文脈 `80.5%`［`161/200`］）**・**`Micro CER 1.39%`（`MinCER 0.0136`、Mozc OSS 比 `−79.9%`）** に到達し、再現 OSS エンジン群（`17.5%–52.0%`）、Google CGI API（`54.0%`）、クラウド `GPT-4o`（`56.0%`）・`gpt-4.5-preview`（`80.5%`, `2.8%` CER）、GPU `Zenzai small L=∞`（`80.0%`, `2.6%` CER）、さらに `237.2 MB` Wikipedia 直接学習 GPU `Zenzai medium`（`86.5%`, `1.7%` CER）を **`< 44%` のモデル容量・純 CPU 推論のまま完全一致率・文字誤り率（相対 `−18.2%`）の両指標で凌駕**。
   - 実機 macOS GUI 比較（`SohGuiBench` 786 件・2,358 変換）でも商用 Google 日本語入力（`77.9% → 97.8%`, `p = 1.23e-43`）と Apple ことえり（`90.2% → 97.8%`, `p = 3.16e-12`）を大幅に上回り、未知一般文 `measured` **`98.7%`（`602/610`）**・基本文法 `required` **`100%`（`98/98`、タイムアウト `0`）** を維持します。
2. **毎打鍵 `< 1 ms` ＋ 人間工学に基づく `80 ms` マルチスレッド SIMD 高速変換**:
   - ローマ字→かな入力中は LM を一切呼ばず `< 1 ms` で追従。
   - `Space` 変換は日常文（実効 20 文字以下）を人間工学の即時応答閾値（100 ms key-to-glass）の内側に収まる **80 ms コア予算**（長文段落では長さに応じ最大 `900 ms` まで自動拡張）で実行し、Apple Silicon（2 ワーカー P コア `TASK_FOREGROUND_APPLICATION` + `QOS_CLASS_USER_INTERACTIVE` ＋ `aarch64` NEON / Apple `Accelerate` AMX）で **`conv_p50` 約 `10.8–11.7 ms`（`vm.loadavg = 14.3–17.9` 高負荷時もタイムアウト `0/840`・`lm_p99 42.7 ms`）**、Linux / Windows のゼロ依存マルチスレッド `x86_64` AVX2+FMA・`aarch64` NEON でも **`13.3–15.4 ms` p50（`loadavg = 13.0` 高負荷時もタイムアウト `0/820`）** で完了（超過時は `< 1 ms` 辞書へ即時フォールバック）。
   - `soh-core` の `#![forbid(unsafe_code)]` を厳格維持したまま macOS / Linux / Windows 3 OS すべてで辞書・モデルをゼロコピー読み取り専用 `mmap`（`PROT_READ` / `PAGE_READONLY`・クリーン PTE 事前ウォーム・失敗時ヒープ自動フォールバック）で OS ページキャッシュ共有し、ノード主導の動的ウォーム `PrefixKvCache`（`256 → 1,536` ノード）と組み合わせることで、常駐 Dirty RAM を **`294 MiB` から macOS `47.4 MiB`（`−83.9%`）・Linux `30.7 MiB`（`−89.6%`）** へ大幅削減しています。
3. **ハルシネーションゼロの読み厳密一致ラティス（`rules 15`）＋ 一元化 `ScoringContext` 多段 `K ≤ 40 → 28 → 24` プレフィックス木ビーム**:
   - 正当な語の禁止ゼロのまま `1,391,662` エントリ（Mozc OSS ＋ 衝突安全・境界エネルギー保護付き `SudachiDict 20261015` Tier-1/2/3 語彙 `159,968` 語［A 単位短複合語 `12,955` 語・`AJIMEE-Bench` 辞書 DP Recall `99.0%` 含む］＋ 通貨・矢印・数学記号 `4,827` 件［`€`, `→`, `±` を絵文字より上位提示］＋ Apache-2.0 補助語彙 `316` 語 ＋ `PairRanker` 共起 `843` 組 / `22,234` ペア［確定境界跨ぎの直接連接複合名詞共起 `フランクフルトリージョン｜増台` および文法表駆動の単一 ASCII 識別子跨ぎ接頭辞橋渡し `旧SWQoS 退役` 等を含む］）を統合。
   - `BOS`/`EOS` 境界接続を折り込んだゲージ不変 CRF 名詞（`POS 12`）・単漢字固有名詞（`POS 13`）事前分布、単語境界跨ぎ複合語を列挙する 2 状態前後向き DP、非重複スパン接合、木辺重複排除＋CSR タイルバケット、共有接頭辞の Final Norm / `lm_head` スキップと RAII 変換スコープ `256 → 1,536` ノード KV+LSE キャッシュ（`Drop` 時に即時ゼロ化、変換間保持 `0 B`）、および無句点文末の仮想句点識別（`Skeetと同じにしよう` 対 `使用`、`状況下`・`スポーツ化` 保護）を備えます。
4. **192 文字段落文脈 ＋ `Soh 英数` 連携 ＋ 反実仮想タイポ自動救済**:
   - **`Soh-LM v5`**（活性共分散 rank-`17` Null-Space 4 教師 `33B+13.7B+2×8B` Pure-Base PoE 蒸留 Llama）が直前段落の最大 `192` 文字を参照。**英数入力に `Soh 英数`（Direct モード）を使うことで直前の英語・コード文脈（`main に追いついて` 等）が保持**される一方、前文からの古い話題引きずりは受動 `B2` 前節ガードで遮断（ブラインド誤文脈非汚染 **`100%` [`30/30`]**）。
   - 打鍵中の孤立子音混入（`tatoebaskonoyouni` → **`例えばこのように`**）、母音＋子音逆順タイポ（`...imasuak` / `あk` → **`…いますか`**）、およびローマ字 `n` / `nn` 抜けタイポ（`unyou` → **`運用`**、`shikenunyou` → **`試験運用`**、`annai` → **`案内`**、`gamenni` → **`画面に`**）を打鍵履歴ベースの反実仮想スロット＆連続ノイズチャネル判定で自動救済（通常かな入力・再変換 `+0.00 ms`、孤立子音・逆順救済 **`58/60 = 96.7%`**［逆順 **`20/20`**］、意図的 1 文字英字・感動詞 `p値`/`c言語`/`t検定`/`あっk` 保護 **`52/52 = 100.0%`［誤変換 `0`］**、実在語衝突時の第 1 候補保護＋候補メニュー補完、第 2 候補元表記保持と `M3`/`M4` 適応優先・誤読非学習）。
5. **誤学習で壊れない、制御可能な個人学習（`M4`）**:
   - 明示的な候補選択のみを学習し、`(直前語, 読み) -> 表記` の文脈ペアと単独語を厳密分離。辞書外語・複合語の動的ラティス注入（活用文節スライスや `れビュワー` 等の混入キメラを自動ブロック）と `5.5` nat 節認識 LM サニティ拒否ガードにより他文脈への誤汚染を防ぎ（ブラインド学習・適応スイート **`20/20` & `20/20`**）、3 OS すべてのメニューから **ON/OFF・直前 1 件取消・全リセット** が可能です。

---

## プライバシーとセキュリティ保証

- **通信ゼロ・テレメトリゼロ・テキストログゼロ**: 毎ビルド時に静的バイナリ・シンボル／DLL インポート監査（`macos/scripts/check.sh`, `linux/scripts/check.sh`, `windows/scripts/build.ps1`）で機械的に検証。
- **アクセシビリティ権限・画面収録権限は一切不要**: 標準の IME テキスト入力 API（変換開始時の直前最大 `256` UTF-16 文字のみ）を使用します。
- **セキュア入力欄の自動遮断**: パスワード・PIN 等の保護入力欄では周囲文脈参照・適応・LM 再順位付け・個人学習を 3 OS すべてで自動停止します。
- **端末内完結の個人学習**: ローカル専用ファイル（`0700` ディレクトリ / `0600` ファイルまたは同一ユーザー SID DACL）のみに保存し、いつでも即座に取消・全消去できます。

---

## インストールとビルド

**ワンクリック初期設定ウィザード付き**のビルド済みインストーラー（macOS Apple Silicon 用 **Apple Developer ID 署名・公証済み `.dmg` / `.pkg`［`Soh かんたん初期設定` 自動起動］**、Ubuntu Linux 用 **ゼロ依存 AVX2+FMA `.deb`［`Soh かんたん初期設定` / `soh-setup --yes` 同梱］**、および完了画面で既定 IME まで自動切り替え可能な **Windows 10/11 x64 用 `.exe`**［Microsoft Azure Artifact Signing 審査完了次第添付］）は [GitHub Releases](https://github.com/elsoul/soh/releases) および https://soh.elsoul.nl/download から入手できます。

### 方法 A：AI エージェントにコピペで一発インストール（Claude Code / Cowork / Antigravity / Cursor / Codex）

お使いの AI エージェントに以下のプロンプトをそのまま貼り付けるだけで、OS 判定・SHA-256 検証・インストール・入力ソースの有効化まで全自動で完了します：

```text
このパソコンに完全オンデバイス日本語IME「Soh」（https://github.com/elsoul/soh/releases/latest）をインストールして、すぐ日本語入力できる状態まで設定してください：
1. この端末の OS とアーキテクチャ（macOS Apple Silicon arm64 / Ubuntu・Debian Linux x86_64 / Windows 10・11 x64）を判定してください。
2. https://github.com/elsoul/soh/releases/latest から該当 OS の最新インストーラと .sha256 チェックサムファイルを取得し、必ず実行前に SHA-256 ハッシュの一致を検証してください。
3. インストールと入力ソースの有効化を実行してください：
   - macOS (arm64): `sudo installer -pkg Soh-*-arm64.pkg -target /` を実行後、`"/Library/Input Methods/Soh.app/Contents/Helpers/Soh Setup.app/Contents/MacOS/SohSetup" --activate` を実行（macOS の初回確認でキーボード設定が開いた場合は「日本語 → Soh / Soh 英数」の追加を案内）。
   - Ubuntu / Debian (x86_64): `sudo apt install -y ./soh-ibus_*_amd64.deb` を実行後、通常ユーザー（sudo なし）で `soh-setup --yes` を実行。
   - Windows 10/11 (x64): `.\Soh-*-x64-setup.exe /VERYSILENT /NORESTART` を実行。
4. 有効化の状態を確認し、入力切り替えのショートカットを教えてください。
```

### 方法 B：GUI インストーラー＋かんたん初期設定ウィザード（またはソースビルド）

#### macOS（Apple Silicon / macOS 12+）

`Soh-0.8.3-arm64.dmg` 内の **`Install Soh.pkg`** をダブルクリックすると、旧版からの上書き時も個人学習データを保持したまま更新され、完了と同時に **`Soh かんたん初期設定` ウィザード**が自動起動します。導入済み環境では `./scripts/upgrade-soh.sh --install`（SHA-256・Apple Team ID `WQKVF95A8W` 公証・導入前ゼロ通信バイナリ監査の 3 層検証、詳細は [docs/architecture/secure-updates.md](docs/architecture/secure-updates.md)）でも更新できます。

**ソースからのビルドと導入**（`./scripts/build-lm.sh --fetch` は SHA-256 検証済みの **102.4 MB・100% Apache-2.0 `Soh-LM v5`** を既定取得［`soh-lm-v5` タグ公開前は `Soh-LM v4` / `Soh-LM v2` へ自動フォールバック］するため Python 不要；FP32 `safetensors` からのビット一致再ビルド検証は `--from-fp32`、`Soh-LM v4` は `--v4`、`Soh-LM v2` は `--v2`、軽量 39.2 MB 版は `--v1`、初期 `rinna` ベースラインは `--baseline-rinna`）：

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./macos/scripts/build.sh --release
./macos/scripts/check.sh && ./macos/scripts/test-host.sh
./macos/scripts/install.sh
```

導入後、**システム設定 → キーボード → テキスト入力 → 入力ソース → 編集… → + → 日本語** から **`Soh` と `Soh 英数` の両方** を追加してください。
公開済みの v0.8.3 は Apple Silicon 専用です。ソースからは Apple Silicon 搭載 Mac で Intel Mac と Apple Silicon の両方に対応する配布物（macOS 12 以降、`target/packages/Soh-<version>-universal.{pkg,dmg}`）を生成できます。

```bash
# macOS 12 対応にはフル版 Xcode を使用します。Intel 互換ライブラリを含まない
# Command Line Tools では export SOH_INTEL_MIN=14.0 で Intel 版のみ 14 以降になります。
rustup target add aarch64-apple-darwin x86_64-apple-darwin
./macos/scripts/package-pkg.sh
./macos/scripts/package-dmg.sh
```

#### Linux（Ubuntu 26.04 / IBus）

`soh-ibus_0.8.3_amd64.deb` の導入後、アプリ一覧の **「Soh かんたん初期設定」** を開くか、通常ユーザーで `soh-setup --yes` を実行するだけで有効化が完了します。ソースビルド手順（`sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev`）：

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./linux/scripts/build.sh             # 既定: ゼロ依存マルチスレッド 3x4 AVX2+FMA（最大 4T、OpenBLAS 利用時は --cblas）
./linux/scripts/check.sh && ./linux/scripts/test-host.sh
sudo ./linux/scripts/install.sh
soh-setup --yes
```

詳細は [linux/README.md](linux/README.md) と [docs/architecture/linux-ibus.md](docs/architecture/linux-ibus.md) を参照（`.deb` 生成は `./linux/scripts/package-deb.sh`）。

#### Windows 10/11（x64 / TSF）

> **公開状況（`v0.8.3`）:** Windows 10/11（x64）ネイティブ TSF 実装・CI 検証・HiDPI Inno Setup 梱包・完了画面でのワンクリック既定 IME 切り替え（`ActivateSohImeW`）一式は `v0.8.3` に収録済みです。ビルド済みの **`ELSOUL LABO B.V.` 公式 Authenticode 署名版 `Soh-0.8.3-x64-setup.exe`** は Microsoft Azure Artifact Signing 審査完了次第 GitHub Release へ添付します（ソースからのローカルビルドは今すぐ利用可能です）。

```powershell
bash -lc "./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh && ./scripts/build-lm.sh --fetch"
pwsh -File windows/scripts/build.ps1
pwsh -File windows/scripts/package-installer.ps1 -Version 0.8.3
```

詳細は [windows/README.md](windows/README.md) と [docs/architecture/windows-tsf.md](docs/architecture/windows-tsf.md) を参照してください。

---

## ベンチマーク（再現可能）

以下の変換精度はすべて**個人学習ゼロ基準**での実測値です。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/soh-progression-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks/soh-progression-light.png">
  <img alt="Soh v0.1.0 から v0.8.3 までの段階的精度・MinCER 推移プロット（102.4 MB 以下 / 80 ms CPU 予算内）" src="assets/benchmarks/soh-progression-light.png" width="100%">
</picture>

### 1. 外部公開ベンチマーク：[`AJIMEE-Bench`](https://github.com/azooKey/AJIMEE-Bench)（`JWTD_v2/v1`、200 件）

| システム／マイルストーン | ライセンス・推論形態 | 総合 Acc@1 (200) | 無文脈 (100) | 左文脈あり (100) | MinCER (`Micro CER`) | コア遅延 (p50 / p95) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Anthy-Unicode `1.0.0.20260213` | LGPL/GPL · CPU CLI | 17.5% (35/200) | 20.0% | 15.0% | `0.1894` (`16.49%`) | — |
| `AzooKeyKanaKanjiConverter` `6da8174` | MIT/Apache · 辞書単体 | 45.5% (91/200) | 51.0% | 40.0% | `0.0765` (`6.51%`) | — |
| Mozc（`add20269`, `NO_HISTORY`） | BSD-3 · CPU CLI | 52.0% (104/200) | 59.0% | 45.0% | `0.0678` (`5.69%`) | — |
| Soh 静的のみ（`B0+P+SysA`） | BSD-3/Apache · CPU | 52.5% (105/200) | 55.0% | 50.0% | `0.0647` (`5.41%`) | `0.40 / 1.14 ms` |
| Soh `v0.1.0-rinna`（39.2 MB・フル） | MIT · CPU `K=8` | 71.0% (142/200) | 72.0% | 70.0% | `0.0364` (`3.39%`) | `10.62 / 22.45 ms` |
| Soh `v0.1.0`（`Soh-LM v1` 39.2 MB・フル） | Apache+MIT · CPU `K=8` | 73.0% (146/200) | 74.0% | 72.0% | `0.0339` (`3.15%`) | `11.45 / 25.56 ms` |
| Soh `v0.2.0`（`Soh-LM v2` 102.4 MB・フル） | 100% Apache-2.0 · CPU `K=8` | 75.0% (150/200) | 76.0% | 74.0% | `0.0330` (`3.13%`) | `25.03 / 62.12 ms` |
| Soh `v0.3.7`（＋ 外来カタカナ・再結合・仮想 `。`） | 100% Apache-2.0 · CPU `K≤8` | 77.5% (155/200) | 79.0% | 76.0% | `0.0293` (`2.68%`) | `25.0 ms` p50 |
| Soh `v0.4.0`（＋ 多様 `K≤13` 木デコーダ, `v2`） | 100% Apache-2.0 · CPU `K≤13` | 80.5% (161/200) | 85.0% | 76.0% | `0.0265` (`2.31%`) | `28.78 / 59.13 ms` |
| Soh `v0.5.0`（＋ ゲージ CRF ＆ 2 段階ビーム, `v2`） | 100% Apache-2.0 · CPU `K≤16/9` | 83.5% (167/200) | 86.0% | 81.0% | `0.0177` (`1.93%`) | `42.41 / 65.85 ms` |
| Soh `v0.6.0`（`Soh-LM v2` ＋ `K≤40/28/24` ビーム） | 100% Apache-2.0 · CPU Beam | 86.0% (172/200) | 89.0% | 83.0% | `0.0148` (`1.51%`) | `63.12 / 283.65 ms` |
| Soh `v0.6.0`（`Soh-LM v4` 33B-PoE ＋ `rules 14`） | 100% Apache-2.0 · CPU Beam | 86.5% (173/200) | 90.0% | 83.0% | `0.0138` (`1.46%`) | `58.18 / 244.02 ms` |
| Soh `v0.8.3`（`Soh-LM v5` ＋ `rules 15`, `+B3` 無文脈） | 100% Apache-2.0 · CPU Beam | 80.5% (161/200) | **91.0%** | 70.0% | `0.0289` (`2.07%`) | `54.6 / 220.3 ms` |
| **Soh `v0.8.3`（`Soh-LM v5` 102.4 MB ＋ `rules 15`・フル）** | **100% Apache-2.0 · CPU Beam** | **87.0% (174/200)** | **91.0%** | **83.0%** | **`0.0136` (`1.39%`)** | **`57.4 / 225.7 ms`** |

> **同一 `AJIMEE-Bench`（`JWTD_v2/v1`、200 件、`Micro CER = sum(EditDistance) / sum(Length)`）における外部公開システムとの比較:**  
> 三輪・高橋（[NLP2025 `P1-19`](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P1-19.pdf)・[さくらのナレッジ 2025](https://knowledge.sakura.ad.jp/42901/)）の報告値は `gpt-4o-mini`（`19.0%` Acc@1, `21.8%` Micro CER）、`Google 日本語入力` Web CGI API（`54.0%`, `6.7%`）、`gpt-4o-2024-08-06`（`56.0%`, `7.7%`）、`Zenzai xsmall` 19.9 MB GPU CC BY-SA 4.0（`66.5%`, `4.6%`）、`Zenzai small` 72.3 MB GPU CC BY-SA 4.0（`L=1/2/3`: `69.5% / 75.5% / 77.0%`, `3.9–3.3%` CER；反復無制限 `L=∞`: `80.0%`, `2.6%` CER, `6.0 ms/文字`, 日本語 Wikipedia 直接学習込み）、クラウド `gpt-4.5-preview`（`80.5%`, `2.8%`）、`237.2 MB` GPU `Zenzai medium L=∞`（`86.5%`, `1.7%` CER）。Elvez（[IXV-LM 2026](https://github.com/elvezjp/ixv-lm), 91.6M CC BY-SA 4.0）の自己報告値は `73.0%`。  
> **100% Apache-2.0・純 CPU 推論・通信 `0 B`・蒸留データへの Wikipedia 混入ゼロ**の条件下で、**`Soh v0.8.3`**（`102.4 MB` `Soh-LM v5` ＋ `rules 15`）は **`Acc@1 87.0%`（`174/200`、95% CI `81.6–91.0%`；無文脈 `91.0%`［`0.0108`］・左文脈 `83.0%`［`0.0163`］；`+B3` `80.5%`［`161/200`］）**・**`Micro CER 1.39%`（`MinCER 0.0136`、Mozc OSS 比 `−79.9%`）** に到達し、**`237.2 MB` GPU `Zenzai medium`（`86.5%`, `1.7%` CER；相対 `−18.2%` CER）を `< 44%` のモデル容量で完全一致率・文字誤り率の双方で上回り、公開全評価システム中の単独 1 位**を記録しています（`n = 200` の二項信頼区間、Apache-2.0 CPU ラティス推論と CC BY-SA 4.0 GPU 生成推論の前提条件差、および初期事前学習モデルの Wikipedia 含有を明記）。

### 2. 非退行・タイポ保護・ブラインド検証ゲート一覧（`v0.8.3`, `Soh-LM v5`）

| 評価スイート（`C ABI v6`, Apple M2 Max ＆ Linux x86\_64） | `v0.8.3` 実測値 | 検証済み不変条件 |
| --- | ---: | --- |
| `required` 基本文法回帰ゲート（`n = 98`） | **`98/98` (`100.0%`)** | LM タイムアウト `0`、アイドル `conv_p50` 約 `11.7 ms` |
| `measured` 未知一般日本語（`n = 610`） | **`602/610` (`98.7%`)** | 静的ベース（`572/610`）比 `+31/-1`、`loadavg = 11–13` 高負荷時もタイムアウト `0` |
| 実機常駐 Dirty RAM（`phys_footprint` / `Private_Dirty`） | **`47.4 MiB` / `30.7 MiB`** | `294 MiB` ヒープ比 `−83.9%`（macOS）/ `−89.6%`（Linux）、`#![forbid(unsafe_code)]` 維持 |
| `eval_stray_typo` 誤打鍵救済＆英字保護（`n = 117`） | **`58/60` (`96.7%`) / `52/52` (`100%`)** | 逆順 V-C `20/20`、誤変換 `0` 件、第 2 候補元表記復元 `58/58` |
| ブラインド `colloquial-segmentation`（`n = 50`） | **`50/50` (`100.0%`)** | Micro CER `0.0000` |
| ブラインド `work-context`（`n = 40`） | **`38/40` (`95.0%`)** | 揮発 OOV `15/15` (`100%`)、Micro CER `0.0165`（対 `B2` `p = 0.0313`） |
| ブラインド `adversarial-context`（`n = 30`） | **`29/30` (`96.7%`)** | **誤文脈非汚染 `30/30` (`100.0%`)**（`mislead 9/10`, `unrel 10/10`, `stale 10/10`） |
| ブラインド `session-adaptation` ＆ `personal-learning`（`20 + 20`） | **`20/20` & `20/20` (`100.0%`)** | 他文脈ペア非汚染、1 ステップ上書き回復、取消／全リセット API |

### 3. 実機 macOS 3 製品ライブ GUI 比較（`SohGuiBench`、786 件）

- **総合 Top-1 完全一致率（`v0.1.0-rinna`・学習ゼロ・2,358 変換・異常 `0` 件）:** **`97.8%`（`769/786`；開発可視セットを除いた未知＋盲検 693 件で `97.5%`［`676/693`］）** vs. Apple ことえり OFF **`90.2%`**（`+70/-10`, `p = 3.16e-12`）・商用 Google 日本語入力 **`77.9%`**（`+160/-3`, `p = 1.23e-43`）。
- **実機 E2E `Space` 応答遅延:** アクティブ 4 セットで **`15.4–18.8 ms` p50**（`cases-measured` は `23.4 ms`；Ubuntu 26.04 / AMD Ryzen 9 5950X での `102.4 MB` Llama 4 スレッドゼロ依存 AVX2+FMA コア計測は **アイドル `13.65 ms` p50 / 16T 飽和時 `23.46 ms` p50、タイムアウト `0/100`**）。
- **外部通信量:** **`0` バイト**。

---

## ロードマップ

Soh はユーザー価値の高い順に段階的に出荷しています：
- **`v0.1.0`–`v0.5.0`（出荷済み）**: メモリ安全な Rust コア＋`39.2 MB` `Soh-LM v1`（`AJIMEE 73.0%`）、`102.4 MB` 100% Apache-2.0 `Soh-LM v2`＋Apple 公証 `.dmg`/`.pkg`・Ubuntu `.deb`・孤立子音救済（`77.5%`）、Windows 10/11 ネイティブ TSF IME・無句点文末識別・3 OS セキュリティ／UX 刷新（`v0.3.x`）、多様 `K ≤ 13` 競合集合デコーダ＋3 OS かんたん初期設定ウィザード（`80.5%`, `v0.4.0`）、ゲージ不変 CRF 事前分布＋2 段階連動ビーム＋逆順タイポ救済＋ゼロ通信アップデート基盤（`83.5%`, `v0.5.0`）。
- **`v0.6.0`（出荷済み）**: NEON/AMX＋AVX2+FMA ハイブリッド `LmPool`（`11.7 ms` p50）、192 文字 `K ≤ 40 → 28 → 24` 多段ビーム、境界跨ぎ DP、部分語幹／姉妹熟語 `WorkContext`、1,536 ノード KV+LSE キャッシュ、`rules 14`、および 4 教師 33B-PoE `Soh-LM v4`（`86.5%` / `1.46%` CER）。
- **`v0.7.0`–`v0.7.2`（出荷済み）**: `rules 15` 境界エネルギー保護付き `SudachiDict` Tier-3 拡張（`137.9` 万語、DP Recall `99.0%`）、`.sohlm v3` サブバイト融合 SIMD（L1d 常駐 `x86_64` AVX2+FMA `3×4` パネル＋`aarch64` NEON）、受動 `B2` 前節ガード、rank-`17` 活性共分散 Null-Space **`Soh-LM v5`**（**`AJIMEE-Bench 87.0%`［無文脈 `91.0%`］・`Micro CER 1.36%` — 公開全システム中単独 1 位**）、候補衛生強化、および文頭 `▁` サブワード異読ハイジャック較正（`+B3` `79.5%`）。
- **`v0.8.0`–`v0.8.3`（現行）**: `soh-core` の `#![forbid(unsafe_code)]` を維持したまま 3 OS（macOS / Linux / Windows）ゼロコピー読み取り専用 `mmap`（`PROT_READ` / `PAGE_READONLY`）＋ノード主導の動的ウォーム `PrefixKvCache`（`256 → 1,536` ノード）を導入し常駐 Dirty RAM を **`294 MiB` から macOS `47.4 MiB`（`−83.9%`）・Linux `30.7 MiB`（`−89.6%`）** へ削減；`ScoringContext` による文脈・境界正規化の一元化と文法表駆動の単一 ASCII 識別子跨ぎ接頭辞共起橋渡し（`旧SWQoS 退役`、`旧 v0.7.2 退役`、`旧 .sohlm の退役` 等）；2 ワーカー P コア AMX `Soh-LM v5` スケジューリング・木辺重複排除・CSR タイルバケット・高負荷適応ビーム予算配分による PC 高負荷時のタイムアウト `0` 耐性強化；`v0.8.1` の `SudachiDict` 基準の単漢字異読・単漢字名詞コスト連続較正（`+B3` 無文脈 `AJIMEE-Bench` `80.5%`［`161/200`］）；`v0.8.2` の `SudachiDict` A 単位 2〜3 漢字短複合語 `12,955` 語（`増台`、`容態`、`中食`、`府省`、`内海` 等 → 計 `1,391,662` 語）＋対称運用語（`減台`、`減枠`、`増席`、`減席`、`減床`）＋ゼロショット共起＆確定境界跨ぎ複合名詞橋渡し（`フランクフルトリージョン｜増台` 等、`AJIMEE-Bench` フル **`87.0%`［`174/200`］・`Micro CER 1.39%`**）と受動 `B2` / 明示 `M3`・`M4` シグナル分離；さらに **`v0.8.3`** で打鍵履歴ベースのローマ字 `n` / `nn` 抜け連続ノイズチャネル救済（`unyou` → **`運用`**、`shikenunyou` → **`試験運用`**、`annai` → **`案内`**、`gamenni` → **`画面に`**；実在語第 1 候補保護・第 2 候補元表記復元＆`M3`/`M4` 適応優先・誤読非学習）、連体修飾→`今日` CRF スパース接続のゲージ不変正規化（`この今日`・`どの今日`・`特別な今日` 等）、および `stray`/`Lattice` 共通化を含む全 4 Rust クレート・3 OS ホスト本番 **全 `245` ファイルの `400` 行以下モジュール化と機械的ゲート**を完遂。
- **今後の展開（`v0.8.x+` → `v0.9` → `v1.0+`）**: 次世代 Apache-2.0 日本語 CPT Pure-Base 教師蒸留＋QAT 4–5 bit `d = 1024` 器による `AJIMEE-Bench` 総合 `90%+` 研究（`v0.8.x+`）、**ローカル音声 N-best 再順位付け `Soh Voice` ＆ 組み込み SDK（`v0.9`）**、**iOS キーボード（`v1.0+`）**。詳細は **[ROADMAP.md](ROADMAP.md)** を参照してください。

---

## ライセンス

Soh のソースコードは **[Apache License 2.0](LICENSE)**（[NOTICE](NOTICE) 参照）で公開しています。  
システム辞書データ（Mozc OSS, BSD-3-Clause；SudachiDict, Apache-2.0 ＋ UniDic BSD-3-Clause 通知）、ローカル LM 重み（`Soh-LM v5` / `Soh-LM v4` / `Soh-LM v2` `llm-jp/llm-jp-3-150m` 由来 100% Apache-2.0；任意選択の `Soh-LM v1` Apache-2.0 ＋ `rinna/japanese-gpt2-xsmall` MIT）、任意 Linux OpenBLAS（BSD-3-Clause）はそれぞれ独立したライセンスと通知を保持しています（詳細は **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**）。
