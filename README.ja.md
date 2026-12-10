# Soh（ソウ）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/soh-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/soh-hero-light.png">
  <img alt="Soh — 意図を読む、日本語入力。macOS・Linux・Windows対応。" src="assets/brand/soh-hero-light.png" width="100%">
</picture>

> **言語 / Language:** [English](README.md) | **日本語**  
> **Website:** https://soh.elsoul.nl &nbsp;·&nbsp; **ロードマップ:** [ROADMAP.md](ROADMAP.md) &nbsp;·&nbsp; **ライセンス:** [Apache-2.0](LICENSE)（[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）

**意図を読む、日本語入力。**  
単一のメモリ安全な Rust 変換コア（`#![forbid(unsafe_code)]`）、オンデバイス量子化ローカル言語モデル（既定 **102.4 MB・100% Apache-2.0 `Soh-LM v4` / `Soh-LM v2`**、軽量版 **39.2 MB `Soh-LM v1`** も `--v1` で選択可）、誤学習で他文脈を壊さない個人学習を統合した、**完全オフライン・オープンソースの日本語 IME**（**macOS Apple Silicon / InputMethodKit** ・ **Ubuntu 26.04 / IBus** ・ **Windows 10/11 x64 / TSF** 対応）。

---

## Soh の特長

1. **毎打鍵 `< 1 ms` ＋ 人間工学に基づく 6 環境マルチスレッド SIMD 高速変換**: ローマ字→かな入力中は LM を一切呼ばず `< 1 ms` で追従。離散的な `Space` 変換は日常的な短〜中文（実効 20 文字以下）を人間工学（HCI）の「即時応答」限界である **100 ms key-to-glass**（Miller 1968 / Card ら 1983 / Nielsen 1993 / Deber ら 2015）の内側に収まる **80 ms コア予算** で実行（21 文字以上の長文段落では長さに応じて最大 `900 ms` まで自動拡張）し、Apple Silicon（4 スレッド `QOS_CLASS_USER_INTERACTIVE` P コア `LmPool` ＋ レジスタ内 `aarch64` NEON / Apple `Accelerate` AMX ハイブリッド）で **`conv_p50` 約 11.7 ms**、Linux / Windows のゼロ依存マルチスレッド `x86_64` AVX2+FMA・`aarch64` NEON でも **アイドル時約 13.7 ms（16 スレッド飽和の高負荷時でも p50 23.5 ms / max 35.1 ms、タイムアウト 0）** で完了します（超過時は即座に `< 1 ms` 辞書へフォールバック）。
2. **読みに忠実な Rust 辞書ラティス＋ゲージ不変 CRF 名詞・単漢字固有名詞事前分布＋確定境界越え `PairRanker`・複合語／部分語幹 `WorkContext`・1,536 ノード KV+LSE キャッシュ付き多段 `K ≤ 40 → 28 → 24` 連動ビームデコーダ（`v0.5.0`–`v0.6.0`）＋4,827 記号変換＋孤立子音・逆順タイポ自動救済＋助詞安全仮想句点**: `BOS`/`EOS` 境界接続コストを厳密に折り込んだゲージ不変 CRF 名詞（`POS 12`）・単漢字固有名詞（`POS 13`）異字同音事前分布（単漢字普通名詞 `機[き]` を名乗り固有名詞から分離し、`れビュワー` 等のひらがな＋外来語カタカナ混入キメラを候補生成・適応・個人学習の 3 層でブロック）、助詞・接尾辞ブリッジによる同一節確定境界越え `PairRanker` 共起伝播（文越え誤汚染ゼロ、835 グループ / 22,013 ペア［`省電力` 対 `特定小電力無線` 等］＋現代転成名詞・接尾［`タスク被り`・`確認抜け`・`レビュワー`］・東アジア双読み地名・天文用語および平成・令和合併自治体を含む Apache-2.0 補助語彙 283 語＋Apache-2.0 `SudachiDict` `20261015` 由来の衝突安全・非冗長な現代／専門語彙 70,943 語＋Mozc OSS `symbol.tsv` 由来の通貨・単位・矢印・数学記号 4,827 件［`€` 等を絵文字より上位に提示］＋最大 16 文字外来語未知カタカナおよび LM 専用 `+700` コストの `3..=10` 文字 `ー` なし外国名カタカナ候補生成）、複数形態素 `WorkContext` 複合語（`ワードフリック`）・対称 Stage-4 専用 2 漢字部分語幹（`恒星時` ↔ `恒星` ↔ `恒星日`）・音読み音韻検証付き姉妹熟語読み類推（`閏月[じゅんげつ]`＋`年[ねん]` → `閏年[じゅんねん]`、受動的 Stage-5/7 汚染ゼロ）、単語境界を跨ぐ複数の異なる複合語を厳密列挙する 2 状態前後向き DP（`Lattice::best_boundary_crossing_subspans`、2/3 文節スパン最大 `44/36` 文字）、希少長音節複合語・形容詞から述語＋形式名詞／接尾辞節を復元する構文分解（`こう書くほうがいい` vs `高角砲`、`90超えてる説ないの？` vs `切ない`）、文内付属助詞保護および文頭単一文節述語＋句点における副詞可能名詞への BPE トークン長バイアス抑制（`行こう。` vs `以降。`）、Stage-4 予算連動・純語彙優先ショートリスト（実効 20 文字以下は 80 ms 予算を厳守し、実効 21 文字以上の 5 文節超長文段落で `K ≤ 40 → 28 → 24` へ拡張）および RAII 変換スコープ 1,536 ノード全分岐トライ `(K, V, x_final, lse)` キャッシュ（`Drop` 時に即時ゼロ化し変換間のユーザー入力・活性値保持 0 バイト）付き共有ラティス Pass-2/3 座標上昇により、正当な単語の禁止ゼロのまま同一 `Soh-LM v2` 重みで **`86.0%`（172/200）**、そして 4 教師 Pure-Base `33B+13.7B+2×8B` PoE 蒸留による **102.4 MB・100% Apache-2.0 `Soh-LM v4`** との組み合わせで **`AJIMEE-Bench` 86.5%（173/200、無文脈 90.0%［MinCER `0.0106`］、左文脈あり 83.0%［MinCER `0.0170`］、MinCER `0.0138`［Mozc OSS 比 −79.6%］、Micro CER `0.0146`［`1.46%`］）** および未知一般文 `measured` **98.7%（602/610、アイドル `11.6–11.7 ms` p50）**・`required` **`98/98`（タイムアウト 0）**を達成しています。さらにローマ字入力中の誤打鍵は、孤立子音混入（`tatoebaskonoyouni` → **`例えばこのように`**）に加えて**母音＋子音の逆順タイポ**（`saikaikanouni natteimasuak` / `あk` → **`再開可能になっていますか`**）まで **`Soh-LM` 反実仮想スロット判定**で安全に自動救済（通常入力 `+0.00 ms`、誤打鍵救済 **58/60 [96.7%、逆順 20/20]**、意図的 1 文字英字・感動詞 `p値`/`c言語`/`t検定`/`あっk`/`えっt` 保護 **52/52 [100.0%, 誤変換 0 件]**、元表記を常に第 2 候補へ保持・`Escape` 無損失復元）し、助詞安全な**無句点文末・仮想句点判定**で `-ka` 複合名詞（`状況下`・`スポーツ化`）を守りつつ `Skeetと同じに使用` → **`Skeetと同じにしよう`**、`テストを使用` → **`テストをしよう`** の誤変換を単一パスで解消します。
3. **文脈を読むオンデバイス LM（`Soh-LM v1` / `v2` / `v4`）＋ `Soh 英数` の二重メリット**: 多様な候補群（最大 40 候補）を直前段落（最大 192 文字）ごと 1 本のプレフィックス木に束ねて通信ゼロで推論します。**英数入力に macOS 標準の ABC ではなく `Soh 英数` を使うと、直前の英語・コード文脈を保持して直後の日本語変換精度が上がるだけでなく（例: `main に追いついて`）、意図的な英字入力の誤補正除外も 100% 保証されます。**
4. **誤学習で壊れない、辞書外語・複合語対応の個人学習（`v0.3.1`）**: 明示的な候補選択のみを学習し、文脈依存ペアと単独語の分離＋複文節 LM サニティ拒否ガードにより他文脈への誤汚染を防止。`v0.3.1` では学習済みの辞書外語・複合語（造語・固有名詞・ビジネス語等）の動的ラティス注入・文節頭ボーナス対応・隣接 1 文字形態素のアトミック複合語学習に加え、同音競合のない独自 Apache-2.0 現代ビジネス・技術補助語彙を収録しました。メニューから **ON/OFF・直前の学習を 1 ステップ取消・全リセット** が可能です。

---

## プライバシーとセキュリティ設計

- **通信ゼロ・テレメトリゼロ・テキストログゼロ**: 毎ビルド時に静的バイナリ・シンボル／インポート監査（`macos/scripts/check.sh`、`linux/scripts/check.sh`、`windows/scripts/build.ps1`）で検証。
- **アクセシビリティ権限・画面収録権限は不要**: 標準の IME テキスト入力 API のみを使用します。
- **セキュア入力欄の自動遮断**: パスワード欄では文脈参照・適応・LM 再順位付け・個人学習をすべて自動停止します。
- **端末内完結の個人学習**: ローカル専用ファイル（`0700` ディレクトリ / `0600` ファイル）のみに保存し、いつでも取消・消去できます。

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

### macOS（Apple Silicon / macOS 12+）

`Soh-0.6.0-arm64.dmg` 内の **`Install Soh.pkg`** をダブルクリックしてインストールすると、旧版が入っていても個人学習データを保持したまま自動で上書き更新され、完了と同時に **`Soh かんたん初期設定` ウィザード**が自動で開きます。画面の「はい」ボタンに沿って進めるだけで入力ソース追加の自動検知・Soh への即時切り替え・その場での試し打ちまで迷わず完了できます。導入済み環境では `./scripts/upgrade-soh.sh --install`（SHA-256・Apple Team ID `WQKVF95A8W` 公証・導入前ゼロ通信バイナリ監査の 3 層検証、詳細は [docs/architecture/secure-updates.md](docs/architecture/secure-updates.md)）でも安全にアップデートできます。

**ソースからビルドして現ユーザーへ導入**（`./scripts/build-lm.sh --fetch` は SHA-256 検証済みの **102.4 MB・100% Apache-2.0 `Soh-LM v4`** を既定取得［`soh-lm-v4` タグ公開前は `Soh-LM v2` へ自動フォールバック］するため Python 不要；FP32 `safetensors` からのビット一致再ビルド検証は `--from-fp32`、`Soh-LM v2` 指定は `--v2`、軽量 39.2 MB 版は `--v1`、初期 `rinna` ベースライン再現は `--baseline-rinna`）：

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./macos/scripts/build.sh --release
./macos/scripts/check.sh && ./macos/scripts/test-host.sh
./macos/scripts/install.sh
```

導入後、**システム設定 → キーボード → テキスト入力 → 入力ソース → 編集… → + → 日本語** から **`Soh` と `Soh 英数` の両方** を追加してください。  
> **活用のコツ:** 英数字の入力に macOS の `ABC` ではなく **`Soh 英数`** を使うと、Soh 内の揮発バッファ（直前最大 192 文字）に英語・コード文脈がそのまま残るため、直後に続く日本語の変換精度がさらに上がります。

**配布用 `.pkg` / `.dmg` インストーラーのビルド（`target/packages/Soh-0.6.0-arm64.{pkg,dmg}`）：**

```bash
./macos/scripts/package-pkg.sh
./macos/scripts/package-dmg.sh
```

### Linux（Ubuntu 26.04 / IBus）

`soh-ibus_0.6.0_amd64.deb` の導入後、アプリ一覧から **「Soh かんたん初期設定」** を開いて「はい」を押す（または通常ユーザーで `soh-setup --yes` を実行する）だけで、Ubuntu の設定画面を開かずに入力ソース追加と切り替えが一発で完了します。

ソースからビルドする場合は依存パッケージ（`sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev`）を導入後：

```bash
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./linux/scripts/build.sh             # 既定: ゼロ依存マルチスレッド 3x4 AVX2+FMA（最大 4T、OpenBLAS 利用時は --cblas）
./linux/scripts/check.sh && ./linux/scripts/test-host.sh
sudo ./linux/scripts/install.sh
soh-setup --yes
```

詳細は [linux/README.md](linux/README.md) と [docs/architecture/linux-ibus.md](docs/architecture/linux-ibus.md) を参照してください。

**配布用 `.deb` パッケージのビルド（`target/packages/soh-ibus_0.6.0_<arch>.deb`）：**

```bash
./linux/scripts/package-deb.sh
```

### Windows 10/11（x64 / TSF）

> **公開状況（`v0.6.0`）:** Windows 10/11（x64）ネイティブ TSF 実装・CI 検証・HiDPI ブランドデザイン Inno Setup 梱包・完了画面でのワンクリック既定日本語入力切り替え（`ActivateSohImeW`）一式は `v0.6.0` に収録済みです。ビルド済みの **`ELSOUL LABO B.V.` 公式 Authenticode 署名版 `Soh-0.6.0-x64-setup.exe`** は Microsoft Azure Artifact Signing 審査完了次第 GitHub Release へ追加添付します（ソースからのローカルビルドは今すぐ利用可能です）。

公開後は [GitHub Releases](https://github.com/elsoul/soh/releases) から **`Soh-0.6.0-x64-setup.exe`** を実行し、完了画面の **「今すぐ Soh を既定の日本語入力に切り替える（推奨）」** にチェックを入れたまま「完了」を押すだけで、直後から Soh で日本語入力を開始できます（`Win + Space` でいつでも切り替え可能）。

**Windows x64 でのソースビルド＆パッケージング（MSVC Build Tools + Rust + Inno Setup 6）：**

```powershell
bash -lc "./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh && ./scripts/build-lm.sh --fetch"
pwsh -File windows/scripts/build.ps1
pwsh -File windows/scripts/package-installer.ps1 -Version 0.6.0
```

詳細は [windows/README.md](windows/README.md) と [docs/architecture/windows-tsf.md](docs/architecture/windows-tsf.md) を参照してください。

---

## ベンチマーク（再現可能）

以下はすべて**個人学習ゼロ基準**での実測値です。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/soh-progression-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks/soh-progression-light.png">
  <img alt="Soh v0.1.0 から v0.6.0 までの段階的精度・MinCER 推移プロット（102.4 MB 以下 / 80 ms CPU 予算内）" src="assets/benchmarks/soh-progression-light.png" width="100%">
</picture>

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
| Soh `v0.3.0`–`v0.3.7`（`Soh-LM v2` ＋ 無句点文末識別・フル） | 77.5% (155/200) | 79.0% | 76.0% | `0.0293` (`0.0268`) | `25.0 ms`* |
| Soh `v0.4.0`（`Soh-LM v2` ＋ 多様競合集合デコーダ, `+B3`） | 76.0% (152/200) | 85.0% | 67.0% | `0.0362` (`0.0273`) | `26.87 / 56.71 ms` |
| Soh `v0.4.0`（`Soh-LM v2` ＋ 多様競合集合デコーダ・フル） | 80.5% (161/200) | 85.0% | 76.0% | `0.0265` (`0.0231`) | `28.78 / 59.13 ms` |
| Soh `v0.5.0`（`Soh-LM v2` ＋ ゲージ不変 CRF ＆ 2 段階連動ビーム, `+B3`） | 77.0% (154/200) | **86.0%** | 68.0% | `0.0334` (`0.0261`) | `43.72 / 67.55 ms` |
| Soh `v0.5.0`（`Soh-LM v2` ＋ ゲージ不変 CRF ＆ 2 段階連動ビーム・フル） | **83.5% (167/200)** | **86.0%** | **81.0%** | **`0.0177`** (`0.0193`) | `42.41 / 65.85 ms` |
| Soh `v0.6.0`（`Soh-LM v2` ＋ 予算連動 `K ≤ 40 → 28 → 24` 多段ビーム＆境界跨ぎ DP・フル） | 86.0% (172/200) | 89.0% | 83.0% | `0.0148` (`0.0151`) | `63.12 / 283.65 ms` |
| Soh `v0.6.0`（`Soh-LM v4` 102.4 MB Apache-2.0, `+B3`） | 79.0% (158/200) | **90.0%** | 68.0% | `0.0299` (`0.0212`) | `56.37 / 233.92 ms` |
| **Soh `v0.6.0`（`Soh-LM v4` 102.4 MB Apache-2.0 ＋ 192 文字 `K ≤ 40 → 28 → 24` 多段ビーム・境界跨ぎ DP・部分語幹／姉妹熟語 `WorkContext`・NEON/AMX ＆ `rules 14`・フル）** | **86.5% (173/200)** | **90.0%** | **83.0%** | **`0.0138`** (**`0.0146`**) | **`58.18 / 244.02 ms`** |

> **同一 `AJIMEE-Bench`（`JWTD_v2/v1`、200 件）における外部一次文献の公開参考値（Micro CER = `sum(EditDistance) / sum(Length)` 対 Soh `v0.6.0` `1.46%` [`0.0146`]）:** 三輪・高橋（[言語処理学会年次大会 NLP2025 `P1-19`](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P1-19.pdf)・[さくらのナレッジ 2025](https://knowledge.sakura.ad.jp/42901/)）の報告値は `gpt-4o-mini`（`19.0%` Acc@1, Micro CER `21.8%`）、`Google 日本語入力`（CGI API 句読点分割・左文脈非対応: `54.0%`, `6.7%`）、`gpt-4o-2024-08-06` 1-shot クラウド LLM（`56.0%`, `7.7%`）、`Zenzai xsmall` 19.9 MB GPU CC BY-SA 4.0（`66.5%`, `4.6%`）、`Zenzai small` 72.3 MB GPU CC BY-SA 4.0 の推論回数制約 `L=1/2/3`（`69.5%` / `75.5%` / `77.0%`, Micro CER `3.9%` / `3.8%` / `3.3%`, M2 Pro GPU 平均 `4.2–5.8 ms/文字`）および反復無制限 `L=∞`（`80.0%`, `2.6%`, `6.0 ms/文字`, 日本語 Wikipedia 直接学習込み）、`gpt-4.5-preview` クラウド LLM（`80.5%`, `2.8%`）、237 MB GPU `Zenzai medium`（`86.5%`, `1.7%`）。また Elvez（[IXV-LM 2026](https://github.com/elvezjp/ixv-lm), 91.6M CC BY-SA 4.0）の自己報告値は `73.0%`（辞書のみ `64.5%`）。100% Apache-2.0・通信 0 B・Wikipedia 蒸留ゼロ・4 教師 Pure-Base `33B+13.7B+2×8B` PoE 蒸留の **`Soh-LM v4`**（102.4 MB CPU、アイドル `Mac14,6` 本番既定予算 p50 `58.18 ms` / p95 `244.02 ms`）により、`Soh v0.6.0` は日常文（`required` `98/98`［タイムアウト 0］、`measured` `602/610 = 98.7%`）**`conv_p50 = 11.6–11.7 ms`** を維持しつつ **Acc@1 `86.5%`（173/200、無文脈 `90.0%`［MinCER `0.0106`］・左文脈 `83.0%`［MinCER `0.0170`］）**・**Micro CER `1.46%`（MinCER `0.0138`、Mozc OSS 比 −79.6%）** に到達し、**237 MB GPU `Zenzai medium` の `86.5%` に 44% 未満のモデル容量で完全一致率で並びつつ文字誤り率（`1.7% → 1.46%`、相対 −14.1%）で全公開システム中単独 1 位**となり、反復無制限 GPU `Zenzai small L=∞`（`80.0%`, `2.6%`）およびクラウド `gpt-4.5-preview`（`80.5%`, `2.8%`）の双方を完全一致率・文字誤り率ともに凌駕します（静的 `rules 14` `B0+P+SysA` 比 `+66/-2`、`p = 1.59e-17`）。

*Apple M2 Max（`VECLIB_MAXIMUM_THREADS=1`、公式 `AJIMEE-Bench` `Acc@1` / `MinCER`）で計測（**`v0.5.0`** はゲージ不変境界折込 CRF 名詞異字同音事前分布（`POS 12`）、品詞結合 2 語プローブ・2 文節アンカー反転時の Pass-2 座標上昇・厳密スパン接合を備えた 2 段階 `K ≤ 16 → 9` 競合集合ビームデコーダ、非減衰 `PairRanker` 共起マージン（830 グループ / 21,800 ペア＋補助語彙 191 語＋最大 16 文字外来語未知カタカナ）、助詞安全な無句点仮想句点（`状況下`・`スポーツ化` 保護）、母音＋子音逆順タイポ自動救済（`あk → か`、`eval_stray_typo`: 救済 **58/60 [96.7%、逆順 20/20]**・保護 **52/52 [100.0%、誤変換 0]**）、およびゼロ通信バイナリを保った暗号検証付きアップデートチャネル（`scripts/upgrade-soh.sh`・Homebrew Cask・署名付き APT 生成・WinGet マニフェスト生成）を導入し、`AJIMEE-Bench` を `80.5%` → **`83.5%（167/200、無文脈 86.0%、左文脈 81.0%、MinCER `0.0177`、Micro `0.0193`）`**、未知一般文 `measured` を **`98.7%（602/610、`conv_p50` `15.37 ms`、タイムアウト 0）`**、ブラインド `adversarial-context` を **`96.7%（29/30、誤文脈非汚染 100% [30/30]、Micro CER `0.0034`）`** へ引き上げつつ、`colloquial-segmentation` **`100.0%（50/50）`**・`work-context` **`95.0%（38/40）`**・`session-adaptation` **`20/20`**・`personal-learning` **`20/20`** を完全維持しています。**`v0.4.0`** は `soh-lm` の単一タイル `2048×512` Q8\_0 射影・ベクトル化 `swiglu_inplace_fast`・ゼロ `HashMap` フラットプレフィックス木高速化により M2 Max `measured` 610 件の `conv_p50` を `19.94 ms` → **`18.29 ms`** へ短縮［`601/610 = 98.5%` 維持］しつつ、`soh-core` の多様な局所形態素・文節競合集合デコーダ（`K ≤ 13`）・非重複スパン再結合・単一スパン静的レア度テーパにより `AJIMEE-Bench` を `77.5%` → **`80.5%（161/200、無文脈 85.0%、MinCER `0.0265`、Micro `0.0231`）`**、ブラインド口語分割 `colloquial-segmentation` を **`100.0%（50/50、Micro CER `0.0000`）`** へ引き上げ、さらに **3 OS かんたん初期設定ウィザード**［macOS `Soh Setup.app`・Ubuntu `soh-setup` GUI/CLI・Windows `ActivateSohImeW` 完了時自動切り替え］と AI エージェント用一発導入プロンプトを搭載しました；\*`v0.2.1`〜`v0.3.7` は厳格 `K=8` プレフィックス木 — Linux Ryzen 9 5950X では `v0.3.2` のゼロ依存 4 スレッド AVX2+FMA プールにより `bench_k8` が `44.66 ms` から **アイドル時 `13.65 ms` p50 / `20.28 ms` p95 / `21.03 ms` p99**、16 スレッド CPU 飽和時でも **`23.46 ms` p50 / `35.14 ms` max（タイムアウト `0/100`）** に短縮）。**`v0.3.7`** は 3 OS すべてのインストーラ UX を刷新し、macOS（144 DPI Retina ライト／ダーク専用 `.pkg` サイドバーバッジ、ダークモード白抜き崩れ・画像リンク切れゼロの `ja.lproj`/`en.lproj` ネイティブ多言語画面、および決定的 `.DS_Store` 配置付きの Retina ブランド背景 `.dmg`）、Windows（2x HiDPI Inno Setup ウィザードバナー・ライセンス画面・日英クイックスタート案内）、Ubuntu Linux（`appstreamcli` 検証済み多言語 AppStream MetaInfo XML `/usr/share/metainfo/nl.elsoul.soh.ibus.metainfo.xml` 同梱および `DEBIAN/control` 導入手順明記）に対応しました。**`v0.3.6`** は `soh-core` ランキングエンジン（`engine/{mod,lm_rerank,veto,stray}`）および `soh-lm` GEMM カーネル（`gemm/{mod,avx2}`）のモジュール分割、Linux/Windows 静的ゼロ通信シンボル／DLL 監査の強化、Linux IBus `.deb` 導入時の `/usr/share/soh` 最優先解決および壊れた／旧版 `.sohdict`・`.sohlm` を自動スキップする多段フォールバック（ホストハーネス `273/273`）、`向こう` vs `無効` の対人・連絡・移動共起拡充（`向こうにお願いすることある？`・`向こうに連絡する`・`向こうと調整する` 等、`21,456` ペア・警告 `0`）、ならびに英語文末ピリオド／Unicode 改行節抽出・節内語彙反復ストリップ・Stage 7 仮想句点＋異読み事前確率・`Shift+←/→` 文節伸縮（前後文節共起維持・変換中プレフィックス LM 左文脈伝播・切り離しかな数字抑制による助詞 `に→2` 化け防止）・孤立子音回復時の個人学習 OOV 注入＆5.5 nat LM 拒否権の境界不変条件統一を行いました。**`v0.3.5`** は個人学習ユニグラムに対する LM 健全性 veto を強化（`LM_UNIGRAM_OVERRIDE_VETO_NATS = 5.5` nats）し、単体で学習された無文脈ユニグラム（`よんで→呼んで`, `おく→置く`, `いきたい→生きたい`, `こうせき→鉱石`）が複数文節や未完結左文脈の自然な後続（`論文も読んでもらっておく？`・`進めていきたいです。`・`やっておく`・`大きな功績を残す`）を上書きする事故を防止しました。あわせて直前完結文による induction-head 反復を抑える現在節ストリップ再検証（`-2.0` nat 疑義ガード、`進めて生きたいです。進めて` + `いきたいです。`）を導入しつつ、単体無文脈の個人学習・明示的 `M4` ペア・OOV/揮発語・正当な同音語（`名前を呼んで`・`机に置く`・`自由に生きたい`）は完全保護しています。さらに `読む` 向けの現代開発ドキュメント共起（`コード`・`仕様書`・`設計書`・`ドキュメント`・`ログ`・`プロンプト`）を追加し、独立ブラインド `adversarial-context` **93.3%（28/30, 誤文脈非汚染 100% [30/30], Micro CER `0.0068`）** をはじめ、`work-context` **95.0%（38/40）**・`colloquial` **98.0%（49/50）**・`session-adaptation` **20/20**・`personal-learning` **20/20**・`AJIMEE-Bench` **77.5%（155/200, MinCER `0.0293`）** を完全維持しています。`v0.3.4` の現代開発・AI 補助語彙（`data/dictionary/supplement.tsv`、+107 語・計 159 語）＆ `起動`/`軌道` 共起調整、`v0.3.3` の 3 OS ホストセキュア入力・フォーカス遷移刷新、M4 個人学習安全化・有界 B2/LM 予算、`v0.3.2` の受動的 B2 単一語分断ガード・並列 AVX2+FMA、`v0.3.1` の辞書外語・複合語個人学習、`v0.3.0` の Windows TSF・無句点文末識別（`AJIMEE-Bench` **77.5% [155/200], MinCER `0.0293` [`Micro 0.0268`], 対 Mozc −56.8%**）、`v0.2.2` の誤混入ローマ字子音回復（`eval_stray_typo`: 誤打鍵救済 **38/40 [95.0%]**、意図的 1 文字英字保護 **42/42 [100.0%, 誤削除 0]**）を包含します。軽量 **39.2 MB `Soh-LM v1`（`--v1`）** も `11.45 ms` p50（73.0%, MinCER `0.0339`, 対 Mozc −50.0%）で引き続き利用可能です。なお `rinna`・`llm-jp-3-150m` いずれの初期重みも事前学習に日本語 Wikipedia を含むため、非 Wikipedia ブラインド評価と併記しています。*

### 実機エンドツーエンド評価（786 件、Apple M2 Max、`v0.1.0-rinna` 基準）

- **総合 Top-1 精度（学習ゼロ）:** **97.8%（769/786）**（開発可視 `cases-required` を除いた未閲覧＋盲検 4 セット 693 件でも **97.5%［676/693］**；`Soh-LM v1` でもブラインド全 5 スイート完全一致・`Space p99 <= 19.9 ms` を独立検証済み）
- **アクティブ E2E GUI 応答時間（`v0.1.0-rinna`）:** **15.4–18.8 ms** p50（Apple M2 Max アクティブ 4 セット、`cases-measured` は `23.4 ms`；Ubuntu 26.04 / AMD Ryzen 9 5950X の C ABI コア計測では 4 スレッド `Soh-LM v2` アイドル **`13.65 ms`** / 16T 飽和 **`23.46 ms`** p50、`Soh-LM v1` `19.12 ms` p50）
- **外部通信量:** **0 バイト**

---

## ロードマップ

Soh はユーザー価値の高い順に、macOS `.pkg`・Ubuntu `.deb`・**`Soh-LM v1`**（39.2 MB）を含むローカル IME（`v0.1.0`）、100% Apache-2.0 の 102.4 MB Llama モデル **`Soh-LM v2`** と Apple 公証 `.dmg`/`.pkg`・ゼロ依存 AVX2 Ubuntu `.deb`（`v0.2.0`）、ゼロ遅延デコーダ＆誤混入ローマ字子音回復（`v0.2.1`〜`v0.2.2`）、**Windows 10/11（x64）ネイティブ TSF IME・無句点文末識別（`v0.3.0`〜`v0.3.7`）**、**多様競合集合デコーダ（`AJIMEE-Bench` `80.5%`）＆ 3 OS かんたん初期設定ウィザード（`v0.4.0`）**、**ゲージ不変 CRF 名詞事前分布＋2 段階連動ビーム（`AJIMEE-Bench` `83.5%`・`measured` `98.7%`）・逆順タイポ自動救済・ゼロ通信アップデート基盤（`v0.5.0`）**、そして **NEON/AMX ハイブリッド `LmPool`（`11.6–11.7 ms` p50）・192 文字予算連動 `K ≤ 40 → 28 → 24` 多段ビーム・境界跨ぎ DP・部分語幹／姉妹熟語 `WorkContext`・`rules 14`（`SudachiDict` ＋ 4,827 記号）＆ 4 教師 Pure-Base `33B+13.7B+2×8B` PoE 蒸留 102.4 MB 100% Apache-2.0 `Soh-LM v4`（`AJIMEE-Bench` `86.5%`［無文脈 `90.0%`］・Micro CER `1.46%`、`v0.6.0`）** を経て、**次世代 Apache-2.0 日本語継続事前学習 Pure-Base 教師モデル（`Qwen 4` / `Gemma 4` 系 `Swallow` / `LLM-jp` エコシステム）蒸留＋4〜5 bit `d = 1024` 器による `AJIMEE-Bench` 総合 `90%+` 到達研究（`v0.6.x+`）**、ローカル音声入力の N-best 再順位付け＆組み込み SDK（`v0.7`）、iOS キーボード（`v0.8+`）へと段階的に拡張します。

詳細は **[ROADMAP.md](ROADMAP.md)** を参照してください。

---

## ライセンス

Soh のソースコードは **[Apache License 2.0](LICENSE)**（[NOTICE](NOTICE) 参照）で公開しています。  
システム辞書データ（Mozc OSS, BSD-3-Clause；SudachiDict, Apache-2.0 ＋ UniDic BSD-3-Clause 通知）、ローカル LM 重み（`Soh-LM v4` / `Soh-LM v2` `llm-jp/llm-jp-3-150m` 由来 100% Apache-2.0；任意選択の `Soh-LM v1` Apache-2.0 ＋ `rinna/japanese-gpt2-xsmall` MIT）、任意 Linux OpenBLAS（BSD-3-Clause）はそれぞれ独立したライセンスと通知を保持しています（詳細は **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**）。
