# crates

Soh の変換コア（Rust）。型と関数の正本は [`include/soh_core.h`](../include/soh_core.h)（ABI 版 6）です。

基本のラティス変換に加えて、任意セッション機能（作業文脈・一時語彙・セッション短期適応）、ローカル小型言語モデル再順位付け（`SOH_FEATURE_LM_RERANK`）、および制御可能な端末内永続個人学習（`SohLearner` / `SOH_FEATURE_PERSONAL_LEARNING`）を備えます（既定フラグ `0` ですべて無効）。組み込みの辞書は少数の人工項目で、ここのテストが通ることは変換品質や速度の根拠になりません。システム辞書は Mozc OSS 辞書データを `soh-dict from-mozc` で変換して作り、ローカル小型言語モデルは `scripts/build-lm.sh` で `.sohlm` へ変換して作ります。データ・重みそのものはここに置きません。

## 構成

| crate | 役割 |
| --- | --- |
| `soh-core` | OS に依存しないコア。`#![forbid(unsafe_code)]`、外部依存なし、ファイル I/O なし |
| `soh-lm` | ローカル量子化言語モデル再順位付け器（既定 **`.sohlm` v2 Llama `Soh-LM v5` 102.4 MB・49,152 語彙・100% Apache-2.0**、`--v4`/`--v2` 互換、`.sohlm` v3 サブバイト `Q6_0`/`Q5_0`/`Q4_0` 対応、および軽量 **`.sohlm` v1 GPT-2 `Soh-LM v1` 39.2 MB**）。外部 Rust クレート依存なし（`std` + `soh-core` のみ）。macOS / Linux / Windows ゼロコピー読み取り専用 `mmap`（`mmap/{mod,sys}`、`PROT_READ` / `PAGE_READONLY`、失敗時 `Vec<u8>` 自動フォールバック）、Q8_0/Q6_0/Q5_0/Q4_0 量子化（`format/*`）、純 Rust SentencePiece Unigram Viterbi + Darts `precompiled_charsmap`（`tokenizer/{mod,charsmap}`）、共有プレフィックス `lm_head` 省略・木辺重複排除・CSR タイルバケット＋ノード主導動的ウォーム（`256 → 1,536` ノード）変換スコープ KV+LSE キャッシュ付き因果接頭辞木バッチ推論（`model/*`）、オンライン log-sum-exp、macOS `Accelerate` AMX + `aarch64` NEON（`d = 512` 2 ワーカー P コア AMX・`d ≥ 768` 最大 6 ワーカー） / Linux・Windows x86_64 ゼロ依存マルチスレッド（`LmPool` 最大 6 スレッド、`pool/{mod,qos,worker}`）L1 タイル `3×4` AVX2+FMA GEMM（`gemm/{mod,avx2/*,neon/*}`）＋純 Rust フォールバック（Linux は任意 `--features cblas` も可） |
| `soh-ffi` | `soh_core.h`（ABI 版 6・35 公開関数）の C ABI 実装（`src/{lib,engine_api,session_api,session_query_api,lm_api,learner_api,learner_io,decode,types,fault}.rs`）。`staticlib`（`libsoh_ffi.a`）と `rlib`。`unsafe` と、辞書・モデル・個人学習ファイルの I/O は境界部分だけ |
| `soh-dict` | 辞書ファイルを作るコマンド。中立のテキスト形式からの変換（本体は `soh-core`）と、Mozc の OSS 辞書・`SudachiDict` のデータからの変換（`src/mozc/`・`src/sudachi/`。規則ファイル用の小さな照合器 `pattern.rs` と、入力の識別に使う SHA-256 `sha256.rs` を含む） |

`soh-core` のモジュール:

| モジュール | 内容 |
| --- | --- |
| `romaji` | ローマ字の表（契約 4.3）と、かなからローマ字の綴りを作る逆方向 |
| `composer` | 逐次のローマ字かな、未確定文字列内のキャレット、打鍵と読みの対応およびローマ字孤立子音・`n`/`nn` 抜け位置の記録（`composer/{mod,atom,reading,n_omission}`、`Reading`） |
| `session` | IDLE / COMPOSING / CONVERTING の状態機械（契約 4.1）。読み、キャレット、文節、文節ごとの一覧と選択、入力モードの正本 |
| `dict` | 辞書（項目、接続コスト、文節の境界の規則、順位付け表）。`dict::format` がファイルの配置（版 2、版 1 後方互換）、`dict::ranking` が順位付け節のバイナリ符号化・検査・二分探索、`dict::compile` が中立のテキスト形式からの変換、`dict::builtin` が組み込みの人工辞書。データは [`soh-core/data/`](soh-core/data/README.md) |
| `lattice` | 共通接頭辞検索で作る語の格子、最小コスト経路、次点以降の経路の列挙（非公開） |
| `candidate` | `CandidateGenerator`（生成）と `Ranker`（順位付け）の trait、基準の順位付け `DictionaryFirstRanker`、5 種の文字種（`ScriptForm`）、順位付けに渡す文全体の経路と語（`SentencePath`、`Word`） |
| `ranking` | 辞書内蔵の順位付け節を使う `PairRanker`（`Ranker` trait 実装、843 組・22,234 ペア＋選好）。語幹照合、計算量有界の複合語分解、`て`/`で` 直後の補助動詞ガード、切り離しかな数字経路ペナルティ（`detached_kana_digit_path_penalty`）、節内文節境界跨ぎ共起・直接連接複合名詞（`フランクフルトリージョン｜増台` 等）および文法表駆動の単一 ASCII 識別子跨ぎ接頭辞共起橋渡し（`旧SWQoS 退役` 等）・伸縮時の前後文節共起引き継ぎ |
| `generate` | 格子からの生成器（`generate/{mod,budget,forms,n_omission}`：数字の別表記・未知外来語カタカナ格子 `UnknownKatakana`・単一文節ローマ字 `n`/`nn` 抜け辞書候補補完を含む）と、文字種の形の生成器。列挙の上限 |
| `engine` | 辞書、生成器、順位付けを束ねる不変の `Engine`（`engine/{mod,plan_*,candidates,segments,scoring_ctx,priors,taper,shortlist,probes,splice,beam,lm_rerank,veto,stray}`）。文節への分割の計画（`plan`）、文節ごとの一覧（`list`）、表記から読みの逆引き、一元化 `ScoringContext`、ゼロ遅延一次 `Top-8` 単一文節再結合、高負荷適応型多段ビーム予算配分、無句点文末の仮想句点識別、受動的 `B2` / 明示的 `M3`・`M4` を分離した文脈連動 LM 常識拒否権＆現在節ストリップ再検証、反実仮想ラテンスロット孤立子音・V-C 逆順・ローマ字 `n`/`nn` 抜け連続ノイズチャネル救済（`stray/{mod,single,multi,mapping,n_omission}`） |
| `context` | セッション単位の任意機能フラグ（`SessionFeatures`）、作業文脈抽出・一時語彙生成器（`EphemeralVocabularyGenerator`）・受動的 `B2` シグナルと明示的 `M3`・`M4` 学習シグナルを分離した上限付き加点（`ConversionBias`）（`context/{mod,oov_guard,work,bias}`）、メモリ内のみの明示選択短期適応（`AdaptationTable`）（契約 4.9・4.10） |
| `learner` | セッション間で共有・永続化できる 2 段有界 LRU 個人学習ストア（`PersonalLearner`）、直前学習の 16 件取消履歴、`forget_last`/`forget_reading`/`clear`/`stats`、および純粋なバイナリ直列化（`.sohlearn` v1、48 バイトヘッダー＋64 ビットチェックサム）（契約 4.12） |
| `text` | UTF-16 コード単位の長さ、かな・全角半角の変換、漢数字、文字種・モーラ・読みの区分（`text/{mod,forms}`） |
| `key` | キーイベントの型（C の数値表現は `soh-ffi` 側） |

## 変換のしくみ

- 辞書はデータだけです。項目は（読み、表記、左文脈 ID、右文脈 ID、単語コスト）、接続コストは（前の語の右 ID、次の語の左 ID）の行列、文節の境界は同じ組に対する 1 か 0 の表です。コアは ID の意味を見ません。
- 読みの各位置から共通接頭辞検索で項目を引き、格子を作ります。項目のない区間もつながるように、かなの連なり（最長 16 文字ずつ）、数字の連なり、打った文字のままの文字の連なり、記号 1 文字を、コアが語として足します。これらの ID とコストも辞書のデータが決めます。
- 文頭から文末までの最小コスト経路を求め、隣り合う 2 語の組が境界の規則で 1 のところで文節を区切ります。これが変換の計画（`Engine::plan`）で、文節の範囲、前後の語の文脈、最初に表示する表記を持ちます。
- 文節の候補一覧（`Engine::list`）は、その文節に初めて注目が来たときに作ります。計画が一覧の内容を決めるので、いつ作っても同じ一覧になります。1 回のキーで作る一覧は多くても一つで、Space は計画と先頭の文節の一覧だけを作ります。注目が来なかった文節は、計画の表記のまま確定されます。
- 一覧は、その読みの区間の格子で経路をコストの低い順に列挙して作ります（前後の語の文脈つき）。列挙は、辞書が決める幅（最小コストからの差。`path_cost_margin`）までで打ち切ります。区間に一致する項目は、幅に関係なくすべて足します。計画の表記は必ず先頭です。
- 先頭の表記が読みの数字を打ったまま含むときは、その数字を全角、漢数字（百二十三）、漢数字の桁ごと（一二三）にした形を足します（3人 に対して ３人、三人）。文字種の 5 形（ひらがな、カタカナ、半角カタカナ、全角英数、半角英数）は別の生成器が足します。同じ表記は一つにします。
- 順位付けは生成と別の段です。辞書から得た候補をコスト順に並べ、文字種の形をその後ろに置きます。境界の規則で、最小コストの候補より多くの文節に割れる候補（語を並べただけで一文節にならないもの）は、辞書の候補の中で後ろに回します。辞書の候補より、読みをそのまま残す経路のほうが低コストなら（辞書に候補がない場合を含む）、ひらがなが先頭になります。
- 伸縮では、注目文節の読みを固定して一つの文節として一覧を作り、後ろの読みを文頭として計画し直します。前の文節には触れません。
- 既定の機能フラグ（`0`）では学習、履歴、文脈、乱数、時刻を一切使わず、同じ読みは常に同じ結果になります。`SOH_FEATURE_WORK_CONTEXT` / `SOH_FEATURE_SESSION_ADAPTATION` を有効にしたセッションだけで、セッション内のメモリに閉じた作業文脈（一時語彙生成と上限付き加点）や明示選択の短期適応が働きます。開いている変換の候補一覧と順序は途中で変えません。

### 順位付けの段（`DictionaryFirstRanker` と `PairRanker`）

`Ranker` は、文節の候補を並べるほかに、次を求めることができます（`Ranker::needs`。既定はどれも使わず、追加の計算もしません）。

- 文全体の経路の上位 N 件（`SentencePath`: 語の並び、文節の区切り、コスト）。`Ranker::choose_sentence` で、表示する経路を選べます。選んだ経路の区切りが文節になり、その表記が各文節の先頭の候補になります。経路や候補を新しく作ることはできません。
- 文節の候補を並べるときの、文の中での位置（`SegmentRequest::sentence`: 上位の経路、選んだ経路、何番目の文節か）。前後の文節の語は、選んだ経路から読めます。
- 候補ごとの語の並び（`Candidate::words`）。

`Engine::with_dictionary` は、辞書に順位付け節（`section::RANKING`）が入っていれば `PairRanker` を装着し、入っていなければ（組み込み辞書や版 1 辞書など）`DictionaryFirstRanker` を使います。`PairRanker` は辞書のイメージを `Arc` で共有し、起動時の追加確保なしで `section::RANKING` を二分探索して加点します（語幹照合、計算量有界の複合語分解、`て`/`で` 直後の標準補助動詞 10 種のガード、`DictionaryFirstRanker` の全不変条件を維持）。

上限（どれも暫定で、測定に基づく値ではありません。`soh_core::limits`）:

| 定数 | 値 | 意味 |
| --- | --- | --- |
| `MAX_READING_CHARS` | 256 | これを超える読みは探索せず、一つの文節にして読みとカタカナだけを候補にする（契約 4.5） |
| `MAX_UNKNOWN_KANA_CHARS` | 16 | 項目にないかなを一語として扱う最長。これより長い連なりは複数の語でつなぐ |
| `MAX_ENTRY_NODES_PER_POSITION` | 4096 | 読みの一つの位置から始まる項目を格子に入れる数（読みごとにコストの低い順） |
| `MAX_PATH_CANDIDATES` | 32 | 一つの文節で、経路から取る表記の数 |
| `MAX_COMPOSED_PATH_CANDIDATES` / `MAX_COMPOSED_WITH_BASE_BEST` | 12 / 4 | そのうち、非分割の複数語（`Composed`）経路の上限（最安が複数語のとき 12、最安が 1 語の `BaseVocabulary` のとき 4） |
| `MAX_SPLIT_PATH_CANDIDATES` / `MAX_SPLIT_COMPOSED_CANDIDATES` | 8 / 4 | 最小コストの経路より多くの文節に割れる経路の上限（4 文字以上の 1 語 `BaseVocabulary` 最安時は 8、複数語最安または 3 文字以下の 1 語最安時は 4） |
| `MAX_EXACT_ENTRY_CANDIDATES` | 256 | 文節の読みに一致する項目を候補にする数 |
| `MAX_NEXT_BEST_STEPS` / `MAX_NEXT_BEST_QUEUED` | 2048 / 32768 | 一つの文節で経路の列挙に使う手数と、待ち行列に入れる部分経路の数 |
| `MAX_RERANK_N` | 64 | `PairRanker` が文全体の経路として要求する上位件数の上限 |
| `MAX_DECOMPOSE_CHARS` / `MAX_DECOMPOSE_STEPS` | 16 / 512 | `PairRanker` が複合語を辞書の複数語へ分解する最長文字数と探索手数上限 |
| `MAX_RECONVERT_CHARS` | 64 | 再変換の対象の長さ（契約 4.7） |
| `MAX_CONTEXT_BYTES` / `MAX_CONTEXT_CHARS` | 4096 / 1024 | 作業文脈スナップショットの上限。超過時はキャレット側の末尾を UTF-8 文字境界で切り出す（契約 4.9） |
| `MAX_CONTEXT_TERMS` / `MAX_EPHEMERAL_ENTRIES` | 128 / 32 | 作業文脈から抽出する内容語（および活用語幹）と一時語彙の上限（同一スナップショット内で重複排除） |
| `MAX_ADAPTATION_ENTRIES` | 64 | セッション内メモリ限定の明示選択短期適応 LRU 上限（契約 4.10） |
| `CONTEXT_PLAN_PATHS` | 30 | 作業文脈または短期適応が有効なときに文全体の計画で調べる上位経路数の下限 |
| `LM_RERANK_TOP_K` / `LM_RERANK_BUDGET_MS` / `LM_RERANK_ALPHA` | 8 / 80 / 280.0 | `LM_RERANK` 有効時に基本順位上位から採点する経路数、1 変換あたりの時間予算（ms）、無文脈時の対数尤度差コスト換算係数（`v0.1.0`〜`v0.2.0` は `200.0`、`v0.2.1` 以降 `280.0`；左文脈条件付け時 `LM_CTX_RERANK_ALPHA` は `350.0`、無文脈個人学習ユニグラム常識拒否権 `LM_UNIGRAM_OVERRIDE_VETO_NATS` は `5.5` nats；契約 4.11） |
| `MAX_LEARNER_UNIGRAMS` / `MAX_LEARNER_PAIRS` / `MAX_LEARNER_HISTORY` / `MAX_LEARNER_FILE_BYTES` | 2048 / 2048 / 16 / 4 MiB | `PersonalLearner` の単文節・直前文節ペア LRU 上限、取消履歴件数上限、`.sohlearn` ファイルサイズ上限（契約 4.12） |

1 回のキーの仕事の上限は、256 単位までの読みの格子と最小コスト経路（または `PairRanker` 時は上位 `min(N, 64)` 経路）が一つ、上の手数までの一覧が一つです（伸縮は、固定した文節の一覧と、後ろの読みの計画）。

## 辞書ファイル

`soh-dict` が作り、`soh_engine_new_with_dictionary` が開きます。形式の版は **2**（版 1 も後方互換でそのまま開けます）です。配置は [`soh-core/src/dict/format.rs`](soh-core/src/dict/format.rs) と [`soh-core/src/dict/ranking/mod.rs`](soh-core/src/dict/ranking/mod.rs)、テキスト形式は [`soh-core/src/dict/compile/mod.rs`](soh-core/src/dict/compile/mod.rs) の先頭にあります。

- 版 2 は 272 バイトのヘッダー（先頭 256 バイトは版 1 と同一、オフセット `256..272` に 10 番目の節 `section::RANKING` の `(offset u64, length u64)` を追加）と 10 の節（名前、接続行列、境界のビット列、読みの索引、読みの文字列、項目、表記の文字列、表記の索引、表記から項目への参照、順位付け表）。版 1（256 バイトヘッダー・9 節）は順位付けなしとして開けます。
- `section::RANKING` は先頭 36 バイトのミニヘッダー（版・語数・語幹数・組数・最長語幹文字数・N/B/P・窓幅とフラグ）に続けて、4 バイト境界で整列した 5 配列（`words`・`stem_index`・`stem_word_refs`・`pairs`・`string_pool`）を持ちます。順位付け表がない辞書では長さ 0 です。
- 索引は文字列のバイト順（組は `(target_id, cue_id)` 昇順）に並べた固定長の記録で、二分探索で引きます。開くときに項目ごとの確保はしません。ファイルは macOS / Linux / Windows でゼロコピーの読み取り専用 `mmap`（OS クリーンページキャッシュ共有、失敗時は単一確保ヒープへ自動フォールバック）として開き、`soh-core` は `#![forbid(unsafe_code)]` のまま `Arc<dyn AsRef<[u8]> + Send + Sync>` 経由で参照します。`Dictionary::check_header` は先頭 256 バイト（`HEADER_BYTES`）で版 1・版 2 の両方を検査できます。
- 開くときに、識別子、版、ヘッダー長、大きさ、全体の検査値、節の表（および順位付け節のミニヘッダーと配列範囲）の整合を調べます。合わなければ `SOH_STATUS_DICTIONARY` です。記録の一つ一つの検査（`Dictionary::verify`、`soh-dict verify`）は項目数に比例するので、開くときには行いません。読み出しはすべて範囲を検査するので、内容が壊れていても、範囲外の読み出しや panic にはなりません。
- 候補の列挙の幅（`path_cost_margin`、オフセット 100）と未知かな語の最長文字数（`unknown_kana_max_chars`、オフセット 248）は、ヘッダーの予約欄に置いています（0 はそれぞれ「幅なし」「コアの上限（16 文字）」）。

```sh
cargo run -p soh-dict -- compile --meta META --entries ENTRIES [--entries MORE]... \
    --connection CONNECTION --boundary BOUNDARY --output FILE
cargo run --release -p soh-dict -- from-mozc --source DIR --output FILE --label NAME \
    [--without-manual-words] [--without-emoji] [--extra-words FILE]... \
    [--ranking-pairs FILE] [--ranking-preferences FILE] \
    [--rerank-n N] [--pair-bonus B] [--pref-bonus P] \
    [--pair-window W] [--no-rerank-decompose] [--no-guard-te-aux] [--no-morphosyntax]
cargo run -p soh-dict -- verify FILE
cargo run -p soh-dict -- info FILE
```

### Mozc の OSS 辞書のデータからの変換（`from-mozc`）

`DIR` は上流のツリーを置いたディレクトリです（`DIR/src/data/dictionary_oss/…`）。読むファイル、各ファイルの意味、この変換が独自に決めていることは [`soh-dict/src/mozc/own_rules.rs`](soh-dict/src/mozc/own_rules.rs) と [`soh-dict/src/mozc/mod.rs`](soh-dict/src/mozc/mod.rs) にあります。Mozc のコードは実行もリンクもしません。

読むファイル（`DIR` からの相対パス）:

- `src/data/dictionary_oss/dictionary00.txt`〜`dictionary09.txt`、`id.def`、`connection_single_column.txt`、`dictionary_filter.tsv`、`aux_dictionary.tsv`
- `src/data/rules/segmenter.def`、`boundary.def`
- `src/data/dictionary_manual/places.tsv`、`words.tsv` と `src/data/rules/user_pos.def`（上流のビルドが OSS 辞書へ足している語。`--without-manual-words` で読まない）
- `src/data/emoji/emoji_data.tsv`（絵文字の表記と読み。`--without-emoji` で読まない）
- `--extra-words FILE`（任意・複数回指定可。独自 Apache-2.0 現代ビジネス・開発・AI・地名補助語彙 `data/dictionary/supplement.tsv`、316 項目）および `--sudachi-csv FILE`（衝突安全・境界エネルギー保護付き `SudachiDict` 語彙 159,968 項目、`rules 15`）
- `--ranking-pairs FILE` / `--ranking-preferences FILE`（任意。語の組み合わせ表と単独優先表の TSV。指定時のみ `section::RANKING` へ格納し、ハッシュ用の入力と規則に含める）

この変換が独自に決めていること（コマンドの出力に全部出て、辞書の名前のハッシュに入ります）:

- `boundary.def` の罰則（文頭の語、文末の語の品詞ごとのコスト）は、接続行列の文頭の行と文末の列に足し込みます。辞書の形式は変えていません。文頭・文末の ID を使う語がないことを確かめたうえで行うので、「文頭の語と文末の語のコストに罰則を足す」のと同じ合計になります（罰則をこの位置に足すという読み方は、比較用の試作の記録と同じです。上流の変換器のその箇所のソースは取得物に含まれておらず、ここでは確かめていません）。コアは、伸縮で固定した文節とその後ろの読みも文頭として扱うので、そこにも同じ罰則がかかります。
- コアが作る語の品詞とコスト: 項目にないかなの連なりと打った文字のままの連なりは未知語の品詞（`名詞,サ変接続`）、数字の連なりは `名詞,数,アラビア数字`、記号は `記号,一般`。コストと未知かな語の最長文字数は `mozc/own_rules.rs` の定数です（下の表）。
- 候補の列挙の幅は 7000 です。
- 境界の規則を一つ足しています: 数字の連なりと助数詞の間では文節を区切りません（`3人` を一つの文節にする。`segmenter.def` はここで区切ります）。
- 読みに含まれる全角チルダ（U+FF5E `～`）は、コアのローマ字表が `~` から作る波ダッシュ（U+301C `〜`）へ書き換えます。表記は元データのまま残します（U+FF5E のままだと打鍵から引けないため）。
- `emoji_data.tsv` の絵文字項目は `記号,一般` の品詞と高コスト（`EMOJI_COST` / ZWJ 結合は `EMOJI_ZWJ_COST`）で足します。読みは U+FF5E→U+301C 正規化のうえ、ひらがな（`ぁ..=ゖ`, `ゝ`, `ゞ`）と長音記号 `ー`（U+30FC）のみで構成されるものだけを採用し、数字や ASCII・記号の入力へ絵文字が混ざるのを防ぎます。

辞書の名前は `NAME+<12 桁>` になります。12 桁は、読んだファイルの一覧（`<sha256>  <パス>` の行。コマンドが `input:` として出すもの）と上の独自の決まりの文面をつないだものの SHA-256 の先頭です。同じ入力からは同じバイト列のファイルができます。

確認: 変換した境界の表（2,672 × 2,672）と、罰則を足した接続行列を、Python の `re` で書いた別の実装（上流の生成スクリプトの範囲の作り方をそのまままねたもの）と全件で突き合わせ、独自の規則で変えた 8 件のほかに違いがないことを確かめました（2026-11-29、`google/mozc@add20269`。確認用のスクリプトはリポジトリに入れていません）。

### コスト定数と候補幅の根拠（暫定）

`soh-dict/src/mozc/own_rules.rs` と `soh-core/data/builtin/meta.tsv` が設定している定数です。いずれも自作の最小例で挙動を確かめて置いた**暫定値**であり、評価セットでの最適化や品質の根拠ではありません。

| 置き場所・定数 | 値 | 役割と根拠になった自作の例 |
| --- | --- | --- |
| `mozc::UNKNOWN_KANA_COST` | `3_500` | 辞書にないかな列 1 語の基本コスト。`UNKNOWN_KANA_COST_PER_CHAR` と合わせて 3〜4 文字の未知語（`へにょ` `もふもふ` `ぴょるん` `ぐにょり`）が断片の連結（`経にょ` 約 12,189、`ピョルん` 約 14,294、`モフモ付` 約 15,514）より低コストになるよう調整（文頭〜文末の接続込みで 3 文字 11,947、4 文字 14,247）。同時に 2 文字以上の通常語（`へぼ` `ふぐ` `あゆ` 等）は辞書語が勝つ水準に保つ |
| `mozc::UNKNOWN_KANA_COST_PER_CHAR` | `2_300` | 未知かな語の 1 文字あたりコスト。通常文の 1 文字あたり（約 1,300〜1,500）および未知語に隣接する助詞の接続差（`名詞,一般→は→未知語` +1,377、`サ変接続→は→未知語` +1,736、`も` 最大 +1,998）を上回る値にした。1,300 では `これはへにょです` や `ねこはもふもふだ`、`わたしはへにょがすき`、`へぼいぬ`、`ふぐあゆ` で助詞や短語が未知語へ吸い込まれたが、2,300 では `これは｜へにょです`、`猫は｜もふもふだ`、`私は｜へにょが｜好き`、`ヘボ｜犬`、`フグ｜鮎` になる |
| `mozc::UNKNOWN_KANA_MAX_CHARS` | `6` | 1 語の未知かな語の最長文字数。7 文字以上は複数語に分かれて基本コストが重なるため、長い未知列や通常文の区間が 1 語の未知語で飲み込まれるのを防ぐ（6 文字の `へにょへにょ` `へにょぽよん` は 1 語のまま残る） |
| `mozc::NUMBER_COST` | `3_000` | 2 桁以上の ASCII 数字列のコスト。データ内の 1 桁数字（`0`〜`9`: 1,904〜3,378）と同水準に置き、`100えん`（`100円`）や `2026ねん`（`2026年`）が助数詞と自然につながる |
| `mozc::LITERAL_COST` | `6_000` | 英字や非 ASCII など打ったまま残す列のコスト。同じ読みで辞書項目と競合しないため、`Macをつかう` 等で周囲の助詞とつながる標準的な名詞コスト帯に置いた |
| `mozc::SYMBOL_COST` | `3_000` | 辞書に項目がない記号 1 文字のコスト。辞書にある記号（`〜` の `～` 等、1,465 前後）より高く、辞書項目があればそちらが優先される |
| `mozc::PATH_COST_MARGIN` | `7_000` | 文節内で最小コスト経路からこの差以内の経路だけを候補に列挙する幅。データのコストは $-\ln(p)\times 500$ 相当で、7,000 は確率比約 100 万倍。`ぽすたーをする` の「する」で `刷る`（+4,203）や `掏る`（+6,286）を残しつつ、低確率の組合せ爆発を抑える。なお文節の読みに完全一致する単一項目は幅に関係なく列挙する |
| `mozc::EMOJI_COST` | `31_000` | `emoji_data.tsv` の通常（非 ZWJ）絵文字の単語コスト。基本辞書の最大単語コスト（18,271）およびフィルタ後の全絵文字読み 4,633 件での通常変換コスト最大値（30,722）を上回る値にした。9,500（文頭・文末接続込み 11,745）では `ときどきくもり`（11,848）や `ちゃいろいくつ`（11,883）など 651 件で絵文字が 1 位を奪ったが、31,000 では全 4,633 件で 1 位変化 0 件かつ文中変換（`あついひ`、`みずをのむ` 等）にも割り込まない。一方、文節の読みに完全一致する項目列挙は `PATH_COST_MARGIN` の外でも効くため、`ほのお`（1 位 `炎`、`🔥` 候補内）や `すし`（1 位 `寿司`、`🍣` 候補内）で選べる |
| `mozc::EMOJI_ZWJ_COST` | `31_500` | ZWJ（U+200D）を含む結合絵文字の単語コスト。`EMOJI_COST` より高く置くことで、同じ読み（例 `ほのお`、`はーと`）の候補一覧で単一絵文字（`🔥`、`❤️`）が ZWJ 結合絵文字（`❤️‍🔥` 等）より先に並ぶ |
| `generate::COMPOSED_PATH_COST_MARGIN` / `BASE_BEST_COMPOSED_MARGIN` / 分割幅 | `4_500` / `3_200` / `3_000`・`3_800` | `LatticeGenerator` で最安以外の複数語（`Composed`）経路を絞る幅（辞書の `path_cost_margin` 指定時のみ適用・上限は辞書幅）。1 語完全一致（`BaseVocabulary`）が最安のときは非分割 `Composed` を `3_200`（上限 4 件）、3 文字以下の分割を `3_000`（上限 4 件）とし、`すし`（`巣し`/`す氏`）・`ごはん`（`5版`/`ご半`）・`かんじ`（`間じ`/`感時`）の末尾雑音を除きつつ `にほん`（`2本`）・`いちご`（`1語`）や 4 文字以上の分割（`こうする`→`こう刷る`）を保つ。複数語が最安のときは非分割を `4_500`（上限 12 件）、分割を `3_800`（既に境界を含む 1 文節化時は `3_000`、上限 4 件）とし、`うっている`（`売って入る`/`打って要る`）や `けっこうよくなってる` の末尾雑音を除きつつ `売っている`〜`伐っている`・`廃車に`・`仕方が無い` 等を保つ。1 語完全一致の項目列挙（`MAX_EXACT_ENTRY_CANDIDATES`）と文全体の計画（`Engine::plan`）には一切影響しない |
| `candidate::BASE_BEFORE_EMOJI_MARGIN` / `COMPOSED_BEFORE_EMOJI_MARGIN` | `3_500` / `2_500` | 文節に完全一致の絵文字（`BaseVocabulary` かつ `text::is_emoji_surface`）があるとき、最安の非絵文字辞書候補からこの差以内の通常語・複合語を絵文字より前に保ち、それ以降の稀少語や連結候補（`巣し`・`す死`・`ご半` 等）より前に絵文字を並べる幅。非絵文字候補がある限り絵文字は先頭にならない（1 位不変） |
| `ranking::HIGH_COST_DIGIT_COMPOSED_MARGIN` | `3_000` | 読みに ASCII 数字がなく、かつ最安の非絵文字辞書候補が非数字の `BaseVocabulary` であるとき、かな由来のアラビア数字語を含む 3 語以上の `Composed` 候補（例 `にほんご` の `2本語`、`にほんじん` の `2本人`）のうちこの差を超えるものを辞書候補末尾（文字種候補の前）へ回す幅。近コストの数詞複合語（`2千年`・`1万円` 等）は維持し、語は禁止・削除しない |
| `context::CONTEXT_WORD_BONUS` / `CONTEXT_EXACT_SEGMENT_BONUS` / `ADAPTATION_BONUS` / `ADAPTATION_CROSS_BOUNDARY_BONUS` / `EPHEMERAL_CANDIDATE_COST` | `1_400` / `4_500` / `6_000` / `1_400` / `4_500` | `WORK_CONTEXT` の語・語幹一致加点（`打つ`→`打っている` +501 を逆転しつつ `東京`→`東京と` +1,480 の複合語分割を抑制）、基準境界と一致する文節完全一致加点（`刷る` +4,203・`損ね` +632・`ソウ` +2,680 を逆転）、`SESSION_ADAPTATION` の明示選択加点（文脈より優先しつつ境界変化時は `1_400` に抑える）、および辞書外一時語彙の基本コスト |
| `builtin/meta.tsv` の各値 | `unknown_kana` `4000 1800`、`number` `1000`、`literal` `1000`、`symbol` `1500`、`path_cost_margin` `8000` | 組み込み人工辞書（手付けの相対コスト、名詞 2,000〜5,000、助詞 200〜800）用の値。契約 4.4 の必須人工例（`へにょ`、`3にん`、`123`、`Mac`、`きょうはいしゃにいく` 等）が所定の分割と候補幅で動くように設定 |

## 測定の道具

`soh-ffi/examples/measure.rs` は、C ABI の関数だけを使って、エンジン作成の時間、常駐メモリ、打鍵・変換・伸縮・注目の移動・確定の時間を出します。打つのは、このプログラムに書いた人工の文です。

```sh
cargo run --release -p soh-ffi --example measure -- --dictionary FILE [--rounds N] [--show]
cargo run --release -p soh-ffi --example measure            # 組み込みの辞書
```

数字は、そのプログラムを、その機械で、その辞書で動かしたときのものです。キーを押してから画面に出るまでの時間ではなく、製品の性能の主張には使いません。

## 決まりごと

- 生成と順位付けは別の trait。順位付けは候補の並び（添字の順列）だけを返し、候補を足す・消す・書き換えることはできない。
- 生成器は `Engine::with_parts` で差し替え・追加できる。一時語彙生成器（`context::EphemeralVocabularyGenerator`）は `SessionFeatures::WORK_CONTEXT` が有効なセッションだけで `CandidateSource::EphemeralVocabulary` を生成する（既定フラグ `0` では一切出力しない）。
- 境界へ出す位置と長さは UTF-16 コード単位で、コアの中で計算する。UTF-8 のバイト位置は外へ出さない。
- 文字列はセッションのメモリにだけ置く。ログ、ファイル、通信へ出さない。`println!` などを製品コードに置かない（`soh-dict` が出すのは件数と辞書の名前だけ）。
- `soh-core` はファイル I/O、スレッド、グローバルな可変状態を持たない。ファイル I/O を行うのは `soh-ffi` の起動時・バックグラウンド API（`soh_engine_new_with_dictionary`、`soh_lm_open`、`soh_learner_open_file`、`soh_learner_save_file`、`soh_learner_delete_file`）と `soh-dict` だけ。第三者のデータは `crates/` に置かない（テストは、同じ形式で書いた人工のデータを使う）。グローバルな状態は、下の panic hook と、その設定を一度きりにする `Once`（どちらも `soh-ffi`）だけ。
- `soh-ffi` の全関数は `catch_unwind` の内側で動く。null の検査、poisoned の検査、引数の内容の検査の順。テスト用に panic を起こす仕組み（`soh-ffi/src/fault.rs`）は `#[cfg(test)]` だけで、静的ライブラリには入らない。
- panic の内容は出力しない。最初のエンジン作成が、何も書かない panic hook を一度だけ設定する（`soh-ffi/src/lib.rs` の `silence_panic_output`）。副作用: hook はプロセス全体のものなので、同じ標準ライブラリを共有する Rust コードの panic は、Soh の外で起きたものも以後すべて無出力になる。
- この hook は `#[cfg(test)]` では入らない。`soh-ffi` をライブラリとして使う Rust の統合テストでは入るので、失敗表示を panic に頼るテストは crate 内の単体テストにするか、`harness = false` にする。
- 同音語の誤りを、正しい語を消したり禁止したりして直さない。

## 確認

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
scripts/build-core.sh          # target/release/libsoh_ffi.a（macOS でリンクする側は -framework Accelerate が必要）
scripts/build-lm.sh --fetch    # target/lm/system.sohlm (Soh-LM v5 102.4 MB Apache-2.0) + notices/
nm -gU target/release/libsoh_ffi.a 2>/dev/null | grep -c ' T _soh_'   # ヘッダーの 35 関数だけ
```

テストの置き場所:

- `soh-core/src/**`（単体）: 辞書の形式と変換器（壊れた入力、エラーの行番号）、格子と経路の列挙、順位付け、生成器、打鍵の記録、Control の表。
- `soh-core/tests/romaji.rs`: ローマ字かな、数字、記号、大文字以降、`tch`、数字の間の区切り（契約 4.3）。
- `soh-core/tests/state_machine.rs`: 契約 4.1 の表の各行、Control の表、修飾付きキーの扱い。
- `soh-core/tests/required_examples.rs`: 契約 4.4 の表の全行、文字種の例、伸縮の例、UTF-16 の範囲。
- `soh-core/tests/segments.rs`: 一覧の固定、注目の移動、伸縮、`choose`、古い選択の拒否、一覧を出す時機、読みの上限。
- `soh-core/tests/candidates.rs`: 一覧の内容と順序、5 種の文字種、数字の別表記、打鍵の綴りとローマ字への置き換え、決定性。
- `soh-core/tests/lazy_lists.rs`: 1 回のキーで作る一覧が多くても一つであること、いつ作っても同じ一覧になること、注目が来なかった文節の確定。
- `soh-core/tests/ranking_hooks.rs`: 順位付けの段に渡す文全体の経路、経路の選択、文の中での位置、候補の語。
- `soh-core/tests/input_mode.rs`、`reconvert.rs`: 入力モードと再変換。
- `soh-core/tests/context_adaptation.rs`: 機能フラグ、作業文脈、一時語彙、超過長切り出し、明示選択の短期適応・LM 再順位付け・永続個人学習（`PersonalLearner`）と強制確定・取消・文字種切替の非学習、開いている変換の固定、セッション分離。
- `soh-core/tests/no_loss.rs`: 疑似乱数の打鍵列で、打った文字が確定か未確定のどちらかに 1 回だけ残ること。
- `soh-core/tests/common/mod.rs`: 上のテストが使う補助。応答のたびに、文節の範囲が重ならず、隙間がなく、合計が未確定文字列に一致することを調べる。
- `soh-ffi/src/tests.rs`: C ABI 版 6 全 35 関数（null、不正値、検査の順序、ゼロ埋め、借用の寿命、文節と候補の読み出し、辞書・LM・`.sohlearn` 個人学習ファイルの原子保存/`0600` 権限/破損拒否、panic と poison、先行解放、複数セッション共有、`system.sohdict` + `system.sohlm` 結合確認）。
- `soh-ffi/tests/panic_output.rs`: 製品構成（`cfg(test)` なし）で、エンジン作成後の panic が stderr へ何も出さないこと。libtest ではない単独のプログラムで、自分自身を子プロセスとして 2 回動かす（hook なしの対照と、`soh_engine_new` の後）。`soh_*` 関数の内側で起きる panic は製品構成では起こせないので、ここでは確認していない。
- `soh-dict/src/*.rs`（単体）: Mozc の形式で書いた人工のデータでの変換（除外、追加、罰則の足し込み、境界の表、エラーの行番号）、照合器、SHA-256 の標準の試験値。
- `soh-dict/tests/cli.rs`: コマンドとして、組み込みのソースを変換した結果がコアの埋め込みとバイト単位で同じこと、`verify` と `info`、エラーの報告に本文が出ないこと。
- `soh-dict/tests/from_mozc.rs`: 上流の配置で書いた人工のデータを `from-mozc` で変換する（名前とハッシュ、再現性、エラー）。取得済みの実データを変換する確認は `ignore` を付けてあり、`downloads/dict/mozc` がなければ飛ばす。実行は `cargo test --release -p soh-dict -- --ignored`。
