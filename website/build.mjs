#!/usr/bin/env node
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const SRC = path.join(__dirname, "src");
const DIST = path.join(ROOT, "website", "dist");
const BRAND = path.join(ROOT, "assets", "brand");

const SITE_URL = "https://soh.elsoul.nl";
const GITHUB_URL = "https://github.com/elsoul/soh";
const RELEASES_URL = `${GITHUB_URL}/releases`;

function shortHash(filePath) {
  return crypto.createHash("sha256").update(fs.readFileSync(filePath)).digest("hex").slice(0, 8);
}
const CSS_HASH = shortHash(path.join(SRC, "styles.css"));
const JS_HASH = shortHash(path.join(SRC, "app.js"));

function copyFileSync(src, dst) {
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.copyFileSync(src, dst);
}

function bi(en, ja) {
  return `<span class="en-only">${en}</span><span class="ja-only">${ja}</span>`;
}

function codeBlock(label, code) {
  const escaped = code
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
  return `<div class="code-block">
  <div class="code-head">
    <span>${label}</span>
    <button type="button" class="copy-btn" data-copy-target>${bi("Copy", "コピー")}</button>
  </div>
  <pre><code>${escaped}</code></pre>
</div>`;
}

function navLink(href, en, ja, active) {
  const cur = active === href ? ' aria-current="page"' : "";
  return `<a href="${href}"${cur}>${bi(en, ja)}</a>`;
}

function renderLayout({ title, description, canonicalPath, activeNav, body }) {
  const canonical = `${SITE_URL}${canonicalPath}`;
  const navItems = [
    ["/architecture/", "Architecture", "アーキテクチャ"],
    ["/benchmarks/", "Benchmarks", "ベンチマーク"],
    ["/privacy/", "Privacy", "プライバシー"],
    ["/roadmap/", "Roadmap", "ロードマップ"],
    ["/download/", "Download", "ダウンロード"],
  ];

  return `<!DOCTYPE html>
<html lang="en" data-theme="dark" data-lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${title}</title>
  <meta name="description" content="${description}">
  <link rel="canonical" href="${canonical}">
  <link rel="icon" type="image/svg+xml" href="/assets/logos/soh-symbol-ruby.svg">
  <link rel="apple-touch-icon" href="/assets/soh-icon-1024.png">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="Soh">
  <meta property="og:title" content="${title}">
  <meta property="og:description" content="${description}">
  <meta property="og:url" content="${canonical}">
  <meta property="og:image" content="${SITE_URL}/assets/soh-ogp-1200x630.png">
  <meta property="og:image:width" content="1200">
  <meta property="og:image:height" content="630">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="${title}">
  <meta name="twitter:description" content="${description}">
  <meta name="twitter:image" content="${SITE_URL}/assets/soh-ogp-1200x630.png">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500;600&family=Geist:wght@400;500;600;700&family=Noto+Sans+JP:wght@400;500;600;700&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="/assets/styles.css?v=${CSS_HASH}">
  <script>
    (function () {
      try {
        var savedTheme = localStorage.getItem("soh-theme");
        var theme = savedTheme === "light" || savedTheme === "dark" ? savedTheme : "dark";
        document.documentElement.setAttribute("data-theme", theme);
        var savedLang = localStorage.getItem("soh-lang");
        var lang = savedLang === "ja" || savedLang === "en"
          ? savedLang
          : ((navigator.language || "").toLowerCase().startsWith("ja") ? "ja" : "en");
        document.documentElement.setAttribute("data-lang", lang);
        document.documentElement.setAttribute("lang", lang);
      } catch (e) {}
    })();
  </script>
</head>
<body>
  <header class="site-header">
    <div class="container nav-inner">
      <a class="brand" href="/">
        <img class="dark-only" src="/assets/logos/soh-symbol-ruby-inverse.svg" alt="Soh" width="26" height="26">
        <img class="light-only" src="/assets/logos/soh-symbol-ruby.svg" alt="Soh" width="26" height="26">
        <span class="brand-name">Soh</span>
        <span class="brand-kana">ソウ</span>
      </a>
      <nav class="nav-links" aria-label="Primary">
        ${navItems.map(([h, en, ja]) => navLink(h, en, ja, activeNav)).join("\n        ")}
      </nav>
      <div class="nav-actions">
        <button type="button" class="icon-btn" data-lang-toggle aria-label="Toggle language">日本語</button>
        <button type="button" class="icon-btn" data-theme-toggle aria-label="Switch theme">☀</button>
        <a class="nav-github" href="${GITHUB_URL}" target="_blank" rel="noopener">GitHub</a>
        <a class="nav-cta" href="/download/">${bi("Download v0.1", "v0.1 入手")}</a>
        <button type="button" class="icon-btn mobile-menu-btn" data-mobile-menu aria-expanded="false" aria-controls="mobile-drawer" aria-label="Menu">☰</button>
      </div>
    </div>
  </header>
  <div id="mobile-drawer" class="mobile-drawer">
    <nav aria-label="Mobile navigation">
      ${navItems.map(([h, en, ja]) => navLink(h, en, ja, activeNav)).join("\n      ")}
      <a href="${GITHUB_URL}" target="_blank" rel="noopener">GitHub ↗</a>
    </nav>
  </div>

  <main>
${body}
  </main>

  <footer class="site-footer">
    <div class="container footer-inner">
      <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
        <a class="brand" href="/">
          <img class="dark-only" src="/assets/logos/soh-symbol-ruby-inverse.svg" alt="Soh" width="22" height="22">
          <img class="light-only" src="/assets/logos/soh-symbol-ruby.svg" alt="Soh" width="22" height="22">
          <span class="brand-name" style="font-size:14px;">Soh</span>
        </a>
        <span>© 2026 ELSOUL LABO B.V. · Apache-2.0</span>
      </div>
      <div class="footer-links">
        <a href="/architecture/">${bi("Architecture", "アーキテクチャ")}</a>
        <a href="/benchmarks/">${bi("Benchmarks", "ベンチマーク")}</a>
        <a href="/privacy/">${bi("Privacy", "プライバシー")}</a>
        <a href="/roadmap/">${bi("Roadmap", "ロードマップ")}</a>
        <a href="/download/">${bi("Download", "ダウンロード")}</a>
        <a href="${GITHUB_URL}" target="_blank" rel="noopener">GitHub</a>
      </div>
    </div>
  </footer>
  <script src="/assets/app.js?v=${JS_HASH}" defer></script>
</body>
</html>
`;
}

// ---------- PAGE 1: HOME ----------
const homeBody = `
  <section class="hero hero-atmosphere">
    <div class="container hero-grid">
      <div>
        <div class="eyebrow-pill">
          <span class="ruby-dot"></span>
          <span>${bi("v0.1.0 · macOS &amp; Ubuntu Linux · Apache-2.0", "v0.1.0 · macOS・Ubuntu Linux 対応 · Apache-2.0")}</span>
        </div>
        <h1 class="hero-title">${bi("Japanese input<br>that reads intent.", "意図を読む、<br>日本語入力。")}</h1>
        <p class="hero-lead">${bi(
          "Local-first Japanese IME in Rust with a 39.2 MB on-device language model for macOS &amp; Linux — reading your preceding paragraph in ~15 ms with zero network calls.",
          "単一のメモリ安全な Rust コアと 39.2 MB の超軽量ローカル言語モデルで、直前段落の文脈を読みながら約 15 ms・完全オフラインで変換する macOS / Linux 向け日本語 IME。"
        )}</p>
        <div class="btn-row">
          <a class="btn btn-primary" href="/download/">${bi("Download Soh", "Soh をダウンロード")}</a>
          <a class="btn btn-secondary" href="/architecture/">${bi("Explore architecture", "仕組みを見る")}</a>
        </div>
        <div class="platform-strip">
          <span class="platform-chip">
            <img class="os-macos dark-only" src="/assets/sources/macos-wordmark-dark-import.svg" alt="macOS">
            <img class="os-macos light-only" src="/assets/sources/macos-wordmark-light-import.svg" alt="macOS">
          </span>
          <span class="sep-dot">·</span>
          <span class="platform-chip">
            <img class="os-ubuntu dark-only" src="/assets/sources/ubuntu-circle-of-friends-white.svg" alt="Ubuntu">
            <img class="os-ubuntu light-only" src="/assets/sources/ubuntu-circle-of-friends-ink.svg" alt="Ubuntu">
            <span>Ubuntu 26.04</span>
          </span>
          <span class="sep-dot">·</span>
          <span>${bi("Open Source · 0 Bytes Network", "オープンソース · 通信ゼロ")}</span>
        </div>
      </div>

      <div class="ime-stage" id="ime-demo">
        <div class="scenario-tabs" role="tablist" aria-label="Interactive conversion examples">
          <button type="button" class="scenario-tab" role="tab" aria-selected="true">宇宙鉱石</button>
          <button type="button" class="scenario-tab" role="tab" aria-selected="false">アクティベーション待ち</button>
          <button type="button" class="scenario-tab" role="tab" aria-selected="false">仕様書を改訂</button>
          <button type="button" class="scenario-tab" role="tab" aria-selected="false">早く行かなきゃ</button>
        </div>

        <div class="editor-window">
          <div class="window-bar">
            <div class="traffic-lights"><span></span><span></span><span></span></div>
            <span data-demo-file>lunar-report.md — Soh (IMKit / IBus)</span>
          </div>
          <div class="editor-body">
            <div class="ctx-label">${bi("PRECEDING PARAGRAPH CONTEXT · ≤48 CHARS · EPHEMERAL", "直前段落の左文脈 · 最大48文字 · メモリ内限定")}</div>
            <div class="editor-line">
              <span class="editor-ctx" data-demo-ctx>月面探査の記録。持ち帰った</span><span class="editor-preedit" data-demo-preedit>宇宙鉱石</span><span class="editor-caret"></span>
            </div>
            <div class="cand-popup" data-demo-cands></div>
            <div class="guard-note" data-demo-guard>Non-pollution guard: 大きな功績 unharmed</div>
          </div>
        </div>

        <div class="inspector-card">
          <div class="inspector-head">
            <span><span class="ruby-dot" style="display:inline-block;margin-right:7px;"></span><strong>soh-core</strong> · Prefix-Tree LM (39.2 MB)</span>
            <span data-demo-latency>15.4 ms</span>
          </div>
          <div class="inspector-body">
            <div class="prefix-box">
              <div class="prefix-k">SHARED PREFIX</div>
              <div class="prefix-v" data-demo-prefix>月面…持ち帰った</div>
              <div class="prefix-sub">lm_head skipped</div>
            </div>
            <div class="branch-list" data-demo-branches></div>
          </div>
          <div class="inspector-foot">
            <span>EXACT PARITY &lt;1e-4 · K=8 LATTICE</span>
            <span class="zero-net">0 B NETWORK</span>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section class="metric-strip">
    <div class="container metric-grid">
      <div class="metric-cell">
        <div class="metric-val">97.8<span class="accent">%</span></div>
        <div class="metric-label">${bi("Real-Mac Top-1 (769 / 786, 0-learn)", "Mac 実機 Top-1（769 / 786・学習ゼロ）")}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-val">71.0<span class="accent">%</span></div>
        <div class="metric-label">${bi("AJIMEE-Bench (+19.0 pt vs Mozc OSS)", "AJIMEE-Bench（Mozc OSS 比 +19.0 pt）")}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-val">15.4 <span class="accent">ms</span></div>
        <div class="metric-label">${bi("Active E2E p50 · Apple M2 Max", "アクティブ応答 p50 · Apple M2 Max")}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-val">0 <span class="accent">Bytes</span></div>
        <div class="metric-label">${bi("Network calls · text logs · telemetry", "外部通信・テキストログ・テレメトリ")}</div>
      </div>
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">${bi("HYBRID ARCHITECTURE", "ハイブリッド設計")}</div>
        <h2 class="section-title">${bi("Lattice generates. Local 39 MB LM chooses.", "辞書ラティスが作り、39 MB ローカル LM が選ぶ。")}</h2>
        <p class="section-desc">${bi(
          "Traditional statistical IMEs cannot read context. Naive generative LLMs are slow and hallucinate characters. Soh combines both strengths inside one zero-network Rust engine.",
          "従来の統計 IME は文脈が読めず、素の生成 LLM は遅く読みを捏造（ハルシネーション）します。Soh は両者の強みだけを完全オフラインの単一 Rust コアに統合しました。"
        )}</p>
      </div>

      <div class="kv-frame" style="margin-bottom:28px;">
        <img class="dark-only" src="/assets/soh-hero-dark.png" alt="Soh — Japanese input that reads intent.">
        <img class="light-only" src="/assets/soh-hero-light.png" alt="Soh — Japanese input that reads intent.">
      </div>

      <div class="grid-3">
        <div class="card">
          <div class="card-num">01 · ~0.3 ms</div>
          <h3>${bi("Reading-Exact Rust Lattice", "読みに 100% 忠実な Rust ラティス")}</h3>
          <p>${bi(
            "Memory-safe Rust core (#![forbid(unsafe_code)]) extracts the top-8 reading-exact candidate paths with lightweight morphosyntactic filtering — zero reading hallucinations.",
            "メモリ安全な Rust コア（#![forbid(unsafe_code)]）と軽量形態統語フィルタが、打った読みと厳密一致する上位 8 経路を約 0.3 ms で抽出。ハルシネーションはゼロです。"
          )}</p>
        </div>
        <div class="card">
          <div class="card-num">02 · 39.2 MB Q8_0</div>
          <h3>${bi("Prefix-Tree Contextual LM", "プレフィックス木・文脈 LM 採点")}</h3>
          <p>${bi(
            "Scores all 8 candidate paths together as one causal prefix tree conditioned on up to 48 preceding characters, skipping redundant vocabulary projections on shared prefixes.",
            "直前段落最大 48 文字の左文脈ごと上位 8 候補を 1 本のプレフィックス木に束ね、共通接頭辞の重い語彙射影を省略して 1 回のオンデバイス推論で最適候補を選びます。"
          )}</p>
        </div>
        <div class="card">
          <div class="card-num">03 · 0 B NETWORK</div>
          <h3>${bi("Pollution-Free Personal Learning", "誤学習で壊れない個人学習")}</h3>
          <p>${bi(
            "Learns strictly from explicit candidate selections, separates context-dependent pairs from standalone words, and gives instant ON/OFF, 1-step undo, and full reset controls.",
            "明示的な候補選択だけを学習し、文脈依存ペアと単独語を厳格分離。メニューから ON/OFF・直前の 1 ステップ取消・全リセットをいつでも操作できます。"
          )}</p>
        </div>
      </div>
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">${bi("REPRODUCIBLE BENCHMARKS", "再現可能な実測ベンチマーク")}</div>
        <h2 class="section-title">${bi("Measured at zero personal learning.", "個人学習ゼロ基準で実測。")}</h2>
        <p class="section-desc">${bi(
          "Every accuracy figure below uses a clean zero-learning baseline — no cached personal history, no hidden cloud fallback.",
          "以下の精度はすべて個人学習オフのクリーンな初期状態での実測値です。外部公開ベンチマークの再現コマンドもすべて公開しています。"
        )}</p>
      </div>

      <div class="grid-2">
        <div class="bar-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:4px;">
            <h3 style="margin:0;font-size:17px;">AJIMEE-Bench (200 hard cases)</h3>
            <span class="tag tag-ruby">+19.0 pt vs Mozc</span>
          </div>
          <p style="margin:0 0 18px;font-size:13px;color:var(--ink-muted);">${bi("Third-party JWTD_v2/v1 benchmark · Acc@1", "第三者公開データセット JWTD_v2/v1 · Acc@1")}</p>
          <div class="bar-row">
            <div class="bar-meta"><span>Mozc (OSS CLI, NO_HISTORY)</span><strong>52.0% · MinCER 0.0678</strong></div>
            <div class="bar-track"><div class="bar-fill" style="width:52%"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-meta"><span>Soh (Lattice + Static only)</span><strong>52.5% · 0.37 ms</strong></div>
            <div class="bar-track"><div class="bar-fill" style="width:52.5%"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-meta"><span>Soh-LM v1 (+ 39.2 MB Local LM)</span><strong>67.0% · 10.91 ms</strong></div>
            <div class="bar-track"><div class="bar-fill mid" style="width:67%"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-meta"><span><strong>Soh-LM v1 (+ Left Context, Full)</strong></span><strong>73.0% · MinCER 0.0339</strong></div>
            <div class="bar-track"><div class="bar-fill soh" style="width:73%"></div></div>
          </div>
        </div>

        <div class="bar-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:4px;">
            <h3 style="margin:0;font-size:17px;">${bi("Real-Mac Live Comparison (786 cases)", "Mac 実機 3 製品比較（786 件）")}</h3>
            <span class="tag tag-ruby">97.8% Top-1</span>
          </div>
          <p style="margin:0 0 18px;font-size:13px;color:var(--ink-muted);">${bi("Apple M2 Max · 5 suites pooled · 0-learning", "Apple M2 Max · 全 5 評価セット総合 · 学習ゼロ")}</p>
          <div class="bar-row">
            <div class="bar-meta"><span>Google IME (Commercial)</span><strong>77.9% · p50 3.2–4.7 ms</strong></div>
            <div class="bar-track"><div class="bar-fill" style="width:77.9%"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-meta"><span>Apple Kotoeri (Live Conv OFF)</span><strong>90.2% · p50 14.4–20.1 ms</strong></div>
            <div class="bar-track"><div class="bar-fill mid" style="width:90.2%"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-meta"><span><strong>Soh (0-learning, Full Context)</strong></span><strong>97.8% · p50 15.4–18.8 ms</strong></div>
            <div class="bar-track"><div class="bar-fill soh" style="width:97.8%"></div></div>
          </div>
          <p style="margin:18px 0 0;font-size:12.5px;color:var(--ink-muted);">${bi(
            "Honest tradeoff: statistical Google IME is fastest on raw Space latency (3–5 ms); Soh invests ~15 ms of local compute for +19.9 pt accuracy.",
            "誠実なトレードオフ：純粋な統計変換の Google 日本語入力が単発応答では最速（3〜5 ms）ですが、Soh は端末内約 15 ms の計算で総合精度 +19.9 pt を実現します。"
          )}</p>
        </div>
      </div>

      <div style="margin-top:24px;">
        <a class="btn btn-secondary" href="/benchmarks/">${bi("See all benchmark tables &amp; reproduce →", "詳細ベンチマークと再現手順を見る →")}</a>
      </div>
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">${bi("WHY NOW · AI ERA INPUT", "なぜ今なのか · AI 時代の入力基盤")}</div>
        <h2 class="section-title">${bi("Clean local Japanese input matters more in the AI era.", "AI 時代だからこそ、端末内で正確な日本語入力が効く。")}</h2>
        <p class="section-desc">${bi(
          "Every day developers type or dictate hundreds of prompts to coding agents and LLMs. Homophone noise silently wastes tokens and breaks thought — and your prompts are confidential work you cannot send to cloud IMEs.",
          "開発者が毎日何百回も AI エージェントへ日本語で指示を出す今、同音誤変換ノイズはトークンと思考リズムを静かに削ります。しかも入力内容はコードや機密そのもののため、クラウドには送れません。"
        )}</p>
      </div>
      <div class="grid-3">
        <div class="card">
          <div class="card-num">P0 · v0.1.0 (ACTIVE)</div>
          <h3>${bi("macOS &amp; Ubuntu Local IME", "macOS・Ubuntu ローカル IME")}</h3>
          <p>${bi("Shipping today: single Rust core, 39.2 MB contextual LM, pollution-free personal learning, native .pkg &amp; .deb packaging.", "単一 Rust コア、39.2 MB 文脈 LM、非汚染個人学習、macOS .pkg・Ubuntu .deb 配布パッケージ。")}</p>
        </div>
        <div class="card">
          <div class="card-num">P1 · v0.2 (VERIFIED)</div>
          <h3>${bi("Soh-LM v1 &amp; Soh Voice (P2)", "Soh-LM v1（検証済）&amp; 音声入力 (P2)")}</h3>
          <p>${bi("Two-teacher Apache-2.0 8B distilled 39.2 MB ranker verified (73.0%, MinCER 0.0339, −50.0% vs Mozc); next up: local ASR N-best rescoring &amp; embeddable C ABI SDK.", "Apache-2.0 8B 2 教師蒸留の 39.2 MB モデル Soh-LM v1 検証完了（73.0%・MinCER 0.0339・Mozc 比 −50.0%）。次はローカル音声 N-best 再順位付け＆組み込み SDK へ展開。")}</p>
        </div>
        <div class="card">
          <div class="card-num">P3 · LATER</div>
          <h3>${bi("Soh for iOS Keyboard", "単体 Soh for iOS キーボード")}</h3>
          <p>${bi("Q4_0 (~20 MB) quantization + mmap optimization engineered for iOS Keyboard Extension memory ceilings.", "iOS キーボード拡張の厳格なメモリ上限に向けた Q4_0（約 20 MB）＋ mmap 最適化版。")}</p>
        </div>
      </div>
      <div style="margin-top:24px;">
        <a class="btn btn-secondary" href="/roadmap/">${bi("Read full roadmap &amp; voice vision →", "ロードマップと音声入力構想を読む →")}</a>
      </div>
    </div>
  </section>

  <section class="cta-band">
    <div class="container">
      <img class="cta-icon" src="/assets/soh-icon-1024.png" alt="Soh App Icon" width="72" height="72">
      <h2>${bi("Try Soh on macOS or Ubuntu Linux.", "macOS・Ubuntu Linux で Soh を使ってみる。")}</h2>
      <p>${bi(
        "Apache-2.0 open source. Zero network calls. Zero telemetry. Build from source or install the all-in-one package.",
        "Apache-2.0 オープンソース。通信ゼロ・テレメトリゼロ。パッケージ導入またはソースビルドですぐに試せます。"
      )}</p>
      <div class="btn-row">
        <a class="btn btn-ruby" href="/download/">${bi("Download Soh v0.1.0", "Soh v0.1.0 をダウンロード")}</a>
        <a class="btn btn-secondary" href="${GITHUB_URL}" target="_blank" rel="noopener">${bi("View on GitHub ↗", "GitHub を見る ↗")}</a>
      </div>
    </div>
  </section>
`;

// ---------- PAGE 2: ARCHITECTURE ----------
const architectureBody = `
  <section class="page-hero hero-atmosphere">
    <div class="container">
      <div class="eyebrow-pill"><span class="ruby-dot"></span><span>${bi("SYSTEM ARCHITECTURE", "システムアーキテクチャ")}</span></div>
      <h1>${bi("One Rust core.<br>Zero cloud dependencies.", "単一の Rust コア。<br>クラウド依存ゼロ。")}</h1>
      <p>${bi(
        "Soh separates candidate generation, morphosyntactic filtering, prefix-tree neural scoring, and controllable personal learning behind a stable C ABI v6 shared by macOS InputMethodKit and Ubuntu Linux IBus.",
        "候補生成・形態統語フィルタ・プレフィックス木 LM 採点・非汚染個人学習を明確に分離し、単一の C ABI v6 を通じて macOS InputMethodKit と Ubuntu Linux IBus の両方へ提供します。"
      )}</p>
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">${bi("CONVERSION PIPELINE", "4 段階変換パイプライン")}</div>
        <h2 class="section-title">${bi("From keystroke to contextual commit in ~15 ms.", "打鍵から文脈確定まで、約 15 ms。")}</h2>
      </div>
      <div class="pipeline">
        <div class="pipe-step">
          <div class="pipe-lat">STAGE 1 · ~0.3 ms</div>
          <h4>${bi("Rust Dictionary Lattice", "Rust 辞書ラティス")}</h4>
          <p>${bi("From-scratch Viterbi + K-best lattice extracts top-8 strictly reading-exact candidate paths (99.7% Oracle@8, zero hallucinations).", "独自実装の Viterbi + K-best ラティスが読みに 100% 忠実な上位 8 経路を抽出（Oracle@8 99.7%・ハルシネーション 0）。")}</p>
        </div>
        <div class="pipe-step">
          <div class="pipe-lat">STAGE 2 · &lt;0.5 µs</div>
          <h4>${bi("Morphosyntactic Filter", "形態統語フィルタ")}</h4>
          <p>${bi("A compact 2.6 KB structural invariant layer prunes impossible colloquial splits before neural scoring without banning valid words.", "わずか 2.6 KB の形態統語不変条件が、有効な語を禁止することなく不自然な口語誤分割を除外。")}</p>
        </div>
        <div class="pipe-step featured">
          <div class="pipe-lat">STAGE 3 · ~11 ms</div>
          <h4>${bi("39.2 MB Prefix-Tree LM (Soh-LM v1)", "39.2 MB プレフィックス木 LM（Soh-LM v1）")}</h4>
          <p>${bi("Two-teacher distilled Q8_0 local LM (37.4M) batches all 8 paths + ≤48 left-context chars (preserved across Direct switches) in one causal prefix tree, skipping lm_head on shared prefix tokens.", "8B 2 教師から蒸留した Q8_0 量子化 37.4M モデルが左文脈最大 48 文字（英数往復時も保持）＋上位 8 候補を 1 本のプレフィックス木で一括推論。共通接頭辞の lm_head を数学的に省略。")}</p>
        </div>
        <div class="pipe-step">
          <div class="pipe-lat">STAGE 4 · &lt;0.1 ms</div>
          <h4>${bi("Pair-Separated Learning &amp; Safety Guards", "ペア分離学習＆多層安全ガード")}</h4>
          <p>${bi("Explicit user choices update bounded on-device pair &amp; unigram tables protected by right-neighbor POS, particle, heteronym reading prior, and 9-nat LM sanity-veto guards.", "明示選択のみを有界ローカル表へ記録。文脈ペア分離・右隣接品詞／助詞ガード・異読み事前確率・9-nat LM 常識拒否権で誤汚染を防止。")}</p>
        </div>
      </div>
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">${bi("NATIVE PLATFORM HOSTS", "ネイティブ OS ホスト")}</div>
        <h2 class="section-title">${bi("Shared C ABI v6 across macOS and Linux.", "macOS と Linux で共通の C ABI v6。")}</h2>
      </div>
      <div class="grid-2">
        <div class="card">
          <div class="card-num">MACOS · INPUTMETHODKIT (SWIFT 6)</div>
          <h3>Apple Silicon + Accelerate</h3>
          <p>${bi(
            "Statically links libsoh_ffi.a with Apple Accelerate (cblas_sgemm) for 10.6 ms core inference and 15.4–18.8 ms active E2E latency. Loads the 39.2 MB model asynchronously at startup so typing never blocks.",
            "libsoh_ffi.a と Apple Accelerate（cblas_sgemm）を静的リンクし、コア 10.6 ms・実機アクティブ 15.4–18.8 ms を達成。39.2 MB モデルはバックグラウンド非同期読み込みのため打鍵を一切ブロックしません。"
          )}</p>
        </div>
        <div class="card">
          <div class="card-num">LINUX · UBUNTU 26.04 IBUS (C11)</div>
          <h3>AVX2+FMA &amp; Optional OpenBLAS</h3>
          <p>${bi(
            "Lightweight C11 IBus engine linking the exact same libsoh_ffi.a. Ships runtime-dispatched zero-dependency AVX2+FMA kernels (~19.8 ms) plus optional OpenBLAS (~19.1 ms) and passes 142/142 host harness checks.",
            "同一の libsoh_ffi.a をリンクする軽量 C11 IBus エンジン。実行時検出のゼロ依存 AVX2+FMA（約 19.8 ms）と任意 OpenBLAS（約 19.1 ms）に対応し、ホストハーネス 142/142 項目合格。"
          )}</p>
        </div>
      </div>
    </div>
  </section>

  <section class="section-tight">
    <div class="container">
      <div class="grid-3">
        <div class="card">
          <div class="card-num">RUST SAFETY</div>
          <h3><code>#![forbid(unsafe_code)]</code></h3>
          <p>${bi("The entire soh-core crate forbids unsafe Rust, performs zero file I/O, and owns all state transitions deterministically.", "soh-core クレート全体で unsafe を完全禁止し、ファイル I/O ゼロで決定的に状態遷移を管理。")}</p>
        </div>
        <div class="card">
          <div class="card-num">TYPING INVARIANT</div>
          <h3>${bi("Open-Conversion Freeze", "変換中リストの完全固定")}</h3>
          <p>${bi("Candidate ordering is frozen once CONVERTING begins. Background model load or learner flushes never reshuffle candidates mid-selection.", "変換開始後は候補一覧と順序を完全固定。モデル読み込み完了や学習保存が選択中の候補順を揺らすことはありません。")}</p>
        </div>
        <div class="card">
          <div class="card-num">PANIC ISOLATION</div>
          <h3>${bi("Zero-Leak FFI Boundary", "FFI 境界のパニック遮断")}</h3>
          <p>${bi("Every C ABI entry point runs inside catch_unwind with silenced panic output so no user text ever leaks to stderr or crash logs.", "全 C ABI 関数を catch_unwind で保護しパニック出力を無音化。入力テキストが標準エラーへ漏れる経路を遮断。")}</p>
        </div>
      </div>
    </div>
  </section>
`;

// ---------- PAGE 3: BENCHMARKS ----------
const benchmarksBody = `
  <section class="page-hero hero-atmosphere">
    <div class="container">
      <div class="eyebrow-pill"><span class="ruby-dot"></span><span>${bi("BENCHMARKS &amp; REPRODUCIBILITY", "ベンチマークと再現手順")}</span></div>
      <h1>${bi("Transparent measurements.<br>Zero hidden history.", "透明な実測データ。<br>学習ゼロ基準で比較。")}</h1>
      <p>${bi(
        "All Soh results below are measured with personal learning turned OFF, using exact two-sided McNemar significance tests and full latency–accuracy disclosure.",
        "以下の Soh の数値はすべて個人学習オフの初期状態で計測し、正確両側 McNemar 検定と応答速度のトレードオフを含めてそのまま公開しています。"
      )}</p>
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">1 · EXTERNAL PUBLIC BENCHMARK</div>
        <h2 class="section-title">AJIMEE-Bench (<code>JWTD_v2/v1</code>, 200 cases)</h2>
        <p class="section-desc">${bi(
          "Third-party Japanese Wikipedia hard kanji-conversion benchmark (100 context-free + 100 left-context items), evaluated on Apple M2 Max (VECLIB_MAXIMUM_THREADS=1, 0-learning).",
          "第三者公開の難読漢字変換ベンチマーク（無文脈 100 件＋左文脈 100 件）を Apple M2 Max（単スレッド・学習ゼロ）で公式指標 Acc@1 / MinCER により評価。"
        )}</p>
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>${bi("System / Configuration", "システム／構成")}</th>
              <th class="num">ALL Acc@1 (200)</th>
              <th class="num">no_ctx (100)</th>
              <th class="num">with_ctx (100)</th>
              <th class="num">MinCER</th>
              <th class="num">Core p50 / p95 / p99</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Mozc (OSS CLI, <code>NO_HISTORY</code>)</td>
              <td class="num">52.0% (104/200)</td>
              <td class="num">59.0%</td>
              <td class="num">45.0%</td>
              <td class="num">0.0678</td>
              <td class="num">—</td>
            </tr>
            <tr>
              <td>Soh (Lattice + Static only)</td>
              <td class="num">52.5% (105/200)</td>
              <td class="num">55.0%</td>
              <td class="num">50.0%</td>
              <td class="num">0.0647</td>
              <td class="num">0.37 / 1.18 / 1.45 ms</td>
            </tr>
            <tr>
              <td>Soh v0.1.0 (+ 39.2 MB <code>rinna</code> LM)</td>
              <td class="num">64.5% (129/200)</td>
              <td class="num">72.0%</td>
              <td class="num">57.0%</td>
              <td class="num">0.0486</td>
              <td class="num">10.47 / 22.69 / 36.68 ms</td>
            </tr>
            <tr>
              <td>Soh v0.1.0 (+ Left Context, Full)</td>
              <td class="num">71.0% (142/200)</td>
              <td class="num">72.0%</td>
              <td class="num">70.0%</td>
              <td class="num">0.0364 (-46.3%)</td>
              <td class="num">10.62 / 22.45 / 36.02 ms</td>
            </tr>
            <tr>
              <td>Soh v0.2 (+ 39.2 MB <strong>Soh-LM v1</strong>)</td>
              <td class="num">67.0% (134/200)</td>
              <td class="num">74.0%</td>
              <td class="num">60.0%</td>
              <td class="num">0.0456</td>
              <td class="num">10.91 / 23.14 / 38.26 ms</td>
            </tr>
            <tr class="highlight">
              <td>Soh v0.2 (+ <strong>Soh-LM v1</strong> + Left Context, Full)</td>
              <td class="num">73.0% (146/200)</td>
              <td class="num">74.0%</td>
              <td class="num">72.0%</td>
              <td class="num">0.0339 (-50.0%)</td>
              <td class="num">11.45 / 25.56 / 37.82 ms</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="note-box" style="margin-top:16px;">
        ${bi(
          "<strong>Domain-overlap &amp; distillation disclosure:</strong> <code>Soh-LM v1</code> distills two Apache-2.0 8B teachers over 100% permissive non-Wikipedia corpora into the exact same 39.2 MB format (<code>Δp50 = +0.025 ms</code>), cutting MinCER by <strong>50.0%</strong> vs Mozc OSS and significantly improving per-item MinCER vs v0.1.0 (<code>8/1</code>, sign <code>p = 0.0391</code>). Because initialization uses <code>rinna/japanese-gpt2-xsmall</code> (pretrained with Japanese Wikipedia), we report both the distillation delta and left-context lift (<code>+12.0 pt, p = 1.83×10⁻³</code>).",
          "<strong>ドメイン重複および蒸留の開示：</strong><code>Soh-LM v1</code> は 100% 許容・非 Wikipedia コーパス上で Apache-2.0 の 8B 教師 2 体から同一 39.2 MB 形式へ蒸留したモデル（交互 <code>Δp50 = +0.025 ms</code>）で、Mozc OSS 比 MinCER <strong>−50.0%</strong>・v0.1.0 比でも項目別 MinCER を有意削減（<code>8/1</code>, 符号検定 <code>p = 0.0391</code>）しています。初期化元 <code>rinna/japanese-gpt2-xsmall</code> に日本語 Wikipedia が含まれる点を明示し、蒸留純増と同一重みの左文脈純増（<code>+12.0 pt, p = 1.83×10⁻³</code>）を併記しています。"
        )}
      </div>

      ${codeBlock("Reproduce AJIMEE-Bench locally", `git clone https://github.com/azooKey/AJIMEE-Bench downloads/ajimee-bench
git -C downloads/ajimee-bench checkout 401666cd
VECLIB_MAXIMUM_THREADS=1 cargo run --release -p soh-lm --example eval_ajimee -- \\
  --dict target/dict/system.sohdict \\
  --lm target/lm/system.sohlm \\
  --items downloads/ajimee-bench/JWTD_v2/v1/evaluation_items.json`)}
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">2 · CONTROLLED REAL-MAC EVALUATION</div>
        <h2 class="section-title">${bi("786 cases × 3 IMEs = 2,358 live macOS conversions", "786 件 × 3 製品 = 延べ 2,358 回の Mac 実機比較")}</h2>
        <p class="section-desc">${bi(
          "Measured on Apple M2 Max (AC power, macOS 27.2.1) by feeding identical physical keystroke sequences into an in-process AppKit NSTextView with zero Accessibility injection.",
          "Apple M2 Max（AC 電源・macOS 27.2.1）上で、Accessibility 権限を使わず同一物理キー列を AppKit NSTextView へ投入して 3 製品を同条件比較。"
        )}</p>
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>${bi("Suite (n)", "評価セット (n)")}</th>
              <th class="num">Google IME (Commercial)</th>
              <th class="num">Apple Kotoeri (OFF)</th>
              <th class="num">Soh (0-learn)</th>
              <th class="num">Soh Active p50</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Required core (93)</td>
              <td class="num">86.0% (80/93)</td>
              <td class="num">96.8% (90/93)</td>
              <td class="num"><strong>100.0% (93/93)</strong></td>
              <td class="num">15.4 ms</td>
            </tr>
            <tr>
              <td>Unseen general Japanese (573)</td>
              <td class="num">78.7% (451/573)</td>
              <td class="num">90.6% (519/573)</td>
              <td class="num"><strong>98.1% (562/573)</strong></td>
              <td class="num">23.4 ms*</td>
            </tr>
            <tr>
              <td>Blind colloquial segmentation (50)</td>
              <td class="num">82.0% (41/50)</td>
              <td class="num">98.0% (49/50)</td>
              <td class="num"><strong>98.0% (49/50)</strong></td>
              <td class="num">17.2 ms</td>
            </tr>
            <tr>
              <td>Blind work-context &amp; OOV (40)</td>
              <td class="num">40.0% (16/40)</td>
              <td class="num">60.0% (24/40)</td>
              <td class="num"><strong>92.5% (37/40)</strong></td>
              <td class="num">18.1 ms</td>
            </tr>
            <tr>
              <td>Blind adversarial context (30)</td>
              <td class="num">80.0% (24/30)</td>
              <td class="num">90.0% (27/30)</td>
              <td class="num"><strong>93.3% (28/30)</strong></td>
              <td class="num">18.8 ms</td>
            </tr>
            <tr class="highlight">
              <td>All 5 Suites Pooled (786)</td>
              <td class="num">77.9% (612/786)</td>
              <td class="num">90.2% (709/786)</td>
              <td class="num">97.8% (769/786)</td>
              <td class="num">15.4–18.8 ms</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p style="margin-top:12px;font-size:12.5px;color:var(--ink-muted);">${bi(
        "*Unseen general suite ran after an idle pause during batch execution; active suites consistently measure 15.4–18.8 ms p50 vs Apple Kotoeri OFF 14.4–20.1 ms and Google IME 3.2–4.7 ms.",
        "*未閲覧一般文セットはバッチ実行中のアイドル待機後に計測された値を含みます。アクティブ変換時は 15.4–18.8 ms p50（Apple OFF 14.4–20.1 ms、Google 商用版 3.2–4.7 ms）。"
      )}</p>
    </div>
  </section>

  <section class="section-tight">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">3 · LINUX X86_64 PERFORMANCE</div>
        <h2 class="section-title">Ubuntu 26.04.1 LTS · AMD Ryzen 9 5950X</h2>
      </div>
      <div class="grid-2">
        <div class="card">
          <div class="card-num">ZERO-DEPENDENCY AVX2+FMA (1T)</div>
          <h3>19.75 ms p50</h3>
          <p>${bi("Runtime CPU-dispatched SIMD kernels compiled straight into libsoh_ffi.a with zero external math libraries required.", "外部数値ライブラリ不要の実行時検出 AVX2+FMA カーネルを libsoh_ffi.a に内蔵。")}</p>
        </div>
        <div class="card">
          <div class="card-num">OPTIONAL OPENBLAS (DEFAULT 6T)</div>
          <h3>19.12 ms p50 / 22.78 ms p95</h3>
          <p>${bi("Measured across 50 synthetic Space conversions with a hard 60 ms safety budget cap for ultra-long 20+ kana inputs.", "合成 50 変換で計測。20 文字超の超長文でも 60 ms 上限の安全キャップで打鍵応答を保護。")}</p>
        </div>
      </div>
    </div>
  </section>
`;

// ---------- PAGE 4: PRIVACY ----------
const privacyBody = `
  <section class="page-hero hero-atmosphere">
    <div class="container">
      <div class="eyebrow-pill"><span class="ruby-dot"></span><span>${bi("PRIVACY &amp; SECURITY BY CONSTRUCTION", "構造レベルで保証するプライバシー")}</span></div>
      <h1>${bi("Zero network calls.<br>Verified in every binary.", "外部通信ゼロ。<br>毎ビルド機械検証。")}</h1>
      <p>${bi(
        "An input method sees everything you write — passwords, source code, private messages. Soh enforces zero-network and zero-text-logging guarantees at link and symbol level on every single build.",
        "日本語入力はパスワード・ソースコード・機密文章のすべてを通過します。Soh はポリシー宣言だけでなく、毎ビルド時の静的バイナリ・シンボル監査で通信ゼロとテキストログゼロを機械検証しています。"
      )}</p>
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">${bi("STATIC BINARY AUDITS", "静的バイナリ監査")}</div>
        <h2 class="section-title">${bi("Nothing to trust — inspect the linked symbols yourself.", "信頼を強制しない — バイナリのシンボルで直接確認できます。")}</h2>
      </div>
      <div class="grid-3">
        <div class="card">
          <div class="card-num">0 NETWORK SYMBOLS</div>
          <h3>${bi("No sockets, HTTP, or DNS", "ソケット・HTTP・DNS 参照ゼロ")}</h3>
          <p>${bi("macos/scripts/check.sh and linux/scripts/check.sh fail the build if any networking framework or symbol (socket, connect, URLSession, libcurl, libssl) is linked or imported.", "macos/scripts/check.sh および linux/scripts/check.sh が socket / connect / URLSession / libcurl 等のネットワーク参照を自動検査し、1 件でもあればビルドを停止します。")}</p>
        </div>
        <div class="card">
          <div class="card-num">0 CAPTURE PERMISSIONS</div>
          <h3>${bi("No Accessibility or OCR", "アクセシビリティ・画面収録不要")}</h3>
          <p>${bi("Soh never requests Accessibility, Screen Recording, CGEventTap, or X11/Wayland capture APIs. It uses standard IME text-input protocols only.", "アクセシビリティ権限・画面収録・イベントタップ・OCR は一切使用しません。OS 標準の IME テキスト入力 API のみで動作します。")}</p>
        </div>
        <div class="card">
          <div class="card-num">0 USER-TEXT LOGS</div>
          <h3>${bi("Typed Diagnostics Only", "数値と固定ラベルのみログ")}</h3>
          <p>${bi("Host diagnostic entry points accept only numeric lengths and fixed enum states — never readings, candidates, surrounding text, or committed characters.", "診断ログの入口は文字数や固定状態コードのみを受け取り、読み・候補・文脈・確定文字列がログへ渡らない型設計を強制しています。")}</p>
        </div>
      </div>
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">${bi("5-LAYER SECURE-FIELD ISOLATION", "5 層セキュア入力欄遮断")}</div>
        <h2 class="section-title">${bi("Passwords and secure fields stay completely untouched.", "パスワード欄・セキュア欄では 5 層すべてを自動遮断。")}</h2>
      </div>
      <div class="layer-list">
        <div class="layer-row"><span class="layer-idx">1</span><div><strong>${bi("OS Secure Input Detection", "OS セキュア入力検知")}</strong><div style="color:var(--ink-secondary);font-size:14px;">${bi("Detects macOS IsSecureEventInputEnabled() and Linux IBUS_INPUT_PURPOSE_PASSWORD / PIN immediately before conversion.", "macOS の IsSecureEventInputEnabled() および Linux IBus の PASSWORD / PIN 用途を変換前に即座検知。")}</div></div></div>
        <div class="layer-row"><span class="layer-idx">2</span><div><strong>${bi("Zero Surrounding-Text Reads", "周囲テキスト読み取り停止")}</strong><div style="color:var(--ink-secondary);font-size:14px;">${bi("Skips all surrounding-text queries and clears any cached ephemeral context immediately.", "周囲テキスト取得をスキップし、保持中の直前文脈スナップショットを即座に消去。")}</div></div></div>
        <div class="layer-row"><span class="layer-idx">3</span><div><strong>${bi("LM Reranking Detached", "ローカル LM 再順位付け遮断")}</strong><div style="color:var(--ink-secondary);font-size:14px;">${bi("Detaches local LM scoring on secure fields and restores it seamlessly once focus leaves.", "セキュア欄では LM 再順位付けを切り離し、フォーカス離脱後に安全に復帰。")}</div></div></div>
        <div class="layer-row"><span class="layer-idx">4</span><div><strong>${bi("Personal Learning Read &amp; Write Disabled", "個人学習の読み書き完全停止")}</strong><div style="color:var(--ink-secondary);font-size:14px;">${bi("Neither reads nor writes personal learning entries while secure input is active.", "セキュア入力中は個人学習ストアの参照も更新も一切実行しません。")}</div></div></div>
        <div class="layer-row"><span class="layer-idx">5</span><div><strong>${bi("Private Local Storage (0700 / 0600)", "端末内限定・厳格パーミッション保存")}</strong><div style="color:var(--ink-secondary);font-size:14px;">${bi("Personal learning lives exclusively in your local user directory (0700 dir / 0600 atomic file) with menu controls for ON/OFF, 1-step undo, and full wipe.", "個人学習ファイルは端末内のユーザー専用領域（0700 / 0600 原子保存）のみ。ON/OFF・1 ステップ取消・全消去がワンクリックで可能です。")}</div></div></div>
      </div>
    </div>
  </section>
`;

// ---------- PAGE 5: ROADMAP ----------
const roadmapBody = `
  <section class="page-hero hero-atmosphere">
    <div class="container">
      <div class="eyebrow-pill"><span class="ruby-dot"></span><span>${bi("VISION &amp; ROADMAP", "ビジョン＆ロードマップ")}</span></div>
      <h1>${bi("Why now? Input purity<br>in the AI era.", "なぜ今なのか？<br>AI 時代の入力品質。")}</h1>
      <p>${bi(
        "We ship in strict priority order of highest user value — starting with a rock-solid local keyboard IME for macOS &amp; Linux, then extending the exact same 15 ms Rust core to local voice input and embedded apps.",
        "ユーザー価値と設計レバレッジの高い順に着実にリリースします。macOS・Linux 向けローカル IME を基盤に、同じ 15 ms Rust コアをローカル音声入力とアプリ組み込み SDK へ拡張します。"
      )}</p>
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="grid-3">
        <div class="card">
          <div class="card-num">01 · CONVERSION NOISE</div>
          <h3>${bi("Garbage in compounds across prompts", "変換ノイズが毎日の AI 指示に蓄積する")}</h3>
          <p>${bi("Writing or dictating hundreds of Japanese instructions per day turns homophone errors (仕様 vs 使用, 検証 vs 現象) into wasted tokens, extra reasoning overhead, and subtle intent drift.", "毎日何百回も AI エージェントや LLM へ日本語で設計・指示を渡す今、同音異義語や専門語の誤変換はトークン浪費と意図ズレを静かに生み続けます。")}</p>
        </div>
        <div class="card">
          <div class="card-num">02 · CONFIDENTIALITY</div>
          <h3>${bi("Your prompts are your source code", "プロンプトは機密とソースコードそのもの")}</h3>
          <p>${bi("Cloud IME rewriters or cloud voice post-processors send unfinished thoughts off-device. A strictly local 39 MB engine gives you context awareness with zero data egress.", "クラウド IME やクラウド音声補正へ仕事中の文章を送ることは許容できません。端末内 39 MB エンジンなら通信ゼロで文脈変換が完結します。")}</p>
        </div>
        <div class="card">
          <div class="card-num">03 · COGNITIVE FLOW</div>
          <h3>${bi("Never break focus mid-sentence", "思考のリズムを途中で止めない")}</h3>
          <p>${bi("Stopping to manually repair a bad conversion interrupts flow every single time. Fast (~15 ms), pollution-free conversion keeps your hands and thoughts moving.", "変換ミスのたびに止まって直す摩擦は集中力を削ぎます。約 15 ms の高速応答と非汚染個人学習が思考の流れを守ります。")}</p>
        </div>
      </div>
    </div>
  </section>

  <section class="section">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">${bi("PRIORITY MILESTONES", "優先度順マイルストーン")}</div>
        <h2 class="section-title">${bi("Highest impact first (P0 → P3).", "価値の高い順に段階展開（P0 → P3）。")}</h2>
      </div>
      <div class="roadmap-list">
        <div class="roadmap-item active">
          <div class="roadmap-meta">
            <span class="tag tag-ruby">P0 · ACTIVE</span>
            <div class="roadmap-ver">v0.1.0</div>
          </div>
          <div>
            <h3 style="margin:0 0 8px;">${bi("Local Japanese IME (macOS &amp; Ubuntu Linux)", "ローカル日本語 IME（macOS・Ubuntu Linux）")}</h3>
            <p style="margin:0;color:var(--ink-secondary);">${bi("Memory-safe Rust core (#![forbid(unsafe_code)]), compiled Japanese lattice + morphosyntactic filter, 39.2 MB Q8_0 prefix-tree contextual LM, pair-separated personal learning, native macOS IMKit (.pkg) and Ubuntu 26.04 IBus (.deb) hosts, Apache-2.0 launch.", "メモリ安全な Rust コア、辞書ラティス＋形態統語フィルタ、39.2 MB Q8_0 プレフィックス木文脈 LM、ペア分離個人学習、macOS IMKit（.pkg）＆ Ubuntu 26.04 IBus（.deb）ネイティブ配布。")}</p>
          </div>
        </div>

        <div class="roadmap-item active">
          <div class="roadmap-meta">
            <span class="tag tag-ruby">P1 · VERIFIED</span>
            <div class="roadmap-ver">v0.2</div>
          </div>
          <div>
            <h3 style="margin:0 0 8px;">${bi("Soh-LM v1 (Distilled 39.2 MB Ranker)", "Soh-LM v1（蒸留 39.2 MB ランキング特化モデル）")}</h3>
            <p style="margin:0;color:var(--ink-secondary);">${bi("Two-teacher Apache-2.0 8B (llm-jp-4-8b-base + Qwen3-Swallow-8B-CPT-v0.2) centered_logprob distillation + soft teacher-gated ranking into the exact same 39.2 MB .sohlm v1 binary (73.0%, MinCER 0.0339, −50.0% vs Mozc, Δp50 = +0.025 ms, independently verified SHIP_V1).", "Apache-2.0 の 8B 教師 2 体から centered_logprob 蒸留＋ソフト教師ゲートランキング学習で同一 39.2 MB .sohlm v1 へ搭載（73.0%・MinCER 0.0339・Mozc 比 −50.0%・Δp50 +0.025 ms・独立監査 SHIP_V1 完了）。")}</p>
          </div>
        </div>

        <div class="roadmap-item">
          <div class="roadmap-meta">
            <span class="tag">P2 · PLANNED</span>
            <div class="roadmap-ver">v0.3</div>
          </div>
          <div>
            <h3 style="margin:0 0 8px;">${bi("Soh Voice &amp; Embedded App SDK", "Soh Voice（ローカル音声入力）&amp; 組み込み SDK")}</h3>
            <p style="margin:0;color:var(--ink-secondary);">${bi("Local ASR second-pass N-best contextual rescoring sharing ephemeral vocabulary and personal learning across keyboard and voice. Exposes libsoh_ffi as an embeddable in-process SDK for desktop and mobile apps (such as local AI chat voice input).", "Whisper 等のローカル音声認識が出す N-best 候補を Soh の 15 ms プレフィックス木 LM で再順位付け。キーボードと個人学習・一時語彙を共有し、デスクトップ／モバイルアプリ内蔵 SDK としても提供予定。")}</p>
          </div>
        </div>

        <div class="roadmap-item">
          <div class="roadmap-meta">
            <span class="tag">P3 · LATER</span>
            <div class="roadmap-ver">v0.4+</div>
          </div>
          <div>
            <h3 style="margin:0 0 8px;">${bi("Standalone Soh for iOS Keyboard", "単体 Soh for iOS キーボード")}</h3>
            <p style="margin:0;color:var(--ink-secondary);">${bi("Native iOS Keyboard Extension engineered with Q4_0 (~20 MB) quantization and mmap memory optimization to fit comfortably inside iOS's strict Keyboard Extension memory ceiling.", "iOS キーボード拡張の厳しいメモリ上限に収めるため、Q4_0（約 20 MB）量子化と mmap メモリ最適化を施したネイティブ iOS キーボード。")}</p>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section class="section-tight">
    <div class="container">
      <div class="card">
        <div class="card-num">${bi("VOICE ARCHITECTURE SYNERGY", "音声入力と Soh コアの自然な親和性")}</div>
        <h3>${bi("Why Soh Voice needs zero cloud LLM rewrites", "なぜローカル音声入力に Soh の 15 ms 再順位付けが効くのか")}</h3>
        <p>${bi(
          "Modern on-device ASR models hear Japanese phonemes accurately, yet stumble on the exact same three challenges as keyboard IMEs: context-dependent homophones, project-specific proper nouns, and personal terminology. Feeding ASR N-best hypotheses straight into Soh's 15 ms zero-network reranker gives keyboard and voice users one unified, private Japanese brain.",
          "最新のオンデバイス音声認識は日本語の音素を高精度に聞き取れますが、文脈依存の同音異義語・プロジェクト固有名詞・個人専門用語の 3 点でつまずきます。音声認識の N-best 候補をそのまま Soh の 15 ms ゼロ通信再順位付けへ渡すことで、キーボードと音声の両方が同じプライベート日本語頭脳を共有できます。"
        )}</p>
      </div>
    </div>
  </section>
`;

// ---------- PAGE 6: DOWNLOAD ----------
const downloadBody = `
  <section class="page-hero hero-atmosphere">
    <div class="container">
      <div class="eyebrow-pill"><span class="ruby-dot"></span><span>${bi("DOWNLOAD &amp; INSTALL · v0.1.0", "ダウンロード＆導入 · v0.1.0")}</span></div>
      <h1>${bi("Install Soh on<br>macOS &amp; Ubuntu Linux.", "macOS・Ubuntu Linux へ<br>Soh を導入する。")}</h1>
      <p>${bi(
        "All-in-one packages include the compiled Japanese dictionary, the 39.2 MB on-device language model, and full third-party license notices — ready to work offline immediately.",
        "配布パッケージにはコンパイル済み日本語辞書、39.2 MB ローカル言語モデル、サードパーティ通知一式を同梱。導入直後から完全オフラインで利用できます。"
      )}</p>
    </div>
  </section>

  <section class="section">
    <div class="container grid-2">
      <div class="dl-card">
        <div class="dl-card-head">
          <div class="dl-os">
            <img class="dark-only" src="/assets/sources/macos-wordmark-dark-import.svg" alt="macOS" style="height:20px;">
            <img class="light-only" src="/assets/sources/macos-wordmark-light-import.svg" alt="macOS" style="height:20px;">
          </div>
          <span class="tag tag-ruby">Apple Silicon arm64</span>
        </div>
        <h2 style="margin:0;font-size:22px;">Soh-0.1.0-arm64.pkg</h2>
        <div class="dl-specs">
          <span class="tag">macOS 12+</span>
          <span class="tag">~60 MB installer</span>
          <span class="tag">InputMethodKit</span>
          <span class="tag">0 B Network</span>
        </div>
        <p style="margin:0;font-size:14.5px;color:var(--ink-secondary);">${bi(
          "Installs <code>/Library/Input Methods/Soh.app</code> with the Hinomaru ruby app icon, compiled dictionary, and 39.2 MB Q8_0 local LM.",
          "日の丸ルビーアイコン付き <code>/Library/Input Methods/Soh.app</code>（辞書＋39.2 MB ローカル LM 同梱）をインストールします。"
        )}</p>
        <div class="btn-row">
          <a class="btn btn-ruby" href="${RELEASES_URL}" target="_blank" rel="noopener">${bi("Download .pkg (GitHub Releases) ↗", ".pkg を入手 (GitHub Releases) ↗")}</a>
        </div>
        <div class="note-box">
          ${bi(
            "<strong>After installing:</strong> Open <em>System Settings → Keyboard → Text Input → Input Sources → Edit… → + → Japanese</em> and add both <strong>Soh</strong> and <strong>Soh 英数</strong>. Early v0.1.0 builds are unsigned; right-click the <code>.pkg</code> and choose <em>Open</em> (or clear quarantine via <code>xattr -dr com.apple.quarantine</code>).",
            "<strong>導入後：</strong><em>システム設定 → キーボード → テキスト入力 → 入力ソース → 編集… → + → 日本語</em> から <strong>Soh</strong> と <strong>Soh 英数</strong> の両方を追加してください。初期 v0.1.0 は未公証ビルドのため、<code>.pkg</code> を右クリックして「開く」で起動してください。"
          )}
        </div>
        ${codeBlock("Build macOS from source (or build your own .pkg)", `./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./macos/scripts/package-pkg.sh
# Or build & install directly for current user:
./macos/scripts/build.sh --release && ./macos/scripts/install.sh`)}
      </div>

      <div class="dl-card">
        <div class="dl-card-head">
          <div class="dl-os">
            <img class="dark-only" src="/assets/sources/ubuntu-circle-of-friends-white.svg" alt="Ubuntu" style="height:24px;width:24px;">
            <img class="light-only" src="/assets/sources/ubuntu-circle-of-friends-ink.svg" alt="Ubuntu" style="height:24px;width:24px;">
            <strong style="font-size:18px;">Ubuntu Linux</strong>
          </div>
          <span class="tag tag-ruby">Ubuntu 26.04 · IBus</span>
        </div>
        <h2 style="margin:0;font-size:22px;">soh-ibus_0.1.0_amd64.deb</h2>
        <div class="dl-specs">
          <span class="tag">amd64 / arm64</span>
          <span class="tag">IBus 1.5+</span>
          <span class="tag">AVX2+FMA / OpenBLAS</span>
          <span class="tag">0 B Network</span>
        </div>
        <p style="margin:0;font-size:14.5px;color:var(--ink-secondary);">${bi(
          "Installs <code>/usr/libexec/ibus-engine-soh</code>, IBus component XML, Hinomaru ruby hicolor icons, dictionary, and 39.2 MB local LM under <code>/usr/share/soh/</code>.",
          "<code>/usr/libexec/ibus-engine-soh</code>、IBus XML、日の丸ルビーアイコン、辞書および 39.2 MB ローカル LM を <code>/usr/share/soh/</code> へ配置します。"
        )}</p>
        <div class="btn-row">
          <a class="btn btn-primary" href="${RELEASES_URL}" target="_blank" rel="noopener">${bi("Download .deb (GitHub Releases) ↗", ".deb を入手 (GitHub Releases) ↗")}</a>
        </div>
        ${codeBlock("Install .deb & activate in IBus", `sudo apt install ./soh-ibus_0.1.0_amd64.deb
ibus write-cache && ibus restart
# Then add: Settings → Keyboard → Input Sources → + → Japanese → Soh`)}
        ${codeBlock("Build Ubuntu .deb from source", `sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev libopenblas-dev
./scripts/fetch-dictionary.sh && ./scripts/build-dictionary.sh
./scripts/build-lm.sh --fetch
./linux/scripts/build.sh --cblas && ./linux/scripts/check.sh
./linux/scripts/package-deb.sh`)}
      </div>
    </div>
  </section>

  <section class="section-tight">
    <div class="container">
      <div class="section-head">
        <div class="section-kicker">${bi("FOUR-WAY LICENSE SEPARATION", "4 区分ライセンス分離")}</div>
        <h2 class="section-title">${bi("Clean, auditable open-source provenance.", "クリアで監査可能なオープンソース権利管理。")}</h2>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>${bi("Component", "区分")}</th>
              <th>${bi("Artifact / Upstream", "対象・上流")}</th>
              <th>${bi("License", "ライセンス")}</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Soh Source Code</strong></td>
              <td>Rust core, LM runtime, macOS IMKit host, Linux IBus host, brand assets</td>
              <td><code>Apache-2.0</code></td>
            </tr>
            <tr>
              <td><strong>System Dictionary Data</strong></td>
              <td>Mozc OSS dictionary data (<code>system.sohdict</code>)</td>
              <td><code>BSD-3-Clause</code> (+ upstream notices)</td>
            </tr>
            <tr>
              <td><strong>On-Device LM Weights</strong></td>
              <td><strong>Soh-LM v1</strong> (37.4M Q8_0 <code>system.sohlm</code>, initialized from <code>rinna/japanese-gpt2-xsmall</code>, distilled from Apache-2.0 8B teachers over permissive corpora)</td>
              <td><code>Apache-2.0</code> + <code>MIT</code> base notice</td>
            </tr>
            <tr>
              <td><strong>Optional Linux BLAS</strong></td>
              <td>OpenBLAS runtime library (when built with <code>--cblas</code>)</td>
              <td><code>BSD-3-Clause</code></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>
`;

// ---------- PAGE 7: 404 ----------
const notFoundBody = `
  <section class="cta-band hero-atmosphere" style="padding:110px 0;">
    <div class="container">
      <div class="eyebrow-pill"><span class="ruby-dot"></span><span>404</span></div>
      <h1 style="margin:18px 0 12px;font-size:42px;letter-spacing:-0.04em;">${bi("Page not found.", "ページが見つかりません。")}</h1>
      <p>${bi("The page you requested does not exist on soh.elsoul.nl.", "指定されたページは soh.elsoul.nl に見つかりませんでした。")}</p>
      <div class="btn-row">
        <a class="btn btn-primary" href="/">${bi("Back to Home", "ホームに戻る")}</a>
        <a class="btn btn-secondary" href="/download/">${bi("Download Soh", "Soh をダウンロード")}</a>
      </div>
    </div>
  </section>
`;

const PAGES = [
  {
    out: "index.html",
    canonicalPath: "/",
    activeNav: "/",
    title: "Soh — Japanese input that reads intent.",
    description: "Japanese input that reads intent — local-first Japanese IME in Rust with a 39 MB on-device LM for macOS & Linux.",
    body: homeBody,
  },
  {
    out: "architecture/index.html",
    canonicalPath: "/architecture/",
    activeNav: "/architecture/",
    title: "Architecture — Soh",
    description: "Inside Soh's reading-exact Rust lattice, 39.2 MB Q8_0 prefix-tree local LM, and shared C ABI v6 for macOS & Linux.",
    body: architectureBody,
  },
  {
    out: "benchmarks/index.html",
    canonicalPath: "/benchmarks/",
    activeNav: "/benchmarks/",
    title: "Benchmarks — Soh",
    description: "Reproducible zero-learning benchmarks for Soh on AJIMEE-Bench (73.0%, Soh-LM v1), real-Mac live GUI evaluation (97.8%, v0.1.0), and Ubuntu Linux.",
    body: benchmarksBody,
  },
  {
    out: "privacy/index.html",
    canonicalPath: "/privacy/",
    activeNav: "/privacy/",
    title: "Privacy & Security — Soh",
    description: "Zero network calls, zero text logs, zero screen capture, and 5-layer secure-field isolation verified on every build.",
    body: privacyBody,
  },
  {
    out: "roadmap/index.html",
    canonicalPath: "/roadmap/",
    activeNav: "/roadmap/",
    title: "Roadmap & Vision — Soh",
    description: "Why clean local Japanese input matters in the AI era, plus Soh's P0-P3 roadmap from macOS/Linux IME to Soh Voice and iOS.",
    body: roadmapBody,
  },
  {
    out: "download/index.html",
    canonicalPath: "/download/",
    activeNav: "/download/",
    title: "Download Soh — macOS & Ubuntu Linux",
    description: "Download or build Soh v0.1.0 for macOS Apple Silicon (.pkg) and Ubuntu 26.04 Linux (.deb). Apache-2.0, zero network calls.",
    body: downloadBody,
  },
  {
    out: "404.html",
    canonicalPath: "/404.html",
    activeNav: "",
    title: "404 — Soh",
    description: "Page not found on soh.elsoul.nl.",
    body: notFoundBody,
  },
];

// Clean & rebuild dist/
fs.rmSync(DIST, { recursive: true, force: true });
fs.mkdirSync(path.join(DIST, "assets", "logos"), { recursive: true });
fs.mkdirSync(path.join(DIST, "assets", "sources"), { recursive: true });

// Copy styles, JS, and official brand assets
copyFileSync(path.join(SRC, "styles.css"), path.join(DIST, "assets", "styles.css"));
copyFileSync(path.join(SRC, "app.js"), path.join(DIST, "assets", "app.js"));

for (const png of [
  "soh-icon-1024.png",
  "soh-hero-dark.png",
  "soh-hero-light.png",
  "soh-ogp-1200x630.png",
]) {
  copyFileSync(path.join(BRAND, png), path.join(DIST, "assets", png));
}

for (const svg of [
  "soh-symbol-ruby.svg",
  "soh-symbol-ruby-inverse.svg",
  "soh-logo-horizontal-dark.svg",
  "soh-logo-horizontal-light.svg",
  "soh-wordmark-ink.svg",
  "soh-wordmark-paper.svg",
]) {
  copyFileSync(path.join(BRAND, "logos", svg), path.join(DIST, "assets", "logos", svg));
}

for (const svg of [
  "macos-wordmark-dark-import.svg",
  "macos-wordmark-light-import.svg",
  "ubuntu-circle-of-friends-white.svg",
  "ubuntu-circle-of-friends-ink.svg",
]) {
  copyFileSync(path.join(BRAND, "sources", svg), path.join(DIST, "assets", "sources", svg));
}

// Render HTML pages
for (const page of PAGES) {
  const outPath = path.join(DIST, page.out);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, renderLayout(page), "utf8");
}

// Cloudflare Pages security & cache headers
fs.writeFileSync(
  path.join(DIST, "_headers"),
  `/*
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: strict-origin-when-cross-origin
  Permissions-Policy: camera=(), microphone=(), geolocation=()

/assets/*
  Cache-Control: public, max-age=86400
`,
  "utf8"
);

// robots.txt & sitemap.xml
fs.writeFileSync(
  path.join(DIST, "robots.txt"),
  `User-agent: *
Allow: /

Sitemap: ${SITE_URL}/sitemap.xml
`,
  "utf8"
);

const sitemapUrls = PAGES.filter((p) => p.out !== "404.html")
  .map((p) => `  <url><loc>${SITE_URL}${p.canonicalPath}</loc></url>`)
  .join("\n");
fs.writeFileSync(
  path.join(DIST, "sitemap.xml"),
  `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${sitemapUrls}
</urlset>
`,
  "utf8"
);

console.log(`Built ${PAGES.length} pages + brand assets into ${path.relative(ROOT, DIST)}/`);
