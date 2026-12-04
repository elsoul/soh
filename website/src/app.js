(() => {
  const root = document.documentElement;

  // Theme toggle
  const setTheme = (theme) => {
    root.setAttribute("data-theme", theme);
    try { localStorage.setItem("soh-theme", theme); } catch {}
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
      btn.textContent = theme === "dark" ? "☀" : "☾";
    });
  };

  // Language toggle (en / ja)
  const setLang = (lang) => {
    root.setAttribute("data-lang", lang);
    root.setAttribute("lang", lang);
    try { localStorage.setItem("soh-lang", lang); } catch {}
    document.querySelectorAll("[data-lang-toggle]").forEach((btn) => {
      btn.textContent = lang === "en" ? "日本語" : "EN";
    });
    renderActiveScenario();
  };

  // Interactive Hero IME scenarios (all based on verified Soh conversions)
  const SCENARIOS = [
    {
      id: "lunar",
      file: "lunar-report.md — Soh (IMKit / IBus)",
      reading: "うちゅうこうせき",
      ctx: "月面探査の記録。持ち帰った",
      prefixShort: "月面…持ち帰った",
      selected: "宇宙鉱石",
      cands: [
        { text: "宇宙鉱石", meta: "B3-Ctx" },
        { text: "宇宙功績", meta: "lattice #1" },
        { text: "宇宙航跡", meta: "Δ +492" },
      ],
      branches: [
        { text: "#1 宇宙鉱石", meta: "15.4 ms", top: true },
        { text: "#2 宇宙功績", meta: "Δ +418", top: false },
        { text: "#3..8 他6経路", meta: "99.7% @8", top: false },
      ],
      latency: "15.4 ms",
      guardEn: "Non-pollution guard: 大きな功績 unharmed",
      guardJa: "非汚染ガード: 大きな功績 はそのまま維持",
    },
    {
      id: "machi",
      file: "release-notes.md — Soh (IMKit / IBus)",
      reading: "あくてぃべーしょんまち",
      ctx: "アカウントの登録が完了し、現在",
      prefixShort: "登録が完了し、現在",
      selected: "アクティベーション待ち",
      cands: [
        { text: "アクティベーション待ち", meta: "B3-Ctx" },
        { text: "アクティベーション街", meta: "Δ +612" },
        { text: "アクティベーション町", meta: "Δ +790" },
      ],
      branches: [
        { text: "#1 アクティベーション待ち", meta: "16.1 ms", top: true },
        { text: "#2 アクティベーション街", meta: "Δ +612", top: false },
        { text: "#3..8 他6経路", meta: "suffix calibrated", top: false },
      ],
      latency: "16.1 ms",
      guardEn: "Standalone guard: まち → 街 / 町 preserved",
      guardJa: "単独語ガード: 「まち → 街 / 町」はそのまま維持",
    },
    {
      id: "kaitei",
      file: "spec-v2.md — Soh (IMKit / IBus)",
      reading: "かいてい",
      ctx: "設計レビューの結果を受けて仕様書を",
      prefixShort: "受けて仕様書を",
      selected: "改訂",
      cands: [
        { text: "改訂", meta: "B3-Ctx" },
        { text: "海底", meta: "Δ +534" },
        { text: "改定", meta: "Δ +128" },
      ],
      branches: [
        { text: "#1 改訂", meta: "14.8 ms", top: true },
        { text: "#2 改定", meta: "Δ +128", top: false },
        { text: "#3 海底", meta: "Δ +534", top: false },
      ],
      latency: "14.8 ms",
      guardEn: "Left context ≤48 chars · zero cloud calls",
      guardJa: "直前段落 ≤48 文字のみ参照・クラウド通信ゼロ",
    },
    {
      id: "colloquial",
      file: "chat-draft.txt — Soh (IMKit / IBus)",
      reading: "はやくいかなきゃ",
      ctx: "もう終電の時間だから",
      prefixShort: "終電の時間だから",
      selected: "早く行かなきゃ",
      cands: [
        { text: "早く行かなきゃ", meta: "System A + LM" },
        { text: "速く行かなきゃ", meta: "Δ +286" },
        { text: "早く行か無きゃ", meta: "Δ +540" },
      ],
      branches: [
        { text: "#1 早く行かなきゃ", meta: "15.9 ms", top: true },
        { text: "#2 速く行かなきゃ", meta: "Δ +286", top: false },
        { text: "#3..8 他6経路", meta: "0 hallucinations", top: false },
      ],
      latency: "15.9 ms",
      guardEn: "Morphosyntactic invariant filter (<0.5 µs)",
      guardJa: "形態統語不変条件フィルタ (<0.5 µs) 適用済",
    },
  ];

  let activeIdx = 0;

  function renderActiveScenario() {
    const stage = document.getElementById("ime-demo");
    if (!stage) return;
    const s = SCENARIOS[activeIdx];
    const isJa = root.getAttribute("data-lang") === "ja";
    const fileEl = stage.querySelector("[data-demo-file]");
    const ctxEl = stage.querySelector("[data-demo-ctx]");
    const preEl = stage.querySelector("[data-demo-preedit]");
    const candsEl = stage.querySelector("[data-demo-cands]");
    const prefixEl = stage.querySelector("[data-demo-prefix]");
    const branchesEl = stage.querySelector("[data-demo-branches]");
    const latEl = stage.querySelector("[data-demo-latency]");
    const guardEl = stage.querySelector("[data-demo-guard]");

    if (fileEl) fileEl.textContent = s.file;
    if (ctxEl) ctxEl.textContent = s.ctx;
    if (preEl) preEl.textContent = s.selected;
    if (prefixEl) prefixEl.textContent = s.prefixShort;
    if (latEl) latEl.textContent = s.latency;
    if (guardEl) guardEl.textContent = isJa ? s.guardJa : s.guardEn;

    if (candsEl) {
      candsEl.innerHTML = s.cands
        .map(
          (c, i) =>
            `<div class="cand-row${i === 0 ? " selected" : ""}">` +
            `<span><span class="cand-num">${i + 1}</span>${c.text}</span>` +
            `<span class="cand-meta">${c.meta}</span>` +
            `</div>`
        )
        .join("");
    }
    if (branchesEl) {
      branchesEl.innerHTML = s.branches
        .map(
          (b) =>
            `<div class="branch-item${b.top ? " top" : ""}">` +
            `<span>${b.text}</span>` +
            `<span class="branch-delta">${b.meta}</span>` +
            `</div>`
        )
        .join("");
    }

    stage.querySelectorAll(".scenario-tab").forEach((tab, idx) => {
      tab.setAttribute("aria-selected", idx === activeIdx ? "true" : "false");
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    const initialTheme = root.getAttribute("data-theme") || "dark";
    setTheme(initialTheme);
    const initialLang = root.getAttribute("data-lang") || "en";
    setLang(initialLang);

    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cur = root.getAttribute("data-theme") === "light" ? "dark" : "light";
        setTheme(cur);
      });
    });

    document.querySelectorAll("[data-lang-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cur = root.getAttribute("data-lang") === "ja" ? "en" : "ja";
        setLang(cur);
      });
    });

    // Mobile drawer
    const menuBtn = document.querySelector("[data-mobile-menu]");
    const drawer = document.getElementById("mobile-drawer");
    if (menuBtn && drawer) {
      menuBtn.addEventListener("click", () => {
        const open = drawer.classList.toggle("open");
        menuBtn.setAttribute("aria-expanded", String(open));
      });
    }

    // Scenario tabs
    document.querySelectorAll(".scenario-tab").forEach((tab, idx) => {
      tab.addEventListener("click", () => {
        activeIdx = idx;
        renderActiveScenario();
      });
    });

    // Copy buttons
    document.querySelectorAll("[data-copy-target]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pre = btn.closest(".code-block")?.querySelector("pre");
        if (!pre) return;
        try {
          await navigator.clipboard.writeText(pre.textContent.trim());
          const prev = btn.textContent;
          btn.textContent = root.getAttribute("data-lang") === "ja" ? "コピー済" : "Copied";
          setTimeout(() => { btn.textContent = prev; }, 1600);
        } catch {}
      });
    });
  });
})();
