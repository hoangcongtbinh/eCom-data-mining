/* ============================================================================
   eCom RecSys Demo Dashboard — Interactive Vanilla JS Client
   Zero CDN · Works 100% offline with FastAPI backend at /api/*
   ============================================================================ */
(function () {
  "use strict";

  const C = window.DemoCharts;
  const esc = C.escapeHtml;

  const MODEL_COLORS = {
    lightgbm: "var(--blue)",
    hybrid: "var(--teal)",
    als: "var(--violet)",
    item_cf: "var(--amber)",
    popularity: "var(--slate)",
  };

  const state = {
    activeTab: "backtest",
    topK: 10,
    health: null,

    // Cache for tabs
    overviewData: null,
    funnelSource: "eda_80k",

    rulesState: { clusterId: 3, level: "all", minLift: 1.2, subTab: "rules", search: "", highlightRuleId: null },
    rulesData: null,

    benchState: { userGroup: "all", k: 10, errorMetric: "HitRate@10" },
    benchData: null,

    btMeta: null,
    btState: {
      model: "lightgbm",
      userId: 513315832,
      clusterFilter: "all",
      onlyHit: false,
      battleMode: false,
      compareModel: "popularity",
      poolSize: null,
      uidError: "",
      pinnedTrace: null,
    },
    btData: null,
  };

  /* -------------------- Formatting & Utilities -------------------- */
  const fmtNum = (n) => Number(n ?? 0).toLocaleString("en-US");
  const fmtMoney = (n) => "$" + Number(n ?? 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const fmtScore = (n, d = 4) => Number(n ?? 0).toFixed(d);
  const fmtPct = (n, d = 1) => (Number(n ?? 0) * 100).toFixed(d) + "%";

  function toast(msg) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  async function apiGet(url) {
    const res = await fetch(url);
    let data = null;
    try { data = await res.json(); } catch (_) {}
    if (!res.ok) {
      const msg = (data && data.detail) || `Lỗi HTTP ${res.status}`;
      const err = new Error(msg);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function reasonBadgeClass(badge) {
    const b = String(badge || "").toLowerCase();
    if (b.includes("luật")) return "badge-violet";
    if (b.includes("item-cf")) return "badge-teal";
    if (b.includes("als")) return "badge-sky";
    if (b.includes("fallback")) return "badge-amber";
    if (b.includes("ngành")) return "badge-blue";
    return "badge-slate";
  }

  /* -------------------- Theme Toggle -------------------- */
  function initTheme() {
    const btn = document.getElementById("theme-toggle");
    if (!btn) return;
    const syncLabel = () => {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      btn.setAttribute("aria-label", isDark ? "Chuyển sang chế độ Sáng" : "Chuyển sang chế độ Tối");
      btn.title = isDark ? "Chế độ Sáng" : "Chế độ Tối";
    };
    syncLabel();
    btn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("ecom_demo_theme", next); } catch (_) {}
      syncLabel();
    });
  }

  /* -------------------- Health Popover -------------------- */
  async function loadHealth() {
    try {
      const h = await apiGet("/api/health");
      state.health = h;
      const btn = document.getElementById("health-btn");
      const lbl = document.getElementById("health-label");
      const pop = document.getElementById("health-popover");
      lbl.textContent = `${h.ready_count}/${h.total_count} Data Ready`;
      btn.classList.toggle("partial", h.status !== "ok");

      const rowsHtml = h.files
        .map(
          (f) =>
            `<div class="health-pop-row">` +
            `<span>${f.ok ? "✅" : "⏳"} <span class="mono">${esc(f.label)}</span></span>` +
            `<span class="mono" style="color:var(--muted)">${f.ok ? fmtNum(f.rows) : "—"}</span>` +
            `</div>`
        )
        .join("");

      pop.innerHTML =
        `<div class="health-pop-head"><span>Data Contract Status</span><span class="mono" style="color:var(--blue-ink)">${h.load_time_ms} ms</span></div>` +
        `<div style="font-size:0.73rem;color:var(--muted);margin-bottom:6px">` +
        `Test users: <strong class="mono">${fmtNum(h.test_users)}</strong> · Rules: <strong class="mono">${fmtNum(h.rules_count)}</strong> · Seq: <strong class="mono">${fmtNum(h.seq_count)}</strong>` +
        `</div>` +
        rowsHtml;
    } catch (err) {
      document.getElementById("health-label").textContent = "Mất kết nối API";
    }
  }

  /* -------------------- Topbar Navigation -------------------- */
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-pill").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-view").forEach((v) => {
      v.classList.toggle("active", v.id === `view-${tabName}`);
    });
    C.hideTooltip();

    if (tabName === "backtest") {
      ensureBacktestLoaded();
    } else if (tabName === "overview") {
      ensureOverviewLoaded();
    } else if (tabName === "rules") {
      ensureRulesLoaded();
    } else if (tabName === "benchmark") {
      ensureBenchmarkLoaded();
    }
  }

  function initTopbar() {
    document.querySelectorAll(".tab-pill").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.querySelectorAll("#topbar-k .k-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const k = Number(btn.dataset.k);
        if (k === state.topK) return;
        state.topK = k;
        document.querySelectorAll("#topbar-k .k-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.k) === k));
        if (state.btMeta) {
          try {
            state.btMeta = await apiGet(`/api/backtest/meta?top_k=${state.topK}`);
          } catch (_) {}
        }
        if (state.activeTab === "backtest" || state.btData) {
          await loadBacktestUser(state.btState.userId, state.btState.model, { clearError: true });
        }
      });
    });

    const hBtn = document.getElementById("health-btn");
    const hPop = document.getElementById("health-popover");
    hBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = hPop.classList.contains("hidden");
      hPop.classList.toggle("hidden", !willOpen);
      hBtn.setAttribute("aria-expanded", String(willOpen));
    });
    document.addEventListener("click", (e) => {
      if (!hPop.contains(e.target) && e.target !== hBtn) {
        hPop.classList.add("hidden");
        hBtn.setAttribute("aria-expanded", "false");
      }
    });
  }

  /* -------------------- Keyboard Shortcuts -------------------- */
  function initKeyboard() {
    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
      if (e.key === "Escape") {
        document.getElementById("health-popover")?.classList.add("hidden");
        if (state.btState.pinnedTrace) {
          state.btState.pinnedTrace = null;
          clearTraceHighlight();
        }
        return;
      }
      if (["input", "select", "textarea"].includes(tag)) return;
      if (state.activeTab !== "backtest" || !state.btMeta?.quick_cases?.length) return;

      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const cases = state.btMeta.quick_cases;
        let idx = cases.findIndex((c) => c.user_id === state.btState.userId && c.model === state.btState.model);
        if (idx === -1) idx = e.key === "ArrowRight" ? -1 : 0;
        const nextIdx = e.key === "ArrowRight" ? (idx + 1) % cases.length : (idx - 1 + cases.length) % cases.length;
        const target = cases[nextIdx];
        e.preventDefault();
        selectQuickCase(target);
      }
    });
  }

  /* ============================================================================
     TAB 1 — USER BACKTESTING (CORE DEMO)
     ============================================================================ */
  async function ensureBacktestLoaded() {
    if (!state.btMeta) {
      try {
        state.btMeta = await apiGet(`/api/backtest/meta?top_k=${state.topK}`);
        if (state.btMeta.default_model) state.btState.model = state.btMeta.default_model;
        if (state.btMeta.default_user_id) state.btState.userId = state.btMeta.default_user_id;
        state.btState.compareModel = state.btState.model === "lightgbm" ? "popularity" : "lightgbm";
      } catch (err) {
        document.getElementById("view-backtest").innerHTML = `<div class="inline-error">Không nạp được Backtesting metadata: ${esc(err.message)}</div>`;
        return;
      }
    }
    if (!state.btData) {
      await loadBacktestUser(state.btState.userId, state.btState.model, { clearError: true });
    } else {
      renderBacktestView();
    }
  }

  function defaultCompareFor(primaryModel) {
    if (primaryModel === "lightgbm") return "popularity";
    if (state.btMeta?.models?.includes("lightgbm")) return "lightgbm";
    return state.btMeta?.models?.find((m) => m !== primaryModel) || primaryModel;
  }

  async function selectQuickCase(qc) {
    state.btState.model = qc.model;
    state.btState.userId = qc.user_id;
    state.btState.clusterFilter = "all";
    state.btState.onlyHit = false;
    state.btState.compareModel = defaultCompareFor(qc.model);
    state.btState.pinnedTrace = null;
    await loadBacktestUser(qc.user_id, qc.model, { clearError: true });
  }

  async function loadBacktestUser(userId, model, opts = {}) {
    const compare = state.btState.battleMode ? state.btState.compareModel : "";
    const url = `/api/backtest/user?user_id=${encodeURIComponent(String(userId))}&model=${encodeURIComponent(model)}&top_k=${state.topK}${compare ? `&compare_model=${encodeURIComponent(compare)}` : ""}`;
    try {
      const data = await apiGet(url);
      state.btData = data;
      state.btState.userId = data.profile.user_id;
      state.btState.model = data.model;
      state.btState.pinnedTrace = null;
      if (opts.clearError) state.btState.uidError = "";
      renderBacktestView();
    } catch (err) {
      state.btState.uidError = err.message;
      renderBacktestView();
    }
  }

  async function pickRandomUser() {
    try {
      const q = new URLSearchParams({
        model: state.btState.model,
        cluster: state.btState.clusterFilter,
        only_hit: String(state.btState.onlyHit),
        top_k: String(state.topK),
        exclude_uid: String(state.btState.userId),
      });
      const res = await apiGet(`/api/backtest/random?${q.toString()}`);
      state.btState.poolSize = res.pool_size;
      state.btState.uidError = "";
      await loadBacktestUser(res.user_id, state.btState.model, { clearError: true });
      toast(`Đã chọn ngẫu nhiên user #${res.user_id} (bể ${fmtNum(res.pool_size)} users)`);
    } catch (err) {
      state.btState.uidError = err.message;
      renderBacktestView();
    }
  }

  function renderProductCardHtml(item, opts = {}) {
    const classes = ["prod-card"];
    if (opts.gt) classes.push(item.predicted ? "is-hit" : "is-miss");
    const attrs = [];
    if (opts.obs) {
      attrs.push(`data-obs-pid="${item.product_id}"`);
      attrs.push(`data-obs-cat="${esc(item.category_code)}"`);
    }
    if (opts.gt) {
      attrs.push(`data-gt-pid="${item.product_id}"`);
      attrs.push(`data-gt-cat="${esc(item.category_code)}"`);
    }
    const rightBadge = opts.gt
      ? item.predicted
        ? `<span class="badge badge-emerald">✅ HIT #${item.predicted_rank}</span>`
        : `<span class="badge badge-slate">Bỏ lỡ</span>`
      : `<span class="mono" style="font-size:0.74rem;font-weight:700;color:var(--text)">${fmtMoney(item.price)}</span>`;

    return `
      <div class="${classes.join(" ")}" ${attrs.join(" ")}>
        <div class="prod-top">
          <div class="prod-brand-row">
            <span class="brand-chip">${esc(item.brand)}</span>
            <span class="cat-short" title="${esc(item.category_code)}">${esc(item.short_cat)}</span>
          </div>
          ${rightBadge}
        </div>
        <div class="prod-meta">
          <span class="mono">#${item.product_id}</span>
          <span>${opts.gt ? `${fmtMoney(item.price)} · ` : ""}score <strong class="mono">${Number(item.interaction_score).toFixed(1)}</strong> · ${item.event_counts} ev</span>
        </div>
      </div>
    `;
  }

  function renderRecCardHtml(rec, maxScore, opts = {}) {
    const widthPct = maxScore > 0 ? Math.max(6, Math.round((rec.final_score / maxScore) * 100)) : 10;
    const ruleAttr = (rec.matched_rule_ids || []).join(",");
    const seqAttr = (rec.matched_seq_keys || []).join(",");
    const interactiveAttr = opts.battle
      ? ""
      : `data-rec-pid="${rec.product_id}" data-rec-cat="${esc(rec.category_code)}" data-rec-rules="${esc(ruleAttr)}" data-rec-seq="${esc(seqAttr)}"`;

    const badgeCls = reasonBadgeClass(rec.reason_badge);
    return `
      <div class="rec-card ${rec.is_hit ? "is-hit" : ""}" ${interactiveAttr} title="${esc(rec.raw_explanation || "")}">
        <div class="rec-layout">
          <div class="rank-num">#${rec.rank}</div>
          <div class="rec-main">
            <div class="prod-top">
              <div class="prod-brand-row">
                <span class="brand-chip">${esc(rec.brand)}</span>
                <span class="cat-short" title="${esc(rec.category_code)}">${esc(rec.short_cat)}</span>
              </div>
              <div style="display:flex;align-items:center;gap:4px">
                <span class="badge ${badgeCls}">${esc(rec.reason_badge)}</span>
                ${rec.is_hit ? `<span class="badge badge-emerald">✅ HIT</span>` : ""}
              </div>
            </div>
            <div class="score-bar-wrap">
              <div class="score-track"><div class="score-fill" style="width:${widthPct}%"></div></div>
              <span class="mono" style="font-size:0.72rem;font-weight:700;min-width:46px;text-align:right">${fmtScore(rec.final_score)}</span>
              <span class="mono" style="font-size:0.71rem;color:var(--muted);min-width:52px;text-align:right">${fmtMoney(rec.price)}</span>
            </div>
            <div class="rec-exp" title="${esc(rec.raw_explanation)}">
              <span class="mono">#${rec.product_id}</span> · ${esc(rec.raw_explanation || "—")}
            </div>
          </div>
        </div>
      </div>
    `;
  }

  function applyTraceHighlight(spec) {
    const view = document.getElementById("view-backtest");
    if (!view || !state.btData) return;
    if (!spec) { clearTraceHighlight(); return; }

    const obsCards = view.querySelectorAll("[data-obs-pid]");
    const recCards = view.querySelectorAll("[data-rec-pid]");
    const gtCards = view.querySelectorAll("[data-gt-pid]");
    const ruleRows = view.querySelectorAll("[data-rule-id]");
    const seqRows = view.querySelectorAll("[data-seq-key]");

    const all = [...obsCards, ...recCards, ...gtCards, ...ruleRows, ...seqRows];
    all.forEach((el) => { el.classList.remove("trace-active"); el.classList.add("trace-dim"); });

    const targetPid = String(spec.pid);
    const targetCat = spec.cat || "";
    const matchedRules = new Set();
    const matchedSeqs = new Set();
    const triggerPids = new Set([targetPid]);
    const triggerCats = new Set(targetCat && targetCat !== "unknown" ? [targetCat] : []);

    // Collect rules & seqs linked to this product
    (state.btData.activated_rules || []).forEach((r) => {
      const hitItem = r.rule_level === "item" && (r.target_items || []).map(String).includes(targetPid);
      const hitCat = r.rule_level === "category" && targetCat !== "unknown" && (r.target_cats || []).includes(targetCat);
      if (hitItem || hitCat) {
        matchedRules.add(r.rule_id);
        (r.trigger_items || []).forEach((p) => triggerPids.add(String(p)));
        (r.trigger_cats || []).forEach((c) => triggerCats.add(c));
      }
    });
    (state.btData.activated_seq || []).forEach((s) => {
      if (String(s.target_item) === targetPid) {
        matchedSeqs.add(s.seq_key);
        triggerPids.add(String(s.source_item));
      }
    });

    const activate = (el) => { el.classList.remove("trace-dim"); el.classList.add("trace-active"); };

    recCards.forEach((el) => {
      if (el.dataset.recPid === targetPid) activate(el);
    });
    gtCards.forEach((el) => {
      if (el.dataset.gtPid === targetPid) activate(el);
    });
    obsCards.forEach((el) => {
      if (triggerPids.has(el.dataset.obsPid) || (el.dataset.obsCat && el.dataset.obsCat !== "unknown" && triggerCats.has(el.dataset.obsCat))) {
        activate(el);
      }
    });
    ruleRows.forEach((el) => {
      if (matchedRules.has(el.dataset.ruleId)) activate(el);
    });
    seqRows.forEach((el) => {
      if (matchedSeqs.has(el.dataset.seqKey)) activate(el);
    });
  }

  function clearTraceHighlight() {
    const view = document.getElementById("view-backtest");
    if (!view) return;
    view.querySelectorAll(".trace-active, .trace-dim").forEach((el) => {
      el.classList.remove("trace-active", "trace-dim");
    });
  }

  function formatDeltaBadge(a, b, decimals = 4) {
    const diff = a - b;
    if (Math.abs(diff) < 1e-6) return `<span class="badge badge-slate">Hòa</span>`;
    if (diff > 0) return `<span class="badge badge-emerald">+${diff.toFixed(decimals)}</span>`;
    return `<span class="badge badge-rose">${diff.toFixed(decimals)}</span>`;
  }

  function renderBacktestView() {
    const view = document.getElementById("view-backtest");
    if (!state.btData || !state.btMeta) return;

    const d = state.btData;
    const p = d.profile;
    const s = d.summary;
    const activeCase = state.btMeta.quick_cases.find(
      (c) => c.user_id === state.btState.userId && c.model === state.btState.model
    );

    const chipsHtml = state.btMeta.quick_cases
      .map((qc) => {
        const isAct = activeCase && activeCase.id === qc.id;
        return `<button type="button" class="case-chip ${isAct ? "active" : ""}" data-case-id="${esc(qc.id)}">` +
          `<span>${esc(qc.short_label)}</span>` +
          `<span class="chip-tag">${esc(qc.hits + "/" + qc.gt_count)}</span>` +
          `</button>`;
      })
      .join("");

    const storyText = activeCase
      ? activeCase.story
      : `Đang xem trực tiếp Test User #${p.user_id} (${p.activity_bucket}) trên mô hình ${d.model}.`;

    const modelOpts = state.btMeta.models
      .map((m) => `<option value="${esc(m)}" ${m === state.btState.model ? "selected" : ""}>${esc(m)}</option>`)
      .join("");
    const cmpOpts = state.btMeta.models
      .filter((m) => m !== state.btState.model)
      .map((m) => `<option value="${esc(m)}" ${m === state.btState.compareModel ? "selected" : ""}>${esc(m)}</option>`)
      .join("");
    const clusterOpts = state.btMeta.cluster_filters
      .map((f) => `<option value="${esc(f.value)}" ${f.value === state.btState.clusterFilter ? "selected" : ""}>${esc(f.label)}</option>`)
      .join("");

    const poolHint = state.btState.poolSize ? ` (${fmtNum(state.btState.poolSize)})` : "";
    const hitCardClass = s.hits > 0 ? "kpi-hit" : "kpi-miss";

    const kpiHtml = `
      <div class="grid-4 section-gap">
        <div class="kpi-card">
          <div class="kpi-label">Cụm dự đoán</div>
          <div class="kpi-value kpi-value-sm">${p.cluster_id !== null ? `Cụm ${p.cluster_id} — ${esc(p.label_vi)}` : "Chưa có"}</div>
          <div class="kpi-sub"><span class="mono">${esc(p.cluster_name)}</span></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Hành vi 01–24/10</div>
          <div class="kpi-value num">${fmtNum(p.frequency_sessions)} phiên</div>
          <div class="kpi-sub"><span class="mono">${fmtNum(p.obs_events)}</span> sự kiện · <span class="badge badge-slate">${esc(p.activity_bucket)}</span></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Chi tiêu 01–24/10</div>
          <div class="kpi-value mono">${fmtMoney(p.monetary_total)}</div>
          <div class="kpi-sub">Ngành chính: <strong>${esc(p.top_category)}</strong></div>
        </div>
        <div class="kpi-card ${hitCardClass}">
          <div class="kpi-label">Kết quả Top-${d.top_k} (${esc(d.model)})</div>
          <div class="kpi-value mono">${s.hits}/${s.gt_count} HIT</div>
          <div class="kpi-sub">NDCG@${d.top_k}: <strong class="mono">${fmtScore(s.ndcg_at_k)}</strong> · Recall: <strong class="mono">${fmtScore(s.recall_at_k)}</strong></div>
        </div>
      </div>
    `;

    // Main content: Normal 3-column timeline OR Battle side-by-side
    let mainHtml = "";
    if (state.btState.battleMode && d.compare) {
      const cmp = d.compare;
      const maxA = Math.max(...d.recommendations.map((r) => r.final_score), 0.001);
      const maxB = Math.max(...cmp.recommendations.map((r) => r.final_score), 0.001);

      const obsChips = d.observed_history.length
        ? d.observed_history.slice(0, 12).map((o) => `<span class="mini-chip">${esc(o.brand)} · ${esc(o.short_cat)}</span>`).join("")
        : `<span class="mini-chip">Zero-History (chưa có tương tác 01–24/10)</span>`;
      const gtChips = d.ground_truth
        .map((g) => `<span class="mini-chip ${g.predicted ? "hit" : ""}">${g.predicted ? "✅" : "○"} ${esc(g.brand)} · ${esc(g.short_cat)} (#${g.product_id})</span>`)
        .join("");

      mainHtml = `
        <div class="battle-scoreboard section-gap">
          <div class="battle-side">
            <div class="battle-model-name"><span class="badge badge-blue">A</span> ${esc(d.model)}</div>
            <div class="battle-metrics-row mono">
              <span>HIT: <strong>${s.hits}/${s.gt_count}</strong></span>
              <span>NDCG@${d.top_k}: <strong>${fmtScore(s.ndcg_at_k)}</strong> ${formatDeltaBadge(s.ndcg_at_k, cmp.summary.ndcg_at_k)}</span>
              <span>Recall: <strong>${fmtScore(s.recall_at_k)}</strong></span>
            </div>
          </div>
          <div class="battle-vs">⚔️ VS</div>
          <div class="battle-side right">
            <div class="battle-model-name">${esc(cmp.model)} <span class="badge badge-slate">B</span></div>
            <div class="battle-metrics-row mono">
              <span>HIT: <strong>${cmp.summary.hits}/${cmp.summary.gt_count}</strong></span>
              <span>NDCG@${d.top_k}: <strong>${fmtScore(cmp.summary.ndcg_at_k)}</strong> ${formatDeltaBadge(cmp.summary.ndcg_at_k, s.ndcg_at_k)}</span>
              <span>Recall: <strong>${fmtScore(cmp.summary.recall_at_k)}</strong></span>
            </div>
          </div>
        </div>

        <div class="card section-gap" style="padding:10px 14px">
          <div style="display:flex;gap:14px;flex-wrap:wrap;align-items:center">
            <div style="font-size:0.76rem;font-weight:700;color:var(--muted)">Lịch sử (${d.observed_history.length}):</div>
            <div class="mini-chips">${obsChips}</div>
          </div>
          <div style="display:flex;gap:14px;flex-wrap:wrap;align-items:center;margin-top:8px;padding-top:8px;border-top:1px solid var(--border)">
            <div style="font-size:0.76rem;font-weight:700;color:var(--muted)">Ground Truth (${d.ground_truth.length}):</div>
            <div class="mini-chips">${gtChips}</div>
          </div>
        </div>

        <div class="grid-2 section-gap">
          <div class="timeline-col">
            <div class="col-head">
              <div class="col-title"><span class="badge badge-blue">A</span> ${esc(d.model)} — Top-${d.top_k}</div>
              <span class="badge ${s.hits > 0 ? "badge-emerald" : "badge-slate"}">${s.hits}/${s.gt_count} HIT</span>
            </div>
            <div class="col-body">${d.recommendations.map((r) => renderRecCardHtml(r, maxA, { battle: true })).join("")}</div>
          </div>
          <div class="timeline-col">
            <div class="col-head">
              <div class="col-title"><span class="badge badge-slate">B</span> ${esc(cmp.model)} — Top-${d.top_k}</div>
              <span class="badge ${cmp.summary.hits > 0 ? "badge-emerald" : "badge-slate"}">${cmp.summary.hits}/${cmp.summary.gt_count} HIT</span>
            </div>
            <div class="col-body">${cmp.recommendations.map((r) => renderRecCardHtml(r, maxB, { battle: true })).join("")}</div>
          </div>
        </div>
      `;
    } else {
      const obsBody = d.observed_history.length
        ? d.observed_history.map((item) => renderProductCardHtml(item, { obs: true })).join("")
        : `<div class="empty-box"><strong>Khách Zero-History (Cold-Start)</strong>Không có tương tác nào trong giai đoạn 01–24/10. Hệ thống kích hoạt cơ chế fallback theo độ phổ biến / tín hiệu cụm để vẫn đưa ra Top-${d.top_k} gợi ý.</div>`;

      const maxScore = Math.max(...d.recommendations.map((r) => r.final_score), 0.001);
      const recBody = d.recommendations.map((r) => renderRecCardHtml(r, maxScore)).join("");
      const gtBody = d.ground_truth.length
        ? d.ground_truth.map((item) => renderProductCardHtml(item, { gt: true })).join("")
        : `<div class="empty-box">Không có tương tác tuần 25–31/10.</div>`;

      const rulesListHtml = d.activated_rules.length
        ? d.activated_rules
            .map(
              (r) => `
            <div class="rule-item ${r.hits_topk ? "hits" : ""}" data-rule-id="${esc(r.rule_id)}">
              <div class="rule-row-top">
                <div style="min-width:0;overflow:hidden;text-overflow:ellipsis">
                  <strong>${esc(r.antecedents_desc)}</strong>
                  <span class="rule-arrow">→</span>
                  <strong>${esc(r.consequents_desc)}</strong>
                </div>
                ${r.hits_topk ? `<span class="badge badge-emerald">🎯 Khớp Top-K</span>` : `<span class="badge badge-slate">Kích hoạt</span>`}
              </div>
              <div class="rule-stats">
                <span>${esc(r.rule_id)}</span>
                <span>lift=${Number(r.lift).toFixed(2)}×</span>
                <span>conf=${Number(r.confidence).toFixed(3)}</span>
                <span>supp=${Number(r.support).toFixed(5)}</span>
              </div>
            </div>`
            )
            .join("")
        : `<div class="empty-box">${p.cluster_id === -1 ? "User Zero-History không kích hoạt luật cụm." : "Không có luật FP-Growth khớp đủ vế trái."}</div>`;

      const seqListHtml = d.activated_seq.length
        ? d.activated_seq
            .map(
              (sq) => `
            <div class="seq-item ${sq.hits_topk ? "hits" : ""}" data-seq-key="${esc(sq.seq_key)}">
              <div class="rule-row-top">
                <div style="min-width:0;overflow:hidden;text-overflow:ellipsis">
                  <strong>${esc(sq.source_label)}</strong> <span class="mono" style="color:var(--muted)">(#${sq.source_item})</span>
                  <span class="rule-arrow">→</span>
                  <strong>${esc(sq.target_label)}</strong> <span class="mono" style="color:var(--muted)">(#${sq.target_item})</span>
                </div>
                ${sq.hits_topk ? `<span class="badge badge-emerald">🎯 Khớp Top-K</span>` : `<span class="badge badge-slate">Kích hoạt</span>`}
              </div>
              <div class="rule-stats">
                <span>prob=${(Number(sq.transition_prob) * 100).toFixed(1)}%</span>
                <span>count=${fmtNum(sq.count)}</span>
              </div>
            </div>`
            )
            .join("")
        : `<div class="empty-box">${p.cluster_id === -1 ? "User Zero-History không có chuỗi chuyển tiếp." : "Không có chuỗi A → B khớp lịch sử."}</div>`;

      mainHtml = `
        <div class="trace-bar">
          <span>💡 Rê chuột vào 1 thẻ ở <strong>Top-${d.top_k} Gợi ý</strong> hoặc <strong>Ground Truth</strong> để soi vết lịch sử &amp; luật kích hoạt. Nhấn để ghim (<kbd>Esc</kbd> bỏ ghim).</span>
          <span class="mono">User #${p.user_id}</span>
        </div>

        <div class="timeline-grid" style="margin-top:6px">
          <div class="timeline-col">
            <div class="col-head">
              <div class="col-title"><span class="col-step">1</span> Lịch sử 01–24/10</div>
              <span class="badge badge-slate">${d.observed_history.length} món</span>
            </div>
            <div class="col-body">${obsBody}</div>
          </div>

          <div class="timeline-col">
            <div class="col-head">
              <div class="col-title"><span class="col-step">2</span> Top-${d.top_k} Gợi ý (${esc(d.model)})</div>
              <span class="badge ${s.hits > 0 ? "badge-emerald" : "badge-rose"}">${s.hits}/${s.gt_count} HIT</span>
            </div>
            <div class="col-body">${recBody}</div>
          </div>

          <div class="timeline-col">
            <div class="col-head">
              <div class="col-title"><span class="col-step">3</span> Ground Truth 25–31/10</div>
              <span class="badge badge-blue">${d.ground_truth.length} món</span>
            </div>
            <div class="col-body">${gtBody}</div>
          </div>
        </div>

        <div class="grid-2 section-gap">
          <div class="card">
            <div class="card-header">
              <div class="card-title">🔗 Luật FP-Growth kích hoạt <span class="badge badge-violet">${s.n_rules} luật</span></div>
              <span class="badge badge-emerald">${s.n_rules_hit} khớp Top-K</span>
            </div>
            <div class="rule-list">${rulesListHtml}</div>
          </div>
          <div class="card">
            <div class="card-header">
              <div class="card-title">↪️ Chuỗi chuyển tiếp A → B <span class="badge badge-teal">${s.n_seq} chuỗi</span></div>
              <span class="badge badge-emerald">${s.n_seq_hit} khớp Top-K</span>
            </div>
            <div class="seq-list">${seqListHtml}</div>
          </div>
        </div>
      `;
    }

    view.innerHTML = `
      <div class="case-strip">
        ${chipsHtml}
        <span class="kbd-hint">Chuyển nhanh: <kbd>←</kbd> <kbd>→</kbd></span>
      </div>
      <div class="story-bar">
        <span>${esc(storyText)}</span>
        <span class="mono" style="font-size:0.74rem;opacity:0.85">Test User #${p.user_id}</span>
      </div>
      <div class="query-toolbar">
        <label class="toolbar-field">Mô hình
          <select id="bt-model">${modelOpts}</select>
        </label>
        <button type="button" class="btn btn-battle ${state.btState.battleMode ? "active" : ""}" id="bt-battle-toggle">
          ⚔️ Đọ 2 mô hình
        </button>
        ${state.btState.battleMode ? `<label class="toolbar-field">vs <select id="bt-compare-model">${cmpOpts}</select></label>` : ""}
        <label class="toolbar-field">Nhóm
          <select id="bt-cluster-filter">${clusterOpts}</select>
        </label>
        <label class="toolbar-check">
          <input type="checkbox" id="bt-only-hit" ${state.btState.onlyHit ? "checked" : ""} />
          <span>Chỉ ≥ 1 HIT</span>
        </label>
        <form class="uid-form" id="bt-uid-form" style="margin-left:auto">
          <input type="text" id="bt-uid-input" value="${esc(state.btState.userId)}" placeholder="User ID..." aria-label="Tra cứu User ID" />
          <button type="submit" class="btn">Tìm</button>
        </form>
        <button type="button" class="btn btn-primary" id="bt-random-btn">🎲 Random${poolHint}</button>
      </div>
      ${state.btState.uidError ? `<div class="inline-error">⚠️ ${esc(state.btState.uidError)}</div>` : ""}
      ${kpiHtml}
      ${mainHtml}
    `;

    bindBacktestEvents();
  }

  function bindBacktestEvents() {
    const view = document.getElementById("view-backtest");

    view.querySelectorAll("[data-case-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const qc = state.btMeta.quick_cases.find((c) => c.id === btn.dataset.caseId);
        if (qc) selectQuickCase(qc);
      });
    });

    view.querySelector("#bt-model")?.addEventListener("change", (e) => {
      const m = e.target.value;
      state.btState.model = m;
      if (state.btState.compareModel === m) state.btState.compareModel = defaultCompareFor(m);
      state.btState.poolSize = null;
      loadBacktestUser(state.btState.userId, m, { clearError: true });
    });

    view.querySelector("#bt-battle-toggle")?.addEventListener("click", () => {
      state.btState.battleMode = !state.btState.battleMode;
      if (state.btState.battleMode && (!state.btState.compareModel || state.btState.compareModel === state.btState.model)) {
        state.btState.compareModel = defaultCompareFor(state.btState.model);
      }
      loadBacktestUser(state.btState.userId, state.btState.model, { clearError: true });
    });

    view.querySelector("#bt-compare-model")?.addEventListener("change", (e) => {
      state.btState.compareModel = e.target.value;
      loadBacktestUser(state.btState.userId, state.btState.model, { clearError: true });
    });

    view.querySelector("#bt-cluster-filter")?.addEventListener("change", (e) => {
      state.btState.clusterFilter = e.target.value;
      state.btState.poolSize = null;
    });

    view.querySelector("#bt-only-hit")?.addEventListener("change", (e) => {
      state.btState.onlyHit = e.target.checked;
      state.btState.poolSize = null;
    });

    view.querySelector("#bt-uid-form")?.addEventListener("submit", (e) => {
      e.preventDefault();
      const raw = view.querySelector("#bt-uid-input")?.value.trim() || "";
      loadBacktestUser(raw, state.btState.model, { clearError: true });
    });

    view.querySelector("#bt-random-btn")?.addEventListener("click", pickRandomUser);

    // Interactive Trace Highlight (hover + click pin)
    if (!state.btState.battleMode) {
      const bindTraceEl = (el, pid, cat) => {
        el.addEventListener("mouseenter", () => {
          if (!state.btState.pinnedTrace) applyTraceHighlight({ pid, cat });
        });
        el.addEventListener("mouseleave", () => {
          if (!state.btState.pinnedTrace) clearTraceHighlight();
        });
        el.addEventListener("click", () => {
          if (state.btState.pinnedTrace && state.btState.pinnedTrace.pid === pid) {
            state.btState.pinnedTrace = null;
            clearTraceHighlight();
          } else {
            state.btState.pinnedTrace = { pid, cat };
            applyTraceHighlight({ pid, cat });
          }
        });
      };
      view.querySelectorAll("[data-rec-pid]").forEach((el) => bindTraceEl(el, el.dataset.recPid, el.dataset.recCat));
      view.querySelectorAll("[data-gt-pid]").forEach((el) => bindTraceEl(el, el.dataset.gtPid, el.dataset.gtCat));
    }
  }

  /* ============================================================================
     TAB 2 — OVERVIEW & CLUSTERS
     ============================================================================ */
  async function ensureOverviewLoaded() {
    if (!state.overviewData) {
      try {
        state.overviewData = await apiGet("/api/overview");
      } catch (err) {
        document.getElementById("view-overview").innerHTML = `<div class="inline-error">Không tải được Overview: ${esc(err.message)}</div>`;
        return;
      }
    }
    renderOverviewView();
  }

  function renderOverviewView() {
    const view = document.getElementById("view-overview");
    const d = state.overviewData;
    if (!d) return;
    const k = d.kpis;
    const sc = d.session_comparison;

    let sessionHtml = `<div class="empty-box">Chưa có dữ liệu so sánh session trong eda_summary.json.</div>`;
    if (sc) {
      const o = sc.original_user_session;
      const n = sc.tv1_sessionization;
      const cntDeltaPct = ((n.session_count - o.session_count) / o.session_count) * 100;
      const rateDeltaPp = (n.purchase_session_rate - o.purchase_session_rate) * 100;
      const durDeltaPct = ((n.duration_seconds.mean - o.duration_seconds.mean) / o.duration_seconds.mean) * 100;

      sessionHtml = `
        <div class="grid-3">
          <div class="delta-card">
            <div class="kpi-label">Số lượng session (Train)</div>
            <div class="delta-values">
              <span class="delta-old">${fmtNum(o.session_count)}</span>
              <span>→</span>
              <span class="delta-new">${fmtNum(n.session_count)}</span>
              <span class="badge badge-blue">${cntDeltaPct.toFixed(1)}%</span>
            </div>
            <div class="card-sub">Giảm phiên vụn do gom lại khoảng nghỉ ≤ 30p</div>
          </div>
          <div class="delta-card">
            <div class="kpi-label">Tỷ lệ session có Purchase</div>
            <div class="delta-values">
              <span class="delta-old">${(o.purchase_session_rate * 100).toFixed(2)}%</span>
              <span>→</span>
              <span class="delta-new">${(n.purchase_session_rate * 100).toFixed(2)}%</span>
              <span class="badge badge-emerald">+${rateDeltaPp.toFixed(2)}pp</span>
            </div>
            <div class="card-sub">Phiên phản ánh đúng ý định mua sắm hơn</div>
          </div>
          <div class="delta-card">
            <div class="kpi-label">Duration trung bình (giây)</div>
            <div class="delta-values">
              <span class="delta-old">${o.duration_seconds.mean.toFixed(1)}s</span>
              <span>→</span>
              <span class="delta-new">${n.duration_seconds.mean.toFixed(1)}s</span>
              <span class="badge badge-teal">${durDeltaPct.toFixed(1)}%</span>
            </div>
            <div class="card-sub">Loại bỏ phiên treo vô nghĩa kéo dài cả ngày</div>
          </div>
        </div>
        <div class="grid-2 section-gap">
          <div class="card-sub">
            <div style="font-weight:700;color:var(--text);margin-bottom:6px">So sánh số lượng session (Train)</div>
            <div class="chart-box" id="ov-sc-count"></div>
          </div>
          <div class="card-sub">
            <div style="font-weight:700;color:var(--text);margin-bottom:6px">So sánh thời lượng session (giây)</div>
            <div class="chart-box" id="ov-sc-dur"></div>
          </div>
        </div>
      `;
    }

    const maxRec = Math.max(...d.clusters.map((c) => c.avg_recency_days), 1);
    const maxSes = Math.max(...d.clusters.map((c) => c.avg_sessions), 1);
    const maxMon = Math.max(...d.clusters.map((c) => c.avg_monetary), 1);

    const clusterColors = ["var(--sky)", "var(--teal)", "var(--amber)", "var(--violet)"];
    const personaHtml = d.clusters
      .map((c, idx) => {
        const col = clusterColors[idx % clusterColors.length];
        const bar = (label, valText, pct) => `
          <div class="rfm-row">
            <span class="lbl">${label}</span>
            <div class="rfm-track"><div class="rfm-fill" style="width:${Math.max(4, Math.min(100, pct))}%;background:${col}"></div></div>
            <span class="val">${valText}</span>
          </div>`;
        return `
          <button type="button" class="persona-card" data-jump-cluster="${c.cluster_id}">
            <div class="persona-head">
              <div>
                <div class="persona-title">Cụm ${c.cluster_id}: ${esc(c.label_vi)}</div>
                <div class="persona-raw">${esc(c.cluster_name)}</div>
              </div>
              <span class="badge badge-blue mono">${fmtNum(c.users)}</span>
            </div>
            <div class="persona-note">${esc(c.note)}</div>
            <div class="rfm-bars">
              ${bar("Recency", `${c.avg_recency_days.toFixed(1)}d`, (c.avg_recency_days / maxRec) * 100)}
              ${bar("Sessions", `${c.avg_sessions.toFixed(1)}`, (c.avg_sessions / maxSes) * 100)}
              ${bar("Monetary", `$${c.avg_monetary.toFixed(0)}`, (c.avg_monetary / maxMon) * 100)}
              ${bar("Abandon", `${(c.avg_abandon_rate * 100).toFixed(0)}%`, c.avg_abandon_rate * 100)}
            </div>
            <div class="persona-foot">
              <span>${fmtNum(c.test_users)} test · ${fmtNum(c.rules_count)} luật</span>
              <span>Xem luật →</span>
            </div>
          </button>
        `;
      })
      .join("");

    view.innerHTML = `
      <div class="grid-4">
        <div class="kpi-card">
          <div class="kpi-label">Users duy nhất</div>
          <div class="kpi-value mono">${fmtNum(k.unique_users)}</div>
          <div class="kpi-sub">Tổng ${fmtNum(k.user_split_rows)} dòng user-split (Train: ${fmtNum(k.train_users)})</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Tổng Sản phẩm</div>
          <div class="kpi-value mono">${fmtNum(k.products)}</div>
          <div class="kpi-sub">Danh mục trích xuất từ REES46 Oct-2019</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Phiên (&gt;30p, Train)</div>
          <div class="kpi-value mono">${fmtNum(k.train_sessions)}</div>
          <div class="kpi-sub">Tổng 3 split: ${fmtNum(k.sessions_total)} dòng</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Cặp tương tác (3 split)</div>
          <div class="kpi-value mono">${fmtNum(k.interactions_total)}</div>
          <div class="kpi-sub">Test users: ${fmtNum(k.test_users)}</div>
        </div>
      </div>

      <div class="grid-2 section-gap">
        <div class="card">
          <div class="card-header">
            <div class="card-title">🔻 Phễu chuyển đổi (View → Cart → Purchase)</div>
            <div class="seg-group" id="ov-funnel-toggle">
              <button type="button" class="seg-btn ${state.funnelSource === "eda_80k" ? "active" : ""}" data-src="eda_80k">Mẫu EDA 80k</button>
              <button type="button" class="seg-btn ${state.funnelSource === "train_products" ? "active" : ""}" data-src="train_products">Tập Train</button>
            </div>
          </div>
          <div class="chart-box" id="ov-funnel-chart"></div>
        </div>

        <div class="card">
          <div class="card-header">
            <div class="card-title">🏷️ Top 8 Ngành hàng</div>
            <span class="card-sub">Đã loại <strong class="mono">${fmtNum(d.unknown_events_excluded)}</strong> lượt <span class="mono">unknown</span></span>
          </div>
          <div class="chart-box" id="ov-cat-chart"></div>
        </div>
      </div>

      <div class="grid-2 section-gap">
        <div class="card">
          <div class="card-header">
            <div class="card-title">🕒 Phân bố theo giờ (UTC)</div>
            <span class="card-sub">${esc(d.time_distribution.metric_label)}</span>
          </div>
          <div class="chart-box" id="ov-hour-chart"></div>
        </div>
        <div class="card">
          <div class="card-header">
            <div class="card-title">📅 Phân bố theo ngày trong tuần</div>
            <span class="card-sub">${esc(d.time_distribution.metric_label)}</span>
          </div>
          <div class="chart-box" id="ov-wd-chart"></div>
        </div>
      </div>

      <div class="card section-gap">
        <div class="card-header">
          <div class="card-title">⚡ Hiệu quả tái định nghĩa Session (&gt; 30 phút, tập Train)</div>
          <span class="card-sub">So sánh trực tiếp với <span class="mono">user_session</span> gốc của bộ dữ liệu</span>
        </div>
        ${sessionHtml}
      </div>

      <div class="section-gap">
        <div class="card-header" style="padding:0 2px">
          <div class="card-title">👥 Chân dung Cụm Khách hàng (Step 4 — Nhấn thẻ cụm để nhảy sang Luật cụm)</div>
          <span class="badge badge-slate">Cụm -1 (Zero-History ở Test): ${fmtNum(d.zero_history_test_users)} users</span>
        </div>
        <div class="cluster-grid">${personaHtml}</div>
      </div>
    `;

    // Render SVG Charts
    C.renderFunnel(document.getElementById("ov-funnel-chart"), d.funnels[state.funnelSource] || []);
    C.renderHorizontalBars(
      document.getElementById("ov-cat-chart"),
      d.top_categories.map((c) => ({
        label: c.category_code,
        value: c.total_events,
        tooltipHtml: `<strong>${esc(c.category_code)}</strong><br/>Tổng tương tác: <strong class="mono">${fmtNum(c.total_events)}</strong>`,
      }))
    );

    const maxHour = Math.max(...d.time_distribution.by_hour.map((h) => h.events), 0);
    C.renderVerticalBars(
      document.getElementById("ov-hour-chart"),
      d.time_distribution.by_hour.map((h) => ({
        label: `${h.hour}h`,
        value: h.events,
        highlight: h.events >= maxHour * 0.94,
        tooltipHtml: `<strong>${h.hour}:00 UTC</strong><br/>${esc(d.time_distribution.metric_label)}: <strong class="mono">${fmtNum(h.events)}</strong>`,
      })),
      { color: "var(--blue)", peakColor: "var(--amber)" }
    );

    const maxWd = Math.max(...d.time_distribution.by_weekday.map((w) => w.events), 0);
    C.renderVerticalBars(
      document.getElementById("ov-wd-chart"),
      d.time_distribution.by_weekday.map((w) => ({
        label: w.day_name,
        value: w.events,
        highlight: w.events === maxWd,
        tooltipHtml: `<strong>${esc(w.day_name)}</strong><br/>${esc(d.time_distribution.metric_label)}: <strong class="mono">${fmtNum(w.events)}</strong>`,
      })),
      { color: "var(--teal)", peakColor: "var(--blue)", maxBarW: 54 }
    );

    if (sc) {
      const o = sc.original_user_session;
      const n = sc.tv1_sessionization;
      C.renderVerticalBars(
        document.getElementById("ov-sc-count"),
        [
          { label: "Original user_session", value: o.session_count, color: "var(--slate)" },
          { label: "Session > 30 phút (TV1)", value: n.session_count, color: "var(--blue)" },
        ],
        { height: 195, maxBarW: 96, showValues: true }
      );
      C.renderGroupedBars(
        document.getElementById("ov-sc-dur"),
        ["Median (P50)", "P75", "Mean"],
        [
          { name: "Original user_session", color: "var(--slate)", values: [o.duration_seconds.median, o.duration_seconds.p75, Number(o.duration_seconds.mean.toFixed(1))] },
          { name: "Session > 30 phút", color: "var(--teal)", values: [n.duration_seconds.median, n.duration_seconds.p75, Number(n.duration_seconds.mean.toFixed(1))], emphasize: true },
        ],
        { height: 205, width: 520, formatTick: (v) => `${C.formatCompact(v)}s` }
      );
    }

    view.querySelectorAll("#ov-funnel-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.funnelSource = btn.dataset.src;
        view.querySelectorAll("#ov-funnel-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        C.renderFunnel(document.getElementById("ov-funnel-chart"), d.funnels[state.funnelSource] || []);
      });
    });

    view.querySelectorAll("[data-jump-cluster]").forEach((card) => {
      card.addEventListener("click", () => {
        state.rulesState.clusterId = Number(card.dataset.jumpCluster);
        state.rulesData = null;
        switchTab("rules");
      });
    });
  }

  /* ============================================================================
     TAB 3 — RULES & SEQUENTIAL PATTERNS
     ============================================================================ */
  async function ensureRulesLoaded() {
    if (!state.rulesData) {
      await loadRules();
    } else {
      renderRulesView();
    }
  }

  async function loadRules() {
    const rs = state.rulesState;
    const url = `/api/rules?cluster_id=${rs.clusterId}&level=${rs.level}&min_lift=${rs.minLift}&limit=50`;
    try {
      state.rulesData = await apiGet(url);
      renderRulesView();
    } catch (err) {
      document.getElementById("view-rules").innerHTML = `<div class="inline-error">Không tải được luật cụm: ${esc(err.message)}</div>`;
    }
  }

  function renderRulesTableBody() {
    const d = state.rulesData;
    const rs = state.rulesState;
    const q = rs.search.trim().toLowerCase();
    const wrap = document.getElementById("rules-table-body-wrap");
    if (!wrap || !d) return;

    if (rs.subTab === "rules") {
      const rows = d.rules.filter(
        (r) =>
          !q ||
          r.antecedents_desc.toLowerCase().includes(q) ||
          r.consequents_desc.toLowerCase().includes(q) ||
          r.rule_id.toLowerCase().includes(q)
      );
      if (!rows.length) {
        wrap.innerHTML = `<div class="empty-box">Không có luật FP-Growth khớp từ khóa/bộ lọc.</div>`;
        return;
      }
      wrap.innerHTML = `
        <div class="table-wrap" style="max-height:360px">
          <table class="data-table">
            <thead><tr><th>Rule ID</th><th>Level</th><th>Vế trái (giải nghĩa)</th><th>Vế phải (giải nghĩa)</th><th>Support</th><th>Conf</th><th>Lift</th></tr></thead>
            <tbody>
              ${rows
                .map(
                  (r) => `
                <tr data-table-rule-id="${esc(r.rule_id)}" class="${rs.highlightRuleId === r.rule_id ? "row-highlight" : ""}">
                  <td class="mono">${esc(r.rule_id)}</td>
                  <td><span class="badge ${r.rule_level === "category" ? "badge-amber" : "badge-blue"}">${esc(r.rule_level)}</span></td>
                  <td>${esc(r.antecedents_desc)}</td>
                  <td>${esc(r.consequents_desc)}</td>
                  <td class="mono">${Number(r.support).toFixed(5)}</td>
                  <td class="mono">${Number(r.confidence).toFixed(3)}</td>
                  <td class="mono" style="font-weight:800;color:var(--blue-ink)">${Number(r.lift).toFixed(2)}×</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      `;
    } else {
      const rows = d.seq_patterns.filter(
        (s) =>
          !q ||
          s.source_label.toLowerCase().includes(q) ||
          s.target_label.toLowerCase().includes(q) ||
          String(s.source_item).includes(q) ||
          String(s.target_item).includes(q)
      );
      if (!rows.length) {
        wrap.innerHTML = `<div class="empty-box">Không có chuỗi chuyển tiếp khớp từ khóa.</div>`;
        return;
      }
      wrap.innerHTML = `
        <div class="table-wrap" style="max-height:360px">
          <table class="data-table">
            <thead><tr><th>Nguồn (A)</th><th>Ngành A</th><th>Đích (B)</th><th>Ngành B</th><th>Xác suất</th><th>Số lượt</th></tr></thead>
            <tbody>
              ${rows
                .map(
                  (s) => `
                <tr>
                  <td><strong>${esc(s.source_label)}</strong> <span class="mono" style="color:var(--muted)">#${s.source_item}</span></td>
                  <td class="mono" style="font-size:0.72rem;color:var(--muted)">${esc(s.source_cat)}</td>
                  <td><strong>${esc(s.target_label)}</strong> <span class="mono" style="color:var(--muted)">#${s.target_item}</span></td>
                  <td class="mono" style="font-size:0.72rem;color:var(--muted)">${esc(s.target_cat)}</td>
                  <td class="mono" style="font-weight:800;color:var(--violet-ink)">${(Number(s.transition_prob) * 100).toFixed(1)}%</td>
                  <td class="mono">${fmtNum(s.count)}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      `;
    }
  }

  function renderRulesView() {
    const view = document.getElementById("view-rules");
    const d = state.rulesData;
    const rs = state.rulesState;
    if (!d) return;

    const maxLift = Math.max(2, Number(d.max_lift) || 10);
    const chips = d.cluster_counts
      .map(
        (c) =>
          `<button type="button" class="case-chip ${c.cluster_id === rs.clusterId ? "active" : ""}" data-rules-cid="${c.cluster_id}">` +
          `<span>Cụm ${c.cluster_id}: ${esc(c.label_vi)}</span>` +
          `<span class="chip-tag">${fmtNum(c.rules_count)}</span>` +
          `</button>`
      )
      .join("");

    view.innerHTML = `
      <div class="case-strip">${chips}</div>

      <div class="query-toolbar">
        <label class="toolbar-field">Cấp độ luật
          <select id="rl-level">
            <option value="all" ${rs.level === "all" ? "selected" : ""}>Tất cả</option>
            <option value="item" ${rs.level === "item" ? "selected" : ""}>item (sản phẩm)</option>
            <option value="category" ${rs.level === "category" ? "selected" : ""}>category (ngành)</option>
          </select>
        </label>
        <label class="range-wrap">
          <span>Lift tối thiểu:</span>
          <input type="range" id="rl-min-lift" min="1.0" max="${Math.min(20, maxLift).toFixed(1)}" step="0.1" value="${Math.min(rs.minLift, maxLift).toFixed(1)}" />
          <span class="mono" id="rl-lift-val" style="min-width:36px;color:var(--blue-ink)">${Number(rs.minLift).toFixed(1)}×</span>
        </label>
        <div style="margin-left:auto;display:flex;gap:8px;align-items:center">
          <span class="badge badge-blue">${fmtNum(d.total_matching_rules)} luật khớp</span>
          <span class="badge badge-violet">${fmtNum(d.total_seq_in_cluster)} chuỗi A→B</span>
        </div>
      </div>

      <div class="grid-2 section-gap">
        <div class="card">
          <div class="card-header">
            <div class="card-title">🫧 Support × Confidence (kích thước = Lift)</div>
            <span class="card-sub">Nhấn bong bóng để tô sáng luật</span>
          </div>
          <div class="chart-box" id="rl-bubble-chart" style="flex-direction:column"></div>
        </div>
        <div class="card">
          <div class="card-header">
            <div class="card-title">↪️ Sơ đồ luồng Top 10 chuỗi A → B</div>
            <span class="card-sub">Đã loại self-loop (A → A)</span>
          </div>
          <div id="rl-flow-box"></div>
        </div>
      </div>

      <div class="card section-gap">
        <div class="card-header">
          <div class="seg-group" id="rl-subtab">
            <button type="button" class="seg-btn ${rs.subTab === "rules" ? "active" : ""}" data-sub="rules">Luật FP-Growth (Top ${d.rules.length})</button>
            <button type="button" class="seg-btn ${rs.subTab === "seq" ? "active" : ""}" data-sub="seq">Chuỗi chuyển tiếp A→B (Top ${d.seq_patterns.length})</button>
          </div>
          <input type="text" id="rl-search" value="${esc(rs.search)}" placeholder="Tìm brand, ngành hoặc mã ID..." style="width:240px" />
        </div>
        <div id="rules-table-body-wrap"></div>
      </div>
    `;

    C.renderBubbleScatter(document.getElementById("rl-bubble-chart"), d.bubble_rules, {
      onClick: (pt) => {
        state.rulesState.subTab = "rules";
        state.rulesState.highlightRuleId = pt.rule_id;
        view.querySelectorAll("#rl-subtab .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.sub === "rules"));
        renderRulesTableBody();
        const row = view.querySelector(`[data-table-rule-id="${CSS.escape(pt.rule_id)}"]`);
        if (row) row.scrollIntoView({ behavior: "smooth", block: "center" });
      },
    });
    C.renderSeqFlow(document.getElementById("rl-flow-box"), d.seq_patterns);
    renderRulesTableBody();

    view.querySelectorAll("[data-rules-cid]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.rulesState.clusterId = Number(btn.dataset.rulesCid);
        state.rulesState.highlightRuleId = null;
        loadRules();
      });
    });

    view.querySelector("#rl-level")?.addEventListener("change", (e) => {
      state.rulesState.level = e.target.value;
      loadRules();
    });

    let liftTimer = null;
    view.querySelector("#rl-min-lift")?.addEventListener("input", (e) => {
      const val = Number(e.target.value);
      state.rulesState.minLift = val;
      const lbl = view.querySelector("#rl-lift-val");
      if (lbl) lbl.textContent = val.toFixed(1) + "×";
      clearTimeout(liftTimer);
      liftTimer = setTimeout(loadRules, 180);
    });

    view.querySelectorAll("#rl-subtab .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.rulesState.subTab = btn.dataset.sub;
        view.querySelectorAll("#rl-subtab .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderRulesTableBody();
      });
    });

    view.querySelector("#rl-search")?.addEventListener("input", (e) => {
      state.rulesState.search = e.target.value;
      renderRulesTableBody();
    });
  }

  /* ============================================================================
     TAB 4 — MODEL BENCHMARK & ERROR ANALYSIS
     ============================================================================ */
  async function ensureBenchmarkLoaded() {
    if (!state.benchData) {
      await loadBenchmark();
    } else {
      renderBenchmarkView();
    }
  }

  async function loadBenchmark() {
    const bs = state.benchState;
    try {
      state.benchData = await apiGet(`/api/benchmark?user_group=${encodeURIComponent(bs.userGroup)}&k=${bs.k}`);
      renderBenchmarkView();
    } catch (err) {
      document.getElementById("view-benchmark").innerHTML = `<div class="inline-error">Không tải được Benchmark: ${esc(err.message)}</div>`;
    }
  }

  function renderBenchmarkView() {
    const view = document.getElementById("view-benchmark");
    const d = state.benchData;
    const bs = state.benchState;
    if (!d) return;

    const groupPills = d.user_groups
      .map((g) => `<button type="button" class="seg-btn ${g === bs.userGroup ? "active" : ""}" data-bg-group="${esc(g)}">${esc(g)}</button>`)
      .join("");
    const kPills = d.k_choices
      .map((k) => `<button type="button" class="seg-btn ${k === bs.k ? "active" : ""}" data-bg-k="${k}">K=${k}</button>`)
      .join("");

    // 3 Dynamic Leader KPI Cards (honest tie & signed lightgbm vs popularity delta)
    const calloutMetrics = [`NDCG@${d.k}`, `HitRate@${d.k}`, `Recall@${d.k}`].filter((m) => d.leaders[m]);
    const calloutsHtml = calloutMetrics
      .map((m) => {
        const ldr = d.leaders[m];
        const cmp = d.lgbm_vs_pop[m];
        const leaderText = ldr.is_tie ? `Hòa (${ldr.leader_models.join(" / ")})` : ldr.leader_models[0];
        let deltaBadge = "";
        if (cmp) {
          const pct = Number(cmp.delta_pct);
          const sign = pct > 0 ? "+" : "";
          const cls = pct > 0.001 ? "badge-emerald" : pct < -0.001 ? "badge-amber" : "badge-slate";
          deltaBadge = `<span class="badge ${cls}">LGBM vs Pop: ${sign}${pct.toFixed(2)}%</span>`;
        }
        return `
          <div class="kpi-card">
            <div class="kpi-label">${esc(m)} · Dẫn đầu</div>
            <div class="kpi-value mono">${Number(ldr.leader_score).toFixed(4)}</div>
            <div class="kpi-sub"><strong>${esc(leaderText)}</strong> ${deltaBadge}</div>
          </div>
        `;
      })
      .join("");

    // Highlight max value per column in benchmark matrix
    const tableHead = `<tr><th>Mô hình</th>${d.metrics.map((m) => `<th>${esc(m)}</th>`).join("")}</tr>`;
    const tableBody = d.matrix
      .map((row) => {
        const cells = d.metrics
          .map((m) => {
            const val = row[m];
            const isBest = d.leaders[m] && d.leaders[m].leader_models.includes(row.model_name);
            return `<td class="mono ${isBest ? "cell-best" : ""}">${val !== undefined ? Number(val).toFixed(6) : "—"}</td>`;
          })
          .join("");
        return `<tr><td><strong>${esc(row.model_name)}</strong>${row.model_name === "lightgbm" ? ' <span class="badge badge-blue">Proposed</span>' : ""}</td>${cells}</tr>`;
      })
      .join("");

    const errRowsHtml = d.error_summary
      .map(
        (r) => `
      <tr>
        <td><strong>${esc(r.model_name)}</strong></td>
        <td>${esc(r.activity_bucket)}</td>
        <td class="mono">${fmtNum(r.num_users)}</td>
        <td class="mono">${Number(r["Precision@10"] ?? 0).toFixed(4)}</td>
        <td class="mono">${Number(r["Recall@10"] ?? 0).toFixed(4)}</td>
        <td class="mono">${Number(r["NDCG@10"] ?? 0).toFixed(4)}</td>
        <td class="mono" style="font-weight:700">${Number(r["HitRate@10"] ?? 0).toFixed(4)}</td>
        <td class="mono">${Number(r.avg_cat_overlap ?? 0).toFixed(4)}</td>
      </tr>`
      )
      .join("");

    const showcaseHtml = d.showcase_cases
      .map(
        (sc) => `
      <tr class="clickable" data-open-uid="${sc.user_id}" data-open-model="${esc(sc.model_name)}">
        <td class="mono" style="color:var(--blue-ink);font-weight:700">${sc.user_id}</td>
        <td><span class="badge badge-blue">${esc(sc.model_name)}</span></td>
        <td>${esc(sc.activity_bucket)}</td>
        <td class="mono">${sc.obs_events}</td>
        <td class="mono" style="font-weight:700">${sc.hits_at_k}/${sc.gt_items_count}</td>
        <td class="mono">${Number(sc.ndcg_at_k).toFixed(3)}</td>
        <td><span class="badge ${String(sc.case_type).includes("hit") ? "badge-emerald" : "badge-amber"}">${esc(sc.case_type)}</span></td>
      </tr>`
      )
      .join("");

    view.innerHTML = `
      <div class="card-header" style="padding:0 2px">
        <div class="seg-group" id="bm-group-pills">${groupPills}</div>
        <div class="seg-group" id="bm-k-pills">${kPills}</div>
      </div>

      <div class="grid-3 section-gap">${calloutsHtml}</div>

      <div class="card section-gap">
        <div class="card-header">
          <div class="card-title">📊 So sánh 5 mô hình tại K=${d.k} (nhóm: ${esc(d.user_group)})</div>
          <span class="card-sub">Cột <strong style="color:var(--blue-ink)">lightgbm</strong> được nhấn đậm</span>
        </div>
        <div class="chart-box" id="bm-main-chart" style="flex-direction:column"></div>
        <div class="table-wrap section-gap">
          <table class="data-table"><thead>${tableHead}</thead><tbody>${tableBody}</tbody></table>
        </div>
      </div>

      <div class="card section-gap">
        <div class="card-header">
          <div class="card-title">🔬 Phân tích Lỗi &amp; Cold-Start theo Activity Bucket</div>
          <div class="seg-group" id="bm-err-metric">
            <button type="button" class="seg-btn ${bs.errorMetric === "HitRate@10" ? "active" : ""}" data-em="HitRate@10">HitRate@10</button>
            <button type="button" class="seg-btn ${bs.errorMetric === "NDCG@10" ? "active" : ""}" data-em="NDCG@10">NDCG@10</button>
            <button type="button" class="seg-btn ${bs.errorMetric === "avg_cat_overlap" ? "active" : ""}" data-em="avg_cat_overlap">Cat Overlap</button>
          </div>
        </div>
        <div class="chart-box" id="bm-err-chart" style="flex-direction:column"></div>
        <div class="table-wrap section-gap" style="max-height:280px">
          <table class="data-table">
            <thead><tr><th>Model</th><th>Bucket</th><th>Users</th><th>P@10</th><th>R@10</th><th>NDCG@10</th><th>HitRate@10</th><th>Cat Overlap</th></tr></thead>
            <tbody>${errRowsHtml}</tbody>
          </table>
        </div>
      </div>

      <details class="accordion section-gap">
        <summary>
          <span>🧪 Danh sách Showcase &amp; Error Cases từ Pipeline (${d.showcase_cases.length} dòng) — Nhấn 1 dòng để mở Backtesting</span>
          <span style="color:var(--muted);font-size:0.78rem">Mở rộng ▾</span>
        </summary>
        <div class="accordion-body">
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>User ID</th><th>Model</th><th>Activity Bucket</th><th>Obs Ev</th><th>HIT</th><th>NDCG@10</th><th>Loại</th></tr></thead>
              <tbody>${showcaseHtml}</tbody>
            </table>
          </div>
        </div>
      </details>
    `;

    // Main Benchmark Grouped Bar Chart
    const modelOrder = ["lightgbm", "hybrid", "als", "item_cf", "popularity"].filter((m) => d.models.includes(m));
    const mainSeries = modelOrder.map((m) => {
      const row = d.matrix.find((r) => r.model_name === m) || {};
      return {
        name: m,
        color: MODEL_COLORS[m] || "var(--blue)",
        emphasize: m === "lightgbm",
        values: d.metrics.map((met) => Number(row[met] ?? 0)),
      };
    });
    C.renderGroupedBars(document.getElementById("bm-main-chart"), d.metrics, mainSeries, {
      height: 280,
      tooltipBuilder: (metric, s, val) => {
        const cmp = d.lgbm_vs_pop[metric];
        const extra = s.name === "lightgbm" && cmp
          ? `<br/>vs popularity: <strong class="mono">${cmp.delta_pct > 0 ? "+" : ""}${cmp.delta_pct.toFixed(2)}%</strong>`
          : "";
        return `<strong>${esc(metric)}</strong><br/>${esc(s.name)}: <strong class="mono">${val.toFixed(6)}</strong>${extra}`;
      },
    });

    // Error Bucket Chart
    const buckets = [...new Set(d.error_summary.map((r) => r.activity_bucket))];
    const errModels = ["lightgbm", "hybrid", "als", "item_cf", "popularity"].filter((m) =>
      d.error_summary.some((r) => r.model_name === m)
    );
    const errSeries = errModels.map((m) => ({
      name: m,
      color: MODEL_COLORS[m] || "var(--blue)",
      emphasize: m === "lightgbm",
      values: buckets.map((b) => {
        const found = d.error_summary.find((r) => r.model_name === m && r.activity_bucket === b);
        return found ? Number(found[bs.errorMetric] ?? 0) : 0;
      }),
    }));
    C.renderGroupedBars(document.getElementById("bm-err-chart"), buckets, errSeries, {
      height: 265,
      tooltipBuilder: (bucket, s, val) => `<strong>${esc(bucket)}</strong><br/>${esc(s.name)} (${esc(bs.errorMetric)}): <strong class="mono">${val.toFixed(4)}</strong>`,
    });

    view.querySelectorAll("[data-bg-group]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.benchState.userGroup = btn.dataset.bgGroup;
        loadBenchmark();
      });
    });
    view.querySelectorAll("[data-bg-k]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.benchState.k = Number(btn.dataset.bgK);
        loadBenchmark();
      });
    });
    view.querySelectorAll("#bm-err-metric .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.benchState.errorMetric = btn.dataset.em;
        renderBenchmarkView();
      });
    });
    view.querySelectorAll("[data-open-uid]").forEach((tr) => {
      tr.addEventListener("click", async () => {
        const uid = Number(tr.dataset.openUid);
        const mod = tr.dataset.openModel;
        state.btState.userId = uid;
        state.btState.model = mod;
        state.btState.compareModel = defaultCompareFor(mod);
        switchTab("backtest");
        await loadBacktestUser(uid, mod, { clearError: true });
      });
    });
  }

  /* -------------------- Bootstrap -------------------- */
  function init() {
    initTheme();
    initTopbar();
    initKeyboard();
    loadHealth();
    ensureBacktestLoaded();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
