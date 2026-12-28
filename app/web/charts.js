/* ============================================================================
   ZERO-CDN INTERACTIVE SVG CHARTS — eCom RecSys Demo Dashboard
   Uses CSS custom properties so Light ↔ Dark theme switches cleanly.
   ============================================================================ */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) node.setAttribute(k, String(v));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatCompact(n) {
    const num = Number(n) || 0;
    const abs = Math.abs(num);
    if (abs >= 1e6) return (num / 1e6).toFixed(2).replace(/\.00$/, "") + "M";
    if (abs >= 1e3) return (num / 1e3).toFixed(abs >= 1e4 ? 0 : 1).replace(/\.0$/, "") + "k";
    if (abs >= 1 || abs === 0) return Number.isInteger(num) ? String(num) : num.toFixed(1);
    return num.toFixed(3);
  }

  function showTooltip(evt, htmlContent) {
    const tip = document.getElementById("chart-tooltip");
    if (!tip) return;
    tip.innerHTML = htmlContent;
    tip.classList.remove("hidden");
    const pad = 12;
    const tw = tip.offsetWidth || 200;
    const th = tip.offsetHeight || 60;
    let left = evt.clientX + 14;
    let top = evt.clientY + 14;
    if (left + tw > window.innerWidth - pad) left = evt.clientX - tw - 14;
    if (top + th > window.innerHeight - pad) top = evt.clientY - th - 14;
    left = Math.max(pad, left);
    top = Math.max(pad, top);
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }

  function hideTooltip() {
    const tip = document.getElementById("chart-tooltip");
    if (tip) tip.classList.add("hidden");
  }

  function attachTooltip(node, htmlBuilder) {
    node.addEventListener("mouseenter", (e) => showTooltip(e, htmlBuilder()));
    node.addEventListener("mousemove", (e) => showTooltip(e, htmlBuilder()));
    node.addEventListener("mouseleave", hideTooltip);
  }

  function setEmpty(container, msg) {
    container.innerHTML = `<div class="empty-box" style="width:100%">${escapeHtml(msg || "Chưa có dữ liệu biểu đồ.")}</div>`;
  }

  function niceMax(val) {
    if (val <= 0) return 1;
    const exp = Math.floor(Math.log10(val));
    const frac = val / Math.pow(10, exp);
    let nice = 10;
    if (frac <= 1) nice = 1;
    else if (frac <= 2) nice = 2;
    else if (frac <= 2.5) nice = 2.5;
    else if (frac <= 5) nice = 5;
    return nice * Math.pow(10, exp);
  }

  /**
   * Stepped horizontal trapezoid conversion funnel with conversion / drop-off %.
   * stages: [{ stage, count, unique_users? }]
   */
  function renderFunnel(container, stages) {
    if (!container) return;
    if (!Array.isArray(stages) || stages.length === 0) {
      setEmpty(container, "Không có dữ liệu phễu chuyển đổi.");
      return;
    }
    container.innerHTML = "";
    const W = 540;
    const H = 228;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Phễu chuyển đổi" }, container);

    const colors = ["var(--blue)", "var(--amber)", "var(--emerald)"];
    const topMax = Math.max(...stages.map((s) => Number(s.count) || 0), 1);
    const colGap = 46;
    const padX = 16;
    const usableW = W - padX * 2 - colGap * (stages.length - 1);
    const colW = usableW / stages.length;
    const centerY = 108;
    const maxBarH = 112;
    const minBarH = 34;

    // Sqrt scale so Cart/Purchase remain readable next to 1M+ View while still truthful with labels
    const heights = stages.map((s) => {
      const ratio = Math.sqrt(Math.max(0, Number(s.count) || 0) / topMax);
      return Math.max(minBarH, ratio * maxBarH);
    });

    stages.forEach((s, i) => {
      const x = padX + i * (colW + colGap);
      const h1 = heights[i];
      const h2 = i < heights.length - 1 ? heights[i] : heights[i] * 0.92;
      const yTop1 = centerY - h1 / 2;
      const yBot1 = centerY + h1 / 2;
      const yTop2 = centerY - h2 / 2;
      const yBot2 = centerY + h2 / 2;

      const poly = el(
        "polygon",
        {
          points: `${x},${yTop1} ${x + colW},${yTop2} ${x + colW},${yBot2} ${x},${yBot1}`,
          fill: colors[i % colors.length],
          rx: 6,
          opacity: "0.92",
          style: "cursor:pointer;transition:opacity 120ms ease",
        },
        svg
      );
      poly.addEventListener("mouseenter", () => poly.setAttribute("opacity", "1"));
      poly.addEventListener("mouseleave", () => poly.setAttribute("opacity", "0.92"));

      const pctOfView = topMax > 0 ? ((Number(s.count) / topMax) * 100).toFixed(2) : "0.00";
      attachTooltip(poly, () => {
        const usersLine = s.unique_users ? `<br/>Users duy nhất: <strong class="mono">${Number(s.unique_users).toLocaleString()}</strong>` : "";
        return `<strong>${escapeHtml(s.stage)}</strong><br/>Số lượt: <strong class="mono">${Number(s.count).toLocaleString()}</strong><br/>So với giai đoạn đầu: <strong class="mono">${pctOfView}%</strong>${usersLine}`;
      });

      // Stage label above
      const lbl = el("text", {
        x: x + colW / 2,
        y: 28,
        "text-anchor": "middle",
        fill: "var(--text)",
        "font-size": "13",
        "font-weight": "700",
      }, svg);
      lbl.textContent = s.stage;

      // Count inside or right below
      const cntTxt = el("text", {
        x: x + colW / 2,
        y: centerY + 5,
        "text-anchor": "middle",
        fill: "#ffffff",
        "font-size": "14",
        "font-weight": "800",
        "font-family": "var(--font-mono)",
        style: "pointer-events:none",
      }, svg);
      cntTxt.textContent = formatCompact(s.count);

      // Exact number below
      const rawTxt = el("text", {
        x: x + colW / 2,
        y: 192,
        "text-anchor": "middle",
        fill: "var(--muted)",
        "font-size": "11",
        "font-family": "var(--font-mono)",
      }, svg);
      rawTxt.textContent = Number(s.count).toLocaleString();

      // Percentage pill text below
      const pctTxt = el("text", {
        x: x + colW / 2,
        y: 210,
        "text-anchor": "middle",
        fill: colors[i % colors.length],
        "font-size": "11",
        "font-weight": "700",
        "font-family": "var(--font-mono)",
      }, svg);
      pctTxt.textContent = i === 0 ? "100%" : `${pctOfView}% của ${stages[0].stage}`;

      // Connector trapezoid + conversion % between stages
      if (i < stages.length - 1) {
        const nx = x + colW + colGap;
        const nh = heights[i + 1];
        el(
          "polygon",
          {
            points: `${x + colW},${yTop2} ${nx},${centerY - nh / 2} ${nx},${centerY + nh / 2} ${x + colW},${yBot2}`,
            fill: "var(--border)",
            opacity: "0.45",
          },
          svg
        );
        const prev = Number(s.count) || 0;
        const next = Number(stages[i + 1].count) || 0;
        const conv = prev > 0 ? (next / prev) * 100 : 0;
        const midX = x + colW + colGap / 2;
        const convLbl = el("text", {
          x: midX,
          y: centerY - 2,
          "text-anchor": "middle",
          fill: "var(--text)",
          "font-size": "10",
          "font-weight": "800",
          "font-family": "var(--font-mono)",
        }, svg);
        convLbl.textContent = `${conv >= 10 ? conv.toFixed(1) : conv.toFixed(2)}%`;
        const arrowLbl = el("text", {
          x: midX,
          y: centerY + 12,
          "text-anchor": "middle",
          fill: "var(--muted)",
          "font-size": "11",
        }, svg);
        arrowLbl.textContent = "→";
      }
    });
  }

  /**
   * Horizontal bar chart for Top categories.
   * items: [{ label, value, color?, tooltipHtml? }]
   */
  function renderHorizontalBars(container, items, options) {
    if (!container) return;
    if (!Array.isArray(items) || items.length === 0) {
      setEmpty(container, "Không có dữ liệu.");
      return;
    }
    container.innerHTML = "";
    const opts = options || {};
    const W = 560;
    const rowH = 29;
    const padTop = 10;
    const padBot = 14;
    const labelW = opts.labelW || 215;
    const rightPad = 56;
    const H = padTop + padBot + items.length * rowH;
    const plotW = W - labelW - rightPad;
    const maxVal = Math.max(...items.map((d) => Number(d.value) || 0), 1);

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, container);

    items.forEach((d, idx) => {
      const y = padTop + idx * rowH;
      const val = Number(d.value) || 0;
      const bw = Math.max(3, (val / maxVal) * plotW);

      const lbl = el("text", {
        x: labelW - 10,
        y: y + 15,
        "text-anchor": "end",
        fill: "var(--text-2)",
        "font-size": "11.5",
        "font-weight": "600",
      }, svg);
      lbl.textContent = d.label.length > 30 ? d.label.slice(0, 29) + "…" : d.label;

      el("rect", {
        x: labelW,
        y: y + 4,
        width: plotW,
        height: 15,
        rx: 4,
        fill: "var(--surface-3)",
      }, svg);

      const bar = el("rect", {
        x: labelW,
        y: y + 4,
        width: bw,
        height: 15,
        rx: 4,
        fill: d.color || (idx === 0 ? "var(--blue)" : "var(--sky)"),
        style: "cursor:pointer",
      }, svg);

      attachTooltip(bar, () => d.tooltipHtml || `<strong>${escapeHtml(d.label)}</strong><br/>Giá trị: <strong class="mono">${val.toLocaleString()}</strong>`);

      const valTxt = el("text", {
        x: labelW + plotW + 8,
        y: y + 15,
        fill: "var(--muted)",
        "font-size": "11",
        "font-family": "var(--font-mono)",
        "font-weight": "600",
      }, svg);
      valTxt.textContent = formatCompact(val);
    });
  }

  /**
   * Vertical bar chart (Hour 0-23, Weekday Mon-Sun, Session count comparison).
   */
  function renderVerticalBars(container, items, options) {
    if (!container) return;
    if (!Array.isArray(items) || items.length === 0) {
      setEmpty(container, "Không có dữ liệu.");
      return;
    }
    container.innerHTML = "";
    const opts = options || {};
    const W = opts.width || 540;
    const H = opts.height || 220;
    const padL = 48;
    const padR = 16;
    const padT = 18;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxVal = niceMax(Math.max(...items.map((d) => Number(d.value) || 0), 1));
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, container);

    // Y gridlines
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const y = padT + (plotH * i) / ticks;
      const v = maxVal * (1 - i / ticks);
      el("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "var(--border)", "stroke-dasharray": i === ticks ? "none" : "3,3" }, svg);
      const t = el("text", {
        x: padL - 8,
        y: y + 4,
        "text-anchor": "end",
        fill: "var(--muted)",
        "font-size": "10",
        "font-family": "var(--font-mono)",
      }, svg);
      t.textContent = formatCompact(v);
    }

    const gap = items.length > 12 ? 3 : 16;
    const slotW = plotW / items.length;
    const barW = Math.max(6, Math.min(opts.maxBarW || 72, slotW - gap));
    const defaultColor = opts.color || "var(--blue)";
    const peakColor = opts.peakColor || "var(--teal)";

    items.forEach((d, idx) => {
      const val = Number(d.value) || 0;
      const bh = Math.max(2, (val / maxVal) * plotH);
      const x = padL + idx * slotW + (slotW - barW) / 2;
      const y = padT + plotH - bh;
      const fill = d.color || (d.highlight ? peakColor : defaultColor);

      const bar = el("rect", {
        x,
        y,
        width: barW,
        height: bh,
        rx: items.length > 12 ? 2 : 5,
        fill,
        opacity: d.highlight ? "1" : "0.88",
        style: "cursor:pointer",
      }, svg);
      bar.addEventListener("mouseenter", () => bar.setAttribute("opacity", "1"));
      bar.addEventListener("mouseleave", () => bar.setAttribute("opacity", d.highlight ? "1" : "0.88"));
      attachTooltip(bar, () => d.tooltipHtml || `<strong>${escapeHtml(d.label)}</strong><br/>Giá trị: <strong class="mono">${val.toLocaleString()}</strong>`);

      if (opts.showValues) {
        const vt = el("text", {
          x: x + barW / 2,
          y: y - 5,
          "text-anchor": "middle",
          fill: "var(--text)",
          "font-size": "10.5",
          "font-weight": "700",
          "font-family": "var(--font-mono)",
        }, svg);
        vt.textContent = formatCompact(val);
      }

      if (items.length <= 12 || idx % 2 === 0 || idx === items.length - 1) {
        const lt = el("text", {
          x: x + barW / 2,
          y: H - 12,
          "text-anchor": "middle",
          fill: d.highlight ? "var(--text)" : "var(--muted)",
          "font-size": items.length > 12 ? "10" : "11",
          "font-weight": d.highlight ? "700" : "500",
        }, svg);
        lt.textContent = d.label;
      }
    });
  }

  /**
   * Grouped bar chart (Benchmark models, Activity buckets, Session durations).
   * categories: string[]
   * series: [{ name, color, values: number[], emphasize?: boolean }]
   */
  function renderGroupedBars(container, categories, series, options) {
    if (!container) return;
    if (!categories?.length || !series?.length) {
      setEmpty(container, "Không có dữ liệu so sánh.");
      return;
    }
    container.innerHTML = "";
    const opts = options || {};
    const W = opts.width || 880;
    const H = opts.height || 290;
    const padL = 54;
    const padR = 20;
    const padT = 18;
    const padB = opts.bottomPad || 44;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const allVals = series.flatMap((s) => s.values.map((v) => Number(v) || 0));
    const maxVal = niceMax(Math.max(...allVals, 0.001));
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, container);

    const fmtTick = opts.formatTick || ((v) => (maxVal <= 1 ? v.toFixed(2) : formatCompact(v)));
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const y = padT + (plotH * i) / ticks;
      const v = maxVal * (1 - i / ticks);
      el("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "var(--border)", "stroke-dasharray": i === ticks ? "none" : "3,3" }, svg);
      const t = el("text", {
        x: padL - 8,
        y: y + 4,
        "text-anchor": "end",
        fill: "var(--muted)",
        "font-size": "10.5",
        "font-family": "var(--font-mono)",
      }, svg);
      t.textContent = fmtTick(v);
    }

    const groupW = plotW / categories.length;
    const innerGap = 3;
    const groupPad = Math.max(12, groupW * 0.16);
    const barAreaW = Math.max(20, groupW - groupPad * 2);
    const barW = Math.max(6, (barAreaW - innerGap * (series.length - 1)) / series.length);

    categories.forEach((cat, ci) => {
      const gx = padL + ci * groupW + groupPad;
      series.forEach((s, si) => {
        const val = Number(s.values[ci]) || 0;
        const bh = Math.max(2, (val / maxVal) * plotH);
        const x = gx + si * (barW + innerGap);
        const y = padT + plotH - bh;
        const bar = el("rect", {
          x,
          y,
          width: barW,
          height: bh,
          rx: 3,
          fill: s.color,
          opacity: s.emphasize ? "1" : "0.78",
          stroke: s.emphasize ? "var(--text)" : "none",
          "stroke-width": s.emphasize ? "0.7" : "0",
          style: "cursor:pointer",
        }, svg);

        bar.addEventListener("mouseenter", () => bar.setAttribute("opacity", "1"));
        bar.addEventListener("mouseleave", () => bar.setAttribute("opacity", s.emphasize ? "1" : "0.78"));

        attachTooltip(bar, () => {
          if (opts.tooltipBuilder) return opts.tooltipBuilder(cat, s, val, ci);
          const vStr = maxVal <= 1 ? val.toFixed(4) : val.toLocaleString();
          return `<strong>${escapeHtml(cat)}</strong><br/>${escapeHtml(s.name)}: <strong class="mono">${vStr}</strong>`;
        });
      });

      const lt = el("text", {
        x: padL + ci * groupW + groupW / 2,
        y: H - (opts.labelOffset || 18),
        "text-anchor": "middle",
        fill: "var(--text-2)",
        "font-size": "11.5",
        "font-weight": "600",
      }, svg);
      lt.textContent = cat.length > 22 ? cat.slice(0, 21) + "…" : cat;
    });

    // Legend below SVG
    const legend = document.createElement("div");
    legend.className = "chart-legend";
    series.forEach((s) => {
      const item = document.createElement("span");
      item.className = "legend-item";
      item.innerHTML = `<span class="legend-swatch" style="background:${s.color}"></span><span${s.emphasize ? ' style="font-weight:800;color:var(--text)"' : ""}>${escapeHtml(s.name)}</span>`;
      legend.appendChild(item);
    });
    container.appendChild(legend);
  }

  /**
   * Bubble scatter: Support (x) × Confidence (y), radius = Lift, color = rule_level.
   */
  function renderBubbleScatter(container, points, options) {
    if (!container) return;
    if (!Array.isArray(points) || points.length === 0) {
      setEmpty(container, "Không có luật FP-Growth nào khớp bộ lọc.");
      return;
    }
    container.innerHTML = "";
    const opts = options || {};
    const W = 540;
    const H = 300;
    const padL = 52;
    const padR = 20;
    const padT = 18;
    const padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxX = Math.max(...points.map((p) => Number(p.support) || 0), 0.001) * 1.12;
    const maxY = Math.min(1, Math.max(...points.map((p) => Number(p.confidence) || 0), 0.1) * 1.1);
    const minLift = Math.min(...points.map((p) => Number(p.lift) || 1));
    const maxLift = Math.max(...points.map((p) => Number(p.lift) || 1), minLift + 0.1);

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, container);

    for (let i = 0; i <= 4; i++) {
      const y = padT + (plotH * i) / 4;
      const v = maxY * (1 - i / 4);
      el("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "var(--border)", "stroke-dasharray": i === 4 ? "none" : "3,3" }, svg);
      const yt = el("text", { x: padL - 7, y: y + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": "10", "font-family": "var(--font-mono)" }, svg);
      yt.textContent = v.toFixed(2);

      const x = padL + (plotW * i) / 4;
      const xv = (maxX * i) / 4;
      el("line", { x1: x, y1: padT, x2: x, y2: padT + plotH, stroke: "var(--border)", "stroke-dasharray": i === 0 ? "none" : "3,3" }, svg);
      const xt = el("text", { x, y: padT + plotH + 16, "text-anchor": "middle", fill: "var(--muted)", "font-size": "10", "font-family": "var(--font-mono)" }, svg);
      xt.textContent = xv.toFixed(4);
    }

    const xTitle = el("text", { x: padL + plotW / 2, y: H - 6, "text-anchor": "middle", fill: "var(--text-2)", "font-size": "11", "font-weight": "700" }, svg);
    xTitle.textContent = "Support";
    const yTitle = el("text", {
      x: 14,
      y: padT + plotH / 2,
      "text-anchor": "middle",
      fill: "var(--text-2)",
      "font-size": "11",
      "font-weight": "700",
      transform: `rotate(-90 14 ${padT + plotH / 2})`,
    }, svg);
    yTitle.textContent = "Confidence";

    points.forEach((p) => {
      const cx = padL + (Number(p.support) / maxX) * plotW;
      const cy = padT + plotH - (Number(p.confidence) / maxY) * plotH;
      const normLift = (Number(p.lift) - minLift) / (maxLift - minLift);
      const r = 4.5 + normLift * 9.5;
      const color = p.rule_level === "category" ? "var(--amber)" : "var(--blue)";
      const c = el("circle", {
        cx,
        cy,
        r,
        fill: color,
        "fill-opacity": "0.72",
        stroke: color,
        "stroke-width": "1.2",
        style: "cursor:pointer",
      }, svg);

      c.addEventListener("mouseenter", () => {
        c.setAttribute("fill-opacity", "1");
        c.setAttribute("stroke-width", "2.4");
      });
      c.addEventListener("mouseleave", () => {
        c.setAttribute("fill-opacity", "0.72");
        c.setAttribute("stroke-width", "1.2");
      });
      c.addEventListener("click", () => {
        if (opts.onClick) opts.onClick(p);
      });

      attachTooltip(c, () =>
        `<strong>${escapeHtml(p.rule_id)}</strong> <span class="badge ${p.rule_level === "category" ? "badge-amber" : "badge-blue"}">${escapeHtml(p.rule_level)}</span><br/>` +
        `${escapeHtml(p.antecedents_desc || p.antecedents)} → <strong>${escapeHtml(p.consequents_desc || p.consequents)}</strong><br/>` +
        `Support: <span class="mono">${Number(p.support).toFixed(5)}</span> · Conf: <span class="mono">${Number(p.confidence).toFixed(3)}</span> · Lift: <strong class="mono">${Number(p.lift).toFixed(2)}×</strong><br/>` +
        `<span style="color:var(--muted)">Nhấn để tô sáng dòng trong bảng</span>`
      );
    });

    const legend = document.createElement("div");
    legend.className = "chart-legend";
    legend.innerHTML =
      `<span class="legend-item"><span class="legend-swatch" style="background:var(--blue);border-radius:50%"></span>Cấp sản phẩm (item)</span>` +
      `<span class="legend-item"><span class="legend-swatch" style="background:var(--amber);border-radius:50%"></span>Cấp ngành (category)</span>` +
      `<span class="legend-item" style="color:var(--muted)">Kích thước bong bóng = Lift</span>`;
    container.appendChild(legend);
  }

  /**
   * Top A -> B sequential flow diagram rendered as crisp HTML cards with directional bars.
   */
  function renderSeqFlow(container, flows) {
    if (!container) return;
    if (!Array.isArray(flows) || flows.length === 0) {
      setEmpty(container, "Không có chuỗi chuyển tiếp A → B cho cụm này.");
      return;
    }
    const top = flows.slice(0, 10);
    const maxProb = Math.max(...top.map((f) => Number(f.transition_prob) || 0), 0.01);
    const wrap = document.createElement("div");
    wrap.className = "flow-list";

    top.forEach((f) => {
      const pct = (Number(f.transition_prob) * 100).toFixed(1);
      const fillW = Math.max(10, Math.round((Number(f.transition_prob) / maxProb) * 100));
      const row = document.createElement("div");
      row.className = "flow-row";
      row.innerHTML = `
        <div class="flow-node">
          <div class="flow-node-title" title="${escapeHtml(f.source_cat)}">${escapeHtml(f.source_label)}</div>
          <div class="flow-node-id">#${escapeHtml(f.source_item)}</div>
        </div>
        <div class="flow-edge">
          <span class="flow-prob">${pct}% · ${Number(f.count).toLocaleString()}</span>
          <div class="flow-arrow-line"><div class="flow-arrow-fill" style="width:${fillW}%"></div></div>
        </div>
        <div class="flow-node" style="text-align:right">
          <div class="flow-node-title" title="${escapeHtml(f.target_cat)}">${escapeHtml(f.target_label)}</div>
          <div class="flow-node-id">#${escapeHtml(f.target_item)}</div>
        </div>
      `;
      attachTooltip(row, () =>
        `<strong>${escapeHtml(f.source_label)}</strong> → <strong>${escapeHtml(f.target_label)}</strong><br/>` +
        `ID: <span class="mono">${f.source_item} → ${f.target_item}</span><br/>` +
        `Xác suất chuyển tiếp: <strong class="mono">${pct}%</strong> (${Number(f.count).toLocaleString()} lượt)`
      );
      wrap.appendChild(row);
    });

    container.innerHTML = "";
    container.appendChild(wrap);
  }

  window.DemoCharts = {
    escapeHtml,
    formatCompact,
    showTooltip,
    hideTooltip,
    renderFunnel,
    renderHorizontalBars,
    renderVerticalBars,
    renderGroupedBars,
    renderBubbleScatter,
    renderSeqFlow,
  };
})();
