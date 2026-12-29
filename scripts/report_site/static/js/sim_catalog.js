/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */
/* Interactive Simulation Catalog Filters, Delta-vs-Baseline Mode & Comparison Studio. */

(function() {
  var techInput = document.getElementById("tech-search");
  var techTbl = document.getElementById("tech-reports-table");
  if (techInput && techTbl) {
    techInput.addEventListener("input", function() {
      var q = techInput.value.toLowerCase().trim();
      techTbl.querySelectorAll("tbody tr").forEach(function(tr) {
        var txt = (tr.innerText || "").toLowerCase();
        tr.classList.toggle("hidden", q !== "" && txt.indexOf(q) === -1);
      });
    });
  }

  var simTbl = document.getElementById("sim-reports-table");
  if (!simTbl) return;
  var simSearch = document.getElementById("sim-search");
  var simCount = document.getElementById("sim-count");
  var simEmpty = document.getElementById("sim-empty-msg");
  var simReset = document.getElementById("sim-filter-reset");
  var domainBtns = Array.from(document.querySelectorAll("[data-sim-domain]"));
  var ctrlBtns = Array.from(document.querySelectorAll("[data-sim-ctrl]"));
  var triGroups = Array.from(document.querySelectorAll("[data-sim-tri]"));
  var deltaGrp = document.getElementById("sim-delta-grp");
  var openScatterBtn = document.getElementById("sim-open-scatter");

  var selectedDomains = {};
  var selectedCtrls = {};
  var triState = {};
  var deltaMode = "abs"; // "abs" | "default" | "default_f" | "stage1"

  domainBtns.forEach(function(b) {
    var k = b.getAttribute("data-sim-domain");
    if (k && b.classList.contains("active")) selectedDomains[k] = true;
  });
  ctrlBtns.forEach(function(b) {
    var k = b.getAttribute("data-sim-ctrl");
    if (k && b.classList.contains("active")) selectedCtrls[k] = true;
  });
  triGroups.forEach(function(g) {
    var gk = g.getAttribute("data-sim-tri");
    var act = g.querySelector(".tristate-btn.active");
    if (gk) triState[gk] = act ? (act.getAttribute("data-val") || "any") : "any";
  });

  function escHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function applySimFilter() {
    var q = simSearch ? simSearch.value.toLowerCase().trim() : "";
    var rows = Array.from(simTbl.querySelectorAll("tbody tr"));
    var shown = 0;
    rows.forEach(function(tr) {
      var rd = tr.getAttribute("data-domain") || "";
      var okDom = domainBtns.length === 0 || Boolean(selectedDomains[rd]);
      var rc = tr.getAttribute("data-ctrl") || "";
      var okCtrl = ctrlBtns.length === 0 || Boolean(selectedCtrls[rc]);
      var okTri = true;
      triGroups.forEach(function(g) {
        var gk = g.getAttribute("data-sim-tri");
        var want = gk ? (triState[gk] || "any") : "any";
        if (want !== "any") {
          var rv = tr.getAttribute("data-" + gk) || "";
          if (rv !== want) okTri = false;
        }
      });
      var txt = (tr.innerText || "").toLowerCase();
      var okQ = q === "" || txt.indexOf(q) !== -1;
      var vis = okDom && okCtrl && okTri && okQ;
      tr.classList.toggle("hidden", !vis);
      if (vis) shown++;
    });
    if (simCount) simCount.textContent = shown + " / " + rows.length + " simulations";
    if (simEmpty) simEmpty.classList.toggle("hidden", shown > 0);
    if (activeStudioTab === "scatter" && cmpDrawer && !cmpDrawer.classList.contains("hidden")) {
      renderScatter();
    }
  }

  domainBtns.forEach(function(b) {
    b.addEventListener("click", function() {
      var k = b.getAttribute("data-sim-domain");
      if (!k) return;
      selectedDomains[k] = !selectedDomains[k];
      b.classList.toggle("active", selectedDomains[k]);
      b.setAttribute("aria-pressed", selectedDomains[k] ? "true" : "false");
      applySimFilter();
    });
  });

  ctrlBtns.forEach(function(b) {
    b.addEventListener("click", function() {
      var k = b.getAttribute("data-sim-ctrl");
      if (!k) return;
      selectedCtrls[k] = !selectedCtrls[k];
      b.classList.toggle("active", selectedCtrls[k]);
      b.setAttribute("aria-pressed", selectedCtrls[k] ? "true" : "false");
      applySimFilter();
    });
  });

  triGroups.forEach(function(g) {
    var gk = g.getAttribute("data-sim-tri");
    var btns = Array.from(g.querySelectorAll(".tristate-btn"));
    btns.forEach(function(b) {
      b.addEventListener("click", function() {
        var v = b.getAttribute("data-val") || "any";
        if (gk) triState[gk] = v;
        btns.forEach(function(x) {
          var on = x === b;
          x.classList.toggle("active", on);
          x.setAttribute("aria-pressed", on ? "true" : "false");
        });
        applySimFilter();
      });
    });
  });

  if (simReset) {
    simReset.addEventListener("click", function() {
      domainBtns.forEach(function(b) {
        var k = b.getAttribute("data-sim-domain");
        if (k) selectedDomains[k] = true;
        b.classList.add("active");
        b.setAttribute("aria-pressed", "true");
      });
      ctrlBtns.forEach(function(b) {
        var k = b.getAttribute("data-sim-ctrl");
        if (k) selectedCtrls[k] = true;
        b.classList.add("active");
        b.setAttribute("aria-pressed", "true");
      });
      triGroups.forEach(function(g) {
        var gk = g.getAttribute("data-sim-tri");
        if (gk) triState[gk] = "any";
        g.querySelectorAll(".tristate-btn").forEach(function(b) {
          var isAny = (b.getAttribute("data-val") || "") === "any";
          b.classList.toggle("active", isAny);
          b.setAttribute("aria-pressed", isAny ? "true" : "false");
        });
      });
      if (simSearch) simSearch.value = "";
      applySimFilter();
    });
  }

  if (simSearch) simSearch.addEventListener("input", applySimFilter);

  /* --- Comparison Data & Baseline Identification --- */
  var cmpDataEl = document.getElementById("front-sim-compare-data");
  var cmpDrawer = document.getElementById("cmp-drawer");
  var cmpChart = document.getElementById("cmp-chart");
  var cmpScatterPanel = document.getElementById("cmp-scatter-panel");
  var cmpVisualPanel = document.getElementById("cmp-visual-panel");
  var cmpDiffPanel = document.getElementById("cmp-diff-panel");
  var cmpMetricSel = document.getElementById("cmp-metric-select");
  var cmpShareBtn = document.getElementById("cmp-share-btn");
  var studioTabBtns = Array.from(document.querySelectorAll("[data-cmp-tab]"));
  var studioPanels = Array.from(document.querySelectorAll("[data-cmp-panel]"));

  if (!cmpDataEl || !cmpDrawer || !cmpChart) return;
  var simMap = {};
  try { simMap = JSON.parse(cmpDataEl.textContent || "{}"); } catch (e) {}

  var allSlugs = Object.keys(simMap);
  var defaultSlug = allSlugs.find(function(s) { return simMap[s] && simMap[s].is_default; }) || "";
  var defaultFSlug = allSlugs.find(function(s) { return simMap[s] && simMap[s].is_default_f; }) || "";
  var stage1Slug = allSlugs.find(function(s) { return simMap[s] && simMap[s].is_stage1; }) || "";

  var activeStudioTab = "bars"; // "bars" | "scatter" | "visual" | "diff"
  var scatterX = "wfe_nm";
  var scatterY = "nir_sr_pct";
  var scatterScope = "visible"; // "visible" | "selected"
  var visSlugA = "";
  var visSlugB = "";
  var visFig = "";
  var visMode = "curtain"; // "curtain" | "side"
  var visWipePct = 50;
  var diffShowAll = false;

  /* --- Delta vs Baseline Mode in Main Table --- */
  var METRIC_SPEC = {
    stg1_wfe_nm: { unit: " nm", dec: 1, lowerBetter: true, ratio: false, bold: false },
    wfe_nm: { unit: " nm", dec: 1, lowerBetter: true, ratio: false, bold: false },
    vis_sr_pct: { unit: "%", dec: 1, lowerBetter: false, ratio: false, bold: false },
    nir_sr_pct: { unit: "%", dec: 1, lowerBetter: false, ratio: false, bold: true },
    coro_leak_pct: { unit: "%", dec: 2, lowerBetter: true, ratio: false, bold: false },
    planet_contrast_3_10ld: { unit: "", dec: 2, lowerBetter: true, ratio: true, bold: false },
    speckle_5sig_5ld: { unit: "", dec: 2, lowerBetter: true, ratio: true, bold: false },
    selfrm_stg1_gopt: { unit: "", dec: 3, lowerBetter: false, ratio: false, bold: false },
    selfrm_stg2_gopt: { unit: "", dec: 3, lowerBetter: false, ratio: false, bold: false }
  };

  function applyTableDeltaMode() {
    var refSlug = deltaMode === "default" ? defaultSlug : (deltaMode === "default_f" ? defaultFSlug : (deltaMode === "stage1" ? stage1Slug : ""));
    var refObj = refSlug ? (simMap[refSlug] || {}) : null;

    if (deltaGrp) {
      deltaGrp.querySelectorAll("[data-delta-mode]").forEach(function(b) {
        var m = b.getAttribute("data-delta-mode");
        var on = m === deltaMode;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
        if (m === "default" && !defaultSlug) b.disabled = true;
        if (m === "default_f" && !defaultFSlug) b.disabled = true;
        if (m === "stage1" && !stage1Slug) b.disabled = true;
      });
    }

    simTbl.querySelectorAll("tbody tr").forEach(function(tr) {
      var slug = tr.getAttribute("data-slug") || "";
      tr.querySelectorAll("td[data-metric]").forEach(function(td) {
        var mk = td.getAttribute("data-metric");
        var rawAttr = td.getAttribute("data-val");
        if (rawAttr === null || rawAttr === "") return;
        var val = parseFloat(rawAttr);
        var sp = METRIC_SPEC[mk];
        if (!isFinite(val) || !sp) return;

        var absTxt = sp.ratio ? val.toExponential(sp.dec) : (val.toFixed(sp.dec) + sp.unit);
        var absHtml = sp.bold ? ("<strong><code>" + absTxt + "</code></strong>") : ("<code>" + absTxt + "</code>");

        if (!refObj || deltaMode === "abs") {
          td.innerHTML = absHtml;
          td.title = "";
          return;
        }
        var rv = refObj[mk];
        if (slug === refSlug) {
          td.innerHTML = '<span class="cmp-delta-base" title="' + absTxt + '">' + absTxt + "</span>";
          td.title = "Baseline reference (" + refSlug + "): " + absTxt;
          return;
        }
        if (typeof rv !== "number" || !isFinite(rv)) {
          td.innerHTML = absHtml;
          return;
        }
        if (sp.ratio) {
          var ratio = val / Math.max(rv, 1e-12);
          var goodR = ratio < 0.98;
          var badR = ratio > 1.02;
          var clsR = goodR ? "cmp-delta-pos" : (badR ? "cmp-delta-neg" : "cmp-delta-neutral");
          var factorTxt = ratio < 1 ? ((1 / ratio).toFixed(2) + "\u00d7 deeper") : (ratio.toFixed(2) + "\u00d7");
          td.innerHTML = '<span class="' + clsR + '">' + factorTxt + '</span><span class="cmp-delta-sub">' + absTxt + "</span>";
          td.title = absTxt + " vs " + refSlug + " (" + rv.toExponential(2) + ")";
        } else {
          var diff = val - rv;
          var isBetter = sp.lowerBetter ? (diff < -0.05) : (diff > 0.05);
          var isWorse = sp.lowerBetter ? (diff > 0.05) : (diff < -0.05);
          var cls = isBetter ? "cmp-delta-pos" : (isWorse ? "cmp-delta-neg" : "cmp-delta-neutral");
          var sign = diff > 0 ? "+" : "";
          var dTxt = sign + diff.toFixed(sp.dec) + sp.unit;
          td.innerHTML = '<span class="' + cls + '">' + dTxt + '</span><span class="cmp-delta-sub">' + absTxt + "</span>";
          td.title = absTxt + " vs " + refSlug + " (" + rv.toFixed(sp.dec) + sp.unit + ")";
        }
      });
    });
  }

  if (deltaGrp) {
    deltaGrp.querySelectorAll("[data-delta-mode]").forEach(function(b) {
      b.addEventListener("click", function() {
        deltaMode = b.getAttribute("data-delta-mode") || "abs";
        applyTableDeltaMode();
        syncUrlState();
      });
    });
  }

  /* --- Helpers for Selected / Visible Slugs & URL Sync --- */
  function getSelectedSlugs() {
    var out = [];
    simTbl.querySelectorAll("input.sim-cmp-cb:checked").forEach(function(cb) {
      out.push(cb.value);
    });
    return out;
  }

  function getVisibleSlugs() {
    var out = [];
    simTbl.querySelectorAll("tbody tr:not(.hidden)").forEach(function(tr) {
      var s = tr.getAttribute("data-slug");
      if (s && simMap[s]) out.push(s);
    });
    return out;
  }

  function syncUrlState() {
    try {
      var url = new URL(window.location.href);
      var slugs = getSelectedSlugs();
      if (slugs.length) url.searchParams.set("cmp", slugs.join(","));
      else url.searchParams.delete("cmp");
      if (!cmpDrawer.classList.contains("hidden") && activeStudioTab !== "bars") {
        url.searchParams.set("tab", activeStudioTab);
      } else {
        url.searchParams.delete("tab");
      }
      if (deltaMode !== "abs") url.searchParams.set("delta", deltaMode);
      else url.searchParams.delete("delta");
      if (activeStudioTab === "visual" && visFig) url.searchParams.set("fig", visFig);
      else url.searchParams.delete("fig");
      history.replaceState(null, "", url.pathname + url.search + url.hash);
    } catch (e) {}
  }

  function setStudioTab(tab) {
    activeStudioTab = tab;
    studioTabBtns.forEach(function(b) {
      b.classList.toggle("active", b.getAttribute("data-cmp-tab") === tab);
    });
    studioPanels.forEach(function(p) {
      p.classList.toggle("hidden", p.getAttribute("data-cmp-panel") !== tab);
    });
    if (cmpMetricSel) cmpMetricSel.classList.toggle("hidden", tab !== "bars");
    renderActiveStudio();
    syncUrlState();
  }

  /* --- Studio Tab 1: Metric Bars --- */
  function renderCompareBars() {
    var slugs = getSelectedSlugs();
    if (!slugs.length) {
      cmpChart.innerHTML = '<p class="muted">Select one or more simulations in the table below to compare metrics.</p>';
      return;
    }
    var metric = cmpMetricSel ? cmpMetricSel.value : "vis_sr_pct";
    var labels = {
      vis_sr_pct: ["Visible 0.75 um Strehl Ratio [%]", "%", false, false, 1],
      nir_sr_pct: ["H-Band 1.65 um Strehl Ratio [%]", "%", false, false, 1],
      wfe_nm: ["Post-SCExAO Wavefront Error [nm] (lower is better)", " nm", false, true, 1],
      stg1_wfe_nm: ["Post-AO3k Wavefront Error [nm] (lower is better)", " nm", false, true, 1],
      planet_contrast_3_10ld: ["Coronagraph Mean Planet Contrast 3-10 l/D (log10)", "", true, true, 2],
      selfrm_stg1_gopt: ["Stage 1 (AO3k) selfRM Optical Gain g_opt (On-Sky / Calib)", "", false, false, 3],
      selfrm_stg2_gopt: ["Stage 2 (SCExAO) selfRM Optical Gain g_opt (On-Sky / Calib)", "", false, false, 3]
    };
    var info = labels[metric] || [metric, "", false, false, 1];
    var dec = info[4] != null ? info[4] : 1;
    var vals = slugs.map(function(s) {
      var d = simMap[s] || {};
      return typeof d[metric] === "number" ? d[metric] : null;
    });
    var valid = vals.filter(function(v) { return v !== null; });
    if (!valid.length) {
      cmpChart.innerHTML = '<p class="muted">No numeric data for selected metric.</p>';
      return;
    }
    var maxV = info[2]
      ? Math.max.apply(null, valid.map(function(v) { return -Math.log10(Math.max(v, 1e-9)); }))
      : Math.max.apply(null, valid);
    var refObj = defaultSlug && simMap[defaultSlug] ? simMap[defaultSlug] : null;
    var refV = refObj && typeof refObj[metric] === "number" ? refObj[metric] : null;

    var html = "<strong>" + info[0] + '</strong><div class="hbar-list">';
    slugs.forEach(function(s, idx) {
      var v = vals[idx];
      if (v === null) return;
      var d = simMap[s] || {};
      var isDef = Boolean(d.is_default);
      var isS1 = Boolean(d.is_stage1);
      var frac = info[2]
        ? ((-Math.log10(Math.max(v, 1e-9))) / Math.max(maxV, 1)) * 100
        : (v / Math.max(maxV, 1e-6)) * 100;
      var vStr = info[2] ? v.toExponential(2) : (v.toFixed(dec) + info[1]);
      var deltaTag = "";
      if (refV !== null && s !== defaultSlug && !info[2]) {
        var diff = v - refV;
        var good = info[3] ? diff < -0.05 : diff > 0.05;
        deltaTag = ' <span class="' + (good ? "cmp-delta-pos" : "muted") + '">(' + (diff > 0 ? "+" : "") + diff.toFixed(dec) + info[1] + ")</span>";
      }
      var defTag = isDef
        ? '<span class="default-sim-badge default-sim-badge-xs">DEFAULT</span> '
        : (isS1 ? '<span class="stage1-sim-badge stage1-sim-badge-xs">STAGE 1</span> ' : "");
      var fillCls = isDef
        ? "hbar-fill hbar-fill-default"
        : (isS1 ? "hbar-fill hbar-fill-stage1" : "hbar-fill");
      html += '<div class="hbar-row"><span>' + defTag + "<code>" + escHtml(s) + "</code></span>" +
        '<div class="hbar-track"><div class="' + fillCls + '" style="width:' +
        Math.min(100, Math.max(3, frac)).toFixed(1) + '%"></div></div>' +
        '<span style="text-align:right;white-space:nowrap;"><strong>' + vStr + "</strong>" + deltaTag + "</span></div>";
    });
    html += "</div>";
    cmpChart.innerHTML = html;
  }

  /* --- Studio Tab 2: 2D Tradeoff Scatter Plot --- */
  var SCATTER_AXES = [
    { key: "wfe_nm", label: "Post-SCExAO WFE [nm]", unit: " nm", log: false },
    { key: "stg1_wfe_nm", label: "Post-AO3k WFE [nm]", unit: " nm", log: false },
    { key: "vis_sr_pct", label: "Visible 0.75 um Strehl [%]", unit: "%", log: false },
    { key: "nir_sr_pct", label: "H-Band 1.65 um Strehl [%]", unit: "%", log: false },
    { key: "planet_contrast_3_10ld", label: "Coro Planet Contrast 3-10 l/D (log10)", unit: "", log: true },
    { key: "coro_leak_pct", label: "Coronagraph Leakage [%]", unit: "%", log: false },
    { key: "selfrm_stg1_gopt", label: "Stage 1 selfRM g_opt (OnSky/Cal)", unit: "", log: false },
    { key: "selfrm_stg2_gopt", label: "Stage 2 selfRM g_opt (OnSky/Cal)", unit: "", log: false },
    { key: "seeing", label: "Seeing at 0.50 um [arcsec]", unit: '"', log: false },
    { key: "wall_duration_s", label: "Wall Runtime [s]", unit: " s", log: false },
    { key: "gpu_sm_pct", label: "GPU SM Utilization [%]", unit: "%", log: false }
  ];
  var CTRL_COLORS = { eof: "#2563eb", ar: "#059669", integrator: "#7c3aed" };
  var scatterPts = [];

  function renderScatter() {
    if (!cmpScatterPanel) return;
    var xOpts = SCATTER_AXES.map(function(a) {
      return '<option value="' + a.key + '"' + (a.key === scatterX ? " selected" : "") + ">" + a.label + "</option>";
    }).join("");
    var yOpts = SCATTER_AXES.map(function(a) {
      return '<option value="' + a.key + '"' + (a.key === scatterY ? " selected" : "") + ">" + a.label + "</option>";
    }).join("");
    var selSlugs = getSelectedSlugs();
    cmpScatterPanel.innerHTML =
      '<div class="toolbar" style="margin-top:0;">' +
        '<div class="toolbar-group">' +
          '<label class="eof-pf-ctrl-label">X: <select class="select-input" id="cmp-sc-x">' + xOpts + "</select></label>" +
          '<label class="eof-pf-ctrl-label">Y: <select class="select-input" id="cmp-sc-y">' + yOpts + "</select></label>" +
          '<button type="button" class="btn-sm" id="cmp-sc-swap">Swap X/Y</button>' +
        "</div>" +
        '<div class="toolbar-group">' +
          '<button type="button" class="chip-btn' + (scatterScope === "visible" ? " active" : "") + '" data-sc-scope="visible">All Visible Runs</button>' +
          '<button type="button" class="chip-btn' + (scatterScope === "selected" ? " active" : "") + '" data-sc-scope="selected">Checked Only (' + selSlugs.length + ")</button>" +
        "</div>" +
      "</div>" +
      '<div class="canvas-wrap">' +
        '<canvas id="cmp-scatter-canvas" class="chart-canvas"></canvas>' +
        '<div id="cmp-scatter-tip" class="canvas-tooltip"></div>' +
      "</div>" +
      '<div class="opt-legend"><div class="opt-legend-items">' +
        '<span class="opt-legend-item"><span class="cat-dot" style="background:#f59e0b;"></span>&#9733; DEFAULT</span>' +
        '<span class="opt-legend-item"><span class="cat-dot" style="background:#0ea5e9;"></span>&#9670; STAGE 1</span>' +
        '<span class="opt-legend-item"><span class="cat-dot" style="background:#2563eb;"></span>Block-EOF</span>' +
        '<span class="opt-legend-item"><span class="cat-dot" style="background:#059669;"></span>PSOL AR</span>' +
        '<span class="opt-legend-item"><span class="cat-dot" style="background:#7c3aed;"></span>Integrator</span>' +
      '</div><span class="opt-legend-note">Click any point to open its simulation report</span></div>';

    var sxEl = document.getElementById("cmp-sc-x");
    var syEl = document.getElementById("cmp-sc-y");
    var swapEl = document.getElementById("cmp-sc-swap");
    if (sxEl) sxEl.addEventListener("change", function() { scatterX = sxEl.value; drawScatterCanvas(); });
    if (syEl) syEl.addEventListener("change", function() { scatterY = syEl.value; drawScatterCanvas(); });
    if (swapEl) swapEl.addEventListener("click", function() { var t = scatterX; scatterX = scatterY; scatterY = t; renderScatter(); });
    cmpScatterPanel.querySelectorAll("[data-sc-scope]").forEach(function(b) {
      b.addEventListener("click", function() { scatterScope = b.getAttribute("data-sc-scope") || "visible"; renderScatter(); });
    });
    drawScatterCanvas();
  }

  function drawScatterCanvas() {
    var cv = document.getElementById("cmp-scatter-canvas");
    var tip = document.getElementById("cmp-scatter-tip");
    if (!cv || !cv.getContext) return;
    var axX = SCATTER_AXES.find(function(a) { return a.key === scatterX; }) || SCATTER_AXES[0];
    var axY = SCATTER_AXES.find(function(a) { return a.key === scatterY; }) || SCATTER_AXES[3];
    var slugs = scatterScope === "selected" ? getSelectedSlugs() : getVisibleSlugs();
    if (!slugs.length) slugs = getVisibleSlugs();

    var pts = [];
    slugs.forEach(function(s) {
      var d = simMap[s];
      if (!d) return;
      var rx = d[axX.key], ry = d[axY.key];
      if (typeof rx !== "number" || typeof ry !== "number" || !isFinite(rx) || !isFinite(ry)) return;
      var vx = axX.log ? Math.log10(Math.max(rx, 1e-9)) : rx;
      var vy = axY.log ? Math.log10(Math.max(ry, 1e-9)) : ry;
      pts.push({ slug: s, d: d, rx: rx, ry: ry, vx: vx, vy: vy });
    });

    var dpr = window.devicePixelRatio || 1;
    var w = cv.clientWidth || 720;
    var h = 320;
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    var ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var dark = document.documentElement.getAttribute("data-theme") === "dark" ||
      (!document.documentElement.getAttribute("data-theme") && window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);
    var bg = dark ? "#0f172a" : "#ffffff";
    var grid = dark ? "#253349" : "#e2e8f0";
    var txt = dark ? "#cbd5e1" : "#475569";
    ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);

    var pad = { l: 64, r: 28, t: 26, b: 40 };
    var pw = Math.max(80, w - pad.l - pad.r);
    var ph = Math.max(80, h - pad.t - pad.b);

    if (!pts.length) {
      ctx.fillStyle = txt; ctx.font = "13px system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText("No simulations have numeric data for both selected axes.", pad.l + pw / 2, pad.t + ph / 2);
      scatterPts = [];
      return;
    }

    var xmin = Math.min.apply(null, pts.map(function(p) { return p.vx; }));
    var xmax = Math.max.apply(null, pts.map(function(p) { return p.vx; }));
    var ymin = Math.min.apply(null, pts.map(function(p) { return p.vy; }));
    var ymax = Math.max.apply(null, pts.map(function(p) { return p.vy; }));
    var padX = (xmax - xmin) * 0.14 || Math.max(Math.abs(xmin) * 0.15, 1);
    var padY = (ymax - ymin) * 0.16 || Math.max(Math.abs(ymin) * 0.15, 1);
    xmin -= padX; xmax += padX; ymin -= padY; ymax += padY;
    var spanX = Math.max(xmax - xmin, 1e-6), spanY = Math.max(ymax - ymin, 1e-6);

    ctx.strokeStyle = grid; ctx.fillStyle = txt; ctx.font = "11px ui-monospace, monospace";
    for (var gi = 0; gi <= 4; gi++) {
      var gy = pad.t + (ph * gi) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
      var yv = ymax - (spanY * gi) / 4;
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(axY.log ? ("1e" + yv.toFixed(1)) : yv.toFixed(1), pad.l - 6, gy);
    }
    for (var xi = 0; xi <= 5; xi++) {
      var gx = pad.l + (pw * xi) / 5;
      ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
      var xv = xmin + (spanX * xi) / 5;
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(axX.log ? ("1e" + xv.toFixed(1)) : xv.toFixed(1), gx, pad.t + ph + 6);
    }
    ctx.font = "600 11px system-ui, sans-serif";
    ctx.fillText(axX.label, pad.l + pw / 2, h - 14);
    ctx.textAlign = "left";
    ctx.fillStyle = dark ? "#f1f5f9" : "#0f172a";
    ctx.fillText(axY.label + " vs " + axX.label, pad.l, 7);

    var checkedSet = {};
    getSelectedSlugs().forEach(function(s) { checkedSet[s] = true; });
    scatterPts = [];
    pts.forEach(function(p) {
      var px = pad.l + ((p.vx - xmin) / spanX) * pw;
      var py = pad.t + (1 - (p.vy - ymin) / spanY) * ph;
      var col = p.d.is_default ? "#f59e0b" : (p.d.is_stage1 ? "#0ea5e9" : (CTRL_COLORS[p.d.ctrl] || "#2563eb"));
      var r = (p.d.is_default || p.d.is_stage1) ? 8 : (checkedSet[p.slug] ? 7 : 5.5);

      ctx.save();
      ctx.fillStyle = col;
      ctx.strokeStyle = dark ? "#f8fafc" : "#0f172a";
      ctx.lineWidth = checkedSet[p.slug] || p.d.is_default || p.d.is_stage1 ? 2 : 1;
      ctx.beginPath();
      if (p.d.is_stage1) {
        ctx.moveTo(px, py - r); ctx.lineTo(px + r, py); ctx.lineTo(px, py + r); ctx.lineTo(px - r, py); ctx.closePath();
      } else {
        ctx.arc(px, py, r, 0, Math.PI * 2);
      }
      ctx.fill();
      ctx.stroke();

      /* Label point cleanly */
      ctx.font = (p.d.is_default || p.d.is_stage1 ? "700 " : "500 ") + "10.5px ui-monospace, monospace";
      ctx.fillStyle = dark ? "#e2e8f0" : "#1e293b";
      ctx.textAlign = px > pad.l + pw - 140 ? "right" : "left";
      ctx.textBaseline = "middle";
      var tag = p.d.is_default ? "\u2605 " + p.slug : (p.d.is_stage1 ? "\u2605 " + p.slug : p.slug);
      ctx.fillText(tag, px + (px > pad.l + pw - 140 ? -11 : 11), py);
      ctx.restore();

      scatterPts.push({ px: px, py: py, r: r + 5, p: p, axX: axX, axY: axY });
    });

    cv.onmousemove = function(ev) {
      var rect = cv.getBoundingClientRect();
      var mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      var hit = null, bestD = Infinity;
      scatterPts.forEach(function(sp) {
        var d = Math.hypot(sp.px - mx, sp.py - my);
        if (d <= sp.r + 6 && d < bestD) { bestD = d; hit = sp; }
      });
      cv.style.cursor = hit ? "pointer" : "default";
      if (!tip) return;
      if (!hit) { tip.style.display = "none"; return; }
      var p = hit.p;
      var fx = hit.axX.log ? p.rx.toExponential(2) : (p.rx.toFixed(1) + hit.axX.unit);
      var fy = hit.axY.log ? p.ry.toExponential(2) : (p.ry.toFixed(1) + hit.axY.unit);
      tip.innerHTML = "<strong>" + escHtml(p.slug) + "</strong><br>" +
        hit.axX.label + ": <code>" + fx + "</code><br>" +
        hit.axY.label + ": <code>" + fy + "</code><br>" +
        '<span class="muted">Click to open report</span>';
      tip.style.display = "block";
      tip.style.left = (mx > rect.width * 0.6 ? Math.max(8, mx - 230) : mx + 14) + "px";
      tip.style.top = Math.max(8, my - 12) + "px";
    };
    cv.onmouseleave = function() { if (tip) tip.style.display = "none"; };
    cv.onclick = function(ev) {
      var rect = cv.getBoundingClientRect();
      var mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      var hit = null, bestD = Infinity;
      scatterPts.forEach(function(sp) {
        var d = Math.hypot(sp.px - mx, sp.py - my);
        if (d <= sp.r + 6 && d < bestD) { bestD = d; hit = sp; }
      });
      if (hit) {
        var rr = (hit.p.d.rel_root || "..").replace(/\/$/, "");
        window.location.href = rr + "/" + encodeURIComponent(hit.p.slug) + "/index.html";
      }
    };
  }

  /* --- Studio Tab 3: Visual A/B Figure Comparator (Curtain Wipe & Side-by-Side) --- */
  var FIG_LABELS = {
    "psf_comparison_2x3.png": "Long-Exposure PSF Comparison (2x3)",
    "coro_before_after_psf.png": "Lyot Coronagraph Before / After PSF",
    "wf_strehl_timeseries_4x1.png": "Wavefront Error & Strehl Time Series (4x1)",
    "psf_radial_profiles.png": "PSF Radial Profiles & Contrast",
    "perturb_summary_2x2.png": "Dynamic Perturbations (Wind, Vib, Petaling)",
    "petal_ctrl_summary_3x2.png": "Stage-1 Petal-Unwrap Control Summary",
    "adc_dispersion_summary.png": "Atmospheric Dispersion & ADC Residual",
    "pyrwfs_flux_strehl_2x2.png": "Pyramid WFS Flux Budget & Strehl Proxy",
    "pyrwfs_pupil_maps_2x4.png": "Pyramid WFS 2D Zone & Scintillation Maps",
    "pyrwfs_align_jitter_2x2.png": "Pyramid WFS Alignment & Jitter",
    "pyrwfs_windlayers_evolution.png": "Time-Varying Wind Layers Tracking (2x2)",
    "pyrwfs_windlayers_2x2.png": "Atmospheric Wind Layers Reconstruction (Snapshot)",
    "pyrwfs_windlayers_regimes_1x3.png": "Per-Regime Wind Velocity Maps (1x3)",
    "modal_gains_1x2.png": "Modal Gains & Sensitivity",
    "modal_ctrl_dynamics_3x2.png": "Effective Loop Gain, 0-dB BW & DC Leak (Time x Mode)",
    "mlat_latency_1x2.png": "Hardware Latency Measurement (mlat)",
    "selfrm_summary_2x4.png": "Modal Self-Response Matrix (selfRM — Calib vs. On-Sky)",
    "predictive_control_summary_2x2.png": "Predictive Control Summary (2x2)",
    "eof_mem_reg_summary_3x2.png": "EOF/MEM & EOF/REG Regime Library",
    "eof_pf_matrix_3d.png": "3D Modal Predictive Matrix PF",
    "compute_timeline_4x1.png": "Compute & Power Timeline (4x1)",
    "cacaosim_gui_schematic.png": "Optical Bench Schematic",
    "dm_samples_5x4.png": "Instantaneous DM Samples (5x4)",
    "wfs_samples_5x4.png": "Instantaneous WFS Samples (5x4)",
    "wf_samples_5x3.png": "Wavefront Phase Samples (5x3)",
    "psf_inst_vis_5x3.png": "Instantaneous Visible PSFs (5x3)",
    "psf_inst_nir_5x3.png": "Instantaneous NIR H-Band PSFs (5x3)"
  };

  function renderVisualComparator() {
    if (!cmpVisualPanel) return;
    var pool = getSelectedSlugs();
    if (pool.length < 2) pool = getVisibleSlugs();
    if (pool.length < 2) pool = allSlugs;
    if (pool.length < 2) {
      cmpVisualPanel.innerHTML = '<p class="muted">Need at least two staged simulations with figures for visual A/B comparison.</p>';
      return;
    }
    if (!visSlugA || pool.indexOf(visSlugA) === -1) visSlugA = pool[0];
    if (!visSlugB || pool.indexOf(visSlugB) === -1 || visSlugB === visSlugA) {
      visSlugB = pool.find(function(s) { return s !== visSlugA; }) || pool[0];
    }

    var figsA = (simMap[visSlugA] && simMap[visSlugA].figures) || [];
    var figsB = (simMap[visSlugB] && simMap[visSlugB].figures) || [];
    var common = figsA.filter(function(f) { return figsB.indexOf(f) !== -1; });
    if (!common.length) {
      cmpVisualPanel.innerHTML = '<p class="muted">No common PNG figures found between <code>' + escHtml(visSlugA) + "</code> and <code>" + escHtml(visSlugB) + "</code>.</p>";
      return;
    }
    if (!visFig || common.indexOf(visFig) === -1) visFig = common[0];

    var optSlugs = function(sel) {
      return pool.map(function(s) {
        return '<option value="' + escHtml(s) + '"' + (s === sel ? " selected" : "") + ">" + escHtml(s) + "</option>";
      }).join("");
    };
    var optFigs = common.map(function(f) {
      return '<option value="' + escHtml(f) + '"' + (f === visFig ? " selected" : "") + ">" + escHtml(FIG_LABELS[f] || f) + "</option>";
    }).join("");

    var rrA = ((simMap[visSlugA] && simMap[visSlugA].rel_root) || "..").replace(/\/$/, "");
    var rrB = ((simMap[visSlugB] && simMap[visSlugB].rel_root) || "..").replace(/\/$/, "");
    var srcA = rrA + "/" + encodeURIComponent(visSlugA) + "/" + encodeURIComponent(visFig);
    var srcB = rrB + "/" + encodeURIComponent(visSlugB) + "/" + encodeURIComponent(visFig);

    var stageHtml = "";
    if (visMode === "curtain") {
      stageHtml =
        '<div class="cmp-curtain-controls">' +
          '<span class="muted">Drag across image or move slider to wipe between A and B:</span>' +
          '<input type="range" id="cmp-wipe-range" min="0" max="100" value="' + visWipePct + '">' +
          '<span class="muted tabular-nums" id="cmp-wipe-pct">' + visWipePct + "%</span>" +
        "</div>" +
        '<div class="cmp-curtain-stage" id="cmp-curtain-stage" style="--wipe:' + visWipePct + '%;">' +
          '<img class="cmp-curtain-img cmp-curtain-b" src="' + escHtml(srcB) + '" alt="Run B: ' + escHtml(visSlugB) + '">' +
          '<img class="cmp-curtain-img cmp-curtain-a" src="' + escHtml(srcA) + '" alt="Run A: ' + escHtml(visSlugA) + '">' +
          '<div class="cmp-curtain-handle" id="cmp-curtain-handle"><span class="cmp-curtain-knob">&harr;</span></div>' +
          '<span class="cmp-curtain-pill cmp-pill-a">A: ' + escHtml(visSlugA) + "</span>" +
          '<span class="cmp-curtain-pill cmp-pill-b">B: ' + escHtml(visSlugB) + "</span>" +
        "</div>";
    } else {
      stageHtml =
        '<div class="cmp-side-grid">' +
          '<figure class="report-figure"><img src="' + escHtml(srcA) + '" alt="' + escHtml(visSlugA) + '">' +
            '<figcaption><strong>A:</strong> <a href="' + escHtml(rrA + "/" + encodeURIComponent(visSlugA) + "/optical.html") + '"><code>' + escHtml(visSlugA) + "</code></a></figcaption></figure>" +
          '<figure class="report-figure"><img src="' + escHtml(srcB) + '" alt="' + escHtml(visSlugB) + '">' +
            '<figcaption><strong>B:</strong> <a href="' + escHtml(rrB + "/" + encodeURIComponent(visSlugB) + "/optical.html") + '"><code>' + escHtml(visSlugB) + "</code></a></figcaption></figure>" +
        "</div>";
    }

    cmpVisualPanel.innerHTML =
      '<div class="toolbar" style="margin-top:0;">' +
        '<div class="toolbar-group">' +
          '<label class="eof-pf-ctrl-label">Run A: <select class="select-input" id="cmp-vis-a">' + optSlugs(visSlugA) + "</select></label>" +
          '<label class="eof-pf-ctrl-label">Run B: <select class="select-input" id="cmp-vis-b">' + optSlugs(visSlugB) + "</select></label>" +
          '<button type="button" class="btn-sm" id="cmp-vis-swap">Swap A/B</button>' +
        "</div>" +
        '<div class="toolbar-group">' +
          '<label class="eof-pf-ctrl-label">Figure: <select class="select-input" id="cmp-vis-fig">' + optFigs + "</select></label>" +
          '<button type="button" class="chip-btn' + (visMode === "curtain" ? " active" : "") + '" data-vis-mode="curtain">Curtain Slider</button>' +
          '<button type="button" class="chip-btn' + (visMode === "side" ? " active" : "") + '" data-vis-mode="side">Side-by-Side</button>' +
        "</div>" +
      "</div>" +
      stageHtml;

    var selA = document.getElementById("cmp-vis-a");
    var selB = document.getElementById("cmp-vis-b");
    var selF = document.getElementById("cmp-vis-fig");
    var swapB = document.getElementById("cmp-vis-swap");
    if (selA) selA.addEventListener("change", function() { visSlugA = selA.value; renderVisualComparator(); });
    if (selB) selB.addEventListener("change", function() { visSlugB = selB.value; renderVisualComparator(); });
    if (selF) selF.addEventListener("change", function() { visFig = selF.value; syncUrlState(); renderVisualComparator(); });
    if (swapB) swapB.addEventListener("click", function() { var t = visSlugA; visSlugA = visSlugB; visSlugB = t; renderVisualComparator(); });
    cmpVisualPanel.querySelectorAll("[data-vis-mode]").forEach(function(b) {
      b.addEventListener("click", function() { visMode = b.getAttribute("data-vis-mode") || "curtain"; renderVisualComparator(); });
    });

    if (visMode === "curtain") {
      var stage = document.getElementById("cmp-curtain-stage");
      var range = document.getElementById("cmp-wipe-range");
      var pctEl = document.getElementById("cmp-wipe-pct");
      function setWipe(pct) {
        visWipePct = Math.max(0, Math.min(100, Math.round(pct)));
        if (stage) stage.style.setProperty("--wipe", visWipePct + "%");
        if (range) range.value = String(visWipePct);
        if (pctEl) pctEl.textContent = visWipePct + "%";
      }
      if (range) range.addEventListener("input", function() { setWipe(parseFloat(range.value) || 50); });
      if (stage) {
        var dragging = false;
        function updateFromClientX(clientX) {
          var rect = stage.getBoundingClientRect();
          if (rect.width <= 0) return;
          setWipe(((clientX - rect.left) / rect.width) * 100);
        }
        stage.addEventListener("mousedown", function(ev) {
          if (ev.button !== 0) return;
          dragging = true;
          updateFromClientX(ev.clientX);
        });
        window.addEventListener("mousemove", function(ev) { if (dragging) updateFromClientX(ev.clientX); });
        window.addEventListener("mouseup", function() { dragging = false; });
        stage.addEventListener("touchstart", function(ev) {
          if (ev.touches && ev.touches[0]) updateFromClientX(ev.touches[0].clientX);
        }, { passive: true });
        stage.addEventListener("touchmove", function(ev) {
          if (ev.touches && ev.touches[0]) updateFromClientX(ev.touches[0].clientX);
        }, { passive: true });
      }
    }
  }

  /* --- Studio Tab 4: Parameter & Metric Diff Matrix --- */
  function renderDiffMatrix() {
    if (!cmpDiffPanel) return;
    var slugs = getSelectedSlugs();
    if (slugs.length < 2) {
      cmpDiffPanel.innerHTML = '<p class="muted">Check 2 or more simulations to inspect their exact parameter &amp; metric differences.</p>';
      return;
    }
    var keySet = {};
    slugs.forEach(function(s) {
      var p = (simMap[s] && simMap[s].params) || {};
      Object.keys(p).forEach(function(k) { keySet[k] = true; });
    });
    var keys = Object.keys(keySet).sort();
    var diffKeys = keys.filter(function(k) {
      var vals = slugs.map(function(s) { return String(((simMap[s] && simMap[s].params) || {})[k] || "\u2014"); });
      return new Set(vals).size > 1;
    });
    var showKeys = diffShowAll ? keys : diffKeys;

    var metricRows = [
      ["H-Band 1.65 um SR", "nir_sr_pct", "%", 1],
      ["Vis 0.75 um SR", "vis_sr_pct", "%", 1],
      ["Post-SCExAO WFE", "wfe_nm", " nm", 1],
      ["Post-AO3k WFE", "stg1_wfe_nm", " nm", 1],
      ["Planet Contrast 3-10 l/D", "planet_contrast_3_10ld", "exp", 2],
      ["Wall Runtime", "wall_duration_s", " s", 1]
    ];

    var hdr = "<tr><th>Parameter / Metric</th>" + slugs.map(function(s) {
      return "<th><code>" + escHtml(s) + "</code></th>";
    }).join("") + "</tr>";

    var bodyRows = [];
    metricRows.forEach(function(mr) {
      var cells = slugs.map(function(s) {
        var v = simMap[s] ? simMap[s][mr[1]] : null;
        if (typeof v !== "number" || !isFinite(v)) return '<td class="muted">&mdash;</td>';
        var txt = mr[2] === "exp" ? v.toExponential(mr[3]) : (v.toFixed(mr[3]) + mr[2]);
        return "<td><strong><code>" + txt + "</code></strong></td>";
      });
      bodyRows.push('<tr class="cmp-diff-metric-row"><td><strong>' + mr[0] + "</strong></td>" + cells.join("") + "</tr>");
    });

    showKeys.forEach(function(k) {
      var vals = slugs.map(function(s) {
        var p = (simMap[s] && simMap[s].params) || {};
        return p[k] != null ? String(p[k]) : "\u2014";
      });
      var differs = new Set(vals).size > 1;
      var refV = vals[0];
      var cells = vals.map(function(v, idx) {
        var cls = (differs && idx > 0 && v !== refV) ? ' class="cmp-diff-changed"' : "";
        return "<td" + cls + "><code>" + escHtml(v) + "</code></td>";
      });
      bodyRows.push("<tr><td><code>" + escHtml(k) + "</code></td>" + cells.join("") + "</tr>");
    });

    cmpDiffPanel.innerHTML =
      '<div class="toolbar" style="margin-top:0;">' +
        '<span><strong>' + diffKeys.length + "</strong> differing parameter(s) across " + slugs.length + " runs (out of " + keys.length + " tracked)</span>" +
        '<label class="eof-pf-ctrl-label"><input type="checkbox" id="cmp-diff-all"' + (diffShowAll ? " checked" : "") + "> Show unchanged parameters</label>" +
      "</div>" +
      '<div class="table-wrap"><table class="cmp-diff-table"><thead>' + hdr + "</thead><tbody>" + bodyRows.join("") + "</tbody></table></div>";

    var cb = document.getElementById("cmp-diff-all");
    if (cb) cb.addEventListener("change", function() { diffShowAll = cb.checked; renderDiffMatrix(); });
  }

  function renderActiveStudio() {
    var slugs = getSelectedSlugs();
    if (slugs.length === 0 && activeStudioTab !== "scatter") {
      cmpDrawer.classList.add("hidden");
      return;
    }
    cmpDrawer.classList.remove("hidden");
    if (activeStudioTab === "bars") renderCompareBars();
    else if (activeStudioTab === "scatter") renderScatter();
    else if (activeStudioTab === "visual") renderVisualComparator();
    else if (activeStudioTab === "diff") renderDiffMatrix();
  }

  studioTabBtns.forEach(function(b) {
    b.addEventListener("click", function() {
      setStudioTab(b.getAttribute("data-cmp-tab") || "bars");
    });
  });

  if (openScatterBtn) {
    openScatterBtn.addEventListener("click", function() {
      cmpDrawer.classList.remove("hidden");
      setStudioTab("scatter");
      try { cmpDrawer.scrollIntoView({ behavior: "smooth", block: "nearest" }); } catch (e) {}
    });
  }

  if (cmpShareBtn) {
    cmpShareBtn.addEventListener("click", function() {
      syncUrlState();
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(window.location.href).then(function() {
          cmpShareBtn.textContent = "Copied!";
          setTimeout(function() { cmpShareBtn.textContent = "Copy Link"; }, 1300);
        });
      }
    });
  }

  simTbl.querySelectorAll("input.sim-cmp-cb").forEach(function(cb) {
    cb.addEventListener("change", function() {
      renderActiveStudio();
      syncUrlState();
    });
  });
  if (cmpMetricSel) cmpMetricSel.addEventListener("change", renderCompareBars);

  document.querySelectorAll("[data-cmp-preset]").forEach(function(btn) {
    btn.addEventListener("click", function() {
      var preset = btn.getAttribute("data-cmp-preset");
      var cbs = Array.from(simTbl.querySelectorAll("input.sim-cmp-cb"));
      cbs.forEach(function(cb) {
        if (preset === "clear") { cb.checked = false; return; }
        if (preset === "all") {
          var tr = cb.closest("tr");
          cb.checked = !tr || !tr.classList.contains("hidden");
          return;
        }
        var s = cb.value;
        if (preset === "ar-sweep") {
          cb.checked = /(_lowfs_closed|_predictive_ar(4|8|16|32|64))$/.test(s);
        } else if (preset === "eof-vs-ar") {
          cb.checked = /(ar16_w14s|ar16_matched_w14s|eof64_p8|eof128_p8)$/.test(s);
        }
      });
      if (preset === "clear") {
        activeStudioTab = "bars";
        cmpDrawer.classList.add("hidden");
      }
      renderActiveStudio();
      syncUrlState();
    });
  });

  window.addEventListener("resize", function() {
    if (activeStudioTab === "scatter" && !cmpDrawer.classList.contains("hidden")) drawScatterCanvas();
  });
  window.addEventListener("cacao:themechange", function() {
    if (activeStudioTab === "scatter" && !cmpDrawer.classList.contains("hidden")) drawScatterCanvas();
  });

  /* --- Hydrate Studio & Delta Mode from URL Query Params (?cmp=a,b&tab=visual&fig=...&delta=default) --- */
  (function hydrateFromUrl() {
    try {
      var sp = new URLSearchParams(window.location.search || "");
      var d = sp.get("delta");
      if (d === "default" || d === "stage1") {
        deltaMode = d;
        applyTableDeltaMode();
      }
      var cmpParam = sp.get("cmp");
      if (cmpParam) {
        var wanted = cmpParam.split(",").map(function(x) { return x.trim(); }).filter(Boolean);
        if (wanted.length) {
          simTbl.querySelectorAll("input.sim-cmp-cb").forEach(function(cb) {
            cb.checked = wanted.indexOf(cb.value) !== -1;
          });
          if (wanted[0]) visSlugA = wanted[0];
          if (wanted[1]) visSlugB = wanted[1];
        }
      }
      var f = sp.get("fig");
      if (f) visFig = f;
      var t = sp.get("tab");
      if (t === "bars" || t === "scatter" || t === "visual" || t === "diff") {
        setStudioTab(t);
        if (t === "scatter" || getSelectedSlugs().length > 0) {
          cmpDrawer.classList.remove("hidden");
          setTimeout(function() {
            try { cmpDrawer.scrollIntoView({ behavior: "smooth", block: "nearest" }); } catch (e) {}
          }, 80);
        }
      } else if (getSelectedSlugs().length > 0) {
        renderActiveStudio();
      }
    } catch (e) {}
  })();
})();
