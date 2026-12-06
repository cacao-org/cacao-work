/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */
/* Interactive Pyramid WFS Telemetry Explorer with Zoom, Crosshair, Smoothing, FFT/PSD & Export. */

(function() {
  var dataEl = document.getElementById("pyrwfs-explorer-data");
  if (!dataEl) return;
  var payload = {};
  try { payload = JSON.parse(dataEl.textContent || "{}"); } catch (e) { return; }
  var tsMap = payload.timeseries || {};
  var stageKeys = Object.keys(tsMap).filter(function(k) {
    return tsMap[k] && tsMap[k].t_phys_s && tsMap[k].t_phys_s.length > 0;
  });
  if (!stageKeys.length) return;

  var canvas = document.getElementById("pyrwfs-canvas");
  var tip = document.getElementById("pyrwfs-tooltip");
  var legendEl = document.getElementById("pyrwfs-legend");
  var smoothSel = document.getElementById("pyr-smooth-sel");
  var domainGrp = document.getElementById("pyr-domain-grp");
  var resetBtn = document.getElementById("pyr-reset-zoom");
  var pngBtn = document.getElementById("pyr-export-png");
  var csvBtn = document.getElementById("pyr-export-csv");
  var zoomHint = document.getElementById("pyr-zoom-hint");
  if (!canvas || !canvas.getContext) return;

  var tabBtns = Array.from(document.querySelectorAll("[data-pyr-tab]"));
  var stgBtns = Array.from(document.querySelectorAll("[data-pyr-stg]"));
  var activeTab = tabBtns[0] ? tabBtns[0].getAttribute("data-pyr-tab") : "flux";
  var activeStg = stgBtns[0] ? stgBtns[0].getAttribute("data-pyr-stg") : "both";
  if (stageKeys.length === 1) activeStg = stageKeys[0];
  var smoothWin = 1;
  var domainMode = "time";
  var zoomRange = null;
  var hoverX = null;
  var dragState = null;
  var lastPlot = null;

  var STAGE_COL = { stage1: "#2563eb", stage2: "#d97706" };
  var STAGE_LBL = { stage1: "Stg1 NIR", stage2: "Stg2 Vis" };

  function meanOf(arr, xs, zRange) {
    if (!arr || !arr.length) return NaN;
    var s = 0, n = 0;
    for (var i = 0; i < arr.length; i++) {
      if (zRange && xs && (xs[i] < zRange.xmin || xs[i] > zRange.xmax)) continue;
      if (isFinite(arr[i])) { s += arr[i]; n++; }
    }
    return n ? (s / n) : NaN;
  }

  function smoothArr(arr, win) {
    if (!arr || !arr.length || win <= 1) return arr || [];
    var half = Math.floor(win / 2);
    var out = new Array(arr.length);
    for (var i = 0; i < arr.length; i++) {
      var s = 0, c = 0;
      for (var j = Math.max(0, i - half); j <= Math.min(arr.length - 1, i + half); j++) {
        if (isFinite(arr[j])) { s += arr[j]; c++; }
      }
      out[i] = c ? (s / c) : NaN;
    }
    return out;
  }

  function scaleArr(arr, mult) {
    return smoothArr((arr || []).map(function(v) { return isFinite(v) ? v * mult : NaN; }), smoothWin);
  }

  function interp(xs, ys, tx) {
    if (!xs || !ys || !xs.length || tx < xs[0] || tx > xs[xs.length - 1]) return NaN;
    var lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) {
      var m = (lo + hi) >> 1;
      if (xs[m] <= tx) lo = m; else hi = m;
    }
    var dx = xs[hi] - xs[lo];
    if (dx <= 1e-12) return ys[lo];
    return ys[lo] + ((tx - xs[lo]) / dx) * (ys[hi] - ys[lo]);
  }

  function fft2(re, im) {
    var n = re.length, j = 0;
    for (var i = 0; i < n; i++) {
      if (i < j) {
        var tr = re[i]; re[i] = re[j]; re[j] = tr;
        var ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
      var m = n >> 1;
      while (m >= 1 && j >= m) { j -= m; m >>= 1; }
      j += m;
    }
    for (var len = 2; len <= n; len <<= 1) {
      var ang = -2 * Math.PI / len;
      var wlr = Math.cos(ang), wli = Math.sin(ang);
      for (var s = 0; s < n; s += len) {
        var wr = 1, wi = 0, half = len >> 1;
        for (var k = 0; k < half; k++) {
          var u = s + k, v = u + half;
          var vr = re[v] * wr - im[v] * wi, vi = re[v] * wi + im[v] * wr;
          re[v] = re[u] - vr; im[v] = im[u] - vi;
          re[u] += vr; im[u] += vi;
          var nwr = wr * wlr - wi * wli;
          wi = wr * wli + wi * wlr; wr = nwr;
        }
      }
    }
  }

  function computePSD(xs, ys) {
    var tx = [], ty = [];
    for (var i = 0; i < xs.length; i++) {
      if (zoomRange && (xs[i] < zoomRange.xmin || xs[i] > zoomRange.xmax)) continue;
      if (isFinite(xs[i]) && isFinite(ys[i])) { tx.push(xs[i]); ty.push(ys[i]); }
    }
    if (tx.length < 8) return null;
    var dur = tx[tx.length - 1] - tx[0];
    if (dur <= 1e-6) return null;
    var N = 16;
    while (N * 2 <= tx.length && N < 512) N *= 2;
    var dt = dur / (N - 1), fs = 1.0 / dt;
    var re = new Array(N), im = new Array(N), mean = 0;
    for (var k = 0; k < N; k++) {
      re[k] = interp(tx, ty, tx[0] + k * dt);
      if (!isFinite(re[k])) re[k] = 0;
      mean += re[k]; im[k] = 0;
    }
    mean /= N;
    var wn = 0;
    for (var w = 0; w < N; w++) {
      var hw = 0.5 * (1 - Math.cos((2 * Math.PI * w) / (N - 1)));
      re[w] = (re[w] - mean) * hw; wn += hw * hw;
    }
    fft2(re, im);
    var lx = [], ly = [], half = N >> 1;
    for (var b = 1; b <= half; b++) {
      var f = (b * fs) / N;
      var p = Math.max(((b === half ? 1 : 2) * (re[b] * re[b] + im[b] * im[b])) / Math.max(fs * wn, 1e-12), 1e-14);
      lx.push(Math.log10(f)); ly.push(Math.log10(p));
    }
    return { x: lx, y: ly };
  }

  function buildSeries() {
    var selKeys = (activeStg === "both") ? stageKeys : stageKeys.filter(function(k) { return k === activeStg; });
    if (!selKeys.length) selKeys = stageKeys;
    var series = [];
    var yLabel = "", title = "", refZero = false;

    selKeys.forEach(function(sk, si) {
      var ts = tsMap[sk];
      var xs = ts.t_phys_s || [];
      var baseCol = STAGE_COL[sk] || "#2563eb";
      var sl = STAGE_LBL[sk] || sk;
      if (activeTab === "flux") {
        title = "Packed-Zone Flux Fractions [% of Net Camera Flux]";
        yLabel = "Flux Fraction [%]";
        series.push({ name: sl + " f_pup", x: xs, y: scaleArr(ts.f_pup, 100), color: baseCol, dash: [] });
        series.push({ name: sl + " f_diam", x: xs, y: scaleArr(ts.f_diam, 100), color: si === 0 ? "#0ea5e9" : "#f59e0b", dash: [6, 3] });
        series.push({ name: sl + " f_out", x: xs, y: scaleArr(ts.f_out, 100), color: si === 0 ? "#6366f1" : "#b45309", dash: [2, 3] });
      } else if (activeTab === "dfpup") {
        title = "Defocus-Invariant Flux Shift \u0394f_pup = f_pup \u2212 f_pup0 [%]";
        yLabel = "\u0394f_pup [%]";
        refZero = true;
        series.push({ name: sl + " \u0394f_pup", x: xs, y: scaleArr(ts.df_pup, 100), color: baseCol, dash: [] });
      } else if (activeTab === "aniso") {
        title = "Bridge Anisotropy & Even-Mode Nonlinearity Ratio";
        yLabel = "Dimensionless";
        refZero = true;
        series.push({ name: sl + " Aniso", x: xs, y: scaleArr(ts.aniso, 1), color: baseCol, dash: [] });
        series.push({ name: sl + " NL Ratio", x: xs, y: scaleArr(ts.nl_ratio, 1), color: si === 0 ? "#059669" : "#dc2626", dash: [5, 3] });
      } else if (activeTab === "align") {
        title = "6-DOF Edge-Based Pupil Registration Shifts [pix]";
        yLabel = "Shift [pix]";
        refZero = true;
        series.push({ name: sl + " dx", x: xs, y: scaleArr(ts.pup_dx, 1), color: baseCol, dash: [] });
        series.push({ name: sl + " dy", x: xs, y: scaleArr(ts.pup_dy, 1), color: si === 0 ? "#059669" : "#dc2626", dash: [6, 3] });
        series.push({ name: sl + " ds", x: xs, y: scaleArr(ts.pup_ds, 1), color: si === 0 ? "#7c3aed" : "#0891b2", dash: [2, 3] });
      } else if (activeTab === "jitter") {
        title = "Quad-Cell Tip/Tilt Centering & Jitter RMS";
        yLabel = "Quad-Cell Signal";
        refZero = true;
        var qtt = (ts.qx_rms || []).map(function(v, idx) {
          return Math.hypot(v || 0, (ts.qy_rms || [])[idx] || 0);
        });
        series.push({ name: sl + " TT RMS", x: xs, y: scaleArr(qtt, 1), color: baseCol, dash: [] });
        series.push({ name: sl + " qx_mean", x: xs, y: scaleArr(ts.qx_mean, 1), color: si === 0 ? "#059669" : "#dc2626", dash: [6, 3] });
        series.push({ name: sl + " qy_mean", x: xs, y: scaleArr(ts.qy_mean, 1), color: si === 0 ? "#7c3aed" : "#0891b2", dash: [2, 3] });
      } else {
        title = "Pupil Scintillation (Raw & Debiased), Slope Curl/Div Ratio & Spider LWE";
        yLabel = "Metric Value";
        refZero = true;
        var hasDeb = Array.isArray(ts.scint_debias) && ts.scint_debias.some(function(v) { return isFinite(v); });
        if (hasDeb) {
          series.push({ name: sl + " Scint (deb)", x: xs, y: scaleArr(ts.scint_debias, 1), color: baseCol, dash: [] });
          series.push({ name: sl + " Scint (raw)", x: xs, y: scaleArr(ts.scint_idx, 1), color: si === 0 ? "#60a5fa" : "#fbbf24", dash: [4, 3] });
        } else {
          series.push({ name: sl + " Scint", x: xs, y: scaleArr(ts.scint_idx, 1), color: baseCol, dash: [] });
        }
        series.push({ name: sl + " Curl/Div", x: xs, y: scaleArr(ts.curl_ratio, 1), color: si === 0 ? "#059669" : "#dc2626", dash: [6, 3] });
        series.push({ name: sl + " Spider LWE", x: xs, y: scaleArr(ts.lwe_metric, 1), color: si === 0 ? "#7c3aed" : "#0891b2", dash: [2, 3] });
      }
    });

    if (domainMode === "fft") {
      var fSer = [], fx0 = Infinity, fx1 = -Infinity, fy0 = Infinity, fy1 = -Infinity;
      series.forEach(function(s) {
        var r = computePSD(s.x, s.y);
        if (!r) return;
        fSer.push({ name: s.name, x: r.x, y: r.y, color: s.color, dash: s.dash });
        for (var i = 0; i < r.x.length; i++) {
          if (r.x[i] < fx0) fx0 = r.x[i]; if (r.x[i] > fx1) fx1 = r.x[i];
          if (r.y[i] < fy0) fy0 = r.y[i]; if (r.y[i] > fy1) fy1 = r.y[i];
        }
      });
      if (!isFinite(fx0)) { fx0 = 0; fx1 = 1; fy0 = -4; fy1 = 1; }
      return {
        title: title + " — Temporal PSD (Hann FFT)",
        yLabel: "log10 PSD",
        refZero: false, isLog: true, isLogX: true,
        xmin: fx0, xmax: fx1, ymin: fy0 - 0.3, ymax: fy1 + 0.3,
        series: fSer
      };
    }

    var xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    series.forEach(function(s) {
      for (var i = 0; i < s.x.length; i++) {
        var xv = s.x[i];
        if (isFinite(xv)) { if (xv < xmin) xmin = xv; if (xv > xmax) xmax = xv; }
      }
    });
    if (!isFinite(xmin)) { xmin = 0; xmax = 1; }
    if (zoomRange) {
      xmin = Math.max(xmin, zoomRange.xmin);
      xmax = Math.min(xmax, zoomRange.xmax);
    }
    series.forEach(function(s) {
      for (var i = 0; i < s.x.length; i++) {
        if (s.x[i] < xmin || s.x[i] > xmax) continue;
        var yv = s.y[i];
        if (isFinite(yv)) { if (yv < ymin) ymin = yv; if (yv > ymax) ymax = yv; }
      }
    });
    if (!isFinite(ymin)) { ymin = -1; ymax = 1; }
    if (refZero) { ymin = Math.min(ymin, 0); ymax = Math.max(ymax, 0); }
    var padY = (ymax - ymin) * 0.12 || 0.05;
    return {
      title: title + (smoothWin > 1 ? (" (" + smoothWin + "-pt MA)") : ""),
      yLabel: yLabel, refZero: refZero, isLog: false, isLogX: false,
      xmin: xmin, xmax: xmax, ymin: ymin - padY, ymax: ymax + padY,
      series: series
    };
  }

  function renderLegend(spec) {
    if (!legendEl) return;
    var items = spec.series.map(function(s) {
      var st = s.dash && s.dash.length ? (s.dash[0] <= 2 ? "dotted" : "dashed") : "solid";
      var m = spec.isLogX ? NaN : meanOf(s.y, s.x, zoomRange);
      var stat = isFinite(m) ? (' <span class="muted">(mean ' + m.toFixed(3) + ")</span>") : "";
      return '<span class="opt-legend-item">' +
        '<span class="opt-legend-swatch" style="border-top-style:' + st + ";border-top-color:" + s.color + ';"></span>' +
        s.name + stat + "</span>";
    });
    legendEl.innerHTML = '<div class="opt-legend-items">' + items.join("") + "</div>";
  }

  function draw(brushPx) {
    if (resetBtn) resetBtn.classList.toggle("hidden", !zoomRange);
    if (domainGrp) {
      domainGrp.querySelectorAll("[data-pyr-domain]").forEach(function(b) {
        b.classList.toggle("active", b.getAttribute("data-pyr-domain") === domainMode);
      });
    }
    if (zoomHint) {
      zoomHint.textContent = zoomRange
        ? ("Zoomed: " + zoomRange.xmin.toFixed(2) + " .. " + zoomRange.xmax.toFixed(2) + " s (double-click to reset)")
        : (domainMode === "fft" ? "Temporal PSD (Hann FFT on visible window)" : "Drag to zoom X · Double-click to reset");
    }

    var spec = buildSeries();
    lastPlot = spec;
    renderLegend(spec);

    var dpr = window.devicePixelRatio || 1;
    var w = canvas.clientWidth || 760;
    var h = 320;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var isDark = document.documentElement.getAttribute("data-theme") === "dark" ||
      (!document.documentElement.getAttribute("data-theme") && window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);
    var bgCol = isDark ? "#0f172a" : "#ffffff";
    var gridCol = isDark ? "#253349" : "#e2e8f0";
    var textCol = isDark ? "#cbd5e1" : "#475569";
    var titleCol = isDark ? "#f1f5f9" : "#0f172a";
    ctx.fillStyle = bgCol;
    ctx.fillRect(0, 0, w, h);

    var pad = { l: 64, r: 20, t: 28, b: 36 };
    var pw = Math.max(80, w - pad.l - pad.r);
    var ph = Math.max(80, h - pad.t - pad.b);
    var spanX = Math.max(spec.xmax - spec.xmin, 1e-9);
    var spanY = Math.max(spec.ymax - spec.ymin, 1e-9);

    ctx.strokeStyle = gridCol;
    ctx.fillStyle = textCol;
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (var gi = 0; gi <= 4; gi++) {
      var gy = pad.t + (ph * gi) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
      var yv = spec.ymax - (spanY * gi) / 4;
      var yLbl = spec.isLog ? ("1e" + yv.toFixed(1)) : (Math.abs(yv) >= 10 ? yv.toFixed(1) : yv.toFixed(3));
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(yLbl, pad.l - 6, gy);
    }

    if (spec.refZero && spec.ymin < 0 && spec.ymax > 0) {
      var zy = pad.t + (1 - (0 - spec.ymin) / spanY) * ph;
      ctx.strokeStyle = isDark ? "#64748b" : "#94a3b8";
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(pad.l, zy); ctx.lineTo(pad.l + pw, zy); ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (var xi = 0; xi <= 5; xi++) {
      var gx = pad.l + (pw * xi) / 5;
      var xv = spec.xmin + (spanX * xi) / 5;
      var xLbl = spec.isLogX ? Math.pow(10, xv).toFixed(1) : xv.toFixed(2);
      ctx.fillText(xLbl, gx, pad.t + ph + 6);
    }
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillText(spec.isLogX ? "Frequency [Hz]" : "Physical Time [s]", pad.l + pw / 2, h - 13);
    ctx.textAlign = "left";
    ctx.font = "600 12px system-ui, sans-serif";
    ctx.fillStyle = titleCol;
    ctx.fillText(spec.title, pad.l, 7);

    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();
    spec.series.forEach(function(s) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      var started = false;
      for (var i = 0; i < s.x.length; i++) {
        var xv = s.x[i], yv = s.y[i];
        if (!isFinite(xv) || !isFinite(yv)) { started = false; continue; }
        if (xv < spec.xmin - spanX * 0.05 || xv > spec.xmax + spanX * 0.05) continue;
        var px = pad.l + ((xv - spec.xmin) / spanX) * pw;
        var py = pad.t + (1 - (yv - spec.ymin) / spanY) * ph;
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    });
    ctx.setLineDash([]);

    if (hoverX !== null && isFinite(hoverX) && hoverX >= spec.xmin && hoverX <= spec.xmax) {
      var cx = pad.l + ((hoverX - spec.xmin) / spanX) * pw;
      ctx.strokeStyle = isDark ? "rgba(148,163,184,0.65)" : "rgba(51,65,85,0.55)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);
      spec.series.forEach(function(s) {
        var yv = interp(s.x, s.y, hoverX);
        if (!isFinite(yv)) return;
        var py = pad.t + (1 - (yv - spec.ymin) / spanY) * ph;
        ctx.fillStyle = s.color;
        ctx.beginPath(); ctx.arc(cx, py, 3.5, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = bgCol; ctx.lineWidth = 1.4; ctx.stroke();
      });
    }

    if (brushPx) {
      var bx0 = Math.max(pad.l, Math.min(brushPx.x0, brushPx.x1));
      var bx1 = Math.min(pad.l + pw, Math.max(brushPx.x0, brushPx.x1));
      if (bx1 - bx0 > 2) {
        ctx.fillStyle = isDark ? "rgba(96,165,250,0.20)" : "rgba(37,99,235,0.14)";
        ctx.fillRect(bx0, pad.t, bx1 - bx0, ph);
        ctx.strokeStyle = isDark ? "#60a5fa" : "#2563eb";
        ctx.lineWidth = 1.2;
        ctx.strokeRect(bx0, pad.t, bx1 - bx0, ph);
      }
    }
    ctx.restore();
    spec.pad = pad; spec.pw = pw; spec.ph = ph;
  }

  tabBtns.forEach(function(b) {
    b.addEventListener("click", function() {
      activeTab = b.getAttribute("data-pyr-tab");
      tabBtns.forEach(function(x) { x.classList.toggle("active", x === b); });
      draw();
    });
  });
  stgBtns.forEach(function(b) {
    b.addEventListener("click", function() {
      activeStg = b.getAttribute("data-pyr-stg");
      stgBtns.forEach(function(x) { x.classList.toggle("active", x === b); });
      draw();
    });
  });
  if (smoothSel) smoothSel.addEventListener("change", function() { smoothWin = parseInt(smoothSel.value, 10) || 1; draw(); });
  if (domainGrp) {
    domainGrp.querySelectorAll("[data-pyr-domain]").forEach(function(b) {
      b.addEventListener("click", function() { domainMode = b.getAttribute("data-pyr-domain") || "time"; hoverX = null; draw(); });
    });
  }
  if (resetBtn) resetBtn.addEventListener("click", function() { zoomRange = null; draw(); });

  canvas.addEventListener("mousedown", function(ev) {
    if (ev.button !== 0 || !lastPlot || lastPlot.isLogX) return;
    var rect = canvas.getBoundingClientRect();
    var mx = ev.clientX - rect.left;
    if (mx < lastPlot.pad.l || mx > lastPlot.pad.l + lastPlot.pw) return;
    dragState = { startPx: mx, curPx: mx };
  });
  window.addEventListener("mouseup", function() {
    if (!dragState || !lastPlot) return;
    var st = dragState; dragState = null;
    if (Math.abs(st.curPx - st.startPx) >= 12 && !lastPlot.isLogX) {
      var x0 = lastPlot.xmin + ((Math.min(st.startPx, st.curPx) - lastPlot.pad.l) / lastPlot.pw) * (lastPlot.xmax - lastPlot.xmin);
      var x1 = lastPlot.xmin + ((Math.max(st.startPx, st.curPx) - lastPlot.pad.l) / lastPlot.pw) * (lastPlot.xmax - lastPlot.xmin);
      if (x1 > x0 + 1e-6) zoomRange = { xmin: x0, xmax: x1 };
    }
    draw();
  });
  canvas.addEventListener("dblclick", function() { if (zoomRange) { zoomRange = null; draw(); } });

  canvas.addEventListener("mousemove", function(ev) {
    if (!lastPlot || !lastPlot.series.length) return;
    var rect = canvas.getBoundingClientRect();
    var mx = ev.clientX - rect.left;
    if (dragState) {
      dragState.curPx = mx;
      draw({ x0: dragState.startPx, x1: mx });
      if (tip) tip.style.display = "none";
      return;
    }
    var pad = lastPlot.pad;
    if (mx < pad.l || mx > pad.l + lastPlot.pw) {
      hoverX = null; if (tip) tip.style.display = "none"; draw(); return;
    }
    hoverX = lastPlot.xmin + ((mx - pad.l) / lastPlot.pw) * (lastPlot.xmax - lastPlot.xmin);
    draw();
    if (!tip) return;
    var hdr = lastPlot.isLogX ? ("f = " + Math.pow(10, hoverX).toFixed(2) + " Hz") : ("t = " + hoverX.toFixed(3) + " s");
    var lines = ["<strong>" + hdr + "</strong>"];
    lastPlot.series.forEach(function(s) {
      var yv = interp(s.x, s.y, hoverX);
      if (isFinite(yv)) {
        var fmt = lastPlot.isLog ? Math.pow(10, yv).toExponential(2) : yv.toFixed(4);
        lines.push('<span style="color:' + s.color + '">&#9632;</span> ' + s.name + ": <code>" + fmt + "</code>");
      }
    });
    tip.innerHTML = lines.join("<br>");
    tip.style.display = "block";
    tip.style.left = (mx > rect.width * 0.62 ? Math.max(8, mx - tip.offsetWidth - 14) : Math.min(rect.width - 210, mx + 14)) + "px";
    tip.style.top = "14px";
  });
  canvas.addEventListener("mouseleave", function() {
    if (dragState) return;
    hoverX = null; if (tip) tip.style.display = "none"; draw();
  });

  if (pngBtn) {
    pngBtn.addEventListener("click", function() {
      var a = document.createElement("a");
      a.download = "pyrwfs_" + activeTab + "_" + domainMode + ".png";
      a.href = canvas.toDataURL("image/png");
      a.click();
    });
  }
  if (csvBtn) {
    csvBtn.addEventListener("click", function() {
      if (!lastPlot || !lastPlot.series.length) return;
      var s0 = lastPlot.series[0];
      var hdr = [lastPlot.isLogX ? "freq_hz" : "t_phys_s"].concat(lastPlot.series.map(function(s) { return s.name.replace(/,/g, ""); }));
      var rows = [hdr.join(",")];
      for (var i = 0; i < s0.x.length; i++) {
        var xv = s0.x[i];
        if (xv < lastPlot.xmin || xv > lastPlot.xmax) continue;
        var cols = [(lastPlot.isLogX ? Math.pow(10, xv) : xv).toPrecision(6)];
        lastPlot.series.forEach(function(s) {
          var v = interp(s.x, s.y, xv);
          if (lastPlot.isLog && isFinite(v)) v = Math.pow(10, v);
          cols.push(isFinite(v) ? v.toPrecision(6) : "");
        });
        rows.push(cols.join(","));
      }
      var blob = new Blob([rows.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
      var u = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.download = "pyrwfs_" + activeTab + "_" + domainMode + ".csv";
      a.href = u; a.click();
      setTimeout(function() { URL.revokeObjectURL(u); }, 1000);
    });
  }

  window.addEventListener("resize", function() { draw(); });
  window.addEventListener("cacao:themechange", function() { draw(); });
  var obs = new MutationObserver(function() { draw(); });
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  draw();
})();
