/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */
/* Interactive Optical, Perturbation, LLOWFS, Linked-Strip, FFT/PSD & Baseline Explorer. */

(function() {
  var dataEl = document.getElementById("optical-explorer-data");
  if (!dataEl) return;
  var payload = {};
  try { payload = JSON.parse(dataEl.textContent || "{}"); } catch (e) { return; }

  var canvas = document.getElementById("opt-canvas");
  var singleWrap = document.getElementById("opt-single-wrap");
  var stripWrap = document.getElementById("opt-strip-wrap");
  var tip = document.getElementById("opt-tooltip");
  var ctrlBar = document.getElementById("opt-controls");
  var ctrlWrap = document.getElementById("opt-controls-wrap");
  var legendEl = document.getElementById("opt-legend");
  var smoothSel = document.getElementById("opt-smooth-sel");
  var domainGrp = document.getElementById("opt-domain-grp");
  var baseSel = document.getElementById("opt-baseline-sel");
  var resetZoomBtn = document.getElementById("opt-reset-zoom");
  var pngBtn = document.getElementById("opt-export-png");
  var csvBtn = document.getElementById("opt-export-csv");
  var zoomHint = document.getElementById("opt-zoom-hint");
  if (!canvas || !canvas.getContext) return;

  var tabBtns = Array.from(document.querySelectorAll("[data-opt-tab]"));
  var activeTab = tabBtns[0] ? tabBtns[0].getAttribute("data-opt-tab") : "wfe";
  var domainMode = "time"; // "time" | "fft"
  var smoothWin = 1;
  var baselineKey = "none"; // "none" | "default" | "stage1"
  var zoomRange = null; // { xmin, xmax } | null
  var hoverXVal = null;
  var dragState = null; // { startPx, curPx, plot }
  var lastPlot = null;
  var stripPlots = [];
  var baseLoading = false;

  function isDarkMode() {
    var attr = document.documentElement.getAttribute("data-theme");
    if (attr === "dark") return true;
    if (attr === "light") return false;
    return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  }

  function themeCols() {
    var dark = isDarkMode();
    return {
      dark: dark,
      bg: dark ? "#0f172a" : "#ffffff",
      grid: dark ? "#253349" : "#e2e8f0",
      axis: dark ? "#64748b" : "#94a3b8",
      text: dark ? "#cbd5e1" : "#475569",
      title: dark ? "#f1f5f9" : "#0f172a",
      cross: dark ? "rgba(148,163,184,0.65)" : "rgba(51,65,85,0.55)",
      brushFill: dark ? "rgba(96,165,250,0.20)" : "rgba(37,99,235,0.14)",
      brushStroke: dark ? "#60a5fa" : "#2563eb"
    };
  }

  function meanOf(arr, xs, zRange) {
    if (!arr || !arr.length) return NaN;
    var s = 0, n = 0;
    for (var i = 0; i < arr.length; i++) {
      if (zRange && xs && (xs[i] < zRange.xmin || xs[i] > zRange.xmax)) continue;
      if (isFinite(arr[i])) { s += arr[i]; n++; }
    }
    return n ? (s / n) : NaN;
  }

  function smoothArray(arr, win) {
    if (!arr || !arr.length || win <= 1) return arr || [];
    var half = Math.floor(win / 2);
    var out = new Array(arr.length);
    for (var i = 0; i < arr.length; i++) {
      var s = 0, c = 0;
      var lo = Math.max(0, i - half);
      var hi = Math.min(arr.length - 1, i + half);
      for (var j = lo; j <= hi; j++) {
        if (isFinite(arr[j])) { s += arr[j]; c++; }
      }
      out[i] = c ? (s / c) : NaN;
    }
    return out;
  }

  function interpVal(xs, ys, targetX) {
    if (!xs || !ys || !xs.length) return NaN;
    if (targetX < xs[0] || targetX > xs[xs.length - 1]) return NaN;
    var lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) {
      var mid = (lo + hi) >> 1;
      if (xs[mid] <= targetX) lo = mid;
      else hi = mid;
    }
    var dx = xs[hi] - xs[lo];
    if (dx <= 1e-12) return ys[lo];
    var a = (targetX - xs[lo]) / dx;
    return ys[lo] * (1 - a) + ys[hi] * a;
  }

  /* --- Radix-2 Cooley-Tukey FFT & One-Sided Hann-Windowed PSD --- */
  function fftRadix2(re, im) {
    var n = re.length;
    var j = 0;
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
      for (var start = 0; start < n; start += len) {
        var wr = 1, wi = 0;
        var half = len >> 1;
        for (var k = 0; k < half; k++) {
          var u = start + k, v = u + half;
          var vr = re[v] * wr - im[v] * wi;
          var vi = re[v] * wi + im[v] * wr;
          re[v] = re[u] - vr;
          im[v] = im[u] - vi;
          re[u] += vr;
          im[u] += vi;
          var nwr = wr * wlr - wi * wli;
          wi = wr * wli + wi * wlr;
          wr = nwr;
        }
      }
    }
  }

  function computePSD(xs, ys, zRange) {
    if (!xs || !ys || xs.length < 8) return null;
    var tx = [], ty = [];
    for (var i = 0; i < xs.length; i++) {
      if (zRange && (xs[i] < zRange.xmin || xs[i] > zRange.xmax)) continue;
      if (isFinite(xs[i]) && isFinite(ys[i])) { tx.push(xs[i]); ty.push(ys[i]); }
    }
    if (tx.length < 8) return null;
    var t0 = tx[0], t1 = tx[tx.length - 1];
    var dur = t1 - t0;
    if (dur <= 1e-6) return null;
    var N = 16;
    while (N * 2 <= tx.length && N < 512) N *= 2;
    var dt = dur / (N - 1);
    var fs = 1.0 / dt;
    var re = new Array(N), im = new Array(N);
    var mean = 0;
    for (var k = 0; k < N; k++) {
      re[k] = interpVal(tx, ty, t0 + k * dt);
      if (!isFinite(re[k])) re[k] = 0;
      mean += re[k];
      im[k] = 0;
    }
    mean /= N;
    var winNorm = 0;
    for (var w = 0; w < N; w++) {
      var hw = 0.5 * (1 - Math.cos((2 * Math.PI * w) / (N - 1)));
      re[w] = (re[w] - mean) * hw;
      winNorm += hw * hw;
    }
    fftRadix2(re, im);
    var freqs = [], logF = [], psd = [], logP = [];
    var half = N >> 1;
    for (var b = 1; b <= half; b++) {
      var f = (b * fs) / N;
      var mag2 = re[b] * re[b] + im[b] * im[b];
      var scale = (b === half ? 1.0 : 2.0) / Math.max(fs * winNorm, 1e-12);
      var p = Math.max(mag2 * scale, 1e-14);
      freqs.push(f);
      logF.push(Math.log10(f));
      psd.push(p);
      logP.push(Math.log10(p));
    }
    return { freqs: freqs, logF: logF, psd: psd, logP: logP };
  }

  function ensureBaselineRefs(cb) {
    if (window.CACAO_BASELINE_REFS) { if (cb) cb(); return; }
    if (baseLoading) return;
    baseLoading = true;
    var relRoot = (document.documentElement.getAttribute("data-rel-root") || "..").replace(/\/$/, "");
    var sc = document.createElement("script");
    sc.src = relRoot + "/assets/js/baseline-refs.js";
    sc.async = true;
    sc.onload = function() { baseLoading = false; if (cb) cb(); };
    sc.onerror = function() { baseLoading = false; window.CACAO_BASELINE_REFS = {}; if (cb) cb(); };
    document.head.appendChild(sc);
  }

  function getBaselineRef() {
    if (baselineKey === "none" || !window.CACAO_BASELINE_REFS) return null;
    var ref = window.CACAO_BASELINE_REFS[baselineKey];
    if (!ref) return null;
    var curSlug = document.body.getAttribute("data-slug") || "";
    if (ref.slug && curSlug && ref.slug === curSlug) return null;
    return ref;
  }

  function isTimeTab(tab) {
    return tab === "wfe" || tab === "strehl" || tab === "perturb" || tab === "lowfs" || tab === "strip";
  }

  function renderLegend(series, noteHtml) {
    if (!legendEl) return;
    var items = [];
    series.forEach(function(s) {
      if (!s.on) return;
      var style = s.dashStyle || (s.dash && s.dash.length ? (s.dash[0] <= 2 ? "dotted" : "dashed") : "solid");
      var stat = s.statLabel ? (' <span class="muted">(' + s.statLabel + ")</span>") : "";
      items.push(
        '<span class="opt-legend-item">' +
          '<span class="opt-legend-swatch" style="border-top-style:' + style + ";border-top-color:" + s.color + ';"></span>' +
          s.name + stat +
        "</span>"
      );
    });
    if (!items.length && !noteHtml) { legendEl.innerHTML = ""; return; }
    legendEl.innerHTML =
      '<div class="opt-legend-items">' + items.join("") + "</div>" +
      (noteHtml ? ('<div class="opt-legend-note">' + noteHtml + "</div>") : "");
  }

  function drawLineCanvas(targetCanvas, spec, heightPx, hXVal, brushPx) {
    var dpr = window.devicePixelRatio || 1;
    var w = targetCanvas.clientWidth || 760;
    var h = heightPx || 320;
    targetCanvas.width = Math.round(w * dpr);
    targetCanvas.height = Math.round(h * dpr);
    var ctx = targetCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var tc = themeCols();
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    var pad = spec.pad || { l: 60, r: 22, t: 26, b: 36 };
    var pw = Math.max(80, w - pad.l - pad.r);
    var ph = Math.max(60, h - pad.t - pad.b);
    var xmin = spec.xmin, xmax = spec.xmax;
    var ymin = spec.ymin, ymax = spec.ymax;
    var spanX = Math.max(xmax - xmin, 1e-9);
    var spanY = Math.max(ymax - ymin, 1e-9);

    /* Grid lines & Y ticks */
    ctx.strokeStyle = tc.grid;
    ctx.fillStyle = tc.text;
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.setLineDash([]);
    var nY = h < 190 ? 3 : 4;
    for (var gi = 0; gi <= nY; gi++) {
      var gy = pad.t + (ph * gi) / nY;
      ctx.beginPath();
      ctx.moveTo(pad.l, gy);
      ctx.lineTo(pad.l + pw, gy);
      ctx.stroke();
      var yv = ymax - (spanY * gi) / nY;
      var yLbl;
      if (spec.isLogNm) {
        var lin = Math.pow(10, yv);
        yLbl = lin >= 100 ? lin.toFixed(0) : (lin >= 10 ? lin.toFixed(1) : lin.toFixed(2));
      } else if (spec.isLog) {
        yLbl = "1e" + yv.toFixed(1);
      } else {
        yLbl = Math.abs(yv) >= 100 ? yv.toFixed(0) : (Math.abs(yv) >= 10 ? yv.toFixed(1) : yv.toFixed(2));
      }
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(yLbl, pad.l - 6, gy);
    }

    /* X ticks */
    var nX = 5;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (var xi = 0; xi <= nX; xi++) {
      var gx = pad.l + (pw * xi) / nX;
      var xv = xmin + (spanX * xi) / nX;
      var xLbl;
      if (spec.isLogX) {
        var fv = Math.pow(10, xv);
        xLbl = fv >= 100 ? fv.toFixed(0) : (fv >= 10 ? fv.toFixed(1) : (fv >= 1 ? fv.toFixed(2) : fv.toFixed(3)));
      } else {
        xLbl = xv.toFixed(spec.xDec != null ? spec.xDec : 1);
      }
      ctx.fillText(xLbl, gx, pad.t + ph + 6);
    }
    ctx.font = "11px system-ui, -apple-system, sans-serif";
    ctx.fillStyle = tc.text;
    ctx.textAlign = "center";
    if (spec.xLabel) ctx.fillText(spec.xLabel, pad.l + pw / 2, h - 13);
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.font = "600 12px system-ui, -apple-system, sans-serif";
    ctx.fillStyle = tc.title;
    ctx.fillText(spec.title || "", pad.l, 7);

    /* Event vertical markers (petal inject, peak wind gust) */
    if (spec.events && spec.events.length && !spec.isLogX) {
      spec.events.forEach(function(ev) {
        if (ev.t < xmin || ev.t > xmax) return;
        var ex = pad.l + ((ev.t - xmin) / spanX) * pw;
        ctx.save();
        ctx.strokeStyle = ev.kind === "petal" ? "rgba(234,88,12,0.72)" : "rgba(147,51,234,0.65)";
        ctx.lineWidth = 1.3;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(ex, pad.t);
        ctx.lineTo(ex, pad.t + ph);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = "10px system-ui, sans-serif";
        ctx.fillStyle = ev.kind === "petal" ? "#ea580c" : "#a855f7";
        ctx.textAlign = ex > pad.l + pw - 95 ? "right" : "left";
        ctx.fillText(ev.label, ex + (ex > pad.l + pw - 95 ? -4 : 4), pad.t + 3);
        ctx.restore();
      });
    }

    /* Clip plot region and draw curves */
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, pw, ph);
    ctx.clip();

    spec.series.forEach(function(ser) {
      if (!ser.on) return;
      var sxs = ser.x || spec.x;
      if (!sxs || !ser.y) return;
      ctx.strokeStyle = ser.color;
      ctx.lineWidth = ser.width || 2;
      ctx.setLineDash(ser.dash || []);
      ctx.beginPath();
      var started = false;
      for (var i = 0; i < sxs.length; i++) {
        if (sxs[i] < xmin - spanX * 0.05 || sxs[i] > xmax + spanX * 0.05) continue;
        var yRaw = ser.y[i];
        if (yRaw === null || yRaw === undefined || !isFinite(yRaw)) { started = false; continue; }
        var yPlot = spec.isLogNm ? Math.log10(Math.max(yRaw, 1.0)) : yRaw;
        var px = pad.l + ((sxs[i] - xmin) / spanX) * pw;
        var py = pad.t + (1 - (yPlot - ymin) / spanY) * ph;
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    });
    ctx.setLineDash([]);

    /* Hover crosshair & highlight dots */
    if (hXVal !== null && isFinite(hXVal) && hXVal >= xmin && hXVal <= xmax) {
      var cx = pad.l + ((hXVal - xmin) / spanX) * pw;
      ctx.strokeStyle = tc.cross;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, pad.t);
      ctx.lineTo(cx, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);
      spec.series.forEach(function(ser) {
        if (!ser.on) return;
        var sxs = ser.x || spec.x;
        var yv = interpVal(sxs, ser.y, hXVal);
        if (!isFinite(yv)) return;
        var yPlot = spec.isLogNm ? Math.log10(Math.max(yv, 1.0)) : yv;
        var py = pad.t + (1 - (yPlot - ymin) / spanY) * ph;
        ctx.fillStyle = ser.color;
        ctx.beginPath();
        ctx.arc(cx, py, 3.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = tc.bg;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      });
    }

    /* Drag-zoom brush overlay */
    if (brushPx) {
      var bx0 = Math.max(pad.l, Math.min(brushPx.x0, brushPx.x1));
      var bx1 = Math.min(pad.l + pw, Math.max(brushPx.x0, brushPx.x1));
      if (bx1 - bx0 > 2) {
        ctx.fillStyle = tc.brushFill;
        ctx.fillRect(bx0, pad.t, bx1 - bx0, ph);
        ctx.strokeStyle = tc.brushStroke;
        ctx.lineWidth = 1.2;
        ctx.strokeRect(bx0, pad.t, bx1 - bx0, ph);
      }
    }
    ctx.restore();

    spec.pad = pad;
    spec.pw = pw;
    spec.ph = ph;
    spec.w = w;
    spec.h = h;
  }

  function applyZoomAndRange(spec, forceYMin, forceYMax) {
    var xs = spec.x || [];
    var fullMin = xs.length ? xs[0] : 0;
    var fullMax = xs.length ? xs[xs.length - 1] : 1;
    var xmin = (zoomRange && !spec.isLogX) ? Math.max(fullMin, zoomRange.xmin) : fullMin;
    var xmax = (zoomRange && !spec.isLogX) ? Math.min(fullMax, zoomRange.xmax) : fullMax;
    if (xmax <= xmin + 1e-9) { xmin = fullMin; xmax = fullMax; }
    spec.xmin = xmin;
    spec.xmax = xmax;

    if (forceYMin !== undefined && forceYMax !== undefined) {
      spec.ymin = forceYMin;
      spec.ymax = forceYMax;
      return;
    }
    var vals = [];
    spec.series.forEach(function(ser) {
      if (!ser.on) return;
      var sxs = ser.x || xs;
      for (var i = 0; i < sxs.length; i++) {
        if (sxs[i] < xmin || sxs[i] > xmax) continue;
        var yv = ser.y[i];
        if (isFinite(yv)) vals.push(yv);
      }
    });
    if (!vals.length) { spec.ymin = 0; spec.ymax = 1; return; }
    if (spec.isLogNm) {
      var minP = Math.max(1.0, Math.min.apply(null, vals));
      var maxP = Math.max(minP * 2.0, Math.max.apply(null, vals));
      spec.ymin = Math.log10(minP * 0.85);
      spec.ymax = Math.log10(maxP * 1.15);
    } else {
      var lo = Math.min.apply(null, vals);
      var hi = Math.max.apply(null, vals);
      if (spec.zeroBase) lo = Math.min(0, lo);
      var margin = (hi - lo) * 0.10 || 1.0;
      spec.ymin = spec.zeroBase ? Math.max(0, lo - margin * 0.3) : (lo - margin);
      spec.ymax = hi + margin;
      if (spec.ymax <= spec.ymin + 1e-6) spec.ymax = spec.ymin + 1;
    }
  }

  function transformToFFT(spec) {
    var fftSeries = [];
    var fMin = Infinity, fMax = -Infinity, pMin = Infinity, pMax = -Infinity;
    spec.series.forEach(function(ser) {
      if (!ser.on) return;
      var sxs = ser.x || spec.x;
      var res = computePSD(sxs, ser.y, zoomRange);
      if (!res) return;
      fftSeries.push({
        name: ser.name,
        x: res.logF,
        y: res.logP,
        freqs: res.freqs,
        psd: res.psd,
        color: ser.color,
        dash: ser.dash || [],
        width: ser.width || 2,
        on: true
      });
      for (var i = 0; i < res.logF.length; i++) {
        if (res.logF[i] < fMin) fMin = res.logF[i];
        if (res.logF[i] > fMax) fMax = res.logF[i];
        if (res.logP[i] < pMin) pMin = res.logP[i];
        if (res.logP[i] > pMax) pMax = res.logP[i];
      }
    });
    if (!fftSeries.length) {
      return {
        title: (spec.title || "") + " — Temporal PSD (need >= 8 samples)",
        xLabel: "Frequency [Hz]",
        x: [0, 1],
        xmin: 0, xmax: 1, ymin: -4, ymax: 2,
        isLog: true, isLogX: true,
        series: []
      };
    }
    return {
      title: (spec.title || "") + " — Temporal PSD (Hann FFT, log-log)",
      xLabel: "Frequency [Hz]",
      x: fftSeries[0].x,
      xmin: fMin,
      xmax: fMax,
      ymin: Math.floor(pMin * 2) / 2 - 0.3,
      ymax: Math.ceil(pMax * 2) / 2 + 0.3,
      isLog: true,
      isLogX: true,
      series: fftSeries
    };
  }

  function buildWfeSpec(skipControls) {
    var wf = payload.wf_timeseries;
    var x = wf.t_phys_s || [];
    var hasCtrl = !!(wf.rms_stg1_in_nm && wf.rms_stg1_out_nm && wf.rms_stg1_in_nm.length === x.length);
    var meta = wf.ctrl_meta || {};
    var m1Tag = meta.stg1_modes ? (" " + meta.stg1_modes + "m") : "";
    var mfTag = meta.final_modes ? (" " + meta.final_modes + "m") : "";

    if (!skipControls && ctrlBar) {
      var ctrlHtml =
        '<label><input type="checkbox" id="tr-raw"' + (hasCtrl ? "" : " checked") + '> Raw WFE</label> ' +
        '<label><input type="checkbox" id="tr-s1" checked> Stage-1 WFE</label> ' +
        '<label><input type="checkbox" id="tr-fin" checked> Final WFE</label>';
      if (hasCtrl) {
        ctrlHtml +=
          '<span class="opt-ctrl-sep"></span>' +
          '<label title="Total pupil RMS WFE (solid)"><input type="checkbox" id="tr-tot" checked> Total</label> ' +
          '<label title="Component within controlled AO modes (dashed)"><input type="checkbox" id="tr-in" checked> Within Ctrl Modes</label> ' +
          '<label title="Component outside controlled AO modes / fitting error (dotted)"><input type="checkbox" id="tr-out" checked> Outside Ctrl Modes</label>';
      }
      ctrlHtml += '<span class="opt-ctrl-sep"></span><label><input type="checkbox" id="tr-logy"> Log Y</label>';
      ctrlBar.innerHTML = ctrlHtml;
    }

    var pOn = skipControls
      ? { raw: false, s1: true, fin: true }
      : {
          raw: !!(document.getElementById("tr-raw") && document.getElementById("tr-raw").checked),
          s1: !!(document.getElementById("tr-s1") && document.getElementById("tr-s1").checked),
          fin: !!(document.getElementById("tr-fin") && document.getElementById("tr-fin").checked)
        };
    var cOn = skipControls
      ? { tot: true, in: false, out: false }
      : {
          tot: hasCtrl ? !!(document.getElementById("tr-tot") && document.getElementById("tr-tot").checked) : true,
          in: hasCtrl ? !!(document.getElementById("tr-in") && document.getElementById("tr-in").checked) : false,
          out: hasCtrl ? !!(document.getElementById("tr-out") && document.getElementById("tr-out").checked) : false
        };
    var logY = !skipControls && !!(document.getElementById("tr-logy") && document.getElementById("tr-logy").checked);

    function mkStat(arr, totArr) {
      var m = meanOf(arr, x, zoomRange);
      if (!isFinite(m)) return "";
      var s = m >= 100 ? (m.toFixed(0) + " nm") : (m.toFixed(1) + " nm");
      if (totArr && totArr.length === arr.length) {
        var mt = meanOf(totArr, x, zoomRange);
        if (isFinite(mt) && mt > 1e-6) {
          s += ", " + Math.min(100, Math.max(0, (m * m) / (mt * mt) * 100)).toFixed(0) + "% var";
        }
      }
      return s;
    }

    var sm = function(a) { return smoothArray(a || [], smoothWin); };
    var series = [
      { name: "Raw Total", y: sm(wf.rms_raw_nm), color: "#94a3b8", dash: [], width: 2.0,
        statLabel: mkStat(wf.rms_raw_nm), on: pOn.raw && cOn.tot }
    ];
    if (hasCtrl && wf.rms_raw_in_nm && wf.rms_raw_out_nm) {
      series.push(
        { name: "Raw Within" + (mfTag ? " (" + mfTag.trim() + ")" : ""), y: sm(wf.rms_raw_in_nm),
          totRef: wf.rms_raw_nm, color: "#cbd5e1", dash: [7, 4], width: 1.7,
          statLabel: mkStat(wf.rms_raw_in_nm, wf.rms_raw_nm), on: pOn.raw && cOn.in },
        { name: "Raw Outside", y: sm(wf.rms_raw_out_nm), totRef: wf.rms_raw_nm,
          color: "#64748b", dash: [2, 3], width: 1.8,
          statLabel: mkStat(wf.rms_raw_out_nm, wf.rms_raw_nm), on: pOn.raw && cOn.out }
      );
    }
    series.push(
      { name: "Stage-1 Total", y: sm(wf.rms_stg1_nm), color: "#2563eb", dash: [], width: 2.2,
        statLabel: mkStat(wf.rms_stg1_nm), on: pOn.s1 && cOn.tot }
    );
    if (hasCtrl && wf.rms_stg1_in_nm && wf.rms_stg1_out_nm) {
      series.push(
        { name: "Stage-1 Within" + (m1Tag ? " (" + m1Tag.trim() + ")" : ""), y: sm(wf.rms_stg1_in_nm),
          totRef: wf.rms_stg1_nm, color: "#38bdf8", dash: [7, 4], width: 1.9,
          statLabel: mkStat(wf.rms_stg1_in_nm, wf.rms_stg1_nm), on: pOn.s1 && cOn.in },
        { name: "Stage-1 Outside", y: sm(wf.rms_stg1_out_nm), totRef: wf.rms_stg1_nm,
          color: "#a855f7", dash: [2, 3], width: 2.0,
          statLabel: mkStat(wf.rms_stg1_out_nm, wf.rms_stg1_nm), on: pOn.s1 && cOn.out }
      );
    }
    series.push(
      { name: "Final Total", y: sm(wf.rms_final_nm), color: "#059669", dash: [], width: 2.2,
        statLabel: mkStat(wf.rms_final_nm), on: pOn.fin && cOn.tot }
    );
    if (hasCtrl && wf.rms_final_in_nm && wf.rms_final_out_nm) {
      series.push(
        { name: "Final Within" + (mfTag ? " (" + mfTag.trim() + ")" : ""), y: sm(wf.rms_final_in_nm),
          totRef: wf.rms_final_nm, color: "#34d399", dash: [7, 4], width: 1.9,
          statLabel: mkStat(wf.rms_final_in_nm, wf.rms_final_nm), on: pOn.fin && cOn.in },
        { name: "Final Outside", y: sm(wf.rms_final_out_nm), totRef: wf.rms_final_nm,
          color: "#f59e0b", dash: [2, 3], width: 2.0,
          statLabel: mkStat(wf.rms_final_out_nm, wf.rms_final_nm), on: pOn.fin && cOn.out }
      );
    }

    var bref = getBaselineRef();
    if (bref && bref.wf_timeseries && bref.wf_timeseries.rms_final_nm) {
      var bx = bref.wf_timeseries.t_phys_s || [];
      var by = sm(bref.wf_timeseries.rms_final_nm);
      series.push({
        name: bref.label + " Final (" + bref.slug + ")",
        x: bx, y: by,
        color: baselineKey === "default" ? "#f59e0b" : "#0ea5e9",
        dash: [8, 4], width: 2.0, isBaseline: true,
        statLabel: (function() { var m = meanOf(bref.wf_timeseries.rms_final_nm, bx, zoomRange); return isFinite(m) ? m.toFixed(1) + " nm" : ""; })(),
        on: true
      });
    }

    var spec = {
      title: "Wavefront Error [nm]" + (smoothWin > 1 ? (" (" + smoothWin + "-pt MA)") : ""),
      xLabel: "Physical Time [s]",
      unit: " nm",
      x: x,
      series: series,
      xDec: 2,
      isLogNm: logY,
      zeroBase: !logY,
      events: payload.events || []
    };
    applyZoomAndRange(spec);
    return {
      spec: spec,
      note: hasCtrl
        ? "&sigma;&sup2;<sub>tot</sub> = &sigma;&sup2;<sub>in</sub> + &sigma;&sup2;<sub>out</sub> &middot; " +
          (meta.source === "exact_per_frame" ? "exact per-frame pupil projection" : "CMmodesDM projection")
        : ""
    };
  }

  function buildStrehlSpec(skipControls) {
    var sr = payload.strehl_timeseries;
    var x = sr.t_phys_s || [];
    if (!skipControls && ctrlBar) {
      ctrlBar.innerHTML =
        '<label><input type="checkbox" id="sr-h" checked> H Final [%]</label> ' +
        '<label><input type="checkbox" id="sr-v" checked> Vis Final [%]</label> ' +
        '<label><input type="checkbox" id="sr-vs1" checked> Vis Stg1 [%]</label> ' +
        '<label><input type="checkbox" id="sr-hs1"> H Stg1 [%]</label>';
    }
    var onH = skipControls || !!(document.getElementById("sr-h") && document.getElementById("sr-h").checked);
    var onV = skipControls || !!(document.getElementById("sr-v") && document.getElementById("sr-v").checked);
    var onVs1 = skipControls || !!(document.getElementById("sr-vs1") && document.getElementById("sr-vs1").checked);
    var onHs1 = !skipControls && !!(document.getElementById("sr-hs1") && document.getElementById("sr-hs1").checked);

    function pctSm(arr) {
      return smoothArray((arr || []).map(function(v) { return isFinite(v) ? v * 100 : NaN; }), smoothWin);
    }
    function stPct(arr) {
      var m = meanOf(arr, x, zoomRange);
      return isFinite(m) ? (m * 100).toFixed(1) + "%" : "";
    }
    var series = [
      { name: "H Final [%]", y: pctSm(sr.nir_final_inst), color: "#059669", dash: [], width: 2.2, statLabel: stPct(sr.nir_final_inst), on: onH },
      { name: "Vis Final [%]", y: pctSm(sr.vis_final_inst), color: "#2563eb", dash: [], width: 2.2, statLabel: stPct(sr.vis_final_inst), on: onV },
      { name: "Vis Stg1 [%]", y: pctSm(sr.vis_stg1_inst), color: "#d97706", dash: [5, 3], width: 1.9, statLabel: stPct(sr.vis_stg1_inst), on: onVs1 }
    ];
    if (sr.nir_stg1_inst && sr.nir_stg1_inst.length) {
      series.push({
        name: "H Stg1 [%]", y: pctSm(sr.nir_stg1_inst), color: "#8b5cf6", dash: [5, 3], width: 1.9,
        statLabel: stPct(sr.nir_stg1_inst), on: onHs1
      });
    }
    var bref = getBaselineRef();
    if (bref && bref.strehl_timeseries && bref.strehl_timeseries.vis_final_inst) {
      var bx = bref.strehl_timeseries.t_phys_s || [];
      var col = baselineKey === "default" ? "#f59e0b" : "#0ea5e9";
      series.push(
        { name: bref.label + " H Final", x: bx, y: pctSm(bref.strehl_timeseries.nir_final_inst),
          color: col, dash: [8, 4], width: 1.9, isBaseline: true, on: onH },
        { name: bref.label + " Vis Final", x: bx, y: pctSm(bref.strehl_timeseries.vis_final_inst),
          color: col, dash: [3, 3], width: 1.9, isBaseline: true, on: onV }
      );
    }
    var spec = {
      title: "Instantaneous Optical Strehl Ratio [%]" + (smoothWin > 1 ? (" (" + smoothWin + "-pt MA)") : ""),
      xLabel: "Physical Time [s]",
      unit: "%",
      x: x,
      series: series,
      xDec: 2,
      events: payload.events || []
    };
    applyZoomAndRange(spec, 0, 102);
    return { spec: spec, note: "" };
  }

  function buildPerturbSpec(skipControls) {
    var pt = payload.perturb_timeseries;
    var x = pt.t_phys_s || [];
    if (!skipControls && ctrlBar) {
      ctrlBar.innerHTML =
        '<label><input type="checkbox" id="pt-pet" checked> Petaling RMS [nm]</label> ' +
        '<label><input type="checkbox" id="pt-vib" checked> Vibrations [nm]</label> ' +
        '<label><input type="checkbox" id="pt-wind" checked> Wind Scale (&times;100)</label> ' +
        '<label><input type="checkbox" id="pt-burst" checked> Gust Burst (&times;100)</label>';
    }
    var sm = function(a, mult) {
      var m = mult || 1;
      return smoothArray((a || []).map(function(v) { return isFinite(v) ? v * m : NaN; }), smoothWin);
    };
    var onPet = skipControls || !!(document.getElementById("pt-pet") && document.getElementById("pt-pet").checked);
    var onVib = skipControls || !!(document.getElementById("pt-vib") && document.getElementById("pt-vib").checked);
    var onWind = skipControls || !!(document.getElementById("pt-wind") && document.getElementById("pt-wind").checked);
    var onBurst = skipControls || !!(document.getElementById("pt-burst") && document.getElementById("pt-burst").checked);
    var series = [
      { name: "Petaling RMS [nm]", y: sm(pt.petal_rms_nm, 1), color: "#ea580c", dash: [], width: 2.1,
        statLabel: (function(){ var m = meanOf(pt.petal_rms_nm, x, zoomRange); return isFinite(m) ? m.toFixed(0) + " nm" : ""; })(),
        on: onPet && !!(pt.petal_rms_nm && pt.petal_rms_nm.length) },
      { name: "Vibrations RMS [nm]", y: sm(pt.vib_rms_nm, 1), color: "#e11d48", dash: [5, 3], width: 1.9,
        statLabel: (function(){ var m = meanOf(pt.vib_rms_nm, x, zoomRange); return isFinite(m) ? m.toFixed(1) + " nm" : ""; })(),
        on: onVib && !!(pt.vib_rms_nm && pt.vib_rms_nm.length) },
      { name: "Wind Scale [×100]", y: sm(pt.wind_scale, 100), color: "#2563eb", dash: [], width: 1.9,
        statLabel: (function(){ var m = meanOf(pt.wind_scale, x, zoomRange); return isFinite(m) ? m.toFixed(2) + "x" : ""; })(),
        on: onWind && !!(pt.wind_scale && pt.wind_scale.length) },
      { name: "Gust Burst Env [×100]", y: sm(pt.burst_env, 100), color: "#9333ea", dash: [3, 3], width: 1.9,
        statLabel: (function(){ var m = meanOf(pt.burst_env, x, zoomRange); return isFinite(m) ? "mean " + m.toFixed(2) : ""; })(),
        on: onBurst && !!(pt.burst_env && pt.burst_env.length) }
    ];
    var spec = {
      title: "Dynamic Perturbations: Wind, Gust Bursts, Vibrations & Petaling",
      xLabel: "Physical Time [s]",
      x: x,
      series: series,
      xDec: 2,
      zeroBase: true,
      events: payload.events || []
    };
    applyZoomAndRange(spec);
    return { spec: spec, note: "Wind scale & gust envelope scaled &times;100 for shared axis readability" };
  }

  function buildLowfsSpec(skipControls) {
    var lo = payload.lowfs_timeseries;
    var x = lo.t_phys_s || [];
    if (!skipControls && ctrlBar) {
      ctrlBar.innerHTML =
        '<label><input type="checkbox" id="lo-inst" checked> LLOWFS Reflected [%]</label> ' +
        '<label><input type="checkbox" id="lo-lyot" checked> Lyot Transmitted [%]</label> ' +
        '<label><input type="checkbox" id="lo-fpm"> FPM Absorbed [%]</label>';
    }
    var pct = function(a) {
      return smoothArray((a || []).map(function(v) { return isFinite(v) ? v * 100 : NaN; }), smoothWin);
    };
    var onInst = skipControls || !!(document.getElementById("lo-inst") && document.getElementById("lo-inst").checked);
    var onLyot = skipControls || !!(document.getElementById("lo-lyot") && document.getElementById("lo-lyot").checked);
    var onFpm = !skipControls && !!(document.getElementById("lo-fpm") && document.getElementById("lo-fpm").checked);
    var series = [
      { name: "LLOWFS Reflected [%]", y: pct(lo.frac_lowfs_inst), color: "#059669", dash: [], width: 2.1, on: onInst },
      { name: "Lyot Transmitted [%]", y: pct(lo.frac_lyot_trans_inst), color: "#2563eb", dash: [5, 3], width: 1.9, on: onLyot },
      { name: "FPM Absorbed [%]", y: pct(lo.frac_fpm_abs_inst), color: "#d97706", dash: [2, 3], width: 1.9, on: onFpm }
    ];
    var spec = {
      title: "Coronagraph & LLOWFS Flux Partition [%]",
      xLabel: "Physical Time [s]",
      unit: "%",
      x: x,
      series: series,
      xDec: 2,
      zeroBase: true,
      events: payload.events || []
    };
    applyZoomAndRange(spec);
    return { spec: spec, note: "" };
  }

  function renderStripView() {
    if (!stripWrap) return;
    singleWrap.classList.add("hidden");
    stripWrap.classList.remove("hidden");
    if (ctrlBar) {
      ctrlBar.innerHTML =
        '<span class="muted">Synchronized multi-track view: drag any track to zoom all tracks together; hover to align cause &amp; effect across WFE, Strehl, Perturbations &amp; LLOWFS.</span>';
    }
    var tracks = [];
    if (payload.wf_timeseries) tracks.push({ key: "wfe", built: buildWfeSpec(true).spec });
    if (payload.strehl_timeseries) tracks.push({ key: "strehl", built: buildStrehlSpec(true).spec });
    if (payload.perturb_timeseries) tracks.push({ key: "perturb", built: buildPerturbSpec(true).spec });
    if (payload.lowfs_timeseries) tracks.push({ key: "lowfs", built: buildLowfsSpec(true).spec });

    /* Align global X domain across all tracks */
    var gMin = Infinity, gMax = -Infinity;
    tracks.forEach(function(tr) {
      var xs = tr.built.x || [];
      if (xs.length) {
        if (xs[0] < gMin) gMin = xs[0];
        if (xs[xs.length - 1] > gMax) gMax = xs[xs.length - 1];
      }
    });
    if (!isFinite(gMin)) { gMin = 0; gMax = 1; }
    var useMin = zoomRange ? Math.max(gMin, zoomRange.xmin) : gMin;
    var useMax = zoomRange ? Math.min(gMax, zoomRange.xmax) : gMax;

    stripWrap.innerHTML =
      '<div class="strip-hud" id="opt-strip-hud">Hover across any track to inspect synchronized values across all telemetry streams.</div>' +
      tracks.map(function(tr, idx) {
        return '<div class="strip-track"><canvas class="strip-canvas" data-strip-idx="' + idx + '"></canvas></div>';
      }).join("");

    stripPlots = [];
    var hudEl = document.getElementById("opt-strip-hud");
    var canvases = Array.from(stripWrap.querySelectorAll("canvas.strip-canvas"));

    function redrawAllStrips(brushTrackIdx, brushPx) {
      tracks.forEach(function(tr, idx) {
        var sp = tr.built;
        sp.xmin = useMin;
        sp.xmax = useMax;
        sp.pad = { l: 60, r: 20, t: 24, b: idx === tracks.length - 1 ? 30 : 20 };
        if (idx < tracks.length - 1) sp.xLabel = "";
        drawLineCanvas(canvases[idx], sp, 175, hoverXVal, brushTrackIdx === idx ? brushPx : null);
        stripPlots[idx] = sp;
      });
      if (hudEl && hoverXVal !== null && isFinite(hoverXVal)) {
        var chunks = ["<strong>t = " + hoverXVal.toFixed(3) + " s</strong>"];
        tracks.forEach(function(tr) {
          tr.built.series.forEach(function(s) {
            if (!s.on) return;
            var v = interpVal(s.x || tr.built.x, s.y, hoverXVal);
            if (isFinite(v)) {
              chunks.push('<span style="color:' + s.color + '">&#9632;</span> ' + s.name + ": <code>" + v.toFixed(1) + "</code>");
            }
          });
        });
        hudEl.innerHTML = chunks.join(" &nbsp;&middot;&nbsp; ");
      }
    }

    canvases.forEach(function(cv, idx) {
      cv.addEventListener("mousemove", function(ev) {
        var sp = stripPlots[idx];
        if (!sp) return;
        var rect = cv.getBoundingClientRect();
        var mx = ev.clientX - rect.left;
        if (dragState && dragState.stripIdx === idx) {
          dragState.curPx = mx;
          redrawAllStrips(idx, { x0: dragState.startPx, x1: mx });
          return;
        }
        if (mx < sp.pad.l || mx > sp.pad.l + sp.pw) return;
        hoverXVal = sp.xmin + ((mx - sp.pad.l) / sp.pw) * (sp.xmax - sp.xmin);
        redrawAllStrips(-1, null);
      });
      cv.addEventListener("mouseleave", function() {
        if (dragState) return;
        hoverXVal = null;
        redrawAllStrips(-1, null);
      });
      cv.addEventListener("mousedown", function(ev) {
        if (ev.button !== 0) return;
        var sp = stripPlots[idx];
        if (!sp) return;
        var rect = cv.getBoundingClientRect();
        var mx = ev.clientX - rect.left;
        if (mx < sp.pad.l || mx > sp.pad.l + sp.pw) return;
        dragState = { stripIdx: idx, startPx: mx, curPx: mx, plot: sp };
      });
      cv.addEventListener("dblclick", function() {
        zoomRange = null;
        renderActive();
      });
    });

    redrawAllStrips(-1, null);
    var allSeries = [];
    tracks.forEach(function(tr) { tr.built.series.forEach(function(s) { allSeries.push(s); }); });
    renderLegend(allSeries, zoomRange ? ("Zoomed [" + useMin.toFixed(2) + " s .. " + useMax.toFixed(2) + " s]") : "");
  }

  function syncToolbarState() {
    var timeOk = isTimeTab(activeTab);
    if (smoothSel) smoothSel.disabled = !timeOk;
    if (domainGrp) {
      domainGrp.classList.toggle("hidden", !timeOk || activeTab === "strip");
      domainGrp.querySelectorAll("[data-opt-domain]").forEach(function(b) {
        b.classList.toggle("active", b.getAttribute("data-opt-domain") === domainMode);
      });
    }
    if (baseSel) {
      var baseOk = activeTab === "wfe" || activeTab === "strehl" || activeTab === "coro" || activeTab === "strip";
      baseSel.disabled = !baseOk;
    }
    if (resetZoomBtn) resetZoomBtn.classList.toggle("hidden", !zoomRange);
    if (zoomHint) {
      zoomHint.textContent = zoomRange
        ? ("Zoomed: " + zoomRange.xmin.toFixed(2) + " .. " + zoomRange.xmax.toFixed(2) + " s (double-click to reset)")
        : (domainMode === "fft" && timeOk ? "Temporal PSD (Hann FFT on selected time window)" : "Drag across chart to zoom X · Double-click to reset");
    }
  }

  function renderActive(preserveControls) {
    syncToolbarState();
    if (legendEl) legendEl.innerHTML = "";

    if (activeTab === "strip") {
      renderStripView();
      return;
    }

    if (singleWrap) singleWrap.classList.remove("hidden");
    if (stripWrap) stripWrap.classList.add("hidden");

    var built = null;
    if (activeTab === "wfe" && payload.wf_timeseries) {
      built = buildWfeSpec(preserveControls);
    } else if (activeTab === "strehl" && payload.strehl_timeseries) {
      built = buildStrehlSpec(preserveControls);
    } else if (activeTab === "perturb" && payload.perturb_timeseries) {
      built = buildPerturbSpec(preserveControls);
    } else if (activeTab === "lowfs" && payload.lowfs_timeseries) {
      built = buildLowfsSpec(preserveControls);
    } else if (activeTab === "modal" && payload.modal_stages && payload.modal_stages.length) {
      var anySrm = payload.modal_stages.some(function(s) { return Array.isArray(s.selfrm_og_ratio) && s.selfrm_og_ratio.length; });
      if (!preserveControls && ctrlBar) {
        var opts = payload.modal_stages.map(function(st, i) {
          return '<option value="' + i + '">' + st.label + " (" + st.n_modes + " modes)</option>";
        }).join("");
        var viewSel = anySrm
          ? ' <span class="opt-ctrl-sep"></span> View: <select class="select-input" id="m-view-sel">' +
            '<option value="gain">Integrator Gain &amp; Rel. Grad</option>' +
            '<option value="selfrm">selfRM Optical Gain g_opt(m)</option>' +
            "</select>"
          : "";
        ctrlBar.innerHTML = 'Stage: <select class="select-input" id="m-stg-sel">' + opts + "</select>" + viewSel;
      }
      var sel = document.getElementById("m-stg-sel");
      var vSel = document.getElementById("m-view-sel");
      var st = payload.modal_stages[parseInt(sel ? sel.value : "0", 10) || 0];
      var mView = vSel ? vSel.value : "gain";
      if (mView === "selfrm" && Array.isArray(st.selfrm_og_ratio) && st.selfrm_og_ratio.length) {
        var nm = st.selfrm_og_ratio.length;
        var sx = [];
        for (var mi = 0; mi < nm; mi++) sx.push(mi);
        var srList = [];
        if (Array.isArray(st.selfrm_cal_diag)) {
          srList.push({ name: "Calib Diag (turb=0)", y: st.selfrm_cal_diag, color: "#64748b", dash: [5, 3], on: true });
        }
        if (Array.isArray(st.selfrm_sky_diag)) {
          srList.push({ name: "On-Sky Smooth Diag", y: st.selfrm_sky_diag, color: "#2563eb", on: true });
        }
        srList.push({ name: "Optical Gain g_opt (OnSky/Cal)", y: st.selfrm_og_ratio, color: "#7c3aed", on: true });
        var srSpec = {
          title: st.label + " — selfRM Diagonal Sensitivity & On-Sky Optical Gain (N=" + nm + ")",
          xLabel: "Probed Mode Index m",
          x: sx,
          series: srList,
          xDec: 0
        };
        applyZoomAndRange(srSpec, 0, 1.45);
        built = { spec: srSpec, note: "Measured via active selfRM poke sweeps (Calibration vs. On-Sky)" };
      } else {
        var sList = [{ name: "Modal Gain", y: st.mgain || [], color: "#2563eb", on: true }];
        if (st.rel_grad) sList.push({ name: "Rel. Grad", y: st.rel_grad, color: "#059669", on: true });
        var mSpec = {
          title: st.label + " Modal Gain & Normalized Singular Values",
          xLabel: "Mode Index",
          x: st.mode_idx || [],
          series: sList,
          xDec: 0
        };
        applyZoomAndRange(mSpec, 0, 1.05);
        built = { spec: mSpec, note: "" };
      }
    } else if (activeTab === "coro" && payload.contrast_table) {
      if (!preserveControls && ctrlBar) {
        ctrlBar.innerHTML = '<span class="muted">Log10 coronagraphic contrast vs separation</span>';
      }
      var ct = payload.contrast_table;
      var cx = ct.map(function(r) { return r.sep_ld; });
      function lg(v) { return Math.log10(Math.max(v || 1e-8, 1e-8)); }
      var cList = [
        { name: "CL Planet", y: ct.map(function(r) { return lg(r.cl_planet); }), color: "#2563eb", on: true },
        { name: "CL 5-sig", y: ct.map(function(r) { return lg(r.cl_5sig); }), color: "#dc2626", on: true },
        { name: "DL Raw", y: ct.map(function(r) { return lg(r.dl_raw); }), color: "#059669", on: true }
      ];
      var bref = getBaselineRef();
      if (bref && Array.isArray(bref.contrast_table) && bref.contrast_table.length) {
        cList.push({
          name: bref.label + " CL Planet",
          x: bref.contrast_table.map(function(r) { return r.sep_ld; }),
          y: bref.contrast_table.map(function(r) { return lg(r.cl_planet); }),
          color: baselineKey === "default" ? "#f59e0b" : "#0ea5e9",
          dash: [8, 4], width: 2.0, isBaseline: true, on: true
        });
      }
      var cSpec = {
        title: "H-Band Coronagraphic Contrast Curve (log10)",
        xLabel: "Separation [lambda/D]",
        x: cx,
        series: cList,
        xDec: 0,
        isLog: true
      };
      applyZoomAndRange(cSpec, -6.5, -2.0);
      built = { spec: cSpec, note: "" };
    }

    if (!built) return;
    if (!preserveControls && ctrlBar) {
      ctrlBar.querySelectorAll("input, select").forEach(function(el) {
        el.addEventListener("change", function() { renderActive(true); });
      });
    }

    var finalSpec = (domainMode === "fft" && isTimeTab(activeTab)) ? transformToFFT(built.spec) : built.spec;
    lastPlot = finalSpec;
    drawLineCanvas(canvas, finalSpec, 330, hoverXVal, null);
    renderLegend(finalSpec.series, built.note);
  }

  /* --- Interactive Brush Zoom, Crosshair & Tooltip on Primary Canvas --- */
  canvas.addEventListener("mousedown", function(ev) {
    if (ev.button !== 0 || !lastPlot || lastPlot.isLogX) return;
    var rect = canvas.getBoundingClientRect();
    var mx = ev.clientX - rect.left;
    if (mx < lastPlot.pad.l || mx > lastPlot.pad.l + lastPlot.pw) return;
    dragState = { stripIdx: -1, startPx: mx, curPx: mx, plot: lastPlot };
  });

  window.addEventListener("mouseup", function() {
    if (!dragState) return;
    var st = dragState;
    dragState = null;
    var dx = Math.abs(st.curPx - st.startPx);
    if (dx >= 12 && st.plot && !st.plot.isLogX) {
      var p = st.plot;
      var x0 = p.xmin + ((Math.min(st.startPx, st.curPx) - p.pad.l) / p.pw) * (p.xmax - p.xmin);
      var x1 = p.xmin + ((Math.max(st.startPx, st.curPx) - p.pad.l) / p.pw) * (p.xmax - p.xmin);
      if (x1 > x0 + 1e-6) {
        zoomRange = { xmin: Math.max(p.xmin, x0), xmax: Math.min(p.xmax, x1) };
        renderActive(true);
        return;
      }
    }
    if (activeTab === "strip") renderActive(true);
    else if (lastPlot) drawLineCanvas(canvas, lastPlot, 330, hoverXVal, null);
  });

  canvas.addEventListener("dblclick", function() {
    if (zoomRange) { zoomRange = null; renderActive(true); }
  });

  canvas.addEventListener("mousemove", function(ev) {
    if (!lastPlot || !lastPlot.x || !lastPlot.x.length) return;
    var rect = canvas.getBoundingClientRect();
    var mx = ev.clientX - rect.left;
    if (dragState && dragState.stripIdx === -1) {
      dragState.curPx = mx;
      drawLineCanvas(canvas, lastPlot, 330, null, { x0: dragState.startPx, x1: mx });
      if (tip) tip.style.display = "none";
      return;
    }
    var pad = lastPlot.pad;
    if (mx < pad.l || mx > pad.l + lastPlot.pw) {
      hoverXVal = null;
      if (tip) tip.style.display = "none";
      drawLineCanvas(canvas, lastPlot, 330, null, null);
      return;
    }
    var frac = (mx - pad.l) / lastPlot.pw;
    var targetX = lastPlot.xmin + frac * (lastPlot.xmax - lastPlot.xmin);
    hoverXVal = targetX;
    drawLineCanvas(canvas, lastPlot, 330, hoverXVal, null);

    if (!tip) return;
    var hdr = lastPlot.isLogX
      ? ("f = " + Math.pow(10, targetX).toFixed(2) + " Hz")
      : ("x = " + targetX.toFixed(lastPlot.xDec != null ? lastPlot.xDec : 2) + (lastPlot.xLabel && lastPlot.xLabel.indexOf("[s]") !== -1 ? " s" : ""));
    var lines = ["<strong>" + hdr + "</strong>"];
    lastPlot.series.forEach(function(s) {
      if (!s.on) return;
      var sxs = s.x || lastPlot.x;
      var val = interpVal(sxs, s.y, targetX);
      if (!isFinite(val)) return;
      var vFmt = lastPlot.isLog ? Math.pow(10, val).toExponential(2) : val.toFixed(2) + (lastPlot.unit || "");
      var extra = "";
      if (s.totRef && !lastPlot.isLogX) {
        var tv = interpVal(lastPlot.x, s.totRef, targetX);
        if (isFinite(tv) && tv > 1e-6) {
          extra = " (" + Math.min(100, Math.max(0, (val * val) / (tv * tv) * 100)).toFixed(0) + "% var)";
        }
      }
      lines.push('<span style="color:' + s.color + ';">&#9632;</span> ' + s.name + ": " + vFmt + extra);
    });
    tip.innerHTML = lines.join("<br>");
    tip.style.display = "block";
    var flipLeft = mx > rect.width * 0.62;
    tip.style.left = flipLeft ? Math.max(8, mx - tip.offsetWidth - 14) + "px" : Math.min(rect.width - 220, mx + 14) + "px";
    tip.style.top = "14px";
  });

  canvas.addEventListener("mouseleave", function() {
    if (dragState) return;
    hoverXVal = null;
    if (tip) tip.style.display = "none";
    if (lastPlot) drawLineCanvas(canvas, lastPlot, 330, null, null);
  });

  /* --- Toolbar Events --- */
  tabBtns.forEach(function(btn) {
    btn.addEventListener("click", function() {
      activeTab = btn.getAttribute("data-opt-tab");
      tabBtns.forEach(function(b) { b.classList.toggle("active", b === btn); });
      if (!isTimeTab(activeTab)) { domainMode = "time"; zoomRange = null; }
      hoverXVal = null;
      renderActive(false);
    });
  });

  if (smoothSel) {
    smoothSel.addEventListener("change", function() {
      smoothWin = parseInt(smoothSel.value, 10) || 1;
      renderActive(true);
    });
  }

  if (domainGrp) {
    domainGrp.querySelectorAll("[data-opt-domain]").forEach(function(b) {
      b.addEventListener("click", function() {
        domainMode = b.getAttribute("data-opt-domain") || "time";
        hoverXVal = null;
        renderActive(true);
      });
    });
  }

  if (baseSel) {
    baseSel.addEventListener("change", function() {
      baselineKey = baseSel.value || "none";
      if (baselineKey !== "none") {
        ensureBaselineRefs(function() { renderActive(true); });
      } else {
        renderActive(true);
      }
    });
  }

  if (resetZoomBtn) {
    resetZoomBtn.addEventListener("click", function() {
      zoomRange = null;
      renderActive(true);
    });
  }

  if (pngBtn) {
    pngBtn.addEventListener("click", function() {
      var target = activeTab === "strip" ? stripWrap.querySelector("canvas") : canvas;
      if (!target) return;
      var a = document.createElement("a");
      a.download = "cacao_" + activeTab + "_" + domainMode + ".png";
      a.href = target.toDataURL("image/png");
      a.click();
    });
  }

  if (csvBtn) {
    csvBtn.addEventListener("click", function() {
      var sp = lastPlot;
      if (!sp || !sp.series || !sp.series.length) return;
      var onSer = sp.series.filter(function(s) { return s.on && (!s.x || s.x === sp.x); });
      if (!onSer.length) onSer = sp.series.filter(function(s) { return s.on; });
      var xs = (onSer[0] && onSer[0].x) || sp.x || [];
      var hdr = [sp.isLogX ? "freq_hz" : "x"].concat(onSer.map(function(s) { return s.name.replace(/,/g, ""); }));
      var rows = [hdr.join(",")];
      for (var i = 0; i < xs.length; i++) {
        if (xs[i] < sp.xmin || xs[i] > sp.xmax) continue;
        var xv = sp.isLogX ? Math.pow(10, xs[i]) : xs[i];
        var cols = [xv.toPrecision(6)];
        onSer.forEach(function(s) {
          var v = s.y[i];
          if (sp.isLog && isFinite(v)) v = Math.pow(10, v);
          cols.push(isFinite(v) ? v.toPrecision(6) : "");
        });
        rows.push(cols.join(","));
      }
      var blob = new Blob([rows.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.download = "cacao_" + activeTab + "_" + domainMode + ".csv";
      a.href = url;
      a.click();
      setTimeout(function() { URL.revokeObjectURL(url); }, 1000);
    });
  }

  window.addEventListener("resize", function() { renderActive(true); });
  window.addEventListener("cacao:themechange", function() { renderActive(true); });
  renderActive(false);
})();
