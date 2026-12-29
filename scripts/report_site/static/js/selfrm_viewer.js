/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

(function() {
  var data = window.CACAO_SELFRM_DATA;
  var panel = document.getElementById("selfrm-viewer-panel");
  if (!data || !panel || !Array.isArray(data.stages) || !data.stages.length) return;

  var stageBtnsWrap = document.getElementById("selfrm-stage-btns");
  var modeBtns = Array.from(panel.querySelectorAll("[data-srm-mode]"));
  var lagSlider = document.getElementById("selfrm-lag-slider");
  var lagPrevBtn = document.getElementById("selfrm-lag-prev");
  var lagNextBtn = document.getElementById("selfrm-lag-next");
  var lagPeakBtn = document.getElementById("selfrm-lag-peak");
  var lagReadout = document.getElementById("selfrm-lag-readout");
  var playBtn = document.getElementById("selfrm-play-btn");
  var zoomSel = document.getElementById("selfrm-zoom-sel");
  var cmapSel = document.getElementById("selfrm-cmap-sel");
  var hideDiagCb = document.getElementById("selfrm-hide-diag");
  var autoScaleCb = document.getElementById("selfrm-autoscale");
  var visGrid = document.getElementById("selfrm-vis-grid");
  var calWrap = document.getElementById("selfrm-cal-wrap");
  var skyWrap = document.getElementById("selfrm-sky-wrap");
  var calCanvas = document.getElementById("selfrm-cal-canvas");
  var skyCanvas = document.getElementById("selfrm-sky-canvas");
  var calTip = document.getElementById("selfrm-cal-tip");
  var skyTip = document.getElementById("selfrm-sky-tip");
  var calPill = document.getElementById("selfrm-cal-pill");
  var skyPill = document.getElementById("selfrm-sky-pill");
  var calTitle = document.getElementById("selfrm-cal-title");
  var skyTitle = document.getElementById("selfrm-sky-title");
  var calMeta = document.getElementById("selfrm-cal-meta");
  var skyMeta = document.getElementById("selfrm-sky-meta");
  var detailCanvas = document.getElementById("selfrm-detail-canvas");
  var detailTitle = document.getElementById("selfrm-detail-title");
  var detailTabBtns = Array.from(panel.querySelectorAll("[data-srm-detail]"));
  var statsEl = document.getElementById("selfrm-stats");
  var pairsEl = document.getElementById("selfrm-pairs");
  var matrixBar = document.getElementById("selfrm-matrix-bar");
  var hintEl = document.getElementById("selfrm-hint");

  var state = {
    stgIdx: 0,
    mode: "side",      // "side" | "calib" | "onsky" | "diff"
    detailTab: "pair", // "pair" | "slice" | "og"
    lag: 0,
    zoomN: 0,
    cmap: "rdbu",
    hideDiag: false,
    autoScale: false,
    selPoked: 0,
    selSensed: 0,
    playing: false,
    playTimer: null,
    geomCal: null,
    geomSky: null
  };

  function isDark() {
    var attr = document.documentElement.getAttribute("data-theme");
    if (attr === "dark") return true;
    if (attr === "light") return false;
    return Boolean(window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);
  }

  function fmtVal(v, digits) {
    if (v == null || !isFinite(v)) return "\u2014";
    var d = digits == null ? 3 : digits;
    return Number(v).toFixed(d);
  }

  function fmtScale(v) {
    var av = Math.abs(v);
    if (av === 0) return "0";
    if (av >= 0.1) return v.toFixed(2);
    if (av >= 0.01) return v.toFixed(3);
    return v.toFixed(4);
  }

  function decodeInt16B64(b64, vmax) {
    if (!b64) return null;
    var bin = atob(b64);
    var nBytes = bin.length;
    var buf = new Uint8Array(nBytes);
    for (var i = 0; i < nBytes; i++) buf[i] = bin.charCodeAt(i);
    var view = new DataView(buf.buffer);
    var n = Math.floor(nBytes / 2);
    var out = new Float32Array(n);
    var scale = (vmax || 1.0) / 32767.0;
    for (var k = 0; k < n; k++) {
      out[k] = view.getInt16(k * 2, true) * scale;
    }
    return out;
  }

  function ensureDecoded(st) {
    if (!st.has_cubes || st._decoded) return st;
    st._cal = decodeInt16B64(st.cal_b64, st.cal_vmax);
    st._sky = decodeInt16B64(st.sky_b64, st.sky_vmax);
    st._decoded = true;
    return st;
  }

  function stageCalZ(st) {
    return Math.max(1, st.cal_z || st.cube_z || st.zsize || 1);
  }

  function stageSkyZ(st) {
    return Math.max(1, st.sky_z || st.cube_z || st.zsize || 1);
  }

  function clampCalZ(st, z) {
    return Math.min(Math.max(0, z), stageCalZ(st) - 1);
  }

  function getCubeVal(arr, n, z, poked, sensed) {
    if (!arr) return 0;
    return arr[(z * n + poked) * n + sensed] || 0;
  }

  /* Scientific colormaps: RdBu_r (blue = -1, white = 0, red = +1) & Magma */
  function cmapRdBu(t) {
    var c = Math.max(-1, Math.min(1, t));
    var r, g, b;
    if (c >= 0) {
      var u = c;
      if (u < 0.5) {
        var f = u * 2;
        r = 250 + (244 - 250) * f;
        g = 250 + (165 - 250) * f;
        b = 250 + (130 - 250) * f;
      } else {
        var f2 = (u - 0.5) * 2;
        r = 244 + (153 - 244) * f2;
        g = 165 + (17 - 165) * f2;
        b = 130 + (34 - 130) * f2;
      }
    } else {
      var u2 = -c;
      if (u2 < 0.5) {
        var f3 = u2 * 2;
        r = 250 + (146 - 250) * f3;
        g = 250 + (197 - 250) * f3;
        b = 250 + (222 - 250) * f3;
      } else {
        var f4 = (u2 - 0.5) * 2;
        r = 146 + (17 - 146) * f4;
        g = 197 + (68 - 197) * f4;
        b = 222 + (136 - 222) * f4;
      }
    }
    return [r | 0, g | 0, b | 0];
  }

  var MAGMA_STOPS = [
    [0.0, 12, 10, 28],
    [0.25, 81, 18, 124],
    [0.50, 182, 54, 121],
    [0.75, 251, 136, 97],
    [1.0, 252, 253, 191]
  ];

  function cmapMagma(t) {
    var u = Math.max(0, Math.min(1, t));
    for (var i = 0; i < MAGMA_STOPS.length - 1; i++) {
      var s0 = MAGMA_STOPS[i];
      var s1 = MAGMA_STOPS[i + 1];
      if (u <= s1[0]) {
        var f = (u - s0[0]) / Math.max(1e-9, s1[0] - s0[0]);
        return [
          (s0[1] + (s1[1] - s0[1]) * f) | 0,
          (s0[2] + (s1[2] - s0[2]) * f) | 0,
          (s0[3] + (s1[3] - s0[3]) * f) | 0
        ];
      }
    }
    return [252, 253, 191];
  }

  function colorForVal(val, vmax) {
    if (state.cmap === "magma") {
      var mag = Math.abs(val) / Math.max(vmax, 1e-6);
      var logV = Math.log10(Math.max(mag, 1e-3) * 1000) / 3.0;
      return cmapMagma(logV);
    }
    return cmapRdBu(val / Math.max(vmax, 1e-6));
  }

  function currentStage() {
    var st = data.stages[state.stgIdx] || data.stages[0];
    return ensureDecoded(st);
  }

  function activeN(st) {
    var n = st.cube_n || st.n_modes_probed || 0;
    if (state.zoomN > 0 && state.zoomN < n) return state.zoomN;
    return n;
  }

  function syncZoomOptions(st) {
    if (!zoomSel) return;
    var n = st.cube_n || st.n_modes_probed || 0;
    var choices = [0, 64, 32, 16].filter(function(z) { return z === 0 || z < n; });
    if (choices.indexOf(state.zoomN) < 0) state.zoomN = 0;
    zoomSel.innerHTML = choices.map(function(z) {
      var lbl = z === 0 ? "Full (" + n + ")" : "First " + z;
      return '<option value="' + z + '"' + (z === state.zoomN ? " selected" : "") + ">" + lbl + "</option>";
    }).join("");
  }

  function buildStageButtons() {
    if (!stageBtnsWrap) return;
    stageBtnsWrap.innerHTML = data.stages.map(function(st, i) {
      var cls = "chip-btn" + (i === state.stgIdx ? " active" : "");
      return '<button type="button" class="' + cls + '" data-srm-stg="' + i + '">' +
        st.short_label + " (N=" + st.n_modes_probed + ")</button>";
    }).join("");
    Array.from(stageBtnsWrap.querySelectorAll("[data-srm-stg]")).forEach(function(btn) {
      btn.addEventListener("click", function() {
        var idx = parseInt(btn.getAttribute("data-srm-stg"), 10) || 0;
        selectStage(idx);
      });
    });
  }

  function selectStage(idx) {
    stopPlay();
    state.stgIdx = Math.max(0, Math.min(data.stages.length - 1, idx));
    var st = currentStage();
    var maxZ = Math.max(0, stageSkyZ(st) - 1);
    state.lag = Math.min(maxZ, Math.max(0, st.z_sky_slice != null ? st.z_sky_slice : maxZ));
    state.selPoked = 0;
    state.selSensed = 0;
    if (lagSlider) {
      lagSlider.max = String(maxZ);
      lagSlider.value = String(state.lag);
    }
    syncZoomOptions(st);
    buildStageButtons();
    renderAll();
  }

  function computeSliceVmax(st, kind, z, nShow) {
    var fixed = state.mode === "diff" ? 0.35 : 1.05;
    if (!state.autoScale && !state.hideDiag && state.mode !== "diff") {
      return fixed;
    }
    var n = st.cube_n;
    var zc = clampCalZ(st, z);
    var vals = [];
    for (var p = 0; p < nShow; p++) {
      for (var s = 0; s < nShow; s++) {
        if (state.hideDiag && p === s) continue;
        var v;
        if (kind === "cal") v = getCubeVal(st._cal, n, zc, p, s);
        else if (kind === "sky") v = getCubeVal(st._sky, n, z, p, s);
        else v = getCubeVal(st._sky, n, z, p, s) - getCubeVal(st._cal, n, zc, p, s);
        vals.push(Math.abs(v));
      }
    }
    if (!vals.length) return fixed;
    vals.sort(function(a, b) { return a - b; });
    var p99 = vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.995))];
    var vmax = state.hideDiag ? Math.max(0.04, p99 * 1.15) : Math.max(0.15, p99 * 1.05);
    return Math.min(vmax, 2.5);
  }

  function drawHeatmap(canvas, st, kind, z, nShow, vmax) {
    if (!canvas || !canvas.getContext) return null;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = canvas.getBoundingClientRect();
    var cssW = Math.max(260, Math.round(rect.width || 380));
    var cssH = Math.max(260, Math.round(rect.height || 360));
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var dark = isDark();
    var bg = dark ? "#0f172a" : "#ffffff";
    var fg = dark ? "#e2e8f0" : "#1e293b";
    var muted = dark ? "#94a3b8" : "#64748b";
    var border = dark ? "#334155" : "#cbd5e1";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cssW, cssH);

    var padL = 46;
    var padR = 54;
    var padT = 10;
    var padB = 38;
    var availW = Math.max(80, cssW - padL - padR);
    var availH = Math.max(80, cssH - padT - padB);
    var size = Math.min(availW, availH);
    var x0 = Math.floor(padL + (availW - size) * 0.5);
    var y0 = Math.floor(padT + (availH - size) * 0.5);

    var n = st.cube_n;
    var zc = clampCalZ(st, z);
    var off = document.createElement("canvas");
    off.width = nShow;
    off.height = nShow;
    var octx = off.getContext("2d");
    var img = octx.createImageData(nShow, nShow);
    var px = img.data;

    for (var s = 0; s < nShow; s++) {
      var imgY = (nShow - 1 - s); // origin="lower"
      for (var p = 0; p < nShow; p++) {
        var val = 0;
        if (!(state.hideDiag && p === s)) {
          if (kind === "cal") val = getCubeVal(st._cal, n, zc, p, s);
          else if (kind === "sky") val = getCubeVal(st._sky, n, z, p, s);
          else val = getCubeVal(st._sky, n, z, p, s) - getCubeVal(st._cal, n, zc, p, s);
        }
        var rgb = colorForVal(val, vmax);
        var o = (imgY * nShow + p) * 4;
        px[o] = rgb[0];
        px[o + 1] = rgb[1];
        px[o + 2] = rgb[2];
        px[o + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);

    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, x0, y0, size, size);

    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, size - 1, size - 1);

    // Selected pair highlight box
    if (state.selPoked < nShow && state.selSensed < nShow) {
      var cell = size / nShow;
      var cx = x0 + (state.selPoked + 0.5) * cell;
      var cy = y0 + (nShow - 1 - state.selSensed + 0.5) * cell;
      ctx.save();
      ctx.strokeStyle = state.cmap === "magma" ? "#38bdf8" : "#111827";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x0, cy); ctx.lineTo(x0 + size, cy);
      ctx.moveTo(cx, y0); ctx.lineTo(cx, y0 + size);
      ctx.globalAlpha = 0.35;
      ctx.stroke();
      ctx.globalAlpha = 0.95;
      var boxSz = Math.max(5, cell);
      ctx.strokeRect(cx - boxSz * 0.5, cy - boxSz * 0.5, boxSz, boxSz);
      ctx.restore();
    }

    // Axis ticks
    ctx.fillStyle = muted;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    var step = nShow <= 16 ? 2 : (nShow <= 32 ? 8 : (nShow <= 64 ? 16 : 32));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (var tx = 0; tx < nShow; tx += step) {
      var pxX = x0 + ((tx + 0.5) / nShow) * size;
      ctx.fillText(String(tx), pxX, y0 + size + 4);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (var ty = 0; ty < nShow; ty += step) {
      var pxY = y0 + ((nShow - 1 - ty + 0.5) / nShow) * size;
      ctx.fillText(String(ty), x0 - 5, pxY);
    }

    // Axis labels
    ctx.fillStyle = fg;
    ctx.font = "600 11px system-ui, -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText("Poked DM Mode j", x0 + size * 0.5, cssH - 2);

    ctx.save();
    ctx.translate(12, y0 + size * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("Sensed WFS Mode i", 0, 0);
    ctx.restore();

    // Colorbar
    var cbX = x0 + size + 10;
    var cbW = 11;
    for (var row = 0; row < size; row++) {
      var frac = 1.0 - row / Math.max(1, size - 1);
      var cRgb = state.cmap === "magma" ? cmapMagma(frac) : cmapRdBu(frac * 2 - 1);
      ctx.fillStyle = "rgb(" + cRgb[0] + "," + cRgb[1] + "," + cRgb[2] + ")";
      ctx.fillRect(cbX, y0 + row, cbW, 1.5);
    }
    ctx.strokeStyle = border;
    ctx.strokeRect(cbX + 0.5, y0 + 0.5, cbW, size - 1);
    ctx.fillStyle = muted;
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(state.cmap === "magma" ? fmtScale(vmax) : "+" + fmtScale(vmax), cbX + cbW + 4, y0);
    ctx.textBaseline = "middle";
    ctx.fillText(state.cmap === "magma" ? fmtScale(vmax * 0.032) : "0", cbX + cbW + 4, y0 + size * 0.5);
    ctx.textBaseline = "bottom";
    ctx.fillText(state.cmap === "magma" ? fmtScale(vmax * 0.001) : "\u2212" + fmtScale(vmax), cbX + cbW + 4, y0 + size);

    return { x0: x0, y0: y0, size: size, nShow: nShow, kind: kind, z: z };
  }

  function drawDetailChart(st) {
    if (!detailCanvas || !detailCanvas.getContext) return;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = detailCanvas.getBoundingClientRect();
    var cssW = Math.max(260, Math.round(rect.width || 460));
    var cssH = Math.max(185, Math.round(rect.height || 210));
    detailCanvas.width = Math.round(cssW * dpr);
    detailCanvas.height = Math.round(cssH * dpr);
    var ctx = detailCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var dark = isDark();
    var bg = dark ? "#0f172a" : "#ffffff";
    var fg = dark ? "#e2e8f0" : "#1e293b";
    var muted = dark ? "#94a3b8" : "#64748b";
    var grid = dark ? "rgba(148,163,184,0.16)" : "rgba(148,163,184,0.28)";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cssW, cssH);

    var padL = 48, padR = 16, padT = 26, padB = 30;
    var pw = Math.max(60, cssW - padL - padR);
    var ph = Math.max(60, cssH - padT - padB);

    var tab = state.detailTab;
    if (!st.has_cubes && tab !== "og") tab = "og";

    var series = [];
    var xLabel = "";
    var xMin = 0, xMax = 1, yMin = -0.1, yMax = 1.2;
    var vlines = [];
    var hlines = [];

    if (tab === "pair" && st.has_cubes) {
      var n = st.cube_n;
      var nzSky = stageSkyZ(st);
      var nzCal = stageCalZ(st);
      var p = Math.min(state.selPoked, n - 1);
      var s = Math.min(state.selSensed, n - 1);
      var calX = [], calY = [], skyX = [], skyY = [];
      for (var zc = 0; zc < nzCal; zc++) {
        calX.push(zc);
        calY.push(getCubeVal(st._cal, n, zc, p, s));
      }
      for (var zs = 0; zs < nzSky; zs++) {
        skyX.push(zs);
        skyY.push(getCubeVal(st._sky, n, zs, p, s));
      }
      if (detailTitle) {
        var pairTag = p === s ? "Diagonal Mode m=" + p : "Crosstalk Poked m=" + p + " \u2192 Sensed m=" + s;
        detailTitle.textContent = "Temporal Response vs. Lag z \u2014 " + pairTag;
      }
      series.push({ name: "Calib (OL)", x: calX, y: calY, color: "#64748b", dash: [5, 3] });
      series.push({ name: "On-Sky (CL)", x: skyX, y: skyY, color: st.color || "#2563eb", dash: null });
      xLabel = "Loop Frame Step z After Poke";
      xMin = 0; xMax = Math.max(1, nzSky - 1);
      vlines.push({ x: state.lag, label: "z=" + state.lag, color: "#f59e0b" });
      hlines.push({ y: 0.0, color: "#94a3b8" });
      if (p === s) hlines.push({ y: 1.0, color: "#94a3b8" });
    } else if (tab === "slice" && st.has_cubes) {
      var n2 = st.cube_n;
      var nShow = activeN(st);
      var p2 = Math.min(state.selPoked, nShow - 1);
      var z2 = state.lag;
      var zc2 = clampCalZ(st, z2);
      var xs2 = [], calS = [], skyS = [];
      for (var i = 0; i < nShow; i++) {
        xs2.push(i);
        var cv = (state.hideDiag && i === p2) ? 0 : getCubeVal(st._cal, n2, zc2, p2, i);
        var sv = (state.hideDiag && i === p2) ? 0 : getCubeVal(st._sky, n2, z2, p2, i);
        calS.push(cv);
        skyS.push(sv);
      }
      if (detailTitle) {
        detailTitle.textContent = "1D Sensed Response for Poked DM Mode m=" + p2 + " (z=" + z2 + ")";
      }
      series.push({ name: "Calib (OL)", x: xs2, y: calS, color: "#64748b", dash: [5, 3] });
      series.push({ name: "On-Sky (CL)", x: xs2, y: skyS, color: st.color || "#2563eb", dash: null });
      xLabel = "Sensed WFS Mode Index i";
      xMin = 0; xMax = Math.max(1, nShow - 1);
      vlines.push({ x: state.selSensed, label: "i=" + state.selSensed, color: "#dc2626" });
      hlines.push({ y: 0.0, color: "#94a3b8" });
    } else {
      var cd = st.cal_diag || [];
      var ss = st.sky_diag_smooth || st.sky_diag || [];
      var og = st.og_ratio_smooth || [];
      var nm = Math.min(cd.length, ss.length);
      var xs3 = [];
      for (var m = 0; m < nm; m++) xs3.push(m);
      if (detailTitle) {
        detailTitle.textContent = st.short_label + " \u2014 Diagonal Sensitivity & Optical Gain g_opt(m)";
      }
      series.push({ name: "Calib Diag", x: xs3, y: cd.slice(0, nm), color: "#64748b", dash: [5, 3] });
      series.push({ name: "On-Sky Smooth", x: xs3, y: ss.slice(0, nm), color: st.color || "#2563eb", dash: null });
      if (og.length >= nm) {
        series.push({ name: "g_opt OnSky/Cal", x: xs3, y: og.slice(0, nm), color: "#7c3aed", dash: [3, 2] });
      }
      xLabel = "Controlled Mode Index m";
      xMin = 0; xMax = Math.max(1, nm - 1);
      if (state.selPoked < nm) {
        vlines.push({ x: state.selPoked, label: "m=" + state.selPoked, color: "#f59e0b" });
      }
      hlines.push({ y: 1.0, color: "#94a3b8" });
    }

    // Compute Y bounds
    var minY = Infinity, maxY = -Infinity;
    series.forEach(function(ser) {
      ser.y.forEach(function(v) {
        if (v != null && isFinite(v)) {
          if (v < minY) minY = v;
          if (v > maxY) maxY = v;
        }
      });
    });
    if (!isFinite(minY) || !isFinite(maxY)) { minY = -0.1; maxY = 1.1; }
    var span = Math.max(0.05, maxY - minY);
    yMin = minY - span * 0.14;
    yMax = maxY + span * 0.16;

    function sx(x) { return padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * pw; }
    function sy(y) { return padT + (1.0 - (y - yMin) / Math.max(1e-9, yMax - yMin)) * ph; }

    // Grid & Y ticks
    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = muted;
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (var gi = 0; gi <= 4; gi++) {
      var yv = yMin + (yMax - yMin) * (gi / 4);
      var yp = sy(yv);
      ctx.beginPath(); ctx.moveTo(padL, yp); ctx.lineTo(padL + pw, yp); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(fmtScale(yv), padL - 5, yp);
    }

    hlines.forEach(function(hl) {
      if (hl.y >= yMin && hl.y <= yMax) {
        ctx.save();
        ctx.strokeStyle = hl.color;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(padL, sy(hl.y)); ctx.lineTo(padL + pw, sy(hl.y)); ctx.stroke();
        ctx.restore();
      }
    });

    vlines.forEach(function(vl) {
      if (vl.x >= xMin && vl.x <= xMax) {
        var xv = sx(vl.x);
        ctx.save();
        ctx.strokeStyle = vl.color;
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(xv, padT); ctx.lineTo(xv, padT + ph); ctx.stroke();
        ctx.fillStyle = vl.color;
        ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "left"; ctx.textBaseline = "top";
        ctx.fillText(vl.label, Math.min(padL + pw - 36, xv + 3), padT + 2);
        ctx.restore();
      }
    });

    // Plot series
    series.forEach(function(ser) {
      if (!ser.x.length) return;
      ctx.save();
      ctx.strokeStyle = ser.color;
      ctx.lineWidth = 2.0;
      if (ser.dash) ctx.setLineDash(ser.dash);
      ctx.beginPath();
      for (var k = 0; k < ser.x.length; k++) {
        var xv = sx(ser.x[k]);
        var yv = sy(ser.y[k]);
        if (k === 0) ctx.moveTo(xv, yv);
        else ctx.lineTo(xv, yv);
      }
      ctx.stroke();
      if (ser.x.length <= 32) {
        ctx.setLineDash([]);
        ctx.fillStyle = ser.color;
        var mr = ser.x.length > 14 ? 2.4 : 3.0;
        for (var k2 = 0; k2 < ser.x.length; k2++) {
          ctx.beginPath();
          ctx.arc(sx(ser.x[k2]), sy(ser.y[k2]), mr, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    });

    // Inline top legend
    var lx = padL + 4;
    ctx.font = "600 10.5px system-ui, -apple-system, sans-serif";
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    series.forEach(function(ser) {
      ctx.strokeStyle = ser.color;
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.moveTo(lx, 12); ctx.lineTo(lx + 14, 12); ctx.stroke();
      ctx.fillStyle = fg;
      ctx.fillText(ser.name, lx + 18, 12);
      lx += 26 + ctx.measureText(ser.name).width;
    });

    // X ticks + label
    ctx.fillStyle = muted;
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    var nxT = Math.min(7, Math.max(2, Math.round(xMax - xMin)));
    for (var ti = 0; ti <= nxT; ti++) {
      var xv2 = Math.round(xMin + (xMax - xMin) * (ti / nxT));
      ctx.fillText(String(xv2), sx(xv2), padT + ph + 3);
    }
    ctx.fillStyle = fg;
    ctx.font = "600 10.5px system-ui, -apple-system, sans-serif";
    ctx.textBaseline = "bottom";
    ctx.fillText(xLabel, padL + pw * 0.5, cssH - 1);
  }

  function renderStats(st) {
    if (!statsEl) return;
    var items = [
      ["Probed Modes", "N = " + st.n_modes_probed + " (" + st.rate_hz + " Hz)"],
      ["Peak Slices", "z_cal=" + st.z_cal_slice + " / z_sky=" + st.z_sky_slice],
      ["Calib Diag", fmtVal(st.cal_diag_mean, 3) + " \u00b1 " + fmtVal(st.cal_diag_std, 3)],
      ["Calib OffRMS", fmtVal(st.cal_offdiag_rms, 4)],
      ["On-Sky Diag", fmtVal(st.sky_og_mean, 3)],
      ["On-Sky OffRMS", fmtVal(st.sky_offdiag_rms, 4)],
      ["g_opt (OnSky/Cal)", fmtVal(st.sky_og_ratio_mean, 3)],
      ["TT / Low / High", fmtVal(st.sky_ratio_tt, 2) + " / " + fmtVal(st.sky_ratio_low, 2) + " / " + fmtVal(st.sky_ratio_high, 2)]
    ];
    statsEl.innerHTML = items.map(function(pair) {
      return '<div class="eof-pf-stat"><span>' + pair[0] + "</span><strong>" + pair[1] + "</strong></div>";
    }).join("");
  }

  function renderTopPairs(st) {
    if (!pairsEl) return;
    var pairs = Array.isArray(st.top_pairs) ? st.top_pairs : [];
    if (!pairs.length) {
      pairsEl.innerHTML = '<span class="muted">Off-diagonal pairs available when FITS cubes are present.</span>';
      return;
    }
    pairsEl.innerHTML = pairs.map(function(pr) {
      var active = (pr.poked === state.selPoked && pr.sensed === state.selSensed) ? " active" : "";
      var sign = pr.sky >= 0 ? "+" : "";
      return '<button type="button" class="chip-btn' + active + '" data-pair-p="' + pr.poked +
        '" data-pair-s="' + pr.sensed + '" title="Calib ' + fmtVal(pr.cal, 3) +
        ' \u2192 On-Sky ' + fmtVal(pr.sky, 3) + '">m' + pr.poked + "\u2192m" + pr.sensed +
        " (" + sign + fmtVal(pr.sky, 2) + ")</button>";
    }).join("");
    Array.from(pairsEl.querySelectorAll("[data-pair-p]")).forEach(function(btn) {
      btn.addEventListener("click", function() {
        state.selPoked = parseInt(btn.getAttribute("data-pair-p"), 10) || 0;
        state.selSensed = parseInt(btn.getAttribute("data-pair-s"), 10) || 0;
        if (state.zoomN > 0 && (state.selPoked >= state.zoomN || state.selSensed >= state.zoomN)) {
          state.zoomN = 0;
          if (zoomSel) zoomSel.value = "0";
        }
        state.detailTab = "pair";
        syncDetailTabBtns();
        renderAll();
      });
    });
  }

  function syncDetailTabBtns() {
    detailTabBtns.forEach(function(b) {
      b.classList.toggle("active", b.getAttribute("data-srm-detail") === state.detailTab);
    });
  }

  function renderAll() {
    var st = currentStage();
    var hasCubes = Boolean(st.has_cubes && st._cal && st._sky);
    if (matrixBar) matrixBar.classList.toggle("hidden", !hasCubes);
    if (visGrid) visGrid.classList.toggle("hidden", !hasCubes);

    modeBtns.forEach(function(b) {
      b.classList.toggle("active", b.getAttribute("data-srm-mode") === state.mode);
    });

    var dtMs = st.dt_ms || 1.0;
    var isPeak = state.lag === st.z_sky_slice;
    if (lagReadout) {
      lagReadout.textContent = "z=" + state.lag + " (" + (state.lag * dtMs).toFixed(1) + " ms)" +
        (isPeak ? " \u2605 arrival" : "");
    }
    if (lagSlider) lagSlider.value = String(state.lag);

    if (hasCubes) {
      var nShow = activeN(st);
      var z = Math.min(Math.max(0, state.lag), stageSkyZ(st) - 1);
      var zc = clampCalZ(st, z);
      var calSteadyTag = z >= stageCalZ(st) ? " (steady)" : "";
      var showSingle = state.mode !== "side";
      if (visGrid) visGrid.classList.toggle("is-single", showSingle);

      if (state.mode === "side") {
        if (calWrap) calWrap.classList.remove("hidden");
        if (skyWrap) skyWrap.classList.remove("hidden");
        var vCal = computeSliceVmax(st, "cal", z, nShow);
        var vSky = computeSliceVmax(st, "sky", z, nShow);
        var vCommon = (!state.autoScale && !state.hideDiag) ? 1.05 : Math.max(vCal, vSky);
        if (calPill) calPill.textContent = "Calib z=" + zc + calSteadyTag;
        if (calTitle) calTitle.textContent = "Calibration selfRM (turb = 0, OL)";
        if (calMeta) calMeta.textContent = "\u00b1" + fmtScale(vCommon) + (state.hideDiag ? " (off-diag)" : "");
        if (skyPill) skyPill.textContent = "On-Sky z=" + z;
        if (skyTitle) {
          var sTxt = data.seeing_arcsec ? data.seeing_arcsec.toFixed(2) + '" seeing, ' : "";
          skyTitle.textContent = "On-Sky selfRM (" + sTxt + "CL)";
        }
        if (skyMeta) skyMeta.textContent = "\u00b1" + fmtScale(vCommon) + (state.hideDiag ? " (off-diag)" : "");
        state.geomCal = drawHeatmap(calCanvas, st, "cal", z, nShow, vCommon);
        state.geomSky = drawHeatmap(skyCanvas, st, "sky", z, nShow, vCommon);
      } else if (state.mode === "calib") {
        if (calWrap) calWrap.classList.remove("hidden");
        if (skyWrap) skyWrap.classList.add("hidden");
        var vC = computeSliceVmax(st, "cal", z, nShow);
        if (calPill) calPill.textContent = "Calib z=" + zc + calSteadyTag;
        if (calTitle) calTitle.textContent = "Calibration selfRM (turb = 0, Open-Loop)";
        if (calMeta) calMeta.textContent = "\u00b1" + fmtScale(vC);
        state.geomCal = drawHeatmap(calCanvas, st, "cal", z, nShow, vC);
        state.geomSky = null;
      } else if (state.mode === "onsky") {
        if (calWrap) calWrap.classList.add("hidden");
        if (skyWrap) skyWrap.classList.remove("hidden");
        var vS = computeSliceVmax(st, "sky", z, nShow);
        if (skyPill) skyPill.textContent = "On-Sky z=" + z;
        if (skyTitle) skyTitle.textContent = "On-Sky selfRM (Closed-Loop)";
        if (skyMeta) skyMeta.textContent = "\u00b1" + fmtScale(vS);
        state.geomCal = null;
        state.geomSky = drawHeatmap(skyCanvas, st, "sky", z, nShow, vS);
      } else {
        if (calWrap) calWrap.classList.add("hidden");
        if (skyWrap) skyWrap.classList.remove("hidden");
        var vD = computeSliceVmax(st, "diff", z, nShow);
        if (skyPill) skyPill.textContent = "\u0394 z=" + z;
        if (skyTitle) skyTitle.textContent = "Difference: On-Sky \u2212 Calibration selfRM";
        if (skyMeta) skyMeta.textContent = "\u00b1" + fmtScale(vD);
        state.geomCal = null;
        state.geomSky = drawHeatmap(skyCanvas, st, "diff", z, nShow, vD);
      }
      if (hintEl) {
        hintEl.textContent = "Hover any (j, i) cell for Calib vs. On-Sky values; click to pin pair (m" +
          state.selPoked + " \u2192 m" + state.selSensed + ") in the temporal & crosstalk inspector below.";
      }
    } else if (hintEl) {
      hintEl.textContent = "Showing 1D optical gain curves from metrics JSON (3D FITS cubes not present).";
    }

    drawDetailChart(st);
    renderStats(st);
    renderTopPairs(st);
  }

  function bindHeatmapEvents(canvas, tipEl, getGeom) {
    if (!canvas) return;
    function cellFromEvent(ev) {
      var g = getGeom();
      if (!g) return null;
      var rect = canvas.getBoundingClientRect();
      var x = ev.clientX - rect.left;
      var y = ev.clientY - rect.top;
      if (x < g.x0 || x >= g.x0 + g.size || y < g.y0 || y >= g.y0 + g.size) return null;
      var poked = Math.min(g.nShow - 1, Math.max(0, Math.floor(((x - g.x0) / g.size) * g.nShow)));
      var sensed = Math.min(g.nShow - 1, Math.max(0, g.nShow - 1 - Math.floor(((y - g.y0) / g.size) * g.nShow)));
      return { poked: poked, sensed: sensed, x: x, y: y, g: g };
    }
    canvas.addEventListener("mousemove", function(ev) {
      var hit = cellFromEvent(ev);
      if (!hit || !tipEl) {
        if (tipEl) tipEl.style.display = "none";
        return;
      }
      var st = currentStage();
      var n = st.cube_n;
      var z = hit.g.z;
      var zc = clampCalZ(st, z);
      var cv = getCubeVal(st._cal, n, zc, hit.poked, hit.sensed);
      var sv = getCubeVal(st._sky, n, z, hit.poked, hit.sensed);
      var dv = sv - cv;
      var calLbl = z >= stageCalZ(st) ? "Calib(z=" + zc + ")" : "Calib";
      var html = "<strong>DM m" + hit.poked + " \u2192 WFS m" + hit.sensed + "</strong> (z=" + z + ")<br>" +
        calLbl + ": " + fmtVal(cv, 4) + " &middot; On-Sky: " + fmtVal(sv, 4) + "<br>" +
        "\u0394(Sky\u2212Cal): " + (dv >= 0 ? "+" : "") + fmtVal(dv, 4);
      if (hit.poked === hit.sensed && Math.abs(cv) > 0.05) {
        html += " &middot; g_opt: <strong>" + fmtVal(sv / cv, 3) + "</strong>";
      }
      tipEl.innerHTML = html;
      tipEl.style.display = "block";
      var cw = canvas.clientWidth || 360;
      tipEl.style.left = Math.min(cw - 190, Math.max(8, hit.x + 12)) + "px";
      tipEl.style.top = Math.max(8, hit.y - 44) + "px";
    });
    canvas.addEventListener("mouseleave", function() {
      if (tipEl) tipEl.style.display = "none";
    });
    canvas.addEventListener("click", function(ev) {
      var hit = cellFromEvent(ev);
      if (!hit) return;
      state.selPoked = hit.poked;
      state.selSensed = hit.sensed;
      renderAll();
    });
  }

  function stopPlay() {
    state.playing = false;
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    if (playBtn) playBtn.textContent = "Play";
  }

  function togglePlay() {
    if (state.playing) {
      stopPlay();
      return;
    }
    state.playing = true;
    if (playBtn) playBtn.textContent = "Pause";
    var st0 = currentStage();
    var stepMs = stageSkyZ(st0) > 12 ? 280 : 550;
    state.playTimer = setInterval(function() {
      var st = currentStage();
      var nz = stageSkyZ(st);
      state.lag = (state.lag + 1) % nz;
      renderAll();
    }, stepMs);
  }

  modeBtns.forEach(function(btn) {
    btn.addEventListener("click", function() {
      state.mode = btn.getAttribute("data-srm-mode") || "side";
      renderAll();
    });
  });

  detailTabBtns.forEach(function(btn) {
    btn.addEventListener("click", function() {
      state.detailTab = btn.getAttribute("data-srm-detail") || "pair";
      syncDetailTabBtns();
      drawDetailChart(currentStage());
    });
  });

  if (lagSlider) {
    lagSlider.addEventListener("input", function() {
      stopPlay();
      state.lag = parseInt(lagSlider.value, 10) || 0;
      renderAll();
    });
  }
  if (lagPrevBtn) {
    lagPrevBtn.addEventListener("click", function() {
      stopPlay();
      var st = currentStage();
      var nz = stageSkyZ(st);
      state.lag = (state.lag - 1 + nz) % nz;
      renderAll();
    });
  }
  if (lagNextBtn) {
    lagNextBtn.addEventListener("click", function() {
      stopPlay();
      var st = currentStage();
      var nz = stageSkyZ(st);
      state.lag = (state.lag + 1) % nz;
      renderAll();
    });
  }
  if (lagPeakBtn) {
    lagPeakBtn.addEventListener("click", function() {
      stopPlay();
      var st = currentStage();
      state.lag = st.z_sky_slice != null ? st.z_sky_slice : 0;
      renderAll();
    });
  }
  if (playBtn) playBtn.addEventListener("click", togglePlay);
  if (zoomSel) {
    zoomSel.addEventListener("change", function() {
      state.zoomN = parseInt(zoomSel.value, 10) || 0;
      renderAll();
    });
  }
  if (cmapSel) {
    cmapSel.addEventListener("change", function() {
      state.cmap = cmapSel.value || "rdbu";
      renderAll();
    });
  }
  if (hideDiagCb) {
    hideDiagCb.addEventListener("change", function() {
      state.hideDiag = Boolean(hideDiagCb.checked);
      renderAll();
    });
  }
  if (autoScaleCb) {
    autoScaleCb.addEventListener("change", function() {
      state.autoScale = Boolean(autoScaleCb.checked);
      renderAll();
    });
  }

  bindHeatmapEvents(calCanvas, calTip, function() { return state.geomCal; });
  bindHeatmapEvents(skyCanvas, skyTip, function() { return state.geomSky; });

  var resizeTimer = null;
  window.addEventListener("resize", function() {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(renderAll, 100);
  });

  if (window.MutationObserver) {
    var obs = new MutationObserver(function() { renderAll(); });
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }

  selectStage(0);
})();
