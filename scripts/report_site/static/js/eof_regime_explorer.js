/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

(function() {
  var dataEl = document.getElementById("eof-regime-explorer-data");
  if (!dataEl) return;
  var payload = {};
  try { payload = JSON.parse(dataEl.textContent || "{}"); } catch (e) { return; }
  var stages = payload.stages || {};
  var stageKeys = Object.keys(stages).filter(function(k) {
    return stages[k] && stages[k].trace && stages[k].trace.t_phys_s && stages[k].trace.t_phys_s.length > 0;
  });
  if (!stageKeys.length) return;

  var canvas = document.getElementById("eof-reg-canvas");
  var tip = document.getElementById("eof-reg-tooltip");
  var legendEl = document.getElementById("eof-reg-legend");
  var subCtrlsEl = document.getElementById("eof-reg-subctrls");
  if (!canvas || !canvas.getContext) return;

  var tabBtns = Array.from(document.querySelectorAll("[data-eof-tab]"));
  var stgBtns = Array.from(document.querySelectorAll("[data-eof-stg]"));
  var phaseBtns = Array.from(document.querySelectorAll("[data-eof-phase]"));

  var activeTab = tabBtns[0] ? tabBtns[0].getAttribute("data-eof-tab") : "shares";
  var activeStg = stgBtns[0] ? stgBtns[0].getAttribute("data-eof-stg") : stageKeys[0];
  if (!stages[activeStg]) activeStg = stageKeys[0];
  var activePhase = "all";   // "all" | "science" | "warmup"
  var mapPlane = "wind";     // "wind" (vx, vy) | "speed_see" (|v|, d3)
  var matMode = "share";     // "share" | "hard"
  var pinnedK = -1;          // -1 = none highlighted
  var lastState = null;

  var REG_COLORS = {
    R0: "#2563eb", R1: "#ea580c", R2: "#16a34a",
    R3: "#9333ea", R4: "#0891b2", R5: "#dc2626"
  };
  var REG_TINTS_LIGHT = {
    R0: "rgba(37,99,235,0.09)", R1: "rgba(234,88,12,0.09)", R2: "rgba(22,163,74,0.09)",
    R3: "rgba(147,51,234,0.09)", R4: "rgba(8,145,178,0.09)", R5: "rgba(220,38,38,0.09)"
  };
  var REG_TINTS_DARK = {
    R0: "rgba(96,165,250,0.12)", R1: "rgba(251,146,60,0.12)", R2: "rgba(74,222,128,0.12)",
    R3: "rgba(192,132,252,0.12)", R4: "rgba(34,211,238,0.12)", R5: "rgba(248,113,113,0.12)"
  };

  function isDarkMode() {
    var attr = document.documentElement.getAttribute("data-theme");
    if (attr === "dark") return true;
    if (attr === "light") return false;
    return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  }

  function themePalette() {
    var dark = isDarkMode();
    return {
      dark: dark,
      bg: dark ? "#0f172a" : "#ffffff",
      grid: dark ? "#334155" : "#e2e8f0",
      axis: dark ? "#64748b" : "#94a3b8",
      text: dark ? "#e2e8f0" : "#1e293b",
      muted: dark ? "#94a3b8" : "#64748b",
      zero: dark ? "#94a3b8" : "#475569",
      sciLine: dark ? "#f8fafc" : "#0f172a",
      tints: dark ? REG_TINTS_DARK : REG_TINTS_LIGHT
    };
  }

  function filteredIndices(tr) {
    var ph = tr.phase || [];
    var idx = [];
    for (var i = 0; i < tr.t_phys_s.length; i++) {
      if (activePhase === "all" || ph[i] === activePhase) idx.push(i);
    }
    if (!idx.length) {
      for (var j = 0; j < tr.t_phys_s.length; j++) idx.push(j);
    }
    return idx;
  }

  function renderSubControls(st) {
    if (!subCtrlsEl) return;
    var parts = [];
    var isWind = st.descriptor && st.descriptor.mode === "wind_seeing";
    if (activeTab === "map" && isWind) {
      parts.push(
        '<button type="button" class="chip-btn' + (mapPlane === "wind" ? " active" : "") + '" data-eof-map="wind">Wind Plane (Vx, Vy)</button>' +
        '<button type="button" class="chip-btn' + (mapPlane === "speed_see" ? " active" : "") + '" data-eof-map="speed_see">Speed vs Seeing</button>'
      );
    } else if (activeTab === "matrix") {
      parts.push(
        '<button type="button" class="chip-btn' + (matMode === "share" ? " active" : "") + '" data-eof-mat="share">Mean Retrieval Share %</button>' +
        '<button type="button" class="chip-btn' + (matMode === "hard" ? " active" : "") + '" data-eof-mat="hard">Hard Assignment %</button>'
      );
    }
    if (pinnedK >= 0) {
      parts.push('<button type="button" class="btn-sm" id="eof-reg-clear-pin">Clear Highlight (k=' + pinnedK + ")</button>");
    }
    subCtrlsEl.innerHTML = parts.join("");
    Array.from(subCtrlsEl.querySelectorAll("[data-eof-map]")).forEach(function(b) {
      b.addEventListener("click", function() {
        mapPlane = b.getAttribute("data-eof-map");
        draw();
      });
    });
    Array.from(subCtrlsEl.querySelectorAll("[data-eof-mat]")).forEach(function(b) {
      b.addEventListener("click", function() {
        matMode = b.getAttribute("data-eof-mat");
        draw();
      });
    });
    var clr = document.getElementById("eof-reg-clear-pin");
    if (clr) {
      clr.addEventListener("click", function() {
        pinnedK = -1;
        draw();
      });
    }
  }

  function renderLegend(st) {
    if (!legendEl) return;
    var ancs = st.anchors || [];
    var isWind = st.descriptor && st.descriptor.mode === "wind_seeing";
    var items = [];
    if (activeTab === "shares" || activeTab === "map" || activeTab === "memory" || activeTab === "matrix") {
      ancs.forEach(function(a) {
        var activeCls = (pinnedK === a.k) ? " style=\"outline:2px solid " + a.color + ";border-radius:6px;padding:1px 6px;cursor:pointer;\"" : " style=\"cursor:pointer;padding:1px 4px;\"";
        var dim = (pinnedK >= 0 && pinnedK !== a.k) ? "opacity:0.42;" : "";
        var wTag = a.first_phase === "warmup" ? "W" : "S";
        var extra = (isWind && a.is_modal_bootstrap)
          ? "modal pre-WL"
          : (isWind
            ? ((a.wind_speed_mps || 0).toFixed(1) + " m/s, " + (a.wind_dir_deg || 0).toFixed(0) + "&deg;")
            : ("d0=" + a.desc[0].toFixed(2)));
        items.push(
          '<span class="opt-legend-item" data-eof-k="' + a.k + '"' + activeCls + ">" +
          '<span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:' + a.color + ";" + dim + 'margin-right:4px;vertical-align:middle;"></span>' +
          '<span style="' + dim + '"><strong>k=' + a.k + "</strong> &rarr; " + a.mapped_regime +
          ' <span class="muted">(' + a.mapped_purity_pct.toFixed(0) + "%, " + wTag + ", " + extra + ", sci " + a.mean_share_science_pct.toFixed(1) + "%)</span></span></span>"
        );
      });
      if (activeTab === "memory") {
        items.push('<span class="opt-legend-item"><span class="opt-legend-swatch" style="border-top-style:solid;border-top-color:#0f172a;border-top-width:2.5px;"></span>Total Σ w_eff</span>');
        items.push('<span class="opt-legend-item"><span class="opt-legend-swatch" style="border-top-style:dashed;border-top-color:#dc2626;"></span>Active Blended N_eff</span>');
        items.push('<span class="opt-legend-item"><span class="opt-legend-swatch" style="border-top-style:dotted;border-top-color:#64748b;"></span>NBtrain Cap</span>');
      }
      if (activeTab === "shares") {
        items.push('<span class="opt-legend-item"><span class="muted">&#9650; Wind-layer switch &middot; Click any cluster chip to highlight</span></span>');
      }
    } else if (activeTab === "perf") {
      var dims = (st.descriptor && st.descriptor.dims) ? st.descriptor.dims : [];
      var dcols = ["#2563eb", "#ea580c", "#16a34a", "#9333ea"];
      dims.forEach(function(dm, di) {
        items.push(
          '<span class="opt-legend-item"><span class="opt-legend-swatch" style="border-top-style:solid;border-top-color:' + dcols[di] + ';"></span>' +
          dm.label + (dm.unit ? " [" + dm.unit + "]" : "") + "</span>"
        );
      });
      items.push('<span class="opt-legend-item"><span class="opt-legend-swatch" style="border-top-style:solid;border-top-color:#0284c7;"></span>OOS ΔVar [%]</span>');
      items.push('<span class="opt-legend-item"><span class="opt-legend-swatch" style="border-top-style:dashed;border-top-color:#93c5fd;"></span>In-Sample ΔVar [%]</span>');
      items.push('<span class="opt-legend-item"><span class="opt-legend-swatch" style="border-top-style:dotted;border-top-color:#dc2626;"></span>Overfit Ratio</span>');
    }
    legendEl.innerHTML = '<div class="opt-legend-items">' + items.join("") + "</div>";
    Array.from(legendEl.querySelectorAll("[data-eof-k]")).forEach(function(el) {
      el.addEventListener("click", function() {
        var kk = parseInt(el.getAttribute("data-eof-k"), 10);
        pinnedK = (pinnedK === kk) ? -1 : kk;
        draw();
      });
    });
  }

  function drawRegimeBackdrop(ctx, st, pal, pad, pw, ph, tmin, tmax, showLabels) {
    var segs = st.segments || [];
    var spanT = Math.max(tmax - tmin, 1e-6);
    segs.forEach(function(seg) {
      var t0 = Math.max(seg.t_start_s, tmin);
      var t1 = Math.min(seg.t_end_s, tmax);
      if (t1 <= t0 + 1e-3) return;
      var x0 = pad.l + ((t0 - tmin) / spanT) * pw;
      var x1 = pad.l + ((t1 - tmin) / spanT) * pw;
      ctx.fillStyle = pal.tints[seg.id] || "rgba(148,163,184,0.08)";
      ctx.fillRect(x0, pad.t, x1 - x0, ph);
      if (t0 > tmin + 0.15 && Math.abs(t0) > 0.15) {
        ctx.save();
        ctx.strokeStyle = pal.axis;
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x0, pad.t);
        ctx.lineTo(x0, pad.t + ph);
        ctx.stroke();
        ctx.restore();
      }
      if (showLabels && (x1 - x0) >= 34) {
        ctx.save();
        ctx.font = "bold 10.5px sans-serif";
        ctx.fillStyle = REG_COLORS[seg.id] || pal.text;
        ctx.textAlign = "center";
        var tag = (seg.phase === "warmup" ? "W:" : "") + seg.id;
        ctx.fillText(tag, 0.5 * (x0 + x1), pad.t - 5);
        ctx.restore();
      }
    });
    if (tmin < -0.15 && tmax > 0.15) {
      var xZero = pad.l + ((0.0 - tmin) / spanT) * pw;
      ctx.save();
      ctx.strokeStyle = pal.sciLine;
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(xZero, pad.t);
      ctx.lineTo(xZero, pad.t + ph);
      ctx.stroke();
      ctx.font = "bold 10px sans-serif";
      ctx.fillStyle = pal.sciLine;
      ctx.textAlign = "left";
      ctx.fillText("Science t=0", xZero + 4, pad.t + 12);
      ctx.restore();
    }
  }

  function drawShares(ctx, st, pal, w, h) {
    var tr = st.trace;
    var ancs = st.anchors || [];
    var idx = filteredIndices(tr);
    var tmin = tr.t_phys_s[idx[0]];
    var tmax = tr.t_phys_s[idx[idx.length - 1]];
    if (tmax <= tmin) tmax = tmin + 1;
    var spanT = tmax - tmin;
    var pad = { l: 58, r: 22, t: 36, b: 38 };
    var pw = Math.max(80, w - pad.l - pad.r);
    var ph = Math.max(80, h - pad.t - pad.b);

    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = pal.text;
    ctx.textAlign = "left";
    ctx.fillText(st.label + " — Cluster Retrieval Proportions π_k(t) [%]", pad.l, 15);

    drawRegimeBackdrop(ctx, st, pal, pad, pw, ph, tmin, tmax, true);

    // Stacked polygons
    var K = ancs.length;
    if (K > 0 && tr.shares && tr.shares.length >= K) {
      var cumPrev = new Array(idx.length).fill(0);
      for (var k = 0; k < K; k++) {
        var cumNext = new Array(idx.length);
        for (var ii = 0; ii < idx.length; ii++) {
          var rowI = idx[ii];
          var val = (tr.shares[k][rowI] || 0) * 100.0;
          cumNext[ii] = Math.min(100.0, cumPrev[ii] + val);
        }
        ctx.save();
        var alpha = (pinnedK >= 0 && pinnedK !== k) ? 0.22 : 0.84;
        ctx.globalAlpha = alpha;
        ctx.fillStyle = ancs[k].color;
        ctx.beginPath();
        for (var a = 0; a < idx.length; a++) {
          var px = pad.l + ((tr.t_phys_s[idx[a]] - tmin) / spanT) * pw;
          var py = pad.t + ((100.0 - cumNext[a]) / 100.0) * ph;
          if (a === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        for (var b = idx.length - 1; b >= 0; b--) {
          var px2 = pad.l + ((tr.t_phys_s[idx[b]] - tmin) / spanT) * pw;
          var py2 = pad.t + ((100.0 - cumPrev[b]) / 100.0) * ph;
          ctx.lineTo(px2, py2);
        }
        ctx.closePath();
        ctx.fill();
        if (pinnedK === k) {
          ctx.globalAlpha = 1.0;
          ctx.strokeStyle = pal.sciLine;
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
        ctx.restore();
        cumPrev = cumNext;
      }
    }

    // Wind-layer switches along bottom
    var swTimes = (st.memory && st.memory.wl_switch_times_s) ? st.memory.wl_switch_times_s : [];
    ctx.fillStyle = pal.sciLine;
    swTimes.forEach(function(tsw) {
      if (tsw < tmin || tsw > tmax) return;
      var sx = pad.l + ((tsw - tmin) / spanT) * pw;
      var sy = pad.t + ph - 2;
      ctx.beginPath();
      ctx.moveTo(sx, sy - 7);
      ctx.lineTo(sx - 4, sy);
      ctx.lineTo(sx + 4, sy);
      ctx.closePath();
      ctx.fill();
    });

    // Grid + axes
    ctx.font = "11px sans-serif";
    ctx.strokeStyle = pal.grid;
    ctx.fillStyle = pal.muted;
    for (var gi = 0; gi <= 4; gi++) {
      var gy = pad.t + (ph * gi) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, gy);
      ctx.lineTo(pad.l + pw, gy);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText((100 - gi * 25) + "%", pad.l - 6, gy + 4);
    }
    for (var xi = 0; xi <= 6; xi++) {
      var gx = pad.l + (pw * xi) / 6;
      var tv = tmin + (spanT * xi) / 6;
      ctx.textAlign = "center";
      ctx.fillText(tv.toFixed(1) + "s", gx, pad.t + ph + 16);
    }
    ctx.textAlign = "center";
    ctx.fillText("Physical Time t [s]  (< 0 Warmup | ≥ 0 Science)", pad.l + pw / 2, h - 6);

    return { kind: "time", pad: pad, pw: pw, ph: ph, tmin: tmin, tmax: tmax, idx: idx, st: st };
  }

  function drawMap(ctx, st, pal, w, h) {
    var tr = st.trace;
    var ancs = st.anchors || [];
    var idx = filteredIndices(tr);
    var isWind = st.descriptor && st.descriptor.mode === "wind_seeing";
    var useSpeedSee = isWind && mapPlane === "speed_see";
    var pad = { l: 64, r: 26, t: 32, b: 42 };
    var pw = Math.max(80, w - pad.l - pad.r);
    var ph = Math.max(80, h - pad.t - pad.b);

    var bootKs = {};
    if (isWind) {
      ancs.forEach(function(a) { if (a.is_modal_bootstrap) bootKs[a.k] = true; });
    }
    var plotIdx = idx.filter(function(ri) { return !bootKs[tr.cur_k[ri]]; });
    if (!plotIdx.length) plotIdx = idx;
    var xs = [], ys = [];
    plotIdx.forEach(function(ri) {
      if (useSpeedSee) {
        xs.push(Math.hypot(tr.desc_0[ri], tr.desc_1[ri]));
        ys.push(tr.desc_3[ri]);
      } else {
        xs.push(tr.desc_0[ri]);
        ys.push(tr.desc_1[ri]);
      }
    });
    var plotAncs = ancs.filter(function(a) { return !(isWind && a.is_modal_bootstrap); });
    if (!plotAncs.length) plotAncs = ancs;
    var cxs = [], cys = [];
    plotAncs.forEach(function(a) {
      if (useSpeedSee) {
        cxs.push(a.wind_speed_mps || Math.hypot(a.desc[0], a.desc[1]));
        cys.push(a.desc[3]);
      } else {
        cxs.push(a.desc[0]);
        cys.push(a.desc[1]);
      }
    });

    var allX = xs.concat(cxs), allY = ys.concat(cys);
    if (isWind && !useSpeedSee) { allX.push(0); allY.push(0); }
    var xmin = Math.min.apply(null, allX), xmax = Math.max.apply(null, allX);
    var ymin = Math.min.apply(null, allY), ymax = Math.max.apply(null, allY);
    var rlim = (st.memory && st.memory.rlim) ? st.memory.rlim : 0;
    var padX = Math.max((xmax - xmin) * 0.16, isWind && !useSpeedSee ? rlim * 0.55 : 0.4);
    var padY = Math.max((ymax - ymin) * 0.16, isWind && !useSpeedSee ? rlim * 0.55 : 0.4);
    xmin -= padX; xmax += padX; ymin -= padY; ymax += padY;

    // Equal aspect ratio for Wind Plane (Vx, Vy)
    if (isWind && !useSpeedSee) {
      var rx = (xmax - xmin) / pw;
      var ry = (ymax - ymin) / ph;
      var r = Math.max(rx, ry);
      var cxMid = 0.5 * (xmin + xmax), cyMid = 0.5 * (ymin + ymax);
      xmin = cxMid - 0.5 * r * pw; xmax = cxMid + 0.5 * r * pw;
      ymin = cyMid - 0.5 * r * ph; ymax = cyMid + 0.5 * r * ph;
    }
    var spanX = Math.max(xmax - xmin, 1e-6);
    var spanY = Math.max(ymax - ymin, 1e-6);
    function toX(v) { return pad.l + ((v - xmin) / spanX) * pw; }
    function toY(v) { return pad.t + ((ymax - v) / spanY) * ph; }

    var xLbl = useSpeedSee ? "Mean Wind Speed |V| [m/s]"
      : (isWind ? "Mean Wind Velocity Vx [m/s] (desc[0])" : (st.descriptor.dims[0].label + " (desc[0])"));
    var yLbl = useSpeedSee ? "Mid-Order Seeing Proxy 1.5·ln(RMS_mid)"
      : (isWind ? "Mean Wind Velocity Vy [m/s] (desc[1])" : (st.descriptor.dims[1].label + " (desc[1])"));

    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = pal.text;
    ctx.textAlign = "left";
    ctx.fillText(st.label + " — " + (useSpeedSee ? "Wind Speed vs. Seeing Proxy Space" : (isWind ? "Wind-Plane Cluster Library (dashed = rlim=" + rlim + ")" : "Descriptor-Space Cluster Map")), pad.l, 16);

    // Grid
    ctx.font = "11px sans-serif";
    ctx.strokeStyle = pal.grid;
    ctx.fillStyle = pal.muted;
    for (var gi = 0; gi <= 4; gi++) {
      var gy = pad.t + (ph * gi) / 4;
      var yv = ymax - (spanY * gi) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(yv.toFixed(1), pad.l - 6, gy + 4);
    }
    for (var xi = 0; xi <= 5; xi++) {
      var gx = pad.l + (pw * xi) / 5;
      var xv = xmin + (spanX * xi) / 5;
      ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(xv.toFixed(1), gx, pad.t + ph + 16);
    }
    ctx.textAlign = "center";
    ctx.fillText(xLbl, pad.l + pw / 2, h - 6);
    ctx.save();
    ctx.translate(14, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLbl, 0, 0);
    ctx.restore();

    if (isWind && !useSpeedSee) {
      ctx.strokeStyle = pal.axis;
      ctx.lineWidth = 1;
      if (xmin < 0 && xmax > 0) {
        ctx.beginPath(); ctx.moveTo(toX(0), pad.t); ctx.lineTo(toX(0), pad.t + ph); ctx.stroke();
      }
      if (ymin < 0 && ymax > 0) {
        ctx.beginPath(); ctx.moveTo(pad.l, toY(0)); ctx.lineTo(pad.l + pw, toY(0)); ctx.stroke();
      }
    }

    // Trajectory line
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, pw, ph);
    ctx.clip();

    ctx.strokeStyle = pal.dark ? "rgba(148,163,184,0.28)" : "rgba(100,116,139,0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (var ti = 0; ti < plotIdx.length; ti++) {
      var tx = toX(xs[ti]), ty = toY(ys[ti]);
      if (ti === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
    }
    ctx.stroke();

    // Scatter chunks
    var hitPts = [];
    for (var pi = 0; pi < plotIdx.length; pi++) {
      var ri = plotIdx[pi];
      var rid = tr.gt_regime[ri];
      var col = REG_COLORS[rid] || "#64748b";
      var px = toX(xs[pi]), py = toY(ys[pi]);
      var isWarm = tr.phase[ri] === "warmup";
      var dimPt = (pinnedK >= 0 && tr.cur_k[ri] !== pinnedK);
      ctx.globalAlpha = dimPt ? 0.16 : 0.78;
      ctx.beginPath();
      ctx.arc(px, py, isWarm ? 3.2 : 3.6, 0, Math.PI * 2);
      if (isWarm) {
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.25;
        ctx.stroke();
      } else {
        ctx.fillStyle = col;
        ctx.fill();
      }
      hitPts.push({ kind: "chunk", x: px, y: py, ri: ri });
    }
    ctx.globalAlpha = 1.0;

    // Anchors + rlim circles + wind arrows
    var maxFr = Math.max.apply(null, plotAncs.map(function(a) { return a.cum_frames || 1; }).concat([1]));
    var hitAnchors = [];
    plotAncs.forEach(function(a, ai) {
      var ax = toX(cxs[ai]), ay = toY(cys[ai]);
      var dimA = (pinnedK >= 0 && pinnedK !== a.k);
      ctx.save();
      ctx.globalAlpha = dimA ? 0.25 : 1.0;
      if (isWind && !useSpeedSee && rlim > 0.05) {
        var rPx = (rlim / spanX) * pw;
        ctx.strokeStyle = a.color;
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1.1;
        ctx.globalAlpha = dimA ? 0.12 : 0.42;
        ctx.beginPath();
        ctx.arc(ax, ay, rPx, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = dimA ? 0.25 : 0.6;
        ctx.beginPath();
        ctx.moveTo(toX(0), toY(0));
        ctx.lineTo(ax, ay);
        ctx.stroke();
        ctx.globalAlpha = dimA ? 0.25 : 1.0;
      }
      var rad = 6.5 + 6.5 * Math.sqrt((a.cum_frames || 0) / maxFr);
      ctx.fillStyle = a.color;
      ctx.strokeStyle = pal.sciLine;
      ctx.lineWidth = (pinnedK === a.k) ? 2.4 : 1.4;
      ctx.beginPath();
      ctx.moveTo(ax, ay - rad);
      ctx.lineTo(ax + rad, ay);
      ctx.lineTo(ax, ay + rad);
      ctx.lineTo(ax - rad, ay);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.font = "bold 10.5px sans-serif";
      ctx.fillStyle = pal.text;
      ctx.textAlign = "left";
      ctx.fillText("k=" + a.k + "→" + a.mapped_regime, ax + rad + 4, ay + 3);
      ctx.restore();
      hitAnchors.push({ kind: "anchor", x: ax, y: ay, anchor: a });
    });
    ctx.restore();

    return { kind: "map", pad: pad, pw: pw, ph: ph, hitAnchors: hitAnchors, hitPts: hitPts, st: st };
  }

  function drawMemory(ctx, st, pal, w, h) {
    var tr = st.trace;
    var ancs = st.anchors || [];
    var idx = filteredIndices(tr);
    var tmin = tr.t_phys_s[idx[0]], tmax = tr.t_phys_s[idx[idx.length - 1]];
    if (tmax <= tmin) tmax = tmin + 1;
    var spanT = tmax - tmin;
    var nbtK = ((st.memory && st.memory.nbtrain_fr) ? st.memory.nbtrain_fr : 12000) / 1000.0;
    var ymax = nbtK;
    idx.forEach(function(ri) {
      ymax = Math.max(ymax, (tr.w_mem_total[ri] || 0) / 1000.0, (tr.w_emp[ri] || 0) / 1000.0);
    });
    ymax = ymax * 1.15 + 0.5;

    var pad = { l: 62, r: 22, t: 36, b: 38 };
    var pw = Math.max(80, w - pad.l - pad.r);
    var ph = Math.max(80, h - pad.t - pad.b);

    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = pal.text;
    ctx.textAlign = "left";
    ctx.fillText(st.label + " — EOF/MEM Effective Sample Memory [×10³ frames]", pad.l, 15);

    drawRegimeBackdrop(ctx, st, pal, pad, pw, ph, tmin, tmax, true);

    function px(t) { return pad.l + ((t - tmin) / spanT) * pw; }
    function py(v) { return pad.t + ((ymax - v) / ymax) * ph; }

    ctx.font = "11px sans-serif";
    ctx.strokeStyle = pal.grid;
    ctx.fillStyle = pal.muted;
    for (var gi = 0; gi <= 4; gi++) {
      var gy = pad.t + (ph * gi) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(((ymax * (4 - gi)) / 4).toFixed(1) + "k", pad.l - 6, gy + 4);
    }
    for (var xi = 0; xi <= 6; xi++) {
      var gx = pad.l + (pw * xi) / 6;
      ctx.textAlign = "center";
      ctx.fillText((tmin + (spanT * xi) / 6).toFixed(1) + "s", gx, pad.t + ph + 16);
    }
    ctx.textAlign = "center";
    ctx.fillText("Physical Time t [s]  (< 0 Warmup | ≥ 0 Science)", pad.l + pw / 2, h - 6);

    // NBtrain reference line
    ctx.save();
    ctx.strokeStyle = pal.axis;
    ctx.setLineDash([3, 4]);
    ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(pad.l, py(nbtK)); ctx.lineTo(pad.l + pw, py(nbtK)); ctx.stroke();
    ctx.fillStyle = pal.muted;
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "right";
    ctx.fillText("NBtrain = " + nbtK.toFixed(0) + "k", pad.l + pw - 4, py(nbtK) - 4);
    ctx.restore();

    // Per-cluster w_eff[k]
    ancs.forEach(function(a) {
      var arr = (tr.w_eff && tr.w_eff[a.k]) ? tr.w_eff[a.k] : null;
      if (!arr) return;
      ctx.save();
      ctx.strokeStyle = a.color;
      ctx.lineWidth = (pinnedK === a.k) ? 2.5 : 1.4;
      ctx.globalAlpha = (pinnedK >= 0 && pinnedK !== a.k) ? 0.22 : 0.88;
      ctx.beginPath();
      idx.forEach(function(ri, ii) {
        var x = px(tr.t_phys_s[ri]), y = py((arr[ri] || 0) / 1000.0);
        if (ii === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    });

    // Total Library Memory & Active Blended N_eff
    function drawLine(arr, color, lw, dash) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      idx.forEach(function(ri, ii) {
        var x = px(tr.t_phys_s[ri]), y = py((arr[ri] || 0) / 1000.0);
        if (ii === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }
    drawLine(tr.w_mem_total, pal.sciLine, 2.2, []);
    drawLine(tr.w_emp, "#dc2626", 1.8, [6, 3]);
    var maxPri = Math.max.apply(null, idx.map(function(ri) { return tr.w_prior[ri] || 0; }));
    if (maxPri > 50) drawLine(tr.w_prior, "#0891b2", 1.2, [4, 2, 1, 2]);

    return { kind: "time", pad: pad, pw: pw, ph: ph, tmin: tmin, tmax: tmax, idx: idx, st: st };
  }

  function drawPerf(ctx, st, pal, w, h) {
    var tr = st.trace;
    var idx = filteredIndices(tr);
    var tmin = tr.t_phys_s[idx[0]], tmax = tr.t_phys_s[idx[idx.length - 1]];
    if (tmax <= tmin) tmax = tmin + 1;
    var spanT = tmax - tmin;
    var padL = 62, padR = 52;
    var pw = Math.max(80, w - padL - padR);
    var gap = 28;
    var topPad = { l: padL, r: padR, t: 32, b: 0 };
    var ph1 = Math.floor((h - 32 - 38 - gap) * 0.48);
    var botPad = { l: padL, r: padR, t: 32 + ph1 + gap, b: 38 };
    var ph2 = h - botPad.t - botPad.b;

    ctx.font = "bold 11.5px sans-serif";
    ctx.fillStyle = pal.text;
    ctx.textAlign = "left";
    ctx.fillText(st.label + " — Live 4D Regime Descriptor (top) & Predictive ΔVar / Overfit (bottom)", padL, 14);

    drawRegimeBackdrop(ctx, st, pal, topPad, pw, ph1, tmin, tmax, true);
    drawRegimeBackdrop(ctx, st, pal, botPad, pw, ph2, tmin, tmax, false);

    function px(t) { return padL + ((t - tmin) / spanT) * pw; }

    // Top strip: desc_0..3
    var dArrs = [tr.desc_0, tr.desc_1, tr.desc_2, tr.desc_3];
    var dCols = ["#2563eb", "#ea580c", "#16a34a", "#9333ea"];
    var dMin = Infinity, dMax = -Infinity;
    dArrs.forEach(function(arr) {
      idx.forEach(function(ri) {
        if (isFinite(arr[ri])) { dMin = Math.min(dMin, arr[ri]); dMax = Math.max(dMax, arr[ri]); }
      });
    });
    if (!isFinite(dMin)) { dMin = -1; dMax = 1; }
    var dPad = (dMax - dMin) * 0.12 || 0.5;
    dMin -= dPad; dMax += dPad;
    var dSpan = Math.max(dMax - dMin, 1e-6);

    ctx.font = "10.5px sans-serif";
    ctx.strokeStyle = pal.grid;
    ctx.fillStyle = pal.muted;
    for (var g1 = 0; g1 <= 3; g1++) {
      var gy1 = topPad.t + (ph1 * g1) / 3;
      ctx.beginPath(); ctx.moveTo(padL, gy1); ctx.lineTo(padL + pw, gy1); ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText((dMax - (dSpan * g1) / 3).toFixed(1), padL - 6, gy1 + 4);
    }
    dArrs.forEach(function(arr, di) {
      ctx.strokeStyle = dCols[di];
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      idx.forEach(function(ri, ii) {
        var x = px(tr.t_phys_s[ri]);
        var y = topPad.t + ((dMax - arr[ri]) / dSpan) * ph1;
        if (ii === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });

    // Bottom strip: OOS & In-sample ΔVar [%] + right axis Overfit Ratio
    var vMin = 0, vMax = 10;
    idx.forEach(function(ri) {
      if (tr.eof_active[ri] >= 1.5) {
        if (isFinite(tr.var_red_oos_pct[ri])) { vMin = Math.min(vMin, tr.var_red_oos_pct[ri]); vMax = Math.max(vMax, tr.var_red_oos_pct[ri]); }
        if (isFinite(tr.var_red_in_pct[ri])) { vMin = Math.min(vMin, tr.var_red_in_pct[ri]); vMax = Math.max(vMax, tr.var_red_in_pct[ri]); }
      }
    });
    vMin = Math.min(0, Math.floor((vMin - 4) / 5) * 5);
    vMax = Math.max(20, Math.ceil((vMax + 5) / 5) * 5);
    var vSpan = Math.max(vMax - vMin, 1);

    ctx.strokeStyle = pal.grid;
    ctx.fillStyle = pal.muted;
    for (var g2 = 0; g2 <= 3; g2++) {
      var gy2 = botPad.t + (ph2 * g2) / 3;
      ctx.beginPath(); ctx.moveTo(padL, gy2); ctx.lineTo(padL + pw, gy2); ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText((vMax - (vSpan * g2) / 3).toFixed(0) + "%", padL - 6, gy2 + 4);
    }
    if (vMin < 0 && vMax > 0) {
      var zy = botPad.t + ((vMax - 0) / vSpan) * ph2;
      ctx.save(); ctx.strokeStyle = pal.zero; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(padL, zy); ctx.lineTo(padL + pw, zy); ctx.stroke();
      ctx.restore();
    }

    function drawPerfSeries(arr, color, lw, dash, minVal, maxVal) {
      var sp = Math.max(maxVal - minVal, 1e-6);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      var started = false;
      idx.forEach(function(ri) {
        if (tr.eof_active[ri] < 1.5 || !isFinite(arr[ri])) { started = false; return; }
        var x = px(tr.t_phys_s[ri]);
        var y = botPad.t + ((maxVal - arr[ri]) / sp) * ph2;
        y = Math.max(botPad.t, Math.min(botPad.t + ph2, y));
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }
    drawPerfSeries(tr.var_red_in_pct, "#93c5fd", 1.3, [5, 3], vMin, vMax);
    drawPerfSeries(tr.var_red_oos_pct, "#0284c7", 2.0, [], vMin, vMax);
    drawPerfSeries(tr.overfit_ratio, "#dc2626", 1.25, [2, 3], 0.4, 1.6);

    // Right axis ticks for Overfit Ratio
    ctx.fillStyle = "#dc2626";
    ctx.textAlign = "left";
    [0.4, 0.8, 1.2, 1.6].forEach(function(ov) {
      var oy = botPad.t + ((1.6 - ov) / 1.2) * ph2;
      ctx.fillText(ov.toFixed(1) + "×", padL + pw + 5, oy + 4);
    });

    ctx.fillStyle = pal.muted;
    for (var xi = 0; xi <= 6; xi++) {
      var gx = padL + (pw * xi) / 6;
      ctx.textAlign = "center";
      ctx.fillText((tmin + (spanT * xi) / 6).toFixed(1) + "s", gx, botPad.t + ph2 + 16);
    }
    ctx.textAlign = "center";
    ctx.fillText("Physical Time t [s]  (< 0 Warmup | ≥ 0 Science)", padL + pw / 2, h - 6);

    return { kind: "time", pad: { l: padL, r: padR, t: topPad.t, b: botPad.b }, pw: pw, ph: h - topPad.t - botPad.b, tmin: tmin, tmax: tmax, idx: idx, st: st };
  }

  function drawMatrix(ctx, st, pal, w, h) {
    var mats = (st.regime_mapping && st.regime_mapping.matrices) ? st.regime_mapping.matrices : {};
    var m = mats[activePhase] || mats.science || mats.all;
    var ancs = st.anchors || [];
    if (!m || !m.regimes || !m.regimes.length || !ancs.length) {
      ctx.fillStyle = pal.muted;
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No regime mapping data available for this phase.", w / 2, h / 2);
      return { kind: "none" };
    }
    var regs = m.regimes;
    var rLbls = m.regime_labels || regs;
    var nR = regs.length, nK = ancs.length;
    var prim = (matMode === "share") ? m.mean_share_pct : m.hard_assign_pct;
    var sec = (matMode === "share") ? m.hard_assign_pct : m.mean_share_pct;

    var pad = { l: 138, r: 28, t: 42, b: 56 };
    var pw = Math.max(120, w - pad.l - pad.r);
    var ph = Math.max(120, h - pad.t - pad.b);
    var cw = pw / nK;
    var ch = ph / nR;

    var modeTitle = (matMode === "share") ? "Mean Retrieval Share π_k [%]" : "Hard Assignment cur_k [%]";
    var phTitle = activePhase === "all" ? "Warmup + Science" : (activePhase === "science" ? "Science Only" : "Warmup Only");
    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = pal.text;
    ctx.textAlign = "left";
    ctx.fillText(st.label + " — Regime → Cluster Matrix: " + modeTitle + " (" + phTitle + ")", pad.l, 18);

    var cells = [];
    var isWind = st.descriptor && st.descriptor.mode === "wind_seeing";
    for (var ri = 0; ri < nR; ri++) {
      var ry = pad.t + ri * ch;
      ctx.fillStyle = REG_COLORS[regs[ri]] || pal.text;
      ctx.font = "bold 11.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(regs[ri] + " (n=" + m.n_chunks[ri] + ")", pad.l - 10, ry + ch / 2 - 2);
      ctx.fillStyle = pal.muted;
      ctx.font = "10px sans-serif";
      var shortLbl = String(rLbls[ri] || "").slice(0, 20);
      ctx.fillText(shortLbl, pad.l - 10, ry + ch / 2 + 12);

      for (var ki = 0; ki < nK; ki++) {
        var cx = pad.l + ki * cw;
        var val = (prim[ri] && prim[ri][ki] != null) ? prim[ri][ki] : 0;
        var sval = (sec[ri] && sec[ri][ki] != null) ? sec[ri][ki] : 0;
        var frac = Math.max(0, Math.min(1, val / 100.0));
        var bgCol = pal.dark
          ? ("rgba(59,130,246," + (0.08 + 0.80 * frac).toFixed(3) + ")")
          : ("rgba(37,99,235," + (0.04 + 0.84 * frac).toFixed(3) + ")");
        ctx.fillStyle = bgCol;
        ctx.fillRect(cx + 2, ry + 2, cw - 4, ch - 4);
        ctx.strokeStyle = (pinnedK === ki) ? ancs[ki].color : pal.grid;
        ctx.lineWidth = (pinnedK === ki) ? 2.4 : 1;
        ctx.strokeRect(cx + 2, ry + 2, cw - 4, ch - 4);

        var darkText = (!pal.dark && frac < 0.52);
        ctx.fillStyle = darkText ? "#0f172a" : "#ffffff";
        ctx.textAlign = "center";
        ctx.font = (val >= 15 ? "bold " : "") + "12.5px sans-serif";
        ctx.fillText(val >= 0.1 ? (val.toFixed(1) + "%") : "0%", cx + cw / 2, ry + ch / 2 + (sval >= 0.5 ? -2 : 4));
        if (sval >= 0.5 || val >= 0.5) {
          ctx.font = "10px sans-serif";
          ctx.globalAlpha = 0.82;
          ctx.fillText("(" + (matMode === "share" ? "hard " : "share ") + sval.toFixed(0) + "%)", cx + cw / 2, ry + ch / 2 + 13);
          ctx.globalAlpha = 1.0;
        }
        cells.push({
          x0: cx, y0: ry, x1: cx + cw, y1: ry + ch,
          ri: ri, ki: ki, rid: regs[ri], rLbl: rLbls[ri],
          nChunks: m.n_chunks[ri], sharePct: m.mean_share_pct[ri][ki], hardPct: m.hard_assign_pct[ri][ki],
          anchor: ancs[ki]
        });
      }
    }

    // Column labels
    for (var k2 = 0; k2 < nK; k2++) {
      var a = ancs[k2];
      var lx = pad.l + (k2 + 0.5) * cw;
      var wTag = a.first_phase === "warmup" ? "W" : "S";
      ctx.fillStyle = a.color;
      ctx.fillRect(lx - 20, pad.t + ph + 8, 40, 4);
      ctx.fillStyle = pal.text;
      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("k=" + a.k + " (" + wTag + ")", lx, pad.t + ph + 26);
      ctx.fillStyle = pal.muted;
      ctx.font = "10px sans-serif";
      ctx.fillText(
        (isWind && a.is_modal_bootstrap)
          ? "pre-WL"
          : (isWind ? ((a.wind_speed_mps || 0).toFixed(1) + "m/s " + (a.wind_dir_deg || 0).toFixed(0) + "°") : ("→" + a.mapped_regime)),
        lx,
        pad.t + ph + 40
      );
    }

    return { kind: "matrix", cells: cells, st: st };
  }

  function draw() {
    var st = stages[activeStg];
    if (!st) return;
    renderSubControls(st);
    renderLegend(st);

    var dpr = window.devicePixelRatio || 1;
    var w = canvas.clientWidth || 780;
    var h = (activeTab === "perf" || activeTab === "map") ? 390 : 350;
    canvas.style.height = h + "px";
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    var ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    var pal = themePalette();
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, w, h);

    if (activeTab === "shares") lastState = drawShares(ctx, st, pal, w, h);
    else if (activeTab === "map") lastState = drawMap(ctx, st, pal, w, h);
    else if (activeTab === "memory") lastState = drawMemory(ctx, st, pal, w, h);
    else if (activeTab === "perf") lastState = drawPerf(ctx, st, pal, w, h);
    else lastState = drawMatrix(ctx, st, pal, w, h);
  }

  // Hover & click interactions
  if (tip) {
    canvas.addEventListener("mousemove", function(ev) {
      if (!lastState || lastState.kind === "none") { tip.style.display = "none"; return; }
      var rect = canvas.getBoundingClientRect();
      var mx = ev.clientX - rect.left;
      var my = ev.clientY - rect.top;
      var st = lastState.st;
      var lines = [];

      if (lastState.kind === "time") {
        var pad = lastState.pad;
        if (mx < pad.l || mx > pad.l + lastState.pw) { tip.style.display = "none"; return; }
        var tHover = lastState.tmin + ((mx - pad.l) / lastState.pw) * (lastState.tmax - lastState.tmin);
        var tr = st.trace;
        var best = lastState.idx[0], bestD = Infinity;
        for (var i = 0; i < lastState.idx.length; i++) {
          var ri = lastState.idx[i];
          var d = Math.abs(tr.t_phys_s[ri] - tHover);
          if (d < bestD) { bestD = d; best = ri; }
        }
        var phTag = tr.phase[best] === "warmup" ? "Warmup" : "Science";
        lines.push("<strong>t = " + tr.t_phys_s[best].toFixed(2) + " s</strong> (" + phTag + " &middot; <strong>" + tr.gt_regime[best] + "</strong>)");
        lines.push("Active writer: <code>cur_k=" + tr.cur_k[best] + "</code> &middot; K=" + tr.k_used[best] + " &middot; WL sw=" + tr.wl_switches[best]);
        if (activeTab === "shares") {
          (st.anchors || []).forEach(function(a) {
            var sh = ((tr.shares[a.k] && tr.shares[a.k][best]) || 0) * 100.0;
            var we = (tr.w_eff[a.k] && tr.w_eff[a.k][best]) || 0;
            if (sh >= 0.2 || a.k === tr.cur_k[best]) {
              lines.push('<span style="color:' + a.color + '">&#9632;</span> k=' + a.k + " (&rarr;" + a.mapped_regime + "): <strong>" + sh.toFixed(1) + "%</strong> <span class=\"muted\">(w_eff " + (we / 1000).toFixed(1) + "k)</span>");
            }
          });
        } else if (activeTab === "memory") {
          var nbt = (st.memory && st.memory.nbtrain_fr) ? st.memory.nbtrain_fr : 12000;
          lines.push("Total Library Σw_eff: <strong>" + (tr.w_mem_total[best] / 1000).toFixed(2) + "k</strong> (" + (tr.w_mem_total[best] / nbt).toFixed(2) + "&times; NBtrain)");
          lines.push("Active Blended N_eff: <strong>" + (tr.w_emp[best] / 1000).toFixed(2) + "k</strong> (" + (tr.w_emp[best] / nbt).toFixed(2) + "&times; NBtrain)");
          if (tr.w_prior[best] > 0) lines.push("Physics Prior n_prior: <code>" + tr.w_prior[best].toFixed(0) + "</code>");
          (st.anchors || []).forEach(function(a) {
            var we = (tr.w_eff[a.k] && tr.w_eff[a.k][best]) || 0;
            if (we > 1) lines.push('<span style="color:' + a.color + '">&#9632;</span> k=' + a.k + ": <code>" + (we / 1000).toFixed(2) + "k</code>");
          });
        } else {
          var isWind = st.descriptor && st.descriptor.mode === "wind_seeing";
          if (isWind) {
            var spd = Math.hypot(tr.desc_0[best], tr.desc_1[best]);
            var ang = (Math.atan2(tr.desc_1[best], tr.desc_0[best]) * 180 / Math.PI + 360) % 360;
            lines.push("Wind: <code>" + spd.toFixed(1) + " m/s @ " + ang.toFixed(0) + "&deg;</code> (σ_v=" + tr.desc_2[best].toFixed(1) + ", see=" + tr.desc_3[best].toFixed(2) + ")");
          } else {
            lines.push("Desc: <code>[" + tr.desc_0[best].toFixed(2) + ", " + tr.desc_1[best].toFixed(2) + ", " + tr.desc_2[best].toFixed(2) + ", " + tr.desc_3[best].toFixed(2) + "]</code>");
          }
          lines.push("OOS ΔVar: <strong>" + tr.var_red_oos_pct[best].toFixed(1) + "%</strong> &middot; In-Sample: " + tr.var_red_in_pct[best].toFixed(1) + "% &middot; Overfit: " + tr.overfit_ratio[best].toFixed(3));
        }
      } else if (lastState.kind === "map") {
        var nearA = null, bestAD = 20;
        lastState.hitAnchors.forEach(function(h) {
          var d = Math.hypot(mx - h.x, my - h.y);
          if (d < bestAD) { bestAD = d; nearA = h.anchor; }
        });
        if (nearA) {
          var isW = st.descriptor && st.descriptor.mode === "wind_seeing" && !nearA.is_modal_bootstrap;
          lines.push('<span style="color:' + nearA.color + '">&#9670;</span> <strong>Cluster k=' + nearA.k + " &rarr; " + nearA.mapped_regime + "</strong> (" + nearA.mapped_purity_pct.toFixed(1) + "% purity)");
          if (isW) {
            lines.push("Wind: <code>" + (nearA.wind_speed_mps || 0).toFixed(2) + " m/s @ " + (nearA.wind_dir_deg || 0).toFixed(0) + "&deg;</code> (Vx=" + (nearA.vx_mps || 0).toFixed(1) + ", Vy=" + (nearA.vy_mps || 0).toFixed(1) + ", σ_v=" + (nearA.v_std_mps || 0).toFixed(1) + ")");
            lines.push("Seeing proxy: <code>" + (nearA.seeing_log_rms || 0).toFixed(2) + "</code>");
          } else if (nearA.is_modal_bootstrap) {
            lines.push("Type: <code>Modal bootstrap (pre-windlayers)</code>");
          }
          lines.push("Spawn: <code>t=" + nearA.first_t_s.toFixed(1) + "s</code> (" + nearA.first_phase + ", " + nearA.first_gt_regime + ")");
          lines.push("Science share: <strong>" + nearA.mean_share_science_pct.toFixed(1) + "%</strong> mean / " + nearA.peak_share_science_pct.toFixed(1) + "% peak");
          lines.push("Memory: <code>w_eff=" + (nearA.w_eff_final / 1000).toFixed(1) + "k</code> &middot; " + nearA.cum_frames + " frames");
        } else {
          var nearP = null, bestPD = 12;
          lastState.hitPts.forEach(function(p) {
            var d = Math.hypot(mx - p.x, my - p.y);
            if (d < bestPD) { bestPD = d; nearP = p; }
          });
          if (!nearP) { tip.style.display = "none"; return; }
          var ri2 = nearP.ri, tr2 = st.trace;
          lines.push("<strong>Chunk t = " + tr2.t_phys_s[ri2].toFixed(2) + " s</strong> (" + tr2.phase[ri2] + " &middot; " + tr2.gt_regime[ri2] + ")");
          lines.push("Assigned to <code>k=" + tr2.cur_k[ri2] + "</code> &middot; d=[" + tr2.desc_0[ri2].toFixed(1) + ", " + tr2.desc_1[ri2].toFixed(1) + ", " + tr2.desc_2[ri2].toFixed(1) + ", " + tr2.desc_3[ri2].toFixed(2) + "]");
        }
      } else if (lastState.kind === "matrix") {
        var hitC = null;
        for (var ci = 0; ci < lastState.cells.length; ci++) {
          var c = lastState.cells[ci];
          if (mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1) { hitC = c; break; }
        }
        if (!hitC) { tip.style.display = "none"; return; }
        var a2 = hitC.anchor;
        lines.push("<strong>" + hitC.rid + " (" + hitC.rLbl + ") &times; Cluster k=" + a2.k + "</strong>");
        lines.push("Mean Retrieval Share π_k: <strong>" + hitC.sharePct.toFixed(1) + "%</strong>");
        lines.push("Hard Assignment cur_k: <strong>" + hitC.hardPct.toFixed(1) + "%</strong> (" + hitC.nChunks + " chunks)");
        lines.push("Cluster k=" + a2.k + " origin: " + a2.first_phase + " (" + a2.first_gt_regime + ", t=" + a2.first_t_s.toFixed(1) + "s)");
        if (st.descriptor && st.descriptor.mode === "wind_seeing" && !a2.is_modal_bootstrap) {
          lines.push("Centroid wind: <code>" + (a2.wind_speed_mps || 0).toFixed(1) + " m/s @ " + (a2.wind_dir_deg || 0).toFixed(0) + "&deg;</code>");
        } else if (a2.is_modal_bootstrap) {
          lines.push("Origin type: <code>Modal bootstrap (pre-windlayers)</code>");
        }
      }

      if (!lines.length) { tip.style.display = "none"; return; }
      tip.innerHTML = lines.join("<br>");
      tip.style.display = "block";
      tip.style.left = Math.min(rect.width - 260, Math.max(8, mx + 14)) + "px";
      tip.style.top = Math.min(rect.height - 120, Math.max(8, my + 10)) + "px";
    });
    canvas.addEventListener("mouseleave", function() { tip.style.display = "none"; });
    canvas.addEventListener("click", function(ev) {
      if (!lastState) return;
      var rect = canvas.getBoundingClientRect();
      var mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      if (lastState.kind === "map") {
        var nearA = null, bestD = 20;
        lastState.hitAnchors.forEach(function(h) {
          var d = Math.hypot(mx - h.x, my - h.y);
          if (d < bestD) { bestD = d; nearA = h.anchor; }
        });
        if (nearA) { pinnedK = (pinnedK === nearA.k) ? -1 : nearA.k; draw(); }
      } else if (lastState.kind === "matrix") {
        for (var ci = 0; ci < lastState.cells.length; ci++) {
          var c = lastState.cells[ci];
          if (mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1) {
            pinnedK = (pinnedK === c.ki) ? -1 : c.ki;
            draw();
            break;
          }
        }
      }
    });
  }

  tabBtns.forEach(function(btn) {
    btn.addEventListener("click", function() {
      activeTab = btn.getAttribute("data-eof-tab");
      tabBtns.forEach(function(b) { b.classList.toggle("active", b === btn); });
      draw();
    });
  });
  stgBtns.forEach(function(btn) {
    btn.addEventListener("click", function() {
      activeStg = btn.getAttribute("data-eof-stg");
      pinnedK = -1;
      stgBtns.forEach(function(b) { b.classList.toggle("active", b === btn); });
      draw();
    });
  });
  phaseBtns.forEach(function(btn) {
    btn.addEventListener("click", function() {
      activePhase = btn.getAttribute("data-eof-phase");
      phaseBtns.forEach(function(b) { b.classList.toggle("active", b === btn); });
      draw();
    });
  });

  window.addEventListener("resize", draw);
  window.addEventListener("cacao:themechange", draw);
  var obs = new MutationObserver(draw);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  draw();
})();
