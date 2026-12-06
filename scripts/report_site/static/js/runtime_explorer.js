/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */
/* Interactive Runtime Compute Timeline, Phase Profile, Process & SHM Explorers. */

(function() {
  var dataEl = document.getElementById("runtime-explorer-data");
  if (!dataEl) return;
  var rt = {};
  try { rt = JSON.parse(dataEl.textContent || "{}"); } catch (e) { return; }

  /* --- 1. Interactive Compute & Power Timeline (compute_timeseries.csv) --- */
  var tsCanvas = document.getElementById("rt-ts-canvas");
  var tsTip = document.getElementById("rt-ts-tooltip");
  var tsLegend = document.getElementById("rt-ts-legend");
  var tsReset = document.getElementById("rt-ts-reset");
  var tsPng = document.getElementById("rt-ts-png");
  var tsCsv = document.getElementById("rt-ts-csv");
  var tsPhaseCb = document.getElementById("rt-ts-phases");
  var tsBtns = Array.from(document.querySelectorAll("[data-rt-ts]"));
  var ts = rt.timeseries;

  if (tsCanvas && tsCanvas.getContext && ts && Array.isArray(ts.t_rel_s) && ts.t_rel_s.length > 1) {
    var activeKeys = {};
    tsBtns.forEach(function(b) {
      var k = b.getAttribute("data-rt-ts");
      if (k && b.classList.contains("active")) activeKeys[k] = true;
    });
    var SERIES_META = {
      gpu_util_pct: { label: "GPU SM [%]", color: "#7e22ce", scale: 1, unit: "%" },
      sim_cores: { label: "Sim CPU Cores", color: "#2563eb", scale: 1, unit: " cores" },
      gpu_power_w: { label: "GPU Power [W]", color: "#ea580c", scale: 1, unit: " W" },
      shm_bw_mb_s: { label: "SHM BW [MB/s]", color: "#059669", scale: 1, unit: " MB/s" },
      gpu_vram_mib: { label: "VRAM [GiB]", color: "#0891b2", scale: 1 / 1024, unit: " GiB" }
    };
    var PHASE_TINTS = {
      simulation: "rgba(126,34,206,0.10)",
      calibration: "rgba(180,83,9,0.11)",
      loop_operation: "rgba(3,105,161,0.11)",
      analysis: "rgba(4,120,87,0.10)"
    };
    var zRange = null, hoverT = null, drag = null, lastTsPlot = null;

    function isDark() {
      var attr = document.documentElement.getAttribute("data-theme");
      if (attr === "dark") return true;
      if (attr === "light") return false;
      return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
    }

    function drawTs(brushPx) {
      if (tsReset) tsReset.classList.toggle("hidden", !zRange);
      var xs = ts.t_rel_s;
      var xmin = zRange ? Math.max(xs[0], zRange.xmin) : xs[0];
      var xmax = zRange ? Math.min(xs[xs.length - 1], zRange.xmax) : xs[xs.length - 1];
      if (xmax <= xmin + 1e-6) { xmin = xs[0]; xmax = xs[xs.length - 1]; }
      var spanX = Math.max(xmax - xmin, 1e-6);

      var activeList = Object.keys(SERIES_META).filter(function(k) {
        return activeKeys[k] && Array.isArray(ts[k]) && ts[k].length === xs.length;
      });
      var yMax = 1;
      activeList.forEach(function(k) {
        var sc = SERIES_META[k].scale;
        for (var i = 0; i < xs.length; i++) {
          if (xs[i] < xmin || xs[i] > xmax) continue;
          var v = ts[k][i] * sc;
          if (isFinite(v) && v > yMax) yMax = v;
        }
      });
      yMax *= 1.1;

      var dpr = window.devicePixelRatio || 1;
      var w = tsCanvas.clientWidth || 760;
      var h = 290;
      tsCanvas.width = Math.round(w * dpr);
      tsCanvas.height = Math.round(h * dpr);
      var ctx = tsCanvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      var dark = isDark();
      var bg = dark ? "#0f172a" : "#ffffff";
      var grid = dark ? "#253349" : "#e2e8f0";
      var txt = dark ? "#cbd5e1" : "#475569";
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      var pad = { l: 58, r: 18, t: 24, b: 34 };
      var pw = Math.max(80, w - pad.l - pad.r);
      var ph = Math.max(60, h - pad.t - pad.b);

      /* Phase background spans */
      ctx.save();
      ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();
      if (tsPhaseCb && tsPhaseCb.checked && Array.isArray(ts.phase_spans)) {
        ts.phase_spans.forEach(function(sp) {
          if (sp.t1 < xmin || sp.t0 > xmax) return;
          var x0 = pad.l + ((Math.max(sp.t0, xmin) - xmin) / spanX) * pw;
          var x1 = pad.l + ((Math.min(sp.t1, xmax) - xmin) / spanX) * pw;
          ctx.fillStyle = PHASE_TINTS[sp.category] || PHASE_TINTS.loop_operation;
          ctx.fillRect(x0, pad.t, Math.max(1, x1 - x0), ph);
          if (x1 - x0 > 46) {
            ctx.fillStyle = txt;
            ctx.font = "10px ui-monospace, monospace";
            ctx.textAlign = "left"; ctx.textBaseline = "top";
            ctx.fillText(sp.id, x0 + 4, pad.t + 3);
          }
        });
      }
      ctx.restore();

      /* Grid & axes */
      ctx.strokeStyle = grid; ctx.fillStyle = txt;
      ctx.font = "11px ui-monospace, monospace";
      for (var gi = 0; gi <= 4; gi++) {
        var gy = pad.t + (ph * gi) / 4;
        ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
        var yv = yMax * (1 - gi / 4);
        ctx.textAlign = "right"; ctx.textBaseline = "middle";
        ctx.fillText(yv >= 100 ? yv.toFixed(0) : yv.toFixed(1), pad.l - 6, gy);
      }
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      for (var xi = 0; xi <= 5; xi++) {
        var gx = pad.l + (pw * xi) / 5;
        ctx.fillText((xmin + (spanX * xi) / 5).toFixed(0) + "s", gx, pad.t + ph + 6);
      }
      ctx.font = "600 12px system-ui, sans-serif";
      ctx.fillStyle = dark ? "#f1f5f9" : "#0f172a";
      ctx.textAlign = "left";
      ctx.fillText("Compute Telemetry vs Wall Time (drag to zoom · double-click reset)", pad.l, 6);

      /* Curves */
      ctx.save();
      ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();
      activeList.forEach(function(k) {
        var m = SERIES_META[k];
        ctx.strokeStyle = m.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        var started = false;
        for (var i = 0; i < xs.length; i++) {
          if (xs[i] < xmin - spanX * 0.05 || xs[i] > xmax + spanX * 0.05) continue;
          var v = ts[k][i] * m.scale;
          if (!isFinite(v)) { started = false; continue; }
          var px = pad.l + ((xs[i] - xmin) / spanX) * pw;
          var py = pad.t + (1 - v / yMax) * ph;
          if (!started) { ctx.moveTo(px, py); started = true; }
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      });

      if (hoverT !== null && hoverT >= xmin && hoverT <= xmax) {
        var cx = pad.l + ((hoverT - xmin) / spanX) * pw;
        ctx.strokeStyle = dark ? "rgba(148,163,184,0.65)" : "rgba(51,65,85,0.55)";
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke();
        ctx.setLineDash([]);
      }
      if (brushPx) {
        var bx0 = Math.max(pad.l, Math.min(brushPx.x0, brushPx.x1));
        var bx1 = Math.min(pad.l + pw, Math.max(brushPx.x0, brushPx.x1));
        if (bx1 - bx0 > 2) {
          ctx.fillStyle = dark ? "rgba(96,165,250,0.20)" : "rgba(37,99,235,0.14)";
          ctx.fillRect(bx0, pad.t, bx1 - bx0, ph);
          ctx.strokeStyle = dark ? "#60a5fa" : "#2563eb";
          ctx.strokeRect(bx0, pad.t, bx1 - bx0, ph);
        }
      }
      ctx.restore();

      lastTsPlot = { xmin: xmin, xmax: xmax, pad: pad, pw: pw, ph: ph, activeList: activeList };
      if (tsLegend) {
        tsLegend.innerHTML = '<div class="opt-legend-items">' + activeList.map(function(k) {
          var m = SERIES_META[k];
          return '<span class="opt-legend-item"><span class="opt-legend-swatch" style="border-top-style:solid;border-top-color:' + m.color + ';"></span>' + m.label + "</span>";
        }).join("") + "</div>";
      }
    }

    tsBtns.forEach(function(b) {
      b.addEventListener("click", function() {
        var k = b.getAttribute("data-rt-ts");
        if (!k) return;
        activeKeys[k] = !activeKeys[k];
        b.classList.toggle("active", activeKeys[k]);
        drawTs();
      });
    });
    if (tsPhaseCb) tsPhaseCb.addEventListener("change", function() { drawTs(); });
    if (tsReset) tsReset.addEventListener("click", function() { zRange = null; drawTs(); });
    tsCanvas.addEventListener("dblclick", function() { if (zRange) { zRange = null; drawTs(); } });
    tsCanvas.addEventListener("mousedown", function(ev) {
      if (ev.button !== 0 || !lastTsPlot) return;
      var rect = tsCanvas.getBoundingClientRect();
      var mx = ev.clientX - rect.left;
      if (mx < lastTsPlot.pad.l || mx > lastTsPlot.pad.l + lastTsPlot.pw) return;
      drag = { startPx: mx, curPx: mx };
    });
    window.addEventListener("mouseup", function() {
      if (!drag || !lastTsPlot) return;
      var d = drag; drag = null;
      if (Math.abs(d.curPx - d.startPx) >= 12) {
        var x0 = lastTsPlot.xmin + ((Math.min(d.startPx, d.curPx) - lastTsPlot.pad.l) / lastTsPlot.pw) * (lastTsPlot.xmax - lastTsPlot.xmin);
        var x1 = lastTsPlot.xmin + ((Math.max(d.startPx, d.curPx) - lastTsPlot.pad.l) / lastTsPlot.pw) * (lastTsPlot.xmax - lastTsPlot.xmin);
        if (x1 > x0 + 0.2) zRange = { xmin: x0, xmax: x1 };
      }
      drawTs();
    });
    tsCanvas.addEventListener("mousemove", function(ev) {
      if (!lastTsPlot) return;
      var rect = tsCanvas.getBoundingClientRect();
      var mx = ev.clientX - rect.left;
      if (drag) { drag.curPx = mx; drawTs({ x0: drag.startPx, x1: mx }); if (tsTip) tsTip.style.display = "none"; return; }
      if (mx < lastTsPlot.pad.l || mx > lastTsPlot.pad.l + lastTsPlot.pw) {
        hoverT = null; if (tsTip) tsTip.style.display = "none"; drawTs(); return;
      }
      hoverT = lastTsPlot.xmin + ((mx - lastTsPlot.pad.l) / lastTsPlot.pw) * (lastTsPlot.xmax - lastTsPlot.xmin);
      drawTs();
      if (!tsTip) return;
      var xs = ts.t_rel_s, best = 0, bestD = Infinity;
      for (var i = 0; i < xs.length; i++) {
        var dd = Math.abs(xs[i] - hoverT);
        if (dd < bestD) { bestD = dd; best = i; }
      }
      var ph = (ts.phase && ts.phase[best]) ? (" · " + ts.phase[best]) : "";
      var lines = ["<strong>t = " + xs[best].toFixed(1) + " s" + ph + "</strong>"];
      lastTsPlot.activeList.forEach(function(k) {
        var m = SERIES_META[k];
        var v = ts[k][best] * m.scale;
        if (isFinite(v)) {
          lines.push('<span style="color:' + m.color + '">&#9632;</span> ' + m.label + ": " + v.toFixed(1) + m.unit);
        }
      });
      tsTip.innerHTML = lines.join("<br>");
      tsTip.style.display = "block";
      tsTip.style.left = (mx > rect.width * 0.62 ? Math.max(8, mx - tsTip.offsetWidth - 14) : Math.min(rect.width - 210, mx + 14)) + "px";
      tsTip.style.top = "12px";
    });
    tsCanvas.addEventListener("mouseleave", function() {
      if (drag) return;
      hoverT = null; if (tsTip) tsTip.style.display = "none"; drawTs();
    });
    if (tsPng) {
      tsPng.addEventListener("click", function() {
        var a = document.createElement("a");
        a.download = "runtime_timeline.png";
        a.href = tsCanvas.toDataURL("image/png");
        a.click();
      });
    }
    if (tsCsv) {
      tsCsv.addEventListener("click", function() {
        if (!lastTsPlot) return;
        var cols = ["t_rel_s", "phase"].concat(lastTsPlot.activeList);
        var rows = [cols.join(",")];
        for (var i = 0; i < ts.t_rel_s.length; i++) {
          var tv = ts.t_rel_s[i];
          if (tv < lastTsPlot.xmin || tv > lastTsPlot.xmax) continue;
          var r = [tv, (ts.phase && ts.phase[i]) || ""];
          lastTsPlot.activeList.forEach(function(k) { r.push(ts[k][i]); });
          rows.push(r.join(","));
        }
        var blob = new Blob([rows.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
        var u = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.download = "runtime_timeline.csv"; a.href = u; a.click();
        setTimeout(function() { URL.revokeObjectURL(u); }, 1000);
      });
    }
    window.addEventListener("resize", function() { drawTs(); });
    window.addEventListener("cacao:themechange", function() { drawTs(); });
    drawTs();
  }

  /* --- 2. Phase Resource Profile Horizontal Bars --- */
  var barBox = document.getElementById("rt-phase-bars");
  var metricSel = document.getElementById("rt-phase-metric");
  var catLbls = {
    simulation: "Simulation",
    calibration: "Calibration",
    loop_operation: "Loop Operation",
    analysis: "Analysis"
  };
  if (barBox && metricSel && Array.isArray(rt.phases)) {
    function drawBars() {
      var m = metricSel.value;
      var rows = rt.phases.filter(function(p) { return p.id !== "overall"; });
      var maxV = Math.max.apply(
        null, rows.map(function(p) { return Number(p[m] || 0); }).concat([1e-6])
      );
      barBox.innerHTML = rows.map(function(p) {
        var v = Number(p[m] || 0);
        var pct = Math.min(100, (v / maxV) * 100);
        var cat = p.category || "loop_operation";
        var clbl = p.category_label || catLbls[cat] || cat;
        return '<div class="hbar-row"><div class="hbar-label">' +
          '<span class="cat-badge cat-' + cat + '"><span class="cat-dot"></span>' +
          clbl + '</span><code>' + p.id + '</code></div>' +
          '<div class="hbar-track"><div class="hbar-fill cat-' + cat + '" style="width:' +
          pct.toFixed(1) + '%"></div></div>' +
          '<span style="text-align:right;">' + v.toFixed(1) + "</span></div>";
      }).join("");
    }
    metricSel.addEventListener("change", drawBars);
    drawBars();
  }

  if (window.cacaoInitCatFilter) {
    window.cacaoInitCatFilter({
      tableId: "rt-proc-table",
      prefix: "rt-proc",
      searchId: "rt-proc-search",
      noun: "processes"
    });
  }

  var shmZeroBtn = document.getElementById("rt-shm-zero");
  var onlyZero = false;
  var shmFilter = window.cacaoInitCatFilter ? window.cacaoInitCatFilter({
    tableId: "rt-shm-table",
    prefix: "rt-shm",
    searchId: "rt-shm-search",
    noun: "streams",
    extraPred: function(tr) {
      return !onlyZero || parseInt(tr.getAttribute("data-readers") || "0", 10) === 0;
    }
  }) : null;
  if (shmZeroBtn) {
    shmZeroBtn.addEventListener("click", function() {
      onlyZero = !onlyZero;
      shmZeroBtn.classList.toggle("active", onlyZero);
      shmZeroBtn.setAttribute("aria-pressed", onlyZero ? "true" : "false");
      if (shmFilter) shmFilter.apply();
    });
  }
})();
