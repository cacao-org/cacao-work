/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */
/* Interactive Modal Residual Variance Budget & Ground-Truth Reconciliation Explorer. */

(function() {
  var dataEl = document.getElementById("modalbudget-explorer-data");
  if (!dataEl) return;
  var payload = {};
  try { payload = JSON.parse(dataEl.textContent || "{}"); } catch (e) { return; }
  var stages = payload.stages || {};
  var stageKeys = Object.keys(stages).filter(function(k) {
    return stages[k] && stages[k].t && stages[k].t.length > 0;
  });
  if (!stageKeys.length) return;

  var canvas = document.getElementById("mb-canvas");
  var tip = document.getElementById("mb-tooltip");
  var legendEl = document.getElementById("mb-legend");
  var bandsEl = document.getElementById("mb-live-bands");
  var resetBtn = document.getElementById("mb-reset-zoom");
  var pngBtn = document.getElementById("mb-export-png");
  var nopfChk = document.getElementById("mb-show-nopf");
  if (!canvas || !canvas.getContext) return;

  var tabBtns = Array.from(document.querySelectorAll("[data-mb-tab]"));
  var stgBtns = Array.from(document.querySelectorAll("[data-mb-stg]"));
  var activeTab = tabBtns[0] ? tabBtns[0].getAttribute("data-mb-tab") : "stack_var";
  var activeStg = stageKeys[0];
  var showNoPF = !nopfChk || nopfChk.checked;
  var zoomRange = null;
  var hoverIdx = -1;
  var dragState = null;

  var COL = {
    phot: "#2563eb",
    ron: "#06b6d4",
    lag: "#f97316",
    dc: "#eab308",
    vib: "#e11d48",
    tot: "#111827",
    nopf: "#6b7280",
    ovsh: "#991b1b",
    cgap: "#f59e0b",
    petal: "#8b5cf6",
    dc_ncpa: "#ec4899",
    mid_oob: "#94a3b8",
    fit: "#cbd5e1",
    clos: "#1d4ed8",
    ef: "#0f766e",
    rho: "#b45309"
  };

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function themeColors() {
    var dark = isDark();
    return {
      bg: dark ? "#0f172a" : "#ffffff",
      grid: dark ? "rgba(148,163,184,0.16)" : "rgba(15,23,42,0.10)",
      axis: dark ? "#94a3b8" : "#475569",
      text: dark ? "#e2e8f0" : "#0f172a",
      totLine: dark ? "#f8fafc" : "#111827",
      inLine: dark ? "#38bdf8" : "#0284c7",
      cross: dark ? "rgba(248,250,252,0.45)" : "rgba(15,23,42,0.35)"
    };
  }

  function rms(v) { return Math.sqrt(Math.max(v || 0, 0)); }

  function visibleIndices(t) {
    var i0 = 0, i1 = t.length - 1;
    if (zoomRange) {
      while (i0 < t.length - 1 && t[i0] < zoomRange.xmin) i0++;
      while (i1 > i0 && t[i1] > zoomRange.xmax) i1--;
    }
    return [i0, Math.max(i0, i1)];
  }

  function updateBandsPanel(sd, idx) {
    if (!bandsEl) return;
    var bands = sd.bands || [];
    if (!bands.length) { bandsEl.innerHTML = ""; return; }
    var useIdx = (idx >= 0 && idx < sd.t.length) ? idx : (sd.t.length - 1);
    var tVal = sd.t[useIdx];
    var html = '<div style="font-size:0.82rem;margin-bottom:0.35rem;">'
      + '<strong>Radial Mode-Band Breakdown at <code>t = ' + tVal.toFixed(2) + ' s</code></strong> '
      + '<span class="muted">(hover chart to scrub time)</span></div>'
      + '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:0.45rem;">';
    for (var b = 0; b < bands.length; b++) {
      var bd = bands[b];
      var vTot = bd.tot_var[useIdx] || 0;
      var vPh = bd.phot_var[useIdx] || 0;
      var vRn = bd.ron_var[useIdx] || 0;
      var vLg = bd.lag_var[useIdx] || 0;
      var sTot = Math.max(vTot, 1e-6);
      var pPh = Math.min(100, 100 * vPh / sTot);
      var pRn = Math.min(100 - pPh, 100 * vRn / sTot);
      var pLg = Math.min(100 - pPh - pRn, 100 * vLg / sTot);
      html += '<div style="padding:0.4rem 0.55rem;border:1px solid var(--border);border-radius:6px;background:var(--surface-2);">'
        + '<div style="display:flex;justify-content:space-between;font-size:0.78rem;">'
        + '<code>' + bd.label + '</code><strong>' + rms(vTot).toFixed(1) + ' nm</strong></div>'
        + '<div style="height:7px;border-radius:4px;overflow:hidden;display:flex;margin:4px 0;background:rgba(148,163,184,0.22);">'
        + '<span style="width:' + pPh.toFixed(1) + '%;background:' + COL.phot + ';"></span>'
        + '<span style="width:' + pRn.toFixed(1) + '%;background:' + COL.ron + ';"></span>'
        + '<span style="width:' + pLg.toFixed(1) + '%;background:' + COL.lag + ';"></span>'
        + '</div>'
        + '<div class="muted" style="font-size:0.71rem;">Ph ' + rms(vPh).toFixed(1)
        + ' · RN ' + rms(vRn).toFixed(1) + ' · Lag ' + rms(vLg).toFixed(1) + '</div>'
        + '</div>';
    }
    html += '</div>';
    bandsEl.innerHTML = html;
  }

  function render() {
    var sd = stages[activeStg];
    if (!sd || !sd.t || !sd.t.length) return;
    var tc = themeColors();
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = canvas.getBoundingClientRect();
    var W = Math.max(420, Math.round(rect.width || 860));
    var H = 340;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.height = H + "px";

    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, W, H);

    var pad = { l: 64, r: (activeTab === "qa" ? 60 : 20), t: 22, b: 36 };
    var pw = W - pad.l - pad.r;
    var ph = H - pad.t - pad.b;

    var t = sd.t;
    var rng = visibleIndices(t);
    var i0 = rng[0], i1 = rng[1];
    var xmin = zoomRange ? zoomRange.xmin : t[0];
    var xmax = zoomRange ? zoomRange.xmax : t[t.length - 1];
    if (xmax <= xmin) xmax = xmin + 1;

    function xPos(tv) { return pad.l + ((tv - xmin) / (xmax - xmin)) * pw; }

    var hasGT = !!(sd.gt && sd.gt.gt_tot_var && sd.gt.gt_tot_var.length === t.length);
    var tab = (activeTab === "gt_reconcile" && !hasGT) ? "stack_var" : activeTab;

    var ymin = 0, ymax = 1;
    var legendItems = [];

    if (tab === "stack_var") {
      ymax = 10;
      for (var i = i0; i <= i1; i++) {
        var tv = sd.tot_sky_var[i] || 0;
        if (showNoPF && sd.nopf_tot_var) tv = Math.max(tv, sd.nopf_tot_var[i] || 0);
        if (tv > ymax) ymax = tv;
      }
      ymax *= 1.15;
    } else if (tab === "rms") {
      ymax = 5;
      for (var i = i0; i <= i1; i++) {
        var rv = rms(sd.tot_sky_var[i]);
        if (showNoPF && sd.nopf_tot_var) rv = Math.max(rv, rms(sd.nopf_tot_var[i]));
        if (rv > ymax) ymax = rv;
      }
      ymax *= 1.15;
    } else if (tab === "gt_reconcile") {
      var vals = [];
      for (var i = i0; i <= i1; i++) vals.push(sd.gt.gt_tot_var[i] || 0);
      vals.sort(function(a, b) { return a - b; });
      var p98 = vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.98))] || 100;
      ymax = Math.max(p98 * 1.28, 100);
    } else if (tab === "qa") {
      ymin = 0.4; ymax = 1.45;
    }

    function yPos(v) {
      var clamped = Math.max(ymin, Math.min(ymax, v));
      return pad.t + ph - ((clamped - ymin) / (ymax - ymin)) * ph;
    }

    // Grid & axes
    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = tc.axis;
    for (var gy = 0; gy <= 5; gy++) {
      var yv = ymin + (ymax - ymin) * (gy / 5);
      var yy = yPos(yv);
      ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(pad.l + pw, yy); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      var ytxt = (tab === "qa") ? yv.toFixed(2) : (yv >= 1000 ? (yv / 1000).toFixed(1) + "k" : yv.toFixed(0));
      ctx.fillText(ytxt, pad.l - 7, yy);
    }
    for (var gx = 0; gx <= 6; gx++) {
      var xv = xmin + (xmax - xmin) * (gx / 6);
      var xx = xPos(xv);
      ctx.beginPath(); ctx.moveTo(xx, pad.t); ctx.lineTo(xx, pad.t + ph); ctx.stroke();
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(xv.toFixed(1) + "s", xx, pad.t + ph + 7);
    }

    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();

    function drawStack(layers) {
      var n = i1 - i0 + 1;
      var base = new Float64Array(n);
      for (var li = 0; li < layers.length; li++) {
        var lay = layers[li];
        var next = new Float64Array(n);
        for (var j = 0; j < n; j++) next[j] = base[j] + Math.max(0, lay.arr[i0 + j] || 0);
        ctx.beginPath();
        for (var j = 0; j < n; j++) {
          var px = xPos(t[i0 + j]), py = yPos(next[j]);
          if (j === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        for (var j = n - 1; j >= 0; j--) {
          ctx.lineTo(xPos(t[i0 + j]), yPos(base[j]));
        }
        ctx.closePath();
        ctx.fillStyle = lay.col;
        ctx.globalAlpha = 0.82;
        ctx.fill();
        ctx.globalAlpha = 1.0;
        base = next;
        legendItems.push({ col: lay.col, lbl: lay.lbl });
      }
    }

    function drawLine(arr, col, lw, dash, mapFn) {
      ctx.beginPath();
      ctx.strokeStyle = col;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash || []);
      for (var i = i0; i <= i1; i++) {
        var val = mapFn ? mapFn(arr[i]) : arr[i];
        var px = xPos(t[i]), py = yPos(val);
        if (i === i0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (tab === "stack_var") {
      drawStack([
        { arr: sd.phot_var, col: COL.phot, lbl: "Photon Noise" },
        { arr: sd.ron_var, col: COL.ron, lbl: "Readout Noise" },
        { arr: sd.lag_pred_var, col: COL.lag, lbl: "Lag / Pred Error" },
        { arr: sd.dc_leak_var, col: COL.dc, lbl: "DC / Leak" },
        { arr: sd.vib_var, col: COL.vib, lbl: "Narrowband Vib" }
      ]);
      drawLine(sd.tot_sky_var, tc.totLine, 2.0);
      legendItems.push({ col: tc.totLine, lbl: "Total Sky [nm²]" });
      if (showNoPF && sd.nopf_tot_var) {
        drawLine(sd.nopf_tot_var, COL.nopf, 1.6, [5, 4]);
        legendItems.push({ col: COL.nopf, lbl: "No-PF Counterfactual" });
      }
    } else if (tab === "rms") {
      if (showNoPF && sd.nopf_tot_var) {
        drawLine(sd.nopf_tot_var, COL.nopf, 1.6, [5, 4], rms);
        legendItems.push({ col: COL.nopf, lbl: "No-PF Total [nm]" });
      }
      drawLine(sd.tot_sky_var, tc.totLine, 2.2, [], rms);
      drawLine(sd.lag_pred_var, COL.lag, 1.8, [], rms);
      drawLine(sd.phot_var, COL.phot, 1.8, [], rms);
      drawLine(sd.ron_var, COL.ron, 1.5, [], rms);
      drawLine(sd.vib_var, COL.vib, 1.4, [], rms);
      drawLine(sd.dc_leak_var, COL.dc, 1.3, [], rms);
      if (sd.overshoot_nm) {
        drawLine(sd.overshoot_nm, COL.ovsh, 1.2, [2, 3]);
        legendItems.push({ col: COL.ovsh, lbl: "Overshoot (subset)" });
      }
      legendItems.unshift(
        { col: tc.totLine, lbl: "Total Sky" },
        { col: COL.lag, lbl: "Lag / Pred" },
        { col: COL.phot, lbl: "Photon" },
        { col: COL.ron, lbl: "RON" },
        { col: COL.vib, lbl: "Vib" },
        { col: COL.dc, lbl: "DC / Leak" }
      );
    } else if (tab === "gt_reconcile") {
      var gt = sd.gt;
      var tlmPR = t.map(function(_, idx) { return (sd.phot_var[idx] || 0) + (sd.ron_var[idx] || 0); });
      var tlmDyn = t.map(function(_, idx) {
        return (sd.lag_pred_var[idx] || 0) + (sd.dc_leak_var[idx] || 0) + (sd.vib_var[idx] || 0);
      });
      var layers = [
        { arr: tlmPR, col: COL.phot, lbl: "Tlm Phot+RON" },
        { arr: tlmDyn, col: COL.lag, lbl: "Tlm Lag+DC+Vib" },
        { arr: gt.gt_colored_wfs_gap_var, col: COL.cgap, lbl: "WFS-Blind Colored" },
        { arr: gt.gt_stg_pet_var, col: COL.petal, lbl: "Island Petal Piston" },
        { arr: gt.gt_stg_dc_var, col: COL.dc_ncpa, lbl: "Static DC / NCPA" }
      ];
      if (gt.gt_mid_oob_var && Math.max.apply(null, gt.gt_mid_oob_var) > 20) {
        layers.push({ arr: gt.gt_mid_oob_var, col: COL.mid_oob, lbl: "Stg1 Rim 23-30 c/p" });
      }
      layers.push({ arr: gt.gt_fit_var, col: COL.fit, lbl: "Fitting >30 c/p" });
      drawStack(layers);
      drawLine(gt.gt_tot_var, tc.totLine, 2.0);
      drawLine(gt.gt_stg_in_var, tc.inLine, 1.5, [5, 3]);
      legendItems.push({ col: tc.totLine, lbl: "GT Total Pupil" });
      legendItems.push({ col: tc.inLine, lbl: "GT In-Stage Basis" });
    } else if (tab === "qa") {
      // Reference line at 1.0
      ctx.strokeStyle = tc.axis; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(pad.l, yPos(1.0)); ctx.lineTo(pad.l + pw, yPos(1.0)); ctx.stroke();
      ctx.setLineDash([]);
      drawLine(sd.closure_ratio, COL.clos, 2.0);
      drawLine(sd.emp_vs_fisher, COL.ef, 1.7, [5, 3]);
      legendItems.push({ col: COL.clos, lbl: "Linear Closure (WFS_obs/WFS_mod)" });
      legendItems.push({ col: COL.ef, lbl: "Emp HF / Fisher wfsRecVar" });
      // Right-axis WFS rho(d) mapped [-0.22, +0.22] -> [pad.t+ph, pad.t]
      if (sd.wfs_rho_d) {
        ctx.beginPath();
        ctx.strokeStyle = COL.rho;
        ctx.lineWidth = 1.4;
        for (var i = i0; i <= i1; i++) {
          var rv = Math.max(-0.22, Math.min(0.22, sd.wfs_rho_d[i] || 0));
          var py = pad.t + ph - ((rv + 0.22) / 0.44) * ph;
          if (i === i0) ctx.moveTo(xPos(t[i]), py); else ctx.lineTo(xPos(t[i]), py);
        }
        ctx.stroke();
        legendItems.push({ col: COL.rho, lbl: "WFS lag-d ρ(d) [right axis ±0.22]" });
      }
    }

    // Drag zoom selection overlay
    if (dragState && Math.abs(dragState.x1 - dragState.x0) > 5) {
      var sx = Math.min(dragState.x0, dragState.x1);
      var sw = Math.abs(dragState.x1 - dragState.x0);
      ctx.fillStyle = "rgba(37,99,235,0.16)";
      ctx.fillRect(sx, pad.t, sw, ph);
    }

    // Hover crosshair
    if (hoverIdx >= i0 && hoverIdx <= i1) {
      var hx = xPos(t[hoverIdx]);
      ctx.strokeStyle = tc.cross;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();

    // Y-axis unit label
    ctx.save();
    ctx.fillStyle = tc.axis;
    ctx.font = "11px system-ui, sans-serif";
    ctx.translate(15, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    var yLbl = (tab === "rms") ? "RMS [nm OPD]" : (tab === "qa" ? "Ratio" : "Variance [nm²]");
    ctx.fillText(yLbl, 0, 0);
    ctx.restore();

    if (tab === "qa") {
      ctx.fillStyle = COL.rho;
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText("+0.22", pad.l + pw + 6, pad.t + 4);
      ctx.fillText(" 0.00", pad.l + pw + 6, pad.t + ph / 2 + 3);
      ctx.fillText("-0.22", pad.l + pw + 6, pad.t + ph - 2);
    }

    if (legendEl) {
      legendEl.innerHTML = legendItems.map(function(it) {
        return '<span class="opt-leg-item"><span class="opt-leg-sw" style="background:'
          + it.col + ';"></span>' + it.lbl + '</span>';
      }).join("");
    }
    if (resetBtn) resetBtn.classList.toggle("hidden", !zoomRange);
    updateBandsPanel(sd, hoverIdx);
  }

  function showTip(idx, clientX, clientY) {
    if (!tip) return;
    var sd = stages[activeStg];
    if (!sd || idx < 0 || idx >= sd.t.length) { tip.style.display = "none"; return; }
    var tv = sd.t[idx];
    var lines = ['<strong>t = ' + tv.toFixed(2) + ' s</strong> (' + activeStg.toUpperCase() + ')'];
    lines.push('Total Sky: <b>' + rms(sd.tot_sky_var[idx]).toFixed(1) + ' nm</b> (' + (sd.tot_sky_var[idx] || 0).toFixed(0) + ' nm²)');
    lines.push('Phot: ' + rms(sd.phot_var[idx]).toFixed(1) + ' · RON: ' + rms(sd.ron_var[idx]).toFixed(1) + ' nm');
    lines.push('Lag/Pred: ' + rms(sd.lag_pred_var[idx]).toFixed(1) + ' · DC: ' + rms(sd.dc_leak_var[idx]).toFixed(1) + ' · Vib: ' + rms(sd.vib_var[idx]).toFixed(1) + ' nm');
    if (sd.nopf_tot_var) lines.push('No-PF: ' + rms(sd.nopf_tot_var[idx]).toFixed(1) + ' nm');
    if (activeTab === "gt_reconcile" && sd.gt && sd.gt.gt_tot_var) {
      lines.push('GT Pupil: <b>' + rms(sd.gt.gt_tot_var[idx]).toFixed(1) + ' nm</b> | In-Basis: ' + rms(sd.gt.gt_stg_in_var[idx]).toFixed(1) + ' nm');
      lines.push('Petal: ' + rms(sd.gt.gt_stg_pet_var[idx]).toFixed(1) + ' · Colored: ' + rms(sd.gt.gt_colored_wfs_gap_var[idx]).toFixed(1) + ' · Fit: ' + rms(sd.gt.gt_fit_var[idx]).toFixed(1) + ' nm');
    } else if (activeTab === "qa") {
      lines.push('Closure: ' + (sd.closure_ratio[idx] || 0).toFixed(4) + ' · Emp/Fish: ' + (sd.emp_vs_fisher[idx] || 0).toFixed(3));
      if (sd.wfs_rho_d) lines.push('WFS ρ(d): ' + (sd.wfs_rho_d[idx] >= 0 ? "+" : "") + (sd.wfs_rho_d[idx] || 0).toFixed(4));
    }
    tip.innerHTML = lines.join("<br>");
    tip.style.display = "block";
    var wrapRect = canvas.parentElement.getBoundingClientRect();
    var lx = clientX - wrapRect.left + 14;
    if (lx + 230 > wrapRect.width) lx = Math.max(8, clientX - wrapRect.left - 240);
    tip.style.left = lx + "px";
    tip.style.top = Math.max(8, clientY - wrapRect.top - 10) + "px";
  }

  function nearestIdx(xPix) {
    var sd = stages[activeStg];
    if (!sd || !sd.t.length) return -1;
    var rect = canvas.getBoundingClientRect();
    var padL = 64, padR = (activeTab === "qa" ? 60 : 20);
    var pw = Math.max(10, rect.width - padL - padR);
    var xmin = zoomRange ? zoomRange.xmin : sd.t[0];
    var xmax = zoomRange ? zoomRange.xmax : sd.t[sd.t.length - 1];
    var tv = xmin + ((xPix - padL) / pw) * (xmax - xmin);
    var best = 0, bd = 1e18;
    for (var i = 0; i < sd.t.length; i++) {
      var d = Math.abs(sd.t[i] - tv);
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  }

  canvas.addEventListener("mousemove", function(ev) {
    var rect = canvas.getBoundingClientRect();
    var x = ev.clientX - rect.left;
    if (dragState) { dragState.x1 = x; render(); return; }
    hoverIdx = nearestIdx(x);
    render();
    showTip(hoverIdx, ev.clientX, ev.clientY);
  });
  canvas.addEventListener("mouseleave", function() {
    dragState = null; hoverIdx = -1;
    if (tip) tip.style.display = "none";
    render();
  });
  canvas.addEventListener("mousedown", function(ev) {
    var rect = canvas.getBoundingClientRect();
    dragState = { x0: ev.clientX - rect.left, x1: ev.clientX - rect.left };
  });
  window.addEventListener("mouseup", function() {
    if (!dragState) return;
    var d = dragState; dragState = null;
    if (Math.abs(d.x1 - d.x0) > 12) {
      var sd = stages[activeStg];
      var iA = nearestIdx(Math.min(d.x0, d.x1));
      var iB = nearestIdx(Math.max(d.x0, d.x1));
      if (sd && iB > iA + 1) zoomRange = { xmin: sd.t[iA], xmax: sd.t[iB] };
    }
    render();
  });
  canvas.addEventListener("dblclick", function() { zoomRange = null; render(); });

  tabBtns.forEach(function(btn) {
    btn.addEventListener("click", function() {
      tabBtns.forEach(function(b) { b.classList.remove("active"); });
      btn.classList.add("active");
      activeTab = btn.getAttribute("data-mb-tab");
      render();
    });
  });
  stgBtns.forEach(function(btn) {
    btn.addEventListener("click", function() {
      stgBtns.forEach(function(b) { b.classList.remove("active"); });
      btn.classList.add("active");
      activeStg = btn.getAttribute("data-mb-stg");
      zoomRange = null; hoverIdx = -1;
      render();
    });
  });
  if (nopfChk) nopfChk.addEventListener("change", function() { showNoPF = nopfChk.checked; render(); });
  if (resetBtn) resetBtn.addEventListener("click", function() { zoomRange = null; render(); });
  if (pngBtn) {
    pngBtn.addEventListener("click", function() {
      var a = document.createElement("a");
      a.download = "modalbudget_" + activeStg + "_" + activeTab + ".png";
      a.href = canvas.toDataURL("image/png");
      a.click();
    });
  }
  window.addEventListener("resize", render);
  render();
})();
