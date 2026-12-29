/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */
/* Interactive scaling calculator, 7-layer Cn2/wind profile, animated Subaru 4-petal pupil & CLI builder. */
(function () {
  "use strict";

  var dataEl = document.getElementById("turb-model-data");
  if (!dataEl) return;
  var DATA;
  try { DATA = JSON.parse(dataEl.textContent || "{}"); } catch (e) { return; }

  var seeIn = document.getElementById("tc-seeing");
  var windIn = document.getElementById("tc-wind-scale");
  var vibRmsIn = document.getElementById("tc-vib-rms");
  var petRmsIn = document.getElementById("tc-petal-rms");
  var petTauIn = document.getElementById("tc-petal-tau");
  var windVarCb = document.getElementById("tc-wind-var");
  var windBurstCb = document.getElementById("tc-wind-burst");
  var vibOnCb = document.getElementById("tc-vib-on");
  var petOnCb = document.getElementById("tc-petal-on");
  var resetBtn = document.getElementById("tc-reset-btn");
  var copyBtn = document.getElementById("tc-copy-btn");
  var launchLink = document.getElementById("tc-launch-runner");
  var profCanvas = document.getElementById("tc-profile-canvas");
  var pupCanvas = document.getElementById("tc-pupil-canvas");
  var pupMeta = document.getElementById("tc-pupil-meta");
  var playBtn = document.getElementById("tc-sim-play");
  var visBtns = Array.from(document.querySelectorAll("[data-tc-vis]"));

  if (!seeIn || !windIn || !vibRmsIn || !petRmsIn || !petTauIn) return;

  var simState = {
    seeing: 0.8,
    wScale: 1.0,
    wVar: true,
    wBurst: true,
    vibOn: true,
    vibRms: 45,
    petOn: true,
    petRms: 1000,
    petTau: 3.0,
    visMode: "full", // "full" | "petal"
    playing: true,
    t: 0,
    petals: [0.6, -0.5, 0.35, -0.45] // normalized unit-std OU states
  };

  function isDark() {
    var a = document.documentElement.getAttribute("data-theme");
    if (a === "dark") return true;
    if (a === "light") return false;
    return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  }

  function interpGrid(x, xs, ys) {
    if (!xs || !xs.length) return 0;
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    for (var i = 0; i < xs.length - 1; i++) {
      if (x >= xs[i] && x <= xs[i + 1]) {
        var t = (x - xs[i]) / Math.max(xs[i + 1] - xs[i], 1e-9);
        return ys[i] * (1 - t) + ys[i + 1] * t;
      }
    }
    return ys[ys.length - 1];
  }

  function ratioStr(val, defVal) {
    if (defVal <= 0) return "";
    var r = val / defVal;
    if (Math.abs(r - 1.0) < 0.015) return "";
    if (Math.abs(r - Math.round(r)) < 0.03 && Math.round(r) >= 2) {
      return Math.round(r) + "x default";
    }
    return r.toFixed(2) + "x default";
  }

  /* --- Precompute Subaru 7.95 m V-Spider Pupil Geometry on 144x144 grid --- */
  var N_PUP = 144;
  var pupMask = new Int8Array(N_PUP * N_PUP); // -1 outside/spider, 0..3 = E,N,W,S petal index
  var pupX = new Float32Array(N_PUP * N_PUP);
  var pupY = new Float32Array(N_PUP * N_PUP);
  (function buildSubaruPupil() {
    var cobs = 0.307;
    var spW = 0.02314 * 2.0; // normalized to radius = 1
    var spOff = 0.08289 * 2.0;
    var ang = (51.75 * Math.PI) / 180.0;
    var ca = Math.cos(ang), sa = Math.sin(ang);
    for (var j = 0; j < N_PUP; j++) {
      var y = ((j + 0.5) / N_PUP) * 2.0 - 1.0;
      for (var i = 0; i < N_PUP; i++) {
        var x = ((i + 0.5) / N_PUP) * 2.0 - 1.0;
        var idx = j * N_PUP + i;
        pupX[idx] = x;
        pupY[idx] = y;
        var r = Math.hypot(x, y);
        if (r > 0.96 || r < cobs * 0.96) {
          pupMask[idx] = -1;
          continue;
        }
        /* Four offset-V spiders anchored at (+/-spOff, 0) extending at +/-51.75 deg */
        var ax = Math.abs(x), ay = Math.abs(y);
        var dLine = Math.abs((ax - spOff) * sa - ay * ca);
        var along = (ax - spOff) * ca + ay * sa;
        if (along >= -0.02 && dLine < spW * 0.52) {
          pupMask[idx] = -1;
          continue;
        }
        /* Determine which of the 4 thermal islands (0:E, 1:N, 2:W, 3:S) */
        var borderY = Math.max(0, (ax - spOff) * Math.tan(ang));
        if (ay > borderY) {
          pupMask[idx] = y >= 0 ? 1 : 3;
        } else {
          pupMask[idx] = x >= 0 ? 0 : 2;
        }
      }
    }
  })();

  function rdbuColor(v) {
    /* v in [-1, 1] -> [r, g, b] */
    var c = Math.max(-1, Math.min(1, v));
    var r, g, b;
    if (c < 0) {
      var u = 1 + c; // 0..1 from deep blue to white
      r = Math.round(28 + u * 218);
      g = Math.round(78 + u * 168);
      b = Math.round(216 + u * 34);
    } else {
      var w = 1 - c; // 1..0 from white to deep crimson
      r = Math.round(220 + w * 26);
      g = Math.round(38 + w * 208);
      b = Math.round(38 + w * 212);
    }
    return [r, g, b];
  }

  /* --- Render Live 7-Layer Maunakea Altitude / Cn2 / Wind-Vector Profile --- */
  function drawProfileCanvas() {
    if (!profCanvas || !profCanvas.getContext) return;
    var layers = Array.isArray(DATA.layers) ? DATA.layers : [];
    var dpr = window.devicePixelRatio || 1;
    var w = profCanvas.clientWidth || 380;
    var h = 250;
    profCanvas.width = Math.round(w * dpr);
    profCanvas.height = Math.round(h * dpr);
    var ctx = profCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var dark = isDark();
    var bg = dark ? "#0f172a" : "#ffffff";
    var grid = dark ? "#253349" : "#e2e8f0";
    var txt = dark ? "#cbd5e1" : "#475569";
    var strong = dark ? "#f1f5f9" : "#0f172a";
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    var pad = { l: 52, r: 96, t: 18, b: 30 };
    var pw = Math.max(80, w - pad.l - pad.r);
    var ph = Math.max(80, h - pad.t - pad.b);

    /* Horizontal bars: one row per layer (sorted high altitude at top) */
    var sorted = layers.slice().sort(function (a, b) { return b.alt_agl_m - a.alt_agl_m; });
    var rowH = ph / Math.max(1, sorted.length);
    var maxCn2 = Math.max.apply(null, sorted.map(function (l) { return l.cn2_pct; }).concat([40]));
    var gustBoost = simState.wBurst ? (1 + 0.25 * Math.pow(Math.max(0, Math.sin(simState.t * 0.7)), 4)) : 1.0;

    /* Vertical grid */
    ctx.strokeStyle = grid;
    ctx.fillStyle = txt;
    ctx.font = "10.5px ui-monospace, monospace";
    for (var gi = 0; gi <= 4; gi++) {
      var gx = pad.l + (pw * gi) / 4;
      ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(((maxCn2 * gi) / 4).toFixed(0) + "%", gx, pad.t + ph + 6);
    }
    ctx.textAlign = "center";
    ctx.font = "10.5px system-ui, sans-serif";
    ctx.fillText("Cn2 Weight [%] & Wind Vectors (scaled " + simState.wScale.toFixed(2) + "x)", pad.l + pw / 2, h - 12);

    sorted.forEach(function (lay, idx) {
      var cy = pad.t + (idx + 0.5) * rowH;
      var bw = (lay.cn2_pct / maxCn2) * pw;
      var col = lay.is_bl ? (dark ? "#38bdf8" : "#0284c7") : (dark ? "#a855f7" : "#7e22ce");
      var altStr = lay.alt_agl_m >= 1000 ? (lay.alt_agl_m / 1000).toFixed(1) + " km" : Math.round(lay.alt_agl_m) + " m";

      ctx.fillStyle = txt;
      ctx.font = "10.5px ui-monospace, monospace";
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(altStr, pad.l - 6, cy);

      /* Cn2 bar */
      ctx.fillStyle = col;
      ctx.globalAlpha = 0.85;
      ctx.fillRect(pad.l, cy - rowH * 0.31, Math.max(3, bw), rowH * 0.62);
      ctx.globalAlpha = 1;

      /* Value label */
      ctx.fillStyle = strong;
      ctx.textAlign = "left";
      ctx.fillText(lay.cn2_pct.toFixed(1) + "%", pad.l + bw + 5, cy);

      /* Wind vector arrow on right column */
      var spd = lay.speed_mps * simState.wScale * (lay.is_bl ? gustBoost : 1.0);
      var meander = simState.wVar ? (0.14 * Math.sin(simState.t * 0.9 + lay.index * 1.3)) : 0;
      var rad = (lay.dir_deg * Math.PI) / 180.0 + meander;
      var cxA = pad.l + pw + 56;
      var len = Math.min(18, Math.max(5, spd * 0.55));
      var dx = Math.cos(rad) * len, dy = -Math.sin(rad) * len;

      ctx.strokeStyle = col;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(cxA - dx * 0.5, cy - dy * 0.5);
      ctx.lineTo(cxA + dx * 0.5, cy + dy * 0.5);
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(cxA + dx * 0.5, cy + dy * 0.5, 2.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = txt;
      ctx.font = "9.5px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.fillText(spd.toFixed(1) + "m/s", w - 4, cy);
    });
  }

  /* --- Render Animated Subaru 7.95 m 4-Petal Pupil Phase Preview --- */
  var offCvs = document.createElement("canvas");
  offCvs.width = N_PUP;
  offCvs.height = N_PUP;
  var offCtx = offCvs.getContext("2d");
  var offImg = offCtx ? offCtx.createImageData(N_PUP, N_PUP) : null;

  function drawPupilCanvas() {
    if (!pupCanvas || !pupCanvas.getContext || !offImg) return;
    var dpr = window.devicePixelRatio || 1;
    var w = pupCanvas.clientWidth || 380;
    var h = 250;
    pupCanvas.width = Math.round(w * dpr);
    pupCanvas.height = Math.round(h * dpr);
    var ctx = pupCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var dark = isDark();
    var bg = dark ? "#080e1a" : "#f1f5f9";
    var txt = dark ? "#cbd5e1" : "#334155";
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    var petAmp = (simState.petOn && simState.petRms > 0) ? simState.petRms : 0;
    var vibAmp = (simState.vibOn && simState.vibRms > 0 && simState.visMode === "full") ? simState.vibRms : 0;
    var atmAmp = simState.visMode === "full" ? (simState.seeing * 380) : 0;

    /* Remove mean across 4 petals */
    var pm = (simState.petals[0] + simState.petals[1] + simState.petals[2] + simState.petals[3]) * 0.25;
    var pVals = [
      (simState.petals[0] - pm) * petAmp * 0.85,
      (simState.petals[1] - pm) * petAmp * 0.85,
      (simState.petals[2] - pm) * petAmp * 0.85,
      (simState.petals[3] - pm) * petAmp * 0.85
    ];

    /* Vibrations: tip/tilt/focus oscillating at representative frequencies */
    var t = simState.t;
    var vTip = vibAmp * 1.15 * Math.sin(t * 7.8);
    var vTilt = vibAmp * 1.05 * Math.cos(t * 11.4 + 0.7);
    var vFoc = vibAmp * 0.45 * Math.sin(t * 16.2);

    var drift1 = t * 1.25 * simState.wScale;
    var drift2 = t * 2.1 * simState.wScale;
    var scaleNm = Math.max(300, petAmp * 1.6 + atmAmp * 0.85 + vibAmp * 2.0);
    var data = offImg.data;
    var bgR = dark ? 15 : 226, bgG = dark ? 23 : 232, bgB = dark ? 42 : 240;
    var minOpd = Infinity, maxOpd = -Infinity, sum2 = 0, cnt = 0;

    for (var i = 0; i < N_PUP * N_PUP; i++) {
      var m = pupMask[i];
      var o = i * 4;
      if (m < 0) {
        data[o] = bgR; data[o + 1] = bgG; data[o + 2] = bgB; data[o + 3] = 255;
        continue;
      }
      var x = pupX[i], y = pupY[i];
      var opd = pVals[m];
      if (vibAmp > 0) {
        opd += vTip * x + vTilt * y + vFoc * (2 * (x * x + y * y) - 1);
      }
      if (atmAmp > 0) {
        var turb =
          0.50 * Math.sin(2.6 * x - drift1 + 1.4 * y) +
          0.32 * Math.cos(4.1 * y + drift2 - 2.3 * x) +
          0.18 * Math.sin(7.2 * x + 6.4 * y - drift2 * 1.4);
        opd += atmAmp * 0.55 * turb;
      }
      if (opd < minOpd) minOpd = opd;
      if (opd > maxOpd) maxOpd = opd;
      sum2 += opd * opd;
      cnt++;
      var rgb = rdbuColor(opd / scaleNm);
      data[o] = rgb[0]; data[o + 1] = rgb[1]; data[o + 2] = rgb[2]; data[o + 3] = 255;
    }
    offCtx.putImageData(offImg, 0, 0);

    var size = Math.min(h - 24, w - 128);
    var ox = Math.max(12, Math.round((w - size - 78) / 2));
    var oy = Math.round((h - size) / 2);
    ctx.drawImage(offCvs, ox, oy, size, size);

    /* Subtle rim ring & petal labels */
    ctx.strokeStyle = dark ? "rgba(148,163,184,0.35)" : "rgba(15,23,42,0.22)";
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(ox + size / 2, oy + size / 2, size * 0.48, 0, Math.PI * 2); ctx.stroke();

    /* Colorbar on right */
    var cbX = ox + size + 18, cbY = oy + 12, cbW = 12, cbH = Math.max(60, size - 24);
    for (var py = 0; py < cbH; py++) {
      var val = 1 - (2 * py) / cbH;
      var cRgb = rdbuColor(val);
      ctx.fillStyle = "rgb(" + cRgb[0] + "," + cRgb[1] + "," + cRgb[2] + ")";
      ctx.fillRect(cbX, cbY + py, cbW, 1.5);
    }
    ctx.strokeStyle = dark ? "#334155" : "#cbd5e1";
    ctx.strokeRect(cbX, cbY, cbW, cbH);
    ctx.fillStyle = txt;
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("+" + Math.round(scaleNm) + " nm", cbX + cbW + 5, cbY);
    ctx.fillText("0", cbX + cbW + 5, cbY + cbH / 2);
    ctx.fillText("-" + Math.round(scaleNm) + " nm", cbX + cbW + 5, cbY + cbH);

    if (pupMeta && cnt > 0) {
      var rms = Math.sqrt(sum2 / cnt);
      var ptv = maxOpd - minOpd;
      pupMeta.textContent = "Instantaneous preview OPD: RMS " + Math.round(rms) + " nm · PTV " + Math.round(ptv) + " nm" +
        (petAmp > 0 ? (" · 4 petals [" + pVals.map(function (v) { return (v >= 0 ? "+" : "") + Math.round(v); }).join(", ") + "] nm") : " · Petaling OFF");
    }
  }

  function stepAnimation() {
    var dt = 0.04;
    simState.t += dt;
    var tau = Math.max(0.4, simState.petTau);
    var decay = Math.exp(-dt / tau);
    var sigma = Math.sqrt(Math.max(0, 1 - decay * decay));
    for (var k = 0; k < 4; k++) {
      /* Deterministic-smooth pseudo-Gaussian drive + subtle stochastic jitter */
      var u1 = Math.max(1e-6, Math.random()), u2 = Math.random();
      var z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      simState.petals[k] = simState.petals[k] * decay + sigma * z;
    }
    drawProfileCanvas();
    drawPupilCanvas();
  }

  var animTimer = null;
  function syncAnim() {
    if (playBtn) playBtn.textContent = simState.playing ? "Pause" : "Play";
    if (simState.playing && !animTimer) {
      animTimer = setInterval(stepAnimation, 55);
    } else if (!simState.playing && animTimer) {
      clearInterval(animTimer);
      animTimer = null;
    }
  }

  function update() {
    var d = DATA.defaults || {};
    var defSeeing = d.seeing || 0.8;
    var defVib = d.vib_rms_nm || 45.0;
    var defPetal = d.petal_rms_nm || 1000.0;
    var defTau = d.petal_tau_s || 3.0;

    var see = parseFloat(seeIn.value) || defSeeing;
    var wScale = parseFloat(windIn.value) || 1.0;
    var wVar = !!(windVarCb && windVarCb.checked);
    var wBurst = !!(windBurstCb && windBurstCb.checked);
    var vibOn = !!(vibOnCb && vibOnCb.checked);
    var vibRms = vibOn ? parseFloat(vibRmsIn.value) || 0 : 0;
    var petOn = !!(petOnCb && petOnCb.checked);
    var petRms = petOn ? parseFloat(petRmsIn.value) || 0 : 0;
    var petTau = parseFloat(petTauIn.value) || defTau;

    simState.seeing = see;
    simState.wScale = wScale;
    simState.wVar = wVar;
    simState.wBurst = wBurst;
    simState.vibOn = vibOn;
    simState.vibRms = vibRms;
    simState.petOn = petOn;
    simState.petRms = petRms;
    simState.petTau = petTau;

    vibRmsIn.disabled = !vibOn;
    petRmsIn.disabled = !petOn;
    petTauIn.disabled = !petOn;

    document.getElementById("tc-seeing-val").textContent = see.toFixed(2) + '"';
    document.getElementById("tc-wind-scale-val").textContent = wScale.toFixed(2) + "x";
    document.getElementById("tc-vib-rms-val").textContent = vibOn ? Math.round(vibRms) + " nm" : "OFF";
    document.getElementById("tc-petal-rms-val").textContent = petOn ? Math.round(petRms) + " nm" : "OFF";
    document.getElementById("tc-petal-tau-val").textContent = petOn ? petTau.toFixed(1) + " s" : "OFF";

    var r0_500 = interpGrid(see, DATA.seeing_grid, DATA.r0_500_cm);
    var r0_165 = r0_500 * Math.pow(1.65 / 0.5, 1.2);
    var opdAtm = interpGrid(see, DATA.seeing_grid, DATA.opd_vk_nm);
    var vEff = (DATA.v_eff_nom_mps || 9.736) * wScale;
    var hEff = DATA.h_eff_m || 5627.7;
    var r0m = r0_500 / 100.0;
    var tau0Ms = (0.314 * r0m / Math.max(vEff, 1e-6)) * 1000.0;
    var fGHz = (0.427 * vEff) / Math.max(r0m, 1e-6);
    var theta0Arc = ((0.314 * r0m) / hEff) * (180.0 / Math.PI) * 3600.0;

    var totQuad = Math.sqrt(opdAtm * opdAtm + vibRms * vibRms + petRms * petRms);
    var zShares = DATA.vib_z_shares || [0.5206, 0.4125, 0.0342];
    var z2 = vibRms * Math.sqrt(zShares[0] || 0);
    var z3 = vibRms * Math.sqrt(zShares[1] || 0);
    var z4 = vibRms * Math.sqrt(zShares[2] || 0);
    var petPis = petRms * Math.sqrt(0.75);
    var petPtv = 2.0588 * petRms;
    var petFc = 1.0 / (2.0 * Math.PI * Math.max(petTau, 0.05));

    document.getElementById("tc-out-r0").textContent = r0_500.toFixed(1) + " / " + r0_165.toFixed(1) + " cm";
    document.getElementById("tc-out-tau0").textContent = vEff.toFixed(1) + " m/s \u00b7 " + tau0Ms.toFixed(2) + " ms";
    document.getElementById("tc-out-fg").textContent = fGHz.toFixed(1) + ' Hz \u00b7 ' + theta0Arc.toFixed(2) + '"';
    document.getElementById("tc-out-opd").textContent = Math.round(opdAtm) + " / " + Math.round(totQuad) + " nm";
    document.getElementById("tc-out-vib").textContent =
      vibOn && vibRms > 0 ? z2.toFixed(1) + " / " + z3.toFixed(1) + " / " + z4.toFixed(1) + " nm" : "OFF (0 nm)";
    document.getElementById("tc-out-petal").textContent =
      petOn && petRms > 0 ? Math.round(petPis) + " / " + Math.round(petPtv) + " nm \u00b7 " + petFc.toFixed(3) + " Hz" : "OFF (0 nm)";

    var flags = [], diffs = [];
    var runnerParams = { preset: "DEFAULT", phys_time: 30.0, seeing: Number(see.toFixed(2)) };
    if (Math.abs(see - defSeeing) > 0.005) {
      flags.push("--seeing " + see.toFixed(2));
      var rs = ratioStr(see, defSeeing);
      diffs.push('Seeing ' + see.toFixed(2) + '"' + (rs ? " (" + rs + ")" : ""));
    }
    if (Math.abs(wScale - 1.0) > 0.005) {
      flags.push("--disturb-speed " + wScale.toFixed(2));
      runnerParams.disturb_speed = Number(wScale.toFixed(2));
      diffs.push("Disturbance speed " + wScale.toFixed(2) + "x default");
    }
    var allOff = !wVar && !wBurst && (!vibOn || vibRms <= 0) && (!petOn || petRms <= 0);
    if (allOff) {
      flags.push("--no-perturb");
      runnerParams.no_perturb = true;
      diffs.push("All dynamic perturbations OFF");
    } else {
      if (!wVar) { flags.push("--no-wind-var"); runnerParams.no_wind_var = true; diffs.push("Wind meandering OFF"); }
      if (!wBurst) { flags.push("--no-wind-burst"); runnerParams.no_wind_burst = true; diffs.push("Gust bursts OFF"); }
      if (!vibOn || vibRms <= 0) {
        flags.push("--no-vib"); runnerParams.no_vib = true; diffs.push("Vibrations OFF");
      } else if (Math.abs(vibRms - defVib) > 0.5) {
        flags.push("--vib-rms-nm " + vibRms.toFixed(0));
        runnerParams.vib_rms_nm = Math.round(vibRms);
        var rv = ratioStr(vibRms, defVib);
        diffs.push("Vibrations " + Math.round(vibRms) + " nm" + (rv ? " (" + rv + ")" : ""));
      }
      if (!petOn || petRms <= 0) {
        flags.push("--no-petal"); runnerParams.no_petal = true; diffs.push("Petaling OFF");
      } else {
        if (Math.abs(petRms - defPetal) > 1.0) {
          flags.push("--petal-rms-nm " + petRms.toFixed(0));
          runnerParams.petal_rms_nm = Math.round(petRms);
          var rp = ratioStr(petRms, defPetal);
          diffs.push("Petaling " + Math.round(petRms) + " nm" + (rp ? " (" + rp + ")" : ""));
        }
        if (Math.abs(petTau - defTau) > 0.05) {
          flags.push("--petal-tau-s " + petTau.toFixed(1));
          runnerParams.petal_tau_s = Number(petTau.toFixed(1));
          diffs.push("Petaling tau=" + petTau.toFixed(1) + " s");
        }
      }
    }

    var cliFlags = flags.filter(function (f) { return f.indexOf("#") !== 0; });
    var noteFlags = flags.filter(function (f) { return f.indexOf("#") === 0; });
    var cmd = "./scripts/run-ao3k-scexao.sh" + (cliFlags.length ? " " + cliFlags.join(" ") : "");
    if (noteFlags.length) cmd += "\n" + noteFlags.join("\n");
    document.getElementById("tc-cli-cmd").textContent = cmd;

    var pill = document.getElementById("tc-diff-summary");
    if (!diffs.length) {
      pill.className = "turb-status-pill turb-pill-def";
      pill.textContent = "Matches Default Model";
    } else {
      pill.className = "turb-status-pill turb-pill-mod";
      pill.textContent = "Modified: " + diffs.join(" \u00b7 ");
    }

    if (launchLink) {
      var lbl = diffs.length ? ("Turbulence: " + diffs.slice(0, 2).join(", ")) : "DEFAULT Turbulence Baseline";
      launchLink.href = "../run/index.html?params=" + encodeURIComponent(JSON.stringify(runnerParams)) +
        "&label=" + encodeURIComponent(lbl.slice(0, 80));
    }

    drawProfileCanvas();
    drawPupilCanvas();
  }

  [seeIn, windIn, vibRmsIn, petRmsIn, petTauIn].forEach(function (el) { el.addEventListener("input", update); });
  [windVarCb, windBurstCb, vibOnCb, petOnCb].forEach(function (el) { if (el) el.addEventListener("change", update); });

  visBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      simState.visMode = b.getAttribute("data-tc-vis") || "full";
      visBtns.forEach(function (x) { x.classList.toggle("active", x === b); });
      drawPupilCanvas();
    });
  });

  if (playBtn) {
    playBtn.addEventListener("click", function () {
      simState.playing = !simState.playing;
      syncAnim();
    });
  }

  if (resetBtn) {
    resetBtn.addEventListener("click", function () {
      var d = DATA.defaults || {};
      seeIn.value = String(d.seeing || 0.8);
      windIn.value = "1.00";
      vibRmsIn.value = String(d.vib_rms_nm || 45);
      petRmsIn.value = String(d.petal_rms_nm || 1000);
      petTauIn.value = String(d.petal_tau_s || 3.0);
      if (windVarCb) windVarCb.checked = true;
      if (windBurstCb) windBurstCb.checked = true;
      if (vibOnCb) vibOnCb.checked = true;
      if (petOnCb) petOnCb.checked = true;
      update();
    });
  }

  if (copyBtn) {
    copyBtn.addEventListener("click", function () {
      var cmdEl = document.getElementById("tc-cli-cmd");
      if (!cmdEl || !navigator.clipboard) return;
      navigator.clipboard.writeText(cmdEl.textContent || "").then(function () {
        var old = copyBtn.textContent;
        copyBtn.textContent = "Copied!";
        setTimeout(function () { copyBtn.textContent = old; }, 1200);
      });
    });
  }

  window.addEventListener("resize", function () { drawProfileCanvas(); drawPupilCanvas(); });
  window.addEventListener("cacao:themechange", function () { drawProfileCanvas(); drawPupilCanvas(); });
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    simState.playing = false;
  }

  update();
  syncAnim();
})();
