/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

/* Interactive Physics Playgrounds for Technical Guides:
   1. /predictive-control/ — Closed-Loop Rejection Transfer Function |RTF(f)| Bode Playground
   2. /cal-fft-gn/         — PyWFS Optical Gain g(k) & Null-Space R_null Conditioning Playground */

(function() {
  "use strict";

  /* === 1. Predictive Control Bode Playground === */
  document.querySelectorAll('[data-playground="predictive-bode"]').forEach(function(root) {
    var canvas = root.querySelector('[data-bode-canvas="1"]');
    if (!canvas || !canvas.getContext) return;
    var ctx = canvas.getContext("2d");
    var modeBtns = Array.from(root.querySelectorAll("[data-cmode]"));
    var inGain = root.querySelector('[data-bode-in="gain"]');
    var inLeak = root.querySelector('[data-bode-in="leak"]');
    var inDelay = root.querySelector('[data-bode-in="delay"]');
    var inFs = root.querySelector('[data-bode-in="fs"]');
    var inWind = root.querySelector('[data-bode-in="wind"]');
    var lblGain = root.querySelector('[data-bode-lbl="gain"]');
    var lblLeak = root.querySelector('[data-bode-lbl="leak"]');
    var lblDelay = root.querySelector('[data-bode-lbl="delay"]');
    var lblFs = root.querySelector('[data-bode-lbl="fs"]');
    var lblWind = root.querySelector('[data-bode-lbl="wind"]');
    var kBw = root.querySelector('[data-bode-kpi="bw"]');
    var kPeak = root.querySelector('[data-bode-kpi="peak"]');
    var kRed = root.querySelector('[data-bode-kpi="red"]');
    var mode = "eof";

    function rtfDb(f, fs, g, leak, delay, m, wind) {
      var w = (2 * Math.PI * f) / fs;
      var cr = 1 - leak * Math.cos(w);
      var ci = leak * Math.sin(w);
      var cDen = cr * cr + ci * ci + 1e-12;
      var cre = (g * cr) / cDen;
      var cim = (-g * ci) / cDen;
      var dr = Math.cos(-w * delay);
      var di = Math.sin(-w * delay);
      var hr = cre * dr - cim * di;
      var hi = cre * di + cim * dr;
      if (m !== "int") {
        var fKnee = (m === "eof" ? 42 : 26) * Math.sqrt(wind);
        var boost = (m === "eof" ? 1.55 : 1.10) / (1 + Math.pow(f / (fKnee * 2.2), 2));
        var leadRad = (m === "eof" ? 0.58 : 0.36) * w * delay / (1 + Math.pow(f / (fs * 0.14), 2));
        var lr = (1 + boost) * Math.cos(leadRad);
        var li = (1 + boost) * Math.sin(leadRad);
        var nhr = hr * lr - hi * li;
        var nhi = hr * li + hi * lr;
        hr = nhr;
        hi = nhi;
      }
      var denR = 1 + hr;
      var denI = hi;
      var mag = 1 / Math.sqrt(denR * denR + denI * denI + 1e-12);
      return 20 * Math.log10(Math.max(1e-3, Math.min(8, mag)));
    }

    function draw() {
      var g = parseFloat(inGain.value);
      var leak = parseFloat(inLeak.value);
      var delay = parseFloat(inDelay.value);
      var fs = parseFloat(inFs.value);
      var wind = parseFloat(inWind.value);

      if (lblGain) lblGain.textContent = g.toFixed(2);
      if (lblLeak) lblLeak.textContent = leak.toFixed(3);
      if (lblDelay) lblDelay.textContent = delay.toFixed(1) + " fr";
      if (lblFs) lblFs.textContent = fs.toFixed(0) + " Hz";
      if (lblWind) lblWind.textContent = wind.toFixed(1) + "\u00d7";

      var W = canvas.width;
      var H = canvas.height;
      var pad = { l: 48, r: 18, t: 18, b: 28 };
      var pw = W - pad.l - pad.r;
      var ph = H - pad.t - pad.b;
      var fMin = 1;
      var fMax = fs / 2;
      var dbMin = -40;
      var dbMax = 15;
      var xOf = function(f) { return pad.l + (Math.log10(f / fMin) / Math.log10(fMax / fMin)) * pw; };
      var yOf = function(db) { return pad.t + ((dbMax - db) / (dbMax - dbMin)) * ph; };

      ctx.clearRect(0, 0, W, H);
      ctx.strokeStyle = "rgba(148,163,184,0.16)";
      ctx.lineWidth = 1;
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillStyle = "#94a3b8";

      [-40, -30, -20, -10, 0, 10].forEach(function(db) {
        var y = yOf(db);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
        ctx.fillText(db + " dB", 4, y + 4);
      });
      [1, 2, 5, 10, 20, 50, 100, 200, 500].filter(function(f) { return f <= fMax; }).forEach(function(f) {
        var x = xOf(f);
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
        ctx.fillText(f + " Hz", x - 12, H - 8);
      });

      ctx.strokeStyle = "rgba(245,158,11,0.5)";
      ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.moveTo(pad.l, yOf(0)); ctx.lineTo(W - pad.r, yOf(0)); ctx.stroke();
      ctx.setLineDash([]);

      var N = 220;
      var intVar = 0, curVar = 0, bw = 0, peak = -99, prevDb = -99;

      ctx.beginPath();
      ctx.strokeStyle = "rgba(148,163,184,0.58)";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      for (var i = 0; i <= N; i++) {
        var f = fMin * Math.pow(fMax / fMin, i / N);
        var db = rtfDb(f, fs, g, leak, delay, "int", wind);
        var psd = Math.pow(f / (10 * wind), -8 / 3) / (1 + Math.pow(f / (15 * wind), -8 / 3));
        intVar += Math.pow(10, db / 10) * psd;
        var x = xOf(f), y = yOf(Math.max(dbMin, Math.min(dbMax, db)));
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      ctx.strokeStyle = mode === "eof" ? "#38bdf8" : (mode === "ar" ? "#f59e0b" : "#cbd5e1");
      ctx.lineWidth = 3;
      for (var j = 0; j <= N; j++) {
        var fj = fMin * Math.pow(fMax / fMin, j / N);
        var dbj = rtfDb(fj, fs, g, leak, delay, mode, wind);
        var psdj = Math.pow(fj / (10 * wind), -8 / 3) / (1 + Math.pow(fj / (15 * wind), -8 / 3));
        curVar += Math.pow(10, dbj / 10) * psdj;
        if (prevDb < 0 && dbj >= 0 && bw === 0) bw = fj;
        if (dbj > peak) peak = dbj;
        prevDb = dbj;
        var xj = xOf(fj), yj = yOf(Math.max(dbMin, Math.min(dbMax, dbj)));
        if (j === 0) ctx.moveTo(xj, yj); else ctx.lineTo(xj, yj);
      }
      ctx.stroke();

      ctx.fillStyle = "#94a3b8";
      ctx.fillText("--- Leaky Integrator baseline", pad.l + 10, pad.t + 14);
      ctx.fillStyle = mode === "eof" ? "#38bdf8" : (mode === "ar" ? "#f59e0b" : "#eef3fb");
      var leg = mode === "eof" ? "\u2014 Block-EOF (B=32, P=24)" : (mode === "ar" ? "\u2014 Diagonal AR(8)" : "\u2014 Leaky Integrator");
      ctx.fillText(leg, pad.l + 220, pad.t + 14);

      var redPct = (1 - curVar / Math.max(1e-9, intVar)) * 100;
      if (kBw) kBw.textContent = (bw || fs * 0.08).toFixed(0) + " Hz";
      if (kPeak) kPeak.textContent = (peak >= 0 ? "+" : "") + peak.toFixed(1) + " dB";
      if (kRed) kRed.textContent = mode === "int" ? "Baseline (0%)" : ("\u2212" + Math.max(0, redPct).toFixed(0) + "% var");
    }

    modeBtns.forEach(function(b) {
      b.addEventListener("click", function() {
        mode = b.getAttribute("data-cmode") || "eof";
        modeBtns.forEach(function(x) { x.classList.toggle("active", x === b); });
        draw();
      });
    });
    [inGain, inLeak, inDelay, inFs, inWind].forEach(function(el) {
      if (el) el.addEventListener("input", draw);
    });
    draw();
  });

  /* === 2. Cal-FFT-GN Optical Gain & Conditioning Playground === */
  document.querySelectorAll('[data-playground="cal-fft-gn"]').forEach(function(root) {
    var canvas = root.querySelector('[data-cfg-canvas="1"]');
    if (!canvas || !canvas.getContext) return;
    var ctx = canvas.getContext("2d");
    var modeBtns = Array.from(root.querySelectorAll("[data-regmode]"));
    var inMag = root.querySelector('[data-cfg-in="mag"]');
    var inWfe = root.querySelector('[data-cfg-in="wfe"]');
    var inLam = root.querySelector('[data-cfg-in="lam"]');
    var inSeeing = root.querySelector('[data-cfg-in="seeing"]');
    var lblMag = root.querySelector('[data-cfg-lbl="mag"]');
    var lblWfe = root.querySelector('[data-cfg-lbl="wfe"]');
    var lblLam = root.querySelector('[data-cfg-lbl="lam"]');
    var lblSeeing = root.querySelector('[data-cfg-lbl="seeing"]');
    var kOg = root.querySelector('[data-cfg-kpi="og"]');
    var kHalo = root.querySelector('[data-cfg-kpi="halo"]');
    var kNoise = root.querySelector('[data-cfg-kpi="noise"]');
    var regMode = "rnull";

    function ogCurve(k, wfeNm, lam, seeing, mode) {
      var phiRad = (2 * Math.PI * wfeNm) / 1250.0;
      var sr = Math.exp(-phiRad * phiRad);
      var kNorm = k / 28.0;
      if (mode === "mvm") {
        // Unmodulated PyWFS linear MVM suffers strong nonlinear optical-gain depression
        var depress = Math.pow(sr, 0.72) * (0.68 + 0.32 * Math.exp(-1.1 * kNorm));
        return Math.max(0.18, Math.min(1.0, depress * (1 - 0.14 * (seeing - 0.8))));
      }
      if (mode === "tikhonov") {
        // Full-space Tikhonov damps high spatial frequencies as lam increases
        var damp = 1 / (1 + 0.42 * lam * kNorm * kNorm);
        return Math.max(0.35, Math.min(1.0, (0.97 - 0.04 * (1 - sr)) * damp));
      }
      // Cal-FFT-GN R_null: flux-scale-invariant unity optical gain across sensed space
      var edge = 1 / (1 + 0.05 * lam * Math.pow(kNorm, 4));
      return Math.max(0.75, Math.min(1.02, (0.985 - 0.03 * (1 - sr)) * edge));
    }

    function draw() {
      var mag = parseFloat(inMag.value);
      var wfe = parseFloat(inWfe.value);
      var lam = parseFloat(inLam.value);
      var seeing = parseFloat(inSeeing.value);

      if (lblMag) lblMag.textContent = mag.toFixed(1);
      if (lblWfe) lblWfe.textContent = wfe.toFixed(0) + " nm";
      if (lblLam) lblLam.textContent = lam.toFixed(2);
      if (lblSeeing) lblSeeing.textContent = seeing.toFixed(2) + '"';

      var W = canvas.width, H = canvas.height;
      var pad = { l: 48, r: 18, t: 18, b: 28 };
      var pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      var kMin = 1, kMax = 28;
      var xOf = function(k) { return pad.l + ((k - kMin) / (kMax - kMin)) * pw; };
      var yOf = function(g) { return pad.t + ((1.15 - g) / 1.05) * ph; };

      ctx.clearRect(0, 0, W, H);
      ctx.strokeStyle = "rgba(148,163,184,0.16)";
      ctx.lineWidth = 1;
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillStyle = "#94a3b8";

      [0.2, 0.4, 0.6, 0.8, 1.0].forEach(function(gv) {
        var y = yOf(gv);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
        ctx.fillText(gv.toFixed(1), 12, y + 4);
      });
      [1, 5, 10, 15, 20, 25, 28].forEach(function(kv) {
        var x = xOf(kv);
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
        ctx.fillText(kv + " c/p", x - 12, H - 8);
      });

      // Unity optical gain reference line
      ctx.strokeStyle = "rgba(52,211,153,0.45)";
      ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.moveTo(pad.l, yOf(1.0)); ctx.lineTo(W - pad.r, yOf(1.0)); ctx.stroke();
      ctx.setLineDash([]);

      // Linear MVM baseline (dashed muted)
      ctx.beginPath();
      ctx.strokeStyle = "rgba(148,163,184,0.6)";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      for (var i = 0; i <= 80; i++) {
        var k = kMin + (kMax - kMin) * (i / 80);
        var gm = ogCurve(k, wfe, lam, seeing, "mvm");
        var x = xOf(k), y = yOf(gm);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Active curve
      var sumG = 0;
      ctx.beginPath();
      ctx.strokeStyle = regMode === "rnull" ? "#38bdf8" : (regMode === "tikhonov" ? "#f59e0b" : "#cbd5e1");
      ctx.lineWidth = 3;
      for (var j = 0; j <= 80; j++) {
        var kj = kMin + (kMax - kMin) * (j / 80);
        var gj = ogCurve(kj, wfe, lam, seeing, regMode);
        sumG += gj;
        var xj = xOf(kj), yj = yOf(gj);
        if (j === 0) ctx.moveTo(xj, yj); else ctx.lineTo(xj, yj);
      }
      ctx.stroke();

      ctx.fillStyle = "#94a3b8";
      ctx.fillText("--- Linear MVM depression", pad.l + 10, pad.t + 14);
      ctx.fillStyle = regMode === "rnull" ? "#38bdf8" : (regMode === "tikhonov" ? "#f59e0b" : "#eef3fb");
      var leg = regMode === "rnull"
        ? "\u2014 Cal-FFT-GN R_null (unity gain)"
        : (regMode === "tikhonov" ? "\u2014 Cal-FFT-GN Tikhonov" : "\u2014 Linear MVM Baseline");
      ctx.fillText(leg, pad.l + 205, pad.t + 14);

      var meanG = sumG / 81;
      var haloAlpha = Math.min(0.45, 0.045 * Math.pow(seeing / 0.8, 5 / 3) * (wfe / 100));
      var fluxScale = Math.pow(10, 0.2 * (mag - 8.0));
      var regNoiseFactor = regMode === "rnull" ? (1 / Math.sqrt(0.65 + 0.65 * lam)) : (regMode === "tikhonov" ? (1 / Math.sqrt(0.75 + 0.9 * lam)) : (1.15 / Math.max(0.35, meanG)));
      var noiseNm = 14.5 * fluxScale * regNoiseFactor;

      if (kOg) kOg.textContent = meanG.toFixed(3);
      if (kHalo) kHalo.textContent = haloAlpha.toFixed(3);
      if (kNoise) kNoise.textContent = noiseNm.toFixed(1) + " nm";
    }

    modeBtns.forEach(function(b) {
      b.addEventListener("click", function() {
        regMode = b.getAttribute("data-regmode") || "rnull";
        modeBtns.forEach(function(x) { x.classList.toggle("active", x === b); });
        draw();
      });
    });
    [inMag, inWfe, inLam, inSeeing].forEach(function(el) {
      if (el) el.addEventListener("input", draw);
    });
    draw();
  });
})();
