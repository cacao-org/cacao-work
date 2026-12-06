/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */
/* Interactive Wind Layers Recovery vs. Truth Time Animator:
 * - Left:  2D Polar Velocity Radar (vx, vy) + optional evolving vmapk/vmapi/vmapx heatmap backdrop
 * - Right: Orbiting 3D Wind Column (vx, vy, z_LOS) [default] or 2D Altitude vs. Speed (|v|, z_LOS)
 * - Bottom: Synchronized timeline scrubber (regimes, gusts, updates, error) + Live HUD & match table.
 */
(function () {
  "use strict";

  var panel = document.getElementById("wl-anim-panel");
  if (!panel) return;

  var DATA = window.CACAO_WL_ANIM_DATA || null;
  if (!DATA) {
    var inlineEl = document.getElementById("wl-anim-data");
    if (inlineEl) {
      try { DATA = JSON.parse(inlineEl.textContent || "null"); } catch (e) { DATA = null; }
    }
  }
  if (!DATA || !Array.isArray(DATA.gt_t) || DATA.gt_t.length < 2) return;

  var radarCvs = document.getElementById("wl-anim-radar");
  var rightCvs = document.getElementById("wl-anim-right");
  var scrubCvs = document.getElementById("wl-anim-scrubber");
  var radarTip = document.getElementById("wl-anim-radar-tip");
  var rightTip = document.getElementById("wl-anim-right-tip");
  var scrubTip = document.getElementById("wl-anim-scrubber-tip");
  var hudEl = document.getElementById("wl-anim-hud");
  var rightHdrEl = document.getElementById("wl-anim-right-hdr");
  var radarHdrEl = document.getElementById("wl-anim-radar-hdr");
  var jumpBarEl = document.getElementById("wl-anim-jumps");
  var tableWrapEl = document.getElementById("wl-anim-match-wrap");

  var playBtn = document.getElementById("wl-anim-play");
  var prevBtn = document.getElementById("wl-anim-prev");
  var nextBtn = document.getElementById("wl-anim-next");
  var reset3dBtn = document.getElementById("wl-anim-reset3d");
  var expandBtn = document.getElementById("wl-anim-expand");
  var pngBtn = document.getElementById("wl-anim-png");
  var webmBtn = document.getElementById("wl-anim-webm");
  var stageGridEl = document.getElementById("wl-anim-stage-grid");
  var trailsCb = document.getElementById("wl-anim-trails");
  var tethersCb = document.getElementById("wl-anim-tethers");
  var staticCb = document.getElementById("wl-anim-static");
  var loopCb = document.getElementById("wl-anim-loop");

  var speedBtns = Array.from(panel.querySelectorAll("[data-wl-speed]"));
  var layoutBtns = Array.from(panel.querySelectorAll("[data-wl-layout]"));
  var scaleBtns = Array.from(panel.querySelectorAll("[data-wl-scale]"));
  var rangeBtns = Array.from(panel.querySelectorAll("[data-wl-range]"));
  var truthBtns = Array.from(panel.querySelectorAll("[data-wl-truth]"));
  var updModeBtns = Array.from(panel.querySelectorAll("[data-wl-updmode]"));
  var rightBtns = Array.from(panel.querySelectorAll("[data-wl-right]"));
  var vmapBtns = Array.from(panel.querySelectorAll("[data-wl-vmap]"));

  if (!radarCvs || !rightCvs || !scrubCvs || !radarCvs.getContext) return;

  var gtNom = DATA.gt_nominal || [];
  var gtT = DATA.gt_t || [];
  var gtBurst = DATA.gt_burst || [];
  var gtInst = DATA.gt_inst || {};
  var gtWin = DATA.gt_win || {};
  var updates = DATA.updates || [];
  var regimes = DATA.regimes || [];
  var events = DATA.events || [];
  var vmaps = DATA.vmaps || null;
  var isBulkOnly = DATA.tier === "bulk";

  var tMin = typeof DATA.t_min === "number" ? DATA.t_min : gtT[0];
  var tMax = typeof DATA.t_max === "number" ? DATA.t_max : gtT[gtT.length - 1];
  var tSpan = Math.max(tMax - tMin, 1e-3);
  var radarVmax = Math.max(25, Number(DATA.radar_vmax || 45));
  var tavgS = Number(DATA.tavg_s || 1.8);
  var tupdateS = Number(DATA.tupdate_s || 0.5);
  var jetIdx = typeof DATA.jet_idx === "number" ? DATA.jet_idx : Math.min(4, Math.max(0, gtNom.length - 1));
  var blIdx = typeof DATA.bl_idx === "number" ? DATA.bl_idx : 0;

  var hasVmaps = !!(vmaps && ((vmaps.mode === "per_update" && vmaps.maps_b64) ||
    (vmaps.mode === "regime_snapshots" && Array.isArray(vmaps.snapshots) && vmaps.snapshots.length)));

  function hasVmapKey(mk) {
    if (!hasVmaps || mk === "off") return false;
    if (vmaps.mode === "per_update") return !!(vmaps.maps_b64 && vmaps.maps_b64[mk]);
    if (vmaps.mode === "regime_snapshots") {
      return (vmaps.snapshots || []).some(function (s) { return !!(s && s.maps_b64 && s.maps_b64[mk]); });
    }
    return false;
  }

  var state = {
    t: tMin,
    playing: true,
    loop: true,
    speed: 1.0,
    layout: "split",         // "split" | "radar" | "right" | "stacked"
    expanded: false,
    scaleMode: "sqrt",       // "sqrt" (default) | "asinh" | "linear"
    rangeVmax: 0,            // 0 = full radarVmax, else explicit m/s ceiling (e.g. 15, 25, 35)
    truthMode: "both",       // "both" | "inst" | "tavg"
    updateMode: "hold",      // "hold" | "interp"
    rightMode: "wind3d",     // "wind3d" (default: vx, vy, z_LOS) | "alt_spd"
    vmapMode: hasVmapKey("k") ? "k" : (hasVmapKey("i") ? "i" : (hasVmapKey("x") ? "x" : "off")), // "off" | "k" | "i" | "x"
    showTrails: true,
    showTethers: true,
    showStatic: false,
    cam3d: { yaw: -0.62, pitch: 0.36, zoom: 1.0 },
    lastRenderedUid: -999,
    hoverScrubX: null,
    scrubbing: false,
    recording: false
  };

  function activeVmax() {
    if (state.rangeVmax > 0) return Math.max(10, Math.min(radarVmax, state.rangeVmax));
    return radarVmax;
  }

  /* --- Non-Linear Radial Velocity Scaling (expands low-speed center) --- */
  var ASINH_V0 = 5.0;

  function mapSpeed(r, vLim) {
    var rr = Math.max(0, r);
    var vl = Math.max(1, vLim);
    if (state.scaleMode === "sqrt") return Math.sqrt(rr / vl);
    if (state.scaleMode === "asinh") return Math.asinh(rr / ASINH_V0) / Math.asinh(vl / ASINH_V0);
    return rr / vl;
  }

  function invSpeed(u, vLim) {
    var uu = Math.max(0, u);
    var vl = Math.max(1, vLim);
    if (state.scaleMode === "sqrt") return vl * uu * uu;
    if (state.scaleMode === "asinh") return ASINH_V0 * Math.sinh(uu * Math.asinh(vl / ASINH_V0));
    return vl * uu;
  }

  function mapVec(vx, vy, vLim) {
    var r = Math.hypot(vx, vy);
    if (r < 1e-9) return { mx: 0, my: 0, u: 0 };
    var u = mapSpeed(r, vLim);
    var k = u / r;
    return { mx: vx * k, my: vy * k, u: u };
  }

  function scaleLabel() {
    if (state.scaleMode === "sqrt") return "\u221a|v|";
    if (state.scaleMode === "asinh") return "asinh";
    return "Linear";
  }

  function speedRings(vLim) {
    var out = [];
    if (state.scaleMode === "linear") {
      var step = vLim <= 25 ? 5 : (vLim <= 40 ? 10 : 15);
      for (var rv = step; rv <= vLim * 0.92; rv += step) out.push(rv);
    } else {
      var base = vLim <= 16 ? [1, 3, 6, 10]
        : (vLim <= 26 ? [1, 3, 6, 10, 16]
        : (vLim <= 36 ? [2, 5, 10, 20]
        : (vLim <= 46 ? [2, 5, 10, 20, 30]
        : [2, 5, 10, 20, 35, 50])));
      for (var i = 0; i < base.length; i++) {
        if (base[i] < vLim && mapSpeed(base[i], vLim) <= 0.90) out.push(base[i]);
      }
    }
    var outer = Math.round(vLim);
    if (!out.length || Math.abs(out[out.length - 1] - outer) > 0.25) out.push(outer);
    return out;
  }

  function computeStageHeight(cvs) {
    var w = Math.max(320, cvs.clientWidth || 580);
    if (state.expanded) {
      var avail = Math.max(520, (window.innerHeight || 900) - 295);
      if (state.layout === "split") return Math.round(Math.max(540, Math.min(860, avail, w * 0.98)));
      return Math.round(Math.max(560, Math.min(880, avail)));
    }
    if (state.layout === "radar" || state.layout === "right") {
      return Math.round(Math.max(560, Math.min(760, w * 0.68)));
    }
    if (state.layout === "stacked") {
      return Math.round(Math.max(540, Math.min(700, w * 0.64)));
    }
    /* Split mode: generous square proportion (520..700 px) */
    return Math.round(Math.max(520, Math.min(700, w * 0.96)));
  }

  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    state.playing = false;
    state.t = updates.length ? updates[Math.min(updates.length - 1, Math.floor(updates.length * 0.45))].t : (tMin + tSpan * 0.5);
  }

  /* --- Color Utilities & LUTs (Inferno, Viridis, RdBu_r, Altitude Ramp) --- */
  function isDark() {
    var a = document.documentElement.getAttribute("data-theme");
    if (a === "dark") return true;
    if (a === "light") return false;
    return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  }

  function themeColors() {
    var dark = isDark();
    return {
      dark: dark,
      bg: dark ? "#0f172a" : "#ffffff",
      bgAlt: dark ? "#0b1220" : "#f8fafc",
      grid: dark ? "#253349" : "#e2e8f0",
      axis: dark ? "#64748b" : "#94a3b8",
      text: dark ? "#e2e8f0" : "#0f172a",
      muted: dark ? "#94a3b8" : "#64748b",
      radarBg: "#0b1220",
      radarGrid: "#243248",
      radarAxis: "#475569",
      radarText: "#e2e8f0",
      radarMuted: "#94a3b8"
    };
  }

  function buildLut(stops) {
    var lut = new Uint8ClampedArray(256 * 3);
    for (var i = 0; i < 256; i++) {
      var u = i / 255;
      var seg = 0;
      while (seg < stops.length - 2 && u > stops[seg + 1][0]) seg++;
      var a = stops[seg], b = stops[seg + 1];
      var f = (u - a[0]) / Math.max(b[0] - a[0], 1e-6);
      f = Math.max(0, Math.min(1, f));
      lut[i * 3] = Math.round(a[1] + (b[1] - a[1]) * f);
      lut[i * 3 + 1] = Math.round(a[2] + (b[2] - a[2]) * f);
      lut[i * 3 + 2] = Math.round(a[3] + (b[3] - a[3]) * f);
    }
    return lut;
  }

  var LUTS = {
    k: buildLut([
      [0.0, 2, 2, 12],
      [0.18, 42, 11, 84],
      [0.38, 120, 28, 109],
      [0.58, 187, 55, 84],
      [0.76, 237, 105, 37],
      [0.91, 251, 182, 26],
      [1.0, 252, 255, 164]
    ]),
    i: buildLut([
      [0.0, 68, 1, 84],
      [0.25, 59, 82, 139],
      [0.50, 33, 145, 140],
      [0.75, 94, 201, 98],
      [1.0, 253, 231, 37]
    ]),
    x: buildLut([
      [0.0, 17, 58, 138],
      [0.25, 67, 147, 195],
      [0.50, 244, 246, 249],
      [0.75, 214, 96, 77],
      [1.0, 138, 15, 36]
    ])
  };

  /* Perceptual altitude color ramp matching tlm_wind.c (BL cyan/teal/lime -> FA amber/orange/rose) */
  var ALT_STOPS = [
    [0.0, 56, 189, 248],   // 0 km: sky cyan
    [0.5, 34, 211, 238],   // 0.5 km: cyan
    [1.5, 52, 211, 153],   // 1.5 km: emerald
    [5.0, 163, 230, 53],   // 5 km: lime
    [9.0, 251, 191, 36],   // 9 km: amber gold (Jet)
    [14.0, 251, 146, 60],  // 14 km: orange
    [22.0, 244, 114, 182]  // 22 km: rose pink
  ];

  function altColor(zKm) {
    if (zKm == null || !isFinite(zKm)) return "rgb(34,211,238)";
    var z = Math.max(0, Math.min(22, zKm));
    var s = 0;
    while (s < ALT_STOPS.length - 2 && z > ALT_STOPS[s + 1][0]) s++;
    var a = ALT_STOPS[s], b = ALT_STOPS[s + 1];
    var f = (z - a[0]) / Math.max(b[0] - a[0], 1e-6);
    var r = Math.round(a[1] + (b[1] - a[1]) * f);
    var g = Math.round(a[2] + (b[2] - a[2]) * f);
    var bl = Math.round(a[3] + (b[3] - a[3]) * f);
    return "rgb(" + r + "," + g + "," + bl + ")";
  }

  function errColor(dv) {
    if (dv == null || !isFinite(dv)) return "#94a3b8";
    if (dv <= 1.2) return "#22c55e";
    if (dv <= 3.0) return "#f59e0b";
    return "#ef4444";
  }

  var REG_BADGE = {
    R0: { bg: "rgba(37,99,235,0.16)", fg: "#2563eb", darkFg: "#60a5fa", tint: "rgba(59,130,246,0.09)" },
    R1: { bg: "rgba(217,119,6,0.16)", fg: "#b45309", darkFg: "#fbbf24", tint: "rgba(245,158,11,0.10)" },
    R2: { bg: "rgba(5,150,105,0.16)", fg: "#047857", darkFg: "#34d399", tint: "rgba(16,185,129,0.09)" }
  };

  /* --- Decode VMap Base64 Buffers Lazily --- */
  var decodedVmaps = {};
  var vmapOffCvs = document.createElement("canvas");
  var vmapOffCtx = vmapOffCvs.getContext ? vmapOffCvs.getContext("2d") : null;
  var vmapImgCacheKey = "";

  function decodeB64(b64) {
    if (!b64) return null;
    var bin = window.atob(b64);
    var out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function getVmapFrame(mkey, tNow, activeUpdIdx, activeRegId) {
    if (!hasVmaps || mkey === "off") return null;
    var gn = vmaps.grid_n || 64;
    var vmaxMap = Number(vmaps.vmax_mps || 50);
    var n2 = gn * gn;

    if (vmaps.mode === "per_update") {
      if (!vmaps.maps_b64 || !vmaps.maps_b64[mkey]) return null;
      if (!decodedVmaps[mkey]) decodedVmaps[mkey] = decodeB64(vmaps.maps_b64[mkey]);
      var buf = decodedVmaps[mkey];
      if (!buf) return null;
      var ts = vmaps.t_s || [];
      if (!ts.length) return null;
      var fi = 0;
      for (var i = 0; i < ts.length; i++) {
        if (ts[i] <= tNow + 1e-4) fi = i; else break;
      }
      if ((fi + 1) * n2 > buf.length) return null;
      return {
        gn: gn,
        vmax: vmaxMap,
        pixels: buf.subarray(fi * n2, (fi + 1) * n2),
        cacheKey: "pu:" + mkey + ":" + fi,
        badge: "Live vmap" + mkey + " @ " + ts[fi].toFixed(1) + "s",
        isLive: true
      };
    }

    if (vmaps.mode === "regime_snapshots") {
      var snaps = vmaps.snapshots || [];
      var chosen = null;
      for (var s = 0; s < snaps.length; s++) {
        if (snaps[s].id === activeRegId && snaps[s].maps_b64 && snaps[s].maps_b64[mkey]) {
          chosen = snaps[s];
          break;
        }
      }
      if (!chosen) {
        for (var s2 = 0; s2 < snaps.length; s2++) {
          if (snaps[s2].maps_b64 && snaps[s2].maps_b64[mkey]) { chosen = snaps[s2]; break; }
        }
      }
      if (!chosen) return null;
      var ck = "rs:" + chosen.id + ":" + mkey;
      if (!decodedVmaps[ck]) decodedVmaps[ck] = decodeB64(chosen.maps_b64[mkey]);
      var sbuf = decodedVmaps[ck];
      if (!sbuf || sbuf.length < n2) return null;
      return {
        gn: gn,
        vmax: vmaxMap,
        pixels: sbuf,
        cacheKey: ck,
        badge: chosen.id + " snapshot vmap" + mkey + " (@ " + Number(chosen.t_s || 0).toFixed(0) + "s)",
        isLive: false
      };
    }
    return null;
  }

  function prepareVmapCanvas(vf, mkey, vLim, scaleMode) {
    if (!vf || !vmapOffCtx) return null;
    var gn = vf.gn;
    var mode = scaleMode || "linear";
    var cacheKey = vf.cacheKey + ":" + mode + (mode === "linear" ? "" : (":" + Math.round(vLim * 10)));
    if (vmapImgCacheKey === cacheKey) return vmapOffCvs;

    var src = vf.pixels;
    var lut = LUTS[mkey] || LUTS.k;

    if (mode === "linear") {
      if (vmapOffCvs.width !== gn || vmapOffCvs.height !== gn) {
        vmapOffCvs.width = gn;
        vmapOffCvs.height = gn;
      }
      var imgL = vmapOffCtx.createImageData(gn, gn);
      var dstL = imgL.data;
      /* Flip Y: iy=0 is -vmax (bottom), canvas y=0 is +vmax (top) */
      for (var oy = 0; oy < gn; oy++) {
        var sy = gn - 1 - oy;
        var sRow = sy * gn;
        var dRow = oy * gn;
        for (var ox = 0; ox < gn; ox++) {
          var u = src[sRow + ox];
          var dOff = (dRow + ox) * 4;
          var lOff = u * 3;
          dstL[dOff] = lut[lOff];
          dstL[dOff + 1] = lut[lOff + 1];
          dstL[dOff + 2] = lut[lOff + 2];
          dstL[dOff + 3] = 255;
        }
      }
      vmapOffCtx.putImageData(imgL, 0, 0);
      vmapImgCacheKey = cacheKey;
      return vmapOffCvs;
    }

    /* Non-linear radial warp (sqrt / asinh): exact inverse mapping with bilinear sampling */
    var outN = 192;
    if (vmapOffCvs.width !== outN || vmapOffCvs.height !== outN) {
      vmapOffCvs.width = outN;
      vmapOffCvs.height = outN;
    }
    var imgW = vmapOffCtx.createImageData(outN, outN);
    var dstW = imgW.data;
    var invOut = 2.0 / outN;
    var invVmap = 1.0 / Math.max(1e-6, vf.vmax);
    var halfGn = 0.5 * gn;
    var gnMax = gn - 1;
    var asinhDen = mode === "asinh" ? Math.asinh(vLim / ASINH_V0) : 1.0;

    for (var wy = 0; wy < outN; wy++) {
      var ny = 1.0 - (wy + 0.5) * invOut;
      var wRow = wy * outN;
      for (var wx = 0; wx < outN; wx++) {
        var nx = (wx + 0.5) * invOut - 1.0;
        var uu = Math.hypot(nx, ny);
        var pOff = (wRow + wx) * 4;
        if (uu > 1.015) {
          dstW[pOff + 3] = 0;
          continue;
        }
        var rPhys = mode === "sqrt" ? (vLim * uu * uu) : (ASINH_V0 * Math.sinh(uu * asinhDen));
        var vx = uu > 1e-9 ? (nx / uu) * rPhys : 0;
        var vy = uu > 1e-9 ? (ny / uu) * rPhys : 0;
        var fx = (vx * invVmap + 1.0) * halfGn - 0.5;
        var fy = (vy * invVmap + 1.0) * halfGn - 0.5;
        if (fx < -0.5 || fx > gnMax + 0.5 || fy < -0.5 || fy > gnMax + 0.5) {
          dstW[pOff + 3] = 0;
          continue;
        }
        var fxC = fx < 0 ? 0 : (fx > gnMax ? gnMax : fx);
        var fyC = fy < 0 ? 0 : (fy > gnMax ? gnMax : fy);
        var x0 = fxC | 0;
        var y0 = fyC | 0;
        var x1 = x0 < gnMax ? x0 + 1 : x0;
        var y1 = y0 < gnMax ? y0 + 1 : y0;
        var tx = fxC - x0;
        var ty = fyC - y0;
        var itx = 1.0 - tx;
        var r0 = y0 * gn;
        var r1 = y1 * gn;
        var topV = src[r0 + x0] * itx + src[r0 + x1] * tx;
        var botV = src[r1 + x0] * itx + src[r1 + x1] * tx;
        var val = (topV * (1.0 - ty) + botV * ty + 0.5) | 0;
        if (val < 0) val = 0;
        else if (val > 255) val = 255;
        var lo = val * 3;
        dstW[pOff] = lut[lo];
        dstW[pOff + 1] = lut[lo + 1];
        dstW[pOff + 2] = lut[lo + 2];
        dstW[pOff + 3] = 255;
      }
    }
    vmapOffCtx.putImageData(imgW, 0, 0);
    vmapImgCacheKey = cacheKey;
    return vmapOffCvs;
  }

  /* --- Ground-Truth & Recovery Temporal Evaluation --- */
  function findBracket(xs, t) {
    var n = xs.length;
    if (t <= xs[0]) return { lo: 0, hi: 0, w: 0 };
    if (t >= xs[n - 1]) return { lo: n - 1, hi: n - 1, w: 0 };
    var lo = 0, hi = n - 1;
    while (hi - lo > 1) {
      var m = (lo + hi) >> 1;
      if (xs[m] <= t) lo = m; else hi = m;
    }
    var span = xs[hi] - xs[lo];
    return { lo: lo, hi: hi, w: span > 1e-12 ? (t - xs[lo]) / span : 0 };
  }

  function interpNum(arr, br) {
    if (!arr || !arr.length) return 0;
    return arr[br.lo] * (1 - br.w) + arr[br.hi] * br.w;
  }

  function evalTruthAt(t) {
    var br = findBracket(gtT, t);
    var nL = gtNom.length;
    var inst = new Array(nL);
    var win = new Array(nL);
    var ivx0 = gtInst.vx[br.lo], ivx1 = gtInst.vx[br.hi];
    var ivy0 = gtInst.vy[br.lo], ivy1 = gtInst.vy[br.hi];
    var wvx0 = gtWin.vx[br.lo], wvx1 = gtWin.vx[br.hi];
    var wvy0 = gtWin.vy[br.lo], wvy1 = gtWin.vy[br.hi];
    var w = br.w, iw = 1 - w;
    for (var k = 0; k < nL; k++) {
      var ix = ivx0[k] * iw + ivx1[k] * w;
      var iy = ivy0[k] * iw + ivy1[k] * w;
      var wx = wvx0[k] * iw + wvx1[k] * w;
      var wy = wvy0[k] * iw + wvy1[k] * w;
      inst[k] = { vx: ix, vy: iy, spd: Math.hypot(ix, iy), dir: (Math.atan2(iy, ix) * 180 / Math.PI + 360) % 360 };
      win[k] = { vx: wx, vy: wy, spd: Math.hypot(wx, wy), dir: (Math.atan2(wy, wx) * 180 / Math.PI + 360) % 360 };
    }
    var regObj = regimes.length ? regimes[0] : { id: "Nominal", label: "Nominal", spd: 1, rot: 0 };
    for (var r = 0; r < regimes.length; r++) {
      if (t >= regimes[r].t0 - 1e-6) regObj = regimes[r];
    }
    return {
      t: t,
      regime: regObj,
      burst: interpNum(gtBurst, br),
      inst: inst,
      win: win,
      instBulk: {
        vx: interpNum(gtInst.bvx, br),
        vy: interpNum(gtInst.bvy, br),
        spd: interpNum(gtInst.bspd, br),
        vstd: interpNum(gtInst.vstd, br)
      },
      winBulk: {
        vx: interpNum(gtWin.bvx, br),
        vy: interpNum(gtWin.bvy, br)
      }
    };
  }

  function findUpdateIndex(t) {
    if (!updates.length) return -1;
    if (t < updates[0].t - 1e-6) return -1;
    var lo = 0, hi = updates.length - 1;
    while (lo < hi) {
      var m = (lo + hi + 1) >> 1;
      if (updates[m].t <= t + 1e-6) lo = m; else hi = m - 1;
    }
    return lo;
  }

  function evalRecoveryAt(t) {
    var idx = findUpdateIndex(t);
    if (idx < 0) {
      return {
        idx: -1,
        uid: 0,
        u: null,
        age: Infinity,
        pulse: 0,
        bvx: null,
        bvy: null,
        bspd: null,
        vstd: null,
        bdv: null,
        bdv_i: null,
        layers: []
      };
    }
    var u0 = updates[idx];
    var age = Math.max(0, t - u0.t);
    var pulse = age < 0.36 ? (1 - age / 0.36) : 0;

    if (state.updateMode !== "interp" || idx + 1 >= updates.length) {
      return {
        idx: idx,
        uid: u0.uid,
        u: u0,
        age: age,
        pulse: pulse,
        bvx: u0.bvx,
        bvy: u0.bvy,
        bspd: u0.bspd,
        vstd: u0.vstd,
        bdv: u0.bdv,
        bdv_i: u0.bdv_i,
        layers: (u0.layers || []).map(function (L) {
          return Object.assign({ alpha: 1.0 }, L);
        })
      };
    }

    var u1 = updates[idx + 1];
    var dt = u1.t - u0.t;
    /* Do not fabricate motion across long worker gaps (> 2.6 * tupdate) */
    if (dt <= 1e-4 || dt > Math.max(2.6 * tupdateS, 1.35)) {
      return {
        idx: idx,
        uid: u0.uid,
        u: u0,
        age: age,
        pulse: pulse,
        bvx: u0.bvx,
        bvy: u0.bvy,
        bspd: u0.bspd,
        vstd: u0.vstd,
        bdv: u0.bdv,
        bdv_i: u0.bdv_i,
        layers: (u0.layers || []).map(function (L) { return Object.assign({ alpha: 1.0 }, L); })
      };
    }

    var f = Math.max(0, Math.min(1, (t - u0.t) / dt));
    var f0 = 1 - f;
    var lerpOpt = function (a, b) {
      if (a == null && b == null) return null;
      if (a == null) return b;
      if (b == null) return a;
      return a * f0 + b * f;
    };

    var L0 = u0.layers || [];
    var L1 = u1.layers || [];
    var used1 = {};
    var outLayers = [];

    for (var i = 0; i < L0.length; i++) {
      var a = L0[i];
      var bestJ = -1, bestScore = 1e9;
      for (var j = 0; j < L1.length; j++) {
        if (used1[j]) continue;
        var b = L1[j];
        if (Boolean(a.st) !== Boolean(b.st)) continue;
        var d = Math.hypot(a.vx - b.vx, a.vy - b.vy);
        if (d > 7.5) continue;
        var sc = d - (a.gt != null && a.gt === b.gt ? 2.5 : 0);
        if (sc < bestScore) { bestScore = sc; bestJ = j; }
      }
      if (bestJ >= 0) {
        used1[bestJ] = true;
        var m = L1[bestJ];
        var vx = a.vx * f0 + m.vx * f;
        var vy = a.vy * f0 + m.vy * f;
        outLayers.push({
          i: a.i,
          vx: vx,
          vy: vy,
          spd: Math.hypot(vx, vy),
          dir: (Math.atan2(vy, vx) * 180 / Math.PI + 360) % 360,
          z: lerpOpt(a.z, m.z),
          ze: lerpOpt(a.ze, m.ze),
          coh: lerpOpt(a.coh, m.coh),
          fk: lerpOpt(a.fk, m.fk),
          fi: lerpOpt(a.fi, m.fi),
          snr: lerpOpt(a.snr, m.snr),
          st: a.st,
          gt: f < 0.5 ? a.gt : m.gt,
          dv: lerpOpt(a.dv, m.dv),
          dz: lerpOpt(a.dz, m.dz),
          alpha: 1.0
        });
      } else {
        outLayers.push(Object.assign({}, a, { alpha: Math.max(0.08, f0) }));
      }
    }
    for (var j2 = 0; j2 < L1.length; j2++) {
      if (!used1[j2]) {
        outLayers.push(Object.assign({}, L1[j2], { alpha: Math.max(0.08, f) }));
      }
    }

    var bvx = lerpOpt(u0.bvx, u1.bvx);
    var bvy = lerpOpt(u0.bvy, u1.bvy);
    return {
      idx: idx,
      uid: u0.uid,
      u: u0,
      age: age,
      pulse: 0,
      bvx: bvx,
      bvy: bvy,
      bspd: (bvx != null && bvy != null) ? Math.hypot(bvx, bvy) : lerpOpt(u0.bspd, u1.bspd),
      vstd: lerpOpt(u0.vstd, u1.vstd),
      bdv: lerpOpt(u0.bdv, u1.bdv),
      bdv_i: lerpOpt(u0.bdv_i, u1.bdv_i),
      layers: outLayers
    };
  }

  /* --- Canvas Sizing & Drawing Primitives --- */
  function sizeCanvas(cvs, targetH) {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var h = targetH || 580;
    if (cvs.style.height !== h + "px") {
      cvs.style.height = h + "px";
    }
    var w = Math.max(260, cvs.clientWidth || 560);
    if (cvs.width !== Math.round(w * dpr) || cvs.height !== Math.round(h * dpr)) {
      cvs.width = Math.round(w * dpr);
      cvs.height = Math.round(h * dpr);
    }
    var ctx = cvs.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function placeLabelsAvoidOverlap(items, minDy, yMin, yMax) {
    items.sort(function (a, b) { return a.y - b.y; });
    for (var i = 1; i < items.length; i++) {
      var prev = items[i - 1], cur = items[i];
      if (Math.abs(cur.x - prev.x) < 58 && (cur.y - prev.y) < minDy) {
        cur.y = prev.y + minDy;
      }
    }
    for (var j = items.length - 1; j >= 0; j--) {
      if (items[j].y > yMax) items[j].y = yMax;
      if (items[j].y < yMin) items[j].y = yMin;
    }
  }

  function drawDiamond(ctx, x, y, r, fill, stroke, lw, dash) {
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(x, y - r);
    ctx.lineTo(x + r, y);
    ctx.lineTo(x, y + r);
    ctx.lineTo(x - r, y);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lw || 1.5;
      if (dash) ctx.setLineDash(dash);
      ctx.stroke();
    }
    ctx.restore();
  }

  function project3D(nx, ny, nz, cx, cy, scale) {
    var yaw = state.cam3d.yaw;
    var pitch = state.cam3d.pitch;
    var cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
    var cp = Math.cos(pitch), sp = Math.sin(pitch);
    var x1 = nx * cyaw - ny * syaw;
    var y1 = nx * syaw + ny * cyaw;
    var y2 = y1 * cp - nz * sp;
    var z2 = y1 * sp + nz * cp;
    var persp = 3.8 / Math.max(1.4, 3.8 - y2 * 0.62);
    return {
      px: cx + x1 * scale * persp,
      py: cy - z2 * scale * persp,
      depth: y2
    };
  }

  /* --- LEFT PANEL: 2D Polar Velocity Radar (vx, vy) + Optional VMap Backdrop --- */
  var radarPickPts = [];

  function drawRadar(ctx, w, h, truth, rec, tc) {
    ctx.fillStyle = tc.radarBg;
    ctx.fillRect(0, 0, w, h);

    var vLim = activeVmax();
    var pad = 26;
    var cx = w * 0.5;
    var cy = h * 0.502;
    var R = Math.min(w - pad * 2 - 22, h - pad * 2 - 18) * 0.485;
    var uiScale = Math.max(1.0, Math.min(1.42, R / 230));
    var toPt = function (vx, vy) {
      var mv = mapVec(vx, vy, vLim);
      return { x: cx + mv.mx * R, y: cy - mv.my * R, u: mv.u };
    };

    /* Optional vmapk/i/x backdrop clipped to radar disk (warped to match radial scale) */
    var vf = getVmapFrame(state.vmapMode, state.t, rec.idx, truth.regime.id);
    if (vf) {
      var off = prepareVmapCanvas(vf, state.vmapMode, vLim, state.scaleMode);
      if (off) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, R, 0, Math.PI * 2);
        ctx.clip();
        ctx.globalAlpha = vf.isLive ? 0.88 : 0.65;
        ctx.imageSmoothingEnabled = true;
        if (state.scaleMode === "linear") {
          var halfPx = (vf.vmax / vLim) * R;
          ctx.drawImage(off, cx - halfPx, cy - halfPx, halfPx * 2, halfPx * 2);
        } else {
          ctx.drawImage(off, cx - R, cy - R, R * 2, R * 2);
        }
        ctx.restore();
      }
    }

    var isLightMap = !!(vf && state.vmapMode === "x");
    var ringCol = isLightMap ? "rgba(15,23,42,0.28)" : "rgba(148,163,184,0.28)";
    var axisCol = isLightMap ? "rgba(15,23,42,0.34)" : "rgba(148,163,184,0.34)";
    var ringTxt = isLightMap ? "#0f172a" : "#cbd5e1";

    /* Concentric speed rings (non-linear radial spacing expands 0..10 m/s center) */
    var rings = speedRings(vLim);
    ctx.save();
    for (var rIdx = 0; rIdx < rings.length; rIdx++) {
      var rv = rings[rIdx];
      var rp = mapSpeed(rv, vLim) * R;
      var isOuter = (rIdx === rings.length - 1);
      ctx.strokeStyle = isOuter ? (isLightMap ? "rgba(15,23,42,0.52)" : "#64748b") : ringCol;
      ctx.lineWidth = isOuter ? 1.45 : 0.95;
      ctx.setLineDash(isOuter ? [] : [4, 4]);
      ctx.beginPath();
      ctx.arc(cx, cy, rp, 0, Math.PI * 2);
      ctx.stroke();

      var rlbl = rv + (isOuter ? " m/s" : "");
      ctx.font = "600 " + Math.round(10 * uiScale) + "px ui-monospace, monospace";
      var rlw = ctx.measureText(rlbl).width;
      var rlh = Math.round(12 * uiScale);
      var rlx = cx + rp * 0.707 + 3;
      var rly = cy + rp * 0.707 + 2;
      ctx.fillStyle = isLightMap ? "rgba(255,255,255,0.78)" : "rgba(11,18,32,0.72)";
      ctx.fillRect(rlx - 2, rly - 1, rlw + 4, rlh + 1);
      ctx.fillStyle = ringTxt;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(rlbl, rlx, rly);
    }
    ctx.setLineDash([]);
    ctx.strokeStyle = axisCol;
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy);
    ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R);
    ctx.stroke();

    /* Compass labels */
    ctx.fillStyle = tc.radarMuted;
    ctx.font = "600 " + Math.round(11 * uiScale) + "px system-ui, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText("N (+vy)", cx, cy - R - 5);
    ctx.textBaseline = "top";
    ctx.fillText("S", cx, cy + R + 5);
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("E (+vx)", cx + R + 5, cy);
    ctx.textAlign = "right";
    ctx.fillText("W", cx - R - 5, cy);
    ctx.restore();

    /* Clip trajectories & vectors cleanly to radar disk when zoomed in */
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, R + 2, 0, Math.PI * 2);
    ctx.clip();

    /* Faint nominal R0 reference crosshairs (+) */
    ctx.save();
    ctx.strokeStyle = isLightMap ? "rgba(15,23,42,0.36)" : "rgba(148,163,184,0.38)";
    ctx.lineWidth = 1.05;
    for (var gn = 0; gn < gtNom.length; gn++) {
      var np = toPt(gtNom[gn].vx_mps, gtNom[gn].vy_mps);
      ctx.beginPath();
      ctx.moveTo(np.x - 3.5, np.y); ctx.lineTo(np.x + 3.5, np.y);
      ctx.moveTo(np.x, np.y - 3.5); ctx.lineTo(np.x, np.y + 3.5);
      ctx.stroke();
    }
    ctx.restore();

    /* Fading comet trails (3.2 s) */
    if (state.showTrails) {
      var trailDur = 3.2;
      var nTr = 16;
      var useInstTrail = state.truthMode !== "tavg";
      /* True layer trails for key layers (all 7, lighter for minor BL) */
      for (var k = 0; k < gtNom.length; k++) {
        var lc = altColor(gtNom[k].z_los_km);
        var pts = [];
        for (var j = 0; j < nTr; j++) {
          var tj = Math.max(tMin, state.t - trailDur * (1 - j / (nTr - 1)));
          var stj = evalTruthAt(tj);
          var arrJ = useInstTrail ? stj.inst[k] : stj.win[k];
          var ptJ = toPt(arrJ.vx, arrJ.vy);
          pts.push([ptJ.x, ptJ.y]);
        }
        for (var s = 0; s < pts.length - 1; s++) {
          var fr = (s + 1) / (pts.length - 1);
          ctx.save();
          ctx.strokeStyle = lc;
          ctx.globalAlpha = 0.06 + 0.45 * fr * fr;
          ctx.lineWidth = (k === jetIdx || k === blIdx) ? (1.0 + 1.6 * fr) : (0.7 + 0.9 * fr);
          ctx.beginPath();
          ctx.moveTo(pts[s][0], pts[s][1]);
          ctx.lineTo(pts[s + 1][0], pts[s + 1][1]);
          ctx.stroke();
          ctx.restore();
        }
      }
      /* Recovered bulk trail */
      var rPts = [];
      for (var ui = 0; ui < updates.length; ui++) {
        var uu = updates[ui];
        if (uu.t > state.t + 1e-4) break;
        if (uu.t >= state.t - trailDur * 1.4 && uu.bvx != null && uu.bvy != null) {
          var rpU = toPt(uu.bvx, uu.bvy);
          rPts.push({ x: rpU.x, y: rpU.y, age: state.t - uu.t });
        }
      }
      if (rec.bvx != null && rec.bvy != null) {
        var rpCur = toPt(rec.bvx, rec.bvy);
        rPts.push({ x: rpCur.x, y: rpCur.y, age: 0 });
      }
      for (var ri = 0; ri < rPts.length - 1; ri++) {
        var rfr = Math.max(0, 1 - rPts[ri + 1].age / (trailDur * 1.4));
        ctx.save();
        ctx.strokeStyle = "#38bdf8";
        ctx.globalAlpha = 0.12 + 0.65 * rfr * rfr;
        ctx.lineWidth = 1.2 + 1.4 * rfr;
        ctx.beginPath();
        ctx.moveTo(rPts[ri].x, rPts[ri].y);
        ctx.lineTo(rPts[ri + 1].x, rPts[ri + 1].y);
        ctx.stroke();
        ctx.restore();
      }
    }

    /* Pulsing gust halos on BL layers when burst_env > 0.15 */
    var isGust = truth.burst > 0.15;
    if (isGust && state.truthMode !== "tavg") {
      for (var gk = 0; gk < gtNom.length; gk++) {
        if (!gtNom[gk].is_bl) continue;
        var gp = toPt(truth.inst[gk].vx, truth.inst[gk].vy);
        var grad = Math.max(5.5, 22 * Math.sqrt(Math.max(0.02, gtNom[gk].cn2_frac)));
        ctx.save();
        ctx.strokeStyle = "rgba(251,146,60," + Math.min(0.7, 0.35 + truth.burst * 0.45).toFixed(2) + ")";
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.arc(gp.x, gp.y, grad * 1.55, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }
    }

    radarPickPts = [];

    /* Ground-truth target lookup (for error tethers) */
    var targetArr = state.truthMode === "inst" ? truth.inst : truth.win;
    var targetById = {};
    for (var tk = 0; tk < gtNom.length; tk++) targetById[gtNom[tk].index] = targetArr[tk];

    /* Draw True Layers (largest Cn2 first so smaller layers stay visible on top) */
    var gtOrder = gtNom.map(function (_, i) { return i; }).sort(function (a, b) {
      return (gtNom[b].cn2_frac || 0) - (gtNom[a].cn2_frac || 0);
    });

    for (var oi = 0; oi < gtOrder.length; oi++) {
      var k2 = gtOrder[oi];
      var g = gtNom[k2];
      var lc2 = altColor(g.z_los_km);
      var rad2 = Math.max(5.5, 25 * uiScale * Math.sqrt(Math.max(0.015, g.cn2_frac || 0.05)));
      var pI = truth.inst[k2];
      var pW = truth.win[k2];
      var ptI = toPt(pI.vx, pI.vy);
      var ptW = toPt(pW.vx, pW.vy);

      if (state.truthMode === "both") {
        /* Lag arrow from causal tavg target -> instantaneous truth */
        if (Math.hypot(ptI.x - ptW.x, ptI.y - ptW.y) > 2.5) {
          ctx.save();
          ctx.strokeStyle = lc2;
          ctx.globalAlpha = 0.50;
          ctx.setLineDash([2, 2]);
          ctx.lineWidth = 1.3;
          ctx.beginPath(); ctx.moveTo(ptW.x, ptW.y); ctx.lineTo(ptI.x, ptI.y); ctx.stroke();
          ctx.restore();
        }
        /* Ghost diamond for causal tavg-windowed target */
        drawDiamond(ctx, ptW.x, ptW.y, rad2 * 0.92, "rgba(255,255,255,0.08)", lc2, 1.55, [3, 2]);
        /* Crisp bright diamond for instantaneous truth */
        drawDiamond(ctx, ptI.x, ptI.y, rad2, lc2.replace("rgb(", "rgba(").replace(")", ",0.36)"), "#ffffff", 1.7);
        radarPickPts.push({
          px: ptI.x, py: ptI.y, r: rad2 + 6, kind: "true",
          title: "GT" + g.index + " \u00b7 " + g.regime + " (True)",
          lines: [
            "Inst: (" + pI.vx.toFixed(1) + ", " + pI.vy.toFixed(1) + ") m/s \u00b7 " + pI.spd.toFixed(1) + " m/s @ " + pI.dir.toFixed(0) + "\u00b0",
            "tavg (" + tavgS.toFixed(1) + "s): (" + pW.vx.toFixed(1) + ", " + pW.vy.toFixed(1) + ") m/s \u00b7 " + pW.spd.toFixed(1) + " m/s",
            "z_LOS = " + g.z_los_km.toFixed(2) + " km \u00b7 Cn\u00b2 = " + (g.cn2_frac * 100).toFixed(1) + "%"
          ]
        });
      } else {
        var pSel = state.truthMode === "inst" ? pI : pW;
        var ptS = toPt(pSel.vx, pSel.vy);
        drawDiamond(ctx, ptS.x, ptS.y, rad2, lc2.replace("rgb(", "rgba(").replace(")", ",0.38)"), "#ffffff", 1.75);
        radarPickPts.push({
          px: ptS.x, py: ptS.y, r: rad2 + 6, kind: "true",
          title: "GT" + g.index + " \u00b7 " + g.regime + (state.truthMode === "inst" ? " (Inst True)" : " (tavg Target)"),
          lines: [
            "(" + pSel.vx.toFixed(1) + ", " + pSel.vy.toFixed(1) + ") m/s \u00b7 " + pSel.spd.toFixed(1) + " m/s @ " + pSel.dir.toFixed(0) + "\u00b0",
            "z_LOS = " + g.z_los_km.toFixed(2) + " km \u00b7 Cn\u00b2 = " + (g.cn2_frac * 100).toFixed(1) + "%"
          ]
        });
      }
    }

    /* Key true layer labels (BL, Jet, Mid/High FA) with overlap avoidance */
    var gtLabelItems = [];
    [blIdx, jetIdx, 5, 6].forEach(function (ki) {
      if (ki < 0 || ki >= gtNom.length) return;
      if (gtLabelItems.some(function (it) { return it.ki === ki; })) return;
      var pL = state.truthMode === "tavg" ? truth.win[ki] : truth.inst[ki];
      if (pL.spd > vLim * 1.02) return;
      var lpL = toPt(pL.vx, pL.vy);
      var altTag = gtNom[ki].z_los_km >= 1 ? (gtNom[ki].z_los_km.toFixed(0) + "k") : (Math.round(gtNom[ki].alt_agl_m) + "m");
      var lbl = ki === jetIdx ? ("Jet GT" + gtNom[ki].index) : (ki === blIdx ? ("BL GT" + gtNom[ki].index) : ("GT" + gtNom[ki].index + " " + altTag));
      gtLabelItems.push({ ki: ki, x: lpL.x, y: lpL.y + 13 * uiScale, lbl: lbl, col: altColor(gtNom[ki].z_los_km) });
    });
    placeLabelsAvoidOverlap(gtLabelItems, Math.round(15 * uiScale), 26, h - 26);
    gtLabelItems.forEach(function (it) {
      ctx.save();
      ctx.font = "600 " + Math.round(10.5 * uiScale) + "px system-ui, sans-serif";
      var tw = ctx.measureText(it.lbl).width;
      var lh = Math.round(14 * uiScale);
      ctx.fillStyle = "rgba(11,18,32,0.82)";
      ctx.fillRect(it.x - tw / 2 - 4, it.y - 1, tw + 8, lh);
      ctx.fillStyle = it.col;
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(it.lbl, it.x, it.y);
      ctx.restore();
    });

    /* Draw Bulk Wind Vectors (True dashed vs. Recovered solid) */
    var tb = state.truthMode === "inst" ? truth.instBulk : truth.winBulk;
    var ptTb = toPt(tb.vx, tb.vy);
    ctx.save();
    ctx.strokeStyle = "rgba(250,204,21,0.72)";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ptTb.x, ptTb.y); ctx.stroke();
    ctx.restore();
    drawDiamond(ctx, ptTb.x, ptTb.y, 5.2, "#facc15", "#0b1220", 1.2);

    if (rec.bvx != null && rec.bvy != null) {
      var ptRb = toPt(rec.bvx, rec.bvy);
      if (isBulkOnly && rec.vstd != null && rec.vstd > 0.2) {
        ctx.save();
        ctx.strokeStyle = "rgba(56,189,248,0.45)";
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        for (var va = 0; va <= 48; va++) {
          var vth = (va / 48) * Math.PI * 2;
          var vp = toPt(rec.bvx + rec.vstd * Math.cos(vth), rec.bvy + rec.vstd * Math.sin(vth));
          if (va === 0) ctx.moveTo(vp.x, vp.y); else ctx.lineTo(vp.x, vp.y);
        }
        ctx.stroke();
        ctx.restore();
      }
      if (state.showTethers) {
        ctx.save();
        ctx.strokeStyle = errColor(state.truthMode === "inst" ? rec.bdv_i : rec.bdv);
        ctx.setLineDash([3, 2]);
        ctx.lineWidth = isBulkOnly ? 2.0 : 1.3;
        ctx.beginPath(); ctx.moveTo(ptRb.x, ptRb.y); ctx.lineTo(ptTb.x, ptTb.y); ctx.stroke();
        ctx.restore();
      }
      ctx.save();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = isBulkOnly ? 2.4 : 1.6;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ptRb.x, ptRb.y); ctx.stroke();
      ctx.fillStyle = "#38bdf8";
      ctx.strokeStyle = "#0b1220";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.arc(ptRb.x, ptRb.y, isBulkOnly ? 6.2 : 4.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.restore();
      radarPickPts.push({
        px: ptRb.x, py: ptRb.y, r: 9, kind: "bulk",
        title: "mlt-windlayers Bulk Mean v\u0304",
        lines: [
          "Rec v\u0304: (" + rec.bvx.toFixed(1) + ", " + rec.bvy.toFixed(1) + ") m/s \u00b7 |v\u0304|=" + Number(rec.bspd || 0).toFixed(1) + " m/s",
          "True v\u0304: (" + tb.vx.toFixed(1) + ", " + tb.vy.toFixed(1) + ") m/s \u00b7 |\u0394v|=" + (rec.bdv != null ? rec.bdv.toFixed(2) : "--") + " m/s"
        ]
      });
    }

    /* Draw Recovered Layers + Error Tethers */
    var recLabels = [];
    for (var li = 0; li < rec.layers.length; li++) {
      var L = rec.layers[li];
      if (L.st && !state.showStatic) continue;
      var ptR = toPt(L.vx, L.vy);
      var rx = ptR.x, ry = ptR.y;
      var lrad = Math.max(5.5, 25 * uiScale * Math.sqrt(Math.max(0.015, L.fk || 0.05)));
      var alpha = L.alpha != null ? L.alpha : 1.0;

      /* Error tether to matched ground truth */
      var mgt = L.gt != null ? targetById[L.gt] : null;
      var dvCur = mgt ? Math.hypot(L.vx - mgt.vx, L.vy - mgt.vy) : L.dv;
      if (state.showTethers && mgt && !L.st) {
        var ptGt = toPt(mgt.vx, mgt.vy);
        ctx.save();
        ctx.globalAlpha = 0.88 * alpha;
        ctx.strokeStyle = errColor(dvCur);
        ctx.lineWidth = 2.0 * uiScale;
        ctx.setLineDash([5, 3]);
        ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(ptGt.x, ptGt.y); ctx.stroke();
        ctx.restore();
      }

      /* Subtle pulse halo on fresh discrete update */
      if (rec.pulse > 0.02 && !L.st) {
        ctx.save();
        ctx.strokeStyle = "#22d3ee";
        ctx.globalAlpha = rec.pulse * 0.55;
        ctx.lineWidth = 2.0;
        ctx.beginPath(); ctx.arc(rx, ry, lrad + (1 - rec.pulse) * 18, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }

      ctx.save();
      ctx.globalAlpha = alpha;
      var ringC = L.st ? "#94a3b8" : (L.z != null ? altColor(Math.max(0, L.z)) : "#22d3ee");
      /* Dark outer halo for crisp legibility over Inferno/Viridis/RdBu */
      ctx.strokeStyle = "rgba(11,18,32,0.94)";
      ctx.lineWidth = 5.0 * uiScale;
      ctx.beginPath(); ctx.arc(rx, ry, lrad, 0, Math.PI * 2); ctx.stroke();
      /* Crisp colored ring */
      ctx.strokeStyle = ringC;
      ctx.lineWidth = 2.8 * uiScale;
      ctx.beginPath(); ctx.arc(rx, ry, lrad, 0, Math.PI * 2); ctx.stroke();
      /* Inner bright dot */
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.arc(rx, ry, 2.3 * uiScale, 0, Math.PI * 2); ctx.fill();
      ctx.restore();

      if (L.spd <= vLim * 1.03) {
        recLabels.push({ x: rx + lrad + 5, y: ry - 2, lbl: "L" + L.i, alpha: alpha });
      }

      var tipLines = [
        "Rec: (" + L.vx.toFixed(1) + ", " + L.vy.toFixed(1) + ") m/s \u00b7 " + L.spd.toFixed(1) + " m/s @ " + L.dir.toFixed(0) + "\u00b0",
        "z_LOS = " + (L.z != null ? (L.z.toFixed(2) + (L.ze ? " \u00b1 " + L.ze.toFixed(2) : "") + " km") : "--") +
          (L.coh != null ? (" \u00b7 coh=" + L.coh.toFixed(2)) : ""),
        "frac_k = " + (L.fk != null ? (L.fk * 100).toFixed(1) + "%" : "--") +
          (L.snr != null ? (" \u00b7 SNR=" + L.snr.toFixed(1)) : "")
      ];
      if (L.gt != null) {
        tipLines.push("Matched GT" + L.gt + ": |\u0394v|=" + (dvCur != null ? dvCur.toFixed(2) : "--") + " m/s" +
          (L.dz != null ? (" \u00b7 \u0394z=" + (L.dz >= 0 ? "+" : "") + L.dz.toFixed(2) + " km") : ""));
      }
      radarPickPts.push({
        px: rx, py: ry, r: lrad + 6, kind: "rec",
        title: "Recovered L" + L.i + (L.st ? " (static)" : ""),
        lines: tipLines
      });
    }

    placeLabelsAvoidOverlap(recLabels, Math.round(14 * uiScale), 26, h - 26);
    recLabels.forEach(function (rl) {
      ctx.save();
      ctx.globalAlpha = rl.alpha;
      ctx.font = "700 " + Math.round(10.5 * uiScale) + "px ui-monospace, monospace";
      var tw = ctx.measureText(rl.lbl).width;
      var lh = Math.round(13 * uiScale);
      ctx.fillStyle = isLightMap ? "rgba(255,255,255,0.82)" : "rgba(11,18,32,0.82)";
      ctx.fillRect(rl.x - 2, rl.y - lh + 1, tw + 4, lh);
      ctx.fillStyle = isLightMap ? "#0f172a" : "#e0f2fe";
      ctx.textAlign = "left"; ctx.textBaseline = "bottom";
      ctx.fillText(rl.lbl, rl.x, rl.y);
      ctx.restore();
    });

    /* End radar disk clip */
    ctx.restore();

    /* Off-range jet indicator when zoomed in below jet speed */
    if (jetIdx >= 0 && jetIdx < truth.inst.length) {
      var pJet = state.truthMode === "tavg" ? truth.win[jetIdx] : truth.inst[jetIdx];
      if (pJet.spd > vLim) {
        var jAng = Math.atan2(-pJet.vy, pJet.vx);
        var ex = cx + Math.cos(jAng) * (R - 2);
        var ey = cy + Math.sin(jAng) * (R - 2);
        ctx.save();
        ctx.fillStyle = "#fbbf24";
        ctx.strokeStyle = "#0b1220";
        ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.arc(ex, ey, 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.font = "700 10px ui-monospace, monospace";
        ctx.fillStyle = "#fbbf24";
        ctx.textAlign = Math.cos(jAng) > 0 ? "right" : "left";
        ctx.textBaseline = "middle";
        ctx.fillText("Jet " + pJet.spd.toFixed(0) + "m/s \u2192", ex - Math.cos(jAng) * 10, ey - Math.sin(jAng) * 10);
        ctx.restore();
      }
    }

    /* Top-left Gust / Regime / Scale badge & Top-right VMap badge */
    ctx.save();
    var rInfo = REG_BADGE[truth.regime.id] || { bg: "rgba(148,163,184,0.18)", darkFg: "#cbd5e1" };
    var regText = truth.regime.id + (truth.regime.rot ? (" " + (truth.regime.rot > 0 ? "+" : "") + truth.regime.rot.toFixed(0) + "\u00b0") : " Nom") +
      "  \u00b1" + Math.round(vLim) + " m/s \u00b7 " + scaleLabel();
    ctx.font = "700 11px system-ui, sans-serif";
    var rtw = ctx.measureText(regText).width;
    ctx.fillStyle = "rgba(15,23,42,0.88)";
    ctx.strokeStyle = rInfo.darkFg || "#60a5fa";
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.roundRect ? ctx.roundRect(10, 10, rtw + 14, 22, 5) : ctx.rect(10, 10, rtw + 14, 22);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = rInfo.darkFg || "#60a5fa";
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText(regText, 17, 21);

    if (isGust) {
      var gtxt = "GUST " + Math.round(truth.burst * 100) + "%";
      var gtw = ctx.measureText(gtxt).width;
      ctx.fillStyle = "rgba(234,88,12,0.92)";
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(10, 37, gtw + 12, 19, 4) : ctx.rect(10, 37, gtw + 12, 19);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.fillText(gtxt, 16, 46.5);
    }

    if (vf) {
      ctx.font = "600 10px ui-monospace, monospace";
      var vtw = ctx.measureText(vf.badge).width;
      ctx.fillStyle = "rgba(15,23,42,0.86)";
      ctx.strokeStyle = vf.isLive ? "#22d3ee" : "#64748b";
      ctx.lineWidth = 1.0;
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(w - vtw - 22, 10, vtw + 12, 20, 4) : ctx.rect(w - vtw - 22, 10, vtw + 12, 20);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = vf.isLive ? "#67e8f9" : "#cbd5e1";
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(vf.badge, w - 16, 20);
    }

    /* Compact Altitude Colorbar (0 -> 22 km) in bottom-right corner with translucent card */
    var cbW = 10, cbH = 88, cbX = w - 44, cbY = h - cbH - 30;
    ctx.fillStyle = "rgba(11,18,32,0.80)";
    ctx.strokeStyle = "rgba(148,163,184,0.28)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.roundRect ? ctx.roundRect(cbX - 8, cbY - 19, 46, cbH + 27, 5) : ctx.rect(cbX - 8, cbY - 19, 46, cbH + 27);
    ctx.fill(); ctx.stroke();
    for (var cyi = 0; cyi < cbH; cyi++) {
      var zk = 22 * (1 - cyi / cbH);
      ctx.fillStyle = altColor(zk);
      ctx.fillRect(cbX, cbY + cyi, cbW, 1.5);
    }
    ctx.strokeStyle = "rgba(148,163,184,0.55)";
    ctx.strokeRect(cbX, cbY, cbW, cbH);
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "9.5px ui-monospace, monospace";
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("22k", cbX + cbW + 4, cbY + 2);
    ctx.fillText("9k", cbX + cbW + 4, cbY + cbH * (1 - 9 / 22));
    ctx.fillText("0m", cbX + cbW + 4, cbY + cbH - 1);
    ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText("z_LOS", cbX + cbW / 2 + 9, cbY - 4);

    /* Bottom-left concise symbol key pill inside radar */
    var keyY = h - 14;
    ctx.font = "600 10px system-ui, sans-serif";
    var kTail = "\u0394v err \u00b7 Color=z_LOS \u00b7 Scroll=zoom";
    var keyW = Math.min(cbX - 16, Math.ceil(182 + ctx.measureText(kTail).width + 10));
    ctx.fillStyle = "rgba(11,18,32,0.84)";
    ctx.strokeStyle = "rgba(148,163,184,0.28)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.roundRect ? ctx.roundRect(8, keyY - 11, keyW, 21, 5) : ctx.rect(8, keyY - 11, keyW, 21);
    ctx.fill(); ctx.stroke();
    ctx.save();
    ctx.beginPath(); ctx.rect(8, keyY - 11, keyW - 4, 22); ctx.clip();
    var kx = 17;
    drawDiamond(ctx, kx, keyY, 4.5, "rgba(251,191,36,0.45)", "#ffffff", 1.3);
    ctx.fillStyle = "#e2e8f0";
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("True Inst", kx + 7, keyY);
    kx += 60;
    drawDiamond(ctx, kx, keyY, 4.2, null, "#fbbf24", 1.3, [2, 1.5]);
    ctx.fillText("tavg", kx + 7, keyY);
    kx += 38;
    ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 2.1;
    ctx.beginPath(); ctx.arc(kx, keyY, 4.2, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(kx, keyY, 1.4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText("Rec L_k", kx + 8, keyY);
    kx += 54;
    ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 1.8; ctx.setLineDash([4, 2]);
    ctx.beginPath(); ctx.moveTo(kx - 4, keyY); ctx.lineTo(kx + 9, keyY); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillText(kTail, kx + 13, keyY);
    ctx.restore();
    ctx.restore();

    if (radarHdrEl) {
      radarHdrEl.textContent = "2D Velocity Radar (vx, vy, " + scaleLabel() + ", \u00b1" + Math.round(vLim) + " m/s)" +
        (vf ? (" \u00b7 " + vf.badge) : " \u00b7 Dark Radar");
    }
  }

  /* --- RIGHT PANEL A (DEFAULT): Orbiting 3D Wind Column (vx, vy, z_LOS) --- */
  var rightPickPts = [];

  function drawWind3D(ctx, w, h, truth, rec, tc) {
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    var vMax3 = activeVmax();
    var zMin = -2, zMax = 24;
    var cx = w * 0.5;
    var cy = h * 0.555;
    var scale = Math.min(w - 64, h - 56) * 0.465 * state.cam3d.zoom;
    var uiScale = Math.max(1.0, Math.min(1.42, scale / 245));

    function W3(vx, vy, z) {
      var mv = mapVec(vx, vy, vMax3);
      return project3D(mv.mx, mv.my, (z - zMin) / (zMax - zMin) - 0.5, cx, cy, scale);
    }

    /* Polar floor grid at z = 0 (non-linear radial rings) + subtle altitude reference rings at 10 & 20 km */
    ctx.save();
    var rings3 = speedRings(vMax3);
    for (var r3i = 0; r3i < rings3.length; r3i++) {
      var rv = rings3[r3i];
      var isOut = (r3i === rings3.length - 1);
      ctx.strokeStyle = isOut ? tc.axis : tc.grid;
      ctx.lineWidth = isOut ? 1.45 : 0.95;
      ctx.setLineDash(isOut ? [] : [4, 4]);
      ctx.beginPath();
      for (var a = 0; a <= 64; a++) {
        var th = (a / 64) * Math.PI * 2;
        var p = W3(rv * Math.cos(th), rv * Math.sin(th), 0);
        if (a === 0) ctx.moveTo(p.px, p.py); else ctx.lineTo(p.px, p.py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      var lp = W3(rv, 0, 0);
      ctx.fillStyle = tc.muted;
      ctx.font = Math.round(10 * uiScale) + "px ui-monospace, monospace";
      ctx.textAlign = "left"; ctx.textBaseline = "top";
      ctx.fillText(rv + (isOut ? " m/s" : ""), lp.px + 3, lp.py + 2);
    }
    /* Subtle upper-altitude rings at z = 10 km and 20 km for crisp 3D depth perception */
    [10, 20].forEach(function (zRing) {
      ctx.save();
      ctx.strokeStyle = tc.grid;
      ctx.globalAlpha = 0.45;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      for (var a2 = 0; a2 <= 64; a2++) {
        var th2 = (a2 / 64) * Math.PI * 2;
        var p2 = W3(vMax3 * Math.cos(th2), vMax3 * Math.sin(th2), zRing);
        if (a2 === 0) ctx.moveTo(p2.px, p2.py); else ctx.lineTo(p2.px, p2.py);
      }
      ctx.stroke();
      ctx.restore();
    });

    var ax0 = W3(-vMax3, 0, 0), ax1 = W3(vMax3, 0, 0);
    var ay0 = W3(0, -vMax3, 0), ay1 = W3(0, vMax3, 0);
    var az0 = W3(0, 0, 0), az1 = W3(0, 0, zMax);
    ctx.strokeStyle = tc.axis;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(ax0.px, ax0.py); ctx.lineTo(ax1.px, ax1.py);
    ctx.moveTo(ay0.px, ay0.py); ctx.lineTo(ay1.px, ay1.py);
    ctx.moveTo(az0.px, az0.py); ctx.lineTo(az1.px, az1.py);
    ctx.stroke();

    ctx.fillStyle = tc.muted;
    ctx.font = Math.round(10.5 * uiScale) + "px ui-monospace, monospace";
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    [0, 5, 10, 15, 20].forEach(function (zt) {
      var zp = W3(0, 0, zt);
      ctx.beginPath(); ctx.moveTo(zp.px - 5, zp.py); ctx.lineTo(zp.px + 5, zp.py); ctx.stroke();
      ctx.fillText(zt + " km", zp.px - 7, zp.py);
    });
    ctx.fillStyle = tc.text;
    ctx.font = "600 " + Math.round(11.5 * uiScale) + "px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("z_LOS [km]", az1.px, az1.py - 14);
    ctx.fillText("+vx [m/s]", ax1.px + 20, ax1.py);
    ctx.fillText("+vy [m/s]", ay1.px + 20, ay1.py);
    ctx.restore();

    /* Optional 3D comet trails for Jet and BL */
    if (state.showTrails) {
      [blIdx, jetIdx].forEach(function (ki) {
        if (ki < 0 || ki >= gtNom.length) return;
        var zk = gtNom[ki].z_los_km;
        var col = altColor(zk);
        var pts3 = [];
        for (var j = 0; j < 14; j++) {
          var tj = Math.max(tMin, state.t - 3.2 * (1 - j / 13));
          var stj = evalTruthAt(tj);
          var pj = state.truthMode === "tavg" ? stj.win[ki] : stj.inst[ki];
          pts3.push(W3(pj.vx, pj.vy, zk));
        }
        for (var s = 0; s < pts3.length - 1; s++) {
          var fr = (s + 1) / (pts3.length - 1);
          ctx.save();
          ctx.strokeStyle = col;
          ctx.globalAlpha = 0.08 + 0.55 * fr * fr;
          ctx.lineWidth = 1.0 + 1.4 * fr;
          ctx.beginPath(); ctx.moveTo(pts3[s].px, pts3[s].py); ctx.lineTo(pts3[s + 1].px, pts3[s + 1].py); ctx.stroke();
          ctx.restore();
        }
      });
    }

    var drawItems = [];
    rightPickPts = [];
    var targetArr = state.truthMode === "inst" ? truth.inst : truth.win;
    var targetById = {};
    var gtNomById = {};
    for (var ti = 0; ti < gtNom.length; ti++) {
      targetById[gtNom[ti].index] = targetArr[ti];
      gtNomById[gtNom[ti].index] = gtNom[ti];
    }

    /* Add True 3D vectors */
    for (var k = 0; k < gtNom.length; k++) {
      var g = gtNom[k];
      var pI3 = truth.inst[k];
      var pW3 = truth.win[k];
      var pT = state.truthMode === "tavg" ? pW3 : pI3;
      var o3 = W3(0, 0, g.z_los_km);
      var p3 = W3(pT.vx, pT.vy, g.z_los_km);
      var w3 = state.truthMode === "both" ? W3(pW3.vx, pW3.vy, g.z_los_km) : null;
      var f3 = W3(pT.vx, pT.vy, 0);
      var rad = Math.max(4.5, 18 * uiScale * Math.sqrt(Math.max(0.015, g.cn2_frac || 0.05)));
      var colG = altColor(g.z_los_km);
      drawItems.push({
        d: p3.depth, kind: "true", o3: o3, p3: p3, w3: w3, f3: f3, rad: rad, color: colG,
        label: (k === jetIdx || k === blIdx || k === 5 || k === 6) ? ("GT" + g.index) : "",
        alpha: 0.94
      });
      rightPickPts.push({
        px: p3.px, py: p3.py, r: rad + 6,
        title: "GT" + g.index + " · " + g.regime + " (True)",
        lines: [
          "(" + pT.vx.toFixed(1) + ", " + pT.vy.toFixed(1) + ") m/s · " + pT.spd.toFixed(1) + " m/s",
          "z_LOS = " + g.z_los_km.toFixed(2) + " km · Cn\u00b2 = " + (g.cn2_frac * 100).toFixed(1) + "%"
        ]
      });
    }

    /* Add Recovered 3D vectors + 3D error tethers */
    for (var li = 0; li < rec.layers.length; li++) {
      var L = rec.layers[li];
      if (L.st && !state.showStatic) continue;
      var zl = L.z != null ? Math.max(zMin, Math.min(zMax, L.z)) : 0;
      var ro3 = W3(0, 0, zl);
      var rp3 = W3(L.vx, L.vy, zl);
      var rf3 = W3(L.vx, L.vy, 0);
      var eLo = (L.ze && L.ze > 0.05) ? W3(L.vx, L.vy, Math.max(zMin, zl - L.ze)) : null;
      var eHi = (L.ze && L.ze > 0.05) ? W3(L.vx, L.vy, Math.min(zMax, zl + L.ze)) : null;
      var rrad = Math.max(4.8, 18 * uiScale * Math.sqrt(Math.max(0.015, L.fk || 0.05)));
      var mgt = L.gt != null ? targetById[L.gt] : null;
      var mgn = L.gt != null ? gtNomById[L.gt] : null;
      var t3 = (mgt && mgn) ? W3(mgt.vx, mgt.vy, mgn.z_los_km) : null;
      var dvCur = mgt ? Math.hypot(L.vx - mgt.vx, L.vy - mgt.vy) : L.dv;
      var recCol = L.st ? "#94a3b8" : (L.z != null ? altColor(Math.max(0, L.z)) : (tc.dark ? "#38bdf8" : "#2563eb"));
      drawItems.push({
        d: rp3.depth + 0.02, kind: "rec", o3: ro3, p3: rp3, f3: rf3, eLo: eLo, eHi: eHi, t3: t3,
        dv: dvCur, rad: rrad, color: recCol,
        label: "L" + L.i, alpha: L.alpha != null ? L.alpha : 1.0
      });
      rightPickPts.push({
        px: rp3.px, py: rp3.py, r: rrad + 6,
        title: "Recovered L" + L.i,
        lines: [
          "(" + L.vx.toFixed(1) + ", " + L.vy.toFixed(1) + ") m/s · " + L.spd.toFixed(1) + " m/s",
          "z_LOS = " + (L.z != null ? L.z.toFixed(2) + (L.ze ? " \u00b1 " + L.ze.toFixed(2) : "") + " km" : "--") +
            (L.coh != null ? (" · coh=" + L.coh.toFixed(2)) : ""),
          L.gt != null ? ("Matched GT" + L.gt + ": |\u0394v|=" + (dvCur != null ? dvCur.toFixed(2) : "--") + " m/s" +
            (L.dz != null ? (" · \u0394z=" + (L.dz >= 0 ? "+" : "") + L.dz.toFixed(2) + " km") : "")) : "Unmatched peak"
        ]
      });
    }

    /* Bulk-only Tier 2 recovered vector at z = 0 */
    if (isBulkOnly && rec.bvx != null && rec.bvy != null) {
      var bo3 = W3(0, 0, 0), bp3 = W3(rec.bvx, rec.bvy, 0);
      var tb = state.truthMode === "inst" ? truth.instBulk : truth.winBulk;
      drawItems.push({
        d: bp3.depth + 0.05, kind: "rec", o3: bo3, p3: bp3, f3: bp3,
        t3: W3(tb.vx, tb.vy, 0), dv: rec.bdv, rad: 6.5, color: tc.dark ? "#38bdf8" : "#2563eb",
        label: "Rec v\u0304", alpha: 1.0
      });
    }

    /* Depth-sort back to front */
    drawItems.sort(function (a, b) { return a.d - b.d; });
    drawItems.forEach(function (it) {
      ctx.save();
      ctx.globalAlpha = it.alpha;

      /* Faint drop-line to z = 0 floor */
      ctx.strokeStyle = it.color;
      ctx.globalAlpha = 0.22 * it.alpha;
      ctx.setLineDash([2, 3]);
      ctx.lineWidth = 1.0;
      ctx.beginPath(); ctx.moveTo(it.f3.px, it.f3.py); ctx.lineTo(it.p3.px, it.p3.py); ctx.stroke();

      /* 3D error tether to matched true layer */
      if (state.showTethers && it.t3) {
        ctx.globalAlpha = 0.85 * it.alpha;
        ctx.strokeStyle = errColor(it.dv);
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(it.p3.px, it.p3.py); ctx.lineTo(it.t3.px, it.t3.py); ctx.stroke();
      }

      /* Vector shaft from (0,0,z) -> (vx,vy,z) + crisp arrowhead */
      ctx.globalAlpha = 0.94 * it.alpha;
      ctx.strokeStyle = it.color;
      ctx.lineWidth = (it.kind === "rec" ? 2.7 : 2.1) * uiScale;
      ctx.setLineDash(it.kind === "true" ? [6, 3] : []);
      ctx.beginPath(); ctx.moveTo(it.o3.px, it.o3.py); ctx.lineTo(it.p3.px, it.p3.py); ctx.stroke();
      ctx.setLineDash([]);
      var segLen = Math.hypot(it.p3.px - it.o3.px, it.p3.py - it.o3.py);
      if (segLen > it.rad + 8) {
        var ang3 = Math.atan2(it.p3.py - it.o3.py, it.p3.px - it.o3.px);
        var tipX = it.p3.px - Math.cos(ang3) * (it.rad + 1);
        var tipY = it.p3.py - Math.sin(ang3) * (it.rad + 1);
        var al3 = 8.5 * uiScale;
        ctx.fillStyle = it.color;
        ctx.beginPath();
        ctx.moveTo(tipX, tipY);
        ctx.lineTo(tipX - al3 * Math.cos(ang3 - 0.36), tipY - al3 * Math.sin(ang3 - 0.36));
        ctx.lineTo(tipX - al3 * Math.cos(ang3 + 0.36), tipY - al3 * Math.sin(ang3 + 0.36));
        ctx.closePath();
        ctx.fill();
      }

      /* Vertical zerr bar with crisp end-caps */
      if (it.eLo && it.eHi) {
        ctx.strokeStyle = tc.dark ? "rgba(11,18,32,0.8)" : "rgba(15,23,42,0.45)";
        ctx.lineWidth = 3.0 * uiScale;
        ctx.beginPath(); ctx.moveTo(it.eLo.px, it.eLo.py); ctx.lineTo(it.eHi.px, it.eHi.py); ctx.stroke();
        ctx.strokeStyle = it.color;
        ctx.lineWidth = 1.7 * uiScale;
        ctx.beginPath();
        ctx.moveTo(it.eLo.px, it.eLo.py); ctx.lineTo(it.eHi.px, it.eHi.py);
        ctx.moveTo(it.eLo.px - 3.2, it.eLo.py); ctx.lineTo(it.eLo.px + 3.2, it.eLo.py);
        ctx.moveTo(it.eHi.px - 3.2, it.eHi.py); ctx.lineTo(it.eHi.px + 3.2, it.eHi.py);
        ctx.stroke();
      }

      /* Tip marker (unified with 2D Radar & Legend: Diamond = True, Ring+Dot = Rec, Color = z_LOS) */
      if (it.kind === "true") {
        if (it.w3) {
          ctx.save();
          ctx.strokeStyle = it.color;
          ctx.globalAlpha = 0.55 * it.alpha;
          ctx.setLineDash([2, 2]);
          ctx.lineWidth = 1.25;
          ctx.beginPath(); ctx.moveTo(it.w3.px, it.w3.py); ctx.lineTo(it.p3.px, it.p3.py); ctx.stroke();
          ctx.restore();
          drawDiamond(ctx, it.w3.px, it.w3.py, it.rad * 0.85, null, it.color, 1.35, [3, 2]);
        }
        drawDiamond(ctx, it.p3.px, it.p3.py, it.rad, it.color, tc.dark ? "#ffffff" : "#0f172a", 1.5);
      } else {
        ctx.strokeStyle = tc.dark ? "rgba(11,18,32,0.92)" : "rgba(15,23,42,0.82)";
        ctx.lineWidth = 4.6 * uiScale;
        ctx.beginPath(); ctx.arc(it.p3.px, it.p3.py, it.rad, 0, Math.PI * 2); ctx.stroke();
        ctx.strokeStyle = it.color;
        ctx.lineWidth = 2.6 * uiScale;
        ctx.beginPath(); ctx.arc(it.p3.px, it.p3.py, it.rad, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = tc.dark ? "#ffffff" : "#0f172a";
        ctx.beginPath(); ctx.arc(it.p3.px, it.p3.py, 2.2 * uiScale, 0, Math.PI * 2); ctx.fill();
      }

      if (it.label) {
        ctx.font = "700 " + Math.round(10.5 * uiScale) + "px ui-monospace, monospace";
        var ltw = ctx.measureText(it.label).width;
        var llh = Math.round(13 * uiScale);
        var lx3 = it.p3.px + it.rad + 4;
        var ly3 = it.p3.py - 1;
        ctx.fillStyle = tc.dark ? "rgba(15,23,42,0.78)" : "rgba(255,255,255,0.82)";
        ctx.fillRect(lx3 - 2, ly3 - llh + 1, ltw + 4, llh);
        ctx.fillStyle = tc.text;
        ctx.textAlign = "left"; ctx.textBaseline = "bottom";
        ctx.fillText(it.label, lx3, ly3);
      }
      ctx.restore();
    });

    /* Top-left scale & range badge */
    ctx.save();
    var s3Txt = "Scale: " + scaleLabel() + "  \u00b7  \u00b1" + Math.round(vMax3) + " m/s";
    ctx.font = "700 10.5px system-ui, sans-serif";
    var s3W = ctx.measureText(s3Txt).width;
    ctx.fillStyle = tc.dark ? "rgba(15,23,42,0.86)" : "rgba(248,250,252,0.92)";
    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1.1;
    ctx.beginPath(); ctx.roundRect ? ctx.roundRect(10, 10, s3W + 14, 21, 5) : ctx.rect(10, 10, s3W + 14, 21);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = tc.text;
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText(s3Txt, 17, 20.5);

    /* Bottom-left visual symbol key pill + orbit hint */
    var k3Y = h - 14;
    ctx.font = "600 10px system-ui, sans-serif";
    var k3Tail = "\u00b1\u03c3_z \u00b7 Color=z_LOS \u00b7 Drag=orbit \u00b7 Scroll=zoom";
    var k3W = Math.min(w - 16, Math.ceil(149 + ctx.measureText(k3Tail).width + 10));
    ctx.fillStyle = tc.dark ? "rgba(11,18,32,0.84)" : "rgba(248,250,252,0.92)";
    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.roundRect ? ctx.roundRect(8, k3Y - 11, k3W, 21, 5) : ctx.rect(8, k3Y - 11, k3W, 21);
    ctx.fill(); ctx.stroke();
    ctx.save();
    ctx.beginPath(); ctx.rect(8, k3Y - 11, k3W - 4, 22); ctx.clip();
    var k3x = 16;
    ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 1.6; ctx.setLineDash([4, 2]);
    ctx.beginPath(); ctx.moveTo(k3x, k3Y); ctx.lineTo(k3x + 12, k3Y); ctx.stroke();
    ctx.setLineDash([]);
    drawDiamond(ctx, k3x + 16, k3Y, 4.2, "#fbbf24", tc.dark ? "#ffffff" : "#0f172a", 1.1);
    ctx.fillStyle = tc.text;
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("True", k3x + 23, k3Y);
    k3x += 54;
    ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 2.0;
    ctx.beginPath(); ctx.moveTo(k3x, k3Y); ctx.lineTo(k3x + 11, k3Y); ctx.stroke();
    ctx.strokeStyle = tc.dark ? "rgba(11,18,32,0.9)" : "rgba(15,23,42,0.8)"; ctx.lineWidth = 3.6;
    ctx.beginPath(); ctx.arc(k3x + 16, k3Y, 4.0, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 2.0;
    ctx.beginPath(); ctx.arc(k3x + 16, k3Y, 4.0, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = tc.dark ? "#ffffff" : "#0f172a";
    ctx.beginPath(); ctx.arc(k3x + 16, k3Y, 1.3, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = tc.text;
    ctx.fillText("Rec L_k", k3x + 24, k3Y);
    k3x += 68;
    ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(k3x + 3, k3Y - 5); ctx.lineTo(k3x + 3, k3Y + 5);
    ctx.moveTo(k3x, k3Y - 5); ctx.lineTo(k3x + 6, k3Y - 5);
    ctx.moveTo(k3x, k3Y + 5); ctx.lineTo(k3x + 6, k3Y + 5);
    ctx.stroke();
    ctx.fillStyle = tc.text;
    ctx.fillText(k3Tail, k3x + 11, k3Y);
    ctx.restore();
    ctx.restore();

    if (rightHdrEl) {
      rightHdrEl.textContent = "3D Wind Column (vx, vy, z_LOS, " + scaleLabel() + ", \u00b1" + Math.round(vMax3) + " m/s) \u00b7 Drag to Orbit";
    }
  }

  /* --- RIGHT PANEL B: 2D Altitude vs. Wind Speed (|v|, z_LOS) --- */
  function drawAltSpeed(ctx, w, h, truth, rec, tc) {
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    var pad = { l: 58, r: 26, t: 28, b: 42 };
    var pw = Math.max(100, w - pad.l - pad.r);
    var ph = Math.max(100, h - pad.t - pad.b);
    var sMax = activeVmax();
    var zMin = -3, zMax = 24;
    var toX = function (s) {
      var u = Math.max(0, Math.min(1, mapSpeed(s, sMax)));
      return pad.l + u * pw;
    };
    var toY = function (z) { return pad.t + (1 - (Math.max(zMin, Math.min(zMax, z)) - zMin) / (zMax - zMin)) * ph; };

    /* Grid */
    ctx.save();
    ctx.strokeStyle = tc.grid;
    ctx.fillStyle = tc.muted;
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, monospace";
    [0, 5, 10, 15, 20].forEach(function (zt) {
      var gy = toY(zt);
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(zt + " km", pad.l - 6, gy);
    });
    var xTicks = [0].concat(speedRings(sMax));
    for (var xi = 0; xi < xTicks.length; xi++) {
      var sv = xTicks[xi];
      var gx = toX(sv);
      ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(sv + "", gx, pad.t + ph + 5);
    }
    /* z = 0 line */
    ctx.strokeStyle = tc.axis;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(pad.l, toY(0)); ctx.lineTo(pad.l + pw, toY(0)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    ctx.fillStyle = tc.text;
    ctx.font = "600 10.5px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Wind Speed |v| [m/s] (" + scaleLabel() + " scale)", pad.l + pw / 2, h - 10);
    ctx.save();
    ctx.translate(14, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Line-of-Sight z_LOS [km]", 0, 0);
    ctx.restore();
    ctx.restore();

    rightPickPts = [];
    var targetArr = state.truthMode === "inst" ? truth.inst : truth.win;
    var targetById = {}, gtNomById = {};
    for (var ti = 0; ti < gtNom.length; ti++) {
      targetById[gtNom[ti].index] = targetArr[ti];
      gtNomById[gtNom[ti].index] = gtNom[ti];
    }

    /* True layers */
    for (var k = 0; k < gtNom.length; k++) {
      var g = gtNom[k];
      var pI = truth.inst[k], pW = truth.win[k];
      var pSel = state.truthMode === "tavg" ? pW : pI;
      var gx2 = toX(pSel.spd), gy2 = toY(g.z_los_km);
      var rad = Math.max(4.5, 17 * Math.sqrt(Math.max(0.015, g.cn2_frac || 0.05)));
      var col = altColor(g.z_los_km);
      if (state.truthMode === "both") {
        var gxW = toX(pW.spd);
        ctx.save();
        ctx.strokeStyle = col; ctx.globalAlpha = 0.45; ctx.setLineDash([2, 2]);
        ctx.beginPath(); ctx.moveTo(gxW, gy2); ctx.lineTo(gx2, gy2); ctx.stroke();
        ctx.restore();
        drawDiamond(ctx, gxW, gy2, rad * 0.85, null, col, 1.3, [3, 2]);
      }
      drawDiamond(ctx, gx2, gy2, rad, col, tc.dark ? "#ffffff" : "#0f172a", 1.45);
      if (k === jetIdx || k === 5 || k === 6 || k === blIdx) {
        ctx.fillStyle = tc.muted;
        ctx.font = "600 9.5px ui-monospace, monospace";
        ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText("GT" + g.index, gx2 + rad + 4, gy2);
      }
      rightPickPts.push({
        px: gx2, py: gy2, r: rad + 5,
        title: "GT" + g.index + " \u00b7 " + g.regime + " (True)",
        lines: ["Speed: " + pSel.spd.toFixed(1) + " m/s \u00b7 z_LOS: " + g.z_los_km.toFixed(2) + " km \u00b7 Cn\u00b2: " + (g.cn2_frac * 100).toFixed(1) + "%"]
      });
    }

    /* Recovered layers (altitude-colored rings matching 2D Radar, 3D Column, and Legend) */
    for (var li = 0; li < rec.layers.length; li++) {
      var L = rec.layers[li];
      if (L.st && !state.showStatic) continue;
      if (L.z == null) continue;
      var rx = toX(L.spd), ry = toY(L.z);
      var rrad = Math.max(4.5, 17 * Math.sqrt(Math.max(0.015, L.fk || 0.05)));
      var alpha = L.alpha != null ? L.alpha : 1.0;
      var mgt = L.gt != null ? targetById[L.gt] : null;
      var mgn = L.gt != null ? gtNomById[L.gt] : null;
      var dvCur = mgt ? Math.hypot(L.vx - mgt.vx, L.vy - mgt.vy) : L.dv;
      var recCol2 = L.st ? "#94a3b8" : altColor(Math.max(0, L.z));

      ctx.save();
      ctx.globalAlpha = alpha;
      if (state.showTethers && mgt && mgn) {
        ctx.strokeStyle = errColor(dvCur);
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(toX(mgt.spd), toY(mgn.z_los_km)); ctx.stroke();
        ctx.setLineDash([]);
      }
      if (L.ze && L.ze > 0.05) {
        var yLo = toY(L.z - L.ze), yHi = toY(L.z + L.ze);
        ctx.strokeStyle = tc.dark ? "rgba(11,18,32,0.8)" : "rgba(15,23,42,0.4)";
        ctx.lineWidth = 3.0;
        ctx.beginPath(); ctx.moveTo(rx, yLo); ctx.lineTo(rx, yHi); ctx.stroke();
        ctx.strokeStyle = recCol2;
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.moveTo(rx, yLo); ctx.lineTo(rx, yHi);
        ctx.moveTo(rx - 3, yLo); ctx.lineTo(rx + 3, yLo);
        ctx.moveTo(rx - 3, yHi); ctx.lineTo(rx + 3, yHi);
        ctx.stroke();
      }
      ctx.strokeStyle = tc.dark ? "rgba(11,18,32,0.92)" : "rgba(15,23,42,0.82)";
      ctx.lineWidth = 4.4;
      ctx.beginPath(); ctx.arc(rx, ry, rrad, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = recCol2;
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(rx, ry, rrad, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = tc.dark ? "#ffffff" : "#0f172a";
      ctx.beginPath(); ctx.arc(rx, ry, 2.0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = tc.text;
      ctx.font = "600 9.5px ui-monospace, monospace";
      ctx.textAlign = "left"; ctx.textBaseline = "bottom";
      ctx.fillText("L" + L.i, rx + rrad + 4, ry - 2);
      ctx.restore();

      rightPickPts.push({
        px: rx, py: ry, r: rrad + 6,
        title: "Recovered L" + L.i,
        lines: [
          "Speed: " + L.spd.toFixed(1) + " m/s \u00b7 z_LOS: " + L.z.toFixed(2) + (L.ze ? " \u00b1 " + L.ze.toFixed(2) : "") + " km",
          "coh=" + (L.coh != null ? L.coh.toFixed(2) : "--") + " \u00b7 frac_k=" + (L.fk != null ? (L.fk * 100).toFixed(1) + "%" : "--")
        ]
      });
    }

    /* Top-right compact symbol key pill */
    ctx.save();
    var aKey = "\u25c6 True (\u221d\u221aCn\u00b2)  \u25cb Rec L_k (\u221d\u221afrac_k)  | = \u00b1\u03c3_z  \u00b7 Color = z_LOS";
    ctx.font = "600 10px system-ui, sans-serif";
    var aKw = ctx.measureText(aKey).width;
    var aKx = Math.max(pad.l + 6, pad.l + pw - aKw - 18);
    ctx.fillStyle = tc.dark ? "rgba(11,18,32,0.84)" : "rgba(248,250,252,0.92)";
    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.roundRect ? ctx.roundRect(aKx, pad.t + 6, aKw + 12, 19, 4) : ctx.rect(aKx, pad.t + 6, aKw + 12, 19);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = tc.text;
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText(aKey, aKx + 6, pad.t + 15.5);
    ctx.restore();

    if (rightHdrEl) {
      rightHdrEl.textContent = "Wind Speed vs. Line-of-Sight Altitude (|v|, z_LOS, " + scaleLabel() + ", 0\u2013" + Math.round(sMax) + " m/s)";
    }
  }

  /* --- BOTTOM SCRUBBER TIMELINE --- */
  var scrubBox = null;

  function drawScrubber(ctx, w, h, tc) {
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    var pad = { l: 50, r: 50, t: 22, b: 26 };
    var pw = Math.max(100, w - pad.l - pad.r);
    var ph = Math.max(42, h - pad.t - pad.b);
    var tx = function (t) { return pad.l + ((t - tMin) / tSpan) * pw; };

    /* Regime background tints */
    regimes.forEach(function (rg) {
      var x0 = tx(Math.max(tMin, rg.t0));
      var x1 = tx(Math.min(tMax, rg.t1));
      var rb = REG_BADGE[rg.id];
      ctx.fillStyle = rb ? rb.tint : "rgba(148,163,184,0.07)";
      ctx.fillRect(x0, pad.t, Math.max(0, x1 - x0), ph);
      if (rg.t0 > tMin + 0.05) {
        ctx.save();
        ctx.strokeStyle = tc.axis;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(x0, pad.t); ctx.lineTo(x0, pad.t + ph); ctx.stroke();
        ctx.restore();
      }
      ctx.fillStyle = tc.muted;
      ctx.font = "700 9.5px system-ui, sans-serif";
      ctx.textAlign = "left"; ctx.textBaseline = "top";
      ctx.fillText(rg.id + " (" + rg.spd.toFixed(2) + "x, " + (rg.rot >= 0 ? "+" : "") + rg.rot.toFixed(0) + "\u00b0)", x0 + 5, pad.t + 3);
    });

    /* Amber vertical gust bands */
    var inG = false, g0 = tMin;
    for (var gi = 0; gi < gtT.length; gi++) {
      var flg = (gtBurst[gi] || 0) > 0.15;
      if (flg && !inG) { inG = true; g0 = gtT[gi]; }
      else if ((!flg || gi === gtT.length - 1) && inG) {
        inG = false;
        var gx0 = tx(g0), gx1 = tx(gtT[gi]);
        ctx.fillStyle = "rgba(251,146,60,0.16)";
        ctx.fillRect(gx0, pad.t, Math.max(1, gx1 - gx0), ph);
      }
    }

    /* Grid & axis labels */
    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 0.9;
    for (var yi = 0; yi <= 2; yi++) {
      var gy = pad.t + (ph * yi) / 2;
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
    }
    ctx.fillStyle = tc.muted;
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (var xi = 0; xi <= 6; xi++) {
      var tv = tMin + (tSpan * xi) / 6;
      ctx.fillText(tv.toFixed(0) + "s", tx(tv), pad.t + ph + 6);
    }

    var errMax = 8;
    for (var ei = 0; ei < updates.length; ei++) {
      if (updates[ei].bdv != null && updates[ei].bdv > errMax * 0.9) errMax = Math.ceil(updates[ei].bdv + 1);
    }

    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillStyle = "#d97706";
    ctx.fillText(radarVmax + " m/s", pad.l - 5, pad.t);
    ctx.fillText("0", pad.l - 5, pad.t + ph);
    ctx.textAlign = "left";
    ctx.fillStyle = "#ef4444";
    ctx.fillText("|\u0394v| " + errMax, pad.l + pw + 5, pad.t);
    ctx.fillText("0", pad.l + pw + 5, pad.t + ph);

    ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.font = "600 10.5px system-ui, sans-serif";
    ctx.fillStyle = tc.text;
    ctx.fillText("Timeline Scrubber: True Jet (amber) · True BL (cyan) · Rec Bulk |v\u0304| (blue) · Bulk |\u0394v| (red) · Ticks = live updates", pad.l, 4);

    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();

    function plotXY(xs, ys, yMax, col, lw, dash) {
      ctx.strokeStyle = col;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      var st = false;
      for (var i = 0; i < xs.length; i++) {
        var v = ys[i];
        if (v == null || !isFinite(v)) { st = false; continue; }
        var px = tx(xs[i]);
        var py = pad.t + (1 - Math.max(0, Math.min(1, v / yMax))) * ph;
        if (!st) { ctx.moveTo(px, py); st = true; } else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    var jetSpds = gtT.map(function (_, i) { return Math.hypot(gtInst.vx[i][jetIdx], gtInst.vy[i][jetIdx]); });
    var blSpds = gtT.map(function (_, i) { return Math.hypot(gtInst.vx[i][blIdx], gtInst.vy[i][blIdx]); });
    plotXY(gtT, jetSpds, radarVmax, "#d97706", 1.5, [4, 3]);
    plotXY(gtT, blSpds, radarVmax, "#0891b2", 1.4, [4, 3]);

    var uT = updates.map(function (u) { return u.t; });
    var uSpd = updates.map(function (u) { return u.bspd; });
    var uErr = updates.map(function (u) { return state.truthMode === "inst" ? u.bdv_i : u.bdv; });
    plotXY(uT, uSpd, radarVmax, "#2563eb", 1.8, []);
    plotXY(uT, uErr, errMax, "#ef4444", 1.6, []);

    /* Discrete update tick marks along bottom edge */
    ctx.strokeStyle = tc.dark ? "rgba(148,163,184,0.65)" : "rgba(71,85,105,0.55)";
    ctx.lineWidth = 1.2;
    for (var ui = 0; ui < updates.length; ui++) {
      var ux = tx(updates[ui].t);
      ctx.beginPath(); ctx.moveTo(ux, pad.t + ph - 5); ctx.lineTo(ux, pad.t + ph); ctx.stroke();
    }

    /* Live playhead */
    var pxNow = tx(state.t);
    ctx.fillStyle = tc.dark ? "rgba(245,158,11,0.12)" : "rgba(245,158,11,0.10)";
    ctx.fillRect(pad.l, pad.t, Math.max(0, pxNow - pad.l), ph);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(pxNow, pad.t); ctx.lineTo(pxNow, pad.t + ph); ctx.stroke();
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.moveTo(pxNow - 5, pad.t); ctx.lineTo(pxNow + 5, pad.t); ctx.lineTo(pxNow, pad.t + 7);
    ctx.closePath(); ctx.fill();

    if (state.hoverScrubX !== null && state.hoverScrubX >= pad.l && state.hoverScrubX <= pad.l + pw) {
      ctx.strokeStyle = tc.muted;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(state.hoverScrubX, pad.t); ctx.lineTo(state.hoverScrubX, pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();

    scrubBox = { pad: pad, pw: pw, ph: ph };
  }

  /* --- Live HUD & Per-Update Layer Match Table --- */
  function updateHud(truth, rec) {
    if (!hudEl) return;
    var mov = rec.layers.filter(function (L) { return !L.st; });
    var matched = mov.filter(function (L) { return L.gt != null; });
    var bdvShow = state.truthMode === "inst" ? rec.bdv_i : rec.bdv;
    var isStale = rec.idx >= 0 && rec.age > Math.max(2.3 * tupdateS, 1.2);
    var rb = REG_BADGE[truth.regime.id];
    var rCol = rb ? (isDark() ? rb.darkFg : rb.fg) : "var(--accent)";

    var parts = [
      '<span class="vs-hud-item"><span>t_phys</span><strong>' + state.t.toFixed(2) + " / " + tMax.toFixed(0) + " s</strong></span>",
      '<span class="vs-hud-item"><span>Regime</span><strong style="color:' + rCol + '">' + truth.regime.id + " (" + truth.regime.spd.toFixed(2) + "&times;, " + (truth.regime.rot >= 0 ? "+" : "") + truth.regime.rot.toFixed(0) + "&deg;)</strong></span>",
      '<span class="vs-hud-item"><span>Gust</span><strong style="color:' + (truth.burst > 0.15 ? "#ea580c" : "var(--muted)") + '">' + (truth.burst > 0.15 ? Math.round(truth.burst * 100) + "%" : "Calm") + "</strong></span>"
    ];
    if (isBulkOnly) {
      parts.push('<span class="vs-hud-item"><span>Mode</span><strong>Bulk-only (eof_regime_trace)</strong></span>');
    } else {
      parts.push('<span class="vs-hud-item"><span>Layers</span><strong>' + mov.length + " mov / " + matched.length + " matched</strong></span>");
    }
    if (bdvShow != null) {
      parts.push('<span class="vs-hud-item"><span>Bulk |&Delta;v|</span><strong style="color:' + errColor(bdvShow) + '">' + bdvShow.toFixed(2) + " m/s</strong></span>");
    }
    if (rec.idx >= 0) {
      var updStr = "#" + (rec.idx + 1) + "/" + updates.length + " (t=" + rec.u.t.toFixed(2) + "s)";
      parts.push('<span class="vs-hud-item"><span>Update</span><strong' + (isStale ? ' style="color:#d97706"' : "") + ">" + updStr + (isStale ? (" &middot; gap +" + rec.age.toFixed(1) + "s") : "") + "</strong></span>");
    } else {
      parts.push('<span class="vs-hud-item"><span>Update</span><strong class="muted">Warming up (first @ ' + (updates.length ? updates[0].t.toFixed(2) : "--") + "s)</strong></span>");
    }
    hudEl.innerHTML = parts.join("");
  }

  function updateMatchTable(truth, rec) {
    if (!tableWrapEl) return;
    var key = rec.idx + ":" + state.showStatic + ":" + state.truthMode;
    if (state.lastRenderedUid === key) return;
    state.lastRenderedUid = key;

    if (isBulkOnly) {
      var tb = state.truthMode === "inst" ? truth.instBulk : truth.winBulk;
      tableWrapEl.innerHTML =
        '<div class="wl-anim-bulk-note muted">This simulation logged live bulk wind descriptors (<code>eof_regime_trace</code>) without per-layer <code>wl1_history.csv</code>. ' +
        "Showing all 7 ground-truth layers vs. recovered bulk mean <code>v\u0304</code> (" +
        (rec.bvx != null ? ("<code>(" + rec.bvx.toFixed(1) + ", " + rec.bvy.toFixed(1) + ")</code> vs. true <code>(" + tb.vx.toFixed(1) + ", " + tb.vy.toFixed(1) + ") m/s</code>") : "awaiting first update") +
        ").</div>";
      return;
    }

    var rows = (rec.u ? rec.u.layers : []).filter(function (L) { return state.showStatic || !L.st; });
    if (!rows.length) {
      tableWrapEl.innerHTML = '<div class="wl-anim-bulk-note muted">Waiting for first science-window <code>mlt-windlayers</code> update (' +
        (updates.length ? ("t = " + updates[0].t.toFixed(2) + " s") : "none") + ").</div>";
      return;
    }
    var targetArr = state.truthMode === "inst" ? truth.inst : truth.win;
    var targetById = {}, gtNomById = {};
    for (var ti = 0; ti < gtNom.length; ti++) {
      targetById[gtNom[ti].index] = targetArr[ti];
      gtNomById[gtNom[ti].index] = gtNom[ti];
    }

    var trs = rows.map(function (L) {
      var mgt = L.gt != null ? targetById[L.gt] : null;
      var mgn = L.gt != null ? gtNomById[L.gt] : null;
      var dv = mgt ? Math.hypot(L.vx - mgt.vx, L.vy - mgt.vy) : L.dv;
      var dotC = L.st ? "#94a3b8" : altColor(L.z != null ? Math.max(0, L.z) : 0);
      var gtCell = (mgt && mgn)
        ? ("<strong>GT" + mgn.index + "</strong> <span class=\"muted\">(" + mgn.regime + ": " + mgt.spd.toFixed(1) + " m/s @ " + mgt.dir.toFixed(0) + "&deg;, " + mgn.z_los_km.toFixed(1) + " km)</span>")
        : (L.st ? '<span class="muted">Static / LWE</span>' : '<span class="muted">&mdash;</span>');
      var errCell = dv != null
        ? ('<strong style="color:' + errColor(dv) + '">' + dv.toFixed(2) + " m/s</strong>" +
            (L.dz != null ? (' <span class="muted">(' + (L.dz >= 0 ? "+" : "") + L.dz.toFixed(1) + " km)</span>") : ""))
        : "&mdash;";
      return "<tr>" +
        '<td><span class="wl-dot" style="background:' + dotC + '"></span><strong>L' + L.i + "</strong>" + (L.st ? ' <span class="muted">(static)</span>' : "") + "</td>" +
        '<td style="text-align:right;"><code>' + L.spd.toFixed(1) + " m/s</code> @ <code>" + L.dir.toFixed(0) + "&deg;</code></td>" +
        '<td style="text-align:right;"><code>' + (L.z != null ? (L.z.toFixed(1) + (L.ze ? " &plusmn;" + L.ze.toFixed(1) : "") + " km") : "&mdash;") + "</code></td>" +
        '<td style="text-align:right;"><code>' + (L.fk != null ? (L.fk * 100).toFixed(1) + "%" : "&mdash;") + "</code>" +
          (L.coh != null ? (' <span class="muted">(coh ' + L.coh.toFixed(2) + ")</span>") : "") + "</td>" +
        "<td>" + gtCell + "</td>" +
        '<td style="text-align:right;">' + errCell + "</td>" +
        "</tr>";
    }).join("");

    tableWrapEl.innerHTML =
      '<div class="table-wrap wl-anim-tbl-wrap"><table><thead><tr>' +
      "<th>Layer</th><th style=\"text-align:right;\">Rec Speed &amp; Dir</th>" +
      "<th style=\"text-align:right;\">Rec z<sub>LOS</sub></th><th style=\"text-align:right;\">frac<sub>k</sub> (coh)</th>" +
      "<th>Matched True Layer</th><th style=\"text-align:right;\">|&Delta;v| (&Delta;z)</th>" +
      "</tr></thead><tbody>" + trs + "</tbody></table></div>";
  }

  /* --- Master Render --- */
  function renderFrame() {
    var tc = themeColors();
    var truth = evalTruthAt(state.t);
    var rec = evalRecoveryAt(state.t);

    if (state.layout !== "right") {
      var sL = sizeCanvas(radarCvs, computeStageHeight(radarCvs));
      drawRadar(sL.ctx, sL.w, sL.h, truth, rec, tc);
    }

    if (state.layout !== "radar") {
      var sR = sizeCanvas(rightCvs, computeStageHeight(rightCvs));
      if (state.rightMode === "wind3d") {
        drawWind3D(sR.ctx, sR.w, sR.h, truth, rec, tc);
      } else {
        drawAltSpeed(sR.ctx, sR.w, sR.h, truth, rec, tc);
      }
    }

    var sS = sizeCanvas(scrubCvs, 138);
    drawScrubber(sS.ctx, sS.w, sS.h, tc);

    updateHud(truth, rec);
    updateMatchTable(truth, rec);
  }

  /* --- Animation Loop --- */
  var rafId = 0;
  var lastTs = 0;

  function syncPlayUi() {
    if (playBtn) playBtn.textContent = state.playing ? "Pause" : "Play";
  }

  function tick(now) {
    if (!state.playing || document.hidden) {
      rafId = 0;
      lastTs = 0;
      return;
    }
    if (!lastTs) lastTs = now;
    var dt = Math.min(0.1, (now - lastTs) / 1000);
    lastTs = now;
    state.t += dt * state.speed;
    if (state.t > tMax) {
      if (state.loop) {
        state.t = tMin + ((state.t - tMin) % tSpan);
      } else {
        state.t = tMax;
        state.playing = false;
        syncPlayUi();
      }
    }
    renderFrame();
    if (state.playing) rafId = window.requestAnimationFrame(tick);
    else rafId = 0;
  }

  function startLoop() {
    if (!rafId && state.playing && !document.hidden) {
      lastTs = 0;
      rafId = window.requestAnimationFrame(tick);
    }
  }

  /* --- Interactive Pointer Events (Hover Tooltips, 3D Orbit, Scrubber Seek) --- */
  function attachHoverTip(cvs, tipEl, getPts) {
    if (!cvs || !tipEl) return;
    cvs.addEventListener("mousemove", function (ev) {
      if (orbitDragging) { tipEl.style.display = "none"; return; }
      var rect = cvs.getBoundingClientRect();
      var mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      var pts = getPts();
      var best = null, bestD = 1e9;
      for (var i = 0; i < pts.length; i++) {
        var d = Math.hypot(mx - pts[i].px, my - pts[i].py);
        if (d <= Math.max(12, pts[i].r || 12) && d < bestD) { bestD = d; best = pts[i]; }
      }
      if (!best) { tipEl.style.display = "none"; return; }
      tipEl.innerHTML = "<strong>" + best.title + "</strong><br>" + best.lines.join("<br>");
      tipEl.style.display = "block";
      tipEl.style.left = (mx > rect.width * 0.58 ? Math.max(8, mx - 230) : mx + 14) + "px";
      tipEl.style.top = Math.max(8, Math.min(rect.height - 80, my - 12)) + "px";
    });
    cvs.addEventListener("mouseleave", function () { tipEl.style.display = "none"; });
  }

  var orbitDragging = false;
  var orbitLast = { x: 0, y: 0 };

  rightCvs.addEventListener("mousedown", function (ev) {
    if (state.rightMode !== "wind3d" || ev.button !== 0) return;
    orbitDragging = true;
    orbitLast = { x: ev.clientX, y: ev.clientY };
    rightCvs.style.cursor = "grabbing";
  });
  window.addEventListener("mousemove", function (ev) {
    if (orbitDragging) {
      var dx = ev.clientX - orbitLast.x;
      var dy = ev.clientY - orbitLast.y;
      orbitLast = { x: ev.clientX, y: ev.clientY };
      state.cam3d.yaw += dx * 0.011;
      state.cam3d.pitch = Math.max(-0.35, Math.min(1.25, state.cam3d.pitch + dy * 0.009));
      renderFrame();
    }
    if (state.scrubbing) seekFromScrub(ev.clientX);
  });
  window.addEventListener("mouseup", function () {
    if (orbitDragging) { orbitDragging = false; rightCvs.style.cursor = state.rightMode === "wind3d" ? "grab" : "default"; }
    state.scrubbing = false;
  });
  rightCvs.addEventListener("wheel", function (ev) {
    if (state.rightMode !== "wind3d") return;
    ev.preventDefault();
    var factor = ev.deltaY > 0 ? 0.92 : 1.09;
    state.cam3d.zoom = Math.max(0.55, Math.min(2.2, state.cam3d.zoom * factor));
    renderFrame();
  }, { passive: false });
  rightCvs.addEventListener("dblclick", function () {
    if (state.rightMode !== "wind3d") return;
    state.cam3d = { yaw: -0.62, pitch: 0.36, zoom: 1.0 };
    renderFrame();
  });

  /* Scroll-wheel range zoom + double-click reset directly on 2D Radar */
  function syncRangeBtns() {
    rangeBtns.forEach(function (x) {
      var rv = parseFloat(x.getAttribute("data-wl-range") || "0") || 0;
      x.classList.toggle("active", rv === state.rangeVmax);
    });
  }
  radarCvs.addEventListener("wheel", function (ev) {
    ev.preventDefault();
    var cur = activeVmax();
    var next = ev.deltaY > 0 ? Math.min(radarVmax, cur + 3) : Math.max(10, cur - 3);
    state.rangeVmax = (next >= radarVmax - 0.5) ? 0 : Math.round(next);
    syncRangeBtns();
    renderFrame();
  }, { passive: false });
  radarCvs.addEventListener("dblclick", function () {
    state.rangeVmax = 0;
    syncRangeBtns();
    renderFrame();
  });

  attachHoverTip(radarCvs, radarTip, function () { return radarPickPts; });
  attachHoverTip(rightCvs, rightTip, function () { return rightPickPts; });

  function seekFromScrub(clientX) {
    if (!scrubBox) return;
    var rect = scrubCvs.getBoundingClientRect();
    var mx = clientX - rect.left;
    var fr = Math.max(0, Math.min(1, (mx - scrubBox.pad.l) / scrubBox.pw));
    state.t = tMin + fr * tSpan;
    renderFrame();
  }

  scrubCvs.addEventListener("mousedown", function (ev) {
    if (ev.button !== 0) return;
    state.scrubbing = true;
    seekFromScrub(ev.clientX);
  });
  scrubCvs.addEventListener("mousemove", function (ev) {
    if (!scrubBox) return;
    var rect = scrubCvs.getBoundingClientRect();
    var mx = ev.clientX - rect.left;
    state.hoverScrubX = mx;
    if (!state.playing) renderFrame();
    if (!scrubTip) return;
    if (mx < scrubBox.pad.l || mx > scrubBox.pad.l + scrubBox.pw) { scrubTip.style.display = "none"; return; }
    var fr = (mx - scrubBox.pad.l) / scrubBox.pw;
    var tH = tMin + fr * tSpan;
    var trH = evalTruthAt(tH);
    var rcH = evalRecoveryAt(tH);
    var jSpd = trH.inst[jetIdx] ? trH.inst[jetIdx].spd : 0;
    var bSpd = trH.inst[blIdx] ? trH.inst[blIdx].spd : 0;
    scrubTip.innerHTML =
      "<strong>Seek t = " + tH.toFixed(2) + " s (" + trH.regime.id + ")</strong><br>" +
      "True Jet: " + jSpd.toFixed(1) + " m/s · True BL: " + bSpd.toFixed(1) + " m/s<br>" +
      "Rec Bulk |v\u0304|: " + (rcH.bspd != null ? rcH.bspd.toFixed(1) + " m/s" : "--") +
      " · |\u0394v|: " + (rcH.bdv != null ? rcH.bdv.toFixed(2) + " m/s" : "--");
    scrubTip.style.display = "block";
    scrubTip.style.left = (mx > rect.width * 0.65 ? Math.max(8, mx - 210) : mx + 12) + "px";
    scrubTip.style.top = "8px";
  });
  scrubCvs.addEventListener("mouseleave", function () {
    state.hoverScrubX = null;
    if (scrubTip) scrubTip.style.display = "none";
    if (!state.playing) renderFrame();
  });

  /* --- Toolbar & Keyboard Bindings --- */
  function stepUpdate(delta) {
    if (!updates.length) return;
    state.playing = false;
    syncPlayUi();
    var cur = findUpdateIndex(state.t);
    var next = cur < 0 ? (delta > 0 ? 0 : 0) : Math.max(0, Math.min(updates.length - 1, cur + delta));
    state.t = updates[next].t;
    renderFrame();
  }

  if (playBtn) {
    playBtn.addEventListener("click", function () {
      state.playing = !state.playing;
      syncPlayUi();
      if (state.playing) {
        if (state.t >= tMax - 0.02) state.t = tMin;
        startLoop();
      }
    });
  }
  if (prevBtn) prevBtn.addEventListener("click", function () { stepUpdate(-1); });
  if (nextBtn) nextBtn.addEventListener("click", function () { stepUpdate(1); });
  if (reset3dBtn) {
    reset3dBtn.addEventListener("click", function () {
      state.cam3d = { yaw: -0.62, pitch: 0.36, zoom: 1.0 };
      renderFrame();
    });
  }

  speedBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      state.speed = parseFloat(b.getAttribute("data-wl-speed") || "1") || 1;
      speedBtns.forEach(function (x) { x.classList.toggle("active", x === b); });
    });
  });

  function applyLayout(nextLayout) {
    state.layout = nextLayout || "split";
    layoutBtns.forEach(function (x) { x.classList.toggle("active", x.getAttribute("data-wl-layout") === state.layout); });
    if (stageGridEl) {
      stageGridEl.classList.remove("wl-layout-split", "wl-layout-radar", "wl-layout-right", "wl-layout-stacked");
      stageGridEl.classList.add("wl-layout-" + state.layout);
    }
    renderFrame();
  }
  layoutBtns.forEach(function (b) {
    b.addEventListener("click", function () { applyLayout(b.getAttribute("data-wl-layout") || "split"); });
  });

  scaleBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      state.scaleMode = b.getAttribute("data-wl-scale") || "sqrt";
      scaleBtns.forEach(function (x) { x.classList.toggle("active", x === b); });
      vmapImgCacheKey = "";
      renderFrame();
    });
  });

  rangeBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      state.rangeVmax = parseFloat(b.getAttribute("data-wl-range") || "0") || 0;
      syncRangeBtns();
      renderFrame();
    });
  });

  function setExpanded(on) {
    state.expanded = !!on;
    panel.classList.toggle("wl-expanded", state.expanded);
    if (document.body) document.body.style.overflow = state.expanded ? "hidden" : "";
    if (expandBtn) expandBtn.textContent = state.expanded ? "Exit Full" : "Expand";
    renderFrame();
  }
  if (expandBtn) {
    expandBtn.addEventListener("click", function () { setExpanded(!state.expanded); });
  }

  truthBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      state.truthMode = b.getAttribute("data-wl-truth") || "both";
      truthBtns.forEach(function (x) { x.classList.toggle("active", x === b); });
      state.lastRenderedUid = -999;
      renderFrame();
    });
  });

  updModeBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      state.updateMode = b.getAttribute("data-wl-updmode") || "hold";
      updModeBtns.forEach(function (x) { x.classList.toggle("active", x === b); });
      renderFrame();
    });
  });

  rightBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      state.rightMode = b.getAttribute("data-wl-right") || "wind3d";
      rightBtns.forEach(function (x) { x.classList.toggle("active", x === b); });
      rightCvs.style.cursor = state.rightMode === "wind3d" ? "grab" : "default";
      if (reset3dBtn) reset3dBtn.style.display = state.rightMode === "wind3d" ? "" : "none";
      renderFrame();
    });
  });

  vmapBtns.forEach(function (b) {
    var mk = b.getAttribute("data-wl-vmap") || "off";
    if (mk !== "off" && !hasVmapKey(mk)) {
      b.disabled = true;
      b.title = "vmap" + mk + " data not available for this run";
    }
    b.classList.toggle("active", mk === state.vmapMode);
    b.addEventListener("click", function () {
      if (b.disabled) return;
      state.vmapMode = mk;
      vmapBtns.forEach(function (x) { x.classList.toggle("active", x === b); });
      vmapImgCacheKey = "";
      renderFrame();
    });
  });

  if (trailsCb) trailsCb.addEventListener("change", function () { state.showTrails = !!trailsCb.checked; renderFrame(); });
  if (tethersCb) tethersCb.addEventListener("change", function () { state.showTethers = !!tethersCb.checked; renderFrame(); });
  if (staticCb) staticCb.addEventListener("change", function () { state.showStatic = !!staticCb.checked; state.lastRenderedUid = -999; renderFrame(); });
  if (loopCb) loopCb.addEventListener("change", function () { state.loop = !!loopCb.checked; });

  /* Build jump-to event buttons */
  if (jumpBarEl) {
    if (!events.length) {
      jumpBarEl.innerHTML = '<span class="muted">Click or drag timeline below to scrub exact science time</span>';
    } else {
      jumpBarEl.innerHTML = '<span class="filter-inline-label">Jump to:</span>' +
        events.map(function (ev, idx) {
          return '<button type="button" class="btn-sm" data-wl-jump="' + idx + '">' + ev.label + " (@ " + Number(ev.t).toFixed(1) + "s)</button>";
        }).join("");
      jumpBarEl.querySelectorAll("[data-wl-jump]").forEach(function (b) {
        b.addEventListener("click", function () {
          var ev = events[parseInt(b.getAttribute("data-wl-jump") || "0", 10)];
          if (!ev) return;
          state.t = Math.max(tMin, Math.min(tMax, ev.t));
          renderFrame();
        });
      });
    }
  }

  panel.addEventListener("keydown", function (ev) {
    if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT")) return;
    if (ev.key === "Escape" && state.expanded) {
      ev.preventDefault(); setExpanded(false);
    } else if (ev.key === " ") {
      ev.preventDefault();
      if (playBtn) playBtn.click();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault(); stepUpdate(-1);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault(); stepUpdate(1);
    }
  });
  window.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape" && state.expanded) setExpanded(false);
  });

  /* --- Composite Export (Snapshot PNG + Client-Side WebM Recorder) --- */
  function renderComposite(outCvs) {
    var W = 1600, H = 852;
    outCvs.width = W;
    outCvs.height = H;
    var ctx = outCvs.getContext("2d");
    var tc = themeColors();
    var truth = evalTruthAt(state.t);
    var rec = evalRecoveryAt(state.t);
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, W, H);

    /* Top header banner */
    ctx.fillStyle = tc.text;
    ctx.font = "700 18px system-ui, sans-serif";
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    var hdr = "Wind Layers Recovery vs. Truth  |  t = " + state.t.toFixed(2) + " / " + tMax.toFixed(0) +
      " s  |  " + truth.regime.id + " (" + truth.regime.spd.toFixed(2) + "x, " + (truth.regime.rot >= 0 ? "+" : "") + truth.regime.rot.toFixed(0) + "\u00b0)" +
      "  |  Scale: " + scaleLabel() + " (\u00b1" + Math.round(activeVmax()) + " m/s)" +
      (rec.bdv != null ? ("  |  Bulk |\u0394v| = " + rec.bdv.toFixed(2) + " m/s") : "");
    ctx.fillText(hdr, 20, 24);

    ctx.save();
    ctx.translate(16, 46);
    drawRadar(ctx, 774, 606, truth, rec, tc);
    ctx.restore();

    ctx.save();
    ctx.translate(810, 46);
    if (state.rightMode === "wind3d") drawWind3D(ctx, 774, 606, truth, rec, tc);
    else drawAltSpeed(ctx, 774, 606, truth, rec, tc);
    ctx.restore();

    /* Self-contained symbol & altitude color legend strip for exported PNG/WebM */
    ctx.save();
    ctx.fillStyle = tc.bgAlt;
    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    ctx.fillRect(16, 660, 1568, 28);
    ctx.strokeRect(16, 660, 1568, 28);
    ctx.font = "600 11.5px system-ui, sans-serif";
    ctx.fillStyle = tc.text;
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText(
      "Legend:  \u25c6 True Inst (\u221d\u221aCn\u00b2)   \u25c7 True t_avg   \u25cb Recovered L_k (\u221d\u221afrac_k)   + Nominal R0   | = \u00b1\u03c3_z     |     Color = Altitude z_LOS (0m BL cyan \u2192 9km Jet gold \u2192 22km FA rose)     |     Tether |\u0394v|: green \u22641.2, amber 1.2\u20133.0, red >3.0 m/s",
      28, 674
    );
    ctx.restore();

    ctx.save();
    ctx.translate(16, 696);
    drawScrubber(ctx, 1568, 140, tc);
    ctx.restore();
  }

  if (pngBtn) {
    pngBtn.addEventListener("click", function () {
      var tmp = document.createElement("canvas");
      renderComposite(tmp);
      renderFrame();
      var a = document.createElement("a");
      a.download = "windlayers_recovery_t" + state.t.toFixed(1) + "s.png";
      a.href = tmp.toDataURL("image/png");
      a.click();
    });
  }

  if (webmBtn) {
    if (typeof window.MediaRecorder === "undefined" || !HTMLCanvasElement.prototype.captureStream) {
      webmBtn.style.display = "none";
    } else {
      var activeRec = null;
      webmBtn.addEventListener("click", function () {
        if (state.recording && activeRec) {
          activeRec.stop();
          return;
        }
        var recCvs = document.createElement("canvas");
        renderComposite(recCvs);
        var stream = recCvs.captureStream(30);
        var mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
          ? "video/webm;codecs=vp9"
          : (MediaRecorder.isTypeSupported("video/webm") ? "video/webm" : "");
        var chunks = [];
        try {
          activeRec = mime ? new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 4500000 }) : new MediaRecorder(stream);
        } catch (e) {
          return;
        }
        var wasPlaying = state.playing;
        state.playing = false;
        syncPlayUi();
        state.recording = true;
        state.t = tMin;
        webmBtn.textContent = "Stop Rec (0%)";

        activeRec.ondataavailable = function (ev) { if (ev.data && ev.data.size > 0) chunks.push(ev.data); };
        activeRec.onstop = function () {
          state.recording = false;
          webmBtn.textContent = "Export WebM";
          var blob = new Blob(chunks, { type: mime || "video/webm" });
          var url = URL.createObjectURL(blob);
          var a = document.createElement("a");
          a.href = url;
          a.download = "windlayers_recovery.webm";
          a.click();
          setTimeout(function () { URL.revokeObjectURL(url); }, 2500);
          state.playing = wasPlaying;
          syncPlayUi();
          renderFrame();
          startLoop();
        };
        activeRec.start();

        var dtFrame = (1 / 30) * Math.max(0.25, state.speed);
        function stepRec() {
          if (!state.recording) return;
          renderComposite(recCvs);
          renderFrame();
          var pct = Math.min(100, Math.round(((state.t - tMin) / tSpan) * 100));
          webmBtn.textContent = "Stop Rec (" + pct + "%)";
          if (state.t >= tMax) {
            if (activeRec && activeRec.state !== "inactive") activeRec.stop();
            return;
          }
          state.t = Math.min(tMax, state.t + dtFrame);
          setTimeout(stepRec, 33);
        }
        stepRec();
      });
    }
  }

  document.addEventListener("visibilitychange", function () {
    if (!document.hidden && state.playing) startLoop();
  });
  window.addEventListener("resize", renderFrame);
  window.addEventListener("cacao:themechange", renderFrame);

  rightCvs.style.cursor = "grab";
  syncPlayUi();
  renderFrame();
  startLoop();
})();
