/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
 * SPDX-License-Identifier: LGPL-3.0-or-later
 *
 * Unified Dynamic Scientific Chart Engine for cacao-work AO Knowledge Repository.
 * Zero-dependency HiDPI Canvas engine supporting:
 *   - Chart types: line, scatter (incl. 2D trajectories & wind vectors), bar, heatmap (+ 1D slices),
 *     synchronized multi-panel grids (linked crosshair & X zoom + 1-click focus), and CSV Pivot Explorer.
 *   - Interactions: X-brush zoom, Shift+drag 2D box zoom, Ctrl/Alt+wheel zoom, Pan mode, Undo Zoom stack,
 *     Pin Reference Crosshair (live Delta vs Pin), 2-Point Scientific Delta Caliper (dx, dy, %, ratio,
 *     linear slope, power-law exponent alpha), Log X/Y, Transforms (Raw / -Mean / Running Mean /
 *     Cumul RMS / Norm), Moving-Average Smooth, Client-side Hann-windowed FFT PSD, Click/Solo/Spotlight
 *     Legend, Live Visible-Window Stats Ribbon, Fullscreen Interactive Modal, Snapshot PNG & CSV Export,
 *     and 1-click Dynamic <-> Static PNG toggle + Direct Download Static PNG.
 */
(function () {
  "use strict";

  var PALETTE_LIGHT = [
    "#1d4ed8", "#d97706", "#059669", "#dc2626", "#7c3aed",
    "#0891b2", "#be185d", "#4f46e5", "#65a30d", "#ea580c",
    "#0f766e", "#9333ea"
  ];
  var PALETTE_DARK = [
    "#60a5fa", "#fbbf24", "#34d399", "#f87171", "#a78bfa",
    "#22d3ee", "#f472b6", "#818cf8", "#a3e635", "#fb923c",
    "#2dd4bf", "#c084fc"
  ];

  function isDark() {
    var attr = document.documentElement.getAttribute("data-theme");
    if (attr === "dark") return true;
    if (attr === "light") return false;
    return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  }

  function themeColors() {
    var dark = isDark();
    return {
      dark: dark,
      bg: dark ? "#0f172a" : "#ffffff",
      plotBg: dark ? "#0b1220" : "#fafcff",
      grid: dark ? "rgba(148,163,184,0.16)" : "rgba(15,23,42,0.10)",
      axis: dark ? "#475569" : "#94a3b8",
      text: dark ? "#e2e8f0" : "#0f172a",
      muted: dark ? "#94a3b8" : "#475569",
      accent: dark ? "#60a5fa" : "#1d4ed8",
      cross: dark ? "rgba(148,163,184,0.65)" : "rgba(30,41,59,0.50)",
      pin: dark ? "#fbbf24" : "#d97706",
      caliper: dark ? "#34d399" : "#059669",
      brushFill: dark ? "rgba(96,165,250,0.18)" : "rgba(29,78,216,0.13)",
      brushStroke: dark ? "#60a5fa" : "#1d4ed8",
      palette: dark ? PALETTE_DARK : PALETTE_LIGHT
    };
  }

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, sig) {
    if (v == null || !isFinite(v)) return "—";
    var av = Math.abs(v);
    if (av === 0) return "0";
    if (av >= 1e5 || (av > 0 && av < 1e-3)) return v.toExponential(sig ? Math.max(1, sig - 1) : 2);
    if (av >= 1000) return v.toFixed(1);
    if (av >= 100) return v.toFixed(2);
    if (av >= 1) return v.toFixed(sig ? Math.max(2, sig - 1) : 3).replace(/\.?0+$/, "");
    return v.toPrecision(sig || 3).replace(/(\.\d*?[1-9])0+$/, "$1").replace(/\.0+$/, "");
  }

  function fmtTick(v, isLog) {
    if (!isFinite(v)) return "";
    if (isLog) {
      var lg = Math.log10(v);
      var r = Math.round(lg);
      if (Math.abs(lg - r) < 1e-6) {
        if (r >= -2 && r <= 3) return String(Math.pow(10, r));
        return "1e" + r;
      }
    }
    var av = Math.abs(v);
    if (av === 0) return "0";
    if (av >= 1e5 || av < 1e-3) return v.toExponential(1);
    if (av >= 100) return Math.round(v).toString();
    if (av >= 10) return Number(v.toFixed(1)).toString();
    if (av >= 1) return Number(v.toFixed(2)).toString();
    return Number(v.toPrecision(2)).toString();
  }

  function niceTicks(vmin, vmax, count, isLog) {
    if (!isFinite(vmin) || !isFinite(vmax) || vmax <= vmin) return [vmin];
    if (isLog) {
      var lo = Math.floor(Math.log10(Math.max(vmin, 1e-30)));
      var hi = Math.ceil(Math.log10(Math.max(vmax, 1e-29)));
      var out = [];
      var span = hi - lo;
      var subs = span <= 2 ? [1, 2, 5] : (span <= 4 ? [1, 3] : [1]);
      for (var e = lo; e <= hi; e++) {
        var base = Math.pow(10, e);
        for (var j = 0; j < subs.length; j++) {
          var val = subs[j] * base;
          if (val >= vmin * 0.999 && val <= vmax * 1.001) out.push(val);
        }
      }
      if (out.length < 2) {
        out = [vmin, Math.sqrt(vmin * vmax), vmax];
      }
      return out;
    }
    var range = vmax - vmin;
    var rawStep = range / Math.max(2, count);
    var mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    var norm = rawStep / mag;
    var step = (norm <= 1.5 ? 1 : (norm <= 3 ? 2 : (norm <= 7 ? 5 : 10))) * mag;
    var start = Math.ceil(vmin / step) * step;
    var ticks = [];
    for (var x = start; x <= vmax + step * 1e-6; x += step) {
      if (Math.abs(x) < step * 1e-9) x = 0;
      ticks.push(x);
      if (ticks.length > 20) break;
    }
    return ticks.length ? ticks : [vmin, vmax];
  }

  function movingAvg(arr, win) {
    if (!win || win <= 1) return arr.slice();
    var n = arr.length;
    var out = new Array(n);
    var half = Math.floor(win / 2);
    for (var i = 0; i < n; i++) {
      var s = 0, c = 0;
      var a = Math.max(0, i - half);
      var b = Math.min(n - 1, i + half);
      for (var j = a; j <= b; j++) {
        var v = arr[j];
        if (v != null && isFinite(v)) { s += v; c++; }
      }
      out[i] = c ? s / c : null;
    }
    return out;
  }

  function applyTransform(arr, mode) {
    if (!mode || mode === "raw") return arr.slice();
    var valid = [];
    for (var i = 0; i < arr.length; i++) {
      if (arr[i] != null && isFinite(arr[i])) valid.push(arr[i]);
    }
    if (!valid.length) return arr.slice();
    if (mode === "demean") {
      var mean = 0;
      for (var i = 0; i < valid.length; i++) mean += valid[i];
      mean /= valid.length;
      return arr.map(function (v) { return (v != null && isFinite(v)) ? v - mean : null; });
    }
    if (mode === "runmean") {
      var s = 0, c = 0;
      return arr.map(function (v) {
        if (v != null && isFinite(v)) { s += v; c++; return s / c; }
        return null;
      });
    }
    if (mode === "cumrms") {
      var s2 = 0, c2 = 0;
      return arr.map(function (v) {
        if (v != null && isFinite(v)) { s2 += v * v; c2++; return Math.sqrt(s2 / c2); }
        return null;
      });
    }
    if (mode === "norm") {
      var mx = 0;
      for (var i = 0; i < valid.length; i++) mx = Math.max(mx, Math.abs(valid[i]));
      if (mx <= 0) return arr.slice();
      return arr.map(function (v) { return (v != null && isFinite(v)) ? v / mx : null; });
    }
    return arr.slice();
  }

  /* Radix-2 Cooley-Tukey FFT + Hann-windowed one-sided PSD */
  function computeHannPSD(xs, ys) {
    var pts = [];
    for (var i = 0; i < Math.min(xs.length, ys.length); i++) {
      if (xs[i] != null && ys[i] != null && isFinite(xs[i]) && isFinite(ys[i])) {
        pts.push([xs[i], ys[i]]);
      }
    }
    if (pts.length < 16) return null;
    var nPow = 16;
    while (nPow * 2 <= pts.length && nPow * 2 <= 1024) nPow *= 2;
    var sub = pts.slice(pts.length - nPow);
    var dt = (sub[nPow - 1][0] - sub[0][0]) / (nPow - 1);
    if (!(dt > 0)) return null;
    var fs = 1.0 / dt;
    var mean = 0;
    for (var i = 0; i < nPow; i++) mean += sub[i][1];
    mean /= nPow;
    var re = new Float64Array(nPow);
    var im = new Float64Array(nPow);
    var winPow = 0;
    for (var i = 0; i < nPow; i++) {
      var w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (nPow - 1)));
      re[i] = (sub[i][1] - mean) * w;
      winPow += w * w;
    }
    // Bit-reversal permutation
    for (var i = 1, j = 0; i < nPow; i++) {
      var bit = nPow >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        var tr = re[i]; re[i] = re[j]; re[j] = tr;
        var ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    for (var len = 2; len <= nPow; len <<= 1) {
      var ang = (-2 * Math.PI) / len;
      var wlenR = Math.cos(ang), wlenI = Math.sin(ang);
      for (var i = 0; i < nPow; i += len) {
        var wR = 1, wI = 0;
        var half = len >> 1;
        for (var j = 0; j < half; j++) {
          var uR = re[i + j], uI = im[i + j];
          var vR = re[i + j + half] * wR - im[i + j + half] * wI;
          var vI = re[i + j + half] * wI + im[i + j + half] * wR;
          re[i + j] = uR + vR; im[i + j] = uI + vI;
          re[i + j + half] = uR - vR; im[i + j + half] = uI - vI;
          var nwR = wR * wlenR - wI * wlenI;
          wI = wR * wlenI + wI * wlenR;
          wR = nwR;
        }
      }
    }
    var freqs = [], psd = [];
    var norm = 2.0 / (fs * winPow);
    for (var k = 1; k < nPow / 2; k++) {
      freqs.push((k * fs) / nPow);
      psd.push(Math.max(1e-30, (re[k] * re[k] + im[k] * im[k]) * norm));
    }
    return { x: freqs, y: psd };
  }

  /* Scientific colormaps for 2D heatmaps & 3D surfaces */
  var CMAPS = {
    viridis: [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],
    magma: [[0,0,4],[81,18,124],[183,55,121],[252,137,97],[252,253,191]],
    magma_r: [[252,253,191],[252,137,97],[183,55,121],[81,18,124],[0,0,4]],
    inferno: [[0,0,4],[87,16,110],[188,55,84],[249,142,9],[252,255,164]],
    rdbu: [[178,24,43],[239,138,98],[247,247,247],[103,169,207],[33,102,172]]
  };

  function sampleCmapRgb(name, t) {
    var stops = CMAPS[name] || CMAPS.viridis;
    var u = Math.max(0, Math.min(1, isFinite(t) ? t : 0));
    var pos = u * (stops.length - 1);
    var i0 = Math.floor(pos);
    var i1 = Math.min(stops.length - 1, i0 + 1);
    var f = pos - i0;
    var c0 = stops[i0], c1 = stops[i1];
    return [
      Math.round(c0[0] + (c1[0] - c0[0]) * f),
      Math.round(c0[1] + (c1[1] - c0[1]) * f),
      Math.round(c0[2] + (c1[2] - c0[2]) * f)
    ];
  }

  function sampleCmap(name, t) {
    var rgb = sampleCmapRgb(name, t);
    return "rgb(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + ")";
  }

  function hexToRgb(hex) {
    if (!hex || typeof hex !== "string") return null;
    var m = hex.trim().match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
    if (!m) return null;
    var h = m[1];
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }

  function adaptColor(color, dark) {
    if (!dark || !color) return color;
    var rgb = hexToRgb(color);
    if (!rgb) return color;
    var lum = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255.0;
    if (lum < 0.18) {
      // Lift near-black strokes (#0f172a, #111827, #000) so they never vanish on dark canvas
      return "#e2e8f0";
    }
    return color;
  }

  function downloadBlob(blob, filename) {
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(function () {
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }, 250);
  }

  /* Shared fullscreen modal manager */
  var fsOverlay = null;
  var fsActive = null;

  function ensureFsModal() {
    if (fsOverlay) return fsOverlay;
    fsOverlay = document.createElement("div");
    fsOverlay.className = "dyn-fs-modal hidden";
    fsOverlay.setAttribute("role", "dialog");
    fsOverlay.setAttribute("aria-modal", "true");
    fsOverlay.innerHTML =
      '<div class="dyn-fs-shell">' +
        '<div class="dyn-fs-hdr">' +
          '<strong class="dyn-fs-title"></strong>' +
          '<div class="dyn-fs-actions">' +
            '<span class="muted dyn-fs-hint">Scroll to zoom · Shift+drag 2D box · Esc to close</span>' +
            '<button type="button" class="btn-sm dyn-fs-close" aria-label="Close fullscreen">✕ Close</button>' +
          '</div>' +
        '</div>' +
        '<div class="dyn-fs-body"></div>' +
      '</div>';
    document.body.appendChild(fsOverlay);
    fsOverlay.addEventListener("click", function (ev) {
      if (ev.target === fsOverlay) closeFullscreen();
    });
    fsOverlay.querySelector(".dyn-fs-close").addEventListener("click", closeFullscreen);
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && fsActive) closeFullscreen();
    });
    return fsOverlay;
  }

  function openFullscreen(inst) {
    if (fsActive === inst) { closeFullscreen(); return; }
    if (fsActive) closeFullscreen();
    var ov = ensureFsModal();
    var liveEl = inst.liveEl;
    inst._fsParent = liveEl.parentNode;
    inst._fsNext = liveEl.nextSibling;
    ov.querySelector(".dyn-fs-title").textContent = inst.title || "Interactive Chart";
    ov.querySelector(".dyn-fs-body").appendChild(liveEl);
    ov.classList.remove("hidden");
    document.body.classList.add("dyn-fs-open");
    fsActive = inst;
    inst.inFullscreen = true;
    setTimeout(function () { inst.redrawAll(); }, 30);
  }

  function closeFullscreen() {
    if (!fsActive) return;
    var inst = fsActive;
    fsActive = null;
    inst.inFullscreen = false;
    if (inst._fsParent) {
      if (inst._fsNext) inst._fsParent.insertBefore(inst.liveEl, inst._fsNext);
      else inst._fsParent.appendChild(inst.liveEl);
    }
    if (fsOverlay) fsOverlay.classList.add("hidden");
    document.body.classList.remove("dyn-fs-open");
    setTimeout(function () { inst.redrawAll(); }, 30);
  }

  /* Nearest point lookup for snapping & hover */
  function nearestIndex(xs, target) {
    if (!xs || !xs.length) return -1;
    var best = -1, bestD = Infinity;
    for (var i = 0; i < xs.length; i++) {
      var v = xs[i];
      if (v == null || !isFinite(v)) continue;
      var d = Math.abs(v - target);
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }

  /* Global registry for theme/resize redraws */
  var INSTANCES = [];

  function DynamicFigure(cardEl, rawSpec) {
    this.card = cardEl;
    this.rawSpec = rawSpec || {};
    this.title = rawSpec.title || (cardEl.querySelector(".dyn-fig-title") ? cardEl.querySelector(".dyn-fig-title").textContent : "Chart");
    this.slugName = (rawSpec.id || this.title || "chart").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 48) || "chart";
    this.liveEl = cardEl.querySelector(".dyn-fig-live");
    this.staticEl = cardEl.querySelector(".dyn-fig-static");
    this.mountEl = cardEl.querySelector(".dyn-fig-mount");
    this.inFullscreen = false;

    // Interactive state
    this.activeViewIdx = 0;
    this.groupSelection = {};
    this.focusedPanel = -1; // -1 = grid, >= 0 = single panel expanded
    this.mode = "inspect"; // "inspect" | "caliper" | "pan"
    this.logX = null; // null = inherit panel default
    this.logY = null;
    this.logZ = null; // null = inherit heatmap/surface3d default
    this.smooth = 1;
    this.transform = "raw";
    this.psdMode = false;
    this.cmap = null;
    this.barSort = "orig"; // "orig" | "desc" | "asc"
    this.hiddenSeries = {}; // name -> bool
    this.soloSeries = null; // name or null
    this.hoverLegend = null; // name or null
    this.zoomStack = []; // array of {xMin,xMax,yMin,yMax} per panel or shared
    this.sharedXZoom = null; // [x0, x1] when share_x
    this.panelZooms = {}; // panelIdx -> {x:[x0,x1], y:[y0,y1]}
    this.pinnedX = null; // pinned reference X
    this.hoverX = null; // synchronized crosshair X across linked panels
    this.hover2D = null; // {panelIdx, x, y} for scatter/trajectory hover highlight
    this.caliper = null; // {panelIdx, p1:{x,y,series}, p2:{x,y,series}, locked:bool}
    this.hmSelection = {}; // panelIdx -> {ix, iy}
    // 3D interactive orbit & volumetric tensor state
    this.cam3d = { yaw: -0.68, pitch: 0.46, zoom: 1.0 };
    this.tensorLag = 0;
    this.tensorHideDiag = false;
    this.tensorPlayTimer = null;

    // Pivot explorer state
    this.pivotState = null;

    this.panelRefs = [];
    this._bindCardChrome();
    this._initDefaults();
    this._initHiddenDefaults();
    this.buildDOM();
    INSTANCES.push(this);
  }

  DynamicFigure.prototype._initHiddenDefaults = function () {
    this.hiddenSeries = {};
    this.soloSeries = null;
    var layout = this.getPanels();
    layout.panels.forEach(function (p) {
      (p.series || []).forEach(function (s, si) {
        if (s.hidden_by_default) {
          this.hiddenSeries[s.name || ("Series " + (si + 1))] = true;
        }
      }, this);
      if (p.type === "tensor3d" && p.default_lag != null) {
        this.tensorLag = p.default_lag;
      }
    }, this);
  };

  DynamicFigure.prototype._initDefaults = function () {
    var sp = this.rawSpec;
    if (sp.view_groups && sp.view_groups.length) {
      for (var g = 0; g < sp.view_groups.length; g++) {
        var grp = sp.view_groups[g];
        if (grp.options && grp.options.length) {
          this.groupSelection[grp.key] = grp.default != null ? grp.default : grp.options[0].val;
        }
      }
    }
    if (sp.type === "pivot" && sp.datasets && sp.datasets.length) {
      this._initPivotDataset(0);
    }
  };

  DynamicFigure.prototype._initPivotDataset = function (dsIdx) {
    var ds = this.rawSpec.datasets[dsIdx] || this.rawSpec.datasets[0];
    var cols = ds.columns || [];
    var numCols = cols.filter(function (c) { return c.numeric; });
    var catCols = cols.filter(function (c) { return !c.numeric; });
    var defX = ds.default_x || (numCols[0] ? numCols[0].key : (cols[0] ? cols[0].key : ""));
    var defY = ds.default_y && ds.default_y.length
      ? ds.default_y.slice()
      : numCols.filter(function (c) { return c.key !== defX; }).slice(0, 3).map(function (c) { return c.key; });
    if (!defY.length && numCols.length) defY = [numCols[0].key];
    var defGrp = ds.default_group !== undefined ? ds.default_group : (catCols[0] ? catCols[0].key : "");
    var defChart = ds.default_chart || (numCols.some(function (c) { return c.key === defX; }) ? "line" : "bar");
    this.pivotState = {
      dsIdx: dsIdx,
      xKey: defX,
      yKeys: defY,
      groupKey: defGrp || "",
      chartType: defChart,
      filterCol: ds.default_filter_col || "",
      filterVal: ds.default_filter_val || "__all__"
    };
  };

  DynamicFigure.prototype._bindCardChrome = function () {
    var self = this;
    var viewBtns = this.card.querySelectorAll("[data-dyn-view]");
    viewBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var mode = btn.getAttribute("data-dyn-view");
        viewBtns.forEach(function (b) { b.classList.toggle("active", b === btn); });
        self.card.setAttribute("data-dyn-state", mode);
        if (mode === "static") {
          self.liveEl.classList.add("hidden");
          if (self.staticEl) self.staticEl.classList.remove("hidden");
        } else {
          if (self.staticEl) self.staticEl.classList.add("hidden");
          self.liveEl.classList.remove("hidden");
          setTimeout(function () { self.redrawAll(); }, 20);
        }
      });
    });
    var snapBtn = this.card.querySelector(".dyn-btn-snap");
    if (snapBtn) snapBtn.addEventListener("click", function () { self.exportSnapshotPNG(); });
    var csvBtn = this.card.querySelector(".dyn-btn-csv");
    if (csvBtn) csvBtn.addEventListener("click", function () { self.exportCSV(); });
    var fullBtn = this.card.querySelector(".dyn-btn-full");
    if (fullBtn) {
      fullBtn.addEventListener("click", function () {
        if (self.card.getAttribute("data-dyn-state") === "static") {
          viewBtns.forEach(function (b) {
            b.classList.toggle("active", b.getAttribute("data-dyn-view") === "dynamic");
          });
          self.card.setAttribute("data-dyn-state", "dynamic");
          if (self.staticEl) self.staticEl.classList.add("hidden");
          self.liveEl.classList.remove("hidden");
        }
        openFullscreen(self);
      });
    }
  };

  /* Resolve the currently active concrete chart spec (handling views, view_groups, and pivot) */
  DynamicFigure.prototype.getActiveSpec = function () {
    var sp = this.rawSpec;
    if (sp.type === "pivot") return this._compilePivotSpec();
    if (sp.views && sp.views.length) {
      if (sp.view_groups && sp.view_groups.length) {
        var keyParts = sp.view_groups.map(function (g) { return String(this.groupSelection[g.key]); }, this);
        var targetId = keyParts.join("|");
        for (var i = 0; i < sp.views.length; i++) {
          if (sp.views[i].id === targetId) return sp.views[i];
        }
      }
      return sp.views[this.activeViewIdx] || sp.views[0];
    }
    return sp;
  };

  DynamicFigure.prototype._compilePivotSpec = function () {
    var ps = this.pivotState;
    var ds = this.rawSpec.datasets[ps.dsIdx] || this.rawSpec.datasets[0];
    var cols = ds.columns || [];
    var colIdx = {}, colMeta = {};
    for (var i = 0; i < cols.length; i++) {
      colIdx[cols[i].key] = i;
      colMeta[cols[i].key] = cols[i];
    }
    var rows = ds.rows || [];
    if (ps.filterCol && ps.filterVal && ps.filterVal !== "__all__" && colIdx[ps.filterCol] != null) {
      var fi = colIdx[ps.filterCol];
      rows = rows.filter(function (r) { return String(r[fi]) === String(ps.filterVal); });
    }
    var xi = colIdx[ps.xKey];
    var xMeta = colMeta[ps.xKey] || { label: ps.xKey, numeric: false };
    var yKeys = ps.yKeys.filter(function (k) { return colIdx[k] != null; });
    if (!yKeys.length && cols.length) yKeys = [cols[cols.length - 1].key];

    if (ps.chartType === "bar") {
      var cats = [];
      var catMap = {};
      var sums = {};
      var cnts = {};
      for (var r = 0; r < rows.length; r++) {
        var cLbl = String(rows[r][xi] == null ? "" : rows[r][xi]);
        if (catMap[cLbl] == null) {
          catMap[cLbl] = cats.length;
          cats.push(cLbl);
        }
        var ci = catMap[cLbl];
        for (var yi = 0; yi < yKeys.length; yi++) {
          var yk = yKeys[yi];
          var val = Number(rows[r][colIdx[yk]]);
          if (isFinite(val)) {
            var sk = yk + ":" + ci;
            sums[sk] = (sums[sk] || 0) + val;
            cnts[sk] = (cnts[sk] || 0) + 1;
          }
        }
      }
      // Cap huge bar categories to 40 cleanly
      if (cats.length > 40) cats = cats.slice(0, 40);
      var bSeries = yKeys.map(function (yk) {
        var vals = cats.map(function (_c, ci) {
          var sk = yk + ":" + ci;
          return cnts[sk] ? sums[sk] / cnts[sk] : 0;
        });
        return { name: (colMeta[yk] ? colMeta[yk].label : yk), values: vals };
      });
      return {
        type: "bar",
        title: ds.label,
        x_label: xMeta.label,
        y_label: yKeys.length === 1 && colMeta[yKeys[0]] ? colMeta[yKeys[0]].label : "Value",
        categories: cats,
        series: bSeries
      };
    }

    // Line or scatter mode
    var seriesList = [];
    if (ps.groupKey && colIdx[ps.groupKey] != null) {
      var gi = colIdx[ps.groupKey];
      var groups = [];
      var gMap = {};
      for (var r = 0; r < rows.length; r++) {
        var gv = String(rows[r][gi] == null ? "" : rows[r][gi]);
        if (!gMap[gv]) { gMap[gv] = []; groups.push(gv); }
        gMap[gv].push(rows[r]);
      }
      groups.slice(0, 12).forEach(function (gv) {
        var gRows = gMap[gv];
        yKeys.slice(0, 3).forEach(function (yk) {
          var yi = colIdx[yk];
          var pairs = [];
          for (var r = 0; r < gRows.length; r++) {
            var xv = xMeta.numeric ? Number(gRows[r][xi]) : r;
            var yv = Number(gRows[r][yi]);
            if (isFinite(xv) && isFinite(yv)) pairs.push([xv, yv, String(gRows[r][xi])]);
          }
          if (ps.chartType === "line") pairs.sort(function (a, b) { return a[0] - b[0]; });
          seriesList.push({
            name: yKeys.length > 1 ? (gv + " · " + (colMeta[yk] ? colMeta[yk].label : yk)) : (colMeta[ps.groupKey].label + "=" + gv),
            x: pairs.map(function (p) { return p[0]; }),
            y: pairs.map(function (p) { return p[1]; }),
            labels: pairs.map(function (p) { return p[2]; }),
            points: ps.chartType === "scatter" || pairs.length <= 28
          });
        });
      });
    } else {
      yKeys.forEach(function (yk) {
        var yi = colIdx[yk];
        var pairs = [];
        for (var r = 0; r < rows.length; r++) {
          var xv = xMeta.numeric ? Number(rows[r][xi]) : r;
          var yv = Number(rows[r][yi]);
          if (isFinite(xv) && isFinite(yv)) pairs.push([xv, yv, String(rows[r][xi])]);
        }
        if (ps.chartType === "line") pairs.sort(function (a, b) { return a[0] - b[0]; });
        seriesList.push({
          name: colMeta[yk] ? colMeta[yk].label : yk,
          x: pairs.map(function (p) { return p[0]; }),
          y: pairs.map(function (p) { return p[1]; }),
          labels: pairs.map(function (p) { return p[2]; }),
          points: ps.chartType === "scatter" || pairs.length <= 28
        });
      });
    }
    return {
      type: ps.chartType === "scatter" ? "scatter" : "line",
      title: ds.label,
      x_label: xMeta.label,
      y_label: yKeys.length === 1 && colMeta[yKeys[0]] ? colMeta[yKeys[0]].label : "Value",
      series: seriesList
    };
  };

  DynamicFigure.prototype.getPanels = function () {
    var spec = this.getActiveSpec();
    if (spec.type === "multi" && Array.isArray(spec.panels)) {
      return {
        panels: spec.panels,
        cols: spec.cols || (spec.panels.length >= 2 ? 2 : 1),
        shareX: !!spec.share_x,
        subtitle: spec.subtitle || ""
      };
    }
    return {
      panels: [spec],
      cols: 1,
      shareX: false,
      subtitle: spec.subtitle || ""
    };
  };

  DynamicFigure.prototype.resetZoom = function () {
    this.sharedXZoom = null;
    this.panelZooms = {};
    this.zoomStack = [];
    this.updateToolbarState();
    this.redrawAll();
  };

  DynamicFigure.prototype.pushZoomSnapshot = function () {
    this.zoomStack.push({
      sharedXZoom: this.sharedXZoom ? this.sharedXZoom.slice() : null,
      panelZooms: JSON.parse(JSON.stringify(this.panelZooms))
    });
    if (this.zoomStack.length > 20) this.zoomStack.shift();
  };

  DynamicFigure.prototype.undoZoom = function () {
    if (!this.zoomStack.length) return;
    var prev = this.zoomStack.pop();
    this.sharedXZoom = prev.sharedXZoom;
    this.panelZooms = prev.panelZooms;
    this.updateToolbarState();
    this.redrawAll();
  };

  DynamicFigure.prototype.isZoomed = function () {
    if (this.sharedXZoom) return true;
    for (var k in this.panelZooms) {
      if (this.panelZooms[k] && (this.panelZooms[k].x || this.panelZooms[k].y)) return true;
    }
    return false;
  };

  DynamicFigure.prototype.buildDOM = function () {
    var self = this;
    var sp = this.rawSpec;
    if (this.tensorPlayTimer) {
      clearInterval(this.tensorPlayTimer);
      this.tensorPlayTimer = null;
    }
    var layout = this.getPanels();
    var hasXY = layout.panels.some(function (p) { return p.type === "line" || p.type === "scatter"; });
    var hasTS = layout.panels.some(function (p) { return p.is_timeseries; });
    var hasHM = layout.panels.some(function (p) { return p.type === "heatmap"; });
    var hasBar = layout.panels.some(function (p) { return p.type === "bar"; });
    var hasSurf3D = layout.panels.some(function (p) { return p.type === "surface3d"; });
    var hasWind3D = layout.panels.some(function (p) { return p.type === "wind3d"; });
    var hasCurve3D = layout.panels.some(function (p) { return p.type === "curve3d"; });
    var hasTensor3D = layout.panels.some(function (p) { return p.type === "tensor3d"; });
    var has3D = hasSurf3D || hasWind3D || hasCurve3D || hasTensor3D;
    var isMulti = layout.panels.length > 1;

    if (this.tensorPlayTimer) {
      clearInterval(this.tensorPlayTimer);
      this.tensorPlayTimer = null;
    }
    this.mountEl.innerHTML = "";
    this.panelRefs = [];

    // 1. Optional Pivot Dataset Controls
    if (sp.type === "pivot" && sp.datasets && sp.datasets.length) {
      this._renderPivotBar();
      var curDs = sp.datasets[this.pivotState.dsIdx] || sp.datasets[0];
      if (curDs && curDs.note) {
        var pn = document.createElement("div");
        pn.className = "dyn-pivot-note";
        pn.textContent = curDs.note;
        this.mountEl.appendChild(pn);
      }
    }

    // 2. Optional View Switcher (view_groups or views)
    if (sp.view_groups && sp.view_groups.length) {
      var vbar = document.createElement("div");
      vbar.className = "dyn-view-bar";
      sp.view_groups.forEach(function (grp) {
        var wrap = document.createElement("div");
        wrap.className = "dyn-ctrl-group";
        var lbl = document.createElement("span");
        lbl.className = "dyn-ctrl-lbl";
        lbl.textContent = grp.label + ":";
        wrap.appendChild(lbl);
        if (grp.options.length <= 5) {
          grp.options.forEach(function (opt) {
            var b = document.createElement("button");
            b.type = "button";
            b.className = "chip-btn" + (String(self.groupSelection[grp.key]) === String(opt.val) ? " active" : "");
            b.textContent = opt.label;
            b.addEventListener("click", function () {
              self.groupSelection[grp.key] = opt.val;
              self.caliper = null;
              self.logZ = null;
              self._initHiddenDefaults();
              self.resetZoom();
              self.buildDOM();
            });
            wrap.appendChild(b);
          });
        } else {
          var sel = document.createElement("select");
          sel.className = "select-input";
          grp.options.forEach(function (opt) {
            var o = document.createElement("option");
            o.value = opt.val;
            o.textContent = opt.label;
            if (String(self.groupSelection[grp.key]) === String(opt.val)) o.selected = true;
            sel.appendChild(o);
          });
          sel.addEventListener("change", function () {
            self.groupSelection[grp.key] = sel.value;
            self.caliper = null;
            self.logZ = null;
            self._initHiddenDefaults();
            self.resetZoom();
            self.buildDOM();
          });
          wrap.appendChild(sel);
        }
        vbar.appendChild(wrap);
      });
      this.mountEl.appendChild(vbar);
    } else if (sp.views && sp.views.length > 1) {
      var vbar2 = document.createElement("div");
      vbar2.className = "dyn-view-bar";
      sp.views.forEach(function (v, idx) {
        var b = document.createElement("button");
        b.type = "button";
        b.className = "chip-btn" + (idx === self.activeViewIdx ? " active" : "");
        b.textContent = v.label || ("View " + (idx + 1));
        b.addEventListener("click", function () {
          self.activeViewIdx = idx;
          self.focusedPanel = -1;
          self.caliper = null;
          self.logX = null;
          self.logY = null;
          self.logZ = null;
          self._initHiddenDefaults();
          self.resetZoom();
          self.buildDOM();
        });
        vbar2.appendChild(b);
      });
      this.mountEl.appendChild(vbar2);
    }

    // 3. Scientific Interactivity Toolbar
    var tb = document.createElement("div");
    tb.className = "dyn-toolbar";
    var leftGrp = document.createElement("div");
    leftGrp.className = "dyn-ctrl-group";
    var rightGrp = document.createElement("div");
    rightGrp.className = "dyn-ctrl-group";

    if (hasXY) {
      // Interaction mode tristate
      var modeWrap = document.createElement("div");
      modeWrap.className = "tristate";
      modeWrap.setAttribute("role", "group");
      modeWrap.setAttribute("aria-label", "Interaction mode");
      [
        ["inspect", "Inspect / Zoom", "Drag to zoom X (Shift+drag 2D box), click to pin reference cursor"],
        ["caliper", "Measure Δ", "Click two points to measure Δx, Δy, %, ratio, slope & power-law α"],
        ["pan", "Pan", "Drag to pan across zoomed range"]
      ].forEach(function (pair) {
        var mb = document.createElement("button");
        mb.type = "button";
        mb.className = "tristate-btn" + (self.mode === pair[0] ? " active" : "");
        mb.textContent = pair[1];
        mb.title = pair[2];
        mb.addEventListener("click", function () {
          self.mode = pair[0];
          modeWrap.querySelectorAll(".tristate-btn").forEach(function (x) { x.classList.remove("active"); });
          mb.classList.add("active");
          if (self.mode !== "caliper" && self.caliper && !self.caliper.locked) self.caliper = null;
          self.updateCursorClasses();
          self.redrawAll();
        });
        modeWrap.appendChild(mb);
      });
      leftGrp.appendChild(modeWrap);

      // Log X / Log Y toggles
      var defLogX = this.logX != null ? this.logX : !!layout.panels[0].log_x;
      var defLogY = this.logY != null ? this.logY : !!layout.panels[0].log_y;
      var btnLogX = document.createElement("button");
      btnLogX.type = "button";
      btnLogX.className = "chip-btn dyn-btn-logx" + (defLogX ? " active" : "");
      btnLogX.textContent = "Log X";
      btnLogX.title = "Toggle logarithmic X axis";
      btnLogX.addEventListener("click", function () {
        var cur = self.logX != null ? self.logX : !!layout.panels[0].log_x;
        self.logX = !cur;
        btnLogX.classList.toggle("active", self.logX);
        self.redrawAll();
      });
      leftGrp.appendChild(btnLogX);

      var btnLogY = document.createElement("button");
      btnLogY.type = "button";
      btnLogY.className = "chip-btn dyn-btn-logy" + (defLogY ? " active" : "");
      btnLogY.textContent = "Log Y";
      btnLogY.title = "Toggle logarithmic Y axis";
      btnLogY.addEventListener("click", function () {
        var cur = self.logY != null ? self.logY : !!layout.panels[0].log_y;
        self.logY = !cur;
        btnLogY.classList.toggle("active", self.logY);
        self.redrawAll();
      });
      leftGrp.appendChild(btnLogY);

      // Transform dropdown
      var trSel = document.createElement("select");
      trSel.className = "select-input dyn-sel-sm";
      trSel.title = "Apply signal transform";
      [
        ["raw", "Raw"],
        ["demean", "− Mean"],
        ["runmean", "Running Mean"],
        ["cumrms", "Cumul RMS"],
        ["norm", "Norm (0–1)"]
      ].forEach(function (pair) {
        var o = document.createElement("option");
        o.value = pair[0];
        o.textContent = pair[1];
        if (self.transform === pair[0]) o.selected = true;
        trSel.appendChild(o);
      });
      trSel.addEventListener("change", function () {
        self.transform = trSel.value;
        self.redrawAll();
      });
      leftGrp.appendChild(trSel);

      // Smooth dropdown
      var smSel = document.createElement("select");
      smSel.className = "select-input dyn-sel-sm";
      smSel.title = "Moving-average smoothing window";
      [
        [1, "Smooth: Off"],
        [5, "Smooth: 5 pt"],
        [15, "Smooth: 15 pt"],
        [35, "Smooth: 35 pt"]
      ].forEach(function (pair) {
        var o = document.createElement("option");
        o.value = pair[0];
        o.textContent = pair[1];
        if (self.smooth === pair[0]) o.selected = true;
        smSel.appendChild(o);
      });
      smSel.addEventListener("change", function () {
        self.smooth = Number(smSel.value) || 1;
        self.redrawAll();
      });
      leftGrp.appendChild(smSel);

      if (hasTS) {
        var btnPsd = document.createElement("button");
        btnPsd.type = "button";
        btnPsd.className = "chip-btn" + (self.psdMode ? " active" : "");
        btnPsd.textContent = "PSD (FFT)";
        btnPsd.title = "Compute Hann-windowed log-log Power Spectral Density on visible window";
        btnPsd.addEventListener("click", function () {
          self.psdMode = !self.psdMode;
          btnPsd.classList.toggle("active", self.psdMode);
          self.caliper = null;
          self.redrawAll();
        });
        leftGrp.appendChild(btnPsd);
      }
    }

    if (hasBar && !hasXY) {
      var sortSel = document.createElement("select");
      sortSel.className = "select-input dyn-sel-sm";
      sortSel.title = "Sort bar categories";
      [["orig", "Order: Original"], ["desc", "Sort: Highest ↓"], ["asc", "Sort: Lowest ↑"]].forEach(function (pair) {
        var o = document.createElement("option");
        o.value = pair[0];
        o.textContent = pair[1];
        if (self.barSort === pair[0]) o.selected = true;
        sortSel.appendChild(o);
      });
      sortSel.addEventListener("change", function () {
        self.barSort = sortSel.value;
        self.redrawAll();
      });
      leftGrp.appendChild(sortSel);

      var defBarLog = this.logY != null ? this.logY : !!layout.panels[0].log_y;
      var btnBarLog = document.createElement("button");
      btnBarLog.type = "button";
      btnBarLog.className = "chip-btn" + (defBarLog ? " active" : "");
      btnBarLog.textContent = "Log Scale";
      btnBarLog.addEventListener("click", function () {
        self.logY = !(self.logY != null ? self.logY : !!layout.panels[0].log_y);
        btnBarLog.classList.toggle("active", self.logY);
        self.redrawAll();
      });
      leftGrp.appendChild(btnBarLog);
    }

    if (hasHM || hasSurf3D || hasTensor3D) {
      var cmSel = document.createElement("select");
      cmSel.className = "select-input dyn-sel-sm";
      cmSel.title = "Colormap";
      [["viridis", "Viridis"], ["magma", "Magma"], ["magma_r", "Magma (Inv)"], ["inferno", "Inferno"], ["rdbu", "RdBu"]].forEach(function (pair) {
        var o = document.createElement("option");
        o.value = pair[0];
        o.textContent = "Color: " + pair[1];
        if ((self.cmap || layout.panels[0].cmap || "viridis") === pair[0]) o.selected = true;
        cmSel.appendChild(o);
      });
      cmSel.addEventListener("change", function () {
        self.cmap = cmSel.value;
        self.redrawAll();
      });
      leftGrp.appendChild(cmSel);

      if (hasHM || hasSurf3D) {
        var defLogZ = this.logZ != null ? this.logZ : !!layout.panels[0].log_z;
        var btnLogZ = document.createElement("button");
        btnLogZ.type = "button";
        btnLogZ.className = "chip-btn" + (defLogZ ? " active" : "");
        btnLogZ.textContent = hasSurf3D ? "Log Z / Color" : "Log Color";
        btnLogZ.title = "Toggle logarithmic Z / color scale";
        btnLogZ.addEventListener("click", function () {
          var cur = self.logZ != null ? self.logZ : !!layout.panels[0].log_z;
          self.logZ = !cur;
          btnLogZ.classList.toggle("active", self.logZ);
          self.redrawAll();
        });
        leftGrp.appendChild(btnLogZ);
      }
    }

    if (has3D) {
      [
        ["Iso", -0.68, 0.46, 1.0],
        ["Top", -0.01, 1.48, 1.0],
        ["Side", -1.57, 0.08, 1.0],
        ["Reset 3D", -0.68, 0.46, 1.0]
      ].forEach(function (preset) {
        var pb = document.createElement("button");
        pb.type = "button";
        pb.className = "btn-sm";
        pb.textContent = preset[0];
        pb.title = "Set 3D camera angle: " + preset[0];
        pb.addEventListener("click", function () {
          self.cam3d.yaw = preset[1];
          self.cam3d.pitch = preset[2];
          self.cam3d.zoom = preset[3];
          self.redrawAll();
        });
        leftGrp.appendChild(pb);
      });
    }

    // Right toolbar controls: Undo Zoom, Reset Zoom, Clear Pin/Caliper, Grid toggle
    if (isMulti && this.focusedPanel >= 0) {
      var btnGrid = document.createElement("button");
      btnGrid.type = "button";
      btnGrid.className = "btn-sm";
      btnGrid.textContent = "⊞ Back to Grid";
      btnGrid.addEventListener("click", function () {
        self.focusedPanel = -1;
        self.buildDOM();
      });
      rightGrp.appendChild(btnGrid);
    }

    this.btnUndo = document.createElement("button");
    this.btnUndo.type = "button";
    this.btnUndo.className = "btn-sm hidden";
    this.btnUndo.textContent = "↩ Undo";
    this.btnUndo.addEventListener("click", function () { self.undoZoom(); });
    rightGrp.appendChild(this.btnUndo);

    this.btnReset = document.createElement("button");
    this.btnReset.type = "button";
    this.btnReset.className = "btn-sm hidden";
    this.btnReset.textContent = "Reset Zoom";
    this.btnReset.addEventListener("click", function () { self.resetZoom(); });
    rightGrp.appendChild(this.btnReset);

    this.btnClearMarks = document.createElement("button");
    this.btnClearMarks.type = "button";
    this.btnClearMarks.className = "btn-sm hidden";
    this.btnClearMarks.textContent = "Clear Pin / Δ";
    this.btnClearMarks.addEventListener("click", function () {
      self.pinnedX = null;
      self.caliper = null;
      self.updateToolbarState();
      self.redrawAll();
    });
    rightGrp.appendChild(this.btnClearMarks);

    tb.appendChild(leftGrp);
    tb.appendChild(rightGrp);
    this.mountEl.appendChild(tb);

    // 4. Optional subtitle note
    if (layout.subtitle) {
      var subEl = document.createElement("div");
      subEl.className = "dyn-subtitle muted";
      subEl.textContent = layout.subtitle;
      this.mountEl.appendChild(subEl);
    }

    // 5. Panel Grid
    var grid = document.createElement("div");
    var effCols = this.focusedPanel >= 0 ? 1 : layout.cols;
    grid.className = "dyn-panel-grid dyn-cols-" + effCols;
    this.mountEl.appendChild(grid);

    var indices = this.focusedPanel >= 0 ? [this.focusedPanel] : layout.panels.map(function (_p, i) { return i; });
    indices.forEach(function (pIdx) {
      var pSpec = layout.panels[pIdx];
      var pCard = document.createElement("div");
      pCard.className = "dyn-panel-box";

      if (isMulti || pSpec.title) {
        var ph = document.createElement("div");
        ph.className = "dyn-panel-hdr";
        var pt = document.createElement("span");
        pt.className = "dyn-panel-title";
        pt.textContent = pSpec.title || ("Panel " + (pIdx + 1));
        ph.appendChild(pt);
        if (isMulti) {
          var fb = document.createElement("button");
          fb.type = "button";
          fb.className = "dyn-panel-focus-btn";
          fb.textContent = self.focusedPanel === pIdx ? "⊞ Grid" : "⤢ Focus";
          fb.title = self.focusedPanel === pIdx ? "Return to multi-panel grid" : "Expand this subplot full-width";
          fb.addEventListener("click", function () {
            self.focusedPanel = self.focusedPanel === pIdx ? -1 : pIdx;
            self.buildDOM();
          });
          ph.appendChild(fb);
        }
        pCard.appendChild(ph);
      }

      var isPanel3D = pSpec.type === "surface3d" || pSpec.type === "wind3d" || pSpec.type === "curve3d" || pSpec.type === "tensor3d";
      var cwrap = document.createElement("div");
      cwrap.className = "canvas-wrap dyn-canvas-wrap";
      var cvs = document.createElement("canvas");
      cvs.className = "dyn-canvas" + (isPanel3D ? " dyn-canvas-3d" : (isMulti && self.focusedPanel < 0 ? " dyn-canvas-sub" : ""));
      var tip = document.createElement("div");
      tip.className = "canvas-tooltip dyn-tooltip";
      cwrap.appendChild(cvs);
      cwrap.appendChild(tip);
      pCard.appendChild(cwrap);

      var sliceCanvas = null;
      if (pSpec.type === "heatmap") {
        var sw = document.createElement("div");
        sw.className = "dyn-hm-slice-wrap hidden";
        sw.innerHTML = '<div class="dyn-hm-slice-hdr muted">1D Cross-Section Slices (click heatmap cell to pin)</div>';
        sliceCanvas = document.createElement("canvas");
        sliceCanvas.className = "dyn-hm-slice-canvas";
        sw.appendChild(sliceCanvas);
        pCard.appendChild(sw);
      }

      if (pSpec.type === "tensor3d" && Array.isArray(pSpec.lags_ms) && pSpec.lags_ms.length) {
        var tbar = document.createElement("div");
        tbar.className = "dyn-3d-ctrl-bar";
        var nLags = pSpec.lags_ms.length;
        if (self.tensorLag >= nLags) self.tensorLag = 0;

        var playB = document.createElement("button");
        playB.type = "button";
        playB.className = "btn-sm";
        playB.textContent = "▶ Play";
        tbar.appendChild(playB);

        var lagLbl = document.createElement("span");
        lagLbl.textContent = "Lag Slice:";
        tbar.appendChild(lagLbl);

        var slider = document.createElement("input");
        slider.type = "range";
        slider.className = "dyn-3d-slider";
        slider.min = "0";
        slider.max = String(nLags - 1);
        slider.value = String(self.tensorLag);
        tbar.appendChild(slider);

        var readout = document.createElement("span");
        readout.className = "dyn-3d-readout";
        var setReadout = function () {
          var lv = pSpec.lags_ms[self.tensorLag];
          readout.textContent = "τ = " + (lv >= 0 ? "+" : "") + fmtNum(lv, 3) + " ms (" + (self.tensorLag + 1) + "/" + nLags + ")";
        };
        setReadout();
        tbar.appendChild(readout);

        slider.addEventListener("input", function () {
          self.tensorLag = Number(slider.value) || 0;
          setReadout();
          self.redrawAll();
        });

        playB.addEventListener("click", function () {
          if (self.tensorPlayTimer) {
            clearInterval(self.tensorPlayTimer);
            self.tensorPlayTimer = null;
            playB.textContent = "▶ Play";
          } else {
            playB.textContent = "⏸ Pause";
            self.tensorPlayTimer = setInterval(function () {
              self.tensorLag = (self.tensorLag + 1) % nLags;
              slider.value = String(self.tensorLag);
              setReadout();
              self.redrawAll();
            }, 220);
          }
        });

        var diagLbl = document.createElement("label");
        diagLbl.style.display = "inline-flex";
        diagLbl.style.alignItems = "center";
        diagLbl.style.gap = "4px";
        diagLbl.style.marginLeft = "auto";
        var diagCb = document.createElement("input");
        diagCb.type = "checkbox";
        diagCb.checked = !!self.tensorHideDiag;
        diagCb.addEventListener("change", function () {
          self.tensorHideDiag = !!diagCb.checked;
          self.redrawAll();
        });
        diagLbl.appendChild(diagCb);
        diagLbl.appendChild(document.createTextNode("Hide diagonal (off-diag wave coupling)"));
        tbar.appendChild(diagLbl);

        pCard.appendChild(tbar);
      }

      grid.appendChild(pCard);
      var ref = {
        idx: pIdx,
        spec: pSpec,
        canvas: cvs,
        tooltip: tip,
        sliceCanvas: sliceCanvas,
        sliceWrap: sliceCanvas ? sliceCanvas.parentNode : null,
        geom: null,
        drag: null
      };
      self.panelRefs.push(ref);
      self._attachPanelEvents(ref);
    });

    // 6. Clickable & Solo-able Legend
    this.legendEl = document.createElement("div");
    this.legendEl.className = "dyn-legend";
    this.mountEl.appendChild(this.legendEl);
    this._renderLegend();

    // 7. Live Visible-Window Stats + Caliper Readout Ribbon
    this.statsEl = document.createElement("div");
    this.statsEl.className = "dyn-stats-bar";
    this.mountEl.appendChild(this.statsEl);

    this.updateCursorClasses();
    this.updateToolbarState();
    this.redrawAll();
  };

  DynamicFigure.prototype._renderPivotBar = function () {
    var self = this;
    var sp = this.rawSpec;
    var ps = this.pivotState;
    var ds = sp.datasets[ps.dsIdx] || sp.datasets[0];
    var cols = ds.columns || [];

    var bar = document.createElement("div");
    bar.className = "dyn-pivot-bar";

    // Dataset selector
    if (sp.datasets.length > 1) {
      var gDs = document.createElement("label");
      gDs.className = "dyn-pivot-field";
      gDs.innerHTML = "<span>Dataset</span>";
      var selDs = document.createElement("select");
      selDs.className = "select-input";
      sp.datasets.forEach(function (d, i) {
        var o = document.createElement("option");
        o.value = i;
        o.textContent = d.label;
        if (i === ps.dsIdx) o.selected = true;
        selDs.appendChild(o);
      });
      selDs.addEventListener("change", function () {
        self._initPivotDataset(Number(selDs.value));
        self.hiddenSeries = {};
        self.soloSeries = null;
        self.resetZoom();
        self.buildDOM();
      });
      gDs.appendChild(selDs);
      bar.appendChild(gDs);
    }

    // Chart type selector
    var gType = document.createElement("label");
    gType.className = "dyn-pivot-field";
    gType.innerHTML = "<span>Plot</span>";
    var selType = document.createElement("select");
    selType.className = "select-input";
    [["line", "Line"], ["scatter", "Scatter"], ["bar", "Bar"]].forEach(function (pair) {
      var o = document.createElement("option");
      o.value = pair[0];
      o.textContent = pair[1];
      if (ps.chartType === pair[0]) o.selected = true;
      selType.appendChild(o);
    });
    selType.addEventListener("change", function () {
      ps.chartType = selType.value;
      self.resetZoom();
      self.buildDOM();
    });
    gType.appendChild(selType);
    bar.appendChild(gType);

    // X column selector
    var gX = document.createElement("label");
    gX.className = "dyn-pivot-field";
    gX.innerHTML = "<span>X Axis</span>";
    var selX = document.createElement("select");
    selX.className = "select-input";
    cols.forEach(function (c) {
      var o = document.createElement("option");
      o.value = c.key;
      o.textContent = c.label;
      if (c.key === ps.xKey) o.selected = true;
      selX.appendChild(o);
    });
    selX.addEventListener("change", function () {
      ps.xKey = selX.value;
      self.resetZoom();
      self.buildDOM();
    });
    gX.appendChild(selX);
    bar.appendChild(gX);

    // Group-by selector
    var gGrp = document.createElement("label");
    gGrp.className = "dyn-pivot-field";
    gGrp.innerHTML = "<span>Group By</span>";
    var selGrp = document.createElement("select");
    selGrp.className = "select-input";
    var noneOpt = document.createElement("option");
    noneOpt.value = "";
    noneOpt.textContent = "None";
    selGrp.appendChild(noneOpt);
    cols.forEach(function (c) {
      if (c.key === ps.xKey) return;
      var o = document.createElement("option");
      o.value = c.key;
      o.textContent = c.label;
      if (c.key === ps.groupKey) o.selected = true;
      selGrp.appendChild(o);
    });
    selGrp.addEventListener("change", function () {
      ps.groupKey = selGrp.value;
      self.hiddenSeries = {};
      self.soloSeries = null;
      self.resetZoom();
      self.buildDOM();
    });
    gGrp.appendChild(selGrp);
    bar.appendChild(gGrp);

    // Y multi-select chips
    var yRow = document.createElement("div");
    yRow.className = "dyn-pivot-ychips";
    var yLbl = document.createElement("span");
    yLbl.className = "dyn-ctrl-lbl";
    yLbl.textContent = "Y Series:";
    yRow.appendChild(yLbl);
    cols.filter(function (c) { return c.numeric && c.key !== ps.xKey; }).slice(0, 14).forEach(function (c) {
      var active = ps.yKeys.indexOf(c.key) >= 0;
      var b = document.createElement("button");
      b.type = "button";
      b.className = "chip-btn" + (active ? " active" : "");
      b.textContent = c.label;
      b.addEventListener("click", function () {
        var idx = ps.yKeys.indexOf(c.key);
        if (idx >= 0) {
          if (ps.yKeys.length > 1) ps.yKeys.splice(idx, 1);
        } else {
          ps.yKeys.push(c.key);
        }
        self.resetZoom();
        self.buildDOM();
      });
      yRow.appendChild(b);
    });

    this.mountEl.appendChild(bar);
    this.mountEl.appendChild(yRow);
  };

  DynamicFigure.prototype._collectLegendItems = function () {
    var tc = themeColors();
    var seen = {};
    var items = [];
    var idx = 0;
    this.panelRefs.forEach(function (ref) {
      var sList = ref.spec.series || ref.spec.surfaces || [];
      sList.forEach(function (s, si) {
        var name = s.name || ("Series " + (si + 1));
        if (seen[name]) return;
        seen[name] = true;
        items.push({
          name: name,
          color: adaptColor(s.color || tc.palette[idx % tc.palette.length], tc.dark),
          dash: s.dash || ""
        });
        idx++;
      });
      if (ref.spec.ref_line && ref.spec.ref_line.name && !seen[ref.spec.ref_line.name]) {
        seen[ref.spec.ref_line.name] = true;
        items.push({
          name: ref.spec.ref_line.name,
          color: adaptColor(ref.spec.ref_line.color || "#2563eb", tc.dark),
          dash: ref.spec.ref_line.dash || "dashed"
        });
      }
    });
    return items;
  };

  DynamicFigure.prototype._renderLegend = function () {
    var self = this;
    var items = this._collectLegendItems();
    this.legendEl.innerHTML = "";
    if (!items.length) {
      this.legendEl.classList.add("hidden");
      return;
    }
    this.legendEl.classList.remove("hidden");
    items.forEach(function (it) {
      var chip = document.createElement("button");
      chip.type = "button";
      chip.className = "dyn-leg-item";
      var hidden = self.isSeriesHidden(it.name);
      if (hidden) chip.classList.add("is-hidden");
      if (self.soloSeries === it.name) chip.classList.add("is-solo");
      chip.title = "Click: toggle · Double-click / Alt+click: solo · Hover: spotlight";
      var sw = document.createElement("span");
      sw.className = "dyn-leg-swatch" + (it.dash ? " is-dashed" : "");
      sw.style.backgroundColor = it.color;
      chip.appendChild(sw);
      var lbl = document.createElement("span");
      lbl.textContent = it.name;
      chip.appendChild(lbl);

      chip.addEventListener("click", function (ev) {
        if (ev.altKey) {
          self.soloSeries = self.soloSeries === it.name ? null : it.name;
        } else {
          if (self.soloSeries) {
            self.soloSeries = null;
            self.hiddenSeries = {};
          } else {
            self.hiddenSeries[it.name] = !self.hiddenSeries[it.name];
          }
        }
        self._renderLegend();
        self.redrawAll();
      });
      chip.addEventListener("dblclick", function (ev) {
        ev.preventDefault();
        self.soloSeries = self.soloSeries === it.name ? null : it.name;
        self.hiddenSeries = {};
        self._renderLegend();
        self.redrawAll();
      });
      chip.addEventListener("mouseenter", function () {
        self.hoverLegend = it.name;
        self.redrawAll();
      });
      chip.addEventListener("mouseleave", function () {
        self.hoverLegend = null;
        self.redrawAll();
      });
      self.legendEl.appendChild(chip);
    });
    if (items.length > 1) {
      var hint = document.createElement("span");
      hint.className = "dyn-leg-hint muted";
      hint.textContent = "Click toggle · Dbl-click solo";
      this.legendEl.appendChild(hint);
    }
  };

  DynamicFigure.prototype.isSeriesHidden = function (name) {
    if (this.soloSeries) return this.soloSeries !== name;
    return !!this.hiddenSeries[name];
  };

  DynamicFigure.prototype.updateCursorClasses = function () {
    var mode = this.mode;
    this.panelRefs.forEach(function (ref) {
      ref.canvas.classList.remove("cursor-cross", "cursor-grab", "cursor-caliper");
      if (ref.spec.type === "line" || ref.spec.type === "scatter") {
        if (mode === "pan") ref.canvas.classList.add("cursor-grab");
        else if (mode === "caliper") ref.canvas.classList.add("cursor-caliper");
        else ref.canvas.classList.add("cursor-cross");
      }
    });
  };

  DynamicFigure.prototype.updateToolbarState = function () {
    if (this.btnUndo) this.btnUndo.classList.toggle("hidden", this.zoomStack.length === 0);
    if (this.btnReset) this.btnReset.classList.toggle("hidden", !this.isZoomed());
    if (this.btnClearMarks) this.btnClearMarks.classList.toggle("hidden", this.pinnedX == null && !this.caliper);
  };

  /* Compute processed series for a line/scatter panel */
  DynamicFigure.prototype._prepareXYData = function (ref) {
    var sp = ref.spec;
    var tc = themeColors();
    var layout = this.getPanels();
    var pZoom = this.panelZooms[ref.idx] || {};
    var xZoom = (layout.shareX && this.sharedXZoom) ? this.sharedXZoom : (pZoom.x || null);
    var yZoom = pZoom.y || null;

    var rawList = sp.series || [];
    var proc = [];
    for (var i = 0; i < rawList.length; i++) {
      var s = rawList[i];
      var name = s.name || ("Series " + (i + 1));
      var xs = (s.x || sp.x || []).slice();
      var ys = (s.y || []).slice();
      var color = adaptColor(s.color || tc.palette[i % tc.palette.length], tc.dark);
      var hidden = this.isSeriesHidden(name);

      if (!this.psdMode) {
        if (this.smooth > 1 && sp.type === "line") ys = movingAvg(ys, this.smooth);
        if (this.transform !== "raw" && sp.type === "line") ys = applyTransform(ys, this.transform);
      } else if (sp.is_timeseries) {
        // Compute PSD over currently zoomed X window
        var subX = [], subY = [];
        for (var k = 0; k < Math.min(xs.length, ys.length); k++) {
          if (xZoom && (xs[k] < xZoom[0] || xs[k] > xZoom[1])) continue;
          subX.push(xs[k]);
          subY.push(ys[k]);
        }
        var psd = computeHannPSD(subX, subY);
        if (psd) { xs = psd.x; ys = psd.y; }
        else { xs = []; ys = []; }
      }
      proc.push({
        name: name,
        color: color,
        dash: s.dash || "",
        width: s.width || 2.0,
        fill: !!s.fill,
        points: !!s.points || sp.type === "scatter",
        connect: !!s.connect,
        marker_only: !!s.marker_only,
        marker_sizes: s.marker_sizes || null,
        shape: s.shape || "circle",
        yAxis: s.y_axis === 2 ? 2 : 1,
        labels: s.labels || null,
        hidden: hidden,
        x: xs,
        y: ys
      });
    }

    var isLogX = this.psdMode && sp.is_timeseries ? true : (this.logX != null ? this.logX : !!sp.log_x);
    var isLogY = this.psdMode && sp.is_timeseries ? true : (this.logY != null ? this.logY : !!sp.log_y);
    var isLogY2 = !!sp.log_y2;
    var hasY2 = proc.some(function (s) { return !s.hidden && s.yAxis === 2; });

    // Determine data bounds (Y1 and optional Y2)
    var xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    var y2Min = Infinity, y2Max = -Infinity;
    var hasPosX = false, hasPosY = false, hasPosY2 = false;
    proc.forEach(function (s) {
      if (s.hidden) return;
      for (var k = 0; k < Math.min(s.x.length, s.y.length); k++) {
        var xv = s.x[k], yv = s.y[k];
        if (xv == null || yv == null || !isFinite(xv) || !isFinite(yv)) continue;
        if (xv > 0) hasPosX = true;
        if (s.yAxis === 2) { if (yv > 0) hasPosY2 = true; }
        else { if (yv > 0) hasPosY = true; }
      }
    });
    if (isLogX && !hasPosX) isLogX = false;
    if (isLogY && !hasPosY) isLogY = false;
    if (isLogY2 && !hasPosY2) isLogY2 = false;

    var effXZoom = (this.psdMode && sp.is_timeseries) ? null : xZoom;
    var effYZoom = (this.psdMode && sp.is_timeseries) ? null : yZoom;

    proc.forEach(function (s) {
      if (s.hidden) return;
      var sLogY = s.yAxis === 2 ? isLogY2 : isLogY;
      for (var k = 0; k < Math.min(s.x.length, s.y.length); k++) {
        var xv = s.x[k], yv = s.y[k];
        if (xv == null || yv == null || !isFinite(xv) || !isFinite(yv)) continue;
        if (isLogX && xv <= 0) continue;
        if (sLogY && yv <= 0) continue;
        if (effXZoom && (xv < effXZoom[0] || xv > effXZoom[1])) continue;
        if (xv < xMin) xMin = xv;
        if (xv > xMax) xMax = xv;
        if (s.yAxis === 2) {
          if (yv < y2Min) y2Min = yv;
          if (yv > y2Max) y2Max = yv;
        } else {
          if (yv < yMin) yMin = yv;
          if (yv > yMax) yMax = yv;
        }
      }
    });
    // Include reference circles & swim_bands in auto bounds
    if (!effXZoom && !effYZoom && Array.isArray(sp.circles)) {
      sp.circles.forEach(function (c) {
        if (c.r > 0) {
          xMin = Math.min(xMin, (c.cx || 0) - c.r);
          xMax = Math.max(xMax, (c.cx || 0) + c.r);
          yMin = Math.min(yMin, (c.cy || 0) - c.r);
          yMax = Math.max(yMax, (c.cy || 0) + c.r);
        }
      });
    }
    if (Array.isArray(sp.y_categories) && sp.y_categories.length) {
      yMin = -0.6;
      yMax = sp.y_categories.length - 0.4;
      if (Array.isArray(sp.swim_bands)) {
        sp.swim_bands.forEach(function (b) {
          if (b.x0 != null) xMin = Math.min(xMin, b.x0);
          if (b.x1 != null) xMax = Math.max(xMax, b.x1);
        });
      }
    }
    if (sp.vectors_from_origin) {
      xMin = Math.min(xMin, 0); xMax = Math.max(xMax, 0);
      yMin = Math.min(yMin, 0); yMax = Math.max(yMax, 0);
    }
    if (sp.x_min != null && !effXZoom) xMin = sp.x_min;
    if (sp.x_max != null && !effXZoom) xMax = sp.x_max;
    if (!isFinite(xMin) || !isFinite(xMax)) { xMin = 0; xMax = 1; }
    if (!isFinite(yMin) || !isFinite(yMax)) { yMin = 0; yMax = 1; }
    if (hasY2 && (!isFinite(y2Min) || !isFinite(y2Max))) { y2Min = 0; y2Max = 1; }

    if (effXZoom) {
      xMin = isLogX ? Math.max(effXZoom[0], 1e-12) : effXZoom[0];
      xMax = effXZoom[1];
    } else if (xMin === xMax) {
      xMin -= 1; xMax += 1;
    } else if (!isLogX && sp.x_min == null && sp.x_max == null) {
      var xpad = (xMax - xMin) * (sp.type === "scatter" ? 0.08 : 0.015);
      xMin -= xpad; xMax += xpad;
    }

    if (effYZoom) {
      yMin = isLogY ? Math.max(effYZoom[0], 1e-12) : effYZoom[0];
      yMax = effYZoom[1];
    } else if (Array.isArray(sp.y_categories) && sp.y_categories.length) {
      // Keep exact categorical slot bounds
    } else if (yMin === yMax) {
      yMin = isLogY ? yMin * 0.5 : yMin - 1;
      yMax = isLogY ? yMax * 2.0 : yMax + 1;
    } else if (isLogY) {
      yMin = Math.pow(10, Math.log10(yMin) - 0.12);
      yMax = Math.pow(10, Math.log10(yMax) + 0.12);
    } else {
      var ypad = (yMax - yMin) * 0.08;
      yMin -= ypad; yMax += ypad;
    }
    if (!effYZoom && sp.y_min != null && !(isLogY && sp.y_min <= 0)) yMin = sp.y_min;
    if (!effYZoom && sp.y_max != null && !(isLogY && sp.y_max <= 0)) yMax = sp.y_max;

    if (hasY2) {
      if (y2Min === y2Max) {
        y2Min = isLogY2 ? y2Min * 0.5 : y2Min - 1;
        y2Max = isLogY2 ? y2Max * 2.0 : y2Max + 1;
      } else if (isLogY2) {
        y2Min = Math.pow(10, Math.log10(y2Min) - 0.12);
        y2Max = Math.pow(10, Math.log10(y2Max) + 0.12);
      } else {
        var y2pad = (y2Max - y2Min) * 0.08;
        y2Min -= y2pad; y2Max += y2pad;
      }
      if (sp.y2_min != null && !(isLogY2 && sp.y2_min <= 0)) y2Min = sp.y2_min;
      if (sp.y2_max != null && !(isLogY2 && sp.y2_max <= 0)) y2Max = sp.y2_max;
    }

    return {
      series: proc,
      isLogX: isLogX,
      isLogY: isLogY,
      isLogY2: isLogY2,
      hasY2: hasY2,
      isRevX: !!sp.reverse_x && !isLogX,
      xMin: xMin,
      xMax: xMax,
      yMin: yMin,
      yMax: yMax,
      y2Min: y2Min,
      y2Max: y2Max,
      xLabel: (this.psdMode && sp.is_timeseries) ? "Frequency [Hz]" : (sp.x_label || "X"),
      yLabel: (this.psdMode && sp.is_timeseries) ? ("PSD [" + (sp.y_unit || "unit") + "²/Hz]") : (sp.y_label || "Y"),
      y2Label: sp.y2_label || ""
    };
  };

  DynamicFigure.prototype.redrawAll = function () {
    var self = this;
    this.panelRefs.forEach(function (ref) {
      var t = ref.spec.type;
      if (t === "bar") self._drawBarPanel(ref);
      else if (t === "heatmap") self._drawHeatmapPanel(ref);
      else if (t === "surface3d") self._drawSurface3DPanel(ref);
      else if (t === "wind3d") self._drawWind3DPanel(ref);
      else if (t === "curve3d") self._drawCurve3DPanel(ref);
      else if (t === "tensor3d") self._drawTensor3DPanel(ref);
      else self._drawXYPanel(ref);
    });
    this._updateStatsRibbon();
    this.updateToolbarState();
  };

  DynamicFigure.prototype._sizeCanvas = function (canvas, defaultH) {
    var rect = canvas.getBoundingClientRect();
    var w = Math.max(260, Math.floor(rect.width || 620));
    var h = Math.max(180, Math.floor(rect.height || defaultH || 300));
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  };

  DynamicFigure.prototype._drawXYPanel = function (ref) {
    var tc = themeColors();
    var sz = this._sizeCanvas(ref.canvas, 300);
    var ctx = sz.ctx, w = sz.w, h = sz.h;
    var data = this._prepareXYData(ref);
    var sp = ref.spec;
    var hasYCats = Array.isArray(sp.y_categories) && sp.y_categories.length > 0;
    var hasY2 = data.hasY2 || (sp.y2_scale != null && sp.y2_label);
    var pad = { l: hasYCats ? 132 : 64, r: hasY2 ? 64 : 18, t: 16, b: 42 };
    var pw = Math.max(60, w - pad.l - pad.r);
    var ph = Math.max(60, h - pad.t - pad.b);

    // Equal-aspect adjustment when requested (wind hodograph, 2D trajectories)
    var xMin = data.xMin, xMax = data.xMax, yMin = data.yMin, yMax = data.yMax;
    var y2Min = data.y2Min, y2Max = data.y2Max;
    if (sp.equal_aspect && !data.isLogX && !data.isLogY && !this.isZoomed()) {
      var xSpan = xMax - xMin, ySpan = yMax - yMin;
      var xScale = xSpan / pw, yScale = ySpan / ph;
      if (xScale > yScale) {
        var cy = 0.5 * (yMin + yMax);
        var halfY = 0.5 * xScale * ph;
        yMin = cy - halfY; yMax = cy + halfY;
      } else {
        var cx = 0.5 * (xMin + xMax);
        var halfX = 0.5 * yScale * pw;
        xMin = cx - halfX; xMax = cx + halfX;
      }
    }

    function toX(v) {
      var frac = data.isLogX
        ? (Math.log10(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))
        : (v - xMin) / (xMax - xMin);
      if (data.isRevX) frac = 1.0 - frac;
      return pad.l + frac * pw;
    }
    function toY(v) {
      var frac = data.isLogY
        ? (Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))
        : (v - yMin) / (yMax - yMin);
      return pad.t + ph - frac * ph;
    }
    function toY2(v) {
      if (sp.y2_scale != null && !data.hasY2) return toY(v / sp.y2_scale);
      var frac = data.isLogY2
        ? (Math.log10(v) - Math.log10(y2Min)) / (Math.log10(y2Max) - Math.log10(y2Min))
        : (v - y2Min) / (y2Max - y2Min);
      return pad.t + ph - frac * ph;
    }
    function fromX(px) {
      var frac = (px - pad.l) / pw;
      if (data.isRevX) frac = 1.0 - frac;
      return data.isLogX
        ? Math.pow(10, Math.log10(xMin) + frac * (Math.log10(xMax) - Math.log10(xMin)))
        : xMin + frac * (xMax - xMin);
    }
    function fromY(py) {
      var frac = (pad.t + ph - py) / ph;
      return data.isLogY
        ? Math.pow(10, Math.log10(yMin) + frac * (Math.log10(yMax) - Math.log10(yMin)))
        : yMin + frac * (yMax - yMin);
    }

    ref.geom = {
      type: "xy", pad: pad, pw: pw, ph: ph, w: w, h: h,
      xMin: xMin, xMax: xMax, yMin: yMin, yMax: yMax,
      y2Min: y2Min, y2Max: y2Max, hasY2: data.hasY2,
      isLogX: data.isLogX, isLogY: data.isLogY, isLogY2: data.isLogY2,
      isRevX: data.isRevX,
      toX: toX, toY: toY, toY2: toY2, fromX: fromX, fromY: fromY,
      series: data.series
    };

    // Background
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = tc.plotBg;
    ctx.fillRect(pad.l, pad.t, pw, ph);

    // Optional shaded X & Y reference bands (behind grid)
    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();
    (sp.x_bands || []).forEach(function (xb) {
      if (xb.x0 == null || xb.x1 == null) return;
      if (data.isLogX && (xb.x0 <= 0 || xb.x1 <= 0)) return;
      var p0 = toX(xb.x0), p1 = toX(xb.x1);
      var bx = Math.min(p0, p1), bw = Math.abs(p1 - p0);
      ctx.fillStyle = xb.color || "rgba(59,130,246,0.09)";
      ctx.fillRect(bx, pad.t, bw, ph);
      if (xb.label && bw > 18) {
        ctx.fillStyle = tc.muted;
        ctx.font = "600 9.5px Inter, sans-serif";
        ctx.textAlign = "center"; ctx.textBaseline = "top";
        ctx.fillText(xb.label, bx + bw / 2, pad.t + 4);
      }
    });
    (sp.y_bands || []).forEach(function (yb) {
      if (yb.y0 == null || yb.y1 == null) return;
      if (data.isLogY && (yb.y0 <= 0 || yb.y1 <= 0)) return;
      var p0 = toY(yb.y0), p1 = toY(yb.y1);
      var by = Math.min(p0, p1), bh = Math.abs(p1 - p0);
      ctx.fillStyle = yb.color || "rgba(14,165,233,0.11)";
      ctx.fillRect(pad.l, by, pw, bh);
      if (yb.label) {
        ctx.fillStyle = tc.muted;
        ctx.font = "600 9.5px Inter, sans-serif";
        ctx.textAlign = "right"; ctx.textBaseline = "top";
        ctx.fillText(yb.label, pad.l + pw - 5, by + 3);
      }
    });
    ctx.restore();

    // Grid & ticks
    var xTicks = niceTicks(xMin, xMax, Math.min(8, Math.floor(pw / 75)), data.isLogX);
    var yTicks = hasYCats ? sp.y_categories.map(function (_c, ci) { return ci; }) : niceTicks(yMin, yMax, Math.min(7, Math.floor(ph / 42)), data.isLogY);

    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = tc.muted;

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    xTicks.forEach(function (xt) {
      var px = toX(xt);
      if (px < pad.l - 1 || px > pad.l + pw + 1) return;
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
      ctx.fillText(fmtTick(xt, data.isLogX), px, pad.t + ph + 5);
    });

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    yTicks.forEach(function (yt, yi) {
      var py = toY(yt);
      if (py < pad.t - 1 || py > pad.t + ph + 1) return;
      ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
      if (hasYCats) {
        ctx.font = "600 10.5px Inter, sans-serif";
        ctx.fillStyle = tc.text;
        var clbl = String(sp.y_categories[yi] || "");
        if (clbl.length > 19) clbl = clbl.slice(0, 18) + "…";
        ctx.fillText(clbl, pad.l - 7, py);
      } else {
        ctx.fillText(fmtTick(yt, data.isLogY), pad.l - 6, py);
      }
    });

    // Optional Right Y2 Axis Ticks & Label
    if (hasY2) {
      var y2Ticks = data.hasY2
        ? niceTicks(y2Min, y2Max, Math.min(6, Math.floor(ph / 44)), data.isLogY2)
        : yTicks.map(function (t) { return t * sp.y2_scale; });
      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = tc.muted;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      y2Ticks.forEach(function (yt2) {
        var py = data.hasY2 ? toY2(yt2) : toY(yt2 / sp.y2_scale);
        if (py < pad.t - 1 || py > pad.t + ph + 1) return;
        ctx.fillText(fmtTick(yt2, data.hasY2 ? data.isLogY2 : data.isLogY), pad.l + pw + 6, py);
      });
      if (data.y2Label || sp.y2_label) {
        ctx.save();
        ctx.fillStyle = tc.text;
        ctx.font = "600 11px Inter, -apple-system, sans-serif";
        ctx.translate(w - 11, pad.t + ph / 2);
        ctx.rotate(Math.PI / 2);
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(data.y2Label || sp.y2_label, 0, 0);
        ctx.restore();
      }
    }

    // Plot border & zero crosshairs when origin inside
    ctx.strokeStyle = tc.axis;
    ctx.strokeRect(pad.l, pad.t, pw, ph);
    if (!data.isLogX && xMin < 0 && xMax > 0) {
      ctx.save(); ctx.strokeStyle = tc.axis; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(toX(0), pad.t); ctx.lineTo(toX(0), pad.t + ph); ctx.stroke();
      ctx.restore();
    }
    if (!data.isLogY && !hasYCats && yMin < 0 && yMax > 0) {
      ctx.save(); ctx.strokeStyle = tc.axis; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(pad.l, toY(0)); ctx.lineTo(pad.l + pw, toY(0)); ctx.stroke();
      ctx.restore();
    }

    // Axis labels
    ctx.fillStyle = tc.text;
    ctx.font = "600 11.5px Inter, -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(data.xLabel, pad.l + pw / 2, h - 4);
    if (!hasYCats) {
      ctx.save();
      ctx.translate(14, pad.t + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textBaseline = "top";
      ctx.fillText(data.yLabel, 0, 0);
      ctx.restore();
    }

    // Clip to plot area
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, pw, ph);
    ctx.clip();

    // Optional Swimlane Passband Boxes (e.g., chromatic_passbands sensor rows)
    if (Array.isArray(sp.swim_bands)) {
      var slotPx = hasYCats ? (ph / Math.max(1, sp.y_categories.length)) : 28;
      var boxH = Math.max(12, Math.min(28, slotPx * 0.56));
      sp.swim_bands.forEach(function (sb) {
        var bx0 = toX(sb.x0), bx1 = toX(sb.x1);
        var by = toY(sb.y_idx) - boxH / 2;
        var col = adaptColor(sb.color || "#3b82f6", tc.dark);
        ctx.save();
        ctx.fillStyle = col;
        ctx.globalAlpha = 0.22;
        ctx.fillRect(Math.min(bx0, bx1), by, Math.abs(bx1 - bx0), boxH);
        ctx.globalAlpha = 0.85;
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.4;
        ctx.strokeRect(Math.min(bx0, bx1), by, Math.abs(bx1 - bx0), boxH);
        if (sb.note) {
          ctx.fillStyle = tc.muted;
          ctx.font = "500 9.5px ui-monospace, monospace";
          ctx.textBaseline = "middle";
          var rightEnd = Math.max(bx0, bx1);
          var leftEnd = Math.min(bx0, bx1);
          if (rightEnd + 110 < pad.l + pw) {
            ctx.textAlign = "left";
            ctx.fillText(sb.note, rightEnd + 6, toY(sb.y_idx));
          } else {
            ctx.textAlign = "right";
            ctx.fillText(sb.note, leftEnd - 6, toY(sb.y_idx));
          }
        }
        ctx.restore();
      });
    }

    // Optional Reference Circles (e.g. 1 λ/D Airy circle or polar speed rings)
    if (!this.psdMode && Array.isArray(sp.circles) && !data.isLogX && !data.isLogY) {
      sp.circles.forEach(function (c) {
        if (!(c.r > 0)) return;
        var cpx = toX(c.cx || 0), cpy = toY(c.cy || 0);
        var rx = Math.abs(toX((c.cx || 0) + c.r) - cpx);
        var ry = Math.abs(toY((c.cy || 0) + c.r) - cpy);
        ctx.save();
        ctx.strokeStyle = adaptColor(c.color || tc.muted, tc.dark);
        ctx.lineWidth = 1.15;
        ctx.globalAlpha = 0.65;
        if (c.dash !== "solid") ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.ellipse(cpx, cpy, rx, ry, 0, 0, Math.PI * 2);
        ctx.stroke();
        if (c.label) {
          ctx.fillStyle = adaptColor(c.color || tc.muted, tc.dark);
          ctx.font = "italic 10px Inter, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText(c.label, cpx, cpy + ry + 3);
        }
        ctx.restore();
      });
    }

    // Optional reference vlines & hlines (skipped in PSD mode)
    if (!this.psdMode) {
      (sp.vlines || []).forEach(function (vl) {
        if (vl.x == null || (data.isLogX && vl.x <= 0)) return;
        var px = toX(vl.x);
        if (px < pad.l || px > pad.l + pw) return;
        ctx.save();
        var vcol = adaptColor(vl.color || tc.pin, tc.dark);
        ctx.strokeStyle = vcol;
        ctx.lineWidth = 1.25;
        ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
        if (vl.label) {
          ctx.fillStyle = vcol;
          ctx.font = "600 10px Inter, sans-serif";
          ctx.textAlign = px > pad.l + pw - 80 ? "right" : "left";
          ctx.textBaseline = "top";
          ctx.fillText(vl.label, px > pad.l + pw - 80 ? px - 4 : px + 4, pad.t + 4);
        }
        ctx.restore();
      });
      (sp.hlines || []).forEach(function (hl) {
        if (hl.y == null || (data.isLogY && hl.y <= 0)) return;
        var py = toY(hl.y);
        if (py < pad.t || py > pad.t + ph) return;
        ctx.save();
        var hcol = adaptColor(hl.color || tc.muted, tc.dark);
        ctx.strokeStyle = hcol;
        ctx.lineWidth = 1.15;
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
        if (hl.label) {
          ctx.fillStyle = hcol;
          ctx.font = "600 10px Inter, sans-serif";
          ctx.textAlign = "right";
          ctx.textBaseline = "bottom";
          ctx.fillText(hl.label, pad.l + pw - 5, py - 3);
        }
        ctx.restore();
      });
    }

    // Draw series
    var hovLeg = this.hoverLegend;
    data.series.forEach(function (s) {
      if (s.hidden || !s.x.length) return;
      var dim = hovLeg && hovLeg !== s.name;
      var hi = hovLeg && hovLeg === s.name;
      var sToY = s.yAxis === 2 ? toY2 : toY;
      var sLogY = s.yAxis === 2 ? data.isLogY2 : data.isLogY;
      ctx.save();
      ctx.globalAlpha = dim ? 0.18 : 1.0;
      ctx.strokeStyle = s.color;
      ctx.fillStyle = s.color;
      ctx.lineWidth = hi ? (s.width + 1.4) : s.width;
      if (s.dash === "dashed") ctx.setLineDash([7, 4]);
      else if (s.dash === "dotted") ctx.setLineDash([2, 3]);
      else if (s.dash === "dashdot") ctx.setLineDash([8, 3, 2, 3]);

      // Optional origin vectors (wind hodograph / windlayers)
      if (sp.vectors_from_origin && !data.isLogX && !sLogY) {
        var ox = toX(0), oy = sToY(0);
        for (var k = 0; k < Math.min(s.x.length, s.y.length); k++) {
          var xv = s.x[k], yv = s.y[k];
          if (xv == null || yv == null || !isFinite(xv) || !isFinite(yv)) continue;
          var px = toX(xv), py = sToY(yv);
          ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(px, py); ctx.stroke();
          // Arrowhead
          var ang = Math.atan2(py - oy, px - ox);
          var al = 7;
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(px - al * Math.cos(ang - 0.4), py - al * Math.sin(ang - 0.4));
          ctx.lineTo(px - al * Math.cos(ang + 0.4), py - al * Math.sin(ang + 0.4));
          ctx.closePath();
          ctx.fill();
        }
      } else if (!s.marker_only && (sp.type !== "scatter" || s.connect)) {
        // Continuous path with gap handling
        ctx.beginPath();
        var started = false;
        var firstPx = null, lastPx = null;
        for (var k = 0; k < Math.min(s.x.length, s.y.length); k++) {
          var xv = s.x[k], yv = s.y[k];
          if (xv == null || yv == null || !isFinite(xv) || !isFinite(yv) || (data.isLogX && xv <= 0) || (sLogY && yv <= 0)) {
            started = false;
            continue;
          }
          var px = toX(xv), py = sToY(yv);
          if (!started) { ctx.moveTo(px, py); started = true; if (firstPx === null) firstPx = px; }
          else ctx.lineTo(px, py);
          lastPx = px;
        }
        ctx.stroke();

        if (s.fill && firstPx !== null && lastPx !== null) {
          ctx.save();
          ctx.lineTo(lastPx, pad.t + ph);
          ctx.lineTo(firstPx, pad.t + ph);
          ctx.closePath();
          ctx.globalAlpha = dim ? 0.04 : 0.14;
          ctx.fill();
          ctx.restore();
        }
      }

      // Draw markers if scatter or points=true or marker_only
      if ((s.points || s.marker_only) && s.x.length <= 400) {
        ctx.setLineDash([]);
        var baseRad = hi ? 4.8 : (sp.type === "scatter" ? 4.2 : 3.2);
        for (var k = 0; k < Math.min(s.x.length, s.y.length); k++) {
          var xv = s.x[k], yv = s.y[k];
          if (xv == null || yv == null || !isFinite(xv) || !isFinite(yv) || (data.isLogX && xv <= 0) || (sLogY && yv <= 0)) continue;
          var px = toX(xv), py = sToY(yv);
          var rad = (s.marker_sizes && s.marker_sizes[k] > 0) ? s.marker_sizes[k] : baseRad;
          ctx.beginPath();
          if (s.shape === "diamond") {
            ctx.moveTo(px, py - rad);
            ctx.lineTo(px + rad, py);
            ctx.lineTo(px, py + rad);
            ctx.lineTo(px - rad, py);
            ctx.closePath();
          } else {
            ctx.arc(px, py, rad, 0, Math.PI * 2);
          }
          ctx.fill();
          if (s.marker_sizes) {
            ctx.strokeStyle = tc.bg;
            ctx.lineWidth = 1.2;
            ctx.stroke();
          }
          if (s.labels && s.labels[k] && s.x.length <= 16) {
            ctx.font = "600 9.5px ui-monospace, monospace";
            ctx.textAlign = "left";
            ctx.textBaseline = "bottom";
            ctx.fillText(String(s.labels[k]), px + rad + 3, py - 2);
          }
        }
      }
      ctx.restore();
    });

    // Pinned reference crosshair
    if (this.pinnedX != null && !this.psdMode && sp.type !== "scatter" && !(data.isLogX && this.pinnedX <= 0)) {
      var pinPx = toX(this.pinnedX);
      if (pinPx >= pad.l && pinPx <= pad.l + pw) {
        ctx.save();
        ctx.strokeStyle = tc.pin;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(pinPx, pad.t); ctx.lineTo(pinPx, pad.t + ph); ctx.stroke();
        ctx.fillStyle = tc.pin;
        ctx.font = "700 10px ui-monospace, monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText("PIN " + fmtNum(this.pinnedX, 3), pinPx + 4, pad.t + 4);
        ctx.restore();
      }
    }

    // Hover highlight: 2D snapped halo for scatter/trajectories, vertical crosshair for line
    if (sp.type === "scatter") {
      if (this.hover2D && this.hover2D.panelIdx === ref.idx) {
        var h2 = this.hover2D;
        var hpx2 = toX(h2.x), hpy2 = (h2.yAxis === 2 ? toY2 : toY)(h2.y);
        ctx.save();
        ctx.strokeStyle = tc.accent;
        ctx.lineWidth = 2.0;
        ctx.beginPath(); ctx.arc(hpx2, hpy2, 7.5, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }
    } else if (this.hoverX != null && !(data.isLogX && this.hoverX <= 0)) {
      var hPx = toX(this.hoverX);
      if (hPx >= pad.l && hPx <= pad.l + pw) {
        ctx.save();
        ctx.strokeStyle = tc.cross;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(hPx, pad.t); ctx.lineTo(hPx, pad.t + ph); ctx.stroke();
        data.series.forEach(function (s) {
          if (s.hidden || !s.x.length) return;
          var ni = nearestIndex(s.x, this.hoverX);
          if (ni < 0) return;
          var xv = s.x[ni], yv = s.y[ni];
          var sLogY = s.yAxis === 2 ? data.isLogY2 : data.isLogY;
          if (yv == null || !isFinite(yv) || (data.isLogX && xv <= 0) || (sLogY && yv <= 0)) return;
          var dpx = toX(xv), dpy = (s.yAxis === 2 ? toY2 : toY)(yv);
          if (Math.abs(dpx - hPx) > 28) return;
          ctx.setLineDash([]);
          ctx.fillStyle = s.color;
          ctx.strokeStyle = tc.bg;
          ctx.lineWidth = 1.8;
          ctx.beginPath(); ctx.arc(dpx, dpy, 4.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        }, this);
        ctx.restore();
      }
    }

    // Active drag zoom selection rectangle
    if (ref.drag && ref.drag.kind === "zoom") {
      var x0 = Math.min(ref.drag.x0, ref.drag.x1);
      var x1 = Math.max(ref.drag.x0, ref.drag.x1);
      var y0 = ref.drag.box2d ? Math.min(ref.drag.y0, ref.drag.y1) : pad.t;
      var y1 = ref.drag.box2d ? Math.max(ref.drag.y0, ref.drag.y1) : (pad.t + ph);
      ctx.fillStyle = tc.brushFill;
      ctx.strokeStyle = tc.brushStroke;
      ctx.lineWidth = 1.3;
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    }

    // 2-Point Scientific Delta Caliper overlay
    if (this.caliper && this.caliper.panelIdx === ref.idx && this.caliper.p1) {
      this._drawCaliper(ctx, ref.geom, this.caliper, tc);
    }

    ctx.restore();
  };

  DynamicFigure.prototype._drawCaliper = function (ctx, g, cal, tc) {
    var p1 = cal.p1, p2 = cal.p2;
    if ((g.isLogX && p1.x <= 0) || (g.isLogY && p1.y <= 0)) return;
    var x1 = g.toX(p1.x), y1 = g.toY(p1.y);
    ctx.save();
    ctx.fillStyle = tc.caliper;
    ctx.strokeStyle = tc.caliper;
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.arc(x1, y1, 5, 0, Math.PI * 2); ctx.fill();

    if (p2 && !((g.isLogX && p2.x <= 0) || (g.isLogY && p2.y <= 0))) {
      var x2 = g.toX(p2.x), y2 = g.toY(p2.y);
      // Right-angle projection guide + diagonal
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(x1, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      ctx.beginPath(); ctx.arc(x2, y2, 5, 0, Math.PI * 2); ctx.fill();

      var dx = p2.x - p1.x;
      var dy = p2.y - p1.y;
      var lines = [
        "Δx = " + fmtNum(dx, 3) + "   Δy = " + fmtNum(dy, 3)
      ];
      if (Math.abs(p1.y) > 1e-12) {
        var pct = (dy / Math.abs(p1.y)) * 100;
        lines.push((pct >= 0 ? "+" : "") + pct.toFixed(1) + "%  (×" + fmtNum(p2.y / p1.y, 3) + ")");
      }
      if (Math.abs(dx) > 1e-12) {
        var slp = "m = " + fmtNum(dy / dx, 3);
        if (p1.x > 0 && p2.x > 0 && p1.y > 0 && p2.y > 0 && Math.abs(Math.log(p2.x / p1.x)) > 1e-9) {
          var alpha = Math.log(p2.y / p1.y) / Math.log(p2.x / p1.x);
          slp += "   α = " + alpha.toFixed(2);
        }
        lines.push(slp);
      }

      // Draw callout pill near midpoint
      ctx.font = "600 10.5px ui-monospace, monospace";
      var boxW = 0;
      lines.forEach(function (ln) { boxW = Math.max(boxW, ctx.measureText(ln).width); });
      boxW += 16;
      var boxH = lines.length * 14 + 10;
      var bx = Math.min(g.pad.l + g.pw - boxW - 4, Math.max(g.pad.l + 4, 0.5 * (x1 + x2) - boxW / 2));
      var by = Math.min(g.pad.t + g.ph - boxH - 4, Math.max(g.pad.t + 4, Math.min(y1, y2) - boxH - 8));
      ctx.fillStyle = tc.dark ? "rgba(15,23,42,0.92)" : "rgba(255,255,255,0.94)";
      ctx.strokeStyle = tc.caliper;
      ctx.lineWidth = 1.3;
      ctx.fillRect(bx, by, boxW, boxH);
      ctx.strokeRect(bx, by, boxW, boxH);
      ctx.fillStyle = tc.text;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      lines.forEach(function (ln, li) {
        ctx.fillText(ln, bx + 8, by + 5 + li * 14);
      });
    }
    ctx.restore();
  };

  DynamicFigure.prototype._drawBarPanel = function (ref) {
    var tc = themeColors();
    var sp = ref.spec;
    var sz = this._sizeCanvas(ref.canvas, 300);
    var ctx = sz.ctx, w = sz.w, h = sz.h;
    var cats = (sp.categories || []).slice();
    var rawSeries = (sp.series || []).map(function (s, i) {
      return {
        name: s.name || ("Series " + (i + 1)),
        color: adaptColor(s.color || tc.palette[i % tc.palette.length], tc.dark),
        colors: s.colors || null,
        marker_only: !!s.marker_only,
        values: (s.values || []).slice(),
        hidden: this.isSeriesHidden(s.name || ("Series " + (i + 1)))
      };
    }, this);
    var visSeries = rawSeries.filter(function (s) { return !s.hidden; });
    var barSeries = visSeries.filter(function (s) { return !s.marker_only; });
    if (!barSeries.length) barSeries = visSeries;

    // Optional category sorting by primary visible series
    var order = cats.map(function (_c, i) { return i; });
    if (this.barSort !== "orig" && visSeries.length) {
      var refVals = visSeries[0].values;
      order.sort(function (a, b) {
        var va = Number(refVals[a]) || 0, vb = Number(refVals[b]) || 0;
        return this.barSort === "desc" ? (vb - va) : (va - vb);
      }.bind(this));
    }
    var sortedCats = order.map(function (i) { return cats[i]; });
    var isHoriz = !!sp.horizontal;
    var isLog = this.logY != null ? this.logY : !!sp.log_y;

    var vMin = 0, vMax = 0, hasPos = false;
    if (isLog) vMin = Infinity;
    visSeries.forEach(function (s) {
      order.forEach(function (idx) {
        var v = s.values[idx];
        if (v == null || !isFinite(v)) return;
        if (v > 0) hasPos = true;
        if (isLog && v <= 0) return;
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      });
    });
    if (sp.ref_line && Array.isArray(sp.ref_line.values)) {
      sp.ref_line.values.forEach(function (v) {
        if (v == null || !isFinite(v) || (isLog && v <= 0)) return;
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      });
    }
    if (isLog && !hasPos) isLog = false;
    if (isLog) {
      vMin = Math.pow(10, Math.floor(Math.log10(Math.max(vMin, 1e-12))));
      vMax = Math.pow(10, Math.ceil(Math.log10(Math.max(vMax, vMin * 10))));
    } else {
      if (vMax <= vMin) vMax = vMin + 1;
      vMax *= 1.12;
      if (vMin < 0) vMin *= 1.12;
    }

    var hasY2Scale = !isHoriz && sp.y2_scale != null && sp.y2_label;
    var pad = isHoriz ? { l: 145, r: 24, t: 16, b: 38 } : { l: 64, r: hasY2Scale ? 60 : 18, t: 16, b: 64 };
    var pw = Math.max(60, w - pad.l - pad.r);
    var ph = Math.max(60, h - pad.t - pad.b);

    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = tc.plotBg;
    ctx.fillRect(pad.l, pad.t, pw, ph);

    var nCat = Math.max(1, sortedCats.length);
    var nSer = Math.max(1, barSeries.length);
    var bars = [];
    var hovLeg = this.hoverLegend;

    if (isHoriz) {
      var ticks = niceTicks(vMin, vMax, Math.min(7, Math.floor(pw / 80)), isLog);
      var toValX = function (v) {
        var f = isLog ? (Math.log10(Math.max(v, vMin)) - Math.log10(vMin)) / (Math.log10(vMax) - Math.log10(vMin))
          : (v - vMin) / (vMax - vMin);
        return pad.l + f * pw;
      };
      ctx.strokeStyle = tc.grid; ctx.fillStyle = tc.muted;
      ctx.font = "11px ui-monospace, monospace"; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ticks.forEach(function (tk) {
        var px = toValX(tk);
        ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
        ctx.fillText(fmtTick(tk, isLog), px, pad.t + ph + 5);
      });
      var slotH = ph / nCat;
      var barH = Math.max(4, Math.min(26, (slotH * 0.76) / nSer));
      var baseX = toValX(isLog ? vMin : Math.max(0, vMin));
      sortedCats.forEach(function (cat, ci) {
        var cy = pad.t + (ci + 0.5) * slotH;
        ctx.fillStyle = tc.text;
        ctx.font = "11px Inter, sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        var lbl = String(cat).length > 21 ? String(cat).slice(0, 20) + "…" : String(cat);
        ctx.fillText(lbl, pad.l - 7, cy);

        var startY = cy - (barH * nSer) / 2;
        barSeries.forEach(function (s, si) {
          var origIdx = order[ci];
          var v = s.values[origIdx];
          if (v == null || !isFinite(v) || (isLog && v <= 0)) return;
          var vx = toValX(v);
          var x0 = Math.min(baseX, vx), bw = Math.max(2, Math.abs(vx - baseX));
          var y0 = startY + si * barH;
          var bcol = (s.colors && s.colors[origIdx]) ? adaptColor(s.colors[origIdx], tc.dark) : s.color;
          ctx.save();
          ctx.globalAlpha = (hovLeg && hovLeg !== s.name) ? 0.2 : 0.92;
          ctx.fillStyle = bcol;
          ctx.fillRect(x0, y0, bw, barH - 1.5);
          ctx.restore();
          bars.push({ x: x0, y: y0, w: bw, h: barH - 1.5, cat: cat, series: s.name, color: bcol, value: v });
        });
      });
      ctx.fillStyle = tc.text; ctx.font = "600 11.5px Inter, sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      ctx.fillText(sp.y_label || sp.x_label || "", pad.l + pw / 2, h - 4);
    } else {
      var ticksV = niceTicks(vMin, vMax, Math.min(6, Math.floor(ph / 42)), isLog);
      var toValY = function (v) {
        var f = isLog ? (Math.log10(Math.max(v, vMin)) - Math.log10(vMin)) / (Math.log10(vMax) - Math.log10(vMin))
          : (v - vMin) / (vMax - vMin);
        return pad.t + ph - f * ph;
      };
      ctx.strokeStyle = tc.grid; ctx.fillStyle = tc.muted;
      ctx.font = "11px ui-monospace, monospace"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ticksV.forEach(function (tk) {
        var py = toValY(tk);
        ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
        ctx.fillText(fmtTick(tk, isLog), pad.l - 6, py);
      });
      if (hasY2Scale) {
        ctx.textAlign = "left";
        ticksV.forEach(function (tk) {
          var py = toValY(tk);
          ctx.fillText(fmtTick(tk * sp.y2_scale, isLog), pad.l + pw + 6, py);
        });
        ctx.save();
        ctx.fillStyle = tc.text; ctx.font = "600 11px Inter, sans-serif";
        ctx.translate(w - 11, pad.t + ph / 2); ctx.rotate(Math.PI / 2);
        ctx.textAlign = "center"; ctx.textBaseline = "top";
        ctx.fillText(sp.y2_label, 0, 0);
        ctx.restore();
      }
      var slotW = pw / nCat;
      var barW = Math.max(4, Math.min(34, (slotW * 0.76) / nSer));
      var baseY = toValY(isLog ? vMin : Math.max(0, vMin));
      var tilt = nCat > 6 || sortedCats.some(function (c) { return String(c).length > 10; });

      sortedCats.forEach(function (cat, ci) {
        var cx = pad.l + (ci + 0.5) * slotW;
        ctx.save();
        ctx.fillStyle = tc.muted;
        ctx.font = "10.5px Inter, sans-serif";
        var lbl = String(cat).length > 16 ? String(cat).slice(0, 15) + "…" : String(cat);
        if (tilt) {
          ctx.translate(cx, pad.t + ph + 7);
          ctx.rotate(-0.45);
          ctx.textAlign = "right"; ctx.textBaseline = "top";
          ctx.fillText(lbl, 0, 0);
        } else {
          ctx.textAlign = "center"; ctx.textBaseline = "top";
          ctx.fillText(lbl, cx, pad.t + ph + 6);
        }
        ctx.restore();

        var startX = cx - (barW * nSer) / 2;
        var origIdx = order[ci];
        barSeries.forEach(function (s, si) {
          var v = s.values[origIdx];
          if (v == null || !isFinite(v) || (isLog && v <= 0)) return;
          var vy = toValY(v);
          var y0 = Math.min(baseY, vy), bh = Math.max(2, Math.abs(baseY - vy));
          var x0 = startX + si * barW;
          var bcol = (s.colors && s.colors[origIdx]) ? adaptColor(s.colors[origIdx], tc.dark) : s.color;
          ctx.save();
          ctx.globalAlpha = (hovLeg && hovLeg !== s.name) ? 0.2 : 0.92;
          ctx.fillStyle = bcol;
          ctx.fillRect(x0, y0, barW - 1.5, bh);
          ctx.restore();
          bars.push({ x: x0, y: y0, w: barW - 1.5, h: bh, cat: cat, series: s.name, color: bcol, value: v });
        });
        // Optional marker-only overlay series (e.g., Coma circles over Astigmatism bars)
        var mkSeries = visSeries.filter(function (s) { return s.marker_only; });
        mkSeries.forEach(function (s, mi) {
          var v = s.values[origIdx];
          if (v == null || !isFinite(v) || (isLog && v <= 0)) return;
          var vy = toValY(v);
          var mx = startX + (Math.min(mi, nSer - 1) + 0.5) * barW;
          ctx.save();
          ctx.fillStyle = tc.bg;
          ctx.strokeStyle = s.color;
          ctx.lineWidth = 2.0;
          ctx.beginPath(); ctx.arc(mx, vy, 4.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
          ctx.restore();
          bars.push({ x: mx - 6, y: vy - 6, w: 12, h: 12, cat: cat, series: s.name, color: s.color, value: v });
        });
      });

      // Optional overlay reference line across categories (e.g. 1 λ/D diffraction limit)
      if (sp.ref_line && Array.isArray(sp.ref_line.values) && !this.isSeriesHidden(sp.ref_line.name || "Ref")) {
        var rl = sp.ref_line;
        var rcol = adaptColor(rl.color || "#2563eb", tc.dark);
        ctx.save();
        ctx.strokeStyle = rcol;
        ctx.fillStyle = rcol;
        ctx.lineWidth = 2.0;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        var rStarted = false;
        sortedCats.forEach(function (cat, ci) {
          var v = rl.values[order[ci]];
          if (v == null || !isFinite(v) || (isLog && v <= 0)) { rStarted = false; return; }
          var rx = pad.l + (ci + 0.5) * slotW, ry = toValY(v);
          if (!rStarted) { ctx.moveTo(rx, ry); rStarted = true; } else ctx.lineTo(rx, ry);
        });
        ctx.stroke();
        ctx.setLineDash([]);
        sortedCats.forEach(function (cat, ci) {
          var v = rl.values[order[ci]];
          if (v == null || !isFinite(v) || (isLog && v <= 0)) return;
          var rx = pad.l + (ci + 0.5) * slotW, ry = toValY(v);
          ctx.beginPath(); ctx.arc(rx, ry, 3.8, 0, Math.PI * 2); ctx.fill();
          bars.push({ x: rx - 6, y: ry - 6, w: 12, h: 12, cat: cat, series: rl.name || "Ref", color: rcol, value: v });
        });
        ctx.restore();
      }

      ctx.save();
      ctx.fillStyle = tc.text; ctx.font = "600 11.5px Inter, sans-serif";
      ctx.translate(14, pad.t + ph / 2); ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(sp.y_label || "", 0, 0);
      ctx.restore();
    }

    ctx.strokeStyle = tc.axis;
    ctx.strokeRect(pad.l, pad.t, pw, ph);
    ref.geom = { type: "bar", pad: pad, pw: pw, ph: ph, bars: bars, series: visSeries, cats: sortedCats };
  };

  DynamicFigure.prototype._drawHeatmapPanel = function (ref) {
    var tc = themeColors();
    var sp = ref.spec;
    var sz = this._sizeCanvas(ref.canvas, 310);
    var ctx = sz.ctx, w = sz.w, h = sz.h;
    var xs = sp.x_vals || [];
    var ys = sp.y_vals || [];
    var z = sp.z || [];
    var nx = xs.length, ny = ys.length;
    if (!nx || !ny) return;

    var cmapName = this.cmap || sp.cmap || "viridis";
    var isLogZ = this.logZ != null ? this.logZ : !!sp.log_z;
    var zMin = Infinity, zMax = -Infinity, posMin = Infinity;
    for (var j = 0; j < ny; j++) {
      for (var i = 0; i < nx; i++) {
        var v = z[j] ? z[j][i] : null;
        if (v != null && isFinite(v)) {
          if (v < zMin) zMin = v;
          if (v > zMax) zMax = v;
          if (v > 0 && v < posMin) posMin = v;
        }
      }
    }
    if (!isFinite(zMin) || zMax <= zMin) { zMin = 0; zMax = 1; }
    if (isLogZ && (!isFinite(posMin) || zMax <= 0)) isLogZ = false;
    var zFloor = isLogZ ? Math.max(posMin, sp.z_min_log || 1e-6) : zMin;
    var logLo = isLogZ ? Math.log10(zFloor) : 0;
    var logHi = isLogZ ? Math.log10(Math.max(zMax, zFloor * 1.1)) : 1;
    function mapNorm(v) {
      if (isLogZ) {
        return (Math.log10(Math.max(v, zFloor)) - logLo) / Math.max(1e-12, logHi - logLo);
      }
      return (v - zMin) / Math.max(1e-12, zMax - zMin);
    }

    var pad = { l: 58, r: 66, t: 16, b: 42 };
    var pw = Math.max(80, w - pad.l - pad.r);
    var ph = Math.max(80, h - pad.t - pad.b);
    var cw = pw / nx, ch = ph / ny;

    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    for (var j = 0; j < ny; j++) {
      for (var i = 0; i < nx; i++) {
        var v = z[j] ? z[j][i] : null;
        var py = pad.t + (ny - 1 - j) * ch;
        var px = pad.l + i * cw;
        if (v == null || !isFinite(v)) {
          ctx.fillStyle = tc.plotBg;
        } else {
          ctx.fillStyle = sampleCmap(cmapName, mapNorm(v));
        }
        ctx.fillRect(px, py, Math.ceil(cw + 0.4), Math.ceil(ch + 0.4));
      }
    }

    // Optional saturation boundary contour (e.g. ADC ψ=90° limit)
    if (Array.isArray(sp.sat_mask) && sp.sat_mask.length === ny) {
      ctx.save();
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2.0;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      for (var j = 0; j < ny; j++) {
        for (var i = 0; i < nx; i++) {
          var s0 = sp.sat_mask[j] ? sp.sat_mask[j][i] : 0;
          if (j + 1 < ny) {
            var sUp = sp.sat_mask[j + 1] ? sp.sat_mask[j + 1][i] : 0;
            if (!!s0 !== !!sUp) {
              var ey = pad.t + (ny - 1 - j) * ch;
              ctx.moveTo(pad.l + i * cw, ey);
              ctx.lineTo(pad.l + (i + 1) * cw, ey);
            }
          }
          if (i + 1 < nx) {
            var sRt = sp.sat_mask[j] ? sp.sat_mask[j][i + 1] : 0;
            if (!!s0 !== !!sRt) {
              var ex = pad.l + (i + 1) * cw;
              var ey0 = pad.t + (ny - 1 - j) * ch;
              ctx.moveTo(ex, ey0);
              ctx.lineTo(ex, ey0 + ch);
            }
          }
        }
      }
      ctx.stroke();
      ctx.restore();
    }

    // Colorbar
    var cbX = pad.l + pw + 12, cbW = 12;
    for (var s = 0; s < ph; s++) {
      var t = 1 - s / Math.max(1, ph - 1);
      ctx.fillStyle = sampleCmap(cmapName, t);
      ctx.fillRect(cbX, pad.t + s, cbW, 1.5);
    }
    ctx.strokeStyle = tc.axis;
    ctx.strokeRect(cbX, pad.t, cbW, ph);
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    ctx.fillStyle = tc.muted;
    ctx.font = "10.5px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    if (isLogZ) {
      var cbTicks = niceTicks(zFloor, zMax, 5, true);
      cbTicks.forEach(function (tk) {
        var tn = mapNorm(tk);
        if (tn < -0.02 || tn > 1.02) return;
        ctx.fillText(fmtTick(tk, true), cbX + cbW + 4, pad.t + (1 - tn) * ph);
      });
    } else {
      ctx.fillText(fmtTick(zMax, false), cbX + cbW + 4, pad.t + 5);
      ctx.fillText(fmtTick(0.5 * (zMin + zMax), false), cbX + cbW + 4, pad.t + ph / 2);
      ctx.fillText(fmtTick(zMin, false), cbX + cbW + 4, pad.t + ph - 5);
    }

    // X & Y ticks
    var xStep = Math.max(1, Math.floor(nx / 6));
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (var i = 0; i < nx; i += xStep) {
      var px = pad.l + (i + 0.5) * cw;
      ctx.fillText(fmtTick(xs[i], false), px, pad.t + ph + 5);
    }
    var yStep = Math.max(1, Math.floor(ny / 5));
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (var j = 0; j < ny; j += yStep) {
      var py = pad.t + (ny - 1 - j + 0.5) * ch;
      ctx.fillText(fmtTick(ys[j], false), pad.l - 6, py);
    }

    // Axis labels
    ctx.fillStyle = tc.text; ctx.font = "600 11.5px Inter, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText(sp.x_label || "X", pad.l + pw / 2, h - 4);
    ctx.save();
    ctx.translate(13, pad.t + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "top"; ctx.fillText(sp.y_label || "Y", 0, 0);
    ctx.restore();

    // Pinned cell crosshair + 1D slices
    var sel = this.hmSelection[ref.idx];
    if (sel) {
      var sx = pad.l + (sel.ix + 0.5) * cw;
      var sy = pad.t + (ny - 1 - sel.iy + 0.5) * ch;
      ctx.save();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(sx, pad.t); ctx.lineTo(sx, pad.t + ph);
      ctx.moveTo(pad.l, sy); ctx.lineTo(pad.l + pw, sy);
      ctx.stroke();
      ctx.restore();
      this._drawHeatmapSlices(ref, sel, isLogZ ? zFloor : zMin, zMax, tc, isLogZ);
    }

    ref.geom = {
      type: "heatmap", pad: pad, pw: pw, ph: ph, cw: cw, ch: ch,
      nx: nx, ny: ny, xs: xs, ys: ys, z: z, zMin: zMin, zMax: zMax, isLogZ: isLogZ
    };
  };

  DynamicFigure.prototype._drawHeatmapSlices = function (ref, sel, zMin, zMax, tc, isLogZ) {
    if (!ref.sliceCanvas || !ref.sliceWrap) return;
    ref.sliceWrap.classList.remove("hidden");
    var sp = ref.spec;
    var xs = sp.x_vals, ys = sp.y_vals, z = sp.z;
    var sz = this._sizeCanvas(ref.sliceCanvas, 120);
    var ctx = sz.ctx, w = sz.w, h = sz.h;
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    var logLo = isLogZ ? Math.log10(Math.max(zMin, 1e-6)) : 0;
    var logHi = isLogZ ? Math.log10(Math.max(zMax, Math.max(zMin, 1e-6) * 1.1)) : 1;
    function mapY(v, y0, ph) {
      var f = isLogZ
        ? (Math.log10(Math.max(v, Math.max(zMin, 1e-6))) - logLo) / Math.max(1e-12, logHi - logLo)
        : (v - zMin) / Math.max(1e-12, zMax - zMin);
      return y0 + ph - Math.max(0, Math.min(1, f)) * ph;
    }

    var half = Math.floor((w - 24) / 2);
    var boxes = [
      {
        x0: 46, y0: 18, pw: half - 54, ph: h - 42,
        vals: z[sel.iy] || [], coords: xs, pin: sel.ix,
        title: "Horizontal slice @ " + (sp.y_label || "Y") + " = " + fmtNum(ys[sel.iy], 3) + (isLogZ ? " (log)" : ""),
        color: tc.palette[0]
      },
      {
        x0: half + 54, y0: 18, pw: half - 54, ph: h - 42,
        vals: ys.map(function (_y, j) { return z[j] ? z[j][sel.ix] : null; }),
        coords: ys, pin: sel.iy,
        title: "Vertical slice @ " + (sp.x_label || "X") + " = " + fmtNum(xs[sel.ix], 3) + (isLogZ ? " (log)" : ""),
        color: tc.palette[1]
      }
    ];

    boxes.forEach(function (b) {
      if (b.pw < 40) return;
      ctx.fillStyle = tc.plotBg;
      ctx.fillRect(b.x0, b.y0, b.pw, b.ph);
      ctx.strokeStyle = tc.axis;
      ctx.strokeRect(b.x0, b.y0, b.pw, b.ph);
      ctx.fillStyle = tc.text;
      ctx.font = "600 10px Inter, sans-serif";
      ctx.textAlign = "left"; ctx.textBaseline = "top";
      ctx.fillText(b.title, b.x0, 3);

      ctx.strokeStyle = b.color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      var started = false;
      var n = b.vals.length;
      for (var i = 0; i < n; i++) {
        var v = b.vals[i];
        if (v == null || !isFinite(v) || (isLogZ && v <= 0)) { started = false; continue; }
        var px = b.x0 + (n > 1 ? (i / (n - 1)) : 0.5) * b.pw;
        var py = mapY(v, b.y0, b.ph);
        if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Highlight pinned point
      var pv = b.vals[b.pin];
      if (pv != null && isFinite(pv) && !(isLogZ && pv <= 0)) {
        var ppx = b.x0 + (n > 1 ? (b.pin / (n - 1)) : 0.5) * b.pw;
        var ppy = mapY(pv, b.y0, b.ph);
        ctx.fillStyle = tc.pin;
        ctx.beginPath(); ctx.arc(ppx, ppy, 3.8, 0, Math.PI * 2); ctx.fill();
      }
      ctx.fillStyle = tc.muted; ctx.font = "9.5px ui-monospace, monospace";
      ctx.textAlign = "right"; ctx.textBaseline = "top";
      ctx.fillText(fmtTick(zMax, !!isLogZ), b.x0 - 4, b.y0);
      ctx.textBaseline = "bottom";
      ctx.fillText(fmtTick(zMin, !!isLogZ), b.x0 - 4, b.y0 + b.ph);
    });
  };

  /* =========================================================================
   * Pure-Canvas Interactive 3D Renderers (surface3d, wind3d, curve3d, tensor3d)
   * ========================================================================= */

  DynamicFigure.prototype._project3D = function (nx, ny, nz, cx, cy, scale) {
    var yaw = this.cam3d.yaw;
    var pitch = this.cam3d.pitch;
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
  };

  DynamicFigure.prototype._draw3DBox = function (ctx, cx, cy, scale, tc, labels) {
    var self = this;
    function P(x, y, z) { return self._project3D(x, y, z, cx, cy, scale); }
    var corners = [
      P(-1, -1, -0.5), P(1, -1, -0.5), P(1, 1, -0.5), P(-1, 1, -0.5),
      P(-1, -1,  0.5), P(1, -1,  0.5), P(1, 1,  0.5), P(-1, 1,  0.5)
    ];
    ctx.save();
    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    for (var g = -1; g <= 1.001; g += 0.5) {
      var a = P(g, -1, -0.5), b = P(g, 1, -0.5);
      ctx.beginPath(); ctx.moveTo(a.px, a.py); ctx.lineTo(b.px, b.py); ctx.stroke();
      var c = P(-1, g, -0.5), d = P(1, g, -0.5);
      ctx.beginPath(); ctx.moveTo(c.px, c.py); ctx.lineTo(d.px, d.py); ctx.stroke();
    }
    ctx.strokeStyle = tc.axis;
    ctx.globalAlpha = 0.55;
    var edges = [
      [0,1],[1,2],[2,3],[3,0],
      [4,5],[5,6],[6,7],[7,4],
      [0,4],[1,5],[2,6],[3,7]
    ];
    ctx.beginPath();
    edges.forEach(function (e) {
      ctx.moveTo(corners[e[0]].px, corners[e[0]].py);
      ctx.lineTo(corners[e[1]].px, corners[e[1]].py);
    });
    ctx.stroke();
    ctx.globalAlpha = 1.0;

    if (labels) {
      ctx.fillStyle = tc.text;
      ctx.font = "600 11px Inter, sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      if (labels.x) {
        var lx = P(0, -1.22, -0.54);
        ctx.fillText(labels.x, lx.px, lx.py);
      }
      if (labels.y) {
        var ly = P(1.22, 0, -0.54);
        ctx.fillText(labels.y, ly.px, ly.py);
      }
      if (labels.z) {
        var lz = P(-1.18, -1.12, 0.05);
        ctx.fillText(labels.z, lz.px, lz.py);
      }
    }
    ctx.restore();
  };

  DynamicFigure.prototype._drawSurface3DPanel = function (ref) {
    var self = this;
    var tc = themeColors();
    var sp = ref.spec;
    var sz = this._sizeCanvas(ref.canvas, 400);
    var ctx = sz.ctx, w = sz.w, h = sz.h;
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    var xs = sp.x_vals || [];
    var ys = sp.y_vals || [];
    var nx = xs.length, ny = ys.length;
    if (nx < 2 || ny < 2) return;

    var cmapName = this.cmap || sp.cmap || "viridis";
    var isLogZ = this.logZ != null ? this.logZ : !!sp.log_z;
    var isPolar = !!sp.polar;

    var surfSpecs = Array.isArray(sp.surfaces) && sp.surfaces.length
      ? sp.surfaces
      : [{ name: sp.z_label || "Surface", z: sp.z, cmap: cmapName, opacity: 0.94 }];
    var visSurfs = surfSpecs.filter(function (sf, si) {
      return !self.isSeriesHidden(sf.name || ("Surface " + (si + 1)));
    });
    if (!visSurfs.length) visSurfs = [surfSpecs[0]];

    var zMin = Infinity, zMax = -Infinity, posMin = Infinity;
    visSurfs.forEach(function (sf) {
      var zg = sf.z || [];
      for (var j = 0; j < ny; j++) {
        for (var i = 0; i < nx; i++) {
          var v = zg[j] ? zg[j][i] : null;
          if (v != null && isFinite(v)) {
            if (v < zMin) zMin = v;
            if (v > zMax) zMax = v;
            if (v > 0 && v < posMin) posMin = v;
          }
        }
      }
    });
    if (!isFinite(zMin) || zMax <= zMin) { zMin = 0; zMax = 1; }
    if (isLogZ && (!isFinite(posMin) || zMax <= 0)) isLogZ = false;
    var zFloor = isLogZ ? Math.max(posMin, sp.z_min_log || 1e-6) : zMin;
    var logLo = isLogZ ? Math.log10(zFloor) : 0;
    var logHi = isLogZ ? Math.log10(Math.max(zMax, zFloor * 1.1)) : 1;
    function normZ(v) {
      if (isLogZ) return Math.max(0, Math.min(1, (Math.log10(Math.max(v, zFloor)) - logLo) / Math.max(1e-12, logHi - logLo)));
      return Math.max(0, Math.min(1, (v - zMin) / Math.max(1e-12, zMax - zMin)));
    }

    var cx = (w - 64) * 0.5;
    var cy = h * 0.54;
    var scale = Math.min(w - 110, h - 75) * 0.37 * this.cam3d.zoom;

    var xMin = xs[0], xMax = xs[nx - 1], yMin = ys[0], yMax = ys[ny - 1];
    var isLogX = !!sp.log_x && xMin > 0 && xMax > 0;
    var isLogY = !!sp.log_y && yMin > 0 && yMax > 0;

    function toWorld(i, j, zv) {
      var zn = normZ(zv) - 0.5;
      if (isPolar) {
        var azRad = (xs[i] * Math.PI) / 180.0;
        var elMax = Math.max(yMin, yMax), elMin = Math.min(yMin, yMax);
        var r = (elMax - ys[j]) / Math.max(1e-6, elMax - elMin);
        return [r * Math.sin(azRad), r * Math.cos(azRad), zn];
      }
      var fx = isLogX
        ? (Math.log10(xs[i]) - Math.log10(xMin)) / Math.max(1e-12, Math.log10(xMax) - Math.log10(xMin))
        : (xs[i] - xMin) / Math.max(1e-12, xMax - xMin);
      var fy = isLogY
        ? (Math.log10(ys[j]) - Math.log10(yMin)) / Math.max(1e-12, Math.log10(yMax) - Math.log10(yMin))
        : (ys[j] - yMin) / Math.max(1e-12, yMax - yMin);
      return [fx * 2 - 1, fy * 2 - 1, zn];
    }

    if (isPolar) {
      ctx.save();
      ctx.strokeStyle = tc.grid;
      ctx.lineWidth = 1;
      [0.2857, 0.6428, 0.8571, 1.0].forEach(function (rr) {
        ctx.beginPath();
        for (var a = 0; a <= 72; a++) {
          var th = (a / 72) * Math.PI * 2;
          var pt = self._project3D(rr * Math.sin(th), rr * Math.cos(th), -0.5, cx, cy, scale);
          if (a === 0) ctx.moveTo(pt.px, pt.py); else ctx.lineTo(pt.px, pt.py);
        }
        ctx.stroke();
      });
      ctx.fillStyle = tc.muted;
      ctx.font = "600 10px ui-monospace, monospace";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      [[0, "φ=0°"], [90, "90°"], [180, "180°"], [270, "270°"]].forEach(function (pair) {
        var th = (pair[0] * Math.PI) / 180;
        var p0 = self._project3D(0, 0, -0.5, cx, cy, scale);
        var pe = self._project3D(Math.sin(th), Math.cos(th), -0.5, cx, cy, scale);
        var pl = self._project3D(1.16 * Math.sin(th), 1.16 * Math.cos(th), -0.5, cx, cy, scale);
        ctx.beginPath(); ctx.moveTo(p0.px, p0.py); ctx.lineTo(pe.px, pe.py); ctx.stroke();
        ctx.fillText(pair[1], pl.px, pl.py);
      });
      var zb = self._project3D(-1.05, -0.5, -0.5, cx, cy, scale);
      var zt = self._project3D(-1.05, -0.5, 0.5, cx, cy, scale);
      ctx.strokeStyle = tc.axis;
      ctx.beginPath(); ctx.moveTo(zb.px, zb.py); ctx.lineTo(zt.px, zt.py); ctx.stroke();
      ctx.fillStyle = tc.text;
      ctx.font = "600 10.5px Inter, sans-serif";
      ctx.fillText(sp.z_label || "Z", zt.px, zt.py - 12);
      ctx.restore();
    } else {
      this._draw3DBox(ctx, cx, cy, scale, tc, { x: sp.x_label, y: sp.y_label, z: sp.z_label });
    }

    var quads = [];
    var pickPts = [];
    visSurfs.forEach(function (sf, si) {
      var zg = sf.z || [];
      var sfColor = sf.color ? hexToRgb(adaptColor(sf.color, tc.dark)) : null;
      var sfCmap = sf.cmap || cmapName;
      var alpha = sf.opacity != null ? sf.opacity : (visSurfs.length > 1 ? 0.78 : 0.94);
      var proj = new Array(ny);
      for (var j = 0; j < ny; j++) {
        proj[j] = new Array(nx);
        for (var i = 0; i < nx; i++) {
          var v = zg[j] ? zg[j][i] : null;
          if (v == null || !isFinite(v)) continue;
          var w3 = toWorld(i, j, v);
          var pr = self._project3D(w3[0], w3[1], w3[2], cx, cy, scale);
          proj[j][i] = { px: pr.px, py: pr.py, depth: pr.depth, v: v, wn: normZ(v) };
          if (si === 0 && (i % 2 === 0 || nx <= 16) && (j % 2 === 0 || ny <= 16)) {
            pickPts.push({ px: pr.px, py: pr.py, x: xs[i], y: ys[j], z: v, name: sf.name || sp.z_label || "Z" });
          }
        }
      }
      for (var j = 0; j < ny - 1; j++) {
        for (var i = 0; i < nx - 1; i++) {
          var p00 = proj[j][i], p10 = proj[j][i + 1], p11 = proj[j + 1][i + 1], p01 = proj[j + 1][i];
          if (!p00 || !p10 || !p11 || !p01) continue;
          var avgD = 0.25 * (p00.depth + p10.depth + p11.depth + p01.depth);
          var avgN = 0.25 * (p00.wn + p10.wn + p11.wn + p01.wn);
          var rgb = sfColor
            ? [
                Math.round(sfColor[0] * (0.55 + 0.45 * avgN)),
                Math.round(sfColor[1] * (0.55 + 0.45 * avgN)),
                Math.round(sfColor[2] * (0.55 + 0.45 * avgN))
              ]
            : sampleCmapRgb(sfCmap, avgN);
          var sat = Array.isArray(sp.sat_mask) && sp.sat_mask[j] && sp.sat_mask[j][i];
          quads.push({
            d: avgD,
            pts: [p00, p10, p11, p01],
            fill: "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + alpha + ")",
            stroke: sat ? "rgba(34,211,238,0.85)" : (tc.dark ? "rgba(15,23,42,0.28)" : "rgba(255,255,255,0.22)"),
            lw: sat ? 1.1 : 0.55
          });
        }
      }
    });

    quads.sort(function (a, b) { return a.d - b.d; });
    for (var q = 0; q < quads.length; q++) {
      var fd = quads[q];
      ctx.beginPath();
      ctx.moveTo(fd.pts[0].px, fd.pts[0].py);
      ctx.lineTo(fd.pts[1].px, fd.pts[1].py);
      ctx.lineTo(fd.pts[2].px, fd.pts[2].py);
      ctx.lineTo(fd.pts[3].px, fd.pts[3].py);
      ctx.closePath();
      ctx.fillStyle = fd.fill;
      ctx.fill();
      ctx.strokeStyle = fd.stroke;
      ctx.lineWidth = fd.lw;
      ctx.stroke();
    }

    var cbX = w - 58, cbW = 11, cbY = 26, cbH = h - 62;
    if (visSurfs.length === 1 && !visSurfs[0].color) {
      for (var s = 0; s < cbH; s++) {
        var t = 1 - s / Math.max(1, cbH - 1);
        ctx.fillStyle = sampleCmap(cmapName, t);
        ctx.fillRect(cbX, cbY + s, cbW, 1.5);
      }
      ctx.strokeStyle = tc.axis;
      ctx.strokeRect(cbX, cbY, cbW, cbH);
      ctx.fillStyle = tc.muted;
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "left"; ctx.textBaseline = "middle";
      if (isLogZ) {
        niceTicks(zFloor, zMax, 5, true).forEach(function (tk) {
          var tn = normZ(tk);
          ctx.fillText(fmtTick(tk, true), cbX + cbW + 4, cbY + (1 - tn) * cbH);
        });
      } else {
        ctx.fillText(fmtTick(zMax, false), cbX + cbW + 4, cbY + 5);
        ctx.fillText(fmtTick(0.5 * (zMin + zMax), false), cbX + cbW + 4, cbY + cbH / 2);
        ctx.fillText(fmtTick(zMin, false), cbX + cbW + 4, cbY + cbH - 5);
      }
    }

    ref.geom = {
      type: "surface3d", w: w, h: h, pickPts: pickPts,
      xs: xs, ys: ys, z: visSurfs[0].z, zMin: zMin, zMax: zMax, isLogZ: isLogZ
    };
  };

  DynamicFigure.prototype._drawWind3DPanel = function (ref) {
    var self = this;
    var tc = themeColors();
    var sp = ref.spec;
    var sz = this._sizeCanvas(ref.canvas, 400);
    var ctx = sz.ctx, w = sz.w, h = sz.h;
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    var sList = (sp.series || []).map(function (s, i) {
      return {
        name: s.name || ("Layer Set " + (i + 1)),
        color: adaptColor(s.color || tc.palette[i % tc.palette.length], tc.dark),
        dash: s.dash || "",
        shape: s.shape || "circle",
        points: s.points || [],
        hidden: self.isSeriesHidden(s.name || ("Layer Set " + (i + 1)))
      };
    });

    var vMax = 12, zMax = 10, zMin = 0;
    sList.forEach(function (s) {
      if (s.hidden) return;
      s.points.forEach(function (pt) {
        var spd = Math.hypot(pt.vx || 0, pt.vy || 0);
        if (spd > vMax) vMax = spd;
        if (pt.z != null && pt.z > zMax) zMax = pt.z;
        if (pt.z != null && pt.z < zMin) zMin = pt.z;
      });
    });
    vMax = Math.ceil(vMax / 5) * 5;
    zMax = Math.ceil(zMax / 2) * 2;
    if (zMin < 0) zMin = Math.floor(zMin);

    var cx = w * 0.5;
    var cy = h * 0.56;
    var scale = Math.min(w - 80, h - 70) * 0.38 * this.cam3d.zoom;
    function W3(vx, vy, z) {
      return self._project3D(
        vx / vMax,
        vy / vMax,
        (z - zMin) / Math.max(1e-6, zMax - zMin) - 0.5,
        cx, cy, scale
      );
    }

    ctx.save();
    for (var rv = 5; rv <= vMax; rv += 5) {
      ctx.strokeStyle = tc.grid;
      ctx.lineWidth = rv === vMax ? 1.4 : 1.0;
      ctx.beginPath();
      for (var a = 0; a <= 64; a++) {
        var th = (a / 64) * Math.PI * 2;
        var p = W3(rv * Math.cos(th), rv * Math.sin(th), 0);
        if (a === 0) ctx.moveTo(p.px, p.py); else ctx.lineTo(p.px, p.py);
      }
      ctx.stroke();
      var lblP = W3(rv, 0, 0);
      ctx.fillStyle = tc.muted;
      ctx.font = "9.5px ui-monospace, monospace";
      ctx.textAlign = "left"; ctx.textBaseline = "top";
      ctx.fillText(rv + " m/s", lblP.px + 2, lblP.py + 2);
    }
    var ax0 = W3(-vMax, 0, 0), ax1 = W3(vMax, 0, 0);
    var ay0 = W3(0, -vMax, 0), ay1 = W3(0, vMax, 0);
    var az0 = W3(0, 0, zMin), az1 = W3(0, 0, zMax);
    ctx.strokeStyle = tc.axis;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(ax0.px, ax0.py); ctx.lineTo(ax1.px, ax1.py);
    ctx.moveTo(ay0.px, ay0.py); ctx.lineTo(ay1.px, ay1.py);
    ctx.moveTo(az0.px, az0.py); ctx.lineTo(az1.px, az1.py);
    ctx.stroke();

    var zTicks = niceTicks(zMin, zMax, 5, false);
    ctx.fillStyle = tc.muted;
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    zTicks.forEach(function (zt) {
      var zp = W3(0, 0, zt);
      ctx.beginPath(); ctx.moveTo(zp.px - 4, zp.py); ctx.lineTo(zp.px + 4, zp.py); ctx.stroke();
      ctx.fillText(fmtTick(zt, false) + " km", zp.px - 6, zp.py);
    });
    ctx.fillStyle = tc.text;
    ctx.font = "600 11px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(sp.z_label || "Altitude z [km]", az1.px, az1.py - 14);
    ctx.fillText("v_x [m/s]", ax1.px + 18, ax1.py);
    ctx.fillText("v_y [m/s]", ay1.px + 18, ay1.py);
    ctx.restore();

    var drawItems = [];
    var pickPts = [];
    sList.forEach(function (s) {
      if (s.hidden) return;
      s.points.forEach(function (pt) {
        var o3 = W3(0, 0, pt.z || 0);
        var p3 = W3(pt.vx || 0, pt.vy || 0, pt.z || 0);
        var f3 = W3(pt.vx || 0, pt.vy || 0, 0);
        var eLo = pt.z_err ? W3(pt.vx || 0, pt.vy || 0, (pt.z || 0) - pt.z_err) : null;
        var eHi = pt.z_err ? W3(pt.vx || 0, pt.vy || 0, (pt.z || 0) + pt.z_err) : null;
        drawItems.push({ d: p3.depth, s: s, pt: pt, o3: o3, p3: p3, f3: f3, eLo: eLo, eHi: eHi });
        pickPts.push({
          px: p3.px, py: p3.py, series: s.name, color: s.color,
          label: pt.label || "", vx: pt.vx, vy: pt.vy, z: pt.z,
          z_err: pt.z_err, speed: Math.hypot(pt.vx || 0, pt.vy || 0),
          extra: pt.extra || ""
        });
      });
    });

    drawItems.sort(function (a, b) { return a.d - b.d; });
    drawItems.forEach(function (it) {
      ctx.save();
      ctx.strokeStyle = it.s.color;
      ctx.globalAlpha = 0.28;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.1;
      ctx.beginPath(); ctx.moveTo(it.f3.px, it.f3.py); ctx.lineTo(it.p3.px, it.p3.py); ctx.stroke();

      ctx.globalAlpha = 0.92;
      ctx.lineWidth = 2.2;
      ctx.setLineDash(it.s.dash === "dashed" ? [6, 3] : []);
      ctx.beginPath(); ctx.moveTo(it.o3.px, it.o3.py); ctx.lineTo(it.p3.px, it.p3.py); ctx.stroke();
      var ang = Math.atan2(it.p3.py - it.o3.py, it.p3.px - it.o3.px);
      var al = 7.5;
      ctx.fillStyle = it.s.color;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(it.p3.px, it.p3.py);
      ctx.lineTo(it.p3.px - al * Math.cos(ang - 0.38), it.p3.py - al * Math.sin(ang - 0.38));
      ctx.lineTo(it.p3.px - al * Math.cos(ang + 0.38), it.p3.py - al * Math.sin(ang + 0.38));
      ctx.closePath();
      ctx.fill();

      if (it.eLo && it.eHi) {
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(it.eLo.px, it.eLo.py); ctx.lineTo(it.eHi.px, it.eHi.py); ctx.stroke();
      }

      var rad = Math.max(2.5, Math.min(16, it.pt.r || 6.5));
      ctx.strokeStyle = tc.bg;
      ctx.lineWidth = 1.4;
      if (it.s.shape === "diamond") {
        ctx.beginPath();
        ctx.moveTo(it.p3.px, it.p3.py - rad);
        ctx.lineTo(it.p3.px + rad, it.p3.py);
        ctx.lineTo(it.p3.px, it.p3.py + rad);
        ctx.lineTo(it.p3.px - rad, it.p3.py);
        ctx.closePath();
        ctx.fill(); ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.arc(it.p3.px, it.p3.py, rad, 0, Math.PI * 2);
        ctx.fill(); ctx.stroke();
      }
      if (it.pt.label) {
        ctx.fillStyle = tc.text;
        ctx.font = "600 9.5px ui-monospace, monospace";
        ctx.textAlign = "left"; ctx.textBaseline = "bottom";
        ctx.fillText(it.pt.label, it.p3.px + rad + 3, it.p3.py - 2);
      }
      ctx.restore();
    });

    ref.geom = { type: "wind3d", w: w, h: h, pickPts: pickPts };
  };

  DynamicFigure.prototype._drawCurve3DPanel = function (ref) {
    var self = this;
    var tc = themeColors();
    var sp = ref.spec;
    var sz = this._sizeCanvas(ref.canvas, 400);
    var ctx = sz.ctx, w = sz.w, h = sz.h;
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    var sList = (sp.series || []).map(function (s, i) {
      return {
        name: s.name || ("Curve " + (i + 1)),
        color: adaptColor(s.color || tc.palette[i % tc.palette.length], tc.dark),
        dash: s.dash || "",
        width: s.width || 2.4,
        x: s.x || [], y: s.y || [], z: s.z || [],
        labels: s.labels || null,
        hidden: self.isSeriesHidden(s.name || ("Curve " + (i + 1)))
      };
    });

    var xyMax = sp.cylinder_r ? sp.cylinder_r * 1.15 : 1e-6;
    var zMin = Infinity, zMax = -Infinity;
    sList.forEach(function (s) {
      if (s.hidden) return;
      for (var k = 0; k < Math.min(s.x.length, s.y.length, s.z.length); k++) {
        var xv = s.x[k], yv = s.y[k], zv = s.z[k];
        if (xv == null || yv == null || zv == null) continue;
        xyMax = Math.max(xyMax, Math.abs(xv), Math.abs(yv));
        if (zv < zMin) zMin = zv;
        if (zv > zMax) zMax = zv;
      }
    });
    if (!isFinite(zMin) || zMax <= zMin) { zMin = 0; zMax = 1; }
    xyMax *= 1.12;

    var cx = w * 0.5, cy = h * 0.54;
    var scale = Math.min(w - 85, h - 75) * 0.38 * this.cam3d.zoom;
    function W3(xv, yv, zv) {
      return self._project3D(
        xv / xyMax,
        yv / xyMax,
        (zv - zMin) / Math.max(1e-6, zMax - zMin) - 0.5,
        cx, cy, scale
      );
    }

    this._draw3DBox(ctx, cx, cy, scale, tc, { x: sp.x_label, y: sp.y_label, z: sp.z_label });

    if (sp.cylinder_r > 0) {
      ctx.save();
      ctx.strokeStyle = tc.muted;
      ctx.globalAlpha = 0.45;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.15;
      [zMin, 0.5 * (zMin + zMax), zMax].forEach(function (zc) {
        ctx.beginPath();
        for (var a = 0; a <= 48; a++) {
          var th = (a / 48) * Math.PI * 2;
          var p = W3(sp.cylinder_r * Math.cos(th), sp.cylinder_r * Math.sin(th), zc);
          if (a === 0) ctx.moveTo(p.px, p.py); else ctx.lineTo(p.px, p.py);
        }
        ctx.stroke();
      });
      for (var k = 0; k < 4; k++) {
        var th = (k / 4) * Math.PI * 2;
        var pb = W3(sp.cylinder_r * Math.cos(th), sp.cylinder_r * Math.sin(th), zMin);
        var pt = W3(sp.cylinder_r * Math.cos(th), sp.cylinder_r * Math.sin(th), zMax);
        ctx.beginPath(); ctx.moveTo(pb.px, pb.py); ctx.lineTo(pt.px, pt.py); ctx.stroke();
      }
      if (sp.cylinder_label) {
        var pl = W3(sp.cylinder_r, 0, zMin);
        ctx.fillStyle = tc.muted;
        ctx.globalAlpha = 0.85;
        ctx.font = "italic 10px Inter, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(sp.cylinder_label, pl.px + 5, pl.py);
      }
      ctx.restore();
    }

    var pickPts = [];
    sList.forEach(function (s) {
      if (s.hidden || !s.x.length) return;
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.globalAlpha = 0.22;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      for (var k = 0; k < s.x.length; k++) {
        var pf = W3(s.x[k], s.y[k], zMin);
        if (k === 0) ctx.moveTo(pf.px, pf.py); else ctx.lineTo(pf.px, pf.py);
      }
      ctx.stroke();

      ctx.globalAlpha = 0.96;
      ctx.lineWidth = s.width;
      ctx.setLineDash(s.dash === "dashed" ? [7, 4] : []);
      ctx.beginPath();
      for (var k = 0; k < s.x.length; k++) {
        var p3 = W3(s.x[k], s.y[k], s.z[k]);
        if (k === 0) ctx.moveTo(p3.px, p3.py); else ctx.lineTo(p3.px, p3.py);
        pickPts.push({
          px: p3.px, py: p3.py, series: s.name, color: s.color,
          x: s.x[k], y: s.y[k], z: s.z[k], label: s.labels ? s.labels[k] : ""
        });
      }
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.fillStyle = s.color;
      var pStart = W3(s.x[0], s.y[0], s.z[0]);
      var pEnd = W3(s.x[s.x.length - 1], s.y[s.y.length - 1], s.z[s.z.length - 1]);
      ctx.beginPath(); ctx.arc(pStart.px, pStart.py, 4.4, 0, Math.PI * 2); ctx.fill();
      ctx.fillRect(pEnd.px - 4, pEnd.py - 4, 8, 8);
      ctx.restore();
    });

    var zb = self._project3D(-1, -1, -0.5, cx, cy, scale);
    var zt = self._project3D(-1, -1, 0.5, cx, cy, scale);
    ctx.fillStyle = tc.muted;
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.fillText(fmtNum(zMin, 4), zb.px - 6, zb.py);
    ctx.fillText(fmtNum(zMax, 4), zt.px - 6, zt.py);

    ref.geom = { type: "curve3d", w: w, h: h, pickPts: pickPts, x_label: sp.x_label, y_label: sp.y_label, z_label: sp.z_label };
  };

  DynamicFigure.prototype._drawTensor3DPanel = function (ref) {
    var self = this;
    var tc = themeColors();
    var sp = ref.spec;
    var sz = this._sizeCanvas(ref.canvas, 410);
    var ctx = sz.ctx, w = sz.w, h = sz.h;
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    var lags = sp.lags_ms || [];
    var slices = sp.slices || [];
    var nL = lags.length;
    if (!nL || !slices.length) return;
    var nM = slices[0].length;
    var curK = Math.max(0, Math.min(nL - 1, this.tensorLag || 0));
    var hideDiag = !!this.tensorHideDiag;
    var cmapName = this.cmap || sp.cmap || "magma";
    var modeLabels = sp.mode_labels || [];

    var splitX = Math.floor(w * 0.58);
    var cx = splitX * 0.5, cy = h * 0.53;
    var scale = Math.min(splitX - 50, h - 65) * 0.37 * this.cam3d.zoom;

    this._draw3DBox(ctx, cx, cy, scale, tc, {
      x: sp.in_label || "Poked Mode j",
      y: sp.out_label || "Sensed Mode i",
      z: "Lag τ [ms]"
    });

    var vMax = hideDiag ? (sp.off_vmax || 0.25) : (sp.vmax || 1.0);
    var thr = hideDiag ? (vMax * 0.09) : (vMax * 0.08);
    var voxels = [];
    for (var k = 0; k < nL; k++) {
      var zn = (nL > 1 ? (k / (nL - 1)) : 0.5) - 0.5;
      var mat = slices[k];
      for (var i = 0; i < nM; i++) {
        var yn = (nM > 1 ? (i / (nM - 1)) : 0.5) * 2 - 1;
        for (var j = 0; j < nM; j++) {
          if (hideDiag && i === j) continue;
          var val = mat[i][j];
          var av = Math.abs(val);
          if (av < thr) continue;
          var xn = (nM > 1 ? (j / (nM - 1)) : 0.5) * 2 - 1;
          var p3 = self._project3D(xn, yn, zn, cx, cy, scale);
          var norm = Math.min(1, av / vMax);
          voxels.push({ px: p3.px, py: p3.py, d: p3.depth, val: val, norm: norm, isCur: k === curK });
        }
      }
    }
    voxels.sort(function (a, b) { return a.d - b.d; });
    for (var v = 0; v < voxels.length; v++) {
      var vx = voxels[v];
      var col = cmapName === "rdbu"
        ? sampleCmap("rdbu", 0.5 + 0.5 * Math.max(-1, Math.min(1, vx.val / vMax)))
        : sampleCmap(cmapName, vx.norm);
      ctx.fillStyle = col;
      ctx.globalAlpha = vx.isCur ? 0.95 : (0.18 + 0.65 * vx.norm);
      var r = vx.isCur ? (2.4 + 2.8 * vx.norm) : (1.5 + 2.3 * vx.norm);
      ctx.fillRect(vx.px - r * 0.5, vx.py - r * 0.5, r, r);
    }
    ctx.globalAlpha = 1.0;

    var curZ = (nL > 1 ? (curK / (nL - 1)) : 0.5) - 0.5;
    var f0 = self._project3D(-1, -1, curZ, cx, cy, scale);
    var f1 = self._project3D( 1, -1, curZ, cx, cy, scale);
    var f2 = self._project3D( 1,  1, curZ, cx, cy, scale);
    var f3 = self._project3D(-1,  1, curZ, cx, cy, scale);
    ctx.save();
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.moveTo(f0.px, f0.py); ctx.lineTo(f1.px, f1.py); ctx.lineTo(f2.px, f2.py); ctx.lineTo(f3.px, f3.py);
    ctx.closePath();
    ctx.stroke();
    ctx.restore();

    var padR = { l: splitX + 42, r: 54, t: 32, b: 36 };
    var boxS = Math.max(80, Math.min(w - padR.l - padR.r, h - padR.t - padR.b));
    var mx0 = padR.l, my0 = padR.t + Math.floor((h - padR.t - padR.b - boxS) / 2);
    var cell = boxS / nM;
    var curMat = slices[curK];

    ctx.fillStyle = tc.text;
    ctx.font = "600 11px Inter, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText("2D Slice @ τ = " + fmtNum(lags[curK], 3) + " ms" + (hideDiag ? " (Off-Diag)" : ""), mx0 + boxS / 2, my0 - 6);

    for (var i = 0; i < nM; i++) {
      for (var j = 0; j < nM; j++) {
        var mv = (hideDiag && i === j) ? 0 : curMat[i][j];
        var tCol = cmapName === "rdbu"
          ? 0.5 + 0.5 * Math.max(-1, Math.min(1, mv / vMax))
          : Math.min(1, Math.abs(mv) / vMax);
        ctx.fillStyle = sampleCmap(cmapName, tCol);
        ctx.fillRect(mx0 + j * cell, my0 + (nM - 1 - i) * cell, Math.ceil(cell + 0.3), Math.ceil(cell + 0.3));
      }
    }
    ctx.strokeStyle = tc.axis;
    ctx.strokeRect(mx0, my0, boxS, boxS);

    ctx.fillStyle = tc.muted;
    ctx.font = "9.5px ui-monospace, monospace";
    var mStep = Math.max(1, Math.floor(nM / 5));
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (var j = 0; j < nM; j += mStep) {
      ctx.fillText(modeLabels[j] || String(j), mx0 + (j + 0.5) * cell, my0 + boxS + 4);
    }
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (var i = 0; i < nM; i += mStep) {
      ctx.fillText(modeLabels[i] || String(i), mx0 - 4, my0 + (nM - 1 - i + 0.5) * cell);
    }

    var cbX = mx0 + boxS + 8, cbW = 10;
    for (var s = 0; s < boxS; s++) {
      ctx.fillStyle = sampleCmap(cmapName, 1 - s / Math.max(1, boxS - 1));
      ctx.fillRect(cbX, my0 + s, cbW, 1.5);
    }
    ctx.strokeRect(cbX, my0, cbW, boxS);
    ctx.textAlign = "left";
    ctx.fillText(fmtNum(vMax, 2), cbX + cbW + 3, my0 + 4);
    ctx.fillText(cmapName === "rdbu" ? fmtNum(-vMax, 2) : "0", cbX + cbW + 3, my0 + boxS - 4);

    ref.geom = {
      type: "tensor3d", w: w, h: h, splitX: splitX,
      mx0: mx0, my0: my0, boxS: boxS, cell: cell, nM: nM,
      curK: curK, curMat: curMat, lagMs: lags[curK], modeLabels: modeLabels
    };
  };

  /* Snap cursor to nearest visible data point in XY panel */
  DynamicFigure.prototype._snapXYPoint = function (ref, mx, my, freeSpace) {
    var g = ref.geom;
    if (!g || g.type !== "xy") return null;
    if (freeSpace) return { x: g.fromX(mx), y: g.fromY(my), series: "" };
    var best = null, bestD2 = Infinity;
    g.series.forEach(function (s) {
      if (s.hidden) return;
      var sToY = s.yAxis === 2 ? g.toY2 : g.toY;
      var sLogY = s.yAxis === 2 ? g.isLogY2 : g.isLogY;
      var loY = s.yAxis === 2 ? g.y2Min : g.yMin;
      var hiY = s.yAxis === 2 ? g.y2Max : g.yMax;
      for (var k = 0; k < Math.min(s.x.length, s.y.length); k++) {
        var xv = s.x[k], yv = s.y[k];
        if (xv == null || yv == null || !isFinite(xv) || !isFinite(yv)) continue;
        if (g.isLogX && xv <= 0) continue;
        if (sLogY && yv <= 0) continue;
        if (xv < g.xMin || xv > g.xMax || yv < loY || yv > hiY) continue;
        var px = g.toX(xv), py = sToY(yv);
        var d2 = (px - mx) * (px - mx) + (py - my) * (py - my);
        if (d2 < bestD2) {
          bestD2 = d2;
          best = { x: xv, y: yv, yAxis: s.yAxis, series: s.name, label: s.labels ? s.labels[k] : null };
        }
      }
    });
    return (best && bestD2 < 42 * 42) ? best : { x: g.fromX(mx), y: g.fromY(my), series: "" };
  };

  DynamicFigure.prototype._attachPanelEvents = function (ref) {
    var self = this;
    var cvs = ref.canvas;
    var tip = ref.tooltip;

    function relPos(ev) {
      var r = cvs.getBoundingClientRect();
      return { x: ev.clientX - r.left, y: ev.clientY - r.top, w: r.width, h: r.height };
    }

    function placeTip(p, html) {
      tip.innerHTML = html;
      tip.classList.add("visible");
      var tw = tip.offsetWidth || 180;
      var th = tip.offsetHeight || 60;
      var lx = p.x + 14;
      if (lx + tw > p.w - 6) lx = Math.max(6, p.x - tw - 14);
      var ty = Math.max(6, Math.min(p.h - th - 6, p.y - 16));
      tip.style.left = lx + "px";
      tip.style.top = ty + "px";
    }

    cvs.addEventListener("mousedown", function (ev) {
      if (ev.button !== 0) return;
      var g = ref.geom;
      if (!g) return;
      var p = relPos(ev);

      if (g.type === "surface3d" || g.type === "wind3d" || g.type === "curve3d" || g.type === "tensor3d") {
        if (g.type === "tensor3d" && p.x > g.splitX) return;
        ref.drag = { kind: "orbit3d", x0: p.x, y0: p.y, yaw0: self.cam3d.yaw, pitch0: self.cam3d.pitch };
        return;
      }

      if (g.type === "heatmap") {
        if (p.x >= g.pad.l && p.x <= g.pad.l + g.pw && p.y >= g.pad.t && p.y <= g.pad.t + g.ph) {
          var ix = Math.max(0, Math.min(g.nx - 1, Math.floor((p.x - g.pad.l) / g.cw)));
          var iy = Math.max(0, Math.min(g.ny - 1, g.ny - 1 - Math.floor((p.y - g.pad.t) / g.ch)));
          self.hmSelection[ref.idx] = { ix: ix, iy: iy };
          self.redrawAll();
        }
        return;
      }
      if (g.type !== "xy") return;
      if (p.x < g.pad.l || p.x > g.pad.l + g.pw || p.y < g.pad.t || p.y > g.pad.t + g.ph) return;

      if (self.mode === "caliper") {
        var pt = self._snapXYPoint(ref, p.x, p.y, ev.altKey);
        if (!self.caliper || self.caliper.panelIdx !== ref.idx || self.caliper.locked) {
          self.caliper = { panelIdx: ref.idx, p1: pt, p2: pt, locked: false };
        } else {
          self.caliper.p2 = pt;
          self.caliper.locked = true;
        }
        self.redrawAll();
        return;
      }

      if (self.mode === "pan") {
        self.pushZoomSnapshot();
        ref.drag = {
          kind: "pan",
          x0: p.x, y0: p.y,
          xMin0: g.xMin, xMax0: g.xMax, yMin0: g.yMin, yMax0: g.yMax
        };
        return;
      }

      // Inspect / Zoom drag
      ref.drag = {
        kind: "zoom",
        x0: p.x, y0: p.y, x1: p.x, y1: p.y,
        box2d: ev.shiftKey || ref.spec.type === "scatter"
      };
    });

    cvs.addEventListener("mousemove", function (ev) {
      var g = ref.geom;
      if (!g) return;
      var p = relPos(ev);

      if (g.type === "bar") {
        var hit = null;
        for (var i = 0; i < g.bars.length; i++) {
          var b = g.bars[i];
          if (p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h) { hit = b; break; }
        }
        if (hit) {
          placeTip(p,
            "<div><strong>" + escHtml(hit.cat) + "</strong></div>" +
            '<div><span class="dyn-tip-dot" style="background:' + hit.color + '"></span>' +
            escHtml(hit.series) + ": <strong>" + fmtNum(hit.value, 4) +
            (ref.spec.y_unit ? " " + escHtml(ref.spec.y_unit) : "") + "</strong></div>"
          );
        } else {
          tip.classList.remove("visible");
        }
        return;
      }

      if (g.type === "heatmap") {
        if (p.x >= g.pad.l && p.x <= g.pad.l + g.pw && p.y >= g.pad.t && p.y <= g.pad.t + g.ph) {
          var ix = Math.max(0, Math.min(g.nx - 1, Math.floor((p.x - g.pad.l) / g.cw)));
          var iy = Math.max(0, Math.min(g.ny - 1, g.ny - 1 - Math.floor((p.y - g.pad.t) / g.ch)));
          var zv = g.z[iy] ? g.z[iy][ix] : null;
          placeTip(p,
            "<div>" + escHtml(ref.spec.x_label || "X") + ": <strong>" + fmtNum(g.xs[ix], 3) + "</strong></div>" +
            "<div>" + escHtml(ref.spec.y_label || "Y") + ": <strong>" + fmtNum(g.ys[iy], 3) + "</strong></div>" +
            "<div>" + escHtml(ref.spec.z_label || "Z") + ": <strong>" + fmtNum(zv, 4) +
            (ref.spec.z_unit ? " " + escHtml(ref.spec.z_unit) : "") + "</strong></div>" +
            '<div class="muted" style="font-size:0.72rem;margin-top:2px;">Click to pin 1D slices</div>'
          );
        } else {
          tip.classList.remove("visible");
        }
        return;
      }

      // 3D Orbit Drag & Hover Picking
      if (g.type === "surface3d" || g.type === "wind3d" || g.type === "curve3d" || g.type === "tensor3d") {
        if (ref.drag && ref.drag.kind === "orbit3d") {
          self.cam3d.yaw = ref.drag.yaw0 + (p.x - ref.drag.x0) * 0.009;
          self.cam3d.pitch = Math.max(-0.15, Math.min(1.52, ref.drag.pitch0 + (p.y - ref.drag.y0) * 0.008));
          tip.classList.remove("visible");
          self.redrawAll();
          return;
        }
        if (g.type === "tensor3d") {
          if (p.x >= g.mx0 && p.x <= g.mx0 + g.boxS && p.y >= g.my0 && p.y <= g.my0 + g.boxS) {
            var cj = Math.max(0, Math.min(g.nM - 1, Math.floor((p.x - g.mx0) / g.cell)));
            var ci = Math.max(0, Math.min(g.nM - 1, g.nM - 1 - Math.floor((p.y - g.my0) / g.cell)));
            var mv = g.curMat[ci] ? g.curMat[ci][cj] : 0;
            var li = g.modeLabels[ci] || ("M" + ci);
            var lj = g.modeLabels[cj] || ("M" + cj);
            placeTip(p,
              "<div><strong>τ = " + fmtNum(g.lagMs, 3) + " ms</strong></div>" +
              "<div>Out " + escHtml(li) + " ← In " + escHtml(lj) + "</div>" +
              "<div>M<sub>ij</sub>: <strong>" + fmtNum(mv, 4) + "</strong></div>"
            );
          } else {
            tip.classList.remove("visible");
          }
          return;
        }
        var pts3 = g.pickPts || [];
        var best3 = null, bestD2 = 26 * 26;
        for (var i = 0; i < pts3.length; i++) {
          var q = pts3[i];
          var d2 = (q.px - p.x) * (q.px - p.x) + (q.py - p.y) * (q.py - p.y);
          if (d2 < bestD2) { bestD2 = d2; best3 = q; }
        }
        if (best3) {
          if (g.type === "wind3d") {
            placeTip(p,
              '<div><span class="dyn-tip-dot" style="background:' + best3.color + '"></span><strong>' +
              escHtml(best3.label || best3.series) + "</strong></div>" +
              "<div>v = (" + fmtNum(best3.vx, 3) + ", " + fmtNum(best3.vy, 3) + ") m/s · |v| = <strong>" + fmtNum(best3.speed, 3) + " m/s</strong></div>" +
              "<div>Altitude z: <strong>" + fmtNum(best3.z, 3) + " km</strong>" +
              (best3.z_err ? (" ± " + fmtNum(best3.z_err, 2) + " km") : "") + "</div>" +
              (best3.extra ? ('<div class="muted">' + escHtml(best3.extra) + "</div>") : "")
            );
          } else if (g.type === "curve3d") {
            placeTip(p,
              '<div><span class="dyn-tip-dot" style="background:' + best3.color + '"></span><strong>' +
              escHtml(best3.series) + (best3.label ? " · " + escHtml(best3.label) : "") + "</strong></div>" +
              "<div>" + escHtml(g.x_label || "X") + ": <strong>" + fmtNum(best3.x, 3) + "</strong></div>" +
              "<div>" + escHtml(g.y_label || "Y") + ": <strong>" + fmtNum(best3.y, 3) + "</strong></div>" +
              "<div>" + escHtml(g.z_label || "Z") + ": <strong>" + fmtNum(best3.z, 4) + "</strong></div>"
            );
          } else {
            placeTip(p,
              "<div><strong>" + escHtml(best3.name) + "</strong></div>" +
              "<div>" + escHtml(ref.spec.x_label || "X") + ": <strong>" + fmtNum(best3.x, 3) + "</strong></div>" +
              "<div>" + escHtml(ref.spec.y_label || "Y") + ": <strong>" + fmtNum(best3.y, 3) + "</strong></div>" +
              "<div>" + escHtml(ref.spec.z_label || "Z") + ": <strong>" + fmtNum(best3.z, 4) +
              (ref.spec.z_unit ? " " + escHtml(ref.spec.z_unit) : "") + "</strong></div>"
            );
          }
        } else {
          tip.classList.remove("visible");
        }
        return;
      }

      // XY Panel
      if (ref.drag) {
        if (ref.drag.kind === "zoom") {
          ref.drag.x1 = Math.max(g.pad.l, Math.min(g.pad.l + g.pw, p.x));
          ref.drag.y1 = Math.max(g.pad.t, Math.min(g.pad.t + g.ph, p.y));
          self.redrawAll();
          return;
        }
        if (ref.drag.kind === "pan") {
          var dxFrac = ((p.x - ref.drag.x0) / g.pw) * (g.isRevX ? -1 : 1);
          var dyFrac = (p.y - ref.drag.y0) / g.ph;
          var nxMin, nxMax, nyMin, nyMax;
          if (g.isLogX) {
            var lx0 = Math.log10(ref.drag.xMin0), lx1 = Math.log10(ref.drag.xMax0);
            var dlx = dxFrac * (lx1 - lx0);
            nxMin = Math.pow(10, lx0 - dlx); nxMax = Math.pow(10, lx1 - dlx);
          } else {
            var dx = dxFrac * (ref.drag.xMax0 - ref.drag.xMin0);
            nxMin = ref.drag.xMin0 - dx; nxMax = ref.drag.xMax0 - dx;
          }
          if (g.isLogY) {
            var ly0 = Math.log10(ref.drag.yMin0), ly1 = Math.log10(ref.drag.yMax0);
            var dly = dyFrac * (ly1 - ly0);
            nyMin = Math.pow(10, ly0 + dly); nyMax = Math.pow(10, ly1 + dly);
          } else {
            var dy = dyFrac * (ref.drag.yMax0 - ref.drag.yMin0);
            nyMin = ref.drag.yMin0 + dy; nyMax = ref.drag.yMax0 + dy;
          }
          var layout = self.getPanels();
          if (layout.shareX) self.sharedXZoom = [nxMin, nxMax];
          else {
            if (!self.panelZooms[ref.idx]) self.panelZooms[ref.idx] = {};
            self.panelZooms[ref.idx].x = [nxMin, nxMax];
          }
          if (!self.panelZooms[ref.idx]) self.panelZooms[ref.idx] = {};
          self.panelZooms[ref.idx].y = [nyMin, nyMax];
          self.redrawAll();
          return;
        }
      }

      if (p.x < g.pad.l || p.x > g.pad.l + g.pw || p.y < g.pad.t || p.y > g.pad.t + g.ph) {
        tip.classList.remove("visible");
        if (self.hoverX != null || self.hover2D != null) { self.hoverX = null; self.hover2D = null; self.redrawAll(); }
        return;
      }

      if (self.mode === "caliper" && self.caliper && self.caliper.panelIdx === ref.idx && !self.caliper.locked) {
        self.caliper.p2 = self._snapXYPoint(ref, p.x, p.y, ev.altKey);
        self.redrawAll();
        return;
      }

      var rowsHtml = [];
      if (ref.spec.type === "scatter") {
        var spPt = self._snapXYPoint(ref, p.x, p.y, false);
        self.hoverX = null;
        if (spPt && spPt.series) {
          self.hover2D = { panelIdx: ref.idx, x: spPt.x, y: spPt.y, yAxis: spPt.yAxis };
          rowsHtml.push("<div><strong>" + escHtml(spPt.series) + (spPt.label ? " · " + escHtml(spPt.label) : "") + "</strong></div>");
          rowsHtml.push("<div>" + escHtml(ref.spec.x_label || "X") + ": <strong>" + fmtNum(spPt.x, 4) + "</strong></div>");
          rowsHtml.push("<div>" + escHtml(ref.spec.y_label || "Y") + ": <strong>" + fmtNum(spPt.y, 4) + "</strong></div>");
        } else {
          self.hover2D = null;
        }
        self._drawXYPanel(ref);
      } else {
        var curX = g.fromX(p.x);
        self.hoverX = curX;
        self.hover2D = null;
        var layout2 = self.getPanels();
        if (layout2.shareX) self.redrawAll();
        else self._drawXYPanel(ref);

        var pinDx = (self.pinnedX != null && !self.psdMode) ? (curX - self.pinnedX) : null;
        rowsHtml.push(
          "<div><strong>" + escHtml(self.psdMode && ref.spec.is_timeseries ? "f" : (ref.spec.x_label || "X")) +
          " = " + fmtNum(curX, 4) + "</strong>" +
          (pinDx != null ? (' <span class="dyn-tip-delta">(Δx ' + (pinDx >= 0 ? "+" : "") + fmtNum(pinDx, 3) + ")</span>") : "") +
          "</div>"
        );
        g.series.forEach(function (s) {
          if (s.hidden || !s.x.length) return;
          var ni = nearestIndex(s.x, curX);
          if (ni < 0) return;
          var yv = s.y[ni];
          if (yv == null || !isFinite(yv)) return;
          var deltaTxt = "";
          if (self.pinnedX != null && !self.psdMode) {
            var pi = nearestIndex(s.x, self.pinnedX);
            if (pi >= 0 && s.y[pi] != null && isFinite(s.y[pi])) {
              var dy = yv - s.y[pi];
              deltaTxt = ' <span class="dyn-tip-delta">(Δ ' + (dy >= 0 ? "+" : "") + fmtNum(dy, 3) + ")</span>";
            }
          }
          var uSuffix = s.yAxis === 2 ? (ref.spec.y2_unit ? " " + escHtml(ref.spec.y2_unit) : "") : (ref.spec.y_unit ? " " + escHtml(ref.spec.y_unit) : "");
          rowsHtml.push(
            '<div><span class="dyn-tip-dot" style="background:' + s.color + '"></span>' +
            escHtml(s.name) + ": <strong>" + fmtNum(yv, 4) + uSuffix + "</strong>" + deltaTxt + "</div>"
          );
        });
      }
      if (rowsHtml.length) placeTip(p, rowsHtml.join(""));
      else tip.classList.remove("visible");
    });

    cvs.addEventListener("mouseup", function (ev) {
      if (!ref.drag) return;
      var d = ref.drag;
      ref.drag = null;
      if (d.kind === "orbit3d") return;
      var g = ref.geom;
      if (!g || g.type !== "xy") return;

      if (d.kind === "zoom") {
        var dxPix = Math.abs(d.x1 - d.x0);
        var dyPix = Math.abs(d.y1 - d.y0);
        if (dxPix < 5 && dyPix < 5) {
          if (!self.psdMode && ref.spec.type !== "scatter") {
            var cx = g.fromX(d.x0);
            if (self.pinnedX != null && Math.abs(g.toX(self.pinnedX) - d.x0) < 10) self.pinnedX = null;
            else self.pinnedX = cx;
            self.redrawAll();
          }
          return;
        }
        var xa = g.fromX(d.x0), xb = g.fromX(d.x1);
        var nx0 = Math.min(xa, xb), nx1 = Math.max(xa, xb);
        if (nx1 > nx0) {
          self.pushZoomSnapshot();
          var layout = self.getPanels();
          if (layout.shareX && !d.box2d) {
            self.sharedXZoom = [nx0, nx1];
          } else {
            if (!self.panelZooms[ref.idx]) self.panelZooms[ref.idx] = {};
            self.panelZooms[ref.idx].x = [nx0, nx1];
            if (d.box2d && dyPix >= 8) {
              var ny1 = g.fromY(Math.min(d.y0, d.y1));
              var ny0 = g.fromY(Math.max(d.y0, d.y1));
              if (ny1 > ny0) self.panelZooms[ref.idx].y = [ny0, ny1];
            }
          }
        }
        self.redrawAll();
      }
    });

    cvs.addEventListener("mouseleave", function () {
      tip.classList.remove("visible");
      if (ref.drag) { ref.drag = null; }
      if (self.hoverX != null || self.hover2D != null) { self.hoverX = null; self.hover2D = null; self.redrawAll(); }
    });

    cvs.addEventListener("dblclick", function () {
      var g = ref.geom;
      if (g && (g.type === "surface3d" || g.type === "wind3d" || g.type === "curve3d" || g.type === "tensor3d")) {
        self.cam3d = { yaw: -0.68, pitch: 0.46, zoom: 1.0 };
        self.redrawAll();
        return;
      }
      self.resetZoom();
    });

    cvs.addEventListener("wheel", function (ev) {
      var g = ref.geom;
      if (!g) return;
      if (g.type === "surface3d" || g.type === "wind3d" || g.type === "curve3d" || g.type === "tensor3d") {
        if (!ev.ctrlKey && !ev.altKey && !self.inFullscreen) return;
        ev.preventDefault();
        var zf = ev.deltaY > 0 ? 0.9 : 1.11;
        self.cam3d.zoom = Math.max(0.55, Math.min(2.4, self.cam3d.zoom * zf));
        self.redrawAll();
        return;
      }
      if (g.type !== "xy") return;
      // Zoom on Ctrl/Alt+wheel normally, or bare wheel in fullscreen
      if (!ev.ctrlKey && !ev.altKey && !self.inFullscreen) return;
      ev.preventDefault();
      var p = relPos(ev);
      if (p.x < g.pad.l || p.x > g.pad.l + g.pw) return;
      var factor = ev.deltaY > 0 ? 1.25 : 0.8;
      var cx = g.fromX(p.x);
      var nx0, nx1;
      if (g.isLogX) {
        var lcx = Math.log10(cx), l0 = Math.log10(g.xMin), l1 = Math.log10(g.xMax);
        nx0 = Math.pow(10, lcx - (lcx - l0) * factor);
        nx1 = Math.pow(10, lcx + (l1 - lcx) * factor);
      } else {
        nx0 = cx - (cx - g.xMin) * factor;
        nx1 = cx + (g.xMax - cx) * factor;
      }
      self.pushZoomSnapshot();
      var layout = self.getPanels();
      if (layout.shareX) self.sharedXZoom = [nx0, nx1];
      else {
        if (!self.panelZooms[ref.idx]) self.panelZooms[ref.idx] = {};
        self.panelZooms[ref.idx].x = [nx0, nx1];
      }
      self.redrawAll();
    }, { passive: false });
  };

  /* Live visible-window statistics ribbon */
  DynamicFigure.prototype._updateStatsRibbon = function () {
    if (!this.statsEl) return;
    var chips = [];
    // Show caliper summary first if active
    if (this.caliper && this.caliper.p1 && this.caliper.p2) {
      var a = this.caliper.p1, b = this.caliper.p2;
      var dx = b.x - a.x, dy = b.y - a.y;
      var extra = "";
      if (a.x > 0 && b.x > 0 && a.y > 0 && b.y > 0 && Math.abs(Math.log(b.x / a.x)) > 1e-9) {
        extra = " · α=" + (Math.log(b.y / a.y) / Math.log(b.x / a.x)).toFixed(2);
      } else if (Math.abs(dx) > 1e-12) {
        extra = " · slope=" + fmtNum(dy / dx, 3);
      }
      chips.push(
        '<span class="dyn-stat-chip dyn-stat-caliper"><strong>Caliper Δ:</strong> ' +
        "Δx=" + fmtNum(dx, 3) + " · Δy=" + fmtNum(dy, 3) + extra + "</span>"
      );
    }

    // Compute visible stats for up to 3 primary visible series across mounted XY panels
    var added = 0;
    for (var pi = 0; pi < this.panelRefs.length && added < 3; pi++) {
      var ref = this.panelRefs[pi];
      var g = ref.geom;
      if (!g) continue;
      if (g.type === "xy") {
        for (var si = 0; si < g.series.length && added < 3; si++) {
          var s = g.series[si];
          if (s.hidden) continue;
          var vals = [];
          for (var k = 0; k < Math.min(s.x.length, s.y.length); k++) {
            var xv = s.x[k], yv = s.y[k];
            if (xv == null || yv == null || !isFinite(xv) || !isFinite(yv)) continue;
            if (xv < g.xMin || xv > g.xMax) continue;
            vals.push(yv);
          }
          if (!vals.length) continue;
          var sum = 0, sum2 = 0, mn = Infinity, mx = -Infinity;
          for (var j = 0; j < vals.length; j++) {
            var v = vals[j]; sum += v; sum2 += v * v;
            if (v < mn) mn = v; if (v > mx) mx = v;
          }
          var mean = sum / vals.length;
          var rms = Math.sqrt(sum2 / vals.length);
          chips.push(
            '<span class="dyn-stat-chip">' +
            '<span class="dyn-tip-dot" style="background:' + s.color + '"></span>' +
            "<strong>" + escHtml(s.name) + ":</strong> " +
            "mean " + fmtNum(mean, 3) + " · rms " + fmtNum(rms, 3) +
            " · [" + fmtNum(mn, 3) + ", " + fmtNum(mx, 3) + "]" +
            "</span>"
          );
          added++;
        }
      } else if (g.type === "heatmap" || g.type === "surface3d") {
        chips.push(
          '<span class="dyn-stat-chip"><strong>' + (g.type === "surface3d" ? "3D Surface" : "Map") + ' Range:</strong> min ' +
          fmtNum(g.zMin, 3) + " · max " + fmtNum(g.zMax, 3) +
          (ref.spec.z_unit ? " " + escHtml(ref.spec.z_unit) : "") +
          (g.isLogZ ? " (log)" : "") + "</span>"
        );
        added++;
      } else if (g.type === "wind3d") {
        chips.push(
          '<span class="dyn-stat-chip"><strong>3D Wind Column:</strong> ' +
          (g.pickPts ? g.pickPts.length : 0) + " layers · Drag to orbit</span>"
        );
        added++;
      } else if (g.type === "tensor3d") {
        chips.push(
          '<span class="dyn-stat-chip"><strong>3D Tensor:</strong> ' +
          g.nM + "×" + g.nM + " @ τ=" + fmtNum(g.lagMs, 3) + " ms</span>"
        );
        added++;
      } else if (g.type === "bar" && g.series.length) {
        var bs = g.series[0];
        var bvals = bs.values.filter(function (v) { return v != null && isFinite(v); });
        if (bvals.length) {
          var bmn = Math.min.apply(null, bvals), bmx = Math.max.apply(null, bvals);
          chips.push(
            '<span class="dyn-stat-chip"><span class="dyn-tip-dot" style="background:' + bs.color + '"></span>' +
            "<strong>" + escHtml(bs.name) + ":</strong> min " + fmtNum(bmn, 3) + " · max " + fmtNum(bmx, 3) + "</span>"
          );
          added++;
        }
      }
    }

    var has3DPanel = this.panelRefs.some(function (r) {
      return r.spec.type === "surface3d" || r.spec.type === "wind3d" || r.spec.type === "curve3d" || r.spec.type === "tensor3d";
    });
    var hint = this.mode === "caliper"
      ? "Click two points to measure Δ"
      : (has3DPanel
        ? "Drag to orbit 3D · Ctrl+scroll zoom · Dbl-click reset 3D"
        : (this.panelRefs.some(function (r) { return r.spec.type === "heatmap"; })
          ? "Hover cell · Click to pin 1D slices"
          : "Drag zoom · Shift+drag 2D · Click pin · Dbl-click reset"));
    chips.push('<span class="dyn-stat-hint muted">' + hint + "</span>");
    this.statsEl.innerHTML = chips.join("");
  };

  /* Snapshot PNG export of the current interactive canvas view */
  DynamicFigure.prototype.exportSnapshotPNG = function () {
    var tc = themeColors();
    var refs = this.panelRefs;
    if (!refs.length) return;
    var layout = this.getPanels();
    var cols = this.focusedPanel >= 0 ? 1 : layout.cols;
    var rows = Math.ceil(refs.length / cols);
    var cw = refs[0].canvas.width;
    var ch = refs[0].canvas.height;
    var hdrH = 66, footH = 44, gap = 16;
    var out = document.createElement("canvas");
    out.width = cols * cw + (cols + 1) * gap;
    out.height = hdrH + rows * ch + (rows + 1) * gap + footH;
    var ctx = out.getContext("2d");
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.fillStyle = tc.text;
    ctx.font = "700 24px Inter, -apple-system, sans-serif";
    ctx.fillText(this.title, gap, 40);

    refs.forEach(function (ref, i) {
      var r = Math.floor(i / cols), c = i % cols;
      var x = gap + c * (cw + gap);
      var y = hdrH + gap + r * (ch + gap);
      ctx.drawImage(ref.canvas, x, y, cw, ch);
    });

    ctx.fillStyle = tc.muted;
    ctx.font = "18px ui-monospace, monospace";
    ctx.fillText("cacao-work AO Knowledge Repository · Interactive Snapshot", gap, out.height - 16);

    out.toBlob(function (blob) {
      if (blob) downloadBlob(blob, this.slugName + "_interactive.png");
    }.bind(this), "image/png");
  };

  /* Export currently visible / zoomed data as CSV */
  DynamicFigure.prototype.exportCSV = function () {
    var lines = [];
    this.panelRefs.forEach(function (ref, pi) {
      var g = ref.geom;
      if (!g) return;
      if (this.panelRefs.length > 1) {
        lines.push("# Panel " + (pi + 1) + ": " + (ref.spec.title || ""));
      }
      if (g.type === "xy") {
        var vis = g.series.filter(function (s) { return !s.hidden; });
        if (!vis.length) return;
        // Check if shared x length
        var shared = vis.every(function (s) { return s.x.length === vis[0].x.length; });
        if (shared) {
          var hdr = [ref.spec.x_label || "x"].concat(vis.map(function (s) { return s.name; }));
          lines.push(hdr.map(function (c) { return '"' + String(c).replace(/"/g, '""') + '"'; }).join(","));
          for (var k = 0; k < vis[0].x.length; k++) {
            var xv = vis[0].x[k];
            if (xv < g.xMin || xv > g.xMax) continue;
            var row = [xv];
            vis.forEach(function (s) { row.push(s.y[k] == null ? "" : s.y[k]); });
            lines.push(row.join(","));
          }
        } else {
          lines.push("series,x,y");
          vis.forEach(function (s) {
            for (var k = 0; k < Math.min(s.x.length, s.y.length); k++) {
              if (s.x[k] < g.xMin || s.x[k] > g.xMax) continue;
              lines.push('"' + s.name.replace(/"/g, '""') + '",' + s.x[k] + "," + s.y[k]);
            }
          });
        }
      } else if (g.type === "bar") {
        var hdrB = ["category"].concat(g.series.map(function (s) { return s.name; }));
        lines.push(hdrB.map(function (c) { return '"' + String(c).replace(/"/g, '""') + '"'; }).join(","));
        g.cats.forEach(function (cat, ci) {
          var row = ['"' + String(cat).replace(/"/g, '""') + '"'];
          g.series.forEach(function (s) { row.push(s.values[ci] == null ? "" : s.values[ci]); });
          lines.push(row.join(","));
        });
      } else if (g.type === "heatmap" || g.type === "surface3d") {
        lines.push(["y \\ x"].concat(g.xs || []).join(","));
        var zg = g.z || [];
        for (var j = 0; j < (g.ys || []).length; j++) {
          lines.push([g.ys[j]].concat(zg[j] || []).join(","));
        }
      } else if (g.type === "wind3d") {
        lines.push("series,label,vx_mps,vy_mps,speed_mps,z_km");
        (g.pickPts || []).forEach(function (pt) {
          lines.push('"' + String(pt.series).replace(/"/g, '""') + '","' + String(pt.label).replace(/"/g, '""') + '",' + pt.vx + "," + pt.vy + "," + pt.speed + "," + pt.z);
        });
      } else if (g.type === "curve3d") {
        lines.push("series,x,y,z");
        (g.pickPts || []).forEach(function (pt) {
          lines.push('"' + String(pt.series).replace(/"/g, '""') + '",' + pt.x + "," + pt.y + "," + pt.z);
        });
      } else if (g.type === "tensor3d") {
        lines.push("# Active 2D Slice tau_ms=" + g.lagMs);
        lines.push(["out \\ in"].concat(g.modeLabels || []).join(","));
        for (var i = 0; i < g.nM; i++) {
          lines.push([(g.modeLabels && g.modeLabels[i]) || i].concat(g.curMat[i] || []).join(","));
        }
      }
    }, this);
    if (!lines.length) return;
    downloadBlob(new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" }), this.slugName + ".csv");
  };

  function hydrateCard(card) {
    if (card.dataset.dynMounted === "1") return;
    var specEl = card.querySelector("script.dyn-chart-spec");
    if (!specEl) return;
    try {
      var spec = JSON.parse(specEl.textContent || "{}");
      card.dataset.dynMounted = "1";
      new DynamicFigure(card, spec);
    } catch (e) {
      // Fallback cleanly to static image if spec parse fails
      var live = card.querySelector(".dyn-fig-live");
      var stat = card.querySelector(".dyn-fig-static");
      if (live) live.classList.add("hidden");
      if (stat) stat.classList.remove("hidden");
    }
  }

  function initDynamicCharts() {
    var cards = Array.prototype.slice.call(document.querySelectorAll(".dyn-fig-card"));
    if (!cards.length) return;

    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (en) {
          if (en.isIntersecting) {
            hydrateCard(en.target);
            io.unobserve(en.target);
          }
        });
      }, { rootMargin: "320px 0px" });
      cards.forEach(function (c) { io.observe(c); });
    } else {
      cards.forEach(hydrateCard);
    }

    window.addEventListener("cacao:themechange", function () {
      INSTANCES.forEach(function (inst) { inst.redrawAll(); });
    });

    var resizeTimer = null;
    window.addEventListener("resize", function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        INSTANCES.forEach(function (inst) { inst.redrawAll(); });
      }, 90);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initDynamicCharts);
  } else {
    initDynamicCharts();
  }
})();
