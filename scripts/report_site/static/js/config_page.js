/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */
/* Configuration page: GUI tabs, Interactive SVG Optical Train Schematic & .bench Explorer. */

(function() {
  /* --- 1. cacaosim-CTRL GUI Tabs --- */
  document.querySelectorAll(".gui-tabs").forEach(function(wrap) {
    var btns = Array.from(wrap.querySelectorAll(".tab-btn"));
    var panels = Array.from(wrap.querySelectorAll(".tab-panel"));
    btns.forEach(function(b) {
      b.addEventListener("click", function() {
        var target = b.getAttribute("data-tab");
        btns.forEach(function(x) { x.classList.toggle("active", x === b); });
        panels.forEach(function(p) {
          p.classList.toggle("active", p.getAttribute("data-panel") === target);
        });
      });
    });
  });

  /* --- 2. .bench Cards / Flat Table Filter --- */
  var benchGrid = document.getElementById("bench-card-grid");
  var flatWrap = document.getElementById("bench-flat-wrap");
  var flatTable = document.getElementById("bench-flat-table");
  var bSearch = document.getElementById("bench-search");
  var bBtns = Array.from(document.querySelectorAll("[data-bench-cat]"));
  var btnCards = document.getElementById("bench-view-cards");
  var btnTable = document.getElementById("bench-view-table");
  var activeCat = "all";

  function filterBench() {
    if (!benchGrid) return;
    var q = bSearch ? bSearch.value.toLowerCase().trim() : "";
    benchGrid.querySelectorAll(".bench-card").forEach(function(card) {
      var cat = (card.getAttribute("data-cat") || "").toLowerCase();
      var txt = (card.innerText || "").toLowerCase();
      var ok = (activeCat === "all" || cat === activeCat) &&
        (q === "" || txt.indexOf(q) !== -1);
      card.classList.toggle("hidden", !ok);
    });
    if (flatTable) {
      flatTable.querySelectorAll("tbody tr.bench-flat-row").forEach(function(tr) {
        var cat = (tr.getAttribute("data-cat") || "").toLowerCase();
        var txt = (tr.innerText || "").toLowerCase();
        var ok = (activeCat === "all" || cat === activeCat) &&
          (q === "" || txt.indexOf(q) !== -1);
        tr.classList.toggle("hidden", !ok);
      });
    }
  }

  function setView(mode) {
    if (!benchGrid) return;
    var isTable = mode === "table";
    benchGrid.classList.toggle("hidden", isTable);
    if (flatWrap) flatWrap.classList.toggle("hidden", !isTable);
    if (btnCards) btnCards.classList.toggle("active", !isTable);
    if (btnTable) btnTable.classList.toggle("active", isTable);
  }

  if (benchGrid) {
    if (btnCards) btnCards.addEventListener("click", function() { setView("cards"); });
    if (btnTable) btnTable.addEventListener("click", function() { setView("table"); });
    bBtns.forEach(function(btn) {
      btn.addEventListener("click", function() {
        activeCat = btn.getAttribute("data-bench-cat") || "all";
        bBtns.forEach(function(b) { b.classList.toggle("active", b === btn); });
        filterBench();
      });
    });
    if (bSearch) bSearch.addEventListener("input", filterBench);
  }

  /* --- 3. Interactive SVG Optical Train Schematic --- */
  var topoEl = document.getElementById("bench-topology-data");
  var stageEl = document.getElementById("bench-svg-stage");
  var inspEl = document.getElementById("bench-inspector");
  var hideDiagCb = document.getElementById("bench-hide-diag");
  var bandBtns = Array.from(document.querySelectorAll("[data-beam-band]"));

  if (!topoEl || !stageEl) return;
  var nodes = [];
  try { nodes = JSON.parse(topoEl.textContent || "[]"); } catch (e) { return; }
  if (nodes.length < 2) return;

  var activeBand = "all";
  var selectedHdr = "";

  function escHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function classifyBand(node) {
    var h = (node.header || "").toLowerCase();
    var ins = (node.in_streams || []).join(" ").toLowerCase();
    var outs = (node.out_streams || []).join(" ").toLowerCase();
    var all = h + " " + ins + " " + outs;
    if (h.indexOf("raw") !== -1 || h.indexOf("_stg1") !== -1 && node.category === "fpcam") return "diag";
    if (all.indexOf("wfs_nir") !== -1 || all.indexOf("nir_pyrwfs") !== -1 || all.indexOf("b_nir_wfs") !== -1) return "j";
    if (all.indexOf("lowfs") !== -1 || all.indexOf("coro") !== -1 || all.indexOf("nir_final") !== -1 || all.indexOf("b_nir_sci") !== -1) return "h";
    if (all.indexOf("vis") !== -1) return "vis";
    return "poly";
  }

  function isDiagnosticNode(node) {
    var h = (node.header || "").toLowerCase();
    return node.category === "fpcam" && (h.indexOf("_raw") !== -1 || h.indexOf("_stg1") !== -1);
  }

  function isBypassed(node) {
    var p = node.params || {};
    return p.enabled === "0" || p.enable === "0" || p.deployed === "0" || p.bypass === "1";
  }

  function bandColor(band) {
    if (band === "j") return "#f59e0b";
    if (band === "vis") return "#0ea5e9";
    if (band === "h") return "#10b981";
    if (band === "diag") return "#94a3b8";
    return "#7c3aed";
  }

  function catGlyph(cat) {
    if (cat === "bench") return "PUP";
    if (cat === "dm") return "DM";
    if (cat === "pyrwfs") return "PyWFS";
    if (cat === "splitter") return "BS";
    if (cat === "coro") return "CORO";
    if (cat === "adc") return "ADC";
    if (cat === "ttm") return "TTM";
    if (cat === "fpcam") return "CAM";
    if (cat === "optic") return "OPT";
    return cat.toUpperCase().slice(0, 5);
  }

  function renderBenchSvg() {
    var hideDiag = !!(hideDiagCb && hideDiagCb.checked);
    var visNodes = nodes.filter(function(n) { return !hideDiag || !isDiagnosticNode(n); });
    if (!visNodes.length) return;

    /* Build directed beam edges from out_streams -> in_streams */
    var producerOf = {};
    visNodes.forEach(function(n) {
      (n.out_streams || []).forEach(function(st) {
        if (st.indexOf("b_") === 0 || st.indexOf("csim_") === 0) producerOf[st] = n.header;
      });
    });

    var edges = [];
    var adj = {};
    var revAdj = {};
    visNodes.forEach(function(n) { adj[n.header] = []; revAdj[n.header] = []; });
    visNodes.forEach(function(n) {
      (n.in_streams || []).forEach(function(st) {
        var src = producerOf[st];
        if (src && src !== n.header && adj[src]) {
          edges.push({ src: src, dst: n.header, stream: st, band: classifyBand(n) });
          adj[src].push(n.header);
          revAdj[n.header].push(src);
        }
      });
    });

    /* Longest-path topological column assignment */
    var col = {};
    visNodes.forEach(function(n) { col[n.header] = 0; });
    for (var pass = 0; pass < visNodes.length; pass++) {
      edges.forEach(function(e) {
        if (col[e.dst] <= col[e.src]) col[e.dst] = col[e.src] + 1;
      });
    }

    /* Lane assignment: diag=0, poly/h spine=1, j-arm=2, vis-arm=3, lowfs=2 */
    function laneOf(n) {
      var b = classifyBand(n);
      var h = (n.header || "").toLowerCase();
      if (isDiagnosticNode(n)) return 0;
      if (b === "j") return 2;
      if (h.indexOf("lowfs") !== -1) return 2;
      if (b === "vis") return 3;
      return 1;
    }

    /* Group by (col, lane) to prevent overlaps */
    var usedSlot = {};
    var pos = {};
    var nodeW = 136, nodeH = 54, gapX = 42, gapY = 34, padX = 22, padY = 26;
    var maxC = 0, maxR = 0;

    visNodes.forEach(function(n) {
      var c = col[n.header] || 0;
      var r = laneOf(n);
      while (usedSlot[c + ":" + r]) r += 1;
      usedSlot[c + ":" + r] = n.header;
      pos[n.header] = {
        x: padX + c * (nodeW + gapX),
        y: padY + r * (nodeH + gapY),
        c: c,
        r: r
      };
      if (c > maxC) maxC = c;
      if (r > maxR) maxR = r;
    });

    var svgW = Math.max(760, padX * 2 + (maxC + 1) * nodeW + maxC * gapX);
    var svgH = Math.max(250, padY * 2 + (maxR + 1) * nodeH + maxR * gapY);

    /* Compute highlighted upstream/downstream sets if a node is selected */
    var focusSet = null;
    if (selectedHdr && pos[selectedHdr]) {
      focusSet = {};
      focusSet[selectedHdr] = true;
      var qUp = [selectedHdr];
      while (qUp.length) {
        var curU = qUp.pop();
        (revAdj[curU] || []).forEach(function(p) { if (!focusSet[p]) { focusSet[p] = true; qUp.push(p); } });
      }
      var qDn = [selectedHdr];
      while (qDn.length) {
        var curD = qDn.pop();
        (adj[curD] || []).forEach(function(c2) { if (!focusSet[c2]) { focusSet[c2] = true; qDn.push(c2); } });
      }
    }

    function nodeMatchesBand(n) {
      if (activeBand === "all") return true;
      var b = classifyBand(n);
      return b === "poly" || b === activeBand;
    }

    var edgeSvg = edges.map(function(e) {
      var p1 = pos[e.src], p2 = pos[e.dst];
      if (!p1 || !p2) return "";
      var x1 = p1.x + nodeW, y1 = p1.y + nodeH / 2;
      var x2 = p2.x, y2 = p2.y + nodeH / 2;
      var mx = (x1 + x2) / 2;
      var bCol = bandColor(e.band);
      var dimBand = activeBand !== "all" && e.band !== "poly" && e.band !== activeBand;
      var dimFocus = focusSet && !(focusSet[e.src] && focusSet[e.dst]);
      var op = (dimBand || dimFocus) ? "0.18" : "0.9";
      var sw = (focusSet && focusSet[e.src] && focusSet[e.dst]) ? "3" : "2.1";
      var dash = e.band === "diag" ? ' stroke-dasharray="5 3"' : "";
      return '<path class="bench-svg-edge" d="M' + x1 + "," + y1 + " C" + mx + "," + y1 + " " + mx + "," + y2 + " " + x2 + "," + y2 +
        '" fill="none" stroke="' + bCol + '" stroke-width="' + sw + '" opacity="' + op + '"' + dash +
        ' marker-end="url(#bench-arrow)"><title>' + escHtml(e.src + " -> " + e.dst + " (" + e.stream + ")") + "</title></path>";
    }).join("");

    var nodeSvg = visNodes.map(function(n) {
      var p = pos[n.header];
      var b = classifyBand(n);
      var colB = bandColor(b);
      var byp = isBypassed(n);
      var isSel = n.header === selectedHdr;
      var dim = (activeBand !== "all" && !nodeMatchesBand(n)) || (focusSet && !focusSet[n.header]);
      var op = dim ? "0.28" : (byp ? "0.62" : "1");
      var shortTitle = n.id && n.id !== n.category ? n.id : n.header;
      if (shortTitle.length > 17) shortTitle = shortTitle.slice(0, 16) + "\u2026";
      var customBadge = (n.nondef && n.nondef.length)
        ? '<rect x="' + (nodeW - 36) + '" y="5" width="31" height="14" rx="7" fill="' + colB + '"></rect>' +
          '<text x="' + (nodeW - 20.5) + '" y="15" text-anchor="middle" font-size="8.5" font-weight="700" fill="#ffffff">' + n.nondef.length + " mod</text>"
        : (byp ? '<text x="' + (nodeW - 6) + '" y="15" text-anchor="end" font-size="8.5" font-weight="700" fill="#94a3b8">OUT</text>' : "");
      return '<g class="bench-svg-node' + (isSel ? " is-selected" : "") + '" data-hdr="' + escHtml(n.header) +
        '" transform="translate(' + p.x + "," + p.y + ')" opacity="' + op + '" tabindex="0" role="button" aria-label="Inspect ' + escHtml(n.header) + '">' +
        '<rect width="' + nodeW + '" height="' + nodeH + '" rx="9" class="bench-node-rect" stroke="' +
        (isSel ? "#f59e0b" : colB) + '" stroke-width="' + (isSel ? "2.8" : "1.7") + '"' +
        (byp ? ' stroke-dasharray="4 3"' : "") + "></rect>" +
        '<rect x="0" y="0" width="5" height="' + nodeH + '" rx="3" fill="' + colB + '"></rect>' +
        '<text x="12" y="17" class="bench-node-cat" fill="' + colB + '">' + escHtml(catGlyph(n.category)) + "</text>" +
        customBadge +
        '<text x="12" y="34" class="bench-node-name">' + escHtml(shortTitle) + "</text>" +
        '<text x="12" y="47" class="bench-node-sub">[' + escHtml(n.header.slice(0, 20)) + "]</text>" +
        "</g>";
    }).join("");

    stageEl.innerHTML =
      '<svg class="bench-svg" viewBox="0 0 ' + svgW + " " + svgH + '" width="' + svgW + '" height="' + svgH + '" role="img" aria-label="Interactive Optical Bench Schematic">' +
      "<defs>" +
        '<marker id="bench-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="currentColor" opacity="0.6"></path></marker>' +
      "</defs>" +
      edgeSvg + nodeSvg +
      "</svg>";

    stageEl.querySelectorAll(".bench-svg-node").forEach(function(g) {
      function select() {
        var hdr = g.getAttribute("data-hdr") || "";
        selectedHdr = (selectedHdr === hdr) ? "" : hdr;
        renderBenchSvg();
        renderInspector();
      }
      g.addEventListener("click", select);
      g.addEventListener("keydown", function(ev) {
        if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); select(); }
      });
    });
  }

  function renderInspector() {
    if (!inspEl) return;
    if (!selectedHdr) {
      inspEl.innerHTML = '<span class="muted">Click any optical element above to inspect its beam connections, parameters, and custom overrides.</span>';
      return;
    }
    var n = nodes.find(function(x) { return x.header === selectedHdr; });
    if (!n) return;
    var nondefSet = {};
    (n.nondef || []).forEach(function(k) { nondefSet[k] = true; });
    var pKeys = Object.keys(n.params || {});
    var pills = pKeys.slice(0, 14).map(function(k) {
      var cls = nondefSet[k] ? "param-pill param-pill-diff" : "param-pill";
      return '<span class="' + cls + '"><code>' + escHtml(k) + "=" + escHtml(n.params[k]) + "</code></span>";
    }).join("");
    if (pKeys.length > 14) pills += '<span class="param-pill">+' + (pKeys.length - 14) + " more</span>";
    var inStr = (n.in_streams || []).length ? n.in_streams.join(", ") : "\u2014";
    var outStr = (n.out_streams || []).length ? n.out_streams.join(", ") : "\u2014";
    inspEl.innerHTML =
      '<div class="bench-insp-hdr">' +
        '<div><strong><code>[' + escHtml(n.header) + "]</code></strong> " +
        '<span class="metric-pill">' + escHtml(n.category) + "</span> " +
        '<span class="muted">in: <code>' + escHtml(inStr) + "</code> &rarr; out: <code>" + escHtml(outStr) + "</code></span></div>" +
        '<div class="toolbar-group">' +
          '<button type="button" class="btn-sm" id="bench-insp-jump">Filter .bench Cards &darr;</button>' +
          '<button type="button" class="btn-sm" id="bench-insp-clear">Clear Selection</button>' +
        "</div>" +
      "</div>" +
      '<div class="param-list" style="margin-top:0.45rem;">' + pills + "</div>";

    var jumpBtn = document.getElementById("bench-insp-jump");
    var clrBtn = document.getElementById("bench-insp-clear");
    if (jumpBtn && bSearch) {
      jumpBtn.addEventListener("click", function() {
        activeCat = "all";
        bBtns.forEach(function(b) { b.classList.toggle("active", b.getAttribute("data-bench-cat") === "all"); });
        bSearch.value = n.header;
        filterBench();
        if (benchGrid) benchGrid.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    }
    if (clrBtn) {
      clrBtn.addEventListener("click", function() {
        selectedHdr = "";
        renderBenchSvg();
        renderInspector();
      });
    }
  }

  bandBtns.forEach(function(b) {
    b.addEventListener("click", function() {
      activeBand = b.getAttribute("data-beam-band") || "all";
      bandBtns.forEach(function(x) { x.classList.toggle("active", x === b); });
      renderBenchSvg();
    });
  });
  if (hideDiagCb) hideDiagCb.addEventListener("change", renderBenchSvg);
  window.addEventListener("cacao:themechange", renderBenchSvg);

  renderBenchSvg();
})();
