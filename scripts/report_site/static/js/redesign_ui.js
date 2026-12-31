/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

/* Redesign Interactive UI Controller:
   - Live 4-Preset Hero Switcher (front page)
   - Clickable Subaru AO3k + SCExAO Optical Bench SVG + Node Inspector
   - Drag-to-Wipe Before/After Optical Comparator
   - Visual Technical Report Filter Chips + Cards/Table View Toggle
   - Interactive Lab Dataset Preset Retargeter */

(function() {
  "use strict";

  function parseJsonEl(el) {
    if (!el) return null;
    try { return JSON.parse(el.textContent || ""); } catch (e) { return null; }
  }

  function escHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* 1. Live 4-Preset Hero Switcher */
  var presetBar = document.getElementById("hero-preset-bar");
  var presetData = parseJsonEl(document.getElementById("hero-presets-data"));
  if (presetBar && Array.isArray(presetData) && presetData.length) {
    var btns = Array.from(presetBar.querySelectorAll("[data-hero-preset]"));
    var elBadge = document.getElementById("hero-sc-badge");
    var elSlugLink = document.getElementById("hero-sc-slug-link");
    var elOptLink = document.getElementById("hero-sc-opt-link");
    var elOpenBtn = document.getElementById("hero-sc-open-btn");
    var elMediaWrap = document.getElementById("hero-sc-media");
    var elStatRow = document.getElementById("hero-sc-stats");

    function applyHeroPreset(idx) {
      var p = presetData[idx];
      if (!p) return;
      btns.forEach(function(b, i) {
        var on = i === idx;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      if (elBadge && p.badge_html) elBadge.innerHTML = p.badge_html;
      if (elSlugLink) {
        elSlugLink.href = p.report_href;
        elSlugLink.innerHTML = "<strong>" + escHtml(p.display_name) + "</strong>";
        elSlugLink.title = p.slug;
      }
      if (elOptLink) elOptLink.href = p.optical_href;
      if (elOpenBtn) {
        elOpenBtn.href = p.report_href;
        elOpenBtn.textContent = "Open " + p.short_label + " Report";
      }
      if (elMediaWrap) {
        if (p.video_src) {
          elMediaWrap.innerHTML =
            '<a class="hero-media-frame" href="' + escHtml(p.optical_href) + '" ' +
            'title="Open Optical Performance &amp; interactive telemetry">' +
            '<video autoplay loop muted playsinline preload="metadata"' +
            (p.poster_src ? ' poster="' + escHtml(p.poster_src) + '"' : "") + ">" +
            '<source src="' + escHtml(p.video_src) + '" type="video/mp4"></video>' +
            '<span class="hero-media-tag">' + escHtml(p.media_tag) + "</span></a>";
        } else if (p.img_src) {
          elMediaWrap.innerHTML =
            '<a class="hero-media-frame" href="' + escHtml(p.optical_href) + '" ' +
            'title="Open Optical Performance report">' +
            '<img src="' + escHtml(p.img_src) + '" alt="' + escHtml(p.display_name) + '">' +
            '<span class="hero-media-tag">' + escHtml(p.media_tag) + "</span></a>";
        }
      }
      if (elStatRow && Array.isArray(p.stats)) {
        elStatRow.innerHTML = p.stats.map(function(st) {
          var dHtml = st.delta
            ? '<span class="hero-delta' + (st.delta_good ? " hero-delta-good" : "") + '">' +
              escHtml(st.delta) + "</span>"
            : "";
          return '<div class="hero-stat"><span class="hero-stat-lbl">' + escHtml(st.label) +
            "</span><strong>" + escHtml(st.value) + "</strong>" + dHtml + "</div>";
        }).join("");
      }
    }

    btns.forEach(function(b) {
      b.addEventListener("click", function() {
        var idx = parseInt(b.getAttribute("data-hero-preset") || "0", 10);
        applyHeroPreset(idx);
      });
    });
  }

  /* 2. Clickable Subaru AO3k + SCExAO Optical Bench SVG */
  document.querySelectorAll('[data-optical-bench="1"]').forEach(function(root) {
    var payload = parseJsonEl(root.querySelector('[data-bench-data="1"]'));
    if (!payload) return;
    var nodes = Array.from(root.querySelectorAll("[data-bench-node]"));
    var inspector = root.querySelector('[data-bench-inspector="1"]');
    var titleEl = root.querySelector('[data-bench-title="1"]');
    var descEl = root.querySelector('[data-bench-desc="1"]');
    var metricsEl = root.querySelector('[data-bench-metrics="1"]');
    var linksEl = root.querySelector('[data-bench-links="1"]');

    function selectNode(key) {
      var d = payload[key];
      if (!d) return;
      nodes.forEach(function(n) {
        n.classList.toggle("active", n.getAttribute("data-bench-node") === key);
      });
      if (inspector && d.color) inspector.style.borderLeftColor = d.color;
      if (titleEl) titleEl.textContent = d.title || "";
      if (descEl) descEl.textContent = d.desc || "";
      if (metricsEl && Array.isArray(d.metrics)) {
        metricsEl.innerHTML = d.metrics.map(function(pair) {
          return '<div class="bench-mini-stat"><span>' + escHtml(pair[0]) +
            "</span><strong>" + escHtml(pair[1]) + "</strong></div>";
        }).join("");
      }
      if (linksEl && Array.isArray(d.links)) {
        linksEl.innerHTML = d.links.map(function(pair) {
          return '<a class="btn-sm" href="' + escHtml(pair[1]) + '">' + escHtml(pair[0]) + "</a>";
        }).join("");
      }
    }

    nodes.forEach(function(n) {
      var key = n.getAttribute("data-bench-node");
      n.addEventListener("click", function() { selectNode(key); });
      n.addEventListener("keydown", function(ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectNode(key);
        }
      });
    });
  });

  /* 3. Drag-to-Wipe Before/After Optical Comparator (Regime Pairs x Consistent Panels) */
  document.querySelectorAll('[data-wipe-widget="1"]').forEach(function(root) {
    var rawData = parseJsonEl(root.querySelector('[data-wipe-data="1"]'));
    var pairs = Array.isArray(rawData) ? rawData : (rawData && Array.isArray(rawData.pairs) ? rawData.pairs : []);
    var panels = (rawData && !Array.isArray(rawData) && Array.isArray(rawData.panels)) ? rawData.panels : [];
    var stage = root.querySelector('[data-wipe-stage="1"]');
    var topLayer = root.querySelector('[data-wipe-top="1"]');
    var divider = root.querySelector('[data-wipe-divider="1"]');
    var leftImg = root.querySelector('[data-wipe-left-img="1"]');
    var rightImg = root.querySelector('[data-wipe-right-img="1"]');
    var leftLbl = root.querySelector('[data-wipe-left-lbl="1"]');
    var rightLbl = root.querySelector('[data-wipe-right-lbl="1"]');
    var pairBtns = Array.from(root.querySelectorAll("[data-wipe-pair], [data-wipe-idx]"));
    var panelBtns = Array.from(root.querySelectorAll("[data-wipe-panel]"));
    if (!stage || !topLayer || !divider) return;

    var activePair = 0;
    var activePanel = 0;
    var curPct = 50;
    var dragging = false;

    function setPct(pct) {
      curPct = Math.max(4, Math.min(96, pct));
      topLayer.style.clipPath = "inset(0 " + (100 - curPct).toFixed(2) + "% 0 0)";
      divider.style.left = curPct.toFixed(2) + "%";
    }

    function syncWipeImages() {
      var p = pairs[activePair];
      if (!p) return;
      var lSrc = p.left_img || "";
      var rSrc = p.right_img || "";
      if (panels.length && panels[activePanel] && p.left_slug && p.right_slug) {
        var fn = panels[activePanel].file;
        lSrc = p.left_slug + "/" + fn;
        rSrc = p.right_slug + "/" + fn;
      }
      if (leftImg && lSrc) { leftImg.src = lSrc; leftImg.alt = p.left_label || ""; }
      if (rightImg && rSrc) { rightImg.src = rSrc; rightImg.alt = p.right_label || ""; }
      if (leftLbl) leftLbl.textContent = p.left_label || "";
      if (rightLbl) rightLbl.textContent = p.right_label || "";
    }

    function updateFromPointer(ev) {
      var rect = stage.getBoundingClientRect();
      if (rect.width <= 0) return;
      var cx = ev.touches && ev.touches.length ? ev.touches[0].clientX : ev.clientX;
      setPct(((cx - rect.left) / rect.width) * 100);
    }

    stage.addEventListener("mousedown", function(ev) {
      dragging = true;
      updateFromPointer(ev);
    });
    window.addEventListener("mousemove", function(ev) {
      if (dragging) updateFromPointer(ev);
    });
    window.addEventListener("mouseup", function() { dragging = false; });
    stage.addEventListener("touchstart", function(ev) {
      dragging = true;
      updateFromPointer(ev);
    }, { passive: true });
    window.addEventListener("touchmove", function(ev) {
      if (dragging) updateFromPointer(ev);
    }, { passive: true });
    window.addEventListener("touchend", function() { dragging = false; });
    stage.addEventListener("keydown", function(ev) {
      if (ev.key === "ArrowLeft") { ev.preventDefault(); setPct(curPct - 5); }
      else if (ev.key === "ArrowRight") { ev.preventDefault(); setPct(curPct + 5); }
    });

    pairBtns.forEach(function(btn) {
      btn.addEventListener("click", function() {
        var raw = btn.getAttribute("data-wipe-pair");
        if (raw === null) raw = btn.getAttribute("data-wipe-idx");
        var idx = parseInt(raw || "0", 10);
        if (!pairs[idx]) return;
        activePair = idx;
        pairBtns.forEach(function(b, i) { b.classList.toggle("active", i === idx); });
        syncWipeImages();
      });
    });

    panelBtns.forEach(function(btn) {
      btn.addEventListener("click", function() {
        var idx = parseInt(btn.getAttribute("data-wipe-panel") || "0", 10);
        if (!panels[idx]) return;
        activePanel = idx;
        panelBtns.forEach(function(b, i) { b.classList.toggle("active", i === idx); });
        syncWipeImages();
      });
    });
  });

  /* 4. Visual Technical Report Filter Chips + Cards/Table View Toggle */
  var vrGrid = document.getElementById("visual-reports-grid");
  var vrTblWrap = document.getElementById("tech-reports-table-wrap");
  var vrSearch = document.getElementById("tech-search");
  var vrDomainBtns = Array.from(document.querySelectorAll("[data-report-domain]"));
  var vrViewBtns = Array.from(document.querySelectorAll("[data-report-view]"));
  if (vrGrid) {
    var activeDom = "all";
    var cards = Array.from(vrGrid.querySelectorAll(".visual-report-card"));
    var tblRows = vrTblWrap
      ? Array.from(vrTblWrap.querySelectorAll("tbody tr"))
      : [];

    function applyReportFilter() {
      var q = vrSearch ? vrSearch.value.toLowerCase().trim() : "";
      cards.forEach(function(card) {
        var d = card.getAttribute("data-domain") || "";
        var txt = (card.textContent || "").toLowerCase();
        var ok = (activeDom === "all" || d === activeDom) && (!q || txt.indexOf(q) !== -1);
        card.classList.toggle("hidden", !ok);
      });
      tblRows.forEach(function(tr) {
        var d = tr.getAttribute("data-domain") || "";
        var txt = (tr.textContent || "").toLowerCase();
        var ok = (activeDom === "all" || !d || d === activeDom) && (!q || txt.indexOf(q) !== -1);
        tr.classList.toggle("hidden", !ok);
      });
    }

    vrDomainBtns.forEach(function(b) {
      b.addEventListener("click", function() {
        activeDom = b.getAttribute("data-report-domain") || "all";
        vrDomainBtns.forEach(function(x) { x.classList.toggle("active", x === b); });
        applyReportFilter();
      });
    });
    if (vrSearch) vrSearch.addEventListener("input", applyReportFilter);

    vrViewBtns.forEach(function(b) {
      b.addEventListener("click", function() {
        var mode = b.getAttribute("data-report-view") || "cards";
        vrViewBtns.forEach(function(x) { x.classList.toggle("active", x === b); });
        vrGrid.classList.toggle("hidden", mode !== "cards");
        if (vrTblWrap) vrTblWrap.classList.toggle("hidden", mode !== "table");
      });
    });
  }

  /* 5. Interactive Lab Dataset Preset Retargeter */
  var labSel = document.getElementById("lab-preset-sel");
  var labMeta = parseJsonEl(document.getElementById("lab-preset-meta")) || {};
  if (labSel) {
    var labLinks = Array.from(document.querySelectorAll('[data-lab-sim-link="1"]'));
    function syncLabLinks() {
      var slug = labSel.value;
      if (!slug) return;
      var info = labMeta[slug] || {};
      labLinks.forEach(function(a) {
        var tab = a.getAttribute("data-lab-tab") || "index.html";
        var anc = a.getAttribute("data-lab-anchor") || "";
        if (tab === "eof.html" && info.has_eof === false) { tab = "index.html"; anc = ""; }
        if (tab === "pyrwfs.html" && info.has_pyrwfs === false) { tab = "index.html"; anc = ""; }
        a.setAttribute("href", "../" + slug + "/" + tab + anc);
      });
    }
    labSel.addEventListener("change", syncLabLinks);
  }
})();
