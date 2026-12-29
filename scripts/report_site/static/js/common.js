/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

(function() {
  var root = document.documentElement;
  var mql = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  var ICON_SUN =
    '<svg class="nav-svg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
    '<circle cx="12" cy="12" r="4"></circle>' +
    '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41' +
    'M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path></svg>';
  var ICON_MOON =
    '<svg class="nav-svg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
    '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"></path></svg>';

  function isDarkActive() {
    var cur = root.getAttribute("data-theme");
    if (cur === "light") return false;
    if (cur === "dark") return true;
    return true;
  }

  function emitThemeChange() {
    var dark = isDarkActive();
    var theme = dark ? "dark" : "light";
    syncThemeControls(dark);
    try {
      window.dispatchEvent(new CustomEvent("cacao:themechange", {
        detail: { theme: theme, isDark: dark }
      }));
    } catch (e) {}
  }

  var tBtn = document.getElementById("theme-toggle");
  var tIcon = document.getElementById("theme-toggle-icon");
  var tLbl = document.getElementById("theme-toggle-label");
  var dpBtn = document.getElementById("dark-plots-toggle");

  function syncThemeControls(dark) {
    if (tBtn) {
      if (tIcon) tIcon.innerHTML = dark ? ICON_SUN : ICON_MOON;
      if (tLbl) tLbl.textContent = dark ? "Light" : "Dark";
      else if (!tIcon) tBtn.textContent = dark ? "Light" : "Dark";
      tBtn.title = dark ? "Switch to light theme" : "Switch to dark theme";
      tBtn.setAttribute("aria-label", tBtn.title);
    }
    if (dpBtn) {
      var adapted = root.getAttribute("data-dark-plots") === "adapt";
      dpBtn.classList.toggle("is-active-opt", adapted);
      dpBtn.setAttribute("aria-pressed", adapted ? "true" : "false");
      dpBtn.title = adapted
        ? "Dark-mode plot adaptation ON (click to show original light matplotlib plots)"
        : "Adapt light-background matplotlib plots for dark mode";
    }
  }

  var saved = null;
  try { saved = localStorage.getItem("cacao_theme"); } catch (e) {}
  if (saved === "dark" || saved === "light") {
    root.setAttribute("data-theme", saved);
  } else {
    root.setAttribute("data-theme", "dark");
  }
  var savedPlots = null;
  try { savedPlots = localStorage.getItem("cacao_dark_plots"); } catch (e) {}
  if (savedPlots === "adapt" || (savedPlots !== "raw" && isDarkActive())) {
    root.setAttribute("data-dark-plots", "adapt");
  }
  syncThemeControls(isDarkActive());

  function toggleTheme() {
    var next = isDarkActive() ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("cacao_theme", next); } catch (e) {}
    emitThemeChange();
  }

  function toggleDarkPlots() {
    var next = root.getAttribute("data-dark-plots") === "adapt" ? "raw" : "adapt";
    if (next === "adapt") root.setAttribute("data-dark-plots", "adapt");
    else root.removeAttribute("data-dark-plots");
    try { localStorage.setItem("cacao_dark_plots", next); } catch (e) {}
    syncThemeControls(isDarkActive());
  }

  window.cacaoTheme = {
    isDark: isDarkActive,
    toggle: toggleTheme,
    toggleDarkPlots: toggleDarkPlots,
    isDarkPlotsAdapted: function() {
      return root.getAttribute("data-dark-plots") === "adapt";
    }
  };

  if (tBtn) tBtn.addEventListener("click", toggleTheme);
  if (dpBtn) dpBtn.addEventListener("click", toggleDarkPlots);
  if (mql && mql.addEventListener) {
    mql.addEventListener("change", function() {
      if (!root.getAttribute("data-theme")) emitThemeChange();
    });
  }

  /* --- Classify figures for dark-mode light-plot adaptation --- */
  var DARK_PLOT_RE = /(?:^|\/)(?:.*(?:dm_samples|wfs_samples|wf_samples|pupil_maps|lyot_stop|cacaosim_gui_|matrix_3d|lag_slices|phase_screens|coro_before_after|_poster|psf_comparison|psf_inst_)).*$/i;
  function classifyFigureImg(img, srcUrl) {
    if (!img) return;
    var s = String(srcUrl || img.getAttribute("src") || "");
    var isDarkNative = DARK_PLOT_RE.test(s) && !/radial_profiles/i.test(s);
    img.classList.toggle("is-dark-plot", isDarkNative);
    img.classList.toggle("is-light-plot", !isDarkNative);
  }

  document.querySelectorAll("figure.report-figure img").forEach(function(img) {
    classifyFigureImg(img, img.getAttribute("src"));
  });

  /* --- Copy helper with safe fallback --- */
  function copyText(txt, onOk) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(onOk, function() {});
      return;
    }
    try {
      var ta = document.createElement("textarea");
      ta.value = txt;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      if (onOk) onOk();
    } catch (e) {}
  }

  /* --- Code Block Copy Buttons --- */
  document.querySelectorAll("pre").forEach(function(pre) {
    if (pre.classList.contains("mermaid") || pre.parentElement.classList.contains("pre-wrap")) {
      return;
    }
    var wrap = document.createElement("div");
    wrap.className = "pre-wrap";
    pre.parentNode.insertBefore(wrap, pre);
    wrap.appendChild(pre);
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "copy-btn";
    btn.textContent = "Copy";
    btn.addEventListener("click", function() {
      var txt = pre.innerText || pre.textContent || "";
      copyText(txt, function() {
        btn.textContent = "Copied";
        btn.classList.add("copied");
        setTimeout(function() {
          btn.textContent = "Copy";
          btn.classList.remove("copied");
        }, 1300);
      });
    });
    wrap.appendChild(btn);
  });

  /* --- Heading Anchor-Copy Links --- */
  document.querySelectorAll("main.container h2[id], main.container h3[id], main.container h4[id]")
    .forEach(function(h) {
      if (h.querySelector(".heading-anchor")) return;
      var id = h.getAttribute("id");
      if (!id) return;
      var aBtn = document.createElement("button");
      aBtn.type = "button";
      aBtn.className = "heading-anchor";
      aBtn.textContent = "#";
      aBtn.title = "Copy link to section";
      aBtn.setAttribute("aria-label", "Copy link to section " + (h.textContent || id).trim());
      aBtn.addEventListener("click", function(ev) {
        ev.preventDefault();
        var url = window.location.href.split("#")[0] + "#" + encodeURIComponent(id);
        try { history.replaceState(null, "", "#" + id); } catch (e) {}
        copyText(url, function() {
          aBtn.textContent = "\u2713";
          aBtn.classList.add("copied");
          setTimeout(function() {
            aBtn.textContent = "#";
            aBtn.classList.remove("copied");
          }, 1300);
        });
      });
      h.appendChild(aBtn);
    });

  /* --- Reading Progress Bar --- */
  var progEl = document.getElementById("reading-progress");
  if (progEl) {
    var progTicking = false;
    function updateProgress() {
      progTicking = false;
      var docH = document.documentElement.scrollHeight - window.innerHeight;
      if (docH < 240) {
        progEl.classList.remove("visible");
        progEl.style.width = "0%";
        return;
      }
      var y = window.scrollY || window.pageYOffset || 0;
      var pct = Math.max(0, Math.min(100, (y / docH) * 100));
      progEl.style.width = pct.toFixed(2) + "%";
      progEl.classList.toggle("visible", y > 24);
    }
    window.addEventListener("scroll", function() {
      if (!progTicking) {
        progTicking = true;
        window.requestAnimationFrame(updateProgress);
      }
    }, { passive: true });
    window.addEventListener("resize", updateProgress);
    updateProgress();
  }

  /* --- Auto-tag Tall Tables for Sticky <thead> Headers --- */
  document.querySelectorAll(".table-wrap").forEach(function(wrap) {
    var tbl = wrap.querySelector("table");
    if (!tbl || !tbl.querySelector("thead")) return;
    var rowCount = tbl.querySelectorAll("tbody tr").length;
    if (rowCount > 14 || wrap.scrollHeight > 540) {
      wrap.classList.add("is-tall");
    }
  });

  /* --- Sortable Tables --- */
  function parseCellVal(text) {
    var s = (text || "").replace(/,/g, "").trim();
    if (!s || s === "\u2014" || s === "-") return null;
    if (/^\d{4}-\d{2}-\d{2}/.test(s)) return null;
    var m = s.match(/^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/);
    if (m) return parseFloat(m[1]);
    return null;
  }

  document.querySelectorAll('div.table-wrap[data-sortable="1"] table, table[data-sortable="1"]')
    .forEach(function(tbl) {
      var thead = tbl.querySelector("thead");
      var tbodies = Array.from(tbl.querySelectorAll("tbody"));
      if (!thead || !tbodies.length) return;
      var ths = Array.from(thead.querySelectorAll("th"));
      ths.forEach(function(th, colIdx) {
        if (th.hasAttribute("data-nosort")) return;
        th.classList.add("sort-col");
        th.addEventListener("click", function() {
          var asc = !th.classList.contains("sort-asc");
          ths.forEach(function(h) { h.classList.remove("sort-asc", "sort-desc"); });
          th.classList.add(asc ? "sort-asc" : "sort-desc");
          tbodies.forEach(function(tbody) {
            var allRows = Array.from(tbody.children).filter(function(el) {
              return el.tagName === "TR";
            });
            var groupRows = [];
            var pinnedPairs = [];
            var pairs = [];
            for (var i = 0; i < allRows.length; i++) {
              var r = allRows[i];
              if (r.classList.contains("cat-group-row")) {
                groupRows.push(r);
                continue;
              }
              if (r.classList.contains("detail-row")) continue;
              var nxt = allRows[i + 1];
              var det = (nxt && nxt.classList.contains("detail-row")) ? nxt : null;
              if (det) i++;
              if (r.getAttribute("data-pinned-top") === "1") {
                pinnedPairs.push({ row: r, detail: det });
              } else {
                pairs.push({ row: r, detail: det });
              }
            }
            pairs.sort(function(a, b) {
              var tda = a.row.children[colIdx];
              var tdb = b.row.children[colIdx];
              var sa = tda ? tda.getAttribute("data-sort-val") : null;
              var sb = tdb ? tdb.getAttribute("data-sort-val") : null;
              var ca = (sa !== null ? sa : (tda ? tda.innerText : "")).trim();
              var cb = (sb !== null ? sb : (tdb ? tdb.innerText : "")).trim();
              var ea = !ca || ca === "\u2014" || ca === "-";
              var eb = !cb || cb === "\u2014" || cb === "-";
              if (ea && eb) return 0;
              if (ea) return 1;
              if (eb) return -1;
              var na = parseCellVal(ca);
              var nb = parseCellVal(cb);
              if (na !== null && nb !== null) {
                return asc ? (na - nb) : (nb - na);
              }
              return asc ? ca.localeCompare(cb) : cb.localeCompare(ca);
            });
            groupRows.forEach(function(gr) { tbody.appendChild(gr); });
            pinnedPairs.forEach(function(p) {
              tbody.appendChild(p.row);
              if (p.detail) tbody.appendChild(p.detail);
            });
            pairs.forEach(function(p) {
              tbody.appendChild(p.row);
              if (p.detail) tbody.appendChild(p.detail);
            });
          });
        });
      });
    });

  /* --- Shared Multi-Category Table Filter --- */
  window.cacaoInitCatFilter = function(opts) {
    var tbl = document.getElementById(opts.tableId);
    if (!tbl) return null;
    var prefix = opts.prefix;
    var rowSel = opts.rowSelector || "tr:not(.cat-group-row):not(.detail-row)";
    var noun = opts.noun || "items";
    var searchEl = opts.searchId ? document.getElementById(opts.searchId) : null;
    var countEl = document.getElementById(prefix + "-visible-count");
    var emptyEl = document.getElementById(prefix + "-empty-msg");
    var catBtns = Array.from(document.querySelectorAll("[data-" + prefix + "-cat]"));
    var actBtns = Array.from(document.querySelectorAll("[data-" + prefix + "-action]"));
    var selected = {};
    catBtns.forEach(function(b) {
      var k = b.getAttribute("data-" + prefix + "-cat");
      if (k && b.classList.contains("active")) selected[k] = true;
    });

    function syncBtns() {
      catBtns.forEach(function(b) {
        var k = b.getAttribute("data-" + prefix + "-cat");
        var on = Boolean(k && selected[k]);
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      });
    }

    function apply() {
      var q = searchEl ? searchEl.value.toLowerCase().trim() : "";
      var tbodies = Array.from(tbl.querySelectorAll("tbody.cat-tbody"));
      var targets = tbodies.length ? tbodies : Array.from(tbl.querySelectorAll("tbody"));
      var totalAll = 0;
      var totalVis = 0;
      targets.forEach(function(tb) {
        var grpCat = tb.getAttribute("data-category");
        var rows = Array.from(tb.querySelectorAll(rowSel)).filter(function(r) {
          return !r.classList.contains("cat-group-row") && !r.classList.contains("detail-row");
        });
        var visInGrp = 0;
        rows.forEach(function(tr) {
          totalAll++;
          var c = tr.getAttribute("data-category") || grpCat || "";
          var det = tr.nextElementSibling;
          var hasDet = Boolean(det && det.classList.contains("detail-row"));
          var dTxt = hasDet ? (det.innerText || "") : "";
          var txt = ((tr.innerText || "") + " " + dTxt).toLowerCase();
          var ok = Boolean(selected[c]) &&
            (q === "" || txt.indexOf(q) !== -1) &&
            (!opts.extraPred || opts.extraPred(tr));
          tr.classList.toggle("hidden", !ok);
          if (hasDet && !ok) det.classList.add("hidden");
          if (ok) { visInGrp++; totalVis++; }
        });
        var cntSpan = tb.querySelector(".cat-group-count");
        if (cntSpan) cntSpan.textContent = visInGrp + " / " + rows.length;
        if (tb.classList.contains("cat-tbody")) {
          tb.classList.toggle("hidden", !(grpCat && selected[grpCat]) || visInGrp === 0);
        }
      });
      if (countEl) countEl.textContent = "Showing " + totalVis + " / " + totalAll + " " + noun;
      if (emptyEl) emptyEl.classList.toggle("hidden", totalVis > 0);
    }

    catBtns.forEach(function(b) {
      b.addEventListener("click", function() {
        var k = b.getAttribute("data-" + prefix + "-cat");
        if (!k) return;
        selected[k] = !selected[k];
        syncBtns();
        apply();
      });
    });
    actBtns.forEach(function(b) {
      b.addEventListener("click", function() {
        var act = b.getAttribute("data-" + prefix + "-action");
        catBtns.forEach(function(cb) {
          var k = cb.getAttribute("data-" + prefix + "-cat");
          if (k) selected[k] = (act === "all");
        });
        syncBtns();
        apply();
      });
    });
    if (searchEl) searchEl.addEventListener("input", apply);
    syncBtns();
    apply();
    return { apply: apply };
  };

  /* --- Lightbox v2: Pan/Zoom, Filmstrip & Pin-to-Compare --- */
  var triggers = Array.from(document.querySelectorAll("a.lightbox-trigger"));
  if (triggers.length > 0) {
    var lb = document.createElement("div");
    lb.className = "lightbox-backdrop";
    lb.setAttribute("role", "dialog");
    lb.setAttribute("aria-modal", "true");
    lb.setAttribute("aria-label", "Figure viewer");
    lb.innerHTML =
      '<div class="lightbox-topbar">' +
        '<div class="lightbox-title-group">' +
          '<span class="lightbox-counter" id="lb-counter"></span>' +
          '<span class="lightbox-cap" id="lb-cap"></span>' +
        "</div>" +
        '<div class="lightbox-actions">' +
          '<button type="button" class="lb-btn" id="lb-zoom-out" title="Zoom out (-)">&minus;</button>' +
          '<span class="lb-zoom-readout" id="lb-zoom-val">100%</span>' +
          '<button type="button" class="lb-btn" id="lb-zoom-in" title="Zoom in (+)">+</button>' +
          '<button type="button" class="lb-btn" id="lb-zoom-fit" title="Reset zoom (0)">Fit</button>' +
          (triggers.length > 1
            ? '<button type="button" class="lb-btn" id="lb-compare" title="Pin current figure and compare side-by-side (C)">Compare</button>' +
              '<button type="button" class="lb-btn hidden" id="lb-swap" title="Swap left and right figures">Swap A/B</button>'
            : "") +
          '<a id="lb-raw" class="lb-btn" target="_blank" rel="noopener">Open Raw</a>' +
          '<button type="button" class="lb-btn" id="lb-close">Close (Esc)</button>' +
        "</div>" +
      "</div>" +
      '<div class="lightbox-stage" id="lb-stage">' +
        '<div class="lightbox-pane hidden" id="lb-pane-a">' +
          '<span class="lightbox-pane-badge is-pinned" id="lb-badge-a"></span>' +
          '<img id="lb-img-a" alt="">' +
        "</div>" +
        '<div class="lightbox-pane" id="lb-pane-b">' +
          '<span class="lightbox-pane-badge" id="lb-badge-b"></span>' +
          '<img id="lb-img-b" alt="">' +
        "</div>" +
        (triggers.length > 1
          ? '<button type="button" class="lightbox-nav-arrow lightbox-nav-prev" id="lb-prev" aria-label="Previous figure">&lsaquo;</button>' +
            '<button type="button" class="lightbox-nav-arrow lightbox-nav-next" id="lb-next" aria-label="Next figure">&rsaquo;</button>'
          : "") +
      "</div>" +
      '<div class="lightbox-filmstrip' + (triggers.length <= 1 ? " hidden" : "") + '" id="lb-filmstrip"></div>' +
      '<div class="lightbox-hint-bar">Scroll to zoom &middot; Drag to pan &middot; Double-click to zoom 2.5&times;' +
      (triggers.length > 1 ? " &middot; &larr;/&rarr; navigate &middot; C compare side-by-side" : "") +
      "</div>";
    document.body.appendChild(lb);

    var lbStage = lb.querySelector("#lb-stage");
    var lbPaneA = lb.querySelector("#lb-pane-a");
    var lbPaneB = lb.querySelector("#lb-pane-b");
    var lbImgA = lb.querySelector("#lb-img-a");
    var lbImgB = lb.querySelector("#lb-img-b");
    var lbBadgeA = lb.querySelector("#lb-badge-a");
    var lbBadgeB = lb.querySelector("#lb-badge-b");
    var lbCounter = lb.querySelector("#lb-counter");
    var lbCap = lb.querySelector("#lb-cap");
    var lbRaw = lb.querySelector("#lb-raw");
    var lbZoomVal = lb.querySelector("#lb-zoom-val");
    var lbCompareBtn = lb.querySelector("#lb-compare");
    var lbSwapBtn = lb.querySelector("#lb-swap");
    var lbFilmstrip = lb.querySelector("#lb-filmstrip");

    var curIdx = 0;
    var pinnedIdx = -1;
    var prevOverflow = "";
    var thumbBtns = [];

    function makePaneState(pane, img) {
      return { pane: pane, img: img, scale: 1, tx: 0, ty: 0, dragging: false, sx: 0, sy: 0, stx: 0, sty: 0 };
    }
    var paneStateA = makePaneState(lbPaneA, lbImgA);
    var paneStateB = makePaneState(lbPaneB, lbImgB);

    function applyTransform(ps) {
      if (ps.scale <= 1.001) {
        ps.scale = 1;
        ps.tx = 0;
        ps.ty = 0;
      }
      ps.img.style.transform = "translate(" + ps.tx.toFixed(1) + "px," + ps.ty.toFixed(1) + "px) scale(" + ps.scale.toFixed(3) + ")";
      ps.pane.classList.toggle("is-zoomed", ps.scale > 1.01);
      if (ps === paneStateB && lbZoomVal) {
        lbZoomVal.textContent = Math.round(ps.scale * 100) + "%";
      }
    }

    function resetZoom(both) {
      paneStateB.scale = 1; paneStateB.tx = 0; paneStateB.ty = 0;
      applyTransform(paneStateB);
      if (both) {
        paneStateA.scale = 1; paneStateA.tx = 0; paneStateA.ty = 0;
        applyTransform(paneStateA);
      }
    }

    function setScale(ps, nextScale, clientX, clientY) {
      var clamped = Math.max(1, Math.min(6, nextScale));
      if (clamped <= 1.001) {
        ps.scale = 1; ps.tx = 0; ps.ty = 0;
        applyTransform(ps);
        return;
      }
      if (typeof clientX === "number" && typeof clientY === "number") {
        var rect = ps.pane.getBoundingClientRect();
        var cx = clientX - (rect.left + rect.width / 2);
        var cy = clientY - (rect.top + rect.height / 2);
        var ratio = clamped / ps.scale;
        ps.tx = cx - (cx - ps.tx) * ratio;
        ps.ty = cy - (cy - ps.ty) * ratio;
      }
      ps.scale = clamped;
      applyTransform(ps);
    }

    function bindPaneInteractions(ps) {
      ps.pane.addEventListener("wheel", function(ev) {
        ev.preventDefault();
        var factor = ev.deltaY < 0 ? 1.18 : (1 / 1.18);
        setScale(ps, ps.scale * factor, ev.clientX, ev.clientY);
        if (ev.shiftKey && pinnedIdx >= 0) {
          var other = ps === paneStateB ? paneStateA : paneStateB;
          setScale(other, ps.scale);
        }
      }, { passive: false });

      ps.pane.addEventListener("mousedown", function(ev) {
        if (ev.button !== 0 || ps.scale <= 1.01) return;
        ev.preventDefault();
        ps.dragging = true;
        ps.sx = ev.clientX;
        ps.sy = ev.clientY;
        ps.stx = ps.tx;
        ps.sty = ps.ty;
        ps.pane.classList.add("is-dragging");
      });

      ps.pane.addEventListener("dblclick", function(ev) {
        ev.preventDefault();
        if (ps.scale > 1.1) {
          setScale(ps, 1);
        } else {
          setScale(ps, 2.5, ev.clientX, ev.clientY);
        }
      });
    }

    bindPaneInteractions(paneStateA);
    bindPaneInteractions(paneStateB);

    window.addEventListener("mousemove", function(ev) {
      [paneStateA, paneStateB].forEach(function(ps) {
        if (!ps.dragging) return;
        ps.tx = ps.stx + (ev.clientX - ps.sx);
        ps.ty = ps.sty + (ev.clientY - ps.sy);
        applyTransform(ps);
      });
    });

    window.addEventListener("mouseup", function() {
      [paneStateA, paneStateB].forEach(function(ps) {
        if (!ps.dragging) return;
        ps.dragging = false;
        ps.pane.classList.remove("is-dragging");
      });
    });

    /* Build filmstrip thumbnails lazily on first open */
    var filmBuilt = false;
    function ensureFilmstrip() {
      if (filmBuilt || triggers.length <= 1 || !lbFilmstrip) return;
      filmBuilt = true;
      triggers.forEach(function(el, i) {
        var href = el.getAttribute("href") || "";
        var cap = el.getAttribute("data-caption") || ("Figure " + (i + 1));
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "lb-thumb";
        btn.title = (i + 1) + ". " + cap;
        var img = document.createElement("img");
        img.src = href;
        img.alt = "";
        img.loading = "lazy";
        classifyFigureImg(img, href);
        btn.appendChild(img);
        var tag = document.createElement("span");
        tag.className = "lb-thumb-tag hidden";
        tag.textContent = "A";
        btn.appendChild(tag);
        btn.addEventListener("click", function() { showLb(i); });
        lbFilmstrip.appendChild(btn);
        thumbBtns.push(btn);
      });
    }

    function syncFilmstrip() {
      thumbBtns.forEach(function(btn, i) {
        var isCur = i === curIdx;
        var isPin = i === pinnedIdx;
        btn.classList.toggle("active", isCur);
        btn.classList.toggle("pinned", isPin);
        var tag = btn.querySelector(".lb-thumb-tag");
        if (tag) tag.classList.toggle("hidden", !isPin);
        if (isCur && btn.scrollIntoView) {
          try { btn.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" }); } catch (e) {}
        }
      });
    }

    function showLb(idx) {
      ensureFilmstrip();
      curIdx = (idx + triggers.length) % triggers.length;
      var el = triggers[curIdx];
      var href = el.getAttribute("href") || "";
      var cap = el.getAttribute("data-caption") || "";
      lbImgB.src = href;
      lbImgB.alt = cap;
      classifyFigureImg(lbImgB, href);
      lbRaw.href = href;
      lbCounter.textContent = (curIdx + 1) + " / " + triggers.length;
      lbCap.textContent = cap;
      lbCap.title = cap;
      lbBadgeB.textContent = "B: " + (cap || ("Figure " + (curIdx + 1)));

      var comparing = pinnedIdx >= 0 && triggers.length > 1;
      lbStage.classList.toggle("is-compare", comparing);
      lbPaneA.classList.toggle("hidden", !comparing);
      if (lbCompareBtn) {
        lbCompareBtn.classList.toggle("active", comparing);
        lbCompareBtn.textContent = comparing ? "Exit Compare" : "Compare";
      }
      if (lbSwapBtn) lbSwapBtn.classList.toggle("hidden", !comparing);
      if (comparing) {
        var pinEl = triggers[pinnedIdx];
        var pinHref = pinEl.getAttribute("href") || "";
        var pinCap = pinEl.getAttribute("data-caption") || ("Figure " + (pinnedIdx + 1));
        if (lbImgA.getAttribute("src") !== pinHref) {
          lbImgA.src = pinHref;
          lbImgA.alt = pinCap;
          classifyFigureImg(lbImgA, pinHref);
        }
        lbBadgeA.textContent = "Pinned A: " + pinCap;
      }

      resetZoom(false);
      if (!lb.classList.contains("open")) {
        prevOverflow = document.body.style.overflow || "";
        document.body.style.overflow = "hidden";
        lb.classList.add("open");
      }
      syncFilmstrip();
    }

    function closeLb() {
      lb.classList.remove("open");
      document.body.style.overflow = prevOverflow;
      pinnedIdx = -1;
      resetZoom(true);
    }

    function toggleCompare() {
      if (triggers.length <= 1) return;
      if (pinnedIdx >= 0) {
        pinnedIdx = -1;
        showLb(curIdx);
      } else {
        pinnedIdx = curIdx;
        resetZoom(true);
        showLb((curIdx + 1) % triggers.length);
      }
    }

    triggers.forEach(function(el, i) {
      el.addEventListener("click", function(ev) {
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey) return;
        ev.preventDefault();
        showLb(i);
      });
    });

    var prevBtn = lb.querySelector("#lb-prev");
    var nextBtn = lb.querySelector("#lb-next");
    if (prevBtn) prevBtn.addEventListener("click", function() { showLb(curIdx - 1); });
    if (nextBtn) nextBtn.addEventListener("click", function() { showLb(curIdx + 1); });
    lb.querySelector("#lb-zoom-in").addEventListener("click", function() {
      setScale(paneStateB, paneStateB.scale * 1.3);
      if (pinnedIdx >= 0) setScale(paneStateA, paneStateA.scale * 1.3);
    });
    lb.querySelector("#lb-zoom-out").addEventListener("click", function() {
      setScale(paneStateB, paneStateB.scale / 1.3);
      if (pinnedIdx >= 0) setScale(paneStateA, paneStateA.scale / 1.3);
    });
    lb.querySelector("#lb-zoom-fit").addEventListener("click", function() { resetZoom(true); });
    if (lbCompareBtn) lbCompareBtn.addEventListener("click", toggleCompare);
    if (lbSwapBtn) {
      lbSwapBtn.addEventListener("click", function() {
        if (pinnedIdx < 0) return;
        var tmp = pinnedIdx;
        pinnedIdx = curIdx;
        resetZoom(true);
        showLb(tmp);
      });
    }
    lb.querySelector("#lb-close").addEventListener("click", closeLb);
    lbStage.addEventListener("click", function(ev) {
      if (ev.target === lbStage) closeLb();
    });
    document.addEventListener("keydown", function(ev) {
      if (!lb.classList.contains("open")) return;
      if (ev.key === "Escape") { ev.preventDefault(); closeLb(); }
      else if (ev.key === "ArrowLeft" && triggers.length > 1) { ev.preventDefault(); showLb(curIdx - 1); }
      else if (ev.key === "ArrowRight" && triggers.length > 1) { ev.preventDefault(); showLb(curIdx + 1); }
      else if (ev.key === "+" || ev.key === "=") {
        ev.preventDefault();
        setScale(paneStateB, paneStateB.scale * 1.25);
        if (pinnedIdx >= 0) setScale(paneStateA, paneStateA.scale * 1.25);
      } else if (ev.key === "-") {
        ev.preventDefault();
        setScale(paneStateB, paneStateB.scale / 1.25);
        if (pinnedIdx >= 0) setScale(paneStateA, paneStateA.scale / 1.25);
      } else if (ev.key === "0") {
        ev.preventDefault();
        resetZoom(true);
      } else if ((ev.key === "c" || ev.key === "C") && !ev.ctrlKey && !ev.metaKey) {
        ev.preventDefault();
        toggleCompare();
      }
    });
  }
})();
