/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

(function() {
  /* --- Dynamic Header Height (--header-h) for Sticky Sidebar & Anchor Offsets --- */
  var headerEl = document.querySelector(".site-header");
  function syncHeaderHeight() {
    if (!headerEl) return;
    var h = Math.ceil(headerEl.getBoundingClientRect().height);
    if (h > 30) {
      document.documentElement.style.setProperty("--header-h", h + "px");
    }
  }
  syncHeaderHeight();
  window.addEventListener("resize", syncHeaderHeight);
  if (headerEl && "ResizeObserver" in window) {
    try {
      var hObs = new ResizeObserver(syncHeaderHeight);
      hObs.observe(headerEl);
    } catch (e) {}
  }

  /* --- Top Nav Dropdown Menus --- */
  var dropdowns = Array.from(document.querySelectorAll(".nav-dropdown"));

  function closeAllDropdowns(except) {
    dropdowns.forEach(function(dd) {
      if (dd !== except) {
        dd.classList.remove("open");
        var btn = dd.querySelector(".nav-drop-btn");
        if (btn) btn.setAttribute("aria-expanded", "false");
      }
    });
  }

  dropdowns.forEach(function(dd) {
    var btn = dd.querySelector(".nav-drop-btn");
    var menu = dd.querySelector(".nav-drop-menu");
    if (!btn || !menu) return;
    btn.addEventListener("click", function(ev) {
      ev.stopPropagation();
      var willOpen = !dd.classList.contains("open");
      closeAllDropdowns(willOpen ? dd : null);
      dd.classList.toggle("open", willOpen);
      btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    });
    dd.addEventListener("keydown", function(ev) {
      var items = Array.from(menu.querySelectorAll("a.drop-item"));
      if (ev.key === "Escape") {
        closeAllDropdowns(null);
        btn.focus();
      } else if (ev.key === "ArrowDown" && items.length) {
        ev.preventDefault();
        if (!dd.classList.contains("open")) {
          closeAllDropdowns(dd);
          dd.classList.add("open");
          btn.setAttribute("aria-expanded", "true");
        }
        var cur = items.indexOf(document.activeElement);
        items[(cur + 1) % items.length].focus();
      } else if (ev.key === "ArrowUp" && items.length && dd.classList.contains("open")) {
        ev.preventDefault();
        var curU = items.indexOf(document.activeElement);
        items[(curU - 1 + items.length) % items.length].focus();
      }
    });
  });

  document.addEventListener("click", function(ev) {
    if (!ev.target.closest(".nav-dropdown")) closeAllDropdowns(null);
  });

  /* --- Collapsible Navigation Sidebar --- */
  var sbBtn = document.getElementById("sidebar-toggle");
  var sbBackdrop = document.getElementById("sidebar-backdrop");
  var sidebarEl = document.getElementById("site-sidebar");
  if (sidebarEl) {
    var savedSb = null;
    try { savedSb = localStorage.getItem("cacao_sidebar"); } catch (e) {}
    if (savedSb === "collapsed" && window.innerWidth > 1024) {
      document.body.classList.add("sidebar-collapsed");
      if (sbBtn) sbBtn.setAttribute("aria-expanded", "false");
    }
  }
  function toggleSidebar() {
    if (!sidebarEl) return;
    if (window.innerWidth <= 1024) {
      var mobOpen = !document.body.classList.contains("sidebar-mobile-open");
      document.body.classList.toggle("sidebar-mobile-open", mobOpen);
      if (sbBtn) sbBtn.setAttribute("aria-expanded", mobOpen ? "true" : "false");
    } else {
      var collapsed = !document.body.classList.contains("sidebar-collapsed");
      document.body.classList.toggle("sidebar-collapsed", collapsed);
      if (sbBtn) sbBtn.setAttribute("aria-expanded", collapsed ? "false" : "true");
      try { localStorage.setItem("cacao_sidebar", collapsed ? "collapsed" : "open"); } catch (e) {}
    }
  }
  if (sbBtn) sbBtn.addEventListener("click", toggleSidebar);
  if (sbBackdrop) {
    sbBackdrop.addEventListener("click", function() {
      document.body.classList.remove("sidebar-mobile-open");
      if (sbBtn) sbBtn.setAttribute("aria-expanded", "false");
    });
  }

  /* --- Sidebar TOC ScrollSpy --- */
  var tocLinks = Array.from(document.querySelectorAll(".sidebar-toc a.toc-link"));
  if (tocLinks.length > 0 && "IntersectionObserver" in window) {
    var mapById = {};
    tocLinks.forEach(function(a) {
      var href = a.getAttribute("href") || "";
      if (href.charAt(0) === "#") mapById[href.slice(1)] = a;
    });
    var obs = new IntersectionObserver(function(entries) {
      entries.forEach(function(ent) {
        if (ent.isIntersecting && mapById[ent.target.id]) {
          tocLinks.forEach(function(a) { a.classList.remove("active"); });
          mapById[ent.target.id].classList.add("active");
        }
      });
    }, { rootMargin: "-18% 0px -68% 0px", threshold: 0.01 });
    Object.keys(mapById).forEach(function(hid) {
      var hEl = document.getElementById(hid);
      if (hEl) obs.observe(hEl);
    });
  }

  /* --- Command Palette Search (Lazy-Loaded Index + Keyboard Nav + Filters) --- */
  var searchOpen = document.getElementById("global-search-open");
  var searchModal = document.getElementById("global-search-backdrop");
  var searchInput = document.getElementById("global-search-input");
  var searchFilters = document.getElementById("global-search-filters");
  var searchRes = document.getElementById("global-search-results");
  var searchStatus = document.getElementById("global-search-status");
  var searchClose = document.getElementById("global-search-close");

  var activeCat = "all";
  var selectedIdx = 0;
  var renderedItems = [];
  var indexLoading = false;
  var indexLoadFailed = false;
  var lastFocusedEl = null;

  var SEARCH_CATS = [
    { id: "all", label: "All" },
    { id: "sim", label: "Simulations" },
    { id: "report", label: "Reports" },
    { id: "algo", label: "Algorithms" },
    { id: "opt", label: "Options" },
    { id: "guide", label: "Guides & Tools" }
  ];

  function escHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function escapeRe(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function markText(text, terms) {
    var safe = escHtml(text);
    if (!terms || !terms.length) return safe;
    var uniq = terms.filter(function(t) { return t.length >= 2; });
    if (!uniq.length) return safe;
    uniq.sort(function(a, b) { return b.length - a.length; });
    var re = new RegExp("(" + uniq.map(escapeRe).join("|") + ")", "gi");
    return safe.replace(re, '<mark class="search-mark">$1</mark>');
  }

  function classifyEntry(it) {
    var k = String(it.kind || "").toLowerCase();
    if (k.indexOf("sim") !== -1 || k === "catalog") return "sim";
    if (k === "tech report" || k === "topic hub" || k === "hub") return "report";
    if (k.indexOf("algo") === 0 || k.indexOf("option") === 0) return "algo";
    if (k.indexOf("fps") === 0 || k.indexOf("cli") !== -1 ||
      k.indexOf("env") !== -1 || k.indexOf(".bench") !== -1 || k === "reference") {
      return "opt";
    }
    return "guide";
  }

  function baseKindWeight(it) {
    var k = String(it.kind || "");
    if (k === "DEFAULT Simulation" || k === "STAGE 1 Simulation") return 34;
    if (k === "Simulation" || k === "Tech Report") return 26;
    if (k === "Guide" || k === "Model Spec" || k === "Topic Hub") return 22;
    if (k === "Live" || k === "Runner" || k === "Catalog" || k === "Hub" || k === "Algorithms" || k === "Reference") return 20;
    if (k.indexOf("Algo") === 0 || k.indexOf("Sim") === 0) return 14;
    if (k.indexOf("Option") === 0) return 9;
    return 0;
  }

  function scoreEntry(it, q, terms) {
    if (!terms.length) return baseKindWeight(it);
    var title = String(it.title || "").toLowerCase();
    var domain = String(it.domain || "").toLowerCase();
    var kind = String(it.kind || "").toLowerCase();
    var summary = String(it.summary || "").toLowerCase();
    var hay = title + " " + domain + " " + kind + " " + summary;
    for (var i = 0; i < terms.length; i++) {
      if (hay.indexOf(terms[i]) === -1) return -1;
    }
    var score = baseKindWeight(it);
    if (title === q) score += 120;
    else if (title.indexOf(q) === 0) score += 80;
    else if (title.indexOf(q) !== -1) score += 48;
    for (var j = 0; j < terms.length; j++) {
      var t = terms[j];
      var ti = title.indexOf(t);
      if (ti === 0) score += 26;
      else if (ti > 0) {
        var prev = title.charAt(ti - 1);
        score += (prev === " " || prev === "-" || prev === "_" || prev === "/" || prev === ".") ? 20 : 12;
      }
      if (domain.indexOf(t) !== -1) score += 5;
      if (kind.indexOf(t) !== -1) score += 6;
      if (summary.indexOf(t) !== -1) score += 3;
    }
    return score;
  }

  function getQuickActions() {
    var relRoot = (document.documentElement.getAttribute("data-rel-root") || ".").replace(/\/$/, "");
    var darkNow = window.cacaoTheme ? window.cacaoTheme.isDark() : false;
    var acts = [
      {
        id: "act-theme",
        title: darkNow ? "Switch to Light Theme" : "Switch to Dark Theme",
        summary: "Toggle site color theme and redraw all diagrams & charts",
        kind: "Action",
        keywords: "theme dark light mode color night",
        run: function() { if (window.cacaoTheme) window.cacaoTheme.toggle(); }
      }
    ];
    if (darkNow && window.cacaoTheme) {
      var adapted = window.cacaoTheme.isDarkPlotsAdapted();
      acts.push({
        id: "act-plots",
        title: adapted ? "Show Original Light Matplotlib Plots" : "Adapt Light Matplotlib Plots for Dark Mode",
        summary: "Softly invert white-background line plots while preserving PSF & pupil colormaps",
        kind: "Action",
        keywords: "plots dark invert dim matplotlib figures",
        run: function() { window.cacaoTheme.toggleDarkPlots(); }
      });
    }
    if (sidebarEl) {
      acts.push({
        id: "act-sidebar",
        title: "Toggle Navigation Sidebar",
        summary: "Collapse or expand the left topic & section sidebar",
        kind: "Action",
        keywords: "sidebar navigation collapse expand menu",
        run: toggleSidebar
      });
    }
    acts.push(
      {
        id: "act-lab",
        title: "Open Interactive AO Lab",
        summary: "One-click launchpad for 3D EOF, Wind-Layers, selfRM, Bode & Optical viewers",
        kind: "Jump",
        keywords: "interactive lab viewers 3d eof windlayers selfrm bode playground",
        href: relRoot + "/lab/index.html"
      },
      {
        id: "act-live",
        title: "Open Live Simulation Monitor",
        summary: "Near-realtime Strehl, AO loops, phase timeline & GPU telemetry",
        kind: "Jump",
        keywords: "live monitor realtime status sse gpu",
        href: relRoot + "/live/index.html"
      },
      {
        id: "act-run",
        title: "Run Simulation on scexaoda",
        summary: "Configure parameters and queue a full closed-loop AO run",
        kind: "Jump",
        keywords: "run simulation queue runner launch",
        href: relRoot + "/run/index.html"
      },
      {
        id: "act-sims",
        title: "Browse All Simulations Matrix",
        summary: "Filter, sort, and compare staged closed-loop simulation suites",
        kind: "Jump",
        keywords: "simulations catalog matrix compare default stage1",
        href: relRoot + "/simulations/index.html"
      }
    );
    return acts;
  }

  function ensureSearchIndex(cb) {
    if (Array.isArray(window.CACAO_SEARCH_INDEX)) {
      if (cb) cb();
      return;
    }
    if (indexLoading) return;
    indexLoading = true;
    indexLoadFailed = false;
    var relRoot = (document.documentElement.getAttribute("data-rel-root") || ".").replace(/\/$/, "");
    var sc = document.createElement("script");
    sc.src = relRoot + "/assets/js/search-index.js";
    sc.async = true;
    sc.onload = function() {
      indexLoading = false;
      if (cb) cb();
    };
    sc.onerror = function() {
      indexLoading = false;
      indexLoadFailed = true;
      if (cb) cb();
    };
    document.head.appendChild(sc);
  }

  function syncSelection(scrollInto) {
    if (!searchRes) return;
    var nodes = Array.from(searchRes.querySelectorAll(".search-hit"));
    if (!nodes.length) return;
    if (selectedIdx < 0) selectedIdx = nodes.length - 1;
    if (selectedIdx >= nodes.length) selectedIdx = 0;
    nodes.forEach(function(el, i) {
      var on = i === selectedIdx;
      el.classList.toggle("is-selected", on);
      el.setAttribute("aria-selected", on ? "true" : "false");
      if (on && scrollInto && el.scrollIntoView) {
        try { el.scrollIntoView({ block: "nearest" }); } catch (e) {}
      }
    });
  }

  function activateSelected() {
    if (!renderedItems.length) return;
    var item = renderedItems[selectedIdx];
    if (!item) return;
    closeSearch();
    if (item.run) {
      item.run();
    } else if (item.href) {
      window.location.href = item.href;
    }
  }

  function renderFilterChips(counts) {
    if (!searchFilters) return;
    searchFilters.innerHTML = SEARCH_CATS.map(function(c) {
      var cnt = counts[c.id] || 0;
      var act = c.id === activeCat ? " active" : "";
      return '<button type="button" class="search-filter-chip' + act + '" ' +
        'role="tab" aria-selected="' + (c.id === activeCat ? "true" : "false") + '" ' +
        'data-search-cat="' + c.id + '">' + escHtml(c.label) +
        ' <span class="search-filter-cnt">' + cnt + "</span></button>";
    }).join("");
    searchFilters.querySelectorAll("[data-search-cat]").forEach(function(btn) {
      btn.addEventListener("click", function() {
        activeCat = btn.getAttribute("data-search-cat") || "all";
        selectedIdx = 0;
        renderSearch(searchInput ? searchInput.value : "");
        if (searchInput) searchInput.focus();
      });
    });
  }

  function renderSearch(query) {
    if (!searchRes) return;
    var relRoot = (document.documentElement.getAttribute("data-rel-root") || ".").replace(/\/$/, "");
    var q = (query || "").toLowerCase().trim();
    var terms = q ? q.split(/\s+/).filter(Boolean) : [];
    renderedItems = [];

    if (!Array.isArray(window.CACAO_SEARCH_INDEX)) {
      if (indexLoading) {
        searchRes.innerHTML = '<div class="cat-empty-note">Loading search index&hellip;</div>';
        if (searchStatus) searchStatus.textContent = "Loading index...";
        return;
      }
      if (indexLoadFailed) {
        searchRes.innerHTML = '<div class="cat-empty-note">Could not load search index.</div>';
        if (searchStatus) searchStatus.textContent = "Index unavailable";
        return;
      }
    }

    var items = Array.isArray(window.CACAO_SEARCH_INDEX) ? window.CACAO_SEARCH_INDEX : [];
    var counts = { all: 0, sim: 0, report: 0, algo: 0, opt: 0, guide: 0 };
    var scored = [];

    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var sc = scoreEntry(it, q, terms);
      if (sc < 0) continue;
      var cat = classifyEntry(it);
      counts.all++;
      counts[cat] = (counts[cat] || 0) + 1;
      if (activeCat === "all" || activeCat === cat) {
        scored.push({ it: it, score: sc, idx: i });
      }
    }

    scored.sort(function(a, b) {
      if (b.score !== a.score) return b.score - a.score;
      return a.idx - b.idx;
    });

    renderFilterChips(counts);

    var matchingActions = [];
    if (activeCat === "all") {
      var allActs = getQuickActions();
      matchingActions = allActs.filter(function(a) {
        if (!terms.length) return true;
        var hay = (a.title + " " + a.summary + " " + a.keywords).toLowerCase();
        return terms.every(function(t) { return hay.indexOf(t) !== -1; });
      });
    }

    var limit = 30;
    var topMatches = scored.slice(0, limit);
    var htmlParts = [];

    if (matchingActions.length && (!terms.length || matchingActions.length <= 4)) {
      htmlParts.push('<div class="search-group-hdr">Quick Actions</div>');
      matchingActions.forEach(function(a) {
        var rIdx = renderedItems.length;
        renderedItems.push(a);
        var titleHtml = markText(a.title, terms);
        var subHtml = a.summary ? '<span class="drop-item-sub">' + markText(a.summary, terms) + "</span>" : "";
        if (a.href) {
          htmlParts.push(
            '<a class="search-hit" role="option" data-hit-idx="' + rIdx + '" href="' + escHtml(a.href) + '">' +
              '<div class="search-hit-main"><span class="search-hit-title">' + titleHtml + "</span>" + subHtml + "</div>" +
              '<div class="search-hit-meta"><span class="search-hit-kind">' + escHtml(a.kind) + "</span></div>" +
            "</a>"
          );
        } else {
          htmlParts.push(
            '<button type="button" class="search-hit" role="option" data-hit-idx="' + rIdx + '">' +
              '<div class="search-hit-main"><span class="search-hit-title">' + titleHtml + "</span>" + subHtml + "</div>" +
              '<div class="search-hit-meta"><span class="search-hit-kind">' + escHtml(a.kind) + "</span></div>" +
            "</button>"
          );
        }
      });
    }

    if (topMatches.length) {
      htmlParts.push(
        '<div class="search-group-hdr">' +
        (terms.length ? ("Matching Pages &amp; Options (" + scored.length + ")") : "Featured &amp; Top Pages") +
        "</div>"
      );
      topMatches.forEach(function(entry) {
        var it = entry.it;
        var href = relRoot + "/" + String(it.path || "").replace(/^\.\//, "");
        var rIdx = renderedItems.length;
        renderedItems.push({ href: href });
        var sub = it.summary ? '<span class="drop-item-sub">' + markText(it.summary, terms) + "</span>" : "";
        htmlParts.push(
          '<a class="search-hit" role="option" data-hit-idx="' + rIdx + '" href="' + escHtml(href) + '">' +
            '<div class="search-hit-main"><span class="search-hit-title">' + markText(it.title, terms) + "</span>" + sub + "</div>" +
            '<div class="search-hit-meta"><span class="search-hit-kind">' + escHtml(it.kind || "Page") + "</span></div>" +
          "</a>"
        );
      });
    }

    if (!renderedItems.length) {
      searchRes.innerHTML = '<div class="cat-empty-note">No matching pages, options, or commands.</div>';
    } else {
      searchRes.innerHTML = htmlParts.join("");
      searchRes.querySelectorAll(".search-hit").forEach(function(el) {
        var idx = parseInt(el.getAttribute("data-hit-idx") || "0", 10);
        el.addEventListener("mouseenter", function() {
          selectedIdx = idx;
          syncSelection(false);
        });
        if (el.tagName === "BUTTON") {
          el.addEventListener("click", function() {
            selectedIdx = idx;
            activateSelected();
          });
        }
      });
      if (selectedIdx >= renderedItems.length) selectedIdx = 0;
      syncSelection(false);
    }

    if (searchStatus) {
      searchStatus.textContent = scored.length + " / " + items.length + " indexed";
    }
  }

  function openSearch() {
    if (!searchModal) return;
    lastFocusedEl = document.activeElement;
    closeAllDropdowns(null);
    searchModal.classList.add("open");
    selectedIdx = 0;
    ensureSearchIndex(function() {
      if (searchModal.classList.contains("open")) {
        renderSearch(searchInput ? searchInput.value : "");
      }
    });
    renderSearch(searchInput ? searchInput.value : "");
    if (searchInput) {
      searchInput.focus();
      searchInput.select();
    }
  }

  function closeSearch() {
    if (!searchModal || !searchModal.classList.contains("open")) return;
    searchModal.classList.remove("open");
    if (lastFocusedEl && typeof lastFocusedEl.focus === "function") {
      try { lastFocusedEl.focus(); } catch (e) {}
    }
    lastFocusedEl = null;
  }

  if (searchOpen) searchOpen.addEventListener("click", openSearch);
  if (searchClose) searchClose.addEventListener("click", closeSearch);
  if (searchModal) {
    searchModal.addEventListener("click", function(ev) {
      if (ev.target === searchModal || ev.target.closest("a.search-hit")) closeSearch();
    });
  }
  if (searchInput) {
    searchInput.addEventListener("input", function() {
      selectedIdx = 0;
      renderSearch(searchInput.value);
    });
    searchInput.addEventListener("keydown", function(ev) {
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        selectedIdx++;
        syncSelection(true);
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        selectedIdx--;
        syncSelection(true);
      } else if (ev.key === "Enter") {
        ev.preventDefault();
        activateSelected();
      } else if (ev.key === "Tab") {
        ev.preventDefault();
        var cur = 0;
        for (var i = 0; i < SEARCH_CATS.length; i++) {
          if (SEARCH_CATS[i].id === activeCat) { cur = i; break; }
        }
        var next = (cur + (ev.shiftKey ? -1 : 1) + SEARCH_CATS.length) % SEARCH_CATS.length;
        activeCat = SEARCH_CATS[next].id;
        selectedIdx = 0;
        renderSearch(searchInput.value);
      }
    });
  }

  document.addEventListener("keydown", function(ev) {
    if ((ev.ctrlKey || ev.metaKey) && !ev.altKey && (ev.key === "k" || ev.key === "K")) {
      ev.preventDefault();
      if (searchModal && searchModal.classList.contains("open")) closeSearch();
      else openSearch();
      return;
    }
    if (ev.key === "Escape") {
      closeAllDropdowns(null);
      closeSearch();
      document.body.classList.remove("sidebar-mobile-open");
    } else if (ev.key === "/" && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
      var tag = (document.activeElement && document.activeElement.tagName) || "";
      if (tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
        ev.preventDefault();
        openSearch();
      }
    }
  });
})();
