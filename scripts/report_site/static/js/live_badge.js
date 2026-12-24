/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

(function() {
  var rootEl = document.documentElement;
  var endpoint = rootEl.getAttribute("data-live-endpoint") || "";
  if (!endpoint) return;

  var relRoot = (rootEl.getAttribute("data-rel-root") || ".").replace(/\/$/, "");
  var navPill = document.getElementById("nav-live-pill");
  var navText = document.getElementById("nav-live-text");
  var homeBanner = document.getElementById("home-live-banner");

  var state = {
    data: null,
    transport: "connecting",
    lastRxMs: 0,
    error: ""
  };
  var listeners = [];

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtDur(sec) {
    if (sec == null || isNaN(sec)) return "\u2014";
    var s = Math.max(0, Math.round(Number(sec)));
    var h = Math.floor(s / 3600);
    var m = Math.floor((s % 3600) / 60);
    var r = s % 60;
    if (h > 0) return h + "h " + m + "m " + r + "s";
    if (m > 0) return m + "m " + r + "s";
    return r + "s";
  }

  function fmtAge(epochSec) {
    if (!epochSec) return "unknown";
    var age = Math.max(0, Math.round(Date.now() / 1000 - Number(epochSec)));
    if (age < 3) return "just now";
    if (age < 60) return age + "s ago";
    if (age < 3600) return Math.floor(age / 60) + "m " + (age % 60) + "s ago";
    return Math.floor(age / 3600) + "h ago";
  }

  function effectiveState(d) {
    if (!d || typeof d !== "object") return "offline";
    var raw = String(d.state || "idle");
    if (raw === "offline") return "offline";
    var upd = Number(d.updated_epoch || 0);
    var poll = Number(d.poll_interval_s || 15);
    var staleLimit = Math.max(45, poll * 3.5);
    if (upd > 0 && (Date.now() / 1000 - upd) > staleLimit) return "stale";
    return raw;
  }

  function stateLabel(st) {
    if (st === "running") return "LIVE";
    if (st === "live_bench") return "LIVE BENCH";
    if (st === "idle") return "IDLE";
    if (st === "stale") return "STALE";
    if (st === "offline") return "OFFLINE";
    return "CONNECTING";
  }

  function setStateClass(el, st) {
    if (!el) return;
    el.classList.remove(
      "state-running",
      "state-live_bench",
      "state-idle",
      "state-stale",
      "state-offline",
      "state-connecting"
    );
    el.classList.add("state-" + st);
  }

  function renderNavPill() {
    if (!navPill || !navText) return;
    var d = state.data;
    if (!d) {
      var st0 = state.transport === "error" ? "offline" : "connecting";
      setStateClass(navPill, st0);
      navText.textContent = st0 === "offline" ? "Live: Offline" : "Live Monitor";
      navPill.title = "Open live simulation status monitor";
      return;
    }
    var eff = effectiveState(d);
    setStateClass(navPill, eff);
    if (eff === "running" || eff === "live_bench") {
      var act = d.active || {};
      var slug = act.slug || "sim";
      var cur = act.timeline && act.timeline.current ? act.timeline.current.id : "";
      var opt = act.optical || {};
      var srTxt = "";
      if (opt.nir_final_sr != null) {
        srTxt = " \u00b7 H " + (Number(opt.nir_final_sr) * 100).toFixed(1) + "%";
      } else if (opt.vis_final_sr != null) {
        srTxt = " \u00b7 SR " + (Number(opt.vis_final_sr) * 100).toFixed(1) + "%";
      }
      var tag = eff === "live_bench" ? "BENCH" : "LIVE";
      navText.textContent = tag + " \u00b7 " + slug + (cur ? " \u00b7 " + cur : "") + srTxt;
    } else if (eff === "idle") {
      navText.textContent = "Live \u00b7 Idle";
    } else if (eff === "stale") {
      navText.textContent = "Live \u00b7 Stale";
    } else {
      navText.textContent = "Live \u00b7 Offline";
    }
    navPill.title = (d.headline || "Live Simulation Status") +
      " (updated " + fmtAge(d.updated_epoch) + ")";
  }

  function renderHomeBanner() {
    if (!homeBanner) return;
    var d = state.data;
    var liveHref = relRoot + "/live/index.html";
    if (!d) {
      var st0 = state.transport === "error" ? "offline" : "connecting";
      setStateClass(homeBanner, st0);
      var msg = st0 === "offline"
        ? "Live telemetry feed unreachable (workstation offline or blocked)."
        : "Connecting to near-realtime simulation telemetry stream...";
      homeBanner.innerHTML =
        '<div class="home-live-top">' +
        '  <div class="home-live-title-group">' +
        '    <span class="live-state-badge state-' + st0 + '">' +
        '      <span class="live-dot"></span>' + stateLabel(st0) + "</span>" +
        '    <span class="home-live-headline">' + escHtml(msg) + "</span>" +
        "  </div>" +
        '  <a class="btn btn-secondary" href="' + escHtml(liveHref) + '">' +
        "Open Live Monitor &rarr;</a>" +
        "</div>";
      return;
    }

    var eff = effectiveState(d);
    setStateClass(homeBanner, eff);
    var host = d.host || {};
    var gpu = host.gpu || {};
    var act = d.active || null;
    var ageTxt = fmtAge(d.updated_epoch);

    if ((eff === "running" || eff === "live_bench") && act) {
      var tl = act.timeline || {};
      var curP = tl.current || null;
      var prog = act.progress || {};
      var opt = act.optical || {};
      var pct = prog.science_pct != null ? Number(prog.science_pct)
        : (prog.overall_pct != null ? Number(prog.overall_pct) : null);
      var kpis = [];
      if (curP && curP.id) {
        kpis.push("<span>Phase: <strong><code>" + escHtml(curP.id) + "</code></strong></span>");
      }
      if (prog.phys_done_s != null && prog.phys_total_s != null) {
        kpis.push(
          "<span>t<sub>phys</sub>: <strong>" + Number(prog.phys_done_s).toFixed(2) +
          " / " + Number(prog.phys_total_s).toFixed(1) + " s</strong></span>"
        );
      }
      if (opt.nir_final_sr != null) {
        kpis.push(
          "<span>H SR: <strong>" + (Number(opt.nir_final_sr) * 100).toFixed(1) + "%</strong></span>"
        );
      }
      if (opt.vis_final_sr != null) {
        kpis.push(
          "<span>Vis SR: <strong>" + (Number(opt.vis_final_sr) * 100).toFixed(1) +
          "%</strong></span>"
        );
      }
      kpis.push("<span>Elapsed: <strong>" + fmtDur(act.elapsed_s) + "</strong></span>");
      if (gpu.util_pct != null) {
        kpis.push(
          "<span>GPU: <strong>" + Number(gpu.util_pct).toFixed(0) + "%</strong>" +
          (gpu.power_w != null ? " (" + Number(gpu.power_w).toFixed(0) + " W)" : "") + "</span>"
        );
      }
      kpis.push("<span>Updated " + escHtml(ageTxt) + "</span>");

      var progHtml = "";
      if (pct != null) {
        var clamped = Math.max(0, Math.min(100, pct));
        progHtml =
          '<div class="home-live-progress">' +
          '  <div class="live-bar-track"><div class="live-bar-fill" style="width:' +
          clamped.toFixed(1) + '%"></div></div>' +
          '  <span class="muted"><strong>' + clamped.toFixed(1) + "%</strong></span>" +
          "</div>";
      }

      homeBanner.innerHTML =
        '<div class="home-live-top">' +
        '  <div class="home-live-title-group">' +
        '    <span class="live-state-badge state-' + eff + '">' +
        '      <span class="live-dot"></span>' + stateLabel(eff) + "</span>" +
        '    <span class="home-live-headline">' + escHtml(act.slug || d.headline) + "</span>" +
        (act.runner ? '<span class="param-pill"><code>' + escHtml(act.runner) + "</code></span>"
          : "") +
        "  </div>" +
        '  <a class="btn" href="' + escHtml(liveHref) + '">Watch Live Dashboard &rarr;</a>' +
        "</div>" +
        '<div class="home-live-meta">' + kpis.join("") + "</div>" +
        progHtml;
      return;
    }

    // Idle / stale / offline banner
    var rec = Array.isArray(d.recent_runs) && d.recent_runs.length ? d.recent_runs[0] : null;
    var metaParts = [];
    if (host.hostname) {
      metaParts.push("<span>Host: <strong><code>" + escHtml(host.hostname) + "</code></strong></span>");
    }
    if (gpu.name) {
      metaParts.push(
        "<span>GPU: <strong>" + escHtml(gpu.name.replace(" Server Edition", "")) + "</strong>" +
        (gpu.util_pct != null ? " (" + Number(gpu.util_pct).toFixed(0) + "%)" : "") + "</span>"
      );
    } else if (host.gpu_detected_name) {
      var shortGpu = String(host.gpu_detected_name).replace(" Server Edition", "");
      metaParts.push(
        "<span>GPU: <strong>" + escHtml(shortGpu) + "</strong> (telemetry offline)</span>"
      );
    }
    if (rec && rec.slug) {
      var recLink = rec.published
        ? '<a href="' + escHtml(relRoot + "/" + rec.slug + "/index.html") + '"><code>' +
          escHtml(rec.slug) + "</code></a>"
        : "<code>" + escHtml(rec.slug) + "</code>";
      var recSr = rec.nir_sr_pct != null ? " (H SR " + Number(rec.nir_sr_pct).toFixed(1) + "%)" : "";
      metaParts.push("<span>Latest run: " + recLink + escHtml(recSr) + "</span>");
    }
    metaParts.push("<span>Heartbeat " + escHtml(ageTxt) + "</span>");

    var headlineText = eff === "idle"
      ? "Workstation Online & Idle \u2014 Ready for AO Simulations"
      : (eff === "stale"
        ? "Live telemetry stale (last heartbeat " + ageTxt + ")"
        : "Live telemetry publisher offline");

    homeBanner.innerHTML =
      '<div class="home-live-top">' +
      '  <div class="home-live-title-group">' +
      '    <span class="live-state-badge state-' + eff + '">' +
      '      <span class="live-dot"></span>' + stateLabel(eff) + "</span>" +
      '    <span class="home-live-headline">' + escHtml(headlineText) + "</span>" +
      "  </div>" +
      '  <a class="btn btn-secondary" href="' + escHtml(liveHref) + '">Open Live Monitor &rarr;</a>' +
      "</div>" +
      '<div class="home-live-meta">' + metaParts.join("") + "</div>";
  }

  function notify() {
    renderNavPill();
    renderHomeBanner();
    listeners.forEach(function(fn) {
      try { fn(state); } catch (e) {}
    });
  }

  function applySnapshot(payload, transport) {
    if (payload && typeof payload === "object") {
      state.data = payload;
      state.lastRxMs = Date.now();
    }
    if (transport) state.transport = transport;
    state.error = "";
    notify();
  }

  var pollTimer = null;
  var es = null;
  var sseFails = 0;

  function fetchOnce() {
    if (typeof fetch !== "function") return;
    fetch(endpoint + "?t=" + Date.now(), { cache: "no-store" })
      .then(function(r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function(json) {
        applySnapshot(json, es ? state.transport : "poll");
      })
      .catch(function(err) {
        state.error = String(err || "fetch error");
        if (!state.data) state.transport = "error";
        notify();
      });
  }

  function startPolling() {
    if (pollTimer) return;
    state.transport = "poll";
    fetchOnce();
    pollTimer = setInterval(function() {
      if (!document.hidden) fetchOnce();
    }, 4000);
  }

  function connectSSE() {
    if (typeof EventSource === "undefined") {
      startPolling();
      return;
    }
    try {
      es = new EventSource(endpoint);
    } catch (e) {
      startPolling();
      return;
    }
    es.addEventListener("open", function() {
      sseFails = 0;
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
      state.transport = "sse";
      notify();
    });
    es.addEventListener("put", function(ev) {
      try {
        var msg = JSON.parse(ev.data);
        if (msg && msg.path === "/" && msg.data && typeof msg.data === "object") {
          applySnapshot(msg.data, "sse");
        } else if (msg && msg.path && msg.path !== "/") {
          fetchOnce();
        }
      } catch (e) {}
    });
    es.addEventListener("patch", function() {
      fetchOnce();
    });
    es.addEventListener("error", function() {
      sseFails++;
      if (sseFails >= 2) {
        try { es.close(); } catch (e) {}
        es = null;
        startPolling();
      }
    });
  }

  window.CACAO_LIVE_BUS = {
    getState: function() { return state; },
    effectiveState: effectiveState,
    stateLabel: stateLabel,
    fmtDur: fmtDur,
    fmtAge: fmtAge,
    escHtml: escHtml,
    refresh: fetchOnce,
    subscribe: function(fn) {
      listeners.push(fn);
      try { fn(state); } catch (e) {}
    }
  };

  renderNavPill();
  renderHomeBanner();
  connectSSE();

  setInterval(function() {
    if (!document.hidden && state.data) notify();
  }, 1000);
})();
