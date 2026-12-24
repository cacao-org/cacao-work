/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

(function() {
  var bus = window.CACAO_LIVE_BUS;
  var dashRoot = document.getElementById("live-dashboard-root");
  if (!bus || !dashRoot) return;

  var esc = bus.escHtml;
  var fmtDur = bus.fmtDur;
  var fmtAge = bus.fmtAge;

  var elConn = document.getElementById("live-conn-pill");
  var elUpdated = document.getElementById("live-updated-age");
  var elHostShort = document.getElementById("live-host-short");
  var elRefreshBtn = document.getElementById("live-refresh-btn");
  var elPauseBtn = document.getElementById("live-pause-btn");
  var elNotifyBtn = document.getElementById("live-notify-btn");
  var elFlowSvg = document.getElementById("live-flow-svg");
  var elHero = document.getElementById("live-hero-card");
  var elOptical = document.getElementById("live-optical-section");
  var elLoops = document.getElementById("live-loops-section");
  var elPhases = document.getElementById("live-phases-section");
  var elHostPanel = document.getElementById("live-host-panel");
  var elShmPanel = document.getElementById("live-shm-panel");
  var elRecentBody = document.getElementById("live-recent-tbody");
  var canvasSr = document.getElementById("live-chart-strehl");
  var canvasHw = document.getElementById("live-chart-hw");
  var tipSr = document.getElementById("live-chart-strehl-tip");
  var tipHw = document.getElementById("live-chart-hw-tip");
  var srNote = document.getElementById("live-chart-strehl-note");
  var hwNote = document.getElementById("live-chart-hw-note");

  var streamPaused = false;
  var notifyArmed = false;
  var prevEffState = "";
  var prevActiveSlug = "";
  var chartMeta = {};

  if (elRefreshBtn) {
    elRefreshBtn.addEventListener("click", function() {
      bus.refresh();
    });
  }
  if (elPauseBtn) {
    elPauseBtn.addEventListener("click", function() {
      streamPaused = !streamPaused;
      elPauseBtn.textContent = streamPaused ? "Resume" : "Pause";
      elPauseBtn.classList.toggle("active", streamPaused);
      elPauseBtn.setAttribute("aria-pressed", streamPaused ? "true" : "false");
      if (!streamPaused) {
        var st = bus.getState();
        if (st) renderAll(st);
      }
    });
  }
  if (elNotifyBtn) {
    elNotifyBtn.addEventListener("click", function() {
      notifyArmed = !notifyArmed;
      if (notifyArmed && "Notification" in window && Notification.permission === "default") {
        try { Notification.requestPermission(); } catch (e) {}
      }
      elNotifyBtn.textContent = notifyArmed ? "Alert Armed" : "Notify on Done";
      elNotifyBtn.classList.toggle("active", notifyArmed);
      elNotifyBtn.setAttribute("aria-pressed", notifyArmed ? "true" : "false");
    });
  }

  function cssVar(name, fallback) {
    var v = getComputedStyle(document.documentElement).getPropertyValue(name);
    return (v && v.trim()) ? v.trim() : fallback;
  }

  function drawLineChart(canvas, history, seriesDefs, opts) {
    if (!canvas) return;
    var ctx = canvas.getContext("2d");
    if (!ctx) return;
    var dpr = window.devicePixelRatio || 1;
    var rect = canvas.getBoundingClientRect();
    var w = Math.max(240, Math.round(rect.width || 480));
    var h = Math.max(160, Math.round(rect.height || 215));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    var bg = cssVar("--surface", "#ffffff");
    var gridCol = cssVar("--border", "#e2e8f0");
    var textCol = cssVar("--muted", "#475569");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    var padL = 44;
    var padR = 14;
    var padT = 18;
    var padB = 26;
    var pw = Math.max(10, w - padL - padR);
    var ph = Math.max(10, h - padT - padB);

    var pts = Array.isArray(history) ? history : [];
    var hasAny = false;
    var yMax = opts.yMax != null ? opts.yMax : 100;
    var yMin = opts.yMin != null ? opts.yMin : 0;

    seriesDefs.forEach(function(sd) {
      pts.forEach(function(p) {
        var v = p && p[sd.key];
        if (v != null && !isNaN(Number(v))) {
          hasAny = true;
          if (opts.autoMax && Number(v) > yMax) yMax = Number(v);
        }
      });
    });

    // Grid & Y labels
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = textCol;
    for (var gi = 0; gi <= 4; gi++) {
      var frac = gi / 4;
      var gy = padT + ph - frac * ph;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + pw, gy);
      ctx.stroke();
      var yv = yMin + frac * (yMax - yMin);
      var lbl = (opts.unit === "%") ? Math.round(yv) + "%" : Math.round(yv) + (opts.unit || "");
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(lbl, padL - 6, gy);
    }

    if (!hasAny || pts.length < 2) {
      ctx.fillStyle = textCol;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = "12px system-ui, -apple-system, sans-serif";
      ctx.fillText(opts.emptyMsg || "Waiting for live samples...", padL + pw / 2, padT + ph / 2);
      return;
    }

    var t0 = Number(pts[0].t || 0);
    var t1 = Number(pts[pts.length - 1].t || (t0 + 1));
    var span = Math.max(1, t1 - t0);

    // X axis labels
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("-" + fmtDur(span), padL, padT + ph + 7);
    ctx.textAlign = "right";
    ctx.fillText("now", padL + pw, padT + ph + 7);

    // Plot series
    seriesDefs.forEach(function(sd) {
      var scale = sd.scale || 1;
      ctx.strokeStyle = sd.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      var started = false;
      for (var i = 0; i < pts.length; i++) {
        var raw = pts[i] && pts[i][sd.key];
        if (raw == null || isNaN(Number(raw))) {
          started = false;
          continue;
        }
        var val = Number(raw) * scale;
        var x = padL + ((Number(pts[i].t || t0) - t0) / span) * pw;
        var yNorm = Math.max(0, Math.min(1, (val - yMin) / Math.max(1e-6, yMax - yMin)));
        var y = padT + ph - yNorm * ph;
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    });

    // Legend strip along top
    var lx = padL;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.font = "11px system-ui, -apple-system, sans-serif";
    seriesDefs.forEach(function(sd) {
      ctx.fillStyle = sd.color;
      ctx.fillRect(lx, 5, 10, 6);
      ctx.fillStyle = textCol;
      ctx.fillText(sd.label, lx + 14, 8);
      lx += ctx.measureText(sd.label).width + 28;
    });

    if (opts.hoverIdx != null && pts[opts.hoverIdx]) {
      var hx = padL + ((Number(pts[opts.hoverIdx].t || t0) - t0) / span) * pw;
      ctx.strokeStyle = cssVar("--muted", "#94a3b8");
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + ph); ctx.stroke();
      ctx.setLineDash([]);
      seriesDefs.forEach(function(sd) {
        var raw = pts[opts.hoverIdx][sd.key];
        if (raw == null || isNaN(Number(raw))) return;
        var val = Number(raw) * (sd.scale || 1);
        var yNorm = Math.max(0, Math.min(1, (val - yMin) / Math.max(1e-6, yMax - yMin)));
        var hy = padT + ph - yNorm * ph;
        ctx.fillStyle = sd.color;
        ctx.beginPath(); ctx.arc(hx, hy, 3.6, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = bg; ctx.lineWidth = 1.4; ctx.stroke();
      });
    }

    chartMeta[canvas.id] = {
      pts: pts, seriesDefs: seriesDefs, opts: opts,
      padL: padL, padT: padT, pw: pw, ph: ph, t0: t0, span: span
    };
  }

  function bindSparkHover(canvas, tipEl) {
    if (!canvas || !tipEl) return;
    canvas.addEventListener("mousemove", function(ev) {
      var m = chartMeta[canvas.id];
      if (!m || !m.pts || m.pts.length < 2) { tipEl.style.display = "none"; return; }
      var rect = canvas.getBoundingClientRect();
      var mx = ev.clientX - rect.left;
      if (mx < m.padL || mx > m.padL + m.pw) {
        tipEl.style.display = "none";
        m.opts.hoverIdx = null;
        drawLineChart(canvas, m.pts, m.seriesDefs, m.opts);
        return;
      }
      var targetT = m.t0 + ((mx - m.padL) / m.pw) * m.span;
      var best = 0, bestD = Infinity;
      for (var i = 0; i < m.pts.length; i++) {
        var dd = Math.abs(Number(m.pts[i].t || m.t0) - targetT);
        if (dd < bestD) { bestD = dd; best = i; }
      }
      m.opts.hoverIdx = best;
      drawLineChart(canvas, m.pts, m.seriesDefs, m.opts);
      var p = m.pts[best];
      var ago = Math.max(0, Number(m.pts[m.pts.length - 1].t || 0) - Number(p.t || 0));
      var lines = ["<strong>-" + fmtDur(ago) + "</strong>"];
      m.seriesDefs.forEach(function(sd) {
        var raw = p[sd.key];
        if (raw != null && !isNaN(Number(raw))) {
          var vFmt = sd.key === "w" ? (Number(raw).toFixed(1) + " W") : (Number(raw).toFixed(1) + (m.opts.unit || ""));
          lines.push('<span style="color:' + sd.color + '">&#9632;</span> ' + esc(sd.label.split(" (")[0]) + ": " + vFmt);
        }
      });
      tipEl.innerHTML = lines.join("<br>");
      tipEl.style.display = "block";
      tipEl.style.left = (mx > rect.width * 0.6 ? Math.max(8, mx - 180) : mx + 12) + "px";
      tipEl.style.top = "10px";
    });
    canvas.addEventListener("mouseleave", function() {
      tipEl.style.display = "none";
      var m = chartMeta[canvas.id];
      if (m) { m.opts.hoverIdx = null; drawLineChart(canvas, m.pts, m.seriesDefs, m.opts); }
    });
  }
  bindSparkHover(canvasSr, tipSr);
  bindSparkHover(canvasHw, tipHw);

  function renderLiveFlowSvg(act, eff) {
    if (!elFlowSvg) return;
    var active = Boolean(act && (eff === "running" || eff === "live_bench"));
    var loops = (act && act.loops) || {};
    var opt = (act && act.optical) || {};
    var s1On = Boolean(loops.stage1 && loops.stage1.loop_on === true);
    var s2On = Boolean(loops.stage2 && loops.stage2.loop_on === true);
    var s3On = Boolean(loops.stage3 && loops.stage3.loop_on === true);

    function boxCls(on, present) {
      if (!active) return "lf-node lf-idle";
      if (on) return "lf-node lf-closed";
      return present ? "lf-node lf-open" : "lf-node lf-idle";
    }
    var s1Sub = opt.nir_stg1_sr != null ? ("H SR " + (Number(opt.nir_stg1_sr) * 100).toFixed(1) + "%") : (s1On ? "CLOSED 1 kHz" : "Standby");
    var s2Sub = opt.vis_final_sr != null ? ("Vis SR " + (Number(opt.vis_final_sr) * 100).toFixed(1) + "%") : (s2On ? "CLOSED 2 kHz" : "Standby");
    var s3Sub = opt.lowfs_light_pct != null ? ("LOWFS " + Number(opt.lowfs_light_pct).toFixed(0) + "%") : (s3On ? "CLOSED 500 Hz" : "Standby");
    var atmSub = active ? ("Live " + (act.fps_running_count || 0) + " FPS") : "Workstation Idle";
    var wfeTxt = opt.final_wfe_nm != null ? (Number(opt.final_wfe_nm).toFixed(0) + " nm WFE") : (opt.nir_final_sr != null ? ("H SR " + (Number(opt.nir_final_sr) * 100).toFixed(1) + "%") : "Science PSF");

    elFlowSvg.innerHTML =
      '<svg class="live-flow-svg" viewBox="0 0 880 112" role="img" aria-label="Live AO Loop Signal Flow">' +
        '<path class="lf-wire' + (active ? " lf-wire-active" : "") + '" d="M168,56 L216,56"/>' +
        '<path class="lf-wire' + (s1On ? " lf-wire-closed" : (active ? " lf-wire-active" : "")) + '" d="M388,56 L436,56"/>' +
        '<path class="lf-wire' + (s2On ? " lf-wire-closed" : (active ? " lf-wire-active" : "")) + '" d="M608,56 L656,56"/>' +
        '<path class="lf-fb' + (s3On ? " lf-fb-active" : "") + '" d="M744,88 C744,106 522,106 522,88"/>' +
        '<g class="' + (active ? "lf-node lf-sim" : "lf-node lf-idle") + '" transform="translate(12,20)">' +
          '<rect width="156" height="68" rx="10"></rect>' +
          '<text x="12" y="24" class="lf-tag">ATM + BENCH</text>' +
          '<text x="12" y="43" class="lf-title">milkatmturb / cacaosim</text>' +
          '<text x="12" y="59" class="lf-sub">' + esc(atmSub) + "</text>" +
        "</g>" +
        '<g class="' + boxCls(s1On, Boolean(loops.stage1)) + '" transform="translate(216,20)">' +
          '<rect width="172" height="68" rx="10"></rect>' +
          '<text x="12" y="24" class="lf-tag">STAGE 1 · AO3K</text>' +
          '<text x="12" y="43" class="lf-title">DM1 64x64 + J-PyWFS</text>' +
          '<text x="12" y="59" class="lf-sub">' + esc(s1Sub) + "</text>" +
        "</g>" +
        '<g class="' + boxCls(s2On, Boolean(loops.stage2)) + '" transform="translate(436,20)">' +
          '<rect width="172" height="68" rx="10"></rect>' +
          '<text x="12" y="24" class="lf-tag">STAGE 2 · SCExAO</text>' +
          '<text x="12" y="43" class="lf-title">DM2 50x50 + Vis-PyWFS</text>' +
          '<text x="12" y="59" class="lf-sub">' + esc(s2Sub) + "</text>" +
        "</g>" +
        '<g class="' + boxCls(s3On, Boolean(loops.stage3)) + '" transform="translate(656,20)">' +
          '<rect width="212" height="68" rx="10"></rect>' +
          '<text x="12" y="24" class="lf-tag">STAGE 3 · CORO &amp; LLOWFS</text>' +
          '<text x="12" y="43" class="lf-title">' + esc(wfeTxt) + "</text>" +
          '<text x="12" y="59" class="lf-sub">' + esc(s3Sub) + " (ZPO &rarr; Stg2)</text>" +
        "</g>" +
      "</svg>";
  }

  function renderHero(d, eff) {
    if (!elHero) return;
    elHero.classList.remove(
      "state-running", "state-live_bench", "state-idle",
      "state-stale", "state-offline", "state-connecting"
    );
    elHero.classList.add("state-" + eff);

    var act = d && d.active ? d.active : null;
    if ((eff === "running" || eff === "live_bench") && act) {
      var opts = act.options || {};
      var pills = [];
      if (act.runner) pills.push("runner: " + act.runner);
      if (opts.bench_mode) pills.push("mode: " + opts.bench_mode);
      if (opts.seeing_arcsec != null) pills.push('seeing: ' + opts.seeing_arcsec + '"');
      if (opts.phys_time_s != null) pills.push("phys: " + opts.phys_time_s + " s");
      if (opts.predictive) {
        var pfStr = (opts.pf_mode || "ar").toUpperCase();
        if (opts.pf_blocksize) pfStr += " B=" + opts.pf_blocksize;
        if (opts.pf_order) pfStr += " P=" + opts.pf_order;
        pills.push("PF: " + pfStr);
      }
      if (opts.selflearn) pills.push("Self-Learning");
      if (opts.petal_ctrl) pills.push("Petal Ctrl");
      if (opts.vis_ttm_mode) pills.push("VisTTM: " + opts.vis_ttm_mode);
      if (opts.wfs1_mod_rad != null) pills.push("WFS1 mod=" + opts.wfs1_mod_rad + " l/D");
      if (opts.no_lowfs) pills.push("LLOWFS off");
      if (act.study_parent) pills.push("study: " + act.study_parent);

      var pillsHtml = pills.map(function(p) {
        return '<span class="param-pill">' + esc(p) + "</span>";
      }).join("");

      var prog = act.progress || {};
      var tl = act.timeline || {};
      var curP = tl.current || null;
      var ovPct = prog.overall_pct != null ? Number(prog.overall_pct) : null;
      var sciPct = prog.science_pct != null ? Number(prog.science_pct) : null;
      var progBoxes = "";
      if (ovPct != null) {
        var phaseLbl = curP ? curP.id : "running";
        var cntStr = (tl.total_expected > 0)
          ? ("Step " + (Number(tl.completed_count || 0) + 1) + " / " + tl.total_expected)
          : "";
        progBoxes +=
          '<div class="live-progress-box">' +
          '  <div class="live-progress-hdr"><span><strong>Pipeline Progress</strong> ' +
          "<code>" + esc(phaseLbl) + "</code></span>" +
          '  <span class="muted">' + esc(cntStr) + " (" + ovPct.toFixed(0) + "%)</span></div>" +
          '  <div class="live-bar-track"><div class="live-bar-fill" style="width:' +
          Math.max(0, Math.min(100, ovPct)).toFixed(1) + '%"></div></div>' +
          "</div>";
      }
      if (sciPct != null || (prog.phys_done_s != null && prog.phys_total_s != null)) {
        var sp = sciPct != null ? sciPct : 0;
        var etaStr = prog.science_eta_s != null ? (" \u00b7 ETA " + fmtDur(prog.science_eta_s)) : "";
        var physStr = (prog.phys_done_s != null && prog.phys_total_s != null)
          ? (Number(prog.phys_done_s).toFixed(2) + " / " + Number(prog.phys_total_s).toFixed(1) + " s")
          : (sp.toFixed(1) + "%");
        progBoxes +=
          '<div class="live-progress-box">' +
          '  <div class="live-progress-hdr"><span><strong>Science Integration</strong></span>' +
          '  <span class="muted"><strong>' + esc(physStr) + "</strong>" + esc(etaStr) + "</span></div>" +
          '  <div class="live-bar-track"><div class="live-bar-fill" style="width:' +
          Math.max(0, Math.min(100, sp)).toFixed(1) + '%"></div></div>' +
          "</div>";
      }

      var curDesc = (curP && curP.label) ? curP.label : (d.headline || "");
      elHero.innerHTML =
        '<div class="live-hero-hdr">' +
        "  <div>" +
        '    <span class="live-state-badge state-' + eff + '">' +
        '      <span class="live-dot"></span>' + bus.stateLabel(eff) + "</span>" +
        '    <h2 class="live-hero-title">' + esc(act.slug || "Active Simulation") + "</h2>" +
        '    <p class="live-hero-sub">' + esc(curDesc) + "</p>" +
        "  </div>" +
        '  <div class="kpi-card">' +
        '    <div class="kpi-label">Wall Elapsed</div>' +
        '    <div class="kpi-value">' + fmtDur(act.elapsed_s) + "</div>" +
        '    <div class="kpi-sub">PID ' + esc(act.pid || "\u2014") + " \u00b7 " +
        esc(act.fps_running_count || 0) + " FPS RUN</div>" +
        "  </div>" +
        "</div>" +
        '<div class="param-list">' + pillsHtml + "</div>" +
        (progBoxes ? '<div class="live-progress-grid">' + progBoxes + "</div>" : "");
      return;
    }

    var host = (d && d.host) || {};
    var rec = (d && Array.isArray(d.recent_runs) && d.recent_runs.length)
      ? d.recent_runs[0] : null;
    var subText = eff === "idle"
      ? "The simulation workstation is online and idle. Live metrics, phase timelines, and " +
        "optical Strehl charts will appear here automatically within ~2 seconds when any run starts."
      : (eff === "stale"
        ? "No fresh heartbeat received since " + fmtAge(d && d.updated_epoch) + "."
        : "The local status publisher is currently offline or unreachable.");
    var recHtml = "";
    if (rec && rec.slug) {
      var href = rec.published ? ("../" + rec.slug + "/index.html") : "";
      recHtml =
        '<div class="param-list" style="margin-top:0.75rem;">' +
        '<span class="param-pill">Latest run: <strong>' + esc(rec.slug) + "</strong></span>" +
        (rec.nir_sr_pct != null
          ? '<span class="param-pill">H SR: ' + Number(rec.nir_sr_pct).toFixed(2) + "%</span>" : "") +
        (rec.vis_sr_pct != null
          ? '<span class="param-pill">Vis SR: ' + Number(rec.vis_sr_pct).toFixed(2) + "%</span>" : "") +
        (rec.wfe_nm != null
          ? '<span class="param-pill">WFE: ' + Number(rec.wfe_nm).toFixed(1) + " nm</span>" : "") +
        (href ? '<a class="btn btn-sm" href="' + esc(href) + '">Open Report &rarr;</a>' : "") +
        "</div>";
    }
    elHero.innerHTML =
      '<div class="live-hero-hdr">' +
      "  <div>" +
      '    <span class="live-state-badge state-' + eff + '">' +
      '      <span class="live-dot"></span>' + bus.stateLabel(eff) + "</span>" +
      '    <h2 class="live-hero-title">' +
      (eff === "idle" ? "No Active Simulation Running" : "Live Status " + bus.stateLabel(eff)) +
      "</h2>" +
      '    <p class="live-hero-sub">' + esc(subText) + "</p>" +
      "  </div>" +
      '  <div class="kpi-card">' +
      '    <div class="kpi-label">Workstation</div>' +
      '    <div class="kpi-value"><code>' + esc(host.hostname || "\u2014") + "</code></div>" +
      '    <div class="kpi-sub">Heartbeat ' + esc(fmtAge(d && d.updated_epoch)) + "</div>" +
      "  </div>" +
      "</div>" + recHtml;
  }

  function kpiHtml(label, val, sub) {
    return '<div class="kpi-card"><div class="kpi-label">' + esc(label) +
      '</div><div class="kpi-value">' + esc(val) +
      '</div><div class="kpi-sub">' + esc(sub) + "</div></div>";
  }

  function renderOpticalAndLoops(d, eff) {
    var act = (d && (eff === "running" || eff === "live_bench")) ? d.active : null;
    if (elOptical) {
      if (!act) {
        elOptical.innerHTML =
          '<div class="live-empty-note">Live optical Strehl &amp; wavefront telemetry is active ' +
          "during simulation runs. See Recent Completed Runs below for archived results.</div>";
      } else {
        var opt = act.optical || {};
        var cards = [];
        cards.push(kpiHtml(
          "H-Band Final Strehl",
          opt.nir_final_sr != null ? (Number(opt.nir_final_sr) * 100).toFixed(2) + "%" : "\u2014",
          "1.65 um long exposure"
        ));
        cards.push(kpiHtml(
          "H-Band Stage-1 Strehl",
          opt.nir_stg1_sr != null ? (Number(opt.nir_stg1_sr) * 100).toFixed(2) + "%" : "\u2014",
          "Post-AO3k (64x64 DM)"
        ));
        cards.push(kpiHtml(
          "Vis Final Strehl",
          opt.vis_final_sr != null ? (Number(opt.vis_final_sr) * 100).toFixed(2) + "%" : "\u2014",
          "0.75 um focal plane"
        ));
        cards.push(kpiHtml(
          "Coronagraph Peak",
          opt.coro_sr != null ? Number(opt.coro_sr).toExponential(2) : "\u2014",
          "Post-Lyot H-band"
        ));
        cards.push(kpiHtml(
          "LOWFS Light Fraction",
          opt.lowfs_light_pct != null ? Number(opt.lowfs_light_pct).toFixed(1) + "%" : "\u2014",
          "Reflected Lyot pupil"
        ));
        cards.push(kpiHtml(
          "Instantaneous Strehl",
          opt.strehl_inst != null ? (Number(opt.strehl_inst) * 100).toFixed(1) + "%" : "\u2014",
          "Turbulence gain: " + (opt.turb_gain != null ? opt.turb_gain : "\u2014")
        ));
        if (opt.final_wfe_nm != null) {
          cards.push(kpiHtml(
            "Final Residual WFE",
            Number(opt.final_wfe_nm).toFixed(1) + " nm",
            opt.stg1_wfe_nm != null
              ? ("Post-AO3k: " + Number(opt.stg1_wfe_nm).toFixed(1) + " nm")
              : "In-DAG wf_stats"
          ));
        }
        elOptical.innerHTML = '<div class="kpi-grid">' + cards.join("") + "</div>";
      }
    }

    if (elLoops) {
      if (!act) {
        elLoops.innerHTML = "";
      } else {
        var loops = act.loops || {};
        var ctrls = act.controllers || {};
        var stageMeta = [
          { key: "stage1", title: "Stage 1 \u00b7 AO3k (mfilt-1)", desc: "64x64 DM \u00b7 J-band PyWFS" },
          { key: "stage2", title: "Stage 2 \u00b7 SCExAO (mfilt-2)", desc: "50x50 DM \u00b7 Vis PyWFS + ZPO" },
          { key: "stage3", title: "Stage 3 \u00b7 LLOWFS (mfilt-3)", desc: "14 Zernikes \u00b7 Lyot-Refl" }
        ];
        var cardsHtml = [];
        stageMeta.forEach(function(sm) {
          var l = loops[sm.key];
          if (!l) return;
          var cls = l.loop_on === true ? "loop-closed" : (l.loop_on === false ? "loop-open" : "");
          var stLbl = l.loop_on === true ? "CLOSED" : (l.loop_on === false ? "OPEN" : "INIT");
          var kv = [];
          if (l.gain != null) kv.push("gain=" + l.gain);
          if (l.mult != null) kv.push("mult=" + l.mult);
          if (l.pf_mix != null) kv.push("pf_mix=" + l.pf_mix);
          cardsHtml.push(
            '<div class="live-loop-card ' + cls + '">' +
            '  <div class="live-loop-hdr"><strong>' + esc(sm.title) + "</strong>" +
            '  <span class="live-loop-state">' + stLbl + "</span></div>" +
            '  <div class="muted" style="font-size:0.78rem;">' + esc(sm.desc) + "</div>" +
            '  <div class="param-list" style="margin-top:0.4rem;">' +
            kv.map(function(x) { return '<span class="param-pill"><code>' + esc(x) + "</code></span>"; }).join("") +
            "  </div>" +
            "</div>"
          );
        });
        if (ctrls.petal) {
          var pt = ctrls.petal;
          var wStr = Array.isArray(pt.wraps)
            ? pt.wraps.map(function(v) { return v == null ? "?" : Math.round(v); }).join(",")
            : "\u2014";
          cardsHtml.push(
            '<div class="live-loop-card ' + (pt.enabled ? "loop-closed" : "loop-open") + '">' +
            '  <div class="live-loop-hdr"><strong>Petal Unwrapper (petal-1)</strong>' +
            '  <span class="live-loop-state">' + (pt.enabled ? "ACTIVE" : "STANDBY") + "</span></div>" +
            '  <div class="param-list">' +
            '<span class="param-pill"><code>jumps=' + esc(pt.n_jumps != null ? pt.n_jumps : 0) + "</code></span>" +
            '<span class="param-pill"><code>wraps=(' + esc(wStr) + ")</code></span>" +
            "  </div></div>"
          );
        }
        if (ctrls.vis_ttm) {
          var vt = ctrls.vis_ttm;
          cardsHtml.push(
            '<div class="live-loop-card ' + (vt.enabled ? "loop-closed" : "loop-open") + '">' +
            '  <div class="live-loop-hdr"><strong>Vis PyWFS TTM (vis_tt-2)</strong>' +
            '  <span class="live-loop-state">' + (vt.enabled ? "ACTIVE" : "STANDBY") + "</span></div>" +
            '  <div class="param-list">' +
            '<span class="param-pill"><code>steps=' + esc(vt.n_steps != null ? vt.n_steps : 0) + "</code></span>" +
            (vt.cmd_x_mas != null
              ? '<span class="param-pill"><code>cmd=(' + Number(vt.cmd_x_mas).toFixed(1) + "," +
                Number(vt.cmd_y_mas || 0).toFixed(1) + ") mas</code></span>" : "") +
            "  </div></div>"
          );
        }
        elLoops.innerHTML = cardsHtml.length
          ? '<div class="live-loops-grid">' + cardsHtml.join("") + "</div>"
          : "";
      }
    }
  }

  function renderPhases(d, eff) {
    if (!elPhases) return;
    var act = (d && (eff === "running" || eff === "live_bench")) ? d.active : null;
    var tl = act && act.timeline ? act.timeline : null;
    var phases = tl && Array.isArray(tl.phases) ? tl.phases : [];
    if (!phases.length) {
      elPhases.innerHTML =
        '<div class="live-empty-note">' +
        (act
          ? "No <code>compute_phases.tsv</code> phase markers recorded for this session yet."
          : "Execution phase timeline will appear here as soon as a simulation starts.") +
        "</div>";
      return;
    }

    var totalDur = 0;
    phases.forEach(function(p) { totalDur += Math.max(0.5, Number(p.duration_s || 0)); });
    var segs = phases.map(function(p) {
      var pct = Math.max(2, (Math.max(0.5, Number(p.duration_s || 0)) / Math.max(1, totalDur)) * 100);
      var aCls = p.state === "active" ? " phase-active" : "";
      var tip = p.id + " (" + fmtDur(p.duration_s) + "): " + (p.label || "");
      return '<div class="live-phase-seg cat-' + esc(p.category || "simulation") + aCls +
        '" style="flex:' + pct.toFixed(2) + ' 1 0;" title="' + esc(tip) + '"></div>';
    }).join("");

    var items = phases.map(function(p, idx) {
      var aCls = p.state === "active" ? " phase-active" : "";
      var badge = p.state === "active" ? "RUNNING" : "DONE";
      return '<div class="live-phase-item cat-' + esc(p.category || "simulation") + aCls + '">' +
        '  <div class="live-phase-item-hdr">' +
        "    <span>" + (idx + 1) + ". <code>" + esc(p.id) + "</code></span>" +
        '    <span class="muted">' + fmtDur(p.duration_s) + " \u00b7 " + badge + "</span>" +
        "  </div>" +
        '  <div class="muted" style="margin-top:0.2rem;">' + esc(p.label || "") + "</div>" +
        "</div>";
    }).join("");

    elPhases.innerHTML =
      '<div class="live-phase-track">' + segs + "</div>" +
      '<div class="live-phase-list">' + items + "</div>";
  }

  function renderHostAndShm(d, eff) {
    if (elHostPanel) {
      var host = (d && d.host) || {};
      var gpu = host.gpu || null;
      var cpuPct = host.cpu_pct != null ? Number(host.cpu_pct) : 0;
      var memPct = (host.mem_used_gib != null && host.mem_total_gib)
        ? (Number(host.mem_used_gib) / Number(host.mem_total_gib)) * 100 : 0;
      var loadStr = Array.isArray(host.load_avg)
        ? host.load_avg.map(function(x) { return x == null ? "\u2014" : Number(x).toFixed(2); }).join(" / ")
        : "\u2014";
      var gpuHtml = "";
      if (gpu) {
        var gPct = gpu.util_pct != null ? Number(gpu.util_pct) : 0;
        var vPct = (gpu.mem_used_mib != null && gpu.mem_total_mib)
          ? (Number(gpu.mem_used_mib) / Number(gpu.mem_total_mib)) * 100 : 0;
        gpuHtml =
          '<div class="live-meter-row">' +
          '  <div class="live-meter-hdr"><span><strong>GPU Compute</strong> (' +
          esc(gpu.name || "GPU") + ")</span><span><strong>" + gPct.toFixed(0) + "%</strong>" +
          (gpu.power_w != null ? " \u00b7 " + Number(gpu.power_w).toFixed(1) + " W" : "") +
          (gpu.temp_c != null ? " \u00b7 " + Number(gpu.temp_c).toFixed(0) + " &deg;C" : "") +
          "</span></div>" +
          '  <div class="live-bar-track"><div class="live-bar-fill fill-gpu" style="width:' +
          Math.max(0, Math.min(100, gPct)).toFixed(1) + '%"></div></div>' +
          "</div>" +
          '<div class="live-meter-row">' +
          '  <div class="live-meter-hdr"><span><strong>GPU VRAM</strong></span><span>' +
          (gpu.mem_used_mib != null ? (Number(gpu.mem_used_mib) / 1024).toFixed(1) : "\u2014") +
          " / " +
          (gpu.mem_total_mib != null ? (Number(gpu.mem_total_mib) / 1024).toFixed(1) : "\u2014") +
          " GiB (" + vPct.toFixed(1) + "%)</span></div>" +
          '  <div class="live-bar-track"><div class="live-bar-fill fill-mem" style="width:' +
          Math.max(0, Math.min(100, vPct)).toFixed(1) + '%"></div></div>' +
          "</div>";
      } else if (host.gpu_detected_name || host.gpu_error) {
        var detName = host.gpu_detected_name || "NVIDIA GPU";
        var errTxt = host.gpu_error || "Telemetry unavailable";
        gpuHtml =
          '<div class="live-meter-row live-gpu-warn">' +
          '  <div class="live-meter-hdr">' +
          "    <span><strong>GPU</strong> (" + esc(detName) + ")</span>" +
          '    <span class="live-gpu-warn-badge">Telemetry Offline</span>' +
          "  </div>" +
          '  <div class="live-gpu-warn-detail">' + esc(errTxt) + "</div>" +
          "</div>";
      }

      var cpuSockets = host.cpu_sockets != null ? Number(host.cpu_sockets) : 0;
      var cpuCores = host.cpu_cores != null ? Number(host.cpu_cores) : 0;
      var cpuThreads = host.cpu_count != null ? Number(host.cpu_count) : 0;
      var cpuPrefix = cpuSockets > 1 ? (cpuSockets + "\u00d7 ") : "";
      var cpuParen = " (\u2014 threads)";
      if (cpuCores > 0 && cpuThreads > 0 && cpuCores !== cpuThreads) {
        cpuParen = " (" + cpuCores + " cores / " + cpuThreads + " threads)";
      } else if (cpuThreads > 0) {
        cpuParen = " (" + cpuThreads + " threads)";
      }

      elHostPanel.innerHTML =
        "<h3>Host Hardware &amp; Compute</h3>" +
        '<div class="muted" style="font-size:0.8rem;margin-bottom:0.55rem;">' +
        "<code>" + esc(host.hostname || "\u2014") + "</code> \u00b7 " +
        esc(cpuPrefix + (host.cpu_model || "")) + esc(cpuParen) + "</div>" +
        gpuHtml +
        '<div class="live-meter-row">' +
        '  <div class="live-meter-hdr"><span><strong>CPU Utilization</strong></span><span>' +
        cpuPct.toFixed(1) + "% \u00b7 load " + esc(loadStr) + "</span></div>" +
        '  <div class="live-bar-track"><div class="live-bar-fill" style="width:' +
        Math.max(0, Math.min(100, cpuPct)).toFixed(1) + '%"></div></div>' +
        "</div>" +
        '<div class="live-meter-row">' +
        '  <div class="live-meter-hdr"><span><strong>System RAM</strong></span><span>' +
        esc(host.mem_used_gib != null ? host.mem_used_gib : "\u2014") + " / " +
        esc(host.mem_total_gib != null ? host.mem_total_gib : "\u2014") + " GiB (" +
        memPct.toFixed(1) + "%)</span></div>" +
        '  <div class="live-bar-track"><div class="live-bar-fill fill-mem" style="width:' +
        Math.max(0, Math.min(100, memPct)).toFixed(1) + '%"></div></div>' +
        "</div>";
    }

    if (elShmPanel) {
      var act = (d && (eff === "running" || eff === "live_bench")) ? d.active : null;
      if (!act) {
        elShmPanel.innerHTML =
          "<h3>Live SHM Streams &amp; MILK FPS Units</h3>" +
          '<div class="live-empty-note">No active MILK shared-memory sandbox detected.</div>';
        return;
      }
      var streams = Array.isArray(act.streams) ? act.streams : [];
      var fpsList = Array.isArray(act.fps_units) ? act.fps_units : [];
      var rows = streams.map(function(s) {
        return "<tr><td><code>" + esc(s.name) + "</code></td>" +
          "<td><code>" + esc(s.size || "") + "</code></td>" +
          '<td style="text-align:right;"><code>' + esc(s.cnt0 != null ? s.cnt0 : "\u2014") + "</code></td>" +
          '<td style="text-align:right;"><strong>' +
          (s.hz != null ? Number(s.hz).toFixed(1) + " Hz" : "\u2014") + "</strong></td></tr>";
      }).join("");
      var tbl = rows
        ? '<div class="table-wrap"><table><thead><tr><th>Stream</th><th>Size</th>' +
          '<th style="text-align:right;">cnt0</th><th style="text-align:right;">Rate</th>' +
          "</tr></thead><tbody>" + rows + "</tbody></table></div>"
        : '<div class="live-empty-note">Waiting for key optical SHM streams...</div>';
      var chips = fpsList.map(function(u) {
        var rCls = u.state === "RUN" ? " fps-run" : "";
        return '<span class="live-fps-chip' + rCls + '">' + esc(u.name) +
          " (" + esc(u.state) + ")</span>";
      }).join("");

      elShmPanel.innerHTML =
        "<h3>Live SHM Streams (" + esc(act.stream_total_count || streams.length) +
        ") &amp; FPS Units (" + esc(act.fps_running_count || 0) + "/" +
        esc(act.fps_total_count || fpsList.length) + " RUN)</h3>" +
        tbl +
        (chips ? '<div class="live-fps-chips">' + chips + "</div>" : "");
    }
  }

  function renderRecentRuns(d) {
    if (!elRecentBody) return;
    var runs = (d && Array.isArray(d.recent_runs)) ? d.recent_runs : [];
    if (!runs.length) {
      elRecentBody.innerHTML =
        '<tr><td colspan="7" class="muted">No recent simulation outputs discovered yet.</td></tr>';
      return;
    }
    elRecentBody.innerHTML = runs.map(function(r) {
      var slugCell = r.published
        ? '<a href="../' + esc(r.slug) + '/index.html"><strong><code>' + esc(r.slug) +
          "</code></strong></a>"
        : "<code>" + esc(r.slug) + '</code> <span class="muted">(local only)</span>';
      var nir = r.nir_sr_pct != null ? Number(r.nir_sr_pct).toFixed(2) + "%" : "\u2014";
      var vis = r.vis_sr_pct != null ? Number(r.vis_sr_pct).toFixed(2) + "%" : "\u2014";
      var wfe = r.wfe_nm != null ? Number(r.wfe_nm).toFixed(1) + " nm" : "\u2014";
      var wall = r.wall_s != null ? fmtDur(r.wall_s) : "\u2014";
      var linkCell = r.published
        ? '<a class="btn-sm" href="../' + esc(r.slug) + '/index.html">Report &rarr;</a>'
        : '<span class="muted">Not published</span>';
      return "<tr>" +
        "<td>" + slugCell + "</td>" +
        '<td style="text-align:right;"><code>' + esc(nir) + "</code></td>" +
        '<td style="text-align:right;"><code>' + esc(vis) + "</code></td>" +
        '<td style="text-align:right;"><code>' + esc(wfe) + "</code></td>" +
        '<td style="text-align:right;"><code>' + esc(wall) + "</code></td>" +
        '<td style="text-align:right;"><span class="muted">' + esc(r.updated_utc || "") + "</span></td>" +
        "<td>" + linkCell + "</td></tr>";
    }).join("");
  }

  function renderCharts(d) {
    var hist = (d && Array.isArray(d.history)) ? d.history : [];
    var cGood = cssVar("--good", "#059669");
    var cAccent = cssVar("--accent", "#1d4ed8");
    var cWarn = cssVar("--warn", "#d97706");
    var cSim = cssVar("--cat-simulation", "#7e22ce");
    var cLoop = cssVar("--cat-loop_operation", "#0369a1");

    drawLineChart(canvasSr, hist, [
      { key: "nir", label: "H-Band Final SR (%)", color: cGood },
      { key: "s1", label: "H-Band Stg1 SR (%)", color: cAccent },
      { key: "vis", label: "Vis Final SR (%)", color: cWarn }
    ], {
      yMin: 0,
      yMax: 100,
      unit: "%",
      emptyMsg: "Optical Strehl curves appear live while an AO simulation runs."
    });
    if (srNote) {
      srNote.textContent = hist.length + " sample(s) in rolling window";
    }

    drawLineChart(canvasHw, hist, [
      { key: "gpu", label: "GPU Util (%)", color: cSim },
      { key: "cpu", label: "CPU Util (%)", color: cLoop },
      { key: "w", label: "GPU Power (x0.2 % of 500W)", color: cWarn, scale: 0.2 }
    ], {
      yMin: 0,
      yMax: 100,
      unit: "%",
      emptyMsg: "Waiting for host GPU/CPU telemetry samples..."
    });
    if (hwNote) {
      var last = hist.length ? hist[hist.length - 1] : null;
      if (last && last.w != null) {
        hwNote.textContent = "Latest GPU power: " + Number(last.w).toFixed(1) + " W";
      } else if (d && d.host && !d.host.gpu && d.host.gpu_error) {
        hwNote.textContent =
          "CPU utilization (%) \u00b7 GPU telemetry offline (" + d.host.gpu_error + ")";
      } else {
        hwNote.textContent = "GPU / CPU utilization (%)";
      }
    }
  }

  function renderAll(st) {
    if (streamPaused) return;
    var d = st.data;
    var eff = bus.effectiveState(d);

    /* Optional completion notification when an active run transitions to idle */
    if (notifyArmed && (prevEffState === "running" || prevEffState === "live_bench") && eff === "idle") {
      var doneMsg = "AO simulation completed" + (prevActiveSlug ? (": " + prevActiveSlug) : "");
      if ("Notification" in window && Notification.permission === "granted") {
        try { new Notification("cacao-work Live Monitor", { body: doneMsg }); } catch (e) {}
      }
      document.title = "\u2713 Done \u00b7 " + document.title.replace(/^\u2713 Done \u00b7 /, "");
    }
    prevEffState = eff;
    if (d && d.active && d.active.slug) prevActiveSlug = d.active.slug;

    renderLiveFlowSvg(d && d.active ? d.active : null, eff);

    if (elConn) {
      elConn.classList.remove("conn-sse", "conn-poll", "conn-err");
      if (st.transport === "sse") {
        elConn.classList.add("conn-sse");
        elConn.textContent = "SSE Push Active";
      } else if (st.transport === "poll") {
        elConn.classList.add("conn-poll");
        elConn.textContent = "Polling (4s)";
      } else if (st.transport === "error") {
        elConn.classList.add("conn-err");
        elConn.textContent = "Disconnected";
      } else {
        elConn.textContent = "Connecting...";
      }
    }
    if (elUpdated) {
      elUpdated.textContent = d && d.updated_epoch
        ? ("Updated " + fmtAge(d.updated_epoch) + " (" + (d.updated_human || "") + ")")
        : "Awaiting first telemetry packet...";
    }
    if (elHostShort) {
      var hn = (d && d.host && d.host.hostname) ? d.host.hostname : "\u2014";
      var seq = (d && d.heartbeat_seq != null) ? (" \u00b7 seq #" + d.heartbeat_seq) : "";
      elHostShort.textContent = hn + seq;
    }

    renderHero(d, eff);
    renderOpticalAndLoops(d, eff);
    renderPhases(d, eff);
    renderHostAndShm(d, eff);
    renderRecentRuns(d);
    renderCharts(d);
  }

  bus.subscribe(renderAll);

  window.addEventListener("resize", function() {
    var st = bus.getState();
    if (st && st.data) renderCharts(st.data);
  });
  window.addEventListener("cacao:themechange", function() {
    var st = bus.getState();
    if (st && st.data) renderCharts(st.data);
  });
})();
