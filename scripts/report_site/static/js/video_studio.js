/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */
/* Synchronized WFS/PSF Telemetry Movie Studio: frame stepping, speed, live HUD & click-to-seek scrubber. */

(function() {
  var vsDataEl = document.getElementById("video-studio-data");
  var video = document.getElementById("vs-video");
  var canvas = document.getElementById("vs-scrubber-canvas");
  if (!vsDataEl || !video || !canvas || !canvas.getContext) return;

  var vsData = {};
  try { vsData = JSON.parse(vsDataEl.textContent || "{}"); } catch (e) { return; }
  var clips = Array.isArray(vsData.clips) ? vsData.clips : [];
  if (!clips.length) return;

  var optData = {};
  var optEl = document.getElementById("optical-explorer-data");
  if (optEl) {
    try { optData = JSON.parse(optEl.textContent || "{}"); } catch (e) {}
  }

  var panel = document.getElementById("vs-panel");
  var hudEl = document.getElementById("vs-hud");
  var playBtn = document.getElementById("vs-play-btn");
  var prevBtn = document.getElementById("vs-step-prev");
  var nextBtn = document.getElementById("vs-step-next");
  var dlLink = document.getElementById("vs-download");
  var jumpBar = document.getElementById("vs-jump-btns");
  var tipEl = document.getElementById("vs-scrubber-tip");
  var clipBtns = Array.from(document.querySelectorAll("[data-vs-clip]"));
  var speedBtns = Array.from(document.querySelectorAll("[data-vs-speed]"));

  var activeClip = clips[0];
  var activeSpeed = 1.0;
  var scrubbing = false;
  var hoverX = null;
  var lastBox = null;
  var rafId = 0;

  function isDark() {
    var a = document.documentElement.getAttribute("data-theme");
    if (a === "dark") return true;
    if (a === "light") return false;
    return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  }

  function interp(xs, ys, t) {
    if (!xs || !ys || !xs.length) return NaN;
    if (t <= xs[0]) return ys[0];
    if (t >= xs[xs.length - 1]) return ys[xs.length - 1];
    var lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) {
      var m = (lo + hi) >> 1;
      if (xs[m] <= t) lo = m; else hi = m;
    }
    var dx = xs[hi] - xs[lo];
    if (dx <= 1e-12) return ys[lo];
    return ys[lo] + ((t - xs[lo]) / dx) * (ys[hi] - ys[lo]);
  }

  function clipWindow() {
    var wf = optData.wf_timeseries || {};
    var sr = optData.strehl_timeseries || {};
    var t0 = activeClip.t_start_s;
    var t1 = activeClip.t_end_s;
    if (!(t1 > t0)) {
      var xs = wf.t_phys_s || sr.t_phys_s || [0, 10];
      t0 = xs[0] || 0;
      t1 = xs[xs.length - 1] || 10;
    }
    return { t0: t0, t1: t1 };
  }

  function videoDuration() {
    if (isFinite(video.duration) && video.duration > 0.05) return video.duration;
    if (activeClip.playback_duration_s > 0.05) return activeClip.playback_duration_s;
    return 10.0;
  }

  function currentPhysTime() {
    var w = clipWindow();
    var dur = videoDuration();
    var frac = Math.max(0, Math.min(1, (video.currentTime || 0) / dur));
    return w.t0 + frac * (w.t1 - w.t0);
  }

  function seekToPhysTime(tPhys) {
    var w = clipWindow();
    var dur = videoDuration();
    var frac = Math.max(0, Math.min(1, (tPhys - w.t0) / Math.max(w.t1 - w.t0, 1e-6)));
    try { video.currentTime = frac * dur; } catch (e) {}
    drawScrubber();
    updateHud();
  }

  function buildJumpButtons() {
    if (!jumpBar) return;
    var w = clipWindow();
    var wf = optData.wf_timeseries || {};
    var sr = optData.strehl_timeseries || {};
    var jumps = [];

    if (wf.t_phys_s && wf.rms_final_nm) {
      var bestWfe = -Infinity, bestWT = NaN;
      for (var i = 0; i < wf.t_phys_s.length; i++) {
        var tw = wf.t_phys_s[i];
        if (tw < w.t0 || tw > w.t1) continue;
        if (isFinite(wf.rms_final_nm[i]) && wf.rms_final_nm[i] > bestWfe) {
          bestWfe = wf.rms_final_nm[i]; bestWT = tw;
        }
      }
      if (isFinite(bestWT)) {
        jumps.push({ t: bestWT, label: "Peak WFE (" + bestWfe.toFixed(0) + " nm @ " + bestWT.toFixed(2) + "s)" });
      }
    }
    if (sr.t_phys_s && sr.vis_final_inst) {
      var minSr = Infinity, minST = NaN;
      for (var j = 0; j < sr.t_phys_s.length; j++) {
        var ts = sr.t_phys_s[j];
        if (ts < w.t0 || ts > w.t1) continue;
        if (isFinite(sr.vis_final_inst[j]) && sr.vis_final_inst[j] < minSr) {
          minSr = sr.vis_final_inst[j]; minST = ts;
        }
      }
      if (isFinite(minST)) {
        jumps.push({ t: minST, label: "Min Vis SR (" + (minSr * 100).toFixed(1) + "% @ " + minST.toFixed(2) + "s)" });
      }
    }
    (optData.events || []).forEach(function(ev) {
      if (ev.t >= w.t0 && ev.t <= w.t1) {
        jumps.push({ t: ev.t, label: ev.label + " (@ " + ev.t.toFixed(2) + "s)" });
      }
    });

    if (!jumps.length) {
      jumpBar.innerHTML = '<span class="muted">Playhead synced to clip timeline</span>';
      return;
    }
    jumpBar.innerHTML = '<span class="filter-inline-label">Jump to:</span>' + jumps.map(function(jp, idx) {
      return '<button type="button" class="btn-sm" data-vs-jump="' + idx + '">' + jp.label + "</button>";
    }).join("");
    jumpBar.querySelectorAll("[data-vs-jump]").forEach(function(b) {
      b.addEventListener("click", function() {
        var jp = jumps[parseInt(b.getAttribute("data-vs-jump") || "0", 10)];
        if (jp) {
          video.pause();
          syncPlayBtn();
          seekToPhysTime(jp.t);
        }
      });
    });
  }

  function updateHud() {
    if (!hudEl) return;
    var t = currentPhysTime();
    var w = clipWindow();
    var dur = videoDuration();
    var nFr = activeClip.n_frames || Math.round(dur * (activeClip.fps || 30));
    var curFr = Math.min(nFr, Math.max(1, Math.round(((video.currentTime || 0) / dur) * nFr) + 1));
    var wf = optData.wf_timeseries || {};
    var sr = optData.strehl_timeseries || {};
    var pt = optData.perturb_timeseries || {};

    var parts = [
      '<span class="vs-hud-item"><span>t_phys</span><strong>' + t.toFixed(w.t1 - w.t0 < 1 ? 4 : 2) + " s</strong></span>",
      '<span class="vs-hud-item"><span>Frame</span><strong>' + curFr + " / " + nFr + "</strong></span>"
    ];
    var wfeFin = interp(wf.t_phys_s, wf.rms_final_nm, t);
    if (isFinite(wfeFin)) {
      parts.push('<span class="vs-hud-item"><span>Final WFE</span><strong style="color:#059669">' + wfeFin.toFixed(1) + " nm</strong></span>");
    }
    var wfeS1 = interp(wf.t_phys_s, wf.rms_stg1_nm, t);
    if (isFinite(wfeS1)) {
      parts.push('<span class="vs-hud-item"><span>Stg-1 WFE</span><strong style="color:#2563eb">' + wfeS1.toFixed(1) + " nm</strong></span>");
    }
    var hSr = interp(sr.t_phys_s, sr.nir_final_inst, t);
    if (isFinite(hSr)) {
      parts.push('<span class="vs-hud-item"><span>H SR</span><strong style="color:#10b981">' + (hSr * 100).toFixed(1) + "%</strong></span>");
    }
    var vSr = interp(sr.t_phys_s, sr.vis_final_inst, t);
    if (isFinite(vSr)) {
      parts.push('<span class="vs-hud-item"><span>Vis SR</span><strong style="color:#3b82f6">' + (vSr * 100).toFixed(1) + "%</strong></span>");
    }
    var pet = interp(pt.t_phys_s, pt.petal_rms_nm, t);
    if (isFinite(pet) && pet > 0.5) {
      parts.push('<span class="vs-hud-item"><span>Petaling</span><strong style="color:#ea580c">' + pet.toFixed(0) + " nm</strong></span>");
    }
    hudEl.innerHTML = parts.join("");
  }

  function drawScrubber() {
    var dpr = window.devicePixelRatio || 1;
    var wPx = canvas.clientWidth || 760;
    var hPx = 152;
    canvas.width = Math.round(wPx * dpr);
    canvas.height = Math.round(hPx * dpr);
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var dark = isDark();
    var bg = dark ? "#0f172a" : "#ffffff";
    var grid = dark ? "#253349" : "#e2e8f0";
    var txt = dark ? "#cbd5e1" : "#475569";
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, wPx, hPx);

    var pad = { l: 54, r: 54, t: 22, b: 28 };
    var pw = Math.max(80, wPx - pad.l - pad.r);
    var ph = Math.max(40, hPx - pad.t - pad.b);
    var win = clipWindow();
    var span = Math.max(win.t1 - win.t0, 1e-6);

    /* Grid */
    ctx.strokeStyle = grid;
    ctx.fillStyle = txt;
    ctx.lineWidth = 1;
    ctx.font = "10.5px ui-monospace, monospace";
    for (var gi = 0; gi <= 3; gi++) {
      var gy = pad.t + (ph * gi) / 3;
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    var dec = span < 1 ? 3 : 1;
    for (var xi = 0; xi <= 5; xi++) {
      var gx = pad.l + (pw * xi) / 5;
      ctx.fillText((win.t0 + (span * xi) / 5).toFixed(dec) + "s", gx, pad.t + ph + 6);
    }

    var wf = optData.wf_timeseries || {};
    var sr = optData.strehl_timeseries || {};
    var wfeMax = 100;
    if (wf.t_phys_s && wf.rms_final_nm) {
      var mxW = 0;
      for (var i = 0; i < wf.t_phys_s.length; i++) {
        if (wf.t_phys_s[i] >= win.t0 && wf.t_phys_s[i] <= win.t1 && isFinite(wf.rms_final_nm[i])) {
          if (wf.rms_final_nm[i] > mxW) mxW = wf.rms_final_nm[i];
        }
      }
      if (mxW > 1) wfeMax = mxW * 1.18;
    }

    /* Left axis (WFE nm) & Right axis (Strehl %) */
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillStyle = "#059669";
    ctx.fillText(Math.round(wfeMax) + " nm", pad.l - 5, pad.t);
    ctx.fillText("0", pad.l - 5, pad.t + ph);
    ctx.textAlign = "left";
    ctx.fillStyle = "#2563eb";
    ctx.fillText("100%", pad.l + pw + 5, pad.t);
    ctx.fillText("0%", pad.l + pw + 5, pad.t + ph);

    ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.font = "600 11px system-ui, sans-serif";
    ctx.fillStyle = dark ? "#f1f5f9" : "#0f172a";
    ctx.fillText("Synchronized Scrubber: Final WFE [nm] (green) · H SR [%] (teal) · Vis SR [%] (blue)", pad.l, 5);

    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();

    function plotCurve(xs, ys, yMax, mult, col, dash) {
      if (!xs || !ys || !xs.length) return;
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.9;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      var started = false;
      for (var k = 0; k < xs.length; k++) {
        if (xs[k] < win.t0 - span * 0.05 || xs[k] > win.t1 + span * 0.05) continue;
        var v = ys[k] * mult;
        if (!isFinite(v)) { started = false; continue; }
        var px = pad.l + ((xs[k] - win.t0) / span) * pw;
        var py = pad.t + (1 - Math.max(0, Math.min(1, v / yMax))) * ph;
        if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    plotCurve(wf.t_phys_s, wf.rms_final_nm, wfeMax, 1, "#059669", []);
    plotCurve(sr.t_phys_s, sr.nir_final_inst, 100, 100, "#14b8a6", [5, 3]);
    plotCurve(sr.t_phys_s, sr.vis_final_inst, 100, 100, "#2563eb", []);

    /* Events */
    (optData.events || []).forEach(function(ev) {
      if (ev.t < win.t0 || ev.t > win.t1) return;
      var ex = pad.l + ((ev.t - win.t0) / span) * pw;
      ctx.strokeStyle = "rgba(234,88,12,0.72)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(ex, pad.t); ctx.lineTo(ex, pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);
    });

    /* Live Playhead */
    var tNow = currentPhysTime();
    var pFrac = Math.max(0, Math.min(1, (tNow - win.t0) / span));
    var pxNow = pad.l + pFrac * pw;
    ctx.fillStyle = dark ? "rgba(245,158,11,0.12)" : "rgba(245,158,11,0.10)";
    ctx.fillRect(pad.l, pad.t, pxNow - pad.l, ph);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(pxNow, pad.t); ctx.lineTo(pxNow, pad.t + ph); ctx.stroke();
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.moveTo(pxNow - 5, pad.t); ctx.lineTo(pxNow + 5, pad.t); ctx.lineTo(pxNow, pad.t + 7);
    ctx.closePath(); ctx.fill();

    if (hoverX !== null && hoverX >= pad.l && hoverX <= pad.l + pw) {
      ctx.strokeStyle = dark ? "rgba(148,163,184,0.55)" : "rgba(51,65,85,0.45)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(hoverX, pad.t); ctx.lineTo(hoverX, pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();

    lastBox = { pad: pad, pw: pw, ph: ph, win: win, span: span };
  }

  function syncPlayBtn() {
    if (playBtn) playBtn.textContent = video.paused ? "Play" : "Pause";
  }

  function tick() {
    drawScrubber();
    updateHud();
    if (!video.paused && !video.ended) {
      rafId = window.requestAnimationFrame(tick);
    } else {
      rafId = 0;
    }
  }

  function ensureLoop() {
    if (!rafId && !video.paused) rafId = window.requestAnimationFrame(tick);
  }

  function selectClip(clipId) {
    var next = clips.find(function(c) { return c.id === clipId; }) || clips[0];
    activeClip = next;
    clipBtns.forEach(function(b) { b.classList.toggle("active", b.getAttribute("data-vs-clip") === next.id); });
    var wasPaused = video.paused;
    if (next.poster) video.setAttribute("poster", next.poster);
    var srcEl = document.getElementById("vs-source");
    if (srcEl) srcEl.setAttribute("src", next.video);
    video.src = next.video;
    video.load();
    video.playbackRate = activeSpeed;
    if (!wasPaused) {
      var pr = video.play();
      if (pr && pr.catch) pr.catch(function() {});
    }
    if (dlLink) dlLink.setAttribute("href", next.video);
    buildJumpButtons();
    drawScrubber();
    updateHud();
  }

  clipBtns.forEach(function(b) {
    b.addEventListener("click", function() { selectClip(b.getAttribute("data-vs-clip")); });
  });

  speedBtns.forEach(function(b) {
    b.addEventListener("click", function() {
      activeSpeed = parseFloat(b.getAttribute("data-vs-speed") || "1") || 1;
      video.playbackRate = activeSpeed;
      speedBtns.forEach(function(x) { x.classList.toggle("active", x === b); });
    });
  });

  if (playBtn) {
    playBtn.addEventListener("click", function() {
      if (video.paused) {
        var pr = video.play();
        if (pr && pr.catch) pr.catch(function() {});
      } else {
        video.pause();
      }
      syncPlayBtn();
    });
  }
  function stepFrames(delta) {
    video.pause();
    syncPlayBtn();
    var dt = 1.0 / (activeClip.fps || 30.0);
    var dur = videoDuration();
    var target = Math.max(0, Math.min(dur - 0.001, (video.currentTime || 0) + delta * dt));
    try { video.currentTime = target; } catch (e) {}
    drawScrubber();
    updateHud();
  }
  if (prevBtn) prevBtn.addEventListener("click", function() { stepFrames(-1); });
  if (nextBtn) nextBtn.addEventListener("click", function() { stepFrames(1); });

  if (panel) {
    panel.addEventListener("keydown", function(ev) {
      if (ev.key === " " && document.activeElement !== video) {
        ev.preventDefault();
        if (video.paused) video.play(); else video.pause();
        syncPlayBtn();
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault(); stepFrames(-1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault(); stepFrames(1);
      }
    });
  }

  function seekFromPointer(clientX) {
    if (!lastBox) return;
    var rect = canvas.getBoundingClientRect();
    var mx = clientX - rect.left;
    var frac = Math.max(0, Math.min(1, (mx - lastBox.pad.l) / lastBox.pw));
    var tPhys = lastBox.win.t0 + frac * lastBox.span;
    seekToPhysTime(tPhys);
  }

  canvas.addEventListener("mousedown", function(ev) {
    if (ev.button !== 0) return;
    scrubbing = true;
    seekFromPointer(ev.clientX);
  });
  window.addEventListener("mousemove", function(ev) {
    if (scrubbing) seekFromPointer(ev.clientX);
  });
  window.addEventListener("mouseup", function() { scrubbing = false; });

  canvas.addEventListener("mousemove", function(ev) {
    if (!lastBox) return;
    var rect = canvas.getBoundingClientRect();
    var mx = ev.clientX - rect.left;
    hoverX = mx;
    drawScrubber();
    if (!tipEl) return;
    if (mx < lastBox.pad.l || mx > lastBox.pad.l + lastBox.pw) { tipEl.style.display = "none"; return; }
    var frac = (mx - lastBox.pad.l) / lastBox.pw;
    var t = lastBox.win.t0 + frac * lastBox.span;
    var wf = optData.wf_timeseries || {};
    var sr = optData.strehl_timeseries || {};
    var lines = ["<strong>Seek to t = " + t.toFixed(lastBox.span < 1 ? 4 : 2) + " s</strong>"];
    var wv = interp(wf.t_phys_s, wf.rms_final_nm, t);
    if (isFinite(wv)) lines.push("Final WFE: " + wv.toFixed(1) + " nm");
    var hv = interp(sr.t_phys_s, sr.nir_final_inst, t);
    if (isFinite(hv)) lines.push("H SR: " + (hv * 100).toFixed(1) + "%");
    var vv = interp(sr.t_phys_s, sr.vis_final_inst, t);
    if (isFinite(vv)) lines.push("Vis SR: " + (vv * 100).toFixed(1) + "%");
    tipEl.innerHTML = lines.join("<br>");
    tipEl.style.display = "block";
    tipEl.style.left = (mx > rect.width * 0.65 ? Math.max(8, mx - 180) : mx + 12) + "px";
    tipEl.style.top = "10px";
  });
  canvas.addEventListener("mouseleave", function() {
    hoverX = null;
    if (tipEl) tipEl.style.display = "none";
    drawScrubber();
  });

  video.addEventListener("play", function() { syncPlayBtn(); ensureLoop(); });
  video.addEventListener("pause", function() { syncPlayBtn(); drawScrubber(); updateHud(); });
  video.addEventListener("seeked", function() { drawScrubber(); updateHud(); });
  video.addEventListener("timeupdate", function() { if (video.paused) { drawScrubber(); updateHud(); } });
  video.addEventListener("loadedmetadata", function() { video.playbackRate = activeSpeed; drawScrubber(); updateHud(); });

  window.addEventListener("resize", drawScrubber);
  window.addEventListener("cacao:themechange", drawScrubber);

  buildJumpButtons();
  syncPlayBtn();
  drawScrubber();
  updateHud();
  ensureLoop();
})();
