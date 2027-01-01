/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

(function () {
  "use strict";

  var root = document.getElementById("sim-runner-root");
  if (!root) return;

  function parseJsonEl(id, fallback) {
    var el = document.getElementById(id);
    if (!el) return fallback;
    try {
      return JSON.parse(el.textContent || "");
    } catch (_e) {
      return fallback;
    }
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtDur(sec) {
    if (sec == null || isNaN(sec)) return "\u2014";
    var s = Math.max(0, Math.round(Number(sec)));
    var m = Math.floor(s / 60);
    var r = s % 60;
    return m > 0 ? m + "m " + r + "s" : r + "s";
  }

  function fmtPct(v) {
    if (v == null || isNaN(Number(v))) return "\u2014";
    return (Number(v) * 100).toFixed(1) + "%";
  }

  function fmtUtcDay(d) {
    return (d || new Date()).toISOString().slice(0, 10);
  }

  var fbCfg = parseJsonEl("runner-firebase-config", {});
  var schema = parseJsonEl("runner-schema-data", { options: [], tier_caps: {} });
  var presets = parseJsonEl("runner-presets-data", []);

  var optByKey = {};
  (schema.options || []).forEach(function (o) {
    optByKey[o.key] = o;
  });
  var presetById = {};
  (presets || []).forEach(function (p) {
    presetById[p.id] = p;
  });

  // DOM elements
  var elWorkerBadge = document.getElementById("run-worker-badge");
  var elWorkerState = document.getElementById("run-worker-state");
  var elWorkerNote = document.getElementById("run-worker-note");
  var elQueueDepth = document.getElementById("run-queue-depth-pill");
  var elSignedOutBtns = document.getElementById("run-signed-out-btns");
  var elSignedInBar = document.getElementById("run-signed-in-bar");
  var elUserIdent = document.getElementById("run-user-identity");
  var elUserTier = document.getElementById("run-user-tier");
  var elUserQuota = document.getElementById("run-user-quota");
  var elGateCard = document.getElementById("run-gate-card");
  var elGateContent = document.getElementById("run-gate-content");
  var elPresetSel = document.getElementById("run-preset-select");
  var elLabel = document.getElementById("run-job-label");
  var elNotes = document.getElementById("run-job-notes");
  var elForceFresh = document.getElementById("run-force-fresh");
  var elCliPreview = document.getElementById("run-cli-preview");
  var elEtaEstimate = document.getElementById("run-eta-estimate");
  var elSubmitMsg = document.getElementById("run-submit-msg");
  var btnSubmit = document.getElementById("btn-submit-job");
  var elQueueSec = document.getElementById("run-queue-section");
  var elActiveList = document.getElementById("run-active-list");
  var elHistoryTbody = document.getElementById("run-history-tbody");
  var elAdvSearch = document.getElementById("run-adv-search");
  var elAdvCount = document.getElementById("run-adv-count");

  var state = {
    fbReady: false,
    auth: null,
    db: null,
    user: null,
    profile: null,
    accessReq: null,
    jobs: {},
    jobsFilter: "all",
    workerStatus: null,
    unsubs: [],
  };

  function setFeedback(text, kind) {
    if (!elSubmitMsg) return;
    elSubmitMsg.textContent = text || "";
    elSubmitMsg.className = "run-feedback " + (kind || "muted");
  }

  function getOptInputs() {
    return Array.from(root.querySelectorAll("[data-opt-key]"));
  }

  function clearFormFields() {
    getOptInputs().forEach(function (el) {
      if (el.type === "checkbox") el.checked = false;
      else el.value = "";
    });
  }

  function applyParamsToForm(params, labelText) {
    clearFormFields();
    if (params && typeof params === "object") {
      Object.keys(params).forEach(function (k) {
        var el = root.querySelector('[data-opt-key="' + k + '"]');
        if (!el) return;
        var v = params[k];
        if (el.type === "checkbox") {
          el.checked = Boolean(v) && String(v) !== "0" && String(v).toLowerCase() !== "false";
        } else if (v !== null && v !== undefined) {
          el.value = String(v);
        }
      });
    }
    if (labelText && elLabel) {
      elLabel.value = String(labelText).slice(0, 80);
    }
    refreshCliPreview();
  }

  function collectParams() {
    var params = {};
    var errors = [];
    var tier = (state.profile && state.profile.tier) ? String(state.profile.tier) : "collaborator";
    var caps = (schema.tier_caps && schema.tier_caps[tier]) || {};
    var maxPhysOverride = (state.profile && state.profile.max_phys_time)
      ? Number(state.profile.max_phys_time) : null;

    getOptInputs().forEach(function (el) {
      var key = el.getAttribute("data-opt-key");
      var spec = optByKey[key];
      if (!spec) return;
      if (el.type === "checkbox") {
        if (el.checked) params[key] = true;
        return;
      }
      var raw = (el.value || "").trim();
      if (raw === "") return;
      if (spec.type === "int") {
        var iv = Number(raw);
        if (!Number.isInteger(iv)) {
          errors.push(spec.flag + " must be an integer");
          return;
        }
        var hi = spec.max != null ? Number(spec.max) : 1e6;
        if (caps[key] != null) hi = Math.min(hi, Number(caps[key]));
        var lo = spec.min != null ? Number(spec.min) : -1e6;
        if (iv < lo || iv > hi) {
          errors.push(spec.flag + " must be in [" + lo + ", " + hi + "] for tier " + tier);
          return;
        }
        params[key] = iv;
      } else if (spec.type === "float") {
        var fv = Number(raw);
        if (!isFinite(fv)) {
          errors.push(spec.flag + " must be a finite number");
          return;
        }
        var fhi = spec.max != null ? Number(spec.max) : 1e6;
        if (caps[key] != null) fhi = Math.min(fhi, Number(caps[key]));
        if (key === "phys_time" && maxPhysOverride) fhi = Math.min(60, maxPhysOverride);
        var flo = spec.min != null ? Number(spec.min) : -1e6;
        if (fv < flo || fv > fhi) {
          errors.push(spec.flag + " must be in [" + flo + ", " + fhi + "] for tier " + tier);
          return;
        }
        params[key] = fv;
      } else {
        params[key] = raw;
      }
    });

    if (params.phys_time == null && !params.preset) {
      params.phys_time = 10.0;
    }
    return { params: params, errors: errors };
  }

  var STD_PRESETS = {
    DEFAULT: true,
    "DEFAULT-BRIGHT": true,
    "DEFAULT-SLOW": true,
    "DEFAULT-BRIGHT-SLOW": true,
    "DEFAULT-FAINT": true,
    "DEFAULT-MVM": true,
    "DEFAULT-F": true,
    "DEFAULT-F-NULL": true,
    STAGE1: true,
  };
  var FFT_PRESETS = {
    DEFAULT: true,
    "DEFAULT-BRIGHT": true,
    "DEFAULT-SLOW": true,
    "DEFAULT-BRIGHT-SLOW": true,
    "DEFAULT-FAINT": true,
    "DEFAULT-F": true,
    "DEFAULT-F-NULL": true,
  };

  function estimateWallSec(p) {
    var preset = String(p.preset || "").toUpperCase();
    var isStd = Boolean(STD_PRESETS[preset]);
    var defaultPhys = isStd ? 30.0 : 10.0;
    var phys = Number(p.phys_time != null ? p.phys_time : defaultPhys);
    var noStg2 = Boolean(p.no_stage2) || preset === "STAGE1";
    var modular = p.bench_mode === "modular";
    var pred = Boolean(p.predictive) || isStd;
    var pfMode = p.pf_mode || (isStd ? "eof" : "ar");
    var defaultWarm = isStd ? 30.0 : (pred && pfMode === "eof" ? 14.0 : (pred ? 2.0 : 0.0));
    var pfWarm = p.pf_warmup_sec != null ? Number(p.pf_warmup_sec) : defaultWarm;

    var wfsRecon = p.wfs_recon || "";
    var wfs1 = p.wfs1_recon || wfsRecon || (FFT_PRESETS[preset] ? "fft" : "mvm");
    var wfs2 = p.wfs2_recon || wfsRecon || (FFT_PRESETS[preset] && !noStg2 ? "fft" : "mvm");
    var isFft = wfs1 === "fft" || (!noStg2 && wfs2 === "fft");

    var base = noStg2 ? 100.0 : (isFft ? 240.0 : 210.0);
    if (p.no_selfrm) base -= 30.0;
    if (p.no_fast_calib) base += 55.0;
    var ratio;
    if (noStg2) {
      ratio = isFft ? 12.0 : 7.0;
    } else if (isFft) {
      ratio = (pred && pfMode === "eof") ? 19.5 : 16.0;
    } else {
      ratio = (pred && pfMode === "eof") ? 11.0 : 8.0;
    }
    if (modular) ratio *= 2.2;
    return Math.max(45, Math.round(base + (phys + pfWarm * 0.90) * ratio));
  }

  function buildCliString(params) {
    var parts = ["./scripts/run-ao3k-scexao.sh"];
    if (params.preset) parts.push("--preset", String(params.preset));
    Object.keys(params).sort().forEach(function (k) {
      if (k === "preset") return;
      var spec = optByKey[k];
      if (!spec) return;
      if (spec.type === "bool") {
        if (params[k]) parts.push(spec.flag);
      } else {
        parts.push(spec.flag, String(params[k]));
      }
    });
    return parts.join(" ");
  }

  var SCENARIO_PRESETS = {
    default: {
      label: "DEFAULT 30s AO3k+SCExAO (Cal-FFT-GN R_null)",
      params: { preset: "DEFAULT", phys_time: 30.0, pf_warmup_sec: 30.0 },
    },
    default_bright: {
      label: "DEFAULT-BRIGHT (m=6, 1x wind, 30s)",
      params: { preset: "DEFAULT-BRIGHT", phys_time: 30.0, pf_warmup_sec: 30.0 },
    },
    default_slow: {
      label: "DEFAULT-SLOW (m=8, 0.05x wind, 30s)",
      params: { preset: "DEFAULT-SLOW", phys_time: 30.0, pf_warmup_sec: 30.0 },
    },
    default_bright_slow: {
      label: "DEFAULT-BRIGHT-SLOW (m=6, 0.05x wind, 30s)",
      params: { preset: "DEFAULT-BRIGHT-SLOW", phys_time: 30.0, pf_warmup_sec: 30.0 },
    },
    default_faint: {
      label: "DEFAULT-FAINT (m=10.5, 250 Hz both stages + MR-DM1, 30s)",
      params: { preset: "DEFAULT-FAINT", phys_time: 30.0, pf_warmup_sec: 30.0 },
    },
    default_mvm: {
      label: "DEFAULT-MVM Linear SVD Baseline (30s)",
      params: { preset: "DEFAULT-MVM", phys_time: 30.0, pf_warmup_sec: 30.0 },
    },
    stage1: {
      label: "STAGE 1 Only (AO3k 1 kHz, 30s)",
      params: { preset: "STAGE1", phys_time: 30.0, pf_warmup_sec: 30.0, no_stage2: true, no_lowfs: true },
    },
    faint: {
      label: "Faint Star m=12 Stress Test",
      params: { preset: "DEFAULT", phys_time: 30.0, pf_warmup_sec: 30.0, star_mag: 12.0 },
    },
    harsh_adc: {
      label: "Harsh 1.3\" Seeing + 60 deg ADC",
      params: { preset: "DEFAULT", phys_time: 30.0, pf_warmup_sec: 30.0, seeing: 1.3, zenith_deg: 60.0 },
    },
    clean_atm: {
      label: "Clean Atmosphere (No Perturbations)",
      params: { preset: "DEFAULT", phys_time: 30.0, pf_warmup_sec: 30.0, no_perturb: true },
    },
  };

  function updatePhysicsPreview(p, estSec) {
    var elR0 = document.getElementById("rp-r0");
    var elTau = document.getElementById("rp-tau0");
    var elZen = document.getElementById("rp-zen");
    var elEta = document.getElementById("rp-eta");
    if (!elR0) return;
    var see = Number(p.seeing != null ? p.seeing : 0.8);
    if (!isFinite(see) || see <= 0.05) see = 0.8;
    var zen = Number(p.zenith_deg != null ? p.zenith_deg : 30.0);
    if (!isFinite(zen) || zen < 0) zen = 30.0;
    var preset = String(p.preset || "").toUpperCase();
    var dspd = p.disturb_speed != null
      ? Number(p.disturb_speed)
      : ((preset === "DEFAULT-SLOW" || preset === "DEFAULT-BRIGHT-SLOW") ? 0.05 : 1.0);
    if (!isFinite(dspd) || dspd <= 0) dspd = 1.0;
    var zenRad = (Math.min(75, zen) * Math.PI) / 180.0;
    var airmass = 1.0 / Math.max(0.25, Math.cos(zenRad));
    /* Maunakea von Karman approximate scaling around 0.80" -> r0(500nm) ~ 10.7 cm */
    var r0_500 = 10.7 * Math.pow(0.8 / see, 1.05) * Math.pow(airmass, -0.6);
    var r0_165 = r0_500 * Math.pow(1.65 / 0.5, 1.2);
    var vEff = 9.74 * dspd;
    var r0m = r0_500 / 100.0;
    var tau0Ms = (0.314 * r0m / vEff) * 1000.0;
    var fgHz = (0.427 * vEff) / Math.max(r0m, 1e-4);
    /* Approximate Maunakea atmospheric dispersion Vis(0.75)-H(1.65) ~ 260 mas * tan(z) */
    var dispMas = 260.0 * Math.tan(zenRad);
    elR0.textContent = r0_500.toFixed(1) + " / " + r0_165.toFixed(1) + " cm";
    if (elTau) elTau.textContent = tau0Ms.toFixed(2) + " ms \u00b7 " + fgHz.toFixed(1) + " Hz";
    if (elZen) elZen.textContent = "z=" + zen.toFixed(0) + "\u00b0 (X=" + airmass.toFixed(2) + ", ~" + Math.round(dispMas) + " mas)";
    if (elEta) elEta.textContent = "~" + fmtDur(estSec);
  }

  function refreshCliPreview() {
    var res = collectParams();
    var est = estimateWallSec(res.params);
    if (elCliPreview) elCliPreview.textContent = buildCliString(res.params);
    if (elEtaEstimate) {
      elEtaEstimate.textContent = " \u00b7 Est. wall time on scexaoda: ~" + fmtDur(est);
    }
    updatePhysicsPreview(res.params, est);
    updateSubmitEnabled(res.errors);
  }

  function updateSubmitEnabled(validationErrors) {
    if (!btnSubmit) return;
    var errs = validationErrors || [];
    if (errs.length > 0) {
      btnSubmit.disabled = true;
      setFeedback(errs[0], "err");
      return;
    }
    if (!state.fbReady) {
      btnSubmit.disabled = true;
      return;
    }
    if (!state.user) {
      btnSubmit.disabled = true;
      setFeedback("Sign in with Google or GitHub above to submit a simulation.", "muted");
      return;
    }
    if (!state.profile || !state.profile.approved) {
      btnSubmit.disabled = true;
      setFeedback("Your account must be approved before submitting GPU jobs.", "muted");
      return;
    }
    var tier = String(state.profile.tier || "collaborator");
    var active = Number(state.profile.active_job_count || 0);
    var maxQ = Number(state.profile.max_queued || 1);
    if (tier !== "admin" && active >= maxQ) {
      btnSubmit.disabled = true;
      setFeedback(
        "Active job limit reached (" + active + "/" + maxQ + "). Wait for completion or cancel your queued job.",
        "muted"
      );
      return;
    }
    btnSubmit.disabled = false;
    if (elSubmitMsg && elSubmitMsg.classList.contains("err")) {
      setFeedback("", "muted");
    }
  }

  // Advanced search filter
  if (elAdvSearch) {
    elAdvSearch.addEventListener("input", function () {
      var q = elAdvSearch.value.toLowerCase().trim();
      var advRoot = document.getElementById("run-adv-details");
      if (!advRoot) return;
      var boxes = Array.from(advRoot.querySelectorAll(".run-field-box"));
      var vis = 0;
      boxes.forEach(function (box) {
        var txt = (box.textContent || "").toLowerCase();
        var ok = !q || txt.indexOf(q) !== -1;
        box.classList.toggle("hidden", !ok);
        if (ok) vis++;
      });
      Array.from(advRoot.querySelectorAll(".adv-customizer-group")).forEach(function (grp) {
        var anyVis = grp.querySelector(".run-field-box:not(.hidden)") !== null;
        grp.classList.toggle("hidden", !anyVis);
      });
      if (elAdvCount) elAdvCount.textContent = vis + " / " + boxes.length + " flags";
    });
  }

  getOptInputs().forEach(function (el) {
    el.addEventListener("input", refreshCliPreview);
    el.addEventListener("change", refreshCliPreview);
  });

  var btnLoadPreset = document.getElementById("btn-load-preset");
  if (btnLoadPreset && elPresetSel) {
    btnLoadPreset.addEventListener("click", function () {
      var p = presetById[elPresetSel.value];
      if (!p) return;
      applyParamsToForm(p.params, "Clone of " + p.id);
      setFeedback("Loaded preset: " + p.id, "ok");
    });
  }
  var btnClear = document.getElementById("btn-clear-form");
  if (btnClear) {
    btnClear.addEventListener("click", function () {
      applyParamsToForm(
        { preset: "DEFAULT", phys_time: 30.0, pf_warmup_sec: 30.0 },
        "DEFAULT 30s AO3k+SCExAO (Cal-FFT-GN R_null)"
      );
      setFeedback("Reset to DEFAULT 30 s publication preset.", "muted");
    });
  }
  var btnCopyCli = document.getElementById("btn-copy-cli");
  if (btnCopyCli && elCliPreview) {
    btnCopyCli.addEventListener("click", function () {
      if (navigator.clipboard) {
        navigator.clipboard.writeText(elCliPreview.textContent || "").then(function () {
          btnCopyCli.textContent = "Copied!";
          setTimeout(function () { btnCopyCli.textContent = "Copy CLI"; }, 1200);
        });
      }
    });
  }

  var scenarioBtns = Array.from(document.querySelectorAll("[data-scenario]"));
  scenarioBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var k = btn.getAttribute("data-scenario");
      var sc = SCENARIO_PRESETS[k];
      if (!sc) return;
      scenarioBtns.forEach(function (b) { b.classList.toggle("active", b === btn); });
      applyParamsToForm(sc.params, sc.label);
      setFeedback("Loaded scenario: " + sc.label, "ok");
    });
  });

  // Initial load from URL query (?clone=<slug>&params=<json>&label=<text>) or DEFAULT
  (function initFormFromUrl() {
    var sp = new URLSearchParams(window.location.search || "");
    var cloneSlug = sp.get("clone") || "";
    var rawParams = sp.get("params") || "";
    var urlLabel = sp.get("label") || "";
    var parsedOverrides = null;
    if (rawParams) {
      try { parsedOverrides = JSON.parse(rawParams); } catch (_e) {}
    }
    if (parsedOverrides && typeof parsedOverrides === "object") {
      applyParamsToForm(
        parsedOverrides,
        urlLabel || (cloneSlug ? "Custom " + cloneSlug : "Custom AO3k+SCExAO Run")
      );
      if (elPresetSel && presetById[cloneSlug]) elPresetSel.value = cloneSlug;
    } else if (cloneSlug && presetById[cloneSlug]) {
      if (elPresetSel) elPresetSel.value = cloneSlug;
      applyParamsToForm(presetById[cloneSlug].params, urlLabel || ("Clone of " + cloneSlug));
    } else {
      applyParamsToForm(
        { preset: "DEFAULT", phys_time: 30.0, pf_warmup_sec: 30.0 },
        "DEFAULT 30s AO3k+SCExAO (Cal-FFT-GN R_null)"
      );
    }
  })();

  // Worker status rendering
  function renderWorkerStatus(ws) {
    state.workerStatus = ws;
    if (!elWorkerBadge || !elWorkerState || !elWorkerNote) return;
    var st = "offline";
    var note = "Worker heartbeat not detected yet";
    var qDepth = "\u2014";
    if (ws && typeof ws === "object") {
      var age = ws.updated_epoch ? (Date.now() / 1000 - Number(ws.updated_epoch)) : 9999;
      if (ws.online && age < 90) {
        st = String(ws.state || "idle");
        note = String(ws.note || ("Online on " + (ws.host || "scexaoda")));
        qDepth = String(ws.queue_depth != null ? ws.queue_depth : 0);
      } else {
        st = "offline";
        note = "Worker offline (last seen " + (ws.updated_utc || "never") + ")";
      }
    }
    var badgeClass = "state-offline";
    if (st === "idle") badgeClass = "state-idle";
    else if (st === "running" || st === "publishing") badgeClass = "state-running";
    else if (st === "yielding" || st === "paused" || st === "host_busy") badgeClass = "state-live_bench";
    elWorkerBadge.className = "live-state-badge " + badgeClass;
    elWorkerState.textContent = st.replace(/_/g, " ").toUpperCase();
    elWorkerNote.textContent = note;
    if (elQueueDepth) elQueueDepth.textContent = "Queue: " + qDepth;
  }

  function renderAuthAndGate() {
    if (!state.fbReady) {
      if (elGateCard) elGateCard.className = "explorer-panel run-gate-card gate-warn";
      if (elGateContent) {
        elGateContent.innerHTML =
          "<strong>Firebase Web Authentication Not Yet Configured</strong>" +
          "<p style='margin:0.4rem 0 0;'>Run <code>./scripts/sim-queue-admin.py init-firebase-app</code> " +
          "on <code>scexaoda</code>, enable Google &amp; GitHub providers in Firebase Console &rarr; " +
          "Authentication, and rebuild the site. You can still configure and copy CLI commands below.</p>";
      }
      if (elSignedOutBtns) elSignedOutBtns.classList.add("hidden");
      if (elSignedInBar) elSignedInBar.classList.add("hidden");
      if (elQueueSec) elQueueSec.classList.add("hidden");
      refreshCliPreview();
      return;
    }

    if (!state.user) {
      if (elSignedOutBtns) elSignedOutBtns.classList.remove("hidden");
      if (elSignedInBar) elSignedInBar.classList.add("hidden");
      if (elQueueSec) elQueueSec.classList.add("hidden");
      if (elGateCard) {
        elGateCard.classList.remove("hidden");
        elGateCard.className = "explorer-panel run-gate-card";
      }
      if (elGateContent) {
        elGateContent.innerHTML =
          "<strong>Collaborator Sign-In Required</strong>" +
          "<p style='margin:0.35rem 0 0;'>Sign in with <strong>Google</strong> or <strong>GitHub</strong> " +
          "(top right) to request access, submit full 30 s simulations to <code>scexaoda</code>, " +
          "and view live queue &amp; 14-day preview reports.</p>";
      }
      refreshCliPreview();
      return;
    }

    // Signed in
    if (elSignedOutBtns) elSignedOutBtns.classList.add("hidden");
    if (elSignedInBar) elSignedInBar.classList.remove("hidden");
    if (elUserIdent) {
      elUserIdent.textContent = state.user.displayName || state.user.email || state.user.uid;
    }

    var prof = state.profile;
    if (prof && prof.approved) {
      var tier = String(prof.tier || "collaborator");
      var today = fmtUtcDay();
      var used = prof.quota_day === today ? Number(prof.runs_today || 0) : 0;
      var dQuota = Number(prof.daily_quota || 5);
      var act = Number(prof.active_job_count || 0);
      var maxQ = Number(prof.max_queued || 1);
      if (elUserTier) elUserTier.textContent = tier.toUpperCase();
      if (elUserQuota) {
        elUserQuota.textContent = tier === "admin"
          ? "Quota: Unlimited · Active: " + act
          : "Today: " + used + "/" + dQuota + " · Active: " + act + "/" + maxQ;
      }
      if (elGateCard) elGateCard.classList.add("hidden");
      if (elQueueSec) elQueueSec.classList.remove("hidden");
      refreshCliPreview();
      return;
    }

    // Signed in, not approved yet
    if (elUserTier) elUserTier.textContent = "AWAITING APPROVAL";
    if (elUserQuota) elUserQuota.textContent = "Access Pending";
    if (elQueueSec) elQueueSec.classList.add("hidden");
    if (elGateCard) {
      elGateCard.classList.remove("hidden");
      elGateCard.className = "explorer-panel run-gate-card gate-warn";
    }
    if (state.accessReq) {
      if (elGateContent) {
        elGateContent.innerHTML =
          "<strong>Collaborator Access Request Pending</strong>" +
          "<p style='margin:0.4rem 0 0;'>Signed in as <code>" + esc(state.user.email || state.user.uid) +
          "</code> (UID: <code>" + esc(state.user.uid) + "</code>). Your request was received at " +
          "<code>" + esc(state.accessReq.requested_utc || "") + "</code>. Once approved by an admin " +
          "(<code>./scripts/sim-queue-admin.py approve " + esc(state.user.email || state.user.uid) +
          "</code>), this page unlocks automatically.</p>";
      }
    } else if (elGateContent) {
      elGateContent.innerHTML =
        "<strong>Request Collaborator Access</strong>" +
        "<p style='margin:0.35rem 0 0;'>Signed in as <code>" + esc(state.user.email || state.user.uid) +
        "</code>. Submit a one-time access request so Olivier can enable your account on <code>scexaoda</code>:</p>" +
        '<div class="run-access-form">' +
        '  <div class="field-box"><label for="req-name">Full Name</label>' +
        '    <input id="req-name" type="text" maxlength="120" value="' + esc(state.user.displayName || "") + '"></div>' +
        '  <div class="field-box"><label for="req-affil">Group / Institution</label>' +
        '    <input id="req-affil" type="text" maxlength="160" placeholder="e.g. Subaru / SCExAO / UA"></div>' +
        '  <div class="field-box"><label for="req-note">Brief Note (optional)</label>' +
        '    <input id="req-note" type="text" maxlength="400" placeholder="Planned simulations"></div>' +
        "</div>" +
        '<div class="toolbar" style="margin-top:0.75rem;margin-bottom:0;">' +
        '  <button type="button" class="run-btn-submit" id="btn-request-access">Request Access</button>' +
        '  <span id="req-access-msg" class="muted"></span>' +
        "</div>";
      var btnReq = document.getElementById("btn-request-access");
      if (btnReq) {
        btnReq.addEventListener("click", submitAccessRequest);
      }
    }
    refreshCliPreview();
  }

  function submitAccessRequest() {
    if (!state.db || !state.user) return;
    var nameEl = document.getElementById("req-name");
    var affEl = document.getElementById("req-affil");
    var noteEl = document.getElementById("req-note");
    var msgEl = document.getElementById("req-access-msg");
    var name = ((nameEl && nameEl.value) || state.user.displayName || state.user.email || "Collaborator").trim();
    var payload = {
      uid: state.user.uid,
      email: String(state.user.email || ""),
      name: name.slice(0, 120),
      affiliation: String((affEl && affEl.value) || "").trim().slice(0, 160),
      note: String((noteEl && noteEl.value) || "").trim().slice(0, 400),
      requested_utc: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
    };
    state.db.ref("access_requests/" + state.user.uid).set(payload).then(function () {
      if (msgEl) msgEl.textContent = "Request submitted!";
    }).catch(function (err) {
      if (msgEl) msgEl.textContent = "Failed: " + (err && err.message ? err.message : String(err));
    });
  }

  function renderJobs() {
    if (!elActiveList || !elHistoryTbody) return;
    var all = Object.keys(state.jobs || {}).map(function (k) {
      var j = Object.assign({}, state.jobs[k]);
      if (!j.job_id) j.job_id = k;
      return j;
    });

    var active = all.filter(function (j) {
      return j.status === "running" || j.status === "publishing" || j.status === "queued";
    }).sort(function (a, b) {
      var rank = { running: 0, publishing: 0, queued: 1 };
      if ((rank[a.status] || 2) !== (rank[b.status] || 2)) {
        return (rank[a.status] || 2) - (rank[b.status] || 2);
      }
      var pa = a.priority != null ? Number(a.priority) : 10;
      var pb = b.priority != null ? Number(b.priority) : 10;
      if (pa !== pb) return pa - pb;
      return Number(a.created_epoch || 0) - Number(b.created_epoch || 0);
    });

    if (active.length === 0) {
      elActiveList.innerHTML = '<div class="live-empty-note">No active or queued simulations.</div>';
    } else {
      var qPos = 0;
      elActiveList.innerHTML = active.map(function (j) {
        var isOwner = state.user && j.uid === state.user.uid;
        var isAdmin = state.profile && state.profile.tier === "admin";
        var posLabel = j.status === "queued" ? ("Queue #" + (++qPos)) : "Active";
        var liveLink = (j.status === "running" || j.status === "publishing")
          ? ' <a class="btn-sm" href="../live/index.html">Watch Live &rarr;</a>'
          : "";
        var cancelBtn = (isOwner || isAdmin)
          ? ' <button type="button" class="btn-sm" data-cancel-job="' + esc(j.job_id) + '">Cancel</button>'
          : "";
        return (
          '<div class="run-active-card st-' + esc(j.status) + '">' +
          "<div>" +
          '  <span class="run-status-pill st-' + esc(j.status) + '">' + esc(j.status) + "</span> " +
          '  <span class="param-pill">' + esc(posLabel) + "</span> " +
          "  <strong>" + esc(j.label || j.job_id) + "</strong> " +
          '  <code class="muted">' + esc(j.job_id) + "</code>" +
          '  <div class="muted" style="font-size:0.83rem;margin-top:0.25rem;">' +
          "    Submitted by " + esc(j.user_name || j.user_email || j.uid) +
          " &middot; Est. " + esc(fmtDur(j.estimated_sec)) +
          " &middot; <code>" + esc((j.argv || []).join(" ").slice(0, 120)) + "</code>" +
          "  </div>" +
          "</div>" +
          '<div class="run-auth-btns">' + liveLink + cancelBtn + "</div>" +
          "</div>"
        );
      }).join("");
      Array.from(elActiveList.querySelectorAll("[data-cancel-job]")).forEach(function (btn) {
        btn.addEventListener("click", function () {
          requestCancelJob(btn.getAttribute("data-cancel-job"));
        });
      });
    }

    var history = all.filter(function (j) {
      if (state.jobsFilter === "mine" && state.user && j.uid !== state.user.uid) return false;
      return j.status !== "queued" && j.status !== "running" && j.status !== "publishing";
    }).sort(function (a, b) {
      return Number(b.created_epoch || 0) - Number(a.created_epoch || 0);
    }).slice(0, 50);

    if (history.length === 0) {
      elHistoryTbody.innerHTML = '<tr><td colspan="9" class="muted">No completed runs yet.</td></tr>';
      return;
    }

    var nowS = Date.now() / 1000;
    elHistoryTbody.innerHTML = history.map(function (j) {
      var m = j.metrics || {};
      var expCell = '<span class="muted">&mdash;</span>';
      if (j.report_url) {
        var expired = j.expires_epoch && Number(j.expires_epoch) < nowS;
        var expDate = j.expires_at ? String(j.expires_at).slice(0, 10) : "14d";
        if (expired) {
          expCell = '<span class="muted">Expired (' + esc(expDate) + ")</span>";
        } else {
          expCell =
            '<a class="btn-sm btn-run-cta" href="' + esc(j.report_url) +
            '" target="_blank" rel="noopener">Open 14d Report &nearr;</a>' +
            '<div class="muted" style="font-size:0.75rem;margin-top:0.2rem;">' +
            (j.cache_hit ? "Cached &middot; " : "") + "Expires " + esc(expDate) + "</div>";
        }
      } else if (j.error) {
        var tail = j.log_tail
          ? '<details class="run-log-details"><summary>Log tail</summary><pre>' +
            esc(j.log_tail) + "</pre></details>"
          : "";
        expCell = '<span style="color:#dc2626;font-size:0.82rem;">' + esc(j.error) + "</span>" + tail;
      }
      var cloneBtn = j.params
        ? '<button type="button" class="btn-sm" data-clone-job="' + esc(j.job_id) + '">Clone Params</button>'
        : '<span class="muted">&mdash;</span>';
      return (
        "<tr>" +
        "<td><strong>" + esc(j.label || j.job_id) + "</strong>" +
        '<div class="muted" style="font-size:0.76rem;"><code>' + esc(j.job_id) + "</code>" +
        (j.created_utc ? " &middot; " + esc(String(j.created_utc).replace("T", " ").replace("Z", " UTC")) : "") +
        "</div></td>" +
        "<td>" + esc(j.user_name || j.user_email || j.uid) + "</td>" +
        '<td><span class="run-status-pill st-' + esc(j.status) + '">' + esc(j.status) + "</span></td>" +
        '<td style="text-align:right;">' + esc(fmtPct(m.nir_strehl)) + "</td>" +
        '<td style="text-align:right;">' + esc(fmtPct(m.vis_strehl)) + "</td>" +
        '<td style="text-align:right;">' + (m.final_wfe_nm != null ? esc(m.final_wfe_nm) + " nm" : "\u2014") + "</td>" +
        '<td style="text-align:right;">' + esc(j.cache_hit ? "0s (cache)" : fmtDur(j.wall_sec)) + "</td>" +
        "<td>" + expCell + "</td>" +
        "<td>" + cloneBtn + "</td>" +
        "</tr>"
      );
    }).join("");

    Array.from(elHistoryTbody.querySelectorAll("[data-clone-job]")).forEach(function (btn) {
      btn.addEventListener("click", function () {
        var j = state.jobs[btn.getAttribute("data-clone-job")];
        if (!j || !j.params) return;
        applyParamsToForm(j.params, "Re-run: " + (j.label || j.job_id));
        window.scrollTo({ top: 0, behavior: "smooth" });
        setFeedback("Loaded parameters from " + j.job_id + " into configurator.", "ok");
      });
    });
  }

  function requestCancelJob(jobId) {
    if (!state.db || !state.user || !jobId) return;
    state.db.ref("cancel_requests/" + state.user.uid + "/" + jobId).set({
      requested_utc: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
    }).then(function () {
      setFeedback("Cancellation requested for " + jobId + ".", "ok");
    }).catch(function (err) {
      setFeedback("Cancel failed: " + (err && err.message ? err.message : String(err)), "err");
    });
  }

  Array.from(root.querySelectorAll("[data-jobs-filter]")).forEach(function (btn) {
    btn.addEventListener("click", function () {
      state.jobsFilter = btn.getAttribute("data-jobs-filter") || "all";
      root.querySelectorAll("[data-jobs-filter]").forEach(function (b) {
        b.classList.toggle("active", b === btn);
      });
      renderJobs();
    });
  });

  if (btnSubmit) {
    btnSubmit.addEventListener("click", function () {
      if (!state.db || !state.user || !state.profile || !state.profile.approved) return;
      var res = collectParams();
      if (res.errors.length > 0) {
        setFeedback(res.errors[0], "err");
        return;
      }
      var label = ((elLabel && elLabel.value) || "").trim();
      if (!label) {
        setFeedback("Please enter a short Run Label before submitting.", "err");
        return;
      }
      var reqId = "r" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
      var payload = {
        label: label.slice(0, 80),
        notes: ((elNotes && elNotes.value) || "").trim().slice(0, 280),
        force_fresh: Boolean(elForceFresh && elForceFresh.checked),
        params: res.params,
        submitted_utc: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
      };
      btnSubmit.disabled = true;
      setFeedback("Submitting job to scexaoda queue...", "muted");
      state.db.ref("job_requests/" + state.user.uid + "/" + reqId).set(payload).then(function () {
        setFeedback("Submitted! Worker will validate and enqueue within ~4 s.", "ok");
      }).catch(function (err) {
        var msg = (err && err.message) ? err.message : String(err);
        setFeedback("Submission rejected by Firebase rules: " + msg, "err");
        refreshCliPreview();
      });
    });
  }

  function detachUserListeners() {
    state.unsubs.forEach(function (fn) { try { fn(); } catch (_e) {} });
    state.unsubs = [];
    state.profile = null;
    state.accessReq = null;
    state.jobs = {};
  }

  function attachUserListeners(user) {
    detachUserListeners();
    var uid = user.uid;
    var refUser = state.db.ref("users/" + uid);
    var refReq = state.db.ref("access_requests/" + uid);
    var jobsAttached = false;
    var refJobs = state.db.ref("jobs");

    var onJobs = function (snap) {
      state.jobs = snap.val() || {};
      renderJobs();
    };
    var onUser = function (snap) {
      state.profile = snap.val() || null;
      if (state.profile && state.profile.approved && !jobsAttached) {
        jobsAttached = true;
        refJobs.on("value", onJobs);
        state.unsubs.push(function () { refJobs.off("value", onJobs); });
      }
      renderAuthAndGate();
    };
    var onReq = function (snap) {
      state.accessReq = snap.val() || null;
      renderAuthAndGate();
    };
    refUser.on("value", onUser);
    refReq.on("value", onReq);
    state.unsubs.push(function () { refUser.off("value", onUser); });
    state.unsubs.push(function () { refReq.off("value", onReq); });
  }

  function doSignIn(providerName) {
    if (!state.auth || !window.firebase) return;
    var prov = providerName === "github"
      ? new window.firebase.auth.GithubAuthProvider()
      : new window.firebase.auth.GoogleAuthProvider();
    state.auth.signInWithPopup(prov).catch(function (err) {
      var code = (err && err.code) || "";
      if (code === "auth/operation-not-allowed") {
        setFeedback(
          providerName.toUpperCase() + " sign-in is not yet enabled in Firebase Console -> " +
          "Authentication -> Sign-in method.",
          "err"
        );
      } else if (code !== "auth/popup-closed-by-user") {
        setFeedback("Sign-in failed: " + ((err && err.message) || code), "err");
      }
    });
  }

  // Initialize Firebase SDK if configured
  (function initFirebase() {
    if (!fbCfg || !fbCfg.apiKey || !fbCfg.databaseURL || typeof window.firebase === "undefined") {
      state.fbReady = false;
      renderAuthAndGate();
      // Still try public REST read for worker_status if endpoint available
      var liveEp = document.documentElement.getAttribute("data-live-endpoint") || "";
      if (liveEp) {
        var wsUrl = liveEp.replace(/\/live_status\.json$/, "/worker_status.json");
        fetch(wsUrl).then(function (r) { return r.json(); }).then(renderWorkerStatus).catch(function () {});
      }
      return;
    }
    try {
      if (!window.firebase.apps || !window.firebase.apps.length) {
        window.firebase.initializeApp(fbCfg);
      }
      state.auth = window.firebase.auth();
      state.db = window.firebase.database();
      state.fbReady = true;

      state.db.ref("worker_status").on("value", function (snap) {
        renderWorkerStatus(snap.val());
      });

      state.auth.onAuthStateChanged(function (user) {
        state.user = user || null;
        if (user) {
          attachUserListeners(user);
        } else {
          detachUserListeners();
          renderAuthAndGate();
        }
      });

      var bGoogle = document.getElementById("btn-signin-google");
      var bGithub = document.getElementById("btn-signin-github");
      var bOut = document.getElementById("btn-signout");
      if (bGoogle) bGoogle.addEventListener("click", function () { doSignIn("google"); });
      if (bGithub) bGithub.addEventListener("click", function () { doSignIn("github"); });
      if (bOut) bOut.addEventListener("click", function () { state.auth.signOut(); });
    } catch (err) {
      state.fbReady = false;
      setFeedback("Firebase initialization error: " + String(err), "err");
      renderAuthAndGate();
    }
  })();
})();
