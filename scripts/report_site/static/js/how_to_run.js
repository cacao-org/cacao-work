/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

(function() {
  var defEl = document.getElementById("howtorun-defaults");
  if (defEl) {
    var defs = {};
    try { defs = JSON.parse(defEl.textContent || "{}"); } catch (e) {}
    var advSpecs = [];
    var advEl = document.getElementById("howtorun-adv-specs");
    if (advEl) {
      try { advSpecs = JSON.parse(advEl.textContent || "[]"); } catch (e) {}
    }
    var fields = ["seeing", "star_mag", "disturb_speed", "phys_time", "bench_mode", "oversample",
      "wfs_recon", "cm_basis", "gain1", "gain2", "gain3", "llowfs", "pf_mode", "pf_order",
      "pf_blocksize", "pf_reg", "modalopt", "cmodes", "calib_2wfs1dm", "telemetry"];
    var c1Init = document.getElementById("cmd-turnkey");
    var initialTurnkeyCmd = c1Init ? c1Init.textContent : "";

    function setControlValue(el, rawVal) {
      var sv = rawVal == null ? "" : String(rawVal);
      if (el.tagName === "SELECT" && sv !== "") {
        var found = false;
        for (var i = 0; i < el.options.length; i++) {
          if (el.options[i].value === sv) {
            found = true;
            break;
          }
        }
        if (!found) {
          var opt = document.createElement("option");
          opt.value = sv;
          opt.textContent = sv;
          el.appendChild(opt);
        }
      }
      el.value = sv;
    }

    function loadDefs(preserveTurnkey) {
      fields.forEach(function(k) {
        var el = document.getElementById("cust-" + k);
        if (el && defs[k] !== undefined) setControlValue(el, defs[k]);
      });
      advSpecs.forEach(function(sp) {
        var el = document.getElementById("cust-adv-" + sp.key);
        if (!el) return;
        if (sp.type === "bool") {
          el.checked = sp.init === "1" || sp.init === "true" || sp.init === "ON";
        } else {
          setControlValue(el, sp.init || "");
        }
      });
      updateCmds(Boolean(preserveTurnkey));
    }
    function val(k) {
      var el = document.getElementById("cust-" + k);
      return el ? el.value : "";
    }
    function updateCmds(preserveTurnkey) {
      var slug = defs.slug || "ao3k_scexao";
      var advWarmEl = document.getElementById("cust-adv-pf_warmup_sec");
      var advWarmVal = advWarmEl ? (advWarmEl.value || "").trim() : "";
      var defWarmVal = defs.pf_warmup_sec != null ? String(defs.pf_warmup_sec).trim() : "";
      var effWarmVal = advWarmVal !== "" ? advWarmVal : defWarmVal;

      var cmd = "./scripts/run-ao3k-scexao.sh --seeing " + val("seeing");
      if (val("star_mag").trim() !== "") cmd += " --star-mag " + val("star_mag").trim();
      var dspd = val("disturb_speed").trim();
      if (dspd !== "" && Number(dspd) !== 1) cmd += " --disturb-speed " + dspd;
      cmd += " --phys-time " + val("phys_time") +
        " --oversample " + val("oversample") +
        " --bench-mode " + val("bench_mode");
      if (val("wfs_recon") === "fft") cmd += " --wfs-recon fft";
      if (val("cm_basis") && val("cm_basis") !== "auto") cmd += " --cm-basis " + val("cm_basis");
      cmd += " --gain1 " + val("gain1") + " --gain2 " + val("gain2");
      if (val("llowfs") === "open") cmd += " --no-lowfs";
      else cmd += " --gain3 " + val("gain3");
      var pf = val("pf_mode");
      if (pf === "ar") {
        cmd += " --predictive --pf-mode ar --pf-order " + val("pf_order") +
          " --pf-reg " + val("pf_reg");
      } else if (pf === "eof") {
        cmd += " --predictive --pf-mode eof --pf-blocksize " + val("pf_blocksize") +
          " --pf-order " + val("pf_order") + " --pf-reg " + val("pf_reg");
        if (advWarmVal === "" && defWarmVal !== "" && Number(defWarmVal) > 0) {
          cmd += " --pf-warmup-sec " + defWarmVal;
        }
      }
      if (val("modalopt") === "on") cmd += " --modalopt";
      if (val("cmodes") === "on") cmd += " --cmodes";
      if (val("calib_2wfs1dm") === "on") cmd += " --calib-2wfs1dm";
      if (val("telemetry") !== "none") cmd += " --save-telemetry " + val("telemetry");
      advSpecs.forEach(function(sp) {
        var el = document.getElementById("cust-adv-" + sp.key);
        if (!el) return;
        if (sp.type === "bool") {
          if (el.checked) cmd += " " + sp.flag;
        } else {
          var v = (el.value || "").trim();
          if (v !== "") cmd += " " + sp.flag + " " + v;
        }
      });
      cmd += " --save-rm _work/ao3k_scexao_rm --outdir _work/" + slug;

      var c1 = document.getElementById("cmd-turnkey");
      if (c1) {
        if (preserveTurnkey && initialTurnkeyCmd) {
          c1.textContent = initialTurnkeyCmd;
        } else {
          c1.textContent = "source env.sh\n" + cmd;
        }
      }

      var runLink = document.getElementById("cust-open-runner");
      if (runLink) {
        var rParams = {
          seeing: Number(val("seeing")),
          phys_time: Number(val("phys_time")),
          oversample: parseInt(val("oversample"), 10),
          bench_mode: val("bench_mode"),
          gain1: Number(val("gain1")),
          gain2: Number(val("gain2"))
        };
        if (val("star_mag").trim() !== "") rParams.star_mag = Number(val("star_mag"));
        if (dspd !== "" && Number(dspd) !== 1) rParams.disturb_speed = Number(dspd);
        if (val("wfs_recon") === "fft") rParams.wfs_recon = "fft";
        if (val("cm_basis") && val("cm_basis") !== "auto") rParams.cm_basis = val("cm_basis");
        if (val("llowfs") === "open") rParams.no_lowfs = true;
        else rParams.gain3 = Number(val("gain3"));
        if (pf === "ar" || pf === "eof") {
          rParams.predictive = true;
          rParams.pf_mode = pf;
          rParams.pf_order = parseInt(val("pf_order"), 10);
          rParams.pf_reg = Number(val("pf_reg"));
          if (pf === "eof") {
            rParams.pf_blocksize = parseInt(val("pf_blocksize"), 10);
            if (effWarmVal !== "" && Number(effWarmVal) > 0) {
              rParams.pf_warmup_sec = Number(effWarmVal);
            }
          }
        }
        if (val("modalopt") === "on") rParams.modalopt = true;
        if (val("cmodes") === "on") rParams.cmodes = true;
        if (val("calib_2wfs1dm") === "on") rParams.calib_2wfs1dm = true;
        if (val("telemetry") !== "none") rParams.save_telemetry = val("telemetry");
        advSpecs.forEach(function(sp) {
          var el = document.getElementById("cust-adv-" + sp.key);
          if (!el) return;
          if (sp.type === "bool") {
            if (el.checked) rParams[sp.key] = true;
          } else {
            var v = (el.value || "").trim();
            if (v !== "") rParams[sp.key] = v;
          }
        });
        runLink.href = "../run/index.html?clone=" + encodeURIComponent(slug) +
          "&params=" + encodeURIComponent(JSON.stringify(rParams));
      }

      var c2 = document.getElementById("cmd-cacaosim");
      if (c2) {
        c2.textContent = "source env.sh\n" +
          "cacaosim-bench deploy -c benches/ao3k_scexao/ao3k_scexao.bench \\\n" +
          "  --mode " + val("bench_mode") + " --oversample " + val("oversample") +
          " --atmturb --seeing " + val("seeing");
      }
      var c3 = document.getElementById("cmd-cacaoloop");
      if (c3) {
        var pfLines = "";
        if (pf !== "off") {
          pfLines = "\nCACAO_PF_MODE=" + pf + " CACAO_PF_ORDER=" + val("pf_order") +
            " ./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 1 pf-on 0.90" +
            "\nCACAO_PF_MODE=" + pf + " CACAO_PF_ORDER=" + val("pf_order") +
            " ./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 2 pf-on 0.90";
        }
        var s3Line = val("llowfs") === "open"
          ? "# Stage 3 LLOWFS kept OPEN"
          : "./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 3 close " + val("gain3");
        c3.textContent =
          "./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 1 deploy && " +
          "./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 1 calibrate\n" +
          "./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 2 deploy && " +
          "./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 2 calibrate\n" +
          "./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 3 deploy && " +
          "./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 3 calibrate\n" +
          "./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 1 close " +
          val("gain1") + "\n" +
          "./benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk --stage 2 close " +
          val("gain2") + "\n" +
          s3Line + pfLines;
      }
      var note = document.getElementById("cust-advice");
      if (note) {
        var msgs = [];
        if (pf === "ar" && parseInt(val("pf_order"), 10) > 16) {
          msgs.push(
            "Tip: AR order > 16 benefits from N_train=4096 / N_min=1024 for stable warmup."
          );
        }
        if (pf === "eof") {
          msgs.push(
            "Tip: Block-EOF bootstraps with Diagonal AR(16), activates at 5k/10k minsamples, " +
            "and fills its 12k/24k nbtrain window."
          );
        }
        if (val("bench_mode") === "modular") {
          msgs.push(
            "Modular mode splits csim_htsim into per-element FPS daemons for optical inspection."
          );
        }
        note.textContent = msgs.join(" ") || "Configuration matches balanced real-time execution.";
      }
    }
    fields.forEach(function(k) {
      var el = document.getElementById("cust-" + k);
      if (el) {
        el.addEventListener("change", function() { updateCmds(false); });
        el.addEventListener("input", function() { updateCmds(false); });
      }
    });
    advSpecs.forEach(function(sp) {
      var el = document.getElementById("cust-adv-" + sp.key);
      if (el) {
        el.addEventListener("change", function() { updateCmds(false); });
        el.addEventListener("input", function() { updateCmds(false); });
      }
    });
    var rst = document.getElementById("cust-reset");
    if (rst) rst.addEventListener("click", function() { loadDefs(true); });
    loadDefs(true);
  }

  if (window.cacaoInitCatFilter) {
    window.cacaoInitCatFilter({
      tableId: "compute-units-table",
      prefix: "cu",
      rowSelector: "tr.unit-row",
      searchId: "cu-search",
      noun: "units"
    });
  }
  var cuTbl = document.getElementById("compute-units-table");
  if (cuTbl) {
    cuTbl.querySelectorAll("tbody tr.unit-row").forEach(function(tr) {
      tr.style.cursor = "pointer";
      tr.addEventListener("click", function() {
        var det = tr.nextElementSibling;
        if (det && det.classList.contains("detail-row")) {
          det.classList.toggle("hidden");
        }
      });
    });
  }

  var cbs = Array.from(document.querySelectorAll("input.deploy-step-cb"));
  var progTxt = document.getElementById("deploy-progress-text");
  var progBar = document.getElementById("deploy-progress-fill");
  function updateProg() {
    if (!cbs.length) return;
    var done = 0;
    cbs.forEach(function(cb) {
      var item = cb.closest(".checklist-item");
      if (item) item.classList.toggle("done", cb.checked);
      if (cb.checked) done++;
    });
    if (progTxt) progTxt.textContent = done + " / " + cbs.length + " steps completed";
    if (progBar) progBar.style.width = ((done / cbs.length) * 100).toFixed(0) + "%";
  }
  cbs.forEach(function(cb) { cb.addEventListener("change", updateProg); });
  updateProg();
})();
