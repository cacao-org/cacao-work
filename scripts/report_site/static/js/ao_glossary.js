/* SPDX-FileCopyrightText: 2026 Olivier Guyon et al
   SPDX-License-Identifier: LGPL-3.0-or-later */

/* Auto-enhanced AO Glossary Popovers for core SCExAO / CACAO technical terms.
   Enhances first occurrence of each acronym in narrative prose (<p>, <li>)
   without altering links, headings, code blocks, SVG, or interactive controls. */

(function() {
  "use strict";

  var pageKind = document.body ? (document.body.getAttribute("data-page-kind") || "") : "";
  if (pageKind === "home" || pageKind === "lab" || pageKind === "live" || pageKind === "run") {
    return;
  }

  var TERMS = [
    {
      key: "Cal-FFT-GN",
      re: /\bCal-FFT-GN\b/,
      title: "Cal-FFT-GN · cacao-fpsexec-pywfsfft",
      desc: "Nonlinear 2D-FFT Gauss-Newton Pyramid WFS reconstructor inverting the calibrated diffractive forward model in real time (DEFAULT across all 4 presets).",
      path: "cal-fft-gn/index.html",
      cta: "Open Cal-FFT-GN Guide"
    },
    {
      key: "R_null",
      re: /\bR_null\b/,
      title: "R_null Null-Space Regularization",
      desc: "Projected conditioning (reg_mode=1, lam_null=0.55) damping unseen pupil/spider null modes while preserving unity optical gain across sensed spatial frequencies.",
      path: "cal-fft-gn/index.html#rnull-regularization",
      cta: "Read R_null Section"
    },
    {
      key: "Block-EOF",
      re: /\bBlock-EOF\b/,
      title: "Block-EOF · mkEOFPF / applyEOFPF",
      desc: "Spatiotemporal cross-mode Empirical Orthogonal Function predictor trained online on 256-frame PSOL buffers with Ledoit-Wolf shrinkage and passivity guards.",
      path: "predictive-control/index.html#block-eof",
      cta: "Open Predictive Control Guide"
    },
    {
      key: "CMODES",
      re: /\bCMODES\b/,
      title: "mlt-cmodes · Decoupled Inner Mode Control",
      desc: "Online rotation and narrowband vibration/wind-mode filtering targeting 45 nm telescope bench vibrations without disturbing broadband loop stability.",
      path: "algorithms/cmodes/index.html",
      cta: "Open in Algorithms Catalog"
    },
    {
      key: "ModalOpt",
      re: /\bModalOpt\b|\bmodalopt\b/,
      title: "modalopt · Coordinated Online Modal Optimizer",
      desc: "Online closed-loop modal gain and leak optimizer minimizing temporal residual variance jointly with predictive filters.",
      path: "algorithms/mopt/index.html",
      cta: "Open in Algorithms Catalog"
    },
    {
      key: "PSOL",
      re: /\bPSOL\b/,
      title: "PSOL · Pseudo Open-Loop Observer",
      desc: "Reconstructs open-loop atmospheric wavefront modes by combining calibrated WFS residuals with delayed effective DM commands (requisite for AR & Block-EOF).",
      path: "algorithms/psol/index.html",
      cta: "Open PSOL Spec"
    },
    {
      key: "selfRM",
      re: /\bselfRM\b/,
      title: "selfRM · Modal Self-Response Matrix",
      desc: "Closed-loop telemetry diagnostic measuring on-sky optical gain ratios and off-diagonal modal crosstalk against calibration.",
      path: "algorithms/srm/index.html",
      cta: "Open selfRM Spec"
    },
    {
      key: "LLOWFS",
      re: /\bLLOWFS\b/,
      title: "LLOWFS · Lyot Low-Order Wavefront Sensor",
      desc: "Stage-3 500 Hz sensor using starlight rejected by the reflective Lyot stop to track focal-plane tip/tilt/focus drift and offload ZPO offsets.",
      path: "topics/coronagraphy-lowfs/index.html",
      cta: "Open Coronagraphy Hub"
    },
    {
      key: "ZPO",
      re: /\bZPO\b/,
      title: "ZPO · Zero-Point Offset",
      desc: "Slow reference offset applied to Stage-2 WFS targets (zpo-2 / zpo_m-2) to hold the star precisely centered on the coronagraphic focal-plane mask.",
      path: "topics/coronagraphy-lowfs/index.html",
      cta: "Open Coronagraphy Hub"
    },
    {
      key: "LWE",
      re: /\bLWE\b/,
      title: "LWE · Low-Wind Effect (Subaru V-Spider Petaling)",
      desc: "Differential piston across the 4 Subaru pupil quadrants caused by radiative cooling on the thick V-shaped spiders during low wind speeds.",
      path: "turbulence/index.html",
      cta: "Open Turbulence Model"
    },
    {
      key: "dmpreshaper",
      re: /\bdmpreshaper\b/,
      title: "dmpreshaper · DM Mechanical Anti-Vibration Pre-Shaper",
      desc: "Multirate feedforward command shaper canceling ALPAO 64x64 magnetic DM facesheet structural resonances at 500 Hz–2 kHz loop rates.",
      path: "topics/hardware-dynamics/index.html",
      cta: "Open Hardware & DM Hub"
    }
  ];

  var main = document.querySelector("main.container");
  if (!main) return;

  var relRoot = (document.documentElement.getAttribute("data-rel-root") || ".").replace(/\/$/, "");
  var seen = {};
  var matchedCount = 0;

  var SKIP_TAGS = {
    A: 1, BUTTON: 1, CODE: 1, PRE: 1, SCRIPT: 1, STYLE: 1, SVG: 1,
    H1: 1, H2: 1, H3: 1, H4: 1, INPUT: 1, SELECT: 1, TEXTAREA: 1,
    FIGCAPTION: 1, KBD: 1, SUMMARY: 1
  };

  function isSkippedNode(node) {
    var el = node.parentElement;
    while (el && el !== main) {
      if (SKIP_TAGS[el.tagName]) return true;
      if (
        el.classList.contains("hero-banner") ||
        el.classList.contains("guide-playground-card") ||
        el.classList.contains("optical-bench-card") ||
        el.classList.contains("ao-glossary-term") ||
        el.classList.contains("toc-bar")
      ) {
        return true;
      }
      el = el.parentElement;
    }
    return false;
  }

  var walker = document.createTreeWalker(main, NodeFilter.SHOW_TEXT, null);
  var textNodes = [];
  var cur;
  while ((cur = walker.nextNode())) {
    if (cur.nodeValue && cur.nodeValue.trim().length > 2 && !isSkippedNode(cur)) {
      textNodes.push(cur);
    }
  }

  textNodes.forEach(function(tn) {
    if (matchedCount >= TERMS.length) return;
    var val = tn.nodeValue;
    for (var i = 0; i < TERMS.length; i++) {
      var t = TERMS[i];
      if (seen[t.key]) continue;
      var m = t.re.exec(val);
      if (!m) continue;
      seen[t.key] = true;
      matchedCount++;
      var before = val.slice(0, m.index);
      var hit = m[0];
      var after = val.slice(m.index + hit.length);
      var frag = document.createDocumentFragment();
      if (before) frag.appendChild(document.createTextNode(before));
      var span = document.createElement("span");
      span.className = "ao-glossary-term";
      span.setAttribute("tabindex", "0");
      span.setAttribute("data-glossary-idx", String(i));
      span.textContent = hit;
      frag.appendChild(span);
      if (after) frag.appendChild(document.createTextNode(after));
      if (tn.parentNode) tn.parentNode.replaceChild(frag, tn);
      break;
    }
  });

  if (!matchedCount) return;

  var pop = document.createElement("div");
  pop.className = "ao-glossary-pop";
  pop.setAttribute("role", "tooltip");
  document.body.appendChild(pop);

  var hideTimer = null;
  function showPop(anchorEl, idx) {
    var t = TERMS[idx];
    if (!t) return;
    if (hideTimer) { clearTimeout(hideTimer); hideTimer = null; }
    var href = relRoot + "/" + t.path;
    pop.innerHTML =
      '<div class="ao-glossary-pop-title">' + t.title + "</div>" +
      "<div>" + t.desc + "</div>" +
      '<a class="ao-glossary-pop-link" href="' + href + '">' + t.cta + " &rarr;</a>";
    pop.classList.add("open");
    var r = anchorEl.getBoundingClientRect();
    var pw = pop.offsetWidth || 300;
    var ph = pop.offsetHeight || 110;
    var left = Math.max(12, Math.min(window.innerWidth - pw - 12, r.left + r.width / 2 - pw / 2));
    var top = r.top - ph - 10;
    if (top < 12) top = r.bottom + 10;
    pop.style.left = left.toFixed(0) + "px";
    pop.style.top = top.toFixed(0) + "px";
  }

  function scheduleHide() {
    if (hideTimer) clearTimeout(hideTimer);
    hideTimer = setTimeout(function() { pop.classList.remove("open"); }, 180);
  }

  pop.addEventListener("mouseenter", function() {
    if (hideTimer) { clearTimeout(hideTimer); hideTimer = null; }
  });
  pop.addEventListener("mouseleave", scheduleHide);

  main.querySelectorAll(".ao-glossary-term").forEach(function(el) {
    var idx = parseInt(el.getAttribute("data-glossary-idx") || "-1", 10);
    el.addEventListener("mouseenter", function() { showPop(el, idx); });
    el.addEventListener("focus", function() { showPop(el, idx); });
    el.addEventListener("mouseleave", scheduleHide);
    el.addEventListener("blur", scheduleHide);
  });
})();
