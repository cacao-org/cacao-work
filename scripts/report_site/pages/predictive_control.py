#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Practical CACAO Predictive Control Guide (/predictive-control/index.html).

Human-readable explanation of AR(P), Cross-Mode Block-EOF (with unified
difference-basis solver, EWMA ZOH prior, spectral-norm passivity guard, DOF
Ledoit-Wolf shrinkage, and empirical regime validity), Cascaded Online
Self-Learning (Global RLS + Clustered libgric), Coordinated modalopt,
Decoupled Inner mlt-cmodes, and mlt-windlayers wfsmode=2 + autolag.
"""

from __future__ import annotations

import html

from ..extractors.options_catalog import (
    make_cli_opt_anchor,
    make_fps_opt_anchor,
    make_runner_opt_anchor,
)
from ..markdown.sim_split import extract_toc_items
from .fragments import kpi_card, render_section_badges
from .interactive_widgets import render_predictive_control_playground
from .shell import render_page_shell


def _collect_ref_anchors(
    options_catalog: dict[str, object] | None,
) -> tuple[set[str], dict[str, dict[str, object]]]:
    valid: set[str] = set()
    by_anc: dict[str, dict[str, object]] = {}
    if not isinstance(options_catalog, dict):
        return valid, by_anc
    for gkey in ("runner_cli", "env_vars", "cacaosim_cli"):
        for item in options_catalog.get(gkey) or []:
            if isinstance(item, dict) and item.get("anchor"):
                anc = str(item["anchor"])
                valid.add(anc)
                by_anc[anc] = item
    for u in options_catalog.get("fps_units") or []:
        if not isinstance(u, dict):
            continue
        for p in u.get("params") or []:
            if isinstance(p, dict) and p.get("anchor"):
                anc = str(p["anchor"])
                valid.add(anc)
                by_anc[anc] = p
    return valid, by_anc


class _GuideLinker:
    """Resolve safe relative links to Options Reference, Algorithms, and staged reports."""

    def __init__(
        self,
        hierarchy: dict[str, object],
        options_catalog: dict[str, object] | None,
    ) -> None:
        self.valid_anc, self.by_anc = _collect_ref_anchors(options_catalog)
        staged_metas = list(hierarchy.get("all_metas") or [])
        self.staged_slugs: set[str] = {
            str(m["slug"])
            for m in staged_metas
            if isinstance(m, dict) and m.get("slug")
        }

    def fps(self, unit: str, kw: str, label: str | None = None) -> str:
        text = html.escape(label or f"{unit}{kw}", quote=False)
        anc = make_fps_opt_anchor("cacao", unit, kw)
        if anc in self.valid_anc:
            return (
                f'<a class="opt-ref-link" href="../reference/index.html#{anc}">'
                f"<code>{text}</code></a>"
            )
        return f"<code>{text}</code>"

    def fps_default(self, unit: str, kw: str, fallback: str) -> str:
        anc = make_fps_opt_anchor("cacao", unit, kw)
        meta = self.by_anc.get(anc)
        if isinstance(meta, dict) and meta.get("default") not in (None, ""):
            return str(meta["default"])
        return fallback

    def flag(self, flag: str) -> str:
        text = html.escape(flag, quote=False)
        anc = make_runner_opt_anchor(flag)
        if anc in self.valid_anc:
            return (
                f'<a class="opt-ref-link" href="../reference/index.html#{anc}">'
                f"<code>{text}</code></a>"
            )
        return f"<code>{text}</code>"

    def env(self, var: str) -> str:
        text = html.escape(var, quote=False)
        anc = make_cli_opt_anchor("cacaoloop-env", var)
        if anc in self.valid_anc:
            return (
                f'<a class="opt-ref-link" href="../reference/index.html#{anc}">'
                f"<code>{text}</code></a>"
            )
        return f"<code>{text}</code>"

    def algo(self, slug: str, code: str, role: str = "loop_operation") -> str:
        return (
            f'<a class="algo-inline-code cat-{html.escape(role, quote=True)}" '
            f'href="../algorithms/{html.escape(slug, quote=True)}/index.html">'
            f"{html.escape(code, quote=False)}</a>"
        )

    def report(self, slug: str, label: str) -> str:
        esc = html.escape(label, quote=False)
        if slug in self.staged_slugs:
            return f'<a href="../{html.escape(slug, quote=True)}/index.html"><strong>{esc}</strong></a>'
        return f"<strong>{esc}</strong>"


def _render_param_rows(
    lk: _GuideLinker,
    unit: str,
    specs: list[tuple[str, str, str, str, str]],
) -> str:
    """Render FPS parameter tuning rows: (kw, fallback_def, access, role_summary, tuning_guide)."""
    rows: list[str] = []
    for kw, fb_def, access, what_it_does, tuning in specs:
        dflt = lk.fps_default(unit, kw, fb_def)
        acc_cls = (
            "opt-badge-live"
            if access == "LIVE"
            else ("opt-badge-out" if access == "OUTPUT" else "opt-badge-init")
        )
        rows.append(
            "<tr>"
            f"<td>{lk.fps(unit, kw, kw)}</td>"
            f"<td><code>{html.escape(dflt, quote=False)}</code></td>"
            f'<td><span class="opt-badge {acc_cls}">{html.escape(access, quote=False)}</span></td>'
            f'<td class="wrap-cell">{what_it_does}</td>'
            f'<td class="wrap-cell">{tuning}</td>'
            "</tr>"
        )
    return "".join(rows)


def _render_hero_and_toc(lk: _GuideLinker) -> str:
    return (
        '<section class="hero-banner">\n'
        '<div class="badge-row">'
        '<span class="domain-badge domain-wavefront-control">Wavefront Control &amp; Prediction</span>'
        '<span class="metric-pill metric-pill-accent">Practical Guide &amp; Tuning Manual</span>'
        '<span class="metric-pill">AR(P) &middot; Block-EOF &middot; Self-Learning &middot; modalopt &middot; mlt-cmodes</span>'
        "</div>\n"
        "<h1>CACAO Predictive Control Guide: AR, Block-EOF, Self-Learning &amp; Coordinated Optimization</h1>\n"
        "<p>A practical guide to the physics, algorithms, real-time architecture, and tuning of "
        "CACAO's full production predictive-control stack&mdash;from fast per-mode diagonal "
        "<strong>AR(P)</strong>, to spatial-temporal cross-mode <strong>Block-EOF(B=32, P=24)</strong> "
        "(with unified difference-basis solving, EWMA ZOH prior, spectral-norm passivity &amp; DOF "
        "Ledoit-Wolf shrinkage, empirical regime validity, and <code>mlt-windlayers</code> physics "
        "priors), <strong>Cascaded Online Self-Learning</strong> (Global RLS + Clustered "
        "<code>libgric</code>), <strong>Coordinated <code>modalopt</code></strong>, and "
        "<strong>Decoupled Inner <code>mlt-cmodes</code></strong> rotation &amp; vibration notch filtering.</p>\n"
        '<div class="kpi-grid">'
        + kpi_card("Production DEFAULT", "Block-EOF(B=32, P=24)", "Parallel PF + modalopt + CMODES + selflearn + windlayers")
        + kpi_card("Full Control Stack", "10 RT & Online Units", "mfilt, AR/EOF, selflearn, modalopt, mlt-cmodes/windlayers/pfvalid")
        + kpi_card("RT Inference", "24–114 µs / frame", "Fits cleanly inside 1–2 kHz loops with 0 timeouts")
        + kpi_card("Safety Guarantee", "1.000x Null Noise", "Held-out shrinkage safety gates, live sensitivity gate & modalwhite")
        + "</div>\n"
        '<div class="hero-actions">'
        '<a class="btn" href="#setup-workflow">Step-by-Step Setup &rarr;</a>'
        '<a class="btn btn-secondary" href="#tuning-presets">Production Presets</a>'
        '<a class="btn btn-secondary" href="#coordinated-stack">modalopt, CMODES &amp; Windlayers</a>'
        '<a class="btn btn-secondary" href="#troubleshooting">Troubleshooting Cookbook</a>'
        '<a class="btn btn-secondary" href="../algorithms/index.html">Interactive Options Map</a>'
        '<a class="btn btn-secondary" href="../reference/index.html">Full FPS &amp; CLI Reference</a>'
        "</div>\n"
        "</section>\n"
        '<nav class="toc-bar" aria-label="Quick section jump">'
        '<span class="toc-label">Jump to:</span>'
        '<a class="toc-chip" href="#psol-prerequisite">1. PSOL &amp; Parallel PF</a>'
        '<a class="toc-chip" href="#controller-ladder">2. Choosing a Tier</a>'
        '<a class="toc-chip" href="#diagonal-ar">3. Diagonal AR(P)</a>'
        '<a class="toc-chip" href="#block-eof">4. Block-EOF &amp; Regime Validity</a>'
        '<a class="toc-chip" href="#self-learning">5. Cascaded Self-Learning</a>'
        '<a class="toc-chip" href="#coordinated-stack">6. modalopt, CMODES &amp; Windlayers</a>'
        '<a class="toc-chip" href="#setup-workflow">7. Setup &amp; Commissioning</a>'
        '<a class="toc-chip" href="#tuning-presets">8. Regime Presets</a>'
        '<a class="toc-chip" href="#troubleshooting">9. Diagnostics &amp; Troubleshooting</a>'
        "</nav>"
    )


def _render_sec1_motivation_and_psol(lk: _GuideLinker) -> str:
    mermaid_graph = (
        '<div class="mermaid-wrap"><pre class="mermaid">\n'
        "flowchart LR\n"
        '    WFS["Cal-FFT-GN PyWFS<br/>modevalWFS + wfsRecGain (1.0)<br/>+ wfsRecVar + wfsSensDiag/Blk<br/>+ outamp (A0 exp chi)"] --> M1["modalfilter (PSOL + fgate + dmclip)<br/>'
        'OL = (WFSfact*mWFSfact/recgain)*WFS - DM_eff"]\n'
        '    WFS -.->|"outamp (wfsmode=2)"| WL["mlt-windlayers<br/>+ autolag -> physics cov"]\n'
        '    WL -->|"wl_layers"| MK\n'
        '    M1 -->|"aolN_modevalOL_buff<br/>(256-fr double buffer)"| MK["Async Solver (mkEOFPF)<br/>'
        'Block-EOF(B=32, P=24) + ZOH/EWMA<br/>+ Regime Validity (K=8, adaptive BW)"]\n'
        '    M1 -->|"WFS & OL buffs + wfsRecVar"| MOPT["modalopt (SNR-Weighted)<br/>(g, alpha, mu) + .inQ rot"]\n'
        '    M1 -->|"CL & OL buffs"| CM["mlt-cmodes (H1hp CL-PCA)<br/>Q rotation + dual-gated AR(P<=128)"]\n'
        '    CM -->|"cmodes_Q (seqlock)"| MOPT\n'
        '    CM -->|"cmodes_Q + params"| BLEND\n'
        '    MOPT -->|"mgain, mmult, mPFmix"| BLEND\n'
        '    MK -->|"eofPFmat"| APP["Real-Time Predictor<br/>applyEOFPF (80-108 us)"]\n'
        '    M1 -->|"aolN_modevalOL (live)"| APP\n'
        '    APP -->|"aolN_modevalPF_eof"| SL["Cascaded Self-Learning<br/>'
        'cacaopc-selflearn (K=16, nl=1)<br/>Global RLS + Regime Atlas + Safety Gates"]\n'
        '    SL -->|"aolN_modevalPF + outPFstat"| BLEND["modalfilter Parallel PF (mode=1)<br/>'
        'u_int(rot) + mix*(zpo - PF) + notch"]\n'
        '    BLEND -->|"aolN_modevalDM"| DM["DM (+ OPD Pre-Shaper)<br/>dm01actual / dm01deficit"]\n'
        '    DM -.->|"realized OPD/deficit"| M1\n'
        '    M1 -.->|"WFS & DM buffers"| WH["modalwhite<br/>tcorr_b0, xmode_b0, Alerts"]\n'
        "</pre></div>"
    )
    return (
        '<h2 id="psol-prerequisite">1. Why Predictive Control? Physical Motivation, '
        f'PSOL Observer &amp; Parallel PF Dynamics {render_section_badges(["loop_operation", "calibration"])}</h2>\n'
        "<p>Every real adaptive optics loop suffers an unavoidable delay <code>&tau;</code> "
        "(typically <strong>2.0&ndash;2.8 WFS frames</strong>, combining WFS integration, camera "
        "readout, reconstruction, and DM settling). A classical leaky integrator "
        f"({lk.algo('int', 'INT')}) only reacts <em>after</em> an error has already passed through "
        "the focal plane. Pushing integrator gain higher cannot eliminate servo lag: once the loop "
        "phase lag approaches 180&deg;, the waterbed effect amplifies high-frequency WFS noise and "
        "drives ringing.</p>\n"
        "<p>In practice, servo lag causes three concrete scientific penalties:</p>\n"
        "<ul>\n"
        "<li><strong>Coronagraphic wind-butterfly halo:</strong> Frozen-flow wind translates "
        "phase ripples across the pupil faster than the integrator updates, piling coherent "
        "speckles along the wind axis at 3&ndash;20 &lambda;/D.</li>\n"
        "<li><strong>V-spider / segmented-pupil petaling slips:</strong> During strong gusts, "
        "if lag exceeds ~&lambda;<sub>WFS</sub>/2 across a spider gap, a Pyramid WFS wraps by "
        "2&pi; and locks an island at &plusmn;1 &lambda;.</li>\n"
        "<li><strong>Faint-star frame-rate ceiling:</strong> Integrators force fast WFS frame "
        "rates that starve faint targets of photons per exposure; prediction cancels lag while "
        "preserving photon SNR.</li>\n"
        "</ul>\n"
        "<h3>Real-Time PSOL Observer, Parallel PF Blending, Anti-Windup, Fisher Gate &amp; Inner CMODES</h3>\n"
        "<p>CACAO's predictive controllers operate in <strong>Pseudo Open-Loop (PSOL) coordinates</strong> "
        f"reconstructed every frame inside {lk.algo('psol', 'PSOL')} "
        "(<code>cacao-fpsexec-mfilt</code>, <code>modalfilter.c</code>). In the current production "
        "architecture, five tightly coupled real-time equations govern the inner loop:</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Real-Time PSOL, Parallel PF (mode=1), Anti-Windup, Fisher Gate &amp; CMODES inside modalfilter.c</span>'
        "1. RecGain-calibrated PSOL:  modevalOL[m](t) = (comp.WFSfact * mWFSfact[m] / wfsRecGain[m]) * modevalWFS[m](t) - DM_eff[m](t)\n"
        "                             [active when .comp.use_recgain=ON; wfsRecGain=1.000 under pure R_null, <1 if faint R_mod engages]\n"
        "2. Realized-OPD / deficit:   DM_eff[m](t)   uses realized actuator surface (.comp.dmclip.actstream / .defstream) projected via\n"
        "                             exact damped least-squares pseudoinverse P_pinv = (CM CM^T + lam I)^-1 CM, scaled by .comp.dmclip.psol_gain\n"
        "3. Live Fisher gate W_k:     e_gated = W_k * (zpo - wfs_in),  phi_OL_gated = phi_pred + W_k^psol * (phi_OL_raw - phi_pred)\n"
        "                             [.comp.fgate.* (modalfilter_fgate.h): mode=0 inc, 1 abs, 2 auto; blind leak -leak_blind*(I - W_bar)*u]\n"
        "4. Parallel PF (PF.mode=1):  mixf[m]        = clamp(PF.mixcoeff * mPFmixfact[m] * outPFstat[m], 0, 1)\n"
        "                             u_int[m](t)    = mmult[m] * u_int[m](t-1) + gain[m] * e_gated[m](t)   [residual integrator, PF.leak]\n"
        "                             u_tot[m](t)    = u_int[m](t) + mixf[m] * (zpo_dm[m] - modevalPF[m](t))\n"
        "                             [on PF disable or mode=1 -> 0 switch: bumplessly absorbs pf_prev_mixf * pf_prev_cmd into u_int]\n"
        "5. Inner decoupled CMODES:   e_rot = A_in * e_outer,  u_rot(t) = a_rot*u_rot(t-1) + g_rot*e_rot + u_notch_AR(P<=128)\n"
        "                             u_outer = A_out * u_rot;  on atomic Q swap (T = A_in_new * A_out_old):\n"
        "                             bumpless transfer u_rot_new = T * u_rot_old  &amp;  AR ring re-projection H_new[k] = T * H_old[k]"
        "</div>\n"
        "<p>Using <strong>parallel residual-integrator mode</strong> "
        f"({lk.fps('modalfilter', '.PF.mode')}<code> = 1</code>, <code>--pf-blend-mode parallel</code>, "
        "<code>PF_MIX = 1.0</code> on both stages) replaces legacy convex blending "
        "(<code>mode = 0</code>): the leaky integrator <code>u_int</code> closes the loop strictly "
        "on the <em>post-EOF residual</em>, eliminating steady-state DC sag and static NCPA offset "
        "without fighting the predictor, while <code>.PF.leak</code> and bumpless feedforward "
        "absorption guarantee glitch-free engagement and disengagement. "
        "<strong>Sign convention note:</strong> <code>modevalOL</code> and <code>modevalPF</code> "
        "carry the <em>positive</em> turbulence sign in DM units, so <code>modalfilter</code> "
        "subtracts <code>modevalPF</code> from the zero-point offset to cancel the wavefront.</p>\n"
        + mermaid_graph
        + '<div class="pcg-callout-warn">'
        "<p><strong>Rule #1 — Garbage PSOL = Garbage Prediction:</strong> A predictor can only be "
        "as accurate as <code>modevalOL</code>. Before blaming AR, EOF, or Self-Learning, verify "
        "five observer prerequisites:</p>"
        "<ol>"
        f"<li><strong>Accurate latency ({lk.algo('mlat', 'MLAT', 'calibration')} &amp; "
        f"<code>testOL</code>):</strong> Hardware + software lag ({lk.fps('modalfilter', '.comp.latencyhardwfr')}, "
        f"{lk.fps('modalfilter', '.comp.latencysoftwfr')}) must be aligned within &lt; 0.1 frame, "
        "otherwise the DM subtraction leaks DM motion into <code>modevalOL</code>.</li>"
        f"<li><strong>Dynamic DM plant &amp; realized-OPD anti-windup ({lk.algo('3drm-fact', '3DRM/FACT', 'calibration')}):</strong> "
        "On resonant continuous-facesheet plate DMs (64&times;64 ALPAO), pair OPD-space zonal "
        "preshaping with realized-OPD / deficit feedback "
        "(<code>.comp.dmclip.actstream</code> / <code>.defstream</code> / <code>.psol_gain</code>) "
        "and/or 3D MIMO FIR PSOL ({lk.fps('modalfilter', '.comp.dynpsol.enable')}).</li>"
        f"<li><strong>Unity-transfer reconstructor &amp; <code>.comp.use_recgain=ON</code>:</strong> "
        "In <code>DEFAULT</code>, Cal-FFT-GN with <code>R_null</code> delivers exact "
        "<code>wfsRecGain = 1.000</code> and near-unity optical gain; enabling "
        "<code>.comp.use_recgain=ON</code> automatically compensates any faint-star modal floor "
        "rolloff (<code>wfsRecGain &lt; 1</code>) in PSOL.</li>"
        f"<li><strong>Live wavefront-sensitivity dynamical gate (<code>.comp.fgate.*</code>):</strong> "
        "When <code>pyWFSfft</code> publishes <code>wfsSensDiag</code> / <code>wfsSensBlk</code>, "
        "<code>modalfilter_fgate.h</code> computes a per-frame Bayesian gate <code>W_k</code> "
        "(<code>mode = 2</code> auto hybrid handoff from <code>W_k^abs</code> at cold-start to "
        "incremental <code>W_k^inc</code> at steady state, where <code>F_k = F_ref &rArr; W_k^inc = I</code> "
        "with zero double-shrinkage) plus blind-subspace anti-windup leak and gated PSOL innovation "
        "shielding for <code>applyEOFPF</code>.</li>"
        f"<li><strong>WFS dark subtraction ({lk.flag('--wfs-dark-adu')}):</strong> "
        "Mandatory so detector bias pedestals do not distort WFS intensity normalization.</li>"
        "</ol></div>"
    )


def _render_sec2_ladder(lk: _GuideLinker) -> str:
    return (
        '<h2 id="controller-ladder">2. Choosing Your Controller Tier: AR vs. Block-EOF vs. '
        f'Full Coordinated Stack {render_section_badges(["loop_operation"])}</h2>\n'
        "<p>CACAO's predictive controllers form a deliberate capability ladder. Each tier adds "
        "specific physical modeling power and comes with its own warmup horizon, sample requirement, "
        "and real-time CPU footprint:</p>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>Controller Tier</th>"
        "<th>Physics Captured</th>"
        "<th>Warmup &amp; Sample Rule</th>"
        "<th>RT Apply Cost (1–2 kHz)</th>"
        "<th>When to Choose It</th>"
        "</tr></thead><tbody>"
        "<tr>"
        f"<td><strong>Tier 0 · Leaky Integrator</strong><br>{lk.algo('int', 'INT')} + {lk.algo('mopt', 'MOPT', 'online_calib')}</td>"
        "<td class='wrap-cell'>Pure feedback damping; zero temporal lookahead. Coordinated "
        "<code>modalopt</code> optimizes per-mode (gain, leak) via Fisher-Wiener DC+AC physics.</td>"
        "<td><code>0 frames</code> (instant)</td>"
        "<td><code>~23 µs</code></td>"
        "<td class='wrap-cell'>Loop bring-up, ultra-low calibration budgets, or residual feedback "
        "branch running in parallel with predictive control (<code>PF.mode=1</code>).</td>"
        "</tr>"
        "<tr>"
        f"<td><strong>Tier 1 · Diagonal AR(P)</strong><br>{lk.algo('pf-ar', 'PF/AR')}</td>"
        "<td class='wrap-cell'>Per-mode temporal correlation &amp; single-mode vibrations "
        "(<code>B = 1</code>, zero cross-mode coupling).</td>"
        "<td><code>N_min = 256</code> (0.25 s @ 1 kHz)<br>Rule: <code>N_train / P &ge; 128</code></td>"
        "<td><code>24–34 µs</code> for <code>AR(16)</code></td>"
        "<td class='wrap-cell'>Sub-second cold-start locking, minimal CPU budgets, and automatic "
        "<code>state=1</code> bootstrap inside Block-EOF.</td>"
        "</tr>"
        "<tr>"
        f"<td><strong>Tier 2 · Cross-Mode Block-EOF</strong><br>{lk.algo('eof', 'EOF')}</td>"
        "<td class='wrap-cell'>Spatial-temporal <strong>Taylor frozen-flow wind advection</strong> "
        "across coupled blocks (<code>B = 32, P = 24</code> in <code>DEFAULT</code>), EWMA ZOH "
        "ridge on both stages, spectral-norm passivity &amp; DOF Ledoit-Wolf shrinkage, empirical "
        "regime validity (<code>K=8</code>), unified <code>.diff_basis</code>, &amp; "
        "<code>mlt-windlayers</code> prior.</td>"
        "<td>Locks in <code>0.25 s</code> via AR(16) bootstrap; full EOF at <code>minsamples=5000/10000</code> "
        "(<code>cov_halflife=60k/120k</code>; instant with <code>EOF/WIND</code>)</td>"
        "<td><code>76–108 µs</code><br>(<code>0.7–1.0</code> CPU core)</td>"
        "<td class='wrap-cell'>Core spatial-temporal predictor for science ExAO, coronagraphy, "
        "and wind-lag suppression (<code>~3&times;</code> lower noise gain than AR).</td>"
        "</tr>"
        "<tr>"
        f"<td><strong>Tier 3 · Production <code>DEFAULT</code> Full Stack</strong><br>"
        f"{lk.algo('eof', 'EOF')} + {lk.algo('selflearn', 'SELFLEARN')} + <code>modalopt</code> + <code>mlt-cmodes</code></td>"
        "<td class='wrap-cell'>Parallel <code>Block-EOF(B=32, P=24)</code> + Cascaded Self-Learning "
        "(<code>nl_mode=1, kmax=16</code>, validity controls ON) + Fisher-Wiener <code>modalopt</code> "
        "+ Decoupled Inner <code>mlt-cmodes</code> (H1hp CL-PCA + dual-gated AR(96) notch) + "
        "<code>mlt-windlayers</code> (<code>wfsmode=2, autolag=ON</code>).</td>"
        "<td><code>30 s</code> warmup (3-regime R0/R1/R2); causal Stein &amp; OOS gates auto-open safely</td>"
        "<td><code>89–114 µs</code><br>(0 RT timeouts)</td>"
        "<td class='wrap-cell'><strong>Recommended production <code>DEFAULT</code></strong> across "
        "all 4 maintained presets (<code>54.56%&ndash;68.09%</code> Vis SR, <code>2.96/1.14 nm</code> "
        "<code>modalwhite</code> residual).</td>"
        "</tr>"
        "</tbody></table></div>\n"
        '<div class="pcg-callout-good">'
        "<p><strong>Two Non-Negotiable Architectural Rules:</strong> "
        "(1)&nbsp;<strong>Always cascade Self-Learning on top of Fixed-Basis Block-EOF</strong> "
        "(<code>u_total = u_EOF + &delta;u_L0 + &delta;u_L1</code>)&mdash;never run Self-Learning "
        "standalone. "
        "(2)&nbsp;<strong>Keep the outer modal basis fixed</strong> (<code>dm-fourier</code> + "
        "Stage-1 pinned petals) for PSOL, Block-EOF, and Self-Learning; adaptive rotation "
        "(<code>mlt-cmodes</code>) operates strictly inside <code>modalfilter</code>'s inner "
        "residual-integrator &amp; notch path with bumpless state transfer.</p></div>"
    )


def _render_sec3_ar(lk: _GuideLinker) -> str:
    ar_specs = [
        (
            ".PForder",
            "8",
            "INIT",
            "Number of temporal lookback taps <code>P</code> (1..64) per mode.",
            "<strong>Start with <code>16</code></strong> (Pareto optimum). <code>4</code> lags ZOH; "
            "<code>8</code> misses strong gusts; <code>32–64</code> adds &lt;0.2 pp Vis SR at "
            "4–14&times; CPU and overfits unless <code>NBtrain &ge; 4096</code>.",
        ),
        (
            ".PFlatency",
            "2.3",
            "LIVE",
            "Fractional prediction horizon <code>d</code> [WFS frames]. Target is linearly "
            "interpolated between <code>t+floor(d)</code> and <code>t+floor(d)+1</code>.",
            "Match measured total loop delay from <code>MLAT</code> / <code>testOL</code> "
            "(typically <code>2.2–2.5</code> fr).",
        ),
        (
            ".NBtrain",
            "2048",
            "INIT",
            "Rolling PSOL ring buffer length [frames] used to build each <code>P&times;P</code> Gram.",
            "Keep <code>NBtrain / P &ge; 128</code> (e.g., <code>2048–4096</code> for AR(16)).",
        ),
        (
            ".minsamples",
            "512",
            "LIVE",
            "Minimum non-zero PSOL frames required before publishing the first AR filter.",
            "Keep <code>minsamples / P &ge; 16</code> (<code>256</code> is safe for AR(16) at "
            "0.25 s startup).",
        ),
        (
            ".reg_damping",
            "0.005",
            "LIVE",
            'Relative regularization damping<a href="#pc-fn-5"><sup>[5]</sup></a> <code>&lambda; = reg_damping * tr(G)/P</code>.',
            "<code>1e-4–1e-3</code> on high-SNR Stage 1; <code>5e-3–1e-2</code> on lower-SNR Stage 2.",
        ),
        (
            ".maxnorm2",
            "1.35",
            "LIVE",
            "Hard ceiling on per-mode noise amplification <code>||w||_2^2</code>; solver triples "
            "<code>&lambda;</code> (up to 12&times;) until satisfied.",
            "<code>1.35</code> is safe for broadband turbulence; lower toward <code>1.0</code> on faint stars.",
        ),
        (
            ".maxdcgain",
            "0.985",
            "LIVE",
            "Strict upper bound on <code>|sum(w)|</code> (&lt; 1.0) preventing null-mode DC drift.",
            "Keep <code>0.985–0.995</code>. Never set &ge; 1.0.",
        ),
        (
            ".loopgain",
            "0.30",
            "LIVE",
            "EMA smoothing factor blending each new solve into live <code>aolN_arPFmat</code> "
            "(first publish always uses 1.0).",
            "<code>0.25–0.40</code> suppresses update-to-update jitter without sluggishness.",
        ),
        (
            ".priorgain",
            "0.0",
            "LIVE",
            "DC gain of optional exponentially decaying low-pass shrinkage prior (decay via "
            f"{lk.fps('mkARPF', '.priordecay')}).",
            "Leave at <code>0.0</code> for standard operation.",
        ),
    ]
    return (
        f'<h2 id="diagonal-ar">3. Diagonal Autoregressive Control — AR(P) '
        f'{render_section_badges(["loop_operation"])}</h2>\n'
        f"<p>Implemented in <code>cacao-fpsexec-cacaopc-mkARPF</code> (async solver) and "
        f"<code>cacao-fpsexec-cacaopc-applyARPF</code> (real-time SIMD dot product), "
        f"{lk.algo('pf-ar', 'PF/AR')} fits an independent scalar linear predictor of order "
        "<code>P</code> for every mode <code>m</code> using only that mode's own recent PSOL "
        "history:</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Per-Mode Wiener-Ridge AR(P) Formulation (mkARPF.c / applyARPF.c)</span>'
        "Prediction:     y_hat_m(t + d) = sum_{k=0}^{P-1} w_{m,k} * x_m(t - k)\n"
        "Normal Eq.:     (G_m + lam * I) w_m = rhs_m + lam * w_prior,   lam = reg_damping * tr(G_m) / P\n"
        "Safety guards:  ||w_m||_2^2 <= maxnorm2 (auto lam *= 3 backoff),  |sum_k w_{m,k}| <= maxdcgain < 1\n"
        "Live publish:   w_pub = (1 - loopgain) * w_pub + loopgain * w_m   (first update uses 1.0)"
        "</div>\n"
        "<h3>Why AR(16) Is the Diagonal Sweet Spot (History vs. Wind Crossing Time)</h3>\n"
        '<div class="pcg-card-grid">'
        '<div class="pcg-card pcg-card-warn">'
        "<h4>Too Short: AR(4) &amp; AR(8)</h4>"
        "<p>Extrapolating +2.4 frames from only 4 taps requires huge alternating weights that "
        "hit <code>||w||_2^2 &le; 1.35</code>. Regularization collapses <code>AR(4)</code> to "
        "<strong>&minus;0.11 fr effective lead</strong>; <code>AR(8)</code> reaches +1.04 fr but "
        "can still slip a V-spider petal during strong gusts.</p>"
        "</div>"
        '<div class="pcg-card pcg-card-good">'
        "<h4>Pareto Optimum: AR(16)</h4>"
        "<p>Spreading the differentiating lobe across taps <code>k = 6..15</code> delivers "
        "<strong>+1.52 fr effective phase lead</strong> while cutting noise-gain squared by 17%. "
        "It locks within 0.25 s (<code>N_min = 256</code>), survives 1.85 &mu;m gusts, and runs "
        "in <strong>24&ndash;34 &mu;s/frame</strong> (also used as Block-EOF's cold-start bootstrap).</p>"
        "</div>"
        '<div class="pcg-card pcg-card-warn">'
        "<h4>Too Long: AR(32) &amp; AR(64)</h4>"
        "<p>Beyond ~16–20 ms, &gt;97% of single-mode atmospheric autocorrelation is already "
        "captured. At <code>N_min = 256</code>, <code>AR(64)</code> overfits badly (&minus;8% OOS "
        "VR); even warm-started it gains &lt;0.2 pp Vis SR at <strong>14&times; CPU cost</strong>.</p>"
        "</div>"
        "</div>\n"
        "<h3>Key <code>mkARPF</code> &amp; <code>applyARPF</code> Parameters</h3>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>FPS Parameter</th><th>Default</th><th>Access</th>"
        "<th>What It Does</th><th>Practical Tuning Guidance</th>"
        "</tr></thead><tbody>"
        + _render_param_rows(lk, "mkARPF", ar_specs)
        + _render_param_rows(
            lk,
            "applyARPF",
            [
                (
                    ".rampsteps",
                    "64",
                    "LIVE",
                    "Frames over which <code>outPFstat</code> linearly ramps from 0 to 1 on first filter.",
                    "Keep <code>32–64</code> frames for bumpless hand-off.",
                ),
            ],
        )
        + "</tbody></table></div>"
    )


def _render_sec4_eof(lk: _GuideLinker) -> str:
    eof_core_specs = [
        (
            ".blocksize",
            "32",
            "INIT",
            "Contiguous spatial modes <code>B</code> coupled inside each block "
            "(<code>D = P * B</code> predictors per mode).",
            "<strong><code>DEFAULT</code> uses <code>B = 32, P = 24</code></strong> "
            "(<code>D = 768</code>): deep 24-frame temporal lookback captures narrowband vibrations "
            "and multi-layer wind advection cleanly while keeping Cholesky solves fast on "
            "<code>2301 / 1281 dm-fourier</code> modes. Use <code>B = 64–128, P = 8</code> only "
            "for pure broadband steady-wind experiments.",
        ),
        (
            ".PForder",
            "24",
            "INIT",
            "Cross-mode temporal lookback depth <code>P</code> (1..64).",
            "<strong><code>24</code></strong> paired with <code>B = 32</code> in all 4 production "
            "<code>DEFAULT</code> presets (<code>D = 768</code>).",
        ),
        (
            ".diagorder",
            "16",
            "INIT",
            "Per-mode diagonal AR order used during cold-start bootstrap (<code>state = 1</code>) "
            "before <code>N &ge; minsamples</code>.",
            "Keep at <strong><code>16</code></strong> (paired with "
            f"{lk.fps('mkEOFPF', '.diagminsamples')} <code>= 256</code>) so Subaru V-spider petals "
            "lock within 0.25 s.",
        ),
        (
            ".NBtrain",
            "12000",
            "INIT",
            "Sliding PSOL training window [frames] (up to 65,536).",
            "<strong><code>DEFAULT</code> uses <code>12000</code> (Stg1 @ 1 kHz) / <code>24000</code> "
            "(Stg2 @ 2 kHz)</strong>, extended by decayed covariance memory (<code>cov_halflife = 60000 / 120000</code>).",
        ),
        (
            ".minsamples",
            "5000",
            "LIVE",
            "Minimum effective frames before promoting from diagonal bootstrap (<code>state=1</code>) "
            "to full cross-mode Block-EOF (<code>state=2</code>).",
            "<strong><code>DEFAULT</code> uses <code>5000</code> (Stg1) / <code>10000</code> (Stg2)</strong> "
            "(<code>N/D &ge; 6.5–13</code>, supplemented immediately at <code>t=0</code> by the "
            "<code>mlt-windlayers</code> physics prior <code>n_prior = 1024</code>).",
        ),
        (
            ".reg_damping",
            "0.04",
            "LIVE",
            'Relative regularization damping<a href="#pc-fn-5"><sup>[5]</sup></a> <code>&lambda; = reg_damping * tr(G)/D</code> for cross-mode blocks.',
            "<strong><code>DEFAULT</code> uses stage-asymmetric <code>0.04</code> (Stg1) / "
            "<code>0.06</code> (Stg2)</strong>, paired with sample-adaptive covariance shrinkage and "
            "<code>spec_off_ratio = 1.15</code>.",
        ),
        (
            ".zoh_prior",
            "ON",
            "LIVE",
            "Centers damping penalty toward the unity-DC EWMA zero-order-hold prior "
            "(<code>.zoh_decay = 0.60</code>) instead of zero.",
            "<strong><code>ON</code> on BOTH Stage 1 AND Stage 2</strong> in all 4 production "
            "<code>DEFAULT</code> presets (<code>PF_ZOH_RIDGE=ON</code>, <code>PF_ZOH_RIDGE2=ON</code>). "
            "With parallel residual-integrator <code>PF.mode=1</code>, EWMA ZOH prior, and "
            "<code>reg = 0.04/0.06</code> + <code>spec_off_ratio = 1.15</code>, Stage 2 avoids "
            "DC sag without HF noise ringing.",
        ),
        (
            ".zoh_decay",
            "0.60",
            "LIVE",
            "Exponential decay factor <code>r &isin; [0, 1)</code> of the unity-DC EWMA ZOH target "
            "prior <code>w_k &prop; r^k</code> (<code>0</code> = pure 1-tap ZOH).",
            "Default <strong><code>0.60</code></strong> spreads prior weight over recent taps "
            "with unity DC gain, cutting noise amplification relative to a single-tap spike.",
        ),
        (
            ".spec_off_ratio",
            "1.15",
            "LIVE",
            "Spectral-norm passivity guard bounding <code>||W_blk||_2 / ||W_diag||_&infin;</code> "
            "before applying cross-mode shrinkage (<code>&le; 0</code> = off).",
            "Default <strong><code>1.15</code></strong> guarantees cross-mode off-diagonal terms "
            "cannot inflate the block operator norm and destabilize the closed loop.",
        ),
        (
            ".maxnorm2",
            "1.5",
            "LIVE",
            "p95 row L2 norm-squared cap <code>||F_m||_2^2</code> triggering automatic "
            "<code>&lambda;</code> backoff.",
            "<strong><code>DEFAULT</code> uses <code>1.5</code></strong> on both stages (tight, "
            "ringing-free noise gain headroom).",
        ),
        (
            ".cov_halflife",
            "60000",
            "LIVE",
            "Exponential covariance-memory half-life [frames] (<code>0</code> = sliding "
            "<code>NBtrain</code> only).",
            "<strong><code>DEFAULT</code> uses <code>60000</code> (Stg1, 60 s) / <code>120000</code> "
            "(Stg2, 60 s)</strong> inside the <code>K = 8</code> regime-weighted covariance library.",
        ),
    ]
    eof_ext_specs = [
        (
            ".diff_basis",
            "OFF",
            "INIT",
            "All-mode unified temporal-difference-basis Block-EOF solver (<code>eofpf_diff_solver.c</code>) "
            "eliminating the legacy <code>diff_nmode</code> split.",
            "Turn ON (<code>--pf-diff-basis</code>) when exact zero cross-mode DC leakage "
            "(<code>cross_DC = 0.0000</code> across all modes) is required under slow thermal drift; "
            "fully compatible with chunk Grams, <code>regime_kmax</code>, <code>windlayers</code>, "
            "and <code>dm_kernel</code>.",
        ),
        (
            ".regime_kmax",
            "8",
            "INIT",
            "Multi-anchor regime-weighted Gram library size <code>K</code> (<code>0</code>=off, "
            "<code>2..16</code>=on), blended via <code>.regime_kappa = 0.05</code>, "
            "<code>.regime_bw = 0.09</code>, <code>.regime_rlim = 0.10</code>.",
            "<strong><code>DEFAULT</code> enables <code>K = 8</code> with all 4 empirical "
            "validity controls ON</strong> (<code>act_scale</code>, <code>merge</code> with "
            "<code>merge_thresh = 1.25</code>, <code>bw_adapt</code>, <code>metric_adapt</code>).",
        ),
        (
            ".n_prior",
            "1024.0",
            "LIVE",
            "Equivalent sample weight of the <code>mlt-windlayers</code> Fourier frozen-flow "
            f"physics Gram (requires {lk.fps('mkEOFPF', '.wl_layers')} and "
            f"{lk.fps('mkEOFPF', '.dmmodes')}).",
            "<strong><code>DEFAULT</code> runs <code>WINDLAYERS1=1</code> with "
            "<code>n_prior = 1024</code> and <code>wl_switch_decay = 0.20</code></strong> for "
            "instant cold-start prediction and 6.2&times; faster wind-switch recovery. "
            "<strong>Do not combine with <code>.dm_kernel</code> (EOF/FX).</strong>",
        ),
        (
            ".dm_kernel",
            "",
            "INIT",
            "Pass-2 dynamic DM plant kernel FITS (<code>H_diag</code> / <code>H_mimo</code>) for "
            "Filtered-X EOF coordinates (<code>EOF/FX</code>).",
            "Use <strong>only</strong> on unshaped ringing DMs. When OPD-space "
            "<code>dmpreshaper</code> already linearizes the plate, leave empty and use <code>EOF/WIND</code>.",
        ),
        (
            ".mr_enable",
            "OFF",
            "LIVE",
            "Solves an additional zero-DC centered velocity matrix <code>outPFvel</code> via "
            "Catmull-Rom interpolation (<code>.mr_vel_reg_mult = 3.5</code>).",
            "Turn ON for faint-star slow-WFS loops (250–500 Hz) paired with "
            f"{lk.algo('mrdm', 'MRDM')} (<code>mvalpacer</code>).",
        ),
    ]
    return (
        f'<h2 id="block-eof">4. Cross-Mode Block-EOF, Difference-Basis Solver &amp; Empirical Regime Validity '
        f'{render_section_badges(["loop_operation"])}</h2>\n'
        f"<p>Implemented across the modular C11 solver suite "
        "(<code>AOloopControl_PredictiveControl_mkEOFPF.c</code>, "
        "<code>eofpf_{block_solver,diag_solver,diff_solver,oos,regime_tlm}.c</code>, "
        "<code>eoflin_{phys,gram,gram_adapt,dm_kern}.c</code>, and "
        "<code>regime_validity{,_nnls,_xfer}.c</code>) plus OpenMP/AVX "
        "<code>applyEOFPF</code>, "
        f"{lk.algo('eof', 'EOF')} learns a block-partitioned spatial-temporal transition matrix "
        "capturing Taylor frozen-flow advection and narrowband structural dynamics.</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Frozen-Flow Quadrature Coupling &amp; Block-EOF Normal Equations</span>'
        "Frozen-flow physics:  [c(t+d); s(t+d)] = R(k · v · d) [c(t); s(t)]   (skew-symmetric cross-mode energy flow)\n"
        "Block regressor:      x_blk(t) = [a_{s0..s0+B-1}(t), ..., a_{s0..s0+B-1}(t-P+1)]  in R^{D},  D = P * B = 24 * 32 = 768\n"
        "Regularized solve:    (G_emp + w_phys*G_phys + lam*I) W = R_emp + w_phys*R_phys + lam * W_ewma_zoh"
        "</div>\n"
        "<h3>Core <code>mkEOFPF</code> &amp; <code>applyEOFPF</code> Parameters (<code>DEFAULT</code> Prescription)</h3>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>FPS Parameter</th><th>Default / Prod</th><th>Access</th>"
        "<th>What It Does</th><th>Practical Tuning Guidance</th>"
        "</tr></thead><tbody>"
        + _render_param_rows(lk, "mkEOFPF", eof_core_specs)
        + _render_param_rows(
            lk,
            "applyEOFPF",
            [
                (
                    ".nthreads",
                    "4",
                    "LIVE",
                    "OpenMP thread count parallelizing real-time inference across spatial blocks.",
                    "<code>4</code> threads achieves <code>80–108 &mu;s</code> with <code>0</code> RT timeouts.",
                ),
            ],
        )
        + "</tbody></table></div>\n"
        "<h3>Composable Block-EOF Extensions</h3>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>Extension Parameter</th><th>Default / Prod</th><th>Access</th>"
        "<th>Mechanism</th><th>When to Use &amp; Tuning Rules</th>"
        "</tr></thead><tbody>"
        + _render_param_rows(lk, "mkEOFPF", eof_ext_specs)
        + "</tbody></table></div>\n"
        # --- Technical Subsections 1, 2, 3 ---
        '<h3 id="diff-basis-solver">4.1 Unified All-Mode Difference-Basis Block-EOF '
        "(<code>.diff_basis</code> / <code>eofpf_diff_solver.c</code>)</h3>\n"
        "<p>Added in <code>5b88e0ab</code>, setting <code>.diff_basis = ON</code> "
        "(<code>CACAO_PF_DIFF_BASIS = 1</code>) replaces the arbitrary legacy "
        "<code>diff_nmode = 16</code> split with a unified temporal-difference-coordinate solver "
        "across <em>every</em> mode block while preserving full compatibility with chunk-Gram "
        "memory, <code>regime_kmax</code>, <code>windlayers</code> priors, OOS guards, and "
        "Filtered-X <code>dm_kernel</code>:</p>\n"
        "<ul>\n"
        "<li><strong>Difference-space covariance transform:</strong> Maps every empirical and prior "
        "position-space covariance <code>(G_blk, R_blk)</code> into temporal-difference coordinates "
        "via <code>T = L &otimes; I_b</code> without extra raw-frame storage.</li>\n"
        "<li><strong>Decoupled DC-mode solver:</strong> Solves each mode's self-DC "
        "gain exactly while enforcing <strong>identically zero cross-mode DC leakage</strong> "
        "(<code>cross_DC = 0.0000</code> across all modes and stages), preventing slow thermal "
        "petaling or tip/tilt drifts from leaking into neighboring modes.</li>\n"
        "<li><strong>First-principles increment noise scaling &amp; prior taper:</strong> Uses the "
        "lag-1 difference autocorrelation <code>&rho;_{dx,1} = G_dd[j, b+j] / G_dd[j, j]</code> "
        "to scale ridge damping from <code>1&times;</code> on smooth TT/low-order modes up to "
        "<code>8&times;</code> on white-noise-dominated high-order increments, combined with "
        "finite-sample DOF ridge scaling, a symmetric PSD congruence taper on the "
        "<code>windlayers</code> prior once empirical data accumulate, unified diagonal bootstrap, "
        "and optional regime-safe 2-iteration BCD self-diagonal tail extension.</li>\n"
        "</ul>\n"
        '<h3 id="regime-validity">4.2 Empirical Regime Validity &amp; Online Metric Learning '
        "(<code>regime_validity*.c</code>, <code>eoflin_gram_adapt.c</code>, <code>milk-fpsexec-mlt-pfvalid</code>)</h3>\n"
        "<p>In non-stationary seeing and wind regimes (<code>R0/R1/R2</code> + gusts), maintaining "
        "a multi-anchor Gram library (<code>PF_REGIME_KMAX = 8</code>) requires knowing "
        "<em>quantitatively</em> when two regimes share a valid filter versus when they must stay "
        "separate. Four C-native empirical validity controls (all <strong>ON in <code>DEFAULT</code></strong>) "
        "govern both <code>mkEOFPF</code> and <code>selflearn</code>, with offline calibration in "
        "<code>milk-fpsexec-mlt-pfvalid</code> (<code>pf_validity_unit.c</code>):</p>\n"
        "<ul>\n"
        "<li><strong>Actuator-crossing shift wind descriptors (<code>act_scale = ON</code>):</strong> "
        "Scales wind velocity descriptors into dimensionless actuator-pitch crossings per loop "
        "latency <code>v &middot; &tau;_lat / d_act</code> paired with <code>0.10 &middot; ln(RMS_mid)</code>, "
        "isolating wind/external anchors (<code>desc_mode &ge; 1</code>) from initial modal "
        "bootstrap anchors (<code>desc_mode = 0</code>).</li>\n"
        "<li><strong><code>K &times; K</code> cross-regime transfer-loss matrix &amp; automatic merge "
        "(<code>merge = ON</code>, <code>merge_thresh = 1.25</code>):</strong> Evaluates exact "
        "cross-cluster predictive transfer loss <code>&Delta;L(i &rarr; j)</code> using "
        "ZOH-centered fits directly from stored covariances (<code>rv_gram_xfer_block</code> / "
        "<code>rv_gram_xfer_permode</code>). When mature pair weights "
        "(<code>w_eff &ge; max(1024, 16 D_sub)</code>) satisfy <code>merge_bias / var_saved &lt; thresh</code>, "
        "redundant anchors merge in closed form; stale immature orphans (<code>w_eff &lt; 1024</code>, "
        "unvisited <code>&ge; 12</code> chunks) are absorbed into their nearest mature neighbor.</li>\n"
        "<li><strong>Adaptive 4-bandwidth blending (<code>bw_adapt = ON</code>):</strong> "
        "Scores four kernel bandwidth multipliers <code>{0.5, 1.0, 2.0, &infin;}</code> "
        "relative to base <code>bw = 0.09</code> on strictly held-out blocks and "
        'combines them via <strong>online exponential-weight blending</strong><a href="#pc-fn-2"><sup>[2]</sup></a> (eliminating the '
        "+87.5% neutral widening bias of arithmetic averaging).</li>\n"
        "<li><strong>Non-negative regime-distance calibration &amp; intrinsic <code>K*(5%)</code> "
        "(<code>metric_adapt = ON</code>):</strong> Fits non-negative anisotropic descriptor "
        'weights <code>s_a</code> via bounded non-negative least squares<a href="#pc-fn-3"><sup>[3]</sup></a> against observed transfer loss '
        "<code>&Delta;L(i &rarr; j)</code> (<code>regime_validity_nnls.c</code>). Offline "
        "<code>mlt-pfvalid</code> additionally computes complete-linkage intrinsic cluster counts "
        "<code>K*(5%)</code> and <code>K*(2%)</code> to calibrate <code>(rlim, K)</code> "
        "directly to filter loss without arbitrary key assumptions.</li>\n"
        "</ul>\n"
        '<h3 id="passivity-shrinkage">4.3 EWMA ZOH Prior, Spectral-Norm Passivity Guard &amp; '
        "DOF Ledoit-Wolf Shrinkage (<code>76a05b8a</code>)</h3>\n"
        "<p>Three generic conditioning mechanisms in <code>eofpf_block_solver.c</code> stabilize "
        "<code>Block-EOF(B=32, P=24)</code> across arbitrary guide-star fluxes (including "
        "<code>m = 6</code> bright stars and <code>0.05&times;</code> slow wind):</p>\n"
        "<ul>\n"
        "<li><strong>EWMA ZOH target prior (<code>.zoh_decay = 0.60</code>):</strong> Replaces "
        "the sharp 1-tap identity target <code>[I; 0; ...]</code> with a smooth exponentially "
        "decaying unity-DC prior <code>w_k = (1 &minus; r) r^k / (1 &minus; r^P)</code> along "
        "the self-mode taps, keeping DC gain exact while reducing high-frequency tap variance.</li>\n"
        "<li><strong>Effective-DOF Ledoit-Wolf cross-mode covariance shrinkage:</strong> Uses the "
        "scale-invariant per-mode lag-1 autocorrelation to compute effective independent sample "
        "count <code>N_eff</code> (crucial under slow <code>0.05&times;</code> wind where raw frame "
        "count overstates independent DOF!) and applies optimal Ledoit-Wolf shrinkage to "
        "off-diagonal cross-mode Gram blocks before Cholesky inversion.</li>\n"
        "<li><strong>Spectral-norm passivity guard (<code>.spec_off_ratio = 1.15</code>):</strong> "
        "Bounds the off-diagonal spectral inflation ratio "
        "<code>||W_blk||_2 / ||W_diag||_&infin; &le; 1.15</code>, automatically tightening "
        "cross-mode shrinkage whenever finite-sample cross-coupling threatens closed-loop passivity.</li>\n"
        "</ul>"
    )


def _render_sec5_selflearn(lk: _GuideLinker) -> str:
    sl_specs = [
        (
            ".inbasePF",
            "",
            "INIT",
            "Upstream Block-EOF prediction stream (<code>aolN_modevalPF_eof</code>) that "
            "Self-Learning refines additively.",
            "<strong>Always wire to <code>applyEOFPF</code>'s output!</strong> Never run standalone.",
        ),
        (
            ".NBmodeMax",
            "64",
            "INIT",
            "Leading modal span <code>M</code> refined by Self-Learning (higher modes pass Block-EOF untouched).",
            "<strong><code>DEFAULT</code> uses <code>128</code></strong> (<code>--selflearn-modes 128</code>).",
        ),
        (
            ".nl_mode",
            "0",
            "INIT",
            "Feature basis: <code>0</code>=linear zero-DC increments + WFS; <code>1</code>=+3 odd "
            "PyWFS nonlinear terms; <code>2</code>=+shared low-order WFS crosstalk.",
            "<strong><code>DEFAULT</code> uses <code>1</code></strong> (<code>--selflearn-nl-mode 1</code>) "
            "for unmodulated <code>0 &lambda;/D</code> PyWFS.",
        ),
        (
            ".key_mode",
            "0",
            "INIT",
            "Low-D state-space key clustered by <code>libgric</code>: "
            "<code>0</code>=TT2_E2 (4D), <code>1</code>=E1_LOGE, <code>2</code>=WFS_LO4, "
            "<code>3</code>=TT2_DM2_E2, <code>4</code>=REGIME_E2_VEL, <code>5</code>=EXTERNAL.",
            "<strong><code>0</code> (TT2_E2)</strong> tracks TT apex excursion + low/high WFS energy.",
        ),
        (
            ".kmax",
            "16",
            "INIT",
            "Maximum number of <code>libgric</code> state-space cluster anchors (1..64).",
            "<strong><code>DEFAULT</code> uses <code>16</code></strong> (<code>--selflearn-kmax 16</code>) "
            "with all 3 online validity controls ON (<code>--selflearn-bw-adapt</code>, "
            "<code>--selflearn-merge</code>, <code>--selflearn-metric-adapt</code>).",
        ),
        (
            ".lam0",
            "20.0",
            "INIT",
            "Level-0 Global Online Adaptive Filter RLS ridge prior.",
            "<code>20.0</code> responds smoothly in ~100–300 frames; raise to <code>50–100</code> on faint stars.",
        ),
        (
            ".lam1",
            "200.0",
            "INIT",
            "Level-1 per-cluster RLS shrinkage ridge toward Level 0 (keep <code>lam1 &ge; 5–10 &times; lam0</code>).",
            "<code>150–300</code> forces clusters to deviate from Level 0 only on strong evidence.",
        ),
        (
            ".gamma0",
            "0.998",
            "INIT",
            "Level-0 forgetting factor (<code>500</code> fr memory) and Level-1 "
            f"{lk.fps('selflearn', '.gamma1')} (<code>0.995</code>).",
            "Use <code>0.997–0.999</code> for global drift and <code>0.995–0.999</code> per cluster.",
        ),
        (
            ".gate_eta",
            "0.995",
            "INIT",
            "EMA decay of the causal held-out shrinkage safety gates (<code>safety_gate_l0</code>, <code>safety_gate_l1</code>).",
            "<code>0.995</code> (~200-frame window) holds at <code>0.00</code> under pure noise.",
        ),
        (
            ".max_wfs_gain",
            "0.5",
            "INIT",
            "Hard physical stability cap on learned WFS optical-gain weight.",
            "Set <strong><code>0.35–0.45</code></strong> (0.40 default in <code>cacaoloop</code>).",
        ),
        (
            ".max_tweak",
            "0.25",
            "INIT",
            "Hard per-mode absolute clamp on applied residual tweak [modal units].",
            "Keep <code>0.15–0.25</code> (and <code>.max_ar_norm2 = 2.0</code>).",
        ),
        (
            ".shadow",
            "OFF",
            "LIVE",
            "Shadow commissioning mode: runs GRIC clustering, RLS updates, and OOS scoring without adding DM tweak.",
            "Start with <code>shadow=ON</code> on new hardware to verify positive OOS VR before engaging.",
        ),
        (
            ".enable_l0",
            "ON",
            "LIVE",
            "Live A/B switch for Level-0 Global RLS (and "
            f"{lk.fps('selflearn', '.enable_l1')} for Level-1 Clustered GRIC).",
            "Toggle independently on sky to isolate Level-0 vs. Level-1 gain.",
        ),
        (
            ".apply_gain",
            "1.0",
            "LIVE",
            "Live scalar blend multiplier <code>[0..1]</code> on the Stein-gated tweak.",
            "Ramp <code>0.25 &rarr; 0.5 &rarr; 1.0</code> on first on-sky test.",
        ),
    ]
    return (
        f'<h2 id="self-learning">5. Cascaded Online Self-Learning (Global RLS + Clustered '
        f'libgric) {render_section_badges(["loop_operation"])}</h2>\n'
        f"<p>Implemented in <code>cacao-fpsexec-cacaopc-selflearn</code> "
        "(<code>AOloopControl_PredictiveControl_selflearn.c</code> + "
        "<code>selflearn_{core,cluster,features,rls}.c</code>, "
        f"{lk.algo('selflearn', 'SELFLEARN')}), Cascaded Online Self-Learning learns a "
        "<strong>strictly bounded, zero-DC residual refinement</strong> on top of Fixed-Basis "
        "Block-EOF every single frame&mdash;now enabled by default in all 4 production presets "
        "(<code>--selflearn --selflearn-modes 128 --selflearn-kmax 16 --selflearn-nl-mode 1 "
        "--selflearn-bw-adapt --selflearn-merge --selflearn-metric-adapt</code>):</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">2-Level Hierarchical Cascade, Empirical Validity &amp; Causal Stein Gate (selflearn_*.c)</span>'
        "Cascade sum:      u_total(t)   = u_EOF(t) + apply_gain * clamp(alpha_L0 * sh0 * d_L0(t) + alpha_L1 * d_L1(t, z_t), ±max_tweak)\n"
        "Zero-DC features: phi_{t,m}    = [dOL_m(t..t-3),  w_m(t),  (nl_mode>=1: odd PyWFS NL terms),  dOL_{0..q-1}(t)]\n"
        "Causal target:    y_t(s)       = OL(s + d) - u_EOF(s)   [evaluated strictly causally at frame t = s + floor(d) + 1]\n"
        "Level 0 (Global): (G0 + lam0*I) w0 = b0                 [100% of frames, exponential forgetting gamma0 = 0.998]\n"
        "Level 1 (GRIC):   (G1_k + lam1*I) w1_k = b1_k           [K<=16 clusters; 4-BW causal OOS ladder + Gram merge + NNLS metric]\n"
        "Stein gate:       alpha_L      = clamp( EMA(y · y_hat) / EMA(y_hat · y_hat), 0, 1 )   [1.000x noise-floor safety]"
        "</div>\n"
        "<h3>Four Built-In Stability Invariants</h3>\n"
        '<div class="pcg-card-grid">'
        '<div class="pcg-card pcg-card-good">'
        "<h4>1. Zero-DC Increment Basis</h4>"
        "<p>Every PSOL regressor is a first difference <code>dOL(t) = OL(t) - OL(t-1)</code>, "
        "vanishing identically at DC so Self-Learning can never wind up into the DM rail.</p>"
        "</div>"
        '<div class="pcg-card pcg-card-good">'
        "<h4>2. Physical Stability Ball Projection</h4>"
        "<p>After every exact SPD Cholesky update, weights project onto "
        "<code>||w_AR||_2^2 &le; max_ar_norm2</code> and <code>w_phys &in; [-0.35, +max_wfs_gain]</code>.</p>"
        "</div>"
        '<div class="pcg-card pcg-card-good">'
        '<h4>3. Independent Shrinkage Safety Gates<a href="#pc-fn-1"><sup>[1]</sup></a></h4>'
        "<p>Scores strictly held-out predictions before updating weights; on pure white noise, "
        "<code>safety_gate_l0</code> / <code>safety_gate_l1</code> shrink automatically to <strong>0.00</strong>.</p>"
        "</div>"
        '<div class="pcg-card pcg-card-good">'
        "<h4>4. Shared Empirical Validity Controls</h4>"
        "<p>Shares <code>regime_validity*.c</code> with <code>mkEOFPF</code> for automatic "
        "covariance merges, adaptive 4-bandwidth blending<a href=\"#pc-fn-2\"><sup>[2]</sup></a>, and online non-negative distance-weight "
        "calibration<a href=\"#pc-fn-3\"><sup>[3]</sup></a>, plus distance fail-safe &amp; outlier skipping.</p>"
        "</div>"
        "</div>\n"
        "<h3>Key <code>cacaopc-selflearn</code> Parameters &amp; Live A/B Controls</h3>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>FPS Parameter</th><th>Default</th><th>Access</th>"
        "<th>What It Does</th><th>Practical Tuning Guidance</th>"
        "</tr></thead><tbody>"
        + _render_param_rows(lk, "selflearn", sl_specs)
        + "</tbody></table></div>"
    )


def _render_sec6_coordinated_stack(lk: _GuideLinker) -> str:
    return (
        '<h2 id="coordinated-stack">6. Coordinated <code>modalopt</code>, Decoupled Inner '
        f'<code>mlt-cmodes</code> &amp; <code>mlt-windlayers</code> {render_section_badges(["online_calib", "loop_operation"])}</h2>\n'
        "<p>In the production <code>DEFAULT</code> stack, three dedicated asynchronous C11 units "
        "cooperate around <code>modalfilter</code> and <code>mkEOFPF</code> to optimize temporal "
        "dynamics, suppress coherent narrowband vibrations, and feed physical frozen-flow priors:</p>\n"
        # Subsection 4: Coordinated modalopt
        '<h3 id="modalopt-physics">6.1 Coordinated <code>cacao-fpsexec-modalopt</code> '
        "(SNR-Weighted DC+AC Physics, Parallel PF Dynamics &amp; <code>.inQ</code> CMODES Solver)</h3>\n"
        "<p>Refactored into <code>modalopt.c</code> + "
        "<code>modalopt_{plant,psd,cost,select,diag_rot}.c</code> (<code>a7dd8118</code>, "
        "<code>3c4c2932</code>, <code>2330872e</code>) and enabled on both stages "
        "(<code>MODALOPT = 1</code>, <code>--modalopt-alpha-min 0.75</code>, "
        "<code>--modalopt-pf-mix-max 0.98 / 0.75</code>, <code>--modalopt-apply-pfmix</code>):</p>\n"
        "<ul>\n"
        "<li><strong>SNR-weighted DC+AC physics replacing <code>gdc_base</code>:</strong> "
        "Eliminates the legacy ad-hoc <code>gdc_base / bar_opt2 / wfs_var_ema</code> heuristic "
        'in favor of an exact closed-form <strong>SNR-weighted DC drift penalty</strong><a href="#pc-fn-4"><sup>[4]</sup></a> in '
        "<code>modalopt_select.c</code> paired with matching noise-scaled DM-effort "
        "regularization<a href=\"#pc-fn-5\"><sup>[5]</sup></a> <code>&lambda;_dm &middot; max(0, rv / rv_ref &minus; 1)</code> driven "
        "directly by live <code>aolN_wfsRecVar</code> from <code>pyWFSfft</code> (zero new tuning "
        "knobs).</li>\n"
        "<li><strong>Parallel PF dynamics &amp; unconditional passivity bound:</strong> Jointly "
        "optimizes per-mode <code>(gain, leak &alpha;, PF mix &mu;)</code> using the exact "
        "parallel residual-integrator closed-loop sensitivity transfer function "
        "(<code>PF.mode = 1</code>) with an unconditional passivity margin bound, publishing "
        "combined effective gain (<code>mopt_geff</code>), 0-dB rejection bandwidth "
        "(<code>mopt_bw</code>), and DC uncorrected fraction (<code>mopt_dcuncorr</code>).</li>\n"
        "<li><strong>Rotated-basis <code>.inQ</code> CMODES Parseval solver:</strong> When "
        "<code>mlt-cmodes</code> publishes <code>aolN_cmodes_Q</code>, "
        "<code>modalopt_diag_rot.c</code> (<code>mopt_rot_solve_step</code>) solves exact "
        "Parseval-weighted <code>(g_rot, a_rot)</code> across all frequency bins (including low-f "
        "bins) directly in the rotated inner basis and streams them back to <code>mlt-cmodes</code>.</li>\n"
        "</ul>\n"
        # Subsection 5: Decoupled inner mlt-cmodes
        '<h3 id="mlt-cmodes">6.2 Decoupled Inner <code>milk-fpsexec-mlt-cmodes</code> '
        "(H1hp CL-PCA, Bounded Whitening, Dual-Gated AR Notch &amp; 2-Slice Seqlock)</h3>\n"
        "<p>Added in <code>milk-mltools</code> (<code>cmodes_unit.c</code>, <code>cmodes_core.{h,c}</code>, "
        "commit <code>98f8186</code>) and wired into <code>modalfilter.c</code> "
        "(<code>0245eb87</code>), <code>mlt-cmodes</code> runs on <strong>both Stage 1 and Stage 2</strong> "
        "in all 4 <code>DEFAULT</code> presets (<code>M = 128</code> rotated modes, "
        "<code>nbnotch = 16</code>, <code>order = 96</code>, <code>max_notch = 0.15 &mu;m</code>, "
        "<code>cl_hp_hz = 8.0 Hz</code>, <code>vib_snr_db = 6.0 dB</code>, "
        "<code>oos_min = 0.03</code>) without ever disturbing the fixed outer PSOL / Block-EOF basis:</p>\n"
        "<ul>\n"
        "<li><strong><code>H1hp</code> CL-PCA + shrunk PSOL-PCA + bounded noise whitening:</strong> "
        "Applies a 2nd-order Butterworth high-pass filter (<code>cl_hp_hz = 8.0 Hz</code>) to "
        "closed-loop / post-EOF residuals and extracts up to <code>k_cl &le; nbnotch</code> "
        "Marchenko-Pastur-significant coherent vibration patterns. Optionally rotates the exact "
        "orthogonal complement via adaptively diagonal-shrunk PSOL-PCA and applies bounded "
        "relative noise whitening (<code>s_i &isin; [0.5, 2.0]</code> from live <code>wfsRecVar</code> "
        "or HF Welch PSD), with greedy sign/permutation alignment to <code>Q_prev</code> and "
        "hysteresis gating (<code>swap_thresh = 0.08</code>).</li>\n"
        "<li><strong>Dual-gated narrowband <code>AR(P &le; 128)</code> vibration notch:</strong> "
        "Each candidate rotated channel must pass <em>both</em> a local spectral-line excess "
        "threshold (<code>&gt; vib_snr_db = 6.0 dB</code>) <em>and</em> a strictly causal Fold-2 "
        "out-of-sample MSE reduction gate (<code>&ge; oos_gain_min = 0.03</code>). On pure white "
        "noise, <code>alpha_ar = 0</code> identically (exact <code>1.000&times;</code> noise-floor "
        "invariance).</li>\n"
        "<li><strong>Lock-free C11 2-slice SHM seqlock &amp; bumpless swap:</strong> Publishes "
        "<code>[A_in, A_out]</code> into a 2-slice SHM stream (<code>aolN_cmodes_Q</code>) and "
        "<code>[g_rot, a_rot, alpha_ar, flags, w[0..127]]</code> into <code>aolN_cmodes_params</code>. "
        "<code>modalfilter.c</code> validates <code>||A_in A_out &minus; I||_F / &radic;M &lt; 1e-2</code>, "
        "computes <code>T = A_in_new A_out_old</code>, executes bumpless integrator transfer "
        "<code>u_rot_new = T u_rot_old</code>, and re-projects/flushes the entire AR history ring "
        "(<code>H_new[k] = T H_old[k]</code> via <code>cblas_sgemm</code>) in a single RT frame.</li>\n"
        "</ul>\n"
        # Subsection 6: mlt-windlayers wfsmode=2 + autolag
        '<h3 id="mlt-windlayers-v2">6.3 <code>milk-fpsexec-mlt-windlayers</code> '
        "(<code>.wfsmode = 2</code> Deconvolved Pupil Amplitude &amp; Sub-Frame <code>.autolag</code>)</h3>\n"
        "<p>Upgraded in <code>milk-mltools</code> (<code>windlayers_unit.c</code>, "
        "<code>windlayers_core.h</code>, commit <code>7d106cf</code>) and enabled on Stage 1 in "
        "all <code>DEFAULT</code> presets (<code>WINDLAYERS1 = 1</code>):</p>\n"
        "<ul>\n"
        "<li><strong><code>.wfsmode = 2</code> (deconvolved <code>pyWFSfft.outamp</code>):</strong> "
        "Ingests the 2D pupil amplitude map <code>A = A_0 exp(&chi;)</code> published directly by "
        "<code>cacao-fpsexec-pywfsfft</code> (<code>aol1_fft_amp</code>, <code>.solve_amp=ON</code>, "
        "<code>.pub_amp=ON</code>) and squares it internally to <code>I = A&sup2;</code> for exact "
        "<code>dI/I = 2&chi;</code> Rytov altitude calibration&mdash;decoupling scintillation "
        "layer-altitude estimation from nonlinear PyWFS diffraction.</li>\n"
        "<li><strong>Sub-frame cross-spectrum <code>.autolag</code> alignment:</strong> "
        "<code>wl_estimate_klag</code> estimates per-mode cross-spectrum phase lag "
        "(published to <code>.res.klag</code>) gated strictly to moving positive-altitude "
        "scintillation layers, automatically de-rotating both positive integrator lag "
        "(<code>+klag</code>) and negative EOF predictive lead (<code>&minus;klag</code>) across "
        "all wind headings without drifting on ground-layer leakage. The recovered multi-layer "
        "velocity table seeds <code>mkEOFPF</code>'s Fourier physics Gram (<code>n_prior = 1024</code>) "
        "and triggers <code>wl_switch_decay = 0.20</code> on abrupt wind heading shifts.</li>\n"
        "</ul>"
    )


def _render_sec7_setup_workflow(lk: _GuideLinker) -> str:
    return (
        '<h2 id="setup-workflow">7. Step-by-Step Setup &amp; Safe Commissioning Workflow '
        f'{render_section_badges(["calibration", "loop_operation", "analysis"])}</h2>\n'
        "<p>Follow this six-step bring-up sequence whenever deploying the production predictive "
        "control stack on a new AO loop, instrument mode, or simulation bench:</p>\n"
        '<div class="pcg-step-list">'
        '<div class="pcg-step">'
        '<div class="pcg-step-hdr"><span class="guide-num">1</span>'
        "<strong>Validate Baseline Loop, PSOL Observer &amp; Runtime <code>selfRM</code></strong></div>"
        "<p>Close the baseline leaky integrator with <code>.comp.use_recgain=ON</code>, verify "
        "<code>MLAT</code> / <code>testOL</code> latency (&lt; 0.1 fr mismatch), wire realized-OPD "
        "deficit anti-windup (<code>.comp.dmclip.{actstream,defstream,psol_gain}</code>) on plate "
        "DMs, and run open-loop + on-sky <code>selfRM</code> checks. Because "
        "<code>modalfilter .selfRM.zsize</code> is <strong>runtime-writable</strong> "
        "(<code>FPFLAG_WRITERUN</code>, commit <code>4197efe8</code>), open-loop calibration "
        "sweeps can use short depth (<code>zsize = 10</code>, <code>nbsettle = 8</code>) while "
        "on-sky closed-loop <code>selfRM</code> expands seamlessly to <strong><code>26</code> steps "
        "/ <code>30</code> settle</strong> without reallocating the SHM cube.</p>"
        "</div>"
        '<div class="pcg-step">'
        '<div class="pcg-step-hdr"><span class="guide-num">2</span>'
        "<strong>Enable PSOL Double-Buffer Telemetry &amp; Scintillation <code>mlt-windlayers</code></strong></div>"
        f"<p>Set {lk.fps('modalfilter', '.comp.OLmodes')}<code>=ON</code>, "
        f"{lk.fps('modalfilter', '.comp.tbuff')}<code>=ON</code>, and "
        f"{lk.fps('modalfilter', '.comp.tbuffsize')}<code>=256</code>. On Stage 1, enable "
        "<code>pyWFSfft .solve_amp=ON .pub_amp=ON</code> feeding <code>mlt-windlayers</code> "
        "(<code>.wfsmode=2</code>, <code>.autolag=ON</code>) to populate the physics Gram prior.</p>"
        "</div>"
        '<div class="pcg-step">'
        '<div class="pcg-step-hdr"><span class="guide-num">3</span>'
        "<strong>Start Block-EOF(B=32, P=24) in Shadow Mode &amp; Audit OOS Diagnostics</strong></div>"
        f"<p>Start <code>mkEOFPF-N</code> (<code>B=32, P=24, reg_damping=0.04/0.06, zoh_prior=ON</code> "
        "on both stages, <code>zoh_decay=0.60, spec_off_ratio=1.15, maxnorm2=1.5, "
        "cov_halflife=60000/120000, regime_kmax=8</code> + all 4 validity controls ON) + "
        f"<code>applyEOFPF-N</code> while keeping {lk.fps('modalfilter', '.PF.enable')}<code>=OFF</code>. "
        f"Confirm {lk.fps('mkEOFPF', '.out.eof_active')} reaches <code>1 &rarr; 2</code>, "
        f"{lk.fps('mkEOFPF', '.out.var_red_oos_pct')} &gt; +15%, and "
        f"{lk.fps('mkEOFPF', '.out.overfit_ratio')} &isin; <code>1.00&ndash;1.20</code>.</p>"
        "</div>"
        '<div class="pcg-step">'
        '<div class="pcg-step-hdr"><span class="guide-num">4</span>'
        "<strong>Engage Parallel PF (<code>.PF.mode=1</code>), <code>modalopt</code> &amp; Inner <code>mlt-cmodes</code></strong></div>"
        f"<p>Set {lk.fps('modalfilter', '.PF.mode')}<code>=1</code> (parallel residual-integrator), "
        f"{lk.fps('modalfilter', '.PF.enable')}<code>=ON</code>, "
        f"{lk.fps('modalfilter', '.PF.mixcoeff')}<code>=1.0</code>, and start coordinated "
        "<code>modalopt</code> (Fisher-Wiener DC+AC, reading live <code>wfsRecVar</code>) plus "
        "decoupled inner <code>mlt-cmodes</code> on both stages (verify "
        "<code>mfilt .cmodes.orth_err &lt; 1e-3</code> and <code>.PF.timeout_cnt == 0</code>).</p>"
        "</div>"
        '<div class="pcg-step">'
        '<div class="pcg-step-hdr"><span class="guide-num">5</span>'
        "<strong>Layer Cascaded Self-Learning (Shadow &rarr; Live) &amp; Optional Fisher Gate</strong></div>"
        "<p>Route <code>aolN_modevalPF_eof</code> into <code>selflearn-N</code> "
        "(<code>NBmodeMax=128, nl_mode=1, kmax=16</code>, validity controls ON). Start with "
        f"{lk.fps('selflearn', '.shadow')}<code>=ON</code> for 5&ndash;10 s, verify positive OOS "
        "VR, then set <code>shadow=OFF</code>. Optionally enable "
        "<code>mfilt .comp.fgate.enable=ON .comp.fgate.mode=2</code> fed by "
        "<code>pyWFSfft .sens_mode=1</code>.</p>"
        "</div>"
        '<div class="pcg-step">'
        '<div class="pcg-step-hdr"><span class="guide-num">6</span>'
        "<strong>Audit Optimality with <code>modalwhite</code> &amp; Offline <code>mlt-pfvalid</code></strong></div>"
        f"<p>Run {lk.algo('white', 'WHITE', 'analysis')} (<code>cacao-fpsexec-modalwhite</code>; "
        f"see the {lk.report('modalwhite_report', 'Modal Whiteness Technical Report')}) "
        "to confirm <code>alert_flags == 0</code> and recoverable WFE at the noise floor "
        "(<code>2.96 / 1.14 nm</code> on <code>DEFAULT</code>). Periodically run "
        "<code>milk-fpsexec-mlt-pfvalid</code> on recorded PSOL telemetry to verify intrinsic "
        "<code>K*(5%)</code> and descriptor alignment.</p>"
        "</div>"
        "</div>\n"
        "<h3>Verified Command-Line Recipes (<code>cacao-work</code> &amp; Live FPS)</h3>\n"
        "<pre><code>"
        "# 1. Production DEFAULT Stack: Block-EOF(B=32, P=24), ZOH ON both stages, Parallel PF,\n"
        "#    Regime Validity (K=8, all 4 controls ON), modalopt, CMODES both stages, selflearn, windlayers\n"
        "./scripts/run-ao3k-scexao.sh --preset DEFAULT --phys-time 30.0\n"
        "\n"
        "# Equivalent explicit CLI flags (demonstrating valid ON|OFF syntax &amp; first-class --selflearn* flags):\n"
        "./scripts/run-ao3k-scexao.sh --predictive --pf-mode eof --pf-blocksize 32 --pf-order 24 \\\n"
        "    --pf-blend-mode parallel --pf-mix 1.0 --pf-mix2 1.0 --pf-reg 0.04 --pf-reg2 0.06 \\\n"
        "    --pf-maxnorm2 1.5 --pf-zoh-ridge ON --pf-zoh-ridge2 ON \\\n"
        "    --pf-nbtrain1 12000 --pf-nbtrain2 24000 --pf-minsamples1 5000 --pf-minsamples2 10000 \\\n"
        "    --pf-gram-halflife 60000 --pf-gram-halflife2 120000 \\\n"
        "    --pf-regime-kmax 8 --pf-regime-bw 0.09 --pf-regime-rlim 0.10 \\\n"
        "    --pf-regime-act-scale --pf-regime-merge --pf-regime-bw-adapt --pf-regime-metric-adapt \\\n"
        "    --modalopt --cmodes --cmodes-stage2 --windlayers1 \\\n"
        "    --selflearn --selflearn-modes 128 --selflearn-kmax 16 --selflearn-nl-mode 1 \\\n"
        "    --selflearn-bw-adapt --selflearn-merge --selflearn-metric-adapt \\\n"
        "    --modalwhite --phys-time 30.0\n"
        "\n"
        "# 2. Ablation example: disable Stage-2 ZOH ridge (note explicit ON / OFF value arguments!)\n"
        "./scripts/run-ao3k-scexao.sh --preset DEFAULT --pf-zoh-ridge ON --pf-zoh-ridge2 OFF --phys-time 30.0\n"
        "\n"
        "# 3. Live FPS commissioning toggles (zero restart needed on a running CACAO loop)\n"
        "milk-fps-set mfilt-1     .selfRM.zsize 26 .selfRM.nbsettle 30   # runtime-writable on-sky selfRM depth\n"
        "milk-fps-set selflearn-1 .shadow ON                             # observe OOS VR &amp; Stein gates safely\n"
        "milk-fps-set selflearn-1 .shadow OFF .apply_gain 0.5\n"
        "milk-fps-set mfilt-1     .PF.mode 1 .PF.mixcoeff 1.0            # parallel residual-integrator mode\n"
        "milk-fps-set mfilt-1     .comp.fgate.enable ON .comp.fgate.mode 2\n"
        "</code></pre>"
    )


def _render_sec8_presets(lk: _GuideLinker) -> str:
    return (
        '<h2 id="tuning-presets">8. Ready-to-Use Parameter Presets by Observing Regime '
        f'{render_section_badges(["loop_operation"])}</h2>\n'
        "<p>Verified starting configurations matching guide-star flux, wind dynamics, and "
        "hardware constraints:</p>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>Observing Regime</th>"
        "<th>Recommended Stack</th>"
        "<th>Key Starting Parameters</th>"
        "<th>Expected Behavior &amp; Watch-Outs</th>"
        "</tr></thead><tbody>"
        "<tr>"
        "<td><strong>Production ExAO — All 4 Maintained Presets (<code>DEFAULT</code>, <code>DEFAULT-BRIGHT</code>, <code>DEFAULT-SLOW</code>, <code>DEFAULT-BRIGHT-SLOW</code>)</strong></td>"
        f"<td>{lk.algo('eof', 'EOF')} (<code>B=32, P=24</code>) + {lk.algo('selflearn', 'SELFLEARN')} + <code>modalopt</code> + <code>mlt-cmodes</code> + {lk.algo('wind', 'WIND', 'online_calib')}</td>"
        "<td class='wrap-cell'><code>blocksize=32, PForder=24, reg=0.04/0.06, maxnorm2=1.5, "
        "NBtrain=12000/24000, minsamples=5000/10000, cov_halflife=60000/120000, "
        "PF_ZOH_RIDGE=ON, PF_ZOH_RIDGE2=ON, zoh_decay=0.60, spec_off_ratio=1.15, "
        "PF_REGIME_KMAX=8</code> (all 4 validity controls ON, <code>bw=0.09, rlim=0.10</code>), "
        "<code>PF.mode=1 (parallel, PF_MIX=1.0), MODALOPT=1, CMODES</code> both stages, "
        "<code>SELFLEARN=1 (nl=1, kmax=16), WINDLAYERS1=1 (wfsmode=2, autolag=ON), phys_time=30 s</code></td>"
        "<td class='wrap-cell'><strong>54.56% / 64.30% / 58.19% / 68.09%</strong> Vis SR, "
        "<strong>86.85%&ndash;90.71%</strong> NIR SR, <code>8.56e-5 &rarr; 2.96e-5</code> Coro 5&ndash;20, "
        "<code>modalwhite</code> <code>0.74&ndash;3.14 nm</code> Stg1 / <code>0.87&ndash;1.14 nm</code> Stg2.</td>"
        "</tr>"
        "<tr>"
        "<td><strong>Fast Cold-Start / Minimal CPU Budget</strong></td>"
        f"<td>{lk.algo('pf-ar', 'PF/AR')} (<code>AR(16)</code>)</td>"
        "<td class='wrap-cell'><code>PForder=16, NBtrain=2048–4096, minsamples=256, "
        "reg1=1e-4, reg2=1e-2, maxnorm2=1.35, PF.mode=1</code></td>"
        "<td class='wrap-cell'>Locks in 0.25 s, 24–34 &mu;s RT cost. Does not capture cross-mode advection.</td>"
        "</tr>"
        "<tr>"
        "<td><strong>Zero Cross-Mode DC Drift / Severe Slow Petaling</strong></td>"
        f"<td>{lk.algo('eof', 'EOF')} + Unified <code>.diff_basis=ON</code></td>"
        "<td class='wrap-cell'><code>diff_basis=ON</code> (all-mode <code>eofpf_diff_solver.c</code>), "
        "<code>blocksize=32, PForder=24, regime_kmax=8, windlayers1=1</code></td>"
        "<td class='wrap-cell'>Enforces exact <code>cross_DC = 0.0000</code> across all modes via "
        "1D Schur-complement self-DC solves while keeping full regime &amp; windlayers support.</td>"
        "</tr>"
        "<tr>"
        "<td><strong>Faint Star (m &ge; 9–10) Photon/RON-Limited</strong></td>"
        f"<td>Slow WFS (250–500 Hz) + {lk.algo('eof', 'EOF')} + {lk.algo('mrdm', 'MRDM')} + <code>fgate</code></td>"
        "<td class='wrap-cell'><code>wfs1_rate=250 Hz, wfs_dark_adu</code> ON, "
        "<code>mr_enable=ON, mr_vel_reg_mult=3.5, mvalpacer</code>, "
        "<code>comp.fgate.enable=ON (mode=2)</code></td>"
        "<td class='wrap-cell'>Smooth high-rate DM ramps + Bayesian blind-subspace gating. Stay &ge; 250 Hz on 4-spider pupils.</td>"
        "</tr>"
        "<tr>"
        "<td><strong>Unshaped Resonant Plate DM (No Pre-Shaper)</strong></td>"
        f"<td>{lk.algo('eof', 'EOF')} + <code>EOF/FX</code> + {lk.algo('psol', 'PSOL')} MIMO</td>"
        "<td class='wrap-cell'><code>dm_kernel=H_mimo.fits, dynpsol.enable=ON, n_prior=0</code> (keep <code>EOF/WIND</code> OFF)</td>"
        "<td class='wrap-cell'>Convolves EOF regressors through the DM impulse response, cutting ringing <code>Q_vw</code> by 26.4&times;.</td>"
        "</tr>"
        "</tbody></table></div>"
    )


def _render_sec9_troubleshooting(lk: _GuideLinker) -> str:
    return (
        '<h2 id="troubleshooting">9. Live Diagnostics &amp; Troubleshooting Cookbook '
        f'{render_section_badges(["analysis", "loop_operation"])}</h2>\n'
        "<h3>Key Live Health Counters to Monitor</h3>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>Unit &amp; Output</th><th>Healthy Range</th><th>What It Measures</th>"
        "</tr></thead><tbody>"
        f"<tr><td>{lk.fps('mkEOFPF', '.out.eof_active')}</td>"
        '<td><span class="pcg-tag-ok">1 &rarr; 2</span></td>'
        "<td class='wrap-cell'><code>0</code>=warming up, <code>1</code>=diagonal AR bootstrap, <code>2</code>=full cross-mode Block-EOF active.</td></tr>"
        f"<tr><td>{lk.fps('mkEOFPF', '.out.var_red_oos_pct')}</td>"
        '<td><span class="pcg-tag-ok">+15% to +75%</span></td>'
        "<td class='wrap-cell'>Strict out-of-sample lag variance reduction vs. ZOH on each newly arrived buffer <em>before</em> training on it.</td></tr>"
        f"<tr><td>{lk.fps('mkEOFPF', '.out.overfit_ratio')}</td>"
        '<td><span class="pcg-tag-ok">1.00 – 1.20</span></td>'
        "<td class='wrap-cell'>Ratio <code>rms_pred_oos / rms_pred_insample</code>; values <code>&gt; 1.30</code> flag under-regularization or small effective DOF.</td></tr>"
        f"<tr><td>{lk.fps('selflearn', '.out.safety_gate_l0')} / {lk.fps('selflearn', '.out.safety_gate_l1')}</td>"
        '<td><span class="pcg-tag-ok">0.00 (null) or 0.2–0.9</span></td>'
        "<td class='wrap-cell'>Held-out shrinkage safety gates<a href=\"#pc-fn-1\"><sup>[1]</sup></a>; stay at <code>0.00</code> on pure white noise.</td></tr>"
        "<tr><td><code>mfilt .cmodes.orth_err</code> &amp; <code>.swaps</code></td>"
        '<td><span class="pcg-tag-ok">&lt; 1e-4 (0 rejects)</span></td>'
        "<td class='wrap-cell'>Verifies atomic seqlock orthogonality <code>||A_in A_out &minus; I||_F/&radic;M</code> and bumpless CMODES basis swaps.</td></tr>"
        "<tr><td><code>mfilt .comp.fgate.out.w_lo_med</code></td>"
        '<td><span class="pcg-tag-ok">0.95–1.00 (steady)</span></td>'
        "<td class='wrap-cell'>In auto/incremental mode, converges to <code>1.00</code> at steady state and dips selectively during blind-subspace dropouts.</td></tr>"
        f"<tr><td>{lk.fps('modalwhite', '.out.alert_flags')}</td>"
        '<td><span class="pcg-tag-ok">0</span></td>'
        "<td class='wrap-cell'>Controller-agnostic bitmask: <code>1</code>=lag, <code>2</code>=ringing, <code>4</code>=cross-mode residual, <code>8</code>=ZPO fightback.</td></tr>"
        f"<tr><td>{lk.fps('modalfilter', '.PF.timeout_cnt')}</td>"
        '<td><span class="pcg-tag-ok">0</span></td>'
        "<td class='wrap-cell'>Frames where <code>modalfilter</code> timed out waiting for <code>applyEOFPF</code> / <code>selflearn</code>. Must remain 0.</td></tr>"
        "</tbody></table></div>\n"
        "<h3>Symptom &rarr; Root Cause &rarr; Fix Matrix</h3>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>Observed Symptom</th><th>Likely Root Cause</th><th>Concrete Parameter Fix</th>"
        "</tr></thead><tbody>"
        "<tr>"
        '<td><span class="pcg-tag-bad">Overfitting</span><br><code>overfit_ratio &gt; 1.3</code> or <code>var_red_oos_pct &lt; 0</code></td>'
        "<td class='wrap-cell'>Too few effective independent samples (e.g., slow wind) or <code>reg_damping</code> too small for <code>D = P * B</code>.</td>"
        "<td class='wrap-cell'>Raise <code>reg_damping</code> (0.04/0.06 &rarr; 0.08/0.12), verify covariance shrinkage &amp; <code>spec_off_ratio = 1.15</code>, raise <code>cov_halflife</code>, or lower <code>blocksize</code>.</td>"
        "</tr>"
        "<tr>"
        '<td><span class="pcg-tag-bad">Ringing</span><br><code>alert_flags &amp; 2</code>, HF Stage-2 bursts</td>'
        "<td class='wrap-cell'>Regularization too weak on lower-SNR Stage-2 modes, loose <code>maxnorm2</code>, or aggressive <code>modalopt</code> mix ceiling.</td>"
        "<td class='wrap-cell'>Ensure <code>reg2 &ge; 0.06</code>, <code>maxnorm2 &le; 1.5</code>, <code>spec_off_ratio = 1.15</code>, <code>zoh_decay = 0.60</code> (keep <code>zoh_prior = ON</code> with <code>PF.mode = 1</code>), and cap <code>--modalopt-pf-mix-max2 0.75</code>.</td>"
        "</tr>"
        "<tr>"
        '<td><span class="pcg-tag-warn">Cold-Start Petal Slip</span><br>1 &lambda; island jump in first 1–2 s</td>'
        "<td class='wrap-cell'>Bootstrap order too high or <code>minsamples</code> waited in pure integrator mode.</td>"
        "<td class='wrap-cell'>Keep <code>diagorder = 16</code> / <code>diagminsamples = 256</code> and enable <code>WINDLAYERS1 = 1</code> (<code>n_prior = 1024</code>) + Stage-1 pinned petals (<code>--cm-pin-petals</code>).</td>"
        "</tr>"
        "<tr>"
        '<td><span class="pcg-tag-warn">Lag Remains</span><br><code>alert_flags &amp; 1</code>, <code>rho_d_b0 &gt; +0.1</code></td>'
        "<td class='wrap-cell'><code>PFlatency</code> underestimates delay, <code>.comp.use_recgain</code> OFF, or <code>PF.mode = 0</code> convex sag.</td>"
        "<td class='wrap-cell'>Re-check <code>testOL</code> latency; set <code>.comp.use_recgain = ON</code>, <code>.PF.mode = 1</code> (parallel), <code>PF_MIX = 1.0</code>, and <code>PF_ZOH_RIDGE/2 = ON</code>.</td>"
        "</tr>"
        "<tr>"
        '<td><span class="pcg-tag-warn">Regime Anchor Fragmentation</span></td>'
        "<td class='wrap-cell'>Empirical validity controls disabled or isotropic key mis-scaled across wind speeds.</td>"
        "<td class='wrap-cell'>Enable all 4 validity controls (<code>--pf-regime-act-scale --pf-regime-merge --pf-regime-bw-adapt --pf-regime-metric-adapt</code>) and audit <code>K*(5%)</code> with <code>mlt-pfvalid</code>.</td>"
        "</tr>"
        "<tr>"
        '<td><span class="pcg-tag-bad">RT Timeouts</span><br><code>PF.timeout_cnt &gt; 0</code></td>'
        "<td class='wrap-cell'>RT thread contention between <code>pyWFSfft</code>, <code>applyEOFPF</code>, and background solvers.</td>"
        "<td class='wrap-cell'>Pin RT processes to isolated cores (<code>base_cpu = -1</code>), set <code>applyEOFPF.nthreads = 4</code>, and confirm <code>PF.maxwaitus &ge; 2000–3000</code>.</td>"
        "</tr>"
        "</tbody></table></div>"
    )


def _render_sec10_references(lk: _GuideLinker) -> str:
    return (
        '<h2 id="deep-dives">10. Supporting Benchmark Reports, Algorithm Specs &amp; Modular Source Map '
        f'{render_section_badges(["analysis"])}</h2>\n'
        '<div class="subpage-grid">'
        '<a class="subpage-card" href="../algorithms/index.html">'
        "<div><h3>Interactive AO Algorithmic Options Map</h3>"
        "<p>Explore valid combinations, live constraints, and full dependency traces across all "
        "calibration, predictive control, and actuation layers.</p></div>"
        '<span class="subpage-cta">Open Algorithms Matrix &rarr;</span></a>'
        '<a class="subpage-card" href="../reference/index.html">'
        "<div><h3>Full FPS, CLI &amp; Environment Reference</h3>"
        "<p>Search every introspected FPS parameter for <code>mkARPF</code>, <code>mkEOFPF</code>, "
        "<code>selflearn</code>, <code>modalopt</code>, <code>modalfilter</code>, "
        "<code>mlt-cmodes</code>, <code>mlt-pfvalid</code>, and <code>mlt-windlayers</code>.</p></div>"
        '<span class="subpage-cta">Open Options Reference &rarr;</span></a>'
        '<a class="subpage-card" href="../topics/wavefront-control/index.html">'
        "<div><h3>Wavefront Control Topic Hub</h3>"
        "<p>Browse all staged closed-loop simulations comparing all 4 maintained "
        "<code>DEFAULT*</code> presets against legacy baselines.</p></div>"
        '<span class="subpage-cta">Open Topic Hub &rarr;</span></a>'
        '<a class="subpage-card" href="../cal-fft-gn/index.html">'
        "<div><h3>Cal-FFT-GN Nonlinear Fourier PyWFS Guide</h3>"
        "<p>Optical-gain-immune nonlinear 2D-FFT Gauss-Newton PyWFS reconstructor "
        "(<code>cacao-fpsexec-pywfsfft</code>, <code>R_null</code>, <code>lam_null=0.55</code>)&mdash;"
        "now <strong><code>DEFAULT</code> across all 4 maintained presets</strong> "
        "(<code>DEFAULT</code>, <code>DEFAULT-BRIGHT</code>, <code>DEFAULT-SLOW</code>, "
        "<code>DEFAULT-BRIGHT-SLOW</code>) providing unity-gain PSOL, live <code>wfsRecVar</code>, "
        "async Fisher matrices, and <code>outamp</code> to the predictive control stack.</p></div>"
        '<span class="subpage-cta">Open Cal-FFT-GN Guide &rarr;</span></a>'
        "</div>\n"
        "<h3>Related Technical Studies &amp; Modular C11 Source Files (Dec 28 Layout)</h3>\n"
        "<ul>\n"
        f"<li>{lk.report('predictive_control_report', 'Predictive Control Study Report')} &middot; "
        f"{lk.report('control_architecture_synthesis', 'Control Architecture & Benchmark Synthesis')} &middot; "
        f"{lk.report('control_implementation_plan', 'Unified Control Implementation Plan')}</li>\n"
        f"<li><strong>Algorithm Spec Cards:</strong> "
        f"{lk.algo('psol', 'PSOL')} &middot; "
        f"{lk.algo('pf-ar', 'PF/AR')} &middot; "
        f"{lk.algo('eof', 'EOF')} &middot; "
        f"{lk.algo('selflearn', 'SELFLEARN')} &middot; "
        f"{lk.algo('mopt', 'MOPT', 'online_calib')} &middot; "
        f"{lk.algo('mrdm', 'MRDM')} &middot; "
        f"{lk.algo('wind', 'WIND', 'online_calib')} &middot; "
        f"{lk.algo('white', 'WHITE', 'analysis')}</li>\n"
        "<li><strong>Inner loop &amp; coordinated optimizer (<code>cacao/AOloopControl/</code>):</strong> "
        "<code>modalfilter.c</code>, <code>modalfilter_fgate.h</code>, "
        "<code>modalopt.c</code>, <code>modalopt_internal.h</code>, "
        "<code>modalopt_plant.c</code>, <code>modalopt_psd.c</code>, "
        "<code>modalopt_cost.c</code>, <code>modalopt_select.c</code>, "
        "<code>modalopt_diag_rot.c</code>, and <code>modalwhite.c</code>.</li>\n"
        "<li><strong>Predictive control &amp; empirical regime validity (<code>cacao/AOloopControl_PredictiveControl/</code>):</strong> "
        "<code>AOloopControl_PredictiveControl_{mkARPF,applyARPF,mkEOFPF,applyEOFPF,selflearn}.c</code>, "
        "<code>eofpf_internal.h</code>, <code>eofpf_{block_solver,diag_solver,diff_solver,oos,regime_tlm}.c</code>, "
        "<code>eoflin_{phys,gram,gram_adapt,dm_kern}.c</code>, "
        "<code>regime_validity.{h,c}</code>, <code>regime_validity_{nnls,xfer}.c</code>, and "
        "<code>selflearn_{core,cluster,features,rls}.c</code>.</li>\n"
        "<li><strong>Online ML &amp; telemetry units (<code>milk-mltools/mltools/</code>):</strong> "
        "<code>cmodes_unit.c</code>, <code>cmodes_core.{h,c}</code> (<code>milk-fpsexec-mlt-cmodes</code>), "
        "<code>pf_validity_unit.c</code> (<code>milk-fpsexec-mlt-pfvalid</code>), and "
        "<code>windlayers_unit.c</code>, <code>windlayers_core.h</code> (<code>milk-fpsexec-mlt-windlayers</code>).</li>\n"
        "</ul>\n"
        "<h3>Footnotes &amp; Statistical References</h3>\n"
        '<ol class="muted">\n'
        '<li id="pc-fn-1">W. James &amp; C. Stein (1961), <em>"Estimation with quadratic loss,"</em> Proc. 4th Berkeley Symp. Math. Stat. Probab. 1, 361&ndash;379 &mdash; empirical-Bayes shrinkage safety gating in <code>selflearn</code> and radial pooling in <code>modalopt</code>.</li>\n'
        '<li id="pc-fn-2">Y. Freund &amp; R. E. Schapire (1997), <em>"A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting,"</em> J. Comput. Syst. Sci. 55(1), 119&ndash;139 &mdash; online exponential-weight (Hedge) blending across the 4-bandwidth ladder.</li>\n'
        '<li id="pc-fn-3">C. L. Lawson &amp; R. J. Hanson (1974), <em>Solving Least Squares Problems</em>, Prentice-Hall &mdash; active-set non-negative least squares (NNLS) for regime-distance calibration.</li>\n'
        '<li id="pc-fn-4">N. Wiener (1949), <em>Extrapolation, Interpolation, and Smoothing of Stationary Time Series</em>; R. A. Fisher (1922), <em>"On the mathematical foundations of theoretical statistics,"</em> Phil. Trans. R. Soc. A 222, 309&ndash;368 &mdash; SNR-weighted DC+AC cost and optimal linear prediction.</li>\n'
        '<li id="pc-fn-5">A. N. Tikhonov (1963), <em>"Solution of incorrectly formulated problems and the regularization method,"</em> Dokl. Akad. Nauk SSSR 151, 501&ndash;504; A. E. Hoerl &amp; R. W. Kennard (1970), <em>Technometrics</em> 12(1), 55&ndash;67 &mdash; quadratic regularization damping <code>reg_damping</code>.</li>\n'
        '<li id="pc-fn-6">O. Guyon &amp; J. R. Males (2017), <em>"Adaptive Optics Predictive Control with Empirical Orthogonal Functions (EOFs),"</em> arXiv:1707.00570; P. H. S. Torr (1998), <em>"Geometric Motion Segmentation and Model Selection,"</em> Phil. Trans. R. Soc. A 356, 1321&ndash;1340 (GRIC regime clustering).</li>\n'
        "</ol>"
    )


def build_predictive_control_guide_html(
    hierarchy: dict[str, object],
    options_catalog: dict[str, object] | None = None,
) -> str:
    """Render /predictive-control/index.html practical guide covering the full CACAO predictive control stack."""
    lk = _GuideLinker(hierarchy, options_catalog)

    body_html = "\n\n".join(
        [
            _render_hero_and_toc(lk),
            render_predictive_control_playground(),
            _render_sec1_motivation_and_psol(lk),
            _render_sec2_ladder(lk),
            _render_sec3_ar(lk),
            _render_sec4_eof(lk),
            _render_sec5_selflearn(lk),
            _render_sec6_coordinated_stack(lk),
            _render_sec7_setup_workflow(lk),
            _render_sec8_presets(lk),
            _render_sec9_troubleshooting(lk),
            _render_sec10_references(lk),
        ]
    )
    toc_items = extract_toc_items(body_html)

    return render_page_shell(
        title="CACAO Predictive Control Guide (AR, Block-EOF, Self-Learning & modalopt) · cacao-work",
        rel_root="..",
        hierarchy=hierarchy,
        body_html=body_html,
        active_nav="predictive_control",
        active_domain="wavefront-control",
        active_slug="__predictive_control__",
        page_kind="predictive_control",
        breadcrumbs=[
            ("Home", "../index.html"),
            ("Wavefront Control", "../topics/wavefront-control/index.html"),
            ("Predictive Control Guide", None),
        ],
        show_sidebar=True,
        toc_items=toc_items,
        page_scripts=("guide_playgrounds.js",),
        has_mermaid=True,
        footer_right="Practical CACAO Predictive Control Guide · AR(P), Block-EOF, Self-Learning, modalopt & mlt-cmodes",
    )
