#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cal-FFT-GN Nonlinear Fourier-Optics Pyramid WFS Guide (/cal-fft-gn/index.html).

Comprehensive documentation of the calibrated 2D-FFT Gauss-Newton Pyramid WFS
wavefront reconstructor (`cacao-fpsexec-pywfsfft` + `cacao-fpsexec-pywfsfftcal`):
optical physics, Richardson-debiased IV super-Nyquist halo decomposition,
smooth coarse multigrid + Dirichlet coordinate-descent unwrapping + null-space
R_null regularization, bright-regime flux-scale-invariant conditioning, async
live nonlinear Fisher engine, native modal ZPO, joint scintillation amplitude
solving, C11/AVX-512 modular real-time engine, closed-loop validation across all
4 maintained DEFAULT presets, and practical commissioning & parameter tuning.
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
from .interactive_widgets import render_cal_fft_gn_playground
from .shell import render_page_shell


CAL_FFT_GN_VISUAL_FILES: tuple[str, ...] = (
    "cal_fft_gn_optical_gain_vs_mvm.png",
    "cal_fft_gn_reconstruction_gallery.png",
    "cal_fft_gn_multigrid_and_halo.png",
)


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


class _CalFftLinker:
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

    def report(self, slug: str, label: str, subpath: str = "index.html") -> str:
        esc = html.escape(label, quote=False)
        if slug in self.staged_slugs:
            return (
                f'<a href="../{html.escape(slug, quote=True)}/{html.escape(subpath, quote=True)}">'
                f"<strong>{esc}</strong></a>"
            )
        return f"<strong>{esc}</strong>"


def _render_param_rows(
    lk: _CalFftLinker,
    unit: str,
    specs: list[tuple[str, str, str, str, str]],
) -> str:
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


def _render_figure(fname: str, caption: str) -> str:
    f_esc = html.escape(fname, quote=True)
    c_esc = html.escape(caption, quote=False)
    return (
        '<figure class="report-figure">\n'
        f'  <a href="{f_esc}" class="lightbox-trigger" '
        f'data-caption="{html.escape(caption, quote=True)}" target="_blank" rel="noopener">\n'
        f'    <img src="{f_esc}" alt="{c_esc}" loading="lazy">\n'
        "  </a>\n"
        f"  <figcaption>{c_esc}</figcaption>\n"
        "</figure>"
    )


def _render_hero_and_toc(lk: _CalFftLinker) -> str:
    def_href = (
        "../ao3k_scexao_2stage_fourier_rnull_mopt/index.html"
        if "ao3k_scexao_2stage_fourier_rnull_mopt" in lk.staged_slugs
        else "../simulations/index.html"
    )
    bri_href = (
        "../default-bright/index.html"
        if "default-bright" in lk.staged_slugs
        else "../simulations/index.html"
    )
    return (
        '<section class="hero-banner">\n'
        '<div class="badge-row">'
        '<span class="domain-badge domain-wavefront-control">Wavefront Control &amp; Reconstruction</span>'
        '<span class="metric-pill metric-pill-accent">Production DEFAULT Reconstructor</span>'
        '<span class="metric-pill">Cal-FFT-GN &middot; R_null (lam_null=0.55) &middot; cacao-fpsexec-pywfsfft</span>'
        "</div>\n"
        "<h1>Cal-FFT-GN: Calibrated 2D-FFT Gauss-Newton Pyramid WFS Reconstructor</h1>\n"
        "<p>Authoritative technical guide to CACAO's nonlinear Fourier-optics Pyramid Wavefront "
        "Sensor (PyWFS) reconstructor&mdash;now the <strong><code>DEFAULT</code> reconstructor across "
        "all four maintained production presets</strong> (<code>DEFAULT</code>, "
        "<code>DEFAULT-BRIGHT</code>, <code>DEFAULT-SLOW</code>, <code>DEFAULT-BRIGHT-SLOW</code>), "
        "with legacy Linear MVM retained as <code>DEFAULT-MVM</code> (and <code>DEFAULT-F</code> / "
        "<code>DEFAULT-F-NULL</code> as historical development milestones). Running "
        "<code>reg_mode = 1</code> (null-space <code>R_null</code>, <code>lam_null = 0.55</code>), "
        "Cold TURBO (<code>hotstart = 0</code>), and <code>flux_conserve = 1</code>, "
        "<code>cacao-fpsexec-pywfsfft</code> inverts the calibrated diffractive forward model "
        "with bright-regime flux-scale-invariant conditioning, smooth coarse multigrid "
        "preconditioning, Dirichlet coordinate-descent 2&pi; unwrapping, Richardson-debiased "
        "instrumental-variable (IV) halo tracking, optional async live nonlinear Fisher matrices "
        "feeding <code>mfilt .comp.fgate.*</code>, native modal ZPO, and joint scintillation "
        "amplitude output for <code>mlt-windlayers</code>.</p>\n"
        '<div class="kpi-grid">'
        + kpi_card("Production Modal Transfer", "recgain = 1.000", "Exact unity H_reg on both stages (2301 / 1281 dm-fourier)")
        + kpi_card("Vis SR (4 DEFAULT Presets)", "54.6% – 68.1%", "54.56% / 64.30% / 58.19% / 68.09% (+6.6 pp vs MVM)")
        + kpi_card("Coro Dark Hole (5–20 λ/D)", "8.56e-5 → 2.96e-5", "DEFAULT −19% vs MVM (1.06e-4); Bright-Slow 2.96e-5")
        + kpi_card("C11/AVX-512 R_null Wall", "2.29–2.46 / 1.07–1.42 ms", "Stg1 160² / Stg2 120² Cold TURBO (FP16 tiled, 8T)")
        + "</div>\n"
        '<div class="hero-actions">'
        f'<a class="btn" href="{def_href}">Inspect DEFAULT Run &rarr;</a>'
        f'<a class="btn btn-secondary" href="{bri_href}">Inspect DEFAULT-BRIGHT</a>'
        '<a class="btn btn-secondary" href="#rnull-regularization">R_null, Fisher &amp; Physics Upgrades</a>'
        '<a class="btn btn-secondary" href="#c-avx512-unit">Modular C11 Engine &amp; FPS Reference</a>'
        '<a class="btn btn-secondary" href="#commissioning">Running &amp; Tuning</a>'
        '<a class="btn btn-secondary" href="../predictive-control/index.html">Predictive Control Guide</a>'
        "</div>\n"
        "</section>\n"
        '<nav class="toc-bar" aria-label="Quick section jump">'
        '<span class="toc-label">Jump to:</span>'
        '<a class="toc-chip" href="#motivation">1. Why Cal-FFT-GN?</a>'
        '<a class="toc-chip" href="#forward-model">2. Forward Model &amp; IV Halo</a>'
        '<a class="toc-chip" href="#multigrid-solver">3. Multigrid, Unwrap, R_null &amp; Fisher</a>'
        '<a class="toc-chip" href="#calibration">4. C11 Calibration (pyWFSfftcal)</a>'
        '<a class="toc-chip" href="#c-avx512-unit">5. Modular C11/AVX-512 &amp; FPS</a>'
        '<a class="toc-chip" href="#eof-petal-synergy">6. EOF, ZPO &amp; Windlayers Synergy</a>'
        '<a class="toc-chip" href="#validation">7. 4-Preset Validation</a>'
        '<a class="toc-chip" href="#commissioning">8. Running &amp; Tuning</a>'
        '<a class="toc-chip" href="#references">9. Live Reports &amp; Sources</a>'
        "</nav>"
    )


def _render_sec1_motivation(lk: _CalFftLinker) -> str:
    mermaid_arch = (
        '<div class="mermaid-wrap"><pre class="mermaid">\n'
        "flowchart LR\n"
        '    CAL["C11 Calibration Unit (2.3-11.9 s)<br/>cacao-fpsexec-pywfsfftcal<br/>'
        'H_pyr, pg, I_inc, BFS islands, p2m/m2p,<br/>B_null/Q_dm, mode_fish_blk, dm2m"] -->|"caldir FITS"| ENGINE\n'
        '    WFS["Dark-Sub PyWFS Frame Y<br/>aolN_imWFS0 (160x160 / 120x120)<br/>'
        'Full crop incl. apex & bridges"] --> ENGINE\n'
        '    subgraph ENGINE["cacao-fpsexec-pywfsfft (Modular C11 / AVX-512 + FFTW3F, Dekker Pool)"]\n'
        '      direction TB\n'
        '      C1["1. Bright-Regime Flux Cond. + Coarse GN<br/>lam_c=8.0 smooth precond., causal IV alpha_c"] --> '
        'P1["2. Island-Isolated Prolongation<br/>+ Dirichlet Coord-Descent 2pi Unwrap"]\n'
        '      P1 --> F1["3. Fine Full-Grid R_null GN (lam_null=0.55)<br/>2 GN x 3 CG, Flux-Conserving Poisson-RON W"]\n'
        '      F1 --> A1["4. Richardson-Debiased IV Halo EMA<br/>+ Optional Joint Scintillation chi -> outamp"]\n'
        '      A1 --> M1["5. FP16/BF16 AVX-512 GEMV (p2m @ phi)<br/>- mzpo_gain * inmzpo + Async Fisher Engine"]\n'
        "    end\n"
        '    ENGINE -->|"aolN_modevalWFS + wfsRecGain (1.000)<br/>+ wfsRecVar + wfsSensDiag/Blk"| MFILT["modalfilter PSOL + fgate<br/>'
        '+ Block-EOF(B=32, P=24) + modalopt + CMODES"]\n'
        '    ENGINE -.->|"outamp (A0 exp chi)"| WL["mlt-windlayers (wfsmode=2)<br/>+ autolag -> EOF physics prior"]\n'
        '    MFILT --> DM["DM1 (64x64) / DM2 (50x50)"]\n'
        '    WFS -.->|"aol1/2_imWFS2"| PETAL["petal-1 Unwrapper<br/>+ Stage-2 Vernier + dm01disp07"]\n'
        '    PETAL -->|"dm01disp06/07"| DM\n'
        "</pre></div>"
    )
    return (
        '<h2 id="motivation">1. Why Nonlinear Fourier Reconstruction? Limits of Linear MVM '
        f'{render_section_badges(["loop_operation", "calibration"])}</h2>\n'
        "<p>An unmodulated (<code>0 &lambda;/D</code>) Pyramid Wavefront Sensor achieves the "
        "highest photon sensitivity of any pupil-plane WFS, making it ideal for extreme AO "
        "coronagraphy on bright and faint targets alike. However, its intensity response is "
        "strongly nonlinear as soon as residual phase exceeds <code>~0.3 rad</code> RMS. "
        "Replacing optical propagation with a flat-wavefront linear control matrix "
        "(<code>wfs2cmodeval</code> MVM, now legacy <code>DEFAULT-MVM</code>) introduces three "
        "coupled failure modes:</p>\n"
        '<div class="pcg-card-grid">\n'
        '  <div class="pcg-card pcg-card-warn">'
        "    <h4>1. Mode- &amp; Seeing-Dependent Optical Gain Collapse</h4>"
        "    <p>Residual turbulence smears the focal-plane PSF off the pyramid apex, shrinking "
        "    the effective sensitivity <code>g_opt(m)</code> differently for low-order vs. "
        "    high-order modes. On Subaru SCExAO Stage 2 (<code>0.75 &mu;m</code>), legacy linear "
        "    <code>DEFAULT-MVM</code> on-sky <code>selfRM</code> collapses to <strong>0.63</strong> "
        "    overall and <strong>0.55</strong> on low-order modes&mdash;requiring continuous "
        "    optical-gain compensation while still leaving mode-dependent gain mismatch.</p>"
        "  </div>\n"
        '  <div class="pcg-card pcg-card-warn">'
        "    <h4>2. Inter-Modal Cross-Talk &amp; Non-Stationary PSOL</h4>"
        "    <p>When a linear reconstructor sees quadratic intensity cross-terms, aberrations on "
        "    one spatial frequency leak into other modes and distort the Pseudo Open-Loop (PSOL) "
        "    stream fed to "
        f"    {lk.algo('eof', 'EOF')}. Every seeing change shifts <code>g_opt</code>, forcing "
        "    the predictive filter to re-learn apparent gain swings instead of pure wind advection.</p>"
        "  </div>\n"
        '  <div class="pcg-card pcg-card-good">'
        "    <h4>3. What Production Cal-FFT-GN Solves Directly</h4>"
        "    <p><strong>Cal-FFT-GN</strong> keeps the exact physical Fourier-optics forward model "
        "    inside the real-time loop. Every frame, it solves the flux-conserving, weighted "
        "    nonlinear least-squares phase retrieval problem over the <em>full</em> detector crop "
        "    under null-space regularization (<code>R_null</code>, <code>lam_null = 0.55</code>), "
        "    tracks the super-Nyquist incoherent halo via Richardson-debiased IV projection, and "
        "    publishes linear, unity-transfer modal coefficients directly to "
        "    <code>aolN_modevalWFS</code> alongside exact Fisher noise variance and optional live "
        "    nonlinear Fisher matrices.</p>"
        "  </div>\n"
        "</div>\n"
        + mermaid_arch
        + '<div class="pcg-callout-good">'
        "<p><strong>Drop-In CACAO Architecture (Default Across All 4 Maintained Presets):</strong> "
        "<code>cacao-fpsexec-pywfsfft</code> reads the dark-subtracted positive WFS stream "
        "(<code>aolN_imWFS0</code>, triggered on <code>aolN_imWFS2</code>) and writes "
        "<code>aolN_modevalWFS</code> plus <code>aolN_wfsRecGain</code>, "
        "<code>aolN_wfsRecVar</code>, optional <code>aolN_wfsSensDiag</code> / "
        "<code>aolN_wfsSensBlk</code>, and <code>aolN_fft_amp</code>. Downstream "
        f"{lk.algo('psol', 'PSOL')}, {lk.algo('eof', 'EOF')}, {lk.algo('selflearn', 'SELFLEARN')}, "
        "<code>modalopt</code>, <code>mlt-cmodes</code>, <code>mlt-windlayers</code>, "
        "Stage-1/2 petaling &amp; Vernier unwrapping, and "
        f"{lk.algo('white', 'WHITE', 'analysis')} operate directly on stationary, optical-gain-"
        "immune modal telemetry.</p></div>"
    )


def _render_sec2_forward_model(lk: _CalFftLinker) -> str:
    return (
        '<h2 id="forward-model">2. Calibrated Forward Optics Model, Bright-Regime Conditioning &amp; '
        f'Richardson-Debiased IV Halo {render_section_badges(["calibration", "loop_operation"])}</h2>\n'
        "<p>On an <code>N &times; N</code> FFT grid (<code>160&times;160</code> for AO3k Stage 1, "
        "<code>120&times;120</code> for SCExAO Stage 2; 2&times; oversampling of the "
        "<code>N/2 &times; N/2</code> pupil box), Cal-FFT-GN models the coherent pupil electric "
        "field (including optional scintillation log-amplitude <code>&chi;</code>) and detector "
        "intensity as:</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Calibrated Coherent + Super-Nyquist Incoherent Halo Forward Model (pywfs_fft_prop.c)</span>'
        "1. Pupil field:          E_p(&phi;, &chi;) = A_pup &middot; exp(&chi; + i &phi;)         [padded into N&times;N grid; &chi;=0 unless solve_amp=ON]\n"
        "2. Pyramid propagation:  E_w(&phi;, &chi;) = F<sup>&minus;1</sup>{ H_pyr &middot; F{ E_p } }         [2D complex FFT &rarr; focal mask &rarr; IFFT]\n"
        "3. Coherent intensity:   I_coh           = p_g &middot; |E_w|&sup2; / T_spill          [flux_conserve=ON divides focal-mask spill (~4%)]\n"
        "4. Halo mixture model:   I_hat(&phi;,&alpha;)    = &Phi; &middot; [ (1 &minus; &alpha;) &middot; I_coh + &alpha; &middot; I_inc ]\n"
        "                         where &Phi; = &Sigma; Y_j (positive total frame flux),  cohSR = 1 &minus; &alpha; &isin; [0.15, 1.0]\n"
        "5. Poisson-RON loss:     L(&phi;)          = &frac12; &Sigma;_j (I_hat_j &minus; Y_j)&sup2; / (max(I_hat_j, 0.25) + &sigma;_ron&sup2;)\n"
        "                                         + &frac12; &lambda;_null &phi;<sup>T</sup> R_null &phi; + &frac12; &phi;<sup>T</sup> R_mod(&Phi;) &phi; + &frac12; &lambda;_L2 ||&phi;||&sup2;"
        "</div>\n"
        "<h3>Why the Full Crop (Including Apex Diamond &amp; Bridges) Is Essential</h3>\n"
        "<p>Traditional linear PyWFS reconstructors often mask out the inter-pupil regions where "
        "diffraction light leaks off the pyramid edges. Cal-FFT-GN intentionally retains the "
        "<strong>entire <code>N &times; N</code> detector frame</strong>&mdash;pupils, central "
        "apex diamond, horizontal/vertical bridges, and outer skirts&mdash;because:</p>\n"
        "<ul>\n"
        "<li><strong>Self-calibrating optical gain constraint:</strong> For an unmodulated PyWFS, "
        "aberrations redistribute energy between the central diffraction diamond/bridges and the "
        "four geometric pupil images. Keeping all pixels lets Gauss-Newton uniquely separate true "
        "phase amplitude from optical-gain attenuation.</li>\n"
        "<li><strong>Super-Nyquist halo identifiability:</strong> Resolved aberrations inside the "
        "<code>N/2</code> Nyquist pupil grid are explained by <code>I_coh(&phi;)</code>, while "
        "unresolved <em>super-Nyquist</em> spatial frequencies scatter light incoherently across "
        "the focal plane and uniformly illuminate the four geometric pupils with template "
        "<code>I_inc</code>. Comparing bridge/diamond contrast against pupil interior flux "
        "uniquely identifies the halo fraction <code>&alpha;</code> on every frame without "
        "external calibration pokes.</li>\n"
        "</ul>\n"
        "<h3>Flux-Scale-Invariant Bright-Regime Conditioning (<code>76a05b8a</code>, <code>pywfs_fft_ctx.c</code>)</h3>\n"
        "<p>Because the PyWFS forward intensity model is strictly homogeneous of degree 1 in total "
        "flux <code>&Phi;</code>, unnormalized high-flux frames (e.g., <code>DEFAULT-BRIGHT</code> "
        "at <code>m = 6</code> with <code>100k&ndash;140k ph/fr</code> or laboratory light sources) "
        "previously amplified the data-fidelity Fisher term relative to fixed priors, degrading "
        "CG conditioning and requiring manual retuning of regularization weights. In "
        "<code>pywfs_fft_ctx.c</code>, once the mean illuminated detector pixel flux "
        "<code>I&#772;_w</code> exceeds the photon-noise-dominated ceiling "
        "<code>I&#772;_cap = 2 &middot; max(1, &sigma;_ron&sup2; + 0.25)</code>, the solver rescales "
        "the packed detector buffers and working flux by "
        "<code>bright_sc = I&#772;_cap / I&#772;_w</code> before running GN/CG:</p>\n"
        "<ul>\n"
        "<li><strong>Identical conditioning across all bright magnitudes:</strong> Pixel "
        "weighting, coarse/fine regularization (<code>lam_null = 0.55</code>), halo "
        "<code>&alpha;</code> estimation, and unwrapping remain strictly flux-scale-invariant from "
        "<code>m = 8</code> through <code>m = 6</code> (<code>DEFAULT-BRIGHT</code>) to arbitrary "
        "lab flux with <strong>zero manual retuning</strong>.</li>\n"
        "<li><strong>Untouched physical noise telemetry:</strong> True physical flux "
        "<code>flux_f</code> and readout noise <code>ron_e</code> remain untouched when computing "
        "live <code>aolN_wfsRecVar</code>, <code>aolN_wfsRecGain</code>, and Fisher streams.</li>\n"
        "</ul>\n"
        '<h3>Noise-Debiased Incoherent Halo Estimator (<code>&alpha;</code>)<a href="#cf-fn-1"><sup>[1]</sup></a> (<code>fdfda22f</code>)</h3>\n'
        "<p>Naively regressing <code>(Y/&Phi; &minus; I_coh(&phi;̂))</code> on "
        "<code>(I_inc &minus; I_coh(&phi;̂))</code> suffers from faint-flux phase-noise overfitting: "
        "photon noise fitted into <code>&phi;̂</code> artificially depresses <code>I_coh(&phi;̂)</code> "
        "in the bridges, biasing <code>&alpha;</code> downward and pinning <code>coh_sr &approx; 1.000</code> "
        "at <code>m = 8</code> (which drove 2nd-order diffraction pre-bias at sharp spider corners). "
        "In <code>pywfs_fft_ctx.c</code> and <code>pywfs_fft_prop.c</code>, "
        "<code>pywfs_level_init</code> precomputes the flat-wavefront reference "
        "<code>I_coh(0)</code> and deterministic IV projector "
        "<code>&Delta;_0 = I_inc &minus; I_coh(0)</code> with fixed weights "
        "<code>w_0 = 1 / (max(&Phi; I_inc, 0.25) + &sigma;_ron&sup2;)</code>. Every 8th valid frame "
        "(<code>&chi;&sup2;_&nu; &lt; 2.0</code>), the engine evaluates two-point "
        "<strong>Richardson extrapolation</strong> from <code>&phi;_t</code> and the temporal "
        "midpoint <code>&phi;_avg = 0.5 (&phi;_t + &phi;_{t-1})</code> (which halves independent "
        "per-frame phase noise variance):</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Deterministic IV Projection &amp; Two-Point Richardson Debiasing (pywfs_fft_prop.c / ctx.c)</span>'
        "IV projections:     D_0 = &lt;w_0 &Delta;_0, &Phi; &Delta;_0&gt;,   "
        "N_t = &lt;w_0 &Delta;_0, &Phi; I_inc &minus; Y&gt; / D_0\n"
        "                    D_1 = &lt;w_0 &Delta;_0, &Phi;(I_inc &minus; I_coh(&phi;_t))&gt; / D_0,   "
        "D_a = &lt;w_0 &Delta;_0, &Phi;(I_inc &minus; I_coh(&phi;_avg))&gt; / D_0\n"
        "Richardson debias:  D_true = clamp( D_a&sup2; / D_1,  D_1,  D_0 )     "
        "[removes O(&sigma;_&phi;&sup2;) overfitting bias]\n"
        "Causal halo EMA:    1 &minus; &alpha;_ema = clamp( EMA(N_t) / EMA(D_true),  0.15,  1.00 )   "
        "[&eta; = alpha_ema = 0.04, gated on &chi;&sup2;_&nu; &lt; 2.0]"
        "</div>\n"
        "<p>With Richardson-debiased IV tracking, <code>DEFAULT</code> at <code>m = 8</code> "
        "recovers realistic coherent Strehl on both stages (<strong><code>0.888</code></strong> "
        "Stage 1 J-band, <strong><code>0.751</code></strong> Stage 2 Vis; rising to "
        "<code>0.924 / 0.799</code> on <code>DEFAULT-BRIGHT</code>) instead of saturating at "
        "<code>1.000</code>, eliminating corner pre-bias while staying immune to single-frame "
        "pokes and transient petal shocks.</p>\n"
        '<div class="pcg-callout-warn">'
        "<p><strong>Propagating Causal <code>&alpha;_cur</code> into the Smooth Coarse Level:</strong> "
        "On Visible Stage 2 (<code>0.75 &mu;m</code>), 20&ndash;35% of the WFS light lives in the "
        "incoherent halo (<code>&alpha; &approx; 0.20&ndash;0.35</code>). Propagating "
        "<code>&alpha;_c = &alpha;_cur</code> into the 2&times;2-binned coarse GN solver prevents "
        "coarse <code>&chi;&sup2;_&nu;</code> inflation and guarantees crisp branch-cut capture on "
        "<code>&minus;2.47 rad</code> (<code>+1 &lambda;_J</code>) Vernier petal steps.</p></div>"
    )


def _render_sec3_multigrid(lk: _CalFftLinker) -> str:
    return (
        '<h2 id="multigrid-solver">3. Multigrid Preconditioner, Smoothness-Minimizing Unwrapping, R_null &amp; '
        f'Live Sensitivity Matrix Engine {render_section_badges(["loop_operation"])}</h2>\n'
        "<p>At every Gauss-Newton outer iteration around current phase estimate <code>&phi;</code>, "
        "Cal-FFT-GN forms the exact Frechet Jacobian <code>J(&phi;)</code> and its Hermitian adjoint "
        "<code>J(&phi;)<sup>T</sup></code> <strong>matrix-free</strong> using two 2D FFT pairs&mdash;"
        "requiring zero explicit Jacobian storage:</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Exact Matrix-Free Jacobian J(&phi;)v and Adjoint J(&phi;)<sup>T</sup>r (2 FFTs Each)</span>'
        "Forward linearization:   J(&phi;) v       = 2 &Phi;(1&minus;&alpha;) &middot; p_g &middot; Re[ conj(E_w) &middot; F<sup>&minus;1</sup>{ H_pyr &middot; F{ i E_p(&phi;) &middot; v } } ]\n"
        "Adjoint (backprop):      J(&phi;)<sup>T</sup> r     = 2 &Phi;(1&minus;&alpha;) &middot; Im[ conj(E_p(&phi;)) &middot; F<sup>&minus;1</sup>{ conj(H_pyr) &middot; F{ p_g &middot; E_w &middot; r } } ]\n"
        "Normal equations (PCG):  [ J<sup>T</sup> W J + &lambda;_null R_null + R_mod(&Phi;) + &lambda;_L2 I ] &delta;&phi;  =  &minus;g(&phi;)\n"
        "Jacobi preconditioner:   D_p            = (2 &Phi;(1&minus;&alpha;)&sup2; / N_pup) &middot; A_p&sup2; + &lambda;_null (R_null)_pp + &lambda;_L2"
        "</div>\n"
        "<h3>Smooth Coarse Preconditioner (<code>lam_c = 8.0</code>), Island Isolation &amp; "
        "Smoothness-Minimizing 2&pi; Phase Unwrapping</h3>\n"
        "<p>Subaru's thick V-shaped spiders divide the pupil into four optically isolated islands "
        "(East, North, West, South) encoded via BFS in bits <code>2..4</code> of "
        "<code>pup_mask_{f,c}.fits</code> (<code>uint8</code>). Three geometric upgrades "
        "(<code>3119f83a</code>, <code>0a834319</code>, <code>fdfda22f</code>) eliminate "
        "cross-spider bias and 2&pi; phase-wrap artifacts:</p>\n"
        "<ul>\n"
        "<li><strong>Smooth coarse multigrid preconditioner (<code>lam_c: 1.5 &rarr; 8.0</code> under <code>R_null</code>, <code>fdfda22f</code>):</strong> "
        "Raising the 2&times;2-binned coarse Laplacian prior to <code>8.0</code> ensures the coarse "
        "grid acts strictly as a smooth low-order multigrid preconditioner instead of aliasing or "
        "wrapping narrow 1&ndash;2 px acute spider corners onto a false <code>&plusmn;2&pi;</code> "
        "branch before prolongation (<code>pywfs_prolong_c2f</code>, strictly intra-island).</li>\n"
        '<li><strong>Smoothness-minimizing 2&pi; phase unwrapping<a href="#cf-fn-2"><sup>[2]</sup></a> (<code>3119f83a</code>, <code>pywfs_fft_solve_lap.c</code>):</strong> '
        "Replaces legacy 1-way BFS unwrapping with iterative intra-island Dirichlet energy "
        "coordinate descent, minimizing <code>&Sigma;_(p~q) (&phi;_p &minus; &phi;_q)&sup2;</code> "
        "over integer <code>2&pi; k_p</code> shifts per pixel while never crossing spider "
        "boundaries&mdash;completely eliminating localized <code>&plusmn;2&pi;</code> blisters on "
        "steep atmospheric gradients.</li>\n"
        "<li><strong>Branch-safe warm-start (<code>pywfs_branch_safe_warmstart</code> in <code>pywfs_fft_rnull.c</code>):</strong> "
        "In RTI warm-start modes (<code>hotstart_mode &gt; 0</code>), applies 2 passes of "
        "intra-island local <code>&plusmn;2&pi;</code> unwrapping plus <code>ws_jacobi</code> "
        "(default <code>2</code>) gentle island-isolated Jacobi steps "
        "<code>&phi; &larr; (I &minus; 0.15 L_island)^k &phi;</code> strictly to the initial guess "
        "<code>&phi;_init</code>&mdash;preventing <code>&plusmn;2&pi;</code> wrap nucleation in "
        "the unregularized DM subspace with zero bias to the objective function.</li>\n"
        "</ul>\n"
        '<h3 id="rnull-regularization">Null-Space Projected Regularization (<code>R_null</code>, '
        "<code>reg_mode = 1</code>, <code>lam_null = 0.55</code>) &amp; Explicit PSFR Contract</h3>\n"
        "<p>Legacy pixel-space Laplacian regularization (<code>reg_mode = 0</code>, used in "
        "historical <code>DEFAULT-F</code>) applies flux-dependent high-order shrinkage "
        "<code>H_reg(k, &Phi;) = I_F / (I_F + &lambda;_lap k&sup4;)</code> that collapses optical "
        "gain on faint stars and hides noise trade-offs from <code>modalfilter</code>. All four "
        "maintained <strong><code>DEFAULT</code> presets run <code>reg_mode = 1</code> "
        "(<code>R_null</code>, <code>lam_null = 0.55</code>, <code>lam_l2 = 0.002</code>, "
        "<code>flux_conserve = 1</code>)</strong>, projecting the intra-island Laplacian strictly "
        "onto the orthogonal complement <code>P_&perp; = I &minus; Q_dm Q_dm<sup>T</sup></code> "
        "of the controlled <code>dm-fourier</code> DM subspace:</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Null-Space Regularizer R_null &amp; Explicit Live Telemetry Streams (pywfs_fft_rnull.c)</span>'
        "Null-space operator:    R_null             = P_perp<sup>T</sup> L_quad P_perp = B_null<sup>T</sup> B_null   (R_null &middot; Q_dm = 0 identically)\n"
        "Live modal gain:        aolN_wfsRecGain[m] = H_reg[m] = F_m / (F_m + &lambda;_mod,m)     (1.0000 identically across all 4 DEFAULT presets)\n"
        "Live Fisher variance:   aolN_wfsRecVar[m]  = &sigma;&sup2;_m(&Phi;, &alpha;) = mode_nvar[m] / (&Phi; (1&minus;&alpha;)&sup2;) &middot; H_reg[m]&sup2;\n"
        "Downstream contracts:   modalfilter (.comp.use_recgain=ON) &middot; modalopt (Fisher-Wiener cost) &middot; mlt.psfrecon (analytical_recvar)"
        "</div>\n"
        "<ul>\n"
        "<li><strong>Zero in-band bias &amp; flux-invariant unity gain:</strong> Every controlled "
        "mode (<code>2,301</code> on Stage 1 including 4 pinned petals; <code>1,281</code> on Stage 2) "
        "has exact unity transfer <code>H_reg = 1.000</code> from <code>m = 6</code> down to faint "
        "targets (<code>R = 9.5&ndash;11</code> where legacy Laplacian collapses by 32&ndash;78%).</li>\n"
        "<li><strong>Clean separation of sensing vs. temporal control:</strong> High-order photon-"
        "noise attenuation lives explicitly in coordinated <code>modalopt</code> + "
        "<code>modalfilter</code> (driven by live <code>wfsRecVar</code>), rather than hidden "
        "inside the WFS reconstructor.</li>\n"
        "<li><strong>FP16-tiled AVX-512 kernel (<code>gemv_prec = 1</code>):</strong> Row-scaled "
        "IEEE FP16 packing of <code>B_null</code> and <code>p2m</code> halves memory bandwidth, "
        "adding only <code>15&ndash;38 &mu;s</code> per CG iteration with <code>&lt;1e-5</code> "
        "symmetry error.</li>\n"
        "</ul>\n"
        '<h3 id="async-fisher-engine">Async Live Nonlinear Wavefront-Sensitivity Engine<a href="#cf-fn-3"><sup>[3]</sup></a> '
        "(<code>pywfs_fft_fisher.{h,c}</code>, <code>pywfs_fft_fisher_prop.c</code>)</h3>\n"
        "<p>Merged in <code>d9b71270</code>, <code>pyWFSfft</code> embeds an asynchronous "
        "unregularized modal sensitivity engine publishing <code>.outsensdiag</code> "
        "(<code>aolN_wfsSensDiag [M&times;1]</code>) and <code>.outsensblk</code> "
        "(<code>aolN_wfsSensBlk [M_lo&times;M_lo]</code>, default <code>M_lo = 64</code>) to drive "
        "the real-time dynamical sensitivity-gate matrix <code>W_k</code> inside "
        "<code>modalfilter .comp.fgate.*</code> (<code>modalfilter_fgate.h</code>):</p>\n"
        "<ul>\n"
        "<li><strong>Three operating modes (<code>.sens_mode</code>):</strong> "
        "<code>0</code> = static flat-WF calibrated <code>mode_fish_m.fits</code> &amp; "
        "<code>mode_fish_blk.fits</code> scaled live by <code>&Phi;(1&minus;&alpha;)&sup2; &eta;_phys</code> "
        "(<code>1&ndash;2 &mu;s</code> RT, zero extra threads); "
        "<code>1</code> = async live nonlinear coarse block (<code>&lt;5 &mu;s</code> RT snapshot "
        "of <code>(&phi;, &chi;, &Phi;, &alpha;, ron_e)</code>, parallel single-core-per-mode "
        "AVX-512 JVP on <code>ctx-&gt;coarse</code> + tiled MT SYRK + <code>.sens_nprobe = 16</code> "
        "fine-grid radial optical-gain probes for <code>m &ge; M_lo</code>); "
        "<code>2</code> = exact fine-grid async live block.</li>\n"
        '<li><strong>Coupled low-order marginal sensitivity (<code>.sens_marginal = ON</code>)<a href="#cf-fn-3"><sup>[3]</sup></a>:</strong> '
        "Uses the calibrated null-space basis <code>B_&perp;</code> and lower-triangular congruence "
        "<code>S_cal = L_marg L_flat<sup>&minus;1</sup></code> (built from "
        "<code>mode_cov_marg_blk.fits</code> in <code>pywfs_fftcal_rnull.c</code>) so marginal "
        "diagonal precision <code>1 / (F_blk<sup>&minus;1</sup>)_mm</code> accounts exactly for "
        "coupled unmodeled modes without requiring fine-grid inversion at every frame.</li>\n"
        "</ul>\n"
        "<h3>Multi-Grid Cold TURBO vs. Hot-Start RTI Modes</h3>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>Solver Mode</th>"
        "<th><code>hotstart_mode</code></th>"
        "<th>Iteration Schedule</th>"
        "<th>Strengths &amp; Tradeoffs</th>"
        "</tr></thead><tbody>"
        "<tr>"
        "<td><strong>Cold TURBO</strong> <span class='pcg-tag-ok'>DEFAULT Presets</span></td>"
        "<td><code>0</code></td>"
        "<td><code>C(2&times;3, &lambda;_c=8.0) &rarr; F(2&times;3, R_null)</code></td>"
        "<td class='wrap-cell'>Stateless fresh solve from <code>&phi;=0</code> every frame. Zero "
        "temporal phase memory, immune to sudden wind gusts, petal wraps, or DM resets; standard "
        "across all 4 maintained <code>DEFAULT*</code> presets.</td>"
        "</tr>"
        "<tr>"
        "<td><strong>PSOL DM / EOF-Guided RTI</strong></td>"
        "<td><code>1</code> / <code>2</code></td>"
        "<td><code>&phi;_0 = &gamma;&phi;_{t-1} + m2p(&Delta;DM [+ &beta;&Delta;PF])</code><br>"
        "Branch-safe unwrap + Fine <code>1&ndash;2&times;3</code> (+ Cold rescue)</td>"
        "<td class='wrap-cell'><strong>~2&times; faster</strong> wall time by propagating the "
        "previous phase forward with lagged DM / EOF deltas and branch-safe warm-start smoothing. "
        "Automatic reduced-<code>&chi;&sup2;</code> fallback calls Cold TURBO on shocks.</td>"
        "</tr>"
        "<tr>"
        "<td><strong>Pure Temporal Warm-Start RTI</strong> (C Default)</td>"
        "<td><code>3</code></td>"
        "<td><code>&phi;_0 = &gamma;&phi;_{t-1}</code> + branch-safe Jacobi<br>"
        "Fine <code>1&times;2..3</code> (+ Cold rescue if <code>&chi;&sup2;_pred &gt; 2.5</code>)</td>"
        "<td class='wrap-cell'>Standalone C default in <code>pyWFSfft.c</code> requiring no "
        "external DM/EOF ring streams; lowest latency for fast hardware loops without DM telemetry.</td>"
        "</tr>"
        "</tbody></table></div>\n"
        + _render_figure(
            "cal_fft_gn_multigrid_and_halo.png",
            "Left (A): Smooth coarse preconditioner (λ_c = 8.0) → fine R_null (λ_null = 0.55) "
            "Cold TURBO convergence on the real DEFAULT t = 3.00 s Stage-2 frame (3:1@3.0 +1λ_J "
            "South-petal step) showing causal halo propagation α_c vs. α_c = 0. Center (B): Live "
            "compiled C11/AVX-512 R_null solve latency across 1–8 threads (Dekker hybrid pool) on "
            "Stage 2 (120×120) and Stage 1 (160×160) for Cold TURBO and Hot-Start RTI. Right (C): "
            "Optical-gain linearity and super-Nyquist halo tracking from 0.05 to 1.75 rad RMS "
            "background turbulence—Linear MVM collapses while Cal-FFT-GN R_null stays flat at unity "
            "and accurately tracks true coherent Strehl (1 − α).",
        )
    )


def _render_sec4_calibration(lk: _CalFftLinker) -> str:
    cal_fps_specs = [
        (".inwfsref", "wfsref.fits", "INIT", "Dark-subtracted flat-WF WFS reference (FITS path or live SHM stream).", "Acquire via <code>cacao-fpsexec-cacaoac-acqWFSlincal</code> / <code>measlinresp</code> or average dark-sub <code>aolN_imWFS0</code> on a flat source."),
        (".indmmodes", "CMmodesDM.fits", "INIT", "DM control modal basis cube <code>[dmx &times; dmy &times; M]</code> (FITS or SHM).", "In production <code>DEFAULT</code>, produced by <code>mkdmmodes</code> (<code>dm-fourier</code> + Stage-1 pinned petals: <code>2301</code> Stg1 / <code>1281</code> Stg2)."),
        (".outcaldir", "./pywfsfft_cal", "INIT", "Output external FITS calibration directory consumed by <code>pyWFSfft</code>.", "Strictly separates all telescope/WFS calibration data from C source code."),
        (".inpup", "", "INIT", "Optional entrance-pupil amplitude FITS/SHM (empty = auto-reconstruct from <code>wfsref</code>).", "Omit on hardware without a pupil camera: flat-WF Gerchberg-Saxton deconvolves <code>wfsref</code> directly into <code>pup_amp_f</code>."),
        (".innomgeom", "", "INIT", "Optional <code>[4&times;4]</code> 4-pupil geometry table from <code>cacao-fpsexec-pywfsgridmatch</code>.", "Seeds initial 4-pupil separation when <code>pup_sep &le; 0</code>."),
        (".inwfsmask", "", "INIT", "Optional active WFS pixel mask (FITS or SHM) for empirical gain calibration.", "Standard CACAO <code>wfsmask.fits</code> from <code>compmaskwfsdm</code>."),
        (".incmwfs", "", "INIT", "Optional empirical modal WFS RM cube <code>CMmodesWFS</code> for gain calibration.", "Compensates broadband/polychromatic small-signal rolloff so <code>selfRM_calib &approx; 1.000</code>."),
        (".lambda_um", "1.00", "INIT", "Effective WFS wavelength [&mu;m] converting DM stroke [&mu;m] to phase [rad].", "Set to band center (e.g. <code>1.22</code> J-band, <code>0.75</code> Vis I-band)."),
        (".pup_sep", "0.0", "INIT", "4-pupil center separation fraction of <code>N</code> (<code>&le; 0</code> = auto-detect &amp; refine).", "Auto-mode refines <code>(sep_x, sep_y)</code> to <code>&lt;0.05 px</code> directly against <code>wfsref</code>."),
        (".dm_diam", "0.95", "INIT", "DM active actuator span across the <code>N/2</code> entrance pupil box.", "AO3k: <code>0.984375</code>; SCExAO: <code>0.9986413</code>."),
        (".if_coupling", "0.15", "INIT", "DM Gaussian actuator influence coupling at 1-pitch neighbor.", "<code>0.0</code> for OPD-preshaped Stage-1 plate DM (Catmull-Rom); <code>0.15</code> for Stage-2 MEMS."),
        (".plate_k2", "0.0", "INIT", "Optional continuous-facesheet membrane stiffness <code>k2</code> (<code>0</code> = MEMS or OPD-preshaped).", "Solved via banded SPD Cholesky (<code>LAPACKE_dpbsv</code>) when <code>&gt; 0</code>."),
        (".plate_k4", "0.0", "INIT", "Optional continuous-facesheet biharmonic bending stiffness <code>k4</code> (<code>0</code> = MEMS or OPD-preshaped).", "Captures 4th-order static plate deflection <code>(I &minus; k2 L + k4 L&sup2;) U_eff = U_dm</code>."),
        (".seg_islands", "ON", "INIT", "Generic 4-neighbor BFS pupil-island segmentation (1..7 arbitrary spider islands).", "Zero hardcoded telescope angles; automatically finds 1, 3, 4 (Subaru V-spider), or 6 (ELT) islands."),
        (".gain_cal", "ON", "INIT", "Empirical small-signal Jacobian gain calibration against <code>.incmwfs</code>.", "Keep ON when <code>CMmodesWFS</code> is available; skipped automatically if empty."),
        (".null_islands", "OFF", "INIT", "Oblique island-piston nulling in <code>p2m</code> (only if DM basis does not already null petals).", "<strong>Keep OFF</strong> on both stages (<code>cacao-fpsexec-pywfsfftcal .null_islands=OFF</code>): Stage 1 pins petals explicitly and Stage 2 already incorporates BFS island nulling."),
        (".sens_blk_nmode", "128", "INIT", "Leading DM modes saved in flat-WF modal sensitivity &amp; marginal covariance blocks (<code>0</code> = off).", "Generates <code>mode_fish_m.fits</code>, <code>mode_fish_blk.fits</code>, and <code>mode_cov_marg_blk.fits</code> for live <code>pyWFSfft</code> sensitivity / <code>fgate</code>."),
        (".out.n_islands", "0", "OUTPUT", "Detected connected pupil islands (<code>1</code> = unsegmented, <code>2..7</code> = spider-segmented).", "Confirms spider topology discovered automatically from pupil amplitude."),
        (".out.flat_corr_f", "0.0", "OUTPUT", "Fine calibrated flat-WF intensity Pearson correlation against <code>wfsref</code>.", "Target <code>&gt; 0.995</code> (AO3k / SCExAO achieves <code>0.99991 / 0.99976</code>)."),
        (".out.cal_sec", "0.0", "OUTPUT", "Calibration wall compute time [s].", "Full <code>R_null</code> + Fisher bundle takes <code>2.3 s</code> (Stg2, 1281 modes) and <code>9.9&ndash;11.9 s</code> (Stg1, 1725&ndash;2301 modes)."),
    ]
    return (
        '<h2 id="calibration">4. Generic C11 Calibration Unit '
        '(<code>cacao-fpsexec-pywfsfftcal</code>) '
        f'{render_section_badges(["calibration"])}</h2>\n'
        "<p>All telescope, pupil, DM, and camera-specific calibration data lives strictly "
        "<strong>outside the C source code</strong> inside an external FITS directory "
        "(<code>caldir</code>). Built by the modular C11 compute unit "
        "<code>cacao-fpsexec-pywfsfftcal</code> (<code>pyWFSfftcal.c</code> + "
        "<code>pywfs_fftcal_{io,optics,dm,rnull}.c</code>), the same pipeline serves circular, "
        "annular, 3-arm, 4-arm Subaru V-spider, or segmented ELT pupils at any even camera size "
        "<code>N</code>&mdash;producing the full <code>R_null</code> spectral regularizer, "
        "flat-WF Fisher blocks, and <code>dm2m</code> modal ZPO projector in <strong>2.3 s</strong> "
        "(Stage 2) and <strong>9.9&ndash;11.9 s</strong> (Stage 1):</p>\n"
        '<div class="pcg-step-list">\n'
        '  <div class="pcg-step">'
        '    <div class="pcg-step-hdr"><span class="guide-num">1</span>'
        "    <strong>Acquire Standard CACAO Calibration Products</strong></div>"
        "    <p>Acquire dark, flat-WF reference (<code>wfsref_full</code> / <code>wfsref</code>), "
        "    and Hadamard/zonal RM via <code>acqWFSlincal</code> / <code>measlinresp</code>; "
        "    compute <code>wfsmask</code>, <code>dmmask</code>, and <code>dm-fourier</code> "
        "    <code>CMmodesDM</code> + <code>CMmodesWFS</code> (<code>2,301</code> Stg1 modes "
        "    including 4 pinned island pistons; <code>1,281</code> Stg2 modes).</p>"
        "  </div>\n"
        '  <div class="pcg-step">'
        '    <div class="pcg-step-hdr"><span class="guide-num">2</span>'
        "    <strong>Pupil Optics, BFS Islands &amp; Halo Template (<code>pywfs_fftcal_optics.c</code>)</strong></div>"
        "    <p>Resamples <code>.inpup</code> (or runs flat-WF Gerchberg-Saxton deconvolution on "
        "    <code>wfsref</code> when omitted), refines 4-pupil separation <code>(sep_x, sep_y)</code> "
        "    to <code>&lt;0.05 px</code>, runs generic 4-neighbor BFS island segmentation "
        "    (bits <code>2..4</code>), fits flat-field pixel gain <code>p_g</code> "
        "    (<code>flat_corr = 0.99991 / 0.99976</code>), and synthesizes Monte Carlo "
        "    super-Nyquist halo templates <code>i_inc_{f,c}</code>.</p>"
        "  </div>\n"
        '  <div class="pcg-step">'
        '    <div class="pcg-step-hdr"><span class="guide-num">3</span>'
        "    <strong>DM Influence, Modal Projectors &amp; Native ZPO (<code>pywfs_fftcal_dm.c</code>)</strong></div>"
        "    <p>Maps <code>CMmodesDM</code> through the 4&times;4 DM stencil (plus optional "
        "    banded SPD Cholesky plate compliance <code>LAPACKE_dpbsv</code>), computes "
        "    <code>p2m</code>, <code>m2p</code>, and the DM-surface-to-mode matrix "
        "    <code>dm2m.fits</code> (used by <code>zpo_m-*</code> for native modal ZPO), and "
        "    applies empirical small-signal Jacobian gain calibration against <code>CMmodesWFS</code>.</p>"
        "  </div>\n"
        '  <div class="pcg-step">'
        '    <div class="pcg-step-hdr"><span class="guide-num">4</span>'
        "    <strong>Null-Space <code>R_null</code> &amp; Flat-WF Fisher Blocks (<code>pywfs_fftcal_rnull.c</code>)</strong></div>"
        "    <p>Orthonormalizes the controlled DM subspace <code>Q_dm</code>, factors the exact "
        "    null-space regularizer <code>R_null = P_&perp;<sup>T</sup> L_quad P_&perp; = B_null<sup>T</sup> B_null</code> "
        "    (<code>rnull_nullity ~ 2e-15</code>, <code>cond(H_dm) = 3.38 / 2.66</code>), and computes "
        "    unit-flux Fisher diagnostics <code>mode_fish_q</code>, <code>mode_nvar_{q,m}</code>, "
        "    <code>mode_fish_m</code>, <code>mode_fish_blk</code>, and exact Schur-complement "
        "    <code>mode_cov_marg_blk.fits</code>.</p>"
        "  </div>\n"
        "</div>\n"
        "<pre><code># Generic CLI invocation for ANY Pyramid WFS system (hardware or simulator):\n"
        "cacao-pyrwfs-fftcal .wfsref=../conf/wfsref_full.fits .dmmodes=../conf/CMmodesDM.fits \\\n"
        "    .outcaldir=../conf/pywfsfft .lambda_um=0.75 .dm_diam=0.9986413 .if_coupling=0.15 \\\n"
        "    .wfsmask=../conf/wfsmask.fits .cmwfs=../conf/CMmodesWFS.fits .null_islands=OFF</code></pre>\n"
        '<div class="pcg-callout-warn">'
        "<p><strong>Stage-2 Petal-Nulling Caveat:</strong> Stage-2 <code>CMmodesDM.fits</code> "
        "already incorporates generic BFS island-piston nulling. Always keep "
        "<code>cacao-fpsexec-pywfsfftcal .null_islands=OFF</code> on Stage 2&mdash;double oblique "
        "nulling amplifies the Stage-2 Vernier projection <code>v2</code> by <code>1.48&times;</code> "
        "on unwrapped residuals, whereas <code>.null_islands=OFF</code> preserves exact Vernier "
        "sensitivity and halves residual Stage-2 petal WFE.</p></div>\n"
        "<h3><code>cacao-fpsexec-pywfsfftcal</code> FPS Parameters</h3>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>FPS Parameter</th>"
        "<th>C Default</th>"
        "<th>Access</th>"
        "<th>Role</th>"
        "<th>Practical Guidance</th>"
        "</tr></thead><tbody>"
        + _render_param_rows(lk, "pyWFSfftcal", cal_fps_specs)
        + "</tbody></table></div>\n"
        "<h3>External Calibration Directory Contract (<code>caldir/</code>)</h3>\n"
        '<div class="table-wrap"><table><thead><tr>'
        "<th>FITS / JSON File</th><th>Shape (Generic / AO3k Stg1 / SCExAO Stg2)</th><th>Contents &amp; Role</th>"
        "</tr></thead><tbody>"
        "<tr><td><code>pup_amp_{f,c}.fits</code></td><td><code>(N/2)&sup2;, (N/4)&sup2;</code> (<code>80&sup2;/40&sup2;</code>, <code>60&sup2;/30&sup2;</code>)</td><td>Anti-aliased or Gerchberg-Saxton empirical pupil amplitude</td></tr>"
        "<tr><td><code>pup_mask_{f,c}.fits</code></td><td><code>uint8</code> (<code>4084</code> / <code>2348</code> active)</td><td>Bit 0 = active phase pixel; bit 1 = interior; bits 2..4 = BFS island ID (<code>0..7</code>)</td></tr>"
        "<tr><td><code>mfoc_{re,im}_{f,c}.fits</code></td><td><code>N&sup2;, (N/2)&sup2;</code> (<code>160&sup2;/80&sup2;</code>, <code>120&sup2;/60&sup2;</code>)</td><td>FFT-ordered subpixel pyramid mask <code>H_pyr</code> (pre-scaled by <code>1/N&sup2;</code> in C)</td></tr>"
        "<tr><td><code>pg_{f,c}.fits</code>, <code>i_inc_{f,c}.fits</code></td><td><code>N&sup2;, (N/2)&sup2;</code></td><td>Unit-flux calibrated pixel gain <code>p_g</code> &amp; super-Nyquist incoherent halo template</td></tr>"
        "<tr><td><code>p2m.fits</code>, <code>m2p.fits</code></td><td><code>[M &times; N_pup]</code> (<code>2301&times;4084</code> / <code>1281&times;2348</code>; <code>2297+4</code> pinned petals Stg1)</td><td>Phase-to-mode projector (<code>&phi;_rad &rarr; modevalWFS</code>) &amp; forward modal synthesis basis</td></tr>"
        "<tr><td><code>dm2m.fits</code></td><td><code>[M &times; dmx&middot;dmy]</code></td><td>DM-surface-to-mode projector feeding native modal ZPO (<code>zpo_m-* &rarr; .inmzpo</code>)</td></tr>"
        "<tr><td><code>b_null.fits</code>, <code>q_dm.fits</code>, <code>rnull_diag.fits</code></td><td><code>[N_pup &times; N_null]</code> (<code>1783</code> / <code>1067</code> null), <code>[N_pup &times; M]</code>, <code>[N_pup]</code></td><td>Orthonormal DM subspace <code>Q_dm</code> &amp; null-space regularizer factor <code>B_null</code> + diagonal for <code>reg_mode=1</code></td></tr>"
        "<tr><td><code>mode_fish_{q,m}.fits</code>, <code>mode_nvar_{q,m}.fits</code></td><td><code>[M]</code> float32</td><td>Unit-flux modal Fisher sensitivity &amp; analytical noise variance feeding <code>wfsRecGain</code>, <code>wfsRecVar</code>, and <code>wfsFishDiag</code></td></tr>"
        "<tr><td><code>mode_fish_blk.fits</code>, <code>mode_cov_marg_blk.fits</code></td><td><code>[M_blk &times; M_blk]</code> (<code>128&sup2;</code>)</td><td>Flat-WF coupled Fisher block &amp; exact Schur-complement marginal covariance for <code>pywfs_fft_fisher</code> &amp; <code>mfilt .comp.fgate</code></td></tr>"
        "<tr><td><code>cal_meta.json</code></td><td>JSON summary</td><td><code>n_islands</code>, <code>pup_sep_{x,y}</code>, <code>flat_corr</code>, <code>cond_h_dm</code>, <code>rnull_nullity</code>, and wall timing (<code>11.9 s / 2.3 s</code>)</td></tr>"
        "</tbody></table></div>"
    )


def _render_sec5_c_engine(lk: _CalFftLinker) -> str:
    fps_specs = [
        (".inwfs", "aol1_imWFS0", "INIT", "Input dark-subtracted positive WFS intensity stream (<code>N&times;N</code>).", "Always feed dark-subtracted positive counts (<code>aolN_imWFS0</code>), never mean-subtracted <code>imWFS2</code>."),
        (".outcoeff", "aol1_modevalWFS", "INIT", "Output modal WFS coefficients (<code>M&times;1</code>) drop-in for <code>mfilt</code>.", "Directly replaces <code>wfs2cmodeval-&lt;N&gt;</code>; zero downstream rewiring required."),
        (".outrecgain", "", "INIT", "Optional live modal reconstructor transfer stream (e.g. <code>aolN_wfsRecGain</code>).", "Set to <code>aolN_wfsRecGain</code> in production; consumed by <code>modalfilter .comp.use_recgain=ON</code>, <code>modalog</code>, and <code>mlt.psfrecon</code> (<code>1.000</code> in pure <code>R_null</code>)."),
        (".outrecvar", "", "INIT", "Optional live single-frame Fisher noise variance stream (e.g. <code>aolN_wfsRecVar</code>).", "Set to <code>aolN_wfsRecVar</code>; drives coordinated <code>modalopt</code> Fisher-Wiener cost and exact <code>mlt.psfrecon</code> denoising."),
        (".outsensdiag", "", "INIT", "Optional unregularized live modal sensitivity diagonal stream (<code>aolN_wfsSensDiag [M&times;1]</code>).", "Wire to <code>mfilt .comp.fgate.insensdiag</code> for dynamical sensitivity gating."),
        (".outsensblk", "", "INIT", "Optional unregularized coupled modal sensitivity block stream (<code>aolN_wfsSensBlk [sens_nmode&sup2;]</code>).", "Wire to <code>mfilt .comp.fgate.insensblk</code> for rotated blind-subspace rejection."),
        (".outphi", "", "INIT", "Optional 2D reconstructed pupil phase stream [rad].", "Enable with <code>.pub_phi=ON</code> for live pupil diagnostics."),
        (".outamp", "", "INIT", "Optional 2D reconstructed pupil beam amplitude stream <code>A_0 exp(&chi;)</code>.", "Wired to <code>aol1_fft_amp</code> with <code>.solve_amp=ON</code> &amp; <code>.pub_amp=ON</code> to feed <code>mlt-windlayers .wfsmode=2</code>."),
        (".inmzpo", "", "INIT", "Optional modal zero-point offset stream (e.g. <code>aol2_mzpo</code>) subtracted from <code>outcoeff</code>.", "Driven by <code>zpo_m-*</code> via <code>dm2m.fits</code> for native modal ZPO without WFS-pixel projection."),
        (".mzpo_gain", "1.0", "LIVE", "Optical-gain scale applied to <code>.inmzpo</code> subtraction.", "Keep near <code>0.96&ndash;1.00</code> under <code>R_null</code> (unity optical gain)."),
        (".caldir", "../conf/pywfsfft", "INIT", "External calibration directory written by <code>cacao-fpsexec-pywfsfftcal</code>.", "Generated via <code>cacao-pyrwfs-fftcal</code> / <code>pyrwfs.fftcal</code>."),
        (".nthreads", "4", "INIT", "Worker threads in the persistent same-CCD hybrid Dekker pool.", "Production <code>DEFAULT</code> presets use <code>8</code> threads for FP16-tiled <code>R_null</code>."),
        (".base_cpu", "-1", "INIT", "Base CPU core for thread pinning (<code>-1</code> = auto per loopindex, <code>-2</code> = off).", "Keep <code>-1</code> so Stage 1 &amp; Stage 2 pin to non-overlapping cores without cross-CCD bounces."),
        (".spin_us", "2000", "LIVE", "Hybrid Dekker worker pool spin window [&mu;s] before <code>pthread_cond_wait</code> sleep (<code>0</code> = immediate sleep).", "Default <code>2000 &mu;s</code> gives zero wake jitter at &ge;500 Hz while releasing CPU cleanly when idle."),
        (".gemv_prec", "1", "LIVE", "<code>p2m</code> &amp; <code>B_null</code> GEMV precision: <code>0</code>=FP32, <code>1</code>=FP16+row-scale (default), <code>2</code>=BF16.", "<code>1</code> (FP16+row-scale) halves memory bandwidth with <code>&lt;1e-5</code> error."),
        (".hotstart_mode", "3", "LIVE", "<code>0</code> = Cold TURBO, <code>1</code> = PSOL DM RTI, <code>2</code> = EOF RTI, <code>3</code> = Pure temporal warm-start.", "C default is <code>3</code>; all 4 <code>DEFAULT</code> presets set <code>0</code> (Cold TURBO) for zero temporal lag bias."),
        (".reg_mode", "1", "LIVE", "Regularizer selector: <code>0</code> = legacy pixel Laplacian, <code>1</code> = null-space <code>R_null</code> (auto fallback if uncalibrated).", "Default <code>1</code> (<code>R_null</code>) gives unity transfer, flux-invariant gain, and exact PSFR noise."),
        (".lam_null", "0.35", "LIVE", "Null-space projected Laplacian weight <code>R_null = P_perp^T L_quad P_perp</code> (<code>reg_mode=1</code>).", "C fallback default is <code>0.35</code>; all 4 production <strong><code>DEFAULT</code> presets use <code>0.55</code></strong> (<code>--fft-lam-null 0.55</code>)."),
        (".lam_lap", "0.50", "LIVE", "Spider-aware pixel Laplacian weight (<code>reg_mode=0</code> only; ignored on fine grid when <code>reg_mode=1</code>).", "Historical <code>DEFAULT-F</code> used <code>2.20</code>; coarse grid under <code>R_null</code> automatically uses smooth <code>lam_c = 8.0</code>."),
        (".lam_l2", "0.01", "LIVE", "Weak L2 phase damping weight (stabilizes edge/piston nullspace).", "Production <code>DEFAULT</code> presets lower this to <code>0.002</code> under <code>R_null</code>."),
        (".faint_noise_max_rad", "0.0", "LIVE", "Optional faint-star modal noise floor [rad RMS] activating explicit <code>R_mod(&Phi;)</code> (<code>0</code> = off).", "Keep <code>0.0</code> for exact unity-gain <code>R_null</code>; set e.g. <code>0.35</code> on ultra-faint targets."),
        (".ws_jacobi", "2", "LIVE", "Branch-safe intra-quadrant Jacobi smoothing passes on warm-start <code>&phi;_init</code>.", "Used when <code>reg_mode=1</code> &amp; <code>hotstart_mode &gt; 0</code>; prevents <code>&plusmn;2&pi;</code> wrap nucleation."),
        (".ws_ema", "0.0", "LIVE", "Optional faint-star warm-start EMA blend weight on <code>&phi;_init</code> (<code>0</code> = off).", "Keep <code>0.0</code> in Cold TURBO; set <code>0.3&ndash;0.5</code> only for faint-star RTI warm starts."),
        (".n_gn_c", "3", "LIVE", "Coarse 2&times;2-binned Gauss-Newton outer iterations (Cold TURBO).", "<code>DEFAULT</code> presets use <code>2</code> coarse GN &times; <code>3</code> CG with smooth <code>lam_c = 8.0</code>."),
        (".n_cg_c", "3", "LIVE", "Coarse preconditioned CG inner iterations per GN step.", "<code>3</code> is the Pareto sweet spot."),
        (".n_gn_f_cold", "2", "LIVE", "Fine full-grid Gauss-Newton iterations after coarse prolongation.", "<code>2</code> iterations reach <code>&chi;&sup2;_&nu; &approx; 0.94&ndash;1.01</code> on <code>DEFAULT</code>."),
        (".n_cg_f_cold", "3", "LIVE", "Fine preconditioned CG inner iterations (Cold TURBO).", "Keep at <code>3</code>."),
        (".n_gn_rti", "1", "LIVE", "Fine Gauss-Newton iterations in Hot-Start RTI mode.", "<code>1&ndash;2</code> GN steps suffice when inter-frame <code>&Delta;&phi; &lt; 0.3 rad</code>."),
        (".n_cg_rti", "2", "LIVE", "Fine preconditioned CG inner iterations in Hot-Start RTI mode.", "Use <code>3</code> (<code>--fft-ncg-rti 3</code>) for clean high-order convergence."),
        (".ron_e", "0.50", "LIVE", "Detector readout noise [e&minus; RMS] in Poisson&ndash;RON Fisher variance.", "Match camera RON (<code>0.5 e&minus;</code> for OCAM2K/CRED1-class detectors)."),
        (".use_alpha", "ON", "LIVE", "Jointly estimate super-Nyquist incoherent halo <code>&alpha;</code> via Richardson-debiased IV.", "<strong>Keep ON</strong> on all on-sky loops; essential for Stage-2 optical-gain immunity and coarse capture."),
        (".flux_conserve", "ON", "LIVE", "Conserve detector flux across finite focal-mask spill (~4% aberrated loss).", "<strong>Keep ON</strong>; prevents aberrated energy loss from biasing <code>&alpha;</code> and optical gain."),
        (".alpha_ema", "0.04", "LIVE", "Causal EMA smoothing rate for Richardson-debiased IV halo <code>&alpha;</code>.", "<code>0.04</code> eliminates poke/photon jitter while tracking regime shifts smoothly."),
        (".chi2_cold_thr", "2.5", "LIVE", "Reduced-<code>&chi;&sup2;_&nu;</code> threshold triggering Cold TURBO rescue in RTI mode.", "C default <code>2.5</code>; set <code>2.0</code> in RTI for aggressive shock rescue."),
        (".pub_phi", "OFF", "LIVE", "Publish full 2D reconstructed pupil phase <code>&phi;̂</code> [rad] to <code>.outphi</code>.", "Enable (<code>--fft-pub-phi</code>) for live pupil diagnostics."),
        (".solve_amp", "OFF", "LIVE", "Jointly solve pupil log-amplitude scintillation <code>&chi;</code> alongside phase.", "Auto-enabled on Stage 1 when <code>--windlayers1</code> is active (feeds <code>mlt-windlayers .wfsmode=2</code>)."),
        (".pub_amp", "OFF", "LIVE", "Publish 2D reconstructed pupil beam amplitude <code>A_0 exp(&chi;)</code> to <code>.outamp</code>.", "Enable alongside <code>.solve_amp=ON</code> for <code>mlt-windlayers .wfsmode=2</code> or PSFR."),
        (".lam_lap_amp", "30.0", "LIVE", "MAP intra-island Laplacian smoothness prior on log-amplitude scintillation <code>&chi;</code>.", "Default <code>30.0</code> suppresses high-k photon noise in deconvolved scintillation maps."),
        (".lam_l2_amp", "8.0", "LIVE", "MAP L2 shrinkage prior on log-amplitude scintillation <code>&chi;</code>.", "Default <code>8.0</code> keeps scintillation bounded at low SNR."),
        (".gamma_amp", "0.95", "LIVE", "Temporal hot-start decay factor applied to previous log-amplitude <code>&chi;_prev</code>.", "Default <code>0.95</code> for smooth scintillation RTI tracking."),
        (".sens_mode", "0", "INIT", "Sensitivity engine mode: <code>0</code>=static flat-WF scaled, <code>1</code>=async live coarse block, <code>2</code>=async live fine block.", "Use <code>1</code> (or <code>2</code>) when driving <code>mfilt .comp.fgate</code> under nonlinear seeing swings."),
        (".sens_marginal", "ON", "INIT", "Marginal modal sensitivity (<code>ON</code> = accounts for unmodeled modes via <code>B_perp+S_cal</code>; <code>OFF</code> = conditional <code>m2p</code>).", "Keep <code>ON</code> for unbiased marginal precision across coupled low-order modes."),
        (".sens_nmode", "64", "INIT", "Coupled leading modes <code>M_lo</code> in <code>.outsensblk</code> (max <code>256</code>).", "<code>64</code> captures low/mid-order nonlinear coupling in ~10&ndash;40 &mu;s <code>fgate</code> update."),
        (".sens_nthreads", "4", "INIT", "Background worker threads for async live sensitivity (<code>sens_mode = 1</code> or <code>2</code>).", "Runs completely off the critical WFS RT path via snapshot handoff."),
        (".sens_base_cpu", "-1", "INIT", "Base CPU core for sensitivity worker pinning (<code>-1</code> = auto offset from RTI, <code>-2</code> = off).", "Keep <code>-1</code> to isolate sensitivity threads from the RTI FFT pool."),
        (".sens_nprobe", "16", "INIT", "Fine-grid radial optical-gain probe modes for <code>m &ge; sens_nmode</code> (<code>0</code> = off).", "Tracks smooth radial nonlinear OG rolloff across high-order modes."),
        (".sens_stride", "1", "LIVE", "Minimum frame stride between async sensitivity snapshot submissions.", "Increase (e.g. <code>2&ndash;4</code>) to reduce background CPU on slow-seeing targets."),
        (".out.chi2", "0.0", "OUTPUT", "Post-solve reduced Poisson&ndash;RON <code>&chi;&sup2;_&nu;</code> (EMA).", "Healthy <code>DEFAULT</code> target: <strong>0.90&ndash;1.05</strong> (at <code>m=6</code> bright-normalized <code>0.17&ndash;0.49</code>)."),
        (".out.coh_sr", "1.0", "OUTPUT", "Noise-debiased coherent Strehl <code>1 &minus; &alpha;</code>.", "Tracks super-Nyquist halo in real time (<code>0.888</code> Stg1 / <code>0.751</code> Stg2 on <code>DEFAULT</code>)."),
        (".out.recgain_med", "1.0", "OUTPUT", "Median live modal reconstructor transfer <code>H_reg</code> across controlled modes.", "Reads <code>1.0000</code> identically across all 4 maintained <code>DEFAULT</code> presets."),
        (".out.scint_rms", "0.0", "OUTPUT", "RMS of reconstructed pupil log-amplitude scintillation <code>&chi;</code> (~0.5&times; intensity scint.).", "Active when <code>.solve_amp=ON</code> (monitors upper-altitude Fresnel scintillation)."),
        (".out.dt_us", "0.0", "OUTPUT", "EMA per-frame wall solve time [&mu;s].", "Monitors real-time compute headroom in <code>milk-fps-info</code> &amp; <code>COMPUTE_REPORT.md</code>."),
        (".out.sens_updates", "0", "OUTPUT", "Async sensitivity block updates completed (plus <code>.out.sens_dt_us</code> &amp; <code>.out.sens_og_med</code>).", "Verifies live sensitivity refresh rate and median nonlinear optical-gain factor."),
    ]
    return (
        '<h2 id="c-avx512-unit">5. Modular C11 / AVX-512 Engine &amp; FPS Parameter Reference '
        f'{render_section_badges(["loop_operation", "runtime"])}</h2>\n'
        "<p>For small-to-medium PyWFS grids (<code>60&sup2;&ndash;160&sup2;</code>), CPU L1/L2-resident "
        "AVX-512 FFTs avoid PCIe host&ndash;device transfer latency and kernel-launch overhead. "
        "Following the Dec 28 modular refactor, <code>cacao-fpsexec-pywfsfft</code> and "
        "<code>cacao-fpsexec-pywfsfftcal</code> live in cleanly factored, zero-allocation C11 "
        "units inside <code>cacao/pyramidWFStools/</code>:</p>\n"
        '<div class="pcg-card-grid">\n'
        '  <div class="pcg-card">'
        "    <h4>SIMD FFTs &amp; Hybrid Dekker Pool</h4>"
        "    <p><code>pywfs_fft_avx512.h</code> provides 16-lane AVX-512 mixed-radix Stockham "
        "    FFTs (<code>N &isin; {48, 60, 64, 80, 96, 120, 128, 160}</code>) with portable "
        "    <code>FFTW3F</code> fallback. <code>pywfs_fft_pool_level.c</code> implements a "
        "    <strong>hybrid spin-before-sleep Dekker worker pool</strong> "
        "    (<code>.spin_us = 2000</code>, ~2 ms busy-spin for zero wake jitter at &ge;500 Hz, "
        "    followed by Dekker-ordered <code>pthread_cond_wait</code> sleep when idle).</p>"
        "  </div>\n"
        '  <div class="pcg-card">'
        "    <h4>Core Solvers &amp; FP16/BF16 GEMV</h4>"
        "    <p><code>pywfs_fft_prop.c</code> (propagation + IV halo), "
        "    <code>pywfs_fft_solve_lap.c</code> (legacy Laplacian + Dirichlet coordinate-descent "
        "    2&pi; unwrapping), <code>pywfs_fft_rnull.c</code> (FP16-tiled <code>R_null</code> "
        "    kernel + <code>pywfs_branch_safe_warmstart</code>), and <code>pywfs_fft_ctx.c</code> "
        "    (bright-regime conditioning, Richardson IV halo EMA, <code>.gemv_prec = 1</code> "
        "    FP16/BF16 modal projection).</p>"
        "  </div>\n"
        '  <div class="pcg-card">'
        "    <h4>Async Fisher &amp; Calibration Units</h4>"
        "    <p><code>pywfs_fft_fisher.{h,c}</code> + <code>pywfs_fft_fisher_prop.c</code> run "
        "    off-path nonlinear Fisher JVPs &amp; Schur marginalization. "
        "    <code>pyWFSfftcal.c</code> + <code>pywfs_fftcal_{io,optics,dm,rnull}.c</code> "
        "    build the complete FITS bundle (including <code>dm2m.fits</code> &amp; "
        "    <code>mode_cov_marg_blk.fits</code>), driven by <code>pyWFSfft.c</code>.</p>"
        "  </div>\n"
        "</div>\n"
        "<h3><code>cacao-fpsexec-pywfsfft</code> FPS Parameters</h3>\n"
        "<p>Every parameter and C default below is verified directly against "
        "<code>cacao/pyramidWFStools/pyWFSfft.c</code> and linked to the "
        "<a href='../reference/index.html'>Options Reference</a>:</p>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>FPS Parameter</th>"
        "<th>C Default</th>"
        "<th>Access</th>"
        "<th>Role</th>"
        "<th>Practical Tuning Guidance</th>"
        "</tr></thead><tbody>"
        + _render_param_rows(lk, "pyWFSfft", fps_specs)
        + "</tbody></table></div>"
    )


def _render_sec6_synergy(lk: _CalFftLinker) -> str:
    return (
        '<h2 id="eof-petal-synergy">6. Closed-Loop Synergy: Predictive EOF, Native Modal ZPO, '
        f'Scintillation Windlayers &amp; Petaling {render_section_badges(["loop_operation", "online_calib"])}</h2>\n'
        "<p>Making <code>R_null</code> Cal-FFT-GN the default reconstructor unlocks tight "
        "cross-unit integration across the entire Subaru AO3k + SCExAO control stack:</p>\n"
        '<div class="pcg-card-grid">\n'
        '  <div class="pcg-card pcg-card-good">'
        "    <h4>1. Unity-Transfer PSOL, Coordinated <code>modalopt</code> &amp; Block-EOF</h4>"
        "    <p>With exact <code>wfsRecGain = 1.000</code> and live analytical "
        "    <code>wfsRecVar</code>, <code>modalfilter</code> (<code>.comp.use_recgain=ON</code>) "
        "    delivers stationary, optical-gain-immune PSOL streams into Block-EOF(B=32, P=24) "
        "    and <code>selflearn</code>, while <code>modalopt</code> solves exact Fisher-Wiener "
        "    DC+AC gains &amp; leaks. <code>modalwhite</code> recoverable WFE drops from "
        "    <strong><code>9.62 / 2.42 nm</code></strong> (<code>DEFAULT-MVM</code>) to "
        "    <strong><code>2.96 / 1.14 nm</code></strong> on <code>DEFAULT</code> "
        "    (and <code>0.74 / 0.87 nm</code> on <code>DEFAULT-BRIGHT-SLOW</code>).</p>"
        "  </div>\n"
        '  <div class="pcg-card">'
        "    <h4>2. Native Modal ZPO &amp; Joint Scintillation <code>outamp</code></h4>"
        "    <p>Instead of pushing Stage-3 LLOWFS zero-point offsets through nonlinear WFS "
        "    pixels, <code>zpo_m-*</code> projects DM ZPO via <code>dm2m.fits</code> directly "
        "    into <code>pyWFSfft .inmzpo</code> (scaled by <code>.mzpo_gain</code>). On Stage 1, "
        "    enabling <code>.solve_amp=ON</code> + <code>.pub_amp=ON</code> publishes deconvolved "
        "    pupil amplitude <code>aol1_fft_amp</code> directly into "
        "    <code>mlt-windlayers .wfsmode=2</code> (squaring to <code>I = A&sup2;</code> for "
        "    exact <code>dI/I = 2&chi;</code> altitude calibration) to seed EOF's physics prior.</p>"
        "  </div>\n"
        '  <div class="pcg-card pcg-card-good">'
        "    <h4>3. Live Fisher Gating &amp; Flawless 2-Stage Petaling</h4>"
        "    <p>Async <code>wfsSensDiag</code>/<code>wfsSensBlk</code> streams feed "
        "    <code>mfilt .comp.fgate.*</code> to suppress transient blind subspaces without "
        "    steady-state double-shrinkage. Meanwhile, smooth coarse preconditioning "
        "    (<code>lam_c = 8.0</code>), Dirichlet coordinate-descent unwrapping, and "
        "    <code>.null_islands=OFF</code> deliver <strong>1 clean jump, 0 rollbacks, 0 aborts</strong> "
        "    on the <code>3:1@3.0</code> petal step across <code>DEFAULT</code>, "
        "    <code>DEFAULT-BRIGHT</code>, and <code>DEFAULT-SLOW</code>.</p>"
        "  </div>\n"
        "</div>"
    )


def _render_sec7_validation(lk: _CalFftLinker) -> str:
    return (
        '<h2 id="validation">7. Quantitative Validation: 4 Maintained <code>DEFAULT</code> Presets '
        f'vs. Legacy Baselines {render_section_badges(["analysis"])}</h2>\n'
        "<p>All staged simulations execute the identical 60-second end-to-end physics "
        "(30 s warmup + 30 s science, <code>0.80&quot;</code> Maunakea 7-layer seeing, "
        "3-regime <code>R0/R1/R2</code> schedule with 0.5 s C<sup>1</sup> cosine ramps, wind gusts, "
        "<code>45 nm</code> vibrations, <code>1000 nm</code> thermal petaling + <code>3:1@3.0</code> "
        "step injection, 5-&lambda; Fourier Rytov scintillation + AO188 ADC, <code>170 &mu;m</code> "
        "IP-S cone FPM + closed-loop Stage-3 LLOWFS, unmodulated <code>0 &lambda;/D</code> PyWFS). "
        "The two tables below report exact staged metrics verified directly from "
        "<code>_work/*/ao3k_scexao_metrics.json</code>.</p>\n"
        "<h3>Production Matrix: All 4 Maintained <code>DEFAULT</code> Presets "
        "(<code>R_null</code>, <code>lam_null = 0.55</code>, <code>2301 / 1281 dm-fourier</code>)</h3>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>30 s Closed-Loop Metric</th>"
        f"<th>{lk.report('ao3k_scexao_2stage_fourier_rnull_mopt', 'DEFAULT')}<br><span class='muted'>m=8, 1.0&times; wind</span></th>"
        f"<th>{lk.report('default-bright', 'DEFAULT-BRIGHT')}<br><span class='muted'>m=6, 1.0&times; wind</span></th>"
        f"<th>{lk.report('default-slow', 'DEFAULT-SLOW')}<br><span class='muted'>m=8, 0.05&times; wind</span></th>"
        f"<th>{lk.report('default-bright-slow', 'DEFAULT-BRIGHT-SLOW')}<br><span class='muted'>m=6, 0.05&times; wind</span></th>"
        "</tr></thead><tbody>"
        "<tr><td><strong>Vis I-Band (0.75 &mu;m) Long-Exp Strehl</strong></td><td><strong><code>54.56%</code></strong></td><td><strong><code>64.30%</code></strong></td><td><strong><code>58.19%</code></strong></td><td><strong><code>68.09%</code></strong></td></tr>"
        "<tr><td>Vis Strehl &mdash; R0 / R1 / R2</td><td><code>53.9% / 42.1% / 67.5%</code></td><td><code>62.8% / 55.0% / 75.0%</code></td><td><code>62.1% / 54.8% / 57.6%</code></td><td><code>70.0% / 67.3% / 67.1%</code></td></tr>"
        "<tr><td><strong>NIR H-Band (1.65 &mu;m) Long-Exp Strehl</strong></td><td><strong><code>86.85%</code></strong></td><td><strong><code>89.56%</code></strong></td><td><strong><code>88.35%</code></strong></td><td><strong><code>90.71%</code></strong></td></tr>"
        "<tr><td><strong>H-Band Coro 5&ndash;20 &lambda;/D (Raw / Planet)</strong></td><td><code>2.79e-5</code> / <strong><code>8.56e-5</code></strong></td><td><code>1.60e-5</code> / <strong><code>4.76e-5</code></strong></td><td><code>2.02e-5</code> / <strong><code>6.11e-5</code></strong></td><td><code>1.01e-5</code> / <strong><code>2.96e-5</code></strong></td></tr>"
        "<tr><td>Coro 5&sigma; Planet Contrast @ 3 / 5 / 10 &lambda;/D</td><td><code>2.93e-4 / 2.99e-4 / 7.45e-5</code></td><td><code>3.45e-4 / 2.73e-4 / 5.12e-5</code></td><td><code>4.08e-4 / 3.32e-4 / 5.96e-5</code></td><td><code>4.57e-4 / 2.88e-4 / 4.82e-5</code></td></tr>"
        "<tr><td>Controlled <code>dm-fourier</code> Modes (Stg1 / Stg2)</td><td><code>2301 / 1281</code></td><td><code>2301 / 1281</code></td><td><code>2301 / 1281</code></td><td><code>2301 / 1281</code></td></tr>"
        "<tr><td>Live Reconstructor Gain <code>recgain_med</code></td><td><code>1.000 / 1.000</code></td><td><code>1.000 / 1.000</code></td><td><code>1.000 / 1.000</code></td><td><code>1.000 / 1.000</code></td></tr>"
        "<tr><td>PyWFS Reduced <code>&chi;&sup2;_&nu;</code> (Stg1 / Stg2)</td><td><code>0.936 / 1.006</code></td><td><code>0.195 / 0.342</code></td><td><code>0.941 / 1.021</code></td><td><code>0.174 / 0.485</code></td></tr>"
        "<tr><td>IV Coherent SR <code>1 &minus; &alpha;</code> (Stg1 / Stg2)</td><td><code>0.888 / 0.751</code></td><td><code>0.924 / 0.799</code></td><td><code>0.885 / 0.737</code></td><td><code>0.924 / 0.782</code></td></tr>"
        "<tr><td><code>pyWFSfft</code> Wall <code>dt_us</code> (Stg1 / Stg2)</td><td><code>2.35 ms / 1.42 ms</code></td><td><code>2.31 ms / 1.14 ms</code></td><td><code>2.46 ms / 1.07 ms</code></td><td><code>2.29 ms / 1.10 ms</code></td></tr>"
        "<tr><td><code>modalwhite</code> Recov WFE (Stg1 / Stg2)</td><td><code>2.96 nm / 1.14 nm</code></td><td><code>3.14 nm / 1.13 nm</code></td><td><code>1.96 nm / 0.89 nm</code></td><td><code>0.74 nm / 0.87 nm</code></td></tr>"
        "<tr><td>Stage-1 Petal-Unwrap (<code>3:1@3.0</code>)</td><td><code>1</code> jump (<code>0</code> rb)</td><td><code>1</code> jump (<code>0</code> rb)</td><td><code>1</code> jump (<code>0</code> rb)</td><td><code>3</code> jumps (<code>1</code> rb)</td></tr>"
        "</tbody></table></div>\n"
        "<h3>Evolution at Nominal <code>m = 8, 1.0&times;</code> Wind: Legacy MVM &rarr; Historical Milestones &rarr; Current <code>DEFAULT</code></h3>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>30 s Closed-Loop Metric (m=8, 1.0&times; Wind)</th>"
        f"<th>{lk.report('ao3k_scexao_2stage_opt_ttm1hz', 'DEFAULT-MVM')}<br><span class='muted'>Legacy Linear MVM</span></th>"
        f"<th>{lk.report('ao3k_scexao_2stage_fourier', 'DEFAULT-F')}<br><span class='muted'>Hist. Pixel Lap</span></th>"
        f"<th>{lk.report('ao3k_scexao_2stage_fourier_rnull', 'DEFAULT-F-NULL')}<br><span class='muted'>Hist. Early R_null</span></th>"
        f"<th>{lk.report('ao3k_scexao_2stage_fourier_rnull_mopt', 'DEFAULT (Current)')}<br><span class='muted'>R_null 0.55 + mopt + CMODES</span></th>"
        "</tr></thead><tbody>"
        "<tr><td><strong>Vis I-Band (0.75 &mu;m) Long-Exp Strehl</strong></td><td><code>47.98%</code></td><td><code>49.65%</code></td><td><code>47.40%</code></td><td><strong><code>54.56%</code></strong> (<span class='pcg-tag-ok'>+6.58 pp vs MVM</span>)</td></tr>"
        "<tr><td>Vis Strehl &mdash; R0 / R1 / R2</td><td><code>47.6 / 36.1 / 60.0%</code></td><td><code>48.5 / 37.2 / 63.1%</code></td><td><code>46.2 / 34.4 / 61.5%</code></td><td><strong><code>53.9 / 42.1 / 67.5%</code></strong></td></tr>"
        "<tr><td><strong>NIR H-Band (1.65 &mu;m) Long-Exp Strehl</strong></td><td><code>84.14%</code></td><td><code>84.55%</code></td><td><code>83.59%</code></td><td><strong><code>86.85%</code></strong> (<span class='pcg-tag-ok'>+2.71 pp vs MVM</span>)</td></tr>"
        "<tr><td><strong>H-Band Coro 5&ndash;20 &lambda;/D Planet Contrast</strong></td><td><code>1.06e-4</code></td><td><code>9.40e-5</code></td><td><code>1.08e-4</code></td><td><strong><code>8.56e-5</code></strong> (<span class='pcg-tag-ok'>&minus;19% vs MVM</span>)</td></tr>"
        "<tr><td>Coro 5&sigma; Planet @ 3 / 5 / 10 &lambda;/D</td><td><code>4.33e-4 / 3.33e-4 / 8.01e-5</code></td><td><code>4.15e-4 / 2.81e-4 / 6.70e-5</code></td><td><code>4.10e-4 / 2.56e-4 / 6.75e-5</code></td><td><strong><code>2.93e-4</code></strong> / <code>2.99e-4</code> / <code>7.45e-5</code></td></tr>"
        "<tr><td>Controlled Modes (Stg1 / Stg2)</td><td><code>1725 / 1036</code> (KL)</td><td><code>1725 / 1037</code> (KL)</td><td><code>1725 / 1037</code> (KL)</td><td><strong><code>2301 / 1281</code></strong> (<code>dm-fourier</code>)</td></tr>"
        "<tr><td>Live Reconstructor Transfer <code>recgain_med</code></td><td>N/A</td><td><code>&lt; 1</code> (flux-dep.)</td><td><code>1.000</code></td><td><strong><code>1.000</code></strong> (flux-invariant)</td></tr>"
        "<tr><td><code>modalwhite</code> Recov WFE (Stg1 / Stg2)</td><td><code>9.62 / 2.42 nm</code></td><td><code>6.72 / 1.94 nm</code></td><td><code>7.74 / 1.68 nm</code></td><td><strong><code>2.96 / 1.14 nm</code></strong> (<span class='pcg-tag-ok'>3.2&times; / 2.1&times; lower</span>)</td></tr>"
        "<tr><td>Stage-1 Petal-Unwrap (<code>3:1@3.0</code>)</td><td><code>4</code> jumps (<code>0</code> rb)</td><td><code>3</code> jumps (<code>0</code> rb)</td><td><code>1</code> jump (<code>0</code> rb)</td><td><strong><code>1</code> jump</strong> (<code>0</code> rb, <code>0</code> aborts)</td></tr>"
        "</tbody></table></div>\n"
        + _render_figure(
            "cal_fft_gn_optical_gain_vs_mvm.png",
            "Head-to-head 30 s closed-loop comparison of legacy DEFAULT-MVM (Linear MVM) vs. "
            "the 4 maintained Cal-FFT-GN R_null DEFAULT presets on identical Subaru AO3k + SCExAO "
            "turbulence: (A, B) Stage-1 and Stage-2 per-mode selfRM on-sky optical gain ratio "
            "across DEFAULT (m=8) and DEFAULT-BRIGHT (m=6) vs. MVM; (C) Vis I-band & NIR H-band "
            "long-exposure Strehl across MVM and all 4 DEFAULT presets; (D) H-band Lyot "
            "coronagraphic planet contrast and 5σ speckle floor from 3 to 25 λ/D.",
        )
        + _render_figure(
            "cal_fft_gn_reconstruction_gallery.png",
            "Live Cal-FFT-GN (R_null, λ_null = 0.55) reconstructions produced by the compiled "
            "modular C11/AVX-512 solver on real DEFAULT closed-loop telemetry frames: Stage-1 "
            "nominal J-band (top), Stage-2 nominal Vis (middle), and Stage-2 during the 3:1@3.0 "
            "(+1λ_J ≡ −2.47 rad) South-petal step (bottom). Whitened Poisson-RON residuals sit at "
            "the photon noise floor with exact unity modal gain (g = 1.00) and sharp V-spider edges.",
        )
    )


def _render_sec8_commissioning(lk: _CalFftLinker) -> str:
    return (
        '<h2 id="commissioning">8. Running the <code>DEFAULT</code> Presets, Tuning &amp; '
        f'Troubleshooting {render_section_badges(["loop_operation", "calibration"])}</h2>\n'
        "<h3>One-Command End-to-End Reproduction</h3>\n"
        "<p>All four maintained production presets run Cal-FFT-GN with <code>R_null</code> "
        "(<code>reg_mode = 1</code>, <code>lam_null = 0.55</code>, Cold TURBO "
        "<code>hotstart = 0</code>, <code>flux_conserve = 1</code>, <code>dm-fourier</code> "
        "basis, coordinated <code>modalopt</code>, and decoupled <code>CMODES</code>) out of the "
        "box:</p>\n"
        "<pre><code>cd /home/guyon/src/cacao-work &amp;&amp; source env.sh\n"
        "# 1. Nominal science baseline (m=8, 1.0x wind, 30 s warmup + 30 s science):\n"
        "./scripts/run-ao3k-scexao.sh --preset DEFAULT --load-rm _work/ao3k_scexao_rm\n\n"
        "# 2. Bright / Slow / Bright-Slow production matrix:\n"
        "./scripts/run-ao3k-scexao.sh --preset DEFAULT-BRIGHT      --load-rm _work/ao3k_scexao_rm\n"
        "./scripts/run-ao3k-scexao.sh --preset DEFAULT-SLOW        --load-rm _work/ao3k_scexao_rm\n"
        "./scripts/run-ao3k-scexao.sh --preset DEFAULT-BRIGHT-SLOW --load-rm _work/ao3k_scexao_rm\n\n"
        "# 3. Legacy Linear MVM baseline comparison:\n"
        "./scripts/run-ao3k-scexao.sh --preset DEFAULT-MVM --load-rm _work/ao3k_scexao_rm</code></pre>\n"
        "<p>Key runner CLI overrides (all indexed in the "
        "<a href='../reference/index.html'>Options Reference</a>):</p>\n"
        "<ul>\n"
        f"<li>{lk.flag('--wfs-recon')} <code>fft|mvm</code> (or per-stage <code>--wfs1-recon</code> / "
        "<code>--wfs2-recon</code>): select Cal-FFT-GN or linear MVM independently per stage.</li>\n"
        f"<li>{lk.flag('--fft-reg-mode')} <code>1|0</code>, {lk.flag('--fft-lam-null')} <code>0.55</code>, "
        f"{lk.flag('--fft-l2')} <code>0.002</code>, {lk.flag('--fft-faint-max')} <code>0.0</code>, "
        f"{lk.flag('--fft-no-flux-cons')}: configure null-space <code>R_null</code> regularization, "
        "optional faint-star modal safety floor, and flux-conserving Fisher weights.</li>\n"
        f"<li>{lk.flag('--fft-hotstart')} <code>0|1|2|3</code>, {lk.flag('--fft-ngn-rti')}, "
        f"{lk.flag('--fft-ncg-rti')}, {lk.flag('--fft-gamma')}, {lk.flag('--fft-eof-beta')}, "
        f"{lk.flag('--fft-chi2-thr')}, {lk.flag('--fft-ws-jacobi')}, {lk.flag('--fft-ws-ema')}: "
        "switch between Cold TURBO (<code>0</code>) and branch-safe Hot-Start RTI modes (<code>1&ndash;3</code>).</li>\n"
        f"<li>{lk.flag('--fft-alpha-ema')} <code>0.04</code>, {lk.flag('--fft-threads')} <code>8</code>, "
        f"{lk.flag('--fft-pub-phi')}, {lk.flag('--fft-solve-amp')}: control Richardson IV halo "
        "smoothing, Dekker pool thread count, 2D phase publishing, and joint scintillation "
        "amplitude output (<code>outamp &rarr; mlt-windlayers .wfsmode=2</code>).</li>\n"
        "</ul>\n"
        "<h3>Observing-Regime Tuning Presets</h3>\n"
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Target / Regime</th>"
        "<th><code>hotstart_mode</code></th>"
        "<th><code>reg_mode</code> / <code>lam_null</code></th>"
        "<th><code>alpha_ema</code></th>"
        "<th>Notes</th>"
        "</tr></thead><tbody>"
        "<tr><td><strong>Nominal &amp; Bright ExAO (<code>m &le; 8</code>, <code>DEFAULT</code> / <code>DEFAULT-BRIGHT</code>)</strong></td><td><code>0</code> (Cold TURBO)</td><td><code>1</code> (<code>R_null</code>) / <code>0.55</code></td><td><code>0.04</code></td><td class='wrap-cell'>Flux-scale-invariant bright-regime conditioning (<code>76a05b8a</code>) keeps <code>lam_null = 0.55</code> optimal from <code>m = 8</code> through <code>m = 6</code> (&gt;140k ph/fr) to lab light sources with <strong>zero manual retuning</strong>.</td></tr>"
        "<tr><td><strong>Quasi-Static / Slow Wind (<code>DEFAULT-SLOW</code> / <code>DEFAULT-BRIGHT-SLOW</code>)</strong></td><td><code>0</code> (Cold TURBO)</td><td><code>1</code> (<code>R_null</code>) / <code>0.55</code></td><td><code>0.04</code></td><td class='wrap-cell'>Identical reconstructor config; unity <code>recgain = 1.000</code> and exact <code>wfsRecVar</code> let <code>modalopt</code> drive <code>68.09%</code> Vis / <code>90.71%</code> NIR SR and <code>2.96e-5</code> dark hole.</td></tr>"
        "<tr><td><strong>Ultra-High-Speed 2 kHz Hardware RTI</strong></td><td><code>1</code>, <code>2</code>, or <code>3</code> (RTI)</td><td><code>1</code> (<code>R_null</code>) / <code>0.55</code></td><td><code>0.04</code></td><td class='wrap-cell'>Branch-safe warm-start (<code>ws_jacobi = 2</code>) with <code>chi2_cold_thr = 2.0&ndash;2.5</code> for automatic Cold TURBO shock rescue at sub-ms latency.</td></tr>"
        "<tr><td><strong>Faint Guide Star (<code>m = 10&ndash;12</code>, &lt;3k ph/fr)</strong></td><td><code>0</code> or <code>1</code></td><td><code>1</code> (<code>R_null</code>) / <code>0.55</code> + <code>faint_noise_max_rad = 0.35</code></td><td><code>0.02</code></td><td class='wrap-cell'>Keeps <code>R_null</code> unbiased while optional proportional modal floor <code>R_mod(&Phi;)</code> caps per-mode noise and publishes exact <code>wfsRecGain</code> &amp; <code>wfsRecVar</code>.</td></tr>"
        "</tbody></table></div>\n"
        "<h3>Diagnostics &amp; Troubleshooting Cookbook</h3>\n"
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Symptom</th><th>Primary Diagnostic</th><th>Root Cause &amp; Fix</th>"
        "</tr></thead><tbody>"
        "<tr><td>Sustained <code>.out.chi2 &gt; 2.0</code> on quiet frames</td><td>Check <code>pyWFSfft.out.chi2</code> &amp; <code>cal_meta.json</code></td><td class='wrap-cell'>Verify <code>flat_corr &gt; 0.999</code>, dark subtraction (<code>aolN_imWFS0</code> positive counts), <code>use_alpha = ON</code>, and <code>flux_conserve = ON</code>.</td></tr>"
        "<tr><td>Stage-2 high-order rolloff or low <code>selfRM</code></td><td>Inspect <code>selfrm_summary_2x4.png</code> &amp; <code>.out.recgain_med</code></td><td class='wrap-cell'>Verify <code>reg_mode = 1</code> (<code>R_null</code>, <code>lam_null = 0.55</code>) is active (<code>recgain_med = 1.000</code>) and <code>b_null.fits</code> exists in <code>caldir</code>; check <code>mfilt .comp.use_recgain=ON</code>.</td></tr>"
        "<tr><td>Stage-2 Vernier sign flip during <code>&plusmn;1 &lambda;_J</code> wrap</td><td>Check <code>petal_ctrl_summary_3x2.png</code></td><td class='wrap-cell'>Ensure causal coarse halo propagation (<code>use_alpha = ON</code>) is active and <code>cacao-fpsexec-pywfsfftcal .null_islands=OFF</code> on Stage 2 (do not double-null petals).</td></tr>"
        "<tr><td>Excessive idle CPU or high wall latency</td><td>Check <code>.out.dt_us</code>, <code>.spin_us</code> &amp; <code>.base_cpu</code></td><td class='wrap-cell'>Keep <code>base_cpu = -1</code> (same-CCD pinning), <code>gemv_prec = 1</code> (FP16), and tune <code>.spin_us</code> (default <code>2000 &mu;s</code> hybrid Dekker sleep; lower on low-rate loops).</td></tr>"
        "</tbody></table></div>"
    )


def _render_sec9_references(lk: _CalFftLinker) -> str:
    def _slug_href(slug: str) -> str:
        return f"../{slug}/index.html" if slug in lk.staged_slugs else "../simulations/index.html"

    return (
        '<h2 id="references">9. Live Simulation Reports, Source Files &amp; Related Guides</h2>\n'
        '<div class="subpage-grid">\n'
        f'<a class="subpage-card" href="{_slug_href("ao3k_scexao_2stage_fourier_rnull_mopt")}">'
        "<div><h3>DEFAULT (m=8, 1.0&times; Wind) Live Report</h3>"
        "<p>Production Cal-FFT-GN <code>R_null</code> (<code>lam_null=0.55</code>) + "
        "<code>dm-fourier</code> + <code>modalopt</code> + <code>CMODES</code>: "
        "<strong>54.56%</strong> Vis SR, <strong>86.85%</strong> NIR SR, <code>8.56e-5</code> Coro 5&ndash;20.</p></div>"
        '<span class="subpage-cta">Open DEFAULT Report &rarr;</span></a>\n'
        f'<a class="subpage-card" href="{_slug_href("default-bright")}">'
        "<div><h3>DEFAULT-BRIGHT (m=6, 1.0&times; Wind) Live Report</h3>"
        "<p>High-flux regime validating bright-regime flux-scale-invariant conditioning: "
        "<strong>64.30%</strong> Vis SR, <strong>89.56%</strong> NIR SR, <code>4.76e-5</code> Coro 5&ndash;20.</p></div>"
        '<span class="subpage-cta">Open DEFAULT-BRIGHT &rarr;</span></a>\n'
        f'<a class="subpage-card" href="{_slug_href("default-slow")}">'
        "<div><h3>DEFAULT-SLOW (m=8, 0.05&times; Wind) Live Report</h3>"
        "<p>Quasi-static photon-noise benchmark (<code>v_eff = 0.49 m/s</code>, <code>tau0 = 69.2 ms</code>): "
        "<strong>58.19%</strong> Vis SR, <strong>88.35%</strong> NIR SR, <code>6.11e-5</code> Coro 5&ndash;20.</p></div>"
        '<span class="subpage-cta">Open DEFAULT-SLOW &rarr;</span></a>\n'
        f'<a class="subpage-card" href="{_slug_href("default-bright-slow")}">'
        "<div><h3>DEFAULT-BRIGHT-SLOW (m=6, 0.05&times; Wind) Live Report</h3>"
        "<p>Ultimate contrast &amp; Strehl ceiling with unity transfer <code>recgain = 1.000</code>: "
        "<strong>68.09%</strong> Vis SR, <strong>90.71%</strong> NIR SR, <code>2.96e-5</code> Coro 5&ndash;20.</p></div>"
        '<span class="subpage-cta">Open DEFAULT-BRIGHT-SLOW &rarr;</span></a>\n'
        f'<a class="subpage-card" href="{_slug_href("ao3k_scexao_2stage_opt_ttm1hz")}">'
        "<div><h3>Legacy DEFAULT-MVM Baseline Report</h3>"
        "<p>Matched 30 s + 30 s linear-MVM baseline (<code>47.98%</code> Vis SR, <code>84.14%</code> "
        "NIR SR, <code>1.06e-4</code> Coro 5&ndash;20) for direct side-by-side comparison.</p></div>"
        '<span class="subpage-cta">Open DEFAULT-MVM Baseline &rarr;</span></a>\n'
        '<a class="subpage-card" href="../predictive-control/index.html">'
        "<div><h3>CACAO Predictive Control Guide</h3>"
        "<p>Manual for PSOL, Block-EOF, empirical regime validity, <code>modalopt</code>, "
        "<code>mlt-cmodes</code>, <code>mlt-windlayers</code>, and Cascaded Self-Learning.</p></div>"
        '<span class="subpage-cta">Open Predictive Control Guide &rarr;</span></a>\n'
        "</div>\n"
        "<h3>Modular C11 Implementation Source Files (Dec 28 Layout)</h3>\n"
        "<ul>\n"
        "<li><strong>Real-time reconstructor &amp; solver units (<code>cacao/pyramidWFStools/</code>):</strong> "
        "<code>pyWFSfft.c</code> (<code>cacao-fpsexec-pywfsfft</code>), "
        "<code>pywfs_fft_core.h</code>, <code>pywfs_fft_internal.h</code>, "
        "<code>pywfs_fft_avx512.h</code>, "
        "<code>pywfs_fft_pool_level.c</code> (hybrid Dekker pool + level init), "
        "<code>pywfs_fft_prop.c</code> (2D FFT propagation + IV halo projection), "
        "<code>pywfs_fft_solve_lap.c</code> (Laplacian solver + Dirichlet coordinate-descent unwrap), "
        "<code>pywfs_fft_rnull.c</code> (FP16-tiled <code>R_null</code> + branch-safe warm-start), and "
        "<code>pywfs_fft_ctx.c</code> (bright-regime conditioning + Richardson IV EMA + frame driver).</li>\n"
        "<li><strong>Async live nonlinear Fisher engine (<code>cacao/pyramidWFStools/</code>):</strong> "
        "<code>pywfs_fft_fisher.h</code>, <code>pywfs_fft_fisher_internal.h</code>, "
        "<code>pywfs_fft_fisher_prop.c</code>, and <code>pywfs_fft_fisher.c</code> "
        "(feeding <code>cacao/AOloopControl/modalfilter_fgate.h</code>).</li>\n"
        "<li><strong>Generic calibration compute unit (<code>cacao/pyramidWFStools/</code>):</strong> "
        "<code>pyWFSfftcal.c</code> (<code>cacao-fpsexec-pywfsfftcal</code>), "
        "<code>pywfs_fftcal_internal.h</code>, <code>pywfs_fftcal_io.c</code>, "
        "<code>pywfs_fftcal_optics.c</code>, <code>pywfs_fftcal_dm.c</code>, "
        "<code>pywfs_fftcal_rnull.c</code>, <code>commands.d/pyrwfs.bash</code>, "
        "<code>scripts/cacao-pyrwfs-{fftcal,fft}</code>, and <code>tests/test_pywfs_fft.py</code>.</li>\n"
        "<li><strong>2-Stage loop integration &amp; figure generation (<code>cacao-work</code>):</strong> "
        "<code>benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk</code>, "
        "<code>benches/ao3k_scexao/sim-ao3k-scexao.milk</code>, "
        "<code>benches/ao3k_scexao/petal_unwrap.calc</code>, and "
        "<code>scripts/build-cal-fft-gn-figures.py</code>.</li>\n"
        "</ul>\n"
        "<h3>Footnotes &amp; References</h3>\n"
        '<ol class="muted">\n'
        '<li id="cf-fn-1">L. F. Richardson (1911), <em>"The approximate arithmetical solution by finite differences of physical problems involving differential equations,"</em> Phil. Trans. R. Soc. A 210, 307&ndash;357 &mdash; two-point Richardson extrapolation combined with deterministic instrumental-variable projection for noise-debiased incoherent halo estimation (<code>&alpha;</code>).</li>\n'
        '<li id="cf-fn-2">D. C. Ghiglia &amp; M. D. Pritt (1998), <em>Two-Dimensional Phase Unwrapping: Theory, Algorithms, and Software</em>, Wiley &mdash; intra-island Dirichlet energy coordinate-descent 2&pi; phase unwrapping.</li>\n'
        '<li id="cf-fn-3">R. A. Fisher (1922), <em>"On the mathematical foundations of theoretical statistics,"</em> Phil. Trans. R. Soc. A 222, 309&ndash;368 &mdash; exact Poisson&ndash;RON Fisher information matrix and Schur-complement marginal sensitivity across coupled modes.</li>\n'
        '<li id="cf-fn-4">R. Ragazzoni (1996), <em>"Pupil plane wavefront sensing with an oscillating prism,"</em> J. Mod. Opt. 43(2), 289&ndash;293; V. Chambouleyron et al. (2020), <em>A&amp;A</em> 644, A6 (Pyramid WFS optical gain and convolutional modeling).</li>\n'
        "</ol>"
    )


def build_cal_fft_gn_guide_html(
    hierarchy: dict[str, object],
    options_catalog: dict[str, object] | None = None,
) -> str:
    """Render /cal-fft-gn/index.html documenting the Cal-FFT-GN Pyramid WFS reconstructor."""
    lk = _CalFftLinker(hierarchy, options_catalog)

    body_html = "\n\n".join(
        [
            _render_hero_and_toc(lk),
            render_cal_fft_gn_playground(),
            _render_sec1_motivation(lk),
            _render_sec2_forward_model(lk),
            _render_sec3_multigrid(lk),
            _render_sec4_calibration(lk),
            _render_sec5_c_engine(lk),
            _render_sec6_synergy(lk),
            _render_sec7_validation(lk),
            _render_sec8_commissioning(lk),
            _render_sec9_references(lk),
        ]
    )
    toc_items = extract_toc_items(body_html)

    return render_page_shell(
        title="Cal-FFT-GN Nonlinear Fourier Pyramid WFS Reconstructor · cacao-work",
        rel_root="..",
        hierarchy=hierarchy,
        body_html=body_html,
        active_nav="cal_fft_gn",
        active_domain="wavefront-control",
        active_slug="__cal_fft_gn__",
        page_kind="cal_fft_gn",
        breadcrumbs=[
            ("Home", "../index.html"),
            ("Wavefront Control", "../topics/wavefront-control/index.html"),
            ("Cal-FFT-GN Guide", None),
        ],
        show_sidebar=True,
        toc_items=toc_items,
        page_scripts=("guide_playgrounds.js",),
        has_mermaid=True,
        footer_right="Cal-FFT-GN Nonlinear 2D-FFT Gauss-Newton PyWFS Reconstructor · cacao-fpsexec-pywfsfft",
    )
