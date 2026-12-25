#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cal-FFT-GN Nonlinear Fourier-Optics Pyramid WFS Guide (/cal-fft-gn/index.html).

Comprehensive documentation of the calibrated 2D-FFT Gauss-Newton Pyramid WFS
wavefront reconstructor (`cacao-fpsexec-pywfsfft` + `calib_pywfs_fft.py`):
optical physics, super-Nyquist incoherent halo decomposition, spider-aware
multi-grid Cold TURBO & Hot-Start RTI solvers, C11/AVX-512 real-time engine,
closed-loop synergy with Block-EOF and petaling control, DEFAULT vs DEFAULT-F
validation, and practical commissioning & parameter tuning.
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
    deff_href = (
        "../ao3k_scexao_2stage_fourier/index.html"
        if "ao3k_scexao_2stage_fourier" in lk.staged_slugs
        else "../simulations/index.html"
    )
    rnull_href = (
        "../ao3k_scexao_2stage_fourier_rnull/index.html"
        if "ao3k_scexao_2stage_fourier_rnull" in lk.staged_slugs
        else "../simulations/index.html"
    )
    return (
        '<section class="hero-banner">\n'
        '<div class="badge-row">'
        '<span class="domain-badge domain-wavefront-control">Wavefront Control &amp; Reconstruction</span>'
        '<span class="metric-pill metric-pill-accent">Algorithm Guide &amp; Reference</span>'
        '<span class="metric-pill">Cal-FFT-GN &middot; cacao-fpsexec-pywfsfft &middot; DEFAULT-F &amp; DEFAULT-F-NULL</span>'
        "</div>\n"
        "<h1>Cal-FFT-GN: Calibrated 2D-FFT Gauss-Newton Pyramid WFS Reconstructor</h1>\n"
        "<p>Complete technical reference for CACAO's nonlinear Fourier-optics Pyramid Wavefront "
        "Sensor (PyWFS) reconstructor&mdash;a drop-in replacement for linear matrix-vector "
        "multiplication (<code>wfs2cmodeval</code>) that directly inverts the calibrated "
        "diffractive forward model with exact Poisson&ndash;RON Fisher weighting, joint "
        "super-Nyquist incoherent halo estimation, quadrant-isolated Subaru V-spider &amp; "
        "null-space (<code>R_null</code>) regularization with explicit "
        "<code>wfsRecGain</code>/<code>wfsRecVar</code> telemetry, and C11/AVX-512 real-time execution.</p>\n"
        '<div class="kpi-grid">'
        + kpi_card("On-Sky Optical Gain", "0.965 / 0.943", "Stg1 / Stg2 selfRM (1.000 flux-invariant with R_null)")
        + kpi_card("Vis Science Strehl", "49.75% Long-Exp", "+1.28% overall · +2.4% in R2 (62.9%)")
        + kpi_card("Coro Dark Hole", "−7.4% / −19%", "5–20 λ/D mean / 15 λ/D vs Linear MVM")
        + kpi_card("AVX-512 Solve Speed", "0.32–1.47 ms", "120×120 & 160×160 C11 zero-alloc engine")
        + "</div>\n"
        '<div class="hero-actions">'
        f'<a class="btn" href="{deff_href}">Inspect DEFAULT-F Run &rarr;</a>'
        f'<a class="btn btn-secondary" href="{rnull_href}">Inspect DEFAULT-F-NULL (R_null) &rarr;</a>'
        '<a class="btn btn-secondary" href="#rnull-regularization">Null-Space R_null &amp; PSFR Telemetry</a>'
        '<a class="btn btn-secondary" href="#c-avx512-unit">FPS Parameters &amp; C11 Engine</a>'
        '<a class="btn btn-secondary" href="#commissioning">Running &amp; Tuning</a>'
        '<a class="btn btn-secondary" href="../predictive-control/index.html">Predictive Control Guide</a>'
        "</div>\n"
        "</section>\n"
        '<nav class="toc-bar" aria-label="Quick section jump">'
        '<span class="toc-label">Jump to:</span>'
        '<a class="toc-chip" href="#motivation">1. Why Cal-FFT-GN?</a>'
        '<a class="toc-chip" href="#forward-model">2. Forward Model &amp; Halo &alpha;</a>'
        '<a class="toc-chip" href="#multigrid-solver">3. Multi-Grid TURBO &amp; R_null</a>'
        '<a class="toc-chip" href="#calibration">4. Offline Calibration</a>'
        '<a class="toc-chip" href="#c-avx512-unit">5. C11/AVX-512 &amp; FPS Reference</a>'
        '<a class="toc-chip" href="#eof-petal-synergy">6. EOF &amp; Petaling Synergy</a>'
        '<a class="toc-chip" href="#validation">7. Validation</a>'
        '<a class="toc-chip" href="#commissioning">8. Running &amp; Tuning</a>'
        '<a class="toc-chip" href="#references">9. Sources &amp; Links</a>'
        "</nav>"
    )


def _render_sec1_motivation(lk: _CalFftLinker) -> str:
    mermaid_arch = (
        '<div class="mermaid-wrap"><pre class="mermaid">\n'
        "flowchart LR\n"
        '    CAL["Generic C Calibration Unit (0.3-2.1 s)<br/>cacao-fpsexec-pywfsfftcal<br/>'
        'Subpixel H, pg, I_inc, BFS islands, p2m/m2p"] -->|"external caldir FITS"| ENGINE\n'
        '    WFS["Dark-Sub PyWFS Frame Y<br/>aolN_imWFS0 (any even N)<br/>'
        'Full crop incl. apex & bridges"] --> ENGINE\n'
        '    subgraph ENGINE["cacao-fpsexec-pywfsfft (C11 / AVX-512 + FFTW3F, zero-alloc)"]\n'
        '      direction TB\n'
        '      C1["1. Coarse 2x2 Binned GN (80/60)<br/>4 GN x 3 CG with causal halo alpha_c"] --> '
        'P1["2. Quadrant-Isolated Prolongation<br/>(no blur across Subaru V-spiders)"]\n'
        '      P1 --> F1["3. Fine Full-Grid GN (160/120)<br/>2 GN x 3 CG, Poisson-RON Fisher W"]\n'
        '      F1 --> A1["4. Causal Halo EMA (alpha_ema=0.04)<br/>chi2-gated cohSR = 1 - alpha"]\n'
        '      A1 --> M1["5. AVX-512 GEMV Projection<br/>modevalWFS = p2m @ phi_hat"]\n'
        "    end\n"
        '    ENGINE -->|"aolN_modevalWFS<br/>(linear, g_opt ~ 0.95)"| MFILT["modalfilter PSOL<br/>'
        '+ Block-EOF(B=32, P=24) + selflearn"]\n'
        '    MFILT --> DM["DM1 (64x64) / DM2 (50x50)"]\n'
        '    WFS -.->|"aol1/2_imWFS2"| PETAL["petal-1 Unwrapper<br/>'
        '+ Stage-2 Vernier + dm01disp07 offload"]\n'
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
        "Replacing the optical propagation with a single flat-wavefront linear control matrix "
        "(<code>wfs2cmodeval</code> MVM) introduces three coupled failure modes:</p>\n"
        '<div class="pcg-card-grid">\n'
        '  <div class="pcg-card pcg-card-warn">'
        "    <h4>1. Mode- &amp; Seeing-Dependent Optical Gain Collapse</h4>"
        "    <p>Residual turbulence smears the focal-plane PSF off the pyramid apex, shrinking "
        "    the effective sensitivity <code>g_opt(m)</code> differently for low-order vs. "
        "    high-order modes. On Subaru SCExAO Stage 2 (<code>0.75 &mu;m</code>), linear MVM "
        "    on-sky <code>selfRM</code> drops to <strong>0.61</strong> overall and "
        "    <strong>0.48</strong> on low-order modes&mdash;requiring constant external optical-gain "
        "    tracking and still leaving mode-dependent gain mismatch.</p>"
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
        "    <h4>3. What Cal-FFT-GN Solves Directly</h4>"
        "    <p><strong>Cal-FFT-GN</strong> keeps the exact physical Fourier-optics forward model "
        "    inside the real-time loop. Every frame, it solves the weighted nonlinear least-squares "
        "    phase retrieval problem using the <em>full</em> detector crop (including the central "
        "    apex diamond and inter-pupil diffraction bridges), jointly tracks the super-Nyquist "
        "    incoherent halo <code>&alpha;</code>, and outputs calibrated, optical-gain-immune "
        "    modal coefficients directly to <code>aolN_modevalWFS</code>.</p>"
        "  </div>\n"
        "</div>\n"
        + mermaid_arch
        + '<div class="pcg-callout-good">'
        "<p><strong>Drop-In CACAO Architecture:</strong> <code>cacao-fpsexec-pywfsfft</code> reads "
        "the exact same dark-subtracted WFS stream (<code>aolN_imWFS0</code>, triggered on "
        "<code>aolN_imWFS2</code>) and writes the exact same modal output stream "
        "(<code>aolN_modevalWFS</code>) as linear MVM. Downstream "
        f"{lk.algo('psol', 'PSOL')}, {lk.algo('eof', 'EOF')}, {lk.algo('selflearn', 'SELFLEARN')}, "
        "Stage-1 passive petal unwrapping, Stage-2 Vernier control, and "
        f"{lk.algo('white', 'WHITE', 'analysis')} work unchanged&mdash;and perform significantly "
        "better because their WFS input is now linear and optical-gain immune.</p></div>"
    )


def _render_sec2_forward_model(lk: _CalFftLinker) -> str:
    return (
        '<h2 id="forward-model">2. Calibrated Forward Optics Model &amp; Super-Nyquist Incoherent Halo '
        f'{render_section_badges(["calibration", "loop_operation"])}</h2>\n'
        "<p>On an <code>N &times; N</code> FFT grid (<code>160&times;160</code> for AO3k Stage 1, "
        "<code>120&times;120</code> for SCExAO Stage 2; 2&times; oversampling of the "
        "<code>N/2 &times; N/2</code> pupil box), Cal-FFT-GN models the coherent pupil electric "
        "field and detector intensity as:</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Calibrated Coherent + Super-Nyquist Incoherent Halo Forward Model</span>'
        "1. Pupil field:          E_p(&phi;)   = A_pup &middot; exp(i &phi;)                      [padded into N&times;N grid]\n"
        "2. Pyramid propagation:  E_w(&phi;)   = F<sup>&minus;1</sup>{ H_pyr &middot; F{ E_p(&phi;) } }          [2D complex FFT &rarr; focal mask &rarr; IFFT]\n"
        "3. Coherent intensity:   I_coh(&phi;) = p_g &middot; |E_w(&phi;)|&sup2;                      [calibrated unit-flux flat-field pixel gain p_g]\n"
        "4. Halo mixture model:   I_hat(&phi;,&alpha;) = &Phi; &middot; [ (1 &minus; &alpha;) &middot; I_coh(&phi;) + &alpha; &middot; I_inc ]\n"
        "                         where &Phi; = &Sigma; Y_j (positive total frame flux),  cohSR = 1 &minus; &alpha; &isin; [0.15, 1.0]\n"
        "5. Poisson-RON loss:     L(&phi;)     = &frac12; &Sigma;_j (I_hat_j(&phi;,&alpha;) &minus; Y_j)&sup2; / (max(I_hat_j, 0.25) + &sigma;_ron&sup2;)\n"
        "                                     + &frac12; &lambda;_lap &middot; &phi;<sup>T</sup> L_quad &phi;  +  &frac12; &lambda;_L2 &middot; ||&phi;||&sup2;"
        "</div>\n"
        "<h3>Why the Full Crop (Including Apex Diamond &amp; Bridges) Is Essential</h3>\n"
        "<p>Traditional linear PyWFS reconstructors often mask out the inter-pupil regions where "
        "diffraction light leaks off the pyramid edges. Cal-FFT-GN intentionally retains the "
        "<strong>entire <code>N &times; N</code> detector frame</strong>&mdash;pupils, central "
        "apex diamond, horizontal/vertical bridges, and outer skirts&mdash;because:</p>\n"
        "<ul>\n"
        "<li><strong>Self-calibrating optical gain constraint:</strong> For an unmodulated PyWFS, "
        "aberrations redistribute energy between the central diffraction diamond/bridges and the "
        "four geometric pupil images (the exact physics behind the <code>&Delta;f_pup</code> Strehl "
        "proxy). Keeping all pixels lets Gauss-Newton uniquely separate true phase amplitude from "
        "optical-gain attenuation.</li>\n"
        "<li><strong>High-frequency halo identifiability:</strong> Resolved aberrations inside the "
        "<code>N/2</code> Nyquist pupil grid are explained by <code>I_coh(&phi;)</code>, while "
        "unresolved <em>super-Nyquist</em> spatial frequencies scatter light incoherently across "
        "the focal plane and uniformly illuminate the four geometric pupils with template "
        "<code>I_inc</code> (the 4-pupil geometric-optics limit). Comparing bridge/diamond contrast "
        "against pupil interior flux uniquely identifies the halo fraction <code>&alpha;</code> on "
        "every frame without any external calibration pokes.</li>\n"
        "</ul>\n"
        "<h3>Causal Halo EMA (<code>use_alpha = 1</code>, <code>alpha_ema = 0.04</code>)</h3>\n"
        "<p>Given the current coherent fit <code>I_coh(&phi;̂)</code> and unit-flux template "
        "<code>I_inc</code>, the instantaneous closed-form least-squares halo estimate is:</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Closed-Form Super-Nyquist Halo Estimator &amp; Causal Chi2-Gated EMA</span>'
        "d_j     = I_inc,j &minus; I_coh,j(&phi;̂),      r_j = (Y_j / &Phi;) &minus; I_coh,j(&phi;̂)\n"
        "&alpha;_inst = clip( (&Sigma;_j w_j d_j r_j) / (&Sigma;_j w_j d_j&sup2;),  0,  0.80 )\n"
        "If &chi;&sup2;_&nu; &lt; 2.0:   &alpha;_ema(t) = (1 &minus; &eta;) &middot; &alpha;_ema(t&minus;1) + &eta; &middot; &alpha;_inst   (&eta; = alpha_ema = 0.04)"
        "</div>\n"
        "<p>Updating <code>&alpha;_ema</code> causally with <code>&eta; = 0.04</code> (25-frame "
        "time constant, gated by <code>&chi;&sup2;_&nu; &lt; 2.0</code>) makes the halo estimator "
        "completely immune to per-frame photon noise, single-frame DM pokes (like "
        "<code>selfRM</code> or <code>modalog</code>), and transient petal shocks, while tracking "
        "seeing regime transitions (<code>R0 &rarr; R1 &rarr; R2</code>) smoothly within ~20 ms. "
        "Regularization weights automatically scale with coherent signal strength "
        "<code>reg_scale = max(1 &minus; &alpha;, 0.25)</code> so high-order noise damping remains "
        "balanced as Strehl varies.</p>\n"
        '<div class="pcg-callout-warn">'
        "<p><strong>Critical Detail &mdash; Propagate <code>&alpha;_cur</code> into the Coarse Level:</strong> "
        "On Visible Stage 2 (<code>0.75 &mu;m</code>), 15&ndash;40% of the WFS light lives in the "
        "incoherent halo (<code>&alpha; &approx; 0.14&ndash;0.38</code>). Passing "
        "<code>&alpha;_c = &alpha;_cur</code> into the coarse 2&times;2-binned GN solver is "
        "mandatory: setting <code>&alpha;_c = 0</code> forces the coarse model to assume "
        "<code>cohSR = 1.0</code>, inflating coarse <code>&chi;&sup2;_&nu;</code> by 4&ndash;7&times; "
        "and causing phase-sign flips on large <code>&minus;2.47 rad</code> (<code>+1 &lambda;_J</code>) "
        "Vernier petal steps. With causal <code>&alpha;_c</code> propagation, Stage-2 quiet "
        "<code>&chi;&sup2;_&nu;</code> drops from <code>2.70 &rarr; 0.82</code> and step-frame "
        "<code>&chi;&sup2;_&nu;</code> drops from <code>3.70 &rarr; 1.03</code> at zero extra compute cost.</p></div>"
    )


def _render_sec3_multigrid(lk: _CalFftLinker) -> str:
    return (
        '<h2 id="multigrid-solver">3. Matrix-Free Gauss-Newton CG, Spider-Isolated Regularization &amp; '
        f'Cold TURBO {render_section_badges(["loop_operation"])}</h2>\n'
        "<p>At every Gauss-Newton outer iteration around current phase estimate <code>&phi;</code>, "
        "Cal-FFT-GN forms the exact Frechet Jacobian <code>J(&phi;)</code> and its Hermitian adjoint "
        "<code>J(&phi;)<sup>T</sup></code> <strong>matrix-free</strong> using two 2D FFT pairs&mdash;"
        "requiring zero explicit Jacobian storage (an explicit matrix would be "
        "<code>25,600 &times; 4,084</code> = 418 MB!):</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Exact Matrix-Free Jacobian J(&phi;)v and Adjoint J(&phi;)<sup>T</sup>r (2 FFTs Each)</span>'
        "Forward linearization:   J(&phi;) v       = 2 &Phi;(1&minus;&alpha;) &middot; p_g &middot; Re[ conj(E_w) &middot; F<sup>&minus;1</sup>{ H_pyr &middot; F{ i E_p(&phi;) &middot; v } } ]\n"
        "Adjoint (backprop):      J(&phi;)<sup>T</sup> r     = 2 &Phi;(1&minus;&alpha;) &middot; Im[ conj(E_p(&phi;)) &middot; F<sup>&minus;1</sup>{ conj(H_pyr) &middot; F{ p_g &middot; E_w &middot; r } } ]\n"
        "Normal equations (PCG):  [ J<sup>T</sup> W J + &lambda;_lap L_quad + &lambda;_L2 I ] &delta;&phi;  =  &minus;[ J<sup>T</sup> W (I_hat &minus; Y) + &lambda;_lap L_quad &phi; + &lambda;_L2 &phi; ]\n"
        "Jacobi preconditioner:   D_p            = (2 &Phi;(1&minus;&alpha;)&sup2; / N_pup) &middot; A_p&sup2; + &lambda;_lap deg_p + &lambda;_L2"
        "</div>\n"
        "<h3>Quadrant-Isolated Subaru V-Spider Regularization &amp; Prolongation</h3>\n"
        "<p>Subaru's thick V-shaped spiders divide the pupil into four optically isolated islands "
        "(East, North, West, South) that experience up to <code>&plusmn;1000 nm</code> RMS thermal "
        "Low-Wind Effect (LWE) piston steps. A naive 4-neighbor Laplacian or bilinear coarse-to-fine "
        "prolongation bridges across the narrow spider gaps, smoothing real island discontinuities "
        "and leaking <code>~0.05 rad</code> petal bias across quadrants.</p>\n"
        "<p>Cal-FFT-GN encodes the BFS-segmented quadrant ID (<code>1=E, 2=N, 3=W, 4=S</code>) in "
        "bits <code>2..4</code> of <code>pup_mask_{f,c}.fits</code> (<code>uint8</code>). Inside "
        "<code>pywfs_fft_core.h</code>:</p>\n"
        "<ul>\n"
        "<li><strong>Strict intra-quadrant Laplacian <code>L_quad</code>:</strong> Connects each "
        "active pupil pixel strictly to its immediate <code>step = 1</code> 4-neighbors sharing the "
        "same quadrant ID (removing 296 fine / 144 coarse cross-spider edges on Stage 1). Sharp "
        "petal steps incur <strong>zero</strong> Laplacian penalty, cutting synthetic petal "
        "reconstruction error by <strong>25&times;</strong> (<code>0.050 &rarr; 0.002 rad</code>) "
        "with zero increase in Poisson noise.</li>\n"
        "<li><strong>Quadrant-isolated prolongation (<code>pywfs_prolong_c2f</code>):</strong> "
        "Bilinear interpolation from coarse (<code>N/2</code>) to fine (<code>N</code>) averages "
        "only active coarse corners belonging to the same quadrant as the target fine pixel, "
        "keeping V-spider step edges razor-sharp across the multi-grid handoff.</li>\n"
        "</ul>\n"
        '<h3 id="rnull-regularization">Null-Space Projected Regularization (<code>R_null</code>, '
        "<code>reg_mode = 1</code>) &amp; Explicit <code>wfsRecGain</code>/<code>wfsRecVar</code> Contract</h3>\n"
        "<p>Pixel-space Laplacian regularization (<code>reg_mode = 0</code>) penalizes controlled "
        "high-order DM modes with a spatial-frequency- and flux-dependent shrinkage "
        "<code>H_reg(k, &Phi;) = I_F / (I_F + &lambda;_lap k&sup4;)</code>. While gentle at bright "
        "magnitudes (<code>R = 8</code>), this hidden damping collapses optical gain at faint "
        "magnitudes (<code>R = 9.5&ndash;11</code>), biases high-k spatial PSDs for PSF "
        "reconstruction (PSFR), and hides noise/bandwidth trade-offs from <code>mfilt</code>.</p>\n"
        "<p>Enabling <strong><code>reg_mode = 1</code> (<code>DEFAULT-F-NULL</code>)</strong> "
        "replaces the pixel Laplacian with a strict <strong>null-space projected regularizer</strong> "
        "built during calibration from the orthonormal controlled DM subspace <code>Q_dm</code> "
        "(<code>P_perp = I &minus; Q_dm Q_dm<sup>T</sup></code>):</p>\n"
        '<div class="pcg-eq-box">'
        '<span class="pcg-eq-lbl">Null-Space Regularizer R_null &amp; Explicit Live Telemetry Streams</span>'
        "Null-space operator:    R_null          = P_perp<sup>T</sup> L_quad P_perp  =  B_null<sup>T</sup> B_null   (R_null &middot; Q_dm = 0 identically)\n"
        "Normal equations:       [ J<sup>T</sup> W J + &lambda;_null R_null + R_mod(&Phi;) + &lambda;_L2 I ] &delta;&phi;  =  &minus;g\n"
        "Live modal gain:        aolN_wfsRecGain[m] = H_reg[m] = F_m / (F_m + &lambda;_mod,m)     (1.000 identically when faint floor = 0)\n"
        "Live Fisher variance:   aolN_wfsRecVar[m]  = &sigma;&sup2;_m(&Phi;, &alpha;) = mode_nvar[m] / (&Phi; (1&minus;&alpha;)&sup2;) &middot; H_reg[m]&sup2;\n"
        "Downstream contracts:   modalfilter (PSOL: modevalWFS / recgain) &middot; modalog &middot; mlt.psfrecon (exact analytical denoising)"
        "</div>\n"
        "<ul>\n"
        "<li><strong>Zero in-band bias &amp; flux-invariant optical gain:</strong> Because "
        "<code>R_null</code> acts strictly on uncontrolled super-DM null-space modes (blocking "
        "aliasing and edge ringing), all controlled modes have exact <strong>unity optical gain "
        "<code>H_reg = 1.000</code></strong> across seeing and star magnitudes&mdash;remaining flat "
        "down to <code>R = 9.5&ndash;11.0</code> where legacy Laplacian gain collapses by 32&ndash;78%.</li>\n"
        "<li><strong>Clean separation of sensing vs. temporal control:</strong> All photon-noise "
        "roll-off lives explicitly in <code>mfilt</code> (<code>mgainfact</code> / "
        "<code>MGAIN_ALPHA</code>), where <code>mfilt</code>, <code>EOF</code>, and "
        "<code>mlt.aoopt</code> observe and optimize it directly.</li>\n"
        "<li><strong>Exact analytical noise covariance for PSFR:</strong> Publishing "
        "<code>aolN_wfsRecVar</code> lets <code>mlt.psfrecon</code> apply exact modal Wiener "
        "shrinkage (<code>noise_src=analytical_recvar</code>) instead of empirical temporal "
        "4th-difference (<code>d4/70</code>) estimation, which fails on EOF-whitened closed-loop "
        "residuals.</li>\n"
        "<li><strong>FP16-tiled AVX-512 kernel:</strong> Applying <code>R_null</code> via "
        "FP16-packed <code>B_null</code> adds only <code>15&ndash;38 &mu;s</code> per CG iteration "
        "and preserves exact symmetry (<code>&lt;1e-5</code>) within 1&ndash;2 kHz AO budgets.</li>\n"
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
        "<td><strong>Cold TURBO</strong> <span class='pcg-tag-ok'>DEFAULT-F</span></td>"
        "<td><code>0</code></td>"
        "<td><code>B(4&times;3) &rarr; F(2&times;3)</code><br>Coarse 4 GN &times; 3 CG, Fine 2 GN &times; 3 CG</td>"
        "<td class='wrap-cell'>Stateless fresh solve from <code>&phi;=0</code> every frame. Zero "
        "temporal phase memory, immune to sudden wind gusts, petal wraps, or DM resets; achieves "
        "highest closed-loop Strehl and lowest EOF residual on both stages.</td>"
        "</tr>"
        "<tr>"
        "<td><strong>PSOL DM Hot-Start RTI</strong></td>"
        "<td><code>1</code></td>"
        "<td><code>&phi;_0 = &gamma;&phi;_{t-1} + m2p &middot; &Delta;DM</code><br>Fine <code>1&times;3</code> (+ Cold rescue if <code>&chi;&sup2;_pred &gt; thr</code>)</td>"
        "<td class='wrap-cell'><strong>2.5&times; faster</strong> (<code>0.32&ndash;0.61 ms</code>) "
        "by propagating the previous phase forward using lagged DM deltas from a circular ring "
        "buffer. Automatic reduced-<code>&chi;&sup2;</code> fallback calls Cold TURBO on shocks.</td>"
        "</tr>"
        "<tr>"
        "<td><strong>EOF-Guided Hot-Start RTI</strong></td>"
        "<td><code>2</code></td>"
        "<td><code>&phi;_0 = &gamma;&phi;_{t-1} + m2p &middot; (&Delta;DM + &beta; &Delta;PF)</code><br>Fine <code>1&times;3</code> (+ Cold rescue)</td>"
        "<td class='wrap-cell'>Adds the online Block-EOF open-loop turbulence delta weighted by "
        "<code>eof_beta &middot; outPFstat[m]</code> to pre-cancel wind advection before the "
        "single fine GN step.</td>"
        "</tr>"
        "</tbody></table></div>\n"
        + _render_figure(
            "cal_fft_gn_multigrid_and_halo.png",
            "Left (A): Multi-grid Cold TURBO convergence on the real t=3.000 s Stage-2 frame "
            "(3:1@3.0 +1λ_J South-petal step) showing why propagating causal halo α_c into the "
            "coarse 60×60 level slashes coarse χ²_ν by 5.5× and locks cleanly onto the −1.25 rad "
            "South-petal step. Center (B): Measured C11/AVX-512 solve latency vs. worker threads on "
            "Stage 2 (120×120) and Stage 1 (160×160) for Cold TURBO and Hot-Start RTI. Right (C): "
            "Optical-gain linearity and super-Nyquist halo tracking from 0.05 to 1.75 rad RMS "
            "background turbulence—Linear MVM collapses to 0.20 while Cal-FFT-GN stays near unity "
            "and jointly recovers the true coherent Strehl (1−α) to within ~1%.",
        )
    )


def _render_sec4_calibration(lk: _CalFftLinker) -> str:
    cal_fps_specs = [
        (".inwfsref", "wfsref.fits", "INIT", "Dark-subtracted flat-WF WFS reference (FITS path or live SHM stream).", "Acquire via <code>cacao-fpsexec-cacaoac-acqWFSlincal</code> / <code>measlinresp</code> or average dark-sub <code>aolN_imWFS0</code> on a flat source."),
        (".indmmodes", "CMmodesDM.fits", "INIT", "DM control modal basis cube <code>[dmx &times; dmy &times; M]</code> (FITS or SHM).", "Produced by standard CACAO <code>cacao-fpsexec-cacaocc-compctrlmodes</code>."),
        (".outcaldir", "./pywfsfft_cal", "INIT", "Output external FITS calibration directory consumed by <code>pyWFSfft</code>.", "Strictly separates all telescope/WFS calibration data from the C source code."),
        (".inpup", "", "INIT", "Optional entrance-pupil amplitude FITS/SHM (empty = auto-reconstruct from <code>wfsref</code>).", "Omit on hardware without a pupil camera: flat-WF Gerchberg-Saxton deconvolves <code>wfsref</code> directly into <code>pup_amp_f</code>."),
        (".innomgeom", "", "INIT", "Optional <code>[4&times;4]</code> 4-pupil geometry table from <code>cacao-fpsexec-pywfsgridmatch</code>.", "Seeds initial 4-pupil separation when <code>pup_sep &le; 0</code>."),
        (".inwfsmask", "", "INIT", "Optional active WFS pixel mask (FITS or SHM) for empirical gain calibration.", "Standard CACAO <code>wfsmask.fits</code> from <code>compmaskwfsdm</code>."),
        (".incmwfs", "", "INIT", "Optional empirical modal WFS RM cube <code>CMmodesWFS</code> for gain calibration.", "Compensates broadband/polychromatic small-signal rolloff so <code>selfRM_calib &approx; 1.000</code>."),
        (".lambda_um", "1.00", "INIT", "Effective WFS wavelength [&mu;m] converting DM stroke [&mu;m] to phase [rad].", "Set to band center (e.g. <code>1.22</code> J-band, <code>0.75</code> Vis I-band)."),
        (".pup_sep", "0.0", "INIT", "4-pupil center separation fraction of <code>N</code> (<code>&le; 0</code> = auto-detect &amp; refine).", "Auto-mode refines <code>(sep_x, sep_y)</code> to <code>&lt;0.05 px</code> directly against <code>wfsref</code>."),
        (".dm_diam", "0.95", "INIT", "DM active actuator span across the <code>N/2</code> entrance pupil box.", "Matches physical actuator grid diameter relative to pupil box."),
        (".if_coupling", "0.15", "INIT", "DM Gaussian actuator influence coupling at 1-pitch neighbor.", "Typical: <code>0.08</code> (ALPAO/plate), <code>0.15</code> (Boston MEMS)."),
        (".plate_k2", "0.0", "INIT", "Optional continuous-facesheet membrane stiffness <code>k2</code> (<code>0</code> = MEMS).", "Solved via exact banded SPD Cholesky (<code>LAPACKE_dpbsv</code>); set <code>0</code> for MEMS/piezo DMs."),
        (".plate_k4", "0.0", "INIT", "Optional continuous-facesheet biharmonic bending stiffness <code>k4</code> (<code>0</code> = MEMS).", "Captures 4th-order static plate deflection <code>(I &minus; k2 L + k4 L&sup2;) U_eff = U_dm</code>."),
        (".seg_islands", "ON", "INIT", "Generic 4-neighbor BFS pupil-island segmentation (1..7 arbitrary spider islands).", "Zero hardcoded telescope angles; automatically finds 1 (circular), 3 (3-arm), 4 (Subaru V-spider), or 6 (ELT) islands."),
        (".gain_cal", "ON", "INIT", "Empirical small-signal Jacobian gain calibration against <code>.incmwfs</code>.", "Keep ON when <code>CMmodesWFS</code> is available; skipped automatically if <code>.incmwfs</code> is empty."),
        (".null_islands", "OFF", "INIT", "Oblique island-piston nulling in <code>p2m</code> (only if DM basis does not already null petals).", "Keep OFF when <code>CMmodesDM</code> already incorporates <code>DMMASK_NULL_PETALS</code>."),
        (".out.n_islands", "0", "OUTPUT", "Detected connected pupil islands (<code>1</code> = unsegmented, <code>2..7</code> = spider-segmented).", "Confirms spider topology discovered automatically from pupil amplitude."),
        (".out.flat_corr_f", "0.0", "OUTPUT", "Fine calibrated flat-WF intensity Pearson correlation against <code>wfsref</code>.", "Target <code>&gt; 0.995</code> (AO3k/SCExAO achieves <code>0.99991 / 0.99976</code>)."),
    ]
    return (
        '<h2 id="calibration">4. Generic Calibration Acquisition &amp; C Compute Unit '
        '(<code>cacao-fpsexec-pywfsfftcal</code>) '
        f'{render_section_badges(["calibration"])}</h2>\n'
        "<p>All telescope, pupil, DM, and camera-specific calibration data lives strictly "
        "<strong>outside the C source code</strong> inside an external FITS directory "
        "(<code>caldir</code>). Any Pyramid WFS system&mdash;circular, annular, 3-arm, 4-arm "
        "V-spider, or segmented ELT, on MEMS or continuous-facesheet DMs, at any even camera "
        "size <code>N</code>&mdash;uses the same standard MILK/CACAO C compute-unit pipeline:</p>\n"
        '<div class="pcg-step-list">\n'
        '  <div class="pcg-step">'
        '    <div class="pcg-step-hdr"><span class="guide-num">1</span>'
        "    <strong>Acquire Standard CACAO WFS/DM Calibration Data (Existing C FPS Units)</strong></div>"
        "    <p>Acquire dark, flat-WF reference (<code>wfsref</code>), and zonal/modal response "
        "    matrices (<code>zrespM</code> / <code>RMmodesWFS</code>) using standard CACAO units "
        "    <code>cacao-fpsexec-cacaoac-acqWFSlincal</code> or "
        "    <code>cacao-fpsexec-cacaoac-measlinresp</code>; optionally fit 4-pupil &amp; DM "
        "    affine geometry (<code>nomgeom</code>) with <code>cacao-fpsexec-pywfsgridmatch</code>; "
        "    and compute <code>wfsmask</code>, <code>dmmask</code>, <code>CMmodesDM</code>, and "
        "    <code>CMmodesWFS</code> via <code>cacao-fpsexec-cacaocc-compmaskwfsdm</code> and "
        "    <code>cacao-fpsexec-cacaocc-compctrlmodes</code>.</p>"
        "  </div>\n"
        '  <div class="pcg-step">'
        '    <div class="pcg-step-hdr"><span class="guide-num">2</span>'
        "    <strong>Auto-Detect Pupil &amp; Segment Islands (<code>cacao-fpsexec-pywfsfftcal</code>)</strong></div>"
        "    <p>Accepts either FITS file paths or live MILK SHM streams. If an entrance-pupil "
        "    image (<code>.inpup</code>) is supplied, exact area-conserving box resampling "
        "    generates fine (<code>N/2</code>) and coarse (<code>N/4</code>) pupils. If "
        "    <code>.inpup</code> is omitted (e.g. hardware with no pupil camera), "
        "    <code>pyWFSfftcal</code> runs <strong>flat-WF Gerchberg-Saxton deconvolution</strong> "
        "    directly on <code>wfsref</code> while refining <code>(sep_x, sep_y)</code> to "
        "    <code>&lt;0.05 px</code>. Generic 4-neighbor BFS connected components label 1..7 "
        "    arbitrary spider islands in bits <code>2..4</code> of <code>pup_mask_f.fits</code>, "
        "    with 2&times;2 majority inheritance into <code>pup_mask_c.fits</code>.</p>"
        "  </div>\n"
        '  <div class="pcg-step">'
        '    <div class="pcg-step-hdr"><span class="guide-num">3</span>'
        "    <strong>Pyramid Focal Mask (<code>H_pyr</code>), Flat-Field Gain (<code>p_g</code>) &amp; Halo Template (<code>I_inc</code>)</strong></div>"
        "    <p>Constructs the exact subpixel-integrated separable 4-sided pyramid mask at "
        "    <code>(sep_x, sep_y)</code>, solves the flat-field pixel gain <code>p_g</code> "
        "    matching <code>wfsref</code> (<code>flat_corr = 0.99991 / 0.99976</code> on "
        "    AO3k/SCExAO), and generates the 4-fold symmetrized Monte Carlo super-Nyquist "
        "    incoherent halo template <code>I_inc</code> on both fine and coarse grids.</p>"
        "  </div>\n"
        '  <div class="pcg-step">'
        '    <div class="pcg-step-hdr"><span class="guide-num">4</span>'
        "    <strong>DM Influence, Optional Biharmonic Plate Compliance &amp; Modal Projectors (<code>p2m</code>, <code>m2p</code>)</strong></div>"
        "    <p>Evaluates <code>CMmodesDM</code> through the 4&times;4 Gaussian actuator stencil "
        "    and optional SPD banded Cholesky plate solver (<code>LAPACKE_dpbsv</code> for "
        "    continuous facesheets when <code>plate_k2/k4 &gt; 0</code>), computes the weighted "
        "    Tikhonov projector <code>p2m</code> via <code>cblas_dsyrk</code> + "
        "    <code>LAPACKE_dposv</code>, and optionally applies empirical small-signal Jacobian "
        "    gain calibration against <code>CMmodesWFS</code>&mdash;all in <strong>0.3&ndash;2.1 s</strong> "
        "    in pure C11.</p>"
        "  </div>\n"
        "</div>\n"
        "<pre><code># Generic CLI invocation for ANY Pyramid WFS system (hardware or simulator):\n"
        "cacao-pyrwfs-fftcal .wfsref=../conf/wfsref.fits .dmmodes=../conf/CMmodesDM.fits \\\n"
        "    .outcaldir=../conf/pywfsfft .lambda_um=0.80 .dm_diam=0.95 .if_coupling=0.15 \\\n"
        "    .wfsmask=../conf/wfsmask.fits .cmwfs=../conf/CMmodesWFS.fits</code></pre>\n"
        '<div class="pcg-callout-warn">'
        "<p><strong>Stage-2 Petal-Nulling Caveat:</strong> Stage-2 <code>CMmodesDM.fits</code> "
        "already incorporates <code>DMMASK_NULL_PETALS</code> (3 differential petal modes nulled). "
        "Leave <code>.null_islands=OFF</code> on Stage 2&mdash;double oblique nulling amplifies the "
        "Stage-2 Vernier projection <code>v2</code> by <code>1.48&times;</code> on unwrapped "
        "residuals. Leaving <code>.null_islands=OFF</code> matches MVM's exact Vernier response "
        "while cutting residual Stage-2 petal WFE in half.</p></div>\n"
        "<h3><code>cacao-fpsexec-pywfsfftcal</code> FPS Parameters</h3>\n"
        "<p>Introspected directly from <code>pyramidWFStools/pyWFSfftcal.c</code> and linked to the "
        "<a href='../reference/index.html'>Options Reference</a>:</p>\n"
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
        "<th>FITS / JSON File</th><th>Shape (Generic / AO3k / SCExAO)</th><th>Contents &amp; Role</th>"
        "</tr></thead><tbody>"
        "<tr><td><code>pup_amp_{f,c}.fits</code></td><td><code>(N/2)&sup2;, (N/4)&sup2;</code> (<code>80&sup2;/40&sup2;</code>, <code>60&sup2;/30&sup2;</code>)</td><td>Anti-aliased or Gerchberg-Saxton empirical pupil amplitude</td></tr>"
        "<tr><td><code>pup_mask_{f,c}.fits</code></td><td><code>uint8</code> (4084 / 2348 active)</td><td>Bit 0 = active phase pixel; bit 1 = interior; bits 2..4 = BFS island ID (<code>0..7</code>)</td></tr>"
        "<tr><td><code>mfoc_{re,im}_{f,c}.fits</code></td><td><code>N&sup2;, (N/2)&sup2;</code> (<code>160&sup2;/80&sup2;</code>, <code>120&sup2;/60&sup2;</code>)</td><td>FFT-ordered subpixel pyramid mask <code>H_pyr</code> (pre-scaled by <code>1/N&sup2;</code> in C)</td></tr>"
        "<tr><td><code>pg_{f,c}.fits</code>, <code>i_inc_{f,c}.fits</code></td><td><code>N&sup2;, (N/2)&sup2;</code></td><td>Unit-flux calibrated pixel gain <code>p_g</code> &amp; super-Nyquist incoherent halo template</td></tr>"
        "<tr><td><code>p2m.fits</code>, <code>m2p.fits</code></td><td><code>[M &times; N_pup]</code> (<code>1725&times;4084</code> / <code>1035&times;2348</code>)</td><td>Exact phase-to-mode projector (<code>&phi;_rad &rarr; modevalWFS</code>) &amp; forward basis</td></tr>"
        "<tr><td><code>b_null.fits</code>, <code>q_dm.fits</code>, <code>rnull_diag.fits</code></td><td><code>[N_pup &times; N_null]</code>, <code>[N_pup &times; M]</code>, <code>[N_pup]</code></td><td>Orthonormal DM subspace <code>Q_dm</code> &amp; null-space regularizer factor <code>B_null</code> + diagonal for <code>reg_mode=1</code> (<code>R_null</code>)</td></tr>"
        "<tr><td><code>mode_fish.fits</code>, <code>mode_nvar.fits</code></td><td><code>[M]</code> float32</td><td>Unit-flux modal Fisher sensitivity &amp; analytical noise variance feeding live <code>aolN_wfsRecGain</code> &amp; <code>aolN_wfsRecVar</code></td></tr>"
        "<tr><td><code>cal_meta.json</code></td><td>JSON summary</td><td><code>n_islands</code>, <code>pup_sep_{x,y}</code>, <code>flat_corr</code>, Jacobian gain stats, plate params, and wall timing</td></tr>"
        "</tbody></table></div>"
    )


def _render_sec5_c_engine(lk: _CalFftLinker) -> str:
    fps_specs = [
        (".inwfs", "aol1_imWFS0", "INIT", "Input dark-subtracted positive WFS intensity stream (<code>N&times;N</code>).", "Always feed dark-subtracted positive counts (<code>aolN_imWFS0</code>), never mean-subtracted <code>imWFS2</code>."),
        (".outcoeff", "aol1_modevalWFS", "INIT", "Output modal WFS coefficients (<code>M&times;1</code>) drop-in for <code>mfilt</code>.", "Directly replaces <code>wfs2cmodeval-&lt;N&gt;</code>; zero downstream rewiring required."),
        (".outrecgain", "aol1_wfsRecGain", "INIT", "Output live modal reconstructor transfer <code>H_reg[m]</code> (<code>M&times;1</code>).", "Consumed by <code>modalfilter</code> (PSOL/ZPO scaling), <code>modalog</code>, and <code>mlt.psfrecon</code>; identically <code>1.000</code> in pure <code>R_null</code>."),
        (".outrecvar", "aol1_wfsRecVar", "INIT", "Output live analytical modal Fisher noise variance <code>&sigma;&sup2;_m</code> (<code>M&times;1</code>).", "Consumed directly by <code>mlt.psfrecon</code> (<code>noise_src=analytical_recvar</code>) for unbiased PSF reconstruction."),
        (".caldir", "../conf/pywfsfft", "INIT", "External calibration directory written by <code>cacao-fpsexec-pywfsfftcal</code>.", "Generated via <code>cacao-pyrwfs-fftcal</code> / <code>pyrwfs.fftcal</code> (strictly decoupled from C source)."),
        (".nthreads", "4", "INIT", "Worker threads in the persistent same-CCD spin-barrier pool.", "Set <code>6</code> on Stage 1 (<code>160&times;160</code>: 1.47 ms Cold / 0.61 ms RTI) or <code>8</code> with <code>R_null</code> FP16-tiled kernel."),
        (".base_cpu", "-1", "INIT", "Base CPU core for thread pinning (<code>-1</code> = auto per loopindex, <code>-2</code> = off).", "Keep <code>-1</code> so Stage 1 pins to CCD cores 32..37 and Stage 2 to 40..45 without cross-CCD cache bounces."),
        (".hotstart_mode", "1", "LIVE", "<code>0</code> = Cold TURBO, <code>1</code> = PSOL DM RTI, <code>2</code> = EOF RTI, <code>3</code> = Temporal RTI.", "<code>DEFAULT-F</code> &amp; <code>DEFAULT-F-NULL</code> use <code>0</code> (Cold TURBO) for zero temporal lag bias on EOF-whitened residuals."),
        (".reg_mode", "0", "LIVE", "Regularizer selector: <code>0</code> = legacy pixel Laplacian, <code>1</code> = null-space <code>R_null</code>.", "Set <code>1</code> (<code>DEFAULT-F-NULL</code>) for zero in-band bias, flux-invariant optical gain, and exact PSFR noise telemetry."),
        (".lam_null", "0.35", "LIVE", "Null-space projected Laplacian weight <code>R_null = P_perp^T L_quad P_perp</code> (<code>reg_mode=1</code>).", "<code>DEFAULT-F-NULL</code> uses <code>0.35</code>; damps super-DM aliasing &amp; edge ringing with zero controlled-mode bias."),
        (".faint_noise_max_rad", "0.0", "LIVE", "Optional faint-star modal noise floor [rad RMS] activating explicit <code>R_mod(&Phi;)</code> (<code>0</code> = off).", "Keep <code>0.0</code> for pure unity-gain <code>R_null</code>; set e.g. <code>0.35</code> on ultra-faint targets to cap per-mode noise while publishing exact <code>H_reg</code>."),
        (".ws_jacobi", "2", "LIVE", "Branch-safe intra-quadrant Jacobi smoothing passes on warm-start <code>&phi;_init</code>.", "Used when <code>reg_mode=1</code> &amp; <code>hotstart_mode &gt; 0</code>; suppresses high-k warm-start noise without crossing spiders."),
        (".ws_ema", "0.0", "LIVE", "Optional faint-star warm-start EMA blend weight on <code>&phi;_init</code> (<code>0</code> = off).", "Keep <code>0.0</code> in Cold TURBO; set <code>0.3&ndash;0.5</code> only for faint-star RTI warm starts."),
        (".n_gn_c", "3", "LIVE", "Coarse 2&times;2-binned Gauss-Newton outer iterations (Cold TURBO).", "<code>DEFAULT-F</code> uses <code>4</code>; <code>DEFAULT-F-NULL</code> uses <code>2</code> (2&times;3 coarse &rarr; 2&times;3 fine)."),
        (".n_cg_c", "3", "LIVE", "Coarse preconditioned CG inner iterations per GN step.", "<code>3</code> is the Pareto sweet spot (diminishing returns beyond 4 CG steps)."),
        (".n_gn_f_cold", "2", "LIVE", "Fine full-grid Gauss-Newton iterations after coarse prolongation.", "<code>2</code> iterations reach <code>&chi;&sup2;_&nu; &approx; 0.85&ndash;1.06</code> once coarse halo <code>&alpha;_c</code> is propagated."),
        (".n_cg_f_cold", "3", "LIVE", "Fine preconditioned CG inner iterations (Cold TURBO).", "Keep at <code>3</code>; matches 4&ndash;6% noise-limited precision on 15k&ndash;22k ph/fr."),
        (".n_gn_rti", "1", "LIVE", "Fine Gauss-Newton iterations in Hot-Start RTI mode.", "<code>1</code> GN step suffices when <code>&Delta;&phi;</code> between frames is &lt;0.3 rad."),
        (".n_cg_rti", "2", "LIVE", "Fine preconditioned CG inner iterations in Hot-Start RTI mode.", "Use <code>3</code> (<code>--fft-ncg-rti 3</code>) for clean high-order convergence."),
        (".lam_lap", "0.50", "LIVE", "Quadrant-isolated spider-aware Laplacian regularization weight (<code>reg_mode=0</code>).", "<code>DEFAULT-F</code> uses <code>2.20</code> on both stages (ignored in fine <code>R_null</code> mode <code>reg_mode=1</code>)."),
        (".lam_l2", "0.01", "LIVE", "Weak L2 phase damping weight (stabilizes edge/piston nullspace).", "<code>DEFAULT-F</code> uses <code>0.015</code>; <code>DEFAULT-F-NULL</code> lowers to <code>0.002</code>."),
        (".ron_e", "0.50", "LIVE", "Detector readout noise [e&minus; RMS] in Poisson&ndash;RON Fisher variance.", "Match camera RON (<code>0.5 e&minus;</code> for OCAM2K/CRED1-class EMCCD/eAPD)."),
        (".use_alpha", "ON", "LIVE", "Jointly estimate super-Nyquist incoherent halo fraction <code>&alpha;</code>.", "<strong>Keep ON</strong> on all on-sky loops; essential for Stage-2 Vis PyWFS optical-gain immunity and coarse capture."),
        (".flux_conserve", "ON", "LIVE", "Conserve detector flux across finite focal-mask spill (~4% aberrated loss).", "<strong>Keep ON</strong> in <code>DEFAULT-F-NULL</code>; prevents aberrated energy loss from biasing <code>&alpha;</code> and optical gain."),
        (".alpha_ema", "0.04", "LIVE", "Causal EMA smoothing rate for <code>&alpha;</code> (<code>1.0</code> = instant per-frame).", "<code>0.04</code> (~25-frame window) eliminates poke/photon jitter while tracking regime shifts in ~20 ms."),
        (".chi2_cold_thr", "3.0", "LIVE", "Reduced-<code>&chi;&sup2;_&nu;</code> threshold triggering Cold TURBO rescue in RTI mode.", "Use <code>2.0</code> in Hot-Start RTI so sudden petal wraps or gusts immediately invoke Cold TURBO."),
        (".pub_phi", "OFF", "LIVE", "Publish full 2D reconstructed pupil phase <code>&phi;̂</code> [rad] to <code>.outphi</code>.", "Enable (<code>--fft-pub-phi</code>) for live pupil diagnostics or wavefront-telemetry recording."),
        (".solve_amp", "OFF", "LIVE", "Jointly solve pupil log-amplitude scintillation <code>&chi;</code> alongside phase.", "Enable (<code>--fft-solve-amp</code>) with <code>.pub_amp=ON</code> when scintillation telemetry is needed for PSFR."),
        (".out.chi2", "0.0", "OUTPUT", "Post-solve reduced Poisson&ndash;RON <code>&chi;&sup2;_&nu;</code> (EMA).", "Healthy closed-loop target: <strong>0.80&ndash;1.15</strong>. Sustained <code>&gt; 2.0</code> flags pupil shift, wrong dark, or calibration mismatch."),
        (".out.coh_sr", "1.0", "OUTPUT", "Jointly estimated high-frequency coherent Strehl <code>1 &minus; &alpha;</code>.", "Tracks super-Nyquist halo in real time (<code>~0.95&ndash;1.00</code> Stage 1 J-band, <code>~0.66&ndash;0.92</code> Stage 2 Vis)."),
        (".out.recgain_med", "1.0", "OUTPUT", "Median live modal reconstructor transfer <code>H_reg</code> across controlled modes.", "Reads <code>1.0000</code> in pure <code>R_null</code> (<code>DEFAULT-F-NULL</code>); drops below 1 only if faint-star <code>R_mod</code> activates."),
        (".out.dt_us", "0.0", "OUTPUT", "EMA per-frame wall solve time [&mu;s].", "Monitors real-time compute headroom directly inside <code>milk-fps-info</code> and <code>COMPUTE_REPORT.md</code>."),
    ]
    return (
        '<h2 id="c-avx512-unit">5. Real-Time C11 / AVX-512 Engine &amp; FPS Parameter Reference '
        f'{render_section_badges(["loop_operation", "runtime"])}</h2>\n'
        "<p>For small-to-medium PyWFS grids (<code>60&sup2;&ndash;160&sup2;</code>), CPU L1/L2-resident "
        "AVX-512 FFTs avoid PCIe host&ndash;device transfer latency and kernel-launch overhead, "
        "outperforming GPU solves for iterative CG loops. The MILK FPS unit "
        "<code>cacao-fpsexec-pywfsfft</code> is implemented in three zero-allocation C11 files "
        "inside <code>cacao/pyramidWFStools/</code>:</p>\n"
        '<div class="pcg-card-grid">\n'
        '  <div class="pcg-card">'
        "    <h4><code>pywfs_fft_avx512.h</code></h4>"
        "    <p>Hand-vectorized 16-lane AVX-512 mixed-radix Stockham FFT kernels (radices 2, 3, 4, 5) "
        "    supporting exact sizes <code>N &isin; {48, 60, 64, 80, 96, 120, 128, 160}</code>. "
        "    Operates on 16-wide Structure-of-Arrays (SoA) row/column strips so every 1D butterfly "
        "    stage executes full-width <code>_mm512_fmadd_ps</code> with zero shuffles, plus "
        "    AVX-512 16&times;16 in-register transpose between passes.</p>"
        "  </div>\n"
        '  <div class="pcg-card">'
        "    <h4><code>pywfs_fft_core.h</code></h4>"
        "    <p>Persistent same-CCD spin-barrier thread pool (zero futex wake jitter, safe "
        "    <code>sysconf(_SC_NPROCESSORS_ONLN)</code> pinning), automatic portable "
        "    <code>FFTW3F</code> fallback for arbitrary even grid sizes <code>N</code> or non-"
        "    AVX-512 CPUs (AVX2/ARM64), 64-byte-aligned scratch buffers (zero hot-loop "
        "    <code>malloc</code>), island-isolated Laplacian &amp; prolongation, causal "
        "    <code>&chi;&sup2;</code>-gated halo EMA propagated into both coarse and fine grids, "
        "    and parallel <code>p2m @ &phi;̂</code> GEMV projection.</p>"
        "  </div>\n"
        '  <div class="pcg-card">'
        "    <h4><code>pyWFSfft.c</code></h4>"
        "    <p>Full MILK FPS runnable (<code>EXPORT_FPSEXEC(cacao, &quot;pywfsfft&quot;)</code>) "
        "    with live runtime parameter tuning, optional 2D phase publishing, DM/EOF ring buffers "
        "    for Hot-Start RTI, automatic open-loop shock damping when <code>&chi;&sup2; &gt; 4.0</code>, "
        "    and live <code>processinfo</code> status reporting.</p>"
        "  </div>\n"
        "</div>\n"
        "<h3><code>cacao-fpsexec-pywfsfft</code> FPS Parameters</h3>\n"
        "<p>Every parameter below is introspected directly from <code>pyWFSfft.c</code> and linked "
        "to its full entry in the <a href='../reference/index.html'>Options Reference</a>:</p>\n"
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
        '<h2 id="eof-petal-synergy">6. Closed-Loop Synergy: Predictive EOF, Online OG &amp; '
        f'Petaling Control {render_section_badges(["loop_operation", "online_calib"])}</h2>\n'
        "<p>Replacing linear MVM with Cal-FFT-GN does not merely improve single-frame WFS accuracy&mdash;"
        "it fundamentally improves the behavior of every downstream adaptive control loop:</p>\n"
        '<div class="pcg-card-grid">\n'
        '  <div class="pcg-card pcg-card-good">'
        "    <h4>1. Stationary, Linear PSOL for Block-EOF</h4>"
        "    <p>Because on-sky <code>selfRM</code> optical gain stays flat at <strong>0.965</strong> "
        "    (Stage 1) and <strong>0.943</strong> (Stage 2) across seeing regimes, "
        "    <code>modevalOL = modevalWFS &minus; DM_eff</code> no longer suffers nonlinear gain "
        "    compression or inter-modal leakage. In <code>DEFAULT-F</code>, Block-EOF(B=32, P=24) "
        "    cuts Stage-1 modal prediction residual <strong>2.6&times;</strong> "
        "    (<code>0.558 vs 1.467</code>) and Stage-2 residual <strong>2.0&times;</strong> "
        "    (<code>0.0343 vs 0.0674</code>), while reducing <code>modalwhite</code> recoverable "
        "    WFE from <code>9.7 &rarr; 7.0 nm</code> on Stage 1 with <code>0</code> RT timeouts.</p>"
        "  </div>\n"
        '  <div class="pcg-card">'
        "    <h4>2. Warmup-Only <code>modalog-1</code> Balances Laplacian Rolloff</h4>"
        "    <p>At realistic J-band flux (<code>~22k ph/fr</code>), Laplacian regularization "
        "    <code>lam_lap = 2.20</code> gently damps high-order modes (<code>m &gt; 60</code>) "
        "    from <code>~1.00</code> to <code>~0.82</code>. Running Stage-1 "
        f"    {lk.algo('og-poke', 'OG/POKE', 'online_calib')} (<code>ONLINE_OG1=1</code>, warmup-only "
        "    zero-probe science) measures this smooth spatial-frequency rolloff "
        "    (<code>lo=1.10, hi=0.82, SNR=18.7</code>) and writes <code>aol1_mWFSfact</code> so "
        "    PSOL matches DM gain cleanly across all 1,725 modes.</p>"
        "  </div>\n"
        '  <div class="pcg-card pcg-card-good">'
        "    <h4>3. Flawless 2-Stage Petaling &amp; Vernier Unwrapping</h4>"
        "    <p>Quadrant-isolated regularization keeps sharp thermal LWE steps clean on Stage 1, "
        "    while causal coarse halo propagation ensures Stage 2 accurately senses "
        "    <code>&minus;2.47 rad</code> (<code>+1 &lambda;_J</code> wrapped at <code>0.75 &mu;m</code>) "
        "    petal jumps without branch-cut sign flips. Combined with deadlock-free continuous LWE "
        "    offload (<code>dm01disp07</code> freezing only near wrap territory <code>v2_max &gt; 0.52</code>), "
        "    <code>DEFAULT-F</code> achieves <strong>zero false jumps or rollbacks</strong> across "
        "    60 s and captures the <code>3:1@3.0</code> step in <strong>1 single 30 ms jump</strong>.</p>"
        "  </div>\n"
        "</div>"
    )


def _render_sec7_validation(lk: _CalFftLinker) -> str:
    return (
        '<h2 id="validation">7. Quantitative Validation: <code>DEFAULT</code> vs. '
        f'<code>DEFAULT-F</code> on Subaru AO3k + SCExAO {render_section_badges(["analysis"])}</h2>\n'
        "<p>Both standard reference simulations run the exact same 60-second end-to-end physics "
        "(30 s warmup + 30 s science, <code>0.80&quot;</code> seeing, <code>mV = mH = 8.0</code>, "
        "3-regime <code>R0/R1/R2</code> schedule, wind gusts, <code>45 nm</code> vibrations, "
        "<code>1000 nm</code> thermal petaling + <code>3:1@3.0</code> step injection, chromatic "
        "turbulence + Fresnel Rytov + AO188 ADC, unmodulated <code>0 &lambda;/D</code> PyWFS). "
        "The only optical sensing change in "
        f"{lk.report('ao3k_scexao_2stage_fourier', 'DEFAULT-F (ao3k_scexao_2stage_fourier)')} "
        "relative to "
        f"{lk.report('ao3k_scexao_2stage_opt_ttm1hz', 'DEFAULT (ao3k_scexao_2stage_opt_ttm1hz)')} "
        "is replacing linear MVM with <code>cacao-fpsexec-pywfsfft</code> on both stages:</p>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>Closed-Loop Metric (30 s Science)</th>"
        "<th><code>DEFAULT</code> (Linear MVM)</th>"
        "<th><code>DEFAULT-F</code> (Cal-FFT-GN)</th>"
        "<th>Delta / Outcome</th>"
        "</tr></thead><tbody>"
        "<tr><td><strong>Vis I-Band (0.75 &mu;m) Long-Exp Strehl</strong></td><td><code>48.47%</code> (P95 <code>63.40%</code>)</td><td><strong><code>49.75%</code></strong> (P95 <strong><code>66.76%</code></strong>)</td><td><span class='pcg-tag-ok'>+1.28% (+3.36% P95)</span></td></tr>"
        "<tr><td>Vis Strehl &mdash; R0 / R1 / R2</td><td><code>48.0%</code> / <code>36.8%</code> / <code>60.5%</code></td><td><strong><code>49.0%</code></strong> / <strong><code>37.3%</code></strong> / <strong><code>62.9%</code></strong></td><td><span class='pcg-tag-ok'>Wins all 3 regimes (+2.4% R2)</span></td></tr>"
        "<tr><td>NIR H-Band (1.65 &mu;m) Long-Exp Strehl</td><td><code>84.12%</code> (R2 <code>88.9%</code>)</td><td><code>84.06%</code> (<strong>R2 <code>89.1%</code></strong>)</td><td>Matched (P95 <code>90.87%</code> vs <code>89.84%</code>)</td></tr>"
        "<tr><td><strong>H-Band Coro Mean Planet Contrast (5&ndash;20 &lambda;/D)</strong></td><td><code>1.04e-04</code> (Leak <code>6.85%</code>)</td><td><strong><code>9.63e-05</code></strong> (Leak <strong><code>6.74%</code></strong>)</td><td><span class='pcg-tag-ok'>&minus;7.4% deeper dark hole</span></td></tr>"
        "<tr><td>Coro Planet Contrast @ 10 / 15 &lambda;/D</td><td><code>1.46e-04</code> / <code>7.84e-05</code></td><td><strong><code>1.34e-04</code></strong> / <strong><code>6.37e-05</code></strong></td><td><span class='pcg-tag-ok'>&minus;8% / &minus;19% deeper</span></td></tr>"
        "<tr><td>Coro 5&sigma; Speckle Contrast @ 3 / 10 &lambda;/D</td><td><code>2.07e-03</code> / <code>8.84e-05</code></td><td><strong><code>1.83e-03</code></strong> / <strong><code>8.04e-05</code></strong></td><td><span class='pcg-tag-ok'>&minus;12% / &minus;9% deeper</span></td></tr>"
        "<tr><td><strong>Stage-1 <code>selfRM</code> On-Sky <code>g_opt</code> (OnSky/Cal)</strong></td><td><code>0.79</code> (Low <code>0.854</code>, High <code>0.798</code>)</td><td><strong><code>0.965</code></strong> (Low <strong><code>0.960</code></strong>, High <strong><code>0.847</code></strong>)</td><td><span class='pcg-tag-ok'>Near-unity optical gain</span></td></tr>"
        "<tr><td><strong>Stage-2 <code>selfRM</code> On-Sky <code>g_opt</code> (OnSky/Cal)</strong></td><td><code>0.61</code> (Low <code>0.482</code>, High <code>0.654</code>)</td><td><strong><code>0.943</code></strong> (Low <strong><code>0.899</code></strong>, High <strong><code>0.917</code></strong>)</td><td><span class='pcg-tag-ok'>+55% overall (+87% low-order)</span></td></tr>"
        "<tr><td>Stage-1 / Stage-2 EOF Pred Residual RMS</td><td><code>1.4666</code> / <code>0.0674</code></td><td><strong><code>0.5581</code></strong> / <strong><code>0.0343</code></strong></td><td><span class='pcg-tag-ok'>2.6&times; / 2.0&times; lower</span></td></tr>"
        "<tr><td>Stage-1 / Stage-2 <code>modalwhite</code> Recov WFE</td><td><code>9.7 nm (4.5%)</code> / <code>1.9 nm (2.0%)</code></td><td><strong><code>7.0 nm (3.2%)</code></strong> / <strong><code>1.9 nm (1.6%)</code></strong></td><td><span class='pcg-tag-ok'>&minus;28% Stg1 residual</span></td></tr>"
        "<tr><td><strong>Stage-1 Petal-Unwrap Control (<code>3:1@3.0</code>)</strong></td><td><code>5</code> jumps (<code>1</code> rb, 2 warmup wraps)</td><td><strong><code>1</code> jump</strong> (<code>0</code> rb, <code>0</code> aborts, <code>30 ms</code>)</td><td><span class='pcg-tag-ok'>Flawless 60 s stability</span></td></tr>"
        "<tr><td>PyWFS Reduced <code>&chi;&sup2;_&nu;</code> / Coherent SR</td><td>N/A (linear MVM)</td><td>Stg1 <code>0.87 / 1.000</code> &middot; Stg2 <code>1.06 / 0.861</code></td><td>Exact Poisson noise floor</td></tr>"
        "</tbody></table></div>\n"
        "<h3>Null-Space Regularization (<code>DEFAULT-F-NULL</code>), Faint-Star Flux Invariance &amp; Analytical PSFR</h3>\n"
        "<p>Under the current <code>D = 170 &mu;m</code> IP-S cone FPM + closed-loop Stage-3 LLOWFS "
        "configuration, "
        f"{lk.report('ao3k_scexao_2stage_fourier_rnull', 'DEFAULT-F-NULL (ao3k_scexao_2stage_fourier_rnull)')} "
        "enables <code>reg_mode = 1</code> (<code>R_null</code>, <code>lam_null = 0.35</code>, "
        "<code>flux_conserve = ON</code>), moving high-order photon-noise damping out of the "
        "reconstructor into explicit <code>mfilt</code> modal gains (<code>MGAIN_ALPHA = 3.80</code>) "
        "and publishing exact live <code>aolN_wfsRecGain</code> and <code>aolN_wfsRecVar</code> "
        "telemetry:</p>\n"
        '<div class="table-wrap" data-sortable="1">'
        "<table><thead><tr>"
        "<th>30 s Closed-Loop Metric (170 &mu;m Cone FPM)</th>"
        "<th><code>DEFAULT</code> (MVM)</th>"
        "<th><code>DEFAULT-F</code> (Laplacian)</th>"
        "<th><code>DEFAULT-F-NULL</code> (<code>R_null</code>)</th>"
        "</tr></thead><tbody>"
        "<tr><td><strong>Post-SCExAO Total WF RMS (30 s)</strong></td><td><code>159.4 nm</code></td><td><code>114.5 nm</code></td><td><strong><code>108.5 nm</code></strong> (<span class='pcg-tag-ok'>&minus;6.0 nm vs F</span>)</td></tr>"
        "<tr><td><strong>R1 (0.92&quot;, 1.35&times; Wind) Final WFE</strong></td><td><code>237.7 nm</code></td><td><code>145.2 nm</code></td><td><strong><code>122.4 nm</code></strong> (<span class='pcg-tag-ok'>&minus;22.8 nm vs F</span>)</td></tr>"
        "<tr><td>Stage-1 Petal-Unwrap (<code>3:1@3.0</code>)</td><td><code>4</code> jumps (<code>0</code> rb)</td><td><code>3</code> jumps (<code>0</code> rb)</td><td><strong><code>1</code> jump</strong> (<code>70 ms</code>, <code>0</code> rb)</td></tr>"
        "<tr><td>Stage-1 / Stage-2 <code>selfRM</code> On-Sky <code>g_opt</code></td><td><code>0.79 / 0.61</code></td><td><code>0.965 / 0.943</code></td><td><strong><code>1.008 / 0.948</code></strong> (High <code>0.947 / 0.956</code>)</td></tr>"
        "<tr><td>Live Reconstructor Gain <code>recgain_med</code></td><td>N/A</td><td><code>&lt; 1</code> (flux-dependent)</td><td><strong><code>1.0000</code></strong> (both stages, exact)</td></tr>"
        "<tr><td>Coro 5&sigma; Speckle @ 3 / 5 / 10 &lambda;/D</td><td><code>4.33e-4</code> / <code>3.33e-4</code> / <code>8.01e-5</code></td><td><code>4.15e-4</code> / <code>2.81e-4</code> / <code>6.70e-5</code></td><td><strong><code>4.10e-4</code></strong> / <strong><code>2.56e-4</code></strong> / <code>6.75e-5</code></td></tr>"
        "<tr><td>Stage-2 <code>modalwhite</code> Recov WFE</td><td><code>1.9 nm (2.0%)</code></td><td><code>1.9 nm (1.6%)</code></td><td><strong><code>1.7 nm (0.9%)</code></strong></td></tr>"
        "<tr><td>Faint-Star <code>selfRM</code> High-Order <code>g_opt</code> (<code>R = 9.5 / 11.0</code>)</td><td>Collapses</td><td><code>0.68 / 0.22</code> (Laplacian shrinkage)</td><td><strong><code>0.98 / 0.76</code></strong> (<span class='pcg-tag-ok'>+44% / 3.4&times;</span>)</td></tr>"
        "<tr><td>Analytical PSFR (<code>mlt.psfrecon</code>, <code>noise_src=analytical_recvar</code>)</td><td>Temporal <code>d4/70</code></td><td>Temporal <code>d4/70</code> (<code>56 nm</code> fake noise)</td><td><strong>Exact <code>31.0 nm</code> Fisher noise</strong> (<span class='pcg-tag-ok'>&minus;13% Vis / &minus;5% NIR halo err</span>)</td></tr>"
        "</tbody></table></div>\n"
        + _render_figure(
            "cal_fft_gn_optical_gain_vs_mvm.png",
            "Head-to-head 30 s closed-loop comparison of DEFAULT (Linear MVM) vs. DEFAULT-F "
            "(Cal-FFT-GN) on identical Subaru AO3k + SCExAO turbulence: (A, B) Stage-1 and Stage-2 "
            "per-mode selfRM on-sky optical gain ratio showing near-unity flatness across all 128 "
            "modes; (C) Visible I-band Strehl across R0, R1, R2, and 30 s long exposure; (D) H-band "
            "Lyot coronagraphic planet contrast and 5σ speckle floor from 3 to 25 λ/D.",
        )
        + _render_figure(
            "cal_fft_gn_reconstruction_gallery.png",
            "Live Cal-FFT-GN reconstructions produced by the compiled C11/AVX-512 solver on real "
            "DEFAULT-F telemetry frames: Stage-1 nominal J-band (top), Stage-2 nominal Vis (middle), "
            "and Stage-2 during the 3:1@3.0 (+1λ_J ≡ −2.47 rad) South-petal step (bottom). "
            "Whitened Poisson-RON residuals are pure white noise (χ²_ν = 0.86–0.96) and the "
            "reconstructed pupil phase preserves crisp Subaru V-spider discontinuities.",
        )
    )


def _render_sec8_commissioning(lk: _CalFftLinker) -> str:
    return (
        '<h2 id="commissioning">8. Running <code>DEFAULT-F</code>, Tuning &amp; Troubleshooting '
        f'{render_section_badges(["loop_operation", "calibration"])}</h2>\n'
        "<h3>One-Command End-to-End Reproduction</h3>\n"
        "<p>Run either the baseline <code>DEFAULT-F</code> (pixel Laplacian) or the unbiased "
        "<code>DEFAULT-F-NULL</code> (null-space <code>R_null</code> + explicit "
        "<code>wfsRecGain</code>/<code>wfsRecVar</code>) simulation (reusing existing response "
        "matrices from <code>_work/ao3k_scexao_rm</code>, or omit <code>--load-rm</code> to "
        "calibrate from scratch):</p>\n"
        "<pre><code>cd /home/guyon/src/cacao-work &amp;&amp; source env.sh\n"
        "# Baseline Cal-FFT-GN (pixel Laplacian):\n"
        "./scripts/run-ao3k-scexao.sh --preset DEFAULT-F --load-rm _work/ao3k_scexao_rm\n\n"
        "# Null-space regularized Cal-FFT-GN (R_null + analytical PSFR noise covariance):\n"
        "./scripts/run-ao3k-scexao.sh --preset DEFAULT-F-NULL --load-rm _work/ao3k_scexao_rm</code></pre>\n"
        "<p>Key runner CLI overrides (all indexed in the "
        "<a href='../reference/index.html'>Options Reference</a>):</p>\n"
        "<ul>\n"
        f"<li>{lk.flag('--wfs-recon')} <code>fft|mvm</code> (or per-stage <code>--wfs1-recon</code> / "
        "<code>--wfs2-recon</code>): select Cal-FFT-GN or linear MVM independently per stage.</li>\n"
        f"<li>{lk.flag('--fft-reg-mode')} <code>0|1</code>, {lk.flag('--fft-lam-null')} <code>0.35</code>, "
        f"{lk.flag('--fft-faint-max')} <code>0.0</code>, {lk.flag('--fft-no-flux-cons')}: toggle "
        "null-space <code>R_null</code> regularization, optional faint-star modal safety floor, and "
        "flux-conserving Fisher weights.</li>\n"
        f"<li>{lk.flag('--fft-hotstart')} <code>0|1|2|3</code>, {lk.flag('--fft-ngn-rti')}, "
        f"{lk.flag('--fft-ncg-rti')}, {lk.flag('--fft-gamma')}, {lk.flag('--fft-eof-beta')}, "
        f"{lk.flag('--fft-chi2-thr')}, {lk.flag('--fft-ws-jacobi')}, {lk.flag('--fft-ws-ema')}: "
        "switch between Cold TURBO (<code>0</code>) and RTI modes (<code>1&ndash;3</code>).</li>\n"
        f"<li>{lk.flag('--fft-lap1')}, {lk.flag('--fft-lap2')}, {lk.flag('--fft-l2')}: adjust "
        "legacy spider-aware Laplacian (<code>reg_mode=0</code>) &amp; weak L2 weights.</li>\n"
        f"<li>{lk.flag('--fft-alpha-ema')} <code>0.04</code>, {lk.flag('--fft-threads')} <code>8</code>, "
        f"{lk.flag('--fft-pub-phi')}, {lk.flag('--fft-solve-amp')}: control causal halo smoothing, "
        "AVX-512 thread count, 2D phase stream output, and joint scintillation amplitude solving.</li>\n"
        "</ul>\n"
        "<h3>Observing-Regime Tuning Presets</h3>\n"
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Target / Regime</th>"
        "<th><code>hotstart_mode</code></th>"
        "<th><code>lam_lap</code> (Stg1 / Stg2)</th>"
        "<th><code>alpha_ema</code></th>"
        "<th>Notes</th>"
        "</tr></thead><tbody>"
        "<tr><td><strong>Bright / Nominal ExAO (m &le; 8, <code>DEFAULT-F</code>)</strong></td><td><code>0</code> (Cold TURBO)</td><td><code>2.20 / 2.20</code></td><td><code>0.04</code></td><td class='wrap-cell'>Maximum optical-gain flatness, zero temporal memory bias, best Vis SR &amp; dark-hole contrast.</td></tr>"
        "<tr><td><strong>Ultra-High-Speed 2 kHz Hardware RTI</strong></td><td><code>1</code> or <code>2</code> (RTI <code>1&times;3</code>)</td><td><code>2.00 / 2.00</code></td><td><code>0.04</code></td><td class='wrap-cell'><code>0.32&ndash;0.61 ms</code> wall solve time; set <code>chi2_cold_thr = 2.0</code> for instant Cold TURBO shock rescue.</td></tr>"
        "<tr><td><strong>Faint Guide Star (m = 10&ndash;12, &lt;3k ph/fr)</strong></td><td><code>0</code> or <code>1</code></td><td><code>4.00 / 4.00</code></td><td><code>0.02</code></td><td class='wrap-cell'>Higher <code>lam_lap</code> suppresses high-order Poisson noise; slower <code>alpha_ema</code> stabilizes halo estimate.</td></tr>"
        "<tr><td><strong>Very High Flux Lab / Bright Star (&gt;100k ph/fr)</strong></td><td><code>0</code></td><td><code>0.80 / 0.80</code></td><td><code>0.05</code></td><td class='wrap-cell'>Fisher weight scales with flux <code>&Phi;</code>; lower <code>lam_lap</code> keeps high-order modes at ~1.00 without <code>modalog</code> boost.</td></tr>"
        "</tbody></table></div>\n"
        "<h3>Diagnostics &amp; Troubleshooting Cookbook</h3>\n"
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Symptom</th><th>Primary Diagnostic</th><th>Root Cause &amp; Fix</th>"
        "</tr></thead><tbody>"
        "<tr><td>Sustained <code>.out.chi2 &gt; 2.0</code> on quiet frames</td><td>Check <code>pyWFSfft.out.chi2</code> &amp; <code>cal_meta.json</code></td><td class='wrap-cell'>Verify <code>flat_corr &gt; 0.999</code>, dark subtraction (<code>aolN_imWFS0</code> positive counts), and <code>use_alpha = ON</code>.</td></tr>"
        "<tr><td>Stage-2 high-order rolloff or low <code>selfRM</code></td><td>Inspect <code>selfrm_summary_2x4.png</code></td><td class='wrap-cell'>Check <code>lam_lap</code> vs. frame flux <code>.out.flux_ph</code>; enable warmup-only <code>ONLINE_OG1=1</code> on Stage 1 so PSOL matches regularized high-order gain.</td></tr>"
        "<tr><td>Stage-2 Vernier sign flip during <code>&plusmn;1 &lambda;_J</code> wrap</td><td>Check <code>petal_ctrl_summary_3x2.png</code></td><td class='wrap-cell'>Ensure coarse-level halo propagation is active (<code>use_alpha = ON</code>) and <code>--null-petals</code> is <em>not</em> passed to Stage-2 <code>calib_pywfs_fft.py</code>.</td></tr>"
        "<tr><td>Higher wall latency at 2 threads than 1 thread</td><td>Check <code>.out.dt_us</code> &amp; <code>.base_cpu</code></td><td class='wrap-cell'>Ensure <code>base_cpu = -1</code> (same-CCD pinning). For <code>120&times;120</code> grids, 1 thread avoids spin-barrier overhead; for <code>160&times;160</code>, 4&ndash;6 pinned threads scale cleanly.</td></tr>"
        "</tbody></table></div>"
    )


def _render_sec9_references(lk: _CalFftLinker) -> str:
    deff_href = (
        "../ao3k_scexao_2stage_fourier/index.html"
        if "ao3k_scexao_2stage_fourier" in lk.staged_slugs
        else "../simulations/index.html"
    )
    rnull_href = (
        "../ao3k_scexao_2stage_fourier_rnull/index.html"
        if "ao3k_scexao_2stage_fourier_rnull" in lk.staged_slugs
        else "../simulations/index.html"
    )
    def_href = (
        "../ao3k_scexao_2stage_opt_ttm1hz/index.html"
        if "ao3k_scexao_2stage_opt_ttm1hz" in lk.staged_slugs
        else "../simulations/index.html"
    )
    return (
        '<h2 id="references">9. Live Reports, Source Files &amp; Related Guides</h2>\n'
        '<div class="subpage-grid">\n'
        f'<a class="subpage-card" href="{deff_href}">'
        "<div><h3>DEFAULT-F Full Simulation Report</h3>"
        "<p>Complete 30 s + 30 s AO3k + SCExAO closed-loop results with Cal-FFT-GN on both "
        "stages, interactive optical/runtime/EOF explorers, movies, and PyWFS telemetry.</p></div>"
        '<span class="subpage-cta">Open DEFAULT-F Report &rarr;</span></a>\n'
        f'<a class="subpage-card" href="{rnull_href}">'
        "<div><h3>DEFAULT-F-NULL (R_null) Full Simulation Report</h3>"
        "<p>Null-space regularized Cal-FFT-GN (<code>reg_mode=1</code>, zero in-band bias, "
        "flux-invariant unity optical gain, and analytical <code>wfsRecVar</code> PSFR denoising).</p></div>"
        '<span class="subpage-cta">Open DEFAULT-F-NULL Report &rarr;</span></a>\n'
        f'<a class="subpage-card" href="{def_href}">'
        "<div><h3>DEFAULT Baseline Report (Linear MVM)</h3>"
        "<p>Exact matched 30 s + 30 s linear-reconstructor baseline under identical turbulence, "
        "wind bursts, vibrations, and petaling for side-by-side comparison.</p></div>"
        '<span class="subpage-cta">Open DEFAULT Baseline &rarr;</span></a>\n'
        '<a class="subpage-card" href="../predictive-control/index.html">'
        "<div><h3>CACAO Predictive Control Guide</h3>"
        "<p>Detailed manual for PSOL, Diagonal AR(P), Cross-Mode Block-EOF, and Cascaded "
        "Self-Learning that run downstream of Cal-FFT-GN.</p></div>"
        '<span class="subpage-cta">Open Predictive Control Guide &rarr;</span></a>\n'
        '<a class="subpage-card" href="../reference/index.html">'
        "<div><h3>Full FPS &amp; CLI Options Reference</h3>"
        "<p>Searchable reference for every <code>pyWFSfft</code> FPS parameter, "
        "<code>--fft-*</code> runner flag, and <code>.bench</code> optical key.</p></div>"
        '<span class="subpage-cta">Open Options Reference &rarr;</span></a>\n'
        "</div>\n"
        "<h3>Implementation Source Files</h3>\n"
        "<ul>\n"
        "<li><strong>Generic C11 MILK FPS compute units (<code>cacao/pyramidWFStools/</code>):</strong> "
        "<code>pyWFSfftcal.c</code> (<code>cacao-fpsexec-pywfsfftcal</code>), "
        "<code>pyWFSfft.c</code> (<code>cacao-fpsexec-pywfsfft</code>), "
        "<code>pywfs_fft_core.h</code> (AVX-512 + portable <code>FFTW3F</code>), "
        "<code>pywfs_fft_avx512.h</code>, "
        "<code>commands.d/pyrwfs.bash</code> (<code>pyrwfs.fftcal</code>, <code>pyrwfs.fft_start</code>), "
        "<code>scripts/cacao-pyrwfs-{fftcal,fft}</code>, and "
        "<code>tests/test_pywfs_fft.py</code>.</li>\n"
        "<li><strong>2-Stage loop integration &amp; reference scripts (<code>cacao-work</code>):</strong> "
        "<code>benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk</code>, "
        "<code>benches/ao3k_scexao/sim-ao3k-scexao.milk</code>, "
        "<code>benches/ao3k_scexao/petal_unwrap.calc</code>, and "
        "<code>benches/ao3k_scexao/calib_pywfs_fft.py</code> (Python reference).</li>\n"
        "<li><strong>Native reporting &amp; figure generation:</strong> "
        "<code>cacaosim/scripts/ao_report/{tlm_loaders.py,cli.py,markdown.py}</code> and "
        "<code>cacao-work/scripts/build-cal-fft-gn-figures.py</code>.</li>\n"
        "</ul>"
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
        has_mermaid=True,
        footer_right="Cal-FFT-GN Nonlinear 2D-FFT Gauss-Newton PyWFS Reconstructor · cacao-fpsexec-pywfsfft",
    )
