#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dedicated per-simulation Modal Variance Budget sub-page (<slug>/modalbudget.html)."""

from __future__ import annotations

import html
from pathlib import Path

from ..constants import friendly_figure_caption
from ..extractors.common import human_bytes
from ..markdown.sim_split import extract_toc_html, extract_toc_items
from .fragments import kpi_card, render_section_badges
from .sim_shell import render_sim_page_shell


def extract_modalbudget_stage_map(mb_data: object) -> dict[str, dict[str, object]]:
    """Return {'stage1': {...}, 'stage2': {...}} for stages with numeric modalbudget metrics."""
    if not isinstance(mb_data, dict):
        return {}
    raw_stages = mb_data.get("stages")
    src = raw_stages if isinstance(raw_stages, dict) else mb_data
    out: dict[str, dict[str, object]] = {}
    for sk in ("stage1", "stage2"):
        st = src.get(sk)
        if isinstance(st, dict) and isinstance(st.get("tot_sky_nm"), (int, float)):
            out[sk] = st
    return out


def _fmt_num(
    st: dict[str, object] | None,
    key: str,
    digits: int = 2,
    signed: bool = False,
    suffix: str = "",
) -> str:
    if not isinstance(st, dict):
        return "&mdash;"
    val = st.get(key)
    if not isinstance(val, (int, float)):
        return "&mdash;"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return f"<code>{fmt.format(float(val))}{suffix}</code>"


def _build_kpi_strip(stages: dict[str, dict[str, object]]) -> str:
    cards: list[str] = []
    for sk, lbl in (("stage1", "Stage 1 (AO3k)"), ("stage2", "Stage 2 (SCExAO)")):
        st = stages.get(sk)
        if not isinstance(st, dict):
            continue
        tot = float(st.get("tot_sky_nm", 0.0) or 0.0)
        phot = float(st.get("phot_nm", 0.0) or 0.0)
        ron = float(st.get("ron_nm", 0.0) or 0.0)
        lag = float(st.get("lag_pred_nm", 0.0) or 0.0)
        dc = float(st.get("dc_leak_nm", 0.0) or 0.0)
        vib = float(st.get("vib_nm", 0.0) or 0.0)
        nopf = float(st.get("nopf_tot_nm", 0.0) or 0.0)
        red_pct = float(st.get("pf_var_red_pct", 0.0) or 0.0)
        clos = float(st.get("closure_ratio", 1.0) or 1.0)
        ef = float(st.get("emp_vs_fisher", 0.0) or 0.0)
        ms = float(st.get("solve_ms_med", 0.0) or 0.0)
        nm = int(st.get("n_modes", 0) or 0)
        fs = float(st.get("fs_hz", 0.0) or 0.0)
        eta = float(st.get("eta_phot", 1.0) or 1.0)

        cards.append(
            kpi_card(
                f"{lbl} Total Telemetry Sky RMS",
                f"{tot:.2f} nm",
                f"{nm} modes @ {fs:.0f} Hz | No-PF {nopf:.1f} nm (&minus;{red_pct:.1f}% var)",
            )
        )
        cards.append(
            kpi_card(
                f"{lbl} Noise (Phot / RON)",
                f"{phot:.1f} / {ron:.1f} nm",
                f"&eta;_phot = {eta:.3f} | xEOF {float(st.get('noise_xeof_nm', 0.0)):.2f} nm",
            )
        )
        cards.append(
            kpi_card(
                f"{lbl} Dynamic (Lag / DC / Vib)",
                f"{lag:.1f} / {dc:.1f} / {vib:.1f} nm",
                f"Overshoot {float(st.get('overshoot_nm', 0.0)):.1f} nm | &mu;_med={float(st.get('mu_med', 0.0)):.2f}",
            )
        )
        cards.append(
            kpi_card(
                f"{lbl} Spectral Closure &amp; Speed",
                f"{clos:.4f} &middot; {ms:.2f} ms/sl",
                f"Emp/Fisher {ef:.3f} | WFS &rho;(d) {float(st.get('wfs_rho_d', 0.0)):+.4f}",
            )
        )
    return f'<div class="kpi-grid">{"".join(cards)}</div>' if cards else ""


def _build_figures_section(out_slug_dir: Path) -> str:
    figs: list[str] = []
    for fname in ("modalbudget_timetrace_3x2.png", "modalbudget_modal_2d.png"):
        if not (out_slug_dir / fname).is_file():
            continue
        raw_cap = friendly_figure_caption(fname)
        cap = html.escape(raw_cap, quote=False)
        figs.append(
            f'<figure class="report-figure">'
            f'<a href="{fname}" class="lightbox-trigger" '
            f'data-caption="{html.escape(raw_cap, quote=True)}" target="_blank" rel="noopener">'
            f'<img src="{fname}" alt="{cap}" loading="lazy"></a>'
            f"<figcaption>{cap}</figcaption></figure>"
        )
    if not figs:
        return ""
    return (
        '<h2 id="mb-figures">Time-Evolution, Per-Mode &amp; Half-Plane 2D Spatial-Frequency Maps '
        f'{render_section_badges(["analysis"])}</h2>\n'
        + "\n\n".join(figs)
    )


def _build_full_metrics_table(stages: dict[str, dict[str, object]]) -> str:
    s1 = stages.get("stage1")
    s2 = stages.get("stage2")
    if not s1 and not s2:
        return ""

    specs: list[tuple[str, str, int, bool, str, str]] = [
        ("Control Modes Analyzed", "n_modes", 0, False, "", "Total modal basis count N_modes"),
        ("Loop Frame Rate", "fs_hz", 0, False, " Hz", "Telemetry frame rate f_s"),
        ("Total Estimated On-Sky RMS", "tot_sky_nm", 2, False, " nm", "Quadrature sum of Phot, RON, Lag/Pred, DC/Leak, Vib & Probe"),
        ("Photon Noise RMS", "phot_nm", 2, False, " nm", "Closed-loop propagated photon shot noise (self + cross-EOF)"),
        ("Readout Noise RMS", "ron_nm", 2, False, " nm", "Closed-loop propagated detector readout noise"),
        ("Temporal Lag / Prediction Error RMS", "lag_pred_nm", 2, False, " nm", "Unbiased broadband dynamical residual after DC/leak & narrowband vib"),
        ("DC / Integrator Leak Residual RMS", "dc_leak_nm", 2, False, " nm", "Low-frequency residual below integrator leak corner (1-alpha)/(2pi)*fs"),
        ("Narrowband Vibration Excess RMS", "vib_nm", 2, False, " nm", "Bonferroni-guarded spectral lines above broadband continuum"),
        ("Exogenous Probe Injection RMS", "probe_nm", 2, False, " nm", "On-sky disturbance from optional exogenous DM probe"),
        ("Servo Waterbed Overshoot (subset)", "overshoot_nm", 2, False, " nm", "Portion of dynamical residual where |S_comb(f)|^2 > 1"),
        ("Cross-Mode EOF Injected Noise", "noise_xeof_nm", 2, False, " nm", "Off-diagonal EOF (Dx/Dy + low-order core / block) white noise"),
        ("Counterfactual No-PF Total RMS", "nopf_tot_nm", 2, False, " nm", "Integrator-only residual RMS at live (g, alpha) without PF"),
        ("Counterfactual No-PF Lag RMS", "nopf_lag_nm", 2, False, " nm", "Integrator-only temporal lag residual without PF"),
        ("Counterfactual No-PF Noise RMS", "nopf_noise_nm", 2, False, " nm", "Integrator-only propagated measurement noise without PF"),
        ("Predictive Variance Reduction", "pf_var_red_pct", 1, False, "%", "100 * (Var_NoPF - Var_Sky) / Var_NoPF"),
        ("Observed Closed-Loop WFS RMS", "wfs_obs_nm", 2, False, " nm", "Direct Parseval integral of closed-loop WFS PSD"),
        ("Model Closed-Loop WFS RMS", "wfs_mod_nm", 2, False, " nm", "Transfer-function predicted WFS RMS |S_int|^2 P_eff"),
        ("Spectral Closure Ratio", "closure_ratio", 4, False, "", "WFS_obs / WFS_mod (1.000 certifies linear transfer-function accuracy)"),
        ("Empirical HF / Fisher Noise Ratio", "emp_vs_fisher", 3, False, "", "Median empirical HF OL white noise / calibrated Fisher wfsRecVar"),
        ("Median WFS Lag-d Autocorrelation", "wfs_rho_d", 4, True, "", "Signed lag-ceil(tau) WFS autocorrelation (flags OG/latency mismatch)"),
        ("Photon Noise Variance Fraction", "eta_phot", 3, False, "", "i_bar / (i_bar + ron^2) using participation-ratio n_det_lit"),
        ("Median Live Controller (g / alpha / mu)", "mu_med", 3, False, "", "Steady-state median predictive mix mu (g & alpha in CSV)"),
        ("C Engine Solve Latency (median)", "solve_ms_med", 2, False, " ms/sl", "Wall-clock C+OpenMP compute time per 256-frame slice"),
        ("C Engine Solve Latency (p95)", "solve_ms_p95", 2, False, " ms/sl", "95th-percentile per-slice compute latency"),
    ]

    rows: list[str] = []
    for label, key, digits, signed, suffix, note in specs:
        rows.append(
            "<tr>"
            f"<td><strong>{html.escape(label, quote=False)}</strong></td>"
            f'<td style="text-align:right;">{_fmt_num(s1, key, digits, signed, suffix)}</td>'
            f'<td style="text-align:right;">{_fmt_num(s2, key, digits, signed, suffix)}</td>'
            f'<td class="muted wrap-cell">{html.escape(note, quote=False)}</td>'
            "</tr>"
        )

    return (
        '<h2 id="mb-metrics-table">Steady-State Error Budget Summary '
        f'{render_section_badges(["analysis"])}</h2>\n'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Metric</th>"
        "<th>Stage 1 (AO3k)</th>"
        "<th>Stage 2 (SCExAO)</th>"
        "<th>Physical Definition</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _build_radial_bands_table(stages: dict[str, dict[str, object]]) -> str:
    rows: list[str] = []
    for sk, st_lbl in (("stage1", "Stage 1 (AO3k)"), ("stage2", "Stage 2 (SCExAO)")):
        st = stages.get(sk)
        if not isinstance(st, dict):
            continue
        bands = st.get("bands")
        if not isinstance(bands, list) or not bands:
            continue
        for bi, b in enumerate(bands):
            if not isinstance(b, dict):
                continue
            stg_cell = f"<strong>{st_lbl}</strong>" if bi == 0 else ""
            rows.append(
                "<tr>"
                f"<td>{stg_cell}</td>"
                f"<td><code>{html.escape(str(b.get('label', '')), quote=False)}</code></td>"
                f'<td style="text-align:right;"><strong><code>{float(b.get("tot_nm", 0.0)):.2f}</code></strong></td>'
                f'<td style="text-align:right;"><code>{float(b.get("phot_nm", 0.0)):.2f}</code></td>'
                f'<td style="text-align:right;"><code>{float(b.get("ron_nm", 0.0)):.2f}</code></td>'
                f'<td style="text-align:right;"><code>{float(b.get("lag_nm", 0.0)):.2f}</code></td>'
                "</tr>"
            )
    if not rows:
        return ""
    return (
        '<h2 id="mb-radial-bands">Radial Spatial-Frequency Mode Band Breakdown [nm OPD] '
        f'{render_section_badges(["analysis"])}</h2>\n'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Loop Stage</th>"
        "<th>Mode Band</th>"
        "<th>Total Sky [nm]</th>"
        "<th>Photon [nm]</th>"
        "<th>RON [nm]</th>"
        "<th>Lag / Pred [nm]</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _build_artifacts_section(out_slug_dir: Path) -> str:
    candidates = [
        ("modalbudget_stats.json", "Structured per-stage steady-state variance breakdown & radial band metrics (JSON)"),
        ("modalbudget_timetrace_3x2.png", "Time-evolving stacked variance, component RMS vs No-PF & closure QA (PNG)"),
        ("modalbudget_modal_2d.png", "Per-mode budget, Time x Mode bottleneck & kx >= 0 half-plane 2D maps (PNG)"),
        ("modalbudget_stg1.csv", "Stage-1 slice-by-slice modal variance budget time trace (CSV)"),
        ("modalbudget_stg2.csv", "Stage-2 slice-by-slice modal variance budget time trace (CSV)"),
        ("modalbudget_stg1_pm.fits", "Stage-1 steady-state per-mode [NBmode x 14] variance table [nm^2] (FITS)"),
        ("modalbudget_stg2_pm.fits", "Stage-2 steady-state per-mode [NBmode x 14] variance table [nm^2] (FITS)"),
        ("modalbudget_stg1_wf.fits", "Stage-1 [NBmode x Nslices x 4] time-mode waterfall [nm^2] (FITS)"),
        ("modalbudget_stg2_wf.fits", "Stage-2 [NBmode x Nslices x 4] time-mode waterfall [nm^2] (FITS)"),
    ]
    rows: list[str] = []
    for fname, desc in candidates:
        p = out_slug_dir / fname
        if not p.is_file():
            continue
        sz = human_bytes(p.stat().st_size)
        rows.append(
            f'<tr><td><a href="{fname}"><code>{fname}</code></a></td>'
            f"<td>{html.escape(desc, quote=False)}</td>"
            f'<td style="text-align:right;"><code>{sz}</code></td></tr>'
        )
    if not rows:
        return ""
    return (
        '<h2 id="mb-artifacts">Modal Budget Data Artifacts</h2>\n'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>File</th><th>Description</th><th>Size</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _build_method_reference() -> str:
    return (
        '<h2 id="mb-reference">Methodology &amp; Interpretation</h2>\n'
        "<ul>\n"
        "<li><strong>2-Band Parseval Multi-Resolution PSD:</strong> Combines a rolling 50%-overlap Hann Welch "
        "spectrum at full loop rate (256-frame slices) with a 16&times; decimated, <code>sinc<sup>&minus;2</sup></code>-"
        "deconvolved low-frequency ring buffer (0.49 Hz resolution at 1 kHz) so DC/leak corners, vibrations, and "
        "broadband white noise conserve total variance identically.</li>\n"
        "<li><strong>Exact Closed-Loop Noise &amp; Dynamic Propagation:</strong> Uses live per-mode controller states "
        "(<code>g, &alpha;, &mu;</code>), plant latency <code>H(e<sup>i&omega;</sup>)</code>, and cached BLAS-SGEMM "
        "EOF frequency responses (including off-diagonal translation <code>[D<sub>x</sub>, D<sub>y</sub>]</code> and "
        "low-order coupled core cross-mode noise) to separate propagated white noise (split into photon vs. RON via "
        "<code>&eta;<sub>phot</sub> = &imacr; / (&imacr; + &sigma;<sub>RON</sub><sup>2</sup>)</code>) from unbiased "
        "signed-sum broadband lag/prediction error, DC/leak, and Bonferroni-guarded narrowband vibrations.</li>\n"
        "<li><strong>Why Half-Plane (<code>k<sub>x</sub> &ge; 0</code>) 2D Maps:</strong> Real DM modes obey Hermitian "
        "point-inversion symmetry <code>(k<sub>x</sub>, k<sub>y</sub>) &harr; (&minus;k<sub>x</sub>, &minus;k<sub>y</sub>)</code> "
        "(2-fold, not 4-fold). Plotting <code>k<sub>x</sub> &isin; [0, k<sub>max</sub>], k<sub>y</sub> &isin; [&minus;k<sub>max</sub>, +k<sub>max</sub>]</code> "
        "eliminates the redundant inverted copy while preserving the distinct Q1 vs. Q4 orientations needed to inspect "
        "wind-driven lag butterflies <code>&prop; (k&middot;v)<sup>2</sup></code> and asymmetric pupil/WFS features.</li>\n"
        "<li><strong>Model-Health Self-Checks:</strong> Linear closure <code>WFS<sub>obs</sub> / WFS<sub>mod</sub> &approx; 1.00</code> "
        "certifies that the transfer-function decomposition matches actual closed-loop telemetry; deviations in "
        "<code>Emp/Fisher</code> or signed lag-<code>d</code> autocorrelation <code>&rho;(d)</code> flag unmodeled "
        "optical-gain drop, nonlinearity, or latency drift.</li>\n"
        "</ul>"
    )


def build_sim_modalbudget_html(
    *,
    slug: str,
    title: str,
    domain_id: str,
    hierarchy: dict[str, object],
    modalbudget_data: dict[str, object],
    out_slug_dir: Path,
    has_compute_report: bool,
    has_pyrwfs_report: bool = False,
    has_eof_report: bool = False,
    has_modalwhite_report: bool = False,
    updated_utc: str,
) -> str:
    """Build the dedicated per-simulation Modal Variance Budget page (<slug>/modalbudget.html)."""
    stages = extract_modalbudget_stage_map(modalbudget_data)

    eof_chip = (
        '<a class="sim-crosslink-chip" href="eof.html">'
        "<strong>EOF Predictor &rarr;</strong> "
        "<span>cluster library, held-out &Delta;Var &amp; 3D predictive tensor</span></a>"
        if has_eof_report
        else ""
    )
    mw_chip = (
        '<a class="sim-crosslink-chip" href="modalwhite.html">'
        "<strong>Modal Whiteness &rarr;</strong> "
        "<span>MA(d&minus;1) cliff, temporal/cross-mode correlation &amp; supervisory alerts</span></a>"
        if has_modalwhite_report
        else ""
    )
    crosslinks = (
        '<div class="sim-crosslink-strip" aria-label="Related modal budget views">\n'
        '<a class="sim-crosslink-chip" href="optical.html">'
        "<strong>Optical Performance &rarr;</strong> "
        "<span>ground-truth WFE/Strehl time series, PSF &amp; selfRM optical gain</span></a>\n"
        f"{eof_chip}\n"
        f"{mw_chip}\n"
        '<a class="sim-crosslink-chip" href="config.html">'
        "<strong>Configuration &rarr;</strong> "
        "<span>optical bench, turbulence/wind/vibration drivers &amp; calibration</span></a>\n"
        "</div>"
    )

    intro = (
        "<p>Quantitative, telemetry-only per-mode and time-evolving residual variance breakdown computed "
        "by CACAO&rsquo;s speed-optimized C+OpenMP engine (<code>cacao-modalbudget-replay</code> / "
        "<code>cacao-fpsexec-modalbudget</code>, <code>AOloopControl/modalbudget/</code>). Decomposes "
        "closed-loop in-basis wavefront variance into photon noise, readout noise, temporal lag / "
        "prediction error, DC/leak, narrowband vibrations, servo overshoot, and cross-mode EOF noise "
        "alongside counterfactual integrator-only (no-PF) performance and live spectral closure QA.</p>"
    )

    raw_body = "\n\n".join(
        p
        for p in (
            f"<h1>{html.escape(title, quote=False)} &middot; Modal Variance Budget</h1>",
            intro,
            crosslinks,
            _build_kpi_strip(stages),
            _build_figures_section(out_slug_dir),
            _build_full_metrics_table(stages),
            _build_radial_bands_table(stages),
            _build_artifacts_section(out_slug_dir),
            _build_method_reference(),
        )
        if p
    )
    toc = extract_toc_html(raw_body)
    if toc:
        h1_end = raw_body.find("</h1>") + 5
        raw_body = raw_body[:h1_end] + "\n\n" + toc + "\n\n" + raw_body[h1_end:]
    toc_items = extract_toc_items(raw_body)

    return render_sim_page_shell(
        title=f"{title} — Modal Variance Budget",
        slug=slug,
        domain_id=domain_id,
        hierarchy=hierarchy,
        active_tab="modalbudget",
        has_compute_report=has_compute_report,
        has_pyrwfs_report=has_pyrwfs_report,
        has_eof_report=has_eof_report,
        has_modalwhite_report=has_modalwhite_report,
        has_modalbudget_report=True,
        body_html=raw_body,
        toc_items=toc_items,
        page_scripts=(),
        has_mermaid=False,
        updated_utc=updated_utc,
    )
