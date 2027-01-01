#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simulation Overview hub page renderer (<slug>/index.html)."""

from __future__ import annotations

import html
from pathlib import Path

from ..extractors.common import (
    is_default_bright_simulation_meta,
    is_default_bright_slow_simulation_meta,
    is_default_f_simulation_meta,
    is_default_faint_simulation_meta,
    is_default_simulation_meta,
    is_default_slow_simulation_meta,
    is_stage1_simulation_meta,
)
from ..markdown.sim_split import extract_toc_items
from .fragments import (
    build_telemetry_files_section,
    kpi_card,
    mermaid_cat_classdefs,
    render_category_legend_html,
    render_default_bright_sim_badge,
    render_default_bright_slow_sim_badge,
    render_default_f_sim_badge,
    render_default_faint_sim_badge,
    render_default_sim_badge,
    render_default_slow_sim_badge,
    render_domain_badge,
    render_stage1_sim_badge,
    render_standard_sim_badge,
)
from .interactive_widgets import render_optical_bench_widget
from .sim_shell import render_sim_page_shell
from .turbulence import render_sim_turbulence_card


def _dynamic_sim_mermaid(
    metrics_data: dict[str, object],
    params: dict[str, str],
) -> str:
    pc = metrics_data.get("predictive_control")
    pc_on = bool(isinstance(pc, dict) and pc.get("enabled"))
    pf_mode = str(pc.get("pf_mode", "ar")).upper() if isinstance(pc, dict) else "AR"
    pf_ord = int(pc.get("pf_order", 8)) if isinstance(pc, dict) else 8
    pf_blk = int(pc.get("pf_blocksize", 128)) if isinstance(pc, dict) else 128
    stg2_closed = params.get("stage2", "CLOSED") != "OPEN"
    lo_closed = params.get("llowfs", "CLOSED") == "CLOSED"
    c2d_on = bool(
        isinstance(metrics_data.get("calib_2wfs1dm"), dict)
        and metrics_data["calib_2wfs1dm"].get("enabled")  # type: ignore[union-attr]
    )
    wfs_r = str(params.get("wfs_recon") or "")
    fft_on = ("Fourier" in wfs_r) or isinstance(metrics_data.get("pywfsfft"), dict)
    preshaper_on = (
        params.get("dm1_preshaper", "OFF") != "OFF"
        or bool(metrics_data.get("dm1_preshaper"))
    )
    mopt_on = params.get("modalopt") == "ON" or isinstance(metrics_data.get("modalopt"), dict)
    cm_on = params.get("cmodes_enable") == "ON" or isinstance(metrics_data.get("cmodes"), dict)
    cm2_on = params.get("cmodes_stage2") == "ON"
    petal_on = (
        params.get("petal_ctrl") == "ON"
        or isinstance(metrics_data.get("petal_ctrl"), dict)
    )
    pf_txt = (
        f"Block-EOF(B={pf_blk},P={pf_ord})" if pf_mode == "EOF" else f"Diag AR({pf_ord})"
    )
    pf_edge = f'    MF1 -. "PSOL {pf_txt}" .-> DM1\n' if pc_on else ""
    w1_recon = "<br/>Cal-FFT-GN (pywfsfft)" if fft_on else ""
    w2_recon = "<br/>Cal-FFT-GN (pywfsfft)" if fft_on else ""
    mf1_extra_parts = [p for p, on in (("ModalOpt", mopt_on), ("CMODES", cm_on)) if on]
    mf1_lbl = "mfilt-1" + (f"<br/>{' + '.join(mf1_extra_parts)}" if mf1_extra_parts else "")
    mf2_extra_parts = [p for p, on in (("ModalOpt", mopt_on), ("CMODES", cm2_on)) if on]
    mf2_lbl = "mfilt-2" + (f"<br/>{' + '.join(mf2_extra_parts)}" if mf2_extra_parts else "")
    w1_hz_s = str(params.get("wfs1_rate") or "").strip()
    w1_rate_lbl = "1 kHz" if (not w1_hz_s or w1_hz_s in ("1000 Hz", "1000.0 Hz")) else w1_hz_s
    w2_hz_s = str(params.get("wfs2_rate") or "").strip()
    w2_rate_lbl = "2 kHz" if (not w2_hz_s or w2_hz_s in ("2000 Hz", "2000.0 Hz")) else w2_hz_s
    mr1_on = params.get("mr_dm1") == "ON"
    dm1_parts = ["DM1 64x64"]
    if mr1_on:
        dm1_parts.append("+ MR-DM1 1 kHz")
    if preshaper_on:
        dm1_parts.append("+ dmpreshaper")
    dm1_lbl = "<br/>".join(dm1_parts)
    petal_block = (
        '    W1 -.-> PETAL["petal-1<br/>dm01disp06"]:::cat_loop_operation --> DM1\n'
        if petal_on
        else ""
    )
    s2_flow = (
        f'    SIM --> W2["Stage 2 SCExAO<br/>{html.escape(w2_rate_lbl, quote=False)} '
        f'Vis-PyWFS{w2_recon}"]:::cat_loop_operation\n'
        f'    W2 --> MF2["{mf2_lbl}"]:::cat_loop_operation --> '
        'DM2["DM2 50x50"]:::cat_loop_operation --> SIM\n'
        if stg2_closed
        else '    SIM --> W2["Stage 2 SCExAO<br/>OPEN (--no-stage2)"]:::cat_loop_operation\n'
    )
    lo_txt = "Stage 3 LLOWFS<br/>500 Hz CLOSED" if lo_closed else "Stage 3 LLOWFS<br/>OPEN"
    coro_fpm = str(params.get("coro_fpm") or "170 um")
    coro_lbl = (
        "H-Band Lyot Coro<br/>Classic FPM"
        if coro_fpm.lower() == "classic"
        else f"H-Band IP-S Cone FPM<br/>({html.escape(coro_fpm, quote=False)}) + 20mm Refl Lyot"
    )
    zpo_lbl = "zpo-2 / zpo_m-2" if fft_on else "zpo-2"
    cal_base = "mlat + mkdmmodes + pywfsfftcal" if fft_on else "mlat + RM/CM"
    cal_lbl = (
        f"Calib: {cal_base}<br/>+ 2-WFS/1-DM SysID"
        if c2d_on
        else f"Calib: {cal_base}<br/>+ PSOL Filter"
    )
    c2d_edge = '    W1 -. "mlt.calib2wfs1dm" .-> CAL\n    W2 -.-> CAL\n' if c2d_on else ""
    bmode = html.escape(params.get("bench_mode", "fused"), quote=False)
    return (
        '<div class="mermaid-wrap">\n'
        '<pre class="mermaid">\n'
        "flowchart LR\n"
        '    ATM["milkatmturb<br/>7-layer 5-λ Rytov"]:::cat_simulation --> '
        f'SIM["cacaosim GPU Bench<br/>{bmode} + AO188 ADC"]:::cat_simulation\n'
        f'    SIM --> W1["Stage 1 AO3k<br/>{html.escape(w1_rate_lbl, quote=False)} '
        f'J-PyWFS{w1_recon}"]:::cat_loop_operation\n'
        f'    W1 --> MF1["{mf1_lbl}"]:::cat_loop_operation --> '
        f'DM1["{dm1_lbl}"]:::cat_loop_operation --> SIM\n'
        f"{petal_block}"
        f"{s2_flow}"
        f'    SIM --> CORO["{coro_lbl}"]:::cat_simulation --> '
        f'W3["{lo_txt}"]:::cat_loop_operation\n'
        f'    W3 -. "{zpo_lbl}" .-> W2\n'
        f'    CAL["{cal_lbl}"]:::cat_calibration -. "CM / PF" .-> MF1\n'
        '    W1 -.-> ANA["Analysis: mctrlstats<br/>tlog FITS + PSF"]:::cat_analysis\n'
        '    CORO -.-> ANA\n'
        f"{pf_edge}{c2d_edge}{mermaid_cat_classdefs()}\n"
        "</pre>\n</div>"
    )


def build_sim_overview_html(
    *,
    slug: str,
    title: str,
    domain_id: str,
    hierarchy: dict[str, object],
    preamble_html: str,
    badges: list[str],
    params: dict[str, str],
    cmp_dict: dict[str, object] | None,
    runtime_summary: dict[str, object],
    metrics_data: dict[str, object],
    out_slug_dir: Path,
    staged_files: list[Path],
    has_compute_report: bool,
    has_pyrwfs_report: bool = False,
    has_eof_report: bool = False,
    has_modalwhite_report: bool = False,
    has_modalbudget_report: bool = False,
    updated_utc: str,
    turb_profile: dict[str, object] | None = None,
    selfrm_summary: dict[str, object] | None = None,
) -> str:
    """Build the Simulation Overview hub page (index.html)."""
    c = cmp_dict or {}
    domain_map: dict[str, dict[str, object]] = hierarchy.get("domain_map") or {}  # type: ignore[assignment]
    run_by_slug: dict[str, dict[str, object]] = hierarchy.get("run_by_slug") or {}  # type: ignore[assignment]
    cur_meta = run_by_slug.get(slug) if isinstance(run_by_slug.get(slug), dict) else {"slug": slug}
    is_def = is_default_simulation_meta(cur_meta)
    is_db = is_default_bright_simulation_meta(cur_meta)
    is_ds = is_default_slow_simulation_meta(cur_meta)
    is_dbs = is_default_bright_slow_simulation_meta(cur_meta)
    is_df = is_default_faint_simulation_meta(cur_meta)
    is_deff = is_default_f_simulation_meta(cur_meta)
    is_s1 = is_stage1_simulation_meta(cur_meta)
    std_badge = render_standard_sim_badge(cur_meta)
    badge_pills = (
        std_badge
        + render_domain_badge(domain_id, domain_map, rel_root="..")
        + "".join(
            f'<span class="metric-pill">{html.escape(b, quote=False)}</span>'
            for b in badges
        )
    )
    wfs_r = str(params.get("wfs_recon") or "")
    def_is_mvm = (
        ("linear mvm" in wfs_r.lower())
        and not isinstance(metrics_data.get("pywfsfft"), dict)
        and ("fourier" not in slug.lower())
    )
    if is_def:
        def_stack_lbl = (
            "2-Stage Linear MVM"
            if def_is_mvm
            else "2-Stage Cal-FFT-GN R_null + dm-fourier + ModalOpt + CMODES"
        )
        default_callout = (
            '<blockquote class="callout default-sim-callout"><p>'
            f"{render_default_sim_badge(compact=True)} "
            f"<strong>Standard Reference Simulation ({def_stack_lbl}):</strong> This run defines the "
            "<strong>DEFAULT</strong> benchmark standard pinned at the top of the "
            '<a href="../simulations/index.html">All Simulations Matrix</a> '
            "(m=8 guide star, 1&times; Maunakea wind). "
            "Re-run directly via <code>./scripts/run-ao3k-scexao.sh --preset DEFAULT</code>, "
            "or restore its exact algorithmic stack with <strong>RESET TO DEFAULT</strong> on the "
            '<a href="../algorithms/index.html#dependency-graph">'
            "Interactive AO Loop Algorithmic Options Map</a>.</p></blockquote>"
        )
    elif is_db:
        default_callout = (
            '<blockquote class="callout default-f-sim-callout"><p>'
            f"{render_default_bright_sim_badge(compact=True)} "
            "<strong>Maintained Standard Preset (Bright Guide Star, m=6, 1&times; Wind):</strong> "
            "Runs the full <strong>DEFAULT</strong> control stack (Cal-FFT-GN <code>R_null</code>, "
            "Track-B <code>dm-fourier</code>, Block-EOF + <code>ModalOpt</code> + <code>CMODES</code>, "
            "<code>dmpreshaper</code>, Stage-1 <code>petal-1</code>) in the high-SNR bright-star regime "
            "(<code>mV=mH=6.0</code>, nominal 1&times; disturbance speed). "
            "Re-run directly via <code>./scripts/run-ao3k-scexao.sh --preset DEFAULT-BRIGHT</code>."
            "</p></blockquote>"
        )
    elif is_ds:
        default_callout = (
            '<blockquote class="callout stage1-sim-callout"><p>'
            f"{render_default_slow_sim_badge(compact=True)} "
            "<strong>Maintained Standard Preset (Slow Wind, m=8, 0.05&times; Wind):</strong> "
            "Runs the full <strong>DEFAULT</strong> control stack (Cal-FFT-GN <code>R_null</code>, "
            "Track-B <code>dm-fourier</code>, Block-EOF + <code>ModalOpt</code> + <code>CMODES</code>, "
            "<code>dmpreshaper</code>, Stage-1 <code>petal-1</code>) at <code>0.05&times;</code> "
            "disturbance speed (<code>mV=mH=8.0</code>) to isolate quasi-static fitting, chromatic, "
            "and noise floors. "
            "Re-run directly via <code>./scripts/run-ao3k-scexao.sh --preset DEFAULT-SLOW</code>."
            "</p></blockquote>"
        )
    elif is_dbs:
        default_callout = (
            '<blockquote class="callout default-f-sim-callout"><p>'
            f"{render_default_bright_slow_sim_badge(compact=True)} "
            "<strong>Maintained Standard Preset (Bright + Slow Limit, m=6, 0.05&times; Wind):</strong> "
            "Runs the full <strong>DEFAULT</strong> control stack at <code>mV=mH=6.0</code> and "
            "<code>0.05&times;</code> disturbance speed to probe the high-SNR quasi-static optical "
            "and coronagraphic contrast limit. "
            "Re-run directly via "
            "<code>./scripts/run-ao3k-scexao.sh --preset DEFAULT-BRIGHT-SLOW</code>.</p>"
            "</blockquote>"
        )
    elif is_df:
        default_callout = (
            '<blockquote class="callout stage1-sim-callout"><p>'
            f"{render_default_faint_sim_badge(compact=True)} "
            "<strong>Maintained Standard Preset (Faint Guide Star, m=10.5, 250 Hz):</strong> "
            "Runs the 2-stage <strong>DEFAULT</strong> Cal-FFT-GN <code>R_null</code> + "
            "<code>dm-fourier</code> + translation-EOF + <code>ModalOpt</code> + "
            "<code>CMODES</code> + <code>petal-1</code> stack at <code>mV=mH=10.5</code> with "
            "both WFS stages slowed to <code>250 Hz</code>, Stage-1 multi-rate <code>1 kHz</code> "
            "DM pacing (<code>MR-DM1</code>), and faint-tuned Laplacian/leak priors. "
            "Re-run directly via <code>./scripts/run-ao3k-scexao.sh --preset DEFAULT-FAINT</code>."
            "</p></blockquote>"
        )
    elif is_deff:
        default_callout = (
            '<blockquote class="callout default-f-sim-callout"><p>'
            f"{render_default_f_sim_badge(compact=True)} "
            "<strong>Standard Reference Simulation (2-Stage Nonlinear Fourier PyWFS):</strong> "
            "This maintained run mirrors <strong>DEFAULT</strong> with identical Maunakea "
            "disturbances, Block-EOF predictive control, and Stage-1/2 petaling control, "
            "replacing the linear modal MVM reconstructor on both stages with the calibrated "
            "2D-FFT Gauss-Newton Fourier reconstructor (<code>cacao-fpsexec-pywfsfft</code>, "
            "<code>Cal-FFT-GN</code> + joint super-Nyquist halo <code>alpha</code> EMA). "
            "Re-run directly via <code>./scripts/run-ao3k-scexao.sh --preset DEFAULT-F</code>.</p>"
            "</blockquote>"
        )
    elif is_s1:
        default_callout = (
            '<blockquote class="callout stage1-sim-callout"><p>'
            f"{render_stage1_sim_badge(compact=True)} "
            "<strong>Standard Reference Simulation (Stage 1 Only):</strong> This maintained run "
            "isolates Stage 1 (AO3k 1 kHz 64x64 DM + unmodulated J-band PyWFS, Stage 2 SCExAO "
            "&amp; Stage 3 LLOWFS open) and is pinned right below <strong>DEFAULT</strong> in the "
            '<a href="../simulations/index.html">All Simulations Matrix</a>. '
            "Re-run directly via <code>./scripts/run-ao3k-scexao.sh --preset STAGE1</code>, "
            "or load its exact Stage-1 algorithmic stack with <strong>SET TO STAGE 1</strong> on the "
            '<a href="../algorithms/index.html#dependency-graph">'
            "Interactive AO Loop Algorithmic Options Map</a>.</p></blockquote>"
        )
    else:
        default_callout = ""

    kpis: list[str] = []
    if c.get("stg1_wfe_nm") is not None:
        kpis.append(kpi_card("Post-AO3k WFE", f'{float(c["stg1_wfe_nm"]):.1f} nm', "Stage 1"))
    if c.get("wfe_nm") is not None:
        kpis.append(kpi_card("Post-SCExAO WFE", f'{float(c["wfe_nm"]):.1f} nm', "Final Pupil"))
    if c.get("vis_sr_pct") is not None:
        kpis.append(kpi_card("Visible Strehl", f'{float(c["vis_sr_pct"]):.2f}%', "0.75 um"))
    if c.get("nir_sr_pct") is not None:
        kpis.append(kpi_card("H-Band Strehl", f'{float(c["nir_sr_pct"]):.2f}%', "1.65 um"))
    if c.get("planet_contrast_3_10ld") is not None:
        kpis.append(
            kpi_card(
                "Coro Contrast 3-10 l/D",
                f'{float(c["planet_contrast_3_10ld"]):.2e}',
                f'Leakage {float(c.get("coro_leak_pct") or 0.0):.2f}%',
            )
        )
    if params.get("control_law"):
        vr1 = c.get("pf_var_red_stg1_pct")
        sub = f"Stg1 dVar -{float(vr1):.1f}%" if vr1 is not None else "Feedback law"
        kpis.append(kpi_card("Control Law", html.escape(params["control_law"], quote=False), sub))
    if isinstance(selfrm_summary, dict) and isinstance(selfrm_summary.get("stages"), list):
        s_map = {
            int(st.get("stage") or 0): st
            for st in selfrm_summary["stages"]
            if isinstance(st, dict)
        }
        s1_sr = s_map.get(1)
        s2_sr = s_map.get(2)
        if s1_sr and isinstance(s1_sr.get("sky_og_ratio_mean"), (int, float)):
            if s2_sr and isinstance(s2_sr.get("sky_og_ratio_mean"), (int, float)):
                val_s = f'{float(s1_sr["sky_og_ratio_mean"]):.2f} / {float(s2_sr["sky_og_ratio_mean"]):.2f}'
                sub_s = (
                    f'S1/S2 OffRMS {float(s1_sr.get("sky_offdiag_rms") or 0):.3f}/'
                    f'{float(s2_sr.get("sky_offdiag_rms") or 0):.3f} · '
                    f'N={int(s1_sr.get("n_modes_probed") or 0)}'
                )
            else:
                val_s = f'{float(s1_sr["sky_og_ratio_mean"]):.2f}'
                sub_s = (
                    f'Stg1 OffRMS {float(s1_sr.get("sky_offdiag_rms") or 0):.3f} · '
                    f'N={int(s1_sr.get("n_modes_probed") or 0)}'
                )
            kpis.append(kpi_card("On-Sky Optical Gain (S1/S2)", val_s, f"selfRM · {sub_s}"))
    if runtime_summary.get("wall_duration_s") is not None:
        kpis.append(
            kpi_card(
                "Wall / GPU SM",
                f'{float(runtime_summary["wall_duration_s"]):.1f} s',
                f'GPU {float(runtime_summary.get("gpu_sm_pct") or 0):.0f}% | '
                f'{float(runtime_summary.get("sim_cores_mean") or 0):.2f} cores',
            )
        )

    kpi_html = f'<div class="kpi-grid">{"".join(kpis)}</div>' if kpis else ""
    card_num = 3
    eof_card = ""
    if has_eof_report:
        eof_card = (
            '<a class="subpage-card" href="eof.html">'
            f"<div><h3>{card_num}. EOF Predictor</h3>"
            "<p>Interactive <code>EOF/MEM</code> &amp; <code>EOF/REG</code> cluster inspector: "
            "what each discovered cluster maps to, warmup-to-science retrieval proportions "
            "<code>&pi;<sub>k</sub>(t)</code>, effective sample memory, and 3D modal matrix.</p></div>"
            '<span class="subpage-cta">Open EOF Predictor &rarr;</span></a>\n'
        )
        card_num += 1
    pyrwfs_card = ""
    if has_pyrwfs_report:
        pyrwfs_card = (
            '<a class="subpage-card" href="pyrwfs.html">'
            f"<div><h3>{card_num}. Pyramid WFS</h3>"
            "<p>Live Stage-1/Stage-2 packed-zone flux budget, defocus-invariant Strehl proxy, "
            "temporal-variance 4-pupil geometry, noise-debiased scintillation, spider LWE, "
            "and atmospheric wind layers reconstruction.</p></div>"
            '<span class="subpage-cta">Open Pyramid WFS &rarr;</span></a>\n'
        )
        card_num += 1
    modalwhite_card = ""
    if has_modalwhite_report:
        modalwhite_card = (
            '<a class="subpage-card" href="modalwhite.html">'
            f"<div><h3>{card_num}. Modal Whiteness</h3>"
            "<p>Controller-agnostic post-latency residual temporal correlation "
            "(<code>tcorr_b0</code>), cross-mode wind coupling (<code>xmode_b0</code>), "
            "held-out predictable WFE (<code>pred_wfe_nm</code>), WFS&ndash;DM leakage, "
            "and supervisory alert gate audit.</p></div>"
            '<span class="subpage-cta">Open Modal Whiteness &rarr;</span></a>\n'
        )
        card_num += 1
    modalbudget_card = ""
    if has_modalbudget_report:
        modalbudget_card = (
            '<a class="subpage-card" href="modalbudget.html">'
            f"<div><h3>{card_num}. Modal Budget</h3>"
            "<p>Time-evolving &amp; per-mode telemetry-only residual variance breakdown "
            "(photon, RON, lag/prediction, DC/leak, narrowband vibrations, overshoot, "
            "counterfactual No-PF &amp; half-plane 2D maps).</p></div>"
            '<span class="subpage-cta">Open Modal Budget &rarr;</span></a>\n'
        )
        card_num += 1
    rt_num = str(card_num)
    htr_num = str(card_num + 1)
    sub_cards = (
        '<div class="subpage-grid">\n'
        '<a class="subpage-card" href="config.html">'
        '<div><h3>1. Configuration</h3>'
        '<p>Telescope pupil, turbulence &amp; perturbations, polychromatic passbands, '
        'loop calibration (<code>mlat</code>, modal gains, <code>selfRM</code>), GUI views, '
        'and searchable <code>.bench</code> explorer.</p></div>'
        '<span class="subpage-cta">Open Configuration &rarr;</span></a>\n'
        '<a class="subpage-card" href="optical.html">'
        '<div><h3>2. Optical Performance</h3>'
        '<p>Interactive WFE/Strehl/coronagraph explorer, synced telemetry video studio, '
        'long-exposure PSF &amp; wavefront maps, Lyot coronagraph, ADC residual, petal control, '
        'and interactive <code>selfRM</code> optical-gain matrices.</p></div>'
        '<span class="subpage-cta">Open Optical Performance &rarr;</span></a>\n'
        f"{eof_card}"
        f"{pyrwfs_card}"
        f"{modalwhite_card}"
        f"{modalbudget_card}"
        '<a class="subpage-card" href="runtime.html">'
        f'<div><h3>{rt_num}. Runtime Performance</h3>'
        '<p>Phase-by-phase CPU/GPU/VRAM breakdown, per-process <code>PROCESSINFO</code> '
        'latency, SHM stream bandwidth, and optimization notes.</p></div>'
        '<span class="subpage-cta">'
        f'{"Open Runtime Performance &rarr;" if has_compute_report else "Runtime Summary &rarr;"}'
        "</span></a>\n"
        '<a class="subpage-card" href="how_to_run.html">'
        f'<div><h3>{htr_num}. How to Run It</h3>'
        '<p>Interactive CLI customizer, launching <code>cacaosim</code>, full CACAO compute '
        'unit catalog, and step-by-step deployment checklist.</p></div>'
        '<span class="subpage-cta">Open How-to-Run Guide &rarr;</span></a>\n'
        "</div>"
    )

    previews: list[str] = []
    for fname, href, lbl in (
        ("cacaosim_gui_schematic.png", "config.html", "Optical Bench Schematic (Configuration)"),
        ("perturb_summary_2x2.png", "config.html#turbulence-perturbation-model", "Realistic Perturbations: Wind, Vib & Petaling (Configuration)"),
        (
            "petal_ctrl_summary_3x2.png",
            "optical.html",
            "Stage-1 Passive Petal-Unwrap Control: Measurements & Corrections",
        ),
        (
            "petal_ctrl_summary_2x2.png",
            "optical.html",
            "Stage-1 Passive Petal-Unwrap Control (petal-1 -> dm01disp06)",
        ),
        (
            "adc_dispersion_summary.png",
            "optical.html",
            "Atmospheric Dispersion & AO188 ADC Residual Summary",
        ),
        ("psf_comparison_2x3.png", "optical.html", "Long-Exposure PSFs (Optical Performance)"),
        ("coro_before_after_psf.png", "optical.html", "Lyot Coronagraph (Optical Performance)"),
        (
            "selfrm_summary_2x4.png",
            "optical.html#selfrm-analysis",
            "Modal Self-Response Matrix (selfRM): Calibration vs. On-Sky Optical Gain",
        ),
        (
            "pyrwfs_flux_strehl_2x2.png",
            "pyrwfs.html",
            "Pyramid WFS Flux Budget & Strehl Proxy (Pyramid WFS)",
        ),
        (
            "pyrwfs_pupil_maps_2x4.png",
            "pyrwfs.html",
            "Pyramid WFS 2D Zone & Scintillation Maps (Pyramid WFS)",
        ),
        (
            "pyrwfs_windlayers_evolution.png",
            "pyrwfs.html#wind-layers-animator"
            if (out_slug_dir / "windlayers_anim_data.js").is_file()
            else "pyrwfs.html#wind-layers-evolution",
            "Time-Varying Wind Layers Recovery vs. Truth Animator & Tracking (mlt-windlayers)",
        ),
        (
            "pyrwfs_windlayers_regimes_1x3.png",
            "pyrwfs.html#wind-layers-evolution",
            "Per-Regime Wind Velocity Maps R0/R1/R2 (mlt-windlayers)",
        ),
        (
            "pyrwfs_windlayers_2x2.png",
            "pyrwfs.html#wind-layers-snapshot",
            "Atmospheric Wind Layers Reconstruction Snapshot (mlt-windlayers)",
        ),
        (
            "eof_mem_reg_summary_3x2.png",
            "eof.html#eof-regime-explorer",
            "EOF/MEM & EOF/REG Multi-Regime Cluster Library & Retrieval Proportions",
        ),
        (
            "eof_pf_matrix_3d.png",
            "eof.html#eof-3d-predictive-matrix" if has_eof_report else "optical.html#eof-3d-predictive-matrix",
            "3D Modal Predictive Matrix PF (EOF)",
        ),
        (
            "modalbudget_timetrace_3x2.png",
            "modalbudget.html" if has_modalbudget_report else "optical.html",
            "Modal Residual Variance Time Trace (Modal Budget)",
        ),
        ("compute_timeline_4x1.png", "runtime.html", "Compute & Power Timeline (Runtime)"),
    ):
        if (out_slug_dir / fname).is_file():
            f_esc = html.escape(fname, quote=True)
            l_esc = html.escape(lbl, quote=False)
            previews.append(
                '<figure class="report-figure">'
                f'<a href="{href}"><img src="{f_esc}" alt="{l_esc}" loading="lazy"></a>'
                f'<figcaption><a href="{href}">{l_esc}</a></figcaption>'
                "</figure>"
            )
    preview_html = (
        '<h2 id="visual-previews">Visual Previews</h2><div class="preview-grid">'
        + "".join(previews)
        + "</div>"
        if previews
        else ""
    )

    data_files_html = build_telemetry_files_section(staged_files)
    arch_html = (
        '<h2 id="simulation-architecture">Simulation Architecture</h2>'
        + render_optical_bench_widget(
            rel_root="..",
            sim_meta=cur_meta,
            section_id="sim-optical-bench",
            heading="Interactive Subaru AO3k + SCExAO Signal Flow",
            lead="Click any subsystem to inspect this simulation's optical/control telemetry and jump to detailed views.",
        )
        + _dynamic_sim_mermaid(metrics_data, params)
        + render_category_legend_html(compact=True)
    )
    backlinks_html = (
        "<!-- TECH_REPORT_BACKLINKS_START -->\n"
        '<div class="muted">Referenced by Technical Reports: check the '
        '<a href="../index.html#tech-reports">Technical Reports directory</a>.</div>\n'
        "<!-- TECH_REPORT_BACKLINKS_END -->"
    )

    turb_card_html = render_sim_turbulence_card(
        turb_profile,
        rel_root="..",
        compact=False,
        has_perturb_fig=(out_slug_dir / "perturb_summary_2x2.png").is_file(),
    )

    body = "\n\n".join(
        part
        for part in (
            f"<h1>{html.escape(title, quote=False)}</h1>",
            f'<div class="badge-row">{badge_pills}</div>' if badge_pills else "",
            default_callout,
            kpi_html,
            preamble_html,
            turb_card_html,
            '<h2 id="simulation-report-sections">Simulation Report Sections</h2>',
            sub_cards,
            backlinks_html,
            arch_html,
            preview_html,
            data_files_html,
        )
        if part
    )
    toc_items = extract_toc_items(body)
    return render_sim_page_shell(
        title=f"{title} — Overview",
        slug=slug,
        domain_id=domain_id,
        hierarchy=hierarchy,
        active_tab="overview",
        has_compute_report=has_compute_report,
        has_pyrwfs_report=has_pyrwfs_report,
        has_eof_report=has_eof_report,
        has_modalwhite_report=has_modalwhite_report,
        has_modalbudget_report=has_modalbudget_report,
        body_html=body,
        toc_items=toc_items,
        page_scripts=("redesign_ui.js",),
        has_mermaid=True,
        updated_utc=updated_utc,
    )
