#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dedicated Interactive Lab Hub (/lab/index.html) surfacing all interactive AO viewers."""

from __future__ import annotations

import html

from ..extractors.common import (
    is_default_bright_simulation_meta,
    is_default_bright_slow_simulation_meta,
    is_default_faint_simulation_meta,
    is_default_simulation_meta,
    is_default_slow_simulation_meta,
    is_stage1_simulation_meta,
    is_standard_simulation_meta,
)
from .fragments import format_sim_display_name, kpi_card, safe_json_embed
from .interactive_widgets import render_optical_bench_widget
from .shell import render_page_shell


def _sim_thumb(meta: dict[str, object] | None, candidates: tuple[str, ...]) -> str:
    if not isinstance(meta, dict) or not meta.get("slug"):
        return ""
    slug = str(meta["slug"])
    figs = set(meta.get("staged_figures") or []) if isinstance(meta.get("staged_figures"), list) else set()
    media = meta.get("showcase_media") if isinstance(meta.get("showcase_media"), dict) else {}
    poster = str(media.get("poster") or "")
    for fn in candidates:
        if fn in figs or (poster and fn == poster):
            return f"../{slug}/{fn}"
    if poster:
        return f"../{slug}/{poster}"
    if figs:
        return f"../{slug}/{sorted(figs)[0]}"
    return ""


def build_interactive_lab_html(hierarchy: dict[str, object]) -> str:
    """Render /lab/index.html surfacing every interactive explorer, playground, and simulator."""
    run_metas = hierarchy.get("run_metas") or []
    default_sim = next(
        (m for m in run_metas if isinstance(m, dict) and is_default_simulation_meta(m)),
        run_metas[0] if run_metas and isinstance(run_metas[0], dict) else None,
    )
    std_sims = [
        m
        for m in run_metas
        if isinstance(m, dict)
        and m.get("slug")
        and (
            is_standard_simulation_meta(m)
            or is_default_bright_simulation_meta(m)
            or is_default_slow_simulation_meta(m)
            or is_default_bright_slow_simulation_meta(m)
            or is_default_faint_simulation_meta(m)
            or is_stage1_simulation_meta(m)
        )
    ]
    if not std_sims and isinstance(default_sim, dict) and default_sim.get("slug"):
        std_sims = [default_sim]

    def_slug = str(default_sim.get("slug") or "") if isinstance(default_sim, dict) else ""
    def_esc = html.escape(def_slug, quote=True)

    preset_options_html = ""
    preset_meta_payload: dict[str, dict[str, object]] = {}
    for m in std_sims:
        ms = str(m["slug"])
        disp = format_sim_display_name(m)
        sel = " selected" if ms == def_slug else ""
        preset_options_html += (
            f'<option value="{html.escape(ms, quote=True)}"{sel}>'
            f"{html.escape(disp, quote=False)}</option>"
        )
        preset_meta_payload[ms] = {
            "has_eof": bool(m.get("has_eof_report")),
            "has_pyrwfs": bool(m.get("has_pyrwfs_report")),
        }

    def_figs = (
        set(default_sim.get("staged_figures") or [])
        if isinstance(default_sim, dict) and isinstance(default_sim.get("staged_figures"), list)
        else set()
    )
    def_media = (
        default_sim.get("showcase_media")
        if isinstance(default_sim, dict) and isinstance(default_sim.get("showcase_media"), dict)
        else {}
    )
    sim_viewers = [
        {
            "title": "Optical & Coronagraph Explorer",
            "tag": "Telemetry & PSF",
            "tag_cls": "domain-coronagraphy-lowfs",
            "desc": "Interactive WFE, Strehl, wind-gust perturbations, LLOWFS light budget, FFT spectra, and baseline overlays.",
            "tab": "optical.html",
            "anchor": "",
            "thumb": _sim_thumb(default_sim, ("coro_before_after_psf.png", "psf_comparison_2x3.png", "wf_strehl_timeseries_4x1.png")),
        },
        {
            "title": "3D EOF Predictor & Regime Explorer",
            "tag": "Predictive Control",
            "tag_cls": "domain-wavefront-control",
            "desc": "Rotate 3D modal predictive filter matrices, inspect lag slices, and trace online regime cluster weights π_k(t).",
            "tab": "eof.html",
            "anchor": "#eof-3d-predictive-matrix" if "eof_pf_matrix_3d.png" in def_figs else "",
            "thumb": _sim_thumb(default_sim, ("eof_pf_matrix_3d.png", "eof_mem_reg_summary_3x2.png", "predictive_control_summary_2x2.png")),
        },
        {
            "title": "Wind-Layers Animator & PyWFS Telemetry",
            "tag": "Atmosphere & WFS",
            "tag_cls": "domain-atmosphere-optics",
            "desc": "Play back real-time atmospheric wind layer velocity maps, 4-pupil intensity zones, and scintillation profiles.",
            "tab": "pyrwfs.html",
            "anchor": "#wind-layers-animator" if "pyrwfs_windlayers_evolution.png" in def_figs else "",
            "thumb": _sim_thumb(default_sim, ("pyrwfs_windlayers_evolution.png", "pyrwfs_pupil_maps_2x4.png", "pyrwfs_flux_strehl_2x2.png")),
        },
        {
            "title": "selfRM Optical-Gain Matrix Viewer",
            "tag": "Calibration & SysID",
            "tag_cls": "domain-calibration-sysid",
            "desc": "Inspect closed-loop modal self-response heatmaps, calibration vs. on-sky optical gain ratios, and off-diagonal crosstalk.",
            "tab": "optical.html",
            "anchor": "#selfrm-analysis" if "selfrm_summary_2x4.png" in def_figs else "",
            "thumb": _sim_thumb(default_sim, ("selfrm_summary_2x4.png", "modal_gains_1x2.png")),
        },
        {
            "title": "Synced Telemetry Video Studio",
            "tag": "Slow-Mo 200 ms",
            "tag_cls": "domain-hardware-dynamics",
            "desc": "Frame-step synchronized J/Vis Pyramid WFS pupils, DM facesheets, and coronagraphic PSF evolution.",
            "tab": "optical.html",
            "anchor": "#telemetry-video-studio" if def_media.get("video") else "",
            "thumb": _sim_thumb(default_sim, ("wfs_psf_short_evolution_poster.png", "psf_comparison_2x3.png")),
        },
        {
            "title": "Compute & Latency Runtime Profiler",
            "tag": "Bench & Runtime",
            "tag_cls": "domain-bench-runtime",
            "desc": "Explore GPU SM utilization, per-process CACAO PROCESSINFO timing, SHM bandwidth, and phase timelines.",
            "tab": "runtime.html",
            "anchor": "",
            "thumb": _sim_thumb(default_sim, ("compute_timeline_4x1.png", "cacaosim_gui_schematic.png")),
        },
    ]

    def_has_eof = bool(isinstance(default_sim, dict) and default_sim.get("has_eof_report"))
    def_has_pyrwfs = bool(isinstance(default_sim, dict) and default_sim.get("has_pyrwfs_report"))
    sim_cards_html: list[str] = []
    for v in sim_viewers:
        vtab = v["tab"]
        vanc = v["anchor"]
        if vtab == "eof.html" and not def_has_eof:
            vtab, vanc = "optical.html", ""
        elif vtab == "pyrwfs.html" and not def_has_pyrwfs:
            vtab, vanc = "optical.html", ""
        href = f"../{def_esc}/{vtab}{vanc}" if def_slug else "../simulations/index.html"
        thumb_html = (
            f'<img src="{html.escape(v["thumb"], quote=True)}" alt="{html.escape(v["title"], quote=True)}" loading="lazy">'
            if v["thumb"]
            else f'<div class="lab-thumb-fallback"><span>{html.escape(v["tag"], quote=False)}</span></div>'
        )
        sim_cards_html.append(
            f'<a class="lab-card" href="{href}" data-lab-sim-link="1" '
            f'data-lab-tab="{html.escape(v["tab"], quote=True)}" '
            f'data-lab-anchor="{html.escape(v["anchor"], quote=True)}">\n'
            f'  <div class="lab-thumb">{thumb_html}</div>\n'
            '  <div class="lab-body">\n'
            f'    <span class="domain-badge {v["tag_cls"]}" style="align-self:flex-start;">{html.escape(v["tag"], quote=False)}</span>\n'
            f'    <h3>{html.escape(v["title"], quote=False)}</h3>\n'
            f'    <p>{html.escape(v["desc"], quote=False)}</p>\n'
            '    <span class="lab-cta">Launch Viewer &rarr;</span>\n'
            "  </div>\n"
            "</a>"
        )

    standalone_tools = [
        (
            "Predictive Control Bode Playground",
            "Wavefront Control",
            "domain-wavefront-control",
            "Slide loop gain, leak, delay τ, frame rate & wind speed to plot closed-loop |RTF(f)| for Integrator, AR(8) & Block-EOF.",
            "../predictive-control/index.html#bode-playground",
            "Open Bode Playground →",
        ),
        (
            "Cal-FFT-GN Optical-Gain Playground",
            "Wavefront Control",
            "domain-wavefront-control",
            "Adjust guide-star magnitude, seeing, and R_null λ to inspect spatial-frequency optical gain vs. Linear MVM.",
            "../cal-fft-gn/index.html#calfft-playground",
            "Open Cal-FFT-GN Lab →",
        ),
        (
            "Algorithm Pipeline Configurator",
            "Control Architecture",
            "domain-bench-runtime",
            "Interactive 36-algorithm dependency map with live DEFAULT / STAGE 1 stack toggles and generated CLI commands.",
            "../algorithms/index.html#dependency-graph",
            "Open Pipeline Map →",
        ),
        (
            "Maunakea Turbulence Calculator",
            "Atmosphere & Optics",
            "domain-atmosphere-optics",
            "Interactive 7-layer Cn² seeing-to-r0 scaling, wind gusts, 45 nm bench vibrations, and Subaru V-spider LWE petaling.",
            "../turbulence/index.html",
            "Open Turbulence Lab →",
        ),
        (
            "Simulation Comparison Studio",
            "Multi-Run Matrix",
            "domain-calibration-sysid",
            "Compare any simulations side-by-side with delta bars, scatter plots, A/B visual curtain, and parameter diff matrix.",
            "../simulations/index.html",
            "Open Comparison Studio →",
        ),
        (
            "Live Telemetry & Run Queue",
            "scexaoda Hardware",
            "domain-hardware-dynamics",
            "Watch near-realtime Strehl & GPU telemetry or configure and queue a 30 s publication-grade AO simulation.",
            "../run/index.html",
            "Configure & Run Sim →",
        ),
    ]
    tool_cards_html = "".join(
        f'<a class="subpage-card" href="{href}">'
        f'<div><span class="domain-badge {dcls}">{html.escape(tag, quote=False)}</span>'
        f'<h3 style="margin-top:0.45rem;">{html.escape(title, quote=False)}</h3>'
        f"<p>{html.escape(desc, quote=False)}</p></div>"
        f'<span class="subpage-cta">{html.escape(cta, quote=False)}</span></a>'
        for title, tag, dcls, desc, href, cta in standalone_tools
    )

    hero_html = (
        '<section class="hero-banner hero-observatory">\n'
        '  <div class="hero-eyebrow">Interactive Lab &middot; Live Scientific Viewers &amp; Playgrounds</div>\n'
        "  <h1>SCExAO &middot; CACAO Interactive AO Lab</h1>\n"
        "  <p>Direct one-click entry to every interactive scientific explorer, 3D matrix viewer, "
        "physics playground, and telemetry studio built into the repository&mdash;no hunting across sub-tabs.</p>\n"
        '  <div class="kpi-grid">'
        + kpi_card("Simulation Viewers", str(len(sim_viewers)), "Optical, 3D EOF, Wind, selfRM, Video, Runtime")
        + kpi_card("Physics Playgrounds", "4", "Bode RTF, Cal-FFT-GN, Turbulence, Pipeline")
        + kpi_card("Maintained Presets", str(len(std_sims)), "Instant dataset selector below")
        + kpi_card("Global Search", "Press /", "Command palette across all pages & options")
        + "</div>\n"
        "</section>"
    )

    preset_bar_html = (
        '<div class="wipe-toolbar" style="margin-top:1.25rem;">\n'
        '  <div><h2 id="simulation-viewers" style="margin:0;border:none;padding:0;">Simulation Telemetry Viewers</h2>'
        '<p class="muted" style="margin:0.2rem 0 0;">Pick a maintained preset dataset to launch any viewer directly on that run.</p></div>\n'
        '  <div class="sim-switcher" style="margin:0;">\n'
        '    <label for="lab-preset-sel">Dataset:</label>\n'
        f'    <select id="lab-preset-sel">{preset_options_html}</select>\n'
        "  </div>\n"
        "</div>\n"
        f'<script type="application/json" id="lab-preset-meta">{safe_json_embed(preset_meta_payload)}</script>\n'
        f'<div class="lab-bento-grid">{"".join(sim_cards_html)}</div>'
    )

    playgrounds_sec = (
        '<h2 id="physics-playgrounds">Physics Playgrounds, Pipeline Builder &amp; Comparison Studio</h2>\n'
        f'<div class="subpage-grid">{tool_cards_html}</div>'
    )

    bench_html = render_optical_bench_widget(
        rel_root="..",
        sim_meta=default_sim if isinstance(default_sim, dict) else None,
        section_id="lab-optical-bench",
    )

    body = "\n\n".join([hero_html, preset_bar_html, playgrounds_sec, bench_html])
    return render_page_shell(
        title="Interactive Lab · SCExAO · CACAO AO",
        rel_root="..",
        hierarchy=hierarchy,
        body_html=body,
        active_nav="lab",
        page_kind="lab",
        breadcrumbs=[
            ("Home", "../index.html"),
            ("Interactive Lab", None),
        ],
        show_sidebar=False,
        page_scripts=("redesign_ui.js",),
        footer_right="Interactive AO Viewers & Physics Playgrounds",
    )
