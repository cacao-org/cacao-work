#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Clean Executive Hub Front Page (index.html and reports.html)."""

from __future__ import annotations

import html

from ..extractors.common import (
    is_default_bright_simulation_meta,
    is_default_bright_slow_simulation_meta,
    is_default_f_simulation_meta,
    is_default_simulation_meta,
    is_default_slow_simulation_meta,
    is_stage1_simulation_meta,
)
from .fragments import (
    kpi_card,
    render_domain_badge,
    render_standard_sim_badge,
)
from .shell import render_page_shell


def build_front_page_html(hierarchy: dict[str, object]) -> str:
    """Render the clean Executive Hub Front Page organized by AO research domains."""
    domains = hierarchy.get("domains") or []
    study_metas = hierarchy.get("study_metas") or []
    run_metas = hierarchy.get("run_metas") or []
    domain_by_slug: dict[str, str] = hierarchy.get("domain_by_slug") or {}  # type: ignore[assignment]
    domain_map: dict[str, dict[str, object]] = hierarchy.get("domain_map") or {}  # type: ignore[assignment]
    sim_slug_set = {str(m.get("slug", "")) for m in run_metas if isinstance(m, dict) and m.get("slug")}

    default_sim = next(
        (m for m in run_metas if isinstance(m, dict) and is_default_simulation_meta(m)),
        None,
    )
    default_bright_sim = next(
        (m for m in run_metas if isinstance(m, dict) and is_default_bright_simulation_meta(m)),
        None,
    )
    default_slow_sim = next(
        (m for m in run_metas if isinstance(m, dict) and is_default_slow_simulation_meta(m)),
        None,
    )
    default_bright_slow_sim = next(
        (m for m in run_metas if isinstance(m, dict) and is_default_bright_slow_simulation_meta(m)),
        None,
    )
    default_f_sim = next(
        (m for m in run_metas if isinstance(m, dict) and is_default_f_simulation_meta(m)),
        None,
    )
    stage1_sim = next(
        (m for m in run_metas if isinstance(m, dict) and is_stage1_simulation_meta(m)),
        None,
    )
    featured_sim = default_sim or (
        run_metas[0] if run_metas and isinstance(run_metas[0], dict) else None
    )

    showcase_html = ""
    if isinstance(featured_sim, dict) and featured_sim.get("slug"):
        fslug = str(featured_sim["slug"])
        fslug_esc = html.escape(fslug, quote=True)
        fcmp = featured_sim.get("comparison") if isinstance(featured_sim.get("comparison"), dict) else {}
        s1cmp = stage1_sim.get("comparison") if isinstance(stage1_sim, dict) and isinstance(stage1_sim.get("comparison"), dict) else {}
        is_f_def = is_default_simulation_meta(featured_sim)
        fmedia = featured_sim.get("showcase_media") if isinstance(featured_sim.get("showcase_media"), dict) else {}

        media_el = ""
        if fmedia.get("video"):
            vsrc = html.escape(f"./{fslug}/{fmedia['video']}", quote=True)
            poster_val = str(fmedia.get("poster") or "")
            pattr = (
                f' poster="{html.escape(f"./{fslug}/{poster_val}", quote=True)}"'
                if poster_val
                else ""
            )
            fparams = (
                featured_sim.get("parameters")
                if isinstance(featured_sim.get("parameters"), dict)
                else {}
            )
            phys_t = str(fparams.get("phys_time") or "").strip()
            full_lbl = (
                f"{html.escape(phys_t, quote=False)} Closed-Loop &middot; WFS &amp; PSF Evolution"
                if phys_t
                else "Full Closed-Loop &middot; WFS &amp; PSF Evolution"
            )
            vlbl = (
                "200 ms Slow-Mo &middot; Live WFS &amp; PSF Evolution"
                if "short" in str(fmedia["video"])
                else full_lbl
            )
            media_el = (
                f'<a class="hero-media-frame" href="./{fslug_esc}/optical.html" '
                'title="Open Optical Performance &amp; interactive telemetry">'
                f'<video autoplay loop muted playsinline preload="metadata"{pattr}>'
                f'<source src="{vsrc}" type="video/mp4"></video>'
                f'<span class="hero-media-tag">{vlbl}</span></a>'
            )
        elif fmedia.get("img"):
            isrc = html.escape(f"./{fslug}/{fmedia['img']}", quote=True)
            media_el = (
                f'<a class="hero-media-frame" href="./{fslug_esc}/optical.html" '
                'title="Open Optical Performance report">'
                f'<img src="{isrc}" alt="Featured simulation PSF preview">'
                '<span class="hero-media-tag">Closed-Loop Optical PSF Summary</span></a>'
            )

        def _delta_chip(val: object, ref: object, unit: str, lower_better: bool = False) -> str:
            if not isinstance(val, (int, float)) or not isinstance(ref, (int, float)):
                return ""
            diff = float(val) - float(ref)
            good = (diff < -1e-6) if lower_better else (diff > 1e-6)
            cls = "hero-delta hero-delta-good" if good else "hero-delta"
            sign = "+" if diff > 0 else ""
            return f'<span class="{cls}">{sign}{diff:.1f}{unit} vs S1</span>'

        show_delta = bool(is_f_def and stage1_sim and stage1_sim.get("slug") != fslug)
        m_items: list[str] = []
        if fcmp.get("nir_sr_pct") is not None:
            dc = _delta_chip(fcmp.get("nir_sr_pct"), s1cmp.get("nir_sr_pct"), "%") if show_delta else ""
            m_items.append(
                f'<div class="hero-stat"><span class="hero-stat-lbl">H-Band SR</span>'
                f'<strong>{float(fcmp["nir_sr_pct"]):.1f}%</strong>{dc}</div>'
            )
        if fcmp.get("vis_sr_pct") is not None:
            dc = _delta_chip(fcmp.get("vis_sr_pct"), s1cmp.get("vis_sr_pct"), "%") if show_delta else ""
            m_items.append(
                f'<div class="hero-stat"><span class="hero-stat-lbl">Vis 0.75 &mu;m SR</span>'
                f'<strong>{float(fcmp["vis_sr_pct"]):.1f}%</strong>{dc}</div>'
            )
        if fcmp.get("wfe_nm") is not None:
            dc = _delta_chip(fcmp.get("wfe_nm"), s1cmp.get("wfe_nm"), " nm", lower_better=True) if show_delta else ""
            m_items.append(
                f'<div class="hero-stat"><span class="hero-stat-lbl">Final WFE</span>'
                f'<strong>{float(fcmp["wfe_nm"]):.1f} nm</strong>{dc}</div>'
            )
        if fcmp.get("planet_contrast_3_10ld") is not None:
            m_items.append(
                f'<div class="hero-stat"><span class="hero-stat-lbl">Coro 3&ndash;10 &lambda;/D</span>'
                f'<strong>{float(fcmp["planet_contrast_3_10ld"]):.2e}</strong></div>'
            )

        cmp_links: list[str] = []
        preset_suite = [
            m
            for m in (
                default_sim,
                default_bright_sim,
                default_slow_sim,
                default_bright_slow_sim,
            )
            if isinstance(m, dict) and m.get("slug")
        ]
        if is_f_def and len(preset_suite) >= 2:
            suite_slugs = ",".join(
                html.escape(str(m["slug"]), quote=True) for m in preset_suite
            )
            cmp_links.append(
                f'<a class="btn-sm" href="./simulations/index.html?cmp={suite_slugs}&amp;tab=bars">'
                f"Compare {len(preset_suite)}-Preset Suite &rarr;</a>"
            )
        if is_f_def and isinstance(default_f_sim, dict) and default_f_sim.get("slug") != fslug:
            dfslug = html.escape(str(default_f_sim["slug"]), quote=True)
            cmp_links.append(
                f'<a class="btn-sm" href="./simulations/index.html?cmp={fslug_esc},{dfslug}&amp;tab=visual">'
                "Compare vs DEFAULT-F &rarr;</a>"
            )
        if show_delta and isinstance(stage1_sim, dict):
            s1slug = html.escape(str(stage1_sim["slug"]), quote=True)
            cmp_links.append(
                f'<a class="btn-sm" href="./simulations/index.html?cmp={fslug_esc},{s1slug}&amp;tab=visual">'
                "Compare vs STAGE 1 &rarr;</a>"
            )
        cmp_link = " ".join(cmp_links)
        f_badge = (
            render_standard_sim_badge(featured_sim, compact=True)
            or '<span class="metric-pill metric-pill-accent">Featured Run</span>'
        )
        showcase_html = (
            '<aside class="hero-showcase" aria-label="Featured simulation benchmark">\n'
            '  <div class="hero-showcase-hdr">\n'
            f'    <div>{f_badge} <a href="./{fslug_esc}/index.html"><code>{html.escape(fslug, quote=False)}</code></a></div>\n'
            f'    <a class="muted" href="./{fslug_esc}/optical.html">Optical &rarr;</a>\n'
            "  </div>\n"
            f"  {media_el}\n"
            + (f'  <div class="hero-stat-row">{"".join(m_items)}</div>\n' if m_items else "")
            + '  <div class="hero-showcase-foot">\n'
            f'    <a class="btn-sm" href="./{fslug_esc}/index.html">Open Report</a>\n'
            f"    {cmp_link}\n"
            "  </div>\n"
            "</aside>"
        )

    hero_cls = "hero-banner hero-split" if showcase_html else "hero-banner"
    hero_html = (
        f'<section class="{hero_cls}">\n'
        '  <div class="hero-main">\n'
        '    <div class="hero-eyebrow">Subaru 8 m &middot; AO3k + SCExAO + Lyot Coronagraph</div>\n'
        "    <h1>cacao-work &middot; Closed-Loop Adaptive Optics Knowledge Repository</h1>\n"
        "    <p>Open-source hardware-in-the-loop adaptive optics simulation, real-time control, "
        "system identification, and coronagraphic research coupling "
        '<a href="https://github.com/cacao-org/cacao" target="_blank" rel="noopener"><strong>cacao</strong></a>, '
        '<a href="https://github.com/milk-org/milk" target="_blank" rel="noopener"><strong>milk</strong></a> / '
        '<a href="https://github.com/milk-org/ImageStreamIO" target="_blank" rel="noopener"><strong>ImageStreamIO</strong></a>, '
        '<a href="https://github.com/cacao-org/cacaosim" target="_blank" rel="noopener"><strong>cacaosim</strong></a>, '
        '<a href="https://github.com/oguyon/AtmosphericTurbulenceSimul" target="_blank" rel="noopener"><strong>milkatmturb</strong></a>, '
        'and <a href="https://github.com/milk-org/milk-mltools" target="_blank" rel="noopener"><strong>milk-mltools</strong></a>.</p>\n'
        '    <div class="kpi-grid">'
        + kpi_card("AO Research Domains", str(len(domains)), "Single topic hierarchy")
        + kpi_card("Technical Reports", str(len(study_metas)), "In-depth physics & SysID")
        + kpi_card("Simulation Suites", str(len(run_metas)), "Multi-view reports")
        + kpi_card("Open-Source Stack", "9 Repos", "Relocatable CMake build")
        + "</div>\n"
        '    <div class="hero-actions">'
        '<a class="btn" href="./simulations/index.html">Browse &amp; Compare Simulations &rarr;</a>'
        '<a class="btn btn-secondary" href="./run/index.html">Run Simulation</a>'
        '<a class="btn btn-secondary" href="./live/index.html">Live Monitor</a>'
        '<a class="btn btn-secondary" href="./algorithms/index.html">Algorithms Matrix</a>'
        "</div>\n"
        "  </div>\n"
        f"  {showcase_html}\n"
        "</section>"
    )

    live_banner_html = (
        '<section class="home-live-banner state-connecting" id="home-live-banner" '
        'aria-label="Live simulation status" aria-live="polite">\n'
        '  <div class="home-live-top">\n'
        '    <div class="home-live-title-group">\n'
        '      <span class="live-state-badge state-connecting">'
        '<span class="live-dot"></span>CONNECTING</span>\n'
        '      <span class="home-live-headline">'
        "Connecting to near-realtime simulation telemetry stream&hellip;</span>\n"
        "    </div>\n"
        '    <a class="btn btn-secondary" href="./live/index.html">'
        "Open Live Monitor &rarr;</a>\n"
        "  </div>\n"
        "</section>"
    )

    domain_cards: list[str] = []
    for dom in domains:
        if not isinstance(dom, dict):
            continue
        did = str(dom["id"])
        did_esc = html.escape(did, quote=True)
        dtitle = str(dom["title"])
        ddesc = str(dom.get("description") or "")
        techs = dom.get("tech_reports") or []
        p_sims = dom.get("primary_sims") or []
        c_sims = dom.get("crossref_sims") or []
        subgroups = dom.get("subgroups") or []

        sg_pills = "".join(
            f'<span class="param-pill">{html.escape(str(sg.get("label", "")), quote=False)}</span>'
            for sg in subgroups
            if isinstance(sg, dict)
        )
        tr_links = "".join(
            f'<a href="./{html.escape(str(tm["slug"]), quote=True)}/index.html">'
            f'<strong>{html.escape(str(tm.get("nav_label") or tm.get("title") or tm["slug"]), quote=False)}</strong></a>'
            for tm in techs
            if isinstance(tm, dict)
        )
        sim_preview_items = list(p_sims)[:3] or list(c_sims)[:3]
        sim_pill_parts: list[str] = []
        for rm in sim_preview_items:
            if not isinstance(rm, dict):
                continue
            pill_extra = (
                " param-pill-default"
                if is_default_simulation_meta(rm)
                else (
                    " param-pill-default-f"
                    if (
                        is_default_f_simulation_meta(rm)
                        or is_default_bright_simulation_meta(rm)
                        or is_default_bright_slow_simulation_meta(rm)
                    )
                    else (
                        " param-pill-stage1"
                        if (
                            is_stage1_simulation_meta(rm)
                            or is_default_slow_simulation_meta(rm)
                        )
                        else ""
                    )
                )
            )
            std_t = render_standard_sim_badge(rm, tiny=True)
            sim_pill_parts.append(
                f'<a class="param-pill{pill_extra}" '
                f'href="./{html.escape(str(rm["slug"]), quote=True)}/index.html">'
                f'{std_t + " " if std_t else ""}'
                f'<code>{html.escape(str(rm["slug"]), quote=False)}</code></a>'
            )
        sim_pills = "".join(sim_pill_parts)
        cnt_lbl = f"{len(techs)} report(s) &middot; {len(p_sims)} primary"
        if c_sims:
            cnt_lbl += f" (+{len(c_sims)} ref)"

        domain_cards.append(
            f'<article class="domain-card domain-{did_esc}">\n'
            "  <div>\n"
            '    <div class="domain-card-hdr">\n'
            f'      <h3><a href="./topics/{did_esc}/index.html">{html.escape(dtitle, quote=False)}</a></h3>\n'
            f'      <span class="muted">{cnt_lbl}</span>\n'
            "    </div>\n"
            f"    <p>{html.escape(ddesc, quote=False)}</p>\n"
            f'    <div class="param-list" style="margin-top:0.55rem;">{sg_pills}</div>\n'
            "  </div>\n"
            '  <div class="domain-card-links">\n'
            + (f"    <div><strong>Studies:</strong> {tr_links}</div>\n" if tr_links else "")
            + (
                f'    <div class="param-list">{sim_pills}</div>\n'
                if sim_pills
                else '    <div class="muted">Cross-referenced runs available inside hub.</div>\n'
            )
            + f'    <a class="subpage-cta" href="./topics/{did_esc}/index.html">'
            f"Open {html.escape(str(dom.get('short_title', dtitle)), quote=False)} Hub &rarr;</a>\n"
            "  </div>\n"
            "</article>"
        )

    domains_html = (
        '<h2 id="research-domains">Research &amp; Technology Domains</h2>\n'
        "<p>Every technical study and simulation run is organized into one unified hierarchy "
        "by adaptive optics research domain:</p>\n"
        f'<div class="domain-grid">{"".join(domain_cards)}</div>'
    )

    t1_rows: list[str] = []
    for meta in study_metas:
        if not isinstance(meta, dict):
            continue
        slug = str(meta.get("slug", ""))
        slug_esc = html.escape(slug, quote=True)
        title = str(meta.get("title", slug))
        nav_lbl = str(meta.get("nav_label") or title)
        summary = str(meta.get("summary") or "")
        upd = str(meta.get("updated_utc") or "")
        did = str(domain_by_slug.get(slug) or meta.get("domain") or "bench-runtime")
        feats = meta.get("cacao_features") if isinstance(meta.get("cacao_features"), list) else []
        badges = [
            str(b)
            for b in (meta.get("badges") if isinstance(meta.get("badges"), list) else [])
            if str(b) != "FEATURED STUDY"
        ]
        refs = (
            meta.get("referenced_simulations")
            if isinstance(meta.get("referenced_simulations"), list)
            else []
        )
        feat_pills = "".join(
            f'<span class="metric-pill metric-pill-accent">{html.escape(str(f))}</span>'
            for f in feats
        )
        hl_pills = "".join(
            f'<span class="metric-pill">{html.escape(str(b))}</span>'
            for b in badges[:4]
        )
        ref_links = "".join(
            f'<a class="param-pill param-pill-diff" '
            f'href="./{html.escape(str(r), quote=True)}/index.html">'
            f'<code>{html.escape(str(r), quote=False)}</code></a>'
            for r in refs[:6]
            if str(r) in sim_slug_set or not sim_slug_set
        )
        if len(refs) > 6:
            ref_links += f'<span class="param-pill">+{len(refs) - 6} more</span>'
        repro_href = (
            f"./{slug_esc}/index.html#reproducibility-github-provenance"
            if meta.get("has_repro_section")
            else f"./{slug_esc}/index.html"
        )
        t1_rows.append(
            "<tr>"
            f'<td class="wrap-cell">'
            f'<a href="./{slug_esc}/index.html"><strong>{html.escape(title)}</strong></a>'
            f'<br><span class="muted">{html.escape(summary)}</span>'
            f'<div class="sublinks-row">'
            f'<a href="./{slug_esc}/index.html">Read {html.escape(nav_lbl)}</a>'
            f'<a href="{repro_href}">Reproduce</a>'
            "</div></td>"
            f'<td>{render_domain_badge(did, domain_map, rel_root=".")}</td>'
            f'<td class="param-cell"><div class="param-list">{feat_pills or "&mdash;"}</div></td>'
            f'<td class="param-cell"><div class="param-list">{hl_pills or "&mdash;"}</div></td>'
            f'<td class="param-cell"><div class="param-list">{ref_links or "&mdash;"}</div></td>'
            f'<td style="text-align:right;"><span class="muted">{html.escape(upd)}</span></td>'
            "</tr>"
        )

    tech_table_html = (
        '<h2 id="tech-reports">Featured Technical Reports</h2>\n'
        "<p>In-depth engineering analyses, physics studies, and architectural roadmaps linking "
        "directly to supporting closed-loop simulations.</p>\n"
        '<div class="toolbar">'
        f'<span><strong>{len(study_metas)}</strong> Technical Report(s)</span>'
        '<input type="search" id="tech-search" class="search-input" '
        'placeholder="Search technical reports, domains, or capabilities..."></div>\n'
        '<div class="table-wrap" data-sortable="1">'
        '<table id="tech-reports-table"><thead><tr>'
        "<th>Technical Report</th>"
        "<th>Domain</th>"
        "<th>CACAO Capabilities</th>"
        "<th>Key Findings</th>"
        "<th>Referenced Simulations</th>"
        '<th style="text-align:right;">Updated</th>'
        "</tr></thead><tbody>"
        + (
            "".join(t1_rows)
            if t1_rows
            else '<tr><td colspan="6" class="muted">No technical reports staged yet.</td></tr>'
        )
        + "</tbody></table></div>"
    )

    quick_links_html = (
        '<h2 id="guides-and-tools">Interactive Guides, Models &amp; Reference</h2>\n'
        '<div class="subpage-grid">'
        '<a class="subpage-card" href="./simulations/index.html">'
        '<div><h3>All Simulation Suites Matrix</h3>'
        f"<p>Filter, compare, and inspect all {len(run_metas)} closed-loop runs with "
        "parameter diffs, optical Strehl/contrast charts, and runtime explorers.</p></div>"
        '<span class="subpage-cta">Open Simulation Catalog &rarr;</span></a>'
        '<a class="subpage-card" href="./predictive-control/index.html">'
        '<div><h3>CACAO Predictive Control Guide</h3>'
        "<p>Practical human-readable guide to Diagonal AR(P), Cross-Mode Block-EOF (with "
        "ZOH ridge, wind priors, regime memory, FX &amp; multi-rate), and Cascaded Self-Learning "
        "(Global RLS + libgric): physics motivation, setup steps, presets &amp; troubleshooting.</p></div>"
        '<span class="subpage-cta">Open Predictive Control Guide &rarr;</span></a>'
        '<a class="subpage-card" href="./cal-fft-gn/index.html">'
        '<div><h3>Cal-FFT-GN Nonlinear Fourier PyWFS Guide</h3>'
        "<p>Complete technical guide to <code>cacao-fpsexec-pywfsfft</code> (the "
        "<code>DEFAULT</code> reconstructor across all 4 maintained presets, with "
        "<code>DEFAULT-MVM</code> as linear baseline): calibrated 2D-FFT Gauss-Newton "
        "forward optics, <code>R_null</code> regularization, super-Nyquist incoherent halo "
        "tracking, C11/AVX-512 engine &amp; head-to-head validation.</p></div>"
        '<span class="subpage-cta">Open Cal-FFT-GN Guide &rarr;</span></a>'
        '<a class="subpage-card" href="./turbulence/index.html">'
        '<div><h3>Default Turbulence &amp; Perturbation Model</h3>'
        "<p>7-layer Maunakea von Karman atmosphere (0.80&quot; seeing), non-stationary "
        "wind meandering &amp; gust bursts, 45 nm vibrations, and 1000 nm Subaru V-spider "
        "thermal petaling (LWE) with interactive visuals &amp; scaling calculator.</p></div>"
        '<span class="subpage-cta">Open Turbulence Model &rarr;</span></a>'
        '<a class="subpage-card" href="./algorithms/index.html">'
        '<div><h3>Algorithms &amp; Dependency Matrix</h3>'
        "<p>Color-coded catalog and 2D matrix distinguishing Offline Calibration, Online "
        "Calibration, and RT Operation using short <code>CODE/OPT</code> tags, with a "
        "dedicated webpage per entry.</p></div>"
        '<span class="subpage-cta">Open Algorithms Matrix &rarr;</span></a>'
        '<a class="subpage-card" href="./reference/index.html">'
        '<div><h3>Simulator &amp; CACAO Options Reference</h3>'
        "<p>Searchable tables for every <code>.bench</code> optical element key, "
        "all <code>cacaosim</code>, <code>milkatmturb</code> &amp; <code>cacao</code> "
        "predictive-control FPS compute units, runner CLI flags, and "
        "<code>CACAO_*</code> environment variables.</p></div>"
        '<span class="subpage-cta">Open Options Reference &rarr;</span></a>'
        '<a class="subpage-card" href="./stack/index.html">'
        '<div><h3>Open-Source Stack &amp; Reproduction</h3>'
        "<p>Pinned commits across all 9 MILK/CACAO/cacaosim repositories, CMake build "
        "steps, CLI replay commands, and guide to adding new topics.</p></div>"
        '<span class="subpage-cta">Open Stack &amp; Guides &rarr;</span></a>'
        "</div>"
    )

    guide_html = (
        '<section class="guide-box" id="quick-guide" aria-label="Quick navigation guide">\n'
        '  <div class="guide-hdr">'
        "<h2>Quick Guide</h2>"
        '<span class="muted">How topics, technical reports, and simulations are organized</span>'
        "</div>\n"
        '  <div class="guide-grid">\n'
        '    <div class="guide-step">\n'
        '      <div class="guide-step-title"><span class="guide-num">1</span>'
        "<strong>Browse by Research Domain</strong></div>\n"
        '      <p>Use <strong>Topics &#9662;</strong> or the '
        f'<a href="#research-domains">{len(domains)} domain cards</a> below for Wavefront Control, '
        "Calibration &amp; SysID, Coronagraphy &amp; LLOWFS, Optical Bench &amp; Runtime, "
        "Hardware &amp; DM Dynamics, or Atmosphere &amp; Chromatic Optics hubs.</p>\n"
        "    </div>\n"
        '    <div class="guide-step">\n'
        '      <div class="guide-step-title"><span class="guide-num">2</span>'
        "<strong>Reports vs. Multi-View Simulations</strong></div>\n"
        '      <p>Start with <a href="#tech-reports">Technical Reports</a> for multi-run '
        "physics studies; open any simulation for up to 7 views "
        "(<em>Overview</em>, <em>Config</em>, <em>Optical</em>, <em>EOF</em>, "
        "<em>PyWFS</em>, <em>Runtime</em>, <em>How to Run</em>).</p>\n"
        "    </div>\n"
        '    <div class="guide-step">\n'
        '      <div class="guide-step-title"><span class="guide-num">3</span>'
        "<strong>Filter, Compare &amp; Search</strong></div>\n"
        '      <p>Use the <a href="./simulations/index.html">Simulations Catalog</a> to filter '
        "runs and plot Strehl/WFE/contrast side by side, or press <kbd>/</kbd> anywhere for "
        "instant site search.</p>\n"
        "    </div>\n"
        '    <div class="guide-step">\n'
        '      <div class="guide-step-title"><span class="guide-num">4</span>'
        "<strong>Build &amp; Reproduce Locally</strong></div>\n"
        '      <p>Open <a href="./stack/index.html">Stack &amp; Guides</a> for pinned commits '
        "across all 9 MILK/CACAO/<code>cacaosim</code> repos, CLI replay commands, and adding "
        "reports via <code>taxonomy.json</code>.</p>\n"
        "    </div>\n"
        "  </div>\n"
        "</section>"
    )

    body = "\n\n".join(
        [hero_html, live_banner_html, guide_html, domains_html, tech_table_html, quick_links_html]
    )
    return render_page_shell(
        title="cacao-work · AO Knowledge Repository & Simulation Reports",
        rel_root=".",
        hierarchy=hierarchy,
        body_html=body,
        active_nav="home",
        page_kind="home",
        show_sidebar=False,
        page_scripts=("sim_catalog.js",),
        footer_right="Self-contained interactive static knowledge repository",
    )
