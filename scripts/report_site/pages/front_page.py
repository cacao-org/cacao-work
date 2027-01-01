#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Redesigned Observatory Executive Hub Front Page (index.html and reports.html)."""

from __future__ import annotations

import html

from ..extractors.common import (
    is_default_bright_simulation_meta,
    is_default_bright_slow_simulation_meta,
    is_default_f_simulation_meta,
    is_default_faint_simulation_meta,
    is_default_simulation_meta,
    is_default_slow_simulation_meta,
    is_stage1_simulation_meta,
)
from .fragments import (
    format_sim_display_name,
    kpi_card,
    pick_study_hero_image,
    render_domain_badge,
    render_standard_sim_badge,
    safe_json_embed,
)
from .interactive_widgets import (
    render_optical_bench_widget,
    render_wipe_comparator_widget,
)
from .shell import render_page_shell


def _build_preset_entry(
    sim: dict[str, object],
    *,
    short_label: str,
    ref_cmp: dict[str, object] | None,
    ref_tag: str,
) -> dict[str, object]:
    slug = str(sim.get("slug") or "")
    cmp = sim.get("comparison") if isinstance(sim.get("comparison"), dict) else {}
    media = sim.get("showcase_media") if isinstance(sim.get("showcase_media"), dict) else {}
    params = sim.get("parameters") if isinstance(sim.get("parameters"), dict) else {}
    phys_t = str(params.get("phys_time") or "").strip()
    video_name = str(media.get("video") or "")
    poster_name = str(media.get("poster") or "")
    img_name = str(media.get("img") or "")
    media_tag = (
        "200 ms Slow-Mo · Live WFS & PSF Evolution"
        if "short" in video_name
        else (
            f"{phys_t} Closed-Loop · WFS & PSF Evolution"
            if video_name and phys_t
            else ("Closed-Loop · WFS & PSF Evolution" if video_name else "Closed-Loop Optical PSF Summary")
        )
    )

    def _delta(val: object, ref: object, unit: str, lower_better: bool = False) -> tuple[str, bool]:
        if not isinstance(val, (int, float)) or not isinstance(ref, (int, float)) or not ref_tag:
            return ("", False)
        diff = float(val) - float(ref)
        good = (diff < -1e-6) if lower_better else (diff > 1e-6)
        sign = "+" if diff > 0 else ""
        return (f"{sign}{diff:.1f}{unit} {ref_tag}", good)

    stats: list[dict[str, object]] = []
    if cmp.get("nir_sr_pct") is not None:
        d, g = _delta(cmp.get("nir_sr_pct"), (ref_cmp or {}).get("nir_sr_pct"), "%")
        stats.append({"label": "H-Band SR", "value": f'{float(cmp["nir_sr_pct"]):.1f}%', "delta": d, "delta_good": g})
    if cmp.get("vis_sr_pct") is not None:
        d, g = _delta(cmp.get("vis_sr_pct"), (ref_cmp or {}).get("vis_sr_pct"), "%")
        stats.append({"label": "Vis 0.75 µm SR", "value": f'{float(cmp["vis_sr_pct"]):.1f}%', "delta": d, "delta_good": g})
    if cmp.get("wfe_nm") is not None:
        d, g = _delta(cmp.get("wfe_nm"), (ref_cmp or {}).get("wfe_nm"), " nm", lower_better=True)
        stats.append({"label": "Final WFE", "value": f'{float(cmp["wfe_nm"]):.1f} nm', "delta": d, "delta_good": g})
    if cmp.get("planet_contrast_3_10ld") is not None:
        stats.append({"label": "Coro 3–10 λ/D", "value": f'{float(cmp["planet_contrast_3_10ld"]):.2e}', "delta": "", "delta_good": False})

    badge_html = (
        render_standard_sim_badge(sim, compact=True)
        or '<span class="metric-pill metric-pill-accent">Featured Run</span>'
    )
    return {
        "slug": slug,
        "short_label": short_label,
        "display_name": format_sim_display_name(sim),
        "badge_html": badge_html,
        "report_href": f"./{slug}/index.html",
        "optical_href": f"./{slug}/optical.html",
        "video_src": f"./{slug}/{video_name}" if video_name else "",
        "poster_src": f"./{slug}/{poster_name}" if poster_name else "",
        "img_src": f"./{slug}/{img_name}" if img_name else "",
        "media_tag": media_tag,
        "stats": stats,
    }


def _build_wipe_config(
    default_sim: dict[str, object] | None,
    bright_sim: dict[str, object] | None,
    slow_sim: dict[str, object] | None,
    bright_slow_sim: dict[str, object] | None,
) -> dict[str, object]:
    """Build consistent (regime pairs x shared optical panels) config for drag-to-wipe comparator."""
    if not isinstance(default_sim, dict) or not default_sim.get("slug"):
        return {}
    dslug = str(default_sim["slug"])
    dfigs = set(default_sim.get("staged_figures") or []) if isinstance(default_sim.get("staged_figures"), list) else set()
    dcmp = default_sim.get("comparison") if isinstance(default_sim.get("comparison"), dict) else {}
    dwfe = f'{float(dcmp["wfe_nm"]):.1f} nm' if dcmp.get("wfe_nm") is not None else ""
    dcon = f'{float(dcmp["planet_contrast_3_10ld"]):.2e}' if dcmp.get("planet_contrast_3_10ld") is not None else ""
    d_meta = ", ".join(x for x in (dwfe, dcon) if x)

    candidate_panels = (
        ("coro_before_after_psf.png", "Coronagraph PSF"),
        ("psf_comparison_2x3.png", "Vis & H PSFs (2×3)"),
        ("psf_radial_profiles.png", "Radial Profiles"),
        ("coro_lyot_stop_illumination.png", "Lyot Stop"),
    )
    pair_specs = (
        (bright_sim, "DEFAULT (m=8) vs. BRIGHT (m=6)", "BRIGHT (m=6)"),
        (slow_sim, "DEFAULT (1× Wind) vs. SLOW (0.05×)", "SLOW (0.05×)"),
        (bright_slow_sim, "DEFAULT vs. BRIGHT-SLOW", "BRIGHT-SLOW (m=6, 0.05×)"),
    )
    valid_others: list[tuple[dict[str, object], str, str, set[str]]] = []
    for other, tab_lbl, other_name in pair_specs:
        if not isinstance(other, dict) or not other.get("slug"):
            continue
        ofigs = set(other.get("staged_figures") or []) if isinstance(other.get("staged_figures"), list) else set()
        if dfigs & ofigs:
            valid_others.append((other, tab_lbl, other_name, ofigs))
    if not valid_others:
        return {}

    # Include ONLY panels present across DEFAULT and ALL compared presets so every
    # regime comparison renders the exact same figure layout pixel-for-pixel.
    common_figs = set(dfigs)
    for _, _, _, ofigs in valid_others:
        common_figs &= ofigs

    panels = [
        {"file": fn, "label": plbl}
        for fn, plbl in candidate_panels
        if fn in common_figs
    ]
    if not panels:
        return {}

    pairs: list[dict[str, str]] = []
    for other, tab_lbl, other_name, _ in valid_others:
        oslug = str(other["slug"])
        ocmp = other.get("comparison") if isinstance(other.get("comparison"), dict) else {}
        owfe = f'{float(ocmp["wfe_nm"]):.1f} nm' if ocmp.get("wfe_nm") is not None else ""
        ocon = f'{float(ocmp["planet_contrast_3_10ld"]):.2e}' if ocmp.get("planet_contrast_3_10ld") is not None else ""
        r_meta = ", ".join(x for x in (owfe, ocon) if x)
        pairs.append(
            {
                "tab_label": tab_lbl,
                "left_slug": f"./{dslug}",
                "right_slug": f"./{oslug}",
                "left_label": f"LEFT: DEFAULT ({d_meta})" if d_meta else "LEFT: DEFAULT",
                "right_label": f"RIGHT: {other_name} ({r_meta})" if r_meta else f"RIGHT: {other_name}",
            }
        )
    return {"pairs": pairs, "panels": panels}


def build_front_page_html(hierarchy: dict[str, object]) -> str:
    """Render the Observatory Executive Hub Front Page."""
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
    default_faint_sim = next(
        (m for m in run_metas if isinstance(m, dict) and is_default_faint_simulation_meta(m)),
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

    s1cmp = (
        stage1_sim.get("comparison")
        if isinstance(stage1_sim, dict) and isinstance(stage1_sim.get("comparison"), dict)
        else {}
    )
    defcmp = (
        default_sim.get("comparison")
        if isinstance(default_sim, dict) and isinstance(default_sim.get("comparison"), dict)
        else {}
    )

    # Live Hero 4-Preset Switcher entries
    preset_entries: list[dict[str, object]] = []
    if isinstance(featured_sim, dict) and featured_sim.get("slug"):
        is_f_def = is_default_simulation_meta(featured_sim)
        show_s1 = bool(is_f_def and stage1_sim and stage1_sim.get("slug") != featured_sim.get("slug"))
        preset_entries.append(
            _build_preset_entry(
                featured_sim,
                short_label="DEFAULT (m=8, 1×)" if is_f_def else format_sim_display_name(featured_sim, compact=True),
                ref_cmp=s1cmp if show_s1 else None,
                ref_tag="vs S1" if show_s1 else "",
            )
        )
        for psim, plbl in (
            (default_bright_sim, "BRIGHT (m=6)"),
            (default_slow_sim, "SLOW (0.05×)"),
            (default_bright_slow_sim, "BRIGHT-SLOW"),
            (default_faint_sim, "FAINT (m=10.5)"),
        ):
            if isinstance(psim, dict) and psim.get("slug") and psim.get("slug") != featured_sim.get("slug"):
                preset_entries.append(
                    _build_preset_entry(
                        psim,
                        short_label=plbl,
                        ref_cmp=defcmp if defcmp else None,
                        ref_tag="vs DEF" if defcmp else "",
                    )
                )

    preset_bar_html = ""
    if len(preset_entries) >= 2:
        pbtns = "".join(
            f'<button type="button" class="hero-preset-btn{" active" if i == 0 else ""}" '
            f'role="tab" aria-selected="{"true" if i == 0 else "false"}" '
            f'data-hero-preset="{i}">{html.escape(str(pe["short_label"]), quote=False)}</button>'
            for i, pe in enumerate(preset_entries)
        )
        preset_bar_html = (
            '<div class="hero-preset-bar" id="hero-preset-bar" role="tablist" '
            f'aria-label="Maintained benchmark presets">{pbtns}</div>\n'
            f'<script type="application/json" id="hero-presets-data">{safe_json_embed(preset_entries)}</script>'
        )

    showcase_html = ""
    if preset_entries:
        first = preset_entries[0]
        fslug = str(first["slug"])
        fslug_esc = html.escape(fslug, quote=True)
        is_f_def = bool(isinstance(featured_sim, dict) and is_default_simulation_meta(featured_sim))
        show_delta = bool(is_f_def and stage1_sim and stage1_sim.get("slug") != fslug)

        media_el = ""
        if first["video_src"]:
            pattr = f' poster="{html.escape(str(first["poster_src"]), quote=True)}"' if first["poster_src"] else ""
            media_el = (
                f'<a class="hero-media-frame" href="{html.escape(str(first["optical_href"]), quote=True)}" '
                'title="Open Optical Performance &amp; interactive telemetry">'
                f'<video autoplay loop muted playsinline preload="metadata"{pattr}>'
                f'<source src="{html.escape(str(first["video_src"]), quote=True)}" type="video/mp4"></video>'
                f'<span class="hero-media-tag">{html.escape(str(first["media_tag"]), quote=False)}</span></a>'
            )
        elif first["img_src"]:
            media_el = (
                f'<a class="hero-media-frame" href="{html.escape(str(first["optical_href"]), quote=True)}" '
                'title="Open Optical Performance report">'
                f'<img src="{html.escape(str(first["img_src"]), quote=True)}" alt="Featured simulation PSF preview">'
                f'<span class="hero-media-tag">{html.escape(str(first["media_tag"]), quote=False)}</span></a>'
            )

        m_items = []
        for st in first["stats"]:  # type: ignore[union-attr]
            d_txt = str(st.get("delta") or "")
            d_cls = "hero-delta hero-delta-good" if st.get("delta_good") else "hero-delta"
            dc = f'<span class="{d_cls}">{html.escape(d_txt, quote=False)}</span>' if d_txt else ""
            m_items.append(
                f'<div class="hero-stat"><span class="hero-stat-lbl">{html.escape(str(st["label"]), quote=False)}</span>'
                f'<strong>{html.escape(str(st["value"]), quote=False)}</strong>{dc}</div>'
            )

        cmp_links: list[str] = []
        preset_suite = [
            m
            for m in (
                default_sim,
                default_bright_sim,
                default_slow_sim,
                default_bright_slow_sim,
                default_faint_sim,
            )
            if isinstance(m, dict) and m.get("slug")
        ]
        if is_f_def and len(preset_suite) >= 2:
            suite_slugs = ",".join(html.escape(str(m["slug"]), quote=True) for m in preset_suite)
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

        showcase_html = (
            '<aside class="hero-showcase" data-stage="dark" aria-label="Featured simulation benchmark">\n'
            '  <div class="hero-showcase-hdr">\n'
            f'    <div><span id="hero-sc-badge">{first["badge_html"]}</span> '
            f'<a id="hero-sc-slug-link" href="{html.escape(str(first["report_href"]), quote=True)}" '
            f'title="{fslug_esc}"><strong>{html.escape(str(first["display_name"]), quote=False)}</strong></a></div>\n'
            f'    <a class="muted" id="hero-sc-opt-link" href="{html.escape(str(first["optical_href"]), quote=True)}">Optical &rarr;</a>\n'
            "  </div>\n"
            f'  <div id="hero-sc-media">{media_el}</div>\n'
            + (f'  <div class="hero-stat-row" id="hero-sc-stats">{"".join(m_items)}</div>\n' if m_items else "")
            + '  <div class="hero-showcase-foot">\n'
            f'    <a class="btn-sm" id="hero-sc-open-btn" href="{html.escape(str(first["report_href"]), quote=True)}">Open {html.escape(str(first["short_label"]), quote=False)} Report</a>\n'
            f'    {" ".join(cmp_links)}\n'
            "  </div>\n"
            "</aside>"
        )

    hero_cls = "hero-banner hero-split" if showcase_html else "hero-banner"
    hero_html = (
        f'<section class="{hero_cls}" data-hero-style="observatory">\n'
        '  <div class="hero-main">\n'
        '    <div class="hero-eyebrow">Subaru 7.95 m &middot; AO3k + SCExAO + IP-S Lyot Coronagraph</div>\n'
        "    <h1>Extreme Adaptive Optics Knowledge Repository</h1>\n"
        "    <p>Open-source hardware-in-the-loop adaptive optics simulation, real-time predictive control, "
        "system identification, and coronagraphic research coupling "
        '<a href="https://github.com/cacao-org/cacao" target="_blank" rel="noopener"><strong>cacao</strong></a>, '
        '<a href="https://github.com/milk-org/milk" target="_blank" rel="noopener"><strong>milk</strong></a> / '
        '<a href="https://github.com/milk-org/ImageStreamIO" target="_blank" rel="noopener"><strong>ImageStreamIO</strong></a>, '
        '<a href="https://github.com/cacao-org/cacaosim" target="_blank" rel="noopener"><strong>cacaosim</strong></a>, '
        '<a href="https://github.com/oguyon/AtmosphericTurbulenceSimul" target="_blank" rel="noopener"><strong>milkatmturb</strong></a>, '
        'and <a href="https://github.com/milk-org/milk-mltools" target="_blank" rel="noopener"><strong>milk-mltools</strong></a>.</p>\n'
        f"    {preset_bar_html}\n"
        '    <div class="kpi-grid">'
        + kpi_card("Research Domains", str(len(domains)), "Unified AO hierarchy")
        + kpi_card("Technical Studies", str(len(study_metas)), "Physics & SysID")
        + kpi_card("Simulation Suites", str(len(run_metas)), "Multi-view reports")
        + kpi_card("Interactive Tools", "12+", "Lab, 3D EOF, Bode & Wind")
        + "</div>\n"
        '    <div class="hero-actions">'
        '<a class="btn" href="./lab/index.html">Launch Interactive Lab &rarr;</a>'
        '<a class="btn btn-secondary" href="./simulations/index.html">Browse Simulations</a>'
        '<a class="btn btn-secondary" href="./algorithms/index.html">Algorithms Matrix</a>'
        '<a class="btn btn-secondary" href="./stack/index.html">Stack &amp; Repro</a>'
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

    # Compact 1-row Quick Guide · Start Here task switcher (replaces 4-box wall)
    guide_html = (
        '<section id="quick-guide" aria-label="Quick Guide — Start Here">\n'
        '  <div class="wipe-toolbar" style="margin-bottom:0.45rem;">'
        '<span class="muted"><strong>Quick Guide</strong> &middot; Jump directly to what you need, or press <kbd>/</kbd> anywhere to search</span></div>\n'
        '  <div class="start-here-strip">\n'
        '    <a class="start-here-card" href="./simulations/index.html">'
        '<div><strong>Compare AO Performance</strong><span>Filter runs &amp; visual A/B studio</span></div>'
        '<span class="start-here-arrow">&rarr;</span></a>\n'
        '    <a class="start-here-card" href="./predictive-control/index.html">'
        '<div><strong>Tune Control Loops</strong><span>Block-EOF, Cal-FFT-GN &amp; Bode lab</span></div>'
        '<span class="start-here-arrow">&rarr;</span></a>\n'
        '    <a class="start-here-card" href="#tech-reports">'
        '<div><strong>Study Hardware Physics</strong><span>20 kHz DM ripples, ADC &amp; IP-S FPM</span></div>'
        '<span class="start-here-arrow">&rarr;</span></a>\n'
        '    <a class="start-here-card" href="./run/index.html">'
        '<div><strong>Run a Simulation</strong><span>Configure &amp; queue on scexaoda</span></div>'
        '<span class="start-here-arrow">&rarr;</span></a>\n'
        "  </div>\n"
        "</section>"
    )

    # Interactive Clickable Subaru AO3k + SCExAO Optical Bench SVG
    bench_html = render_optical_bench_widget(
        rel_root=".",
        sim_meta=featured_sim if isinstance(featured_sim, dict) else None,
        section_id="interactive-optical-bench",
    )

    # Inline Drag-to-Wipe Optical Comparator (consistent panel across all compared presets)
    wipe_cfg = _build_wipe_config(default_sim, default_bright_sim, default_slow_sim, default_bright_slow_sim)
    wipe_html = render_wipe_comparator_widget(wipe_cfg)

    # Visual Technical Studies Gallery + Toggleable Compact Table (#tech-reports-table preserved!)
    vr_cards: list[str] = []
    t1_rows: list[str] = []
    dom_counts: dict[str, int] = {}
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
        dom_counts[did] = dom_counts.get(did, 0) + 1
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
        hero_fig = pick_study_hero_image(meta)
        thumb_html = (
            f'<img src="./{slug_esc}/{html.escape(hero_fig, quote=True)}" '
            f'alt="{html.escape(title, quote=True)}" loading="lazy">'
            if hero_fig
            else f'<div class="lab-thumb-fallback"><span>{html.escape(nav_lbl, quote=False)}</span></div>'
        )
        key_stat = str(badges[0]) if badges else (f"{len(refs)} linked runs" if refs else "Technical Study")
        vr_cards.append(
            f'<a class="visual-report-card" href="./{slug_esc}/index.html" data-domain="{html.escape(did, quote=True)}">\n'
            f'  <div class="visual-report-thumb">{thumb_html}</div>\n'
            '  <div class="visual-report-body">\n'
            f'    <div>{render_domain_badge(did, domain_map, rel_root=".", linked=False)}</div>\n'
            f'    <h3>{html.escape(title, quote=False)}</h3>\n'
            f'    <p>{html.escape(summary, quote=False)}</p>\n'
            '    <div class="visual-report-foot">'
            f'<span>{html.escape(key_stat[:36], quote=False)}</span>'
            '<strong>Read Study &rarr;</strong></div>\n'
            "  </div>\n"
            "</a>"
        )

        feat_pills = "".join(
            f'<span class="metric-pill metric-pill-accent">{html.escape(str(f))}</span>'
            for f in feats[:3]
        )
        hl_pills = "".join(
            f'<span class="metric-pill">{html.escape(str(b))}</span>'
            for b in badges[:2]
        )
        ref_links = "".join(
            f'<a class="param-pill param-pill-diff" '
            f'href="./{html.escape(str(r), quote=True)}/index.html">'
            f'<code>{html.escape(str(r), quote=False)}</code></a>'
            for r in refs[:4]
            if str(r) in sim_slug_set or not sim_slug_set
        )
        t1_rows.append(
            f'<tr data-domain="{html.escape(did, quote=True)}">'
            f'<td class="wrap-cell">'
            f'<a href="./{slug_esc}/index.html"><strong>{html.escape(title)}</strong></a>'
            f'<br><span class="muted">{html.escape(summary)}</span></td>'
            f'<td>{render_domain_badge(did, domain_map, rel_root=".")}</td>'
            f'<td class="param-cell"><div class="param-list">{feat_pills or "&mdash;"}</div></td>'
            f'<td class="param-cell"><div class="param-list">{hl_pills or "&mdash;"}</div></td>'
            f'<td class="param-cell"><div class="param-list">{ref_links or "&mdash;"}</div></td>'
            f'<td style="text-align:right;"><span class="muted">{html.escape(upd)}</span></td>'
            "</tr>"
        )

    dom_filter_chips = [
        f'<button type="button" class="filter-chip active" data-report-domain="all">All ({len(study_metas)})</button>'
    ]
    for dom in domains:
        if not isinstance(dom, dict):
            continue
        did = str(dom["id"])
        cnt = dom_counts.get(did, 0)
        if cnt > 0:
            dom_filter_chips.append(
                f'<button type="button" class="filter-chip" data-report-domain="{html.escape(did, quote=True)}">'
                f'{html.escape(str(dom.get("short_title", did)), quote=False)} ({cnt})</button>'
            )

    tech_table_html = (
        '<section id="tech-reports">\n'
        '  <div class="wipe-toolbar">\n'
        '    <div><h2 style="margin:0;border:none;padding:0;">Featured Technical Studies &amp; Reports</h2>'
        '<p class="muted" style="margin:0.2rem 0 0;">Visual cards reusing each study&apos;s hero figure, filterable by AO domain.</p></div>\n'
        '    <div class="filter-chip-row">\n'
        '      <button type="button" class="filter-chip active" data-report-view="cards">Cards</button>\n'
        '      <button type="button" class="filter-chip" data-report-view="table">Table</button>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="visual-report-toolbar">\n'
        f'    <div class="filter-chip-row">{"".join(dom_filter_chips)}</div>\n'
        '    <input type="search" id="tech-search" class="search-input" '
        'placeholder="Filter technical studies...">\n'
        "  </div>\n"
        f'  <div class="visual-report-grid" id="visual-reports-grid">{"".join(vr_cards)}</div>\n'
        '  <div class="table-wrap hidden" id="tech-reports-table-wrap" data-sortable="1">'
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
        + "</tbody></table></div>\n"
        "</section>"
    )

    # Streamlined Research Domains Bento Grid (clean hierarchy, no pill soup)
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

        tr_links = " &middot; ".join(
            f'<a href="./{html.escape(str(tm["slug"]), quote=True)}/index.html">'
            f'{html.escape(str(tm.get("nav_label") or tm.get("title") or tm["slug"]), quote=False)}</a>'
            for tm in list(techs)[:3]
            if isinstance(tm, dict)
        )
        sim_preview_items = list(p_sims)[:2] or list(c_sims)[:2]
        sim_links = " &middot; ".join(
            f'<a href="./{html.escape(str(rm["slug"]), quote=True)}/index.html">'
            f'{html.escape(format_sim_display_name(rm, compact=True), quote=False)}</a>'
            for rm in sim_preview_items
            if isinstance(rm, dict) and rm.get("slug")
        )
        cnt_lbl = f"{len(techs)} studies &middot; {len(p_sims) + len(c_sims)} sims"

        domain_cards.append(
            f'<article class="domain-card domain-{did_esc}">\n'
            "  <div>\n"
            '    <div class="domain-card-hdr">\n'
            f'      <h3><a href="./topics/{did_esc}/index.html">{html.escape(dtitle, quote=False)}</a></h3>\n'
            f'      <span class="muted">{cnt_lbl}</span>\n'
            "    </div>\n"
            f"    <p>{html.escape(ddesc, quote=False)}</p>\n"
            "  </div>\n"
            '  <div class="domain-card-links">\n'
            + (f"    <div class=\"muted\"><strong>Studies:</strong> {tr_links}</div>\n" if tr_links else "")
            + (f"    <div class=\"muted\"><strong>Runs:</strong> {sim_links}</div>\n" if sim_links else "")
            + f'    <a class="subpage-cta" href="./topics/{did_esc}/index.html">'
            f"Open {html.escape(str(dom.get('short_title', dtitle)), quote=False)} Hub &rarr;</a>\n"
            "  </div>\n"
            "</article>"
        )

    domains_html = (
        '<h2 id="research-domains">Research &amp; Technology Domains</h2>\n'
        f'<div class="domain-grid">{"".join(domain_cards)}</div>'
    )

    quick_links_html = (
        '<h2 id="guides-and-tools">Flagship Guides, Playgrounds &amp; Reference</h2>\n'
        '<div class="subpage-grid">'
        '<a class="subpage-card" href="./lab/index.html">'
        '<div><h3>Interactive AO Lab</h3>'
        "<p>Launch 3D EOF matrices, Wind-Layers Animator, selfRM viewer, Optical Explorer, "
        "Video Studio, and physics playgrounds from one hub.</p></div>"
        '<span class="subpage-cta">Open Interactive Lab &rarr;</span></a>'
        '<a class="subpage-card" href="./predictive-control/index.html">'
        '<div><h3>Predictive Control Guide + Bode Lab</h3>'
        "<p>Diagonal AR(P), Cross-Mode Block-EOF, Cascaded Self-Learning, ModalOpt, CMODES "
        "&amp; live closed-loop |RTF(f)| Bode playground.</p></div>"
        '<span class="subpage-cta">Open Predictive Control Guide &rarr;</span></a>'
        '<a class="subpage-card" href="./cal-fft-gn/index.html">'
        '<div><h3>Nonlinear Fourier PyWFS Guide (<code>Cal-FFT-GN</code>) + Lab</h3>'
        "<p>Nonlinear 2D-FFT Gauss-Newton reconstructor (DEFAULT across all 4 presets), "
        "null-space regularization &amp; interactive optical-gain playground.</p></div>"
        '<span class="subpage-cta">Open Nonlinear PyWFS Guide &rarr;</span></a>'
        '<a class="subpage-card" href="./turbulence/index.html">'
        '<div><h3>Maunakea Turbulence Model</h3>'
        "<p>7-layer Cn&sup2; atmosphere, non-stationary wind meandering, 45 nm vibrations, "
        "Subaru V-spider petaling &amp; interactive scaling calculator.</p></div>"
        '<span class="subpage-cta">Open Turbulence Model &rarr;</span></a>'
        '<a class="subpage-card" href="./algorithms/index.html">'
        '<div><h3>Algorithms &amp; Dependency Matrix</h3>'
        "<p>36-entry interactive AO pipeline configurator mapping Offline Calibration, Online "
        "Calibration &amp; RT Operation with live CLI generator.</p></div>"
        '<span class="subpage-cta">Open Algorithms Matrix &rarr;</span></a>'
        '<a class="subpage-card" href="./reference/index.html">'
        '<div><h3>Simulator &amp; CACAO Options Reference</h3>'
        "<p>Searchable reference for every .bench key, FPS compute unit parameter, runner CLI "
        "flag, and CACAO_* environment variable.</p></div>"
        '<span class="subpage-cta">Open Options Reference &rarr;</span></a>'
        '<a class="subpage-card" href="./stack/index.html">'
        '<div><h3>Open-Source Stack &amp; Reproduction</h3>'
        "<p>Pinned commits across all 9 MILK/CACAO/cacaosim repositories, CMake build "
        "steps, and CLI replay workflows.</p></div>"
        '<span class="subpage-cta">Open Stack &amp; Guides &rarr;</span></a>'
        "</div>"
    )

    body = "\n\n".join(
        p
        for p in (
            hero_html,
            guide_html,
            live_banner_html,
            bench_html,
            wipe_html,
            tech_table_html,
            domains_html,
            quick_links_html,
        )
        if p
    )
    return render_page_shell(
        title="SCExAO · CACAO AO Knowledge Repository & Simulation Reports",
        rel_root=".",
        hierarchy=hierarchy,
        body_html=body,
        active_nav="home",
        page_kind="home",
        show_sidebar=False,
        page_scripts=("sim_catalog.js", "redesign_ui.js"),
        footer_right="Observatory AO Knowledge Repository · Subaru AO3k + SCExAO",
    )
