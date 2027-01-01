#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared responsive page shell: pull-down navbar, collapsible sidebar, and search modal."""

from __future__ import annotations

import html

from ..assets import render_css_tags, render_js_tags
from ..constants import LIVE_STATUS_RTDB_URL
from ..extractors.common import (
    is_default_bright_simulation_meta,
    is_default_bright_slow_simulation_meta,
    is_default_f_simulation_meta,
    is_default_faint_simulation_meta,
    is_default_simulation_meta,
    is_default_slow_simulation_meta,
    is_stage1_simulation_meta,
    is_standard_simulation_meta,
)
from .fragments import format_sim_display_name, mermaid_tag, render_standard_sim_badge


_DOMAIN_ACCENTS: dict[str, str] = {
    "wavefront-control": "var(--domain-wavefront-control)",
    "calibration-sysid": "var(--domain-calibration-sysid)",
    "coronagraphy-lowfs": "var(--domain-coronagraphy-lowfs)",
    "bench-runtime": "var(--domain-bench-runtime)",
    "hardware-dynamics": "var(--domain-hardware-dynamics)",
    "atmosphere-optics": "var(--domain-atmosphere-optics)",
}


def render_nav_inner(
    rel_root: str,
    hierarchy: dict[str, object],
    *,
    active_nav: str = "",
    has_sidebar: bool = True,
) -> str:
    """Render the streamlined 6-slot top navbar with 2-column Explore mega-menu."""
    base = rel_root.rstrip("/") or "."
    domains = hierarchy.get("domains") or []
    run_metas = hierarchy.get("run_metas") or []

    # Left column of Explore mega-menu: all 6 Research Domain hubs
    mega_dom_items: list[str] = ['<div class="drop-group-title">Research Domains</div>']
    for dom in domains:
        if not isinstance(dom, dict):
            continue
        did = str(dom["id"])
        dtitle = str(dom["title"])
        dshort = str(dom.get("short_title") or dtitle)
        t_list = dom.get("tech_reports") or []
        p_sims = dom.get("primary_sims") or []
        c_sims = dom.get("crossref_sims") or []
        sim_cnt = len(p_sims) + len(c_sims)
        dot_c = _DOMAIN_ACCENTS.get(did, "var(--accent)")
        sub_txt = f"{len(t_list)} studies &middot; {sim_cnt} sims"
        mega_dom_items.append(
            f'<a class="drop-item mega-item" href="{base}/topics/{html.escape(did, quote=True)}/index.html">'
            f'<span class="mega-dot" style="background:{dot_c}"></span>'
            f'<span><strong>{html.escape(dshort, quote=False)}</strong>'
            f'<span class="drop-item-sub">{sub_txt}</span></span></a>'
        )

    # Right column of Explore mega-menu: canonical Flagship Guides + Stack (zero duplicates!)
    mega_guide_items = (
        '<div class="drop-group-title">Flagship Technical Guides</div>'
        f'<a class="drop-item mega-item" href="{base}/predictive-control/index.html">'
        '<span class="mega-dot" style="background:var(--accent-vis)"></span>'
        '<span><strong>Predictive Control Guide</strong>'
        '<span class="drop-item-sub">AR(P), Block-EOF, Self-Learning &amp; Bode Lab</span></span></a>'
        f'<a class="drop-item mega-item" href="{base}/cal-fft-gn/index.html">'
        '<span class="mega-dot" style="background:var(--accent-vis)"></span>'
        '<span><strong>Cal-FFT-GN Fourier PyWFS Guide</strong>'
        '<span class="drop-item-sub">Nonlinear 2D-FFT Gauss-Newton &amp; R_null Lab</span></span></a>'
        f'<a class="drop-item mega-item" href="{base}/turbulence/index.html">'
        '<span class="mega-dot" style="background:var(--domain-atmosphere-optics)"></span>'
        '<span><strong>Turbulence &amp; Perturbation Model</strong>'
        '<span class="drop-item-sub">7-layer Maunakea, wind, vib &amp; LWE calculator</span></span></a>'
        '<div class="drop-group-title">Repository &amp; Reproduction</div>'
        f'<a class="drop-item mega-item" href="{base}/stack/index.html">'
        '<span class="mega-dot" style="background:var(--domain-bench-runtime)"></span>'
        '<span><strong>Open-Source Stack &amp; Build Guide</strong>'
        '<span class="drop-item-sub">9 MILK/CACAO repos &amp; reproduction workflow</span></span></a>'
        '<a class="drop-item mega-item" href="https://github.com/cacao-org/cacao-work" '
        'target="_blank" rel="noopener">'
        '<span class="mega-dot" style="background:var(--muted)"></span>'
        '<span><strong>GitHub: cacao-org/cacao-work &nearr;</strong>'
        '<span class="drop-item-sub">Source scripts, benchmarks &amp; CI tests</span></span></a>'
    )

    sim_items: list[str] = [
        f'<a class="drop-item" href="{base}/simulations/index.html">'
        f'<span><strong>All Simulations Matrix</strong>'
        f'<span class="drop-item-sub">Filter, compare &amp; sort staged AO runs</span></span>'
        f'<span class="drop-count">{len(run_metas)}</span></a>',
    ]
    std_sims = [
        rm for rm in run_metas if isinstance(rm, dict) and is_standard_simulation_meta(rm)
    ]
    std_slugs = {str(rm.get("slug", "")) for rm in std_sims if rm.get("slug")}
    if std_sims:
        sim_items.append('<div class="drop-group-title">Standard Reference</div>')
        for rm in std_sims:
            rs = str(rm.get("slug", ""))
            disp = format_sim_display_name(rm)
            is_def = is_default_simulation_meta(rm)
            is_db = is_default_bright_simulation_meta(rm)
            is_ds = is_default_slow_simulation_meta(rm)
            is_dbs = is_default_bright_slow_simulation_meta(rm)
            is_df = is_default_faint_simulation_meta(rm)
            is_deff = is_default_f_simulation_meta(rm)
            item_cls = (
                "drop-item drop-item-default"
                if is_def
                else (
                    "drop-item drop-item-default-f"
                    if (is_deff or is_db or is_dbs)
                    else (
                        "drop-item drop-item-stage1"
                        if (is_ds or is_df or is_stage1_simulation_meta(rm))
                        else "drop-item"
                    )
                )
            )
            badge_html = render_standard_sim_badge(rm, tiny=True)
            sim_items.append(
                f'<a class="{item_cls}" '
                f'href="{base}/{html.escape(rs, quote=True)}/index.html" '
                f'title="{html.escape(rs, quote=True)}">'
                f'<span><strong>{html.escape(disp, quote=False)}</strong>'
                f'<span class="drop-item-sub"><code>{html.escape(rs, quote=False)}</code></span></span>'
                f"{badge_html}</a>"
            )
    for dom in domains:
        if not isinstance(dom, dict):
            continue
        p_sims = [
            rm
            for rm in (dom.get("primary_sims") or [])
            if isinstance(rm, dict) and str(rm.get("slug", "")) not in std_slugs
        ]
        if not p_sims:
            continue
        sim_items.append(
            f'<div class="drop-group-title">{html.escape(str(dom["short_title"]), quote=False)}</div>'
        )
        for rm in list(p_sims)[:6]:
            if not isinstance(rm, dict):
                continue
            rs = str(rm.get("slug", ""))
            disp = format_sim_display_name(rm)
            sim_items.append(
                f'<a class="drop-item" href="{base}/{html.escape(rs, quote=True)}/index.html" '
                f'title="{html.escape(rs, quote=True)}">'
                f'<span>{html.escape(disp, quote=False)}'
                f'<span class="drop-item-sub"><code>{html.escape(rs, quote=False)}</code></span></span></a>'
            )
        if len(p_sims) > 6:
            did = str(dom["id"])
            sim_items.append(
                f'<a class="drop-item" href="{base}/topics/{html.escape(did, quote=True)}/index.html">'
                f'<span class="muted">View all {len(p_sims)} runs &rarr;</span></a>'
            )

    sb_btn = (
        '<button type="button" class="nav-icon-btn" id="sidebar-toggle" '
        'aria-expanded="true" aria-label="Toggle navigation sidebar" '
        'title="Toggle Sidebar">&#9776;</button>'
        if has_sidebar
        else ""
    )
    top_cls = " active" if active_nav in ("topics", "predictive_control", "cal_fft_gn", "turbulence", "stack") else ""
    sim_cls = " active" if active_nav == "simulations" else ""
    lab_cls = " active" if active_nav == "lab" else ""
    alg_cls = " active" if active_nav == "algorithms" else ""
    ref_cls = " active" if active_nav == "reference" else ""
    live_cls = " active" if active_nav == "live" else ""
    run_cls = " active" if active_nav == "run" else ""

    brand_svg = (
        '<span class="brand-mark" aria-hidden="true">'
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2">'
        '<circle cx="12" cy="12" r="8"></circle><circle cx="12" cy="12" r="3"></circle>'
        '<path d="M12 2v2M12 20v2M2 12h2M20 12h2"></path></svg></span>'
    )

    return (
        '<div class="nav-inner">\n'
        '  <div class="nav-left">\n'
        f"    {sb_btn}\n"
        f'    <a class="brand" href="{base}/index.html">{brand_svg}'
        "<span>SCExAO &middot; CACAO AO</span></a>\n"
        "  </div>\n"
        '  <nav class="nav-links" aria-label="Primary navigation">\n'
        '    <div class="nav-dropdown">\n'
        f'      <button type="button" class="nav-drop-btn{top_cls}" aria-expanded="false">'
        'Explore <span class="nav-caret">&#9662;</span></button>\n'
        f'      <div class="nav-drop-menu nav-mega-menu">'
        f'<div class="mega-col">{"".join(mega_dom_items)}</div>'
        f'<div class="mega-col">{mega_guide_items}</div>'
        "</div>\n"
        "    </div>\n"
        '    <div class="nav-dropdown">\n'
        f'      <button type="button" class="nav-drop-btn{sim_cls}" aria-expanded="false">'
        'Simulations <span class="nav-caret">&#9662;</span></button>\n'
        f'      <div class="nav-drop-menu">{"".join(sim_items)}</div>\n'
        "    </div>\n"
        f'    <a class="nav-link{lab_cls}" href="{base}/lab/index.html">Interactive Lab</a>\n'
        f'    <a class="nav-link{alg_cls}" href="{base}/algorithms/index.html">Algorithms</a>\n'
        f'    <a class="nav-link{ref_cls}" href="{base}/reference/index.html">Reference</a>\n'
        '    <div class="nav-split-pill">\n'
        f'      <a class="nav-live-pill state-connecting{live_cls}" id="nav-live-pill" '
        f'href="{base}/live/index.html" title="Open live simulation status monitor">\n'
        '        <span class="live-dot" aria-hidden="true"></span>'
        '<span class="nav-live-text" id="nav-live-text">Live</span></a>\n'
        '      <span class="nav-split-sep" aria-hidden="true"></span>\n'
        f'      <a class="nav-split-run{run_cls}" href="{base}/run/index.html" '
        'title="Configure and run an AO simulation on scexaoda">Run Sim</a>\n'
        "    </div>\n"
        '    <button type="button" class="nav-icon-btn" id="global-search-open" '
        'title="Search site (/ or Ctrl+K)">'
        '<svg class="nav-svg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="11" cy="11" r="8"></circle><path d="m21 21-4.3-4.3"></path></svg>'
        'Search <span class="kbd-hint">/</span></button>\n'
        '    <button type="button" class="nav-icon-btn dark-plots-btn" id="dark-plots-toggle" '
        'aria-pressed="false" title="Adapt light-background plots for dark mode">'
        '<svg class="nav-svg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="9"></circle><path d="M12 3v18"></path>'
        '<path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor"></path></svg>'
        '<span>Plots</span></button>\n'
        '    <button type="button" class="theme-btn" id="theme-toggle" '
        'aria-label="Toggle color theme" title="Toggle light / dark theme">'
        '<span id="theme-toggle-icon" aria-hidden="true"></span>'
        '<span id="theme-toggle-label">Theme</span></button>\n'
        "  </nav>\n"
        "</div>"
    )


def render_sidebar_tree_inner(
    rel_root: str,
    hierarchy: dict[str, object],
    *,
    active_domain: str = "",
    active_slug: str = "",
) -> str:
    """Render the collapsible full-site domain tree sidebar HTML."""
    base = rel_root.rstrip("/") or "."
    domains = hierarchy.get("domains") or []

    dom_blocks: list[str] = []
    for dom in domains:
        if not isinstance(dom, dict):
            continue
        did = str(dom["id"])
        dtitle = str(dom["short_title"])
        techs = dom.get("tech_reports") or []
        p_sims = dom.get("primary_sims") or []
        c_sims = dom.get("crossref_sims") or []
        is_active_dom = did == active_domain
        open_attr = " open" if is_active_dom else ""

        hub_act = ' class="active"' if (is_active_dom and not active_slug) else ""
        items: list[str] = [
            f'<li><a{hub_act} href="{base}/topics/{html.escape(did, quote=True)}/index.html">'
            f"Overview Hub</a></li>"
        ]
        if did == "wavefront-control":
            pc_act = ' class="active"' if active_slug == "__predictive_control__" else ""
            items.append(
                f'<li><a{pc_act} href="{base}/predictive-control/index.html">'
                "<strong>Predictive Control Guide</strong></a></li>"
            )
            cf_act = ' class="active"' if active_slug == "__cal_fft_gn__" else ""
            items.append(
                f'<li><a{cf_act} href="{base}/cal-fft-gn/index.html">'
                "<strong>Cal-FFT-GN PyWFS Guide</strong></a></li>"
            )
        if did == "atmosphere-optics":
            tb_act = ' class="active"' if active_slug == "__turbulence__" else ""
            items.append(
                f'<li><a{tb_act} href="{base}/turbulence/index.html">'
                "<strong>Default Turbulence Model</strong></a></li>"
            )
        for tm in techs:
            if not isinstance(tm, dict):
                continue
            ts = str(tm.get("slug", ""))
            tl = str(tm.get("nav_label") or tm.get("title") or ts)
            cls = ' class="active"' if ts == active_slug else ""
            items.append(
                f'<li><a{cls} href="{base}/{html.escape(ts, quote=True)}/index.html">'
                f"{html.escape(tl, quote=False)}</a></li>"
            )
        seen_s: set[str] = set()
        for rm in list(p_sims) + list(c_sims):
            if not isinstance(rm, dict):
                continue
            rs = str(rm.get("slug", ""))
            if not rs or rs in seen_s:
                continue
            seen_s.add(rs)
            cls = ' class="active"' if rs == active_slug else ""
            disp = format_sim_display_name(rm, compact=True)
            std_b = render_standard_sim_badge(rm, tiny=True)
            def_tag = f" {std_b}" if std_b else ""
            items.append(
                f'<li><a{cls} href="{base}/{html.escape(rs, quote=True)}/index.html" '
                f'title="{html.escape(rs, quote=True)}">'
                f'{html.escape(disp, quote=False)}{def_tag}'
                f'<span class="sidebar-sim-slug">{html.escape(rs, quote=False)}</span></a></li>'
            )

        dom_blocks.append(
            f'<details class="sidebar-dom"{open_attr}>'
            f'<summary><span>{html.escape(dtitle, quote=False)}</span>'
            '<span class="sidebar-dom-caret">&#9656;</span></summary>'
            f'<div class="sidebar-dom-body"><ul class="sidebar-list">{"".join(items)}</ul></div>'
            "</details>"
        )

    return (
        '<div class="sidebar-section">'
        '<div class="sidebar-heading">AO Research Domains</div>'
        f'{"".join(dom_blocks)}'
        "</div>"
    )


def render_sidebar_html(
    rel_root: str,
    hierarchy: dict[str, object],
    *,
    active_domain: str = "",
    active_slug: str = "",
    active_sim_tab: str = "",
    has_compute_report: bool = False,
    has_pyrwfs_report: bool = False,
    has_eof_report: bool = False,
    has_modalwhite_report: bool = False,
    has_modalbudget_report: bool = False,
    toc_items: list[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
    page_kind: str = "",
) -> str:
    """Render the complete <aside id='site-sidebar'> panel."""
    tree_html = render_sidebar_tree_inner(
        rel_root,
        hierarchy,
        active_domain=active_domain,
        active_slug=active_slug,
    )
    views_sec = ""
    if page_kind == "simulation":
        tabs_list: list[tuple[str, str, str]] = [
            ("overview", "index.html", "Overview"),
            ("config", "config.html", "Configuration"),
            ("optical", "optical.html", "Optical Performance"),
        ]
        if has_eof_report or active_sim_tab == "eof":
            tabs_list.append(("eof", "eof.html", "EOF Predictor"))
        if has_pyrwfs_report or active_sim_tab == "pyrwfs":
            tabs_list.append(("pyrwfs", "pyrwfs.html", "Pyramid WFS"))
        if has_modalwhite_report or active_sim_tab == "modalwhite":
            tabs_list.append(("modalwhite", "modalwhite.html", "Modal Whiteness"))
        if has_modalbudget_report or active_sim_tab == "modalbudget":
            tabs_list.append(("modalbudget", "modalbudget.html", "Modal Budget"))
        tabs_list.extend(
            [
                (
                    "runtime",
                    "runtime.html",
                    "Runtime Performance" if has_compute_report else "Runtime Performance (N/A)",
                ),
                ("how_to_run", "how_to_run.html", "How to Run It"),
            ]
        )
        tabs = tuple(tabs_list)
        v_lis = "".join(
            f'<li><a{" class=\"active\"" if k == active_sim_tab else ""} href="{href}">'
            f"{html.escape(lbl, quote=False)}</a></li>"
            for k, href, lbl in tabs
        )
        views_sec = (
            '<div class="sidebar-section">'
            '<div class="sidebar-heading">Simulation Views</div>'
            f'<ul class="sidebar-list">{v_lis}</ul>'
            "</div>"
        )

    toc_sec = ""
    if len(toc_items) >= 2:
        t_lis = "".join(
            f'<li><a class="toc-link" href="#{html.escape(hid, quote=True)}">'
            f"{html.escape(lbl, quote=False)}</a></li>"
            for hid, lbl in toc_items
        )
        toc_sec = (
            '<div class="sidebar-section sidebar-toc">'
            '<div class="sidebar-heading">On This Page</div>'
            f'<ul class="sidebar-list">{t_lis}</ul>'
            "</div>"
        )

    return (
        '<aside class="site-sidebar" id="site-sidebar" aria-label="Section &amp; topic navigation">\n'
        "<!-- SIDEBAR_TREE_START -->\n"
        f"{tree_html}\n"
        "<!-- SIDEBAR_TREE_END -->\n"
        f"{views_sec}\n"
        f"{toc_sec}\n"
        "</aside>\n"
        '<div class="sidebar-backdrop" id="sidebar-backdrop"></div>'
    )


def render_page_shell(
    *,
    title: str,
    rel_root: str,
    hierarchy: dict[str, object],
    body_html: str,
    active_nav: str = "",
    active_domain: str = "",
    active_slug: str = "",
    active_sim_tab: str = "",
    has_compute_report: bool = False,
    has_pyrwfs_report: bool = False,
    has_eof_report: bool = False,
    has_modalwhite_report: bool = False,
    has_modalbudget_report: bool = False,
    page_kind: str = "",
    breadcrumbs: list[tuple[str, str | None]] = (),
    show_sidebar: bool = True,
    sidebar_override_html: str = "",
    subnav_html: str = "",
    toc_items: list[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
    external_scripts: tuple[str, ...] = (),
    page_scripts: tuple[str, ...] = (),
    has_mermaid: bool = False,
    footer_left: str = "",
    footer_right: str = "",
) -> str:
    """Wrap page content in the unified site shell with external CSS & JS."""
    base = rel_root.rstrip("/") or "."
    title_esc = html.escape(title, quote=False)
    header_inner = render_nav_inner(
        base, hierarchy, active_nav=active_nav, has_sidebar=show_sidebar
    )
    if show_sidebar and sidebar_override_html:
        sidebar_html = sidebar_override_html
    elif show_sidebar:
        sidebar_html = render_sidebar_html(
            base,
            hierarchy,
            active_domain=active_domain,
            active_slug=active_slug,
            active_sim_tab=active_sim_tab,
            has_compute_report=has_compute_report,
            has_pyrwfs_report=has_pyrwfs_report,
            has_eof_report=has_eof_report,
            has_modalwhite_report=has_modalwhite_report,
            has_modalbudget_report=has_modalbudget_report,
            toc_items=toc_items,
            page_kind=page_kind,
        )
    else:
        sidebar_html = ""

    bc_html = ""
    if breadcrumbs:
        bc_parts: list[str] = []
        for lbl, href in breadcrumbs:
            lbl_esc = html.escape(lbl, quote=False)
            if href:
                bc_parts.append(f'<a href="{html.escape(href, quote=True)}">{lbl_esc}</a>')
            else:
                bc_parts.append(f"<span>{lbl_esc}</span>")
        bc_html = f'<nav class="breadcrumb" aria-label="Breadcrumb">{" / ".join(bc_parts)}</nav>'

    shell_cls = "page-shell has-sidebar" if show_sidebar else "page-shell"
    f_left = footer_left or (
        'Open-source AO stack: <a href="https://github.com/cacao-org/cacao-work" '
        'target="_blank" rel="noopener"><code>cacao-org/cacao-work</code></a>'
    )
    f_right = footer_right or "Static AO Knowledge Repository"

    ext_js_html = "\n".join(
        f'<script src="{html.escape(url, quote=True)}"></script>'
        for url in external_scripts
    )
    if ext_js_html:
        ext_js_html += "\n"

    return f"""<!DOCTYPE html>
<html lang="en" data-rel-root="{html.escape(base, quote=True)}" data-live-endpoint="{html.escape(LIVE_STATUS_RTDB_URL, quote=True)}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<script>(function(){{try{{var r=document.documentElement,t=localStorage.getItem("cacao_theme"),p=localStorage.getItem("cacao_dark_plots");if(t==="dark"||t==="light")r.setAttribute("data-theme",t);else r.setAttribute("data-theme","dark");if(p==="adapt"||(p!=="raw"&&r.getAttribute("data-theme")==="dark"))r.setAttribute("data-dark-plots","adapt");}}catch(e){{}}}})();</script>
{render_css_tags(base)}
</head>
<body data-page-kind="{html.escape(page_kind, quote=True)}" data-active-nav="{html.escape(active_nav, quote=True)}" data-domain="{html.escape(active_domain, quote=True)}" data-slug="{html.escape(active_slug, quote=True)}">
<div class="reading-progress" id="reading-progress" aria-hidden="true"></div>
<header class="site-header">
<!-- SITE_HEADER_START -->
{header_inner}
<!-- SITE_HEADER_END -->
{subnav_html}
</header>
<div class="{shell_cls}">
{sidebar_html}
<main class="container">
{bc_html}
{body_html}
</main>
</div>
<div class="search-modal-backdrop" id="global-search-backdrop" role="dialog" aria-modal="true" aria-label="Search site">
  <div class="search-modal">
    <div class="search-modal-bar">
      <svg class="nav-svg-icon search-bar-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="8"></circle><path d="m21 21-4.3-4.3"></path></svg>
      <input type="search" id="global-search-input" autocomplete="off" spellcheck="false" placeholder="Search AO topics, reports, simulations, options, algorithms, or type a command...">
      <button type="button" class="btn-sm" id="global-search-close">Esc</button>
    </div>
    <div class="search-filter-bar" id="global-search-filters" role="tablist" aria-label="Filter search category"></div>
    <div class="search-results" id="global-search-results" role="listbox" aria-label="Search results"></div>
    <div class="search-modal-footer">
      <span class="search-footer-keys">
        <span><kbd>&uarr;</kbd><kbd>&darr;</kbd> Navigate</span>
        <span><kbd>&crarr;</kbd> Open</span>
        <span><kbd>Tab</kbd> Filter</span>
        <span><kbd>Esc</kbd> Close</span>
      </span>
      <span id="global-search-status">Press / or Ctrl+K anywhere</span>
    </div>
  </div>
</div>
<footer class="site-footer">
  <span>{f_left}</span>
  <span>{f_right}</span>
</footer>
{ext_js_html}{render_js_tags(base, page_scripts)}{mermaid_tag(has_mermaid)}
</body>
</html>
"""
