#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""All Simulations Catalog page renderer (/simulations/index.html)."""

from __future__ import annotations

import html

from ..extractors.common import is_default_simulation_meta, is_stage1_simulation_meta
from ..markdown.sim_split import extract_toc_items
from .fragments import kpi_card, render_default_sim_badge, render_stage1_sim_badge
from .shell import render_page_shell
from .sim_table import render_simulations_section


def build_simulations_catalog_html(hierarchy: dict[str, object]) -> str:
    """Render the full filterable/comparable Simulation Suites catalog page."""
    run_metas = list(hierarchy.get("run_metas") or [])
    domains = hierarchy.get("domains") or []
    default_sim = next(
        (m for m in run_metas if isinstance(m, dict) and is_default_simulation_meta(m)),
        None,
    )
    default_slug = str(default_sim.get("slug", "")) if isinstance(default_sim, dict) else ""
    stage1_sim = next(
        (m for m in run_metas if isinstance(m, dict) and is_stage1_simulation_meta(m)),
        None,
    )
    stage1_slug = str(stage1_sim.get("slug", "")) if isinstance(stage1_sim, dict) else ""

    default_btn = (
        f'<a class="btn" href="../{html.escape(default_slug, quote=True)}/index.html">'
        f'&#9733; Open DEFAULT Standard (<code>{html.escape(default_slug, quote=False)}</code>) '
        "&rarr;</a>"
        if default_slug
        else ""
    )
    stage1_btn = (
        f'<a class="btn btn-stage1" href="../{html.escape(stage1_slug, quote=True)}/index.html">'
        f'&#9733; Open STAGE 1 Standard (<code>{html.escape(stage1_slug, quote=False)}</code>) '
        "&rarr;</a>"
        if stage1_slug
        else ""
    )
    default_kpi = (
        kpi_card(
            "DEFAULT Standard",
            f"<code>{html.escape(default_slug, quote=False)}</code>",
            "Pinned #1 (2-stage baseline)",
        )
        if default_slug
        else kpi_card("Views per Run", "5 Pages", "Overview, Config, Optical, Runtime, How-to-Run")
    )
    stage1_kpi = (
        kpi_card(
            "STAGE 1 Standard",
            f"<code>{html.escape(stage1_slug, quote=False)}</code>",
            "Pinned #2 (Stage 1 AO3k only)",
        )
        if stage1_slug
        else ""
    )
    if default_slug and stage1_slug:
        default_lead = (
            f" The maintained {render_default_sim_badge(compact=True)} "
            f'(<code>{html.escape(default_slug, quote=False)}</code>, 2-stage) and '
            f"{render_stage1_sim_badge(compact=True)} "
            f'(<code>{html.escape(stage1_slug, quote=False)}</code>, Stage 1 only) '
            "reference simulations are always pinned at the top as the standards we measure "
            "against, followed by all other runs ordered newest-first by simulation date."
        )
    elif default_slug:
        default_lead = (
            f" The {render_default_sim_badge(compact=True)} reference simulation "
            f'(<code>{html.escape(default_slug, quote=False)}</code>) is always pinned at the top '
            "as the standard we measure against, followed by all other runs ordered newest-first "
            "by simulation date."
        )
    elif stage1_slug:
        default_lead = (
            f" The {render_stage1_sim_badge(compact=True)} reference simulation "
            f'(<code>{html.escape(stage1_slug, quote=False)}</code>, Stage 1 only) is always '
            "pinned at the top, followed by all other runs ordered newest-first by simulation date."
        )
    else:
        default_lead = (
            " Ordered newest-first by simulation date (click any column header to re-sort)."
        )

    hero = (
        '<section class="hero-banner">\n'
        "<h1>All Closed-Loop AO Simulation Suites</h1>\n"
        "<p>Complete side-by-side matrix of all staged simulation runs across all AO "
        f"research domains.{default_lead} Filter by research domain, control law, Stage-3 "
        "LLOWFS state, or 2-WFS/1-DM system ID, and select runs to compare Strehl, WFE, "
        "and contrast. Every simulation references the "
        '<a href="../turbulence/index.html"><strong>Default Turbulence &amp; Perturbation Model</strong></a> '
        "and explicitly notes any atmosphere, wind, vibration, or petaling overrides.</p>\n"
        '<div class="kpi-grid">'
        + kpi_card("Total Simulations", str(len(run_metas)), "Staged in repository")
        + kpi_card("Research Domains", str(len(domains)), "Filterable below")
        + default_kpi
        + stage1_kpi
        + "</div>\n"
        '<div class="hero-actions">'
        f"{default_btn}"
        f"{stage1_btn}"
        '<a class="btn btn-secondary" href="../algorithms/index.html#dependency-graph">'
        "Interactive AO Loop Algorithmic Options Map &rarr;</a>"
        '<a class="btn btn-secondary" href="../turbulence/index.html">'
        "Default Turbulence &amp; Perturbation Model &rarr;</a>"
        "</div>\n"
        "</section>"
    )

    sim_sec = render_simulations_section(
        run_metas,
        rel_root="..",
        hierarchy=hierarchy,
        show_domain_filter=True,
        section_heading="Simulation Comparison Matrix",
        section_id="simulation-reports",
    )
    body_html = "\n\n".join([hero, sim_sec])
    toc_items = extract_toc_items(body_html)

    return render_page_shell(
        title="All Simulation Suites · cacao-work AO Repository",
        rel_root="..",
        hierarchy=hierarchy,
        body_html=body_html,
        active_nav="simulations",
        page_kind="simulations_catalog",
        breadcrumbs=[
            ("Home", "../index.html"),
            ("Simulations", None),
        ],
        show_sidebar=True,
        toc_items=toc_items,
        page_scripts=("sim_catalog.js",),
        footer_right=f"{len(run_metas)} Simulation Suites",
    )
