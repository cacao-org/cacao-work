#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""All Simulations Catalog page renderer (/simulations/index.html)."""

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
from ..extractors.params import resolve_run_parameters
from ..markdown.sim_split import extract_toc_items
from .fragments import (
    kpi_card,
    render_default_bright_sim_badge,
    render_default_bright_slow_sim_badge,
    render_default_f_sim_badge,
    render_default_faint_sim_badge,
    render_default_sim_badge,
    render_default_slow_sim_badge,
    render_stage1_sim_badge,
)
from .shell import render_page_shell
from .sim_table import render_simulations_section


def _describe_default_stack(meta: dict[str, object]) -> tuple[str, str]:
    """Return (kpi_subtitle, lead_summary) matching DEFAULT's actual reconstructor stack."""
    params = resolve_run_parameters(meta)
    slug_low = str(meta.get("slug", "")).lower()
    wfs_r = str(params.get("wfs_recon") or "")
    is_mvm = ("linear mvm" in wfs_r.lower()) and ("fourier" not in slug_low)
    if is_mvm:
        return "Pinned #1 (2-stage Linear MVM)", "2-stage linear MVM"
    return (
        "Pinned #1 (Cal-FFT-GN R_null + dm-fourier + ModalOpt + CMODES)",
        "Cal-FFT-GN R_null + dm-fourier + ModalOpt + CMODES",
    )


def build_simulations_catalog_html(hierarchy: dict[str, object]) -> str:
    """Render the full filterable/comparable Simulation Suites catalog page."""
    run_metas = list(hierarchy.get("run_metas") or [])
    domains = hierarchy.get("domains") or []

    def _find(pred: object) -> dict[str, object] | None:
        return next(
            (m for m in run_metas if isinstance(m, dict) and pred(m)),  # type: ignore[operator]
            None,
        )

    default_sim = _find(is_default_simulation_meta)
    default_bright_sim = _find(is_default_bright_simulation_meta)
    default_slow_sim = _find(is_default_slow_simulation_meta)
    default_bright_slow_sim = _find(is_default_bright_slow_simulation_meta)
    default_faint_sim = _find(is_default_faint_simulation_meta)
    default_f_sim = _find(is_default_f_simulation_meta)
    stage1_sim = _find(is_stage1_simulation_meta)

    default_slug = str(default_sim.get("slug", "")) if default_sim else ""
    db_slug = str(default_bright_sim.get("slug", "")) if default_bright_sim else ""
    ds_slug = str(default_slow_sim.get("slug", "")) if default_slow_sim else ""
    dbs_slug = str(default_bright_slow_sim.get("slug", "")) if default_bright_slow_sim else ""
    df_slug = str(default_faint_sim.get("slug", "")) if default_faint_sim else ""
    default_f_slug = str(default_f_sim.get("slug", "")) if default_f_sim else ""
    stage1_slug = str(stage1_sim.get("slug", "")) if stage1_sim else ""

    def_kpi_sub, def_lead_desc = (
        _describe_default_stack(default_sim) if default_sim else ("", "")
    )

    action_btns: list[str] = []
    if default_slug:
        action_btns.append(
            f'<a class="btn" href="../{html.escape(default_slug, quote=True)}/index.html">'
            f'&#9733; Open DEFAULT (<code>{html.escape(default_slug, quote=False)}</code>) '
            "&rarr;</a>"
        )
    if db_slug:
        action_btns.append(
            f'<a class="btn btn-default-f" href="../{html.escape(db_slug, quote=True)}/index.html">'
            f'&#9733; DEFAULT-BRIGHT (<code>{html.escape(db_slug, quote=False)}</code>) '
            "&rarr;</a>"
        )
    if ds_slug:
        action_btns.append(
            f'<a class="btn btn-stage1" href="../{html.escape(ds_slug, quote=True)}/index.html">'
            f'&#9733; DEFAULT-SLOW (<code>{html.escape(ds_slug, quote=False)}</code>) '
            "&rarr;</a>"
        )
    if dbs_slug:
        action_btns.append(
            f'<a class="btn btn-default-f" href="../{html.escape(dbs_slug, quote=True)}/index.html">'
            f'&#9733; DEFAULT-BRIGHT-SLOW (<code>{html.escape(dbs_slug, quote=False)}</code>) '
            "&rarr;</a>"
        )
    if df_slug:
        action_btns.append(
            f'<a class="btn btn-stage1" href="../{html.escape(df_slug, quote=True)}/index.html">'
            f'&#9733; DEFAULT-FAINT (<code>{html.escape(df_slug, quote=False)}</code>) '
            "&rarr;</a>"
        )
    if default_f_slug:
        action_btns.append(
            f'<a class="btn btn-default-f" href="../{html.escape(default_f_slug, quote=True)}/index.html">'
            f'&#9733; Open DEFAULT-F Fourier (<code>{html.escape(default_f_slug, quote=False)}</code>) '
            "&rarr;</a>"
        )
    if stage1_slug:
        action_btns.append(
            f'<a class="btn btn-stage1" href="../{html.escape(stage1_slug, quote=True)}/index.html">'
            f'&#9733; Open STAGE 1 Standard (<code>{html.escape(stage1_slug, quote=False)}</code>) '
            "&rarr;</a>"
        )

    kpi_parts: list[str] = [
        kpi_card("Total Simulations", str(len(run_metas)), "Staged in repository"),
        kpi_card("Research Domains", str(len(domains)), "Filterable below"),
    ]
    rank = 1
    if default_slug:
        kpi_parts.append(
            kpi_card(
                "DEFAULT Standard",
                f"<code>{html.escape(default_slug, quote=False)}</code>",
                def_kpi_sub,
            )
        )
        rank += 1
    else:
        kpi_parts.append(
            kpi_card(
                "Views per Run",
                "Up to 7 Views",
                "Overview, Config, Optical, EOF, PyWFS, Runtime, How-to-Run",
            )
        )
    for k_title, k_slug, k_desc in (
        ("DEFAULT-BRIGHT", db_slug, "m=6 bright star, 1x wind"),
        ("DEFAULT-SLOW", ds_slug, "m=8 star, 0.05x slow wind"),
        ("DEFAULT-BRIGHT-SLOW", dbs_slug, "m=6 bright star, 0.05x wind"),
        ("DEFAULT-FAINT", df_slug, "m=10.5 faint star, 250 Hz both stages"),
        ("DEFAULT-F Standard", default_f_slug, "2-stage Fourier Cal-FFT-GN"),
        ("STAGE 1 Standard", stage1_slug, "Stage 1 AO3k only"),
    ):
        if k_slug:
            kpi_parts.append(
                kpi_card(
                    k_title,
                    f"<code>{html.escape(k_slug, quote=False)}</code>",
                    f"Pinned #{rank} ({k_desc})",
                )
            )
            rank += 1

    std_parts: list[str] = []
    if default_slug:
        std_parts.append(
            f"{render_default_sim_badge(compact=True)} "
            f'(<code>{html.escape(default_slug, quote=False)}</code>, {def_lead_desc})'
        )
    if db_slug:
        std_parts.append(
            f"{render_default_bright_sim_badge(compact=True)} "
            f'(<code>{html.escape(db_slug, quote=False)}</code>, m=6, 1x wind)'
        )
    if ds_slug:
        std_parts.append(
            f"{render_default_slow_sim_badge(compact=True)} "
            f'(<code>{html.escape(ds_slug, quote=False)}</code>, m=8, 0.05x wind)'
        )
    if dbs_slug:
        std_parts.append(
            f"{render_default_bright_slow_sim_badge(compact=True)} "
            f'(<code>{html.escape(dbs_slug, quote=False)}</code>, m=6, 0.05x wind)'
        )
    if df_slug:
        std_parts.append(
            f"{render_default_faint_sim_badge(compact=True)} "
            f'(<code>{html.escape(df_slug, quote=False)}</code>, m=10.5, 250 Hz)'
        )
    if default_f_slug:
        std_parts.append(
            f"{render_default_f_sim_badge(compact=True)} "
            f'(<code>{html.escape(default_f_slug, quote=False)}</code>, 2-stage Fourier)'
        )
    if stage1_slug:
        std_parts.append(
            f"{render_stage1_sim_badge(compact=True)} "
            f'(<code>{html.escape(stage1_slug, quote=False)}</code>, Stage 1 only)'
        )
    if len(std_parts) >= 2:
        joined_std = ", ".join(std_parts[:-1]) + " and " + std_parts[-1]
        default_lead = (
            f" The maintained {joined_std} reference simulations are always pinned at the top "
            "as the standards we measure against, followed by all other runs ordered newest-first "
            "by simulation date."
        )
    elif len(std_parts) == 1:
        default_lead = (
            f" The {std_parts[0]} reference simulation is always pinned at the top as the "
            "standard we measure against, followed by all other runs ordered newest-first "
            "by simulation date."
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
        f'<div class="kpi-grid">{"".join(kpi_parts)}</div>\n'
        '<div class="hero-actions">'
        f'{"".join(action_btns)}'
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
