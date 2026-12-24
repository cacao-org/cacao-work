#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared HTML fragment helpers, category badges, KPI cards, and asset tables."""

from __future__ import annotations

import html
import json
from pathlib import Path

from ..constants import (
    COMPUTE_CATEGORIES,
    COMPUTE_CATEGORY_ORDER,
    DATA_EXTS,
    DEFAULT_REPOS,
    IMAGE_EXTS,
    VIDEO_EXTS,
    friendly_figure_caption,
)
from ..extractors.common import human_bytes
from ..markdown.context import RenderContext
from ..markdown.parser import render_figure_block


def safe_json_embed(obj: object) -> str:
    """Serialize JSON safely for inline <script type='application/json'> blocks."""
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")


def mermaid_tag(has_mermaid: bool) -> str:
    """Return theme-aware Mermaid ESM loader script when a page contains Mermaid diagrams."""
    if not has_mermaid:
        return ""
    return (
        '\n<script type="module">\n'
        "import mermaid from "
        '"https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";\n'
        "const nodes = Array.from(document.querySelectorAll('pre.mermaid'));\n"
        "nodes.forEach((el) => { el.dataset.mermaidSrc = el.textContent || ''; });\n"
        "const isDarkNow = () => {\n"
        "  const attr = document.documentElement.getAttribute('data-theme');\n"
        "  if (attr === 'dark') return true;\n"
        "  if (attr === 'light') return false;\n"
        "  return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);\n"
        "};\n"
        "async function renderMermaid() {\n"
        "  if (!nodes.length) return;\n"
        "  const dark = isDarkNow();\n"
        "  mermaid.initialize({\n"
        "    startOnLoad: false,\n"
        "    theme: dark ? 'dark' : 'default',\n"
        "    fontFamily: 'Inter, -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif',\n"
        "  });\n"
        "  nodes.forEach((el) => {\n"
        "    el.removeAttribute('data-processed');\n"
        "    el.textContent = el.dataset.mermaidSrc || '';\n"
        "  });\n"
        "  try { await mermaid.run({ nodes }); } catch (e) {}\n"
        "}\n"
        "renderMermaid();\n"
        "window.addEventListener('cacao:themechange', () => { renderMermaid(); });\n"
        "</script>"
    )


def render_cat_badge(cat_key: str, *, short: bool = False) -> str:
    """Render a consistently color-coded pill badge for one of the 4 compute categories."""
    info = COMPUTE_CATEGORIES.get(cat_key) or COMPUTE_CATEGORIES["loop_operation"]
    key = info["key"]
    lbl = info["short"] if short else info["label"]
    return (
        f'<span class="cat-badge cat-{key}">'
        f'<span class="cat-dot"></span>{html.escape(lbl, quote=False)}</span>'
    )


def render_default_sim_badge(
    *,
    compact: bool = False,
    tiny: bool = False,
    title: str = "DEFAULT standard reference simulation used as the benchmark baseline",
) -> str:
    """Render a high-visibility DEFAULT badge for the designated standard simulation."""
    cls = "default-sim-badge"
    if tiny:
        cls += " default-sim-badge-xs"
    elif compact:
        cls += " default-sim-badge-sm"
    lbl = "DEFAULT" if tiny else "&#9733; DEFAULT"
    return f'<span class="{cls}" title="{html.escape(title, quote=True)}">{lbl}</span>'


def render_default_f_sim_badge(
    *,
    compact: bool = False,
    tiny: bool = False,
    title: str = "DEFAULT-F standard reference simulation using nonlinear 2D-FFT Fourier PyWFS reconstruction (Cal-FFT-GN)",
) -> str:
    """Render a high-visibility DEFAULT-F badge for the Fourier reconstructor standard."""
    cls = "default-f-sim-badge"
    if tiny:
        cls += " default-f-sim-badge-xs"
    elif compact:
        cls += " default-f-sim-badge-sm"
    lbl = "DEFAULT-F" if tiny else "&#9733; DEFAULT-F"
    return f'<span class="{cls}" title="{html.escape(title, quote=True)}">{lbl}</span>'


def render_stage1_sim_badge(
    *,
    compact: bool = False,
    tiny: bool = False,
    title: str = "STAGE1 standard reference simulation (Stage 1 AO3k only, Stage 2/3 open)",
) -> str:
    """Render a high-visibility STAGE1 badge for the maintained Stage-1-only standard run."""
    cls = "stage1-sim-badge"
    if tiny:
        cls += " stage1-sim-badge-xs"
    elif compact:
        cls += " stage1-sim-badge-sm"
    lbl = "STAGE 1" if tiny else "&#9733; STAGE 1"
    return f'<span class="{cls}" title="{html.escape(title, quote=True)}">{lbl}</span>'


def render_domain_badge(
    domain_id: str,
    domain_map: dict[str, dict[str, object]],
    *,
    rel_root: str = ".",
    linked: bool = True,
) -> str:
    """Render a domain pill badge optionally linked to its /topics/<domain>/ hub."""
    dom = domain_map.get(domain_id) or {}
    did = str(dom.get("id") or domain_id or "bench-runtime")
    lbl = str(dom.get("short_title") or dom.get("title") or did)
    cls = f"domain-badge domain-{html.escape(did, quote=True)}"
    if linked:
        base = rel_root.rstrip("/") or "."
        href = html.escape(f"{base}/topics/{did}/index.html", quote=True)
        return f'<a class="{cls}" href="{href}">{html.escape(lbl, quote=False)}</a>'
    return f'<span class="{cls}">{html.escape(lbl, quote=False)}</span>'


def render_section_badges(cats: list[str] | tuple[str, ...]) -> str:
    """Render inline category badges beside a section heading."""
    pills = "".join(render_cat_badge(c) for c in cats)
    return f'<small class="section-cat-badges">{pills}</small>'


def render_cat_group_row(cat_key: str, colspan: int, count: int) -> str:
    """Render a color-coded category header row inside a grouped <tbody.cat-tbody>."""
    cinfo = COMPUTE_CATEGORIES[cat_key]
    desc = html.escape(cinfo["description"], quote=False)
    return (
        f'<tr class="cat-group-row cat-{cat_key}" data-category="{cat_key}">'
        f'<td colspan="{colspan}"><div class="cat-group-hdr">'
        f'<div class="cat-group-title">{render_cat_badge(cat_key)}'
        f'<span class="muted">{desc}</span></div>'
        f'<span class="cat-group-count">{count} / {count}</span>'
        "</div></td></tr>"
    )


def render_category_legend_html(compact: bool = False) -> str:
    """Render a shared color-coded legend for the 4 canonical compute categories."""
    items: list[str] = []
    for key in COMPUTE_CATEGORY_ORDER:
        info = COMPUTE_CATEGORIES[key]
        desc = (
            f'<span class="muted">{html.escape(info["description"], quote=False)}</span>'
            if not compact
            else ""
        )
        items.append(
            f'<span class="cat-legend-item">{render_cat_badge(key)}{desc}</span>'
        )
    return f'<div class="cat-legend">{"".join(items)}</div>'


def render_category_filter_pills(
    prefix: str,
    counts: dict[str, int],
    item_noun: str,
) -> str:
    """Render non-exclusive multi-select category pills and All/Clear buttons."""
    btns: list[str] = []
    total = sum(counts.get(k, 0) for k in COMPUTE_CATEGORY_ORDER)
    for key in COMPUTE_CATEGORY_ORDER:
        info = COMPUTE_CATEGORIES[key]
        cnt = counts.get(key, 0)
        btns.append(
            f'<button type="button" class="chip-btn cat-pill cat-{key} active" '
            f'data-{prefix}-cat="{key}" aria-pressed="true" '
            f'title="{html.escape(info["description"], quote=True)}">'
            f'<span class="cat-dot"></span>'
            f'{html.escape(info["label"], quote=False)} ({cnt})</button>'
        )
    btns.append(
        f'<button type="button" class="btn-sm" data-{prefix}-action="all">All</button>'
    )
    btns.append(
        f'<button type="button" class="btn-sm" data-{prefix}-action="none">Clear</button>'
    )
    btns.append(
        f'<span id="{prefix}-visible-count" class="muted">'
        f"Showing {total} / {total} {html.escape(item_noun, quote=False)}</span>"
    )
    return f'<div class="toolbar-group">{"".join(btns)}</div>'


def mermaid_cat_classdefs() -> str:
    """Return Mermaid classDef lines matching the 4 canonical compute-category colors."""
    return "\n".join(
        f'    classDef {COMPUTE_CATEGORIES[k]["mermaid_class"]} '
        f'{COMPUTE_CATEGORIES[k]["mermaid_def"]}'
        for k in COMPUTE_CATEGORY_ORDER
    )


def kpi_card(label: str, value: str, sub: str = "") -> str:
    """Render a compact KPI metric card."""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label, quote=False)}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{sub_html}</div>"
    )


def build_extra_figures_section(
    staged_files: list[Path],
    ctx: RenderContext,
    *,
    exclude_names: set[str] | None = None,
) -> str:
    """Build HTML section for staged optical figures/videos not yet embedded."""
    staged_names = {p.name for p in staged_files}
    excluded = set(exclude_names or set())
    poster_companions = {
        f"{p.stem}_poster.png"
        for p in staged_files
        if p.suffix.lower() in VIDEO_EXTS and f"{p.stem}_poster.png" in staged_names
    }
    extra_imgs = [
        p
        for p in staged_files
        if p.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS)
        and p.name not in ctx.referenced_images
        and p.name not in poster_companions
        and p.name not in excluded
    ]
    if not extra_imgs:
        return ""
    blocks = [
        '<h2 id="additional-diagnostic-figures">Additional Diagnostic Figures</h2>',
        '<div class="figure-grid">',
    ]
    for img_path in extra_imgs:
        cap = friendly_figure_caption(img_path.name)
        blocks.append(render_figure_block(cap, img_path.name, ctx))
    blocks.append("</div>")
    return "\n\n".join(blocks)


def build_telemetry_files_section(staged_files: list[Path]) -> str:
    """Build HTML table listing downloadable telemetry/data artifacts."""
    skip_names = {
        "report_meta.json",
        "study_meta.json",
        "wfs_psf_short_evolution_meta.json",
        "wfs_psf_full_evolution_meta.json",
    }
    data_files = [
        p
        for p in staged_files
        if p.suffix.lower() in DATA_EXTS and p.name not in skip_names
    ]
    if not data_files:
        return ""
    rows = [
        '<h2 id="telemetry-data-files">Telemetry &amp; Data Files</h2>',
        '<div class="table-wrap" data-sortable="1">',
        "<table>",
        "<thead><tr><th>File</th><th>Format</th>"
        '<th style="text-align: right;">Size</th></tr></thead>',
        "<tbody>",
    ]
    for fpath in data_files:
        name_esc = html.escape(fpath.name, quote=False)
        href_esc = html.escape(fpath.name, quote=True)
        fmt = fpath.suffix.lstrip(".").upper() or "FILE"
        sz = human_bytes(fpath.stat().st_size)
        rows.append(
            f'<tr><td><a href="{href_esc}"><code>{name_esc}</code></a></td>'
            f'<td>{fmt}</td><td style="text-align: right;">{sz}</td></tr>'
        )
    rows.extend(["</tbody>", "</table>", "</div>"])
    return "\n\n".join(rows)


def merge_repo_list(
    latest_repro: dict[str, object] | None,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    """Merge pinned repository SHAs from latest reproducibility metadata with defaults."""
    repo_by_name: dict[str, dict[str, str]] = {r["name"]: dict(r) for r in DEFAULT_REPOS}
    repo_list: list[dict[str, str]] = [dict(r) for r in DEFAULT_REPOS]
    if latest_repro and isinstance(latest_repro.get("repositories"), list):
        merged_list: list[dict[str, str]] = []
        for item in latest_repro["repositories"]:
            if not isinstance(item, dict) or "name" not in item:
                continue
            rname = str(item["name"])
            base = dict(repo_by_name.get(rname, {}))
            for k in ("name", "url", "branch", "commit", "short_commit", "role"):
                if item.get(k):
                    base[k] = str(item[k])
            repo_by_name[rname] = base
            merged_list.append(base)
        if merged_list:
            repo_list = merged_list
    return repo_list, repo_by_name


def render_windlayers_animator_panel(
    data_script_src: str,
    *,
    heading_html: str = "",
    intro_html: str = "",
    has_vmaps: bool = False,
    vmap_mode: str = "",
    is_bulk_only: bool = False,
) -> str:
    """Render the interactive Wind Layers Recovery vs. Truth time animator widget."""
    src_esc = html.escape(data_script_src, quote=True)
    if vmap_mode == "per_update":
        vmap_hint = "Live per-update vmapk/vmapi/vmapx filmstrip loaded."
    elif has_vmaps:
        vmap_hint = "Per-regime snapshot vmap backdrop loaded (live filmstrip enabled for new runs)."
    else:
        vmap_hint = "Dark velocity radar mode."
    mode_note = (
        "Bulk-wind fallback (per-layer history not captured for this run)."
        if is_bulk_only
        else "Left: 2D polar velocity radar (vx, vy) with optional Radon heatmap backdrop. "
        "Right: orbiting 3D wind column (vx, vy, z_LOS) or 2D altitude vs. speed. "
        "Toggle Inst / tavg / Both to separate causal forgetting lag from tracking error."
    )
    return (
        f"{heading_html}\n"
        '<div class="explorer-panel wl-anim-panel" id="wl-anim-panel" tabindex="0">\n'
        f"{intro_html}"
        f'  <p class="muted" style="margin:0 0 0.5rem;font-size:0.83rem;">{mode_note} '
        f'<span class="muted">{html.escape(vmap_hint, quote=False)}</span></p>\n'
        '  <div class="toolbar" style="margin-top:0;">\n'
        '    <div class="toolbar-group">\n'
        '      <button type="button" class="btn-sm" id="wl-anim-prev" title="Previous live update (Left Arrow)">&minus;1 upd</button>\n'
        '      <button type="button" class="btn-sm" id="wl-anim-play" title="Play / Pause (Space)">Pause</button>\n'
        '      <button type="button" class="btn-sm" id="wl-anim-next" title="Next live update (Right Arrow)">+1 upd</button>\n'
        '      <span class="opt-ctrl-sep"></span>\n'
        '      <span class="eof-pf-ctrl-label">Speed:</span>\n'
        '      <button type="button" class="chip-btn" data-wl-speed="0.25">0.25&times;</button>\n'
        '      <button type="button" class="chip-btn" data-wl-speed="0.5">0.5&times;</button>\n'
        '      <button type="button" class="chip-btn active" data-wl-speed="1">1&times;</button>\n'
        '      <button type="button" class="chip-btn" data-wl-speed="2">2&times;</button>\n'
        '      <button type="button" class="chip-btn" data-wl-speed="4">4&times;</button>\n'
        "    </div>\n"
        '    <div class="toolbar-group">\n'
        '      <span class="eof-pf-ctrl-label">Layout:</span>\n'
        '      <button type="button" class="chip-btn active" data-wl-layout="split" title="Side-by-side 2D Radar and 3D/Altitude view">Split</button>\n'
        '      <button type="button" class="chip-btn" data-wl-layout="radar" title="Full-width 2D Velocity Radar">2D Radar</button>\n'
        '      <button type="button" class="chip-btn" data-wl-layout="right" title="Full-width 3D Wind Column / Altitude view">3D / Alt</button>\n'
        '      <button type="button" class="chip-btn" data-wl-layout="stacked" title="Both viewers full-width stacked vertically">Stacked</button>\n'
        '      <span class="opt-ctrl-sep"></span>\n'
        '      <span class="eof-pf-ctrl-label">Right:</span>\n'
        '      <button type="button" class="chip-btn active" data-wl-right="wind3d">3D (v<sub>x</sub>, v<sub>y</sub>, z<sub>LOS</sub>)</button>\n'
        '      <button type="button" class="chip-btn" data-wl-right="alt_spd">Alt vs. Speed</button>\n'
        '      <button type="button" class="btn-sm" id="wl-anim-reset3d" title="Reset 3D camera orbit &amp; zoom">Reset 3D</button>\n'
        '      <button type="button" class="btn-sm" id="wl-anim-expand" title="Expand viewer to full screen (Esc to exit)">Expand</button>\n'
        '      <button type="button" class="btn-sm" id="wl-anim-png" title="Download composite PNG at current timestamp">PNG</button>\n'
        '      <button type="button" class="btn-sm" id="wl-anim-webm" title="Record and download full timeline WebM video">Export WebM</button>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="toolbar">\n'
        '    <div class="toolbar-group">\n'
        '      <span class="eof-pf-ctrl-label">Scale:</span>\n'
        '      <button type="button" class="chip-btn active" data-wl-scale="sqrt" title="Square-root radial velocity scale (\u221a|v|): expands low-speed center">&radic;|v|</button>\n'
        '      <button type="button" class="chip-btn" data-wl-scale="asinh" title="Hyperbolic-arcsine radial scale: strongest zoom on 0\u201310 m/s center">asinh</button>\n'
        '      <button type="button" class="chip-btn" data-wl-scale="linear" title="Uniform linear velocity scale">Linear</button>\n'
        '      <span class="opt-ctrl-sep"></span>\n'
        '      <span class="eof-pf-ctrl-label">Range:</span>\n'
        '      <button type="button" class="chip-btn" data-wl-range="15" title="Zoom to \u00b115 m/s (resolve boundary-layer cluster)">&plusmn;15</button>\n'
        '      <button type="button" class="chip-btn" data-wl-range="25" title="Zoom to \u00b125 m/s (resolve R0/R2 layers)">&plusmn;25</button>\n'
        '      <button type="button" class="chip-btn" data-wl-range="35" title="Zoom to \u00b135 m/s">&plusmn;35</button>\n'
        '      <button type="button" class="chip-btn active" data-wl-range="0" title="Full simulation velocity range (scroll wheel also zooms)">Full</button>\n'
        '      <span class="opt-ctrl-sep"></span>\n'
        '      <span class="eof-pf-ctrl-label">Truth:</span>\n'
        '      <button type="button" class="chip-btn active" data-wl-truth="both" title="Show both instantaneous truth and causal tavg-windowed target">Both (Inst + t<sub>avg</sub>)</button>\n'
        '      <button type="button" class="chip-btn" data-wl-truth="inst" title="Show instantaneous ground truth only">Inst</button>\n'
        '      <button type="button" class="chip-btn" data-wl-truth="tavg" title="Show causal tavg-weighted target truth only">t<sub>avg</sub> Target</button>\n'
        '      <span class="opt-ctrl-sep"></span>\n'
        '      <span class="eof-pf-ctrl-label">Updates:</span>\n'
        '      <button type="button" class="chip-btn active" data-wl-updmode="hold" title="Hold exact discrete mlt-windlayers detections between updates">Discrete</button>\n'
        '      <button type="button" class="chip-btn" data-wl-updmode="interp" title="Smoothly interpolate matched layers between updates">Smooth</button>\n'
        '      <span class="opt-ctrl-sep"></span>\n'
        '      <span class="eof-pf-ctrl-label">Heatmap:</span>\n'
        '      <button type="button" class="chip-btn" data-wl-vmap="off">Off</button>\n'
        '      <button type="button" class="chip-btn active" data-wl-vmap="k">vmapk</button>\n'
        '      <button type="button" class="chip-btn" data-wl-vmap="i">vmapi</button>\n'
        '      <button type="button" class="chip-btn" data-wl-vmap="x">vmapx</button>\n'
        "    </div>\n"
        '    <div class="toolbar-group">\n'
        '      <label class="wl-anim-check"><input type="checkbox" id="wl-anim-trails" checked> Trails</label>\n'
        '      <label class="wl-anim-check"><input type="checkbox" id="wl-anim-tethers" checked> &Delta;v Tethers</label>\n'
        '      <label class="wl-anim-check"><input type="checkbox" id="wl-anim-static"> Static/LWE</label>\n'
        '      <label class="wl-anim-check"><input type="checkbox" id="wl-anim-loop" checked> Loop</label>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="vs-hud" id="wl-anim-hud">Initializing wind layers recovery animator&hellip;</div>\n'
        '  <div class="wl-anim-stage-grid wl-layout-split" id="wl-anim-stage-grid">\n'
        '    <div class="wl-anim-card" id="wl-anim-card-radar">\n'
        '      <div class="wl-anim-card-hdr" id="wl-anim-radar-hdr">2D Velocity Radar (vx, vy [m/s])</div>\n'
        '      <div class="canvas-wrap">\n'
        '        <canvas id="wl-anim-radar" class="wl-anim-canvas"></canvas>\n'
        '        <div id="wl-anim-radar-tip" class="canvas-tooltip"></div>\n'
        "      </div>\n"
        "    </div>\n"
        '    <div class="wl-anim-card" id="wl-anim-card-right">\n'
        '      <div class="wl-anim-card-hdr" id="wl-anim-right-hdr">3D Wind Column (vx, vy, z_LOS) &middot; Drag to Orbit</div>\n'
        '      <div class="canvas-wrap">\n'
        '        <canvas id="wl-anim-right" class="wl-anim-canvas"></canvas>\n'
        '        <div id="wl-anim-right-tip" class="canvas-tooltip"></div>\n'
        "      </div>\n"
        "    </div>\n"
        "  </div>\n"
        '  <div class="wl-anim-legend" id="wl-anim-legend" aria-label="Symbol and color legend">\n'
        '    <div class="wl-leg-group">\n'
        '      <span class="wl-leg-title">Shapes (diam &prop; WFE amp)</span>\n'
        '      <span class="wl-leg-item"><svg width="14" height="14" viewBox="0 0 14 14"><polygon points="7,1 13,7 7,13 1,7" fill="rgba(251,191,36,0.45)" stroke="currentColor" stroke-width="1.5"/></svg>True Inst (&prop;&radic;C<sub>n</sub>&sup2;)</span>\n'
        '      <span class="wl-leg-item"><svg width="14" height="14" viewBox="0 0 14 14"><polygon points="7,1.5 12.5,7 7,12.5 1.5,7" fill="none" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="2.5,1.8"/></svg>True t<sub>avg</sub> Target</span>\n'
        '      <span class="wl-leg-item"><svg width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="5" fill="none" stroke="#22d3ee" stroke-width="2.4"/><circle cx="7" cy="7" r="1.6" fill="currentColor"/></svg>Recovered L<sub>k</sub> (&prop;&radic;frac<sub>k</sub>)</span>\n'
        '      <span class="wl-leg-item"><svg width="14" height="14" viewBox="0 0 14 14"><polygon points="7,2 12,7 7,12 2,7" fill="#facc15" stroke="#0f172a" stroke-width="1"/></svg>/<svg width="12" height="12" viewBox="0 0 12 12"><circle cx="6" cy="6" r="4" fill="#38bdf8" stroke="#0f172a" stroke-width="1"/></svg>Bulk v&#772; (True / Rec)</span>\n'
        '      <span class="wl-leg-item"><svg width="12" height="12" viewBox="0 0 12 12"><line x1="2" y1="6" x2="10" y2="6" stroke="currentColor" stroke-width="1.4" opacity="0.6"/><line x1="6" y1="2" x2="6" y2="10" stroke="currentColor" stroke-width="1.4" opacity="0.6"/></svg>Nominal R0</span>\n'
        '      <span class="wl-leg-item"><svg width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="5.2" fill="none" stroke="#fb923c" stroke-width="1.7"/></svg>BL Gust (&gt;15%)</span>\n'
        "    </div>\n"
        '    <div class="wl-leg-group">\n'
        '      <span class="wl-leg-title">Color = Altitude z<sub>LOS</sub></span>\n'
        '      <span class="wl-leg-alt-ramp">'
        '<span>0m BL</span>'
        '<span class="wl-leg-alt-bar" title="0 m (cyan BL) -> 1.5 km (emerald) -> 9 km (amber Jet) -> 14 km (orange) -> 22 km (rose FA)"></span>'
        '<span>9km Jet &middot; 22km FA</span>'
        "</span>\n"
        '      <span class="wl-leg-item muted">3D: dashed shaft = True, solid = Rec, vertical bar = &plusmn;&sigma;<sub>z</sub></span>\n'
        "    </div>\n"
        '    <div class="wl-leg-group">\n'
        '      <span class="wl-leg-title">Dashed Tether = |&Delta;v| Error</span>\n'
        '      <span class="wl-leg-item"><svg width="18" height="10" viewBox="0 0 18 10"><line x1="1" y1="5" x2="17" y2="5" stroke="#22c55e" stroke-width="2.2" stroke-dasharray="4,2.5"/></svg>&le;1.2 m/s</span>\n'
        '      <span class="wl-leg-item"><svg width="18" height="10" viewBox="0 0 18 10"><line x1="1" y1="5" x2="17" y2="5" stroke="#f59e0b" stroke-width="2.2" stroke-dasharray="4,2.5"/></svg>1.2&ndash;3.0 m/s</span>\n'
        '      <span class="wl-leg-item"><svg width="18" height="10" viewBox="0 0 18 10"><line x1="1" y1="5" x2="17" y2="5" stroke="#ef4444" stroke-width="2.2" stroke-dasharray="4,2.5"/></svg>&gt;3.0 m/s</span>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="toolbar vs-jump-bar">\n'
        '    <div class="toolbar-group" id="wl-anim-jumps"></div>\n'
        '    <span class="muted opt-zoom-hint">Click or drag timeline to scrub exact t<sub>phys</sub> &middot; Space = Play/Pause &middot; &larr;/&rarr; = Step Update</span>\n'
        "  </div>\n"
        '  <div class="canvas-wrap wl-anim-scrubber-wrap">\n'
        '    <canvas id="wl-anim-scrubber" class="wl-anim-scrubber"></canvas>\n'
        '    <div id="wl-anim-scrubber-tip" class="canvas-tooltip"></div>\n'
        "  </div>\n"
        '  <div class="wl-anim-match-wrap" id="wl-anim-match-wrap"></div>\n'
        f'  <script src="{src_esc}"></script>\n'
        "</div>"
    )
