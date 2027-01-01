#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simulation Optical Performance sub-page renderer (<slug>/optical.html)."""

from __future__ import annotations

import html
from pathlib import Path

from ..constants import (
    COMPUTE_IMAGES,
    EOF_REGIME_IMAGES,
    GUI_CONFIG_IMAGES,
    LOOP_CALIB_IMAGES,
    MODALBUDGET_IMAGES,
    PYRWFS_IMAGES,
)
from ..extractors.common import (
    is_default_bright_simulation_meta,
    is_default_bright_slow_simulation_meta,
    is_default_f_simulation_meta,
    is_default_faint_simulation_meta,
    is_default_simulation_meta,
    is_default_slow_simulation_meta,
    is_stage1_simulation_meta,
    load_json_safe,
)
from ..markdown.context import RenderContext
from ..markdown.parser import convert_markdown_to_html
from ..markdown.sim_split import (
    extract_toc_html,
    extract_toc_items,
    strip_video_lines_from_markdown,
)
from .fragments import (
    build_extra_figures_section,
    render_section_badges,
    render_selfrm_viewer_panel,
    safe_json_embed,
)
from .sim_shell import render_sim_page_shell
from .turbulence import render_sim_turbulence_card


def _build_eof_pf_section(eof_pf_data: dict[str, object] | None) -> str:
    """Build interactive 3D Block-EOF predictive matrix (PF) explorer HTML."""
    if not eof_pf_data or not eof_pf_data.get("stages"):
        return ""
    blk = int(eof_pf_data.get("blocksize") or 128)
    ord_p = int(eof_pf_data.get("order") or 8)
    stages = eof_pf_data.get("stages") or []
    st_desc = " &middot; ".join(
        html.escape(
            f"Stage {st.get('stage')}: {st.get('n_modes')} modes "
            f"({st.get('n_blocks')} blocks, {st.get('offdiag_pct')}% off-diag)",
            quote=False,
        )
        for st in stages
        if isinstance(st, dict)
    )
    max_lag = max(0, ord_p - 1)
    return (
        '<h2 id="eof-3d-predictive-matrix">Interactive 3D Modal Predictive Matrix (PF) '
        f'{render_section_badges(["calibration", "loop_operation"])}</h2>\n'
        '<div class="explorer-panel eof-pf-panel" id="eof-pf-panel">\n'
        '  <p class="muted" style="margin-top:0;">'
        f"Block-EOF <code>VAR({ord_p})</code> tensor "
        "<code>PF[out_i, lag_k, in_j]</code> "
        f"(<code>B={blk}</code> coupled modes/block): "
        "<code>a&#770;<sub>s0+i</sub>(t+d) = &Sigma;<sub>k,j</sub> "
        "F[i,k,j] a<sub>s0+j</sub>(t&minus;k)</code>. "
        f"{st_desc}</p>\n"
        '  <div class="toolbar" style="margin-top:0;">\n'
        '    <div class="toolbar-group" id="eof-pf-stage-btns"></div>\n'
        '    <div class="toolbar-group">\n'
        '      <label class="eof-pf-ctrl-label" for="eof-pf-block-sel">Block:</label>\n'
        '      <select class="select-input" id="eof-pf-block-sel"></select>\n'
        "    </div>\n"
        '    <div class="toolbar-group">\n'
        '      <button type="button" class="chip-btn active" '
        'data-pf-view="cube3d">3D Cube</button>\n'
        '      <button type="button" class="chip-btn" '
        'data-pf-view="slice2d">Lag Slice (i, j)</button>\n'
        '      <button type="button" class="chip-btn" '
        'data-pf-view="l2norm">L2 Coupling</button>\n'
        '      <button type="button" class="chip-btn" '
        'data-pf-view="modelag">Mode &times; Lag (i, k)</button>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="toolbar">\n'
        '    <div class="toolbar-group">\n'
        '      <label class="eof-pf-ctrl-label" for="eof-pf-lag-slider">Lag k:</label>\n'
        '      <button type="button" class="btn-sm eof-pf-step-btn" '
        'id="eof-pf-lag-prev" aria-label="Previous lag">&minus;</button>\n'
        f'      <input type="range" id="eof-pf-lag-slider" min="0" max="{max_lag}" value="0">\n'
        '      <button type="button" class="btn-sm eof-pf-step-btn" '
        'id="eof-pf-lag-next" aria-label="Next lag">+</button>\n'
        '      <span id="eof-pf-lag-readout" class="muted">k=0</span>\n'
        '      <button type="button" class="btn-sm" id="eof-pf-play-btn">Play</button>\n'
        "    </div>\n"
        '    <div class="toolbar-group">\n'
        '      <label class="eof-pf-ctrl-label" for="eof-pf-zoom-sel">Zoom:</label>\n'
        '      <select class="select-input" id="eof-pf-zoom-sel">\n'
        '        <option value="0">Full Block</option>\n'
        '        <option value="64">First 64</option>\n'
        '        <option value="32">First 32</option>\n'
        '        <option value="16">First 16</option>\n'
        "      </select>\n"
        '      <label class="eof-pf-ctrl-label" for="eof-pf-cmap-sel">Color:</label>\n'
        '      <select class="select-input" id="eof-pf-cmap-sel">\n'
        '        <option value="rdbu">Signed (RdBu)</option>\n'
        '        <option value="magma">Log |F| (Magma)</option>\n'
        "      </select>\n"
        '      <label class="eof-pf-ctrl-label">'
        '<input type="checkbox" id="eof-pf-hide-diag"> Hide Diag</label>\n'
        '      <label class="eof-pf-ctrl-label" for="eof-pf-thresh-slider">3D Cut:</label>\n'
        '      <input type="range" id="eof-pf-thresh-slider" min="0" max="20" value="6">\n'
        '      <span id="eof-pf-thresh-val" class="muted">auto</span>\n'
        '      <button type="button" class="btn-sm" id="eof-pf-reset-btn">Reset 3D</button>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="eof-pf-vis-grid" id="eof-pf-vis-grid">\n'
        '    <div class="canvas-wrap eof-pf-main-wrap" id="eof-pf-main-wrap">\n'
        '      <canvas id="eof-pf-main-canvas" class="eof-pf-canvas"></canvas>\n'
        '      <div id="eof-pf-tooltip" class="canvas-tooltip"></div>\n'
        '      <div class="eof-pf-hint muted" id="eof-pf-hint">'
        "Drag 3D cube to rotate orbit; move Lag k to inspect the 2D timeslice image.</div>\n"
        "    </div>\n"
        '    <div class="canvas-wrap eof-pf-slice-wrap" id="eof-pf-slice-wrap">\n'
        '      <div class="eof-pf-slice-hdr">\n'
        '        <div class="eof-pf-slice-hdr-left">\n'
        '          <span class="eof-pf-lag-pill" id="eof-pf-slice-pill">k=0</span>\n'
        '          <h3 id="eof-pf-slice-title">Selected Timeslice (2D Image)</h3>\n'
        "        </div>\n"
        '        <div class="eof-pf-slice-hdr-right">\n'
        '          <span id="eof-pf-slice-meta" class="muted eof-pf-slice-meta"></span>\n'
        '          <label class="eof-pf-ctrl-label" '
        'title="Scale 2D slice colormap to the selected timeslice peak">'
        '<input type="checkbox" id="eof-pf-slice-autoscale" checked> Auto-scale</label>\n'
        "        </div>\n"
        "      </div>\n"
        '      <div class="eof-pf-slice-stage">\n'
        '        <canvas id="eof-pf-slice-canvas" class="eof-pf-slice-canvas"></canvas>\n'
        '        <div id="eof-pf-slice-tooltip" class="canvas-tooltip"></div>\n'
        "      </div>\n"
        '      <div class="eof-pf-hint muted" id="eof-pf-slice-hint">'
        "2D image of F[i, k, j] at selected lag k; hover for weight, "
        "click any (i, j) cell to inspect kernel.</div>\n"
        "    </div>\n"
        "  </div>\n"
        '  <div class="eof-pf-details-grid">\n'
        '    <div class="eof-pf-side-card">\n'
        '      <h3 id="eof-pf-pair-title">Pair Temporal Kernel</h3>\n'
        '      <div class="canvas-wrap">\n'
        '        <canvas id="eof-pf-kernel-canvas" class="eof-pf-kernel-canvas"></canvas>\n'
        "      </div>\n"
        "    </div>\n"
        '    <div class="eof-pf-side-card">\n'
        "      <h3>Tensor &amp; Pair Statistics</h3>\n"
        '      <div id="eof-pf-stats" class="eof-pf-stats-grid"></div>\n'
        "    </div>\n"
        '    <div class="eof-pf-side-card">\n'
        "      <h3>Top Cross-Mode Pairs</h3>\n"
        '      <div id="eof-pf-pairs" class="eof-pf-pair-chips"></div>\n'
        "    </div>\n"
        "  </div>\n"
        '  <script src="eof_pf_data.js"></script>\n'
        "</div>"
    )


def _build_video_studio_section(
    staged_files: list[Path],
    ctx: RenderContext,
) -> str:
    """Build Synchronized WFS/PSF Telemetry Video Studio when MP4 clips are staged."""
    by_name = {p.name: p for p in staged_files}
    clips: list[dict[str, object]] = []
    for cid, vname, default_lbl in (
        ("full", "wfs_psf_full_evolution.mp4", "Full 10 s Realtime"),
        ("short", "wfs_psf_short_evolution.mp4", "200 ms Slow-Mo"),
    ):
        vp = by_name.get(vname)
        if vp is None:
            continue
        ctx.referenced_images.add(vname)
        stem = vp.stem
        poster = f"{stem}_poster.png" if f"{stem}_poster.png" in by_name else ""
        if poster:
            ctx.referenced_images.add(poster)
        meta = load_json_safe(vp.parent / f"{stem}_meta.json")
        t0 = float(meta.get("t_start_s", 0.0) or 0.0)
        t1 = float(meta.get("t_end_s", 0.0) or 0.0)
        fps = float(meta.get("fps", 30.0) or 30.0)
        n_fr = int(meta.get("n_frames", 0) or 0)
        slow = float(meta.get("slowdown_factor", 1.0) or 1.0)
        dur = float(meta.get("playback_duration_s", 0.0) or 0.0)
        lbl = default_lbl
        if cid == "short" and slow > 1.5:
            lbl = f"Short Slow-Mo ({slow:.0f}\u00d7)"
        elif cid == "full" and t1 > t0:
            lbl = f"Full {t1 - t0:.1f} s Realtime"
        clips.append(
            {
                "id": cid,
                "label": lbl,
                "video": vname,
                "poster": poster,
                "t_start_s": t0,
                "t_end_s": t1,
                "n_frames": n_fr,
                "fps": fps,
                "slowdown_factor": slow,
                "playback_duration_s": dur,
            }
        )
    if not clips:
        return ""

    first = clips[0]
    first_src = html.escape(str(first["video"]), quote=True)
    first_poster = (
        f' poster="{html.escape(str(first["poster"]), quote=True)}"'
        if first.get("poster")
        else ""
    )
    clip_btns = "".join(
        f'<button type="button" class="chip-btn{" active" if i == 0 else ""}" '
        f'data-vs-clip="{html.escape(str(c["id"]), quote=True)}">'
        f'{html.escape(str(c["label"]), quote=False)}</button>'
        for i, c in enumerate(clips)
    )
    meta_bits: list[str] = []
    for c in clips:
        t0_c = float(c.get("t_start_s") or 0.0)
        t1_c = float(c.get("t_end_s") or 0.0)
        nfr_c = int(c.get("n_frames") or 0)
        fps_c = float(c.get("fps") or 30.0)
        win_txt = f"t = {t0_c:.2f}&ndash;{t1_c:.2f} s" if t1_c > t0_c else ""
        fr_txt = f"{nfr_c} fr @ {fps_c:.0f} fps" if nfr_c > 0 else ""
        detail = ", ".join(x for x in (win_txt, fr_txt) if x)
        lbl_esc = html.escape(str(c["label"]), quote=False)
        meta_bits.append(f"<strong>{lbl_esc}</strong>" + (f" ({detail})" if detail else ""))
    meta_strip = (
        f'  <div class="vs-meta-strip muted">{" &middot; ".join(meta_bits)}</div>\n'
        if meta_bits
        else ""
    )
    return (
        '<h2 id="telemetry-video-studio">Synchronized WFS &amp; PSF Telemetry Movie Studio '
        f'{render_section_badges(["analysis", "simulation"])}</h2>\n'
        '<div class="explorer-panel vs-panel" id="vs-panel" tabindex="0">\n'
        '  <div class="toolbar" style="margin-top:0;">\n'
        f'    <div class="toolbar-group">{clip_btns}</div>\n'
        '    <div class="toolbar-group">\n'
        '      <button type="button" class="btn-sm" id="vs-step-prev" title="Step back 1 frame (-1 fr)">&minus;1 fr</button>\n'
        '      <button type="button" class="btn-sm" id="vs-play-btn" title="Play / Pause (Space)">Pause</button>\n'
        '      <button type="button" class="btn-sm" id="vs-step-next" title="Step forward 1 frame (+1 fr)">+1 fr</button>\n'
        '      <span class="opt-ctrl-sep"></span>\n'
        '      <span class="eof-pf-ctrl-label">Speed:</span>\n'
        '      <button type="button" class="chip-btn" data-vs-speed="0.1">0.1&times;</button>\n'
        '      <button type="button" class="chip-btn" data-vs-speed="0.25">0.25&times;</button>\n'
        '      <button type="button" class="chip-btn" data-vs-speed="0.5">0.5&times;</button>\n'
        '      <button type="button" class="chip-btn active" data-vs-speed="1">1&times;</button>\n'
        '      <button type="button" class="chip-btn" data-vs-speed="2">2&times;</button>\n'
        f'      <a class="btn-sm" id="vs-download" href="{first_src}" download>Download MP4</a>\n'
        "    </div>\n"
        "  </div>\n"
        f"{meta_strip}"
        '  <div class="vs-hud" id="vs-hud">Synced telemetry playhead active &mdash; click or drag timeline below to seek video.</div>\n'
        '  <div class="vs-video-wrap">\n'
        f'    <video id="vs-video" controls loop autoplay muted playsinline preload="metadata"{first_poster}>\n'
        f'      <source id="vs-source" src="{first_src}" type="video/mp4">\n'
        "    </video>\n"
        "  </div>\n"
        '  <div class="toolbar vs-jump-bar">\n'
        '    <div class="toolbar-group" id="vs-jump-btns"></div>\n'
        '    <span class="muted opt-zoom-hint">Click or drag timeline to seek exact physical time t_phys</span>\n'
        "  </div>\n"
        '  <div class="canvas-wrap vs-scrubber-wrap">\n'
        '    <canvas id="vs-scrubber-canvas" class="vs-scrubber-canvas"></canvas>\n'
        '    <div id="vs-scrubber-tip" class="canvas-tooltip"></div>\n'
        "  </div>\n"
        f'  <script id="video-studio-data" type="application/json">{safe_json_embed({"clips": clips})}</script>\n'
        "</div>"
    )


def build_sim_optical_html(
    *,
    slug: str,
    title: str,
    domain_id: str,
    hierarchy: dict[str, object],
    optical_md: str,
    explorer_data: dict[str, object],
    eof_pf_data: dict[str, object] | None = None,
    staged_files: list[Path],
    ctx: RenderContext,
    has_compute_report: bool,
    has_pyrwfs_report: bool = False,
    has_eof_report: bool = False,
    has_modalwhite_report: bool = False,
    has_modalbudget_report: bool = False,
    updated_utc: str,
    turb_profile: dict[str, object] | None = None,
    eof_md: str = "",
    temporal_md: str = "",
    video_md: str = "",
    snapshots_md: str = "",
    wfs_snap_md: str = "",
    has_loop_calib: bool = False,
    selfrm_summary: dict[str, object] | None = None,
) -> str:
    """Build the streamlined simulation Optical Performance sub-page (optical.html)."""
    ctx.has_mermaid = False
    ctx.has_dynamic_charts = False
    heading_seen: dict[str, int] = {}

    video_studio_html = _build_video_studio_section(staged_files, ctx)
    studio_videos = {
        p.name
        for p in staged_files
        if p.name in ("wfs_psf_full_evolution.mp4", "wfs_psf_short_evolution.mp4")
    }

    # Assemble focused optical markdown: keep EOF markdown only when there is no dedicated eof.html,
    # and never duplicate videos that are already loaded into the Synchronized Telemetry Movie Studio.
    opt_md_parts: list[str] = []
    if optical_md:
        cleaned_opt = (
            strip_video_lines_from_markdown(optical_md, studio_videos)
            if video_studio_html
            else optical_md
        )
        if cleaned_opt:
            opt_md_parts.append(cleaned_opt)
    if eof_md and not has_eof_report:
        opt_md_parts.append(eof_md)
    if video_md and not video_studio_html:
        opt_md_parts.append(video_md)
    combined_opt_md = "\n\n".join(opt_md_parts)

    opt_html, _ = (
        convert_markdown_to_html(combined_opt_md, ctx, heading_seen)
        if combined_opt_md
        else ("<p>No optical sections found in REPORT.md.</p>", "")
    )
    has_mermaid = ctx.has_mermaid

    # Collapsible drawer for verbose Temporal percentile tables + static time-series + S1-S5 contact sheets
    drawer_parts: list[str] = []
    if temporal_md:
        drawer_parts.append(temporal_md)
    snap_lines: list[str] = []
    if snapshots_md:
        cleaned_snap = (
            strip_video_lines_from_markdown(snapshots_md, studio_videos)
            if video_studio_html
            else snapshots_md
        )
        if cleaned_snap:
            snap_lines.append(cleaned_snap)
    if wfs_snap_md and not has_pyrwfs_report:
        snap_lines.append(wfs_snap_md)
    if snap_lines:
        drawer_parts.append(
            "### Static Time-Series &amp; Instantaneous Contact Sheets (S1–S5)\n\n"
            + "\n\n".join(snap_lines)
        )
    temporal_drawer_html = ""
    if drawer_parts:
        drawer_inner, _ = convert_markdown_to_html("\n\n".join(drawer_parts), ctx, heading_seen)
        has_mermaid = has_mermaid or ctx.has_mermaid
        temporal_drawer_html = (
            '<h2 id="temporal-and-snapshots">Temporal Tables &amp; Instantaneous Snapshots (S1&ndash;S5) '
            f'{render_section_badges(["analysis"])}</h2>\n'
            '<details class="report-details" id="temporal-snapshots-details">\n'
            '  <summary>Expand detailed temporal percentile tables, static time-series plot &amp; '
            "5-instant (S1&ndash;S5) PSF / WF / DM contact sheets</summary>\n"
            f'  <div class="report-details-body">\n{drawer_inner}\n  </div>\n'
            "</details>"
        )

    explorer_html = ""
    tabs: list[tuple[str, str]] = []
    ts_count = sum(
        1
        for k in ("wf_timeseries", "strehl_timeseries", "perturb_timeseries", "lowfs_timeseries")
        if explorer_data.get(k)
    )
    if explorer_data.get("wf_timeseries"):
        tabs.append(("wfe", "WFE Time Series"))
    if explorer_data.get("strehl_timeseries"):
        tabs.append(("strehl", "Strehl Time Series"))
    if explorer_data.get("perturb_timeseries"):
        tabs.append(("perturb", "Perturbations"))
    if explorer_data.get("lowfs_timeseries"):
        tabs.append(("lowfs", "LLOWFS Flux"))
    if ts_count >= 2:
        tabs.append(("strip", "Linked Strip View"))
    if explorer_data.get("modal_stages"):
        tabs.append(("modal", "Modal Gain & Sensitivity"))
    if explorer_data.get("contrast_table"):
        tabs.append(("coro", "Coronagraph Contrast"))
    if tabs:
        run_metas = hierarchy.get("run_metas") or []
        base_opts = ['<option value="none">None</option>']
        for bval, blbl, bpred in (
            ("default", "Overlay DEFAULT", is_default_simulation_meta),
            ("default_bright", "Overlay DEFAULT-BRIGHT", is_default_bright_simulation_meta),
            ("default_slow", "Overlay DEFAULT-SLOW", is_default_slow_simulation_meta),
            (
                "default_bright_slow",
                "Overlay DEFAULT-BRIGHT-SLOW",
                is_default_bright_slow_simulation_meta,
            ),
            ("default_faint", "Overlay DEFAULT-FAINT", is_default_faint_simulation_meta),
            ("default_f", "Overlay DEFAULT-F", is_default_f_simulation_meta),
            ("stage1", "Overlay STAGE 1", is_stage1_simulation_meta),
        ):
            if any(isinstance(m, dict) and bpred(m) for m in run_metas):
                base_opts.append(f'<option value="{bval}">{blbl}</option>')
        t_btns = "".join(
            f'<button type="button" class="chip-btn{" active" if i == 0 else ""}" '
            f'data-opt-tab="{k}">{l}</button>'
            for i, (k, l) in enumerate(tabs)
        )
        explorer_html = (
            '<h2 id="interactive-optical-explorer">Interactive Optical Data Explorer '
            f'{render_section_badges(["analysis"])}</h2>'
            '<div class="explorer-panel" id="optical-explorer-panel">'
            '<div class="toolbar" style="margin-top:0;">'
            f'<div class="toolbar-group">{t_btns}</div>'
            '<div class="toolbar-group" id="opt-tools-bar">'
            '<label class="eof-pf-ctrl-label" for="opt-smooth-sel">Smooth:'
            '<select class="select-input" id="opt-smooth-sel">'
            '<option value="1">Raw</option>'
            '<option value="5">5 pt</option>'
            '<option value="15">15 pt</option>'
            '<option value="35">35 pt</option>'
            "</select></label>"
            '<div class="tristate" role="group" id="opt-domain-grp" aria-label="Plot domain">'
            '<button type="button" class="tristate-btn active" data-opt-domain="time">Time</button>'
            '<button type="button" class="tristate-btn" data-opt-domain="fft">PSD (FFT)</button>'
            "</div>"
            '<label class="eof-pf-ctrl-label" for="opt-baseline-sel">Baseline:'
            f'<select class="select-input" id="opt-baseline-sel">{"".join(base_opts)}</select></label>'
            '<button type="button" class="btn-sm hidden" id="opt-reset-zoom">Reset Zoom</button>'
            '<button type="button" class="btn-sm" id="opt-export-png" title="Download PNG snapshot">PNG</button>'
            '<button type="button" class="btn-sm" id="opt-export-csv" title="Export visible window as CSV">CSV</button>'
            "</div>"
            "</div>"
            '<div class="toolbar" id="opt-controls-wrap">'
            '<div class="toolbar-group" id="opt-controls"></div>'
            '<span class="muted opt-zoom-hint" id="opt-zoom-hint">'
            "Drag across chart to zoom X &middot; Double-click to reset</span>"
            "</div>"
            '<div class="canvas-wrap" id="opt-single-wrap">'
            '<canvas id="opt-canvas" class="chart-canvas"></canvas>'
            '<div id="opt-tooltip" class="canvas-tooltip"></div>'
            "</div>"
            '<div id="opt-strip-wrap" class="strip-wrap hidden"></div>'
            '<div id="opt-legend" class="opt-legend"></div>'
            f'<script id="optical-explorer-data" type="application/json">'
            f"{safe_json_embed(explorer_data)}</script>"
            "</div>"
        )

    turb_banner = render_sim_turbulence_card(
        turb_profile,
        rel_root="..",
        compact=True,
    )

    cross_links: list[str] = []
    if has_eof_report:
        cross_links.append(
            '<a class="sim-crosslink-chip" href="eof.html">'
            "<strong>EOF Predictor &rarr;</strong> "
            "<span>3D PF matrix, EOF/MEM &amp; EOF/REG clusters &amp; Modal Whiteness Audit</span></a>"
        )
    if has_pyrwfs_report:
        cross_links.append(
            '<a class="sim-crosslink-chip" href="pyrwfs.html">'
            "<strong>Pyramid WFS &rarr;</strong> "
            "<span>flux/Strehl proxy, 6-DOF alignment, wind layers &amp; WFS snapshots</span></a>"
        )
    if has_modalwhite_report:
        cross_links.append(
            '<a class="sim-crosslink-chip" href="modalwhite.html">'
            "<strong>Modal Whiteness &rarr;</strong> "
            "<span>MA(d&minus;1) cliff, temporal/cross-mode correlation (Q_vw/Q_xmode), OOS recov WFE &amp; alerts</span></a>"
        )
    if has_modalbudget_report:
        cross_links.append(
            '<a class="sim-crosslink-chip" href="modalbudget.html">'
            "<strong>Modal Budget &rarr;</strong> "
            "<span>time-evolving &amp; per-mode Phot/RON/Lag/DC/Vib variance breakdown &amp; half-plane 2D maps</span></a>"
        )
    if has_loop_calib:
        cross_links.append(
            '<a class="sim-crosslink-chip" href="config.html#loop-calibration-latency-modal-control">'
            "<strong>Loop Calibration &amp; Perturbations &rarr;</strong> "
            "<span><code>mlat</code> latency, modal gains, <code>mopt</code> dynamics &amp; perturbations</span></a>"
        )
    if selfrm_summary and selfrm_summary.get("stages"):
        cross_links.append(
            '<a class="sim-crosslink-chip" href="#selfrm-analysis">'
            "<strong>selfRM Optical Gain &darr;</strong> "
            "<span>interactive calibration vs. on-sky 2D matrices, lag slices &amp; g<sub>opt</sub>(m)</span></a>"
        )
    crosslink_strip = (
        '<div class="sim-crosslink-strip" aria-label="Related simulation subpages">\n'
        + "\n".join(cross_links)
        + "\n</div>"
        if cross_links
        else ""
    )

    # Only embed the 3D EOF PF viewer on optical.html as fallback when no dedicated eof.html exists
    eof_html = _build_eof_pf_section(eof_pf_data) if (eof_pf_data and not has_eof_report) else ""

    selfrm_html = ""
    if isinstance(selfrm_summary, dict) and selfrm_summary.get("stages"):
        has_srm_js = any(p.name == "selfrm_data.js" for p in staged_files) or (
            ctx.out_slug_dir / "selfrm_data.js"
        ).is_file()
        has_srm_csv = bool(selfrm_summary.get("has_csv")) and (
            ctx.out_slug_dir / "selfrm_optical_gain.csv"
        ).is_file()
        selfrm_heading = (
            '<h2 id="selfrm-analysis">Modal Self-Response Matrix (<code>selfRM</code>) &amp; '
            "On-Sky Optical Gain "
            f'{render_section_badges(["calibration", "analysis"])}</h2>'
        )
        if has_srm_js:
            selfrm_html = render_selfrm_viewer_panel(
                selfrm_summary,
                "selfrm_data.js",
                heading_html=selfrm_heading,
                include_kpis=True,
                include_table=True,
                csv_href="selfrm_optical_gain.csv" if has_srm_csv else "",
            )
            if (ctx.out_slug_dir / "selfrm_summary_2x4.png").is_file():
                ctx.referenced_images.add("selfrm_summary_2x4.png")
                from ..markdown.parser import render_figure_block

                selfrm_html += "\n\n" + render_figure_block(
                    "Modal Self-Response Matrix Summary (selfRM)",
                    "selfrm_summary_2x4.png",
                    ctx,
                )

    exclude_extra = set(GUI_CONFIG_IMAGES) | set(COMPUTE_IMAGES)
    if has_loop_calib:
        exclude_extra |= set(LOOP_CALIB_IMAGES)
    else:
        exclude_extra.add("perturb_summary_2x2.png")
    if has_eof_report:
        exclude_extra |= set(EOF_REGIME_IMAGES)
    if has_modalwhite_report:
        exclude_extra.add("modalwhite_summary_2x2.png")
    if has_modalbudget_report:
        exclude_extra |= set(MODALBUDGET_IMAGES)
    if has_pyrwfs_report:
        exclude_extra |= set(PYRWFS_IMAGES)
    else:
        exclude_extra |= set(PYRWFS_IMAGES) - {"wfs_samples_5x4.png"}

    extra_figs = build_extra_figures_section(
        staged_files,
        ctx,
        exclude_names=exclude_extra,
    )
    raw_body = "\n\n".join(
        p
        for p in (
            f"<h1>{html.escape(title, quote=False)} &middot; Optical Performance</h1>",
            turb_banner,
            crosslink_strip,
            explorer_html,
            video_studio_html,
            eof_html,
            opt_html,
            selfrm_html,
            temporal_drawer_html,
            extra_figs,
        )
        if p
    )
    toc = extract_toc_html(raw_body)
    if toc:
        h1_end = raw_body.find("</h1>") + 5
        raw_body = raw_body[:h1_end] + "\n\n" + toc + "\n\n" + raw_body[h1_end:]
    toc_items = extract_toc_items(raw_body)

    page_scripts: list[str] = []
    if tabs:
        page_scripts.append("optical_explorer.js")
    if video_studio_html:
        page_scripts.append("video_studio.js")
    if eof_html:
        page_scripts.append("eof_pf_viewer.js")
    if selfrm_html:
        page_scripts.append("selfrm_viewer.js")
    if ctx.has_dynamic_charts:
        page_scripts.append("dynamic_charts.js")

    return render_sim_page_shell(
        title=f"{title} — Optical Performance",
        slug=slug,
        domain_id=domain_id,
        hierarchy=hierarchy,
        active_tab="optical",
        has_compute_report=has_compute_report,
        has_pyrwfs_report=has_pyrwfs_report,
        has_eof_report=has_eof_report,
        has_modalwhite_report=has_modalwhite_report,
        has_modalbudget_report=has_modalbudget_report,
        body_html=raw_body,
        toc_items=toc_items,
        page_scripts=tuple(page_scripts),
        has_mermaid=has_mermaid,
        updated_utc=updated_utc,
    )
