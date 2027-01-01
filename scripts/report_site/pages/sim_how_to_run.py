#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simulation How-to-Run sub-page renderer (<slug>/how_to_run.html)."""

from __future__ import annotations

import html

from ..constants import (
    COMPUTE_CATEGORY_ORDER,
    DEFAULT_F_RUN_COMMAND,
    DEFAULT_RUN_COMMAND,
    STAGE1_RUN_COMMAND,
)
from ..extractors.common import (
    is_default_f_simulation_meta,
    is_default_simulation_meta,
    is_stage1_simulation_meta,
)
from ..extractors.runtime import classify_unit_category
from ..markdown.context import RenderContext
from ..markdown.parser import convert_markdown_to_html
from ..markdown.sim_split import extract_toc_html, extract_toc_items
from .fragments import (
    mermaid_cat_classdefs,
    render_cat_badge,
    render_cat_group_row,
    render_category_filter_pills,
    render_category_legend_html,
)
from .sim_how_to_run_sections import (
    render_cacaosim_launcher_section,
    render_customizer_section,
    render_deployment_checklist_section,
    render_real_hardware_section,
)
from .sim_shell import render_sim_page_shell
from .turbulence import render_sim_turbulence_card


def build_sim_how_to_run_html(
    *,
    slug: str,
    title: str,
    domain_id: str,
    hierarchy: dict[str, object],
    params: dict[str, str],
    metrics_data: dict[str, object],
    units: list[dict[str, object]],
    repro_md: str,
    ctx: RenderContext,
    has_compute_report: bool,
    has_pyrwfs_report: bool = False,
    has_eof_report: bool = False,
    has_modalwhite_report: bool = False,
    has_modalbudget_report: bool = False,
    updated_utc: str,
    run_options: dict[str, object] | None = None,
    turb_profile: dict[str, object] | None = None,
) -> str:
    """Build the user-oriented How to Run It sub-page (how_to_run.html)."""
    ctx.has_mermaid = False
    repro_html, _ = (
        convert_markdown_to_html(repro_md, ctx, {})
        if repro_md
        else ("", "")
    )

    repro = metrics_data.get("reproducibility")
    raw_cmd = (
        str(repro.get("run_command", DEFAULT_RUN_COMMAND))
        if isinstance(repro, dict)
        else DEFAULT_RUN_COMMAND
    )
    pc = metrics_data.get("predictive_control")
    pc_on = bool(isinstance(pc, dict) and pc.get("enabled"))
    c2d = metrics_data.get("calib_2wfs1dm")
    c2d_on = bool(isinstance(c2d, dict) and c2d.get("enabled"))
    ropts = (
        run_options.get("options")
        if isinstance(run_options, dict) and isinstance(run_options.get("options"), dict)
        else (run_options if isinstance(run_options, dict) else {})
    )
    if not isinstance(ropts, dict):
        ropts = {}

    def _ro_bool(key: str, default: bool = False) -> bool:
        if key not in ropts or ropts[key] is None:
            return default
        return str(ropts[key]).strip().lower() in ("1", "true", "on", "yes")

    ro_pf_on = _ro_bool("predictive", pc_on)
    ro_pf_mode = (
        str(ropts.get("pf_mode") or (pc.get("pf_mode", "ar") if isinstance(pc, dict) else "ar")).lower()
        if ro_pf_on
        else "off"
    )
    wfs1_r = str(ropts.get("wfs1_recon") or "").strip().lower()
    wfs2_r = str(ropts.get("wfs2_recon") or "").strip().lower()
    wfs_r = str(ropts.get("wfs_recon") or "").strip().lower()
    eff_wfs_recon = "fft" if "fft" in (wfs_r, wfs1_r, wfs2_r) else "mvm"
    eff_cm_basis = str(ropts.get("cm1_basis") or ropts.get("cm_basis") or "auto").strip()
    eff_llowfs = (
        "open"
        if (
            ("enable_lowfs" in ropts and not _ro_bool("enable_lowfs", True))
            or params.get("llowfs") == "OPEN"
        )
        else "closed"
    )
    eff_pf_order = (
        str(int(float(ropts["pf_order"])))
        if ropts.get("pf_order") is not None
        else (str(int(pc.get("pf_order", 16))) if isinstance(pc, dict) else "16")
    )
    eff_pf_block = (
        str(int(float(ropts["pf_blocksize"])))
        if ropts.get("pf_blocksize") is not None
        else (str(int(pc.get("pf_blocksize", 128))) if isinstance(pc, dict) else "128")
    )
    eff_pf_reg = (
        str(ropts["pf_reg"])
        if ropts.get("pf_reg") is not None
        else (str(pc.get("pf_reg", 0.005)) if isinstance(pc, dict) else "0.005")
    )
    eff_pf_warmup = (
        str(ropts["pf_warmup_sec"]) if ropts.get("pf_warmup_sec") is not None else ""
    )

    defaults = {
        "slug": slug,
        "preset": str(ropts.get("preset") or ""),
        "seeing": (
            str(ropts["seeing"])
            if ropts.get("seeing") is not None
            else params.get("seeing", '0.80"').rstrip('"')
        ),
        "star_mag": str(ropts["star_mag"]) if ropts.get("star_mag") is not None else "",
        "disturb_speed": (
            str(ropts["disturb_speed"]) if ropts.get("disturb_speed") is not None else "1.0"
        ),
        "phys_time": (
            str(ropts["phys_time"])
            if ropts.get("phys_time") is not None
            else params.get("phys_time", "5.0 s").split()[0]
        ),
        "bench_mode": str(ropts.get("bench_mode") or params.get("bench_mode", "fused")),
        "oversample": str(
            ropts.get("eff_oversample")
            or ropts.get("oversample")
            or params.get("oversample", "4x").rstrip("x")
        ),
        "wfs_recon": eff_wfs_recon,
        "cm_basis": eff_cm_basis,
        "gain1": str(ropts["gain1"]) if ropts.get("gain1") is not None else params.get("gain1", "0.35"),
        "gain2": str(ropts["gain2"]) if ropts.get("gain2") is not None else params.get("gain2", "0.35"),
        "gain3": str(ropts["gain3"]) if ropts.get("gain3") is not None else params.get("gain3", "0.20"),
        "llowfs": eff_llowfs,
        "pf_mode": ro_pf_mode,
        "pf_order": eff_pf_order,
        "pf_blocksize": eff_pf_block,
        "pf_reg": eff_pf_reg,
        "pf_warmup_sec": eff_pf_warmup,
        "modalopt": "on" if _ro_bool("modalopt", False) else "off",
        "cmodes": (
            "on"
            if (_ro_bool("cmodes_enable", False) or _ro_bool("cmodes", False))
            else "off"
        ),
        "calib_2wfs1dm": "on" if _ro_bool("calib_2wfs1dm", c2d_on) else "off",
        "telemetry": str(ropts.get("save_telemetry") or params.get("telemetry", "speckle")),
    }

    customizer_html = render_customizer_section(raw_cmd, defaults, run_options=run_options)
    cacaosim_html = render_cacaosim_launcher_section(defaults)

    cu_by_cat: dict[str, list[dict[str, object]]] = {k: [] for k in COMPUTE_CATEGORY_ORDER}
    for u in units:
        ucat = str(u.get("category") or classify_unit_category(str(u.get("unit", ""))))
        if ucat not in cu_by_cat:
            ucat = "loop_operation"
        cu_by_cat[ucat].append(u)
    cu_counts = {k: len(cu_by_cat[k]) for k in COMPUTE_CATEGORY_ORDER}
    cu_pills = render_category_filter_pills("cu", cu_counts, "units")

    cu_tbodies: list[str] = []
    for ucat in COMPUTE_CATEGORY_ORDER:
        grp = cu_by_cat[ucat]
        if not grp:
            continue
        grp_hdr = render_cat_group_row(ucat, 9, len(grp))
        grp_rows: list[str] = []
        for u in grp:
            st_l = html.escape(str(u["stage"]).lower(), quote=True)
            stat_pill = (
                '<span class="metric-pill metric-pill-accent">Active</span>'
                if u["active"]
                else '<span class="metric-pill">Standby/Open</span>'
            )
            lat_str = (
                f'{float(u["exec_p50_us"]):.1f} / {float(u["exec_p99_us"]):.1f} us'
                if u.get("exec_p50_us") is not None
                else "&mdash;"
            )
            cpu_str = (
                f'{float(u["cl_cpu_pct"]):.1f}%'
                if u.get("cl_cpu_pct") is not None
                else "&mdash;"
            )
            fps_p = u.get("fps_params") if isinstance(u.get("fps_params"), dict) else {}
            fps_str = " &middot; ".join(
                f"<code>{html.escape(str(k))}={html.escape(str(v))}</code>"
                for k, v in fps_p.items()
            )
            grp_rows.append(
                f'<tr class="unit-row cat-row cat-{ucat}" data-category="{ucat}" '
                f'data-stage="{st_l}">'
                f'<td><code>{html.escape(str(u["unit"]), quote=False)}</code> {stat_pill}</td>'
                f'<td><code>{html.escape(str(u["binary"]), quote=False)}</code></td>'
                f"<td>{render_cat_badge(ucat)}</td>"
                f'<td>{html.escape(str(u["stage"]), quote=False)}</td>'
                f'<td>{html.escape(str(u["rate"]), quote=False)}</td>'
                f'<td>{html.escape(str(u["backend"]), quote=False)}</td>'
                f'<td style="text-align:right;">{cpu_str}</td>'
                f'<td style="text-align:right;">{lat_str}</td>'
                f'<td class="wrap-cell">{html.escape(str(u["role"]), quote=False)}</td>'
                "</tr>"
                f'<tr class="detail-row cat-detail-row cat-{ucat} hidden" '
                f'data-category="{ucat}"><td colspan="9">'
                f'<strong>Inputs:</strong> <code>{html.escape(str(u["inputs"]))}</code> &rarr; '
                f'<strong>Outputs:</strong> <code>{html.escape(str(u["outputs"]))}</code><br>'
                f"<strong>FPS Params:</strong> {fps_str}</td></tr>"
            )
        cu_tbodies.append(
            f'<tbody class="cat-tbody cat-{ucat}" data-category="{ucat}">'
            f'{grp_hdr}{"".join(grp_rows)}</tbody>'
        )

    cu_mermaid = (
        '<div class="mermaid-wrap">\n<pre class="mermaid">\n'
        "flowchart LR\n"
        '    AT["csim_atmturb"]:::cat_simulation --> '
        'HT["csim_htsim Bench"]:::cat_simulation\n'
        '    HT --> ACQ["acquWFS-N<br/>aolN_imWFS0 / imWFS2"]:::cat_loop_operation\n'
        '    ZPO["zpo-2 (Stage 2)<br/>aol2_wfszpo"]:::cat_loop_operation -.-> ACQ\n'
        '    ACQ --> W2M["pywfsfft-N / wfs2cmodeval-N<br/>aolN_modevalWFS"]:::cat_loop_operation\n'
        '    W2M --> MFILT["mfilt-N<br/>aolN_modevalDM + OL"]:::cat_loop_operation\n'
        '    MFILT --> M2D["mvalC2dm-N<br/>aolN_dmC"]:::cat_loop_operation --> '
        'DMC["DMch2disp-0N<br/>dm0Ndisp"]:::cat_loop_operation --> '
        'PS["dmpreshaper-01<br/>dm01shaped"]:::cat_loop_operation --> HT\n'
        '    ACQ -. "Hresp / mlat" .-> '
        'CAL["Calib: mlat / measlinresp<br/>mkdmmodes / pywfsfftcal / compstrCM"]:::cat_calibration '
        '-. "CM / PFmat" .-> MFILT\n'
        + (
            '    MFILT -.-> MK["mkARPF / mkEOFPF"]:::cat_calibration -.-> '
            'APP["applyARPF / applyEOFPF"]:::cat_loop_operation -.-> '
            'SL["selflearn-N"]:::cat_loop_operation -.-> MFILT\n'
            '    ACQ -.-> WL["wl-1 (windlayers)"]:::cat_analysis -.-> MK\n'
            if pc_on
            else '    ACQ -.-> WL["wl-1 (windlayers)"]:::cat_analysis\n'
        )
        + '    MFILT -.-> MOPT["modalopt-N"]:::cat_loop_operation -.-> MFILT\n'
        + '    MFILT -.-> CMOD["cmodes-N"]:::cat_loop_operation -.-> MFILT\n'
        + '    ACQ -.-> PET["petal-1 + vis_tt-2"]:::cat_loop_operation -.-> DMC\n'
        + '    ACQ -.-> PTLM["pyrwfstlm-N"]:::cat_analysis\n'
        + '    W2M -.-> STATS["Analysis: mctrlstats-N<br/>&amp; tlog FITS"]:::cat_analysis\n'
        + "    HT -.-> STATS\n"
        + f"{mermaid_cat_classdefs()}\n</pre>\n</div>\n"
    )
    cu_html = (
        '<h2 id="cacao-compute-units">3. CACAO &amp; Simulator Compute Units + SHM Wiring</h2>\n'
        f"{cu_mermaid}"
        f"{render_category_legend_html(compact=True)}"
        "<p>Select one or more category pills below (multi-select) or click any unit row to "
        "inspect its exact input/output SHM streams and <code>milk-fps-set</code> parameters:</p>\n"
        f'<div class="toolbar">{cu_pills}'
        '<input type="search" id="cu-search" class="search-input" '
        'placeholder="Search unit, binary, or SHM stream..."></div>\n'
        '<div class="table-wrap" data-sortable="1"><table id="compute-units-table"><thead><tr>'
        "<th>FPS Unit</th><th>Binary</th><th>Category</th><th>Stage</th><th>Rate</th>"
        '<th>Backend</th><th style="text-align:right;">CL CPU%</th>'
        '<th style="text-align:right;">p50 / p99</th>'
        "<th>Role (click row for SHM &amp; params)</th>"
        f'</tr></thead>{"".join(cu_tbodies)}</table></div>'
        '<div id="cu-empty-msg" class="cat-empty-note hidden">'
        "No compute units match the selected categories or search query.</div>"
    )

    checklist_html = render_deployment_checklist_section(defaults, pc_on=pc_on, c2d_on=c2d_on)
    adapt_html = render_real_hardware_section()
    repro_block = repro_html or (
        '<h2 id="reproducibility-github-provenance">Reproducibility &amp; GitHub Provenance</h2>'
        '<p>See the <a href="../stack/index.html#reproduce-results">Stack &amp; Reproduction Guide</a> '
        "and repository table for full source build instructions.</p>"
    )

    run_by_slug: dict[str, dict[str, object]] = hierarchy.get("run_by_slug") or {}  # type: ignore[assignment]
    cur_meta = run_by_slug.get(slug) if isinstance(run_by_slug.get(slug), dict) else {"slug": slug}
    preset_callout = ""
    if is_default_simulation_meta(cur_meta):
        preset_callout = (
            '<blockquote class="callout default-sim-callout"><p>'
            "<strong>Maintained Standard Preset (<code>DEFAULT</code>):</strong> "
            f"Run directly with <code>{html.escape(DEFAULT_RUN_COMMAND, quote=False)}</code> "
            "(any additional CLI flag overrides preset defaults).</p></blockquote>"
        )
    elif is_default_f_simulation_meta(cur_meta):
        preset_callout = (
            '<blockquote class="callout default-f-sim-callout"><p>'
            "<strong>Maintained Standard Preset (<code>DEFAULT-F</code>):</strong> "
            f"Run directly with <code>{html.escape(DEFAULT_F_RUN_COMMAND, quote=False)}</code> "
            "(2-stage nonlinear Fourier PyWFS reconstructor <code>Cal-FFT-GN</code> + Block-EOF "
            "+ petaling; any additional CLI flag overrides preset defaults).</p></blockquote>"
        )
    elif is_stage1_simulation_meta(cur_meta):
        preset_callout = (
            '<blockquote class="callout stage1-sim-callout"><p>'
            "<strong>Maintained Standard Preset (<code>STAGE1</code>):</strong> "
            f"Run directly with <code>{html.escape(STAGE1_RUN_COMMAND, quote=False)}</code> "
            "(Stage 1 AO3k only, Stage 2/3 open; any CLI flag overrides preset defaults)."
            "</p></blockquote>"
        )

    turb_banner = render_sim_turbulence_card(
        turb_profile,
        rel_root="..",
        compact=True,
    )
    raw_body = "\n\n".join(
        p
        for p in (
            f"<h1>{html.escape(title, quote=False)} &middot; How to Run It</h1>",
            preset_callout,
            turb_banner,
            render_category_legend_html(compact=False),
            customizer_html,
            cacaosim_html,
            cu_html,
            checklist_html,
            adapt_html,
            repro_block,
        )
        if p
    )
    toc = extract_toc_html(raw_body)
    if toc:
        h1_end = raw_body.find("</h1>") + 5
        raw_body = raw_body[:h1_end] + "\n\n" + toc + "\n\n" + raw_body[h1_end:]
    toc_items = extract_toc_items(raw_body)

    return render_sim_page_shell(
        title=f"{title} — How to Run It",
        slug=slug,
        domain_id=domain_id,
        hierarchy=hierarchy,
        active_tab="how_to_run",
        has_compute_report=has_compute_report,
        has_pyrwfs_report=has_pyrwfs_report,
        has_eof_report=has_eof_report,
        has_modalwhite_report=has_modalwhite_report,
        has_modalbudget_report=has_modalbudget_report,
        body_html=raw_body,
        toc_items=toc_items,
        page_scripts=("how_to_run.js",),
        has_mermaid=True,
        updated_utc=updated_utc,
    )
