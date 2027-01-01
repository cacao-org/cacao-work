#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Row formatting and filter-panel helpers for the Simulation Matrix table."""

from __future__ import annotations

import html
import re

from ..extractors.common import (
    is_default_bright_simulation_meta,
    is_default_bright_slow_simulation_meta,
    is_default_f_simulation_meta,
    is_default_faint_simulation_meta,
    is_default_simulation_meta,
    is_default_slow_simulation_meta,
    is_stage1_simulation_meta,
)
from ..extractors.params import TRACKED_PARAMS
from .fragments import (
    render_domain_badge,
    render_standard_sim_badge,
)


def format_param_pill(
    key: str,
    label: str,
    val: str,
    is_diff: bool,
    cmp_d: dict[str, object] | None,
) -> str:
    """Format a single parameter key=value pill for the Simulation table."""
    lbl_esc = html.escape(label, quote=False)
    val_esc = html.escape(val, quote=False)
    cls = "param-pill param-pill-diff" if is_diff else "param-pill"

    if key == "control_law":
        v_html = f"<strong>{val_esc}</strong>" if val.startswith("PSOL ") else val_esc
        return f'<span class="{cls}">{lbl_esc}: {v_html}</span>'
    if key == "wfs_recon":
        v_html = f"<strong>{val_esc}</strong>" if "Fourier" in val else val_esc
        return f'<span class="{cls}">{lbl_esc}: {v_html}</span>'
    if key == "stage2":
        if val == "OPEN":
            v_html = "<strong>OPEN</strong> (<code>--no-stage2</code>)"
        else:
            v_html = "<strong>CLOSED</strong>" if is_diff else val_esc
        return f'<span class="{cls}">{lbl_esc}: {v_html}</span>'
    if key == "llowfs":
        if val == "CLOSED":
            dm3 = float((cmp_d or {}).get("dm3_rms_nm") or 0.0)
            extra = f" (<code>{dm3:.1f} nm</code>)" if dm3 > 0.0 else ""
            v_html = f"<strong>CLOSED</strong>{extra}"
        else:
            v_html = "OPEN (<code>--no-lowfs</code>)"
        return f'<span class="{cls}">{lbl_esc}: {v_html}</span>'
    if key == "calib_2wfs1dm":
        if val.startswith("ON"):
            rest = val[2:].strip()
            extra = f" <code>{html.escape(rest, quote=False)}</code>" if rest else ""
            v_html = f"<strong>ON</strong>{extra}"
        else:
            v_html = val_esc
        return f'<span class="{cls}">{lbl_esc}: {v_html}</span>'

    v_html = f"<strong><code>{val_esc}</code></strong>" if is_diff else f"<code>{val_esc}</code>"
    return f'<span class="{cls}">{lbl_esc}: {v_html}</span>'


def sim_filter_attrs(
    meta: dict[str, object],
    pd: dict[str, str],
    domain_id: str,
) -> dict[str, str]:
    """Return structured category filter attributes for a simulation row."""
    cmp_d = meta.get("comparison") if isinstance(meta.get("comparison"), dict) else {}
    ctrl_law = pd.get("control_law", "")
    if "Block-EOF" in ctrl_law or str(cmp_d.get("pf_mode", "")).lower() == "eof":
        ctrl = "eof"
    elif ctrl_law.startswith("PSOL ") or cmp_d.get("predictive_enabled"):
        ctrl = "ar"
    else:
        ctrl = "integrator"

    if pd.get("llowfs") == "OPEN" or cmp_d.get("llowfs_closed") is False:
        llowfs = "off"
    elif pd.get("llowfs") == "CLOSED" or cmp_d.get("llowfs_closed") is True:
        llowfs = "on"
    else:
        llowfs = "unknown"

    c2d_on = (
        pd.get("calib_2wfs1dm", "").startswith("ON")
        or bool(cmp_d.get("calib_2wfs1dm_enabled"))
    )
    return {
        "domain": domain_id,
        "ctrl": ctrl,
        "llowfs": llowfs,
        "calib2wfs": "on" if c2d_on else "off",
    }


def render_tristate_toggle(
    key: str,
    on_cnt: int,
    off_cnt: int,
    on_tip: str,
    off_tip: str,
) -> str:
    """Render an Any / On / Off tri-state segmented toggle group."""
    return (
        f'<div class="tristate" role="group" data-sim-tri="{html.escape(key, quote=True)}">'
        '<button type="button" class="tristate-btn active" data-val="any" '
        'aria-pressed="true">Any</button>'
        f'<button type="button" class="tristate-btn" data-val="on" aria-pressed="false" '
        f'title="{html.escape(on_tip, quote=True)}">On ({on_cnt})</button>'
        f'<button type="button" class="tristate-btn" data-val="off" aria-pressed="false" '
        f'title="{html.escape(off_tip, quote=True)}">Off ({off_cnt})</button>'
        "</div>"
    )


def build_sim_table_headers(cols: dict[str, bool]) -> list[str]:
    """Return ordered <th> cells for active comparison columns."""
    hdr_cells = [
        '<th data-nosort="1" style="text-align: center;">Cmp</th>',
        '<th style="text-align: left;">Simulation &amp; Sub-Pages</th>',
        '<th class="sort-desc" style="text-align: left;">Sim Date (UTC)</th>',
        '<th style="text-align: left;">Domain</th>',
        '<th style="text-align: left;">Changed Parameters</th>',
    ]
    if cols["s1wfe"]:
        hdr_cells.append('<th style="text-align: right;">Post-AO3k WFE</th>')
    if cols["wfe"]:
        hdr_cells.append('<th style="text-align: right;">Post-SCExAO WFE</th>')
    if cols["vsr"]:
        hdr_cells.append('<th style="text-align: right;">Vis 0.75 um SR</th>')
    if cols["nsr"]:
        hdr_cells.append('<th style="text-align: right;">H 1.65 um SR</th>')
    if cols["coro"]:
        hdr_cells.extend(
            [
                '<th style="text-align: right;">Coro Leakage</th>',
                '<th style="text-align: right;">Planet 3-10 l/D</th>',
                '<th style="text-align: right;">5-sig @ 5 l/D</th>',
            ]
        )
    if cols.get("selfrm"):
        hdr_cells.append('<th style="text-align: right;">selfRM g<sub>opt</sub> (S1/S2)</th>')
    if cols["c2d"]:
        hdr_cells.append('<th style="text-align: right;">2-WFS/1-DM Calib</th>')
    hdr_cells.append('<th style="text-align: left;">Tech Reports</th>')
    return hdr_cells


def _render_turb_pill(
    turb_profile: object,
    base: str,
) -> str:
    """Format a clickable Turbulence & Perturbation Model status pill for a simulation row."""
    if not isinstance(turb_profile, dict) or not turb_profile:
        return ""
    is_def = bool(turb_profile.get("matches_default"))
    badge = str(turb_profile.get("compact_badge") or "Default model")
    summary = str(turb_profile.get("summary_label") or badge)
    cls = "param-pill" if is_def else "param-pill param-pill-diff"
    b_esc = html.escape(badge, quote=False)
    t_esc = html.escape(f"Turbulence & Perturbation Model: {summary}", quote=True)
    v_html = f"<code>{b_esc}</code>" if is_def else f"<strong><code>{b_esc}</code></strong>"
    return (
        f'<a class="{cls}" href="{base}/turbulence/index.html" title="{t_esc}">'
        f"Turb: {v_html}</a>"
    )


def _render_param_cell(
    is_baseline: bool,
    n_runs: int,
    pd: dict[str, str],
    c: dict[str, object],
    changed_specs: list[tuple[str, str]],
    ref_vals: dict[str, str],
    compact_diff_only: bool,
    *,
    turb_profile: object = None,
    base: str = "..",
    is_default_sim: bool = False,
    is_default_bright_sim: bool = False,
    is_default_slow_sim: bool = False,
    is_default_bright_slow_sim: bool = False,
    is_default_faint_sim: bool = False,
    is_default_f_sim: bool = False,
    is_stage1_sim: bool = False,
    has_default_sim: bool = False,
) -> str:
    """Format the Changed Parameters cell HTML for one simulation row."""
    turb_pill = _render_turb_pill(turb_profile, base)

    def _std_pill_html() -> str:
        if is_default_sim:
            return '<span class="param-pill param-pill-default">&#9733; DEFAULT Standard</span>'
        if is_default_bright_sim:
            return '<span class="param-pill param-pill-default-f">&#9733; DEFAULT-BRIGHT</span>'
        if is_default_slow_sim:
            return '<span class="param-pill param-pill-stage1">&#9733; DEFAULT-SLOW</span>'
        if is_default_bright_slow_sim:
            return (
                '<span class="param-pill param-pill-default-f">&#9733; DEFAULT-BRIGHT-SLOW</span>'
            )
        if is_default_faint_sim:
            return '<span class="param-pill param-pill-stage1">&#9733; DEFAULT-FAINT</span>'
        if is_default_f_sim:
            return '<span class="param-pill param-pill-default-f">&#9733; DEFAULT-F Fourier</span>'
        if is_stage1_sim:
            return '<span class="param-pill param-pill-stage1">&#9733; STAGE 1 Standard</span>'
        return ""

    std_pill = _std_pill_html()
    if n_runs == 1:
        pills_out: list[str] = []
        if std_pill:
            pills_out.append(std_pill)
        pills_out.extend(
            format_param_pill(k, lbl, pd[k], False, c)
            for k, lbl in TRACKED_PARAMS[:5]
            if k in pd
        )
        if turb_pill:
            pills_out.append(turb_pill)
        return (
            f'<div class="param-list">{"".join(pills_out)}</div>'
            if pills_out
            else '<span class="muted">&mdash;</span>'
        )
    if not changed_specs:
        if std_pill:
            pills_eq = [std_pill]
            if turb_pill:
                pills_eq.append(turb_pill)
            return f'<div class="param-list">{"".join(pills_eq)}</div>'
        if turb_pill:
            return f'<div class="param-list">{turb_pill}</div>'
        return '<span class="muted">Identical parameters</span>'

    pills_out = []
    if is_default_sim and is_baseline:
        pills_out.append(std_pill)
    elif std_pill and not is_default_sim:
        pills_out.append(std_pill)
    elif compact_diff_only and is_baseline:
        pills_out.append('<span class="param-pill param-pill-base">Baseline</span>')
    for pkey, plabel in changed_specs:
        if pkey not in pd:
            continue
        val = pd[pkey]
        is_diff = val != ref_vals.get(pkey)
        if compact_diff_only and not is_baseline and not is_diff:
            continue
        pills_out.append(format_param_pill(pkey, plabel, val, is_diff, c))
    if not pills_out:
        same_lbl = "Same as DEFAULT" if has_default_sim else "Same as baseline"
        pills_out.append(f'<span class="param-pill param-pill-base">{same_lbl}</span>')
    if turb_pill:
        pills_out.append(turb_pill)
    return f'<div class="param-list">{"".join(pills_out)}</div>'


def build_sim_table_row(
    is_baseline: bool,
    n_runs: int,
    m: dict[str, object],
    pd: dict[str, str],
    rdom: str,
    base: str,
    cols: dict[str, bool],
    changed_specs: list[tuple[str, str]],
    ref_vals: dict[str, str],
    compact_diff_only: bool,
    domain_map: dict[str, dict[str, object]],
    sim_to_techs: dict[str, list[dict[str, object]]],
    cross_set: set[str],
    *,
    has_default_sim: bool = False,
) -> tuple[str, dict[str, str], dict[str, object]]:
    """Build one <tr> HTML string, its filter attributes, and compare payload."""
    mslug = str(m.get("slug", ""))
    mslug_esc = html.escape(mslug, quote=True)
    mslug_lbl = html.escape(mslug, quote=False)
    is_def = is_default_simulation_meta(m)
    is_db = is_default_bright_simulation_meta(m)
    is_ds = is_default_slow_simulation_meta(m)
    is_dbs = is_default_bright_slow_simulation_meta(m)
    is_df = is_default_faint_simulation_meta(m)
    is_deff = is_default_f_simulation_meta(m)
    is_s1 = is_stage1_simulation_meta(m)
    c = m.get("comparison") if isinstance(m.get("comparison"), dict) else {}
    rt_s = m.get("runtime") if isinstance(m.get("runtime"), dict) else {}
    tp = m.get("turbulence_profile") if isinstance(m.get("turbulence_profile"), dict) else {}
    f_attrs = sim_filter_attrs(m, pd, rdom)
    cmp_payload: dict[str, object] = {
        k: c.get(k)
        for k in (
            "stg1_wfe_nm",
            "wfe_nm",
            "vis_sr_pct",
            "nir_sr_pct",
            "coro_leak_pct",
            "planet_contrast_3_10ld",
            "speckle_5sig_5ld",
            "selfrm_stg1_gopt",
            "selfrm_stg2_gopt",
            "selfrm_stg3_gopt",
            "selfrm_stg1_offrms",
            "selfrm_stg2_offrms",
        )
        if c.get(k) is not None
    }
    if rt_s.get("wall_duration_s") is not None:
        cmp_payload["wall_duration_s"] = rt_s["wall_duration_s"]
    if rt_s.get("gpu_sm_pct") is not None:
        cmp_payload["gpu_sm_pct"] = rt_s["gpu_sm_pct"]
    see_raw = tp.get("seeing_arcsec") if isinstance(tp.get("seeing_arcsec"), (int, float)) else None
    if see_raw is None and pd.get("seeing"):
        sm = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(pd["seeing"]))
        if sm:
            try:
                see_raw = float(sm.group(1))
            except ValueError:
                see_raw = None
    if see_raw is not None:
        cmp_payload["seeing"] = round(float(see_raw), 3)
    cmp_payload["domain"] = rdom
    cmp_payload["ctrl"] = f_attrs["ctrl"]
    cmp_payload["rel_root"] = base
    cmp_payload["params"] = dict(pd)
    if isinstance(m.get("staged_figures"), list) and m["staged_figures"]:
        cmp_payload["figures"] = list(m["staged_figures"])
    if is_def:
        cmp_payload["is_default"] = True
    elif is_db:
        cmp_payload["is_default_bright"] = True
    elif is_ds:
        cmp_payload["is_default_slow"] = True
    elif is_dbs:
        cmp_payload["is_default_bright_slow"] = True
    elif is_df:
        cmp_payload["is_default_faint"] = True
    elif is_deff:
        cmp_payload["is_default_f"] = True
    elif is_s1:
        cmp_payload["is_stage1"] = True
    has_cmp = bool(m.get("has_compute_report", False))
    badges = m.get("badges") if isinstance(m.get("badges"), list) else []
    ctrl_pills = [str(b) for b in badges if "PSOL" in str(b) or "CALIB" in str(b)]
    std_b = render_standard_sim_badge(m)
    badge_line = f"{std_b} " if std_b else ""
    badge_line += "".join(
        f'<span class="metric-pill metric-pill-accent">{html.escape(p)}</span> '
        for p in ctrl_pills
    )
    if mslug in cross_set:
        badge_line += '<span class="metric-pill">Cross-ref</span> '
    rt_lbl = "Runtime" if has_cmp else "Runtime (N/A)"
    eof_link = (
        f'<a href="{base}/{mslug_esc}/eof.html">EOF</a>'
        if m.get("has_eof_report")
        else ""
    )
    pyrwfs_link = (
        f'<a href="{base}/{mslug_esc}/pyrwfs.html">PyWFS</a>'
        if m.get("has_pyrwfs_report")
        else ""
    )
    mw_link = (
        f'<a href="{base}/{mslug_esc}/modalwhite.html">Whiteness</a>'
        if m.get("has_modalwhite_report")
        else ""
    )
    mb_link = (
        f'<a href="{base}/{mslug_esc}/modalbudget.html">Budget</a>'
        if m.get("has_modalbudget_report")
        else ""
    )
    sub_links = (
        '<div class="sublinks-row">'
        f'<a href="{base}/{mslug_esc}/index.html">Overview</a>'
        f'<a href="{base}/{mslug_esc}/config.html">Config</a>'
        f'<a href="{base}/{mslug_esc}/optical.html">Optical</a>'
        f"{eof_link}"
        f"{pyrwfs_link}"
        f"{mw_link}"
        f"{mb_link}"
        f'<a href="{base}/{mslug_esc}/runtime.html">{rt_lbl}</a>'
        f'<a href="{base}/{mslug_esc}/how_to_run.html">How to Run</a>'
        "</div>"
    )
    param_cell_html = _render_param_cell(
        is_baseline,
        n_runs,
        pd,
        c,
        changed_specs,
        ref_vals,
        compact_diff_only,
        turb_profile=m.get("turbulence_profile"),
        base=base,
        is_default_sim=is_def,
        is_default_bright_sim=is_db,
        is_default_slow_sim=is_ds,
        is_default_bright_slow_sim=is_dbs,
        is_default_faint_sim=is_df,
        is_default_f_sim=is_deff,
        is_stage1_sim=is_s1,
        has_default_sim=has_default_sim,
    )

    sim_utc = str(m.get("simulation_utc") or "")
    sim_iso = str(m.get("simulation_iso") or "")
    sim_sort = sim_iso or sim_utc
    sim_disp = sim_utc[:-4] if sim_utc.endswith(" UTC") else sim_utc
    date_cell = (
        f'<td data-sort-val="{html.escape(sim_sort, quote=True)}" '
        f'title="{html.escape(sim_sort, quote=True)}">'
        f'<code>{html.escape(sim_disp, quote=False)}</code></td>'
        if sim_disp
        else '<td data-sort-val=""><span class="muted">&mdash;</span></td>'
    )

    row_cells = [
        f'<td style="text-align:center;">'
        f'<input type="checkbox" class="sim-cmp-cb" value="{mslug_esc}" '
        f'aria-label="Compare {mslug_esc}"></td>',
        f'<td>{badge_line}<a href="{base}/{mslug_esc}/index.html">'
        f'<strong><code>{mslug_lbl}</code></strong></a>{sub_links}</td>',
        date_cell,
        f"<td>{render_domain_badge(rdom, domain_map, rel_root=base)}</td>",
        f'<td class="param-cell">{param_cell_html}</td>',
    ]
    def _m_td(mkey: str, raw_val: object, formatted_html: str) -> str:
        if raw_val is None:
            return f'<td style="text-align: right;" data-metric="{mkey}">&mdash;</td>'
        return (
            f'<td style="text-align: right;" data-metric="{mkey}" '
            f'data-val="{float(raw_val)}" data-sort-val="{float(raw_val)}">'
            f"{formatted_html}</td>"
        )

    if cols["s1wfe"]:
        v = c.get("stg1_wfe_nm")
        row_cells.append(_m_td("stg1_wfe_nm", v, f"<code>{float(v):.1f} nm</code>" if v is not None else ""))
    if cols["wfe"]:
        v = c.get("wfe_nm")
        row_cells.append(_m_td("wfe_nm", v, f"<code>{float(v):.1f} nm</code>" if v is not None else ""))
    if cols["vsr"]:
        v = c.get("vis_sr_pct")
        row_cells.append(_m_td("vis_sr_pct", v, f"<code>{float(v):.1f}%</code>" if v is not None else ""))
    if cols["nsr"]:
        v = c.get("nir_sr_pct")
        row_cells.append(_m_td("nir_sr_pct", v, f"<strong><code>{float(v):.1f}%</code></strong>" if v is not None else ""))
    if cols["coro"]:
        vl = c.get("coro_leak_pct")
        vp = c.get("planet_contrast_3_10ld")
        vs = c.get("speckle_5sig_5ld")
        row_cells.extend(
            [
                _m_td("coro_leak_pct", vl, f"<code>{float(vl):.2f}%</code>" if vl is not None else ""),
                _m_td("planet_contrast_3_10ld", vp, f"<code>{float(vp):.2e}</code>" if vp is not None else ""),
                _m_td("speckle_5sig_5ld", vs, f"<code>{float(vs):.2e}</code>" if vs is not None else ""),
            ]
        )
    if cols.get("selfrm"):
        g1 = c.get("selfrm_stg1_gopt")
        g2 = c.get("selfrm_stg2_gopt")
        if g1 is not None and g2 is not None:
            srm_disp = f'<code>{float(g1):.2f}</code> / <code>{float(g2):.2f}</code>'
            row_cells.append(
                f'<td style="text-align: right;" data-sort-val="{float(g1)}" '
                f'title="Stage 1 / Stage 2 on-sky selfRM optical gain ratio">'
                f'<a href="{base}/{mslug_esc}/optical.html#selfrm-analysis">{srm_disp}</a></td>'
            )
        elif g1 is not None:
            row_cells.append(
                f'<td style="text-align: right;" data-sort-val="{float(g1)}">'
                f'<a href="{base}/{mslug_esc}/optical.html#selfrm-analysis">'
                f'<code>{float(g1):.2f}</code></a></td>'
            )
        elif g2 is not None:
            row_cells.append(
                f'<td style="text-align: right;" data-sort-val="{float(g2)}">'
                f'<a href="{base}/{mslug_esc}/optical.html#selfrm-analysis">'
                f'<code>&mdash; / {float(g2):.2f}</code></a></td>'
            )
        else:
            row_cells.append('<td style="text-align: right;">&mdash;</td>')
    if cols["c2d"]:
        if c.get("calib_2wfs1dm_enabled"):
            c2d_parts: list[str] = []
            if c.get("calib_2wfs1dm_mdb_diag") is not None:
                mdb_s = f'<code>Mdb={float(c["calib_2wfs1dm_mdb_diag"]):.2f}</code>'
                if c.get("calib_2wfs1dm_selfrm_err_pct") is not None:
                    mdb_s += f' ({float(c["calib_2wfs1dm_selfrm_err_pct"]):.1f}% selfRM)'
                c2d_parts.append(mdb_s)
            if c.get("calib_2wfs1dm_r2_a") is not None:
                c2d_parts.append(f'<code>R&sup2;_A={float(c["calib_2wfs1dm_r2_a"]):.2f}</code>')
            c2d_cell = ", ".join(c2d_parts) if c2d_parts else "<strong>ON</strong>"
        else:
            c2d_cell = "&mdash;"
        row_cells.append(f'<td style="text-align: right;">{c2d_cell}</td>')

    t_refs = sim_to_techs.get(mslug, [])
    t_cell = (
        '<div class="param-list">'
        + "".join(
            f'<a class="param-pill" href="{base}/{html.escape(str(tm["slug"]), quote=True)}/index.html">'
            f'{html.escape(str(tm.get("nav_label") or tm.get("title") or tm["slug"]), quote=False)}</a>'
            for tm in t_refs
        )
        + "</div>"
        if t_refs
        else '<span class="muted">&mdash;</span>'
    )
    row_cells.append(f'<td class="param-cell">{t_cell}</td>')
    if is_def:
        def_attrs = ' class="sim-row-default" data-pinned-top="1" data-default-sim="1"'
    elif is_db:
        def_attrs = ' class="sim-row-default-f" data-pinned-top="1" data-default-bright-sim="1"'
    elif is_ds:
        def_attrs = ' class="sim-row-stage1" data-pinned-top="1" data-default-slow-sim="1"'
    elif is_dbs:
        def_attrs = (
            ' class="sim-row-default-f" data-pinned-top="1" data-default-bright-slow-sim="1"'
        )
    elif is_df:
        def_attrs = ' class="sim-row-stage1" data-pinned-top="1" data-default-faint-sim="1"'
    elif is_deff:
        def_attrs = ' class="sim-row-default-f" data-pinned-top="1" data-default-f-sim="1"'
    elif is_s1:
        def_attrs = ' class="sim-row-stage1" data-pinned-top="1" data-stage1-sim="1"'
    else:
        def_attrs = ""
    tr_html = (
        f'<tr{def_attrs} data-slug="{mslug_esc}" data-domain="{html.escape(rdom, quote=True)}" '
        f'data-ctrl="{f_attrs["ctrl"]}" '
        f'data-llowfs="{f_attrs["llowfs"]}" '
        f'data-calib2wfs="{f_attrs["calib2wfs"]}">'
        f'{"".join(row_cells)}</tr>'
    )
    return tr_html, f_attrs, cmp_payload


def render_filter_panel(
    *,
    n_runs: int,
    show_domain_filter: bool,
    domains: list[dict[str, object]],
    dom_counts: dict[str, int],
    ctrl_counts: dict[str, int],
    llowfs_counts: dict[str, int],
    c2d_counts: dict[str, int],
    run_slugs: list[str] | None = None,
    has_default: bool = True,
    has_default_f: bool = False,
    has_stage1: bool = False,
) -> str:
    """Render the interactive multi-facet simulation filter & comparison bar."""
    slugs_list = run_slugs or []
    ar_matches = sum(
        1 for s in slugs_list if re.search(r"(_lowfs_closed|_predictive_ar(4|8|16|32|64))$", s)
    )
    eof_matches = sum(
        1 for s in slugs_list if re.search(r"(ar16_w14s|ar16_matched_w14s|eof64_p8|eof128_p8)$", s)
    )
    preset_btns = [
        '<button type="button" class="btn-sm" data-cmp-preset="all">Compare All</button>',
        '<button type="button" class="btn-sm" id="sim-open-scatter">2D Scatter</button>',
    ]
    if ar_matches >= 2:
        preset_btns.append(
            '<button type="button" class="btn-sm" data-cmp-preset="ar-sweep">AR Sweep</button>'
        )
    if eof_matches >= 2:
        preset_btns.append(
            '<button type="button" class="btn-sm" data-cmp-preset="eof-vs-ar">EOF vs AR</button>'
        )
    preset_btns.append(
        '<button type="button" class="btn-sm" data-cmp-preset="clear">Clear Selection</button>'
    )
    preset_btns_html = "".join(preset_btns)
    domain_box = ""
    if show_domain_filter:
        dom_btns = "".join(
            f'<button type="button" class="chip-btn active" '
            f'data-sim-domain="{html.escape(str(d["id"]), quote=True)}" aria-pressed="true">'
            f'{html.escape(str(d["short_title"]), quote=False)} '
            f'({dom_counts.get(str(d["id"]), 0)})</button>'
            for d in domains
        )
        domain_box = (
            '<div class="filter-cat-box cat-simulation">'
            '<div class="filter-cat-title"><span class="cat-dot"></span>'
            "Research Domain</div>"
            f'<div class="toolbar-group">{dom_btns}</div></div>\n'
        )

    ctrl_pills_html = "".join(
        f'<button type="button" class="chip-btn cat-pill cat-loop_operation active" '
        f'data-sim-ctrl="{ck}" aria-pressed="true">'
        f'<span class="cat-dot"></span>{clbl} ({ctrl_counts[ck]})</button>'
        for ck, clbl in (("integrator", "Integrator"), ("ar", "PSOL AR"), ("eof", "Block-EOF"))
    )
    llowfs_tri_html = render_tristate_toggle(
        "llowfs",
        llowfs_counts["on"],
        llowfs_counts["off"],
        "Closed-loop Stage-3 LLOWFS",
        "Open-loop Stage-3 LLOWFS (--no-lowfs)",
    )
    c2d_tri_html = render_tristate_toggle(
        "calib2wfs",
        c2d_counts["on"],
        c2d_counts["off"],
        "2-WFS/1-DM telemetry calibration enabled",
        "2-WFS/1-DM telemetry calibration disabled",
    )

    delta_btns = [
        '<button type="button" class="tristate-btn active" data-delta-mode="abs" '
        'aria-pressed="true">Absolute</button>'
    ]
    if has_default:
        delta_btns.append(
            '<button type="button" class="tristate-btn" data-delta-mode="default" '
            'aria-pressed="false">&Delta; vs DEFAULT</button>'
        )
    if has_default_f:
        delta_btns.append(
            '<button type="button" class="tristate-btn" data-delta-mode="default_f" '
            'aria-pressed="false">&Delta; vs DEFAULT-F</button>'
        )
    if has_stage1:
        delta_btns.append(
            '<button type="button" class="tristate-btn" data-delta-mode="stage1" '
            'aria-pressed="false">&Delta; vs STAGE 1</button>'
        )

    return (
        '<div class="sim-filter-panel">\n'
        '<div class="filter-categories">\n'
        f"{domain_box}"
        '<div class="filter-cat-box cat-loop_operation">'
        '<div class="filter-cat-title"><span class="cat-dot"></span>'
        "Loop Operation &middot; Control Law</div>"
        f'<div class="toolbar-group">{ctrl_pills_html}</div></div>\n'
        '<div class="filter-cat-box cat-loop_operation">'
        '<div class="filter-cat-title"><span class="cat-dot"></span>'
        "Loop Operation &middot; Stage-3 LLOWFS</div>"
        f"{llowfs_tri_html}</div>\n"
        '<div class="filter-cat-box cat-calibration">'
        '<div class="filter-cat-title"><span class="cat-dot"></span>'
        "Calibration &middot; 2-WFS/1-DM</div>"
        f"{c2d_tri_html}</div>\n"
        "</div>\n"
        '<div class="filter-actions-row">\n'
        '<div class="toolbar-group">'
        '<span class="filter-inline-label">Compare:</span>'
        f"{preset_btns_html}"
        '<span class="opt-ctrl-sep"></span>'
        '<span class="filter-inline-label">Values:</span>'
        '<div class="tristate" role="group" id="sim-delta-grp" aria-label="Metric display mode">'
        f'{"".join(delta_btns)}'
        "</div>"
        "</div>\n"
        '<div class="toolbar-group">'
        '<input type="search" id="sim-search" class="search-input" '
        'placeholder="Filter simulations...">'
        '<button type="button" class="btn-sm" id="sim-filter-reset">Reset Filters</button>'
        f'<span id="sim-count" class="muted">{n_runs} / {n_runs} simulations</span>'
        "</div>\n</div>\n</div>\n"
    )
