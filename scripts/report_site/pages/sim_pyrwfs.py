#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simulation Pyramid WFS Telemetry sub-page renderer (<slug>/pyrwfs.html)."""

from __future__ import annotations

import html
from pathlib import Path

from ..constants import (
    DEFAULT_BRIGHT_SIMULATION_SLUG,
    DEFAULT_BRIGHT_SLOW_SIMULATION_SLUG,
    DEFAULT_F_SIMULATION_SLUG,
    DEFAULT_FAINT_SIMULATION_SLUG,
    DEFAULT_SIMULATION_SLUG,
    DEFAULT_SLOW_SIMULATION_SLUG,
    friendly_figure_caption,
)
from ..extractors.common import human_bytes, load_json_safe
from ..markdown.parser import render_dynamic_figure_card
from ..markdown.sim_split import extract_toc_html, extract_toc_items
from .fragments import (
    kpi_card,
    render_section_badges,
    render_windlayers_animator_panel,
    safe_json_embed,
)
from .sim_shell import render_sim_page_shell


def _fmt_pct(val: object, signed: bool = False, digits: int = 2) -> str:
    if not isinstance(val, (int, float)):
        return "&mdash;"
    v = float(val) * 100.0
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}%"
    return f"<code>{fmt.format(v)}</code>"


def _fmt_num(val: object, signed: bool = False, digits: int = 3, unit: str = "") -> str:
    if not isinstance(val, (int, float)):
        return "&mdash;"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    u = f" {unit}" if unit else ""
    return f"<code>{fmt.format(float(val))}{u}</code>"


def _build_kpi_row(
    stages: dict[str, dict[str, object]],
    wl_data: dict[str, object] | None = None,
) -> str:
    cards: list[str] = []
    for skey, s_tag in (("stage1", "Stage 1 (AO3k NIR)"), ("stage2", "Stage 2 (SCExAO Vis)")):
        sd = stages.get(skey)
        if not isinstance(sd, dict):
            continue
        fl = sd.get("flux") if isinstance(sd.get("flux"), dict) else {}
        al = sd.get("alignment") if isinstance(sd.get("alignment"), dict) else {}
        xc = sd.get("crosscheck") if isinstance(sd.get("crosscheck"), dict) else {}
        fp = float(fl.get("f_pup_mean", 0.0) or 0.0) * 100.0
        df = float(fl.get("df_pup_mean", 0.0) or 0.0) * 100.0
        f0 = float(sd.get("f_pup0", 0.0) or 0.0) * 100.0
        r_s = xc.get("corr_dfpup_vs_1mS")
        r_note = f" | r(Δf,1−S)={float(r_s):+.2f}" if isinstance(r_s, (int, float)) else ""
        cards.append(
            kpi_card(
                f"{s_tag} In-Pupil Flux",
                f"{fp:.1f}%",
                f"Δf_pup {df:+.2f}% vs flat {f0:.1f}%{r_note}",
            )
        )
        max_d = max(
            float(al.get("pup_dx_max_abs", 0.0) or 0.0),
            float(al.get("pup_dy_max_abs", 0.0) or 0.0),
        )
        cmin = float(al.get("pup_corr_min", 1.0) or 1.0)
        cards.append(
            kpi_card(
                f"{s_tag} Pupil Drift",
                f"{max_d:.2f} pix",
                f"max |dx,dy| | min edge ZNCC {cmin:.3f}",
            )
        )
    for skey, s_tag in (("stage1", "Stg1"), ("stage2", "Stg2")):
        sd = stages.get(skey)
        if not isinstance(sd, dict):
            continue
        jt = sd.get("jitter") if isinstance(sd.get("jitter"), dict) else {}
        wf = sd.get("wavefront") if isinstance(sd.get("wavefront"), dict) else {}
        sc_raw = float(wf.get("scint_idx_mean", 0.0) or 0.0)
        sc_deb = wf.get("scint_debias_mean")
        sc_txt = (
            f"scint deb {float(sc_deb):.4f} (raw {sc_raw:.4f})"
            if isinstance(sc_deb, (int, float))
            else f"scint {sc_raw:.3f}"
        )
        cards.append(
            kpi_card(
                f"{s_tag} Jitter / Scint / LWE",
                f"{float(jt.get('q_tt_rms_quad', 0.0) or 0.0):.4f}",
                f"{sc_txt} | "
                f"curl {float(wf.get('curl_ratio_mean', 0.0) or 0.0):.2f} | "
                f"LWE {float(wf.get('lwe_metric_mean', 0.0) or 0.0):.3f}",
            )
        )
    if isinstance(wl_data, dict) and wl_data.get("enabled"):
        mov = [l for l in (wl_data.get("layers") or []) if isinstance(l, dict) and not l.get("is_static")]
        n_mov = int(wl_data.get("n_moving_layers", len(mov)) or 0)
        top_v = max((float(l.get("speed_mps", 0.0) or 0.0) for l in mov), default=0.0)
        max_z_km = max(
            (float(l["z_m"]) / 1000.0 for l in mov if isinstance(l.get("z_m"), (int, float))),
            default=0.0,
        )
        f_lbl = str(wl_data.get("atmturb_fresnel_label") or "")
        z_note = f" | max z {max_z_km:.1f} km" if max_z_km >= 0.5 else ""
        sw = wl_data.get("snapshot_window") if isinstance(wl_data.get("snapshot_window"), dict) else {}
        win_note = ""
        if wl_data.get("is_time_varying") and sw.get("regime_id"):
            win_note = f" ({sw['regime_id']} end window)"
            evo = wl_data.get("evolution") if isinstance(wl_data.get("evolution"), dict) else {}
            tm = evo.get("tracking_metrics") if isinstance(evo.get("tracking_metrics"), dict) else {}
            if isinstance(tm.get("bulk_dv_mean_mps"), (int, float)):
                win_note += f" | live |Δv| {float(tm['bulk_dv_mean_mps']):.2f} m/s"
        cards.append(
            kpi_card(
                "Wind Layers (mlt-windlayers)",
                f"{n_mov} moving",
                f"top {top_v:.1f} m/s{z_note}{win_note}" + (f" | {f_lbl}" if f_lbl else ""),
            )
        )
    return f'<div class="kpi-grid">{"".join(cards)}</div>' if cards else ""


def _build_explorer_panel(pyrwfs_data: dict[str, object]) -> str:
    ts_map = pyrwfs_data.get("timeseries")
    if not isinstance(ts_map, dict) or not ts_map:
        return ""
    has_both = "stage1" in ts_map and "stage2" in ts_map
    stg_btns = ""
    if has_both:
        stg_btns = (
            '<div class="toolbar-group">'
            '<button type="button" class="chip-btn active" data-pyr-stg="both">Both Stages</button>'
            '<button type="button" class="chip-btn" data-pyr-stg="stage1">Stage 1 (NIR)</button>'
            '<button type="button" class="chip-btn" data-pyr-stg="stage2">Stage 2 (Vis)</button>'
            "</div>"
        )
    tabs = (
        ("flux", "Flux Budget"),
        ("dfpup", "Δf_pup Strehl Proxy"),
        ("aniso", "Aniso & Nonlinearity"),
        ("align", "6-DOF Pupil Drift"),
        ("jitter", "Quad-Cell Jitter"),
        ("wavefront", "Scint, Curl & LWE"),
    )
    t_btns = "".join(
        f'<button type="button" class="chip-btn{" active" if i == 0 else ""}" '
        f'data-pyr-tab="{k}">{lbl}</button>'
        for i, (k, lbl) in enumerate(tabs)
    )
    embed = {"timeseries": ts_map}
    return (
        '<h2 id="interactive-pyrwfs-explorer">Interactive Pyramid WFS Telemetry Explorer '
        f'{render_section_badges(["analysis"])}</h2>\n'
        '<div class="explorer-panel">\n'
        '  <div class="toolbar" style="margin-top:0;">\n'
        f'    <div class="toolbar-group">{t_btns}</div>\n'
        f"    {stg_btns}\n"
        "  </div>\n"
        '  <div class="toolbar">\n'
        '    <div class="toolbar-group">\n'
        '      <label class="eof-pf-ctrl-label" for="pyr-smooth-sel">Smooth:'
        '<select class="select-input" id="pyr-smooth-sel">'
        '<option value="1">Raw</option>'
        '<option value="5">5 pt</option>'
        '<option value="15">15 pt</option>'
        '<option value="35">35 pt</option>'
        "</select></label>\n"
        '      <div class="tristate" role="group" id="pyr-domain-grp" aria-label="Plot domain">'
        '<button type="button" class="tristate-btn active" data-pyr-domain="time">Time</button>'
        '<button type="button" class="tristate-btn" data-pyr-domain="fft">PSD (FFT)</button>'
        "</div>\n"
        '      <button type="button" class="btn-sm hidden" id="pyr-reset-zoom">Reset Zoom</button>\n'
        '      <button type="button" class="btn-sm" id="pyr-export-png">PNG</button>\n'
        '      <button type="button" class="btn-sm" id="pyr-export-csv">CSV</button>\n'
        "    </div>\n"
        '    <span class="muted opt-zoom-hint" id="pyr-zoom-hint">'
        "Drag to zoom X &middot; Double-click to reset</span>\n"
        "  </div>\n"
        '  <div class="canvas-wrap">\n'
        '    <canvas id="pyrwfs-canvas" class="chart-canvas"></canvas>\n'
        '    <div id="pyrwfs-tooltip" class="canvas-tooltip"></div>\n'
        "  </div>\n"
        '  <div id="pyrwfs-legend" class="opt-legend"></div>\n'
        '  <script id="pyrwfs-explorer-data" type="application/json">'
        f"{safe_json_embed(embed)}</script>\n"
        "</div>"
    )


def _build_metrics_tables(stages: dict[str, dict[str, object]]) -> str:
    ordered = [
        (sk, stages[sk]) for sk in ("stage1", "stage2") if isinstance(stages.get(sk), dict)
    ]
    if not ordered:
        return ""

    flux_rows: list[str] = []
    align_rows: list[str] = []
    wf_rows: list[str] = []
    geom_blocks: list[str] = []

    for _, sd in ordered:
        lbl = html.escape(str(sd.get("label") or f"Stage {sd.get('stage')}"), quote=False)
        lam = float(sd.get("lambda_um", 0.0) or 0.0)
        mod = sd.get("mod_rad_ld")
        mod_s = f"{float(mod):g} l/D" if isinstance(mod, (int, float)) else "default"
        nfr = int(sd.get("n_frames", 0) or 0)
        rate = float(sd.get("eff_rate_hz", sd.get("rate_hz", 0.0)) or 0.0)
        fl = sd.get("flux") if isinstance(sd.get("flux"), dict) else {}
        al = sd.get("alignment") if isinstance(sd.get("alignment"), dict) else {}
        jt = sd.get("jitter") if isinstance(sd.get("jitter"), dict) else {}
        wf = sd.get("wavefront") if isinstance(sd.get("wavefront"), dict) else {}
        hl = sd.get("health") if isinstance(sd.get("health"), dict) else {}
        xc = sd.get("crosscheck") if isinstance(sd.get("crosscheck"), dict) else {}

        flux_rows.append(
            "<tr>"
            f"<td><strong>{lbl}</strong><br><span class=\"muted\">"
            f"<code>{lam:.2f} um</code>, mod <code>{html.escape(mod_s, quote=False)}</code>, "
            f"<code>{nfr}</code> fr @ <code>{rate:.0f} Hz</code></span></td>"
            f'<td style="text-align:right;">{_fmt_pct(sd.get("f_pup0"), digits=2)}</td>'
            f'<td style="text-align:right;">{_fmt_pct(fl.get("f_pup_mean"), digits=2)} '
            f'<span class="muted">&plusmn;{_fmt_pct(fl.get("f_pup_std"), digits=2)}</span></td>'
            f'<td style="text-align:right;">{_fmt_pct(fl.get("df_pup_mean"), signed=True, digits=2)}</td>'
            f'<td style="text-align:right;">{_fmt_pct(fl.get("f_diam_mean"), digits=2)}</td>'
            f'<td style="text-align:right;">{_fmt_pct(fl.get("f_bH_mean"), digits=2)} / '
            f'{_fmt_pct(fl.get("f_bV_mean"), digits=2)}</td>'
            f'<td style="text-align:right;">{_fmt_pct(fl.get("f_out_mean"), digits=2)}</td>'
            f'<td style="text-align:right;">{_fmt_num(fl.get("aniso_mean"), signed=True, digits=3)}</td>'
            f'<td style="text-align:right;">{_fmt_num(fl.get("nl_ratio_mean"), digits=3)}</td>'
            f'<td style="text-align:right;">{_fmt_num(xc.get("corr_dfpup_vs_1mS"), signed=True, digits=2)}</td>'
            "</tr>"
        )

        align_rows.append(
            "<tr>"
            f"<td><strong>{lbl}</strong></td>"
            f'<td style="text-align:right;">{_fmt_num(al.get("pup_dx_mean"), signed=True, digits=3)} '
            f'<span class="muted">&plusmn;{_fmt_num(al.get("pup_dx_std"), digits=3)}</span></td>'
            f'<td style="text-align:right;">{_fmt_num(al.get("pup_dy_mean"), signed=True, digits=3)} '
            f'<span class="muted">&plusmn;{_fmt_num(al.get("pup_dy_std"), digits=3)}</span></td>'
            f'<td style="text-align:right;">{_fmt_num(al.get("pup_ds_mean"), signed=True, digits=3)}</td>'
            f'<td style="text-align:right;">{_fmt_num(al.get("pup_dast_mean"), signed=True, digits=3)}</td>'
            f'<td style="text-align:right;">{_fmt_num(al.get("pup_rot_mrad_mean"), signed=True, digits=2, unit="mrad")}</td>'
            f'<td style="text-align:right;">{_fmt_num(al.get("pup_corr_mean"), digits=3)} '
            f'<span class="muted">(min {_fmt_num(al.get("pup_corr_min"), digits=3)})</span></td>'
            "</tr>"
        )

        sc_deb = wf.get("scint_debias_mean")
        sc_cell = (
            f'{_fmt_num(sc_deb, digits=4)} <span class="muted">(raw {_fmt_num(wf.get("scint_idx_mean"), digits=4)})</span>'
            if isinstance(sc_deb, (int, float))
            else _fmt_num(wf.get("scint_idx_mean"), digits=4)
        )
        wf_rows.append(
            "<tr>"
            f"<td><strong>{lbl}</strong></td>"
            f'<td style="text-align:right;">{_fmt_num(jt.get("q_tt_rms_quad"), digits=4)}</td>'
            f'<td style="text-align:right;">{_fmt_num(jt.get("qx_mean"), signed=True, digits=4)} / '
            f'{_fmt_num(jt.get("qy_mean"), signed=True, digits=4)}</td>'
            f'<td style="text-align:right;">{sc_cell}</td>'
            f'<td style="text-align:right;">{_fmt_num(wf.get("curl_ratio_mean"), digits=3)}</td>'
            f'<td style="text-align:right;">{_fmt_num(wf.get("lwe_metric_mean"), digits=4)}</td>'
            f'<td style="text-align:right;">{_fmt_num(xc.get("corr_lwe_vs_petal"), signed=True, digits=2)}</td>'
            f'<td style="text-align:right;">{_fmt_num(hl.get("bg_mean"), digits=1, unit="ADU")}</td>'
            f'<td style="text-align:right;">{_fmt_num(hl.get("flux_ok_pct"), digits=1, unit="%")}</td>'
            "</tr>"
        )

        pgeom = al.get("pupgeom") if isinstance(al.get("pupgeom"), list) else []
        if pgeom:
            g_rows = "".join(
                "<tr>"
                f"<td><code>{html.escape(str(r.get('quadrant', '')), quote=False)}</code></td>"
                f'<td style="text-align:right;">{_fmt_num(r.get("xc_pix"), digits=2)}</td>'
                f'<td style="text-align:right;">{_fmt_num(r.get("yc_pix"), digits=2)}</td>'
                f'<td style="text-align:right;">{_fmt_num(r.get("rout_pix"), digits=2)}</td>'
                f'<td style="text-align:right;">{_fmt_num(r.get("corr"), digits=4)}</td>'
                "</tr>"
                for r in pgeom
                if isinstance(r, dict)
            )
            geom_blocks.append(
                f"<div><h3>{lbl} — Detected 4-Pupil Geometry</h3>"
                '<div class="table-wrap"><table><thead><tr>'
                "<th>Pupil</th>"
                '<th style="text-align:right;">x<sub>c</sub> [pix]</th>'
                '<th style="text-align:right;">y<sub>c</sub> [pix]</th>'
                '<th style="text-align:right;">R<sub>out</sub> [pix]</th>'
                '<th style="text-align:right;">Edge ZNCC</th>'
                f"</tr></thead><tbody>{g_rows}</tbody></table></div></div>"
            )

    parts = [
        '<h2 id="flux-budget-and-strehl-proxy">Flux Partitioning, Nonlinearity &amp; Strehl-Proxy Summary '
        f'{render_section_badges(["analysis"])}</h2>',
        '<div class="table-wrap" data-sortable="1"><table><thead><tr>'
        "<th>PyWFS Stage</th>"
        '<th style="text-align:right;">Flat f<sub>pup,0</sub></th>'
        '<th style="text-align:right;">CL f<sub>pup</sub></th>'
        '<th style="text-align:right;">&Delta;f<sub>pup</sub></th>'
        '<th style="text-align:right;">Diamond</th>'
        '<th style="text-align:right;">Bridges H / V</th>'
        '<th style="text-align:right;">Outer</th>'
        '<th style="text-align:right;">Aniso</th>'
        '<th style="text-align:right;">NL Ratio</th>'
        '<th style="text-align:right;">r(&Delta;f, 1&minus;S)</th>'
        f"</tr></thead><tbody>{''.join(flux_rows)}</tbody></table></div>",
        '<h2 id="pupil-alignment-6dof">6-DOF Edge-Based Pupil Alignment Tracking '
        f'{render_section_badges(["loop_operation", "analysis"])}</h2>',
        '<div class="table-wrap" data-sortable="1"><table><thead><tr>'
        "<th>PyWFS Stage</th>"
        '<th style="text-align:right;">dx [pix]</th>'
        '<th style="text-align:right;">dy [pix]</th>'
        '<th style="text-align:right;">ds [pix]</th>'
        '<th style="text-align:right;">Astig d<sub>ast</sub> [pix]</th>'
        '<th style="text-align:right;">Rot</th>'
        '<th style="text-align:right;">Min 4-Pupil ZNCC</th>'
        f"</tr></thead><tbody>{''.join(align_rows)}</tbody></table></div>",
        '<h2 id="jitter-scintillation-lwe">Quad-Cell Jitter, Scintillation, Slope Curl &amp; Spider LWE '
        f'{render_section_badges(["analysis"])}</h2>',
        '<div class="table-wrap" data-sortable="1"><table><thead><tr>'
        "<th>PyWFS Stage</th>"
        '<th style="text-align:right;">TT Jitter RMS</th>'
        '<th style="text-align:right;">qx / qy Mean</th>'
        '<th style="text-align:right;">Scint (Deb / Raw)</th>'
        '<th style="text-align:right;">Curl / Div</th>'
        '<th style="text-align:right;">Spider LWE</th>'
        '<th style="text-align:right;">r(LWE, Petal)</th>'
        '<th style="text-align:right;">Corner BG</th>'
        '<th style="text-align:right;">Flux OK</th>'
        f"</tr></thead><tbody>{''.join(wf_rows)}</tbody></table></div>",
    ]
    if geom_blocks:
        parts.append(f'<div class="two-col-grid">{"".join(geom_blocks)}</div>')
    return "\n\n".join(parts)


def _build_windlayers_section(
    wl_data: dict[str, object] | None,
    out_slug_dir: Path,
    dyn_charts: dict[str, dict[str, object]] | None = None,
    wl_anim_data: dict[str, object] | None = None,
) -> str:
    if not isinstance(wl_data, dict) or not wl_data.get("enabled"):
        return ""

    layers = wl_data.get("layers") if isinstance(wl_data.get("layers"), list) else []
    gt_layers = (
        wl_data.get("ground_truth_layers")
        if isinstance(wl_data.get("ground_truth_layers"), list)
        else []
    )
    gt_nom_layers = (
        wl_data.get("ground_truth_nominal_layers")
        if isinstance(wl_data.get("ground_truth_nominal_layers"), list)
        else []
    )
    is_tv = bool(wl_data.get("is_time_varying"))
    sw = wl_data.get("snapshot_window") if isinstance(wl_data.get("snapshot_window"), dict) else {}
    evo = wl_data.get("evolution") if isinstance(wl_data.get("evolution"), dict) else None
    tm = evo.get("tracking_metrics") if (isinstance(evo, dict) and isinstance(evo.get("tracking_metrics"), dict)) else {}
    reg_snaps = [s for s in (wl_data.get("regime_snapshots") or []) if isinstance(s, dict)]

    fres_lbl = html.escape(str(wl_data.get("atmturb_fresnel_label") or ""), quote=False)
    in_pg = str(wl_data.get("in_pupgeom") or "").strip()
    pg_src = f"SHM <code>{html.escape(in_pg, quote=False)}</code> + autocal" if in_pg else "standalone temporal-variance autocal"

    snap_rid = str(sw.get("regime_id") or "")
    snap_rlbl = str(sw.get("regime_label") or snap_rid)
    tavg_s = float(wl_data.get("tavg_s") or sw.get("tavg_s") or 0.0)
    tupd_s = float(wl_data.get("tupdate_s") or 0.0)
    gt_match_lbl = f"realized {snap_rid} truth" if (is_tv and snap_rid) else "Maunakea truth"

    wl_kpis = [
        kpi_card(
            f"Detected Layers ({snap_rid} Window)" if (is_tv and snap_rid) else "Detected Layers",
            f"{int(wl_data.get('n_moving_layers', 0) or 0)} moving",
            f"{int(wl_data.get('nlayers', len(layers)) or 0)} total | "
            f"{int(wl_data.get('n_matched_gt', 0) or 0)} matched {html.escape(gt_match_lbl, quote=False)}",
        ),
        kpi_card(
            "Scintillation Physics",
            fres_lbl or "fresnel=0",
            f"zenith {float(wl_data.get('zenith_deg', 30.0) or 30.0):.0f}&deg; "
            f"(airmass {float(wl_data.get('airmass', 1.155) or 1.155):.3f}) | "
            f"&lambda;={float(wl_data.get('lambda_um', 1.22) or 1.22):.2f} &mu;m",
        ),
        kpi_card(
            "Pupil Geometry & Dark",
            f"D = {float(wl_data.get('diampix', 0.0) or 0.0):.1f} pix",
            f"dx {float(wl_data.get('dx_m', 0.0) or 0.0):.4f} m | "
            f"bg {float(wl_data.get('bg_adu', 0.0) or 0.0):.1f} ADU | "
            f"{int(wl_data.get('npix', 0) or 0)} mask pix",
        ),
        kpi_card(
            "Rolling Window" if is_tv else "Integration",
            f"{float(wl_data.get('tint_s', 0.0) or 0.0):.2f} s",
            (
                f"tavg {tavg_s:.1f} s, tupdate {tupd_s:.2f} s | "
                f"{int(wl_data.get('nframes', 0) or 0)} cum. fr ({int(wl_data.get('nblocks', 0) or 0)} blk)"
                if is_tv
                else f"{int(wl_data.get('nframes', 0) or 0)} fr ({int(wl_data.get('nblocks', 0) or 0)} blocks) | "
                f"flux_in {float(wl_data.get('fluxin', 0.0) or 0.0)*100:.1f}%"
            ),
        ),
    ]
    if is_tv and tm:
        bdv_v = tm.get("bulk_dv_mean_mps")
        n_sci_u = int(tm.get("science_updates") or 0)
        evo_src_lbl = (
            "per-layer wl1_history"
            if (evo and evo.get("source") == "wl1_history")
            else ("live bulk trace" if (evo and evo.get("source") == "eof_regime_trace") else "ground truth")
        )
        wl_kpis.append(
            kpi_card(
                "Live Multi-Regime Tracking",
                f"|&Delta;v| = {float(bdv_v):.2f} m/s" if isinstance(bdv_v, (int, float)) else str(wl_data.get("regime_profile", "dynamic")),
                f"{n_sci_u} science updates ({evo_src_lbl}) | "
                f"profile: {html.escape(str(wl_data.get('regime_profile', 'dynamic')), quote=False)}",
            )
        )

    # Dynamic wind callout explaining rolling window vs full time-varying simulation
    tv_callout = ""
    if is_tv and sw:
        t0_s = float(sw.get("t_start_s") or 0.0)
        t1_s = float(sw.get("t_end_s") or 0.0)
        m_spd = float(sw.get("macro_wind_spd_scale") or 1.0)
        m_rot = float(sw.get("macro_wind_rot_deg") or 0.0)
        r_spd = float(sw.get("realized_wind_scale") or m_spd)
        r_rot = float(sw.get("realized_wind_deg") or m_rot)
        tv_callout = (
            '<div class="callout" style="margin:0.85rem 0;padding:0.75rem 1rem;'
            'border-left:4px solid var(--accent,#2563eb);background:var(--surface-2,rgba(37,99,235,0.06));border-radius:6px;">'
            "<strong>Time-Varying Wind Layers:</strong> Atmospheric wind speeds and headings evolve throughout this simulation "
            f"(<code>regime_profile={html.escape(str(wl_data.get('regime_profile', 'dynamic')), quote=False)}</code>"
            f"{', <code>wind_var=ON</code>' if wl_data.get('wind_var') else ''}"
            f"{', <code>wind_burst=ON</code>' if wl_data.get('wind_burst') else ''}). "
            f"<code>mlt-windlayers</code> tracks these changes live with exponential spectral forgetting "
            f"(<code>tavg={tavg_s:.1f} s</code>, updated every <code>{tupd_s:.2f} s</code>). "
            "The evolution charts and per-regime table below show live tracking across the full science integration; "
            "the 2&times;2 velocity maps and layer table show the <strong>end-of-run rolling window</strong> "
            f"(<strong>{html.escape(snap_rid, quote=False)}</strong>: {html.escape(snap_rlbl, quote=False)}, "
            f"<code>t &approx; {t0_s:.1f}&ndash;{t1_s:.1f} s</code>, macro <code>{m_spd:.2f}&times; / {m_rot:+.0f}&deg;</code>, "
            f"realized C<sub>n</sub>&sup2;-weighted <code>{r_spd:.2f}&times; / {r_rot:+.1f}&deg;</code>), "
            "matched against that window's realized ground-truth layers rather than static nominal R0."
            "</div>"
        )

    # Time-varying wind evolution animator + figure + per-regime tracking summary table
    evo_html_parts: list[str] = []
    if isinstance(wl_anim_data, dict):
        vm_info = wl_anim_data.get("vmaps") if isinstance(wl_anim_data.get("vmaps"), dict) else {}
        evo_html_parts.append(
            render_windlayers_animator_panel(
                "windlayers_anim_data.js",
                heading_html='<div id="wind-layers-animator"></div>',
                has_vmaps=bool(vm_info),
                vmap_mode=str(vm_info.get("mode") or ""),
                is_bulk_only=(wl_anim_data.get("tier") == "bulk"),
            )
        )
    evo_png = "pyrwfs_windlayers_evolution.png"
    if (out_slug_dir / evo_png).is_file():
        cap_ev = friendly_figure_caption(evo_png)
        if dyn_charts and evo_png in dyn_charts:
            evo_html_parts.append(render_dynamic_figure_card(cap_ev, evo_png, dyn_charts[evo_png], alt_txt=cap_ev))
        else:
            c_esc = html.escape(cap_ev, quote=False)
            evo_html_parts.append(
                '<figure class="report-figure">'
                f'<a href="{evo_png}" class="lightbox-trigger" data-caption="{html.escape(cap_ev, quote=True)}" target="_blank" rel="noopener">'
                f'<img src="{evo_png}" alt="{c_esc}" loading="lazy"></a>'
                f"<figcaption>{c_esc}</figcaption>"
                "</figure>"
            )

    per_reg = tm.get("per_regime") if isinstance(tm.get("per_regime"), list) else []
    has_layer_det = any(isinstance(r, dict) and r.get("jet_detect_pct") is not None for r in per_reg)
    if per_reg:
        pr_rows: list[str] = []
        for pr in per_reg:
            if not isinstance(pr, dict):
                continue
            rid = html.escape(str(pr.get("id") or ""), quote=False)
            rlab = html.escape(str(pr.get("label") or ""), quote=False)
            t_rng = f"<code>{float(pr.get('t_start_s', 0.0)):.1f}&ndash;{float(pr.get('t_end_s', 0.0)):.1f} s</code>"
            m_cfg = f"<code>{float(pr.get('wind_spd_scale', 1.0)):.2f}&times;</code>, <code>{float(pr.get('wind_rot_deg', 0.0)):+.0f}&deg;</code>"
            gt_b = (
                f"<code>{float(pr['gt_vbar_speed_mps']):.2f} m/s</code> @ <code>{float(pr['gt_vbar_dir_deg']):.1f}&deg;</code>"
                if (isinstance(pr.get("gt_vbar_speed_mps"), (int, float)) and isinstance(pr.get("gt_vbar_dir_deg"), (int, float)))
                else "&mdash;"
            )
            rec_b = (
                f"<code>{float(pr['rec_vbar_speed_mps']):.2f} m/s</code> @ <code>{float(pr['rec_vbar_dir_deg']):.1f}&deg;</code>"
                if (isinstance(pr.get("rec_vbar_speed_mps"), (int, float)) and isinstance(pr.get("rec_vbar_dir_deg"), (int, float)))
                else "&mdash;"
            )
            extra_td = ""
            if has_layer_det:
                jp = pr.get("jet_detect_pct")
                jdv = pr.get("jet_mean_dv_mps")
                bp = pr.get("bl_detect_pct")
                bdv_l = pr.get("bl_mean_dv_mps")
                j_cell = (
                    f"<code>{float(jp):.0f}%</code>" + (f' <span class="muted">(&Delta;v={float(jdv):.1f})</span>' if isinstance(jdv, (int, float)) else "")
                    if isinstance(jp, (int, float))
                    else "&mdash;"
                )
                b_cell = (
                    f"<code>{float(bp):.0f}%</code>" + (f' <span class="muted">(&Delta;v={float(bdv_l):.1f})</span>' if isinstance(bdv_l, (int, float)) else "")
                    if isinstance(bp, (int, float))
                    else "&mdash;"
                )
                extra_td = f'<td style="text-align:right;">{b_cell}</td><td style="text-align:right;">{j_cell}</td>'
            pr_rows.append(
                "<tr>"
                f"<td><strong>{rid}</strong> <span class=\"muted\">{rlab}</span></td>"
                f'<td style="text-align:right;">{t_rng}</td>'
                f'<td style="text-align:right;">{m_cfg}</td>'
                f'<td style="text-align:right;">{gt_b}</td>'
                f'<td style="text-align:right;">{rec_b}</td>'
                f'<td style="text-align:right;">{_fmt_num(pr.get("mean_bulk_dv_mps"), digits=2, unit="m/s")}</td>'
                f'<td style="text-align:right;">{_fmt_num(pr.get("dir_err_deg"), signed=True, digits=1, unit="&deg;")}</td>'
                f"{extra_td}"
                "</tr>"
            )
        extra_th = (
            '<th style="text-align:right;">BL Detect (&Delta;v)</th>'
            '<th style="text-align:right;">Jet Detect (&Delta;v)</th>'
            if has_layer_det
            else ""
        )
        evo_html_parts.append(
            '<div class="table-wrap" style="margin-top:0.65rem;"><table><thead><tr>'
            "<th>Atmospheric Regime</th>"
            '<th style="text-align:right;">Science Window</th>'
            '<th style="text-align:right;">Macro Scale / Rot</th>'
            '<th style="text-align:right;">True Bulk v&#772;</th>'
            '<th style="text-align:right;">mlt-windlayers v&#772;</th>'
            '<th style="text-align:right;">Mean |&Delta;v<sub>bulk</sub>|</th>'
            '<th style="text-align:right;">&Delta;dir</th>'
            f"{extra_th}"
            f"</tr></thead><tbody>{''.join(pr_rows)}</tbody></table></div>"
        )

    reg_vmap_png = "pyrwfs_windlayers_regimes_1x3.png"
    if (out_slug_dir / reg_vmap_png).is_file():
        cap_rv = friendly_figure_caption(reg_vmap_png)
        c_esc = html.escape(cap_rv, quote=False)
        evo_html_parts.append(
            '<figure class="report-figure" style="margin-top:0.75rem;">'
            f'<a href="{reg_vmap_png}" class="lightbox-trigger" data-caption="{html.escape(cap_rv, quote=True)}" target="_blank" rel="noopener">'
            f'<img src="{reg_vmap_png}" alt="{c_esc}" loading="lazy"></a>'
            f"<figcaption>{c_esc}</figcaption>"
            "</figure>"
        )

    evo_section_html = ""
    if evo_html_parts:
        evo_section_html = (
            '<h3 id="wind-layers-evolution">Time-Varying Wind Evolution &amp; Live Tracking</h3>\n'
            + "\n".join(evo_html_parts)
        )

    l_rows: list[str] = []
    for l in layers:
        if not isinstance(l, dict):
            continue
        idx = int(l.get("index", 0) or 0)
        is_st = bool(l.get("is_static"))
        tag_s = f"<strong>L{idx}</strong>" + (' <span class="muted">(static)</span>' if is_st else "")
        z_v = l.get("z_m")
        ze_v = l.get("zerr_m")
        if isinstance(z_v, (int, float)):
            z_cell = f"<code>{float(z_v):.0f} m</code>"
            if isinstance(ze_v, (int, float)):
                z_cell += f' <span class="muted">&plusmn;{float(ze_v):.0f}</span>'
        else:
            z_cell = "&mdash;"
        gt_idx = l.get("matched_gt_index")
        if gt_idx is not None:
            gt_reg = html.escape(str(l.get("matched_gt_regime") or ""), quote=False)
            gt_cell = (
                f"<strong>GT{int(gt_idx)}</strong> ({gt_reg})<br>"
                f'<span class="muted"><code>{float(l.get("matched_gt_speed_mps", 0.0)):.1f} m/s</code> '
                f'@ <code>{float(l.get("matched_gt_dir_deg", 0.0)):.0f}&deg;</code>, '
                f'z<sub>LOS</sub>=<code>{float(l.get("matched_gt_z_los_m", 0.0)):.0f} m</code></span>'
            )
            dv = l.get("dv_mps")
            dz = l.get("dz_m")
            err_parts = []
            if isinstance(dv, (int, float)):
                err_parts.append(f"&Delta;v=<code>{float(dv):.2f} m/s</code>")
            if isinstance(dz, (int, float)):
                err_parts.append(f"&Delta;z=<code>{float(dz):+.0f} m</code>")
            err_cell = "<br>".join(err_parts) if err_parts else "&mdash;"
        elif is_st:
            gt_cell = '<span class="muted">Static / Dome / Thermal Petaling</span>'
            err_cell = "&mdash;"
        else:
            gt_cell = '<span class="muted">&mdash;</span>'
            err_cell = "&mdash;"

        l_rows.append(
            "<tr>"
            f"<td>{tag_s}</td>"
            f'<td style="text-align:right;">{_fmt_num(l.get("speed_mps"), digits=2, unit="m/s")}</td>'
            f'<td style="text-align:right;">{_fmt_num(l.get("dir_deg"), digits=1, unit="&deg;")}</td>'
            f'<td style="text-align:right;">{_fmt_num(l.get("vx_mps"), signed=True, digits=2)} / '
            f'{_fmt_num(l.get("vy_mps"), signed=True, digits=2)}</td>'
            f'<td style="text-align:right;">{_fmt_num(l.get("snr"), digits=1)}</td>'
            f'<td style="text-align:right;">{z_cell}</td>'
            f'<td style="text-align:right;">{_fmt_num(l.get("coh"), digits=2)}</td>'
            f'<td style="text-align:right;">{_fmt_pct(l.get("frac_k"), digits=1)} / '
            f'{_fmt_pct(l.get("frac_i"), digits=1)}</td>'
            f"<td>{gt_cell}</td>"
            f'<td style="text-align:right;">{err_cell}</td>'
            "</tr>"
        )

    gt_col_hdr = (
        f"Matched Realized {html.escape(snap_rid, quote=False)} Truth"
        if (is_tv and snap_rid)
        else "Matched Maunakea Truth"
    )
    snap_sub_hdr = ""
    if is_tv and sw:
        snap_sub_hdr = (
            f'<h3 id="wind-layers-snapshot">End-of-Run Rolling Snapshot '
            f'({html.escape(snap_rid, quote=False)}: {html.escape(snap_rlbl, quote=False)}, '
            f't &approx; {float(sw.get("t_start_s", 0.0)):.1f}&ndash;{float(sw.get("t_end_s", 0.0)):.1f} s)</h3>'
        )
    tbl_html = (
        '<div class="table-wrap" data-sortable="1"><table><thead><tr>'
        "<th>Layer</th>"
        '<th style="text-align:right;">Speed</th>'
        '<th style="text-align:right;">Dir</th>'
        '<th style="text-align:right;">v<sub>x</sub> / v<sub>y</sub> [m/s]</th>'
        '<th style="text-align:right;">SNR</th>'
        '<th style="text-align:right;">z<sub>LOS</sub> (&plusmn;&sigma;)</th>'
        '<th style="text-align:right;">Coh</th>'
        '<th style="text-align:right;">Frac K / I</th>'
        f"<th>{gt_col_hdr}</th>"
        '<th style="text-align:right;">Residual</th>'
        f"</tr></thead><tbody>{''.join(l_rows)}</tbody></table></div>"
        if l_rows
        else "<p class=\"muted\">No valid wind layers detected above SNR threshold.</p>"
    )

    fig_html = ""
    wl_png = "pyrwfs_windlayers_2x2.png"
    if (out_slug_dir / wl_png).is_file():
        cap = friendly_figure_caption(wl_png)
        if dyn_charts and wl_png in dyn_charts:
            fig_html = render_dynamic_figure_card(cap, wl_png, dyn_charts[wl_png], alt_txt=cap)
        else:
            c_esc = html.escape(cap, quote=False)
            fig_html = (
                '<figure class="report-figure">'
                f'<a href="{wl_png}" target="_blank" rel="noopener">'
                f'<img src="{wl_png}" alt="{c_esc}" loading="lazy"></a>'
                f"<figcaption>{c_esc}</figcaption>"
                "</figure>"
            )

    gt_note = ""
    if gt_layers:
        nom_by_idx = {int(g.get("index", -1)): g for g in gt_nom_layers if isinstance(g, dict)}
        show_nom_col = bool(is_tv and nom_by_idx)
        gt_rows_list: list[str] = []
        for g in gt_layers:
            if not isinstance(g, dict):
                continue
            gidx = int(g.get("index", 0))
            nom_td = ""
            if show_nom_col:
                gn = nom_by_idx.get(gidx)
                if gn:
                    nom_td = (
                        f'<td style="text-align:right;"><span class="muted">'
                        f'{_fmt_num(gn.get("speed_mps"), digits=2, unit="m/s")} @ '
                        f'{_fmt_num(gn.get("dir_deg"), digits=1, unit="&deg;")}</span></td>'
                    )
                else:
                    nom_td = '<td style="text-align:right;">&mdash;</td>'
            gt_rows_list.append(
                "<tr>"
                f"<td><code>GT{gidx}</code></td>"
                f"<td>{html.escape(str(g.get('regime', '')), quote=False)}</td>"
                f'<td style="text-align:right;">{_fmt_num(g.get("alt_agl_m"), digits=0, unit="m")}</td>'
                f'<td style="text-align:right;">{_fmt_num(g.get("z_los_m"), digits=0, unit="m")}</td>'
                f'<td style="text-align:right;">{_fmt_pct(g.get("cn2_frac"), digits=1)}</td>'
                f'<td style="text-align:right;">{_fmt_num(g.get("speed_mps"), digits=2, unit="m/s")}</td>'
                f'<td style="text-align:right;">{_fmt_num(g.get("dir_deg"), digits=1, unit="&deg;")}</td>'
                f"{nom_td}"
                "</tr>"
            )
        gt_summary_lbl = (
            f"Ground-Truth 7-Layer Maunakea Reference &mdash; Realized {html.escape(snap_rid, quote=False)} Window "
            f"(t &approx; {float(sw.get('t_start_s', 0.0)):.1f}&ndash;{float(sw.get('t_end_s', 0.0)):.1f} s) vs. Nominal R0 Base"
            if show_nom_col
            else "Ground-Truth 7-Layer Maunakea Reference (mapped to WFS pupil pattern-motion frame &amp; zenith line-of-sight distance)"
        )
        gt_note = (
            f'<details style="margin-top:0.8rem;"><summary>{gt_summary_lbl}</summary>'
            '<div class="table-wrap" style="margin-top:0.5rem;"><table><thead><tr>'
            "<th>Layer</th><th>Regime</th>"
            '<th style="text-align:right;">Alt AGL</th>'
            '<th style="text-align:right;">z<sub>LOS</sub></th>'
            '<th style="text-align:right;">C<sub>n</sub>&sup2; Share</th>'
            f'<th style="text-align:right;">{"Realized Speed" if show_nom_col else "Speed"}</th>'
            f'<th style="text-align:right;">{"Realized Dir" if show_nom_col else "Pattern Dir"}</th>'
            f'{"<th style=\"text-align:right;\">Nominal R0 Base</th>" if show_nom_col else ""}'
            f"</tr></thead><tbody>{''.join(gt_rows_list)}</tbody></table></div></details>"
        )

    rep_txt = str(wl_data.get("report_text") or "").strip()
    rep_html = (
        '<details style="margin-top:0.6rem;"><summary>Raw <code>mlt-windlayers</code> Text Report '
        "(<code>wl1_report.txt</code> &mdash; final update)</summary>"
        f'<pre style="margin-top:0.5rem;overflow-x:auto;">{html.escape(rep_txt, quote=False)}</pre>'
        "</details>"
        if rep_txt
        else ""
    )

    intro_wl = (
        f"<p>Live Stage-1 atmospheric wind profiling from <code>milk-fpsexec-mlt-windlayers</code> "
        f"combining <code>{html.escape(str(wl_data.get('wfs_stream', 'csim_wfs_nir')), quote=False)}</code> "
        f"intensity / Cal-FFT-GN pupil-amplitude (<code>wfsmode=2</code>, <code>outamp</code>) "
        f"scintillation with <code>{html.escape(str(wl_data.get('pha_stream', 'aol1_dmC')), quote=False)}</code> "
        f"wavefront curvature using {pg_src}, automatic lag selection (<code>autolag</code>), "
        f"and dark pedestal subtraction.</p>"
    )

    return "\n\n".join(
        p
        for p in (
            '<h2 id="wind-layers-reconstruction">Atmospheric Wind Layers Reconstruction '
            f'{render_section_badges(["loop_operation", "analysis"])}</h2>',
            intro_wl,
            f'<div class="kpi-grid">{"".join(wl_kpis)}</div>',
            tv_callout,
            evo_section_html,
            snap_sub_hdr,
            tbl_html,
            fig_html,
            gt_note,
            rep_html,
        )
        if p
    )


def _build_figures_section(
    out_slug_dir: Path,
    has_wl_section: bool = False,
    dyn_charts: dict[str, dict[str, object]] | None = None,
) -> tuple[str, bool]:
    figs: list[str] = []
    used_dyn = False
    fig_list = [
        "pyrwfs_flux_strehl_2x2.png",
        "pyrwfs_align_jitter_2x2.png",
        "pyrwfs_pupil_maps_2x4.png",
        "wfs_samples_5x4.png",
    ]
    if not has_wl_section:
        fig_list.append("pyrwfs_windlayers_evolution.png")
        fig_list.append("pyrwfs_windlayers_2x2.png")
        fig_list.append("pyrwfs_windlayers_regimes_1x3.png")
    for fname in fig_list:
        if (out_slug_dir / fname).is_file():
            cap = friendly_figure_caption(fname)
            if dyn_charts and fname in dyn_charts:
                used_dyn = True
                figs.append(render_dynamic_figure_card(cap, fname, dyn_charts[fname], alt_txt=cap))
            else:
                f_esc = html.escape(fname, quote=True)
                c_esc = html.escape(cap, quote=False)
                figs.append(
                    '<figure class="report-figure">'
                    f'<a href="{f_esc}" class="lightbox-trigger" data-caption="{html.escape(cap, quote=True)}" target="_blank" rel="noopener">'
                    f'<img src="{f_esc}" alt="{c_esc}" loading="lazy"></a>'
                    f"<figcaption>{c_esc}</figcaption>"
                    "</figure>"
                )
    if not figs:
        return "", False
    return (
        '<h2 id="pyrwfs-diagnostic-figures">Pyramid WFS Diagnostic Figures '
        f'{render_section_badges(["analysis"])}</h2>\n'
        f'<div class="figure-stack">{"".join(figs)}</div>'
    ), used_dyn


def _build_files_section(out_slug_dir: Path) -> str:
    items: list[str] = []
    for fname, desc in (
        ("pyrwfs_tlm_stg1.csv", "Stage 1 (AO3k J-Band PyWFS) per-frame telemetry time series"),
        ("pyrwfs_tlm_stg2.csv", "Stage 2 (SCExAO Vis PyWFS) per-frame telemetry time series"),
        ("pyrwfs_tlm_summary.json", "Aggregated per-stage Pyramid WFS telemetry & cross-check JSON"),
        ("pyrwfs_tlm_meta.json", "Live monitor capture metadata (rates, strides, flat f_pup0)"),
        ("windlayers_summary.json", "Stage-1 atmospheric wind layers reconstruction, time evolution & realized truth comparison JSON"),
        ("windlayers_anim_data.js", "Interactive Wind Layers Recovery vs. Truth time-animation & velocity-map payload JS"),
        ("wl1_history.csv", "Live per-update (~0.5 s) mlt-windlayers reconstructed layer history CSV"),
        ("wl1_meta.json", "Frame-lock synchronization metadata & per-regime snapshot manifest for wl-1"),
        ("wl1_report.txt", "Live mlt-windlayers final-window layer velocity, altitude & pupil geometry text report"),
        ("wl1_info.txt", "MILK FPS configuration & runtime telemetry snapshot for wl-1"),
    ):
        fp = out_slug_dir / fname
        if fp.is_file():
            sz = human_bytes(fp.stat().st_size)
            f_esc = html.escape(fname, quote=True)
            items.append(
                f'<li><a href="{f_esc}"><code>{html.escape(fname, quote=False)}</code></a> '
                f'<span class="muted">({sz})</span> &mdash; {html.escape(desc, quote=False)}</li>'
            )
    if not items:
        return ""
    return (
        '<h2 id="pyrwfs-telemetry-files">Pyramid WFS Telemetry Artifacts</h2>\n'
        f'<ul>{"".join(items)}</ul>'
    )


def _build_metric_reference() -> str:
    return (
        '<h2 id="pyrwfs-metric-definitions">Metric Definitions &amp; Physical Interpretation</h2>\n'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Metric</th><th>Definition</th><th>Physical Interpretation</th>"
        "</tr></thead><tbody>"
        "<tr><td><code>f_pup</code>, <code>&Delta;f_pup</code></td>"
        "<td>Fraction of net flux inside the 4 geometric pupils; <code>f_pup &minus; f_pup,0</code></td>"
        "<td>Defocus-invariant Strehl / correction proxy. On a non-modulated or low-modulation PyWFS, "
        "strong diffraction pushes flat-WF light into the inter-pupil zones; aberrations break coherence "
        "and return light into the 4 pupils (<code>&Delta;f_pup &gt; 0</code>).</td></tr>"
        "<tr><td><code>f_diam</code>, <code>f_bH</code>, <code>f_bV</code></td>"
        "<td>Flux fraction in central apex diamond and horizontal/vertical inter-pupil bridges</td>"
        "<td>Separates symmetric radial diffraction (<code>f_diam</code>, first-order sensitive to defocus) "
        "from directional astigmatic / wind-driven leakage (<code>aniso = (f_bH&minus;f_bV)/(f_bH+f_bV)</code>).</td></tr>"
        "<tr><td><code>nl_ratio</code></td>"
        "<td>Projection of normalized WFS signal onto the even-order Strehl mode divided by pupil RMS</td>"
        "<td>Quantifies even-order nonlinearity / optical-gain departure relative to the flat-WF reference.</td></tr>"
        "<tr><td><code>dx, dy, ds, d_ast, rot</code></td>"
        "<td>6-DOF affine decomposition of temporal-variance + quadrupole-debiased 4-pupil geometry &amp; edge registration</td>"
        "<td>Locates all 4 pupils by minimizing the temporal variance of the aligned 4-pupil sum, "
        "debiased for scintillation via the quadrupole combination <code>(I0+I3)&minus;(I1+I2)</code>, "
        "and tracks live shift, magnification, astigmatic scale, and rotation without apex diffraction bias.</td></tr>"
        "<tr><td><code>scint_idx</code>, <code>scint_debias</code>, <code>curl_ratio</code>, <code>lwe_metric</code></td>"
        "<td>Raw &amp; lag-1 noise-debiased pupil intensity variance <code>&sigma;&sup2;/I&#772;&sup2;</code>, "
        "<code>RMS(&nabla;&times;S)/RMS(&nabla;&middot;S)</code>, spider-flanking flux RMS</td>"
        "<td>Exact EMA lag-1 white-noise cancellation isolates true temporally correlated flying-shadow "
        "scintillation from photon/readout noise; curl/div and spider LWE diagnose branch points and thermal petaling.</td></tr>"
        "<tr><td><code>mlt-windlayers</code></td>"
        "<td>Cross-spectral velocity mapping of pupil intensity / Cal-FFT-GN pupil amplitude "
        "(<code>wfsmode=2</code>, <code>outamp</code> &rarr; <code>vmapi</code>) vs. wavefront "
        "curvature (<code>vmapk</code>) with automatic lag selection (<code>autolag</code>)</td>"
        "<td>Reconstructs multi-layer wind vectors <code>(vx, vy)</code> and line-of-sight propagation altitudes "
        "<code>z_LOS</code> via Fresnel/Rytov curvature&ndash;scintillation cross-correlation using calibrated 4-pupil geometry.</td></tr>"
        "</tbody></table></div>"
    )


def build_sim_pyrwfs_html(
    *,
    slug: str,
    title: str,
    domain_id: str,
    hierarchy: dict[str, object],
    pyrwfs_data: dict[str, object],
    out_slug_dir: Path,
    has_compute_report: bool,
    has_eof_report: bool = False,
    has_modalwhite_report: bool = False,
    has_modalbudget_report: bool = False,
    updated_utc: str,
    dynamic_charts: dict[str, dict[str, object]] | None = None,
    wl_anim_data: dict[str, object] | None = None,
) -> str:
    """Build the dedicated Pyramid WFS Telemetry sub-page (<slug>/pyrwfs.html)."""
    stages = pyrwfs_data.get("stages") if isinstance(pyrwfs_data.get("stages"), dict) else {}
    wl_data = pyrwfs_data.get("windlayers") if isinstance(pyrwfs_data.get("windlayers"), dict) else None
    kpi_html = _build_kpi_row(stages, wl_data=wl_data)  # type: ignore[arg-type]
    explorer_html = _build_explorer_panel(pyrwfs_data)
    tables_html = _build_metrics_tables(stages)  # type: ignore[arg-type]
    wl_html = _build_windlayers_section(
        wl_data, out_slug_dir, dyn_charts=dynamic_charts, wl_anim_data=wl_anim_data
    )
    figs_html, used_dyn = _build_figures_section(
        out_slug_dir,
        has_wl_section=bool(wl_html),
        dyn_charts=dynamic_charts,
    )
    has_dyn = used_dyn or (
        bool(wl_html)
        and bool(
            dynamic_charts
            and (
                "pyrwfs_windlayers_2x2.png" in dynamic_charts
                or "pyrwfs_windlayers_evolution.png" in dynamic_charts
            )
        )
    )
    files_html = _build_files_section(out_slug_dir)
    ref_html = _build_metric_reference()

    intro = (
        "<p>Live Pyramid WFS telemetry captured during closed-loop science integration by "
        "<code>cacao-fpsexec-pyrwfstlm</code> (<code>pyWFStlm</code>) and "
        "<code>milk-fpsexec-mlt-windlayers</code>: temporal-variance 4-pupil geometry, "
        "packed-zone flux partitioning, defocus-invariant Strehl proxy, quad-cell tip/tilt jitter, "
        "noise-debiased pupil scintillation, slope curl, Subaru spider-flanking LWE / petaling "
        "diagnostics, and multi-layer atmospheric wind reconstruction.</p>"
    )
    ro_raw = load_json_safe(out_slug_dir / "run_options.json")
    ro_opts = (
        ro_raw["options"]
        if isinstance(ro_raw, dict) and isinstance(ro_raw.get("options"), dict)
        else (ro_raw if isinstance(ro_raw, dict) else {})
    )
    run_by_slug = hierarchy.get("run_by_slug") or {}
    cur_meta = run_by_slug.get(slug) if isinstance(run_by_slug, dict) else None
    cur_params = (
        cur_meta.get("parameters")
        if isinstance(cur_meta, dict) and isinstance(cur_meta.get("parameters"), dict)
        else {}
    )
    w1_rec = str(ro_opts.get("wfs1_recon") or "").strip().lower()
    w2_rec = str(ro_opts.get("wfs2_recon") or "").strip().lower()
    is_fft = bool(
        (out_slug_dir / "pywfsfft_stats.json").is_file()
        or w1_rec == "fft"
        or w2_rec == "fft"
        or "fourier" in str(cur_params.get("wfs_recon") or "").lower()
        or slug
        in (
            DEFAULT_SIMULATION_SLUG,
            DEFAULT_BRIGHT_SIMULATION_SLUG,
            DEFAULT_SLOW_SIMULATION_SLUG,
            DEFAULT_BRIGHT_SLOW_SIMULATION_SLUG,
            DEFAULT_FAINT_SIMULATION_SLUG,
            DEFAULT_F_SIMULATION_SLUG,
        )
    )
    if is_fft:
        intro += (
            '\n<div class="explorer-panel" style="margin-top:0.75rem;">'
            '<div class="turb-card-hdr">'
            '<div><span class="metric-pill metric-pill-accent">Algorithm Guide</span> '
            "<strong>Cal-FFT-GN Nonlinear 2D-FFT Gauss-Newton PyWFS Reconstructor</strong></div>"
            '<a class="btn" href="../cal-fft-gn/index.html">'
            "Read Cal-FFT-GN Documentation &rarr;</a>"
            "</div>"
            '<p class="muted" style="margin:0.4rem 0 0;">Full optical forward model, super-Nyquist '
            "incoherent halo estimation, quadrant-isolated V-spider &amp; null-space (<code>R_null</code>) "
            "regularization, explicit <code>wfsRecGain</code>/<code>wfsRecVar</code> telemetry, "
            "C11/AVX-512 FPS reference, and <code>DEFAULT</code> (Cal-FFT-GN <code>R_null</code> "
            "across all 4 maintained presets) vs. <code>DEFAULT-MVM</code> linear-baseline "
            "validation.</p>"
            "</div>"
        )

    raw_body = "\n\n".join(
        p
        for p in (
            f"<h1>{html.escape(title, quote=False)} &middot; Pyramid WFS Telemetry</h1>",
            intro,
            kpi_html,
            explorer_html,
            tables_html,
            wl_html,
            figs_html,
            files_html,
            ref_html,
        )
        if p
    )
    toc = extract_toc_html(raw_body)
    if toc:
        h1_end = raw_body.find("</h1>") + 5
        raw_body = raw_body[:h1_end] + "\n\n" + toc + "\n\n" + raw_body[h1_end:]
    toc_items = extract_toc_items(raw_body)

    p_scripts: list[str] = []
    if explorer_html:
        p_scripts.append("pyrwfs_explorer.js")
    if isinstance(wl_anim_data, dict):
        p_scripts.append("windlayers_animator.js")
    if has_dyn:
        p_scripts.append("dynamic_charts.js")
    return render_sim_page_shell(
        title=f"{title} — Pyramid WFS",
        slug=slug,
        domain_id=domain_id,
        hierarchy=hierarchy,
        active_tab="pyrwfs",
        has_compute_report=has_compute_report,
        has_pyrwfs_report=True,
        has_eof_report=has_eof_report,
        has_modalwhite_report=has_modalwhite_report,
        has_modalbudget_report=has_modalbudget_report,
        body_html=raw_body,
        toc_items=toc_items,
        page_scripts=tuple(p_scripts),
        has_mermaid=False,
        updated_utc=updated_utc,
    )
