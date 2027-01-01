#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simulation EOF Predictor (EOF/MEM & EOF/REG) sub-page renderer (<slug>/eof.html)."""

from __future__ import annotations

import html
from pathlib import Path

from ..constants import friendly_figure_caption
from ..extractors.common import human_bytes, load_json_safe
from ..markdown.context import RenderContext
from ..markdown.parser import convert_markdown_to_html, render_dynamic_figure_card
from ..markdown.sim_split import (
    extract_modalwhite_markdown,
    extract_toc_html,
    extract_toc_items,
)
from .fragments import kpi_card, render_section_badges, safe_json_embed
from .sim_optical import _build_eof_pf_section
from .sim_shell import render_sim_page_shell


def _f(val: object, digits: int = 1, suffix: str = "", signed: bool = False) -> str:
    if not isinstance(val, (int, float)):
        return "&mdash;"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return f"<code>{fmt.format(float(val))}{suffix}</code>"


def _mw_stage_dict(mw: object, stage_key: str) -> dict[str, object]:
    """Return per-stage modalwhite dict from either nested mw['stages'][stage_key] or flat mw[stage_key]."""
    if not isinstance(mw, dict):
        return {}
    stages = mw.get("stages")
    if isinstance(stages, dict) and isinstance(stages.get(stage_key), dict):
        return stages[stage_key]
    st = mw.get(stage_key)
    return st if isinstance(st, dict) else {}


def _mw_alert_label(flags_val: object) -> str:
    """Decode 4-bit modalwhite .out.alert_flags bitmask into human-readable tags."""
    try:
        flags = int(flags_val or 0)
    except (TypeError, ValueError):
        flags = 0
    if flags == 0:
        return "0x0 OK"
    tags: list[str] = []
    if flags & 0x1:
        tags.append("lag")
    if flags & 0x2:
        tags.append("ringing")
    if flags & 0x4:
        tags.append("xmode")
    if flags & 0x8:
        tags.append("ZPO/DM")
    return f"0x{flags:x} ({', '.join(tags)})"


def _format_mw_summary_cell(mw_st: dict[str, object]) -> str:
    """Format compact modalwhite summary string for the EOF core metrics table."""
    if not mw_st:
        return "&mdash;"
    if isinstance(mw_st.get("tcorr_b0"), (int, float)):
        q_vw = float(mw_st["tcorr_b0"])
        q_xm = float(mw_st.get("xmode_b0", 0.0) or 0.0)
        recov = float(mw_st.get("pred_wfe_nm", 0.0) or 0.0)
        flags = int(mw_st.get("alert_flags", 0) or 0)
        return (
            f"<code>tcorr={q_vw:.2f}</code>, <code>xmode={q_xm:.2f}</code>, "
            f"<code>pred={recov:.1f} nm</code> (<code>0x{flags:x}</code>)"
        )
    if isinstance(mw_st.get("whiteness_score"), (int, float)):
        return f"<code>{float(mw_st['whiteness_score']):.3f}</code>"
    return "&mdash;"


def _build_kpi_row(eof_data: dict[str, object]) -> str:
    pc = eof_data.get("predictive_control")
    pc = pc if isinstance(pc, dict) else {}
    stages = eof_data.get("stages")
    stages = stages if isinstance(stages, dict) else {}
    cfg = eof_data.get("config")
    cfg = cfg if isinstance(cfg, dict) else {}
    has_tlm = bool(eof_data.get("has_telemetry"))

    cards: list[str] = []
    for skey, s_tag in (("stage1", "Stage 1 (AO3k)"), ("stage2", "Stage 2 (SCExAO)")):
        stp = pc.get(skey)
        if not isinstance(stp, dict) or not stp:
            continue
        vr_oos = stp.get("var_red_oos_pct")
        vr_in = stp.get("var_red_pct")
        ovf = stp.get("overfit_ratio")
        if isinstance(vr_oos, (int, float)) and float(stp.get("rms_pred_oos", 0.0) or 0.0) > 0.0:
            sub = f"In-win {float(vr_in or 0):.1f}%"
            if isinstance(ovf, (int, float)) and float(ovf) > 0.0:
                sub += f" | Overfit {float(ovf):.3f}"
            cards.append(kpi_card(f"{s_tag} Held-Out ΔVar", f"{float(vr_oos):.1f}%", sub))
        elif isinstance(vr_in, (int, float)):
            cards.append(kpi_card(f"{s_tag} Var Reduction", f"{float(vr_in):.1f}%", "In-window PSOL"))

        st_tlm = stages.get(skey) if has_tlm else None
        if isinstance(st_tlm, dict):
            mem = st_tlm.get("memory") if isinstance(st_tlm.get("memory"), dict) else {}
            k_u = int(mem.get("k_used", 0) or 0)
            k_m = int(mem.get("k_max", cfg.get("pf_regime_kmax", 0)) or 0)
            n_w = int(mem.get("n_warmup_anchors", 0) or 0)
            rec = float(mem.get("warmup_recall_share_pct", 0.0) or 0.0)
            cards.append(
                kpi_card(
                    f"{s_tag} EOF/REG Library",
                    f"K = {k_u} / {k_m}" if k_m > 0 else f"K = {k_u}",
                    f"{n_w} warmup-born | {rec:.0f}% science recall",
                )
            )
            pk_mem = float(mem.get("peak_w_mem_total", 0.0) or 0.0)
            gain_tot = float(mem.get("mem_gain_vs_nbtrain_total", 0.0) or 0.0)
            m_emp = float(mem.get("mean_w_emp_science", 0.0) or 0.0)
            cards.append(
                kpi_card(
                    f"{s_tag} EOF/MEM Memory",
                    f"{pk_mem / 1000.0:.1f}k fr",
                    f"{gain_tot:.2f}× NBtrain | active {m_emp / 1000.0:.1f}k fr",
                )
            )
        else:
            rk = int(stp.get("regime_k", 0) or 0)
            eff = float(stp.get("eff_samples", 0.0) or 0.0)
            nbt = float(stp.get("n_samples", 0.0) or 0.0)
            if rk > 0 or eff > 0:
                cards.append(
                    kpi_card(
                        f"{s_tag} EOF/MEM & REG",
                        f"K = {rk} | {eff / 1000.0:.1f}k fr",
                        f"NBtrain {nbt / 1000.0:.0f}k | {int(stp.get('wl_switches', 0) or 0)} WL switches",
                    )
                )

    blk = cfg.get("pf_blocksize", pc.get("pf_blocksize", 32))
    ord_p = cfg.get("pf_order", pc.get("pf_order", 24))
    hl1 = int(cfg.get("pf_gram_halflife", 0) or 0)
    hl2 = int(cfg.get("pf_gram_halflife2", 0) or 0)
    np_v = float(cfg.get("pf_n_prior", 0.0) or 0.0)
    mw = eof_data.get("modalwhite")
    s1mw = _mw_stage_dict(mw, "stage1")
    s2mw = _mw_stage_dict(mw, "stage2")
    mw_txt = ""
    if isinstance(s1mw.get("whiteness_score"), (int, float)):
        mw_txt = f" | Whiteness {float(s1mw['whiteness_score']):.3f}"
    cards.append(
        kpi_card(
            "Block-EOF Tensor",
            f"B={blk}, P={ord_p}",
            f"HL {hl1 // 1000}k/{hl2 // 1000}k fr | n_prior {np_v:g}{mw_txt}",
        )
    )
    if isinstance(s1mw.get("tcorr_b0"), (int, float)) or isinstance(s2mw.get("tcorr_b0"), (int, float)):
        if isinstance(s1mw.get("tcorr_b0"), (int, float)) and isinstance(s2mw.get("tcorr_b0"), (int, float)):
            val_str = f"tcorr {float(s1mw['tcorr_b0']):.1f} / {float(s2mw['tcorr_b0']):.1f}"
            sub_str = (
                f"Pred {float(s1mw.get('pred_wfe_nm', 0.0)):.1f} / "
                f"{float(s2mw.get('pred_wfe_nm', 0.0)):.1f} nm | "
                f"xmode {float(s1mw.get('xmode_b0', 0.0)):.2f} / "
                f"{float(s2mw.get('xmode_b0', 0.0)):.2f} | "
                f"Flags 0x{int(s1mw.get('alert_flags', 0)):x}/0x{int(s2mw.get('alert_flags', 0)):x}"
            )
        else:
            ms_only = s1mw if isinstance(s1mw.get("tcorr_b0"), (int, float)) else s2mw
            val_str = f"tcorr {float(ms_only['tcorr_b0']):.2f}"
            sub_str = (
                f"Pred {float(ms_only.get('pred_wfe_nm', 0.0)):.1f} nm "
                f"({float(ms_only.get('pred_var_pct', 0.0)):.1f}%) | "
                f"xmode {float(ms_only.get('xmode_b0', 0.0)):.2f} | "
                f"{_mw_alert_label(ms_only.get('alert_flags', 0))}"
            )
        cards.append(kpi_card("Modal Whiteness (Stg1 / Stg2)", val_str, sub_str))
    return f'<div class="kpi-grid">{"".join(cards)}</div>' if cards else ""


def _build_explorer_panel(eof_data: dict[str, object]) -> str:
    stages = eof_data.get("stages")
    if not eof_data.get("has_telemetry") or not isinstance(stages, dict) or not stages:
        return (
            '<h2 id="eof-regime-explorer">Interactive EOF/MEM &amp; EOF/REG Inspector '
            f'{render_section_badges(["analysis"])}</h2>\n'
            '<blockquote class="callout"><p>'
            "This simulation was recorded before live <code>EOF/MEM</code> + <code>EOF/REG</code> "
            "per-chunk cluster telemetry (<code>aolN_eofPFmat_regtbl.fits</code> / "
            "<code>_reghist.fits</code>) was exported by <code>cacaopc.mkEOFPF</code>. "
            "Aggregate predictor metrics, configuration tables, and the 3D predictive matrix "
            "explorer are shown below; re-run with the latest <code>cacao</code> + "
            "<code>cacaosim</code> to populate live cluster retrieval proportions and maps."
            "</p></blockquote>"
        )

    stage_keys = [k for k in ("stage1", "stage2") if k in stages]
    stg_btns = ""
    if len(stage_keys) > 1:
        stg_btns = (
            '<div class="toolbar-group">'
            '<button type="button" class="chip-btn active" data-eof-stg="stage1">Stage 1 (AO3k 1 kHz)</button>'
            '<button type="button" class="chip-btn" data-eof-stg="stage2">Stage 2 (SCExAO 2 kHz)</button>'
            "</div>"
        )

    tabs = (
        ("shares", "Retrieval Proportions π_k(t)"),
        ("map", "Cluster Descriptor Map"),
        ("memory", "EOF/MEM Memory Dynamics"),
        ("perf", "Descriptor & OOS Gain"),
        ("matrix", "Regime ↔ Cluster Matrix"),
    )
    t_btns = "".join(
        f'<button type="button" class="chip-btn{" active" if i == 0 else ""}" '
        f'data-eof-tab="{k}">{lbl}</button>'
        for i, (k, lbl) in enumerate(tabs)
    )
    phase_btns = (
        '<div class="toolbar-group">'
        '<button type="button" class="chip-btn active" data-eof-phase="all">Warmup + Science</button>'
        '<button type="button" class="chip-btn" data-eof-phase="science">Science Only</button>'
        '<button type="button" class="chip-btn" data-eof-phase="warmup">Warmup Only</button>'
        "</div>"
    )
    embed = {"stages": stages}
    return (
        '<h2 id="eof-regime-explorer">Interactive EOF/MEM &amp; EOF/REG Inspector '
        f'{render_section_badges(["loop_operation", "analysis"])}</h2>\n'
        '<div class="explorer-panel">\n'
        '  <p class="muted" style="margin-top:0;">Inspect how <code>EOF/REG</code> discovers '
        "atmospheric regime clusters during warmup, recalls them by Gaussian descriptor similarity "
        "during science (<code>&pi;<sub>k</sub>(t)</code>), and preserves effective sample memory "
        "(<code>w<sub>eff</sub></code>) across regime switches via <code>EOF/MEM</code>. "
        "Hover any point or cell for exact values; click any cluster chip, centroid, or column to highlight.</p>\n"
        '  <div class="toolbar" style="margin-top:0;">\n'
        f'    <div class="toolbar-group">{t_btns}</div>\n'
        f"    {stg_btns}\n"
        "  </div>\n"
        '  <div class="toolbar">\n'
        f"    {phase_btns}\n"
        '    <div class="toolbar-group" id="eof-reg-subctrls"></div>\n'
        "  </div>\n"
        '  <div class="canvas-wrap">\n'
        '    <canvas id="eof-reg-canvas" class="chart-canvas"></canvas>\n'
        '    <div id="eof-reg-tooltip" class="canvas-tooltip"></div>\n'
        "  </div>\n"
        '  <div id="eof-reg-legend" class="opt-legend"></div>\n'
        '  <script id="eof-regime-explorer-data" type="application/json">'
        f"{safe_json_embed(embed)}</script>\n"
        "</div>"
    )


def _build_cluster_tables(eof_data: dict[str, object]) -> str:
    stages = eof_data.get("stages")
    if not eof_data.get("has_telemetry") or not isinstance(stages, dict) or not stages:
        return ""

    blocks: list[str] = [
        '<h2 id="eof-reg-clusters">Discovered EOF/REG Cluster Library &amp; Physical Mapping '
        f'{render_section_badges(["calibration", "analysis"])}</h2>',
        "<p>Each cluster <code>k</code> stores an independent exponentially decayed empirical Gram "
        "matrix <code>(G<sub>xx,k</sub>, G<sub>xy,k</sub>, w<sub>eff,k</sub>)</code> anchored at "
        "a 4D physical descriptor centroid. <strong>Mapped Regime</strong> is determined from the "
        "posterior distribution of science retrieval mass <code>P(Regime | cluster k)</code> "
        "(falling back to warmup mass for warmup-only transient clusters).</p>",
    ]

    for skey in ("stage1", "stage2"):
        st = stages.get(skey)
        if not isinstance(st, dict):
            continue
        ancs = st.get("anchors") if isinstance(st.get("anchors"), list) else []
        if not ancs:
            continue
        desc = st.get("descriptor") if isinstance(st.get("descriptor"), dict) else {}
        is_wind = desc.get("mode") == "wind_seeing"
        mats = (st.get("regime_mapping") or {}).get("matrices") or {}  # type: ignore[union-attr]
        reg_order = list((mats.get("science") or mats.get("all") or {}).get("regimes") or [])
        mem = st.get("memory") if isinstance(st.get("memory"), dict) else {}

        blocks.append(
            f'<h3 id="clusters-{skey}">{html.escape(str(st.get("label", skey)), quote=False)} '
            f'&mdash; <code>K = {len(ancs)}</code> Clusters '
            f'(<code>{html.escape(str(desc.get("label", "")), quote=False)}</code>)</h3>'
        )
        blocks.append(
            f'<p class="muted">Descriptor mode: <code>{html.escape(str(desc.get("mode", "")), quote=False)}</code> '
            f"&middot; <code>rlim = {mem.get('rlim')}</code>, <code>bw = {mem.get('bw')}</code>, "
            f"<code>&kappa; = {mem.get('kappa')}</code>"
            + (
                f" &middot; min pairwise centroid distance <code>{mem['min_cluster_dist']}</code>"
                if mem.get("min_cluster_dist") is not None
                else ""
            )
            + "</p>"
        )

        reg_hdrs = "".join(f"<th>Sci {html.escape(r)} %</th>" for r in reg_order)
        if is_wind:
            phys_hdrs = "<th>Wind |V| [m/s]</th><th>Dir [&deg;]</th><th>Vx / Vy [m/s]</th><th>σ_v / 1.5·ln(RMS)</th>"
        else:
            phys_hdrs = "<th>Centroid [d0, d1, d2, d3]</th>"

        rows: list[str] = []
        for a in ancs:
            if not isinstance(a, dict):
                continue
            col = html.escape(str(a.get("color", "#2563eb")), quote=True)
            k_id = int(a.get("k", 0))
            m_reg = html.escape(str(a.get("mapped_regime", "?")), quote=False)
            m_lbl = html.escape(str(a.get("mapped_label", "")), quote=False)
            pur = float(a.get("mapped_purity_pct", 0.0) or 0.0)
            ph_tag = "Warmup" if a.get("first_phase") == "warmup" else "Science"
            ph_badge = (
                '<span class="metric-pill metric-pill-accent">Warmup</span>'
                if a.get("first_phase") == "warmup"
                else '<span class="metric-pill">Science</span>'
            )
            ft_s = float(a.get("first_t_s", 0.0) or 0.0)
            fgt = html.escape(str(a.get("first_gt_regime", "")), quote=False)

            is_boot = bool(a.get("is_modal_bootstrap"))
            if is_wind and is_boot:
                dv = a.get("desc") or [0, 0, 0, 0]
                dtxt = ", ".join(f"{float(x):.2f}" for x in dv)
                phys_cells = (
                    '<td colspan="4"><span class="metric-pill">Modal bootstrap (pre-WL)</span> '
                    f'<span class="muted"><code>[10·AC1, ln_lo, ln_mid, ln_hi] = [{dtxt}]</code></span></td>'
                )
            elif is_wind:
                phys_cells = (
                    f'<td style="text-align:right;">{_f(a.get("wind_speed_mps"), 2)}</td>'
                    f'<td style="text-align:right;">{_f(a.get("wind_dir_deg"), 0, "&deg;")}</td>'
                    f'<td style="text-align:right;"><code>{float(a.get("vx_mps", 0)):+.1f} / {float(a.get("vy_mps", 0)):+.1f}</code></td>'
                    f'<td style="text-align:right;"><code>{float(a.get("v_std_mps", 0)):.1f} / {float(a.get("seeing_log_rms", 0)):.2f}</code></td>'
                )
            else:
                dv = a.get("desc") or [0, 0, 0, 0]
                dtxt = ", ".join(f"{float(x):.2f}" for x in dv)
                phys_cells = f"<td><code>[{dtxt}]</code></td>"

            rsh = a.get("regime_share_science_pct") if isinstance(a.get("regime_share_science_pct"), dict) else {}
            reg_cells = ""
            for r in reg_order:
                rv = float(rsh.get(r, 0.0) or 0.0)
                strong = "font-weight:700;" if rv >= 25.0 else ""
                reg_cells += f'<td style="text-align:right;{strong}"><code>{rv:.1f}%</code></td>'

            rows.append(
                "<tr>"
                f'<td><span style="display:inline-block;width:10px;height:10px;border-radius:2px;'
                f'background:{col};margin-right:6px;vertical-align:middle;"></span>'
                f"<strong><code>k={k_id}</code></strong></td>"
                f"<td><strong>{m_reg}</strong> <span class=\"muted\">({m_lbl})</span><br>"
                f'<span class="muted">Purity <code>{pur:.1f}%</code></span></td>'
                f"<td>{ph_badge} <code>t={ft_s:+.1f}s</code><br>"
                f'<span class="muted">Born in {fgt}</span></td>'
                f"{phys_cells}"
                f'<td style="text-align:right;"><strong>{_f(a.get("mean_share_science_pct"), 1, "%")}</strong> '
                f'<span class="muted">(pk {float(a.get("peak_share_science_pct", 0)):.0f}%)</span><br>'
                f'<span class="muted">Warm {float(a.get("mean_share_warmup_pct", 0)):.1f}% &middot; '
                f'Hard {float(a.get("hard_frac_science_pct", 0)):.0f}%</span></td>'
                f"{reg_cells}"
                f'<td style="text-align:right;"><code>{float(a.get("w_eff_final", 0)) / 1000.0:.2f}k</code><br>'
                f'<span class="muted">{int(a.get("cum_frames", 0)):,} fr ({float(a.get("cum_time_s", 0)):.1f}s)</span></td>'
                "</tr>"
            )

        blocks.append(
            '<div class="table-wrap"><table><thead><tr>'
            "<th>Cluster</th><th>Mapped Regime &amp; Purity</th><th>Spawn Origin</th>"
            f"{phys_hdrs}"
            "<th>Retrieval Share (Sci / Warm / Hard)</th>"
            f"{reg_hdrs}"
            "<th>Stored w_eff / Cum Frames</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        )

    return "\n".join(blocks)


def _build_per_regime_recall_section(eof_data: dict[str, object]) -> str:
    stages = eof_data.get("stages")
    if not eof_data.get("has_telemetry") or not isinstance(stages, dict) or not stages:
        return ""

    blocks: list[str] = [
        '<h2 id="eof-regime-recall">Per-Regime Activation, Warmup Memory Recall &amp; Recovery '
        f'{render_section_badges(["analysis"])}</h2>',
        "<p>Breakdown of each ground-truth atmospheric regime during the science integration: "
        "which cluster(s) were activated and in what proportion, what fraction of retrieval weight "
        "came from <strong>warmup-trained anchors</strong>, the active blended sample count "
        "<code>N<sub>eff</sub></code>, live out-of-sample predictive gain <code>OOS &Delta;Var</code>, "
        "and closed-loop wavefront / Strehl recovery.</p>",
    ]

    for skey in ("stage1", "stage2"):
        st = stages.get(skey)
        if not isinstance(st, dict):
            continue
        rm = st.get("regime_mapping") if isinstance(st.get("regime_mapping"), dict) else {}
        per_r = rm.get("per_regime") if isinstance(rm.get("per_regime"), list) else []
        if not per_r:
            continue
        anc_by_k = {
            int(a["k"]): a
            for a in (st.get("anchors") or [])
            if isinstance(a, dict) and "k" in a
        }

        rows: list[str] = []
        for seg in per_r:
            if not isinstance(seg, dict):
                continue
            rid = html.escape(str(seg.get("id", "?")), quote=False)
            rlbl = html.escape(str(seg.get("label", "")), quote=False)
            t0 = float(seg.get("t_start_s", 0.0) or 0.0)
            t1 = float(seg.get("t_end_s", 0.0) or 0.0)
            cond = (
                f"{float(seg.get('seeing_arcsec', 0.8)):.2f}&Prime;, "
                f"{float(seg.get('wind_spd_scale', 1.0)):.2f}&times;, "
                f"{float(seg.get('wind_rot_deg', 0.0)):+.0f}&deg;"
            )
            chips: list[str] = []
            for tc in seg.get("top_clusters") or []:
                if not isinstance(tc, dict):
                    continue
                kk = int(tc.get("k", 0))
                col = html.escape(str((anc_by_k.get(kk) or {}).get("color", "#2563eb")), quote=True)
                wflag = "W" if tc.get("warmup_born") else "S"
                chips.append(
                    f'<span style="display:inline-flex;align-items:center;gap:4px;margin:1px 4px 1px 0;">'
                    f'<span style="width:8px;height:8px;border-radius:2px;background:{col};display:inline-block;"></span>'
                    f"<code>k={kk}({wflag}): {float(tc.get('share_pct', 0)):.1f}%</code></span>"
                )
            mix_html = "".join(chips) if chips else "&mdash;"
            wrec = float(seg.get("warmup_recalled_share_pct", 0.0) or 0.0)
            neff = float(seg.get("science_mean_w_emp", 0.0) or 0.0)
            oos_vr = seg.get("science_mean_oos_vr_pct")
            ovf = seg.get("science_mean_overfit_ratio")
            oos_cell = (
                f"<strong><code>{float(oos_vr):.1f}%</code></strong>"
                + (f' <span class="muted">(ovf {float(ovf):.2f})</span>' if isinstance(ovf, (int, float)) else "")
                if isinstance(oos_vr, (int, float))
                else "&mdash;"
            )
            wfe_s1 = seg.get("wfe_stg1_rms_nm")
            wfe_fn = seg.get("wfe_final_rms_nm")
            tr_fn = seg.get("trans_2s_final_rms_nm")
            st_fn = seg.get("steady_final_rms_nm")
            vsr = seg.get("vis_final_sr_mean")
            nsr = seg.get("nir_final_sr_mean")
            opt_parts: list[str] = []
            if isinstance(wfe_fn, (int, float)):
                tr_str = (
                    f" (2s {float(tr_fn):.0f} / ss {float(st_fn):.0f})"
                    if isinstance(tr_fn, (int, float)) and isinstance(st_fn, (int, float))
                    else ""
                )
                opt_parts.append(f"Final <code>{float(wfe_fn):.1f} nm</code>{tr_str}")
            elif isinstance(wfe_s1, (int, float)):
                opt_parts.append(f"Stg1 <code>{float(wfe_s1):.1f} nm</code>")
            if isinstance(nsr, (int, float)):
                opt_parts.append(
                    f"H <code>{float(nsr) * 100:.1f}%</code>"
                    + (f" / Vis <code>{float(vsr) * 100:.1f}%</code>" if isinstance(vsr, (int, float)) else "")
                )
            opt_cell = "<br>".join(opt_parts) if opt_parts else "&mdash;"

            rows.append(
                "<tr>"
                f"<td><strong>{rid}</strong> ({rlbl})<br><span class=\"muted\"><code>{t0:.1f}..{t1:.1f} s</code> &middot; {cond}</span></td>"
                f"<td>{mix_html}</td>"
                f'<td style="text-align:right;"><strong><code>{wrec:.1f}%</code></strong></td>'
                f'<td style="text-align:right;"><code>{neff / 1000.0:.1f}k</code></td>'
                f'<td style="text-align:right;">{oos_cell}</td>'
                f"<td>{opt_cell}</td>"
                "</tr>"
            )

        blocks.append(
            f"<h3>{html.escape(str(st.get('label', skey)), quote=False)}</h3>"
            '<div class="table-wrap"><table><thead><tr>'
            "<th>Ground-Truth Regime &amp; Window</th>"
            "<th>Active Retrieval Mix &pi;<sub>k</sub></th>"
            "<th>Warmup Recall</th>"
            "<th>Active N<sub>eff</sub></th>"
            "<th>Live OOS &Delta;Var</th>"
            "<th>Closed-Loop Recovery</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        )

    return "\n".join(blocks)


def _build_validity_and_xfer_section(eof_data: dict[str, object]) -> str:
    """Render Filter-Validity & KxK Gram Transfer-Loss section when validity telemetry is present."""
    stages = eof_data.get("stages")
    stages = stages if isinstance(stages, dict) else {}
    sl = eof_data.get("selflearn")
    sl = sl if isinstance(sl, dict) else None

    blocks: list[str] = []
    has_any = False

    for skey, title in (
        ("stage1", "Stage 1 (AO3k 1 kHz)"),
        ("stage2", "Stage 2 (SCExAO 2 kHz)"),
    ):
        st = stages.get(skey)
        if not isinstance(st, dict):
            continue
        val = st.get("validity")
        if not isinstance(val, dict):
            continue
        xmat = val.get("xfer_asym_pct")
        has_flags = any(
            bool(val.get(k)) for k in ("act_scale", "merge_on", "bw_adapt", "metric_adapt")
        )
        has_mat = isinstance(xmat, list) and len(xmat) >= 2
        if not has_flags and not has_mat:
            continue
        has_any = True

        bmr = val.get("best_merge_ratio", -1.0)
        bmr_s = f"{float(bmr):.2f}" if isinstance(bmr, (int, float)) and float(bmr) >= 0 else "&mdash;"
        summary = (
            f"<h3>{title} &middot; Online Filter Validity</h3>\n"
            f'<p class="muted">'
            f"Actuator-shift scaling: <code>{'ON' if val.get('act_scale') else 'OFF'}</code> &middot; "
            f"Covariance merge: <code>{'ON' if val.get('merge_on') else 'OFF'}</code> "
            f"(<code>{int(val.get('merges_done', 0) or 0)}</code> merged) &middot; "
            f"Adaptive bandwidth: <code>{'ON' if val.get('bw_adapt') else 'OFF'}</code> "
            f"(<code>eff_bw={float(val.get('eff_bw', 0.0) or 0.0):.3f}</code>) &middot; "
            f"Learned distance weights: <code>{'ON' if val.get('metric_adapt') else 'OFF'}</code> &middot; "
            f"Intrinsic <code>K*(5%)={int(val.get('intrinsic_k5', 0) or 0)}</code> &middot; "
            f"Best pair merge ratio: <code>{bmr_s}</code>"
            f"</p>"
        )
        blocks.append(summary)

        if has_mat:
            k_n = len(xmat)
            hdr = "".join(f'<th style="text-align:right;">Eval k={j}</th>' for j in range(k_n))
            trows: list[str] = []
            for i, row in enumerate(xmat):
                cells: list[str] = []
                for j, v_raw in enumerate(row):
                    v = float(v_raw)
                    if i == j:
                        cells.append('<td style="text-align:right;color:#94a3b8;">0.0%</td>')
                    else:
                        alpha = min(0.55, max(0.0, v / 40.0))
                        bg = f"rgba(234,88,12,{alpha:.2f})" if v >= 5.0 else f"rgba(34,197,94,{min(0.25, v / 20.0):.2f})"
                        cells.append(
                            f'<td style="text-align:right;background:{bg};"><code>+{v:.1f}%</code></td>'
                        )
                trows.append(f"<tr><td><strong>Train k={i}</strong></td>{''.join(cells)}</tr>")
            blocks.append(
                '<div class="table-wrap"><table><thead><tr>'
                f"<th>Cross-Regime Transfer Loss &Delta;L(i&rarr;j) [% ZOH var]</th>{hdr}"
                f"</tr></thead><tbody>{''.join(trows)}</tbody></table></div>"
            )

    if sl and sl.get("enabled"):
        kmax_sl = int(sl.get("kmax", 16) or 16)
        sl_rows: list[str] = []
        for s_lbl, s_key in (("Stage 1 (AO3k)", "stage1"), ("Stage 2 (SCExAO)", "stage2")):
            slx = sl.get(s_key) if isinstance(sl.get(s_key), dict) else {}
            if slx and any(k in slx for k in ("merges_done", "eff_bw", "intrinsic_k5")):
                bmrx = slx.get("best_merge_ratio", -1.0)
                bmrx_s = (
                    f"{float(bmrx):.2f}"
                    if isinstance(bmrx, (int, float)) and float(bmrx) >= 0
                    else "&mdash;"
                )
                sl_rows.append(
                    f'<p class="muted"><strong>{s_lbl}</strong>: '
                    f"Clusters <code>K={int(slx.get('n_clusters', 0) or 0)}/{kmax_sl}</code> &middot; "
                    f"Intrinsic <code>K*(5%)={int(slx.get('intrinsic_k5', 0) or 0)}</code> &middot; "
                    f"Merges: <code>{int(slx.get('merges_done', 0) or 0)}</code> &middot; "
                    f"Effective BW: <code>{float(slx.get('eff_bw', 0.0) or 0.0):.3f}</code> &middot; "
                    f"Split score: <code>{float(slx.get('split_score', 0.0) or 0.0):.3f}</code> &middot; "
                    f"Best merge ratio: <code>{bmrx_s}</code> &middot; "
                    f"Held-out &Delta;Var: <code>L0={float(slx.get('oos_vr_l0_pct', 0.0) or 0.0):+.2f}%</code>, "
                    f"<code>Tot={float(slx.get('oos_vr_tot_pct', 0.0) or 0.0):+.2f}%</code>"
                    "</p>"
                )
        if sl_rows:
            has_any = True
            blocks.append(
                "<h3>Cascaded Self-Learning Regime Atlas Validity</h3>\n"
                + "\n".join(sl_rows)
            )

    if not has_any:
        return ""
    return (
        '<h2 id="eof-validity-xfer">Filter Validity Range &amp; Cross-Regime Transfer-Loss Matrix '
        f'{render_section_badges(["analysis", "loop_operation"])}</h2>\n'
        + "\n".join(blocks)
    )


def _build_config_and_core_metrics_table(
    eof_data: dict[str, object],
    run_opts: dict[str, object] | None = None,
) -> str:
    pc = eof_data.get("predictive_control")
    pc = pc if isinstance(pc, dict) else {}
    cfg = eof_data.get("config")
    cfg = cfg if isinstance(cfg, dict) else {}
    ro = run_opts if isinstance(run_opts, dict) else {}
    mw = eof_data.get("modalwhite")
    mw = mw if isinstance(mw, dict) else {}

    def _cget(key: str, default: object = None) -> object:
        for src in (cfg, ro, pc):
            v = src.get(key)
            if v is not None and v != "":
                return v
        return default

    def _bool_lbl(val: object) -> str:
        if val is None or val == "":
            return "?"
        return (
            "ON"
            if str(val).strip().lower() not in ("0", "false", "off", "no", "none")
            else "OFF"
        )

    s1 = pc.get("stage1") if isinstance(pc.get("stage1"), dict) else {}
    s2 = pc.get("stage2") if isinstance(pc.get("stage2"), dict) else {}
    if not s1 and not s2:
        return ""

    def _row(label: str, v1: str, v2: str, note: str = "") -> str:
        return (
            f"<tr><td><strong>{label}</strong></td>"
            f'<td style="text-align:right;">{v1}</td>'
            f'<td style="text-align:right;">{v2}</td>'
            f'<td class="muted">{note}</td></tr>'
        )

    def _sv(st: dict[str, object], key: str, digits: int = 3, suffix: str = "") -> str:
        return _f(st.get(key), digits, suffix) if st else "&mdash;"

    hl1 = int(_cget("pf_gram_halflife", 0) or 0)
    hl2 = int(_cget("pf_gram_halflife2", hl1) or 0)
    r1 = float(s1.get("loop_rate_hz", 1000.0) or 1000.0)
    r2 = float(s2.get("loop_rate_hz", 2000.0) or 2000.0)

    mw1 = _mw_stage_dict(mw, "stage1")
    mw2 = _mw_stage_dict(mw, "stage2")

    zoh1 = _bool_lbl(_cget("pf_zoh_ridge", "ON"))
    zoh2_raw = _cget("pf_zoh_ridge2")
    zoh2 = _bool_lbl(zoh2_raw if zoh2_raw is not None else _cget("pf_zoh_ridge"))
    blend_mode = html.escape(str(_cget("pf_blend_mode", "convex")), quote=False)
    diff_basis_lbl = _bool_lbl(_cget("pf_diff_basis", 0))
    diff_nmode = int(_cget("pf_diff_nmode", 0) or 0)
    diff_order = int(_cget("pf_diff_order", 0) or 0)
    diff_extra = f" (n={diff_nmode}, P={diff_order})" if diff_nmode > 0 else ""

    cm1_on = _bool_lbl(_cget("cmodes_enable", 0)) == "ON"
    cm2_on = _bool_lbl(_cget("cmodes_stage2", 0)) == "ON"
    cm_nb = int(_cget("cmodes_nbmode", 128) or 128)
    cm_nt = int(_cget("cmodes_nbnotch", 16) or 16)
    cm_ord = int(_cget("cmodes_order", 96) or 96)
    cm1_cell = f"<code>ON (M={cm_nb}, notch={cm_nt}, AR({cm_ord}))</code>" if cm1_on else "<code>OFF</code>"
    cm2_cell = (
        (f"<code>ON (M={cm_nb}, notch={cm_nt}, AR({cm_ord}))</code>" if cm2_on else "<code>OFF</code>")
        if s2
        else "&mdash;"
    )

    is_trans_ui = bool(int(_cget("pf_trans", 0) or 0))
    if is_trans_ui:
        tk_ui = _cget("pf_trans_k", 64)
        tnlo_ui = _cget("pf_trans_nlo", 16)
        tp_ui = _cget("pf_order", "?")
        basis_lbl = "Translation Basis / Order P"
        basis_c1 = f"<code>[Self,Dx,Dy] K={tk_ui}, Nlo={tnlo_ui}, P={tp_ui}</code>"
        basis_c2 = basis_c1 if s2 else "&mdash;"
        basis_desc = "Block-free RKHS (Dx,Dy) basis + wind-anchored physics Gram"
    else:
        basis_lbl = "Block Size B / Order P"
        basis_c1 = f"<code>B={_cget('pf_blocksize', '?')}, P={_cget('pf_order', '?')}</code>"
        basis_c2 = basis_c1 if s2 else "&mdash;"
        basis_desc = "Coupled modes per VAR(P) block"

    rows = [
        _row(
            basis_lbl,
            basis_c1,
            basis_c2,
            basis_desc,
        ),
        _row(
            "PSOL Latency / WFSfact",
            f"<code>{float(s1.get('pflatency_fr', 0)):.3f} fr ({float(s1.get('pflatency_ms', 0)):.2f} ms)</code> / <code>{float(s1.get('wfsfact', 1)):.3f}</code>" if s1 else "&mdash;",
            f"<code>{float(s2.get('pflatency_fr', 0)):.3f} fr ({float(s2.get('pflatency_ms', 0)):.2f} ms)</code> / <code>{float(s2.get('wfsfact', 1)):.3f}</code>" if s2 else "&mdash;",
            "Identified in-loop by mfilt.testOL",
        ),
        _row(
            "Mix / Ridge λ / ZOH Shrinkage",
            f"<code>{_cget('pf_mix', '?')}</code> / <code>{_cget('pf_reg', '?')}</code> / <code>{zoh1}</code>",
            f"<code>{_cget('pf_mix2', _cget('pf_mix', '?'))}</code> / <code>{_cget('pf_reg2', _cget('pf_reg', '?'))}</code> / <code>{zoh2}</code>" if s2 else "&mdash;",
            "Shrinkage toward ZOH (or zero when OFF)",
        ),
        _row(
            "Blend Mode / --pf-diff-basis",
            f"<code>{blend_mode}</code> / <code>{diff_basis_lbl}{diff_extra}</code>",
            (f"<code>{blend_mode}</code> / <code>{diff_basis_lbl}{diff_extra}</code>") if s2 else "&mdash;",
            "Modalfilter PF mixing law (parallel vs convex) &amp; unified .diff_basis low-order drift handling",
        ),
        _row(
            "Inner CMODES Rotation &amp; Notch",
            cm1_cell,
            cm2_cell,
            "Decoupled inner Q rotation + selective AR(P) vibration notch (mlt-cmodes)",
        ),
        _row(
            "EOF/MEM Gram Half-Life",
            f"<code>{hl1:,} fr ({hl1 / r1:.1f} s)</code>" if hl1 > 0 else "<code>OFF (sliding)</code>",
            (f"<code>{hl2:,} fr ({hl2 / r2:.1f} s)</code>" if hl2 > 0 else "<code>OFF (sliding)</code>") if s2 else "&mdash;",
            "Exponential forgetting horizon of stored Gram matrices",
        ),
        _row(
            "EOF/REG (K_max, κ, bw, rlim)",
            f"<code>K_max={cfg.get('pf_regime_kmax', 0)}, κ={cfg.get('pf_regime_kappa', 0.03)}, bw={cfg.get('pf_regime_bw', 3.5)}, rlim={cfg.get('pf_regime_rlim', 4.5)}</code>"
            + (" (<code>act</code>)" if cfg.get("pf_regime_act_scale") else " (<code>m/s</code>)"),
            f"<code>K={s2.get('regime_k', 0)} used, cur_k={s2.get('regime_cur_k', -1)}</code>" if s2 else "&mdash;",
            "Gaussian blend kernel & new-cluster spawn distance",
        ),
        _row(
            "Validity Control (Merge / BW / K*5%)",
            (
                f"<code>mrg={s1.get('regime_merges', 0)}</code>, <code>eff_bw={float(s1.get('regime_eff_bw', 0) or 0):.3f}</code>, <code>K*5={s1.get('regime_k5', 0)}</code>"
                if (cfg.get("pf_regime_merge") or cfg.get("pf_regime_bw_adapt") or s1.get("regime_k5"))
                else "<code>legacy static</code>"
            ),
            (
                (
                    f"<code>mrg={s2.get('regime_merges', 0)}</code>, <code>eff_bw={float(s2.get('regime_eff_bw', 0) or 0):.3f}</code>, <code>K*5={s2.get('regime_k5', 0)}</code>"
                    if (cfg.get("pf_regime_merge") or cfg.get("pf_regime_bw_adapt") or s2.get("regime_k5"))
                    else "<code>legacy static</code>"
                )
                if s2
                else "&mdash;"
            ),
            "Closed-form Gram merge, 4-BW causal OOS ladder, & complete-linkage K*(5%)",
        ),
        _row(
            "Physics Prior & WL Switches",
            f"<code>active={s1.get('phys_active', 0)}</code>, <code>n_prior={cfg.get('pf_n_prior', 0)}</code>, <code>sw={s1.get('wl_switches', 0)}</code>" if s1 else "&mdash;",
            f"<code>active={s2.get('phys_active', 0)}</code>, <code>sw={s2.get('wl_switches', 0)}</code>" if s2 else "&mdash;",
            f"Frozen-flow wind-layer prior (switch decay={cfg.get('pf_wl_switch_decay', 0.2)})",
        ),
        _row(
            "Updates / N_train / N_eff",
            f"<code>{s1.get('n_eof_updates', 0)}/{s1.get('n_updates', 0)}</code> &middot; <code>{s1.get('n_samples', 0):,}</code> / <code>{float(s1.get('eff_samples', 0)):,.0f}</code>" if s1 else "&mdash;",
            f"<code>{s2.get('n_eof_updates', 0)}/{s2.get('n_updates', 0)}</code> &middot; <code>{s2.get('n_samples', 0):,}</code> / <code>{float(s2.get('eff_samples', 0)):,.0f}</code>" if s2 else "&mdash;",
            "EOF solves / total solves; sliding cap vs effective memory",
        ),
        _row(
            "In-Win / OOS ΔVar [%]",
            f"<code>{float(s1.get('var_red_pct', 0)):.1f}%</code> / <strong><code>{float(s1.get('var_red_oos_pct', 0)):.1f}%</code></strong>" if s1 else "&mdash;",
            f"<code>{float(s2.get('var_red_pct', 0)):.1f}%</code> / <strong><code>{float(s2.get('var_red_oos_pct', 0)):.1f}%</code></strong>" if s2 else "&mdash;",
            "Variance reduction vs zero-order hold (ZOH)",
        ),
        _row(
            "Overfit Ratio / Off-Diag Energy",
            f"{_sv(s1, 'overfit_ratio', 3)} / <code>{float(s1.get('offdiag_frac', 0)) * 100:.1f}%</code>" if s1 else "&mdash;",
            f"{_sv(s2, 'overfit_ratio', 3)} / <code>{float(s2.get('offdiag_frac', 0)) * 100:.1f}%</code>" if s2 else "&mdash;",
            "OOS/in-sample RMS ratio (~1.0 ideal); cross-mode coupling energy",
        ),
        _row(
            "Residual Whiteness / Timeouts",
            f"{_format_mw_summary_cell(mw1)} / <code>{s1.get('timeout_cnt', 0)}</code>" if s1 else "&mdash;",
            f"{_format_mw_summary_cell(mw2)} / <code>{s2.get('timeout_cnt', 0)}</code>" if s2 else "&mdash;",
            "Post-latency temporal correlation tcorr_b0 (ideal=1.0), cross-mode xmode_b0, held-out predictable WFE &amp; alerts; sync timeouts",
        ),
    ]

    return (
        '<h2 id="eof-config-summary">EOF Predictor Configuration &amp; Core Metrics '
        f'{render_section_badges(["calibration", "loop_operation"])}</h2>\n'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Parameter / Metric</th><th>Stage 1 (AO3k 1 kHz)</th>"
        "<th>Stage 2 (SCExAO 2 kHz)</th><th>Role / Interpretation</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _build_figures_section(
    out_slug_dir: Path,
    dyn_charts: dict[str, dict[str, object]] | None = None,
) -> tuple[str, bool]:
    figs = [
        "eof_mem_reg_summary_3x2.png",
        "modal_ctrl_dynamics_3x2.png",
        "predictive_control_summary_2x2.png",
        "eof_pf_matrix_3d.png",
        "eof_pf_lag_slices.png",
    ]
    cards: list[str] = []
    used_dyn = False
    for fname in figs:
        if not (out_slug_dir / fname).is_file():
            continue
        raw_cap = friendly_figure_caption(fname)
        if dyn_charts and fname in dyn_charts:
            used_dyn = True
            cards.append(render_dynamic_figure_card(raw_cap, fname, dyn_charts[fname], alt_txt=raw_cap))
        else:
            cap = html.escape(raw_cap, quote=False)
            cards.append(
                f'<figure class="report-figure">'
                f'<a href="{fname}" class="lightbox-trigger" data-caption="{html.escape(raw_cap, quote=True)}" target="_blank" rel="noopener">'
                f'<img src="{fname}" alt="{cap}" loading="lazy"></a>'
                f"<figcaption>{cap}</figcaption></figure>"
            )
    if not cards:
        return "", False
    return (
        '<h2 id="eof-diagnostic-figures">EOF Predictor Diagnostic Figures '
        f'{render_section_badges(["analysis"])}</h2>\n'
        + "\n".join(cards)
    ), used_dyn


def _build_files_section(out_slug_dir: Path) -> str:
    candidates = [
        ("eof_regime_summary.json", "Full EOF/MEM & EOF/REG cluster library, mapping matrices & per-chunk trace (JSON)"),
        ("eof_regime_trace_stg1.csv", "Stage 1 (AO3k) per-chunk cluster retrieval proportions, w_eff, descriptor & OOS gain (CSV)"),
        ("eof_regime_trace_stg2.csv", "Stage 2 (SCExAO) per-chunk cluster retrieval proportions, w_eff, descriptor & OOS gain (CSV)"),
        ("pf_stats.json", "Final predictive-control FPS telemetry snapshot (JSON)"),
        ("modalopt_stats.json", "Coordinated ModalOpt final per-stage summary (JSON)"),
        (
            "mopt_ctrl_diag_meta.json",
            "Combined loop gain, 0-dB BW & leak DC fraction history metadata (JSON)",
        ),
        ("regime_schedule.json", "Ground-truth warmup & science atmospheric regime schedule (JSON)"),
        ("modalwhite_stats.json", "Closed-loop modal residual whiteness diagnostics (JSON)"),
        ("modalwhite_stg1_info.txt", "Stage-1 cacao-fpsexec-modalwhite full FPS parameter dump (TXT)"),
        ("modalwhite_stg2_info.txt", "Stage-2 cacao-fpsexec-modalwhite full FPS parameter dump (TXT)"),
    ]
    rows: list[str] = []
    for fname, desc in candidates:
        p = out_slug_dir / fname
        if not p.is_file():
            continue
        sz = human_bytes(p.stat().st_size)
        rows.append(
            f'<tr><td><a href="{fname}"><code>{fname}</code></a></td>'
            f"<td>{desc}</td>"
            f'<td style="text-align:right;"><code>{sz}</code></td></tr>'
        )
    if not rows:
        return ""
    return (
        '<h2 id="eof-artifacts">EOF Telemetry &amp; Data Artifacts</h2>\n'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>File</th><th>Description</th><th>Size</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _build_metric_reference() -> str:
    return (
        '<h2 id="eof-metric-definitions">EOF/MEM &amp; EOF/REG Mathematical Reference</h2>\n'
        "<ul>\n"
        "<li><strong>EOF/MEM (Decayed Covariance Memory)</strong>: Instead of discarding data outside "
        "a fixed sliding buffer <code>NBtrain</code>, each cluster maintains exponentially decayed "
        "covariance matrices <code>G<sub>xx,k</sub> &larr; &gamma; G<sub>xx,k</sub> + X<sup>T</sup>X</code>, "
        "<code>G<sub>xy,k</sub> &larr; &gamma; G<sub>xy,k</sub> + X<sup>T</sup>Y</code>, with "
        "<code>&gamma; = 2<sup>&minus;&Delta;N / H</sup></code> where <code>H</code> is "
        "<code>cov_halflife</code>. Effective sample weight <code>w<sub>eff,k</sub></code> "
        "accumulates across all visits to that regime.</li>\n"
        "<li><strong>EOF/REG (Multi-Regime Cluster Library)</strong>: Every fresh training slice "
        "computes a 4D physical regime descriptor <code>d(t)</code> — in wind mode, "
        "<code>[v&#772;<sub>x</sub>, v&#772;<sub>y</sub>, &sigma;<sub>v</sub>, 1.5&middot;ln(RMS<sub>mid</sub>)]</code> "
        "from <code>mlt-windlayers</code> + mid-order PSOL modes. If the nearest anchor exceeds "
        "Euclidean radius <code>rlim</code> and <code>K &lt; K<sub>max</sub></code>, a new cluster is "
        "spawned; otherwise the nearest anchor absorbs the slice and updates its centroid via EMA.</li>\n"
        "<li><strong>Gaussian Kernel Retrieval Share (&pi;<sub>k</sub>(t))</strong>: At solve time, "
        "each stored cluster receives similarity weight "
        "<code>w<sub>k</sub> = &kappa; + (1&minus;&kappa;) exp(&minus;||d(t)&minus;c<sub>k</sub>||<sup>2</sup> / (2&middot;bw<sup>2</sup>))</code>, "
        "blending <code>G<sub>eff</sub> = &Sigma;<sub>k</sub> w<sub>k</sub> G<sub>k</sub></code> with "
        "effective active sample count <code>N<sub>eff</sub>(t) = &Sigma;<sub>k</sub> w<sub>k</sub> w<sub>eff,k</sub></code> "
        "and normalized retrieval proportion "
        "<code>&pi;<sub>k</sub>(t) = (w<sub>k</sub> w<sub>eff,k</sub>) / N<sub>eff</sub>(t)</code>.</li>\n"
        "<li><strong>Warmup Memory Recall</strong>: Fraction of science-phase retrieval mass "
        "<code>&Sigma;<sub>k &isin; warmup</sub> &pi;<sub>k</sub>(t)</code> contributed by clusters "
        "created during warmup, verifying that prior regime training is immediately recalled when "
        "each atmospheric regime returns.</li>\n"
        "<li><strong>Held-Out &Delta;Var &amp; Overfit Ratio</strong>: Out-of-sample variance reduction "
        "evaluates the newly solved filter on unseen incoming frames before folding them into the "
        "covariance memory; an overfit ratio <code>RMS<sub>heldout</sub> / RMS<sub>in</sub> &approx; 1.0</code> "
        "confirms well-regularized generalization.</li>\n"
        "<li><strong>Unified Difference-Space Basis (<code>.diff_basis</code> / <code>--pf-diff-basis</code>)</strong>: "
        "Re-parameterizes the lagged modal regressors around the present frame "
        "<code>[a(t), &Delta;a(t), &hellip;, &Delta;a(t&minus;P+2)]</code> so damping "
        "regularizes velocity increments without pulling slow low-order drift or DC modes toward zero, "
        "eliminating steady-state DC attenuation under strong non-stationary petaling or slow wind.</li>\n"
        "<li><strong>Filter Validity (<code>mlt-pfvalid</code>) &amp; Actuator-Crossing Shift Scaling</strong>: When "
        "<code>regime_act_scale=ON</code>, wind descriptors are normalized to dimensionless "
        "actuator-crossing shifts <code>v&middot;&tau;<sub>lat</sub>/d<sub>act</sub></code> "
        "paired with <code>ln(RMS<sub>mid</sub>)</code>. From stored covariance matrices alone, "
        "<code>mkEOFPF</code> and <code>milk-fpsexec-mlt-pfvalid</code> compute the exact "
        "<code>K&times;K</code> asymmetric cross-regime transfer-loss "
        "matrix <code>&Delta;L(i&rarr;j) = tr((W<sub>i</sub>&minus;W<sub>j</sub>)<sup>T</sup> G<sub>j</sub> (W<sub>i</sub>&minus;W<sub>j</sub>)) / ZOH<sub>j</sub></code>, "
        "evicts modal-bootstrap orphans, merges statistically redundant cluster pairs, refines per-axis "
        "regime-distance weights via non-negative least squares<a href=\"#eof-fn-1\"><sup>[1]</sup></a>, and "
        "adapts blending bandwidth continuously via online exponential-weight blending<a href=\"#eof-fn-2\"><sup>[2]</sup></a>.</li>\n"
        "</ul>\n"
        "<h3>Footnotes &amp; References</h3>\n"
        '<ol class="muted">\n'
        '<li id="eof-fn-1">C. L. Lawson &amp; R. J. Hanson (1974), <em>Solving Least Squares Problems</em>, Prentice-Hall &mdash; active-set non-negative least squares (NNLS) used for online regime-distance weight calibration.</li>\n'
        '<li id="eof-fn-2">Y. Freund &amp; R. E. Schapire (1997), <em>"A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting,"</em> J. Comput. Syst. Sci. 55(1), 119&ndash;139 &mdash; exponential-weight (Hedge) online blending across the 4-bandwidth ladder.</li>\n'
        '<li id="eof-fn-3">O. Guyon &amp; J. R. Males (2017), <em>"Adaptive Optics Predictive Control with Empirical Orthogonal Functions (EOFs),"</em> arXiv:1707.00570.</li>\n'
        "</ol>"
    )


def _build_modalwhite_section(
    *,
    eof_data: dict[str, object],
    eof_md: str,
    out_slug_dir: Path,
    hierarchy: dict[str, object],
    has_compute_report: bool,
    has_modalwhite_report: bool = False,
) -> str:
    """Build the dedicated Closed-Loop Modal Whiteness Audit section for <slug>/eof.html."""
    mw = eof_data.get("modalwhite")
    mw1 = _mw_stage_dict(mw, "stage1")
    mw2 = _mw_stage_dict(mw, "stage2")
    has_struct = isinstance(mw1.get("tcorr_b0"), (int, float)) or isinstance(
        mw2.get("tcorr_b0"), (int, float)
    )
    mw_fig = "modalwhite_summary_2x2.png"
    has_fig = (out_slug_dir / mw_fig).is_file()

    if not has_struct:
        mw_md = extract_modalwhite_markdown(eof_md)
        if not mw_md and not has_fig:
            return ""
        parts: list[str] = []
        if mw_md:
            mw_ctx = RenderContext(
                out_slug_dir,
                has_compute_report=has_compute_report,
                is_simulation=True,
            )
            md_html, _ = convert_markdown_to_html(mw_md, mw_ctx, {})
            parts.append(md_html)
        if has_fig and mw_fig not in "\n".join(parts):
            raw_cap = friendly_figure_caption(mw_fig)
            cap = html.escape(raw_cap, quote=False)
            parts.append(
                f'<figure class="report-figure">'
                f'<a href="{mw_fig}" class="lightbox-trigger" data-caption="{html.escape(raw_cap, quote=True)}" target="_blank" rel="noopener">'
                f'<img src="{mw_fig}" alt="{cap}" loading="lazy"></a>'
                f"<figcaption>{cap}</figcaption></figure>"
            )
        return "\n\n".join(parts)

    stage_rows: list[str] = []
    for st_lbl, st in (("Stage 1 (<code>AO3k</code>)", mw1), ("Stage 2 (<code>SCExAO</code>)", mw2)):
        if not st or not isinstance(st.get("tcorr_b0"), (int, float)):
            continue
        recov_nm = float(st.get("pred_wfe_nm", 0.0) or 0.0)
        recov_pct = float(st.get("pred_var_pct", 0.0) or 0.0)
        b0_recov = float(st.get("b0_pred_wfe_nm", 0.0) or 0.0)
        wu_recov = float(st.get("dm_pred_wfe_nm", 0.0) or 0.0)
        flags = int(st.get("alert_flags", 0) or 0)
        flag_cls = "pcg-tag-ok" if flags == 0 else "pcg-tag-warn"
        flag_txt = html.escape(_mw_alert_label(flags), quote=False)
        stage_rows.append(
            "<tr>"
            f"<td><strong>{st_lbl}</strong></td>"
            f'<td style="text-align:right;"><code>{int(st.get("n_samples", 0)):,}</code> / <code>d={int(st.get("causal_lag", 0))}</code></td>'
            f'<td style="text-align:right;"><code>{float(st.get("wfs_rms_nm", 0.0)):.2f}</code></td>'
            f'<td style="text-align:right;"><strong><code>{float(st.get("tcorr_b0", 0.0)):.2f}</code></strong> <span class="muted">(all {float(st.get("tcorr_all", 0.0)):.2f}, lo20 {float(st.get("tcorr_lo20", 0.0)):.2f}, long {float(st.get("tcorr_longlag_b0", 0.0)):.2f})</span></td>'
            f'<td style="text-align:right;"><code>{float(st.get("xmode_b0", 0.0)):.2f}</code> / <code>{float(st.get("xblk_b01", 0.0)):.2f}</code></td>'
            f'<td style="text-align:right;"><code>{float(st.get("acf_lagd_b0", 0.0)):+.4f}</code> <span class="muted">({float(st.get("lag_drop_b0", 0.0)):.2f}&times;)</span></td>'
            f'<td style="text-align:right;"><code>{float(st.get("wfs_dm_corr_lo20", 0.0)):+.4f}</code> / <code>{float(st.get("wfs_dm_leak_lo20", 0.0)):.2f}</code></td>'
            f'<td style="text-align:right;"><strong><code>{recov_nm:.2f} nm</code></strong> <code>({recov_pct:.2f}%)</code> <span class="muted">B0 {b0_recov:.2f} &middot; DM-pred {wu_recov:.2f}</span></td>'
            f'<td style="text-align:center;"><span class="{flag_cls}"><code>{flag_txt}</code></span></td>'
            "</tr>"
        )

    fig_html = ""
    if has_fig:
        raw_cap = friendly_figure_caption(mw_fig)
        cap = html.escape(raw_cap, quote=False)
        fig_html = (
            f'\n<figure class="report-figure">'
            f'<a href="{mw_fig}" class="lightbox-trigger" data-caption="{html.escape(raw_cap, quote=True)}" target="_blank" rel="noopener">'
            f'<img src="{mw_fig}" alt="{cap}" loading="lazy"></a>'
            f"<figcaption>{cap}</figcaption></figure>"
        )

    staged_slugs = {
        str(m.get("slug", ""))
        for m in (hierarchy.get("all_metas") or [])
        if isinstance(m, dict)
    }
    has_mw_report = (
        "modalwhite_report" in staged_slugs
        or (out_slug_dir.parent / "modalwhite_report" / "index.html").is_file()
    )
    mw_tab_ref = (
        '<a href="modalwhite.html"><strong>Open Full Modal Whiteness Report &rarr;</strong></a> &middot; '
        if has_modalwhite_report
        else ""
    )
    mw_rep_ref = (
        '<a href="../modalwhite_report/index.html"><strong>Modal Whiteness Technical Study</strong></a> &middot; '
        if has_mw_report
        else ""
    )

    return (
        '<h2 id="closed-loop-modal-whiteness-audit">Closed-Loop Modal Whiteness Audit '
        '(<code>cacao-fpsexec-modalwhite</code>) '
        f'{render_section_badges(["analysis"])}</h2>\n'
        "<p>Controller-agnostic post-latency temporal correlation (<code>tcorr_b0</code>), "
        "parameter-free cross-mode coupling (<code>xmode_b0</code>), held-out (2-fold chronological) "
        "predictable residual WFE, and WFS&ndash;DM leakage diagnostics. "
        f'{mw_tab_ref}{mw_rep_ref}<a href="../algorithms/white/index.html"><code>WHITE</code> algorithm specification</a>.</p>\n'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Loop Stage</th>"
        "<th><code>N</code> / <code>causal_lag</code></th>"
        "<th>WFS RMS [nm]</th>"
        "<th>Temporal Corr <code>tcorr_b0</code> (all / lo20 / long-lag)</th>"
        "<th>Cross-Mode <code>xmode_b0</code> (B0 / B0&times;B1)</th>"
        "<th><code>acf_lagd_b0</code> (Drop)</th>"
        "<th>WFS&ndash;DM Corr / Leak</th>"
        "<th>Predictable WFE [nm] (<code>% var</code>)</th>"
        "<th>Alert Flags</th>"
        f"</tr></thead><tbody>{''.join(stage_rows)}</tbody></table></div>"
        f"{fig_html}"
    )


def build_sim_eof_html(
    *,
    slug: str,
    title: str,
    domain_id: str,
    hierarchy: dict[str, object],
    eof_data: dict[str, object],
    eof_pf_data: dict[str, object] | None,
    out_slug_dir: Path,
    has_compute_report: bool,
    has_pyrwfs_report: bool = False,
    has_modalwhite_report: bool = False,
    has_modalbudget_report: bool = False,
    updated_utc: str,
    dynamic_charts: dict[str, dict[str, object]] | None = None,
    eof_md: str = "",
) -> str:
    """Build the dedicated EOF Predictor sub-page (<slug>/eof.html)."""
    ro_raw = load_json_safe(out_slug_dir / "run_options.json")
    run_opts = (
        ro_raw["options"]
        if isinstance(ro_raw, dict) and isinstance(ro_raw.get("options"), dict)
        else (ro_raw if isinstance(ro_raw, dict) else {})
    )
    kpi_html = _build_kpi_row(eof_data)
    explorer_html = _build_explorer_panel(eof_data)
    clusters_html = _build_cluster_tables(eof_data)
    validity_html = _build_validity_and_xfer_section(eof_data)
    recall_html = _build_per_regime_recall_section(eof_data)
    config_html = _build_config_and_core_metrics_table(eof_data, run_opts=run_opts)
    modalwhite_html = _build_modalwhite_section(
        eof_data=eof_data,
        eof_md=eof_md,
        out_slug_dir=out_slug_dir,
        hierarchy=hierarchy,
        has_compute_report=has_compute_report,
        has_modalwhite_report=has_modalwhite_report,
    )
    pf3d_html = _build_eof_pf_section(eof_pf_data)
    figs_html, used_dyn = _build_figures_section(out_slug_dir, dyn_charts=dynamic_charts)
    files_html = _build_files_section(out_slug_dir)
    ref_html = _build_metric_reference()

    prof = html.escape(str(eof_data.get("regime_profile", "stationary")), quote=False)
    w_s = eof_data.get("warmup_sec")
    s_s = eof_data.get("science_sec")
    dur_note = ""
    if isinstance(w_s, (int, float)) and float(w_s) > 0:
        dur_note = f" ({float(w_s):.0f} s warmup"
        if isinstance(s_s, (int, float)) and float(s_s) > 0:
            dur_note += f" + {float(s_s):.0f} s science"
        dur_note += ")"

    intro = (
        "<p>Dedicated diagnostic &amp; inspection page for PSOL Block Cross-Mode Empirical "
        "Orthogonal Functions (<code>cacaopc.mkEOFPF</code> + <code>applyEOFPF</code>), "
        "covering <strong>EOF/MEM</strong> exponential Gram memory, <strong>EOF/REG</strong> "
        "multi-regime cluster discovery and retrieval proportions, wind-layer physics priors, "
        "out-of-sample generalization, closed-loop residual whiteness, and the learned 3D modal predictive tensor. "
        f"Regime profile: <code>{prof}</code>{dur_note}.</p>"
    )

    raw_body = "\n\n".join(
        p
        for p in (
            f"<h1>{html.escape(title, quote=False)} &middot; EOF Predictor (MEM &amp; REG)</h1>",
            intro,
            kpi_html,
            explorer_html,
            clusters_html,
            validity_html,
            recall_html,
            config_html,
            modalwhite_html,
            pf3d_html,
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

    page_scripts: list[str] = []
    if eof_data.get("has_telemetry"):
        page_scripts.append("eof_regime_explorer.js")
    if pf3d_html:
        page_scripts.append("eof_pf_viewer.js")
    if used_dyn:
        page_scripts.append("dynamic_charts.js")

    return render_sim_page_shell(
        title=f"{title} — EOF Predictor",
        slug=slug,
        domain_id=domain_id,
        hierarchy=hierarchy,
        active_tab="eof",
        has_compute_report=has_compute_report,
        has_pyrwfs_report=has_pyrwfs_report,
        has_eof_report=True,
        has_modalwhite_report=has_modalwhite_report,
        has_modalbudget_report=has_modalbudget_report,
        body_html=raw_body,
        toc_items=toc_items,
        page_scripts=tuple(page_scripts),
        has_mermaid=False,
        updated_utc=updated_utc,
    )
