#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dynamic chart specification extractors with static-figure parity and interactive 3D views.

Design rules enforced across all specs:
  1. Never duplicate bespoke explorers already present on the same page
     (optical_explorer.js, pyrwfs_explorer.js, runtime_explorer.js, eof_regime_explorer.js).
  2. Never replace 2D spatial optical images or unexported waveform figures with unrelated
     scalar bar charts; keep those static-only (or static-default when a partial interactive
     or 3D companion view adds genuine physical value).
  3. Match static PNG panels, quantities, units, axes (log/linear, reversed elevation,
     dual-Y), and series accurately.
  4. Provide native interactive 3D views (surface3d / polar sky-dome, wind3d, curve3d,
     tensor3d) where 3D geometry reveals structure hidden in 2D projections.
"""

from __future__ import annotations

import ast
import csv
import math
import random
import struct
from pathlib import Path

from .common import load_json_safe
from .turbulence_model import (
    DEFAULT_SEEING_ARCSEC,
    DEFAULT_TEL_DIAM_M,
    DEFAULT_VIB_MODES,
    DEFAULT_VIB_RMS_NM,
    _unit_sf_layer,
    compute_atmosphere_stats,
    get_normalized_layers,
)


def _sf(val: object) -> float | None:
    """Safely parse a finite float or return None."""
    if val is None or val == "":
        return None
    try:
        v = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _r(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    if abs(val) > 0 and (abs(val) < 1e-3 or abs(val) >= 1e5):
        return float(f"{val:.{max(3, digits)}g}")
    return round(val, digits)


def _downsample_indices(n: int, max_pts: int = 320) -> list[int]:
    if n <= max_pts:
        return list(range(n))
    step = (n - 1) / float(max_pts - 1)
    idxs = [int(round(i * step)) for i in range(max_pts)]
    idxs[-1] = n - 1
    return idxs


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        return [], []
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            cols = [c.strip() for c in (reader.fieldnames or []) if c]
            rows = list(reader)
        return cols, rows
    except OSError:
        return [], []


def _col_series(
    rows: list[dict[str, str]],
    idxs: list[int],
    col: str,
    *,
    scale: float = 1.0,
    digits: int = 4,
) -> list[float | None]:
    out: list[float | None] = []
    for i in idxs:
        v = _sf(rows[i].get(col))
        out.append(_r(v * scale, digits) if v is not None else None)
    return out


def _read_npy_f32_3d(path: Path) -> tuple[tuple[int, int, int], list[float]] | None:
    """Read a C-contiguous little-endian float32 3D .npy file using only stdlib."""
    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            if fh.read(6) != b"\x93NUMPY":
                return None
            ver = fh.read(2)
            hlen = struct.unpack("<H" if ver[0] == 1 else "<I", fh.read(2 if ver[0] == 1 else 4))[0]
            hdr = ast.literal_eval(fh.read(hlen).decode("latin1").strip())
            if hdr.get("descr") not in ("<f4", "|f4") or hdr.get("fortran_order"):
                return None
            shape = tuple(int(x) for x in hdr.get("shape", ()))
            if len(shape) != 3:
                return None
            ntot = shape[0] * shape[1] * shape[2]
            raw = fh.read(ntot * 4)
            if len(raw) != ntot * 4:
                return None
            vals = list(struct.unpack(f"<{ntot}f", raw))
            return (shape[0], shape[1], shape[2]), vals
    except (OSError, ValueError, SyntaxError, struct.error):
        return None


# =============================================================================
# 1. Simulation Dynamic Chart Specs
#    (Bespoke explorers already handle wf_strehl, perturb, eof_mem_reg,
#     pyrwfs_flux_strehl, pyrwfs_align_jitter, compute_*; spatial 2D/unexported
#     figures wf_stats_2x3, coro_lowfs_summary, petal_ctrl_summary_3x2,
#     predictive_control_summary_2x2 stay static-only.)
# =============================================================================


def _build_psf_radial_spec(metrics_data: dict[str, object]) -> dict[str, object] | None:
    """Exact 2x2 Vis/NIR Radial Intensity Profile + Encircled Energy from psf_metrics."""
    pm = metrics_data.get("psf_metrics")
    if not isinstance(pm, dict):
        return None

    band_defs = (
        ("vis", "Visible I-Band (0.75 μm)", 750.0),
        ("nir", "Near-IR H-Band (1.65 μm)", 1500.0),
    )
    plane_defs = (
        ("dl", "DL (turb=0)", "#111827", "dashed"),
        ("raw", "Uncorrected", "#dc2626", ""),
        ("stg1", "Stage 1 (AO3k)", "#d97706", ""),
        ("final", "Final (Stg 1+2+3)", "#1d4ed8", ""),
    )

    def _build_view(unit_mode: str) -> dict[str, object] | None:
        prof_panels: list[dict[str, object]] = []
        ee_panels: list[dict[str, object]] = []
        for bkey, blbl, max_mas in band_defs:
            bd = pm.get(bkey)
            if not isinstance(bd, dict):
                continue
            p_series: list[dict[str, object]] = []
            e_series: list[dict[str, object]] = []
            ld_mas: float | None = None
            for pkey, plbl, clr, dash in plane_defs:
                pd = bd.get(pkey)
                if not isinstance(pd, dict):
                    continue
                if ld_mas is None:
                    ld_mas = _sf(pd.get("ld_mas"))
                rmas = pd.get("rad_mas")
                rld = pd.get("rad_ld")
                rprof = pd.get("rad_prof")
                if isinstance(rmas, list) and isinstance(rprof, list) and len(rmas) == len(rprof) and rmas:
                    x_src = rld if (unit_mode == "ld" and isinstance(rld, list) and len(rld) == len(rmas)) else rmas
                    # Clip radial profile to static PNG x-range
                    x_cap = (max_mas / ld_mas) if (unit_mode == "ld" and ld_mas) else max_mas
                    pts = [
                        (xv, yv)
                        for xv, yv in ((_sf(a), _sf(b)) for a, b in zip(x_src, rprof))
                        if xv is not None and yv is not None and xv <= x_cap * 1.02 and yv >= 1.5e-5
                    ]
                    if pts:
                        idxs = _downsample_indices(len(pts), 160)
                        sr = _sf(pd.get("strehl_peak"))
                        sr_txt = f" (SR={sr * 100:.1f}%)" if sr is not None else ""
                        s: dict[str, object] = {
                            "name": f"{plbl}{sr_txt}",
                            "x": [_r(pts[i][0], 2) for i in idxs],
                            "y": [_r(pts[i][1], 6) for i in idxs],
                            "color": clr,
                        }
                        if dash:
                            s["dash"] = dash
                        p_series.append(s)

                egrid = pd.get("ee_grid_mas")
                evals = pd.get("ee_grid_val")
                if isinstance(egrid, list) and isinstance(evals, list) and len(egrid) == len(evals) and egrid:
                    epts = []
                    for xv_raw, yv_raw in zip(egrid, evals):
                        xv = _sf(xv_raw)
                        yv = _sf(yv_raw)
                        if xv is None or yv is None or xv > max_mas * 1.02:
                            continue
                        x_out = (xv / ld_mas) if (unit_mode == "ld" and ld_mas) else xv
                        epts.append((x_out, yv * 100.0))
                    if epts:
                        r50 = _sf(pd.get("ee50_radius_mas"))
                        r50_txt = f" (r50={r50:.0f} mas)" if (r50 is not None and pkey != "dl") else ""
                        es: dict[str, object] = {
                            "name": f"{plbl}{r50_txt}",
                            "x": [_r(a, 2) for a, _ in epts],
                            "y": [_r(b, 2) for _, b in epts],
                            "color": clr,
                        }
                        if dash:
                            es["dash"] = dash
                        e_series.append(es)

            x_unit = "λ/D" if unit_mode == "ld" else "mas"
            vlines: list[dict[str, object]] = []
            if ld_mas and ld_mas > 0:
                ao3k_x = 30.0 if unit_mode == "ld" else round(30.0 * ld_mas, 1)
                scx_x = 23.0 if unit_mode == "ld" else round(23.0 * ld_mas, 1)
                vlines.append({"x": scx_x, "label": "SCExAO 23 λ/D", "color": "#059669"})
                vlines.append({"x": ao3k_x, "label": "AO3k 30 λ/D", "color": "#0891b2"})
            x_lim_max = round(max_mas / ld_mas, 1) if (unit_mode == "ld" and ld_mas) else max_mas

            if p_series:
                prof_panels.append(
                    {
                        "type": "line",
                        "title": f"{blbl} — Radial Intensity Profile",
                        "x_label": f"Angular Separation [{x_unit}]",
                        "y_label": "Azimuthal Mean Intensity [Strehl]",
                        "log_y": True,
                        "x_min": 0.0,
                        "x_max": x_lim_max,
                        "y_min": 2.0e-5,
                        "y_max": 1.15,
                        "series": p_series,
                        "vlines": vlines,
                    }
                )
            if e_series:
                ee_panels.append(
                    {
                        "type": "line",
                        "title": f"{blbl} — Encircled Energy [%]",
                        "x_label": f"Aperture Radius [{x_unit}]",
                        "y_label": "Encircled Energy [%]",
                        "y_unit": "%",
                        "x_min": 0.0,
                        "x_max": x_lim_max,
                        "y_min": 0.0,
                        "y_max": 102.0,
                        "series": e_series,
                        "vlines": vlines,
                    }
                )

        panels = prof_panels + ee_panels
        if not panels:
            return None
        return {
            "id": unit_mode,
            "label": "Separation [mas] (Static Match)" if unit_mode == "mas" else "Separation [λ/D]",
            "type": "multi",
            "cols": 2 if len(panels) >= 2 else 1,
            "share_x": False,
            "panels": panels,
        }

    v_mas = _build_view("mas")
    v_ld = _build_view("ld")
    views = [v for v in (v_mas, v_ld) if v is not None]
    if not views:
        return None
    return {"id": "psf_radial_profiles", "views": views} if len(views) > 1 else {**views[0], "id": "psf_radial_profiles"}


def _build_chromatic_passbands_spec(
    metrics_data: dict[str, object],
) -> dict[str, object] | None:
    """Exact 2x1: Log-Y 32-bin beam spectra [ph/s/um] + Horizontal sensor passband swimlanes."""
    chrom = metrics_data.get("chromaticity")
    if not isinstance(chrom, dict):
        return None
    lams = chrom.get("lambda_bins_um")
    beams = chrom.get("beams")
    sensors = chrom.get("sensors")
    panels: list[dict[str, object]] = []

    if isinstance(lams, list) and isinstance(beams, dict) and lams:
        x_um = [_r(_sf(v), 4) for v in lams]
        beam_meta = (
            ("b_pup", "Entrance Pupil (b_pup)", "#111827", "dashed"),
            ("b_nir_wfs", "Stage-1 AO3k J-Band PyWFS (b_nir_wfs)", "#d97706", ""),
            ("b_vis_wfs", "Stage-2 SCExAO Vis PyWFS (b_vis_wfs)", "#1d4ed8", ""),
            ("b_vis_sci", "Stage-2 Vis Science (b_vis_sci)", "#0891b2", "dashdot"),
            ("b_nir_sci", "Unocculted H-Band Science (b_nir_sci)", "#dc2626", ""),
            ("b_lowfs_defoc", "Reflective-Lyot LLOWFS (b_lowfs_defoc)", "#059669", "dashdot"),
            ("b_lowfs", "Reflective-Lyot LLOWFS (b_lowfs)", "#059669", "dashdot"),
        )
        b_series: list[dict[str, object]] = []
        used: set[str] = set()
        for bk, lbl, clr, dash in beam_meta:
            bv = beams.get(bk)
            if not isinstance(bv, dict) or not isinstance(bv.get("ph_s_per_um"), list):
                continue
            used.add(bk)
            tot_ph = _sf(bv.get("total_ph_s"))
            t_txt = f" ({tot_ph:.2e} ph/s)" if tot_ph else ""
            ys = [_r(v, 4) if (v is not None and v >= 1e4) else None for v in (_sf(x) for x in bv["ph_s_per_um"])]
            if any(y is not None for y in ys):
                s: dict[str, object] = {"name": f"{lbl}{t_txt}", "y": ys, "color": clr}
                if dash:
                    s["dash"] = dash
                b_series.append(s)
        if not b_series:
            for bk in list(beams.keys())[:6]:
                bv = beams.get(bk)
                if isinstance(bv, dict) and isinstance(bv.get("ph_s_per_um"), list):
                    ys = [_r(v, 4) if (v is not None and v >= 1e4) else None for v in (_sf(x) for x in bv["ph_s_per_um"])]
                    if any(y is not None for y in ys):
                        b_series.append({"name": bk, "y": ys})
        if b_series:
            panels.append(
                {
                    "type": "line",
                    "title": "Propagated 32-Bin Stellar & Dichroic Beam Spectra [ph / s / μm] (Log Scale)",
                    "x_label": "Wavelength λ [μm]",
                    "y_label": "Spectral Photon Rate [ph / s / μm]",
                    "y_unit": "ph/s/μm",
                    "log_y": True,
                    "y_min": 1.5e4,
                    "x": x_um,
                    "series": b_series,
                }
            )

    if isinstance(sensors, list) and sensors:
        # Prefer active/distinct sensors in same bottom-to-top order as static PNG
        preferred_ids = ("wfs_vis", "vis_final", "wfs_nir", "nir_final", "nir_coro", "wfs_lowfs")
        by_id = {str(s.get("id") or ""): s for s in sensors if isinstance(s, dict)}
        ordered = [by_id[k] for k in preferred_ids if k in by_id]
        if not ordered:
            ordered = [s for s in sensors if isinstance(s, dict)][:8]
        colors = ("#2563eb", "#0891b2", "#d97706", "#dc2626", "#7c3aed", "#059669", "#be185d", "#4f46e5")
        y_cats: list[str] = []
        swim_bands: list[dict[str, object]] = []
        s_series: list[dict[str, object]] = []
        for idx_s, s in enumerate(ordered):
            sid = str(s.get("id") or s.get("out_cam") or f"sensor_{idx_s}")
            kind = str(s.get("kind") or "").upper()
            l0 = _sf(s.get("lambda0_um"))
            bw = _sf(s.get("bw_frac"))
            lmin = _sf(s.get("lambda_min_um"))
            lmax = _sf(s.get("lambda_max_um"))
            cl = s.get("chan_lam_um")
            cw = s.get("chan_weight")
            sc = s.get("focal_scale_lam0_over_lam")
            ph_fr = _sf(s.get("flux_ph_per_frame"))
            cat_lbl = f"{sid} ({l0:.2f}μm)" if l0 else sid
            y_cats.append(cat_lbl)
            clr = colors[idx_s % len(colors)]
            nch = len(cl) if isinstance(cl, list) else 0
            note = f"N={nch}ch" + (f" · {ph_fr:.2e} ph/fr" if ph_fr else "")
            if lmin is not None and lmax is not None:
                swim_bands.append({"y_idx": idx_s, "x0": round(lmin, 4), "x1": round(lmax, 4), "color": clr, "note": note})
            if isinstance(cl, list) and cl:
                xs_c = [_r(_sf(v), 4) for v in cl]
                lbls_c = []
                for ci, xv in enumerate(cl):
                    w_pct = f"{float(cw[ci]) * 100:.0f}%" if isinstance(cw, list) and ci < len(cw) and _sf(cw[ci]) is not None else ""
                    f_sc = f", {float(sc[ci]):.2f}×" if isinstance(sc, list) and ci < len(sc) and _sf(sc[ci]) is not None else ""
                    lbls_c.append(f"λ={_sf(xv):.3f}μm ({w_pct}{f_sc})" if _sf(xv) is not None else "")
                s_series.append(
                    {
                        "name": f"{sid} [{kind}]" if kind else sid,
                        "x": xs_c,
                        "y": [idx_s] * len(xs_c),
                        "labels": lbls_c,
                        "color": clr,
                        "points": True,
                        "marker_only": True,
                    }
                )
        if y_cats and s_series:
            x_lo = min((v for v in (x_um or []) if v is not None), default=0.40) if isinstance(lams, list) and lams else 0.40
            x_hi = max((v for v in (x_um or []) if v is not None), default=2.40) if isinstance(lams, list) and lams else 2.40
            panels.append(
                {
                    "type": "scatter",
                    "title": "Sensor Passbands [λ_min..λ_max] & Flux-Weighted Propagation Slices λ_c",
                    "x_label": "Wavelength λ [μm]",
                    "y_label": "Sensor",
                    "x_min": round(float(x_lo), 3),
                    "x_max": round(float(x_hi), 3),
                    "y_categories": y_cats,
                    "swim_bands": swim_bands,
                    "series": s_series,
                }
            )

    if not panels:
        return None
    return {"id": "chromatic_passbands", "type": "multi", "cols": 1, "share_x": True, "panels": panels}


def _build_adc_dispersion_spec(
    out_dir: Path,
    metrics_data: dict[str, object],
) -> dict[str, object] | None:
    """Exact 1x3 ADC dispersion balance, residual vs diffraction scale & Log-Y band budget (+ Vis TTM tab)."""
    ad = metrics_data.get("adc_dispersion")
    if not isinstance(ad, dict):
        return None
    curves = ad.get("curves") if isinstance(ad.get("curves"), dict) else {}
    bands = ad.get("bands") if isinstance(ad.get("bands"), dict) else {}
    cfg = ad.get("config") if isinstance(ad.get("config"), dict) else {}
    st = ad.get("state") if isinstance(ad.get("state"), dict) else {}

    x_bands = [
        {"x0": 0.675, "x1": 0.825, "color": "rgba(59,130,246,0.10)", "label": "Vis"},
        {"x0": 1.130, "x1": 1.310, "color": "rgba(245,158,11,0.10)", "label": "J"},
        {"x0": 1.500, "x1": 1.780, "color": "rgba(239,68,68,0.10)", "label": "H"},
        {"x0": 2.030, "x1": 2.370, "color": "rgba(139,92,246,0.10)", "label": "K"},
    ]

    panels: list[dict[str, object]] = []
    lam = curves.get("lambda_um")
    atm = curves.get("atm_mas")
    adc = curves.get("adc_mas")
    res = curves.get("res_par_mas")
    if isinstance(lam, list) and lam and isinstance(atm, list) and isinstance(res, list):
        xs = [_r(_sf(v), 4) for v in lam]
        s1: list[dict[str, object]] = [
            {"name": "Atmosphere (Pre-ADC)", "y": [_r(_sf(v), 3) for v in atm], "color": "#dc2626"},
        ]
        if isinstance(adc, list) and len(adc) == len(lam):
            s1.append({"name": "−AO188 ADC Curve", "y": [_r(-_sf(v), 3) if _sf(v) is not None else None for v in adc], "color": "#2563eb", "dash": "dashed"})
        s1.append({"name": "Post-ADC Residual (∥)", "y": [_r(_sf(v), 3) for v in res], "color": "#059669", "width": 2.4})
        panels.append(
            {
                "type": "line",
                "title": "Broadband Dispersion Balance (0.45–2.40 μm)",
                "x_label": "Wavelength λ [μm]",
                "y_label": "Differential Sky Dispersion [mas]",
                "y_unit": "mas",
                "x": xs,
                "x_bands": x_bands,
                "series": s1,
            }
        )
        # Panel 2: Zoom 0.60..2.40 um residual vs ±0.5 λ/D @ Vis (±9.7 mas)
        idx2 = [i for i, v in enumerate(xs) if v is not None and v >= 0.59]
        if idx2:
            xs2 = [xs[i] for i in idx2]
            ys2 = [_r(_sf(res[i]), 3) for i in idx2]
            vis_ld = _sf((bands.get("vis") or {}).get("ld_mas")) or 19.46
            half_ld = round(0.5 * vis_ld, 2)
            panels.append(
                {
                    "type": "line",
                    "title": "Residual Chromatic Shift vs Diffraction Scale",
                    "x_label": "Wavelength λ [μm]",
                    "y_label": "Post-ADC Residual Dispersion [mas]",
                    "y_unit": "mas",
                    "x": xs2,
                    "x_bands": x_bands,
                    "y_bands": [{"y0": -half_ld, "y1": half_ld, "color": "rgba(14,165,233,0.13)", "label": f"±0.5 λ/D @ Vis (±{half_ld:.1f} mas)"}],
                    "series": [{"name": "Residual ∥ [mas]", "y": ys2, "color": "#059669", "width": 2.5}],
                }
            )

    # Panel 3: Band-integrated Log-Y Pre-ADC vs Post-ADC bar chart
    b_cats: list[str] = []
    pre_v: list[float | None] = []
    post_v: list[float | None] = []
    for bk, blbl in (("vis", "Vis 0.75μm"), ("j", "J 1.22μm"), ("h", "H 1.65μm"), ("vis_to_h", "Vis–H Shift")):
        bd = bands.get(bk)
        if isinstance(bd, dict):
            av, rv = _sf(bd.get("atm_mas")), _sf(bd.get("res_mas"))
            if av is not None and rv is not None:
                b_cats.append(blbl)
                pre_v.append(_r(av, 2))
                post_v.append(_r(rv, 2))
    if b_cats:
        panels.append(
            {
                "type": "bar",
                "title": "Band-Integrated Dispersion: Pre-ADC vs Post-ADC (Log Scale)",
                "y_label": "Dispersion Span / Shift [mas]",
                "y_unit": "mas",
                "log_y": True,
                "categories": b_cats,
                "series": [
                    {"name": "Pre-ADC (Sky)", "values": pre_v, "color": "#ef4444"},
                    {"name": "Post-ADC", "values": post_v, "color": "#10b981"},
                ],
            }
        )

    if not panels:
        return None
    z_deg = _sf(cfg.get("zenith_deg")) or _sf(st.get("zenith_deg"))
    psi_deg = _sf(st.get("psi_deg"))
    sub = ""
    if z_deg is not None and psi_deg is not None:
        sub = f"z = {z_deg:.1f}° · ADC ψ = {psi_deg:.1f}° · preset={cfg.get('preset', 'ao188')}, opt={cfg.get('opt_band', 'whole')}"

    main_view: dict[str, object] = {
        "id": "adc_summary",
        "label": "ADC Dispersion Summary (Static Match)",
        "type": "multi",
        "cols": 3 if len(panels) == 3 else 2,
        "share_x": False,
        "subtitle": sub,
        "panels": panels,
    }

    # Optional bonus tab for 1 Hz Vis PyWFS TTM Offload Loop if telemetry exists
    views = [main_view]
    cols, rows = _read_csv_rows(out_dir / "vis_ttm_timeseries.csv")
    if rows and "t_offload_s" in cols:
        idxs = _downsample_indices(len(rows), 260)
        xs_t = _col_series(rows, idxs, "t_offload_s", digits=2)
        t_series = [
            {"name": lbl, "y": _col_series(rows, idxs, col, digits=3), "color": clr, "dash": dash}
            for col, lbl, clr, dash in (
                ("mean_dm2_tt_x_mas", "DM2 Residual TT X", "#1d4ed8", ""),
                ("mean_dm2_tt_y_mas", "DM2 Residual TT Y", "#059669", ""),
                ("ttm_cmd_x_mas", "Vis TTM Cmd X", "#d97706", "dashed"),
                ("ttm_cmd_y_mas", "Vis TTM Cmd Y", "#dc2626", "dashed"),
            )
            if col in cols
        ]
        if t_series:
            views.append(
                {
                    "id": "vis_ttm",
                    "label": "1 Hz Vis PyWFS TTM Offload Loop",
                    "type": "line",
                    "title": "1 Hz Vis PyWFS TTM Offload Loop [mas]",
                    "x_label": "Offload Time [s]",
                    "y_label": "Tip/Tilt [mas]",
                    "y_unit": "mas",
                    "is_timeseries": True,
                    "x": xs_t,
                    "series": t_series,
                }
            )
    return {"id": "adc_dispersion_summary", "views": views} if len(views) > 1 else {**main_view, "id": "adc_dispersion_summary"}


def _build_modal_gains_spec(metrics_data: dict[str, object]) -> dict[str, object] | None:
    """Faithful 1xN side-by-side Linear-X modal gain panels (0-based + TT markers) + Log-X overlay."""
    loops = metrics_data.get("loops")
    if not isinstance(loops, dict):
        return None
    stage_defs = (
        ("stage1_ao3k", "Stage 1 — AO3k (1 kHz)", "#d97706"),
        ("stage2_scexao", "Stage 2 — SCExAO (2 kHz)", "#1d4ed8"),
        ("stage3_llowfs", "Stage 3 — LLOWFS (500 Hz)", "#059669"),
    )
    panels_lin: list[dict[str, object]] = []
    overlay_series: list[dict[str, object]] = []
    for skey, lbl, clr in stage_defs:
        ld = loops.get(skey)
        if not isinstance(ld, dict):
            continue
        mc = ld.get("mgain_curve")
        if not isinstance(mc, list) or not mc:
            continue
        idxs = _downsample_indices(len(mc), 300)
        xs0 = [int(i) for i in idxs]
        ys = [_r(_sf(mc[i]), 4) for i in idxs]
        # Highlight Tip/Tilt modes 0..1 as red dots (matching static PNG)
        tt_x = [i for i in range(min(2, len(mc)))]
        tt_y = [_r(_sf(mc[i]), 4) for i in tt_x]
        p_ser: list[dict[str, object]] = [
            {"name": f"mgain[m] (N={len(mc)} modes)", "x": xs0, "y": ys, "color": clr, "width": 2.2},
            {"name": "Modes 0..1 (TT)", "x": tt_x, "y": tt_y, "color": "#dc2626", "marker_only": True, "points": True},
        ]
        panels_lin.append(
            {
                "type": "line",
                "title": f"{lbl} (N={len(mc)} modes)",
                "x_label": "Controlled Mode Index m (0-based)",
                "y_label": "Effective Integrator Gain mgain[m]",
                "y_min": 0.0,
                "series": p_ser,
            }
        )
        # Log-X overlay uses 1-based mode index (m+1) for log axis
        if any((v or 0.0) > 0 for v in ys):
            overlay_series.append({"name": f"{lbl} ({len(mc)} modes)", "x": [i + 1 for i in idxs], "y": ys, "color": clr})

    if not panels_lin:
        return None
    views: list[dict[str, object]] = [
        {
            "id": "panels",
            "label": "Per-Stage Linear (Static Match)",
            "type": "multi",
            "cols": len(panels_lin),
            "share_x": False,
            "panels": panels_lin,
        }
    ]
    if len(overlay_series) > 1:
        views.append(
            {
                "id": "overlay_log",
                "label": "Combined Log-X Overlay",
                "type": "line",
                "title": "Applied Per-Mode Integrator Gains (All Active Stages, Log Mode Index)",
                "x_label": "Control Mode Index (m + 1, Log)",
                "y_label": "Effective Integrator Gain mgain[m]",
                "log_x": True,
                "y_min": 0.0,
                "series": overlay_series,
            }
        )
    return {"id": "modal_gains", "views": views} if len(views) > 1 else {**views[0], "id": "modal_gains"}


def _build_mlat_spec(metrics_data: dict[str, object]) -> dict[str, object] | None:
    """Exact 1xN hardware latency calibration panels from loops.*.mlat (sub-frame pts, sliding curve, Gaussian fit)."""
    loops = metrics_data.get("loops")
    if not isinstance(loops, dict):
        return None
    stage_defs = (
        ("stage1_ao3k", "Stage 1 — AO3k (1.0 kHz)", "#d97706"),
        ("stage2_scexao", "Stage 2 — SCExAO (2.0 kHz)", "#1d4ed8"),
        ("stage3_llowfs", "Stage 3 — LLOWFS (0.5 kHz)", "#059669"),
    )

    def _build_mode(use_ms: bool) -> dict[str, object] | None:
        panels: list[dict[str, object]] = []
        for skey, lbl, clr in stage_defs:
            ld = loops.get(skey)
            if not isinstance(ld, dict):
                continue
            ml = ld.get("mlat")
            if not isinstance(ml, dict):
                continue
            dt_raw = ml.get("dt_raw_fr")
            val_raw = ml.get("val_raw")
            dt_med = ml.get("dt_med_fr")
            val_med = ml.get("val_med")
            fit = ml.get("fit") if isinstance(ml.get("fit"), dict) else {}
            t_fr_ms = _sf(ml.get("phys_frame_ms")) or 1.0
            scale_x = t_fr_ms if use_ms else 1.0
            lat_fr = _sf(ml.get("latency_fr"))
            lat_ms = _sf(ml.get("latency_phys_ms"))
            if not (isinstance(dt_med, list) and isinstance(val_med, list) and dt_med):
                continue

            # Clip to static PNG window [-1.5, 6.2] frames
            med_pts = [
                (x * scale_x, y * 1.0e4)
                for x, y in ((_sf(a), _sf(b)) for a, b in zip(dt_med, val_med))
                if x is not None and y is not None and -1.6 <= x <= 6.3
            ]
            if not med_pts:
                continue
            med_pts.sort(key=lambda t: t[0])
            idxs_m = _downsample_indices(len(med_pts), 160)

            series: list[dict[str, object]] = []
            if isinstance(dt_raw, list) and isinstance(val_raw, list) and dt_raw:
                raw_pts = [
                    (x * scale_x, y * 1.0e4)
                    for x, y in ((_sf(a), _sf(b)) for a, b in zip(dt_raw, val_raw))
                    if x is not None and y is not None and -1.6 <= x <= 6.3
                ]
                raw_pts.sort(key=lambda t: t[0])
                idxs_r = _downsample_indices(len(raw_pts), 180)
                series.append(
                    {
                        "name": f"Raw Sub-Frame Diffs (N={len(dt_raw)})",
                        "x": [_r(raw_pts[i][0], 3) for i in idxs_r],
                        "y": [_r(raw_pts[i][1], 4) for i in idxs_r],
                        "color": clr,
                        "marker_only": True,
                        "points": True,
                    }
                )
            series.append(
                {
                    "name": "CACAO mlat Sliding-Window Curve",
                    "x": [_r(med_pts[i][0], 3) for i in idxs_m],
                    "y": [_r(med_pts[i][1], 4) for i in idxs_m],
                    "color": clr,
                    "width": 2.4,
                }
            )
            base_f, amp_f, tau_f, sig_f = (
                _sf(fit.get("base_fit")),
                _sf(fit.get("amp_fit")),
                _sf(fit.get("tau_fit_fr")),
                _sf(fit.get("sigma_fit_fr")),
            )
            if base_f is not None and amp_f is not None and tau_f is not None and sig_f and sig_f > 0:
                xg_fr = [-1.5 + 7.7 * i / 120.0 for i in range(121)]
                yg = [(base_f + amp_f * math.exp(-0.5 * ((x - tau_f) / sig_f) ** 2)) * 1.0e4 for x in xg_fr]
                r2 = _sf(fit.get("r2"))
                r2_txt = f" (R²={r2:.2f})" if r2 is not None else ""
                series.append(
                    {
                        "name": f"Gaussian Fit τ={tau_f:.3f} fr{r2_txt}",
                        "x": [_r(x * scale_x, 3) for x in xg_fr],
                        "y": [_r(y, 4) for y in yg],
                        "color": "#111827",
                        "dash": "dashed",
                        "width": 2.0,
                    }
                )

            vlines = [{"x": 0.0, "label": "DM Poke (Δt=0)", "color": "#64748b"}]
            if lat_fr is not None:
                pk_x = round(lat_fr * scale_x, 3)
                pk_lbl = f"Peak {lat_ms:.2f} ms" if (use_ms and lat_ms is not None) else f"Peak {lat_fr:.3f} fr"
                vlines.append({"x": pk_x, "label": pk_lbl, "color": "#dc2626"})

            panels.append(
                {
                    "type": "line",
                    "title": f"{lbl} (1 fr = {t_fr_ms:.2f} ms)",
                    "x_label": "Simulated Physical Delay [ms]" if use_ms else "Time Offset Δt from DM Poke [WFS Frames]",
                    "y_label": "WFS Frame-to-Frame Diff RMS [×10⁻⁴]",
                    "y_unit": "×10⁻⁴",
                    "x_min": round(-1.5 * scale_x, 3),
                    "x_max": round(6.2 * scale_x, 3),
                    "y_min": 0.0,
                    "series": series,
                    "vlines": vlines,
                }
            )
        if not panels:
            return None
        return {
            "id": "phys_ms" if use_ms else "frames",
            "label": "Simulated Physical Delay [ms]" if use_ms else "WFS Frame Offset [fr] (Static Match)",
            "type": "multi",
            "cols": len(panels),
            "share_x": False,
            "panels": panels,
        }

    v_fr = _build_mode(False)
    v_ms = _build_mode(True)
    views = [v for v in (v_fr, v_ms) if v is not None]
    if not views:
        return None
    return {"id": "mlat_latency", "views": views} if len(views) > 1 else {**views[0], "id": "mlat_latency"}


def _build_windlayers_spec(out_dir: Path) -> dict[str, object] | None:
    """3D Atmospheric Wind Column (vx, vy, z_LOS) + 2D Hodograph & Altitude Profile.

    Defaults to static PNG so the 3x 2D velocity heatmaps (vmapk, vmapi, vmapx) remain
    immediately visible, with 1-click toggle into the interactive 3D Wind Column.
    """
    wl = load_json_safe(out_dir / "windlayers_summary.json")
    if not isinstance(wl, dict) or not isinstance(wl.get("layers"), list) or not wl["layers"]:
        return None
    layers = [l for l in wl["layers"] if isinstance(l, dict)]
    gt = [g for g in (wl.get("ground_truth_layers") or []) if isinstance(g, dict)]
    if not layers:
        return None

    mov_layers = [l for l in layers if not l.get("is_static")]
    use_layers = mov_layers if mov_layers else layers

    rec_pts3: list[dict[str, object]] = []
    for l in use_layers:
        vx, vy = _sf(l.get("vx_mps")), _sf(l.get("vy_mps"))
        if vx is None or vy is None:
            continue
        zm = _sf(l.get("z_m"))
        zerr = _sf(l.get("zerr_m"))
        coh = _sf(l.get("coh"))
        frac_k = _sf(l.get("frac_k"))
        wfe_amp = math.sqrt(max(0.0, frac_k)) if frac_k is not None else 0.25
        rad = round(max(2.8, 21.0 * wfe_amp), 1)
        extra_bits: list[str] = []
        if frac_k is not None:
            extra_bits.append(f"WFE amp={wfe_amp * 100:.1f}% (frac_k={frac_k * 100:.1f}%)")
        if coh is not None:
            extra_bits.append(f"coh={coh:.2f}")
        rec_pts3.append(
            {
                "vx": round(vx, 2),
                "vy": round(vy, 2),
                "z": round((zm or 0.0) / 1000.0, 2),
                "z_err": round(abs(zerr) / 1000.0, 2) if zerr else 0.0,
                "r": rad,
                "label": f"L{l.get('index')} ({_r(_sf(l.get('speed_mps')), 1)} m/s)",
                "extra": ", ".join(extra_bits),
            }
        )

    gt_pts3: list[dict[str, object]] = []
    for g in gt:
        vx = _sf(g.get("vx_mps"))
        vy = _sf(g.get("vy_mps"))
        if vx is None or vy is None:
            spd, ang = _sf(g.get("speed_mps")), _sf(g.get("dir_deg"))
            if spd is not None and ang is not None:
                vx = spd * math.cos(math.radians(ang))
                vy = spd * math.sin(math.radians(ang))
        if vx is None or vy is None:
            continue
        zm = _sf(g.get("z_los_m")) if _sf(g.get("z_los_m")) is not None else _sf(g.get("alt_agl_m"))
        cn2 = _sf(g.get("cn2_frac")) or 0.0
        wfe_amp_g = math.sqrt(max(0.0, cn2))
        gt_pts3.append(
            {
                "vx": round(vx, 2),
                "vy": round(vy, 2),
                "z": round((zm or 0.0) / 1000.0, 2),
                "r": round(max(2.8, 21.0 * wfe_amp_g), 1),
                "label": f"GT{g.get('index')} ({g.get('regime', '')})",
                "extra": f"WFE amp={wfe_amp_g * 100:.1f}% (Cn²={cn2 * 100:.1f}%)",
            }
        )

    is_tv = bool(wl.get("is_time_varying"))
    sw = wl.get("snapshot_window") if isinstance(wl.get("snapshot_window"), dict) else {}
    snap_suffix = ""
    gt_lbl = "Maunakea Ground Truth (diam ∝ WFE amp = √Cn²)"
    gt_lbl_short = "Maunakea Truth (diam ∝ WFE amp)"
    if is_tv and sw:
        rid = str(sw.get("regime_id") or "")
        t0_w = _sf(sw.get("t_start_s"))
        t1_w = _sf(sw.get("t_end_s"))
        t_txt = f", t≈{t0_w:.1f}–{t1_w:.1f} s" if (t0_w is not None and t1_w is not None) else ""
        snap_suffix = f" — End-of-Run {rid} Rolling Window{t_txt}"
        gt_lbl = f"Realized {rid} Ground Truth (diam ∝ WFE amp = √Cn²)"
        gt_lbl_short = f"Realized {rid} Truth (diam ∝ WFE amp)"

    w3_series: list[dict[str, object]] = [
        {"name": "Reconstructed (diam ∝ WFE amp = √frac_k)", "color": "#2563eb", "shape": "circle", "points": rec_pts3}
    ]
    if gt_pts3:
        w3_series.append(
            {"name": gt_lbl, "color": "#d97706", "dash": "dashed", "shape": "diamond", "points": gt_pts3}
        )

    # 2D view: Hodograph + Speed vs Altitude (matching static Panel 4!)
    h_series: list[dict[str, object]] = [
        {
            "name": "Reconstructed (diam ∝ WFE amp)",
            "x": [p["vx"] for p in rec_pts3],
            "y": [p["vy"] for p in rec_pts3],
            "marker_sizes": [p["r"] for p in rec_pts3],
            "labels": [p["label"] for p in rec_pts3],
            "color": "#2563eb",
            "shape": "circle",
            "points": True,
        }
    ]
    alt_series: list[dict[str, object]] = [
        {
            "name": "Reconstructed (diam ∝ WFE amp = √frac_k)",
            "x": [round(math.hypot(float(p["vx"]), float(p["vy"])), 2) for p in rec_pts3],
            "y": [p["z"] for p in rec_pts3],
            "marker_sizes": [p["r"] for p in rec_pts3],
            "labels": [p["label"] for p in rec_pts3],
            "color": "#2563eb",
            "shape": "circle",
            "points": True,
        }
    ]
    if gt_pts3:
        h_series.append(
            {
                "name": gt_lbl_short,
                "x": [p["vx"] for p in gt_pts3],
                "y": [p["vy"] for p in gt_pts3],
                "marker_sizes": [p["r"] for p in gt_pts3],
                "labels": [p["label"] for p in gt_pts3],
                "color": "#d97706",
                "dash": "dashed",
                "shape": "diamond",
                "points": True,
            }
        )
        alt_series.append(
            {
                "name": gt_lbl,
                "x": [round(math.hypot(float(p["vx"]), float(p["vy"])), 2) for p in gt_pts3],
                "y": [p["z"] for p in gt_pts3],
                "marker_sizes": [p["r"] for p in gt_pts3],
                "labels": [p["label"] for p in gt_pts3],
                "color": "#d97706",
                "shape": "diamond",
                "points": True,
            }
        )

    views: list[dict[str, object]] = [
        {
            "id": "wind3d",
            "label": "3D Wind Column (vx, vy, z_LOS)",
            "type": "wind3d",
            "title": f"3D Atmospheric Wind Velocity & Line-of-Sight Altitude Column{snap_suffix}",
            "z_label": "Line-of-Sight Altitude z_LOS [km]",
            "series": w3_series,
        },
        {
            "id": "panels2d",
            "label": "2D Hodograph & Altitude Profile",
            "type": "multi",
            "cols": 2,
            "share_x": False,
            "panels": [
                {
                    "type": "scatter",
                    "title": f"2D Wind Velocity Hodograph (v_x, v_y [m/s]){snap_suffix}",
                    "x_label": "v_x [m/s]",
                    "y_label": "v_y [m/s]",
                    "equal_aspect": True,
                    "vectors_from_origin": True,
                    "circles": [
                        {"cx": 0, "cy": 0, "r": 10, "label": "10 m/s", "color": "#94a3b8"},
                        {"cx": 0, "cy": 0, "r": 20, "label": "20 m/s", "color": "#94a3b8"},
                    ],
                    "series": h_series,
                },
                {
                    "type": "scatter",
                    "title": f"Atmospheric Wind Speed vs Line-of-Sight Altitude{snap_suffix}",
                    "x_label": "Wind Speed [m/s]",
                    "y_label": "Line-of-Sight Distance z_LOS [km]",
                    "y_unit": "km",
                    "series": alt_series,
                },
            ],
        },
    ]

    # When per-regime snapshots exist (R0 / R1 / R2), add a side-by-side multi-regime hodograph view
    rsnaps = [s for s in (wl.get("regime_snapshots") or []) if isinstance(s, dict) and s.get("layers")]
    if len(rsnaps) >= 2:
        reg_panels: list[dict[str, object]] = []
        for sp in rsnaps:
            sid = str(sp.get("id") or "")
            rlab = str(sp.get("label") or sid)
            t_sp = _sf(sp.get("t_phys_s"))
            sp_rec = [l for l in (sp.get("layers") or []) if isinstance(l, dict) and not l.get("is_static")]
            sp_gt = [g for g in (sp.get("ground_truth_layers") or []) if isinstance(g, dict)]
            r_ser: list[dict[str, object]] = [
                {
                    "name": f"Rec {sid}",
                    "x": [_r(_sf(l.get("vx_mps")), 2) for l in sp_rec],
                    "y": [_r(_sf(l.get("vy_mps")), 2) for l in sp_rec],
                    "marker_sizes": [round(max(2.8, 21.0 * math.sqrt(max(0.0, _sf(l.get("frac_k")) or 0.06))), 1) for l in sp_rec],
                    "labels": [f"L{l.get('index')} ({_r(_sf(l.get('speed_mps')), 1)} m/s)" for l in sp_rec],
                    "color": "#2563eb",
                    "shape": "circle",
                    "points": True,
                },
            ]
            if sp_gt:
                r_ser.append(
                    {
                        "name": f"Realized {sid} Truth",
                        "x": [_r(_sf(g.get("vx_mps")), 2) for g in sp_gt],
                        "y": [_r(_sf(g.get("vy_mps")), 2) for g in sp_gt],
                        "marker_sizes": [round(max(2.8, 21.0 * math.sqrt(max(0.0, _sf(g.get("cn2_frac")) or 0.05))), 1) for g in sp_gt],
                        "labels": [f"GT{g.get('index')} ({g.get('regime', '')})" for g in sp_gt],
                        "color": "#d97706",
                        "shape": "diamond",
                        "points": True,
                    }
                )
            t_lbl = f" @ t={t_sp:.1f}s" if t_sp is not None else ""
            reg_panels.append(
                {
                    "type": "scatter",
                    "title": f"{sid}: {rlab}{t_lbl}",
                    "x_label": "v_x [m/s]",
                    "y_label": "v_y [m/s]",
                    "equal_aspect": True,
                    "vectors_from_origin": True,
                    "circles": [
                        {"cx": 0, "cy": 0, "r": 10, "label": "10 m/s", "color": "#94a3b8"},
                        {"cx": 0, "cy": 0, "r": 20, "label": "20 m/s", "color": "#94a3b8"},
                    ],
                    "series": r_ser,
                }
            )
        views.append(
            {
                "id": "regimes_hodo",
                "label": f"Per-Regime Hodographs ({'/'.join(str(s.get('id')) for s in rsnaps)})",
                "type": "multi",
                "cols": min(3, len(reg_panels)),
                "share_x": False,
                "panels": reg_panels,
            }
        )

    return {
        "id": "pyrwfs_windlayers",
        "default_view": "static",
        "views": views,
    }


def _break_deg_wrap_lists(ts: list[float], degs: list[float | None], thresh: float = 170.0) -> tuple[list[float], list[float | None]]:
    """Insert None breaks where wrapped azimuth jumps across 0/360 deg so lines don't bridge vertically."""
    out_t: list[float] = []
    out_d: list[float | None] = []
    prev: float | None = None
    for t, d in zip(ts, degs):
        if d is not None and prev is not None and abs(d - prev) > thresh:
            out_t.append(t)
            out_d.append(None)
        out_t.append(t)
        out_d.append(d)
        if d is not None:
            prev = d
    return out_t, out_d


def _build_windlayers_evolution_spec(out_dir: Path) -> dict[str, object] | None:
    """Interactive time-varying atmospheric wind evolution & live mlt-windlayers tracking."""
    wl = load_json_safe(out_dir / "windlayers_summary.json")
    if not isinstance(wl, dict):
        return None
    evo = wl.get("evolution")
    if not isinstance(evo, dict):
        return None
    gtt = evo.get("ground_truth_trace")
    if not isinstance(gtt, dict) or not (gtt.get("t_s") or []):
        return None

    rct = evo.get("reconstructed_trace") if isinstance(evo.get("reconstructed_trace"), dict) else {}
    lpts = evo.get("layer_points") if isinstance(evo.get("layer_points"), list) else []
    rsegs = evo.get("regime_segments") if isinstance(evo.get("regime_segments"), list) else []
    sw = wl.get("snapshot_window") if isinstance(wl.get("snapshot_window"), dict) else {}

    t_gt = [float(x) for x in gtt["t_s"]]
    reg_fills = {
        "R0": "rgba(59,130,246,0.09)",
        "R1": "rgba(245,158,11,0.10)",
        "R2": "rgba(16,185,129,0.09)",
        "Pre": "rgba(59,130,246,0.09)",
        "Post": "rgba(245,158,11,0.10)",
    }
    reg_cols = {"R0": "#2563eb", "R1": "#d97706", "R2": "#059669", "Pre": "#2563eb", "Post": "#d97706"}

    x_bands: list[dict[str, object]] = []
    vlines: list[dict[str, object]] = []
    for seg in rsegs:
        if not isinstance(seg, dict):
            continue
        rid = str(seg.get("id") or "")
        t0 = _sf(seg.get("t_start_s"))
        t1 = _sf(seg.get("t_end_s"))
        if t0 is None or t1 is None:
            continue
        spd_sc = _sf(seg.get("wind_spd_scale")) or 1.0
        rot_d = _sf(seg.get("wind_rot_deg")) or 0.0
        x_bands.append(
            {
                "x0": t0,
                "x1": t1,
                "color": reg_fills.get(rid, "rgba(148,163,184,0.08)"),
                "label": f"{rid} ({spd_sc:.2f}x, {rot_d:+.0f}°)",
            }
        )
        if t0 > 0.05:
            vlines.append({"x": t0, "label": rid, "color": "#64748b"})
    if sw and _sf(sw.get("t_start_s")) is not None and _sf(sw.get("t_end_s")) is not None:
        x_bands.append(
            {
                "x0": float(sw["t_start_s"]),
                "x1": float(sw["t_end_s"]),
                "color": "rgba(99,102,241,0.14)",
                "label": "Snapshot",
            }
        )

    sci_idx = [i for i, p in enumerate(rct.get("phase") or []) if p == "science"]
    t_rc = [_r(_sf(rct["t_s"][i]), 3) for i in sci_idx] if sci_idx else []
    rc_vx = [_r(_sf(rct["vbar_x"][i]), 2) for i in sci_idx] if sci_idx else []
    rc_vy = [_r(_sf(rct["vbar_y"][i]), 2) for i in sci_idx] if sci_idx else []
    rc_spd = [_r(_sf(rct["vbar_speed_mps"][i]), 2) for i in sci_idx] if sci_idx else []
    rc_dir = [_r(_sf(rct["vbar_dir_deg"][i]), 1) for i in sci_idx] if sci_idx else []
    rc_vstd = [_r(_sf(rct["v_std"][i]), 2) for i in sci_idx] if sci_idx else []
    rc_bdv = [_r(_sf(rct["bulk_dv_mps"][i]), 2) for i in sci_idx] if sci_idx else []
    rc_reg = [str(rct["regime"][i]) for i in sci_idx] if sci_idx else []

    # Panel 1: Bulk vx, vy vs time
    p1_ser: list[dict[str, object]] = [
        {"name": "True Cn²-mean v_x", "x": t_gt, "y": gtt.get("vbar_x") or [], "color": "#2563eb", "dash": "dashed"},
        {"name": "True Cn²-mean v_y", "x": t_gt, "y": gtt.get("vbar_y") or [], "color": "#dc2626", "dash": "dashed"},
    ]
    if t_rc:
        p1_ser.append({"name": "mlt-windlayers v̄_x", "x": t_rc, "y": rc_vx, "color": "#1d4ed8"})
        p1_ser.append({"name": "mlt-windlayers v̄_y", "x": t_rc, "y": rc_vy, "color": "#b91c1c"})

    # Panel 2: Layer & Bulk Speed vs time
    p2_ser: list[dict[str, object]] = [
        {"name": "True Jet (GT4)", "x": t_gt, "y": gtt.get("jet_speed_mps") or [], "color": "#d97706", "dash": "dashed"},
        {"name": "True Free Atm (GT5)", "x": t_gt, "y": gtt.get("fa_mid_speed_mps") or [], "color": "#ea580c", "dash": "dotted"},
        {"name": "True BL (GT0)", "x": t_gt, "y": gtt.get("bl_speed_mps") or [], "color": "#0891b2", "dash": "dashed"},
        {"name": "True Bulk |v̄|", "x": t_gt, "y": gtt.get("vbar_speed_mps") or [], "color": "#475569", "dash": "dashed"},
    ]
    if t_rc:
        p2_ser.append({"name": "mlt-windlayers |v̄|", "x": t_rc, "y": rc_spd, "color": "#1d4ed8"})
    if lpts:
        p2_ser.append(
            {
                "name": "Detected layers (all)",
                "x": [_r(_sf(p.get("t_s")), 2) for p in lpts],
                "y": [_r(_sf(p.get("speed_mps")), 2) for p in lpts],
                "color": "#7c3aed",
                "points": True,
                "lines": False,
                "marker_sizes": [round(max(2.5, 11.0 * math.sqrt(max(0.0, _sf(p.get("frac_k")) or 0.05))), 1) for p in lpts],
                "labels": [
                    f"L{p.get('layer_idx')} ({_r(_sf(p.get('speed_mps')), 1)} m/s @ {_r(_sf(p.get('dir_deg')), 0)}°, z={_r((_sf(p.get('z_m')) or 0.0)/1000.0, 1)} km)"
                    for p in lpts
                ],
            }
        )

    # Panel 3: Direction vs time (with wrap breaks)
    tj, dj = _break_deg_wrap_lists(t_gt, [_sf(v) for v in (gtt.get("jet_dir_deg") or [])])
    tb, db = _break_deg_wrap_lists(t_gt, [_sf(v) for v in (gtt.get("bl_dir_deg") or [])])
    tv, dv = _break_deg_wrap_lists(t_gt, [_sf(v) for v in (gtt.get("vbar_dir_deg") or [])])
    p3_ser: list[dict[str, object]] = [
        {"name": "True Jet Dir (GT4)", "x": tj, "y": dj, "color": "#d97706", "dash": "dashed"},
        {"name": "True BL Dir (GT0)", "x": tb, "y": db, "color": "#0891b2", "dash": "dashed"},
        {"name": "True Bulk Dir", "x": tv, "y": dv, "color": "#475569", "dash": "dashed"},
    ]
    if t_rc:
        tr, dr = _break_deg_wrap_lists([float(x) for x in t_rc if x is not None], [_sf(v) for v in rc_dir])
        p3_ser.append({"name": "mlt-windlayers Bulk Dir", "x": tr, "y": dr, "color": "#1d4ed8"})
    if lpts:
        p3_ser.append(
            {
                "name": "Detected layer dirs",
                "x": [_r(_sf(p.get("t_s")), 2) for p in lpts],
                "y": [_r(_sf(p.get("dir_deg")), 1) for p in lpts],
                "color": "#7c3aed",
                "points": True,
                "lines": False,
            }
        )

    # Panel 4: Bulk Tracking Error |dv| & Wind Spread v_std
    p4_ser: list[dict[str, object]] = [
        {"name": "True Wind Spread v_std", "x": t_gt, "y": gtt.get("v_std") or [], "color": "#64748b", "dash": "dashed"},
    ]
    if t_rc:
        p4_ser.append({"name": "mlt-windlayers v_std", "x": t_rc, "y": rc_vstd, "color": "#0891b2"})
        if any(v is not None for v in rc_bdv):
            p4_ser.append({"name": "Bulk Tracking Error |Δv|", "x": t_rc, "y": rc_bdv, "color": "#dc2626"})

    # View 2: 2D Bulk Wind Hodograph Trajectory
    traj_ser: list[dict[str, object]] = [
        {
            "name": "True Bulk Trajectory",
            "x": gtt.get("vbar_x") or [],
            "y": gtt.get("vbar_y") or [],
            "color": "#64748b",
            "dash": "dashed",
            "points": False,
        }
    ]
    if t_rc:
        if rsegs:
            for seg in rsegs:
                rid = str(seg.get("id") or "")
                idx_r = [i for i, r in enumerate(rc_reg) if r == rid]
                if idx_r:
                    traj_ser.append(
                        {
                            "name": f"mlt-windlayers {rid} (n={len(idx_r)})",
                            "x": [rc_vx[i] for i in idx_r],
                            "y": [rc_vy[i] for i in idx_r],
                            "labels": [f"{rid} t={t_rc[i]}s" for i in idx_r],
                            "color": reg_cols.get(rid, "#2563eb"),
                            "shape": "circle",
                            "points": True,
                        }
                    )
        else:
            traj_ser.append(
                {
                    "name": "mlt-windlayers Bulk Trajectory",
                    "x": rc_vx,
                    "y": rc_vy,
                    "labels": [f"t={t}s" for t in t_rc],
                    "color": "#2563eb",
                    "shape": "circle",
                    "points": True,
                }
            )

    return {
        "id": "pyrwfs_windlayers_evolution",
        "default_view": "static",
        "views": [
            {
                "id": "time_tracking",
                "label": "Time-Varying Wind Tracking (2x2)",
                "type": "multi",
                "cols": 2,
                "share_x": True,
                "panels": [
                    {
                        "type": "line",
                        "title": "Bulk Wind Vector (v̄_x, v̄_y) vs Time",
                        "x_label": "Science Time t [s]",
                        "y_label": "Velocity [m/s]",
                        "x_bands": x_bands,
                        "vlines": vlines,
                        "hlines": [{"y": 0.0, "color": "#94a3b8"}],
                        "series": p1_ser,
                    },
                    {
                        "type": "line",
                        "title": "Layer & Bulk Wind Speed vs Time",
                        "x_label": "Science Time t [s]",
                        "y_label": "Speed [m/s]",
                        "x_bands": x_bands,
                        "vlines": vlines,
                        "series": p2_ser,
                    },
                    {
                        "type": "line",
                        "title": "Pattern Wind Direction vs Time",
                        "x_label": "Science Time t [s]",
                        "y_label": "Direction [deg]",
                        "x_bands": x_bands,
                        "vlines": vlines,
                        "series": p3_ser,
                    },
                    {
                        "type": "line",
                        "title": "Wind Spread (v_std) & Bulk Tracking Error |Δv|",
                        "x_label": "Science Time t [s]",
                        "y_label": "Speed / Error [m/s]",
                        "x_bands": x_bands,
                        "vlines": vlines,
                        "series": p4_ser,
                    },
                ],
            },
            {
                "id": "traj_2d",
                "label": "2D Bulk Trajectory Across Regimes",
                "type": "scatter",
                "title": "2D Bulk Wind Velocity Trajectory (v̄_x, v̄_y) Across Regimes",
                "x_label": "Bulk v̄_x [m/s]",
                "y_label": "Bulk v̄_y [m/s]",
                "equal_aspect": True,
                "circles": [
                    {"cx": 0, "cy": 0, "r": 5, "label": "5 m/s", "color": "#cbd5e1"},
                    {"cx": 0, "cy": 0, "r": 10, "label": "10 m/s", "color": "#94a3b8"},
                    {"cx": 0, "cy": 0, "r": 15, "label": "15 m/s", "color": "#cbd5e1"},
                ],
                "series": traj_ser,
            },
        ],
    }


def _build_selfrm_spec(metrics_data: dict[str, object]) -> dict[str, object] | None:
    """Interactive Diagonal Sensitivity, Optical Gain g_opt(m) & Temporal Step Rejection from selfRM."""
    loops = metrics_data.get("loops")
    if not isinstance(loops, dict):
        return None
    sa = metrics_data.get("star_and_atmosphere")
    seeing = _sf(sa.get("seeing_arcsec_500nm")) if isinstance(sa, dict) else None
    seeing_txt = f' ({seeing:.2f}" seeing)' if seeing is not None else ""

    stage_defs = (
        ("stage1_ao3k", "Stage 1 — AO3k (1 kHz NIR)", "#d97706"),
        ("stage2_scexao", "Stage 2 — SCExAO (2 kHz Vis)", "#1d4ed8"),
        ("stage3_llowfs", "Stage 3 — LLOWFS (500 Hz Z2..Z15)", "#059669"),
    )

    diag_panels: list[dict[str, object]] = []
    step_panels: list[dict[str, object]] = []
    overlay_series: list[dict[str, object]] = []

    for skey, lbl, clr in stage_defs:
        ld = loops.get(skey)
        if not isinstance(ld, dict):
            continue
        sr = ld.get("selfrm")
        if not isinstance(sr, dict):
            continue
        c_diag = sr.get("cal_diag")
        s_diag = sr.get("sky_diag")
        if not (isinstance(c_diag, list) and isinstance(s_diag, list) and c_diag and s_diag):
            continue
        mcnt = min(len(c_diag), len(s_diag))
        idxs = _downsample_indices(mcnt, 256)
        xs = [int(i) for i in idxs]
        s_smo = sr.get("sky_diag_smooth")
        r_smo = sr.get("og_ratio_smooth")
        cal_mean = _sf(sr.get("cal_diag_mean"))
        sky_mean = _sf(sr.get("sky_og_mean"))
        rat_mean = _sf(sr.get("sky_og_ratio_mean"))
        z_sky = int(sr.get("z_sky_slice") or 0)

        p_ser: list[dict[str, object]] = [
            {
                "name": f"Calib (turb=0): {cal_mean:.3f}" if cal_mean is not None else "Calib (turb=0)",
                "x": xs,
                "y": [_r(_sf(c_diag[i]), 4) for i in idxs],
                "color": "#374151",
                "dash": "dashed",
                "width": 1.8,
            },
            {
                "name": "On-Sky Per-Mode Diag",
                "x": xs,
                "y": [_r(_sf(s_diag[i]), 4) for i in idxs],
                "color": clr,
                "points": True,
                "marker_only": True,
            },
        ]
        if isinstance(s_smo, list) and len(s_smo) >= mcnt:
            p_ser.append(
                {
                    "name": f"On-Sky Smooth ({sky_mean:.2f})" if sky_mean is not None else "On-Sky Smooth",
                    "x": xs,
                    "y": [_r(_sf(s_smo[i]), 4) for i in idxs],
                    "color": clr,
                    "width": 2.3,
                }
            )
        if isinstance(r_smo, list) and len(r_smo) >= mcnt:
            r_ys = [_r(_sf(r_smo[i]), 4) for i in idxs]
            p_ser.append(
                {
                    "name": f"g_opt OnSky/Cal ({rat_mean:.2f})" if rat_mean is not None else "g_opt OnSky/Cal",
                    "x": xs,
                    "y": r_ys,
                    "color": "#7c3aed",
                    "dash": "dashdot",
                    "width": 2.0,
                }
            )
            overlay_series.append(
                {
                    "name": f"{lbl} (mean {rat_mean:.2f})" if rat_mean is not None else lbl,
                    "x": xs,
                    "y": r_ys,
                    "color": clr,
                    "width": 2.2,
                }
            )

        diag_panels.append(
            {
                "type": "line",
                "title": f"{lbl} (N={mcnt}, z={z_sky})",
                "x_label": "Controlled Mode Index m",
                "y_label": "selfRM[m, m] / g_opt(m)",
                "y_min": -0.05,
                "hlines": [{"y": 1.0, "label": "Unity (1.0)", "color": "#94a3b8"}],
                "series": p_ser,
            }
        )

        t_cal = sr.get("trace_cal_mean")
        t_lo = sr.get("trace_sky_low")
        t_hi = sr.get("trace_sky_high")
        if (isinstance(t_cal, list) and t_cal) or (isinstance(t_lo, list) and t_lo):
            s_ser: list[dict[str, object]] = []
            if isinstance(t_cal, list) and t_cal:
                s_ser.append(
                    {
                        "name": "Calib Open-Loop Step",
                        "x": list(range(len(t_cal))),
                        "y": [_r(_sf(v), 4) for v in t_cal],
                        "color": "#374151",
                        "dash": "dashed",
                        "points": True,
                        "width": 1.8,
                    }
                )
            if isinstance(t_lo, list) and t_lo:
                s_ser.append(
                    {
                        "name": "On-Sky Low Modes (Fast CL)",
                        "x": list(range(len(t_lo))),
                        "y": [_r(_sf(v), 4) for v in t_lo],
                        "color": clr,
                        "points": True,
                        "width": 2.2,
                    }
                )
            if isinstance(t_hi, list) and t_hi:
                s_ser.append(
                    {
                        "name": "On-Sky High Modes (Low Gain)",
                        "x": list(range(len(t_hi))),
                        "y": [_r(_sf(v), 4) for v in t_hi],
                        "color": "#10b981",
                        "dash": "dashed",
                        "points": True,
                        "width": 2.0,
                    }
                )
            step_panels.append(
                {
                    "type": "line",
                    "title": f"{lbl} — Temporal Step vs. z",
                    "x_label": "Loop Frame Step z After Poke",
                    "y_label": "Mean Diagonal Response",
                    "vlines": [{"x": z_sky, "label": f"Arrival z={z_sky}", "color": "#dc2626"}],
                    "hlines": [
                        {"y": 0.0, "label": "Zero", "color": "#cbd5e1"},
                        {"y": 1.0, "label": "Unit Step", "color": "#94a3b8"},
                    ],
                    "series": s_ser,
                }
            )

    if not diag_panels:
        return None

    views: list[dict[str, object]] = [
        {
            "id": "diag_og",
            "label": "Diagonal Sensitivity & Optical Gain g_opt(m)",
            "type": "multi",
            "cols": len(diag_panels),
            "share_x": False,
            "subtitle": f"Calibration (turb=0, OL) vs. On-Sky Closed Loop{seeing_txt}",
            "panels": diag_panels,
        }
    ]
    if step_panels:
        views.append(
            {
                "id": "temporal_step",
                "label": "Temporal Step & CL Rejection vs. Lag z",
                "type": "multi",
                "cols": len(step_panels),
                "share_x": False,
                "panels": step_panels,
            }
        )
    if len(overlay_series) >= 2:
        views.append(
            {
                "id": "og_overlay",
                "label": "Cross-Stage Optical Gain g_opt(m) Overlay",
                "type": "line",
                "title": f"On-Sky / Calibration Optical Gain Ratio Across AO Stages{seeing_txt}",
                "x_label": "Controlled Mode Index m",
                "y_label": "Optical Gain Ratio g_opt(m) = OnSky / Calib",
                "hlines": [{"y": 1.0, "label": "Unity g_opt = 1.0", "color": "#64748b"}],
                "series": overlay_series,
            }
        )
    return {
        "id": "selfrm_summary",
        "default_view": "static",
        "views": views,
    }


def extract_sim_dynamic_charts(
    out_slug_dir: Path,
    metrics_data: dict[str, object],
    runtime_data: dict[str, object] | None = None,
) -> dict[str, dict[str, object]]:
    """Build verified, non-redundant dynamic chart specs keyed by PNG filename."""
    del runtime_data  # Compute charts are already served by bespoke runtime_explorer.js
    charts: dict[str, dict[str, object]] = {}
    mapping: list[tuple[str, dict[str, object] | None]] = [
        ("psf_radial_profiles.png", _build_psf_radial_spec(metrics_data)),
        ("chromatic_passbands_2x1.png", _build_chromatic_passbands_spec(metrics_data)),
        ("adc_dispersion_summary.png", _build_adc_dispersion_spec(out_slug_dir, metrics_data)),
        ("modal_gains_1x2.png", _build_modal_gains_spec(metrics_data)),
        ("mlat_latency_1x2.png", _build_mlat_spec(metrics_data)),
        ("selfrm_summary_2x4.png", _build_selfrm_spec(metrics_data)),
        ("pyrwfs_windlayers_2x2.png", _build_windlayers_spec(out_slug_dir)),
        ("pyrwfs_windlayers_evolution.png", _build_windlayers_evolution_spec(out_slug_dir)),
    ]
    for fname, spec in mapping:
        if spec is not None:
            charts[fname] = spec
    return charts


# =============================================================================
# 2. Turbulence Model Analytical Dynamic Chart Specs (/turbulence/index.html)
#    (turb_wind_dynamics & turb_petaling_lwe stay static-only because 2D pupil
#     maps, PSF splits, and bespoke turbulence_explorer.js sandbox are superior.)
# =============================================================================


def _ar2_psd(f_hz: float, f0_hz: float, zeta: float, var: float, fs_hz: float = 2000.0) -> float:
    """Exact discrete-time stationary AR(2) resonator one-sided PSD [nm^2 / Hz]."""
    dt = 1.0 / fs_hz
    w0 = 2.0 * math.pi * f0_hz
    r = math.exp(-zeta * w0 * dt)
    wd = w0 * math.sqrt(max(1e-6, 1.0 - zeta * zeta))
    a1 = 2.0 * r * math.cos(wd * dt)
    a2 = -(r * r)
    num = (1.0 + a2) * ((1.0 - a2) ** 2 - a1 * a1)
    den = max(1e-12, 1.0 - a2)
    sig2 = max(1e-15, (num / den) * var)
    th = 2.0 * math.pi * f_hz / fs_hz
    re = 1.0 - a1 * math.cos(th) - a2 * math.cos(2.0 * th)
    im = a1 * math.sin(th) + a2 * math.sin(2.0 * th)
    mag2 = max(1e-18, re * re + im * im)
    return (2.0 * sig2) / (fs_hz * mag2)


def _simulate_vib_realization_500ms() -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    """Deterministic 0.5 s stochastic beating realization (exact 5-line AR(2) at 2 kHz, downsampled to 250 pts)."""
    fs = 2000.0
    dt = 1.0 / fs
    n_burn = 4000
    n_sim = 1000  # 0.5 s
    tot_var = DEFAULT_VIB_RMS_NM ** 2
    rng = random.Random(2026)

    # Simulate each line and project onto Z2..Z6
    z_traces = [[0.0] * n_sim for _ in range(5)]
    for m in DEFAULT_VIB_MODES:
        f0 = float(m["f0_hz"])
        z = float(m["zeta"])
        v_m = tot_var * float(m["share"])
        w0 = 2.0 * math.pi * f0
        r = math.exp(-z * w0 * dt)
        wd = w0 * math.sqrt(max(1e-6, 1.0 - z * z))
        a1 = 2.0 * r * math.cos(wd * dt)
        a2 = -(r * r)
        num = (1.0 + a2) * ((1.0 - a2) ** 2 - a1 * a1)
        sig_e = math.sqrt(max(1e-15, (num / max(1e-12, 1.0 - a2)) * v_m))
        x1, x2 = 0.0, 0.0
        z_wt = [float(w) for w in m["z_wt"]]  # type: ignore[union-attr]
        for k in range(n_burn + n_sim):
            x0 = a1 * x1 + a2 * x2 + sig_e * rng.gauss(0.0, 1.0)
            x2, x1 = x1, x0
            if k >= n_burn:
                ti = k - n_burn
                for zi in range(5):
                    if z_wt[zi] != 0.0:
                        z_traces[zi][ti] += z_wt[zi] * x0

    # Stride by 3 -> 334 samples (~667 Hz effective, resolves 138 Hz > 4.8x per cycle!)
    idxs = list(range(0, n_sim, 3))
    t_ms = [round(i * 0.5, 2) for i in idxs]
    tip = [round(z_traces[0][i], 2) for i in idxs]
    tilt = [round(z_traces[1][i], 2) for i in idxs]
    foc = [round(z_traces[2][i], 2) for i in idxs]
    inst_rms = [
        round(math.sqrt(sum(z_traces[zi][i] ** 2 for zi in range(5))), 2)
        for i in idxs
    ]
    return t_ms, tip, tilt, foc, inst_rms


def extract_turbulence_dynamic_charts() -> dict[str, dict[str, object]]:
    """Generate static-matching analytical dynamic chart specs + 3D wind column for /turbulence/."""
    layers = get_normalized_layers()
    atm_def = compute_atmosphere_stats(DEFAULT_SEEING_ARCSEC, 1.0)
    r0_vk_m = float(atm_def["r0_vk_500_cm"]) / 100.0
    r0_k_m = float(atm_def["r0_kolm_500_cm"]) / 100.0
    l0_eff_m = float(atm_def["l0_eff_m"])
    rad_to_nm_500 = 500.0 / (2.0 * math.pi)

    # 1. turb_profile_and_spectrum_2x2.png — Exact 2x2 + 3D Atmospheric Wind Column view!
    r_grid = [round(10.0 ** (-1.7 + 3.25 * i / 90.0), 4) for i in range(91)]  # 0.02 m .. 35 m
    l0_weights: dict[float, float] = {}
    for l in layers:
        l0_v = float(l["L0_m"])
        l0_weights[l0_v] = l0_weights.get(l0_v, 0.0) + float(l["cn2_frac"])
    opd_sf_vk = [
        _r(math.sqrt(max(0.0, (r0_vk_m ** (-5.0 / 3.0)) * sum(w * _unit_sf_layer(rv, l0v) for l0v, w in l0_weights.items()))) * rad_to_nm_500, 2)
        for rv in r_grid
    ]
    opd_sf_k = [
        _r(math.sqrt(6.883877 * ((rv / r0_k_m) ** (5.0 / 3.0))) * rad_to_nm_500, 2)
        for rv in r_grid
    ]

    see_grid = [round(0.30 + 0.04 * i, 2) for i in range(31)]  # 0.30" .. 1.50"
    r0_500_curve, r0_165_curve, tau5_curve, opd_rms_curve = [], [], [], []
    for s in see_grid:
        st = compute_atmosphere_stats(s, 1.0)
        r0_500_curve.append(round(float(st["r0_vk_500_cm"]), 2))
        bands_st = st["bands"]  # type: ignore[index]
        # bands[0] = 0.50 um, bands[3] = 1.65 um (H)
        h_band = next((b for b in bands_st if abs(float(b["lambda_um"]) - 1.65) < 0.05), bands_st[-1])
        r0_165_curve.append(round(float(h_band["r0_cm"]), 2))
        tau5_curve.append(round(5.0 * float(bands_st[0]["tau0_ms"]), 2))
        opd_rms_curve.append(round(float(st["opd_vk_nm"]), 1))

    bl_l = [l for l in layers if l["is_bl"]]
    fa_l = [l for l in layers if not l["is_bl"]]

    # 3D Atmospheric Wind Column points (BL & FA)
    w3_bl = [
        {
            "vx": round(float(l["speed_mps"]) * math.cos(float(l["dir_rad"])), 2),
            "vy": round(float(l["speed_mps"]) * math.sin(float(l["dir_rad"])), 2),
            "z": round(float(l["alt_agl_m"]) / 1000.0, 2),
            "r": round(5.5 + 11.0 * math.sqrt(float(l["cn2_frac"])), 1),
            "label": f"L{l['index']} ({float(l['cn2_pct']):.1f}%)",
            "extra": f"L0={float(l['L0_m']):.0f} m · {float(l['alt_asl_m'])/1000:.2f} km ASL",
        }
        for l in bl_l
    ]
    w3_fa = [
        {
            "vx": round(float(l["speed_mps"]) * math.cos(float(l["dir_rad"])), 2),
            "vy": round(float(l["speed_mps"]) * math.sin(float(l["dir_rad"])), 2),
            "z": round(float(l["alt_agl_m"]) / 1000.0, 2),
            "r": round(5.5 + 11.0 * math.sqrt(float(l["cn2_frac"])), 1),
            "label": f"L{l['index']} ({float(l['speed_mps']):.1f} m/s, {float(l['cn2_pct']):.1f}%)",
            "extra": f"L0={float(l['L0_m']):.0f} m · {float(l['alt_asl_m'])/1000:.2f} km ASL",
        }
        for l in fa_l
    ]

    spec_profile: dict[str, object] = {
        "id": "turb_profile_and_spectrum",
        "views": [
            {
                "id": "grid2x2",
                "label": "2×2 Profile & Spectrum (Static Match)",
                "type": "multi",
                "cols": 2,
                "share_x": False,
                "panels": [
                    {
                        "type": "bar",
                        "horizontal": True,
                        "title": "Vertical Cn² Profile (71.4% BL L0=25 m | 28.6% FA L0=100 m)",
                        "y_label": "Relative Cn² Fraction [%]",
                        "y_unit": "%",
                        "categories": [f"L{l['index']}: {float(l['alt_asl_m'])/1000:.2f} km ({float(l['alt_agl_m'])/1000:.2f} AGL)" for l in layers],
                        "series": [
                            {
                                "name": "Cn² Share [%]",
                                "values": [round(float(l["cn2_pct"]), 2) for l in layers],
                                "colors": ["#2563eb" if l["is_bl"] else "#d97706" for l in layers],
                                "color": "#2563eb",
                            }
                        ],
                    },
                    {
                        "type": "scatter",
                        "title": "Nominal Layer Wind Vectors (Marker Area ∝ Cn²)",
                        "x_label": "Wind Velocity v_x [m/s]",
                        "y_label": "Wind Velocity v_y [m/s]",
                        "equal_aspect": True,
                        "vectors_from_origin": True,
                        "circles": [
                            {"cx": 0, "cy": 0, "r": r, "label": f"{r} m/s" if r in (10, 20) else "", "color": "#94a3b8"}
                            for r in (5, 10, 15, 20, 25)
                        ],
                        "series": [
                            {
                                "name": "Boundary Layer (L0–L3, 71.4% Cn²)",
                                "x": [round(float(l["speed_mps"]) * math.cos(float(l["dir_rad"])), 2) for l in bl_l],
                                "y": [round(float(l["speed_mps"]) * math.sin(float(l["dir_rad"])), 2) for l in bl_l],
                                "marker_sizes": [round(5.0 + 11.0 * math.sqrt(float(l["cn2_frac"])), 1) for l in bl_l],
                                "labels": [f"L{l['index']} ({float(l['cn2_pct']):.1f}%)" for l in bl_l],
                                "color": "#2563eb",
                                "points": True,
                            },
                            {
                                "name": "Free Atm / Jet (L4–L6, 28.6% Cn²)",
                                "x": [round(float(l["speed_mps"]) * math.cos(float(l["dir_rad"])), 2) for l in fa_l],
                                "y": [round(float(l["speed_mps"]) * math.sin(float(l["dir_rad"])), 2) for l in fa_l],
                                "marker_sizes": [round(5.0 + 11.0 * math.sqrt(float(l["cn2_frac"])), 1) for l in fa_l],
                                "labels": [f"L{l['index']} ({float(l['speed_mps']):.0f} m/s)" for l in fa_l],
                                "color": "#d97706",
                                "points": True,
                            },
                        ],
                    },
                    {
                        "type": "line",
                        "title": "Phase Structure Function: RMS OPD Difference √D_OPD(r) [nm]",
                        "x_label": "Spatial Separation r [m]",
                        "y_label": "RMS OPD Difference √D_OPD(r) [nm]",
                        "y_unit": "nm",
                        "log_x": True,
                        "log_y": True,
                        "x": r_grid,
                        "series": [
                            {"name": f"Default 7-Layer von Karman (L0=25/100 m, r0={r0_vk_m*100:.1f} cm)", "y": opd_sf_vk, "color": "#1d4ed8", "width": 2.4},
                            {"name": f"Pure Kolmogorov (L0=∞, r0={r0_k_m*100:.1f} cm)", "y": opd_sf_k, "color": "#64748b", "dash": "dashed"},
                        ],
                        "vlines": [
                            {"x": 0.13, "label": "AO3k pitch 0.13 m", "color": "#059669"},
                            {"x": DEFAULT_TEL_DIAM_M, "label": f"Subaru D={DEFAULT_TEL_DIAM_M} m", "color": "#dc2626"},
                            {"x": round(l0_eff_m, 1), "label": f"L0_eff={l0_eff_m:.0f} m", "color": "#7c3aed"},
                        ],
                    },
                    {
                        "type": "line",
                        "title": "Turbulence Scaling vs. Seeing (D = 7.95 m, Nominal Wind)",
                        "x_label": "Zenith Seeing FWHM at 0.50 μm [arcsec]",
                        "y_label": "r0 [cm] | 5 × τ0 [ms]",
                        "y2_label": "Entrance-Pupil OPD RMS (von Karman) [nm]",
                        "y2_unit": "nm",
                        "x": see_grid,
                        "series": [
                            {"name": "r0 @ 0.50 μm [cm]", "y": r0_500_curve, "color": "#2563eb"},
                            {"name": "r0 @ 1.65 μm (H) [cm]", "y": r0_165_curve, "color": "#0891b2", "dash": "dashdot"},
                            {"name": "5 × τ0 @ 0.50 μm [ms]", "y": tau5_curve, "color": "#7c3aed", "dash": "dashed"},
                            {"name": "Pupil OPD RMS (von Karman) [nm]", "y": opd_rms_curve, "color": "#dc2626", "width": 2.3, "y_axis": 2},
                        ],
                        "vlines": [
                            {"x": 0.60, "label": '0.60" good', "color": "#059669"},
                            {"x": DEFAULT_SEEING_ARCSEC, "label": 'Default 0.80"', "color": "#dc2626"},
                        ],
                    },
                ],
            },
            {
                "id": "wind3d",
                "label": "3D Atmospheric Wind Column (vx, vy, z)",
                "type": "wind3d",
                "title": "Maunakea 7-Layer 3D Atmospheric Wind Column (Marker Size ∝ Cn²)",
                "z_label": "Altitude AGL [km]",
                "series": [
                    {"name": "Boundary Layer (L0–L3, L0=25 m)", "color": "#2563eb", "shape": "circle", "points": w3_bl},
                    {"name": "Free Atmosphere / Jet (L4–L6, L0=100 m)", "color": "#d97706", "shape": "diamond", "points": w3_fa},
                ],
            },
        ],
    }

    # 2. turb_vibrations_2x2.png — Exact 2x2 matching static PNG!
    # Dense frequency grid (linear 2..200 Hz + fine sampling around each AR(2) peak)
    f_pts: set[float] = {round(2.0 + 198.0 * i / 180.0, 2) for i in range(181)}
    for m in DEFAULT_VIB_MODES:
        f0 = float(m["f0_hz"])
        for df in (-3.0, -1.5, -0.7, -0.35, -0.15, 0.0, 0.15, 0.35, 0.7, 1.5, 3.0):
            fv = round(f0 + df, 2)
            if 2.0 <= fv <= 200.0:
                f_pts.add(fv)
    f_vib = sorted(f_pts)
    tot_var = DEFAULT_VIB_RMS_NM ** 2

    # Compute exact one-sided PSD per Zernike mode Z2..Z6 (matching static Panel 1!)
    z_names = ("Z2 (Tip)", "Z3 (Tilt)", "Z4 (Defocus)", "Z5 (Oblique Astig)", "Z6 (Vertical Astig)")
    z_colors = ("#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706")
    z_psd = [[0.0] * len(f_vib) for _ in range(5)]
    for m in DEFAULT_VIB_MODES:
        f0 = float(m["f0_hz"])
        zeta = float(m["zeta"])
        v_m = tot_var * float(m["share"])
        z_wt = [float(w) for w in m["z_wt"]]  # type: ignore[union-attr]
        for k, f in enumerate(f_vib):
            p_line = _ar2_psd(f, f0, zeta, v_m)
            for zi in range(5):
                if z_wt[zi] != 0.0:
                    z_psd[zi][k] += (z_wt[zi] ** 2) * p_line

    # Reverse-cumulative RMS (>= f) for Total, Z2, Z3, Z4 (matching static Panel 2!)
    tot_psd = [sum(z_psd[zi][k] for zi in range(5)) for k in range(len(f_vib))]
    def _rev_cum_rms(psd_arr: list[float]) -> list[float]:
        rem = [0.0] * len(f_vib)
        for k in range(len(f_vib) - 2, -1, -1):
            rem[k] = rem[k + 1] + 0.5 * (psd_arr[k] + psd_arr[k + 1]) * (f_vib[k + 1] - f_vib[k])
        return [round(math.sqrt(max(0.0, v)), 2) for v in rem]

    vib_z_rms = [
        round(math.sqrt(sum(tot_var * float(m["share"]) * (float(m["z_wt"][zi]) ** 2) for m in DEFAULT_VIB_MODES)), 1)  # type: ignore[index]
        for zi in range(5)
    ]
    psd_series = [
        {"name": f"{z_names[zi]} ({vib_z_rms[zi]:.1f} nm)", "y": [_r(max(1e-5, y), 4) for y in z_psd[zi]], "color": z_colors[zi]}
        for zi in range(5)
    ]
    v_peak_lines = [
        {"x": float(m["f0_hz"]), "label": f"{float(m['f0_hz']):g} Hz", "color": "#94a3b8"}
        for m in DEFAULT_VIB_MODES
    ]

    # Deterministic 0.5 s stochastic beating realization (Panel 3)
    t_ms, tip_ts, tilt_ts, foc_ts, inst_rms_ts = _simulate_vib_realization_500ms()

    # Per-line stationary RMS bars (Panel 4, matching static!)
    line_cats = [f"{float(m['f0_hz']):g} Hz (Q~{int(round(1.0/(2.0*float(m['zeta']))))})" for m in DEFAULT_VIB_MODES]
    line_rms = [round(DEFAULT_VIB_RMS_NM * math.sqrt(float(m["share"])), 1) for m in DEFAULT_VIB_MODES]
    line_colors = ["#0284c7", "#2563eb", "#7c3aed", "#d97706", "#dc2626"]

    spec_vib: dict[str, object] = {
        "id": "turb_vibrations",
        "type": "multi",
        "cols": 2,
        "share_x": False,
        "panels": [
            {
                "type": "line",
                "title": "Exact Stationary AR(2) Vibration PSD Across Z2–Z6",
                "x_label": "Frequency [Hz]",
                "y_label": "One-Sided OPD PSD [nm² / Hz]",
                "y_unit": "nm²/Hz",
                "log_y": True,
                "y_min": 1e-5,
                "x": f_vib,
                "series": psd_series,
                "vlines": v_peak_lines,
            },
            {
                "type": "line",
                "title": "Reverse-Cumulative Vibration Budget (RMS ≥ f)",
                "x_label": "Lower Frequency Bound f [Hz]",
                "y_label": "Reverse-Cumulative OPD RMS [nm]",
                "y_unit": "nm",
                "y_min": 0.0,
                "x": f_vib,
                "series": [
                    {"name": "Total reverse-cum. RMS (≥ f)", "y": _rev_cum_rms(tot_psd), "color": "#111827", "width": 2.5},
                    {"name": "Tip Z2 (≥ f)", "y": _rev_cum_rms(z_psd[0]), "color": "#2563eb", "dash": "dashed"},
                    {"name": "Tilt Z3 (≥ f)", "y": _rev_cum_rms(z_psd[1]), "color": "#dc2626", "dash": "dashed"},
                    {"name": "Focus Z4 (≥ f)", "y": _rev_cum_rms(z_psd[2]), "color": "#059669", "dash": "dashdot"},
                ],
                "vlines": v_peak_lines,
            },
            {
                "type": "line",
                "title": "0.5 s Stochastic Beating Realization (2 kHz AR(2))",
                "x_label": "Physical Time t [ms]",
                "y_label": "Modal OPD Amplitude [nm]",
                "y_unit": "nm",
                "is_timeseries": True,
                "x": t_ms,
                "series": [
                    {"name": "Tip Z2 [nm]", "y": tip_ts, "color": "#2563eb"},
                    {"name": "Tilt Z3 [nm]", "y": tilt_ts, "color": "#dc2626"},
                    {"name": "Focus Z4 [nm]", "y": foc_ts, "color": "#059669"},
                    {"name": "Inst. Total RMS [nm]", "y": inst_rms_ts, "color": "#111827", "dash": "dashed"},
                ],
            },
            {
                "type": "bar",
                "title": "Per-Line Stationary RMS Budget (Total = 45.0 nm)",
                "y_label": "Per-Line Stationary RMS [nm]",
                "y_unit": "nm",
                "categories": line_cats,
                "series": [{"name": "Line RMS [nm]", "values": line_rms, "colors": line_colors, "color": "#2563eb"}],
            },
        ],
    }

    return {
        "turb_profile_and_spectrum_2x2.png": spec_profile,
        "turb_vibrations_2x2.png": spec_vib,
    }


# =============================================================================
# 3. Technical Report Dynamic Chart Specs & 3D Views
# =============================================================================

_CHROM_BAND_ORDER = (
    "VIS_600_800",
    "VIS_800_900",
    "VIS_600_900",
    "IR_900_2500",
    "I",
    "J",
    "H",
    "K",
)
_CHROM_BAND_LABELS = {
    "VIS_600_800": "VIS 600–800",
    "VIS_800_900": "VIS 800–900",
    "VIS_600_900": "VIS 600–900",
    "IR_900_2500": "IR 900–2500",
    "I": "I (700–900)",
    "J": "J (1175–1345)",
    "H": "H (1500–1780)",
    "K": "K (2030–2370)",
}
_CHROM_BAND_LD_MAS = {
    "VIS_600_800": 18.2,
    "VIS_800_900": 22.1,
    "VIS_600_900": 19.5,
    "IR_900_2500": 44.1,
    "I": 20.8,
    "J": 32.7,
    "H": 42.6,
    "K": 57.1,
}


def _ordered_chrom_bands(raw_bands: set[str]) -> list[str]:
    out = [b for b in _CHROM_BAND_ORDER if b in raw_bands]
    for b in sorted(raw_bands):
        if b not in out:
            out.append(b)
    return out


def _build_chrom_disp_specs(out_dir: Path) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}

    x_bands_nm = [
        {"x0": 600, "x1": 900, "color": "rgba(59,130,246,0.08)", "label": "VIS/I"},
        {"x0": 1175, "x1": 1345, "color": "rgba(245,158,11,0.09)", "label": "J"},
        {"x0": 1500, "x1": 1780, "color": "rgba(239,68,68,0.09)", "label": "H"},
        {"x0": 2030, "x1": 2370, "color": "rgba(139,92,246,0.09)", "label": "K"},
    ]

    # fig1 — Exact 2x2 matching static PNG!
    cols, rows = _read_csv_rows(out_dir / "fig1_instrument_dispersion_and_aberrations.csv")
    if rows and "lambda_nm" in cols:
        idxs = _downsample_indices(len(rows), 195)
        x_lam = _col_series(rows, idxs, "lambda_nm", digits=1)
        p1_series = [
            {"name": lbl, "y": _col_series(rows, idxs, c, digits=3), "color": clr, "dash": dash, "width": w}
            for c, lbl, clr, dash, w in (
                ("default_vis_tx_mas", "Default SCExAO Total (BS_SCExAO + NIRWFS v2)", "#111827", "", 2.5),
                ("ao188_bs_scexao_tx_mas", "BS1 SCExAO (3 mm SiO2 @ 45°)", "#2563eb", "", 1.9),
                ("nirwfs_v2_tx_mas", "NIRWFS v2 (5 mm SiO2 @ 12°)", "#7c3aed", "", 1.8),
                ("ao188_bs_ircs_tx_mas", "BS1 IRCS (20.43 mm CaF2 + wedge)", "#059669", "dashed", 1.9),
                ("ao188_bs_ltao_tx_mas", "BS1 LTAO (20 mm SiO2 @ 45°)", "#dc2626", "dashed", 1.9),
                ("ltao_pickoff_comp_tx_mas", "LTAO Pickoff + BaF2 Comp. (tx)", "#d97706", "dotted", 2.0),
            )
            if c in cols
        ]
        # Panel (b) 2D Instrument Dispersion Locus
        l_def_x = _col_series(rows, idxs, "default_vis_tx_mas", digits=2)
        l_ircs_x = _col_series(rows, idxs, "ao188_bs_ircs_tx_mas", digits=2)
        l_ltao_x = _col_series(rows, idxs, "ltao_pickoff_comp_tx_mas", digits=2)
        l_ltao_y = _col_series(rows, idxs, "ltao_pickoff_comp_ty_mas", digits=2)
        l_comb_x = [
            _r((a or 0.0) + (b or 0.0), 2) if (a is not None and b is not None) else None
            for a, b in zip(l_def_x, l_ltao_x)
        ]
        lam_lbls = [f"{int(v)} nm" if v is not None else "" for v in x_lam]
        p2_series = [
            {"name": "Default SCExAO (linear +X)", "x": l_def_x, "y": [0.0] * len(idxs), "labels": lam_lbls, "color": "#111827", "connect": True, "points": False, "width": 2.4},
            {"name": "BS1 IRCS (linear +X)", "x": l_ircs_x, "y": [0.0] * len(idxs), "labels": lam_lbls, "color": "#059669", "dash": "dashed", "connect": True, "points": False},
            {"name": "LTAO Pickoff + BaF2 (curved 2D)", "x": l_ltao_x, "y": l_ltao_y, "labels": lam_lbls, "color": "#d97706", "connect": True, "points": False, "width": 2.4},
            {"name": "Default + LTAO Pickoff/Comp", "x": l_comb_x, "y": l_ltao_y, "labels": lam_lbls, "color": "#be185d", "dash": "dashdot", "connect": True, "points": False},
        ]
        # Panel (c) Chromatic Zernikes ONLY (no mixed % shear!)
        p3_series = [
            {"name": lbl, "y": _col_series(rows, idxs, c, scale=sc, digits=3), "color": clr, "dash": dash}
            for c, lbl, clr, dash, sc in (
                ("default_vis_z4_nm_rms", "Default SCExAO Focus ΔZ4 [nm]", "#111827", "", 1.0),
                ("ao188_bs_ltao_z4_nm_rms", "BS1 LTAO Focus ΔZ4 [nm]", "#dc2626", "dashed", 1.0),
                ("ao188_hwp_z4_nm_rms", "AO188 HWP Focus ΔZ4 [nm]", "#64748b", "dotted", 1.0),
                ("ao188_bs_ircs_z6_nm_rms", "BS1 IRCS Astig ΔZ6 [nm]", "#059669", "dashdot", 1.0),
                ("ao188_bs_ircs_z8_nm_rms", "BS1 IRCS Coma ΔZ8 × 10 [nm]", "#0891b2", "dotted", 10.0),
            )
            if c in cols
        ]
        # Panel (d) Pupil Chromatic Shear ONLY (+ secondary right axis mm on 7.95 m M1!)
        p4_series = []
        if "default_ir_pup_px_pct" in cols:
            p4_series.append({"name": "SCExAO VIS/IR Dichroic (7 mm SiO2)", "y": _col_series(rows, idxs, "default_ir_pup_px_pct", digits=4), "color": "#0284c7", "width": 2.3})
        if "ao188_bs_ircs_px_pct" in cols:
            p4_series.append({"name": "BS1 IRCS Wedge Exit-Angle Shear", "y": _col_series(rows, idxs, "ao188_bs_ircs_px_pct", digits=4), "color": "#059669", "dash": "dashed"})

        out["fig1_instrument_dispersion_and_aberrations.png"] = {
            "id": "chrom_fig1",
            "type": "multi",
            "cols": 2,
            "share_x": False,
            "panels": [
                {"type": "line", "title": "(a) Instrument-Only Lateral Chromatic Dispersion", "x_label": "Wavelength λ [nm]", "y_label": "Sky Dispersion Δθx [mas]", "y_unit": "mas", "x": x_lam, "x_bands": x_bands_nm, "series": p1_series},
                {"type": "scatter", "title": "(b) 2D Instrument Dispersion Locus (Δθx vs Δθy)", "x_label": "Bench-X Dispersion Δθx [mas]", "y_label": "Bench-Y Dispersion Δθy [mas]", "series": p2_series},
                {"type": "line", "title": "(c) Chromatic Focus (Z4), Astig (Z6) & Coma (Z8×10)", "x_label": "Wavelength λ [nm]", "y_label": "Chromatic Zernike WFE [nm RMS]", "y_unit": "nm", "x": x_lam, "x_bands": x_bands_nm, "series": p3_series},
                {"type": "line", "title": "(d) Instrument-Only Pupil Chromatic Shear", "x_label": "Wavelength λ [nm]", "y_label": "Pupil Shift [% D_pup]", "y_unit": "%", "y2_scale": 79.5, "y2_label": "Shift on 7.95 m M1 [mm]", "x": x_lam, "x_bands": x_bands_nm, "series": p4_series},
            ],
        }

    # fig2 — Exact 2x2 comparing ALL 8 bands side-by-side across the 5 optical configs!
    cols, rows = _read_csv_rows(out_dir / "fig2_instrument_band_budget_summary.csv")
    if rows and "band_key" in cols and "entity_key" in cols:
        bands = _ordered_chrom_bands({str(r["band_key"]) for r in rows if r.get("band_key")})
        b_cats = [_CHROM_BAND_LABELS.get(b, b) for b in bands]
        lut: dict[tuple[str, str], dict[str, str]] = {
            (str(r["entity_key"]), str(r["band_key"])): r for r in rows
        }
        cfg_defs = (
            ("default_scexao", "Default SCExAO", "#1e293b"),
            ("with_hwp", "+ AO188 HWP", "#64748b"),
            ("bs_ircs", "BS1 = IRCS (CaF2)", "#059669"),
            ("bs_ltao", "BS1 = LTAO (20 mm)", "#dc2626"),
            ("with_ltao_pickoff", "+ LTAO Pickoff/Comp", "#d97706"),
        )
        present_cfgs = [c for c in cfg_defs if any((c[0], b) in lut for b in bands)]
        if present_cfgs:
            one_ld_vals = [_CHROM_BAND_LD_MAS.get(b) for b in bands]
            p2a = {
                "type": "bar",
                "title": "(a) Lateral Chromatic Dispersion P-V (Log Scale vs 1 λ/D)",
                "y_label": "Instrument Dispersion P-V [mas]",
                "y_unit": "mas",
                "log_y": True,
                "categories": b_cats,
                "ref_line": {"name": "1 λ/D (7.95 m)", "values": one_ld_vals, "color": "#2563eb", "dash": "dashed"},
                "series": [
                    {"name": lbl, "values": [_r(_sf((lut.get((ek, b)) or {}).get("disp_pv_mas")), 2) for b in bands], "color": clr}
                    for ek, lbl, clr in present_cfgs
                ],
            }
            p2b = {
                "type": "bar",
                "title": "(b) Instrument-Only Chromatic Defocus ΔZ4",
                "y_label": "Chromatic Focus ΔZ4 P-V [nm RMS]",
                "y_unit": "nm",
                "categories": b_cats,
                "series": [
                    {"name": lbl, "values": [_r(_sf((lut.get((ek, b)) or {}).get("focus_z4_pv_nm_rms")), 2) for b in bands], "color": clr}
                    for ek, lbl, clr in present_cfgs
                ],
            }
            ac_cfgs = [c for c in present_cfgs if c[0] in ("default_scexao", "bs_ircs", "bs_ltao")]
            p2c = {
                "type": "bar",
                "title": "(c) Chromatic Astigmatism (Bars) & Coma (Circles, Log Scale)",
                "y_label": "Astig / Coma [nm RMS]",
                "y_unit": "nm",
                "log_y": True,
                "categories": b_cats,
                "series": [
                    {"name": f"{lbl} Astig", "values": [_r(_sf((lut.get((ek, b)) or {}).get("astig_pv_nm_rms")), 4) for b in bands], "color": clr}
                    for ek, lbl, clr in ac_cfgs
                ] + [
                    {"name": f"{lbl} Coma (○)", "values": [_r(_sf((lut.get((ek, b)) or {}).get("coma_pv_nm_rms")), 4) for b in bands], "color": clr, "marker_only": True}
                    for ek, lbl, clr in ac_cfgs
                ],
            }
            sh_cfgs = [
                ("default_scexao", "Default SCExAO (IR Dichroic)", "#0284c7"),
                ("bs_ircs", "BS1 IRCS Swap (Wedge + Dichroic)", "#059669"),
                ("scexao_vis_ir_dichro", "Dichroic Substrate Alone", "#94a3b8"),
            ]
            p2d = {
                "type": "bar",
                "title": "(d) Lateral Pupil Chromatic Shear by Band",
                "y_label": "Pupil Shear P-V [% D_pup]",
                "y_unit": "%",
                "y2_scale": 79.5,
                "y2_label": "Shift on 7.95 m M1 [mm]",
                "categories": b_cats,
                "series": [
                    {"name": lbl, "values": [_r(_sf((lut.get((ek, b)) or {}).get("pup_shear_pv_pct")), 4) for b in bands], "color": clr}
                    for ek, lbl, clr in sh_cfgs
                    if any((ek, b) in lut for b in bands)
                ],
            }
            out["fig2_instrument_band_budget_summary.png"] = {
                "id": "chrom_fig2",
                "type": "multi",
                "cols": 2,
                "share_x": False,
                "panels": [p2a, p2b, p2c, p2d],
            }

    # fig3 & fig4 — FIXED axes (X=ΔAz, Y=ΔEl), proper φ=90° default, 1 λ/D Airy circle + 3D Chromatic Ribbon!
    for png_name, csv_name, cid in (
        ("fig3_2d_dispersion_trajectories_vis_i.png", "fig3_2d_dispersion_trajectories_vis_i.csv", "chrom_fig3"),
        ("fig4_2d_dispersion_trajectories_ir_jhk.png", "fig4_2d_dispersion_trajectories_ir_jhk.csv", "chrom_fig4"),
    ):
        cols, rows = _read_csv_rows(out_dir / csv_name)
        if not rows or "band_key" not in cols:
            continue
        bands = _ordered_chrom_bands({str(r["band_key"]) for r in rows if r.get("band_key")})
        # Numeric sort of phi_deg, putting 90.0° FIRST (true 2D curved trajectory!)
        phi_nums = sorted({_sf(r.get("phi_deg")) for r in rows if _sf(r.get("phi_deg")) is not None})
        phi_order = [p for p in (90.0, 180.0, 0.0) if p in phi_nums] + [p for p in phi_nums if p not in (90.0, 180.0, 0.0)]
        views_t: list[dict[str, object]] = []
        el_styles = (
            (90.0, "El=90° (Zenith)", "#64748b"),
            (45.0, "El=45°", "#2563eb"),
            (30.0, "El=30°", "#d97706"),
        )
        for b in bands:
            blbl = _CHROM_BAND_LABELS.get(b, b)
            ld_diam = _CHROM_BAND_LD_MAS.get(b, 20.0)
            circle_r = round(0.5 * ld_diam, 2)
            b_rows = [r for r in rows if r.get("band_key") == b]
            for phi in phi_order:
                s2d: list[dict[str, object]] = []
                s3d: list[dict[str, object]] = []
                for el_val, el_lbl, clr in el_styles:
                    seg = [
                        r for r in b_rows
                        if _sf(r.get("el_deg")) == el_val and _sf(r.get("phi_deg")) == phi
                    ]
                    seg.sort(key=lambda r: float(r.get("lambda_nm") or 0.0))
                    if not seg:
                        continue
                    lams = [_r(_sf(r.get("lambda_nm")), 1) for r in seg]
                    lam_lbls = [f"{v:g} nm" if v is not None else "" for v in lams]
                    # Static PNG convention: X = Cross-Elevation / Azimuth ΔAz, Y = Elevation ΔEl!
                    def_x = [_r(_sf(r.get("def_az_mas")), 3) for r in seg]
                    def_y = [_r(_sf(r.get("def_el_mas")), 3) for r in seg]
                    opt_x = [_r(_sf(r.get("opt_az_mas")), 3) for r in seg]
                    opt_y = [_r(_sf(r.get("opt_el_mas")), 3) for r in seg]
                    s2d.append({"name": f"Default ADC · {el_lbl}", "x": def_x, "y": def_y, "labels": lam_lbls, "color": clr, "dash": "dashed", "connect": True, "points": True})
                    s2d.append({"name": f"Band-Opt 2D ADC · {el_lbl}", "x": opt_x, "y": opt_y, "labels": lam_lbls, "color": clr, "width": 2.6, "connect": True, "points": True})
                    s3d.append({"name": f"Default ADC · {el_lbl}", "x": def_x, "y": def_y, "z": lams, "labels": lam_lbls, "color": clr, "dash": "dashed"})
                    s3d.append({"name": f"Band-Opt 2D ADC · {el_lbl}", "x": opt_x, "y": opt_y, "z": lams, "labels": lam_lbls, "color": clr, "width": 2.8})
                    if el_val == 30.0:
                        pre_x = [_r(_sf(r.get("pre_az_mas")), 2) for r in seg]
                        pre_y = [_r(_sf(r.get("pre_el_mas")), 2) for r in seg]
                        s2d.append({"name": "Pre-ADC (El=30°, toggle on)", "x": pre_x, "y": pre_y, "labels": lam_lbls, "color": "#94a3b8", "dash": "dotted", "connect": True, "points": False, "hidden_by_default": True})
                if not s2d:
                    continue
                phi_key = f"{int(phi)}"
                views_t.append(
                    {
                        "id": f"{b}|{phi_key}|2d",
                        "type": "scatter",
                        "equal_aspect": True,
                        "title": f"{blbl} — 2D Focal-Plane Dispersion @ φ = {int(phi)}° (1 λ/D = {ld_diam:.1f} mas)",
                        "x_label": "Cross-Elevation / Azimuth Residual ΔAz(λ) [mas]",
                        "y_label": "Elevation Residual ΔEl(λ) [mas]",
                        "circles": [{"cx": 0, "cy": 0, "r": circle_r, "label": f"1 λ/D diam ({ld_diam:.1f} mas)", "color": "#64748b"}],
                        "series": s2d,
                    }
                )
                views_t.append(
                    {
                        "id": f"{b}|{phi_key}|3d",
                        "type": "curve3d",
                        "title": f"{blbl} — 3D Chromatic Ribbon (ΔAz, ΔEl, λ) @ φ = {int(phi)}°",
                        "x_label": "ΔAz [mas]",
                        "y_label": "ΔEl [mas]",
                        "z_label": "λ [nm]",
                        "cylinder_r": circle_r,
                        "cylinder_label": f"1 λ/D ({ld_diam:.1f} mas)",
                        "series": s3d,
                    }
                )
        if views_t:
            out[png_name] = {
                "id": cid,
                "view_groups": [
                    {"key": "band", "label": "Band", "options": [{"val": b, "label": _CHROM_BAND_LABELS.get(b, b)} for b in bands]},
                    {"key": "phi", "label": "Azimuth φ", "options": [{"val": f"{int(p)}", "label": f"φ={int(p)}°" + (" (2D)" if p == 90 else "")} for p in phi_order]},
                    {"key": "mode", "label": "View", "options": [{"val": "2d", "label": "2D Plane + Airy Circle"}, {"val": "3d", "label": "3D Chromatic Ribbon"}]},
                ],
                "views": views_t,
            }

    # fig5 & fig6 — FIXED LOG COLORBAR + Cyan ADC saturation contour + Interactive 3D Polar Sky Dome!
    for png_name, csv_name, cid in (
        ("fig5_2d_maps_el_az_vis_i.png", "fig5_2d_maps_el_az_vis_i.csv", "chrom_fig5"),
        ("fig6_2d_maps_el_az_ir_jhk.png", "fig6_2d_maps_el_az_ir_jhk.csv", "chrom_fig6"),
    ):
        cols, rows = _read_csv_rows(out_dir / csv_name)
        if not rows or "band_key" not in cols:
            continue
        bands = _ordered_chrom_bands({str(r["band_key"]) for r in rows if r.get("band_key")})
        hm_metrics = (
            ("opt_pv_mas", "Band-Optimized PV [mas]", "mas", "magma_r", True),
            ("def_pv_mas", "Default ADC PV [mas]", "mas", "magma_r", True),
            ("gain_pv", "Gain Factor (Def / Opt)", "×", "viridis", True),
            ("opt_pup_pv_pct", "Opt Pupil Shear [%]", "%", "viridis", False),
        )
        views_hm: list[dict[str, object]] = []
        for b in bands:
            blbl = _CHROM_BAND_LABELS.get(b, b)
            b_rows = [r for r in rows if r.get("band_key") == b]
            az_all = sorted({float(r["az_phi_deg"]) for r in b_rows if _sf(r.get("az_phi_deg")) is not None})
            el_all = sorted({float(r["el_deg"]) for r in b_rows if _sf(r.get("el_deg")) is not None})
            az_idx = _downsample_indices(len(az_all), 37)
            el_idx = _downsample_indices(len(el_all), 25)
            az_sel = [az_all[i] for i in az_idx]
            el_sel = [el_all[i] for i in el_idx]
            az_map = {v: i for i, v in enumerate(az_sel)}
            el_map = {v: j for j, v in enumerate(el_sel)}
            sat_grid: list[list[int]] = [[0] * len(az_sel) for _ in range(len(el_sel))]
            has_sat = "opt_saturated" in cols
            if has_sat:
                for r in b_rows:
                    av, ev = _sf(r.get("az_phi_deg")), _sf(r.get("el_deg"))
                    if av in az_map and ev in el_map:
                        sv = str(r.get("opt_saturated") or "").strip().lower()
                        sat_grid[el_map[ev]][az_map[av]] = 1 if sv in ("1", "true", "yes") else 0

            for mk, mlbl, munit, cm, use_log in hm_metrics:
                if mk not in cols:
                    continue
                grid: list[list[float | None]] = [[None] * len(az_sel) for _ in range(len(el_sel))]
                for r in b_rows:
                    av, ev = _sf(r.get("az_phi_deg")), _sf(r.get("el_deg"))
                    if av in az_map and ev in el_map:
                        grid[el_map[ev]][az_map[av]] = _r(_sf(r.get(mk)), 3)
                common_map: dict[str, object] = {
                    "x_label": "Derotator Azimuth φ [deg]",
                    "y_label": "Telescope Elevation [deg]",
                    "z_label": mlbl,
                    "z_unit": munit,
                    "cmap": cm,
                    "log_z": use_log,
                    "x_vals": [round(v, 1) for v in az_sel],
                    "y_vals": [round(v, 1) for v in el_sel],
                    "z": grid,
                }
                if has_sat:
                    common_map["sat_mask"] = sat_grid
                views_hm.append(
                    {
                        "id": f"{b}|{mk}|3d",
                        "type": "surface3d",
                        "polar": True,
                        "title": f"{blbl} — 3D Polar Sky Dome: {mlbl} (Cyan = ADC ψ=90° Saturation)",
                        **common_map,
                    }
                )
                views_hm.append(
                    {
                        "id": f"{b}|{mk}|2d",
                        "type": "heatmap",
                        "title": f"{blbl} — {mlbl} (Log-Color El × Az Map + 1D Slices)",
                        **common_map,
                    }
                )
        if views_hm:
            out[png_name] = {
                "id": cid,
                "view_groups": [
                    {"key": "band", "label": "Band", "options": [{"val": b, "label": _CHROM_BAND_LABELS.get(b, b)} for b in bands]},
                    {"key": "metric", "label": "Metric", "options": [{"val": mk, "label": mlbl} for mk, mlbl, _, _, _ in hm_metrics if mk in cols]},
                    {"key": "mode", "label": "View", "options": [{"val": "3d", "label": "3D Sky Dome"}, {"val": "2d", "label": "2D Log Heatmap + Slices"}]},
                ],
                "views": views_hm,
            }

    # fig7 — FIXED LOG-Y + Reversed X (90°→20°) + ALL 3 Azimuths (φ=0°, 90°, 180°) + 1 λ/D & 0.1 λ/D lines!
    cols, rows = _read_csv_rows(out_dir / "fig7_elevation_azimuth_curves_all_bands.csv")
    if rows and "band_key" in cols:
        bands = _ordered_chrom_bands({str(r["band_key"]) for r in rows if r.get("band_key")})
        views_7: list[dict[str, object]] = []
        phi_styles = (
            (0.0, "φ=0° (Aligned)", "#dc2626"),
            (90.0, "φ=90° (Orthogonal)", "#2563eb"),
            (180.0, "φ=180° (Anti-aligned)", "#059669"),
        )
        for b in bands:
            blbl = _CHROM_BAND_LABELS.get(b, b)
            ld_mas = _CHROM_BAND_LD_MAS.get(b)
            b_rows = [r for r in rows if r.get("band_key") == b]
            s7: list[dict[str, object]] = []
            # Pre-ADC dotted reference (φ=0°)
            sub0 = sorted([r for r in b_rows if _sf(r.get("az_phi_deg")) == 0.0], key=lambda r: float(r.get("el_deg") or 0.0))
            if sub0 and "pre_pv_mas" in cols:
                s7.append(
                    {
                        "name": "Pre-ADC (atm + inst, φ=0°)",
                        "x": [round(float(r["el_deg"]), 2) for r in sub0],
                        "y": [_r(_sf(r.get("pre_pv_mas")), 3) for r in sub0],
                        "color": "#94a3b8",
                        "dash": "dotted",
                    }
                )
            for phi_v, plbl, clr in phi_styles:
                sub = sorted([r for r in b_rows if _sf(r.get("az_phi_deg")) == phi_v], key=lambda r: float(r.get("el_deg") or 0.0))
                if not sub:
                    continue
                xs_p = [round(float(r["el_deg"]), 2) for r in sub]
                s7.append({"name": f"Default ADC · {plbl}", "x": xs_p, "y": [_r(_sf(r.get("def_pv_mas")), 3) for r in sub], "color": clr, "dash": "dashed"})
                s7.append({"name": f"Band-Opt 2D ADC · {plbl}", "x": xs_p, "y": [_r(_sf(r.get("opt_pv_mas")), 3) for r in sub], "color": clr, "width": 2.4})
            if not s7:
                continue
            hlines = []
            if ld_mas:
                hlines.append({"y": ld_mas, "label": f"1 λ/D ({ld_mas:.1f} mas)", "color": "#475569"})
                hlines.append({"y": round(0.1 * ld_mas, 2), "label": "0.1 λ/D", "color": "#94a3b8"})
            views_7.append(
                {
                    "id": b,
                    "label": blbl,
                    "type": "line",
                    "title": f"{blbl} — Residual Chromatic Dispersion vs Elevation (Log Scale, All Azimuths)",
                    "x_label": "Telescope Elevation [deg] (Zenith 90° → 20°)",
                    "y_label": "Residual Dispersion P-V [mas]",
                    "y_unit": "mas",
                    "log_y": True,
                    "reverse_x": True,
                    "y_min": 0.02,
                    "series": s7,
                    "hlines": hlines,
                }
            )
        if views_7:
            out["fig7_elevation_azimuth_curves_all_bands.png"] = {"id": "chrom_fig7", "views": views_7}

    # fig8 — EXACT 2x2 matching ALL 4 panels of static PNG (ψ, |ΔPA|, Log-Y Pupil Shear, Hardware Swap)!
    cols, rows = _read_csv_rows(out_dir / "fig8_adc_angles_pupil_shear_and_configs.csv")
    if rows and "band_key" in cols:
        sec_ang = [r for r in rows if r.get("section") == "adc_angles_and_pupil"]
        sec_hw = [r for r in rows if r.get("section") == "hardware_swap"]
        b_styles = (
            ("VIS_600_800", "VIS 600–800", "#2563eb", "dotted"),
            ("VIS_600_900", "VIS 600–900", "#4f46e5", "dashed"),
            ("IR_900_2500", "IR 900–2500", "#7c3aed", ""),
            ("J", "J (1175–1345)", "#d97706", ""),
            ("H", "H (1500–1780)", "#dc2626", ""),
            ("K", "K (2030–2370)", "#7f1d1d", ""),
        )
        p8_a_ser: list[dict[str, object]] = []
        p8_b_ser: list[dict[str, object]] = []
        p8_c_ser: list[dict[str, object]] = []
        added_def_psi = False
        for bk, blbl, clr, dash_c in b_styles:
            sub90 = sorted(
                [r for r in sec_ang if r.get("band_key") == bk and _sf(r.get("az_phi_deg")) == 90.0],
                key=lambda r: float(r.get("el_deg") or 0.0),
            )
            if sub90:
                xs90 = [round(float(r["el_deg"]), 2) for r in sub90]
                if not added_def_psi:
                    p8_a_ser.append({"name": "Default LUT ('whole', atm-only)", "x": xs90, "y": [_r(_sf(r.get("def_psi_deg")), 2) for r in sub90], "color": "#111827", "dash": "dashed", "width": 2.4})
                    added_def_psi = True
                p8_a_ser.append({"name": f"{blbl} (φ=90°)", "x": xs90, "y": [_r(_sf(r.get("opt_psi_deg")), 2) for r in sub90], "color": clr})
                p8_b_ser.append({"name": blbl, "x": xs90, "y": [_r(abs(_sf(r.get("opt_pa_deg")) or 0.0), 2) for r in sub90], "color": clr})
            sub0 = sorted(
                [r for r in sec_ang if r.get("band_key") == bk and _sf(r.get("az_phi_deg")) == 0.0],
                key=lambda r: float(r.get("el_deg") or 0.0),
            )
            if sub0:
                xs0 = [round(float(r["el_deg"]), 2) for r in sub0]
                s_c: dict[str, object] = {"name": f"{blbl} (Band-Opt)", "x": xs0, "y": [_r(_sf(r.get("opt_pup_pv_pct")), 5) for r in sub0], "color": clr}
                if dash_c:
                    s_c["dash"] = dash_c
                p8_c_ser.append(s_c)

        # Panel (d): Hardware-Swap Impact on H-Band ADC Cancellation (φ=90°, Log-Y)
        hw_styles = (
            ("default_scexao", "BS_SCExAO (3 mm SiO2)", "#111827"),
            ("bs_ircs", "BS_IRCS (20.43 mm CaF2)", "#059669"),
            ("bs_ltao", "BS_LTAO (20 mm SiO2)", "#dc2626"),
            ("with_ltao_pickoff", "+ LTAO Pickoff/Comp", "#d97706"),
        )
        p8_d_ser: list[dict[str, object]] = []
        for ck, clbl, clr in hw_styles:
            sub_h = sorted(
                [r for r in sec_hw if r.get("config_key") == ck and _sf(r.get("az_phi_deg")) == 90.0],
                key=lambda r: float(r.get("el_deg") or 0.0),
            )
            if sub_h:
                xsh = [round(float(r["el_deg"]), 2) for r in sub_h]
                p8_d_ser.append({"name": f"{clbl} (Opt)", "x": xsh, "y": [_r(_sf(r.get("opt_pv_mas")), 3) for r in sub_h], "color": clr, "width": 2.3})
                p8_d_ser.append({"name": f"{clbl} (Def)", "x": xsh, "y": [_r(_sf(r.get("def_pv_mas")), 3) for r in sub_h], "color": clr, "dash": "dashed"})

        p8_list: list[dict[str, object]] = []
        if p8_a_ser:
            p8_list.append({"type": "line", "title": "(a) Default vs Band-Optimized ADC Angle ψ(el)", "x_label": "Elevation [deg]", "y_label": "ADC Differential Angle ψ [deg]", "y_unit": "deg", "reverse_x": True, "hlines": [{"y": 90.0, "label": "Saturation ψ=90°", "color": "#dc2626"}], "series": p8_a_ser})
        if p8_b_ser:
            p8_list.append({"type": "line", "title": "(b) 2D ADC Azimuth Steering Offset |ΔPA_adc| (φ=90°)", "x_label": "Elevation [deg]", "y_label": "|ΔPA_adc| [deg]", "y_unit": "deg", "reverse_x": True, "series": p8_b_ser})
        if p8_c_ser:
            p8_list.append({"type": "line", "title": "(c) Total Pupil Chromatic Shear (φ=0°, Log Scale)", "x_label": "Elevation [deg]", "y_label": "Pupil Shear P-V [% D_pup]", "y_unit": "%", "log_y": True, "reverse_x": True, "y2_scale": 79.5, "y2_label": "Shift on 7.95 m M1 [mm]", "series": p8_c_ser})
        if p8_d_ser:
            p8_list.append({"type": "line", "title": "(d) AO188 Hardware-Swap Impact on H-Band (φ=90°)", "x_label": "Elevation [deg]", "y_label": "H-Band Residual Dispersion P-V [mas]", "y_unit": "mas", "log_y": True, "reverse_x": True, "hlines": [{"y": 42.6, "label": "1 λ/D (H)", "color": "#64748b"}], "series": p8_d_ser})
        if p8_list:
            out["fig8_adc_angles_pupil_shear_and_configs.png"] = {
                "id": "chrom_fig8",
                "type": "multi",
                "cols": 2,
                "share_x": False,
                "panels": p8_list,
            }
    return out


def _build_unmod_bias_specs(out_dir: Path) -> dict[str, dict[str, object]]:
    """Keep static PNG default on fig2 (for 3x 2D PyWFS maps & 1D Hilbert cut) + faithful Panel D, E & 3D surface."""
    out: dict[str, dict[str, object]] = {}
    cols, rows = _read_csv_rows(out_dir / "fig2_modulation_scaling.csv")
    if rows and "mod_ld" in cols and "wfe_rms_nm" in cols:
        mods = sorted({float(r["mod_ld"]) for r in rows if _sf(r.get("mod_ld")) is not None})
        wfes = sorted({float(r["wfe_rms_nm"]) for r in rows if _sf(r.get("wfe_rms_nm")) is not None})
        m_colors = ("#dc2626", "#d97706", "#eab308", "#059669", "#2563eb", "#7c3aed")
        z4_s: list[dict[str, object]] = []
        for mi, m in enumerate(mods):
            sub = sorted([r for r in rows if _sf(r.get("mod_ld")) == m], key=lambda r: float(r["wfe_rms_nm"]))
            z4_s.append(
                {
                    "name": f"mod = {m:g} λ/D",
                    "x": [_r(_sf(r["wfe_rms_nm"]), 1) for r in sub],
                    "y": [_r(_sf(r.get("z4_bias_lin_nm")), 3) for r in sub],
                    "color": m_colors[mi % len(m_colors)],
                    "points": True,
                }
            )
        # Panel E: Exact Rank-1 Law at mod=0 vs 1 - S (with dual-Y Δf_pup [%])
        sub0 = sorted([r for r in rows if _sf(r.get("mod_ld")) == 0.0], key=lambda r: float(r.get("one_minus_S_marechal") or 0.0))
        panels_2d: list[dict[str, object]] = [
            {
                "type": "line",
                "title": "D. False Z4 Signal vs Residual WFE & Modulation",
                "x_label": "Zero-Mean Turbulence Residual WFE σ [nm RMS]",
                "y_label": "Linear Reconstructed Z4 Bias [nm OPD]",
                "y_unit": "nm",
                "series": z4_s,
            }
        ]
        if sub0 and "one_minus_S_marechal" in cols:
            x_1ms = [_r(_sf(r.get("one_minus_S_marechal")), 4) for r in sub0]
            e_ser: list[dict[str, object]] = [
                {"name": "Z4 bias [nm]", "y": [_r(_sf(r.get("z4_bias_lin_nm")), 3) for r in sub0], "color": "#dc2626", "points": True},
                {"name": "Z11 bias [nm]", "y": [_r(_sf(r.get("z11_bias_lin_nm")), 3) for r in sub0], "color": "#2563eb", "points": True},
            ]
            if "df_out_pct" in cols:
                e_ser.append({"name": "Pupil-Flux Gain Δf_pup [%]", "y": [_r(_sf(r.get("df_out_pct")), 3) for r in sub0], "color": "#059669", "dash": "dotted", "points": True, "y_axis": 2})
            panels_2d.append(
                {
                    "type": "line",
                    "title": "E. Exact Rank-1 Law at mod = 0 λ/D vs (1 − S)",
                    "x_label": "Incoherent Fraction 1 − S (Maréchal)",
                    "y_label": "Linear Bias Amplitude [nm OPD]",
                    "y_unit": "nm",
                    "y2_label": "Pupil-Flux Gain Δf_pup [%]",
                    "y2_unit": "%",
                    "x": x_1ms,
                    "series": e_ser,
                }
            )
        # 3D Response Surface (mod_ld, wfe_rms_nm) -> z4_bias_lin_nm
        z_grid: list[list[float | None]] = [[None] * len(wfes) for _ in range(len(mods))]
        w_map = {w: i for i, w in enumerate(wfes)}
        m_map = {m: j for j, m in enumerate(mods)}
        for r in rows:
            mv, wv = _sf(r.get("mod_ld")), _sf(r.get("wfe_rms_nm"))
            if mv in m_map and wv in w_map:
                z_grid[m_map[mv]][w_map[wv]] = _r(_sf(r.get("z4_bias_lin_nm")), 3)

        out["fig2_unmod_bias_modulation_scaling.png"] = {
            "id": "unmod_fig2",
            "default_view": "static",
            "views": [
                {"id": "curves", "label": "2D Scaling & Rank-1 Law (Panels D & E)", "type": "multi", "cols": 2, "share_x": False, "panels": panels_2d},
                {
                    "id": "surface3d",
                    "label": "3D Surface (Mod × WFE → Z4 Bias)",
                    "type": "surface3d",
                    "title": "3D Unmodulated PyWFS Z4 Bias Surface vs WFE & Modulation",
                    "x_label": "WFE RMS [nm]",
                    "y_label": "Modulation [λ/D]",
                    "z_label": "Z4 Bias [nm]",
                    "z_unit": "nm",
                    "cmap": "inferno",
                    "x_vals": wfes,
                    "y_vals": mods,
                    "z": z_grid,
                },
            ],
        }
    return out


def _build_chromaticity_specs(out_dir: Path) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    cm = load_json_safe(out_dir / "chromaticity_metrics.json")

    # fig2 — FIXED Log-Y + all curves + Split-Step MC dots + Panel (d) Site/Seeing Sensitivity!
    cols, rows = _read_csv_rows(out_dir / "chromaticity_zenith_scan.csv")
    if rows and "z_deg" in cols:
        xs = [_r(_sf(r["z_deg"]), 2) for r in rows]
        mc_list = cm.get("waveoptics_validation") if isinstance(cm, dict) and isinstance(cm.get("waveoptics_validation"), list) else []
        mc_x = [_r(_sf(m.get("z_deg")), 1) for m in mc_list if isinstance(m, dict)]

        s_full: list[dict[str, object]] = [
            {"name": "Total Coupled (unscaled DM)", "x": xs, "y": [_r(_sf(r.get("tot_unscaled_pr_nm")), 2) for r in rows], "color": "#111827", "width": 2.4},
            {"name": "Total Coupled (refractivity-scaled)", "x": xs, "y": [_r(_sf(r.get("tot_scaled_pr_nm")), 2) for r in rows], "color": "#dc2626", "width": 2.5},
            {"name": "Refractive Beam Shear (curved)", "x": xs, "y": [_r(_sf(r.get("shear_pr_nm")), 2) for r in rows], "color": "#2563eb"},
            {"name": "Beam Shear (naive straight-ray)", "x": xs, "y": [_r(_sf(r.get("shear_straight_pr_nm")), 2) for r in rows], "color": "#60a5fa", "dash": "dashed"},
            {"name": "Chromatic Fresnel Diffraction", "x": xs, "y": [_r(_sf(r.get("diff_pr_nm")), 2) for r in rows], "color": "#059669", "dash": "dashdot"},
            {"name": "Bulk Air Dispersion (unscaled)", "x": xs, "y": [_r(_sf(r.get("disp_pr_nm")), 2) for r in rows], "color": "#d97706", "dash": "dotted"},
            {"name": "H-band Scintillation (uncorrectable)", "x": xs, "y": [_r(_sf(r.get("scint_s_nm")), 2) for r in rows], "color": "#64748b", "dash": "dashed"},
        ]
        if mc_x:
            s_full.append({"name": "Split-Step Fresnel MC", "x": mc_x, "y": [_r(_sf(m.get("sim_scl_full")), 2) for m in mc_list], "color": "#dc2626", "marker_only": True, "points": True})

        s_dm: list[dict[str, object]] = [
            {"name": "Total Coupled (unscaled DM)", "x": xs, "y": [_r(_sf(r.get("dm_tot_unscaled_pr_nm")), 2) for r in rows], "color": "#111827", "width": 2.4},
            {"name": "Total Coupled (refractivity-scaled)", "x": xs, "y": [_r(_sf(r.get("dm_tot_scaled_pr_nm")), 2) for r in rows], "color": "#dc2626", "width": 2.5},
            {"name": "Refractive Beam Shear", "x": xs, "y": [_r(_sf(r.get("dm_shear_pr_nm")), 2) for r in rows], "color": "#2563eb"},
            {"name": "Chromatic Fresnel Diffraction", "x": xs, "y": [_r(_sf(r.get("dm_diff_pr_nm")), 2) for r in rows], "color": "#059669", "dash": "dashdot"},
            {"name": "Bulk Air Dispersion (unscaled)", "x": xs, "y": [_r(_sf(r.get("dm_disp_pr_nm")), 2) for r in rows], "color": "#d97706", "dash": "dotted"},
            {"name": "1λ 700 nm Optimal Wiener", "x": xs, "y": [_r(_sf(r.get("dm_wiener1_pr_nm")), 2) for r in rows], "color": "#7c3aed", "dash": "dashed"},
            {"name": "H-band Scintillation (in-band)", "x": xs, "y": [_r(_sf(r.get("dm_scint_s_nm")), 2) for r in rows], "color": "#64748b", "dash": "dashed"},
        ]
        if mc_x:
            s_dm.append({"name": "Split-Step Fresnel MC (DM25)", "x": mc_x, "y": [_r(_sf(m.get("sim_scl_dm")), 2) for m in mc_list], "color": "#dc2626", "marker_only": True, "points": True})

        views_f2: list[dict[str, object]] = [
            {
                "id": "ab",
                "label": "(a)+(b) Full Pupil & DM25 Budget (Log-Y)",
                "type": "multi",
                "cols": 2,
                "share_x": True,
                "panels": [
                    {"type": "line", "title": "(a) Full Spatial Bandwidth (700 → 1650 nm)", "x_label": "Zenith Angle z [deg]", "y_label": "WFE [nm RMS, Piston-Removed]", "y_unit": "nm", "log_y": True, "y_min": 2.0, "series": s_full},
                    {"type": "line", "title": "(b) In-Band AO Dark Hole (SCExAO DM25)", "x_label": "Zenith Angle z [deg]", "y_label": "In-Band WFE [nm RMS]", "y_unit": "nm", "log_y": True, "y_min": 2.0, "vlines": [{"x": 20.0, "label": "Shear dominates >20°", "color": "#2563eb"}], "series": s_dm},
                ],
            }
        ]
        # Add Panel (d) Site, Seeing, Profile & Aperture Sensitivity + H-band Strehl from JSON!
        sens = cm.get("sensitivity") if isinstance(cm, dict) and isinstance(cm.get("sensitivity"), list) else []
        if sens:
            s_colors = ("#dc2626", "#d97706", "#059669", "#64748b", "#7c3aed", "#0284c7")
            sens_ser: list[dict[str, object]] = []
            for si, sc in enumerate(sens):
                if not isinstance(sc, dict) or not isinstance(sc.get("by_z"), dict):
                    continue
                by_z = sc["by_z"]
                z_keys = sorted(by_z.keys(), key=lambda k: float(k))
                sens_ser.append(
                    {
                        "name": str(sc.get("label") or f"Case {si+1}"),
                        "x": [float(k) for k in z_keys],
                        "y": [_r(_sf(by_z[k].get("tot_scaled_pr_nm")), 2) for k in z_keys],
                        "color": s_colors[si % len(s_colors)],
                        "points": True,
                    }
                )
            if "strehl_chrom_scaled" in cols:
                sens_ser.append(
                    {
                        "name": "Chromatic Strehl @ 1650 nm [%]",
                        "x": xs,
                        "y": [_r((_sf(r.get("strehl_chrom_scaled")) or 0.0) * 100.0, 2) for r in rows],
                        "color": "#475569",
                        "dash": "dashed",
                        "y_axis": 2,
                    }
                )
            views_f2.append(
                {
                    "id": "sensitivity",
                    "label": "(d) Site, Seeing & Aperture Sensitivity + Strehl",
                    "type": "line",
                    "title": "(d) Site, Seeing, Profile & Aperture Sensitivity + H-Band Chromatic Strehl",
                    "x_label": "Zenith Angle z [deg]",
                    "y_label": "Total Scaled Chromatic WFE [nm RMS]",
                    "y_unit": "nm",
                    "y2_label": "Chromatic Strehl @ 1650 nm [%]",
                    "y2_unit": "%",
                    "series": sens_ser,
                }
            )
        out["fig2_chromatic_wfe_vs_zenith.png"] = {"id": "chromaticity_fig2", "views": views_f2}

    # fig4 — FIXED Log-Log + Panel (a) Noiseless + Panel (c) Heatmap + 3D Trade-Off Surface!
    cols, rows = _read_csv_rows(out_dir / "chromaticity_extrap_noise.csv")
    if rows and "z_deg" in cols and "sigma_n0_nm" in cols:
        zs = sorted({float(r["z_deg"]) for r in rows if _sf(r.get("z_deg")) is not None})
        sigs = sorted({float(r["sigma_n0_nm"]) for r in rows if _sf(r.get("sigma_n0_nm")) is not None})
        panels_f4: list[dict[str, object]] = []

        # Panel (a) Bright-Star Noiseless Limit from chromaticity_metrics.json
        nl = cm.get("extrap_noiseless") if isinstance(cm, dict) and isinstance(cm.get("extrap_noiseless"), list) else []
        if nl:
            x_nl = [_r(_sf(r.get("z_deg")), 1) for r in nl]
            panels_f4.append(
                {
                    "type": "line",
                    "title": "(a) Bright-Star (Noiseless) Limit Across Zenith Angles",
                    "x_label": "Zenith Angle z [deg]",
                    "y_label": "In-Band Residual WFE [nm RMS, DM25]",
                    "y_unit": "nm",
                    "log_y": True,
                    "y_min": 0.05,
                    "x": x_nl,
                    "series": [
                        {"name": "1λ Unscaled", "y": [_r(_sf(r.get("dm_1u")), 2) for r in nl], "color": "#64748b", "dash": "dotted"},
                        {"name": "1λ Refractivity-Scaled", "y": [_r(_sf(r.get("dm_1s")), 2) for r in nl], "color": "#dc2626", "width": 2.3},
                        {"name": "1λ Optimal Wiener", "y": [_r(_sf(r.get("dm_1w")), 2) for r in nl], "color": "#d97706", "dash": "dashed"},
                        {"name": "1λ Phase+Amp Wiener", "y": [_r(_sf(r.get("dm_1c")), 2) for r in nl], "color": "#0284c7", "dash": "dashdot"},
                        {"name": "2λ Model-Free Linear", "y": [_r(_sf(r.get("dm_2l")), 2) for r in nl], "color": "#7c3aed", "dash": "dashed"},
                        {"name": "2λ Optimal Wiener", "y": [_r(_sf(r.get("dm_2w")), 2) for r in nl], "color": "#059669", "width": 2.5},
                        {"name": "2λ Phase+Amp Wiener", "y": [_r(_sf(r.get("dm_2c")), 2) for r in nl], "color": "#111827", "dash": "dotted"},
                    ],
                }
            )

        # Panel (b) Equal-Flux Noise Trade-Off at z=60° (solid) & z=45° (dashed) — LOG-LOG!
        s_noise: list[dict[str, object]] = []
        for zv, z_dash in ((60.0, ""), (45.0, "dashed")):
            sub = sorted([r for r in rows if _sf(r.get("z_deg")) == zv], key=lambda r: float(r["sigma_n0_nm"]))
            if not sub:
                continue
            xs_n = [_r(_sf(r["sigma_n0_nm"]), 3) for r in sub]
            for ck, clbl, clr, w in (
                ("wfe_1s", "1λ Scaled", "#dc2626", 2.1),
                ("wfe_1w", "1λ Wiener", "#d97706", 2.1),
                ("wfe_2l", "2λ Linear", "#7c3aed", 2.0),
                ("wfe_2w", "2λ Wiener", "#059669", 2.5),
            ):
                if ck in cols:
                    s_noise.append(
                        {
                            "name": f"{clbl} (z={int(zv)}°)",
                            "x": xs_n,
                            "y": [_r(_sf(r.get(ck)), 2) for r in sub],
                            "color": clr,
                            "dash": z_dash,
                            "width": w if not z_dash else 1.7,
                            "points": True,
                        }
                    )
        if s_noise:
            panels_f4.append(
                {
                    "type": "line",
                    "title": "(b) Equal-Flux Noise Trade-Off (Log-Log, z=60° solid & z=45° dashed)",
                    "x_label": "Single-WFS In-Band Noise σ_n0 [nm RMS]",
                    "y_label": "Total In-Band WFE [nm RMS]",
                    "y_unit": "nm",
                    "log_x": True,
                    "log_y": True,
                    "series": s_noise,
                }
            )

        # Build 2D grid (z_deg × sigma_n0) for Panel (c) Heatmap & 3D Surface!
        z_map = {v: i for i, v in enumerate(zs)}
        s_map = {v: j for j, v in enumerate(sigs)}
        g_red: list[list[float | None]] = [[None] * len(zs) for _ in range(len(sigs))]
        g_1w: list[list[float | None]] = [[None] * len(zs) for _ in range(len(sigs))]
        g_2w: list[list[float | None]] = [[None] * len(zs) for _ in range(len(sigs))]
        g_2l: list[list[float | None]] = [[None] * len(zs) for _ in range(len(sigs))]
        for r in rows:
            zv, sv = _sf(r.get("z_deg")), _sf(r.get("sigma_n0_nm"))
            if zv in z_map and sv in s_map:
                w1w, w2w, w2l = _sf(r.get("wfe_1w")), _sf(r.get("wfe_2w")), _sf(r.get("wfe_2l"))
                g_1w[s_map[sv]][z_map[zv]] = _r(w1w, 2)
                g_2w[s_map[sv]][z_map[zv]] = _r(w2w, 2)
                g_2l[s_map[sv]][z_map[zv]] = _r(w2l, 2)
                if w1w and w2w is not None and w1w > 0:
                    g_red[s_map[sv]][z_map[zv]] = _r(max(0.0, (1.0 - w2w / w1w) * 100.0), 1)

        views_f4: list[dict[str, object]] = [
            {
                "id": "panels",
                "label": "(a)+(b) Noiseless & Log-Log Noise Trade-Off",
                "type": "multi",
                "cols": 2,
                "share_x": False,
                "panels": panels_f4,
            },
            {
                "id": "surf3d_gain",
                "label": "3D Surface: 2λ Wiener WFE Reduction [%]",
                "type": "surface3d",
                "title": "(c) 3D Surface: 2λ Wiener WFE Reduction vs 1λ Wiener [%]",
                "x_label": "Zenith z [deg]",
                "y_label": "Noise σ_n0 [nm]",
                "z_label": "WFE Reduction [%]",
                "z_unit": "%",
                "log_y": True,
                "cmap": "viridis",
                "x_vals": zs,
                "y_vals": sigs,
                "z": g_red,
            },
            {
                "id": "surf3d_wfe",
                "label": "3D Comparison: 1λ vs 2λ Wiener vs 2λ Linear",
                "type": "surface3d",
                "title": "3D Estimator Comparison Over (Zenith, Noise) — Log WFE [nm]",
                "x_label": "Zenith z [deg]",
                "y_label": "Noise σ_n0 [nm]",
                "z_label": "In-Band WFE [nm]",
                "z_unit": "nm",
                "log_y": True,
                "log_z": True,
                "x_vals": zs,
                "y_vals": sigs,
                "surfaces": [
                    {"name": "2λ Linear (noise ramp)", "z": g_2l, "color": "#7c3aed", "opacity": 0.55},
                    {"name": "1λ Wiener", "z": g_1w, "color": "#d97706", "opacity": 0.72},
                    {"name": "2λ Wiener (Optimal)", "z": g_2w, "color": "#059669", "opacity": 0.90},
                ],
            },
        ]
        out["fig4_dual_wavelength_extrapolation_performance.png"] = {"id": "chromaticity_fig4", "views": views_f4}

    # fig5 — Keep static default (since Panel d isn't in JSON), with faithful 3-panel interactive (a)+(b)+(c)!
    if isinstance(cm, dict):
        p5: list[dict[str, object]] = []
        wp = cm.get("wavelength_pairs")
        if isinstance(wp, list) and wp:
            p5.append(
                {
                    "type": "bar",
                    "title": "(a) Wavelength-Pair Comparison at z = 60° (DM25)",
                    "y_label": "Total In-Band WFE [nm RMS]",
                    "y_unit": "nm",
                    "categories": [f"{r.get('w1_nm')}+{r.get('w2_nm')} (E={float(r.get('E_lev') or 0):.2f})" for r in wp],
                    "series": [
                        {"name": "2λ Wiener (σ=0)", "values": [_r(_sf(((r.get("by_sig") or {}).get("0") or {}).get("wnr")), 2) for r in wp], "color": "#059669"},
                        {"name": "2λ Wiener (σ=2 nm)", "values": [_r(_sf(((r.get("by_sig") or {}).get("2") or {}).get("wnr")), 2) for r in wp], "color": "#2563eb"},
                        {"name": "2λ Linear (σ=2 nm)", "values": [_r(_sf(((r.get("by_sig") or {}).get("2") or {}).get("lin")), 2) for r in wp], "color": "#7c3aed"},
                        {"name": "2λ Wiener (σ=10 nm)", "values": [_r(_sf(((r.get("by_sig") or {}).get("10") or {}).get("wnr")), 2) for r in wp], "color": "#ea580c"},
                    ],
                }
            )
        reg = cm.get("registration")
        if isinstance(reg, list) and reg:
            p5.append(
                {
                    "type": "line",
                    "title": "(b) Inter-Channel Pupil Registration Tolerance (E = 1.38)",
                    "x_label": "Differential 600–750 nm Pupil Shift δx_reg [mm on 7.95 m M1]",
                    "y_label": "Injected Extrapolation Error [nm RMS]",
                    "y_unit": "nm",
                    "x": [_r(_sf(r.get("dx_mm")), 2) for r in reg],
                    "x_bands": [{"x0": 0.0, "x1": 2.0, "color": "rgba(16,185,129,0.13)", "label": "≤2 mm tol."}],
                    "hlines": [
                        {"y": 5.3, "label": "2λ Wiener floor (5.3 nm)", "color": "#059669"},
                        {"y": 13.1, "label": "1λ Scaled z=45° (13.1 nm)", "color": "#2563eb"},
                    ],
                    "series": [
                        {"name": "Injected WFE (DM25 in-band, z=60°)", "y": [_r(_sf(r.get("wfe_dm25_nm")), 2) for r in reg], "color": "#dc2626", "width": 2.3, "points": True},
                        {"name": "Injected WFE (Full bandwidth)", "y": [_r(_sf(r.get("wfe_full_nm")), 2) for r in reg], "color": "#111827", "dash": "dashed", "points": True},
                    ],
                }
            )
        mm = cm.get("mismatch")
        if isinstance(mm, list) and len(mm) >= 2:
            m_keys = (
                ("wfe_1s", "1λ Scaled"),
                ("wfe_1w_oracle", "1λ Wiener (Oracle)"),
                ("wfe_1w_mism", "1λ Wiener (Mism.)"),
                ("wfe_2l", "2λ Linear"),
                ("wfe_2w_oracle", "2λ Wiener (Oracle)"),
                ("wfe_2w_mism", "2λ Wiener (Mism.)"),
            )
            p5.append(
                {
                    "type": "bar",
                    "title": "(c) Robustness to Severe Cn²(h) Prior Mismatch (29% → 50% FA)",
                    "y_label": "Total In-Band WFE [nm RMS, σ=2 nm]",
                    "y_unit": "nm",
                    "categories": [lbl for _, lbl in m_keys],
                    "series": [
                        {"name": f"z = {int(float(row.get('z_deg') or 0))}°", "values": [_r(_sf(row.get(k)), 1) for k, _ in m_keys], "color": "#2563eb" if i == 0 else "#dc2626"}
                        for i, row in enumerate(mm[:2])
                    ],
                }
            )
        if p5:
            out["fig5_engineering_trades_and_baselines.png"] = {
                "id": "chromaticity_fig5",
                "default_view": "static",
                "type": "multi",
                "cols": 2,
                "share_x": False,
                "panels": p5,
            }
    return out


def _build_framerate_specs(out_dir: Path) -> dict[str, dict[str, object]]:
    """Exact 2x2 rebuilds of fig2 and fig3 directly from framerate_metrics.json!"""
    out: dict[str, dict[str, object]] = {}
    fm = load_json_safe(out_dir / "framerate_metrics.json")
    if not isinstance(fm, dict):
        return out

    th = fm.get("theory") if isinstance(fm.get("theory"), dict) else {}
    sa = fm.get("suite_a_baseline_512") if isinstance(fm.get("suite_a_baseline_512"), dict) else {}
    sb = fm.get("suite_b_convergence") if isinstance(fm.get("suite_b_convergence"), dict) else {}
    sc = fm.get("suite_c_modal_dm_cutoff") if isinstance(fm.get("suite_c_modal_dm_cutoff"), dict) else {}

    t0 = th.get("cont_l0_0") if isinstance(th.get("cont_l0_0"), dict) else {}
    t5 = th.get("cont_l0_5mm") if isinstance(th.get("cont_l0_5mm"), dict) else {}
    sa_rows = sorted(
        [r for r in (sa.get("stitched_rows") or []) if isinstance(r, dict)],
        key=lambda r: float(r.get("freq_hz") or 0.0),
    )

    # fig2 — Exact 2x2: (a) Master WFE, (b) WFS/DM Ratio, (c) Effect 1 WFS Interp, (d) Effect 2 DM Lag & RC
    if sa_rows and isinstance(t0.get("freqs_hz"), list):
        xf_th = [_r(_sf(f), 1) for f in t0["freqs_hz"]]
        xf_sim = [_r(_sf(r.get("freq_hz")), 1) for r in sa_rows]
        w0 = t0.get("wfe_nm") if isinstance(t0.get("wfe_nm"), dict) else {}
        w5 = t5.get("wfe_nm") if isinstance(t5.get("wfe_nm"), dict) else {}

        p2a_s: list[dict[str, object]] = [
            {"name": "Ref: 1-Frame-Lag Causal DM (l0=0)", "x": xf_th, "y": [_r(_sf(v), 2) for v in (w0.get("dm_lag1") or [])], "color": "#7c3aed", "dash": "dotted"},
            {"name": "Effect 2 Theory: Optimal Step DM (l0=0)", "x": xf_th, "y": [_r(_sf(v), 2) for v in (w0.get("dm_opt") or [])], "color": "#dc2626", "dash": "dashed"},
            {"name": "Effect 2 Theory: Optimal Step DM (l0=5 mm)", "x": xf_th, "y": [_r(_sf(v), 2) for v in (w5.get("dm_opt") or [])], "color": "#dc2626", "width": 2.4},
            {"name": "Effect 1 Theory: Boxcar WFS Lin (l0=0)", "x": xf_th, "y": [_r(_sf(v), 2) for v in (w0.get("wfs_lin") or [])], "color": "#2563eb", "dash": "dashed"},
            {"name": "Effect 1 Theory: Boxcar WFS Lin (l0=5 mm)", "x": xf_th, "y": [_r(_sf(v), 2) for v in (w5.get("wfs_lin") or [])], "color": "#2563eb", "width": 2.4},
            {"name": "Sim 512² Step DM", "x": xf_sim, "y": [_r(_sf(r.get("dm_opt_nm")), 2) for r in sa_rows], "color": "#dc2626", "marker_only": True, "points": True},
            {"name": "Sim 512² WFS Lin", "x": xf_sim, "y": [_r(_sf(r.get("wfs_lin_nm")), 2) for r in sa_rows], "color": "#2563eb", "marker_only": True, "points": True},
        ]
        # Panel (b) Ratio σ_WFS,lin / σ_DM,opt
        p2b_s: list[dict[str, object]] = []
        if w0.get("wfs_lin") and w0.get("dm_opt"):
            p2b_s.append({"name": "Full Atmosphere (l0=0 → 0.585 limit)", "x": xf_th, "y": [_r(a / b, 4) if (a and b) else None for a, b in zip(w0["wfs_lin"], w0["dm_opt"])], "color": "#111827", "dash": "dashed", "width": 2.2})
        if w5.get("wfs_lin") and w5.get("dm_opt"):
            p2b_s.append({"name": "Full Atmosphere (l0=5 mm)", "x": xf_th, "y": [_r(a / b, 4) if (a and b) else None for a, b in zip(w5["wfs_lin"], w5["dm_opt"])], "color": "#111827", "width": 2.2})
        dm_cut = sc.get("dm_cutoffs") if isinstance(sc.get("dm_cutoffs"), dict) else {}
        for dk, dclr, ddash in (("dm64", "#2563eb", ""), ("dm50", "#0891b2", ""), ("dm32", "#059669", "dashdot"), ("dm16", "#ea580c", "dotted")):
            dd = dm_cut.get(dk)
            if isinstance(dd, dict) and isinstance(dd.get("theory"), dict):
                dth = dd["theory"]
                dw = dth.get("wfe_nm") or {}
                if dw.get("wfs_lin") and dw.get("dm_opt"):
                    p2b_s.append({"name": str(dd.get("label") or dk), "x": dth.get("freqs_hz"), "y": [_r(a / b, 4) if (a and b) else None for a, b in zip(dw["wfs_lin"], dw["dm_opt"])], "color": dclr, "dash": ddash})

        # Panel (c) Effect 1: WFS Boxcar Sampling & Interpolation Schemes
        p2c_s = [
            {"name": "Inst-Sample Linear (aliases)", "x": xf_sim, "y": [_r(_sf(r.get("wfs_inst_lin_nm")), 2) for r in sa_rows], "color": "#059669", "dash": "dashed", "points": True},
            {"name": "Boxcar + Linear Interp (Effect 1)", "x": xf_sim, "y": [_r(_sf(r.get("wfs_lin_nm")), 2) for r in sa_rows], "color": "#2563eb", "width": 2.3, "points": True},
            {"name": "Boxcar + Catmull-Rom Cubic", "x": xf_sim, "y": [_r(_sf(r.get("wfs_cubic_nm")), 2) for r in sa_rows], "color": "#0284c7", "dash": "dashdot", "points": True},
            {"name": "Boxcar + Area-Preserving Histospline", "x": xf_sim, "y": [_r(_sf(r.get("wfs_histospline_nm")), 2) for r in sa_rows], "color": "#0891b2", "points": True},
            {"name": "Boxcar Midpoint Bias Only", "x": xf_sim, "y": [_r(_sf(r.get("wfs_boxmid_nm")), 2) for r in sa_rows], "color": "#64748b", "dash": "dotted", "points": True},
        ]
        # Panel (d) Effect 2: DM Discretization vs Lag, Ramp & RC Dynamics
        p2d_s = [
            {"name": "2-Frame-Lag Causal DM", "x": xf_sim, "y": [_r(_sf(r.get("dm_lag2_nm")), 2) for r in sa_rows], "color": "#9333ea", "dash": "dotted", "points": True},
            {"name": "1-Frame-Lag Causal DM", "x": xf_sim, "y": [_r(_sf(r.get("dm_lag1_nm")), 2) for r in sa_rows], "color": "#7c3aed", "dash": "dashed", "points": True},
            {"name": "Causal Start-of-Frame ZOH0", "x": xf_sim, "y": [_r(_sf(r.get("dm_zoh0_nm")), 2) for r in sa_rows], "color": "#ea580c", "dash": "dashdot", "points": True},
            {"name": "Optimal Zero-Lag Step DM (Effect 2)", "x": xf_sim, "y": [_r(_sf(r.get("dm_opt_nm")), 2) for r in sa_rows], "color": "#dc2626", "width": 2.4, "points": True},
            {"name": "Step DM + 250 μs RC (uncomp.)", "x": xf_sim, "y": [_r(_sf(r.get("dm_rc250_nm")), 2) for r in sa_rows], "color": "#991b1b", "dash": "dashdot", "points": True},
            {"name": "Step DM + 250 μs RC (lead-comp.)", "x": xf_sim, "y": [_r(_sf(r.get("dm_rc250_lead_nm")), 2) for r in sa_rows], "color": "#059669", "dash": "dotted", "points": True},
            {"name": "Linear-Ramp FOH DM (= WFS Lin)", "x": xf_sim, "y": [_r(_sf(r.get("wfs_lin_nm")), 2) for r in sa_rows], "color": "#2563eb", "dash": "dashed", "points": True},
        ]

        out["fig2_master_wfe_vs_framerate_2x2.png"] = {
            "id": "framerate_fig2",
            "type": "multi",
            "cols": 2,
            "share_x": True,
            "panels": [
                {"type": "line", "title": "(a) Master WFE vs. Framerate (Log-Log)", "x_label": "Framerate f [Hz]", "y_label": "Residual WFE [nm RMS]", "y_unit": "nm", "log_x": True, "log_y": True, "vlines": [{"x": 1000, "label": "AO3k 1 kHz", "color": "#64748b"}, {"x": 2000, "label": "SCExAO 2 kHz", "color": "#64748b"}], "series": p2a_s},
                {"type": "line", "title": "(b) Ratio σ_WFS,lin / σ_DM,step: Full WF vs DM-Limited", "x_label": "Framerate f [Hz]", "y_label": "RMS Ratio σ_WFS / σ_DM", "log_x": True, "y_min": 0.0, "y_max": 0.76, "hlines": [{"y": 0.585, "label": "Kolmogorov limit 0.585", "color": "#64748b"}], "series": p2b_s},
                {"type": "line", "title": "(c) Effect 1: WFS Boxcar Sampling & Interpolation Schemes", "x_label": "WFS Framerate f_WFS [Hz]", "y_label": "Reconstruction WFE [nm RMS]", "y_unit": "nm", "log_x": True, "log_y": True, "series": p2c_s},
                {"type": "line", "title": "(d) Effect 2: DM Discretization vs. Lag, Ramp & RC Dynamics", "x_label": "DM Update Framerate f_DM [Hz]", "y_label": "Residual WFE [nm RMS]", "y_unit": "nm", "log_x": True, "log_y": True, "series": p2d_s},
            ],
        }

    # fig3 — Exact 2x2: (a) Grid Convergence, (b) DM Cutoffs (DM solid + WFS dash TOGETHER), (c) Spatial Density, (d) Zernike Orders!
    p3_panels: list[dict[str, object]] = []
    # (a) Grid convergence
    p3a_s: list[dict[str, object]] = []
    for gkey, lbl, clr, dash in (
        ("cont_l0_0", "2D Theory l0=0", "#111827", "dashed"),
        ("cont_l0_5mm", "2D Theory l0=5 mm", "#059669", ""),
        ("grid_1024", "Theory 1024² (dx=4.1 mm)", "#2563eb", "dashdot"),
        ("grid_512", "Theory 512² (dx=8.3 mm)", "#ea580c", "dashdot"),
        ("grid_256", "Theory 256² (dx=16.6 mm)", "#dc2626", "dotted"),
    ):
        gd = th.get(gkey)
        if isinstance(gd, dict) and isinstance(gd.get("wfe_nm"), dict):
            p3a_s.append({"name": f"{lbl} (WFS Lin)", "x": gd.get("freqs_hz"), "y": [_r(_sf(v), 2) for v in (gd["wfe_nm"].get("wfs_lin") or [])], "color": clr, "dash": dash})
    for skey, lbl, clr in (("subaru_1024", "Sim 1024² WFS", "#2563eb"), ("subaru_512", "Sim 512² WFS", "#ea580c"), ("subaru_256", "Sim 256² WFS", "#dc2626")):
        sd = sb.get(skey)
        if isinstance(sd, dict) and isinstance(sd.get("rows"), list):
            srows = sorted(sd["rows"], key=lambda r: float(r.get("freq_hz") or 0.0))
            p3a_s.append({"name": lbl, "x": [_r(_sf(r.get("freq_hz")), 1) for r in srows], "y": [_r(_sf(r.get("wfs_lin_nm")), 2) for r in srows], "color": clr, "marker_only": True, "points": True})
    if p3a_s:
        p3_panels.append({"type": "line", "title": "(a) Spatial Grid & Inner-Scale Convergence (WFS Lin)", "x_label": "Framerate f [Hz]", "y_label": "Residual WFE [nm RMS]", "y_unit": "nm", "log_x": True, "log_y": True, "series": p3a_s})

    # (b) DM Spatial Cutoffs: Step DM (solid f^-1) AND WFS Lin (dashed f^-2) TOGETHER!
    dm_cut = sc.get("dm_cutoffs") if isinstance(sc.get("dm_cutoffs"), dict) else {}
    p3b_s: list[dict[str, object]] = []
    if isinstance(t0.get("wfe_nm"), dict):
        p3b_s.append({"name": "Full Atmos Step DM [f^-5/6]", "x": t0.get("freqs_hz"), "y": [_r(_sf(v), 2) for v in (t0["wfe_nm"].get("dm_opt") or [])], "color": "#111827", "width": 2.2})
        p3b_s.append({"name": "Full Atmos WFS Lin [f^-5/6]", "x": t0.get("freqs_hz"), "y": [_r(_sf(v), 2) for v in (t0["wfe_nm"].get("wfs_lin") or [])], "color": "#111827", "dash": "dashed"})
    for dk, clr in (("dm64", "#2563eb"), ("dm50", "#0891b2"), ("dm32", "#059669"), ("dm16", "#ea580c")):
        dd = dm_cut.get(dk)
        if isinstance(dd, dict) and isinstance(dd.get("theory"), dict):
            dth = dd["theory"]
            dw = dth.get("wfe_nm") or {}
            dlbl = str(dd.get("label") or dk)
            p3b_s.append({"name": f"{dlbl}: Step DM [→f⁻¹]", "x": dth.get("freqs_hz"), "y": [_r(_sf(v), 3) for v in (dw.get("dm_opt") or [])], "color": clr, "width": 2.1})
            p3b_s.append({"name": f"{dlbl}: WFS Lin [→f⁻²]", "x": dth.get("freqs_hz"), "y": [_r(_sf(v), 3) for v in (dw.get("wfs_lin") or [])], "color": clr, "dash": "dashed"})
    if p3b_s:
        p3_panels.append({"type": "line", "title": "(b) DM Spatial Cutoffs: Step DM (solid f⁻¹) vs WFS Lin (dashed f⁻²)", "x_label": "Framerate f [Hz]", "y_label": "Band-Limited WFE [nm RMS]", "y_unit": "nm", "log_x": True, "log_y": True, "y_min": 0.02, "series": p3b_s})

    # (c) Error Spatial Density d(σ²)/d(ln k) — High-Pass Broom
    rpsd = th.get("radial_psd") if isinstance(th.get("radial_psd"), dict) else {}
    if isinstance(rpsd.get("k_cpm"), list) and rpsd["k_cpm"]:
        idxs_k = _downsample_indices(len(rpsd["k_cpm"]), 150)
        xk = [_r(_sf(rpsd["k_cpm"][i]), 4) for i in idxs_k]
        p3c_s: list[dict[str, object]] = [
            {"name": "Raw Atmospheric OPD", "x": xk, "y": [_r(_sf(rpsd["raw_nm2_per_dlnk"][i]), 3) for i in idxs_k], "color": "#111827", "width": 2.3}
        ]
        dm_r = rpsd.get("dm_opt_nm2_per_dlnk") or {}
        wf_r = rpsd.get("wfs_lin_nm2_per_dlnk") or {}
        for fk, clr in (("100", "#dc2626"), ("500", "#ea580c"), ("1000", "#2563eb"), ("2000", "#0891b2")):
            if isinstance(dm_r.get(fk), list):
                p3c_s.append({"name": f"{fk} Hz Step DM", "x": xk, "y": [_r(_sf(dm_r[fk][i]), 4) for i in idxs_k], "color": clr})
            if isinstance(wf_r.get(fk), list):
                p3c_s.append({"name": f"{fk} Hz WFS Lin", "x": xk, "y": [_r(_sf(wf_r[fk][i]), 4) for i in idxs_k], "color": clr, "dash": "dashed"})
        p3_panels.append(
            {
                "type": "line",
                "title": "(c) Error Spatial Density d(σ²)/d(ln k) — High-Pass Broom",
                "x_label": "Spatial Frequency k [cycles/m]",
                "y_label": "Variance Density d(σ²)/d(ln k) [nm²]",
                "y_unit": "nm²",
                "log_x": True,
                "log_y": True,
                "y_min": 0.01,
                "y_max": 5e5,
                "vlines": [
                    {"x": round(8.0 / 7.95, 2), "label": "16²", "color": "#94a3b8"},
                    {"x": round(16.0 / 7.95, 2), "label": "32²", "color": "#94a3b8"},
                    {"x": round(23.0 / 7.95, 2), "label": "50²", "color": "#94a3b8"},
                    {"x": round(30.0 / 7.95, 2), "label": "64²", "color": "#94a3b8"},
                ],
                "series": p3c_s,
            }
        )

    # (d) Zernike Radial-Order Breakdown (n=1..10)
    zbf = sc.get("zernike_by_freq") if isinstance(sc.get("zernike_by_freq"), dict) else {}
    if zbf:
        p3d_s: list[dict[str, object]] = []
        orders_n = list(range(1, 11))
        for fk, clr in (("100", "#dc2626"), ("500", "#ea580c"), ("1000", "#2563eb"), ("2000", "#0891b2")):
            zd = zbf.get(fk)
            if not isinstance(zd, dict) or not isinstance(zd.get("by_radial_order"), dict):
                continue
            bro = zd["by_radial_order"]
            p3d_s.append({"name": f"{fk} Hz Step DM", "x": orders_n, "y": [_r(_sf((bro.get(str(n)) or {}).get("dm_opt_nm")), 4) for n in orders_n], "color": clr, "points": True})
            p3d_s.append({"name": f"{fk} Hz WFS Lin", "x": orders_n, "y": [_r(_sf((bro.get(str(n)) or {}).get("wfs_lin_nm")), 4) for n in orders_n], "color": clr, "dash": "dashed", "points": True})
        if p3d_s:
            p3_panels.append(
                {
                    "type": "line",
                    "title": "(d) Zernike Radial-Order Breakdown (Z2–Z66, Subaru 7.95 m)",
                    "x_label": "Zernike Radial Order n (n=1: TT, n=2: Focus/Astig)",
                    "y_label": "Per-Order Residual WFE [nm RMS]",
                    "y_unit": "nm",
                    "log_y": True,
                    "series": p3d_s,
                }
            )

    if p3_panels:
        out["fig3_spatial_resolution_and_dm_cutoff_2x2.png"] = {
            "id": "framerate_fig3",
            "type": "multi",
            "cols": 2,
            "share_x": False,
            "panels": p3_panels,
        }
    return out


def _build_predictive_report_specs(out_dir: Path) -> dict[str, dict[str, object]]:
    """Exact 6-panel AR-order sweep (filtered strictly to the 8 AR-order runs in pc['runs']!)."""
    out: dict[str, dict[str, object]] = {}
    pc = load_json_safe(out_dir / "predictive_control_comparison.json")
    runs: list[dict[str, object]] = []
    if isinstance(pc, dict) and isinstance(pc.get("runs"), list):
        runs = [r for r in pc["runs"] if isinstance(r, dict)]
    if not runs:
        return out

    cats = [str(r.get("short") or r.get("label") or r.get("key") or "") for r in runs]
    ar_only = [r for r in runs if str(r.get("key") or "") != "integrator"]
    ar_cats = [str(r.get("short") or r.get("label") or r.get("key") or "") for r in ar_only]

    # Coronagraph contrast sampled at 3, 5, 10, 15, 20 λ/D
    sep_x = [3.0, 5.0, 10.0, 15.0, 20.0]
    sep_colors = ("#64748b", "#d97706", "#2563eb", "#059669", "#dc2626", "#7c3aed", "#be185d", "#0891b2")
    coro_curve_s = [
        {
            "name": cats[i],
            "x": sep_x,
            "y": [_r(_sf(r.get(k)), 6) for k in ("coro_c3", "coro_c5", "coro_c10", "coro_c15", "coro_c20")],
            "color": sep_colors[i % len(sep_colors)],
            "dash": "dashed" if i == 0 else "",
            "points": True,
        }
        for i, r in enumerate(runs)
    ]

    def _pf_vr(r: dict[str, object], stg: str) -> float | None:
        pfs = r.get("pf_stats")
        if isinstance(pfs, dict) and isinstance(pfs.get(stg), dict):
            return _r(_sf(pfs[stg].get("var_red_pct")), 1)
        return None

    out["ar_order_optical_coro_summary_2x3.png"] = {
        "id": "pred_optical_coro",
        "type": "multi",
        "cols": 3,
        "share_x": False,
        "panels": [
            {
                "type": "bar",
                "title": "Post-SCExAO Residual WFE (Total vs Dynamic)",
                "y_label": "Residual WFE [nm RMS]",
                "y_unit": "nm",
                "categories": cats,
                "series": [
                    {"name": "Final Total WFE", "values": [_r(_sf(r.get("final_wfe_nm")), 1) for r in runs], "color": "#1d4ed8"},
                    {"name": "Final Dynamic Std (Excl. Static)", "values": [_r(_sf(r.get("final_std_nm")), 1) for r in runs], "color": "#93c5fd"},
                ],
            },
            {
                "type": "bar",
                "title": "Long-Exposure Optical Strehl (H, Final Vis & Stg-1 Vis)",
                "y_label": "Strehl Ratio [%]",
                "y_unit": "%",
                "categories": cats,
                "series": [
                    {"name": "Final H-Band (1.65 μm)", "values": [_r(_sf(r.get("nir_final_sr_pct")), 1) for r in runs], "color": "#059669"},
                    {"name": "Final Vis (0.75 μm)", "values": [_r(_sf(r.get("vis_final_sr_pct")), 1) for r in runs], "color": "#2563eb"},
                    {"name": "Stage-1 Only Vis (AO3k)", "values": [_r(_sf(r.get("vis_stg1_sr_pct")), 1) for r in runs], "color": "#d97706"},
                ],
            },
            {
                "type": "line",
                "title": "H-Band Lyot Coronagraph Contrast vs Separation",
                "x_label": "Angular Separation [λ/D at 1.65 μm]",
                "y_label": "Planet Contrast",
                "log_y": True,
                "series": coro_curve_s,
            },
            {
                "type": "bar",
                "title": "Coronagraph Dark-Hole Contrast [×10⁻⁴] (Lower Is Better)",
                "y_label": "Mean Planet Contrast [×10⁻⁴]",
                "y_unit": "×10⁻⁴",
                "categories": cats,
                "series": [
                    {"name": "Mean 3–10 λ/D [×10⁻⁴]", "values": [_r((_sf(r.get("coro_c3_10")) or 0.0) * 1e4, 2) for r in runs], "color": "#7c3aed"},
                    {"name": "Mean 5–20 λ/D [×10⁻⁴]", "values": [_r((_sf(r.get("coro_c5_20")) or 0.0) * 1e4, 2) for r in runs], "color": "#0891b2"},
                ],
            },
            {
                "type": "bar",
                "title": "Online PSOL Predictor Variance Reduction [%]",
                "y_label": "Lag Variance Reduction vs ZOH [%]",
                "y_unit": "%",
                "categories": ar_cats,
                "series": [
                    {"name": "Stage 1 (AO3k, 1 kHz)", "values": [_pf_vr(r, "stage1") for r in ar_only], "color": "#2563eb"},
                    {"name": "Stage 2 (SCExAO, 2 kHz)", "values": [_pf_vr(r, "stage2") for r in ar_only], "color": "#059669"},
                ],
            },
            {
                "type": "bar",
                "title": "Quiescent [1.5–4.5 s] vs Peak-Gust [4.5–5.0 s] WFE",
                "y_label": "Mean Final WFE [nm RMS]",
                "y_unit": "nm",
                "categories": cats,
                "series": [
                    {"name": "Steady-State [1.5–4.5 s]", "values": [_r(_sf(r.get("ss_final_nm")), 1) for r in runs], "color": "#059669"},
                    {"name": "Peak 1.85 μm Gust [4.5–5.0 s]", "values": [_r(_sf(r.get("gust_final_nm")), 1) for r in runs], "color": "#dc2626"},
                ],
            },
        ],
    }
    return out


def _build_dm64_3drm_specs(out_dir: Path, src_dir: Path | None) -> dict[str, dict[str, object]]:
    """Interactive 3D Volumetric 28x28 Modal Response Matrix Tensor M[i, j, tau] + Step/Coupling curves."""
    out: dict[str, dict[str, object]] = {}
    cand_paths = []
    if src_dir is not None:
        cand_paths.append(src_dir / "raw_calib" / "modal28_m3_norm.npy")
    cand_paths.append(out_dir / "raw_calib" / "modal28_m3_norm.npy")
    npy_path = next((p for p in cand_paths if p.is_file()), None)
    if npy_path is None:
        return out
    loaded = _read_npy_f32_3d(npy_path)
    if loaded is None:
        return out
    (nt, n_out, n_in), flat = loaded
    if n_out != 28 or n_in != 28 or nt < 20:
        return out

    # Calibration metadata: dt = 0.125 ms, q0_bin = 8 -> tau_ms = (k - 8 + 0.5) * 0.125
    dt_ms = 0.125
    q0 = 8
    calib = load_json_safe(npy_path.parent / "calib_summary.json")
    if isinstance(calib, dict) and isinstance(calib.get("modal_28"), dict):
        dt_ms = (_sf(calib["modal_28"].get("dt_us")) or 125.0) / 1000.0
        q0 = int(_sf(calib["modal_28"].get("q0_bin")) or 8)

    def _mat_at(k: int) -> list[list[float]]:
        base = k * 784
        return [
            [round(float(flat[base + i * 28 + j]), 4) for j in range(28)]
            for i in range(28)
        ]

    # Select 26 informative lag slices covering rise, peak cross-talk (~1.31 ms), ringing, and settled tail!
    k_sel = sorted(
        {
            k
            for k in (
                list(range(max(0, q0), min(nt, q0 + 24), 2))
                + list(range(min(nt, q0 + 24), min(nt, q0 + 64), 5))
                + list(range(min(nt, q0 + 64), nt, 12))
                + [min(nt - 1, q0 + 10), min(nt - 1, q0 + 12), min(nt - 1, q0 + 20), min(nt - 1, q0 + 36), min(nt - 1, q0 + 120)]
            )
            if 0 <= k < nt
        }
    )
    lags_ms = [round((k - q0 + 0.5) * dt_ms, 4) for k in k_sel]
    slices = [_mat_at(k) for k in k_sel]
    mode_labels = [f"Z{m + 2}" for m in range(28)]
    # Default lag near peak transient cross-mode coupling (~1.56 ms)
    def_lag_idx = min(range(len(lags_ms)), key=lambda idx: abs(lags_ms[idx] - 1.5625))

    # Also compute exact Panel (a) Radial-Order Step Responses & Panel (c) Off-Diagonal Coupling vs tau!
    # Zernike Noll j=2..29 radial order groups (0-based indices into 28 modes)
    order_groups = (
        ("Radial order n=1 (Z2–Z3)", (0, 1), "#2563eb"),
        ("Radial order n=2 (Z4–Z6)", (2, 3, 4), "#0284c7"),
        ("Radial order n=3 (Z7–Z10)", (5, 6, 7, 8), "#059669"),
        ("Radial order n=4 (Z11–Z15)", (9, 10, 11, 12, 13), "#d97706"),
        ("Radial order n=5 (Z16–Z21)", (14, 15, 16, 17, 18, 19), "#ea580c"),
        ("Radial order n=6 (Z22–Z29)", (20, 21, 22, 23, 24, 25, 26, 27), "#be123c"),
    )
    k_curve = list(range(0, min(nt, q0 + 116)))
    tau_curve = [round((k - q0 + 0.5) * dt_ms, 4) for k in k_curve]
    step_series = []
    for olbl, midxs, clr in order_groups:
        ys = []
        for k in k_curve:
            base = k * 784
            avg_diag = sum(float(flat[base + m * 28 + m]) for m in midxs) / float(len(midxs))
            ys.append(round(avg_diag, 4))
        step_series.append({"name": olbl, "x": tau_curve, "y": ys, "color": clr})

    k_off = list(range(q0, nt))
    tau_off = [round((k - q0 + 0.5) * dt_ms, 4) for k in k_off]
    off_pct = []
    for k in k_off:
        base = k * 784
        d2, o2 = 0.0, 0.0
        for i in range(28):
            row_off = base + i * 28
            for j in range(28):
                v = float(flat[row_off + j])
                if i == j:
                    d2 += v * v
                else:
                    o2 += v * v
        off_pct.append(round(100.0 * math.sqrt(o2) / max(math.sqrt(d2), 1e-6), 2) if d2 > 1e-4 else 0.0)

    out["dm64_3drm_modal_28x28_2x2.png"] = {
        "id": "dm64_3drm_modal_tensor",
        "views": [
            {
                "id": "tensor3d",
                "label": "3D Volumetric Tensor Cube M[i, j, τ]",
                "type": "tensor3d",
                "title": "ALPAO 64×64 28×28 Modal 3D Response Matrix M[i, j, τ] (8 kHz)",
                "in_label": "Poked Mode j (Z2–Z29)",
                "out_label": "Sensed Mode i (Z2–Z29)",
                "cmap": "magma",
                "vmax": 1.0,
                "off_vmax": 0.12,
                "default_lag": def_lag_idx,
                "lags_ms": lags_ms,
                "mode_labels": mode_labels,
                "slices": slices,
            },
            {
                "id": "curves",
                "label": "(a)+(c) Step-Response Dispersion & Wave Coupling",
                "type": "multi",
                "cols": 2,
                "share_x": False,
                "panels": [
                    {
                        "type": "line",
                        "title": "(a) Modal Step-Response Dispersion Across Radial Orders (Z2–Z29)",
                        "x_label": "Lag after DM command τ [ms]",
                        "y_label": "Normalized Modal Step Response M_ii(τ)",
                        "hlines": [{"y": 1.0, "label": "Static = 1.0", "color": "#64748b"}],
                        "vlines": [{"x": 0.0, "label": "Poke τ=0", "color": "#64748b"}],
                        "series": step_series,
                    },
                    {
                        "type": "line",
                        "title": "(c) Transient Cross-Mode Mechanical Wave Coupling vs. Time",
                        "x_label": "Lag after DM command τ [ms]",
                        "y_label": "Cross-Mode Coupling ‖M_off‖ / ‖M_diag‖ [%]",
                        "y_unit": "%",
                        "x": tau_off,
                        "series": [{"name": "Off-diagonal coupling ‖M_off‖/‖M_diag‖ [%]", "y": off_pct, "color": "#be123c", "fill": True, "width": 2.3}],
                    },
                ],
            },
        ],
    }
    return out


def _build_wfspsf_hessian_specs(out_dir: Path) -> dict[str, dict[str, object]]:
    """Build static-consistent dynamic chart specs for the SCExAO Two-Channel Real+Imaginary WFS-to-PSF report."""
    out: dict[str, dict[str, object]] = {}
    mjson = load_json_safe(out_dir / "wfspsf_hessian_metrics.json")

    # Figure 1: 2x2 Joint Amp+Phase CRLB sensitivity, WFE Breakdown, PyWFS Saturation & Strehl MAE, K-Scaling & RT Latency
    _, srows = _read_csv_rows(out_dir / "wfspsf_unmod_sensitivity.csv")
    _, brows = _read_csv_rows(out_dir / "wfspsf_unmod_wfe_breakdown.csv")
    _, krows = _read_csv_rows(out_dir / "wfspsf_unmod_k_scaling_realtime.csv")
    f1_panels: list[dict[str, object]] = []
    if srows:
        xs_kl = [_r(_sf(r.get("kl_index")), 0) for r in srows]
        f1_panels.append(
            {
                "type": "line",
                "title": "(a) Joint Amp (m_k) + Phase (n_l) Sensitivity (SCExAO 120×120 mod=0)",
                "x_label": "Subaru Kolmogorov KL Mode Index (0,1 = Tip/Tilt; 2 = Defocus; K_m=K_n=40)",
                "y_label": "Photon-Weighted Sensitivity (Fisher / CRLB)",
                "x": xs_kl,
                "hlines": [
                    {"y": 2.0, "label": "Amp quantum bound 2.0", "color": "#475569"},
                    {"y": 1.4142, "label": "Phase quantum bound √2", "color": "#0f172a"},
                ],
                "series": [
                    {"name": "Full 120×120 Real/Amp m_k CRLB", "y": [_r(_sf(r.get("mod0_sm_crlb")), 4) for r in srows], "color": "#1d4ed8", "width": 2.3},
                    {"name": "Full 120×120 Imag/Phase n_l CRLB", "y": [_r(_sf(r.get("mod0_sn_crlb")), 4) for r in srows], "color": "#0f766e", "width": 2.3},
                    {"name": "Full 120×120 Single-Mode Phase n_l", "y": [_r(_sf(r.get("mod0_sn_single")), 4) for r in srows], "color": "#7c3aed", "dash": "dotted", "width": 1.9},
                    {"name": "4-Pupils Only Phase n_l (no diamond)", "y": [_r(_sf(r.get("mod0_4pup_sn_single")), 4) for r in srows], "color": "#ea580c", "dash": "dashed", "width": 1.8},
                ],
            }
        )
    if brows:
        xs_b = [_r(_sf(r.get("wf_rms_rad")), 2) for r in brows]
        f1_panels.append(
            {
                "type": "line",
                "title": "(b) WFE Breakdown Analysis (Low+Mid+High WFE, K=200, SR 99%→7%)",
                "x_label": "Total Wavefront RMS σ_tot [rad eq.]",
                "y_label": "Held-Out PSF / Lyot R²",
                "x": xs_b,
                "hlines": [{"y": 0.50, "label": "R² = 0.50 breakdown threshold", "color": "#64748b"}],
                "series": [
                    {"name": "10⁵ ph/fr: Core (<1.25 λ/D)", "y": [_r(_sf(r.get("noisy_core")), 4) for r in brows], "color": "#0f172a", "points": True, "width": 2.3},
                    {"name": "10⁵ ph/fr: Inner Halo (1.25–4 λ/D)", "y": [_r(_sf(r.get("noisy_1p25_4")), 4) for r in brows], "color": "#1d4ed8", "points": True, "width": 2.5},
                    {"name": "10⁵ ph/fr: Mid Halo (4–8 λ/D)", "y": [_r(_sf(r.get("noisy_4_8")), 4) for r in brows], "color": "#059669", "points": True, "width": 2.3},
                    {"name": "10⁵ ph/fr: Real 3 λ/D Lyot (3.5–8 λ/D)", "y": [_r(_sf(r.get("noisy_lyot_3p5_8")), 4) for r in brows], "color": "#7c3aed", "points": True, "width": 2.1},
                    {"name": "Noiseless optical limit (1.25–4 λ/D)", "y": [_r(_sf(r.get("clean_1p25_4")), 4) for r in brows], "color": "#2563eb", "dash": "dashed"},
                    {"name": "Noiseless optical limit (4–8 λ/D)", "y": [_r(_sf(r.get("clean_4_8")), 4) for r in brows], "color": "#0f766e", "dash": "dotted"},
                ],
            }
        )
        f1_panels.append(
            {
                "type": "line",
                "title": "(c) Breakdown Mechanism: PyWFS Saturation & Strehl MAE",
                "x_label": "Total Wavefront RMS σ_tot [rad eq.]",
                "y_label": "PyWFS Linear Pupil Recovery R²",
                "y2_label": "Per-Frame Strehl MAE [pp]",
                "y2_unit": "pp",
                "x": xs_b,
                "series": [
                    {"name": "PyWFS Phase Linearity R²(φ) [Noiseless]", "y": [_r(_sf(r.get("clean_wfs_r2_phi")), 4) for r in brows], "color": "#0f766e", "dash": "dashed", "points": True},
                    {"name": "PyWFS Phase Linearity R²(φ) [10⁵ ph/fr]", "y": [_r(_sf(r.get("noisy_wfs_r2_phi")), 4) for r in brows], "color": "#1d4ed8", "points": True, "width": 2.4},
                    {"name": "PyWFS Amp Linearity R²(α) [10⁵ ph/fr]", "y": [_r(_sf(r.get("noisy_wfs_r2_amp")), 4) for r in brows], "color": "#059669", "points": True, "width": 2.1},
                    {"name": "Strehl MAE [pp] (10⁵ ph/fr)", "y": [_r(_sf(r.get("noisy_sr_mae_pp")), 3) for r in brows], "color": "#dc2626", "points": True, "width": 2.2, "y_axis": 2},
                    {"name": "Strehl MAE [pp] (Noiseless)", "y": [_r(_sf(r.get("clean_sr_mae_pp")), 3) for r in brows], "color": "#ea580c", "dash": "dotted", "points": True, "y_axis": 2},
                ],
            }
        )
    if krows:
        xs_k = [_r(_sf(r.get("k_modes")), 0) for r in krows]
        f1_panels.append(
            {
                "type": "line",
                "title": "(d) Mid+High-Order K-Scaling & Real-Time CPU Latency (σ=0.40, 10⁵ ph)",
                "x_label": "WFS PCA Modes K (Params/px = 2K + 1)",
                "y_label": "Held-Out PSF R²",
                "y2_label": "CPU 1-Frame Latency [ms]",
                "y2_unit": "ms",
                "x": xs_k,
                "series": [
                    {"name": "Core (<1.25 λ/D) R²", "y": [_r(_sf(r.get("core")), 4) for r in krows], "color": "#0f172a", "points": True, "width": 2.3},
                    {"name": "Inner Halo (1.25–4 λ/D) R²", "y": [_r(_sf(r.get("1p25_4")), 4) for r in krows], "color": "#1d4ed8", "points": True, "width": 2.5},
                    {"name": "Mid Halo (4–8 λ/D) R²", "y": [_r(_sf(r.get("4_8")), 4) for r in krows], "color": "#059669", "points": True, "width": 2.3},
                    {"name": "Outer Halo (8–11.6 λ/D) R²", "y": [_r(_sf(r.get("8_11p6")), 4) for r in krows], "color": "#7c3aed", "points": True, "width": 2.1},
                    {"name": "CPU 1-Frame Latency [ms] (< 0.50 ms = 2 kHz)", "y": [_r(_sf(r.get("ms_per_frame")), 4) for r in krows], "color": "#dc2626", "dash": "dashed", "points": True, "width": 2.1, "y_axis": 2},
                ],
            }
        )
    if f1_panels:
        out["fig1_unmod_sensitivity_and_small_amp.png"] = {
            "id": "wfspsf_fig1",
            "type": "multi",
            "cols": 2,
            "share_x": False,
            "panels": f1_panels,
        }

    # Figure 2: 2x2 Two-Channel Sample efficiency (Mid+High & Low-Order), Photon-noise whitening, Wiener, Self-sync
    _, serows_mh = _read_csv_rows(out_dir / "wfspsf_unmod_sample_efficiency.csv")
    _, serows_lo = _read_csv_rows(out_dir / "wfspsf_unmod_sample_efficiency_loworder.csv")
    _, prows = _read_csv_rows(out_dir / "wfspsf_unmod_photon_noise.csv")
    _, wrows = _read_csv_rows(out_dir / "wfspsf_unmod_wiener_ts.csv")
    f2_panels: list[dict[str, object]] = []
    if serows_mh or serows_lo:
        se_series: list[dict[str, object]] = []
        if serows_mh:
            xs_mh = [_r(_sf(r.get("n_tr")), 0) for r in serows_mh]
            se_series.extend(
                [
                    {"name": "Mid+High K=200 (401 p/px): Core", "x": xs_mh, "y": [_r(_sf(r.get("core")), 4) for r in serows_mh], "color": "#0f172a", "points": True, "width": 2.3},
                    {"name": "Mid+High K=200 (σ=0.40, 10⁵ ph): 1.25–4 λ/D", "x": xs_mh, "y": [_r(_sf(r.get("1p25_4")), 4) for r in serows_mh], "color": "#1d4ed8", "points": True, "width": 2.6},
                    {"name": "Mid+High K=200 (σ=0.40, 10⁵ ph): 4–8 λ/D", "x": xs_mh, "y": [_r(_sf(r.get("4_8")), 4) for r in serows_mh], "color": "#059669", "points": True, "width": 2.3},
                ]
            )
        if serows_lo:
            xs_lo = [_r(_sf(r.get("n_tr")), 0) for r in serows_lo]
            se_series.extend(
                [
                    {"name": "Low-Order K=80 (σ=0.40): 1.25–4 λ/D", "x": xs_lo, "y": [_r(_sf(r.get("s04_2ch_1p25_4")), 4) for r in serows_lo], "color": "#2563eb", "dash": "dashed", "points": True},
                    {"name": "Low-Order K=80 (σ=0.20, 10⁴ ph): 1.25–4", "x": xs_lo, "y": [_r(_sf(r.get("s02_2ch_1p25_4")), 4) for r in serows_lo], "color": "#7c3aed", "dash": "dotted", "points": True},
                ]
            )
        f2_panels.append(
            {
                "type": "line",
                "title": "(a) Two-Channel Sample Efficiency & Fast Convergence",
                "x_label": "Training Frames N_tr (2,000 fr = 1.0 s @ 2 kHz)",
                "y_label": "Held-Out PSF R²",
                "log_x": True,
                "series": se_series,
            }
        )
    if prows:
        xs_p = [_r(_sf(r.get("photons_per_frame")), 0) for r in prows]
        f2_panels.append(
            {
                "type": "line",
                "title": "(b) SCExAO mod=0 Int Photon-Noise Scaling (σ_tot = 0.20)",
                "x_label": "Photons per WFS Frame (total)",
                "y_label": "Held-Out PSF / Lyot R²",
                "log_x": True,
                "x": xs_p,
                "series": [
                    {"name": "Two-Channel Whitened Int: Core (<1.25 λ/D)", "y": [_r(_sf(r.get("mod0_2ch_core")), 4) for r in prows], "color": "#0f172a", "points": True, "width": 2.3},
                    {"name": "Two-Channel Whitened Int: 1.25–4 λ/D", "y": [_r(_sf(r.get("mod0_2ch_1p25_4")), 4) for r in prows], "color": "#1d4ed8", "points": True, "width": 2.5},
                    {"name": "Raw Unweighted Int: 1.25–4 λ/D (no 1/√I_ref)", "y": [_r(_sf(r.get("mod0_raw_1p25_4")), 4) for r in prows], "color": "#ea580c", "dash": "dotted", "points": True},
                    {"name": "Two-Channel Whitened Int: 4–8 λ/D", "y": [_r(_sf(r.get("mod0_2ch_4_8")), 4) for r in prows], "color": "#059669", "points": True, "width": 2.2},
                    {"name": "Two-Channel Whitened Int: Real 3 λ/D Lyot", "y": [_r(_sf(r.get("mod0_2ch_lyot")), 4) for r in prows], "color": "#7c3aed", "dash": "dashed", "points": True},
                ],
            }
        )
    if wrows:
        xs_w = [_r(_sf(r.get("photons_per_frame")), 0) for r in wrows]
        f2_panels.append(
            {
                "type": "line",
                "title": "(c) Faint-Star Temporal Wiener Denoising (15m+15n, mod=0 Int)",
                "x_label": "Photons per WFS Frame (total)",
                "y_label": "Held-Out R²",
                "log_x": True,
                "x": xs_w,
                "series": [
                    {"name": "Raw mod=0 (core)", "y": [_r(_sf(r.get("raw_core")), 4) for r in wrows], "color": "#2563eb", "dash": "dashed", "points": True},
                    {"name": "Wiener-smoothed mod=0 (core)", "y": [_r(_sf(r.get("wiener_core")), 4) for r in wrows], "color": "#1d4ed8", "points": True, "width": 2.4},
                    {"name": "Raw mod=0 (1.25–4 λ/D)", "y": [_r(_sf(r.get("raw_1p25_4")), 4) for r in wrows], "color": "#ea580c", "dash": "dashed", "points": True},
                    {"name": "Wiener-smoothed mod=0 (1.25–4 λ/D)", "y": [_r(_sf(r.get("wiener_1p25_4")), 4) for r in wrows], "color": "#059669", "points": True, "width": 2.4},
                    {"name": "Raw mod=0 (4–8 λ/D)", "y": [_r(_sf(r.get("raw_4_8")), 4) for r in wrows], "color": "#dc2626", "dash": "dotted", "points": True},
                    {"name": "Wiener-smoothed mod=0 (4–8 λ/D)", "y": [_r(_sf(r.get("wiener_4_8")), 4) for r in wrows], "color": "#7c3aed", "points": True, "width": 2.2},
                ],
            }
        )
    sync_d = ((mjson.get("unmod_small_aberration") or {}).get("sync_faint_mod0") or {}) if isinstance(mjson, dict) else {}
    scurves = sync_d.get("curves") if isinstance(sync_d, dict) else None
    if isinstance(scurves, dict) and scurves.get("lags_offset_fr"):
        xs_sy = [_r(_sf(v), 3) for v in scurves["lags_offset_fr"]]
        sy_series: list[dict[str, object]] = []
        for m_exp, clr in ((1, "#2563eb"), (4, "#1d4ed8"), (16, "#0f172a")):
            key = f"exp{m_exp}_r2"
            if isinstance(scurves.get(key), list):
                sy_series.append(
                    {
                        "name": f"Exp = {m_exp} WFS fr",
                        "y": [_r(_sf(v), 4) for v in scurves[key]],
                        "color": clr,
                        "width": 2.2,
                    }
                )
        if sy_series:
            f2_panels.append(
                {
                    "type": "line",
                    "title": "(d) Sub-Frame Self-Sync (Eq.6, Joint Amp+Phase @ 10⁴ ph/fr)",
                    "x_label": "Trial Lag − True Lag [WFS frames]",
                    "y_label": "Held-Out R² (Top 15 PSF PCA Modes)",
                    "x": xs_sy,
                    "vlines": [{"x": 0.0, "label": "True lag", "color": "#64748b"}],
                    "series": sy_series,
                }
            )
    if f2_panels:
        out["fig2_unmod_photon_noise_breakthrough.png"] = {
            "id": "wfspsf_fig2",
            "type": "multi",
            "cols": 2,
            "share_x": False,
            "panels": f2_panels,
        }

    # Figure 5: Static default (contains 2D Subaru NCPA & 1-DM/2-DM 3 l/D Lyot DH images) + interactive curves
    _, urows = _read_csv_rows(out_dir / "wfspsf_unmod_unified_control.csv")
    _, ogrows = _read_csv_rows(out_dir / "wfspsf_unmod_physical_og.csv")
    f5_panels: list[dict[str, object]] = []
    if urows:
        u_a = [r for r in urows if _sf(r.get("mod0_1e4_strehl")) is not None]
        if u_a:
            xs_ua = [_r(_sf(r.get("iter")), 0) for r in u_a]
            f5_panels.append(
                {
                    "type": "line",
                    "title": "(c) 1-DM Passive Newton Strehl Lock at 10⁴ ph/fr (Joint Amp+Phase Sensed)",
                    "x_label": "Passive Telemetry Iteration",
                    "y_label": "Static Strehl Ratio [%]",
                    "y_unit": "%",
                    "y2_label": "mod=0 Residual NCPA [rad RMS]",
                    "y2_unit": "rad",
                    "x": xs_ua,
                    "series": [
                        {"name": "mod=0 noiseless Strehl [%]", "y": [_r((_sf(r.get("mod0_clean_strehl")) or 0.0) * 100.0, 2) for r in u_a], "color": "#0f766e", "dash": "dotted", "points": True},
                        {"name": "mod=0 @ 10⁴ ph/fr Strehl [%]", "y": [_r((_sf(r.get("mod0_1e4_strehl")) or 0.0) * 100.0, 2) for r in u_a], "color": "#1d4ed8", "points": True, "width": 2.4},
                        {"name": "mod=0 Residual NCPA [rad]", "y": [_r(_sf(r.get("mod0_1e4_ncpa_rad")), 4) for r in u_a], "color": "#ea580c", "points": True, "y_axis": 2},
                    ],
                }
            )
        u_b = [r for r in urows if _sf(r.get("dm1_1e4_dh_contrast")) is not None]
        if u_b:
            xs_ub = [_r(_sf(r.get("iter")), 0) for r in u_b]
            dl_v = _sf(u_b[0].get("lyot_dl_dh_contrast"))
            hlines_b = [{"y": _r(dl_v, 6), "label": f"Unaberrated Lyot DL ({dl_v:.1e})", "color": "#475569"}] if dl_v else []
            f5_panels.append(
                {
                    "type": "line",
                    "title": "(h) Two-Channel Eq.(7c) Real 3.0 λ/D Lyot DH (2,000 fr/it, 0 Probes)",
                    "x_label": "Passive Telemetry Iteration (2,000 fr = 1 s)",
                    "y_label": "Static DH Contrast (I / I_DL,peak)",
                    "log_y": True,
                    "x": xs_ub,
                    "hlines": hlines_b,
                    "series": [
                        {"name": "1-DM 2-Ch noiseless (1-sided, 2k fr)", "y": [_r(_sf(r.get("dm1_clean_dh_contrast")), 6) for r in u_b], "color": "#0f766e", "dash": "dotted", "points": True},
                        {"name": "1-DM 2-Ch @ 10⁴ ph/fr (1-sided, 2k fr)", "y": [_r(_sf(r.get("dm1_1e4_dh_contrast")), 6) for r in u_b], "color": "#1d4ed8", "points": True, "width": 2.4},
                        {"name": "2-DM 2-Ch @ 10⁴ ph/fr (2-sided, 2k fr)", "y": [_r(_sf(r.get("dm2_1e4_dh_contrast")), 6) for r in u_b], "color": "#059669", "points": True, "width": 2.3},
                    ],
                }
            )
    if ogrows:
        xs_og = [_r(_sf(r.get("wf_rms_rad")), 2) for r in ogrows]
        f5_panels.append(
            {
                "type": "line",
                "title": "(d) Physical SCExAO mod=0 Optical Gain: Phase vs. Amplitude",
                "x_label": "Total Residual RMS σ_tot",
                "y_label": "Median Physical Optical Gain",
                "x": xs_og,
                "series": [
                    {"name": "True Amp g_opt,amp(σ)", "y": [_r(_sf(r.get("g_true_amp_m")), 4) for r in ogrows], "color": "#7c3aed", "dash": "dashdot", "points": True},
                    {"name": "True Phase g_opt,φ(σ)", "y": [_r(_sf(r.get("g_true_unmod_pywfs")), 4) for r in ogrows], "color": "#0f172a", "points": True, "width": 2.3},
                    {"name": "Focal-plane Two-Channel √‖e_R²+e_I²‖", "y": [_r(_sf(r.get("g_est_fp_quad") or r.get("g_est_fp_hessian")), 4) for r in ogrows], "color": "#059669", "dash": "dashed", "points": True, "width": 2.2},
                    {"name": "Focal-plane Linear ‖g‖", "y": [_r(_sf(r.get("g_est_fp_linear")), 4) for r in ogrows], "color": "#1d4ed8", "dash": "dotted", "points": True},
                ],
            }
        )
    if f5_panels:
        out["fig5_unmod_unified_control_and_og.png"] = {
            "id": "wfspsf_fig5",
            "default_view": "static",
            "type": "multi",
            "cols": 2,
            "share_x": False,
            "panels": f5_panels,
        }

    # Figure 6: Real 30 s unmodulated AO3k+SCExAO telemetry validation
    _, lrows = _read_csv_rows(out_dir / "wfspsf_real_ao3k_lag_scan.csv")
    _, erows = _read_csv_rows(out_dir / "wfspsf_real_ao3k_telemetry.csv")
    f6_panels: list[dict[str, object]] = []
    if lrows:
        xs_l = [_r(_sf(r.get("lag_ms")), 2) for r in lrows]
        f6_panels.append(
            {
                "type": "line",
                "title": "(a) Real 30 s Unmodulated Telemetry Lag Scan",
                "x_label": "Trial Lag τ [ms]",
                "y_label": "Held-Out R² (Top 15 PSF PCA Modes)",
                "x": xs_l,
                "series": [
                    {"name": "LLOWFS(14) → NIR (Linear)", "y": [_r(_sf(r.get("llowfs_to_nir_lin")), 4) for r in lrows], "color": "#ea580c", "dash": "dashed"},
                    {"name": "LLOWFS(14) → NIR (Quadratic)", "y": [_r(_sf(r.get("llowfs_to_nir_quad")), 4) for r in lrows], "color": "#1d4ed8", "width": 2.3},
                    {"name": "Unmod WFS2(25) → Vis (Linear)", "y": [_r(_sf(r.get("wfs2_to_vis_lin")), 4) for r in lrows], "color": "#dc2626", "dash": "dotted"},
                    {"name": "Unmod WFS2(25) → Vis (Quadratic)", "y": [_r(_sf(r.get("wfs2_to_vis_quad")), 4) for r in lrows], "color": "#059669", "width": 2.2},
                ],
            }
        )
    if erows:
        exp_series: list[dict[str, object]] = []
        for cam, lbl, clr in (
            ("psf_vis_final", "Vis I-band (0.75 μm)", "#1d4ed8"),
            ("psf_nir_final", "NIR H-band (1.65 μm)", "#059669"),
            ("psf_nir_coro", "H-band 3 λ/D Lyot Coro", "#dc2626"),
        ):
            sub = sorted([r for r in erows if r.get("camera") == cam], key=lambda x: float(x.get("exposure_ms") or 0))
            if sub:
                xs_e = [_r(_sf(r.get("exposure_ms")), 0) for r in sub]
                exp_series.append({"name": f"{lbl} (Struct Quad 43 f.)", "x": xs_e, "y": [_r(_sf(r.get("r2_struct_all")), 4) for r in sub], "color": clr, "points": True, "width": 2.3})
                exp_series.append({"name": f"{lbl} (Linear LLOWFS)", "x": xs_e, "y": [_r(_sf(r.get("r2_lin_all")), 4) for r in sub], "color": clr, "dash": "dashed", "points": True})
        f6_panels.append(
            {
                "type": "line",
                "title": "(b) Exposure Scaling Across Science Cameras",
                "x_label": "Science Exposure [ms]",
                "y_label": "Held-Out R²",
                "log_x": True,
                "series": exp_series,
            }
        )
    ts_data = (mjson.get("real_telemetry") or {}).get("timeseries_100ms") if isinstance(mjson, dict) else None
    if isinstance(ts_data, dict) and ts_data.get("t_s"):
        t_vals = ts_data["t_s"]
        idxs_t = _downsample_indices(len(t_vals), 260)
        f6_panels.append(
            {
                "type": "line",
                "title": "(c) 30 s NIR H-Band Peak Tracking (R0 → R1 → R2, 100 ms)",
                "x_label": "Physical Simulation Time [s]",
                "y_label": "NIR Core Peak [kADU]",
                "y_unit": "kADU",
                "x": [_r(_sf(t_vals[i]), 2) for i in idxs_t],
                "series": [
                    {"name": "NIR Peak True", "y": [_r((_sf(ts_data["nir_peak_true"][i]) or 0.0) / 1e3, 3) for i in idxs_t], "color": "#0f172a"},
                    {"name": "NIR Peak Rebuilt (43-f. Quad)", "y": [_r((_sf(ts_data["nir_peak_pred"][i]) or 0.0) / 1e3, 3) for i in idxs_t], "color": "#059669", "dash": "dashed"},
                ],
            }
        )
    if f6_panels:
        out["fig6_real_ao3k_scexao_validation.png"] = {
            "id": "wfspsf_fig6",
            "type": "multi",
            "cols": 2,
            "share_x": False,
            "panels": f6_panels,
        }

    # Figure 8: GRIC-Clustered Local Two-Channel (2K+1) Breakdown Extension, 4-Regime Comparison & Real-Time Speed
    _, grows = _read_csv_rows(out_dir / "wfspsf_gric_breakdown_extension.csv")
    _, rrows = _read_csv_rows(out_dir / "wfspsf_gric_regimes.csv")
    _, rt_grows = _read_csv_rows(out_dir / "wfspsf_gric_realtime.csv")
    f8_panels: list[dict[str, object]] = []
    if grows:
        xs_g = [_r(_sf(r.get("wf_rms_rad")), 2) for r in grows]
        f8_panels.append(
            {
                "type": "line",
                "title": "(a) Low-Order Breakdown Extension: GRIC Local vs. Global (K=80)",
                "x_label": "Total Wavefront RMS σ_tot [rad eq.]",
                "y_label": "Held-Out PSF / Lyot R²",
                "x": xs_g,
                "hlines": [{"y": 0.50, "label": "R² = 0.50", "color": "#64748b"}],
                "series": [
                    {"name": "Global 2-Ch: 1.25–4 λ/D", "y": [_r(_sf(r.get("glob_1p25_4")), 4) for r in grows], "color": "#2563eb", "dash": "dashed", "points": True},
                    {"name": "GRIC Local (1-NN): 1.25–4 λ/D", "y": [_r(_sf(r.get("gric_1nn_1p25_4")), 4) for r in grows], "color": "#1d4ed8", "points": True, "width": 2.5},
                    {"name": "Global 2-Ch: 4–8 λ/D", "y": [_r(_sf(r.get("glob_4_8")), 4) for r in grows], "color": "#0f766e", "dash": "dashed", "points": True},
                    {"name": "GRIC Local (1-NN): 4–8 λ/D", "y": [_r(_sf(r.get("gric_1nn_4_8")), 4) for r in grows], "color": "#059669", "points": True, "width": 2.4},
                    {"name": "Global 2-Ch: 3 λ/D Lyot", "y": [_r(_sf(r.get("glob_lyot")), 4) for r in grows], "color": "#9333ea", "dash": "dashed", "points": True},
                    {"name": "GRIC Local (1-NN): 3 λ/D Lyot", "y": [_r(_sf(r.get("gric_1nn_lyot")), 4) for r in grows], "color": "#7c3aed", "points": True, "width": 2.3},
                ],
            }
        )
        f8_panels.append(
            {
                "type": "line",
                "title": "(b) Strehl Error & Residual MSE Cut vs. WFE (K=80, C=16)",
                "x_label": "Total Wavefront RMS σ_tot [rad eq.]",
                "y_label": "Per-Frame Strehl MAE [pp]",
                "y_unit": "pp",
                "y2_label": "Residual MSE Reduction [%]",
                "y2_unit": "%",
                "x": xs_g,
                "series": [
                    {"name": "Global 2-Ch: Strehl MAE [pp]", "y": [_r(_sf(r.get("glob_sr_mae_pp")), 3) for r in grows], "color": "#ea580c", "dash": "dashed", "points": True},
                    {"name": "GRIC Local (1-NN): Strehl MAE [pp]", "y": [_r(_sf(r.get("gric_1nn_sr_mae_pp")), 3) for r in grows], "color": "#1d4ed8", "points": True, "width": 2.5},
                    {"name": "GRIC Local (Top-3): Strehl MAE [pp]", "y": [_r(_sf(r.get("gric_top3_sr_mae_pp")), 3) for r in grows], "color": "#0f766e", "points": True, "width": 2.1},
                    {"name": "Core MSE Reduction [%]", "y": [_r(_sf(r.get("mse_red_core_pct")), 1) for r in grows], "color": "#7c3aed", "dash": "dotted", "points": True, "y_axis": 2},
                    {"name": "1.25–4 λ/D MSE Reduction [%]", "y": [_r(_sf(r.get("mse_red_1p25_4_pct")), 1) for r in grows], "color": "#dc2626", "dash": "dashdot", "points": True, "y_axis": 2},
                ],
            }
        )
    if rrows:
        f8_panels.append(
            {
                "type": "bar",
                "title": "(c) 4 AO Regimes: Δ Inner-Halo R² vs. Global [pp]",
                "x_label": "AO Turbulence / Operating Regime",
                "y_label": "Δ Held-Out 1.25–4 λ/D R² [pp]",
                "categories": [str(r.get("regime_label") or r.get("regime_id")) for r in rrows],
                "series": [
                    {
                        "name": "GRIC Hard-Fit (1-NN)",
                        "y": [_r(100.0 * ((_sf(r.get("hard1nn_1p25_4")) or 0.0) - (_sf(r.get("glob_1p25_4")) or 0.0)), 2) for r in rrows],
                        "color": "#ea580c",
                    },
                    {
                        "name": "GRIC Soft-Prior (1-NN)",
                        "y": [_r(100.0 * ((_sf(r.get("soft1nn_1p25_4")) or 0.0) - (_sf(r.get("glob_1p25_4")) or 0.0)), 2) for r in rrows],
                        "color": "#1d4ed8",
                    },
                    {
                        "name": "GRIC Soft-Prior (Top-3 blend)",
                        "y": [_r(100.0 * ((_sf(r.get("soft3_1p25_4")) or 0.0) - (_sf(r.get("glob_1p25_4")) or 0.0)), 2) for r in rrows],
                        "color": "#059669",
                    },
                ],
            }
        )
    if rt_grows:
        f8_panels.append(
            {
                "type": "bar",
                "title": "(d) Real-Time CPU Latency: Global vs. GRIC Local (C=16)",
                "x_label": "WFS PCA Modes K",
                "y_label": "End-to-End CPU Latency [ms/frame]",
                "y_unit": "ms",
                "categories": [f"K={int(_sf(r.get('k_modes')) or 0)}" for r in rt_grows],
                "hlines": [{"y": 0.50, "label": "SCExAO 2 kHz budget (0.50 ms)", "color": "#ea580c"}],
                "series": [
                    {"name": "Global Two-Channel", "y": [_r(_sf(r.get("global_ms")), 3) for r in rt_grows], "color": "#475569"},
                    {"name": "GRIC Local 1-NN (C=16)", "y": [_r(_sf(r.get("gric_1nn_ms")), 3) for r in rt_grows], "color": "#1d4ed8"},
                    {"name": "GRIC Local Top-3 Blend (C=16)", "y": [_r(_sf(r.get("gric_top3_ms")), 3) for r in rt_grows], "color": "#059669"},
                ],
            }
        )
    if f8_panels:
        out["fig8_gric_local_two_channel.png"] = {
            "id": "wfspsf_fig8",
            "type": "multi",
            "cols": 2,
            "share_x": False,
            "panels": f8_panels,
        }

    return out


def _build_csv_pivot_spec(out_dir: Path, slug: str) -> dict[str, object] | None:
    """Build an interactive CSV Dataset Pivot Explorer for all CSVs in a tech report."""
    csv_paths = sorted(out_dir.glob("*.csv"))
    if not csv_paths:
        return None
    datasets: list[dict[str, object]] = []
    for cp in csv_paths:
        cols, raw_rows = _read_csv_rows(cp)
        if not cols or not raw_rows:
            continue
        idxs = _downsample_indices(len(raw_rows), 260)
        sub_rows = [raw_rows[i] for i in idxs]
        sel_cols = cols[:24]
        col_metas: list[dict[str, object]] = []
        for c in sel_cols:
            n_num = sum(1 for r in sub_rows[:40] if _sf(r.get(c)) is not None)
            is_num = n_num >= max(1, int(0.6 * min(40, len(sub_rows))))
            col_metas.append({"key": c, "label": c.replace("_", " "), "numeric": is_num})
        rows_compact: list[list[object]] = []
        for r in sub_rows:
            row_out: list[object] = []
            for cm in col_metas:
                raw_v = r.get(str(cm["key"]), "")
                if cm["numeric"]:
                    fv = _sf(raw_v)
                    row_out.append(_r(fv, 4) if fv is not None else None)
                else:
                    row_out.append(str(raw_v or ""))
            rows_compact.append(row_out)
        note_parts = []
        if len(raw_rows) > len(sub_rows):
            note_parts.append(f"strided preview ({len(sub_rows)} of {len(raw_rows):,} rows)")
        if len(cols) > len(sel_cols):
            note_parts.append(f"first {len(sel_cols)} of {len(cols)} columns shown")
        datasets.append(
            {
                "id": cp.stem,
                "label": f"{cp.name} ({len(raw_rows)} rows)",
                "csv_file": cp.name,
                "note": "Dataset note: " + "; ".join(note_parts) + " — download full CSV below for all rows/columns." if note_parts else "",
                "columns": col_metas,
                "rows": rows_compact,
            }
        )
    if not datasets:
        return None
    return {
        "id": f"{slug}_csv_pivot",
        "type": "pivot",
        "title": "Interactive Report Dataset Explorer (Pivot Any CSV Column)",
        "datasets": datasets,
    }


def extract_tech_report_dynamic_charts(
    out_slug_dir: Path,
    slug: str,
    *,
    src_dir: Path | None = None,
) -> tuple[dict[str, dict[str, object]], dict[str, object] | None]:
    """Build static-consistent dynamic chart specs (incl. 3D views) + optional CSV Pivot Explorer."""
    charts: dict[str, dict[str, object]] = {}
    charts.update(_build_chrom_disp_specs(out_slug_dir))
    charts.update(_build_unmod_bias_specs(out_slug_dir))
    charts.update(_build_chromaticity_specs(out_slug_dir))
    charts.update(_build_framerate_specs(out_slug_dir))
    charts.update(_build_predictive_report_specs(out_slug_dir))
    charts.update(_build_dm64_3drm_specs(out_slug_dir, src_dir))
    charts.update(_build_wfspsf_hessian_specs(out_slug_dir))

    # Generic fallback ONLY for unknown future tech reports with exact <fig>.png <-> <fig>.csv stem match
    known_curated_slugs = {
        "chromatic_dispersion_report",
        "unmod_pyrwfs_bias_report",
        "chromaticity_report",
        "framerate_report",
        "predictive_control_report",
        "calib_2wfs1dm_report",
        "dm_dynamics_report",
        "dm_preshaper_demo",
        "dm64_dyn_rm_calib",
        "wfspsf_hessian_report",
    }
    if slug not in known_curated_slugs:
        for png in sorted(out_slug_dir.glob("*.png")):
            if png.name in charts:
                continue
            csv_cand = out_slug_dir / f"{png.stem}.csv"
            if not csv_cand.is_file():
                continue
            cols, rows = _read_csv_rows(csv_cand)
            if len(cols) < 2 or not rows:
                continue
            idxs = _downsample_indices(len(rows), 260)
            num_cols = [c for c in cols if sum(1 for i in idxs[:30] if _sf(rows[i].get(c)) is not None) > 0]
            if len(num_cols) >= 2:
                xcol = num_cols[0]
                ycols = num_cols[1:6]
                charts[png.name] = {
                    "id": png.stem,
                    "type": "line",
                    "x_label": xcol,
                    "y_label": ycols[0] if len(ycols) == 1 else "Value",
                    "x": _col_series(rows, idxs, xcol, digits=4),
                    "series": [{"name": yc, "y": _col_series(rows, idxs, yc, digits=4)} for yc in ycols],
                }

    pivot_spec = _build_csv_pivot_spec(out_slug_dir, slug)
    return charts, pivot_spec
