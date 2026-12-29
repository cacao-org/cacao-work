#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate all 9 publication-quality 220-DPI figures and 9 per-graph CSV data files."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .physics import BAND_BY_KEY, IPS_FPM_PRESETS, OPTIC_PRESETS, SPECTRAL_BANDS, TEL_DIAM_M


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.6,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.85,
            "grid.color": "#cbd5e1",
            "grid.alpha": 0.55,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


BAND_COLORS = {
    "VIS_600_800": "#2563eb",
    "VIS_800_900": "#0891b2",
    "VIS_600_900": "#4f46e5",
    "IR_900_2500": "#7c3aed",
    "I": "#0d9488",
    "J": "#d97706",
    "H": "#dc2626",
    "K": "#991b1b",
}

OPTIC_COLORS = {
    "ao188_hwp": "#64748b",
    "ao188_bs_scexao": "#2563eb",
    "ao188_bs_ircs": "#059669",
    "ao188_bs_ltao": "#dc2626",
    "ltao_pickoff_comp": "#d97706",
    "nirwfs_v2": "#7c3aed",
    "scexao_dm_window": "#94a3b8",
    "scexao_vis_ir_dichro": "#0891b2",
}


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


# =====================================================================
# FIGURE 1: INSTRUMENT-ONLY SPECTRAL DISPERSION, ZERNIKES & PUPIL SHEAR
# =====================================================================


def _make_fig1(out_dir: Path, manifest: dict[str, Any]) -> tuple[Path, Path]:
    lams_um = np.asarray(manifest["lams_full_um"], dtype=np.float64)
    lams_nm = lams_um * 1000.0
    inst = manifest["instrument_only"]
    cc = inst["component_curves"]
    tc = inst["train_curves"]

    # Export downloadable CSV for Fig 1
    csv_path = out_dir / "fig1_instrument_dispersion_and_aberrations.csv"
    fnames = [
        "lambda_nm",
        "default_vis_tx_mas",
        "default_ir_tx_mas",
        "default_vis_z4_nm_rms",
        "default_vis_z6_nm_rms",
        "default_vis_z8_nm_rms",
        "default_ir_pup_px_pct",
    ]
    for o in OPTIC_PRESETS:
        fnames.extend(
            [
                f"{o.key}_tx_mas",
                f"{o.key}_ty_mas",
                f"{o.key}_z4_nm_rms",
                f"{o.key}_z6_nm_rms",
                f"{o.key}_z8_nm_rms",
                f"{o.key}_px_pct",
            ]
        )
    rows: list[dict[str, Any]] = []
    for i, lnm in enumerate(lams_nm):
        row: dict[str, Any] = {
            "lambda_nm": f"{lnm:.1f}",
            "default_vis_tx_mas": f"{tc['default_scexao_vis']['tx_mas'][i]:.5f}",
            "default_ir_tx_mas": f"{tc['default_scexao_ir']['tx_mas'][i]:.5f}",
            "default_vis_z4_nm_rms": f"{tc['default_scexao_vis']['z4_nm_rms'][i]:.5f}",
            "default_vis_z6_nm_rms": f"{tc['default_scexao_vis']['z6_nm_rms'][i]:.5f}",
            "default_vis_z8_nm_rms": f"{tc['default_scexao_vis']['z8_nm_rms'][i]:.5f}",
            "default_ir_pup_px_pct": f"{tc['default_scexao_ir']['px_pct'][i]:.6f}",
        }
        for o in OPTIC_PRESETS:
            c = cc[o.key]
            row[f"{o.key}_tx_mas"] = f"{c['tx_mas'][i]:.5f}"
            row[f"{o.key}_ty_mas"] = f"{c['ty_mas'][i]:.5f}"
            row[f"{o.key}_z4_nm_rms"] = f"{c['z4_nm_rms'][i]:.5f}"
            row[f"{o.key}_z6_nm_rms"] = f"{c['z6_nm_rms'][i]:.5f}"
            row[f"{o.key}_z8_nm_rms"] = f"{c['z8_nm_rms'][i]:.5f}"
            row[f"{o.key}_px_pct"] = f"{c['px_pct'][i]:.6f}"
        rows.append(row)
    _write_csv(csv_path, fnames, rows)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), constrained_layout=True)

    # Shaded filter bands helper
    def _shade_bands(ax: plt.Axes) -> None:
        for bkey, col, lbl, ypos in (
            ("VIS_600_800", "#dbeafe", "VIS", 0.95),
            ("I", "#ccfbf1", "I", 0.87),
            ("J", "#fef3c7", "J", 0.95),
            ("H", "#fee2e2", "H", 0.95),
            ("K", "#fecaca", "K", 0.95),
        ):
            b = BAND_BY_KEY[bkey]
            ax.axvspan(b.lam_min_um * 1000, b.lam_max_um * 1000, color=col, alpha=0.35, zorder=0)
            ax.text(
                b.lam_cen_um * 1000,
                ypos,
                lbl,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7.3,
                fontweight="bold",
                color="#475569",
            )

    # (a) Lateral angular dispersion vs wavelength
    ax = axes[0, 0]
    _shade_bands(ax)
    ax.plot(
        lams_nm,
        tc["default_scexao_vis"]["tx_mas"],
        color="#0f172a",
        lw=2.5,
        label="Default SCExAO Total (BS_SCExAO + NIRWFS v2)",
        zorder=6,
    )
    for okey, lbl, ls, lw in (
        ("ao188_bs_scexao", "BS1 SCExAO (3 mm SiO2 @ 45 deg) [IN]", "-", 1.7),
        ("nirwfs_v2", "NIRWFS v2 (5 mm SiO2 @ 12 deg, f/-13.92) [IN]", "-", 1.7),
        ("ao188_bs_ircs", "BS1 IRCS (20.43 mm CaF2 + 0.197 deg w) [swap]", "--", 1.5),
        ("ao188_bs_ltao", "BS1 LTAO (20 mm SiO2 @ 45 deg) [swap]", "--", 1.5),
        ("ltao_pickoff_comp", "LTAO Pickoff + BaF2 Comp. (tx) [opt]", ":", 1.6),
    ):
        ax.plot(lams_nm, cc[okey]["tx_mas"], color=OPTIC_COLORS[okey], ls=ls, lw=lw, label=lbl)
    ax.axhline(0.0, color="#64748b", lw=0.7, ls=":")
    ax.axvline(1650.0, color="#64748b", lw=0.7, ls=":")
    ax.set_xlabel("Wavelength λ [nm]")
    ax.set_ylabel("Sky Angular Dispersion Δθx(λ) − Δθx(1650 nm) [mas]")
    ax.set_title("(a) Instrument-Only Lateral Chromatic Dispersion (Excluding ADC)")
    ax.set_xlim(580, 2530)
    ax.grid(True)
    ax.legend(loc="lower left", framealpha=0.92)

    # (b) 2D instrument-only dispersion loci (tx, ty)
    ax = axes[0, 1]
    ax.plot(
        tc["default_scexao_vis"]["tx_mas"],
        tc["default_scexao_vis"]["ty_mas"],
        color="#0f172a",
        lw=2.6,
        label="Default SCExAO (linear along +X, 83.6 mas)",
    )
    ax.plot(
        cc["ao188_bs_ircs"]["tx_mas"],
        cc["ao188_bs_ircs"]["ty_mas"],
        color=OPTIC_COLORS["ao188_bs_ircs"],
        lw=1.8,
        ls="--",
        label="BS1 IRCS (linear along +X, 92.8 mas)",
    )
    lx = np.asarray(cc["ltao_pickoff_comp"]["tx_mas"])
    ly = np.asarray(cc["ltao_pickoff_comp"]["ty_mas"])
    ax.plot(
        lx,
        ly,
        color=OPTIC_COLORS["ltao_pickoff_comp"],
        lw=2.2,
        label="LTAO Pickoff (SiO2 @ 0 deg) + BaF2 (@ 90 deg) — curved 2D!",
    )
    tot_lx = np.asarray(tc["with_ltao_pickoff_vis"]["tx_mas"])
    tot_ly = np.asarray(tc["with_ltao_pickoff_vis"]["ty_mas"])
    ax.plot(
        tot_lx,
        tot_ly,
        color="#be123c",
        lw=1.8,
        ls="-.",
        label="Default SCExAO + LTAO Pickoff/Comp.",
    )
    # Mark key wavelengths on LTAO curved locus
    for w_nm, dx_o, dy_o in ((600, -34, -4), (900, 8, -5), (1650, -22, 5), (2500, 6, 4)):
        idx = int(np.argmin(np.abs(lams_nm - w_nm)))
        ax.scatter([lx[idx]], [ly[idx]], color="#b45309", s=34, zorder=6)
        ax.annotate(
            f"{w_nm} nm",
            xy=(lx[idx], ly[idx]),
            xytext=(lx[idx] + dx_o, ly[idx] + dy_o),
            fontsize=7.4,
            color="#92400e",
            fontweight="bold",
        )
    ax.axhline(0.0, color="#94a3b8", lw=0.7)
    ax.axvline(0.0, color="#94a3b8", lw=0.7)
    ax.set_xlabel("Bench-X Dispersion Δθx [mas] (ref 1650 nm)")
    ax.set_ylabel("Bench-Y Dispersion Δθy [mas] (ref 1650 nm)")
    ax.set_title("(b) 2D Instrument Dispersion Locus: Linear Plates vs. Crossed SiO2+BaF2")
    ax.grid(True)
    ax.legend(loc="upper left", framealpha=0.92)

    # (c) Chromatic Zernike aberrations (Focus Z4, Astig Z6, Coma Z8)
    ax = axes[1, 0]
    _shade_bands(ax)
    ax.plot(
        lams_nm,
        tc["default_scexao_vis"]["z4_nm_rms"],
        color="#0f172a",
        lw=2.4,
        label="Default SCExAO Focus ΔZ4 [nm RMS]",
    )
    ax.plot(
        lams_nm,
        cc["ao188_bs_ltao"]["z4_nm_rms"],
        color="#dc2626",
        lw=1.7,
        ls="--",
        label="BS1 LTAO Focus ΔZ4 [nm RMS]",
    )
    ax.plot(
        lams_nm,
        cc["ao188_hwp"]["z4_nm_rms"],
        color="#64748b",
        lw=1.5,
        ls=":",
        label="AO188 HWP Focus ΔZ4 [nm RMS]",
    )
    ax.plot(
        lams_nm,
        cc["ao188_bs_ircs"]["z6_nm_rms"],
        color="#059669",
        lw=2.0,
        ls="-.",
        label="BS1 IRCS Astigmatism ΔZ6 [nm RMS] (0.197 deg wedge)",
    )
    ax.plot(
        lams_nm,
        np.asarray(cc["ao188_bs_ircs"]["z8_nm_rms"]) * 10.0,
        color="#0d9488",
        lw=1.4,
        ls=":",
        label="BS1 IRCS Coma ΔZ8 × 10 [nm RMS]",
    )
    ax.axhline(0.0, color="#64748b", lw=0.7, ls=":")
    ax.set_xlabel("Wavelength λ [nm]")
    ax.set_ylabel("Chromatic Zernike WFE [nm RMS] (ref 1650 nm)")
    ax.set_title("(c) Chromatic Focus (Z4), Astigmatism (Z6) & Coma (Z8) vs. Wavelength")
    ax.set_xlim(580, 2530)
    ax.grid(True)
    ax.legend(loc="lower left", framealpha=0.92)

    # (d) Chromatic Pupil Shear
    ax = axes[1, 1]
    _shade_bands(ax)
    px_dich = np.asarray(cc["scexao_vis_ir_dichro"]["px_pct"])
    px_ircs = np.asarray(cc["ao188_bs_ircs"]["px_pct"])
    # Highlight IR arm > 900 nm for dichroic (reflected < 940 nm)
    ir_mask = lams_nm >= 900.0
    vis_mask = lams_nm <= 940.0
    ax.plot(
        lams_nm[ir_mask],
        px_dich[ir_mask],
        color="#0891b2",
        lw=2.4,
        label="SCExAO VIS/IR Dichroic (7 mm SiO2 @ 45 deg, 18 mm coll., IR trans.)",
    )
    ax.plot(
        lams_nm[vis_mask],
        px_dich[vis_mask],
        color="#0891b2",
        lw=1.3,
        ls=":",
        alpha=0.65,
        label="VIS/IR Dichroic (if transmitted < 940 nm; reflected by default)",
    )
    ax.plot(
        lams_nm,
        px_ircs,
        color="#059669",
        lw=1.9,
        ls="--",
        label="BS1 IRCS Wedge Exit-Angle Shear (F#·Δθ, 0.197 deg CaF2)",
    )
    ax.axhline(0.0, color="#64748b", lw=0.7, ls=":")
    ax.set_xlabel("Wavelength λ [nm]")
    ax.set_ylabel("Lateral Chromatic Pupil Shift Δp(λ) [% D_pup]")
    ax.set_title("(d) Instrument-Only Pupil Chromatic Shear (Secondary Axis: mm on 7.95 m M1)")
    ax.set_xlim(580, 2530)
    ax.grid(True)
    ax.legend(loc="upper right", framealpha=0.92)
    ax2 = ax.twinx()
    y0, y1 = ax.get_ylim()
    ax2.set_ylim(y0 * 0.01 * TEL_DIAM_M * 1000.0, y1 * 0.01 * TEL_DIAM_M * 1000.0)
    ax2.set_ylabel("Projected Shift on 7.95 m Primary [mm]", color="#475569")
    ax2.tick_params(axis="y", colors="#475569")

    fig.suptitle(
        "Subaru AO188/AO3k + SCExAO Internal Transmissive Optics — Instrument-Only Chromaticity (No ADC)",
        fontsize=11.5,
        fontweight="bold",
    )
    png_path = out_dir / "fig1_instrument_dispersion_and_aberrations.png"
    fig.savefig(png_path)
    plt.close(fig)
    return png_path, csv_path


# =====================================================================
# FIGURE 2: INSTRUMENT-ONLY PER-BAND BUDGET ACROSS ALL 8 BANDS
# =====================================================================


def _make_fig2(out_dir: Path, manifest: dict[str, Any]) -> tuple[Path, Path]:
    inst = manifest["instrument_only"]
    tbb = inst["train_by_band"]
    cbb = inst["component_by_band"]
    bkeys = [b.key for b in SPECTRAL_BANDS]
    blbls = [b.short_label for b in SPECTRAL_BANDS]

    # Export comprehensive per-band instrument-only CSV
    csv_path = out_dir / "fig2_instrument_band_budget_summary.csv"
    fnames = [
        "entity_type",
        "entity_key",
        "entity_label",
        "band_key",
        "lam_min_um",
        "lam_max_um",
        "arm",
        "disp_pv_mas",
        "disp_rms_mas",
        "disp_pv_ld",
        "pup_shear_pv_pct",
        "pup_shear_pv_um_18mm",
        "pup_shear_pv_mm_7p95m",
        "focus_z4_pv_nm_rms",
        "focus_z4_std_nm_rms",
        "astig_pv_nm_rms",
        "coma_pv_nm_rms",
        "spher_pv_nm_rms",
        "total_wfe_std_nm_rms",
    ]
    rows: list[dict[str, Any]] = []
    for o in OPTIC_PRESETS:
        for b in SPECTRAL_BANDS:
            r = cbb[o.key][b.key]
            rows.append(
                {
                    "entity_type": "component",
                    "entity_key": o.key,
                    "entity_label": o.label,
                    "band_key": b.key,
                    "lam_min_um": f"{b.lam_min_um:.3f}",
                    "lam_max_um": f"{b.lam_max_um:.3f}",
                    "arm": b.arm,
                    **{k: f"{r[k]:.5f}" for k in fnames[7:]},
                }
            )
    for ckey, cinfo in inst["train_configs"].items():
        for b in SPECTRAL_BANDS:
            r = tbb[ckey][b.key]
            rows.append(
                {
                    "entity_type": "train",
                    "entity_key": ckey,
                    "entity_label": cinfo["short_label"],
                    "band_key": b.key,
                    "lam_min_um": f"{b.lam_min_um:.3f}",
                    "lam_max_um": f"{b.lam_max_um:.3f}",
                    "arm": b.arm,
                    **{k: f"{r[k]:.5f}" for k in fnames[7:]},
                }
            )
    _write_csv(csv_path, fnames, rows)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)
    x = np.arange(len(bkeys))
    cfgs = (
        ("default_scexao", "Default SCExAO", "#0f172a"),
        ("with_hwp", "+ AO188 HWP", "#64748b"),
        ("bs_ircs", "BS1 = IRCS (CaF2)", "#059669"),
        ("bs_ltao", "BS1 = LTAO (20 mm)", "#dc2626"),
        ("with_ltao_pickoff", "+ LTAO Pickoff/Comp", "#d97706"),
    )
    w = 0.16

    # (a) Lateral dispersion P-V [mas]
    ax = axes[0, 0]
    for ci, (ckey, clbl, col) in enumerate(cfgs):
        vals = [tbb[ckey][bk]["disp_pv_mas"] for bk in bkeys]
        ax.bar(x + (ci - 2) * w, vals, width=w, color=col, label=clbl, alpha=0.9)
    # Mark 1 lambda/D per band
    ld_vals = [BAND_BY_KEY[bk].ld_mas for bk in bkeys]
    ax.plot(x, ld_vals, color="#2563eb", marker="D", ms=5.5, lw=1.4, ls="--", label="1 λ/D (7.95 m)")
    ax.set_yscale("log")
    ax.set_ylim(2.0, 1400.0)
    ax.set_xticks(x)
    ax.set_xticklabels(blbls, rotation=24, ha="right")
    ax.set_ylabel("Instrument Dispersion P-V [mas]")
    ax.set_title("(a) Instrument-Only Lateral Chromatic Dispersion P-V (Log Scale)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", ncol=2, framealpha=0.94)

    # (b) Chromatic Focus Z4 [nm RMS]
    ax = axes[0, 1]
    for ci, (ckey, clbl, col) in enumerate(cfgs):
        vals = [tbb[ckey][bk]["focus_z4_pv_nm_rms"] for bk in bkeys]
        ax.bar(x + (ci - 2) * w, vals, width=w, color=col, label=clbl, alpha=0.9)
    ax.set_ylim(0.0, 50.0)
    ax.set_xticks(x)
    ax.set_xticklabels(blbls, rotation=24, ha="right")
    ax.set_ylabel("Chromatic Focus ΔZ4 P-V [nm RMS]")
    ax.set_title("(b) Instrument-Only Chromatic Defocus ΔZ4 Across Spectral Bands")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", ncol=2, framealpha=0.94)

    # (c) Chromatic Astigmatism & Coma [nm RMS]
    ax = axes[1, 0]
    w2 = 0.22
    for ci, (ckey, clbl, col, mcol) in enumerate(
        (
            ("default_scexao", "Default SCExAO Astig", "#0f172a", "#334155"),
            ("bs_ircs", "BS1 IRCS Astig (wedge)", "#059669", "#10b981"),
            ("bs_ltao", "BS1 LTAO Astig", "#dc2626", "#f87171"),
        )
    ):
        av = [max(1e-4, tbb[ckey][bk]["astig_pv_nm_rms"]) for bk in bkeys]
        cv = [max(1e-4, tbb[ckey][bk]["coma_pv_nm_rms"]) for bk in bkeys]
        ax.bar(x + (ci - 1) * w2, av, width=w2, color=col, alpha=0.88, label=clbl)
        ax.scatter(
            x + (ci - 1) * w2,
            cv,
            color="#ffffff",
            edgecolor=col,
            s=30,
            lw=1.3,
            zorder=5,
            label=f"{clbl.replace('Astig', 'Coma')} (○)",
        )
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 30.0)
    ax.set_xticks(x)
    ax.set_xticklabels(blbls, rotation=24, ha="right")
    ax.set_ylabel("Chromatic Astig (bars) & Coma (○) [nm RMS]")
    ax.set_title("(c) Chromatic Astigmatism (Z6/Z5) & Coma (Z8/Z7) Across Spectral Bands")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.92)

    # (d) Pupil Chromatic Shear [% D_pup]
    ax = axes[1, 1]
    w3 = 0.26
    vals_def = [tbb["default_scexao"][bk]["pup_shear_pv_pct"] for bk in bkeys]
    vals_ircs = [tbb["bs_ircs"][bk]["pup_shear_pv_pct"] for bk in bkeys]
    vals_dich_all = [cbb["scexao_vis_ir_dichro"][bk]["pup_shear_pv_pct"] for bk in bkeys]
    ax.bar(
        x - w3,
        vals_def,
        width=w3,
        color="#0891b2",
        label="Default SCExAO (IR trans. dichroic; VIS=0)",
    )
    ax.bar(
        x,
        vals_ircs,
        width=w3,
        color="#059669",
        label="BS1 IRCS Swap (wedge shear + IR dichroic)",
    )
    ax.bar(
        x + w3,
        vals_dich_all,
        width=w3,
        color="#94a3b8",
        alpha=0.55,
        hatch="//",
        edgecolor="#475569",
        label="Dichroic Substrate Alone (if VIS transmitted)",
    )
    ax.set_ylim(0.0, 0.42)
    ax.set_xticks(x)
    ax.set_xticklabels(blbls, rotation=24, ha="right")
    ax.set_ylabel("Pupil Chromatic Shear P-V [% D_pup]")
    ax.set_title("(d) Instrument-Only Lateral Pupil Chromatic Shear by Band")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", framealpha=0.94)
    ax2 = ax.twinx()
    y0, y1 = ax.get_ylim()
    ax2.set_ylim(y0 * 0.01 * TEL_DIAM_M * 1000.0, y1 * 0.01 * TEL_DIAM_M * 1000.0)
    ax2.set_ylabel("Projected Shift on 7.95 m Primary [mm]", color="#475569")
    ax2.tick_params(axis="y", colors="#475569")

    fig.suptitle(
        "Instrument-Only Chromatic Budget Across All 8 Spectral Bands (Excluding ADC)",
        fontsize=11.5,
        fontweight="bold",
    )
    png_path = out_dir / "fig2_instrument_band_budget_summary.png"
    fig.savefig(png_path)
    plt.close(fig)
    return png_path, csv_path


# =====================================================================
# FIGURES 3 & 4: 2D FOCAL-PLANE DISPERSION CURVES (Delta_el(lam), Delta_az(lam))
# =====================================================================


def _make_trajectory_figure(
    out_dir: Path,
    manifest: dict[str, Any],
    band_keys: tuple[str, ...],
    png_name: str,
    csv_name: str,
    suptitle: str,
) -> tuple[Path, Path]:
    perf = manifest["adc_performance"]

    # Export full trajectory CSV for all 4 bands in this figure
    csv_path = out_dir / csv_name
    fnames = [
        "band_key",
        "el_deg",
        "phi_deg",
        "lambda_nm",
        "pre_el_mas",
        "pre_az_mas",
        "def_el_mas",
        "def_az_mas",
        "opt_el_mas",
        "opt_az_mas",
        "def_psi_deg",
        "opt_psi_deg",
        "opt_pa_deg",
    ]
    rows: list[dict[str, Any]] = []
    for bk in band_keys:
        lams_nm = np.asarray(perf[bk]["lams_um"], dtype=np.float64) * 1000.0
        for tkey, td in perf[bk]["trajectories"].items():
            for i, lnm in enumerate(lams_nm):
                rows.append(
                    {
                        "band_key": bk,
                        "el_deg": f"{td['el_deg']:.1f}",
                        "phi_deg": f"{td['phi_deg']:.1f}",
                        "lambda_nm": f"{lnm:.2f}",
                        "pre_el_mas": f"{td['pre_el_mas'][i]:.5f}",
                        "pre_az_mas": f"{td['pre_az_mas'][i]:.5f}",
                        "def_el_mas": f"{td['def_el_mas'][i]:.5f}",
                        "def_az_mas": f"{td['def_az_mas'][i]:.5f}",
                        "opt_el_mas": f"{td['opt_el_mas'][i]:.5f}",
                        "opt_az_mas": f"{td['opt_az_mas'][i]:.5f}",
                        "def_psi_deg": f"{td['def_psi_deg']:.4f}",
                        "opt_psi_deg": f"{td['opt_psi_deg']:.4f}",
                        "opt_pa_deg": f"{td['opt_pa_deg']:.4f}",
                    }
                )
    _write_csv(csv_path, fnames, rows)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), constrained_layout=True)
    case_styles = (
        ("el90_phi90", "el=90° (Zenith)", "#64748b"),
        ("el45_phi90", "el=45°, φ=90°", "#2563eb"),
        ("el30_phi90", "el=30°, φ=90°", "#d97706"),
        ("el30_phi180", "el=30°, φ=180°", "#dc2626"),
    )

    th_circ = np.linspace(0.0, 2.0 * math.pi, 160)
    for ax, bk in zip(axes.ravel(), band_keys):
        b = BAND_BY_KEY[bk]
        trs = perf[bk]["trajectories"]
        max_curve = 2.0
        for tkey, _, _ in case_styles:
            td = trs[tkey]
            for arr_k in ("def_el_mas", "def_az_mas", "opt_el_mas", "opt_az_mas"):
                max_curve = max(max_curve, float(np.max(np.abs(td[arr_k]))))

        # Draw 0.5 lambda/D (zoomed narrow IR bands) or 1.0 lambda/D Airy reference circle
        use_half_ld = max_curve < 0.36 * b.ld_mas
        r_ref = (0.25 if use_half_ld else 0.5) * b.ld_mas
        circ_lbl = f"0.5 λ/D diam ({0.5 * b.ld_mas:.1f} mas)" if use_half_ld else f"1 λ/D diam ({b.ld_mas:.1f} mas)"
        ax.plot(
            r_ref * np.cos(th_circ),
            r_ref * np.sin(th_circ),
            color="#94a3b8",
            lw=1.0,
            ls=":",
        )
        ax.text(
            0.0,
            -r_ref * 1.03,
            circ_lbl,
            ha="center",
            va="top",
            fontsize=6.9,
            color="#64748b",
            fontstyle="italic",
        )
        max_ext = max(r_ref * 1.18, max_curve)

        for tkey, clbl, col in case_styles:
            td = trs[tkey]
            de = np.asarray(td["def_el_mas"])
            da = np.asarray(td["def_az_mas"])
            oe = np.asarray(td["opt_el_mas"])
            oa = np.asarray(td["opt_az_mas"])
            ax.plot(da, de, color=col, ls="--", lw=1.6, alpha=0.82)
            ax.scatter([da[0]], [de[0]], color=col, marker="o", s=24, alpha=0.82, zorder=5)
            ax.scatter([da[-1]], [de[-1]], color=col, marker="s", s=22, alpha=0.82, zorder=5)
            ax.plot(oa, oe, color=col, ls="-", lw=2.4, zorder=6)
            ax.scatter([oa[0]], [oe[0]], color=col, marker="o", s=34, edgecolor="white", lw=0.6, zorder=7)

        lim = max_ext * 1.24
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.axhline(0.0, color="#cbd5e1", lw=0.7)
        ax.axvline(0.0, color="#cbd5e1", lw=0.7)
        ax.set_xlabel("Cross-Elevation / Azimuth Residual ΔAz(λ) [mas]")
        ax.set_ylabel("Elevation Residual ΔEl(λ) [mas]")
        ax.set_title(f"{b.label}  (λ/D = {b.ld_mas:.1f} mas)")
        ax.grid(True)

        # Compact metric box placed in empty quadrant (upper right for VIS/I/J/H, upper left for IR/K)
        t90 = trs["el90_phi90"]
        t45 = trs["el45_phi90"]
        t30 = trs["el30_phi90"]
        t20 = trs["el20_phi90"]
        info = (
            "P-V [mas] Default → Band-Opt:\n"
            f"  90° (zen): {t90['def_pv_mas']:.2f} → {t90['opt_pv_mas']:.2f}\n"
            f"  45°, φ90:  {t45['def_pv_mas']:.2f} → {t45['opt_pv_mas']:.2f}\n"
            f"  30°, φ90:  {t30['def_pv_mas']:.2f} → {t30['opt_pv_mas']:.2f}\n"
            f"  20°, φ90:  {t20['def_pv_mas']:.1f} → {t20['opt_pv_mas']:.1f}"
        )
        box_right = bk not in ("IR_900_2500", "K")
        ax.text(
            0.98 if box_right else 0.02,
            0.98,
            info,
            transform=ax.transAxes,
            va="top",
            ha="right" if box_right else "left",
            fontsize=7.2,
            family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.94),
        )

    handles = [
        Line2D([0], [0], color="#334155", lw=1.7, ls="--", label="Default ADC ('whole' LUT, atm-only)"),
        Line2D([0], [0], color="#334155", lw=2.4, ls="-", label="Band-Optimized 2D ADC (atm + inst)"),
        Line2D([0], [0], color="#94a3b8", lw=1.0, ls=":", label="1 λ/D Airy circle"),
        Line2D([0], [0], color="#64748b", lw=2.0, label="el=90° (Zenith)"),
        Line2D([0], [0], color="#2563eb", lw=2.0, label="el=45°, φ=90°"),
        Line2D([0], [0], color="#d97706", lw=2.0, label="el=30°, φ=90°"),
        Line2D([0], [0], color="#dc2626", lw=2.0, label="el=30°, φ=180°"),
        Line2D([0], [0], color="#334155", marker="o", ls="None", ms=5, label="Blue edge (λ_min)"),
        Line2D([0], [0], color="#334155", marker="s", ls="None", ms=5, label="Red edge (λ_max)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.055), framealpha=0.95)
    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold")
    png_path = out_dir / png_name
    fig.savefig(png_path)
    plt.close(fig)
    return png_path, csv_path


# =====================================================================
# FIGURES 5 & 6: 2D (ELEVATION, AZIMUTH) POLAR SKY DISPERSION MAPS
# =====================================================================


def _label_polar_contours(
    ax: plt.Axes,
    cs: Any,
    fmt_fn: Any,
    target_theta_rad: float = math.pi * 0.25,
) -> None:
    """Place crisp upright contour-level pills on polar axes (avoids Matplotlib polar clabel bug)."""
    for lvl, segs in zip(cs.levels, cs.allsegs):
        if not segs:
            continue
        seg = max(segs, key=lambda s: len(s))
        if len(seg) < 4:
            continue
        th = seg[:, 0]
        rr = seg[:, 1]
        # Prefer interior points near target_theta_rad away from r-ticks at 135 deg
        ang_diff = np.abs(np.arctan2(np.sin(th - target_theta_rad), np.cos(th - target_theta_rad)))
        mask = (rr > 7.0) & (rr < 66.0)
        if np.any(mask):
            cand_idx = np.where(mask)[0]
            best = cand_idx[int(np.argmin(ang_diff[cand_idx]))]
        else:
            best = int(np.argmin(ang_diff))
        ax.text(
            float(th[best]),
            float(rr[best]),
            fmt_fn(float(lvl)),
            fontsize=6.3,
            color="#ffffff",
            fontweight="bold",
            ha="center",
            va="center",
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#0f172a", edgecolor="none", alpha=0.68),
        )


def _make_polar_maps_figure(
    out_dir: Path,
    manifest: dict[str, Any],
    band_keys: tuple[str, ...],
    png_name: str,
    csv_name: str,
    suptitle: str,
) -> tuple[Path, Path]:
    el_map = np.asarray(manifest["grids"]["el_map_deg"], dtype=np.float64)
    az_map = np.asarray(manifest["grids"]["az_map_deg"], dtype=np.float64)
    def_psi_map = np.asarray(manifest["grids"]["def_psi_map_deg"], dtype=np.float64)
    perf = manifest["adc_performance"]

    # Export full 2D (el, az) CSV
    csv_path = out_dir / csv_name
    fnames = [
        "band_key",
        "el_deg",
        "zenith_deg",
        "az_phi_deg",
        "pre_pv_mas",
        "def_pv_mas",
        "def_rms_mas",
        "opt_pv_mas",
        "opt_rms_mas",
        "gain_pv",
        "def_psi_deg",
        "opt_psi_deg",
        "opt_pa_deg",
        "opt_saturated",
        "def_pup_pv_pct",
        "opt_pup_pv_pct",
    ]
    rows: list[dict[str, Any]] = []
    for bk in band_keys:
        m2 = perf[bk]["map_2d"]
        for ie, el_v in enumerate(el_map):
            for ia, az_v in enumerate(az_map):
                dpv = m2["def_pv_mas"][ie][ia]
                opv = m2["opt_pv_mas"][ie][ia]
                gain = dpv / max(opv, 1.0e-6)
                rows.append(
                    {
                        "band_key": bk,
                        "el_deg": f"{el_v:.1f}",
                        "zenith_deg": f"{90.0 - el_v:.1f}",
                        "az_phi_deg": f"{az_v:.1f}",
                        "pre_pv_mas": f"{m2['pre_pv_mas'][ie][ia]:.4f}",
                        "def_pv_mas": f"{dpv:.4f}",
                        "def_rms_mas": f"{m2['def_rms_mas'][ie][ia]:.4f}",
                        "opt_pv_mas": f"{opv:.4f}",
                        "opt_rms_mas": f"{m2['opt_rms_mas'][ie][ia]:.4f}",
                        "gain_pv": f"{gain:.3f}",
                        "def_psi_deg": f"{def_psi_map[ie]:.3f}",
                        "opt_psi_deg": f"{m2['opt_psi_deg'][ie][ia]:.3f}",
                        "opt_pa_deg": f"{m2['opt_pa_deg'][ie][ia]:.3f}",
                        "opt_saturated": int(m2["opt_saturated"][ie][ia]),
                        "def_pup_pv_pct": f"{m2['def_pup_pv_pct'][ie][ia]:.5f}",
                        "opt_pup_pv_pct": f"{m2['opt_pup_pv_pct'][ie][ia]:.5f}",
                    }
                )
    _write_csv(csv_path, fnames, rows)

    # Polar sky maps: radius = zenith distance z = 90 - el [0..70 deg], angle = azimuth phi [0..360]
    z_map = 90.0 - el_map  # (NE,)
    az_rad = np.deg2rad(az_map)  # (NA,)
    th_grid, r_grid = np.meshgrid(az_rad, z_map)  # (NE, NA)

    fig, axes = plt.subplots(
        len(band_keys),
        3,
        figsize=(13.0, 3.65 * len(band_keys)),
        subplot_kw={"projection": "polar"},
        constrained_layout=True,
    )

    for row_i, bk in enumerate(band_keys):
        b = BAND_BY_KEY[bk]
        m2 = perf[bk]["map_2d"]
        dpv = np.maximum(0.05, np.asarray(m2["def_pv_mas"], dtype=np.float64))
        opv = np.maximum(0.05, np.asarray(m2["opt_pv_mas"], dtype=np.float64))
        sat = np.asarray(m2["opt_saturated"], dtype=np.float64)
        gain = np.clip(dpv / np.maximum(opv, 0.05), 1.0, 80.0)

        vmax = float(max(np.max(dpv), np.max(opv)))
        vmin = max(0.05, float(min(np.min(opv), 0.25)))
        norm_disp = LogNorm(vmin=vmin, vmax=vmax)

        panels = (
            (dpv, norm_disp, "magma_r", f"{b.short_label} — Default ADC\nP-V [mas]"),
            (opv, norm_disp, "magma_r", f"{b.short_label} — Band-Optimized\nP-V [mas]"),
            (gain, LogNorm(vmin=1.0, vmax=60.0), "viridis", f"{b.short_label} — Gain Factor\n(Def / Opt)"),
        )
        for col_i, (arr, norm, cmap, title) in enumerate(panels):
            ax = axes[row_i, col_i]
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            pcm = ax.pcolormesh(th_grid, r_grid, arr, norm=norm, cmap=cmap, shading="auto")
            # Overlay contour lines (spaced levels so pills never crowd near the rim)
            if col_i < 2:
                raw_lvls = (1.0, 5.0, 20.0, 100.0) if vmax > 80.0 else (1.0, 5.0, 10.0, 20.0)
                c_levels = [lvl for lvl in raw_lvls if vmin < lvl < vmax]
                if c_levels:
                    cs = ax.contour(
                        th_grid, r_grid, arr, levels=c_levels, colors="#ffffff", linewidths=0.75, alpha=0.88
                    )
                    _label_polar_contours(ax, cs, lambda v: f"{v:g}")
            else:
                g_levels = [
                    lvl for lvl in (2.0, 5.0, 10.0, 25.0) if float(np.min(arr)) < lvl < float(np.max(arr))
                ]
                if g_levels:
                    cs = ax.contour(
                        th_grid, r_grid, arr, levels=g_levels, colors="#ffffff", linewidths=0.75, alpha=0.88
                    )
                    _label_polar_contours(ax, cs, lambda v: f"{v:g}×", target_theta_rad=-math.pi * 0.25)
            # Mark ADC saturation boundary (psi = 90 deg) on Opt & Gain panels
            if col_i >= 1 and np.any(sat > 0.5) and np.any(sat < 0.5):
                ax.contour(th_grid, r_grid, sat, levels=[0.5], colors="#22d3ee", linewidths=1.6, linestyles="--")

            ax.set_ylim(0.0, 70.0)
            ax.set_yticks([20, 45, 60, 70])
            ax.set_yticklabels(["70°", "45°", "30°", "20°"], fontsize=6.8, color="#0f172a", fontweight="bold")
            for t in ax.get_yticklabels():
                t.set_bbox(dict(boxstyle="round,pad=0.10", facecolor="#ffffff", edgecolor="none", alpha=0.72))
            ax.set_rlabel_position(135)
            ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
            ax.set_xticklabels(["φ=0°\n(Aligned)", "90°", "180°\n(Anti)", "270°"], fontsize=7.2)
            ax.set_title(title, pad=10.0, fontsize=9.2)
            cb = fig.colorbar(pcm, ax=ax, shrink=0.76, pad=0.10)
            cb.ax.tick_params(labelsize=7.2)

    fig.suptitle(
        suptitle + "\n(Radial rings = Elevation 90° zenith at center → 20° outer edge; cyan dashed = Band-Opt ADC saturation ψ=90°)",
        fontsize=10.8,
        fontweight="bold",
    )
    png_path = out_dir / png_name
    fig.savefig(png_path)
    plt.close(fig)
    return png_path, csv_path


# =====================================================================
# FIGURE 7: ELEVATION CURVES (90 -> 20 deg) ACROSS AZIMUTHS — ALL 8 BANDS
# =====================================================================


def _make_fig7(out_dir: Path, manifest: dict[str, Any]) -> tuple[Path, Path]:
    el_curve = np.asarray(manifest["grids"]["el_curve_deg"], dtype=np.float64)
    az_slices = np.asarray(manifest["grids"]["az_slices_deg"], dtype=np.float64)
    perf = manifest["adc_performance"]

    csv_path = out_dir / "fig7_elevation_azimuth_curves_all_bands.csv"
    fnames = [
        "band_key",
        "el_deg",
        "zenith_deg",
        "az_phi_deg",
        "pre_pv_mas",
        "def_pv_mas",
        "def_rms_mas",
        "opt_pv_mas",
        "opt_rms_mas",
        "atm_only_opt_pv_mas",
        "def_psi_deg",
        "opt_psi_deg",
        "opt_pa_deg",
        "def_pup_pv_pct",
        "opt_pup_pv_pct",
    ]
    rows: list[dict[str, Any]] = []
    for b in SPECTRAL_BANDS:
        ce = perf[b.key]["curves_el"]
        for ie, el_v in enumerate(el_curve):
            for ia, az_v in enumerate(az_slices):
                rows.append(
                    {
                        "band_key": b.key,
                        "el_deg": f"{el_v:.1f}",
                        "zenith_deg": f"{90.0 - el_v:.1f}",
                        "az_phi_deg": f"{az_v:.1f}",
                        "pre_pv_mas": f"{ce['pre_pv_mas'][ie][ia]:.4f}",
                        "def_pv_mas": f"{ce['def_pv_mas'][ie][ia]:.4f}",
                        "def_rms_mas": f"{ce['def_rms_mas'][ie][ia]:.4f}",
                        "opt_pv_mas": f"{ce['opt_pv_mas'][ie][ia]:.4f}",
                        "opt_rms_mas": f"{ce['opt_rms_mas'][ie][ia]:.4f}",
                        "atm_only_opt_pv_mas": f"{ce['atm_only_opt_pv_mas'][ie][ia]:.4f}",
                        "def_psi_deg": f"{ce['def_psi_deg'][ie]:.3f}",
                        "opt_psi_deg": f"{ce['opt_psi_deg'][ie][ia]:.3f}",
                        "opt_pa_deg": f"{ce['opt_pa_deg'][ie][ia]:.3f}",
                        "def_pup_pv_pct": f"{ce['def_pup_pv_pct'][ie][ia]:.5f}",
                        "opt_pup_pv_pct": f"{ce['opt_pup_pv_pct'][ie][ia]:.5f}",
                    }
                )
    _write_csv(csv_path, fnames, rows)

    fig, axes = plt.subplots(2, 4, figsize=(15.0, 8.2), constrained_layout=True)
    phi_styles = (
        (0, "φ=0° (Aligned)", "#dc2626"),
        (2, "φ=90° (Orthog.)", "#2563eb"),
        (4, "φ=180° (Anti)", "#059669"),
    )

    for ax, b in zip(axes.ravel(), SPECTRAL_BANDS):
        ce = perf[b.key]["curves_el"]
        pre_0 = np.asarray(ce["pre_pv_mas"])[:, 0]
        ax.plot(el_curve, pre_0, color="#94a3b8", lw=1.1, ls=":", label="Pre-ADC (φ=0°)")
        for si, slbl, col in phi_styles:
            dpv = np.asarray(ce["def_pv_mas"])[:, si]
            opv = np.asarray(ce["opt_pv_mas"])[:, si]
            ax.plot(el_curve, dpv, color=col, lw=1.4, ls="--", alpha=0.80)
            ax.plot(el_curve, opv, color=col, lw=2.1, ls="-")
        ax.axhline(b.ld_mas, color="#334155", lw=0.85, ls="-.", alpha=0.7)
        ax.axhline(0.1 * b.ld_mas, color="#64748b", lw=0.7, ls=":", alpha=0.6)
        ax.text(88.5, b.ld_mas * 1.09, "1 λ/D", fontsize=6.8, color="#334155", ha="left")
        ax.text(88.5, 0.1 * b.ld_mas * 1.10, "0.1 λ/D", fontsize=6.5, color="#64748b", ha="left")

        ax.set_yscale("log")
        ax.set_xlim(90.0, 20.0)  # Zenith on left -> 20 deg elevation on right
        ax.set_ylim(0.03, max(450.0, float(np.max(pre_0)) * 1.25))
        ax.set_title(f"{b.short_label} ({b.arm.upper()})", fontsize=9.6)
        ax.set_xlabel("Elevation [deg]")
        ax.grid(True, which="both", alpha=0.4)
    axes[0, 0].set_ylabel("Residual Dispersion P-V [mas]")
    axes[1, 0].set_ylabel("Residual Dispersion P-V [mas]")

    handles = [
        Line2D([0], [0], color="#94a3b8", lw=1.3, ls=":", label="Pre-ADC (atm + inst, φ=0°)"),
        Line2D([0], [0], color="#334155", lw=1.5, ls="--", label="Default ADC ('whole' LUT, atm-only)"),
        Line2D([0], [0], color="#334155", lw=2.2, ls="-", label="Band-Optimized 2D ADC (atm + inst)"),
        Line2D([0], [0], color="#dc2626", lw=2.0, label="φ = 0° (Aligned)"),
        Line2D([0], [0], color="#2563eb", lw=2.0, label="φ = 90° (Orthogonal)"),
        Line2D([0], [0], color="#059669", lw=2.0, label="φ = 180° (Anti-aligned)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), framealpha=0.95)
    fig.suptitle(
        "Residual Chromatic Dispersion vs. Elevation (Zenith 90° → 20°) Across Azimuths — All 8 Spectral Bands",
        fontsize=11.5,
        fontweight="bold",
    )
    png_path = out_dir / "fig7_elevation_azimuth_curves_all_bands.png"
    fig.savefig(png_path)
    plt.close(fig)
    return png_path, csv_path


# =====================================================================
# FIGURE 8: ADC ANGLES (psi, PA), PUPIL SHEAR, WFE STACK & HARDWARE SWAPS
# =====================================================================


def _make_fig8(out_dir: Path, manifest: dict[str, Any]) -> tuple[Path, Path]:
    el_curve = np.asarray(manifest["grids"]["el_curve_deg"], dtype=np.float64)
    swap_els = np.asarray(manifest["grids"]["swap_els_deg"], dtype=np.float64)
    perf = manifest["adc_performance"]
    swaps = manifest["hardware_swaps"]

    csv_path = out_dir / "fig8_adc_angles_pupil_shear_and_configs.csv"
    fnames = [
        "section",
        "band_key",
        "config_key",
        "el_deg",
        "az_phi_deg",
        "def_psi_deg",
        "opt_psi_deg",
        "opt_pa_deg",
        "def_pv_mas",
        "opt_pv_mas",
        "def_pup_pv_pct",
        "opt_pup_pv_pct",
        "adc_pup_opt_pv_pct",
    ]
    rows: list[dict[str, Any]] = []
    for b in SPECTRAL_BANDS:
        ce = perf[b.key]["curves_el"]
        for ie, el_v in enumerate(el_curve):
            for si, phi_v in ((0, 0.0), (2, 90.0), (4, 180.0)):
                rows.append(
                    {
                        "section": "adc_angles_and_pupil",
                        "band_key": b.key,
                        "config_key": "default_scexao",
                        "el_deg": f"{el_v:.1f}",
                        "az_phi_deg": f"{phi_v:.1f}",
                        "def_psi_deg": f"{ce['def_psi_deg'][ie]:.3f}",
                        "opt_psi_deg": f"{ce['opt_psi_deg'][ie][si]:.3f}",
                        "opt_pa_deg": f"{ce['opt_pa_deg'][ie][si]:.3f}",
                        "def_pv_mas": f"{ce['def_pv_mas'][ie][si]:.4f}",
                        "opt_pv_mas": f"{ce['opt_pv_mas'][ie][si]:.4f}",
                        "def_pup_pv_pct": f"{ce['def_pup_pv_pct'][ie][si]:.5f}",
                        "opt_pup_pv_pct": f"{ce['opt_pup_pv_pct'][ie][si]:.5f}",
                        "adc_pup_opt_pv_pct": f"{ce['adc_pup_opt_pv_pct'][ie][si]:.5f}",
                    }
                )
    for ckey in ("default_scexao", "with_hwp", "bs_ircs", "bs_ltao", "with_ltao_pickoff"):
        for bkey in ("VIS_600_900", "IR_900_2500", "H", "K"):
            sw = swaps[ckey][bkey]
            for ie, el_v in enumerate(swap_els):
                for si, phi_v in ((0, 0.0), (1, 90.0), (2, 180.0)):
                    rows.append(
                        {
                            "section": "hardware_swap",
                            "band_key": bkey,
                            "config_key": ckey,
                            "el_deg": f"{el_v:.1f}",
                            "az_phi_deg": f"{phi_v:.1f}",
                            "def_psi_deg": "",
                            "opt_psi_deg": f"{sw['opt_psi_deg'][ie][si]:.3f}",
                            "opt_pa_deg": f"{sw['opt_pa_deg'][ie][si]:.3f}",
                            "def_pv_mas": f"{sw['def_pv_mas'][ie][si]:.4f}",
                            "opt_pv_mas": f"{sw['opt_pv_mas'][ie][si]:.4f}",
                            "def_pup_pv_pct": "",
                            "opt_pup_pv_pct": "",
                            "adc_pup_opt_pv_pct": "",
                        }
                    )
    _write_csv(csv_path, fnames, rows)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), constrained_layout=True)

    # (a) Optimal ADC dispersion angle psi vs elevation (phi=90 deg orthogonal + Default LUT)
    ax = axes[0, 0]
    def_psi = np.asarray(manifest["grids"]["def_psi_curve_deg"], dtype=np.float64)
    ax.plot(el_curve, def_psi, color="#0f172a", lw=2.5, ls="--", label="Default LUT ('whole', atm-only)")
    for bk in ("VIS_600_800", "VIS_800_900", "IR_900_2500", "J", "H", "K"):
        b = BAND_BY_KEY[bk]
        psi_90 = np.asarray(perf[bk]["curves_el"]["opt_psi_deg"])[:, 2]
        ax.plot(el_curve, psi_90, color=BAND_COLORS[bk], lw=1.9, label=f"{b.short_label} (φ=90°)")
    # Also show H-band azimuth envelope (phi=0 vs phi=180)
    h_psi0 = np.asarray(perf["H"]["curves_el"]["opt_psi_deg"])[:, 0]
    h_psi180 = np.asarray(perf["H"]["curves_el"]["opt_psi_deg"])[:, 4]
    ax.fill_between(el_curve, h_psi180, h_psi0, color="#dc2626", alpha=0.14, label="H-band φ∈[0°,180°] envelope")
    ax.axhline(90.0, color="#991b1b", lw=0.9, ls=":")
    ax.set_xlim(90.0, 20.0)
    ax.set_ylim(-2.0, 96.0)
    ax.set_xlabel("Elevation [deg]")
    ax.set_ylabel("ADC Differential Angle ψ [deg]")
    ax.set_title("(a) Default vs. Band-Optimized ADC Angle ψ(el) & Saturation Limit")
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2, fontsize=7.1, framealpha=0.92)

    # (b) Band-Optimized ADC Position Angle Steering |PA_adc| at phi=90 deg
    ax = axes[0, 1]
    for bk in ("VIS_600_800", "VIS_600_900", "IR_900_2500", "J", "H", "K"):
        b = BAND_BY_KEY[bk]
        pa_90 = np.abs(np.asarray(perf[bk]["curves_el"]["opt_pa_deg"])[:, 2])
        ax.plot(el_curve, pa_90, color=BAND_COLORS[bk], lw=2.0, label=b.short_label)
    ax.axhline(0.0, color="#0f172a", lw=1.5, ls="--", label="Default LUT (PA = 0°, atm-only)")
    ax.set_xlim(90.0, 20.0)
    ax.set_ylim(-3.0, 95.0)
    ax.set_xlabel("Elevation [deg]")
    ax.set_ylabel("|ADC PA Steering Offset ΔPA_adc| [deg] (at φ=90°)")
    ax.set_title("(b) 2D ADC Azimuth Steering Toward Instrument Axis (φ = 90°)")
    ax.grid(True)
    ax.legend(loc="upper right", ncol=2, framealpha=0.92)

    # (c) Total Chromatic Pupil Shear (Instrument Dichroic + Exact Thick-Prism ADC)
    ax = axes[1, 0]
    for bk, ls in (("IR_900_2500", "-"), ("K", "-"), ("H", "-"), ("J", "-"), ("VIS_600_900", "--"), ("VIS_600_800", ":")):
        b = BAND_BY_KEY[bk]
        p_opt = np.asarray(perf[bk]["curves_el"]["opt_pup_pv_pct"])[:, 0]
        p_def = np.asarray(perf[bk]["curves_el"]["def_pup_pv_pct"])[:, 0]
        ax.plot(el_curve, p_opt, color=BAND_COLORS[bk], lw=2.0, ls=ls, label=f"{b.short_label} (Band-Opt)")
        if bk in ("IR_900_2500", "VIS_600_900"):
            ax.plot(el_curve, p_def, color=BAND_COLORS[bk], lw=1.2, ls="-.", alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlim(90.0, 20.0)
    ax.set_ylim(2e-4, 0.6)
    ax.set_xlabel("Elevation [deg]")
    ax.set_ylabel("Total Pupil Chromatic Shear P-V [% D_pup]")
    ax.set_title("(c) Total Pupil Chromatic Shear (Dichroic + Thick-Prism ADC, φ=0°)")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(loc="lower right", ncol=2, fontsize=7.2, framealpha=0.92)
    ax2 = ax.twinx()
    ax2.set_yscale("log")
    y0, y1 = ax.get_ylim()
    ax2.set_ylim(y0 * 0.01 * TEL_DIAM_M * 1000.0, y1 * 0.01 * TEL_DIAM_M * 1000.0)
    ax2.set_ylabel("Projected Shift on 7.95 m Primary [mm]", color="#475569")
    ax2.tick_params(axis="y", colors="#475569")

    # (d) Hardware-swap trade: H-band & K-band residual dispersion (Default vs Band-Opt, phi=90 deg)
    ax = axes[1, 1]
    swap_styles = (
        ("default_scexao", "BS_SCExAO (3 mm SiO2)", "#0f172a"),
        ("bs_ircs", "BS_IRCS (20.43 mm CaF2)", "#059669"),
        ("bs_ltao", "BS_LTAO (20 mm SiO2)", "#dc2626"),
        ("with_ltao_pickoff", "+ LTAO Pickoff/Comp", "#d97706"),
    )
    for ckey, clbl, col in swap_styles:
        h_def = np.asarray(swaps[ckey]["H"]["def_pv_mas"])[:, 1]
        h_opt = np.asarray(swaps[ckey]["H"]["opt_pv_mas"])[:, 1]
        ax.plot(swap_els, h_def, color=col, lw=1.4, ls="--", alpha=0.75)
        ax.plot(swap_els, h_opt, color=col, lw=2.2, ls="-", label=f"{clbl} (Opt / --Def)")
    ax.axhline(BAND_BY_KEY["H"].ld_mas, color="#334155", lw=0.85, ls="-.", alpha=0.75)
    ax.text(
        88.5,
        BAND_BY_KEY["H"].ld_mas * 0.93,
        "1 λ/D (H)",
        fontsize=7.2,
        color="#334155",
        va="top",
        fontweight="bold",
    )
    ax.set_yscale("log")
    ax.set_xlim(90.0, 20.0)
    ax.set_ylim(0.12, 160.0)
    ax.set_xlabel("Elevation [deg]")
    ax.set_ylabel("H-Band Residual Dispersion P-V [mas] (φ=90°)")
    ax.set_title("(d) AO188 Hardware-Swap Impact on H-Band ADC Cancellation (φ=90°)")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.94)

    fig.suptitle(
        "AO188 ADC Control Angles (ψ, ΔPA), Total Pupil Chromatic Shear & Hardware-Swap Trade-Offs",
        fontsize=11.5,
        fontweight="bold",
    )
    png_path = out_dir / "fig8_adc_angles_pupil_shear_and_configs.png"
    fig.savefig(png_path)
    plt.close(fig)
    return png_path, csv_path


# =====================================================================
# FIGURE 9: NANOSCRIBE IP-S CONE-ON-PEDESTAL FPM CHROMATICITY (0.6-2.4 um)
# =====================================================================


def _make_fig9_ips_cone_fpm(out_dir: Path, manifest: dict[str, Any]) -> tuple[Path, Path]:
    ips = manifest["ips_cone_fpm"]
    lams_um = np.asarray(ips["lams_um"], dtype=np.float64)
    lams_nm = lams_um * 1000.0
    cur = ips["curves"]
    pcur = cur["presets"]
    knots = ips["tabulated_knots"]

    # Export clean downloadable CSV for Figure 9
    csv_path = out_dir / "fig9_ips_cone_fpm_chromaticity.csv"
    fnames = [
        "lambda_nm",
        "n_hybrid",
        "k_ext",
        "alpha_inv_um",
        "phi_ped_waves",
        "phi_ped_rad",
        "T_ped_pct",
        "rough_sigma_phi_mrad",
    ]
    for p in IPS_FPM_PRESETS:
        tag = f"{int(round(p.diam_um))}"
        fnames.extend(
            [
                f"phi_peak_{tag}_waves",
                f"phi_peak_{tag}_rad",
                f"r_cone_{tag}_ld",
                f"r_ring_{tag}_rpup",
                f"T_apex_{tag}_pct",
                f"T_disk_mean_{tag}_pct",
            ]
        )

    rows: list[dict[str, Any]] = []
    for i, lnm in enumerate(lams_nm):
        row: dict[str, Any] = {
            "lambda_nm": f"{lnm:.1f}",
            "n_hybrid": f"{cur['n_hybrid'][i]:.6f}",
            "k_ext": f"{cur['k'][i]:.6e}",
            "alpha_inv_um": f"{cur['alpha_inv_um'][i]:.6e}",
            "phi_ped_waves": f"{cur['phi_ped_waves'][i]:.5f}",
            "phi_ped_rad": f"{cur['phi_ped_rad'][i]:.5f}",
            "T_ped_pct": f"{cur['T_ped_pct'][i]:.5f}",
            "rough_sigma_phi_mrad": f"{cur['rough_sigma_phi_rad'][i] * 1000.0:.4f}",
        }
        for p in IPS_FPM_PRESETS:
            tag = f"{int(round(p.diam_um))}"
            pc = pcur[p.key]
            row[f"phi_peak_{tag}_waves"] = f"{pc['phi_peak_waves'][i]:.5f}"
            row[f"phi_peak_{tag}_rad"] = f"{pc['phi_peak_rad'][i]:.5f}"
            row[f"r_cone_{tag}_ld"] = f"{pc['r_cone_ld'][i]:.5f}"
            row[f"r_ring_{tag}_rpup"] = f"{pc['r_ring_rpup'][i]:.5f}"
            row[f"T_apex_{tag}_pct"] = f"{pc['T_apex_pct'][i]:.5f}"
            row[f"T_disk_mean_{tag}_pct"] = f"{pc['T_disk_mean_pct'][i]:.5f}"
        rows.append(row)
    _write_csv(csv_path, fnames, rows)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.5), constrained_layout=True)

    def _shade_ijhk(ax: plt.Axes) -> None:
        for bkey, col, lbl in (
            ("I", "#ccfbf1", "I"),
            ("J", "#fef3c7", "J"),
            ("H", "#fee2e2", "H"),
            ("K", "#fecaca", "K"),
        ):
            b = BAND_BY_KEY[bkey]
            ax.axvspan(b.lam_min_um * 1000.0, b.lam_max_um * 1000.0, color=col, alpha=0.38, zorder=0)
            ax.text(
                b.lam_cen_um * 1000.0,
                0.975,
                lbl,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7.8,
                fontweight="bold",
                color="#475569",
            )

    # --- Panel (a): Refractive index n_hybrid(lambda) & extinction k(lambda) ---
    ax = axes[0]
    _shade_ijhk(ax)
    n_arr = np.asarray(cur["n_hybrid"], dtype=np.float64)
    k_arr = np.asarray(cur["k"], dtype=np.float64)

    ln_n = ax.plot(
        lams_nm,
        n_arr,
        color="#1d4ed8",
        lw=2.3,
        label="n_hybrid(λ) — IP-S AGF + PMMA NIR",
        zorder=5,
    )
    ax.scatter(
        np.asarray(knots["lambda_um"]) * 1000.0,
        knots["n_hybrid"],
        color="#1d4ed8",
        edgecolor="#ffffff",
        s=26,
        lw=0.6,
        zorder=6,
    )
    ax.axvline(1000.0, color="#64748b", lw=0.85, ls=":")
    ax.axvline(1650.0, color="#64748b", lw=0.85, ls=":")
    ax.text(790.0, 1.4816, "Cauchy ext. (<1.0 μm)", fontsize=6.8, color="#475569", ha="center")
    ax.text(1325.0, 1.4816, "IP-S AGF (1.0–1.65 μm)", fontsize=6.8, color="#475569", ha="center")
    ax.text(2030.0, 1.4816, "PMMA NIR (1.7–2.4 μm)", fontsize=6.8, color="#475569", ha="center")

    ax.set_xlim(580.0, 2440.0)
    ax.set_ylim(1.4808, 1.5150)
    ax.set_xlabel("Wavelength λ [nm]")
    ax.set_ylabel("Refractive Index n_hybrid(λ)", color="#1d4ed8")
    ax.tick_params(axis="y", colors="#1d4ed8")
    ax.set_title("(a) Nanoscribe IP-S Refractive Index & PMMA Vibrational Extinction")
    ax.grid(True)

    ax_k = ax.twinx()
    ln_k = ax_k.plot(
        lams_nm,
        k_arr,
        color="#dc2626",
        lw=2.1,
        ls="--",
        label="Extinction k(λ) (right, log)",
        zorder=4,
    )
    ax_k.fill_between(lams_nm, 2.0e-8, k_arr, color="#dc2626", alpha=0.10, zorder=1)
    ax_k.scatter(
        np.asarray(knots["lambda_um"]) * 1000.0,
        knots["k"],
        color="#dc2626",
        marker="s",
        s=18,
        zorder=5,
    )
    ax_k.set_yscale("log")
    ax_k.set_ylim(2.0e-8, 3.0e-2)
    ax_k.set_ylabel("Extinction Coefficient k(λ) [dimensionless]", color="#dc2626")
    ax_k.tick_params(axis="y", colors="#dc2626")

    # Key annotations on Panel (a)
    ax_k.annotate(
        "H-band 1.65 μm:\nk = 1.82×10⁻⁵ (near-lossless)",
        xy=(1650.0, 1.82e-5),
        xytext=(1050.0, 1.4e-4),
        fontsize=7.3,
        fontweight="bold",
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#fca5a5", alpha=0.94),
    )
    ax_k.annotate(
        "K-band C–H cliff (2.30–2.40 μm):\nk = 5.01–5.18×10⁻³ (275× jump)",
        xy=(2300.0, 5.01e-3),
        xytext=(1340.0, 3.6e-3),
        fontsize=7.3,
        fontweight="bold",
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#f87171", alpha=0.95),
    )

    ln_n[0].set_label("n_hybrid(λ) (left)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_k.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.015, 0.25), framealpha=0.95)

    # --- Panel (b): Cone-on-Pedestal Phase Delay [waves] & Bulk Transmission T [%] ---
    ax = axes[1]
    _shade_ijhk(ax)
    ax_t = ax.twinx()

    preset_colors = {
        "scexao_ips_170": "#2563eb",
        "scexao_ips_200": "#0891b2",
        "scexao_ips_240": "#d97706",
        "scexao_ips_290": "#dc2626",
    }

    # Pedestal (6.0 um)
    ax.plot(
        lams_nm,
        cur["phi_ped_waves"],
        color="#475569",
        lw=1.7,
        ls=":",
        label="Pedestal (6.0 μm)",
        zorder=4,
    )
    ax_t.plot(
        lams_nm,
        cur["T_ped_pct"],
        color="#475569",
        lw=1.7,
        ls="--",
        zorder=4,
    )

    for p in IPS_FPM_PRESETS:
        col = preset_colors[p.key]
        lw = 2.3 if p.default_in else 1.7
        tag = f"{p.diam_um:.0f} μm (h={p.h_total_um:.2f})"
        if p.default_in:
            tag += " [def]"
        ax.plot(
            lams_nm,
            pcur[p.key]["phi_peak_waves"],
            color=col,
            lw=lw,
            ls="-",
            label=tag,
            zorder=5,
        )
        ax_t.plot(
            lams_nm,
            pcur[p.key]["T_apex_pct"],
            color=col,
            lw=lw,
            ls="--",
            zorder=5,
        )

    ax.set_xlim(580.0, 2440.0)
    ax.set_ylim(0.0, 22.8)
    ax.set_xlabel("Wavelength λ [nm]")
    ax.set_ylabel("Optical Phase Delay φ(λ) / 2π [waves]  (solid / dotted)", color="#0f172a")
    ax.set_title("(b) Cone+Pedestal Phase Delay & Bulk Transmission (f/28.33, 4 Presets)")
    ax.grid(True)

    ax_t.set_ylim(20.0, 108.5)
    ax_t.set_ylabel("Bulk Intensity Transmission T(λ) = exp(−4πkh/λ) [%]  (dashed)", color="#991b1b")
    ax_t.tick_params(axis="y", colors="#991b1b")

    # Compact summary callout box in upper-center-right whitespace (below T=100%, above phi)
    s165 = ips["snapshots"]["1.65"]
    s230 = ips["snapshots"]["2.30"]
    lines = [
        f"{'Mask':<7s} {'r_cone(H)':>9s} {'φ(H)':>6s}  {'T(1.65)→T(2.30)':>15s}",
        f"{'Ped 6μm':<7s} {'—':>9s} {s165['phi_ped_waves']:5.2f}λ  "
        f"{s165['T_ped_pct']:6.2f}% → {s230['T_ped_pct']:5.1f}%",
    ]
    for p in IPS_FPM_PRESETS:
        d_s = f"{int(round(p.diam_um))} μm"
        p165 = s165["presets"][p.key]
        p230 = s230["presets"][p.key]
        r_s = f"{p165['r_cone_ld']:.2f} λ/D"
        lines.append(
            f"{d_s:<7s} {r_s:>9s} {p165['phi_peak_waves']:5.2f}λ  "
            f"{p165['T_apex_pct']:6.2f}% → {p230['T_apex_pct']:5.1f}%"
        )
    ax.text(
        0.84,
        0.85,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=6.5,
        family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
        zorder=8,
    )

    ax_t.annotate(
        "K-band apex loss:\n30.6%–39.0% @ 2.30 μm",
        xy=(2300.0, s230["presets"]["scexao_ips_290"]["T_apex_pct"]),
        xytext=(1590.0, 48.0),
        fontsize=7.2,
        fontweight="bold",
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#f87171", alpha=0.94),
        zorder=8,
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.155, 0.855),
        fontsize=6.7,
        framealpha=0.95,
        title="Solid: φ_peak · Dashed: T",
        title_fontsize=6.6,
    )

    fig.suptitle(
        "Nanoscribe IP-S Transparent Cone-on-Pedestal Coronagraph FPM — Chromatic Dispersion, Phase & Bulk Absorption (0.60–2.40 μm)",
        fontsize=11.0,
        fontweight="bold",
    )
    png_path = out_dir / "fig9_ips_cone_fpm_chromaticity.png"
    fig.savefig(png_path)
    plt.close(fig)
    return png_path, csv_path


def render_all_figures_and_csvs(
    out_dir: Path,
    manifest: dict[str, Any],
) -> list[tuple[Path, Path]]:
    """Render all 9 diagnostic figures and their 9 paired downloadable CSV files."""
    _set_style()
    pairs: list[tuple[Path, Path]] = []
    pairs.append(_make_fig1(out_dir, manifest))
    pairs.append(_make_fig2(out_dir, manifest))
    pairs.append(
        _make_trajectory_figure(
            out_dir,
            manifest,
            ("VIS_600_800", "VIS_800_900", "VIS_600_900", "I"),
            "fig3_2d_dispersion_trajectories_vis_i.png",
            "fig3_2d_dispersion_trajectories_vis_i.csv",
            "2D Focal-Plane Chromatic Dispersion Curves (ΔEl(λ), ΔAz(λ)) — VIS Bands & I-Band",
        )
    )
    pairs.append(
        _make_trajectory_figure(
            out_dir,
            manifest,
            ("IR_900_2500", "J", "H", "K"),
            "fig4_2d_dispersion_trajectories_ir_jhk.png",
            "fig4_2d_dispersion_trajectories_ir_jhk.csv",
            "2D Focal-Plane Chromatic Dispersion Curves (ΔEl(λ), ΔAz(λ)) — IR 900–2500 nm & J, H, K",
        )
    )
    pairs.append(
        _make_polar_maps_figure(
            out_dir,
            manifest,
            ("VIS_600_800", "VIS_800_900", "VIS_600_900", "I"),
            "fig5_2d_maps_el_az_vis_i.png",
            "fig5_2d_maps_el_az_vis_i.csv",
            "2D (Elevation, Azimuth) Residual Dispersion Maps — VIS Bands & I-Band (90° → 20°)",
        )
    )
    pairs.append(
        _make_polar_maps_figure(
            out_dir,
            manifest,
            ("IR_900_2500", "J", "H", "K"),
            "fig6_2d_maps_el_az_ir_jhk.png",
            "fig6_2d_maps_el_az_ir_jhk.csv",
            "2D (Elevation, Azimuth) Residual Dispersion Maps — IR 900–2500 nm & J, H, K (90° → 20°)",
        )
    )
    pairs.append(_make_fig7(out_dir, manifest))
    pairs.append(_make_fig8(out_dir, manifest))
    pairs.append(_make_fig9_ips_cone_fpm(out_dir, manifest))
    return pairs
