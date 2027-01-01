#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate publication-grade figure explaining integer-lambda petal piston
signals and sign resolution via pyramid prism chromaticity (chrom_sep).

Uses the exact 5-channel polychromatic unmodulated J-band PyWFS forward model
(`PolyPyWFSModel` in `scripts/_petal_chromaticity_model.py`, matching
`cacaosim_pyrwfs_engine.c`) and calibrated Stage-1 nuisance-orthogonal matched
filters from the DEFAULT simulation (`ao3k_scexao_2stage_fourier_rnull_mopt`).

Output:
  scripts/report_site/static/img/petal/petal_chromaticity_integer_lambda.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "_work"
DEFAULT_RUN = WORK_DIR / "ao3k_scexao_2stage_fourier_rnull_mopt"
SCRIPTS_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = (
    REPO_ROOT
    / "scripts"
    / "report_site"
    / "static"
    / "img"
    / "petal"
    / "petal_chromaticity_integer_lambda.png"
)

sys.path.insert(0, str(SCRIPTS_DIR))
import _petal_chromaticity_model as cpc  # noqa: E402

# Palette matching cacao-monograph / cacao-work publication style
NAVY = "#1B365D"
TEAL = "#0F766E"
ROYAL = "#1D4ED8"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "axes.labelsize": 8.9,
            "axes.labelcolor": "#1E293B",
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.fontsize": 7.7,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "mathtext.fontset": "dejavusans",
        }
    )


def norm_diff(mdl: cpc.PolyPyWFSModel, opd_um: np.ndarray, msk: np.ndarray, beta: float, ref_n: np.ndarray) -> np.ndarray:
    raw = (beta + mdl.forward_unit(opd_um)) * msk
    rn = raw / max(float(raw.sum()), 1e-30)
    return (rn - ref_n) * msk


def make_ref(mdl: cpc.PolyPyWFSModel, pup: np.ndarray, msk: np.ndarray, beta: float) -> np.ndarray:
    raw = (beta + mdl.forward_unit(np.zeros_like(pup))) * msk
    return raw / max(float(raw.sum()), 1e-30)


def fmt_sci(val: float) -> str:
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0**exp)
    if round(mant, 1) >= 10.0:
        mant /= 10.0
        exp += 1
    return rf"{mant:.1f}\times 10^{{{exp}}}"


def build_figure(run_dir: Path, out_path: Path, dpi: int = 200) -> None:
    apply_style()

    pdir = run_dir / "petal_ctrl"
    pm = json.loads((pdir / "petal_ctrl_meta.json").read_text(encoding="utf-8"))
    pup = np.asarray(fits.getdata(run_dir / "csim_pup.fits"), dtype=np.float64)
    wfs_M_raw = np.asarray(fits.getdata(pdir / "petal_wfs_M.fits"), dtype=np.float64)  # (25600, 7)

    msk_path = run_dir / "telemetry" / "calib_stg1" / "wfsmask.fits"
    if msk_path.is_file():
        msk = (np.asarray(fits.getdata(msk_path), dtype=np.float64) > 0.5).astype(np.float64)
    else:
        msk = (np.sum(np.abs(wfs_M_raw), axis=1) > 0).reshape(160, 160).astype(np.float64)

    # Convert to unit-gain filter (g_opt = 1.0 so S+1w -> ev_sn = +1.00, sg_s = +1.00)
    g_opt_scale = float(pm["diagnostics"]["g_opt_scale"])
    wfs_M = wfs_M_raw * g_opt_scale

    _, full_petals = cpc.get_subaru_petals(pup)
    s_mask = full_petals[3].astype(np.float64)

    lam0 = float(pm["lambda0_um"])
    lams = [float(x) for x in pm["chan_lam_um"]]
    wts = [float(x) for x in pm["chan_weight"]]
    chrom_sep = float(pm["chrom_sep"])
    beta = float(pm["beta_bias_over_flux"])
    p_eq = float(pm["p_eq_um"])

    # Exact forward models
    m_mono = cpc.PolyPyWFSModel(pup, 160, lam0, [lam0], [1.0], chrom_sep=0.0, mod_rad_ld=0.0)
    m_achr = cpc.PolyPyWFSModel(pup, 160, lam0, lams, wts, chrom_sep=0.0, mod_rad_ld=0.0)
    m_chr = cpc.PolyPyWFSModel(pup, 160, lam0, lams, wts, chrom_sep=chrom_sep, mod_rad_ld=0.0)
    m_blue = cpc.PolyPyWFSModel(pup, 160, lam0, [lams[0]], [1.0], chrom_sep=chrom_sep, mod_rad_ld=0.0)
    m_red = cpc.PolyPyWFSModel(pup, 160, lam0, [lams[-1]], [1.0], chrom_sep=chrom_sep, mod_rad_ld=0.0)

    ref_mono = make_ref(m_mono, pup, msk, beta)
    ref_achr = make_ref(m_achr, pup, msk, beta)
    ref_chr = make_ref(m_chr, pup, msk, beta)
    ref_blue = make_ref(m_blue, pup, msk, beta)
    ref_red = make_ref(m_red, pup, msk, beta)

    # Linear petal tangent vectors (projected out by closed-loop AO1 integrator)
    dp = 0.02
    lin_a = 0.5 * (norm_diff(m_achr, +dp * s_mask, msk, beta, ref_achr) - norm_diff(m_achr, -dp * s_mask, msk, beta, ref_achr))
    lin_au = lin_a / max(float(np.linalg.norm(lin_a)), 1e-30)
    lin_c = 0.5 * (norm_diff(m_chr, +dp * s_mask, msk, beta, ref_chr) - norm_diff(m_chr, -dp * s_mask, msk, beta, ref_chr))
    lin_cu = lin_c / max(float(np.linalg.norm(lin_c)), 1e-30)

    # Row 1 maps at k = +1 p_eq
    od_blue = 0.5 * (
        norm_diff(m_blue, +p_eq * s_mask, msk, beta, ref_blue)
        - norm_diff(m_blue, -p_eq * s_mask, msk, beta, ref_blue)
    )
    od_red = 0.5 * (
        norm_diff(m_red, +p_eq * s_mask, msk, beta, ref_red)
        - norm_diff(m_red, -p_eq * s_mask, msk, beta, ref_red)
    )

    def even_odd_orth(mdl: cpc.PolyPyWFSModel, ref_n: np.ndarray, lin_u: np.ndarray, k_wave: int) -> tuple[np.ndarray, np.ndarray]:
        dp_img = norm_diff(mdl, k_wave * p_eq * s_mask, msk, beta, ref_n)
        dm_img = norm_diff(mdl, -k_wave * p_eq * s_mask, msk, beta, ref_n)
        ev = 0.5 * (dp_img + dm_img)
        od = 0.5 * (dp_img - dm_img)
        od_orth = od - float(np.sum(od * lin_u)) * lin_u
        return ev, od_orth

    ev_a1, od_a1 = even_odd_orth(m_achr, ref_achr, lin_au, +1)
    ev_c1, od_c1 = even_odd_orth(m_chr, ref_chr, lin_cu, +1)
    ev_c2, od_c2 = even_odd_orth(m_chr, ref_chr, lin_cu, +2)
    _, od_cm1 = even_odd_orth(m_chr, ref_chr, lin_cu, -1)
    _, od_cm2 = even_odd_orth(m_chr, ref_chr, lin_cu, -2)

    norm_od_a1 = float(np.linalg.norm(od_a1))
    norm_od_c1 = float(np.linalg.norm(od_c1))
    boost_ratio = norm_od_c1 / max(norm_od_a1, 1e-30)
    norm_ev_1 = float(np.linalg.norm(ev_c1))
    norm_ev_2 = float(np.linalg.norm(ev_c2))
    norm_od_c2 = float(np.linalg.norm(od_c2))

    dphi_blue_deg = (p_eq / lams[0] - 1.0) * 360.0
    dphi_red_deg = (p_eq / lams[-1] - 1.0) * 360.0
    # Sub-pupil center sits at ~40 cam-px from detector center; shift = 40 * chrom_sep * (lam - lam0)/lam0
    shift_blue_px = 40.0 * chrom_sep * (lams[0] - lam0) / lam0
    shift_red_px = 40.0 * chrom_sep * (lams[-1] - lam0) / lam0

    # Row 3 continuous sweep across [-3.20, +3.20] waves (exact integer hits included!)
    w_grid = np.linspace(-3.20, 3.20, 129)
    # Guarantee exact integers -3..+3 are present
    int_ks = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=int)
    w_sweep = np.unique(np.round(np.concatenate([w_grid, int_ks.astype(np.float64)]), 6))

    ev_chr_sw = np.zeros_like(w_sweep)
    sg_chr_sw = np.zeros_like(w_sweep)
    ev_ach_sw = np.zeros_like(w_sweep)
    sg_ach_sw = np.zeros_like(w_sweep)
    for i, w in enumerate(w_sweep):
        opd_i = float(w) * p_eq * s_mask
        vc = norm_diff(m_chr, opd_i, msk, beta, ref_chr).ravel() @ wfs_M
        va = norm_diff(m_achr, opd_i, msk, beta, ref_achr).ravel() @ wfs_M
        ev_chr_sw[i], sg_chr_sw[i] = vc[0], vc[6]
        ev_ach_sw[i], sg_ach_sw[i] = va[0], va[6]

    # Exact integer-k evaluations
    ev_chr_k = np.zeros(len(int_ks))
    sg_chr_k = np.zeros(len(int_ks))
    ev_ach_k = np.zeros(len(int_ks))
    sg_ach_k = np.zeros(len(int_ks))
    ev_mon_k = np.zeros(len(int_ks))
    sg_mon_k = np.zeros(len(int_ks))
    for i, k in enumerate(int_ks):
        vc = norm_diff(m_chr, float(k) * p_eq * s_mask, msk, beta, ref_chr).ravel() @ wfs_M
        va = norm_diff(m_achr, float(k) * p_eq * s_mask, msk, beta, ref_achr).ravel() @ wfs_M
        vm_vec = norm_diff(m_mono, float(k) * lam0 * s_mask, msk, beta, ref_mono).ravel() @ wfs_M
        ev_chr_k[i], sg_chr_k[i] = vc[0], vc[6]
        ev_ach_k[i], sg_ach_k[i] = va[0], va[6]
        ev_mon_k[i], sg_mon_k[i] = vm_vec[0], vm_vec[6]

    # Sub-pupil crop for top-right quadrant (mask pixels in [80..157, 80..157])
    c0, c1 = 80, 158
    crop = (slice(c0, c1), slice(c0, c1))

    # Color limits (clean symmetric percentile scaling)
    vm_br = float(np.percentile(np.abs(np.concatenate([od_blue[crop].ravel(), od_red[crop].ravel()])), 99.7))
    vm_od1 = float(np.percentile(np.abs(od_c1[crop]), 99.8))
    vm_od2 = float(np.percentile(np.abs(od_c2[crop]), 99.8))
    vm_ev2 = float(np.percentile(np.abs(ev_c2), 99.5))

    # Build figure with clean 3-row GridSpec
    fig = plt.figure(figsize=(16.0, 14.4), facecolor="white")
    outer = gridspec.GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[1.00, 1.00, 1.54],
        hspace=0.36,
        top=0.878,
        bottom=0.052,
        left=0.048,
        right=0.965,
    )

    # ------------------------------------------------------------------
    # ROW 1: Mechanism — Blue vs Red edge & Achromatic vs Chromatic Odd
    # ------------------------------------------------------------------
    gs1 = outer[0].subgridspec(
        1, 7, width_ratios=[1.0, 1.0, 0.048, 0.25, 1.0, 1.0, 0.048], wspace=0.14
    )
    ax1a = fig.add_subplot(gs1[0, 0])
    ax1b = fig.add_subplot(gs1[0, 1])
    cax1_br = fig.add_subplot(gs1[0, 2])
    ax1c = fig.add_subplot(gs1[0, 4])
    ax1d = fig.add_subplot(gs1[0, 5])
    cax1_od = fig.add_subplot(gs1[0, 6])

    im1a = ax1a.imshow(od_blue[crop] * 1e5, origin="lower", cmap="RdBu_r", vmin=-vm_br * 1e5, vmax=vm_br * 1e5)
    ax1a.set_title(
        f"(a) Blue Edge ($\\lambda_1={lams[0]:.3f}\\,\\mu$m)\n$\\Delta\\phi={dphi_blue_deg:+.1f}^\\circ$  |  Shift ${shift_blue_px:+.2f}$ px (outward)",
        fontsize=8.9,
        pad=6,
    )
    ax1a.annotate(
        "",
        xy=(67, 67),
        xytext=(53, 53),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=ROYAL, lw=2.2),
    )
    ax1a.text(
        42,
        66,
        "Radial shift\n(blue outward)",
        color=ROYAL,
        fontsize=7.3,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=ROYAL, alpha=0.90, lw=0.75),
    )
    ax1a.text(
        39,
        13.5,
        "S petal",
        color="#0F172A",
        fontsize=7.8,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.78),
    )

    ax1b.imshow(od_red[crop] * 1e5, origin="lower", cmap="RdBu_r", vmin=-vm_br * 1e5, vmax=vm_br * 1e5)
    ax1b.set_title(
        f"(b) Red Edge ($\\lambda_5={lams[-1]:.3f}\\,\\mu$m)\n$\\Delta\\phi={dphi_red_deg:+.1f}^\\circ$  |  Shift ${shift_red_px:+.2f}$ px (inward)",
        fontsize=8.9,
        pad=6,
    )
    ax1b.annotate(
        "",
        xy=(53, 53),
        xytext=(67, 67),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=CRIMSON, lw=2.2),
    )
    ax1b.text(
        42,
        66,
        "Radial shift\n(red inward)",
        color=CRIMSON,
        fontsize=7.3,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=CRIMSON, alpha=0.90, lw=0.75),
    )
    ax1b.text(
        39,
        14.5,
        "Opposite\nsign!",
        color=CRIMSON,
        fontsize=7.7,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.82),
    )

    cb1_br = fig.colorbar(im1a, cax=cax1_br)
    cb1_br.set_label(r"$\Delta I_{\mathrm{odd}}$ [$10^{-5}$ / pix]", fontsize=8.0)

    ax1c.imshow(od_a1[crop] * 1e6, origin="lower", cmap="RdBu_r", vmin=-vm_od1 * 1e6, vmax=vm_od1 * 1e6)
    ax1c.set_title(
        f"(c) Achromatic Pyramid (chrom_sep = 0)\n5-ch Odd$_\\perp$ at $+1\\lambda_J$: $\\|\\Delta I\\| = {fmt_sci(norm_od_a1)}$",
        fontsize=8.9,
        pad=6,
    )
    ax1c.text(
        39,
        39,
        "Blue & Red land on\nsame detector pixels\n$\\Rightarrow$ odd signals cancel!\n($+k\\lambda$ & $-k\\lambda$ degenerate)",
        color=SLATE,
        fontsize=8.1,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8", alpha=0.94, lw=0.9),
    )

    im1d = ax1d.imshow(od_c1[crop] * 1e6, origin="lower", cmap="RdBu_r", vmin=-vm_od1 * 1e6, vmax=vm_od1 * 1e6)
    ax1d.set_title(
        f"(d) Fused-Silica Pyramid (chrom_sep = {chrom_sep:+.3f})\n5-ch Odd$_\\perp$ at $+1\\lambda_J$: $\\|\\Delta I\\| = {fmt_sci(norm_od_c1)}$ ({boost_ratio:.0f}$\\times$!)",
        fontsize=8.9,
        color=CRIMSON,
        pad=6,
    )
    ax1d.annotate(
        "Chromatic dipole\n(+ outer / $-$ inner)\nFlips sign for $-1\\lambda_J$",
        xy=(57, 25),
        xytext=(34, 60),
        color=NAVY,
        fontsize=7.5,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NAVY, alpha=0.94, lw=0.85),
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=NAVY, lw=1.4),
    )

    cb1_od = fig.colorbar(im1d, cax=cax1_od)
    cb1_od.set_label(r"$\Delta I_{\mathrm{odd},\perp}$ [$10^{-6}$ / pix]", fontsize=8.0)

    for ax in (ax1a, ax1b, ax1c, ax1d):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")

    # Compute exact Row 1 position for clean, non-overlapping banner & group divider
    pos1a = ax1a.get_position()
    pos1b = cax1_br.get_position()
    pos1c = ax1c.get_position()
    fig.text(
        0.506,
        pos1a.y1 + 0.036,
        "Row 1 — Physical Mechanism (Zoomed Top-Right Sub-Pupil at South Petal Step $+1\\lambda_J = +1.205\\,\\mu$m): Prism Dispersion Breaks $+k\\lambda \\leftrightarrow -k\\lambda$ Cancellation",
        ha="center",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color="#334155",
    )
    sep1_x = pos1b.x1 + 0.62 * (pos1c.x0 - pos1b.x1)
    fig.add_artist(
        plt.Line2D([sep1_x, sep1_x], [pos1a.y0, pos1a.y1 + 0.028], transform=fig.transFigure, color="#CBD5E1", lw=1.1, ls="--")
    )

    # ------------------------------------------------------------------
    # ROW 2: Multi-Integer 2D Signals (2 Even [4-pupil] + 4 Odd [sub-pupil])
    # ------------------------------------------------------------------
    gs2 = outer[1].subgridspec(
        1,
        9,
        width_ratios=[1.0, 1.0, 0.052, 0.28, 1.0, 1.0, 1.0, 1.0, 0.052],
        wspace=0.12,
    )
    ax2_ev1 = fig.add_subplot(gs2[0, 0])
    ax2_ev2 = fig.add_subplot(gs2[0, 1])
    cax2_ev = fig.add_subplot(gs2[0, 2])
    ax2_om2 = fig.add_subplot(gs2[0, 4])
    ax2_om1 = fig.add_subplot(gs2[0, 5])
    ax2_op1 = fig.add_subplot(gs2[0, 6])
    ax2_op2 = fig.add_subplot(gs2[0, 7])
    cax2_od = fig.add_subplot(gs2[0, 8])

    im2_ev = ax2_ev1.imshow(ev_c1 * 1e5, origin="lower", cmap="RdBu_r", vmin=-vm_ev2 * 1e5, vmax=vm_ev2 * 1e5)
    ax2_ev1.set_title(
        f"(e) Even $\\pm 1\\lambda_J$ (4-pupil)\n$\\|\\Delta I\\|={fmt_sci(norm_ev_1)}$  (ev = $+1.00$)",
        fontsize=8.5,
        pad=5,
    )
    rect = mpatches.Rectangle((c0, c0), c1 - c0 - 1, c1 - c0 - 1, linewidth=1.1, edgecolor=NAVY, facecolor="none", ls="--")
    ax2_ev1.add_patch(rect)
    ax2_ev1.text(119, 151, "zoom", color=NAVY, fontsize=6.8, fontweight="bold", ha="center", va="top")

    ax2_ev2.imshow(ev_c2 * 1e5, origin="lower", cmap="RdBu_r", vmin=-vm_ev2 * 1e5, vmax=vm_ev2 * 1e5)
    ax2_ev2.set_title(
        f"(f) Even $\\pm 2\\lambda_J$ (4-pupil)\n$\\|\\Delta I\\|={fmt_sci(norm_ev_2)}$  ({norm_ev_2/norm_ev_1:.1f}$\\times$, ev = $+3.77$)",
        fontsize=8.5,
        pad=5,
    )
    cb2_ev = fig.colorbar(im2_ev, cax=cax2_ev)
    cb2_ev.set_label(r"$\Delta I_{\mathrm{even}}$ [$10^{-5}$ / pix]", fontsize=7.8)

    odd_specs = [
        (ax2_om2, od_cm2, f"(g) Odd$_\\perp$ at $-2\\lambda_J$\nsg = {sg_chr_k[1]:+.2f}  ({norm_od_c2/norm_od_c1:.1f}$\\times$, $-$ polarity)", ROYAL),
        (ax2_om1, od_cm1, f"(h) Odd$_\\perp$ at $-1\\lambda_J$\nsg = {sg_chr_k[2]:+.2f}  ($-$ polarity)", ROYAL),
        (ax2_op1, od_c1, f"(i) Odd$_\\perp$ at $+1\\lambda_J$\nsg = {sg_chr_k[4]:+.2f}  ($+$ polarity)", CRIMSON),
        (ax2_op2, od_c2, f"(j) Odd$_\\perp$ at $+2\\lambda_J$\nsg = {sg_chr_k[5]:+.2f}  ({norm_od_c2/norm_od_c1:.1f}$\\times$, $+$ polarity)", CRIMSON),
    ]
    im2_od = None
    for ax_o, arr_o, tit_o, col_o in odd_specs:
        im2_od = ax_o.imshow(arr_o[crop] * 1e6, origin="lower", cmap="RdBu_r", vmin=-vm_od2 * 1e6, vmax=vm_od2 * 1e6)
        ax_o.set_title(tit_o, fontsize=8.4, color=col_o, pad=5)
        for sp in ax_o.spines.values():
            sp.set_edgecolor(col_o)
            sp.set_linewidth(1.1)

    cb2_od = fig.colorbar(im2_od, cax=cax2_od)
    cb2_od.set_label(r"$\Delta I_{\mathrm{odd},\perp}$ [$10^{-6}$ / pix]", fontsize=7.8)

    for ax in (ax2_ev1, ax2_ev2, ax2_om2, ax2_om1, ax2_op1, ax2_op2):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")

    pos2_ev1 = ax2_ev1.get_position()
    pos2_evcb = cax2_ev.get_position()
    pos2_om2 = ax2_om2.get_position()
    pos2_op2 = ax2_op2.get_position()
    fig.text(
        0.5 * (pos2_ev1.x0 + pos2_evcb.x1),
        pos2_ev1.y1 + 0.036,
        "Row 2 (Left) — Sign-Blind Even ($+k\\lambda = -k\\lambda$, $\\sim k^2$)",
        ha="center",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color=TEAL,
    )
    fig.text(
        0.5 * (pos2_om2.x0 + pos2_op2.x1),
        pos2_ev1.y1 + 0.036,
        f"Row 2 (Right) — Chromatic Odd Signal (chrom_sep = {chrom_sep:+.3f}, Zoomed Sub-Pupil): Polarity Flips with Sign & Grows as $\\sin(k\\Delta\\phi)$",
        ha="center",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color=NAVY,
    )
    sep2_x = pos2_evcb.x1 + 0.64 * (pos2_om2.x0 - pos2_evcb.x1)
    fig.add_artist(
        plt.Line2D([sep2_x, sep2_x], [pos2_ev1.y0, pos2_ev1.y1 + 0.030], transform=fig.transFigure, color="#CBD5E1", lw=1.1, ls="--")
    )

    # ------------------------------------------------------------------
    # ROW 3: Continuous Sweep (k1 + k2) & 2D Resolution Plane (l)
    # ------------------------------------------------------------------
    gs3 = outer[2].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.22)
    gs3_left = gs3[0, 0].subgridspec(2, 1, hspace=0.14)
    ax3_ev = fig.add_subplot(gs3_left[0, 0])
    ax3_od = fig.add_subplot(gs3_left[1, 0], sharex=ax3_ev)
    ax3_2d = fig.add_subplot(gs3[0, 1])

    # (k1) Even signal across OPD sweep [-3.2, +3.2] waves
    ax3_ev.plot(
        w_sweep,
        ev_chr_sw,
        color="#94A3B8",
        lw=1.35,
        alpha=0.80,
        label="Broadband 5-ch continuous sweep (peaks ~33 at unstable half-waves)",
    )
    ax3_ev.plot(
        int_ks,
        ev_chr_k,
        "-o",
        color=TEAL,
        lw=2.3,
        ms=6.5,
        mfc=TEAL,
        mec="white",
        mew=0.9,
        zorder=5,
        label="Closed-loop AO lock points $p_S = k\\,p_{\\mathrm{eq}}$ (identical for chrom_sep = 0 & $-$0.031)",
    )
    ax3_ev.plot(
        int_ks,
        ev_mon_k,
        ":D",
        color="#64748B",
        lw=1.4,
        ms=4.5,
        zorder=4,
        label=r"Monochromatic ($\lambda_0 = 1.22\,\mu$m): strictly $0$ at all $k\in\mathbb{Z}$",
    )
    for k, ev_v in zip(int_ks, ev_chr_k):
        ax3_ev.axvline(k, color="#CBD5E1", lw=0.85, ls=":", zorder=1)
        ax3_od.axvline(k, color="#CBD5E1", lw=0.85, ls=":", zorder=1)
        y_off = 0.65 if k != 0 else 0.72
        ax3_ev.text(
            k,
            ev_v + y_off,
            f"{ev_v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=TEAL,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
        )
    ax3_ev.set_ylim(-0.75, 10.8)
    ax3_ev.set_xlim(-3.22, 3.22)
    ax3_ev.set_ylabel("Even Filter ($\\mathrm{ev_{sn}}$)\n[unit-gain waves]")
    ax3_ev.set_title(
        "(k) Stage-1 Calibrated Matched-Filter Response Across Integer Multiples $k = -3 \\dots +3$",
        fontsize=9.6,
        pad=10,
    )
    ax3_ev.legend(loc="upper center", fontsize=7.3, ncol=1, framealpha=0.95)
    plt.setp(ax3_ev.get_xticklabels(), visible=False)

    # Top x-axis in microns on (k1)
    ax3_top = ax3_ev.twiny()
    ax3_top.set_xlim(-3.22 * p_eq, 3.22 * p_eq)
    ax3_top.set_xticks(int_ks * p_eq)
    ax3_top.set_xticklabels([f"{k * p_eq:+.2f}" if k != 0 else "0" for k in int_ks], fontsize=7.6)
    ax3_top.set_xlabel(r"South Petal OPD $p_S$ [$\mu$m]", fontsize=8.3, labelpad=4)
    ax3_top.grid(False)

    # (k2) Odd sign filter across OPD sweep
    ax3_od.axhline(0.0, color="#64748B", lw=0.9, zorder=1)
    ax3_od.plot(
        w_sweep,
        sg_ach_sw,
        "--",
        color=AMBER,
        lw=1.45,
        alpha=0.85,
        label="Achromatic broadband (chrom_sep = 0): collapses to $\\approx 0$ at all $k\\in\\mathbb{Z}$",
    )
    ax3_od.scatter(
        int_ks,
        sg_ach_k,
        s=42,
        facecolors="white",
        edgecolors=AMBER,
        linewidths=1.5,
        marker="s",
        zorder=5,
    )
    ax3_od.plot(
        w_sweep,
        sg_chr_sw,
        "-",
        color=NAVY,
        lw=1.9,
        alpha=0.90,
        label=f"Fused-silica dispersive (chrom_sep = {chrom_sep:+.3f}): resolves sign & order at all $k$",
    )
    ax3_od.plot(
        int_ks,
        sg_chr_k,
        "o",
        color=CRIMSON,
        ms=6.8,
        mec="white",
        mew=0.9,
        zorder=6,
    )
    ax3_od.plot(int_ks, sg_chr_k, ":", color=CRIMSON, lw=1.35, alpha=0.75, zorder=4)

    for k, sg_v in zip(int_ks, sg_chr_k):
        if k == 0:
            continue
        dy = 0.28 if sg_v > 0 else -0.32
        col_k = CRIMSON if k > 0 else ROYAL
        ax3_od.text(
            k,
            sg_v + dy,
            f"{sg_v:+.2f}",
            ha="center",
            va="bottom" if sg_v > 0 else "top",
            fontsize=7.6,
            fontweight="bold",
            color=col_k,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90),
        )

    ax3_od.set_ylim(-3.28, 3.85)
    ax3_od.set_xticks(int_ks)
    ax3_od.set_xticklabels([f"{k:+d}$\\lambda_J$" if k != 0 else "0" for k in int_ks], fontsize=8.4)
    ax3_od.set_xlabel(r"Injected South Petal Piston $p_S / p_{\mathrm{eq}}$ (Closed-Loop AO Lock Equilibria at $k \in \mathbb{Z}$)")
    ax3_od.set_ylabel("Odd Sign Filter ($\\mathrm{sg_s}$)\n[unit-gain waves]")
    ax3_od.legend(loc="upper left", fontsize=7.3, framealpha=0.95)

    # (l) 2D Signal Resolution Plane (Odd sg_s vs Even ev_sn)
    ax3_2d.axvline(0.0, color="#94A3B8", lw=0.9, ls="--", zorder=1)
    ax3_2d.axhline(0.0, color="#94A3B8", lw=0.9, ls="--", zorder=1)

    ax3_2d.plot(
        sg_ach_k,
        ev_ach_k,
        "--",
        color=AMBER,
        lw=2.0,
        zorder=3,
        label="Broadband Achromatic (chrom_sep = 0): $\\pm k\\lambda$ folded",
    )
    ax3_2d.scatter(
        sg_ach_k[int_ks >= 1],
        ev_ach_k[int_ks >= 1],
        s=62,
        marker="s",
        facecolors="white",
        edgecolors=AMBER,
        linewidths=1.8,
        zorder=5,
    )

    ax3_2d.plot(
        sg_chr_k,
        ev_chr_k,
        "-",
        color=NAVY,
        lw=2.4,
        zorder=4,
        label=f"Broadband Fused Silica (chrom_sep = {chrom_sep:+.3f}): fully resolved",
    )
    for k, x_c, y_c, x_a, y_a in zip(int_ks, sg_chr_k, ev_chr_k, sg_ach_k, ev_ach_k):
        if k == 0:
            continue
        col_pt = CRIMSON if k > 0 else ROYAL
        ax3_2d.scatter([x_c], [y_c], s=86, color=col_pt, edgecolors="white", linewidths=1.2, zorder=6)
        ax3_2d.annotate(
            "",
            xy=(x_c - (0.14 if k > 0 else -0.14), y_c),
            xytext=(x_a + (0.10 if k > 0 else -0.10), y_a),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=col_pt, lw=1.25, ls="-", alpha=0.72),
            zorder=4,
        )
        dx_lbl = 0.16 if k > 0 else -0.16
        ha_lbl = "left" if k > 0 else "right"
        dy_lbl = 0.25 if abs(k) < 3 else 0.36
        ax3_2d.text(
            x_c + (0.0 if abs(k) == 3 else dx_lbl),
            y_c + dy_lbl,
            f"${k:+d}\\lambda_J$",
            ha=("center" if abs(k) == 3 else ha_lbl),
            va="bottom",
            fontsize=8.7,
            fontweight="bold",
            color=col_pt,
        )

    for k_abs in (1, 2, 3):
        idx_k = int(np.where(int_ks == k_abs)[0][0])
        ax3_2d.text(
            sg_ach_k[idx_k],
            ev_ach_k[idx_k] + 0.44,
            f"$\\pm {k_abs}\\lambda$",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=AMBER,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        )

    ax3_2d.scatter(
        [0.0],
        [0.0],
        s=95,
        marker="D",
        color="#334155",
        edgecolors="white",
        linewidths=1.2,
        zorder=7,
        label=r"Monochromatic ($\lambda_0$): all $k \in \mathbb{Z}$ collapsed at $(0, 0)$",
    )
    ax3_2d.annotate(
        "k = 0  (and ALL mono k)",
        xy=(0.0, 0.0),
        xytext=(0.75, -0.58),
        fontsize=7.6,
        fontweight="bold",
        color="#334155",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0),
    )

    ax3_2d.text(
        0.0,
        5.80,
        "Even $\\propto 1-\\cos(k\\Delta\\phi) \\sim k^2$  (resolves $|k|$)\n"
        "Odd $\\propto \\Delta r(\\lambda)\\,\\sin(k\\Delta\\phi)$  (resolves sign)\n"
        f"Dispersion boost: {boost_ratio:.0f}$\\times$ in $\\|\\Delta I_{{\\mathrm{{odd}},\\perp}}\\|$",
        ha="center",
        va="center",
        fontsize=7.4,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8", alpha=0.95, lw=0.9),
    )

    ax3_2d.axvspan(-2.85, 0.0, color=ROYAL, alpha=0.035, zorder=0)
    ax3_2d.axvspan(0.0, 2.85, color=CRIMSON, alpha=0.035, zorder=0)
    ax3_2d.text(-2.72, 0.25, "Negative\nwraps ($k < 0$)", color=ROYAL, fontsize=7.6, fontweight="bold", ha="left", va="bottom", alpha=0.85)
    ax3_2d.text(+2.72, 0.25, "Positive\nwraps ($k > 0$)", color=CRIMSON, fontsize=7.6, fontweight="bold", ha="right", va="bottom", alpha=0.85)

    ax3_2d.set_xlim(-2.85, 2.85)
    ax3_2d.set_ylim(-1.05, 11.45)
    ax3_2d.set_xlabel("Chromatic Odd Sign Filter ($\\mathrm{sg_s}$) [unit-gain waves]")
    ax3_2d.set_ylabel("Even Wrap Filter ($\\mathrm{ev_{sn}}$) [unit-gain waves]")
    ax3_2d.set_title("(l) 2D Integer-$\\lambda$ Resolution Plane (Closed-Loop Lock Points)", fontsize=9.6, pad=10)
    ax3_2d.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), fontsize=7.2, framealpha=0.96)

    # Overall title & subtitle
    fig.suptitle(
        "Integer-$\\lambda$ Petal Piston Signals & Sign Resolution via Pyramid Prism Chromaticity",
        fontsize=14.8,
        fontweight="bold",
        color=NAVY,
        y=0.986,
    )
    fig.text(
        0.5,
        0.955,
        f"Subaru 7.95 m V-Spider Pupil (South Petal Step $p_S = k\\,p_{{\\mathrm{{eq}}}}$)  ·  Stage-1 Unmodulated J-Band PyWFS "
        f"($\\lambda_0 = {lam0:.2f}\\,\\mu$m, 20% BW, 5 ch, $p_{{\\mathrm{{eq}}}} = {p_eq:.3f}\\,\\mu$m, chrom_sep = ${chrom_sep:+.3f}$)",
        ha="center",
        va="top",
        fontsize=9.6,
        color=SLATE,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)

    # Optimize PNG cleanly via Pillow
    with Image.open(out_path) as im:
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            im = bg
        im.save(out_path, format="PNG", optimize=True)
        w_px, h_px = im.size
    print(f"Saved {out_path} ({w_px}x{h_px} px, boost={boost_ratio:.1f}x)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build integer-lambda petal piston & pyramid chromaticity figure")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="Reference AO run directory")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output PNG path")
    ap.add_argument("--dpi", type=int, default=200, help="Figure DPI")
    args = ap.parse_args()
    build_figure(args.run_dir, args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()
