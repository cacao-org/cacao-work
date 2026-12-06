#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate all publication-quality figures for the WFS-to-PSF Linear + Hessian report."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm, SymLogNorm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
ALGO_DIR = REPO_ROOT / "algo" / "wfspsf_hessian"

# Curated baseline toy-study figures staged directly from algo/wfspsf_hessian/
STAGED_TOY_FIGURES = (
    ("fig1_model_quality.png", "fig1_toy_model_quality.png"),
    ("gallery_rms0.3.png", "fig2_toy_gallery_0p3rad.png"),
    ("fig3_requirements.png", "fig3_toy_requirements.png"),
    ("fig4_channels.png", "fig4_toy_hessian_channels.png"),
    ("fig6_sync.png", "fig5_toy_sync_exposure.png"),
)

C_BLUE = "#1d4ed8"
C_SKY = "#2563eb"
C_ORANGE = "#ea580c"
C_GREEN = "#059669"
C_RED = "#dc2626"
C_PURPLE = "#7c3aed"
C_SLATE = "#475569"
C_DARK = "#0f172a"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.9,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#cbd5e1",
            "grid.alpha": 0.6,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _pupil_image(vec: np.ndarray, pidx: np.ndarray, npb: int) -> np.ndarray:
    img = np.full(npb * npb, np.nan, dtype=np.float64)
    img[pidx] = vec
    return img.reshape(npb, npb)


def _plot_fig6_physics_ceiling_and_fixes(out_dir: Path, meta: dict[str, Any]) -> Path:
    """2x2: (a) Hermite/Poisson diffraction ceiling, (b) Ideal coronagraph, (c) Fixed quad2,
    (d) PyWFS sensitivity & PSF-guided PLS vs WFS-PCA mode truncation."""
    phys = meta["physics_audit"]
    hrows = phys["hermite_scan"]
    qrows = phys["fixed_quad2"]
    trows = phys["mode_truncation"]
    psens = phys["pywfs_sensitivity"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), constrained_layout=True)

    rms = np.array([r["wf_rms_rad"] for r in hrows], dtype=float)
    r_grid = np.linspace(0.08, 1.05, 160)
    poiss_curve = (r_grid**2 / (np.exp(r_grid**2) - 1.0)) ** 2

    # (a) Non-coronagraphic diffraction ceiling (4-8 l/D)
    ax = axes[0, 0]
    ax.plot(r_grid, poiss_curve, color=C_DARK, ls=":", lw=1.6, label=r"Poisson ceiling $(\sigma^2 / (e^{\sigma^2}-1))^2$")
    ax.plot(rms, [r["lin"]["4-8"] for r in hrows], "o--", color=C_ORANGE, lw=1.8, ms=5.5, label="Linear (deg 1)")
    ax.plot(rms, [r["poly2"]["4-8"] for r in hrows], "s-", color=C_BLUE, lw=2.3, ms=6.0, label="Hessian poly2 (deg 2)")
    ax.plot(rms, [r["poly2_plus_e1e2"]["4-8"] for r in hrows], "^-", color=C_PURPLE, lw=2.0, ms=5.8, label="poly2 + 2Re(E1* E2) [single cubic term]")
    ax.plot(rms, [r["quad2_exact"]["4-8"] for r in hrows], "D-", color=C_GREEN, lw=2.1, ms=5.2, label="Exact quad2 |E0+E1+E2|²")
    ax.plot(rms, [r["cub2_exact"]["4-8"] for r in hrows], "-", color="#0f766e", lw=1.5, alpha=0.8, label="Exact cub2 |E0..E3|²")
    ax.axvspan(0.08, 0.32, color="#dbeafe", alpha=0.35, zorder=0)
    ax.text(0.105, 0.48, "H-band ExAO\n(≤0.3 rad)", fontsize=7.8, color=C_BLUE, fontweight="bold")
    # Annotate cubic share at 0.5 and 0.7 rad
    for target_rms in (0.5, 0.7):
        row_t = next(r for r in hrows if abs(r["wf_rms_rad"] - target_rms) < 1e-6)
        y_p2 = row_t["poly2"]["4-8"]
        y_c = row_t["poly2_plus_e1e2"]["4-8"]
        sh = 100.0 * row_t["odd_error_share_4_8"]
        ax.annotate(
            "",
            xy=(target_rms, y_c),
            xytext=(target_rms, y_p2),
            arrowprops={"arrowstyle": "<->", "color": C_PURPLE, "lw": 1.3},
        )
        ax.text(
            target_rms + 0.025,
            0.5 * (y_p2 + y_c),
            f"{sh:.0f}% odd\n(deg 3)",
            fontsize=7.6,
            color=C_PURPLE,
            va="center",
            fontweight="bold",
        )
    ax.set_title("(a) Diffraction Ceiling in Halo (4–8 λ/D): Single Cubic Term Dominates")
    ax.set_xlabel("Wavefront Residual RMS σ [rad]")
    ax.set_ylabel("Held-Out Variance Explained R²")
    ax.set_xlim(0.07, 1.04)
    ax.set_ylim(0.0, 1.04)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    # (b) Ideal Coronagraph (E - E_mean) vs Non-Coronagraphic
    ax = axes[0, 1]
    ax.plot(rms, [r["poly2"]["4-8"] for r in hrows], "s--", color=C_BLUE, lw=1.7, ms=5.0, alpha=0.75, label="Unocculted poly2 (has pinned E0*E1)")
    ax.plot(rms, [r["coro_poly2"]["4-8"] for r in hrows], "o-", color=C_RED, lw=2.3, ms=6.0, label="Ideal Coro poly2 == aff2 |E1|² (rank-2)")
    ax.plot(rms, [r["coro_quad2"]["4-8"] for r in hrows], "D-", color=C_GREEN, lw=2.3, ms=5.5, label="Ideal Coro quad2 |E1+E2|²")
    ax.plot(rms, [r["coro_cub2"]["4-8"] for r in hrows], "^-", color="#0f766e", lw=1.7, ms=5.0, label="Ideal Coro cub2 |E1+E2+E3|²")
    ax.plot(r_grid, poiss_curve, color=C_DARK, ls=":", lw=1.4, label="Poisson speckle ceiling")
    for tr in (0.3, 0.5, 0.7):
        row_t = next(r for r in hrows if abs(r["wf_rms_rad"] - tr) < 1e-6)
        ax.annotate(
            f"{row_t['coro_poly2']['4-8']:.2f}",
            xy=(tr, row_t["coro_poly2"]["4-8"]),
            xytext=(tr - 0.03, row_t["coro_poly2"]["4-8"] - 0.11),
            fontsize=7.8,
            color=C_RED,
            fontweight="bold",
        )
        ax.annotate(
            f"{row_t['coro_quad2']['4-8']:.2f}",
            xy=(tr, row_t["coro_quad2"]["4-8"]),
            xytext=(tr + 0.02, row_t["coro_quad2"]["4-8"] + 0.03),
            fontsize=7.8,
            color=C_GREEN,
            fontweight="bold",
        )
    ax.set_title("(b) Ideal Coronagraph (4–8 λ/D): Rank-2 Structure vs. Lower poly2 R²")
    ax.set_xlabel("Wavefront Residual RMS σ [rad]")
    ax.set_ylabel("Held-Out Variance Explained R²")
    ax.set_xlim(0.07, 1.04)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    # (c) Fixed per-pixel regularized quad2 vs buggy joint L-BFGS in exp_channels.py
    ax = axes[1, 0]
    q_rms = np.array([r["wf_rms_rad"] for r in qrows], dtype=float)
    ax.plot(q_rms, [r["poly2_med"]["4-8"] for r in qrows], "s--", color=C_BLUE, lw=1.8, ms=5.5, label="Hessian polynomial (poly2)")
    ax.plot(q_rms, [r["quad2_old_buggy_med"]["4-8"] for r in qrows], "v--", color=C_ORANGE, lw=2.0, ms=6.2, label="Original exp_channels.py (joint L-BFGS + 1/α bug)")
    ax.plot(q_rms, [r["quad2_fixed_med"]["4-8"] for r in qrows], "o-", color=C_GREEN, lw=2.5, ms=6.5, label="Fixed per-pixel regularized quad2")
    ax.plot(q_rms, [r["quad2_exact_med"]["4-8"] for r in qrows], "D:", color=C_DARK, lw=1.8, ms=5.0, label="Theoretical exact quad2 ceiling (same 35 px)")
    for r in qrows:
        xr = r["wf_rms_rad"]
        if xr >= 0.5:
            y_old = r["quad2_old_buggy_med"]["4-8"]
            y_fix = r["quad2_fixed_med"]["4-8"]
            gain = 100.0 * (y_fix - y_old)
            txt = f"{gain:+.1f} pp" if xr < 0.9 else f"{gain:+.1f} pp\n(60k fr)"
            dx = 0.045 if xr < 0.9 else -0.135
            dy = -0.025 if xr == 0.5 else (-0.01 if xr == 0.7 else -0.05)
            ax.annotate(
                txt,
                xy=(xr, y_fix),
                xytext=(xr + dx, 0.5 * (y_old + y_fix) + dy),
                fontsize=7.8,
                color=C_GREEN if gain >= 0 else C_SLATE,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": C_GREEN if gain >= 0 else C_SLATE, "lw": 1.1},
            )
    ax.set_title("(c) Fixing quad2 Optimization (Radial Cut 4–8 λ/D Median R²)")
    ax.set_xlabel("Wavefront Residual RMS σ [rad]")
    ax.set_ylabel("Median Per-Pixel R² (4–8 λ/D)")
    ax.set_xlim(0.25, 1.06)
    ax.set_ylim(0.15, 1.04)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    # (d) Curing Modulated PyWFS PCA Ordering via PSF-Guided Passive PLS/CCA
    ax = axes[1, 1]
    ks = np.array([r["k_kept"] for r in trows], dtype=float)
    ax.plot(ks, [r["true_modes"]["core"] for r in trows], "^:", color=C_SLATE, lw=1.6, ms=5.5, label="Oracle true KL modes (core)")
    ax.plot(ks, [r["wfs_pca"]["core"] for r in trows], "s--", color=C_RED, lw=2.2, ms=6.2, label="Naive WFS-variance PCA (core — loses TT!)")
    ax.plot(ks, [r["psf_guided"]["core"] for r in trows], "o-", color=C_BLUE, lw=2.5, ms=6.5, label="Passive PSF-guided PLS/CCA (core)")
    ax.plot(ks, [r["wfs_pca"]["1.25-4"] for r in trows], "s:", color=C_ORANGE, lw=1.6, ms=5.0, alpha=0.85, label="Naive WFS-variance PCA (1.25–4 λ/D)")
    ax.plot(ks, [r["psf_guided"]["1.25-4"] for r in trows], "D-", color=C_GREEN, lw=2.1, ms=5.5, label="Passive PSF-guided PLS/CCA (1.25–4 λ/D)")
    ax.text(
        14,
        0.38,
        f"Modulated PyWFS (3 λ/D):\nmax/min sens = {psens['max_min_sens_ratio']:.1f}×\n"
        f"Tip/Tilt PCA ranks: {psens['tip_rank']} & {psens['tilt_rank']} / 79",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
        color="#991b1b",
    )
    ax.set_title("(d) Mode Truncation at 0.3 rad: Passive PSF-Guided Ranking Saves Core")
    ax.set_xlabel("Number of Kept WFS Modes K (of 80 Excited)")
    ax.set_ylabel("Held-Out PSF Variance Explained R²")
    ax.set_xlim(6, 84)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Root-Cause Diffraction Ceiling, Fixed Channel Optimization & Passive PSF-Guided Mode Ranking",
        fontsize=12.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig6_physics_ceiling_and_fixes.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig7_unified_control(
    out_dir: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]
) -> Path:
    """2x4 composite proving Unified Wavefront Control + OG Anchoring + PSFR from ONE (c, g, H)."""
    ctrl = meta["unified_control"]
    ha = ctrl["task_a_history"]
    hb = ctrl["task_b_history"]
    og = ctrl["task_c_og_anchor"]
    pidx = arrays["ctrl__pidx"]
    npb = int(ctrl["npb"])
    half_ld = float(ctrl["psf_half_ld"])
    ext = [-half_ld, half_ld, -half_ld, half_ld]

    fig, axes = plt.subplots(2, 4, figsize=(15.4, 7.8), constrained_layout=True)

    # Row 1: Non-coronagraphic NCPA phase recovery, Strehl convergence, OG anchoring
    phi_true = _pupil_image(arrays["ctrl_a__phi_ncpa_true"], pidx, npb)
    phi_rec = _pupil_image(arrays["ctrl_a__phi_ncpa_recovered"], pidx, npb)
    phi_res = _pupil_image(arrays["ctrl_a__phi_ncpa_residual"], pidx, npb)
    vlim = float(np.nanpercentile(np.abs(phi_true), 99.5))

    ax = axes[0, 0]
    im0 = ax.imshow(phi_true, cmap="RdBu_r", vmin=-vlim, vmax=vlim, origin="lower")
    ax.set_title(f"(a) Injected Static NCPA\n({ha[0]['ncpa_rms_rad']:.3f} rad RMS, WFS-blind)")
    ax.set_xticks([])
    ax.set_yticks([])
    cb0 = fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)
    cb0.set_label("Phase [rad]", fontsize=8.0)

    ax = axes[0, 1]
    im1 = ax.imshow(phi_rec, cmap="RdBu_r", vmin=-vlim, vmax=vlim, origin="lower")
    ax.set_title(f"(b) Passively Recovered NCPA\n(Residual: {ha[-1]['ncpa_rms_rad']:.3f} rad RMS)")
    ax.set_xticks([])
    ax.set_yticks([])
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label("Phase [rad]", fontsize=8.0)

    ax = axes[0, 2]
    its = [r["iter"] for r in ha]
    ax.plot(its, [100.0 * r["strehl_static"] for r in ha], "o-", color=C_BLUE, lw=2.3, ms=6.2, label="Static Strehl [%]")
    ax.plot(its, [100.0 * r["strehl_long_exp"] for r in ha], "s--", color=C_SKY, lw=1.9, ms=5.5, label="Long-exp Strehl [%]")
    ax.set_title("(c) Passive Newton Strehl Lock\n(a* = −½ H_core⁻¹ g_core)")
    ax.set_xlabel("Passive Telemetry Iteration")
    ax.set_ylabel("Strehl Ratio [%]", color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_xticks(its)
    ax.set_ylim(75, 102)
    ax.grid(True)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(its, [r["ncpa_rms_rad"] for r in ha], "D-", color=C_RED, lw=2.0, ms=5.5, label="NCPA RMS [rad]")
    ax2.set_ylabel("Residual NCPA [rad RMS]", color=C_RED)
    ax2.tick_params(axis="y", labelcolor=C_RED)
    ax2.set_ylim(0.0, 0.36)
    ax.text(
        1.28,
        79.2,
        f"Simultaneous PSFR:\ncore R² = {ha[-1]['psfr_r2_core']:.4f}\nhalo R² = {ha[-1]['psfr_r2_1p25_4']:.3f}",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
        color="#1e3a8a",
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.2, frameon=True, framealpha=0.92)

    ax = axes[0, 3]
    gt = np.array([r["g_true"] for r in og], dtype=float)
    gl = np.array([r["g_est_linear"] for r in og], dtype=float)
    gh = np.array([r["g_est_hessian"] for r in og], dtype=float)
    ax.plot([0.45, 1.20], [0.45, 1.20], ":", color=C_SLATE, lw=1.4, label="Exact 1:1")
    ax.plot(gt, gl, "o-", color=C_BLUE, lw=2.1, ms=6.0, label="From ||g_fit|| (linear)")
    ax.plot(gt, gh, "s--", color=C_GREEN, lw=2.1, ms=5.8, label="From √||H_fit|| (Hessian)")
    max_err_h = max(abs(r["err_pct_hessian"]) for r in og)
    ax.text(
        0.48,
        1.05,
        f"Max Hessian OG err:\n{max_err_h:.2f}% (no probes)",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ecfdf5", "edgecolor": "#6ee7b7"},
        color="#065f46",
    )
    ax.set_title("(d) Focal-Plane Optical-Gain\nAnchoring (WFS Scale Drift)")
    ax.set_xlabel("True WFS Optical Gain g_true")
    ax.set_ylabel("Recovered Gain g_hat")
    ax.set_xlim(0.46, 1.20)
    ax.set_ylim(0.46, 1.20)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

    # Row 2: Passive Coronagraphic Dark-Hole Nulling + Instantaneous Speckle Reconstruction
    c_bef = np.maximum(arrays["ctrl_b__coro_before_static"], 1e-9)
    c_aft = np.maximum(arrays["ctrl_b__coro_after_static"], 1e-9)
    c_inst_true = np.maximum(arrays["ctrl_b__coro_after_frame_true"], 1e-9)
    c_inst_pred = np.maximum(arrays["ctrl_b__coro_after_frame_pred"], 1e-9)
    vmax_c = max(float(c_bef.max()), 5e-3)
    norm_c = LogNorm(vmin=1e-6, vmax=vmax_c)

    def _add_dh_circles(axis: plt.Axes) -> None:
        for rad in (1.5, 6.0):
            circ = plt.Circle((0, 0), rad, fill=False, ec="#facc15", lw=1.1, ls="--", alpha=0.85)
            axis.add_patch(circ)

    ax = axes[1, 0]
    im_b = ax.imshow(c_bef, cmap="inferno", norm=norm_c, origin="lower", extent=ext)
    _add_dh_circles(ax)
    ax.set_title(f"(e) Coro Static DH Before\n(Mean 1.5–6 λ/D: {hb[0]['dh_static_contrast']:.2e})")
    ax.set_xlabel("x [λ/D]")
    ax.set_ylabel("y [λ/D]")

    ax = axes[1, 1]
    im_a = ax.imshow(c_aft, cmap="inferno", norm=norm_c, origin="lower", extent=ext)
    _add_dh_circles(ax)
    ratio_dh = hb[0]["dh_static_contrast"] / max(hb[-1]["dh_static_contrast"], 1e-12)
    ax.set_title(f"(f) Coro Static DH After 3× Newton\n({hb[-1]['dh_static_contrast']:.2e}, {ratio_dh:.0f}× deeper!)")
    ax.set_xlabel("x [λ/D]")
    ax.set_ylabel("y [λ/D]")
    cb_c = fig.colorbar(im_a, ax=[axes[1, 0], axes[1, 1]], fraction=0.025, pad=0.02)
    cb_c.set_label("Contrast (I / I_DL,peak)", fontsize=8.0)

    # (g) Split comparison: left half True instantaneous coro speckle frame, right half Hessian Rebuilt!
    ax = axes[1, 2]
    mid = c_inst_true.shape[1] // 2
    split_im = np.hstack([c_inst_true[:, :mid], c_inst_pred[:, mid:]])
    ax.imshow(split_im, cmap="inferno", norm=norm_c, origin="lower", extent=ext)
    _add_dh_circles(ax)
    ax.axvline(0.0, color="#ffffff", lw=1.2, ls="-")
    ax.text(-half_ld + 0.5, half_ld - 1.3, "TRUE", color="#ffffff", fontsize=8.2, fontweight="bold")
    ax.text(0.5, half_ld - 1.3, "REBUILT", color="#a7f3d0", fontsize=8.2, fontweight="bold")
    ax.set_title(f"(g) Simultaneous Coro Speckle\nRebuilt from WFS (DH R² = {hb[-1]['dh_speckle_r2']:.3f})")
    ax.set_xlabel("x [λ/D]")
    ax.set_ylabel("y [λ/D]")

    # (h) Dark-hole contrast convergence curve (log scale)
    ax = axes[1, 3]
    its_b = [r["iter"] for r in hb]
    ax.semilogy(its_b, [r["dh_static_contrast"] for r in hb], "o-", color=C_RED, lw=2.4, ms=6.5, label="Static NCPA DH contrast")
    ax.semilogy(its_b, [r["dh_le_contrast"] for r in hb], "s--", color=C_BLUE, lw=2.0, ms=5.8, label="Dynamic LE DH contrast (σ_turb=0.25)")
    ax.set_title("(h) Passive Coronagraphic DH\nConvergence (Zero DM Probes)")
    ax.set_xlabel("Passive Telemetry Iteration")
    ax.set_ylabel("Mean DH Contrast (1.5–6 λ/D)")
    ax.set_xticks(its_b)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)
    ax.annotate(
        f"{ratio_dh:.0f}× static\nsuppression",
        xy=(its_b[-1], hb[-1]["dh_static_contrast"]),
        xytext=(1.70, hb[-1]["dh_static_contrast"] * 22.0),
        fontsize=7.9,
        color=C_RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.2},
    )

    fig.suptitle(
        "Unified Wavefront Control & PSF Reconstruction from ONE Passively Learned Linear + Hessian Operator (Zero DM Probing)",
        fontsize=11.8,
        fontweight="bold",
    )
    out_path = out_dir / "fig7_unified_ncpa_and_coro_control.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig8_real_telemetry_validation(out_dir: Path, meta: dict[str, Any]) -> Path:
    """2x2 quantitative validation on real 30 s 3-stage Subaru AO3k+SCExAO telemetry."""
    rt = meta["real_telemetry"]
    ls = rt["lag_scan"]
    erows = rt["exposure_scaling"]
    ts = rt["timeseries_100ms"]
    cr = rt["cross_regime_transfer"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)

    # (a) Self-synchronization lag scan
    ax = axes[0, 0]
    lags = np.array(ls["lags_ms"], dtype=float)
    ax.plot(lags, ls["llowfs_to_nir_lin"], "o--", color=C_ORANGE, lw=1.8, ms=4.0, label="LLOWFS(14) → NIR PSF (Linear)")
    ax.plot(lags, ls["llowfs_to_nir_quad"], "s-", color=C_BLUE, lw=2.3, ms=4.5, label="LLOWFS(14) → NIR PSF (Hessian)")
    ax.plot(lags, ls["wfs2_to_vis_lin"], "^:", color=C_RED, lw=1.7, ms=4.0, label="WFS2(25) → Vis PSF (Linear ≈ 0!)")
    ax.plot(lags, ls["wfs2_to_vis_quad"], "D-", color=C_GREEN, lw=2.2, ms=4.2, label="WFS2(25) → Vis PSF (Hessian +0.45)")
    ax.axvline(rt["best_lag_llowfs_ms"], color=C_BLUE, ls=":", lw=1.2, alpha=0.8)
    ax.set_title("(a) Real 30 s Lag Scan: Hessian Survives EOF Whitening")
    ax.set_xlabel("Trial Lag τ (PSF lags WFS) [ms]")
    ax.set_ylabel("Held-Out R² (Top 15 PSF PCA Modes)")
    ax.set_ylim(-0.08, 0.62)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # (b) Multi-exposure scaling across Vis, NIR, and Lyot Coro
    ax = axes[0, 1]
    exps = sorted({int(r["exposure_ms"]) for r in erows})
    styles = (
        ("psf_vis_final", "Vis I (0.75 μm)", C_BLUE, "o"),
        ("psf_nir_final", "NIR H (1.65 μm)", C_GREEN, "s"),
        ("psf_nir_coro", "H Lyot Coro", C_RED, "D"),
    )
    for cam, lbl, col, mk in styles:
        sub = sorted([r for r in erows if r["camera"] == cam], key=lambda x: x["exposure_ms"])
        xs = [r["exposure_ms"] for r in sub]
        ax.plot(xs, [r["r2_struct_all"] for r in sub], f"{mk}-", color=col, lw=2.3, ms=6.2, label=f"{lbl}: Struct Quad (43 f.)")
        ax.plot(xs, [r["r2_lin_all"] for r in sub], f"{mk}--", color=col, lw=1.4, ms=4.5, alpha=0.55, label=f"{lbl}: Linear LLOWFS")
    # Also show coro 6-9.5 l/D outer halo
    sub_c = sorted([r for r in erows if r["camera"] == "psf_nir_coro"], key=lambda x: x["exposure_ms"])
    ax.plot(
        [r["exposure_ms"] for r in sub_c],
        [r["r2_struct_6_9p5"] for r in sub_c],
        "^:",
        color="#9f1239",
        lw=1.9,
        ms=5.5,
        label="Lyot Coro 6–9.5 λ/D (Struct Quad)",
    )
    ax.set_xscale("log")
    ax.set_xticks(exps)
    ax.set_xticklabels([f"{e}" for e in exps])
    ax.set_title("(b) Exposure Scaling: Multi-Sensor Quad Beats Linear")
    ax.set_xlabel("Science Exposure Time [ms] (exact 2 kHz feature averaging)")
    ax.set_ylabel("Held-Out Variance Explained R²")
    ax.set_ylim(-0.02, 1.32)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="upper center", fontsize=6.9, ncol=2, frameon=True, framealpha=0.94)

    # (c) 30 s held-out time-series tracking across R0 -> R1 -> R2 regimes
    ax = axes[1, 0]
    t_s = np.array(ts["t_s"], dtype=float)
    is_te = np.array(ts["is_test"], dtype=bool)
    nir_tr = np.array(ts["nir_peak_true"], dtype=float) / 1e3
    nir_pr = np.array(ts["nir_peak_pred"], dtype=float) / 1e3
    vis_tr = np.array(ts["vis_peak_true"], dtype=float) / 1e3
    vis_pr = np.array(ts["vis_peak_pred"], dtype=float) / 1e3

    ax.axvspan(0, 10, color="#f8fafc", alpha=0.8, zorder=0)
    ax.axvspan(10, 20, color="#fef2f2", alpha=0.45, zorder=0)
    ax.axvspan(20, 30, color="#ecfdf5", alpha=0.45, zorder=0)
    ax.text(5.0, 14.3, 'R0 (0.80")', ha="center", fontsize=8.0, color=C_SLATE, fontweight="bold")
    ax.text(15.0, 14.3, 'R1 (0.92", 1.35× wind)', ha="center", fontsize=8.0, color="#991b1b", fontweight="bold")
    ax.text(25.0, 14.3, 'R2 (0.56", 0.65× wind)', ha="center", fontsize=8.0, color="#065f46", fontweight="bold")

    ax.plot(t_s, nir_tr, color=C_DARK, lw=1.3, alpha=0.85, label="NIR H-band peak (True, 100 ms)")
    ax.plot(t_s, nir_pr, color=C_GREEN, lw=1.6, ls="--", label="NIR H-band peak (Rebuilt, 43-feat Quad)")
    ax.scatter(t_s[is_te], nir_pr[is_te], color=C_GREEN, s=16, zorder=5, edgecolor="white", lw=0.4, label="Held-out test blocks")
    ax.set_title("(c) 30 s Peak Intensity Tracking Across Seeing/Wind Regimes (100 ms Cadence)")
    ax.set_xlabel("Physical Simulation Time [s]")
    ax.set_ylabel("NIR H-Band Core Peak [kADU]")
    ax.set_xlim(0, 30)
    ax.set_ylim(8.2, 14.9)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # (d) Model Architecture & Cross-Regime Comparison at 100 ms
    ax = axes[1, 1]
    cams = ("psf_vis_final", "psf_nir_final", "psf_nir_coro")
    cam_labels = ("Vis PSF\n(0.75 μm)", "NIR PSF\n(1.65 μm)", "Lyot Coro\n(1.65 μm)")
    e100 = {r["camera"]: r for r in erows if r["exposure_ms"] == 100}
    x_pos = np.arange(len(cams))
    w = 0.20
    v_lin = [e100[c]["r2_lin_all"] for c in cams]
    v_str = [e100[c]["r2_struct_all"] for c in cams]
    v_ful = [e100[c]["r2_full_all"] for c in cams]
    v_corr = [cr[c]["peak_corr_r2"] for c in cams]

    b1 = ax.bar(x_pos - 1.5 * w, v_lin, width=w, color=C_ORANGE, label="Linear LLOWFS (15 f., Block-CV R²)")
    b2 = ax.bar(x_pos - 0.5 * w, v_str, width=w, color=C_BLUE, label="Struct Quad (43 f., Block-CV R²)")
    b3 = ax.bar(x_pos + 0.5 * w, v_ful, width=w, color=C_PURPLE, label="Full Hessian (134 f., Block-CV R²)")
    b4 = ax.bar(x_pos + 1.5 * w, v_corr, width=w, color=C_GREEN, label="Cross-Regime R0+R1→R2 Peak Corr r")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(h, 0.0) + 0.018,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )
    ax.set_title("(d) 100 ms Model Comparison & Cross-Regime Generalization (R0+R1 → R2)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cam_labels)
    ax.set_ylabel("Held-Out R² / Cross-Regime Correlation r")
    ax.set_ylim(0.0, 1.12)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Real 30 s 3-Stage Polychromatic Subaru AO3k + SCExAO Telemetry Validation (mV = mH = 8.0, 0.80\"→0.92\"→0.56\")",
        fontsize=11.6,
        fontweight="bold",
    )
    out_path = out_dir / "fig8_real_ao3k_scexao_validation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig9_real_reconstructions(
    out_dir: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]
) -> Path:
    """3x4 2D held-out 100 ms PSF & Coronagraph reconstructions from AO3k+SCExAO telemetry."""
    rt = meta["real_telemetry"]
    e100 = {r["camera"]: r for r in rt["exposure_scaling"] if r["exposure_ms"] == 100}

    rows_cfg = (
        ("psf_vis_final", "Vis I-band PSF (0.75 μm)", float(rt["roi_half_vis_ld"]), 1e-3),
        ("psf_nir_final", "NIR H-band PSF (1.65 μm)", float(rt["roi_half_nir_ld"]), 1e-3),
        ("psf_nir_coro", "H-band 3 λ/D Lyot Coro", float(rt["roi_half_nir_ld"]), 2e-2),
    )

    fig, axes = plt.subplots(3, 4, figsize=(13.6, 10.4), constrained_layout=True)
    col_titles = (
        "True Held-Out Frame (100 ms)",
        "Rebuilt (43-Feat Struct Quad)",
        "True − Mean PSF (Variation)",
        "Residual (True − Rebuilt)",
    )

    for r_i, (cam, label, half_ld, min_frac) in enumerate(rows_cfg):
        tr = arrays[f"real__{cam}_true"]
        pr = arrays[f"real__{cam}_pred"]
        mn = arrays[f"real__{cam}_mean"]
        diff_t = tr - mn
        res = tr - pr
        ext = [-half_ld, half_ld, -half_ld, half_ld]
        vmax = max(float(tr.max()), float(pr.max()), 1e-6)
        vmin = max(vmax * min_frac, 1e-4)
        dv = max(float(np.percentile(np.abs(diff_t), 99.5)), 1e-3)
        linth = max(dv * 0.08, 1e-4)

        norm_i = LogNorm(vmin=vmin, vmax=vmax)
        norm_d = SymLogNorm(linthresh=linth, vmin=-dv, vmax=dv)

        imgs = (
            (np.maximum(tr, vmin), "inferno", norm_i),
            (np.maximum(pr, vmin), "inferno", norm_i),
            (diff_t, "RdBu_r", norm_d),
            (res, "RdBu_r", norm_d),
        )
        for c_i, (arr, cmap, norm) in enumerate(imgs):
            ax = axes[r_i, c_i]
            im = ax.imshow(arr, cmap=cmap, norm=norm, origin="lower", extent=ext)
            if cam == "psf_nir_coro":
                circ = plt.Circle((0, 0), 3.0, fill=False, ec="#facc15", lw=1.0, ls="--", alpha=0.85)
                ax.add_patch(circ)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=10.0)
            if c_i == 0:
                r2_all = e100[cam]["r2_struct_all"]
                r2_lin = e100[cam]["r2_lin_all"]
                ax.set_ylabel(
                    f"{label}\nStruct Quad R²={r2_all:.3f}\n(Linear={r2_lin:.3f})\ny [λ/D]",
                    fontsize=8.6,
                    fontweight="bold",
                )
            else:
                ax.set_yticklabels([])
            if r_i == 2:
                ax.set_xlabel("x [λ/D]")
            else:
                ax.set_xticklabels([])
            if c_i in (1, 3):
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cb.set_label("ADU" if c_i == 1 else "ΔADU", fontsize=7.8)
                if c_i == 3:
                    cb.set_ticks([-dv, 0.0, dv])
                    cb.set_ticklabels([f"−{dv:.1g}", "0", f"+{dv:.1g}"])

    fig.suptitle(
        "Held-Out 100 ms 2D PSF & Coronagraphic Speckle Reconstructions on Real AO3k + SCExAO Telemetry",
        fontsize=11.8,
        fontweight="bold",
    )
    out_path = out_dir / "fig9_real_ao3k_psf_reconstructions.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_all_figures(
    out_dir: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]
) -> list[Path]:
    """Stage curated toy figures and render all new diagnostic/control/telemetry figures."""
    _set_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for src_name, dst_name in STAGED_TOY_FIGURES:
        src = ALGO_DIR / src_name
        dst = out_dir / dst_name
        if src.is_file():
            shutil.copy2(src, dst)
            written.append(dst)

    written.append(_plot_fig6_physics_ceiling_and_fixes(out_dir, meta))
    written.append(_plot_fig7_unified_control(out_dir, meta, arrays))
    written.append(_plot_fig8_real_telemetry_validation(out_dir, meta))
    written.append(_plot_fig9_real_reconstructions(out_dir, meta, arrays))
    return written
