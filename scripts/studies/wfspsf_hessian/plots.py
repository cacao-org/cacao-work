#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate publication-quality figures for the SCExAO Non-Modulated PyWFS (`mod = 0`, `Int` only)
Two-Channel Real+Imaginary (`I = (A_0 + e_R^T a)^2 + (e_I^T a)^2`) WFS-to-PSF Technical Report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm, PowerNorm, SymLogNorm  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C_BLUE = "#1d4ed8"
C_SKY = "#2563eb"
C_ORANGE = "#ea580c"
C_GREEN = "#059669"
C_RED = "#dc2626"
C_PURPLE = "#7c3aed"
C_SLATE = "#475569"
C_DARK = "#0f172a"
C_TEAL = "#0f766e"
C_ROSE = "#be123c"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.1,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.1,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "legend.fontsize": 7.3,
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


def _d_dh_polygon(
    r_in: float = 3.4, r_out: float = 5.8, x_min: float = 2.5, y_lim: float = 3.0, sign: float = 1.0
) -> np.ndarray:
    """Closed polygon tracing one side (`sign=+1` right, `sign=-1` left) of the SCExAO Lyot DH."""
    th_out = np.linspace(-np.arcsin(min(y_lim / r_out, 1.0)), np.arcsin(min(y_lim / r_out, 1.0)), 60)
    xo, yo = r_out * np.cos(th_out), r_out * np.sin(th_out)
    ok_o = xo >= x_min
    xo, yo = xo[ok_o], yo[ok_o]
    ys_in = np.linspace(yo[-1], yo[0], 60)
    xs_in = np.maximum(x_min, np.sqrt(np.maximum(r_in**2 - ys_in**2, 0.0)))
    pts_x = sign * np.concatenate([xo, xs_in])
    pts_y = np.concatenate([yo, ys_in])
    return np.column_stack([pts_x, pts_y])


def _plot_fig1_sensitivity_and_small_amp(out_dir: Path, meta: dict[str, Any]) -> Path:
    """2x2: (a) Joint Amp+Phase CRLB sensitivity, (b) WFE Breakdown Analysis (0.05-1.80 rad),
    (c) Breakdown Diagnostics (Strehl MAE & PyWFS saturation), (d) Mid/High-Order K-Scaling & Real-Time Latency."""
    un = meta["unmod_small_aberration"]
    sens = un["sensitivity"]
    bd_rows = un["wfe_breakdown_scan"]
    k_rows = un["gallery_0p4rad_1e5ph"]["k_scan"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), constrained_layout=True)

    # (a) Joint CRLB & Single-Mode Fisher sensitivity for BOTH m_k (amp) and n_l (phase) on SCExAO 120x120 mod=0 PyWFS
    ax = axes[0, 0]
    kl = np.array(sens["kl_index"], dtype=float)
    q_ph = float(sens["quantum_limit_phase_sqrt2"])
    q_amp = float(sens["quantum_limit_amp_2"])
    s0f = sens["mod0_full"]
    s0p = sens["mod0_4pup"]
    ax.axhline(q_amp, color=C_SLATE, ls=":", lw=1.3, label="Amp quantum bound = 2.00")
    ax.axhline(q_ph, color=C_DARK, ls=":", lw=1.5, label=f"Phase quantum bound √2 = {q_ph:.3f}")
    ax.plot(
        kl,
        s0f["sm_crlb"],
        "-",
        color=C_BLUE,
        lw=2.4,
        label=f"Full 120×120 Real/Amp m_k CRLB (med {s0f['median_sm_crlb']:.2f})",
    )
    ax.plot(
        kl,
        s0f["sn_crlb"],
        "-",
        color=C_TEAL,
        lw=2.4,
        label=f"Full 120×120 Imag/Phase n_l CRLB (med {s0f['median_sn_crlb']:.2f}, TT {s0f['tip_sn_crlb']:.2f})",
    )
    ax.plot(
        kl,
        s0f["sn_single"],
        ":",
        color=C_PURPLE,
        lw=1.9,
        label=f"Full 120×120 Single-Mode Phase n_l (TT {s0f['tip_sn_single']:.2f} = {100*s0f['tip_sn_single']/q_ph:.1f}% √2)",
    )
    ax.plot(
        kl,
        s0p["sn_single"],
        "--",
        color=C_ORANGE,
        lw=1.8,
        label=f"4-Pupils Only Phase n_l (no diamond, def {s0p['defocus_sn_single']:.2f})",
    )
    def_boost = 100.0 * (s0f["defocus_sn_single"] / max(s0p["defocus_sn_single"], 1e-9) - 1.0)
    ax.annotate(
        f"SCExAO mod=0 Joint 40m + 40n:\n"
        f"Balanced CRLB: m={s0f['median_sm_crlb']:.2f}, n={s0f['median_sn_crlb']:.2f}\n"
        f"m–n cross-talk cos = {s0f['cross_cos_median']:.3f}\n"
        f"Central diamond: +{def_boost:.0f}% defocus!",
        xy=(2.0, s0f["defocus_sn_single"]),
        xytext=(12.0, 0.24),
        fontsize=7.3,
        fontweight="bold",
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
        arrowprops={"arrowstyle": "->", "color": C_ORANGE, "lw": 1.2},
    )
    ax.set_title("(a) Joint Amp (m_k) + Phase (n_l) Sensitivity (SCExAO 120×120 mod=0)")
    ax.set_xlabel("Subaru Kolmogorov KL Mode Index (0,1 = Tip/Tilt; 2 = Defocus; K_m=K_n=40)")
    ax.set_ylabel("Photon-Weighted Sensitivity (Fisher / CRLB)")
    ax.set_xlim(-0.8, 40.0)
    ax.set_ylim(0.0, 2.15)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.93)

    # (b) WFE Breakdown Analysis (sigma_tot = 0.05..1.80 rad, Strehl 99% -> 7%, Realistic Low+Mid+High WFE)
    ax = axes[0, 1]
    sig = np.array([r["wf_rms_rad"] for r in bd_rows], dtype=float)
    ax.axvspan(0.0, 0.50, color="#ecfdf5", alpha=0.55, zorder=0)
    ax.axvspan(0.50, 1.00, color="#fffbeb", alpha=0.55, zorder=0)
    ax.axvspan(1.00, 1.85, color="#fef2f2", alpha=0.55, zorder=0)
    ax.axhline(0.50, color=C_SLATE, ls=":", lw=1.2)
    ax.plot(sig, [r["noisy_1e5"]["core"] for r in bd_rows], "o-", color=C_DARK, lw=2.4, ms=5.4, label="10⁵ ph/fr: Core (<1.25 λ/D)")
    ax.plot(sig, [r["noisy_1e5"]["1.25-4"] for r in bd_rows], "s-", color=C_BLUE, lw=2.5, ms=5.6, label="10⁵ ph/fr: Inner Halo (1.25–4 λ/D)")
    ax.plot(sig, [r["noisy_1e5"]["4-8"] for r in bd_rows], "D-", color=C_GREEN, lw=2.3, ms=5.2, label="10⁵ ph/fr: Mid Halo (4–8 λ/D)")
    ax.plot(sig, [r["noisy_1e5"]["lyot_3p5_8"] for r in bd_rows], "^-", color=C_PURPLE, lw=2.1, ms=5.2, label="10⁵ ph/fr: IP-S 170 μm Cone Coro (3.5–8 λ/D)")
    ax.plot(sig, [r["noiseless"]["1.25-4"] for r in bd_rows], "--", color=C_SKY, lw=1.5, alpha=0.85, label="Noiseless optical limit (1.25–4 λ/D)")
    ax.plot(sig, [r["noiseless"]["4-8"] for r in bd_rows], ":", color=C_TEAL, lw=1.6, alpha=0.85, label="Noiseless optical limit (4–8 λ/D)")
    ax.text(0.24, 0.04, "ExAO\nRegime\n(SR≥80%)", ha="center", fontsize=7.0, color="#065f46", fontweight="bold")
    ax.text(0.75, 0.04, "Transition\n(SR 40–80%)", ha="center", fontsize=7.0, color="#92400e", fontweight="bold")
    ax.text(1.42, 0.72, "Breakdown\n(SR < 40%)", ha="center", fontsize=7.2, color="#991b1b", fontweight="bold")
    ax.set_title("(b) WFE Breakdown Analysis (Low+Mid+High WFE, K=200)")
    ax.set_xlabel("Total Wavefront RMS σ_tot [rad eq.]  (Low+Mid 0.5–10 λ/D + High 10–28 λ/D)")
    ax.set_ylabel("Held-Out PSF / Lyot R²")
    ax.set_xlim(0.0, 1.85)
    ax.set_ylim(-0.08, 1.05)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.4, frameon=True, framealpha=0.93)

    # Top secondary axis showing Mean Strehl Ratio vs sigma_tot
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    top_idxs = [0, 2, 3, 4, 5, 6, 7, 8, 9]
    ax_top.set_xticks([bd_rows[i]["wf_rms_rad"] for i in top_idxs])
    ax_top.set_xticklabels([f"{100.0 * bd_rows[i]['mean_strehl']:.0f}%" for i in top_idxs], fontsize=7.2)
    ax_top.set_xlabel("Mean Strehl Ratio", fontsize=7.8, labelpad=3)
    ax_top.spines["right"].set_visible(False)

    # (c) Breakdown Mechanism: Non-Modulated PyWFS Linear Recoverability vs. Strehl MAE
    ax = axes[1, 0]
    ax.axvspan(0.0, 0.50, color="#ecfdf5", alpha=0.55, zorder=0)
    ax.axvspan(0.50, 1.00, color="#fffbeb", alpha=0.55, zorder=0)
    ax.axvspan(1.00, 1.85, color="#fef2f2", alpha=0.55, zorder=0)
    l1 = ax.plot(sig, [r["noiseless"]["wfs_r2_phi"] for r in bd_rows], "o--", color=C_TEAL, lw=1.8, ms=4.8, label="PyWFS Phase Linearity R²(φ) [Noiseless]")
    l2 = ax.plot(sig, [r["noisy_1e5"]["wfs_r2_phi"] for r in bd_rows], "o-", color=C_BLUE, lw=2.4, ms=5.5, label="PyWFS Phase Linearity R²(φ) [10⁵ ph/fr]")
    l3 = ax.plot(sig, [r["noisy_1e5"]["wfs_r2_amp"] for r in bd_rows], "s-", color=C_GREEN, lw=2.1, ms=5.0, label="PyWFS Amp Linearity R²(α) [10⁵ ph/fr]")
    ax.set_title("(c) Why It Breaks Down: PyWFS Saturation & Strehl MAE")
    ax.set_xlabel("Total Wavefront RMS σ_tot [rad eq.]")
    ax.set_ylabel("PyWFS Linear Pupil Recovery R²", color=C_BLUE)
    ax.set_xlim(0.0, 1.85)
    ax.set_ylim(-0.02, 1.24)
    ax.grid(True)

    ax2 = ax.twinx()
    l4 = ax2.plot(sig, [r["noisy_1e5"]["sr_mae_pp"] for r in bd_rows], "D-", color=C_RED, lw=2.2, ms=5.4, label="Strehl MAE [pp] (10⁵ ph, right)")
    l5 = ax2.plot(sig, [r["noiseless"]["sr_mae_pp"] for r in bd_rows], "^:", color=C_ORANGE, lw=1.7, ms=4.8, label="Strehl MAE [pp] (Noiseless, right)")
    ax2.set_ylabel("Per-Frame Strehl MAE [percentage points]", color=C_RED)
    ax2.set_ylim(0.0, max(r["noisy_1e5"]["sr_mae_pp"] for r in bd_rows) * 1.44)
    ax2.spines["top"].set_visible(False)
    lines = l1 + l2 + l3 + l4 + l5
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper center", ncol=2, fontsize=6.3, frameon=True, framealpha=0.94)

    # (d) Realistic Mid+High-Order PCA K-Scaling (K = 40..320) & Real-Time CPU Latency
    ax = axes[1, 1]
    ks = np.array([r["k_modes"] for r in k_rows], dtype=float)
    p1 = ax.plot(ks, [r["core"] for r in k_rows], "o-", color=C_DARK, lw=2.3, ms=5.4, label="Core (<1.25 λ/D)")
    p2 = ax.plot(ks, [r["1.25-4"] for r in k_rows], "s-", color=C_BLUE, lw=2.5, ms=5.8, label="Inner Halo (1.25–4)")
    p3 = ax.plot(ks, [r["4-8"] for r in k_rows], "D-", color=C_GREEN, lw=2.3, ms=5.4, label="Mid Halo (4–8 λ/D)")
    p4 = ax.plot(ks, [r["8-11.6"] for r in k_rows], "^-", color=C_PURPLE, lw=2.1, ms=5.2, label="Outer Halo (8–11.6)")
    ax.set_title("(d) Mid+High-Order K-Scaling & Real-Time Latency (σ=0.40, 10⁵ ph)")
    ax.set_xlabel("WFS PCA Modes K  (Params/px = 2K + 1)")
    ax.set_ylabel("Held-Out PSF Variance Explained R²")
    ax.set_xlim(30, 332)
    ax.set_ylim(-0.06, 1.06)
    ax.grid(True)

    ax_rt = ax.twinx()
    p5 = ax_rt.plot(ks, [r["ms_per_frame"] for r in k_rows], "v--", color=C_RED, lw=2.0, ms=5.2, label="CPU Latency [ms] (right)")
    p6 = [ax_rt.axhline(0.50, color=C_ORANGE, ls=":", lw=1.6, label="2 kHz Budget (0.50 ms)")]
    ax_rt.set_ylabel("Real-Time Inference Latency [ms / frame]", color=C_RED)
    ax_rt.set_ylim(-0.02, 0.62)
    ax_rt.spines["top"].set_visible(False)
    plines = p1 + p2 + p3 + p4 + p5 + p6
    ax.legend(plines, [ln.get_label() for ln in plines], loc="center right", bbox_to_anchor=(0.99, 0.56), ncol=2, fontsize=6.1, frameon=True, framealpha=0.95)

    fig.suptitle(
        "SCExAO mod=0 Int Two-Channel Model (A₀, e_R, e_I): Joint Sensitivity, WFE Breakdown & Real-Time High-Order Scaling",
        fontsize=11.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig1_unmod_sensitivity_and_small_amp.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig2_photon_noise_and_sync(out_dir: Path, meta: dict[str, Any]) -> Path:
    """2x2: (a) Two-Channel Sample Efficiency & Real-Time Throughput, (b) Photon-Noise Whitening (mod=0 Int), (c) Wiener, (d) Self-sync."""
    un = meta["unmod_small_aberration"]
    se_mh = un["sample_efficiency_midhigh"]
    se_lo = un["sample_efficiency"]
    prows = [r for r in un["photon_noise_0p2rad"] if r["photons_per_frame"] > 0]
    wrows = un["wiener_ts_0p2rad"]
    sy = un["sync_faint_mod0"]
    rt_gal = un["gallery_0p4rad_1e5ph"]["realtime"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.1), constrained_layout=True)

    # (a) Two-Channel Sample-Efficiency Convergence (Mid+High-Order K=200 & Low-Order K=80, ZERO Full Hessian!)
    ax = axes[0, 0]
    ntr_mh = np.array([r["n_tr"] for r in se_mh], dtype=float)
    ntr_lo = np.array([r["n_tr"] for r in se_lo], dtype=float)
    ax.semilogx(ntr_mh, [r["core"] for r in se_mh], "o-", color=C_DARK, lw=2.3, ms=5.6, label="Mid+High WFE K=200 (401 p/px): Core")
    ax.semilogx(ntr_mh, [r["1.25-4"] for r in se_mh], "s-", color=C_BLUE, lw=2.6, ms=6.2, label="Mid+High WFE K=200 (σ=0.40, 10⁵ ph): 1.25–4 λ/D")
    ax.semilogx(ntr_mh, [r["4-8"] for r in se_mh], "D-", color=C_GREEN, lw=2.3, ms=5.6, label="Mid+High WFE K=200 (σ=0.40, 10⁵ ph): 4–8 λ/D")
    ax.semilogx(ntr_lo, [r["s04_2ch"]["1.25-4"] for r in se_lo], "^--", color=C_SKY, lw=1.9, ms=5.0, label="Low-Order K=80 (161 p/px, σ=0.40): 1.25–4 λ/D")
    ax.semilogx(ntr_lo, [r["s02_2ch"]["1.25-4"] for r in se_lo], "v:", color=C_PURPLE, lw=1.9, ms=5.0, label="Low-Order K=80 (161 p/px, σ=0.20, 10⁴ ph): 1.25–4")
    r2k_mh = next(r for r in se_mh if int(r["n_tr"]) == 2000)
    r4k_mh = next(r for r in se_mh if int(r["n_tr"]) == 4000)
    ax.annotate(
        f"Real-time Two-Channel (mod=0 Int):\n"
        f"Inference (K=280): {rt_gal['ms_per_frame']:.2f} ms/fr ({rt_gal['rate_hz']/1e3:.1f} kHz!)\n"
        f"Mid+High K=200 (σ=0.40):\n"
        f"  2k fr (1 s): 1.25–4 = {r2k_mh['1.25-4']:.3f} ({r2k_mh['fit_time_s']:.1f} s fit)\n"
        f"  4k fr (2 s): 1.25–4 = {r4k_mh['1.25-4']:.3f} ({r4k_mh['fit_time_s']:.1f} s fit)",
        xy=(2000.0, r2k_mh["1.25-4"]),
        xytext=(1850.0, 0.28),
        fontsize=6.8,
        fontweight="bold",
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.2},
    )
    ax.set_title("(a) Two-Channel Sample Efficiency & Real-Time Throughput")
    ax.set_xlabel("Training Frames N_tr  (2,000 fr = 1.0 s @ 2 kHz)")
    ax.set_ylabel("Held-Out PSF Variance Explained R²")
    ax.set_ylim(-0.04, 1.05)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.93)

    # (b) SCExAO mod=0 Int Photon-Noise Scaling (Two-Channel Whitened Int vs Raw Unweighted Int)
    ax = axes[0, 1]
    nph = np.array([r["photons_per_frame"] for r in prows], dtype=float)
    ax.semilogx(nph, [r["mod0_2ch"]["core"] for r in prows], "o-", color=C_DARK, lw=2.3, ms=5.8, label="Two-Channel Whitened Int: Core (<1.25 λ/D)")
    ax.semilogx(nph, [r["mod0_2ch"]["1.25-4"] for r in prows], "s-", color=C_BLUE, lw=2.6, ms=6.4, label="Two-Channel Whitened Int: 1.25–4 λ/D")
    ax.semilogx(nph, [r["mod0_raw"]["1.25-4"] for r in prows], "D:", color=C_ORANGE, lw=2.1, ms=5.4, label="Raw Unweighted Int: 1.25–4 λ/D (no 1/√I_ref)")
    ax.semilogx(nph, [r["mod0_2ch"]["4-8"] for r in prows], "o-", color=C_GREEN, lw=2.2, ms=5.4, label="Two-Channel Whitened Int: 4–8 λ/D")
    ax.semilogx(nph, [r["mod0_2ch"]["lyot_3p5_8"] for r in prows], "^--", color=C_PURPLE, lw=2.0, ms=5.2, label="Two-Channel Whitened Int: IP-S 170 μm Cone")
    r3k_p = next(r for r in prows if r["photons_per_frame"] == 3e3)
    r1e4_p = next(r for r in prows if r["photons_per_frame"] == 1e4)
    g_wh = 100.0 * (r3k_p["mod0_2ch"]["1.25-4"] - r3k_p["mod0_raw"]["1.25-4"])
    ax.annotate(
        f"1/√I_ref Photon Whitening:\n"
        f"+{g_wh:.1f} pp gain @ 3,000 ph/fr\n"
        f"@ 10⁴ ph/fr: 1.25–4 R² = {r1e4_p['mod0_2ch']['1.25-4']:.3f}",
        xy=(3e3, r3k_p["mod0_2ch"]["1.25-4"]),
        xytext=(1.15e3, 0.04),
        fontsize=7.1,
        fontweight="bold",
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.2},
    )
    ax.set_title("(b) SCExAO mod=0 Int Photon-Noise Scaling (σ_tot = 0.20)")
    ax.set_xlabel("Photons per WFS Frame (total)")
    ax.set_ylabel("Held-Out PSF / Lyot R²")
    ax.set_ylim(-0.04, 1.05)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.93)

    # (c) Faint-star Wiener temporal denoising on joint amp+phase SCExAO mod=0 stream
    ax = axes[1, 0]
    wnph = np.array([r["photons_per_frame"] for r in wrows], dtype=float)
    ax.semilogx(wnph, [r["raw"]["core"] for r in wrows], "o--", color=C_SKY, lw=1.6, ms=5.0, alpha=0.75, label="Raw mod=0 Int (core)")
    ax.semilogx(wnph, [r["wiener"]["core"] for r in wrows], "o-", color=C_BLUE, lw=2.4, ms=6.2, label="Wiener-smoothed mod=0 Int (core)")
    ax.semilogx(wnph, [r["raw"]["1.25-4"] for r in wrows], "s--", color=C_ORANGE, lw=1.7, ms=5.0, label="Raw mod=0 Int (1.25–4 λ/D)")
    ax.semilogx(wnph, [r["wiener"]["1.25-4"] for r in wrows], "s-", color=C_GREEN, lw=2.4, ms=6.2, label="Wiener-smoothed mod=0 Int (1.25–4 λ/D)")
    ax.semilogx(wnph, [r["raw"]["4-8"] for r in wrows], "^:", color=C_RED, lw=1.5, ms=4.8, alpha=0.75, label="Raw mod=0 Int (4–8 λ/D)")
    ax.semilogx(wnph, [r["wiener"]["4-8"] for r in wrows], "^-", color=C_PURPLE, lw=2.2, ms=5.8, label="Wiener-smoothed mod=0 Int (4–8 λ/D)")
    r3k = next(r for r in wrows if r["photons_per_frame"] == 3e3)
    ax.annotate(
        f"3k ph/fr (1.25–4 λ/D):\n{r3k['raw']['1.25-4']:.2f} → {r3k['wiener']['1.25-4']:.2f}",
        xy=(3e3, r3k["wiener"]["1.25-4"]),
        xytext=(5.2e3, 0.28),
        fontsize=7.6,
        fontweight="bold",
        color=C_GREEN,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ecfdf5", "edgecolor": "#6ee7b7"},
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 1.2},
    )
    ax.set_title("(c) Faint-Star Temporal Wiener Denoising (15m+15n)")
    ax.set_xlabel("Photons per WFS Frame (total)")
    ax.set_ylabel("Held-Out PSF Variance Explained R²")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.93)

    # (d) Faint SCExAO mod=0 self-synchronization lag scan on joint amp+phase stream
    ax = axes[1, 1]
    cdict = sy["curves"]
    dlags = np.array(cdict["lags_offset_fr"], dtype=float)
    for m_exp, col in ((1, C_SKY), (4, C_BLUE), (16, C_DARK)):
        srow = next(s for s in sy["summary"] if int(s["exposure_wfs_fr"]) == m_exp)
        ax.plot(
            dlags,
            cdict[f"exp{m_exp}_r2"],
            lw=2.2,
            color=col,
            label=f"Exp = {m_exp:2d} WFS fr (err = {srow['lag_err_fr']:+.3f} fr, R² = {srow['peak_r2']:.3f})",
        )
    ax.axvline(0.0, color=C_SLATE, ls=":", lw=1.3)
    ax.set_title("(d) Sub-Frame Self-Sync (Eq.6, Joint Amp+Phase @ 10⁴ ph/fr)")
    ax.set_xlabel("Trial Lag − True Lag [WFS frames]")
    ax.set_ylabel("Held-Out R² (Top 15 PSF PCA Modes)")
    ax.set_ylim(-0.02, 1.24)
    ax.grid(True)
    ax.legend(loc="upper center", fontsize=7.3, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Two-Channel (A₀, e_R, e_I) Sample Efficiency, Photon-Noise Whitening, Wiener Denoising & Self-Sync (mod=0 Int)",
        fontsize=11.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig2_unmod_photon_noise_breakthrough.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig3_unmod_psfr_gallery(
    out_dir: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]
) -> Path:
    """4x6 visual gallery on Subaru pupil (Phase + Amp) & SCExAO 120x120 mod=0 Int PyWFS at sigma_tot=0.40, 1e5 ph/fr:
    side-by-side True PSF, Reconstructed PSF (Two-Channel 2K+1), and Difference, with Strehl per sample."""
    un = meta["unmod_small_aberration"]
    gmeta = un["gallery_0p4rad_1e5ph"]
    nph_gal = float(gmeta["photons_per_frame"])
    k_gal = int(gmeta["k_modes"])
    alpha = arrays["gal__alpha"]
    phi = arrays["gal__phi"]
    pidx = arrays["gal__pidx"]
    npb = int(un["npb"])
    half = float(un["psf_half_ld"])
    psf_t = arrays["gal__psf_true"]
    pred_2ch = arrays["gal__pred_2ch"]
    wfs0 = arrays["gal__wfs_mod0"]
    sr_true = arrays["gal__sr_true"]
    sr_pred = arrays["gal__sr_pred_2ch"]

    nshow = len(psf_t)
    ext = [-half, half, -half, half]
    vphi = float(np.percentile(np.abs(phi), 99.5))
    vamp = float(np.percentile(np.abs(alpha), 99.5))
    diff_2ch = psf_t - pred_2ch
    vres = max(float(np.percentile(np.abs(diff_2ch), 99.8)), 1.0e-2)
    w_vmax = float(np.percentile(wfs0 * nph_gal, 99.2))
    norm_wfs = PowerNorm(gamma=0.55, vmin=0.0, vmax=max(w_vmax, 1.0))

    fig, axes = plt.subplots(nshow, 6, figsize=(15.4, 10.6), constrained_layout=True)
    rt = gmeta["realtime"]
    titles = (
        f"Phase φ [rad]\n(Low+Mid+High, σ={gmeta['sigma_n_phi']:.2f})",
        f"Amplitude α\n(Low+Mid+High, σ={gmeta['sigma_m_amp']:.2f})",
        "SCExAO mod=0 Int PyWFS\n(120×120, 10⁵ ph)",
        "True Subaru PSF\n(DL Peak = 1.0)",
        f"Rebuilt: Two-Channel K={k_gal}\n({rt['ms_per_frame']:.2f} ms/fr = {rt['rate_hz']/1e3:.1f} kHz)",
        "Difference\n(True − Rebuilt)",
    )
    norm_psf = LogNorm(vmin=1e-5, vmax=1.0)
    norm_res = SymLogNorm(linthresh=1.0e-3, vmin=-vres, vmax=vres)

    for i in range(nshow):
        st = gmeta["samples"][i]
        im_phi = _pupil_image(phi[i], pidx, npb)
        im_amp = _pupil_image(alpha[i], pidx, npb)
        w_ph = np.maximum(wfs0[i] * nph_gal, 0.0)

        panels = (
            (im_phi, "RdBu_r", None, -vphi, vphi, False),
            (im_amp, "PiYG", None, -vamp, vamp, False),
            (w_ph, "magma", norm_wfs, None, None, False),
            (np.maximum(psf_t[i], 1e-5), "inferno", norm_psf, None, None, True),
            (np.maximum(pred_2ch[i], 1e-5), "inferno", norm_psf, None, None, True),
            (diff_2ch[i], "RdBu_r", norm_res, None, None, True),
        )
        for j, (arr, cmap, norm, vmin, vmax, is_psf) in enumerate(panels):
            ax = axes[i, j]
            if norm is not None:
                im = ax.imshow(arr, cmap=cmap, norm=norm, origin="lower", extent=ext if is_psf else None)
            else:
                im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
            if i == 0:
                ax.set_title(titles[j], fontsize=9.1)
            if not is_psf:
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                if i < nshow - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel("x [λ/D]", fontsize=8.0)
                if j > 3:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel("y [λ/D]", fontsize=8.0)
            # Overlay Strehl Ratio on True & Rebuilt PSF, and Halo R^2 on Difference!
            if j == 3:
                ax.text(
                    -half + 0.6,
                    half - 1.7,
                    f"SR = {100.0 * float(sr_true[i]):.1f}%",
                    color="#ffffff",
                    fontsize=8.3,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": "#0f172a", "edgecolor": "none", "alpha": 0.72},
                )
            elif j == 4:
                ax.text(
                    -half + 0.6,
                    half - 1.7,
                    f"SR = {100.0 * float(sr_pred[i]):.1f}%",
                    color="#a7f3d0",
                    fontsize=8.3,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": "#0f172a", "edgecolor": "none", "alpha": 0.72},
                )
            elif j == 5:
                ax.text(
                    -half + 0.6,
                    half - 1.7,
                    f"Halo R² = {100.0 * st['r2_halo_2ch']:.1f}%",
                    color="#065f46",
                    fontsize=7.8,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ecfdf5", "edgecolor": "#a7f3d0", "alpha": 0.90},
                )
            if j == 0:
                ax.set_ylabel(
                    f"Sample {i + 1}\n"
                    f"True SR: {100.0 * st['sr_true']:.1f}%\n"
                    f"Rec SR:  {100.0 * st['sr_pred_2ch']:.1f}%",
                    fontsize=8.2,
                    fontweight="bold",
                )
            if i == nshow - 1 and j in (0, 1, 2, 4, 5):
                cb_ax = axes[:, j] if j in (0, 1, 2, 5) else axes[:, 3:5]
                cb = fig.colorbar(im, ax=cb_ax, orientation="horizontal", fraction=0.024, pad=0.04)
                lbl = (
                    "Phase [rad]"
                    if j == 0
                    else (
                        "Amp α"
                        if j == 1
                        else (
                            "WFS ph/px (γ=0.55)"
                            if j == 2
                            else ("Intensity / DL Peak (Same Scale)" if j == 4 else "Difference (True − Rebuilt)")
                        )
                    )
                )
                cb.set_label(lbl, fontsize=7.6)
                if j == 2 and w_vmax >= 35.0:
                    cb.set_ticks([0.0, 5.0, 15.0, 30.0, float(int(round(w_vmax)))])
                elif j == 5:
                    cb.set_ticks([-vres, 0.0, vres])
                    cb.set_ticklabels([f"−{vres:.2g}", "0", f"+{vres:.2g}"])

    fig.suptitle(
        f"Realistic Low+Mid+High-Order WFE SCExAO mod=0 Int PSFR Gallery (σ_tot = 0.40, 10⁵ ph/fr, Mean SR = {100.0 * gmeta['mean_strehl']:.1f}%, {rt['rate_hz']/1e3:.1f} kHz Real-Time)",
        fontsize=10.7,
        fontweight="bold",
    )
    out_path = out_dir / "fig3_unmod_psfr_gallery_0p4rad_1e5ph.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig4_scexao_hessian_channels(out_dir: Path, meta: dict[str, Any]) -> Path:
    """1x3 E0-Aligned Channel Structure (Eqs. 2-5): Rank-2 -> Rank-1 Residual S_perp on Subaru PSF & IP-S 170 um Cone."""
    ch = meta["unmod_small_aberration"]["channels"]
    cp = ch["psf"]
    cl = ch["lyot"]
    rep = ch["rep_spectra"]

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.8), constrained_layout=True)

    # (a) Rank-2 H -> Rank-1 Residual (H - g g^T / 4c) Eigenvalue Collapse across Subaru PSF Radius
    ax = axes[0]
    rp = np.array(cp["r_ld"], dtype=float)
    ax.semilogy(rp, cp["lam1_H"], ".", color=C_BLUE, ms=4.2, alpha=0.78, label="λ₁⁺(H) (1st channel)")
    ax.semilogy(rp, cp["lam2_H"], ".", color=C_GREEN, ms=4.2, alpha=0.78, label="λ₂⁺(H) (2nd channel)")
    ax.semilogy(rp, cp["lam1_Sperp"], "x", color=C_PURPLE, ms=3.5, alpha=0.55, label="λ₁⁺(H − e_R e_Rᵀ) = e_I e_Iᵀ (Rank 1!)")
    ax.semilogy(rp, cp["lam2_Sperp"], ".", color=C_ORANGE, ms=3.5, alpha=0.60, label="|λ₂(H − e_R e_Rᵀ)| (residual floor)")
    ax.set_title("(a) Rank-2 H → Rank-1 Imag Channel e_I e_Iᵀ = H − e_R e_Rᵀ")
    ax.set_xlabel("Angular Separation r [λ/D] (Subaru PSF, 20m + 20n)")
    ax.set_ylabel("Passive Hessian Eigenvalue Magnitude")
    ax.set_xlim(-0.2, 10.6)
    ax.set_ylim(1e-7, 2.0)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.93)

    # (b) Normalized Eigenvalue Spectra (K = 40): Exact Rank-2 vs Passive H_fit vs Rank-1 e_I e_I^T
    ax = axes[1]
    idx_ev = np.arange(1, len(rep["psf4p5_fit_H"]) + 1)
    for key, lbl, clr, ls in (
        ("psf4p5_exact_S", "Exact Eq.(5b) e_R e_Rᵀ + e_I e_Iᵀ (Rank 2)", C_DARK, ":"),
        ("psf4p5_fit_H", "Passive H_fit (PSF 4.5 λ/D, Rank 2)", C_BLUE, "-"),
        ("psf4p5_fit_Sperp", "Residual H_fit − e_R e_Rᵀ (Rank 1 = e_I!)", C_PURPLE, "-"),
        ("lyot5p0_fit_Sperp", "IP-S Cone 5.0 λ/D Residual e_I e_Iᵀ (Rank 1!)", C_GREEN, "--"),
        ("psf4p5_purephase_H", "Pure-Phase H = S + T (T < 0 tail)", C_RED, "-."),
    ):
        vals = np.array(rep[key], dtype=float)
        ax.plot(
            idx_ev,
            np.maximum(np.abs(vals) / max(np.max(np.abs(vals)), 1e-12), 1e-5),
            ls,
            color=clr,
            lw=2.0,
            label=lbl,
        )
    ax.set_yscale("log")
    ax.axvline(1.5, color=C_PURPLE, ls=":", lw=1.1, alpha=0.75)
    ax.axvline(2.5, color=C_BLUE, ls=":", lw=1.1, alpha=0.75)
    ax.text(3.3, 0.42, "j=1: e_I (Rank 1)\nj=1,2: e_R, e_I (Rank 2)", fontsize=7.1, color=C_DARK, fontweight="bold")
    ax.text(27.0, 2.2e-4, "Signed tail (j>25):\nWFS & phase\ncurvature floor", fontsize=6.9, color=C_SLATE, fontweight="bold")
    ax.set_title("(b) Eigenvalue Collapse: Rank 2 → Rank 1 (Eq.5b)")
    ax.set_xlabel("Sorted Eigenvalue Rank j (K = 40 Modes)")
    ax.set_ylabel("Normalized |λ_j| / |λ_1|")
    ax.set_xlim(0.5, 40.5)
    ax.set_ylim(2e-5, 1.5)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower left", fontsize=6.7, frameon=True, framealpha=0.93)

    # (c) Passive Real Channel e_R (from g / 2 A_0) & Imag Channel e_I (top-1 of H - e_R e_R^T) Recovery on PSF & Lyot
    ax = axes[2]
    rl = np.array(cl["r_ld"], dtype=float)
    ax.plot(rp, cp["cos_vpar"], ".", color=C_SKY, ms=3.5, alpha=0.45)
    ax.plot(rp, cp["cos_vperp"], "o", color=C_BLUE, ms=3.4, alpha=0.45)
    ax.plot(rl, cl["cos_vperp"], "^", color=C_GREEN, ms=3.6, alpha=0.45)

    def _med_curve(rv: np.ndarray, yv: np.ndarray, bins: np.ndarray) -> tuple[list[float], list[float]]:
        bx, by = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (rv >= b0) & (rv < b1)
            if m.sum() >= 3:
                bx.append(0.5 * (b0 + b1))
                by.append(float(np.median(yv[m])))
        return bx, by

    b_psf = np.linspace(0.5, 10.0, 11)
    b_ly = np.linspace(3.5, 9.5, 8)
    px_par, py_par = _med_curve(rp, np.array(cp["cos_vpar"]), b_psf)
    px_prp, py_prp = _med_curve(rp, np.array(cp["cos_vperp"]), b_psf)
    lx_prp, ly_prp = _med_curve(rl, np.array(cl["cos_vperp"]), b_ly)
    ax.plot(px_par, py_par, "s-", color=C_DARK, lw=2.1, ms=5.0, label=f"PSF Real e_R from g/(2A₀) (med {ch['psf_1p25_8_cos_vpar']:.4f})")
    ax.plot(px_prp, py_prp, "o-", color=C_BLUE, lw=2.3, ms=5.4, label=f"PSF Imag e_I from H−e_R e_Rᵀ (med {ch['psf_1p25_8_cos_vperp']:.3f})")
    ax.plot(lx_prp, ly_prp, "^-", color=C_GREEN, lw=2.3, ms=5.6, label=f"IP-S Cone Imag e_I from H−e_R e_Rᵀ (med {ch['lyot_3p5_9_cos_vperp']:.3f})")
    ax.set_title("(c) Passive Real (e_R) & Imag (e_I) Channel Recovery (0 Probes)")
    ax.set_xlabel("Angular Separation r [λ/D]")
    ax.set_ylabel("Cosine Alignment vs. Exact Two-Channel Model")
    ax.set_xlim(-0.2, 10.6)
    ax.set_ylim(0.80, 1.015)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Two-Channel Focal-Plane Field Structure (Eq. 5b) on SCExAO Optics: Passive Recovery of Real e_R & Rank-1 Imag e_I",
        fontsize=10.9,
        fontweight="bold",
    )
    out_path = out_dir / "fig4_scexao_hessian_channels.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig5_unmod_unified_control(
    out_dir: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]
) -> Path:
    """2x4 composite: NCPA+Bias Lock, Phase vs Amp OG, and 1-DM (1-Sided) vs 2-DM (2-Sided) IP-S 170 um Cone DH."""
    ctrl = meta["unified_control"]
    ha0 = ctrl["task_a_mod0_clean"]
    ha1 = ctrl["task_a_mod0_1e4"]
    hb_c = ctrl["task_b_1dm_clean"]
    hb_1 = ctrl["task_b_1dm_1e4"]
    hb_2 = ctrl["task_b_2dm_1e4"]
    og = ctrl["task_c_physical_og"]
    lyot_dl = float(ctrl["lyot_dl_dh_contrast"])
    pidx = arrays["ctrl__pidx"]
    npb = int(ctrl["npb"])
    half_ld = float(ctrl["psf_half_ld"])
    ext = [-half_ld, half_ld, -half_ld, half_ld]

    fig, axes = plt.subplots(2, 4, figsize=(15.6, 8.4), constrained_layout=True)

    # Row 1: Task A (1-DM NCPA + Bias under joint amp+phase) & Task C (Phase vs Amp OG)
    phi_true = _pupil_image(arrays["ctrl_a__phi_ncpa_true"], pidx, npb)
    phi_rec = _pupil_image(arrays["ctrl_a__phi_ncpa_recovered"], pidx, npb)
    vlim = float(np.nanpercentile(np.abs(phi_true), 99.5))

    ax = axes[0, 0]
    im0 = ax.imshow(phi_true, cmap="RdBu_r", vmin=-vlim, vmax=vlim, origin="lower")
    ax.set_title(f"(a) Subaru NCPA + PyWFS Bias\n({ha1[0]['ncpa_rms_rad']:.3f} rad RMS total)")
    ax.set_xticks([])
    ax.set_yticks([])
    cb0 = fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)
    cb0.set_label("Phase [rad]", fontsize=8.0)

    ax = axes[0, 1]
    im1 = ax.imshow(phi_rec, cmap="RdBu_r", vmin=-vlim, vmax=vlim, origin="lower")
    ax.set_title(f"(b) 1-DM Recovered (mod=0, 10⁴ ph)\n(Residual: {ha1[-1]['ncpa_rms_rad']:.3f} rad RMS)")
    ax.set_xticks([])
    ax.set_yticks([])
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label("Phase [rad]", fontsize=8.0)

    ax = axes[0, 2]
    its_a = [r["iter"] for r in ha1]
    ax.plot(its_a, [100.0 * r["strehl_static"] for r in ha0], "o--", color=C_TEAL, lw=1.9, ms=5.4, label="mod=0 noiseless")
    ax.plot(its_a, [100.0 * r["strehl_static"] for r in ha1], "o-", color=C_BLUE, lw=2.5, ms=6.2, label="mod=0 (10⁴ ph/fr)")
    ax.set_title("(c) 1-DM Strehl Lock (mod=0 Int)\n(Joint Amp+Phase Sensed)")
    ax.set_xlabel("Passive Telemetry Iteration")
    ax.set_ylabel("Static Strehl Ratio [%]")
    ax.set_xticks(its_a)
    sr_min = min(100.0 * r["strehl_static"] for r in (ha0 + ha1))
    ylo_sr = min(92.0, sr_min - 1.2)
    ax.set_ylim(ylo_sr, 101.4)
    ax.grid(True)
    ax.text(
        0.05,
        ylo_sr + 0.6,
        f"Joint m+n PSFR (10⁴ ph):\ncore R² = {ha1[-1]['psfr_r2_core']:.3f}\nhalo R² = {ha1[-1]['psfr_r2_1p25_4']:.3f}",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
        color="#1e3a8a",
    )
    ax.legend(loc="center right", fontsize=7.1, frameon=True, framealpha=0.93)

    ax = axes[0, 3]
    sig_og = np.array([r["wf_rms_rad"] for r in og], dtype=float)
    ax.plot(sig_og, [r["g_true_amp_m"] for r in og], "D-.", color=C_PURPLE, lw=1.9, ms=5.2, label="True Amp g_opt,m(σ)")
    ax.plot(sig_og, [r["g_true_unmod_pywfs"] for r in og], "o-", color=C_DARK, lw=2.4, ms=6.0, label="True Phase g_opt,n(σ)")
    ax.plot(sig_og, [r["g_est_fp_linear"] for r in og], "s--", color=C_BLUE, lw=2.0, ms=5.4, label="Focal-plane linear ||g||")
    ax.plot(sig_og, [r["g_est_fp_hessian"] for r in og], "^:", color=C_GREEN, lw=2.1, ms=5.6, label="Focal-plane 2-Ch √||e_R²+e_I²||")
    max_err_hess = max(abs(r["err_pct_hessian"]) for r in og)
    max_err_25 = max(abs(r["err_pct_hessian"]) for r in og if r["wf_rms_rad"] <= 0.25)
    og_min = min(min(r["g_true_unmod_pywfs"], r["g_est_fp_hessian"], r["g_est_fp_linear"], r["g_true_amp_m"]) for r in og)
    og_max = max(max(r["g_true_unmod_pywfs"], r["g_true_amp_m"]) for r in og)
    ylo_og = og_min - 0.015
    yhi_og = max(1.012, og_max + 0.010)
    ax.text(
        0.042,
        ylo_og + 0.44 * (yhi_og - ylo_og),
        f"2-Ch quadratic OG err:\n≤ {max_err_25:.2f}% (σ ≤ 0.25)\n≤ {max_err_hess:.2f}% (σ ≤ 0.35)",
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#ecfdf5", "edgecolor": "#6ee7b7"},
        color="#065f46",
    )
    ax.set_title("(d) Physical SCExAO OG\nPhase vs. Amplitude Roll-Off")
    ax.set_xlabel("Total Residual RMS σ_tot")
    ax.set_ylabel("Median Physical Optical Gain")
    ax.set_xlim(0.03, 0.37)
    ax.set_ylim(ylo_og, yhi_og)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.93)

    # Row 2: Task B — Real IP-S 170 um Cone (1.82 l/D) with JOINT Static 8% Amp + 0.15 rad Phase NCPA: 1-DM (1-Sided) vs 2-DM (2-Sided)!
    c_bef = np.maximum(arrays["ctrl_b__dm1_before_static"], 1e-8)
    c_dm1 = np.maximum(arrays["ctrl_b__dm1_after_static"], 1e-8)
    c_dm2 = np.maximum(arrays["ctrl_b__dm2_after_static"], 1e-8)
    vmax_c = max(float(c_bef.max()), 1.5e-3)
    norm_c = LogNorm(vmin=1e-6, vmax=vmax_c)
    dh_r = _d_dh_polygon(sign=+1.0)
    dh_l = _d_dh_polygon(sign=-1.0)
    zoom = 8.5
    fpm_r = float(ctrl.get("fpm_rad_ld", 1.8184))

    def _add_lyot_dh(axis: plt.Axes, two_sided: bool = False) -> None:
        axis.add_patch(plt.Circle((0, 0), fpm_r, fill=False, ec="#ffffff", lw=1.0, ls=":", alpha=0.85))
        axis.add_patch(Polygon(dh_r, closed=True, fill=False, ec="#38bdf8", lw=1.5, ls="--"))
        if two_sided:
            axis.add_patch(Polygon(dh_l, closed=True, fill=False, ec="#38bdf8", lw=1.5, ls="--"))

    ax = axes[1, 0]
    ax.imshow(c_bef, cmap="inferno", norm=norm_c, origin="lower", extent=ext)
    _add_lyot_dh(ax, two_sided=True)
    ax.set_xlim(-zoom, zoom)
    ax.set_ylim(-zoom, zoom)
    ax.set_title(f"(e) IP-S 170 μm Cone Before\n(8% Amp + 0.15φ: {hb_1[0]['dh_static_contrast']:.2e})")
    ax.set_xlabel("x [λ/D]")
    ax.set_ylabel("y [λ/D]")

    ax = axes[1, 1]
    ax.imshow(c_dm1, cmap="inferno", norm=norm_c, origin="lower", extent=ext)
    _add_lyot_dh(ax, two_sided=False)
    ax.set_xlim(-zoom, zoom)
    ax.set_ylim(-zoom, zoom)
    b1_dl = lyot_dl / max(hb_1[-1]["dh_static_contrast"], 1e-12)
    ax.set_title(f"(f) 1-DM Phase-Only (1-Sided DH)\n({hb_1[-1]['dh_static_contrast']:.2e}, {b1_dl:.1f}× below DL!)")
    ax.set_xlabel("x [λ/D]")
    ax.set_ylabel("y [λ/D]")

    ax = axes[1, 2]
    im_2 = ax.imshow(c_dm2, cmap="inferno", norm=norm_c, origin="lower", extent=ext)
    _add_lyot_dh(ax, two_sided=True)
    ax.set_xlim(-zoom, zoom)
    ax.set_ylim(-zoom, zoom)
    b2_dl = lyot_dl / max(hb_2[-1]["dh_static_contrast"], 1e-12)
    ax.set_title(f"(g) 2-DM Amp+Phase (2-Sided DH)\n({hb_2[-1]['dh_static_contrast']:.2e}, {b2_dl:.1f}× below DL!)")
    ax.set_xlabel("x [λ/D]")
    ax.set_ylabel("y [λ/D]")
    cb_c = fig.colorbar(im_2, ax=[axes[1, 0], axes[1, 1], axes[1, 2]], fraction=0.018, pad=0.02)
    cb_c.set_label("Contrast (I / I_DL,peak)", fontsize=8.0)

    ax = axes[1, 3]
    its_b = [r["iter"] for r in hb_1]
    ax.axhline(lyot_dl, color=C_SLATE, ls="-.", lw=1.5, label=f"Unaberrated IP-S Cone DL ({lyot_dl:.1e})")
    ax.semilogy(its_b, [r["dh_static_contrast"] for r in hb_c], "o--", color=C_TEAL, lw=1.8, ms=5.2, label="1-DM 2-Ch noiseless (2k fr)")
    ax.semilogy(its_b, [r["dh_static_contrast"] for r in hb_1], "o-", color=C_BLUE, lw=2.5, ms=6.2, label="1-DM 2-Ch (1-sided, 10⁴ ph, 2k fr)")
    ax.semilogy(its_b, [r["dh_static_contrast"] for r in hb_2], "D-", color=C_GREEN, lw=2.3, ms=5.8, label="2-DM 2-Ch (2-sided, 10⁴ ph, 2k fr)")
    ratio_1 = hb_1[0]["dh_static_contrast"] / max(hb_1[-1]["dh_static_contrast"], 1e-12)
    ratio_2 = hb_2[0]["dh_static_contrast"] / max(hb_2[-1]["dh_static_contrast"], 1e-12)
    ax.set_title(f"(h) Two-Channel Eq.(7c) DH (0 Probes)\n(1-DM {ratio_1:.0f}× | 2-DM {ratio_2:.0f}× cut, 2k fr/it)")
    ax.set_xlabel("Passive Telemetry Iteration (2,000 fr = 1 s)")
    ax.set_ylabel("Static DH Contrast (I / I_DL,peak)")
    ax.set_xticks(its_b)
    c_min = min(min(r["dh_static_contrast"] for r in h) for h in (hb_c, hb_1, hb_2))
    c_max = max(max(r["dh_static_contrast"] for r in h) for h in (hb_c, hb_1, hb_2))
    ax.set_ylim(max(c_min * 0.50, 5.0e-7), c_max * 1.45)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Unified Passive Control on SCExAO (mod=0 Int, 10⁴ ph/fr): NCPA Lock, OG & Two-Channel Eq.(7c) 1-DM/2-DM IP-S 170 μm Cone DH (2,000 fr/it)",
        fontsize=10.7,
        fontweight="bold",
    )
    out_path = out_dir / "fig5_unmod_unified_control_and_og.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig6_real_telemetry(out_dir: Path, meta: dict[str, Any]) -> Path:
    """2x2 quantitative validation on real 30 s unmodulated Subaru AO3k+SCExAO telemetry."""
    rt = meta["real_telemetry"]
    ls = rt["lag_scan"]
    erows = rt["exposure_scaling"]
    ts = rt["timeseries_100ms"]
    cr = rt["cross_regime_transfer"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)

    ax = axes[0, 0]
    lags = np.array(ls["lags_ms"], dtype=float)
    ax.plot(lags, ls["llowfs_to_nir_lin"], "o--", color=C_ORANGE, lw=1.8, ms=4.0, label="LLOWFS(14) → NIR PSF (Linear)")
    ax.plot(lags, ls["llowfs_to_nir_quad"], "s-", color=C_BLUE, lw=2.3, ms=4.5, label="LLOWFS(14) → NIR PSF (Quadratic)")
    ax.plot(lags, ls["wfs2_to_vis_lin"], "^:", color=C_RED, lw=1.7, ms=4.0, label="Unmod WFS2(25) → Vis PSF (Linear)")
    ax.plot(lags, ls["wfs2_to_vis_quad"], "D-", color=C_GREEN, lw=2.2, ms=4.2, label="Unmod WFS2(25) → Vis PSF (Quadratic)")
    ax.axvline(rt["best_lag_llowfs_ms"], color=C_BLUE, ls=":", lw=1.2, alpha=0.8)
    ax.set_title("(a) Real 30 s Lag Scan: Multi-Sensor Timing & EOF Whitening")
    ax.set_xlabel("Trial Lag τ (PSF lags WFS) [ms]")
    ax.set_ylabel("Held-Out R² (Top 15 PSF PCA Modes)")
    y_all_ls = list(ls["llowfs_to_nir_lin"]) + list(ls["llowfs_to_nir_quad"]) + list(ls["wfs2_to_vis_lin"]) + list(ls["wfs2_to_vis_quad"])
    ax.set_ylim(min(min(y_all_ls) - 0.03, -0.09), max(max(y_all_ls) + 0.08, 0.22))
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.93)

    ax = axes[0, 1]
    exps = sorted({int(r["exposure_ms"]) for r in erows})
    styles = (
        ("psf_vis_final", "Vis I (0.75 μm)", C_BLUE, "o"),
        ("psf_nir_final", "NIR H (1.65 μm)", C_GREEN, "s"),
        ("psf_nir_coro", "H IP-S Cone Coro", C_RED, "D"),
    )
    for cname, lbl, clr, mk in styles:
        sub = {int(r["exposure_ms"]): r for r in erows if r["camera"] == cname}
        ax.semilogx(exps, [sub[e]["r2_struct_all"] for e in exps], f"{mk}-", color=clr, lw=2.4, ms=6.0, label=f"{lbl}: Struct Quad (43 f.)")
        ax.semilogx(exps, [sub[e]["r2_lin_all"] for e in exps], f"{mk}--", color=clr, lw=1.5, ms=4.8, alpha=0.62, label=f"{lbl}: Linear LLOWFS")
    sub_c = {int(r["exposure_ms"]): r for r in erows if r["camera"] == "psf_nir_coro"}
    ax.semilogx(exps, [sub_c[e]["r2_struct_6_9p5"] for e in exps], "^:", color="#9f1239", lw=2.0, ms=5.5, label="IP-S Cone 6–9.5 λ/D (Struct Quad)")
    ax.axhline(0.0, color=C_SLATE, ls=":", lw=0.9, alpha=0.8)
    ax.set_xticks(exps)
    ax.set_xticklabels([str(e) for e in exps])
    ax.set_title("(b) Exposure Scaling: Multi-Sensor Quad Beats Linear")
    ax.set_xlabel("Science Exposure Time [ms] (exact 2 kHz feature averaging)")
    ax.set_ylabel("Held-Out Variance Explained R²")
    y_min_b = min(-0.04, min(r["r2_lin_all"] for r in erows) - 0.04)
    ax.set_ylim(max(y_min_b, -0.22), 1.30)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="upper center", ncol=2, fontsize=7.0, frameon=True, framealpha=0.93)

    ax = axes[1, 0]
    t_s = np.array(ts["t_s"], dtype=float)
    y_tr = np.array(ts["nir_peak_true"], dtype=float) / 1e3
    y_pr = np.array(ts["nir_peak_pred"], dtype=float) / 1e3
    is_te = np.array(ts["is_test"], dtype=bool)
    ax.axvspan(0, 10, color="#f1f5f9", alpha=0.65)
    ax.axvspan(10, 20, color="#fef2f2", alpha=0.55)
    ax.axvspan(20, 30, color="#ecfdf5", alpha=0.55)
    ax.plot(t_s, y_tr, color=C_DARK, lw=1.4, label="NIR H-band peak (True, 100 ms)")
    ax.plot(t_s, y_pr, "--", color=C_TEAL, lw=1.5, label="NIR H-band peak (Rebuilt, 43-feat Quad)")
    ax.scatter(t_s[is_te], y_pr[is_te], s=11, color=C_GREEN, zorder=5, label="Held-out test blocks")
    ymax_ts = float(max(y_tr.max(), y_pr.max()))
    ax.text(5.0, ymax_ts * 1.045, 'R0 (0.80")', ha="center", fontsize=8.3, fontweight="bold", color="#334155")
    ax.text(15.0, ymax_ts * 1.045, 'R1 (0.92", 1.35× wind)', ha="center", fontsize=8.3, fontweight="bold", color="#991b1b")
    ax.text(25.0, ymax_ts * 1.045, 'R2 (0.56", 0.65× wind)', ha="center", fontsize=8.3, fontweight="bold", color="#065f46")
    ax.set_title("(c) 30 s Peak Intensity Tracking Across Seeing/Wind Regimes (100 ms)")
    ax.set_xlabel("Physical Simulation Time [s]")
    ax.set_ylabel("NIR H-Band Core Peak [kADU]")
    ax.set_xlim(0, 30)
    ax.set_ylim(min(y_tr.min(), y_pr.min()) * 0.94, ymax_ts * 1.10)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    ax = axes[1, 1]
    e100 = {r["camera"]: r for r in erows if int(r["exposure_ms"]) == 100}
    cats = ["Vis PSF\n(0.75 μm)", "NIR PSF\n(1.65 μm)", "IP-S Cone\n(1.65 μm)"]
    keys = ("psf_vis_final", "psf_nir_final", "psf_nir_coro")
    x = np.arange(len(cats))
    w = 0.25
    v_lin = [e100[k]["r2_lin_all"] for k in keys]
    v_str = [e100[k]["r2_struct_all"] for k in keys]
    v_xrc = [max(cr[k]["peak_corr_r2"], 0.0) for k in keys]
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    for bars in (
        ax.bar(x - w, v_lin, w, color=C_ORANGE, label="Linear CL-LLOWFS (14 f., Block-CV R²)"),
        ax.bar(x, v_str, w, color=C_BLUE, label="Struct Quad (43 f., Block-CV R²)"),
        ax.bar(x + w, v_xrc, w, color=C_GREEN, label="Cross-Regime R0+R1→R2 Peak Corr r"),
    ):
        for b in bars:
            hv = b.get_height()
            va = "bottom" if hv >= 0.0 else "top"
            off = 0.015 if hv >= 0.0 else -0.018
            ax.text(b.get_x() + b.get_width() / 2.0, hv + off, f"{hv:.2f}", ha="center", va=va, fontsize=7.6, fontweight="bold")
    ax.set_title("(d) 100 ms Model Comparison & Cross-Regime Generalization (R0+R1 → R2)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Held-Out R² / Cross-Regime Correlation r")
    ax.set_ylim(min(-0.06, min(v_lin + v_str) - 0.08), 1.14)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Real 30 s Unmodulated Live DEFAULT AO3k + SCExAO Telemetry (IP-S 170 μm Cone + Closed-Loop Reflective-Lyot LLOWFS)",
        fontsize=11.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig6_real_ao3k_scexao_validation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig7_real_2d_reconstructions(
    out_dir: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]
) -> Path:
    """3x4 2D held-out 100 ms PSF & Lyot coronagraph reconstructions on real unmodulated AO3k+SCExAO telemetry."""
    erows = meta["real_telemetry"]["exposure_scaling"]
    e100 = {r["camera"]: r for r in erows if int(r["exposure_ms"]) == 100}
    cam_specs = (
        ("psf_vis_final", "Vis I-band PSF (0.75 μm)", 2.20),
        ("psf_nir_final", "NIR H-band PSF (1.65 μm)", 2.50),
        ("psf_nir_coro", "H-band IP-S 170 μm Cone", 2.50),
    )

    fig, axes = plt.subplots(3, 4, figsize=(13.8, 10.2), constrained_layout=True)
    col_titles = (
        "True Held-Out Frame (100 ms)",
        "Rebuilt (43-Feat Struct Quad)",
        "True − Mean PSF (Variation)",
        "Residual (True − Rebuilt)",
    )
    for row_i, (cname, label, pix_ld) in enumerate(cam_specs):
        y_t = arrays[f"real__{cname}_true"]
        y_p = arrays[f"real__{cname}_pred"]
        y_m = arrays[f"real__{cname}_mean"]
        ns = y_t.shape[0]
        half = (ns / 2.0) / pix_ld
        ext = [-half, half, -half, half]

        # Subtract cacaosim's 100 ADU detector bias pedestal so the faint PSF halo is clearly visible!
        bias = 100.0 if float(np.percentile(y_m, 2)) >= 95.0 else float(np.percentile(y_m, 1))
        sig_t = y_t - bias
        sig_p = y_p - bias
        vmax_i = max(float(np.percentile(sig_t, 99.95)), float(sig_t.max()), 1.0)
        if cname == "psf_nir_coro":
            vmin_i = max(0.25, 0.004 * vmax_i)
        else:
            # Span ~3.8-4.2 decades below peak so core, Airy rings, spiders & outer speckle halo are all bright!
            vmin_i = max(0.30, 8e-5 * vmax_i)
        norm_i = LogNorm(vmin=vmin_i, vmax=vmax_i)
        dv = max(float(np.percentile(np.abs(y_t - y_m), 99.2)), 1e-3)
        norm_d = SymLogNorm(linthresh=0.05 * dv, vmin=-dv, vmax=dv)

        panels = (
            (np.maximum(sig_t, vmin_i), "inferno", norm_i),
            (np.maximum(sig_p, vmin_i), "inferno", norm_i),
            (y_t - y_m, "RdBu_r", norm_d),
            (y_t - y_p, "RdBu_r", norm_d),
        )
        for col_j, (arr, cmap, norm) in enumerate(panels):
            ax = axes[row_i, col_j]
            im = ax.imshow(arr, cmap=cmap, norm=norm, origin="lower", extent=ext)
            if cname == "psf_nir_coro":
                ax.add_patch(plt.Circle((0, 0), 1.8184, fill=False, ec="#38bdf8", lw=1.1, ls="--", alpha=0.90))
            if row_i == 0:
                ax.set_title(col_titles[col_j], fontsize=9.8)
            if row_i == 2:
                ax.set_xlabel("x [λ/D]")
            else:
                ax.set_xticklabels([])
            if col_j == 0:
                r2_s = e100[cname]["r2_struct_all"]
                r2_l = e100[cname]["r2_lin_all"]
                ax.set_ylabel(f"{label}\nStruct Quad R²={r2_s:.3f}\n(Linear={r2_l:.3f})\ny [λ/D]", fontsize=8.4, fontweight="bold")
            else:
                ax.set_yticklabels([])
            if col_j == 1:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cb.set_label("Signal [ADU − bias]", fontsize=7.8)
            elif col_j == 3:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cb.set_label("ΔADU", fontsize=8.0)
                cb.set_ticks([-dv, 0.0, dv])
                cb.set_ticklabels([f"−{dv:.2g}", "0", f"+{dv:.2g}"])

    fig.suptitle(
        "Held-Out 100 ms 2D PSF & Coronagraphic Reconstructions on Real Unmodulated AO3k + SCExAO Telemetry",
        fontsize=11.4,
        fontweight="bold",
    )
    out_path = out_dir / "fig7_real_ao3k_psf_reconstructions.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig8_gric_local(out_dir: Path, meta: dict[str, Any]) -> Path:
    """2x2: GRIC-Clustered Local Two-Channel (2K+1) PSFR — (a) Low-order breakdown extension,
    (b) Strehl MAE & residual MSE reduction, (c) 4-regime comparison (when GRIC helps vs high-dim limit),
    (d) Real-time CPU latency scaling (Global vs GRIC 1-NN vs GRIC Top-3)."""
    gr = meta["unmod_small_aberration"]["gric_local_study"]
    lo_rows = gr["low_order_breakdown_scan"]
    reg_rows = gr["four_regimes"]
    rt_rows = gr["realtime_latency"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.5), constrained_layout=True)

    # (a) Low-order Kolmogorov+TT Breakdown Extension (Global vs GRIC Soft 1-NN across PSF & Lyot)
    ax = axes[0, 0]
    sig = np.array([r["wf_rms_rad"] for r in lo_rows], dtype=float)
    g12 = np.array([r["global"]["1.25-4"] for r in lo_rows], dtype=float)
    l12 = np.array([r["soft_1nn"]["1.25-4"] for r in lo_rows], dtype=float)
    g48 = np.array([r["global"]["4-8"] for r in lo_rows], dtype=float)
    l48 = np.array([r["soft_1nn"]["4-8"] for r in lo_rows], dtype=float)
    gly = np.array([r["global"]["lyot_3p5_8"] for r in lo_rows], dtype=float)
    lly = np.array([r["soft_1nn"]["lyot_3p5_8"] for r in lo_rows], dtype=float)

    ax.fill_between(sig, g12, l12, color=C_BLUE, alpha=0.14)
    ax.fill_between(sig, g48, l48, color=C_GREEN, alpha=0.14)
    ax.fill_between(sig, gly, lly, color=C_PURPLE, alpha=0.14)
    ax.plot(sig, g12, "s--", color=C_SKY, lw=1.7, ms=4.8, alpha=0.80, label="Global 2-Ch: Inner Halo (1.25–4 λ/D)")
    ax.plot(sig, l12, "s-", color=C_BLUE, lw=2.5, ms=5.8, label="GRIC Local (1-NN): Inner Halo (1.25–4 λ/D)")
    ax.plot(sig, g48, "D--", color=C_TEAL, lw=1.6, ms=4.6, alpha=0.78, label="Global 2-Ch: Mid Halo (4–8 λ/D)")
    ax.plot(sig, l48, "D-", color=C_GREEN, lw=2.4, ms=5.5, label="GRIC Local (1-NN): Mid Halo (4–8 λ/D)")
    ax.plot(sig, gly, "^--", color="#9333ea", lw=1.6, ms=4.6, alpha=0.75, label="Global 2-Ch: IP-S 170 μm Cone")
    ax.plot(sig, lly, "^-", color=C_PURPLE, lw=2.3, ms=5.5, label="GRIC Local (1-NN): IP-S 170 μm Cone")
    ax.axhline(0.50, color=C_SLATE, ls=":", lw=1.1)
    ax.set_title("(a) Low-Order Breakdown Extension: GRIC Local vs. Global (K=80)")
    ax.set_xlabel("Total Wavefront RMS σ_tot [rad eq.]  (Kolmogorov + TT, 10⁵ ph/fr)")
    ax.set_ylabel("Held-Out PSF / Lyot R²")
    ax.set_xlim(0.18, 1.78)
    ymin_a = min(float(min(g48.min(), gly.min(), lly.min())) - 0.12, 0.25)
    ax.set_ylim(max(ymin_a, -0.05), 1.04)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.94)

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_xticks(sig)
    ax_top.set_xticklabels([f"{100.0 * r['mean_strehl']:.0f}%" for r in lo_rows], fontsize=7.4)
    ax_top.set_xlabel("Mean Strehl Ratio", fontsize=7.8, labelpad=3)
    ax_top.spines["right"].set_visible(False)

    # (b) Strehl MAE & Residual Halo MSE Reduction vs WFE
    ax = axes[0, 1]
    mae_g = np.array([r["global"]["sr_mae_pp"] for r in lo_rows], dtype=float)
    mae_1 = np.array([r["soft_1nn"]["sr_mae_pp"] for r in lo_rows], dtype=float)
    mae_3 = np.array([r["soft_top3"]["sr_mae_pp"] for r in lo_rows], dtype=float)
    mse_red_c = np.array(
        [100.0 * (1.0 - (1.0 - r["soft_1nn"]["core"]) / max(1.0 - r["global"]["core"], 1e-9)) for r in lo_rows],
        dtype=float,
    )
    mse_red_12 = np.array(
        [100.0 * (1.0 - (1.0 - r["soft_1nn"]["1.25-4"]) / max(1.0 - r["global"]["1.25-4"], 1e-9)) for r in lo_rows],
        dtype=float,
    )
    l1 = ax.plot(sig, mae_g, "o--", color=C_ORANGE, lw=2.1, ms=5.6, label="Global 2-Ch: Strehl MAE [pp]")
    l2 = ax.plot(sig, mae_1, "s-", color=C_BLUE, lw=2.5, ms=5.8, label="GRIC Local (1-NN): Strehl MAE [pp]")
    l3 = ax.plot(sig, mae_3, "D-", color=C_TEAL, lw=2.0, ms=5.0, label="GRIC Local (Top-3): Strehl MAE [pp]")
    ax.set_title("(b) Strehl Error & Residual MSE Cut vs. WFE (K=80, C=16)")
    ax.set_xlabel("Total Wavefront RMS σ_tot [rad eq.]")
    ax.set_ylabel("Per-Frame Strehl MAE [percentage points]", color=C_BLUE)
    ax.set_xlim(0.18, 1.78)
    ax.set_ylim(0.0, float(mae_g.max()) * 1.42)
    ax.grid(True)

    ax2 = ax.twinx()
    l4 = ax2.plot(sig, mse_red_c, "^:", color=C_PURPLE, lw=2.0, ms=5.4, label="Core MSE Reduction [%] (right)")
    l5 = ax2.plot(sig, mse_red_12, "v-.", color=C_RED, lw=2.1, ms=5.4, label="1.25–4 λ/D MSE Reduction [%] (right)")
    ax2.set_ylabel("Residual MSE Reduction vs. Global [%]", color=C_RED)
    ax2.set_ylim(-5.0, max(float(max(mse_red_c.max(), mse_red_12.max())) * 1.38, 45.0))
    ax2.spines["top"].set_visible(False)
    all_l = l1 + l2 + l3 + l4 + l5
    ax.legend(all_l, [ln.get_label() for ln in all_l], loc="upper center", ncol=2, fontsize=6.4, frameon=True, framealpha=0.94)

    # (c) 4-Regime Head-to-Head: When GRIC Helps vs. High-Dim Limits (Delta 1.25-4 R2 + SR MAE drop annotations)
    ax = axes[1, 0]
    x = np.arange(len(reg_rows))
    w = 0.25
    d_h1 = [100.0 * (r["hard_1nn"]["1.25-4"] - r["global"]["1.25-4"]) for r in reg_rows]
    d_s1 = [100.0 * (r["soft_1nn"]["1.25-4"] - r["global"]["1.25-4"]) for r in reg_rows]
    d_s3 = [100.0 * (r["soft_top3"]["1.25-4"] - r["global"]["1.25-4"]) for r in reg_rows]

    b1 = ax.bar(x - w, d_h1, w, color=C_ORANGE, label="GRIC Hard-Fit (1-NN: sample-split risk!)")
    b2 = ax.bar(x, d_s1, w, color=C_BLUE, label="GRIC Soft-Prior (1-NN: best discrete/low-order)")
    b3 = ax.bar(x + w, d_s3, w, color=C_GREEN, label="GRIC Soft-Prior (Top-3 blend: smooth manifolds)")
    ax.axhline(0.0, color=C_DARK, lw=1.0)
    for bars in (b1, b2, b3):
        for b in bars:
            hv = b.get_height()
            va = "bottom" if hv >= 0.0 else "top"
            off = 0.12 if hv >= 0.0 else -0.14
            ax.text(b.get_x() + b.get_width() / 2.0, hv + off, f"{hv:+.1f}", ha="center", va=va, fontsize=6.8, fontweight="bold")
    # Annotate best SR MAE reduction above each regime group
    ymax_c = max(max(d_h1 + d_s1 + d_s3), 2.5)
    ymin_c = min(min(d_h1 + d_s1 + d_s3), -1.0)
    for i_r, rr in enumerate(reg_rows):
        best_mae = min(rr["hard_1nn"]["sr_mae_pp"], rr["soft_1nn"]["sr_mae_pp"], rr["soft_top3"]["sr_mae_pp"])
        pct_mae = 100.0 * (1.0 - best_mae / max(rr["global"]["sr_mae_pp"], 1e-6))
        y_top_bar = max(d_h1[i_r], d_s1[i_r], d_s3[i_r], 0.0)
        ax.text(
            i_r,
            y_top_bar + 0.68,
            f"SR MAE: −{pct_mae:.0f}%" if pct_mae >= 1.0 else "SR MAE: ~0%",
            ha="center",
            fontsize=6.9,
            fontweight="bold",
            color="#065f46" if pct_mae >= 10.0 else "#475569",
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "#ecfdf5" if pct_mae >= 10.0 else "#f1f5f9", "edgecolor": "#cbd5e1"},
        )
    ax.set_title("(c) When GRIC Helps vs. High-Dim Limits (Δ Inner-Halo R² [pp])")
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in reg_rows], fontsize=7.6)
    ax.set_ylabel("Δ Held-Out 1.25–4 λ/D Halo R² vs. Global [pp]")
    ax.set_ylim(ymin_c - 1.0, ymax_c + 2.4)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.94)

    # (d) Real-Time CPU Latency Scaling (Global vs GRIC 1-NN vs GRIC Top-3)
    ax = axes[1, 1]
    ks = np.array([r["k_modes"] for r in rt_rows], dtype=float)
    xg = np.arange(len(ks))
    wb = 0.25
    t_gl = [r["global_ms"] for r in rt_rows]
    t_1n = [r["gric_1nn_ms"] for r in rt_rows]
    t_3b = [r["gric_top3_ms"] for r in rt_rows]
    bg1 = ax.bar(xg - wb, t_gl, wb, color=C_SLATE, label="Global Two-Channel (1 model)")
    bg2 = ax.bar(xg, t_1n, wb, color=C_BLUE, label="GRIC Local 1-NN (C=16, < 5 µs lookup)")
    bg3 = ax.bar(xg + wb, t_3b, wb, color=C_GREEN, label="GRIC Local Top-3 Intensity Blend (C=16)")
    ax.axhline(0.50, color=C_ORANGE, ls="--", lw=1.8, label="SCExAO 2 kHz Real-Time Budget (0.50 ms)")
    for bars in (bg1, bg2, bg3):
        for b in bars:
            hv = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                hv + 0.014,
                f"{hv:.2f}\n({1e3/max(hv,1e-6)/1e3:.1f}k)",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
            )
    med_us = float(np.median([r["gric_lookup_us"] for r in rt_rows]))
    top3_note = (
        f"Top-3 beats 2 kHz @ K=280 ({rt_rows[-1]['gric_top3_hz']/1e3:.1f} kHz)!"
        if max(t_3b) < 0.50
        else "Top-3 beats 2 kHz up to K ≈ 160"
    )
    ax.annotate(
        f"Native libgric (d=4, C=16):\n"
        f"Key + anchor lookup ≈ {med_us:.1f} µs!\n"
        f"1-NN beats 2 kHz @ K=280 ({rt_rows[-1]['gric_1nn_hz']/1e3:.1f} kHz)\n"
        f"{top3_note}",
        xy=(3.0 + wb, t_3b[-1]),
        xytext=(1.60, max(max(t_3b) * 1.12, 0.55)),
        fontsize=6.8,
        fontweight="bold",
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 1.1},
    )
    ax.set_title("(d) Real-Time CPU Inference Budget: Global vs. GRIC Local (C=16)")
    ax.set_xticks(xg)
    ax.set_xticklabels([f"K = {int(k)}\n({2*int(k)+1} p/px)" for k in ks], fontsize=8.0)
    ax.set_ylabel("End-to-End CPU Latency [ms / frame]  (rate in kHz)")
    ax.set_ylim(0.0, max(max(t_3b) * 1.30, 0.78))
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.94)

    fig.suptitle(
        f"GRIC-Clustered Local Two-Channel (2K+1) PSFR (libgric v{gr.get('libgric_version', '1.0')}): Breakdown Extension, Regime Map & Real-Time Speed",
        fontsize=10.8,
        fontweight="bold",
    )
    out_path = out_dir / "fig8_gric_local_two_channel.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(
    *,
    out_dir: Path,
    meta: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> list[Path]:
    """Clean stale figure PNGs and render all SCExAO Two-Channel figures."""
    _set_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_png in out_dir.glob("fig*.png"):
        old_png.unlink()

    figs: list[Path] = [
        _plot_fig1_sensitivity_and_small_amp(out_dir, meta),
        _plot_fig2_photon_noise_and_sync(out_dir, meta),
        _plot_fig3_unmod_psfr_gallery(out_dir, meta, arrays),
        _plot_fig4_scexao_hessian_channels(out_dir, meta),
        _plot_fig5_unmod_unified_control(out_dir, meta, arrays),
        _plot_fig6_real_telemetry(out_dir, meta),
        _plot_fig7_real_2d_reconstructions(out_dir, meta, arrays),
    ]
    if "gric_local_study" in meta.get("unmod_small_aberration", {}):
        figs.append(_plot_fig8_gric_local(out_dir, meta))
    return figs
