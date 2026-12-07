#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate publication-quality figures for the SCExAO Non-Modulated PyWFS Small-Aberration
Linear + Hessian Unification Technical Report under the Per-Pixel E0-Aligned Complex Pupil Field
(Real m_k / Amplitude + Imaginary n_l / Phase) Formalism (`ao3k_scexao.bench`).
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
    """2x2: (a) Joint Amp+Phase CRLB sensitivity, (b) Eq.1 vs Eq.7 small-amp scan, (c) Lyot & Coro, (d) Truncation."""
    un = meta["unmod_small_aberration"]
    sens = un["sensitivity"]
    arows = un["small_amp_scan"]
    trows = un["mode_truncation_0p2rad"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.3), constrained_layout=True)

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

    # (b) Small-aberration scan: Eq.(1) Complex Field vs Eq.(7) Physical Amp+Phase (4-8 l/D Subaru halo)
    ax = axes[0, 1]
    rms = np.array([r["wf_rms_rad"] for r in arows], dtype=float)
    r_grid = np.linspace(0.04, 0.42, 120)
    poiss = (r_grid**2 / (np.exp(r_grid**2) - 1.0)) ** 2
    ax.axvspan(0.04, 0.25, color="#ecfdf5", alpha=0.55, zorder=0)
    ax.text(0.052, 0.78, "Golden ExAO\nSweet Spot\n(σ_tot ≤ 0.25)", fontsize=7.6, color="#065f46", fontweight="bold")
    ax.plot(rms, [r["e0_exact_psf_4_8"] for r in arows], "-", color=C_DARK, lw=2.2, label="Eq.(3) E₀-aligned exact (A₀+δE_∥)²+δE_⊥² = 1.000")
    ax.plot(rms, [r["e0_colin_psf_4_8"] for r in arows], "-.", color=C_PURPLE, lw=1.8, label="Eq.(3) Co-linear only (A₀+δE_∥)² (K+1 params)")
    ax.plot(rms, [r["cx_mod0_k80"]["4-8"] for r in arows], "s-", color=C_BLUE, lw=2.3, ms=5.8, label="SCExAO mod=0 H (Eq.1 complex, K=40m+40n)")
    ax.plot(rms, [r["ap_mod0_k80"]["4-8"] for r in arows], "^-", color=C_GREEN, lw=2.1, ms=5.5, label="SCExAO mod=0 H (Eq.7 amp+phase, K=40m+40n)")
    ax.plot(r_grid, poiss, color=C_SLATE, ls=":", lw=1.5, label="Eq.(8) Poisson ceiling (phase curvature)")
    ax.plot(rms, [r["lin"]["4-8"] for r in arows], "o--", color=C_ORANGE, lw=1.7, ms=4.8, label="Linear in mod=0 modes (4–8 λ/D)")
    ax.set_title("(b) Joint Amp+Phase Scan (σ_m:σ_n = 1:2, 4–8 λ/D Subaru Halo)")
    ax.set_xlabel("Total Wavefront RMS σ_tot = √(σ_m² + σ_n²)  (static 6% amp + 0.12 rad NCPA)")
    ax.set_ylabel("Held-Out Variance Explained R²")
    ax.set_xlim(0.035, 0.415)
    ax.set_ylim(0.45, 1.035)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.93)

    # (c) SCExAO Coronagraphy: Real 3.0 l/D Lyot (Eq.1 exact, Co-lin, mod=0 H) & Ideal Coro Rank-2 vs quad2
    ax = axes[1, 0]
    ax.axvspan(0.04, 0.25, color="#ecfdf5", alpha=0.55, zorder=0)
    ax.plot(rms, [r["e0_exact_lyot"] for r in arows], "-", color=C_DARK, lw=2.1, label="Real 3 λ/D Lyot: Eq.(3) E₀-aligned exact = 1.000")
    ax.plot(rms, [r["e0_colin_lyot"] for r in arows], "-.", color=C_TEAL, lw=1.8, label="Real 3 λ/D Lyot: Co-linear (A₀+δE_∥)² only")
    ax.plot(rms, [r["cx_lyot3ld_3p5_8"] for r in arows], "D-", color=C_BLUE, lw=2.2, ms=5.6, label="Real 3 λ/D Lyot: mod=0 H (Eq.1 complex)")
    ax.plot(rms, [r["ap_lyot3ld_3p5_8"] for r in arows], "o-", color=C_PURPLE, lw=2.2, ms=5.6, label="Real 3 λ/D Lyot: mod=0 H (Eq.7 amp+phase)")
    ax.plot(rms, [r["coro_rank2"]["4-8"] for r in arows], "s--", color=C_RED, lw=1.9, ms=5.2, label="Ideal Subaru Coro Rank-2 |E₁|² (4–8 λ/D)")
    ax.plot(rms, [r["coro_quad2"]["4-8"] for r in arows], "^:", color=C_GREEN, lw=1.9, ms=5.2, label="Ideal Subaru Coro quad2 |E₁+E₂|² (4–8 λ/D)")
    ax.set_title("(c) SCExAO 3.0 λ/D Lyot & Ideal Coronagraph (Joint Amp + Phase)")
    ax.set_xlabel("Total Wavefront RMS σ_tot = √(σ_m² + σ_n²)")
    ax.set_ylabel("Held-Out Coronagraph Speckle R²")
    ax.set_xlim(0.035, 0.415)
    ax.set_ylim(0.68, 1.03)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.93)

    # (d) Mode truncation at sigma_tot = 0.20 (K = 10..80 of 40m + 40n): mod=0 whitened PCA vs slopes
    ax = axes[1, 1]
    ks = np.array([r["k_kept"] for r in trows], dtype=float)
    ax.plot(ks, [r["oracle"]["core"] for r in trows], "^:", color=C_SLATE, lw=1.6, ms=5.0, label="Oracle (b_m, b_n) (core)")
    ax.plot(ks, [r["oracle"]["1.25-4"] for r in trows], "d:", color=C_TEAL, lw=1.6, ms=5.0, label="Oracle (b_m, b_n) (1.25–4 λ/D)")
    ax.plot(ks, [r["mod0_pca"]["core"] for r in trows], "o-", color=C_BLUE, lw=2.5, ms=6.2, label="mod=0 Whitened PCA (core)")
    ax.plot(ks, [r["mod0_pca"]["1.25-4"] for r in trows], "D-", color=C_GREEN, lw=2.3, ms=5.8, label="mod=0 Whitened PCA (1.25–4 λ/D)")
    ax.plot(ks, [r["mod0_slopes"]["core"] for r in trows], "s--", color=C_ORANGE, lw=1.9, ms=5.2, label="mod=0 Norm-Slopes (core)")
    ax.plot(ks, [r["mod0_slopes"]["1.25-4"] for r in trows], "v--", color=C_PURPLE, lw=2.0, ms=5.5, label="mod=0 Norm-Slopes (1.25–4 λ/D, misses amp)")
    ax.set_title("(d) Mode Truncation at σ_tot = 0.20 (K = 10..80 of 40m + 40n)")
    ax.set_xlabel("Kept WFS Modes K (of 80 Joint Amp + Phase Modes)")
    ax.set_ylabel("Held-Out PSF Variance Explained R²")
    ax.set_xlim(6, 84)
    ax.set_ylim(0.55, 1.03)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.93)

    fig.suptitle(
        "SCExAO Close-Packed 120×120 mod=0 PyWFS under the E₀-Aligned Complex-Field (m_k Amp + n_l Phase) Formalism",
        fontsize=11.1,
        fontweight="bold",
    )
    out_path = out_dir / "fig1_unmod_sensitivity_and_small_amp.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig2_photon_noise_and_sync(out_dir: Path, meta: dict[str, Any]) -> Path:
    """2x2: (a) Joint b_m & b_n recovery vs photons (Int vs Slopes), (b) PSF halo breakthrough, (c) Wiener, (d) Sync."""
    un = meta["unmod_small_aberration"]
    prows = [r for r in un["photon_noise_0p2rad"] if r["photons_per_frame"] > 0]
    wrows = un["wiener_ts_0p2rad"]
    sy = un["sync_faint_mod0"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.1), constrained_layout=True)
    nph = np.array([r["photons_per_frame"] for r in prows], dtype=float)

    # (a) Joint Amp R²(b_m) & Phase R²(b_n) Recovery on SCExAO mod=0: Whitened Intensity (Eq.10) vs Raw vs Slopes
    ax = axes[0, 0]
    ax.semilogx(nph, [r["mod0_full"]["r2_bn"] for r in prows], "o-", color=C_BLUE, lw=2.5, ms=6.2, label="Whitened Int (Eq.10): Phase R²(b_n)")
    ax.semilogx(nph, [r["mod0_full"]["r2_bm"] for r in prows], "s-", color=C_TEAL, lw=2.4, ms=6.0, label="Whitened Int (Eq.10): Amp R²(b_m)")
    ax.semilogx(nph, [r["mod0_raw"]["r2_bm"] for r in prows], "^:", color=C_SKY, lw=1.9, ms=5.2, label="Raw Unweighted Int: Amp R²(b_m)")
    ax.semilogx(nph, [r["mod0_slopes"]["r2_bn"] for r in prows], "v--", color=C_ORANGE, lw=1.9, ms=5.2, label="Classical Norm-Slopes: Phase R²(b_n)")
    ax.semilogx(nph, [r["mod0_slopes"]["r2_bm"] for r in prows], "D--", color=C_PURPLE, lw=2.2, ms=5.8, label="Classical Norm-Slopes: Amp R²(b_m) [BLIND!]")
    r1e4 = next(r for r in prows if r["photons_per_frame"] == 1e4)
    r1e5 = next(r for r in prows if r["photons_per_frame"] == 1e5)
    ax.annotate(
        f"Eq.(10) Whitened Int vs Slopes:\n"
        f"@ 10⁵ ph: amp {r1e5['mod0_full']['r2_bm']:.2f} vs {r1e5['mod0_slopes']['r2_bm']:.2f}\n"
        f"@ 10⁴ ph: amp {r1e4['mod0_full']['r2_bm']:.2f} vs {r1e4['mod0_slopes']['r2_bm']:.2f}\n"
        f"(@ 10⁴ ph phase: {r1e4['mod0_full']['r2_bn']:.2f} vs {r1e4['mod0_slopes']['r2_bn']:.2f})",
        xy=(1e4, r1e4["mod0_full"]["r2_bm"]),
        xytext=(1.15e3, 0.22),
        fontsize=7.1,
        fontweight="bold",
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.2},
    )
    ax.set_title("(a) Joint Amp (b_m) & Phase (b_n) Sensing: Eq.(10) Int vs. Slopes")
    ax.set_xlabel("Photons per WFS Frame (total)")
    ax.set_ylabel("Held-Out Linear State Recovery R²")
    ax.set_ylim(-0.04, 1.05)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.93)

    # (b) Subaru PSF Core & Halo Photon-Noise Ablation (SCExAO mod=0 ONLY: Whitened vs Raw vs Slopes!)
    ax = axes[0, 1]
    ax.semilogx(nph, [r["mod0_full"]["core"] for r in prows], "o-", color=C_DARK, lw=2.3, ms=5.8, label="Whitened Int (Eq.10): Core (<1.25 λ/D)")
    ax.semilogx(nph, [r["mod0_full"]["1.25-4"] for r in prows], "s-", color=C_BLUE, lw=2.6, ms=6.4, label="Whitened Int (Eq.10): 1.25–4 λ/D")
    ax.semilogx(nph, [r["mod0_raw"]["1.25-4"] for r in prows], "D:", color=C_SKY, lw=2.0, ms=5.2, label="Raw Unweighted Int: 1.25–4 λ/D (no 1/√I_ref)")
    ax.semilogx(nph, [r["mod0_slopes"]["1.25-4"] for r in prows], "^--", color=C_PURPLE, lw=2.2, ms=5.8, label="Classical Norm-Slopes: 1.25–4 λ/D (amp blind)")
    ax.semilogx(nph, [r["mod0_full"]["4-8"] for r in prows], "o-", color=C_GREEN, lw=2.1, ms=5.4, label="Whitened Int (Eq.10): 4–8 λ/D")
    ax.semilogx(nph, [r["mod0_slopes"]["4-8"] for r in prows], "v--", color=C_ORANGE, lw=1.8, ms=5.0, label="Classical Norm-Slopes: 4–8 λ/D")
    g_sl = 100.0 * (r1e4["mod0_full"]["1.25-4"] - r1e4["mod0_slopes"]["1.25-4"])
    r3k_p = next(r for r in prows if r["photons_per_frame"] == 3e3)
    g_wh = 100.0 * (r3k_p["mod0_full"]["1.25-4"] - r3k_p["mod0_raw"]["1.25-4"])
    ax.annotate(
        f"1.25–4 λ/D gains (mod=0):\n"
        f"+{g_sl:.1f} pp vs slopes (@ 10⁴ ph)\n"
        f"+{g_wh:.1f} pp from 1/√I_ref (@ 3k ph)",
        xy=(1e4, r1e4["mod0_full"]["1.25-4"]),
        xytext=(1.15e3, 0.04),
        fontsize=7.2,
        fontweight="bold",
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.2},
    )
    ax.set_title("(b) SCExAO mod=0 Photon-Noise Ablation: Whitening & Intensity vs. Slopes")
    ax.set_xlabel("Photons per WFS Frame (total)")
    ax.set_ylabel("Held-Out PSF Variance Explained R²")
    ax.set_ylim(-0.04, 1.05)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.93)

    # (c) Faint-star Wiener temporal denoising on joint amp+phase SCExAO mod=0 stream
    ax = axes[1, 0]
    wnph = np.array([r["photons_per_frame"] for r in wrows], dtype=float)
    ax.semilogx(wnph, [r["raw"]["core"] for r in wrows], "o--", color=C_SKY, lw=1.6, ms=5.0, alpha=0.75, label="Raw mod=0 (core)")
    ax.semilogx(wnph, [r["wiener"]["core"] for r in wrows], "o-", color=C_BLUE, lw=2.4, ms=6.2, label="Wiener-smoothed mod=0 (core)")
    ax.semilogx(wnph, [r["raw"]["1.25-4"] for r in wrows], "s--", color=C_ORANGE, lw=1.7, ms=5.0, label="Raw mod=0 (1.25–4 λ/D)")
    ax.semilogx(wnph, [r["wiener"]["1.25-4"] for r in wrows], "s-", color=C_GREEN, lw=2.4, ms=6.2, label="Wiener-smoothed mod=0 (1.25–4 λ/D)")
    ax.semilogx(wnph, [r["raw"]["4-8"] for r in wrows], "^:", color=C_RED, lw=1.5, ms=4.8, alpha=0.75, label="Raw mod=0 (4–8 λ/D)")
    ax.semilogx(wnph, [r["wiener"]["4-8"] for r in wrows], "^-", color=C_PURPLE, lw=2.2, ms=5.8, label="Wiener-smoothed mod=0 (4–8 λ/D)")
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
    ax.set_title("(c) Faint-Star Temporal Wiener Denoising (Eq.20, 15m+15n)")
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
    ax.set_title("(d) Sub-Frame Self-Sync (Eq.14, Joint Amp+Phase @ 10⁴ ph/fr)")
    ax.set_xlabel("Trial Lag − True Lag [WFS frames]")
    ax.set_ylabel("Held-Out R² (Top 15 PSF PCA Modes)")
    ax.set_ylim(-0.02, 1.24)
    ax.grid(True)
    ax.legend(loc="upper center", fontsize=7.3, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Joint Amplitude + Phase Photon-Noise Study on SCExAO 120×120 mod=0 PyWFS: Whitened Intensity (Eq.10), Wiener Denoising & Self-Sync",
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
    """4x7 visual gallery on Subaru pupil (Phase + Amp) & SCExAO 120x120 mod=0 PyWFS at sigma_tot=0.40, 1e5 ph/fr:
    side-by-side True PSF, Reconstructed PSF (Eq.10), Difference (Int), and Difference (Slopes), with Strehl per sample."""
    un = meta["unmod_small_aberration"]
    gmeta = un["gallery_0p4rad_1e5ph"]
    nph_gal = float(gmeta["photons_per_frame"])
    alpha = arrays["gal__alpha"]
    phi = arrays["gal__phi"]
    pidx = arrays["gal__pidx"]
    npb = int(un["npb"])
    half = float(un["psf_half_ld"])
    psf_t = arrays["gal__psf_true"]
    psf_m = arrays["gal__psf_mean"]
    pred0 = arrays["gal__pred_mod0"]
    pred0_sl = arrays["gal__pred_mod0_slopes"]
    wfs0 = arrays["gal__wfs_mod0"]
    sr_true = arrays["gal__sr_true"]
    sr_pred = arrays["gal__sr_pred"]

    nshow = len(psf_t)
    ext = [-half, half, -half, half]
    vphi = float(np.percentile(np.abs(phi), 99.5))
    vamp = float(np.percentile(np.abs(alpha), 99.5))
    vres = max(
        float(np.percentile(np.abs(psf_t - pred0_sl), 99.6)),
        float(np.percentile(np.abs(psf_t - pred0), 99.8)),
        1.5e-2,
    )
    w_vmax = float(np.percentile(wfs0 * nph_gal, 99.2))
    norm_wfs = PowerNorm(gamma=0.55, vmin=0.0, vmax=max(w_vmax, 1.0))

    fig, axes = plt.subplots(nshow, 7, figsize=(16.8, 10.4), constrained_layout=True)
    titles = (
        "Phase φ [rad]\n(σ_n = 0.36 rad)",
        "Amplitude α\n(σ_m = 0.18)",
        "SCExAO Unmod PyWFS\n(120×120, 10⁵ ph)",
        "True Subaru PSF\n(DL Peak = 1.0)",
        "Rebuilt PSF\n(mod=0 Int, Eq.10)",
        "Diff: True − Rebuilt\n(mod=0 Int, Eq.10)",
        "Diff: True − Rebuilt\n(mod=0 Slopes)",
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
            (np.maximum(pred0[i], 1e-5), "inferno", norm_psf, None, None, True),
            (psf_t[i] - pred0[i], "RdBu_r", norm_res, None, None, True),
            (psf_t[i] - pred0_sl[i], "RdBu_r", norm_res, None, None, True),
        )
        for j, (arr, cmap, norm, vmin, vmax, is_psf) in enumerate(panels):
            ax = axes[i, j]
            if norm is not None:
                im = ax.imshow(arr, cmap=cmap, norm=norm, origin="lower", extent=ext if is_psf else None)
            else:
                im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
            if i == 0:
                ax.set_title(titles[j], fontsize=9.0)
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
            # Overlay Strehl Ratio directly on True PSF (col 3) & Rebuilt PSF (col 4) panels!
            if j == 3:
                ax.text(
                    -half + 0.6,
                    half - 1.7,
                    f"SR = {100.0 * float(sr_true[i]):.1f}%",
                    color="#ffffff",
                    fontsize=8.2,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": "#0f172a", "edgecolor": "none", "alpha": 0.72},
                )
            elif j == 4:
                ax.text(
                    -half + 0.6,
                    half - 1.7,
                    f"SR = {100.0 * float(sr_pred[i]):.1f}%",
                    color="#a7f3d0",
                    fontsize=8.2,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": "#0f172a", "edgecolor": "none", "alpha": 0.72},
                )
            elif j == 5:
                ax.text(
                    -half + 0.6,
                    half - 1.7,
                    f"Halo R² = {100.0 * st['r2_halo_int']:.1f}%",
                    color="#065f46",
                    fontsize=7.6,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ecfdf5", "edgecolor": "#a7f3d0", "alpha": 0.90},
                )
            elif j == 6:
                ax.text(
                    -half + 0.6,
                    half - 1.7,
                    f"Halo R² = {100.0 * st['r2_halo_slopes']:.1f}%",
                    color="#9a3412",
                    fontsize=7.6,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#fff7ed", "edgecolor": "#fdba74", "alpha": 0.90},
                )
            if j == 0:
                ax.set_ylabel(
                    f"Sample {i + 1}\n"
                    f"True SR: {100.0 * st['sr_true']:.1f}%\n"
                    f"Rec SR:  {100.0 * st['sr_pred_int']:.1f}%",
                    fontsize=8.1,
                    fontweight="bold",
                )
            if i == nshow - 1 and j in (0, 1, 2, 4, 6):
                cb_ax = axes[:, j] if j <= 2 else (axes[:, 3:5] if j == 4 else axes[:, 5:7])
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
                            else ("Intensity / DL Peak (Same Scale)" if j == 4 else "Difference (True − Rebuilt, Same Scale)")
                        )
                    )
                )
                cb.set_label(lbl, fontsize=7.6)
                if j == 2 and w_vmax >= 35.0:
                    cb.set_ticks([0.0, 5.0, 15.0, 30.0, float(int(round(w_vmax)))])
                elif j == 6:
                    cb.set_ticks([-vres, -2.0e-3, 0.0, 2.0e-3, vres])
                    cb.set_ticklabels([f"−{vres:.2g}", "−2e−3", "0", "+2e−3", f"+{vres:.2g}"])

    fig.suptitle(
        f"Joint Phase + Amplitude SCExAO mod=0 PSFR Gallery (σ_tot = 0.40, 10⁵ ph/fr, Mean SR = {100.0 * gmeta['mean_strehl']:.1f}%): True vs. Rebuilt & Difference",
        fontsize=11.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig3_unmod_psfr_gallery_0p4rad_1e5ph.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig4_scexao_hessian_channels(out_dir: Path, meta: dict[str, Any]) -> Path:
    """1x3 E0-Aligned Channel Structure (Eqs. 2-5): Rank-2 -> Rank-1 Residual S_perp on Subaru PSF & 3 l/D Lyot."""
    ch = meta["unmod_small_aberration"]["channels"]
    cp = ch["psf"]
    cl = ch["lyot"]
    rep = ch["rep_spectra"]

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.8), constrained_layout=True)

    # (a) Rank-2 H -> Rank-1 Residual (H - g g^T / 4c) Eigenvalue Collapse across Subaru PSF Radius
    ax = axes[0]
    rp = np.array(cp["r_ld"], dtype=float)
    ax.semilogy(rp, cp["lam1_H"], ".", color=C_BLUE, ms=4.2, alpha=0.78, label="λ₁⁺(H) (1st speckle channel)")
    ax.semilogy(rp, cp["lam2_H"], ".", color=C_GREEN, ms=4.2, alpha=0.78, label="λ₂⁺(H) (2nd speckle channel)")
    ax.semilogy(rp, cp["lam1_Sperp"], "x", color=C_PURPLE, ms=3.5, alpha=0.55, label="λ₁⁺(H − ggᵀ/4c) = S_⊥ (Rank-1!)")
    ax.semilogy(rp, cp["lam2_Sperp"], ".", color=C_ORANGE, ms=3.5, alpha=0.60, label="|λ₂(H − ggᵀ/4c)| (WFS T_wfs floor)")
    ax.set_title("(a) Rank-2 H → Rank-1 Residual S_⊥ = H − ggᵀ/(4c)")
    ax.set_xlabel("Angular Separation r [λ/D] (Subaru PSF, 20m + 20n)")
    ax.set_ylabel("Passive Hessian Eigenvalue Magnitude")
    ax.set_xlim(-0.2, 10.6)
    ax.set_ylim(1e-7, 2.0)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.93)

    # (b) Normalized Eigenvalue Spectra (K = 40): Exact Rank-2 S vs Passive H_fit vs Rank-1 S_perp vs Pure-Phase H = S + T
    ax = axes[1]
    idx_ev = np.arange(1, len(rep["psf4p5_fit_H"]) + 1)
    for key, lbl, clr, ls in (
        ("psf4p5_exact_S", "Exact Eq.(5) S = S_∥ + S_⊥ (Rank 2)", C_DARK, ":"),
        ("psf4p5_fit_H", "Passive H_fit (PSF 4.5 λ/D, Rank 2)", C_BLUE, "-"),
        ("psf4p5_fit_Sperp", "Residual H_fit − ggᵀ/4c (Rank 1 = S_⊥!)", C_PURPLE, "-"),
        ("lyot5p0_fit_Sperp", "Lyot 5.0 λ/D Residual S_⊥ (Rank 1!)", C_GREEN, "--"),
        ("psf4p5_purephase_H", "Pure-Phase Eq.(7) H = S + T (T < 0 tail)", C_RED, "-."),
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
    ax.text(3.3, 0.42, "j=1: S_⊥ (Rank 1)\nj=1,2: S_∥+S_⊥ (Rank 2)", fontsize=7.1, color=C_DARK, fontweight="bold")
    ax.text(27.0, 2.2e-4, "Signed tail (j>25):\nT_wfs (Eq.6) &\nT_φ (Eq.7)", fontsize=6.9, color=C_SLATE, fontweight="bold")
    ax.set_title("(b) Eigenvalue Collapse: Rank 2 → Rank 1 (Eq.5)")
    ax.set_xlabel("Sorted Eigenvalue Rank j (K = 40 Modes)")
    ax.set_ylabel("Normalized |λ_j| / |λ_1|")
    ax.set_xlim(0.5, 40.5)
    ax.set_ylim(2e-5, 1.5)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower left", fontsize=6.7, frameon=True, framealpha=0.93)

    # (c) Passive Co-Linear v_par (from g / 2 sqrt(c)) & Perpendicular v_perp (top-1 of H - S_par) Recovery on PSF & Lyot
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
    ax.plot(px_par, py_par, "s-", color=C_DARK, lw=2.1, ms=5.0, label=f"PSF v_∥ from g/(2√c) (med {ch['psf_1p25_8_cos_vpar']:.4f})")
    ax.plot(px_prp, py_prp, "o-", color=C_BLUE, lw=2.3, ms=5.4, label=f"PSF v_⊥ from H−S_∥ (med {ch['psf_1p25_8_cos_vperp']:.3f})")
    ax.plot(lx_prp, ly_prp, "^-", color=C_GREEN, lw=2.3, ms=5.6, label=f"Lyot v_⊥ from H−S_∥ (med {ch['lyot_3p5_9_cos_vperp']:.3f})")
    ax.set_title("(c) Passive E₀-Aligned Field Vector Recovery (0 Probes)")
    ax.set_xlabel("Angular Separation r [λ/D]")
    ax.set_ylabel("Cosine Alignment vs. Exact Eqs.(2)–(5)")
    ax.set_xlim(-0.2, 10.6)
    ax.set_ylim(0.80, 1.015)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Per-Pixel E₀-Aligned Channel Structure (Eqs. 2–5) on SCExAO Optics: Passive Recovery of v_∥ (from g) & Rank-1 v_⊥ (from H − ggᵀ/4c)",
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
    """2x4 composite: NCPA+Bias Lock, Phase vs Amp OG, and 1-DM (1-Sided) vs 2-DM (2-Sided) Real 3 l/D Lyot DH."""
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
    ax.set_title("(c) 1-DM Strehl Lock (Eq.18b)\n(Joint Amp+Phase Sensed)")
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
    ax.plot(sig_og, [r["g_est_fp_linear"] for r in og], "s--", color=C_BLUE, lw=2.0, ms=5.4, label="Focal-plane ||g_n||")
    ax.plot(sig_og, [r["g_est_fp_hessian"] for r in og], "^:", color=C_GREEN, lw=2.1, ms=5.6, label="Focal-plane √||H_nn||")
    max_err_hess = max(abs(r["err_pct_hessian"]) for r in og)
    max_err_25 = max(abs(r["err_pct_hessian"]) for r in og if r["wf_rms_rad"] <= 0.25)
    og_min = min(min(r["g_true_unmod_pywfs"], r["g_est_fp_hessian"], r["g_est_fp_linear"], r["g_true_amp_m"]) for r in og)
    og_max = max(max(r["g_true_unmod_pywfs"], r["g_true_amp_m"]) for r in og)
    ylo_og = og_min - 0.015
    yhi_og = max(1.012, og_max + 0.010)
    ax.text(
        0.042,
        ylo_og + 0.44 * (yhi_og - ylo_og),
        f"Hessian √||H_nn|| err:\n≤ {max_err_25:.2f}% (σ ≤ 0.25)\n≤ {max_err_hess:.2f}% (σ ≤ 0.35)",
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#ecfdf5", "edgecolor": "#6ee7b7"},
        color="#065f46",
    )
    ax.set_title("(d) Physical SCExAO OG (Eq.19)\nPhase (n) vs. Amplitude (m)")
    ax.set_xlabel("Total Residual RMS σ_tot")
    ax.set_ylabel("Median Physical Optical Gain")
    ax.set_xlim(0.03, 0.37)
    ax.set_ylim(ylo_og, yhi_og)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.93)

    # Row 2: Task B — Real 3.0 l/D Lyot with JOINT Static 8% Amp + 0.15 rad Phase NCPA: 1-DM (1-Sided) vs 2-DM (2-Sided)!
    c_bef = np.maximum(arrays["ctrl_b__dm1_before_static"], 1e-8)
    c_dm1 = np.maximum(arrays["ctrl_b__dm1_after_static"], 1e-8)
    c_dm2 = np.maximum(arrays["ctrl_b__dm2_after_static"], 1e-8)
    vmax_c = max(float(c_bef.max()), 1.5e-3)
    norm_c = LogNorm(vmin=1e-6, vmax=vmax_c)
    dh_r = _d_dh_polygon(sign=+1.0)
    dh_l = _d_dh_polygon(sign=-1.0)
    zoom = 8.5

    def _add_lyot_dh(axis: plt.Axes, two_sided: bool = False) -> None:
        axis.add_patch(plt.Circle((0, 0), 3.0, fill=False, ec="#ffffff", lw=1.0, ls=":", alpha=0.85))
        axis.add_patch(Polygon(dh_r, closed=True, fill=False, ec="#38bdf8", lw=1.5, ls="--"))
        if two_sided:
            axis.add_patch(Polygon(dh_l, closed=True, fill=False, ec="#38bdf8", lw=1.5, ls="--"))

    ax = axes[1, 0]
    ax.imshow(c_bef, cmap="inferno", norm=norm_c, origin="lower", extent=ext)
    _add_lyot_dh(ax, two_sided=True)
    ax.set_xlim(-zoom, zoom)
    ax.set_ylim(-zoom, zoom)
    ax.set_title(f"(e) Real 3 λ/D Lyot Before\n(8% Amp + 0.15φ: {hb_1[0]['dh_static_contrast']:.2e})")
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
    ax.axhline(lyot_dl, color=C_SLATE, ls="-.", lw=1.5, label=f"Unaberrated Lyot DL ({lyot_dl:.1e})")
    ax.semilogy(its_b, [r["dh_static_contrast"] for r in hb_c], "o--", color=C_TEAL, lw=1.8, ms=5.2, label="1-DM mod=0 noiseless (1-sided)")
    ax.semilogy(its_b, [r["dh_static_contrast"] for r in hb_1], "o-", color=C_BLUE, lw=2.5, ms=6.2, label="1-DM mod=0 (1-sided, 10⁴ ph)")
    ax.semilogy(its_b, [r["dh_static_contrast"] for r in hb_2], "D-", color=C_GREEN, lw=2.3, ms=5.8, label="2-DM mod=0 (2-sided, 10⁴ ph)")
    ratio_1 = hb_1[0]["dh_static_contrast"] / max(hb_1[-1]["dh_static_contrast"], 1e-12)
    ratio_2 = hb_2[0]["dh_static_contrast"] / max(hb_2[-1]["dh_static_contrast"], 1e-12)
    ax.set_title(f"(h) Lyot DH Convergence (0 Probes)\n(1-DM {ratio_1:.0f}× | 2-DM {ratio_2:.0f}× cut)")
    ax.set_xlabel("Passive Telemetry Iteration")
    ax.set_ylabel("Static DH Contrast (I / I_DL,peak)")
    ax.set_xticks(its_b)
    c_min = min(min(r["dh_static_contrast"] for r in h) for h in (hb_c, hb_1, hb_2))
    c_max = max(max(r["dh_static_contrast"] for r in h) for h in (hb_c, hb_1, hb_2))
    ax.set_ylim(max(c_min * 0.65, 3e-6), c_max * 1.45)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Unified Passive Control on SCExAO (10⁴ ph/fr, Joint Amp + Phase): NCPA Lock, Phase/Amp OG & 1-DM (1-Sided) vs. 2-DM (2-Sided) Lyot DH",
        fontsize=11.0,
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
    ax.plot(lags, ls["llowfs_to_nir_quad"], "s-", color=C_BLUE, lw=2.3, ms=4.5, label="LLOWFS(14) → NIR PSF (Hessian)")
    ax.plot(lags, ls["wfs2_to_vis_lin"], "^:", color=C_RED, lw=1.7, ms=4.0, label="Unmod WFS2(25) → Vis PSF (Linear ≈ 0!)")
    ax.plot(lags, ls["wfs2_to_vis_quad"], "D-", color=C_GREEN, lw=2.2, ms=4.2, label="Unmod WFS2(25) → Vis PSF (Hessian +0.45)")
    ax.axvline(rt["best_lag_llowfs_ms"], color=C_BLUE, ls=":", lw=1.2, alpha=0.8)
    ax.set_title("(a) Real 30 s Lag Scan: Hessian Survives EOF Whitening")
    ax.set_xlabel("Trial Lag τ (PSF lags WFS) [ms]")
    ax.set_ylabel("Held-Out R² (Top 15 PSF PCA Modes)")
    ax.set_ylim(-0.08, 0.62)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax = axes[0, 1]
    exps = sorted({int(r["exposure_ms"]) for r in erows})
    styles = (
        ("psf_vis_final", "Vis I (0.75 μm)", C_BLUE, "o"),
        ("psf_nir_final", "NIR H (1.65 μm)", C_GREEN, "s"),
        ("psf_nir_coro", "H Lyot Coro", C_RED, "D"),
    )
    for cname, lbl, clr, mk in styles:
        sub = {int(r["exposure_ms"]): r for r in erows if r["camera"] == cname}
        ax.semilogx(exps, [sub[e]["r2_struct_all"] for e in exps], f"{mk}-", color=clr, lw=2.4, ms=6.0, label=f"{lbl}: Struct Quad (43 f.)")
        ax.semilogx(exps, [sub[e]["r2_lin_all"] for e in exps], f"{mk}--", color=clr, lw=1.5, ms=4.8, alpha=0.62, label=f"{lbl}: Linear LLOWFS")
    sub_c = {int(r["exposure_ms"]): r for r in erows if r["camera"] == "psf_nir_coro"}
    ax.semilogx(exps, [sub_c[e]["r2_struct_6_9p5"] for e in exps], "^:", color="#9f1239", lw=2.0, ms=5.5, label="Lyot Coro 6–9.5 λ/D (Struct Quad)")
    ax.set_xticks(exps)
    ax.set_xticklabels([str(e) for e in exps])
    ax.set_title("(b) Exposure Scaling: Multi-Sensor Quad Beats Linear")
    ax.set_xlabel("Science Exposure Time [ms] (exact 2 kHz feature averaging)")
    ax.set_ylabel("Held-Out Variance Explained R²")
    ax.set_ylim(-0.02, 1.32)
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
    cats = ["Vis PSF\n(0.75 μm)", "NIR PSF\n(1.65 μm)", "Lyot Coro\n(1.65 μm)"]
    keys = ("psf_vis_final", "psf_nir_final", "psf_nir_coro")
    x = np.arange(len(cats))
    w = 0.19
    v_lin = [e100[k]["r2_lin_all"] for k in keys]
    v_str = [e100[k]["r2_struct_all"] for k in keys]
    v_ful = [e100[k]["r2_full_all"] for k in keys]
    v_xrc = [max(cr[k]["peak_corr_r2"], 0.0) for k in keys]
    for bars in (
        ax.bar(x - 1.5 * w, v_lin, w, color=C_ORANGE, label="Linear LLOWFS (15 f., Block-CV R²)"),
        ax.bar(x - 0.5 * w, v_str, w, color=C_BLUE, label="Struct Quad (43 f., Block-CV R²)"),
        ax.bar(x + 0.5 * w, v_ful, w, color=C_PURPLE, label="Full Hessian (134 f., Block-CV R²)"),
        ax.bar(x + 1.5 * w, v_xrc, w, color=C_GREEN, label="Cross-Regime R0+R1→R2 Peak Corr r"),
    ):
        for b in bars:
            hv = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, hv + 0.015, f"{hv:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_title("(d) 100 ms Model Comparison & Cross-Regime Generalization (R0+R1 → R2)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Held-Out R² / Cross-Regime Correlation r")
    ax.set_ylim(0.0, 1.12)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Real 30 s Unmodulated (mod = 0 λ/D) 3-Stage Subaru AO3k + SCExAO Telemetry Validation (mV = mH = 8.0)",
        fontsize=11.4,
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
        ("psf_nir_coro", "H-band 3 λ/D Lyot Coro", 2.50),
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

        vmin_i = max(float(np.percentile(y_t, 5)), 1e-3 * float(y_t.max()))
        vmax_i = float(y_t.max())
        norm_i = LogNorm(vmin=vmin_i, vmax=vmax_i)
        dv = max(float(np.percentile(np.abs(y_t - y_m), 99.2)), 1e-3)
        norm_d = SymLogNorm(linthresh=0.08 * dv, vmin=-dv, vmax=dv)

        panels = (
            (np.maximum(y_t, vmin_i), "inferno", norm_i),
            (np.maximum(y_p, vmin_i), "inferno", norm_i),
            (y_t - y_m, "RdBu_r", norm_d),
            (y_t - y_p, "RdBu_r", norm_d),
        )
        for col_j, (arr, cmap, norm) in enumerate(panels):
            ax = axes[row_i, col_j]
            im = ax.imshow(arr, cmap=cmap, norm=norm, origin="lower", extent=ext)
            if cname == "psf_nir_coro":
                ax.add_patch(plt.Circle((0, 0), 3.0, fill=False, ec="#facc15", lw=1.0, ls="--", alpha=0.85))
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
                cb.set_label("ADU", fontsize=8.0)
            elif col_j == 3:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cb.set_label("ΔADU", fontsize=8.0)
                cb.set_ticks([-dv, 0.0, dv])
                cb.set_ticklabels([f"−{dv:.1g}", "0", f"+{dv:.1g}"])

    fig.suptitle(
        "Held-Out 100 ms 2D PSF & Coronagraphic Reconstructions on Real Unmodulated AO3k + SCExAO Telemetry",
        fontsize=11.4,
        fontweight="bold",
    )
    out_path = out_dir / "fig7_real_ao3k_psf_reconstructions.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(
    *,
    out_dir: Path,
    meta: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> list[Path]:
    """Clean stale figure PNGs and render all 7 SCExAO E0-aligned complex-field figures."""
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
    return figs
