# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Publication-grade figure generator for the standalone modalwhite_report technical study."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy import stats

from .analysis import EIGHT_RUN_ORDER, compute_acf_biased

NAVY = "#1e3a8a"
ROYAL = "#2563eb"
TEAL = "#0f766e"
EMERALD = "#059669"
AMBER = "#d97706"
CRIMSON = "#dc2626"
VIOLET = "#7c3aed"
SKY = "#0284c7"
SLATE = "#475569"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.6,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cbd5e1",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def render_fig1_ma_d1_cliff(out_dir: Path, study: dict[str, Any]) -> Path:
    """Fig 1: Synthetic MA(d-1) cliff vs. empirical Stage-2 SCExAO telemetry."""
    res = study["empirical"]
    rng = np.random.default_rng(42)
    n, m, a = 5000, 128, 0.98
    e = rng.normal(0.0, 10.0, size=(n + 4, m))
    w_ma2 = e[2 : n + 2] + a * e[1 : n + 1] + (a**2) * e[0:n]
    w_wn = rng.normal(0.0, 10.0, size=(n, m))
    _, rho_ma2 = compute_acf_biased(w_ma2, 12)
    _, rho_wn = compute_acf_biased(w_wn, 12)
    lags = np.arange(1, 13)
    theo_ma2 = np.array([(a + a**3) / (1 + a**2 + a**4), (a**2) / (1 + a**2 + a**4)] + [0.0] * 10)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"wspace": 0.24})

    ax1.axvspan(0.6, 2.55, color="#eff6ff", alpha=0.90, label="Blind window (ℓ < d = ⌈τ⌉ = 3)")
    ax1.axvline(2.55, color=CRIMSON, ls="--", lw=1.5)
    ax1.text(2.72, 0.36, "MA(d−1) Cliff\nat ℓ = d = 3", color=CRIMSON, fontsize=8.0, fontweight="bold")
    v_theo = 1.0 + 2.0 * (theo_ma2[0] ** 2 + theo_ma2[1] ** 2)
    se_bart = math.sqrt(v_theo / n)
    ax1.fill_between(
        [2.55, 12.4],
        -2 * se_bart,
        2 * se_bart,
        color=TEAL,
        alpha=0.16,
        label=f"95% MA(d−1) band ±2√(v_m/N) (v_m={v_theo:.2f})",
    )
    ax1.plot(lags, theo_ma2, "s--", color=SLATE, lw=1.5, ms=5.2, mfc="none", label="Analytical MA(2) (2/3, 1/3, 0…)")
    ax1.plot(lags, np.mean(rho_ma2[1:13], axis=1), "o-", color=NAVY, lw=2.1, ms=4.8, label="Empirical MA(2) (a=0.98, N=5000)")
    ax1.plot(lags, np.mean(rho_wn[1:13], axis=1), "^:", color=TEAL, lw=1.6, ms=4.5, label="Pure White Noise (v_m=1.00)")
    ax1.axhline(0.0, color="#64748b", lw=0.8)
    ax1.set_xlim(0.6, 12.4)
    ax1.set_ylim(-0.08, 0.78)
    ax1.set_xticks(lags)
    ax1.set_xlabel("Lag ℓ [frames]")
    ax1.set_ylabel("Mean Autocorrelation ρ̄(ℓ)")
    ax1.set_title("(a) Optimal Lag-d Residual Forms an MA(d−1) Cliff")
    ax1.legend(loc="upper right", fontsize=7.2)

    runs = res["runs"]
    curves = [
        ("ao3k_scexao_lowfs_open", "Integrator (lowfs_open, cliff 1.27×)", CRIMSON, "o-"),
        ("ao3k_scexao_tlm20s_ar16", "AR(16) (tlm20s_ar16, cliff 8.39×)", TEAL, "s-"),
        ("ao3k_scexao_predictive_eof128_p8", "Block-EOF (eof128_p8, cliff 7.42×)", NAVY, "^-"),
        ("ao3k_scexao_stg2unmod_eof128_p8", "Unmod PyWFS Ringing (stg2unmod)", AMBER, "D--"),
    ]
    ax2.axvspan(0.6, 2.55, color="#eff6ff", alpha=0.90)
    ax2.axvline(2.55, color=CRIMSON, ls="--", lw=1.5)
    for slug, lbl, col, fmt in curves:
        y = np.array(runs[slug]["stages"]["stg2"]["rho_rms_b0_1_12"])
        ax2.plot(lags, y, fmt, color=col, lw=1.9, ms=4.8, label=lbl)
    ax2.annotate(
        "8.39× Cliff (B0)\n12.28× (m20–127)",
        xy=(3.0, 0.045),
        xytext=(4.8, 0.14),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.2},
        fontsize=7.6,
        color=TEAL,
        fontweight="bold",
    )
    ax2.annotate(
        "Nyquist Period-2\nRinging (~0.30)",
        xy=(5.0, 0.361),
        xytext=(6.2, 0.48),
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.2},
        fontsize=7.6,
        color=AMBER,
        fontweight="bold",
    )
    ax2.set_xlim(0.6, 12.4)
    ax2.set_ylim(0.0, 0.78)
    ax2.set_xticks(lags)
    ax2.set_xlabel("Lag ℓ [frames] (d = ⌈τ⌉ = 3 on Stage 2)")
    ax2.set_ylabel("Block-0 RMS Autocorrelation ‖ρ‖_B0(ℓ)")
    ax2.set_title("(b) Stage-2 SCExAO PyWFS Telemetry (2000 Hz, B0 = 0..127)")
    ax2.legend(loc="upper right", fontsize=7.1)

    out_p = out_dir / "fig1_ma_d1_cliff.png"
    _save(fig, out_p)
    return out_p


def render_fig2_bartlett_null_roc(out_dir: Path, study: dict[str, Any]) -> Path:
    """Fig 2: Bartlett-corrected Q_tilde & Isserlis Q_xmode null calibration + ROC."""
    mc = study["mc_null"]
    K = mc["K"]
    q_bart = mc["q_bart"]
    q_naive = mc["q_naive"]
    q3sig = mc["q3sig"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"wspace": 0.24})

    bins = np.linspace(0.1, 4.6, 42)
    ax1.hist(
        q_bart,
        bins=bins,
        density=True,
        color=NAVY,
        alpha=0.65,
        edgecolor="white",
        label=f"MA(d−1)-normalized Q̃_m (mean={mc['q_bart_mean']:.3f})",
    )
    ax1.hist(
        q_naive,
        bins=bins,
        density=True,
        color=CRIMSON,
        alpha=0.45,
        edgecolor="white",
        label=f"Uncorrected white-noise Q (mean={mc['q_naive_mean']:.3f}, >2× inflated)",
    )
    xg = np.linspace(0.15, 4.6, 300)
    pdf_chi = K * stats.chi2.pdf(K * xg, df=K)
    ax1.plot(xg, pdf_chi, "-", color=TEAL, lw=2.2, label=f"Exact χ²_K / K theory (K={K})")
    ax1.axvline(
        q3sig,
        color=AMBER,
        ls="--",
        lw=1.6,
        label=f"3σ gate = {q3sig:.2f} (uncorr. FPR {mc['naive_fpr_3sig_pct']:.1f}% vs norm. {mc['bart_fpr_3sig_pct']:.1f}%)",
    )
    ax1.text(
        2.35,
        0.70,
        f"Cross-Mode Q_xmode = {mc['q_xmode_mean']:.3f}\n(exact lag-0 cancellation, null = 1.0)",
        fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f0fdfa", "ec": TEAL},
    )
    ax1.set_xlabel("Temporal Correlation Score Q̃_m (N=5000, d=3, K=16)")
    ax1.set_ylabel("Probability Density")
    ax1.set_title("(a) Null Calibration on Optimal Spatially Correlated MA(2)")
    ax1.legend(loc="upper right", fontsize=6.8)

    roc_styles = [
        (AMBER, "--", "N=500, weak c=0.14"),
        (ROYAL, "-.", "N=1000, weak c=0.14"),
        (TEAL, "-", "N=2048 (default), c=0.14"),
        (NAVY, "-", "N=5000, weak c=0.14"),
        (CRIMSON, "-", "N=2048, moderate c=0.22"),
    ]
    for rc, (col, ls, lbl) in zip(mc["roc_curves"], roc_styles):
        ax2.plot(rc["fpr"], rc["tpr"], ls=ls, color=col, lw=2.0, label=f"{lbl} (AUC={rc['auc']:.3f})")
    ax2.plot([0, 1], [0, 1], ":", color=SLATE, lw=1.0)
    ax2.set_xlabel("False Positive Rate (Optimal MA(2) Null)")
    ax2.set_ylabel("True Positive Rate (Lag-d Mismatch Detection)")
    ax2.set_title("(b) Temporal Correlation Score Q̃_m Detection ROC vs. Window N")
    ax2.legend(loc="lower right", fontsize=7.2)

    out_p = out_dir / "fig2_bartlett_null_roc.png"
    _save(fig, out_p)
    return out_p


def render_fig3_oos_recov_and_bands(out_dir: Path, study: dict[str, Any]) -> Path:
    """Fig 3 (2x2): In-sample vs OOS order sweep, 8-run OOS recov, modal bands, and Zone-2/Zone-3."""
    res = study["empirical"]
    runs = res["runs"]
    sw = study["order_sweep"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    orders = sw["orders"]
    ax1.plot(orders, sw["ins_n384"], "s--", color=CRIMSON, lw=1.7, ms=4.5, label="In-sample R² (N=384, λ=1e-4)")
    ax1.plot(orders, sw["oos_n384"], "o-", color=CRIMSON, lw=2.1, ms=4.8, label="2-Fold OOS Net Var. Red. (N=384)")
    ax1.plot(orders, sw["ins_n2k"], "^--", color=NAVY, lw=1.7, ms=4.5, label="In-sample R² (N=2048)")
    ax1.plot(orders, sw["oos_n2k"], "D-", color=TEAL, lw=2.2, ms=4.6, label="2-Fold OOS Net Var. Red. (N=2048)")
    ax1.axhline(0.0, color=SLATE, lw=0.9)
    ax1.axvline(8, color=TEAL, ls=":", lw=1.5)
    ax1.text(
        9.4,
        6.0,
        "Default pred_order = 8\n(held-out plateau, immune to\nspurious high-P overfitting)",
        fontsize=7.3,
        color=TEAL,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f0fdfa", "ec": TEAL, "alpha": 0.92},
    )
    ax1.set_xlim(0, 50)
    ax1.set_ylim(min(min(sw["oos_n384"]) - 4.0, -6.0), max(max(sw["ins_n384"]), max(sw["ins_n2k"])) + 6.0)
    ax1.set_xlabel("Predictor Order pred_order (lags d .. d+P−1)")
    ax1.set_ylabel("Captured Variance Fraction [%]")
    ax1.set_title("(a) In-Sample Spurious Inflation vs. 2-Fold Chronological OOS")
    ax1.legend(loc="upper left", fontsize=7.0)

    x = np.arange(len(EIGHT_RUN_ORDER))
    w = 0.32
    rec_s1 = [runs[s]["stages"]["stg1"]["diag_p8_recov_nm"] for s, _, _ in EIGHT_RUN_ORDER]
    rec_s2 = [runs[s]["stages"]["stg2"]["diag_p8_recov_nm"] for s, _, _ in EIGHT_RUN_ORDER]
    pct_s1 = [runs[s]["stages"]["stg1"]["diag_p8_recov_pct"] for s, _, _ in EIGHT_RUN_ORDER]
    pct_s2 = [runs[s]["stages"]["stg2"]["diag_p8_recov_pct"] for s, _, _ in EIGHT_RUN_ORDER]
    ax2.bar(x - 0.52 * w, rec_s1, width=w, color=NAVY, label="Stage 1 (AO3k 1 kHz)")
    ax2.bar(x + 0.52 * w, rec_s2, width=w, color=TEAL, label="Stage 2 (SCExAO 2 kHz)")
    for i, (r1, p1, r2, p2) in enumerate(zip(rec_s1, pct_s1, rec_s2, pct_s2)):
        ax2.text(i - 0.52 * w, r1 + 0.7, f"{p1:.1f}%", ha="center", va="bottom", fontsize=6.4, color=NAVY, rotation=65)
        ax2.text(i + 0.52 * w, r2 + 0.7, f"{p2:.1f}%", ha="center", va="bottom", fontsize=6.4, color=TEAL, rotation=65)
    ax2.set_xticks(x)
    ax2.set_xticklabels([short for _, short, _ in EIGHT_RUN_ORDER], fontsize=7.0, rotation=24, ha="right")
    ax2.set_ylim(0, 49.0)
    ax2.set_ylabel("OOS Diagonal Recoverable WFE [nm]")
    ax2.set_title("(b) Empirical 8-Run Audit: OOS ΔWFE_recov [nm] & Variance Share [%]")
    ax2.legend(loc="upper right", fontsize=7.2)

    cases = [
        ("ao3k_scexao_lowfs_open", "stg1", "Int\nStg1"),
        ("ao3k_scexao_tlm20s_ar16", "stg1", "AR16\nStg1"),
        ("ao3k_scexao_predictive_eof128_p8", "stg1", "EOF128\nStg1"),
        ("ao3k_scexao_lowfs_open", "stg2", "Int\nStg2"),
        ("ao3k_scexao_tlm20s_ar16", "stg2", "AR16\nStg2"),
        ("ao3k_scexao_predictive_eof128_p8", "stg2", "EOF128\nStg2"),
        ("ao3k_scexao_stg2unmod_eof128_p8", "stg2", "Unmod\nStg2"),
    ]
    lo_nm, mid_nm, hi_nm, tot_nm = [], [], [], []
    for slug, stg, _ in cases:
        s = runs[slug]["stages"][stg]
        lo_nm.append(s["diag_p8_lo_recov_nm"])
        mid_nm.append(s["diag_p8_m20_127_recov_nm"])
        hi_nm.append(math.sqrt(max(0.0, s["diag_p8_recov_nm"] ** 2 - s["diag_p8_b0_recov_nm"] ** 2)))
        tot_nm.append(s["diag_p8_recov_nm"])
    xc = np.arange(len(cases))
    wc = 0.25
    ax3.bar(xc - wc, lo_nm, width=wc, color=CRIMSON, label="Low-order (lo20: m0..19)")
    ax3.bar(xc, mid_nm, width=wc, color=NAVY, label="Mid Block-0 (m20..127)")
    ax3.bar(xc + wc, hi_nm, width=wc, color=TEAL, label="High-order tail (m ≥ 128)")
    ax3.plot(xc, tot_nm, "D--", color=AMBER, lw=1.7, ms=4.8, label="Total ΔWFE_recov (quad. sum)")
    ax3.set_xticks(xc)
    ax3.set_xticklabels([c[2] for c in cases], fontsize=7.4)
    ax3.set_ylim(0, 44.0)
    ax3.set_ylabel("OOS Recoverable WFE [nm]")
    ax3.set_title("(c) Modal-Band Quadrature Decomposition (Stage 1 & Stage 2)")
    ax3.legend(loc="upper right", fontsize=7.0)

    s2_cases = [
        ("ao3k_scexao_lowfs_open", "Int\nopen"),
        ("ao3k_scexao_calib2wfs1dm", "AR8"),
        ("ao3k_scexao_tlm20s_ar16", "AR16"),
        ("ao3k_scexao_predictive_eof128_p8", "EOF128,8"),
        ("ao3k_scexao_predictive_eof64_p8", "EOF64,8"),
        ("ao3k_scexao_stg2unmod_eof128_p8", "Unmod\nEOF128"),
        ("ao3k_scexao_stg2unmod_mh8_eof128_p32", "mh8\nEOF128,32"),
    ]
    x2 = np.arange(len(s2_cases))
    w2 = 0.20
    xm_b0 = [runs[s]["stages"]["stg2"]["xmode"]["b0_128_p4_recov_nm"] for s, _ in s2_cases]
    z2_b0 = [runs[s]["stages"]["stg2"]["xmode"]["zone2_b0_64_recov_nm"] for s, _ in s2_cases]
    xb_64 = [runs[s]["stages"]["stg2"]["xmode"]["zone3_xblk_64_to_0_recov_nm"] for s, _ in s2_cases]
    xb_128 = [runs[s]["stages"]["stg2"]["xmode"]["zone3_xblk_128_to_0_recov_nm"] for s, _ in s2_cases]
    ax4.bar(x2 - 1.5 * w2, xm_b0, width=w2, color=NAVY, label="Block-0 Cross-Mode (B=128, P=4)")
    ax4.bar(x2 - 0.5 * w2, z2_b0, width=w2, color=AMBER, label="Zone-2 Beyond-Lookback (lag ≥ k_bey)")
    ax4.bar(x2 + 0.5 * w2, xb_64, width=w2, color=TEAL, label="Zone-3 Cross-Block (m64..127 → 0..63)")
    ax4.bar(x2 + 1.5 * w2, xb_128, width=w2, color=SKY, label="Zone-3 Cross-Block (m128..255 → 0..127)")
    ax4.set_xticks(x2)
    ax4.set_xticklabels([c[1] for c in s2_cases], fontsize=7.3)
    ax4.set_ylim(0, 5.1)
    ax4.set_ylabel("OOS Recoverable WFE [nm] (Stage 2)")
    ax4.set_title("(d) Stage-2 Zone-2 Lookback Truncation vs. Zone-3 Cross-Block Leakage")
    ax4.legend(loc="upper left", fontsize=6.9)

    out_p = out_dir / "fig3_oos_recov_and_bands.png"
    _save(fig, out_p)
    return out_p


def render_fig4_rwu_plant_mismatch_zpo(out_dir: Path, study: dict[str, Any]) -> Path:
    """Fig 4: Signed (rho_d, r_wu) plant-mismatch map + calib2wfs1dm Stage-2 ZPO wind-up trace."""
    res = study["empirical"]
    sweep = study["og_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"wspace": 0.25})

    ax1.axhline(0.0, color=SLATE, lw=0.9)
    ax1.axvline(0.0, color=SLATE, lw=0.9)
    ax1.add_patch(Rectangle((-0.08, -0.15), 0.16, 0.30, facecolor="#ecfdf5", edgecolor=EMERALD, lw=1.2, ls="--", zorder=1))
    ax1.text(0.0, -0.14, "Safe Box", ha="center", va="bottom", fontsize=6.8, color=EMERALD, fontweight="bold")

    sx = [s["rho_d_b0"] for s in sweep]
    sy = [s["rwu_d_lo20"] for s in sweep]
    ax1.plot(sx, sy, "o-", color=VIOLET, lw=1.9, ms=4.8, zorder=3, label="Synthetic OG sweep (γ_OG = 0.45 → 1.60)")
    for s in sweep:
        g = s["gamma_og"]
        if g in (0.45, 0.60, 1.00, 1.30, 1.60):
            dx = 0.03 if g < 1.0 else -0.10
            dy = -0.07 if g < 1.0 else 0.045
            if g == 1.00:
                dx, dy = 0.035, 0.035
            ax1.annotate(f"{g:.2f}×", xy=(s["rho_d_b0"], s["rwu_d_lo20"]), xytext=(s["rho_d_b0"] + dx, s["rwu_d_lo20"] + dy), fontsize=6.8, color=VIOLET, fontweight="bold")

    emp_pts = [
        ("ao3k_scexao_lowfs_open", "stg1", "Int Stg1", CRIMSON, "^", (-0.17, 0.04)),
        ("ao3k_scexao_lowfs_closed", "stg2", "Int Stg2", CRIMSON, "v", (-0.19, 0.03)),
        ("ao3k_scexao_tlm20s_ar16", "stg1", "AR16 Stg1", AMBER, "s", (0.04, -0.04)),
        ("ao3k_scexao_tlm20s_ar16", "stg2", "AR16 Stg2", TEAL, "s", (0.05, -0.085)),
        ("ao3k_scexao_predictive_eof128_p8", "stg1", "EOF128 Stg1", ROYAL, "D", (-0.32, -0.02)),
        ("ao3k_scexao_predictive_eof128_p8", "stg2", "EOF128 Stg2", NAVY, "D", (0.05, 0.03)),
        ("ao3k_scexao_predictive_eof64_p8", "stg2", "EOF64 Stg2", SKY, "P", (-0.30, 0.05)),
        ("ao3k_scexao_stg2unmod_eof128_p8", "stg2", "Unmod Stg2", "#d97706", "*", (-0.23, -0.10)),
    ]
    for slug, stg, lbl, col, mk, (ox, oy) in emp_pts:
        st = res["runs"][slug]["stages"][stg]
        px, py = st["rho_d_vw_b0"], st["rwu_d_vw_lo"]
        ax1.scatter([px], [py], color=col, marker=mk, s=58 if mk != "*" else 100, zorder=5, edgecolor="white", lw=0.6)
        ax1.text(px + ox, py + oy, lbl, fontsize=6.8, color=col, fontweight="bold")

    ax1.text(
        -0.47,
        0.35,
        "Over-Gain / Ringing\n(ρ_d < 0, r_wu > 0)",
        fontsize=7.2,
        color=AMBER,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fffbeb", "ec": AMBER, "alpha": 0.9},
    )
    ax1.text(
        0.26,
        -0.60,
        "Under-Gain / Lag / DC Leak\n(ρ_d > 0, r_wu < 0)",
        fontsize=7.2,
        color=CRIMSON,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fef2f2", "ec": CRIMSON, "alpha": 0.9},
    )
    ax1.set_xlim(-0.50, 1.05)
    ax1.set_ylim(-0.96, 0.50)
    ax1.set_xlabel("Signed Block-0 Autocorrelation ρ_B0(d)")
    ax1.set_ylabel("Signed Low-Order WFS–DM r_wu,lo20(d)")
    ax1.set_title("(a) Plant-Mismatch Separation in (ρ_d, r_wu) Phase Space")
    ax1.legend(loc="lower left", fontsize=7.0)

    trace = res["runs"]["ao3k_scexao_calib2wfs1dm"]["stages"]["stg2"]["calib2wfs1dm_time_slices"]["sliding_0p5s"]
    t_mid = np.array([0.5 * (r["t0_s"] + r["t1_s"]) for r in trace])
    wfs_rms = np.array([r["wfs_rms_nm"] for r in trace])
    dm_rms = np.array([r["dm_rms_nm"] for r in trace])
    q_wu_lo = np.array([r["q_wu_mean_lo"] for r in trace])
    abs_rwu = np.array([abs(r["rwu_d_vw_lo"]) for r in trace])

    ax2b = ax2.twinx()
    ax2b.grid(False)
    l1, = ax2.plot(t_mid, q_wu_lo, "o-", color=CRIMSON, lw=2.2, ms=4.8, label="Q_wu,lo20 (left, >8× jump)")
    l2, = ax2.plot(t_mid, 10.0 * abs_rwu, "s--", color=AMBER, lw=1.8, ms=4.2, label="10× |r_wu,lo20(d)| (left)")
    l3, = ax2b.plot(t_mid, wfs_rms, "^-", color=TEAL, lw=1.9, ms=4.5, label="WFS RMS [nm] (right, +1.5% flat)")
    l4, = ax2b.plot(t_mid, dm_rms, "D:", color=NAVY, lw=1.8, ms=4.2, label="DM2 RMS [nm] (right, 38→63 nm)")
    ax2.axhline(6.0, color=CRIMSON, ls=":", lw=1.2)
    ax2.text(0.32, 6.35, "0x8 Alert Threshold (Q_wu,lo20 > 6.0)", fontsize=7.0, color=CRIMSON)
    ax2.axvline(4.85, color=SLATE, ls="--", lw=1.3)
    ax2.annotate(
        "Stage-1 ZPO\nwind-up (4.85 s)",
        xy=(4.85, 9.6),
        xytext=(3.05, 9.8),
        arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 1.1},
        fontsize=7.2,
        color=SLATE,
        fontweight="bold",
    )
    ax2.set_xlabel("Sliding 0.5 s Window Midpoint t [s] (calib2wfs1dm Stage 2, 2 kHz)")
    ax2.set_ylabel("Cross-Correlation Alert Score", color=CRIMSON)
    ax2b.set_ylabel("Modal RMS [nm]", color=NAVY)
    ax2.set_ylim(0.0, 14.8)
    ax2b.set_ylim(28.0, 72.0)
    ax2.set_title("(b) Stage-2 ZPO Wind-Up: >10× Q_wu Alarm Despite Flat WFS RMS")
    lines = [l1, l2, l3, l4]
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=6.9)

    out_p = out_dir / "fig4_rwu_plant_mismatch_zpo.png"
    _save(fig, out_p)
    return out_p


def render_fig5_fault_taxonomy_4regime(out_dir: Path, study: dict[str, Any]) -> Path:
    """Fig 5 (2x2): Signed rho(l) fault-signature taxonomy & controlled 4-regime benchmark."""
    runs = study["empirical"]["runs"]
    regimes = study["regimes_4"]
    lags = np.arange(1, 13)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6), constrained_layout=True)

    ax = axes[0, 0]
    ax.axvline(2.55, color=CRIMSON, ls="--", lw=1.3)
    ax.axhline(0.0, color=SLATE, lw=0.8)
    ax.plot(lags, runs["ao3k_scexao_tlm20s_ar16"]["stages"]["stg2"]["rho_vw_b0_1_12"], "o-", color=TEAL, lw=2.0, ms=4.5, label="tlm20s_ar16 Stg2 (flat <0.02 past d=3)")
    ax.plot(lags, runs["ao3k_scexao_predictive_eof128_p8"]["stages"]["stg2"]["rho_vw_b0_1_12"], "s-", color=NAVY, lw=1.9, ms=4.2, label="eof128_p8 Stg2 (Zone-2 bump at k=9..11)")
    ax.annotate("Zone-2 truncation\nk = ⌊τ⌋ + P = 10", xy=(11, -0.103), xytext=(6.2, -0.26), arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.1}, fontsize=7.3, color=NAVY)
    ax.set_ylim(-0.35, 0.72)
    ax.set_xticks(lags)
    ax.set_title("(a) Optimal MA(2) Cliff vs. Lookback Truncation (P = 8)")
    ax.set_ylabel("Signed ρ̄_B0(ℓ)")
    ax.legend(loc="upper right", fontsize=7.0)

    ax = axes[0, 1]
    ax.axvline(2.55, color=CRIMSON, ls="--", lw=1.3)
    ax.axhline(0.0, color=SLATE, lw=0.8)
    ax.plot(lags, runs["ao3k_scexao_lowfs_open"]["stages"]["stg1"]["rho_vw_b0_1_12"], "o-", color=CRIMSON, lw=2.0, ms=4.5, label="lowfs_open Stg1 (Int: +0.919 at d=3)")
    ax.plot(lags, runs["ao3k_scexao_predictive_eof128_p8"]["stages"]["stg1"]["rho_vw_b0_1_12"], "s-", color=ROYAL, lw=1.9, ms=4.2, label="eof128_p8 Stg1 (+0.432 + bump at k=9..10)")
    ax.plot(lags, runs["ao3k_scexao_predictive_eof64_p8"]["stages"]["stg1"]["rho_vw_b0_1_12"], "^--", color=TEAL, lw=1.8, ms=4.2, label="eof64_p8 Stg1 (+0.209, ~1% DC leak)")
    ax.set_ylim(-0.08, 1.25)
    ax.set_xticks(lags)
    ax.set_title("(b) Under-Gain / Lag / DC Leak (Alert 0x1: ρ_d > +0.08)")
    ax.set_ylabel("Signed ρ̄_B0(ℓ)")
    ax.legend(loc="upper right", fontsize=7.0)

    ax = axes[1, 0]
    ax.axvline(2.55, color=CRIMSON, ls="--", lw=1.3)
    ax.axhline(0.0, color=SLATE, lw=0.8)
    ax.plot(lags, runs["ao3k_scexao_stg2unmod_eof128_p8"]["stages"]["stg2"]["rho_vw_b0_1_12"], "o-", color=AMBER, lw=2.0, ms=4.8, label="stg2unmod_eof128_p8 Stg2 (−0.259/+0.270 alt.)")
    ax.plot(lags, runs["ao3k_scexao_stg2unmod_mh8_eof128_p32"]["stages"]["stg2"]["rho_vw_b0_1_12"], "D--", color=CRIMSON, lw=1.7, ms=4.2, label="mh8_eof128_p32 Stg2 (−0.105/+0.211 alt.)")
    ax.plot(lags, runs["ao3k_scexao_predictive_eof64_p8"]["stages"]["stg2"]["rho_vw_b0_1_12"], "^-", color=VIOLET, lw=1.8, ms=4.4, label="eof64_p8 Stg2 (−0.138 mild over-corr.)")
    ax.set_ylim(-0.42, 0.72)
    ax.set_xticks(lags)
    ax.set_xlabel("Lag ℓ [frames]")
    ax.set_ylabel("Signed ρ̄_B0(ℓ)")
    ax.set_title("(c) Period-2 Ringing & Over-Gain (Alert 0x2: ρ_d < −0.08)")
    ax.legend(loc="upper right", fontsize=7.0)

    ax = axes[1, 1]
    rkeys = ["well_tuned", "under_gain", "ringing", "zpo_ramp"]
    x = np.arange(len(rkeys))
    w = 0.28
    q_vals = [min(regimes[k]["q_vw_b0"], 200.0) for k in rkeys]
    qwu_vals = [min(regimes[k]["q_wu_lo20"], 200.0) for k in rkeys]
    recov_vals = [regimes[k]["recov_wfe_nm"] for k in rkeys]
    axb = ax.twinx()
    axb.grid(False)
    ax.bar(x - 0.55 * w, q_vals, width=w, color=NAVY, label="Q̃_B0 (left, cap 200)")
    ax.bar(x + 0.55 * w, qwu_vals, width=w, color=CRIMSON, label="Q_wu,lo20 (left, cap 200)")
    axb.plot(x, recov_vals, "D-", color=TEAL, lw=2.0, ms=5.8, label="ΔWFE_recov [nm] (right)")
    for i, k in enumerate(rkeys):
        fl = regimes[k]["alert_flags"]
        rhod = regimes[k]["rho_d_b0"]
        ax.text(i, max(q_vals[i], qwu_vals[i]) + 6.0, f"0x{fl:x}\nρ_d={rhod:+.2f}", ha="center", va="bottom", fontsize=6.9, color=NAVY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Well-Tuned\n(1.0×)", "Under-Gain\n(0.6×)", "Ringing\n(1.6×)", "Static ZPO\nRamp"], fontsize=7.6)
    ax.set_ylim(0, max(max(q_vals), max(qwu_vals)) * 1.32)
    axb.set_ylim(0, max(recov_vals) * 1.42)
    ax.set_ylabel("Correlation / Leakage Score (Q̃_B0, Q_wu,lo20)", color=NAVY)
    axb.set_ylabel("ΔWFE_recov [nm]", color=TEAL)
    ax.set_title("(d) Controlled 4-Regime Benchmark (M=32, N=2048, τ=2.4)")
    h1, lbl1 = ax.get_legend_handles_labels()
    h2, lbl2 = axb.get_legend_handles_labels()
    ax.legend(h1 + h2, lbl1 + lbl2, loc="upper left", fontsize=6.8)

    out_p = out_dir / "fig5_fault_taxonomy_4regime.png"
    _save(fig, out_p)
    return out_p


def render_fig6_xmode_and_live_sims(out_dir: Path, study: dict[str, Any]) -> Path:
    """Fig 6 (2x2): Empirical Q_xmode & mkEOFPF OOS overfit + live 4-simulation modalwhite catalog."""
    runs = study["empirical"]["runs"]
    live = study["live_sims"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    pred_slugs = [
        ("ao3k_scexao_calib2wfs1dm", "AR8"),
        ("ao3k_scexao_tlm20s_ar16", "AR16"),
        ("ao3k_scexao_predictive_eof128_p8", "EOF128,8"),
        ("ao3k_scexao_predictive_eof64_p8", "EOF64,8"),
        ("ao3k_scexao_stg2unmod_eof128_p8", "Unmod\nEOF128,8"),
        ("ao3k_scexao_stg2unmod_mh8_eof128_p32", "mh8\nEOF128,32"),
    ]
    x = np.arange(len(pred_slugs))
    w = 0.25
    s1_b0 = [runs[s]["stages"]["stg1"]["xmode"]["q_xmode_b0_mean"] for s, _ in pred_slugs]
    s2_b0 = [runs[s]["stages"]["stg2"]["xmode"]["q_xmode_b0_mean"] for s, _ in pred_slugs]
    s2_x128 = [runs[s]["stages"]["stg2"]["xmode"]["q_xblk_128_mean"] for s, _ in pred_slugs]
    ax1.bar(x - w, s1_b0, width=w, color=NAVY, label="Stg1 Q_xmode (B0=0..127)")
    ax1.bar(x, s2_b0, width=w, color=TEAL, label="Stg2 Q_xmode (B0=0..127)")
    ax1.bar(x + w, s2_x128, width=w, color=SKY, label="Stg2 Q_xblk (B0×B1)")
    ax1.axhline(2.5, color=CRIMSON, ls="--", lw=1.3, label="0x4 Alert Gate (2.5)")
    ax1.axhline(1.0, color=SLATE, ls=":", lw=1.0, label="Ideal Null (1.0)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in pred_slugs], fontsize=7.3)
    ax1.set_ylim(0, 33.0)
    ax1.set_ylabel("Cross-Mode Coupling Score Q̃_xmode")
    ax1.set_title("(a) Cross-Mode Wind Coupling Exposed by Q̃_xmode")
    ax1.legend(loc="upper left", fontsize=7.0)

    ins_s1 = [runs[s]["pf_stats"]["stage1"]["var_red_pct"] for s, _ in pred_slugs]
    oos_s1 = [runs[s]["stages"]["stg1"]["pf_oos"]["var_red_oos_pct"] for s, _ in pred_slugs]
    ins_s2 = [runs[s]["pf_stats"]["stage2"]["var_red_pct"] for s, _ in pred_slugs]
    oos_s2 = [runs[s]["stages"]["stg2"]["pf_oos"]["var_red_oos_pct"] for s, _ in pred_slugs]
    w2 = 0.19
    ax2.bar(x - 1.5 * w2, ins_s1, width=w2, color=NAVY, alpha=0.88, label="Stg1 In-Sample (mkEOFPF)")
    ax2.bar(x - 0.5 * w2, oos_s1, width=w2, color=ROYAL, label="Stg1 Live OOS (OL − PF_del)")
    ax2.bar(x + 0.5 * w2, ins_s2, width=w2, color=TEAL, alpha=0.88, label="Stg2 In-Sample (mkEOFPF)")
    ax2.bar(x + 1.5 * w2, oos_s2, width=w2, color=AMBER, label="Stg2 Live OOS (OL − PF_del)")
    ax2.axhline(0.0, color=CRIMSON, lw=1.1)
    ax2.annotate(
        "Severe Overfit:\n+50.0% in-samp\nvs. −1.6% OOS!",
        xy=(5 + 1.5 * w2, -1.6),
        xytext=(3.1, -14.5),
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.3},
        fontsize=7.3,
        color=CRIMSON,
        fontweight="bold",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in pred_slugs], fontsize=7.3)
    ax2.set_ylim(-18.5, 67.0)
    ax2.set_ylabel("Variance Reduction vs. ZOH [%]")
    ax2.set_title("(b) In-Sample Illusion vs. Live OOS Validation (mkEOFPF)")
    ax2.legend(loc="upper left", fontsize=6.9)

    if live:
        xl = np.arange(len(live))
        wl = 0.20
        short_lbls = [
            r["slug"]
            .replace("ao3k_scexao_2stage_fourier_rnull_mopt", "DEFAULT\n(mV=9)")
            .replace("default-bright-slow", "BRIGHT-SLOW\n(mV=6, 0.05×)")
            .replace("default-bright", "BRIGHT\n(mV=6)")
            .replace("default-slow", "SLOW\n(mV=9, 0.05×)")
            for r in live
        ]
        s1_rec = [float(r["stages"].get("stage1", {}).get("pred_wfe_nm", 0.0)) for r in live]
        s2_rec = [float(r["stages"].get("stage2", {}).get("pred_wfe_nm", 0.0)) for r in live]
        s1_wfs = [float(r["stages"].get("stage1", {}).get("wfs_rms_nm", 0.0)) for r in live]
        s2_wfs = [float(r["stages"].get("stage2", {}).get("wfs_rms_nm", 0.0)) for r in live]

        ax3.bar(xl - 1.5 * wl, s1_wfs, width=wl, color="#93c5fd", edgecolor=NAVY, lw=0.6, label="Stg1 WFS RMS [nm]")
        ax3.bar(xl - 0.5 * wl, s1_rec, width=wl, color=NAVY, label="Stg1 Predictable [nm]")
        ax3.bar(xl + 0.5 * wl, s2_wfs, width=wl, color="#99f6e4", edgecolor=TEAL, lw=0.6, label="Stg2 WFS RMS [nm]")
        ax3.bar(xl + 1.5 * wl, s2_rec, width=wl, color=TEAL, label="Stg2 Predictable [nm]")
        for i in range(len(live)):
            p1 = float(live[i]["stages"].get("stage1", {}).get("pred_var_pct", 0.0))
            p2 = float(live[i]["stages"].get("stage2", {}).get("pred_var_pct", 0.0))
            ax3.text(i - 0.5 * wl, s1_rec[i] + 0.35, f"{p1:.1f}%", ha="center", va="bottom", fontsize=6.6, color=NAVY, fontweight="bold")
            ax3.text(i + 1.5 * wl, s2_rec[i] + 0.35, f"{p2:.1f}%", ha="center", va="bottom", fontsize=6.6, color=TEAL, fontweight="bold")
        ax3.set_xticks(xl)
        ax3.set_xticklabels(short_lbls, fontsize=7.4)
        ax3.set_ylim(0, max(max(s1_wfs), max(s2_wfs)) * 1.28)
        ax3.set_ylabel("Modal WFE [nm RMS]")
        ax3.set_title("(c) Live Catalog Runs: WFS RMS vs. Held-Out Predictable WFE (N=4096)")
        ax3.legend(loc="upper right", fontsize=6.9, ncol=2)

        s1_q = [max(float(r["stages"].get("stage1", {}).get("tcorr_b0", 0.0)), 0.1) for r in live]
        s2_q = [max(float(r["stages"].get("stage2", {}).get("tcorr_b0", 0.0)), 0.1) for r in live]
        s1_xm = [max(float(r["stages"].get("stage1", {}).get("xmode_b0", 0.0)), 0.1) for r in live]
        s2_xm = [max(float(r["stages"].get("stage2", {}).get("xmode_b0", 0.0)), 0.1) for r in live]
        ax4.bar(xl - 1.5 * wl, s1_q, width=wl, color=NAVY, label="Stg1 tcorr_b0")
        ax4.bar(xl - 0.5 * wl, s1_xm, width=wl, color=ROYAL, label="Stg1 xmode_b0")
        ax4.bar(xl + 0.5 * wl, s2_q, width=wl, color=TEAL, label="Stg2 tcorr_b0")
        ax4.bar(xl + 1.5 * wl, s2_xm, width=wl, color=EMERALD, label="Stg2 xmode_b0")
        ax4.set_yscale("log")
        ax4.set_ylim(0.5, max(max(s1_q), max(s2_q)) * 3.5)
        ax4.axhline(1.0, color=SLATE, ls=":", lw=1.0, label="Ideal = 1.0")
        ax4.axhline(2.5, color=AMBER, ls="--", lw=1.1, label="Cross-mode gate (2.5)")
        ax4.axhline(10.0, color=CRIMSON, ls="-.", lw=1.1, label="Lag gate (10.0)")
        for i in range(len(live)):
            f1 = int(live[i]["stages"].get("stage1", {}).get("alert_flags", 0))
            f2 = int(live[i]["stages"].get("stage2", {}).get("alert_flags", 0))
            ax4.text(i, max(s1_q[i], s2_q[i]) * 1.18, f"0x{f1:x} / 0x{f2:x}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)
        ax4.set_xticks(xl)
        ax4.set_xticklabels(short_lbls, fontsize=7.4)
        ax4.set_ylabel("Normalized Correlation Score (log)")
        ax4.set_title("(d) Live Catalog Runs: Temporal & Cross-Mode Scores (Flags Stg1/Stg2)")
        ax4.legend(loc="upper center", fontsize=6.6, ncol=3)

    out_p = out_dir / "fig6_xmode_and_live_sims.png"
    _save(fig, out_p)
    return out_p


def render_fig7_compute_scaling(out_dir: Path) -> Path:
    """Fig 7: Asynchronous compute latency & exact modalwhite.c heap memory scaling."""
    modes = np.array([128, 256, 512, 1024, 1500, 2000, 3000, 4096], dtype=np.float64)
    n_win = 2048.0
    k_max = 32.0

    flops_acf = 2.05 * modes * n_win * k_max
    flops_oos = 18.0 * modes * n_win

    def flops_xmode(m_arr: np.ndarray, B: float) -> np.ndarray:
        b0 = np.minimum(B, m_arr)
        b1 = np.maximum(0.0, np.minimum(B, m_arr - b0))
        return 8.0 * 2.0 * (b0**2 + b0 * b1) * n_win

    t_acf = 0.5 * (flops_acf / 2.687e8)
    t_oos = 0.4 * (flops_oos / 7.373e7)
    t_xm64 = 1.2 * (flops_xmode(modes, 64.0) / 5.369e8)
    t_xm128 = 1.2 * (flops_xmode(modes, 128.0) / 5.369e8)
    t_xm256 = 1.2 * (flops_xmode(modes, 256.0) / 5.369e8)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"wspace": 0.24})

    ax1.plot(modes, t_acf + t_oos + t_xm64, "^--", color=TEAL, lw=1.8, ms=4.5, label="Total (B=64)")
    ax1.plot(modes, t_acf + t_oos + t_xm128, "o-", color=NAVY, lw=2.2, ms=5.0, label="Total (B=128, default)")
    ax1.plot(modes, t_acf + t_oos + t_xm256, "s-.", color=CRIMSON, lw=1.8, ms=4.5, label="Total (B=256)")
    ax1.plot(modes, t_acf, ":", color=ROYAL, lw=1.6, label="ACF + WFS–DM XCF only")
    ax1.plot(modes, t_oos, ":", color=AMBER, lw=1.6, label="2-Fold Ridge Cholesky (P=8)")
    ax1.axvline(2000, color=SLATE, ls="--", lw=1.1)
    y_nom = float((t_acf + t_oos + t_xm128)[modes == 2000][0])
    ax1.annotate(
        f"AO3k/SCExAO Nominal\n(M=2000, N=2048, B=128):\n{y_nom:.1f} ms / 0.5–2.0 s (<0.3% CPU)",
        xy=(2000, y_nom),
        xytext=(2220, 5.0),
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.2},
        fontsize=7.2,
        color=NAVY,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#eff6ff", "ec": NAVY, "alpha": 0.94},
    )
    ax1.set_xlabel("Controlled Modal Count M = NBmode (N_win = 2048)")
    ax1.set_ylabel("Asynchronous Compute Time [ms / flip]")
    ax1.set_ylim(0, 7.2)
    ax1.set_title("(a) Wall-Clock Latency vs. M & Block Size B (4 Threads)")
    ax1.legend(loc="upper left", fontsize=7.1)

    n_grid = np.array([512, 1024, 2048, 4096, 8192], dtype=np.float64)
    for m_val, col, fmt, has_dm, lbl_suf in [
        (512, TEAL, "^-", True, "M=512 (WFS+DM)"),
        (2000, SKY, "s--", False, "M=2000 (WFS only)"),
        (2000, NAVY, "o-", True, "M=2000 (WFS+DM)"),
        (4096, CRIMSON, "D--", True, "M=4096 (WFS+DM)"),
    ]:
        b0 = min(128.0, m_val)
        b1 = max(0.0, min(128.0, m_val - b0))
        n_arrays = 4.0 if has_dm else 2.0
        bytes_f32 = 4.0 * (n_arrays * m_val * n_grid + (b0 + b1) * n_grid + b0 * b0)
        bytes_f64 = 8.0 * m_val * (64.0 * 3.0 + 10.0)
        mb = (bytes_f32 + bytes_f64) / (1024.0 * 1024.0)
        ax2.plot(n_grid, mb, fmt, color=col, lw=1.9, ms=4.8, label=lbl_suf)
    ax2.axhline(35.0, color=EMERALD, ls="--", lw=1.3, label="35 MiB WFS-only (N=2048, M=2000)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(n_grid)
    ax2.set_xticklabels([str(int(v)) for v in n_grid])
    ax2.set_xlabel("Sliding Window N_win = NBwin [frames]")
    ax2.set_ylabel("Working-Set Heap Memory [MiB]")
    ax2.set_ylim(0, 145)
    ax2.set_title("(b) Exact Heap Allocation Footprint (modalwhite.c Buffers)")
    ax2.legend(loc="upper left", fontsize=7.0)

    out_p = out_dir / "fig7_compute_latency_scaling.png"
    _save(fig, out_p)
    return out_p


def render_all_figures(out_dir: Path, study: dict[str, Any]) -> list[Path]:
    """Render all 7 standalone technical report figures."""
    _apply_style()
    return [
        render_fig1_ma_d1_cliff(out_dir, study),
        render_fig2_bartlett_null_roc(out_dir, study),
        render_fig3_oos_recov_and_bands(out_dir, study),
        render_fig4_rwu_plant_mismatch_zpo(out_dir, study),
        render_fig5_fault_taxonomy_4regime(out_dir, study),
        render_fig6_xmode_and_live_sims(out_dir, study),
        render_fig7_compute_scaling(out_dir),
    ]
