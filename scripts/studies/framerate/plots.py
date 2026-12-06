# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Publication-quality 2x2 and 2x4 diagnostic figures for the Framerate Technical Report."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from .sim import load_snapshots_binary, load_trace_binary
from .theory import (
    C_TAU0_EXACT,
    kolmogorov_constant_dm_opt,
    kolmogorov_constant_wfs_lin,
    kolmogorov_intraframe_profile,
    transfer_boxcar_mid,
    transfer_dm_lag_n,
    transfer_dm_opt,
    transfer_dm_zoh0,
    transfer_inst_lin,
    transfer_wfs_cubic_catmull,
    transfer_wfs_histospline,
    transfer_wfs_lin,
)

# Colorblind-safe scientific palette matching cacao-work report_site aesthetics
C_DM = "#dc2626"       # Vivid red: Effect 2 (Optimal Step DM)
C_WFS = "#2563eb"      # Royal blue: Effect 1 (Boxcar WFS + Linear Interp)
C_LAG1 = "#7c3aed"     # Violet: 1-Frame-Lag Causal DM
C_LAG2 = "#a855f7"     # Light purple: 2-Frame-Lag
C_INST = "#059669"     # Emerald: Instantaneous-Sample Linear Interp
C_HISTO = "#0891b2"    # Cyan: Area-Preserving Histospline
C_CUBIC = "#0284c7"    # Sky blue: Catmull-Rom Cubic
C_BOXMID = "#64748b"   # Slate: Boxcar Midpoint Bias
C_ZOH0 = "#ea580c"     # Orange: Causal Start-of-Frame Hold
C_DARK = "#0f172a"     # Ink dark
C_GRAY = "#475569"     # Secondary slate


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.8,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.9,
            "grid.color": "#cbd5e1",
            "grid.alpha": 0.55,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
        }
    )


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Time-Domain Mechanisms, Intra-Frame Profiles & Transfer Functions
# ---------------------------------------------------------------------------


def render_fig1_mechanisms(out_dir: Path, manifest: dict[str, Any]) -> Path:
    """Render fig1_time_domain_mechanisms_2x2.png."""
    _set_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.4))
    fig.subplots_adjust(hspace=0.34, wspace=0.29)

    # Panel (a) & (b): Real 20 kHz milkatmturb pupil-point trace at f = 200 Hz (T = 5.0 ms)
    tr_path = out_dir / manifest["artifacts"]["trace_bin"]
    trace = load_trace_binary(tr_path)
    f_truth = 20000.0
    m_sub = 100  # 200 Hz (T = 5.0 ms)
    # Pick a lively 35 ms (7 frames = 700 samples) window starting at frame 3
    k0 = 3
    n_fr = 7
    i0 = k0 * m_sub
    i1 = (k0 + n_fr) * m_sub
    t_ms = (np.arange(i0, i1) - i0 + 0.5) * (1000.0 / f_truth)
    y_true = trace[i0:i1] - float(np.mean(trace[i0:i1]))

    # Compute boxcar averages for frames k0-1 .. k0+n_fr
    bars = {}
    for k in range(k0 - 1, k0 + n_fr + 1):
        bars[k] = float(np.mean(trace[k * m_sub : (k + 1) * m_sub])) - float(np.mean(trace[i0:i1]))

    y_dm = np.zeros_like(y_true)
    y_lag1 = np.zeros_like(y_true)
    y_wfs = np.zeros_like(y_true)
    half = m_sub // 2
    for idx in range(len(y_true)):
        g_i = i0 + idx
        k_dm = g_i // m_sub
        y_dm[idx] = bars[k_dm]
        y_lag1[idx] = bars[k_dm - 1]
        sh = g_i - half
        k_w = sh // m_sub
        m_w = sh - k_w * m_sub
        u_w = (m_w + 0.5) / m_sub
        y_wfs[idx] = (1.0 - u_w) * bars[k_w] + u_w * bars[k_w + 1]

    ax = axes[0, 0]
    ax.plot(t_ms, y_true, color=C_DARK, lw=1.6, label="True WF φ(t) [20 kHz milkatmturb]", zorder=4)
    ax.step(
        t_ms,
        y_dm,
        where="mid",
        color=C_DM,
        lw=1.35,
        label="Effect 2: Optimal Step DM (d_k = φ̄_k, 200 Hz)",
        zorder=3,
    )
    ax.plot(
        t_ms,
        y_wfs,
        color=C_WFS,
        lw=1.45,
        ls="-",
        label="Effect 1: Boxcar WFS + Linear Interp (200 Hz)",
        zorder=5,
    )
    ax.step(
        t_ms,
        y_lag1,
        where="mid",
        color=C_LAG1,
        lw=1.0,
        ls="--",
        alpha=0.75,
        label="Ref: 1-Frame-Lag Causal DM (d_k = φ̄_{k-1})",
        zorder=2,
    )
    # Mark exposure midpoints
    t_mids = [(j + 0.5) * 5.0 for j in range(n_fr)]
    y_mids = [bars[k0 + j] for j in range(n_fr)]
    ax.scatter(t_mids, y_mids, s=26, color=C_WFS, edgecolor="#ffffff", lw=0.6, zorder=6)
    for j in range(n_fr + 1):
        ax.axvline(j * 5.0, color="#cbd5e1", lw=0.7, ls=":")
    ax.set_title("(a) 20 kHz Atmospheric Trace vs. 200 Hz Sampling (T = 5 ms)")
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Pupil-Point OPD [nm]")
    ax.set_xlim(0.0, n_fr * 5.0)
    ax.grid(True, alpha=0.45)
    ax.legend(loc="best", frameon=True, framealpha=0.92)

    # Panel (b): Residual error waveforms
    ax = axes[0, 1]
    e_dm = y_true - y_dm
    e_wfs = y_true - y_wfs
    e_lag1 = y_true - y_lag1
    rms_dm = float(np.sqrt(np.mean(e_dm**2)))
    rms_wfs = float(np.sqrt(np.mean(e_wfs**2)))
    rms_lag = float(np.sqrt(np.mean(e_lag1**2)))
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.plot(
        t_ms,
        e_lag1,
        color=C_LAG1,
        lw=0.9,
        alpha=0.45,
        label=f"1-Frame-Lag Causal DM (window RMS = {rms_lag:.1f} nm)",
    )
    ax.plot(
        t_ms,
        e_dm,
        color=C_DM,
        lw=1.25,
        label=f"Effect 2: Optimal Step DM (window RMS = {rms_dm:.1f} nm)",
    )
    ax.plot(
        t_ms,
        e_wfs,
        color=C_WFS,
        lw=1.4,
        label=f"Effect 1: Boxcar WFS + Linear (window RMS = {rms_wfs:.1f} nm)",
    )
    for j in range(n_fr + 1):
        ax.axvline(j * 5.0, color="#cbd5e1", lw=0.7, ls=":")
    ax.set_title("(b) Residual Error Waveforms (Linear Ramp Cancelled by WFS)")
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Residual OPD Error φ(t) − φ̂(t) [nm]")
    ax.set_xlim(0.0, n_fr * 5.0)
    ax.grid(True, alpha=0.45)
    ax.legend(loc="best", frameon=True, framealpha=0.92)

    # Panel (c): Intra-frame normalized RMS profile sigma(u) / sigma_rms
    ax = axes[1, 0]
    u_th = np.linspace(0.0, 1.0, 201)
    c_dm_u, c_wfs_u = kolmogorov_intraframe_profile(u_th)
    norm_dm = math.sqrt(kolmogorov_constant_dm_opt())
    norm_wfs = math.sqrt(kolmogorov_constant_wfs_lin())
    dm_prof_th = np.sqrt(c_dm_u) / norm_dm
    wfs_prof_th = np.sqrt(c_wfs_u) / norm_wfs
    ax.plot(
        u_th,
        dm_prof_th,
        color=C_DM,
        lw=2.0,
        label=(
            f"Effect 2 Theory (Step DM: min {dm_prof_th.min():.2f}× center, "
            f"max {dm_prof_th.max():.2f}× edge)"
        ),
    )
    ax.plot(
        u_th,
        wfs_prof_th,
        color=C_WFS,
        lw=2.0,
        label=(
            f"Effect 1 Theory (WFS Linear: min {wfs_prof_th.min():.2f}× boxcar, "
            f"max {wfs_prof_th.max():.2f}× mid)"
        ),
    )

    rows_a = {
        int(round(r["freq_hz"])): r for r in manifest["suite_a_baseline_512"]["stitched_rows"]
    }
    u_bins = (np.arange(32) + 0.5) / 32.0
    for f_sel, mk, alp in ((100, "o", 0.90), (500, "s", 0.65)):
        r = rows_a[f_sel]
        dm_p = np.array(r["dm_prof_nm"], dtype=np.float64) / float(r["dm_opt_nm"])
        wfs_p = np.array(r["wfs_prof_nm"], dtype=np.float64) / float(r["wfs_lin_nm"])
        ax.scatter(
            u_bins,
            dm_p,
            s=18,
            marker=mk,
            color=C_DM,
            alpha=alp,
            label=f"milkatmturb 512² Step DM ({f_sel} Hz)",
        )
        ax.scatter(
            u_bins,
            wfs_p,
            s=18,
            marker=mk,
            color=C_WFS,
            alpha=alp,
            label=f"milkatmturb 512² WFS Lin ({f_sel} Hz)",
        )

    ax.axhline(1.0, color="#64748b", lw=0.9, ls="--")
    ax.set_title("(c) Intra-Frame Profile σ(u) / σ_RMS vs. Normalized Phase u")
    ax.set_xlabel("Normalized Intra-Frame Phase u (DM: [kT,(k+1)T] | WFS: [t_k, t_{k+1}])")
    ax.set_ylabel("Normalized RMS Error σ(u) / σ_RMS")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.32, 2.02)
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper center", ncol=1, fontsize=7.2, frameon=True, framealpha=0.93)

    # Panel (d): Exact spectral error transfer functions |E(nu / f)|^2
    ax = axes[1, 1]
    x = np.geomspace(0.02, 4.0, 1200)
    ax.loglog(x, transfer_dm_lag_n(x, 1), color=C_LAG1, lw=1.5, ls="--", label="1-Frame-Lag Causal DM (~4π²(ν/f)²)")
    ax.loglog(x, transfer_dm_zoh0(x), color=C_ZOH0, lw=1.35, ls="-.", label="Causal Start-of-Frame Hold (ZOH0)")
    ax.loglog(x, transfer_dm_opt(x), color=C_DM, lw=2.2, label="Effect 2: Optimal Step DM (1 − sinc² ∝ (ν/f)²)")
    ax.loglog(x, transfer_inst_lin(x), color=C_INST, lw=1.5, ls="--", label="Inst-Sample Linear Interp (aliases to 2.0×!)")
    ax.loglog(x, transfer_wfs_lin(x), color=C_WFS, lw=2.2, label="Effect 1: Boxcar WFS + Linear (∝ (ν/f)⁴, anti-aliased)")
    ax.loglog(x, transfer_boxcar_mid(x), color=C_BOXMID, lw=1.25, ls=":", label="Boxcar Midpoint Bias Only |1 − sinc|²")
    ax.loglog(x, transfer_wfs_cubic_catmull(x), color=C_CUBIC, lw=1.25, ls="-.", label="Boxcar + Catmull-Rom Cubic")
    ax.loglog(x, transfer_wfs_histospline(x), color=C_HISTO, lw=1.6, label="Area-Preserving Histospline (deconvolved)")

    ax.axvline(0.5, color="#94a3b8", lw=0.9, ls="--")
    ax.text(0.52, 1.5e-5, "Nyquist\nν = f / 2", fontsize=7.8, color=C_GRAY)
    ax.axhline(1.0, color="#cbd5e1", lw=0.8)
    ax.set_title("(d) Exact Temporal Error Transfer Functions |E(ν / f)|²")
    ax.set_xlabel("Normalized Temporal Frequency ν / f")
    ax.set_ylabel("Error Variance Transfer |E(ν / f)|²")
    ax.set_xlim(0.02, 4.0)
    ax.set_ylim(1e-5, 6.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Temporal Discretization Physics: Boxcar WFS Linear Interpolation (Effect 1) "
        "vs. Optimal Step-Response DM (Effect 2)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    out_path = out_dir / "fig1_time_domain_mechanisms_2x2.png"
    _save_fig(fig, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: Master WFE vs Framerate & Deep-Dive Comparisons
# ---------------------------------------------------------------------------


def render_fig2_master(out_dir: Path, manifest: dict[str, Any]) -> Path:
    """Render fig2_master_wfe_vs_framerate_2x2.png."""
    _set_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.5))
    fig.subplots_adjust(hspace=0.34, wspace=0.30)

    rows_a = manifest["suite_a_baseline_512"]["stitched_rows"]
    f_sim = np.array([r["freq_hz"] for r in rows_a], dtype=np.float64)
    th0 = manifest["theory"]["cont_l0_0"]
    th5 = manifest["theory"]["cont_l0_5mm"]
    f_th = np.array(th0["freqs_hz"], dtype=np.float64)

    # 1024x1024 stitched high-res sim points
    b1024_lo = {int(round(r["freq_hz"])): r for r in manifest["suite_b_convergence"]["subaru_1024"]["rows"]}
    b1024_hi = {int(round(r["freq_hz"])): r for r in manifest["suite_b_convergence"]["subaru_1024_hi"]["rows"]}
    b1024_all = {**b1024_lo, **{k: v for k, v in b1024_hi.items() if k >= 2000}}
    f_1024 = np.array(sorted(b1024_all.keys()), dtype=np.float64)
    dm_1024 = np.array([b1024_all[int(f)]["dm_opt_nm"] for f in f_1024])
    wfs_1024 = np.array([b1024_all[int(f)]["wfs_lin_nm"] for f in f_1024])

    # Panel (a): Master WFE vs Framerate
    ax = axes[0, 0]
    ax.loglog(f_th, th0["wfe_nm"]["dm_lag1"], color=C_LAG1, lw=1.4, ls=":", label="Ref: 1-Frame-Lag Causal DM (Theory l₀=0)")
    ax.loglog(f_th, th0["wfe_nm"]["dm_opt"], color=C_DM, lw=1.6, ls="--", label="Effect 2 Theory: Optimal Step DM (l₀ = 0)")
    ax.loglog(f_th, th5["wfe_nm"]["dm_opt"], color=C_DM, lw=2.1, label="Effect 2 Theory: Optimal Step DM (l₀ = 5 mm)")
    ax.loglog(f_th, th0["wfe_nm"]["wfs_lin"], color=C_WFS, lw=1.6, ls="--", label="Effect 1 Theory: Boxcar WFS + Linear (l₀ = 0)")
    ax.loglog(f_th, th5["wfe_nm"]["wfs_lin"], color=C_WFS, lw=2.1, label="Effect 1 Theory: Boxcar WFS + Linear (l₀ = 5 mm)")

    dm_512 = np.array([r["dm_opt_nm"] for r in rows_a])
    wfs_512 = np.array([r["wfs_lin_nm"] for r in rows_a])
    lag1_512 = np.array([r["dm_lag1_nm"] for r in rows_a])
    ax.scatter(f_sim, lag1_512, s=22, marker="^", color=C_LAG1, alpha=0.8, zorder=4)
    ax.scatter(f_sim, dm_512, s=26, marker="o", color=C_DM, edgecolor="#ffffff", lw=0.5, zorder=5, label="milkatmturb 512² (dx_m = 8.3 mm, 3-seed)")
    ax.scatter(f_sim, wfs_512, s=26, marker="o", color=C_WFS, edgecolor="#ffffff", lw=0.5, zorder=5)
    ax.scatter(f_1024, dm_1024, s=36, marker="D", facecolor="none", edgecolor=C_DM, lw=1.3, zorder=6, label="milkatmturb 1024² (dx_m = 4.1 mm)")
    ax.scatter(f_1024, wfs_1024, s=36, marker="D", facecolor="none", edgecolor=C_WFS, lw=1.3, zorder=6)

    # AO3k & SCExAO callouts
    ax.axvline(1000.0, color="#64748b", lw=0.9, ls="--", alpha=0.7)
    ax.axvline(2000.0, color="#64748b", lw=0.9, ls=":", alpha=0.7)
    ax.text(1040.0, 260.0, "AO3k\n1 kHz", fontsize=7.6, color=C_GRAY)
    ax.text(2080.0, 140.0, "SCExAO\n2 kHz", fontsize=7.6, color=C_GRAY)
    # f^-5/6 slope guide
    f_g = np.array([40.0, 350.0])
    ax.loglog(f_g, 2.2e3 * (f_g ** (-5.0 / 6.0)), color="#94a3b8", lw=1.0, ls="-")
    ax.text(65.0, 82.0, "slope f⁻⁵/⁶", fontsize=8.0, color=C_GRAY, rotation=-24)

    ax.set_title("(a) Master WFE vs. Framerate (Maunakea 0.80\", τ₀ = 3.46 ms)")
    ax.set_xlabel("Framerate f [Hz]")
    ax.set_ylabel("Residual Pupil-Piston-Removed WFE [nm RMS]")
    ax.set_xlim(22.0, 4600.0)
    ax.set_ylim(0.45, 700.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.93)

    # Panel (b): Ratio sigma_WFS_lin / sigma_DM_opt across spatial regimes
    ax = axes[0, 1]
    ax.semilogx(
        f_th,
        np.array(th0["wfe_nm"]["wfs_lin"]) / np.array(th0["wfe_nm"]["dm_opt"]),
        color=C_DARK,
        lw=2.0,
        ls="--",
        label="Full Atmosphere (l₀ = 0) → 0.585 Kolmogorov limit",
    )
    ax.semilogx(
        f_th,
        np.array(th5["wfe_nm"]["wfs_lin"]) / np.array(th5["wfe_nm"]["dm_opt"]),
        color=C_DARK,
        lw=1.7,
        label="Full Atmosphere (l₀ = 5 mm inner scale)",
    )
    ax.scatter(
        f_1024,
        wfs_1024 / dm_1024,
        s=30,
        marker="D",
        facecolor="none",
        edgecolor=C_DARK,
        lw=1.2,
        label="milkatmturb 1024² (dx_m = 4.1 mm)",
    )
    dm_cuts = manifest["suite_c_modal_dm_cutoff"]["dm_cutoffs"]
    for tag, col, ls_v in [
        ("dm64", C_WFS, "-"),
        ("dm50", C_HISTO, "-"),
        ("dm32", C_INST, "-."),
        ("dm16", C_ZOH0, ":"),
    ]:
        info = dm_cuts[tag]
        th_d = info["theory"]["wfe_nm"]
        f_d = np.array(info["theory"]["freqs_hz"])
        ax.semilogx(
            f_d,
            np.array(th_d["wfs_lin"]) / np.array(th_d["dm_opt"]),
            color=col,
            lw=1.7,
            ls=ls_v,
            label=f"{info['label']} (Theory)",
        )
        sr = info["sim_rows"]
        ax.scatter(
            [r["freq_hz"] for r in sr],
            [r["wfs_lin_nm"] / r["dm_opt_nm"] for r in sr],
            s=22,
            color=col,
            alpha=0.85,
        )

    ax.axhline(0.5853, color="#94a3b8", lw=0.9, ls=":")
    ax.text(
        0.97,
        0.95,
        "Pure Kolmogorov limit: σ_WFS / σ_DM = 0.585 (2.92× var)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.22", "fc": "#ffffff", "ec": "#cbd5e1", "alpha": 0.92},
    )
    ax.set_title("(b) Ratio σ_WFS,lin / σ_DM,step: Full WF vs. DM-Limited")
    ax.set_xlabel("Framerate f [Hz]")
    ax.set_ylabel("RMS Ratio σ_WFS,lin / σ_DM,opt")
    ax.set_xlim(22.0, 4600.0)
    ax.set_ylim(0.0, 0.75)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.1, frameon=True, framealpha=0.93)

    # Panel (c): Effect 1 Deep Dive (WFS post-processing interpolation variants)
    ax = axes[1, 0]
    th512 = manifest["theory"]["grid_512"]
    for key, lbl, col, ls_v, mk in [
        ("wfs_inst_lin", "Inst-Sample Linear Interp (no boxcar: aliases!)", C_INST, "--", "^"),
        ("wfs_lin", "Boxcar WFS + Linear Interp (Primary Effect 1)", C_WFS, "-", "o"),
        ("wfs_cubic", "Boxcar WFS + Catmull-Rom Cubic", C_CUBIC, "-.", "s"),
        ("wfs_boxmid", "Boxcar Midpoint Bias Only (φ(t_k) − φ̄_k)", C_BOXMID, ":", "v"),
        ("wfs_histospline", "Boxcar + Area-Preserving Histospline", C_HISTO, "-", "D"),
    ]:
        ax.loglog(f_th, th0["wfe_nm"][key], color=col, lw=1.1, ls=":", alpha=0.55)
        ax.loglog(f_th, th512["wfe_nm"][key], color=col, lw=1.7, ls=ls_v, label=lbl)
        vals = np.array([r[key + "_nm"] for r in rows_a])
        ax.scatter(f_sim, vals, s=22, marker=mk, color=col, edgecolor="#ffffff", lw=0.4, zorder=5)

    ax.text(
        26.0,
        0.55,
        "Solid/dashed: 2D theory matched to 512²\nMarkers: milkatmturb 512² (3-seed)\nDotted: continuous l₀ = 0 limit",
        fontsize=7.3,
        color=C_GRAY,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f8fafc", "ec": "#cbd5e1"},
    )
    ax.set_title("(c) Effect 1: WFS Boxcar Sampling & Interpolation Schemes")
    ax.set_xlabel("WFS Framerate f_WFS [Hz]")
    ax.set_ylabel("Reconstruction WFE [nm RMS]")
    ax.set_xlim(22.0, 4600.0)
    ax.set_ylim(0.30, 150.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.93)

    # Panel (d): Effect 2 Deep Dive (DM discretization & actuator lag hierarchy)
    ax = axes[1, 1]
    for key, lbl, col, ls_v, mk in [
        ("dm_lag2", "2-Frame-Lag Causal DM (typical unpredicted AO)", C_LAG2, ":", "v"),
        ("dm_lag1", "1-Frame-Lag Causal DM (d_k = φ̄_{k-1})", C_LAG1, "--", "^"),
        ("dm_zoh0", "Causal Start-of-Frame Hold (0-frame lag ZOH0)", C_ZOH0, "-.", "s"),
        ("dm_mid", "Midpoint-Sampled Step DM (d_k = φ(t_k))", "#f97316", ":", "P"),
        ("dm_opt", "Optimal Zero-Lag Step DM (Primary Effect 2)", C_DM, "-", "o"),
        ("wfs_lin", "Linear-Ramp FOH DM (= Effect 1 WFS Interp)", C_WFS, "--", "D"),
    ]:
        ax.loglog(f_th, th512["wfe_nm"][key], color=col, lw=1.65, ls=ls_v, label=lbl)
        vals = np.array([r[key + "_nm"] for r in rows_a])
        ax.scatter(f_sim, vals, s=20, marker=mk, color=col, edgecolor="#ffffff", lw=0.4, zorder=5)

    # Overlay finite RC 250 us (uncompensated & lead-compensated)
    rc250 = np.array([r["dm_rc250_nm"] for r in rows_a])
    rc250_l = np.array([r["dm_rc250_lead_nm"] for r in rows_a])
    ax.loglog(f_sim, rc250, color="#991b1b", lw=1.3, ls="-.", marker="x", ms=4.5, label="Step DM + 250 μs RC (uncompensated)")
    ax.loglog(f_sim, rc250_l, color="#15803d", lw=1.3, ls=":", marker="+", ms=5.0, label="Step DM + 250 μs RC (lead-compensated)")

    ax.set_title("(d) Effect 2: DM Discretization vs. Lag, Ramp & RC Dynamics")
    ax.set_xlabel("DM Update Framerate f_DM [Hz]")
    ax.set_ylabel("Residual WFE [nm RMS]")
    ax.set_xlim(22.0, 4600.0)
    ax.set_ylim(0.50, 1200.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Quantitative WFE Scaling vs. Framerate: Master Results, Interpolation & DM Actuation",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    out_path = out_dir / "fig2_master_wfe_vs_framerate_2x2.png"
    _save_fig(fig, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: Spatial Resolution Convergence, DM Cutoffs & Modal Breakdown
# ---------------------------------------------------------------------------


def render_fig3_spatial_and_modal(out_dir: Path, manifest: dict[str, Any]) -> Path:
    """Render fig3_spatial_resolution_and_dm_cutoff_2x2.png."""
    _set_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.5))
    fig.subplots_adjust(hspace=0.34, wspace=0.30)

    f_th = np.array(manifest["theory"]["cont_l0_0"]["freqs_hz"])
    conv = manifest["suite_b_convergence"]

    # Panel (a): Spatial grid convergence & physical inner scale
    ax = axes[0, 0]
    th_curves = [
        ("cont_l0_0", "Exact 2D Theory: l₀ = 0 (infinite res)", C_DARK, "--"),
        ("cont_l0_5mm", "Exact 2D Theory: l₀ = 5 mm (physical)", "#16a34a", "-"),
        ("grid_1024", "2D Theory 1024² (dx_m = 4.1 mm)", C_WFS, "-."),
        ("grid_512", "2D Theory 512² (dx_m = 8.3 mm)", C_ZOH0, "-."),
        ("grid_256", "2D Theory 256² (dx_m = 16.6 mm)", C_DM, ":"),
    ]
    for k_th, lbl, col, ls_v in th_curves:
        d_th = manifest["theory"][k_th]["wfe_nm"]
        ax.loglog(f_th, d_th["wfs_lin"], color=col, lw=1.6, ls=ls_v, label=lbl)
        ax.loglog(f_th, d_th["dm_opt"], color=col, lw=1.0, ls=ls_v, alpha=0.55)

    for key, col, mk, lbl in [
        ("subaru_1024", C_WFS, "D", "sim 1024² (dx_m=4.1 mm)"),
        ("subaru_1024_l0_5mm", "#16a34a", "*", "sim 1024² + l₀=5 mm"),
        ("subaru_512", C_ZOH0, "o", "sim 512² (dx_m=8.3 mm)"),
        ("subaru_256", C_DM, "s", "sim 256² (dx_m=16.6 mm)"),
    ]:
        rs = conv[key]["rows"]
        ff = [r["freq_hz"] for r in rs]
        ax.scatter(ff, [r["wfs_lin_nm"] for r in rs], s=26, color=col, marker=mk, zorder=5, label=lbl)
        ax.scatter(ff, [r["dm_opt_nm"] for r in rs], s=18, color=col, marker=mk, alpha=0.65, zorder=4)

    ax.text(
        0.97,
        0.95,
        "Upper family: Effect 2 (Step DM)\nLower family: Effect 1 (WFS Linear)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        color=C_GRAY,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f8fafc", "ec": "#cbd5e1"},
    )
    ax.set_title("(a) Spatial Grid & Inner-Scale Convergence (Theory vs. Sim)")
    ax.set_xlabel("Framerate f [Hz]")
    ax.set_ylabel("Residual WFE [nm RMS]")
    ax.set_xlim(40.0, 4600.0)
    ax.set_ylim(0.25, 250.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower left", ncol=2, fontsize=6.6, frameon=True, framealpha=0.93)

    # Panel (b): DM spatial cutoff regimes (f^-5/6 -> f^-1 / f^-2)
    ax = axes[0, 1]
    dm_cuts = manifest["suite_c_modal_dm_cutoff"]["dm_cutoffs"]
    # Full continuous l0=0 reference
    ax.loglog(f_th, manifest["theory"]["cont_l0_0"]["wfe_nm"]["dm_opt"], color=C_DARK, lw=1.6, ls="-", label="Full Atmos (l₀=0) Step DM [f⁻⁵/⁶]")
    ax.loglog(f_th, manifest["theory"]["cont_l0_0"]["wfe_nm"]["wfs_lin"], color=C_DARK, lw=1.4, ls="--", label="Full Atmos (l₀=0) WFS Lin [f⁻⁵/⁶]")
    for tag, col, mk in [
        ("dm64", C_WFS, "o"),
        ("dm50", C_HISTO, "s"),
        ("dm32", C_INST, "^"),
        ("dm16", C_ZOH0, "D"),
    ]:
        info = dm_cuts[tag]
        fd = np.array(info["theory"]["freqs_hz"])
        ax.loglog(fd, info["theory"]["wfe_nm"]["dm_opt"], color=col, lw=1.6, ls="-", label=f"{info['label']}: Step DM [→f⁻¹]")
        ax.loglog(fd, info["theory"]["wfe_nm"]["wfs_lin"], color=col, lw=1.4, ls="--")
        sr = info["sim_rows"]
        ff = [r["freq_hz"] for r in sr]
        ax.scatter(ff, [r["dm_opt_nm"] for r in sr], s=22, color=col, marker=mk, zorder=5)
        ax.scatter(ff, [r["wfs_lin_nm"] for r in sr], s=22, facecolor="none", edgecolor=col, lw=1.2, marker=mk, zorder=5)

    ax.text(
        0.97,
        0.95,
        "Solid + filled: Effect 2 Step DM (→ f⁻¹)\nDashed + open: Effect 1 WFS Lin (→ f⁻²)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.4,
        color=C_GRAY,
        bbox={"boxstyle": "round,pad=0.26", "fc": "#f8fafc", "ec": "#cbd5e1"},
    )
    ax.set_title("(b) DM Spatial Cutoffs: f⁻⁵/⁶ → f⁻¹ (DM) & f⁻² (WFS)")
    ax.set_xlabel("Framerate f [Hz]")
    ax.set_ylabel("Band-Limited WFE [nm RMS]")
    ax.set_xlim(22.0, 4600.0)
    ax.set_ylim(0.015, 250.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.93)

    # Panel (c): Radial spatial-frequency error density d(sigma^2) / d(ln k)
    ax = axes[1, 0]
    rpsd_th = manifest["theory"]["radial_psd"]
    rpsd_em = manifest["suite_c_modal_dm_cutoff"]["empirical_radial_psd"]
    k_th = np.array(rpsd_th["k_cpm"])
    k_em = np.array(rpsd_em["k_cpm"])
    ax.loglog(k_th, rpsd_th["raw_nm2_per_dlnk"], color=C_DARK, lw=1.8, label="Raw Atmospheric OPD")
    ax.scatter(k_em, rpsd_em["raw_nm2_per_dlnk"], s=14, color=C_DARK, alpha=0.55)

    for f_s, col in [("100", C_DM), ("500", C_ZOH0), ("1000", C_WFS), ("2000", C_HISTO)]:
        ax.loglog(k_th, rpsd_th["dm_opt_nm2_per_dlnk"][f_s], color=col, lw=1.6, ls="-", label=f"{f_s} Hz: Step DM (solid) / WFS Lin (dash)")
        ax.loglog(k_th, rpsd_th["wfs_lin_nm2_per_dlnk"][f_s], color=col, lw=1.4, ls="--")
        # Empirical milkatmturb 256² points up to k = 8 m^-1 (well below 256² Nyquist 15 m^-1)
        ok = k_em <= 8.0
        ax.scatter(k_em[ok], np.array(rpsd_em["dm_opt_nm2_per_dlnk"][f_s])[ok], s=14, color=col, alpha=0.65)
        ax.scatter(k_em[ok], np.array(rpsd_em["wfs_lin_nm2_per_dlnk"][f_s])[ok], s=14, facecolor="none", edgecolor=col, lw=0.9, alpha=0.75)

    for kc, tag in [(1.01, "16²"), (2.01, "32²"), (2.89, "50²"), (3.77, "64²")]:
        ax.axvline(kc, color="#94a3b8", lw=0.8, ls=":")
        ax.text(kc * 1.04, 1.5e5, tag, fontsize=7.2, color=C_GRAY, rotation=90, va="top")

    ax.set_title("(c) Error Spatial Density d(σ²)/d(ln k) — High-Pass Broom")
    ax.set_xlabel("Spatial Frequency k [cycles/m]  (× 7.95 m = cycles/pupil)")
    ax.set_ylabel("Variance Density d(σ²)/d(ln k) [nm²]")
    ax.set_xlim(0.08, 120.0)
    ax.set_ylim(1e-2, 4e5)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.93)

    # Panel (d): Zernike radial-order breakdown (n = 1..10, Z2..Z66)
    ax = axes[1, 1]
    z_by_f = manifest["suite_c_modal_dm_cutoff"]["zernike_by_freq"]
    orders = np.arange(1, 11)
    for f_s, col, mk in [("100", C_DM, "o"), ("500", C_ZOH0, "s"), ("1000", C_WFS, "^"), ("2000", C_HISTO, "D")]:
        by_n = z_by_f[f_s]["by_radial_order"]
        dm_v = [by_n[str(n)]["dm_opt_nm"] for n in orders]
        wfs_v = [by_n[str(n)]["wfs_lin_nm"] for n in orders]
        ax.semilogy(orders, dm_v, color=col, lw=1.7, marker=mk, ms=4.5, label=f"{f_s} Hz: Step DM (solid) / WFS Lin (dash)")
        ax.semilogy(orders, wfs_v, color=col, lw=1.4, ls="--", marker=mk, ms=4.0, mfc="none")

    ax.set_title("(d) Zernike Radial-Order Breakdown (Z2–Z66, Subaru 7.95 m)")
    ax.set_xlabel("Zernike Radial Order n  (n=1: TT, n=2: Focus/Astig, n=3..4: LLOWFS)")
    ax.set_ylabel("Per-Order Residual WFE [nm RMS]")
    ax.set_xticks(orders)
    ax.set_ylim(3e-4, 30.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Spatial-Scale Physics: Grid Convergence, DM Spatial Cutoffs, Residual PSD & Zernike Modes",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    out_path = out_dir / "fig3_spatial_resolution_and_dm_cutoff_2x2.png"
    _save_fig(fig, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: Atmospheric Sensitivity, Dimensionless Collapse & Non-Frozen Flow
# ---------------------------------------------------------------------------


def render_fig4_sensitivity(out_dir: Path, manifest: dict[str, Any]) -> Path:
    """Render fig4_atmospheric_sensitivity_2x2.png."""
    _set_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    fig.subplots_adjust(hspace=0.33, wspace=0.25)

    sens = manifest["suite_d_sensitivity"]
    rad2nm = 500.0 / (2.0 * math.pi)
    c_dm_rms = math.sqrt(kolmogorov_constant_dm_opt())
    c_wfs_rms = math.sqrt(kolmogorov_constant_wfs_lin())

    # Panel (a): Universal dimensionless collapse sigma_phi [rad] vs f * tau0
    ax = axes[0, 0]
    ft_grid = np.geomspace(0.06, 20.0, 200)
    ax.loglog(ft_grid, c_dm_rms * (ft_grid ** (-5.0 / 6.0)), color=C_DM, lw=2.0, label=f"Universal Step DM: {c_dm_rms:.4f} (f·τ₀)⁻⁵/⁶ rad")
    ax.loglog(ft_grid, c_wfs_rms * (ft_grid ** (-5.0 / 6.0)), color=C_WFS, lw=2.0, label=f"Universal WFS Lin: {c_wfs_rms:.4f} (f·τ₀)⁻⁵/⁶ rad")

    see_markers = {"0.40": ("o", "#0284c7"), "0.60": ("s", "#059669"), "0.80": ("D", "#0f172a"), "1.20": ("^", "#dc2626")}
    for sk, (mk, col) in see_markers.items():
        d = sens["seeing_sweep"][sk]
        tau0 = float(d["atmosphere"]["tau0_s"])
        rs = [r for r in d["rows"] if r["freq_hz"] <= 500.0]
        ft = [r["freq_hz"] * tau0 for r in rs]
        ax.scatter(ft, [r["dm_opt_nm"] / rad2nm for r in rs], s=26, marker=mk, color=col, alpha=0.85, label=f"Seeing {sk}\" (τ₀={tau0*1e3:.2f} ms)")
        ax.scatter(ft, [r["wfs_lin_nm"] / rad2nm for r in rs], s=26, marker=mk, facecolor="none", edgecolor=col, lw=1.1)

    for wk, mk, col in [("0.5x", "P", "#65a30d"), ("2.0x", "X", "#ea580c"), ("bl_only", "<", "#0891b2"), ("jet_only", ">", "#7c3aed")]:
        d = sens["wind_sweep"][wk]
        tau0 = float(d["atmosphere"]["tau0_s"])
        rs = [r for r in d["rows"] if r["freq_hz"] <= 500.0]
        ft = [r["freq_hz"] * tau0 for r in rs]
        ax.scatter(ft, [r["dm_opt_nm"] / rad2nm for r in rs], s=28, marker=mk, color=col, alpha=0.85, label=f"{d['label']} (τ₀={tau0*1e3:.2f} ms)")
        ax.scatter(ft, [r["wfs_lin_nm"] / rad2nm for r in rs], s=28, marker=mk, facecolor="none", edgecolor=col, lw=1.1)

    ax.set_title("(a) Universal Dimensionless Collapse: σ_φ [rad] vs. f · τ₀ (50–500 Hz)")
    ax.set_xlabel("Dimensionless Framerate f · τ₀  (at λ = 500 nm)")
    ax.set_ylabel("Residual Phase Error σ_φ [rad RMS @ 500 nm]")
    ax.set_xlim(0.06, 12.0)
    ax.set_ylim(0.02, 3.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower left", ncol=2, fontsize=6.5, frameon=True, framealpha=0.92)

    # Panel (b): Seeing, wind & dynamic gust envelope
    ax = axes[0, 1]
    for sk, col, ls_v in [("0.40", "#0284c7", ":"), ("0.80", C_DARK, "-"), ("1.20", C_DM, "--")]:
        rs = sens["seeing_sweep"][sk]["rows"]
        ff = [r["freq_hz"] for r in rs]
        ax.loglog(ff, [r["dm_opt_nm"] for r in rs], color=col, lw=1.7, ls=ls_v, marker="o", ms=3.5, label=f"Seeing {sk}\" (Step DM solid / WFS thin)")
        ax.loglog(ff, [r["wfs_lin_nm"] for r in rs], color=col, lw=1.1, ls=ls_v, alpha=0.7)

    for wk, col in [("0.5x", "#059669"), ("2.0x", "#ea580c"), ("jet_only", C_LAG1)]:
        rs = sens["wind_sweep"][wk]["rows"]
        ff = [r["freq_hz"] for r in rs]
        ax.loglog(ff, [r["dm_opt_nm"] for r in rs], color=col, lw=1.5, ls="-.", marker="s", ms=3.2, label=f"{sens['wind_sweep'][wk]['label']} (Step DM)")

    # Dynamic wind meandering + gusts (mean + 1-sigma upper envelope)
    dyn_rs = sens["dynamic_wind_gusts"]["rows"]
    ff_d = [r["freq_hz"] for r in dyn_rs]
    dm_d = np.array([r["dm_opt_nm"] for r in dyn_rs])
    dm_ds = np.array([r["dm_opt_nm_std"] for r in dyn_rs])
    ax.fill_between(ff_d, dm_d - dm_ds, dm_d + dm_ds, color="#f59e0b", alpha=0.22, label="Dynamic Wind + Gusts (±1σ across 4 epochs)")
    ax.loglog(ff_d, dm_d, color="#d97706", lw=1.6, marker="D", ms=3.5)

    ax.set_title("(b) Absolute WFE Scaling Across Seeing, Wind Speed & Gust Bursts")
    ax.set_xlabel("Framerate f [Hz]")
    ax.set_ylabel("Residual WFE [nm RMS]")
    ax.set_xlim(42.0, 2400.0)
    ax.set_ylim(0.6, 350.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.93)

    # Panel (c): Departure from frozen flow (Fourier boiling AR(1) vs AR(2))
    ax = axes[1, 0]
    ref_b = {int(round(r["freq_hz"])): r for r in sens["boiling_ref_frozen"]["rows"]}
    f_b = sorted(ref_b.keys())
    ax.axhline(1.0, color=C_DARK, lw=1.2, ls="--", label="Pure Frozen Flow (boil_mode = 0)")
    for b_tag, col, mk in [
        ("ar1_def", C_DM, "o"),
        ("ar1_3mps", "#991b1b", "s"),
        ("ar2_def", C_WFS, "^"),
        ("ar2_3mps", C_HISTO, "D"),
    ]:
        info = sens["boiling_sweep"][b_tag]
        by_f = {int(round(r["freq_hz"])): r for r in info["rows"]}
        rat_dm = [by_f[f]["dm_opt_nm"] / ref_b[f]["dm_opt_nm"] for f in f_b]
        rat_wfs = [by_f[f]["wfs_lin_nm"] / ref_b[f]["wfs_lin_nm"] for f in f_b]
        ax.loglog(f_b, rat_dm, color=col, lw=1.8, marker=mk, ms=4.8, label=f"{info['label']} — Step DM")
        ax.loglog(f_b, rat_wfs, color=col, lw=1.4, ls="--", marker=mk, ms=4.2, mfc="none", label=f"{info['label']} — WFS Lin")

    ax.text(
        0.97,
        0.16,
        "Smooth AR(2): 1.01–1.11× (physical)\nRough AR(1): explodes up to 15×!",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.4,
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f8fafc", "ec": "#cbd5e1"},
    )
    ax.set_title("(c) Non-Frozen-Flow Eddy Boiling: AR(1) vs. Smooth AR(2)")
    ax.set_xlabel("Framerate f [Hz]")
    ax.set_ylabel("WFE Ratio σ_boiling / σ_frozen (log scale)")
    ax.set_xlim(42.0, 1200.0)
    ax.set_ylim(0.88, 22.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper left", ncol=1, fontsize=6.5, frameon=True, framealpha=0.93)

    # Panel (d): Outer scale L0, Rytov Fresnel scintillation, Zenith 30 deg
    ax = axes[1, 1]
    base_map = {int(round(r["freq_hz"])): r for r in manifest["suite_a_baseline_512"]["stitched_rows"]}
    ax.axhline(1.0, color=C_DARK, lw=1.2, ls="--", label="Baseline (Maunakea L₀=35 m, Geom, z=0°)")
    panel_d_items = [
        ("z30", sens["zenith_30deg"], C_ZOH0, "s", "Zenith z = 30° (airmass 1.155 + foreshorten)"),
        ("L0_r0", sens.get("outer_scale_L0_1000m_fixed_r0"), "#16a34a", "P", "Outer Scale L₀ = 1000 m (fixed r₀ = 10.7 cm)"),
        ("L0_1000", sens["outer_scale_L0_1000m"], C_INST, "o", "Outer Scale L₀ = 1000 m (fixed 0.80\" → r₀=12.6 cm)"),
        ("ryt500", sens["fresnel_rytov_500nm"], C_WFS, "^", "Fourier Rytov Fresnel @ 0.50 μm"),
        ("ryt750", sens["fresnel_rytov_750nm"], C_HISTO, "D", "Fourier Rytov Fresnel @ 0.75 μm"),
    ]
    for _tag, data_dict, col, mk, lbl in panel_d_items:
        if not data_dict:
            continue
        rs = data_dict["rows"]
        ff = [r["freq_hz"] for r in rs]
        r_dm = [r["dm_opt_nm"] / base_map[int(round(r["freq_hz"]))]["dm_opt_nm"] for r in rs]
        r_wfs = [r["wfs_lin_nm"] / base_map[int(round(r["freq_hz"]))]["wfs_lin_nm"] for r in rs]
        ax.semilogx(ff, r_dm, color=col, lw=1.8, marker=mk, ms=4.8, label=f"{lbl} (DM)")
        ax.semilogx(ff, r_wfs, color=col, lw=1.35, ls="--", marker=mk, ms=4.2, mfc="none")

    ax.text(
        0.03,
        0.06,
        "Solid + filled: Step DM ratio\nDashed + open: WFS Linear ratio",
        transform=ax.transAxes,
        fontsize=7.3,
        color=C_GRAY,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f8fafc", "ec": "#cbd5e1"},
    )
    ax.set_title("(d) Outer Scale L₀, Fresnel Diffraction & Zenith z = 30°")
    ax.set_xlabel("Framerate f [Hz]")
    ax.set_ylabel("WFE Ratio σ / σ_baseline")
    ax.set_xlim(42.0, 2400.0)
    ax.set_ylim(0.70, 1.25)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Atmospheric Physics Sensitivity: Universal τ₀ Collapse, Eddy Boiling, Diffraction & Airmass",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    out_path = out_dir / "fig4_atmospheric_sensitivity_2x2.png"
    _save_fig(fig, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Figure 5: 2D Subaru Pupil Residual Maps (2x4)
# ---------------------------------------------------------------------------


def render_fig5_pupil_maps(out_dir: Path, manifest: dict[str, Any]) -> Path:
    """Render fig5_2d_pupil_residuals_2x4.png."""
    _set_style()
    snap_path = out_dir / manifest["artifacts"]["snap_bin"]
    nx, ny, _t_snap, raw_map, pairs = load_snapshots_binary(snap_path)
    mask = raw_map != 0.0
    # Crop slightly to active pupil bounding box for visual clarity
    ys, xs = np.where(mask)
    pad = 6
    y0, y1 = max(0, int(ys.min()) - pad), min(ny, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(nx, int(xs.max()) + pad + 1)

    fig, axes = plt.subplots(2, 4, figsize=(15.6, 7.6))
    fig.subplots_adjust(hspace=0.26, wspace=0.28)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#0f172a")

    def _show_map(ax: plt.Axes, img: np.ndarray, vlim: float, title: str, unit_lbl: str) -> None:
        sub = np.where(mask, img, np.nan)[y0:y1, x0:x1]
        norm = TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
        im = ax.imshow(sub, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7.6)
        cb.set_label(unit_lbl, fontsize=7.6)

    raw_rms = float(np.sqrt(np.mean(raw_map[mask] ** 2)))
    _show_map(
        axes[0, 0],
        raw_map / 1000.0,
        vlim=4.5,
        title=f"Incoming Atmosphere\n(RMS = {raw_rms:.0f} nm = {raw_rms/1e3:.2f} μm)",
        unit_lbl="OPD [μm]",
    )

    # Bottom-left: 2D spatial power comparison bar/profile or difference explanation
    ax_bl = axes[1, 0]
    rows_a = {int(round(r["freq_hz"])): r for r in manifest["suite_a_baseline_512"]["stitched_rows"]}
    f_bars = [100, 500, 2000]
    x_pos = np.arange(len(f_bars))
    w = 0.34
    dm_vals = [rows_a[f]["dm_opt_nm"] for f in f_bars]
    wfs_vals = [rows_a[f]["wfs_lin_nm"] for f in f_bars]
    b1 = ax_bl.bar(x_pos - w / 2, dm_vals, width=w, color=C_DM, label="Effect 2: Step DM")
    b2 = ax_bl.bar(x_pos + w / 2, wfs_vals, width=w, color=C_WFS, label="Effect 1: WFS Linear")
    for bar in b1:
        h = bar.get_height()
        ax_bl.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_DM, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax_bl.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_WFS, fontweight="bold")
    ax_bl.set_yscale("log")
    ax_bl.set_xticks(x_pos)
    ax_bl.set_xticklabels([f"{f} Hz" for f in f_bars])
    ax_bl.set_ylabel("Time-Avg WFE [nm RMS]")
    ax_bl.set_ylim(0.8, 120.0)
    ax_bl.set_title("Time-Averaged RMS Summary\n(512² Subaru Pupil, 3-Seed)", fontsize=9.2, fontweight="bold")
    ax_bl.grid(True, which="both", axis="y", alpha=0.35)
    ax_bl.legend(loc="upper right", fontsize=7.5, frameon=True)

    snap_freqs = (100, 500, 2000)
    for col_idx, (f_hz, (dm_m, wfs_m)) in enumerate(zip(snap_freqs, pairs), start=1):
        dm_rms = float(np.sqrt(np.mean(dm_m[mask] ** 2)))
        wfs_rms = float(np.sqrt(np.mean(wfs_m[mask] ** 2)))
        # Match symmetric colorbar per frequency column so visual amplitude contrast is direct!
        vlim = float(np.percentile(np.abs(dm_m[mask]), 99.0))
        vlim = max(vlim, 1.0)
        _show_map(
            axes[0, col_idx],
            dm_m,
            vlim=vlim,
            title=f"Effect 2: Step DM @ {f_hz} Hz\n(edge snap RMS = {dm_rms:.1f} nm)",
            unit_lbl="nm",
        )
        _show_map(
            axes[1, col_idx],
            wfs_m,
            vlim=vlim,
            title=f"Effect 1: WFS Linear @ {f_hz} Hz\n(mid-int snap RMS = {wfs_rms:.1f} nm)",
            unit_lbl="nm",
        )

    fig.suptitle(
        "Subaru 7.95 m Nasmyth-IR Pupil Instantaneous Residual Maps (512×512 milkatmturb, Matched Column Scales)",
        fontsize=11.6,
        fontweight="bold",
        y=0.985,
    )
    out_path = out_dir / "fig5_2d_pupil_residuals_2x4.png"
    _save_fig(fig, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Figure 6: Science Strehl, Coronagraphic Contrast & Engineering Design Maps
# ---------------------------------------------------------------------------


def render_fig6_science_and_design(out_dir: Path, manifest: dict[str, Any]) -> Path:
    """Render fig6_science_strehl_and_design_budget_2x2.png."""
    _set_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    fig.subplots_adjust(hspace=0.33, wspace=0.25)

    th5 = manifest["theory"]["cont_l0_5mm"]
    f_th = np.array(th5["freqs_hz"], dtype=np.float64)
    dm_nm = np.array(th5["wfe_nm"]["dm_opt"], dtype=np.float64)
    wfs_nm = np.array(th5["wfe_nm"]["wfs_lin"], dtype=np.float64)
    lag1_nm = np.array(th5["wfe_nm"]["dm_lag1"], dtype=np.float64)

    # Panel (a): Maréchal Strehl Loss 1 - exp(-sigma_phi^2) [%]
    ax = axes[0, 0]
    bands = [
        ("Visible I (0.75 μm)", 750.0, C_WFS),
        ("NIR J (1.22 μm)", 1220.0, C_INST),
        ("NIR H (1.65 μm)", 1650.0, C_DM),
    ]
    for lbl, lam_nm, col in bands:
        sr_loss_dm = 100.0 * (1.0 - np.exp(-((2.0 * np.pi * dm_nm / lam_nm) ** 2)))
        sr_loss_wfs = 100.0 * (1.0 - np.exp(-((2.0 * np.pi * wfs_nm / lam_nm) ** 2)))
        sr_loss_lag = 100.0 * (1.0 - np.exp(-((2.0 * np.pi * lag1_nm / lam_nm) ** 2)))
        ax.loglog(f_th, sr_loss_dm, color=col, lw=2.0, label=f"{lbl}: Step DM (solid) / WFS Lin (dash)")
        ax.loglog(f_th, sr_loss_wfs, color=col, lw=1.4, ls="--")
        ax.loglog(f_th, sr_loss_lag, color=col, lw=1.0, ls=":", alpha=0.65)

    ax.axhline(1.0, color="#64748b", lw=0.9, ls="--")
    ax.text(26.0, 1.18, "1% Strehl loss budget", fontsize=7.6, color=C_GRAY)
    ax.text(26.0, 0.008, "Dotted lines: 1-frame-lag causal DM\n(using physical l₀ = 5 mm Maunakea 0.80\")", fontsize=7.3, color=C_GRAY, bbox={"boxstyle": "round,pad=0.25", "fc": "#f8fafc", "ec": "#cbd5e1"})
    ax.set_title("(a) Maréchal Strehl Loss 1 − exp(−σ_φ²) vs. Framerate")
    ax.set_xlabel("Framerate f [Hz]")
    ax.set_ylabel("Strehl Ratio Loss [%]")
    ax.set_xlim(22.0, 4600.0)
    ax.set_ylim(3e-3, 120.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.93)

    # Panel (b): Coronagraphic raw contrast floor inside DM dark hole (DM-band-limited!)
    ax = axes[0, 1]
    dm64_th = manifest["suite_c_modal_dm_cutoff"]["dm_cutoffs"]["dm64"]["theory"]
    dm50_th = manifest["suite_c_modal_dm_cutoff"]["dm_cutoffs"]["dm50"]["theory"]
    f_d = np.array(dm64_th["freqs_hz"], dtype=np.float64)
    # Effective illuminated actuators: AO3k 64x64 ~ 2560, SCExAO 50x50 ~ 1500
    for lbl, d_th, n_act, lam_nm, col in [
        ("AO3k 64×64 (H-band 1.65 μm, N≈2560)", dm64_th, 2560.0, 1650.0, C_DM),
        ("SCExAO 50×50 (H-band 1.65 μm, N≈1500)", dm50_th, 1500.0, 1650.0, C_ZOH0),
        ("SCExAO 50×50 (Vis 0.75 μm, N≈1500)", dm50_th, 1500.0, 750.0, C_WFS),
    ]:
        c_dm = ((2.0 * np.pi * np.array(d_th["wfe_nm"]["dm_opt"]) / lam_nm) ** 2) / n_act
        c_wfs = ((2.0 * np.pi * np.array(d_th["wfe_nm"]["wfs_lin"]) / lam_nm) ** 2) / n_act
        c_lag = ((2.0 * np.pi * np.array(d_th["wfe_nm"]["dm_lag1"]) / lam_nm) ** 2) / n_act
        ax.loglog(f_d, c_dm, color=col, lw=2.0, label=f"{lbl}: Step DM")
        ax.loglog(f_d, c_wfs, color=col, lw=1.4, ls="--")
        ax.loglog(f_d, c_lag, color=col, lw=1.1, ls=":", alpha=0.7)

    ax.axhline(1e-7, color="#64748b", lw=0.9, ls="--")
    ax.text(26.0, 1.35e-7, "10⁻⁷ ExAO dark-hole floor", fontsize=7.6, color=C_GRAY)
    ax.text(26.0, 3e-11, "Solid: Step DM (→ f⁻²)\nDashed: WFS Lin (→ f⁻⁴)\nDotted: 1-Frame Lag DM", fontsize=7.3, color=C_GRAY, bbox={"boxstyle": "round,pad=0.25", "fc": "#f8fafc", "ec": "#cbd5e1"})
    ax.set_title("(b) Coronagraphic Dark-Hole Raw Contrast Floor ΔC ≈ σ_φ,DM² / N_act")
    ax.set_xlabel("Framerate f [Hz]")
    ax.set_ylabel("Raw Contrast Floor ΔC (DM Control Region)")
    ax.set_xlim(22.0, 4600.0)
    ax.set_ylim(1e-11, 5e-4)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, framealpha=0.93)

    # Panel (c): Engineering Design Map for Effect 2 (Required f_DM vs tau_0)
    ax = axes[1, 0]
    tau0_ms = np.geomspace(1.0, 10.0, 200)
    rad2nm = 500.0 / (2.0 * math.pi)
    c_dm_rms = math.sqrt(kolmogorov_constant_dm_opt())
    c_wfs_rms = math.sqrt(kolmogorov_constant_wfs_lin())

    for wfe_target, col in [(2.0, "#1d4ed8"), (5.0, "#059669"), (10.0, "#d97706"), (20.0, "#dc2626"), (50.0, "#7c3aed")]:
        # sigma_nm = c_dm_rms * rad2nm * (f * tau0)^(-5/6)  =>  f = (1/tau0) * (c_dm_rms * rad2nm / wfe_target)^(6/5)
        f_req = (1000.0 / tau0_ms) * ((c_dm_rms * rad2nm / wfe_target) ** 1.2)
        ax.loglog(tau0_ms, f_req, color=col, lw=2.0, label=f"σ_DM = {wfe_target:.0f} nm RMS")

    # Mark Maunakea conditions
    for t_mk, lbl_mk in [(2.0, "Poor / High-Wind\nτ₀ ≈ 2.0 ms"), (3.46, "Default 0.80\"\nτ₀ = 3.46 ms"), (6.5, "Good 0.40\"\nτ₀ ≈ 6.5 ms")]:
        ax.axvline(t_mk, color="#94a3b8", lw=0.85, ls=":")
        ax.text(
            t_mk * 1.04,
            52.0,
            lbl_mk,
            fontsize=6.9,
            color=C_DARK,
            rotation=90,
            va="bottom",
            bbox={"boxstyle": "round,pad=0.14", "fc": "#ffffff", "ec": "none", "alpha": 0.85},
        )

    ax.set_title("(c) Design Chart — Effect 2: Required Step-DM Framerate f_DM vs. τ₀")
    ax.set_xlabel("Atmospheric Coherence Time τ₀ @ 500 nm [ms]")
    ax.set_ylabel("Required DM Update Framerate f_DM [Hz]")
    ax.set_xlim(1.0, 10.0)
    ax.set_ylim(40.0, 15000.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.93)

    # Panel (d): Engineering Design Map for Effect 1 (Required f_WFS vs tau_0)
    ax = axes[1, 1]
    for wfe_target, col in [(2.0, "#1d4ed8"), (5.0, "#059669"), (10.0, "#d97706"), (20.0, "#dc2626")]:
        f_req_full = (1000.0 / tau0_ms) * ((c_wfs_rms * rad2nm / wfe_target) ** 1.2)
        ax.loglog(tau0_ms, f_req_full, color=col, lw=2.0, label=f"Full WF σ_WFS = {wfe_target:.0f} nm (f⁻⁵/⁶)")

    # Overlay 64x64 DM-resolved contours (using exact f^-2 scaling with tau0 scaling:
    # at fixed r0/v scaling, accel_rms scales as (1/tau0)^(5/6) * v_eff^(7/6)...
    # For fixed seeing 0.80" (varying wind so v ∝ 1/tau0): a_rms ∝ v^2 ∝ 1/tau0^2 => f_req ∝ 1/tau0!
    c_64_a = float(dm64_th["wfs_asymptote_coeff_nm_hz2"])
    tau0_def_ms = float(manifest["atmosphere_default"]["tau0_ms"])
    for wfe_target, col in [(1.0, "#0891b2"), (5.0, "#475569")]:
        # Scale with wind (f_req ∝ 1/tau0): at tau0_def, f_req = sqrt(c_64_a / wfe_target)
        f_at_def = math.sqrt(c_64_a / wfe_target)
        f_req_64 = f_at_def * (tau0_def_ms / tau0_ms)
        ax.loglog(tau0_ms, f_req_64, color=col, lw=1.6, ls="--", label=f"64×64 DM Modes σ_WFS = {wfe_target:.0f} nm (f⁻²)")

    ax.axvline(3.46, color="#94a3b8", lw=0.85, ls=":")
    ax.text(
        3.58,
        52.0,
        "Default 0.80\"\nτ₀ = 3.46 ms",
        fontsize=6.9,
        color=C_DARK,
        rotation=90,
        va="bottom",
        bbox={"boxstyle": "round,pad=0.14", "fc": "#ffffff", "ec": "none", "alpha": 0.85},
    )
    ax.set_title("(d) Design Chart — Effect 1: Required WFS Framerate f_WFS vs. τ₀")
    ax.set_xlabel("Atmospheric Coherence Time τ₀ @ 500 nm [ms]")
    ax.set_ylabel("Required WFS Framerate f_WFS [Hz]")
    ax.set_xlim(1.0, 10.0)
    ax.set_ylim(40.0, 15000.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.93)

    fig.suptitle(
        "AO Optical Performance Impact & Engineering Design Budgets (Strehl, Contrast & Required Rates)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    out_path = out_dir / "fig6_science_strehl_and_design_budget_2x2.png"
    _save_fig(fig, out_path)
    return out_path


def render_all_figures(out_dir: Path, manifest: dict[str, Any]) -> list[Path]:
    """Render all 6 diagnostic figures and return their file paths."""
    return [
        render_fig1_mechanisms(out_dir, manifest),
        render_fig2_master(out_dir, manifest),
        render_fig3_spatial_and_modal(out_dir, manifest),
        render_fig4_sensitivity(out_dir, manifest),
        render_fig5_pupil_maps(out_dir, manifest),
        render_fig6_science_and_design(out_dir, manifest),
    ]
