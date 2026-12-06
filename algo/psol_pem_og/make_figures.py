#!/usr/bin/env python3
"""
Generate four publication-grade figures illustrating PSOL consistency,
closed-loop prediction-error minimization (PEM), modalwhite lag-d signatures,
and comparison with CACAO's exogenous IV probe (modalog).

Run:
    /home/guyon/miniforge3/bin/python3 make_figures.py --out-dir .
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from psol_pem_proto import (
    apply_fir_whitener,
    compute_modalwhite_metrics,
    diff_filter,
    fit_ar_whitener,
    fit_dstep_ar_predictor,
    generate_turbulence,
    run_benchmark_suite,
    run_online_tracking_experiment,
    simulate_closed_loop,
)

# Publication-grade styling (Okabe-Ito-inspired colorblind-friendly palette)
plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "legend.fontsize": 8.7,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 180,
    }
)

C_TRUE = "#111111"
C_OK = "#009E73"     # green (calibrated / IV)
C_BLUE = "#0072B2"   # blue (Delta^2 strong whitening)
C_ORANGE = "#E69F00" # orange (Delta^1 / under-scaled)
C_RED = "#D55E00"    # vermilion (over-scaled / raw / danger)
C_PURPLE = "#CC79A7" # purple (noise bias / Bartlett Q / AR(p>=d))
C_GRAY = "#7F7F7F"


# =============================================================================
# Figure 1: Anatomy of PSOL Step-Leakage & modalwhite Signature
# =============================================================================

def make_figure1(out_dir: Path) -> Path:
    rng = np.random.default_rng(101)
    g_true = 0.65
    alpha_true = 1.0 / g_true
    d = 3

    # --- Panel (a): Direct time-domain DM step leakage in OL_alpha[t] ---
    n_a = 120
    phi_a = generate_turbulence(n_a, n_modes=1, model="von_karman", rms_nm=45.0, wind_hz=8.0, rng=rng)
    t0 = 55
    step_amp = 60.0
    step_cmd = np.zeros((n_a, 1))
    step_cmd[t0:, 0] = step_amp
    tel_a = simulate_closed_loop(
        phi_a,
        g_true=g_true,
        wfsfact_loop=alpha_true,
        tau=float(d),
        controller="integrator",
        int_gain=0.25,
        noise_rms_nm=1.5,
        extra_dm_step=step_cmd,
        rng=rng,
    )
    sl_a = slice(38, 82)
    frames_a = np.arange(38, 82) - t0
    ol_cal = tel_a.y_dm[:, 0] + alpha_true * tel_a.w[:, 0]
    ol_under = tel_a.y_dm[:, 0] + (0.65 * alpha_true) * tel_a.w[:, 0]
    ol_over = tel_a.y_dm[:, 0] + (1.45 * alpha_true) * tel_a.w[:, 0]

    # --- Panel (b): Lag cross-correlation Corr(Delta^2 OL_alpha[t], Delta^2 u[t-k]) for k = 2..10 ---
    phi_b = generate_turbulence(16000, n_modes=1, model="von_karman", rms_nm=200.0, wind_hz=12.0, rng=rng)
    tel_b = simulate_closed_loop(
        phi_b,
        g_true=g_true,
        wfsfact_loop=1.0,
        tau=float(d),
        controller="integrator",
        int_gain=0.45,
        noise_rms_nm=8.0,
        rng=rng,
    )
    lags_b = np.arange(2, 11)
    f2 = diff_filter(2)
    du2 = apply_fir_whitener(tel_b.u_tot[64:, 0], f2)
    du2 -= np.mean(du2)
    xcf_b = {}
    for mult, label in [(0.65, "under"), (1.00, "cal"), (1.45, "over")]:
        ol_m = tel_b.y_dm[64:, 0] + (mult * alpha_true) * tel_b.w[64:, 0]
        dol2 = apply_fir_whitener(ol_m, f2)
        dol2 -= np.mean(dol2)
        denom = np.sqrt(np.mean(dol2**2) * np.mean(du2**2))
        xcf_b[label] = np.array([float(np.mean(dol2[k:] * du2[:-k]) / denom) for k in lags_b])

    # --- Panel (c) & (d): Closed-loop modalwhite signatures under predictive control ---
    phi_c = generate_turbulence(24000, n_modes=1, model="von_karman", rms_nm=200.0, wind_hz=15.0, rng=rng)
    phi_cal_c = phi_c + rng.standard_normal(phi_c.shape) * (4.0 / g_true)
    pred_c = fit_dstep_ar_predictor(phi_cal_c, tau=float(d), order=20, ridge=1e-7, max_dc_gain=0.9995)

    mw_cases = {}
    for mult, key in [(0.65, "under"), (1.00, "cal"), (1.45, "over")]:
        tel_c = simulate_closed_loop(
            phi_c,
            g_true=g_true,
            wfsfact_loop=mult * alpha_true,
            tau=float(d),
            controller="predictive",
            pred_coeffs=pred_c,
            noise_rms_nm=4.0,
            rng=np.random.default_rng(777),
        )
        mw_cases[key] = compute_modalwhite_metrics(tel_c.w[200:], tel_c.u_tot[200:], tau=float(d), cacao_sign=False)

    # Sweep alpha * g_true for Panel (d)
    mult_grid = np.linspace(0.55, 1.45, 19)
    rho_d_vals = []
    q_vals = []
    leak_d_vals = []
    for mult in mult_grid:
        tel_s = simulate_closed_loop(
            phi_c,
            g_true=g_true,
            wfsfact_loop=mult * alpha_true,
            tau=float(d),
            controller="predictive",
            pred_coeffs=pred_c,
            noise_rms_nm=4.0,
            rng=np.random.default_rng(777),
        )
        mws = compute_modalwhite_metrics(tel_s.w[200:], tel_s.u_tot[200:], tau=float(d), cacao_sign=False)
        rho_d_vals.append(mws["rho_d_vw"])
        q_vals.append(mws["Q_vw"])
        # Also evaluate whitened PSOL step-leakage correlation at lag d on the same loop
        ol_s = tel_s.y_dm[200:, 0] + (mult * alpha_true) * tel_s.w[200:, 0]
        dol_s = apply_fir_whitener(ol_s, f2)
        dy_s = apply_fir_whitener(tel_s.y_dm[200:, 0], f2)
        leak_d_vals.append(float(np.corrcoef(dol_s, dy_s)[0, 1]))

    # --- Plot 2x2 ---
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), constrained_layout=True)

    # (a) Time-domain step leakage
    ax = axes[0, 0]
    ax.axvline(0, color=C_GRAY, ls=":", lw=1.4)
    ax.axvline(d, color=C_RED, ls="--", lw=1.3, alpha=0.75)
    ax.axvspan(0, d, color="#FFF2CC", alpha=0.50, label=f"Hardware latency d = {d} fr")
    ax.plot(frames_a, phi_a[sl_a, 0], color=C_TRUE, ls="--", lw=2.2, label=r"True open-loop $\phi[t]$", zorder=5)
    ax.plot(frames_a, ol_cal[sl_a], color=C_OK, lw=2.0, label=r"$\mathrm{OL}[t]$ ($\mathrm{WFSfact}\cdot g = 1.00$)", zorder=4)
    ax.plot(frames_a, ol_under[sl_a], color=C_ORANGE, lw=1.9, label=r"Under-scaled ($\mathrm{WFSfact}\cdot g = 0.65$)")
    ax.plot(frames_a, ol_over[sl_a], color=C_RED, lw=1.9, label=r"Over-scaled ($\mathrm{WFSfact}\cdot g = 1.45$)")
    ax.set_ylim(-24, 56)
    y_und = float(ol_under[t0 + d])
    y_ovr = float(ol_over[t0 + d])
    ax.annotate(
        r"$+0.35\,\Delta u$ step leak" + "\n(positive jump at t0 + d)",
        xy=(d + 1.0, y_und + 1.0),
        xytext=(d + 7.5, 45.5),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.4),
        fontsize=8.6,
        color="#9C6000",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_ORANGE, alpha=0.9),
    )
    ax.annotate(
        r"$-0.45\,\Delta u$ inverted leak" + "\n(negative dip at t0 + d)",
        xy=(d + 1.0, y_ovr - 1.0),
        xytext=(d + 7.5, -18.5),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
        fontsize=8.6,
        color=C_RED,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_RED, alpha=0.9),
    )
    ax.text(-0.8, -19.5, "DM step\n(+60 nm)", ha="right", fontsize=8.4, color="#444444", fontweight="bold")
    ax.set_title("(a) Time-Domain Step Leakage in PSOL Reconstruction")
    ax.set_xlabel("Frame relative to DM step [frames]")
    ax.set_ylabel("Modal amplitude [nm]")
    ax.legend(loc="upper left", framealpha=0.93, fontsize=8.3)

    # (b) Lag-d spike in whitened OL-DM cross-correlation (k >= 2)
    ax = axes[0, 1]
    ax.axhline(0, color=C_TRUE, lw=0.9)
    ax.axvline(d, color=C_GRAY, ls="--", lw=1.3)
    ax.axvspan(d - 0.35, d + 0.35, color="#FFF2CC", alpha=0.55)
    ax.plot(lags_b, xcf_b["under"], "o-", color=C_ORANGE, lw=2.1, ms=6.5, label=r"Under-scaled ($\alpha g = 0.65$, leak $+0.35$)")
    ax.plot(lags_b, xcf_b["cal"], "s-", color=C_OK, lw=2.3, ms=6.5, label=r"Calibrated ($\alpha g = 1.00$, zero leak)")
    ax.plot(lags_b, xcf_b["over"], "^-", color=C_RED, lw=2.1, ms=6.5, label=r"Over-scaled ($\alpha g = 1.45$, leak $-0.45$)")
    ax.annotate(
        f"Exact lag d = {d} spike\n(linear in 1 - WFSfact·g)",
        xy=(d, xcf_b["under"][1]),
        xytext=(d + 1.6, xcf_b["under"][1] * 0.88),
        arrowprops=dict(arrowstyle="->", color=C_TRUE, lw=1.3),
        fontsize=8.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_GRAY, alpha=0.9),
    )
    ax.text(
        9.95, -0.34,
        "Lags k >= 2 shown (k = 0..1 reflects\ninstantaneous feedback u[t] <- w[t])",
        ha="right", va="bottom", fontsize=8.0, color="#555555", style="italic",
    )
    ax.set_xticks(lags_b)
    ax.set_ylim(-0.37, 0.35)
    ax.set_title(r"(b) Causal Step-Leakage Spike: $\mathrm{Corr}(\Delta^2\mathrm{OL}_\alpha[t],\,\Delta^2 u[t-k])$")
    ax.set_xlabel("Lag k [frames]")
    ax.set_ylabel("Cross-correlation")
    ax.legend(loc="upper right", framealpha=0.93, fontsize=8.4)

    # (c) modalwhite residual ACF rho_w(k)
    ax = axes[1, 0]
    lags_c = np.arange(1, 13)
    ax.axvspan(0.5, d - 0.5, color="#E8F4FA", alpha=0.65, label=f"Causal MA({d-1}) zone (k < d)")
    ax.axvline(d, color=C_GRAY, ls="--", lw=1.2)
    ax.axhline(0, color=C_TRUE, lw=0.9)
    ax.axhline(0.08, color=C_ORANGE, ls=":", lw=1.1, alpha=0.85)
    ax.axhline(-0.08, color=C_RED, ls=":", lw=1.1, alpha=0.85)
    ax.plot(lags_c, mw_cases["under"]["rho_w_vw"][1:13], "o-", color=C_ORANGE, lw=2.0, ms=5.5,
            label=rf"Under-scaled ($\alpha g=0.65$): $\rho(d)={mw_cases['under']['rho_d_vw']:+.2f}$, $\tilde{{Q}}={mw_cases['under']['Q_vw']:.0f}$")
    ax.plot(lags_c, mw_cases["cal"]["rho_w_vw"][1:13], "s-", color=C_OK, lw=2.3, ms=5.8,
            label=rf"Calibrated ($\alpha g=1.00$): $\rho(d)={mw_cases['cal']['rho_d_vw']:+.2f}$, $\tilde{{Q}}={mw_cases['cal']['Q_vw']:.1f}$")
    ax.plot(lags_c, mw_cases["over"]["rho_w_vw"][1:13], "^-", color=C_RED, lw=2.0, ms=5.5,
            label=rf"Over-scaled ($\alpha g=1.45$): $\rho(d)={mw_cases['over']['rho_d_vw']:+.2f}$, $\tilde{{Q}}={mw_cases['over']['Q_vw']:.0f}$")
    ax.text(12.2, 0.095, "modalwhite 0x1 (lag)", ha="right", fontsize=8.0, color="#9C6000", fontweight="bold")
    ax.text(12.2, -0.115, "modalwhite 0x2 (ringing)", ha="right", fontsize=8.0, color=C_RED, fontweight="bold")
    ax.set_xticks(lags_c)
    ax.set_ylim(-0.33, 0.56)
    ax.set_title(r"(c) Closed-Loop modalwhite Residual ACF $\rho_w(k)$ (Predictive Ctrl)")
    ax.set_xlabel("Lag k [frames]")
    ax.set_ylabel(r"WFS residual ACF $\rho_w(k)$")
    ax.legend(loc="upper right", framealpha=0.93, fontsize=8.3)

    # (d) modalwhite & PSOL leakage sweep vs alpha * g_true
    ax = axes[1, 1]
    ax.axvline(1.0, color=C_OK, ls="--", lw=1.4)
    ax.axhline(0.0, color=C_TRUE, lw=0.85)
    l1 = ax.plot(mult_grid, rho_d_vals, "o-", color=C_BLUE, lw=2.2, ms=5.2, label=r"modalwhite $\rho_w(d)$ (left axis)")
    l2 = ax.plot(mult_grid, leak_d_vals, "s--", color=C_ORANGE, lw=2.0, ms=4.8,
                 label=r"PSOL leak $\mathrm{Corr}(\Delta^2\mathrm{OL}_\alpha,\Delta^2 u_{t-d})$ (left)")
    ax.set_xlabel(r"Optical-gain scale ratio $\mathrm{WFSfact}\cdot g_{\mathrm{true}}$")
    ax.set_ylabel("Lag-d correlation", color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_ylim(-0.32, 0.44)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l3 = ax2.semilogy(mult_grid, q_vals, "^-", color=C_PURPLE, lw=2.1, ms=5.2, label=r"modalwhite Bartlett $\tilde{Q}$ (right log)")
    ax2.axhline(1.0, color=C_PURPLE, ls=":", lw=1.1, alpha=0.8)
    ax2.set_ylabel(r"Bartlett whiteness $\tilde{Q}$ (null = 1)", color=C_PURPLE)
    ax2.tick_params(axis="y", labelcolor=C_PURPLE)
    ax2.set_ylim(0.6, 1200)

    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper right", framealpha=0.93, fontsize=8.2)
    ax.annotate(
        "Zero crossing &\nwhiteness minimum\nat WFSfact = 1/g_true",
        xy=(1.0, 0.0),
        xytext=(0.74, -0.25),
        arrowprops=dict(arrowstyle="->", color=C_OK, lw=1.4),
        fontsize=8.3,
        color=C_OK,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_OK, alpha=0.9),
    )
    ax.set_title(r"(d) modalwhite & PSOL Consistency vs $\mathrm{WFSfact}\cdot g_{\mathrm{true}}$")

    fig.suptitle(
        "PSOL Step-Leakage Signature at Hardware Lag d and Visibility in modalwhite",
        fontsize=13.5,
        fontweight="bold",
    )
    out_path = out_dir / "fig1_step_leakage_anatomy.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# =============================================================================
# Figure 2: PEM Cost Landscape, Scaling Trap, PSD View & Exact Bias Decomposition
# =============================================================================

def make_figure2(out_dir: Path, bench: dict) -> Path:
    rng = np.random.default_rng(202)
    g_true = 0.65
    d = 3
    n_t = 16000
    phi = generate_turbulence(n_t, n_modes=1, model="von_karman", rms_nm=200.0, wind_hz=12.0, rng=rng)
    # Use moderate-gain integrator so Delta^2 WFS-unit PEM bowl has crisp, easily visible curvature
    tel = simulate_closed_loop(
        phi, g_true=g_true, wfsfact_loop=1.0, tau=float(d), controller="integrator",
        int_gain=0.45, noise_rms_nm=6.0, rng=rng,
    )
    w_s = tel.w[64:, 0] - np.mean(tel.w[64:, 0])
    y_s = tel.y_dm[64:, 0] - np.mean(tel.y_dm[64:, 0])
    f2 = diff_filter(2)

    # --- Panel (a): Scaling trap Var(Delta^2 OL_alpha) vs WFS-unit PEM Var(Delta^2(w + g y)) ---
    g_grid_a = np.linspace(0.25, 1.35, 121)
    fw2 = apply_fir_whitener(w_s, f2)
    fy2 = apply_fir_whitener(y_s, f2)
    cost_wfs = np.array([np.var(fw2 + g * fy2) for g in g_grid_a])
    cost_ol = np.array([np.var(fy2 + (1.0 / g) * fw2) for g in g_grid_a])
    g_min_wfs = float(g_grid_a[np.argmin(cost_wfs)])
    g_min_ol = float(g_grid_a[np.argmin(cost_ol)])

    # --- Panel (b): PEM cost J_F(g)/J_F(g_true) across whitening filters + joint AR(6) ---
    g_grid_b = np.linspace(-0.05, 1.30, 80)
    curves_b = {}
    for name, fc in [("Raw (F = 1)", diff_filter(0)), ("Delta^1", diff_filter(1)), ("Delta^2", diff_filter(2))]:
        fw = apply_fir_whitener(w_s, fc)
        fy = apply_fir_whitener(y_s, fc)
        vals = np.array([np.var(fw + g * fy) for g in g_grid_b])
        v_true = float(np.var(fw + g_true * fy))
        curves_b[name] = vals / v_true

    vals_ar6 = []
    for g in g_grid_b:
        ol_g = w_s + g * y_s
        fc6 = fit_ar_whitener(ol_g, order=6, ridge=1e-6)[0]
        vals_ar6.append(float(np.var(apply_fir_whitener(ol_g, fc6))))
    ol_tr = w_s + g_true * y_s
    v_ar6_true = float(np.var(apply_fir_whitener(ol_tr, fit_ar_whitener(ol_tr, order=6, ridge=1e-6)[0])))
    curves_b["Joint AR(6) (p >= d)"] = np.array(vals_ar6) / v_ar6_true

    # --- Panel (c): PSD decomposition (turb vs noise-driven DM jitter) before/after Delta^2 ---
    pred_c = fit_dstep_ar_predictor(phi + rng.standard_normal(phi.shape) * (10.0 / g_true), tau=float(d), order=8, ridge=2e-3)
    tel_n = simulate_closed_loop(np.zeros_like(phi), g_true=g_true, wfsfact_loop=1.0, tau=float(d), controller="predictive",
                                 pred_coeffs=pred_c, noise_rms_nm=10.0, rng=np.random.default_rng(2))
    fs = 1000.0
    freqs, p_phi = signal.welch(phi[200:, 0], fs=fs, nperseg=1024)
    _, p_un = signal.welch(tel_n.y_dm[200:, 0], fs=fs, nperseg=1024)
    h_d2_sq = (2.0 * np.sin(np.pi * freqs / fs)) ** 4

    # --- Panel (d): Ensemble bias decomposition from benchmark_results.json ---
    bd = bench["bias_decomposition_d3"]
    names_d = list(bd.keys())
    short_names = ["Raw\n(p=0)", r"$\Delta^1$" + "\n(p=1)", r"$\Delta^2$" + "\n(p=2)", "AR(2)\n(p=2)",
                   r"$\Delta^3$" + "\n(p=3)", "AR(3)\n(p=3)", "AR(4)\n(p=4)"]
    b_turb = np.array([bd[k]["b_turb"] / g_true * 100.0 for k in names_d])
    b_noise = np.array([bd[k]["b_noise"] / g_true * 100.0 for k in names_d])

    # --- Plot 2x2 ---
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), constrained_layout=True)

    # (a) Scaling trap with clear dual-scale readability
    ax = axes[0, 0]
    ax.axvline(g_true, color=C_TRUE, ls="--", lw=1.4, label=rf"True $g_{{\mathrm{{true}}}} = {g_true:.2f}$")
    exc_wfs = 100.0 * (cost_wfs / np.min(cost_wfs) - 1.0)
    exc_ol = 100.0 * (cost_ol / np.min(cost_ol) - 1.0)
    l1 = ax.plot(g_grid_a, exc_wfs, color=C_BLUE, lw=2.4,
                 label=rf"WFS-unit PEM $\mathrm{{Var}}(\Delta^2(w+g u_{{t-d}}))$ ($\hat{{g}}={g_min_wfs:.2f}$, left %)")
    ax.plot(g_min_wfs, 0.0, "*", color=C_BLUE, ms=13, zorder=6)
    ax.set_ylabel("WFS-unit PEM excess variance [%]", color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_ylim(-2.5, max(float(np.max(exc_wfs)) * 1.35, 25.0))

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    l2 = ax_r.plot(g_grid_a, exc_ol, color=C_RED, ls="-.", lw=2.2,
                   label=rf"Naive PSOL min-var $\mathrm{{Var}}(\Delta^2\mathrm{{OL}}_{{1/g}})$ ($\hat{{g}}={g_min_ol:.2f}$!, right %)")
    ax_r.plot(g_min_ol, 0.0, "*", color=C_RED, ms=13, zorder=6)
    ax_r.set_ylabel("Naive Var(OL) excess variance [%]", color=C_RED)
    ax_r.tick_params(axis="y", labelcolor=C_RED)
    ax_r.set_ylim(-15, 240)
    ax_r.annotate(
        "Scaling trap!\n" + r"$\alpha=1/g$ scales $\phi$ & $n$" + "\nby " + r"$1/g^2 \Rightarrow \hat{g}$ biased HIGH",
        xy=(g_min_ol, 5.0),
        xytext=(1.04, 145.0),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
        fontsize=8.4,
        color=C_RED,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_RED, alpha=0.92),
    )
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", framealpha=0.93, fontsize=8.1)
    ax.set_title("(a) Scaling Trap: Naive Var(OL) vs Proper WFS-Unit PEM")
    ax.set_xlabel(r"Candidate optical gain $g = 1/\mathrm{WFSfact}$")

    # (b) Cost curve vs whitening order (zoomed cleanly around valley)
    ax = axes[0, 1]
    ax.axvline(g_true, color=C_TRUE, ls="--", lw=1.4, label=rf"True $g_{{\mathrm{{true}}}} = {g_true:.2f}$")
    styles = [
        ("Raw (F = 1)", C_RED, "-."),
        ("Delta^1", C_ORANGE, "--"),
        ("Delta^2", C_BLUE, "-"),
        ("Joint AR(6) (p >= d)", C_PURPLE, ":"),
    ]
    for name, col, ls in styles:
        y = curves_b[name]
        gm = float(g_grid_b[np.argmin(y)])
        ax.plot(g_grid_b, y, color=col, ls=ls, lw=2.3, label=f"{name}  (min at {gm:+.2f})")
        ax.plot(gm, float(np.min(y)), "o", color=col, ms=6.8, zorder=5)
    ax.annotate(
        "Joint AR(6) absorbs lag-d\nstep -> flat Szego valley\ncollapsing to g ~ 0!",
        xy=(0.0, float(np.min(curves_b["Joint AR(6) (p >= d)"]))),
        xytext=(0.24, 1.50),
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.3),
        fontsize=8.2,
        color="#7A2E5C",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_PURPLE, alpha=0.92),
    )
    ax.set_ylim(0.0, 2.05)
    ax.set_title("(b) PEM Cost Valley vs Whitening Filter (Von Karman, d = 3)")
    ax.set_xlabel(r"Candidate optical gain $g$")
    ax.set_ylabel(r"Relative prediction-error variance $J(g)/J(g_{\mathrm{true}})$")
    ax.legend(loc="upper right", framealpha=0.93, fontsize=8.3)

    # (c) PSD view of whitening (full dynamic range showing orange peak & blue crossover)
    ax = axes[1, 0]
    m = freqs >= 1.5
    ax.loglog(freqs[m], p_phi[m], color=C_TRUE, ls="--", lw=1.7, alpha=0.65, label=r"Raw $\phi$ (turbulence)")
    ax.loglog(freqs[m], p_un[m], color=C_OK, ls="--", lw=1.6, alpha=0.70, label=r"Raw $u_{\mathrm{noise}}$ (loop-fed WFS noise)")
    ax.loglog(freqs[m], (p_phi * h_d2_sq)[m], color=C_ORANGE, lw=2.2, label=r"Whitened $\Delta^2 \phi$ ($\propto \omega^4 S_\phi$)")
    ax.loglog(freqs[m], (p_un * h_d2_sq)[m], color=C_BLUE, lw=2.4, label=r"Whitened $\Delta^2 u_{\mathrm{noise}}$ (uncorr. with $\phi$!)")
    ax.axvspan(45, 500, color="#E3F2FD", alpha=0.45)
    ax.text(155, 8e2, "High-f band:\n" + r"$\Delta^2 u_{\mathrm{noise}} \gg \Delta^2\phi$" + "\n(passive pseudo-probe!)",
            ha="center", fontsize=8.7, color=C_BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_BLUE, alpha=0.88))
    ax.set_xlim(1.5, 500)
    ax.set_ylim(1e-6, 2e5)
    ax.set_title(r"(c) Spectral Mechanism: Why $\Delta^2$ Crushes Turbulence Bias")
    ax.set_xlabel("Temporal frequency [Hz]")
    ax.set_ylabel(r"PSD [$\mathrm{nm}^2/\mathrm{Hz}$]")
    ax.legend(loc="lower left", framealpha=0.93, fontsize=8.2)

    # (d) Exact bias decomposition bar chart (full y-range, zero clipping)
    ax = axes[1, 1]
    x = np.arange(len(names_d))
    w = 0.36
    ax.axvspan(-0.5, 3.5, color="#E8F8F2", alpha=0.55)
    ax.axvspan(3.5, len(names_d) - 0.5, color="#FDECEA", alpha=0.55)
    ax.axvline(3.5, color=C_RED, ls="--", lw=1.3)
    ax.axhline(0, color=C_TRUE, lw=0.9)
    ax.bar(x - w / 2, b_turb, width=w, color=C_ORANGE, edgecolor="#7A5200", lw=0.7, label=r"Turbulence bias $B_{\mathrm{turb}} / g_{\mathrm{true}}$")
    ax.bar(x + w / 2, b_noise, width=w, color=C_PURPLE, edgecolor="#6E2C52", lw=0.7, label=r"Noise-feedback bias $B_{\mathrm{noise}} / g_{\mathrm{true}}$")
    ax.text(1.5, 96, r"Safe zone ($p < d = 3$): $\mathbb{E}[B_{\mathrm{noise}}] = 0$", ha="center", fontsize=8.8, fontweight="bold", color=C_OK)
    ax.text(5.0, 96, r"Danger ($p \geq d$): $B_{\mathrm{noise}} \neq 0$!", ha="center", fontsize=8.8, fontweight="bold", color=C_RED)
    # Add concise percentage labels on key bars
    for i, (bt, bn) in enumerate(zip(b_turb, b_noise)):
        if abs(bt) > 10:
            ax.text(i - w / 2, bt - 7 if bt < 0 else bt + 4, f"{bt:+.0f}%", ha="center", va="top" if bt < 0 else "bottom", fontsize=7.6, color="#7A5200", fontweight="bold")
        if abs(bn) > 10:
            ax.text(i + w / 2, bn - 7 if bn < 0 else bn + 4, f"{bn:+.0f}%", ha="center", va="top" if bn < 0 else "bottom", fontsize=7.6, color="#6E2C52", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylim(-195, 118)
    ax.set_title(r"(d) Exact Bias Decomposition ($\hat{g}-g_{\mathrm{true}} = B_{\mathrm{turb}} + B_{\mathrm{noise}}$, 20-trial mean)")
    ax.set_ylabel(r"Relative bias [% of $g_{\mathrm{true}}$]")
    ax.legend(loc="lower left", framealpha=0.93, fontsize=8.3)

    fig.suptitle(
        "Closed-Loop PEM Geometry, Temporal Whitening, and Exact Bias Decomposition (d = 3 frames)",
        fontsize=13.5,
        fontweight="bold",
    )
    out_path = out_dir / "fig2_pem_cost_and_whitening.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# =============================================================================
# Figure 3: Passive PSOL/PEM vs Exogenous IV Across Regimes, SNR, Latency & Modes
# =============================================================================

def make_figure3(out_dir: Path, bench: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), constrained_layout=True)

    # --- (a) Turbulence & Controller Regimes (d = 3, sigma_n = 10 nm) ---
    ax = axes[0, 0]
    mc = bench["mc_turbulence_controller"]
    regimes = list(mc.keys())
    reg_short = ["AR(1)\n+ Int", "AR(2)\n+ Int", "VonKarm\n+ Int", "AR(2)\n+ Pred", "VonKarm\n+ Pred"]
    methods = [
        ("diff1", r"Passive $\Delta^1$", C_ORANGE, "o"),
        ("diff2", r"Passive $\Delta^2$", C_BLUE, "s"),
        ("pem_ar2", "Naive AR(2) PEM", C_PURPLE, "v"),
        ("iv_4nm", "Exog. IV (4 nm)", C_OK, "D"),
    ]
    x = np.arange(len(regimes))
    offsets = np.linspace(-0.27, 0.27, len(methods))
    ax.axhline(1.0, color=C_TRUE, ls="--", lw=1.2)
    ax.axhspan(0.95, 1.05, color="#E8F8F2", alpha=0.65, label=r"$\pm 5\%$ target band")
    for (key, label, col, mk), off in zip(methods, offsets):
        means = [mc[r][key]["mean_ratio"] for r in regimes]
        stds = [mc[r][key]["std_ratio"] for r in regimes]
        ax.errorbar(x + off, means, yerr=stds, fmt=mk, color=col, ms=6.2, lw=1.6, capsize=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_short)
    ax.set_ylim(0.0, 1.32)
    ax.set_title(r"(a) Accuracy vs Turbulence & Controller ($d=3$, $\sigma_n=10$ nm)")
    ax.set_ylabel(r"Estimated ratio $\hat{g} / g_{\mathrm{true}}$ (ideal = 1)")
    ax.legend(loc="lower left", ncol=2, framealpha=0.93, fontsize=8.2)

    # --- (b) Bias vs WFS Noise / Star Brightness (Von Karman + Predictive, d = 3) ---
    ax = axes[0, 1]
    snr = bench["snr_sweep"]
    n_vals = np.array([r["noise_rms_nm"] for r in snr])
    x_idx = np.arange(len(n_vals))
    ax.axhline(1.0, color=C_TRUE, ls="--", lw=1.2)
    ax.axhspan(0.95, 1.05, color="#E8F8F2", alpha=0.65)
    for key, label, col, mk, ls in [
        ("diff1", r"Passive $\Delta^1$", C_ORANGE, "o", "--"),
        ("diff2", r"Passive $\Delta^2$", C_BLUE, "s", "-"),
        ("fixed_ar4", "Fixed AR(4) (p >= d)", C_RED, "^", ":"),
        ("iv_4nm", "Exog. IV (4 nm)", C_OK, "D", "-"),
    ]:
        mu = np.array([r[key]["mean_ratio"] for r in snr])
        sd = np.array([r[key]["std_ratio"] for r in snr])
        ax.plot(x_idx, mu, marker=mk, color=col, ls=ls, lw=2.0, ms=5.5, label=label)
        ax.fill_between(x_idx, mu - sd, mu + sd, color=col, alpha=0.12)
    ax.annotate(
        "Bright-star limit (0 nm):\n" + r"even $\Delta^2$ has turb. bias!" + "\n(no loop-noise pseudo-probe)",
        xy=(0, snr[0]["diff2"]["mean_ratio"]),
        xytext=(1.75, 0.08),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3),
        fontsize=8.2,
        color=C_BLUE,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_BLUE, alpha=0.93),
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{v:.0f}" for v in n_vals])
    ax.set_ylim(-0.35, 1.45)
    ax.set_title(r"(b) Star Brightness Sweep: $\hat{g}/g_{\mathrm{true}}$ vs WFS Noise $\sigma_n$")
    ax.set_xlabel(r"WFS measurement noise $\sigma_n$ [nm]  (bright $\rightarrow$ faint)")
    ax.set_ylabel(r"Estimated ratio $\hat{g} / g_{\mathrm{true}}$")
    ax.legend(loc="lower right", framealpha=0.93, fontsize=8.2)

    # --- (c) Latency Regime Limit: d = 2 vs tau = 2.4 vs d = 3 ---
    ax = axes[1, 0]
    lat = bench["latency_comparison"]
    lat_keys = ["d=2", "tau=2.4", "d=3"]
    lat_lbls = [
        "d = 2.0 fr\n" + r"($\lfloor\tau\rfloor=2$, safe $p\leq 1$)",
        r"$\tau$ = 2.4 fr" + "\n" + r"($\lfloor\tau\rfloor=2$, safe $p\leq 1$)",
        "d = 3.0 fr\n" + r"($\lfloor\tau\rfloor=3$, safe $p\leq 2$)",
    ]
    xl = np.arange(len(lat_keys))
    ax.axhline(1.0, color=C_TRUE, ls="--", lw=1.2)
    ax.axhspan(0.95, 1.05, color="#E8F8F2", alpha=0.65)
    for (key, label, col, mk), off in zip(
        [("diff1", r"Passive $\Delta^1$", C_ORANGE, "o"),
         ("diff2", r"Passive $\Delta^2$", C_BLUE, "s"),
         ("iv_4nm", "Exog. IV (4 nm)", C_OK, "D")],
        [-0.2, 0.0, 0.2],
    ):
        means = [lat[k][key]["mean_ratio"] for k in lat_keys]
        stds = [lat[k][key]["std_ratio"] for k in lat_keys]
        means_plot = [max(v, -0.42) for v in means]
        ax.errorbar(xl + off, means_plot, yerr=[s if v >= -0.42 else 0.0 for v, s in zip(means, stds)],
                    fmt=mk, color=col, ms=7.0, lw=1.8, capsize=3.5, label=label)
        for i, v in enumerate(means):
            if v < -0.42:
                ax.annotate(
                    f"off-scale\n({v:+.1f}x!)",
                    xy=(xl[i] + off, -0.42),
                    xytext=(xl[i] + off, -0.17),
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
                    ha="center",
                    fontsize=8.2,
                    color=C_RED,
                    fontweight="bold",
                )
    ax.set_xticks(xl)
    ax.set_xticklabels(lat_lbls, fontsize=9.0)
    ax.set_ylim(-0.50, 1.32)
    ax.set_title(r"(c) Latency Constraint: Safe Whitening Requires $\deg(F) < \lfloor\tau\rfloor$")
    ax.set_ylabel(r"Estimated ratio $\hat{g} / g_{\mathrm{true}}$")
    ax.legend(loc="upper left", framealpha=0.93, fontsize=8.4)

    # --- (d) Per-mode radial OG profile (40 modes) ---
    ax = axes[1, 1]
    rad = bench["radial_og"]
    modes = np.array(rad["modes"])
    g_tr = np.array(rad["g_true"])
    g_d1 = np.array(rad["g_diff1"])
    g_d2 = np.array(rad["g_diff2"])
    g_iv = np.array(rad["g_iv"])
    se_iv = np.array(rad["se_iv"])

    ax.plot(modes, g_tr, color=C_TRUE, lw=2.3, ls="--", label=r"True radial OG $g_{\mathrm{true}}(m)$", zorder=5)
    ax.scatter(modes, g_d1, color=C_ORANGE, s=22, alpha=0.65, marker="o", label=r"Passive $\Delta^1$ (per-mode, biased low)")
    ax.scatter(modes, g_d2, color=C_BLUE, s=24, alpha=0.55, marker="s", label=r"Passive $\Delta^2$ (per-mode, high var.)")
    ax.errorbar(modes, g_iv, yerr=se_iv, fmt="D", color=C_OK, ms=4.0, lw=1.0, capsize=2, alpha=0.9,
                label="Exog. IV (3 nm/mode, unbiased)", zorder=4)
    ax.hlines(rad["g_diff2_lo15"], 0, 14, color=C_BLUE, lw=3.2, zorder=6,
              label=f"Passive $\\Delta^2$ pooled lo-15 ({rad['g_diff2_lo15']:.2f} vs {rad['g_true_lo15_mean']:.2f})")
    ax.axvspan(-0.5, 14.5, color="#E3F2FD", alpha=0.35)
    ax.set_ylim(0.15, 1.25)
    ax.set_xlim(-1, 40)
    ax.set_title("(d) Per-Mode Radial OG (40 Modes): Global/Low-Order vs Full Curve")
    ax.set_xlabel("Spatial mode index m (low-order → high-order)")
    ax.set_ylabel("Optical gain g")
    ax.legend(loc="upper right", framealpha=0.93, fontsize=7.9)

    fig.suptitle(
        "Passive PSOL/PEM vs Exogenous IV (modalog): Bias, Brightness, Latency & Spatial Resolution",
        fontsize=13.5,
        fontweight="bold",
    )
    out_path = out_dir / "fig3_passive_pem_vs_iv_bias.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# =============================================================================
# Figure 4: Live Online Passive Global/Low-Order OG Tracker (12 s, 20 Modes)
# =============================================================================

def make_figure4(out_dir: Path) -> Path:
    exp = run_online_tracking_experiment(seed=4040)
    t = exp["t_sec"]
    g_true = exp["g_true"]
    tels = exp["tels"]
    t_mw = exp["t_mw"]
    mw = exp["mw_series"]
    p_drop = exp["plateau_summary"]["drop_4p5_6p8s"]
    p_surge = exp["plateau_summary"]["surge_10p4_12s"]

    fig, axes = plt.subplots(3, 1, figsize=(12.6, 9.9), sharex=True, constrained_layout=True)

    for ax in axes:
        ax.axvspan(3.0, 6.8, color="#FFF3E0", alpha=0.48)
        ax.axvspan(6.8, 10.0, color="#E8F5E9", alpha=0.30)
        ax.axvspan(10.0, 12.0, color="#FCE4EC", alpha=0.38)

    # --- Panel (a): Tracked Optical Gain g(t) ---
    ax = axes[0]
    ax.plot(t, g_true, color=C_TRUE, ls="--", lw=2.4, label=r"True optical gain $g_{\mathrm{true}}(t)$", zorder=6)
    ax.plot(t, 1.0 / tels["static"].alpha_loop[:, 0], color=C_GRAY, ls=":", lw=2.0, label="Static uncalibrated (WFSfact = 1.25)")
    ax.plot(t, 1.0 / tels["d1"].alpha_loop[:, 0], color=C_ORANGE, lw=2.0,
            label=rf"Passive $\Delta^1$ (0 nm probe; drop {p_drop['d1']['mean_g_est']:.2f}, surge {p_surge['d1']['mean_g_est']:.2f})")
    ax.plot(t, 1.0 / tels["d2"].alpha_loop[:, 0], color=C_BLUE, lw=2.4,
            label=rf"Passive $\Delta^2$ (0 nm probe; drop {p_drop['d2']['mean_g_est']:.2f}, surge {p_surge['d2']['mean_g_est']:.2f})")
    ax.plot(t, 1.0 / tels["iv"].alpha_loop[:, 0], color=C_OK, lw=2.0, alpha=0.92,
            label=rf"Exog. IV (1.8 nm/mode; drop {p_drop['iv']['mean_g_est']:.2f}, surge {p_surge['iv']['mean_g_est']:.2f})")
    ax.text(4.9, 1.48, "Seeing drop (g = 0.40)", ha="center", fontsize=8.8, fontweight="bold", color="#A65E00")
    ax.text(8.4, 1.48, "Improvement ramp", ha="center", fontsize=8.8, fontweight="bold", color="#1B5E20")
    ax.text(11.0, 1.48, "OG surge (1.38)", ha="center", fontsize=8.8, fontweight="bold", color="#880E4F")
    ax.set_ylim(0.25, 2.02)
    ax.set_ylabel(r"Optical gain $g = 1/\mathrm{WFSfact}$")
    ax.set_title("(a) Live Global/Low-Order Optical-Gain Tracking (20 Modes, 1 kHz, 1 s Sliding Window)")
    ax.legend(loc="upper left", ncol=2, framealpha=0.94, fontsize=8.2)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    ax_r.set_ylim(ax.get_ylim())
    g_ticks = [0.4, 0.6, 0.8, 1.0, 1.38]
    ax_r.set_yticks(g_ticks)
    ax_r.set_yticklabels([f"{1.0/g:.2f}" for g in g_ticks])
    ax_r.set_ylabel("WFSfact = 1/g")

    # --- Panel (b): Live Whitened PSOL Step-Leakage Corr(Delta^2 OL, Delta^2 u_{t-d}) ---
    ax = axes[1]
    ax.axhline(0.0, color=C_TRUE, lw=0.95)
    ax.axhspan(-0.025, 0.025, color="#E8F8F2", alpha=0.65, label="PSOL consistency null band (±0.025)")
    ax.plot(t_mw, mw["static"]["psol_leak"], color=C_GRAY, lw=2.1,
            label=rf"Static uncalibrated (drop {p_drop['static']['psol_leak']:+.2f}, surge {p_surge['static']['psol_leak']:+.2f}!)")
    ax.plot(t_mw, mw["d1"]["psol_leak"], color=C_ORANGE, lw=1.9,
            label=rf"Passive $\Delta^1$ (biased low g → negative leak {p_surge['d1']['psol_leak']:+.2f})")
    ax.plot(t_mw, mw["d2"]["psol_leak"], color=C_BLUE, lw=2.4,
            label=rf"Passive $\Delta^2$ (drop {p_drop['d2']['psol_leak']:+.3f}, surge {p_surge['d2']['psol_leak']:+.3f} — consistent!)")
    ax.plot(t_mw, mw["iv"]["psol_leak"], color=C_OK, lw=1.9, alpha=0.92,
            label=rf"Exog. IV (drop {p_drop['iv']['psol_leak']:+.3f}, surge {p_surge['iv']['psol_leak']:+.3f})")
    ax.set_ylim(-0.38, 0.25)
    ax.set_ylabel(r"$\mathrm{Corr}(\Delta^2\mathrm{OL}, \Delta^2 u_{t-d})$")
    ax.set_title("(b) Live PSOL Step-Leakage Consistency Metric (Zero = Exact DM Cancellation)")
    ax.legend(loc="lower left", ncol=2, framealpha=0.94, fontsize=8.1)

    # --- Panel (c): Closed-loop Sky Residual WFE RMS [nm] ---
    ax = axes[2]
    ax.plot(t_mw, mw["static"]["wfe_nm"], color=C_GRAY, lw=2.2,
            label=rf"Static uncalibrated (drop {p_drop['static']['sky_wfe_nm']:.1f} nm, surge {p_surge['static']['sky_wfe_nm']:.1f} nm!)")
    ax.plot(t_mw, mw["d1"]["wfe_nm"], color=C_ORANGE, lw=1.9,
            label=rf"Passive $\Delta^1$ (drop {p_drop['d1']['sky_wfe_nm']:.1f} nm, surge {p_surge['d1']['sky_wfe_nm']:.1f} nm)")
    ax.plot(t_mw, mw["d2"]["wfe_nm"], color=C_BLUE, lw=2.5,
            label=rf"Passive $\Delta^2$ (0 nm probe; drop {p_drop['d2']['sky_wfe_nm']:.1f} nm, surge {p_surge['d2']['sky_wfe_nm']:.1f} nm)")
    ax.plot(t_mw, mw["iv"]["wfe_nm"], color=C_OK, lw=2.0,
            label=rf"Exog. IV (1.8 nm/mode = 8.0 nm quad.; drop {p_drop['iv']['sky_wfe_nm']:.1f} nm, surge {p_surge['iv']['sky_wfe_nm']:.1f} nm)")
    ax.set_xlim(0.4, 11.8)
    ax.set_ylim(14.0, max(50.0, float(np.max(mw["static"]["wfe_nm"])) * 1.18))
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("20-mode sky residual WFE [nm]")
    ax.set_title("(c) On-Sky Residual Wavefront Error RMS (20 Low-Order Modes, Leaky Integrator)")
    ax.legend(loc="upper left", ncol=2, framealpha=0.94, fontsize=8.1)

    fig.suptitle(
        "Live Closed-Loop Prototype: Passive Global/Low-Order WFSfact Tracking under OG Drop & Surge",
        fontsize=13.5,
        fontweight="bold",
    )
    out_path = out_dir / "fig4_online_passive_tracker.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PSOL/PEM diagnostic figures.")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Output directory")
    parser.add_argument("--recompute-bench", action="store_true", help="Re-run benchmark suite")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bench_path = args.out_dir / "benchmark_results.json"
    if args.recompute_bench or not bench_path.exists():
        bench = run_benchmark_suite()
        bench_path.write_text(json.dumps(bench, indent=2))
    else:
        bench = json.loads(bench_path.read_text())

    p1 = make_figure1(args.out_dir)
    print(f"Wrote {p1}")
    p2 = make_figure2(args.out_dir, bench)
    print(f"Wrote {p2}")
    p3 = make_figure3(args.out_dir, bench)
    print(f"Wrote {p3}")
    p4 = make_figure4(args.out_dir)
    print(f"Wrote {p4}")


if __name__ == "__main__":
    main()
