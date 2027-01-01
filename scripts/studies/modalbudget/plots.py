# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Publication-grade figure generators for the standalone modalbudget_report technical study."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from astropy.io import fits
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {
    "phot": "#2563eb",
    "ron": "#06b6d4",
    "lag_pred": "#f97316",
    "dc_leak": "#eab308",
    "vib": "#dc2626",
    "tot_sky": "#0f172a",
    "nopf": "#64748b",
    "colored_gap": "#f59e0b",
    "petal": "#8b5cf6",
    "dc_ncpa": "#ec4899",
    "mid_oob": "#94a3b8",
    "fitting": "#cbd5e1",
    "closure": "#1d4ed8",
    "emp_fish": "#047857",
    "rho_d": "#b45309",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _extract_mode_kxy_halfplane(cm_path: Path, dm_diam: float) -> tuple[np.ndarray, np.ndarray]:
    """Extract zero-redundancy right half-plane (kx >= 0) spatial frequencies [cyc/pupil]."""
    cm = np.asarray(fits.getdata(cm_path), dtype=np.float64)  # [Nmodes, ny, nx]
    nm, ny, nx = cm.shape
    pad = 4 * max(ny, nx)
    fx = np.fft.fftfreq(pad) * float(nx) / max(dm_diam, 1e-6)
    fy = np.fft.fftfreq(pad) * float(ny) / max(dm_diam, 1e-6)
    kx = np.zeros(nm, dtype=np.float64)
    ky = np.zeros(nm, dtype=np.float64)
    for mi in range(nm):
        sp = np.abs(np.fft.fft2(cm[mi], s=(pad, pad)))
        sp[0, 0] = 0.0
        iy, ix = np.unravel_index(int(np.argmax(sp)), sp.shape)
        ux, uy = float(fx[ix]), float(fy[iy])
        # Fold conjugate mirror (-kx, -ky) onto right half-plane (kx > 0, or kx == 0 and ky >= 0)
        if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < -1e-6):
            ux, uy = -ux, -uy
        kx[mi] = ux
        ky[mi] = uy
    return kx, ky


def plot_fig1_synthetic_validation(out_dir: Path, study: dict[str, Any]) -> Path:
    """2x2 validation of C cacao-modalbudget-replay on 64-mode 5-phase synthetic ground truth."""
    _apply_pub_style()
    syn = study["synthetic"]
    tr = syn["trace"]
    t = np.asarray(tr["t_s"], dtype=np.float64)
    est_tot = np.asarray(tr["est_tot"], dtype=np.float64)
    est_phot = np.asarray(tr["est_phot"], dtype=np.float64)
    est_ron = np.asarray(tr["est_ron"], dtype=np.float64)
    est_lag = np.asarray(tr["est_lag"], dtype=np.float64)
    est_dc = np.asarray(tr["est_dc"], dtype=np.float64)
    est_vib = np.asarray(tr["est_vib"], dtype=np.float64)
    gt_tot = np.asarray(tr["gt_tot"], dtype=np.float64)
    gt_phot = np.asarray(tr["gt_phot"], dtype=np.float64)
    gt_ron = np.asarray(tr["gt_ron"], dtype=np.float64)
    gt_lag = np.asarray(tr["gt_lag"], dtype=np.float64)
    gt_vib = np.asarray(tr["gt_vib"], dtype=np.float64)
    clos = np.asarray(tr["closure"], dtype=np.float64)
    ef = np.asarray(tr["emp_vs_fisher"], dtype=np.float64)
    rhod = np.asarray(tr["wfs_rho_d"], dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=180)
    fig.subplots_adjust(left=0.065, right=0.94, top=0.90, bottom=0.07, hspace=0.33, wspace=0.24)
    fig.suptitle(
        "C Engine Validation (cacao-modalbudget-replay): 64-Mode 1 kHz Block-EOF Closed-Loop Ground Truth",
        fontsize=12.2,
        fontweight="bold",
        y=0.965,
    )

    phase_spans = [
        (8.0, 12.0, "#fff7ed", "2.4× Wind\nGust"),
        (12.0, 16.0, "#fef2f2", "28/53 Hz\nVib Burst"),
        (16.0, 21.0, "#eff6ff", "2.5× Flux\nDrop"),
        (21.0, 26.0, "#fefce8", "Unmodeled\nOG = 0.60"),
    ]

    # (0, 0) Stacked variance vs exact ground truth
    ax = axes[0, 0]
    for x0, x1, fc, lbl in phase_spans:
        ax.axvspan(x0, x1, color=fc, alpha=0.65, zorder=0)
    ax.stackplot(
        t,
        est_phot,
        est_ron,
        est_lag,
        est_dc,
        est_vib,
        labels=["Photon", "RON", "Lag / Pred", "DC / Leak", "Vibration"],
        colors=[COLORS["phot"], COLORS["ron"], COLORS["lag_pred"], COLORS["dc_leak"], COLORS["vib"]],
        alpha=0.86,
        zorder=2,
    )
    ax.plot(t, est_tot, color=COLORS["tot_sky"], lw=1.6, label="Est Total Sky", zorder=4)
    ax.plot(t, gt_tot, color="#111827", lw=1.8, ls="--", label="Exact GT Total", zorder=5)
    ymax = max(float(np.max(gt_tot)), float(np.max(est_tot))) * 1.28
    ax.set_xlim(0.0, 26.0)
    ax.set_ylim(0.0, ymax)
    for x0, x1, _fc, lbl in phase_spans:
        ax.text(
            0.5 * (x0 + x1),
            ymax * 0.96,
            lbl,
            ha="center",
            va="top",
            fontsize=6.9,
            fontweight="bold",
            color="#334155",
        )
    ax.set_ylabel("On-Sky Residual Variance [nm$^2$]")
    ax.set_xlabel("Time [s]")
    ax.set_title("Stacked C Telemetry Estimate vs. Exact Superposition Ground Truth")
    ax.grid(alpha=0.22, lw=0.6)
    ax.legend(
        loc="upper left",
        ncol=1,
        framealpha=0.92,
        fontsize=6.4,
        handlelength=1.4,
        labelspacing=0.26,
        borderpad=0.35,
    )

    # (0, 1) Per-component RMS (Est solid vs GT dashed)
    ax = axes[0, 1]
    for x0, x1, fc, _ in phase_spans:
        ax.axvspan(x0, x1, color=fc, alpha=0.55, zorder=0)
    comps = [
        ("Total", est_tot, gt_tot, COLORS["tot_sky"], 1.8),
        ("Photon", est_phot, gt_phot, COLORS["phot"], 1.5),
        ("RON", est_ron, gt_ron, COLORS["ron"], 1.4),
        ("Lag/Pred", est_lag, gt_lag, COLORS["lag_pred"], 1.5),
        ("Vib", est_vib, gt_vib, COLORS["vib"], 1.4),
    ]
    for lbl, ev, gv, col, lw in comps:
        ax.plot(t, np.sqrt(np.maximum(ev, 0.0)), color=col, lw=lw, label=f"{lbl} (C Est)")
        ax.plot(t, np.sqrt(np.maximum(gv, 0.0)), color=col, lw=lw * 0.85, ls="--", alpha=0.85)
    ax.plot([], [], color="#475569", lw=1.3, ls="--", label="Exact GT (dashed)")
    ax.set_xlim(0.0, 26.0)
    ax.set_ylim(0.0, float(np.max(np.sqrt(np.maximum(gt_tot, 0.0)))) * 1.24)
    ax.set_ylabel("On-Sky Residual RMS [nm]")
    ax.set_xlabel("Time [s]")
    ax.set_title("Component RMS Tracking Accuracy (Solid = C Est, Dashed = Exact GT)")
    ax.grid(alpha=0.22, lw=0.6)
    ax.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=7.0)

    # (1, 0) Per-mode steady-state scatter [4..8 s]
    ax = axes[1, 0]
    pm = syn["per_mode_ss"]
    corr = syn["per_mode_corr"]
    gt_t = np.asarray(pm["gt_tot"], dtype=np.float64)
    es_t = np.asarray(pm["est_tot"], dtype=np.float64)
    gt_p = np.asarray(pm["gt_phot"], dtype=np.float64)
    es_p = np.asarray(pm["est_phot"], dtype=np.float64)
    gt_l = np.asarray(pm["gt_lag"], dtype=np.float64)
    es_l = np.asarray(pm["est_lag"], dtype=np.float64)
    mx = max(float(np.max(gt_t)), float(np.max(es_t))) * 1.12
    ax.plot([0.0, mx], [0.0, mx], color="#64748b", lw=1.1, ls="--", label="1:1 Identity")
    ax.scatter(gt_t, es_t, s=26, color=COLORS["tot_sky"], alpha=0.85, label=f"Total ($r={corr['tot_r']:.3f}$)")
    ax.scatter(gt_p, es_p, s=22, marker="s", color=COLORS["phot"], alpha=0.82, label=f"Photon ($r={corr['phot_r']:.3f}$)")
    rss_l_est = math.sqrt(float(np.sum(es_l**2)))
    rss_l_gt = math.sqrt(float(np.sum(gt_l**2)))
    ax.scatter(
        gt_l,
        es_l,
        s=24,
        marker="^",
        color=COLORS["lag_pred"],
        alpha=0.78,
        label=f"Lag+DC (RSS {rss_l_est:.1f} vs {rss_l_gt:.1f} nm)",
    )
    ax.set_xlim(0.0, mx)
    ax.set_ylim(0.0, mx)
    ax.set_xlabel("Exact Per-Mode Ground-Truth RMS [nm] (Nominal 4–8 s)")
    ax.set_ylabel("C Estimated Per-Mode RMS [nm]")
    ax.set_title("Per-Mode Accuracy Across All 64 Controlled Modes")
    ax.grid(alpha=0.22, lw=0.6)
    ax.legend(loc="upper left", framealpha=0.92)

    # (1, 1) Model-health guards: Closure, Emp/Fisher, wfs_rho_d
    ax = axes[1, 1]
    for x0, x1, fc, _ in phase_spans:
        ax.axvspan(x0, x1, color=fc, alpha=0.55, zorder=0)
    ax.axhline(1.0, color="#64748b", lw=0.9, ls=":")
    ax.axhspan(0.95, 1.05, color="#e2e8f0", alpha=0.35, zorder=1)
    l1 = ax.plot(t, clos, color=COLORS["closure"], lw=1.5, label="Linear Closure WFS_obs/WFS_mod")
    l2 = ax.plot(t, ef, color=COLORS["emp_fish"], lw=1.5, ls="--", label="Emp HF / Nominal Fisher")
    ax.set_xlim(0.0, 26.0)
    ax.set_ylim(0.55, max(2.2, float(np.percentile(ef, 99)) * 1.12))
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Dimensionless Ratio")
    ax.grid(alpha=0.22, lw=0.6)
    ax_r = ax.twinx()
    ax_r.axhline(0.0, color=COLORS["rho_d"], lw=0.7, ls=":", alpha=0.6)
    l3 = ax_r.plot(t, rhod, color=COLORS["rho_d"], lw=1.35, alpha=0.9, label="WFS lag-$d$ $\\rho(d)$")
    ax_r.set_ylabel("WFS lag-$d$ $\\rho(d)$", color=COLORS["rho_d"])
    ax_r.tick_params(axis="y", colors=COLORS["rho_d"])
    ax_r.set_ylim(-0.18, 0.28)
    ax.set_title("Model-Health Guards & Unmodeled Optical-Gain Alarm (t ≥ 21 s)")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", framealpha=0.92, fontsize=7.0)

    out_p = out_dir / "fig1_synthetic_validation.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return out_p


def plot_fig2_4regime_comparison(out_dir: Path, study: dict[str, Any]) -> Path:
    """2x2: 4-regime stacked telemetry breakdown vs No-PF (top) + Full GT reconciliation (bottom)."""
    _apply_pub_style()
    regs = study["regimes"]
    x = np.arange(len(regs), dtype=np.float64)
    xlabels = [f"{r['short_label']}\n({r['regime_desc']})" for r in regs]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=180)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.90, bottom=0.09, hspace=0.36, wspace=0.22)
    fig.suptitle(
        "AO3k + SCExAO 4-Regime Comparison: Telemetry Variance Breakdown vs. Full Pupil Ground Truth",
        fontsize=12.2,
        fontweight="bold",
        y=0.965,
    )

    for ci, stg in enumerate((1, 2)):
        sk = f"stage{stg}"
        st_title = "Stage 1 — AO3k NIR PyWFS (2301 m @ 1 kHz)" if stg == 1 else "Stage 2 — SCExAO Vis PyWFS (1232 m @ 2 kHz)"

        # Top row: Stacked telemetry variance vs counterfactual No-PF
        ax = axes[0, ci]
        phot_v = np.array([r["stages"][sk]["phot_nm"] ** 2 for r in regs])
        ron_v = np.array([r["stages"][sk]["ron_nm"] ** 2 for r in regs])
        lag_v = np.array([r["stages"][sk]["lag_pred_nm"] ** 2 for r in regs])
        dc_v = np.array([r["stages"][sk]["dc_leak_nm"] ** 2 for r in regs])
        vib_v = np.array([r["stages"][sk]["vib_nm"] ** 2 for r in regs])
        tot_nm = np.array([r["stages"][sk]["tot_sky_nm"] for r in regs])
        nopf_v = np.array([r["stages"][sk]["nopf_tot_nm"] ** 2 for r in regs])
        nopf_nm = np.array([r["stages"][sk]["nopf_tot_nm"] for r in regs])
        pf_red = np.array([r["stages"][sk]["pf_var_red_pct"] for r in regs])

        w = 0.42
        b0 = np.zeros_like(x)
        for vals, lbl, col in (
            (phot_v, "Photon", COLORS["phot"]),
            (ron_v, "Readout", COLORS["ron"]),
            (lag_v, "Lag / Pred", COLORS["lag_pred"]),
            (dc_v, "DC / Leak", COLORS["dc_leak"]),
            (vib_v, "Vibration", COLORS["vib"]),
        ):
            ax.bar(x - w * 0.52, vals, width=w, bottom=b0, color=col, alpha=0.88, label=lbl)
            b0 = b0 + vals
        ax.bar(
            x + w * 0.52,
            nopf_v,
            width=w,
            color="#e2e8f0",
            edgecolor=COLORS["nopf"],
            hatch="///",
            lw=1.0,
            label="No-PF Counterfactual",
        )
        ymax_top = float(np.max(nopf_v)) * 1.24
        ax.set_ylim(0.0, ymax_top)
        for i in range(len(regs)):
            ax.text(
                x[i] - w * 0.52,
                b0[i] + ymax_top * 0.02,
                f"{tot_nm[i]:.1f} nm",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#0f172a",
            )
            ax.text(
                x[i] + w * 0.52,
                nopf_v[i] + ymax_top * 0.02,
                f"{nopf_nm[i]:.1f} nm\n(−{pf_red[i]:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color="#475569",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7.8)
        ax.set_ylabel("Steady-State Variance [nm$^2$]")
        ax.set_title(f"{st_title}\nTelemetry Breakdown vs. No-PF Integrator")
        ax.grid(axis="y", alpha=0.22, lw=0.6)
        ax.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=7.1)

        # Bottom row: Full Ground-Truth Reconciliation
        axg = axes[1, ci]
        tlm_n = np.array([r["stages"][sk]["phot_nm"] ** 2 + r["stages"][sk]["ron_nm"] ** 2 for r in regs])
        tlm_d = np.array(
            [
                r["stages"][sk]["lag_pred_nm"] ** 2
                + r["stages"][sk]["dc_leak_nm"] ** 2
                + r["stages"][sk]["vib_nm"] ** 2
                for r in regs
            ]
        )
        gt_col = np.array([r["stages"][sk]["ground_truth"]["gt_colored_wfs_gap_nm"] ** 2 for r in regs])
        gt_pet = np.array([r["stages"][sk]["ground_truth"]["gt_stg_petal_nm"] ** 2 for r in regs])
        gt_dc = np.array([r["stages"][sk]["ground_truth"]["gt_stg_dc_ncpa_nm"] ** 2 for r in regs])
        gt_mid = np.array([r["stages"][sk]["ground_truth"]["gt_mid_oob_nm"] ** 2 for r in regs])
        gt_fit = np.array([r["stages"][sk]["ground_truth"]["gt_out_fitting_nm"] ** 2 for r in regs])
        gt_tot_nm = np.array([r["stages"][sk]["ground_truth"]["gt_tot_pupil_nm"] for r in regs])
        tlm_pct = np.array([r["stages"][sk]["ground_truth"]["tlm_share_of_in_ac_pct"] for r in regs])

        stack_items = [
            (tlm_n, "Tlm Phot+RON", COLORS["phot"]),
            (tlm_d, "Tlm Lag+DC+Vib", COLORS["lag_pred"]),
            (gt_col, "WFS-Blind Colored Gap", COLORS["colored_gap"]),
            (gt_pet, "Island Petal Piston", COLORS["petal"]),
            (gt_dc, "Static DC / NCPA", COLORS["dc_ncpa"]),
        ]
        if stg == 2:
            stack_items.append((gt_mid, "Stg1 Rim 23–30 c/p", COLORS["mid_oob"]))
        stack_items.append((gt_fit, "Fitting >30 c/p", COLORS["fitting"]))

        b1 = np.zeros_like(x)
        for vals, lbl, col in stack_items:
            axg.bar(x, vals, width=0.56, bottom=b1, color=col, alpha=0.88, label=lbl)
            b1 = b1 + vals
        ymax_gt = float(np.max(b1)) * 1.24
        axg.set_ylim(0.0, ymax_gt)
        for i in range(len(regs)):
            axg.text(
                x[i],
                b1[i] + ymax_gt * 0.02,
                f"GT {gt_tot_nm[i]:.1f} nm\n(Tlm {tlm_pct[i]:.0f}% in-AC)",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color="#0f172a",
            )
        axg.set_xticks(x)
        axg.set_xticklabels(xlabels, fontsize=7.8)
        axg.set_ylabel("Steady-State Pupil Variance [nm$^2$]")
        axg.set_title(f"{st_title}\nFull Ground-Truth Reconciliation (Telemetry + WFS-Blind)")
        axg.grid(axis="y", alpha=0.22, lw=0.6)
        axg.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=6.9)

    out_p = out_dir / "fig2_4regime_comparison.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return out_p


def plot_fig3_halfplane_and_waterfall(out_dir: Path, study: dict[str, Any]) -> Path:
    """2x3 Nominal ao3k_scexao: Per-mode budget, Time×Mode waterfall & Half-plane (kx>=0) 2D maps."""
    _apply_pub_style()
    nom = study["regimes"][0]
    sim_dir = Path(nom["sim_dir"])

    fig = plt.figure(figsize=(15.4, 8.8), dpi=180)
    gs = gridspec.GridSpec(
        2,
        3,
        width_ratios=[1.12, 1.18, 0.96],
        hspace=0.36,
        wspace=0.32,
        left=0.055,
        right=0.945,
        top=0.895,
        bottom=0.075,
    )
    fig.suptitle(
        "Nominal ao3k_scexao (mV=8, 1× wind): Per-Mode Profile, Time×Mode Waterfall & Zero-Redundancy Half-Plane (kx ≥ 0)",
        fontsize=12.0,
        fontweight="bold",
        y=0.962,
    )

    for ri, stg in enumerate((1, 2)):
        sk = f"stage{stg}"
        st_meta = nom["stages"][sk]
        pm = np.asarray(fits.getdata(sim_dir / f"modalbudget_stg{stg}_pm.fits"), dtype=np.float64)
        wf = np.asarray(fits.getdata(sim_dir / f"modalbudget_stg{stg}_wf.fits"), dtype=np.float64)
        with (sim_dir / f"modalbudget_stg{stg}.csv").open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        t = np.asarray([float(r["t_phys_s"]) for r in rows], dtype=np.float64)
        t_max = float(t[-1]) if t.size else 30.0
        nm = pm.shape[1]
        st_lbl = f"Stg {stg} ({'AO3k 1 kHz' if stg == 1 else 'SCExAO 2 kHz'})"

        # Col 0: Per-mode RMS profile (log-spaced radial bins)
        ax0 = fig.add_subplot(gs[ri, 0])
        edges = np.unique(
            np.concatenate([np.arange(0, 16, 1), np.rint(np.geomspace(16, nm, 40)).astype(int)])
        )
        edges = edges[edges <= nm]
        if edges[-1] < nm:
            edges = np.append(edges, nm)
        xc = 0.5 * (edges[:-1] + edges[1:])
        for arr, lbl, col, ls, lw in (
            (pm[9] + pm[10], f"No-PF ({st_meta['nopf_tot_nm']:.1f} nm)", COLORS["nopf"], "--", 1.3),
            (pm[0], f"Total Sky ({st_meta['tot_sky_nm']:.1f} nm)", COLORS["tot_sky"], "-", 1.7),
            (pm[1] + pm[2], f"Phot+RON ({math.hypot(st_meta['phot_nm'], st_meta['ron_nm']):.1f} nm)", COLORS["phot"], "-", 1.4),
            (pm[3], f"Lag/Pred ({st_meta['lag_pred_nm']:.1f} nm)", COLORS["lag_pred"], "-", 1.4),
            (pm[4] + pm[5], f"DC+Vib ({math.hypot(st_meta['dc_leak_nm'], st_meta['vib_nm']):.1f} nm)", COLORS["vib"], "-", 1.15),
        ):
            yv = np.array(
                [math.sqrt(max(float(np.mean(arr[edges[i] : edges[i + 1]])), 0.0)) for i in range(len(xc))]
            )
            ax0.loglog(np.maximum(xc, 0.5), np.maximum(yv, 1e-3), color=col, ls=ls, lw=lw, label=lbl)
        ax0.set_xlim(0.5, float(nm))
        ax0.set_ylim(0.05, max(12.0, float(np.sqrt(max(float(np.max(pm[9] + pm[10])), 1.0))) * 1.4))
        ax0.set_xlabel("Control Mode Index $m$")
        ax0.set_ylabel("Per-Mode RMS [nm / mode]")
        ax0.set_title(f"{st_lbl}: Per-Mode Budget")
        ax0.grid(True, which="both", alpha=0.20, lw=0.5)
        ax0.legend(loc="upper right", framealpha=0.92, fontsize=6.9)

        # Col 1: Time x Mode bottleneck waterfall
        ax1 = fig.add_subplot(gs[ri, 1])
        b_edges = np.unique(np.rint(np.geomspace(1, nm, 48)).astype(int))
        b_edges = np.concatenate([[0], b_edges])
        b_edges = b_edges[b_edges <= nm]
        if b_edges[-1] < nm:
            b_edges = np.append(b_edges, nm)
        nb = len(b_edges) - 1
        wf_pr = np.maximum(wf[1], 0.0)
        wf_dyn = np.maximum(wf[2], 0.0) + np.maximum(wf[3], 0.0)
        frac_dyn = np.zeros((nb, wf.shape[1]), dtype=np.float64)
        for bi in range(nb):
            a0, a1 = int(b_edges[bi]), int(b_edges[bi + 1])
            vd = np.sum(wf_dyn[:, a0:a1], axis=1)
            vn = np.sum(wf_pr[:, a0:a1], axis=1)
            frac_dyn[bi] = vd / np.maximum(vd + vn, 1e-12)
        t_edges = np.concatenate([[0.0], t[: wf.shape[1]]])
        im = ax1.pcolormesh(t_edges, np.arange(nb + 1), frac_dyn, cmap="RdYlBu_r", vmin=0.0, vmax=1.0, shading="flat")
        tick_modes = [m for m in (1, 10, 50, 200, 600, nm) if m <= nm]
        ax1.set_yticks([float(np.searchsorted(b_edges, tm)) for tm in tick_modes])
        ax1.set_yticklabels([str(tm) for tm in tick_modes])
        ax1.set_xlim(0.0, t_max)
        ax1.set_xlabel("Physical Simulation Time [s]")
        ax1.set_ylabel("Mode Index $m$")
        ax1.set_title(f"{st_lbl}: Bottleneck Waterfall")
        cb1 = fig.colorbar(im, ax=ax1, pad=0.02, fraction=0.042)
        cb1.set_label("Dynamic Frac $\\sigma_{\\mathrm{dyn}}^2 / \\sigma_{\\mathrm{sky}}^2$", fontsize=7.4)

        # Col 2: Zero-redundancy right half-plane (kx >= 0) 2D bottleneck ratio map
        ax2 = fig.add_subplot(gs[ri, 2])
        cm_p = sim_dir / "telemetry" / f"calib_stg{stg}" / "CMmodesDM.fits"
        dm_diam = 0.984375 if stg == 1 else 0.9986413
        kx_hp, ky_hp = _extract_mode_kxy_halfplane(cm_p, dm_diam=dm_diam)
        kx_hp, ky_hp = kx_hp[:nm], ky_hp[:nm]
        lag_frac = np.maximum(pm[3] + pm[4] + pm[5], 0.0) / np.maximum(pm[0], 1e-12)
        kmax = 31.5 if stg == 1 else 24.0
        rings = (10.0, 20.0, 30.0) if stg == 1 else (8.0, 16.0, 23.0)
        th = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 180)
        sc = ax2.scatter(
            kx_hp,
            ky_hp,
            c=lag_frac,
            cmap="RdYlBu_r",
            vmin=0.0,
            vmax=1.0,
            s=14,
            edgecolors="none",
        )
        for rk in rings:
            ax2.plot(rk * np.cos(th), rk * np.sin(th), color="#64748b", lw=0.65, ls=":", alpha=0.7)
        ax2.axvline(0.0, color="#334155", lw=0.8)
        ax2.axhline(0.0, color="#94a3b8", lw=0.6, ls="--", alpha=0.6)
        ax2.set_xlim(-1.0, kmax)
        ax2.set_ylim(-kmax, kmax)
        ax2.set_aspect("equal", adjustable="box")
        ax2.set_xlabel("$k_x$ [cyc/pupil] ($k_x \\geq 0$)")
        ax2.set_ylabel("$k_y$ [cyc/pupil]")
        ax2.set_title(f"Stg {stg}: 2D Half-Plane ($k_x \\geq 0$)")
        cb2 = fig.colorbar(sc, ax=ax2, pad=0.03, fraction=0.06)
        cb2.set_label("Dynamic Frac", fontsize=7.4)

    out_p = out_dir / "fig3_halfplane_and_waterfall.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return out_p


def plot_fig4_c_perf_scaling(out_dir: Path, study: dict[str, Any]) -> Path:
    """1x2: C SIMD/OpenMP solve_ms thread-scaling vs Python + Cross-regime QA strip."""
    _apply_pub_style()
    bench = study["benchmark"]
    regs = study["regimes"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=180)
    fig.subplots_adjust(left=0.065, right=0.955, top=0.84, bottom=0.16, wspace=0.28)
    fig.suptitle(
        "Pure-C SIMD/OpenMP Real-Time Compute Scaling & Cross-Regime Spectral Closure QA",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )

    # Left: ms/slice scaling (log scale) for Stage 1 & Stage 2
    labels = ["Python\nProto", "C 1-Thr", "C 4-Thr", "C 8-Thr"]
    s1_rows = {b["threads"]: b for b in bench if b["stage"] == 1}
    s2_rows = {b["threads"]: b for b in bench if b["stage"] == 2}
    s1_ms = [s1_rows[1]["python_ms_med"], s1_rows[1]["solve_ms_med"], s1_rows[4]["solve_ms_med"], s1_rows[8]["solve_ms_med"]]
    s2_ms = [s2_rows[1]["python_ms_med"], s2_rows[1]["solve_ms_med"], s2_rows[4]["solve_ms_med"], s2_rows[8]["solve_ms_med"]]

    x = np.arange(len(labels), dtype=np.float64)
    w = 0.35
    b1 = ax0.bar(x - w * 0.52, s1_ms, width=w, color=COLORS["phot"], alpha=0.88, label="Stage 1 (2301 m @ 1 kHz, 256 ms budget)")
    b2 = ax0.bar(x + w * 0.52, s2_ms, width=w, color=COLORS["lag_pred"], alpha=0.88, label="Stage 2 (1232 m @ 2 kHz, 128 ms budget)")
    ax0.axhline(256.0, color=COLORS["phot"], lw=1.0, ls=":", alpha=0.8, label="Stg1 RT Budget (256 ms)")
    ax0.axhline(128.0, color=COLORS["lag_pred"], lw=1.0, ls="--", alpha=0.8, label="Stg2 RT Budget (128 ms)")
    ax0.set_yscale("log")
    ax0.set_ylim(0.8, 520.0)
    for bars, bud in ((b1, 256.0), (b2, 128.0)):
        for rect in bars:
            h = rect.get_height()
            rt = bud / max(h, 1e-6)
            ax0.text(
                rect.get_x() + rect.get_width() * 0.5,
                h * 1.12,
                f"{h:.2f} ms\n({rt:.0f}×RT)",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#0f172a",
            )
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel("Median Solve Time per 256-Frame Slice [ms]")
    ax0.set_title("L1-Fused 8-Lane SIMD + OpenMP + OpenBLAS SGEMM")
    ax0.grid(axis="y", which="both", alpha=0.22, lw=0.6)
    ax0.legend(loc="upper right", framealpha=0.92, fontsize=7.0)

    # Right: Spectral Closure & Lag-d rho across all 8 stage-runs
    run_lbls: list[str] = []
    clos_vals: list[float] = []
    ef_vals: list[float] = []
    rho_vals: list[float] = []
    for r in regs:
        for stg in (1, 2):
            sm = r["stages"][f"stage{stg}"]
            run_lbls.append(f"{r['short_label']}\nStg{stg}")
            clos_vals.append(float(sm["closure_ratio"]))
            ef_vals.append(float(sm["emp_vs_fisher"]))
            rho_vals.append(float(sm["wfs_rho_d"]))

    xr = np.arange(len(run_lbls), dtype=np.float64)
    ax1.axhspan(0.97, 1.03, color="#dbeafe", alpha=0.45, label="Closure Target ±3%")
    ax1.axhline(1.0, color="#64748b", lw=0.9, ls=":")
    p1 = ax1.plot(xr, clos_vals, "o-", color=COLORS["closure"], lw=1.8, ms=6, label="Linear Closure WFS_obs/WFS_mod")
    p2 = ax1.plot(xr, ef_vals, "s--", color=COLORS["emp_fish"], lw=1.4, ms=5.5, label="Emp HF / Fisher wfsRecVar")
    ax1.set_xticks(xr)
    ax1.set_xticklabels(run_lbls, fontsize=7.2)
    ax1.set_ylim(0.45, 1.50)
    ax1.set_ylabel("Closure / Noise-Model Ratio")
    ax1.grid(alpha=0.22, lw=0.6)
    ax1_r = ax1.twinx()
    ax1_r.axhline(0.0, color=COLORS["rho_d"], lw=0.7, ls=":", alpha=0.6)
    p3 = ax1_r.plot(xr, rho_vals, "^-", color=COLORS["rho_d"], lw=1.3, ms=5.5, alpha=0.9, label="WFS lag-$d$ $\\rho(d)$")
    ax1_r.set_ylabel("WFS lag-$d$ $\\rho(d)$", color=COLORS["rho_d"])
    ax1_r.tick_params(axis="y", colors=COLORS["rho_d"])
    ax1_r.set_ylim(-0.12, 0.12)
    ax1.set_title("Cross-Regime Closure & Noise QA (All 8 Stage-Runs)")
    h_all = p1 + p2 + p3
    ax1.legend(h_all, [h.get_label() for h in h_all], loc="lower left", framealpha=0.92, fontsize=7.0)

    out_p = out_dir / "fig4_c_perf_scaling.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return out_p


def render_all_figures(out_dir: Path, study: dict[str, Any]) -> list[Path]:
    """Render all 4 publication figures for modalbudget_report."""
    return [
        plot_fig1_synthetic_validation(out_dir, study),
        plot_fig2_4regime_comparison(out_dir, study),
        plot_fig3_halfplane_and_waterfall(out_dir, study),
        plot_fig4_c_perf_scaling(out_dir, study),
    ]
