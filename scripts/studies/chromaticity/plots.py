#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate all 5 publication-quality 220-DPI figures for the Chromaticity Technical Report."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .physics import (
    C_KOLM,
    DEFAULT_D_M,
    DEFAULT_F_DM_CUT,
    FA_HEAVY_LAYERS,
    MK_LAYERS,
    RAD2MAS,
    SITE_ALT_M,
    aperture_filters,
    build_N_profile,
    build_channel_transfers,
    build_polar_f_grid,
    ciddor_n_minus_1_components,
    compute_chromatic_budget,
    eval_weights_on_atm,
    exact_spherical_ray_trace,
    solve_r0_vk_500,
    wiener_residual_psd,
)
from .waveoptics import extract_continuous_phase, fresnel_propagate, make_subaru_pupil


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#cbd5e1",
            "grid.alpha": 0.6,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def _make_fig1(out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), constrained_layout=True)

    # (a) Ciddor air refractivity vs wavelength + 1/lambda^2 inset
    ax = axes[0, 0]
    lams = np.linspace(0.45, 2.20, 300)
    N_tot = np.array([ciddor_n_minus_1_components(w, 615.0, 2.0, 20.0)[0] * 1e6 for w in lams])
    N_165 = ciddor_n_minus_1_components(1.65, 615.0, 2.0, 20.0)[0] * 1e6
    dN = N_tot - N_165

    ax.plot(lams * 1000.0, N_tot, color="#1d4ed8", lw=2.2)
    marks = [
        (600, "#2563eb", 95, 0.35),
        (700, "#7c3aed", 115, 0.28),
        (750, "#dc2626", 135, -0.55),
        (1650, "#059669", -240, 0.35),
    ]
    for w_nm, col, dx_off, dy_off in marks:
        nv = ciddor_n_minus_1_components(w_nm / 1000.0, 615.0, 2.0, 20.0)[0] * 1e6
        ax.scatter([w_nm], [nv], color=col, s=55, zorder=5, edgecolor="white", lw=0.8)
        ax.annotate(
            f"{w_nm} nm\n({nv:.2f})",
            xy=(w_nm, nv),
            xytext=(w_nm + dx_off, nv + dy_off),
            fontsize=7.6,
            color=col,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.8),
        )
    ax.set_xlabel("Wavelength λ [nm]")
    ax.set_ylabel("Refractivity (n − 1) × 10⁶")
    ax.set_title("(a) Maunakea Air Refractivity (Ciddor 1996)")
    ax.set_xlim(440, 2250)
    ax.set_ylim(172.9, 178.4)
    ax.grid(True)

    ax_in = ax.inset_axes([0.46, 0.44, 0.50, 0.49])
    s2 = 1.0 / (lams ** 2)
    ax_in.plot(s2, dN, color="#1e293b", lw=1.6)
    for w_nm, col, _, _ in marks:
        w = w_nm / 1000.0
        dnv = ciddor_n_minus_1_components(w, 615.0, 2.0, 20.0)[0] * 1e6 - N_165
        ax_in.scatter([1.0 / (w * w)], [dnv], color=col, s=32, zorder=5)
    ax_in.annotate(
        "",
        xy=(1 / 0.75**2, 0.45),
        xytext=(1 / 0.60**2, 0.45),
        arrowprops=dict(arrowstyle="<->", color="#dc2626", lw=1.2),
    )
    ax_in.text(2.28, 0.60, "Δ=1.00", fontsize=7.0, color="#dc2626", ha="center", fontweight="bold")
    ax_in.annotate(
        "",
        xy=(1 / 1.65**2, 0.45),
        xytext=(1 / 0.75**2, 0.45),
        arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.2),
    )
    ax_in.text(1.07, 0.60, "E=1.38×", fontsize=7.0, color="#059669", ha="center", fontweight="bold")
    ax_in.set_xlabel("1/λ² [μm⁻²]", fontsize=7.5)
    ax_in.set_ylabel("ΔN × 10⁶", fontsize=7.5)
    ax_in.set_title("Linearity in 1/λ² space", fontsize=7.8, fontweight="bold")
    ax_in.tick_params(labelsize=7.0)
    ax_in.set_xlim(0.1, 3.3)
    ax_in.set_ylim(-0.3, 3.0)
    ax_in.grid(True, alpha=0.4)

    # (b) Curved Bouguer ray separation vs altitude AGL
    ax = axes[0, 1]
    h_agl = np.linspace(0.0, 22000.0, 300)
    h_asl = SITE_ALT_M + h_agl
    cols_z = {15: "#0ea5e9", 30: "#2563eb", 45: "#7c3aed", 60: "#ea580c", 70: "#dc2626"}
    for z_deg in (15, 30, 45, 60, 70):
        zr = math.radians(z_deg)
        _, R7, _, _, _, dr7, _ = exact_spherical_ray_trace(0.70, zr, h_asl)
        _, R16, _, _, _, dr16, _ = exact_spherical_ray_trace(1.65, zr, h_asl)
        dr_cm = np.abs(dr7 - dr16) * 100.0
        dr_str_cm = (R7 - R16) * h_agl / math.cos(zr) * 100.0
        ax.plot(h_agl / 1000.0, dr_cm, color=cols_z[z_deg], lw=2.0, label=f"z = {z_deg}° (exact curved)")
        if z_deg in (45, 60):
            ax.plot(
                h_agl / 1000.0,
                dr_str_cm,
                color=cols_z[z_deg],
                lw=1.2,
                ls="--",
                label=f"z = {z_deg}° (naive straight)",
            )
    for h_lay, _, _, _, _, _ in MK_LAYERS[3:]:
        ax.axvline((h_lay - SITE_ALT_M) / 1000.0, color="#64748b", ls=":", lw=0.8, alpha=0.7)
    ax.text(8.0, 5.2, "Jet\n(7.8 km)", fontsize=7.4, color="#334155", fontweight="bold")
    ax.text(12.2, 6.2, "FA5\n(12.0 km)", fontsize=7.4, color="#334155", fontweight="bold")
    ax.text(16.6, 13.0, "FA6\n(19.5 km)", fontsize=7.4, color="#334155", fontweight="bold")
    ax.set_xlabel("Turbulence Layer Altitude AGL [km]")
    ax.set_ylabel("Perpendicular Ray Separation Δr⊥ [cm]")
    ax.set_title("(b) 700–1650 nm Curved Ray Separation vs Straight-Ray Approx.")
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 15.0)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.3)
    ax.grid(True)

    # (c) Differential refraction & jet-stream separation vs zenith angle
    ax = axes[1, 0]
    zs = np.linspace(0.0, 75.0, 76)
    dR_70_16, dr_jet_70, dr_top_70, dr_jet_6075 = [], [], [], []
    h_chk = np.array([12000.0, 23701.0])
    for zd in zs:
        zr = math.radians(float(zd))
        _, R6, _, _, _, dr6, _ = exact_spherical_ray_trace(0.60, zr, h_chk)
        _, R7, _, _, _, dr7, _ = exact_spherical_ray_trace(0.70, zr, h_chk)
        _, R75, _, _, _, dr75, _ = exact_spherical_ray_trace(0.75, zr, h_chk)
        _, R16, _, _, _, dr16, _ = exact_spherical_ray_trace(1.65, zr, h_chk)
        dR_70_16.append((R7 - R16) * RAD2MAS)
        dr_jet_70.append(abs(dr7[0] - dr16[0]) * 100.0)
        dr_top_70.append(abs(dr7[1] - dr16[1]) * 100.0)
        dr_jet_6075.append(abs(dr6[0] - dr75[0]) * 100.0)

    ax.plot(zs, dr_jet_70, color="#7c3aed", lw=2.2, label="Δr⊥ Jet (7.8 km AGL): 700–1650 nm")
    ax.plot(zs, dr_top_70, color="#dc2626", lw=2.0, ls="-.", label="Δr⊥ FA6 (19.5 km AGL): 700–1650 nm")
    ax.plot(zs, dr_jet_6075, color="#2563eb", lw=1.8, ls="--", label="Δr⊥ Jet (7.8 km AGL): 600–750 nm")
    ax.set_xlabel("Zenith Angle z [deg]")
    ax.set_ylabel("Perpendicular Ray Separation Δr⊥ [cm]", color="#1e293b")
    ax.set_title("(c) Chromatic Beam Shear & Differential Refraction vs Zenith Angle")
    ax.set_xlim(0, 75)
    ax.set_ylim(0, 19.5)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.plot(zs, dR_70_16, color="#059669", lw=1.6, ls=":", label="ΔR(700–1650 nm) [mas] (right)")
    ax2.set_ylabel("Differential Refraction ΔR [mas]", color="#059669")
    ax2.tick_params(axis="y", colors="#059669")
    ax2.set_ylim(0, 1450)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, framealpha=0.92)

    # (d) Height invariance of E(h)
    ax = axes[1, 1]
    h_chk_e = np.linspace(SITE_ALT_M + 50.0, 25000.0, 200)
    for z_deg, col, ls in ((30, "#2563eb", "-"), (60, "#dc2626", "--")):
        zr = math.radians(z_deg)
        _, _, _, _, _, dr6, _ = exact_spherical_ray_trace(0.60, zr, h_chk_e)
        _, _, _, _, _, dr75, _ = exact_spherical_ray_trace(0.75, zr, h_chk_e)
        _, _, _, _, _, dr16, _ = exact_spherical_ray_trace(1.65, zr, h_chk_e)
        E_h = np.abs(dr75 - dr16) / np.abs(dr6 - dr75)
        ax.plot(
            (h_chk_e - SITE_ALT_M) / 1000.0,
            (E_h - 1.3805) * 1e4,
            color=col,
            lw=2.0,
            ls=ls,
            label=f"z = {z_deg}° (E = 1.3805 ± 0.0001)",
        )
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xlabel("Altitude AGL [km]")
    ax.set_ylabel("(E(h) − 1.3805) × 10⁴")
    ax.set_title("(d) Height-Invariance of Extrapolation Factor E(h)")
    ax.set_xlim(0, 21)
    ax.set_ylim(-2.5, 2.5)
    ax.text(
        0.5,
        0.14,
        "E(h) = Δr⊥(750, 1650; h) / Δr⊥(600, 750; h)\n"
        "Varies by < 0.01% from 0 to 21 km AGL!\n"
        "⇒ 1st-order shear cancels simultaneously\n"
        "   across ALL layers without knowing Cn²(h).\n"
        "   (Dry vs H₂O separation: cond κ = 1472)",
        transform=ax.transAxes,
        fontsize=8.0,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#94a3b8"),
    )
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True)

    fig.suptitle(
        "Atmospheric Dispersion & Curved-Ray Refraction Geometry (Maunakea, 600 / 700 / 750 / 1650 nm)",
        fontsize=12.0,
        fontweight="bold",
    )
    path = out_dir / "fig1_refraction_geometry_and_dispersion.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _make_fig2(out_dir: Path, manifest: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.0), constrained_layout=True)

    z_scan = np.linspace(0.0, 75.0, 31)
    _, res = compute_chromatic_budget(z_scan)
    z = np.array([r["z_deg"] for r in res])

    wo = manifest["waveoptics_validation"]
    wo_z = np.array([r["z_deg"] for r in wo])
    wo_full = np.array([r["sim_scl_full"] for r in wo])
    wo_dm = np.array([r["sim_scl_dm"] for r in wo])

    # (a) Full spatial bandwidth
    ax = axes[0, 0]
    ax.plot(z, [r["tot_unscaled_pr_nm"] for r in res], color="#0f172a", lw=2.3, label="Total Coupled (unscaled DM)")
    ax.plot(z, [r["tot_scaled_pr_nm"] for r in res], color="#dc2626", lw=2.4, label="Total Coupled (refractivity-scaled)")
    ax.plot(z, [r["shear_pr_nm"] for r in res], color="#2563eb", lw=1.9, label="Refractive Beam Shear (curved)")
    ax.plot(z, [r["shear_straight_pr_nm"] for r in res], color="#2563eb", lw=1.2, ls="--", alpha=0.75, label="Beam Shear (naive straight-ray)")
    ax.plot(z, [r["diff_pr_nm"] for r in res], color="#059669", lw=1.8, ls="-.", label="Chromatic Fresnel Diffraction")
    ax.plot(z, [r["disp_pr_nm"] for r in res], color="#d97706", lw=1.6, ls=":", label="Bulk Air Dispersion (unscaled)")
    ax.plot(z, [r["scint_s_nm"] for r in res], color="#64748b", lw=1.4, ls="--", label="H-band Scintillation (uncorrectable)")
    ax.scatter(
        wo_z,
        wo_full,
        color="#dc2626",
        marker="o",
        s=38,
        zorder=6,
        edgecolor="black",
        lw=0.7,
        label="Split-step Fresnel MC (f≤16 m⁻¹)",
    )
    ax.set_xlabel("Zenith Angle z [deg]")
    ax.set_ylabel("Wavefront Error [nm RMS, Piston-Removed]")
    ax.set_title("(a) Full Spatial Bandwidth (f → ∞): 700 nm → 1650 nm")
    ax.set_yscale("log")
    ax.set_xlim(0, 75)
    ax.set_ylim(2, 420)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)
    ax.grid(True, which="both", alpha=0.45)

    # (b) In-band DM25
    ax = axes[0, 1]
    ax.plot(z, [r["dm_tot_unscaled_pr_nm"] for r in res], color="#0f172a", lw=2.3, label="Total Coupled (unscaled DM)")
    ax.plot(z, [r["dm_tot_scaled_pr_nm"] for r in res], color="#dc2626", lw=2.4, label="Total Coupled (refractivity-scaled)")
    ax.plot(z, [r["dm_shear_pr_nm"] for r in res], color="#2563eb", lw=1.9, label="Refractive Beam Shear")
    ax.plot(z, [r["dm_diff_pr_nm"] for r in res], color="#059669", lw=1.8, ls="-.", label="Chromatic Fresnel Diffraction")
    ax.plot(z, [r["dm_disp_pr_nm"] for r in res], color="#d97706", lw=1.6, ls=":", label="Bulk Air Dispersion (unscaled)")
    ax.plot(z, [r["dm_wiener1_pr_nm"] for r in res], color="#7c3aed", lw=1.7, ls="--", label="1λ 700 nm Optimal Wiener")
    ax.plot(z, [r["dm_scint_s_nm"] for r in res], color="#64748b", lw=1.4, ls="--", label="H-band Scintillation (in-band)")
    ax.scatter(
        wo_z,
        wo_dm,
        color="#dc2626",
        marker="o",
        s=38,
        zorder=6,
        edgecolor="black",
        lw=0.7,
        label="Split-step Fresnel MC (DM25)",
    )
    ax.axvline(20, color="#94a3b8", ls=":", lw=1.0)
    ax.text(21, 2.3, "Shear dominates\n(scaled DM, z>20°)", fontsize=7.5, color="#1e40af")
    ax.set_xlabel("Zenith Angle z [deg]")
    ax.set_ylabel("In-Band WFE [nm RMS, f ≤ 25 c/p]")
    ax.set_title("(b) In-Band AO Dark Hole (SCExAO DM: f ≤ 3.14 m⁻¹)")
    ax.set_yscale("log")
    ax.set_xlim(0, 75)
    ax.set_ylim(1.8, 250)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)
    ax.grid(True, which="both", alpha=0.45)

    # (c) Cumulative WFE vs spatial cutoff
    ax = axes[1, 0]
    f, w_f, phi, w_phi = build_polar_f_grid(
        f_min=1e-9, f_max=200.0, n_panels_low=35, n_panels_mid=85, n_panels_hi=45, gl_order=8, nphi=56
    )
    F_pr, _ = aperture_filters(f, DEFAULT_D_M)
    f_cuts = np.geomspace(0.25, 100.0, 80)
    h_arr = np.array([L[0] for L in MK_LAYERS])
    f_par = f[:, None] * np.cos(phi)[None, :]
    f2 = f * f

    for z_d, ls_z in ((45, "--"), (60, "-")):
        Phi_lay, Hp, _, gs, drp, _ = build_channel_transfers(
            z_d, [0.70], MK_LAYERS, SITE_ALT_M, f, phi
        )
        g7 = 1.0 / gs[0.70]
        z_rad = math.radians(z_d)
        _, _, _, _, s7, _, _ = exact_spherical_ray_trace(0.70, z_rad, h_arr)
        _, _, _, _, s16, _, _ = exact_spherical_ray_trace(1.65, z_rad, h_arr)
        psd_tot = sum(Phi_lay[k] * (np.abs(g7 * Hp[0.70][k] - Hp[1.65][k]) ** 2) for k in range(len(MK_LAYERS)))
        psd_shr = sum(
            Phi_lay[k] * (2.0 * (1.0 - np.cos(2.0 * math.pi * f_par * (drp[0.70][k] - drp[1.65][k]))))
            for k in range(len(MK_LAYERS))
        )
        psd_dif = sum(
            Phi_lay[k]
            * ((np.cos(math.pi * 0.70e-6 * s7[k] * f2)[:, None] - np.cos(math.pi * 1.65e-6 * s16[k] * f2)[:, None]) ** 2)
            for k in range(len(MK_LAYERS))
        )
        psd_dsp = sum(Phi_lay[k] * ((gs[0.70] - 1.0) ** 2) for k in range(len(MK_LAYERS)))

        rad_tot = np.sum(psd_tot, axis=1) * w_phi
        rad_shr = np.sum(psd_shr, axis=1) * w_phi
        rad_dif = np.sum(psd_dif, axis=1) * w_phi
        rad_dsp = np.sum(psd_dsp, axis=1) * w_phi
        c_tot = [math.sqrt(max(0.0, float(np.sum(w_f * F_pr * (f <= fc) * rad_tot)))) * 1e9 for fc in f_cuts]
        c_shr = [math.sqrt(max(0.0, float(np.sum(w_f * F_pr * (f <= fc) * rad_shr)))) * 1e9 for fc in f_cuts]
        c_dif = [math.sqrt(max(0.0, float(np.sum(w_f * F_pr * (f <= fc) * rad_dif)))) * 1e9 for fc in f_cuts]
        c_dsp = [math.sqrt(max(0.0, float(np.sum(w_f * F_pr * (f <= fc) * rad_dsp)))) * 1e9 for fc in f_cuts]

        sfx = f" (z={z_d}°)"
        ax.plot(f_cuts, c_tot, color="#dc2626", lw=2.1 if z_d == 60 else 1.5, ls=ls_z, label="Total Scaled" + sfx)
        ax.plot(f_cuts, c_shr, color="#2563eb", lw=1.7 if z_d == 60 else 1.3, ls=ls_z, label="Beam Shear" + sfx)
        ax.plot(f_cuts, c_dif, color="#059669", lw=1.7 if z_d == 60 else 1.3, ls=ls_z, label="Fresnel Diff." + sfx)
        if z_d == 60:
            ax.plot(f_cuts, c_dsp, color="#d97706", lw=1.5, ls=":", label="Dispersion (unscaled, z=60°)")

    ax.axvline(DEFAULT_F_DM_CUT, color="#0f172a", ls="--", lw=1.2)
    ax.text(3.35, 2.2, "SCExAO DM\n(25 c/p = 3.14 m⁻¹)", fontsize=7.6, fontweight="bold", color="#0f172a")
    ax.set_xscale("log")
    ax.set_xlabel("Spatial Frequency Cutoff f_max [m⁻¹]")
    ax.set_ylabel("Cumulative Chromatic WFE [nm RMS]")
    ax.set_title("(c) Cumulative WFE vs Spatial Frequency Cutoff (z = 45°, 60°)")
    ax.set_xlim(0.25, 100.0)
    ax.set_ylim(0, 56)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.1)
    ax.grid(True, which="both", alpha=0.45)

    # (d) Sensitivity across site, seeing, FA fraction & D + Strehl
    ax = axes[1, 1]
    z_s = np.linspace(0.0, 75.0, 26)
    sea_layers = tuple((L[0] - SITE_ALT_M, L[1], L[2], L[3], L[4], L[5]) for L in MK_LAYERS)
    sens_specs = [
        ('MK 0.65" D=7.95m (Baseline)', "#dc2626", "-", dict(seeing_500_arcsec=0.65, D_m=7.95)),
        ('MK 0.80" D=7.95m (SCExAO bench)', "#ea580c", "--", dict(seeing_500_arcsec=0.80, D_m=7.95)),
        ('MK 0.65" FA-heavy (50% FA)', "#7c3aed", "-.", dict(seeing_500_arcsec=0.65, D_m=7.95, layers=FA_HEAVY_LAYERS)),
        ('Sea-level 0.65" (1013 hPa)', "#0284c7", ":", dict(seeing_500_arcsec=0.65, D_m=7.95, layers=sea_layers, h_site_m=0.0, model="edlen_exp")),
        ('MK 0.65" D=30m (ELT-class)', "#059669", "-", dict(seeing_500_arcsec=0.65, D_m=30.0)),
    ]
    rs_base = None
    for lab, col, ls, kw in sens_specs:
        _, rs = compute_chromatic_budget(z_s, **kw)
        if "Baseline" in lab:
            rs_base = rs
        if "30m" in lab:
            ax.plot(z_s, [r["tot_scaled_pr_nm"] for r in rs], color=col, lw=1.3, ls=ls, marker="x", ms=4, markevery=3, label=lab)
        else:
            ax.plot(z_s, [r["tot_scaled_pr_nm"] for r in rs], color=col, lw=2.3 if "Baseline" in lab else 1.7, ls=ls, label=lab)
    ax.set_xlabel("Zenith Angle z [deg]")
    ax.set_ylabel("Total Scaled Chromatic WFE [nm RMS, Full]")
    ax.set_title("(d) Site, Seeing, Profile & Aperture Sensitivity + H-Band Strehl")
    ax.set_xlim(0, 75)
    ax.set_ylim(0, 260)
    ax.grid(True)

    ax_s = ax.twinx()
    assert rs_base is not None
    ax_s.plot(z_s, [r["strehl_chrom_scaled"] * 100.0 for r in rs_base], color="#0f172a", lw=1.5, ls="--", alpha=0.65, label="Chromatic Strehl @ 1650 nm (right)")
    ax_s.set_ylabel("Chromatic Strehl Ratio @ 1650 nm [%]", color="#0f172a")
    ax_s.set_ylim(50, 102)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_s.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="center left", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.suptitle(
        "Chromatic Wavefront Error Budget (WFS 700 nm → Science 1650 nm) vs Zenith Angle",
        fontsize=12.0,
        fontweight="bold",
    )
    path = out_dir / "fig2_chromatic_wfe_vs_zenith.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _make_fig3(out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.6), constrained_layout=True)

    N = 512
    L_m = 16.0
    D_m = DEFAULT_D_M
    dx = L_m / N
    df = 1.0 / L_m
    fx = np.fft.fftfreq(N, d=dx)
    fy = np.fft.fftfreq(N, d=dx)
    FY, FX = np.meshgrid(fy, fx, indexing="ij")
    F2 = FX * FX + FY * FY
    dm_mask = np.sqrt(F2) <= DEFAULT_F_DM_CUT

    pup_sub = make_subaru_pupil(N, L_m, D_m)
    z_rad = math.radians(60.0)
    sec_z = 1.0 / math.cos(z_rad)
    r0_500 = solve_r0_vk_500(0.65, MK_LAYERS)
    h_arr = np.array([L[0] for L in MK_LAYERS])
    w_lay = np.array([L[1] for L in MK_LAYERS]) / sum(L[1] for L in MK_LAYERS)
    L0_lay = np.array([L[4] for L in MK_LAYERS])
    N_500 = build_N_profile(0.50, h_arr)
    wls = [0.60, 0.70, 0.75, 1.65]
    N_wl = {w: build_N_profile(w, h_arr) for w in wls}
    gam = {w: N_wl[w] / N_wl[1.65] for w in wls}
    N_site_165 = float(build_N_profile(1.65, np.array([SITE_ALT_M]))[0])
    gam_s = {w: float(build_N_profile(w, np.array([SITE_ALT_M]))[0]) / N_site_165 for w in wls}
    E_lin = (gam_s[0.75] - 1.0) / (gam_s[0.60] - gam_s[0.75])

    drp, spath = {}, {}
    for w in wls:
        _, _, _, _, sk, drk, _ = exact_spherical_ray_trace(w, z_rad, h_arr)
        drp[w] = drk
        spath[w] = sk

    rng = np.random.default_rng(42)
    opd_prefac = ((0.50e-6 / (2.0 * math.pi)) ** 2) * C_KOLM * (r0_500 ** (-5.0 / 3.0))
    scr_ffts = []
    for k in range(len(MK_LAYERS)):
        psd_k = opd_prefac * ((N_wl[1.65][k] / N_500[k]) ** 2) * w_lay[k] * sec_z * ((F2 + 1.0 / L0_lay[k] ** 2) ** (-11.0 / 6.0))
        psd_k[0, 0] = 0.0
        Z = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) * (np.sqrt(psd_k) * df * (N * N))
        scr_ffts.append(np.fft.fft2(np.fft.ifft2(Z).real))

    W_fres = {}
    for w in wls:
        lam_m = w * 1e-6
        k_wn = 2.0 * math.pi / lam_m
        U = np.ones((N, N), dtype=np.complex128)
        opd_g = np.zeros((N, N), dtype=np.float64)
        for k in range(len(MK_LAYERS) - 1, -1, -1):
            ramp = np.exp(1j * 2.0 * math.pi * FX * (drp[w][k] - drp[1.65][k]))
            w_lay_k = np.fft.ifft2(scr_ffts[k] * ramp).real * gam[w][k]
            opd_g += w_lay_k
            U = U * np.exp(1j * k_wn * w_lay_k)
            s_next = spath[w][k - 1] if k > 0 else 0.0
            U = fresnel_propagate(U, lam_m, spath[w][k] - s_next, F2)
        W_fres[w] = extract_continuous_phase(U, k_wn * opd_g) / k_wn

    C_yy = np.zeros((N, N, 2, 2), dtype=np.complex128)
    c_ys = np.zeros((N, N, 2), dtype=np.complex128)
    for k in range(len(MK_LAYERS)):
        Pk = opd_prefac * ((N_wl[1.65][k] / N_500[k]) ** 2) * w_lay[k] * sec_z * ((F2 + 1.0 / L0_lay[k] ** 2) ** (-11.0 / 6.0))
        Pk[0, 0] = 0.0
        Hs = np.cos(math.pi * 1.65e-6 * spath[1.65][k] * F2)
        H1 = gam[0.60][k] * np.exp(1j * 2.0 * math.pi * FX * (drp[0.60][k] - drp[1.65][k])) * np.cos(math.pi * 0.60e-6 * spath[0.60][k] * F2)
        H2 = gam[0.75][k] * np.exp(1j * 2.0 * math.pi * FX * (drp[0.75][k] - drp[1.65][k])) * np.cos(math.pi * 0.75e-6 * spath[0.75][k] * F2)
        c_ys[:, :, 0] += Pk * H1 * Hs
        c_ys[:, :, 1] += Pk * H2 * Hs
        C_yy[:, :, 0, 0] += Pk * (np.abs(H1) ** 2)
        C_yy[:, :, 1, 1] += Pk * (np.abs(H2) ** 2)
        v12 = Pk * H1 * np.conj(H2)
        C_yy[:, :, 0, 1] += v12
        C_yy[:, :, 1, 0] += np.conj(v12)

    A_f_dm = math.pi * (DEFAULT_F_DM_CUT ** 2)
    pn0 = ((2.0e-9) ** 2) / A_f_dm
    pn1 = pn0 * ((0.60 / 0.70) ** 2) / 0.50
    pn2 = pn0 * ((0.75 / 0.70) ** 2) / 0.50
    C_yy[:, :, 0, 0] += pn1 + 1e-36
    C_yy[:, :, 1, 1] += pn2 + 1e-36
    w2_grid = np.linalg.solve(C_yy, c_ys[:, :, :, None])[:, :, :, 0]

    def dm_lp(arr: np.ndarray) -> np.ndarray:
        return np.fft.ifft2(np.fft.fft2(arr) * dm_mask).real

    res_1scl = dm_lp((W_fres[0.70] / gam_s[0.70]) - W_fres[1.65])
    W_2lin = (1.0 + E_lin) * (W_fres[0.75] / gam_s[0.75]) - E_lin * (W_fres[0.60] / gam_s[0.60])
    res_2lin = dm_lp(W_2lin - W_fres[1.65])
    n1_map = rng.standard_normal((N, N)) * math.sqrt(pn1) / dx
    n2_map = rng.standard_normal((N, N)) * math.sqrt(pn2) / dx
    W_2wnr_noisy = np.fft.ifft2(
        (
            np.conj(w2_grid[:, :, 0]) * (np.fft.fft2(W_fres[0.60]) + np.fft.fft2(n1_map))
            + np.conj(w2_grid[:, :, 1]) * (np.fft.fft2(W_fres[0.75]) + np.fft.fft2(n2_map))
        )
        * dm_mask
    ).real
    res_2wnr = W_2wnr_noisy - dm_lp(W_fres[1.65])

    sl = slice(N // 2 - 138, N // 2 + 138)
    ext = [-138 * dx, 138 * dx, -138 * dx, 138 * dx]

    for col_i, (arr, title_base) in enumerate(
        (
            (res_1scl, "(a) 1λ 700 nm Scaled Residual"),
            (res_2lin, "(b) 2λ 600/750 nm Linear Extrap. (noiseless)"),
            (res_2wnr, "(c) 2λ 600/750 nm Wiener (σ_n0=2 nm)"),
        )
    ):
        ax = axes[0, col_i]
        m = arr[pup_sub].mean()
        rms = arr[pup_sub].std() * 1e9
        img = np.where(pup_sub, (arr - m) * 1e9, np.nan)[sl, sl]
        im = ax.imshow(img, origin="lower", extent=ext, cmap="RdBu_r", vmin=-110.0, vmax=110.0)
        ax.set_title(f"{title_base}\nRMS = {rms:.1f} nm (z=60°, DM25)")
        ax.set_xlabel("x (Zenith / Refraction Axis) [m]")
        if col_i == 0:
            ax.set_ylabel("y (Cross-Dispersion) [m]")
        ax.annotate("", xy=(3.6, -3.5), xytext=(2.1, -3.5), arrowprops=dict(arrowstyle="->", color="black", lw=1.4))
        ax.text(2.85, -3.25, "Zenith", fontsize=7.3, ha="center", fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        if col_i == 2:
            cb.set_label("Residual OPD [nm]")

    # Bottom row: 2D coronagraphic raw contrast maps
    A_pup = math.pi * (0.5 * D_m) ** 2 * (1.0 - 0.307 ** 2)
    fac = ((2.0 * math.pi / 1.65e-6) ** 2) / A_pup
    n_c = 201
    a_1d = np.linspace(-25.0, 25.0, n_c)
    AY, AX = np.meshgrid(a_1d, a_1d, indexing="ij")
    FX_c = AX / D_m
    FY_c = AY / D_m
    F2_c = FX_c ** 2 + FY_c ** 2

    C_yy_c = np.zeros((n_c, n_c, 2, 2), dtype=np.complex128)
    c_ys_c = np.zeros((n_c, n_c, 2), dtype=np.complex128)
    C_ss_c = np.zeros((n_c, n_c), dtype=np.float64)
    psd_1s_c = np.zeros((n_c, n_c), dtype=np.float64)
    for k in range(len(MK_LAYERS)):
        Pk = opd_prefac * ((N_wl[1.65][k] / N_500[k]) ** 2) * w_lay[k] * sec_z * ((F2_c + 1.0 / L0_lay[k] ** 2) ** (-11.0 / 6.0))
        Hs = np.cos(math.pi * 1.65e-6 * spath[1.65][k] * F2_c)
        H7 = gam[0.70][k] * np.exp(1j * 2.0 * math.pi * FX_c * (drp[0.70][k] - drp[1.65][k])) * np.cos(math.pi * 0.70e-6 * spath[0.70][k] * F2_c)
        H1 = gam[0.60][k] * np.exp(1j * 2.0 * math.pi * FX_c * (drp[0.60][k] - drp[1.65][k])) * np.cos(math.pi * 0.60e-6 * spath[0.60][k] * F2_c)
        H2 = gam[0.75][k] * np.exp(1j * 2.0 * math.pi * FX_c * (drp[0.75][k] - drp[1.65][k])) * np.cos(math.pi * 0.75e-6 * spath[0.75][k] * F2_c)
        psd_1s_c += Pk * (np.abs(H7 / gam_s[0.70] - Hs) ** 2)
        C_ss_c += Pk * (Hs * Hs)
        c_ys_c[:, :, 0] += Pk * H1 * Hs
        c_ys_c[:, :, 1] += Pk * H2 * Hs
        C_yy_c[:, :, 0, 0] += Pk * (np.abs(H1) ** 2)
        C_yy_c[:, :, 1, 1] += Pk * (np.abs(H2) ** 2)
        v12 = Pk * H1 * np.conj(H2)
        C_yy_c[:, :, 0, 1] += v12
        C_yy_c[:, :, 1, 0] += np.conj(v12)

    psd_1s_c += pn0
    C_yy_c[:, :, 0, 0] += pn1
    C_yy_c[:, :, 1, 1] += pn2
    w2_c = np.linalg.solve(C_yy_c, c_ys_c[:, :, :, None])[:, :, :, 0]
    psd_2w_c = np.maximum(1e-30, C_ss_c - np.real(np.sum(np.conj(c_ys_c) * w2_c, axis=-1)))

    R_ld = np.hypot(AX, AY)
    coro_vis = (R_ld >= 1.5) & (R_ld <= 25.0)
    C1_map = np.where(coro_vis, psd_1s_c * fac, np.nan)
    C2_map = np.where(coro_vis, psd_2w_c * fac, np.nan)

    for col_i, (cmap_data, title_b) in enumerate(
        (
            (C1_map, "(d) 1λ 700 nm Contrast (z=60°, σ=2 nm)\nAnisotropic Butterfly Halo Along Zenith"),
            (C2_map, "(e) 2λ 600/750 Wiener Contrast (σ=2 nm)\n300× Suppression at 3 λ/D!"),
        )
    ):
        ax = axes[1, col_i]
        im = ax.imshow(
            cmap_data,
            origin="lower",
            extent=[-25, 25, -25, 25],
            cmap="inferno",
            norm=LogNorm(vmin=1e-7, vmax=3e-4),
        )
        ax.set_facecolor("#0f172a")
        ax.set_title(title_b)
        ax.set_xlabel("α_x (Zenith Axis) [λ/D]")
        if col_i == 0:
            ax.set_ylabel("α_y (Perpendicular) [λ/D]")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        if col_i == 1:
            cb.set_label("Raw Contrast C(α) @ 1650 nm")

    # (f) 1D radial contrast cuts
    ax = axes[1, 2]
    f_r = np.linspace(1.8 / D_m, 25.0 / D_m, 180)
    phi_r = np.array([0.0, 0.5 * math.pi])
    Phi_r, Hp_r, Hc_r, gs_r, _, _ = build_channel_transfers(
        60.0, [0.60, 0.70, 0.75], MK_LAYERS, SITE_ALT_M, f_r, phi_r
    )
    beta_p = 1.8
    pn_c0 = pn0 / (4.0 * beta_p * beta_p)
    pn_c1 = pn1 / (4.0 * beta_p * beta_p)
    pn_c2 = pn2 / (4.0 * beta_p * beta_p)

    w1s_r = np.full((len(f_r), 2, 1), 1.0 / gs_r[0.70], dtype=np.complex128)
    w2l_r = np.zeros((len(f_r), 2, 2), dtype=np.complex128)
    w2l_r[:, :, 0] = -E_lin / gs_r[0.60]
    w2l_r[:, :, 1] = (1.0 + E_lin) / gs_r[0.75]
    p1s_r = eval_weights_on_atm(w1s_r, Phi_r, [Hp_r[0.70]], Hp_r[1.65], [pn0])[0]
    p1w_r = wiener_residual_psd(Phi_r, [Hp_r[0.70]], Hp_r[1.65], [pn0])[0]
    p1c_r = wiener_residual_psd(Phi_r, [Hp_r[0.70], Hc_r[0.70]], Hp_r[1.65], [pn0, pn_c0])[0]
    p2l_r = eval_weights_on_atm(w2l_r, Phi_r, [Hp_r[0.60], Hp_r[0.75]], Hp_r[1.65], [pn1, pn2])[0]
    p2w_r = wiener_residual_psd(Phi_r, [Hp_r[0.60], Hp_r[0.75]], Hp_r[1.65], [pn1, pn2])[0]
    p2c_r = wiener_residual_psd(
        Phi_r, [Hp_r[0.60], Hp_r[0.75], Hc_r[0.60], Hc_r[0.75]], Hp_r[1.65], [pn1, pn2, pn_c1, pn_c2]
    )[0]
    p_sc_r = sum(Phi_r[k] * (np.abs(Hc_r[1.65][k]) ** 2) for k in range(len(MK_LAYERS)))

    sep_r = f_r * D_m
    ax.plot(sep_r, p1s_r[:, 0] * fac, color="#dc2626", lw=2.2, label="1λ 700 nm Scaled (∥ zenith)")
    ax.plot(sep_r, p1w_r[:, 0] * fac, color="#ea580c", lw=1.6, ls="--", label="1λ 700 nm Wiener (∥)")
    ax.plot(sep_r, p1c_r[:, 0] * fac, color="#0284c7", lw=1.8, ls="-.", label="1λ 700 nm Pha+Amp (∥)")
    ax.plot(sep_r, p2l_r[:, 0] * fac, color="#9333ea", lw=1.5, ls=":", label="2λ 600/750 Linear (∥)")
    ax.plot(sep_r, p2w_r[:, 0] * fac, color="#059669", lw=2.3, label="2λ 600/750 Wiener (∥)")
    ax.plot(sep_r, p2c_r[:, 0] * fac, color="#0f172a", lw=1.6, ls="--", label="2λ 600/750 Pha+Amp (∥)")
    ax.plot(sep_r, p_sc_r[:, 0] * fac, color="#64748b", lw=1.8, ls=":", label="H-band Scintillation (uncorr.)")
    ax.plot(sep_r, p1s_r[:, 1] * fac, color="#dc2626", lw=1.0, alpha=0.5, ls=":", label="1λ 700 nm Scaled (⊥ zenith)")
    ax.set_yscale("log")
    ax.set_xlim(2, 25)
    ax.set_ylim(5e-8, 5e-4)
    ax.set_xlabel("Angular Separation α [λ/D @ 1650 nm]")
    ax.set_ylabel("Raw Coronagraphic Contrast C(α)")
    ax.set_title("(f) Contrast Profiles Along Zenith (z=60°, σ_n0=2 nm)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)
    ax.grid(True, which="both", alpha=0.45)

    fig.suptitle(
        "Split-Step Wave-Optics Subaru Pupil Residuals & H-Band Coronagraphic Chromatic Halo (z = 60°)",
        fontsize=12.0,
        fontweight="bold",
    )
    path = out_dir / "fig3_waveoptics_2d_maps_and_butterfly.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _make_fig4(out_dir: Path, manifest: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.0), constrained_layout=True)

    D_m = DEFAULT_D_M
    beta_p = 1.8
    sn_m0 = float(manifest["dispersion"]["sn_m0_nm"])
    f, w_f, phi, w_phi = build_polar_f_grid(
        f_min=1e-9, f_max=200.0, n_panels_low=35, n_panels_mid=85, n_panels_hi=45, gl_order=8, nphi=56
    )
    F_pr, _ = aperture_filters(f, D_m)
    mask_dm = (f <= DEFAULT_F_DM_CUT).astype(np.float64)
    A_f_dm = float(np.sum(2.0 * math.pi * w_f * F_pr * mask_dm))

    def int_nm(psd: np.ndarray) -> float:
        return math.sqrt(max(0.0, float(np.sum(w_f * F_pr * mask_dm * (np.sum(psd, axis=1) * w_phi))))) * 1e9

    # (a) Noiseless comparison
    ax = axes[0, 0]
    nl = manifest["extrap_noiseless"]
    zs = [r["z_deg"] for r in nl]
    ax.plot(zs, [r["dm_1u"] for r in nl], color="#64748b", lw=1.6, ls=":", label="1λ 700 nm Unscaled (naive CL)")
    ax.plot(zs, [r["dm_1s"] for r in nl], color="#dc2626", lw=2.3, label="1λ 700 nm Refractivity-Scaled")
    ax.plot(zs, [r["dm_1w"] for r in nl], color="#ea580c", lw=1.8, ls="--", label="1λ 700 nm Optimal Wiener")
    ax.plot(zs, [r["dm_1c"] for r in nl], color="#0284c7", lw=1.9, ls="-.", label="1λ 700 nm Phase+Amp Wiener")
    ax.plot(zs, [r["dm_2l"] for r in nl], color="#9333ea", lw=2.0, ls="--", label="2λ 600/750 Model-Free Linear")
    ax.plot(zs, [max(r["dm_2w"], 0.04) for r in nl], color="#059669", lw=2.4, label="2λ 600/750 Optimal Wiener")
    ax.plot(zs, [max(r["dm_2c"], 0.05) for r in nl], color="#0f172a", lw=1.6, ls=":", label="2λ 600/750 Phase+Amp Wiener")
    ax.set_yscale("log")
    ax.set_xlim(0, 75)
    ax.set_ylim(0.05, 250)
    ax.set_xlabel("Zenith Angle z [deg]")
    ax.set_ylabel("In-Band Residual WFE [nm RMS, DM25]")
    ax.set_title("(a) Bright-Star (Noiseless) Limit Across Zenith Angles")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)
    ax.grid(True, which="both", alpha=0.45)

    # (b) Noise trade-off at z = 45 & 60 deg
    ax = axes[0, 1]
    sig_grid = np.geomspace(0.3, 45.0, 28)
    for z_d, ls_z, al_z in ((60, "-", 1.0), (45, "--", 0.75)):
        Phi_lay, Hp, Hc, gs, _, _ = build_channel_transfers(
            z_d, [0.60, 0.70, 0.75], MK_LAYERS, SITE_ALT_M, f, phi
        )
        E = (gs[0.75] - 1.0) / (gs[0.60] - gs[0.75])
        w1s = np.full((len(f), len(phi), 1), 1.0 / gs[0.70], dtype=np.complex128)
        w2l = np.zeros((len(f), len(phi), 2), dtype=np.complex128)
        w2l[:, :, 0] = -E / gs[0.60]
        w2l[:, :, 1] = (1.0 + E) / gs[0.75]
        v1s, v1w, v1c, v2l, v2w = [], [], [], [], []
        for sn in sig_grid:
            pn0 = ((sn * 1e-9) ** 2) / A_f_dm
            pn_c0 = pn0 / (4.0 * beta_p * beta_p)
            pn1 = pn0 * ((0.60 / 0.70) ** 2) / 0.50
            pn2 = pn0 * ((0.75 / 0.70) ** 2) / 0.50
            v1s.append(int_nm(eval_weights_on_atm(w1s, Phi_lay, [Hp[0.70]], Hp[1.65], [pn0])[0]))
            v1w.append(int_nm(wiener_residual_psd(Phi_lay, [Hp[0.70]], Hp[1.65], [pn0])[0]))
            v1c.append(int_nm(wiener_residual_psd(Phi_lay, [Hp[0.70], Hc[0.70]], Hp[1.65], [pn0, pn_c0])[0]))
            v2l.append(int_nm(eval_weights_on_atm(w2l, Phi_lay, [Hp[0.60], Hp[0.75]], Hp[1.65], [pn1, pn2])[0]))
            v2w.append(int_nm(wiener_residual_psd(Phi_lay, [Hp[0.60], Hp[0.75]], Hp[1.65], [pn1, pn2])[0]))
        sfx = f" (z={z_d}°)"
        ax.plot(sig_grid, v1s, color="#dc2626", lw=2.0 if z_d == 60 else 1.4, ls=ls_z, alpha=al_z, label="1λ 700 Scaled" + sfx)
        ax.plot(sig_grid, v1w, color="#ea580c", lw=1.7 if z_d == 60 else 1.2, ls=ls_z, alpha=al_z, label="1λ 700 Wiener" + sfx)
        ax.plot(sig_grid, v2l, color="#9333ea", lw=1.7 if z_d == 60 else 1.2, ls=ls_z, alpha=al_z, label="2λ Linear (3.98× noise!)" + sfx)
        ax.plot(sig_grid, v2w, color="#059669", lw=2.3 if z_d == 60 else 1.5, ls=ls_z, alpha=al_z, label="2λ Wiener" + sfx)
        if z_d == 60:
            ax.plot(sig_grid, v1c, color="#0284c7", lw=1.9, ls="-.", label="1λ 700 Pha+Amp (z=60°)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.3, 45.0)
    ax.set_ylim(3.0, 220.0)
    ax.set_xlabel("Single-WFS In-Band Noise σ_n0 [nm RMS] (Fixed Total Visible Flux)")
    ax.set_ylabel("Total In-Band WFE (Chromatic + Noise) [nm RMS]")
    ax.set_title("(b) Equal-Flux Noise Trade-Off at z = 60° (solid) & z = 45° (dashed)", pad=32)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.8)
    ax.grid(True, which="both", alpha=0.45)

    ax_m = ax.twiny()
    ax_m.set_xscale("log")
    ax_m.set_xlim(0.3, 45.0)
    m_ticks = [0, 2, 4, 6, 8]
    ax_m.set_xticks([sn_m0 * (10.0 ** (0.2 * m)) for m in m_ticks])
    ax_m.set_xticklabels([f"m_R={m}" for m in m_ticks], fontsize=7.8)
    ax_m.set_xlabel("Approx. Subaru/SCExAO Guide-Star Magnitude (τ_eff = 2 ms)", fontsize=8.3)

    # (c) 2D Operating-Regime Map
    ax = axes[1, 0]
    z_2d = np.linspace(10.0, 72.0, 22)
    s_2d = np.geomspace(0.5, 35.0, 24)
    gain_pct = np.zeros((len(s_2d), len(z_2d)))
    lin_adv = np.zeros((len(s_2d), len(z_2d)))
    for j, zd in enumerate(z_2d):
        Phi_lay, Hp, _, gs, _, _ = build_channel_transfers(
            float(zd), [0.60, 0.70, 0.75], MK_LAYERS, SITE_ALT_M, f, phi
        )
        E = (gs[0.75] - 1.0) / (gs[0.60] - gs[0.75])
        w2l = np.zeros((len(f), len(phi), 2), dtype=np.complex128)
        w2l[:, :, 0] = -E / gs[0.60]
        w2l[:, :, 1] = (1.0 + E) / gs[0.75]
        w1s = np.full((len(f), len(phi), 1), 1.0 / gs[0.70], dtype=np.complex128)
        for i, sn in enumerate(s_2d):
            pn0 = ((sn * 1e-9) ** 2) / A_f_dm
            pn1 = pn0 * ((0.60 / 0.70) ** 2) / 0.50
            pn2 = pn0 * ((0.75 / 0.70) ** 2) / 0.50
            v1w = int_nm(wiener_residual_psd(Phi_lay, [Hp[0.70]], Hp[1.65], [pn0])[0])
            v2w = int_nm(wiener_residual_psd(Phi_lay, [Hp[0.60], Hp[0.75]], Hp[1.65], [pn1, pn2])[0])
            v1s = int_nm(eval_weights_on_atm(w1s, Phi_lay, [Hp[0.70]], Hp[1.65], [pn0])[0])
            v2l = int_nm(eval_weights_on_atm(w2l, Phi_lay, [Hp[0.60], Hp[0.75]], Hp[1.65], [pn1, pn2])[0])
            gain_pct[i, j] = (1.0 - v2w / max(v1w, 1e-9)) * 100.0
            lin_adv[i, j] = v1s - v2l

    Z2, S2 = np.meshgrid(z_2d, s_2d)
    cf = ax.contourf(Z2, S2, gain_pct, levels=np.linspace(0, 80, 17), cmap="YlGnBu", extend="max")
    cs = ax.contour(Z2, S2, gain_pct, levels=[10, 25, 40, 60, 75], colors="#0f172a", linewidths=1.1)
    ax.clabel(cs, fmt="%d%%", fontsize=7.8, inline=True)
    ax.contour(Z2, S2, lin_adv, levels=[0.0], colors="#dc2626", linewidths=2.0, linestyles="--")
    ax.text(
        57.0,
        10.5,
        "Naive 2λ Linear\nbreak-even",
        color="#dc2626",
        fontsize=7.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#dc2626", alpha=0.88),
    )
    ax.set_yscale("log")
    ax.set_xlabel("Zenith Angle z [deg]")
    ax.set_ylabel("Single-WFS In-Band Noise σ_n0 [nm RMS]")
    ax.set_title("(c) 2λ Wiener WFE Reduction vs 1λ Wiener [%] Across (z, σ_n0)")
    cb = fig.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label("WFE Reduction vs 1λ Wiener [%]")
    ax.grid(True, which="both", alpha=0.35)

    # (d) Mechanics of 2λ Wiener weights along zenith
    ax = axes[1, 1]
    f_w = np.linspace(0.05, 3.5, 200)
    Phi_w, Hp_w, _, _, _, _ = build_channel_transfers(
        60.0, [0.60, 0.70, 0.75], MK_LAYERS, SITE_ALT_M, f_w, np.array([0.0, 0.5 * math.pi])
    )
    pn0_5 = ((5.0e-9) ** 2) / A_f_dm
    pn1_5 = pn0_5 * ((0.60 / 0.70) ** 2) / 0.50
    pn2_5 = pn0_5 * ((0.75 / 0.70) ** 2) / 0.50
    _, w2_opt = wiener_residual_psd(Phi_w, [Hp_w[0.60], Hp_w[0.75]], Hp_w[1.65], [pn1_5, pn2_5])
    g600 = np.conj(w2_opt[:, 0, 0])
    g750 = np.conj(w2_opt[:, 0, 1])
    g600_perp = np.conj(w2_opt[:, 1, 0])
    g750_perp = np.conj(w2_opt[:, 1, 1])

    sep_w = f_w * D_m
    ax.plot(sep_w, g750.real, color="#dc2626", lw=2.2, label="Re(w_750) ∥ zenith")
    ax.plot(sep_w, g600.real, color="#2563eb", lw=2.2, label="Re(w_600) ∥ zenith")
    ax.plot(sep_w, g750.imag, color="#dc2626", lw=1.5, ls="--", label="Im(w_750) ∥ zenith (shift)")
    ax.plot(sep_w, g600.imag, color="#2563eb", lw=1.5, ls="--", label="Im(w_600) ∥ zenith (shift)")
    ax.plot(sep_w, g750_perp.real, color="#059669", lw=1.6, ls=":", label="Re(w_750) ⊥ zenith (avg)")
    ax.plot(sep_w, g600_perp.real, color="#0f172a", lw=1.4, ls=":", label="Re(w_600) ⊥ zenith (avg)")
    ax.axhline(2.38, color="#dc2626", lw=0.8, ls="-.", alpha=0.45)
    ax.axhline(-1.38, color="#2563eb", lw=0.8, ls="-.", alpha=0.45)
    ax.axhline(0.0, color="#64748b", lw=0.7)
    ax.text(21.5, 2.43, "+(1+E) = +2.38", fontsize=7.3, color="#dc2626", ha="right")
    ax.text(21.5, -1.62, "−E = −1.38", fontsize=7.3, color="#2563eb", ha="right")
    ax.set_xlim(0.4, 25.0)
    ax.set_ylim(-2.1, 2.9)
    ax.set_xlabel("Spatial Frequency [cycles/pupil = λ/D]")
    ax.set_ylabel("Wiener Filter Weight w(f)")
    ax.set_title("(d) 2λ Wiener Weights vs Spatial Freq. (z=60°, σ_n0=5 nm)")
    ax.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=7.1)
    ax.grid(True)

    fig.suptitle(
        "Dual-Wavelength Extrapolation (600 & 750 nm → 1650 nm): Performance, Noise Trade-Off & Mechanics",
        fontsize=12.0,
        fontweight="bold",
    )
    path = out_dir / "fig4_dual_wavelength_extrapolation_performance.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _make_fig5(out_dir: Path, manifest: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), constrained_layout=True)

    D_m = DEFAULT_D_M
    beta_p = 1.8
    f, w_f, phi, w_phi = build_polar_f_grid(
        f_min=1e-9, f_max=200.0, n_panels_low=35, n_panels_mid=85, n_panels_hi=45, gl_order=8, nphi=56
    )
    F_pr, _ = aperture_filters(f, D_m)
    mask_dm = (f <= DEFAULT_F_DM_CUT).astype(np.float64)
    A_f_dm = float(np.sum(2.0 * math.pi * w_f * F_pr * mask_dm))

    def int_nm(psd: np.ndarray, msk: np.ndarray = mask_dm) -> float:
        return math.sqrt(max(0.0, float(np.sum(w_f * F_pr * msk * (np.sum(psd, axis=1) * w_phi))))) * 1e9

    # (a) Wavelength-pair comparison from manifest
    ax = axes[0, 0]
    pairs = manifest["wavelength_pairs"]
    x = np.arange(len(pairs))
    bw = 0.21
    ax.bar(x - 1.5 * bw, [p["by_sig"]["0"]["wnr"] for p in pairs], bw, color="#059669", label="2λ Wiener (σ_n0=0)")
    ax.bar(x - 0.5 * bw, [p["by_sig"]["2"]["wnr"] for p in pairs], bw, color="#2563eb", label="2λ Wiener (σ_n0=2 nm)")
    ax.bar(x + 0.5 * bw, [p["by_sig"]["2"]["lin"] for p in pairs], bw, color="#9333ea", alpha=0.85, label="2λ Linear (σ_n0=2 nm)")
    ax.bar(x + 1.5 * bw, [p["by_sig"]["10"]["wnr"] for p in pairs], bw, color="#ea580c", label="2λ Wiener (σ_n0=10 nm)")
    ax.axhline(29.4, color="#dc2626", ls="--", lw=1.3, label="1λ 700 nm Wiener (σ=2 nm: 29.4 nm)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p['w1_nm']}+{p['w2_nm']}\n(E={p['E_lev']:.2f})" for p in pairs], fontsize=7.8)
    ax.set_ylabel("Total In-Band WFE [nm RMS, DM25]")
    ax.set_title("(a) Wavelength-Pair Comparison at z = 60° (DM25)")
    ax.set_ylim(0, 35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)
    ax.grid(True, axis="y")

    # (b) Differential pupil registration tolerance
    ax = axes[0, 1]
    Phi60, _, _, gs60, _, _ = build_channel_transfers(60.0, [0.60, 0.75], MK_LAYERS, SITE_ALT_M, f, phi)
    E0 = (gs60[0.75] - 1.0) / (gs60[0.60] - gs60[0.75])
    f_par = f[:, None] * np.cos(phi)[None, :]
    dx_mm_arr = np.linspace(0.0, 15.0, 61)
    reg_dm, reg_full = [], []
    for dx_mm in dx_mm_arr:
        dx_m = dx_mm * 1e-3
        psd_r = sum(Phi60[k] * (E0 ** 2) * 2.0 * (1.0 - np.cos(2.0 * math.pi * f_par * dx_m)) for k in range(len(MK_LAYERS)))
        reg_dm.append(int_nm(psd_r, mask_dm))
        reg_full.append(int_nm(psd_r, np.ones_like(f)))
    ax.plot(dx_mm_arr, reg_dm, color="#dc2626", lw=2.3, label="Injected WFE (DM25 in-band, z=60°)")
    ax.plot(dx_mm_arr, reg_full, color="#0f172a", lw=1.7, ls="--", label="Injected WFE (Full bandwidth)")
    ax.axhline(5.34, color="#059669", ls=":", lw=1.4, label="2λ Wiener chromatic floor (z=60°: 5.3 nm)")
    ax.axhline(13.07, color="#2563eb", ls="-.", lw=1.3, label="1λ Scaled chromatic WFE (z=45°: 13.1 nm)")
    ax.axvspan(0.0, 2.0, color="#dcfce7", alpha=0.65, label="Required tolerance (δx ≲ 2 mm = 0.025% D)")
    ax.set_xlabel("Differential 600–750 nm Pupil Shift δx_reg [mm on 7.95 m Primary]")
    ax.set_ylabel("Injected Extrapolation Error [nm RMS]")
    ax.set_title("(b) Inter-Channel Pupil Registration Tolerance (E = 1.38)")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 52)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)
    ax.grid(True)

    # (c) Cn2 prior mismatch robustness
    ax = axes[1, 0]
    mm = {int(r["z_deg"]): r for r in manifest["mismatch"]}
    labels_m = [
        "1λ Scaled",
        "1λ Wiener\n(Oracle)",
        "1λ Wiener\n(Mismatched)",
        "2λ Linear\n(Model-Free)",
        "2λ Wiener\n(Oracle)",
        "2λ Wiener\n(Mismatched)",
    ]
    keys_m = ["wfe_1s", "wfe_1w_oracle", "wfe_1w_mism", "wfe_2l", "wfe_2w_oracle", "wfe_2w_mism"]
    vals_45 = [mm[45][k] for k in keys_m]
    vals_60 = [mm[60][k] for k in keys_m]
    xm = np.arange(len(labels_m))
    ax.bar(xm - 0.18, vals_45, 0.34, color="#3b82f6", label="z = 45° (True atm = 50% FA)")
    ax.bar(xm + 0.18, vals_60, 0.34, color="#dc2626", label="z = 60° (True atm = 50% FA)")
    for i in range(len(labels_m)):
        ax.text(xm[i] + 0.18, vals_60[i] + 0.8, f"{vals_60[i]:.1f}", ha="center", fontsize=7.3, fontweight="bold", color="#991b1b")
        ax.text(xm[i] - 0.18, vals_45[i] + 0.8, f"{vals_45[i]:.1f}", ha="center", fontsize=7.3, color="#1d4ed8")
    ax.set_xticks(xm)
    ax.set_xticklabels(labels_m, fontsize=7.4)
    ax.set_ylabel("Total In-Band WFE [nm RMS, σ_n0=2 nm]")
    ax.set_title("(c) Robustness to Severe Cn²(h) Prior Mismatch (29% → 50% FA)")
    ax.set_ylim(0, 52)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, axis="y")

    # (d) Complementarity of dual-wavelength vs pupil-amplitude sensing
    ax = axes[1, 1]
    f_sp = np.linspace(0.15, 3.2, 120)
    Phi_s, Hp_s, Hc_s, gs_s, _, _ = build_channel_transfers(
        60.0, [0.60, 0.70, 0.75], MK_LAYERS, SITE_ALT_M, f_sp, np.array([0.0])
    )
    pn0 = ((2.0e-9) ** 2) / A_f_dm
    pn1 = pn0 * ((0.60 / 0.70) ** 2) / 0.50
    pn2 = pn0 * ((0.75 / 0.70) ** 2) / 0.50
    pn_c0 = pn0 / (4.0 * beta_p * beta_p)
    pn_c1 = pn1 / (4.0 * beta_p * beta_p)
    pn_c2 = pn2 / (4.0 * beta_p * beta_p)
    w1s_s = np.full((len(f_sp), 1, 1), 1.0 / gs_s[0.70], dtype=np.complex128)
    p1s_s = eval_weights_on_atm(w1s_s, Phi_s, [Hp_s[0.70]], Hp_s[1.65], [pn0])[0]
    p1c_s = wiener_residual_psd(Phi_s, [Hp_s[0.70], Hc_s[0.70]], Hp_s[1.65], [pn0, pn_c0])[0]
    p2w_s = wiener_residual_psd(Phi_s, [Hp_s[0.60], Hp_s[0.75]], Hp_s[1.65], [pn1, pn2])[0]
    p2c_s = wiener_residual_psd(
        Phi_s, [Hp_s[0.60], Hp_s[0.75], Hc_s[0.60], Hc_s[0.75]], Hp_s[1.65], [pn1, pn2, pn_c1, pn_c2]
    )[0]

    sep_sp = f_sp * D_m
    ax.plot(sep_sp, np.sqrt(p1s_s[:, 0]) * 1e9, color="#dc2626", lw=2.0, label="1λ 700 nm Scaled")
    ax.plot(sep_sp, np.sqrt(p1c_s[:, 0]) * 1e9, color="#0284c7", lw=2.1, ls="-.", label="1λ 700 nm Phase + Pupil Amp")
    ax.plot(sep_sp, np.sqrt(p2w_s[:, 0]) * 1e9, color="#059669", lw=2.2, label="2λ 600/750 nm Phase-Only Wiener")
    ax.plot(sep_sp, np.sqrt(p2c_s[:, 0]) * 1e9, color="#0f172a", lw=1.8, ls="--", label="2λ 600/750 nm Phase + Amp Wiener")
    ax.axvspan(1.2, 8.5, color="#ecfdf5", alpha=0.7)
    ax.text(4.8, 0.72, "Inner Working Angle\n(2λ wins by 5–14×\nin contrast)", fontsize=7.6, color="#065f46", ha="center", fontweight="bold")
    ax.text(17.5, 0.72, "Outer Dark Hole\n(Pupil amp χ excels)", fontsize=7.6, color="#0369a1", ha="center", fontweight="bold")
    ax.set_yscale("log")
    ax.set_xlim(1.2, 25.0)
    ax.set_ylim(0.5, 45.0)
    ax.set_xlabel("Spatial Frequency Along Zenith Axis [cycles/pupil = λ/D]")
    ax.set_ylabel("Residual Amplitude Spectral Density [nm·m]")
    ax.set_title("(d) Complementarity: Dual-λ vs Pupil-Amplitude Sensing (z=60°, σ_n0=2 nm)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax.grid(True, which="both", alpha=0.45)

    fig.suptitle(
        "Engineering Trade-Offs: Wavelength Baselines, Registration Tolerance, Robustness & Amplitude Sensing",
        fontsize=12.0,
        fontweight="bold",
    )
    path = out_dir / "fig5_engineering_trades_and_baselines.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def render_all_figures(out_dir: Path, manifest: dict[str, Any]) -> list[Path]:
    """Render all 5 publication-quality figures into out_dir."""
    _set_style()
    return [
        _make_fig1(out_dir),
        _make_fig2(out_dir, manifest),
        _make_fig3(out_dir),
        _make_fig4(out_dir, manifest),
        _make_fig5(out_dir, manifest),
    ]
