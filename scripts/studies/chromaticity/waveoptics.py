#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Multi-layer nonlinear split-step Fresnel wave-optics validation on circular
and Subaru Nasmyth-IR entrance pupils.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .physics import (
    C_KOLM,
    DEFAULT_D_M,
    MK_LAYERS,
    SITE_ALT_M,
    aperture_filters,
    build_N_profile,
    build_polar_f_grid,
    exact_spherical_ray_trace,
    solve_r0_vk_500,
)


def make_circular_pupil(N: int, L_m: float, D_m: float = DEFAULT_D_M) -> np.ndarray:
    """Boolean clear circular entrance pupil mask."""
    coords = (np.arange(N) - N / 2) * (L_m / N)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    return xx * xx + yy * yy <= (0.5 * D_m) ** 2


def make_subaru_pupil(N: int, L_m: float, D_m: float = DEFAULT_D_M) -> np.ndarray:
    """Boolean Subaru Nasmyth-IR entrance pupil matching cacaosim_pupil.c."""
    coords = (np.arange(N) - N / 2) * (L_m / N)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r_out = 0.5 * D_m
    r_in = 0.307 * r_out
    r2 = xx * xx + yy * yy
    mask = (r2 <= r_out * r_out) & (r2 >= r_in * r_in)

    half_w = 0.5 * 0.02314 * D_m
    off = 0.08289 * D_m
    ang = math.radians(51.75)
    ca, sa = math.cos(ang), math.sin(ang)
    for ox, oy, cx, sy in (
        (off, 0.0, ca, sa),
        (off, 0.0, ca, -sa),
        (-off, 0.0, -ca, sa),
        (-off, 0.0, -ca, -sa),
    ):
        vx = xx - ox
        vy = yy - oy
        along = vx * cx + vy * sy
        perp = np.abs(vx * (-sy) + vy * cx)
        mask &= ~((along >= 0.0) & (perp <= half_w))
    return mask


def fresnel_propagate(
    field: np.ndarray,
    lam_m: float,
    dist_m: float,
    f2: np.ndarray,
) -> np.ndarray:
    """Paraxial angular-spectrum Fresnel propagation step."""
    if dist_m <= 0.0:
        return field
    H = np.exp(-1j * math.pi * lam_m * dist_m * f2)
    return np.fft.ifft2(np.fft.fft2(field) * H)


def extract_continuous_phase(U_field: np.ndarray, phi_geom: np.ndarray) -> np.ndarray:
    """Unwrap propagated pupil phase relative to continuous geometric reference phase."""
    return phi_geom + np.angle(U_field * np.exp(-1j * phi_geom))


def run_waveoptics_validation(
    *,
    z_deg_list: tuple[float, ...] = (0.0, 30.0, 45.0, 60.0, 70.0),
    N: int = 512,
    L_m: float = 16.0,
    D_m: float = DEFAULT_D_M,
    seeing_500: float = 0.65,
    n_real: int = 16,
    seed: int = 20261128,
) -> list[dict[str, float]]:
    """Run nonlinear multi-layer split-step Fresnel MC validation vs analytical Rytov."""
    rng = np.random.default_rng(seed)
    dx = L_m / N
    df = 1.0 / L_m
    fx = np.fft.fftfreq(N, d=dx)
    fy = np.fft.fftfreq(N, d=dx)
    FY, FX = np.meshgrid(fy, fx, indexing="ij")
    F2 = FX * FX + FY * FY
    F_abs = np.sqrt(F2)

    pup_circ = make_circular_pupil(N, L_m, D_m)
    pup_sub = make_subaru_pupil(N, L_m, D_m)
    f_dm_cut = 25.0 / D_m
    dm_fft_mask = F_abs <= f_dm_cut

    h_arr = np.array([L[0] for L in MK_LAYERS], dtype=np.float64)
    cn2_raw = np.array([L[1] for L in MK_LAYERS], dtype=np.float64)
    w_layers = cn2_raw / np.sum(cn2_raw)
    L0_layers = np.array([L[4] for L in MK_LAYERS], dtype=np.float64)
    n_lay = len(MK_LAYERS)

    r0_500 = solve_r0_vk_500(seeing_500, MK_LAYERS)
    N_500 = build_N_profile(0.50, h_arr)
    wls_um = [0.60, 0.70, 0.75, 1.65]
    N_wl = {w: build_N_profile(w, h_arr) for w in wls_um}
    gamma_wl = {w: N_wl[w] / N_wl[1.65] for w in wls_um}
    N_site_165 = float(build_N_profile(1.65, np.array([SITE_ALT_M]))[0])
    gamma_site = {
        w: float(build_N_profile(w, np.array([SITE_ALT_M]))[0]) / N_site_165 for w in wls_um
    }
    g_scale_700 = 1.0 / gamma_site[0.70]
    E_lin = (gamma_site[0.75] - 1.0) / (gamma_site[0.60] - gamma_site[0.75])

    opd_prefac = ((0.50e-6 / (2.0 * math.pi)) ** 2) * C_KOLM * (r0_500 ** (-5.0 / 3.0))
    sqrt_psd_base = []
    for k in range(n_lay):
        inv_L02 = 1.0 / (L0_layers[k] ** 2)
        n_rat = N_wl[1.65][k] / N_500[k]
        psd_k = opd_prefac * (n_rat ** 2) * w_layers[k] * ((F2 + inv_L02) ** (-11.0 / 6.0))
        psd_k[0, 0] = 0.0
        sqrt_psd_base.append(np.sqrt(psd_k) * df * (N * N))

    # Matched analytical grid [1/L_m, f_Nyq]
    f_an, wf_an, phi_an, wphi_an = build_polar_f_grid(
        f_min=1.0 / L_m,
        f_max=0.5 / dx,
        n_panels_low=28,
        n_panels_mid=75,
        n_panels_hi=45,
        gl_order=8,
        nphi=56,
    )
    F_pr_an, _ = aperture_filters(f_an, D_m)
    mask_dm_an = (f_an <= f_dm_cut).astype(np.float64)
    f_par_an = f_an[:, None] * np.cos(phi_an)[None, :]
    f2_an = f_an * f_an

    summary: list[dict[str, float]] = []
    for z_deg in z_deg_list:
        z_rad = math.radians(z_deg)
        sec_z = 1.0 / math.cos(z_rad)
        sqrt_secz = math.sqrt(sec_z)

        drp: dict[float, np.ndarray] = {}
        spath: dict[float, np.ndarray] = {}
        for w in wls_um:
            _, _, _, _, s_k, drp_k, _ = exact_spherical_ray_trace(w, z_rad, h_arr)
            drp[w] = drp_k
            spath[w] = s_k

        psd_shr_an = np.zeros((len(f_an), len(phi_an)))
        psd_scl_an = np.zeros_like(psd_shr_an)
        psd_sch_an = np.zeros_like(psd_shr_an)
        psd_chi7_an = np.zeros_like(psd_shr_an)
        psd_lin2_an = np.zeros_like(psd_shr_an)
        for k in range(n_lay):
            inv_L02 = 1.0 / (L0_layers[k] ** 2)
            n_rat = N_wl[1.65][k] / N_500[k]
            Phi_k = (
                opd_prefac
                * (n_rat ** 2)
                * w_layers[k]
                * sec_z
                * ((f2_an + inv_L02) ** (-11.0 / 6.0))
            )[:, None]
            H_s = np.cos(math.pi * 1.65e-6 * spath[1.65][k] * f2_an)[:, None]
            S_s = np.sin(math.pi * 1.65e-6 * spath[1.65][k] * f2_an)[:, None]
            H_7 = (
                gamma_wl[0.70][k]
                * np.exp(1j * 2.0 * math.pi * f_par_an * (drp[0.70][k] - drp[1.65][k]))
                * np.cos(math.pi * 0.70e-6 * spath[0.70][k] * f2_an)[:, None]
            )
            S_7 = gamma_wl[0.70][k] * np.sin(math.pi * 0.70e-6 * spath[0.70][k] * f2_an)[:, None]
            H_6 = (
                gamma_wl[0.60][k]
                * np.exp(1j * 2.0 * math.pi * f_par_an * (drp[0.60][k] - drp[1.65][k]))
                * np.cos(math.pi * 0.60e-6 * spath[0.60][k] * f2_an)[:, None]
            )
            H_75 = (
                gamma_wl[0.75][k]
                * np.exp(1j * 2.0 * math.pi * f_par_an * (drp[0.75][k] - drp[1.65][k]))
                * np.cos(math.pi * 0.75e-6 * spath[0.75][k] * f2_an)[:, None]
            )
            psd_shr_an += Phi_k * (
                2.0 * (1.0 - np.cos(2.0 * math.pi * f_par_an * (drp[0.70][k] - drp[1.65][k])))
            )
            psd_scl_an += Phi_k * (np.abs(g_scale_700 * H_7 - H_s) ** 2)
            psd_sch_an += Phi_k * (S_s ** 2)
            psd_chi7_an += ((2.0 * math.pi / 0.70e-6) ** 2) * Phi_k * (S_7 ** 2)
            H_lin = (1.0 + E_lin) * (H_75 / gamma_site[0.75]) - E_lin * (H_6 / gamma_site[0.60])
            psd_lin2_an += Phi_k * (np.abs(H_lin - H_s) ** 2)

        def int_an(psd: np.ndarray, filt: np.ndarray) -> float:
            return math.sqrt(max(0.0, float(np.sum(wf_an * filt * (np.sum(psd, axis=1) * wphi_an)))))

        ramps = {
            w: [np.exp(1j * 2.0 * math.pi * FX * (drp[w][k] - drp[1.65][k])) for k in range(n_lay)]
            for w in wls_um
        }

        acc: dict[str, list[float]] = {
            k: []
            for k in (
                "shr",
                "scl_full",
                "scl_dm",
                "sub_full",
                "sub_dm",
                "scint_h",
                "chi7",
                "chi6",
                "lin2_dm",
                "lin2_full",
            )
        }
        n_pairs = (n_real + 1) // 2
        for _ in range(n_pairs):
            screens_0 = []
            screens_1 = []
            for k in range(n_lay):
                Z = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) * (
                    sqrt_psd_base[k] * sqrt_secz
                )
                c_scr = np.fft.ifft2(Z)
                screens_0.append(np.fft.fft2(c_scr.real))
                screens_1.append(np.fft.fft2(c_scr.imag))

            for scr_fft_list in (screens_0, screens_1):
                if len(acc["shr"]) >= n_real:
                    break
                W_geom: dict[float, np.ndarray] = {}
                W_fres: dict[float, np.ndarray] = {}
                A_fres: dict[float, np.ndarray] = {}
                for w in wls_um:
                    lam_m = w * 1e-6
                    k_wn = 2.0 * math.pi / lam_m
                    U = np.ones((N, N), dtype=np.complex128)
                    opd_g = np.zeros((N, N), dtype=np.float64)
                    for k in range(n_lay - 1, -1, -1):
                        w_lay = np.fft.ifft2(scr_fft_list[k] * ramps[w][k]).real * gamma_wl[w][k]
                        opd_g += w_lay
                        U = U * np.exp(1j * k_wn * w_lay)
                        s_next = spath[w][k - 1] if k > 0 else 0.0
                        U = fresnel_propagate(U, lam_m, spath[w][k] - s_next, F2)
                    W_geom[w] = opd_g
                    W_fres[w] = extract_continuous_phase(U, k_wn * opd_g) / k_wn
                    A_fres[w] = np.abs(U)

                def prms(arr: np.ndarray, msk: np.ndarray) -> float:
                    return float(np.std(arr[msk])) * 1e9

                def dm_lp(arr: np.ndarray) -> np.ndarray:
                    return np.fft.ifft2(np.fft.fft2(arr) * dm_fft_mask).real

                res_shr = g_scale_700 * W_geom[0.70] - W_geom[1.65]
                res_scl = g_scale_700 * W_fres[0.70] - W_fres[1.65]
                W_lin2 = (1.0 + E_lin) * (W_fres[0.75] / gamma_site[0.75]) - E_lin * (
                    W_fres[0.60] / gamma_site[0.60]
                )
                res_lin2 = W_lin2 - W_fres[1.65]

                chi_s = np.log(np.maximum(A_fres[1.65], 1e-6))
                chi_7 = np.log(np.maximum(A_fres[0.70], 1e-6))
                chi_6 = np.log(np.maximum(A_fres[0.60], 1e-6))

                acc["shr"].append(prms(res_shr, pup_circ))
                acc["scl_full"].append(prms(res_scl, pup_circ))
                acc["scl_dm"].append(prms(dm_lp(res_scl), pup_circ))
                acc["sub_full"].append(prms(res_scl, pup_sub))
                acc["sub_dm"].append(prms(dm_lp(res_scl), pup_sub))
                acc["scint_h"].append(prms((1.65e-6 / (2.0 * math.pi)) * chi_s, pup_circ))
                acc["chi7"].append(float(np.std(chi_7[pup_circ])))
                acc["chi6"].append(float(np.std(chi_6[pup_circ])))
                acc["lin2_full"].append(prms(res_lin2, pup_circ))
                acc["lin2_dm"].append(prms(dm_lp(res_lin2), pup_circ))

        def rms_m(lst: list[float]) -> float:
            a = np.asarray(lst, dtype=np.float64)
            return float(np.sqrt(np.mean(a * a)))

        summary.append(
            {
                "z_deg": float(z_deg),
                "sim_shr": rms_m(acc["shr"]),
                "ana_shr": int_an(psd_shr_an, F_pr_an) * 1e9,
                "sim_scl_full": rms_m(acc["scl_full"]),
                "ana_scl_full": int_an(psd_scl_an, F_pr_an) * 1e9,
                "sim_scl_dm": rms_m(acc["scl_dm"]),
                "ana_scl_dm": int_an(psd_scl_an, F_pr_an * mask_dm_an) * 1e9,
                "sim_sub_full": rms_m(acc["sub_full"]),
                "sim_sub_dm": rms_m(acc["sub_dm"]),
                "sim_scint_h": rms_m(acc["scint_h"]),
                "ana_scint_h": int_an(psd_sch_an, F_pr_an) * 1e9,
                "sim_chi7": rms_m(acc["chi7"]),
                "ana_chi7": int_an(psd_chi7_an, np.ones_like(f_an)),
                "sim_chi6": rms_m(acc["chi6"]),
                "sim_lin2_dm": rms_m(acc["lin2_dm"]),
                "ana_lin2_dm": int_an(psd_lin2_an, F_pr_an * mask_dm_an) * 1e9,
                "sim_lin2_full": rms_m(acc["lin2_full"]),
            }
        )
    return summary
