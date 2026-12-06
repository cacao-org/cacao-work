#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Atmospheric dispersion (Ciddor 1996), curved spherical-Earth Bouguer ray tracing,
exact 2D Fourier/Rytov chromatic WFE budgets, and dual-wavelength MMSE/Wiener solvers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import gamma as sp_gamma, j0, j1, jv, kv

RE_M = 6371000.0
RAD2ARCSEC = 180.0 * 3600.0 / math.pi
RAD2MAS = RAD2ARCSEC * 1000.0
SITE_ALT_M = 4205.0
DEFAULT_D_M = 7.95
DEFAULT_F_DM_CUT = 25.0 / DEFAULT_D_M  # 3.14465 m^-1 (SCExAO 50x50 DM control radius)

# Exact 7-layer Maunakea von Karman profile from
# AtmosphericTurbulenceSimul/src/AtmosphericTurbulence/atmturb_profile.c
MK_LAYERS: tuple[tuple[float, float, float, float, float, str], ...] = (
    (4215.0, 5.32, 6.50, 1.47, 25.0, "GL0 (0 m AGL)"),
    (4230.0, 1.47, 6.55, 1.57, 25.0, "GL1 (15 m AGL)"),
    (4349.0, 1.08, 6.60, 1.67, 25.0, "GL2 (134 m AGL)"),
    (5007.0, 2.11, 6.70, 1.77, 25.0, "BL3 (792 m AGL)"),
    (12000.0, 1.83, 22.00, 3.10, 100.0, "FA4 Jet (7.8 km AGL)"),
    (16200.0, 1.48, 9.50, 3.20, 100.0, "FA5 (12.0 km AGL)"),
    (23701.0, 0.697, 5.60, 3.30, 100.0, "FA6 (19.5 km AGL)"),
)

FA_HEAVY_LAYERS: tuple[tuple[float, float, float, float, float, str], ...] = (
    (4215.0, 3.50, 6.50, 1.47, 25.0, "GL0 (0 m AGL)"),
    (4349.0, 1.50, 6.60, 1.67, 25.0, "GL2 (134 m AGL)"),
    (12000.0, 2.50, 22.00, 3.10, 100.0, "FA4 Jet (7.8 km AGL)"),
    (16200.0, 1.80, 9.50, 3.20, 100.0, "FA5 (12.0 km AGL)"),
    (23701.0, 0.70, 5.60, 3.30, 100.0, "FA6 (19.5 km AGL)"),
)

# Exact Kolmogorov phase PSD normalization: Phi_phi(f) = C_KOLM * r0^(-5/3) * f^(-11/3)
C_KOLM = (24.0 / 5.0 * sp_gamma(6.0 / 5.0)) ** (5.0 / 6.0) * (
    sp_gamma(11.0 / 6.0) ** 2 / (2.0 * math.pi ** (11.0 / 3.0))
)

_R0_CACHE: dict[tuple[float, int, bool], float] = {}


def ciddor_n_minus_1_components(
    lam_um: float,
    P_hpa: float,
    T_c: float,
    rh_pct: float,
    xc_ppm: float = 415.0,
) -> tuple[float, float, float, float, float, float]:
    """Ciddor (1996, Appl. Opt. 35, 1566) moist-air refractivity matching cacaosim_disp.c.

    Returns (n_total - 1, n_dry_part, n_wet_part, rho_a [kg/m^3], rho_w [kg/m^3], p_v [Pa]).
    """
    sigma2 = 1.0 / (lam_um * lam_um)
    T_k = max(T_c + 273.15, 150.0)
    P_pa = P_hpa * 100.0

    k0, k1, k2, k3 = 238.0185, 5792105.0, 57.362, 167917.0
    n_as_m1 = (k1 / (k0 - sigma2) + k3 / (k2 - sigma2)) * 1.0e-8
    n_ax_m1 = n_as_m1 * (1.0 + 0.534e-6 * (xc_ppm - 450.0))

    cf = 1.022
    w0, w1, w2, w3 = 295.235, 2.6422, -0.032380, 0.004028
    n_ws_m1 = cf * (w0 + sigma2 * (w1 + sigma2 * (w2 + sigma2 * w3))) * 1.0e-8

    rh = min(max(rh_pct, 0.0), 100.0)
    svp = math.exp(
        1.2378847e-5 * T_k * T_k
        - 1.9121316e-2 * T_k
        + 33.93711047
        - 6.3431645e3 / T_k
    )
    f_enh = 1.00062 + 3.14e-8 * P_pa + 5.6e-7 * T_c * T_c
    p_v = min((rh * 0.01) * f_enh * svp, P_pa)
    x_w = p_v / P_pa if P_pa > 0.0 else 0.0

    a0, a1, a2 = 1.58123e-6, -2.9331e-8, 1.1043e-10
    b0, b1 = 5.707e-6, -2.051e-8
    c0, c1 = 1.9898e-4, -2.376e-6
    d0, e0 = 1.83e-11, -0.765e-8
    pt = P_pa / T_k
    Z = (
        1.0
        - pt
        * (
            a0
            + a1 * T_c
            + a2 * T_c * T_c
            + (b0 + b1 * T_c) * x_w
            + (c0 + c1 * T_c) * x_w * x_w
        )
        + pt * pt * (d0 + e0 * x_w * x_w)
    )

    R_gas = 8.314510
    M_a = 1.0e-3 * (28.9635 + 12.011e-6 * (xc_ppm - 400.0))
    M_w = 0.018015
    Z_a0, Z_w0 = 0.9995922115, 0.999621
    rho_axs = (101325.0 * M_a) / (Z_a0 * R_gas * 288.15)
    rho_ws = (1333.0 * M_w) / (Z_w0 * R_gas * 293.15)

    rho_a = ((P_pa * M_a) / (Z * R_gas * T_k)) * (1.0 - x_w)
    rho_w = ((P_pa * M_w) / (Z * R_gas * T_k)) * x_w

    n_dry = (rho_a / rho_axs) * n_ax_m1
    n_wet = (rho_w / rho_ws) * n_ws_m1
    return n_dry + n_wet, n_dry, n_wet, rho_a, rho_w, p_v


def us76_maunakea_pt(
    h_m: np.ndarray,
    P_site_hpa: float = 615.0,
    T_site_c: float = 2.0,
    rh_site_pct: float = 20.0,
    h_site_m: float = SITE_ALT_M,
    H_pwv_m: float = 2000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hydrostatic piecewise-lapse atmosphere calibrated to Maunakea summit."""
    h = np.asarray(h_m, dtype=np.float64)
    h_grid = np.linspace(h_site_m, 100000.0, 4800)
    T0 = T_site_c + 273.15
    T_trop = T0 - 0.0065 * (15500.0 - h_site_m)

    T_grid = np.empty_like(h_grid)
    m1 = h_grid <= 15500.0
    m2 = (~m1) & (h_grid <= 20000.0)
    m3 = (~m1) & (~m2) & (h_grid <= 32000.0)
    m4 = (~m1) & (~m2) & (~m3) & (h_grid <= 47000.0)
    m5 = (~m1) & (~m2) & (~m3) & (~m4) & (h_grid <= 51000.0)
    m6 = ~(m1 | m2 | m3 | m4 | m5)

    T_grid[m1] = T0 - 0.0065 * (h_grid[m1] - h_site_m)
    T_grid[m2] = T_trop
    T_grid[m3] = T_trop + 0.0010 * (h_grid[m3] - 20000.0)
    T_grid[m4] = T_trop + 12.0 + 0.0028 * (h_grid[m4] - 32000.0)
    T_grid[m5] = T_trop + 54.0
    T_grid[m6] = np.maximum(180.0, T_trop + 54.0 - 0.0025 * (h_grid[m6] - 51000.0))

    g0 = 9.80665
    M_air = 0.0289644
    R_gas = 8.3144626
    g_grid = g0 * (RE_M / (RE_M + h_grid)) ** 2
    dlnP = -g_grid * M_air / (R_gas * T_grid)
    lnP = np.zeros_like(h_grid)
    dh = np.diff(h_grid)
    lnP[1:] = np.cumsum(0.5 * (dlnP[:-1] + dlnP[1:]) * dh)
    P_grid = P_site_hpa * np.exp(lnP)
    rh_grid = rh_site_pct * np.exp(-(h_grid - h_site_m) / H_pwv_m)

    P_out = np.interp(h, h_grid, P_grid)
    T_out = np.interp(h, h_grid, T_grid) - 273.15
    rh_out = np.interp(h, h_grid, rh_grid)
    return P_out, T_out, rh_out


def edlen_milkatmturb_N(h_m: np.ndarray, lam_um: float) -> np.ndarray:
    """Edlen fallback profile matching AtmosphericTurbulenceSimul atmmod_standard_model.c."""
    s2 = 1.0 / (lam_um * lam_um)
    n_m1_1e6 = 287.6155 + 1.62887 * s2 + 0.01360 * s2 * s2
    return n_m1_1e6 * 1e-6 * np.exp(-np.asarray(h_m, dtype=np.float64) / 8400.0)


def build_N_profile(lam_um: float, h_grid: np.ndarray, model: str = "ciddor_mk") -> np.ndarray:
    """Evaluate refractivity N(h, lambda) = n - 1 along altitude array h_grid [m ASL]."""
    if model == "ciddor_mk":
        P, T, rh = us76_maunakea_pt(h_grid)
        return np.array(
            [ciddor_n_minus_1_components(lam_um, P[i], T[i], rh[i])[0] for i in range(len(h_grid))],
            dtype=np.float64,
        )
    if model == "edlen_exp":
        return edlen_milkatmturb_N(h_grid, lam_um)
    raise ValueError(f"Unknown atmosphere model: {model}")


def exact_spherical_ray_trace(
    lam_um: float,
    z_true_rad: float,
    h_targets: np.ndarray,
    h_site_m: float = SITE_ALT_M,
    model: str = "ciddor_mk",
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact spherical-shell Bouguer ray tracing matched to true star zenith angle z_true_rad.

    Returns (z_app_rad, refraction_rad, psi_targets, theta_targets, path_targets,
             dr_perp_from_geom, dx_horiz_from_geom).
    """
    h_t = np.asarray(h_targets, dtype=np.float64)
    if z_true_rad < 1e-9:
        z_arr = np.zeros_like(h_t)
        return (0.0, 0.0, z_arr, z_arr, np.maximum(0.0, h_t - h_site_m), z_arr, z_arr)

    h1 = np.arange(h_site_m, 40000.0, 25.0)
    h2 = np.arange(40000.0, 100000.0 + 1.0, 200.0)
    h_nodes = np.concatenate([h1, h2])
    h_mid = 0.5 * (h_nodes[:-1] + h_nodes[1:])
    dh = np.diff(h_nodes)
    r_nodes = RE_M + h_nodes
    r_mid = RE_M + h_mid
    r_site = RE_M + h_site_m
    r_top = r_nodes[-1]

    N_mid = build_N_profile(lam_um, h_mid, model=model)
    n_mid = 1.0 + N_mid
    N_site = float(build_N_profile(lam_um, np.array([h_site_m]), model=model)[0])
    n_site = 1.0 + N_site

    def eval_alpha_top(b_val: float) -> float:
        sin_th = np.clip(b_val / (n_mid * r_mid), 0.0, 0.999999999)
        cos_th = np.sqrt(1.0 - sin_th * sin_th)
        psi_top = float(np.sum((sin_th / cos_th / r_mid) * dh))
        th_top = math.asin(min(b_val / r_top, 0.999999999))
        return th_top + psi_top

    b = r_site * math.sin(z_true_rad)
    f0 = eval_alpha_top(b) - z_true_rad
    db = 1e-4 * r_site * math.cos(z_true_rad) + 1.0
    for _ in range(15):
        if abs(f0) < 1e-14:
            break
        f1 = eval_alpha_top(b + db) - z_true_rad
        deriv = (f1 - f0) / db
        step_b = -f0 / deriv
        b += step_b
        f0 = eval_alpha_top(b) - z_true_rad
        db = max(abs(step_b) * 0.1, 1e-3)

    z_app = math.asin(min(b / (n_site * r_site), 0.999999999))
    R_rad = z_true_rad - z_app

    sin_th = np.clip(b / (n_mid * r_mid), 0.0, 0.999999999)
    cos_th = np.sqrt(1.0 - sin_th * sin_th)
    tan_th = sin_th / cos_th

    psi_cum = np.zeros_like(h_nodes)
    psi_cum[1:] = np.cumsum((tan_th / r_mid) * dh)
    s_cum = np.zeros_like(h_nodes)
    s_cum[1:] = np.cumsum((1.0 / cos_th) * dh)

    b_geom = r_site * math.sin(z_true_rad)
    sin_tg = np.clip(b_geom / r_mid, 0.0, 0.999999999)
    cos_tg = np.sqrt(1.0 - sin_tg * sin_tg)
    psi_geom_cum = np.zeros_like(h_nodes)
    psi_geom_cum[1:] = np.cumsum(((sin_tg / cos_tg) / r_mid) * dh)

    psi_t = np.interp(h_t, h_nodes, psi_cum)
    psi_g = np.interp(h_t, h_nodes, psi_geom_cum)
    s_t = np.interp(h_t, h_nodes, s_cum)

    r_t = RE_M + h_t
    N_t = build_N_profile(lam_um, h_t, model=model)
    th_t = np.arcsin(np.clip(b / ((1.0 + N_t) * r_t), 0.0, 0.999999999))

    dx_horiz = r_t * (psi_t - psi_g)
    dr_perp = dx_horiz * np.cos(th_t)
    return z_app, R_rad, psi_t, th_t, s_t, dr_perp, dx_horiz


def solve_r0_vk_500(
    seeing_arcsec: float,
    layers: tuple[tuple[float, float, float, float, float, str], ...] = MK_LAYERS,
    *,
    kolmogorov: bool = False,
) -> float:
    """Solve exact von Karman r0 at 500 nm matching seeing FWHM (matches atmturb_seeing.c)."""
    key = (round(seeing_arcsec, 4), len(layers), kolmogorov)
    if key in _R0_CACHE:
        return _R0_CACHE[key]

    seeing_rad = seeing_arcsec * (math.pi / (180.0 * 3600.0))
    lam_ref = 0.50e-6
    r0_kolm = 0.97586 * lam_ref / seeing_rad
    if kolmogorov:
        _R0_CACHE[key] = r0_kolm
        return r0_kolm

    tot = sum(L[1] for L in layers)
    l0_w: dict[float, float] = {}
    for L in layers:
        l0_w[L[4]] = l0_w.get(L[4], 0.0) + L[1] / tot

    nr = 512
    r_max = 12.0 * r0_kolm
    r = (np.arange(nr) + 0.5) * (r_max / nr)
    dr = r_max / nr
    k_half = math.pi * seeing_rad / lam_ref

    sf = np.zeros_like(r)
    fac = (2.0 ** (1.0 / 6.0)) / math.gamma(5.0 / 6.0)
    for l0_m, w in l0_w.items():
        if l0_m <= 0.0:
            sf += w * 6.883877182 * (r ** (5.0 / 3.0))
        else:
            x = 2.0 * math.pi * r / l0_m
            s_layer = np.where(
                x < 1e-6,
                6.883877182 * (r ** (5.0 / 3.0)),
                0.172529795
                * (l0_m ** (5.0 / 3.0))
                * (1.0 - fac * (x ** (5.0 / 6.0)) * kv(5.0 / 6.0, x)),
            )
            sf += w * s_layer

    wj = r * (j0(k_half * r) - 0.5) * dr

    def eval_root(a_val: float) -> float:
        return float(np.sum(np.exp(-0.5 * a_val * sf) * wj))

    a_kolm = r0_kolm ** (-5.0 / 3.0)
    a_lo, a_hi = 0.5 * a_kolm, 2.5 * a_kolm
    while eval_root(a_hi) < 0.0:
        a_hi *= 2.0
    while eval_root(a_lo) > 0.0:
        a_lo *= 0.5
    for _ in range(60):
        a_mid = 0.5 * (a_lo + a_hi)
        if eval_root(a_mid) < 0.0:
            a_lo = a_mid
        else:
            a_hi = a_mid
    r0_val = (0.5 * (a_lo + a_hi)) ** (-0.6)
    _R0_CACHE[key] = r0_val
    return r0_val


def aperture_filters(f: np.ndarray, D: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact circular-aperture piston-removal and piston+TT-removal MTF filters (Noll 1976)."""
    x = math.pi * D * f
    small = x < 1e-2
    x_safe = np.where(small, 1.0, x)
    q1 = 2.0 * j1(x_safe) / x_safe
    q2 = 2.0 * jv(2, x_safe) / x_safe
    x2 = x * x
    x4 = x2 * x2
    x6 = x4 * x2
    F_pr = np.where(
        small,
        0.25 * x2 - (5.0 / 192.0) * x4 + (7.0 / 4608.0) * x6,
        np.maximum(0.0, 1.0 - q1 * q1),
    )
    F_ptt = np.where(
        small,
        (1.0 / 64.0) * x4 - (7.0 / 4608.0) * x6,
        np.maximum(0.0, 1.0 - q1 * q1 - 4.0 * q2 * q2),
    )
    return F_pr, F_ptt


def build_polar_f_grid(
    f_min: float = 1e-10,
    f_max: float = 500.0,
    n_panels_low: int = 45,
    n_panels_mid: int = 100,
    n_panels_hi: int = 65,
    gl_order: int = 8,
    nphi: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Composite Gauss-Legendre polar spatial-frequency grid with 4-fold symmetry."""
    xi, wi = np.polynomial.legendre.leggauss(gl_order)
    f_parts: list[np.ndarray] = []
    wf_parts: list[np.ndarray] = []

    def add_log_panels(a: float, b: float, n_pan: int) -> None:
        edges = np.linspace(math.log(a), math.log(b), n_pan + 1)
        for j in range(n_pan):
            c0, c1 = edges[j], edges[j + 1]
            u = 0.5 * (c1 - c0) * xi + 0.5 * (c1 + c0)
            wu = 0.5 * (c1 - c0) * wi
            fj = np.exp(u)
            f_parts.append(fj)
            wf_parts.append(fj * fj * wu)

    def add_lin_panels(a: float, b: float, n_pan: int) -> None:
        edges = np.linspace(a, b, n_pan + 1)
        for j in range(n_pan):
            c0, c1 = edges[j], edges[j + 1]
            fj = 0.5 * (c1 - c0) * xi + 0.5 * (c1 + c0)
            wdf = 0.5 * (c1 - c0) * wi
            f_parts.append(fj)
            wf_parts.append(fj * wdf)

    add_log_panels(f_min, 0.5, n_panels_low)
    add_lin_panels(0.5, 25.0, n_panels_mid)
    add_log_panels(25.0, f_max, n_panels_hi)

    f = np.concatenate(f_parts)
    w_f = np.concatenate(wf_parts)
    phi = (np.arange(nphi) + 0.5) * (0.5 * math.pi / nphi)
    w_phi = 4.0 * (0.5 * math.pi / nphi)
    return f, w_f, phi, w_phi


def build_channel_transfers(
    z_deg: float,
    wls_um: list[float],
    layers: tuple[tuple[float, float, float, float, float, str], ...],
    h_site_m: float,
    f: np.ndarray,
    phi: np.ndarray,
    *,
    seeing_500: float = 0.65,
    use_kolmogorov: bool = False,
    model: str = "ciddor_mk",
) -> tuple[
    list[np.ndarray],
    dict[float, list[np.ndarray]],
    dict[float, list[np.ndarray]],
    dict[float, float],
    dict[float, np.ndarray],
    dict[float, float],
]:
    """Build per-layer OPD PSD and complex phase / scintillation transfer functions."""
    r0_500 = solve_r0_vk_500(seeing_500, layers, kolmogorov=use_kolmogorov)
    h_arr = np.array([L[0] for L in layers], dtype=np.float64)
    cn2_raw = np.array([L[1] for L in layers], dtype=np.float64)
    w_layers = cn2_raw / np.sum(cn2_raw)
    L0_layers = np.array([0.0 if use_kolmogorov else L[4] for L in layers], dtype=np.float64)

    z_rad = math.radians(z_deg)
    sec_z = 1.0 / math.cos(z_rad)
    opd_prefac = ((0.50e-6 / (2.0 * math.pi)) ** 2) * C_KOLM * (r0_500 ** (-5.0 / 3.0))

    N_500 = build_N_profile(0.50, h_arr, model=model)
    N_s = build_N_profile(1.65, h_arr, model=model)
    N_site_165 = float(build_N_profile(1.65, np.array([h_site_m]), model=model)[0])

    all_wls = sorted(set(list(wls_um) + [1.65]))
    drp: dict[float, np.ndarray] = {}
    spath: dict[float, np.ndarray] = {}
    R_ang: dict[float, float] = {}
    gamma: dict[float, np.ndarray] = {}
    gamma_site: dict[float, float] = {}

    for w in all_wls:
        _, R_w, _, _, s_k, drp_k, _ = exact_spherical_ray_trace(
            w, z_rad, h_arr, h_site_m=h_site_m, model=model
        )
        drp[w] = drp_k
        spath[w] = s_k
        R_ang[w] = R_w
        N_w = build_N_profile(w, h_arr, model=model)
        gamma[w] = N_w / N_s
        gamma_site[w] = (
            float(build_N_profile(w, np.array([h_site_m]), model=model)[0]) / N_site_165
        )

    f2 = f * f
    f_par = f[:, None] * np.cos(phi)[None, :]

    Phi_layers: list[np.ndarray] = []
    for k in range(len(layers)):
        inv_L02 = 0.0 if L0_layers[k] <= 0.0 else (1.0 / (L0_layers[k] ** 2))
        n_rat = N_s[k] / N_500[k]
        Phi_k = (
            opd_prefac
            * (n_rat ** 2)
            * w_layers[k]
            * sec_z
            * ((f2 + inv_L02) ** (-11.0 / 6.0))
        )[:, None]
        Phi_layers.append(Phi_k)

    H_phi: dict[float, list[np.ndarray]] = {}
    H_chi: dict[float, list[np.ndarray]] = {}
    for w in all_wls:
        hp_list: list[np.ndarray] = []
        hc_list: list[np.ndarray] = []
        lam_m = w * 1e-6
        for k in range(len(layers)):
            theta_k = 2.0 * math.pi * f_par * (drp[w][k] - drp[1.65][k])
            ramp = np.exp(1j * theta_k)
            arg = math.pi * lam_m * spath[w][k] * f2
            hp_list.append(gamma[w][k] * ramp * np.cos(arg)[:, None])
            hc_list.append(gamma[w][k] * ramp * np.sin(arg)[:, None])
        H_phi[w] = hp_list
        H_chi[w] = hc_list

    return Phi_layers, H_phi, H_chi, gamma_site, drp, R_ang


def wiener_residual_psd(
    Phi_layers: list[np.ndarray],
    H_meas_list: list[list[np.ndarray]],
    H_target_list: list[np.ndarray],
    noise_psd_list: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact multi-channel 2D spatial-frequency MMSE (Wiener) residual PSD & weights."""
    M = len(H_meas_list)
    K = len(Phi_layers)
    nf, nphi = H_meas_list[0][0].shape

    C_yy = np.zeros((nf, nphi, M, M), dtype=np.complex128)
    c_ys = np.zeros((nf, nphi, M), dtype=np.complex128)
    C_ss = np.zeros((nf, nphi), dtype=np.float64)

    for k in range(K):
        Pk = Phi_layers[k]
        Ht = H_target_list[k]
        C_ss += Pk * (np.abs(Ht) ** 2)
        for a in range(M):
            Ha = H_meas_list[a][k]
            c_ys[:, :, a] += Pk * Ha * np.conj(Ht)
            for b in range(a, M):
                Hb = H_meas_list[b][k]
                val = Pk * Ha * np.conj(Hb)
                C_yy[:, :, a, b] += val
                if b != a:
                    C_yy[:, :, b, a] += np.conj(val)

    for a in range(M):
        C_yy[:, :, a, a] += noise_psd_list[a] + 1e-13 * np.maximum(C_ss, 1e-30)

    w_opt = np.linalg.solve(C_yy, c_ys[:, :, :, None])[:, :, :, 0]
    red = np.real(np.sum(np.conj(c_ys) * w_opt, axis=-1))
    psd_res = np.maximum(0.0, C_ss - red)
    return psd_res, w_opt


def eval_weights_on_atm(
    w_weights: np.ndarray,
    Phi_layers: list[np.ndarray],
    H_meas_list: list[list[np.ndarray]],
    H_target_list: list[np.ndarray],
    noise_psd_list: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate fixed frequency-domain weights w_weights(f, phi, M) on any atmosphere & noise."""
    M = len(H_meas_list)
    K = len(Phi_layers)
    nf, nphi = w_weights.shape[:2]
    psd_sig = np.zeros((nf, nphi), dtype=np.float64)
    for k in range(K):
        err = np.broadcast_to(-H_target_list[k], (nf, nphi)).astype(np.complex128).copy()
        for a in range(M):
            err += np.conj(w_weights[:, :, a]) * H_meas_list[a][k]
        psd_sig += Phi_layers[k] * (np.abs(err) ** 2)
    psd_noise = np.zeros((nf, nphi), dtype=np.float64)
    for a in range(M):
        psd_noise += (np.abs(w_weights[:, :, a]) ** 2) * noise_psd_list[a]
    return psd_sig + psd_noise, psd_sig, psd_noise


def compute_chromatic_budget(
    z_deg_list: list[float] | np.ndarray,
    *,
    lam_w_um: float = 0.70,
    lam_s_um: float = 1.65,
    seeing_500_arcsec: float = 0.65,
    D_m: float = DEFAULT_D_M,
    layers: tuple[tuple[float, float, float, float, float, str], ...] = MK_LAYERS,
    h_site_m: float = SITE_ALT_M,
    f_dm_cut: float = DEFAULT_F_DM_CUT,
    use_kolmogorov: bool = False,
    model: str = "ciddor_mk",
) -> tuple[float, list[dict[str, float]]]:
    """Compute full chromatic WFE breakdown [nm RMS] across zenith angles."""
    r0_500_m = solve_r0_vk_500(seeing_500_arcsec, layers, kolmogorov=use_kolmogorov)
    h_arr = np.array([L[0] for L in layers], dtype=np.float64)
    cn2_raw = np.array([L[1] for L in layers], dtype=np.float64)
    w_layers = cn2_raw / np.sum(cn2_raw)
    L0_layers = np.array([0.0 if use_kolmogorov else L[4] for L in layers], dtype=np.float64)

    N_500 = build_N_profile(0.50, h_arr, model=model)
    N_w = build_N_profile(lam_w_um, h_arr, model=model)
    N_s = build_N_profile(lam_s_um, h_arr, model=model)
    gamma_k = N_w / N_s
    gamma_site = float(build_N_profile(lam_w_um, np.array([h_site_m]), model=model)[0]) / float(
        build_N_profile(lam_s_um, np.array([h_site_m]), model=model)[0]
    )
    g_scale = 1.0 / gamma_site

    f, w_f, phi, w_phi = build_polar_f_grid()
    F_pr, F_ptt = aperture_filters(f, D_m)
    mask_dm = (f <= f_dm_cut).astype(np.float64)

    opd_prefac = ((0.50e-6 / (2.0 * math.pi)) ** 2) * C_KOLM * (r0_500_m ** (-5.0 / 3.0))
    f_par = f[:, None] * np.cos(phi)[None, :]
    f2 = f * f

    results: list[dict[str, float]] = []
    for z_deg in z_deg_list:
        z_rad = math.radians(float(z_deg))
        sec_z = 1.0 / math.cos(z_rad)
        _, R_w, _, _, s_w, drp_w, _ = exact_spherical_ray_trace(
            lam_w_um, z_rad, h_arr, h_site_m=h_site_m, model=model
        )
        _, R_s, _, _, s_s, drp_s, _ = exact_spherical_ray_trace(
            lam_s_um, z_rad, h_arr, h_site_m=h_site_m, model=model
        )
        dr_perp = drp_w - drp_s
        dR_rad = R_w - R_s
        dr_straight = dR_rad * np.maximum(0.0, h_arr - h_site_m) * sec_z

        psd_disp = np.zeros((len(f), len(phi)))
        psd_shear = np.zeros_like(psd_disp)
        psd_shear_str = np.zeros_like(psd_disp)
        psd_diff = np.zeros_like(psd_disp)
        psd_tot_unc = np.zeros_like(psd_disp)
        psd_tot_scl = np.zeros_like(psd_disp)
        psd_scint_s = np.zeros_like(psd_disp)
        C_ss = np.zeros_like(psd_disp)
        C_ww = np.zeros_like(psd_disp)
        C_ws = np.zeros((len(f), len(phi)), dtype=np.complex128)

        for k in range(len(layers)):
            inv_L02 = 0.0 if L0_layers[k] <= 0.0 else (1.0 / (L0_layers[k] ** 2))
            n_rat = N_s[k] / N_500[k]
            Phi_k = (
                opd_prefac
                * (n_rat ** 2)
                * w_layers[k]
                * sec_z
                * ((f2 + inv_L02) ** (-11.0 / 6.0))
            )[:, None]
            cos_s = np.cos(math.pi * (lam_s_um * 1e-6) * s_s[k] * f2)[:, None]
            sin_s = np.sin(math.pi * (lam_s_um * 1e-6) * s_s[k] * f2)[:, None]
            cos_w = np.cos(math.pi * (lam_w_um * 1e-6) * s_w[k] * f2)[:, None]
            theta_k = 2.0 * math.pi * f_par * dr_perp[k]
            theta_str_k = 2.0 * math.pi * f_par * dr_straight[k]
            H_s = cos_s
            H_w = gamma_k[k] * np.exp(1j * theta_k) * cos_w

            psd_disp += Phi_k * ((gamma_k[k] - 1.0) ** 2)
            psd_shear += Phi_k * (2.0 * (1.0 - np.cos(theta_k)))
            psd_shear_str += Phi_k * (2.0 * (1.0 - np.cos(theta_str_k)))
            psd_diff += Phi_k * ((cos_w - cos_s) ** 2)
            psd_tot_unc += Phi_k * (np.abs(H_w - H_s) ** 2)
            psd_tot_scl += Phi_k * (np.abs(g_scale * H_w - H_s) ** 2)
            psd_scint_s += Phi_k * (sin_s ** 2)
            C_ss += Phi_k * (np.abs(H_s) ** 2)
            C_ww += Phi_k * (np.abs(H_w) ** 2)
            C_ws += Phi_k * (H_w * np.conj(H_s))

        psd_1w = np.maximum(0.0, C_ss - (np.abs(C_ws) ** 2) / np.maximum(C_ww, 1e-40))

        def int_nm(psd_2d: np.ndarray, filt_1d: np.ndarray) -> float:
            radial = np.sum(psd_2d, axis=1) * w_phi
            return math.sqrt(max(0.0, float(np.sum(w_f * filt_1d * radial)))) * 1e9

        tot_scl = int_nm(psd_tot_scl, F_pr)
        rad_s = (2.0 * math.pi / (lam_s_um * 1e3)) * tot_scl
        results.append(
            {
                "z_deg": float(z_deg),
                "airmass": float(sec_z),
                "dR_mas": float(dR_rad * RAD2MAS),
                "dr_jet_cm": float(abs(dr_perp[4]) * 100.0) if len(dr_perp) > 4 else 0.0,
                "dr_max_cm": float(np.max(np.abs(dr_perp)) * 100.0),
                "disp_pr_nm": int_nm(psd_disp, F_pr),
                "disp_ptt_nm": int_nm(psd_disp, F_ptt),
                "shear_pr_nm": int_nm(psd_shear, F_pr),
                "shear_ptt_nm": int_nm(psd_shear, F_ptt),
                "shear_straight_pr_nm": int_nm(psd_shear_str, F_pr),
                "diff_pr_nm": int_nm(psd_diff, F_pr),
                "diff_ptt_nm": int_nm(psd_diff, F_ptt),
                "tot_unscaled_pr_nm": int_nm(psd_tot_unc, F_pr),
                "tot_unscaled_ptt_nm": int_nm(psd_tot_unc, F_ptt),
                "tot_scaled_pr_nm": tot_scl,
                "tot_scaled_ptt_nm": int_nm(psd_tot_scl, F_ptt),
                "wiener1_pr_nm": int_nm(psd_1w, F_pr),
                "wiener1_ptt_nm": int_nm(psd_1w, F_ptt),
                "scint_s_nm": int_nm(psd_scint_s, F_pr),
                "dm_disp_pr_nm": int_nm(psd_disp, F_pr * mask_dm),
                "dm_shear_pr_nm": int_nm(psd_shear, F_pr * mask_dm),
                "dm_shear_ptt_nm": int_nm(psd_shear, F_ptt * mask_dm),
                "dm_diff_pr_nm": int_nm(psd_diff, F_pr * mask_dm),
                "dm_tot_unscaled_pr_nm": int_nm(psd_tot_unc, F_pr * mask_dm),
                "dm_tot_scaled_pr_nm": int_nm(psd_tot_scl, F_pr * mask_dm),
                "dm_tot_scaled_ptt_nm": int_nm(psd_tot_scl, F_ptt * mask_dm),
                "dm_wiener1_pr_nm": int_nm(psd_1w, F_pr * mask_dm),
                "dm_scint_s_nm": int_nm(psd_scint_s, F_pr * mask_dm),
                "strehl_chrom_scaled": float(math.exp(-(rad_s * rad_s))),
            }
        )
    return r0_500_m, results


def run_analytical_campaign() -> dict[str, Any]:
    """Compute the complete analytical chromaticity & dual-wavelength manifest."""
    # 1. Ciddor refractivity table
    wls_table = [0.50, 0.60, 0.70, 0.75, 1.22, 1.65]
    ref_tot, ref_dry, ref_wet, rho_a, rho_w, pv = ciddor_n_minus_1_components(
        1.65, 615.0, 2.0, 20.0
    )
    refractivity_rows = []
    N_map: dict[float, tuple[float, float, float]] = {}
    for w in wls_table:
        nt, nd, nw, _, _, _ = ciddor_n_minus_1_components(w, 615.0, 2.0, 20.0)
        N_map[w] = (nt, nd, nw)
        refractivity_rows.append(
            {
                "lam_nm": w * 1000.0,
                "N_tot_1e6": nt * 1e6,
                "N_dry_1e6": nd * 1e6,
                "N_wet_1e6": nw * 1e6,
                "gamma_1650": nt / ref_tot,
                "dN_1650_1e6": (nt - ref_tot) * 1e6,
                "inv_lam2": 1.0 / (w * w),
            }
        )

    E_moist = (N_map[0.75][0] - N_map[1.65][0]) / (N_map[0.60][0] - N_map[0.75][0])
    E_dry = (N_map[0.75][1] - N_map[1.65][1]) / (N_map[0.60][1] - N_map[0.75][1])
    E_wet = (N_map[0.75][2] - N_map[1.65][2]) / (N_map[0.60][2] - N_map[0.75][2])
    E_cauchy = (1.0 / 0.75**2 - 1.0 / 1.65**2) / (1.0 / 0.60**2 - 1.0 / 0.75**2)

    M_dw = np.array(
        [
            [N_map[0.60][1] / N_map[1.65][1], N_map[0.60][2] / N_map[1.65][2]],
            [N_map[0.75][1] / N_map[1.65][1], N_map[0.75][2] / N_map[1.65][2]],
        ]
    )
    dry_wet_cond = float(np.linalg.cond(M_dw))

    # Effective column height above Maunakea
    h_int = np.linspace(SITE_ALT_M, 100000.0, 12000)
    N700_col = build_N_profile(0.70, h_int)
    H_col_m = float(np.trapezoid(N700_col, h_int) / N700_col[0])

    # 2. Curved-ray geometry table across zenith angles
    h_layers = np.array([L[0] for L in MK_LAYERS], dtype=np.float64)
    ray_table = []
    for z_deg in (15.0, 30.0, 45.0, 60.0, 70.0):
        zr = math.radians(z_deg)
        _, R6, _, _, _, dr6, _ = exact_spherical_ray_trace(0.60, zr, h_layers)
        _, R7, _, _, _, dr7, _ = exact_spherical_ray_trace(0.70, zr, h_layers)
        _, R75, _, _, _, dr75, _ = exact_spherical_ray_trace(0.75, zr, h_layers)
        _, R16, _, _, _, dr16, _ = exact_spherical_ray_trace(1.65, zr, h_layers)
        dR = R7 - R16
        dr_str = dR * (h_layers - SITE_ALT_M) / math.cos(zr)
        ray_table.append(
            {
                "z_deg": z_deg,
                "airmass": 1.0 / math.cos(zr),
                "dR_700_1650_mas": dR * RAD2MAS,
                "dR_600_750_mas": (R6 - R75) * RAD2MAS,
                "dr_bl3_cm": float(abs(dr7[3] - dr16[3]) * 100.0),
                "dr_jet_cm": float(abs(dr7[4] - dr16[4]) * 100.0),
                "dr_fa5_cm": float(abs(dr7[5] - dr16[5]) * 100.0),
                "dr_fa6_cm": float(abs(dr7[6] - dr16[6]) * 100.0),
                "dr_straight_fa6_cm": float(dr_str[6] * 100.0),
                "E_jet": float(abs(dr75[4] - dr16[4]) / abs(dr6[4] - dr75[4])),
                "E_fa6": float(abs(dr75[6] - dr16[6]) / abs(dr6[6] - dr75[6])),
            }
        )

    # 3. Master zenith-angle chromatic WFE scan
    z_scan = [0, 10, 20, 30, 40, 45, 50, 55, 60, 65, 70, 75]
    r0_500_m, zenith_rows = compute_chromatic_budget(z_scan)

    # 4. Sensitivity sweep at z = 0, 30, 45, 60 deg
    z_sens = [0, 30, 45, 60]
    sea_layers = tuple(
        (L[0] - SITE_ALT_M, L[1], L[2], L[3], L[4], L[5]) for L in MK_LAYERS
    )
    sens_cases = [
        ("Maunakea 7-layer, 0.65\", D=7.95 m (Baseline)", dict(seeing_500_arcsec=0.65, D_m=7.95)),
        (
            "Maunakea 7-layer, 0.80\", D=7.95 m (ao3k_scexao default)",
            dict(seeing_500_arcsec=0.80, D_m=7.95),
        ),
        (
            "Maunakea 7-layer, 0.65\", D=30.0 m (TMT/ELT-class)",
            dict(seeing_500_arcsec=0.65, D_m=30.0, f_dm_cut=60.0 / 30.0),
        ),
        (
            "Maunakea 7-layer, 0.65\", L0=inf (Kolmogorov)",
            dict(seeing_500_arcsec=0.65, D_m=7.95, use_kolmogorov=True),
        ),
        (
            "Free-Atmosphere Heavy (50% FA vs. 29% FA), 0.65\"",
            dict(seeing_500_arcsec=0.65, D_m=7.95, layers=FA_HEAVY_LAYERS),
        ),
        (
            "Sea-Level Site (P=1013 hPa, h_site=0 m), 0.65\"",
            dict(
                seeing_500_arcsec=0.65,
                D_m=7.95,
                layers=sea_layers,
                h_site_m=0.0,
                model="edlen_exp",
            ),
        ),
    ]
    sensitivity_rows = []
    for label, kw in sens_cases:
        _, rs = compute_chromatic_budget(z_sens, **kw)
        sensitivity_rows.append({"label": label, "by_z": {int(r["z_deg"]): r for r in rs}})

    # Water-vapor chromaticity bounds
    wv_rows = []
    for lbl, P_hpa, T_c, rh_pct, opd_wv_nm in (
        ("Maunakea median (PWV~1.5 mm, RH=20%, 2 C)", 615.0, 2.0, 20.0, 50.0),
        ("Maunakea humid (PWV~5 mm, RH=60%, 2 C)", 615.0, 2.0, 60.0, 150.0),
        ("Humid sea-level (PWV~15 mm, RH=60%, 15 C)", 1013.25, 15.0, 60.0, 500.0),
    ):
        _, nd7, nw7, _, _, _ = ciddor_n_minus_1_components(0.70, P_hpa, T_c, rh_pct)
        _, nd16, nw16, _, _, _ = ciddor_n_minus_1_components(1.65, P_hpa, T_c, rh_pct)
        frac = abs(1.0 - (nd16 / nd7) * (nw7 / nw16))
        wv_rows.append(
            {
                "label": lbl,
                "diff_disp_pct": frac * 100.0,
                "opd_wv_nm": opd_wv_nm,
                "wfe_wv_nm": frac * opd_wv_nm,
            }
        )

    # 5. Dual-wavelength 600 & 750 nm extrapolation (bright-star + noise + contrast + mismatch + pairs + reg)
    f, w_f, phi, w_phi = build_polar_f_grid(
        f_min=1e-9, f_max=300.0, n_panels_low=40, n_panels_mid=95, n_panels_hi=55, gl_order=8, nphi=64
    )
    F_pr, _ = aperture_filters(f, DEFAULT_D_M)
    mask_dm = (f <= DEFAULT_F_DM_CUT).astype(np.float64)
    A_f_dm = float(np.sum(2.0 * math.pi * w_f * F_pr * mask_dm))

    def int_nm(psd: np.ndarray, filt: np.ndarray) -> float:
        return math.sqrt(max(0.0, float(np.sum(w_f * filt * (np.sum(psd, axis=1) * w_phi))))) * 1e9

    # Bright-star noiseless table
    extrap_noiseless = []
    for z_deg in (0, 15, 30, 40, 45, 50, 55, 60, 65, 70, 75):
        Phi_lay, Hp, Hc, gs, _, _ = build_channel_transfers(
            z_deg, [0.60, 0.70, 0.75], MK_LAYERS, SITE_ALT_M, f, phi
        )
        E = (gs[0.75] - 1.0) / (gs[0.60] - gs[0.75])
        nf, nphi = len(f), len(phi)
        w1u = np.ones((nf, nphi, 1), dtype=np.complex128)
        w1s = np.full((nf, nphi, 1), 1.0 / gs[0.70], dtype=np.complex128)
        w2l = np.zeros((nf, nphi, 2), dtype=np.complex128)
        w2l[:, :, 0] = -E / gs[0.60]
        w2l[:, :, 1] = (1.0 + E) / gs[0.75]

        p1u = eval_weights_on_atm(w1u, Phi_lay, [Hp[0.70]], Hp[1.65], [0.0])[0]
        p1s = eval_weights_on_atm(w1s, Phi_lay, [Hp[0.70]], Hp[1.65], [0.0])[0]
        p2l = eval_weights_on_atm(w2l, Phi_lay, [Hp[0.60], Hp[0.75]], Hp[1.65], [0.0, 0.0])[0]
        p1w = wiener_residual_psd(Phi_lay, [Hp[0.70]], Hp[1.65], [0.0])[0]
        p1c = wiener_residual_psd(Phi_lay, [Hp[0.70], Hc[0.70]], Hp[1.65], [0.0, 0.0])[0]
        p2w = wiener_residual_psd(Phi_lay, [Hp[0.60], Hp[0.75]], Hp[1.65], [0.0, 0.0])[0]
        p2c = wiener_residual_psd(
            Phi_lay, [Hp[0.60], Hp[0.75], Hc[0.60], Hc[0.75]], Hp[1.65], [0.0, 0.0, 0.0, 0.0]
        )[0]
        extrap_noiseless.append(
            {
                "z_deg": float(z_deg),
                "dm_1u": int_nm(p1u, F_pr * mask_dm),
                "dm_1s": int_nm(p1s, F_pr * mask_dm),
                "dm_1w": int_nm(p1w, F_pr * mask_dm),
                "dm_1c": int_nm(p1c, F_pr * mask_dm),
                "dm_2l": int_nm(p2l, F_pr * mask_dm),
                "dm_2w": int_nm(p2w, F_pr * mask_dm),
                "dm_2c": int_nm(p2c, F_pr * mask_dm),
                "full_1s": int_nm(p1s, F_pr),
                "full_2l": int_nm(p2l, F_pr),
                "full_2w": int_nm(p2w, F_pr),
                "full_2c": int_nm(p2c, F_pr),
            }
        )

    # Photon-noise trade-off table (fixed total visible flux, Subaru 7.95 m, tau_eff=2 ms, beta_p=1.8)
    beta_p = 1.8
    Nph_m0 = 1.7e10 * 0.30 * 44.8 * 0.20 * 0.002
    N_modes = math.pi * (25.0 ** 2)
    sn_m0 = (700.0 / (2.0 * math.pi)) * beta_p * math.sqrt(N_modes / Nph_m0)

    c1_ph = E_moist * (0.60 / 0.70)
    c2_ph = (1.0 + E_moist) * (0.75 / 0.70)
    noise_amp_5050_var = 2.0 * (c1_ph * c1_ph + c2_ph * c2_ph)
    noise_amp_opt_var = (c1_ph + c2_ph) ** 2
    opt_split_600 = c1_ph / (c1_ph + c2_ph)

    noise_rows = []
    for z_deg in (30, 45, 60, 70):
        Phi_lay, Hp, Hc, gs, _, _ = build_channel_transfers(
            z_deg, [0.60, 0.70, 0.75], MK_LAYERS, SITE_ALT_M, f, phi
        )
        E = (gs[0.75] - 1.0) / (gs[0.60] - gs[0.75])
        w1s = np.full((len(f), len(phi), 1), 1.0 / gs[0.70], dtype=np.complex128)
        w2l = np.zeros((len(f), len(phi), 2), dtype=np.complex128)
        w2l[:, :, 0] = -E / gs[0.60]
        w2l[:, :, 1] = (1.0 + E) / gs[0.75]
        for sn in (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0):
            pn0 = ((sn * 1e-9) ** 2) / A_f_dm
            pn_c0 = pn0 / (4.0 * beta_p * beta_p)
            pn1 = pn0 * ((0.60 / 0.70) ** 2) / 0.50
            pn2 = pn0 * ((0.75 / 0.70) ** 2) / 0.50
            pn_c1 = pn1 / (4.0 * beta_p * beta_p)
            pn_c2 = pn2 / (4.0 * beta_p * beta_p)

            v1s = int_nm(eval_weights_on_atm(w1s, Phi_lay, [Hp[0.70]], Hp[1.65], [pn0])[0], F_pr * mask_dm)
            v1w = int_nm(wiener_residual_psd(Phi_lay, [Hp[0.70]], Hp[1.65], [pn0])[0], F_pr * mask_dm)
            v1c = int_nm(
                wiener_residual_psd(Phi_lay, [Hp[0.70], Hc[0.70]], Hp[1.65], [pn0, pn_c0])[0],
                F_pr * mask_dm,
            )
            v2l = int_nm(
                eval_weights_on_atm(w2l, Phi_lay, [Hp[0.60], Hp[0.75]], Hp[1.65], [pn1, pn2])[0],
                F_pr * mask_dm,
            )
            v2w = int_nm(
                wiener_residual_psd(Phi_lay, [Hp[0.60], Hp[0.75]], Hp[1.65], [pn1, pn2])[0],
                F_pr * mask_dm,
            )
            v2c = int_nm(
                wiener_residual_psd(
                    Phi_lay,
                    [Hp[0.60], Hp[0.75], Hc[0.60], Hc[0.75]],
                    Hp[1.65],
                    [pn1, pn2, pn_c1, pn_c2],
                )[0],
                F_pr * mask_dm,
            )
            m_R = None if sn <= 0.0 else float(5.0 * math.log10(sn / sn_m0))
            noise_rows.append(
                {
                    "z_deg": float(z_deg),
                    "sigma_n0_nm": sn,
                    "m_R_approx": m_R,
                    "wfe_1s": v1s,
                    "wfe_1w": v1w,
                    "wfe_1c": v1c,
                    "wfe_2l": v2l,
                    "wfe_2w": v2w,
                    "wfe_2c": v2c,
                    "gain_w2_vs_w1_pct": (1.0 - v2w / max(v1w, 1e-9)) * 100.0,
                }
            )

    # Coronagraphic raw contrast at 3, 5, 10, 20 lambda/D (z=45 & 60 deg, sig_n0=2 nm)
    A_pup = math.pi * (0.5 * DEFAULT_D_M) ** 2 * (1.0 - 0.307 ** 2)
    fac_c = ((2.0 * math.pi / 1.65e-6) ** 2) / A_pup
    contrast_rows = []
    for z_deg in (45, 60):
        Phi_lay, Hp, Hc, gs, _, _ = build_channel_transfers(
            z_deg, [0.60, 0.70, 0.75], MK_LAYERS, SITE_ALT_M, f, phi
        )
        E = (gs[0.75] - 1.0) / (gs[0.60] - gs[0.75])
        pn0 = ((2.0e-9) ** 2) / A_f_dm
        pn_c0 = pn0 / (4.0 * beta_p * beta_p)
        pn1 = pn0 * ((0.60 / 0.70) ** 2) / 0.50
        pn2 = pn0 * ((0.75 / 0.70) ** 2) / 0.50
        pn_c1 = pn1 / (4.0 * beta_p * beta_p)
        pn_c2 = pn2 / (4.0 * beta_p * beta_p)

        w1s = np.full((len(f), len(phi), 1), 1.0 / gs[0.70], dtype=np.complex128)
        w2l = np.zeros((len(f), len(phi), 2), dtype=np.complex128)
        w2l[:, :, 0] = -E / gs[0.60]
        w2l[:, :, 1] = (1.0 + E) / gs[0.75]
        p1s = eval_weights_on_atm(w1s, Phi_lay, [Hp[0.70]], Hp[1.65], [pn0])[0]
        p1w = wiener_residual_psd(Phi_lay, [Hp[0.70]], Hp[1.65], [pn0])[0]
        p1c = wiener_residual_psd(Phi_lay, [Hp[0.70], Hc[0.70]], Hp[1.65], [pn0, pn_c0])[0]
        p2l = eval_weights_on_atm(w2l, Phi_lay, [Hp[0.60], Hp[0.75]], Hp[1.65], [pn1, pn2])[0]
        p2w = wiener_residual_psd(Phi_lay, [Hp[0.60], Hp[0.75]], Hp[1.65], [pn1, pn2])[0]
        p2c = wiener_residual_psd(
            Phi_lay, [Hp[0.60], Hp[0.75], Hc[0.60], Hc[0.75]], Hp[1.65], [pn1, pn2, pn_c1, pn_c2]
        )[0]
        p_scint = sum(Phi_lay[k] * (np.abs(Hc[1.65][k]) ** 2) for k in range(len(MK_LAYERS)))
        for sep_ld in (3.0, 5.0, 10.0, 20.0):
            idx = int(np.argmin(np.abs(f - sep_ld / DEFAULT_D_M)))
            contrast_rows.append(
                {
                    "z_deg": float(z_deg),
                    "sep_ld": sep_ld,
                    "c_1s_par": float(p1s[idx, 0] * fac_c),
                    "c_1s_perp": float(p1s[idx, -1] * fac_c),
                    "c_1w_par": float(p1w[idx, 0] * fac_c),
                    "c_1c_par": float(p1c[idx, 0] * fac_c),
                    "c_2l_par": float(p2l[idx, 0] * fac_c),
                    "c_2w_par": float(p2w[idx, 0] * fac_c),
                    "c_2c_par": float(p2c[idx, 0] * fac_c),
                    "c_scint_h": float(p_scint[idx, 0] * fac_c),
                }
            )

    # Cn2 model mismatch robustness (trained on MK 29% FA, tested on 50% FA, sig_n0=2 nm)
    mismatch_rows = []
    pn0_2 = ((2.0e-9) ** 2) / A_f_dm
    pn1_2 = pn0_2 * ((0.60 / 0.70) ** 2) / 0.50
    pn2_2 = pn0_2 * ((0.75 / 0.70) ** 2) / 0.50
    for z_deg in (45, 60):
        P_tr, H_tr, _, gs, _, _ = build_channel_transfers(
            z_deg, [0.60, 0.70, 0.75], MK_LAYERS, SITE_ALT_M, f, phi
        )
        P_te, H_te, _, _, _, _ = build_channel_transfers(
            z_deg, [0.60, 0.70, 0.75], FA_HEAVY_LAYERS, SITE_ALT_M, f, phi
        )
        _, w1_tr = wiener_residual_psd(P_tr, [H_tr[0.70]], H_tr[1.65], [pn0_2])
        _, w2_tr = wiener_residual_psd(P_tr, [H_tr[0.60], H_tr[0.75]], H_tr[1.65], [pn1_2, pn2_2])
        p1o = wiener_residual_psd(P_te, [H_te[0.70]], H_te[1.65], [pn0_2])[0]
        p2o = wiener_residual_psd(P_te, [H_te[0.60], H_te[0.75]], H_te[1.65], [pn1_2, pn2_2])[0]
        p1m = eval_weights_on_atm(w1_tr, P_te, [H_te[0.70]], H_te[1.65], [pn0_2])[0]
        p2m = eval_weights_on_atm(w2_tr, P_te, [H_te[0.60], H_te[0.75]], H_te[1.65], [pn1_2, pn2_2])[0]
        E = (gs[0.75] - 1.0) / (gs[0.60] - gs[0.75])
        w1s = np.full((len(f), len(phi), 1), 1.0 / gs[0.70], dtype=np.complex128)
        w2l = np.zeros((len(f), len(phi), 2), dtype=np.complex128)
        w2l[:, :, 0] = -E / gs[0.60]
        w2l[:, :, 1] = (1.0 + E) / gs[0.75]
        p1s = eval_weights_on_atm(w1s, P_te, [H_te[0.70]], H_te[1.65], [pn0_2])[0]
        p2l = eval_weights_on_atm(w2l, P_te, [H_te[0.60], H_te[0.75]], H_te[1.65], [pn1_2, pn2_2])[0]
        mismatch_rows.append(
            {
                "z_deg": float(z_deg),
                "wfe_1s": int_nm(p1s, F_pr * mask_dm),
                "wfe_1w_oracle": int_nm(p1o, F_pr * mask_dm),
                "wfe_1w_mism": int_nm(p1m, F_pr * mask_dm),
                "wfe_2l": int_nm(p2l, F_pr * mask_dm),
                "wfe_2w_oracle": int_nm(p2o, F_pr * mask_dm),
                "wfe_2w_mism": int_nm(p2m, F_pr * mask_dm),
            }
        )

    # Alternative dual-wavelength baselines at z = 60 deg
    pair_specs = [
        ("600 & 750 nm (baseline)", 0.60, 0.75, "Narrow Si baseline; high noise & reg. sensitivity"),
        ("550 & 800 nm", 0.55, 0.80, "Wider visible band; 2.1x lower E"),
        ("500 & 850 nm (full Si CCD)", 0.50, 0.85, "3.7x lower E & reg. error on single Si tech"),
        ("600 & 900 nm", 0.60, 0.90, "Favorable for red M-dwarfs"),
        ("700 & 1220 nm (Vis + J)", 0.70, 1.22, "Broad Vis+NIR baseline"),
        ("750 & 1220 nm (SCExAO + AO3k)", 0.75, 1.22, "Already present in AO3k (J) + SCExAO (Vis)"),
    ]
    pair_rows = []
    for label, w1, w2, note in pair_specs:
        Phi_lay, Hp, _, gs, _, _ = build_channel_transfers(
            60.0, [w1, w2, 0.70], MK_LAYERS, SITE_ALT_M, f, phi
        )
        E_p = (gs[w2] - 1.0) / (gs[w1] - gs[w2])
        rms_mult = math.sqrt(2.0 * ((E_p * w1 / 0.70) ** 2 + ((1.0 + E_p) * w2 / 0.70) ** 2))
        w2l = np.zeros((len(f), len(phi), 2), dtype=np.complex128)
        w2l[:, :, 0] = -E_p / gs[w1]
        w2l[:, :, 1] = (1.0 + E_p) / gs[w2]
        by_sig = {}
        for sn in (0.0, 2.0, 10.0):
            pn0 = ((sn * 1e-9) ** 2) / A_f_dm
            pn1 = pn0 * ((w1 / 0.70) ** 2) / 0.50
            pn2 = pn0 * ((w2 / 0.70) ** 2) / 0.50
            vl = int_nm(
                eval_weights_on_atm(w2l, Phi_lay, [Hp[w1], Hp[w2]], Hp[1.65], [pn1, pn2])[0],
                F_pr * mask_dm,
            )
            vw = int_nm(
                wiener_residual_psd(Phi_lay, [Hp[w1], Hp[w2]], Hp[1.65], [pn1, pn2])[0],
                F_pr * mask_dm,
            )
            by_sig[str(int(sn))] = {"lin": vl, "wnr": vw}
        pair_rows.append(
            {
                "label": label,
                "w1_nm": int(round(w1 * 1000)),
                "w2_nm": int(round(w2 * 1000)),
                "E_lev": E_p,
                "noise_mult_rms": rms_mult,
                "by_sig": by_sig,
                "note": note,
            }
        )

    # Pupil misregistration sensitivity at z = 60 deg
    Phi60, _, _, gs60, _, _ = build_channel_transfers(
        60.0, [0.60, 0.75], MK_LAYERS, SITE_ALT_M, f, phi
    )
    E60 = (gs60[0.75] - 1.0) / (gs60[0.60] - gs60[0.75])
    f_par = f[:, None] * np.cos(phi)[None, :]
    reg_rows = []
    for dx_mm in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        dx_m = dx_mm * 1e-3
        psd_r = sum(
            Phi60[k] * (E60 ** 2) * 2.0 * (1.0 - np.cos(2.0 * math.pi * f_par * dx_m))
            for k in range(len(MK_LAYERS))
        )
        reg_rows.append(
            {
                "dx_mm": dx_mm,
                "pct_D": dx_mm / (DEFAULT_D_M * 1000.0) * 100.0,
                "scexao_act": dx_mm / (DEFAULT_D_M * 1000.0 / 50.0),
                "wfe_dm25_nm": int_nm(psd_r, F_pr * mask_dm),
                "wfe_full_nm": int_nm(psd_r, F_pr),
            }
        )

    return {
        "site": {
            "name": "Maunakea Summit",
            "alt_m": SITE_ALT_M,
            "pressure_hpa": 615.0,
            "temp_c": 2.0,
            "rh_pct": 20.0,
            "p_v_pa": pv,
            "rho_a_kgm3": rho_a,
            "rho_w_gm3": rho_w * 1e3,
            "H_col_m": H_col_m,
            "D_m": DEFAULT_D_M,
            "f_dm_cut_m1": DEFAULT_F_DM_CUT,
            "seeing_500_arcsec": 0.65,
            "r0_500_cm": r0_500_m * 100.0,
            "r0_1650_cm": r0_500_m * ((1.65 / 0.50) ** 1.2) * 100.0,
        },
        "dispersion": {
            "rows": refractivity_rows,
            "E_moist": E_moist,
            "E_dry": E_dry,
            "E_wet": E_wet,
            "E_cauchy": E_cauchy,
            "dry_wet_cond": dry_wet_cond,
            "noise_amp_5050_var": noise_amp_5050_var,
            "noise_amp_5050_rms": math.sqrt(noise_amp_5050_var),
            "noise_amp_opt_var": noise_amp_opt_var,
            "noise_amp_opt_rms": math.sqrt(noise_amp_opt_var),
            "opt_split_600_pct": opt_split_600 * 100.0,
            "opt_split_750_pct": (1.0 - opt_split_600) * 100.0,
            "sn_m0_nm": sn_m0,
        },
        "ray_table": ray_table,
        "zenith_scan": zenith_rows,
        "sensitivity": sensitivity_rows,
        "water_vapor": wv_rows,
        "extrap_noiseless": extrap_noiseless,
        "extrap_noise": noise_rows,
        "contrast": contrast_rows,
        "mismatch": mismatch_rows,
        "wavelength_pairs": pair_rows,
        "registration": reg_rows,
    }
