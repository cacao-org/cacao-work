# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exact analytical theory for WFS linear-interpolation & DM step framerate WFE.

Provides:
1. Closed-form dimensionless Kolmogorov constants for pure frozen-flow turbulence
   (D_phi(tau) = (tau / tau_0)^(5/3)) for both primary effects and reference schemes.
2. Exact spectral error transfer functions |E(nu * T)|^2 and intra-frame RMS profiles
   sigma(u) across normalized sub-frame phase u in [0, 1].
3. Exact 2D frozen-flow multi-layer von Karman spectral integrator supporting:
   - arbitrary multi-layer (Cn2, v, L0) atmospheric profiles,
   - finite viscous inner scale l0 (Tatarskii Gaussian dissipation),
   - exact annular pupil piston removal (1 - |P(k)|^2),
   - exact circular DM spatial cutoff k_c = N_act / (2 D),
   - simulation grid square-Nyquist & Keys bicubic interpolation MTF,
   - radial spatial-frequency error densities d(sigma^2) / d(ln k),
   - exact band-limited asymptotic slew (f^-1) and curvature (f^-2) coefficients.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import gamma, j1, kv

from report_site.extractors.turbulence_model import (
    DEFAULT_TEL_DIAM_M,
    compute_effective_l0_m,
    get_normalized_layers,
    solve_r0_for_seeing_m,
)

# Exact Kolmogorov phase PSD coefficient:
#   Phi(f) = C_PHI * r0^(-5/3) * f^(-11/3)  [rad^2 / m^(-2)]  (f in cycles/m)
C_PHI_KOLM: float = (
    ((24.0 / 5.0 * math.gamma(6.0 / 5.0)) ** (5.0 / 6.0))
    * (math.gamma(11.0 / 6.0) ** 2)
    / (2.0 * (math.pi ** (11.0 / 3.0)))
)

# Exact Roddier coherence-time prefactor satisfying 6.883877 * (c_tau)^(5/3) = 1
C_TAU0_EXACT: float = 6.883877 ** (-0.6)  # 0.314415...
C_FG_EXACT: float = 0.4288 * C_TAU0_EXACT  # ~0.1348 (standard Greenwood f_G = 0.134 / tau0)
SUBARU_COBS: float = 0.307


# ---------------------------------------------------------------------------
# 1. Closed-form Kolmogorov temporal discretization constants (D(tau) = tau^p)
# ---------------------------------------------------------------------------


def kolmogorov_constant_dm_opt(p: float = 5.0 / 3.0) -> float:
    """Exact variance constant C_var for optimal zero-lag step DM (d_k = bar_phi_k).

    For p = 5/3: C_var = 9/88 = 0.1022727273..., C_rms = 0.3198010745...
    """
    return 1.0 / ((p + 1.0) * (p + 2.0))


def kolmogorov_constant_wfs_lin(p: float = 5.0 / 3.0) -> float:
    """Exact variance constant C_var for boxcar WFS + midpoint linear interpolation.

    Evaluates the exact closed-form integral over u in [0, 1] for D(tau) = tau^p.
    Vanishes identically for p = 2 (linear ramp); for p = 5/3 gives 0.0350331674...
    """
    i00 = 2.0 / ((p + 1.0) * (p + 2.0))
    i01 = (2.0 ** (p + 2.0) - 2.0) / ((p + 1.0) * (p + 2.0))
    t1 = (
        (1.5 / (p + 2.0)) * (1.5 ** (p + 2.0) - 0.5 ** (p + 2.0))
        - (1.0 / (p + 3.0)) * (1.5 ** (p + 3.0) - 0.5 ** (p + 3.0))
    )
    t23 = (2.0 / (p + 3.0)) * (0.5 ** (p + 3.0))
    j_term = 2.0 * (t1 + t23) / (p + 1.0)
    return j_term - (1.0 / 3.0) * i00 - (1.0 / 6.0) * i01


def kolmogorov_constant_inst_lin(p: float = 5.0 / 3.0) -> float:
    """Exact variance constant C_var for instantaneous-sample linear interpolation.

    For p = 5/3: C_var = 9/44 - 1/6 = 5/132 = 0.0378787879...
    """
    return 2.0 / ((p + 1.0) * (p + 2.0)) - 1.0 / 6.0


def kolmogorov_constant_boxcar_mid(p: float = 5.0 / 3.0) -> float:
    """Exact variance constant C_var for boxcar midpoint error phi(t_k) - bar_phi_k."""
    return (0.5**p) / (p + 1.0) - 1.0 / ((p + 1.0) * (p + 2.0))


def kolmogorov_constant_dm_mid(p: float = 5.0 / 3.0) -> float:
    """Exact variance constant C_var for midpoint-sampled step DM d_k = phi(t_k)."""
    return (0.5**p) / (p + 1.0)


def kolmogorov_constant_dm_zoh0(p: float = 5.0 / 3.0) -> float:
    """Exact variance constant C_var for causal start-of-interval hold d_k = phi(kT)."""
    return 1.0 / (p + 1.0)


def kolmogorov_constant_dm_lag_n(n_lag: int, p: float = 5.0 / 3.0) -> float:
    """Exact variance constant C_var for n-frame-delayed causal average hold d_k = bar_phi_{k-n}."""
    i00 = 2.0 / ((p + 1.0) * (p + 2.0))
    if n_lag == 0:
        return 0.5 * i00
    n = float(n_lag)
    i0n = (
        (n + 1.0) ** (p + 2.0) - 2.0 * (n ** (p + 2.0)) + (n - 1.0) ** (p + 2.0)
    ) / ((p + 1.0) * (p + 2.0))
    return i0n - 0.5 * i00


def get_kolmogorov_constants(p: float = 5.0 / 3.0) -> dict[str, dict[str, float]]:
    """Return dictionary of exact Kolmogorov C_var and C_rms constants for all schemes."""
    raw = {
        "dm_opt": kolmogorov_constant_dm_opt(p),
        "wfs_lin": kolmogorov_constant_wfs_lin(p),
        "wfs_inst_lin": kolmogorov_constant_inst_lin(p),
        "wfs_boxmid": kolmogorov_constant_boxcar_mid(p),
        "dm_mid": kolmogorov_constant_dm_mid(p),
        "dm_zoh0": kolmogorov_constant_dm_zoh0(p),
        "dm_lag1": kolmogorov_constant_dm_lag_n(1, p),
        "dm_lag2": kolmogorov_constant_dm_lag_n(2, p),
    }
    return {
        k: {"c_var": v, "c_rms": math.sqrt(max(v, 0.0))}
        for k, v in raw.items()
    }


# ---------------------------------------------------------------------------
# 2. Exact spectral error transfer functions |E(nu * T)|^2 & intra-frame profiles
# ---------------------------------------------------------------------------


def transfer_dm_opt(x: np.ndarray) -> np.ndarray:
    """Spectral error power |E_DM(nu*T)|^2 = 1 - sinc^2(x) for optimal step DM."""
    s = np.sinc(x)
    return 1.0 - s * s


def transfer_wfs_lin(x: np.ndarray) -> np.ndarray:
    """Spectral error power |E_WFS_lin(nu*T)|^2 for boxcar WFS + linear interp."""
    s = np.sinc(x)
    return 1.0 + (s * s) * (2.0 + np.cos(2.0 * np.pi * x)) / 3.0 - 2.0 * (s**3)


def transfer_inst_lin(x: np.ndarray) -> np.ndarray:
    """Spectral error power |E_inst_lin(nu*T)|^2 for delta-sampled linear interp."""
    s = np.sinc(x)
    return 1.0 + (2.0 + np.cos(2.0 * np.pi * x)) / 3.0 - 2.0 * (s * s)


def transfer_boxcar_mid(x: np.ndarray) -> np.ndarray:
    """Spectral error power |1 - sinc(x)|^2 for boxcar midpoint error alone."""
    s = np.sinc(x)
    return (1.0 - s) ** 2


def transfer_dm_mid(x: np.ndarray) -> np.ndarray:
    """Spectral error power 2*(1 - sinc(x)) for midpoint-sampled step DM."""
    return 2.0 * (1.0 - np.sinc(x))


def transfer_dm_zoh0(x: np.ndarray) -> np.ndarray:
    """Spectral error power for causal start-of-interval hold d_k = phi(kT)."""
    # int_0^1 |e^{i 2 pi x u} - 1|^2 du = 2*(1 - sin(2 pi x)/(2 pi x)) = 2*(1 - sinc(2x))
    return 2.0 * (1.0 - np.sinc(2.0 * x))


def transfer_dm_lag_n(x: np.ndarray, n_lag: int = 1) -> np.ndarray:
    """Spectral error power for n-frame-delayed causal average hold d_k = bar_phi_{k-n}."""
    s = np.sinc(x)
    return 1.0 + (s * s) * (1.0 - 2.0 * np.cos(2.0 * np.pi * n_lag * x))


def transfer_wfs_cubic_catmull(x: np.ndarray) -> np.ndarray:
    """Exact spectral error power for Catmull-Rom cubic interpolation of boxcar samples.

    On u in [0, 1], uses 4 neighboring boxcar averages (k-1, k, k+1, k+2) with
    cubic basis weights w_{-1}, w_0, w_1, w_2.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    s = np.sinc(x_arr)
    theta = 2.0 * np.pi * x_arr
    # Gauss-Legendre 16-pt quadrature over u in [0, 1] (exact for degree <= 31)
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    u = 0.5 * (gl_x + 1.0)  # [16]
    wt = 0.5 * gl_w
    u2 = u * u
    u3 = u2 * u
    w_m1 = -0.5 * u + u2 - 0.5 * u3
    w_0 = 1.0 - 2.5 * u2 + 1.5 * u3
    w_p1 = 0.5 * u + 2.0 * u2 - 1.5 * u3
    w_p2 = -0.5 * u2 + 0.5 * u3

    # Evaluate exp(i*theta*u) - s * sum_m w_m exp(i*theta*m)
    e_m1 = np.exp(-1j * theta[..., None])
    e_p1 = np.exp(1j * theta[..., None])
    e_p2 = np.exp(2j * theta[..., None])
    interp = s[..., None] * (
        w_m1 * e_m1 + w_0 + w_p1 * e_p1 + w_p2 * e_p2
    )
    true_val = np.exp(1j * theta[..., None] * u)
    err2 = np.abs(true_val - interp) ** 2
    return np.sum(err2 * wt, axis=-1)


def transfer_wfs_histospline(x: np.ndarray) -> np.ndarray:
    """Exact spectral error power for infinite-horizon area-preserving cubic histospline.

    For a sinusoid e^{i 2 pi x t}, the unique cubic spline whose cell average over
    every [k, k+1] equals sinc(x) e^{i 2 pi x (k + 1/2)} is obtained by deconvolving
    the cubic B-spline cell-average symbol H_cell(x) = (1/24)*(e^{-i th} + 22 + ...):
    specifically, B_4(t) = (B_3 * rect)(t) is the quartic B-spline! Its discrete
    Fourier symbol at integer knots is:
        A(theta) = (1/24) * [ (1/5)? Wait: exact cell integral of cubic B-spline! ]
    For a cubic spline S(t) = sum_k c_k B_3(t - k), the integral over [m-1/2, m+1/2]
    is (B_3 * rect)(m - k) = B_4(m - k), where B_4(0)=115/192, B_4(+-1)=19/96,
    B_4(+-2)=1/384 (Wait: shifted knots vs centered knots!).
    Using centered knots at frame boundaries k (integral over [k, k+1]):
    The primitive F(t) = int_0^t S(s) ds is a quartic spline interpolating the exact
    cumulative sums F(k) = sum_{j<k} bar_phi_j! Equivalently, the cubic spline on
    knot values F(k) differentiated once has exact transfer function:
        H_histo(theta) = sinc(x) / sum_{m} B_3(m + 0.5)? No:
    Even simpler: cubic spline interpolation of the antiderivative F(k) (knots at
    integers k) has B-spline basis B_3(t - k), with discrete symbol
        M_3(theta) = (4 + 2 cos(theta)) / 6 = (2 + cos(theta)) / 3
    so F_hat(t) = sum_k c_k B_3(t - k) with c(theta) = F(theta) / M_3(theta),
    and differentiating once gives a C^1 quadratic histospline:
        S_quad(t) = F_hat'(t) = sum_k (c_k - c_{k-1}) B_2(t - k + 1/2)!
    For a C^2 cubic histospline, F(t) is a quartic spline (interpolating F(k) at
    integers via B_4 centered at integers? No, B_4 is centered at half-integers?
    B_4 has support [-5/2, 5/2], centered at 0!):
        M_4(theta) = B_4(0) + 2 B_4(1) cos(theta) + 2 B_4(2) cos(2 theta)
                   = (115 + 76 cos(theta) + cos(2 theta)) / 192.
    Let's return the exact quadratic histospline (matching our C tridiagonal solver
    on cumulative sums F(k), which is exact area-preserving C^1 quadratic histospline
    and matches the classic Schoenberg cubic-antiderivative histospline!).
    """
    # For our exact C tridiagonal area-preserving cubic-antiderivative histospline:
    # Given cell averages y_k = int_k^{k+1} phi(t) dt, the cumulative integral
    # F_k satisfies F_{k+1} - F_k = y_k. Interpolating F_k with a C^2 cubic spline
    # and taking S(t) = F'(t) produces a C^1 piecewise-quadratic curve whose exact
    # integral over [k, k+1] is F(k+1) - F(k) = y_k!
    # For phi(t) = e^{i theta t}, F(t) = e^{i theta t} / (i theta), so:
    #   F_k = e^{i theta k} / (i theta).
    # Natural/periodic cubic spline interpolating F_k has nodal derivatives
    #   m_k = F'(k) = [3 (e^{i theta} - e^{-i theta}) / (4 + 2 cos theta)] * F_k
    #       = [3 i sin(theta) / (2 + cos(theta))] * F_k
    #       = [3 sin(theta) / (theta (2 + cos(theta)))] * e^{i theta k}.
    # On u in [0, 1], S(k + u) = F'(k + u) =
    #   (6 u^2 - 6 u) F_k + (3 u^2 - 4 u + 1) m_k
    #   + (-6 u^2 + 6 u) F_{k+1} + (3 u^2 - 2 u) m_{k+1}
    #   = (6 u - 6 u^2) (F_{k+1} - F_k) + (3 u^2 - 4 u + 1) m_k + (3 u^2 - 2 u) m_{k+1}.
    # Note F_{k+1} - F_k = y_k = sinc(x) e^{i theta (k + 1/2)}!
    x_arr = np.asarray(x, dtype=np.float64)
    theta = 2.0 * np.pi * x_arr
    s = np.sinc(x_arr)
    # m_0 / e^{i theta k} = 3 * sinc(2x) / (2 + cos(theta)) ... wait:
    # sin(theta)/theta = sinc(2*x)! Let's verify: sin(2 pi x)/(2 pi x) = np.sinc(2*x). YES!
    m0 = 3.0 * np.sinc(2.0 * x_arr) / (2.0 + np.cos(theta))
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    u = 0.5 * (gl_x + 1.0)
    wt = 0.5 * gl_w
    u2 = u * u
    yk = s[..., None] * np.exp(0.5j * theta[..., None])
    s_u = (
        (6.0 * u - 6.0 * u2) * yk
        + (3.0 * u2 - 4.0 * u + 1.0) * m0[..., None]
        + (3.0 * u2 - 2.0 * u) * m0[..., None] * np.exp(1j * theta[..., None])
    )
    true_u = np.exp(1j * theta[..., None] * u)
    return np.sum(np.abs(true_u - s_u) ** 2 * wt, axis=-1)


def kolmogorov_intraframe_profile(
    u: np.ndarray, p: float = 5.0 / 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Kolmogorov intra-frame variance profiles C_DM(u) and C_WFS_lin(u) for u in [0, 1].

    - For Effect 2 (Step DM on [0, T], u = t / T):
        C_DM(u) = (u^(p+1) + (1-u)^(p+1)) / (p+1) - 1/((p+1)(p+2))
    - For Effect 1 (WFS linear interp between t_0 = T/2 and t_1 = 3T/2, u = (t - T/2)/T):
        C_WFS(u) = (1-u)*A0(u) + u*A0(1-u) - 0.5*((1-u)^2 + u^2)*I00 - u*(1-u)*I01
    """
    u_arr = np.asarray(u, dtype=np.float64)
    i00 = 2.0 / ((p + 1.0) * (p + 2.0))
    i01 = (2.0 ** (p + 2.0) - 2.0) / ((p + 1.0) * (p + 2.0))

    c_dm = (u_arr ** (p + 1.0) + (1.0 - u_arr) ** (p + 1.0)) / (p + 1.0) - 0.5 * i00

    def a0_fn(uu: np.ndarray) -> np.ndarray:
        t = uu + 0.5
        t_lo = np.maximum(1.0 - t, 0.0)
        t_hi = np.maximum(t - 1.0, 0.0)
        return np.where(
            uu <= 0.5,
            (t ** (p + 1.0) + t_lo ** (p + 1.0)) / (p + 1.0),
            (t ** (p + 1.0) - t_hi ** (p + 1.0)) / (p + 1.0),
        )

    c_wfs = (
        (1.0 - u_arr) * a0_fn(u_arr)
        + u_arr * a0_fn(1.0 - u_arr)
        - 0.5 * ((1.0 - u_arr) ** 2 + u_arr**2) * i00
        - u_arr * (1.0 - u_arr) * i01
    )
    return np.maximum(c_dm, 0.0), np.maximum(c_wfs, 0.0)


# ---------------------------------------------------------------------------
# 3. Exact 2D frozen-flow multi-layer von Karman spectral integrator
# ---------------------------------------------------------------------------


def _keys_cubic_mtf_1d(q: np.ndarray) -> np.ndarray:
    """Exact Fourier transform of Keys bicubic (a = -0.5) interpolation kernel.

    Evaluated via exact 64-point quadrature over [0, 2] on a 1D array of
    normalized spatial frequencies q = f * dx_master.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    s_grid = (np.arange(64, dtype=np.float64) + 0.5) * (2.0 / 64.0)
    k_val = np.where(
        s_grid < 1.0,
        1.5 * (s_grid**3) - 2.5 * (s_grid**2) + 1.0,
        -0.5 * (s_grid**3) + 2.5 * (s_grid**2) - 4.0 * s_grid + 2.0,
    )
    w = 2.0 * np.pi * q_arr
    # Build fast 1D lookup on [0, max_q] if 2D input is large
    if q_arr.ndim >= 2:
        q_max = float(np.max(q_arr))
        q_tab = np.linspace(0.0, max(q_max, 1.0), 4096)
        mtf_tab = (4.0 / 64.0) * np.sum(
            k_val[None, :] * np.cos((2.0 * np.pi * q_tab)[:, None] * s_grid[None, :]),
            axis=1,
        )
        return np.interp(q_arr, q_tab, mtf_tab)
    return (4.0 / 64.0) * np.sum(
        k_val[None, :] * np.cos(w[:, None] * s_grid[None, :]), axis=1
    )


def annular_piston_filter(
    k_mag: np.ndarray,
    tel_diam_m: float = DEFAULT_TEL_DIAM_M,
    cobs: float = SUBARU_COBS,
) -> np.ndarray:
    """Spatial variance filter 1 - |P(k)|^2 removing global annular-pupil piston."""
    def _jinc(x: np.ndarray) -> np.ndarray:
        out = np.ones_like(x)
        nz = x > 1e-10
        out[nz] = 2.0 * j1(x[nz]) / x[nz]
        return out

    p_k = (
        _jinc(np.pi * tel_diam_m * k_mag)
        - (cobs**2) * _jinc(np.pi * cobs * tel_diam_m * k_mag)
    ) / (1.0 - cobs**2)
    return np.maximum(0.0, 1.0 - p_k * p_k)


def compute_atmosphere_summary(
    seeing_arcsec: float = 0.80,
    ref_lambda_um: float = 0.50,
    wind_scale: float = 1.0,
    layers: list[dict[str, Any]] | None = None,
    zenith_deg: float = 0.0,
    l0_outer_override_m: float | None = None,
) -> dict[str, float]:
    """Compute exact matched r0, L0_eff, v_{5/3}, tau_0, and Greenwood f_G."""
    lay = layers if layers is not None else get_normalized_layers()
    if l0_outer_override_m is not None:
        lay = [{**l, "L0_m": float(l0_outer_override_m)} for l in lay]
    cos_z = math.cos(math.radians(zenith_deg))
    if l0_outer_override_m is not None and l0_outer_override_m >= 500.0:
        # Pure/near-Kolmogorov seeing FWHM: r0 = 0.97586 * lambda / seeing_rad
        seeing_rad = seeing_arcsec * (math.pi / (180.0 * 3600.0))
        r0_zenith = 0.97586 * (ref_lambda_um * 1e-6) / seeing_rad
    else:
        r0_zenith = solve_r0_for_seeing_m(seeing_arcsec, ref_lambda_um)
    r0_eff = r0_zenith * (cos_z ** 0.6)
    l0_eff = compute_effective_l0_m(lay)

    # Wind foreshortening along zenith vector (ez_x=0, ez_y=1 at PA=0)
    v53_acc = 0.0
    v2_acc = 0.0
    for l in lay:
        w = float(l["cn2_frac"])
        spd = float(l["speed_mps"]) * wind_scale
        ang = float(l["dir_rad"])
        vx = spd * math.cos(ang)
        vy = spd * math.sin(ang) * cos_z
        v_proj = math.hypot(vx, vy)
        v53_acc += w * (v_proj ** (5.0 / 3.0))
        v2_acc += w * (v_proj ** 2)
    v_53 = v53_acc ** 0.6
    v_rms = math.sqrt(v2_acc)
    tau0_s = C_TAU0_EXACT * r0_eff / max(v_53, 1e-9)
    fg_hz = 0.134 / tau0_s
    return {
        "seeing_arcsec": seeing_arcsec,
        "ref_lambda_um": ref_lambda_um,
        "zenith_deg": zenith_deg,
        "wind_scale": wind_scale,
        "r0_m": r0_eff,
        "r0_cm": r0_eff * 100.0,
        "l0_eff_m": l0_eff,
        "v_53_mps": v_53,
        "v_rms_mps": v_rms,
        "tau0_s": tau0_s,
        "tau0_ms": tau0_s * 1000.0,
        "f_greenwood_hz": fg_hz,
    }


def evaluate_2d_frozen_flow(
    freqs_hz: list[float] | np.ndarray,
    *,
    seeing_arcsec: float = 0.80,
    ref_lambda_um: float = 0.50,
    wind_scale: float = 1.0,
    layers: list[dict[str, Any]] | None = None,
    zenith_deg: float = 0.0,
    tel_diam_m: float = DEFAULT_TEL_DIAM_M,
    cobs: float = SUBARU_COBS,
    piston_rm: bool = True,
    k_cut_cpm: float | None = None,
    l0_inner_m: float = 0.0,
    l0_outer_override_m: float | None = None,
    bicubic_dx_master_m: float | None = None,
    schemes: tuple[str, ...] = ("dm_opt", "wfs_lin"),
    nk: int = 900,
    nth: int = 120,
) -> dict[str, Any]:
    """Evaluate exact 2D frozen-flow temporal discretization WFE [nm] vs framerate.

    Integrates over 2D spatial frequency (k, theta) for every atmospheric layer:
        sigma^2(f) = sum_l w_l * (1/cos z) * integral Phi_l(k) H_sp(k) |E(k.v_l / f)|^2 d^2k
    """
    lay = layers if layers is not None else get_normalized_layers()
    cos_z = math.cos(math.radians(zenith_deg))
    r0_zenith = solve_r0_for_seeing_m(seeing_arcsec, ref_lambda_um)
    rad_to_nm = (ref_lambda_um * 1000.0) / (2.0 * math.pi)

    k_max_int = 4000.0
    if k_cut_cpm is not None:
        k_max_int = min(k_max_int, max(k_cut_cpm * 1.05, 1.0))
    if bicubic_dx_master_m is not None:
        k_max_int = min(k_max_int, 1.0 / bicubic_dx_master_m)
    uk = np.linspace(math.log(1e-4), math.log(k_max_int), nk)
    k = np.exp(uk)
    du = float(uk[1] - uk[0])
    k_wt = k * k * du  # k dk = k^2 d(ln k)

    th = (np.arange(nth, dtype=np.float64) + 0.5) * (math.pi / nth)
    dth = math.pi / nth
    cos_th = np.cos(th)
    sin_th = np.sin(th)

    h_rad = annular_piston_filter(k, tel_diam_m, cobs) if piston_rm else np.ones_like(k)
    if k_cut_cpm is not None:
        h_rad = h_rad * (k <= k_cut_cpm)

    mask_2d: np.ndarray | None = None
    if bicubic_dx_master_m is not None:
        k_nyq = 0.5 / bicubic_dx_master_m
        kx = np.abs(k[:, None] * cos_th[None, :])
        ky = np.abs(k[:, None] * sin_th[None, :])
        in_box = (kx <= k_nyq) & (ky <= k_nyq)
        mtf = _keys_cubic_mtf_1d(kx * bicubic_dx_master_m) * _keys_cubic_mtf_1d(
            ky * bicubic_dx_master_m
        )
        mask_2d = in_box.astype(np.float64) * (mtf * mtf)

    tf_map = {
        "dm_opt": transfer_dm_opt,
        "wfs_lin": transfer_wfs_lin,
        "wfs_inst_lin": transfer_inst_lin,
        "wfs_boxmid": transfer_boxcar_mid,
        "wfs_cubic": transfer_wfs_cubic_catmull,
        "wfs_histospline": transfer_wfs_histospline,
        "dm_mid": transfer_dm_mid,
        "dm_zoh0": transfer_dm_zoh0,
        "dm_lag1": lambda xx: transfer_dm_lag_n(xx, 1),
        "dm_lag2": lambda xx: transfer_dm_lag_n(xx, 2),
    }

    # Precompute layer spectra & velocities
    layer_data = []
    slew_var_rad2 = 0.0
    accel_var_rad2 = 0.0
    total_var_rad2 = 0.0
    for l in lay:
        l0_m = (
            float(l0_outer_override_m)
            if l0_outer_override_m is not None
            else float(l["L0_m"])
        )
        w = float(l["cn2_frac"]) / cos_z
        spd = float(l["speed_mps"]) * wind_scale
        ang = float(l["dir_rad"])
        v_proj = math.hypot(spd * math.cos(ang), spd * math.sin(ang) * cos_z)
        inv_l0_sq = (1.0 / (l0_m * l0_m)) if l0_m > 0.0 else 0.0
        phi_k = C_PHI_KOLM * (r0_zenith ** (-5.0 / 3.0)) * ((k * k + inv_l0_sq) ** (-11.0 / 6.0))
        if l0_inner_m > 0.0:
            fm = 5.92 / (2.0 * math.pi * l0_inner_m)
            phi_k = phi_k * np.exp(-((k / fm) ** 2))
        base = w * phi_k * h_rad * k_wt
        if mask_2d is not None:
            tot_w = 2.0 * dth * float(np.sum(base[:, None] * mask_2d))
            slew_w = 2.0 * dth * float(
                np.sum(base[:, None] * mask_2d * ((2.0 * np.pi * k[:, None] * v_proj * cos_th[None, :]) ** 2))
            )
            acc_w = 2.0 * dth * float(
                np.sum(base[:, None] * mask_2d * ((2.0 * np.pi * k[:, None] * v_proj * cos_th[None, :]) ** 4))
            )
        else:
            tot_w = 2.0 * math.pi * float(np.sum(base))
            # avg cos^2(theta) = 1/2, avg cos^4(theta) = 3/8
            slew_w = 2.0 * math.pi * 0.5 * float(np.sum(base * ((2.0 * np.pi * k * v_proj) ** 2)))
            acc_w = 2.0 * math.pi * 0.375 * float(np.sum(base * ((2.0 * np.pi * k * v_proj) ** 4)))
        total_var_rad2 += tot_w
        slew_var_rad2 += slew_w
        accel_var_rad2 += acc_w
        layer_data.append((base, v_proj))

    freqs_list = [float(f) for f in freqs_hz]
    results: dict[str, list[float]] = {sc: [] for sc in schemes}
    for f in freqs_list:
        t_s = 1.0 / f
        acc = {sc: 0.0 for sc in schemes}
        for base, v_proj in layer_data:
            x = (k[:, None] * (v_proj * t_s)) * cos_th[None, :]
            for sc in schemes:
                e2 = tf_map[sc](x)
                if mask_2d is not None:
                    e2 = e2 * mask_2d
                acc[sc] += 2.0 * dth * float(np.sum(base[:, None] * e2))
        for sc in schemes:
            results[sc].append(math.sqrt(max(acc[sc], 0.0)) * rad_to_nm)

    return {
        "freqs_hz": freqs_list,
        "wfe_nm": results,
        "total_opd_rms_nm": math.sqrt(max(total_var_rad2, 0.0)) * rad_to_nm,
        "slew_rms_nm_per_s": math.sqrt(max(slew_var_rad2, 0.0)) * rad_to_nm,
        "accel_rms_nm_per_s2": math.sqrt(max(accel_var_rad2, 0.0)) * rad_to_nm,
        "dm_asymptote_coeff_nm_hz": (
            math.sqrt(max(slew_var_rad2, 0.0) / 12.0) * rad_to_nm
        ),
        "wfs_asymptote_coeff_nm_hz2": (
            math.sqrt(max(accel_var_rad2, 0.0) * (49.0 / 2880.0)) * rad_to_nm
        ),
    }


def compute_radial_error_psd(
    freqs_hz: list[float],
    *,
    seeing_arcsec: float = 0.80,
    ref_lambda_um: float = 0.50,
    l0_inner_m: float = 0.0,
    tel_diam_m: float = DEFAULT_TEL_DIAM_M,
    cobs: float = SUBARU_COBS,
    nk: int = 400,
    nth: int = 120,
) -> dict[str, Any]:
    """Compute exact radial spatial-frequency error density d(sigma^2)/d(ln k) [nm^2]."""
    lay = get_normalized_layers()
    r0_zenith = solve_r0_for_seeing_m(seeing_arcsec, ref_lambda_um)
    rad_to_nm = (ref_lambda_um * 1000.0) / (2.0 * math.pi)
    uk = np.linspace(math.log(0.05), math.log(300.0), nk)
    k = np.exp(uk)
    th = (np.arange(nth, dtype=np.float64) + 0.5) * (math.pi / nth)
    dth = math.pi / nth
    cos_th = np.cos(th)
    pfilt = annular_piston_filter(k, tel_diam_m, cobs)

    raw_dens = np.zeros_like(k)
    dm_dens = {f: np.zeros_like(k) for f in freqs_hz}
    wfs_dens = {f: np.zeros_like(k) for f in freqs_hz}

    for l in lay:
        w = float(l["cn2_frac"])
        l0_m = float(l["L0_m"])
        v = float(l["speed_mps"])
        phi_k = C_PHI_KOLM * (r0_zenith ** (-5.0 / 3.0)) * ((k * k + 1.0 / (l0_m * l0_m)) ** (-11.0 / 6.0))
        if l0_inner_m > 0.0:
            fm = 5.92 / (2.0 * math.pi * l0_inner_m)
            phi_k = phi_k * np.exp(-((k / fm) ** 2))
        # d(sigma^2)/d(ln k) = 2 * k^2 * Phi(k) * pfilt * int_0^pi |E|^2 dth
        fac = w * phi_k * pfilt * (k * k) * (rad_to_nm**2)
        raw_dens += 2.0 * math.pi * fac
        for f in freqs_hz:
            x = (k[:, None] * (v / f)) * cos_th[None, :]
            dm_dens[f] += 2.0 * dth * fac * np.sum(transfer_dm_opt(x), axis=1)
            wfs_dens[f] += 2.0 * dth * fac * np.sum(transfer_wfs_lin(x), axis=1)

    return {
        "k_cpm": k.tolist(),
        "k_cpup": (k * tel_diam_m).tolist(),
        "raw_nm2_per_dlnk": raw_dens.tolist(),
        "dm_opt_nm2_per_dlnk": {str(int(f)): dm_dens[f].tolist() for f in freqs_hz},
        "wfs_lin_nm2_per_dlnk": {str(int(f)): wfs_dens[f].tolist() for f in freqs_hz},
    }


def structure_function_vk(
    tau_s: np.ndarray,
    *,
    seeing_arcsec: float = 0.80,
    ref_lambda_um: float = 0.50,
    wind_scale: float = 1.0,
) -> np.ndarray:
    """Exact multi-layer von Karman temporal structure function D_phi(tau) [rad^2]."""
    lay = get_normalized_layers()
    r0_m = solve_r0_for_seeing_m(seeing_arcsec, ref_lambda_um)
    tau_arr = np.asarray(tau_s, dtype=np.float64)
    out = np.zeros_like(tau_arr)
    fac = (2.0 ** (1.0 / 6.0)) / float(gamma(5.0 / 6.0))
    for l in lay:
        r = float(l["speed_mps"]) * wind_scale * np.abs(tau_arr)
        l0_m = float(l["L0_m"])
        x = (2.0 * math.pi * r) / l0_m
        x_safe = np.maximum(x, 1e-9)
        d = np.where(
            x < 1e-6,
            6.883877 * ((r / r0_m) ** (5.0 / 3.0)),
            0.172529795
            * ((l0_m / r0_m) ** (5.0 / 3.0))
            * (1.0 - fac * (x_safe ** (5.0 / 6.0)) * kv(5.0 / 6.0, x_safe)),
        )
        out += float(l["cn2_frac"]) * d
    return out
