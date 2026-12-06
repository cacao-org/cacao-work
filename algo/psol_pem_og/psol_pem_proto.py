#!/usr/bin/env python3
"""
Passive PSOL Consistency / Closed-Loop Prediction-Error Minimization (PEM)
Prototype for Adaptive Optics Optical-Gain (WFSfact) Estimation.

Demonstrates and benchmarks:
  1. Exact PSOL step-leakage physics when WFSfact != 1 / g_true:
       OL_alpha[t] = u[t - d] + WFSfact * w[t]
                   = (WFSfact * g_true) * phi[t]
                     + (1 - WFSfact * g_true) * u[t - d]
                     + WFSfact * n[t]
     (Prompt sign convention: w[t] = g_true * (phi[t] - u[t - d]) + n[t].
      In CACAO modalfilter.c / modalwhite.c, u_DM = -u so OL = WFSfact * w - u_DM.)
  2. How optical-gain mismatch creates the lag-d signature visible in
     cacao-fpsexec-modalwhite (rho_w(d), Bartlett Q_tilde, r_wu(d)).
  3. Passive PSOL/PEM estimators across temporal whitening orders:
       - Raw OLS / PSOL orthogonality (F = 1)
       - First-difference (F = Delta = 1 - q^-1)
       - Second-difference (F = Delta^2 = 1 - 2 q^-1 + q^-2)
       - Adaptive iterative AR(p) PEM (p = d - 1, noise-feedback-bias-free)
       - Over-parameterized fixed & joint AR(p >= d) PEM (showing noise-feedback
         bias and closed-loop collinearity / valley flattening)
  4. Exact analytical bias decomposition (B_turb vs B_noise).
  5. Direct benchmark against CACAO's exogenous Instrumental-Variables probe
     estimator (cacao-fpsexec-modalog).
  6. Online closed-loop global/low-order passive WFSfact tracker under optical
     gain steps and drifts.

Run:
    /home/guyon/miniforge3/bin/python3 psol_pem_proto.py --out-dir .
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from scipy import signal


# =============================================================================
# 1. Atmospheric Turbulence Generators (Single- & Multi-Mode)
# =============================================================================

def generate_turbulence(
    n_frames: int,
    n_modes: int = 1,
    model: Literal["ar1", "ar2", "von_karman"] = "von_karman",
    fs_hz: float = 1000.0,
    rms_nm: float | np.ndarray = 200.0,
    wind_hz: float | np.ndarray = 12.0,
    outer_hz: float = 0.8,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate realistic temporal atmospheric modal wavefront time series [n_frames, n_modes].

    Models:
      - 'ar1': Markov random-walk-like AR(1), PSD ~ f^-2 above corner.
      - 'ar2': Damped second-order inertial mode, PSD ~ f^-4 at high f.
      - 'von_karman': Realistic AO modal PSD transitioning smoothly from flat
          below outer_hz, to f^-8/3 in the inertial range, to f^-17/3 above
          the wind-crossing knee wind_hz (Conan et al. 1995).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    rms_arr = np.broadcast_to(np.asarray(rms_nm, dtype=np.float64), (n_modes,)).copy()
    wind_arr = np.broadcast_to(np.asarray(wind_hz, dtype=np.float64), (n_modes,)).copy()

    burn = 2048
    n_tot = n_frames + burn
    phi = np.zeros((n_frames, n_modes), dtype=np.float64)

    if model == "ar1":
        for m in range(n_modes):
            a1 = np.exp(-2.0 * np.pi * wind_arr[m] / fs_hz)
            eps = rng.standard_normal(n_tot)
            x = signal.lfilter([1.0], [1.0, -a1], eps)
            x = x[burn:]
            x -= np.mean(x)
            x *= rms_arr[m] / (np.std(x) + 1e-12)
            phi[:, m] = x

    elif model == "ar2":
        for m in range(n_modes):
            # Critically / slightly under-damped 2nd-order filter matching wind_hz
            w0 = 2.0 * np.pi * wind_arr[m] / fs_hz
            zeta = 0.75
            r = np.exp(-zeta * w0)
            wd = w0 * np.sqrt(max(1.0 - zeta * zeta, 1e-6))
            a1 = -2.0 * r * np.cos(wd)
            a2 = r * r
            eps = rng.standard_normal(n_tot)
            x = signal.lfilter([1.0], [1.0, a1, a2], eps)
            x = x[burn:]
            x -= np.mean(x)
            x *= rms_arr[m] / (np.std(x) + 1e-12)
            phi[:, m] = x

    elif model == "von_karman":
        # Oversample in FFT length to avoid periodic wrap-around artifacts
        n_fft = 1 << int(np.ceil(np.log2(n_frames * 4)))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs_hz)
        for m in range(n_modes):
            fc = wind_arr[m]
            # Smooth Conan-like modal temporal PSD:
            # flat below outer_hz -> f^-8/3 -> f^-17/3 above wind-crossing knee fc
            psd = (freqs**2 + outer_hz**2) ** (-4.0 / 3.0) / (
                1.0 + (freqs / fc) ** 2
            ) ** (3.0 / 2.0)
            psd[0] = 0.0
            amp = np.sqrt(psd)
            re = rng.standard_normal(len(freqs))
            im = rng.standard_normal(len(freqs))
            spec = amp * (re + 1j * im)
            spec[0] = 0.0
            spec[-1] = spec[-1].real
            ts = np.fft.irfft(spec, n=n_fft)
            # Extract interior non-periodic segment
            start = n_fft // 4
            seg = ts[start : start + n_frames].copy()
            seg -= np.mean(seg)
            seg *= rms_arr[m] / (np.std(seg) + 1e-12)
            phi[:, m] = seg
    else:
        raise ValueError(f"Unknown turbulence model: {model}")

    return phi


# =============================================================================
# 2. Fractional / Integer DM Latency Kernel
# =============================================================================

def apply_dm_delay(u: np.ndarray, tau: float) -> np.ndarray:
    """Apply 2-tap fractional delay H_tau(q^-1) = (1-f) q^-l + f q^-(l+1) to u[t, m]."""
    u_arr = np.asarray(u, dtype=np.float64)
    squeeze = u_arr.ndim == 1
    if squeeze:
        u_arr = u_arr[:, None]
    n_t, n_m = u_arr.shape
    l_int = int(np.floor(tau + 1e-9))
    frac = float(tau - l_int)
    if abs(frac) < 1e-9:
        frac = 0.0
    y = np.zeros_like(u_arr)
    if l_int < n_t:
        y[l_int:] += (1.0 - frac) * u_arr[: n_t - l_int]
    if frac > 0.0 and (l_int + 1) < n_t:
        y[l_int + 1 :] += frac * u_arr[: n_t - l_int - 1]
    return y[:, 0] if squeeze else y


def fit_dstep_ar_predictor(
    ol_train: np.ndarray,
    tau: float,
    order: int = 8,
    ridge: float = 1e-3,
    max_dc_gain: float = 0.995,
) -> np.ndarray:
    """Fit per-mode d-step-ahead linear predictor P_m of order `order` on OL training data.

    Predicts (1 - f) * phi[t + l] + f * phi[t + l + 1] from [phi[t], ..., phi[t - order + 1]].
    """
    x = np.asarray(ol_train, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n_t, n_m = x.shape
    l_int = int(np.floor(tau + 1e-9))
    frac = float(tau - l_int)
    if abs(frac) < 1e-9:
        frac = 0.0
    max_fwd = l_int + (1 if frac > 0.0 else 0)
    t0 = order - 1
    t1 = n_t - max_fwd
    n_row = t1 - t0
    coeffs = np.zeros((n_m, order), dtype=np.float64)

    for m in range(n_m):
        xm = x[:, m]
        X = np.empty((n_row, order), dtype=np.float64)
        for k in range(order):
            X[:, k] = xm[t0 - k : t1 - k]
        y = (1.0 - frac) * xm[t0 + l_int : t1 + l_int]
        if frac > 0.0:
            y = y + frac * xm[t0 + l_int + 1 : t1 + l_int + 1]
        G = X.T @ X
        tr = np.trace(G) / order
        G[np.diag_indices(order)] += ridge * max(tr, 1e-12)
        rhs = X.T @ y
        c = np.linalg.solve(G, rhs)
        # Mild DC stability cap (matching mkEOFPF maxdcgain)
        dc = np.sum(c)
        if dc > max_dc_gain:
            c *= max_dc_gain / dc
        coeffs[m] = c
    return coeffs


# =============================================================================
# 3. Closed-Loop AO Simulator (Prompt Sign Convention)
# =============================================================================

@dataclass
class LoopTelemetry:
    """Recorded closed-loop AO modal telemetry (prompt sign convention: u ~ +phi)."""

    phi: np.ndarray        # True atmospheric wavefront [T, M]
    n: np.ndarray          # WFS measurement noise [T, M]
    w: np.ndarray          # Closed-loop WFS measurement [T, M]
    u_ctrl: np.ndarray     # Controller DM command [T, M]
    probe: np.ndarray      # Exogenous DM probe p[t] [T, M] (0 if passive)
    u_tot: np.ndarray      # Total DM command u_ctrl + probe [T, M]
    y_dm: np.ndarray       # Delayed DM surface seen by WFS H_tau * u_tot [T, M]
    phi_res: np.ndarray    # True sky residual phi - y_dm [T, M]
    ol_loop: np.ndarray    # PSOL constructed inside loop with alpha_loop [T, M]
    g_true: np.ndarray     # True optical gain [T, M] or [M]
    alpha_loop: np.ndarray # Loop's assumed WFSfact [T, M] or [M]
    tau: float             # Hardware + readout latency [frames]


def simulate_closed_loop(
    phi: np.ndarray,
    g_true: float | np.ndarray = 0.65,
    wfsfact_loop: float | np.ndarray = 1.0,
    tau: float = 3.0,
    controller: Literal["integrator", "predictive"] = "predictive",
    int_gain: float = 0.35,
    int_leak: float = 0.99,
    pred_order: int = 8,
    pred_coeffs: np.ndarray | None = None,
    noise_rms_nm: float | np.ndarray = 10.0,
    probe_rms_nm: float | np.ndarray = 0.0,
    extra_dm_step: np.ndarray | None = None,
    online_alpha_fn: Callable[[int, np.ndarray, np.ndarray, np.ndarray], np.ndarray | None] | None = None,
    alpha_clip: tuple[float, float] = (0.3, 4.0),
    rng: np.random.Generator | None = None,
) -> LoopTelemetry:
    """Simulate a closed-loop modal AO system.

    Prompt sign convention:
        phi_res[t] = phi[t] - y_dm[t],     where y_dm[t] = (H_tau * u_tot)[t]
        w[t]       = g_true[t] * phi_res[t] + n[t]
        OL[t]      = y_dm_ctrl[t] + WFSfact * w[t]   (note: uses total y_dm so probe cancels too)

    CACAO modalfilter.c sign convention is identical with u_DM = -u_tot:
        w_cacao    = g_true * (phi + y_dm_cacao) + n
        OL_cacao   = WFSfact * w_cacao - y_dm_cacao = OL_prompt.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    phi_2d = np.asarray(phi, dtype=np.float64)
    if phi_2d.ndim == 1:
        phi_2d = phi_2d[:, None]
    n_t, n_m = phi_2d.shape

    # Broadcast g_true -> [T, M]
    g_arr = np.asarray(g_true, dtype=np.float64)
    if g_arr.ndim == 0:
        g_tm = np.full((n_t, n_m), float(g_arr), dtype=np.float64)
    elif g_arr.ndim == 1:
        if len(g_arr) == n_t and n_m == 1:
            g_tm = g_arr[:, None]
        elif len(g_arr) == n_m:
            g_tm = np.broadcast_to(g_arr[None, :], (n_t, n_m)).copy()
        elif len(g_arr) == n_t:
            g_tm = np.broadcast_to(g_arr[:, None], (n_t, n_m)).copy()
        else:
            raise ValueError("Incompatible g_true shape")
    else:
        g_tm = g_arr.copy()

    alpha_init = np.broadcast_to(np.asarray(wfsfact_loop, dtype=np.float64), (n_m,)).copy()
    alpha_tm = np.zeros((n_t, n_m), dtype=np.float64)

    noise_arr = np.broadcast_to(np.asarray(noise_rms_nm, dtype=np.float64), (n_m,))
    probe_arr = np.broadcast_to(np.asarray(probe_rms_nm, dtype=np.float64), (n_m,))

    n_noise = rng.standard_normal((n_t, n_m)) * noise_arr[None, :]
    if np.any(probe_arr > 0.0):
        # Zero-mean Rademacher (+1/-1) exogenous probe (optimal variance/peak ratio)
        probe = rng.choice([-1.0, 1.0], size=(n_t, n_m)) * probe_arr[None, :]
    else:
        probe = np.zeros((n_t, n_m), dtype=np.float64)

    if extra_dm_step is not None:
        ext = np.asarray(extra_dm_step, dtype=np.float64)
        if ext.ndim == 1:
            ext = ext[:, None]
        probe = probe + ext

    # Calibrate predictive controller on nominal open-loop statistics if not provided
    if controller == "predictive" and pred_coeffs is None:
        # Calibrate on clean open-loop + nominal WFS noise (as mkEOFPF does when OG = 1)
        phi_cal = phi_2d + rng.standard_normal((n_t, n_m)) * (
            noise_arr[None, :] / np.maximum(g_tm[0:1, :], 0.2)
        )
        pred_coeffs = fit_dstep_ar_predictor(phi_cal, tau=tau, order=pred_order, ridge=2e-3)

    l_int = int(np.floor(tau + 1e-9))
    frac = float(tau - l_int)
    if abs(frac) < 1e-9:
        frac = 0.0

    w = np.zeros((n_t, n_m), dtype=np.float64)
    u_ctrl = np.zeros((n_t, n_m), dtype=np.float64)
    u_tot = np.zeros((n_t, n_m), dtype=np.float64)
    y_dm = np.zeros((n_t, n_m), dtype=np.float64)
    phi_res = np.zeros((n_t, n_m), dtype=np.float64)
    ol_loop = np.zeros((n_t, n_m), dtype=np.float64)

    alpha_curr = alpha_init.copy()
    u_clip = 10.0 * np.maximum(np.std(phi_2d, axis=0), 50.0)

    for t in range(n_t):
        alpha_tm[t] = alpha_curr

        # Delayed DM shape reaching WFS at frame t
        ym = np.zeros(n_m, dtype=np.float64)
        if t >= l_int:
            ym += (1.0 - frac) * u_tot[t - l_int]
        if frac > 0.0 and t >= l_int + 1:
            ym += frac * u_tot[t - l_int - 1]
        y_dm[t] = ym

        # Sky residual and WFS measurement
        phi_res[t] = phi_2d[t] - ym
        w[t] = g_tm[t] * phi_res[t] + n_noise[t]

        # PSOL reconstruction inside loop
        ol_loop[t] = ym + alpha_curr * w[t]

        # Controller update
        if controller == "integrator":
            u_prev = u_ctrl[t - 1] if t > 0 else 0.0
            uc = int_leak * u_prev + int_gain * alpha_curr * w[t]
        elif controller == "predictive":
            assert pred_coeffs is not None
            uc = np.zeros(n_m, dtype=np.float64)
            p_ord = pred_coeffs.shape[1]
            for k in range(p_ord):
                if t - k >= 0:
                    uc += pred_coeffs[:, k] * ol_loop[t - k]
        else:
            raise ValueError(f"Unknown controller: {controller}")

        uc = np.clip(uc, -u_clip, u_clip)
        u_ctrl[t] = uc
        u_tot[t] = uc + probe[t]

        # Optional online passive/IV WFSfact update callback
        if online_alpha_fn is not None:
            new_alpha = online_alpha_fn(t, w, u_tot, alpha_curr)
            if new_alpha is not None:
                alpha_curr = np.clip(np.asarray(new_alpha, dtype=np.float64), alpha_clip[0], alpha_clip[1])

    return LoopTelemetry(
        phi=phi_2d,
        n=n_noise,
        w=w,
        u_ctrl=u_ctrl,
        probe=probe,
        u_tot=u_tot,
        y_dm=y_dm,
        phi_res=phi_res,
        ol_loop=ol_loop,
        g_true=g_tm,
        alpha_loop=alpha_tm,
        tau=tau,
    )


# =============================================================================
# 4. Whitening Filters & Optical-Gain Estimators (Passive PEM + Exogenous IV)
# =============================================================================

def apply_fir_whitener(x: np.ndarray, f_coeffs: np.ndarray) -> np.ndarray:
    """Apply causal FIR filter F(q^-1) = sum_{k=0}^p f[k] q^-k along axis 0.

    Returns valid output trimmed by first p samples so there are no zero-pad transients.
    f_coeffs can be 1D [p+1] (broadcast to all modes) or 2D [M, p+1].
    """
    arr = np.asarray(x, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[:, None]
    n_t, n_m = arr.shape
    fc = np.asarray(f_coeffs, dtype=np.float64)
    if fc.ndim == 1:
        p = len(fc) - 1
        out = np.zeros((n_t - p, n_m), dtype=np.float64)
        for k in range(p + 1):
            out += fc[k] * arr[p - k : n_t - k]
    else:
        p = fc.shape[1] - 1
        out = np.zeros((n_t - p, n_m), dtype=np.float64)
        for k in range(p + 1):
            out += arr[p - k : n_t - k] * fc[:, k][None, :]
    return out[:, 0] if squeeze else out


def diff_filter(order: int) -> np.ndarray:
    """Return binomial FIR coefficients for (1 - q^-1)^order."""
    if order == 0:
        return np.array([1.0], dtype=np.float64)
    c = np.array([1.0], dtype=np.float64)
    for _ in range(order):
        c = np.convolve(c, np.array([1.0, -1.0]))
    return c


def fit_ar_whitener(x: np.ndarray, order: int, ridge: float = 1e-6) -> np.ndarray:
    """Fit per-mode monic AR(order) whitening filter F_m(q^-1) = [1, a_1, ..., a_p] to x[T, M]."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_t, n_m = arr.shape
    if order <= 0:
        return np.ones((n_m, 1), dtype=np.float64)

    fc = np.zeros((n_m, order + 1), dtype=np.float64)
    fc[:, 0] = 1.0
    for m in range(n_m):
        xm = arr[:, m] - np.mean(arr[:, m])
        X = np.empty((n_t - order, order), dtype=np.float64)
        for k in range(1, order + 1):
            X[:, k - 1] = xm[order - k : n_t - k]
        y = xm[order:]
        G = X.T @ X
        tr = np.trace(G) / order
        G[np.diag_indices(order)] += ridge * max(tr, 1e-12)
        a = np.linalg.solve(G, X.T @ y)
        # Residual is y - sum a_k x[t-k] => filter coeffs [1, -a_1, ..., -a_p]
        fc[m, 1:] = -a
    return fc


def estimate_g_fixed_filter(
    w: np.ndarray,
    u_tot: np.ndarray,
    tau: float,
    f_coeffs: np.ndarray,
    pool_global: bool = False,
    burn: int = 32,
) -> np.ndarray | float:
    """Passive PSOL-consistency / pre-whitened OLS estimator for g = 1 / WFSfact.

    Solves equivalently:
        min_g  sum_t (F(w[t] + g * y_dm[t]))^2
      <=>  sum_t (F OL_alpha[t]) * (F y_dm[t]) = 0,   alpha = 1/g.
    """
    w2 = np.asarray(w, dtype=np.float64)
    u2 = np.asarray(u_tot, dtype=np.float64)
    if w2.ndim == 1:
        w2 = w2[:, None]
        u2 = u2[:, None]
    y_dm = apply_dm_delay(u2, tau)
    w_s = w2[burn:]
    y_s = y_dm[burn:]
    w_s = w_s - np.mean(w_s, axis=0, keepdims=True)
    y_s = y_s - np.mean(y_s, axis=0, keepdims=True)

    fw = apply_fir_whitener(w_s, f_coeffs)
    fy = apply_fir_whitener(y_s, f_coeffs)

    num = -np.sum(fw * fy, axis=0)
    den = np.sum(fy * fy, axis=0)

    if pool_global:
        # Inverse-residual-variance / signal-power weighted global estimate across modes
        # Weight by mode residual variance scale so one noisy mode doesn't dominate
        # First-pass per-mode variance scale of fw
        var_w = np.maximum(np.var(fw, axis=0), 1e-12)
        wts = 1.0 / var_w
        return float(np.sum(wts * num) / np.maximum(np.sum(wts * den), 1e-24))

    return num / np.maximum(den, 1e-24)


def estimate_g_iterative_pem(
    w: np.ndarray,
    u_tot: np.ndarray,
    tau: float,
    ar_order: int | None = None,
    n_iter: int = 8,
    pool_global: bool = False,
    burn: int = 32,
    g_init: float = 1.0,
) -> tuple[np.ndarray | float, np.ndarray]:
    """Adaptive iterative Closed-Loop Prediction-Error Minimization (PEM).

    Alternates:
      1. Form WFS-unit PSOL: OL_w[t] = w[t] + g * y_dm[t]
      2. Fit per-mode AR(p) whitening filter A_m(q^-1) on OL_w[t]
      3. Minimize sum_t (A_m(q^-1) (w[t] + g * y_dm[t]))^2 over g in closed form.

    Default ar_order = max(1, floor(tau) - 1): the maximum AR order that keeps
    B_noise = 0 identically and prevents closed-loop collinearity with lag-d DM action!
    """
    w2 = np.asarray(w, dtype=np.float64)
    u2 = np.asarray(u_tot, dtype=np.float64)
    if w2.ndim == 1:
        w2 = w2[:, None]
        u2 = u2[:, None]
    n_m = w2.shape[1]

    if ar_order is None:
        l_int = int(np.floor(tau + 1e-9))
        ar_order = max(1, l_int - 1)

    y_dm = apply_dm_delay(u2, tau)
    w_s = w2[burn:] - np.mean(w2[burn:], axis=0, keepdims=True)
    y_s = y_dm[burn:] - np.mean(y_dm[burn:], axis=0, keepdims=True)

    g_vec = np.full(n_m, float(g_init), dtype=np.float64)
    f_coeffs = np.zeros((n_m, ar_order + 1), dtype=np.float64)
    f_coeffs[:, 0] = 1.0

    for _ in range(n_iter):
        ol_w = w_s + y_s * g_vec[None, :]
        f_coeffs = fit_ar_whitener(ol_w, order=ar_order, ridge=1e-5)
        fw = apply_fir_whitener(w_s, f_coeffs)
        fy = apply_fir_whitener(y_s, f_coeffs)
        num = -np.sum(fw * fy, axis=0)
        den = np.sum(fy * fy, axis=0)

        if pool_global:
            # Estimate residual innovation variance per mode for GLS weighting
            res = fw + fy * g_vec[None, :]
            sig2 = np.maximum(np.var(res, axis=0), 1e-12)
            wts = 1.0 / sig2
            g_glob = float(np.sum(wts * num) / np.maximum(np.sum(wts * den), 1e-24))
            g_glob = float(np.clip(g_glob, 0.05, 5.0))
            g_vec[:] = g_glob
        else:
            g_vec = np.clip(num / np.maximum(den, 1e-24), 0.05, 5.0)

    if pool_global:
        return float(g_vec[0]), f_coeffs
    return g_vec, f_coeffs


def estimate_g_exogenous_iv(
    w: np.ndarray,
    u_tot: np.ndarray,
    probe: np.ndarray,
    tau: float,
    use_diff: bool = True,
    pool_global: bool = False,
    burn: int = 32,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """CACAO modalog.c exogenous Instrumental-Variables estimator (prompt sign convention).

    Instrument: z[t] = (H_tau * probe)[t]
    Regressor:  y[t] = -(H_tau * u_tot)[t]  (since w = g * (phi - y_dm) + n)
    Estimator:  g_hat = sum (Dz * Dw) / sum (Dz * (-Dy_dm))
    Also returns block-sum autocorrelation-robust 1-sigma SE (matching modalog.c).
    """
    w2 = np.asarray(w, dtype=np.float64)
    u2 = np.asarray(u_tot, dtype=np.float64)
    p2 = np.asarray(probe, dtype=np.float64)
    if w2.ndim == 1:
        w2, u2, p2 = w2[:, None], u2[:, None], p2[:, None]

    y_dm = apply_dm_delay(u2, tau)[burn:]
    z_prb = apply_dm_delay(p2, tau)[burn:]
    w_s = w2[burn:]

    f = diff_filter(1) if use_diff else diff_filter(0)
    fw = apply_fir_whitener(w_s, f)
    fy = apply_fir_whitener(y_dm, f)
    fz = apply_fir_whitener(z_prb, f)

    # Prompt sign: w = -g * y_dm + g * phi + n
    s_zw = -np.sum(fz * fw, axis=0)
    s_zy = np.sum(fz * fy, axis=0)
    g_m = s_zw / np.maximum(np.abs(s_zy), 1e-24) * np.sign(s_zy + 1e-30)

    # Block-sum autocorrelation-robust SE (matching modalog.c lines 673-695)
    n_eval, n_m = fw.shape
    blk_len = max(int(np.ceil(tau)) + 2, 8)
    n_blk = max(n_eval // blk_len, 1)
    se_m = np.zeros(n_m, dtype=np.float64)
    for m in range(n_m):
        res_m = fw[:, m] + g_m[m] * fy[:, m]
        s_blk2 = 0.0
        for b in range(n_blk):
            b0 = b * blk_len
            b1 = n_eval if b + 1 == n_blk else b0 + blk_len
            sb = float(np.sum(fz[b0:b1, m] * res_m[b0:b1]))
            s_blk2 += sb * sb
        se_m[m] = np.sqrt(s_blk2) / max(abs(float(s_zy[m])), 1e-24)

    if pool_global:
        # Inverse-variance weighted global combination
        inv_v = 1.0 / np.maximum(se_m**2, 1e-18)
        g_glob = float(np.sum(inv_v * g_m) / np.sum(inv_v))
        se_glob = float(1.0 / np.sqrt(np.sum(inv_v)))
        return g_glob, se_glob

    return g_m, se_m


def decompose_bias_exact(
    tel: LoopTelemetry,
    f_coeffs: np.ndarray,
    burn: int = 32,
) -> dict[str, float]:
    """Verify exact bias identity:
        g_hat - g_true = B_turb + B_noise
      where:
        B_turb  = -g_true * sum((F phi) * (F y_dm)) / sum((F y_dm)^2)
        B_noise = -sum((F n) * (F y_dm)) / sum((F y_dm)^2)
    Works on mode 0 (or variance-weighted mean across modes).
    """
    phi_s = tel.phi[burn:] - np.mean(tel.phi[burn:], axis=0, keepdims=True)
    n_s = tel.n[burn:] - np.mean(tel.n[burn:], axis=0, keepdims=True)
    w_s = tel.w[burn:] - np.mean(tel.w[burn:], axis=0, keepdims=True)
    y_s = tel.y_dm[burn:] - np.mean(tel.y_dm[burn:], axis=0, keepdims=True)

    f_phi = apply_fir_whitener(phi_s, f_coeffs)
    f_n = apply_fir_whitener(n_s, f_coeffs)
    f_w = apply_fir_whitener(w_s, f_coeffs)
    f_y = apply_fir_whitener(y_s, f_coeffs)

    g_true = float(np.mean(tel.g_true[burn:]))
    den = float(np.sum(f_y * f_y))
    g_hat = float(-np.sum(f_w * f_y) / max(den, 1e-24))
    b_turb = float(-g_true * np.sum(f_phi * f_y) / max(den, 1e-24))
    b_noise = float(-np.sum(f_n * f_y) / max(den, 1e-24))
    return {
        "g_true": g_true,
        "g_hat": g_hat,
        "total_bias": g_hat - g_true,
        "b_turb": b_turb,
        "b_noise": b_noise,
        "identity_err": abs((g_hat - g_true) - (b_turb + b_noise)),
    }


# =============================================================================
# 5. modalwhite-Compatible Diagnostics (Exact Match to modalwhite.c)
# =============================================================================

def compute_modalwhite_metrics(
    w: np.ndarray,
    u: np.ndarray,
    tau: float,
    k_lags: int = 16,
    max_lag: int = 24,
    cacao_sign: bool = False,
) -> dict[str, np.ndarray | float]:
    """Compute modalwhite.c ACF rho_w(k), Bartlett Q_tilde, WFS-DM XCF r_wu(k), and Q_wu.

    By default uses prompt sign convention (u ~ +phi). Set cacao_sign=True to flip u -> -u
    so r_wu(d) matches modalwhite.c (< 0 under-correction, > 0 over-correction).
    """
    w2 = np.asarray(w, dtype=np.float64)
    u2 = np.asarray(u, dtype=np.float64)
    if w2.ndim == 1:
        w2, u2 = w2[:, None], u2[:, None]
    if cacao_sign:
        u2 = -u2

    n_t, n_m = w2.shape
    d = max(1, int(np.ceil(tau - 1e-4)))
    w0 = w2 - np.mean(w2, axis=0, keepdims=True)
    u0 = u2 - np.mean(u2, axis=0, keepdims=True)

    var_w = np.mean(w0 * w0, axis=0)
    var_u = np.mean(u0 * u0, axis=0)

    k_max = max(max_lag, d + k_lags)
    rho_w = np.zeros((k_max + 1, n_m), dtype=np.float64)
    rho_u = np.zeros((k_max + 1, n_m), dtype=np.float64)
    r_wu = np.zeros((k_max + 1, n_m), dtype=np.float64)

    rho_w[0] = 1.0
    rho_u[0] = 1.0
    denom_wu = np.sqrt(np.maximum(var_w * var_u, 1e-30))
    for k in range(k_max + 1):
        if k > 0:
            rho_w[k] = np.sum(w0[k:] * w0[:-k], axis=0) / (n_t * np.maximum(var_w, 1e-30))
            rho_u[k] = np.sum(u0[k:] * u0[:-k], axis=0) / (n_t * np.maximum(var_u, 1e-30))
            r_wu[k] = np.sum(w0[k:] * u0[:-k], axis=0) / (n_t * denom_wu)
        else:
            r_wu[0] = np.sum(w0 * u0, axis=0) / (n_t * denom_wu)

    # Exact MA(d-1) Bartlett-corrected Ljung-Box Q_tilde (modalwhite.c lines 671-686)
    vm = 1.0 + 2.0 * np.sum(rho_w[1:d] ** 2, axis=0)
    ks = np.arange(d, d + k_lags, dtype=np.float64)[:, None]
    lbw = (n_t * (n_t + 2.0)) / (n_t - ks)
    q_mode = np.sum(lbw * (rho_w[d : d + k_lags] ** 2), axis=0) / (k_lags * np.maximum(vm, 1e-12))

    # Bartlett Q_wu (modalwhite.c lines 771-786)
    vwu = np.maximum(1.0 + 2.0 * np.sum(rho_w[1:d] * rho_u[1:d], axis=0), 0.25)
    w_wu = (n_t / (n_t - ks)) * n_t
    q_wu = np.sum(w_wu * (r_wu[d : d + k_lags] ** 2), axis=0) / (k_lags * vwu)

    # Variance-weighted aggregates
    w_sum = max(float(np.sum(var_w)), 1e-30)
    wts = var_w / w_sum
    return {
        "d": d,
        "var_w": var_w,
        "rho_w": rho_w,
        "r_wu": r_wu,
        "Q_mode": q_mode,
        "Q_wu": q_wu,
        "rho_w_vw": np.sum(rho_w * wts[None, :], axis=1),
        "r_wu_vw": np.sum(r_wu * wts[None, :], axis=1),
        "Q_vw": float(np.sum(wts * q_mode)),
        "Q_wu_vw": float(np.sum(wts * q_wu)),
        "rho_d_vw": float(np.sum(wts * rho_w[d])),
        "rwu_d_vw": float(np.sum(wts * r_wu[d])),
        "cliff_ratio": float(
            np.sum(wts * np.abs(rho_w[d - 1])) / max(float(np.sum(wts * np.abs(rho_w[d]))), 1e-12)
        )
        if d > 1
        else 1.0,
    }


# =============================================================================
# 6. Online Passive Global/Low-Order OG Tracker
# =============================================================================

class OnlinePassiveOGTracker:
    """Sliding-window passive global/low-order WFSfact tracker using Delta^2, Delta^1, or AR PEM."""

    def __init__(
        self,
        tau: float = 3.0,
        window: int = 1024,
        update_every: int = 64,
        method: Literal["diff2", "diff1", "ar_pem"] = "diff2",
        ema_alpha: float = 0.30,
        g_bounds: tuple[float, float] = (0.25, 2.5),
    ):
        self.tau = tau
        self.window = window
        self.update_every = update_every
        self.method = method
        self.ema_alpha = ema_alpha
        self.g_bounds = g_bounds
        self.g_ema = 1.0
        self.history_t: list[int] = []
        self.history_g_raw: list[float] = []
        self.history_g_ema: list[float] = []

    def __call__(
        self,
        t: int,
        w_hist: np.ndarray,
        u_hist: np.ndarray,
        alpha_curr: np.ndarray,
    ) -> np.ndarray | None:
        if t < self.window or (t % self.update_every) != 0:
            return None
        w_win = w_hist[t - self.window + 1 : t + 1]
        u_win = u_hist[t - self.window + 1 : t + 1]

        if self.method == "ar_pem":
            g_raw, _ = estimate_g_iterative_pem(
                w_win,
                u_win,
                tau=self.tau,
                ar_order=max(1, int(np.floor(self.tau + 1e-9)) - 1),
                n_iter=6,
                pool_global=True,
                burn=16,
                g_init=self.g_ema,
            )
            g_raw = float(g_raw)
        elif self.method == "diff1":
            g_raw = float(
                estimate_g_fixed_filter(
                    w_win, u_win, tau=self.tau, f_coeffs=diff_filter(1), pool_global=True, burn=16
                )
            )
        elif self.method == "diff2":
            g_raw = float(
                estimate_g_fixed_filter(
                    w_win, u_win, tau=self.tau, f_coeffs=diff_filter(2), pool_global=True, burn=16
                )
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")

        g_clamped = float(np.clip(g_raw, self.g_bounds[0], self.g_bounds[1]))
        self.g_ema = (1.0 - self.ema_alpha) * self.g_ema + self.ema_alpha * g_clamped
        self.history_t.append(t)
        self.history_g_raw.append(g_raw)
        self.history_g_ema.append(self.g_ema)
        return np.full_like(alpha_curr, 1.0 / self.g_ema)


class OnlineIVOGTracker:
    """Sliding-window exogenous IV (modalog-style) global tracker for live comparison."""

    def __init__(
        self,
        probe: np.ndarray,
        tau: float = 3.0,
        window: int = 512,
        update_every: int = 64,
        ema_alpha: float = 0.35,
        g_bounds: tuple[float, float] = (0.25, 2.5),
    ):
        self.probe = probe
        self.tau = tau
        self.window = window
        self.update_every = update_every
        self.ema_alpha = ema_alpha
        self.g_bounds = g_bounds
        self.g_ema = 1.0
        self.history_t: list[int] = []
        self.history_g_ema: list[float] = []

    def __call__(
        self,
        t: int,
        w_hist: np.ndarray,
        u_hist: np.ndarray,
        alpha_curr: np.ndarray,
    ) -> np.ndarray | None:
        if t < self.window or (t % self.update_every) != 0:
            return None
        sl = slice(t - self.window + 1, t + 1)
        g_raw, _ = estimate_g_exogenous_iv(
            w_hist[sl], u_hist[sl], self.probe[sl], tau=self.tau, use_diff=True, pool_global=True, burn=16
        )
        g_clamped = float(np.clip(float(g_raw), self.g_bounds[0], self.g_bounds[1]))
        self.g_ema = (1.0 - self.ema_alpha) * self.g_ema + self.ema_alpha * g_clamped
        self.history_t.append(t)
        self.history_g_ema.append(self.g_ema)
        return np.full_like(alpha_curr, 1.0 / self.g_ema)


# =============================================================================
# 7. Quantitative Benchmark Suite (Generates Exact Numbers & Verifies Identities)
# =============================================================================

def run_radial_og_experiment(seed: int = 2026) -> dict:
    """Compare passive Delta^2/Delta^1 vs exogenous IV across 40 modes with radial OG drop."""
    rng = np.random.default_rng(seed)
    n_t = 10000
    n_m = 40
    tau = 3.0
    modes = np.arange(n_m)
    rad = np.sqrt(modes + 1.0)
    # Realistic radial PyWFS optical gain curve: ~0.85 low-order -> ~0.48 high-order
    g_true_m = 0.45 + 0.42 * np.exp(-((rad - 1.0) / 3.2) ** 2)
    rms_m = 220.0 * (modes + 1.0) ** (-0.60)
    wind_m = 5.0 * rad
    noise_m = np.full(n_m, 8.0)

    phi = generate_turbulence(n_t, n_modes=n_m, model="von_karman", rms_nm=rms_m, wind_hz=wind_m, rng=rng)
    tel_p = simulate_closed_loop(
        phi, g_true=g_true_m, wfsfact_loop=1.0, tau=tau, controller="predictive", noise_rms_nm=noise_m, rng=rng
    )
    tel_iv = simulate_closed_loop(
        phi,
        g_true=g_true_m,
        wfsfact_loop=1.0,
        tau=tau,
        controller="predictive",
        noise_rms_nm=noise_m,
        probe_rms_nm=3.0,
        rng=np.random.default_rng(seed + 1),
    )

    g_d1_m = estimate_g_fixed_filter(tel_p.w, tel_p.u_tot, tau, diff_filter(1), pool_global=False, burn=64)
    g_d2_m = estimate_g_fixed_filter(tel_p.w, tel_p.u_tot, tau, diff_filter(2), pool_global=False, burn=64)
    g_d2_lo = float(
        estimate_g_fixed_filter(tel_p.w[:, :15], tel_p.u_tot[:, :15], tau, diff_filter(2), pool_global=True, burn=64)
    )
    g_d2_hi = float(
        estimate_g_fixed_filter(tel_p.w[:, 15:], tel_p.u_tot[:, 15:], tau, diff_filter(2), pool_global=True, burn=64)
    )
    g_iv_m, se_iv_m = estimate_g_exogenous_iv(tel_iv.w, tel_iv.u_tot, tel_iv.probe, tau, use_diff=True)
    return {
        "modes": modes.tolist(),
        "g_true": g_true_m.tolist(),
        "g_diff1": g_d1_m.tolist(),
        "g_diff2": g_d2_m.tolist(),
        "g_diff2_lo15": g_d2_lo,
        "g_diff2_hi25": g_d2_hi,
        "g_iv": g_iv_m.tolist(),
        "se_iv": se_iv_m.tolist(),
        "g_true_lo15_mean": float(np.mean(g_true_m[:15])),
        "g_true_hi25_mean": float(np.mean(g_true_m[15:])),
    }


def run_online_tracking_experiment(seed: int = 4040) -> dict:
    """Simulate a 12 s (12,000-frame, 1 kHz) 20-mode closed-loop integrator under two-sided OG changes:
       t in [0, 3) s:    nominal g = 0.80 (WFSfact* = 1.25)
       t in [3, 6.8) s:  bad-seeing OG drop to g = 0.40 (WFSfact* = 2.50)
       t in [6.8, 10) s: seeing improvement ramp g: 0.40 -> 1.38
       t in [10, 12] s:  good-seeing OG surge g = 1.38 (WFSfact* = 0.72 — static loop rings!)
    """
    n_t = 12000
    n_m = 20
    tau = 3.0
    t_sec = np.arange(n_t) / 1000.0
    modes = np.arange(n_m)
    rms_m = 300.0 * (modes + 1.0) ** (-0.55)
    wind_m = 10.0 * np.sqrt(modes + 1.0)
    noise_m = np.full(n_m, 2.5)

    g_prof = np.full(n_t, 0.80, dtype=np.float64)
    g_prof[3000:6800] = 0.40
    g_prof[6800:10000] = np.linspace(0.40, 1.38, 3200)
    g_prof[10000:] = 1.38

    rng_phi = np.random.default_rng(seed)
    phi = generate_turbulence(n_t, n_modes=n_m, model="von_karman", rms_nm=rms_m, wind_hz=wind_m, rng=rng_phi)

    alpha0 = 1.0 / 0.80
    kw = dict(tau=tau, controller="integrator", int_gain=0.35, int_leak=0.996, noise_rms_nm=noise_m)

    # 1. Static uncalibrated (WFSfact fixed at nominal 1.25)
    tel_static = simulate_closed_loop(phi, g_true=g_prof, wfsfact_loop=alpha0, rng=np.random.default_rng(seed + 10), **kw)
    # 2. Passive Delta^1 tracker
    trk_d1 = OnlinePassiveOGTracker(tau=tau, window=1024, update_every=64, method="diff1", ema_alpha=0.35)
    trk_d1.g_ema = 0.80
    tel_d1 = simulate_closed_loop(
        phi, g_true=g_prof, wfsfact_loop=alpha0, online_alpha_fn=trk_d1, rng=np.random.default_rng(seed + 10), **kw
    )
    # 3. Passive Delta^2 tracker (strong temporal whitening, 0 nm probe)
    trk_d2 = OnlinePassiveOGTracker(tau=tau, window=1024, update_every=64, method="diff2", ema_alpha=0.35)
    trk_d2.g_ema = 0.80
    tel_d2 = simulate_closed_loop(
        phi, g_true=g_prof, wfsfact_loop=alpha0, online_alpha_fn=trk_d2, rng=np.random.default_rng(seed + 10), **kw
    )
    # 4. Exogenous IV tracker (modalog, 1.8 nm/mode probe -> 8.0 nm quadrature total across 20 modes)
    rng_iv = np.random.default_rng(seed + 20)
    probe_iv = rng_iv.choice([-1.0, 1.0], size=(n_t, n_m)) * 1.8
    trk_iv = OnlineIVOGTracker(probe=probe_iv, tau=tau, window=1024, update_every=64, ema_alpha=0.35)
    trk_iv.g_ema = 0.80
    tel_iv = simulate_closed_loop(
        phi, g_true=g_prof, wfsfact_loop=alpha0, extra_dm_step=probe_iv,
        online_alpha_fn=trk_iv, rng=np.random.default_rng(seed + 10), **kw
    )

    # Compute sliding-window PSOL step-leakage, modalwhite metrics & sky WFE RMS
    win_mw = 800
    step_mw = 150
    t_mw = []
    f2 = diff_filter(2)
    mw_series = {k: {"psol_leak": [], "rho_d": [], "wfe_nm": []} for k in ["static", "d1", "d2", "iv"]}
    tels = {"static": tel_static, "d1": tel_d1, "d2": tel_d2, "iv": tel_iv}
    for t_end in range(win_mw, n_t + 1, step_mw):
        sl = slice(t_end - win_mw, t_end)
        t_mw.append((t_end - 0.5 * win_mw) / 1000.0)
        for key, tel in tels.items():
            mw = compute_modalwhite_metrics(tel.w[sl], tel.u_tot[sl], tau=tau, cacao_sign=False)
            mw_series[key]["rho_d"].append(float(mw["rho_d_vw"]))
            ol = tel.y_dm[sl] + tel.w[sl] * tel.alpha_loop[sl]
            dol = apply_fir_whitener(ol, f2)
            dy = apply_fir_whitener(tel.y_dm[sl], f2)
            lks = [float(np.corrcoef(dol[:, m], dy[:, m])[0, 1]) for m in range(n_m)]
            mw_series[key]["psol_leak"].append(float(np.mean(lks)))
            wfe = float(np.sqrt(np.mean(np.sum(tel.phi_res[sl] ** 2, axis=1))))
            mw_series[key]["wfe_nm"].append(wfe)

    # Summary stats during drop plateau [4.5, 6.8] s and surge plateau [10.4, 12.0] s
    def _summarize(sl: slice) -> dict:
        out = {}
        for key, tel in tels.items():
            wfe = float(np.sqrt(np.mean(np.sum(tel.phi_res[sl] ** 2, axis=1))))
            g_est = float(np.mean(1.0 / tel.alpha_loop[sl, 0]))
            mw = compute_modalwhite_metrics(tel.w[sl], tel.u_tot[sl], tau=tau, cacao_sign=False)
            ol = tel.y_dm[sl] + tel.w[sl] * tel.alpha_loop[sl]
            dol = apply_fir_whitener(ol, f2)
            dy = apply_fir_whitener(tel.y_dm[sl], f2)
            lk = float(np.mean([np.corrcoef(dol[:, m], dy[:, m])[0, 1] for m in range(n_m)]))
            out[key] = {
                "mean_g_est": g_est,
                "mean_wfsfact": float(np.mean(tel.alpha_loop[sl, 0])),
                "sky_wfe_nm": wfe,
                "rho_d_vw": float(mw["rho_d_vw"]),
                "psol_leak": lk,
            }
        return out

    plat_summary = {
        "nominal_1_3s": _summarize(slice(1000, 2900)),
        "drop_4p5_6p8s": _summarize(slice(4500, 6800)),
        "surge_10p4_12s": _summarize(slice(10400, 12000)),
    }

    return {
        "t_sec": t_sec,
        "g_true": g_prof,
        "tels": tels,
        "t_mw": np.array(t_mw),
        "mw_series": mw_series,
        "plateau_summary": plat_summary,
    }


def run_benchmark_suite(seed: int = 1234) -> dict:
    """Run comprehensive quantitative experiments and return structured results."""
    results: dict = {}
    g_true = 0.65
    tau = 3.0
    n_frames = 8000

    # --- A. Ensemble-averaged exact bias decomposition across whitening orders (d = 3) ---
    # 20 realizations so Monte Carlo mean reveals E[B_noise] = 0 for p < d vs != 0 for p >= d
    names_ord = ["Raw (p=0)", "Delta^1 (p=1)", "Delta^2 (p=2)", "AR(2) Fixed (p=2)", "Delta^3 (p=3)", "AR(3) Fixed (p=3)", "AR(4) Fixed (p=4)"]
    accum = {k: {"g_hat": [], "total_bias": [], "b_turb": [], "b_noise": [], "identity_err": []} for k in names_ord}
    for tr in range(20):
        r_tr = np.random.default_rng(seed + tr)
        phi_vk = generate_turbulence(10000, n_modes=1, model="von_karman", rms_nm=200.0, wind_hz=12.0, rng=r_tr)
        tel_vk = simulate_closed_loop(
            phi_vk, g_true=g_true, wfsfact_loop=1.0, tau=3.0, controller="predictive", noise_rms_nm=10.0, rng=r_tr
        )
        filters = {
            "Raw (p=0)": diff_filter(0),
            "Delta^1 (p=1)": diff_filter(1),
            "Delta^2 (p=2)": diff_filter(2),
            "AR(2) Fixed (p=2)": fit_ar_whitener(tel_vk.phi, order=2)[0],
            "Delta^3 (p=3)": diff_filter(3),
            "AR(3) Fixed (p=3)": fit_ar_whitener(tel_vk.phi, order=3)[0],
            "AR(4) Fixed (p=4)": fit_ar_whitener(tel_vk.phi, order=4)[0],
        }
        for name, fc in filters.items():
            dec = decompose_bias_exact(tel_vk, fc)
            for k in accum[name]:
                accum[name][k].append(dec[k])

    bias_by_order = {}
    for name in names_ord:
        bias_by_order[name] = {
            "g_true": g_true,
            "g_hat": float(np.mean(accum[name]["g_hat"])),
            "total_bias": float(np.mean(accum[name]["total_bias"])),
            "b_turb": float(np.mean(accum[name]["b_turb"])),
            "b_noise": float(np.mean(accum[name]["b_noise"])),
            "std_g": float(np.std(accum[name]["g_hat"])),
            "max_identity_err": float(np.max(accum[name]["identity_err"])),
        }
    results["bias_decomposition_d3"] = bias_by_order

    # --- B. Monte Carlo comparison across turbulence models & controllers ---
    mc_trials = 20
    mc_table = {}
    configs = [
        ("AR(1) + Integrator", "ar1", "integrator"),
        ("AR(2) + Integrator", "ar2", "integrator"),
        ("VonKarman + Integrator", "von_karman", "integrator"),
        ("AR(2) + Predictive", "ar2", "predictive"),
        ("VonKarman + Predictive", "von_karman", "predictive"),
    ]
    for label, tmodel, ctrl in configs:
        ests = {k: [] for k in ["raw", "diff1", "diff2", "pem_ar2", "iv_4nm"]}
        for tr in range(mc_trials):
            r_tr = np.random.default_rng(seed + 1000 + 100 * len(mc_table) + tr)
            phi = generate_turbulence(n_frames, n_modes=1, model=tmodel, rms_nm=200.0, wind_hz=12.0, rng=r_tr)
            tel_p = simulate_closed_loop(
                phi, g_true=g_true, wfsfact_loop=1.0, tau=tau, controller=ctrl, noise_rms_nm=10.0, probe_rms_nm=0.0, rng=r_tr
            )
            ests["raw"].append(float(estimate_g_fixed_filter(tel_p.w, tel_p.u_tot, tau, diff_filter(0))[0]))
            ests["diff1"].append(float(estimate_g_fixed_filter(tel_p.w, tel_p.u_tot, tau, diff_filter(1))[0]))
            ests["diff2"].append(float(estimate_g_fixed_filter(tel_p.w, tel_p.u_tot, tau, diff_filter(2))[0]))
            gp, _ = estimate_g_iterative_pem(tel_p.w, tel_p.u_tot, tau=tau, ar_order=2)
            ests["pem_ar2"].append(float(gp[0]))
            tel_iv = simulate_closed_loop(
                phi, g_true=g_true, wfsfact_loop=1.0, tau=tau, controller=ctrl, noise_rms_nm=10.0, probe_rms_nm=4.0, rng=r_tr
            )
            giv, _ = estimate_g_exogenous_iv(tel_iv.w, tel_iv.u_tot, tel_iv.probe, tau=tau, use_diff=True)
            ests["iv_4nm"].append(float(giv[0]))

        mc_table[label] = {
            k: {
                "mean_g": float(np.mean(v)),
                "std_g": float(np.std(v)),
                "rel_bias_pct": float(100.0 * (np.mean(v) - g_true) / g_true),
                "mean_ratio": float(np.mean(v) / g_true),
                "std_ratio": float(np.std(v) / g_true),
            }
            for k, v in ests.items()
        }
    results["mc_turbulence_controller"] = mc_table

    # --- C. SNR sweep (ultra-bright 0 nm -> faint 60 nm, Von Karman + Predictive, d = 3) ---
    noise_grid = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0]
    snr_sweep = []
    for n_rms in noise_grid:
        vals = {k: [] for k in ["diff1", "diff2", "pem_ar2", "fixed_ar4", "iv_4nm"]}
        for tr in range(20):
            r_tr = np.random.default_rng(seed + 5000 + int(n_rms * 10) + tr)
            phi = generate_turbulence(n_frames, n_modes=1, model="von_karman", rms_nm=200.0, wind_hz=12.0, rng=r_tr)
            tel_p = simulate_closed_loop(
                phi, g_true=g_true, wfsfact_loop=1.0, tau=3.0, controller="predictive", noise_rms_nm=n_rms, rng=r_tr
            )
            vals["diff1"].append(float(estimate_g_fixed_filter(tel_p.w, tel_p.u_tot, 3.0, diff_filter(1))[0]))
            vals["diff2"].append(float(estimate_g_fixed_filter(tel_p.w, tel_p.u_tot, 3.0, diff_filter(2))[0]))
            gp, _ = estimate_g_iterative_pem(tel_p.w, tel_p.u_tot, tau=3.0, ar_order=2)
            vals["pem_ar2"].append(float(gp[0]))
            fc4 = fit_ar_whitener(tel_p.phi, order=4)[0]
            vals["fixed_ar4"].append(float(estimate_g_fixed_filter(tel_p.w, tel_p.u_tot, 3.0, fc4)[0]))

            tel_iv = simulate_closed_loop(
                phi, g_true=g_true, wfsfact_loop=1.0, tau=3.0, controller="predictive", noise_rms_nm=n_rms, probe_rms_nm=4.0, rng=r_tr
            )
            giv, _ = estimate_g_exogenous_iv(tel_iv.w, tel_iv.u_tot, tel_iv.probe, tau=3.0, use_diff=True)
            vals["iv_4nm"].append(float(giv[0]))

        entry = {"noise_rms_nm": n_rms}
        for k, v in vals.items():
            entry[k] = {
                "mean_ratio": float(np.mean(v) / g_true),
                "std_ratio": float(np.std(v) / g_true),
                "rel_bias_pct": float(100.0 * (np.mean(v) - g_true) / g_true),
            }
        snr_sweep.append(entry)
    results["snr_sweep"] = snr_sweep

    # --- D. Latency comparison: d = 2 vs tau = 2.4 vs d = 3 ---
    lat_results = {}
    for tau_val, label in [(2.0, "d=2"), (2.4, "tau=2.4"), (3.0, "d=3")]:
        vals = {k: [] for k in ["diff1", "diff2", "iv_4nm"]}
        for tr in range(20):
            r_tr = np.random.default_rng(seed + 8000 + int(tau_val * 100) + tr)
            phi = generate_turbulence(n_frames, n_modes=1, model="von_karman", rms_nm=200.0, wind_hz=12.0, rng=r_tr)
            tel_p = simulate_closed_loop(
                phi, g_true=g_true, wfsfact_loop=1.0, tau=tau_val, controller="predictive", noise_rms_nm=10.0, rng=r_tr
            )
            vals["diff1"].append(float(estimate_g_fixed_filter(tel_p.w, tel_p.u_tot, tau_val, diff_filter(1))[0]))
            vals["diff2"].append(float(estimate_g_fixed_filter(tel_p.w, tel_p.u_tot, tau_val, diff_filter(2))[0]))

            tel_iv = simulate_closed_loop(
                phi, g_true=g_true, wfsfact_loop=1.0, tau=tau_val, controller="predictive", noise_rms_nm=10.0, probe_rms_nm=4.0, rng=r_tr
            )
            giv, _ = estimate_g_exogenous_iv(tel_iv.w, tel_iv.u_tot, tel_iv.probe, tau=tau_val, use_diff=True)
            vals["iv_4nm"].append(float(giv[0]))

        lat_results[label] = {
            "tau": tau_val,
            "safe_max_order": max(1, int(np.floor(tau_val + 1e-9)) - 1),
            **{
                k: {
                    "mean_ratio": float(np.mean(v) / g_true),
                    "std_ratio": float(np.std(v) / g_true),
                    "rel_bias_pct": float(100.0 * (np.mean(v) - g_true) / g_true),
                }
                for k, v in vals.items()
            },
        }
    results["latency_comparison"] = lat_results

    # --- E. Radial 40-mode OG profile & Online 20-mode tracker summary ---
    results["radial_og"] = run_radial_og_experiment(seed=2026)
    online = run_online_tracking_experiment(seed=4040)
    results["online_plateau_summary"] = online["plateau_summary"]

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PSOL/PEM optical gain benchmark suite.")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Directory to write JSON summary")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    res = run_benchmark_suite()
    out_json = args.out_dir / "benchmark_results.json"
    out_json.write_text(json.dumps(res, indent=2))
    print(f"Wrote {out_json}\n")

    print("=== Ensemble-Averaged Exact Bias Identity (20 trials, Von Karman + Predictive, d=3, g_true=0.65) ===")
    for name, d in res["bias_decomposition_d3"].items():
        print(
            f"  {name:18s}: g_hat={d['g_hat']:+.4f} (std {d['std_g']:.3f}) | "
            f"total={d['total_bias']:+.4f} (B_turb={d['b_turb']:+.4f}, B_noise={d['b_noise']:+.4f}) "
            f"max_id_err={d['max_identity_err']:.1e}"
        )

    print("\n=== Monte Carlo Relative Bias [%] across Turbulence & Controllers (g_true=0.65, d=3) ===")
    hdr = f"  {'Regime':24s} | {'Raw':>8s} | {'Delta':>8s} | {'Delta^2':>8s} | {'NaivePEM':>8s} | {'IV(4nm)':>8s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for regime, row in res["mc_turbulence_controller"].items():
        print(
            f"  {regime:24s} | {row['raw']['rel_bias_pct']:+7.1f}% | "
            f"{row['diff1']['rel_bias_pct']:+7.1f}% | "
            f"{row['diff2']['rel_bias_pct']:+7.1f}% | "
            f"{row['pem_ar2']['rel_bias_pct']:+7.1f}% | "
            f"{row['iv_4nm']['rel_bias_pct']:+7.1f}%"
        )

    print("\n=== Online 20-Mode OG Drop (g=0.40) & Surge (g=1.38) Summary ===")
    for phase in ["drop_4p5_6p8s", "surge_10p4_12s"]:
        print(f"  [{phase}]")
        for k, v in res["online_plateau_summary"][phase].items():
            print(
                f"    {k:8s}: g_est={v['mean_g_est']:.3f} (WFSfact={v['mean_wfsfact']:.2f}) | "
                f"sky WFE={v['sky_wfe_nm']:.1f} nm | PSOL_leak={v['psol_leak']:+.3f} | rho(d)={v['rho_d_vw']:+.3f}"
            )


if __name__ == "__main__":
    main()
