# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Analysis, Monte Carlo null calibration, 4-regime benchmark, and live-sim loader for modalwhite_report."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


LIVE_SIM_SLUGS: tuple[tuple[str, str], ...] = (
    ("ao3k_scexao_2stage_fourier_rnull_mopt", "DEFAULT (mV=9, Cal-FFT-GN + MOPT)"),
    ("default-bright", "DEFAULT-BRIGHT (mV=6)"),
    ("default-slow", "DEFAULT-SLOW (mV=9, 0.05× wind)"),
    ("default-bright-slow", "DEFAULT-BRIGHT-SLOW (mV=6, 0.05× wind)"),
)

EIGHT_RUN_ORDER: tuple[tuple[str, str, str], ...] = (
    ("ao3k_scexao_lowfs_open", "lowfs_open", "Integrator (LLOWFS open)"),
    ("ao3k_scexao_lowfs_closed", "lowfs_closed", "Integrator (LLOWFS closed)"),
    ("ao3k_scexao_calib2wfs1dm", "calib2wfs1dm", "Diagonal AR(8)"),
    ("ao3k_scexao_tlm20s_ar16", "tlm20s_ar16", "Diagonal AR(16), 20 s"),
    ("ao3k_scexao_predictive_eof128_p8", "eof128_p8", "Block-EOF (B=128, P=8)"),
    ("ao3k_scexao_predictive_eof64_p8", "eof64_p8", "Block-EOF (B=64, P=8)"),
    ("ao3k_scexao_stg2unmod_eof128_p8", "stg2unmod_eof128_p8", "Unmod PyWFS EOF (128,8)"),
    ("ao3k_scexao_stg2unmod_mh8_eof128_p32", "stg2unmod_mh8_p32", "Unmod MH8 EOF (128,32)"),
)


def compute_acf_biased(x: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-mode variance and biased sample ACF rho(0..max_lag) matching modalwhite.c."""
    n, _m = x.shape
    xm = x - np.mean(x, axis=0, keepdims=True)
    nfft = 1 << int(math.ceil(math.log2(n + max_lag + 1)))
    fx = np.fft.rfft(xm, n=nfft, axis=0)
    ac = np.fft.irfft(fx.real**2 + fx.imag**2, n=nfft, axis=0)[: max_lag + 1] / float(n)
    var = np.maximum(ac[0].copy(), 0.0)
    rho = np.zeros_like(ac)
    valid = var > 1e-24
    rho[:, valid] = ac[:, valid] / var[None, valid]
    return var, rho


def compute_xcf_biased(w: np.ndarray, u: np.ndarray, max_lag: int) -> np.ndarray:
    """Biased WFS-DM cross-correlation r_wu(k) = Cov(w[t], u[t-k]) / (std_w * std_u)."""
    n, _m = w.shape
    wm = w - np.mean(w, axis=0, keepdims=True)
    um = u - np.mean(u, axis=0, keepdims=True)
    vw = np.mean(wm**2, axis=0)
    vu = np.mean(um**2, axis=0)
    denom = np.sqrt(np.maximum(vw * vu, 0.0))
    nfft = 1 << int(math.ceil(math.log2(n + max_lag + 1)))
    fw = np.fft.rfft(wm, n=nfft, axis=0)
    fu = np.fft.rfft(um, n=nfft, axis=0)
    cc = np.fft.irfft(fw * np.conj(fu), n=nfft, axis=0)[: max_lag + 1] / float(n)
    r = np.zeros_like(cc)
    valid = denom > 1e-24
    r[:, valid] = cc[:, valid] / denom[None, valid]
    return r


def bartlett_q_tilde(
    rho: np.ndarray, n: int, d: int, k_start: int, k_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Bartlett-corrected Ljung-Box Q_tilde_m (modalwhite.c lines 671-686)."""
    v_m = 1.0 + 2.0 * np.sum(rho[1:d] ** 2, axis=0)
    ks = np.arange(k_start, k_start + k_count, dtype=np.float64)
    lbw = (float(n) * float(n + 2)) / (float(n) - ks)
    q_raw = np.sum(lbw[:, None] * (rho[k_start : k_start + k_count] ** 2), axis=0)
    q_tilde = q_raw / (float(k_count) * np.maximum(v_m, 1e-12))
    return v_m, q_tilde


def bartlett_q_naive(rho: np.ndarray, n: int, k_start: int, k_count: int) -> np.ndarray:
    """Uncorrected white-noise Ljung-Box Q / K."""
    ks = np.arange(k_start, k_start + k_count, dtype=np.float64)
    lbw = (float(n) * float(n + 2)) / (float(n) - ks)
    return np.sum(lbw[:, None] * (rho[k_start : k_start + k_count] ** 2), axis=0) / float(k_count)


def bartlett_q_xmode(
    x_tgt: np.ndarray,
    x_src: np.ndarray,
    rho_tgt: np.ndarray,
    rho_src: np.ndarray,
    d: int,
    k_start: int,
    k_count: int,
    exclude_diag: bool = True,
) -> float:
    """Exact parameter-free Isserlis/Bartlett Q_xmode (modalwhite.c lines 325-409)."""
    n, bt = x_tgt.shape
    bs = x_src.shape[1]
    zt = x_tgt - np.mean(x_tgt, axis=0, keepdims=True)
    zs = x_src - np.mean(x_src, axis=0, keepdims=True)
    st = np.sqrt(np.maximum(np.mean(zt**2, axis=0), 1e-24))
    ss = np.sqrt(np.maximum(np.mean(zs**2, axis=0), 1e-24))
    zt /= st[None, :]
    zs /= ss[None, :]

    v_ij = np.maximum(1.0 + 2.0 * (rho_tgt[1:d].T @ rho_src[1:d]), 0.25)
    mask = np.ones((bt, bs), dtype=bool)
    if exclude_diag and bt == bs:
        np.fill_diagonal(mask, False)

    q_lags = []
    for k in range(k_start, k_start + k_count):
        ck = (zt[k:].T @ zs[:-k]) / float(n)
        lbw = (float(n) * float(n + 2)) / float(n - k)
        q_lags.append(float(np.mean((lbw * (ck**2) / v_ij)[mask])))
    return float(np.mean(q_lags))


def bartlett_q_wu(
    r_wu: np.ndarray, rho_w: np.ndarray, rho_u: np.ndarray, n: int, d: int, k_start: int, k_count: int
) -> np.ndarray:
    """Exact WFS-DM cross-correlation Q_wu (modalwhite.c lines 771-786)."""
    v_wu = np.maximum(1.0 + 2.0 * np.sum(rho_w[1:d] * rho_u[1:d], axis=0), 0.25)
    ks = np.arange(k_start, k_start + k_count, dtype=np.float64)
    wk = float(n) / (float(n) - ks)
    q_wu = np.sum(wk[:, None] * float(n) * (r_wu[k_start : k_start + k_count] ** 2), axis=0)
    return q_wu / (float(k_count) * v_wu)


def _solve_diag_ar_fold(
    y_tr: np.ndarray,
    x_tr: np.ndarray,
    y_te: np.ndarray,
    x_te: np.ndarray,
    d: int,
    p_order: int,
    lam_rel: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological split-half ridge fold matching mwhite_oos_fold (modalwhite.c lines 183-293)."""
    n_tr, m = y_tr.shape
    n_te = y_te.shape[0]
    t0 = d + p_order - 1
    ytr = y_tr[t0:] - np.mean(y_tr[t0:], axis=0, keepdims=True)
    yte = y_te[t0:] - np.mean(y_te[t0:], axis=0, keepdims=True)
    xtr_m = x_tr - np.mean(x_tr, axis=0, keepdims=True)
    xte_m = x_te - np.mean(x_te, axis=0, keepdims=True)

    Xtr = np.empty((m, n_tr - t0, p_order), dtype=np.float64)
    Xte = np.empty((m, n_te - t0, p_order), dtype=np.float64)
    for k in range(p_order):
        lag = d + k
        Xtr[:, :, k] = xtr_m[t0 - lag : n_tr - lag].T
        Xte[:, :, k] = xte_m[t0 - lag : n_te - lag].T

    G = np.einsum("mni,mnj->mij", Xtr, Xtr)
    R = np.einsum("mni,nm->mi", Xtr, ytr)
    tr = np.trace(G, axis1=1, axis2=2) / float(p_order)
    eye = np.eye(p_order, dtype=np.float64)[None, :, :]
    A = G + (lam_rel * np.maximum(tr, 1e-24))[:, None, None] * eye
    W = np.linalg.solve(A, R[:, :, None])[:, :, 0]
    pred = np.einsum("mni,mi->nm", Xte, W)
    resid = yte - pred
    return np.mean(yte**2, axis=0), np.mean(resid**2, axis=0)


def oos_split_half_diag(
    target: np.ndarray,
    predictor: np.ndarray,
    d: int,
    p_order: int = 8,
    lam_rel: float = 0.01,
) -> dict[str, Any]:
    """2-fold chronological split-half OOS PRF_m and Delta WFE_recov [nm]."""
    n = min(len(target), len(predictor))
    mid = n // 2
    vy1, ve1 = _solve_diag_ar_fold(
        target[:mid], predictor[:mid], target[mid:n], predictor[mid:n], d, p_order, lam_rel
    )
    vy2, ve2 = _solve_diag_ar_fold(
        target[mid:n], predictor[mid:n], target[:mid], predictor[:mid], d, p_order, lam_rel
    )
    vy = 0.5 * (vy1 + vy2)
    ve = 0.5 * (ve1 + ve2)
    prf = np.where(vy > 1e-24, 1.0 - ve / np.maximum(vy, 1e-24), 0.0)
    recov_v = np.maximum(prf, 0.0) * vy
    net_pct = float(100.0 * (np.sum(vy) - np.sum(ve)) / max(np.sum(vy), 1e-30))
    return {
        "vy": vy,
        "ve": ve,
        "prf_m": prf,
        "wfs_rms": float(np.sqrt(np.sum(vy))),
        "recov_wfe": float(np.sqrt(np.sum(recov_v))),
        "recov_pct": float(100.0 * np.sum(recov_v) / max(np.sum(vy), 1e-30)),
        "net_pct": net_pct,
    }


def insample_diag_ar(target: np.ndarray, d: int, p_order: int, lam_rel: float = 0.01) -> float:
    """In-sample variance reduction [%] for comparison against 2-fold OOS."""
    vy, ve = _solve_diag_ar_fold(target, target, target, target, d, p_order, lam_rel)
    return float(100.0 * (np.sum(vy) - np.sum(ve)) / max(np.sum(vy), 1e-30))


def simulate_coupled_turbulence(
    n_frames: int = 6400,
    n_modes: int = 32,
    noise_nm: float = 6.0,
    seed: int = 2705,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate Kolmogorov-weighted cosine/sine frozen-flow pairs + boiling turbulence [nm]."""
    rng = np.random.default_rng(seed)
    n_pairs = n_modes // 2
    phi = np.zeros((n_frames, n_modes), dtype=np.float64)
    for p in range(n_pairs):
        freq_hz = 6.0 + 2.2 * p
        omega = 2.0 * np.pi * freq_hz / 1000.0
        r_pole = 0.9965 - 0.0003 * min(p, 20)
        amp_std = 65.0 * ((p + 1) ** (-11.0 / 12.0))
        sig_in = amp_std * math.sqrt(max(1e-8, 1.0 - r_pole**2))
        c, s = 0.0, 0.0
        rot_c, rot_s = r_pole * math.cos(omega), r_pole * math.sin(omega)
        burn = 300
        innov_c = rng.normal(0.0, sig_in, size=n_frames + burn)
        innov_s = rng.normal(0.0, sig_in, size=n_frames + burn)
        for t in range(n_frames + burn):
            cn = rot_c * c - rot_s * s + innov_c[t]
            sn = rot_s * c + rot_c * s + innov_s[t]
            c, s = cn, sn
            if t >= burn:
                phi[t - burn, 2 * p] = c
                phi[t - burn, 2 * p + 1] = s
    eta = rng.normal(0.0, noise_nm / math.sqrt(n_modes), size=(n_frames, n_modes))
    return phi, eta


def run_closed_loop_regime(
    phi: np.ndarray,
    eta: np.ndarray,
    gamma_og: float = 1.0,
    tau_true: float = 2.4,
    tau_hat: float = 2.4,
    zpo_ramp_nm_per_s: float = 0.0,
    zpo_nmodes: int = 6,
    p_ctrl: int = 8,
    n_train: int = 3600,
    fs_hz: float = 1000.0,
) -> dict[str, Any]:
    """Train nominal Block-EOF on OL, then run closed-loop AO with OG mismatch or ZPO ramp."""
    n_tot, m = phi.shape
    lat_i = int(math.floor(tau_hat))
    lat_a = tau_hat - lat_i
    t0 = p_ctrl - 1
    t1 = n_train - lat_i - 1
    x_tr = phi[:n_train] + eta[:n_train]
    dim = p_ctrl * m
    X_tr = np.empty((t1 - t0, dim), dtype=np.float64)
    for k in range(p_ctrl):
        X_tr[:, k * m : (k + 1) * m] = x_tr[t0 - k : t1 - k]
    Y_tr = (1.0 - lat_a) * x_tr[t0 + lat_i : t1 + lat_i] + lat_a * x_tr[
        t0 + lat_i + 1 : t1 + lat_i + 1
    ]
    G = X_tr.T @ X_tr
    R = X_tr.T @ Y_tr
    tr = float(np.trace(G)) / float(dim)
    lam = 1e-4
    W_zoh = np.zeros((dim, m), dtype=np.float64)
    W_zoh[:m, :] = np.eye(m)
    W_eof = np.linalg.solve(G + lam * tr * np.eye(dim), R + lam * tr * W_zoh)
    f_lags = [W_eof[k * m : (k + 1) * m, :].T for k in range(p_ctrl)]

    lt_i = int(math.floor(tau_true))
    lt_a = tau_true - lt_i
    n_sim = n_tot - n_train
    phi_s = phi[n_train:]
    eta_s = eta[n_train:]
    u_hist = np.zeros((n_sim, m), dtype=np.float64)
    ol_hat = np.zeros((n_sim, m), dtype=np.float64)
    w_obs = np.zeros((n_sim, m), dtype=np.float64)

    t_start = max(p_ctrl + 2, lt_i + 2, lat_i + 2)
    zpo_per_fr = zpo_ramp_nm_per_s / fs_hz
    burn = 400
    for t in range(t_start, n_sim):
        u_del_true = (1.0 - lt_a) * u_hist[t - lt_i] + lt_a * u_hist[t - lt_i - 1]
        zpo_t = np.zeros(m, dtype=np.float64)
        if zpo_per_fr != 0.0 and t >= burn + 1000:
            dt_ramp = float(t - (burn + 1000))
            amp = zpo_per_fr * dt_ramp * (1.0 + 0.0025 * dt_ramp)
            signs = np.array([1.0 if (i % 2 == 0) else -0.8 for i in range(zpo_nmodes)])
            zpo_t[:zpo_nmodes] = amp * signs
        e_t = phi_s[t] + zpo_t + u_del_true
        w_t = gamma_og * e_t + eta_s[t]
        w_obs[t] = w_t
        u_del_hat = (1.0 - lat_a) * u_hist[t - lat_i] + lat_a * u_hist[t - lat_i - 1]
        ol_hat[t] = w_t - u_del_hat
        pred = np.zeros(m, dtype=np.float64)
        for k in range(p_ctrl):
            pred += f_lags[k] @ ol_hat[t - k]
        u_hist[t] = -pred

    n_win = min(2048, n_sim - burn)
    W_win = w_obs[burn : burn + n_win]
    U_win = u_hist[burn : burn + n_win]

    d = max(1, int(math.ceil(tau_hat - 1e-4)))
    K = 16
    var_w, rho_w = compute_acf_biased(W_win, max_lag=32)
    _, rho_u = compute_acf_biased(U_win, max_lag=32)
    r_wu = compute_xcf_biased(W_win, U_win, max_lag=32)
    _, q_mode = bartlett_q_tilde(rho_w, n=n_win, d=d, k_start=d, k_count=K)
    _, q_bey = bartlett_q_tilde(rho_w, n=n_win, d=d, k_start=int(tau_hat) + p_ctrl, k_count=8)
    q_wu = bartlett_q_wu(r_wu, rho_w, rho_u, n=n_win, d=d, k_start=d, k_count=K)
    q_xmode = bartlett_q_xmode(W_win, W_win, rho_w, rho_w, d=d, k_start=d, k_count=8, exclude_diag=True)
    oos = oos_split_half_diag(W_win, W_win, d=d, p_order=8, lam_rel=0.01)
    oos_wu = oos_split_half_diag(W_win, U_win, d=d, p_order=8, lam_rel=0.01)

    lo = min(20, m)
    w_all = var_w / max(float(np.sum(var_w)), 1e-24)
    w_lo = var_w[:lo] / max(float(np.sum(var_w[:lo])), 1e-24)
    rho_vw = [float(np.sum(w_all * rho_w[k])) for k in range(1, 13)]
    rho_rms = [float(np.sqrt(np.sum(w_all * (rho_w[k] ** 2)))) for k in range(1, 13)]
    rwu_vw_lo = [float(np.sum(w_lo * r_wu[k, :lo])) for k in range(0, 13)]

    q_vw_b0 = float(np.sum(w_all * q_mode))
    q_beyond_b0 = float(np.sum(w_all * q_bey))
    q_lo20 = float(np.sum(w_lo * q_mode[:lo]))
    rho_d_b0 = rho_vw[d - 1]
    sabs_dm1 = float(np.sum(var_w * np.abs(rho_w[d - 1])))
    sabs_d = float(np.sum(var_w * np.abs(rho_w[d])))
    cliff_b0 = sabs_dm1 / max(sabs_d, 1e-12)
    rwu_d_lo20 = rwu_vw_lo[d]
    q_wu_lo20 = float(np.sum(w_lo * q_wu[:lo]))

    flags = 0
    if q_vw_b0 > 10.0 and rho_d_b0 > 0.08:
        flags |= 0x1
    if rho_d_b0 < -0.08:
        flags |= 0x2
    if q_xmode > 2.5:
        flags |= 0x4
    if q_wu_lo20 > 6.0 and abs(rwu_d_lo20) > 0.15:
        flags |= 0x8

    return {
        "wfs_rms_nm": float(np.sqrt(np.sum(var_w))),
        "dm_rms_nm": float(np.sqrt(np.sum(np.var(U_win, axis=0)))),
        "recov_wfe_nm": float(oos["recov_wfe"]),
        "recov_pct": float(oos["recov_pct"]),
        "wu_recov_wfe_nm": float(oos_wu["recov_wfe"]),
        "q_vw_b0": q_vw_b0,
        "q_lo20": q_lo20,
        "q_beyond_b0": q_beyond_b0,
        "q_xmode": q_xmode,
        "rho_d_b0": rho_d_b0,
        "cliff_b0": cliff_b0,
        "rwu_d_lo20": rwu_d_lo20,
        "q_wu_lo20": q_wu_lo20,
        "alert_flags": flags,
        "rho_vw_1_12": rho_vw,
        "rho_rms_1_12": rho_rms,
        "rwu_vw_lo_0_12": rwu_vw_lo,
    }


def run_monte_carlo_null_and_roc() -> dict[str, Any]:
    """Monte Carlo calibration of Bartlett Q_tilde, naive Ljung-Box, Isserlis Q_xmode & ROC."""
    rng = np.random.default_rng(2702)
    n, d, K, a = 5000, 3, 16, 0.98
    m_mc = 1200
    L = np.eye(32) + 0.5 * rng.normal(0.0, 1.0 / math.sqrt(32), size=(32, 32))

    e_raw = rng.normal(0.0, 1.0, size=(n + 4, m_mc))
    w_ma2 = e_raw[2 : n + 2] + a * e_raw[1 : n + 1] + (a**2) * e_raw[0:n]
    _, rho_mc = compute_acf_biased(w_ma2, d + K)
    _, q_bart = bartlett_q_tilde(rho_mc, n=n, d=d, k_start=d, k_count=K)
    q_naive = bartlett_q_naive(rho_mc, n=n, k_start=d, k_count=K)

    qx_samples = []
    for _ in range(120):
        er = rng.normal(0.0, 1.0, size=(n + 4, 32)) @ L.T
        wm = er[2 : n + 2] + a * er[1 : n + 1] + (a**2) * er[0:n]
        _, rm = compute_acf_biased(wm, d + 8)
        qx_samples.append(bartlett_q_xmode(wm, wm, rm, rm, d=d, k_start=d, k_count=8, exclude_diag=True))

    q3sig = 1.0 + 3.0 * math.sqrt(2.0 / K)

    def eval_roc(n_win: int, mismatch_c: float, trials: int = 800) -> dict[str, Any]:
        en = rng.normal(0.0, 1.0, size=(n_win + 4, trials))
        wn0 = en[2 : n_win + 2] + a * en[1 : n_win + 1] + (a**2) * en[0:n_win]
        _, r0 = compute_acf_biased(wn0, d + K)
        _, q0 = bartlett_q_tilde(r0, n=n_win, d=d, k_start=d, k_count=K)
        ea = rng.normal(0.0, 1.0, size=(n_win + 6, trials))
        wa = (
            ea[4 : n_win + 4]
            + a * ea[3 : n_win + 3]
            + (a**2) * ea[2 : n_win + 2]
            + mismatch_c * ea[1 : n_win + 1]
            + (0.7 * mismatch_c) * ea[0:n_win]
        )
        _, r1 = compute_acf_biased(wa, d + K)
        _, q1 = bartlett_q_tilde(r1, n=n_win, d=d, k_start=d, k_count=K)
        thresh = np.concatenate([[0.0], np.sort(np.unique(np.concatenate([q0, q1]))), [1e9]])
        fpr = np.array([np.mean(q0 > th) for th in thresh])
        tpr = np.array([np.mean(q1 > th) for th in thresh])
        auc = float(-np.trapezoid(tpr, fpr))
        return {"n_win": n_win, "c": mismatch_c, "fpr": fpr, "tpr": tpr, "auc": auc}

    roc_curves = [
        eval_roc(500, 0.14),
        eval_roc(1000, 0.14),
        eval_roc(2048, 0.14),
        eval_roc(5000, 0.14),
        eval_roc(2048, 0.22),
    ]

    return {
        "n": n,
        "d": d,
        "K": K,
        "q_bart": q_bart,
        "q_naive": q_naive,
        "q_bart_mean": float(np.mean(q_bart)),
        "q_naive_mean": float(np.mean(q_naive)),
        "q_xmode_mean": float(np.mean(qx_samples)),
        "q3sig": q3sig,
        "bart_fpr_3sig_pct": float(100.0 * np.mean(q_bart > q3sig)),
        "naive_fpr_3sig_pct": float(100.0 * np.mean(q_naive > q3sig)),
        "roc_curves": roc_curves,
    }


def run_insample_vs_oos_order_sweep() -> dict[str, Any]:
    """Compare in-sample R^2 vs 2-fold chronological OOS variance reduction across P_recov."""
    phi, eta = simulate_coupled_turbulence(n_frames=3200, n_modes=32, noise_nm=18.0, seed=2703)
    m = phi.shape[1]
    u = np.zeros((3200, m), dtype=np.float64)
    w_res = np.zeros((2048, m), dtype=np.float64)
    for t in range(4, 3200):
        e_t = phi[t] + 0.6 * u[t - 2] + 0.4 * u[t - 3]
        w_t = 0.72 * e_t + eta[t]
        ol_t = w_t - (0.6 * u[t - 2] + 0.4 * u[t - 3])
        u[t] = -0.82 * ol_t
        if t >= 1152:
            w_res[t - 1152] = w_t

    orders = [2, 4, 8, 12, 16, 24, 32, 48]
    ins_n384, oos_n384, ins_n2k, oos_n2k = [], [], [], []
    for p in orders:
        ins_n384.append(insample_diag_ar(w_res[:384], d=3, p_order=p, lam_rel=1e-4))
        oos_n384.append(oos_split_half_diag(w_res[:384], w_res[:384], d=3, p_order=p, lam_rel=1e-4)["net_pct"])
        ins_n2k.append(insample_diag_ar(w_res, d=3, p_order=p, lam_rel=1e-4))
        oos_n2k.append(oos_split_half_diag(w_res, w_res, d=3, p_order=p, lam_rel=1e-4)["net_pct"])
    return {
        "orders": orders,
        "ins_n384": ins_n384,
        "oos_n384": oos_n384,
        "ins_n2k": ins_n2k,
        "oos_n2k": oos_n2k,
    }


def load_live_simulations(work_root: Path) -> list[dict[str, Any]]:
    """Load live cacao-fpsexec-modalwhite outputs from the published AO3k+SCExAO simulation runs."""
    records: list[dict[str, Any]] = []
    for slug, label in LIVE_SIM_SLUGS:
        sim_dir = work_root / slug
        mw_p = sim_dir / "modalwhite_stats.json"
        if not mw_p.is_file():
            continue
        mw = json.loads(mw_p.read_text(encoding="utf-8"))
        stages = mw.get("stages") if isinstance(mw, dict) else None
        if not isinstance(stages, dict) or not stages:
            continue
        m_p = sim_dir / "ao3k_scexao_metrics.json"
        meta = json.loads(m_p.read_text(encoding="utf-8")) if m_p.is_file() else {}
        pc = meta.get("predictive_control") if isinstance(meta, dict) else {}
        psf = meta.get("psf_metrics") if isinstance(meta, dict) else {}
        records.append(
            {
                "slug": slug,
                "label": label,
                "stages": stages,
                "pf_blocksize": int((pc or {}).get("pf_blocksize") or 32),
                "pf_order": int((pc or {}).get("pf_order") or 24),
                "h_strehl_pct": float((((psf or {}).get("nir") or {}).get("final") or {}).get("strehl_peak", 0.0) or 0.0) * 100.0,
                "vis_strehl_pct": float((((psf or {}).get("vis") or {}).get("final") or {}).get("strehl_peak", 0.0) or 0.0) * 100.0,
            }
        )
    return records


def run_full_analysis(repo_root: Path, work_root: Path) -> dict[str, Any]:
    """Run all deterministic numerical benchmarks and load empirical + live telemetry audits."""
    whiteness_json = repo_root / "algo" / "whiteness" / "whiteness_results.json"
    if not whiteness_json.is_file():
        raise FileNotFoundError(f"Missing Phase 0b empirical whiteness audit: {whiteness_json}")
    emp = json.loads(whiteness_json.read_text(encoding="utf-8"))

    mc = run_monte_carlo_null_and_roc()
    order_sweep = run_insample_vs_oos_order_sweep()

    phi4, eta4 = simulate_coupled_turbulence(n_frames=6400, n_modes=32, noise_nm=6.0, seed=2705)
    regimes_4 = {
        "well_tuned": {
            "label": "A. Well-Tuned (OG=1.0×)",
            **run_closed_loop_regime(phi4, eta4, gamma_og=1.00),
        },
        "under_gain": {
            "label": "B. Under-Gain (OG=0.6×)",
            **run_closed_loop_regime(phi4, eta4, gamma_og=0.60),
        },
        "ringing": {
            "label": "C. Over-Gain / Ringing (OG=1.6×)",
            **run_closed_loop_regime(phi4, eta4, gamma_og=1.60),
        },
        "zpo_ramp": {
            "label": "D. Static ZPO Ramp (65 nm/s)",
            **run_closed_loop_regime(phi4, eta4, gamma_og=1.00, zpo_ramp_nm_per_s=65.0),
        },
    }

    phi_sw, eta_sw = simulate_coupled_turbulence(n_frames=6400, n_modes=32, noise_nm=6.0, seed=2704)
    gammas = [0.45, 0.60, 0.75, 0.90, 1.00, 1.15, 1.30, 1.45, 1.60]
    og_sweep = [{"gamma_og": g, **run_closed_loop_regime(phi_sw, eta_sw, gamma_og=g)} for g in gammas]

    live_sims = load_live_simulations(work_root)

    return {
        "empirical": emp,
        "mc_null": mc,
        "order_sweep": order_sweep,
        "regimes_4": regimes_4,
        "og_sweep": og_sweep,
        "live_sims": live_sims,
    }
