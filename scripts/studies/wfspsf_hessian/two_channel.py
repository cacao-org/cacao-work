#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Two-Channel (Real + Imaginary) WFS-to-PSF Solver (`2K + 1` parameters per pixel).

Models each focal-plane pixel `u` as the incoherent sum of two squared affine channels driven
by the WFS PCA modal vector `a(t) ∈ R^K`:

    E_R(u, t) = A_0(u) + e_R(u)^T a(t)
    E_I(u, t) = e_I(u)^T a(t)
    I(u, t)   = E_R(u, t)^2 + E_I(u, t)^2

Learned independently per pixel in two stages:
  1. Closed-form Stein second-moment spectral initialization (`Eqs. L1-L3`), breaking the
     `e_I = 0` saddle point without inverting any `K^2 x K^2` system.
  2. Batched Levenberg-Marquardt nonlinear least-squares refinement (`Eqs. L4-L6`) using the
     exact analytical Jacobian `J_t = 2 [E_R, E_R * a_t^T, E_I * a_t^T]`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import ctypes
import ctypes.util
import os

import numpy as np
import scipy.linalg as sla


def _limit_blas_threads() -> None:
    """Force single-threaded BLAS inside forked worker processes to prevent contention."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    for lib_name in ("libopenblas.so.0", "libopenblas.so", "libmkl_rt.so"):
        try:
            lib = ctypes.CDLL(lib_name)
            if hasattr(lib, "openblas_set_num_threads"):
                lib.openblas_set_num_threads(1)
                return
            if hasattr(lib, "MKL_Set_Num_Threads"):
                lib.MKL_Set_Num_Threads(1)
                return
        except OSError:
            continue


def _fit_pixel_chunk(
    args: tuple[np.ndarray, np.ndarray, np.ndarray, float, int],
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    np.ndarray,
]:
    """Fit a contiguous chunk of pixels with Stage 1 (Spectral) + Stage 2 (LM)."""
    _limit_blas_threads()
    a64, y_chunk, g_aa_inv, ridge, max_iter = args
    n_t, k_dim = a64.shape
    n_b = y_chunk.shape[1]
    inv_t = 1.0 / float(n_t)
    p_dim = 2 * k_dim + 1

    a0_init = np.zeros(n_b, dtype=np.float64)
    er_init = np.zeros((k_dim, n_b), dtype=np.float64)
    ei_init = np.zeros((k_dim, n_b), dtype=np.float64)

    a0_out = np.zeros(n_b, dtype=np.float64)
    er_out = np.zeros((k_dim, n_b), dtype=np.float64)
    ei_out = np.zeros((k_dim, n_b), dtype=np.float64)
    n_iters = np.zeros(n_b, dtype=np.int32)

    y_mean = y_chunk.mean(axis=0)
    y_c = y_chunk - y_mean[None, :]
    g_mat = g_aa_inv @ ((a64.T @ y_c) * inv_t)  # [K, B]

    reg_vec = np.ones(p_dim, dtype=np.float64)
    reg_vec[0] = 0.0
    a32 = np.ascontiguousarray(a64, dtype=np.float32)
    a32_t = np.ascontiguousarray(a32.T)
    use_f32_gram = n_t >= 2000
    j_buf64 = np.empty((n_t, p_dim), dtype=np.float64)
    j_buf32 = np.empty((n_t, p_dim), dtype=np.float32) if use_f32_gram else None

    for b in range(n_b):
        y = y_chunk[:, b]
        yc = y_c[:, b]
        yb = float(y_mean[b])
        g = g_mat[:, b]
        lam_eff = ridge * max(yb, 1e-12)

        # ---- Stage 1: Stein second-moment spectral initialization ----
        m_mat = ((a32_t * yc.astype(np.float32)[None, :]) @ a32).astype(np.float64) * (0.5 * inv_t)
        m_mat = 0.5 * (m_mat + m_mat.T)
        vals, vecs = sla.eigh(m_mat, subset_by_index=[k_dim - 2, k_dim - 1])
        lam1 = max(float(vals[1]), 0.0)
        lam2 = max(float(vals[0]), 0.0)
        v1 = vecs[:, 1]
        v2 = vecs[:, 0]

        g_norm2 = float(g @ g)
        a0_sq_est = max(yb - (lam1 + lam2), 0.0)

        if g_norm2 > 1e-10 * yb * yb and yb > 0.0:
            if a0_sq_est > 1e-8 * yb and (a0_sq_est + g_norm2 / (4.0 * a0_sq_est) <= 1.25 * yb):
                a0 = float(np.sqrt(a0_sq_est))
            else:
                disc = max(yb * yb - g_norm2, 0.0)
                a0 = float(np.sqrt(max(0.5 * (yb + np.sqrt(disc)), 1e-10 * yb)))
            e_r = g / (2.0 * a0)
            m_perp = m_mat - np.outer(e_r, e_r)
            m_perp = 0.5 * (m_perp + m_perp.T)
            vp_val, vp_vec = sla.eigh(m_perp, subset_by_index=[k_dim - 1, k_dim - 1])
            lam_p = float(vp_val[0])
            vp = vp_vec[:, 0]
            if lam_p > 0.0:
                e_i = np.sqrt(lam_p) * vp
            else:
                e_i = (1e-3 * np.sqrt(max(yb, 1e-12))) * vp
        else:
            a0 = float(np.sqrt(a0_sq_est))
            e_r = np.sqrt(max(lam1, 1e-8 * max(yb, 1e-12))) * v1
            e_i = np.sqrt(max(lam2, 1e-8 * max(yb, 1e-12))) * v2

        a0_init[b] = a0
        er_init[:, b] = e_r
        ei_init[:, b] = e_i

        # ---- Stage 2: Levenberg-Marquardt nonlinear least-squares refinement ----
        theta = np.empty(p_dim, dtype=np.float64)
        theta[0] = a0
        theta[1 : k_dim + 1] = e_r
        theta[k_dim + 1 :] = e_i

        er_t = a0 + a64 @ e_r
        ei_t = a64 @ e_i
        res = er_t * er_t + ei_t * ei_t - y
        cost = 0.5 * inv_t * float(res @ res) + 0.5 * lam_eff * float(e_r @ e_r + e_i @ e_i)
        mu = 1e-3
        it_done = 0

        for it in range(max_iter):
            it_done = it + 1
            if use_f32_gram and j_buf32 is not None:
                er2 = (2.0 * er_t).astype(np.float32)
                ei2 = (2.0 * ei_t).astype(np.float32)
                j_buf32[:, 0] = er2
                j_buf32[:, 1 : k_dim + 1] = er2[:, None] * a32
                j_buf32[:, k_dim + 1 :] = ei2[:, None] * a32
                grad = (j_buf32.T @ res.astype(np.float32)).astype(np.float64) * inv_t
                h_gn = (j_buf32.T @ j_buf32).astype(np.float64) * inv_t
            else:
                er2_64 = 2.0 * er_t
                ei2_64 = 2.0 * ei_t
                j_buf64[:, 0] = er2_64
                j_buf64[:, 1 : k_dim + 1] = er2_64[:, None] * a64
                j_buf64[:, k_dim + 1 :] = ei2_64[:, None] * a64
                grad = (j_buf64.T @ res) * inv_t
                h_gn = (j_buf64.T @ j_buf64) * inv_t

            grad += lam_eff * (reg_vec * theta)
            h_gn.flat[:: p_dim + 1] += lam_eff * reg_vec
            diag_h = np.maximum(np.diag(h_gn), 1e-12 * max(yb, 1e-12))

            accepted = False
            rel_drop = 0.0
            for _ in range(8):
                h_d = h_gn.copy()
                h_d.flat[:: p_dim + 1] += mu * diag_h + 1e-12 * max(yb, 1e-12)
                try:
                    c_fac, low = sla.cho_factor(h_d, lower=True, check_finite=False)
                    step = sla.cho_solve((c_fac, low), -grad, check_finite=False)
                except sla.LinAlgError:
                    mu *= 10.0
                    continue

                th_new = theta + step
                if th_new[0] < 0.0:
                    th_new[0] = -th_new[0]
                    th_new[1 : k_dim + 1] = -th_new[1 : k_dim + 1]
                er_new = th_new[0] + a64 @ th_new[1 : k_dim + 1]
                ei_new = a64 @ th_new[k_dim + 1 :]
                res_new = er_new * er_new + ei_new * ei_new - y
                cost_new = 0.5 * inv_t * float(res_new @ res_new) + 0.5 * lam_eff * float(
                    th_new[1 : k_dim + 1] @ th_new[1 : k_dim + 1]
                    + th_new[k_dim + 1 :] @ th_new[k_dim + 1 :]
                )
                if cost_new < cost:
                    rel_drop = (cost - cost_new) / max(cost, 1e-24)
                    theta = th_new
                    er_t = er_new
                    ei_t = ei_new
                    res = res_new
                    cost = cost_new
                    mu = max(mu * 0.3, 1e-9)
                    accepted = True
                    break
                mu *= 5.0

            if not accepted or rel_drop < 1e-6:
                break

        a0_out[b] = theta[0]
        er_out[:, b] = theta[1 : k_dim + 1]
        ei_out[:, b] = theta[k_dim + 1 :]
        n_iters[b] = it_done

    return (a0_init, er_init, ei_init), (a0_out, er_out, ei_out), n_iters


def fit_two_channel(
    a_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    ridge: float = 1e-4,
    max_iter: int = 18,
    n_workers: int = 32,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    float,
]:
    """Fit `(A_0, e_R, e_I)` across all focal-plane pixels in parallel.

    Returns `(init_params, final_params, mean_lm_iters)` where each params tuple is
    `(a0 [N_px], e_r [K, N_px], e_i [K, N_px])`.
    """
    a64 = np.ascontiguousarray(a_tr, dtype=np.float64)
    y64 = np.ascontiguousarray(y_tr, dtype=np.float64)
    n_t, k_dim = a64.shape
    n_px = y64.shape[1]
    g_aa = (a64.T @ a64) / float(n_t) + 1e-6 * np.eye(k_dim)
    g_aa_inv = np.linalg.inv(g_aa)

    n_chunks = min(max(1, int(n_workers)), max(1, n_px // 24))
    splits = np.array_split(np.arange(n_px), n_chunks)
    tasks = [(a64, np.ascontiguousarray(y64[:, idx]), g_aa_inv, ridge, max_iter) for idx in splits]

    if n_chunks == 1:
        results = [_fit_pixel_chunk(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=n_chunks) as ex:
            results = list(ex.map(_fit_pixel_chunk, tasks))

    a0_0 = np.concatenate([r[0][0] for r in results])
    er_0 = np.concatenate([r[0][1] for r in results], axis=1)
    ei_0 = np.concatenate([r[0][2] for r in results], axis=1)
    a0_f = np.concatenate([r[1][0] for r in results])
    er_f = np.concatenate([r[1][1] for r in results], axis=1)
    ei_f = np.concatenate([r[1][2] for r in results], axis=1)
    iters = np.concatenate([r[2] for r in results])
    return (a0_0, er_0, ei_0), (a0_f, er_f, ei_f), float(iters.mean())


def predict_two_channel(
    a_te: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> np.ndarray:
    """Predict focal-plane intensities `I = (A_0 + e_R^T a)^2 + (e_I^T a)^2`."""
    a0, er, ei = params
    a64 = np.asarray(a_te, dtype=np.float64)
    er_t = a0[None, :] + a64 @ er
    ei_t = a64 @ ei
    return er_t * er_t + ei_t * ei_t


def two_channel_region_quad(
    params: tuple[np.ndarray, np.ndarray, np.ndarray],
    mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Sum `(c_Omega, g_Omega, H_Omega)` over region `Omega` for direct Eq. (7) passive control.

    Since `H_Omega = sum_{u in Omega} (e_R e_R^T + e_I e_I^T) >= 0`, `J_Omega(a)` is strictly
    convex and minimizing it is a direct linear least-squares solve.
    """
    a0, er, ei = params
    if mask is not None:
        a0 = a0[mask]
        er = er[:, mask]
        ei = ei[:, mask]
    c_om = float(a0 @ a0)
    g_om = 2.0 * (er @ a0)
    h_om = (er @ er.T) + (ei @ ei.T)
    h_om = 0.5 * (h_om + h_om.T)
    return c_om, g_om, h_om


def benchmark_realtime_inference(
    w_samples: np.ndarray,
    w_ref: np.ndarray,
    pca_basis: np.ndarray,
    pca_std: np.ndarray,
    params: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    n_bench: int = 1000,
) -> dict[str, float]:
    """Measure exact single-frame real-time CPU float32 inference latency end-to-end:
    raw WFS frame -> 1/sqrt(w_ref) whitening -> PCA projection -> Two-Channel PSF synthesis.
    """
    import time

    a0, er, ei = params
    k_dim = int(er.shape[0])
    n_wfs = int(w_ref.size)
    n_psf = int(a0.size)

    w_ref32 = np.ascontiguousarray(w_ref, dtype=np.float32)
    inv_sq32 = np.ascontiguousarray(
        1.0 / np.sqrt(np.maximum(w_ref.astype(np.float64), 1e-6)), dtype=np.float32
    )
    v_proj32 = np.ascontiguousarray(
        (pca_basis[:k_dim] / np.maximum(pca_std[:k_dim, None], 1e-12)).astype(np.float32)
    )  # [K, N_wfs]
    a0_32 = np.ascontiguousarray(a0, dtype=np.float32)
    er_32 = np.ascontiguousarray(er.T, dtype=np.float32)  # [N_psf, K]
    ei_32 = np.ascontiguousarray(ei.T, dtype=np.float32)  # [N_psf, K]

    n_av = min(len(w_samples), max(n_bench, 64))
    w32 = np.ascontiguousarray(w_samples[:n_av], dtype=np.float32)

    # Warmup BLAS & cache
    for j in range(min(30, n_av)):
        wt = (w32[j] - w_ref32) * inv_sq32
        a_v = v_proj32 @ wt
        er_v = a0_32 + er_32 @ a_v
        ei_v = ei_32 @ a_v
        _ = er_v * er_v + ei_v * ei_v

    t0 = time.perf_counter()
    for j in range(n_bench):
        wt = (w32[j % n_av] - w_ref32) * inv_sq32
        a_v = v_proj32 @ wt
        er_v = a0_32 + er_32 @ a_v
        ei_v = ei_32 @ a_v
        _ = er_v * er_v + ei_v * ei_v
    dt_frame = (time.perf_counter() - t0) / float(n_bench)
    mflops = (2.0 * n_wfs + 2.0 * k_dim * n_wfs + 4.0 * k_dim * n_psf + 4.0 * n_psf) / 1e6
    return {
        "k_modes": float(k_dim),
        "params_per_px": float(2 * k_dim + 1),
        "ms_per_frame": float(dt_frame * 1e3),
        "rate_hz": float(1.0 / max(dt_frame, 1e-9)),
        "mflops_per_frame": float(mflops),
    }
