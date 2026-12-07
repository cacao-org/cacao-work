#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""GRIC-Clustered Local Two-Channel (`2K + 1`) WFS-to-PSF Model.

Uses Olivier Guyon's native `libgric` (`gric-cluster/python/gric.py`, Geometric
Real-Time Image Clustering) in a compact low-dimensional physical WFS key space
`z(t) in R^d` (`d = 3..8`: variance-weighted low-order WFS modes and/or WFS
modal energy bands) to partition the nonlinear WFS->PSF manifold into `C` local
neighborhoods.

Each cluster `c` learns a localized Two-Channel model centered at its modal
mean `a_bar_c`:

    I_c(u, a) = [A_{0,c}(u) + e_{R,c}(u)^T (a - a_bar_c)]^2
              + [e_{I,c}(u)^T (a - a_bar_c)]^2

Key algorithmic design choices:
  1. Compact physical clustering key `z(t)` avoids high-dimensional distance
     concentration in `R^K` (`K = 80..280`).
  2. Exact complex-gauge shift of the global Two-Channel model to `a_bar_c`
     serves as a Level-0 prior for locally weighted Levenberg-Marquardt
     refinement (`Level-0 global + Level-1 per-cluster`), preventing sample
     starvation so localized clusters never underperform the global baseline.
  3. Multi-cluster inference blends **predicted intensities** `sum_c w_c I_c(u, a)`
     rather than raw `(A_{0,c}, e_{R,c}, e_{I,c})` parameters, because each
     cluster has its own per-pixel complex phase gauge and `+-e_{I,c}` sign
     symmetry. Intensity blending is strictly gauge-invariant and preserves
     `I >= 0` everywhere.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


def _load_gric_module():
    """Import native `gric` Python bindings from `/home/guyon/src/gric-cluster/python` if present."""
    candidates = [
        Path("/home/guyon/src/gric-cluster/python"),
        Path(__file__).resolve().parents[4] / "gric-cluster" / "python",
    ]
    for p in candidates:
        if (p / "gric.py").is_file() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        import gric  # type: ignore[import-not-found]

        return gric
    except Exception:
        return None


def gric_version() -> str:
    """Return loaded native `libgric` version string (or `'fallback'` if unavailable)."""
    mod = _load_gric_module()
    if mod is None:
        return "fallback"
    try:
        return str(mod.version())
    except Exception:
        return "unknown"


def build_gric_key(
    a_tr: np.ndarray,
    a_te: np.ndarray,
    pca_std: np.ndarray,
    *,
    n_low: int = 4,
    include_energy: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a compact physical WFS key `z(t) in R^d` for GRIC clustering.

    Parameters
    ----------
    a_tr, a_te : ndarray, shape `(N, K)`
        Standardized (`Cov(a) = I_K`) whitened WFS PCA modal vectors.
    pca_std : ndarray, shape `(>= K,)`
        PCA singular-value standard deviations (weights dominant optical modes).
    n_low : int
        Number of leading variance-weighted WFS PCA modes to include.
    include_energy : bool
        If True, append 3 standardized modal-energy band norms
        (`[||a_low||, ||a_mid||, ||a_tot||]`) capturing Strehl / optical-gain regimes.
    """
    k_dim = int(a_tr.shape[1])
    s0 = max(float(pca_std[0]), 1e-12)
    std_r = np.asarray(pca_std[:k_dim], dtype=np.float64) / s0

    cols_tr: list[np.ndarray] = []
    cols_te: list[np.ndarray] = []
    cfg: dict[str, Any] = {
        "n_low": int(n_low),
        "include_energy": bool(include_energy),
        "eig_w": std_r[:n_low].copy() if n_low > 0 else np.zeros(0, dtype=np.float64),
        "std_r": std_r.copy(),
        "e_stats": [],
    }
    if n_low > 0:
        ew = std_r[:n_low]
        cols_tr.append(a_tr[:, :n_low] * ew[None, :])
        cols_te.append(a_te[:, :n_low] * ew[None, :])
    if include_energy:
        b1 = min(10, k_dim)
        b2 = min(40, k_dim)
        bands = [(0, b1), (b1, b2), (0, k_dim)]
        for i0, i1 in bands:
            if i1 <= i0:
                continue
            etr = np.linalg.norm(a_tr[:, i0:i1] * std_r[i0:i1][None, :], axis=1, keepdims=True)
            ete = np.linalg.norm(a_te[:, i0:i1] * std_r[i0:i1][None, :], axis=1, keepdims=True)
            mu = float(etr.mean())
            sd = max(float(etr.std()), 1e-6)
            cols_tr.append((etr - mu) / sd)
            cols_te.append((ete - mu) / sd)
            cfg["e_stats"].append((i0, i1, mu, sd))

    z_tr = np.ascontiguousarray(np.hstack(cols_tr), dtype=np.float64)
    z_te = np.ascontiguousarray(np.hstack(cols_te), dtype=np.float64)
    return z_tr, z_te, cfg


def _fallback_gric_cluster(z_tr: np.ndarray, rlim: float, max_clusters: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy sequential boundary-spawning fallback matching GRIC semantics."""
    anchors_list: list[np.ndarray] = []
    labels = np.empty(len(z_tr), dtype=np.int64)
    r2_lim = float(rlim) ** 2
    for i, x in enumerate(z_tr):
        if not anchors_list:
            anchors_list.append(x.copy())
            labels[i] = 0
            continue
        anc = np.asarray(anchors_list)
        d2 = np.sum((anc - x[None, :]) ** 2, axis=1)
        j = int(np.argmin(d2))
        if d2[j] <= r2_lim or len(anchors_list) >= max_clusters:
            labels[i] = j
        else:
            labels[i] = len(anchors_list)
            anchors_list.append(x.copy())
    return labels, np.asarray(anchors_list, dtype=np.float64)


def cluster_gric_populated(
    z_tr: np.ndarray,
    *,
    target_active: int = 14,
    min_count: int = 120,
    max_raw_clusters: int = 512,
) -> tuple[np.ndarray, float, int]:
    """Run native `libgric` (`te4_mode=True`) and tune `rlim` via binary search
    to yield `~target_active` populated cluster anchors (`>= min_count` members).
    """
    gric_mod = _load_gric_module()
    sub = z_tr[: min(800, len(z_tr))]
    d2 = np.sum((sub[:200, None, :] - sub[None, :200, :]) ** 2, axis=2)
    med_d = float(np.sqrt(np.median(d2[d2 > 0]))) if np.any(d2 > 0) else 1.0
    lo, hi = 0.14 * med_d, 2.0 * med_d
    best_rlim = 0.7 * med_d
    best_diff = 10**9

    def _run_once(rlim_val: float) -> tuple[np.ndarray, np.ndarray, int]:
        if gric_mod is not None:
            with gric_mod.Clusterer(
                ndim=int(z_tr.shape[1]),
                rlim=float(rlim_val),
                max_clusters=int(max_raw_clusters),
                te4_mode=True,
            ) as cl:
                lbls = cl.fit_predict(z_tr)
                anc = cl.anchors.copy()
                return lbls, anc, int(cl.num_clusters)
        lbls, anc = _fallback_gric_cluster(z_tr, rlim_val, max_clusters=max_raw_clusters)
        return lbls, anc, int(len(anc))

    for _ in range(12):
        mid = 0.5 * (lo + hi)
        try:
            lbls, _, nc = _run_once(mid)
        except RuntimeError:
            lo = mid
            continue
        cnts = np.bincount(lbls, minlength=nc)
        n_act = int(np.sum(cnts >= min_count))
        if abs(n_act - target_active) < best_diff:
            best_diff = abs(n_act - target_active)
            best_rlim = mid
        if n_act > target_active:
            lo = mid
        else:
            hi = mid

    lbls, anchors, nc_raw = _run_once(best_rlim)
    cnts = np.bincount(lbls, minlength=nc_raw)
    keep = np.where(cnts >= min_count)[0]
    if len(keep) < 2:
        keep = np.argsort(cnts)[::-1][: min(target_active, nc_raw)]
    if len(keep) > target_active + 4:
        keep = keep[np.argsort(cnts[keep])[::-1][: target_active + 4]]
    return np.ascontiguousarray(anchors[keep], dtype=np.float64), float(best_rlim), int(nc_raw)


def shift_global_to_local(
    params_glob: tuple[np.ndarray, np.ndarray, np.ndarray], a_bar: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact gauge-preserving shift of global Two-Channel params `(A0, E_R, E_I)` to anchor `a_bar`.

    At `a = a_bar + da`, the complex field `(A0 + e_R^T a) + i (e_I^T a)` is rotated
    per pixel so its new constant reference `E_0(a_bar)` lies on the positive real axis
    (`A_{0,loc} >= 0`, `E_{0,I,loc} = 0`). The predicted intensity is algebraically
    identical everywhere: `I_loc(da) == I_glob(a_bar + da)`.
    """
    a0_g, er_g, ei_g = params_glob
    r0 = a0_g + a_bar @ er_g
    i0 = a_bar @ ei_g
    rho = np.hypot(r0, i0)
    safe = rho > 1e-12
    c_th = np.where(safe, r0 / np.where(safe, rho, 1.0), 1.0)
    s_th = np.where(safe, i0 / np.where(safe, rho, 1.0), 0.0)
    er_loc = er_g * c_th[None, :] + ei_g * s_th[None, :]
    ei_loc = -er_g * s_th[None, :] + ei_g * c_th[None, :]
    return rho.copy(), er_loc.copy(), ei_loc.copy()


def _solve_local_lm_chunk(
    args: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    da, sw, y_sub, a0_pr, er_pr, ei_pr, prior_strength, max_iter = args
    n_sub, k = da.shape
    p_dim = 2 * k + 1
    n_px = y_sub.shape[1]
    eye_p = np.eye(p_dim, dtype=np.float64)
    prior_diag = np.full(p_dim, float(prior_strength), dtype=np.float64)
    prior_diag[0] = 0.01 * float(prior_strength)
    prior_mat = np.diag(prior_diag)

    a0_out = np.empty(n_px, dtype=np.float64)
    er_out = np.empty((k, n_px), dtype=np.float64)
    ei_out = np.empty((k, n_px), dtype=np.float64)
    j_mat = np.empty((n_sub, p_dim), dtype=np.float64)

    for j in range(n_px):
        y_j = y_sub[:, j]
        th0 = np.empty(p_dim, dtype=np.float64)
        th0[0] = a0_pr[j]
        th0[1 : 1 + k] = er_pr[:, j]
        th0[1 + k : p_dim] = ei_pr[:, j]
        th = th0.copy()
        lam_lm = 1e-3

        er = th[0] + da @ th[1 : 1 + k]
        ei = da @ th[1 + k : p_dim]
        res = er * er + ei * ei - y_j
        dth = th - th0
        cost = 0.5 * float(np.dot(sw * res, sw * res)) + 0.5 * float(np.dot(prior_diag * dth, dth))

        for _ in range(max_iter):
            er_w = 2.0 * sw * er
            ei_w = 2.0 * sw * ei
            j_mat[:, 0] = er_w
            j_mat[:, 1 : 1 + k] = er_w[:, None] * da
            j_mat[:, 1 + k : p_dim] = ei_w[:, None] * da

            rw = sw * res
            h_gn = j_mat.T @ j_mat + prior_mat
            grad = j_mat.T @ rw + prior_diag * (th - th0)
            diag_h = np.maximum(np.diag(h_gn), 1e-8)

            accepted = False
            for _bt in range(5):
                a_sys = h_gn + lam_lm * np.diag(diag_h)
                try:
                    step = -np.linalg.solve(a_sys, grad)
                except np.linalg.LinAlgError:
                    step = -np.linalg.lstsq(a_sys + 1e-6 * eye_p, grad, rcond=None)[0]
                th_new = th + step
                if th_new[0] < 0.0:
                    th_new[0] = -th_new[0]
                    th_new[1 : 1 + k] = -th_new[1 : 1 + k]
                er_n = th_new[0] + da @ th_new[1 : 1 + k]
                ei_n = da @ th_new[1 + k : p_dim]
                res_n = er_n * er_n + ei_n * ei_n - y_j
                dth_n = th_new - th0
                cost_n = 0.5 * float(np.dot(sw * res_n, sw * res_n)) + 0.5 * float(
                    np.dot(prior_diag * dth_n, dth_n)
                )
                if cost_n < cost:
                    rel = (cost - cost_n) / max(cost, 1e-30)
                    th, er, ei, res, cost = th_new, er_n, ei_n, res_n, cost_n
                    lam_lm = max(lam_lm * 0.35, 1e-7)
                    accepted = True
                    if rel < 5e-4:
                        break
                    break
                lam_lm = min(lam_lm * 4.0, 1e6)
            if not accepted:
                break
        a0_out[j] = th[0]
        er_out[:, j] = th[1 : 1 + k]
        ei_out[:, j] = th[1 + k : p_dim]
    return a0_out, er_out, ei_out


def fit_local_two_channel_weighted(
    a_tr: np.ndarray,
    y_tr: np.ndarray,
    weights: np.ndarray,
    a_bar: np.ndarray,
    params_prior: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    prior_strength: float = 0.01,
    max_iter: int = 6,
    pool: ProcessPoolExecutor | None = None,
    n_workers: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit one local Two-Channel model around `a_bar` with sample weights & global-prior shrinkage."""
    da = np.ascontiguousarray(a_tr - a_bar[None, :], dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    keep = w > 5e-4 * float(w.max())
    da = da[keep]
    y_sub = np.ascontiguousarray(y_tr[keep], dtype=np.float64)
    w = w[keep]
    sw = np.sqrt(w / max(float(w.sum()), 1e-30))

    a0_pr, er_pr, ei_pr = params_prior
    n_px = y_sub.shape[1]
    n_chunks = min(max(1, int(n_workers)), max(1, n_px // 32))
    splits = np.array_split(np.arange(n_px), n_chunks)
    tasks = [
        (da, sw, np.ascontiguousarray(y_sub[:, idx]), a0_pr[idx], er_pr[:, idx], ei_pr[:, idx], prior_strength, max_iter)
        for idx in splits
    ]
    if pool is not None:
        res = list(pool.map(_solve_local_lm_chunk, tasks))
    elif n_chunks == 1:
        res = [_solve_local_lm_chunk(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=n_chunks) as ex:
            res = list(ex.map(_solve_local_lm_chunk, tasks))
    return (
        np.concatenate([r[0] for r in res]),
        np.concatenate([r[1] for r in res], axis=1),
        np.concatenate([r[2] for r in res], axis=1),
    )


def fit_gric_atlas(
    a_tr: np.ndarray,
    y_tr: np.ndarray,
    z_tr: np.ndarray,
    params_glob: tuple[np.ndarray, np.ndarray, np.ndarray],
    anchors: np.ndarray,
    *,
    fit_hard: bool = True,
    max_iter: int = 6,
    pool: ProcessPoolExecutor | None = None,
    n_workers: int = 48,
) -> dict[str, Any]:
    """Fit a complete GRIC-clustered atlas of local Two-Channel models (both soft-neighborhood
    and optionally hard-partitioned, each shrunk toward its gauge-shifted global prior).
    """
    t0 = time.time()
    n_tr, k_dim = a_tr.shape
    nc = int(len(anchors))
    d_tr = np.sqrt(np.maximum(np.sum((z_tr[:, None, :] - anchors[None, :, :]) ** 2, axis=2), 0.0))
    hard_tr = np.argmin(d_tr, axis=1)
    tau = float(np.median(np.sort(d_tr, axis=1)[:, min(2, nc - 1)])) * 0.75

    abars_soft: list[np.ndarray] = []
    models_soft: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    abars_hard: list[np.ndarray] = []
    models_hard: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for ci in range(nc):
        # Soft Gaussian neighborhood around GRIC anchor ci
        w_s = np.exp(-0.5 * (d_tr[:, ci] / max(tau, 1e-6)) ** 2)
        w_s /= max(float(w_s.sum()), 1e-30)
        n_eff_s = 1.0 / max(float(np.sum(w_s**2)), 1e-12)
        abar_s = w_s @ a_tr
        p_pr_s = shift_global_to_local(params_glob, abar_s)
        ps_s = 1.0e-3 * (float(n_tr) / max(n_eff_s, 350.0))
        models_soft.append(
            fit_local_two_channel_weighted(
                a_tr, y_tr, w_s, abar_s, p_pr_s, prior_strength=ps_s, max_iter=max_iter, pool=pool, n_workers=n_workers
            )
        )
        abars_soft.append(abar_s)

        if fit_hard:
            m_h = hard_tr == ci
            w_h = m_h.astype(np.float64)
            abar_h = a_tr[m_h].mean(0) if m_h.sum() > 0 else np.zeros(k_dim)
            p_pr_h = shift_global_to_local(params_glob, abar_h)
            ps_h = 1.5e-3 * (float(n_tr) / max(float(m_h.sum()), 300.0))
            models_hard.append(
                fit_local_two_channel_weighted(
                    a_tr,
                    y_tr,
                    w_h,
                    abar_h,
                    p_pr_h,
                    prior_strength=ps_h,
                    max_iter=max_iter,
                    pool=pool,
                    n_workers=n_workers,
                )
            )
            abars_hard.append(abar_h)

    return {
        "anchors": anchors,
        "tau": float(tau),
        "hard_counts": np.bincount(hard_tr, minlength=nc),
        "abars_soft": abars_soft,
        "models_soft": models_soft,
        "abars_hard": abars_hard,
        "models_hard": models_hard,
        "fit_time_s": float(time.time() - t0),
    }


def predict_gric_atlas(
    a_te: np.ndarray,
    z_te: np.ndarray,
    anchors: np.ndarray,
    abars: list[np.ndarray],
    models: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    top_m: int = 1,
    tau_blend: float = 1.0,
) -> np.ndarray:
    """Predict focal-plane intensities via gauge-invariant 1-NN or Top-m weighted intensity blend."""
    from .two_channel import predict_two_channel

    nc = len(models)
    d_te = np.sqrt(np.maximum(np.sum((z_te[:, None, :] - anchors[None, :, :]) ** 2, axis=2), 0.0))
    all_p = np.stack([predict_two_channel(a_te - abars[ci][None, :], models[ci]) for ci in range(nc)], axis=0)
    if top_m <= 1:
        hard_te = np.argmin(d_te, axis=1)
        return all_p[hard_te, np.arange(len(a_te)), :]
    m_use = min(int(top_m), nc)
    out = np.zeros_like(all_p[0])
    order = np.argsort(d_te, axis=1)[:, :m_use]
    for i in range(len(a_te)):
        cs = order[i]
        ds = d_te[i, cs]
        ws = np.exp(-0.5 * ((ds - ds[0]) / max(tau_blend, 1e-6)) ** 2)
        ws /= ws.sum()
        out[i] = ws @ all_p[cs, i, :]
    return out


def benchmark_gric_realtime(
    w_samples: np.ndarray,
    w_ref: np.ndarray,
    pca_basis: np.ndarray,
    pca_std: np.ndarray,
    anchors: np.ndarray,
    abars: list[np.ndarray],
    models: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    key_cfg: dict[str, Any],
    *,
    top_m: int = 1,
    tau_blend: float = 1.0,
    n_bench: int = 600,
) -> dict[str, float]:
    """Measure exact end-to-end single-frame float32 CPU latency for GRIC-local Two-Channel:
    raw WFS frame -> 1/sqrt(w_ref) whitening -> PCA projection -> compact key -> GRIC lookup
    -> 1-NN or Top-m intensity-blended Two-Channel synthesis.
    """
    k_dim = int(models[0][1].shape[0])
    n_psf = int(models[0][0].size)
    n_c = len(models)
    n_low = int(key_cfg["n_low"])
    inc_e = bool(key_cfg["include_energy"])
    e_stats = list(key_cfg["e_stats"])
    d_key = int(anchors.shape[1])

    w_ref32 = np.ascontiguousarray(w_ref, dtype=np.float32)
    inv_sq32 = np.ascontiguousarray(1.0 / np.sqrt(np.maximum(w_ref.astype(np.float64), 1e-6)), dtype=np.float32)
    v_proj32 = np.ascontiguousarray(
        (pca_basis[:k_dim] / np.maximum(pca_std[:k_dim, None], 1e-12)).astype(np.float32)
    )
    eig_w32 = np.ascontiguousarray(key_cfg["eig_w"], dtype=np.float32)
    std_r32 = np.ascontiguousarray(key_cfg["std_r"], dtype=np.float32)
    anc32 = np.ascontiguousarray(anchors, dtype=np.float32)
    ab32 = [np.ascontiguousarray(ab, dtype=np.float32) for ab in abars]
    m32 = [
        (
            np.ascontiguousarray(m[0], dtype=np.float32),
            np.ascontiguousarray(m[1].T, dtype=np.float32),
            np.ascontiguousarray(m[2].T, dtype=np.float32),
        )
        for m in models
    ]
    n_av = min(len(w_samples), max(n_bench, 64))
    w32 = np.ascontiguousarray(w_samples[:n_av], dtype=np.float32)
    inv_2t2 = np.float32(-0.5 / max(tau_blend, 1e-6) ** 2)
    m_use = min(int(top_m), n_c)

    def _step(frame: np.ndarray) -> np.ndarray:
        ww = (frame - w_ref32) * inv_sq32
        aa = v_proj32 @ ww
        zk = np.empty(d_key, dtype=np.float32)
        pos = 0
        if n_low > 0:
            zk[:n_low] = aa[:n_low] * eig_w32
            pos = n_low
        if inc_e:
            for i0, i1, mu, sd in e_stats:
                seg = aa[i0:i1] * std_r32[i0:i1]
                zk[pos] = (np.float32(np.sqrt(float(np.dot(seg, seg)))) - np.float32(mu)) / np.float32(sd)
                pos += 1
        d2 = np.sum((anc32 - zk[None, :]) ** 2, axis=1)
        if m_use <= 1:
            ci = int(np.argmin(d2))
            da0 = aa - ab32[ci]
            er = m32[ci][0] + m32[ci][1] @ da0
            ei = m32[ci][2] @ da0
            return er * er + ei * ei
        cs = np.argpartition(d2, m_use - 1)[:m_use]
        ds = np.sqrt(np.maximum(d2[cs], 0.0))
        ws = np.exp(inv_2t2 * (ds - ds.min()) ** 2)
        ws /= ws.sum()
        acc = np.zeros(n_psf, dtype=np.float32)
        for wi, ci_v in zip(ws, cs):
            ci = int(ci_v)
            da0 = aa - ab32[ci]
            er = m32[ci][0] + m32[ci][1] @ da0
            ei = m32[ci][2] @ da0
            acc += wi * (er * er + ei * ei)
        return acc

    for i in range(min(30, n_av)):
        _step(w32[i])
    t0 = time.perf_counter()
    for i in range(n_bench):
        _step(w32[i % n_av])
    dt = time.perf_counter() - t0
    ms = 1e3 * dt / float(n_bench)

    # Also time just the GRIC key + anchor lookup micro-overhead
    aa_s = v_proj32 @ ((w32[0] - w_ref32) * inv_sq32)
    t_l0 = time.perf_counter()
    for _ in range(n_bench):
        zk = np.empty(d_key, dtype=np.float32)
        pos = 0
        if n_low > 0:
            zk[:n_low] = aa_s[:n_low] * eig_w32
            pos = n_low
        if inc_e:
            for i0, i1, mu, sd in e_stats:
                seg = aa_s[i0:i1] * std_r32[i0:i1]
                zk[pos] = (np.float32(np.sqrt(float(np.dot(seg, seg)))) - np.float32(mu)) / np.float32(sd)
                pos += 1
        d2 = np.sum((anc32 - zk[None, :]) ** 2, axis=1)
        _ = int(np.argmin(d2))
    gric_us = 1e6 * (time.perf_counter() - t_l0) / float(n_bench)

    return {
        "k_modes": int(k_dim),
        "n_clusters": int(n_c),
        "top_m": int(m_use),
        "ms_per_frame": float(ms),
        "rate_hz": float(1e3 / max(ms, 1e-9)),
        "gric_lookup_us": float(gric_us),
    }
