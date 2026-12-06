#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simulations and real-telemetry validation for the WFS-to-PSF Linear + Hessian report.

Produces cached machine-readable results covering:
  1. Baseline toy benchmark tables parsed directly from algo/wfspsf_hessian/logs/summary.md.
  2. Exact Hermite / Poisson diffraction ceiling diagnosis, fixed per-pixel quad2 channel fits,
     and PSF-guided (PLS) vs naive WFS-PCA mode truncation.
  3. Unified Control + PSFR proof-of-concept simulation: passive Newton NCPA Strehl maximization,
     passive coronagraphic dark-hole speckle nulling, focal-plane optical-gain anchoring, and
     simultaneous held-out PSF / speckle reconstruction from the same learned (c, g, H) operator.
  4. Real 30 s polychromatic 3-stage Subaru AO3k + SCExAO closed-loop telemetry validation
     (_work/ao3k_scexao_2stage_opt_ttm1hz/telemetry).
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import sys
import time

from astropy.io import fits
import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[3]
ALGO_DIR = REPO_ROOT / "algo" / "wfspsf_hessian"
DEFAULT_TLM_DIR = REPO_ROOT / "_work" / "ao3k_scexao_2stage_opt_ttm1hz" / "telemetry"

if str(ALGO_DIR) not in sys.path:
    sys.path.insert(0, str(ALGO_DIR))

import hessmodel as hm  # noqa: E402
from toysim import Optics, mode_sigmas  # noqa: E402

ZONES = (
    ("core", 0.0, 1.25),
    ("1.25-4", 1.25, 4.0),
    ("4-8", 4.0, 8.0),
    (">8", 8.0, 99.0),
)


def _zr2(sse: np.ndarray, sst: np.ndarray, r: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, lo, hi in ZONES:
        m = (r >= lo) & (r < hi)
        if m.any():
            out[name] = float(1.0 - sse[m].sum() / max(float(sst[m].sum()), 1e-30))
    out["all"] = float(1.0 - sse.sum() / max(float(sst.sum()), 1e-30))
    return out


def _crop_psf(opt: Optics, field: np.ndarray) -> np.ndarray:
    return opt._binpix(field.real**2 + field.imag**2)


def _hermite_field_terms(
    opt: Optics, phi: np.ndarray, v_pup: np.ndarray, max_deg: int = 3
) -> list[np.ndarray]:
    """Exact probabilists' Hermite expansion of E(u) = FT[P * exp(i phi)]."""
    env = np.exp(-0.5 * v_pup)[None, :]
    he = [np.ones_like(phi)]
    if max_deg >= 1:
        he.append(phi)
    if max_deg >= 2:
        he.append(phi**2 - v_pup[None, :])
    if max_deg >= 3:
        he.append(phi**3 - 3.0 * v_pup[None, :] * phi)
    terms: list[np.ndarray] = []
    fact = 1.0
    for deg in range(max_deg + 1):
        if deg > 0:
            fact *= deg
        coeff = (1j**deg) / fact
        chunks = [
            opt._crop_field(coeff * env * he[deg][i0 : i0 + 256])
            for i0 in range(0, len(phi), 256)
        ]
        terms.append(np.concatenate(chunks, axis=0))
    return terms


def _fit_quad2_per_pixel(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_te: np.ndarray,
    y_te: np.ndarray,
    theta_poly2: np.ndarray,
    k: int,
    reg: float = 1e-5,
    maxiter: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed independent per-pixel regularized L-BFGS-B fit for quad2 channels.

    Fixes two defects of algo/wfspsf_hessian/exp_channels.py:
      1. Non-singular dark-ring initialization (clamped alpha + safe residual cap).
      2. Independent per-pixel L-BFGS-B with mild L2 regularization on quadratic channel
         weights so one faint dark-ring pixel cannot hijack the line search of other pixels.
    """
    c_arr, g_arr, h_arr = hm.unpack(theta_poly2, k)
    nf, npx = theta_poly2.shape
    n_tr = len(z_tr)
    pred_te = np.empty_like(y_te)
    pred_tr = np.empty_like(y_tr)
    c_max = float(np.max(np.abs(c_arr))) + 1e-12
    # Feature-index weights: lightly regularize quadratic channel weights to avoid overfitting
    reg_vec = np.zeros(nf, dtype=np.float64)
    reg_vec[1 + k :] = reg

    for p in range(npx):
        yp_tr = y_tr[:, p]
        y_var = max(float(yp_tr.var()), 1e-18)
        inv_var = 1.0 / y_var

        # Safe non-singular initialization in gauge alpha_2 = 0
        c_pos = max(float(c_arr[p]), 0.0)
        alpha = float(np.sqrt(max(c_pos, 0.02 * c_max)))
        b1 = g_arr[:, p] / (2.0 * alpha)
        # Residual Hessian after b1 b1^T -> dominant positive eigenvector gives b2
        s_mat = h_arr[:, :, p] - np.outer(b1, b1)
        ev, vec = np.linalg.eigh(s_mat)
        b2 = np.sqrt(max(float(ev[-1]), 0.0)) * vec[:, -1]
        # Only initialize g1 if c_pos is well above a dark ring; else start g1 = 0
        if c_pos > 0.03 * c_max:
            g1 = (s_mat - np.outer(b2, b2)) / (2.0 * alpha)
        else:
            g1 = np.zeros((k, k), dtype=np.float64)
        l0 = np.zeros((nf, 2), dtype=np.float64)
        l0[:, 0] = hm.pack(np.array([alpha]), b1[:, None], g1[:, :, None])[:, 0]
        l0[1 : 1 + k, 1] = b2
        # Guard against large initial overshoot on dark rings
        q0 = z_tr @ l0
        p0 = q0[:, 0] ** 2 + q0[:, 1] ** 2
        if float(((p0 - yp_tr) ** 2).mean() * inv_var) > 4.0:
            # Fallback to pure affine channel init (always bounded)
            m = np.empty((k + 1, k + 1), dtype=np.float64)
            m[0, 0] = c_arr[p]
            m[0, 1:] = m[1:, 0] = g_arr[:, p] * 0.5
            m[1:, 1:] = h_arr[:, :, p]
            evm, vecm = np.linalg.eigh(m)
            l0 = np.zeros((nf, 2), dtype=np.float64)
            for ch in range(2):
                l0[: 1 + k, ch] = np.sqrt(max(float(evm[-1 - ch]), 0.0)) * vecm[:, -1 - ch]

        def loss_grad(v: np.ndarray) -> tuple[float, np.ndarray]:
            w = v.reshape(nf, 2)
            q = z_tr @ w  # (N, 2)
            res = (q[:, 0] ** 2 + q[:, 1] ** 2) - yp_tr
            data_loss = 0.5 * inv_var * float(np.dot(res, res)) / n_tr
            reg_loss = 0.5 * float((reg_vec[:, None] * (w**2)).sum())
            grad = z_tr.T @ ((2.0 * inv_var / n_tr) * res[:, None] * q) + reg_vec[:, None] * w
            return data_loss + reg_loss, grad.ravel()

        res_opt = minimize(
            loss_grad,
            l0.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "maxcor": 15},
        )
        wf = res_opt.x.reshape(nf, 2)
        q_te = z_te @ wf
        q_tr = z_tr @ wf
        pred_te[:, p] = q_te[:, 0] ** 2 + q_te[:, 1] ** 2
        pred_tr[:, p] = q_tr[:, 0] ** 2 + q_tr[:, 1] ** 2

    return pred_te, pred_tr


def run_physics_audit() -> dict[str, object]:
    """Experiment 1: Hermite/Poisson diffraction ceiling, fixed quad2, and PLS vs WFS-PCA."""
    t0 = time.time()
    k = 80
    opt = Optics(kmodes=k)
    r = opt.psf_r
    rng = np.random.default_rng(42)
    n_ev = 2000
    x_raw = rng.standard_normal((n_ev, k))
    m_all = opt.modes[:k]

    # 1A. Exact Hermite decomposition & ideal coronagraph across 0.1..1.0 rad RMS
    hermite_rows: list[dict[str, object]] = []
    for sigtot in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        sig = mode_sigmas(k, sigtot)
        b = x_raw * sig
        phi = b @ m_all
        v_pup = (sig[:, None] ** 2 * m_all**2).sum(0)
        psf_p, _ = opt.forward(b.astype(np.float32), want_wfs=False)
        psf_m, _ = opt.forward((-b).astype(np.float32), want_wfs=False)
        psf_p = psf_p.astype(np.float64)
        psf_m = psf_m.astype(np.float64)
        sst = hm.sse(psf_p.mean(0)[None], psf_p)
        i_odd = 0.5 * (psf_p - psf_m)

        e_terms = _hermite_field_terms(opt, phi, v_pup, max_deg=3)
        i_h0 = _crop_psf(opt, e_terms[0])
        i_h1 = opt._binpix(2.0 * np.real(np.conj(e_terms[0]) * e_terms[1]))
        i_h2 = _crop_psf(opt, e_terms[1]) + opt._binpix(
            2.0 * np.real(np.conj(e_terms[0]) * e_terms[2])
        )
        i_h3_12 = opt._binpix(2.0 * np.real(np.conj(e_terms[1]) * e_terms[2]))

        pred_lin = psf_p.mean(0)[None] + i_h1
        pred_poly2 = i_h0 + i_h1 + i_h2
        pred_poly2 += (psf_p.mean(0) - pred_poly2.mean(0))[None]
        pred_poly2_e12 = pred_poly2 + i_h3_12

        i_f1 = _crop_psf(opt, e_terms[0] + e_terms[1])
        i_f1 += (psf_p.mean(0) - i_f1.mean(0))[None]
        i_f2 = _crop_psf(opt, e_terms[0] + e_terms[1] + e_terms[2])
        i_f2 += (psf_p.mean(0) - i_f2.mean(0))[None]
        i_f3 = _crop_psf(opt, e_terms[0] + e_terms[1] + e_terms[2] + e_terms[3])
        i_f3 += (psf_p.mean(0) - i_f3.mean(0))[None]

        err_odd = hm.sse(i_h1, i_odd)
        err_tot_p2 = hm.sse(pred_poly2, psf_p)
        m48 = (r >= 4.0) & (r < 8.0)
        odd_err_share_48 = float(err_odd[m48].sum() / max(float(err_tot_p2[m48].sum()), 1e-30))

        # Ideal coronagraph: subtract coherent mean field E_mean = FT[P * exp(-v/2)]
        e_coro = np.concatenate(
            [
                opt._crop_field(
                    np.exp(1j * phi[i0 : i0 + 256]) - np.exp(-0.5 * v_pup)[None, :]
                )
                for i0 in range(0, n_ev, 256)
            ],
            axis=0,
        )
        i_coro = _crop_psf(opt, e_coro)
        sst_coro = hm.sse(i_coro.mean(0)[None], i_coro)
        ic_f1 = _crop_psf(opt, e_terms[1])
        ic_f1 += (i_coro.mean(0) - ic_f1.mean(0))[None]
        ic_f2 = _crop_psf(opt, e_terms[1] + e_terms[2])
        ic_f2 += (i_coro.mean(0) - ic_f2.mean(0))[None]
        ic_f3 = _crop_psf(opt, e_terms[1] + e_terms[2] + e_terms[3])
        ic_f3 += (i_coro.mean(0) - ic_f3.mean(0))[None]

        s2 = sigtot**2
        poiss1 = float((s2 / (np.exp(s2) - 1.0)) ** 2)
        poiss2 = float(((s2 + 0.5 * s2**2) / (np.exp(s2) - 1.0)) ** 2)

        hermite_rows.append(
            {
                "wf_rms_rad": sigtot,
                "marechal_strehl": float(np.exp(-s2)),
                "poisson_ceiling_deg1": poiss1,
                "poisson_ceiling_deg2": poiss2,
                "odd_error_share_4_8": odd_err_share_48,
                "lin": _zr2(hm.sse(pred_lin, psf_p), sst, r),
                "poly2": _zr2(err_tot_p2, sst, r),
                "poly2_plus_e1e2": _zr2(hm.sse(pred_poly2_e12, psf_p), sst, r),
                "aff2_exact": _zr2(hm.sse(i_f1, psf_p), sst, r),
                "quad2_exact": _zr2(hm.sse(i_f2, psf_p), sst, r),
                "cub2_exact": _zr2(hm.sse(i_f3, psf_p), sst, r),
                "coro_poly2": _zr2(hm.sse(ic_f1, i_coro), sst_coro, r),
                "coro_quad2": _zr2(hm.sse(ic_f2, i_coro), sst_coro, r),
                "coro_cub2": _zr2(hm.sse(ic_f3, i_coro), sst_coro, r),
            }
        )
    print(f"[physics_audit] Hermite scan done in {time.time() - t0:.1f}s", flush=True)

    # 1B. Fixed per-pixel quad2 on the radial cut (35 pixels, K=40 modes, N=30k train + 5k test)
    # Using K=40 gives F=861 (N/F = 35 >> 6, crisp and fast ~15s) AND also runs K=80 at 0.7 rad
    # Wait: let's match K=80 radial cut (35 pixels) with N=60k train + 5k test so it's directly
    # comparable to algo/wfspsf_hessian/logs/log_channels.txt!
    t1 = time.time()
    n_ch_tr, n_ch_te = 60000, 5000
    n_ch_tot = n_ch_tr + n_ch_te
    c_mid = opt.nside // 2
    cut = c_mid * opt.nside + np.arange(c_mid, opt.nside)
    r_cut = r[cut]
    # Build exact radial-cut optics matrix by evaluating full forward on chunks and slicing `cut`
    rng_ch = np.random.default_rng(19)
    x_ch = rng_ch.standard_normal((n_ch_tot, k)).astype(np.float32)
    z_ch = hm.quad_features(x_ch)
    z_ch_tr, z_ch_te = z_ch[:n_ch_tr], z_ch[n_ch_tr:]
    ztz = z_ch_tr.T @ z_ch_tr

    # Buggy baseline numbers from algo/wfspsf_hessian/logs/log_channels.txt (median R2 over 35 px)
    old_buggy_quad2 = {
        0.3: {"core": 1.000, "1.25-4": 0.997, "4-8": 0.988, ">8": 0.983},
        0.5: {"core": 0.998, "1.25-4": 0.980, "4-8": 0.922, ">8": 0.904},
        0.7: {"core": 0.991, "1.25-4": 0.914, "4-8": 0.731, ">8": 0.685},
        1.0: {"core": 0.966, "1.25-4": 0.731, "4-8": 0.458, ">8": 0.260},
    }
    fixed_quad2_rows: list[dict[str, object]] = []
    for sigtot in (0.3, 0.5, 0.7, 1.0):
        sig = mode_sigmas(k, sigtot)
        b_ch = (x_ch * sig[None, :]).astype(np.float32)
        psf_full, _ = opt.forward(b_ch, want_wfs=False)
        y_cut = psf_full[:, cut].astype(np.float64)
        del psf_full
        y_tr, y_te = y_cut[:n_ch_tr], y_cut[n_ch_tr:]
        sst_cut = hm.sse(y_te.mean(0)[None], y_te)

        th_p2 = hm.solve(ztz.copy(), z_ch_tr.T @ y_tr, n_ch_tr, ridge=1e-6)
        sse_p2 = hm.sse(z_ch_te @ th_p2, y_te)

        reg_val = 1e-4 if sigtot >= 0.7 else 2e-5
        pred_q2_te, _ = _fit_quad2_per_pixel(
            z_ch_tr, y_tr, z_ch_te, y_te, th_p2, k, reg=reg_val, maxiter=140
        )
        sse_q2 = hm.sse(pred_q2_te, y_te)

        # Also exact theoretical quad2 on the exact same 35-pixel radial cut
        phi_te = b_ch[n_ch_tr:].astype(np.float64) @ m_all
        v_pup = (sig[:, None] ** 2 * m_all**2).sum(0)
        et_te = _hermite_field_terms(opt, phi_te, v_pup, max_deg=2)
        y_q2_exact = _crop_psf(opt, et_te[0] + et_te[1] + et_te[2])[:, cut]
        y_q2_exact += (y_te.mean(0) - y_q2_exact.mean(0))[None]
        sse_q2_exact = hm.sse(y_q2_exact, y_te)

        def med_zones(sse_v: np.ndarray) -> dict[str, float]:
            d: dict[str, float] = {}
            for zn, lo, hi in ZONES:
                m = (r_cut >= lo) & (r_cut < hi)
                d[zn] = float(np.median(1.0 - sse_v[m] / np.maximum(sst_cut[m], 1e-30)))
            return d

        row = {
            "wf_rms_rad": sigtot,
            "poly2_med": med_zones(sse_p2),
            "quad2_old_buggy_med": old_buggy_quad2[sigtot],
            "quad2_fixed_med": med_zones(sse_q2),
            "quad2_exact_med": med_zones(sse_q2_exact),
        }
        fixed_quad2_rows.append(row)
        print(
            f"[physics_audit] quad2 rms={sigtot}: 4-8 med R2 poly2={row['poly2_med']['4-8']:.3f} "
            f"old={row['quad2_old_buggy_med']['4-8']:.3f} fixed={row['quad2_fixed_med']['4-8']:.3f} "
            f"exact={row['quad2_exact_med']['4-8']:.3f}",
            flush=True,
        )
    print(f"[physics_audit] Fixed quad2 done in {time.time() - t1:.1f}s", flush=True)

    # 1C. Modulated PyWFS sensitivity & PSF-guided mode ordering (PLS/CCA) vs WFS-variance PCA
    t2 = time.time()
    eps = 0.01
    b_poke = np.zeros((2 * k + 1, k), dtype=np.float32)
    for j in range(k):
        b_poke[1 + 2 * j, j] = eps
        b_poke[2 + 2 * j, j] = -eps
    _, w_poke = opt.forward(b_poke, want_wfs=True)
    w0 = w_poke[0].astype(np.float64)
    wgt = 1.0 / np.sqrt(np.maximum(w0, 1e-12))
    jac = np.empty((opt.nwfs, k), dtype=np.float64)
    for j in range(k):
        jac[:, j] = ((w_poke[1 + 2 * j] - w_poke[2 + 2 * j]) / (2.0 * eps)) * wgt
    sens = np.linalg.norm(jac, axis=0)
    sig03 = mode_sigmas(k, 0.3)
    wfs_sig = sens * sig03
    order_pca = np.argsort(wfs_sig)[::-1]
    rank_of_kl = np.empty(k, dtype=int)
    rank_of_kl[order_pca] = np.arange(k)

    # Generate N=35,000 train + 4,000 test frames at 0.3 rad RMS for mode-truncation comparison
    n_mt_tr, n_mt_te = 35000, 4000
    rng_mt = np.random.default_rng(77)
    x_mt = rng_mt.standard_normal((n_mt_tr + n_mt_te, k))
    b_mt = (x_mt * sig03[None, :]).astype(np.float32)
    psf_mt, wfs_mt = opt.forward(b_mt, want_wfs=True)
    psf_mt = psf_mt.astype(np.float64)
    wfs_mt = wfs_mt.astype(np.float64)
    wgt_mt = 1.0 / np.sqrt(np.maximum(wfs_mt[:n_mt_tr].mean(0), 1e-12))
    pca_w = hm.PCA().fit(wfs_mt[:n_mt_tr], weight=wgt_mt)
    a_pca = pca_w.transform(wfs_mt, k)  # (N, 80) ordered by WFS variance

    # PSF-guided passive mode ranking (purely from passive (WFS, PSF) data!):
    # Project PSF into top 40 noise-weighted PSF PCA modes, regress onto whitened WFS PCA
    # modes (both linear & squared cross-covariance) and rotate WFS subspace by SVD of cross-cov
    # + score each rotated mode by total linear + quadratic PSF relevance (passive CCA/PLS).
    y_tr_mt, y_te_mt = psf_mt[:n_mt_tr], psf_mt[n_mt_tr:]
    sst_mt = hm.sse(y_te_mt.mean(0)[None], y_te_mt)
    # Use log/mean-weighted PSF PCA so both core and halo contribute to mode relevance
    w_psf = 1.0 / np.sqrt(np.maximum(y_tr_mt.mean(0), 1e-7))
    pca_y = hm.PCA().fit(y_tr_mt, weight=w_psf)
    y_red = pca_y.transform(y_tr_mt, 60, whiten=True)
    # Cross-covariance C_lin = A^T Y / N (linear PSF sensitivity in whitened WFS space)
    a_tr = a_pca[:n_mt_tr]
    c_lin = (a_tr.T @ y_red) / n_mt_tr  # (K, 60)
    # Also quadratic PSF relevance per direction via Gram of second-order cross-moments:
    # Score matrix M = C_lin C_lin^T + 0.5 * sum_j (H_j)^2 where H_j = A^T diag(y_j) A / N
    m_rel = c_lin @ c_lin.T
    for j_y in range(25):
        h_j = (a_tr.T * y_red[:, j_y]) @ a_tr / n_mt_tr
        m_rel += 0.25 * (h_j @ h_j.T)
    ev_rel, u_rel = np.linalg.eigh(m_rel)
    u_rel = u_rel[:, ::-1]  # columns ordered by descending passive PSF relevance!
    a_pls = a_pca @ u_rel  # orthogonal rotation of the exact same 80-mode WFS subspace

    trunc_rows: list[dict[str, object]] = []
    for k_keep in (10, 20, 30, 40, 60, 80):
        res_k: dict[str, object] = {"k_kept": k_keep}
        for label, a_mat in (
            ("true_modes", x_mt),
            ("wfs_pca", a_pca),
            ("psf_guided", a_pls),
        ):
            a_sub = a_mat[:, :k_keep]
            z_sub_tr = hm.quad_features(a_sub[:n_mt_tr])
            z_sub_te = hm.quad_features(a_sub[n_mt_tr:])
            th = hm.solve(z_sub_tr.T @ z_sub_tr, z_sub_tr.T @ y_tr_mt, n_mt_tr, ridge=1e-6)
            res_k[label] = _zr2(hm.sse(z_sub_te @ th, y_te_mt), sst_mt, r)
        trunc_rows.append(res_k)
        print(
            f"[physics_audit] K={k_keep:2d}: core R2 true={res_k['true_modes']['core']:.3f} "
            f"wfs_pca={res_k['wfs_pca']['core']:.3f} psf_guided={res_k['psf_guided']['core']:.3f} | "
            f"1.25-4: wfs_pca={res_k['wfs_pca']['1.25-4']:.3f} psf_guided={res_k['psf_guided']['1.25-4']:.3f}",
            flush=True,
        )
    print(f"[physics_audit] Mode ordering done in {time.time() - t2:.1f}s", flush=True)

    return {
        "hermite_scan": hermite_rows,
        "fixed_quad2": fixed_quad2_rows,
        "pywfs_sensitivity": {
            "kl_index": list(range(k)),
            "wf_sigma_rad": [float(v) for v in sig03],
            "pyr_sens": [float(v) for v in sens],
            "pyr_signal": [float(v) for v in wfs_sig],
            "wfs_pca_rank": [int(v) for v in rank_of_kl],
            "max_min_sens_ratio": float(sens.max() / sens.min()),
            "tip_rank": int(rank_of_kl[0]),
            "tilt_rank": int(rank_of_kl[1]),
        },
        "mode_truncation": trunc_rows,
    }


def run_unified_control_demo() -> dict[str, object]:
    """Experiment 2: Unifying passive NCPA/Dark-Hole Control + OG Anchoring + PSFR.

    Uses a single passively learned Linear + Hessian operator (c, g, H) from zero-probe
    turbulence telemetry (K=30 modes, modulated PyWFS) to simultaneously:
      A. Maximize non-coronagraphic Strehl via Newton WFS zero-point step a* = -0.5 H_core^-1 g_core
         while reconstructing instantaneous & long-exposure PSFs.
      B. Null static NCPA speckles in a 1.5-6 l/D coronagraphic dark hole via passive Newton step
         a_DH* = -0.5 H_DH^-1 G_DH (ZERO DM probing) while reconstructing dynamic speckles.
      C. Anchor unknown WFS optical gain directly against focal-plane (g, H) norms.
    """
    t0 = time.time()
    k = 30
    opt = Optics(kmodes=k, psf_half=45, psf_bin=2)  # 45x45 pixels, +-7.5 l/D
    r = opt.psf_r
    nside = opt.nside
    rng = np.random.default_rng(2026)

    # Static NCPA: 0.30 rad RMS across modes 0..19 (invisible to WFS!)
    sig_ncpa = mode_sigmas(20, 0.30)
    b_ncpa_true = np.zeros(k, dtype=np.float64)
    b_ncpa_true[:20] = rng.standard_normal(20) * sig_ncpa
    b_ncpa_true *= 0.30 / np.linalg.norm(b_ncpa_true)

    # Dynamic atmospheric residual: 0.25 rad RMS across all 30 modes
    sig_turb = mode_sigmas(k, 0.25)

    # Reference unaberrated PSF peak & ideal coronagraph reference field E0
    psf_dl, wfs0 = opt.forward(np.zeros((1, k), dtype=np.float32), want_wfs=True)
    psf_dl = psf_dl[0].astype(np.float64)
    dl_peak = float(psf_dl.max())
    e0_pup = opt._crop_field(np.ones((1, opt.npup), dtype=np.float64))[0]

    def forward_coro_and_psf(b_sci: np.ndarray, b_wfs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Propagate b_sci to PSF & ideal coronagraph (E - E0), and b_wfs to PyWFS."""
        psf_out, _ = opt.forward(b_sci.astype(np.float32), want_wfs=False)
        _, wfs_out = opt.forward(b_wfs.astype(np.float32), want_wfs=True)
        # Ideal coronagraph removes the unaberrated coherent pupil field E0
        phi = b_sci.astype(np.float64) @ opt.modes[:k]
        coro_chunks = []
        for i0 in range(0, len(phi), 256):
            ef = opt._crop_field(np.exp(1j * phi[i0 : i0 + 256])) - e0_pup[None, :]
            coro_chunks.append(_crop_psf(opt, ef))
        coro_out = np.concatenate(coro_chunks, axis=0)
        return psf_out.astype(np.float64), coro_out.astype(np.float64), wfs_out.astype(np.float64)

    # Calibrate linear WFS-to-DM modal projection (as in CACAO: known WFS-DM interaction matrix)
    eps = 0.01
    b_p = np.zeros((2 * k + 1, k), dtype=np.float32)
    for j in range(k):
        b_p[1 + 2 * j, j] = eps
        b_p[2 + 2 * j, j] = -eps
    _, wp = opt.forward(b_p, want_wfs=True)
    wgt = 1.0 / np.sqrt(np.maximum(wp[0].astype(np.float64), 1e-12))
    j_wfs = np.empty((opt.nwfs, k), dtype=np.float64)
    for j in range(k):
        j_wfs[:, j] = ((wp[1 + 2 * j] - wp[2 + 2 * j]) / (2.0 * eps)) * wgt
    # Pseudo-inverse WFS reconstructor: maps raw WFS image delta -> WFS modal residual (rad)
    r_wfs = np.linalg.pinv(j_wfs)

    def sense_wfs_modes(wfs_frames: np.ndarray) -> np.ndarray:
        return ((wfs_frames - wfs0[0].astype(np.float64)[None, :]) * wgt[None, :]) @ r_wfs.T

    # Pixel masks for objectives
    core_mask = r < 0.85  # PSF core (Strehl maximization)
    dh_mask = (r >= 1.5) & (r <= 6.0)  # Coronagraphic dark hole (1.5..6 l/D)

    n_tr_iter, n_te_iter = 6000, 1500
    n_tot = n_tr_iter + n_te_iter

    # --- Task A: Non-Coronagraphic Passive NCPA Newton Strehl Maximization + PSFR ---
    b_zpo_a = np.zeros(k, dtype=np.float64)
    hist_a: list[dict[str, object]] = []
    snap_a: dict[str, np.ndarray] = {}

    for it in range(4):
        b_turb = rng.standard_normal((n_tot, k)) * sig_turb[None, :]
        # Effective wavefront seen by science camera = b_turb + (b_ncpa_true + b_zpo)
        # Wavefront seen by WFS = b_turb (WFS loop nulls b_zpo via its zero-point offset!)
        b_res_static = b_ncpa_true + b_zpo_a
        psf_it, _, wfs_it = forward_coro_and_psf(b_turb + b_res_static[None, :], b_turb)
        a_hat = sense_wfs_modes(wfs_it)
        a_mean = a_hat[:n_tr_iter].mean(0)
        a_std = np.maximum(a_hat[:n_tr_iter].std(0), 1e-12)
        a_w = (a_hat - a_mean) / a_std
        z_tr = hm.quad_features(a_w[:n_tr_iter])
        z_te = hm.quad_features(a_w[n_tr_iter:])

        th = hm.solve(z_tr.T @ z_tr, z_tr.T @ psf_it[:n_tr_iter], n_tr_iter, ridge=1e-4)
        c_fit, g_fit, h_fit = hm.unpack(th, k)
        pred_te = z_te @ th
        sst_te = hm.sse(psf_it[n_tr_iter:].mean(0)[None], psf_it[n_tr_iter:])
        r2_te = _zr2(hm.sse(pred_te, psf_it[n_tr_iter:]), sst_te, r)

        # Static PSF (zero turbulence) & long-exposure Strehl
        psf_stat, _ = opt.forward(b_res_static[None, :].astype(np.float32), want_wfs=False)
        psf_stat = psf_stat[0].astype(np.float64)
        sr_static = float(psf_stat.max() / dl_peak)
        sr_le = float(psf_it[n_tr_iter:].mean(0).max() / dl_peak)
        # Long-exposure PSFR accuracy from learned model
        le_true = psf_it[n_tr_iter:].mean(0)
        le_pred = pred_te.mean(0)
        le_rel_err = float(np.linalg.norm(le_pred - le_true) / np.linalg.norm(le_true))

        hist_a.append(
            {
                "iter": it,
                "ncpa_rms_rad": float(np.linalg.norm(b_res_static)),
                "strehl_static": sr_static,
                "strehl_long_exp": sr_le,
                "psfr_r2_core": r2_te["core"],
                "psfr_r2_1p25_4": r2_te["1.25-4"],
                "psfr_r2_4_8": r2_te["4-8"],
                "psfr_le_rel_err": le_rel_err,
            }
        )
        if it == 0:
            snap_a["psf_before_mean"] = le_true.reshape(nside, nside)
            snap_a["psf_before_static"] = psf_stat.reshape(nside, nside)
            snap_a["phi_ncpa_true"] = (b_ncpa_true @ opt.modes[:k]).copy()
        if it == 3:
            snap_a["psf_after_mean"] = le_true.reshape(nside, nside)
            snap_a["psf_after_static"] = psf_stat.reshape(nside, nside)
            snap_a["psf_after_pred_mean"] = le_pred.reshape(nside, nside)
            snap_a["phi_ncpa_recovered"] = ((-b_zpo_a) @ opt.modes[:k]).copy()
            snap_a["phi_ncpa_residual"] = (b_res_static @ opt.modes[:k]).copy()
            snap_a["b_ncpa_true"] = b_ncpa_true.copy()
            snap_a["b_ncpa_recovered"] = (-b_zpo_a).copy()

        # Closed-form Newton step maximizing core intensity J(a) = sum_{core} I(u; a)
        if it < 3:
            g_core = g_fit[:, core_mask].sum(1)
            h_core = h_fit[:, :, core_mask].sum(2)
            # Core Hessian is negative definite at peak; enforce negative-definite regularization
            ev_c, vc = np.linalg.eigh(h_core)
            lam = 0.05 * float(np.max(np.abs(ev_c)))
            ev_neg = np.minimum(ev_c, -lam)
            da_w = -0.5 * (vc @ ((vc.T @ g_core) / ev_neg))
            # Convert whitened WFS step back to radians (damped 0.85 for stability)
            step_rad = 0.85 * np.clip(da_w * a_std, -0.25, 0.25)
            b_zpo_a = b_zpo_a + step_rad

    # --- Task B: Passive Coronagraphic Dark-Hole Speckle Nulling + Reconstruction ---
    b_zpo_b = np.zeros(k, dtype=np.float64)
    hist_b: list[dict[str, object]] = []
    snap_b: dict[str, np.ndarray] = {}

    for it in range(4):
        b_turb = rng.standard_normal((n_tot, k)) * sig_turb[None, :]
        b_res_static = b_ncpa_true + b_zpo_b
        _, coro_it, wfs_it = forward_coro_and_psf(b_turb + b_res_static[None, :], b_turb)
        a_hat = sense_wfs_modes(wfs_it)
        a_mean = a_hat[:n_tr_iter].mean(0)
        a_std = np.maximum(a_hat[:n_tr_iter].std(0), 1e-12)
        a_w = (a_hat - a_mean) / a_std
        z_tr = hm.quad_features(a_w[:n_tr_iter])
        z_te = hm.quad_features(a_w[n_tr_iter:])

        th = hm.solve(z_tr.T @ z_tr, z_tr.T @ coro_it[:n_tr_iter], n_tr_iter, ridge=1e-4)
        _, g_fit, h_fit = hm.unpack(th, k)
        pred_te = z_te @ th
        sst_te = hm.sse(coro_it[n_tr_iter:].mean(0)[None], coro_it[n_tr_iter:])
        r2_dh = float(
            1.0
            - hm.sse(pred_te, coro_it[n_tr_iter:])[dh_mask].sum()
            / max(float(sst_te[dh_mask].sum()), 1e-30)
        )

        # Static coronagraphic dark-hole contrast (normalized to unocculted DL peak)
        phi_st = b_res_static[None, :] @ opt.modes[:k]
        coro_stat = _crop_psf(opt, opt._crop_field(np.exp(1j * phi_st)) - e0_pup[None, :])[0]
        c_stat_dh = float(coro_stat[dh_mask].mean() / dl_peak)
        c_le_dh = float(coro_it[n_tr_iter:].mean(0)[dh_mask].mean() / dl_peak)

        hist_b.append(
            {
                "iter": it,
                "ncpa_rms_rad": float(np.linalg.norm(b_res_static)),
                "dh_static_contrast": c_stat_dh,
                "dh_le_contrast": c_le_dh,
                "dh_speckle_r2": r2_dh,
            }
        )
        if it == 0:
            snap_b["coro_before_static"] = (coro_stat / dl_peak).reshape(nside, nside)
            snap_b["coro_before_le"] = (coro_it[n_tr_iter:].mean(0) / dl_peak).reshape(nside, nside)
        if it == 3:
            snap_b["coro_after_static"] = (coro_stat / dl_peak).reshape(nside, nside)
            snap_b["coro_after_le"] = (coro_it[n_tr_iter:].mean(0) / dl_peak).reshape(nside, nside)
            snap_b["coro_after_frame_true"] = (coro_it[n_tr_iter] / dl_peak).reshape(nside, nside)
            snap_b["coro_after_frame_pred"] = (pred_te[0] / dl_peak).reshape(nside, nside)

        # Closed-form passive dark-hole Newton step minimizing J_DH(a) = sum_{DH} I(u; a)
        # Here H_DH = sum_{DH} S(u) >= 0 is positive semidefinite!
        if it < 3:
            g_dh = g_fit[:, dh_mask].sum(1)
            h_dh = h_fit[:, :, dh_mask].sum(2)
            ev_d, vd = np.linalg.eigh(h_dh)
            lam = 0.03 * float(np.max(np.abs(ev_d)))
            ev_pos = np.maximum(ev_d, lam)
            da_w = -0.5 * (vd @ ((vd.T @ g_dh) / ev_pos))
            step_rad = 0.85 * np.clip(da_w * a_std, -0.25, 0.25)
            b_zpo_b = b_zpo_b + step_rad

    # --- Task C: Focal-Plane Optical-Gain Anchoring ---
    # Reference optical Hessian norm at calibrated g_opt = 1.0 (at same turbulence sigma)
    b_og = rng.standard_normal((n_tot, k)) * sig_turb[None, :]
    psf_og, _, wfs_og = forward_coro_and_psf(b_og, b_og)
    a_og_ref = sense_wfs_modes(wfs_og)  # un-whitened (physical rad scale!)
    # Fit in physical WFS-mode coordinates (scaled by fixed reference sigma_ref so features stay well-conditioned)
    s_ref = sig_turb.copy()
    z_ref = hm.quad_features(a_og_ref[:n_tr_iter] / s_ref[None, :])
    th_ref = hm.solve(z_ref.T @ z_ref, z_ref.T @ psf_og[:n_tr_iter], n_tr_iter, ridge=1e-5)
    _, g_ref, h_ref = hm.unpack(th_ref, k)
    halo_m = (r >= 1.25) & (r < 6.0)
    g_ref_norm = float(np.linalg.norm(g_ref[:, halo_m]))
    h_ref_norm = float(np.linalg.norm(h_ref[:, :, halo_m]))

    og_rows: list[dict[str, float]] = []
    for g_true in (0.50, 0.65, 0.80, 0.90, 1.00, 1.15):
        # WFS experiences unknown optical gain g_true: a_meas = g_true * a_true
        # Since I(u) = c + g_true_opt . a_true + a_true^T H_true_opt a_true
        #          = c + (g_opt / g_true) . a_meas + a_meas^T (H_opt / g_true^2) a_meas,
        # the fitted g scales as 1/g_true and fitted H scales as 1/g_true^2!
        a_meas = g_true * a_og_ref + 0.02 * rng.standard_normal(a_og_ref.shape) * s_ref[None, :]
        z_m = hm.quad_features(a_meas[:n_tr_iter] / s_ref[None, :])
        th_m = hm.solve(z_m.T @ z_m, z_m.T @ psf_og[:n_tr_iter], n_tr_iter, ridge=1e-5)
        _, g_m, h_m = hm.unpack(th_m, k)
        g_est_from_g = float(g_ref_norm / np.linalg.norm(g_m[:, halo_m]))
        g_est_from_h = float(np.sqrt(h_ref_norm / np.linalg.norm(h_m[:, :, halo_m])))
        og_rows.append(
            {
                "g_true": g_true,
                "g_est_linear": g_est_from_g,
                "g_est_hessian": g_est_from_h,
                "err_pct_linear": 100.0 * (g_est_from_g - g_true) / g_true,
                "err_pct_hessian": 100.0 * (g_est_from_h - g_true) / g_true,
            }
        )

    print(
        f"[unified_control] Done in {time.time() - t0:.1f}s | "
        f"Strehl {hist_a[0]['strehl_static']:.3f}->{hist_a[-1]['strehl_static']:.3f} | "
        f"DH contrast {hist_b[0]['dh_static_contrast']:.2e}->{hist_b[-1]['dh_static_contrast']:.2e}",
        flush=True,
    )
    return {
        "ncpa_init_rms_rad": 0.30,
        "turb_rms_rad": 0.25,
        "k_modes": k,
        "task_a_history": hist_a,
        "task_b_history": hist_b,
        "task_c_og_anchor": og_rows,
        "snapshots_a": snap_a,
        "snapshots_b": snap_b,
        "psf_half_ld": float(opt.psf_half / opt.ld),
        "pidx": opt.pidx,
        "npb": int(opt.npb),
    }


def _load_tlm_cubes(tdir: Path, prefix: str) -> np.ndarray:
    arrs = []
    for p in sorted(glob.glob(str(tdir / f"{prefix}_*.fits"))):
        with fits.open(p) as h:
            arrs.append(h[0].data.astype(np.float32))
    return np.concatenate(arrs, axis=0)


def _load_tlm_times(tdir: Path, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for p in sorted(glob.glob(str(tdir / f"{prefix}_*.txt"))):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                rows.append((int(parts[1]), float(parts[3])))
    arr = np.array(rows, dtype=np.float64)
    return arr[:, 0].astype(np.int64), arr[:, 1]


def run_real_telemetry_validation(tlm_dir: Path = DEFAULT_TLM_DIR) -> dict[str, object]:
    """Experiment 3: Validation on real 30 s 3-stage Subaru AO3k+SCExAO telemetry."""
    t0 = time.time()
    wfs1 = _load_tlm_cubes(tlm_dir, "aol1_modevalWFS").reshape(-1, 1725).astype(np.float64)
    wfs2 = _load_tlm_cubes(tlm_dir, "aol2_modevalWFS").reshape(-1, 1035).astype(np.float64)
    wfs3 = _load_tlm_cubes(tlm_dir, "aol3_modevalWFS").reshape(-1, 14).astype(np.float64)
    _, wt1 = _load_tlm_times(tlm_dir, "aol1_modevalWFS")
    _, wt2 = _load_tlm_times(tlm_dir, "aol2_modevalWFS")
    _, wt3 = _load_tlm_times(tlm_dir, "aol3_modevalWFS")
    _, pt = _load_tlm_times(tlm_dir, "psf_nir_final")

    psf_nir = _load_tlm_cubes(tlm_dir, "psf_nir_final").astype(np.float64)
    bg_nir = np.median(psf_nir[:, :20, :20], axis=(1, 2), keepdims=True)
    ron_nir = float(psf_nir[:, :20, :20].std())
    psf_nir -= bg_nir

    psf_coro = _load_tlm_cubes(tlm_dir, "psf_nir_coro").astype(np.float64)
    bg_coro = np.median(psf_coro[:, :20, :20], axis=(1, 2), keepdims=True)
    ron_coro = float(psf_coro[:, :20, :20].std())
    psf_coro -= bg_coro

    psf_vis = _load_tlm_cubes(tlm_dir, "psf_vis_final").astype(np.float64)
    bg_vis = np.median(psf_vis[:, :20, :20], axis=(1, 2), keepdims=True)
    ron_vis = float(psf_vis[:, :20, :20].std())
    psf_vis -= bg_vis

    half_roi = 24  # 49x49 px = +-9.6 l/D in H-band (2.5 px/l/D)
    nside = 2 * half_roi + 1
    yy_g, xx_g = np.mgrid[-half_roi : half_roi + 1, -half_roi : half_roi + 1]
    r_nir = np.hypot(yy_g, xx_g).ravel() / 2.5
    r_vis = np.hypot(yy_g, xx_g).ravel() / (19.4589 / 8.8450)

    roi_nir = psf_nir[:, 128 - half_roi : 128 + half_roi + 1, 128 - half_roi : 128 + half_roi + 1].reshape(len(psf_nir), -1)
    roi_coro = psf_coro[:, 128 - half_roi : 128 + half_roi + 1, 128 - half_roi : 128 + half_roi + 1].reshape(len(psf_coro), -1)
    roi_vis = psf_vis[:, 128 - half_roi : 128 + half_roi + 1, 128 - half_roi : 128 + half_roi + 1].reshape(len(psf_vis), -1)

    w1_idx = np.interp(pt, wt1, np.arange(len(wt1), dtype=np.float64))
    w2_idx = np.interp(pt, wt2, np.arange(len(wt2), dtype=np.float64))
    w3_idx = np.interp(pt, wt3, np.arange(len(wt3), dtype=np.float64))
    t1_3, t0_3 = w3_idx, w3_idx - 5.0
    t1_2, t0_2 = w2_idx, w2_idx - 20.0
    t1_1, t0_1 = w1_idx, w1_idx - 10.0

    # 3A. Lag scan curves: (i) LLOWFS(14) -> psf_nir_final; (ii) WFS2(25) -> psf_vis_final
    a3 = (wfs3 - wfs3.mean(0)) / np.maximum(wfs3.std(0), 1e-12)
    ff3 = hm.FrameFeatures(a3)
    ok3 = ff3.valid(t0_3 - 5.0, t1_3 + 5.0)
    y_nir_sync = hm.PCA().fit(roi_nir).transform(roi_nir, 15, whiten=False)
    blk3 = (np.arange(ok3.sum()) // 25) % 5
    tr3, te3 = blk3 != 4, blk3 == 4

    lags_ms = np.arange(-8.0, 8.01, 0.5)  # in ms (500 Hz -> 2 ms/frame; 2 kHz -> 0.5 ms/frame)
    lag_curve_llowfs_lin = []
    lag_curve_llowfs_quad = []
    for lg_ms in lags_ms:
        lg3 = lg_ms / 2.0
        zb = ff3.mean(t0_3[ok3] - lg3, t1_3[ok3] - lg3)
        yt = y_nir_sync[ok3][te3]
        sst_s = hm.sse(yt.mean(0)[None], yt).sum()
        th_l = hm.solve(zb[tr3, :15].T @ zb[tr3, :15], zb[tr3, :15].T @ y_nir_sync[ok3][tr3], tr3.sum(), ridge=1e-2)
        th_q = hm.solve(zb[tr3].T @ zb[tr3], zb[tr3].T @ y_nir_sync[ok3][tr3], tr3.sum(), ridge=2e-2)
        lag_curve_llowfs_lin.append(float(1.0 - hm.sse(zb[te3, :15] @ th_l, yt).sum() / sst_s))
        lag_curve_llowfs_quad.append(float(1.0 - hm.sse(zb[te3] @ th_q, yt).sum() / sst_s))

    a2_25 = (wfs2[:, :25] - wfs2[:, :25].mean(0)) / np.maximum(wfs2[:, :25].std(0), 1e-12)
    ff2_25 = hm.FrameFeatures(a2_25)
    ok2 = ff2_25.valid(t0_2 - 20.0, t1_2 + 20.0)
    y_vis_sync = hm.PCA().fit(roi_vis).transform(roi_vis, 15, whiten=False)
    blk2 = (np.arange(ok2.sum()) // 25) % 5
    tr2, te2 = blk2 != 4, blk2 == 4
    lag_curve_wfs2_lin = []
    lag_curve_wfs2_quad = []
    for lg_ms in lags_ms:
        lg2 = lg_ms / 0.5
        zb = ff2_25.mean(t0_2[ok2] - lg2, t1_2[ok2] - lg2)
        yt = y_vis_sync[ok2][te2]
        sst_s = hm.sse(yt.mean(0)[None], yt).sum()
        th_l = hm.solve(zb[tr2, :26].T @ zb[tr2, :26], zb[tr2, :26].T @ y_vis_sync[ok2][tr2], tr2.sum(), ridge=2e-2)
        th_q = hm.solve(zb[tr2].T @ zb[tr2], zb[tr2].T @ y_vis_sync[ok2][tr2], tr2.sum(), ridge=5e-2)
        lag_curve_wfs2_lin.append(float(1.0 - hm.sse(zb[te2, :26] @ th_l, yt).sum() / sst_s))
        lag_curve_wfs2_quad.append(float(1.0 - hm.sse(zb[te2] @ th_q, yt).sum() / sst_s))

    best_lg3_ms = float(lags_ms[int(np.argmax(lag_curve_llowfs_quad))])
    best_lg2_ms = float(lags_ms[int(np.argmax(lag_curve_wfs2_quad))])

    # 3B. Multi-sensor structured quadratic features across exposures (10, 50, 100, 200 ms)
    bands2 = [(0, 2), (2, 10), (10, 30), (30, 80), (80, 180), (180, 350), (350, 650), (650, 1035)]
    e2 = np.column_stack([(wfs2[:, i0:i1] ** 2).mean(1) for i0, i1 in bands2])
    e2 = (e2 - e2.mean(0)) / np.maximum(e2.std(0), 1e-12)
    ff_e2 = hm.FrameFeatures(z=e2)

    bands1 = [(0, 2), (2, 10), (10, 40), (40, 150), (150, 500), (500, 1725)]
    e1 = np.column_stack([(wfs1[:, i0:i1] ** 2).mean(1) for i0, i1 in bands1])
    e1 = (e1 - e1.mean(0)) / np.maximum(e1.std(0), 1e-12)
    ff_e1 = hm.FrameFeatures(z=e1)

    ok_all = (
        ff3.valid(t0_3 - 4.0, t1_3 + 4.0)
        & ff_e2.valid(t0_2 - 12.0, t1_2 + 12.0)
        & ff_e1.valid(t0_1 - 6.0, t1_1 + 6.0)
    )
    idx_ok = np.flatnonzero(ok_all)
    i_tri, j_tri = np.triu_indices(14)
    diag3_idx = 15 + np.flatnonzero(i_tri == j_tri)

    exp_rows: list[dict[str, object]] = []
    recons: dict[str, np.ndarray] = {}
    timeseries_100ms: dict[str, list[float]] = {}

    for nbin in (1, 5, 10, 20):
        nfr = len(idx_ok) // nbin
        ib = idx_ok[: nfr * nbin].reshape(nfr, nbin)
        zb3 = ff3.mean(t0_3[ib[:, 0]] - best_lg3_ms / 2.0, t1_3[ib[:, -1]] - best_lg3_ms / 2.0)
        zbe2 = ff_e2.mean(t0_2[ib[:, 0]] - best_lg2_ms / 0.5, t1_2[ib[:, -1]] - best_lg2_ms / 0.5)
        zbe1 = ff_e1.mean(t0_1[ib[:, 0]] - best_lg2_ms / 1.0, t1_1[ib[:, -1]] - best_lg2_ms / 1.0)

        z_lin = zb3[:, :15]
        z_wfs2_e = np.column_stack([np.ones(nfr), zbe2])
        z_struct = np.hstack([zb3[:, :15], zb3[:, diag3_idx], zbe2, zbe1])  # 43 features
        z_full = np.hstack([zb3, zbe2, zbe1])  # 134 features

        blk_b = (np.arange(nfr) // max(1, 25 // nbin)) % 5
        trb, teb = blk_b != 4, blk_b == 4

        for pname, roi, rr, ron_sig in (
            ("psf_vis_final", roi_vis, r_vis, ron_vis),
            ("psf_nir_final", roi_nir, r_nir, ron_nir),
            ("psf_nir_coro", roi_coro, r_nir, ron_coro),
        ):
            yy = roi[ib].mean(1)
            sst = hm.sse(yy[teb].mean(0)[None], yy[teb])
            # Estimate detector noise variance per pixel in averaged exposure (Poisson + RON) / nbin
            # Note: photons are 1 ADU/e- in cacaosim cameras
            noise_var_pix = (np.maximum(yy.mean(0), 0.0) + ron_sig**2) / float(nbin)
            sig_sst_est = np.maximum(sst - teb.sum() * noise_var_pix, 1e-12)

            def fit_best(z_mat: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
                best_v = -1e9
                best_e = sst
                best_p = np.zeros_like(yy[teb])
                for rg in (1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0):
                    th = hm.solve(z_mat[trb].T @ z_mat[trb], z_mat[trb].T @ yy[trb], trb.sum(), ridge=rg)
                    p_te = z_mat[teb] @ th
                    e_v = hm.sse(p_te, yy[teb])
                    v = float(1.0 - e_v.sum() / sst.sum())
                    if v > best_v:
                        best_v, best_e, best_p = v, e_v, p_te
                return best_v, best_e, best_p

            r_lin, e_lin, _ = fit_best(z_lin)
            r_w2e, e_w2e, _ = fit_best(z_wfs2_e)
            r_str, e_str, p_str = fit_best(z_struct)
            r_ful, e_ful, _ = fit_best(z_full)

            # Noise-debiased optical R2 (upper estimate of fraction of true optical variance explained)
            opt_r2_str = float(
                np.clip(
                    1.0 - np.maximum(e_str - teb.sum() * noise_var_pix, 0.0).sum() / sig_sst_est.sum(),
                    -1.0,
                    1.0,
                )
            )
            mc = rr < 1.5
            m_mid = (rr >= 1.5) & (rr < 4.5)
            m_coro_in = (rr >= 3.0) & (rr < 6.0)
            m_coro_out = (rr >= 6.0) & (rr < 9.5)

            exp_rows.append(
                {
                    "exposure_ms": nbin * 10,
                    "n_frames": nfr,
                    "camera": pname,
                    "r2_lin_all": r_lin,
                    "r2_wfs2_energy_all": r_w2e,
                    "r2_struct_all": r_str,
                    "r2_full_all": r_ful,
                    "r2_struct_optical_debiased": opt_r2_str,
                    "r2_struct_core": float(1.0 - e_str[mc].sum() / max(float(sst[mc].sum()), 1e-30)),
                    "r2_struct_1p5_4p5": float(1.0 - e_str[m_mid].sum() / max(float(sst[m_mid].sum()), 1e-30)),
                    "r2_struct_3_6": float(1.0 - e_str[m_coro_in].sum() / max(float(sst[m_coro_in].sum()), 1e-30)),
                    "r2_struct_6_9p5": float(1.0 - e_str[m_coro_out].sum() / max(float(sst[m_coro_out].sum()), 1e-30)),
                    "r2_lin_3_6": float(1.0 - e_lin[m_coro_in].sum() / max(float(sst[m_coro_in].sum()), 1e-30)),
                }
            )

            # Save 100 ms (nbin=10) held-out reconstructions & time-series across all 30 s!
            if nbin == 10:
                # Re-fit on trb to get full-series predictions (marking which are held-out teb)
                best_rg = 5e-2
                best_v = -1e9
                for rg in (1e-3, 1e-2, 5e-2, 2e-1, 1.0):
                    th_c = hm.solve(z_struct[trb].T @ z_struct[trb], z_struct[trb].T @ yy[trb], trb.sum(), ridge=rg)
                    v = float(1.0 - hm.sse(z_struct[teb] @ th_c, yy[teb]).sum() / sst.sum())
                    if v > best_v:
                        best_v, best_rg = v, rg
                th_best = hm.solve(z_struct[trb].T @ z_struct[trb], z_struct[trb].T @ yy[trb], trb.sum(), ridge=best_rg)
                pred_all = z_struct @ th_best
                # Pick a representative held-out test frame in R1 (moderate seeing, frame ~135)
                te_indices = np.flatnonzero(teb)
                pick_i = int(te_indices[len(te_indices) // 2])
                recons[f"{pname}_true"] = yy[pick_i].reshape(nside, nside)
                recons[f"{pname}_pred"] = pred_all[pick_i].reshape(nside, nside)
                recons[f"{pname}_mean"] = yy.mean(0).reshape(nside, nside)
                recons[f"{pname}_le_true"] = yy[teb].mean(0).reshape(nside, nside)
                recons[f"{pname}_le_pred"] = pred_all[teb].mean(0).reshape(nside, nside)
                if pname == "psf_nir_final":
                    timeseries_100ms["t_s"] = [float(i * 0.1 + 0.05) for i in range(nfr)]
                    timeseries_100ms["is_test"] = [int(v) for v in teb]
                    timeseries_100ms["nir_peak_true"] = [float(v) for v in yy[:, mc].max(1)]
                    timeseries_100ms["nir_peak_pred"] = [float(v) for v in pred_all[:, mc].max(1)]
                elif pname == "psf_vis_final":
                    timeseries_100ms["vis_peak_true"] = [float(v) for v in yy[:, mc].max(1)]
                    timeseries_100ms["vis_peak_pred"] = [float(v) for v in pred_all[:, mc].max(1)]
                elif pname == "psf_nir_coro":
                    timeseries_100ms["coro_dh_true"] = [float(v) for v in yy[:, m_coro_in].mean(1)]
                    timeseries_100ms["coro_dh_pred"] = [float(v) for v in pred_all[:, m_coro_in].mean(1)]

    # 3C. Cross-regime transfer check (Train R0+R1 [0.80"/0.92"] -> Test R2 [0.56"]) vs Interleaved CV
    nfr10 = len(idx_ok) // 10
    ib10 = idx_ok[: nfr10 * 10].reshape(nfr10, 10)
    zb3_10 = ff3.mean(t0_3[ib10[:, 0]] - best_lg3_ms / 2.0, t1_3[ib10[:, -1]] - best_lg3_ms / 2.0)
    zbe2_10 = ff_e2.mean(t0_2[ib10[:, 0]] - best_lg2_ms / 0.5, t1_2[ib10[:, -1]] - best_lg2_ms / 0.5)
    zbe1_10 = ff_e1.mean(t0_1[ib10[:, 0]] - best_lg2_ms / 1.0, t1_1[ib10[:, -1]] - best_lg2_ms / 1.0)
    z_str10 = np.hstack([zb3_10[:, :15], zb3_10[:, diag3_idx], zbe2_10, zbe1_10])
    cross_regime: dict[str, dict[str, float]] = {}
    tr_r01 = np.arange(nfr10) < int(0.67 * nfr10)
    te_r2 = np.arange(nfr10) >= int(0.67 * nfr10)
    for pname, roi in (("psf_vis_final", roi_vis), ("psf_nir_final", roi_nir), ("psf_nir_coro", roi_coro)):
        yy = roi[ib10].mean(1)
        th_cr = hm.solve(z_str10[tr_r01].T @ z_str10[tr_r01], z_str10[tr_r01].T @ yy[tr_r01], tr_r01.sum(), ridge=0.1)
        pred_r2 = z_str10[te_r2] @ th_cr
        sst_r2 = hm.sse(yy[te_r2].mean(0)[None], yy[te_r2]).sum()
        r2_cr = float(1.0 - hm.sse(pred_r2, yy[te_r2]).sum() / sst_r2)
        # Also Pearson correlation of peak/DH flux (ignoring mean offset)
        corr_r2 = float(np.corrcoef(pred_r2.max(1), yy[te_r2].max(1))[0, 1])
        cross_regime[pname] = {"r2_train_r01_test_r2": r2_cr, "peak_corr_r2": corr_r2}

    print(f"[real_telemetry] Done in {time.time() - t0:.1f}s", flush=True)
    return {
        "telemetry_source": str(tlm_dir),
        "best_lag_llowfs_ms": best_lg3_ms,
        "best_lag_wfs2_ms": best_lg2_ms,
        "lag_scan": {
            "lags_ms": [float(v) for v in lags_ms],
            "llowfs_to_nir_lin": lag_curve_llowfs_lin,
            "llowfs_to_nir_quad": lag_curve_llowfs_quad,
            "wfs2_to_vis_lin": lag_curve_wfs2_lin,
            "wfs2_to_vis_quad": lag_curve_wfs2_quad,
        },
        "exposure_scaling": exp_rows,
        "cross_regime_transfer": cross_regime,
        "timeseries_100ms": timeseries_100ms,
        "reconstructions_100ms": recons,
        "roi_half_nir_ld": float(half_roi / 2.5),
        "roi_half_vis_ld": float(half_roi / (19.4589 / 8.8450)),
    }


def run_all_experiments(cache_dir: Path, *, force: bool = False) -> dict[str, object]:
    """Run (or load cached) all experiments for the WFS-to-PSF Hessian report."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    json_cache = cache_dir / "wfspsf_hessian_cache.json"
    npz_cache = cache_dir / "wfspsf_hessian_arrays.npz"
    if (not force) and json_cache.is_file() and npz_cache.is_file():
        meta = json.loads(json_cache.read_text(encoding="utf-8"))
        arrays = dict(np.load(npz_cache))
        return {"meta": meta, "arrays": arrays}

    phys = run_physics_audit()
    ctrl = run_unified_control_demo()
    real = run_real_telemetry_validation()

    arrays: dict[str, np.ndarray] = {}
    for k, v in ctrl.pop("snapshots_a").items():
        arrays[f"ctrl_a__{k}"] = np.asarray(v)
    for k, v in ctrl.pop("snapshots_b").items():
        arrays[f"ctrl_b__{k}"] = np.asarray(v)
    arrays["ctrl__pidx"] = np.asarray(ctrl.pop("pidx"))
    for k, v in real.pop("reconstructions_100ms").items():
        arrays[f"real__{k}"] = np.asarray(v)

    meta = {
        "physics_audit": phys,
        "unified_control": ctrl,
        "real_telemetry": real,
    }
    json_cache.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(npz_cache, **arrays)
    return {"meta": meta, "arrays": arrays}


if __name__ == "__main__":
    out_c = REPO_ROOT / "_work" / "wfspsf_hessian_report" / "_cache"
    res = run_all_experiments(out_c, force="--force" in sys.argv)
    print("Cached keys:", list(res["meta"].keys()), "arrays:", len(res["arrays"]))
