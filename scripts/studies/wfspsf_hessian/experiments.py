#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Non-Modulated SCExAO Pyramid WFS (`mod = 0 lambda/D`, full whitened `Int` mode only)
Two-Channel Real+Imaginary WFS-to-PSF Study (`I = (A_0 + e_R^T a)^2 + (e_I^T a)^2`).

Study conventions (no modulated pyramid, no classical normalized slopes):
  - Subaru 7.95 m Nasmyth-IR pupil (`cobs = 0.307`, 4 offset-V spiders @ +-51.75 deg)
  - SCExAO Stage-2 close-packed 120x120 non-modulated Vis PyWFS (`pad_factor = 2`, `pup_sep = 0.50`,
    3.75 px inter-pupil gap + central diffraction diamond; r = 0.9990 vs `pyrwfs_ref_stg2.fits`)
  - Full `1/sqrt(I_ref)` photon-whitened intensity frames (`Int` mode) -> PCA modal state `a(t)`
  - Two-channel focal-plane field model (`2K + 1` real parameters per pixel):
        E_R(u, t) = A_0(u) + e_R(u)^T a(t),   E_I(u, t) = e_I(u)^T a(t)
        I(u, t)   = E_R(u, t)^2 + E_I(u, t)^2
    learned via Stage 1 Stein spectral initialization + Stage 2 Levenberg-Marquardt
  - SCExAO science focal plane (`2.50 px / (lambda/D)`) + real 170 um Nanoscribe IP-S
    transparent cone-on-pedestal coronagraph (`1.82 lambda/D` radius @ f/28.33, `n_mft = 96`)
  - Real 30 s unmodulated 3-stage live DEFAULT Subaru AO3k + SCExAO GPU HIL telemetry validation
    (`ao3k_scexao_2stage_fourier_rnull_mopt`: Cal-FFT-GN R_null + Track-B dm-fourier + modalopt +
    CMODES + closed-loop 20 mm reflective-Lyot LLOWFS).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from astropy.io import fits
import numpy as np
from scipy.signal import lfilter

REPO_ROOT = Path(__file__).resolve().parents[3]
ALGO_DIR = REPO_ROOT / "algo" / "wfspsf_hessian"
DEFAULT_TELEM_DIR = REPO_ROOT / "_work" / "ao3k_scexao_2stage_fourier_rnull_mopt" / "telemetry"
DEFAULT_CACHE_DIR = REPO_ROOT / "_work" / "wfspsf_hessian_report" / "_cache"

if str(ALGO_DIR) not in sys.path:
    sys.path.insert(0, str(ALGO_DIR))

import hessmodel as hm  # noqa: E402
from .gric_local import (  # noqa: E402
    benchmark_gric_realtime,
    build_gric_key,
    cluster_gric_populated,
    fit_gric_atlas,
    gric_version,
    predict_gric_atlas,
)
from .scexao_optics import FastPCA, SCExAOOptics  # noqa: E402
from .two_channel import (  # noqa: E402
    _limit_blas_threads,
    benchmark_realtime_inference,
    fit_two_channel,
    predict_two_channel,
    two_channel_region_quad,
)


# ---------------------------------------------------------------------------
# Shared math helpers
# ---------------------------------------------------------------------------


def _mode_sigmas(k: int, rms_val: float, exponent: float = 5.0 / 6.0) -> np.ndarray:
    s = np.arange(1, k + 1, dtype=np.float64) ** (-exponent)
    return s * (rms_val / float(np.linalg.norm(s)))


def _zone_r2(err_px: np.ndarray, sst_px: np.ndarray, r: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, lo, hi in (
        ("core", 0.0, 1.25),
        ("1.25-4", 1.25, 4.0),
        ("4-8", 4.0, 8.0),
        (">8", 8.0, 1e9),
        ("all", 0.0, 1e9),
    ):
        m = (r >= lo) & (r < hi)
        denom = float(sst_px[m].sum())
        out[name] = float(1.0 - float(err_px[m].sum()) / denom) if denom > 1e-30 else 0.0
    return out


def _add_photon_noise(wfs: np.ndarray, nph: float, rng: np.random.Generator) -> np.ndarray:
    if nph <= 0.0:
        return wfs.astype(np.float32, copy=True)
    return (rng.poisson(np.maximum(wfs, 0.0) * nph) / nph).astype(np.float32)


def _whiten_poisson(wfs: np.ndarray, w_ref_mean: np.ndarray) -> np.ndarray:
    """Eq. (10) unsupervised photon-noise whitening: `(w - <w>) / sqrt(max(<w>, eps))`."""
    inv_sq = (1.0 / np.sqrt(np.maximum(w_ref_mean.astype(np.float64), 1e-6))).astype(np.float32)
    return (wfs - w_ref_mean.astype(np.float32)[None, :]) * inv_sq[None, :]


def _fast_quad_solve(
    z_tr: np.ndarray, y_tr: np.ndarray, ridge: float, *, g_pre: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Float32 BLAS sgemm -> float64 Cholesky solve (matches `hessmodel.QuadFit`, ~4x faster)."""
    z32 = np.ascontiguousarray(z_tr, dtype=np.float32)
    g = (z32.T @ z32).astype(np.float64) if g_pre is None else g_pre
    if np.iscomplexobj(y_tr):
        yr = (z32.T @ np.ascontiguousarray(y_tr.real, dtype=np.float32)).astype(np.float64)
        yi = (z32.T @ np.ascontiguousarray(y_tr.imag, dtype=np.float32)).astype(np.float64)
        th_r = hm.solve(g, yr, len(z32), ridge=ridge)
        th_i = hm.solve(g, yi, len(z32), ridge=ridge)
        return th_r + 1j * th_i, g
    r_mat = (z32.T @ np.ascontiguousarray(y_tr, dtype=np.float32)).astype(np.float64)
    return hm.solve(g, r_mat, len(z32), ridge=ridge), g


def _fit_eval_quad(
    a_tr: np.ndarray,
    y_tr: np.ndarray,
    a_te: np.ndarray,
    y_te: np.ndarray,
    r: np.ndarray,
    *,
    ridge: float = 1e-4,
    return_pred: bool = False,
) -> tuple[dict[str, float], np.ndarray | None]:
    z_tr = hm.quad_features(a_tr)
    z_te = hm.quad_features(a_te)
    th, _ = _fast_quad_solve(z_tr, y_tr, ridge=ridge)
    pred = (z_te.astype(np.float32) @ th.astype(np.float32)).astype(np.float64)
    err = hm.sse(pred, y_te)
    sst = hm.sse(y_te.mean(0)[None], y_te)
    res = _zone_r2(err, sst, r)
    return res, (pred if return_pred else None)


def _fit_eval_lin(
    a_tr: np.ndarray,
    y_tr: np.ndarray,
    a_te: np.ndarray,
    y_te: np.ndarray,
    r: np.ndarray,
    *,
    ridge: float = 1e-6,
) -> dict[str, float]:
    x_tr = np.column_stack([np.ones(len(a_tr)), a_tr])
    x_te = np.column_stack([np.ones(len(a_te)), a_te])
    g = x_tr.T @ x_tr
    g[1:, 1:] += ridge * len(a_tr) * np.eye(a_tr.shape[1])
    w = np.linalg.solve(g, x_tr.T @ y_tr)
    pred = x_te @ w
    return _zone_r2(hm.sse(pred, y_te), hm.sse(y_te.mean(0)[None], y_te), r)


def _linear_state_r2(
    a_tr: np.ndarray,
    a_te: np.ndarray,
    b_tr: np.ndarray,
    b_te: np.ndarray,
    km: int,
    ridge: float = 1e-5,
) -> tuple[float, float, float]:
    """Held-out linear recoverability R^2 of real (b_m), imag (b_n), and joint (b_m, b_n) states."""
    k_in = a_tr.shape[1]
    xl = np.column_stack([np.ones(len(a_tr)), a_tr])
    xt = np.column_stack([np.ones(len(a_te)), a_te])
    g = xl.T @ xl
    g[1:, 1:] += ridge * len(a_tr) * np.eye(k_in)
    w = np.linalg.solve(g, xl.T @ b_tr)
    bh = xt @ w

    def _r2(bt: np.ndarray, bp: np.ndarray) -> float:
        den = float(((bt - bt.mean(0)) ** 2).sum())
        return float(1.0 - float(((bt - bp) ** 2).sum()) / max(den, 1e-30))

    return _r2(b_te[:, :km], bh[:, :km]), _r2(b_te[:, km:], bh[:, km:]), _r2(b_te, bh)


def _psf_guided_pls_basis(
    w_tr: np.ndarray, psf_tr: np.ndarray, k_out: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Passive PSF-guided PLS/CCA mode ranking."""
    w_mean = w_tr.mean(0, dtype=np.float64)
    w_c = (w_tr - w_mean.astype(np.float32)[None, :]).astype(np.float32)
    pca_w = FastPCA().fit(w_c, k_max=k_out)
    u_w = pca_w.transform(w_c, k_out)
    pca_p = FastPCA().fit(psf_tr.astype(np.float32), k_max=30)
    u_p = pca_p.transform(psf_tr.astype(np.float32), 30)
    cov_wp = (u_w.T @ u_p) / float(len(u_w))
    u_s, _, _ = np.linalg.svd(cov_wp, full_matrices=False)
    basis_w = (pca_w.basis[:k_out].T / pca_w.std[:k_out][None, :]) @ u_s
    z_tr = w_c @ basis_w.astype(np.float32)
    z_std = np.maximum(z_tr.std(0, dtype=np.float64), 1e-12)
    return w_mean, basis_w.astype(np.float64), z_std


def _ideal_coro_amp_phase_field_r2(
    opt: SCExAOOptics,
    bm_tr: np.ndarray,
    bn_tr: np.ndarray,
    bm_te: np.ndarray,
    bn_te: np.ndarray,
    modes_m: np.ndarray,
    modes_n: np.ndarray,
    alpha0: np.ndarray,
    phi0: np.ndarray,
) -> tuple[dict[str, float], dict[str, float]]:
    """Ideal Subaru coronagraph (`E - E_mean`) with joint amp+phase: Rank-2 `|E1|^2` vs `quad2`."""
    mm32 = np.ascontiguousarray(modes_m.astype(np.float32))
    mn32 = np.ascontiguousarray(modes_n.astype(np.float32))
    a0 = alpha0.astype(np.float32)
    p0 = phi0.astype(np.float32)
    sc = np.float32(np.sqrt(opt.psf_norm))

    def _pup_batch(bm_b: np.ndarray, bn_b: np.ndarray) -> np.ndarray:
        nb = len(bm_b)
        amp = np.maximum(1.0 + a0[None, :] + bm_b.astype(np.float32) @ mm32, 0.0)
        phi = p0[None, :] + bn_b.astype(np.float32) @ mn32
        ef = np.zeros((nb, opt.nwf * opt.nwf), dtype=np.complex64)
        ef[:, opt.pidx] = (amp * opt.pamp[None, :]) * np.exp(1j * phi)
        return ef.reshape(nb, opt.nwf, opt.nwf)

    def _foc_field(
        bm_a: np.ndarray, bn_a: np.ndarray, e_mean: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        nb = len(bm_a)
        if e_mean is None:
            es = np.zeros((opt.nwf, opt.nwf), dtype=np.complex128)
            for i0 in range(0, nb, 256):
                es += _pup_batch(bm_a[i0 : i0 + 256], bn_a[i0 : i0 + 256]).sum(0)
            e_mean = (es / float(nb)).astype(np.complex64)
        ef = np.empty((nb, opt.npsf), dtype=np.complex64)
        for i0 in range(0, nb, 256):
            i1 = min(nb, i0 + 256)
            e2 = _pup_batch(bm_a[i0:i1], bn_a[i0:i1]) - e_mean[None, :, :]
            fc = np.matmul(np.matmul(opt._mft_sci, e2), opt._mft_sci_t) * sc
            ef[i0:i1] = fc.reshape(i1 - i0, -1)
        return ef, e_mean

    ef_tr, em = _foc_field(bm_tr, bn_tr)
    ef_te, _ = _foc_field(bm_te, bn_te, e_mean=em)
    coro_te = (ef_te.real**2 + ef_te.imag**2).astype(np.float64)
    b_tr = np.hstack([bm_tr, bn_tr]).astype(np.float64)
    b_te = np.hstack([bm_te, bn_te]).astype(np.float64)
    sd = np.maximum(b_tr.std(0), 1e-12)
    a_tr = b_tr / sd[None, :]
    a_te = b_te / sd[None, :]
    sst = hm.sse(coro_te.mean(0)[None], coro_te)

    x1_tr = np.column_stack([np.ones(len(a_tr)), a_tr])
    x1_te = np.column_stack([np.ones(len(a_te)), a_te])
    w1 = np.linalg.solve(x1_tr.T @ x1_tr + 1e-6 * np.eye(x1_tr.shape[1]), x1_tr.T @ ef_tr)
    p1 = (np.abs(x1_te @ w1) ** 2).astype(np.float64)
    r2_rank2 = _zone_r2(hm.sse(p1, coro_te), sst, opt.psf_r)

    z_tr = hm.quad_features(a_tr)
    z_te = hm.quad_features(a_te)
    w2, _ = _fast_quad_solve(z_tr, ef_tr, ridge=1e-6)
    p2 = (np.abs(z_te.astype(np.float32) @ w2.astype(np.complex64)) ** 2).astype(np.float64)
    r2_quad2 = _zone_r2(hm.sse(p2, coro_te), sst, opt.psf_r)
    return r2_rank2, r2_quad2


def _coro_ar1_timeseries(
    n_tot: int,
    k: int,
    sigmas: np.ndarray,
    rng: np.random.Generator,
    tau_lo: float = 5.0,
    tau_hi: float = 1.5,
) -> np.ndarray:
    """Correlated AR(1) modal time series (tau = 5 fr low-order to 1.5 fr high-order)."""
    taus = np.geomspace(tau_lo, tau_hi, k)
    b = np.empty((n_tot, k), dtype=np.float64)
    for j in range(k):
        rho = float(np.exp(-1.0 / taus[j]))
        eps = rng.standard_normal(n_tot) * (sigmas[j] * np.sqrt(1.0 - rho * rho))
        b[:, j] = lfilter([1.0], [1.0, -rho], eps)
    return b


# ---------------------------------------------------------------------------
# 1. Core SCExAO Non-Modulated Complex-Field (Amp + Phase) Small-Aberration Study
# ---------------------------------------------------------------------------


def run_scexao_unmod_study(cache_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run all SCExAO close-packed non-modulated PyWFS experiments under the new E0-aligned
    real (m_k / amplitude) + imaginary (n_l / phase) formalism (Eqs. 1-20)."""
    t0 = time.time()
    n_workers = int(os.environ.get("TOY_NPROC", "8"))
    km, kn = 40, 40
    k_tot = km + kn  # 80 joint complex modes (40 real/amp m_k + 40 imag/phase n_l)
    opt0 = SCExAOOptics(mod_rad=0.0, kmodes=80, cache_dir=cache_dir, n_workers=n_workers)
    m_modes = opt0.modes[:km]
    n_modes = opt0.modes[:kn]
    r = opt0.psf_r
    c_idx = int(np.argmin(r))
    dl_flux = float(
        opt0.forward_complex(
            np.zeros((1, 1), dtype=np.float32), None, modes_m=m_modes[:1], want_psf=True, want_wfs=False
        )["psf"][0].sum()
    )

    # 1A. Joint Real (m_k, bound 2.0) + Imaginary (n_l, bound sqrt(2)) Fisher & CRLB Sensitivity (Eq. 9)
    eps = 1e-3
    bm_p = np.zeros((2 * km, km), dtype=np.float32)
    bn_p = np.zeros((2 * kn, kn), dtype=np.float32)
    for k in range(km):
        bm_p[k, k] = eps
        bm_p[km + k, k] = -eps
    for l in range(kn):
        bn_p[l, l] = eps
        bn_p[kn + l, l] = -eps

    def _joint_sens_stats(opt: SCExAOOptics, idx: np.ndarray) -> dict[str, Any]:
        wm = opt.forward_complex(bm_p, None, modes_m=m_modes, want_psf=False, want_wfs=True)["wfs"].astype(np.float64)
        wn = opt.forward_complex(None, bn_p, modes_n=n_modes, want_psf=False, want_wfs=True)["wfs"].astype(np.float64)
        wref = np.maximum(opt.wfs_ref_2d.ravel()[idx], 1e-12)
        jm = ((wm[:km, idx] - wm[km:, idx]) / (2.0 * eps)) / np.sqrt(wref)[None, :]
        jn = ((wn[:kn, idx] - wn[kn:, idx]) / (2.0 * eps)) / np.sqrt(wref)[None, :]
        sm_single = np.sqrt((jm**2).sum(1))
        sn_single = np.sqrt((jn**2).sum(1))
        # Joint Cramér-Rao Bound when simultaneously estimating ALL km amp + kn phase modes!
        j_all = np.vstack([jm, jn])
        cov_inv = np.linalg.inv(j_all @ j_all.T + 1e-12 * np.eye(k_tot))
        sm_crlb = 1.0 / np.sqrt(np.maximum(np.diag(cov_inv)[:km], 1e-18))
        sn_crlb = 1.0 / np.sqrt(np.maximum(np.diag(cov_inv)[km:], 1e-18))
        # Subspace cross-talk principal cosines between m and n blocks
        u_m, _, _ = np.linalg.svd(jm.T, full_matrices=False)
        u_n, _, _ = np.linalg.svd(jn.T, full_matrices=False)
        cross_sv = np.linalg.svd(u_m.T @ u_n, compute_uv=False)
        return {
            "nwfs_px": int(idx.size),
            "flux_frac": float(opt.wfs_ref_2d.ravel()[idx].sum()),
            "sm_single": [float(v) for v in sm_single],
            "sn_single": [float(v) for v in sn_single],
            "sm_crlb": [float(v) for v in sm_crlb],
            "sn_crlb": [float(v) for v in sn_crlb],
            "median_sm_single": float(np.median(sm_single)),
            "median_sn_single": float(np.median(sn_single)),
            "median_sm_crlb": float(np.median(sm_crlb)),
            "median_sn_crlb": float(np.median(sn_crlb)),
            "tip_sn_single": float(sn_single[0]),
            "tip_sn_crlb": float(sn_crlb[0]),
            "defocus_sn_single": float(sn_single[2]),
            "defocus_sm_single": float(sm_single[2]),
            "max_min_sn": float(sn_single.max() / max(sn_single.min(), 1e-9)),
            "max_min_sm": float(sm_single.max() / max(sm_single.min(), 1e-9)),
            "cross_cos_median": float(np.median(cross_sv)),
            "cross_cos_max": float(cross_sv.max()),
        }

    sens_mod0_full = _joint_sens_stats(opt0, opt0.mask_full_idx)
    sens_mod0_4pup = _joint_sens_stats(opt0, opt0.mask_4pup_idx)
    print(
        f"[scexao_e0] Joint CRLB (40m+40n): mod0_full s_m={sens_mod0_full['median_sm_crlb']:.3f} "
        f"s_n={sens_mod0_full['median_sn_crlb']:.3f} (TT={sens_mod0_full['tip_sn_crlb']:.3f}, "
        f"def_n={sens_mod0_full['defocus_sn_single']:.3f}, cross_cos={sens_mod0_full['cross_cos_median']:.3f}) | "
        f"mod0_4pup def_n={sens_mod0_4pup['defocus_sn_single']:.3f}",
        flush=True,
    )

    # 1B. Small-Aberration Joint Amplitude + Phase Scan (sigma_tot = 0.05..0.40, ratio sigma_m : sigma_n = 1 : 2)
    # Includes mild static complex NCPA (0.06 amp + 0.12 phase) so E0(u) has non-trivial complex phase everywhere!
    rng = np.random.default_rng(42)
    s_unit40 = _mode_sigmas(km, 1.0)
    b0_m = rng.standard_normal(km) * s_unit40
    b0_m *= 0.06 / float(np.linalg.norm(b0_m))
    b0_n = rng.standard_normal(kn) * s_unit40
    b0_n *= 0.12 / float(np.linalg.norm(b0_n))
    alpha0_pup = b0_m @ m_modes
    phi0_pup = b0_n @ n_modes
    e_pup0 = opt0.pamp.astype(np.complex128) * (1.0 + alpha0_pup) * np.exp(1j * phi0_pup)

    # Exact E0-aligned analytic decomposition (Eqs. 2-5) on both PSF and real 170 um IP-S Cone!
    dec_psf = opt0.e0_aligned_decomposition(m_modes, n_modes, e_pup0=e_pup0, use_lyot=False, return_matrices=False)
    dec_lyot = opt0.e0_aligned_decomposition(m_modes, n_modes, e_pup0=e_pup0, use_lyot=True, return_matrices=False)

    n_tr, n_te = 16000, 2000
    n_tot = n_tr + n_te
    xm_base = rng.standard_normal((n_tot, km))
    xn_base = rng.standard_normal((n_tot, kn))
    dh_lyot_m = (r >= 3.5) & (r <= 8.0)

    amp_rows: list[dict[str, Any]] = []
    cached_0p2: dict[str, np.ndarray] = {}
    cached_0p4: dict[str, np.ndarray] = {}

    for sig_tot in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        # sigma_m : sigma_n = 1 : 2  =>  sigma_m^2 + sigma_n^2 = sig_tot^2
        sig_m = sig_tot / np.sqrt(5.0)
        sig_n = 2.0 * sig_tot / np.sqrt(5.0)
        bm = (xm_base * (sig_m * s_unit40)[None, :]).astype(np.float32)
        bn = (xn_base * (sig_n * s_unit40)[None, :]).astype(np.float32)
        b_all = np.hstack([bm, bn]).astype(np.float64)
        a_oracle = np.hstack([xm_base, xn_base])

        # (i) Exact Eq. (1) Complex Field forward propagation
        out_cx = opt0.forward_complex(
            bm, bn, modes_m=m_modes, modes_n=n_modes, e_pup0=e_pup0, want_psf=True, want_wfs=True, want_lyot=True
        )
        psf_cx = out_cx["psf"].astype(np.float64)
        lyot_cx = out_cx["lyot"].astype(np.float64)
        w0_cx = out_cx["wfs"]

        # Exact Eq. (3) verification (A0 + dE_par)^2 + dE_perp^2 AND Co-linear only (A0 + dE_par)^2!
        bm_te64, bn_te64 = bm[n_tr:].astype(np.float64), bn[n_tr:].astype(np.float64)
        bm_tr64, bn_tr64 = bm[:n_tr].astype(np.float64), bn[:n_tr].astype(np.float64)

        def _e0_exact_and_colin(dec: dict[str, np.ndarray], y_tr: np.ndarray, y_te: np.ndarray, msk: np.ndarray) -> tuple[float, float, float]:
            dep_te = bm_te64 @ dec["M_par"][:, msk] + bn_te64 @ dec["N_par"][:, msk]
            deq_te = bm_te64 @ dec["M_perp"][:, msk] + bn_te64 @ dec["N_perp"][:, msk]
            a0 = dec["A0"][None, msk]
            y_exact = (a0 + dep_te) ** 2 + deq_te**2
            # Co-linear only (A0 + dE_par)^2 + E[dE_perp^2] (K+1 params/px!)
            deq_tr = bm_tr64 @ dec["M_perp"][:, msk] + bn_tr64 @ dec["N_perp"][:, msk]
            y_colin = (a0 + dep_te) ** 2 + np.mean(deq_tr**2, axis=0, keepdims=True)
            # Pure linear c_mean + 2 A0 dE_par
            y_lin = y_tr[:, msk].mean(0, keepdims=True) + 2.0 * a0 * dep_te
            sst = float(hm.sse(y_te[:, msk].mean(0)[None], y_te[:, msk]).sum())
            return (
                float(1.0 - float(hm.sse(y_lin, y_te[:, msk]).sum()) / max(sst, 1e-30)),
                float(1.0 - float(hm.sse(y_colin, y_te[:, msk]).sum()) / max(sst, 1e-30)),
                float(1.0 - float(hm.sse(y_exact, y_te[:, msk]).sum()) / max(sst, 1e-30)),
            )

        _, colin_psf_4_8, exact_psf_4_8 = _e0_exact_and_colin(dec_psf, psf_cx[:n_tr], psf_cx[n_tr:], (r >= 4.0) & (r < 8.0))
        _, colin_lyot, exact_lyot = _e0_exact_and_colin(dec_lyot, lyot_cx[:n_tr], lyot_cx[n_tr:], dh_lyot_m)

        # SCExAO mod=0 PyWFS whitened PCA on Eq. (1) complex field
        w0_cx_wh = _whiten_poisson(w0_cx, w0_cx[:n_tr].mean(0))
        pca_cx = FastPCA().fit(w0_cx_wh[:n_tr], k_max=85)
        a85_cx = pca_cx.transform(w0_cx_wh, 85)
        a80_cx = a85_cx[:, :k_tot]
        r2_bm_lin, r2_bn_lin, r2_joint_lin = _linear_state_r2(
            a80_cx[:n_tr], a80_cx[n_tr:], b_all[:n_tr], b_all[n_tr:], km
        )
        r2_cx_lin = _fit_eval_lin(a80_cx[:n_tr], psf_cx[:n_tr], a80_cx[n_tr:], psf_cx[n_tr:], r)
        # Reuse Gram matrix across PSF & Lyot solves for speed
        z_tr80 = hm.quad_features(a80_cx[:n_tr])
        z_te80 = hm.quad_features(a80_cx[n_tr:])
        th_p_cx, g_cx80 = _fast_quad_solve(z_tr80, psf_cx[:n_tr], ridge=1e-5)
        pred_p_cx = (z_te80.astype(np.float32) @ th_p_cx.astype(np.float32)).astype(np.float64)
        r2_cx_k80 = _zone_r2(hm.sse(pred_p_cx, psf_cx[n_tr:]), hm.sse(psf_cx[n_tr:].mean(0)[None], psf_cx[n_tr:]), r)
        r2_cx_k85, _ = _fit_eval_quad(a85_cx[:n_tr], psf_cx[:n_tr], a85_cx[n_tr:], psf_cx[n_tr:], r, ridge=1e-5)
        th_ly_cx, _ = _fast_quad_solve(z_tr80, lyot_cx[:n_tr, dh_lyot_m], ridge=1e-5, g_pre=g_cx80)
        sst_ly_cx = hm.sse(lyot_cx[n_tr:, dh_lyot_m].mean(0)[None], lyot_cx[n_tr:, dh_lyot_m]).sum()
        r2_lyot_cx = float(1.0 - hm.sse(z_te80 @ th_ly_cx, lyot_cx[n_tr:, dh_lyot_m]).sum() / max(float(sst_ly_cx), 1e-30))

        # (ii) Physical Eq. (7) Amp + Phase propagation: P * (1 + alpha0 + alpha) * exp(i (phi0 + phi))
        out_ap = opt0.forward_amp_phase(
            bm,
            bn,
            modes_amp=m_modes,
            modes_phi=n_modes,
            alpha0=alpha0_pup,
            phi0=phi0_pup,
            want_psf=True,
            want_wfs=True,
            want_lyot=True,
        )
        psf_ap = out_ap["psf"].astype(np.float64)
        lyot_ap = out_ap["lyot"].astype(np.float64)
        w0_ap = out_ap["wfs"]
        w0_ap_wh = _whiten_poisson(w0_ap, w0_ap[:n_tr].mean(0))
        a80_ap = FastPCA().fit(w0_ap_wh[:n_tr], k_max=k_tot).transform(w0_ap_wh, k_tot)
        z_ap_tr = hm.quad_features(a80_ap[:n_tr])
        z_ap_te = hm.quad_features(a80_ap[n_tr:])
        th_p_ap, g_ap80 = _fast_quad_solve(z_ap_tr, psf_ap[:n_tr], ridge=1e-5)
        pred_p_ap = (z_ap_te.astype(np.float32) @ th_p_ap.astype(np.float32)).astype(np.float64)
        r2_ap_k80 = _zone_r2(hm.sse(pred_p_ap, psf_ap[n_tr:]), hm.sse(psf_ap[n_tr:].mean(0)[None], psf_ap[n_tr:]), r)
        r2_ap_ora, _ = _fit_eval_quad(a_oracle[:n_tr], psf_ap[:n_tr], a_oracle[n_tr:], psf_ap[n_tr:], r, ridge=1e-5)
        th_ly_ap, _ = _fast_quad_solve(z_ap_tr, lyot_ap[:n_tr, dh_lyot_m], ridge=1e-5, g_pre=g_ap80)
        sst_ly_ap = hm.sse(lyot_ap[n_tr:, dh_lyot_m].mean(0)[None], lyot_ap[n_tr:, dh_lyot_m]).sum()
        r2_lyot_ap = float(1.0 - hm.sse(z_ap_te @ th_ly_ap, lyot_ap[n_tr:, dh_lyot_m]).sum() / max(float(sst_ly_ap), 1e-30))

        # Two-Channel (A_0, e_R, e_I) (2K+1 = 161 params/px) on physical amp+phase PSF & Lyot
        _, p_tc_ap, _ = fit_two_channel(a80_ap[:n_tr], psf_ap[:n_tr], ridge=1e-4, max_iter=15, n_workers=32)
        pred_tc_ap = predict_two_channel(a80_ap[n_tr:], p_tc_ap)
        r2_tc_k80 = _zone_r2(hm.sse(pred_tc_ap, psf_ap[n_tr:]), hm.sse(psf_ap[n_tr:].mean(0)[None], psf_ap[n_tr:]), r)
        _, p_tc_ly, _ = fit_two_channel(a80_ap[:n_tr], lyot_ap[:n_tr, dh_lyot_m], ridge=1e-4, max_iter=15, n_workers=32)
        pred_tc_ly = predict_two_channel(a80_ap[n_tr:], p_tc_ly)
        r2_lyot_tc = float(1.0 - hm.sse(pred_tc_ly, lyot_ap[n_tr:, dh_lyot_m]).sum() / max(float(sst_ly_ap), 1e-30))

        # (iii) Ideal Subaru coronagraph (E - E_mean) Rank-2 |E1|^2 vs quad2 on physical amp+phase
        r2_cr2, r2_cq2 = _ideal_coro_amp_phase_field_r2(
            opt0, bm[:n_tr], bn[:n_tr], bm[n_tr:], bn[n_tr:], m_modes, n_modes, alpha0_pup, phi0_pup
        )

        row = {
            "wf_rms_rad": sig_tot,
            "sigma_m_amp": float(sig_m),
            "sigma_n_phi": float(sig_n),
            "hband_nm": float(sig_n * 1650.0 / (2.0 * np.pi)),
            "vis_nm": float(sig_n * 750.0 / (2.0 * np.pi)),
            "marechal_strehl": float(np.exp(-(sig_tot**2))),
            "poisson_ceiling": float((sig_tot**2 / (np.exp(sig_tot**2) - 1.0)) ** 2),
            "wfs_mod0_r2_bm": r2_bm_lin,
            "wfs_mod0_r2_bn": r2_bn_lin,
            "wfs_mod0_linearity": r2_joint_lin,
            "e0_exact_psf_4_8": exact_psf_4_8,
            "e0_colin_psf_4_8": colin_psf_4_8,
            "e0_exact_lyot": exact_lyot,
            "e0_colin_lyot": colin_lyot,
            "lin": r2_cx_lin,
            "cx_mod0_k80": r2_cx_k80,
            "cx_mod0_k85": r2_cx_k85,
            "cx_lyot3ld_3p5_8": r2_lyot_cx,
            "ap_mod0_k80": r2_ap_k80,
            "tc_mod0_k80": r2_tc_k80,
            "ap_oracle_k80": r2_ap_ora,
            "ap_lyot3ld_3p5_8": r2_lyot_ap,
            "tc_lyot3ld_3p5_8": r2_lyot_tc,
            "coro_rank2": r2_cr2,
            "coro_quad2": r2_cq2,
        }
        amp_rows.append(row)
        print(
            f"[scexao_e0] sig_tot={sig_tot:.2f} (m={sig_m:.3f}, n={sig_n:.3f}) | "
            f"WFS R2(m/n)={r2_bm_lin:.4f}/{r2_bn_lin:.4f} | "
            f"Eq1 cx 4-8={r2_cx_k80['4-8']:.4f} (E0-exact={exact_psf_4_8:.4f}, colin={colin_psf_4_8:.4f}) | "
            f"Eq7 ap 4-8={r2_ap_k80['4-8']:.4f} Lyot={r2_lyot_ap:.4f} | "
            f"Coro R2={r2_cr2['4-8']:.3f} Q2={r2_cq2['4-8']:.3f}",
            flush=True,
        )
        if abs(sig_tot - 0.20) < 1e-6:
            cached_0p2 = {
                "bm": bm,
                "bn": bn,
                "b_all": b_all,
                "psf_ap": psf_ap,
                "lyot_ap": lyot_ap,
                "w0_ap": w0_ap,
            }
        if abs(sig_tot - 0.40) < 1e-6:
            cached_0p4 = {
                "bm": bm,
                "bn": bn,
                "b_all": b_all,
                "psf_ap": psf_ap,
                "w0_ap": w0_ap,
            }

    # 1C. Photon-Noise Scaling at sigma_tot = 0.20 (SCExAO mod=0 Int ONLY: Two-Channel Whitened vs Raw Int)
    bm02 = cached_0p2["bm"]
    bn02 = cached_0p2["bn"]
    b02_all = cached_0p2["b_all"]
    psf02 = cached_0p2["psf_ap"]
    lyot02 = cached_0p2["lyot_ap"]
    w0_02 = cached_0p2["w0_ap"]

    ph_rows: list[dict[str, Any]] = []
    for nph in (0.0, 1e6, 1e5, 3e4, 1e4, 3e3, 1e3):
        rng_p = np.random.default_rng(1000 + int(nph))
        wn0 = _add_photon_noise(w0_02, nph, rng_p)
        wn0_wh = _whiten_poisson(wn0, wn0[:n_tr].mean(0))

        def _eval_2ch(feats: np.ndarray) -> dict[str, float]:
            af = FastPCA().fit(feats[:n_tr], k_max=k_tot).transform(feats, k_tot)
            r2_m, r2_n, _ = _linear_state_r2(af[:n_tr], af[n_tr:], b02_all[:n_tr], b02_all[n_tr:], km, ridge=1e-4)
            _, p_p, _ = fit_two_channel(af[:n_tr], psf02[:n_tr], ridge=1e-4, max_iter=15, n_workers=32)
            pred_p = predict_two_channel(af[n_tr:], p_p)
            z_r2 = _zone_r2(hm.sse(pred_p, psf02[n_tr:]), hm.sse(psf02[n_tr:].mean(0)[None], psf02[n_tr:]), r)
            _, p_l, _ = fit_two_channel(af[:n_tr], lyot02[:n_tr, dh_lyot_m], ridge=1e-4, max_iter=15, n_workers=32)
            pred_l = predict_two_channel(af[n_tr:], p_l)
            sst_l = float(hm.sse(lyot02[n_tr:, dh_lyot_m].mean(0)[None], lyot02[n_tr:, dh_lyot_m]).sum())
            z_r2["lyot_3p5_8"] = float(1.0 - float(hm.sse(pred_l, lyot02[n_tr:, dh_lyot_m]).sum()) / max(sst_l, 1e-30))
            z_r2["r2_bm"] = r2_m
            z_r2["r2_bn"] = r2_n
            return z_r2

        r2_m0_2ch = _eval_2ch(wn0_wh)
        r2_m0_raw = _eval_2ch(wn0)
        ph_rows.append({"photons_per_frame": float(nph), "mod0_2ch": r2_m0_2ch, "mod0_raw": r2_m0_raw})
        print(
            f"[scexao_2ch] nph={nph:7.0e} | 2-Ch Whitened 1.25-4={r2_m0_2ch['1.25-4']:.3f} 4-8={r2_m0_2ch['4-8']:.3f} "
            f"(Raw Int 1.25-4={r2_m0_raw['1.25-4']:.3f})",
            flush=True,
        )

    # 1C-eff. Two-Channel Sample-Efficiency Curve (N_tr = 300..16,000, K = 80, mod=0 Int ONLY)
    bm04, bn04, b04_all = cached_0p4["bm"], cached_0p4["bn"], cached_0p4["b_all"]
    psf04, w0_04 = cached_0p4["psf_ap"], cached_0p4["w0_ap"]
    wn0_gal_lo = _add_photon_noise(w0_04, 1e5, np.random.default_rng(1000 + 100000))
    wn0_02_1e4 = _add_photon_noise(w0_02, 1e4, np.random.default_rng(1000 + 10000))
    sr_te_04 = psf04[n_tr:, c_idx] / (psf04[n_tr:].sum(axis=1) / dl_flux)
    sr_te_02 = psf02[n_tr:, c_idx] / (psf02[n_tr:].sum(axis=1) / dl_flux)

    sample_eff_rows: list[dict[str, Any]] = []
    for n_sub in (300, 500, 1000, 2000, 4000, 8000, 16000):
        wh4 = _whiten_poisson(wn0_gal_lo, wn0_gal_lo[:n_sub].mean(0))
        p4 = FastPCA().fit(wh4[:n_sub], k_max=k_tot)
        a4_tr, a4_te = p4.transform(wh4[:n_sub], k_tot), p4.transform(wh4[n_tr:], k_tot)
        t_s = time.time()
        _, par4, _ = fit_two_channel(a4_tr, psf04[:n_sub], ridge=1e-4, max_iter=15, n_workers=32)
        dt4 = time.time() - t_s
        pr4_2ch = predict_two_channel(a4_te, par4)
        z4_2ch = _zone_r2(hm.sse(pr4_2ch, psf04[n_tr:]), hm.sse(psf04[n_tr:].mean(0)[None], psf04[n_tr:]), r)
        sr4_2ch = pr4_2ch[:, c_idx] / (np.maximum(pr4_2ch.sum(axis=1), 1e-12) / dl_flux)
        z4_2ch["sr_mae_pp"] = float(100.0 * np.mean(np.abs(sr_te_04 - sr4_2ch)))
        z4_2ch["fit_time_s"] = float(dt4)

        wh2 = _whiten_poisson(wn0_02_1e4, wn0_02_1e4[:n_sub].mean(0))
        p2 = FastPCA().fit(wh2[:n_sub], k_max=k_tot)
        a2_tr, a2_te = p2.transform(wh2[:n_sub], k_tot), p2.transform(wh2[n_tr:], k_tot)
        _, par2, _ = fit_two_channel(a2_tr, psf02[:n_sub], ridge=1e-4, max_iter=15, n_workers=32)
        pr2_2ch = predict_two_channel(a2_te, par2)
        z2_2ch = _zone_r2(hm.sse(pr2_2ch, psf02[n_tr:]), hm.sse(psf02[n_tr:].mean(0)[None], psf02[n_tr:]), r)
        sr2_2ch = pr2_2ch[:, c_idx] / (np.maximum(pr2_2ch.sum(axis=1), 1e-12) / dl_flux)
        z2_2ch["sr_mae_pp"] = float(100.0 * np.mean(np.abs(sr_te_02 - sr2_2ch)))

        sample_eff_rows.append({"n_tr": int(n_sub), "s04_2ch": z4_2ch, "s02_2ch": z2_2ch})

    # 1C-bis. Realistic Low+Mid+High-Order WFE Gallery (sigma_tot = 0.40, 1e5 ph/fr), K-scaling & Real-Time Bench
    def _lin_r2(a_tr_i: np.ndarray, a_te_i: np.ndarray, y_tr_i: np.ndarray, y_te_i: np.ndarray) -> float:
        xl = np.column_stack([np.ones(len(a_tr_i)), a_tr_i])
        xt = np.column_stack([np.ones(len(a_te_i)), a_te_i])
        g = xl.T @ xl
        g[1:, 1:] += 1e-3 * len(a_tr_i) * np.eye(a_tr_i.shape[1])
        pr = xt @ np.linalg.solve(g, xl.T @ y_tr_i)
        den = float(((y_te_i - y_te_i.mean(0)) ** 2).sum())
        return float(1.0 - float(((y_te_i - pr) ** 2).sum()) / max(den, 1e-30))

    m_8_11 = (r >= 8.0) & (r < 11.6)
    halo_m_gal = (r >= 1.25) & (r < 10.0)
    rng_mh = np.random.default_rng(777)
    a0_mh, p0_mh, _, _ = opt0.make_realistic_ao_screens(1, 0.11, rng_mh, amp_to_phi_ratio=0.40, high_order_var_frac=0.05, f_ctrl_ld=10.0)
    alpha0_mh, phi0_mh = a0_mh[0], p0_mh[0]

    n_tr_g, n_te_g = 10000, 1500
    amp_g, phi_g, amp_in_g, phi_in_g = opt0.make_realistic_ao_screens(
        n_tr_g + n_te_g, 0.40, np.random.default_rng(101), amp_to_phi_ratio=0.35, high_order_var_frac=0.10, f_ctrl_ld=10.0, f_max_ld=28.0
    )
    out_g = opt0.forward_from_screens(amp_g, phi_g, alpha0=alpha0_mh, phi0=phi0_mh, want_psf=True, want_wfs=True, want_lyot=True)
    psf_g = out_g["psf"].astype(np.float64)
    lyot_g = out_g["lyot"].astype(np.float64)
    wfs_g = _add_photon_noise(out_g["wfs"], 1e5, np.random.default_rng(202))
    sr_te_g = psf_g[n_tr_g:, c_idx] / (psf_g[n_tr_g:].sum(axis=1) / dl_flux)
    pca_phi_in = FastPCA().fit(phi_in_g[:n_tr_g], k_max=120)
    y_phi_tr, y_phi_te = pca_phi_in.transform(phi_in_g[:n_tr_g], 120), pca_phi_in.transform(phi_in_g[n_tr_g:], 120)
    pca_amp_in = FastPCA().fit(amp_in_g[:n_tr_g], k_max=120)
    y_amp_tr, y_amp_te = pca_amp_in.transform(amp_in_g[:n_tr_g], 120), pca_amp_in.transform(amp_in_g[n_tr_g:], 120)
    w_ref_g = wfs_g[:n_tr_g].mean(0)
    w_wh_g = _whiten_poisson(wfs_g, w_ref_g)
    pca_g320 = FastPCA().fit(w_wh_g[:n_tr_g], k_max=320)
    sst_g_8_11 = float(hm.sse(psf_g[n_tr_g:, m_8_11].mean(0)[None], psf_g[n_tr_g:, m_8_11]).sum())
    sst_g_ly = float(hm.sse(lyot_g[n_tr_g:, dh_lyot_m].mean(0)[None], lyot_g[n_tr_g:, dh_lyot_m]).sum())

    k_scan_rows: list[dict[str, Any]] = []
    pred_2ch_gal: np.ndarray | None = None
    z_2ch_gal: dict[str, float] = {}
    rt_gal: dict[str, float] = {}
    sr_pred_2ch = np.zeros(n_te_g, dtype=np.float64)
    for k_try in (40, 80, 120, 160, 200, 240, 280, 320):
        ak_tr = pca_g320.transform(w_wh_g[:n_tr_g], k_try)
        ak_te = pca_g320.transform(w_wh_g[n_tr_g:], k_try)
        ridge_k = 1e-3 if k_try <= 160 else 2e-3
        t_k = time.time()
        _, pk, _ = fit_two_channel(ak_tr, psf_g[:n_tr_g], ridge=ridge_k, max_iter=15, n_workers=48)
        dt_k = time.time() - t_k
        pr_k = predict_two_channel(ak_te, pk)
        z_k = _zone_r2(hm.sse(pr_k, psf_g[n_tr_g:]), hm.sse(psf_g[n_tr_g:].mean(0)[None], psf_g[n_tr_g:]), r)
        r2_8_11 = float(1.0 - float(hm.sse(pr_k[:, m_8_11], psf_g[n_tr_g:, m_8_11]).sum()) / max(sst_g_8_11, 1e-30))
        sr_k = pr_k[:, c_idx] / (np.maximum(pr_k.sum(axis=1), 1e-12) / dl_flux)
        r2_phi_k = _lin_r2(ak_tr, ak_te, y_phi_tr, y_phi_te)
        r2_amp_k = _lin_r2(ak_tr, ak_te, y_amp_tr, y_amp_te)
        rt_k = benchmark_realtime_inference(wfs_g[n_tr_g:], w_ref_g, pca_g320.basis, pca_g320.std, pk, n_bench=1000)
        r2_ly_k = float("nan")
        if k_try in (80, 160, 200, 280):
            _, pk_l, _ = fit_two_channel(ak_tr, lyot_g[:n_tr_g, dh_lyot_m], ridge=ridge_k, max_iter=15, n_workers=48)
            r2_ly_k = float(1.0 - float(hm.sse(predict_two_channel(ak_te, pk_l), lyot_g[n_tr_g:, dh_lyot_m]).sum()) / max(sst_g_ly, 1e-30))
        k_scan_rows.append(
            {
                "k_modes": int(k_try),
                "params_per_px": int(2 * k_try + 1),
                **z_k,
                "8-11.6": r2_8_11,
                "lyot_3p5_8": r2_ly_k,
                "r2_phi_in": r2_phi_k,
                "r2_amp_in": r2_amp_k,
                "sr_mae_pp": float(100.0 * np.mean(np.abs(sr_te_g - sr_k))),
                "fit_time_s": float(dt_k),
                "ms_per_frame": float(rt_k["ms_per_frame"]),
                "rate_hz": float(rt_k["rate_hz"]),
                "mflops_per_frame": float(rt_k["mflops_per_frame"]),
            }
        )
        if k_try == 280:
            pred_2ch_gal = pr_k
            z_2ch_gal = {**z_k, "8-11.6": r2_8_11, "lyot_3p5_8": r2_ly_k, "r2_phi_in": r2_phi_k, "r2_amp_in": r2_amp_k}
            sr_pred_2ch = sr_k
            rt_gal = rt_k

    se_mh_rows: list[dict[str, Any]] = []
    for n_sub in (500, 1000, 2000, 4000, 7000, 10000):
        wh_s = _whiten_poisson(wfs_g, wfs_g[:n_sub].mean(0))
        pc_s = FastPCA().fit(wh_s[:n_sub], k_max=200)
        as_tr, as_te = pc_s.transform(wh_s[:n_sub], 200), pc_s.transform(wh_s[n_tr_g:], 200)
        ts = time.time()
        _, par_s, _ = fit_two_channel(as_tr, psf_g[:n_sub], ridge=2e-3, max_iter=15, n_workers=48)
        dts = time.time() - ts
        pr_s = predict_two_channel(as_te, par_s)
        zs = _zone_r2(hm.sse(pr_s, psf_g[n_tr_g:]), hm.sse(psf_g[n_tr_g:].mean(0)[None], psf_g[n_tr_g:]), r)
        r2_8s = float(1.0 - float(hm.sse(pr_s[:, m_8_11], psf_g[n_tr_g:, m_8_11]).sum()) / max(sst_g_8_11, 1e-30))
        srs = pr_s[:, c_idx] / (np.maximum(pr_s.sum(axis=1), 1e-12) / dl_flux)
        se_mh_rows.append({"n_tr": int(n_sub), **zs, "8-11.6": r2_8s, "sr_mae_pp": float(100.0 * np.mean(np.abs(sr_te_g - srs))), "fit_time_s": float(dts)})

    assert pred_2ch_gal is not None
    order_sr = np.argsort(sr_te_g)
    idx_g = np.array([order_sr[int(q * (n_te_g - 1))] for q in (0.04, 0.30, 0.68, 0.95)])
    ns = opt0.nside
    psf_mean_g = psf_g[n_tr_g:].mean(0)
    gal_samples = []
    for idx in idx_g:
        dev = float(((psf_g[n_tr_g + idx] - psf_mean_g) ** 2).sum())
        dev_h = float(((psf_g[n_tr_g + idx, halo_m_gal] - psf_mean_g[halo_m_gal]) ** 2).sum())
        gal_samples.append(
            {
                "frame_idx": int(idx),
                "sr_true": float(sr_te_g[idx]),
                "sr_pred_2ch": float(sr_pred_2ch[idx]),
                "r2_2ch": float(1.0 - float(((psf_g[n_tr_g + idx] - pred_2ch_gal[idx]) ** 2).sum()) / max(dev, 1e-30)),
                "r2_halo_2ch": float(1.0 - float(((psf_g[n_tr_g + idx, halo_m_gal] - pred_2ch_gal[idx, halo_m_gal]) ** 2).sum()) / max(dev_h, 1e-30)),
            }
        )
    sig_phi_g = 0.40 / np.sqrt(1.0 + 0.35**2)
    gallery_meta = {
        "wf_rms_rad": 0.40,
        "sigma_m_amp": float(0.35 * sig_phi_g),
        "sigma_n_phi": float(sig_phi_g),
        "f_ctrl_ld": 10.0,
        "f_max_ld": 28.0,
        "high_order_var_frac": 0.10,
        "photons_per_frame": 1e5,
        "n_tr": n_tr_g,
        "k_modes": 280,
        "params_per_px": 561,
        "mean_strehl": float(sr_te_g.mean()),
        "sr_mae_2ch_pp": float(100.0 * np.mean(np.abs(sr_te_g - sr_pred_2ch))),
        "two_channel": z_2ch_gal,
        "realtime": rt_gal,
        "k_scan": k_scan_rows,
        "samples": gal_samples,
    }
    gal_arrays: dict[str, np.ndarray] = {
        "gal__alpha": amp_g[n_tr_g + idx_g].astype(np.float32),
        "gal__phi": phi_g[n_tr_g + idx_g].astype(np.float32),
        "gal__pidx": opt0.pidx.copy(),
        "gal__psf_true": psf_g[n_tr_g + idx_g].reshape(-1, ns, ns).astype(np.float32),
        "gal__psf_mean": psf_mean_g.reshape(ns, ns).astype(np.float32),
        "gal__pred_2ch": pred_2ch_gal[idx_g].reshape(-1, ns, ns).astype(np.float32),
        "gal__wfs_mod0": wfs_g[n_tr_g + idx_g].reshape(-1, opt0.ncam, opt0.ncam).astype(np.float32),
        "gal__sr_true": sr_te_g[idx_g].astype(np.float32),
        "gal__sr_pred_2ch": sr_pred_2ch[idx_g].astype(np.float32),
    }

    # 1C-ter. WFE Breakdown Analysis (sigma_tot = 0.05 .. 1.80 rad, Strehl 99% -> 7%, Realistic Low+Mid+High WFE)
    n_tr_bd, n_te_bd = 6000, 800
    amp_u, phi_u, amp_in_u, phi_in_u = opt0.make_realistic_ao_screens(
        n_tr_bd + n_te_bd, 1.0, np.random.default_rng(303), amp_to_phi_ratio=0.35, high_order_var_frac=0.10, f_ctrl_ld=10.0, f_max_ld=28.0
    )
    pca_phi_u = FastPCA().fit(phi_in_u[:n_tr_bd], k_max=100)
    yp_u_tr, yp_u_te = pca_phi_u.transform(phi_in_u[:n_tr_bd], 100), pca_phi_u.transform(phi_in_u[n_tr_bd:], 100)
    pca_amp_u = FastPCA().fit(amp_in_u[:n_tr_bd], k_max=100)
    ya_u_tr, ya_u_te = pca_amp_u.transform(amp_in_u[:n_tr_bd], 100), pca_amp_u.transform(amp_in_u[n_tr_bd:], 100)
    bd_rows: list[dict[str, Any]] = []
    for sig_bd in (0.05, 0.15, 0.25, 0.40, 0.60, 0.80, 1.00, 1.25, 1.50, 1.80):
        out_b = opt0.forward_from_screens(
            amp_u * np.float32(sig_bd), phi_u * np.float32(sig_bd), alpha0=alpha0_mh, phi0=phi0_mh, want_psf=True, want_wfs=True, want_lyot=True
        )
        psf_b = out_b["psf"].astype(np.float64)
        ly_b = out_b["lyot"].astype(np.float64)
        wfs_cl = out_b["wfs"]
        wfs_ns = _add_photon_noise(wfs_cl, 1e5, np.random.default_rng(404 + int(round(sig_bd * 100))))
        sr_b = psf_b[n_tr_bd:, c_idx] / (psf_b[n_tr_bd:].sum(axis=1) / dl_flux)
        sst_b_8 = float(hm.sse(psf_b[n_tr_bd:, m_8_11].mean(0)[None], psf_b[n_tr_bd:, m_8_11]).sum())
        sst_b_ly = float(hm.sse(ly_b[n_tr_bd:, dh_lyot_m].mean(0)[None], ly_b[n_tr_bd:, dh_lyot_m]).sum())

        def _eval_bd_one(w_in: np.ndarray, rv: float) -> dict[str, float]:
            wh = _whiten_poisson(w_in, w_in[:n_tr_bd].mean(0))
            pc = FastPCA().fit(wh[:n_tr_bd], k_max=200)
            atr, ate = pc.transform(wh[:n_tr_bd], 200), pc.transform(wh[n_tr_bd:], 200)
            _, pp, _ = fit_two_channel(atr, psf_b[:n_tr_bd], ridge=rv, max_iter=15, n_workers=48)
            pr = predict_two_channel(ate, pp)
            zz = _zone_r2(hm.sse(pr, psf_b[n_tr_bd:]), hm.sse(psf_b[n_tr_bd:].mean(0)[None], psf_b[n_tr_bd:]), r)
            r2_8 = float(1.0 - float(hm.sse(pr[:, m_8_11], psf_b[n_tr_bd:, m_8_11]).sum()) / max(sst_b_8, 1e-30))
            sr_p = pr[:, c_idx] / (np.maximum(pr.sum(axis=1), 1e-12) / dl_flux)
            _, pl, _ = fit_two_channel(atr, ly_b[:n_tr_bd, dh_lyot_m], ridge=rv, max_iter=15, n_workers=48)
            r2_ly = float(1.0 - float(hm.sse(predict_two_channel(ate, pl), ly_b[n_tr_bd:, dh_lyot_m]).sum()) / max(sst_b_ly, 1e-30))
            return {
                **zz,
                "8-11.6": r2_8,
                "lyot_3p5_8": r2_ly,
                "sr_mae_pp": float(100.0 * np.mean(np.abs(sr_b - sr_p))),
                "wfs_r2_phi": _lin_r2(atr, ate, yp_u_tr, yp_u_te),
                "wfs_r2_amp": _lin_r2(atr, ate, ya_u_tr, ya_u_te),
            }

        sig_p = sig_bd / np.sqrt(1.0 + 0.35**2)
        bd_rows.append(
            {
                "wf_rms_rad": float(sig_bd),
                "sigma_phi_rad": float(sig_p),
                "sigma_amp": float(0.35 * sig_p),
                "hband_nm": float(sig_p * 1650.0 / (2.0 * np.pi)),
                "mean_strehl": float(sr_b.mean()),
                "marechal_strehl": float(np.exp(-(sig_bd**2))),
                "noisy_1e5": _eval_bd_one(wfs_ns, 2e-3),
                "noiseless": _eval_bd_one(wfs_cl, 1e-3),
            }
        )

    # 1D. Mode truncation at sigma_tot = 0.20 (K = 10..80, mod=0 Int ONLY: Two-Channel vs Oracle)
    w0_wh_c = _whiten_poisson(w0_02, w0_02[:n_tr].mean(0))
    a0_c = FastPCA().fit(w0_wh_c[:n_tr], k_max=k_tot).transform(w0_wh_c, k_tot)
    ora_inter = np.empty_like(a_oracle)
    ora_inter[:, 0::2] = xn_base
    ora_inter[:, 1::2] = xm_base

    trunc_rows: list[dict[str, Any]] = []
    for k_keep in (10, 20, 30, 40, 60, 80):
        _, p_o, _ = fit_two_channel(ora_inter[:n_tr, :k_keep], psf02[:n_tr], ridge=1e-4, max_iter=15, n_workers=32)
        ro = _zone_r2(hm.sse(predict_two_channel(ora_inter[n_tr:, :k_keep], p_o), psf02[n_tr:]), hm.sse(psf02[n_tr:].mean(0)[None], psf02[n_tr:]), r)
        _, p_tk, _ = fit_two_channel(a0_c[:n_tr, :k_keep], psf02[:n_tr], ridge=1e-4, max_iter=15, n_workers=32)
        r2ch = _zone_r2(hm.sse(predict_two_channel(a0_c[n_tr:, :k_keep], p_tk), psf02[n_tr:]), hm.sse(psf02[n_tr:].mean(0)[None], psf02[n_tr:]), r)
        trunc_rows.append({"k_kept": k_keep, "oracle": ro, "mod0_2ch": r2ch})

    # 1E. NEW Per-Pixel E0-Aligned Channel Decomposition (Eqs. 2-5): Rank-2 -> Rank-1 Residual S_perp!
    # Run isotropic joint complex excitation (K_m=20 amp + K_n=20 phase = 40 modes, static complex NCPA)
    # on BOTH Subaru PSF and real SCExAO 170 um IP-S cone coronagraph, PLUS a pure-phase comparison (Eq. 7)!
    km_ch, kn_ch = 20, 20
    k_ch = km_ch + kn_ch
    m_ch, n_ch = opt0.modes[:km_ch], opt0.modes[:kn_ch]
    dec_ch_psf = opt0.e0_aligned_decomposition(m_ch, n_ch, e_pup0=e_pup0, use_lyot=False, return_matrices=False)
    dec_ch_lyot = opt0.e0_aligned_decomposition(m_ch, n_ch, e_pup0=e_pup0, use_lyot=True, return_matrices=False)
    tay_ph40 = opt0.taylor_psf_and_channels(k=40)

    rng_ch = np.random.default_rng(77)
    n_ch_tr = 16000
    sig_iso = 0.18 / np.sqrt(float(k_ch))
    bm_ch = (rng_ch.standard_normal((n_ch_tr, km_ch)) * sig_iso).astype(np.float32)
    bn_ch = (rng_ch.standard_normal((n_ch_tr, kn_ch)) * sig_iso).astype(np.float32)
    b_ch_all = np.hstack([bm_ch, bn_ch]).astype(np.float64)
    fwd_ch = opt0.forward_complex(
        bm_ch, bn_ch, modes_m=m_ch, modes_n=n_ch, e_pup0=e_pup0, want_psf=True, want_wfs=True, want_lyot=True
    )
    w_ch_wh = _whiten_poisson(fwd_ch["wfs"], fwd_ch["wfs"].mean(0))
    a_ch = FastPCA().fit(w_ch_wh, k_max=k_ch).transform(w_ch_wh, k_ch)
    x_ch = np.column_stack([np.ones(n_ch_tr), a_ch])
    w_lin_ch = np.linalg.solve(x_ch.T @ x_ch + 1e-6 * np.eye(k_ch + 1), x_ch.T @ b_ch_all)
    b_ch_hat = x_ch @ w_lin_ch
    z_ch = hm.quad_features(b_ch_hat / sig_iso)

    def _analyze_e0_channels(
        y_img: np.ndarray,
        dec: dict[str, np.ndarray],
        r_lo: float,
        r_hi: float,
        n_sample: int = 420,
    ) -> dict[str, Any]:
        th, _ = _fast_quad_solve(z_ch, y_img, ridge=1e-5)
        c_fit, g_sc, h_sc = hm.unpack(th, k_ch)
        g_fit = g_sc / sig_iso
        h_fit = h_sc / (sig_iso * sig_iso)

        sel = np.flatnonzero((r >= r_lo) & (r <= r_hi) & (dec["c"] > 1e-10))
        sub = rng_ch.choice(sel, size=min(n_sample, len(sel)), replace=False)
        r_l, l1_h, l2_h, l3_h, l1_res, l2_res, cos_par, cos_perp = [], [], [], [], [], [], [], []
        for px in sub:
            cp_val = max(float(c_fit[px]), 1e-12)
            vp_fit = g_fit[:, px] / (2.0 * np.sqrt(cp_val))
            vp_true = dec["V_par"][:, px]
            cp = abs(float(np.dot(vp_fit, vp_true))) / max(
                float(np.linalg.norm(vp_fit) * np.linalg.norm(vp_true)), 1e-30
            )
            s_par_fit = np.outer(vp_fit, vp_fit)
            h_res = h_fit[:, :, px] - s_par_fit
            ev_h = np.linalg.eigvalsh(h_fit[:, :, px])[::-1]
            ev_r, vc_r = np.linalg.eigh(h_res)
            ev_r = ev_r[::-1]
            vc_r = vc_r[:, ::-1]
            vq_fit = vc_r[:, 0]
            vq_true = dec["V_perp"][:, px]
            cq = abs(float(np.dot(vq_fit, vq_true))) / max(float(np.linalg.norm(vq_true)), 1e-30)

            r_l.append(float(r[px]))
            l1_h.append(float(max(ev_h[0], 1e-12)))
            l2_h.append(float(max(ev_h[1], 1e-12)))
            l3_h.append(float(max(ev_h[2], 1e-12)))
            l1_res.append(float(max(ev_r[0], 1e-12)))
            l2_res.append(float(max(abs(ev_r[1]), 1e-12)))
            cos_par.append(cp)
            cos_perp.append(cq)
        return {
            "r_ld": r_l,
            "lam1_H": l1_h,
            "lam2_H": l2_h,
            "lam3_H": l3_h,
            "lam1_Sperp": l1_res,
            "lam2_Sperp": l2_res,
            "cos_vpar": cos_par,
            "cos_vperp": cos_perp,
            "median_cos_vpar": float(np.median(cos_par)),
            "p90_cos_vpar": float(np.percentile(cos_par, 90)),
            "median_cos_vperp": float(np.median(cos_perp)),
            "p90_cos_vperp": float(np.percentile(cos_perp, 90)),
            "_c_fit": c_fit,
            "_g_fit": g_fit,
            "_h_fit": h_fit,
        }

    ch_psf_raw = _analyze_e0_channels(fwd_ch["psf"].astype(np.float64), dec_ch_psf, 0.0, 10.5)
    ch_lyot_raw = _analyze_e0_channels(fwd_ch["lyot"].astype(np.float64), dec_ch_lyot, 3.5, 9.5)

    # Representative eigenvalue spectra at r = 4.5 l/D (PSF) and r = 5.0 l/D (Lyot):
    # Compare (1) exact complex-field H = S_par + S_perp (Rank 2), (2) passive H_fit (Rank 2 + tiny T_wfs),
    # (3) passive Rank-1 residual H_fit - g g^T / (4 c) (Rank 1!), and (4) pure-phase H = S + T (Eq. 7 negative T < 0!).
    px_4p5 = int(np.argmin(np.abs(r - 4.5)))
    px_5p0 = int(np.argmin(np.abs(r - 5.0)))
    h_p45 = ch_psf_raw["_h_fit"][:, :, px_4p5]
    gp_45 = ch_psf_raw["_g_fit"][:, px_4p5]
    cp_45 = max(float(ch_psf_raw["_c_fit"][px_4p5]), 1e-12)
    h_p45_res = h_p45 - np.outer(gp_45, gp_45) / (4.0 * cp_45)
    s_ex_p45 = np.outer(dec_ch_psf["V_par"][:, px_4p5], dec_ch_psf["V_par"][:, px_4p5]) + np.outer(
        dec_ch_psf["V_perp"][:, px_4p5], dec_ch_psf["V_perp"][:, px_4p5]
    )

    h_l50 = ch_lyot_raw["_h_fit"][:, :, px_5p0]
    gl_50 = ch_lyot_raw["_g_fit"][:, px_5p0]
    cl_50 = max(float(ch_lyot_raw["_c_fit"][px_5p0]), 1e-12)
    h_l50_res = h_l50 - np.outer(gl_50, gl_50) / (4.0 * cl_50)

    rep_spectra = {
        "psf4p5_exact_S": [float(v) for v in np.linalg.eigvalsh(s_ex_p45)[::-1]],
        "psf4p5_fit_H": [float(v) for v in np.linalg.eigvalsh(h_p45)[::-1]],
        "psf4p5_fit_Sperp": [float(v) for v in np.linalg.eigvalsh(h_p45_res)[::-1]],
        "psf4p5_purephase_H": [float(v) for v in np.linalg.eigvalsh(tay_ph40["H"][:, :, px_4p5])[::-1]],
        "lyot5p0_fit_H": [float(v) for v in np.linalg.eigvalsh(h_l50)[::-1]],
        "lyot5p0_fit_Sperp": [float(v) for v in np.linalg.eigvalsh(h_l50_res)[::-1]],
    }
    # Strip private arrays before JSON serialization
    ch_psf = {k: v for k, v in ch_psf_raw.items() if not k.startswith("_")}
    ch_lyot = {k: v for k, v in ch_lyot_raw.items() if not k.startswith("_")}
    channels_meta = {
        "psf": ch_psf,
        "lyot": ch_lyot,
        "rep_spectra": rep_spectra,
        "psf_1p25_8_cos_vpar": float(
            np.median([c for rv, c in zip(ch_psf["r_ld"], ch_psf["cos_vpar"]) if 1.25 <= rv <= 8.0])
        ),
        "psf_1p25_8_cos_vperp": float(
            np.median([c for rv, c in zip(ch_psf["r_ld"], ch_psf["cos_vperp"]) if 1.25 <= rv <= 8.0])
        ),
        "psf_1p25_8_p90_vperp": float(
            np.percentile([c for rv, c in zip(ch_psf["r_ld"], ch_psf["cos_vperp"]) if 1.25 <= rv <= 8.0], 90)
        ),
        "lyot_3p5_9_cos_vpar": ch_lyot["median_cos_vpar"],
        "lyot_3p5_9_cos_vperp": ch_lyot["median_cos_vperp"],
        "lyot_3p5_9_p90_vperp": ch_lyot["p90_cos_vperp"],
    }
    print(
        f"[scexao_e0] E0-Aligned Channels: PSF(1.25-8) cos(v_par)={channels_meta['psf_1p25_8_cos_vpar']:.4f}, "
        f"cos(v_perp)={channels_meta['psf_1p25_8_cos_vperp']:.4f} | "
        f"Lyot(3.5-9.5) cos(v_par)={channels_meta['lyot_3p5_9_cos_vpar']:.4f}, "
        f"cos(v_perp)={channels_meta['lyot_3p5_9_cos_vperp']:.4f}",
        flush=True,
    )

    # 1F. Correlated Joint Amp + Phase SCExAO mod=0 Time Series: Wiener Denoising (Eq. 20) & Self-Sync (Eq. 14)
    km_ts, kn_ts = 15, 15
    k_ts = km_ts + kn_ts
    n_ts_tr, n_ts_te = 20000, 4000
    n_ts_tot = n_ts_tr + n_ts_te
    rng_ts = np.random.default_rng(777)
    sig_m_ts = _mode_sigmas(km_ts, 0.20 / np.sqrt(5.0))
    sig_n_ts = _mode_sigmas(kn_ts, 0.40 / np.sqrt(5.0))
    bm_ts = _coro_ar1_timeseries(n_ts_tot, km_ts, sig_m_ts, rng_ts, tau_lo=5.0, tau_hi=1.5)
    bn_ts = _coro_ar1_timeseries(n_ts_tot, kn_ts, sig_n_ts, rng_ts, tau_lo=5.0, tau_hi=1.5)
    out_ts = opt0.forward_amp_phase(
        bm_ts.astype(np.float32),
        bn_ts.astype(np.float32),
        modes_amp=opt0.modes[:km_ts],
        modes_phi=opt0.modes[:kn_ts],
        alpha0=alpha0_pup,
        phi0=phi0_pup,
        want_psf=True,
        want_wfs=True,
    )
    psf_ts = out_ts["psf"].astype(np.float64)
    w0_ts = out_ts["wfs"]

    wiener_rows: list[dict[str, Any]] = []
    w0_ts_1e4: np.ndarray | None = None
    for nph in (1e5, 1e4, 3e3, 1e3):
        rng_w = np.random.default_rng(2000 + int(nph))
        wn = _add_photon_noise(w0_ts, nph, rng_w)
        if nph == 1e4:
            w0_ts_1e4 = wn
        wn_wh = _whiten_poisson(wn, wn[:n_ts_tr].mean(0))
        a_raw = FastPCA().fit(wn_wh[:n_ts_tr], k_max=k_ts).transform(wn_wh, k_ts)
        r2_raw, _ = _fit_eval_quad(a_raw[:n_ts_tr], psf_ts[:n_ts_tr], a_raw[n_ts_tr:], psf_ts[n_ts_tr:], r, ridge=1e-4)

        a_sm = np.empty_like(a_raw)
        s2_ests = []
        for j in range(k_ts):
            x_tr_j = a_raw[:n_ts_tr, j]
            c0 = float(np.mean(x_tr_j * x_tr_j))
            c1 = float(np.mean(x_tr_j[:-1] * x_tr_j[1:]))
            c2 = float(np.mean(x_tr_j[:-2] * x_tr_j[2:]))
            if c1 > 0.05 and c2 > 0.01 and c2 < c1:
                rho_hat = float(np.clip(c2 / c1, 0.05, 0.98))
                sig_var = float(np.clip(c1 / rho_hat, 0.05 * c0, 0.995 * c0))
            else:
                rho_hat = 0.5
                sig_var = 0.5 * c0
            noise_var = max(c0 - sig_var, 1e-4)
            s2_ests.append(noise_var / max(sig_var, 1e-6))
            freqs = np.fft.rfftfreq(n_ts_tot)
            psd_s = sig_var * (1.0 - rho_hat**2) / (1.0 + rho_hat**2 - 2.0 * rho_hat * np.cos(2.0 * np.pi * freqs))
            h_wien = psd_s / (psd_s + noise_var)
            a_sm[:, j] = np.fft.irfft(np.fft.rfft(a_raw[:, j]) * h_wien, n=n_ts_tot)
        a_sm = (a_sm - a_sm[:n_ts_tr].mean(0)) / np.maximum(a_sm[:n_ts_tr].std(0), 1e-12)
        r2_wien, _ = _fit_eval_quad(a_sm[:n_ts_tr], psf_ts[:n_ts_tr], a_sm[n_ts_tr:], psf_ts[n_ts_tr:], r, ridge=1e-4)
        wiener_rows.append(
            {
                "photons_per_frame": float(nph),
                "median_s2_est": float(np.median(s2_ests)),
                "raw": r2_raw,
                "wiener": r2_wien,
            }
        )
        print(
            f"[scexao_e0] TS Wiener (amp+phase) nph={nph:6.0e} (med s2={np.median(s2_ests):.2f}): "
            f"1.25-4 {r2_raw['1.25-4']:.3f}->{r2_wien['1.25-4']:.3f} | 4-8 {r2_raw['4-8']:.3f}->{r2_wien['4-8']:.3f}",
            flush=True,
        )

    # 1G. Sub-frame self-synchronization on faint 1e4 ph/fr joint amp+phase SCExAO mod=0 stream (true lag = 2.25 fr)
    assert w0_ts_1e4 is not None
    true_lag = 2.25
    bm_sh = 0.75 * np.roll(bm_ts, 2, axis=0) + 0.25 * np.roll(bm_ts, 3, axis=0)
    bn_sh = 0.75 * np.roll(bn_ts, 2, axis=0) + 0.25 * np.roll(bn_ts, 3, axis=0)
    psf_shift = opt0.forward_amp_phase(
        bm_sh.astype(np.float32),
        bn_sh.astype(np.float32),
        modes_amp=opt0.modes[:km_ts],
        modes_phi=opt0.modes[:kn_ts],
        alpha0=alpha0_pup,
        phi0=phi0_pup,
        want_psf=True,
        want_wfs=False,
    )["psf"].astype(np.float64)
    w_sync_wh = _whiten_poisson(w0_ts_1e4, w0_ts_1e4[:n_ts_tr].mean(0))
    a_sync = FastPCA().fit(w_sync_wh[:n_ts_tr], k_max=k_ts).transform(w_sync_wh, k_ts)
    z_sync_all = hm.quad_features(a_sync)
    lags_grid = np.linspace(-6.0, 10.0, 33)
    sync_summary: list[dict[str, float]] = []
    sync_curves: dict[str, list[float]] = {"lags_offset_fr": [float(l - true_lag) for l in lags_grid]}

    for m_exp in (1, 4, 16):
        n_e = (n_ts_tot - 20) // m_exp
        t0_idx = 10 + np.arange(n_e) * m_exp
        y_exp = np.array([psf_shift[t : t + m_exp].mean(0) for t in t0_idx])
        ntr_e = int(0.8 * n_e)
        y_pca = FastPCA().fit(y_exp[:ntr_e].astype(np.float32), k_max=15)
        y_m = y_pca.transform(y_exp.astype(np.float32), 15)
        sst_y = hm.sse(y_m[ntr_e:].mean(0)[None], y_m[ntr_e:]).sum()

        r2_curve = []
        for lag in lags_grid:
            li = int(np.floor(lag))
            frac = lag - li
            z_sh = (1.0 - frac) * np.roll(z_sync_all, li, axis=0) + frac * np.roll(z_sync_all, li + 1, axis=0)
            z_exp = np.array([z_sh[t : t + m_exp].mean(0) for t in t0_idx])
            th_s = hm.solve(z_exp[:ntr_e].T @ z_exp[:ntr_e], z_exp[:ntr_e].T @ y_m[:ntr_e], ntr_e, ridge=1e-3)
            r2_l = float(1.0 - hm.sse(z_exp[ntr_e:] @ th_s, y_m[ntr_e:]).sum() / max(float(sst_y), 1e-30))
            r2_curve.append(r2_l)
        bi = int(np.argmax(r2_curve))
        if 0 < bi < len(lags_grid) - 1:
            y0, y1, y2 = r2_curve[bi - 1], r2_curve[bi], r2_curve[bi + 1]
            denom = y0 - 2.0 * y1 + y2
            d_step = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            lag_hat = float(lags_grid[bi] + d_step * (lags_grid[1] - lags_grid[0]))
        else:
            lag_hat = float(lags_grid[bi])
        sync_curves[f"exp{m_exp}_r2"] = r2_curve
        sync_summary.append(
            {
                "exposure_wfs_fr": float(m_exp),
                "true_lag_fr": true_lag,
                "recovered_lag_fr": lag_hat,
                "lag_err_fr": lag_hat - true_lag,
                "peak_r2": float(max(r2_curve)),
            }
        )
        print(
            f"[scexao_e0] Sync mod=0 (1e4 ph, amp+phase) exp={m_exp:2d} fr: "
            f"recovered={lag_hat:.3f} (err={lag_hat-true_lag:+.3f} fr), R2={max(r2_curve):.3f}",
            flush=True,
        )

    gric_local_meta = run_gric_local_study(opt0)

    print(f"[scexao_e0] Section 1 completed in {time.time() - t0:.1f}s", flush=True)
    meta = {
        "optics": {
            "pupil": "Subaru 7.95 m Nasmyth-IR (pup_diam=0.9375, cobs=0.307, 4 offset-V spiders @ +-51.75 deg)",
            "pyrwfs": "SCExAO Stage-2 Vis PyWFS (120x120, pad=2, pup_sep=0.50, gap=3.75 px, fstop=0.45)",
            "science_cam": "SCExAO 2.50 px/(lambda/D) MFT (+-11.6 lambda/D, 59x59)",
            "coronagraph": (
                "SCExAO H-band Nanoscribe IP-S cone-on-pedestal "
                "(mode=cone_pedestal, fpm_preset=scexao_ips_170, D=170 um, r=1.82 l/D @ f/28.33, "
                "h=7.37+6.0 um, apex=1.0 um, rough=7.5 nm, n_mft=96; "
                "lyot_outer=0.85, lyot_obs=0.38, spider_w=0.040)"
            ),
            "fpm_preset": opt0.fpm_preset,
            "fpm_diam_um": float(opt0.fpm_diam_um),
            "fpm_rad_ld": float(opt0.fpm_rad_ld),
            "fpm_rough_nm": float(opt0.fpm_rough_nm),
            "lyot_dl_peak": float(opt0.coro_dl.max()),
            "lyot_dl_dh_3p5_9": float(opt0.coro_dl[(r >= 3.5) & (r <= 9.0)].mean()),
            "lyot_dl_dh_2p5_8": float(opt0.coro_dl[(r >= 2.5) & (r <= 8.0)].mean()),
            "static_complex_ncpa": {"amp_rms": 0.06, "phase_rms_rad": 0.12},
            "dynamic_complex_ratio": {"km_amp": km, "kn_phase": kn, "amp_to_phase_ratio": 0.5},
        },
        "sensitivity": {
            "kl_index": list(range(km)),
            "quantum_limit_phase_sqrt2": float(np.sqrt(2.0)),
            "quantum_limit_amp_2": 2.0,
            "mod0_full": sens_mod0_full,
            "mod0_4pup": sens_mod0_4pup,
        },
        "small_amp_scan": amp_rows,
        "wfe_breakdown_scan": bd_rows,
        "gric_local_study": gric_local_meta,
        "photon_noise_0p2rad": ph_rows,
        "sample_efficiency": sample_eff_rows,
        "sample_efficiency_midhigh": se_mh_rows,
        "gallery_0p4rad_1e5ph": gallery_meta,
        "mode_truncation_0p2rad": trunc_rows,
        "channels": channels_meta,
        "wiener_ts_0p2rad": wiener_rows,
        "sync_faint_mod0": {"summary": sync_summary, "curves": sync_curves},
        "psf_half_ld": opt0.psf_half_ld,
        "npb": opt0.nwf,
        "ncam": opt0.ncam,
    }
    return meta, gal_arrays


def run_gric_local_study(opt0: SCExAOOptics) -> dict[str, Any]:
    """Evaluate GRIC-clustered local Two-Channel (2K+1) PSFR using native `libgric`:
      1. Low-order Kolmogorov+TT breakdown extension (sigma_tot = 0.25..1.70 rad, SR 94%->20%, PSF & Lyot)
      2. Four-regime head-to-head comparison (flat high-dim ExAO, strong low-order, multi-seeing, LWE petaling)
      3. End-to-end real-time CPU latency scaling (K = 80..280, C = 16 GRIC anchors: Global vs 1-NN vs Top-3).
    """
    t0 = time.time()
    r = opt0.psf_r
    c_idx = int(np.argmin(r))
    dh_lyot_m = (r >= 3.5) & (r <= 8.0)
    dl_flux = float(
        opt0.forward_amp_phase(np.zeros((1, 40)), np.zeros((1, 40)), want_wfs=False, want_psf=True)["psf"][0].sum()
    )
    rng_s = np.random.default_rng(777)
    a0_s, p0_s, _, _ = opt0.make_realistic_ao_screens(
        1, 0.11, rng_s, amp_to_phi_ratio=0.40, high_order_var_frac=0.05, f_ctrl_ld=10.0
    )
    alpha0, phi0 = a0_s[0], p0_s[0]

    n_tr, n_te = 6000, 800
    n_tot = n_tr + n_te

    def _score(pred: np.ndarray, y_te: np.ndarray, sst_te: np.ndarray, sr_te: np.ndarray) -> dict[str, float]:
        zz = _zone_r2(hm.sse(pred, y_te), sst_te, r)
        sr_p = pred[:, c_idx] / (np.maximum(pred.sum(axis=1), 1e-12) / dl_flux)
        zz["sr_mae_pp"] = float(100.0 * np.mean(np.abs(sr_te - sr_p)))
        return zz

    def _eval_one_regime(
        key_id: str,
        label: str,
        key_desc: str,
        psf_all: np.ndarray,
        wfs_all: np.ndarray,
        k_modes: int,
        n_low: int,
        include_energy: bool,
        target_c: int,
        pool: ProcessPoolExecutor,
        lyot_all: np.ndarray | None = None,
    ) -> dict[str, Any]:
        psf_tr, psf_te = psf_all[:n_tr], psf_all[n_tr:]
        sr_te = psf_te[:, c_idx] / (psf_te.sum(axis=1) / dl_flux)
        sst_te = hm.sse(psf_te.mean(0)[None], psf_te)

        w_ref = wfs_all[:n_tr].mean(0)
        w_wh = _whiten_poisson(wfs_all, w_ref)
        pca = FastPCA().fit(w_wh[:n_tr], k_max=k_modes)
        a_tr = pca.transform(w_wh[:n_tr], k_modes)
        a_te = pca.transform(w_wh[n_tr:], k_modes)

        _, p_glob, _ = fit_two_channel(a_tr, psf_tr, ridge=1.5e-3, max_iter=15, n_workers=48)
        sc_glob = _score(predict_two_channel(a_te, p_glob), psf_te, sst_te, sr_te)

        z_tr, z_te, _ = build_gric_key(a_tr, a_te, pca.std, n_low=n_low, include_energy=include_energy)
        anchors, rlim_used, nc_raw = cluster_gric_populated(z_tr, target_active=target_c, min_count=120)
        atlas = fit_gric_atlas(a_tr, psf_tr, z_tr, p_glob, anchors, fit_hard=True, max_iter=6, pool=pool, n_workers=48)
        tau = atlas["tau"]

        pr_h1 = predict_gric_atlas(a_te, z_te, anchors, atlas["abars_hard"], atlas["models_hard"], top_m=1)
        pr_s1 = predict_gric_atlas(a_te, z_te, anchors, atlas["abars_soft"], atlas["models_soft"], top_m=1)
        pr_s3 = predict_gric_atlas(
            a_te, z_te, anchors, atlas["abars_soft"], atlas["models_soft"], top_m=3, tau_blend=tau * 0.65
        )
        pr_s5 = predict_gric_atlas(
            a_te, z_te, anchors, atlas["abars_soft"], atlas["models_soft"], top_m=5, tau_blend=tau * 0.80
        )

        sc_h1 = _score(pr_h1, psf_te, sst_te, sr_te)
        sc_s1 = _score(pr_s1, psf_te, sst_te, sr_te)
        sc_s3 = _score(pr_s3, psf_te, sst_te, sr_te)
        sc_s5 = _score(pr_s5, psf_te, sst_te, sr_te)

        if lyot_all is not None:
            ly_tr, ly_te = lyot_all[:n_tr, dh_lyot_m], lyot_all[n_tr:, dh_lyot_m]
            sst_ly = float(hm.sse(ly_te.mean(0)[None], ly_te).sum())
            _, pl_g, _ = fit_two_channel(a_tr, ly_tr, ridge=1.5e-3, max_iter=15, n_workers=48)
            sc_glob["lyot_3p5_8"] = float(1.0 - float(hm.sse(predict_two_channel(a_te, pl_g), ly_te).sum()) / max(sst_ly, 1e-30))
            atl_ly = fit_gric_atlas(a_tr, ly_tr, z_tr, pl_g, anchors, fit_hard=True, max_iter=6, pool=pool, n_workers=48)
            for sc_d, ab_l, md_l, tm, tb in (
                (sc_h1, atl_ly["abars_hard"], atl_ly["models_hard"], 1, 1.0),
                (sc_s1, atl_ly["abars_soft"], atl_ly["models_soft"], 1, 1.0),
                (sc_s3, atl_ly["abars_soft"], atl_ly["models_soft"], 3, tau * 0.65),
                (sc_s5, atl_ly["abars_soft"], atl_ly["models_soft"], 5, tau * 0.80),
            ):
                pr_l = predict_gric_atlas(a_te, z_te, anchors, ab_l, md_l, top_m=tm, tau_blend=tb)
                sc_d["lyot_3p5_8"] = float(1.0 - float(hm.sse(pr_l, ly_te).sum()) / max(sst_ly, 1e-30))

        hc = atlas["hard_counts"]
        print(
            f"[gric_local] {key_id:16s} | SR={100*sr_te.mean():4.1f}% | C={len(anchors):2d} (raw {nc_raw:3d}) | "
            f"Glob 1.25-4={sc_glob['1.25-4']:.3f} MAE={sc_glob['sr_mae_pp']:.2f}pp -> "
            f"Soft1NN={sc_s1['1.25-4']:.3f} ({sc_s1['sr_mae_pp']:.2f}pp) | "
            f"SoftTop3={sc_s3['1.25-4']:.3f} ({sc_s3['sr_mae_pp']:.2f}pp) | "
            f"Hard1NN={sc_h1['1.25-4']:.3f} ({sc_h1['sr_mae_pp']:.2f}pp)",
            flush=True,
        )
        return {
            "id": key_id,
            "label": label,
            "key_desc": key_desc,
            "key_dim": int(z_tr.shape[1]),
            "k_modes": int(k_modes),
            "n_tr": int(n_tr),
            "mean_strehl": float(sr_te.mean()),
            "min_strehl": float(sr_te.min()),
            "max_strehl": float(sr_te.max()),
            "rlim": float(rlim_used),
            "n_clusters_raw": int(nc_raw),
            "n_clusters_active": int(len(anchors)),
            "cluster_min_count": int(hc.min()),
            "cluster_med_count": int(np.median(hc)),
            "cluster_max_count": int(hc.max()),
            "fit_time_s": float(atlas["fit_time_s"]),
            "global": sc_glob,
            "hard_1nn": sc_h1,
            "soft_1nn": sc_s1,
            "soft_top3": sc_s3,
            "soft_top5": sc_s5,
        }

    with ProcessPoolExecutor(max_workers=48, initializer=_limit_blas_threads) as pool:
        # 1. Low-Order Kolmogorov + TT Breakdown Extension Scan (sigma_tot = 0.25..1.70 rad, SR 94% -> 20%, K=80)
        rng_lo = np.random.default_rng(21)
        m40 = opt0.modes[:40]
        idx40 = np.arange(1, 41, dtype=np.float64)
        sp_lo = idx40 ** (-1.15)
        sp_lo[:2] *= 1.8
        sp_lo /= np.linalg.norm(sp_lo)
        xm_lo = rng_lo.standard_normal((n_tot, 40))
        xn_lo = rng_lo.standard_normal((n_tot, 40))

        lo_scan: list[dict[str, Any]] = []
        reg_loworder_1p4: dict[str, Any] | None = None
        for sig_lo in (0.25, 0.50, 0.85, 1.15, 1.40, 1.70):
            sig_n = sig_lo / np.sqrt(1.0 + 0.25**2)
            sig_m = 0.25 * sig_n
            bm_lo = (xm_lo * (sig_m * sp_lo)[None, :]).astype(np.float32)
            bn_lo = (xn_lo * (sig_n * sp_lo)[None, :]).astype(np.float32)
            out_lo = opt0.forward_amp_phase(
                bm_lo, bn_lo, modes_amp=m40, modes_phi=m40, alpha0=alpha0, phi0=phi0, want_psf=True, want_wfs=True, want_lyot=True
            )
            wfs_lo = _add_photon_noise(out_lo["wfs"], 1e5, np.random.default_rng(500 + int(round(sig_lo * 100))))
            res_lo = _eval_one_regime(
                f"lo_sig{sig_lo:.2f}",
                f"Low-Order Kolmogorov+TT (σ={sig_lo:.2f} rad)",
                "Top-4 (TT+Focus+Astig)",
                out_lo["psf"].astype(np.float64),
                wfs_lo,
                k_modes=80,
                n_low=4,
                include_energy=False,
                target_c=16,
                pool=pool,
                lyot_all=out_lo["lyot"].astype(np.float64),
            )
            res_lo["wf_rms_rad"] = float(sig_lo)
            res_lo["hband_nm"] = float(sig_n * 1650.0 / (2.0 * np.pi))
            lo_scan.append(res_lo)
            if abs(sig_lo - 1.40) < 1e-6:
                reg_loworder_1p4 = dict(res_lo)
                reg_loworder_1p4["id"] = "loworder_strong"
                reg_loworder_1p4["label"] = "Low-Order Strong WFE\n(σ=1.40, SR 33%)"

        # 2. Remaining 3 Regimes for 4-Regime Head-to-Head Summary
        # (2a) Flat High-Dim ExAO Breakdown (sigma=0.80, SR~55%, K=120)
        amp1, phi1, _, _ = opt0.make_realistic_ao_screens(
            n_tot, 0.80, np.random.default_rng(11), amp_to_phi_ratio=0.35, high_order_var_frac=0.10
        )
        out1 = opt0.forward_from_screens(amp1, phi1, alpha0=alpha0, phi0=phi0, want_psf=True, want_wfs=True)
        wfs1 = _add_photon_noise(out1["wfs"], 1e5, np.random.default_rng(12))
        reg_highdim = _eval_one_regime(
            "highdim_exao",
            "Flat High-Dim ExAO\n(σ=0.80, SR 55%)",
            "Top-4 Low-Order Modes",
            out1["psf"].astype(np.float64),
            wfs1,
            k_modes=120,
            n_low=4,
            include_energy=False,
            target_c=14,
            pool=pool,
        )

        # (2b) Multi-Regime Variable Seeing (sigma in {0.20, 0.55, 0.95} mixed, Low+Mid+High, K=120)
        rng3 = np.random.default_rng(31)
        amp3, phi3, _, _ = opt0.make_realistic_ao_screens(
            n_tot, 1.0, rng3, amp_to_phi_ratio=0.35, high_order_var_frac=0.10
        )
        reg_sig = np.array([0.20, 0.55, 0.95], dtype=np.float32)
        scales3 = reg_sig[rng3.integers(0, 3, size=n_tot)][:, None]
        out3 = opt0.forward_from_screens(amp3 * scales3, phi3 * scales3, alpha0=alpha0, phi0=phi0, want_psf=True, want_wfs=True)
        wfs3 = _add_photon_noise(out3["wfs"], 1e5, np.random.default_rng(32))
        reg_seeing = _eval_one_regime(
            "multi_seeing",
            "Variable Seeing\n(σ={0.20,0.55,0.95})",
            "3D WFS Energy Bands",
            out3["psf"].astype(np.float64),
            wfs3,
            k_modes=120,
            n_low=0,
            include_energy=True,
            target_c=8,
            pool=pool,
        )

        # (2c) Discrete Subaru LWE Petaling (6 quadrant petal states +-1.8 rad + 0.40 rad realistic WFE, K=120)
        rng4 = np.random.default_rng(41)
        amp4, phi4, _, _ = opt0.make_realistic_ao_screens(
            n_tot, 0.40, rng4, amp_to_phi_ratio=0.35, high_order_var_frac=0.10
        )
        npup = int(opt0.npup)
        yy, xx = np.mgrid[:npup, :npup]
        xc = (xx.ravel()[opt0.pidx] - npup / 2.0) / (npup / 2.0)
        yc = (yy.ravel()[opt0.pidx] - npup / 2.0) / (npup / 2.0)
        ang = np.arctan2(yc, xc)
        q0 = (ang >= -0.90) & (ang < 0.90)
        q1 = (ang >= 0.90) & (ang < 2.24)
        q2 = (ang >= 2.24) | (ang < -2.24)
        q3 = (ang >= -2.24) & (ang < -0.90)
        petal_states = np.zeros((6, len(opt0.pidx)), dtype=np.float32)
        petal_states[1, q0] = 1.8
        petal_states[2, q1] = 1.8
        petal_states[3, q2] = -1.8
        petal_states[4, q3] = -1.8
        petal_states[5, q0] = 1.5
        petal_states[5, q2] = -1.5
        for k_s in range(6):
            petal_states[k_s] -= petal_states[k_s].mean()
        phi4 = phi4 + petal_states[rng4.integers(0, 6, size=n_tot)]
        out4 = opt0.forward_from_screens(amp4, phi4, alpha0=alpha0, phi0=phi0, want_psf=True, want_wfs=True)
        wfs4 = _add_photon_noise(out4["wfs"], 1e5, np.random.default_rng(42))
        reg_lwe = _eval_one_regime(
            "lwe_petaling",
            "Subaru LWE Petaling\n(6 States ±1.8 rad)",
            "Top-6 WFS Petal Key",
            out4["psf"].astype(np.float64),
            wfs4,
            k_modes=120,
            n_low=6,
            include_energy=False,
            target_c=6,
            pool=pool,
        )

    # 3. Real-Time CPU Latency Scaling (K = 80, 120, 200, 280; C = 16 GRIC anchors in d=4 key space)
    w_ref_rt = wfs1[:n_tr].mean(0)
    w_wh_rt = _whiten_poisson(wfs1, w_ref_rt)
    pca_rt = FastPCA().fit(w_wh_rt[:n_tr], k_max=280)
    n_px_rt = int(out1["psf"].shape[1])
    rng_rt = np.random.default_rng(999)
    rt_rows: list[dict[str, float]] = []
    for k_rt in (80, 120, 200, 280):
        a_rt_tr = pca_rt.transform(w_wh_rt[:1000], k_rt)
        a_rt_te = pca_rt.transform(w_wh_rt[n_tr : n_tr + 600], k_rt)
        z_rt_tr, _, kcfg_rt = build_gric_key(a_rt_tr, a_rt_te, pca_rt.std, n_low=4, include_energy=False)
        anc_rt = z_rt_tr[:16].copy()
        ab_rt = [rng_rt.standard_normal(k_rt).astype(np.float64) * 0.1 for _ in range(16)]
        # Synthetic float64 params of exact shape (P,), (K, P), (K, P) for timing
        md_rt = [
            (
                rng_rt.random(n_px_rt).astype(np.float64),
                rng_rt.standard_normal((k_rt, n_px_rt)).astype(np.float64) * 1e-2,
                rng_rt.standard_normal((k_rt, n_px_rt)).astype(np.float64) * 1e-2,
            )
            for _ in range(16)
        ]
        b_glob = benchmark_realtime_inference(wfs1[n_tr:], w_ref_rt, pca_rt.basis, pca_rt.std, md_rt[0], n_bench=600)
        b_1nn = benchmark_gric_realtime(
            wfs1[n_tr:], w_ref_rt, pca_rt.basis, pca_rt.std, anc_rt, ab_rt, md_rt, kcfg_rt, top_m=1, n_bench=600
        )
        b_top3 = benchmark_gric_realtime(
            wfs1[n_tr:], w_ref_rt, pca_rt.basis, pca_rt.std, anc_rt, ab_rt, md_rt, kcfg_rt, top_m=3, n_bench=600
        )
        rt_rows.append(
            {
                "k_modes": int(k_rt),
                "n_clusters": 16,
                "global_ms": float(b_glob["ms_per_frame"]),
                "global_hz": float(b_glob["rate_hz"]),
                "gric_1nn_ms": float(b_1nn["ms_per_frame"]),
                "gric_1nn_hz": float(b_1nn["rate_hz"]),
                "gric_top3_ms": float(b_top3["ms_per_frame"]),
                "gric_top3_hz": float(b_top3["rate_hz"]),
                "gric_lookup_us": float(b_1nn["gric_lookup_us"]),
            }
        )
        print(
            f"[gric_rt] K={k_rt:3d} (C=16) | Global={b_glob['ms_per_frame']:.3f}ms ({b_glob['rate_hz']/1e3:.2f}kHz) | "
            f"GRIC 1-NN={b_1nn['ms_per_frame']:.3f}ms ({b_1nn['rate_hz']/1e3:.2f}kHz, lookup={b_1nn['gric_lookup_us']:.1f}us) | "
            f"GRIC Top-3={b_top3['ms_per_frame']:.3f}ms ({b_top3['rate_hz']/1e3:.2f}kHz)",
            flush=True,
        )

    assert reg_loworder_1p4 is not None
    print(f"[gric_local] Completed GRIC study in {time.time() - t0:.1f}s (libgric={gric_version()})", flush=True)
    return {
        "libgric_version": gric_version(),
        "low_order_breakdown_scan": lo_scan,
        "four_regimes": [reg_highdim, reg_loworder_1p4, reg_seeing, reg_lwe],
        "realtime_latency": rt_rows,
    }


# ---------------------------------------------------------------------------
# 2. SCExAO Unified Passive Control: Joint Amp+Phase NCPA, 1-DM vs 2-DM Lyot DH, Physical OG
# ---------------------------------------------------------------------------


def run_scexao_unified_control_demo(cache_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Unified passive control on exact SCExAO Subaru optics at 10^4 ph/frame under the
    joint amplitude (m_k) + phase (n_l) E0-aligned formalism (Eq. 18b):
      - Task A: 1-DM passive Newton cancellation of external NCPA + self-induced PyWFS bias
                under joint dynamic phase (0.18 rad) + scintillation (0.08), with joint PSFR.
      - Task B: Real SCExAO 170 um IP-S cone-on-pedestal coronagraph (1.82 l/D) with JOINT static
                Amplitude (8%) + Phase (0.15 rad) NCPA + dynamic scintillation (6%) + phase (0.15 rad):
                  (i)  1-DM (C_dm -> phase) digs one-sided D-shaped DH far below IP-S Cone DL,
                  (ii) 2-DM (C_dm = I, amp+phase) digs TWO-SIDED symmetric DH far below DL.
      - Task C: Physical SCExAO mod=0 optical gain g_opt(sigma_tot): compares phase-mode OG
                roll-off vs. amplitude-mode OG, anchored passively from the focal plane.
    """
    t0 = time.time()
    n_workers = int(os.environ.get("TOY_NPROC", "8"))
    k_a = 25  # 25 amp + 25 phase = 50 joint sensed modes for Task A
    opt0 = SCExAOOptics(mod_rad=0.0, kmodes=40, cache_dir=cache_dir, n_workers=n_workers)
    r = opt0.psf_r
    nside = opt0.nside
    rng = np.random.default_rng(2026)

    def _build_joint_reconstructor(
        opt: SCExAOOptics, modes_m: np.ndarray, modes_n: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        km_r, kn_r = len(modes_m), len(modes_n)
        eps = 1e-3
        bm_p = np.zeros((2 * km_r, km_r), dtype=np.float32)
        bn_p = np.zeros((2 * kn_r, kn_r), dtype=np.float32)
        for j in range(km_r):
            bm_p[j, j] = eps
            bm_p[km_r + j, j] = -eps
        for j in range(kn_r):
            bn_p[j, j] = eps
            bn_p[kn_r + j, j] = -eps
        wm = opt.forward_complex(bm_p, None, modes_m=modes_m, want_psf=False, want_wfs=True)["wfs"].astype(np.float64)
        wn = opt.forward_complex(None, bn_p, modes_n=modes_n, want_psf=False, want_wfs=True)["wfs"].astype(np.float64)
        w_ref = opt.wfs_ref_2d.ravel()
        wgt = 1.0 / np.sqrt(np.maximum(w_ref, 1e-12))
        jm = ((wm[:km_r] - wm[km_r:]) / (2.0 * eps)) * wgt[None, :]
        jn = ((wn[:kn_r] - wn[kn_r:]) / (2.0 * eps)) * wgt[None, :]
        j_mat = np.vstack([jm, jn]).T  # (nwfs, km_r + kn_r)
        return w_ref, wgt, np.linalg.pinv(j_mat)

    # --- Task A: Subaru PSF NCPA + PyWFS Bias Cancellation (1-DM phase actuation, joint m+n sensing) ---
    modes_a = opt0.modes[:k_a]
    sig_m_a = _mode_sigmas(k_a, 0.08)
    sig_n_a = _mode_sigmas(k_a, 0.18)
    b_ncpa_n_a = rng.standard_normal(k_a) * _mode_sigmas(k_a, 1.0)
    b_ncpa_n_a *= 0.20 / float(np.linalg.norm(b_ncpa_n_a))
    core_mask = r < 0.85

    w_ref0_a, wgt0_a, r_joint0_a = _build_joint_reconstructor(opt0, modes_a, modes_a)
    n_tr_a, n_te_a = 6500, 1500
    n_tot_a = n_tr_a + n_te_a

    def _run_task_a(
        opt_wfs: SCExAOOptics, w_ref: np.ndarray, wgt: np.ndarray, r_mat: np.ndarray, nph: float
    ) -> tuple[list[dict[str, float]], dict[str, np.ndarray]]:
        # Measure closed-loop self-induced O(b^2) phase bias under joint dynamic scintillation + phase
        bm_tmp = rng.standard_normal((800, k_a)) * sig_m_a[None, :]
        bn_tmp = rng.standard_normal((800, k_a)) * sig_n_a[None, :]
        w_anti = opt_wfs.forward_amp_phase(
            np.vstack([bm_tmp, -bm_tmp]).astype(np.float32),
            np.vstack([bn_tmp, -bn_tmp]).astype(np.float32),
            modes_amp=modes_a,
            modes_phi=modes_a,
            want_psf=False,
            want_wfs=True,
        )["wfs"]
        w_bias = w_anti.astype(np.float64).mean(0) - w_ref
        b_self_bias_n = -(((w_bias * wgt) @ r_mat.T)[k_a:])

        b_total_static_n = b_ncpa_n_a + b_self_bias_n
        b_zpo_n = np.zeros(k_a, dtype=np.float64)
        hist: list[dict[str, float]] = []
        snaps: dict[str, np.ndarray] = {}

        for it in range(4):
            bm_t = rng.standard_normal((n_tot_a, k_a)) * sig_m_a[None, :]
            bn_t = rng.standard_normal((n_tot_a, k_a)) * sig_n_a[None, :]
            b_res_n = b_total_static_n + b_zpo_n
            psf_it = opt0.forward_amp_phase(
                bm_t.astype(np.float32),
                (bn_t + b_res_n[None, :]).astype(np.float32),
                modes_amp=modes_a,
                modes_phi=modes_a,
                want_psf=True,
                want_wfs=False,
            )["psf"].astype(np.float64)
            w_it = opt_wfs.forward_amp_phase(
                bm_t.astype(np.float32),
                bn_t.astype(np.float32),
                modes_amp=modes_a,
                modes_phi=modes_a,
                want_psf=False,
                want_wfs=True,
            )["wfs"]
            w_it = _add_photon_noise(w_it, nph, rng).astype(np.float64)
            a_hat = ((w_it - w_ref[None, :]) * wgt[None, :]) @ r_mat.T  # (N, 2*k_a): [amp, phase]
            a_m, a_sd = a_hat[:n_tr_a].mean(0), np.maximum(a_hat[:n_tr_a].std(0), 1e-12)
            a_w = (a_hat - a_m) / a_sd
            z_tr, z_te = hm.quad_features(a_w[:n_tr_a]), hm.quad_features(a_w[n_tr_a:])
            # Fit full PSF on it=0 and it=3 for PSFR metrics; core_mask only on intermediate iters for speed
            ridge_a = 5e-4 if nph > 0 else 1e-4
            if it in (0, 3):
                th, _ = _fast_quad_solve(z_tr, psf_it[:n_tr_a], ridge=ridge_a)
                _, g_fit, h_fit = hm.unpack(th, 2 * k_a)
                pred_te = (z_te.astype(np.float32) @ th.astype(np.float32)).astype(np.float64)
                r2_te = _zone_r2(hm.sse(pred_te, psf_it[n_tr_a:]), hm.sse(psf_it[n_tr_a:].mean(0)[None], psf_it[n_tr_a:]), r)
                g_obj = g_fit[:, core_mask].sum(1)
                h_obj = h_fit[:, :, core_mask].sum(2)
            else:
                th_c, _ = _fast_quad_solve(z_tr, psf_it[:n_tr_a, core_mask], ridge=ridge_a)
                _, g_c, h_c = hm.unpack(th_c, 2 * k_a)
                g_obj = g_c.sum(1)
                h_obj = h_c.sum(2)
                r2_te = {"core": float("nan"), "1.25-4": float("nan")}
            psf_st = opt0.forward_amp_phase(
                None, b_res_n[None, :].astype(np.float32), modes_phi=modes_a, want_psf=True, want_wfs=False
            )["psf"][0]
            hist.append(
                {
                    "iter": it,
                    "ncpa_rms_rad": float(np.linalg.norm(b_res_n)),
                    "self_bias_rms_rad": float(np.linalg.norm(b_self_bias_n)),
                    "strehl_static": float(psf_st.max()),
                    "strehl_long_exp": float(psf_it[n_tr_a:].mean(0).max()),
                    "psfr_r2_core": r2_te["core"],
                    "psfr_r2_1p25_4": r2_te["1.25-4"],
                }
            )
            if it == 0:
                snaps["phi_ncpa_true"] = (b_total_static_n @ modes_a).copy()
            if it == 3:
                snaps["phi_ncpa_recovered"] = ((-b_zpo_n) @ modes_a).copy()
                snaps["phi_ncpa_residual"] = (b_res_n @ modes_a).copy()
            if it < 3:
                # Eq. (18b): 1-DM control Jacobian C_dm projects onto the phase subspace [k_a : 2*k_a]
                sl_n = slice(k_a, 2 * k_a)
                g_dm = g_obj[sl_n]
                h_dm = h_obj[sl_n, sl_n]
                ev, vc = np.linalg.eigh(h_dm)
                lam = (0.12 if nph > 0 else 0.05) * float(np.max(np.abs(ev)))
                da_w = -0.5 * (vc @ ((vc.T @ g_dm) / np.minimum(ev, -lam)))
                b_zpo_n = b_zpo_n + 0.85 * np.clip(da_w * a_sd[sl_n], -0.20, 0.20)
        return hist, snaps

    hist_a_mod0_clean, _ = _run_task_a(opt0, w_ref0_a, wgt0_a, r_joint0_a, 0.0)
    hist_a_mod0_1e4, snaps_a = _run_task_a(opt0, w_ref0_a, wgt0_a, r_joint0_a, 1e4)
    print(
        f"[scexao_ctrl] Task A (joint amp+phase): mod0(1e4) Strehl "
        f"{100*hist_a_mod0_1e4[0]['strehl_static']:.2f}%->{100*hist_a_mod0_1e4[-1]['strehl_static']:.2f}% "
        f"(PSFR core={hist_a_mod0_1e4[-1]['psfr_r2_core']:.3f}, halo={hist_a_mod0_1e4[-1]['psfr_r2_1p25_4']:.3f})",
        flush=True,
    )

    # --- Task B: REAL SCExAO 170 um IP-S Cone-on-Pedestal (1.82 l/D) with JOINT Static Amp (8%) + Phase (0.15 rad) NCPA ---
    # Two-Channel Eq. (7b) passive control with ONLY 2,000 frames/iter (1 s @ 2 kHz, 145 params/px)!
    dh_modes = opt0.build_dh_fourier_modes(r_min=3.2, r_max=6.0, fx_min=2, k_max=36)
    k_b = len(dh_modes)  # 36 modes -> 72 joint [amp, phase] sensed modes!
    dh_1side = (opt0.psf_r >= 3.4) & (opt0.psf_r <= 5.8) & (opt0.psf_x >= 2.5) & (np.abs(opt0.psf_y) <= 3.0)
    dh_2side = (opt0.psf_r >= 3.4) & (opt0.psf_r <= 5.8) & (np.abs(opt0.psf_x) >= 2.5) & (np.abs(opt0.psf_y) <= 3.0)
    lyot_dl_dh = float(opt0.coro_dl[dh_1side].mean())

    w_ref0_b, wgt0_b, r_joint0_b = _build_joint_reconstructor(opt0, dh_modes, dh_modes)
    sig_m_b = np.full(k_b, 0.06 / np.sqrt(k_b), dtype=np.float64)
    sig_n_b = np.full(k_b, 0.15 / np.sqrt(k_b), dtype=np.float64)
    b_ncpa_m_b = rng.standard_normal(k_b)
    b_ncpa_m_b *= 0.08 / float(np.linalg.norm(b_ncpa_m_b))
    b_ncpa_n_b = rng.standard_normal(k_b)
    b_ncpa_n_b *= 0.15 / float(np.linalg.norm(b_ncpa_n_b))

    n_tr_b, n_te_b = 2000, 800
    n_tot_b = n_tr_b + n_te_b

    def _run_task_b(
        opt_wfs: SCExAOOptics,
        w_ref: np.ndarray,
        wgt: np.ndarray,
        r_mat: np.ndarray,
        nph: float,
        *,
        act_both: bool,
        dh_mask: np.ndarray,
        tag_prefix: str = "",
    ) -> tuple[list[dict[str, float]], dict[str, np.ndarray]]:
        zpo_m = np.zeros(k_b, dtype=np.float64)
        zpo_n = np.zeros(k_b, dtype=np.float64)
        hist: list[dict[str, float]] = []
        snaps: dict[str, np.ndarray] = {}
        for it in range(5):
            bt_m = rng.standard_normal((n_tot_b, k_b)) * sig_m_b[None, :]
            bt_n = rng.standard_normal((n_tot_b, k_b)) * sig_n_b[None, :]
            res_m = b_ncpa_m_b + zpo_m
            res_n = b_ncpa_n_b + zpo_n
            ly_it = opt0.forward_amp_phase(
                (bt_m + res_m[None, :]).astype(np.float32),
                (bt_n + res_n[None, :]).astype(np.float32),
                modes_amp=dh_modes,
                modes_phi=dh_modes,
                want_psf=False,
                want_wfs=False,
                want_lyot=True,
            )["lyot"].astype(np.float64)
            w_it = opt_wfs.forward_amp_phase(
                bt_m.astype(np.float32),
                bt_n.astype(np.float32),
                modes_amp=dh_modes,
                modes_phi=dh_modes,
                want_psf=False,
                want_wfs=True,
            )["wfs"]
            w_it = _add_photon_noise(w_it, nph, rng).astype(np.float64)
            a_hat = ((w_it - w_ref[None, :]) * wgt[None, :]) @ r_mat.T  # (N, 72) joint [amp, phase]
            a_m, a_sd = a_hat[:n_tr_b].mean(0), np.maximum(a_hat[:n_tr_b].std(0), 1e-12)
            a_w = (a_hat - a_m) / a_sd
            ridge_b = 5e-4 if nph > 0 else 1e-4
            # Fit Two-Channel (A_0, e_R, e_I) directly (145 params/px, PSD H_Omega!)
            if it == 4 and tag_prefix:
                _, params_all, _ = fit_two_channel(a_w[:n_tr_b], ly_it[:n_tr_b], ridge=ridge_b, max_iter=18, n_workers=32)
                pred_te = predict_two_channel(a_w[n_tr_b:], params_all)
                sst_te = hm.sse(ly_it[n_tr_b:, dh_mask].mean(0)[None], ly_it[n_tr_b:, dh_mask]).sum()
                r2_dh = float(1.0 - hm.sse(pred_te[:, dh_mask], ly_it[n_tr_b:, dh_mask]).sum() / max(float(sst_te), 1e-30))
                snaps[f"{tag_prefix}frame_true"] = ly_it[n_tr_b].reshape(nside, nside).copy()
                snaps[f"{tag_prefix}frame_pred"] = pred_te[0].reshape(nside, nside).copy()
                _, g_obj, h_obj = two_channel_region_quad(params_all, mask=dh_mask)
            else:
                _, params_dh, _ = fit_two_channel(a_w[:n_tr_b], ly_it[:n_tr_b, dh_mask], ridge=ridge_b, max_iter=18, n_workers=32)
                pred_dh = predict_two_channel(a_w[n_tr_b:], params_dh)
                sst_te = hm.sse(ly_it[n_tr_b:, dh_mask].mean(0)[None], ly_it[n_tr_b:, dh_mask]).sum()
                r2_dh = float(1.0 - hm.sse(pred_dh, ly_it[n_tr_b:, dh_mask]).sum() / max(float(sst_te), 1e-30))
                _, g_obj, h_obj = two_channel_region_quad(params_dh)

            c_st = opt0.forward_amp_phase(
                res_m[None, :].astype(np.float32),
                res_n[None, :].astype(np.float32),
                modes_amp=dh_modes,
                modes_phi=dh_modes,
                want_psf=False,
                want_wfs=False,
                want_lyot=True,
            )["lyot"][0]
            hist.append(
                {
                    "iter": it,
                    "dh_static_contrast": float(c_st[dh_mask].mean()),
                    "dh_le_contrast": float(ly_it[n_tr_b:, dh_mask].mean()),
                    "dh_dl_contrast": lyot_dl_dh,
                    "dh_speckle_r2": r2_dh,
                }
            )
            if it == 0 and tag_prefix:
                snaps[f"{tag_prefix}before_static"] = c_st.reshape(nside, nside).copy()
            if it == 4 and tag_prefix:
                snaps[f"{tag_prefix}after_static"] = c_st.reshape(nside, nside).copy()
            if it < 4:
                sl = slice(0, 2 * k_b) if act_both else slice(k_b, 2 * k_b)
                g_c = g_obj[sl]
                h_c = h_obj[sl, sl]
                ev, vc = np.linalg.eigh(h_c)
                lam = (0.045 if nph > 0 else 0.02) * float(np.max(np.abs(ev)))
                da_w = -0.5 * (vc @ ((vc.T @ g_c) / np.maximum(ev, lam)))
                step = 0.85 * np.clip(da_w * a_sd[sl], -0.15, 0.15)
                if act_both:
                    zpo_m = zpo_m + step[:k_b]
                    zpo_n = zpo_n + step[k_b:]
                else:
                    zpo_n = zpo_n + step
        return hist, snaps

    hist_b_1dm_clean, _ = _run_task_b(opt0, w_ref0_b, wgt0_b, r_joint0_b, 0.0, act_both=False, dh_mask=dh_1side)
    hist_b_1dm_1e4, snaps_b1 = _run_task_b(
        opt0, w_ref0_b, wgt0_b, r_joint0_b, 1e4, act_both=False, dh_mask=dh_1side, tag_prefix="dm1_"
    )
    hist_b_2dm_1e4, snaps_b2 = _run_task_b(
        opt0, w_ref0_b, wgt0_b, r_joint0_b, 1e4, act_both=True, dh_mask=dh_2side, tag_prefix="dm2_"
    )
    print(
        f"[scexao_ctrl] Task B IP-S 170um Cone (r={opt0.fpm_rad_ld:.2f} l/D, DL={lyot_dl_dh:.2e}, static 8% amp + 0.15 rad phase @ 1e4 ph/fr): "
        f"1-DM(1-side) {hist_b_1dm_1e4[0]['dh_static_contrast']:.2e}->{hist_b_1dm_1e4[-1]['dh_static_contrast']:.2e} "
        f"({lyot_dl_dh/hist_b_1dm_1e4[-1]['dh_static_contrast']:.1f}x below DL, R2={hist_b_1dm_1e4[-1]['dh_speckle_r2']:.3f}) | "
        f"2-DM(2-side) {hist_b_2dm_1e4[0]['dh_static_contrast']:.2e}->{hist_b_2dm_1e4[-1]['dh_static_contrast']:.2e} "
        f"({lyot_dl_dh/hist_b_2dm_1e4[-1]['dh_static_contrast']:.1f}x below DL, R2={hist_b_2dm_1e4[-1]['dh_speckle_r2']:.3f})",
        flush=True,
    )

    # --- Task C: Physical SCExAO Unmod-PyWFS Optical Gain: Phase (n) vs Amplitude (m) + Focal-Plane Tracking ---
    halo_m = (r >= 1.25) & (r < 6.0)
    k_og = 20
    modes_og = opt0.modes[:k_og]
    w_ref0_og, wgt0_og, r_joint0_og = _build_joint_reconstructor(opt0, modes_og, modes_og)
    s_u_og = _mode_sigmas(k_og, 1.0)
    n_og = 5000
    xm_og = rng.standard_normal((n_og, k_og))
    xn_og = rng.standard_normal((n_og, k_og))

    # Calibrate reference norms at sigma_tot = 0.05 (amp:phase = 1:2)
    def _og_step(sigtot: float) -> tuple[float, float, float, float, float]:
        sm = sigtot / np.sqrt(5.0)
        sn = 2.0 * sigtot / np.sqrt(5.0)
        bm_s = (xm_og * (sm * s_u_og)[None, :]).astype(np.float32)
        bn_s = (xn_og * (sn * s_u_og)[None, :]).astype(np.float32)
        outs = opt0.forward_amp_phase(
            bm_s, bn_s, modes_amp=modes_og, modes_phi=modes_og, want_psf=True, want_wfs=True
        )
        psfs = outs["psf"].astype(np.float64)
        a_s = ((outs["wfs"].astype(np.float64) - w_ref0_og[None, :]) * wgt0_og[None, :]) @ r_joint0_og.T
        am_s, an_s = a_s[:, :k_og], a_s[:, k_og:]
        gm_true = float(np.median((am_s * bm_s).sum(0) / np.maximum((bm_s**2).sum(0), 1e-18)))
        gn_true = float(np.median((an_s * bn_s).sum(0) / np.maximum((bn_s**2).sum(0), 1e-18)))
        s_hat_sq = max(-float(np.log(max(float(psfs.mean(0).max()), 1e-3))), 0.0)
        # Standardize joint state for focal-plane (g, H) fit on halo_m
        a_std = np.hstack([am_s / (sm * s_u_og)[None, :], an_s / (sn * s_u_og)[None, :]])
        z_s = hm.quad_features(a_std)
        th_s = hm.solve(z_s.T @ z_s, z_s.T @ psfs[:, halo_m], n_og, ridge=1e-6)
        _, g_s, h_s = hm.unpack(th_s, 2 * k_og)
        # Extract phase-block (n) focal-plane gradient and Hessian norms!
        gn_norm = float(np.linalg.norm(g_s[k_og:, :]) / sn)
        hn_norm = float(np.linalg.norm(h_s[k_og:, k_og:, :]) / (sn**2))
        return gm_true, gn_true, s_hat_sq, gn_norm, hn_norm

    gm05, gn05, s05_sq, gn_norm05, hn_norm05 = _og_step(0.05)
    g_ref_phys = gn_norm05 * gn05 / np.exp(-s05_sq)
    h_ref_phys = hn_norm05 * (gn05**2) / np.exp(-s05_sq)

    phys_og_rows: list[dict[str, float]] = []
    for sigtot in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        gm_t, gn_t, s_sq, gn_n, hn_n = _og_step(sigtot)
        g_fp_lin = float((g_ref_phys * np.exp(-s_sq)) / gn_n)
        g_fp_hess = float(np.sqrt((h_ref_phys * np.exp(-s_sq)) / hn_n))
        phys_og_rows.append(
            {
                "wf_rms_rad": sigtot,
                "g_true_amp_m": gm_t,
                "g_true_unmod_pywfs": gn_t,
                "g_est_fp_linear": g_fp_lin,
                "g_est_fp_hessian": g_fp_hess,
                "err_pct_linear": 100.0 * (g_fp_lin - gn_t) / gn_t,
                "err_pct_hessian": 100.0 * (g_fp_hess - gn_t) / gn_t,
            }
        )
        print(
            f"[scexao_ctrl] OG sig_tot={sigtot:.2f}: g_amp(m)={gm_t:.3f} | g_phase(n)={gn_t:.3f} | "
            f"fp_lin={g_fp_lin:.3f} ({100*(g_fp_lin-gn_t)/gn_t:+.1f}%) | "
            f"fp_hess={g_fp_hess:.3f} ({100*(g_fp_hess-gn_t)/gn_t:+.1f}%)",
            flush=True,
        )

    print(f"[scexao_ctrl] Section 2 completed in {time.time() - t0:.1f}s", flush=True)

    arrays: dict[str, np.ndarray] = {"ctrl__pidx": opt0.pidx.copy()}
    for kk, vv in snaps_a.items():
        arrays[f"ctrl_a__{kk}"] = np.asarray(vv)
    for kk, vv in snaps_b1.items():
        arrays[f"ctrl_b__{kk}"] = np.asarray(vv)
    for kk, vv in snaps_b2.items():
        arrays[f"ctrl_b__{kk}"] = np.asarray(vv)

    meta = {
        "ncpa_init_rms_rad": 0.20,
        "turb_rms_rad": 0.197,
        "k_modes_a": k_a,
        "k_modes_b": k_b,
        "n_tr_b": n_tr_b,
        "fpm_rad_ld": float(opt0.fpm_rad_ld),
        "lyot_dl_dh_contrast": lyot_dl_dh,
        "static_dh_ncpa_amp": 0.08,
        "static_dh_ncpa_phase": 0.15,
        "psf_half_ld": opt0.psf_half_ld,
        "npb": opt0.nwf,
        "task_a_mod0_clean": hist_a_mod0_clean,
        "task_a_mod0_1e4": hist_a_mod0_1e4,
        "task_b_1dm_clean": hist_b_1dm_clean,
        "task_b_1dm_1e4": hist_b_1dm_1e4,
        "task_b_2dm_1e4": hist_b_2dm_1e4,
        "task_c_physical_og": phys_og_rows,
    }
    return meta, arrays


# ---------------------------------------------------------------------------
# 3. Real 30 s Unmodulated Subaru AO3k + SCExAO Telemetry Validation
# ---------------------------------------------------------------------------


def _load_stream(telem_dir: Path, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    f_list = sorted(telem_dir.glob(f"{prefix}_*.fits"))
    if not f_list:
        raise FileNotFoundError(f"No telemetry FITS matching {prefix}_*.fits in {telem_dir}")
    data_chunks, t_chunks = [], []
    for fp in f_list:
        data_chunks.append(fits.getdata(fp).astype(np.float32))
        txt = fp.with_suffix(".txt")
        arr = np.loadtxt(txt, comments="#", usecols=(3,))
        t_chunks.append(np.atleast_1d(arr).astype(np.float64))
    return np.concatenate(data_chunks, axis=0), np.concatenate(t_chunks, axis=0)


def _crop_psf_cube(cube: np.ndarray, half: int = 24) -> tuple[np.ndarray, int]:
    _, ny, nx = cube.shape
    cy, cx = ny // 2, nx // 2
    sub = cube[:, cy - half : cy + half, cx - half : cx + half]
    return sub.reshape(len(sub), -1).astype(np.float64), 2 * half


def _block_cv_r2(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_blocks: int = 10,
    test_blocks: tuple[int, ...] = (1, 4, 7),
    ridge: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    idx_blocks = np.array_split(np.arange(n), n_blocks)
    te_idx = np.concatenate([idx_blocks[b] for b in test_blocks])
    tr_mask = np.ones(n, dtype=bool)
    tr_mask[te_idx] = False
    tr_idx = np.flatnonzero(tr_mask)

    mu = x[tr_idx].mean(0)
    sd = np.maximum(x[tr_idx].std(0), 1e-8)
    x_tr = np.column_stack([np.ones(len(tr_idx)), (x[tr_idx] - mu) / sd])
    x_te = np.column_stack([np.ones(len(te_idx)), (x[te_idx] - mu) / sd])

    g = x_tr.T @ x_tr
    g[1:, 1:] += ridge * len(tr_idx) * np.eye(x.shape[1])
    w = np.linalg.solve(g, x_tr.T @ y[tr_idx])
    pred_te = x_te @ w
    pred_all = np.column_stack([np.ones(n), (x - mu) / sd]) @ w
    return pred_te, pred_all, tr_idx, te_idx


def _radial_energy_bands(
    arr: np.ndarray, n_bands: int, bins_edges: np.ndarray | None = None
) -> np.ndarray:
    m = arr.shape[1]
    edges = np.linspace(0, m, n_bands + 1, dtype=int) if bins_edges is None else bins_edges
    return np.column_stack([np.mean(arr[:, edges[i] : edges[i + 1]] ** 2, axis=1) for i in range(n_bands)])


def _average_to_exposure(arr: np.ndarray, factor: int) -> np.ndarray:
    n_out = len(arr) // factor
    return arr[: n_out * factor].reshape(n_out, factor, -1).mean(axis=1)


def run_real_telemetry_validation(telem_dir: Path = DEFAULT_TELEM_DIR) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Validate linear, full-Hessian, and 43-feature multi-sensor structured quadratic models
    on real 30 s unmodulated 3-stage polychromatic Subaru AO3k + SCExAO GPU telemetry."""
    t0 = time.time()
    wfs1_m, t_wfs1 = _load_stream(telem_dir, "aol1_modevalWFS")
    wfs2_m, t_wfs2 = _load_stream(telem_dir, "aol2_modevalWFS")
    ll_m, t_ll = _load_stream(telem_dir, "aol3_modevalWFS")

    t0_ref = min(t_wfs1[0], t_wfs2[0], t_ll[0])
    t_wfs1 -= t0_ref
    t_wfs2 -= t0_ref
    t_ll -= t0_ref
    wfs1_m = wfs1_m.reshape(len(wfs1_m), -1).astype(np.float64)
    wfs2_m = wfs2_m.reshape(len(wfs2_m), -1).astype(np.float64)
    ll_m = ll_m.reshape(len(ll_m), -1).astype(np.float64)

    cams = {
        "psf_vis_final": {"pix_per_ld": 2.20, "half": 24},
        "psf_nir_final": {"pix_per_ld": 2.50, "half": 24},
        "psf_nir_coro": {"pix_per_ld": 2.50, "half": 24},
    }
    cam_data: dict[str, dict[str, Any]] = {}
    for cname, cinfo in cams.items():
        cube, t_cam = _load_stream(telem_dir, cname)
        t_cam -= t0_ref
        y_flat, nside = _crop_psf_cube(cube, half=cinfo["half"])
        ax = (np.arange(nside) - nside / 2.0 + 0.5) / cinfo["pix_per_ld"]
        r_ld = np.hypot(ax[:, None], ax[None, :]).ravel()
        cam_data[cname] = {"y": y_flat, "t": t_cam, "nside": nside, "r_ld": r_ld}

    n_psf = len(cam_data["psf_vis_final"]["y"])
    n_base = min(n_psf, len(wfs2_m) // 20, len(wfs1_m) // 10, len(ll_m) // 5) - 3
    sl_psf = slice(1, 1 + n_base)

    # Physical simulation timestamps (col 4 of logshmim .txt is wall-clock logging time!)
    phys_time_s = 30.0
    manifest_p = telem_dir / "telemetry_manifest.json"
    if manifest_p.is_file():
        try:
            phys_time_s = float(json.loads(manifest_p.read_text(encoding="utf-8")).get("phys_time_s", 30.0))
        except Exception:
            phys_time_s = 30.0
    t_phys_10ms = (np.arange(n_psf, dtype=np.float64) + 0.5) * (phys_time_s / float(n_psf))

    # Measure mean net ADU/px behind the IP-S cone coronagraph in 3-9.5 l/D at 10 ms exposure
    y_coro_mean10 = cam_data["psf_nir_coro"]["y"][sl_psf].mean(0)
    r_coro_10 = cam_data["psf_nir_coro"]["r_ld"]
    coro_bias10 = float(np.percentile(y_coro_mean10, 1))
    coro_net_3_9p5 = float((y_coro_mean10[(r_coro_10 >= 3.0) & (r_coro_10 < 9.5)] - coro_bias10).mean())

    # 3A. Lag scan (LLOWFS -> NIR, unmod WFS2 -> Vis)
    lags_ms = np.linspace(-8.0, 8.0, 33)
    lag_ll_lin, lag_ll_quad, lag_w2_lin, lag_w2_quad = [], [], [], []
    y_nir_10 = cam_data["psf_nir_final"]["y"][sl_psf]
    y_vis_10 = cam_data["psf_vis_final"]["y"][sl_psf]
    y_nir_m = FastPCA().fit(y_nir_10.astype(np.float32), k_max=15).transform(y_nir_10.astype(np.float32), 15)
    y_vis_m = FastPCA().fit(y_vis_10.astype(np.float32), k_max=15).transform(y_vis_10.astype(np.float32), 15)

    ll_std = (ll_m - ll_m.mean(0)) / np.maximum(ll_m.std(0), 1e-8)
    w2_25 = (wfs2_m[:, :25] - wfs2_m[:, :25].mean(0)) / np.maximum(wfs2_m[:, :25].std(0), 1e-8)
    z_ll_q = hm.quad_features(ll_std)[:, 1:]
    z_w2_q = hm.quad_features(w2_25)[:, 1:]

    def _lag_avg(feat_hi: np.ndarray, ratio: int, lag_ms: float, dt_ms: float) -> np.ndarray:
        shift = lag_ms / dt_ms
        s_lo = int(np.floor(shift))
        frac = shift - s_lo
        n_hi = len(feat_hi)
        out = np.empty((n_base, feat_hi.shape[1]), dtype=np.float64)
        for i in range(n_base):
            i0 = (1 + i) * ratio + s_lo
            i1 = i0 + ratio
            idx0 = np.clip(np.arange(i0, i1), 0, n_hi - 1)
            idx1 = np.clip(idx0 + 1, 0, n_hi - 1)
            out[i] = ((1.0 - frac) * feat_hi[idx0] + frac * feat_hi[idx1]).mean(0)
        return out

    for lag in lags_ms:
        x_ll_l = _lag_avg(ll_std, 5, lag, 2.0)
        x_ll_q = _lag_avg(z_ll_q, 5, lag, 2.0)
        x_w2_l = _lag_avg(w2_25, 20, lag, 0.5)
        x_w2_q = _lag_avg(z_w2_q, 20, lag, 0.5)
        for x_f, y_t, sink, rdg in (
            (x_ll_l, y_nir_m, lag_ll_lin, 1e-2),
            (x_ll_q, y_nir_m, lag_ll_quad, 5e-2),
            (x_w2_l, y_vis_m, lag_w2_lin, 1e-2),
            (x_w2_q, y_vis_m, lag_w2_quad, 1e-1),
        ):
            p_te, _, _, te_idx = _block_cv_r2(x_f, y_t, ridge=rdg)
            sst = hm.sse(y_t[te_idx].mean(0)[None], y_t[te_idx]).sum()
            sink.append(float(1.0 - hm.sse(p_te, y_t[te_idx]).sum() / max(float(sst), 1e-30)))

    best_lag_ll = float(lags_ms[int(np.argmax(lag_ll_quad))])
    best_lag_w2 = float(lags_ms[int(np.argmax(lag_w2_quad))])

    # 3B. Multi-sensor structured quadratic fusion (43 features) across 10, 50, 100, 200 ms
    ll_10_lin = _lag_avg(ll_std, 5, best_lag_ll, 2.0)
    ll_10_sq = _lag_avg(ll_std**2, 5, best_lag_ll, 2.0)
    ll_10_fullq = _lag_avg(z_ll_q, 5, best_lag_ll, 2.0)
    w2_bands_edges = np.array([0, 10, 30, 60, 120, 250, 450, 700, wfs2_m.shape[1]])
    w1_bands_edges = np.array([0, 15, 50, 150, 400, 900, wfs1_m.shape[1]])
    w2_e_hi = _radial_energy_bands(wfs2_m, 8, w2_bands_edges)
    w1_e_hi = _radial_energy_bands(wfs1_m, 6, w1_bands_edges)
    w2_10_e = _lag_avg(w2_e_hi, 20, best_lag_w2, 0.5)
    w1_10_e = _lag_avg(w1_e_hi, 10, best_lag_w2, 1.0)
    w2_tot_e = np.sum(w2_10_e, axis=1, keepdims=True)
    x_struct_10 = np.column_stack([ll_10_lin, ll_10_sq, w2_10_e, w1_10_e, w2_tot_e])
    x_full_10 = np.column_stack([ll_10_fullq, w2_10_e, w1_10_e, w2_tot_e])

    exp_rows: list[dict[str, Any]] = []
    snaps_2d: dict[str, np.ndarray] = {}
    ts_100ms: dict[str, list[float]] = {}
    cross_regime: dict[str, dict[str, float]] = {}

    for m_avg in (1, 5, 10, 20):
        exp_ms = 10 * m_avg
        x_lin = _average_to_exposure(ll_10_lin, m_avg)
        x_w2e = _average_to_exposure(np.column_stack([w2_10_e, w1_10_e]), m_avg)
        x_str = _average_to_exposure(x_struct_10, m_avg)
        x_ful = _average_to_exposure(x_full_10, m_avg)
        t_exp = t_phys_10ms[sl_psf][: len(x_str) * m_avg].reshape(len(x_str), m_avg).mean(1)
        # Sample-size-aware ridge scaling (prevents overfitting closed-loop LLOWFS terms at N_tr=104-209)
        n_tr_eff = max(0.7 * float(len(x_str)), 1.0)
        r_lin = max(0.10, 3.0 * float(x_lin.shape[1]) / n_tr_eff)
        r_w2e = max(0.10, 3.0 * float(x_w2e.shape[1]) / n_tr_eff)
        r_str = max(0.30, 3.0 * float(x_str.shape[1]) / n_tr_eff)
        r_ful = max(0.30, 3.0 * float(x_ful.shape[1]) / n_tr_eff)

        for cname in ("psf_vis_final", "psf_nir_final", "psf_nir_coro"):
            y_exp = _average_to_exposure(cam_data[cname]["y"][sl_psf], m_avg)
            r_ld = cam_data[cname]["r_ld"]
            nside = cam_data[cname]["nside"]

            p_lin, _, _, te_idx = _block_cv_r2(x_lin, y_exp, ridge=r_lin)
            p_w2e, _, _, _ = _block_cv_r2(x_w2e, y_exp, ridge=r_w2e)
            p_str, p_str_all, _, _ = _block_cv_r2(x_str, y_exp, ridge=r_str)
            p_ful, _, _, _ = _block_cv_r2(x_ful, y_exp, ridge=r_ful)

            y_te = y_exp[te_idx]
            sst = hm.sse(y_te.mean(0)[None], y_te)
            e_lin, e_w2e, e_str, e_ful = (
                hm.sse(p_lin, y_te),
                hm.sse(p_w2e, y_te),
                hm.sse(p_str, y_te),
                hm.sse(p_ful, y_te),
            )

            def _r2m(e_arr: np.ndarray, mask: np.ndarray | None = None) -> float:
                num = float(e_arr.sum() if mask is None else e_arr[mask].sum())
                den = float(sst.sum() if mask is None else sst[mask].sum())
                return float(1.0 - num / max(den, 1e-30))

            noise_var_px = 0.5 * np.mean(np.diff(y_exp, axis=0) ** 2, axis=0)
            sst_per_fr = sst / float(len(y_te))
            sig_var_tot = max(float(np.maximum(sst_per_fr - noise_var_px, 0.0).sum()), 1e-12)
            mse_sig_tot = max(float(np.maximum(e_str / float(len(y_te)) - noise_var_px, 0.0).sum()), 0.0)
            r2_opt_deb = float(1.0 - mse_sig_tot / sig_var_tot)

            exp_rows.append(
                {
                    "exposure_ms": exp_ms,
                    "n_frames": int(len(y_exp)),
                    "camera": cname,
                    "r2_lin_all": _r2m(e_lin),
                    "r2_wfs2_energy_all": _r2m(e_w2e),
                    "r2_struct_all": _r2m(e_str),
                    "r2_full_all": _r2m(e_ful),
                    "r2_struct_optical_debiased": r2_opt_deb,
                    "r2_struct_core": _r2m(e_str, r_ld < 1.5),
                    "r2_struct_1p5_4p5": _r2m(e_str, (r_ld >= 1.5) & (r_ld < 4.5)),
                    "r2_struct_3_6": _r2m(e_str, (r_ld >= 3.0) & (r_ld < 6.0)),
                    "r2_struct_6_9p5": _r2m(e_str, (r_ld >= 6.0) & (r_ld < 9.5)),
                    "r2_lin_3_6": _r2m(e_lin, (r_ld >= 3.0) & (r_ld < 6.0)),
                }
            )

            if exp_ms == 100:
                te_rel = int(len(te_idx) // 2)
                idx_abs = int(te_idx[te_rel])
                snaps_2d[f"real__{cname}_true"] = y_exp[idx_abs].reshape(nside, nside).astype(np.float32)
                snaps_2d[f"real__{cname}_pred"] = p_str[te_rel].reshape(nside, nside).astype(np.float32)
                snaps_2d[f"real__{cname}_mean"] = y_exp.mean(0).reshape(nside, nside).astype(np.float32)
                if cname == "psf_vis_final":
                    ts_100ms["vis_peak_true"] = [float(v) for v in y_exp.max(1)]
                    ts_100ms["vis_peak_pred"] = [float(v) for v in p_str_all.max(1)]
                elif cname == "psf_nir_final":
                    ts_100ms["t_s"] = [float(v) for v in t_exp]
                    ts_100ms["nir_peak_true"] = [float(v) for v in y_exp.max(1)]
                    ts_100ms["nir_peak_pred"] = [float(v) for v in p_str_all.max(1)]
                    ts_100ms["is_test"] = [int(i in set(te_idx.tolist())) for i in range(len(t_exp))]
                elif cname == "psf_nir_coro":
                    dh_m = (r_ld >= 3.0) & (r_ld < 9.5)
                    ts_100ms["coro_dh_true"] = [float(v) for v in y_exp[:, dh_m].mean(1)]
                    ts_100ms["coro_dh_pred"] = [float(v) for v in p_str_all[:, dh_m].mean(1)]

                n_r01 = int(np.searchsorted(t_exp, 20.0))
                mu_r = x_str[:n_r01].mean(0)
                sd_r = np.maximum(x_str[:n_r01].std(0), 1e-8)
                xtr_r = np.column_stack([np.ones(n_r01), (x_str[:n_r01] - mu_r) / sd_r])
                xte_r = np.column_stack([np.ones(len(x_str) - n_r01), (x_str[n_r01:] - mu_r) / sd_r])
                g_r = xtr_r.T @ xtr_r
                r_xr = max(0.30, 3.0 * float(x_str.shape[1]) / max(float(n_r01), 1.0))
                g_r[1:, 1:] += r_xr * n_r01 * np.eye(x_str.shape[1])
                w_r = np.linalg.solve(g_r, xtr_r.T @ y_exp[:n_r01])
                p_r2 = xte_r @ w_r
                y_r2 = y_exp[n_r01:]
                r2_xr = float(1.0 - hm.sse(p_r2, y_r2).sum() / max(float(hm.sse(y_r2.mean(0)[None], y_r2).sum()), 1e-30))
                corr_pk = float(np.corrcoef(y_r2.max(1), p_r2.max(1))[0, 1])
                cross_regime[cname] = {"r2_train_r01_test_r2": r2_xr, "peak_corr_r2": corr_pk}

    print(f"[real_telemetry] Done in {time.time() - t0:.1f}s", flush=True)
    meta = {
        "telemetry_source": str(telem_dir),
        "phys_time_s": float(phys_time_s),
        "coro_10ms_net_adu_3_9p5": float(coro_net_3_9p5),
        "best_lag_llowfs_ms": best_lag_ll,
        "best_lag_wfs2_ms": best_lag_w2,
        "lag_scan": {
            "lags_ms": [float(v) for v in lags_ms],
            "llowfs_to_nir_lin": lag_ll_lin,
            "llowfs_to_nir_quad": lag_ll_quad,
            "wfs2_to_vis_lin": lag_w2_lin,
            "wfs2_to_vis_quad": lag_w2_quad,
        },
        "exposure_scaling": exp_rows,
        "cross_regime_transfer": cross_regime,
        "timeseries_100ms": ts_100ms,
    }
    return meta, snaps_2d


# ---------------------------------------------------------------------------
# Cache orchestrator
# ---------------------------------------------------------------------------


def run_all_experiments(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    telem_dir: Path = DEFAULT_TELEM_DIR,
    force: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "wfspsf_scexao_ips170_cache.json"
    arr_path = cache_dir / "wfspsf_scexao_ips170_arrays.npz"

    if not force and meta_path.is_file() and arr_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(arr_path) as npz:
            arrays = {k: npz[k].copy() for k in npz.files}
        return meta, arrays

    unmod_meta, unmod_arr = run_scexao_unmod_study(cache_dir=cache_dir)
    ctrl_meta, ctrl_arr = run_scexao_unified_control_demo(cache_dir=cache_dir)
    real_meta, real_arr = run_real_telemetry_validation(telem_dir=telem_dir)

    meta: dict[str, Any] = {
        "unmod_small_aberration": unmod_meta,
        "unified_control": ctrl_meta,
        "real_telemetry": real_meta,
    }
    arrays: dict[str, np.ndarray] = {}
    arrays.update(unmod_arr)
    arrays.update(ctrl_arr)
    arrays.update(real_arr)

    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(arr_path, **arrays)
    return meta, arrays


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    m, a = run_all_experiments(force=force_flag)
    print("Cached keys:", list(m.keys()), "arrays:", len(a))
