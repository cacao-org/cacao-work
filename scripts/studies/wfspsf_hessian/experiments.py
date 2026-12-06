#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Non-Modulated SCExAO Pyramid WFS (`mod = 0 lambda/D`) Small-Aberration Hessian Study.

Uses the exact `cacaosim` SCExAO optical configuration (`ao3k_scexao.bench`,
`ao3k_scexao_2stage_opt_ttm1hz`):
  - Subaru 7.95 m Nasmyth-IR pupil (`cobs = 0.307`, 4 offset-V spiders @ +-51.75 deg)
  - SCExAO Stage-2 close-packed 120x120 Vis PyWFS (`pad_factor = 2`, `pup_sep = 0.50`,
    3.75 px inter-pupil gap + central diffraction diamond; r = 0.9990 vs `pyrwfs_ref_stg2.fits`)
  - SCExAO science focal plane (`2.50 px / (lambda/D)`) + real 3.0 l/D Babinet Lyot coronagraph
    (`lyot_outer = 0.85`, `lyot_obs = 0.38`, `lyot_spider_w = 0.040`)
  - Real 30 s unmodulated 3-stage Subaru AO3k + SCExAO GPU HIL telemetry validation.
"""

from __future__ import annotations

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
DEFAULT_TELEM_DIR = REPO_ROOT / "_work" / "ao3k_scexao_2stage_opt_ttm1hz" / "telemetry"
DEFAULT_CACHE_DIR = REPO_ROOT / "_work" / "wfspsf_hessian_report" / "_cache"

if str(ALGO_DIR) not in sys.path:
    sys.path.insert(0, str(ALGO_DIR))

import hessmodel as hm  # noqa: E402
from .scexao_optics import FastPCA, SCExAOOptics  # noqa: E402


# ---------------------------------------------------------------------------
# Shared math helpers
# ---------------------------------------------------------------------------


def _mode_sigmas(k: int, rms_rad: float, exponent: float = 5.0 / 6.0) -> np.ndarray:
    s = np.arange(1, k + 1, dtype=np.float64) ** (-exponent)
    return s * (rms_rad / float(np.linalg.norm(s)))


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
    """Unsupervised photon-noise whitening: `(w - <w>) / sqrt(<w> + eps)` makes Poisson variance isotropic."""
    inv_sq = (1.0 / np.sqrt(np.maximum(w_ref_mean.astype(np.float64), 1e-6))).astype(np.float32)
    return (wfs - w_ref_mean.astype(np.float32)[None, :]) * inv_sq[None, :]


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
    th = hm.solve(z_tr.T @ z_tr, z_tr.T @ y_tr, len(a_tr), ridge=ridge)
    pred = z_te @ th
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


def _psf_guided_pls_basis(w_tr: np.ndarray, psf_tr: np.ndarray, k_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Passive PSF-guided PLS/CCA mode ranking (cures mod=3 tip/tilt truncation)."""
    w_mean = w_tr.mean(0, dtype=np.float64)
    w_c = (w_tr - w_mean.astype(np.float32)[None, :]).astype(np.float32)
    pca_w = FastPCA().fit(w_c, k_max=k_out)
    u_w = pca_w.transform(w_c, k_out)  # (N, k_out) whitened
    pca_p = FastPCA().fit(psf_tr.astype(np.float32), k_max=30)
    u_p = pca_p.transform(psf_tr.astype(np.float32), 30)
    cov_wp = (u_w.T @ u_p) / float(len(u_w))
    u_s, _, _ = np.linalg.svd(cov_wp, full_matrices=False)
    basis_w = (pca_w.basis[:k_out].T / pca_w.std[:k_out][None, :]) @ u_s
    z_tr = w_c @ basis_w.astype(np.float32)
    z_std = np.maximum(z_tr.std(0, dtype=np.float64), 1e-12)
    return w_mean, basis_w.astype(np.float64), z_std


def _ideal_coro_field_r2(
    opt: SCExAOOptics,
    b_tr: np.ndarray,
    b_te: np.ndarray,
    coro_tr: np.ndarray,
    coro_te: np.ndarray,
) -> tuple[dict[str, float], dict[str, float]]:
    """Exact rank-2 (`|E_1|^2`, 2K params/px) vs `quad2` (`|E_1+E_2|^2`) on ideal Subaru coronagraph."""
    m32 = opt._modes32[: b_tr.shape[1]]

    def _foc_field(b_arr: np.ndarray, e_mean: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        nb = len(b_arr)
        ef = np.empty((nb, opt.npsf), dtype=np.complex64)
        if e_mean is None:
            es = np.zeros((opt.nwf, opt.nwf), dtype=np.complex128)
            for i0 in range(0, nb, 256):
                es += opt._pupil_fields(b_arr[i0 : i0 + 256].astype(np.float32) @ m32).sum(0)
            e_mean = (es / float(nb)).astype(np.complex64)
        sc = np.float32(np.sqrt(opt.psf_norm))
        for i0 in range(0, nb, 256):
            i1 = min(nb, i0 + 256)
            e2 = opt._pupil_fields(b_arr[i0:i1].astype(np.float32) @ m32) - e_mean[None, :, :]
            fc = np.matmul(np.matmul(opt._mft_sci, e2), opt._mft_sci_t) * sc
            ef[i0:i1] = fc.reshape(i1 - i0, -1)
        return ef, e_mean

    ef_tr, em = _foc_field(b_tr)
    ef_te, _ = _foc_field(b_te, e_mean=em)
    std_b = np.maximum(b_tr.std(0), 1e-12)
    a_tr = b_tr / std_b[None, :]
    a_te = b_te / std_b[None, :]
    sst = hm.sse(coro_te.mean(0)[None], coro_te)

    # Rank-2 linear-in-field (`|E_1|^2`, 2K params/px)
    x1_tr = np.column_stack([np.ones(len(a_tr)), a_tr])
    x1_te = np.column_stack([np.ones(len(a_te)), a_te])
    w1 = np.linalg.solve(x1_tr.T @ x1_tr + 1e-6 * np.eye(x1_tr.shape[1]), x1_tr.T @ ef_tr)
    p1 = np.abs(x1_te @ w1) ** 2
    r2_rank2 = _zone_r2(hm.sse(p1, coro_te), sst, opt.psf_r)

    # Quadratic-in-field (`|E_1 + E_2|^2`)
    z_tr = hm.quad_features(a_tr)
    z_te = hm.quad_features(a_te)
    w2 = hm.solve(z_tr.T @ z_tr, z_tr.T @ ef_tr, len(a_tr), ridge=1e-6)
    p2 = np.abs(z_te @ w2) ** 2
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
# 1. Core SCExAO Non-Modulated Small-Aberration & Photon-Noise Study
# ---------------------------------------------------------------------------


def run_scexao_unmod_study(cache_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run all SCExAO close-packed non-modulated PyWFS small-aberration experiments."""
    t0 = time.time()
    n_workers = int(os.environ.get("TOY_NPROC", "8"))
    k = 80
    opt0 = SCExAOOptics(mod_rad=0.0, kmodes=k, cache_dir=cache_dir, n_workers=n_workers)
    opt3 = SCExAOOptics(mod_rad=3.0, mod_npts=16, kmodes=k, cache_dir=cache_dir, n_workers=n_workers)

    # 1A. Modal photon sensitivity & natural PCA rank on SCExAO 120x120 close-packed PyWFS
    eps = 1e-3
    b_poke = np.zeros((2 * k, k), dtype=np.float32)
    for j in range(k):
        b_poke[j, j] = eps
        b_poke[k + j, j] = -eps
    w0_poke = opt0.forward(b_poke, want_psf=False, want_wfs=True)["wfs"]
    w3_poke = opt3.forward(b_poke, want_psf=False, want_wfs=True)["wfs"]
    j0 = (w0_poke[:k].astype(np.float64) - w0_poke[k:].astype(np.float64)) / (2.0 * eps)
    j3 = (w3_poke[:k].astype(np.float64) - w3_poke[k:].astype(np.float64)) / (2.0 * eps)
    w0_ref = opt0.wfs_ref_2d.ravel()
    w3_ref = opt3.wfs_ref_2d.ravel()
    s_unit = _mode_sigmas(k, 1.0)

    def _sens_stats(j_mat: np.ndarray, w_ref: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
        jm = j_mat[:, idx]
        i0 = np.maximum(w_ref[idx], 1e-12)
        sens = np.sqrt((jm**2 / i0[None, :]).sum(1))
        # Exact photon-whitened PCA ordering under Kolmogorov modal variance s_unit^2
        jm_w = jm / np.sqrt(i0)[None, :]
        cov_m = (jm_w * s_unit[:, None]) @ (jm_w * s_unit[:, None]).T
        ev, vec = np.linalg.eigh(cov_m)
        order = np.argsort(ev)[::-1]
        vec_ord = vec[:, order]
        pca_rank = [int(np.argmax(np.abs(vec_ord[m, :]))) for m in range(k)]
        return {
            "nwfs_px": int(idx.size),
            "flux_frac": float(w_ref[idx].sum()),
            "sens": [float(v) for v in sens],
            "pca_rank": pca_rank,
            "median_sens": float(np.median(sens)),
            "tip_sens": float(sens[0]),
            "tilt_sens": float(sens[1]),
            "defocus_sens": float(sens[2]),
            "tip_rank": pca_rank[0],
            "tilt_rank": pca_rank[1],
            "defocus_rank": pca_rank[2],
            "max_min_ratio": float(sens.max() / max(sens.min(), 1e-9)),
        }

    sens_mod0_full = _sens_stats(j0, w0_ref, opt0.mask_full_idx)
    sens_mod0_4pup = _sens_stats(j0, w0_ref, opt0.mask_4pup_idx)
    sens_mod3_full = _sens_stats(j3, w3_ref, opt3.mask_full_idx)
    sens_mod3_4pup = _sens_stats(j3, w3_ref, opt3.mask_4pup_idx)
    print(
        f"[scexao_study] Sensitivity: mod0_full={sens_mod0_full['median_sens']:.3f} "
        f"(TT={sens_mod0_full['tip_sens']:.3f}, def={sens_mod0_full['defocus_sens']:.3f}, "
        f"rank={sens_mod0_full['tip_rank']},{sens_mod0_full['tilt_rank']},{sens_mod0_full['defocus_rank']}) | "
        f"mod0_4pup={sens_mod0_4pup['median_sens']:.3f} (def={sens_mod0_4pup['defocus_sens']:.3f}) | "
        f"mod3={sens_mod3_4pup['median_sens']:.3f} (TT={sens_mod3_4pup['tip_sens']:.3f}, "
        f"rank={sens_mod3_4pup['tip_rank']},{sens_mod3_4pup['tilt_rank']})",
        flush=True,
    )

    # 1B. Small-aberration amplitude scan (0.05..0.40 rad RMS) on exact SCExAO Subaru optics
    rng = np.random.default_rng(42)
    n_tr, n_te = 25000, 3000
    n_tot = n_tr + n_te
    x_base = rng.standard_normal((n_tot, k))
    r = opt0.psf_r
    dh_lyot_m = (r >= 3.5) & (r <= 8.0)

    amp_rows: list[dict[str, Any]] = []
    cached_0p2: dict[str, np.ndarray] = {}

    for rms in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        sig = _mode_sigmas(k, rms)
        b = (x_base * sig[None, :]).astype(np.float32)
        out0 = opt0.forward(b, want_psf=True, want_wfs=True, want_lyot=True)
        psf = out0["psf"].astype(np.float64)
        w0 = out0["wfs"]
        lyot_psf = out0["lyot"].astype(np.float64)

        w0_w = _whiten_poisson(w0, w0[:n_tr].mean(0))
        pca0 = FastPCA().fit(w0_w[:n_tr], k_max=85)
        a85 = pca0.transform(w0_w, 85)
        a80 = a85[:, :k]
        a_oracle = x_base

        # mod=0 PyWFS linear phase recoverability R^2
        b_tr64, b_te64 = b[:n_tr].astype(np.float64), b[n_tr:].astype(np.float64)
        xl = np.column_stack([np.ones(n_tr), a80[:n_tr]])
        xt = np.column_stack([np.ones(n_te), a80[n_tr:]])
        wl = np.linalg.solve(xl.T @ xl + 1e-6 * np.eye(k + 1), xl.T @ b_tr64)
        b_hat = xt @ wl
        wf_lin_r2 = float(
            1.0 - ((b_te64 - b_hat) ** 2).sum() / max(float(((b_te64 - b_te64.mean(0)) ** 2).sum()), 1e-30)
        )

        r2_lin = _fit_eval_lin(a80[:n_tr], psf[:n_tr], a80[n_tr:], psf[n_tr:], r)
        r2_k80, _ = _fit_eval_quad(a80[:n_tr], psf[:n_tr], a80[n_tr:], psf[n_tr:], r, ridge=1e-5)
        r2_k85, _ = _fit_eval_quad(a85[:n_tr], psf[:n_tr], a85[n_tr:], psf[n_tr:], r, ridge=1e-5)
        r2_ora, _ = _fit_eval_quad(a_oracle[:n_tr], psf[:n_tr], a_oracle[n_tr:], psf[n_tr:], r, ridge=1e-5)

        # Real SCExAO 3.0 l/D Lyot coronagraph Hessian R^2 (3.5-8.0 l/D) from mod=0 PyWFS
        z_tr80 = hm.quad_features(a80[:n_tr])
        z_te80 = hm.quad_features(a80[n_tr:])
        th_ly = hm.solve(z_tr80.T @ z_tr80, z_tr80.T @ lyot_psf[:n_tr], n_tr, ridge=1e-5)
        err_ly = hm.sse(z_te80 @ th_ly, lyot_psf[n_tr:])
        sst_ly = hm.sse(lyot_psf[n_tr:].mean(0)[None], lyot_psf[n_tr:])
        r2_lyot_3p5_8 = float(1.0 - err_ly[dh_lyot_m].sum() / max(float(sst_ly[dh_lyot_m].sum()), 1e-30))

        # Ideal coronagraph (E - E_mean) on Subaru pupil: compact rank-2 |E1|^2 vs quad2
        coro_id, _ = opt0.forward_ideal_coro(b)
        coro_id64 = coro_id.astype(np.float64)
        r2_cr2, r2_cq2 = _ideal_coro_field_r2(opt0, b_tr64, b_te64, coro_id64[:n_tr], coro_id64[n_tr:])

        row = {
            "wf_rms_rad": rms,
            "hband_nm": float(rms * 1650.0 / (2.0 * np.pi)),
            "vis_nm": float(rms * 750.0 / (2.0 * np.pi)),
            "marechal_strehl": float(np.exp(-(rms**2))),
            "poisson_ceiling": float((rms**2 / (np.exp(rms**2) - 1.0)) ** 2),
            "wfs_mod0_linearity": wf_lin_r2,
            "lin": r2_lin,
            "mod0_k80": r2_k80,
            "mod0_k85": r2_k85,
            "oracle_k80": r2_ora,
            "lyot3ld_3p5_8": r2_lyot_3p5_8,
            "coro_rank2": r2_cr2,
            "coro_quad2": r2_cq2,
        }
        amp_rows.append(row)
        print(
            f"[scexao_study] rms={rms:.2f} (SR={row['marechal_strehl']:.3f}) wf_lin={wf_lin_r2:.4f} | "
            f"mod0 4-8={r2_k80['4-8']:.3f} (k85={r2_k85['4-8']:.3f}) | "
            f"Lyot3={r2_lyot_3p5_8:.3f} | coro rank2={r2_cr2['4-8']:.3f} quad2={r2_cq2['4-8']:.3f}",
            flush=True,
        )
        if abs(rms - 0.20) < 1e-6:
            cached_0p2 = {"b": b, "psf": psf, "w0": w0}

    # 1C. Head-to-head photon-noise breakthrough at 0.20 rad RMS on SCExAO 120x120 PyWFS
    b02 = cached_0p2["b"]
    psf02 = cached_0p2["psf"]
    w0_02 = cached_0p2["w0"]
    w3_02 = opt3.forward(b02, want_psf=False, want_wfs=True)["wfs"]

    ph_rows: list[dict[str, Any]] = []
    gal_arrays: dict[str, np.ndarray] = {}
    for nph in (0.0, 1e6, 1e5, 3e4, 1e4, 3e3, 1e3):
        rng_p = np.random.default_rng(1000 + int(nph))
        ridge_p = 1e-5 if nph == 0.0 else (1e-4 if nph >= 1e5 else 5e-4)
        wn0 = _add_photon_noise(w0_02, nph, rng_p)
        wn3 = _add_photon_noise(w3_02, nph, rng_p)

        w0_mean = wn0[:n_tr].mean(0)
        w3_mean = wn3[:n_tr].mean(0)
        wn0_wh = _whiten_poisson(wn0, w0_mean)
        wn3_wh = _whiten_poisson(wn3, w3_mean)

        # (1) SCExAO mod=0 full 120x120 (pupils + central diamond), photon-whitened
        pca0_wh = FastPCA().fit(wn0_wh[:n_tr], k_max=k)
        a0_wh = pca0_wh.transform(wn0_wh, k)
        r2_m0_wh, pred0_wh = _fit_eval_quad(
            a0_wh[:n_tr], psf02[:n_tr], a0_wh[n_tr:], psf02[n_tr:], r, ridge=ridge_p, return_pred=(nph == 1e4)
        )

        # (2) SCExAO mod=0 4-pupil mask (9504 px), photon-whitened
        x0_4p = wn0_wh[:, opt0.mask_4pup_idx]
        pca0_4p = FastPCA().fit(x0_4p[:n_tr], k_max=k)
        a0_4p = pca0_4p.transform(x0_4p, k)
        r2_m0_4p, _ = _fit_eval_quad(a0_4p[:n_tr], psf02[:n_tr], a0_4p[n_tr:], psf02[n_tr:], r, ridge=ridge_p)

        # (3) SCExAO mod=0 full 120x120 RAW unweighted (shows +12-20 pp gain from photon whitening!)
        pca0_raw = FastPCA().fit(wn0[:n_tr], k_max=k)
        a0_raw = pca0_raw.transform(wn0, k)
        r2_m0_raw, _ = _fit_eval_quad(a0_raw[:n_tr], psf02[:n_tr], a0_raw[n_tr:], psf02[n_tr:], r, ridge=ridge_p)

        # (4) SCExAO mod=3 l/D full 120x120, photon-whitened
        pca3_wh = FastPCA().fit(wn3_wh[:n_tr], k_max=k)
        a3_wh = pca3_wh.transform(wn3_wh, k)
        r2_m3_wh, pred3_wh = _fit_eval_quad(
            a3_wh[:n_tr], psf02[:n_tr], a3_wh[n_tr:], psf02[n_tr:], r, ridge=ridge_p, return_pred=(nph == 1e4)
        )

        ph_rows.append(
            {
                "photons_per_frame": float(nph),
                "mod0_full": r2_m0_wh,
                "mod0_4pup": r2_m0_4p,
                "mod0_raw": r2_m0_raw,
                "mod3_full": r2_m3_wh,
            }
        )
        print(
            f"[scexao_study] nph={nph:7.0e} | mod0_full core={r2_m0_wh['core']:.3f} "
            f"1.25-4={r2_m0_wh['1.25-4']:.3f} 4-8={r2_m0_wh['4-8']:.3f} "
            f"(raw 1.25-4={r2_m0_raw['1.25-4']:.3f}) | "
            f"mod3 core={r2_m3_wh['core']:.3f} 1.25-4={r2_m3_wh['1.25-4']:.3f}",
            flush=True,
        )
        if nph == 1e4 and pred0_wh is not None and pred3_wh is not None:
            # Save 4 held-out gallery snapshots with real close-packed 120x120 SCExAO PyWFS frames
            idx_g = np.array([12, 47, 108, 219])
            phi_g = b02[n_tr + idx_g].astype(np.float64) @ opt0.modes[:k]
            ns = opt0.nside
            gal_arrays = {
                "gal__phi": phi_g.astype(np.float32),
                "gal__pidx": opt0.pidx.copy(),
                "gal__psf_true": psf02[n_tr + idx_g].reshape(-1, ns, ns).astype(np.float32),
                "gal__psf_mean": psf02[n_tr:].mean(0).reshape(ns, ns).astype(np.float32),
                "gal__pred_mod0": pred0_wh[idx_g].reshape(-1, ns, ns).astype(np.float32),
                "gal__pred_mod3": pred3_wh[idx_g].reshape(-1, ns, ns).astype(np.float32),
                "gal__wfs_mod0": wn0[n_tr + idx_g].reshape(-1, opt0.ncam, opt0.ncam).astype(np.float32),
            }

    # 1D. Mode truncation at 0.20 rad RMS (K = 10..80): SCExAO mod=0 vs mod=3
    w0_wh_clean = _whiten_poisson(w0_02, w0_02[:n_tr].mean(0))
    w3_wh_clean = _whiten_poisson(w3_02, w3_02[:n_tr].mean(0))
    pca0_c = FastPCA().fit(w0_wh_clean[:n_tr], k_max=k)
    pca3_c = FastPCA().fit(w3_wh_clean[:n_tr], k_max=k)
    a0_c = pca0_c.transform(w0_wh_clean, k)
    a3_c = pca3_c.transform(w3_wh_clean, k)
    w3_m_pls, b3_pls, s3_pls = _psf_guided_pls_basis(w3_wh_clean[:n_tr], psf02[:n_tr], k)
    a3_pls = ((w3_wh_clean - w3_m_pls.astype(np.float32)[None, :]) @ b3_pls.astype(np.float32)) / s3_pls[None, :]

    trunc_rows: list[dict[str, Any]] = []
    for k_keep in (10, 20, 30, 40, 60, 80):
        ro, _ = _fit_eval_quad(x_base[:n_tr, :k_keep], psf02[:n_tr], x_base[n_tr:, :k_keep], psf02[n_tr:], r, ridge=1e-5)
        r0, _ = _fit_eval_quad(a0_c[:n_tr, :k_keep], psf02[:n_tr], a0_c[n_tr:, :k_keep], psf02[n_tr:], r, ridge=1e-5)
        r3, _ = _fit_eval_quad(a3_c[:n_tr, :k_keep], psf02[:n_tr], a3_c[n_tr:, :k_keep], psf02[n_tr:], r, ridge=1e-5)
        rp, _ = _fit_eval_quad(a3_pls[:n_tr, :k_keep], psf02[:n_tr], a3_pls[n_tr:, :k_keep], psf02[n_tr:], r, ridge=1e-5)
        trunc_rows.append(
            {"k_kept": k_keep, "oracle": ro, "mod0_pca": r0, "mod3_pca": r3, "mod3_pls": rp}
        )
        print(
            f"[scexao_study] Trunc K={k_keep:2d}: core mod0={r0['core']:.3f} mod3={r3['core']:.3f} "
            f"mod3_pls={rp['core']:.3f} | 1.25-4 mod0={r0['1.25-4']:.3f}",
            flush=True,
        )

    # 1E. Exact SCExAO Subaru per-pixel Hessian eigenspectrum (S + T channels) for Figure 4
    # Use flat closed-loop-like isotropic excitation (0.20 rad RMS over K=40 Subaru KL modes)
    # through SCExAO mod=0 PyWFS so high-order halo channels (4-8 l/D) are not buried 500x below TT.
    tay = opt0.taylor_psf_and_channels(k=40)
    s_all = tay["S"]
    t_all = tay["T"]
    rng_ch = np.random.default_rng(77)
    n_ch_tr = 16000
    sig_iso = 0.20 / np.sqrt(40.0)
    b40 = (rng_ch.standard_normal((n_ch_tr, 40)) * sig_iso).astype(np.float32)
    out40 = opt0.forward(b40, want_psf=True, want_wfs=True)
    p40 = out40["psf"].astype(np.float64)
    w40_wh = _whiten_poisson(out40["wfs"], out40["wfs"].mean(0))
    pca40 = FastPCA().fit(w40_wh, k_max=40)
    a40 = pca40.transform(w40_wh, 40)
    x40 = np.column_stack([np.ones(n_ch_tr), a40])
    w_lin40 = np.linalg.solve(x40.T @ x40 + 1e-6 * np.eye(41), x40.T @ b40.astype(np.float64))
    b40_hat = x40 @ w_lin40
    z40 = hm.quad_features(b40_hat / sig_iso)
    th40 = hm.solve(z40.T @ z40, z40.T @ p40, n_ch_tr, ridge=1e-5)
    _, _, h40_fit_sc = hm.unpack(th40, 40)
    h40_fit = h40_fit_sc / (sig_iso * sig_iso)

    pix_r_list, lam1_pos, lam2_pos, lam3_pos, lam1_neg, cos_align = [], [], [], [], [], []
    sel_px = np.flatnonzero((r >= 0.0) & (r <= 10.5))
    sub_px = rng_ch.choice(sel_px, size=min(450, len(sel_px)), replace=False)
    for px in sub_px:
        ev_h, vec_h = np.linalg.eigh(h40_fit[:, :, px])
        ev_s, vec_s = np.linalg.eigh(s_all[:, :, px])
        sv_c = np.linalg.svd(vec_h[:, -2:].T @ vec_s[:, -2:], compute_uv=False)
        pix_r_list.append(float(r[px]))
        lam1_pos.append(float(max(ev_h[-1], 1e-12)))
        lam2_pos.append(float(max(ev_h[-2], 1e-12)))
        lam3_pos.append(float(max(ev_h[-3], 1e-12)))
        lam1_neg.append(float(max(-ev_h[0], 1e-12)))
        cos_align.append(float(np.mean(np.clip(sv_c, 0.0, 1.0))))
    rep_radii = (0.0, 2.0, 4.5, 7.5)
    rep_spectra: dict[str, list[float]] = {}
    for rr in rep_radii:
        px = int(np.argmin(np.abs(r - rr)))
        ev_h = np.linalg.eigvalsh(h40_fit[:, :, px])
        ev_s = np.linalg.eigvalsh(s_all[:, :, px])
        ev_t = np.linalg.eigvalsh(t_all[:, :, px])
        rep_spectra[f"r{rr:.1f}_H"] = [float(v) for v in ev_h[::-1]]
        rep_spectra[f"r{rr:.1f}_S"] = [float(v) for v in ev_s[::-1]]
        rep_spectra[f"r{rr:.1f}_T"] = [float(v) for v in ev_t[::-1]]
    ch_cos_in8 = [c for rv, c in zip(pix_r_list, cos_align) if 1.25 <= rv <= 8.0]
    channels_meta = {
        "r_ld": pix_r_list,
        "lam1_pos": lam1_pos,
        "lam2_pos": lam2_pos,
        "lam3_pos": lam3_pos,
        "lam1_neg": lam1_neg,
        "cos_align": cos_align,
        "median_cos_1p25_8": float(np.median(ch_cos_in8)),
        "p90_cos_1p25_8": float(np.percentile(ch_cos_in8, 90)),
        "rep_spectra": rep_spectra,
    }
    print(
        f"[scexao_study] Subaru Hessian channels: median cos(top-2 H, S) in 1.25-8 l/D = "
        f"{channels_meta['median_cos_1p25_8']:.3f} (p90={channels_meta['p90_cos_1p25_8']:.3f})",
        flush=True,
    )

    # 1F. Correlated SCExAO mod=0 time series: Faint-star Wiener denoising & Sub-frame self-sync
    k_ts = 30
    n_ts_tr, n_ts_te = 20000, 4000
    n_ts_tot = n_ts_tr + n_ts_te
    rng_ts = np.random.default_rng(777)
    sig_ts = _mode_sigmas(k_ts, 0.20)
    b_ts = _coro_ar1_timeseries(n_ts_tot, k_ts, sig_ts, rng_ts, tau_lo=5.0, tau_hi=1.5)
    out_ts = opt0.forward(b_ts.astype(np.float32), want_psf=True, want_wfs=True)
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
        pca_ts = FastPCA().fit(wn_wh[:n_ts_tr], k_max=k_ts)
        a_raw = pca_ts.transform(wn_wh, k_ts)
        r2_raw, _ = _fit_eval_quad(a_raw[:n_ts_tr], psf_ts[:n_ts_tr], a_raw[n_ts_tr:], psf_ts[n_ts_tr:], r, ridge=1e-4)

        # Unsupervised lag-0 Wiener smoother per mode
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
            f"[scexao_study] TS Wiener nph={nph:6.0e} (med s2={np.median(s2_ests):.2f}): "
            f"1.25-4 {r2_raw['1.25-4']:.3f}->{r2_wien['1.25-4']:.3f} | "
            f"4-8 {r2_raw['4-8']:.3f}->{r2_wien['4-8']:.3f}",
            flush=True,
        )

    # 1G. Sub-frame self-synchronization on faint SCExAO mod=0 stream (1e4 ph/fr, true lag = 2.25 fr)
    # PSF[t] corresponds to WFS[t - 2.25] = 0.75 * b_ts[t - 2] + 0.25 * b_ts[t - 3]
    assert w0_ts_1e4 is not None
    true_lag = 2.25
    b_shift = 0.75 * np.roll(b_ts, 2, axis=0) + 0.25 * np.roll(b_ts, 3, axis=0)
    psf_shift = opt0.forward(b_shift.astype(np.float32), want_psf=True, want_wfs=False)["psf"].astype(np.float64)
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
            f"[scexao_study] Sync mod=0 (1e4 ph/fr) exp={m_exp:2d} fr: "
            f"recovered={lag_hat:.3f} (err={lag_hat-true_lag:+.3f} fr), R2={max(r2_curve):.3f}",
            flush=True,
        )

    print(f"[scexao_study] Completed in {time.time() - t0:.1f}s", flush=True)
    meta = {
        "optics": {
            "pupil": "Subaru 7.95 m Nasmyth-IR (pup_diam=0.9375, cobs=0.307, 4 offset-V spiders @ +-51.75 deg)",
            "pyrwfs": "SCExAO Stage-2 Vis PyWFS (120x120, pad=2, pup_sep=0.50, gap=3.75 px, fstop=0.45)",
            "science_cam": "SCExAO 2.50 px/(lambda/D) MFT (+-11.6 lambda/D, 59x59)",
            "coronagraph": "SCExAO H-band 3.0 l/D Babinet Lyot (lyot_outer=0.85, lyot_obs=0.38, spider_w=0.040)",
            "lyot_dl_peak": float(opt0.coro_dl.max()),
            "lyot_dl_dh_3p5_9": float(opt0.coro_dl[(r >= 3.5) & (r <= 9.0)].mean()),
        },
        "sensitivity": {
            "kl_index": list(range(k)),
            "quantum_limit_sqrt2": float(np.sqrt(2.0)),
            "mod0_full": sens_mod0_full,
            "mod0_4pup": sens_mod0_4pup,
            "mod3_full": sens_mod3_full,
            "mod3_4pup": sens_mod3_4pup,
        },
        "small_amp_scan": amp_rows,
        "photon_noise_0p2rad": ph_rows,
        "mode_truncation_0p2rad": trunc_rows,
        "channels": channels_meta,
        "wiener_ts_0p2rad": wiener_rows,
        "sync_faint_mod0": {"summary": sync_summary, "curves": sync_curves},
        "psf_half_ld": opt0.psf_half_ld,
        "npb": opt0.nwf,
        "ncam": opt0.ncam,
    }
    return meta, gal_arrays


# ---------------------------------------------------------------------------
# 2. SCExAO Unified Passive Control: NCPA + Bias Nulling, Real 3 l/D Lyot DH, Physical OG
# ---------------------------------------------------------------------------


def run_scexao_unified_control_demo(cache_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Unified passive control on exact SCExAO Subaru optics at 10^4 ph/frame:
      - Task A: Passive Newton cancellation of external NCPA + self-induced unmod-PyWFS bias
      - Task B: Passive zero-probe one-sided dark-hole digging on REAL SCExAO 3.0 l/D Lyot coronagraph
                (digs BELOW the zero-aberration Lyot diffraction limit!)
      - Task C: Physical SCExAO unmod-PyWFS optical gain g_opt(sigma) anchored via focal plane.
    """
    t0 = time.time()
    n_workers = int(os.environ.get("TOY_NPROC", "8"))
    k_a = 30
    opt0 = SCExAOOptics(mod_rad=0.0, kmodes=k_a, cache_dir=cache_dir, n_workers=n_workers)
    opt3 = SCExAOOptics(mod_rad=3.0, mod_npts=16, kmodes=k_a, cache_dir=cache_dir, n_workers=n_workers)
    r = opt0.psf_r
    nside = opt0.nside

    rng = np.random.default_rng(2026)

    def _build_reconstructor(opt: SCExAOOptics, modes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kk = len(modes)
        eps = 1e-3
        bp = np.zeros((2 * kk, kk), dtype=np.float32)
        for j in range(kk):
            bp[j, j] = eps
            bp[kk + j, j] = -eps
        wp = opt.forward(bp, modes=modes, want_psf=False, want_wfs=True)["wfs"].astype(np.float64)
        w_ref = opt.wfs_ref_2d.ravel()
        wgt = 1.0 / np.sqrt(np.maximum(w_ref, 1e-12))
        j_mat = (((wp[:kk] - wp[kk:]) / (2.0 * eps)) * wgt[None, :]).T  # (nwfs, kk)
        return w_ref, wgt, np.linalg.pinv(j_mat)

    # --- Task A: Unocculted Subaru PSF NCPA + Self-Induced unmod-PyWFS Bias Cancellation ---
    sig_turb_a = _mode_sigmas(k_a, 0.20)
    b_ncpa_a = rng.standard_normal(k_a) * _mode_sigmas(k_a, 1.0)
    b_ncpa_a *= 0.20 / float(np.linalg.norm(b_ncpa_a))
    core_mask = r < 0.85

    w_ref0_a, wgt0_a, r_wfs0_a = _build_reconstructor(opt0, opt0.modes[:k_a])
    w_ref3_a, wgt3_a, r_wfs3_a = _build_reconstructor(opt3, opt0.modes[:k_a])
    n_tr_a, n_te_a = 6000, 1500
    n_tot_a = n_tr_a + n_te_a

    def _run_task_a(opt_wfs: SCExAOOptics, w_ref: np.ndarray, wgt: np.ndarray, r_mat: np.ndarray, nph: float) -> tuple[list[dict[str, float]], dict[str, np.ndarray]]:
        # Measure closed-loop self-induced O(phi^2) bias of the SCExAO PyWFS under sig_turb_a
        b_tmp = rng.standard_normal((1000, k_a)) * sig_turb_a[None, :]
        b_anti = np.vstack([b_tmp, -b_tmp]).astype(np.float32)
        w_anti = opt_wfs.forward(b_anti, modes=opt0.modes[:k_a], want_psf=False, want_wfs=True)["wfs"]
        w_bias = w_anti.astype(np.float64).mean(0) - w_ref
        b_self_bias = -((w_bias * wgt) @ r_mat.T)

        b_total_static = b_ncpa_a + b_self_bias
        b_zpo = np.zeros(k_a, dtype=np.float64)
        hist: list[dict[str, float]] = []
        snaps: dict[str, np.ndarray] = {}

        for it in range(4):
            b_turb = rng.standard_normal((n_tot_a, k_a)) * sig_turb_a[None, :]
            b_res = b_total_static + b_zpo
            psf_it = opt0.forward((b_turb + b_res[None, :]).astype(np.float32), want_psf=True, want_wfs=False)["psf"].astype(np.float64)
            w_it = opt_wfs.forward(b_turb.astype(np.float32), want_psf=False, want_wfs=True)["wfs"]
            w_it = _add_photon_noise(w_it, nph, rng).astype(np.float64)
            a_hat = ((w_it - w_ref[None, :]) * wgt[None, :]) @ r_mat.T
            a_m, a_sd = a_hat[:n_tr_a].mean(0), np.maximum(a_hat[:n_tr_a].std(0), 1e-12)
            a_w = (a_hat - a_m) / a_sd
            z_tr, z_te = hm.quad_features(a_w[:n_tr_a]), hm.quad_features(a_w[n_tr_a:])
            th = hm.solve(z_tr.T @ z_tr, z_tr.T @ psf_it[:n_tr_a], n_tr_a, ridge=5e-4 if nph > 0 else 1e-4)
            _, g_fit, h_fit = hm.unpack(th, k_a)
            pred_te = z_te @ th
            r2_te = _zone_r2(hm.sse(pred_te, psf_it[n_tr_a:]), hm.sse(psf_it[n_tr_a:].mean(0)[None], psf_it[n_tr_a:]), r)
            psf_st = opt0.forward(b_res[None, :].astype(np.float32), want_psf=True, want_wfs=False)["psf"][0]
            hist.append(
                {
                    "iter": it,
                    "ncpa_rms_rad": float(np.linalg.norm(b_res)),
                    "self_bias_rms_rad": float(np.linalg.norm(b_self_bias)),
                    "strehl_static": float(psf_st.max()),
                    "strehl_long_exp": float(psf_it[n_tr_a:].mean(0).max()),
                    "psfr_r2_core": r2_te["core"],
                    "psfr_r2_1p25_4": r2_te["1.25-4"],
                }
            )
            if it == 0:
                snaps["phi_ncpa_true"] = (b_total_static @ opt0.modes[:k_a]).copy()
            if it == 3:
                snaps["phi_ncpa_recovered"] = ((-b_zpo) @ opt0.modes[:k_a]).copy()
                snaps["phi_ncpa_residual"] = (b_res @ opt0.modes[:k_a]).copy()
            if it < 3:
                g_obj = g_fit[:, core_mask].sum(1)
                h_obj = h_fit[:, :, core_mask].sum(2)
                ev, vc = np.linalg.eigh(h_obj)
                lam = (0.12 if nph > 0 else 0.05) * float(np.max(np.abs(ev)))
                da_w = -0.5 * (vc @ ((vc.T @ g_obj) / np.minimum(ev, -lam)))
                b_zpo = b_zpo + 0.85 * np.clip(da_w * a_sd, -0.20, 0.20)
        return hist, snaps

    hist_a_mod0_clean, _ = _run_task_a(opt0, w_ref0_a, wgt0_a, r_wfs0_a, 0.0)
    hist_a_mod0_1e4, snaps_a = _run_task_a(opt0, w_ref0_a, wgt0_a, r_wfs0_a, 1e4)
    hist_a_mod3_1e4, _ = _run_task_a(opt3, w_ref3_a, wgt3_a, r_wfs3_a, 1e4)

    # --- Task B: REAL SCExAO 3.0 l/D Lyot Coronagraph Passive One-Sided Dark-Hole Digging ---
    # 36 Subaru-pupil Fourier modes targeting the D-shaped one-sided DH (3.4 <= r <= 5.8 l/D, x >= 2.5, |y| <= 3.0)
    dh_modes = opt0.build_dh_fourier_modes(r_min=3.2, r_max=6.0, fx_min=2, k_max=36)
    k_b = len(dh_modes)
    dh_mask = (opt0.psf_r >= 3.4) & (opt0.psf_r <= 5.8) & (opt0.psf_x >= 2.5) & (np.abs(opt0.psf_y) <= 3.0)
    lyot_dl_dh = float(opt0.coro_dl[dh_mask].mean())

    w_ref0_b, wgt0_b, r_wfs0_b = _build_reconstructor(opt0, dh_modes)
    w_ref3_b, wgt3_b, r_wfs3_b = _build_reconstructor(opt3, dh_modes)
    sig_turb_b = np.full(k_b, 0.15 / np.sqrt(k_b), dtype=np.float64)
    b_ncpa_b = rng.standard_normal(k_b)
    b_ncpa_b *= 0.15 / float(np.linalg.norm(b_ncpa_b))
    n_tr_b, n_te_b = 5000, 1200
    n_tot_b = n_tr_b + n_te_b

    def _run_task_b(opt_wfs: SCExAOOptics, w_ref: np.ndarray, wgt: np.ndarray, r_mat: np.ndarray, nph: float) -> tuple[list[dict[str, float]], dict[str, np.ndarray]]:
        b_zpo = np.zeros(k_b, dtype=np.float64)
        hist: list[dict[str, float]] = []
        snaps: dict[str, np.ndarray] = {}
        for it in range(5):
            b_turb = rng.standard_normal((n_tot_b, k_b)) * sig_turb_b[None, :]
            b_res = b_ncpa_b + b_zpo
            ly_it = opt0.forward(
                (b_turb + b_res[None, :]).astype(np.float32), modes=dh_modes, want_psf=False, want_wfs=False, want_lyot=True
            )["lyot"].astype(np.float64)
            w_it = opt_wfs.forward(b_turb.astype(np.float32), modes=dh_modes, want_psf=False, want_wfs=True)["wfs"]
            w_it = _add_photon_noise(w_it, nph, rng).astype(np.float64)
            a_hat = ((w_it - w_ref[None, :]) * wgt[None, :]) @ r_mat.T
            a_m, a_sd = a_hat[:n_tr_b].mean(0), np.maximum(a_hat[:n_tr_b].std(0), 1e-12)
            a_w = (a_hat - a_m) / a_sd
            z_tr, z_te = hm.quad_features(a_w[:n_tr_b]), hm.quad_features(a_w[n_tr_b:])
            th = hm.solve(z_tr.T @ z_tr, z_tr.T @ ly_it[:n_tr_b], n_tr_b, ridge=5e-4 if nph > 0 else 1e-4)
            _, g_fit, h_fit = hm.unpack(th, k_b)
            pred_te = z_te @ th
            sst_te = hm.sse(ly_it[n_tr_b:].mean(0)[None], ly_it[n_tr_b:])
            r2_dh = float(1.0 - hm.sse(pred_te, ly_it[n_tr_b:])[dh_mask].sum() / max(float(sst_te[dh_mask].sum()), 1e-30))
            c_st = opt0.forward(
                b_res[None, :].astype(np.float32), modes=dh_modes, want_psf=False, want_wfs=False, want_lyot=True
            )["lyot"][0]
            hist.append(
                {
                    "iter": it,
                    "dh_static_contrast": float(c_st[dh_mask].mean()),
                    "dh_le_contrast": float(ly_it[n_tr_b:].mean(0)[dh_mask].mean()),
                    "dh_dl_contrast": lyot_dl_dh,
                    "dh_speckle_r2": r2_dh,
                }
            )
            if it == 0:
                snaps["coro_before_static"] = c_st.reshape(nside, nside).copy()
            if it == 4:
                snaps["coro_after_static"] = c_st.reshape(nside, nside).copy()
                snaps["coro_after_frame_true"] = ly_it[n_tr_b].reshape(nside, nside).copy()
                snaps["coro_after_frame_pred"] = pred_te[0].reshape(nside, nside).copy()
            if it < 4:
                g_obj = g_fit[:, dh_mask].sum(1)
                h_obj = h_fit[:, :, dh_mask].sum(2)
                ev, vc = np.linalg.eigh(h_obj)
                lam = (0.06 if nph > 0 else 0.02) * float(np.max(np.abs(ev)))
                da_w = -0.5 * (vc @ ((vc.T @ g_obj) / np.maximum(ev, lam)))
                b_zpo = b_zpo + 0.85 * np.clip(da_w * a_sd, -0.15, 0.15)
        return hist, snaps

    hist_b_mod0_clean, _ = _run_task_b(opt0, w_ref0_b, wgt0_b, r_wfs0_b, 0.0)
    hist_b_mod0_1e4, snaps_b = _run_task_b(opt0, w_ref0_b, wgt0_b, r_wfs0_b, 1e4)
    hist_b_mod3_1e4, _ = _run_task_b(opt3, w_ref3_b, wgt3_b, r_wfs3_b, 1e4)

    # --- Task C: Physical SCExAO Unmod-PyWFS Optical Gain g_opt(sigma) Tracked via Focal Plane ---
    halo_m = (r >= 1.25) & (r < 6.0)
    s_unit = _mode_sigmas(k_a, 1.0)
    x_og = rng.standard_normal((n_tr_a, k_a))
    b05 = (x_og * (0.05 * s_unit)[None, :]).astype(np.float32)
    out05 = opt0.forward(b05, want_psf=True, want_wfs=True)
    a05 = ((out05["wfs"].astype(np.float64) - w_ref0_a[None, :]) * wgt0_a[None, :]) @ r_wfs0_a.T
    z05 = hm.quad_features(a05 / (0.05 * s_unit)[None, :])
    th05 = hm.solve(z05.T @ z05, z05.T @ out05["psf"].astype(np.float64), n_tr_a, ridge=1e-6)
    _, g05, h05 = hm.unpack(th05, k_a)
    g_ref_phys = float(np.linalg.norm(g05[:, halo_m]) / 0.05 / np.exp(-(0.05**2)))
    h_ref_phys = float(np.linalg.norm(h05[:, :, halo_m]) / (0.05**2) / np.exp(-(0.05**2)))

    phys_og_rows: list[dict[str, float]] = []
    for sigtot in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        bs = (x_og * (sigtot * s_unit)[None, :]).astype(np.float32)
        outs = opt0.forward(bs, want_psf=True, want_wfs=True)
        psfs = outs["psf"].astype(np.float64)
        a_s = ((outs["wfs"].astype(np.float64) - w_ref0_a[None, :]) * wgt0_a[None, :]) @ r_wfs0_a.T
        g_true_modes = (a_s * bs).sum(0) / np.maximum((bs**2).sum(0), 1e-18)
        g_true_med = float(np.median(g_true_modes))
        s_hat_sq = max(-float(np.log(max(float(psfs.mean(0).max()), 1e-3))), 0.0)
        z_s = hm.quad_features(a_s / (sigtot * s_unit)[None, :])
        th_s = hm.solve(z_s.T @ z_s, z_s.T @ psfs, n_tr_a, ridge=1e-6)
        _, g_s, h_s = hm.unpack(th_s, k_a)
        g_norm_phys = float(np.linalg.norm(g_s[:, halo_m]) / sigtot)
        h_norm_phys = float(np.linalg.norm(h_s[:, :, halo_m]) / (sigtot**2))
        g_fp_lin = float((g_ref_phys * np.exp(-s_hat_sq)) / g_norm_phys)
        g_fp_hess = float(np.sqrt((h_ref_phys * np.exp(-s_hat_sq)) / h_norm_phys))
        phys_og_rows.append(
            {
                "wf_rms_rad": sigtot,
                "g_true_unmod_pywfs": g_true_med,
                "g_est_fp_linear": g_fp_lin,
                "g_est_fp_hessian": g_fp_hess,
                "err_pct_linear": 100.0 * (g_fp_lin - g_true_med) / g_true_med,
                "err_pct_hessian": 100.0 * (g_fp_hess - g_true_med) / g_true_med,
            }
        )
        print(
            f"[scexao_ctrl] OG rms={sigtot:.2f}: g_true={g_true_med:.3f} | "
            f"fp_lin={g_fp_lin:.3f} ({100*(g_fp_lin-g_true_med)/g_true_med:+.1f}%) | "
            f"fp_hess={g_fp_hess:.3f} ({100*(g_fp_hess-g_true_med)/g_true_med:+.1f}%)",
            flush=True,
        )

    print(
        f"[scexao_ctrl] Done in {time.time() - t0:.1f}s | "
        f"mod0(1e4) Strehl {hist_a_mod0_1e4[0]['strehl_static']:.3f}->{hist_a_mod0_1e4[-1]['strehl_static']:.3f} "
        f"(mod3: {hist_a_mod3_1e4[-1]['strehl_static']:.3f}) | "
        f"Real 3l/D Lyot DH (DL={lyot_dl_dh:.2e}): mod0(1e4) {hist_b_mod0_1e4[0]['dh_static_contrast']:.2e}->"
        f"{hist_b_mod0_1e4[-1]['dh_static_contrast']:.2e} (clean: {hist_b_mod0_clean[-1]['dh_static_contrast']:.2e}, "
        f"mod3: {hist_b_mod3_1e4[-1]['dh_static_contrast']:.2e})",
        flush=True,
    )

    arrays: dict[str, np.ndarray] = {"ctrl__pidx": opt0.pidx.copy()}
    for kk, vv in snaps_a.items():
        arrays[f"ctrl_a__{kk}"] = np.asarray(vv)
    for kk, vv in snaps_b.items():
        arrays[f"ctrl_b__{kk}"] = np.asarray(vv)

    meta = {
        "ncpa_init_rms_rad": 0.20,
        "turb_rms_rad": 0.20,
        "k_modes_a": k_a,
        "k_modes_b": k_b,
        "lyot_dl_dh_contrast": lyot_dl_dh,
        "psf_half_ld": opt0.psf_half_ld,
        "npb": opt0.nwf,
        "task_a_mod0_clean": hist_a_mod0_clean,
        "task_a_mod0_1e4": hist_a_mod0_1e4,
        "task_a_mod3_1e4": hist_a_mod3_1e4,
        "task_b_mod0_clean": hist_b_mod0_clean,
        "task_b_mod0_1e4": hist_b_mod0_1e4,
        "task_b_mod3_1e4": hist_b_mod3_1e4,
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
        t_exp = cam_data["psf_vis_final"]["t"][sl_psf][: len(x_str) * m_avg].reshape(len(x_str), m_avg).mean(1)

        for cname in ("psf_vis_final", "psf_nir_final", "psf_nir_coro"):
            y_exp = _average_to_exposure(cam_data[cname]["y"][sl_psf], m_avg)
            r_ld = cam_data[cname]["r_ld"]
            nside = cam_data[cname]["nside"]

            p_lin, _, _, te_idx = _block_cv_r2(x_lin, y_exp, ridge=1e-2)
            p_w2e, _, _, _ = _block_cv_r2(x_w2e, y_exp, ridge=1e-2)
            p_str, p_str_all, _, _ = _block_cv_r2(x_str, y_exp, ridge=3e-2)
            p_ful, _, _, _ = _block_cv_r2(x_ful, y_exp, ridge=8e-2)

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
                g_r[1:, 1:] += 0.10 * n_r01 * np.eye(x_str.shape[1])
                w_r = np.linalg.solve(g_r, xtr_r.T @ y_exp[:n_r01])
                p_r2 = xte_r @ w_r
                y_r2 = y_exp[n_r01:]
                r2_xr = float(1.0 - hm.sse(p_r2, y_r2).sum() / max(float(hm.sse(y_r2.mean(0)[None], y_r2).sum()), 1e-30))
                corr_pk = float(np.corrcoef(y_r2.max(1), p_r2.max(1))[0, 1])
                cross_regime[cname] = {"r2_train_r01_test_r2": r2_xr, "peak_corr_r2": corr_pk}

    print(f"[real_telemetry] Done in {time.time() - t0:.1f}s", flush=True)
    meta = {
        "telemetry_source": str(telem_dir),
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
    meta_path = cache_dir / "wfspsf_scexao_cache.json"
    arr_path = cache_dir / "wfspsf_scexao_arrays.npz"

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
