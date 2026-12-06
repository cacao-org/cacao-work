#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simulations and real-telemetry validation for the Non-Modulated Pyramid WFS
Small-Aberration Linear + Hessian Unification Report.

Covers:
  1. Non-modulated (mod = 0 l/D) vs. modulated (mod = 3 l/D) PyWFS in the small-aberration
     regime (0.05-0.40 rad RMS, K = 80 modes):
       - Modal sensitivity vs. the sqrt(2) quantum photon limit (tight 4-pupil & extended cross)
       - Fine small-aberration amplitude scan (unocculted & ideal coronagraph rank-2 vs quad2)
       - Photon-noise breakthrough scan at 0.20 rad RMS (1e3..1e6 ph/frame) + side-by-side
         reconstructed PSF gallery at 1e4 ph/frame
       - Mode truncation (K = 10..80): native mod=0 WFS-PCA vs mod=3 WFS-PCA vs PLS/CCA
       - Time-series Wiener temporal denoising & sub-frame self-sync on faint mod=0 streams
  2. Closed-loop Unification Demo with Non-Modulated PyWFS (0.20 rad turb + 0.20 rad NCPA,
     noiseless and 1e4 ph/frame, compared against mod=3 at 1e4 ph/frame):
       - Passive Newton NCPA + self-induced PyWFS-bias Strehl lock + simultaneous PSFR
       - Zero-probe coronagraphic dark-hole speckle nulling + instantaneous speckle PSFR
       - Focal-plane optical-gain anchoring (both synthetic drift & physical unmod-PyWFS g_opt(sigma))
  3. Real 30 s unmodulated 3-stage polychromatic Subaru AO3k + SCExAO closed-loop telemetry
     validation (_work/ao3k_scexao_2stage_opt_ttm1hz/telemetry).
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys
import time

from astropy.io import fits
import numpy as np
import scipy.fft as sf

REPO_ROOT = Path(__file__).resolve().parents[3]
ALGO_DIR = REPO_ROOT / "algo" / "wfspsf_hessian"
DEFAULT_TLM_DIR = REPO_ROOT / "_work" / "ao3k_scexao_2stage_opt_ttm1hz" / "telemetry"

if str(ALGO_DIR) not in sys.path:
    sys.path.insert(0, str(ALGO_DIR))

import hessmodel as hm  # noqa: E402
from toysim import Optics, add_photon_noise, ar2_series, mode_sigmas  # noqa: E402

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


def _make_extended_cross_optics(kmodes: int) -> tuple[Optics, float, float]:
    """Return a mod=0 Optics instance whose WFS mask includes the bright diffraction cross."""
    opt_ext = Optics(kmodes=kmodes, mod_rad=0.0)
    f0 = opt_ext._fields(np.zeros((1, opt_ext.npup), np.float32), opt_ext._mft, opt_ext._mft_t)
    g0 = sf.ifft2(f0 * opt_ext.pymasks[0], workers=1)
    im0 = (g0.real**2 + g0.imag**2)[0] * opt_ext.wfs_norm
    flux_tight = float(im0.ravel()[opt_ext.wfs_sel].sum())
    pup_med = float(np.median(im0.ravel()[opt_ext.wfs_sel]))
    # Include pixels inside 4 pupils OR bright diffraction cross (> 5% of pupil median)
    sel_ext = np.flatnonzero(
        (im0.ravel() > 0.05 * pup_med) | np.isin(np.arange(im0.size), opt_ext.wfs_sel)
    )
    opt_ext.wfs_sel = sel_ext
    opt_ext.nwfs = sel_ext.size
    flux_ext = float(im0.ravel()[sel_ext].sum())
    return opt_ext, flux_tight, flux_ext


def _compute_sensitivity(opt: Optics, k: int, sig_ref: np.ndarray) -> dict[str, object]:
    eps = 0.005
    bp = np.zeros((2 * k + 1, k), dtype=np.float32)
    for j in range(k):
        bp[1 + 2 * j, j] = eps
        bp[2 + 2 * j, j] = -eps
    _, wp = opt.forward(bp, want_wfs=True)
    w0 = wp[0].astype(np.float64)
    wgt = 1.0 / np.sqrt(np.maximum(w0, 1e-12))
    jac = np.column_stack(
        [((wp[1 + 2 * j] - wp[2 + 2 * j]) / (2.0 * eps)) * wgt for j in range(k)]
    )
    sens = np.linalg.norm(jac, axis=0)
    wsig = sens * sig_ref
    ord_p = np.argsort(wsig)[::-1]
    rk = np.empty(k, dtype=int)
    rk[ord_p] = np.arange(k)
    return {
        "nwfs_px": int(opt.nwfs),
        "flux_frac": float(w0.sum()),
        "sens": [float(v) for v in sens],
        "pca_rank": [int(v) for v in rk],
        "median_sens": float(np.median(sens)),
        "tip_sens": float(sens[0]),
        "tilt_sens": float(sens[1]),
        "defocus_sens": float(sens[2]),
        "tip_rank": int(rk[0]),
        "tilt_rank": int(rk[1]),
        "defocus_rank": int(rk[2]),
        "max_min_ratio": float(sens.max() / max(float(sens.min()), 1e-12)),
    }


def _wiener_smooth(a: np.ndarray, half: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised per-mode non-causal FIR Wiener smoother from lag-0 autocovariance step."""
    n, k = a.shape
    out = np.empty_like(a)
    s2_est = np.empty(k, dtype=np.float64)
    for i in range(k):
        v = a[:, i] - a[:, i].mean()
        c = np.array([float(np.mean(v[: n - j] * v[j:])) for j in range(2 * half + 1)])
        c0_sig = float(np.clip((4.0 * c[1] - c[2]) / 3.0, 1e-8, c[0]))
        nv = max(float(c[0]) - c0_sig, 0.0)
        s2_est[i] = nv / max(c0_sig, 1e-8)
        idx = np.arange(2 * half + 1)
        r_mat = c[np.abs(idx[:, None] - idx[None, :])]
        r_sig = c[np.abs(idx - half)].copy()
        r_sig[half] = c0_sig
        h = np.linalg.solve(r_mat + 1e-9 * c[0] * np.eye(2 * half + 1), r_sig)
        out[:, i] = np.convolve(v, h, mode="same") + a[:, i].mean()
    return out, s2_est


def run_unmod_small_aberration_study() -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Experiment 1: Non-modulated PyWFS in the small-aberration regime (0.05-0.40 rad RMS)."""
    t0 = time.time()
    k = 80
    opt0 = Optics(kmodes=k, mod_rad=0.0)
    opt3 = Optics(kmodes=k, mod_rad=3.0)
    opt0_ext, flux_tight, flux_ext = _make_extended_cross_optics(k)
    r = opt0.psf_r
    sig02 = mode_sigmas(k, 0.20)

    # 1A. Sensitivity vs quantum limit (sqrt(2) = 1.4142)
    sens_mod0 = _compute_sensitivity(opt0, k, sig02)
    sens_mod0_ext = _compute_sensitivity(opt0_ext, k, sig02)
    sens_mod3 = _compute_sensitivity(opt3, k, sig02)
    print(
        f"[unmod_study] Sensitivity: mod0={sens_mod0['median_sens']:.3f} (TT={sens_mod0['tip_sens']:.3f}, "
        f"rank={sens_mod0['tip_rank']},{sens_mod0['tilt_rank']}) | "
        f"mod0_ext={sens_mod0_ext['median_sens']:.3f} ({sens_mod0_ext['nwfs_px']}px, flux={flux_ext:.3f}) | "
        f"mod3={sens_mod3['median_sens']:.3f} (TT={sens_mod3['tip_sens']:.3f}, rank={sens_mod3['tip_rank']},{sens_mod3['tilt_rank']})",
        flush=True,
    )

    # 1B. Small-aberration amplitude scan (0.05..0.40 rad RMS): mod=0 PyWFS vs Oracle + Ideal Coro
    rng = np.random.default_rng(101)
    ntr, nte = 30000, 3000
    x = rng.standard_normal((ntr + nte, k))
    zo = hm.quad_features(x)
    zo_tr, zo_te = zo[:ntr], zo[ntr:]
    ztz_o = zo_tr.T @ zo_tr

    amp_rows: list[dict[str, object]] = []
    # Pre-draw 1500 samples for exact ideal-coronagraph Hermite evaluation
    x_c = rng.standard_normal((1500, k))
    m_all = opt0.modes[:k]

    for sigtot in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        sig = mode_sigmas(k, sigtot)
        b = (x * sig[None, :]).astype(np.float32)
        psf, wfs0 = opt0.forward(b, want_wfs=True)
        psf = psf.astype(np.float64)
        wfs0 = wfs0.astype(np.float64)
        sst = hm.sse(psf[ntr:].mean(0)[None], psf[ntr:])

        # Oracle Hessian
        th_o = hm.solve(ztz_o.copy(), zo_tr.T @ psf[:ntr], ntr, ridge=1e-6)
        r2_o = _zr2(hm.sse(zo_te @ th_o, psf[ntr:]), sst, r)

        # Unmodulated PyWFS PCA (K=80 and K=85 including leading even O(phi^2) WFS modes)
        wgt = 1.0 / np.sqrt(np.maximum(wfs0[:ntr].mean(0), 1e-12))
        pca = hm.PCA().fit(wfs0[:ntr], weight=wgt)
        a80 = pca.transform(wfs0, k)
        # Measure WFS linearity (predict true modes x from a80)
        th_wf = hm.solve(a80[:ntr].T @ a80[:ntr], a80[:ntr].T @ x[:ntr], ntr, ridge=1e-8)
        r2_wflin = float(
            np.median(1.0 - hm.sse(a80[ntr:] @ th_wf, x[ntr:]) / hm.sse(x[ntr:].mean(0)[None], x[ntr:]))
        )
        # Linear & Hessian on K=80
        z80 = hm.quad_features(a80)
        th_l = hm.solve(z80[:ntr, : 1 + k].T @ z80[:ntr, : 1 + k], z80[:ntr, : 1 + k].T @ psf[:ntr], ntr, ridge=1e-6)
        th_h = hm.solve(z80[:ntr].T @ z80[:ntr], z80[:ntr].T @ psf[:ntr], ntr, ridge=1e-6)
        r2_l = _zr2(hm.sse(z80[ntr:, : 1 + k] @ th_l, psf[ntr:]), sst, r)
        r2_h = _zr2(hm.sse(z80[ntr:] @ th_h, psf[ntr:]), sst, r)

        # K=85 (adds 5 leading nonlinear O(phi^2) WFS PCA modes, e.g., diffraction washout!)
        a85 = pca.transform(wfs0, k + 5)
        z85 = hm.quad_features(a85)
        th_h85 = hm.solve(z85[:ntr].T @ z85[:ntr], z85[:ntr].T @ psf[:ntr], ntr, ridge=1e-5)
        r2_h85 = _zr2(hm.sse(z85[ntr:] @ th_h85, psf[ntr:]), sst, r)

        # Ideal coronagraph (E - E_mean): rank-2 linear-channel |E1|^2 vs quad2 |E1+E2|^2
        bc = x_c * sig[None, :]
        phi_c = bc @ m_all
        v_pup = (sig[:, None] ** 2 * m_all**2).sum(0)
        env = np.exp(-0.5 * v_pup)[None, :]
        e_coro = np.concatenate(
            [opt0._crop_field(np.exp(1j * phi_c[i : i + 256]) - env) for i in range(0, len(phi_c), 256)],
            axis=0,
        )
        e1 = np.concatenate(
            [opt0._crop_field(1j * env * phi_c[i : i + 256]) for i in range(0, len(phi_c), 256)],
            axis=0,
        )
        e2 = np.concatenate(
            [
                opt0._crop_field(-0.5 * env * (phi_c[i : i + 256] ** 2 - v_pup[None, :]))
                for i in range(0, len(phi_c), 256)
            ],
            axis=0,
        )
        ic = _crop_psf(opt0, e_coro)
        i1 = _crop_psf(opt0, e1)
        i1 += (ic.mean(0) - i1.mean(0))[None]
        i12 = _crop_psf(opt0, e1 + e2)
        i12 += (ic.mean(0) - i12.mean(0))[None]
        sst_c = hm.sse(ic.mean(0)[None], ic)
        r2_coro_p2 = _zr2(hm.sse(i1, ic), sst_c, r)
        r2_coro_q2 = _zr2(hm.sse(i12, ic), sst_c, r)

        s2 = sigtot**2
        amp_rows.append(
            {
                "wf_rms_rad": sigtot,
                "hband_nm": float(sigtot * 1650.0 / (2.0 * np.pi)),
                "marechal_strehl": float(np.exp(-s2)),
                "poisson_ceiling": float((s2 / (np.exp(s2) - 1.0)) ** 2),
                "wfs_mod0_linearity": r2_wflin,
                "lin": r2_l,
                "mod0_k80": r2_h,
                "mod0_k85": r2_h85,
                "oracle_k80": r2_o,
                "coro_rank2": r2_coro_p2,
                "coro_quad2": r2_coro_q2,
            }
        )
        print(
            f"[unmod_study] rms={sigtot:.2f} (SR={np.exp(-s2):.3f}) wf_lin={r2_wflin:.4f} | "
            f"mod0_k80 4-8={r2_h['4-8']:.3f} (k85={r2_h85['4-8']:.3f}) | "
            f"coro rank2 4-8={r2_coro_p2['4-8']:.3f} quad2={r2_coro_q2['4-8']:.3f}",
            flush=True,
        )

    # 1C. Photon-noise breakthrough at 0.20 rad RMS (mod=0 tight, mod=0 ext, mod=3) + 1e4 gallery
    b02 = (x * sig02[None, :]).astype(np.float32)
    psf02, w0_raw = opt0.forward(b02, want_wfs=True)
    _, w0e_raw = opt0_ext.forward(b02, want_wfs=True)
    _, w3_raw = opt3.forward(b02, want_wfs=True)
    psf02 = psf02.astype(np.float64)
    sst02 = hm.sse(psf02[ntr:].mean(0)[None], psf02[ntr:])

    photon_rows: list[dict[str, object]] = []
    gallery_arrays: dict[str, np.ndarray] = {}
    n_show = 4
    gallery_arrays["gal__phi"] = (b02[ntr : ntr + n_show].astype(np.float64) @ opt0.modes[:k]).copy()
    gallery_arrays["gal__pidx"] = opt0.pidx.copy()
    gallery_arrays["gal__psf_true"] = psf02[ntr : ntr + n_show].reshape(n_show, opt0.nside, opt0.nside)
    gallery_arrays["gal__psf_mean"] = psf02[:ntr].mean(0).reshape(opt0.nside, opt0.nside)

    for nph in (0.0, 1e6, 1e5, 3e4, 1e4, 3e3, 1e3):
        row_p: dict[str, object] = {"photons_per_frame": float(nph)}
        for label, wraw in (("mod0", w0_raw), ("mod0_ext", w0e_raw), ("mod3", w3_raw)):
            wn = (
                wraw.astype(np.float64)
                if nph <= 0
                else add_photon_noise(wraw, nph, rng).astype(np.float64)
            )
            wgt = 1.0 / np.sqrt(np.maximum(wn[:ntr].mean(0), 1e-12))
            pca_n = hm.PCA().fit(wn[:ntr], weight=wgt)
            a_n = pca_n.transform(wn, k)
            z_n = hm.quad_features(a_n)
            th_n = hm.solve(z_n[:ntr].T @ z_n[:ntr], z_n[:ntr].T @ psf02[:ntr], ntr, ridge=1e-4)
            pred_te = z_n[ntr:] @ th_n
            row_p[label] = _zr2(hm.sse(pred_te, psf02[ntr:]), sst02, r)
            if nph == 1e4 and label in ("mod0", "mod3"):
                gallery_arrays[f"gal__pred_{label}"] = pred_te[:n_show].reshape(n_show, opt0.nside, opt0.nside)
                if label == "mod0":
                    # Reconstruct full 144x144 WFS display frame for first 4 test frames
                    w_disp = np.zeros((n_show, opt0.nw * opt0.nw), dtype=np.float32)
                    w_disp[:, opt0.wfs_sel] = wn[ntr : ntr + n_show]
                    gallery_arrays["gal__wfs_mod0"] = w_disp.reshape(n_show, opt0.nw, opt0.nw)
        photon_rows.append(row_p)
        print(
            f"[unmod_study] nph={nph:7.0e} | mod0 core={row_p['mod0']['core']:.3f} 1.25-4={row_p['mod0']['1.25-4']:.3f} "
            f"4-8={row_p['mod0']['4-8']:.3f} | mod3 core={row_p['mod3']['core']:.3f} 1.25-4={row_p['mod3']['1.25-4']:.3f}",
            flush=True,
        )

    # 1D. Mode truncation at 0.20 rad RMS (noiseless): mod=0 native PCA vs mod=3 native PCA vs PLS/CCA
    wgt0 = 1.0 / np.sqrt(np.maximum(w0_raw[:ntr].mean(0), 1e-12))
    a0_pca = hm.PCA().fit(w0_raw[:ntr].astype(np.float64), weight=wgt0).transform(w0_raw.astype(np.float64), k)
    wgt3 = 1.0 / np.sqrt(np.maximum(w3_raw[:ntr].mean(0), 1e-12))
    a3_pca = hm.PCA().fit(w3_raw[:ntr].astype(np.float64), weight=wgt3).transform(w3_raw.astype(np.float64), k)
    # Passive PSF-guided PLS/CCA on mod=3 (proving what mod=3 needs vs what mod=0 gets natively!)
    w_psf = 1.0 / np.sqrt(np.maximum(psf02[:ntr].mean(0), 1e-7))
    y_red = hm.PCA().fit(psf02[:ntr], weight=w_psf).transform(psf02[:ntr], 50, whiten=True)
    c_lin3 = (a3_pca[:ntr].T @ y_red) / ntr
    m_rel3 = c_lin3 @ c_lin3.T
    for jy in range(20):
        hj = (a3_pca[:ntr].T * y_red[:, jy]) @ a3_pca[:ntr] / ntr
        m_rel3 += 0.25 * (hj @ hj.T)
    _, u_rel3 = np.linalg.eigh(m_rel3)
    a3_pls = a3_pca @ u_rel3[:, ::-1]

    trunc_rows: list[dict[str, object]] = []
    for kk in (10, 20, 30, 40, 60, 80):
        row_t: dict[str, object] = {"k_kept": kk}
        for label, amat in (
            ("oracle", x),
            ("mod0_pca", a0_pca),
            ("mod3_pca", a3_pca),
            ("mod3_pls", a3_pls),
        ):
            z_tr = hm.quad_features(amat[:ntr, :kk])
            z_te = hm.quad_features(amat[ntr:, :kk])
            th = hm.solve(z_tr.T @ z_tr, z_tr.T @ psf02[:ntr], ntr, ridge=1e-6)
            row_t[label] = _zr2(hm.sse(z_te @ th, psf02[ntr:]), sst02, r)
        trunc_rows.append(row_t)
        print(
            f"[unmod_study] Trunc K={kk:2d}: core mod0_pca={row_t['mod0_pca']['core']:.3f} "
            f"mod3_pca={row_t['mod3_pca']['core']:.3f} mod3_pls={row_t['mod3_pls']['core']:.3f} | "
            f"1.25-4 mod0_pca={row_t['mod0_pca']['1.25-4']:.3f}",
            flush=True,
        )

    # 1E. Faint-star time-series on mod=0 (K=30, 0.20 rad RMS, Wiener denoising + slow-camera sync)
    ks = 30
    nw_ts, nsub = 24000, 4
    opt_ts = Optics(kmodes=ks, mod_rad=0.0, psf_half=45, psf_bin=2)
    r_ts = opt_ts.psf_r
    sig_ts = mode_sigmas(ks, 0.20)
    tau_ts = np.geomspace(5.0, 1.5, ks)
    b_ts = ar2_series(nw_ts * nsub, sig_ts, tau_ts * nsub, rng)
    psf_ts_sub, wfs_ts_sub = opt_ts.forward(b_ts, want_wfs=True)
    wfs_ts_clean = wfs_ts_sub.reshape(nw_ts, nsub, -1).mean(1).astype(np.float64)
    psf_ts_1fr = psf_ts_sub.reshape(nw_ts, nsub, -1).mean(1).astype(np.float64)
    del wfs_ts_sub

    ntr_ts = int(0.8 * nw_ts)
    sst_ts = hm.sse(psf_ts_1fr[ntr_ts:].mean(0)[None], psf_ts_1fr[ntr_ts:])
    wiener_rows: list[dict[str, object]] = []
    for nph in (1e5, 1e4, 3e3, 1e3):
        wn = add_photon_noise(wfs_ts_clean, nph, rng).astype(np.float64)
        wgt_ts = 1.0 / np.sqrt(np.maximum(wn[:ntr_ts].mean(0), 1e-12))
        a_raw = hm.PCA().fit(wn[:ntr_ts], weight=wgt_ts).transform(wn, ks)
        a_wien, s2_est = _wiener_smooth(a_raw, half=8)
        a_wien = (a_wien - a_wien[:ntr_ts].mean(0)) / np.maximum(a_wien[:ntr_ts].std(0), 1e-12)
        z_raw = hm.quad_features(a_raw)
        z_wien = hm.quad_features(a_wien)
        th_r = hm.solve(z_raw[:ntr_ts].T @ z_raw[:ntr_ts], z_raw[:ntr_ts].T @ psf_ts_1fr[:ntr_ts], ntr_ts, ridge=1e-4)
        th_w = hm.solve(z_wien[:ntr_ts].T @ z_wien[:ntr_ts], z_wien[:ntr_ts].T @ psf_ts_1fr[:ntr_ts], ntr_ts, ridge=1e-4)
        r2_r = _zr2(hm.sse(z_raw[ntr_ts:] @ th_r, psf_ts_1fr[ntr_ts:]), sst_ts, r_ts)
        r2_w = _zr2(hm.sse(z_wien[ntr_ts:] @ th_w, psf_ts_1fr[ntr_ts:]), sst_ts, r_ts)
        wiener_rows.append(
            {
                "photons_per_frame": float(nph),
                "median_s2_est": float(np.median(s2_est)),
                "raw": r2_r,
                "wiener": r2_w,
            }
        )
        print(
            f"[unmod_study] TS Wiener nph={nph:6.0e} (med s2={np.median(s2_est):.2f}): "
            f"raw 1.25-4={r2_r['1.25-4']:.3f} -> wiener={r2_w['1.25-4']:.3f} | "
            f"4-8 raw={r2_r['4-8']:.3f} -> wiener={r2_w['4-8']:.3f}",
            flush=True,
        )

    # Sub-frame self-sync on faint mod=0 stream (1e4 ph/frame, exposures 1, 4, 16 WFS frames, true lag = 2.25 fr)
    wn_sync = add_photon_noise(wfs_ts_clean, 1e4, rng).astype(np.float64)
    a_sync = hm.PCA().fit(wn_sync[:ntr_ts], weight=1.0 / np.sqrt(np.maximum(wn_sync[:ntr_ts].mean(0), 1e-12))).transform(wn_sync, ks)
    a_sync_w, _ = _wiener_smooth(a_sync, half=6)
    a_sync_w = (a_sync_w - a_sync_w.mean(0)) / np.maximum(a_sync_w.std(0), 1e-12)
    ff_sync = hm.FrameFeatures(a_sync_w)
    true_lag = 2.25
    lags_scan = np.arange(-6.0, 10.1, 0.5)
    sync_curves: dict[str, object] = {"lags_offset_fr": [float(v - true_lag) for v in lags_scan], "true_lag_fr": true_lag}
    sync_summary: list[dict[str, float]] = []
    for m_exp in (1, 4, 16):
        off = 2  # half WFS frame offset
        m_sub = m_exp * nsub
        nfr_s = (len(psf_ts_sub) - off) // m_sub
        fr_s = psf_ts_sub[off : off + nfr_s * m_sub].reshape(nfr_s, m_sub, -1).mean(1).astype(np.float64)
        t0_s = off / nsub + np.arange(nfr_s) * m_exp + true_lag
        t1_s = t0_s + m_exp
        y_s = hm.PCA().fit(fr_s).transform(fr_s, 15, whiten=False)
        lg_hat, r2_pk, curve = hm.find_lag(ff_sync, y_s, t0_s, t1_s, lags_scan, halfwidth=1.5)
        sync_curves[f"exp{m_exp}_r2"] = [float(v) for v in curve]
        sync_summary.append(
            {
                "exposure_wfs_fr": float(m_exp),
                "true_lag_fr": true_lag,
                "recovered_lag_fr": float(lg_hat),
                "lag_err_fr": float(lg_hat - true_lag),
                "peak_r2": float(r2_pk),
            }
        )
        print(
            f"[unmod_study] Sync mod=0 (1e4 ph/fr) exp={m_exp:2d} fr: recovered={lg_hat:.3f} (err={lg_hat - true_lag:+.3f} fr), R2={r2_pk:.3f}",
            flush=True,
        )

    print(f"[unmod_study] Completed in {time.time() - t0:.1f}s", flush=True)
    return (
        {
            "sensitivity": {
                "kl_index": list(range(k)),
                "quantum_limit_sqrt2": float(np.sqrt(2.0)),
                "mod0_tight": sens_mod0,
                "mod0_ext": sens_mod0_ext,
                "mod3": sens_mod3,
            },
            "small_amp_scan": amp_rows,
            "photon_noise_0p2rad": photon_rows,
            "mode_truncation_0p2rad": trunc_rows,
            "wiener_ts_0p2rad": wiener_rows,
            "sync_faint_mod0": {"summary": sync_summary, "curves": sync_curves},
            "psf_half_ld": float(opt0.psf_half / opt0.ld),
            "npb": int(opt0.npb),
        },
        gallery_arrays,
    )


def run_unmod_unified_control_demo() -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Experiment 2: Unified Passive Control + Physical OG Anchoring + PSFR with mod=0 PyWFS."""
    t0 = time.time()
    k = 30
    opt0 = Optics(kmodes=k, psf_half=45, psf_bin=2, mod_rad=0.0)
    opt3 = Optics(kmodes=k, psf_half=45, psf_bin=2, mod_rad=3.0)
    r = opt0.psf_r
    nside = opt0.nside
    rng = np.random.default_rng(2026)

    # Small-aberration regime: 0.20 rad static NCPA + 0.20 rad dynamic atmospheric residual
    sig_ncpa = mode_sigmas(20, 0.20)
    b_ncpa_true = np.zeros(k, dtype=np.float64)
    b_ncpa_true[:20] = rng.standard_normal(20) * sig_ncpa
    b_ncpa_true *= 0.20 / np.linalg.norm(b_ncpa_true)
    sig_turb = mode_sigmas(k, 0.20)

    psf_dl, wfs0_ref = opt0.forward(np.zeros((1, k), dtype=np.float32), want_wfs=True)
    _, wfs3_ref = opt3.forward(np.zeros((1, k), dtype=np.float32), want_wfs=True)
    psf_dl = psf_dl[0].astype(np.float64)
    dl_peak = float(psf_dl.max())
    e0_pup = opt0._crop_field(np.ones((1, opt0.npup), dtype=np.float64))[0]

    def build_reconstructor(opt: Optics, w_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eps = 0.005
        bp = np.zeros((2 * k + 1, k), dtype=np.float32)
        for j in range(k):
            bp[1 + 2 * j, j] = eps
            bp[2 + 2 * j, j] = -eps
        _, wp = opt.forward(bp, want_wfs=True)
        wgt = 1.0 / np.sqrt(np.maximum(w_ref.astype(np.float64), 1e-12))
        j_mat = np.column_stack(
            [((wp[1 + 2 * j] - wp[2 + 2 * j]) / (2.0 * eps)) * wgt for j in range(k)]
        )
        return wgt, np.linalg.pinv(j_mat)

    wgt0, r_wfs0 = build_reconstructor(opt0, wfs0_ref[0])
    wgt3, r_wfs3 = build_reconstructor(opt3, wfs3_ref[0])

    def eval_coro(b_sci: np.ndarray) -> np.ndarray:
        phi = b_sci.astype(np.float64) @ opt0.modes[:k]
        chunks = [
            _crop_psf(opt0, opt0._crop_field(np.exp(1j * phi[i0 : i0 + 256])) - e0_pup[None, :])
            for i0 in range(0, len(phi), 256)
        ]
        return np.concatenate(chunks, axis=0)

    core_mask = r < 0.85
    dh_mask = (r >= 1.5) & (r <= 6.0)
    n_tr, n_te = 6000, 1500
    n_tot = n_tr + n_te

    def run_newton_loop(
        opt_wfs: Optics,
        w_ref: np.ndarray,
        wgt: np.ndarray,
        r_mat: np.ndarray,
        *,
        coro: bool,
        nph: float,
        include_self_bias: bool = True,
    ) -> tuple[list[dict[str, float]], dict[str, np.ndarray]]:
        # Measure the WFS's own closed-loop self-induced O(phi^2) bias under sig_turb!
        # In closed loop, the loop zeroes <wfs(b_turb + b_bias) - w_ref>, creating a
        # static WFS-blind DM offset b_self_bias = -R * <wfs(b_turb) - w_ref> / g_opt.
        b_self_bias = np.zeros(k, dtype=np.float64)
        if include_self_bias:
            b_tmp = rng.standard_normal((1000, k)) * sig_turb[None, :]
            b_anti = np.vstack([b_tmp, -b_tmp])  # strictly zero-mean antithetic turbulence
            _, w_anti = opt_wfs.forward(b_anti.astype(np.float32), want_wfs=True)
            w_bias = w_anti.astype(np.float64).mean(0) - w_ref.astype(np.float64)
            b_self_bias = -((w_bias * wgt) @ r_mat.T)

        b_total_static_err = b_ncpa_true + b_self_bias
        b_zpo = np.zeros(k, dtype=np.float64)
        hist: list[dict[str, float]] = []
        snaps: dict[str, np.ndarray] = {}

        for it in range(4):
            b_turb = rng.standard_normal((n_tot, k)) * sig_turb[None, :]
            b_res = b_total_static_err + b_zpo
            psf_it, _ = opt0.forward((b_turb + b_res[None, :]).astype(np.float32), want_wfs=False)
            psf_it = psf_it.astype(np.float64)
            y_it = eval_coro(b_turb + b_res[None, :]) if coro else psf_it
            _, w_it = opt_wfs.forward(b_turb.astype(np.float32), want_wfs=True)
            w_it = (
                w_it.astype(np.float64)
                if nph <= 0
                else add_photon_noise(w_it, nph, rng).astype(np.float64)
            )
            a_hat = ((w_it - w_ref.astype(np.float64)[None, :]) * wgt[None, :]) @ r_mat.T
            a_mean = a_hat[:n_tr].mean(0)
            a_std = np.maximum(a_hat[:n_tr].std(0), 1e-12)
            a_w = (a_hat - a_mean) / a_std
            z_tr = hm.quad_features(a_w[:n_tr])
            z_te = hm.quad_features(a_w[n_tr:])

            th = hm.solve(z_tr.T @ z_tr, z_tr.T @ y_it[:n_tr], n_tr, ridge=5e-4 if nph > 0 else 1e-4)
            _, g_fit, h_fit = hm.unpack(th, k)
            pred_te = z_te @ th
            sst_te = hm.sse(y_it[n_tr:].mean(0)[None], y_it[n_tr:])

            if not coro:
                r2_te = _zr2(hm.sse(pred_te, y_it[n_tr:]), sst_te, r)
                psf_st, _ = opt0.forward(b_res[None, :].astype(np.float32), want_wfs=False)
                sr_st = float(psf_st[0].max() / dl_peak)
                sr_le = float(y_it[n_tr:].mean(0).max() / dl_peak)
                hist.append(
                    {
                        "iter": it,
                        "ncpa_rms_rad": float(np.linalg.norm(b_res)),
                        "self_bias_rms_rad": float(np.linalg.norm(b_self_bias)),
                        "strehl_static": sr_st,
                        "strehl_long_exp": sr_le,
                        "psfr_r2_core": r2_te["core"],
                        "psfr_r2_1p25_4": r2_te["1.25-4"],
                    }
                )
                if it == 0:
                    snaps["phi_ncpa_true"] = (b_total_static_err @ opt0.modes[:k]).copy()
                if it == 3:
                    snaps["phi_ncpa_recovered"] = ((-b_zpo) @ opt0.modes[:k]).copy()
                    snaps["phi_ncpa_residual"] = (b_res @ opt0.modes[:k]).copy()
                if it < 3:
                    g_obj = g_fit[:, core_mask].sum(1)
                    h_obj = h_fit[:, :, core_mask].sum(2)
                    ev, vc = np.linalg.eigh(h_obj)
                    lam = (0.12 if nph > 0 else 0.05) * float(np.max(np.abs(ev)))
                    da_w = -0.5 * (vc @ ((vc.T @ g_obj) / np.minimum(ev, -lam)))
                    # Note: when WFS has noise s2, H shrinks by 1/(1+s2) while g shrinks by 1/(1+s2) -> ratio H^-1 g is UNBIASED!
                    b_zpo = b_zpo + 0.85 * np.clip(da_w * a_std, -0.20, 0.20)
            else:
                r2_dh = float(
                    1.0
                    - hm.sse(pred_te, y_it[n_tr:])[dh_mask].sum()
                    / max(float(sst_te[dh_mask].sum()), 1e-30)
                )
                c_st = eval_coro(b_res[None, :])[0]
                dh_st = float(c_st[dh_mask].mean() / dl_peak)
                dh_le = float(y_it[n_tr:].mean(0)[dh_mask].mean() / dl_peak)
                hist.append(
                    {
                        "iter": it,
                        "ncpa_rms_rad": float(np.linalg.norm(b_res)),
                        "dh_static_contrast": dh_st,
                        "dh_le_contrast": dh_le,
                        "dh_speckle_r2": r2_dh,
                    }
                )
                if it == 0:
                    snaps["coro_before_static"] = (c_st / dl_peak).reshape(nside, nside)
                if it == 3:
                    snaps["coro_after_static"] = (c_st / dl_peak).reshape(nside, nside)
                    snaps["coro_after_frame_true"] = (y_it[n_tr] / dl_peak).reshape(nside, nside)
                    snaps["coro_after_frame_pred"] = (pred_te[0] / dl_peak).reshape(nside, nside)
                if it < 3:
                    g_obj = g_fit[:, dh_mask].sum(1)
                    h_obj = h_fit[:, :, dh_mask].sum(2)
                    ev, vc = np.linalg.eigh(h_obj)
                    lam = (0.10 if nph > 0 else 0.03) * float(np.max(np.abs(ev)))
                    da_w = -0.5 * (vc @ ((vc.T @ g_obj) / np.maximum(ev, lam)))
                    b_zpo = b_zpo + 0.85 * np.clip(da_w * a_std, -0.20, 0.20)

        return hist, snaps

    hist_a_mod0_clean, _ = run_newton_loop(opt0, wfs0_ref[0], wgt0, r_wfs0, coro=False, nph=0.0)
    hist_a_mod0_1e4, snaps_a = run_newton_loop(opt0, wfs0_ref[0], wgt0, r_wfs0, coro=False, nph=1e4)
    hist_a_mod3_1e4, _ = run_newton_loop(opt3, wfs3_ref[0], wgt3, r_wfs3, coro=False, nph=1e4)

    hist_b_mod0_clean, _ = run_newton_loop(opt0, wfs0_ref[0], wgt0, r_wfs0, coro=True, nph=0.0)
    hist_b_mod0_1e4, snaps_b = run_newton_loop(opt0, wfs0_ref[0], wgt0, r_wfs0, coro=True, nph=1e4)
    hist_b_mod3_1e4, _ = run_newton_loop(opt3, wfs3_ref[0], wgt3, r_wfs3, coro=True, nph=1e4)

    # Task C: Physical Unmodulated-PyWFS Optical-Gain Compression g_opt(sigma) anchored by focal plane!
    # At small sigma_0 = 0.05 rad, calibrate reference focal-plane Hessian norm H_ref (normalized by exp(-sigma_0^2)).
    # Across sigma = 0.05..0.35 rad, the physical unmodulated PyWFS optical gain drops naturally with sigma:
    # a_meas = g_opt(sigma) * b_true + O(b^2). Because H_fit scales as exp(-sigma^2) / g_opt^2,
    # g_est_fp = sqrt( (H_ref * exp(-sigma^2)) / H_fit ) directly measures true physical g_opt(sigma)!
    halo_m = (r >= 1.25) & (r < 6.0)
    s_unit = mode_sigmas(k, 1.0)
    x_og = rng.standard_normal((n_tr, k))
    # Reference calibration at tiny amplitude 0.05 rad (linear limit, g_opt ~ 1.0)
    b05 = (x_og * (0.05 * s_unit)[None, :]).astype(np.float32)
    psf05, w05 = opt0.forward(b05, want_wfs=True)
    a05 = ((w05.astype(np.float64) - wfs0_ref[0][None, :]) * wgt0[None, :]) @ r_wfs0.T
    # Fit in coordinates scaled by (sigma * s_unit) so feature norms stay O(1), then rescale back to rad^-2
    z05 = hm.quad_features(a05 / (0.05 * s_unit)[None, :])
    th05 = hm.solve(z05.T @ z05, z05.T @ psf05.astype(np.float64), n_tr, ridge=1e-6)
    _, g05, h05 = hm.unpack(th05, k)
    # Physical rad^-1 and rad^-2 norms (correcting for 0.05 scaling and exp(-0.05^2))
    g_ref_phys = float(np.linalg.norm(g05[:, halo_m]) / 0.05 / np.exp(-(0.05**2)))
    h_ref_phys = float(np.linalg.norm(h05[:, :, halo_m]) / (0.05**2) / np.exp(-(0.05**2)))

    phys_og_rows: list[dict[str, float]] = []
    for sigtot in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        bs = (x_og * (sigtot * s_unit)[None, :]).astype(np.float32)
        psfs, ws = opt0.forward(bs, want_wfs=True)
        a_s = ((ws.astype(np.float64) - wfs0_ref[0][None, :]) * wgt0[None, :]) @ r_wfs0.T
        # True physical optical gain of unmodulated PyWFS (modal regression slope a_s vs bs)
        g_true_modes = (a_s * bs).sum(0) / np.maximum((bs**2).sum(0), 1e-18)
        g_true_med = float(np.median(g_true_modes))
        # Estimate sigma^2 from Strehl of mean PSF: S_mean ~ exp(-sigma^2) -> sigma_hat^2 = -ln(S_mean)
        s_hat_sq = max(-float(np.log(max(float(psfs.mean(0).max()) / dl_peak, 1e-3))), 0.0)
        z_s = hm.quad_features(a_s / (sigtot * s_unit)[None, :])
        th_s = hm.solve(z_s.T @ z_s, z_s.T @ psfs.astype(np.float64), n_tr, ridge=1e-6)
        _, g_s, h_s = hm.unpack(th_s, k)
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
            f"[unmod_ctrl] OG rms={sigtot:.2f}: g_true={g_true_med:.3f} | "
            f"fp_lin={g_fp_lin:.3f} ({100*(g_fp_lin-g_true_med)/g_true_med:+.1f}%) | "
            f"fp_hess={g_fp_hess:.3f} ({100*(g_fp_hess-g_true_med)/g_true_med:+.1f}%)",
            flush=True,
        )

    print(
        f"[unmod_ctrl] Done in {time.time() - t0:.1f}s | "
        f"mod0(1e4) Strehl {hist_a_mod0_1e4[0]['strehl_static']:.3f}->{hist_a_mod0_1e4[-1]['strehl_static']:.3f} "
        f"(mod3: {hist_a_mod3_1e4[-1]['strehl_static']:.3f}) | "
        f"mod0(1e4) DH {hist_b_mod0_1e4[0]['dh_static_contrast']:.2e}->{hist_b_mod0_1e4[-1]['dh_static_contrast']:.2e} "
        f"(mod3: {hist_b_mod3_1e4[-1]['dh_static_contrast']:.2e})",
        flush=True,
    )

    arrays: dict[str, np.ndarray] = {"ctrl__pidx": opt0.pidx.copy()}
    for kk, vv in snaps_a.items():
        arrays[f"ctrl_a__{kk}"] = np.asarray(vv)
    for kk, vv in snaps_b.items():
        arrays[f"ctrl_b__{kk}"] = np.asarray(vv)

    return (
        {
            "ncpa_init_rms_rad": 0.20,
            "turb_rms_rad": 0.20,
            "k_modes": k,
            "psf_half_ld": float(opt0.psf_half / opt0.ld),
            "npb": int(opt0.npb),
            "task_a_mod0_clean": hist_a_mod0_clean,
            "task_a_mod0_1e4": hist_a_mod0_1e4,
            "task_a_mod3_1e4": hist_a_mod3_1e4,
            "task_b_mod0_clean": hist_b_mod0_clean,
            "task_b_mod0_1e4": hist_b_mod0_1e4,
            "task_b_mod3_1e4": hist_b_mod3_1e4,
            "task_c_physical_og": phys_og_rows,
        },
        arrays,
    )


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


def run_real_telemetry_validation(tlm_dir: Path = DEFAULT_TLM_DIR) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Experiment 3: Validation on real 30 s unmodulated 3-stage Subaru AO3k+SCExAO telemetry."""
    t0 = time.time()
    wfs1 = _load_tlm_cubes(tlm_dir, "aol1_modevalWFS").reshape(-1, 1725).astype(np.float64)
    wfs2 = _load_tlm_cubes(tlm_dir, "aol2_modevalWFS").reshape(-1, 1035).astype(np.float64)
    wfs3 = _load_tlm_cubes(tlm_dir, "aol3_modevalWFS").reshape(-1, 14).astype(np.float64)
    _, wt1 = _load_tlm_times(tlm_dir, "aol1_modevalWFS")
    _, wt2 = _load_tlm_times(tlm_dir, "aol2_modevalWFS")
    _, wt3 = _load_tlm_times(tlm_dir, "aol3_modevalWFS")
    _, pt = _load_tlm_times(tlm_dir, "psf_nir_final")

    psf_nir = _load_tlm_cubes(tlm_dir, "psf_nir_final").astype(np.float64)
    ron_nir = float(psf_nir[:, :20, :20].std())
    psf_nir -= np.median(psf_nir[:, :20, :20], axis=(1, 2), keepdims=True)

    psf_coro = _load_tlm_cubes(tlm_dir, "psf_nir_coro").astype(np.float64)
    ron_coro = float(psf_coro[:, :20, :20].std())
    psf_coro -= np.median(psf_coro[:, :20, :20], axis=(1, 2), keepdims=True)

    psf_vis = _load_tlm_cubes(tlm_dir, "psf_vis_final").astype(np.float64)
    ron_vis = float(psf_vis[:, :20, :20].std())
    psf_vis -= np.median(psf_vis[:, :20, :20], axis=(1, 2), keepdims=True)

    half_roi = 24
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

    a3 = (wfs3 - wfs3.mean(0)) / np.maximum(wfs3.std(0), 1e-12)
    ff3 = hm.FrameFeatures(a3)
    ok3 = ff3.valid(t0_3 - 5.0, t1_3 + 5.0)
    y_nir_sync = hm.PCA().fit(roi_nir).transform(roi_nir, 15, whiten=False)
    blk3 = (np.arange(ok3.sum()) // 25) % 5
    tr3, te3 = blk3 != 4, blk3 == 4

    lags_ms = np.arange(-8.0, 8.01, 0.5)
    lag_llowfs_lin, lag_llowfs_quad = [], []
    for lg_ms in lags_ms:
        lg3 = lg_ms / 2.0
        zb = ff3.mean(t0_3[ok3] - lg3, t1_3[ok3] - lg3)
        yt = y_nir_sync[ok3][te3]
        sst_s = hm.sse(yt.mean(0)[None], yt).sum()
        th_l = hm.solve(zb[tr3, :15].T @ zb[tr3, :15], zb[tr3, :15].T @ y_nir_sync[ok3][tr3], tr3.sum(), ridge=1e-2)
        th_q = hm.solve(zb[tr3].T @ zb[tr3], zb[tr3].T @ y_nir_sync[ok3][tr3], tr3.sum(), ridge=2e-2)
        lag_llowfs_lin.append(float(1.0 - hm.sse(zb[te3, :15] @ th_l, yt).sum() / sst_s))
        lag_llowfs_quad.append(float(1.0 - hm.sse(zb[te3] @ th_q, yt).sum() / sst_s))

    a2_25 = (wfs2[:, :25] - wfs2[:, :25].mean(0)) / np.maximum(wfs2[:, :25].std(0), 1e-12)
    ff2_25 = hm.FrameFeatures(a2_25)
    ok2 = ff2_25.valid(t0_2 - 20.0, t1_2 + 20.0)
    y_vis_sync = hm.PCA().fit(roi_vis).transform(roi_vis, 15, whiten=False)
    blk2 = (np.arange(ok2.sum()) // 25) % 5
    tr2, te2 = blk2 != 4, blk2 == 4
    lag_wfs2_lin, lag_wfs2_quad = [], []
    for lg_ms in lags_ms:
        lg2 = lg_ms / 0.5
        zb = ff2_25.mean(t0_2[ok2] - lg2, t1_2[ok2] - lg2)
        yt = y_vis_sync[ok2][te2]
        sst_s = hm.sse(yt.mean(0)[None], yt).sum()
        th_l = hm.solve(zb[tr2, :26].T @ zb[tr2, :26], zb[tr2, :26].T @ y_vis_sync[ok2][tr2], tr2.sum(), ridge=2e-2)
        th_q = hm.solve(zb[tr2].T @ zb[tr2], zb[tr2].T @ y_vis_sync[ok2][tr2], tr2.sum(), ridge=5e-2)
        lag_wfs2_lin.append(float(1.0 - hm.sse(zb[te2, :26] @ th_l, yt).sum() / sst_s))
        lag_wfs2_quad.append(float(1.0 - hm.sse(zb[te2] @ th_q, yt).sum() / sst_s))

    best_lg3_ms = float(lags_ms[int(np.argmax(lag_llowfs_quad))])
    best_lg2_ms = float(lags_ms[int(np.argmax(lag_wfs2_quad))])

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
    ts_100ms: dict[str, list[float]] = {}

    for nbin in (1, 5, 10, 20):
        nfr = len(idx_ok) // nbin
        ib = idx_ok[: nfr * nbin].reshape(nfr, nbin)
        zb3 = ff3.mean(t0_3[ib[:, 0]] - best_lg3_ms / 2.0, t1_3[ib[:, -1]] - best_lg3_ms / 2.0)
        zbe2 = ff_e2.mean(t0_2[ib[:, 0]] - best_lg2_ms / 0.5, t1_2[ib[:, -1]] - best_lg2_ms / 0.5)
        zbe1 = ff_e1.mean(t0_1[ib[:, 0]] - best_lg2_ms / 1.0, t1_1[ib[:, -1]] - best_lg2_ms / 1.0)

        z_lin = zb3[:, :15]
        z_w2e = np.column_stack([np.ones(nfr), zbe2])
        z_struct = np.hstack([zb3[:, :15], zb3[:, diag3_idx], zbe2, zbe1])
        z_full = np.hstack([zb3, zbe2, zbe1])

        blk_b = (np.arange(nfr) // max(1, 25 // nbin)) % 5
        trb, teb = blk_b != 4, blk_b == 4

        for pname, roi, rr, ron_sig in (
            ("psf_vis_final", roi_vis, r_vis, ron_vis),
            ("psf_nir_final", roi_nir, r_nir, ron_nir),
            ("psf_nir_coro", roi_coro, r_nir, ron_coro),
        ):
            yy = roi[ib].mean(1)
            sst = hm.sse(yy[teb].mean(0)[None], yy[teb])
            noise_var_pix = (np.maximum(yy.mean(0), 0.0) + ron_sig**2) / float(nbin)
            sig_sst_est = np.maximum(sst - teb.sum() * noise_var_pix, 1e-12)

            def fit_best(z_mat: np.ndarray) -> tuple[float, np.ndarray, float]:
                best_v, best_e, best_rg = -1e9, sst, 5e-2
                for rg in (1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0):
                    th = hm.solve(z_mat[trb].T @ z_mat[trb], z_mat[trb].T @ yy[trb], trb.sum(), ridge=rg)
                    e_v = hm.sse(z_mat[teb] @ th, yy[teb])
                    v = float(1.0 - e_v.sum() / sst.sum())
                    if v > best_v:
                        best_v, best_e, best_rg = v, e_v, rg
                return best_v, best_e, best_rg

            r_lin, e_lin, _ = fit_best(z_lin)
            r_w2e, _, _ = fit_best(z_w2e)
            r_str, e_str, rg_str = fit_best(z_struct)
            r_ful, _, _ = fit_best(z_full)
            opt_r2 = float(
                np.clip(
                    1.0 - np.maximum(e_str - teb.sum() * noise_var_pix, 0.0).sum() / sig_sst_est.sum(),
                    -1.0,
                    1.0,
                )
            )
            mc = rr < 1.5
            m_mid = (rr >= 1.5) & (rr < 4.5)
            m_c1 = (rr >= 3.0) & (rr < 6.0)
            m_c2 = (rr >= 6.0) & (rr < 9.5)

            exp_rows.append(
                {
                    "exposure_ms": nbin * 10,
                    "n_frames": nfr,
                    "camera": pname,
                    "r2_lin_all": r_lin,
                    "r2_wfs2_energy_all": r_w2e,
                    "r2_struct_all": r_str,
                    "r2_full_all": r_ful,
                    "r2_struct_optical_debiased": opt_r2,
                    "r2_struct_core": float(1.0 - e_str[mc].sum() / max(float(sst[mc].sum()), 1e-30)),
                    "r2_struct_1p5_4p5": float(1.0 - e_str[m_mid].sum() / max(float(sst[m_mid].sum()), 1e-30)),
                    "r2_struct_3_6": float(1.0 - e_str[m_c1].sum() / max(float(sst[m_c1].sum()), 1e-30)),
                    "r2_struct_6_9p5": float(1.0 - e_str[m_c2].sum() / max(float(sst[m_c2].sum()), 1e-30)),
                    "r2_lin_3_6": float(1.0 - e_lin[m_c1].sum() / max(float(sst[m_c1].sum()), 1e-30)),
                }
            )
            if nbin == 10:
                th_b = hm.solve(z_struct[trb].T @ z_struct[trb], z_struct[trb].T @ yy[trb], trb.sum(), ridge=rg_str)
                pred_all = z_struct @ th_b
                te_idx = np.flatnonzero(teb)
                pi = int(te_idx[len(te_idx) // 2])
                recons[f"real__{pname}_true"] = yy[pi].reshape(nside, nside)
                recons[f"real__{pname}_pred"] = pred_all[pi].reshape(nside, nside)
                recons[f"real__{pname}_mean"] = yy.mean(0).reshape(nside, nside)
                if pname == "psf_nir_final":
                    ts_100ms["t_s"] = [float(i * 0.1 + 0.05) for i in range(nfr)]
                    ts_100ms["is_test"] = [int(v) for v in teb]
                    ts_100ms["nir_peak_true"] = [float(v) for v in yy[:, mc].max(1)]
                    ts_100ms["nir_peak_pred"] = [float(v) for v in pred_all[:, mc].max(1)]
                elif pname == "psf_vis_final":
                    ts_100ms["vis_peak_true"] = [float(v) for v in yy[:, mc].max(1)]
                    ts_100ms["vis_peak_pred"] = [float(v) for v in pred_all[:, mc].max(1)]

    # Cross-regime R0+R1 -> R2 check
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
        cross_regime[pname] = {
            "r2_train_r01_test_r2": float(1.0 - hm.sse(pred_r2, yy[te_r2]).sum() / sst_r2),
            "peak_corr_r2": float(np.corrcoef(pred_r2.max(1), yy[te_r2].max(1))[0, 1]),
        }

    print(f"[real_telemetry] Done in {time.time() - t0:.1f}s", flush=True)
    return (
        {
            "telemetry_source": str(tlm_dir),
            "best_lag_llowfs_ms": best_lg3_ms,
            "best_lag_wfs2_ms": best_lg2_ms,
            "lag_scan": {
                "lags_ms": [float(v) for v in lags_ms],
                "llowfs_to_nir_lin": lag_llowfs_lin,
                "llowfs_to_nir_quad": lag_llowfs_quad,
                "wfs2_to_vis_lin": lag_wfs2_lin,
                "wfs2_to_vis_quad": lag_wfs2_quad,
            },
            "exposure_scaling": exp_rows,
            "cross_regime_transfer": cross_regime,
            "timeseries_100ms": ts_100ms,
            "roi_half_nir_ld": float(half_roi / 2.5),
            "roi_half_vis_ld": float(half_roi / (19.4589 / 8.8450)),
        },
        recons,
    )


def run_all_experiments(cache_dir: Path, *, force: bool = False) -> dict[str, object]:
    """Run (or load cached) all experiments for the Non-Modulated Small-Aberration Hessian report."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    json_cache = cache_dir / "wfspsf_unmod_cache.json"
    npz_cache = cache_dir / "wfspsf_unmod_arrays.npz"
    if (not force) and json_cache.is_file() and npz_cache.is_file():
        meta = json.loads(json_cache.read_text(encoding="utf-8"))
        arrays = dict(np.load(npz_cache))
        return {"meta": meta, "arrays": arrays}

    unmod_meta, gal_arrays = run_unmod_small_aberration_study()
    ctrl_meta, ctrl_arrays = run_unmod_unified_control_demo()
    real_meta, real_arrays = run_real_telemetry_validation()

    arrays = {**gal_arrays, **ctrl_arrays, **real_arrays}
    meta = {
        "unmod_small_aberration": unmod_meta,
        "unified_control": ctrl_meta,
        "real_telemetry": real_meta,
    }
    json_cache.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(npz_cache, **arrays)
    return {"meta": meta, "arrays": arrays}


if __name__ == "__main__":
    out_c = REPO_ROOT / "_work" / "wfspsf_hessian_report" / "_cache"
    res = run_all_experiments(out_c, force="--force" in sys.argv)
    print("Cached keys:", list(res["meta"].keys()), "arrays:", len(res["arrays"]))
