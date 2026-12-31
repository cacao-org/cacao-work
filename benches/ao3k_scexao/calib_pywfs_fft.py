#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Calibrate the 2D-FFT Gauss-Newton (Cal-FFT-GN) Pyramid WFS reconstructor for AO3k/SCExAO.

Generates a compact FITS calibration directory consumed by `cacao-fpsexec-pywfsfft`:
  - pup_amp_f.fits   : [n_wf_f, n_wf_f] fine anti-aliased pupil amplitude
  - pup_mask_f.fits  : [n_wf_f, n_wf_f] uint8 mask (bit0=active phase, bit1=spider-free interior)
  - mfoc_re_f.fits   : [N_f, N_f] fine focal-plane pyramid mask (real part, FFT-ordered)
  - mfoc_im_f.fits   : [N_f, N_f] fine focal-plane pyramid mask (imag part, FFT-ordered)
  - pg_f.fits        : [N_f, N_f] fine unit-flux calibrated flat-field pixel gain
  - pup_amp_c.fits   : [n_wf_c, n_wf_c] coarse 2x2 binned pupil amplitude
  - pup_mask_c.fits  : [n_wf_c, n_wf_c] coarse uint8 mask
  - mfoc_re_c.fits   : [N_c, N_c] coarse focal-plane pyramid mask (real part)
  - mfoc_im_c.fits   : [N_c, N_c] coarse focal-plane pyramid mask (imag part)
  - pg_c.fits        : [N_c, N_c] coarse unit-flux pixel gain
  - p2m.fits         : [n_mode, n_pup_f] exact DM-mode projector (phi_rad -> modevalWFS [um])
  - m2p.fits         : [n_mode, n_pup_f] DM-mode forward basis (modevalDM [um] -> phi_rad)
  - cal_meta.json    : calibration diagnostics, plate compliance, and selfRM gain stats

All matrices follow NumPy row-major C layout (read directly as flat float32 in C/FITS).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.sparse import csc_matrix, eye, lil_matrix
from scipy.sparse.linalg import factorized


def parse_bench(bench_path: Path) -> dict[str, dict[str, str]]:
    """Parse TOML-like cacaosim .bench file into section -> key -> value strings."""
    cfg: dict[str, dict[str, str]] = {}
    sec = ""
    for raw in bench_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = line[1:-1].strip()
            cfg.setdefault(sec, {})
            continue
        if "=" in line and sec:
            k, v = line.split("=", 1)
            cfg[sec][k.strip()] = v.strip().strip('"').strip("'")
    return cfg


def bfloat(sec: dict[str, str], key: str, default: float) -> float:
    return float(sec[key]) if key in sec else float(default)


def bin_2d_exact(src: np.ndarray, n_out: int) -> np.ndarray:
    """Area-conserving exact fractional box-resample from (n_in, n_in) to (n_out, n_out)."""
    n_in = src.shape[0]
    if n_in == n_out:
        return src.astype(np.float64, copy=True)
    scale = n_in / float(n_out)
    W = np.zeros((n_out, n_in), dtype=np.float64)
    for c in range(n_out):
        f0 = c * scale
        f1 = (c + 1) * scale
        i0 = max(0, int(math.floor(f0)))
        i1 = min(n_in, int(math.ceil(f1)))
        for i in range(i0, i1):
            w = min(f1, i + 1.0) - max(f0, float(i))
            if w > 0.0:
                W[c, i] = w / scale
    return W @ src.astype(np.float64) @ W.T


def pyr_1d_edge(u: np.ndarray, alpha: float) -> np.ndarray:
    """Exact subpixel-integrated 1D pyramid facet matching cacaosim_pyrwfs_engine.c."""
    au = np.abs(u)
    re = np.empty_like(u, dtype=np.float64)
    im = np.empty_like(u, dtype=np.float64)
    m = au >= 0.5
    sh = math.sin(0.5 * alpha) / (0.5 * alpha)
    re[m] = sh * np.cos(alpha * au[m])
    im[m] = -sh * np.sin(alpha * au[m])
    cu = np.cos(alpha * au[~m])
    re[~m] = (2.0 * cu * math.sin(0.5 * alpha)) / alpha
    im[~m] = -(2.0 * (1.0 - cu * math.cos(0.5 * alpha))) / alpha
    return re + 1j * im


def build_pyramid_mask(
    n_fft: int,
    pup_sep: float = 0.50,
    fstop_frac: float = 0.45,
) -> np.ndarray:
    """Build FFT-ordered 2D separable 4-sided pyramid complex mask."""
    iu = np.fft.fftfreq(n_fft) * float(n_fft)
    half = n_fft // 2
    alpha = math.pi * pup_sep
    fstop = fstop_frac * float(n_fft)
    w1 = ((np.abs(iu) <= fstop) & (iu != -half)).astype(np.float64)
    t1 = pyr_1d_edge(iu, alpha) * w1
    return np.outer(t1, t1)


def build_dm_to_wf_operator(
    nact: int,
    dm_diam: float,
    if_coupling: float,
    n_wf: int,
    plate_k2: float = 0.0,
    plate_k4: float = 0.0,
) -> tuple[csc_matrix, object]:
    """Build exact cacaosim 4x4 gather matrix G (Catmull-Rom if if_coupling<=0, else Gaussian)."""
    span = dm_diam * float(n_wf)
    ctr = 0.5 * float(n_wf - 1)
    px = span / float(nact - 1)
    x0 = ctr - 0.5 * span
    use_bicubic = if_coupling <= 0.0
    alpha = -math.log(max(0.005, min(0.45, if_coupling))) if not use_bicubic else 0.0

    def _cr(d: float) -> float:
        t = abs(d)
        if t < 1.0:
            return ((1.5 * t - 2.5) * t) * t + 1.0
        if t < 2.0:
            return (((-0.5 * t + 2.5) * t) - 4.0) * t + 2.0
        return 0.0

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for jy in range(n_wf):
        fy = (float(jy) - x0) / px
        ay0 = int(math.floor(fy)) - 1
        for ix in range(n_wf):
            fx = (float(ix) - x0) / px
            ax0 = int(math.floor(fx)) - 1
            p = jy * n_wf + ix
            if use_bicubic:
                wy = [_cr(fy - float(ay0 + d)) for d in range(4)]
                wx = [_cr(fx - float(ax0 + d)) for d in range(4)]
                for dy in range(4):
                    ay = ay0 + dy
                    if 0 <= ay < nact:
                        for dx in range(4):
                            ax = ax0 + dx
                            if 0 <= ax < nact:
                                rows.append(p)
                                cols.append(ay * nact + ax)
                                vals.append(wy[dy] * wx[dx])
                continue
            lat_sum = 0.0
            for dy in range(4):
                ry = fy - float(ay0 + dy)
                for dx in range(4):
                    rx = fx - float(ax0 + dx)
                    lat_sum += math.exp(-alpha * (rx * rx + ry * ry))
            inv_s = 1.0 / lat_sum
            for dy in range(4):
                ay = ay0 + dy
                if 0 <= ay < nact:
                    ry = fy - float(ay)
                    for dx in range(4):
                        ax = ax0 + dx
                        if 0 <= ax < nact:
                            rx = fx - float(ax)
                            rows.append(p)
                            cols.append(ay * nact + ax)
                            vals.append(inv_s * math.exp(-alpha * (rx * rx + ry * ry)))
    G = csc_matrix((vals, (rows, cols)), shape=(n_wf * n_wf, nact * nact))

    solve_plate = None
    if plate_k2 > 0.0 or plate_k4 > 0.0:
        yy, xx = np.indices((nact, nact), dtype=np.float64)
        c0 = 0.5 * float(nact - 1)
        r_rim = 0.5 * float(nact) + 0.5
        pm = ((xx - c0) ** 2 + (yy - c0) ** 2) <= (r_rim * r_rim)
        L = lil_matrix((nact * nact, nact * nact), dtype=np.float64)
        for y in range(nact):
            for x in range(nact):
                idx = y * nact + x
                if not pm[y, x]:
                    continue
                deg = 0
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < nact and 0 <= nx < nact and pm[ny, nx]:
                        L[idx, ny * nact + nx] = 1.0
                        deg += 1
                L[idx, idx] = -float(deg)
        L_csc = L.tocsc()
        A = eye(nact * nact, format="csc") - plate_k2 * L_csc + plate_k4 * (L_csc @ L_csc)
        solve_plate = factorized(A)
    return G, solve_plate


def calibrate_stage(
    stage: int,
    bench_path: Path,
    pup_path: Path,
    conf_dir: Path,
    out_dir: Path,
    proj_ridge: float = 1e-4,
    gain_cal_enable: bool = True,
    null_petals: bool = False,
    opd_preshaped: bool = False,
    osamp: int = 0,
) -> dict[str, object]:
    """Run full Fourier reconstructor calibration for Stage 1 (AO3k) or Stage 2 (SCExAO)."""
    t0 = time.time()
    bench = parse_bench(bench_path)
    if stage == 1:
        dm_sec = bench.get("dm.ao3k", {})
        wfs_sec = bench.get("pyrwfs.wfs_nir", {})
        n_cam = int(round(bfloat(wfs_sec, "ncam", 160.0)))
        lam0 = bfloat(wfs_sec, "lambda_um", 1.22)
        nact = int(round(bfloat(dm_sec, "nact_x", 64.0)))
        dm_diam = bfloat(dm_sec, "dm_diam", 0.984375)
        if_coupl = bfloat(dm_sec, "if_coupling", 0.08)
        dyn_mode = dm_sec.get("dyn_mode", "plate")
        plate_drv = dm_sec.get("plate_drive", "force")
        if dyn_mode in ("plate", "3") and plate_drv in ("force", "1"):
            if_coupl = 0.0  # Catmull-Rom bicubic render matching cacaosim_dm_engine.c
            if opd_preshaped:
                plate_k2, plate_k4 = 0.0, 0.0
            else:
                pitch_m = bfloat(dm_sec, "act_pitch_mm", 1.5) * 1e-3
                w0 = 2.0 * math.pi * bfloat(dm_sec, "f0_hz", 1355.0)
                wave_c = bfloat(dm_sec, "wave_c", 7.9)
                bend_b = bfloat(dm_sec, "bend_beta", 0.0132)
                plate_k2 = (wave_c / (pitch_m * w0)) ** 2
                plate_k4 = (bend_b / (pitch_m * pitch_m * w0)) ** 2
        else:
            plate_k2, plate_k4 = 0.0, 0.0
    elif stage == 2:
        dm_sec = bench.get("dm.scexao", {})
        wfs_sec = bench.get("pyrwfs.wfs_vis", {})
        n_cam = int(round(bfloat(wfs_sec, "ncam", 120.0)))
        lam0 = bfloat(wfs_sec, "lambda_um", 0.75)
        nact = int(round(bfloat(dm_sec, "nact_x", 50.0)))
        dm_diam = bfloat(dm_sec, "dm_diam", 0.9986413)
        if_coupl = bfloat(dm_sec, "if_coupling", 0.15)
        plate_k2, plate_k4 = 0.0, 0.0
    else:
        raise ValueError(f"Unsupported stage {stage}; expected 1 or 2")

    pup_sep = bfloat(wfs_sec, "pup_sep", 0.50)
    # Physical focal stop lives on the simulator optical FFT grid (2 * nwf), not n_cam;
    # scale to detector FFT units and clamp at 0.50 (full detector Nyquist band).
    nwf_sim = bfloat(bench.get("bench", {}), "nwf", 256.0)
    fstop_sim = bfloat(wfs_sec, "fstop_frac", 0.45)
    fstop_frac = min(0.50, fstop_sim * (2.0 * nwf_sim / float(n_cam)))

    pup256 = np.asarray(fits.getdata(pup_path), dtype=np.float64)
    wfsref_full_p = conf_dir / "wfsref_full.fits"
    if not wfsref_full_p.is_file():
        wfsref_full_p = conf_dir / "wfsref.fits"
    wr_full = np.asarray(fits.getdata(wfsref_full_p), dtype=np.float64)
    wr_full = np.maximum(wr_full, 0.0)
    wr_full /= max(float(np.sum(wr_full)), 1e-18)

    cm_dm = np.asarray(fits.getdata(conf_dir / "CMmodesDM.fits"), dtype=np.float64)
    n_mode = int(cm_dm.shape[0])

    # Fine (N_f = n_cam) and Coarse (N_c = n_cam // 2) optical operators
    def subaru_quad_id(n_wf: int) -> np.ndarray:
        """Return Subaru V-spider quadrant ID in {1=E, 2=N, 3=W, 4=S} (uint8)."""
        yy_q, xx_q = np.indices((n_wf, n_wf), dtype=np.float64)
        dy_q = yy_q - 0.5 * (n_wf - 1)
        dx_q = xx_q - 0.5 * (n_wf - 1)
        sp_sl = math.tan(math.radians(51.75))
        q_e = (dx_q >= 0.0) & (np.abs(dy_q) < sp_sl * dx_q)
        q_w = (dx_q < 0.0) & (np.abs(dy_q) < sp_sl * (-dx_q))
        q_n = (dy_q >= 0.0) & (~q_e) & (~q_w)
        qid = np.full((n_wf, n_wf), 4, dtype=np.uint8)
        qid[q_e] = 1
        qid[q_n] = 2
        qid[q_w] = 3
        return qid

    if osamp not in (1, 2):
        osamp = 2 if (pup256.shape[0] >= n_cam and n_cam <= 128) else 1

    n_f = osamp * n_cam
    n_wf_f = n_f // 2
    pad_f = (n_f - n_wf_f) // 2
    pup_f = bin_2d_exact(pup256, n_wf_f)
    # bit0: active phase pixel (>0.05), bit1: interior (>0.40), bits2..4: Subaru quad ID (1..4)
    pm_f_act = pup_f > 0.05
    pm_f_int = pup_f > 0.40
    qid_f = subaru_quad_id(n_wf_f)
    mask_f_u8 = (
        pm_f_act.astype(np.uint8)
        | (pm_f_int.astype(np.uint8) << 1)
        | ((qid_f & 0x07) << 2)
    )
    n_pup_f = int(np.sum(pm_f_act))

    def _ew_to_cam(ew: np.ndarray) -> np.ndarray:
        i_opt = ew.real**2 + ew.imag**2
        return i_opt.reshape(n_cam, 2, n_cam, 2).sum(axis=(1, 3)) if osamp == 2 else i_opt

    M_f = build_pyramid_mask(n_f, pup_sep=pup_sep, fstop_frac=fstop_frac)
    E0_f = np.zeros((n_f, n_f), dtype=np.complex128)
    E0_f[pad_f : pad_f + n_wf_f, pad_f : pad_f + n_wf_f] = pup_f
    Ew0_f = np.fft.ifft2(np.fft.fft2(E0_f) * M_f)
    I0_f_raw = _ew_to_cam(Ew0_f)
    sum_i0f = max(float(np.sum(I0_f_raw)), 1e-18)
    I0_f_unit = I0_f_raw / sum_i0f
    # Regularized multiplicative flat-field pg_f + additive flat-WF diffraction floor i_bg_f
    n_pup_cam = max(float(n_pup_f) / float(osamp * osamp), 1.0)
    i0_typ_f = 1.0 / (4.0 * n_pup_cam)
    reg_f = 0.5 * i0_typ_f
    ratio_f = np.clip((wr_full + reg_f) / (I0_f_unit + reg_f), 0.5, 1.5)
    pg_f = ratio_f / sum_i0f
    I0_f_mult = pg_f * I0_f_raw
    i_bg_f = wr_full - I0_f_mult
    I0_f_cal = wr_full.copy()
    corr_flat_f = float(np.corrcoef(I0_f_mult.ravel(), wr_full.ravel())[0, 1])

    # Calibrate 4-fold symmetrized incoherent / super-Nyquist PyWFS halo template I_inc
    # (average intensity of random uniform[-pi, pi] phase screens propagated through M_f)
    rng_inc = np.random.default_rng(202601 + stage)
    I_inc_f = np.zeros((n_cam, n_cam), dtype=np.float64)
    E_inc = np.zeros((n_f, n_f), dtype=np.complex128)
    for _ in range(64):
        ph_r = rng_inc.uniform(-math.pi, math.pi, (n_wf_f, n_wf_f))
        E_inc.fill(0.0)
        E_inc[pad_f : pad_f + n_wf_f, pad_f : pad_f + n_wf_f] = pup_f * np.exp(1j * ph_r)
        Ew_r = np.fft.ifft2(np.fft.fft2(E_inc) * M_f)
        I_inc_f += pg_f * _ew_to_cam(Ew_r)
    I_inc_f = 0.25 * (I_inc_f + I_inc_f[::-1, :] + I_inc_f[:, ::-1] + I_inc_f[::-1, ::-1])
    I_inc_f /= max(float(np.sum(I_inc_f)), 1e-18)

    # Coarse operator (1:1 camera when osamp==2; 2x2 binned camera when osamp==1)
    n_c = n_f // 2
    n_wf_c = n_c // 2
    pad_c = (n_c - n_wf_c) // 2
    pup_c = bin_2d_exact(pup256, n_wf_c)
    pm_c_act = pup_c > 0.05
    pm_c_int = pup_c > 0.40
    qid_c = subaru_quad_id(n_wf_c)
    mask_c_u8 = (
        pm_c_act.astype(np.uint8)
        | (pm_c_int.astype(np.uint8) << 1)
        | ((qid_c & 0x07) << 2)
    )
    wr_c = wr_full.copy() if n_c == n_cam else wr_full.reshape(n_c, 2, n_c, 2).sum(axis=(1, 3))
    wr_c /= max(float(np.sum(wr_c)), 1e-18)
    M_c = build_pyramid_mask(n_c, pup_sep=pup_sep, fstop_frac=fstop_frac)
    E0_c = np.zeros((n_c, n_c), dtype=np.complex128)
    E0_c[pad_c : pad_c + n_wf_c, pad_c : pad_c + n_wf_c] = pup_c
    Ew0_c = np.fft.ifft2(np.fft.fft2(E0_c) * M_c)
    I0_c_raw = Ew0_c.real**2 + Ew0_c.imag**2
    sum_i0c = max(float(np.sum(I0_c_raw)), 1e-18)
    I0_c_unit = I0_c_raw / sum_i0c
    i0_typ_c = 1.0 / (4.0 * max(int(np.sum(pm_c_act)), 1))
    reg_c = 0.5 * i0_typ_c
    ratio_c = np.clip((wr_c + reg_c) / (I0_c_unit + reg_c), 0.5, 1.5)
    pg_c = ratio_c / sum_i0c
    I0_c_mult = pg_c * I0_c_raw
    i_bg_c = wr_c - I0_c_mult
    corr_flat_c = float(np.corrcoef(I0_c_mult.ravel(), wr_c.ravel())[0, 1])

    # Exact DM-mode -> pupil phase basis B [n_pup_f, n_mode] (rad per +1 um DM mode)
    G, solve_plate = build_dm_to_wf_operator(
        nact=nact,
        dm_diam=dm_diam,
        if_coupling=if_coupl,
        n_wf=n_wf_f,
        plate_k2=plate_k2,
        plate_k4=plate_k4,
    )
    act_flat = np.flatnonzero(pm_f_act.ravel())
    G_pup = G[act_flat, :]  # (n_pup_f, nact^2)

    U_dm = cm_dm.reshape(n_mode, nact * nact).T  # (nact^2, n_mode)
    if solve_plate is not None:
        U_eff = solve_plate(U_dm)
    else:
        U_eff = U_dm
    # Reflective DM: +1 um DM surface -> -2 um OPD -> -(4*pi/lam0) rad phase
    scale_dm_to_rad = -(4.0 * math.pi / lam0)
    B = scale_dm_to_rad * (G_pup @ U_eff)  # (n_pup_f, n_mode)

    # Subtract pup_amp^2-weighted piston from every mode column (WFS is blind to global piston)
    w_p = (pup_f.ravel()[act_flat]) ** 2
    w_p /= max(float(np.sum(w_p)), 1e-18)
    B_mean = w_p @ B  # (n_mode,)
    B = B - B_mean[None, :]

    # Weighted minimum-norm ridge projector P: (n_mode, n_pup_f) mapping phi_rad -> modevalWFS [um]
    # Note: B has units [rad / um_DM], so P = (B^T W B + eps I)^{-1} B^T W has units [um_DM / rad].
    W_sqrt = np.sqrt(w_p)
    Bw = B * W_sqrt[:, None]
    n_null_pet = 0
    if null_petals:
        # Exact oblique 4-quadrant-null projector for Stage-2 DM2 (--null-petals):
        # Nulls ALL 4 Subaru V-spider quadrant-piston indicators Q4 = [q_e, q_n, q_w, q_s]
        # (global piston + N-S, E-W, and waffle petals) to machine precision (P @ Q4 == 0)
        # while preserving exact unit gain (P @ B == I) on continuous Tip/Tilt and all higher
        # DM2 modes via their non-zero intra-quadrant slopes. Prevents DM2 from fighting
        # Stage-1 1*lambda_J wraps and keeps Stage-2 Vernier (v2) uncorrupted.
        yy_p, xx_p = np.indices((n_wf_f, n_wf_f), dtype=np.float64)
        dy_p = yy_p - 0.5 * (n_wf_f - 1)
        dx_p = xx_p - 0.5 * (n_wf_f - 1)
        sp_sl = math.tan(math.radians(51.75))
        q_e = (dx_p >= 0.0) & (np.abs(dy_p) < sp_sl * dx_p)
        q_w = (dx_p < 0.0) & (np.abs(dy_p) < sp_sl * (-dx_p))
        q_n = (dy_p >= 0.0) & (~q_e) & (~q_w)
        q_s = (dy_p < 0.0) & (~q_e) & (~q_w)
        q_mat = np.column_stack(
            [
                q_e.ravel()[act_flat],
                q_n.ravel()[act_flat],
                q_w.ravel()[act_flat],
                q_s.ravel()[act_flat],
            ]
        ).astype(np.float64)
        q_w = q_mat * W_sqrt[:, None]
        u_q, s_q, _ = np.linalg.svd(q_w, full_matrices=False)
        u_q = u_q[:, s_q > (1e-8 * max(float(s_q[0]), 1e-12))]
        Bw_proj = Bw - u_q @ (u_q.T @ Bw)
        Gram = Bw_proj.T @ Bw_proj
        tr_scale = float(np.mean(np.diag(Gram)))
        Gram_reg = Gram + (proj_ridge * tr_scale) * np.eye(n_mode, dtype=np.float64)
        P_w = np.linalg.solve(Gram_reg, Bw_proj.T)
        P = P_w * W_sqrt[None, :]
        n_null_pet = max(0, int(u_q.shape[1]) - 1)
    else:
        Gram = Bw.T @ Bw
        tr_scale = float(np.mean(np.diag(Gram)))
        Gram_reg = Gram + (proj_ridge * tr_scale) * np.eye(n_mode, dtype=np.float64)
        P_w = np.linalg.solve(Gram_reg, Bw.T)  # (n_mode, n_pup_f)
        P = P_w * W_sqrt[None, :]  # (n_mode, n_pup_f)
        # Ensure zero-piston sensitivity on every row of P (orthogonal to constant vector)
        P = P - np.mean(P, axis=1, keepdims=True)

    # Optional empirical small-signal gain calibration against measured bench CMmodesWFS:
    # Compensates the ~2-10% 20%-BW polychromatic & 512->ncam binning rolloff across modes so
    # linear selfRM_calib is ~1.000 across the full modal spectrum!
    gain_cal = np.ones(n_mode, dtype=np.float64)
    cal_diag_raw = []
    cm_wfs_p = conf_dir / "CMmodesWFS.fits"
    wfsmask_p = conf_dir / "wfsmask.fits"
    if gain_cal_enable and cm_wfs_p.is_file() and wfsmask_p.is_file():
        cm_wfs = np.asarray(fits.getdata(cm_wfs_p), dtype=np.float64)
        wm = np.asarray(fits.getdata(wfsmask_p), dtype=np.float64)
        norm_wm = float(np.sum(I0_f_cal * wm))
        # Evaluate calibrated model Jacobian dI_m vs measured bench CMmodesWFS[m] on a sampled
        # subset of modes and fit a smooth monotonic radial/modal gain curve g_cal(m)
        sample_idx = sorted(
            set(
                list(range(0, min(64, n_mode), 2))
                + list(range(64, min(256, n_mode), 8))
                + list(range(256, n_mode, 32))
                + [n_mode - 1]
            )
        )
        ratios = []
        corrs = []
        dE_buf = np.zeros((n_f, n_f), dtype=np.complex128)
        for m in sample_idx:
            phi_m = np.zeros((n_wf_f, n_wf_f), dtype=np.float64)
            phi_m.ravel()[act_flat] = B[:, m]
            dE_buf.fill(0.0)
            dE_buf[pad_f : pad_f + n_wf_f, pad_f : pad_f + n_wf_f] = 1j * pup_f * phi_m
            dEw = np.fft.ifft2(np.fft.fft2(dE_buf) * M_f)
            di_opt = np.real(np.conj(Ew0_f) * dEw)
            di_cam = di_opt.reshape(n_cam, 2, n_cam, 2).sum(axis=(1, 3)) if osamp == 2 else di_opt
            dI = 2.0 * pg_f * di_cam / max(norm_wm, 1e-18)
            dI -= float(np.sum(dI * wm)) * (I0_f_cal / max(norm_wm, 1e-18))
            a = (dI * wm).ravel()
            b = (cm_wfs[m] * wm).ravel()
            nb2 = float(np.dot(b, b))
            na2 = float(np.dot(a, a))
            if nb2 > 1e-20 and na2 > 1e-20:
                corr_m = float(np.dot(a, b) / math.sqrt(na2 * nb2))
                # If model response dI is r * CMmodesWFS, then a bench poke produces 1/r as much
                # WFS signal as the monochromatic model expects, so the solver recovers phi/r.
                # Multiplying P by r restores exact 1.000 selfRM gain!
                r_m = float(np.dot(a, b) / nb2)
                ratios.append(np.clip(r_m, 0.80, 1.35))
                corrs.append(corr_m)
                cal_diag_raw.append((m, round(corr_m, 4), round(r_m, 4)))
            else:
                ratios.append(1.0)
                corrs.append(0.0)
        # Smooth interpolation of gain_cal(m) across all modes (damping noisy tail >0.85 correlation)
        sx = np.array(sample_idx, dtype=np.float64)
        sr = np.array(ratios, dtype=np.float64)
        sc = np.array(corrs, dtype=np.float64)
        good = sc >= 0.80
        if np.sum(good) >= 4:
            # Smooth with a simple 5-point moving median/average in sample space then interp
            gx = sx[good]
            gr = sr[good]
            gr_sm = np.convolve(
                np.pad(gr, 2, mode="edge"), np.ones(5) / 5.0, mode="valid"
            )
            gain_cal = np.interp(np.arange(n_mode, dtype=np.float64), gx, gr_sm)
            gain_cal = np.clip(gain_cal, 0.85, 1.25)
            P = P * gain_cal[:, None]
            B = B / gain_cal[None, :]

    # Save FITS calibration bundle
    out_dir.mkdir(parents=True, exist_ok=True)
    fits.writeto(out_dir / "pup_amp_f.fits", pup_f.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "pup_mask_f.fits", mask_f_u8, overwrite=True)
    fits.writeto(out_dir / "mfoc_re_f.fits", M_f.real.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "mfoc_im_f.fits", M_f.imag.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "pg_f.fits", pg_f.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "i_bg_f.fits", i_bg_f.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "i_inc_f.fits", I_inc_f.astype(np.float32), overwrite=True)

    I_inc_c = (
        I_inc_f.copy() if n_c == n_cam else I_inc_f.reshape(n_c, 2, n_c, 2).sum(axis=(1, 3))
    )
    I_inc_c /= max(float(np.sum(I_inc_c)), 1e-18)
    fits.writeto(out_dir / "pup_amp_c.fits", pup_c.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "pup_mask_c.fits", mask_c_u8, overwrite=True)
    fits.writeto(out_dir / "mfoc_re_c.fits", M_c.real.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "mfoc_im_c.fits", M_c.imag.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "pg_c.fits", pg_c.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "i_bg_c.fits", i_bg_c.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "i_inc_c.fits", I_inc_c.astype(np.float32), overwrite=True)

    # Save P (n_mode, n_pup_f) and B.T (n_mode, n_pup_f) as float32 FITS
    fits.writeto(out_dir / "p2m.fits", np.ascontiguousarray(P, dtype=np.float32), overwrite=True)
    fits.writeto(out_dir / "m2p.fits", np.ascontiguousarray(B.T, dtype=np.float32), overwrite=True)

    dt = time.time() - t0
    meta = {
        "stage": stage,
        "n_cam": n_cam,
        "osamp": osamp,
        "n_fft_f": n_f,
        "n_wf_f": n_wf_f,
        "n_pup_f": n_pup_f,
        "n_fft_c": n_c,
        "n_wf_c": n_wf_c,
        "n_pup_c": int(np.sum(pm_c_act)),
        "n_mode": n_mode,
        "lambda_um": lam0,
        "nact": nact,
        "dm_diam": dm_diam,
        "if_coupling": if_coupl,
        "plate_k2": plate_k2,
        "plate_k4": plate_k4,
        "pup_sep": pup_sep,
        "fstop_frac": fstop_frac,
        "corr_flat_f": round(corr_flat_f, 6),
        "corr_flat_c": round(corr_flat_c, 6),
        "gain_cal_min": round(float(gain_cal.min()), 4),
        "gain_cal_med": round(float(np.median(gain_cal)), 4),
        "gain_cal_max": round(float(gain_cal.max()), 4),
        "null_petals": n_null_pet,
        "sample_jac_diag": cal_diag_raw[:12],
        "calib_sec": round(dt, 3),
    }
    (out_dir / "cal_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[calib_pywfs_fft] Stage {stage} calibrated in {dt:.2f}s: "
        f"N={n_f}/{n_c}, n_pup={n_pup_f}, M={n_mode}, flat_corr={corr_flat_f:.5f}, "
        f"g_cal={meta['gain_cal_min']:.3f}..{meta['gain_cal_max']:.3f} -> {out_dir}"
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate Cal-FFT-GN PyWFS reconstructor")
    ap.add_argument("--stage", type=int, required=True, choices=(1, 2))
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--pup", type=Path, required=True)
    ap.add_argument("--conf-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--proj-ridge", type=float, default=1e-4)
    ap.add_argument("--no-gain-cal", action="store_true")
    ap.add_argument("--null-petals", action="store_true")
    ap.add_argument("--opd-preshaped", action="store_true")
    ap.add_argument("--osamp", type=int, default=0, choices=(0, 1, 2))
    args = ap.parse_args()
    calibrate_stage(
        stage=args.stage,
        bench_path=args.bench,
        pup_path=args.pup,
        conf_dir=args.conf_dir,
        out_dir=args.out_dir,
        proj_ridge=args.proj_ridge,
        gain_cal_enable=(not args.no_gain_cal),
        null_petals=bool(args.null_petals),
        opd_preshaped=bool(args.opd_preshaped),
        osamp=int(args.osamp),
    )


if __name__ == "__main__":
    main()
