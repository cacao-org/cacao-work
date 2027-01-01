#!/usr/bin/env python3
"""Calibrate Stage-1 passive petal-unwrap templates & DM1 Voronoi petal modes.

Generates:
  1. petal_dm_modes.fits : float32 FITS cube (4, nact_y, nact_x) -> milk (nact_x, nact_y, 4)
       Zero-mean Voronoi nearest-petal DM1 modes ordered [E, N, W, S], scaled so
       +1.0 applies +p_eq_um DM OPD (+p_eq_um/2 surface), which cancels a +1 lambda_J
       residual petal wrap since wf_stg1 = wf_raw - 2 * dm_cmd.
  2. petal_wfs_M.fits    : float32 FITS matrix (ncam*ncam, 7) -> milk (7, ncam*ncam)
       Linear matched filter matrix so `aol1_petalM @ vec(aol1_imWFS2)` yields:
         [0] ev_sn  : symmetry-clean Even(S - N)  (+1 for S=+-1w, -1 for N=+-1w)
         [1] ev_ew  : symmetry-clean Even(E - W)  (+1 for E=+-1w, -1 for W=+-1w)
         [2] ev_adj : symmetry-clean Even(SE - SW)(+1 for S+E / N+W, -1 for S+W / N+E)
         [3] sg_e   : edge-free chromatic Odd Sign for East  (+1 for E=+1w, -1 for E=-1w)
         [4] sg_n   : edge-free chromatic Odd Sign for North (+1 for N=+1w, -1 for N=-1w)
         [5] sg_w   : edge-free chromatic Odd Sign for West  (+1 for W=+1w, -1 for W=-1w)
         [6] sg_s   : edge-free chromatic Odd Sign for South (+1 for S=+1w, -1 for S=-1w)
  3. petal_ctrl_meta.json: calibration diagnostics, equilibrium p_eq_um, bias ratio,
       wfsref correlation, chrom_sep, and recommended use_sign mode.
"""

from __future__ import annotations

import argparse
import configparser
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import fft as spfft
from scipy.ndimage import distance_transform_edt, label

# Exact cacaosim_beam.c spectral grid constants
CACAOSIM_NSPEC = 32
CACAOSIM_SPEC_L0_UM = 0.40
CACAOSIM_SPEC_L1_UM = 2.40
CACAOSIM_SPEC_DL_UM = (CACAOSIM_SPEC_L1_UM - CACAOSIM_SPEC_L0_UM) / CACAOSIM_NSPEC


def parse_bench(bench_path: Path) -> dict[str, dict[str, str]]:
    """Parse TOML-like cacaosim .bench INI file into section -> key -> raw value."""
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


def bint(sec: dict[str, str], key: str, default: int) -> int:
    return int(round(float(sec[key]))) if key in sec else int(default)


def planck_photon_rel(lam_um: float, teff_k: float) -> float:
    hc_k = 14387.77
    t_eff = teff_k if teff_k > 500.0 else 5778.0
    x = hc_k / (lam_um * t_eff)
    x0 = hc_k / (0.55 * t_eff)
    if x > 80.0:
        return 0.0
    n_lam = 1.0 / ((lam_um**4) * math.expm1(x))
    n_v = 1.0 / ((0.55**4) * math.expm1(x0))
    return n_lam / n_v if n_v > 0.0 else 1.0


def smooth_step_lo(lam: float, cut: float, roll: float) -> float:
    w = roll if roll > 1e-4 else 0.02
    z = 4.0 * (lam - cut) / w
    if z > 40.0:
        return 0.0
    if z < -40.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(z))


def compute_wfs1_spectrum(bench: dict[str, dict[str, str]]) -> tuple[list[float], list[float], float, float]:
    """Replicate cacaosim_beam.c spectral propagation to [pyrwfs.wfs_nir]."""
    b = bench.get("bench", {})
    dm = bench.get("dm.ao3k", {})
    spl = bench.get("splitter.dichroic_stg1", {})
    wfs = bench.get("pyrwfs.wfs_nir", {})

    tel_diam = bfloat(b, "tel_diam_m", 7.95)
    cobs = bfloat(b, "cobs", 0.307)
    star_mag = bfloat(b, "star_mag", 8.0)
    star_teff = bfloat(b, "star_teff", 9600.0)
    tput_tel = bfloat(b, "tput_tel", 0.20)
    dm_tput = bfloat(dm, "tput", 0.98)

    area = 0.25 * math.pi * tel_diam * tel_diam * (1.0 - cobs * cobs)
    f0_v = 1.0e11 * (10.0 ** (-0.4 * star_mag))
    base_flx = f0_v * area * tput_tel * CACAOSIM_SPEC_DL_UM

    # 32-bin entrance photon spectrum -> DM1 throughput -> dichroic_stg1 reflection
    ph_s = np.zeros(CACAOSIM_NSPEC, dtype=np.float64)
    spl_mode = spl.get("mode", "dichroic_bp")
    lam_cut = bfloat(spl, "lambda_cut", 1.22)
    band_w = bfloat(spl, "band_width", 0.30)
    roll = bfloat(spl, "roll_um", 0.03)
    eff_r = bfloat(spl, "eff_refl", 0.95)
    eff_t = bfloat(spl, "eff_trans", 0.95)
    r_gray = bfloat(spl, "r_gray", 0.5)
    t_gray = bfloat(spl, "t_gray", 0.5)

    for idx in range(CACAOSIM_NSPEC):
        lam = CACAOSIM_SPEC_L0_UM + (idx + 0.5) * CACAOSIM_SPEC_DL_UM
        fl = base_flx * planck_photon_rel(lam, star_teff) * dm_tput
        if spl_mode == "gray":
            r, t = r_gray, t_gray
        elif spl_mode == "dichroic_lp":
            s = smooth_step_lo(lam, lam_cut, roll)
            r, t = eff_r * s, eff_t * (1.0 - s)
        elif spl_mode == "dichroic_sp":
            s = smooth_step_lo(lam, lam_cut, roll)
            r, t = eff_r * (1.0 - s), eff_t * s
        else:
            hw = 0.5 * (band_w if band_w > 0.01 else 0.20)
            s1 = 1.0 - smooth_step_lo(lam, lam_cut - hw, roll)
            s2 = smooth_step_lo(lam, lam_cut + hw, roll)
            bp = s1 * s2
            r, t = eff_r * bp, eff_t * (1.0 - bp)
        if r + t > 1.0:
            r /= r + t
        ph_s[idx] = fl * r

    # Exact piecewise-linear sub-band quadrature (cacaosim_spec_sample_band)
    lam0 = bfloat(wfs, "lambda_um", 1.22)
    bw = bfloat(wfs, "bw_frac", 0.20)
    nlam = max(1, bint(wfs, "nlambda", 2))
    qe = bfloat(wfs, "qe", 0.80)
    rate_hz = bfloat(wfs, "rate_hz", 1000.0)
    dt_s = 1.0 / max(rate_hz, 1.0)

    if bw <= 0.0:
        return [lam0] * nlam, [1.0 / nlam] * nlam, lam0, 0.0

    def integrate_interval(l_lo: float, l_hi: float) -> tuple[float, float]:
        if not (l_hi > l_lo):
            return 0.0, 0.0
        dl = CACAOSIM_SPEC_DL_UM
        inv_dl = 1.0 / dl
        sum_r = 0.0
        sum_w = 0.0
        for seg in range(CACAOSIM_NSPEC + 1):
            if seg == 0:
                x0 = CACAOSIM_SPEC_L0_UM
                x1 = x0 + 0.5 * dl
                d0 = d1 = ph_s[0] * inv_dl
            elif seg == CACAOSIM_NSPEC:
                x0 = CACAOSIM_SPEC_L1_UM - 0.5 * dl
                x1 = CACAOSIM_SPEC_L1_UM
                d0 = d1 = ph_s[CACAOSIM_NSPEC - 1] * inv_dl
            else:
                x0 = CACAOSIM_SPEC_L0_UM + (seg - 0.5) * dl
                x1 = x0 + dl
                d0 = ph_s[seg - 1] * inv_dl
                d1 = ph_s[seg] * inv_dl
            a = max(l_lo, x0)
            b_pt = min(l_hi, x1)
            if b_pt > a:
                slope = (d1 - d0) / (x1 - x0) if x1 > x0 else 0.0
                sa = d0 + slope * (a - x0)
                sb = d0 + slope * (b_pt - x0)
                h = b_pt - a
                sum_r += 0.5 * h * (sa + sb)
                sum_w += (h / 6.0) * ((2.0 * a + b_pt) * sa + (a + 2.0 * b_pt) * sb)
        return sum_r, sum_w

    lmin = max(0.05, lam0 * (1.0 - 0.5 * bw))
    lmax = lam0 * (1.0 + 0.5 * bw)
    sub_w = (lmax - lmin) / nlam
    sub_r = []
    sub_l = []
    tot_r = 0.0
    tot_wl = 0.0
    for c in range(nlam):
        c_lo = lmin + c * sub_w
        c_hi = lmax if (c + 1 == nlam) else (c_lo + sub_w)
        r_c, wl_c = integrate_interval(c_lo, c_hi)
        sub_r.append(r_c)
        sub_l.append(wl_c / r_c if r_c > 1e-30 else 0.5 * (c_lo + c_hi))
        tot_r += r_c
        tot_wl += wl_c

    if tot_r > 1e-30:
        weights = [r_c / tot_r for r_c in sub_r]
        eff_lam = tot_wl / tot_r
        flux_e = tot_r * dt_s * qe
    else:
        weights = [1.0 / nlam] * nlam
        eff_lam = lam0
        flux_e = 0.0
    return sub_l, weights, eff_lam, flux_e


def pyr_1d_edge(u: np.ndarray, alpha: float, roof2: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact replica of cacaosim_pyrwfs_engine.c::pyr_1d_edge."""
    au = np.abs(u)
    re = np.empty_like(u, dtype=np.float64)
    im = np.empty_like(u, dtype=np.float64)
    out_m = au >= 0.5
    if roof2 > 0.0:
        # Smooth roof edge approximation matching cacaosim_pyrwfs_engine.c
        phi = alpha * np.sqrt(u * u + roof2)
        re[:] = np.cos(phi)
        im[:] = -np.sin(phi)
        return re, im
    sinc_h = math.sin(0.5 * alpha) / (0.5 * alpha)
    re[out_m] = sinc_h * np.cos(alpha * au[out_m])
    im[out_m] = -sinc_h * np.sin(alpha * au[out_m])
    cu = np.cos(alpha * au[~out_m])
    re[~out_m] = (2.0 * cu * math.sin(0.5 * alpha)) / alpha
    im[~out_m] = -(2.0 * (1.0 - cu * math.cos(0.5 * alpha))) / alpha
    return re, im


def build_bin_matrix(nfft: int, ncam: int) -> np.ndarray:
    scale = float(nfft) / float(ncam)
    mat = np.zeros((ncam, nfft), dtype=np.float64)
    for c in range(ncam):
        f0 = c * scale
        f1 = (c + 1) * scale
        i0 = max(0, int(math.floor(f0)))
        i1 = min(nfft, int(math.ceil(f1)))
        for i in range(i0, i1):
            w = min(f1, float(i + 1)) - max(f0, float(i))
            if w > 0.0:
                mat[c, i] = w
    return mat


class PolyPyWFSModel:
    """Exact polychromatic (unmodulated or circularly modulated) PyWFS forward model."""

    def __init__(
        self,
        pup_amp: np.ndarray,
        ncam: int,
        lam0_um: float,
        chan_lam_um: list[float],
        chan_weight: list[float],
        pup_diam: float = 0.9375,
        pup_sep: float = 0.5,
        fstop_frac: float = 0.45,
        chrom_sep: float = 0.0,
        mod_rad_ld: float = 0.0,
        mod_npts: int = 1,
        roof_ld: float = 0.0,
    ) -> None:
        self.pup_amp = np.asarray(pup_amp, dtype=np.float64)
        self.nwf = int(self.pup_amp.shape[0])
        self.nfft = self.nwf * 2
        self.pad = (self.nfft - self.nwf) // 2
        self.ncam = int(ncam)
        self.lam0 = float(lam0_um)
        self.lams = np.asarray(chan_lam_um, dtype=np.float64)
        w_arr = np.asarray(chan_weight, dtype=np.float64)
        self.weights = w_arr / np.sum(w_arr)
        self.bin_m = build_bin_matrix(self.nfft, self.ncam)

        self.mod_rad_ld = float(mod_rad_ld)
        self.npts = int(mod_npts) if (self.mod_rad_ld > 0.0 and mod_npts > 1) else 1
        pix_ld = float(self.nfft) / (pup_diam * float(self.nwf))

        half = self.nfft // 2
        fstop0 = fstop_frac * float(self.nfft)
        coords = np.arange(self.nfft, dtype=np.int64)
        signed = np.where(coords < half, coords, coords - self.nfft).astype(np.float64)
        iv = signed[:, None]
        iu = signed[None, :]
        nyq_bad = (iu == -half) | (iv == -half)
        nlam = len(self.lams)

        # Build masks of shape (nlam, npts, nfft, nfft)
        masks = np.zeros((nlam, self.npts, self.nfft, self.nfft), dtype=np.complex128)
        for ci, lam_c in enumerate(self.lams):
            scale_c = self.lam0 / float(lam_c)
            alpha_c = math.pi * pup_sep * (1.0 + chrom_sep * ((float(lam_c) - self.lam0) / self.lam0))
            roof_c = roof_ld * pix_ld * scale_c if roof_ld > 0.0 else 0.0
            roof2 = roof_c * roof_c
            fstop_c = min(fstop0 * scale_c, 0.49 * float(self.nfft))
            aa = (nlam > 1) or (abs(scale_c - 1.0) > 1e-6)
            if not aa:
                w_stop = ((np.abs(iu) <= fstop_c) & (np.abs(iv) <= fstop_c)).astype(np.float64)
            else:
                wx = np.clip(fstop_c + 0.5 - np.abs(iu), 0.0, 1.0)
                wy = np.clip(fstop_c + 0.5 - np.abs(iv), 0.0, 1.0)
                w_stop = wx * wy
            w_stop[nyq_bad] = 0.0

            r_mod_c = (self.mod_rad_ld * pix_ld * scale_c) if self.npts > 1 else 0.0
            for k in range(self.npts):
                ang = (2.0 * math.pi * (k + 0.5)) / float(self.npts)
                uk = r_mod_c * math.cos(ang)
                vk = r_mod_c * math.sin(ang)
                rx, ix_c = pyr_1d_edge(signed + uk, alpha_c, roof2)
                ry, iy_c = pyr_1d_edge(signed + vk, alpha_c, roof2)
                tx = rx + 1j * ix_c
                ty = ry + 1j * iy_c
                masks[ci, k] = (
                    np.outer(ty, tx) * w_stop / (float(self.nfft * self.nfft) * math.sqrt(self.npts))
                )

        self.masks = masks
        self.lams_3d = self.lams[:, None, None]
        self.weights_3d = self.weights[:, None, None]

        raw0 = self._propagate_unnorm(np.zeros_like(self.pup_amp))
        self.norm0 = float(np.sum(raw0))
        self.ref_unit = raw0 / max(self.norm0, 1e-30)

    def _propagate_unnorm(
        self, opd_um: np.ndarray, pup_amp: np.ndarray | None = None
    ) -> np.ndarray:
        nlam = len(self.lams)
        pad, nwf = self.pad, self.nwf
        buf = np.zeros((nlam, self.nfft, self.nfft), dtype=np.complex128)
        amp = self.pup_amp if pup_amp is None else pup_amp
        opd_3d = opd_um[None, :, :] if opd_um.ndim == 2 else opd_um
        phi = (2.0 * math.pi / self.lams_3d) * opd_3d
        buf[:, pad : pad + nwf, pad : pad + nwf] = amp[None, :, :] * np.exp(1j * phi)
        foc = spfft.fft2(buf, axes=(-2, -1), workers=-1)  # (nlam, nfft, nfft)
        if self.npts == 1:
            det_f = spfft.ifft2(foc * self.masks[:, 0], axes=(-2, -1), workers=-1) * float(self.nfft * self.nfft)
            det = np.sum(self.weights_3d * (det_f.real * det_f.real + det_f.imag * det_f.imag), axis=0)
        else:
            det = np.zeros((self.nfft, self.nfft), dtype=np.float64)
            for ci in range(nlam):
                det_c = spfft.ifft2(foc[ci][None, :, :] * self.masks[ci], axes=(-2, -1), workers=-1) * float(
                    self.nfft * self.nfft
                )
                det += float(self.weights[ci]) * np.sum(det_c.real * det_c.real + det_c.imag * det_c.imag, axis=0)
        return self.bin_m @ det @ self.bin_m.T

    def forward_unit(
        self, opd_um: np.ndarray, pup_amp: np.ndarray | None = None
    ) -> np.ndarray:
        """Noise-free WFS image normalized to flat-WF unit total flux."""
        return self._propagate_unnorm(opd_um, pup_amp=pup_amp) / max(self.norm0, 1e-30)


def get_subaru_petals(pup_amp: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return (strict_petals [pup>0.5], full_petals [pup>0 via nearest petal]) ordered [E, N, W, S]."""
    pmask = pup_amp > 0.5
    lbl, ncomp = label(pmask)
    if ncomp != 4:
        raise RuntimeError(f"Expected 4 disconnected petals in pupil, got {ncomp}")
    yy, xx = np.indices(pmask.shape)
    mid = 0.5 * (pmask.shape[0] - 1.0)
    comps = []
    for k in range(1, 5):
        mk = lbl == k
        ang = math.atan2(float(yy[mk].mean()) - mid, float(xx[mk].mean()) - mid)
        if ang < -math.pi / 4.0:
            ang += 2.0 * math.pi
        comps.append((ang, k, mk))
    comps.sort(key=lambda x: x[0])
    strict = [mk for _, _, mk in comps]
    dists = np.stack([distance_transform_edt(~mk) for mk in strict], axis=0)
    nearest = np.argmin(dists, axis=0)
    any_pup = pup_amp > 0.0
    full = [(nearest == p) & any_pup for p in range(4)]
    return strict, full


def build_dm1_stencil(
    nwf: int,
    nact_x: int,
    nact_y: int,
    dm_diam: float,
    if_coupling: float,
    refl_scale: float = 2.0,
    use_bicubic: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Exact NumPy replica of cacaosim_dm_engine.c::dm_build_gather_stencil."""
    span = dm_diam * float(nwf)
    ctr = 0.5 * float(nwf - 1)
    px = span / float(nact_x - 1)
    py = span / float(nact_y - 1)
    x0 = ctr - 0.5 * float(nact_x - 1) * px
    y0 = ctr - 0.5 * float(nact_y - 1) * py

    ix = np.arange(nwf, dtype=np.float64)[None, :]
    jy = np.arange(nwf, dtype=np.float64)[:, None]
    fx = (ix - x0) / px
    fy = (jy - y0) / py
    ax0 = np.floor(fx).astype(np.int32) - 1
    ay0 = np.floor(fy).astype(np.int32) - 1

    st_idx = np.zeros((nwf, nwf, 16), dtype=np.int32)
    st_w = np.zeros((nwf, nwf, 16), dtype=np.float64)

    if use_bicubic:
        def _cr(d: np.ndarray) -> np.ndarray:
            t = np.abs(d)
            return np.where(
                t < 1.0,
                ((1.5 * t - 2.5) * t) * t + 1.0,
                np.where(t < 2.0, (((-0.5 * t + 2.5) * t) - 4.0) * t + 2.0, 0.0),
            )

        wy = [_cr(fy - (ay0 + d)) for d in range(4)]
        wx = [_cr(fx - (ax0 + d)) for d in range(4)]
        tap = 0
        for dy in range(4):
            ay = ay0 + dy
            for dx in range(4):
                ax = ax0 + dx
                valid = (ax >= 0) & (ax < nact_x) & (ay >= 0) & (ay < nact_y)
                st_idx[:, :, tap] = np.where(valid, ay * nact_x + ax, 0)
                st_w[:, :, tap] = np.where(valid, refl_scale * wy[dy] * wx[dx], 0.0)
                tap += 1
        return st_idx, st_w, x0, y0, px, py

    coupl = min(max(if_coupling, 0.005), 0.45)
    alpha = -math.log(coupl)

    # Unclipped 4x4 lattice sum for exact interior partition of unity
    lat_sum = np.zeros((nwf, nwf), dtype=np.float64)
    for dy in range(4):
        ry = fy - (ay0 + dy)
        for dx in range(4):
            rx = fx - (ax0 + dx)
            lat_sum += np.exp(-alpha * (rx * rx + ry * ry))
    w_scale = np.where(lat_sum > 1e-8, refl_scale / lat_sum, refl_scale)

    tap = 0
    for dy in range(4):
        ay = ay0 + dy
        for dx in range(4):
            ax = ax0 + dx
            valid = (ax >= 0) & (ax < nact_x) & (ay >= 0) & (ay < nact_y)
            rx = fx - ax
            ry = fy - ay
            w = np.where(valid, w_scale * np.exp(-alpha * (rx * rx + ry * ry)), 0.0)
            idx = np.where(valid, ay * nact_x + ax, 0)
            st_idx[:, :, tap] = idx
            st_w[:, :, tap] = w
            tap += 1
    return st_idx, st_w, x0, y0, px, py


def render_dm_opd(cmd_2d: np.ndarray, st_idx: np.ndarray, st_w: np.ndarray) -> np.ndarray:
    flat = cmd_2d.ravel()
    return np.sum(flat[st_idx] * st_w, axis=-1)


def solve_static_plate_dm(cmd_2d: np.ndarray, dm_sec: dict[str, str]) -> np.ndarray:
    """Solve exact static circular-rim plate equilibrium matching cacaosim_dm_step_static_plate.

    Solves `(w0^2 * I - cm^2 * L + beta^2 * L^2) w = w0^2 * cmd` via Conjugate Gradient
    when `[dm.ao3k]` uses `dyn_mode = plate` with `plate_drive = force`.
    """
    ny, nx = cmd_2d.shape
    f0 = bfloat(dm_sec, "f0_hz", 1000.0)
    pitch_m = bfloat(dm_sec, "act_pitch_mm", 1.5) * 1.0e-3
    wave_c = bfloat(dm_sec, "wave_c", 14.0)
    bend_beta = bfloat(dm_sec, "bend_beta", 0.0085)

    w02 = (2.0 * math.pi * f0) ** 2
    cm2 = (wave_c / pitch_m) ** 2
    beta2 = (bend_beta / (pitch_m * pitch_m)) ** 2

    yy, xx = np.indices((ny, nx), dtype=np.float64)
    r_rim = 0.5 * float(min(nx, ny)) + 0.5
    mask = ((xx - 0.5 * (nx - 1.0)) ** 2 + (yy - 0.5 * (ny - 1.0)) ** 2) <= (r_rim * r_rim)

    def lap(u: np.ndarray) -> np.ndarray:
        out = np.zeros_like(u)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            s = np.roll(np.roll(u, -dy, axis=0), -dx, axis=1)
            m_nb = np.roll(np.roll(mask, -dy, axis=0), -dx, axis=1)
            if dy == -1:
                m_nb[0, :] = False
            elif dy == 1:
                m_nb[-1, :] = False
            if dx == -1:
                m_nb[:, 0] = False
            elif dx == 1:
                m_nb[:, -1] = False
            out += np.where(m_nb, s - u, 0.0)
        return np.where(mask, out, 0.0)

    def apply_a(v: np.ndarray) -> np.ndarray:
        lv = lap(v)
        llv = lap(lv) if beta2 > 0.0 else 0.0
        return np.where(mask, w02 * v - cm2 * lv + beta2 * llv, 0.0)

    b = np.where(mask, w02 * cmd_2d, 0.0)
    w = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr_n = float(np.sum(r * r))
    if rr_n <= 1.0e-24:
        return w
    tol = 1.0e-12 * rr_n
    for _ in range(96):
        if rr_n <= tol:
            break
        ap_v = apply_a(p)
        pap = float(np.sum(p * ap_v))
        if pap <= 1.0e-30:
            break
        alpha = rr_n / pap
        w += alpha * p
        r -= alpha * ap_v
        rr_new = float(np.sum(r * r))
        p = r + (rr_new / rr_n) * p
        rr_n = rr_new
    return w


def is_force_plate_dm(dm_sec: dict[str, str] | None) -> bool:
    """Return True when `[dm.ao3k]` uses continuous force-driven plate PDE dynamics."""
    if dm_sec is None:
        return False
    dm_dyn = dm_sec.get("dyn_mode", "").strip().lower()
    dm_drv = dm_sec.get("plate_drive", "force").strip().lower()
    return (dm_dyn in ("plate", "3")) and (dm_drv in ("force", "1", ""))


def build_voronoi_dm_petal_modes(
    strict_petals: list[np.ndarray],
    nact_x: int,
    nact_y: int,
    x0: float,
    y0: float,
    px: float,
    py: float,
    p_eq_um: float,
    refl_scale: float = 2.0,
) -> np.ndarray:
    """Build zero-mean Voronoi DM1 petal modes (4, nact_y, nact_x) in [um surface].

    Mode p has +0.75 * (p_eq_um / refl_scale) on petal p actuators and
    -0.25 * (p_eq_um / refl_scale) on the other 3 petals so global mean piston == 0
    and step(p - others) == +p_eq_um OPD (cancels +1 lambda_J residual wrap).
    """
    nwf = strict_petals[0].shape[0]
    dists = np.stack([distance_transform_edt(~mk) for mk in strict_petals], axis=0)
    nearest_wf = np.argmin(dists, axis=0)  # (nwf, nwf)

    ay_g, ax_g = np.indices((nact_y, nact_x), dtype=np.float64)
    wx = np.clip(np.rint(x0 + ax_g * px).astype(np.int32), 0, nwf - 1)
    wy = np.clip(np.rint(y0 + ay_g * py).astype(np.int32), 0, nwf - 1)
    act_petal = nearest_wf[wy, wx]  # (nact_y, nact_x) in {0, 1, 2, 3}

    step_surf = p_eq_um / refl_scale
    modes = np.zeros((4, nact_y, nact_x), dtype=np.float64)
    for p in range(4):
        modes[p] = np.where(act_petal == p, +0.75 * step_surf, -0.25 * step_surf)
    return modes


def build_plate_optimal_dm_petal_modes(
    full_petals: list[np.ndarray],
    pup_amp: np.ndarray,
    st_idx: np.ndarray,
    st_w: np.ndarray,
    nact_x: int,
    nact_y: int,
    p_eq_um: float,
    dm_sec: dict[str, str],
    reg_lambda: float = 0.0010,
    n_iter: int = 80,
    pup_diam: float = 0.9375,
    edge_boost: float = 5.0,
    edge_width_px: float = 3.0,
) -> tuple[np.ndarray, float, float]:
    """Build 4 pupil-only edge-weighted plate-optimal DM1 petal modes (4, nact_y, nact_x) [um surface].

    For a force-driven continuous elastic plate DM (`dyn_mode=plate`, `plate_drive=force`),
    a flat Voronoi step smears across the spiders and pulls up the narrow inner V-spider
    wedges by hundreds of nm. Solving the weighted SPD normal equations over illuminated pupil
    pixels ONLY — with extra weight on inner-spider/central-obstruction edge pixels so
    multi-wave LWE steps stay inside the unmodulated PyWFS linear capture range — leaves
    obscured actuators free to smoothly pre-accentuate the step while keeping peak actuator
    stroke well below `max_stroke`:

        min_{u_p}  0.5 * mean_{pup}(w * (R(P(u_p)) - y_p)^2) + 0.5 * reg_lambda * mean(u_p^2)

    Returns (modes, median_1w_rms_nm, max_1w_peak_um).
    """
    pm = pup_amp > 0.5
    pm_flat = pm.ravel()
    n_pup = int(pm_flat.sum())
    idx_flat = st_idx.reshape(-1, st_idx.shape[-1])[pm_flat]
    w_flat = st_w.reshape(-1, st_w.shape[-1])[pm_flat]
    n_act = nact_y * nact_x

    # Upweight illuminated pixels adjacent to spiders & central obstruction (r < 0.94 R_pup)
    if edge_boost > 0.0 and edge_width_px > 0.0:
        nwf = int(pup_amp.shape[0])
        dist_edge = distance_transform_edt(pm)
        yy_w, xx_w = np.indices((nwf, nwf), dtype=np.float64)
        rr_w = np.hypot(xx_w - 0.5 * (nwf - 1.0), yy_w - 0.5 * (nwf - 1.0)) / (
            0.5 * float(nwf) * float(pup_diam)
        )
        w_pix = 1.0 + float(edge_boost) * np.exp(-(((dist_edge - 1.0) / float(edge_width_px)) ** 2)) * (
            rr_w < 0.94
        )
        wp = w_pix[pm]
        wp = wp / float(np.mean(wp))
    else:
        wp = np.ones(n_pup, dtype=np.float64)
    wp_sum = float(np.sum(wp))

    yy, xx = np.indices((nact_y, nact_x), dtype=np.float64)
    r_rim = 0.5 * float(min(nact_x, nact_y)) + 0.5
    dm_circ = ((xx - 0.5 * (nact_x - 1.0)) ** 2 + (yy - 0.5 * (nact_y - 1.0)) ** 2) <= (r_rim * r_rim)

    def render_pup(w_2d: np.ndarray) -> np.ndarray:
        return np.sum(w_2d.ravel()[idx_flat] * w_flat, axis=1)

    def render_pup_t(r_pup: np.ndarray) -> np.ndarray:
        out = np.zeros(n_act, dtype=np.float64)
        for k in range(idx_flat.shape[1]):
            np.add.at(out, idx_flat[:, k], r_pup * w_flat[:, k])
        return out.reshape(nact_y, nact_x)

    lam_act = float(reg_lambda) / float(n_act)

    def apply_h(u_2d: np.ndarray) -> np.ndarray:
        u_m = np.where(dm_circ, u_2d, 0.0)
        w_2d = solve_static_plate_dm(u_m, dm_sec)
        r = render_pup(w_2d)
        r = r - float(np.sum(wp * r) / wp_sum)
        g = solve_static_plate_dm(render_pup_t((wp * r) / float(n_pup)), dm_sec) + lam_act * u_m
        return np.where(dm_circ, g, 0.0)

    modes = np.zeros((4, nact_y, nact_x), dtype=np.float64)
    rms_list: list[float] = []
    for p in range(4):
        tgt = np.where(full_petals[p], +0.75 * p_eq_um, -0.25 * p_eq_um)
        y_t = tgt[pm] - float(np.sum(wp * tgt[pm]) / wp_sum)
        b_rhs = np.where(
            dm_circ,
            solve_static_plate_dm(render_pup_t((wp * y_t) / float(n_pup)), dm_sec),
            0.0,
        )
        b_norm2 = float(np.sum(b_rhs * b_rhs))
        u = np.zeros((nact_y, nact_x), dtype=np.float64)
        r_cg = b_rhs.copy()
        p_cg = r_cg.copy()
        rr = float(np.sum(r_cg * r_cg))
        tol = 1.0e-10 * max(b_norm2, 1.0e-30)
        for _ in range(max(int(n_iter), 1)):
            if rr <= tol:
                break
            ap_v = apply_h(p_cg)
            pap = float(np.sum(p_cg * ap_v))
            if pap <= 1.0e-30:
                break
            alpha = rr / pap
            u += alpha * p_cg
            r_cg -= alpha * ap_v
            rr_new = float(np.sum(r_cg * r_cg))
            p_cg = r_cg + (rr_new / rr) * p_cg
            rr = rr_new
        u = np.where(dm_circ, u - float(np.mean(u[dm_circ])), 0.0)
        modes[p] = u
        opd_p = render_pup(solve_static_plate_dm(u, dm_sec))
        res_p = opd_p - y_t
        res_p -= float(np.mean(res_p))
        rms_list.append(float(np.sqrt(np.mean(res_p * res_p)) * 1000.0))

    # Enforce exact zero-sum across the 4 modes (sum_p modes[p] == 0)
    modes -= np.mean(modes, axis=0, keepdims=True)
    modes = np.where(dm_circ[None, :, :], modes, 0.0)
    return modes, float(np.median(rms_list)), float(np.max(np.abs(modes)))


def build_dm_petal_projector(
    strict_petals: list[np.ndarray],
    nact_x: int,
    nact_y: int,
    dm_diam: float,
    step_scale_um: float,
    mode: str = "step",
) -> tuple[np.ndarray, float, int]:
    """Build (4, nact_y*nact_x) DM petal projector orthogonal to Piston/TT/Defocus/Astig45.

    Maps a flattened DM command [um surface] to 4 petal amplitudes [E, N, W, S] normalized
    by `step_scale_um`:
      - mode="step": differential step height `c_p - mean(other 3)` (+1.0 for single petal p
        at `step_scale_um`, -1/3 on others) — used for Stage-2 Vernier wrap detection.
      - mode="zm": exact zero-mean Voronoi mode coefficients `[c_E, c_N, c_W, c_S]` so
        `sum_p c_p * petal_dm_modes[p]` reconstructs the DM petal piston — used for Stage-1
        slow continuous LWE offload onto dm01disp07.
    """
    nwf = strict_petals[0].shape[0]
    span = dm_diam * float(nwf)
    ctr = 0.5 * float(nwf - 1)
    px = span / float(nact_x - 1)
    py = span / float(nact_y - 1)
    x0 = ctr - 0.5 * float(nact_x - 1) * px
    y0 = ctr - 0.5 * float(nact_y - 1) * py

    ay_g, ax_g = np.indices((nact_y, nact_x), dtype=np.float64)
    wx = np.clip(np.rint(x0 + ax_g * px).astype(np.int32), 0, nwf - 1)
    wy = np.clip(np.rint(y0 + ay_g * py).astype(np.int32), 0, nwf - 1)

    # Strictly interior island actuators (avoid spider/outer-rim DM edge smoothing)
    edge_margin_px = max(1.5, 0.45 * max(px, py))
    in_island = np.zeros((4, nact_y, nact_x), dtype=bool)
    for p in range(4):
        dist_out = distance_transform_edt(strict_petals[p])
        in_island[p] = dist_out[wy, wx] >= edge_margin_px
    valid = np.any(in_island, axis=0)
    idx = np.where(valid.ravel())[0]
    if idx.size < 16:
        for p in range(4):
            in_island[p] = strict_petals[p][wy, wx]
        valid = np.any(in_island, axis=0)
        idx = np.where(valid.ravel())[0]

    ac_x = 0.5 * float(nact_x - 1)
    ac_y = 0.5 * float(nact_y - 1)
    rad_x = max(0.5 * float(nact_x - 1), 1.0)
    rad_y = max(0.5 * float(nact_y - 1), 1.0)
    xn = (ax_g.ravel()[idx] - ac_x) / rad_x
    yn = (ay_g.ravel()[idx] - ac_y) / rad_y

    p_cols = np.column_stack([in_island[p].ravel()[idx].astype(np.float64) for p in range(4)])
    m_ew = p_cols[:, 0] - p_cols[:, 2]
    m_sn = p_cols[:, 3] - p_cols[:, 1]
    m_wf = (p_cols[:, 1] + p_cols[:, 3]) - (p_cols[:, 0] + p_cols[:, 2])
    a_mat = np.column_stack(
        [
            m_ew,
            m_sn,
            m_wf,
            np.ones_like(xn),
            xn,
            yn,
            2.0 * (xn * xn + yn * yn) - 1.0,
            2.0 * xn * yn,
        ]
    )
    sv = np.linalg.svd(a_mat, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-12))
    pinv_a = np.linalg.pinv(a_mat)
    t_zm = np.array(
        [
            [+1.0, 0.0, -1.0],
            [0.0, -1.0, +1.0],
            [-1.0, 0.0, -1.0],
            [0.0, +1.0, +1.0],
        ],
        dtype=np.float64,
    )
    gain_fac = (4.0 / 3.0) if mode == "step" else 1.0
    m_sub = (gain_fac / step_scale_um) * (t_zm @ pinv_a[:3, :])
    m_full = np.zeros((4, nact_y * nact_x), dtype=np.float64)
    m_full[:, idx] = m_sub
    return m_full, cond, int(idx.size)


def fit_bias_over_flux(ref_unit: np.ndarray, wfsref: np.ndarray, msk: np.ndarray) -> tuple[float, float]:
    """Fit beta = bias_eff / flux_e from acquireWFSim wfsref.fits against model ref_unit.

    In acquireWFSim: wfsref = (beta + ref_unit) * msk / sum((beta + ref_unit) * msk).
    On active mask pixels (msk > 0.5), wfsref = c0 * 1 + c1 * ref_unit => beta = c0 / c1.
    """
    act = msk > 0.5
    y = wfsref[act].astype(np.float64)
    x = ref_unit[act].astype(np.float64)
    a_mat = np.column_stack([np.ones_like(x), x])
    coef, _, _, _ = np.linalg.lstsq(a_mat, y, rcond=None)
    c0, c1 = float(coef[0]), float(coef[1])
    beta = max(c0 / c1, 0.0) if c1 > 1e-12 else 0.0
    model_ref = (beta + ref_unit) * msk
    model_ref /= max(float(np.sum(model_ref)), 1e-30)
    corr = float(np.corrcoef(model_ref[act], y)[0, 1])
    return beta, corr


def find_eq_lock(
    wfs: PolyPyWFSModel,
    petal_mask: np.ndarray,
    lam_guess: float,
    msk: np.ndarray,
    beta: float,
) -> float:
    """Bisect exact 1-wave equilibrium lock OPD where linear WFS1 petal signal == 0."""
    def norm_img(opd_um: np.ndarray) -> np.ndarray:
        raw = (beta + wfs.forward_unit(opd_um)) * msk
        return raw / max(float(np.sum(raw)), 1e-30)

    ref_n = norm_img(np.zeros_like(wfs.pup_amp))
    dp = 0.02
    tpl = norm_img(np.where(petal_mask, +dp, 0.0)) - norm_img(np.where(petal_mask, -dp, 0.0))
    tpl /= max(float(np.linalg.norm(tpl)), 1e-30)

    p_lo, p_hi = lam_guess - 0.08, lam_guess + 0.08
    f_lo = float(np.sum((norm_img(np.where(petal_mask, p_lo, 0.0)) - ref_n) * tpl))
    for _ in range(22):
        mid = 0.5 * (p_lo + p_hi)
        f_m = float(np.sum((norm_img(np.where(petal_mask, mid, 0.0)) - ref_n) * tpl))
        if f_m * f_lo <= 0.0:
            p_hi = mid
        else:
            p_lo, f_lo = mid, f_m
    return 0.5 * (p_lo + p_hi)


def _orthonormal_basis(vecs: list[np.ndarray], rtol: float = 1e-10) -> np.ndarray:
    """Return rank-safe orthonormal column basis Q (npix, r) for a list of 1D/2D arrays."""
    blocks = []
    for v in vecs:
        a = np.asarray(v, dtype=np.float64)
        if a.ndim == 1:
            blocks.append(a[None, :])
        elif a.ndim == 2 and a.shape[0] > 0:
            blocks.append(a)
    if not blocks:
        return np.zeros((0, 0), dtype=np.float64)
    mat = np.vstack(blocks)  # (m, npix)
    u, s, _ = np.linalg.svd(mat.T, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros((mat.shape[1], 0), dtype=np.float64)
    return u[:, s > (rtol * s[0])]


def _extend_orthonormal_basis(q_base: np.ndarray, extra_vecs: list[np.ndarray], rtol: float = 1e-10) -> np.ndarray:
    """Extend an existing orthonormal basis q_base (npix, r0) with extra rows via rank-safe SVD."""
    blocks = []
    for v in extra_vecs:
        a = np.asarray(v, dtype=np.float64)
        if a.ndim == 1:
            blocks.append(a[None, :])
        elif a.ndim == 2 and a.shape[0] > 0:
            blocks.append(a)
    if not blocks:
        return q_base
    rem = np.vstack(blocks).T  # (npix, k)
    if q_base.shape[1] > 0:
        rem = rem - q_base @ (q_base.T @ rem)
    u, s, _ = np.linalg.svd(rem, full_matrices=False)
    if s.size == 0 or s[0] <= rtol:
        return q_base
    q_add = u[:, s > (rtol * s[0])]
    if q_base.shape[1] == 0:
        return q_add
    return np.hstack([q_base, q_add])


def build_filter_matrix(
    wfs: PolyPyWFSModel,
    strict_petals: list[np.ndarray],
    full_petals: list[np.ndarray],
    dm_modes: np.ndarray,
    st_idx: np.ndarray,
    st_w: np.ndarray,
    p_eq_um: float,
    msk: np.ndarray,
    wfsref: np.ndarray,
    beta: float,
    cm_wfs: np.ndarray | None = None,
    cm_dm: np.ndarray | None = None,
    dm_sec: dict[str, str] | None = None,
    g_opt: float = 1.0,
) -> tuple[np.ndarray, dict[str, object]]:
    """Build (7, npix) matched filter matrix [ev_sn, ev_ew, ev_adj, sg_e, sg_n, sg_w, sg_s].

    Rejects:
      - Centrosymmetric 4-spider turbulence/Zernike halo + mask constant + wfsref flux scale
      - Localized spider-corner / spider-edge DM windup modes (inner cobs, outer rim, mid-spider)
      - Continuous-facesheet DM1 (Gaussian + ALPAO plate PDE) spider-bridge Even & Odd modes
      - Voronoi-vs-KL (`dm01disp06` vs `CMmodesDM`) spider-edge residual modes (when cm_dm provided)
      - Stage-1 linear AO mode subspace CMmodesWFS[:k_cm] (when provided)
    Scales output rows by `1 / g_opt` so a +1 lambda_J on-sky wrap maps to ~1.0 wave.
    """
    pup_pos = wfs.pup_amp > 0.0
    nwf = wfs.pup_amp.shape[0]

    def sig(opd_um: np.ndarray) -> np.ndarray:
        raw = (beta + wfs.forward_unit(opd_um)) * msk
        return raw / max(float(np.sum(raw)), 1e-30)

    ref_n = sig(np.zeros_like(wfs.pup_amp))

    def dsig(opd_um: np.ndarray) -> np.ndarray:
        return (sig(opd_um) - ref_n) * msk

    # 1. Sharp-step +p_eq and -p_eq templates for all 4 single petals [E, N, W, S]
    ev_p = []
    od_p = []
    lin_p = []
    for p in range(4):
        opd_p = np.where(full_petals[p], +p_eq_um, 0.0)
        ip = dsig(+opd_p)
        im = dsig(-opd_p)
        ev_p.append(0.5 * (ip + im))
        od_p.append(0.5 * (ip - im))
        lp = dsig(np.where(full_petals[p], +0.02, 0.0)) - dsig(np.where(full_petals[p], -0.02, 0.0))
        lin_p.append(lp)

    # 2. Adjacent-pair even templates: (S+E) and (S+W)
    def ev_pair(pa: int, pb: int) -> np.ndarray:
        opd_ab = np.where(full_petals[pa] | full_petals[pb], +p_eq_um, 0.0)
        return 0.5 * (dsig(+opd_ab) + dsig(-opd_ab))

    ev_se = ev_pair(3, 0)
    ev_sw = ev_pair(3, 2)

    # 3. Continuous-facesheet DM1 spider-edge + localized spider-corner windup nuisance modes
    yy_w, xx_w = np.mgrid[:nwf, :nwf] - 0.5 * (nwf - 1.0)
    rr_w = np.hypot(xx_w, yy_w)
    pm = wfs.pup_amp > 0.5
    r_in = float(rr_w[pm].min())
    r_out = float(rr_w[pm].max())
    sp_gap = (~pm) & (rr_w > r_in + 4.0) & (rr_w < r_out - 4.0)
    dist_to_sp = distance_transform_edt(~sp_gap)
    near_sp = (dist_to_sp <= 10.0) & pup_pos

    # Localized spider-corner / spider-strip modes (inner cobs corner, outer rim corner, mid-spider)
    # Plus individual 8 inner spider-root and 8 outer spider-tip corners up to 2*lambda_J
    # (0.6..2.4 um) to reject localized unmodulated-PyWFS actuator windup at both spider ends.
    r_inner_cut = r_in + 0.30 * (r_out - r_in)
    r_outer_cut = r_out - 0.22 * (r_out - r_in)
    cn_ev_list = []
    cn_od_list = []
    cn_hi_ev_list = []
    cn_hi_od_list = []
    cn_out_ev_list = []
    cn_out_od_list = []
    for p in range(4):
        for ri, rmask in enumerate(
            (
                rr_w < r_inner_cut,
                rr_w > r_outer_cut,
                (rr_w >= r_inner_cut) & (rr_w <= r_outer_cut),
            )
        ):
            patch = (full_petals[p] & near_sp & rmask).astype(np.float64) * np.exp(-dist_to_sp / 4.0)
            pmax = float(patch.max())
            if pmax > 0.0:
                patch /= pmax
                for amp in (0.15, 0.60):
                    ip = dsig(+amp * patch)
                    im = dsig(-amp * patch)
                    cn_ev_list.append((0.5 * (ip + im)).ravel())
                    cn_od_list.append((0.5 * (ip - im)).ravel())
                if ri in (0, 1):
                    halves = (xx_w >= 0.0, xx_w < 0.0) if p in (1, 3) else (yy_w >= 0.0, yy_w < 0.0)
                    ev_dst = cn_hi_ev_list if ri == 0 else cn_out_ev_list
                    od_dst = cn_hi_od_list if ri == 0 else cn_out_od_list
                    for hmask in halves:
                        hp = patch * hmask
                        hpmax = float(hp.max())
                        if hpmax > 0.0:
                            hp /= hpmax
                            for amp in (0.60, 1.20, 1.80, 2.40):
                                ip = dsig(+amp * hp)
                                im = dsig(-amp * hp)
                                ev_dst.append((0.5 * (ip + im)).ravel())
                                od_dst.append((0.5 * (ip - im)).ravel())

    u_cne, s_cne, _ = np.linalg.svd(np.array(cn_ev_list).T, full_matrices=False)
    u_cno, s_cno, _ = np.linalg.svd(np.array(cn_od_list).T, full_matrices=False)
    k_cne_ev = min(16, int(np.sum(s_cne > 1e-8 * s_cne[0])))
    k_cno_ev = min(16, int(np.sum(s_cno > 1e-8 * s_cno[0])))
    k_cne_od = min(8, int(np.sum(s_cne > 1e-8 * s_cne[0])))
    k_cno_od = min(8, int(np.sum(s_cno > 1e-8 * s_cno[0])))

    u_h8e, s_h8e, _ = np.linalg.svd(np.array(cn_hi_ev_list).T, full_matrices=False)
    u_h8o, s_h8o, _ = np.linalg.svd(np.array(cn_hi_od_list).T, full_matrices=False)
    k_h8e = min(12, int(np.sum(s_h8e > 1e-8 * s_h8e[0])))
    k_h8o = min(12, int(np.sum(s_h8o > 1e-8 * s_h8o[0])))

    u_o8e, s_o8e, _ = np.linalg.svd(np.array(cn_out_ev_list).T, full_matrices=False)
    u_o8o, s_o8o, _ = np.linalg.svd(np.array(cn_out_od_list).T, full_matrices=False)
    k_o8e = min(12, int(np.sum(s_o8e > 1e-8 * s_o8e[0])))
    k_o8o = min(12, int(np.sum(s_o8o > 1e-8 * s_o8o[0])))

    # Continuous-facesheet DM1 spider-bridge residual modes (Gaussian + ALPAO static plate PDE)
    # When AO3k tracks large incoming thermal petaling on a continuous facesheet, the island
    # interiors remain phased but the DM creates a steep spider-edge ramp whose Even & Odd WFS
    # imprints otherwise leak strongly into ev_ew / ev_sn. Project out both Even and Odd parts.
    is_plate = is_force_plate_dm(dm_sec)

    bridge_specs = []
    for p in range(4):
        opd_sharp = np.where(full_petals[p], +0.75 * p_eq_um, -0.25 * p_eq_um)
        if is_plate and dm_sec is not None:
            opd_dm_p = render_dm_opd(solve_static_plate_dm(dm_modes[p], dm_sec), st_idx, st_w)
            bridge_specs.append((opd_dm_p - opd_sharp) * pup_pos)
        else:
            opd_dm_g = render_dm_opd(dm_modes[p], st_idx, st_w)
            bridge_specs.append((opd_dm_g - opd_sharp) * pup_pos)
    for pa, pb in ((0, 2), (3, 1)):
        cmd_ab = dm_modes[pa] - dm_modes[pb]
        opd_sharp_ab = np.where(full_petals[pa], +p_eq_um, np.where(full_petals[pb], -p_eq_um, 0.0))
        if is_plate and dm_sec is not None:
            opd_dm_ab = render_dm_opd(solve_static_plate_dm(cmd_ab, dm_sec), st_idx, st_w)
        else:
            opd_dm_ab = render_dm_opd(cmd_ab, st_idx, st_w)
        bridge_specs.append((opd_dm_ab - opd_sharp_ab) * pup_pos)

    br_ev_list = []
    br_od_list = []
    for opd_edge in bridge_specs:
        for sc in (0.25, 0.75, 1.50, 2.25):
            ip = dsig(+sc * opd_edge)
            im = dsig(-sc * opd_edge)
            br_ev_list.append((0.5 * (ip + im)).ravel())
            br_od_list.append((0.5 * (ip - im)).ravel())
    u_be, s_be, _ = np.linalg.svd(np.array(br_ev_list).T, full_matrices=False)
    u_bo, s_bo, _ = np.linalg.svd(np.array(br_od_list).T, full_matrices=False)
    k_be = min(12, int(np.sum(s_be > 1e-8 * s_be[0])))
    k_bo_ev = min(12, int(np.sum(s_bo > 1e-8 * s_bo[0])))
    k_bo_od = min(12, int(np.sum(s_bo > 1e-8 * s_bo[0])))

    # Voronoi-vs-KL (`dm01disp06` vs `CMmodesDM`) spider-edge residual modes.
    # When AO3k tracks sharp thermal petaling with smooth KL modes, or after petal-1
    # unwraps a petal on dm01disp06 (+1w Voronoi) against -1w KL in aol1_dmC, a ~12 nm
    # RMS (Voronoi - KL) spider-edge residual remains that otherwise leaks strongly into
    # sg_e/n/w/s and ev_ew/sn. Project out the top 12 Even + 12 Odd modes up to 2.0 lambda_J.
    k_vke = 0
    k_vko = 0
    u_vke = np.zeros((msk.size, 0), dtype=np.float64)
    u_vko = np.zeros((msk.size, 0), dtype=np.float64)
    if cm_dm is not None and cm_dm.ndim == 3 and cm_dm.shape[0] > 0:
        b_dm = cm_dm.reshape(cm_dm.shape[0], -1).astype(np.float64)
        _, s_dm, vt_dm = np.linalg.svd(b_dm, full_matrices=False)
        q_dm = vt_dm[s_dm > (1e-6 * max(float(s_dm[0]), 1e-30))]
        nact_y, nact_x = dm_modes.shape[1], dm_modes.shape[2]
        vk_specs = []
        for p in range(4):
            opd_sharp = np.where(full_petals[p], +0.75 * p_eq_um, -0.25 * p_eq_um)
            v = dm_modes[p].ravel()
            v_kl = ((v @ q_dm.T) @ q_dm).reshape(nact_y, nact_x)
            v_vk = dm_modes[p] - v_kl
            if is_plate and dm_sec is not None:
                vk_specs.append(render_dm_opd(solve_static_plate_dm(v_vk, dm_sec), st_idx, st_w) * pup_pos)
                vk_specs.append(
                    (render_dm_opd(solve_static_plate_dm(v_kl, dm_sec), st_idx, st_w) - opd_sharp) * pup_pos
                )
            else:
                vk_specs.append(render_dm_opd(v_vk, st_idx, st_w) * pup_pos)
                vk_specs.append((render_dm_opd(v_kl, st_idx, st_w) - opd_sharp) * pup_pos)
        vk_ev_list = []
        vk_od_list = []
        for opd_edge in vk_specs:
            for sc in (0.5, 1.2, 2.0):
                ip = dsig(+sc * opd_edge)
                im = dsig(-sc * opd_edge)
                vk_ev_list.append((0.5 * (ip + im)).ravel())
                vk_od_list.append((0.5 * (ip - im)).ravel())
        u_vke, s_vke, _ = np.linalg.svd(np.array(vk_ev_list).T, full_matrices=False)
        u_vko, s_vko, _ = np.linalg.svd(np.array(vk_od_list).T, full_matrices=False)
        k_vke = min(12, int(np.sum(s_vke > 1e-8 * s_vke[0])))
        k_vko = min(12, int(np.sum(s_vko > 1e-8 * s_vko[0])))

    # Optional Stage-1 linear AO mode subspace CMmodesWFS[:k_cm] (rank-safe SVD)
    k_cm_od = 0
    q_cm_od = np.zeros((msk.size, 0), dtype=np.float64)
    if cm_wfs is not None and cm_wfs.ndim == 3 and cm_wfs.shape[0] > 0:
        n_cm = int(cm_wfs.shape[0])
        k_cm_od = min(768, max(64, int(0.60 * n_cm)))
        k_cm_od = min(k_cm_od, n_cm)
        cm_sub = cm_wfs[:k_cm_od].reshape(k_cm_od, -1).astype(np.float64) * msk.ravel()[None, :]
        # Gram-matrix eigendecomposition is ~5x faster than full (25600 x 768) SVD!
        gram = cm_sub @ cm_sub.T  # (k_cm, k_cm)
        evals, evecs = np.linalg.eigh(gram)
        keep_g = evals > (1e-10 * max(float(evals.max()), 1e-30))
        q_cm_od = (cm_sub.T @ evecs[:, keep_g]) / np.sqrt(evals[keep_g])[None, :]

    # Chromatic dispersion elongation (ADC/plate Y & X chromatic tilt streaks across J-band)
    # and static low-order plate/NCPA aberrations (Z4 defocus, Z5/Z6 astig, Z11 spherical).
    # Without these in qn_ev, 2.5 mas J-band dispersion along Y biases ev_sn by ~-0.30 lambda.
    xn_w = xx_w / max(r_out, 1.0)
    yn_w = yy_w / max(r_out, 1.0)
    r2_w = xn_w * xn_w + yn_w * yn_w
    dlam_rel = (wfs.lams - wfs.lam0) / max(wfs.lam0, 1e-6)
    ch_ev_list = []
    ch_od_list = []
    for axis_map in (yn_w, xn_w):
        for amp_um in (0.04, 0.12, 0.28):
            opd_3d = (amp_um * dlam_rel[:, None, None]) * (axis_map * pup_pos)[None, :, :]
            ip = dsig(+opd_3d)
            im = dsig(-opd_3d)
            ch_ev_list.append((0.5 * (ip + im)).ravel())
            ch_od_list.append((0.5 * (ip - im)).ravel())
    for z_map in (
        2.0 * r2_w - 1.0,
        xn_w * xn_w - yn_w * yn_w,
        2.0 * xn_w * yn_w,
        6.0 * r2_w * r2_w - 6.0 * r2_w + 1.0,
    ):
        zm = z_map * pup_pos
        z_rms = float(np.std(zm[pm]))
        if z_rms > 1e-12:
            zm /= z_rms
            for amp_um in (0.025, 0.060):
                ip = dsig(+amp_um * zm)
                im = dsig(-amp_um * zm)
                ch_ev_list.append((0.5 * (ip + im)).ravel())
                ch_od_list.append((0.5 * (ip - im)).ravel())
    u_che, s_che, _ = np.linalg.svd(np.array(ch_ev_list).T, full_matrices=False)
    u_cho, s_cho, _ = np.linalg.svd(np.array(ch_od_list).T, full_matrices=False)
    k_che = min(10, int(np.sum(s_che > 1e-6 * s_che[0])))
    k_cho = min(8, int(np.sum(s_cho > 1e-6 * s_cho[0])))

    # Atmospheric Fresnel/Rytov scintillation pupil-amplitude nuisance modes:
    # 4 petal-level amplitude steps + low-order pupil polynomials (radial orders 1..4).
    # Without these in qn_ev/qn_od, a +5% single-petal amplitude perturbation with zero phase
    # couples ~-1.1 waves into ev_sn and ~-1.7 waves into sg_s.
    zero_opd = np.zeros_like(wfs.pup_amp)
    amp_eps = 0.02
    amp_maps = [full_petals[p].astype(np.float64) for p in range(4)]
    for deg in range(1, 5):
        for j in range(deg + 1):
            amp_maps.append((xn_w ** (deg - j)) * (yn_w ** j) * pup_pos)
    amp_resps = []
    for a_map in amp_maps:
        rp_raw = (beta + wfs.forward_unit(zero_opd, pup_amp=wfs.pup_amp * (1.0 + amp_eps * a_map))) * msk
        rm_raw = (beta + wfs.forward_unit(zero_opd, pup_amp=wfs.pup_amp * (1.0 - amp_eps * a_map))) * msk
        rp_n = rp_raw / max(float(np.sum(rp_raw)), 1e-30)
        rm_n = rm_raw / max(float(np.sum(rm_raw)), 1e-30)
        amp_resps.append(((0.5 * (rp_n - rm_n) / amp_eps) * msk).ravel())
    u_amp, s_amp, _ = np.linalg.svd(np.array(amp_resps).T, full_matrices=False)
    k_amp = min(18, int(np.sum(s_amp > 1e-4 * s_amp[0])))

    # 4. Symmetry-clean 3-row Even matrix [ev_sn, ev_ew, ev_adj]
    t_sn = ev_p[3] - ev_p[1]
    t_ew = ev_p[0] - ev_p[2]
    t_adj = ev_se - ev_sw
    b_ev = np.stack([t_sn.ravel(), t_ew.ravel(), t_adj.ravel()], axis=0)  # (3, npix)

    qn_ev = _orthonormal_basis(
        [
            (ev_p[3] + ev_p[1]).ravel(),
            (ev_p[0] + ev_p[2]).ravel(),
            (ev_se + ev_sw).ravel(),
            np.array(lin_p).reshape(4, -1),
            np.array(od_p).reshape(4, -1),
            u_cne[:, :k_cne_ev].T,
            u_cno[:, :k_cno_ev].T,
            u_h8e[:, :k_h8e].T,
            u_h8o[:, :k_h8o].T,
            u_o8e[:, :k_o8e].T,
            u_o8o[:, :k_o8o].T,
            u_be[:, :k_be].T,
            u_bo[:, :k_bo_ev].T,
            u_vke[:, :k_vke].T,
            u_vko[:, :k_vko].T,
            u_che[:, :k_che].T,
            u_cho[:, :k_cho].T,
            u_amp[:, :k_amp].T,
            msk.ravel(),
            (wfsref * msk).ravel(),
        ]
    )
    b_ev_clean = b_ev - (b_ev @ qn_ev) @ qn_ev.T
    w_ev = np.linalg.pinv(b_ev_clean.T)  # (3, npix)
    w_ev[0] /= max(float(w_ev[0] @ ev_p[3].ravel()), 1e-30)
    w_ev[1] /= max(float(w_ev[1] @ ev_p[0].ravel()), 1e-30)
    w_ev[2] /= max(float(w_ev[2] @ ev_se.ravel()), 1e-30)

    # 5. Edge-free, AO-mode-orthogonal Odd Sign matrix (4 rows: E, N, W, S)
    qn_od = _extend_orthonormal_basis(
        q_cm_od,
        [
            np.array(ev_p).reshape(4, -1),
            ev_se.ravel(),
            ev_sw.ravel(),
            np.array(lin_p).reshape(4, -1),
            u_be[:, :k_be].T,
            u_bo[:, :k_bo_od].T,
            u_cne[:, :k_cne_od].T,
            u_cno[:, :k_cno_od].T,
            u_h8e[:, :k_h8e].T,
            u_h8o[:, :k_h8o].T,
            u_o8e[:, :k_o8e].T,
            u_o8o[:, :k_o8o].T,
            u_vke[:, :k_vke].T,
            u_vko[:, :k_vko].T,
            u_che[:, :k_che].T,
            u_cho[:, :k_cho].T,
            u_amp[:, :k_amp].T,
            msk.ravel(),
            (wfsref * msk).ravel(),
        ],
    )

    w_od = np.zeros((4, msk.size), dtype=np.float64)
    od_clean_norms = []
    for p in range(4):
        v = od_p[p].ravel()
        v_clean = v - qn_od @ (qn_od.T @ v)
        nrm = float(np.linalg.norm(v_clean))
        od_clean_norms.append(nrm)
        if nrm > 1e-12:
            w_od[p] = v_clean / (nrm * nrm)  # exact unit gain: dot(od_p[p], w_od[p]) == +1.0
        else:
            w_od[p] = 0.0

    # Stack full (7, npix) matrix and apply on-sky optical-gain normalization (1 / g_opt)
    g_opt_eff = min(max(float(g_opt), 0.25), 2.0)
    w_mat = np.vstack([w_ev, w_od]) / g_opt_eff  # (7, npix)

    resp_sharp = {}
    resp_dm1 = {}
    pnames = ["E", "N", "W", "S"]
    for p, pn in enumerate(pnames):
        d_sh = dsig(np.where(full_petals[p], +p_eq_um, 0.0)).ravel()
        resp_sharp[f"{pn}+1w"] = [round(float(x), 4) for x in (w_mat @ d_sh)]
        dm_surf_p = solve_static_plate_dm(dm_modes[p], dm_sec) if (is_plate and dm_sec is not None) else dm_modes[p]
        d_dm = dsig(render_dm_opd(dm_surf_p, st_idx, st_w)).ravel()
        resp_dm1[f"{pn}+1w_dm"] = [round(float(x), 4) for x in (w_mat @ d_dm)]
    d_se = dsig(np.where(full_petals[3] | full_petals[0], +p_eq_um, 0.0)).ravel()
    resp_sharp["S+E+1w"] = [round(float(x), 4) for x in (w_mat @ d_se)]
    d_sw = dsig(np.where(full_petals[3] | full_petals[2], +p_eq_um, 0.0)).ravel()
    resp_sharp["S+W+1w"] = [round(float(x), 4) for x in (w_mat @ d_sw)]
    d_s2 = dsig(np.where(full_petals[3], +2.0 * p_eq_um, 0.0)).ravel()
    resp_sharp["S+2w"] = [round(float(x), 4) for x in (w_mat @ d_s2)]

    diag = {
        "od_clean_norms": [float(f"{x:.4e}") for x in od_clean_norms],
        "ev_row_norms": [float(f"{np.linalg.norm(w_mat[i]):.3e}") for i in range(3)],
        "od_row_norms": [float(f"{np.linalg.norm(w_mat[3 + i]):.3e}") for i in range(4)],
        "cm_wfs_proj_modes": k_cm_od,
        "bridge_plate_pde": bool(is_plate),
        "bridge_ev_rank": k_be,
        "bridge_od_ev_rank": k_bo_ev,
        "bridge_od_od_rank": k_bo_od,
        "inner_corner_hi_rank": [k_h8e, k_h8o],
        "outer_corner_hi_rank": [k_o8e, k_o8o],
        "amp_scint_rank": k_amp,
        "voronoi_kl_rank": [k_vke, k_vko],
        "chrom_disp_z_rank": [k_che, k_cho],
        "g_opt_scale": round(g_opt_eff, 4),
        "nuis_ev_rank": int(qn_ev.shape[1]),
        "nuis_od_rank": int(qn_od.shape[1]),
        "response_sharp": resp_sharp,
        "response_dm1": resp_dm1,
    }
    return w_mat, diag


def self_test_telemetry(tlm_dir: Path, w_mat: np.ndarray, wfsref: np.ndarray, msk: np.ndarray, dark_adu: float) -> None:
    """Replay saved csim_wfs_nir telemetry exactly as acquireWFSim produces aol1_imWFS2."""
    files = sorted(glob.glob(str(tlm_dir / "csim_wfs_nir_[0-9][0-9]:*.fits")))
    if not files:
        print(f"[calib_petal_ctrl] No csim_wfs_nir_*.fits found in {tlm_dir}")
        return
    msk_f = msk.ravel()
    ref_f = (wfsref * msk).ravel()
    ref_f /= max(float(np.sum(ref_f)), 1e-30)

    chunks = []
    for fp in files:
        with fits.open(fp, memmap=True) as hdul:
            cube = np.asarray(hdul[0].data, dtype=np.float64)
            a = cube.reshape(cube.shape[0], -1)
            if dark_adu > 0.0:
                a = np.maximum(a - dark_adu, 0.0)
            a = a * msk_f[None, :]
            a /= np.maximum(a.sum(axis=1, keepdims=True), 1e-12)
            imwfs2 = a - ref_f[None, :]
            chunks.append(imwfs2 @ w_mat.T)
    ts = np.vstack(chunks)
    ss = ts[min(500, len(ts) // 5) :]
    names = ["ev_sn", "ev_ew", "ev_adj", "sg_e", "sg_n", "sg_w", "sg_s"]
    print(f"[calib_petal_ctrl] Live acquireWFSim replay (N={len(ts)}, dark_adu={dark_adu:.1f}):")
    for i, nm in enumerate(names):
        m = float(ss[:, i].mean())
        nb = len(ss) // 1000
        if nb >= 2:
            b1 = ss[: nb * 1000, i].reshape(nb, 1000).mean(axis=1)
            s1 = float(b1.std(ddof=1))
            snr1 = m / s1 if s1 > 1e-12 else 0.0
            print(f"  {nm:6s}: mean={m:+.3f} | 1s block std={s1:.3f} (SNR_1s={snr1:+.2f} sigma)")
        else:
            print(f"  {nm:6s}: mean={m:+.3f}")


def main() -> None:
    t0 = time.monotonic()
    ap = argparse.ArgumentParser(description="Calibrate Stage-1 passive petal unwrap controller")
    ap.add_argument("--bench", required=True, type=Path, help="Active cacaosim .bench file")
    ap.add_argument("--pup", required=True, type=Path, help="Pupil amplitude FITS (csim_pup.fits)")
    ap.add_argument("--wfsref", required=True, type=Path, help="Stage-1 wfsref.fits")
    ap.add_argument("--wfsmask", required=True, type=Path, help="Stage-1 wfsmask.fits")
    ap.add_argument("--cm-wfs", type=Path, default=None, help="Optional Stage-1 CMmodesWFS.fits for AO-mode orthogonalization")
    ap.add_argument("--cm-dm", type=Path, default=None, help="Optional Stage-1 CMmodesDM.fits for Voronoi-vs-KL bridge projection")
    ap.add_argument("--gopt", type=float, default=1.0, help="Expected on-sky PyWFS optical gain g_opt (scales M by 1/g_opt)")
    ap.add_argument("--wfs2-mask", type=Path, default=None, help="Optional Stage-2 Vis PyWFS wfsmask.fits for direct WFS2 Vernier")
    ap.add_argument("--wfs2-ref", type=Path, default=None, help="Optional Stage-2 Vis PyWFS wfsref.fits for direct WFS2 Vernier")
    ap.add_argument("--wfs2-bias", type=Path, default=None, help="Optional Stage-2 wfsbias_in.fits to orthogonalize WFS2 Vernier against")
    ap.add_argument("--wfs2-zresp", type=Path, default=None, help="Optional Stage-2 zrespC.fits for empirical DM2/LLOWFS Vernier orthogonalization")
    ap.add_argument("--wfs2-dm3", type=Path, default=None, help="Optional Stage-3 LLOWFS CMmodesDM.fits to null Stage-3 ZPO leakage from WFS2 Vernier")
    ap.add_argument("--wfs2-dm2", type=Path, default=None, help="Optional Stage-2 CMmodesDM.fits (petal-nulled) to null low-order AO residual from WFS2 Vernier")
    ap.add_argument("--wfs2-dm2-modes", type=int, default=32, help="Number of leading Stage-2 DM modes to orthogonalize WFS2 Vernier against (default: 32)")
    ap.add_argument("--gopt2", type=float, default=0.70, help="Expected Stage-2 Vis PyWFS optical gain for WFS2 Vernier scaling")
    ap.add_argument("--plate-petal-reg", type=float, default=0.0010, help="Tikhonov reg for pupil-only edge-weighted plate-optimal DM1 petal modes (0=flat Voronoi)")
    ap.add_argument(
        "--opd-preshaped",
        action="store_true",
        help="Stage-1 DM is statically OPD-preshaped (S_STAT): output optical surface petal modes",
    )
    ap.add_argument("--outdir", required=True, type=Path, help="Output directory")
    ap.add_argument("--test-tlm", type=Path, default=None, help="Optional telemetry dir to replay")
    ap.add_argument("--test-dark-adu", type=float, default=0.0, help="Dark ADU subtracted in acquireWFSim during replay")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    bench = parse_bench(args.bench)
    b_sec = bench.get("bench", {})
    dm_sec = bench.get("dm.ao3k", {})
    wfs_sec = bench.get("pyrwfs.wfs_nir", {})

    pup_amp = np.asarray(fits.getdata(args.pup), dtype=np.float64)
    wfsref = np.asarray(fits.getdata(args.wfsref), dtype=np.float64)
    wfsmask = np.asarray(fits.getdata(args.wfsmask), dtype=np.float64)

    nwf = int(pup_amp.shape[0])
    ncam = bint(wfs_sec, "ncam", int(wfsref.shape[0]))
    lam0 = bfloat(wfs_sec, "lambda_um", 1.22)
    chrom_sep = bfloat(wfs_sec, "chrom_sep", 0.0)
    mod_rad = bfloat(wfs_sec, "mod_rad", 0.0)
    mod_npts = bint(wfs_sec, "mod_npts", 16 if mod_rad > 0.0 else 1)
    pup_sep = bfloat(wfs_sec, "pup_sep", 0.5)
    fstop_frac = bfloat(wfs_sec, "fstop_frac", 0.45)
    roof_ld = bfloat(wfs_sec, "roof_ld", 0.0)
    pup_diam = bfloat(b_sec, "pup_diam", 0.9375)

    nact_x = bint(dm_sec, "nact_x", 64)
    nact_y = bint(dm_sec, "nact_y", 64)
    dm_diam = bfloat(dm_sec, "dm_diam", 0.984375)
    if_coupling = bfloat(dm_sec, "if_coupling", 0.08)
    refl_scale = bfloat(dm_sec, "refl_scale", 2.0)

    chan_lams, chan_wts, eff_lam, flux_e = compute_wfs1_spectrum(bench)
    strict_petals, full_petals = get_subaru_petals(pup_amp)

    wfs = PolyPyWFSModel(
        pup_amp=pup_amp,
        ncam=ncam,
        lam0_um=lam0,
        chan_lam_um=chan_lams,
        chan_weight=chan_wts,
        pup_diam=pup_diam,
        pup_sep=pup_sep,
        fstop_frac=fstop_frac,
        chrom_sep=chrom_sep,
        mod_rad_ld=mod_rad,
        mod_npts=mod_npts,
        roof_ld=roof_ld,
    )

    beta, ref_corr = fit_bias_over_flux(wfs.ref_unit, wfsref, wfsmask)
    p_eq_um = find_eq_lock(wfs, full_petals[3], eff_lam, wfsmask, beta)

    is_plate_hw = is_force_plate_dm(dm_sec)
    st_idx, st_w, x0, y0, px, py = build_dm1_stencil(
        nwf, nact_x, nact_y, dm_diam, if_coupling, refl_scale, use_bicubic=is_plate_hw
    )
    dm_petal_mode = "voronoi"
    plate_1w_rms_nm = 0.0
    plate_1w_peak_um = 0.0
    if is_plate_hw and args.plate_petal_reg > 0.0:
        u_opt, plate_1w_rms_nm, plate_1w_peak_um = build_plate_optimal_dm_petal_modes(
            full_petals,
            pup_amp,
            st_idx,
            st_w,
            nact_x,
            nact_y,
            p_eq_um,
            dm_sec,
            reg_lambda=args.plate_petal_reg,
            pup_diam=pup_diam,
        )
        if args.opd_preshaped:
            # Map minimum-force plate solution into optical-surface OPD space for S_STAT preshaper:
            # S_STAT * dm_modes = u_opt (keeps force <= ~2.5 um/wave while dm01disp stays pure OPD!)
            dm_modes = np.stack(
                [solve_static_plate_dm(u_opt[p], dm_sec) for p in range(4)], axis=0
            )
            dm_modes -= np.mean(dm_modes, axis=0, keepdims=True)
            dm_petal_mode = "opd_preshaped"
            plate_1w_peak_um = float(np.max(np.abs(dm_modes)))
        else:
            dm_modes = u_opt
            dm_petal_mode = "plate_opt"
    else:
        dm_modes = build_voronoi_dm_petal_modes(strict_petals, nact_x, nact_y, x0, y0, px, py, p_eq_um, refl_scale)
        plate_1w_peak_um = float(np.max(np.abs(dm_modes)))

    cm_wfs = None
    if args.cm_wfs is not None and args.cm_wfs.exists():
        cm_wfs = np.asarray(fits.getdata(args.cm_wfs), dtype=np.float64)

    cm_dm_path = args.cm_dm
    if cm_dm_path is None and args.cm_wfs is not None:
        cand_dm = args.cm_wfs.parent / "CMmodesDM.fits"
        if cand_dm.exists():
            cm_dm_path = cand_dm
    cm_dm = None
    if cm_dm_path is not None and cm_dm_path.exists():
        cm_dm = np.asarray(fits.getdata(cm_dm_path), dtype=np.float64)

    w_mat, diag = build_filter_matrix(
        wfs,
        strict_petals,
        full_petals,
        dm_modes,
        st_idx,
        st_w,
        p_eq_um,
        wfsmask,
        wfsref,
        beta,
        cm_wfs=cm_wfs,
        cm_dm=cm_dm,
        dm_sec=(None if args.opd_preshaped else dm_sec),
        g_opt=args.gopt,
    )

    # Build Stage-2 Visible Vernier projector (direct WFS2 odd filter when Stage-2 WFS mask/ref
    # are supplied, or legacy DM2 projector fallback) & Stage-1 continuous LWE offload projector.
    dm2_sec = bench.get("dm.scexao", {})
    wfs2_sec = bench.get("pyrwfs.wfs_vis", {})
    nact2_x = bint(dm2_sec, "nact_x", 50)
    nact2_y = bint(dm2_sec, "nact_y", 50)
    dm2_diam = bfloat(dm2_sec, "dm_diam", 0.9986413)
    refl2 = bfloat(dm2_sec, "refl_scale", 2.0)
    lam_vis = bfloat(wfs2_sec, "lambda_um", 0.75)
    v2_opd_um = p_eq_um - round(p_eq_um / lam_vis) * lam_vis
    v2_surf_um = v2_opd_um / refl2  # e.g. -0.1473 um surface on DM2 for +1 lambda_J residual wrap
    v2_source = "dm2"
    v2_ref_corr = 0.0
    if args.wfs2_mask is not None and args.wfs2_ref is not None and args.wfs2_mask.is_file() and args.wfs2_ref.is_file():
        wmask2 = np.asarray(fits.getdata(args.wfs2_mask), dtype=np.float64)
        wref2 = np.asarray(fits.getdata(args.wfs2_ref), dtype=np.float64)
        wmask2_b = wmask2 > 0.5
        ncam2 = int(wmask2.shape[0])
        bw2 = bfloat(wfs2_sec, "bw_frac", 0.20)
        nlam2 = max(1, bint(wfs2_sec, "nlambda", 5))
        mod2 = bfloat(wfs2_sec, "mod_rad", 0.0)
        mod2_npts = bint(wfs2_sec, "mod_npts", 16)
        teff_star = bfloat(b_sec, "star_teff", 9600.0)
        lmin2 = max(0.05, lam_vis * (1.0 - 0.5 * bw2))
        lmax2 = lam_vis * (1.0 + 0.5 * bw2)
        dl2 = (lmax2 - lmin2) / nlam2
        lams2 = [lmin2 + (c + 0.5) * dl2 for c in range(nlam2)]
        wts2 = [planck_photon_rel(lc, teff_star) for lc in lams2]
        wfs2_model = PolyPyWFSModel(
            pup_amp,
            ncam=ncam2,
            lam0_um=lam_vis,
            chan_lam_um=lams2,
            chan_weight=wts2,
            pup_diam=bfloat(b_sec, "pup_diam", 0.9375),
            pup_sep=bfloat(wfs2_sec, "pup_sep", 0.5),
            fstop_frac=bfloat(wfs2_sec, "fstop_frac", 0.45),
            chrom_sep=bfloat(wfs2_sec, "chrom_sep", 0.0),
            mod_rad_ld=mod2,
            mod_npts=mod2_npts,
        )

        def _imwfs2(opd_um: np.ndarray) -> np.ndarray:
            img = wfs2_model.forward_unit(opd_um)
            return ((img / max(float(img.sum()), 1e-12)) * wmask2 - wref2)[wmask2_b]

        i0_2 = wfs2_model.forward_unit(np.zeros_like(pup_amp))
        i0_2n = (i0_2 / max(float(i0_2.sum()), 1e-12)) * wmask2
        v2_ref_corr = float(np.corrcoef(i0_2n[wmask2_b], wref2[wmask2_b])[0, 1])

        pup_b2 = pup_amp > 0.5
        pk2 = [(strict_petals[k] - float(np.mean(strict_petals[k][pup_b2]))) * pup_b2 for k in range(4)]
        d_p2 = [_imwfs2(+p_eq_um * pk2[k]) for k in range(4)]
        d_m2 = [_imwfs2(-p_eq_um * pk2[k]) for k in range(4)]
        d_e2 = [0.5 * (d_p2[k] + d_m2[k]) for k in range(4)]
        d_o2 = [0.5 * (d_p2[k] - d_m2[k]) for k in range(4)]

        yy2, xx2 = np.indices(pup_amp.shape, dtype=np.float64) - 0.5 * (pup_amp.shape[0] - 1)
        ys2, xs2 = np.where(pup_b2)
        rad2 = 0.5 * max(float(xs2.max() - xs2.min()), float(ys2.max() - ys2.min()))
        ux2, uy2 = xx2 / rad2, yy2 / rad2
        rr2 = np.hypot(ux2, uy2)
        th2 = np.arctan2(uy2, ux2)
        z_nuis = [
            ux2,
            uy2,
            2.0 * rr2**2 - 1.0,
            rr2**2 * np.sin(2.0 * th2),
            rr2**2 * np.cos(2.0 * th2),
            (3.0 * rr2**3 - 2.0 * rr2) * np.sin(th2),
            (3.0 * rr2**3 - 2.0 * rr2) * np.cos(th2),
            rr2**3 * np.sin(3.0 * th2),
            rr2**3 * np.cos(3.0 * th2),
            6.0 * rr2**4 - 6.0 * rr2**2 + 1.0,
        ]
        nuis2 = []
        for z in z_nuis:
            zm = (z - float(z[pup_b2].mean())) * pup_b2
            zm /= max(float(np.std(zm[pup_b2])), 1e-12)
            nuis2.append(0.5 * (_imwfs2(+0.05 * zm) - _imwfs2(-0.05 * zm)))
        if args.wfs2_bias is not None and args.wfs2_bias.is_file():
            nuis2.append(np.asarray(fits.getdata(args.wfs2_bias), dtype=np.float64)[wmask2_b])
        if args.wfs2_zresp is not None and args.wfs2_zresp.is_file():
            zr2 = np.asarray(fits.getdata(args.wfs2_zresp), dtype=np.float64)
            zr2_f = zr2.reshape(zr2.shape[0], -1)[:, wmask2_b.ravel()]
            if args.wfs2_dm3 is not None and args.wfs2_dm3.is_file():
                dm3_m = np.asarray(fits.getdata(args.wfs2_dm3), dtype=np.float64)
                dm3_f = dm3_m.reshape(dm3_m.shape[0], -1)
                if dm3_f.shape[1] == zr2_f.shape[0]:
                    w3_resp = dm3_f @ zr2_f
                    for row in w3_resp:
                        nuis2.append(row)
            if args.wfs2_dm2 is not None and args.wfs2_dm2.is_file() and args.wfs2_dm2_modes > 0:
                dm2_m = np.asarray(fits.getdata(args.wfs2_dm2), dtype=np.float64)
                dm2_f = dm2_m.reshape(dm2_m.shape[0], -1)
                k2 = min(int(args.wfs2_dm2_modes), dm2_f.shape[0])
                if dm2_f.shape[1] == zr2_f.shape[0] and k2 > 0:
                    w2_resp = dm2_f[:k2] @ zr2_f
                    for row in w2_resp:
                        nuis2.append(row)
        n_cols2 = []
        for col in nuis2 + d_e2:
            cn = float(np.linalg.norm(col))
            if cn > 1e-15:
                n_cols2.append(col / cn)
        n_mat2 = np.column_stack(n_cols2)
        u_n2, s_n2, _ = np.linalg.svd(n_mat2, full_matrices=False)
        u_n2 = u_n2[:, s_n2 > 1e-5 * s_n2[0]]
        s_o2 = np.column_stack(d_o2)
        s_o2_orth = s_o2 - u_n2 @ (u_n2.T @ s_o2)
        t_v2 = np.full((4, 4), -1.0 / 3.0)
        np.fill_diagonal(t_v2, 1.0)
        gopt2_eff = max(0.1, float(args.gopt2))
        m_v2_mask = (t_v2 @ np.linalg.pinv(s_o2_orth, rcond=1e-4)) / gopt2_eff  # (4, n_mask)
        m_v2 = np.zeros((4, ncam2 * ncam2), dtype=np.float64)
        m_v2[:, wmask2_b.ravel()] = m_v2_mask
        sv_v2 = np.linalg.svd(s_o2_orth, compute_uv=False)
        v2_cond = float(sv_v2[0] / max(float(sv_v2[2]), 1e-12))
        v2_nact = int(wmask2_b.sum())
        v2_source = "wfs2"
    else:
        m_v2, v2_cond, v2_nact = build_dm_petal_projector(
            strict_petals, nact2_x, nact2_y, dm2_diam, v2_surf_um, mode="step"
        )
    m_off1, off1_cond, off1_nact = build_dm_petal_projector(
        strict_petals, nact_x, nact_y, dm_diam, p_eq_um / refl_scale, mode="zm"
    )

    # Save FITS in exact milk axis convention:
    #   - petal_dm_modes.fits : NumPy (4, nact_y, nact_x) -> milk (nact_x, nact_y, 4)
    #   - petal_wfs_M.fits    : NumPy (ncam*ncam, 7)      -> milk (7, ncam*ncam), so M @ vec(im) = (7,)
    #   - petal_v2_M.fits     : NumPy (nact2*nact2, 4)    -> milk (4, nact2*nact2)
    #   - petal_off1_M.fits   : NumPy (nact1*nact1, 4)    -> milk (4, nact1*nact1)
    dm_path = args.outdir / "petal_dm_modes.fits"
    m_path = args.outdir / "petal_wfs_M.fits"
    v2_path = args.outdir / "petal_v2_M.fits"
    off1_path = args.outdir / "petal_off1_M.fits"
    meta_path = args.outdir / "petal_ctrl_meta.json"

    fits.writeto(dm_path, dm_modes.astype(np.float32), overwrite=True)
    fits.writeto(m_path, np.ascontiguousarray(w_mat.T, dtype=np.float32), overwrite=True)
    fits.writeto(v2_path, np.ascontiguousarray(m_v2.T, dtype=np.float32), overwrite=True)
    fits.writeto(off1_path, np.ascontiguousarray(m_off1.T, dtype=np.float32), overwrite=True)

    use_sign_rec = 1 if (abs(chrom_sep) >= 0.005 and min(diag["od_clean_norms"]) > 1e-7) else 0
    elapsed = time.monotonic() - t0
    meta = {
        "schema_version": 1,
        "bench": str(args.bench),
        "nwf": nwf,
        "ncam": ncam,
        "nact": [nact_x, nact_y],
        "nact_stg2": [nact2_x, nact2_y],
        "lambda0_um": lam0,
        "eff_lambda_um": eff_lam,
        "vernier_source": v2_source,
        "vernier_wfsref_corr": round(v2_ref_corr, 6),
        "vernier_lam_vis_um": round(lam_vis, 6),
        "vernier_dm2_step_surf_um": round(v2_surf_um, 6),
        "vernier_cond": round(v2_cond, 3),
        "vernier_nact": v2_nact,
        "offload_dm1_cond": round(off1_cond, 3),
        "offload_dm1_nact": off1_nact,
        "nlambda": len(chan_lams),
        "chan_lam_um": [round(x, 6) for x in chan_lams],
        "chan_weight": [round(x, 6) for x in chan_wts],
        "chrom_sep": chrom_sep,
        "mod_rad_ld": mod_rad,
        "mod_npts": wfs.npts,
        "flux_e_est": round(flux_e, 1),
        "beta_bias_over_flux": beta,
        "est_bias_adu": round(beta * flux_e, 2),
        "wfsref_corr": round(ref_corr, 6),
        "p_eq_um": round(p_eq_um, 6),
        "dm_step_surface_um": round(p_eq_um / refl_scale, 6),
        "dm_petal_mode": dm_petal_mode,
        "plate_petal_reg": float(args.plate_petal_reg),
        "plate_1w_rms_nm": round(plate_1w_rms_nm, 2),
        "plate_1w_peak_um": round(plate_1w_peak_um, 3),
        "use_sign_recommended": use_sign_rec,
        "petal_order": ["E", "N", "W", "S"],
        "filter_rows": ["ev_sn", "ev_ew", "ev_adj", "sg_e", "sg_n", "sg_w", "sg_s"],
        "calib_time_s": round(elapsed, 3),
        "diagnostics": diag,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[calib_petal_ctrl] Done in {elapsed:.2f}s | nlam={len(chan_lams)} chrom_sep={chrom_sep:+.4f} "
        f"mod={mod_rad:.2f} l/D | p_eq={p_eq_um*1000:.2f} nm | wfsref_corr={ref_corr:.6f} "
        f"(est_bias={beta*flux_e:.1f} ADU) | g_opt={diag['g_opt_scale']:.2f} "
        f"bridge_plate={int(diag['bridge_plate_pde'])} dm_petal={dm_petal_mode}"
        f"(1w_rms={plate_1w_rms_nm:.1f}nm,pk={plate_1w_peak_um:.2f}um) | use_sign_rec={use_sign_rec} | "
        f"v2={v2_source}(cond={v2_cond:.2f},corr={v2_ref_corr:.6f})"
    )
    print(f"  DM1 +1w South response: {diag['response_dm1']['S+1w_dm']}")
    print(f"  Sharp +1w South resp  : {diag['response_sharp']['S+1w']}")
    print(f"  Sharp +2w South resp  : {diag['response_sharp']['S+2w']}")
    print(f"  Sharp +1w S+E resp    : {diag['response_sharp']['S+E+1w']}")

    if args.test_tlm is not None:
        self_test_telemetry(args.test_tlm, w_mat, wfsref, wfsmask, args.test_dark_adu)


if __name__ == "__main__":
    main()
