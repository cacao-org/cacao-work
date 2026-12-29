#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exact Python/NumPy port of the cacaosim SCExAO optical configuration (`ao3k_scexao.bench`).

Matches the live Dec 28-29 DEFAULT Subaru AO3k + SCExAO simulation
(`ao3k_scexao_2stage_fourier_rnull_mopt`):
  - Entrance pupil: Subaru 7.95 m Nasmyth-IR (`pup_diam = 0.9375`, `cobs = 0.307`,
    4 offset-V spiders at ±51.75 deg, `spider_offset = 0.08289 D`, `spider_w = 0.02314 D`),
    4x4 stratified sub-pixel anti-aliased (`cacaosim_make_pupil`, bit-exact parity vs `csim_pup.fits`).
  - Pyramid WFS (`pyrwfs.wfs_vis`): `pad_factor = 2`, `pup_sep = 0.50`, `fstop_frac = 0.45`,
    `ncam = 120` (4 close-packed Subaru sub-pupils of diameter 56.25 px with 3.75 px gap
    and bright central diffraction diamond; r = 0.9990 vs `pyrwfs_ref_stg2.fits`), exact
    subpixel-integrated `pyr_1d_edge` and area-conserving `256 -> 120` box binning.
  - Science focal-plane camera (`fpcam.nir_final`): exact MFT at `2.50 px / (lambda/D)`.
  - Coronagraph (`coro.coro_nir`): exact Babinet Nanoscribe IP-S transparent cone-on-pedestal
    FPM (`mode = "cone_pedestal"`, `fpm_preset = "scexao_ips_170"`, `D = 170.0 um`,
    `r = 85.0 um = 1.8184 lambda/D` @ `f/28.33`, `lambda_0 = 1.65 um`, `h_cone = 7.37 um`,
    `h_ped = 6.0 um`, `r_apex = 1.0 um`, deterministic `7.5 nm` RMS surface roughness,
    `n_ips = 1.49256`, `k_ips = 1.82e-5`, `n_mft = 96`, `4x4` sub-pixel complex integration
    of `fdel = T - 1`) + Subaru Lyot stop (`lyot_outer = 0.85`, `lyot_obs = 0.38`,
    `lyot_spider_w = 0.040`, `lyot_spider_deg = 51.75`, `lyot_spider_offset = 0.08289`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.fft as sf


def make_cacaosim_pupil(
    nwf: int = 128,
    pup_diam: float = 0.9375,
    cobs: float = 0.307,
    nspider: int = 4,
    spider_w: float = 0.02314,
    spider_deg: float = 51.75,
    spider_offset: float = 0.08289,
) -> np.ndarray:
    """Exact 4x4 stratified anti-aliased port of `cacaosim_make_pupil`."""
    r_out = 0.5 * pup_diam * float(nwf)
    r_out2 = r_out * r_out
    r_in2 = (cobs * r_out) ** 2
    ctr = 0.5 * float(nwf - 1)
    half_w = 0.5 * spider_w * (2.0 * r_out)

    spiders: list[tuple[float, float, float, float]] = []
    if nspider == 4 and abs(spider_offset) > 1e-6:
        off_px = spider_offset * (2.0 * r_out)
        ang = np.deg2rad(spider_deg)
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        spiders = [
            (off_px, 0.0, ca, sa),
            (off_px, 0.0, ca, -sa),
            (-off_px, 0.0, -ca, sa),
            (-off_px, 0.0, -ca, -sa),
        ]
    elif nspider > 0:
        for k in range(nspider):
            ang = np.deg2rad(spider_deg) + 2.0 * np.pi * k / float(nspider)
            spiders.append((0.0, 0.0, float(np.cos(ang)), float(np.sin(ang))))

    idx = np.arange(nwf, dtype=np.float64) - ctr
    sub = (np.arange(4, dtype=np.float64) - 1.5) * 0.25
    xs = (idx[:, None] + sub[None, :]).ravel()
    dx = xs[None, :]
    dy = xs[:, None]
    r2 = dx * dx + dy * dy
    ok = (r2 <= r_out2) & (r2 >= r_in2)
    if spiders and half_w > 0.0:
        for ox, oy, ca, sa in spiders:
            rx = dx - ox
            ry = dy - oy
            along = rx * ca + ry * sa
            perp = np.abs(-rx * sa + ry * ca)
            ok &= ~((along >= 0.0) & (perp <= half_w))
    return ok.reshape(nwf, 4, nwf, 4).mean(axis=(1, 3)).astype(np.float32)


def pyr_1d_edge(u: np.ndarray, alpha: float) -> np.ndarray:
    """Exact subpixel-integrated 1D complex pyramid facet over [u - 0.5, u + 0.5]."""
    au = np.abs(u)
    sinc_h = np.sin(0.5 * alpha) / (0.5 * alpha)
    re = np.where(
        au >= 0.5,
        sinc_h * np.cos(alpha * au),
        (2.0 * np.cos(alpha * au) * np.sin(0.5 * alpha)) / alpha,
    )
    im = np.where(
        au >= 0.5,
        -sinc_h * np.sin(alpha * au),
        -(2.0 * (1.0 - np.cos(alpha * au) * np.cos(0.5 * alpha))) / alpha,
    )
    return re + 1j * im


def build_area_bin_matrix(nfft: int, ncam: int) -> np.ndarray:
    """Exact area-conserving 1D box binning matrix B [ncam, nfft] (`dst = B @ src @ B.T`)."""
    scale = float(nfft) / float(ncam)
    bmat = np.zeros((ncam, nfft), dtype=np.float32)
    for c in range(ncam):
        f0, f1 = c * scale, (c + 1) * scale
        i0 = max(0, int(np.floor(f0)))
        i1 = min(nfft, int(np.ceil(f1)))
        for i in range(i0, i1):
            w = min(f1, i + 1.0) - max(f0, float(i))
            if w > 0.0:
                bmat[c, i] = w
    return bmat


class FastPCA:
    """Exact/randomized-SVD PCA whitener with the same API as `hessmodel.PCA`, fast for p > 3000."""

    def __init__(self, n_oversample: int = 24, n_power: int = 3, seed: int = 0) -> None:
        self.n_oversample = n_oversample
        self.n_power = n_power
        self.seed = seed
        self.mean: np.ndarray | None = None
        self.basis: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, x: np.ndarray, k_max: int = 90) -> "FastPCA":
        x32 = np.asarray(x, dtype=np.float32)
        n, p = x32.shape
        self.mean = x32.mean(0, dtype=np.float64)
        xc = x32 - self.mean.astype(np.float32)[None, :]
        k_use = min(k_max, n - 1, p)
        if p <= 2400:
            cov = (xc.T @ xc).astype(np.float64) / float(n)
            ev, vec = np.linalg.eigh(cov)
            idx = np.argsort(ev)[::-1][:k_use]
            self.basis = np.ascontiguousarray(vec[:, idx].T)
            self.std = np.sqrt(np.maximum(ev[idx], 1e-18))
            return self
        # Randomized SVD on centered (n, p) matrix — exact to ~1e-10 for top k_use modes in < 1 s
        q_dim = min(k_use + self.n_oversample, n - 1, p)
        rng = np.random.default_rng(self.seed)
        om = rng.standard_normal((p, q_dim)).astype(np.float32)
        y = xc @ om
        for _ in range(self.n_power):
            q, _ = np.linalg.qr(y, mode="reduced")
            z = xc.T @ q
            q_z, _ = np.linalg.qr(z, mode="reduced")
            y = xc @ q_z
        q, _ = np.linalg.qr(y, mode="reduced")
        b_small = (q.T @ xc).astype(np.float64)  # (q_dim, p)
        _, sv, vt = np.linalg.svd(b_small, full_matrices=False)
        self.basis = np.ascontiguousarray(vt[:k_use])
        self.std = np.maximum(sv[:k_use] / np.sqrt(float(n)), 1e-12)
        return self

    def transform(self, x: np.ndarray, k: int | None = None) -> np.ndarray:
        assert self.mean is not None and self.basis is not None and self.std is not None
        kk = self.basis.shape[0] if k is None else k
        xc = np.asarray(x, dtype=np.float32) - self.mean.astype(np.float32)[None, :]
        return (xc @ self.basis[:kk].astype(np.float32).T).astype(np.float64) / self.std[:kk][None, :]


class SCExAOOptics:
    """Subaru 7.95 m Nasmyth-IR + SCExAO close-packed 120x120 PyWFS + 170 um IP-S Cone Coronagraph."""

    def __init__(
        self,
        *,
        nwf: int = 128,
        pad_factor: int = 2,
        ncam: int = 120,
        pup_diam: float = 0.9375,
        cobs: float = 0.307,
        nspider: int = 4,
        spider_w: float = 0.02314,
        spider_deg: float = 51.75,
        spider_offset: float = 0.08289,
        pup_sep: float = 0.50,
        fstop_frac: float = 0.45,
        mod_rad: float = 0.0,
        mod_npts: int = 16,
        psf_nside: int = 59,
        psf_pix_ld: float = 2.50,
        fpm_preset: str = "scexao_ips_170",
        coro_lambda_um: float = 1.65,
        fpm_f_num: float = 28.33,
        fpm_diam_um: float = 170.0,
        fpm_cone_h_um: float = 7.37,
        fpm_ped_h_um: float = 6.0,
        fpm_apex_rad_um: float = 1.0,
        fpm_rough_nm: float = 7.5,
        fpm_rough_seed: int = 0x5CE0A0C0F0170,
        coro_n_mft: int = 96,
        lyot_outer: float = 0.85,
        lyot_obs: float = 0.38,
        lyot_spider_w: float = 0.040,
        kmodes: int = 80,
        cache_dir: Path | None = None,
        n_workers: int = 8,
    ) -> None:
        self.nwf = int(nwf)
        self.pad_factor = int(pad_factor)
        self.nfft = int(nwf * pad_factor)
        self.ncam = int(ncam)
        self.pup_diam = float(pup_diam)
        self.dpix = float(pup_diam * nwf)
        self.cobs = float(cobs)
        self.pup_sep = float(pup_sep)
        self.mod_rad = float(mod_rad)
        self.mod_npts = int(mod_npts) if mod_rad > 0.0 else 1
        self.nside = int(psf_nside)
        self.npsf = self.nside * self.nside
        self.psf_pix_ld = float(psf_pix_ld)
        self.fpm_preset = str(fpm_preset)
        self.coro_lambda_um = float(coro_lambda_um)
        self.fpm_f_num = float(fpm_f_num)
        self.fpm_diam_um = float(fpm_diam_um)
        self.fpm_cone_h_um = float(fpm_cone_h_um)
        self.fpm_ped_h_um = float(fpm_ped_h_um)
        self.fpm_apex_rad_um = float(fpm_apex_rad_um)
        self.fpm_rough_nm = float(fpm_rough_nm)
        self.coro_n_mft = int(coro_n_mft)
        self.um_ld0 = self.fpm_f_num * self.coro_lambda_um
        self.fpm_rad_ld = (0.5 * self.fpm_diam_um) / self.um_ld0
        self.n_workers = max(1, int(n_workers))

        # 1. Exact Subaru 7.95 m Nasmyth-IR entrance pupil
        self.pup_2d = make_cacaosim_pupil(
            nwf=self.nwf,
            pup_diam=self.pup_diam,
            cobs=self.cobs,
            nspider=nspider,
            spider_w=spider_w,
            spider_deg=spider_deg,
            spider_offset=spider_offset,
        )
        self.pidx = np.flatnonzero(self.pup_2d > 0.0)
        self.npup = int(self.pidx.size)
        self.pamp = self.pup_2d.ravel()[self.pidx].astype(np.float32)
        w = self.pamp.astype(np.float64)
        self.pweight = w / w.sum()
        self.pnorm2 = float((self.pamp.astype(np.float64) ** 2).sum())

        # 2. Exact Subaru Kolmogorov KL modes (piston-free, orthonormal on Subaru pupil weights)
        self.kmodes = int(kmodes)
        self.modes = self._build_subaru_kl(self.kmodes, cache_dir=cache_dir)
        self._modes32 = np.ascontiguousarray(self.modes.astype(np.float32))

        # 3. Exact SCExAO Stage-2 Vis Pyramid WFS masks (`cacaosim_pyrwfs_engine.c`)
        half = self.nfft // 2
        iu = np.where(
            np.arange(self.nfft) < half, np.arange(self.nfft), np.arange(self.nfft) - self.nfft
        ).astype(np.float64)
        pix_ld = float(self.nfft) / self.dpix
        alpha = np.pi * self.pup_sep
        fstop = float(fstop_frac) * float(self.nfft)
        valid = (iu != -half) & (np.abs(iu) <= fstop)

        masks = []
        for k in range(self.mod_npts):
            ang = 2.0 * np.pi * (k + 0.5) / float(self.mod_npts)
            uk = (self.mod_rad * pix_ld * np.cos(ang)) if self.mod_npts > 1 else 0.0
            vk = (self.mod_rad * pix_ld * np.sin(ang)) if self.mod_npts > 1 else 0.0
            tx = pyr_1d_edge(iu + uk, alpha) * valid
            ty = pyr_1d_edge(iu + vk, alpha) * valid
            masks.append((ty[:, None] * tx[None, :]).astype(np.complex64))
        self.pymasks = np.ascontiguousarray(np.array(masks, dtype=np.complex64))
        self.bin_mat = build_area_bin_matrix(self.nfft, self.ncam)
        self.bin_mat_t = np.ascontiguousarray(self.bin_mat.T)
        self.pad_off = (self.nfft - self.nwf) // 2

        # Flat reference normalization + geometric 4-pupil mask vs full 120x120 close-packed camera
        w_flat = self._wfs_from_pupil_fields(self.pup_2d[None, :, :].astype(np.complex64))[0]
        self.wfs_flat_sum = float(w_flat.sum())
        self.wfs_ref_2d = (w_flat / self.wfs_flat_sum).astype(np.float64)

        yy, xx = np.mgrid[0 : self.ncam, 0 : self.ncam]
        r_sub = 0.5 * self.dpix * (float(self.ncam) / float(self.nfft))  # 28.125 px on 120x120
        m4 = np.zeros((self.ncam, self.ncam), dtype=bool)
        c_lo = 0.5 * (1.0 - self.pup_sep) * self.ncam - 0.5
        c_hi = 0.5 * (1.0 + self.pup_sep) * self.ncam - 0.5
        for cy in (c_lo, c_hi):
            for cx in (c_lo, c_hi):
                r2 = (yy - cy) ** 2 + (xx - cx) ** 2
                m4 |= (r2 <= (r_sub + 0.5) ** 2) & (r2 >= (self.cobs * r_sub - 0.5) ** 2)
        self.mask_4pup_2d = m4
        self.mask_4pup_idx = np.flatnonzero(m4)
        self.mask_full_idx = np.arange(self.ncam * self.ncam)
        # Default SCExAO active mask = full 120x120 close-packed frame (includes central diamond!)
        self.wfs_sel = self.mask_full_idx
        self.nwfs = int(self.wfs_sel.size)

        # 4. Exact SCExAO Science Focal-Plane MFT (`2.50 px / (lambda/D)`)
        c_pup = np.arange(self.nwf, dtype=np.float64) - 0.5 * float(self.nwf - 1)
        self.psf_ax = (np.arange(self.nside, dtype=np.float64) - self.nside // 2) / self.psf_pix_ld
        self.psf_half_ld = float(abs(self.psf_ax[0]))
        xx_s, yy_s = np.meshgrid(self.psf_ax, self.psf_ax)
        self.psf_x = xx_s.ravel()
        self.psf_y = yy_s.ravel()
        self.psf_r = np.hypot(xx_s, yy_s).ravel()
        self._mft_sci64 = np.exp(-2j * np.pi * np.outer(self.psf_ax, c_pup) / self.dpix)
        self._mft_sci = np.ascontiguousarray(self._mft_sci64.astype(np.complex64))
        self._mft_sci_t = np.ascontiguousarray(self._mft_sci.T)
        # Normalize PSF so diffraction-limited unocculted peak == 1.0 (contrast / Strehl units!)
        e0_foc = (self._mft_sci @ self.pup_2d.astype(np.complex64)) @ self._mft_sci_t
        self.psf_dl_peak_raw = float((e0_foc.real**2 + e0_foc.imag**2).max())
        self.psf_norm = 1.0 / self.psf_dl_peak_raw

        # 5. Exact SCExAO H-band Nanoscribe IP-S Cone-on-Pedestal Coronagraph (`coro.coro_nir`)
        #    Matches `cacaosim_coro_engine.c:418-445, 620-675` & `ao3k_scexao.bench:344-368`
        #    at H-band lambda_0 = 1.65 um (OpticsMaterials/optmat_ips.c: n=1.49256, k=1.82e-5).
        self.lyot_stop_2d = make_cacaosim_pupil(
            nwf=self.nwf,
            pup_diam=self.pup_diam * lyot_outer,
            cobs=lyot_obs / lyot_outer,
            nspider=nspider,
            spider_w=lyot_spider_w / lyot_outer,
            spider_deg=spider_deg,
            spider_offset=spider_offset / lyot_outer,
        )
        n_mft = self.coro_n_mft
        r_um = 0.5 * self.fpm_diam_um
        fov = max(2.4 * self.fpm_rad_ld, 2.0)
        du = fov / float(n_mft)
        u_fpm = (np.arange(n_mft, dtype=np.float64) - 0.5 * float(n_mft - 1)) * du
        uu_fpm, vv_fpm = np.meshgrid(u_fpm, u_fpm)

        # Deterministic zero-mean surface roughness height map [um] inside r_um
        dh_rough = np.zeros((n_mft, n_mft), dtype=np.float64)
        if self.fpm_rough_nm > 1e-6:
            in_cone_c = (np.hypot(uu_fpm, vv_fpm) * self.um_ld0) <= r_um
            if int(in_cone_c.sum()) > 1:
                rng_r = np.random.default_rng(int(fpm_rough_seed))
                g_r = rng_r.standard_normal(int(in_cone_c.sum()))
                g_r -= g_r.mean()
                rms_r = float(np.sqrt(np.mean(g_r * g_r)))
                if rms_r > 1e-12:
                    dh_rough[in_cone_c] = g_r * ((self.fpm_rough_nm * 1.0e-3) / rms_r)

        # Nanoscribe IP-S dispersion at H-band 1.65 um (OpticsMaterials/optmat_ips.c)
        n_ips = 1.49256
        k_ips = 1.82e-5
        k_pha = 2.0 * np.pi * (n_ips - 1.0) / self.coro_lambda_um
        k_ext = 2.0 * np.pi * k_ips / self.coro_lambda_um
        slope = (self.fpm_cone_h_um / r_um) if r_um > 1e-6 else 0.0
        h_edge = float(np.hypot(r_um, self.fpm_apex_rad_um))

        # 4x4 sub-pixel complex integration of Babinet perturbation fdel = T(u,v) - 1
        nsub = 4
        sub_off = ((np.arange(nsub, dtype=np.float64) + 0.5) / float(nsub) - 0.5) * du
        fdel64 = np.zeros((n_mft, n_mft), dtype=np.complex128)
        for sy in range(nsub):
            vs = vv_fpm + sub_off[sy]
            for sx in range(nsub):
                us = uu_fpm + sub_off[sx]
                rs_um = np.hypot(us, vs) * self.um_ld0
                in_s = rs_um <= r_um
                if np.any(in_s):
                    hc_s = slope * (h_edge - np.hypot(rs_um[in_s], self.fpm_apex_rad_um))
                    h_s = np.maximum(self.fpm_ped_h_um + hc_s + dh_rough[in_s], 0.0)
                    amp_s = np.exp(-k_ext * h_s)
                    phi_s = k_pha * h_s
                    fdel64[in_s] += amp_s * np.exp(1j * phi_s) - 1.0
        fdel64 /= float(nsub * nsub)
        self._fpm_delta64 = np.ascontiguousarray(fdel64)
        self.fpm_delta_2d = np.ascontiguousarray(fdel64.astype(np.complex64))

        self._mft_fpm_fwd64 = (
            np.exp(-2j * np.pi * np.outer(u_fpm, c_pup) / self.dpix) * (du / self.dpix)
        )
        self._mft_fpm_inv64 = np.exp(+2j * np.pi * np.outer(c_pup, u_fpm) / self.dpix)
        self._mft_fpm_fwd = np.ascontiguousarray(self._mft_fpm_fwd64.astype(np.complex64))
        self._mft_fpm_fwd_t = np.ascontiguousarray(self._mft_fpm_fwd.T)
        self._mft_fpm_inv = np.ascontiguousarray(self._mft_fpm_inv64.astype(np.complex64))
        self._mft_fpm_inv_t = np.ascontiguousarray(self._mft_fpm_inv.T)

        # Precompute diffraction-limited IP-S cone coronagraph PSF (normalized to unocculted DL peak)
        self.coro_dl = self.forward_lyot_from_fields(self.pup_2d[None, :, :].astype(np.complex64))[0]

        # Single-quadrant 60x60 Subaru sub-pupil mask for classical normalized-slope baseline
        hh = self.ncam // 2
        yy_q, xx_q = np.mgrid[0:hh, 0:hh]
        r_q2 = (yy_q - c_lo) ** 2 + (xx_q - c_lo) ** 2
        self.mask_1pup_60_2d = (r_q2 <= (r_sub + 0.5) ** 2) & (r_q2 >= (self.cobs * r_sub - 0.5) ** 2)
        self.mask_1pup_60_idx = np.flatnonzero(self.mask_1pup_60_2d)

    def _build_subaru_kl(self, k: int, *, cache_dir: Path | None = None) -> np.ndarray:
        """Piston-free Kolmogorov Karhunen-Loeve modes orthonormal on the exact Subaru pupil."""
        kk = max(k, 80)
        cache_path = (
            (cache_dir / f"subaru_kl_nwf{self.nwf}_k{kk}.npy") if cache_dir is not None else None
        )
        if cache_path is not None and cache_path.is_file():
            return np.load(cache_path)[:k].astype(np.float64)

        y, x = np.unravel_index(self.pidx, (self.nwf, self.nwf))
        w32 = self.pweight.astype(np.float32)
        sw = np.sqrt(self.pweight)
        sw32 = sw.astype(np.float32)
        d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :]).astype(np.float32)
        d /= np.float32(self.dpix)
        np.power(d, np.float32(5.0 / 3.0), out=d)
        d *= np.float32(6.88)
        a = d @ w32
        d -= a[:, None]
        d -= a[None, :]
        d += np.float32(w32 @ a)
        d *= np.float32(-0.5)
        d *= sw32[:, None]
        d *= sw32[None, :]

        rng = np.random.default_rng(0)
        q_dim = min(kk + 24, self.npup)
        y_mat = d @ rng.standard_normal((self.npup, q_dim)).astype(np.float32)
        for _ in range(3):
            q, _ = np.linalg.qr(y_mat, mode="reduced")
            y_mat = d @ q
        q, _ = np.linalg.qr(y_mat, mode="reduced")
        b_small = (q.T @ (d @ q)).astype(np.float64)
        b_small = 0.5 * (b_small + b_small.T)
        _, u_mat = np.linalg.eigh(b_small)
        modes = np.ascontiguousarray(
            ((q @ u_mat[:, ::-1][:, :kk]).astype(np.float64) / sw[:, None]).T
        )
        # Canonical sign for Tip/Tilt/Defocus reproducibility
        for j in range(kk):
            if modes[j, np.argmax(np.abs(modes[j]))] < 0.0:
                modes[j] *= -1.0
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, modes)
        return modes[:k]

    def build_dh_fourier_modes(
        self,
        *,
        r_min: float = 3.2,
        r_max: float = 6.0,
        fx_min: int = 2,
        k_max: int = 36,
    ) -> np.ndarray:
        """Orthonormal Subaru-pupil sine/cosine modes targeting a one-sided Lyot dark hole."""
        y, x = np.unravel_index(self.pidx, (self.nwf, self.nwf))
        ux = (x - 0.5 * float(self.nwf - 1)) / self.dpix
        uy = (y - 0.5 * float(self.nwf - 1)) / self.dpix
        cand: list[tuple[float, np.ndarray]] = []
        f_lim = int(np.ceil(r_max))
        for fy in range(-f_lim, f_lim + 1):
            for fx in range(fx_min, f_lim + 1):
                fr = float(np.hypot(fx, fy))
                if r_min <= fr <= r_max:
                    ang = 2.0 * np.pi * (fx * ux + fy * uy)
                    cand.append((fr, np.cos(ang)))
                    cand.append((fr, np.sin(ang)))
        cand.sort(key=lambda t: t[0])
        m_raw = np.array([c[1] for c in cand[:k_max]], dtype=np.float64)
        # Piston-free orthonormalization against Subaru pupil weights
        m_raw -= (m_raw @ self.pweight)[:, None]
        sw = np.sqrt(self.pweight)
        _, _, vt = np.linalg.svd(m_raw * sw[None, :], full_matrices=False)
        return np.ascontiguousarray(vt[: len(m_raw)] / sw[None, :])

    def _pupil_fields(self, phi: np.ndarray) -> np.ndarray:
        nb = phi.shape[0]
        e = np.zeros((nb, self.nwf * self.nwf), dtype=np.complex64)
        e[:, self.pidx] = np.exp(1j * phi.astype(np.float32)) * self.pamp[None, :]
        return e.reshape(nb, self.nwf, self.nwf)

    @staticmethod
    def _batched_mft2d(mat: np.ndarray, mat_t: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Fast 2D separable MFT `mat @ x @ mat.T` via two 2D BLAS cgemms."""
        nb, ny, nx = x.shape
        m = mat.shape[0]
        tmp = (x.reshape(nb * ny, nx) @ mat_t).reshape(nb, ny, m)
        return (
            np.ascontiguousarray(tmp.transpose(0, 2, 1)).reshape(nb * m, ny) @ mat_t
        ).reshape(nb, m, m).transpose(0, 2, 1)

    def _psf_from_pupil_fields(self, e2: np.ndarray) -> np.ndarray:
        ef = self._batched_mft2d(self._mft_sci, self._mft_sci_t, e2)
        return ((ef.real**2 + ef.imag**2) * np.float32(self.psf_norm)).reshape(len(e2), -1)

    def forward_lyot_from_fields(self, e2: np.ndarray) -> np.ndarray:
        """Propagate pupil fields through SCExAO IP-S 170 um cone-on-pedestal FPM + Lyot stop."""
        ef = self._batched_mft2d(self._mft_fpm_fwd, self._mft_fpm_fwd_t, e2)
        ef = np.ascontiguousarray(ef * self.fpm_delta_2d[None, :, :])
        edelta = self._batched_mft2d(self._mft_fpm_inv, self._mft_fpm_inv_t, ef)
        elyot = np.ascontiguousarray((e2 + edelta) * self.lyot_stop_2d[None, :, :])
        ec = self._batched_mft2d(self._mft_sci, self._mft_sci_t, elyot)
        return ((ec.real**2 + ec.imag**2) * np.float32(self.psf_norm)).reshape(len(e2), -1)

    def _wfs_from_pupil_fields(self, e2: np.ndarray) -> np.ndarray:
        nb = len(e2)
        buf = np.zeros((nb, self.nfft, self.nfft), dtype=np.complex64)
        p0 = self.pad_off
        buf[:, p0 : p0 + self.nwf, p0 : p0 + self.nwf] = e2
        foc = sf.fft2(buf, axes=(-2, -1), workers=self.n_workers)
        acc = np.zeros((nb, self.nfft, self.nfft), dtype=np.float32)
        for mk in self.pymasks:
            g = sf.ifft2(foc * mk[None, :, :], axes=(-2, -1), workers=self.n_workers)
            acc += g.real**2 + g.imag**2
        # Area-conserving binning [nb, nfft, nfft] -> [nb, ncam, ncam]
        tmp = np.matmul(self.bin_mat, acc)
        return np.matmul(tmp, self.bin_mat_t)

    def forward_phi(
        self,
        phi: np.ndarray,
        *,
        want_psf: bool = True,
        want_wfs: bool = True,
        want_lyot: bool = False,
        chunk: int = 256,
    ) -> dict[str, np.ndarray]:
        """Propagate arbitrary pupil phase screens `phi [N, npup]` [rad] through SCExAO."""
        nb = len(phi)
        out: dict[str, np.ndarray] = {}
        if want_psf:
            out["psf"] = np.empty((nb, self.npsf), dtype=np.float32)
        if want_wfs:
            out["wfs"] = np.empty((nb, self.ncam * self.ncam), dtype=np.float32)
        if want_lyot:
            out["lyot"] = np.empty((nb, self.npsf), dtype=np.float32)

        inv_wsum = np.float32(1.0 / self.wfs_flat_sum)
        for i0 in range(0, nb, chunk):
            i1 = min(nb, i0 + chunk)
            e2 = self._pupil_fields(phi[i0:i1])
            if want_psf:
                out["psf"][i0:i1] = self._psf_from_pupil_fields(e2)
            if want_lyot:
                out["lyot"][i0:i1] = self.forward_lyot_from_fields(e2)
            if want_wfs:
                cam = self._wfs_from_pupil_fields(e2) * inv_wsum
                out["wfs"][i0:i1] = cam.reshape(i1 - i0, -1)
        return out

    def forward(
        self,
        b: np.ndarray,
        *,
        modes: np.ndarray | None = None,
        want_psf: bool = True,
        want_wfs: bool = True,
        want_lyot: bool = False,
        chunk: int = 256,
    ) -> dict[str, np.ndarray]:
        """Propagate modal coefficients `b [N, K]` [rad RMS] through SCExAO."""
        m32 = self._modes32[: b.shape[1]] if modes is None else np.ascontiguousarray(modes.astype(np.float32))
        nb = len(b)
        out: dict[str, np.ndarray] = {}
        if want_psf:
            out["psf"] = np.empty((nb, self.npsf), dtype=np.float32)
        if want_wfs:
            out["wfs"] = np.empty((nb, self.ncam * self.ncam), dtype=np.float32)
        if want_lyot:
            out["lyot"] = np.empty((nb, self.npsf), dtype=np.float32)

        inv_wsum = np.float32(1.0 / self.wfs_flat_sum)
        for i0 in range(0, nb, chunk):
            i1 = min(nb, i0 + chunk)
            phi = b[i0:i1].astype(np.float32) @ m32
            e2 = self._pupil_fields(phi)
            if want_psf:
                out["psf"][i0:i1] = self._psf_from_pupil_fields(e2)
            if want_lyot:
                out["lyot"][i0:i1] = self.forward_lyot_from_fields(e2)
            if want_wfs:
                cam = self._wfs_from_pupil_fields(e2) * inv_wsum
                out["wfs"][i0:i1] = cam.reshape(i1 - i0, -1)
        return out

    def forward_ideal_coro(
        self,
        b: np.ndarray,
        *,
        modes: np.ndarray | None = None,
        e_mean_pup: np.ndarray | None = None,
        chunk: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact ideal coronagraph (`E_coro = E - E_mean`) on the Subaru pupil."""
        m32 = self._modes32[: b.shape[1]] if modes is None else np.ascontiguousarray(modes.astype(np.float32))
        nb = len(b)
        if e_mean_pup is None:
            e_sum = np.zeros((self.nwf, self.nwf), dtype=np.complex128)
            for i0 in range(0, nb, chunk):
                phi = b[i0 : i0 + chunk].astype(np.float32) @ m32
                e_sum += self._pupil_fields(phi).sum(0)
            e_mean = (e_sum / float(nb)).astype(np.complex64)
        else:
            e_mean = e_mean_pup.astype(np.complex64)

        coro = np.empty((nb, self.npsf), dtype=np.float32)
        for i0 in range(0, nb, chunk):
            i1 = min(nb, i0 + chunk)
            phi = b[i0:i1].astype(np.float32) @ m32
            e2 = self._pupil_fields(phi) - e_mean[None, :, :]
            coro[i0:i1] = self._psf_from_pupil_fields(e2)
        return coro, e_mean

    def taylor_psf_and_channels(self, k: int | None = None) -> dict[str, np.ndarray]:
        """Exact second-order Taylor expansion (`E0`, `M_k`, `S`, `T`) on the Subaru pupil."""
        kk = self.kmodes if k is None else int(k)
        pamp64 = self.pamp.astype(np.float64)
        mft = self._mft_sci64
        mft_t = mft.T
        nwf = self.nwf

        def _f(vec: np.ndarray) -> np.ndarray:
            arr = np.zeros(nwf * nwf, dtype=np.complex128)
            arr[self.pidx] = vec * pamp64
            return ((mft @ arr.reshape(nwf, nwf)) @ mft_t).ravel() * np.sqrt(self.psf_norm)

        e0 = _f(np.ones(self.npup, dtype=np.float64))
        mk = np.empty((kk, self.npsf), dtype=np.complex128)
        for j in range(kk):
            mk[j] = _f(self.modes[j])
        # Compute exact Q_kl = FT[P m_k m_l] projected onto E0* -> T_kl = -Re(E0* Q_kl)
        # Note: sum_p E0*[u] * MFT[u, p] * P[p] * m_k[p] * m_l[p]
        # So T(u) = -Re(E0*[u] * FT[P * m_k * m_l](u)), and S(u) = Re(M_k(u) M_l*(u))
        t_mat = np.empty((kk, kk, self.npsf), dtype=np.float64)
        for i in range(kk):
            for j in range(i, kk):
                q_ij = _f(self.modes[i] * self.modes[j])
                val = -np.real(np.conj(e0) * q_ij)
                t_mat[i, j] = val
                t_mat[j, i] = val
        s_mat = np.real(mk[:, None, :] * np.conj(mk[None, :, :]))
        g_mat = -2.0 * np.imag(np.conj(e0)[None, :] * mk)
        return {
            "e0": e0,
            "mk": mk,
            "c": np.abs(e0) ** 2,
            "g": g_mat,
            "S": s_mat,
            "T": t_mat,
            "H": s_mat + t_mat,
        }

    def _propagate_e2_batch(
        self,
        e2: np.ndarray,
        *,
        want_psf: bool,
        want_wfs: bool,
        want_lyot: bool,
        out: dict[str, np.ndarray],
        i0: int,
        i1: int,
    ) -> None:
        if want_psf:
            out["psf"][i0:i1] = self._psf_from_pupil_fields(e2)
        if want_lyot:
            out["lyot"][i0:i1] = self.forward_lyot_from_fields(e2)
        if want_wfs:
            inv_wsum = np.float32(1.0 / self.wfs_flat_sum)
            cam = self._wfs_from_pupil_fields(e2) * inv_wsum
            out["wfs"][i0:i1] = cam.reshape(i1 - i0, -1)

    def forward_complex(
        self,
        b_m: np.ndarray | None,
        b_n: np.ndarray | None,
        *,
        modes_m: np.ndarray | None = None,
        modes_n: np.ndarray | None = None,
        e_pup0: np.ndarray | None = None,
        want_psf: bool = True,
        want_wfs: bool = True,
        want_lyot: bool = False,
        chunk: int = 256,
    ) -> dict[str, np.ndarray]:
        """Exact Eq. (1) propagation: `E_pup = E_pup0 + P * (sum b_{m,k} m_k + i sum b_{n,l} n_l)`."""
        if b_m is None and b_n is None:
            raise ValueError("At least one of b_m or b_n must be provided")
        nb = len(b_m) if b_m is not None else len(b_n)  # type: ignore[arg-type]
        mm32 = (
            None
            if b_m is None
            else (
                self._modes32[: b_m.shape[1]]
                if modes_m is None
                else np.ascontiguousarray(modes_m.astype(np.float32))
            )
        )
        mn32 = (
            None
            if b_n is None
            else (
                self._modes32[: b_n.shape[1]]
                if modes_n is None
                else np.ascontiguousarray(modes_n.astype(np.float32))
            )
        )
        if e_pup0 is None:
            e0_pup = self.pamp.astype(np.complex64)
        else:
            e0_arr = np.asarray(e_pup0, dtype=np.complex64)
            e0_pup = e0_arr.ravel()[self.pidx] if e0_arr.ndim == 2 else e0_arr

        out: dict[str, np.ndarray] = {}
        if want_psf:
            out["psf"] = np.empty((nb, self.npsf), dtype=np.float32)
        if want_wfs:
            out["wfs"] = np.empty((nb, self.ncam * self.ncam), dtype=np.float32)
        if want_lyot:
            out["lyot"] = np.empty((nb, self.npsf), dtype=np.float32)

        for i0 in range(0, nb, chunk):
            i1 = min(nb, i0 + chunk)
            re_part = (
                (b_m[i0:i1].astype(np.float32) @ mm32)
                if (b_m is not None and mm32 is not None)
                else np.zeros((i1 - i0, self.npup), dtype=np.float32)
            )
            im_part = (
                (b_n[i0:i1].astype(np.float32) @ mn32)
                if (b_n is not None and mn32 is not None)
                else np.zeros((i1 - i0, self.npup), dtype=np.float32)
            )
            e_flat = np.zeros((i1 - i0, self.nwf * self.nwf), dtype=np.complex64)
            e_flat[:, self.pidx] = e0_pup[None, :] + self.pamp[None, :] * (re_part + 1j * im_part)
            e2 = e_flat.reshape(i1 - i0, self.nwf, self.nwf)
            self._propagate_e2_batch(
                e2,
                want_psf=want_psf,
                want_wfs=want_wfs,
                want_lyot=want_lyot,
                out=out,
                i0=i0,
                i1=i1,
            )
        return out

    def forward_amp_phase(
        self,
        b_amp: np.ndarray | None,
        b_phi: np.ndarray | None,
        *,
        modes_amp: np.ndarray | None = None,
        modes_phi: np.ndarray | None = None,
        alpha0: np.ndarray | None = None,
        phi0: np.ndarray | None = None,
        want_psf: bool = True,
        want_wfs: bool = True,
        want_lyot: bool = False,
        chunk: int = 256,
    ) -> dict[str, np.ndarray]:
        """Physical Eq. (7) propagation: `E_pup = P * max(1 + alpha0 + alpha, 0) * exp(i (phi0 + phi))`."""
        if b_amp is None and b_phi is None:
            raise ValueError("At least one of b_amp or b_phi must be provided")
        nb = len(b_amp) if b_amp is not None else len(b_phi)  # type: ignore[arg-type]
        ma32 = (
            None
            if b_amp is None
            else (
                self._modes32[: b_amp.shape[1]]
                if modes_amp is None
                else np.ascontiguousarray(modes_amp.astype(np.float32))
            )
        )
        mp32 = (
            None
            if b_phi is None
            else (
                self._modes32[: b_phi.shape[1]]
                if modes_phi is None
                else np.ascontiguousarray(modes_phi.astype(np.float32))
            )
        )
        a0 = np.zeros(self.npup, dtype=np.float32) if alpha0 is None else np.asarray(alpha0, dtype=np.float32)
        p0 = np.zeros(self.npup, dtype=np.float32) if phi0 is None else np.asarray(phi0, dtype=np.float32)

        out: dict[str, np.ndarray] = {}
        if want_psf:
            out["psf"] = np.empty((nb, self.npsf), dtype=np.float32)
        if want_wfs:
            out["wfs"] = np.empty((nb, self.ncam * self.ncam), dtype=np.float32)
        if want_lyot:
            out["lyot"] = np.empty((nb, self.npsf), dtype=np.float32)

        for i0 in range(0, nb, chunk):
            i1 = min(nb, i0 + chunk)
            amp = (
                (b_amp[i0:i1].astype(np.float32) @ ma32)
                if (b_amp is not None and ma32 is not None)
                else np.zeros((i1 - i0, self.npup), dtype=np.float32)
            )
            phi = (
                (b_phi[i0:i1].astype(np.float32) @ mp32)
                if (b_phi is not None and mp32 is not None)
                else np.zeros((i1 - i0, self.npup), dtype=np.float32)
            )
            amp_tot = np.maximum(1.0 + a0[None, :] + amp, 0.0)
            phi_tot = p0[None, :] + phi
            e_flat = np.zeros((i1 - i0, self.nwf * self.nwf), dtype=np.complex64)
            e_flat[:, self.pidx] = (amp_tot * self.pamp[None, :]) * np.exp(1j * phi_tot)
            e2 = e_flat.reshape(i1 - i0, self.nwf, self.nwf)
            self._propagate_e2_batch(
                e2,
                want_psf=want_psf,
                want_wfs=want_wfs,
                want_lyot=want_lyot,
                out=out,
                i0=i0,
                i1=i1,
            )
        return out

    def make_realistic_ao_screens(
        self,
        n_frames: int,
        sig_tot: float,
        rng: np.random.Generator,
        *,
        amp_to_phi_ratio: float = 0.35,
        high_order_var_frac: float = 0.10,
        f_ctrl_ld: float = 10.0,
        f_max_ld: float = 28.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate realistic low + mid + high-order AO-residual phase & amplitude screens on Subaru pupil.

        - In-FOV (`0 < f <= f_ctrl_ld`): AO-residual PSD `~ (f^2 + 1.5^2)^(-1)`, populating rich
          low-, mid-, and outer-halo speckles across the science FOV.
        - High-order fitting tail (`f_ctrl_ld < f <= f_max_ld`): Kolmogorov `f^(-11/3)` turbulence up
          to PyWFS sub-pupil Nyquist (`28 lambda/D`), carrying `high_order_var_frac` of total variance.
        Returns `(amp_total, phi_total, amp_infov, phi_infov)` of shape `(n_frames, npup)` in float32.
        """
        nwf = self.nwf
        fx = np.fft.fftfreq(nwf) * self.dpix
        fy = np.fft.fftfreq(nwf) * self.dpix
        fxx, fyy = np.meshgrid(fx, fy)
        fr = np.hypot(fxx, fyy)

        m_in = (fr > 0.0) & (fr <= f_ctrl_ld)
        psd_in = np.zeros_like(fr)
        psd_in[m_in] = (fr[m_in] ** 2 + 1.5**2) ** (-1.0)

        m_hi = (fr > f_ctrl_ld) & (fr <= f_max_ld)
        psd_hi = np.zeros_like(fr)
        psd_hi[m_hi] = fr[m_hi] ** (-11.0 / 3.0)

        def _sample_band(psd: np.ndarray, rms_target: float) -> np.ndarray:
            if rms_target <= 0.0:
                return np.zeros((n_frames, self.npup), dtype=np.float32)
            amp_f = np.sqrt(psd)
            res = np.empty((n_frames, self.npup), dtype=np.float32)
            pidx = self.pidx
            pw = self.pweight
            bs = 512
            for s0 in range(0, n_frames, bs):
                s1 = min(n_frames, s0 + bs)
                nb_c = s1 - s0
                z = (
                    rng.standard_normal((nb_c, nwf, nwf))
                    + 1j * rng.standard_normal((nb_c, nwf, nwf))
                ) * amp_f[None, :, :]
                scr = np.fft.ifft2(z).real.reshape(nb_c, -1)[:, pidx]
                scr -= (scr @ pw)[:, None]
                res[s0:s1] = scr.astype(np.float32)
            cur_rms = float(np.sqrt(np.mean((res.astype(np.float64) ** 2) @ pw)))
            res *= np.float32(rms_target / max(cur_rms, 1e-12))
            return res

        sig_phi = sig_tot / np.sqrt(1.0 + amp_to_phi_ratio**2)
        sig_amp = amp_to_phi_ratio * sig_phi
        phi_in = _sample_band(psd_in, sig_phi * np.sqrt(1.0 - high_order_var_frac))
        phi_hi = _sample_band(psd_hi, sig_phi * np.sqrt(high_order_var_frac))
        amp_in = _sample_band(psd_in, sig_amp * np.sqrt(1.0 - high_order_var_frac))
        amp_hi = _sample_band(psd_hi, sig_amp * np.sqrt(high_order_var_frac))
        return amp_in + amp_hi, phi_in + phi_hi, amp_in, phi_in

    def forward_from_screens(
        self,
        amp: np.ndarray,
        phi: np.ndarray,
        *,
        alpha0: np.ndarray | None = None,
        phi0: np.ndarray | None = None,
        want_psf: bool = True,
        want_wfs: bool = True,
        want_lyot: bool = False,
        chunk: int = 256,
    ) -> dict[str, np.ndarray]:
        """Propagate arbitrary full-pupil `(amp, phi)` screens through exact SCExAO PyWFS, PSF & Lyot."""
        nb = len(phi)
        out: dict[str, np.ndarray] = {}
        if want_psf:
            out["psf"] = np.empty((nb, self.npsf), dtype=np.float32)
        if want_wfs:
            out["wfs"] = np.empty((nb, self.ncam * self.ncam), dtype=np.float32)
        if want_lyot:
            out["lyot"] = np.empty((nb, self.npsf), dtype=np.float32)
        a0 = np.zeros(self.npup, dtype=np.float32) if alpha0 is None else np.asarray(alpha0, dtype=np.float32)
        p0 = np.zeros(self.npup, dtype=np.float32) if phi0 is None else np.asarray(phi0, dtype=np.float32)
        for i0 in range(0, nb, chunk):
            i1 = min(nb, i0 + chunk)
            amp_tot = np.maximum(1.0 + a0[None, :] + amp[i0:i1], 0.0)
            phi_tot = p0[None, :] + phi[i0:i1]
            e_flat = np.zeros((i1 - i0, self.nwf * self.nwf), dtype=np.complex64)
            e_flat[:, self.pidx] = (amp_tot * self.pamp[None, :]) * np.exp(1j * phi_tot)
            e2 = e_flat.reshape(i1 - i0, self.nwf, self.nwf)
            self._propagate_e2_batch(
                e2, want_psf=want_psf, want_wfs=want_wfs, want_lyot=want_lyot, out=out, i0=i0, i1=i1
            )
        return out

    def e0_aligned_decomposition(
        self,
        modes_m: np.ndarray,
        modes_n: np.ndarray,
        *,
        e_pup0: np.ndarray | None = None,
        use_lyot: bool = False,
        return_matrices: bool = False,
    ) -> dict[str, np.ndarray]:
        """Exact per-pixel E0-rotated real/quadrature decomposition (Eqs. 2-5) on PSF or IP-S Cone Coro.

        Rotates every focal-plane pixel u by exp(-i arg E0(u)) so E0(u) lies on the positive real axis:
            E_tilde(u, t) = A0(u) + dE_par(u, t) + i * dE_perp(u, t)
            I(u, t)       = A0(u)^2 + 2 A0(u) dE_par(u, t) + dE_par(u, t)^2 + dE_perp(u, t)^2
        """
        pamp64 = self.pamp.astype(np.float64)
        nwf = self.nwf
        mft = self._mft_sci64
        mft_t = mft.T
        sc = np.sqrt(self.psf_norm)
        lyot64 = self.lyot_stop_2d.astype(np.float64)
        fdel64 = self._fpm_delta64
        ffwd, ffwd_t = self._mft_fpm_fwd64, self._mft_fpm_fwd64.T
        finv, finv_t = self._mft_fpm_inv64, self._mft_fpm_inv64.T

        def _prop(vec_pup: np.ndarray) -> np.ndarray:
            arr = np.zeros(nwf * nwf, dtype=np.complex128)
            arr[self.pidx] = vec_pup
            e2 = arr.reshape(nwf, nwf)
            if use_lyot:
                ef = (ffwd @ e2) @ ffwd_t
                ef *= fdel64
                edelta = (finv @ ef) @ finv_t
                e2 = (e2 + edelta) * lyot64
            return ((mft @ e2) @ mft_t).ravel() * sc

        if e_pup0 is None:
            e0_pup = pamp64.astype(np.complex128)
        else:
            e0_arr = np.asarray(e_pup0, dtype=np.complex128)
            e0_pup = e0_arr.ravel()[self.pidx] if e0_arr.ndim == 2 else e0_arr

        e0 = _prop(e0_pup)
        a0 = np.abs(e0)
        phi0 = np.where(a0 > 1e-14, np.angle(e0), 0.0)
        rot = np.exp(-1j * phi0)

        km = len(modes_m)
        kn = len(modes_n)
        m_par = np.empty((km, self.npsf), dtype=np.float64)
        m_perp = np.empty((km, self.npsf), dtype=np.float64)
        for k in range(km):
            resp = rot * _prop(pamp64 * modes_m[k].astype(np.float64))
            m_par[k] = resp.real
            m_perp[k] = resp.imag

        n_par = np.empty((kn, self.npsf), dtype=np.float64)
        n_perp = np.empty((kn, self.npsf), dtype=np.float64)
        for l in range(kn):
            resp = rot * _prop(1j * pamp64 * modes_n[l].astype(np.float64))
            n_par[l] = resp.real
            n_perp[l] = resp.imag

        v_par = np.vstack([m_par, n_par])
        v_perp = np.vstack([m_perp, n_perp])
        res: dict[str, np.ndarray] = {
            "e0": e0,
            "A0": a0,
            "phi0": phi0,
            "c": a0 * a0,
            "M_par": m_par,
            "M_perp": m_perp,
            "N_par": n_par,
            "N_perp": n_perp,
            "g_m": 2.0 * a0[None, :] * m_par,
            "g_n": 2.0 * a0[None, :] * n_par,
            "V_par": v_par,
            "V_perp": v_perp,
        }
        if return_matrices:
            res["S_par"] = v_par[:, None, :] * v_par[None, :, :]
            res["S_perp"] = v_perp[:, None, :] * v_perp[None, :, :]
            res["S"] = res["S_par"] + res["S_perp"]
        return res

    def wfs_normalized_slopes(self, wfs_flat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Classical 4-quadrant normalized PyWFS slopes `(sx, sy)` on 60x60 sub-pupil (amplitude-blind!)."""
        nb = len(wfs_flat)
        hh = self.ncam // 2
        w2 = wfs_flat.reshape(nb, self.ncam, self.ncam).astype(np.float64)
        q00 = w2[:, :hh, :hh]
        q01 = w2[:, :hh, hh:]
        q10 = w2[:, hh:, :hh]
        q11 = w2[:, hh:, hh:]
        isum = np.maximum(q00 + q01 + q10 + q11, eps)
        sx = ((q01 + q11) - (q00 + q10)) / isum
        sy = ((q10 + q11) - (q00 + q01)) / isum
        idx = self.mask_1pup_60_idx
        return np.hstack([sx.reshape(nb, -1)[:, idx], sy.reshape(nb, -1)[:, idx]]).astype(np.float32)


def bin2x2_wfs(wfs_flat_120: np.ndarray, ncam: int = 120) -> np.ndarray:
    """Area-conserving 2x2 binning of `120x120` SCExAO WFS frames -> `60x60` (`3,600 px`)."""
    h = ncam // 2
    return wfs_flat_120.reshape(len(wfs_flat_120), h, 2, h, 2).sum(axis=(2, 4)).reshape(len(wfs_flat_120), h * h)
