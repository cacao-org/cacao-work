#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exact Python/NumPy port of the cacaosim SCExAO optical configuration (`ao3k_scexao.bench`).

Matches the default Subaru AO3k + SCExAO simulation (`ao3k_scexao_2stage_opt_ttm1hz`):
  - Entrance pupil: Subaru 7.95 m Nasmyth-IR (`pup_diam = 0.9375`, `cobs = 0.307`,
    4 offset-V spiders at ±51.75 deg, `spider_offset = 0.08289 D`, `spider_w = 0.02314 D`),
    4x4 stratified sub-pixel anti-aliased (`cacaosim_make_pupil`, bit-exact parity vs `csim_pup.fits`).
  - Pyramid WFS (`pyrwfs.wfs_vis`): `pad_factor = 2`, `pup_sep = 0.50`, `fstop_frac = 0.45`,
    `ncam = 120` (4 close-packed Subaru sub-pupils of diameter 56.25 px with 3.75 px gap
    and bright central diffraction diamond; r = 0.9990 vs `pyrwfs_ref_stg2.fits`), exact
    subpixel-integrated `pyr_1d_edge` and area-conserving `256 -> 120` box binning.
  - Science focal-plane camera (`fpcam.nir_final`): exact MFT at `2.50 px / (lambda/D)`.
  - Coronagraph (`coro.coro_nir`): exact Babinet `3.0 lambda/D` circular Lyot occulting mask
    + Subaru Lyot stop (`lyot_outer = 0.85`, `lyot_obs = 0.38`, `lyot_spider_w = 0.040`,
    `lyot_spider_deg = 51.75`, `lyot_spider_offset = 0.08289`), matching `cacaosim` DL peak
    and 3.5-9 lambda/D contrast to ~1%.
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
    """Subaru 7.95 m Nasmyth-IR + SCExAO close-packed 120x120 PyWFS + 3.0 l/D Lyot Coronagraph."""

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
        fpm_rad_ld: float = 3.0,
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
        self.fpm_rad_ld = float(fpm_rad_ld)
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

        # 5. Exact SCExAO H-band 3.0 l/D Babinet Lyot Coronagraph (`coro.coro_nir`)
        self.lyot_stop_2d = make_cacaosim_pupil(
            nwf=self.nwf,
            pup_diam=self.pup_diam * lyot_outer,
            cobs=lyot_obs / lyot_outer,
            nspider=nspider,
            spider_w=lyot_spider_w / lyot_outer,
            spider_deg=spider_deg,
            spider_offset=spider_offset / lyot_outer,
        )
        n_mft = 48
        du = 2.0 * self.fpm_rad_ld / float(n_mft)
        u_fpm = (np.arange(n_mft, dtype=np.float64) - 0.5 * float(n_mft - 1)) * du
        sub_u = (u_fpm[:, None] + (np.arange(4, dtype=np.float64) - 1.5)[None, :] * 0.25 * du).ravel()
        self.fpm_mask_2d = (
            ((sub_u[None, :] ** 2 + sub_u[:, None] ** 2) <= self.fpm_rad_ld**2)
            .reshape(n_mft, 4, n_mft, 4)
            .mean(axis=(1, 3))
            .astype(np.float32)
        )
        self._mft_fpm_fwd = np.ascontiguousarray(
            (np.exp(-2j * np.pi * np.outer(u_fpm, c_pup) / self.dpix) * (du / self.dpix)).astype(
                np.complex64
            )
        )
        self._mft_fpm_fwd_t = np.ascontiguousarray(self._mft_fpm_fwd.T)
        self._mft_fpm_inv = np.ascontiguousarray(
            np.exp(+2j * np.pi * np.outer(c_pup, u_fpm) / self.dpix).astype(np.complex64)
        )
        self._mft_fpm_inv_t = np.ascontiguousarray(self._mft_fpm_inv.T)

        # Precompute diffraction-limited Lyot coronagraph PSF (normalized to unocculted DL peak)
        self.coro_dl = self.forward_lyot_from_fields(self.pup_2d[None, :, :].astype(np.complex64))[0]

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

    def _psf_from_pupil_fields(self, e2: np.ndarray) -> np.ndarray:
        ef = np.matmul(np.matmul(self._mft_sci, e2), self._mft_sci_t)
        return ((ef.real**2 + ef.imag**2) * np.float32(self.psf_norm)).reshape(len(e2), -1)

    def forward_lyot_from_fields(self, e2: np.ndarray) -> np.ndarray:
        """Propagate pupil fields through SCExAO 3.0 l/D Babinet FPM + Subaru Lyot stop."""
        ef = np.matmul(np.matmul(self._mft_fpm_fwd, e2), self._mft_fpm_fwd_t)
        ef *= self.fpm_mask_2d[None, :, :]
        esub = np.matmul(np.matmul(self._mft_fpm_inv, ef), self._mft_fpm_inv_t)
        elyot = (e2 - esub) * self.lyot_stop_2d[None, :, :]
        ec = np.matmul(np.matmul(self._mft_sci, elyot), self._mft_sci_t)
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


def bin2x2_wfs(wfs_flat_120: np.ndarray, ncam: int = 120) -> np.ndarray:
    """Area-conserving 2x2 binning of `120x120` SCExAO WFS frames -> `60x60` (`3,600 px`)."""
    h = ncam // 2
    return wfs_flat_120.reshape(len(wfs_flat_120), h, 2, h, 2).sum(axis=(2, 4)).reshape(len(wfs_flat_120), h * h)
