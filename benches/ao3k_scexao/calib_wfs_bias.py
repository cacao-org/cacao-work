#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
#
# SPDX-License-Identifier: LGPL-3.0-or-later
"""DM-poke calibration helper for acquireWFSim dynamic unmodulated-PyWFS bias compensation.

Implements the empirical calibration for the outer diffraction-cross projection
estimator (E2) and pixel-space dynamic reference blending in ``acquireWFSim.c``:

1. ``make-pokes`` builds a zero-mean cube of ``8 * n_seeds`` smooth high-order
   Fourier DM poke maps (k in ``[k_min, k_max]`` c/D across the full actuator
   grid, free of step discontinuities at the central obstruction or outer rim,
   smoothly orthogonalized against Z1..Z15, and paired under all 8 exact
   antithetic + dihedral mirror symmetries ``{+/-1} x {id, fx, fy, fxy}``).
   Static force-driven plate DM stiffness (``plate_k2``, ``plate_k4``) and
   Gaussian actuator influence-function roll-off (``if_coupling``) are included
   when scaling to target optical OPD RMS ``sig_opd_nm``.
2. ``compute-templates`` takes the flat (``i0``) and poke-averaged (``ical``)
   unclipped dark-subtracted ``imWFS0`` frames and computes:
     - ``wfsref_full.fits``  : I_0 / sum(I_0) over the full WFS detector
     - ``wfsbias_in.fits``   : zero-sum inside-mask bias template per unit (1 - S)
     - ``wfsbias_out.fits``  : outside-mask diffraction-cross matched filter
                               (strictly disjoint from ``wfsmask``)
     - ``wfsbias_meta.json`` : calibration diagnostics (f_out, Z4/Z11 bias, parity)
3. ``orth-template`` projects ``wfsbias_in.fits`` onto the orthogonal complement
   of an auxiliary detector-space linear filter bank (e.g. Stage-1 ``petal_wfs_M``)
   while preserving exact ``wfsmask`` support and zero sum.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from astropy.io import fits


def _pupil_geometry(
    ny: int, nx: int, pup_diam_act: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (ux, uy, rr, pup_mask) on the DM grid for Subaru annulus (0.307..0.98)."""
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    cx = 0.5 * (nx - 1.0)
    cy = 0.5 * (ny - 1.0)
    rad = max(1.0, 0.5 * pup_diam_act)
    ux = (xx - cx) / rad
    uy = (yy - cy) / rad
    rr = np.hypot(ux, uy)
    pup = (rr >= 0.307) & (rr <= 0.98)
    return ux, uy, rr, pup


def _zernike_basis_15_full(ux: np.ndarray, uy: np.ndarray, rr: np.ndarray) -> np.ndarray:
    """Return (15, ny, nx) array of smooth Noll Zernikes Z1..Z15 on the full DM grid."""
    x = ux
    y = uy
    r = rr
    r2 = r * r
    r3 = r2 * r
    r4 = r2 * r2
    th = np.arctan2(y, x)
    return np.stack([
        np.ones_like(r),                                            # Z1  piston
        2.0 * x,                                                    # Z2  tip
        2.0 * y,                                                    # Z3  tilt
        math.sqrt(3.0) * (2.0 * r2 - 1.0),                          # Z4  defocus
        math.sqrt(6.0) * r2 * np.sin(2.0 * th),                     # Z5  astig 45
        math.sqrt(6.0) * r2 * np.cos(2.0 * th),                     # Z6  astig 0
        math.sqrt(8.0) * (3.0 * r3 - 2.0 * r) * np.sin(th),         # Z7  coma y
        math.sqrt(8.0) * (3.0 * r3 - 2.0 * r) * np.cos(th),         # Z8  coma x
        math.sqrt(8.0) * r3 * np.sin(3.0 * th),                     # Z9  trefoil y
        math.sqrt(8.0) * r3 * np.cos(3.0 * th),                     # Z10 trefoil x
        math.sqrt(5.0) * (6.0 * r4 - 6.0 * r2 + 1.0),               # Z11 spherical
        math.sqrt(10.0) * (4.0 * r4 - 3.0 * r2) * np.cos(2.0 * th), # Z12 2nd astig 0
        math.sqrt(10.0) * (4.0 * r4 - 3.0 * r2) * np.sin(2.0 * th), # Z13 2nd astig 45
        math.sqrt(10.0) * r4 * np.cos(4.0 * th),                    # Z14 quadrafoil 0
        math.sqrt(10.0) * r4 * np.sin(4.0 * th),                    # Z15 quadrafoil 45
    ], axis=0)


def _dm_optical_surface(u: np.ndarray, k2: float, k4: float, if_coupling: float) -> np.ndarray:
    """Apply static plate PDE stiffness and Gaussian actuator influence-function MTF."""
    ny, nx = u.shape
    fx = np.fft.rfftfreq(nx)[None, :]
    fy = np.fft.fftfreq(ny)[:, None]
    h = np.ones((ny, fx.shape[1]), dtype=np.float64)
    if k2 > 0.0 or k4 > 0.0:
        q2 = 4.0 * (np.sin(math.pi * fx) ** 2 + np.sin(math.pi * fy) ** 2)
        h /= (1.0 + k2 * q2 + k4 * (q2 * q2))
    if 0.005 <= if_coupling <= 0.45:
        alpha = -math.log(if_coupling)
        h *= np.exp(-(math.pi * math.pi / alpha) * (fx * fx + fy * fy))
    return np.fft.irfft2(np.fft.rfft2(u) * h, s=(ny, nx))


def cmd_make_pokes(args: argparse.Namespace) -> int:
    if args.cm_dm and os.path.isfile(args.cm_dm):
        cm_dm = np.asarray(fits.getdata(args.cm_dm), dtype=np.float64)
        if cm_dm.ndim != 3:
            raise SystemExit(f"Expected 3D CMmodesDM cube, got shape {cm_dm.shape}")
        _, ny, nx = cm_dm.shape
    else:
        ny, nx = int(args.dmy), int(args.dmx)

    ux, uy, rr, pup = _pupil_geometry(ny, nx, args.pup_diam_act)
    z15_full = _zernike_basis_15_full(ux, uy, rr)  # (15, ny, nx)
    z15_pup = z15_full[:, pup].T                    # (N_pup, 15)
    pinv_z15 = np.linalg.pinv(z15_pup)              # (15, N_pup)

    # Smooth Fourier high-order band-pass filter on the DM grid: k in [k_min, k_max] c/D
    fx = np.fft.rfftfreq(nx)[None, :]
    fy = np.fft.fftfreq(ny)[:, None]
    k_cd = np.hypot(fx, fy) * float(args.pup_diam_act)
    nyq_cd = 0.48 * float(args.pup_diam_act)
    k_min = float(args.k_min)
    k_max = min(float(args.k_max), nyq_cd)
    band = (k_cd >= k_min) & (k_cd <= k_max)
    amp_spec = np.where(band, np.maximum(k_cd, 1.0) ** (-1.0), 0.0)
    # Pre-compensate DM static transfer function slightly inside passband so the
    # optical surface keeps a clean high-order PSD without clipping actuator stroke.
    if args.plate_k2 > 0.0 or args.plate_k4 > 0.0:
        q2 = 4.0 * (np.sin(math.pi * fx) ** 2 + np.sin(math.pi * fy) ** 2)
        h_plate = 1.0 / (1.0 + args.plate_k2 * q2 + args.plate_k4 * (q2 * q2))
        amp_spec = amp_spec / np.maximum(h_plate, 0.25)

    # Smooth cosine edge taper outside r > 1.05 (keeps CO r=0.307 & rim r=0.98 C^inf smooth!)
    taper = np.where(
        rr <= 1.05,
        1.0,
        np.where(rr >= 1.18, 0.0, 0.5 * (1.0 + np.cos(math.pi * (rr - 1.05) / 0.13))),
    )

    rng = np.random.default_rng(args.seed)
    n_seeds = max(4, int(args.n_seeds))
    n_pokes = 8 * n_seeds
    cube = np.zeros((n_pokes, ny, nx), dtype=np.float32)

    opd_rms_list = []
    cmd_peak_list = []
    for k in range(n_seeds):
        re = rng.standard_normal(amp_spec.shape)
        im = rng.standard_normal(amp_spec.shape)
        spec = (re + 1j * im) * amp_spec
        u = np.fft.irfft2(spec, s=(ny, nx))
        # Smoothly remove any residual Z1..Z15 on the pupil without introducing boundary jumps
        coeff = pinv_z15 @ u[pup]
        u = (u - np.tensordot(coeff, z15_full, axes=(0, 0))) * taper
        w = _dm_optical_surface(u, args.plate_k2, args.plate_k4, args.if_coupling)
        w_p = w[pup] - float(np.mean(w[pup]))
        opd_rms_nm = 2000.0 * float(np.sqrt(np.mean(w_p * w_p)))
        if opd_rms_nm < 1e-6:
            continue
        scale = float(args.sig_opd_nm) / opd_rms_nm
        u_sc = u * scale
        peak_um = float(np.max(np.abs(u_sc)))
        if peak_um > args.max_cmd_um:
            clip_fac = args.max_cmd_um / peak_um
            u_sc *= clip_fac
            opd_rms_list.append(float(args.sig_opd_nm) * clip_fac)
            cmd_peak_list.append(args.max_cmd_um)
        else:
            opd_rms_list.append(float(args.sig_opd_nm))
            cmd_peak_list.append(peak_um)

        # Emit all 8 exact dihedral + antithetic partners -> 0% LR/TB MC speckle asymmetry
        u32 = u_sc.astype(np.float32)
        base = 8 * k
        cube[base + 0] = u32
        cube[base + 1] = -u32
        cube[base + 2] = u32[:, ::-1]
        cube[base + 3] = -u32[:, ::-1]
        cube[base + 4] = u32[::-1, :]
        cube[base + 5] = -u32[::-1, :]
        cube[base + 6] = u32[::-1, ::-1]
        cube[base + 7] = -u32[::-1, ::-1]

    eff_sig_nm = float(np.mean(opd_rms_list)) if opd_rms_list else float(args.sig_opd_nm)
    phi_rad = 2.0 * math.pi * (eff_sig_nm * 1e-3) / float(args.lam_um)
    a_cal = 1.0 - math.exp(-(phi_rad * phi_rad))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(cube)
    hdu.header["ACAL"] = (round(a_cal, 8), "Expected 1-S = 1-exp(-sig_phi^2)")
    hdu.header["SIGOPDNM"] = (round(eff_sig_nm, 4), "Target optical OPD RMS [nm]")
    hdu.header["LAMUM"] = (float(args.lam_um), "PyWFS wavelength [um]")
    hdu.header["NSEEDS"] = (n_seeds, "Random seeds (x8 symmetries)")
    hdu.header["NPOKES"] = (n_pokes, "Total DM poke frames")
    hdu.header["KMINCD"] = (k_min, "Min spatial freq [c/D]")
    hdu.header["KMAXCD"] = (k_max, "Max spatial freq [c/D]")
    hdu.header["IFCOUPL"] = (float(args.if_coupling), "Gaussian DM IF coupling")
    hdu.header["PLATEK2"] = (float(args.plate_k2), "DM plate tension k2")
    hdu.header["PLATEK4"] = (float(args.plate_k4), "DM plate bending k4")
    hdu.writeto(out_path, overwrite=True)

    print(f"{n_pokes} {a_cal:.8f} {eff_sig_nm:.2f} {max(cmd_peak_list) if cmd_peak_list else 0.0:.4f}")
    return 0


def cmd_compute_templates(args: argparse.Namespace) -> int:
    i0 = np.asarray(fits.getdata(args.i0), dtype=np.float64)
    ical = np.asarray(fits.getdata(args.ical), dtype=np.float64)
    wfsmask = np.asarray(fits.getdata(args.wfsmask), dtype=np.float64)
    if i0.shape != ical.shape or i0.shape != wfsmask.shape:
        raise SystemExit(
            f"Shape mismatch: i0={i0.shape}, ical={ical.shape}, wfsmask={wfsmask.shape}"
        )

    msk = wfsmask > 0.5
    npix = i0.size
    a_cal = float(args.a_cal)
    if a_cal <= 1e-6:
        raise SystemExit(f"Invalid a_cal={a_cal}")

    sum0_full = float(np.sum(i0))
    sumc_full = float(np.sum(ical))
    if sum0_full <= 1e-9 or sumc_full <= 1e-9:
        raise SystemExit(f"Non-positive full-frame flux: sum0={sum0_full}, sumc={sumc_full}")

    i0_full = i0 / sum0_full
    ical_full = ical / sumc_full

    norm_off = float(args.normfloor) * float(npix)
    sum0_in = float(np.sum(i0[msk]))
    sumc_in = float(np.sum(ical[msk]))
    if sum0_in <= 1e-9 or sumc_in <= 1e-9:
        raise SystemExit(f"Non-positive inside-mask flux: sum0_in={sum0_in}, sumc_in={sumc_in}")

    i0_in = np.where(msk, i0 / (sum0_in + norm_off), 0.0)
    ical_in = np.where(msk, ical / (sumc_in + norm_off), 0.0)

    f_out_0 = float(np.sum(i0_full[~msk]))
    f_out_cal = float(np.sum(ical_full[~msk]))
    df_out = f_out_0 - f_out_cal

    bias_in = np.where(msk, (ical_in - i0_in) / a_cal, 0.0)
    # Enforce exact zero-sum inside mask so acquireWFSim wfsrefc normalization preserves linear scale
    bias_in[msk] -= float(np.mean(bias_in[msk]))

    d_out_raw = np.where(~msk, (ical_full - i0_full) / a_cal, 0.0)
    max_abs_out = float(np.max(np.abs(d_out_raw))) if np.any(~msk) else 0.0
    if max_abs_out > 1e-12:
        out_sel = (~msk) & (np.abs(d_out_raw) >= float(args.out_thresh_rel) * max_abs_out)
        d_out = np.where(out_sel, d_out_raw, 0.0)
    else:
        out_sel = np.zeros_like(msk)
        d_out = np.zeros_like(i0_full)

    d_out_norm2 = float(np.sum(d_out * d_out))
    active = (d_out_norm2 > 1e-18) and (f_out_0 > 0.01) and (df_out > 1e-4)
    if active:
        bias_out = d_out / d_out_norm2
        alpha_check = float(np.sum((ical_full - i0_full) * bias_out))
    else:
        bias_out = np.zeros_like(i0_full)
        bias_in = np.zeros_like(i0_full)
        alpha_check = 0.0

    bi_norm = float(np.linalg.norm(bias_in))
    asym_lr = float(np.linalg.norm(bias_in - bias_in[:, ::-1]) / bi_norm) if bi_norm > 1e-12 else 0.0
    asym_tb = float(np.linalg.norm(bias_in - bias_in[::-1, :]) / bi_norm) if bi_norm > 1e-12 else 0.0

    # Optional modal/Zernike diagnostic of calibrated inside-mask bias template
    z4_nm = None
    z11_nm = None
    if args.cm_wfs and args.cm_dm and os.path.isfile(args.cm_wfs) and os.path.isfile(args.cm_dm):
        cm_wfs = np.asarray(fits.getdata(args.cm_wfs), dtype=np.float64)
        cm_dm = np.asarray(fits.getdata(args.cm_dm), dtype=np.float64)
        if cm_wfs.ndim == 3 and cm_dm.ndim == 3 and cm_wfs.shape[0] == cm_dm.shape[0]:
            m_use = min(cm_wfs.shape[0], 64)
            w_sub = cm_wfs[:m_use] * msk[None, :, :]
            denom = np.sum(w_sub * w_sub, axis=(1, 2))
            num = np.sum(w_sub * bias_in[None, :, :], axis=(1, 2))
            c_m = np.where(denom > 1e-24, num / denom, 0.0)
            dm_map = np.tensordot(c_m, cm_dm[:m_use], axes=(0, 0))
            dm_opt = _dm_optical_surface(dm_map, args.plate_k2, args.plate_k4, args.if_coupling)
            ux, uy, rr, pup = _pupil_geometry(dm_opt.shape[0], dm_opt.shape[1], args.pup_diam_act)
            z15_pup = _zernike_basis_15_full(ux, uy, rr)[:, pup].T
            z_coeff, *_ = np.linalg.lstsq(z15_pup, 2000.0 * dm_opt[pup], rcond=None)
            z4_nm = float(z_coeff[3])   # Z4 defocus [nm RMS per unit (1 - S)]
            z11_nm = float(z_coeff[10]) # Z11 primary spherical [nm RMS per unit (1 - S)]

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fits.writeto(out_dir / "wfsref_full.fits", i0_full.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "wfsbias_in.fits", bias_in.astype(np.float32), overwrite=True)
    fits.writeto(out_dir / "wfsbias_out.fits", bias_out.astype(np.float32), overwrite=True)

    meta = {
        "active": bool(active),
        "a_cal": a_cal,
        "alpha_check": alpha_check,
        "f_out_0": f_out_0,
        "f_out_cal": f_out_cal,
        "df_out": df_out,
        "n_pix_mask": int(np.sum(msk)),
        "n_pix_out_active": int(np.sum(out_sel)),
        "bias_in_l2": bi_norm,
        "bias_out_l2": float(np.sqrt(np.sum(bias_out * bias_out))),
        "bias_in_asym_lr": asym_lr,
        "bias_in_asym_tb": asym_tb,
        "z4_nm_per_alpha": z4_nm,
        "z11_nm_per_alpha": z11_nm,
    }
    (out_dir / "wfsbias_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    z_str = ""
    if z4_nm is not None and z11_nm is not None:
        z_str = f", Z4={z4_nm:+.1f} nm/(1-S), Z11={z11_nm:+.1f} nm/(1-S)"
    print(
        f"active={int(active)} f_out={100.0*f_out_0:.2f}%->{100.0*f_out_cal:.2f}% "
        f"(df={100.0*df_out:+.2f}%), a_cal={a_cal:.3f}, n_out={meta['n_pix_out_active']}, "
        f"asym=({asym_lr:.3f},{asym_tb:.3f}){z_str}"
    )
    return 0


def cmd_orth_template(args: argparse.Namespace) -> int:
    """Orthogonalize wfsbias_in against auxiliary detector filter bank (e.g. petal_wfs_M)."""
    bi = np.asarray(fits.getdata(args.bias_in), dtype=np.float64)
    msk = np.asarray(fits.getdata(args.wfsmask), dtype=np.float64) > 0.5
    basis = np.asarray(fits.getdata(args.basis), dtype=np.float64)
    npix = bi.size
    if basis.ndim == 2 and basis.shape[0] == npix:
        M = basis.copy()
    elif basis.ndim == 2 and basis.shape[1] == npix:
        M = basis.T.copy()
    elif basis.ndim == 3 and basis.shape[1:] == bi.shape:
        M = basis.reshape(basis.shape[0], npix).T.copy()
    else:
        raise SystemExit(f"Incompatible basis shape {basis.shape} for image {bi.shape}")

    # Restrict basis to active wfsmask pixels and augment with constant vector so both
    # M^T @ bi == 0 AND sum(bi[msk]) == 0 are enforced simultaneously!
    m_flat = msk.ravel()
    M_msk = M[m_flat, :]
    ones = np.ones((int(np.sum(m_flat)), 1), dtype=np.float64)
    A = np.hstack([ones, M_msk])
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    keep = s > (1e-10 * s[0])
    Q = U[:, keep]

    v = bi.ravel()[m_flat]
    v_orth = v - Q @ (Q.T @ v)
    out = np.zeros_like(bi)
    out.ravel()[m_flat] = v_orth

    rel_delta = float(np.linalg.norm(out - bi) / (np.linalg.norm(bi) + 1e-30))
    res_max = float(np.max(np.abs(M.T @ out.ravel())))
    fits.writeto(args.out, out.astype(np.float32), overwrite=True)
    print(f"orth_cols={M.shape[1]} rel_delta={rel_delta:.4f} max_proj={res_max:.2e}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mk = sub.add_parser("make-pokes", help="Generate 8-fold symmetric high-order Fourier DM poke cube")
    p_mk.add_argument("--cm-dm", default="", help="Path to CMmodesDM.fits (used for DM dimensions)")
    p_mk.add_argument("--dmx", type=int, default=64, help="DM X size (if --cm-dm omitted)")
    p_mk.add_argument("--dmy", type=int, default=64, help="DM Y size (if --cm-dm omitted)")
    p_mk.add_argument("--dmmask", default="", help="Optional unused compatibility arg")
    p_mk.add_argument("--pup-diam-act", type=float, required=True, help="Pupil diameter in actuators")
    p_mk.add_argument("--lam-um", type=float, required=True, help="PyWFS effective wavelength [um]")
    p_mk.add_argument("--sig-opd-nm", type=float, required=True, help="Target optical pupil OPD RMS [nm]")
    p_mk.add_argument("--if-coupling", type=float, default=0.10, help="Gaussian DM influence coupling")
    p_mk.add_argument("--plate-k2", type=float, default=0.0, help="Static DM plate tension stiffness k2")
    p_mk.add_argument("--plate-k4", type=float, default=0.0, help="Static DM plate bending stiffness k4")
    p_mk.add_argument("--n-seeds", type=int, default=16, help="Independent random seeds (8 pokes each)")
    p_mk.add_argument("--k-min", type=float, default=8.0, help="Min spatial frequency [c/D]")
    p_mk.add_argument("--k-max", type=float, default=16.0, help="Max spatial frequency [c/D]")
    p_mk.add_argument("--max-cmd-um", type=float, default=3.0, help="Safety clip on peak DM cmd [um]")
    p_mk.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_mk.add_argument("--out", required=True, help="Output 3D FITS poke cube path")

    p_ct = sub.add_parser("compute-templates", help="Compute wfsref_full/wfsbias_in/wfsbias_out FITS")
    p_ct.add_argument("--i0", required=True, help="Flat unclipped imWFS0 FITS")
    p_ct.add_argument("--ical", required=True, help="Poke-averaged unclipped imWFS0 FITS")
    p_ct.add_argument("--wfsmask", required=True, help="WFS mask FITS")
    p_ct.add_argument("--a-cal", type=float, required=True, help="Calibrated 1 - S value")
    p_ct.add_argument("--normfloor", type=float, default=0.001, help="acquireWFSim WFSnormfloor")
    p_ct.add_argument("--out-thresh-rel", type=float, default=0.005, help="Relative threshold on |d_out|")
    p_ct.add_argument("--cm-wfs", default="", help="Optional CMmodesWFS.fits for Z4/Z11 diagnostics")
    p_ct.add_argument("--cm-dm", default="", help="Optional CMmodesDM.fits for Z4/Z11 diagnostics")
    p_ct.add_argument("--pup-diam-act", type=float, default=46.0, help="Pupil diameter in actuators")
    p_ct.add_argument("--if-coupling", type=float, default=0.10, help="Gaussian DM influence coupling")
    p_ct.add_argument("--plate-k2", type=float, default=0.0, help="Static DM plate tension stiffness k2")
    p_ct.add_argument("--plate-k4", type=float, default=0.0, help="Static DM plate bending stiffness k4")
    p_ct.add_argument("--outdir", required=True, help="Output directory for template FITS & metadata")

    p_or = sub.add_parser("orth-template", help="Orthogonalize wfsbias_in against auxiliary filter bank")
    p_or.add_argument("--bias-in", required=True, help="Input wfsbias_in.fits")
    p_or.add_argument("--wfsmask", required=True, help="WFS mask FITS")
    p_or.add_argument("--basis", required=True, help="Filter bank FITS (e.g. petal_wfs_M.fits)")
    p_or.add_argument("--out", required=True, help="Output orthogonalized wfsbias_in.fits")

    args = parser.parse_args()
    if args.cmd == "make-pokes":
        return cmd_make_pokes(args)
    if args.cmd == "compute-templates":
        return cmd_compute_templates(args)
    if args.cmd == "orth-template":
        return cmd_orth_template(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
