# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simulation orchestrator driving real milkatmturb GPU runs in isolated /dev/shm sandboxes.

Executes `milk-fpsexec-atmturb-mkwfs` across:
  - Suite A: Multi-seed baseline Maunakea 7-layer Subaru 7.95 m (512x512) at 20 kHz & 40 kHz
  - Suite B: Spatial resolution & physical inner-scale convergence (256, 512, 1024; l0=0,5,10mm)
  - Suite C: DM spatial-cutoff (16x16..64x64) & orthonormal Zernike modal breakdown (Z2..Z66)
  - Suite D: Atmospheric physics sweep (seeing, wind speed, single-layer, dynamic wind gusts,
             outer scale L0, Fourier boiling AR(1)/AR(2), Rytov Fresnel, zenith 30 deg)
  - Suite E: Time-series traces & 2D Subaru pupil residual snapshots
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import Any

import numpy as np
from scipy.fft import irfft2, rfft2

from report_site.extractors.turbulence_model import (
    DEFAULT_TEL_DIAM_M,
    get_normalized_layers,
)

from .theory import (
    compute_atmosphere_summary,
    compute_radial_error_psd,
    evaluate_2d_frozen_flow,
    get_kolmogorov_constants,
)

EVAL_C_PATH = Path(__file__).resolve().parent / "atmturb_eval.c"
SUBARU_PUP_DIAM = 0.9375
SUBARU_COBS = 0.307

# Primary framerate grid: all divide 20 kHz with even M >= 8; high rates divide 40 kHz with M >= 10
FREQS_LOW_MID_HZ: tuple[int, ...] = (25, 50, 100, 125, 200, 250, 400, 500, 1000, 2000)
FREQS_HIGH_HZ: tuple[int, ...] = (500, 1000, 2000, 2500, 4000)
FREQS_ALL_HZ: tuple[int, ...] = (25, 50, 100, 125, 200, 250, 400, 500, 1000, 2000, 2500, 4000)


def _detect_milk_env() -> dict[str, str]:
    """Build subprocess environment with MILK_INSTALL_ROOT on PATH and LD_LIBRARY_PATH."""
    env = dict(os.environ)
    milk_root = env.get("MILK_INSTALL_ROOT") or env.get("MILK_ROOT") or ""
    if not milk_root or not Path(milk_root).is_dir():
        cand = Path("/home/guyon/src/milk/_install/milk-1.03.00")
        if cand.is_dir():
            milk_root = str(cand)
        else:
            matches = sorted(Path("/home/guyon/src/milk/_install").glob("milk-*"))
            if matches:
                milk_root = str(matches[-1])
    if milk_root:
        env["MILK_INSTALL_ROOT"] = milk_root
        env["MILK_ROOT"] = milk_root
        env["PATH"] = f"{milk_root}/bin:" + env.get("PATH", "")
        env["LD_LIBRARY_PATH"] = f"{milk_root}/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["OMP_NUM_THREADS"] = env.get("FRAMERATE_OMP_THREADS", "32")
    return env


def compile_eval_binary(bin_path: Path, env: dict[str, str]) -> Path:
    """Compile atmturb_eval.c with OpenMP & libImageStreamIO if missing or stale."""
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    if bin_path.is_file() and bin_path.stat().st_mtime >= EVAL_C_PATH.stat().st_mtime:
        return bin_path
    milk_root = env.get("MILK_INSTALL_ROOT", "/home/guyon/src/milk/_install/milk-1.03.00")
    cmd = [
        "gcc",
        "-O3",
        "-fopenmp",
        "-Wall",
        "-Wextra",
        f"-I{milk_root}/include",
        str(EVAL_C_PATH),
        f"-L{milk_root}/lib",
        f"-Wl,-rpath,{milk_root}/lib",
        "-lImageStreamIO",
        "-lm",
        "-lrt",
        "-lpthread",
        "-o",
        str(bin_path),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile atmturb_eval.c:\n{res.stderr}")
    return bin_path


def write_profile_file(
    path: Path,
    layers: list[dict[str, Any]],
    *,
    wind_scale: float = 1.0,
    l0_outer_override: float | None = None,
    l0_inner_m: float = 0.0,
    sigma_wind_frac: float = 0.0,
    l_wind_m: float = 500.0,
    sigma_boil_mps: float = -1.0,
) -> Path:
    """Write a milkatmturb 9-column turbulence profile file."""
    lines = ["# alt_m  cn2_raw  speed_mps  dir_rad  L0_m  l0_m  sigma_w  L_w  sigma_boil\n"]
    for l in layers:
        l0_m = float(l0_outer_override) if l0_outer_override is not None else float(l["L0_m"])
        spd = float(l["speed_mps"]) * wind_scale
        sig_w = spd * sigma_wind_frac
        lines.append(
            f"{float(l['alt_asl_m']):9.1f}  {float(l['cn2_raw']):8.4f}  {spd:7.3f}  "
            f"{float(l['dir_rad']):6.3f}  {l0_m:7.1f}  {l0_inner_m:8.5f}  "
            f"{sig_w:6.3f}  {l_wind_m:6.1f}  {sigma_boil_mps:6.3f}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _run_milkatmturb_and_eval(
    *,
    eval_bin: Path,
    env: dict[str, str],
    wfsize: int,
    pupil_scale: float,
    master_size: int,
    f_truth_hz: float,
    duration_s: float,
    freqs_hz: list[int] | tuple[int, ...],
    seeing: float = 0.80,
    ref_lambda_um: float = 0.50,
    seed: int = 42,
    prof_file: Path | None = None,
    zenith_deg: float = 0.0,
    boil_mode: int = 0,
    boil_sigma: float = 0.0,
    wind_var: int = 0,
    wind_burst: int = 0,
    fresnel: int = 0,
    pup_mode: str = "subaru",
    remove_piston: bool = True,
    trace_out: Path | None = None,
    snap_out: Path | None = None,
    snap_freqs_hz: tuple[int, ...] = (100, 500, 2000),
    save_fits_to: Path | None = None,
) -> dict[str, Any]:
    """Run milkatmturb in an isolated /dev/shm sandbox and evaluate with atmturb_eval."""
    pid = os.getpid()
    sb_root = Path(tempfile.mkdtemp(prefix=f"cacao_work_fr_{pid}_", dir="/dev/shm"))
    wd_root = Path(tempfile.mkdtemp(prefix=f"fr_wd_{pid}_", dir="/tmp"))
    shm_dir = sb_root / "shm"
    proc_dir = sb_root / "proc"
    shm_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    run_env = dict(env)
    run_env["MILK_SHM_DIR"] = str(shm_dir)
    run_env["MILK_PROC_DIR"] = str(proc_dir)

    dt_s = 1.0 / f_truth_hz
    zen_rad = math.radians(zenith_deg)
    m_list = [int(round(f_truth_hz / f)) for f in freqs_hz]
    m_csv = ",".join(str(m) for m in m_list)

    try:
        mkwfs_cmd = [
            "milk-fpsexec-atmturb-mkwfs",
            "--no-procinfo",
            "exec",
            f".slambda={ref_lambda_um:.6f}",
            ".precision=0",
            f".wfsize={wfsize}",
            f".pupil_scale={pupil_scale:.8f}",
            f".seeing={seeing:.6f}",
            f".ref_lambda={ref_lambda_um:.6f}",
            f".time_step={dt_s:.9f}",
            f".time_span={duration_s:.6f}",
            f".master_size={master_size}",
            ".master_oversample=2",
            ".interp=1",
            ".lowfreq=1",
            ".rolling=1",
            f".zenith_angle={zen_rad:.6f}",
            f".boil_mode={boil_mode}",
            f".boil_sigma={boil_sigma:.6f}",
            f".wind_var={wind_var}",
            f".wind_burst={wind_burst}",
            f".fresnel={fresnel}",
            f".amplitude={1 if fresnel > 0 else 0}",
            f".save_fits={1 if save_fits_to is not None else 0}",
            ".stream_mode=0",
            f".seed={seed}",
            ".conffile=",
        ]
        if prof_file is not None:
            mkwfs_cmd.append(f".prof_file={prof_file}")

        res = subprocess.run(
            mkwfs_cmd, cwd=str(wd_root), env=run_env, capture_output=True, text=True, check=False
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"milkatmturb failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
            )

        out_json = wd_root / "eval.json"
        eval_cmd = [
            str(eval_bin),
            "outarraypha",
            f"{ref_lambda_um * 1000.0:.6f}",
            f"{f_truth_hz:.6f}",
            pup_mode,
            m_csv,
            str(out_json),
        ]
        if not remove_piston:
            eval_cmd.append("--no-piston-rm")
        if trace_out is not None:
            eval_cmd.extend(["--trace", str(trace_out)])
        if snap_out is not None:
            snap_ms = ",".join(str(int(round(f_truth_hz / f))) for f in snap_freqs_hz)
            eval_cmd.extend(["--snap", str(snap_out), snap_ms])

        eres = subprocess.run(
            eval_cmd, cwd=str(wd_root), env=run_env, capture_output=True, text=True, check=False
        )
        if eres.returncode != 0:
            raise RuntimeError(
                f"atmturb_eval failed (rc={eres.returncode}):\n{eres.stdout}\n{eres.stderr}"
            )

        data = json.loads(out_json.read_text(encoding="utf-8"))

        # Optional amplitude scintillation RMS check when fresnel > 0
        if fresnel > 0 and (shm_dir / "outarrayamp.im.shm").is_file():
            amp_json = wd_root / "amp.json"
            ares = subprocess.run(
                [
                    str(eval_bin),
                    "outarrayamp",
                    f"{2.0 * math.pi:.12f}",  # rad_to_nm = 1.0 -> raw dimensionless amplitude!
                    f"{f_truth_hz:.6f}",
                    pup_mode,
                    m_csv,
                    str(amp_json),
                ],
                cwd=str(wd_root),
                env=run_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if ares.returncode == 0:
                amp_d = json.loads(amp_json.read_text(encoding="utf-8"))
                data["amp_scint_rms"] = float(amp_d.get("total_opd_rms_nm", 0.0))

        if save_fits_to is not None and (wd_root / "outarraypha.fits").is_file():
            shutil.copy2(wd_root / "outarraypha.fits", save_fits_to)

        return data
    finally:
        shutil.rmtree(sb_root, ignore_errors=True)
        shutil.rmtree(wd_root, ignore_errors=True)


def _merge_seed_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Average variance across independent seeds and compute seed-to-seed std dev."""
    keys = (
        "dm_opt_nm",
        "dm_mid_nm",
        "dm_zoh0_nm",
        "dm_lag1_nm",
        "dm_lag2_nm",
        "dm_rc60_nm",
        "dm_rc250_nm",
        "dm_rc60_lead_nm",
        "dm_rc250_lead_nm",
        "wfs_lin_nm",
        "wfs_boxmid_nm",
        "wfs_inst_lin_nm",
        "wfs_cubic_nm",
        "wfs_histospline_nm",
    )
    by_freq: dict[int, list[dict[str, Any]]] = {}
    for r in runs:
        for row in r["rows"]:
            f_i = int(round(float(row["freq_hz"])))
            by_freq.setdefault(f_i, []).append(row)

    merged_rows: list[dict[str, Any]] = []
    for f_i in sorted(by_freq.keys()):
        grp = by_freq[f_i]
        out_r: dict[str, Any] = {"freq_hz": float(f_i), "n_seeds": len(grp)}
        for k in keys:
            vals = np.array([float(g[k]) for g in grp], dtype=np.float64)
            # RMS combine variances across seeds; std across seed RMS values
            out_r[k] = float(np.sqrt(np.mean(vals**2)))
            out_r[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        for pk in ("dm_prof_nm", "wfs_prof_nm"):
            mat = np.array([g[pk] for g in grp], dtype=np.float64)
            out_r[pk] = np.sqrt(np.mean(mat**2, axis=0)).tolist()
        merged_rows.append(out_r)

    tot_vals = np.array([float(r["total_opd_rms_nm"]) for r in runs], dtype=np.float64)
    return {
        "n_seeds": len(runs),
        "total_duration_s": sum(float(r["duration_s"]) for r in runs),
        "total_opd_rms_nm": float(np.sqrt(np.mean(tot_vals**2))),
        "total_opd_rms_std_nm": float(np.std(tot_vals, ddof=1)) if len(tot_vals) > 1 else 0.0,
        "rows": merged_rows,
    }


def _build_subaru_pupil_mask(nwf: int) -> np.ndarray:
    """Build exact 4x4 anti-aliased Subaru Nasmyth-IR boolean pupil mask."""
    r_out = 0.5 * SUBARU_PUP_DIAM * nwf
    r_out2 = r_out * r_out
    r_in2 = (SUBARU_COBS * r_out) ** 2
    ctr = 0.5 * (nwf - 1.0)
    half_w = 0.5 * 0.02314 * (2.0 * r_out)
    off_px = 0.08289 * (2.0 * r_out)
    ang = math.radians(51.75)
    ca, sa = math.cos(ang), math.sin(ang)
    spiders = (
        (off_px, 0.0, ca, sa),
        (off_px, 0.0, ca, -sa),
        (-off_px, 0.0, -ca, sa),
        (-off_px, 0.0, -ca, -sa),
    )
    yy, xx = np.indices((nwf, nwf), dtype=np.float64)
    offs = (-0.375, -0.125, 0.125, 0.375)
    acc = np.zeros((nwf, nwf), dtype=np.float64)
    for dy in offs:
        ry = yy + dy - ctr
        for dx in offs:
            rx = xx + dx - ctr
            r2 = rx * rx + ry * ry
            inside = (r2 <= r_out2) & (r2 >= r_in2)
            for ox, oy, cx_v, sy_v in spiders:
                vx = rx - ox
                vy = ry - oy
                along = vx * cx_v + vy * sy_v
                perp = np.abs(vx * (-sy_v) + vy * cx_v)
                inside &= ~((along >= 0.0) & (perp <= half_w))
            acc += inside.astype(np.float64)
    return (acc / 16.0) > 0.5


def _build_orthonormal_zernikes(pup_mask: np.ndarray, max_n: int = 10) -> tuple[np.ndarray, list[dict[str, int]]]:
    """Build Gram-Schmidt pupil-orthonormalized Zernike basis Z2..Z_max on Subaru pupil."""
    nwf = pup_mask.shape[0]
    ctr = 0.5 * (nwf - 1.0)
    rad = 0.5 * SUBARU_PUP_DIAM * nwf
    yy, xx = np.indices((nwf, nwf), dtype=np.float64)
    xn = (xx - ctr) / rad
    yn = (yy - ctr) / rad
    rho = np.hypot(xn, yn)
    theta = np.arctan2(yn, xn)

    def _radial_poly(n: int, m_abs: int, r: np.ndarray) -> np.ndarray:
        out = np.zeros_like(r)
        for s in range((n - m_abs) // 2 + 1):
            num = math.factorial(n - s)
            den = (
                math.factorial(s)
                * math.factorial((n + m_abs) // 2 - s)
                * math.factorial((n - m_abs) // 2 - s)
            )
            coeff = ((-1.0) ** s) * (num / den)
            out += coeff * (r ** (n - 2 * s))
        return out

    raw_modes: list[np.ndarray] = []
    meta: list[dict[str, int]] = []
    j_noll = 1  # Z1 is piston (skipped)
    for n in range(1, max_n + 1):
        for m in range(-n, n + 1, 2):
            j_noll += 1
            m_abs = abs(m)
            rn = _radial_poly(n, m_abs, rho)
            if m == 0:
                z = rn
            elif m > 0:
                z = rn * np.cos(m_abs * theta)
            else:
                z = rn * np.sin(m_abs * theta)
            raw_modes.append(z[pup_mask])
            meta.append({"j": j_noll, "n": n, "m": m})

    n_modes = len(raw_modes)
    n_pup = int(np.sum(pup_mask))
    basis = np.zeros((n_modes, n_pup), dtype=np.float64)
    for i, vec in enumerate(raw_modes):
        v = vec - np.mean(vec)
        for p in range(i):
            dot = np.mean(v * basis[p])
            v -= dot * basis[p]
        rms = math.sqrt(float(np.mean(v * v)))
        basis[i] = v / max(rms, 1e-12)
    return basis, meta


def _eval_1d_modal_matrix(
    coeffs: np.ndarray, f_truth_hz: float, freqs_hz: tuple[int, ...]
) -> dict[str, Any]:
    """Evaluate Effect 1 & Effect 2 on modal time series coeffs [nt, n_modes] [nm]."""
    nt, n_modes = coeffs.shape
    out: dict[str, Any] = {}
    for f in freqs_hz:
        m_sub = int(round(f_truth_hz / f))
        nb = nt // m_sub
        blk = coeffs[: nb * m_sub].reshape(nb, m_sub, n_modes)
        bar = blk.mean(axis=1)  # [nb, n_modes]
        dm_var = np.mean((blk - bar[:, None, :]) ** 2, axis=(0, 1))
        lag1_var = np.mean((blk[1:] - bar[:-1, None, :]) ** 2, axis=(0, 1))

        half = m_sub // 2
        u_off = 0.5 if (m_sub % 2 == 0) else 0.0
        u = ((np.arange(m_sub, dtype=np.float64) + u_off) / m_sub)[:, None]
        seg_blk = coeffs[half : (nb - 1) * m_sub + half].reshape(nb - 1, m_sub, n_modes)
        itp = (1.0 - u[None, :, :]) * bar[:-1, None, :] + u[None, :, :] * bar[1:, None, :]
        wfs_var = np.mean((seg_blk - itp) ** 2, axis=(0, 1))

        out[str(f)] = {
            "dm_opt_per_mode_nm": np.sqrt(np.maximum(dm_var, 0.0)).tolist(),
            "wfs_lin_per_mode_nm": np.sqrt(np.maximum(wfs_var, 0.0)).tolist(),
            "dm_lag1_per_mode_nm": np.sqrt(np.maximum(lag1_var, 0.0)).tolist(),
            "dm_opt_total_nm": float(math.sqrt(float(np.sum(dm_var)))),
            "wfs_lin_total_nm": float(math.sqrt(float(np.sum(wfs_var)))),
            "dm_lag1_total_nm": float(math.sqrt(float(np.sum(lag1_var)))),
        }
    return out


def run_modal_and_dm_cutoff_suite(
    *,
    eval_bin: Path,
    env: dict[str, str],
    work_tmp: Path,
    seeds: tuple[int, ...] = (101, 202),
) -> dict[str, Any]:
    """Run Suite C: exact Zernike modal (Z2..Z66) & DM spatial-cutoff (16..64) decomposition."""
    from astropy.io import fits

    nwf = 256
    dx_m = DEFAULT_TEL_DIAM_M / (nwf * SUBARU_PUP_DIAM)  # 0.033125 m
    f_truth = 20000.0
    duration_s = 0.80
    freqs = (25, 50, 100, 200, 250, 500, 1000, 2000)
    rad2nm = 500.0 / (2.0 * math.pi)

    pup_mask = _build_subaru_pupil_mask(nwf)
    n_pup = int(np.sum(pup_mask))
    z_basis, z_meta = _build_orthonormal_zernikes(pup_mask, max_n=10)  # Z2..Z66 (65 modes)

    # Spatial frequency grid for exact circular DM low-pass cutoffs
    kx = np.fft.rfftfreq(nwf, d=dx_m)
    ky = np.fft.fftfreq(nwf, d=dx_m)
    k_mag = np.hypot(ky[:, None], kx[None, :])
    dm_specs = [
        ("dm16", "16x16 DM (8 c/pup)", 16.0 / (2.0 * DEFAULT_TEL_DIAM_M)),
        ("dm32", "32x32 DM (16 c/pup)", 32.0 / (2.0 * DEFAULT_TEL_DIAM_M)),
        ("dm50", "50x50 SCExAO DM (23 c/pup)", 46.0 / (2.0 * DEFAULT_TEL_DIAM_M)),
        ("dm64", "64x64 AO3k DM (30 c/pup)", 60.0 / (2.0 * DEFAULT_TEL_DIAM_M)),
        ("full256", "Full 256x256 Grid", 1e9),
    ]

    z_seed_runs: list[dict[str, Any]] = []
    dm_cut_acc: dict[str, dict[int, dict[str, list[float]]]] = {
        tag: {f: {"dm_opt": [], "wfs_lin": [], "dm_lag1": []} for f in freqs}
        for tag, _, _ in dm_specs
    }
    psd_freqs = (100, 500, 1000, 2000)
    k_bins = np.geomspace(0.12, 14.5, 42)
    k_ctrs = np.sqrt(k_bins[:-1] * k_bins[1:])
    psd_acc = {
        "raw": np.zeros(len(k_ctrs), dtype=np.float64),
        "dm_opt": {f: np.zeros(len(k_ctrs), dtype=np.float64) for f in psd_freqs},
        "wfs_lin": {f: np.zeros(len(k_ctrs), dtype=np.float64) for f in psd_freqs},
    }

    for sd in seeds:
        fits_path = work_tmp / f"suite_c_s{sd}.fits"
        _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=nwf,
            pupil_scale=dx_m,
            master_size=2048,
            f_truth_hz=f_truth,
            duration_s=duration_s,
            freqs_hz=freqs,
            seed=sd,
            save_fits_to=fits_path,
        )
        cube = fits.getdata(fits_path).astype(np.float64) * rad2nm  # [nt, 256, 256]
        fits_path.unlink(missing_ok=True)
        nt = cube.shape[0]

        # Piston-removed pupil wavefront [nt, n_pup]
        wf_pup = cube[:, pup_mask]
        pist = wf_pup.mean(axis=1, keepdims=True)
        wf_pup -= pist
        cube -= pist[:, :, None]

        # 1. Exact Zernike projection: coeffs [nt, 65]
        z_coeffs = (wf_pup @ z_basis.T) / float(n_pup)
        z_seed_runs.append(_eval_1d_modal_matrix(z_coeffs, f_truth, freqs))

        # 2. Exact Fourier spatial low-pass DM cutoffs via parallel rfft2
        # Process in temporal chunks to keep RAM modest
        for tag, _lbl, kc in dm_specs:
            if kc > 1e6:
                sub_wf = wf_pup
            else:
                k_msk = (k_mag <= kc).astype(np.float64)
                # Filter entire cube via scipy rfft2 with multithreading
                ft = rfft2(cube, axes=(1, 2), workers=16)
                ft *= k_msk[None, :, :]
                filt_cube = irfft2(ft, s=(nwf, nwf), axes=(1, 2), workers=16)
                sub_wf = filt_cube[:, pup_mask]
                sub_wf -= sub_wf.mean(axis=1, keepdims=True)
                del ft, filt_cube

            for f in freqs:
                m_sub = int(round(f_truth / f))
                nb = nt // m_sub
                blk = sub_wf[: nb * m_sub].reshape(nb, m_sub, n_pup)
                bar = blk.mean(axis=1)
                dm_v = float(np.mean((blk - bar[:, None, :]) ** 2))
                lag1_v = float(np.mean((blk[1:] - bar[:-1, None, :]) ** 2))
                half = m_sub // 2
                u_off = 0.5 if (m_sub % 2 == 0) else 0.0
                u = ((np.arange(m_sub, dtype=np.float64) + u_off) / m_sub)[:, None]
                acc_w = 0.0
                for k_i in range(nb - 1):
                    seg = sub_wf[k_i * m_sub + half : (k_i + 1) * m_sub + half]
                    itp = (1.0 - u) * bar[k_i][None, :] + u * bar[k_i + 1][None, :]
                    acc_w += float(np.mean((seg - itp) ** 2))
                wfs_v = acc_w / float(nb - 1)
                dm_cut_acc[tag][f]["dm_opt"].append(dm_v)
                dm_cut_acc[tag][f]["wfs_lin"].append(wfs_v)
                dm_cut_acc[tag][f]["dm_lag1"].append(lag1_v)

        # 3. Empirical 2D Hann-windowed radial spatial PSD of raw & residual error maps
        win1d = np.hanning(nwf)
        win2d = np.outer(win1d, win1d)
        win_norm = float(np.sum(win2d**2)) * (nwf * nwf)
        # Wait: Parseval for unnormalized rfft2 with symmetric weighting:
        # mean(field^2) = sum_{all k} |FT|^2 / (N^2 * sum(win^2))
        w_sym = np.full(k_mag.shape, 2.0, dtype=np.float64)
        w_sym[:, 0] = 1.0
        if nwf % 2 == 0:
            w_sym[:, -1] = 1.0
        dk_ln = np.log(k_bins[1:] / k_bins[:-1])

        def _rad_psd_from_frames(frames_3d: np.ndarray) -> np.ndarray:
            ft_s = rfft2(frames_3d * win2d[None, :, :], axes=(1, 2), workers=16)
            p2d = np.mean(np.abs(ft_s) ** 2, axis=0) * w_sym / (float(np.sum(win2d**2)) * (nwf * nwf))
            out_b = np.zeros(len(k_ctrs), dtype=np.float64)
            for bi in range(len(k_ctrs)):
                sel = (k_mag >= k_bins[bi]) & (k_mag < k_bins[bi + 1])
                if np.any(sel):
                    # d(sigma^2) / d(ln k) = (sum variance in bin) / d(ln k)
                    out_b[bi] = float(np.sum(p2d[sel])) / float(dk_ln[bi])
            return out_b

        # Sample 40 evenly spaced raw frames
        raw_idx = np.linspace(100, nt - 200, 40, dtype=int)
        psd_acc["raw"] += _rad_psd_from_frames(cube[raw_idx]) / len(seeds)
        for f in psd_freqs:
            m_sub = int(round(f_truth / f))
            nb = nt // m_sub
            half = m_sub // 2
            k_sel = np.linspace(2, nb - 3, min(32, nb - 5), dtype=int)
            dm_res_list = []
            wfs_res_list = []
            for ki in k_sel:
                b0 = cube[ki * m_sub : (ki + 1) * m_sub].mean(axis=0)
                b1 = cube[(ki + 1) * m_sub : (ki + 2) * m_sub].mean(axis=0)
                # Average error PSD over 4 sub-phases inside interval
                for frac in (0.125, 0.375, 0.625, 0.875):
                    m_dm = min(m_sub - 1, int(frac * m_sub))
                    dm_res_list.append(cube[ki * m_sub + m_dm] - b0)
                    u_v = (m_dm + 0.5) / m_sub
                    wfs_res_list.append(
                        cube[ki * m_sub + half + m_dm] - ((1.0 - u_v) * b0 + u_v * b1)
                    )
            psd_acc["dm_opt"][f] += _rad_psd_from_frames(np.stack(dm_res_list, axis=0)) / len(seeds)
            psd_acc["wfs_lin"][f] += _rad_psd_from_frames(np.stack(wfs_res_list, axis=0)) / len(seeds)

        del cube, wf_pup

    # Aggregate Zernike results across seeds and by radial order n
    z_merged: dict[str, Any] = {}
    for f in freqs:
        fs = str(f)
        dm_mat = np.array([r[fs]["dm_opt_per_mode_nm"] for r in z_seed_runs], dtype=np.float64)
        wfs_mat = np.array([r[fs]["wfs_lin_per_mode_nm"] for r in z_seed_runs], dtype=np.float64)
        lag_mat = np.array([r[fs]["dm_lag1_per_mode_nm"] for r in z_seed_runs], dtype=np.float64)
        dm_m = np.sqrt(np.mean(dm_mat**2, axis=0))
        wfs_m = np.sqrt(np.mean(wfs_mat**2, axis=0))
        lag_m = np.sqrt(np.mean(lag_mat**2, axis=0))

        by_n: dict[str, dict[str, float]] = {}
        for n_ord in range(1, 11):
            idx = [i for i, m in enumerate(z_meta) if m["n"] == n_ord]
            by_n[str(n_ord)] = {
                "n_modes": len(idx),
                "dm_opt_nm": float(math.sqrt(float(np.sum(dm_m[idx] ** 2)))),
                "wfs_lin_nm": float(math.sqrt(float(np.sum(wfs_m[idx] ** 2)))),
                "dm_lag1_nm": float(math.sqrt(float(np.sum(lag_m[idx] ** 2)))),
            }

        def _band(j_lo: int, j_hi: int) -> dict[str, float]:
            idx = [i for i, m in enumerate(z_meta) if j_lo <= m["j"] <= j_hi]
            return {
                "dm_opt_nm": float(math.sqrt(float(np.sum(dm_m[idx] ** 2)))),
                "wfs_lin_nm": float(math.sqrt(float(np.sum(wfs_m[idx] ** 2)))),
                "dm_lag1_nm": float(math.sqrt(float(np.sum(lag_m[idx] ** 2)))),
            }

        z_merged[fs] = {
            "dm_opt_total_nm": float(math.sqrt(float(np.sum(dm_m**2)))),
            "wfs_lin_total_nm": float(math.sqrt(float(np.sum(wfs_m**2)))),
            "dm_lag1_total_nm": float(math.sqrt(float(np.sum(lag_m**2)))),
            "by_radial_order": by_n,
            "bands": {
                "Z2_Z3_TT": _band(2, 3),
                "Z4_Z6_LO": _band(4, 6),
                "Z7_Z15_LLOWFS": _band(7, 15),
                "Z2_Z15_ALL_LO": _band(2, 15),
                "Z16_Z66_MID": _band(16, 66),
            },
        }

    # Aggregate DM cutoff results + compute exact 2D analytical comparison
    dm_cut_out: dict[str, Any] = {}
    for tag, lbl, kc in dm_specs:
        rows = []
        for f in freqs:
            rows.append(
                {
                    "freq_hz": float(f),
                    "dm_opt_nm": float(math.sqrt(float(np.mean(dm_cut_acc[tag][f]["dm_opt"])))),
                    "wfs_lin_nm": float(math.sqrt(float(np.mean(dm_cut_acc[tag][f]["wfs_lin"])))),
                    "dm_lag1_nm": float(math.sqrt(float(np.mean(dm_cut_acc[tag][f]["dm_lag1"])))),
                }
            )
        th = evaluate_2d_frozen_flow(
            list(FREQS_ALL_HZ),
            k_cut_cpm=None if kc > 1e6 else kc,
            bicubic_dx_master_m=(dx_m / 2.0) if kc > 1e6 else None,
            schemes=("dm_opt", "wfs_lin", "dm_lag1"),
        )
        dm_cut_out[tag] = {
            "label": lbl,
            "k_cut_cpm": None if kc > 1e6 else kc,
            "k_cut_cpup": None if kc > 1e6 else kc * DEFAULT_TEL_DIAM_M,
            "sim_rows": rows,
            "theory": th,
        }

    return {
        "n_seeds": len(seeds),
        "zernike_meta": z_meta,
        "zernike_by_freq": z_merged,
        "dm_cutoffs": dm_cut_out,
        "empirical_radial_psd": {
            "k_cpm": k_ctrs.tolist(),
            "k_cpup": (k_ctrs * DEFAULT_TEL_DIAM_M).tolist(),
            "raw_nm2_per_dlnk": psd_acc["raw"].tolist(),
            "dm_opt_nm2_per_dlnk": {str(f): psd_acc["dm_opt"][f].tolist() for f in psd_freqs},
            "wfs_lin_nm2_per_dlnk": {str(f): psd_acc["wfs_lin"][f].tolist() for f in psd_freqs},
        },
    }


def run_full_simulation_campaign(
    out_dir: Path,
    *,
    quick: bool = False,
) -> dict[str, Any]:
    """Execute the complete multi-suite milkatmturb simulation campaign."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _detect_milk_env()
    eval_bin = compile_eval_binary(out_dir / "_bin" / "atmturb_eval", env)

    work_tmp = Path(tempfile.mkdtemp(prefix="fr_work_", dir="/tmp"))
    layers = get_normalized_layers()

    try:
        # ------------------------------------------------------------------
        # 1. Exact analytical theory curves & constants
        # ------------------------------------------------------------------
        print("[framerate] Step 1/6: Computing exact analytical theory & 2D spectral curves...")
        atm_default = compute_atmosphere_summary(seeing_arcsec=0.80, ref_lambda_um=0.50)
        kolm_consts = get_kolmogorov_constants()
        all_schemes = (
            "dm_opt",
            "wfs_lin",
            "wfs_inst_lin",
            "wfs_boxmid",
            "wfs_cubic",
            "wfs_histospline",
            "dm_mid",
            "dm_zoh0",
            "dm_lag1",
            "dm_lag2",
        )
        theory_cont_l0_0 = evaluate_2d_frozen_flow(
            list(FREQS_ALL_HZ), l0_inner_m=0.0, schemes=all_schemes
        )
        theory_cont_l0_5mm = evaluate_2d_frozen_flow(
            list(FREQS_ALL_HZ), l0_inner_m=0.005, schemes=("dm_opt", "wfs_lin", "dm_lag1")
        )
        theory_cont_l0_10mm = evaluate_2d_frozen_flow(
            list(FREQS_ALL_HZ), l0_inner_m=0.010, schemes=("dm_opt", "wfs_lin")
        )
        theory_grid_256 = evaluate_2d_frozen_flow(
            list(FREQS_ALL_HZ), bicubic_dx_master_m=0.033125 / 2.0, schemes=("dm_opt", "wfs_lin")
        )
        theory_grid_512 = evaluate_2d_frozen_flow(
            list(FREQS_ALL_HZ), bicubic_dx_master_m=0.0165625 / 2.0, schemes=all_schemes
        )
        theory_grid_1024 = evaluate_2d_frozen_flow(
            list(FREQS_ALL_HZ), bicubic_dx_master_m=0.00828125 / 2.0, schemes=("dm_opt", "wfs_lin")
        )
        theory_rad_psd = compute_radial_error_psd([100.0, 500.0, 1000.0, 2000.0], l0_inner_m=0.0)

        # ------------------------------------------------------------------
        # 2. Suite A: Multi-seed Baseline Maunakea 7-layer Subaru (512x512)
        # ------------------------------------------------------------------
        seeds_a = (42, 137) if quick else (42, 137, 271)
        dur_low = 0.50 if quick else 1.00  # 20 kHz -> 20,000 frames per seed (60,000 total = 3.0 s)
        dur_hi = 0.25 if quick else 0.50   # 40 kHz -> 20,000 frames per seed (60,000 total = 1.5 s)
        dx_512 = DEFAULT_TEL_DIAM_M / (512.0 * SUBARU_PUP_DIAM)  # 0.0165625 m

        print(
            f"[framerate] Step 2/6: Suite A baseline 512x512 Subaru ({len(seeds_a)} seeds, "
            f"20 kHz x {dur_low:.2f}s + 40 kHz x {dur_hi:.2f}s)..."
        )
        trace_bin = out_dir / "trace_20khz.bin"
        snap_bin = out_dir / "snapshots_512.bin"

        low_runs = []
        for idx, sd in enumerate(seeds_a):
            r = _run_milkatmturb_and_eval(
                eval_bin=eval_bin,
                env=env,
                wfsize=512,
                pupil_scale=dx_512,
                master_size=4096,
                f_truth_hz=20000.0,
                duration_s=dur_low,
                freqs_hz=FREQS_LOW_MID_HZ,
                seed=sd,
                trace_out=trace_bin if idx == 0 else None,
                snap_out=snap_bin if idx == 0 else None,
                snap_freqs_hz=(100, 500, 2000),
            )
            low_runs.append(r)

        hi_runs = []
        for sd in seeds_a:
            r = _run_milkatmturb_and_eval(
                eval_bin=eval_bin,
                env=env,
                wfsize=512,
                pupil_scale=dx_512,
                master_size=4096,
                f_truth_hz=40000.0,
                duration_s=dur_hi,
                freqs_hz=FREQS_HIGH_HZ,
                seed=sd + 1000,
            )
            hi_runs.append(r)

        merged_low = _merge_seed_runs(low_runs)
        merged_hi = _merge_seed_runs(hi_runs)

        # Combine into single stitched baseline curve (20 kHz for <=1000 Hz, 40 kHz for >=2000 Hz)
        by_f_low = {int(round(r["freq_hz"])): r for r in merged_low["rows"]}
        by_f_hi = {int(round(r["freq_hz"])): r for r in merged_hi["rows"]}
        stitched_rows = []
        for f in FREQS_ALL_HZ:
            if f <= 1000 and f in by_f_low:
                row = dict(by_f_low[f])
                row["source_rate_hz"] = 20000.0
                if f in by_f_hi:
                    row["hi_rate_check_dm_opt_nm"] = by_f_hi[f]["dm_opt_nm"]
                    row["hi_rate_check_wfs_lin_nm"] = by_f_hi[f]["wfs_lin_nm"]
                stitched_rows.append(row)
            elif f in by_f_hi:
                row = dict(by_f_hi[f])
                row["source_rate_hz"] = 40000.0
                stitched_rows.append(row)

        suite_a = {
            "wfsize": 512,
            "pupil_scale_m": dx_512,
            "dx_master_m": dx_512 / 2.0,
            "low_rate_summary": merged_low,
            "high_rate_summary": merged_hi,
            "stitched_rows": stitched_rows,
        }

        # ------------------------------------------------------------------
        # 3. Suite B: Spatial resolution & inner-scale convergence
        # ------------------------------------------------------------------
        print("[framerate] Step 3/6: Suite B spatial resolution (256/512/1024) & inner scale...")
        dx_256 = DEFAULT_TEL_DIAM_M / (256.0 * SUBARU_PUP_DIAM)
        dx_1024 = DEFAULT_TEL_DIAM_M / (1024.0 * SUBARU_PUP_DIAM)
        conv_freqs = (50, 100, 200, 500, 1000, 2000)

        res_256 = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=256,
            pupil_scale=dx_256,
            master_size=2048,
            f_truth_hz=20000.0,
            duration_s=1.0,
            freqs_hz=conv_freqs,
            seed=42,
        )
        res_1024 = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=1024,
            pupil_scale=dx_1024,
            master_size=4096,
            f_truth_hz=20000.0,
            duration_s=0.25 if quick else 0.40,  # 8,000 frames x 1024^2 = 32 GB in 756 GB /dev/shm
            freqs_hz=conv_freqs,
            seed=42,
        )
        prof_l0_5mm = write_profile_file(work_tmp / "mk_l0_5mm.prof", layers, l0_inner_m=0.005)
        res_1024_l0_5mm = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=1024,
            pupil_scale=dx_1024,
            master_size=4096,
            f_truth_hz=20000.0,
            duration_s=0.25 if quick else 0.40,
            freqs_hz=conv_freqs,
            seed=42,
            prof_file=prof_l0_5mm,
        )
        # Also high-rate 40 kHz on 1024x1024 for 1000/2000/4000 Hz check!
        res_1024_hi = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=1024,
            pupil_scale=dx_1024,
            master_size=4096,
            f_truth_hz=40000.0,
            duration_s=0.15 if quick else 0.20,
            freqs_hz=(500, 1000, 2000, 4000),
            seed=42,
        )
        # Unobstructed circular pupil vs Subaru pupil check at 512x512
        res_512_circ = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=512,
            pupil_scale=dx_512,
            master_size=4096,
            f_truth_hz=20000.0,
            duration_s=0.50,
            freqs_hz=conv_freqs,
            seed=42,
            pup_mode="circ",
        )
        suite_b = {
            "subaru_256": {"dx_m": dx_256, "dx_master_m": dx_256 / 2.0, **res_256},
            "subaru_512": {"dx_m": dx_512, "dx_master_m": dx_512 / 2.0, "rows": merged_low["rows"]},
            "subaru_1024": {"dx_m": dx_1024, "dx_master_m": dx_1024 / 2.0, **res_1024},
            "subaru_1024_hi": {"dx_m": dx_1024, "dx_master_m": dx_1024 / 2.0, **res_1024_hi},
            "subaru_1024_l0_5mm": {
                "dx_m": dx_1024,
                "dx_master_m": dx_1024 / 2.0,
                "l0_m": 0.005,
                **res_1024_l0_5mm,
            },
            "circ_512": {"dx_m": dx_512, "dx_master_m": dx_512 / 2.0, **res_512_circ},
        }

        # ------------------------------------------------------------------
        # 4. Suite C: Zernike modal & DM spatial-cutoff decomposition
        # ------------------------------------------------------------------
        print("[framerate] Step 4/6: Suite C Zernike modal (Z2..Z66) & DM spatial cutoffs...")
        suite_c = run_modal_and_dm_cutoff_suite(
            eval_bin=eval_bin,
            env=env,
            work_tmp=work_tmp,
            seeds=(101,) if quick else (101, 202),
        )

        # ------------------------------------------------------------------
        # 5. Suite D: Atmospheric Physics Sensitivity Matrix
        # ------------------------------------------------------------------
        print("[framerate] Step 5/6: Suite D atmospheric sensitivity sweep (seeing/wind/boil/Rytov)...")
        sens_freqs = (50, 100, 200, 500, 1000, 2000)
        sens_dur = 0.50 if quick else 1.00

        # 5a. Seeing sweep
        seeing_sweep: dict[str, Any] = {}
        for s_val in (0.40, 0.60, 0.80, 1.20):
            key = f"{s_val:.2f}"
            if abs(s_val - 0.80) < 1e-6:
                r_use = {
                    "rows": [
                        row for row in merged_low["rows"]
                        if int(round(row["freq_hz"])) in sens_freqs
                    ],
                    "total_opd_rms_nm": merged_low["total_opd_rms_nm"],
                }
            else:
                r_use = _run_milkatmturb_and_eval(
                    eval_bin=eval_bin,
                    env=env,
                    wfsize=512,
                    pupil_scale=dx_512,
                    master_size=4096,
                    f_truth_hz=20000.0,
                    duration_s=sens_dur,
                    freqs_hz=sens_freqs,
                    seeing=s_val,
                    seed=42,
                )
            seeing_sweep[key] = {
                "atmosphere": compute_atmosphere_summary(seeing_arcsec=s_val),
                **r_use,
            }

        # 5b. Wind speed & profile sweep
        wind_sweep: dict[str, Any] = {}
        for w_tag, w_lbl, w_scale, custom_layers in [
            ("0.5x", "0.5x Wind (Slow)", 0.5, layers),
            ("1.0x", "1.0x Wind (Maunakea Default)", 1.0, layers),
            ("2.0x", "2.0x Wind (High Wind)", 2.0, layers),
            (
                "bl_only",
                "Boundary Layer Only (6.5 m/s)",
                1.0,
                [{**layers[0], "cn2_raw": 1.0, "cn2_frac": 1.0}],
            ),
            (
                "jet_only",
                "Jet Stream Only (22.0 m/s)",
                1.0,
                [{**layers[4], "cn2_raw": 1.0, "cn2_frac": 1.0}],
            ),
        ]:
            if w_tag == "1.0x":
                r_w = {
                    "rows": [
                        row for row in merged_low["rows"]
                        if int(round(row["freq_hz"])) in sens_freqs
                    ],
                    "total_opd_rms_nm": merged_low["total_opd_rms_nm"],
                }
            else:
                pf = write_profile_file(
                    work_tmp / f"wind_{w_tag}.prof", custom_layers, wind_scale=w_scale
                )
                r_w = _run_milkatmturb_and_eval(
                    eval_bin=eval_bin,
                    env=env,
                    wfsize=512,
                    pupil_scale=dx_512,
                    master_size=4096,
                    f_truth_hz=20000.0,
                    duration_s=sens_dur,
                    freqs_hz=sens_freqs,
                    prof_file=pf,
                    seed=42,
                )
            wind_sweep[w_tag] = {
                "label": w_lbl,
                "atmosphere": compute_atmosphere_summary(
                    seeing_arcsec=0.80, wind_scale=w_scale, layers=custom_layers
                ),
                **r_w,
            }

        # 5c. Non-stationary turbulent von Karman wind fluctuations (sigma_w = 0.35 * v, L_w = 40 m)
        prof_turb_wind = write_profile_file(
            work_tmp / "mk_turb_wind.prof",
            layers,
            sigma_wind_frac=0.35,
            l_wind_m=40.0,
        )
        dyn_runs = []
        for sd in (42, 77, 113, 211):
            dyn_runs.append(
                _run_milkatmturb_and_eval(
                    eval_bin=eval_bin,
                    env=env,
                    wfsize=512,
                    pupil_scale=dx_512,
                    master_size=4096,
                    f_truth_hz=20000.0,
                    duration_s=0.50 if quick else 1.00,
                    freqs_hz=sens_freqs,
                    prof_file=prof_turb_wind,
                    seed=sd,
                )
            )
        dyn_wind_summary = _merge_seed_runs(dyn_runs)

        # 5d. Outer scale L0 = 1000 m: BOTH fixed seeing (0.80" -> r0=12.58 cm) & fixed r0 (10.73 cm)
        prof_l0_1000 = write_profile_file(
            work_tmp / "mk_L0_1000.prof", layers, l0_outer_override=1000.0
        )
        res_L0_1000 = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=512,
            pupil_scale=dx_512,
            master_size=4096,
            f_truth_hz=20000.0,
            duration_s=sens_dur,
            freqs_hz=sens_freqs,
            seeing=0.80,
            prof_file=prof_l0_1000,
            seed=42,
        )
        # Seeing FWHM at L0=1000 m that matches exact r0 = 10.728 cm:
        seeing_matched_r0 = (0.97586 * 0.50e-6 / float(atm_default["r0_m"])) * (180.0 * 3600.0 / math.pi)
        res_L0_1000_fixed_r0 = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=512,
            pupil_scale=dx_512,
            master_size=4096,
            f_truth_hz=20000.0,
            duration_s=sens_dur,
            freqs_hz=sens_freqs,
            seeing=seeing_matched_r0,
            prof_file=prof_l0_1000,
            seed=42,
        )

        # 5e. Fourier Eddy Boiling (AR(1) vs AR(2), default 0.15*v vs strong 3.0 m/s)
        boil_sweep: dict[str, Any] = {}
        for b_tag, b_lbl, b_mode, b_sig in [
            ("ar1_def", "AR(1) Boiling (auto 0.15 v)", -1, 0.0),
            ("ar1_3mps", "AR(1) Strong Boiling (3.0 m/s)", -1, 3.0),
            ("ar2_def", "AR(2) Boiling (auto 0.15 v)", -2, 0.0),
            ("ar2_3mps", "AR(2) Strong Boiling (3.0 m/s)", -2, 3.0),
        ]:
            # Use 256x256 @ 10 kHz for exact 1-frame boiling (-1/-2) so FFT boiling stays fast!
            rb = _run_milkatmturb_and_eval(
                eval_bin=eval_bin,
                env=env,
                wfsize=256,
                pupil_scale=dx_256,
                master_size=1024,
                f_truth_hz=10000.0,
                duration_s=0.40 if quick else 0.60,
                freqs_hz=(50, 100, 200, 500, 1000),
                boil_mode=b_mode,
                boil_sigma=b_sig,
                seed=42,
            )
            boil_sweep[b_tag] = {"label": b_lbl, "boil_mode": b_mode, "boil_sigma": b_sig, **rb}
        # Matched frozen-flow reference on identical 256x256 / master=1024 / 10 kHz grid!
        boil_ref_frozen = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=256,
            pupil_scale=dx_256,
            master_size=1024,
            f_truth_hz=10000.0,
            duration_s=0.40 if quick else 0.60,
            freqs_hz=(50, 100, 200, 500, 1000),
            boil_mode=0,
            seed=42,
        )

        # 5f. Diffractive Fourier Rytov Fresnel propagation (fresnel=2 at 0.50 um & 0.75 um)
        res_rytov_500 = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=512,
            pupil_scale=dx_512,
            master_size=4096,
            f_truth_hz=20000.0,
            duration_s=0.40 if quick else 0.60,
            freqs_hz=sens_freqs,
            ref_lambda_um=0.50,
            fresnel=2,
            seed=42,
        )
        res_rytov_750 = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=512,
            pupil_scale=dx_512,
            master_size=4096,
            f_truth_hz=20000.0,
            duration_s=0.40 if quick else 0.60,
            freqs_hz=sens_freqs,
            ref_lambda_um=0.75,
            seeing=0.80 * ((0.50 / 0.75) ** 0.2),  # same physical r0!
            fresnel=2,
            seed=42,
        )

        # 5g. Zenith angle z = 30 deg (ao3k_scexao.bench standard)
        res_z30 = _run_milkatmturb_and_eval(
            eval_bin=eval_bin,
            env=env,
            wfsize=512,
            pupil_scale=dx_512,
            master_size=4096,
            f_truth_hz=20000.0,
            duration_s=sens_dur,
            freqs_hz=sens_freqs,
            zenith_deg=30.0,
            seed=42,
        )

        suite_d = {
            "seeing_sweep": seeing_sweep,
            "wind_sweep": wind_sweep,
            "dynamic_wind_gusts": dyn_wind_summary,
            "outer_scale_L0_1000m": {
                "atmosphere": compute_atmosphere_summary(
                    seeing_arcsec=0.80, l0_outer_override_m=1000.0
                ),
                **res_L0_1000,
            },
            "outer_scale_L0_1000m_fixed_r0": {
                "atmosphere": compute_atmosphere_summary(
                    seeing_arcsec=seeing_matched_r0, l0_outer_override_m=1000.0
                ),
                **res_L0_1000_fixed_r0,
            },
            "boiling_ref_frozen": boil_ref_frozen,
            "boiling_sweep": boil_sweep,
            "fresnel_rytov_500nm": res_rytov_500,
            "fresnel_rytov_750nm": res_rytov_750,
            "zenith_30deg": {
                "atmosphere": compute_atmosphere_summary(seeing_arcsec=0.80, zenith_deg=30.0),
                **res_z30,
            },
        }

        # ------------------------------------------------------------------
        # 6. Assemble and persist complete manifest JSON + CSV tables
        # ------------------------------------------------------------------
        print("[framerate] Step 6/6: Saving framerate_metrics.json & CSV tables...")
        manifest: dict[str, Any] = {
            "atmosphere_default": atm_default,
            "kolmogorov_constants": kolm_consts,
            "freqs_all_hz": list(FREQS_ALL_HZ),
            "theory": {
                "cont_l0_0": theory_cont_l0_0,
                "cont_l0_5mm": theory_cont_l0_5mm,
                "cont_l0_10mm": theory_cont_l0_10mm,
                "grid_256": theory_grid_256,
                "grid_512": theory_grid_512,
                "grid_1024": theory_grid_1024,
                "radial_psd": theory_rad_psd,
            },
            "suite_a_baseline_512": suite_a,
            "suite_b_convergence": suite_b,
            "suite_c_modal_dm_cutoff": suite_c,
            "suite_d_sensitivity": suite_d,
            "artifacts": {
                "trace_bin": str(trace_bin.name),
                "snap_bin": str(snap_bin.name),
            },
        }

        (out_dir / "framerate_metrics.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        _write_csv_tables(out_dir, manifest)
        return manifest
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


def _write_csv_tables(out_dir: Path, manifest: dict[str, Any]) -> None:
    """Write machine-readable CSV tables for primary curves & DM cutoffs."""
    th_c = manifest["theory"]["cont_l0_0"]["wfe_nm"]
    th_5 = manifest["theory"]["cont_l0_5mm"]["wfe_nm"]
    th_freqs = [int(round(f)) for f in manifest["theory"]["cont_l0_0"]["freqs_hz"]]
    idx_map = {f: i for i, f in enumerate(th_freqs)}

    lines = [
        "freq_hz,period_ms,f_tau0,sim512_wfs_lin_nm,sim512_dm_opt_nm,sim512_ratio,"
        "sim512_wfs_inst_lin_nm,sim512_wfs_boxmid_nm,sim512_wfs_cubic_nm,"
        "sim512_wfs_histospline_nm,sim512_dm_mid_nm,sim512_dm_zoh0_nm,"
        "sim512_dm_lag1_nm,sim512_dm_lag2_nm,sim512_dm_rc60_nm,sim512_dm_rc250_nm,"
        "theory_l0_0_wfs_lin_nm,theory_l0_0_dm_opt_nm,"
        "theory_l0_5mm_wfs_lin_nm,theory_l0_5mm_dm_opt_nm\n"
    ]
    tau0_s = float(manifest["atmosphere_default"]["tau0_s"])
    for row in manifest["suite_a_baseline_512"]["stitched_rows"]:
        f = int(round(float(row["freq_hz"])))
        i = idx_map[f]
        ratio = float(row["wfs_lin_nm"]) / max(float(row["dm_opt_nm"]), 1e-9)
        lines.append(
            f"{f},{1000.0/f:.4f},{f*tau0_s:.4f},"
            f"{row['wfs_lin_nm']:.4f},{row['dm_opt_nm']:.4f},{ratio:.4f},"
            f"{row['wfs_inst_lin_nm']:.4f},{row['wfs_boxmid_nm']:.4f},"
            f"{row['wfs_cubic_nm']:.4f},{row['wfs_histospline_nm']:.4f},"
            f"{row['dm_mid_nm']:.4f},{row['dm_zoh0_nm']:.4f},"
            f"{row['dm_lag1_nm']:.4f},{row['dm_lag2_nm']:.4f},"
            f"{row['dm_rc60_nm']:.4f},{row['dm_rc250_nm']:.4f},"
            f"{th_c['wfs_lin'][i]:.4f},{th_c['dm_opt'][i]:.4f},"
            f"{th_5['wfs_lin'][i]:.4f},{th_5['dm_opt'][i]:.4f}\n"
        )
    (out_dir / "framerate_summary.csv").write_text("".join(lines), encoding="utf-8")

    # DM spatial cutoff CSV
    dm_lines = ["dm_order,k_cut_cpm,freq_hz,sim_wfs_lin_nm,sim_dm_opt_nm,sim_dm_lag1_nm,ratio\n"]
    for tag, info in manifest["suite_c_modal_dm_cutoff"]["dm_cutoffs"].items():
        kc = info["k_cut_cpm"]
        kc_s = f"{kc:.4f}" if kc is not None else "inf"
        for r in info["sim_rows"]:
            rat = float(r["wfs_lin_nm"]) / max(float(r["dm_opt_nm"]), 1e-9)
            dm_lines.append(
                f"{tag},{kc_s},{int(round(r['freq_hz']))},"
                f"{r['wfs_lin_nm']:.4f},{r['dm_opt_nm']:.4f},{r['dm_lag1_nm']:.4f},{rat:.4f}\n"
            )
    (out_dir / "framerate_dm_cutoffs.csv").write_text("".join(dm_lines), encoding="utf-8")


def load_trace_binary(path: Path) -> np.ndarray:
    """Load representative pixel time series saved by atmturb_eval --trace."""
    raw = path.read_bytes()
    (n_tr,) = struct.unpack("<i", raw[:4])
    return np.frombuffer(raw[4 : 4 + 8 * n_tr], dtype=np.float64).copy()


def load_snapshots_binary(path: Path) -> tuple[int, int, int, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Load 2D raw and (dm_res, wfs_res) snapshots saved by atmturb_eval --snap."""
    raw = path.read_bytes()
    nx, ny, n_snap, t_snap = struct.unpack("<iiii", raw[:16])
    npix = nx * ny
    off = 16
    raw_map = np.frombuffer(raw[off : off + 4 * npix], dtype=np.float32).reshape(ny, nx).copy()
    off += 4 * npix
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_snap):
        dm_m = np.frombuffer(raw[off : off + 4 * npix], dtype=np.float32).reshape(ny, nx).copy()
        off += 4 * npix
        wfs_m = np.frombuffer(raw[off : off + 4 * npix], dtype=np.float32).reshape(ny, nx).copy()
        off += 4 * npix
        pairs.append((dm_m, wfs_m))
    return nx, ny, t_snap, raw_map, pairs
