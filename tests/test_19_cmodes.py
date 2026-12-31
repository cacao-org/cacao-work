# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Automated verification tests for Track-B outer bases (mkdmmodes) and decoupled inner CMODES.

Covers:
  1. `cacaocc-mkdmmodes` (`dm-kl` and `dm-fourier`): exact DM orthogonality (<1e-5),
     unit pupil RMS (=1.000), zero piston (<1e-5), pinned Tip/Tilt (modes 0-1), and
     exact Subaru V-spider petal nulling (`null_petals=ON`).
  2. Fail-fast MVM interlock in `sim-ao3k-scexao.milk`: rejecting Track-B bases
     (`dm-kl` / `dm-fourier`) under linear MVM (`--wfs-recon mvm`).
  3. Live `mfilt` + `mlt-cmodes` 40 nm pure white-noise null gate (<= 1.01x noise
     amplification and zero spurious AR(P) notch activation).
  4. Live bumpless mid-run `Q` rotation swap with mandatory `AR(48)` history ring
     re-projection (`H_new = T H_old`) + strict outer `modevalOL` invariance (<1e-4).
  5. Live narrowband multi-mode vibration rejection via `mlt-cmodes` + `mfilt`
     achieving >= 15% residual WFE reduction on correlated telescope vibrations.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

CACAO_WORK_ROOT = Path(__file__).resolve().parent.parent
SIM_SCRIPT = CACAO_WORK_ROOT / "benches" / "ao3k_scexao" / "sim-ao3k-scexao.milk"


def _have_bin(name: str) -> bool:
    return shutil.which(name) is not None


def _make_private_env(shm_dir: Path) -> dict[str, str]:
    proc_dir = shm_dir / "proc"
    proc_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MILK_SHM_DIR"] = str(shm_dir)
    env["MILK_SHM_DIR_ALT"] = str(shm_dir)
    env["MILK_PROC_DIR"] = str(proc_dir)
    return env


def _make_subaru_dm_mask(n: int = 32, r_out: float = 14.5, r_in: float = 4.5) -> np.ndarray:
    yy, xx = np.indices((n, n), dtype=np.float64)
    cy = 0.5 * (n - 1)
    cx = 0.5 * (n - 1)
    rr = np.hypot(xx - cx, yy - cy)
    mask = (rr <= r_out) & (rr >= r_in)
    # Carve thin Subaru V-spiders (51.75 deg)
    slope = np.tan(np.deg2rad(51.75))
    dx = np.abs(xx - cx)
    dy = np.abs(yy - cy)
    dist_sp = np.abs(dy - slope * dx) / np.sqrt(1.0 + slope * slope)
    mask &= dist_sp > 0.65
    return mask.astype(np.float32)


def _run_mkdmmodes(
    workdir: Path,
    mask_name: str,
    out_name: str,
    basis: str,
    nbmode: int,
    null_petals: bool,
    env: dict[str, str],
    inpup_name: str | None = None,
    dm_diam: float = 0.0,
    pin_petals: bool = False,
) -> None:
    fps_name = f"t19_mkdm_{basis.replace('-', '_')}_{int(null_petals)}_{int(pin_petals)}"
    try:
        subprocess.run(
            ["milk-fps-rm", "-f", "-q", "--ignore-missing", fps_name],
            cwd=workdir,
            env=env,
            check=False,
        )
        subprocess.run(
            ["milk-fps-init", "-q", fps_name, "cacao-fpsexec-cacaocc-mkdmmodes"],
            cwd=workdir,
            env=env,
            check=True,
        )
        set_args = [
            "milk-fps-set",
            "-q",
            f"{fps_name}.indmmask={mask_name}",
            f"{fps_name}.outcmdm={out_name}",
            f"{fps_name}.basis={basis}",
            f"{fps_name}.nbmode={nbmode}",
            f"{fps_name}.pin_tt=ON",
            f"{fps_name}.null_petals={'ON' if null_petals else 'OFF'}",
            f"{fps_name}.pin_petals={'ON' if pin_petals else 'OFF'}",
            f"{fps_name}.procinfo.loopcntMax=1",
        ]
        if inpup_name is not None:
            set_args.append(f"{fps_name}.inpup={inpup_name}")
            if dm_diam > 0.0:
                set_args.append(f"{fps_name}.dm_diam={dm_diam:.6f}")
        subprocess.run(set_args, cwd=workdir, env=env, check=True)
        subprocess.run(["milk-fps-runstart", "-q", fps_name], cwd=workdir, env=env, check=True)
        subprocess.run(["milk-fps-wait", "-q", "-t", "60", fps_name], cwd=workdir, env=env, check=True)
    finally:
        subprocess.run(
            ["milk-fps-rm", "-f", "-q", "--ignore-missing", fps_name],
            cwd=workdir,
            env=env,
            check=False,
        )


@pytest.mark.skipif(not _have_bin("cacao-fpsexec-cacaocc-mkdmmodes"), reason="mkdmmodes not built")
@pytest.mark.parametrize("basis", ["dm-kl", "dm-fourier"])
@pytest.mark.parametrize("null_petals", [False, True])
def test_mkdmmodes_orthogonality_and_petals(tmp_path: Path, basis: str, null_petals: bool) -> None:
    env = _make_private_env(tmp_path / "shm")
    mask = _make_subaru_dm_mask(n=32)
    mask_name = "dmmask.fits"
    out_name = f"CM_{basis}_{int(null_petals)}.fits"
    fits.writeto(tmp_path / mask_name, mask, overwrite=True)

    nbmode = 120
    _run_mkdmmodes(
        tmp_path,
        mask_name=mask_name,
        out_name=out_name,
        basis=basis,
        nbmode=nbmode,
        null_petals=null_petals,
        env=env,
    )
    out_p = tmp_path / out_name
    assert out_p.is_file()

    cube = np.asarray(fits.getdata(out_p), dtype=np.float64)
    hdr = fits.getheader(out_p)
    assert cube.shape == (nbmode, 32, 32)
    assert hdr["CMBASIS"].strip() == basis

    act = mask > 0.5
    n_act = int(act.sum())
    V = cube[:, act]  # (nbmode, n_act)

    # 1. Exact zero piston (<1e-5) and exact unit pupil RMS (=1.0000)
    means = np.abs(V.mean(axis=1))
    rms = np.sqrt(np.mean(V * V, axis=1))
    assert means.max() < 1.0e-5, f"Piston leakage: {means.max()}"
    assert np.allclose(rms, 1.0, atol=1.0e-5), f"RMS range: {rms.min()}..{rms.max()}"

    # 2. Exact DM orthogonality and unit condition number
    G = (V @ V.T) / float(n_act)
    off = np.abs(G - np.eye(nbmode))
    assert off.max() < 1.0e-5, f"Max off-diag DM overlap = {off.max()}"
    svals = np.linalg.svd(V / np.sqrt(n_act), compute_uv=False)
    assert (svals[0] / svals[-1]) < 1.001

    # 3. Modes 0 and 1 pinned to pure X-tilt and Y-tilt
    yy, xx = np.indices((32, 32), dtype=np.float64)
    tx = (xx - 15.5)[act]
    ty = (yy - 15.5)[act]
    tx = (tx - tx.mean()) / np.linalg.norm(tx - tx.mean())
    ty = (ty - ty.mean()) / np.linalg.norm(ty - ty.mean())
    c0 = float(np.dot(V[0] / np.linalg.norm(V[0]), tx))
    c1 = float(np.dot(V[1] / np.linalg.norm(V[1]), ty))
    assert c0 > 0.9999, f"Mode 0 not pure X-tilt (corr={c0})"
    assert c1 > 0.9999, f"Mode 1 not pure Y-tilt (corr={c1})"

    # 4. Exact Subaru V-spider petal nulling when requested
    if null_petals:
        slope = np.tan(np.deg2rad(51.75))
        dx = xx - 15.5
        dy = yy - 15.5
        qe = (dx >= 0.0) & (np.abs(dy) < slope * dx)
        qw = (dx < 0.0) & (np.abs(dy) < slope * (-dx))
        qn = (dy >= 0.0) & (~qe) & (~qw)
        qs = (dy < 0.0) & (~qe) & (~qw)
        tt = np.column_stack([np.ones(n_act), tx, ty])
        u_tt, _, _ = np.linalg.svd(tt, full_matrices=False)
        q4 = np.column_stack([qe[act], qn[act], qw[act], qs[act]]).astype(np.float64)
        q_orth = q4 - u_tt @ (u_tt.T @ q4)
        u_p, s_p, _ = np.linalg.svd(q_orth, full_matrices=False)
        u_p = u_p[:, s_p > 1e-6 * s_p[0]]
        pet_leak = np.max(np.abs((V / np.sqrt(n_act)) @ u_p))
        assert pet_leak < 1.0e-5, f"Petal leakage under null_petals=ON: {pet_leak}"


@pytest.mark.skipif(not _have_bin("cacao-fpsexec-cacaocc-mkdmmodes"), reason="mkdmmodes not built")
@pytest.mark.parametrize("n_vanes", [3, 6])
def test_mkdmmodes_generic_pup_islands(tmp_path: Path, n_vanes: int) -> None:
    """Verify generic BFS island detection & nulling on non-Subaru 3-vane & 6-vane pupils."""
    from scipy.ndimage import distance_transform_edt, label

    env = _make_private_env(tmp_path / f"shm_{n_vanes}")
    # Continuous annular DM mask (no spiders carved in dmmask itself!)
    n_dm = 32
    yd, xd = np.indices((n_dm, n_dm), dtype=np.float64)
    rd = np.hypot(xd - 0.5 * (n_dm - 1), yd - 0.5 * (n_dm - 1))
    dmmask = ((rd <= 14.2) & (rd >= 4.2)).astype(np.float32)

    # High-res 128x128 optical pupil with n_vanes radial spiders (120-deg Y or 60-deg ELT hex)
    n_pup = 128
    yp, xp = np.indices((n_pup, n_pup), dtype=np.float64)
    dxp = xp - 0.5 * (n_pup - 1)
    dyp = yp - 0.5 * (n_pup - 1)
    rp = np.hypot(dxp, dyp)
    pup = (rp <= 56.0) & (rp >= 16.0)
    ang = np.arctan2(dyp, dxp)
    for k in range(n_vanes):
        th = (2.0 * np.pi * k) / n_vanes + 0.17
        # Signed distance to ray along angle th
        c_t, s_t = np.cos(th), np.sin(th)
        along = dxp * c_t + dyp * s_t
        perp = np.abs(-dxp * s_t + dyp * c_t)
        pup &= ~((along > 0.0) & (perp < 2.2))

    fits.writeto(tmp_path / "dmmask.fits", dmmask, overwrite=True)
    fits.writeto(tmp_path / "inpup.fits", pup.astype(np.float32), overwrite=True)

    nbmode = 80
    _run_mkdmmodes(
        tmp_path,
        mask_name="dmmask.fits",
        out_name="CM_generic.fits",
        basis="dm-fourier",
        nbmode=nbmode,
        null_petals=True,
        env=env,
        inpup_name="inpup.fits",
        dm_diam=1.0,
    )
    cube = np.asarray(fits.getdata(tmp_path / "CM_generic.fits"), dtype=np.float64)
    act = dmmask > 0.5
    n_act = int(act.sum())
    V = cube[:, act]

    # Map each active DM actuator to its nearest optical pupil island (same BFS + EDT geometry)
    lbl, nc = label(pup)
    comps = sorted([(int((lbl == c).sum()), c) for c in range(1, nc + 1)], reverse=True)[:n_vanes]
    assert len(comps) == n_vanes
    imap = np.zeros_like(lbl)
    for j, (_, c) in enumerate(comps, start=1):
        imap[lbl == c] = j
    _, near = distance_transform_edt(imap == 0, return_indices=True)
    ifull = imap[near[0], near[1]]
    span = float(n_pup)
    px = span / float(n_dm - 1)
    ix = np.clip(np.rint(0.5 * (n_pup - 1) - 0.5 * span + xd[act] * px).astype(int), 0, n_pup - 1)
    iy = np.clip(np.rint(0.5 * (n_pup - 1) - 0.5 * span + yd[act] * px).astype(int), 0, n_pup - 1)
    ai = ifull[iy, ix]

    tx = (xd[act] - 0.5 * (n_dm - 1))
    ty = (yd[act] - 0.5 * (n_dm - 1))
    tt = np.column_stack([np.ones(n_act), tx, ty])
    u_tt, _, _ = np.linalg.svd(tt, full_matrices=False)
    q_isl = np.column_stack([(ai == j).astype(np.float64) for j in range(1, n_vanes + 1)])
    q_orth = q_isl - u_tt @ (u_tt.T @ q_isl)
    u_p, s_p, _ = np.linalg.svd(q_orth, full_matrices=False)
    u_p = u_p[:, s_p > 1e-6 * s_p[0]]
    assert u_p.shape[1] == n_vanes - 1
    pet_leak = float(np.max(np.abs((V / np.sqrt(n_act)) @ u_p)))
    assert pet_leak < 1.0e-5, f"{n_vanes}-island petal leakage = {pet_leak}"


@pytest.mark.skipif(not _have_bin("cacao-fpsexec-cacaocc-mkdmmodes"), reason="mkdmmodes not built")
@pytest.mark.parametrize("basis", ["dm-fourier", "dm-kl"])
@pytest.mark.parametrize("n_vanes", [0, 3, 4, 6])
def test_mkdmmodes_pin_petals_generic(tmp_path: Path, basis: str, n_vanes: int) -> None:
    """Verify generic BFS island-piston pinning across 1-island, 3-, 4-, and 6-vane pupils."""
    from scipy.ndimage import distance_transform_edt, label

    env = _make_private_env(tmp_path / f"shm_pin_{basis}_{n_vanes}")
    n_dm = 32
    yd, xd = np.indices((n_dm, n_dm), dtype=np.float64)
    rd = np.hypot(xd - 0.5 * (n_dm - 1), yd - 0.5 * (n_dm - 1))
    dmmask = ((rd <= 14.2) & (rd >= 4.2)).astype(np.float32)

    n_pup = 128
    yp, xp = np.indices((n_pup, n_pup), dtype=np.float64)
    dxp = xp - 0.5 * (n_pup - 1)
    dyp = yp - 0.5 * (n_pup - 1)
    rp = np.hypot(dxp, dyp)
    pup = (rp <= 56.0) & (rp >= 16.0)
    for k in range(n_vanes):
        th = (2.0 * np.pi * k) / n_vanes + 0.23
        c_t, s_t = np.cos(th), np.sin(th)
        along = dxp * c_t + dyp * s_t
        perp = np.abs(-dxp * s_t + dyp * c_t)
        pup &= ~((along > 0.0) & (perp < 2.4))

    fits.writeto(tmp_path / "dmmask.fits", dmmask, overwrite=True)
    fits.writeto(tmp_path / "inpup.fits", pup.astype(np.float32), overwrite=True)

    nbmode = 80
    out_name = f"CM_pin_{basis}_{n_vanes}.fits"
    _run_mkdmmodes(
        tmp_path,
        mask_name="dmmask.fits",
        out_name=out_name,
        basis=basis,
        nbmode=nbmode,
        null_petals=False,
        pin_petals=True,
        env=env,
        inpup_name="inpup.fits",
        dm_diam=1.0,
    )
    out_p = tmp_path / out_name
    cube = np.asarray(fits.getdata(out_p), dtype=np.float64)
    hdr = fits.getheader(out_p)
    exp_isl = 1 if n_vanes == 0 else n_vanes
    exp_pet = 0 if n_vanes == 0 else n_vanes - 1
    assert int(hdr["NISLANDS"]) == exp_isl
    assert int(hdr["NPETPIN"]) == exp_pet
    assert int(hdr["PINPET"]) == (1 if exp_pet > 0 else 0)
    assert int(hdr["NULLPET"]) == 0

    act = dmmask > 0.5
    n_act = int(act.sum())
    V = cube[:, act]
    assert np.max(np.abs(V.mean(axis=1))) < 1.0e-5
    assert np.allclose(np.sqrt(np.mean(V * V, axis=1)), 1.0, atol=1.0e-5)
    G = (V @ V.T) / float(n_act)
    assert np.max(np.abs(G - np.eye(nbmode))) < 1.0e-5

    if exp_pet > 0:
        lbl, nc = label(pup)
        comps = sorted([(int((lbl == c).sum()), c) for c in range(1, nc + 1)], reverse=True)[:exp_isl]
        imap = np.zeros_like(lbl)
        for j, (_, c) in enumerate(comps, start=1):
            imap[lbl == c] = j
        _, near = distance_transform_edt(imap == 0, return_indices=True)
        ifull = imap[near[0], near[1]]
        span = float(n_pup)
        px = span / float(n_dm - 1)
        ix = np.clip(np.rint(0.5 * (n_pup - 1) - 0.5 * span + xd[act] * px).astype(int), 0, n_pup - 1)
        iy = np.clip(np.rint(0.5 * (n_pup - 1) - 0.5 * span + yd[act] * px).astype(int), 0, n_pup - 1)
        ai = ifull[iy, ix]

        tx = xd[act] - 0.5 * (n_dm - 1)
        ty = yd[act] - 0.5 * (n_dm - 1)
        tt = np.column_stack([np.ones(n_act), tx, ty])
        u_tt, _, _ = np.linalg.svd(tt, full_matrices=False)
        q_isl = np.column_stack([(ai == j).astype(np.float64) for j in range(1, exp_isl + 1)])
        q_orth = q_isl - u_tt @ (u_tt.T @ q_isl)
        u_p, s_p, _ = np.linalg.svd(q_orth, full_matrices=False)
        u_p = u_p[:, s_p > 1e-6 * s_p[0]]
        assert u_p.shape[1] == exp_pet

        Vn = V / np.sqrt(n_act)
        # Modes 2 .. 2+exp_pet-1 capture 100.0% of the island-piston subspace
        pin_cap = float(np.sum((Vn[2 : 2 + exp_pet] @ u_p) ** 2))
        assert abs(pin_cap - float(exp_pet)) < 1.0e-5, f"Pinned petal span={pin_cap} != {exp_pet}"
        # All continuum modes m >= 2+exp_pet have strictly zero island-piston leakage
        cont_leak = float(np.max(np.abs(Vn[2 + exp_pet :] @ u_p)))
        assert cont_leak < 1.0e-5, f"Continuum petal leakage={cont_leak}"

    # Verify harmonic-slave-dm preserves NISLANDS/NPETPIN/PINPET/CMBASIS metadata
    slv_out = tmp_path / f"CM_slaved_{basis}_{n_vanes}.fits"
    act_mask = (rd <= 15.2).astype(np.float32)
    fits.writeto(tmp_path / "dmmaskext.fits", act_mask, overwrite=True)
    slave_script = CACAO_WORK_ROOT / "benches" / "ao3k_scexao" / "calib_masks_slave.py"
    subprocess.run(
        [
            sys.executable,
            str(slave_script),
            "harmonic-slave-dm",
            "--modes",
            str(out_p),
            "--ctrl-mask",
            str(tmp_path / "dmmask.fits"),
            "--act-mask",
            str(tmp_path / "dmmaskext.fits"),
            "--out",
            str(slv_out),
        ],
        check=True,
    )
    shdr = fits.getheader(slv_out)
    assert shdr["CMBASIS"].strip() == basis
    assert int(shdr["NISLANDS"]) == exp_isl
    assert int(shdr["NPETPIN"]) == exp_pet


@pytest.mark.skipif(not _have_bin("cacao-fpsexec-cacaocc-mkdmmodes"), reason="mkdmmodes not built")
def test_mkdmmodes_pin_petals_rotation_invariance(tmp_path: Path) -> None:
    """Verify canonicalized pinned petal modes are invariant under 90-deg pupil rotation."""
    env = _make_private_env(tmp_path / "shm_rot")
    n_dm = 32
    yd, xd = np.indices((n_dm, n_dm), dtype=np.float64)
    rd = np.hypot(xd - 0.5 * (n_dm - 1), yd - 0.5 * (n_dm - 1))
    dmmask = ((rd <= 14.2) & (rd >= 4.2)).astype(np.float32)

    # Asymmetric 3-vane pupil (distinct island areas -> distinct projected Laplacian eigenvalues)
    n_pup = 128
    yp, xp = np.indices((n_pup, n_pup), dtype=np.float64)
    dxp = xp - 0.5 * (n_pup - 1)
    dyp = yp - 0.5 * (n_pup - 1)
    rp = np.hypot(dxp, dyp)
    pup0 = (rp <= 56.0) & (rp >= 16.0)
    for th in (0.15, 2.05, 4.45):
        c_t, s_t = np.cos(th), np.sin(th)
        along = dxp * c_t + dyp * s_t
        perp = np.abs(-dxp * s_t + dyp * c_t)
        pup0 &= ~((along > 0.0) & (perp < 2.4))
    pup90 = np.rot90(pup0, k=1)

    fits.writeto(tmp_path / "dmmask.fits", dmmask, overwrite=True)
    fits.writeto(tmp_path / "pup0.fits", pup0.astype(np.float32), overwrite=True)
    fits.writeto(tmp_path / "pup90.fits", pup90.astype(np.float32), overwrite=True)

    _run_mkdmmodes(tmp_path, "dmmask.fits", "cm0.fits", "dm-fourier", 40, False, env, "pup0.fits", 1.0, pin_petals=True)
    _run_mkdmmodes(tmp_path, "dmmask.fits", "cm90.fits", "dm-fourier", 40, False, env, "pup90.fits", 1.0, pin_petals=True)

    c0 = np.asarray(fits.getdata(tmp_path / "cm0.fits"), dtype=np.float64)
    c90 = np.asarray(fits.getdata(tmp_path / "cm90.fits"), dtype=np.float64)
    act = dmmask > 0.5
    # Rotating each pinned petal mode of cm0 by 90 deg must match cm90's corresponding mode (up to sign)!
    for k in (2, 3):
        m0_rot = np.rot90(c0[k], k=1)[act]
        m90 = c90[k][act]
        corr = abs(float(np.dot(m0_rot, m90))) / (np.linalg.norm(m0_rot) * np.linalg.norm(m90))
        assert corr > 0.999, f"Pinned petal mode {k} not rotation-invariant (corr={corr:.5f})"


@pytest.mark.parametrize("bad_basis", ["dm-kl", "dm-fourier"])
def test_mvm_fail_fast_interlock(tmp_path: Path, bad_basis: str) -> None:
    proc = subprocess.run(
        [
            str(SIM_SCRIPT),
            "--wfs-recon",
            "mvm",
            "--cm-basis",
            bad_basis,
            "--outdir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 2, f"Expected exit 2, got {proc.returncode}: {proc.stdout}\n{proc.stderr}"
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert "mvm" in combined and bad_basis in combined


CMODES_LOCKSTEP_DRIVER_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "ImageStreamIO/ImageStreamIO.h"

/* Args: <prefix> <nbmode> <nstep> <delay> <sleep_us_every_tb> <tbuff> <turb.bin> <res.bin> <dm.bin> <ol.bin> */
int main(int argc, char **argv)
{
    if (argc < 11) {
        fprintf(stderr, "usage: %s pfx nb nstep delay pause_us tbuff turb res dm ol\n", argv[0]);
        return 2;
    }
    const char *pfx   = argv[1];
    uint32_t    nb    = (uint32_t) atoi(argv[2]);
    uint32_t    nstep = (uint32_t) atoi(argv[3]);
    uint32_t    delay = (uint32_t) atoi(argv[4]);
    int         p_us  = atoi(argv[5]);
    uint32_t    tbuff = (uint32_t) atoi(argv[6]);

    char nwfs[128], ndm[128], nol[128];
    snprintf(nwfs, sizeof(nwfs), "%smodevalWFS", pfx);
    snprintf(ndm, sizeof(ndm), "%smodevalDM", pfx);
    snprintf(nol, sizeof(nol), "%smodevalOL", pfx);

    IMAGE im_wfs, im_dm, im_ol;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE(nwfs, &im_wfs) != 0) return 10;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE(ndm, &im_dm) != 0) return 11;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE(nol, &im_ol) != 0) return 12;

    int sem_dm = ImageStreamIO_getsemwaitindex(&im_dm, -1);
    int sem_ol = ImageStreamIO_getsemwaitindex(&im_ol, -1);
    ImageStreamIO_semflush(&im_dm, sem_dm);
    ImageStreamIO_semflush(&im_ol, sem_ol);

    size_t tot = (size_t) nstep * nb;
    float *turb = (float *) malloc(sizeof(float) * tot);
    float *res  = (float *) calloc(tot, sizeof(float));
    float *dm   = (float *) calloc(tot, sizeof(float));
    float *ol   = (float *) calloc(tot, sizeof(float));
    float *hist = (float *) calloc((size_t) (nstep + delay + 4u) * nb, sizeof(float));
    if (!turb || !res || !dm || !ol || !hist) return 13;

    FILE *ft = fopen(argv[7], "rb");
    if (!ft || fread(turb, sizeof(float), tot, ft) != tot) return 14;
    fclose(ft);

    for (uint32_t t = 0; t < nstep; t++) {
        uint64_t c_dm0 = im_dm.md[0].cnt0;
        uint64_t c_ol0 = im_ol.md[0].cnt0;
        float *w = im_wfs.array.F;
        im_wfs.md[0].write = 1;
        for (uint32_t m = 0; m < nb; m++) {
            float v = turb[(size_t) t * nb + m] + hist[(size_t) t * nb + m];
            w[m] = v;
            res[(size_t) t * nb + m] = v;
        }
        im_wfs.md[0].cnt0++;
        im_wfs.md[0].write = 0;
        ImageStreamIO_sempost(&im_wfs, -1);

        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += 2;
        while (im_dm.md[0].cnt0 <= c_dm0) {
            if (ImageStreamIO_semtimedwait(&im_dm, sem_dm, &ts) != 0) return 20;
        }
        while (im_ol.md[0].cnt0 <= c_ol0) {
            if (ImageStreamIO_semtimedwait(&im_ol, sem_ol, &ts) != 0) return 21;
        }
        /* Wait briefly if loopZERO posted imgout before the same-frame loopON write completed */
        while (im_dm.md[0].write != 0 || im_ol.md[0].write != 0) {
            usleep(1);
        }

        memcpy(&dm[(size_t) t * nb], im_dm.array.F, sizeof(float) * nb);
        memcpy(&ol[(size_t) t * nb], im_ol.array.F, sizeof(float) * nb);
        memcpy(&hist[(size_t) (t + delay) * nb], im_dm.array.F, sizeof(float) * nb);

        if (p_us > 0 && tbuff > 0 && ((t + 1u) % tbuff) == 0u) {
            usleep((useconds_t) p_us);
        }
    }

    FILE *f1 = fopen(argv[8], "wb");
    FILE *f2 = fopen(argv[9], "wb");
    FILE *f3 = fopen(argv[10], "wb");
    if (!f1 || !f2 || !f3) return 22;
    fwrite(res, sizeof(float), tot, f1);
    fwrite(dm, sizeof(float), tot, f2);
    fwrite(ol, sizeof(float), tot, f3);
    fclose(f1);
    fclose(f2);
    fclose(f3);

    free(hist);
    free(ol);
    free(dm);
    free(res);
    free(turb);
    return 0;
}
"""


def _compile_driver(tmp_path: Path) -> Path:
    milk_root = os.environ.get("MILK_INSTALL_ROOT", "")
    assert milk_root, "MILK_INSTALL_ROOT must be set (source env.sh)"
    src = tmp_path / "cmodes_driver.c"
    exe = tmp_path / "cmodes_driver"
    src.write_text(CMODES_LOCKSTEP_DRIVER_C, encoding="utf-8")
    inc = Path(milk_root) / "include"
    lib = Path(milk_root) / "lib"
    subprocess.run(
        [
            "gcc",
            "-O2",
            str(src),
            "-o",
            str(exe),
            f"-I{inc}",
            f"-I{inc / 'ImageStreamIO'}",
            f"-L{lib}",
            f"-Wl,-rpath,{lib}",
            "-lImageStreamIO",
            "-lpthread",
            "-lm",
        ],
        check=True,
    )
    return exe


@pytest.mark.skipif(
    not (_have_bin("cacao-fpsexec-mfilt") and _have_bin("milk-fpsexec-mlt-cmodes")),
    reason="mfilt or mlt-cmodes not built",
)
def test_cmodes_live_whitenoise_bumpless_and_vibration(tmp_path: Path) -> None:
    """End-to-end live SHM verification of mfilt + mlt-cmodes across 3 gates:
      Gate A: 40 nm pure white-noise null safety (<= 1.01x amp, 0 active notches)
      Gate B: Bumpless mid-run Q rotation swap with AR(48) history re-projection
              and strict outer modevalOL invariance (< 1e-4)
      Gate C: Correlated multi-mode narrowband vibration rejection (>= 15% WFE drop)
    """
    env = _make_private_env(tmp_path / "shm")
    driver = _compile_driver(tmp_path)

    loop_idx = 79
    pfx = f"aol{loop_idx}_"
    mfilt_fps = f"mfilt-{loop_idx}"
    cm_fps = f"cmodes-{loop_idx}"
    NB = 48
    M_ROT = 32
    P_ORD = 48
    TBUFF = 128

    def _cleanup() -> None:
        for fps in (cm_fps, mfilt_fps):
            subprocess.run(["milk-fps-runstop", "-q", fps], env=env, check=False)
            subprocess.run(["milk-fps-rm", "-f", "-q", "--ignore-missing", fps], env=env, check=False)
        subprocess.run(
            ["milk-stream-rm", "-r", "-f", "-q", "--ignore-missing", f"^{pfx}"],
            env=env,
            check=False,
        )

    _cleanup()
    try:
        # Create WFS modal input stream via cacao-cli @calc
        subprocess.run(
            ["cacao-cli", "-q"],
            input=f'@calc "@S:{pfx}modevalWFS = zeros({NB}, 1)"\nexit\n',
            text=True,
            env=env,
            check=True,
        )
        subprocess.run(["milk-fps-init", "-q", mfilt_fps, "cacao-fpsexec-mfilt"], env=env, check=True)
        subprocess.run(
            [
                "milk-fps-set",
                "-q",
                f"{mfilt_fps}.AOloopindex={loop_idx}",
                f"{mfilt_fps}.inmval={pfx}modevalWFS",
                f"{mfilt_fps}.outmval={pfx}modevalDM",
                f"{mfilt_fps}.loopgain=0.30",
                f"{mfilt_fps}.loopmult=0.98",
                f"{mfilt_fps}.looplimit=2.0",
                f"{mfilt_fps}.comp.OLmodes=ON",
                f"{mfilt_fps}.comp.WFSfact=1.0",
                f"{mfilt_fps}.comp.latencyhardwfr=1.0",
                f"{mfilt_fps}.comp.latencysoftwfr=1.0",
                f"{mfilt_fps}.comp.tbuff=ON",
                f"{mfilt_fps}.comp.tbuffsize={TBUFF}",
                f"{mfilt_fps}.cmodes.nbmode={M_ROT}",
                f"{mfilt_fps}.cmodes.nbnotch=8",
                f"{mfilt_fps}.cmodes.notch_order={P_ORD}",
                f"{mfilt_fps}.cmodes.max_notch=0.20",
                f"{mfilt_fps}.cmodes.enable=OFF",
                f"{mfilt_fps}.cmodes.notch_enable=OFF",
                f"{mfilt_fps}.loopON=ON",
                f"{mfilt_fps}.procinfo.loopcntMax=-1",
                f"{mfilt_fps}.procinfo.triggermode=3",
                f"{mfilt_fps}.procinfo.triggersname={pfx}modevalWFS",
            ],
            env=env,
            check=True,
        )
        subprocess.run(["milk-fps-runstart", "-q", mfilt_fps], env=env, check=True)
        subprocess.run(
            ["milk-stream-wait", "-q", "-t", "15", f"{pfx}modevalDM", f"{pfx}modevalOL_buff"],
            env=env,
            check=True,
        )

        # Launch async mlt-cmodes solver
        subprocess.run(["milk-fps-init", "-q", cm_fps, "milk-fpsexec-mlt-cmodes"], env=env, check=True)
        subprocess.run(
            [
                "milk-fps-set",
                "-q",
                f"{cm_fps}.AOloopindex={loop_idx}",
                f"{cm_fps}.inol={pfx}modevalOL_buff",
                f"{cm_fps}.inwfs={pfx}modevalWFS_buff",
                f"{cm_fps}.inpfres=none",
                f"{cm_fps}.inpfstat=none",
                f"{cm_fps}.inrecvar=none",
                f"{cm_fps}.nbmode={M_ROT}",
                f"{cm_fps}.nbnotch=8",
                f"{cm_fps}.notch_order={P_ORD}",
                f"{cm_fps}.win_frames=1024",
                f"{cm_fps}.min_frames=512",
                f"{cm_fps}.update_stride=1",
                f"{cm_fps}.fs_hz=1000.0",
                f"{cm_fps}.latency_fr=2.0",
                f"{cm_fps}.cl_hp_hz=20.0",
                f"{cm_fps}.vib_snr_db=6.0",
                f"{cm_fps}.oos_gain_min=0.05",
                f"{cm_fps}.min_swap_sec=0.05",
                f"{cm_fps}.swap_thresh=0.02",
                f"{cm_fps}.procinfo.loopcntMax=-1",
                f"{cm_fps}.procinfo.triggermode=3",
                f"{cm_fps}.procinfo.triggersname={pfx}modevalOL_buff",
            ],
            env=env,
            check=True,
        )
        subprocess.run(["milk-fps-runstart", "-q", cm_fps], env=env, check=True)
        subprocess.run(
            ["milk-stream-wait", "-q", "-t", "15", f"{pfx}cmodes_Q", f"{pfx}cmodes_params"],
            env=env,
            check=True,
        )

        def run_sequence(
            turb: np.ndarray, tag: str, pause_us: int = 15000
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            tb = tmp_path / f"{tag}_turb.bin"
            rb = tmp_path / f"{tag}_res.bin"
            db = tmp_path / f"{tag}_dm.bin"
            ob = tmp_path / f"{tag}_ol.bin"
            np.ascontiguousarray(turb, dtype=np.float32).tofile(tb)
            subprocess.run(
                [
                    str(driver),
                    pfx,
                    str(NB),
                    str(turb.shape[0]),
                    "2",
                    str(pause_us),
                    str(TBUFF),
                    str(tb),
                    str(rb),
                    str(db),
                    str(ob),
                ],
                env=env,
                check=True,
                timeout=30,
            )
            res = np.fromfile(rb, dtype=np.float32).reshape(turb.shape)
            dm = np.fromfile(db, dtype=np.float32).reshape(turb.shape)
            ol = np.fromfile(ob, dtype=np.float32).reshape(turb.shape)
            return res, dm, ol

        def fps_get(key: str) -> str:
            import re

            fps_name, sub = key.split(".", 1)
            out = subprocess.check_output(["milk-fps-info", fps_name], env=env, text=True)
            clean = re.sub(r"\x1b\[[0-9;]*m", "", out)
            for line in clean.splitlines():
                parts = line.split()
                for idx, tok in enumerate(parts):
                    if tok in (sub, "." + sub) and idx + 2 < len(parts):
                        return parts[idx + 2]
            raise KeyError(f"FPS key {key} not found in milk-fps-info {fps_name}:\n{clean}")

        # --- GATE A: 40 nm pure white noise null test ---
        rng = np.random.default_rng(12345)
        sig_m = 0.020 / np.sqrt(NB)  # 40 nm OPD total = 0.020 um DM total
        wn_turb = rng.normal(0.0, sig_m, size=(1536, NB)).astype(np.float32)

        subprocess.run(["milk-fps-set", "-q", f"{mfilt_fps}.loopZERO=ON"], env=env, check=True)
        res_off, _, _ = run_sequence(wn_turb, "wn_off", pause_us=0)
        rms_off = float(np.sqrt(np.mean(np.sum(res_off[640:] ** 2, axis=1))))

        subprocess.run(
            [
                "milk-fps-set",
                "-q",
                f"{cm_fps}.reset_hist=ON",
                f"{mfilt_fps}.loopZERO=ON",
                f"{mfilt_fps}.cmodes.enable=ON",
                f"{mfilt_fps}.cmodes.notch_enable=ON",
            ],
            env=env,
            check=True,
        )
        res_on, _, _ = run_sequence(wn_turb, "wn_on", pause_us=20000)
        time.sleep(0.15)
        rms_on = float(np.sqrt(np.mean(np.sum(res_on[640:] ** 2, axis=1))))
        ratio = rms_on / max(rms_off, 1e-12)
        n_act_wn = int(fps_get(f"{cm_fps}.out.n_notch_active"))
        print(f"[Gate A] White-noise ratio={ratio:.5f} (limit 1.01), active_notches={n_act_wn}")
        assert ratio <= 1.01, f"White-noise amplification violated: {ratio:.4f} > 1.01"
        assert n_act_wn == 0, f"Spurious AR notch activated on pure white noise: {n_act_wn}"

        # --- GATE B & C: Correlated multi-mode narrowband vibration + bumpless live Q swap ---
        n_vib = 2560
        t_ax = np.arange(n_vib, dtype=np.float64) / 1000.0
        v1 = np.zeros(NB, dtype=np.float64)
        v2 = np.zeros(NB, dtype=np.float64)
        v1[:16] = np.cos(np.linspace(0.0, 2.3, 16))
        v1 /= np.linalg.norm(v1)
        v2[4:24] = np.sin(np.linspace(0.3, 3.1, 20))
        v2 -= np.dot(v2, v1) * v1
        v2 /= np.linalg.norm(v2)

        turb_v = np.zeros((n_vib, NB), dtype=np.float64)
        for m in range(NB):
            e = rng.normal(0.0, 0.002, size=n_vib)
            for t in range(1, n_vib):
                turb_v[t, m] = 0.96 * turb_v[t - 1, m] + e[t]
        vib_sig = (
            np.outer(0.035 * np.sin(2.0 * np.pi * 31.2 * t_ax), v1)
            + np.outer(0.025 * np.sin(2.0 * np.pi * 49.3 * t_ax + 0.7), v2)
        )
        turb_v = (turb_v + vib_sig).astype(np.float32)

        # Baseline: CMODES OFF
        subprocess.run(
            [
                "milk-fps-set",
                "-q",
                f"{mfilt_fps}.cmodes.enable=OFF",
                f"{mfilt_fps}.cmodes.notch_enable=OFF",
                f"{mfilt_fps}.loopZERO=ON",
            ],
            env=env,
            check=True,
        )
        res_v_off, _, ol_v_off = run_sequence(turb_v, "vib_off", pause_us=0)
        wfe_off = float(np.sqrt(np.mean(np.sum(res_v_off[1400:] ** 2, axis=1))))

        # CMODES ON (live mid-run Q swap + AR(48) history re-projection)
        subprocess.run(
            [
                "milk-fps-set",
                "-q",
                f"{cm_fps}.reset_hist=ON",
                f"{mfilt_fps}.loopZERO=ON",
                f"{mfilt_fps}.cmodes.enable=ON",
                f"{mfilt_fps}.cmodes.notch_enable=ON",
            ],
            env=env,
            check=True,
        )
        res_v_on, dm_v_on, ol_v_on = run_sequence(turb_v, "vib_on", pause_us=25000)
        time.sleep(0.15)
        wfe_on = float(np.sqrt(np.mean(np.sum(res_v_on[1400:] ** 2, axis=1))))

        swaps = int(fps_get(f"{mfilt_fps}.cmodes.swaps"))
        k_cl = int(fps_get(f"{cm_fps}.out.k_cl"))
        n_notch = int(fps_get(f"{cm_fps}.out.n_notch_active"))
        max_db = float(fps_get(f"{cm_fps}.out.max_vib_db"))
        vr_pct = float(fps_get(f"{cm_fps}.out.notch_vr_pct"))
        orth_err = float(fps_get(f"{mfilt_fps}.cmodes.orth_err"))

        ol_diff = float(np.sqrt(np.mean(np.sum((ol_v_on[1400:] - ol_v_off[1400:]) ** 2, axis=1))))
        dm_step_rms = np.sqrt(np.sum(np.diff(dm_v_on[400:], axis=0) ** 2, axis=1))
        med_step = float(np.median(dm_step_rms))
        max_step = float(np.max(dm_step_rms))
        red_pct = 100.0 * (wfe_off - wfe_on) / max(wfe_off, 1e-12)

        print(
            f"[Gate B/C] swaps={swaps} orth_err={orth_err:.2e} k_cl={k_cl} notch={n_notch} "
            f"max_db={max_db:.1f}dB vr={vr_pct:.1f}% ol_diff={ol_diff:.2e} "
            f"dm_step(med/max)={med_step:.4f}/{max_step:.4f}um WFE_red={red_pct:.2f}%"
        )

        assert swaps >= 1, f"Expected >= 1 live atomic Q swap, got {swaps}"
        assert orth_err < 1.0e-3, f"High orthogonality error: {orth_err}"
        assert ol_diff < 1.0e-4, f"Outer modevalOL drifted under CMODES rotation: {ol_diff}"
        assert max_step < max(0.055, 4.0 * med_step), (
            f"Swap transient spike: max_step={max_step:.4f} um vs med={med_step:.4f} um"
        )
        assert red_pct >= 15.0, (
            f"Expected >= 15% vibration WFE cut, got {red_pct:.2f}% "
            f"(off={wfe_off:.5f}, on={wfe_on:.5f})"
        )
    finally:
        _cleanup()


def test_trim_spider_mask_multi_island_generic(tmp_path: Path) -> None:
    """Generic BFS multi-island spider-bridge trimming in calib_masks_slave.py:
      1. 1-island unobstructed pupil -> exact 0 actuators trimmed (even with low-dmmap CO rim).
      2. 4-vane spider pupil -> trims low-dmmap spider-bridging actuators while sparing
         low-dmmap single-island CO-rim actuators (prevents cross-CO slaving cliffs).
      3. 3-vane (120-deg) spider pupil & 90-deg rotated 4-vane pupil -> exact multi-geometry
         generality and rotation invariance.
    """
    helper = Path(__file__).resolve().parent.parent / "benches" / "ao3k_scexao" / "calib_masks_slave.py"
    nact = 32
    npup = 128
    yy, xx = np.indices((nact, nact), dtype=np.float64)
    c = 0.5 * (nact - 1)
    rr = np.hypot(xx - c, yy - c)
    ctrl = ((rr <= 13.5) & (rr >= 4.5)).astype(np.float32)

    py, px = np.indices((npup, npup), dtype=np.float64)
    pc = 0.5 * (npup - 1)
    pr = np.hypot(px - pc, py - pc)
    base_pup = (pr <= 0.44 * npup) & (pr >= 0.14 * npup)

    def _run_trim(tag: str, pup_mask: np.ndarray, dmmap: np.ndarray) -> np.ndarray:
        cm_p = tmp_path / f"ctrl_{tag}.fits"
        dm_p = tmp_path / f"dmmap_{tag}.fits"
        pu_p = tmp_path / f"pup_{tag}.fits"
        out_p = tmp_path / f"out_{tag}.fits"
        fits.writeto(cm_p, ctrl, overwrite=True)
        fits.writeto(dm_p, dmmap.astype(np.float32), overwrite=True)
        fits.writeto(pu_p, pup_mask.astype(np.float32), overwrite=True)
        subprocess.run(
            [
                sys.executable,
                str(helper),
                "trim-spider-mask",
                "--ctrl-mask",
                str(cm_p),
                "--dmmap",
                str(dm_p),
                "--spider-thr",
                "0.35",
                "--pup",
                str(pu_p),
                "--dm-diam",
                "0.96",
                "--out",
                str(out_p),
            ],
            check=True,
        )
        return np.asarray(fits.getdata(out_p), dtype=np.float64) > 0.5

    # Case 1: 1-island unobstructed pupil with artificially low CO-rim sensitivity -> 0 dropped
    dmmap_1 = np.where(ctrl > 0.5, 1.0, 0.0)
    co_rim = (ctrl > 0.5) & (rr < 5.2)
    dmmap_1[co_rim] = 0.20
    kept_1 = _run_trim("1isl", base_pup, dmmap_1)
    assert np.array_equal(kept_1, ctrl > 0.5), "1-island unobstructed pupil must trim 0 actuators"

    # Case 2: 4-vane diagonal spider pupil with low dmmap on BOTH spider vanes AND single-island CO rim
    dy_p = py - pc
    dx_p = px - pc
    pup_4 = base_pup & (np.abs(np.abs(dx_p) - np.abs(dy_p)) > 2.2)
    dy_a = yy - c
    dx_a = xx - c
    dmmap_4 = np.where(ctrl > 0.5, 1.0, 0.0)
    spider_act = (ctrl > 0.5) & (np.abs(np.abs(dx_a) - np.abs(dy_a)) <= 0.7)
    # Single-island E/W CO-rim actuators (far from diagonal spiders!)
    ew_co_rim = (ctrl > 0.5) & (rr < 5.2) & (np.abs(dy_a) <= 1.2)
    dmmap_4[spider_act] = 0.15
    dmmap_4[ew_co_rim] = 0.20
    kept_4 = _run_trim("4vane", pup_4, dmmap_4)
    assert int((spider_act & (~kept_4)).sum()) == int(spider_act.sum()), (
        "All low-sensitivity multi-island spider-bridging actuators must be trimmed"
    )
    assert int((ew_co_rim & kept_4).sum()) == int(ew_co_rim.sum()), (
        "All low-sensitivity single-island E/W CO-rim actuators must be spared"
    )

    # Case 2b: 90-degree rotation invariance on 4-vane pupil
    kept_4_rot = _run_trim("4vane_rot90", np.rot90(pup_4, 1), np.rot90(dmmap_4, 1))
    assert np.array_equal(kept_4_rot, np.rot90(kept_4, 1)), "trim-spider-mask must be 90-deg rotation invariant"

    # Case 2c: Opaque spider-centered actuators are trimmed even when dmmap > spider_thr
    dmmap_4_hi = np.where(ctrl > 0.5, 1.0, 0.0)
    dmmap_4_hi[spider_act] = 0.55  # above spider_thr=0.35 (simulates wide DM IF wing bleed)
    dmmap_4_hi[ew_co_rim] = 0.20
    kept_4_hi = _run_trim("4vane_opaque_hi", pup_4, dmmap_4_hi)
    assert int((spider_act & (~kept_4_hi)).sum()) >= int(0.8 * spider_act.sum()), (
        "Opaque spider-centered bridging actuators must be trimmed even when dmmap > spider_thr"
    )
    assert int((ew_co_rim & kept_4_hi).sum()) == int(ew_co_rim.sum()), (
        "Single-island E/W CO-rim actuators must still be spared"
    )

    # Case 2d: Completely dark CO-interior actuators (pup_act < 0.06) on multi-island pupil
    # are trimmed even when single-island, while lit CO-rim actuators remain spared.
    ctrl_co = ((rr <= 13.5) & (rr >= 3.4)).astype(np.float32)
    dark_co = (ctrl_co > 0.5) & (rr < 4.2) & (np.abs(dy_a) <= 1.2)
    cm_p2 = tmp_path / "ctrl_darkco.fits"
    dm_p2 = tmp_path / "dmmap_darkco.fits"
    pu_p2 = tmp_path / "pup_darkco.fits"
    out_p2 = tmp_path / "out_darkco.fits"
    fits.writeto(cm_p2, ctrl_co, overwrite=True)
    fits.writeto(dm_p2, np.where(ctrl_co > 0.5, 1.0, 0.0).astype(np.float32), overwrite=True)
    fits.writeto(pu_p2, pup_4.astype(np.float32), overwrite=True)
    subprocess.run(
        [
            sys.executable, str(helper), "trim-spider-mask",
            "--ctrl-mask", str(cm_p2), "--dmmap", str(dm_p2),
            "--spider-thr", "0.35", "--pup", str(pu_p2),
            "--dm-diam", "0.96", "--out", str(out_p2),
        ],
        check=True,
    )
    kept_co = np.asarray(fits.getdata(out_p2), dtype=np.float64) > 0.5
    assert int(dark_co.sum()) > 0 and int((dark_co & kept_co).sum()) == 0, (
        "Completely dark CO-interior actuators (pup_act < 0.06) must be trimmed"
    )
    assert int((ew_co_rim & kept_co).sum()) == int(ew_co_rim.sum()), (
        "Lit single-island CO-rim actuators must still be spared"
    )

    # Case 3: 3-vane (120-deg) spider pupil -> spider vanes trimmed, single-island CO rim spared
    pup_3 = base_pup.copy()
    spider_3 = np.zeros_like(ctrl, dtype=bool)
    for th in (0.0, 2.0 * np.pi / 3.0, -2.0 * np.pi / 3.0):
        proj_p = dx_p * np.cos(th) + dy_p * np.sin(th)
        perp_p = np.abs(-dx_p * np.sin(th) + dy_p * np.cos(th))
        pup_3[(proj_p >= 0.0) & (perp_p <= 2.2)] = False
        proj_a = dx_a * np.cos(th) + dy_a * np.sin(th)
        perp_a = np.abs(-dx_a * np.sin(th) + dy_a * np.cos(th))
        spider_3 |= (ctrl > 0.5) & (proj_a >= 0.0) & (perp_a <= 0.65)
    # Single-island CO-rim actuators strictly opposite to the 0-deg vane (around 180 deg)
    opp_co_rim = (ctrl > 0.5) & (rr < 5.2) & (dx_a < -3.5) & (np.abs(dy_a) <= 1.2)
    dmmap_3 = np.where(ctrl > 0.5, 1.0, 0.0)
    dmmap_3[spider_3] = 0.15
    dmmap_3[opp_co_rim] = 0.20
    kept_3 = _run_trim("3vane", pup_3, dmmap_3)
    assert int((spider_3 & (~kept_3)).sum()) >= int(0.8 * spider_3.sum())
    assert int((opp_co_rim & kept_3).sum()) == int(opp_co_rim.sum()), (
        "Single-island CO-rim actuators on 3-vane pupil must be spared"
    )
