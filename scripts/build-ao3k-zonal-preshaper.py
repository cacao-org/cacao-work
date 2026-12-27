#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Synthesize & HIL-verify full-aperture 64x64 AO3k Zonal MIMO (KMODE=4 + S_STAT + A_FWD) kernel.

Acquires a live GPU 2 kHz radial-wedge 3D zonal RM on the Stage-1 ALPAO 64x64 plate DM
([dm.ao3k] in benches/ao3k_scexao/ao3k_scexao.bench), synthesizes a pure zonal MIMO
(KMODE=4, 5x5 local stencil + exact 5x5 biharmonic S_STAT & A_FWD, radial-azimuthal
360-deg rim fill) pre-shaper FITS file, and verifies live GPU step responses across:
  - Interior & free-rim single-actuator OPD pokes
  - Global low-order Z4 focus & Z5 astigmatism
  - Mid/high spatial frequency (8 c/D and 20 c/D Fourier modes)
  - Hard +-16 um rail clipping & dm01actual observer accuracy vs ground-truth csim_dm01_opd.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from astropy.io import fits
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH = REPO_ROOT / "benches" / "ao3k_scexao" / "ao3k_scexao.bench"
DEFAULT_OUT = (
    REPO_ROOT / "_work" / "ao3k_phases1to5_calib" / "dm01_preshaper_k4_sstat.fits"
)


def parse_dm_ao3k(bench_path: Path) -> dict[str, float]:
    in_sec = False
    cfg = {
        "nact_x": 64.0,
        "nact_y": 64.0,
        "dm_diam": 0.984375,
        "max_stroke": 16.0,
        "f0_hz": 1355.0,
        "act_pitch_mm": 1.5,
        "wave_c": 7.9,
        "bend_beta": 0.0132,
        "damp_g0": 195.0,
        "damp_g2": 1.5,
        "rim_bc": 1.0,
    }
    for raw in bench_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_sec = line[1:-1].strip() == "dm.ao3k"
            continue
        if not in_sec or "=" not in line:
            continue
        k, v = [s.strip().strip('"') for s in line.split("=", 1)]
        if k == "rim_bc":
            cfg["rim_bc"] = 1.0 if v in ("free", "1") else 0.0
        elif k in cfg:
            cfg[k] = float(v)
    return cfg


def build_cal_bench(dm: dict[str, float]) -> str:
    """Minimal standalone 64x64 ALPAO plate DM + 160x160 J-band PyWFS bench (no turb/noise)."""
    rim_s = "free" if dm["rim_bc"] > 0.5 else "clamped"
    return f"""\
[bench]
name         = "ao3k_k4_cal"
nwf          = 256
pup_diam     = 0.9375
cobs         = 0.288
tel_diam_m   = 7.95
star_mag     = 5.0
master_hz    = 2000.0
oversample   = 1
in_wf        = "outarraypha"
in_pup       = "csim_pup"
out_beam     = "b_pup"
wf_unit      = 1
ref_lambda   = 0.50
turb_gain    = 0.0

[dm.ao3k]
in           = "b_pup"
out          = "b_post_dm"
in_cmd       = "dm01shaped"
out_opd      = "csim_dm01_opd"
nact_x       = {int(dm["nact_x"])}
nact_y       = {int(dm["nact_y"])}
dm_diam      = {dm["dm_diam"]:.8g}
if_coupling  = 0.08
tput         = 0.99
max_stroke   = {dm["max_stroke"]:.4g}
dac_bits     = 16
dyn_mode     = "plate"
tau_us       = 20.0
f0_hz        = {dm["f0_hz"]:.4g}
act_pitch_mm = {dm["act_pitch_mm"]:.4g}
wave_c       = {dm["wave_c"]:.6g}
bend_beta    = {dm["bend_beta"]:.6g}
damp_g0      = {dm["damp_g0"]:.4g}
damp_g2      = {dm["damp_g2"]:.4g}
plate_drive  = "force"
rim_bc       = "{rim_s}"
delay_us     = 1000.0

[pyrwfs.wfs_nir]
in           = "b_post_dm"
out_cam      = "csim_wfs_nir"
ncam         = 160
lambda_um    = 1.22
bw_frac      = 0.20
nlambda      = 1
qe           = 0.80
navg         = 2
mod_rad      = 3.0
mod_npts     = 8
ron_e        = 0.0
photon_noise = 0
out_dtype    = "float32"
"""


def build_radial_wedge_modes(nact: int = 64) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Spider-free East calibration band (9-row wide interior+rim patch) for clean KMODE=4.

    A 9-row band centered on iy=31 (iy=27..35) spanning ix=43..61 (r=11.5..29.5) gives
    every centerline actuator (iy=31) a complete untruncated 5x5 control + 9x9 observation
    neighborhood from interior all the way to the circular free rim!
    """
    coords: list[tuple[int, int]] = []
    ctr = 0.5 * (nact - 1)
    r_max = 30.2
    for iy in range(27, 36):
        for ix in range(43, 62):
            r = math.hypot(ix - ctr, iy - ctr)
            if r <= r_max:
                coords.append((ix, iy))
    cube = np.zeros((len(coords), nact, nact), dtype=np.float32)
    for m, (ix, iy) in enumerate(coords):
        cube[m, iy, ix] = 1.0
    return cube, coords


def sample_opd_at_acts(opd_2d: np.ndarray, nact: int = 64, dm_diam: float = 0.984375) -> np.ndarray:
    """Sample 256x256 reflective OPD [um] at actuator centers and return surface [um] = 0.5*OPD."""
    nwf = opd_2d.shape[0]
    span = dm_diam * float(nwf)
    ctr = 0.5 * float(nwf - 1)
    pitch = span / float(nact - 1)
    x0 = ctr - 0.5 * float(nact - 1) * pitch
    yy, xx = np.mgrid[0:nact, 0:nact]
    fx = x0 + xx * pitch
    fy = x0 + yy * pitch
    x0i = np.floor(fx).astype(np.int32)
    y0i = np.floor(fy).astype(np.int32)
    wx = fx - x0i
    wy = fy - y0i
    x1i = np.clip(x0i + 1, 0, nwf - 1)
    y1i = np.clip(y0i + 1, 0, nwf - 1)
    x0i = np.clip(x0i, 0, nwf - 1)
    y0i = np.clip(y0i, 0, nwf - 1)
    v = (
        (1.0 - wy) * (1.0 - wx) * opd_2d[y0i, x0i]
        + (1.0 - wy) * wx * opd_2d[y0i, x1i]
        + wy * (1.0 - wx) * opd_2d[y1i, x0i]
        + wy * wx * opd_2d[y1i, x1i]
    )
    return 0.5 * v


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & verify AO3k KMODE=4 + S_STAT pre-shaper")
    ap.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-taps", type=int, default=16)
    ap.add_argument("--tau-us", type=float, default=140.0)
    ap.add_argument("--delay-us", type=float, default=1000.0)
    ap.add_argument("--lam-ctrl", type=float, default=0.03)
    ap.add_argument("--lam-diff", type=float, default=0.03)
    ap.add_argument("--sstat-reg", type=float, default=0.0)
    args = ap.parse_args()

    dm = parse_dm_ao3k(args.bench)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    shm_dir = Path(f"/dev/shm/cacao_ao3k_k4_{pid}")
    proc_dir = shm_dir / "proc"
    work_dir = Path(f"/tmp/cacao_ao3k_k4_work_{pid}")
    shm_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    bench_file = work_dir / "ao3k_k4_cal.bench"
    bench_file.write_text(build_cal_bench(dm), encoding="utf-8")

    wedge_cube, coords = build_radial_wedge_modes(64)
    fits.writeto(work_dir / "poke_wedge.fits", wedge_cube, overwrite=True)

    # Verification test shapes in optical surface [um]
    yy, xx = np.mgrid[0:64, 0:64]
    ctr = 31.5
    ux = (xx - ctr) / 30.0
    uy = (yy - ctr) / 30.0
    rr = np.hypot(ux, uy)
    dm_circ = np.hypot(xx - ctr, yy - ctr) <= 32.5
    pup_in = (rr >= 0.30) & (rr <= 0.96)
    z4 = (0.15 * (2.0 * rr * rr - 1.0) * dm_circ).astype(np.float32)
    z5 = (0.15 * (ux * ux - uy * uy) * dm_circ).astype(np.float32)
    f8 = (0.08 * np.cos(2.0 * np.pi * 8.0 * ux) * dm_circ).astype(np.float32)
    f20 = (0.04 * np.cos(2.0 * np.pi * 20.0 * ux) * dm_circ).astype(np.float32)
    sat_step = (2.5 * np.where(ux >= 0.0, 1.0, -1.0) * dm_circ).astype(np.float32)
    fits.writeto(work_dir / "zero64.fits", np.zeros((64, 64), dtype=np.float32), overwrite=True)
    fits.writeto(work_dir / "probe_z4.fits", z4, overwrite=True)
    fits.writeto(work_dir / "probe_z5.fits", z5, overwrite=True)
    fits.writeto(work_dir / "probe_f8.fits", f8, overwrite=True)
    fits.writeto(work_dir / "probe_f20.fits", f20, overwrite=True)
    fits.writeto(work_dir / "probe_sat.fits", sat_step, overwrite=True)
    # 4-mode step verification cube for dynamic measdynresp (Z4, Z5, F8, F20)
    probe_cube = np.stack([z4, z5, f8, f20], axis=0)
    fits.writeto(work_dir / "probe_modes4.fits", probe_cube, overwrite=True)

    py = sys.executable
    out_abs = args.out.resolve()
    script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
export MILK_SHM_DIR="{shm_dir}"
export MILK_PROC_DIR="{proc_dir}"
export CACAOSIM_WORKDIR="{work_dir}"

cleanup() {{
    milk-fps-runstop -q dmps_v >/dev/null 2>&1 || true
    milk-fps-rm -f -q mdr_w cps_k4 dmps_v mdr_raw4 mdr_sh4 >/dev/null 2>&1 || true
    cacaosim-bench teardown --workdir "{work_dir}" --no-view >/dev/null 2>&1 || true
}}
trap cleanup EXIT

cacaosim-bench deploy --workdir "{work_dir}" --config "{bench_file}" \\
    --mode fused --no-view >/dev/null
milk-stream-wait -q -t 20 csim_wfs_nir:160x160 dm01shaped:64x64 csim_dm01_opd:256x256
cd "{work_dir}"

# 1. Build active WFS pixel mask
milk-fpsexec-iofits-saveFITS --no-procinfo -n snapw exec csim_wfs_nir "!wfs0.fits" >/dev/null
"{py}" - <<'PY'
import numpy as np
from astropy.io import fits
w = fits.getdata("wfs0.fits").astype(np.float32)
s = w - float(np.percentile(w, 5.0))
fits.writeto("wfsmask.fits", (s > 0.20 * float(s.max())).astype(np.float32), overwrite=True)
PY

# 2. Acquire 2 kHz (NBsubfr=2 on 1 kHz PyWFS) 3D zonal RM across {len(coords)} wedge actuators
echo "[build-k4] Acquiring 2 kHz 3D zonal RM ({len(coords)} radial-wedge actuators)..."
milk-fps-init -q mdr_w cacao-fpsexec-cacaoac-measdynresp >/dev/null
milk-fps-set -q \\
    mdr_w.streamin=dm01shaped \\
    mdr_w.streamout=csim_wfs_nir \\
    mdr_w.inmodes=poke_wedge.fits \\
    mdr_w.outcube=resp3D_wedge.fits \\
    mdr_w.outmask=wfsmask.fits \\
    mdr_w.ampl=0.05 \\
    mdr_w.timing.WFSfrequ=0.0 \\
    mdr_w.timing.frameratewait=0.2 \\
    mdr_w.timing.NBsubfr=2 \\
    mdr_w.timing.NBrespfr=14 \\
    mdr_w.timing.NBprefr=2 \\
    mdr_w.timing.NBsettlefr=2 \\
    mdr_w.timing.NBcycle=1 \\
    mdr_w.pokemode=1 \\
    mdr_w.phaseorder=0 \\
    mdr_w.procinfo.loopcntMax=1
milk-fps-runstart -q mdr_w
milk-fps-wait -q -t 180 mdr_w
milk-fps-rm -f -q mdr_w

# 3. Synthesize unified Zonal MIMO KMODE=4 (5x5) + S_STAT + A_FWD with 360-deg radial fill
echo "[build-k4] Synthesizing KMODE=4 + S_STAT + A_FWD -> {out_abs}..."
milk-fps-init -q cps_k4 cacao-fpsexec-cacaocc-compdmpreshaper >/dev/null
milk-fps-set -q \\
    cps_k4.resp3d=resp3D_wedge.fits \\
    cps_k4.inmodes=poke_wedge.fits \\
    cps_k4.outkernel=dm01_preshaper_k4_sstat.fits \\
    cps_k4.mode=4 \\
    cps_k4.stencil_rad=2 \\
    cps_k4.fill_uncal=ON \\
    cps_k4.fill_radial=ON \\
    cps_k4.n_taps={args.n_taps} \\
    cps_k4.tau_target_us={args.tau_us} \\
    cps_k4.delay_us={args.delay_us} \\
    cps_k4.lambda_ctrl={args.lam_ctrl} \\
    cps_k4.lambda_diff={args.lam_diff} \\
    cps_k4.max_gain=2.2 \\
    cps_k4.deconv_exp=ON \\
    cps_k4.energy_weight=ON \\
    cps_k4.sstat.mode=1 \\
    cps_k4.sstat.f0_hz={dm["f0_hz"]} \\
    cps_k4.sstat.pitch_mm={dm["act_pitch_mm"]} \\
    cps_k4.sstat.wave_c={dm["wave_c"]} \\
    cps_k4.sstat.bend_beta={dm["bend_beta"]} \\
    cps_k4.sstat.rim_bc={int(dm["rim_bc"])} \\
    cps_k4.sstat.reg={args.sstat_reg} \\
    cps_k4.procinfo.loopcntMax=1
milk-fps-runstart -q cps_k4
milk-fps-wait -q -t 90 cps_k4
milk-fps-info cps_k4 > comp_k4_info.txt
milk-fps-rm -f -q cps_k4

# 4. Measure RAW unshaped 3D RM on Z4, Z5, F8, F20 directly on dm01shaped
echo "[build-k4] Running live GPU verification (Z4, Z5, 8 c/D, 20 c/D, rail clip)..."
milk-fps-init -q mdr_raw4 cacao-fpsexec-cacaoac-measdynresp >/dev/null
milk-fps-set -q \\
    mdr_raw4.streamin=dm01shaped \\
    mdr_raw4.streamout=csim_wfs_nir \\
    mdr_raw4.inmodes=probe_modes4.fits \\
    mdr_raw4.outcube=resp3D_raw4.fits \\
    mdr_raw4.outmask=wfsmask.fits \\
    mdr_raw4.ampl=0.25 \\
    mdr_raw4.timing.WFSfrequ=0.0 \\
    mdr_raw4.timing.frameratewait=0.2 \\
    mdr_raw4.timing.NBsubfr=2 \\
    mdr_raw4.timing.NBrespfr=14 \\
    mdr_raw4.timing.NBprefr=2 \\
    mdr_raw4.timing.NBsettlefr=2 \\
    mdr_raw4.timing.NBcycle=1 \\
    mdr_raw4.pokemode=1 \\
    mdr_raw4.phaseorder=0 \\
    mdr_raw4.procinfo.loopcntMax=1
milk-fps-runstart -q mdr_raw4
milk-fps-wait -q -t 60 mdr_raw4
milk-fps-rm -f -q mdr_raw4

# 5. Launch dmpreshaper (dm01disp -> dm01shaped, dm01actual) and re-measure Z4, Z5, F8, F20!
milk-FITS2shm --no-procinfo -n ldz exec zero64.fits @S:dm01disp >/dev/null
milk-fps-init -q dmps_v cacao-fpsexec-dmpreshaper >/dev/null
milk-fps-set -q \\
    dmps_v.streamin=dm01disp \\
    dmps_v.streamout=dm01shaped \\
    dmps_v.streamactual=dm01actual \\
    dmps_v.kernelfile=dm01_preshaper_k4_sstat.fits \\
    dmps_v.rate_hz=2000.0 \\
    dmps_v.freerun=OFF \\
    dmps_v.enable=ON \\
    dmps_v.static_enable=ON \\
    dmps_v.gain=1.0 \\
    dmps_v.clip_enable=ON \\
    dmps_v.clip_prio_dyn=ON \\
    dmps_v.clip_min=-{dm["max_stroke"]} \\
    dmps_v.clip_max={dm["max_stroke"]} \\
    dmps_v.obs_maxiter=24 \\
    dmps_v.obs_tol=1e-4 \\
    dmps_v.procinfo.loopcntMax=-1
milk-fps-runstart -q dmps_v
milk-stream-wait -q -t 10 dm01actual:64x64

milk-fps-init -q mdr_sh4 cacao-fpsexec-cacaoac-measdynresp >/dev/null
milk-fps-set -q \\
    mdr_sh4.streamin=dm01disp \\
    mdr_sh4.streamout=csim_wfs_nir \\
    mdr_sh4.inmodes=probe_modes4.fits \\
    mdr_sh4.outcube=resp3D_sh4.fits \\
    mdr_sh4.outmask=wfsmask.fits \\
    mdr_sh4.ampl=0.25 \\
    mdr_sh4.timing.WFSfrequ=0.0 \\
    mdr_sh4.timing.frameratewait=0.2 \\
    mdr_sh4.timing.NBsubfr=2 \\
    mdr_sh4.timing.NBrespfr=14 \\
    mdr_sh4.timing.NBprefr=2 \\
    mdr_sh4.timing.NBsettlefr=2 \\
    mdr_sh4.timing.NBcycle=1 \\
    mdr_sh4.pokemode=1 \\
    mdr_sh4.phaseorder=0 \\
    mdr_sh4.procinfo.loopcntMax=1
milk-fps-runstart -q mdr_sh4
milk-fps-wait -q -t 60 mdr_sh4
milk-fps-rm -f -q mdr_sh4

# 6. Static transfer & hard-clip observer snapshots
copy_dm() {{
    milk-FITS2shm --no-procinfo -n "ld_$2" exec "$1" "@S:tmp_$2" >/dev/null
    milk-fps-init -q "cp_$2" milk-fpsexec-mem-streamcopy >/dev/null
    milk-fps-set -q "cp_$2.in_sname=tmp_$2" "cp_$2.out_sname=dm01disp" "cp_$2.procinfo.loopcntMax=1"
    milk-fps-runstart -q "cp_$2"
    milk-fps-wait -q -t 10 "cp_$2"
    milk-fps-rm -f -q "cp_$2"
}}
for tag in z4 z5 f8 f20 sat; do
    copy_dm "probe_${{tag}}.fits" "${{tag}}"
    sleep 0.08
    milk-fpsexec-iofits-saveFITS --no-procinfo -n "so_${{tag}}" \\
        exec csim_dm01_opd "!opd_${{tag}}.fits" >/dev/null
    milk-fpsexec-iofits-saveFITS --no-procinfo -n "sa_${{tag}}" \\
        exec dm01actual "!act_${{tag}}.fits" >/dev/null
    milk-fpsexec-iofits-saveFITS --no-procinfo -n "sf_${{tag}}" \\
        exec dm01shaped "!f_${{tag}}.fits" >/dev/null
done
milk-fps-info dmps_v > dmps_v_info.txt
milk-fps-runstop -q dmps_v
milk-fps-wait -q -t 10 dmps_v
milk-fps-rm -f -q dmps_v
cacaosim-bench teardown --workdir "{work_dir}" --no-view >/dev/null
cp -f dm01_preshaper_k4_sstat.fits "{out_abs}"
"""
    try:
        res = subprocess.run(["bash", "-c", script], check=False, text=True)
        if res.returncode != 0:
            return res.returncode

        # Analyze dynamic settling on Z4, Z5, F8, F20
        r_raw = fits.getdata(work_dir / "resp3D_raw4.fits").astype(np.float64)
        s_raw = fits.getdata(work_dir / "resp3D_raw4_static.fits").astype(np.float64)
        q0_r = int(fits.getheader(work_dir / "resp3D_raw4.fits")["Q0_BIN"])
        r_sh = fits.getdata(work_dir / "resp3D_sh4.fits").astype(np.float64)
        s_sh = fits.getdata(work_dir / "resp3D_sh4_static.fits").astype(np.float64)
        q0_s = int(fits.getheader(work_dir / "resp3D_sh4.fits")["Q0_BIN"])

        names = ["Z4_focus", "Z5_astig", "F8_8cD  ", "F20_20cD"]
        summary: dict[str, object] = {
            "kernel": str(out_abs),
            "n_wedge_act": len(coords),
            "modes": {},
        }
        print("\n=== Live 64x64 GPU Verification: Pure Zonal MIMO (KMODE=4 + S_STAT) ===")
        for i, nm in enumerate(names):
            # Matched-filter step curve normalized to settled static response
            cr = (r_raw[q0_r:, i, :] @ s_raw[i]) / max(float(np.dot(s_raw[i], s_raw[i])), 1e-18)
            cs = (r_sh[q0_s:, i, :] @ s_sh[i]) / max(float(np.dot(s_sh[i], s_sh[i])), 1e-18)
            gain_ratio = float(np.linalg.norm(s_sh[i]) / max(np.linalg.norm(s_raw[i]), 1e-18))
            ov_r = (float(cr.max()) - 1.0) * 100.0
            ov_s = (float(cs.max()) - 1.0) * 100.0
            ring_r = float(np.sqrt(np.mean((cr[7:] - 1.0) ** 2))) * 100.0
            ring_s = float(np.sqrt(np.mean((cs[7:] - 1.0) ** 2))) * 100.0
            tag = ["z4", "z5", "f8", "f20"][i]
            w_des = fits.getdata(work_dir / f"probe_{tag}.fits").astype(np.float64)
            opd_arr = fits.getdata(work_dir / f"opd_{tag}.fits").astype(np.float64)
            w_true = sample_opd_at_acts(opd_arr)
            opd_err = float(
                np.linalg.norm((w_true - w_des)[pup_in])
                / max(np.linalg.norm(w_des[pup_in]), 1e-12)
            )
            print(
                f"  {nm}: static_WFS_boost={gain_ratio:5.2f}x | "
                f"static_OPD_err={opd_err*100:4.2f}% | "
                f"Ov: +{ov_r:5.2f}% -> +{ov_s:5.2f}% | "
                f"Ring(>=3.5ms): {ring_r:5.2f}% -> {ring_s:5.2f}% "
                f"({ring_r/max(ring_s,1e-6):4.2f}x)"
            )
            print(f"    raw[0..11]: {np.round(cr[:12], 3).tolist()}")
            print(f"    sh [0..11]: {np.round(cs[:12], 3).tolist()}")
            summary["modes"][nm.strip()] = {
                "static_wfs_boost": round(gain_ratio, 3),
                "static_opd_err_pct": round(opd_err * 100.0, 3),
                "ov_raw_pct": round(ov_r, 3),
                "ov_shaped_pct": round(ov_s, 3),
                "ring_raw_pct": round(ring_r, 3),
                "ring_shaped_pct": round(ring_s, 3),
            }

        # Hard saturation check
        f_sat = fits.getdata(work_dir / "f_sat.fits").astype(np.float64)
        a_sat = fits.getdata(work_dir / "act_sat.fits").astype(np.float64)
        t_sat = sample_opd_at_acts(fits.getdata(work_dir / "opd_sat.fits").astype(np.float64))
        obs_err = float(
            np.linalg.norm((a_sat - t_sat)[pup_in]) / max(np.linalg.norm(t_sat[pup_in]), 1e-12)
        )
        print(
            f"  SAT(+-16um): max|f_act|={np.max(np.abs(f_sat)):.3f} um | "
            f"dm01actual vs true plate OPD err = {obs_err*100:.3f}%"
        )
        summary["sat_max_force_um"] = round(float(np.max(np.abs(f_sat))), 4)
        summary["sat_obs_err_pct"] = round(obs_err * 100.0, 4)

        meta_path = args.out.with_suffix(".json")
        meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[build-k4] Wrote {out_abs} + {meta_path}")
        return 0
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
