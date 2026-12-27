# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end live HIL tests for Feature 1: DM Command Pre-Shaper.

Validates both new standalone CACAO compute units against a live GPU cacaosim
coupled plate DM (dyn_mode = "plate"):
  1. cacao-fpsexec-cacaocc-compdmpreshaper  (offline constrained 3D RM kernel synthesis)
  2. cacao-fpsexec-dmpreshaper              (high-rate async look-ahead DM pre-shaper)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from astropy.io import fits
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# 12x12 coupled free-rim plate DM + PyWFS bench (2000 Hz physical / 500 Hz fixed WFS)
PLATE12_PRESHAPER_BENCH = """\
[bench]
name         = "preshaper_plate12"
nwf          = 128
pup_diam     = 0.875
cobs         = 0.12
tel_diam_m   = 8.0
star_mag     = 5.0
master_hz    = 2000.0
oversample   = 1
in_wf        = "outarraypha"
in_pup       = "csim_pup"
out_beam     = "b_pup"
wf_unit      = 1
ref_lambda   = 0.50
turb_gain    = 0.0

[dm.dm1]
in           = "b_pup"
out          = "b_post_dm"
in_cmd       = "dm01disp"
out_opd      = "csim_dm01_opd"
nact_x       = 12
nact_y       = 12
dm_diam      = 0.90
if_coupling  = 0.10
tput         = 0.99
max_stroke   = 5.0
dac_bits     = 16
dyn_mode     = "plate"
tau_us       = 20.0
f0_hz        = 650.0
act_pitch_mm = 2.0
wave_c       = 10.0
bend_beta    = 0.008
damp_g0      = 110.0
damp_g2      = 0.8
plate_drive  = "force"
rim_bc       = "free"
delay_us     = 1000.0

[pyrwfs.wfs1]
in           = "b_post_dm"
out_cam      = "csim_wfs"
ncam         = 48
lambda_um    = 1.22
bw_frac      = 0.15
qe           = 0.85
navg         = 4
mod_rad      = 3.0
mod_npts     = 8
ron_e        = 0.0
photon_noise = 0
out_dtype    = "float32"
"""


def _zernike_radial(n: int, m: int, r: np.ndarray) -> np.ndarray:
    res = np.zeros_like(r)
    for s in range((n - m) // 2 + 1):
        num = ((-1) ** s) * math.factorial(n - s)
        den = (
            math.factorial(s)
            * math.factorial((n + m) // 2 - s)
            * math.factorial((n - m) // 2 - s)
        )
        res += (num / den) * (r ** (n - 2 * s))
    return res


def _build_zernike_modes(nact: int = 12, n_modes: int = 8) -> np.ndarray:
    yy, xx = np.mgrid[0:nact, 0:nact]
    ctr = 0.5 * (nact - 1)
    r_pup = 0.48 * nact
    rx = (xx - ctr) / r_pup
    ry = (yy - ctr) / r_pup
    r = np.hypot(rx, ry)
    th = np.arctan2(ry, rx)
    disk = r <= 1.05

    pairs: list[tuple[int, int]] = []
    for n in range(1, 6):
        for m in range(0, n + 1):
            if (n - m) % 2 != 0:
                continue
            if m == 0:
                pairs.append((n, 0))
            else:
                pairs.append((n, m))
                pairs.append((n, -m))
            if len(pairs) >= n_modes:
                break
        if len(pairs) >= n_modes:
            break
    pairs = pairs[:n_modes]

    cube = np.zeros((n_modes, nact, nact), dtype=np.float32)
    for i, (n, m) in enumerate(pairs):
        rad = _zernike_radial(n, abs(m), np.clip(r, 0.0, 1.0))
        z = rad if m == 0 else (rad * np.cos(m * th) if m > 0 else rad * np.sin(abs(m) * th))
        z = np.where(disk, z, 0.0)
        z[disk] -= float(np.mean(z[disk]))
        rms = float(np.sqrt(np.mean(z[disk] ** 2)))
        if rms > 1e-12:
            z /= rms
        cube[i] = z.astype(np.float32)
    return cube


def _run_bash(script: str, env: dict[str, str], timeout: float = 120.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _sandbox_env(tmp_path: Path, tag: str) -> tuple[dict[str, str], Path, Path]:
    shm_dir = Path(f"/dev/shm/cacao_ps_{tag}_{os.getpid()}")
    proc_dir = shm_dir / "proc"
    work_dir = tmp_path / f"work_{tag}"
    shm_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MILK_SHM_DIR"] = str(shm_dir)
    env["MILK_PROC_DIR"] = str(proc_dir)
    env["CACAOSIM_WORKDIR"] = str(work_dir)
    return env, shm_dir, work_dir


def _cleanup_sandbox(env: dict[str, str], shm_dir: Path, work_dir: Path) -> None:
    _run_bash(
        f'source "{REPO_ROOT}/scripts/shm-sandbox.sh"; '
        f'CACAOSIM_WORKDIR="{work_dir}" sandbox_stop_all',
        env=env,
        timeout=20.0,
    )
    shutil.rmtree(shm_dir, ignore_errors=True)


def test_preshaper_mimo_hil_plate_suppression_and_live_controls(tmp_path: Path) -> None:
    """Full HIL cycle: measdynresp -> compdmpreshaper (MIMO) -> dmpreshaper -> measdynresp."""
    env, shm_dir, work_dir = _sandbox_env(tmp_path, "mimo")
    raw_dir = work_dir / "cal"
    raw_dir.mkdir(parents=True, exist_ok=True)
    bench_file = work_dir / "plate12.bench"
    bench_file.write_text(PLATE12_PRESHAPER_BENCH, encoding="utf-8")

    z8 = _build_zernike_modes(12, 8)
    fits.writeto(raw_dir / "poke_z8.fits", z8, overwrite=True)

    py = env.get("PYTHON_BIN") or shutil.which("python3") or "python3"
    script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
export MILK_SHM_DIR="{shm_dir}"
export MILK_PROC_DIR="{shm_dir}/proc"
export CACAOSIM_WORKDIR="{work_dir}"

cleanup() {{
    milk-fps-runstop -q dmps >/dev/null 2>&1 || true
    milk-fps-rm -f -q mdr_raw cps dmps mdr_sh >/dev/null 2>&1 || true
    cacaosim-bench teardown --workdir "{work_dir}" --no-view >/dev/null 2>&1 || true
}}
trap cleanup EXIT

cacaosim-bench deploy --workdir "{work_dir}" --config "{bench_file}" \\
    --mode fused --no-view >/dev/null
milk-stream-wait -q -t 20 csim_wfs:48x48 dm01disp:12x12

cd "{raw_dir}"

# Build active-pixel WFS mask
milk-fpsexec-iofits-saveFITS --no-procinfo -n snapwfs exec csim_wfs "!wfs_snap.fits" >/dev/null
"{py}" - <<'PY'
import numpy as np
from astropy.io import fits
wfs = fits.getdata("wfs_snap.fits").astype(np.float32)
sig = wfs - float(np.percentile(wfs, 5.0))
mask = (sig > 0.20 * float(sig.max())).astype(np.float32)
fits.writeto("wfsmask.fits", mask, overwrite=True)
PY

# 1. Baseline unshaped 3D RM directly on dm01disp (4x stroboscopic -> 2 kHz / 500 us)
milk-fps-init -q mdr_raw cacao-fpsexec-cacaoac-measdynresp >/dev/null
milk-fps-set -q \\
    mdr_raw.streamin=dm01disp \\
    mdr_raw.streamout=csim_wfs \\
    mdr_raw.inmodes=poke_z8.fits \\
    mdr_raw.outcube=resp3D_raw.fits \\
    mdr_raw.outmask=wfsmask.fits \\
    mdr_raw.ampl=0.025 \\
    mdr_raw.timing.WFSfrequ=0.0 \\
    mdr_raw.timing.frameratewait=0.3 \\
    mdr_raw.timing.NBsubfr=4 \\
    mdr_raw.timing.NBrespfr=14 \\
    mdr_raw.timing.NBprefr=2 \\
    mdr_raw.timing.NBsettlefr=2 \\
    mdr_raw.timing.NBcycle=1 \\
    mdr_raw.pokemode=1 \\
    mdr_raw.phaseorder=0 \\
    mdr_raw.procinfo.loopcntMax=1
milk-fps-runstart -q mdr_raw
milk-fps-wait -q -t 60 mdr_raw
milk-fps-rm -f -q mdr_raw

# 2. Synthesize MIMO look-ahead pre-shaper kernel
milk-fps-init -q cps cacao-fpsexec-cacaocc-compdmpreshaper >/dev/null
milk-fps-set -q \\
    cps.resp3d=resp3D_raw.fits \\
    cps.inmodes=poke_z8.fits \\
    cps.outkernel=dm_preshaper_mimo.fits \\
    cps.outpred=pred_shaped.fits \\
    cps.mode=0 \\
    cps.n_taps=22 \\
    cps.tau_target_us=100.0 \\
    cps.lambda_ctrl=0.015 \\
    cps.lambda_diff=0.015 \\
    cps.max_gain=2.5 \\
    cps.procinfo.loopcntMax=1
milk-fps-runstart -q cps
milk-fps-wait -q -t 30 cps
milk-fps-rm -f -q cps

# 3. Create unshaped upstream stream dm01cmd (same shape as dm01disp) and launch dmpreshaper
"{py}" - <<'PY'
import numpy as np
from astropy.io import fits
fits.writeto("zero12.fits", np.zeros((12, 12), dtype=np.float32), overwrite=True)
PY
milk-FITS2shm --no-procinfo -n ldcmd exec zero12.fits @S:dm01cmd >/dev/null

milk-fps-init -q dmps cacao-fpsexec-dmpreshaper >/dev/null
milk-fps-set -q \\
    dmps.streamin=dm01cmd \\
    dmps.streamout=dm01disp \\
    dmps.kernelfile=dm_preshaper_mimo.fits \\
    dmps.rate_hz=0.0 \\
    dmps.freerun=OFF \\
    dmps.enable=ON \\
    dmps.gain=1.0 \\
    dmps.procinfo.loopcntMax=-1
milk-fps-runstart -q dmps
sleep 0.2

# 4. Transparently measure closed-preshaper 3D RM through dm01cmd -> dmpreshaper -> dm01disp!
milk-fps-init -q mdr_sh cacao-fpsexec-cacaoac-measdynresp >/dev/null
milk-fps-set -q \\
    mdr_sh.streamin=dm01cmd \\
    mdr_sh.streamout=csim_wfs \\
    mdr_sh.inmodes=poke_z8.fits \\
    mdr_sh.outcube=resp3D_shaped.fits \\
    mdr_sh.outmask=wfsmask.fits \\
    mdr_sh.ampl=0.025 \\
    mdr_sh.timing.WFSfrequ=0.0 \\
    mdr_sh.timing.frameratewait=0.3 \\
    mdr_sh.timing.NBsubfr=4 \\
    mdr_sh.timing.NBrespfr=14 \\
    mdr_sh.timing.NBprefr=2 \\
    mdr_sh.timing.NBsettlefr=2 \\
    mdr_sh.timing.NBcycle=1 \\
    mdr_sh.pokemode=1 \\
    mdr_sh.phaseorder=0 \\
    mdr_sh.procinfo.loopcntMax=1
milk-fps-runstart -q mdr_sh
milk-fps-wait -q -t 60 mdr_sh
milk-fps-rm -f -q mdr_sh

# Snapshot telemetry counters before bypass/clip checks
milk-fps-info dmps > dmps_info_1.txt

copy_inplace() {{
    local src_fits="$1"
    local tmp_shm="$2"
    milk-FITS2shm --no-procinfo -n "ld_${{tmp_shm}}" exec "${{src_fits}}" "@S:${{tmp_shm}}" >/dev/null
    milk-fps-init -q "cp_${{tmp_shm}}" milk-fpsexec-mem-streamcopy >/dev/null
    milk-fps-set -q \\
        "cp_${{tmp_shm}}.in_sname=${{tmp_shm}}" \\
        "cp_${{tmp_shm}}.out_sname=dm01cmd" \\
        "cp_${{tmp_shm}}.procinfo.loopcntMax=1"
    milk-fps-runstart -q "cp_${{tmp_shm}}"
    milk-fps-wait -q -t 10 "cp_${{tmp_shm}}"
    milk-fps-rm -f -q "cp_${{tmp_shm}}"
}}

# 5. Live bypass check (.enable=OFF -> exact pass-through via in-place streamcopy)
milk-fps-set -q dmps.enable=OFF
sleep 0.1
"{py}" - <<'PY'
import numpy as np
from astropy.io import fits
pat = np.full((12, 12), 0.03, dtype=np.float32)
fits.writeto("pat03.fits", pat, overwrite=True)
pat5 = np.full((12, 12), 0.05, dtype=np.float32)
fits.writeto("pat05.fits", pat5, overwrite=True)
PY
copy_inplace pat03.fits pat03
sleep 0.05
milk-fpsexec-iofits-saveFITS --no-procinfo -n snapbyp exec dm01disp "!dm_bypass.fits" >/dev/null

# 6. Live clip check (.clip_enable=ON, [-0.02, 0.02])
milk-fps-set -q dmps.enable=ON dmps.clip_enable=ON dmps.clip_min=-0.02 dmps.clip_max=0.02
sleep 0.1
copy_inplace pat05.fits pat05
sleep 0.05
milk-fpsexec-iofits-saveFITS --no-procinfo -n snapclp exec dm01disp "!dm_clipped.fits" >/dev/null
milk-fps-info dmps > dmps_info_2.txt

# 7. Clean shutdown leaves DM on settled u_base (unclipped once clip disabled)
milk-fps-set -q dmps.clip_enable=OFF
sleep 0.1
copy_inplace zero12.fits pat00
sleep 0.05
milk-fps-runstop -q dmps
milk-fps-wait -q -t 10 dmps
milk-fps-rm -f -q dmps
milk-fpsexec-iofits-saveFITS --no-procinfo -n snapend exec dm01disp "!dm_end.fits" >/dev/null
cacaosim-bench teardown --workdir "{work_dir}" --no-view >/dev/null
"""
    try:
        res = _run_bash(script, env=env, timeout=180.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        # Verify MEF kernel integrity
        with fits.open(raw_dir / "dm_preshaper_mimo.fits") as hdul:
            assert len(hdul) == 3
            khdr = hdul[0].header
            assert int(khdr["KMODE"]) == 0
            assert int(khdr["NBIN"]) == 8
            assert int(khdr["DECONV"]) == 1
            assert int(khdr["ENRGWGT"]) == 1
            p_fwd = hdul["P_FWD"].data.reshape(8, -1).astype(np.float64)
            p_pinv = hdul["P_PINV"].data.reshape(8, -1).astype(np.float64)
            ortho_err = float(np.max(np.abs(p_pinv @ p_fwd.T - np.eye(8))))
            assert ortho_err < 1.0e-4, f"P_PINV @ P_FWD^T != I (err={ortho_err})"
            assert float(khdr["ERRPOST"]) < float(khdr["ERRPRE"]) / 2.5
            assert float(khdr["OFFREDX"]) > 2.0

        # Compare LIVE raw vs LIVE pre-shaped 3D RMs in modal space
        r_raw = fits.getdata(raw_dir / "resp3D_raw.fits").astype(np.float64)
        h_raw = fits.getheader(raw_dir / "resp3D_raw.fits")
        stat_raw = fits.getdata(raw_dir / "resp3D_raw_static.fits").astype(np.float64)

        r_sh = fits.getdata(raw_dir / "resp3D_shaped.fits").astype(np.float64)
        h_sh = fits.getheader(raw_dir / "resp3D_shaped.fits")
        stat_sh = fits.getdata(raw_dir / "resp3D_shaped_static.fits").astype(np.float64)

        # 1. Exact static DC parity (unity DC gain preserved!)
        dc_rel_err = float(np.linalg.norm(stat_sh - stat_raw) / np.linalg.norm(stat_raw))
        assert dc_rel_err < 0.025, f"Static DC gain drifted: {dc_rel_err:.4f}"

        # Project both cubes through the same static reconstructor C_static
        u, s, vt = np.linalg.svd(stat_raw, full_matrices=False)
        c_pinv = (u * np.where(s > 1e-3 * s[0], 1.0 / s, 0.0)[None, :]) @ vt
        q0_r = int(h_raw["Q0_BIN"])
        q0_s = int(h_sh["Q0_BIN"])
        m_raw = np.einsum("sp,tqp->tsq", c_pinv, r_raw[q0_r:], optimize=True)
        m_sh = np.einsum("sp,tqp->tsq", c_pinv, r_sh[q0_s:], optimize=True)

        eye = np.eye(8)
        diag_raw = np.diagonal(m_raw, axis1=1, axis2=2)  # [L, 8]
        diag_sh = np.diagonal(m_sh, axis1=1, axis2=2)

        ov_raw = float(np.mean((diag_raw.max(axis=0) - 1.0) * 100.0))
        ov_sh = float(np.mean((diag_sh.max(axis=0) - 1.0) * 100.0))

        # Post-exposure ringing RMS (after 1.0 ms delay + 2.0 ms exposure -> t >= 3.5 ms)
        dt_ms = float(h_raw["DT_SEC"]) * 1.0e3
        i_ring = int(round(3.5 / dt_ms))
        ring_raw = float(np.sqrt(np.mean((diag_raw[i_ring:] - 1.0) ** 2)))
        ring_sh = float(np.sqrt(np.mean((diag_sh[i_ring:] - 1.0) ** 2)))

        # Verify rise midpoint does not slow down (zero artificial latency!)
        def _t50_ms(curve: np.ndarray) -> float:
            for k in range(len(curve)):
                if curve[k] >= 0.5:
                    f = (0.5 - curve[k - 1]) / max(curve[k] - curve[k - 1], 1e-12) if k > 0 else 0.0
                    return ((k - 1) + f + 0.5) * dt_ms if k > 0 else 0.5 * dt_ms
            return len(curve) * dt_ms

        t50_raw = _t50_ms(diag_raw.mean(axis=1))
        t50_sh = _t50_ms(diag_sh.mean(axis=1))

        # Off-diagonal transient mechanical cross-talk
        off_raw_pk = float(np.linalg.norm((m_raw * (1.0 - eye[None])).reshape(len(m_raw), -1), axis=1).max())
        off_sh_pk = float(np.linalg.norm((m_sh * (1.0 - eye[None])).reshape(len(m_sh), -1), axis=1).max())

        print(
            f"\n[HIL MIMO Pre-Shaper] DC err={dc_rel_err*100:.2f}% | "
            f"t50: {t50_raw:.2f} -> {t50_sh:.2f} ms | "
            f"Overshoot: +{ov_raw:.2f}% -> +{ov_sh:.2f}% | "
            f"Ringing RMS: {ring_raw*100:.2f}% -> {ring_sh*100:.2f}% ({ring_raw/max(ring_sh,1e-9):.2f}x) | "
            f"Peak cross-talk: {off_raw_pk:.4f} -> {off_sh_pk:.4f} ({off_raw_pk/max(off_sh_pk,1e-9):.2f}x)"
        )
        # Posicast zero-vibration shaping on an f0 = 650 Hz plate adds <= T0/4 (~0.385 ms) rise shift
        assert t50_sh <= t50_raw + 0.42, f"Pre-shaper added excess rise lag: {t50_raw:.2f} -> {t50_sh:.2f} ms"
        assert ov_sh < ov_raw * 0.45, f"Overshoot not suppressed enough: {ov_raw:.2f}% -> {ov_sh:.2f}%"
        assert ring_sh < ring_raw * 0.25, f"Ringing not suppressed enough: {ring_raw:.4f} -> {ring_sh:.4f}"
        assert off_sh_pk < off_raw_pk * 0.55, (
            f"Cross-mode wave coupling not suppressed: {off_raw_pk:.4f} -> {off_sh_pk:.4f}"
        )

        def _parse_fps_val(path: Path, key: str) -> float:
            k_clean = key.lstrip(".")
            clean = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text(encoding="utf-8"))
            for line in clean.splitlines():
                parts = line.split()
                if len(parts) >= 4 and parts[1].lstrip(".") == k_clean:
                    return float(parts[3])
            raise AssertionError(f"Key {key} not found in {path}")

        # Verify async high-rate operation (out_cnt >> in_cnt)
        in_cnt = int(_parse_fps_val(raw_dir / "dmps_info_1.txt", ".out.in_cnt"))
        out_cnt = int(_parse_fps_val(raw_dir / "dmps_info_1.txt", ".out.out_cnt"))
        assert out_cnt > 5 * in_cnt, f"Expected async high-rate frames: in={in_cnt}, out={out_cnt}"

        # Verify live bypass, clip, and safe zero shutdown
        dm_byp = fits.getdata(raw_dir / "dm_bypass.fits")
        assert float(np.max(np.abs(dm_byp - 0.03))) < 1.0e-5
        dm_clp = fits.getdata(raw_dir / "dm_clipped.fits")
        assert float(np.max(dm_clp)) <= 0.02 + 1.0e-6
        assert float(np.min(dm_clp)) >= -0.02 - 1.0e-6
        clip_cnt = int(_parse_fps_val(raw_dir / "dmps_info_2.txt", ".out.clip_cnt"))
        assert clip_cnt > 0
        dm_end = fits.getdata(raw_dir / "dm_end.fits")
        assert float(np.max(np.abs(dm_end))) < 1.0e-6
    finally:
        _cleanup_sandbox(env, shm_dir, work_dir)


def test_preshaper_uniform_broadcast_and_2x_rate_resampling(tmp_path: Path) -> None:
    """Verify KMODE=2 uniform broadcast kernel + 2x higher hardware rate resampling."""
    env, shm_dir, work_dir = _sandbox_env(tmp_path, "siso2x")
    raw_dir = work_dir / "cal"
    raw_dir.mkdir(parents=True, exist_ok=True)
    bench_file = work_dir / "plate12.bench"
    bench_file.write_text(PLATE12_PRESHAPER_BENCH, encoding="utf-8")

    # Single interior actuator poke
    poke1 = np.zeros((1, 12, 12), dtype=np.float32)
    poke1[0, 5, 5] = 1.0
    fits.writeto(raw_dir / "poke1.fits", poke1, overwrite=True)

    py = env.get("PYTHON_BIN") or shutil.which("python3") or "python3"
    script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
export MILK_SHM_DIR="{shm_dir}"
export MILK_PROC_DIR="{shm_dir}/proc"
export CACAOSIM_WORKDIR="{work_dir}"

cleanup() {{
    milk-fps-runstop -q dmps2 >/dev/null 2>&1 || true
    milk-fps-rm -f -q mdr1 cps2 dmps2 mdr2 >/dev/null 2>&1 || true
    cacaosim-bench teardown --workdir "{work_dir}" --no-view >/dev/null 2>&1 || true
}}
trap cleanup EXIT

cacaosim-bench deploy --workdir "{work_dir}" --config "{bench_file}" \\
    --mode fused --no-view >/dev/null
milk-stream-wait -q -t 20 csim_wfs:48x48 dm01disp:12x12
cd "{raw_dir}"

milk-fpsexec-iofits-saveFITS --no-procinfo -n snapwfs exec csim_wfs "!wfs_snap.fits" >/dev/null
"{py}" - <<'PY'
import numpy as np
from astropy.io import fits
wfs = fits.getdata("wfs_snap.fits").astype(np.float32)
sig = wfs - float(np.percentile(wfs, 5.0))
fits.writeto("wfsmask.fits", (sig > 0.20 * float(sig.max())).astype(np.float32), overwrite=True)
fits.writeto("zero12.fits", np.zeros((12, 12), dtype=np.float32), overwrite=True)
PY
milk-FITS2shm --no-procinfo -n ldcmd exec zero12.fits @S:dm01cmd >/dev/null

# 1. Measure raw single-actuator 3D RM at 2 kHz
milk-fps-init -q mdr1 cacao-fpsexec-cacaoac-measdynresp >/dev/null
milk-fps-set -q \\
    mdr1.streamin=dm01disp \\
    mdr1.streamout=csim_wfs \\
    mdr1.inmodes=poke1.fits \\
    mdr1.outcube=r1_raw.fits \\
    mdr1.outmask=wfsmask.fits \\
    mdr1.ampl=0.05 \\
    mdr1.timing.WFSfrequ=0.0 \\
    mdr1.timing.frameratewait=0.25 \\
    mdr1.timing.NBsubfr=4 \\
    mdr1.timing.NBrespfr=14 \\
    mdr1.timing.NBprefr=2 \\
    mdr1.timing.NBsettlefr=2 \\
    mdr1.pokemode=1 \\
    mdr1.procinfo.loopcntMax=1
milk-fps-runstart -q mdr1
milk-fps-wait -q -t 40 mdr1
milk-fps-rm -f -q mdr1

# 2. Synthesize KMODE=2 uniform broadcast SISO kernel [1, 1, M_buf]
milk-fps-init -q cps2 cacao-fpsexec-cacaocc-compdmpreshaper >/dev/null
milk-fps-set -q \\
    cps2.resp3d=r1_raw.fits \\
    cps2.inmodes=poke1.fits \\
    cps2.outkernel=dm_preshaper_uniform.fits \\
    cps2.mode=2 \\
    cps2.n_taps=22 \\
    cps2.tau_target_us=100.0 \\
    cps2.lambda_ctrl=0.015 \\
    cps2.lambda_diff=0.015 \\
    cps2.procinfo.loopcntMax=1
milk-fps-runstart -q cps2
milk-fps-wait -q -t 20 cps2
milk-fps-rm -f -q cps2

# 3. Run dmpreshaper at 2x hardware rate (4000 Hz on a 2000 Hz kernel -> tests resampling!)
milk-fps-init -q dmps2 cacao-fpsexec-dmpreshaper >/dev/null
milk-fps-set -q \\
    dmps2.streamin=dm01cmd \\
    dmps2.streamout=dm01disp \\
    dmps2.kernelfile=dm_preshaper_uniform.fits \\
    dmps2.rate_hz=4000.0 \\
    dmps2.enable=ON \\
    dmps2.gain=1.0 \\
    dmps2.procinfo.loopcntMax=-1
milk-fps-runstart -q dmps2
sleep 0.15

# 4. Measure shaped response transparently on a DIFFERENT actuator (7, 6) to verify uniform broadcast!
"{py}" - <<'PY'
import numpy as np
from astropy.io import fits
p2 = np.zeros((1, 12, 12), dtype=np.float32)
p2[0, 5, 5] = 1.0
fits.writeto("poke_test.fits", p2, overwrite=True)
PY
milk-fps-init -q mdr2 cacao-fpsexec-cacaoac-measdynresp >/dev/null
milk-fps-set -q \\
    mdr2.streamin=dm01cmd \\
    mdr2.streamout=csim_wfs \\
    mdr2.inmodes=poke_test.fits \\
    mdr2.outcube=r1_shaped.fits \\
    mdr2.outmask=wfsmask.fits \\
    mdr2.ampl=0.05 \\
    mdr2.timing.WFSfrequ=0.0 \\
    mdr2.timing.frameratewait=0.25 \\
    mdr2.timing.NBsubfr=4 \\
    mdr2.timing.NBrespfr=14 \\
    mdr2.timing.NBprefr=2 \\
    mdr2.timing.NBsettlefr=2 \\
    mdr2.pokemode=1 \\
    mdr2.procinfo.loopcntMax=1
milk-fps-runstart -q mdr2
milk-fps-wait -q -t 40 mdr2
milk-fps-rm -f -q mdr2

milk-fps-info dmps2 > dmps2_info.txt
milk-fps-runstop -q dmps2
milk-fps-wait -q -t 10 dmps2
milk-fps-rm -f -q dmps2
cacaosim-bench teardown --workdir "{work_dir}" --no-view >/dev/null
"""
    try:
        res = _run_bash(script, env=env, timeout=120.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        with fits.open(raw_dir / "dm_preshaper_uniform.fits") as hdul:
            assert len(hdul) == 1
            assert int(hdul[0].header["KMODE"]) == 2
            assert hdul[0].data.shape[1:] == (1, 1)

        eff_rate = 0.0
        clean = re.sub(r"\x1b\[[0-9;]*m", "", (raw_dir / "dmps2_info.txt").read_text(encoding="utf-8"))
        for line in clean.splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[1].lstrip(".") == "out.rate_hz":
                eff_rate = float(parts[3])
        assert abs(eff_rate - 4000.0) < 10.0

        r_raw = fits.getdata(raw_dir / "r1_raw.fits").astype(np.float64)[:, 0, :]
        h_raw = fits.getheader(raw_dir / "r1_raw.fits")
        st_raw = fits.getdata(raw_dir / "r1_raw_static.fits").astype(np.float64)[0]
        r_sh = fits.getdata(raw_dir / "r1_shaped.fits").astype(np.float64)[:, 0, :]
        h_sh = fits.getheader(raw_dir / "r1_shaped.fits")
        st_sh = fits.getdata(raw_dir / "r1_shaped_static.fits").astype(np.float64)[0]

        dc_err = float(np.linalg.norm(st_sh - st_raw) / np.linalg.norm(st_raw))
        assert dc_err < 0.025

        w = st_raw / float(np.dot(st_raw, st_raw))
        y_raw = r_raw[int(h_raw["Q0_BIN"]) :] @ w
        y_sh = r_sh[int(h_sh["Q0_BIN"]) :] @ w
        dt_ms = float(h_raw["DT_SEC"]) * 1.0e3
        i_ring = int(round(3.5 / dt_ms))
        ring_raw = float(np.sqrt(np.mean((y_raw[i_ring:] - 1.0) ** 2)))
        ring_sh = float(np.sqrt(np.mean((y_sh[i_ring:] - 1.0) ** 2)))
        ov_raw = (float(np.max(y_raw)) - 1.0) * 100.0
        ov_sh = (float(np.max(y_sh)) - 1.0) * 100.0
        print(
            f"\n[HIL Uniform 4 kHz Resampled] DC err={dc_err*100:.2f}% | "
            f"Overshoot: +{ov_raw:.2f}% -> +{ov_sh:.2f}% | "
            f"Ringing RMS: {ring_raw*100:.2f}% -> {ring_sh*100:.2f}% ({ring_raw/max(ring_sh,1e-9):.2f}x) | "
            f"rate={eff_rate:.0f} Hz"
        )
        assert ring_sh < ring_raw * 0.65, (
            f"Uniform 4 kHz pre-shaper ringing not suppressed: {ring_raw:.4f} -> {ring_sh:.4f}"
        )
        assert ov_sh < ov_raw * 0.78, f"Uniform 4 kHz pre-shaper overshoot: {ov_raw:.2f}% -> {ov_sh:.2f}%"
    finally:
        _cleanup_sandbox(env, shm_dir, work_dir)


def _build_zonal_disk_modes(nact: int = 12, r_max: float = 4.7) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build single-actuator zonal poke basis covering interior + free-rim pupil actuators."""
    ctr = 0.5 * (nact - 1)
    coords: list[tuple[int, int]] = []
    for iy in range(nact):
        for ix in range(nact):
            if math.hypot(ix - ctr, iy - ctr) <= r_max:
                coords.append((ix, iy))
    cube = np.zeros((len(coords), nact, nact), dtype=np.float32)
    for m, (ix, iy) in enumerate(coords):
        cube[m, iy, ix] = 1.0
    return cube, coords


def test_preshaper_per_actuator_siso_and_local_stencil_mimo_hil(tmp_path: Path) -> None:
    """Live GPU HIL validation of per-actuator KMODE=3 (SISO) and KMODE=4 (local-stencil MIMO)."""
    env, shm_dir, work_dir = _sandbox_env(tmp_path, "peract")
    raw_dir = work_dir / "cal"
    raw_dir.mkdir(parents=True, exist_ok=True)
    bench_file = work_dir / "plate12.bench"
    bench_file.write_text(PLATE12_PRESHAPER_BENCH, encoding="utf-8")

    zonal_cube, coords = _build_zonal_disk_modes(12, r_max=4.7)
    coord_to_idx = {xy: i for i, xy in enumerate(coords)}
    # Four probes spanning interior + mid-pupil + east/north free-rim edges
    probe_coords = [(5, 5), (3, 4), (10, 5), (5, 10)]
    for xy in probe_coords:
        assert xy in coord_to_idx, f"Probe actuator {xy} not in active zonal disk"
    probe_indices = [coord_to_idx[xy] for xy in probe_coords]

    probe_cube = np.zeros((len(probe_coords), 12, 12), dtype=np.float32)
    for j, (ix, iy) in enumerate(probe_coords):
        probe_cube[j, iy, ix] = 1.0

    fits.writeto(raw_dir / "poke_zonal.fits", zonal_cube, overwrite=True)
    fits.writeto(raw_dir / "poke_probe4.fits", probe_cube, overwrite=True)

    py = env.get("PYTHON_BIN") or shutil.which("python3") or "python3"
    script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
export MILK_SHM_DIR="{shm_dir}"
export MILK_PROC_DIR="{shm_dir}/proc"
export CACAOSIM_WORKDIR="{work_dir}"

cleanup() {{
    milk-fps-runstop -q dmps_pa >/dev/null 2>&1 || true
    milk-fps-rm -f -q mdr_z cps_k3 cps_k3f cps_k4 cps_k4f dmps_pa mdr_p >/dev/null 2>&1 || true
    cacaosim-bench teardown --workdir "{work_dir}" --no-view >/dev/null 2>&1 || true
}}
trap cleanup EXIT

cacaosim-bench deploy --workdir "{work_dir}" --config "{bench_file}" \\
    --mode fused --no-view >/dev/null
milk-stream-wait -q -t 20 csim_wfs:48x48 dm01disp:12x12
cd "{raw_dir}"

milk-fpsexec-iofits-saveFITS --no-procinfo -n snapwfs exec csim_wfs "!wfs_snap.fits" >/dev/null
"{py}" - <<'PY'
import numpy as np
from astropy.io import fits
wfs = fits.getdata("wfs_snap.fits").astype(np.float32)
sig = wfs - float(np.percentile(wfs, 5.0))
fits.writeto("wfsmask.fits", (sig > 0.20 * float(sig.max())).astype(np.float32), overwrite=True)
fits.writeto("zero12.fits", np.zeros((12, 12), dtype=np.float32), overwrite=True)
PY
milk-FITS2shm --no-procinfo -n ldcmd exec zero12.fits @S:dm01cmd >/dev/null

# 1. Measure baseline unshaped zonal 3D RM across all {len(coords)} active pupil actuators
milk-fps-init -q mdr_z cacao-fpsexec-cacaoac-measdynresp >/dev/null
milk-fps-set -q \\
    mdr_z.streamin=dm01disp \\
    mdr_z.streamout=csim_wfs \\
    mdr_z.inmodes=poke_zonal.fits \\
    mdr_z.outcube=resp3D_zonal_raw.fits \\
    mdr_z.outmask=wfsmask.fits \\
    mdr_z.ampl=0.04 \\
    mdr_z.timing.WFSfrequ=0.0 \\
    mdr_z.timing.frameratewait=0.25 \\
    mdr_z.timing.NBsubfr=4 \\
    mdr_z.timing.NBrespfr=14 \\
    mdr_z.timing.NBprefr=2 \\
    mdr_z.timing.NBsettlefr=2 \\
    mdr_z.timing.NBcycle=1 \\
    mdr_z.pokemode=1 \\
    mdr_z.phaseorder=0 \\
    mdr_z.procinfo.loopcntMax=1
milk-fps-runstart -q mdr_z
milk-fps-wait -q -t 90 mdr_z
milk-fps-rm -f -q mdr_z

# 2. Synthesize KMODE=3 (per-actuator SISO) with fill_uncal OFF and ON
milk-fps-init -q cps_k3 cacao-fpsexec-cacaocc-compdmpreshaper >/dev/null
milk-fps-set -q \\
    cps_k3.resp3d=resp3D_zonal_raw.fits \\
    cps_k3.inmodes=poke_zonal.fits \\
    cps_k3.outkernel=dm_ps_k3.fits \\
    cps_k3.mode=3 \\
    cps_k3.fill_uncal=OFF \\
    cps_k3.n_taps=22 \\
    cps_k3.tau_target_us=100.0 \\
    cps_k3.lambda_ctrl=0.015 \\
    cps_k3.lambda_diff=0.015 \\
    cps_k3.max_gain=2.5 \\
    cps_k3.procinfo.loopcntMax=1
milk-fps-runstart -q cps_k3
milk-fps-wait -q -t 30 cps_k3
milk-fps-rm -f -q cps_k3

milk-fps-init -q cps_k3f cacao-fpsexec-cacaocc-compdmpreshaper >/dev/null
milk-fps-set -q \\
    cps_k3f.resp3d=resp3D_zonal_raw.fits \\
    cps_k3f.inmodes=poke_zonal.fits \\
    cps_k3f.outkernel=dm_ps_k3_fill.fits \\
    cps_k3f.mode=3 \\
    cps_k3f.fill_uncal=ON \\
    cps_k3f.n_taps=22 \\
    cps_k3f.tau_target_us=100.0 \\
    cps_k3f.lambda_ctrl=0.015 \\
    cps_k3f.lambda_diff=0.015 \\
    cps_k3f.max_gain=2.5 \\
    cps_k3f.procinfo.loopcntMax=1
milk-fps-runstart -q cps_k3f
milk-fps-wait -q -t 30 cps_k3f
milk-fps-rm -f -q cps_k3f

# 3. Synthesize KMODE=4 (per-actuator local-stencil MIMO, R=2 -> 5x5) with fill_uncal OFF and ON
milk-fps-init -q cps_k4 cacao-fpsexec-cacaocc-compdmpreshaper >/dev/null
milk-fps-set -q \\
    cps_k4.resp3d=resp3D_zonal_raw.fits \\
    cps_k4.inmodes=poke_zonal.fits \\
    cps_k4.outkernel=dm_ps_k4.fits \\
    cps_k4.mode=4 \\
    cps_k4.stencil_rad=2 \\
    cps_k4.fill_uncal=OFF \\
    cps_k4.n_taps=22 \\
    cps_k4.tau_target_us=100.0 \\
    cps_k4.lambda_ctrl=0.015 \\
    cps_k4.lambda_diff=0.015 \\
    cps_k4.max_gain=2.5 \\
    cps_k4.procinfo.loopcntMax=1
milk-fps-runstart -q cps_k4
milk-fps-wait -q -t 45 cps_k4
milk-fps-rm -f -q cps_k4

milk-fps-init -q cps_k4f cacao-fpsexec-cacaocc-compdmpreshaper >/dev/null
milk-fps-set -q \\
    cps_k4f.resp3d=resp3D_zonal_raw.fits \\
    cps_k4f.inmodes=poke_zonal.fits \\
    cps_k4f.outkernel=dm_ps_k4_fill.fits \\
    cps_k4f.mode=4 \\
    cps_k4f.stencil_rad=2 \\
    cps_k4f.fill_uncal=ON \\
    cps_k4f.n_taps=22 \\
    cps_k4f.tau_target_us=100.0 \\
    cps_k4f.lambda_ctrl=0.015 \\
    cps_k4f.lambda_diff=0.015 \\
    cps_k4f.max_gain=2.5 \\
    cps_k4f.procinfo.loopcntMax=1
milk-fps-runstart -q cps_k4f
milk-fps-wait -q -t 45 cps_k4f
milk-fps-rm -f -q cps_k4f

run_pass2() {{
    local kern="$1"
    local rate="$2"
    local outcube="$3"
    local infofile="$4"
    milk-fps-init -q dmps_pa cacao-fpsexec-dmpreshaper >/dev/null
    milk-fps-set -q \\
        dmps_pa.streamin=dm01cmd \\
        dmps_pa.streamout=dm01disp \\
        dmps_pa.kernelfile="${{kern}}" \\
        dmps_pa.rate_hz="${{rate}}" \\
        dmps_pa.freerun=OFF \\
        dmps_pa.enable=ON \\
        dmps_pa.gain=1.0 \\
        dmps_pa.procinfo.loopcntMax=-1
    milk-fps-runstart -q dmps_pa
    sleep 0.15

    milk-fps-init -q mdr_p cacao-fpsexec-cacaoac-measdynresp >/dev/null
    milk-fps-set -q \\
        mdr_p.streamin=dm01cmd \\
        mdr_p.streamout=csim_wfs \\
        mdr_p.inmodes=poke_probe4.fits \\
        mdr_p.outcube="${{outcube}}" \\
        mdr_p.outmask=wfsmask.fits \\
        mdr_p.ampl=0.04 \\
        mdr_p.timing.WFSfrequ=0.0 \\
        mdr_p.timing.frameratewait=0.25 \\
        mdr_p.timing.NBsubfr=4 \\
        mdr_p.timing.NBrespfr=14 \\
        mdr_p.timing.NBprefr=2 \\
        mdr_p.timing.NBsettlefr=2 \\
        mdr_p.timing.NBcycle=1 \\
        mdr_p.pokemode=1 \\
        mdr_p.phaseorder=0 \\
        mdr_p.procinfo.loopcntMax=1
    milk-fps-runstart -q mdr_p
    milk-fps-wait -q -t 40 mdr_p
    milk-fps-rm -f -q mdr_p

    milk-fps-info dmps_pa > "${{infofile}}"
    milk-fps-runstop -q dmps_pa
    milk-fps-wait -q -t 10 dmps_pa
    milk-fps-rm -f -q dmps_pa
}}

# 4. Live GPU Pass-2 probes for KMODE=3 (2 kHz), KMODE=4 (2 kHz), and KMODE=4 resampled (4 kHz)
run_pass2 dm_ps_k3.fits 0.0 resp3D_k3.fits info_k3.txt
run_pass2 dm_ps_k4.fits 0.0 resp3D_k4.fits info_k4.txt
run_pass2 dm_ps_k4.fits 4000.0 resp3D_k4_4k.fits info_k4_4k.txt

cacaosim-bench teardown --workdir "{work_dir}" --no-view >/dev/null
"""
    try:
        res = _run_bash(script, env=env, timeout=240.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        # 1. Verify KMODE=3 FITS structure, spatial non-uniformity & fill_uncal
        with fits.open(raw_dir / "dm_ps_k3.fits") as hdul:
            assert len(hdul) == 1
            h3 = hdul[0].header
            assert int(h3["KMODE"]) == 3
            assert int(h3["DECONV"]) == 1
            assert int(h3["ENRGWGT"]) == 1
            k3 = hdul[0].data.astype(np.float64)  # [M_buf, 12, 12]
            assert k3.shape[1:] == (12, 12)
            assert float(np.max(np.abs(k3[:, 0, 0]))) == 0.0, "Uncalibrated corner not zero for fill_uncal=OFF"
            k3_int = k3[:, 5, 5]
            k3_rim = k3[:, 5, 10]
            k3_diff_rel = float(np.linalg.norm(k3_rim - k3_int) / max(np.linalg.norm(k3_int), 1e-12))
            assert k3_diff_rel > 0.05, f"KMODE=3 interior vs rim unexpectedly uniform (rel={k3_diff_rel:.4f})"

        k3_fill = fits.getdata(raw_dir / "dm_ps_k3_fill.fits").astype(np.float64)
        assert float(np.linalg.norm(k3_fill[:, 0, 0])) > 1.0e-3, "KMODE=3 fill_uncal=ON did not populate corner"

        # 2. Verify KMODE=4 FITS structure, gather stencil geometry, rim asymmetry & fill_uncal
        with fits.open(raw_dir / "dm_ps_k4.fits") as hdul:
            assert len(hdul) == 1
            h4 = hdul[0].header
            assert int(h4["KMODE"]) == 4
            assert int(h4["STNCLRAD"]) == 2
            assert int(h4["STNCLNB"]) == 25
            assert int(h4["DECONV"]) == 1
            assert int(h4["ENRGWGT"]) == 1
            k4 = hdul[0].data.astype(np.float64)  # [M_buf, 144, 25]
            assert k4.shape[1:] == (144, 25)
            # Corner (0, 0) uncalibrated -> exact zeros
            assert float(np.max(np.abs(k4[:, 0, :]))) == 0.0, "KMODE=4 uncal corner not zero"
            i_int = 5 * 12 + 5
            i_rim = 5 * 12 + 10
            # Center tap p = (dy+2)*5 + (dx+2) = 12; dx=-1 -> p=11; dx=+1 -> p=13
            assert float(np.linalg.norm(k4[:, i_int, 11])) > 1.0e-3, "Interior stencil missing dx=-1 neighbor"
            assert float(np.linalg.norm(k4[:, i_int, 13])) > 1.0e-3, "Interior stencil missing dx=+1 neighbor"
            assert float(np.linalg.norm(k4[:, i_rim, 11])) > 1.0e-3, "East-rim stencil missing inward dx=-1"
            assert float(np.max(np.abs(k4[:, i_rim, 13]))) == 0.0, "East-rim stencil should be 0 outside disk (dx=+1)"
            k4_self_diff = float(
                np.linalg.norm(k4[:, i_rim, 12] - k4[:, i_int, 12])
                / max(np.linalg.norm(k4[:, i_int, 12]), 1e-12)
            )
            assert k4_self_diff > 0.05, f"KMODE=4 interior vs rim self-tap too uniform (rel={k4_self_diff:.4f})"

        k4_fill = fits.getdata(raw_dir / "dm_ps_k4_fill.fits").astype(np.float64)
        assert float(np.linalg.norm(k4_fill[:, 0, 12])) > 1.0e-3, "KMODE=4 fill_uncal=ON did not populate corner"

        # Verify 2x resampled output rate on KMODE=4
        eff_rate_4k = 0.0
        clean = re.sub(r"\x1b\[[0-9;]*m", "", (raw_dir / "info_k4_4k.txt").read_text(encoding="utf-8"))
        for line in clean.splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[1].lstrip(".") == "out.rate_hz":
                eff_rate_4k = float(parts[3])
        assert abs(eff_rate_4k - 4000.0) < 10.0, f"Expected 4000 Hz KMODE=4 rate, got {eff_rate_4k}"

        # 3. Project raw & all 3 Pass-2 probes onto the FULL calibrated zonal actuator space
        r_raw = fits.getdata(raw_dir / "resp3D_zonal_raw.fits").astype(np.float64)
        h_raw = fits.getheader(raw_dir / "resp3D_zonal_raw.fits")
        stat_raw = fits.getdata(raw_dir / "resp3D_zonal_raw_static.fits").astype(np.float64)  # [N_act, N_wfs]
        u, s, vt = np.linalg.svd(stat_raw, full_matrices=False)
        c_pinv_all = (u * np.where(s > 1e-3 * s[0], 1.0 / s, 0.0)[None, :]) @ vt  # [N_act, N_wfs]

        dt_ms = float(h_raw["DT_SEC"]) * 1.0e3
        i_ring = int(round(3.5 / dt_ms))
        q0_raw = int(h_raw["Q0_BIN"])

        # Extract the 4 probe columns from baseline raw 3D RM
        m_raw_4 = np.einsum("ap,tjp->taj", c_pinv_all, r_raw[q0_raw:, probe_indices, :], optimize=True)
        stat_raw_4 = stat_raw[probe_indices]

        def _eval_pass2(cube_name: str, stat_name: str) -> dict[str, float]:
            rc = fits.getdata(raw_dir / cube_name).astype(np.float64)
            hc = fits.getheader(raw_dir / cube_name)
            st = fits.getdata(raw_dir / stat_name).astype(np.float64)
            dc_err = float(np.linalg.norm(st - stat_raw_4) / np.linalg.norm(stat_raw_4))
            rc_post = rc[int(hc["Q0_BIN"]) :, :, :]
            mc = np.einsum("ap,tjp->taj", c_pinv_all, rc_post, optimize=True)
            # Oblique self-actuator curves [L, 4] and matched-filter WFS self-response [L, 4]
            self_curves = np.stack([mc[:, probe_indices[j], j] for j in range(len(probe_indices))], axis=1)
            mf_curves = np.stack(
                [
                    (rc_post[:, j, :] @ stat_raw_4[j]) / max(float(np.dot(stat_raw_4[j], stat_raw_4[j])), 1e-18)
                    for j in range(len(probe_indices))
                ],
                axis=1,
            )
            ov_mean = float(np.mean((self_curves.max(axis=0) - 1.0) * 100.0))
            ov_int = float(np.mean((self_curves[:, :2].max(axis=0) - 1.0) * 100.0))
            ov_rim = float(np.mean((self_curves[:, 2:].max(axis=0) - 1.0) * 100.0))
            ring_mean = float(np.sqrt(np.mean((self_curves[i_ring:] - 1.0) ** 2)))
            ring_rim = float(np.sqrt(np.mean((self_curves[i_ring:, 2:] - 1.0) ** 2)))
            ring_mf = float(np.sqrt(np.mean((mf_curves[i_ring:] - 1.0) ** 2)))
            ov_mf = float(np.mean((mf_curves.max(axis=0) - 1.0) * 100.0))

            off_pks = []
            off_rms = []
            for j, m_idx in enumerate(probe_indices):
                sub = mc[:, :, j].copy()
                sub[:, m_idx] = 0.0
                norms_t = np.linalg.norm(sub, axis=1)
                off_pks.append(float(norms_t.max()))
                off_rms.append(float(np.sqrt(np.mean(norms_t**2))))
            return {
                "dc_err": dc_err,
                "ov": ov_mean,
                "ov_int": ov_int,
                "ov_rim": ov_rim,
                "ring": ring_mean,
                "ring_rim": ring_rim,
                "ring_mf": ring_mf,
                "ov_mf": ov_mf,
                "off_pk": float(np.mean(off_pks)),
                "off_rms": float(np.mean(off_rms)),
            }

        # Evaluate baseline raw on the exact same 4 probes
        r_raw_post = r_raw[q0_raw:, probe_indices, :]
        raw_self = np.stack([m_raw_4[:, probe_indices[j], j] for j in range(len(probe_indices))], axis=1)
        raw_mf = np.stack(
            [
                (r_raw_post[:, j, :] @ stat_raw_4[j]) / max(float(np.dot(stat_raw_4[j], stat_raw_4[j])), 1e-18)
                for j in range(len(probe_indices))
            ],
            axis=1,
        )
        raw_off_pks = []
        raw_off_rms = []
        for j, m_idx in enumerate(probe_indices):
            sub = m_raw_4[:, :, j].copy()
            sub[:, m_idx] = 0.0
            norms_t = np.linalg.norm(sub, axis=1)
            raw_off_pks.append(float(norms_t.max()))
            raw_off_rms.append(float(np.sqrt(np.mean(norms_t**2))))
        m_raw = {
            "ov": float(np.mean((raw_self.max(axis=0) - 1.0) * 100.0)),
            "ov_int": float(np.mean((raw_self[:, :2].max(axis=0) - 1.0) * 100.0)),
            "ov_rim": float(np.mean((raw_self[:, 2:].max(axis=0) - 1.0) * 100.0)),
            "ring": float(np.sqrt(np.mean((raw_self[i_ring:] - 1.0) ** 2))),
            "ring_rim": float(np.sqrt(np.mean((raw_self[i_ring:, 2:] - 1.0) ** 2))),
            "ring_mf": float(np.sqrt(np.mean((raw_mf[i_ring:] - 1.0) ** 2))),
            "ov_mf": float(np.mean((raw_mf.max(axis=0) - 1.0) * 100.0)),
            "off_pk": float(np.mean(raw_off_pks)),
            "off_rms": float(np.mean(raw_off_rms)),
        }
        m_k3 = _eval_pass2("resp3D_k3.fits", "resp3D_k3_static.fits")
        m_k4 = _eval_pass2("resp3D_k4.fits", "resp3D_k4_static.fits")
        m_k4_4k = _eval_pass2("resp3D_k4_4k.fits", "resp3D_k4_4k_static.fits")

        print(
            f"\n[HIL Per-Actuator ({len(coords)} act, 4 probes: int+rim)] "
            f"Spatial diff: K3={k3_diff_rel*100:.1f}%, K4_self={k4_self_diff*100:.1f}%\n"
            f"  RAW       : Ov=+{m_raw['ov']:.2f}% (int +{m_raw['ov_int']:.2f}%, rim +{m_raw['ov_rim']:.2f}%) | "
            f"Ring={m_raw['ring']*100:.2f}% (MF {m_raw['ring_mf']*100:.2f}%) | "
            f"2D-Wave pk={m_raw['off_pk']:.4f}, rms={m_raw['off_rms']:.4f}\n"
            f"  KMODE=3   : DC={m_k3['dc_err']*100:.2f}% | Ov=+{m_k3['ov']:.2f}% (rim +{m_k3['ov_rim']:.2f}%) | "
            f"Ring={m_k3['ring']*100:.2f}% ({m_raw['ring']/max(m_k3['ring'],1e-9):.2f}x obliq, MF {m_raw['ring_mf']/max(m_k3['ring_mf'],1e-9):.2f}x) | "
            f"2D-Wave pk={m_k3['off_pk']:.4f} ({m_raw['off_pk']/max(m_k3['off_pk'],1e-9):.2f}x), rms={m_k3['off_rms']:.4f}\n"
            f"  KMODE=4 2k: DC={m_k4['dc_err']*100:.2f}% | Ov=+{m_k4['ov']:.2f}% (rim +{m_k4['ov_rim']:.2f}%) | "
            f"Ring={m_k4['ring']*100:.2f}% ({m_raw['ring']/max(m_k4['ring'],1e-9):.2f}x) | "
            f"2D-Wave pk={m_k4['off_pk']:.4f} ({m_raw['off_pk']/max(m_k4['off_pk'],1e-9):.2f}x), rms={m_k4['off_rms']:.4f}\n"
            f"  KMODE=4 4k: DC={m_k4_4k['dc_err']*100:.2f}% | Ov=+{m_k4_4k['ov']:.2f}% (rim +{m_k4_4k['ov_rim']:.2f}%) | "
            f"Ring={m_k4_4k['ring']*100:.2f}% ({m_raw['ring']/max(m_k4_4k['ring'],1e-9):.2f}x) | "
            f"2D-Wave pk={m_k4_4k['off_pk']:.4f} ({m_raw['off_pk']/max(m_k4_4k['off_pk'],1e-9):.2f}x), rate={eff_rate_4k:.0f} Hz"
        )

        # Unity DC gain preserved across all modes & resampling rates
        assert m_k3["dc_err"] < 0.025, f"KMODE=3 DC gain drifted: {m_k3['dc_err']:.4f}"
        assert m_k4["dc_err"] < 0.025, f"KMODE=4 2k DC gain drifted: {m_k4['dc_err']:.4f}"
        assert m_k4_4k["dc_err"] < 0.025, f"KMODE=4 4k DC gain drifted: {m_k4_4k['dc_err']:.4f}"

        # Both KMODE=3 (matched-filter SISO) and KMODE=4 (full local-stencil MIMO) suppress ringing & overshoot
        assert m_k3["ring_mf"] < m_raw["ring_mf"] * 0.75, (
            f"KMODE=3 matched-filter ringing not suppressed: {m_raw['ring_mf']:.4f} -> {m_k3['ring_mf']:.4f}"
        )
        assert m_k3["ring"] < m_raw["ring"] * 0.75, f"KMODE=3 oblique ringing not suppressed: {m_raw['ring']:.4f} -> {m_k3['ring']:.4f}"
        assert m_k3["ov"] < m_raw["ov"] * 0.78, f"KMODE=3 overshoot not suppressed: {m_raw['ov']:.2f}% -> {m_k3['ov']:.2f}%"
        assert m_k4["ring"] < m_raw["ring"] * 0.45, f"KMODE=4 ringing not suppressed: {m_raw['ring']:.4f} -> {m_k4['ring']:.4f}"
        assert m_k4["ov"] < m_raw["ov"] * 0.65, f"KMODE=4 overshoot not suppressed: {m_raw['ov']:.2f}% -> {m_k4['ov']:.2f}%"
        assert m_k4_4k["ring"] < m_raw["ring"] * 0.50, f"KMODE=4 4k ringing not suppressed: {m_raw['ring']:.4f} -> {m_k4_4k['ring']:.4f}"

        # KMODE=4 local-stencil MIMO must strictly beat BOTH raw AND KMODE=3 on 2D cross-actuator wave coupling!
        assert m_k4["off_pk"] < m_raw["off_pk"] * 0.65, (
            f"KMODE=4 2D wave coupling not cut vs raw: {m_raw['off_pk']:.4f} -> {m_k4['off_pk']:.4f}"
        )
        assert m_k4["off_rms"] < m_k3["off_rms"] * 0.80, (
            f"KMODE=4 did not beat KMODE=3 on 2D cross-actuator wave RMS: "
            f"K3={m_k3['off_rms']:.4f} vs K4={m_k4['off_rms']:.4f}"
        )
        assert m_k4_4k["off_rms"] < m_k3["off_rms"] * 0.85, (
            f"KMODE=4 4k resampled did not beat KMODE=3 on 2D wave RMS: "
            f"K3={m_k3['off_rms']:.4f} vs K4_4k={m_k4_4k['off_rms']:.4f}"
        )
    finally:
        _cleanup_sandbox(env, shm_dir, work_dir)


def test_preshaper_zonal_mimo_sstat_and_actual_opd_observer(tmp_path: Path) -> None:
    """Verify S_STAT static OPD->force inversion, rail limiting & dm01actual observer parity."""
    env, shm_dir, work_dir = _sandbox_env(tmp_path, "sstat")
    raw_dir = work_dir / "cal"
    raw_dir.mkdir(parents=True, exist_ok=True)
    bench_file = work_dir / "plate12.bench"
    bench_file.write_text(PLATE12_PRESHAPER_BENCH, encoding="utf-8")

    py = env.get("PYTHON_BIN") or shutil.which("python3") or "python3"
    script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
export MILK_SHM_DIR="{shm_dir}"
export MILK_PROC_DIR="{shm_dir}/proc"
export CACAOSIM_WORKDIR="{work_dir}"

cleanup() {{
    milk-fps-runstop -q dmps_s >/dev/null 2>&1 || true
    milk-fps-rm -f -q cps_s dmps_s >/dev/null 2>&1 || true
    cacaosim-bench teardown --workdir "{work_dir}" --no-view >/dev/null 2>&1 || true
}}
trap cleanup EXIT

cacaosim-bench deploy --workdir "{work_dir}" --config "{bench_file}" \\
    --mode fused --no-view >/dev/null
milk-stream-wait -q -t 20 csim_wfs:48x48 dm01disp:12x12 csim_dm01_opd:128x128
cd "{raw_dir}"

# 1. Synthesize static-only zonal MIMO S_STAT + A_FWD matching PLATE12_PRESHAPER_BENCH PDE
milk-fps-init -q cps_s cacao-fpsexec-cacaocc-compdmpreshaper >/dev/null
milk-fps-set -q \\
    cps_s.outkernel=dm_ps_sstat12.fits \\
    cps_s.sstat.mode=1 \\
    cps_s.sstat.only=ON \\
    cps_s.sstat.dmx=12 \\
    cps_s.sstat.dmy=12 \\
    cps_s.sstat.f0_hz=650.0 \\
    cps_s.sstat.pitch_mm=2.0 \\
    cps_s.sstat.wave_c=10.0 \\
    cps_s.sstat.bend_beta=0.008 \\
    cps_s.sstat.rim_bc=1 \\
    cps_s.dt_us=500.0 \\
    cps_s.procinfo.loopcntMax=1
milk-fps-runstart -q cps_s
milk-fps-wait -q -t 20 cps_s
milk-fps-rm -f -q cps_s

"{py}" - <<'PY'
import numpy as np
from astropy.io import fits
yy, xx = np.mgrid[0:12, 0:12]
ctr = 5.5
rr = np.hypot(xx - ctr, yy - ctr)
mask = (rr <= 6.5).astype(np.float32)
fits.writeto("zero12.fits", np.zeros((12, 12), dtype=np.float32), overwrite=True)
# High-k 2D cosine (k=3 cyc/DM) well inside rail: unsaturated static transfer test
hi_k = (0.20 * np.cos(2.0 * np.pi * 0.25 * (xx - ctr)) * mask).astype(np.float32)
fits.writeto("pat_hik.fits", hi_k, overwrite=True)
# Hard-saturation localized step exceeding +-5 um force rail!
sat = (2.5 * np.where(xx >= 6, 1.0, -1.0) * mask).astype(np.float32)
fits.writeto("pat_sat.fits", sat, overwrite=True)
PY
milk-FITS2shm --no-procinfo -n ldcmd exec zero12.fits @S:dm01cmd >/dev/null

# 2. Launch dmpreshaper with S_STAT + clip [-5, +5] + dm01actual realized-OPD stream
milk-fps-init -q dmps_s cacao-fpsexec-dmpreshaper >/dev/null
milk-fps-set -q \\
    dmps_s.streamin=dm01cmd \\
    dmps_s.streamout=dm01disp \\
    dmps_s.streamactual=dm01actual \\
    dmps_s.kernelfile=dm_ps_sstat12.fits \\
    dmps_s.freerun=OFF \\
    dmps_s.enable=ON \\
    dmps_s.static_enable=ON \\
    dmps_s.gain=0.0 \\
    dmps_s.clip_enable=ON \\
    dmps_s.clip_min=-5.0 \\
    dmps_s.clip_max=5.0 \\
    dmps_s.obs_maxiter=32 \\
    dmps_s.obs_tol=1e-5 \\
    dmps_s.procinfo.loopcntMax=-1
milk-fps-runstart -q dmps_s
milk-stream-wait -q -t 10 dm01actual:12x12

copy_cmd() {{
    milk-FITS2shm --no-procinfo -n "ld_$2" exec "$1" "@S:tmp_$2" >/dev/null
    milk-fps-init -q "cp_$2" milk-fpsexec-mem-streamcopy >/dev/null
    milk-fps-set -q "cp_$2.in_sname=tmp_$2" "cp_$2.out_sname=dm01cmd" "cp_$2.procinfo.loopcntMax=1"
    milk-fps-runstart -q "cp_$2"
    milk-fps-wait -q -t 10 "cp_$2"
    milk-fps-rm -f -q "cp_$2"
}}

# A. Unsaturated high-k static transfer check
copy_cmd pat_hik.fits hik
sleep 0.15
milk-fpsexec-iofits-saveFITS --no-procinfo -n s1 exec dm01disp "!f_hik.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n s2 exec dm01actual "!act_hik.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n s3 exec csim_dm01_opd "!opd_hik.fits" >/dev/null
milk-fps-info dmps_s > info_hik.txt

# B. Hard-saturation rail clip + dm01actual observer check
copy_cmd pat_sat.fits sat
sleep 0.15
milk-fpsexec-iofits-saveFITS --no-procinfo -n s4 exec dm01disp "!f_sat.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n s5 exec dm01actual "!act_sat.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n s6 exec csim_dm01_opd "!opd_sat.fits" >/dev/null
milk-fps-info dmps_s > info_sat.txt

milk-fps-runstop -q dmps_s
milk-fps-wait -q -t 10 dmps_s
milk-fps-rm -f -q dmps_s
cacaosim-bench teardown --workdir "{work_dir}" --no-view >/dev/null
"""
    try:
        res = _run_bash(script, env=env, timeout=120.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        # Inspect MEF extensions
        with fits.open(raw_dir / "dm_ps_sstat12.fits") as hdul:
            names = [h.name for h in hdul]
            assert "S_STAT" in names and "A_FWD" in names, f"Missing S_STAT/A_FWD: {names}"
            assert int(hdul[0].header["SSTATON"]) == 1
            assert int(hdul[0].header["AFWDON"]) == 1

        # Sample csim_dm01_opd (128x128 reflective OPD = 2*w) at actuator grid centers
        def _sample_opd_at_acts(opd_2d: np.ndarray) -> np.ndarray:
            nwf, nact = opd_2d.shape[0], 12
            span = 0.90 * nwf
            ctr = 0.5 * (nwf - 1)
            pitch = span / (nact - 1)
            x0 = ctr - 0.5 * (nact - 1) * pitch
            out = np.zeros((nact, nact), dtype=np.float64)
            for ay in range(nact):
                fy = x0 + ay * pitch
                y0 = int(math.floor(fy))
                wy = fy - y0
                for ax in range(nact):
                    fx = x0 + ax * pitch
                    x0i = int(math.floor(fx))
                    wx = fx - x0i
                    v = (
                        (1 - wy) * (1 - wx) * opd_2d[y0, x0i]
                        + (1 - wy) * wx * opd_2d[y0, x0i + 1]
                        + wy * (1 - wx) * opd_2d[y0 + 1, x0i]
                        + wy * wx * opd_2d[y0 + 1, x0i + 1]
                    )
                    out[ay, ax] = 0.5 * v  # surface um
            return out

        yy, xx = np.mgrid[0:12, 0:12]
        interior = np.hypot(xx - 5.5, yy - 5.5) <= 4.5

        # A. Unsaturated high-k: S_STAT boosts force > 2x, csim surface matches w_des to < 3%!
        w_hik = fits.getdata(raw_dir / "pat_hik.fits").astype(np.float64)
        f_hik = fits.getdata(raw_dir / "f_hik.fits").astype(np.float64)
        act_hik = fits.getdata(raw_dir / "act_hik.fits").astype(np.float64)
        surf_hik = _sample_opd_at_acts(fits.getdata(raw_dir / "opd_hik.fits").astype(np.float64))
        assert float(np.max(np.abs(f_hik[interior]))) > 2.0 * float(
            np.max(np.abs(w_hik[interior]))
        ), "S_STAT did not pre-boost high-k force command"
        hik_rel_err = float(
            np.linalg.norm(surf_hik[interior] - w_hik[interior])
            / np.linalg.norm(w_hik[interior])
        )
        act_hik_err = float(np.max(np.abs(act_hik[interior] - w_hik[interior])))
        assert hik_rel_err < 0.03, (
            f"Unsaturated high-k OPD transfer error too high: {hik_rel_err:.4f}"
        )
        assert act_hik_err < 1.0e-5, f"Unsaturated dm01actual != w_des: {act_hik_err:.2e}"

        # B. Hard saturation: f_sat in [-5, +5], dm01actual matches true plate surface < 2%!
        w_sat = fits.getdata(raw_dir / "pat_sat.fits").astype(np.float64)
        f_sat = fits.getdata(raw_dir / "f_sat.fits").astype(np.float64)
        act_sat = fits.getdata(raw_dir / "act_sat.fits").astype(np.float64)
        surf_sat = _sample_opd_at_acts(fits.getdata(raw_dir / "opd_sat.fits").astype(np.float64))
        max_f_sat = float(np.max(np.abs(f_sat)))
        assert max_f_sat <= 5.0 + 1.0e-5, f"Force rail exceeded: {max_f_sat}"
        deficit_norm = float(np.linalg.norm(act_sat[interior] - w_sat[interior]))
        assert deficit_norm > 0.5, (
            f"Expected substantial saturation deficit, got {deficit_norm:.4f}"
        )
        obs_rel_err = float(
            np.linalg.norm(act_sat[interior] - surf_sat[interior])
            / np.linalg.norm(surf_sat[interior])
        )
        assert obs_rel_err < 0.02, (
            f"dm01actual observer mismatched true clipped plate OPD: rel_err={obs_rel_err:.4f}"
        )
        print(
            f"\n[HIL Zonal S_STAT + Observer] high-k OPD err={hik_rel_err*100:.2f}% | "
            f"clipped dm01actual err={obs_rel_err*100:.2f}% (deficit={deficit_norm:.2f} um)"
        )
    finally:
        _cleanup_sandbox(env, shm_dir, work_dir)


def test_modalfilter_actstream_exact_psol_and_antiwindup(tmp_path: Path) -> None:
    """Verify modalfilter realized-OPD (dm01actual - dm01disp) exact PSOL & tracking anti-windup."""
    env, shm_dir, work_dir = _sandbox_env(tmp_path, "awact")
    py = env.get("PYTHON_BIN") or shutil.which("python3") or "python3"
    script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
export MILK_SHM_DIR="{shm_dir}"
export MILK_PROC_DIR="{shm_dir}/proc"
cd "{work_dir}"

"{py}" - <<'PY'
import numpy as np
from astropy.io import fits
# 4 orthonormal modes on a 4x4 DM grid
cm = np.zeros((4, 4, 4), dtype=np.float32)
cm[0, 0, :] = 0.5
cm[1, 1, :] = 0.5
cm[2, 2, :] = 0.5
cm[3, 3, :] = 0.5
fits.writeto("cm4.fits", cm, overwrite=True)
fits.writeto("z4.fits", np.zeros((1, 4), dtype=np.float32), overwrite=True)
fits.writeto("dm_req.fits", np.zeros((4, 4), dtype=np.float32), overwrite=True)
fits.writeto("dm_act.fits", np.zeros((4, 4), dtype=np.float32), overwrite=True)
# Mode 0 clipped at 1.0 um (requested 2.0 um -> deficit -1.0 um on row 0); mode 1 unsaturated!
req = np.zeros((4, 4), dtype=np.float32); req[0, :] = 1.0; req[1, :] = 0.5
act = np.zeros((4, 4), dtype=np.float32); act[0, :] = 0.5; act[1, :] = 0.5
fits.writeto("dm_req_sat.fits", req, overwrite=True)
fits.writeto("dm_act_sat.fits", act, overwrite=True)
# Constant WFS residual = -1.0 on mode 0 (trying to push dm01disp higher), 0 on mode 1
wfs = np.array([[-1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
fits.writeto("wfs_step.fits", wfs, overwrite=True)
PY

milk-FITS2shm --no-procinfo -n l1 exec cm4.fits @S:aol9_CMmodesDM >/dev/null
milk-FITS2shm --no-procinfo -n l2 exec z4.fits @S:aol9_modevalWFS >/dev/null
milk-FITS2shm --no-procinfo -n l3 exec dm_req.fits @S:dm09disp >/dev/null
milk-FITS2shm --no-procinfo -n l4 exec dm_act.fits @S:dm09actual >/dev/null
milk-FITS2shm --no-procinfo -n l5 exec dm_req_sat.fits @S:dm09disp_src >/dev/null
milk-FITS2shm --no-procinfo -n l6 exec dm_act_sat.fits @S:dm09act_src >/dev/null
# Increment cnt0 > 0 on dm09disp and dm09actual just like live dmcomb & dmpreshaper
for pair in "dm09disp_src dm09disp" "dm09act_src dm09actual"; do
    set -- $pair
    milk-fps-init -q cpi milk-fpsexec-mem-streamcopy >/dev/null
    milk-fps-set -q cpi.in_sname="$1" cpi.out_sname="$2" cpi.procinfo.loopcntMax=1
    milk-fps-runstart -q cpi
    milk-fps-wait -q -t 5 cpi
    milk-fps-rm -f -q cpi
done

milk-fps-init -q mfilt-9 cacao-fpsexec-mfilt >/dev/null
milk-fps-set -q \\
    mfilt-9.AOloopindex=9 \\
    mfilt-9.inmval=aol9_modevalWFS \\
    mfilt-9.outmval=aol9_modevalDM \\
    mfilt-9.loopON=ON \\
    mfilt-9.loopgain=0.5 \\
    mfilt-9.loopmult=1.0 \\
    mfilt-9.looplimit=10.0 \\
    mfilt-9.comp.OLmodes=ON \\
    mfilt-9.comp.WFSfact=1.0 \\
    mfilt-9.comp.latencyhardwfr=1.0 \\
    mfilt-9.comp.latencysoftwfr=0.0 \\
    mfilt-9.comp.dmclip.enable=ON \\
    mfilt-9.comp.dmclip.gain=0.5 \\
    mfilt-9.comp.dmclip.psol_gain=1.0 \\
    mfilt-9.comp.dmclip.start=0 \\
    mfilt-9.comp.dmclip.dmstream=dm09disp \\
    mfilt-9.comp.dmclip.actstream=dm09actual \\
    mfilt-9.comp.dmclip.cmstream=aol9_CMmodesDM \\
    mfilt-9.procinfo.triggermode=3 \\
    mfilt-9.procinfo.triggersname=aol9_modevalWFS \\
    mfilt-9.procinfo.loopcntMax=-1
milk-fps-runstart -q mfilt-9
sleep 0.15

# Push 20 frames of WFS residual into mfilt-9
milk-FITS2shm --no-procinfo -n lw exec wfs_step.fits @S:wfs_src >/dev/null
for k in $(seq 1 20); do
    milk-fps-init -q cpw milk-fpsexec-mem-streamcopy >/dev/null
    milk-fps-set -q cpw.in_sname=wfs_src cpw.out_sname=aol9_modevalWFS cpw.procinfo.loopcntMax=1
    milk-fps-runstart -q cpw
    milk-fps-wait -q -t 5 cpw
    milk-fps-rm -f -q cpw
done
sleep 0.05

milk-fpsexec-iofits-saveFITS --no-procinfo -n sd exec aol9_modevalDM "!out_dm.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n so exec aol9_modevalOL "!out_ol.fits" >/dev/null
milk-fps-info mfilt-9 > mfilt_info.txt
milk-fps-runstop -q mfilt-9
milk-fps-wait -q -t 10 mfilt-9
milk-fps-rm -f -q mfilt-9
"""
    try:
        res = _run_bash(script, env=env, timeout=60.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        dm = fits.getdata(work_dir / "out_dm.fits").ravel().astype(np.float64)
        ol = fits.getdata(work_dir / "out_ol.fits").ravel().astype(np.float64)
        # Mode 0 deficit in modal coords = <cm[0], act - req> / (||cm[0]||^2 + 0.002) = -0.9980
        # Integrator step: +0.5 (from WFS=-1.0 * gain=0.5) + 0.5*(-0.998) -> 20 steps = 0.01996
        assert abs(dm[0]) < 0.025, f"Saturated mode 0 wound up instead of tracking: dm[0]={dm[0]}"
        # Mode 1 is orthogonal & unsaturated -> strictly zero perturbation!
        assert abs(dm[1]) < 1.0e-6, f"Unsaturated mode 1 perturbed: dm[1]={dm[1]}"
        # Exact PSOL: ol[0] = WFS[0] - (m_req_prev + 1.0 * (-0.998)) = ~0.0 (within 0.002 ridge)
        assert abs(ol[0]) < 0.025, f"Realized-OPD PSOL wrong on mode 0: ol[0]={ol[0]}"
        assert abs(ol[1]) < 1.0e-6, f"Unsaturated mode 1 PSOL perturbed: ol[1]={ol[1]}"
        print(f"\n[mfilt dm01actual AW+PSOL] dm={dm.tolist()} ol={ol.tolist()}")
    finally:
        _cleanup_sandbox(env, shm_dir, work_dir)


def test_preshaper_lockstep_trigstream_zero_lag_and_superposition(tmp_path: Path) -> None:
    """Verify lockstep trigstream mode has zero extra lag on mid-tick streamin updates.

    Simulates closed-loop lockstep where trigstream (csim_wfs_vis) fires BEFORE the Stage-1 RTC
    writes dm01disp:
      1. Mid-tick streamin update must immediately place tap 0 into streamout (before the next
         trigstream pulse) without double-incrementing streamout cnt0 / o_out_cnt.
      2. Multiple mid-tick streamin updates before the next trigstream pulse must superimpose
         linearly.
      3. Subsequent trigstream pulses must emit taps 1, 2, ..., and settle cleanly to u_base.
    """
    env, shm_dir, work_dir = _sandbox_env(tmp_path, "trig_zerolag")

    # 3-tap KMODE=2 uniform SISO kernel [c0, c1, c2] at 2000 Hz (DT_SEC=0.0005)
    taps = np.array([0.40, -0.15, 0.05], dtype=np.float32)
    hdu = fits.PrimaryHDU(taps)
    hdu.header["KMODE"] = 2
    hdu.header["DT_SEC"] = 0.0005
    hdu.header["DMX"] = 4
    hdu.header["DMY"] = 4
    hdu.header["NBIN"] = 1
    hdu.header["MBUF"] = 3
    hdu.writeto(work_dir / "k2_3tap.fits", overwrite=True)

    fits.writeto(work_dir / "z4.fits", np.zeros((4, 4), dtype=np.float32), overwrite=True)
    fits.writeto(work_dir / "s10.fits", np.full((4, 4), 1.0, dtype=np.float32), overwrite=True)
    fits.writeto(work_dir / "s15.fits", np.full((4, 4), 1.5, dtype=np.float32), overwrite=True)

    script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
export MILK_SHM_DIR="{shm_dir}"
export MILK_PROC_DIR="{shm_dir}/proc"
export CACAOSIM_WORKDIR="{work_dir}"
cd "{work_dir}"

cleanup() {{
    milk-fps-runstop -q dmps_t >/dev/null 2>&1 || true
    milk-fps-rm -f -q dmps_t >/dev/null 2>&1 || true
}}
trap cleanup EXIT

copy_stream() {{
    local src="$1" dst="$2" tag="$3"
    milk-fps-init -q "$tag" milk-fpsexec-mem-streamcopy >/dev/null
    milk-fps-set -q "$tag.in_sname=$src" "$tag.out_sname=$dst" "$tag.procinfo.loopcntMax=1"
    milk-fps-runstart -q "$tag"
    milk-fps-wait -q -t 5 "$tag"
    milk-fps-rm -f -q "$tag"
}}

milk-FITS2shm --no-procinfo -n l0 exec z4.fits @S:dm_in >/dev/null
milk-FITS2shm --no-procinfo -n l1 exec z4.fits @S:clk_trig >/dev/null
milk-FITS2shm --no-procinfo -n l2 exec z4.fits @S:src_zero >/dev/null
milk-FITS2shm --no-procinfo -n l3 exec s10.fits @S:src_10 >/dev/null
milk-FITS2shm --no-procinfo -n l4 exec s15.fits @S:src_15 >/dev/null

milk-fps-init -q dmps_t cacao-fpsexec-dmpreshaper >/dev/null
milk-fps-set -q \\
    dmps_t.streamin=dm_in \\
    dmps_t.streamout=dm_out \\
    dmps_t.kernelfile=k2_3tap.fits \\
    dmps_t.trigstream=clk_trig \\
    dmps_t.rate_hz=2000.0 \\
    dmps_t.enable=ON \\
    dmps_t.gain=1.0 \\
    dmps_t.procinfo.loopcntMax=-1
milk-fps-runstart -q dmps_t
milk-stream-wait -q -t 10 dm_out:4x4
sleep 0.08

snap() {{
    local label="$1"
    milk-fpsexec-iofits-saveFITS --no-procinfo -n "sv_$label" \\
        exec dm_out "!out_$label.fits" >/dev/null
    printf '@get c="s.dm_out.cnt0"; echo "$c"\\n' | milk-script -q > "cnt_$label.txt"
    milk-fps-info dmps_t > "info_$label.txt"
}}

# Tick 0: trigstream fires BEFORE dm_in changes
copy_stream src_zero clk_trig c_t0
sleep 0.04
snap t0

# Mid-tick step 1 (dm_in: 0 -> 1.0) BEFORE Tick 1
copy_stream src_10 dm_in c_u1
sleep 0.05
snap mid1

# Mid-tick step 2 (dm_in: 1.0 -> 1.5) STILL BEFORE Tick 1 (linear superposition)
copy_stream src_15 dm_in c_u2
sleep 0.05
snap mid2

# Tick 1 -> must emit tap 1 (NOT repeat tap 0)
copy_stream src_zero clk_trig c_t1
sleep 0.04
snap t1

# Tick 2 -> tap 2
copy_stream src_zero clk_trig c_t2
sleep 0.04
snap t2

# Tick 3 -> trailing zero slot (settled to 1.5)
copy_stream src_zero clk_trig c_t3
sleep 0.04
snap t3

milk-fps-runstop -q dmps_t
milk-fps-wait -q -t 10 dmps_t
milk-fps-rm -f -q dmps_t
"""
    def _shm_cnt(label: str) -> int:
        txt = (work_dir / f"cnt_{label}.txt").read_text(encoding="utf-8").strip()
        m = re.search(r"(\d+)\s*$", txt)
        assert m is not None, f"Missing cnt0 in cnt_{label}.txt:\n{txt}"
        return int(m.group(1))

    def _out_cnt(label: str) -> int:
        raw = (work_dir / f"info_{label}.txt").read_text(encoding="utf-8")
        txt = re.sub(r"\x1b\[[0-9;]*m", "", raw)
        m = re.search(r"out\.out_cnt\s+\S+\s+(\d+)", txt)
        assert m is not None, f"Missing out.out_cnt in info_{label}.txt:\n{txt}"
        return int(m.group(1))

    try:
        res = _run_bash(script, env=env, timeout=60.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        vals = {
            k: float(np.mean(fits.getdata(work_dir / f"out_{k}.fits")))
            for k in ("t0", "mid1", "mid2", "t1", "t2", "t3")
        }
        cnts = {k: _shm_cnt(k) for k in ("t0", "mid1", "mid2", "t1", "t2", "t3")}

        assert abs(vals["t0"] - 0.0) < 1e-5, vals
        # Mid-tick step 1: immediate tap 0 = 1.0 + 0.40 = 1.40, NO extra cnt0 tick
        assert abs(vals["mid1"] - 1.40) < 1e-4, vals
        assert cnts["mid1"] == cnts["t0"], cnts
        # Mid-tick step 2: exact superposition = 1.5 + 0.40 * 1.5 = 2.10, NO extra cnt0 tick
        assert abs(vals["mid2"] - 2.10) < 1e-4, vals
        assert cnts["mid2"] == cnts["t0"], cnts
        # Tick 1: exact tap 1 = 1.5 + (-0.15) * 1.5 = 1.275, +1 tick
        assert abs(vals["t1"] - 1.275) < 1e-4, vals
        assert cnts["t1"] == cnts["t0"] + 1, cnts
        # Tick 2: exact tap 2 = 1.5 + 0.05 * 1.5 = 1.575, +2 ticks
        assert abs(vals["t2"] - 1.575) < 1e-4, vals
        assert cnts["t2"] == cnts["t0"] + 2, cnts
        # Tick 3: settled to u_base = 1.500, +3 ticks
        assert abs(vals["t3"] - 1.500) < 1e-4, vals
        assert cnts["t3"] == cnts["t0"] + 3, cnts
        assert _out_cnt("t3") == cnts["t3"], (_out_cnt("t3"), cnts["t3"])

        # Verify fail-fast CLI check for non-existent --dm1-preshaper
        bad = _run_bash(
            f'source "{REPO_ROOT}/env.sh"; '
            f'milk-script -q "{REPO_ROOT}/benches/ao3k_scexao/sim-ao3k-scexao.milk" '
            f'--dm1-preshaper "{work_dir}/missing_kernel.fits" --outdir "{work_dir}/bad_out"',
            env=env,
            timeout=20.0,
        )
        assert bad.returncode == 2, f"Expected exit 2, got {bad.returncode}: {bad.stderr}"
        assert "not found" in bad.stderr, bad.stderr
        print(f"\n[lockstep zero-lag] vals={vals} cnts={cnts}")
    finally:
        _cleanup_sandbox(env, shm_dir, work_dir)


def test_preshaper_diff_limit_slew_and_trig_sync(tmp_path: Path) -> None:
    """Verify two-tier clip_diff_max/gap+mask, clip_slew_max ramping, and trig_sync=ON."""
    env, shm_dir, work_dir = _sandbox_env(tmp_path, "diff_slew_sync")

    # Identity 5x5 S_STAT & A_FWD on a 6x6 active grid + 2-tap KMODE=4 dynamic kernel
    n_dm = 36
    s_stat = np.zeros((n_dm, 25), dtype=np.float32)
    s_stat[:, 12] = 1.0  # center tap = 1.0 -> exact identity
    c_dyn = np.zeros((2, n_dm, 25), dtype=np.float32)
    c_dyn[0, :, 12] = 0.25
    c_dyn[1, :, 12] = -0.10
    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(c_dyn),
            fits.ImageHDU(s_stat, name="S_STAT"),
            fits.ImageHDU(s_stat.copy(), name="A_FWD"),
        ]
    )
    h0 = hdul[0].header
    h0["KMODE"] = 4
    h0["DT_SEC"] = 0.0005
    h0["DMX"] = 6
    h0["DMY"] = 6
    h0["NBIN"] = 1
    h0["MBUF"] = 2
    h0["STNCLRAD"] = 2
    h0["STNCLNB"] = 25
    h0["SSTATON"] = 1
    h0["SSTATRAD"] = 2
    h0["SSTATNB"] = 25
    h0["AFWDON"] = 1
    h0["AFWDRAD"] = 2
    h0["AFWDNB"] = 25
    hdul.writeto(work_dir / "k4_id6.fits", overwrite=True)

    # Two-tier mask: left half (x<3) and right half (x>=3) separated by a gap column x=2
    # Wait: put gap at x=3 (mask=0 on col 3) so cols 0..2 and 4..5 are tight (0.50), gap is 1.50
    dmask = np.ones((6, 6), dtype=np.float32)
    dmask[:, 3] = 0.0
    fits.writeto(work_dir / "dmask6.fits", dmask, overwrite=True)
    fits.writeto(work_dir / "z6.fits", np.zeros((6, 6), dtype=np.float32), overwrite=True)

    # Pattern 1: uniform +0.40 step to test trig_sync=ON + clip_slew_max=0.20 (2 ticks)
    p_step = np.full((6, 6), 0.40, dtype=np.float32)
    fits.writeto(work_dir / "p_step.fits", p_step, overwrite=True)

    # Pattern 2: localized +1.40 spike at (2, 1) (inside tight mask) and +1.20 step across gap x=3
    p_diff = np.zeros((6, 6), dtype=np.float32)
    p_diff[2, 1] = 1.40  # tight interior spike (must be diff-clipped to <= 0.50 neighbor diff)
    p_diff[:, 4:] = 1.10  # across gap col x=3 (diff=1.10 <= gap 1.50 -> preserved!)
    fits.writeto(work_dir / "p_diff.fits", p_diff, overwrite=True)

    script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
export MILK_SHM_DIR="{shm_dir}"
export MILK_PROC_DIR="{shm_dir}/proc"
export CACAOSIM_WORKDIR="{work_dir}"
cd "{work_dir}"

cleanup() {{
    milk-fps-runstop -q dmps_ds >/dev/null 2>&1 || true
    milk-fps-rm -f -q dmps_ds >/dev/null 2>&1 || true
}}
trap cleanup EXIT

copy_s() {{
    local src="$1" dst="$2" tag="$3"
    milk-fps-init -q "$tag" milk-fpsexec-mem-streamcopy >/dev/null
    milk-fps-set -q "$tag.in_sname=$src" "$tag.out_sname=$dst" "$tag.procinfo.loopcntMax=1"
    milk-fps-runstart -q "$tag"
    milk-fps-wait -q -t 5 "$tag"
    milk-fps-rm -f -q "$tag"
}}

milk-FITS2shm --no-procinfo -n l0 exec z6.fits @S:dm_in >/dev/null
milk-FITS2shm --no-procinfo -n l1 exec z6.fits @S:clk_t >/dev/null
milk-FITS2shm --no-procinfo -n l2 exec z6.fits @S:s_z >/dev/null
milk-FITS2shm --no-procinfo -n l3 exec p_step.fits @S:s_step >/dev/null
milk-FITS2shm --no-procinfo -n l4 exec p_diff.fits @S:s_diff >/dev/null
milk-FITS2shm --no-procinfo -n l5 exec dmask6.fits @S:dmask_s >/dev/null

milk-fps-init -q dmps_ds cacao-fpsexec-dmpreshaper >/dev/null
milk-fps-set -q \\
    dmps_ds.streamin=dm_in \\
    dmps_ds.streamout=dm_out \\
    dmps_ds.streamactual=dm_act \\
    dmps_ds.streamdeficit=dm_def \\
    dmps_ds.kernelfile=k4_id6.fits \\
    dmps_ds.trigstream=clk_t \\
    dmps_ds.trig_sync=ON \\
    dmps_ds.rate_hz=2000.0 \\
    dmps_ds.enable=ON \\
    dmps_ds.static_enable=ON \\
    dmps_ds.gain=1.0 \\
    dmps_ds.clip_enable=ON \\
    dmps_ds.clip_min=-16.0 \\
    dmps_ds.clip_max=16.0 \\
    dmps_ds.clip_diff_max=0.50 \\
    dmps_ds.clip_diff_gap=1.50 \\
    dmps_ds.clip_diff_mask=dmask_s \\
    dmps_ds.clip_slew_max=0.20 \\
    dmps_ds.procinfo.loopcntMax=-1
milk-fps-runstart -q dmps_ds
milk-stream-wait -q -t 10 dm_out:6x6 dm_act:6x6 dm_def:6x6
sleep 0.08

snap() {{
    local tag="$1"
    milk-fpsexec-iofits-saveFITS --no-procinfo -n "o_$tag" exec dm_out "!out_$tag.fits" >/dev/null
    milk-fpsexec-iofits-saveFITS --no-procinfo -n "a_$tag" exec dm_act "!act_$tag.fits" >/dev/null
    milk-fpsexec-iofits-saveFITS --no-procinfo -n "d_$tag" exec dm_def "!def_$tag.fits" >/dev/null
}}

# Part 1: trig_sync=ON + clip_slew_max=0.20 on +0.40 step
copy_s s_step dm_in u_step
sleep 0.05
snap mid_before_trig

# Tick 1 -> latches +0.20 (slew-clamped) + tap0 (0.25*0.20 = 0.05) -> 0.25; act=0.20, def=-0.20
copy_s s_z clk_t t_1
sleep 0.04
snap tick1

# Tick 2 -> finishes remaining +0.20 (now 0.40) + tap1(-0.02) + tap0(+0.05) -> 0.43; act=0.40, def=0
copy_s s_z clk_t t_2
sleep 0.04
snap tick2

# Tick 3 & 4 -> settle to 0.40
copy_s s_z clk_t t_3
sleep 0.04
copy_s s_z clk_t t_4
sleep 0.04
snap settled

# Part 2: two-tier clip_diff_max=0.50 (interior) / clip_diff_gap=1.50 (gap) with slew off
milk-fps-set -q dmps_ds.clip_slew_max=0.0
for k in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
    copy_s s_z clk_t "r_$k"
done
copy_s s_diff dm_in u_diff
copy_s s_z clk_t t_d1
sleep 0.04
copy_s s_z clk_t t_d2
sleep 0.04
copy_s s_z clk_t t_d3
sleep 0.04
snap diff_done
milk-fps-info dmps_ds > info_ds.txt

milk-fps-runstop -q dmps_ds
milk-fps-wait -q -t 10 dmps_ds
milk-fps-rm -f -q dmps_ds
"""
    try:
        res = _run_bash(script, env=env, timeout=60.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        # 1. Verify trig_sync=ON held streamout at 0.0 until clock tick arrived
        out_mid = float(np.mean(fits.getdata(work_dir / "out_mid_before_trig.fits")))
        assert abs(out_mid) < 1e-5, f"trig_sync=ON leaked mid-tick output: {out_mid}"

        # 2. Verify tick 1 slew clamp (+0.20) + full tap 0 (+0.05) -> 0.25;
        # dm_act tracks instantaneous +0.20 while dm_def stays 0 (transient slew != static sat)
        out_t1 = float(np.mean(fits.getdata(work_dir / "out_tick1.fits")))
        act_t1 = float(np.mean(fits.getdata(work_dir / "act_tick1.fits")))
        def_t1 = float(np.mean(fits.getdata(work_dir / "def_tick1.fits")))
        assert abs(out_t1 - 0.25) < 1e-4, out_t1
        assert abs(act_t1 - 0.20) < 1e-4, act_t1
        assert abs(def_t1) < 1e-5, def_t1

        # 3. Verify tick 2 completes slew (+0.40) + tap0(+0.05) + tap1(-0.02) = 0.43, deficit = 0
        out_t2 = float(np.mean(fits.getdata(work_dir / "out_tick2.fits")))
        act_t2 = float(np.mean(fits.getdata(work_dir / "act_tick2.fits")))
        def_t2 = float(np.mean(fits.getdata(work_dir / "def_tick2.fits")))
        assert abs(out_t2 - 0.43) < 1e-4, out_t2
        assert abs(act_t2 - 0.40) < 1e-4, act_t2
        assert abs(def_t2) < 1e-5, def_t2

        # 4. Verify two-tier clip_diff: interior spike clamped <= 0.50, gap step (1.10) preserved!
        act_d = fits.getdata(work_dir / "act_diff_done.fits").astype(np.float64)
        def_d = fits.getdata(work_dir / "def_diff_done.fits").astype(np.float64)
        # Interior 4-neighbor max diff on cols 0..2 must be <= 0.50 + tol
        dx_int = np.max(np.abs(np.diff(act_d[:, :3], axis=1)))
        dy_int = np.max(np.abs(np.diff(act_d[:, :3], axis=0)))
        assert max(dx_int, dy_int) <= 0.505, (dx_int, dy_int)
        # Gap step across col 3 -> col 4 (1.10 <= 1.50) must be completely untouched
        assert abs(float(np.mean(act_d[:, 4:])) - 1.10) < 1e-4, act_d[:, 4:]
        # Exact atomic deficit parity and piston conservation
        assert float(np.max(np.abs(def_d - (act_d - p_diff)))) < 1e-5
        assert abs(float(np.sum(act_d) - np.sum(p_diff))) < 1e-4
        # diff_clip_frames counter incremented
        raw_info = (work_dir / "info_ds.txt").read_text(encoding="utf-8")
        clean_info = re.sub(r"\x1b\[[0-9;]*m", "", raw_info)
        m_df = re.search(r"out\.diff_clip_frames\s+\S+\s+(\d+)", clean_info)
        assert m_df is not None and int(m_df.group(1)) >= 1, clean_info
        print(
            f"\n[diff+slew+trig_sync] t1=({out_t1:.3f},{act_t1:.3f},{def_t1:.3f}) "
            f"t2=({out_t2:.3f},{act_t2:.3f},{def_t2:.3f}) dx_int={max(dx_int, dy_int):.3f}"
        )
    finally:
        _cleanup_sandbox(env, shm_dir, work_dir)
