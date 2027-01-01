# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end lock-step closed-loop tests for cacao-fpsexec-modalopt + mfilt safety clamp.

Validates:
  1. Live joint per-mode (gain, leak) autotuning via cacao-fpsexec-modalopt updating
     cacao-fpsexec-mfilt over POSIX SHM (aol0_mgainfact, aol0_mmultfact) with automatic
     loopgain/loopmult reference detection across 3 distinct mode regimes:
       - Band A (m=0..7): slow Kolmogorov turbulence -> high gain, high alpha (~0.99+)
       - Band B (m=8..23): band-pass Stage-2-like turbulence -> stronger leak (lower alpha)
       - Band C (m=24..63): pure white WFS noise (faint regime) -> gain collapsed near floor,
         SNR-adaptive memory stretched (tau_C > 1.8 * tau_A), and large WFE drop vs static.
  2. Dual regime-change detector (mid-run 10x noise / flux drop), fast lag-d ringing guard
     (unmodeled 2.2x optical-gain jump keeps loop bounded), and modalfilter.c mmult<=1 clamp.
  3. Real cacaosim AO3k + SCExAO telemetry replay through compiled C binaries (when present).
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess

from astropy.io import fits
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

MOPT_LOCKSTEP_C = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ImageStreamIO/ImageStreamIO.h"

static int read_bin_f32(const char *path, float *buf, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t got = fread(buf, sizeof(float), n, f);
    fclose(f);
    return (got == n) ? 0 : -1;
}

static int write_bin_f32(const char *path, const float *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t put = fwrite(buf, sizeof(float), n, f);
    fclose(f);
    return (put == n) ? 0 : -1;
}

/*
 * Lock-step closed-loop driver for mfilt + optional modalopt with fractional delay
 * H(z) = (1 - lat_frac) * z^{-lat_int} + lat_frac * z^{-(lat_int + 1)} and time-varying
 * per-frame optical-gain multiplier og_step[k].
 *
 * Usage:
 *   mopt_lockstep <n_mode> <n_step> <tb_sz> <lat_fr> <wait_mopt>
 *                 <phi.bin> <noise.bin> <og_step.bin>
 *                 <res_out.bin> <g_snap.bin> <a_snap.bin> <mopt_final.bin>
 */
int main(int argc, char **argv) {
    if (argc < 13) return 2;
    int   n_mode    = atoi(argv[1]);
    int   n_step    = atoi(argv[2]);
    int   tb_sz     = atoi(argv[3]);
    float lat_fr    = (float)atof(argv[4]);
    int   wait_mopt = atoi(argv[5]);

    int   lat_i = (int)floorf(lat_fr);
    float lat_f = lat_fr - (float)lat_i;
    float w0    = 1.0f - lat_f;
    int   L     = lat_i + 3;

    float *phi     = (float *)calloc((size_t)n_step * n_mode, sizeof(float));
    float *noise   = (float *)calloc((size_t)n_step * n_mode, sizeof(float));
    float *og_step = (float *)calloc((size_t)n_step, sizeof(float));
    float *res_log = (float *)calloc((size_t)n_step * n_mode, sizeof(float));
    int    n_sl    = n_step / tb_sz;
    float *g_log   = (float *)calloc((size_t)(n_sl > 0 ? n_sl : 1) * n_mode, sizeof(float));
    float *a_log   = (float *)calloc((size_t)(n_sl > 0 ? n_sl : 1) * n_mode, sizeof(float));
    float *u_hist  = (float *)calloc((size_t)L * n_mode, sizeof(float));
    float *m_final = (float *)calloc((size_t)5 * n_mode, sizeof(float));
    if (!phi || !noise || !og_step || !res_log || !g_log || !a_log || !u_hist || !m_final)
        return 3;

    if (read_bin_f32(argv[6], phi, (size_t)n_step * n_mode) != 0) return 4;
    if (read_bin_f32(argv[7], noise, (size_t)n_step * n_mode) != 0) return 5;
    if (read_bin_f32(argv[8], og_step, (size_t)n_step) != 0) return 6;

    IMAGE im_wfs, im_dm, im_ol, im_mg, im_mm;
    IMAGE im_og, im_oa, im_osnr, im_otau, im_orng;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_modevalWFS", &im_wfs) != 0) return 10;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_modevalDM", &im_dm) != 0) return 11;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_modevalOL", &im_ol) != 0) return 12;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mgain", &im_mg) != 0) return 13;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mmult", &im_mm) != 0) return 14;
    int sem_mopt = -1;
    if (wait_mopt) {
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_gain", &im_og) != 0) return 15;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_mult", &im_oa) != 0) return 16;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_snr", &im_osnr) != 0) return 17;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_taumem", &im_otau) != 0)
            return 18;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_ring", &im_orng) != 0) return 19;
        sem_mopt = ImageStreamIO_getsemwaitindex(&im_og, -1);
        ImageStreamIO_semflush(&im_og, sem_mopt);
    }

    int sem_dm = ImageStreamIO_getsemwaitindex(&im_dm, -1);
    int sem_ol = ImageStreamIO_getsemwaitindex(&im_ol, -1);
    ImageStreamIO_semflush(&im_dm, sem_dm);
    ImageStreamIO_semflush(&im_ol, sem_ol);

    int head   = 0;
    int sl_idx = 0;
    for (int k = 0; k < n_step; k++) {
        int s0 = (head - lat_i + L) % L;
        int s1 = (head - lat_i - 1 + L) % L;
        const float *u0 = &u_hist[(size_t)s0 * n_mode];
        const float *u1 = &u_hist[(size_t)s1 * n_mode];
        float ogk = og_step[k];

        im_wfs.md[0].write = 1;
        for (int m = 0; m < n_mode; m++) {
            float u_eff = w0 * u0[m] + lat_f * u1[m];
            /* True noiseless sky residual: phi + u_eff (mfilt integrates -mg * w) */
            float res_true = phi[(size_t)k * n_mode + m] + u_eff;
            res_log[(size_t)k * n_mode + m] = res_true;
            im_wfs.array.F[m] = ogk * res_true + noise[(size_t)k * n_mode + m];
        }
        im_wfs.md[0].cnt0++;
        im_wfs.md[0].write = 0;
        ImageStreamIO_sempost(&im_wfs, -1);

        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += 5;
        if (ImageStreamIO_semtimedwait(&im_dm, sem_dm, &ts) != 0) return 20;
        if (ImageStreamIO_semtimedwait(&im_ol, sem_ol, &ts) != 0) return 21;

        memcpy(&u_hist[(size_t)head * n_mode], im_dm.array.F, sizeof(float) * (size_t)n_mode);
        head = (head + 1) % L;

        if (((k + 1) % tb_sz) == 0 && sl_idx < n_sl) {
            if (wait_mopt) {
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_sec += 5;
                if (ImageStreamIO_semtimedwait(&im_og, sem_mopt, &ts) != 0) return 22;
            }
            memcpy(&g_log[(size_t)sl_idx * n_mode], im_mg.array.F,
                   sizeof(float) * (size_t)n_mode);
            memcpy(&a_log[(size_t)sl_idx * n_mode], im_mm.array.F,
                   sizeof(float) * (size_t)n_mode);
            sl_idx++;
        }
    }

    if (wait_mopt) {
        memcpy(&m_final[(size_t)0 * n_mode], im_og.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_final[(size_t)1 * n_mode], im_oa.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_final[(size_t)2 * n_mode], im_osnr.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_final[(size_t)3 * n_mode], im_otau.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_final[(size_t)4 * n_mode], im_orng.array.F, sizeof(float) * (size_t)n_mode);
    }

    write_bin_f32(argv[9], res_log, (size_t)n_step * n_mode);
    write_bin_f32(argv[10], g_log, (size_t)sl_idx * n_mode);
    write_bin_f32(argv[11], a_log, (size_t)sl_idx * n_mode);
    write_bin_f32(argv[12], m_final, (size_t)5 * n_mode);
    free(phi); free(noise); free(og_step); free(res_log);
    free(g_log); free(a_log); free(u_hist); free(m_final);
    return 0;
}
"""

MFILT_CLAMP_C = r"""
#include <stdio.h>
#include <time.h>
#include "ImageStreamIO/ImageStreamIO.h"

int main(void) {
    IMAGE im_wfs, im_dm, im_mg, im_mm, im_mgf, im_mmf;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_modevalWFS", &im_wfs) != 0) return 10;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_modevalDM", &im_dm) != 0) return 11;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mgain", &im_mg) != 0) return 12;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mmult", &im_mm) != 0) return 13;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mgainfact", &im_mgf) != 0) return 14;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mmultfact", &im_mmf) != 0) return 15;

    uint32_t n = im_wfs.md[0].size[0];
    int sem_dm = ImageStreamIO_getsemwaitindex(&im_dm, -1);
    ImageStreamIO_semflush(&im_dm, sem_dm);

    im_mgf.md[0].write = 1;
    im_mmf.md[0].write = 1;
    for (uint32_t i = 0; i < n; i++) {
        im_mgf.array.F[i] = 20.0f;
        im_mmf.array.F[i] = 1.5f;
    }
    im_mgf.md[0].cnt0++;
    im_mgf.md[0].write = 0;
    im_mmf.md[0].cnt0++;
    im_mmf.md[0].write = 0;

    im_wfs.md[0].write = 1;
    for (uint32_t i = 0; i < n; i++) im_wfs.array.F[i] = 0.0f;
    im_wfs.md[0].cnt0++;
    im_wfs.md[0].write = 0;
    ImageStreamIO_sempost(&im_wfs, -1);

    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 5;
    if (ImageStreamIO_semtimedwait(&im_dm, sem_dm, &ts) != 0) return 20;

    for (uint32_t i = 0; i < n; i++) {
        if (im_mm.array.F[i] > 1.00001f || im_mm.array.F[i] < 0.0f) return 30;
        if (im_mg.array.F[i] > 2.00001f || im_mg.array.F[i] < 0.0f) return 31;
    }
    return 0;
}
"""


def _run(cmd: list[str], cwd: Path, env: dict[str, str], timeout: int = 30) -> str:
    res = subprocess.run(
        cmd, cwd=cwd, env=env, timeout=timeout, check=True, capture_output=True, text=True
    )
    return res.stdout


def _compile_c(code: str, name: str, work_dir: Path, env: dict[str, str]) -> Path:
    src = work_dir / f"{name}.c"
    exe = work_dir / name
    src.write_text(code, encoding="utf-8")
    inc = Path(env["MILK_INSTALL_ROOT"]) / "include"
    lib = Path(env["MILK_INSTALL_ROOT"]) / "lib"
    cc = shutil.which("gcc") or "cc"
    subprocess.run(
        [
            cc, "-O2", "-Wall", "-Wextra", str(src), "-o", str(exe),
            f"-I{inc}", f"-L{lib}", f"-Wl,-rpath,{lib}",
            "-lImageStreamIO", "-lm", "-lpthread",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return exe


def _create_f32_shm(name: str, n_mode: int, cwd: Path, env: dict[str, str]) -> None:
    zname = f"_z_{name}.fits"
    fits.writeto(cwd / zname, np.zeros((1, n_mode), dtype=np.float32), overwrite=True)
    fpsn = f"ldz_{name}"
    subprocess.run(
        ["milk-fps-rm", "-f", "-q", "--ignore-missing", fpsn],
        cwd=cwd, env=env, check=False, capture_output=True,
    )
    _run(
        ["milk-FITS2shm", "--no-procinfo", "-n", fpsn, "exec", zname, f"@S:{name}"],
        cwd=cwd,
        env=env,
    )
    subprocess.run(
        ["milk-fps-rm", "-f", "-q", "--ignore-missing", fpsn],
        cwd=cwd, env=env, check=False, capture_output=True,
    )


def _parse_fps_info(text: str) -> dict[str, float]:
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    out: dict[str, float] = {}
    for line in clean.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[1].startswith((".", "out.")):
            try:
                out[parts[1].lstrip(".")] = float(parts[3])
            except ValueError:
                pass
    return out


def _make_mixed_regime_signals(
    n_step: int, n_mode: int, fs_hz: float, seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 3-band synthetic modal turbulence + WFS noise:
      - Band A (0..7):   slow Kolmogorov-like AR(2) turbulence (high SNR, strong DC/low-f)
      - Band B (8..23):  band-pass ~65 Hz turbulence (Stage-2-like, near-zero DC)
      - Band C (24..63): pure white WFS measurement noise (zero signal, faint high-order)
    """
    rng = np.random.default_rng(seed)
    phi = np.zeros((n_step, n_mode), dtype=np.float32)
    noise = np.zeros((n_step, n_mode), dtype=np.float32)

    for m in range(8):
        p = 0.996 - 0.0005 * m
        x = np.zeros(n_step, dtype=np.float64)
        exc = rng.standard_normal(n_step) * 0.025
        for k in range(2, n_step):
            x[k] = 1.65 * p * x[k - 1] - 0.65 * p * p * x[k - 2] + exc[k]
        x += 0.35 * (1.0 if (m % 2 == 0) else -1.0)
        phi[:, m] = x.astype(np.float32)
        noise[:, m] = (rng.standard_normal(n_step) * 0.015).astype(np.float32)

    w0 = 2.0 * math.pi * 65.0 / fs_hz
    r_bp = 0.88
    a1 = 2.0 * r_bp * math.cos(w0)
    a2 = -r_bp * r_bp
    for m in range(8, 24):
        x = np.zeros(n_step, dtype=np.float64)
        exc = rng.standard_normal(n_step) * 0.045
        for k in range(2, n_step):
            x[k] = a1 * x[k - 1] + a2 * x[k - 2] + exc[k]
        phi[:, m] = x.astype(np.float32)
        noise[:, m] = (rng.standard_normal(n_step) * 0.025).astype(np.float32)

    for m in range(24, n_mode):
        noise[:, m] = (rng.standard_normal(n_step) * 0.14).astype(np.float32)

    return phi, noise


def _run_lockstep_case(
    work_dir: Path,
    env: dict[str, str],
    exe: Path,
    phi: np.ndarray,
    noise: np.ndarray,
    og_step: np.ndarray,
    lat_fr: float,
    tb_sz: int,
    fs_hz: float,
    enable_modalopt: bool,
    apply_gain: bool = True,
    apply_mult: bool = True,
    loopgain: float = 0.35,
    loopmult: float = 0.98,
    alpha_min: float = 0.85,
    extra_mopt_params: list[str] | None = None,
) -> dict:
    n_step, n_mode = phi.shape
    case_dir = work_dir / ("mopt_on" if enable_modalopt else "mopt_off")
    case_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["milk-fps-runstop", "-q", "modalopt-0", "mfilt-0"],
        cwd=case_dir, env=env, check=False, capture_output=True,
    )
    subprocess.run(
        ["milk-fps-rm", "-f", "-q", "--ignore-missing", "modalopt-0", "mfilt-0"],
        cwd=case_dir, env=env, check=False, capture_output=True,
    )
    subprocess.run(
        ["milk-stream-rm", "-r", "-f", "-q", "--ignore-missing", "^aol0_"],
        cwd=case_dir, env=env, check=False, capture_output=True,
    )

    _create_f32_shm("aol0_modevalWFS", n_mode, case_dir, env)
    _run(["milk-fps-init", "-q", "mfilt-0", "cacao-fpsexec-mfilt"], cwd=case_dir, env=env)
    _run(
        [
            "milk-fps-set", "-q",
            "mfilt-0.AOloopindex=0",
            "mfilt-0.inmval=aol0_modevalWFS",
            "mfilt-0.outmval=aol0_modevalDM",
            "mfilt-0.loopON=ON",
            f"mfilt-0.loopgain={loopgain}",
            f"mfilt-0.loopmult={loopmult}",
            "mfilt-0.looplimit=10.0",
            "mfilt-0.comp.OLmodes=ON",
            "mfilt-0.comp.WFSfact=1.0",
            f"mfilt-0.comp.latencyhardwfr={lat_fr}",
            "mfilt-0.comp.latencysoftwfr=0.0",
            "mfilt-0.comp.tbuff=ON",
            f"mfilt-0.comp.tbuffsize={tb_sz}",
            "mfilt-0.PF.enable=OFF",
            "mfilt-0.procinfo.loopcntMax=-1",
            "mfilt-0.procinfo.triggermode=3",
            "mfilt-0.procinfo.triggersname=aol0_modevalWFS",
        ],
        cwd=case_dir,
        env=env,
    )
    _run(["milk-fps-runstart", "-q", "mfilt-0"], cwd=case_dir, env=env)
    _run(
        ["milk-stream-wait", "-q", "-t", "10", f"aol0_modevalOL_buff:{n_mode}x{tb_sz}x2"],
        cwd=case_dir, env=env,
    )

    if enable_modalopt:
        _run(["milk-fps-init", "-q", "modalopt-0", "cacao-fpsexec-modalopt"], cwd=case_dir, env=env)
        mopt_args = [
            "milk-fps-set", "-q",
            "modalopt-0.AOloopindex=0",
            "modalopt-0.inol=aol0_modevalOL_buff",
            "modalopt-0.inwfs=aol0_modevalWFS_buff",
            f"modalopt-0.fs_hz={fs_hz}",
            f"modalopt-0.latency_fr={lat_fr}",
            f"modalopt-0.alpha_min={alpha_min}",
            "modalopt-0.alpha_max=0.9995",
            "modalopt-0.g_min=0.005",
            "modalopt-0.g_max=0.80",
            "modalopt-0.tau_fast=2.0",
            "modalopt-0.tau_faint=12.0",
            "modalopt-0.radial_pool_on=ON",
            "modalopt-0.ring_enable=ON",
            f"modalopt-0.apply_gain={'ON' if apply_gain else 'OFF'}",
            f"modalopt-0.apply_mult={'ON' if apply_mult else 'OFF'}",
            "modalopt-0.loopgain_ref=0.0",
            "modalopt-0.loopmult_ref=0.0",
            "modalopt-0.procinfo.loopcntMax=-1",
            "modalopt-0.procinfo.triggermode=3",
            "modalopt-0.procinfo.triggersname=aol0_modevalOL_buff",
        ]
        if extra_mopt_params:
            mopt_args.extend(extra_mopt_params)
        _run(mopt_args, cwd=case_dir, env=env)
        _run(["milk-fps-runstart", "-q", "modalopt-0"], cwd=case_dir, env=env)
        _run(
            ["milk-stream-wait", "-q", "-t", "10", f"aol0_mopt_gain:{n_mode}x1"],
            cwd=case_dir, env=env,
        )

    p_phi = case_dir / "phi.bin"
    p_noi = case_dir / "noise.bin"
    p_og = case_dir / "og.bin"
    p_res = case_dir / "res.bin"
    p_g = case_dir / "g.bin"
    p_a = case_dir / "a.bin"
    p_mf = case_dir / "mopt_final.bin"
    phi.astype(np.float32).tofile(p_phi)
    noise.astype(np.float32).tofile(p_noi)
    og_step.astype(np.float32).tofile(p_og)

    subprocess.run(
        [
            str(exe), str(n_mode), str(n_step), str(tb_sz), f"{lat_fr:.4f}",
            "1" if enable_modalopt else "0",
            str(p_phi), str(p_noi), str(p_og), str(p_res), str(p_g), str(p_a), str(p_mf),
        ],
        cwd=case_dir,
        env=env,
        timeout=45,
        check=True,
    )

    out: dict = {
        "res": np.fromfile(p_res, dtype=np.float32).reshape(n_step, n_mode),
        "g_hist": np.fromfile(p_g, dtype=np.float32).reshape(-1, n_mode),
        "a_hist": np.fromfile(p_a, dtype=np.float32).reshape(-1, n_mode),
    }
    if enable_modalopt:
        mf = np.fromfile(p_mf, dtype=np.float32).reshape(5, n_mode)
        out["mopt_gain"] = mf[0]
        out["mopt_mult"] = mf[1]
        out["mopt_snr"] = mf[2]
        out["mopt_tau"] = mf[3]
        out["mopt_ring"] = mf[4]
        info = _parse_fps_info(_run(["milk-fps-info", "modalopt-0"], cwd=case_dir, env=env))
        out["n_updates"] = info.get("out.n_updates", 0.0)
        out["applied_cnt"] = info.get("out.applied_cnt", 0.0)
        out["chg_cnt"] = info.get("out.chg_cnt", 0.0)
        out["ring_cnt"] = info.get("out.ring_cnt", 0.0)
        out["solve_ms"] = info.get("out.solve_ms", 0.0)

    subprocess.run(
        ["milk-fps-runstop", "-q", "modalopt-0", "mfilt-0"],
        cwd=case_dir, env=env, check=False, capture_output=True,
    )
    return out


def test_modalopt_live_joint_gain_leak_and_faint_memory(shm_sandbox) -> None:
    """Test 1: Live mfilt + modalopt joint (g, alpha) across slow, band-pass, and faint."""
    _, work_dir, env = shm_sandbox
    exe = _compile_c(MOPT_LOCKSTEP_C, "mopt_lockstep", work_dir, env)

    n_mode = 64
    tb_sz = 256
    n_step = 4096
    fs_hz = 1000.0
    lat_fr = 2.45
    phi, noise = _make_mixed_regime_signals(n_step, n_mode, fs_hz, seed=11)
    og_step = np.ones(n_step, dtype=np.float32)

    base = _run_lockstep_case(
        work_dir, env, exe, phi, noise, og_step, lat_fr, tb_sz, fs_hz,
        enable_modalopt=False, loopgain=0.35, loopmult=0.98,
    )
    opt = _run_lockstep_case(
        work_dir, env, exe, phi, noise, og_step, lat_fr, tb_sz, fs_hz,
        enable_modalopt=True, apply_gain=True, apply_mult=True,
        loopgain=0.35, loopmult=0.98, alpha_min=0.85,
    )

    assert opt["n_updates"] == n_step // tb_sz
    assert opt["applied_cnt"] == opt["n_updates"]
    assert opt["solve_ms"] < 25.0

    sl = slice(n_step // 2, n_step)
    rms_base = float(np.sqrt(np.mean(np.sum(base["res"][sl] ** 2, axis=1))))
    rms_opt = float(np.sqrt(np.mean(np.sum(opt["res"][sl] ** 2, axis=1))))
    assert rms_opt < 0.72 * rms_base, (
        f"Expected >28% WFE reduction: base={rms_base:.4f}, opt={rms_opt:.4f}"
    )

    g_live = opt["g_hist"][-1]
    a_live = opt["a_hist"][-1]
    print(
        f"\n[Test 1] rms base={rms_base:.4f} -> opt={rms_opt:.4f} "
        f"({100*(1 - rms_opt/rms_base):.1f}% drop) solve={opt['solve_ms']:.2f}ms"
    )
    print(
        f"  BandA g={np.median(g_live[:8]):.3f} a={np.median(a_live[:8]):.4f} "
        f"tau={np.median(opt['mopt_tau'][:8]):.1f}s | "
        f"BandB g={np.median(g_live[8:24]):.3f} a={np.median(a_live[8:24]):.4f} | "
        f"BandC g={np.median(g_live[24:]):.4f} tau={np.median(opt['mopt_tau'][24:]):.1f}s"
    )
    # g_hist[-1] reflects slice N-2 applied on mfilt (1 slice behind mopt_gain on last frame)
    assert np.median(np.abs(g_live - opt["mopt_gain"])) < 0.02
    assert np.median(np.abs(a_live - opt["mopt_mult"])) < 0.01

    assert float(np.median(g_live[:8])) > 0.25
    assert float(np.median(a_live[:8])) > 0.99
    assert float(np.median(g_live[8:24])) > 0.20
    assert float(np.median(a_live[8:24])) < float(np.median(a_live[:8])) - 0.02
    assert float(np.median(g_live[24:])) < 0.05

    tau_a = float(np.median(opt["mopt_tau"][:8]))
    tau_c = float(np.median(opt["mopt_tau"][24:]))
    assert tau_c > 1.8 * tau_a, f"Expected faint Band-C tau ({tau_c:.2f}s) >> Band-A ({tau_a:.2f}s)"


def test_modalopt_flux_drop_and_ringing_guard(shm_sandbox) -> None:
    """Test 2: Dual change detector on flux drop and lag-d ringing guard on 2.2x OG jump."""
    _, work_dir, env = shm_sandbox
    exe = _compile_c(MOPT_LOCKSTEP_C, "mopt_lockstep", work_dir, env)

    n_mode = 48
    tb_sz = 256
    n_step = 4096
    fs_hz = 1000.0
    lat_fr = 2.40
    rng = np.random.default_rng(29)

    phi = np.zeros((n_step, n_mode), dtype=np.float32)
    noise = np.zeros((n_step, n_mode), dtype=np.float32)
    for m in range(n_mode):
        p = 0.985
        amp = 0.04 if m < 12 else 0.015
        x = np.zeros(n_step, dtype=np.float64)
        exc = rng.standard_normal(n_step) * amp
        for k in range(1, n_step):
            x[k] = p * x[k - 1] + exc[k]
        phi[:, m] = x.astype(np.float32)
        n_amp = 0.015
        noise[:2048, m] = (rng.standard_normal(2048) * n_amp).astype(np.float32)
        noise[2048:, m] = (rng.standard_normal(n_step - 2048) * (10.0 * n_amp)).astype(np.float32)
    og_ones = np.ones(n_step, dtype=np.float32)

    res_flux = _run_lockstep_case(
        work_dir / "flux", env, exe, phi, noise, og_ones, lat_fr, tb_sz, fs_hz,
        enable_modalopt=True, apply_gain=True, apply_mult=True,
        loopgain=1.0, loopmult=1.0, alpha_min=0.90,
    )
    assert res_flux["chg_cnt"] >= 1, "Dual change detector must trigger on sudden 10x noise surge"
    g_pre = float(np.median(res_flux["g_hist"][6, 16:]))
    g_post = float(np.median(res_flux["g_hist"][11, 16:]))
    print(f"\n[Test 2a] flux drop chg={res_flux['chg_cnt']:.0f} g_hi: {g_pre:.3f} -> {g_post:.3f}")
    assert g_post < 0.60 * g_pre, f"Expected fast gain drop: {g_pre:.3f} -> {g_post:.3f}"

    noise_lo = (rng.standard_normal((n_step, n_mode)) * 0.015).astype(np.float32)
    og_jump = np.ones(n_step, dtype=np.float32)
    og_jump[1536:] = 2.20
    res_ring = _run_lockstep_case(
        work_dir / "ring", env, exe, phi, noise_lo, og_jump, lat_fr, tb_sz, fs_hz,
        enable_modalopt=True, apply_gain=True, apply_mult=True,
        loopgain=1.0, loopmult=1.0, alpha_min=0.92,
    )
    assert res_ring["ring_cnt"] > 0, "Ringing guard must trigger on unmodeled 2.2x OG jump"
    assert float(np.min(res_ring["mopt_ring"])) < 0.85
    rms_post = float(np.sqrt(np.mean(res_ring["res"][2560:] ** 2)))
    print(f"[Test 2b] 2.2x OG jump ring_cnt={res_ring['ring_cnt']:.0f} rms_post={rms_post:.4f}")
    assert math.isfinite(rms_post) and rms_post < 1.5, f"Loop blew up after OG jump: {rms_post}"


def test_modalfilter_mmult_mgain_safety_clamp(shm_sandbox) -> None:
    """Test 2c: Verify modalfilter.c clamps mmult <= 1.0 and mgain <= 2.0 on extreme factors."""
    _, work_dir, env = shm_sandbox
    exe_clamp = _compile_c(MFILT_CLAMP_C, "mfilt_clamp", work_dir, env)
    clamp_dir = work_dir / "clamp"
    clamp_dir.mkdir(parents=True, exist_ok=True)
    _create_f32_shm("aol0_modevalWFS", 16, clamp_dir, env)
    _run(["milk-fps-init", "-q", "mfilt-0", "cacao-fpsexec-mfilt"], cwd=clamp_dir, env=env)
    _run(
        [
            "milk-fps-set", "-q",
            "mfilt-0.AOloopindex=0",
            "mfilt-0.inmval=aol0_modevalWFS",
            "mfilt-0.outmval=aol0_modevalDM",
            "mfilt-0.loopON=ON",
            "mfilt-0.loopgain=0.35",
            "mfilt-0.loopmult=0.98",
            "mfilt-0.procinfo.loopcntMax=-1",
            "mfilt-0.procinfo.triggermode=3",
            "mfilt-0.procinfo.triggersname=aol0_modevalWFS",
        ],
        cwd=clamp_dir, env=env,
    )
    _run(["milk-fps-runstart", "-q", "mfilt-0"], cwd=clamp_dir, env=env)
    _run(["milk-stream-wait", "-q", "-t", "10", "aol0_mmultfact:16x1"], cwd=clamp_dir, env=env)
    subprocess.run([str(exe_clamp)], cwd=clamp_dir, env=env, timeout=15, check=True)
    subprocess.run(
        ["milk-fps-runstop", "-q", "mfilt-0"],
        cwd=clamp_dir, env=env, check=False, capture_output=True,
    )


def test_modalopt_real_cacaosim_telemetry_replay(shm_sandbox) -> None:
    """Test 3: Replay real cacaosim Stage-1 & Stage-2 PSOL through compiled mfilt + modalopt."""
    cand_dirs = [
        REPO_ROOT / "_work" / "ao3k_scexao_2stage_fourier_rnull" / "telemetry",
        REPO_ROOT / "_work" / "ao3k_scexao_tlm20s_ar16" / "telemetry",
    ]
    tlm_dir = None
    for cand in cand_dirs:
        if list(cand.glob("aol1_modevalOL_*.fits")) and list(cand.glob("aol2_modevalOL_*.fits")):
            tlm_dir = cand
            break
    if tlm_dir is None:
        pytest.skip("Logged ao3k_scexao telemetry not present in _work")

    ol1_files = sorted(tlm_dir.glob("aol1_modevalOL_*.fits"))
    ol2_files = sorted(tlm_dir.glob("aol2_modevalOL_*.fits"))
    _, work_dir, env = shm_sandbox
    exe = _compile_c(MOPT_LOCKSTEP_C, "mopt_lockstep", work_dir, env)

    for stage, files, fs_hz, lat_fr, alpha_min in [
        (1, ol1_files, 1000.0, 2.68, 0.85),
        (2, ol2_files, 2000.0, 2.82, 0.85),
    ]:
        chunks = [fits.getdata(f).astype(np.float32) for f in files[:3]]
        arr = np.vstack([c[:, 0, :] if c.ndim == 3 else c for c in chunks])
        n_mode = min(128, arr.shape[1])
        n_step = min(6144, arr.shape[0] - 500)
        n_step = (n_step // 512) * 512
        phi = arr[500 : 500 + n_step, :n_mode].copy()
        zeros = np.zeros_like(phi)
        og_ones = np.ones(n_step, dtype=np.float32)

        sub_dir = work_dir / f"real_stg{stage}"
        base = _run_lockstep_case(
            sub_dir, env, exe, phi, zeros, og_ones, lat_fr, 512, fs_hz,
            enable_modalopt=False, loopgain=0.35, loopmult=0.98,
        )
        opt = _run_lockstep_case(
            sub_dir, env, exe, phi, zeros, og_ones, lat_fr, 512, fs_hz,
            enable_modalopt=True, apply_gain=True, apply_mult=True,
            loopgain=0.35, loopmult=0.98, alpha_min=alpha_min,
        )

        sl = slice(n_step // 2, n_step)
        rms_base = float(np.sqrt(np.mean(np.sum(base["res"][sl] ** 2, axis=1))))
        rms_opt = float(np.sqrt(np.mean(np.sum(opt["res"][sl] ** 2, axis=1))))
        print(
            f"\n[Test 3 Stg{stage}] rms base={rms_base:.4f} -> opt={rms_opt:.4f} "
            f"a_lo={np.median(opt['a_hist'][-1, :10]):.4f} "
            f"a_mid={np.median(opt['a_hist'][-1, 20:100]):.4f} solve={opt['solve_ms']:.2f}ms"
        )
        assert rms_opt < rms_base, (
            f"Stage {stage}: modalopt ({rms_opt:.4f}) did not beat baseline ({rms_base:.4f})"
        )
        if stage == 1:
            assert float(np.median(opt["a_hist"][-1, :10])) > 0.980
        else:
            assert float(np.median(opt["a_hist"][-1, 20:100])) < 0.96


MOPT_PF_LOCKSTEP_C = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ImageStreamIO/ImageStreamIO.h"

static int read_bin_f32(const char *path, float *buf, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t got = fread(buf, sizeof(float), n, f);
    fclose(f);
    return (got == n) ? 0 : -1;
}

static int write_bin_f32(const char *path, const float *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t put = fwrite(buf, sizeof(float), n, f);
    fclose(f);
    return (put == n) ? 0 : -1;
}

/*
 * Lock-step closed-loop driver for mfilt (PF.mode=0 or 1) + predictor stream + modalopt.
 *
 * Usage:
 *   mopt_pf_lockstep <n_mode> <n_step> <tb_sz> <lat_fr> <use_pf> <wait_mopt> <mix_sched>
 *                    <phi.bin> <noise.bin> <pf_pred.bin> <pf_stat.bin> <mix_step.bin>
 *                    <res_out.bin> <dm_out.bin> <g_snap.bin> <a_snap.bin> <mu_snap.bin>
 *                    <mopt_final.bin>
 */
int main(int argc, char **argv) {
    if (argc < 19) return 2;
    int   n_mode    = atoi(argv[1]);
    int   n_step    = atoi(argv[2]);
    int   tb_sz     = atoi(argv[3]);
    float lat_fr    = (float)atof(argv[4]);
    int   use_pf    = atoi(argv[5]);
    int   wait_mopt = atoi(argv[6]);
    int   mix_sched = atoi(argv[7]);

    int   lat_i = (int)floorf(lat_fr);
    float lat_f = lat_fr - (float)lat_i;
    float w0    = 1.0f - lat_f;
    int   L     = lat_i + 3;
    int   n_sl  = n_step / tb_sz;

    size_t nm_sz  = (size_t)n_step * n_mode;
    size_t sl_sz  = (size_t)(n_sl > 0 ? n_sl : 1) * n_mode;
    float *phi    = (float *)calloc(nm_sz, sizeof(float));
    float *noise  = (float *)calloc(nm_sz, sizeof(float));
    float *pf_p   = (float *)calloc(nm_sz, sizeof(float));
    float *pf_st  = (float *)calloc(nm_sz, sizeof(float));
    float *mix_s  = (float *)calloc((size_t)n_step, sizeof(float));
    float *res_o  = (float *)calloc(nm_sz, sizeof(float));
    float *dm_o   = (float *)calloc(nm_sz, sizeof(float));
    float *g_log  = (float *)calloc(sl_sz, sizeof(float));
    float *a_log  = (float *)calloc(sl_sz, sizeof(float));
    float *mu_log = (float *)calloc(sl_sz, sizeof(float));
    float *u_hist = (float *)calloc((size_t)L * n_mode, sizeof(float));
    float *m_fin  = (float *)calloc((size_t)9 * n_mode, sizeof(float));
    if (!phi || !noise || !pf_p || !pf_st || !mix_s || !res_o || !dm_o || !g_log || !a_log ||
        !mu_log || !u_hist || !m_fin) return 3;

    if (read_bin_f32(argv[8], phi, nm_sz) != 0) return 4;
    if (read_bin_f32(argv[9], noise, nm_sz) != 0) return 5;
    if (read_bin_f32(argv[10], pf_p, nm_sz) != 0) return 6;
    if (read_bin_f32(argv[11], pf_st, nm_sz) != 0) return 7;
    if (read_bin_f32(argv[12], mix_s, (size_t)n_step) != 0) return 8;

    IMAGE im_wfs, im_dm, im_ol, im_mg, im_mm, im_mpf, im_mpff, im_pf, im_stat;
    IMAGE im_og, im_oa, im_omu, im_osnr, im_otau, im_orng, im_ogeff, im_obw, im_odc;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_modevalWFS", &im_wfs) != 0) return 10;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_modevalDM", &im_dm) != 0) return 11;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_modevalOL", &im_ol) != 0) return 12;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mgain", &im_mg) != 0) return 13;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mmult", &im_mm) != 0) return 14;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mPFmix", &im_mpf) != 0) return 15;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mPFmixfact", &im_mpff) != 0) return 16;
    if (use_pf) {
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_modevalPF", &im_pf) != 0) return 17;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_outPFstat", &im_stat) != 0) return 18;
    }

    int sem_mopt = -1;
    if (wait_mopt) {
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_gain", &im_og) != 0) return 19;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_mult", &im_oa) != 0) return 20;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_pfmix", &im_omu) != 0) return 21;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_snr", &im_osnr) != 0) return 22;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_taumem", &im_otau) != 0)
            return 23;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_ring", &im_orng) != 0) return 24;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_geff", &im_ogeff) != 0)
            return 25;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_bw", &im_obw) != 0) return 26;
        if (ImageStreamIO_read_sharedmem_image_toIMAGE("aol0_mopt_dcuncorr", &im_odc) != 0)
            return 27;
        sem_mopt = ImageStreamIO_getsemwaitindex(&im_og, -1);
        ImageStreamIO_semflush(&im_og, sem_mopt);
    }

    int sem_dm = ImageStreamIO_getsemwaitindex(&im_dm, -1);
    int sem_ol = ImageStreamIO_getsemwaitindex(&im_ol, -1);
    ImageStreamIO_semflush(&im_dm, sem_dm);
    ImageStreamIO_semflush(&im_ol, sem_ol);

    int head   = 0;
    int sl_idx = 0;
    for (int k = 0; k < n_step; k++) {
        if (mix_sched) {
            im_mpff.md[0].write = 1;
            for (int m = 0; m < n_mode; m++) im_mpff.array.F[m] = mix_s[k];
            im_mpff.md[0].cnt0++;
            im_mpff.md[0].write = 0;
        }
        int s0 = (head - lat_i + L) % L;
        int s1 = (head - lat_i - 1 + L) % L;
        const float *u0 = &u_hist[(size_t)s0 * n_mode];
        const float *u1 = &u_hist[(size_t)s1 * n_mode];

        im_wfs.md[0].write = 1;
        for (int m = 0; m < n_mode; m++) {
            float u_eff = w0 * u0[m] + lat_f * u1[m];
            float res_true = phi[(size_t)k * n_mode + m] + u_eff;
            res_o[(size_t)k * n_mode + m] = res_true;
            im_wfs.array.F[m] = res_true + noise[(size_t)k * n_mode + m];
        }
        im_wfs.md[0].cnt0++;
        im_wfs.md[0].write = 0;
        ImageStreamIO_sempost(&im_wfs, -1);

        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += 5;
        if (ImageStreamIO_semtimedwait(&im_ol, sem_ol, &ts) != 0) return 30;

        if (use_pf) {
            im_stat.md[0].write = 1;
            memcpy(im_stat.array.F, &pf_st[(size_t)k * n_mode], sizeof(float) * (size_t)n_mode);
            im_stat.md[0].cnt0++;
            im_stat.md[0].write = 0;

            im_pf.md[0].write = 1;
            memcpy(im_pf.array.F, &pf_p[(size_t)k * n_mode], sizeof(float) * (size_t)n_mode);
            im_pf.md[0].cnt0++;
            im_pf.md[0].write = 0;
            ImageStreamIO_sempost(&im_pf, -1);
        }

        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += 5;
        if (ImageStreamIO_semtimedwait(&im_dm, sem_dm, &ts) != 0) return 31;

        memcpy(&u_hist[(size_t)head * n_mode], im_dm.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&dm_o[(size_t)k * n_mode], im_dm.array.F, sizeof(float) * (size_t)n_mode);
        head = (head + 1) % L;

        if (((k + 1) % tb_sz) == 0 && sl_idx < n_sl) {
            if (wait_mopt) {
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_sec += 5;
                if (ImageStreamIO_semtimedwait(&im_og, sem_mopt, &ts) != 0) return 32;
            }
            memcpy(&g_log[(size_t)sl_idx * n_mode], im_mg.array.F, sizeof(float) * (size_t)n_mode);
            memcpy(&a_log[(size_t)sl_idx * n_mode], im_mm.array.F, sizeof(float) * (size_t)n_mode);
            memcpy(&mu_log[(size_t)sl_idx * n_mode], im_mpf.array.F,
                   sizeof(float) * (size_t)n_mode);
            sl_idx++;
        }
    }

    if (wait_mopt) {
        memcpy(&m_fin[(size_t)0 * n_mode], im_og.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_fin[(size_t)1 * n_mode], im_oa.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_fin[(size_t)2 * n_mode], im_omu.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_fin[(size_t)3 * n_mode], im_osnr.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_fin[(size_t)4 * n_mode], im_otau.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_fin[(size_t)5 * n_mode], im_orng.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_fin[(size_t)6 * n_mode], im_ogeff.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_fin[(size_t)7 * n_mode], im_obw.array.F, sizeof(float) * (size_t)n_mode);
        memcpy(&m_fin[(size_t)8 * n_mode], im_odc.array.F, sizeof(float) * (size_t)n_mode);
    }

    write_bin_f32(argv[13], res_o, nm_sz);
    write_bin_f32(argv[14], dm_o, nm_sz);
    write_bin_f32(argv[15], g_log, (size_t)sl_idx * n_mode);
    write_bin_f32(argv[16], a_log, (size_t)sl_idx * n_mode);
    write_bin_f32(argv[17], mu_log, (size_t)sl_idx * n_mode);
    write_bin_f32(argv[18], m_fin, (size_t)9 * n_mode);
    free(phi); free(noise); free(pf_p); free(pf_st); free(mix_s);
    free(res_o); free(dm_o); free(g_log); free(a_log); free(mu_log);
    free(u_hist); free(m_fin);
    return 0;
}
"""


def _run_pf_lockstep_case(
    case_dir: Path,
    env: dict[str, str],
    exe: Path,
    phi: np.ndarray,
    noise: np.ndarray,
    pf_pred: np.ndarray,
    pf_stat: np.ndarray,
    mix_step: np.ndarray,
    lat_fr: float,
    tb_sz: int,
    fs_hz: float,
    pf_enable: bool,
    pf_mode: int,
    pf_mixcoeff: float,
    enable_modalopt: bool,
    mix_sched: bool = False,
    loopgain: float = 0.25,
    loopmult: float = 0.985,
    alpha_min: float = 0.85,
    alpha_max: float = 0.9995,
    dc_uncorr_max: float = 0.0,
    rv_gdc_scale: float = 60.0,
    apply_pfmix: bool = True,
    recvar: np.ndarray | None = None,
    recgain: np.ndarray | None = None,
    limfrac: np.ndarray | None = None,
    pfmat: np.ndarray | None = None,
    pf_order: int = 8,
    pf_blocksize: int = 16,
) -> dict:
    n_step, n_mode = phi.shape
    case_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["milk-fps-runstop", "-q", "modalopt-0", "mfilt-0"],
        cwd=case_dir, env=env, check=False, capture_output=True,
    )
    subprocess.run(
        ["milk-fps-rm", "-f", "-q", "--ignore-missing", "modalopt-0", "mfilt-0"],
        cwd=case_dir, env=env, check=False, capture_output=True,
    )
    subprocess.run(
        ["milk-stream-rm", "-r", "-f", "-q", "--ignore-missing", "^aol0_"],
        cwd=case_dir, env=env, check=False, capture_output=True,
    )

    _create_f32_shm("aol0_modevalWFS", n_mode, case_dir, env)
    if pf_enable:
        _create_f32_shm("aol0_modevalPF", n_mode, case_dir, env)
        _create_f32_shm("aol0_outPFstat", n_mode, case_dir, env)
    for arr, sname, fname, tag in (
        (recvar, "aol0_wfsRecVar", "_rv.fits", "ldrv"),
        (recgain, "aol0_wfsRecGain", "_rg.fits", "ldrg"),
        (limfrac, "aol0_test_limfrac", "_lf.fits", "ldlf"),
    ):
        if arr is not None:
            fp = case_dir / fname
            fits.writeto(fp, arr.astype(np.float32).reshape(1, n_mode), overwrite=True)
            _run(
                ["milk-FITS2shm", "--no-procinfo", "-n", tag, "exec", str(fp), f"@S:{sname}"],
                cwd=case_dir, env=env,
            )
            _run(
                ["milk-shmimpoke", "--no-procinfo", "-n", f"pk{tag}", "exec", f"@S:{sname}"],
                cwd=case_dir, env=env,
            )
    if pfmat is not None:
        pfm_fits = case_dir / "_pfm.fits"
        fits.writeto(pfm_fits, pfmat.astype(np.float32), overwrite=True)
        _run(
            ["milk-FITS2shm", "--no-procinfo", "-n", "ldpfm", "exec", str(pfm_fits),
             "@S:aol0_eofPFmat"],
            cwd=case_dir, env=env,
        )

    _run(["milk-fps-init", "-q", "mfilt-0", "cacao-fpsexec-mfilt"], cwd=case_dir, env=env)
    _run(
        [
            "milk-fps-set", "-q",
            "mfilt-0.AOloopindex=0",
            "mfilt-0.inmval=aol0_modevalWFS",
            "mfilt-0.outmval=aol0_modevalDM",
            "mfilt-0.loopON=ON",
            f"mfilt-0.loopgain={loopgain}",
            f"mfilt-0.loopmult={loopmult}",
            "mfilt-0.looplimit=10.0",
            "mfilt-0.comp.OLmodes=ON",
            "mfilt-0.comp.WFSfact=1.0",
            f"mfilt-0.comp.latencyhardwfr={lat_fr}",
            "mfilt-0.comp.latencysoftwfr=0.0",
            "mfilt-0.comp.tbuff=ON",
            f"mfilt-0.comp.tbuffsize={tb_sz}",
            f"mfilt-0.PF.enable={'ON' if pf_enable else 'OFF'}",
            f"mfilt-0.PF.mode={pf_mode}",
            f"mfilt-0.PF.mixcoeff={pf_mixcoeff}",
            "mfilt-0.PF.leak=0.0",
            "mfilt-0.PF.maxwaitus=200000",
            "mfilt-0.procinfo.loopcntMax=-1",
            "mfilt-0.procinfo.triggermode=3",
            "mfilt-0.procinfo.triggersname=aol0_modevalWFS",
        ],
        cwd=case_dir, env=env,
    )
    _run(["milk-fps-runstart", "-q", "mfilt-0"], cwd=case_dir, env=env)
    _run(
        [
            "milk-stream-wait", "-q", "-t", "10",
            f"aol0_modevalOL_buff:{n_mode}x{tb_sz}x2",
            f"aol0_modevalPFres_buff:{n_mode}x{tb_sz}x2",
        ],
        cwd=case_dir, env=env,
    )

    if enable_modalopt:
        _run(["milk-fps-init", "-q", "modalopt-0", "cacao-fpsexec-modalopt"], cwd=case_dir, env=env)
        mopt_args = [
            "milk-fps-set", "-q",
            "modalopt-0.AOloopindex=0",
            "modalopt-0.inol=aol0_modevalOL_buff",
            "modalopt-0.inwfs=aol0_modevalWFS_buff",
            "modalopt-0.inpfres=aol0_modevalPFres_buff",
            f"modalopt-0.inpfstat={'aol0_outPFstat' if pf_enable else 'none'}",
            f"modalopt-0.inpfmat={'aol0_eofPFmat' if pfmat is not None else 'none'}",
            f"modalopt-0.inrecvar={'aol0_wfsRecVar' if recvar is not None else 'none'}",
            f"modalopt-0.inrecgain={'aol0_wfsRecGain' if recgain is not None else 'none'}",
            f"modalopt-0.inlimfrac={'aol0_test_limfrac' if limfrac is not None else 'none'}",
            f"modalopt-0.fs_hz={fs_hz}",
            f"modalopt-0.latency_fr={lat_fr}",
            f"modalopt-0.alpha_min={alpha_min}",
            f"modalopt-0.alpha_max={alpha_max}",
            f"modalopt-0.dc_uncorr_max={dc_uncorr_max}",
            f"modalopt-0.rv_gdc_scale={rv_gdc_scale}",
            "modalopt-0.g_min=0.005",
            "modalopt-0.g_max=0.80",
            f"modalopt-0.pf_mode={pf_mode}",
            f"modalopt-0.pf_order={pf_order}",
            f"modalopt-0.pf_blocksize={pf_blocksize}",
            "modalopt-0.pf_mix_max=0.98",
            "modalopt-0.tau_fast=2.0",
            "modalopt-0.tau_faint=12.0",
            "modalopt-0.radial_pool_on=ON",
            "modalopt-0.ring_enable=ON",
            "modalopt-0.apply_gain=ON",
            "modalopt-0.apply_mult=ON",
            f"modalopt-0.apply_pfmix={'ON' if apply_pfmix else 'OFF'}",
            "modalopt-0.loopgain_ref=0.0",
            "modalopt-0.loopmult_ref=0.0",
            f"modalopt-0.pfmix_ref={pf_mixcoeff}",
            "modalopt-0.procinfo.loopcntMax=-1",
            "modalopt-0.procinfo.triggermode=3",
            "modalopt-0.procinfo.triggersname=aol0_modevalOL_buff",
        ]
        _run(mopt_args, cwd=case_dir, env=env)
        _run(["milk-fps-runstart", "-q", "modalopt-0"], cwd=case_dir, env=env)
        _run(
            [
                "milk-stream-wait", "-q", "-t", "10",
                f"aol0_mopt_pfmix:{n_mode}x1",
                f"aol0_mopt_geff:{n_mode}x1",
                f"aol0_mopt_bw:{n_mode}x1",
                f"aol0_mopt_dcuncorr:{n_mode}x1",
            ],
            cwd=case_dir, env=env,
        )

    p_phi = case_dir / "phi.bin"
    p_noi = case_dir / "noise.bin"
    p_pfp = case_dir / "pf_pred.bin"
    p_pfs = case_dir / "pf_stat.bin"
    p_mxs = case_dir / "mix_step.bin"
    p_res = case_dir / "res.bin"
    p_dm = case_dir / "dm.bin"
    p_g = case_dir / "g.bin"
    p_a = case_dir / "a.bin"
    p_mu = case_dir / "mu.bin"
    p_mf = case_dir / "mopt_final.bin"
    phi.astype(np.float32).tofile(p_phi)
    noise.astype(np.float32).tofile(p_noi)
    pf_pred.astype(np.float32).tofile(p_pfp)
    pf_stat.astype(np.float32).tofile(p_pfs)
    mix_step.astype(np.float32).tofile(p_mxs)

    subprocess.run(
        [
            str(exe), str(n_mode), str(n_step), str(tb_sz), f"{lat_fr:.4f}",
            "1" if pf_enable else "0",
            "1" if enable_modalopt else "0",
            "1" if mix_sched else "0",
            str(p_phi), str(p_noi), str(p_pfp), str(p_pfs), str(p_mxs),
            str(p_res), str(p_dm), str(p_g), str(p_a), str(p_mu), str(p_mf),
        ],
        cwd=case_dir, env=env, timeout=45, check=True,
    )

    out: dict = {
        "res": np.fromfile(p_res, dtype=np.float32).reshape(n_step, n_mode),
        "dm": np.fromfile(p_dm, dtype=np.float32).reshape(n_step, n_mode),
        "g_hist": np.fromfile(p_g, dtype=np.float32).reshape(-1, n_mode),
        "a_hist": np.fromfile(p_a, dtype=np.float32).reshape(-1, n_mode),
        "mu_hist": np.fromfile(p_mu, dtype=np.float32).reshape(-1, n_mode),
    }
    if enable_modalopt:
        mf = np.fromfile(p_mf, dtype=np.float32).reshape(9, n_mode)
        out["mopt_gain"] = mf[0]
        out["mopt_mult"] = mf[1]
        out["mopt_pfmix"] = mf[2]
        out["mopt_snr"] = mf[3]
        out["mopt_tau"] = mf[4]
        out["mopt_ring"] = mf[5]
        out["mopt_geff"] = mf[6]
        out["mopt_bw"] = mf[7]
        out["mopt_dcuncorr"] = mf[8]
        info = _parse_fps_info(_run(["milk-fps-info", "modalopt-0"], cwd=case_dir, env=env))
        out["n_updates"] = info.get("out.n_updates", 0.0)
        out["mu_med"] = info.get("out.mu_med", 0.0)
        out["geff_med"] = info.get("out.geff_med", 0.0)
        out["bw_med_hz"] = info.get("out.bw_med_hz", 0.0)
        out["dc_uncorr_med"] = info.get("out.dc_uncorr_med", 0.0)
        out["dc_viol_cnt"] = info.get("out.dc_viol_cnt", 0.0)
        out["ring_cnt"] = info.get("out.ring_cnt", 0.0)
        out["solve_ms"] = info.get("out.solve_ms", 0.0)

    subprocess.run(
        ["milk-fps-runstop", "-q", "modalopt-0", "mfilt-0"],
        cwd=case_dir, env=env, check=False, capture_output=True,
    )
    return out


def test_modalfilter_parallel_pf_bumpless_and_dc_droop(shm_sandbox) -> None:
    """Test 4: Verify PF.mode=1 parallel bumpless transfer & >5x lower DC droop vs convex."""
    _, work_dir, env = shm_sandbox
    exe = _compile_c(MOPT_PF_LOCKSTEP_C, "mopt_pf_lockstep", work_dir, env)

    n_mode = 16
    tb_sz = 128
    n_step = 512
    lat_fr = 2.0
    phi = np.ones((n_step, n_mode), dtype=np.float32)
    noise = np.zeros((n_step, n_mode), dtype=np.float32)
    # Predictor with F(1) = 0.78 DC droop (typical Stage-2 EOF static attenuation)
    pf_pred = 0.78 * phi
    pf_stat = np.ones((n_step, n_mode), dtype=np.float32)

    # 1. Steady-state DC droop: PF.mode=1 vs PF.mode=0 at mu=0.90, g=0.15, alpha=0.985
    mix_const = np.full(n_step, 0.90, dtype=np.float32)
    cvx = _run_pf_lockstep_case(
        work_dir / "dc_cvx", env, exe, phi, noise, pf_pred, pf_stat, mix_const,
        lat_fr=lat_fr, tb_sz=tb_sz, fs_hz=1000.0, pf_enable=True, pf_mode=0,
        pf_mixcoeff=1.0, enable_modalopt=False, mix_sched=True,
        loopgain=0.15, loopmult=0.985,
    )
    par = _run_pf_lockstep_case(
        work_dir / "dc_par", env, exe, phi, noise, pf_pred, pf_stat, mix_const,
        lat_fr=lat_fr, tb_sz=tb_sz, fs_hz=1000.0, pf_enable=True, pf_mode=1,
        pf_mixcoeff=1.0, enable_modalopt=False, mix_sched=True,
        loopgain=0.15, loopmult=0.985,
    )
    dc_err_cvx = float(np.mean(np.abs(cvx["res"][-64:])))
    dc_err_par = float(np.mean(np.abs(par["res"][-64:])))
    print(
        f"\n[Test 4a] DC droop residual (F(1)=0.78): "
        f"convex={dc_err_cvx:.4f}, parallel={dc_err_par:.4f}"
    )
    assert dc_err_cvx > 0.15, f"Expected convex DC droop > 0.15, got {dc_err_cvx:.4f}"
    assert dc_err_par < 0.03, f"Expected parallel DC droop < 0.03, got {dc_err_par:.4f}"
    assert dc_err_par < 0.20 * dc_err_cvx

    # 2. Bumpless transfer: jump mixf 0.0 -> 0.90 at k=256 and 0.90 -> 0.20 at k=384
    mix_jmp = np.zeros(n_step, dtype=np.float32)
    mix_jmp[256:384] = 0.90
    mix_jmp[384:] = 0.20
    bump = _run_pf_lockstep_case(
        work_dir / "dc_bump", env, exe, phi, noise, pf_pred, pf_stat, mix_jmp,
        lat_fr=lat_fr, tb_sz=tb_sz, fs_hz=1000.0, pf_enable=True, pf_mode=1,
        pf_mixcoeff=1.0, enable_modalopt=False, mix_sched=True,
        loopgain=0.15, loopmult=0.995,
    )
    jmp1 = float(np.max(np.abs(bump["dm"][256] - bump["dm"][255])))
    jmp2 = float(np.max(np.abs(bump["dm"][384] - bump["dm"][383])))
    print(f"[Test 4b] Bumpless mixf jumps: |du(0->0.9)|={jmp1:.6f}, |du(0.9->0.2)|={jmp2:.6f}")
    assert jmp1 < 0.015, f"Non-bumpless jump on 0->0.9: {jmp1}"
    assert jmp2 < 0.015, f"Non-bumpless jump on 0.9->0.2: {jmp2}"


def test_modalopt_coordinated_pf_parallel_beats_both_and_handles_stale_pf(shm_sandbox) -> None:
    """Test 5: Coordinated modalopt + PF.mode=1 beats both pure modalopt and static EOF,
    rejects bad high-order PF, and drops mu automatically when PF becomes stale."""
    _, work_dir, env = shm_sandbox
    exe = _compile_c(MOPT_PF_LOCKSTEP_C, "mopt_pf_lockstep", work_dir, env)

    n_mode = 48
    tb_sz = 256
    n_step = 4096
    fs_hz = 1000.0
    lat_fr = 2.40
    phi, noise = _make_mixed_regime_signals(n_step, n_mode, fs_hz, seed=41)
    rng = np.random.default_rng(99)

    # Realistic causal predictor:
    # - Band A (0..7) & Band B (8..23): good predictor with F(1)=0.85 + small pred error
    # - Band C (24..47): noisy/overfitted bad predictor (pure noise modes)
    # - Stale event: at k >= 2304, Band B (8..23) predictor becomes inverted/stale!
    d_i = int(math.floor(lat_fr))
    d_f = lat_fr - d_i
    phi_fut = np.zeros_like(phi)
    for k in range(n_step):
        k0 = min(n_step - 1, k + d_i)
        k1 = min(n_step - 1, k + d_i + 1)
        phi_fut[k] = (1.0 - d_f) * phi[k0] + d_f * phi[k1]

    pf_pred = np.zeros_like(phi)
    pf_pred[:, :8] = (
        0.88 * phi_fut[:, :8] + rng.standard_normal((n_step, 8)).astype(np.float32) * 0.02
    )
    pf_pred[:, 8:24] = (
        0.85 * phi_fut[:, 8:24] + rng.standard_normal((n_step, 16)).astype(np.float32) * 0.03
    )
    # Stale/corrupted predictor on Band B in second half
    pf_pred[2304:, 8:24] = -0.70 * phi_fut[2304:, 8:24] + (
        rng.standard_normal((n_step - 2304, 16)).astype(np.float32) * 0.08
    )
    # Bad overfitted noise predictor on Band C
    pf_pred[:, 24:] = rng.standard_normal((n_step, n_mode - 24)).astype(np.float32) * 0.12

    pf_stat = np.ones((n_step, n_mode), dtype=np.float32)
    mix_ones = np.full(n_step, 0.80, dtype=np.float32)
    recvar = np.var(noise, axis=0).astype(np.float32)

    # (i) Pure modalopt (PF off)
    pure_mopt = _run_pf_lockstep_case(
        work_dir / "coord_pure_mopt", env, exe, phi, noise, pf_pred, pf_stat, mix_ones,
        lat_fr=lat_fr, tb_sz=tb_sz, fs_hz=fs_hz, pf_enable=False, pf_mode=1,
        pf_mixcoeff=1.0, enable_modalopt=True, apply_pfmix=False, recvar=recvar,
    )
    # (ii) Static EOF (convex PF.mode=0, fixed mu=0.80, fixed g=0.35, a=0.98)
    stat_eof = _run_pf_lockstep_case(
        work_dir / "coord_stat_eof", env, exe, phi, noise, pf_pred, pf_stat, mix_ones,
        lat_fr=lat_fr, tb_sz=tb_sz, fs_hz=fs_hz, pf_enable=True, pf_mode=0,
        pf_mixcoeff=1.0, enable_modalopt=False, mix_sched=True,
        loopgain=0.35, loopmult=0.98,
    )
    # Synthetic Block-EOF matrix (P=4, B=16, diag_tail=2 -> stride=66) for Band A lead taps:
    # w_0 = 1.60, w_1 = -0.82, w_tail0 = +0.10 -> F(1) = 0.88 (matches pf_pred DC gain!)
    pf_ord, pf_blk, pf_dtail = 4, 16, 2
    pfmat = np.zeros((n_mode, pf_ord * pf_blk + pf_dtail), dtype=np.float32)
    for m in range(n_mode):
        jl = m % pf_blk
        pfmat[m, 0 * pf_blk + jl] = 1.60
        pfmat[m, 1 * pf_blk + jl] = -0.82
        pfmat[m, pf_ord * pf_blk + 0] = 0.10

    # (iii) Coordinated modalopt + PF.mode=1 (g, alpha, mu all jointly optimized)
    coord = _run_pf_lockstep_case(
        work_dir / "coord_par", env, exe, phi, noise, pf_pred, pf_stat, mix_ones,
        lat_fr=lat_fr, tb_sz=tb_sz, fs_hz=fs_hz, pf_enable=True, pf_mode=1,
        pf_mixcoeff=1.0, enable_modalopt=True, apply_pfmix=True, recvar=recvar,
        pfmat=pfmat, pf_order=pf_ord, pf_blocksize=pf_blk,
    )

    # First-half steady-state (k=1024..2304): good PF on A & B, bad PF on C
    sl1 = slice(1024, 2304)
    rms_mopt1 = float(np.sqrt(np.mean(np.sum(pure_mopt["res"][sl1] ** 2, axis=1))))
    rms_seof1 = float(np.sqrt(np.mean(np.sum(stat_eof["res"][sl1] ** 2, axis=1))))
    rms_crdp1 = float(np.sqrt(np.mean(np.sum(coord["res"][sl1] ** 2, axis=1))))

    mu_pre = coord["mu_hist"][7]
    mu_post = coord["mu_hist"][-1]
    g_post = coord["g_hist"][-1]
    print(
        f"\n[Test 5] Pre-stale RMS: pure_mopt={rms_mopt1:.4f}, stat_eof={rms_seof1:.4f}, "
        f"coord_par={rms_crdp1:.4f} (solve={coord['solve_ms']:.2f}ms)"
    )
    print(
        f"  Pre-stale  mu: BandA={np.median(mu_pre[:8]):.3f} BandB={np.median(mu_pre[8:24]):.3f} "
        f"BandC={np.median(mu_pre[24:]):.3f}"
    )
    print(
        f"  Post-stale mu: BandA={np.median(mu_post[:8]):.3f} BandB={np.median(mu_post[8:24]):.3f} "
        f"BandC={np.median(mu_post[24:]):.3f} | g_B={np.median(g_post[8:24]):.3f}"
    )

    assert rms_crdp1 < 0.85 * rms_mopt1, (
        f"Coordinated PF.mode=1 ({rms_crdp1:.4f}) must beat pure modalopt ({rms_mopt1:.4f})"
    )
    assert rms_crdp1 < 0.70 * rms_seof1, (
        f"Coordinated PF.mode=1 ({rms_crdp1:.4f}) must beat static EOF ({rms_seof1:.4f})"
    )
    assert float(np.median(mu_pre[:8])) > 0.65
    assert float(np.median(mu_pre[8:24])) > 0.65
    assert float(np.median(mu_pre[24:])) < 0.15

    # Post-stale (k=3072..4096): Band B predictor is inverted -> mu_B must drop, RMS must beat EOF
    sl2 = slice(3072, n_step)
    rms_seof2 = float(np.sqrt(np.mean(np.sum(stat_eof["res"][sl2] ** 2, axis=1))))
    rms_crdp2 = float(np.sqrt(np.mean(np.sum(coord["res"][sl2] ** 2, axis=1))))
    print(f"  Post-stale RMS: stat_eof={rms_seof2:.4f}, coord_par={rms_crdp2:.4f}")
    assert float(np.median(mu_post[8:24])) < 0.20, (
        f"Stale Band-B PF must drop mu < 0.20, got {np.median(mu_post[8:24]):.3f}"
    )
    assert float(np.median(mu_post[:8])) > 0.65, "Healthy Band-A PF must stay high"
    assert float(np.median(g_post[8:24])) > 0.18, "Integrator gain on Band-B must recover"
    assert rms_crdp2 < 0.65 * rms_seof2

    # Verify live combined control-loop diagnostic SHM streams (geff, bw, dcuncorr)
    for tag, run_d in (("pure_mopt", pure_mopt), ("coord_par", coord)):
        for k in ("mopt_geff", "mopt_bw", "mopt_dcuncorr"):
            arr = run_d[k]
            assert arr.shape == (n_mode,) and np.all(np.isfinite(arr)), f"{tag}.{k} non-finite"
    # Pure integrator (PF off): geff == g and dcuncorr == (1 - a) / (1 - a + g)
    g_p = pure_mopt["mopt_gain"]
    a_p = pure_mopt["mopt_mult"]
    dc_exp_p = (1.0 - a_p) / (1.0 - a_p + g_p)
    assert float(np.max(np.abs(pure_mopt["mopt_geff"] - g_p))) < 1e-3
    assert float(np.max(np.abs(pure_mopt["mopt_dcuncorr"] - dc_exp_p))) < 1e-3
    assert float(np.median(pure_mopt["mopt_bw"][:8])) > 20.0
    assert float(np.median(pure_mopt["mopt_bw"][:8])) > float(np.median(pure_mopt["mopt_bw"][24:]))

    # Coordinated parallel PF on healthy Band A: exact w0=1.60, F(1)=0.88 (incl. diag_tail)
    g_c = coord["mopt_gain"][:8]
    a_c = coord["mopt_mult"][:8]
    mu_c = coord["mopt_pfmix"][:8]
    geff_exp_a = g_c + mu_c * 1.60
    dc_exp_a = ((1.0 - a_c) / (1.0 - a_c + g_c)) * np.abs(1.0 - mu_c * 0.88)
    assert float(np.max(np.abs(coord["mopt_geff"][:8] - geff_exp_a))) < 1e-3
    assert float(np.max(np.abs(coord["mopt_dcuncorr"][:8] - dc_exp_a))) < 1e-3
    assert float(np.median(coord["mopt_geff"][:8])) > float(np.median(pure_mopt["mopt_geff"][:8]))
    assert float(np.median(coord["mopt_bw"][:8])) > float(np.median(pure_mopt["mopt_bw"][:8]))
    assert float(np.median(coord["mopt_dcuncorr"][:8])) < float(
        np.median(pure_mopt["mopt_dcuncorr"][:8])
    )
    print(
        f"  [Diag SHM BandA] pure(geff={np.median(pure_mopt['mopt_geff'][:8]):.3f}, "
        f"bw={np.median(pure_mopt['mopt_bw'][:8]):.1f}Hz, "
        f"dc={np.median(pure_mopt['mopt_dcuncorr'][:8])*100:.2f}%) -> "
        f"coord(geff={np.median(coord['mopt_geff'][:8]):.3f}, "
        f"bw={np.median(coord['mopt_bw'][:8]):.1f}Hz, "
        f"dc={np.median(coord['mopt_dcuncorr'][:8])*100:.2f}%)"
    )


def test_modalopt_dc_cap_and_uncontrollable_exceptions(shm_sandbox) -> None:
    """Test 6: Enforce dc_uncorr_max at 10%, 3%, and 1% with joint (g, alpha, mu)
    reoptimization, high Stage-2-like PF mixing, and exceptions only for genuinely
    uncontrollable modes (high-kappa Fisher windup, near-blind recgain, active clipping)."""
    _, work_dir, env = shm_sandbox
    exe = _compile_c(MOPT_PF_LOCKSTEP_C, "mopt_pf_lockstep", work_dir, env)

    n_mode = 48
    tb_sz = 256
    n_step = 3072
    fs_hz = 1000.0
    lat_fr = 2.40
    phi, noise = _make_mixed_regime_signals(n_step, n_mode, fs_hz, seed=53)
    rng = np.random.default_rng(77)

    d_i = int(math.floor(lat_fr))
    d_f = lat_fr - d_i
    phi_fut = np.zeros_like(phi)
    for k in range(n_step):
        k0 = min(n_step - 1, k + d_i)
        k1 = min(n_step - 1, k + d_i + 1)
        phi_fut[k] = (1.0 - d_f) * phi[k0] + d_f * phi[k1]

    pf_pred = np.zeros_like(phi)
    pf_pred[:, :8] = (
        0.88 * phi_fut[:, :8]
        + rng.standard_normal((n_step, 8)).astype(np.float32) * 0.02
    )
    # Band B (8..23): Stage-2-like band-pass turbulence (near-zero DC) with good EOF
    pf_pred[:, 8:24] = (
        0.85 * phi_fut[:, 8:24]
        + rng.standard_normal((n_step, 16)).astype(np.float32) * 0.03
    )
    # Band C (24..47): faint white-noise modes (overfitted PF should be rejected)
    pf_pred[:, 24:] = rng.standard_normal((n_step, n_mode - 24)).astype(np.float32) * 0.12

    pf_stat = np.ones((n_step, n_mode), dtype=np.float32)
    mix_ones = np.full(n_step, 0.80, dtype=np.float32)

    pf_ord, pf_blk, pf_dtail = 4, 16, 2
    pfmat = np.zeros((n_mode, pf_ord * pf_blk + pf_dtail), dtype=np.float32)
    for m in range(n_mode):
        jl = m % pf_blk
        pfmat[m, 0 * pf_blk + jl] = 1.60
        pfmat[m, 1 * pf_blk + jl] = -0.82
        pfmat[m, pf_ord * pf_blk + 0] = 0.10

    # Uniform well-conditioned Fisher noise variance across all modes
    rv_good = np.full(n_mode, 1.0e-4, dtype=np.float32)

    # Part A: Sweep dc_uncorr_max = off, 10%, 3%, 1% on all-controllable modes
    runs: dict[str, dict] = {}
    for tag, cap in (("off", 0.0), ("10pct", 0.10), ("3pct", 0.03), ("1pct", 0.01)):
        runs[tag] = _run_pf_lockstep_case(
            work_dir / f"dc_{tag}", env, exe, phi, noise, pf_pred, pf_stat, mix_ones,
            lat_fr=lat_fr, tb_sz=tb_sz, fs_hz=fs_hz, pf_enable=True, pf_mode=1,
            pf_mixcoeff=1.0, enable_modalopt=True, alpha_min=0.80, alpha_max=0.99998,
            dc_uncorr_max=cap, rv_gdc_scale=250.0, apply_pfmix=True, recvar=rv_good,
            pfmat=pfmat, pf_order=pf_ord, pf_blocksize=pf_blk,
        )
        dc = runs[tag]["mopt_dcuncorr"]
        mu = runs[tag]["mopt_pfmix"]
        g = runs[tag]["mopt_gain"]
        a = runs[tag]["mopt_mult"]
        print(
            f"\n[Test 6A {tag}] mu_B={np.median(mu[8:24]):.3f} "
            f"g_C={np.median(g[24:]):.4f} a_C={np.median(a[24:]):.5f} "
            f"dc_C={np.median(dc[24:])*100:.2f}% max_dc={np.max(dc)*100:.2f}% "
            f"viol={int(runs[tag]['dc_viol_cnt'])}"
        )

    # Unconstrained faint Band C naturally chooses strong leak (>20% DC uncorrected),
    # while Stage-2-like Band B retains high PF mixing (>0.65).
    assert float(np.median(runs["off"]["mopt_pfmix"][8:24])) > 0.65
    assert float(np.median(runs["off"]["mopt_dcuncorr"][24:])) > 0.20

    # Capped runs strictly enforce dc_uncorr_max across all controllable modes (0 violations)
    # and preserve high Stage-2-like PF mixing on Band B.
    for tag, cap in (("10pct", 0.10), ("3pct", 0.03), ("1pct", 0.01)):
        r = runs[tag]
        assert int(r["dc_viol_cnt"]) == 0, f"{tag}: unexpected DC violations {r['dc_viol_cnt']}"
        assert float(np.max(r["mopt_dcuncorr"])) <= cap + 0.0025, (
            f"{tag}: max |S(0)|={np.max(r['mopt_dcuncorr']):.4f} exceeds cap {cap:.4f}"
        )
        assert float(np.median(r["mopt_pfmix"][8:24])) > 0.65, (
            f"{tag}: Band-B PF mixing collapsed to {np.median(r['mopt_pfmix'][8:24]):.3f}"
        )
    # Monotonic DC leak reduction & leak alpha increase on Band C
    assert (
        float(np.median(runs["1pct"]["mopt_dcuncorr"][24:]))
        < float(np.median(runs["3pct"]["mopt_dcuncorr"][24:]))
        < float(np.median(runs["10pct"]["mopt_dcuncorr"][24:]))
        < float(np.median(runs["off"]["mopt_dcuncorr"][24:]))
    )
    assert (
        float(np.median(runs["1pct"]["mopt_mult"][24:]))
        > float(np.median(runs["3pct"]["mopt_mult"][24:]))
        > float(np.median(runs["10pct"]["mopt_mult"][24:]))
        > float(np.median(runs["off"]["mopt_mult"][24:]))
    )

    # Part B: Tight 1% DC cap with three genuinely uncontrollable mode groups injected:
    #   32..35: ill-conditioned Fisher recvar (25x -> kappa=5 -> gdc_max=12 -> floor 7.7%)
    #   36..39: near-blind reconstructor transfer (wfsRecGain=0.15 < 0.30)
    #   40..43: active DM stroke clipping (mlimitcntfrac=0.25 > clip_thresh)
    rv_bad = rv_good.copy()
    rv_bad[32:36] = 25.0e-4
    rg_bad = np.ones(n_mode, dtype=np.float32)
    rg_bad[36:40] = 0.15
    lf_bad = np.zeros(n_mode, dtype=np.float32)
    lf_bad[40:44] = 0.25

    exc = _run_pf_lockstep_case(
        work_dir / "dc_1pct_exc", env, exe, phi, noise, pf_pred, pf_stat, mix_ones,
        lat_fr=lat_fr, tb_sz=tb_sz, fs_hz=fs_hz, pf_enable=True, pf_mode=1,
        pf_mixcoeff=1.0, enable_modalopt=True, alpha_min=0.80, alpha_max=0.99998,
        dc_uncorr_max=0.01, rv_gdc_scale=60.0, apply_pfmix=True,
        recvar=rv_bad, recgain=rg_bad, limfrac=lf_bad,
        pfmat=pfmat, pf_order=pf_ord, pf_blocksize=pf_blk,
    )
    dc_e = exc["mopt_dcuncorr"]
    ctrl_mask = np.ones(n_mode, dtype=bool)
    ctrl_mask[32:44] = False
    print(
        f"\n[Test 6B exc@1%] ctrl_max={np.max(dc_e[ctrl_mask])*100:.2f}% "
        f"rv_exc={np.median(dc_e[32:36])*100:.2f}% "
        f"rg_exc={np.median(dc_e[36:40])*100:.2f}% "
        f"clip_exc={np.median(dc_e[40:44])*100:.2f}% "
        f"viol={int(exc['dc_viol_cnt'])}"
    )
    # Controllable modes must STILL obey the 1% cap
    assert float(np.max(dc_e[ctrl_mask])) <= 0.0125, (
        f"Controllable mode broke 1% cap: max={np.max(dc_e[ctrl_mask]):.4f}"
    )
    # Genuinely uncontrollable modes are excused to break 1%
    assert float(np.min(dc_e[32:36])) > 0.05, (
        f"High-kappa Fisher modes should respect ~7.7% floor, got {dc_e[32:36]}"
    )
    assert float(np.median(dc_e[36:40])) > 0.05, (
        f"Near-blind recgain modes should relax DC cap, got {dc_e[36:40]}"
    )
    assert float(np.median(dc_e[40:44])) > 0.05, (
        f"Actively clipped modes should relax DC cap, got {dc_e[40:44]}"
    )
    assert 10 <= int(exc["dc_viol_cnt"]) <= 12, (
        f"Expected 10..12 excused violations, got {exc['dc_viol_cnt']}"
    )


