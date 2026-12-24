# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Automated verification for spatial latency diagnostics:

1. cacaoac-factordynrm:
   - WFS per-pixel sub-frame latency map (2D unmasked and circular-masked via .outmask),
     handling mixed +/- response signs and recovering rolling-shutter Y gradient & median.
   - Per-mode and projected 2D DM actuator sub-frame latency map (via .inmodes),
     recovering multi-bank DM delay skew.
2. cacaopt-mlat:
   - Per-WFS-pixel latency and SNR FITS outputs (mlat-pixlat.fits, mlat-pixlat-snr.fits),
     .out.pixlat_* FPS scalars, cacaovars.bash exports, dark/noise SNR gating, and
     rolling-shutter Y gradient recovery on a live SHM camera simulator.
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


WFS_ROLLING_SHUTTER_SIM_C = r"""
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "ImageStreamIO/ImageStreamIO.h"

#define NX 16
#define NY 16
#define NPIX (NX * NY)
#define HIST_CAP 64

typedef struct {
    double t_sec;
    double val;
} dm_event_t;

static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static dm_event_t g_events[HIST_CAP];
static int g_nevt = 0;
static atomic_int g_stop = 0;
static IMAGE g_im_dm;
static IMAGE g_im_wfs;

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static void record_dm_level(double t_sec, double val) {
    pthread_mutex_lock(&g_mtx);
    if (g_nevt < HIST_CAP) {
        g_events[g_nevt].t_sec = t_sec;
        g_events[g_nevt].val = val;
        g_nevt++;
    } else {
        memmove(&g_events[0], &g_events[1], sizeof(dm_event_t) * (HIST_CAP - 1));
        g_events[HIST_CAP - 1].t_sec = t_sec;
        g_events[HIST_CAP - 1].val = val;
    }
    pthread_mutex_unlock(&g_mtx);
}

static double dm_boxcar_avg(double a, double b) {
    if (b <= a) return 0.0;
    dm_event_t ev[HIST_CAP];
    int n = 0;
    pthread_mutex_lock(&g_mtx);
    n = g_nevt;
    if (n > 0) memcpy(ev, g_events, sizeof(dm_event_t) * (size_t)n);
    pthread_mutex_unlock(&g_mtx);

    double sum = 0.0;
    double cur_t = a;
    double cur_v = 0.0;
    for (int i = 0; i < n; i++) {
        if (ev[i].t_sec <= a) {
            cur_v = ev[i].val;
        } else if (ev[i].t_sec < b) {
            sum += cur_v * (ev[i].t_sec - cur_t);
            cur_t = ev[i].t_sec;
            cur_v = ev[i].val;
        } else {
            break;
        }
    }
    sum += cur_v * (b - cur_t);
    return sum / (b - a);
}

static void *dm_watch_thread(void *arg) {
    (void)arg;
    int sem = ImageStreamIO_getsemwaitindex(&g_im_dm, -1);
    double prev_lvl = 0.0;
    while (!atomic_load(&g_stop)) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        long nsec = ts.tv_nsec + 10000000L; // 10 ms timeout
        ts.tv_sec += nsec / 1000000000L;
        ts.tv_nsec = nsec % 1000000000L;
        ImageStreamIO_semtimedwait(&g_im_dm, sem, &ts);
        double t_now = mono_sec();
        double ss = 0.0;
        for (int i = 0; i < NPIX; i++) {
            double v = (double)g_im_dm.array.F[i];
            ss += v * v;
        }
        double rms = sqrt(ss / (double)NPIX);
        double lvl = (rms > 0.02) ? 1.0 : 0.0;
        if (lvl != prev_lvl) {
            record_dm_level(t_now, lvl);
            prev_lvl = lvl;
        }
    }
    if (sem >= 0) ImageStreamIO_semflush(&g_im_dm, sem);
    return NULL;
}

static double xorshift_gauss(uint64_t *st) {
    double u[2];
    for (int i = 0; i < 2; i++) {
        uint64_t x = *st;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *st = x;
        double r = (double)((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
        u[i] = (r < 1.0e-15) ? 1.0e-15 : r;
    }
    return sqrt(-2.0 * log(u[0])) * cos(6.28318530717958647692 * u[1]);
}

int main(int argc, char **argv) {
    const char *dm_name = (argc > 1) ? argv[1] : "dm_lattest";
    const char *wfs_name = (argc > 2) ? argv[2] : "wfs_lattest";
    double wfs_hz = (argc > 3) ? atof(argv[3]) : 200.0;
    const char *ready_path = (argc > 4) ? argv[4] : NULL;
    const char *stop_path = (argc > 5) ? argv[5] : NULL;

    uint32_t dims[2] = { NX, NY };
    if (ImageStreamIO_createIm(&g_im_dm, dm_name, 2, dims, _DATATYPE_FLOAT, 1, 8, 0) != IMAGESTREAMIO_SUCCESS) {
        return 10;
    }
    if (ImageStreamIO_createIm(&g_im_wfs, wfs_name, 2, dims, _DATATYPE_FLOAT, 1, 8, 0) != IMAGESTREAMIO_SUCCESS) {
        return 11;
    }
    memset(g_im_dm.array.F, 0, sizeof(float) * NPIX);
    memset(g_im_wfs.array.F, 0, sizeof(float) * NPIX);

    double mask[NPIX];
    double tau_hw_s[NY];
    double dt_fr = 1.0 / wfs_hz;
    for (int y = 0; y < NY; y++) {
        // Boxcar exposure [t - dt_fr, t] shifts consecutive-diff peak by +0.5 fr,
        // so tau_hw = 1.0 + 0.6*(y/15) produces peak diff latency 1.5 + 0.6*(y/15) fr.
        tau_hw_s[y] = (1.0 + 0.6 * ((double)y / (double)(NY - 1))) * dt_fr;
        for (int x = 0; x < NX; x++) {
            double dx = (double)x - 0.5 * (double)(NX - 1);
            double dy = (double)y - 0.5 * (double)(NY - 1);
            double sign = ((x + y) % 2 == 0) ? 1.0 : -1.0;
            mask[y * NX + x] = (hypot(dx, dy) <= 6.2) ? (1.0 * sign) : 0.0;
        }
    }

    pthread_t th;
    if (pthread_create(&th, NULL, dm_watch_thread, NULL) != 0) {
        return 12;
    }

    if (ready_path != NULL) {
        FILE *f = fopen(ready_path, "w");
        if (f) {
            fprintf(f, "ready\n");
            fclose(f);
        }
    }

    struct timespec next_ts;
    clock_gettime(CLOCK_MONOTONIC, &next_ts);
    uint64_t period_ns = (uint64_t)llround(1.0e9 * dt_fr);
    uint64_t rng = 0x123456789ABCDEF0ULL;

    for (uint64_t k = 0; ; k++) {
        if (stop_path != NULL && access(stop_path, F_OK) == 0) {
            break;
        }
        next_ts.tv_nsec += (long)period_ns;
        while (next_ts.tv_nsec >= 1000000000L) {
            next_ts.tv_sec++;
            next_ts.tv_nsec -= 1000000000L;
        }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_ts, NULL);
        double t_k = (double)next_ts.tv_sec + 1.0e-9 * (double)next_ts.tv_nsec;

        float frame[NPIX];
        for (int y = 0; y < NY; y++) {
            double a = t_k - dt_fr - tau_hw_s[y];
            double b = t_k - tau_hw_s[y];
            double sig = dm_boxcar_avg(a, b);
            for (int x = 0; x < NX; x++) {
                double n = 0.002 * xorshift_gauss(&rng);
                frame[y * NX + x] = (float)(mask[y * NX + x] * sig + n);
            }
        }
        g_im_wfs.md[0].write = 1;
        memcpy(g_im_wfs.array.F, frame, sizeof(float) * NPIX);
        g_im_wfs.md[0].cnt0++;
        g_im_wfs.md[0].write = 0;
        ImageStreamIO_sempost(&g_im_wfs, -1);
    }

    atomic_store(&g_stop, 1);
    pthread_join(th, NULL);
    ImageStreamIO_destroyIm(&g_im_dm);
    ImageStreamIO_destroyIm(&g_im_wfs);
    return 0;
}
"""


def _sandbox_env(tmp_path: Path, tag: str) -> tuple[dict[str, str], Path, Path]:
    shm_dir = Path(f"/dev/shm/cacao_slat_{tag}_{os.getpid()}")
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


def _run_bash(
    script: str, env: dict[str, str], timeout: float = 120.0
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _cleanup_sandbox(env: dict[str, str], shm_dir: Path, work_dir: Path) -> None:
    _run_bash(
        f'source "{REPO_ROOT}/scripts/shm-sandbox.sh"; '
        f'CACAOSIM_WORKDIR="{work_dir}" sandbox_stop_all',
        env=env,
        timeout=20.0,
    )
    shutil.rmtree(shm_dir, ignore_errors=True)


def _parse_fps_info(text: str) -> dict[str, str]:
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    out: dict[str, str] = {}
    for line in clean.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[1].startswith((".", "out.")):
            out[parts[1].lstrip(".")] = parts[3]
    return out


def _compile_sim(src: str, out_bin: Path, env: dict[str, str]) -> Path:
    src_path = out_bin.with_suffix(".c")
    src_path.write_text(src, encoding="utf-8")
    cmd = (
        f'source "{REPO_ROOT}/env.sh" && '
        f'cc -O2 -Wall -Wextra "{src_path}" '
        f'-I"$MILK_INSTALL_ROOT/include" -L"$MILK_INSTALL_ROOT/lib" '
        f'-Wl,-rpath,"$MILK_INSTALL_ROOT/lib" -lImageStreamIO -lpthread -lm -o "{out_bin}"'
    )
    res = _run_bash(cmd, env=env, timeout=30.0)
    assert res.returncode == 0, f"Compile failed:\n{res.stdout}\n{res.stderr}"
    return out_bin


def test_factordynrm_spatial_latency_wfs_rolling_shutter(tmp_path: Path) -> None:
    """Verify factordynrm 2D WFS pixel latency map across a rolling shutter ramp."""
    env, shm_dir, work_dir = _sandbox_env(tmp_path, "wfslat")
    try:
        wfsx, wfsy = 16, 16
        n_in, nbsub, n_pre, n_post = 4, 8, 4, 64
        n_t = n_pre + n_post
        dt_fr = 1.0 / float(nbsub)
        tau_fr = (np.arange(n_t) - n_pre + 0.5) * dt_fr  # sub-frame lag in WFS frames
        dt_s = dt_fr * 1.0e-3  # 1 kHz WFS rate

        # Rolling shutter delay: tau_hw(y) = 1.0 + 0.5 * (y / 15) frames + 1-frame boxcar exposure
        # => continuous sub-frame centroid tau_sub(y) = 1.50 + 0.50 * (y / 15) frames.
        yy, xx = np.mgrid[0:wfsy, 0:wfsx]
        tau_hw_2d = 1.0 + 0.5 * (yy / float(wfsy - 1))
        step_2d = np.clip(tau_fr[:, None, None] - tau_hw_2d[None, :, :], 0.0, 1.0)

        # Signed static modes (including +/- checkerboard to mimic PyWFS intensity differences)
        m_2d = np.zeros((n_in, wfsy, wfsx), dtype=np.float64)
        for y in range(wfsy):
            for x in range(wfsx):
                sgn = 1.0 if ((x + y) % 2 == 0) else -1.0
                m_2d[0, y, x] = sgn * (1.0 + 0.2 * math.cos(0.4 * x))
                m_2d[1, y, x] = sgn * ((x - 7.5) / 8.0)
                m_2d[2, y, x] = sgn * ((y - 7.5) / 8.0)
                m_2d[3, y, x] = sgn * (0.5 + 0.3 * math.sin(0.5 * y))

        # 1) Unmasked 256-pixel cube with WFSSIZEX=16, WFSSIZEY=16
        r3_full = (m_2d[None, :, :, :] * step_2d[:, None, :, :]).reshape(n_t, n_in, wfsx * wfsy)
        hdu = fits.PrimaryHDU(r3_full.astype(np.float32))
        hdu.header["DT_SEC"] = dt_s
        hdu.header["WFSFREQ"] = 1000.0
        hdu.header["Q0_BIN"] = n_pre
        hdu.header["NBSUBFR"] = nbsub
        hdu.header["NBRESPFR"] = n_post // nbsub
        hdu.header["WFSSIZEX"] = wfsx
        hdu.header["WFSSIZEY"] = wfsy
        hdu.writeto(work_dir / "r3_full.fits", overwrite=True)

        # 2) Circular-masked cube + outmask.fits
        mask_2d = (np.hypot(xx - 7.5, yy - 7.5) <= 6.2).astype(np.float32)
        fits.writeto(work_dir / "wfs_mask.fits", mask_2d, overwrite=True)
        act_flat = mask_2d.ravel() > 0.5
        r3_masked = r3_full[:, :, act_flat].astype(np.float32)
        hdu_m = fits.PrimaryHDU(r3_masked)
        hdu_m.header["DT_SEC"] = dt_s
        hdu_m.header["WFSFREQ"] = 1000.0
        hdu_m.header["Q0_BIN"] = n_pre
        hdu_m.header["NBSUBFR"] = nbsub
        hdu_m.header["NBRESPFR"] = n_post // nbsub
        hdu_m.header["WFSSIZEX"] = wfsx
        hdu_m.header["WFSSIZEY"] = wfsy
        hdu_m.writeto(work_dir / "r3_masked.fits", overwrite=True)

        script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
cd "{work_dir}"
"$MILK_INSTALL_ROOT/bin/cacao-fpsexec-cacaoac-factordynrm" --no-procinfo -n fw_full exec \
    .resp3d=r3_full.fits .outmimo=Hm_full.fits .outdiag=Hd_full.fits \
    .outlatpix=latpix_full.fits .n_taps=12 .phase_fr=0.0
milk-fps-info fw_full > fw_full.txt

"$MILK_INSTALL_ROOT/bin/cacao-fpsexec-cacaoac-factordynrm" --no-procinfo -n fw_mask exec \
    .resp3d=r3_masked.fits .outmask=wfs_mask.fits .outmimo=Hm_mask.fits .outdiag=Hd_mask.fits \
    .outlatpix=latpix_mask.fits .n_taps=12 .phase_fr=0.0
milk-fps-info fw_mask > fw_mask.txt
"""
        res = _run_bash(script, env=env, timeout=30.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        for name, expect_mask in (("full", False), ("mask", True)):
            info = _parse_fps_info((work_dir / f"fw_{name}.txt").read_text())
            lmap = fits.getdata(work_dir / f"latpix_{name}.fits").astype(np.float64)
            assert lmap.shape == (wfsy, wfsx)

            med = float(info["out.lat_pix_med_fr"])
            gx = float(info["out.lat_pix_gradx_fr"])
            gy = float(info["out.lat_pix_grady_fr"])
            nval = int(info["out.lat_pix_valid"])

            assert abs(med - 1.75) < 0.02, f"{name} med={med}"
            assert abs(gy - 0.50) < 0.02, f"{name} grady={gy}"
            assert abs(gx) < 0.02, f"{name} gradx={gx}"

            expected_2d = 1.50 + 0.50 * (yy / float(wfsy - 1))
            if expect_mask:
                assert nval == int(act_flat.sum())
                outer = lmap[mask_2d < 0.5]
                assert float(np.max(np.abs(outer))) == 0.0
                inner_err = np.max(np.abs(lmap[mask_2d > 0.5] - expected_2d[mask_2d > 0.5]))
                assert float(inner_err) < 0.015
            else:
                assert nval == wfsx * wfsy
                assert float(np.max(np.abs(lmap - expected_2d))) < 0.015
    finally:
        _cleanup_sandbox(env, shm_dir, work_dir)


def test_factordynrm_spatial_latency_dm_bank_skew(tmp_path: Path) -> None:
    """Verify factordynrm per-mode and 2D projected DM actuator latency map."""
    env, shm_dir, work_dir = _sandbox_env(tmp_path, "dmlat")
    try:
        dmx, dmy = 8, 8
        n_in, n_out, nbsub, n_pre, n_post = 8, 64, 8, 4, 64
        n_t = n_pre + n_post
        dt_fr = 1.0 / float(nbsub)
        tau_fr = (np.arange(n_t) - n_pre + 0.5) * dt_fr
        dt_s = dt_fr * 1.0e-3

        # 8 localized column modes on 8x8 DM:
        # Left 4 cols (m=0..3): tau_hw = 1.0 fr -> tau_sub = 1.50 fr
        # Right 4 cols (m=4..7): tau_hw = 1.6 fr -> tau_sub = 2.10 fr
        inmodes = np.zeros((n_in, dmy, dmx), dtype=np.float32)
        tau_true = np.array([1.0, 1.0, 1.0, 1.0, 1.6, 1.6, 1.6, 1.6], dtype=np.float64)
        for m in range(n_in):
            inmodes[m, :, m] = 1.0
        fits.writeto(work_dir / "inmodes.fits", inmodes, overwrite=True)

        rng = np.random.default_rng(77)
        m_stat = rng.normal(0.0, 1.0, size=(n_in, n_out))
        r3 = np.zeros((n_t, n_in, n_out), dtype=np.float32)
        for m in range(n_in):
            step_m = np.clip(tau_fr - tau_true[m], 0.0, 1.0)
            r3[:, m, :] = np.outer(step_m, m_stat[m]).astype(np.float32)

        hdu = fits.PrimaryHDU(r3)
        hdu.header["DT_SEC"] = dt_s
        hdu.header["WFSFREQ"] = 1000.0
        hdu.header["Q0_BIN"] = n_pre
        hdu.header["NBSUBFR"] = nbsub
        hdu.header["NBRESPFR"] = n_post // nbsub
        hdu.header["DMSIZEX"] = dmx
        hdu.header["DMSIZEY"] = dmy
        hdu.writeto(work_dir / "r3_dm.fits", overwrite=True)

        script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
cd "{work_dir}"
"$MILK_INSTALL_ROOT/bin/cacao-fpsexec-cacaoac-factordynrm" --no-procinfo -n fdm exec \
    .resp3d=r3_dm.fits .inmodes=inmodes.fits .outmimo=Hm_dm.fits .outdiag=Hd_dm.fits \
    .outlatmode=latmode.fits .outlatdm=latdm.fits .n_taps=12 .phase_fr=0.0
milk-fps-info fdm > fdm.txt
"""
        res = _run_bash(script, env=env, timeout=30.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        info = _parse_fps_info((work_dir / "fdm.txt").read_text())
        lmode = fits.getdata(work_dir / "latmode.fits").astype(np.float64)
        ldm = fits.getdata(work_dir / "latdm.fits").astype(np.float64)

        assert lmode.shape == (n_in,)
        assert ldm.shape == (dmy, dmx)
        expected_modes = tau_true + 0.5
        assert np.max(np.abs(lmode - expected_modes)) < 0.03, f"lmode={lmode}"

        assert abs(float(info["out.lat_mode_min_fr"]) - 1.50) < 0.03
        assert abs(float(info["out.lat_mode_max_fr"]) - 2.10) < 0.03
        assert abs(float(info["out.lat_mode_std_fr"]) - 0.30) < 0.03

        assert np.max(np.abs(ldm[:, :4] - 1.50)) < 0.03, f"left bank={ldm[:, :4]}"
        assert np.max(np.abs(ldm[:, 4:] - 2.10)) < 0.03, f"right bank={ldm[:, 4:]}"
    finally:
        _cleanup_sandbox(env, shm_dir, work_dir)


def test_mlat_per_pixel_latency_map_rolling_shutter(tmp_path: Path) -> None:
    """Verify mlat per-pixel latency & SNR maps on a live 200 Hz rolling-shutter SHM simulator."""
    env, shm_dir, work_dir = _sandbox_env(tmp_path, "mlatpx")
    sim_proc: subprocess.Popen | None = None
    stop_file = work_dir / "sim_stop"
    ready_file = work_dir / "sim_ready"
    try:
        sim_bin = _compile_sim(WFS_ROLLING_SHUTTER_SIM_C, work_dir / "wfs_rs_sim", env)
        sim_proc = subprocess.Popen(
            [
                str(sim_bin),
                "dm_lattest",
                "wfs_lattest",
                "200.0",
                str(ready_file),
                str(stop_file),
            ],
            cwd=work_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        deadline = time.monotonic() + 10.0
        while not ready_file.exists():
            assert sim_proc.poll() is None, f"Sim exited early: {sim_proc.stderr.read()}"
            assert time.monotonic() < deadline, "Timed out waiting for SHM simulator"
            time.sleep(0.05)

        script = f"""
set -euo pipefail
source "{REPO_ROOT}/env.sh"
cd "{work_dir}"
cleanup() {{
    milk-fps-runstop -q mlat0 >/dev/null 2>&1 || true
    milk-fps-rm -f -q mlat0 >/dev/null 2>&1 || true
}}
trap cleanup EXIT

milk-fps-init -q mlat0 cacao-fpsexec-cacaopt-mlat >/dev/null
milk-fps-set -q \
    mlat0.dmstream=dm_lattest \
    mlat0.wfsstream=wfs_lattest \
    mlat0.OPDamp=0.1 \
    mlat0.CPA=1.5 \
    mlat0.frameratewait=0.3 \
    mlat0.NBiter=45 \
    mlat0.wfsNBframemax=20 \
    mlat0.option.saveseq=ON \
    mlat0.option.seqNBframe=100 \
    mlat0.option.savepixlat=ON \
    mlat0.option.pixlat_snrmin=5.0 \
    mlat0.procinfo.loopcntMax=1
milk-fps-runstart -q mlat0
milk-fps-wait -q -t 90 mlat0
milk-fps-info mlat0 > mlat0.txt
"""
        res = _run_bash(script, env=env, timeout=100.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        datadir = work_dir / "fps.mlat0.datadir"
        pixlat_path = datadir / "mlat-pixlat.fits"
        pixsnr_path = datadir / "mlat-pixlat-snr.fits"
        vars_path = datadir / "cacaovars.bash"
        assert pixlat_path.is_file(), "Missing mlat-pixlat.fits"
        assert pixsnr_path.is_file(), "Missing mlat-pixlat-snr.fits"
        assert vars_path.is_file(), "Missing cacaovars.bash"

        vars_txt = vars_path.read_text()
        for key in (
            "CACAO_WFSFRATE=",
            "CACAO_LATENCYHARDWFR=",
            "CACAO_LATENCYPIXMED=",
            "CACAO_LATENCYPIXSPAN=",
            "CACAO_LATENCYPIXGRADX=",
            "CACAO_LATENCYPIXGRADY=",
        ):
            assert key in vars_txt, f"Missing {key} in {vars_txt}"

        info = _parse_fps_info((work_dir / "mlat0.txt").read_text())
        pixlat = fits.getdata(pixlat_path).astype(np.float64)
        pixsnr = fits.getdata(pixsnr_path).astype(np.float64)
        assert pixlat.shape == (16, 16)
        assert pixsnr.shape == (16, 16)

        yy, xx = np.mgrid[0:16, 0:16]
        pupil = np.hypot(xx - 7.5, yy - 7.5) <= 6.2
        dark = ~pupil

        # Dark corner border pixels must be zeroed (rejected by peak threshold or SNR < 5.0)
        assert float(np.max(np.abs(pixlat[dark]))) == 0.0, f"Unmasked dark pixels: {pixlat[dark]}"

        # Illuminated pupil pixels must pass SNR >= 5.0 and recover rolling-shutter tau(y)
        valid_pupil = pixlat[pupil]
        assert int(np.sum(valid_pupil > 0.0)) == int(pupil.sum())
        expected_tau = 1.5 + 0.6 * (yy[pupil] / 15.0)
        rms_err = float(np.sqrt(np.mean((valid_pupil - expected_tau) ** 2)))
        assert rms_err < 0.15, f"Pixel latency RMS err {rms_err:.4f} fr >= 0.15"

        grady = float(info["out.pixlat_grady"])
        gradx = float(info["out.pixlat_gradx"])
        med = float(info["out.pixlat_med"])
        assert abs(grady - 0.60) < 0.15, f"pixlat_grady={grady} vs 0.60"
        assert abs(gradx) < 0.12, f"pixlat_gradx={gradx} vs 0.0"
        assert abs(med - 1.80) < 0.15, f"pixlat_med={med} vs 1.80"

        print(
            f"\n[mlat_pixlat] valid={info['out.pixlat_valid']}, med={med:.4f} fr, "
            f"span={info['out.pixlat_span']}, gradx={gradx:.4f}, grady={grady:.4f}, "
            f"pupil_rms_err={rms_err:.4f} fr"
        )
    finally:
        stop_file.write_text("stop\n")
        if sim_proc is not None:
            try:
                sim_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                sim_proc.kill()
        _cleanup_sandbox(env, shm_dir, work_dir)
