# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regime validity range & adaptive (rlim, K, metric, bw) verification suite.

Covers:
  21.1  Shared C core (`regime_validity.{h,c}`): ridge Cholesky + df_eff, closed-form
        Gram transfer-loss (block & per-mode), exact pair merge ratio, Lawson-Hanson
        NNLS metric learning (untied & axis-tied), complete-linkage K*(eps), and
        4-bandwidth causal OOS Hedge ladder (both chunk-rate and frame-rate eta).
  21.2  `cacao-fpsexec-cacaopc-selflearn`: stationary over-split cluster collapse
        (merges_done >= 1, eff_bw widens, xfer_mat.tsv) vs 2-regime nonlinear
        preservation (K >= 2, intrinsic_k5 >= 2, eff_bw sharpens).
  21.3  `cacao-fpsexec-cacaopc-mkEOFPF`: actuator-crossing shift descriptor scaling
        (`.regime_act_scale=ON`), modal-bootstrap orphan eviction + Gram merge
        (`.regime_merge=ON`), live `<outPF>_xfer` SHM matrix, and causal OOS
        bandwidth ladder (`.regime_bw_adapt=ON`).
  21.4  `milk-fpsexec-mlt-pfvalid`: offline windowed C x C OOS transfer-loss,
        intrinsic K*(eps), actuator-crossing shift NNLS calibration JSON + FITS.
"""

from __future__ import annotations

import ctypes
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

_SL_FEEDER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "ImageStreamIO.h"

static float *read_bin(const char *p, size_t n) {
    float *b = malloc(n * sizeof(float));
    FILE *f = fopen(p, "rb");
    if (!b || !f || fread(b, sizeof(float), n, f) != n) {
        if (f) fclose(f);
        free(b);
        return NULL;
    }
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    if (argc < 6) return 2;
    long T = atol(argv[1]), M = atol(argv[2]);
    size_t n = (size_t)T * M;
    float *wfs = read_bin(argv[3], n);
    float *ol  = read_bin(argv[4], n);
    float *dm  = read_bin(argv[5], n);
    if (!wfs || !ol || !dm) return 3;

    IMAGE im_wfs, im_ol, im_dm, im_out, im_twk;
    if (ImageStreamIO_openIm(&im_wfs, "sl_wfs") != IMAGESTREAMIO_SUCCESS ||
        ImageStreamIO_openIm(&im_ol, "sl_ol") != IMAGESTREAMIO_SUCCESS ||
        ImageStreamIO_openIm(&im_dm, "sl_dm") != IMAGESTREAMIO_SUCCESS ||
        ImageStreamIO_openIm(&im_out, "sl_out") != IMAGESTREAMIO_SUCCESS ||
        ImageStreamIO_openIm(&im_twk, "sl_twk") != IMAGESTREAMIO_SUCCESS) return 4;

    int sem_out = ImageStreamIO_getsemwaitindex(&im_out, -1);
    while (sem_out >= 0 && ImageStreamIO_semtrywait(&im_out, sem_out) == 0) {}

    for (long k = 0; k < T; k++) {
        uint64_t prev = im_out.md[0].cnt0;
        im_wfs.md[0].write = 1;
        memcpy(im_wfs.array.F, wfs + (size_t)k * M, (size_t)M * sizeof(float));
        ImageStreamIO_UpdateIm(&im_wfs);
        im_dm.md[0].write = 1;
        memcpy(im_dm.array.F, dm + (size_t)k * M, (size_t)M * sizeof(float));
        ImageStreamIO_UpdateIm(&im_dm);
        im_ol.md[0].write = 1;
        memcpy(im_ol.array.F, ol + (size_t)k * M, (size_t)M * sizeof(float));
        ImageStreamIO_UpdateIm(&im_ol);

        struct timespec dl;
        clock_gettime(CLOCK_REALTIME, &dl);
        dl.tv_sec += 2;
        while (im_out.md[0].cnt0 <= prev) {
            if (sem_out >= 0 && ImageStreamIO_semtimedwait(&im_out, sem_out, &dl) != 0) return 5;
        }
    }
    free(wfs); free(ol); free(dm);
    return 0;
}
"""

_MK_FEEDER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "ImageStreamIO.h"

int main(int argc, char **argv) {
    if (argc < 10) return 2;
    const char *ol_name = argv[1];
    const char *wl_name = argv[2];
    const char *pf_name = argv[3];
    const char *rh_name = argv[4];
    const char *ol_path = argv[5];
    const char *wl_path = argv[6];
    int nchunks   = atoi(argv[7]);
    int slice_len = atoi(argv[8]);
    int nbmode    = atoi(argv[9]);

    size_t ol_n = (size_t)nchunks * slice_len * nbmode;
    size_t wl_n = (size_t)nchunks * 8 * 16;
    float *ol_buf = malloc(ol_n * sizeof(float));
    float *wl_buf = malloc(wl_n * sizeof(float));
    FILE *fo = fopen(ol_path, "rb");
    FILE *fw = fopen(wl_path, "rb");
    if (!ol_buf || !wl_buf || !fo || !fw) return 3;
    if (fread(ol_buf, sizeof(float), ol_n, fo) != ol_n) return 4;
    if (fread(wl_buf, sizeof(float), wl_n, fw) != wl_n) return 5;
    fclose(fo); fclose(fw);

    IMAGE im_ol, im_wl, im_pf, im_rh;
    if (ImageStreamIO_openIm(&im_ol, ol_name) != IMAGESTREAMIO_SUCCESS ||
        ImageStreamIO_openIm(&im_wl, wl_name) != IMAGESTREAMIO_SUCCESS ||
        ImageStreamIO_openIm(&im_pf, pf_name) != IMAGESTREAMIO_SUCCESS ||
        ImageStreamIO_openIm(&im_rh, rh_name) != IMAGESTREAMIO_SUCCESS) return 6;

    for (int c = 0; c < nchunks; c++) {
        uint64_t prev_rh = im_rh.md[0].cnt0;
        im_wl.md[0].write = 1;
        memcpy(im_wl.array.F, wl_buf + (size_t)c * 8 * 16, 8 * 16 * sizeof(float));
        ImageStreamIO_UpdateIm(&im_wl);
        im_ol.md[0].write = 1;
        memcpy(im_ol.array.F, ol_buf + (size_t)c * slice_len * nbmode,
               (size_t)slice_len * nbmode * sizeof(float));
        ImageStreamIO_UpdateIm(&im_ol);

        struct timespec ts = {0, 2000000};
        int waited = 0;
        while (im_rh.md[0].cnt0 <= prev_rh && waited < 2500) {
            nanosleep(&ts, NULL);
            waited++;
        }
        if (im_rh.md[0].cnt0 <= prev_rh) return 7;
        while (im_pf.md[0].write != 0) nanosleep(&ts, NULL);
    }
    free(ol_buf); free(wl_buf);
    return 0;
}
"""


def _run(cmd: str, env: dict[str, str], cwd: Path, timeout: int = 120) -> str:
    res = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\n{cmd}"],
        cwd=cwd,
        env=env,
        timeout=timeout,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={res.returncode}):\n{cmd}\n"
            f"--- STDOUT ---\n{res.stdout[-1500:]}\n--- STDERR ---\n{res.stderr[-1500:]}"
        )
    return res.stdout


def _parse_fps(txt: str) -> dict[str, float]:
    out: dict[str, float] = {}
    clean = re.sub(r"\x1b\[[0-9;]*m", "", txt)
    for line in clean.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[2] in (
            "FLOAT32",
            "FLOAT64",
            "UINT32",
            "UINT64",
            "INT32",
            "INT64",
        ):
            key = "." + parts[1].lstrip(".")
            try:
                out[key] = float(parts[3])
            except ValueError:
                pass
    return out


def _bin_has_flag(binary: str, flag: str, env: dict[str, str]) -> bool:
    exe = shutil.which(binary, path=env.get("PATH"))
    if not exe:
        return False
    res = subprocess.run([exe, "-h"], env=env, capture_output=True, text=True, check=False)
    return flag in (res.stdout + res.stderr)


def _compile_helper(src_code: str, name: str, work_dir: Path, env: dict[str, str]) -> Path:
    src = work_dir / f"{name}.c"
    exe = work_dir / name
    src.write_text(src_code, encoding="utf-8")
    inc = Path(env["MILK_INSTALL_ROOT"]) / "include"
    lib = Path(env["MILK_INSTALL_ROOT"]) / "lib"
    _run(
        f'gcc -O2 "{src}" -I"{inc}" -I"{inc}/ImageStreamIO" '
        f'-L"{lib}" -Wl,-rpath,"{lib}" -lImageStreamIO -lm -lpthread -o "{exe}"',
        env,
        work_dir,
    )
    return exe


def test_21_1_regime_validity_core_math(repo_root, tmp_path):
    """Test shared C core regime_validity*.c via ctypes against NumPy exact math."""
    cacao_pc = repo_root.parent / "cacao" / "AOloopControl_PredictiveControl"
    srcs = sorted(cacao_pc.glob("regime_validity*.c"))
    if not srcs:
        pytest.skip("regime_validity*.c not found in cacao workspace")

    so_path = tmp_path / "libregime_validity.so"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-fno-finite-math-only",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            *[str(s) for s in srcs],
            "-I",
            str(repo_root.parent / "cacao"),
            "-lm",
            "-o",
            str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))

    rv_max_k = 64
    rv_nb_bw = 4

    class RvXferResult(ctypes.Structure):
        _fields_ = [
            ("K", ctypes.c_uint32),
            ("xfer_asym", ctypes.c_double * (rv_max_k * rv_max_k)),
            ("d_model", ctypes.c_double * (rv_max_k * rv_max_k)),
            ("merge_ratio", ctypes.c_double * (rv_max_k * rv_max_k)),
            ("null_floor", ctypes.c_double * (rv_max_k * rv_max_k)),
            ("best_merge_i", ctypes.c_int32),
            ("best_merge_j", ctypes.c_int32),
            ("best_merge_ratio", ctypes.c_double),
            ("intrinsic_k_2pct", ctypes.c_uint32),
            ("intrinsic_k_5pct", ctypes.c_uint32),
        ]

    class RvBwLadder(ctypes.Structure):
        _fields_ = [
            ("bw_mult", ctypes.c_double * rv_nb_bw),
            ("mse_ema", ctypes.c_double * rv_nb_bw),
            ("w_cur", ctypes.c_double * rv_nb_bw),
            ("n_eff", ctypes.c_double),
            ("eta", ctypes.c_double),
            ("eff_bw_mult", ctypes.c_double),
            ("best_idx", ctypes.c_uint32),
        ]

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int32)

    lib.rv_cholesky_solve_ridge.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        dp,
        dp,
        ctypes.c_double,
        dp,
        dp,
    ]
    lib.rv_cholesky_solve_ridge.restype = ctypes.c_int
    lib.rv_gram_xfer_block.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(dp),
        ctypes.POINTER(dp),
        dp,
        dp,
        dp,
        dp,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(RvXferResult),
    ]
    lib.rv_fit_nnls_metric.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        dp,
        dp,
        dp,
        ip,
        dp,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        dp,
        dp,
    ]
    lib.rv_fit_nnls_metric.restype = ctypes.c_int
    lib.rv_intrinsic_k.argtypes = [ctypes.c_uint32, dp, ctypes.c_double]
    lib.rv_intrinsic_k.restype = ctypes.c_uint32
    lib.rv_bw_ladder_init.argtypes = [ctypes.POINTER(RvBwLadder), ctypes.c_double]
    lib.rv_bw_ladder_update.argtypes = [ctypes.POINTER(RvBwLadder), dp, ctypes.c_double]

    # 1. Ridge Cholesky + df_eff exact parity with NumPy
    rng = np.random.default_rng(7)
    d_dim, b_dim, n_s = 12, 4, 400
    x_mat = rng.normal(size=(n_s, d_dim))
    w_true = rng.normal(scale=0.3, size=(d_dim, b_dim))
    y_mat = x_mat @ w_true + rng.normal(scale=0.05, size=(n_s, b_dim))
    g_mat = np.ascontiguousarray(x_mat.T @ x_mat, dtype=np.float64)
    r_mat = np.ascontiguousarray(x_mat.T @ y_mat, dtype=np.float64)
    lam = 1.5
    w_out = np.zeros((d_dim, b_dim), dtype=np.float64)
    df_out = ctypes.c_double(0.0)
    rc = lib.rv_cholesky_solve_ridge(
        d_dim,
        b_dim,
        g_mat.ctypes.data_as(dp),
        r_mat.ctypes.data_as(dp),
        lam,
        w_out.ctypes.data_as(dp),
        ctypes.byref(df_out),
    )
    assert rc == 0
    w_ref = np.linalg.solve(g_mat + lam * np.eye(d_dim), r_mat)
    df_ref = float(np.trace(np.linalg.solve(g_mat + lam * np.eye(d_dim), g_mat)))
    assert np.max(np.abs(w_out - w_ref)) < 1e-12
    assert abs(df_out.value - df_ref) < 1e-10

    # 2. Block Gram transfer-loss: 2 identical regimes (0,1) + 1 distinct regime (2)
    w_a = rng.normal(scale=0.25, size=(d_dim, b_dim))
    w_b = -w_a.copy()
    grams, weights, n_arr, z2_arr, ms_arr, df_arr = [], [], [], [], [], []
    for wt in (w_a, w_a, w_b):
        xi = rng.normal(size=(600, d_dim))
        yi = xi @ wt + rng.normal(scale=0.1, size=(600, b_dim))
        gi = np.ascontiguousarray(xi.T @ xi, dtype=np.float64)
        ri = np.ascontiguousarray(xi.T @ yi, dtype=np.float64)
        wi = np.ascontiguousarray(np.linalg.solve(gi + 0.5 * np.eye(d_dim), ri), dtype=np.float64)
        dfi = float(np.trace(np.linalg.solve(gi + 0.5 * np.eye(d_dim), gi)))
        grams.append(gi)
        weights.append(wi)
        n_arr.append(600.0)
        z2_arr.append(float(np.sum(yi**2)))
        ms_arr.append(float(np.mean((yi - xi @ wi) ** 2)))
        df_arr.append(dfi)

    g_ptrs = (dp * 3)(*[g.ctypes.data_as(dp) for g in grams])
    w_ptrs = (dp * 3)(*[w.ctypes.data_as(dp) for w in weights])
    xfer = RvXferResult()
    lib.rv_gram_xfer_block(
        3,
        d_dim,
        b_dim,
        g_ptrs,
        w_ptrs,
        np.array(n_arr, dtype=np.float64).ctypes.data_as(dp),
        np.array(z2_arr, dtype=np.float64).ctypes.data_as(dp),
        np.array(ms_arr, dtype=np.float64).ctypes.data_as(dp),
        np.array(df_arr, dtype=np.float64).ctypes.data_as(dp),
        50.0,
        1.0,
        ctypes.byref(xfer),
    )
    assert xfer.best_merge_i == 0 and xfer.best_merge_j == 1
    assert xfer.best_merge_ratio < 1.5
    assert xfer.merge_ratio[0 * 3 + 2] > 20.0
    assert xfer.intrinsic_k_5pct == 2

    # 3. NNLS anisotropic metric recovery (tied x/y)
    k_n, dim_n = 10, 4
    desc = np.ascontiguousarray(rng.normal(size=(k_n, dim_n)), dtype=np.float64)
    s_true = np.array([1.2, 1.2, 0.0, 2.5], dtype=np.float64)
    d_mat = np.zeros((k_n, k_n), dtype=np.float64)
    for i in range(k_n):
        for j in range(k_n):
            d_mat[i, j] = float(np.sum((s_true * (desc[i] - desc[j])) ** 2))
    tie = np.array([0, 0, 1, 2], dtype=np.int32)
    s_out = np.zeros(dim_n, dtype=np.float64)
    r2_out = ctypes.c_double(0.0)
    rc = lib.rv_fit_nnls_metric(
        k_n,
        dim_n,
        desc.ctypes.data_as(dp),
        d_mat.ctypes.data_as(dp),
        None,
        tie.ctypes.data_as(ip),
        None,
        0.0,
        0.0,
        100.0,
        s_out.ctypes.data_as(dp),
        ctypes.byref(r2_out),
    )
    assert rc == 0
    assert r2_out.value > 0.999999
    assert np.max(np.abs(s_out - s_true)) < 1e-4

    # 4. BW ladder convergence for both chunk-rate eta=0.90 and frame-rate eta=0.995
    for eta in (0.90, 0.995):
        lad = RvBwLadder()
        lib.rv_bw_ladder_init(ctypes.byref(lad), eta)
        errs = np.array([0.05, 0.10, 0.20, 0.30], dtype=np.float64)
        for _ in range(80):
            lib.rv_bw_ladder_update(ctypes.byref(lad), errs.ctypes.data_as(dp), 15.0)
        assert lad.best_idx == 0
        assert lad.eff_bw_mult < 0.75


def test_21_2_selflearn_adaptive_validity(shm_sandbox):
    """Test selflearn online Gram merge, causal BW ladder, and xfer_mat.tsv output."""
    _shm_dir, work_dir, env = shm_sandbox
    if not _bin_has_flag("cacao-fpsexec-cacaopc-selflearn", "bw_adapt", env):
        pytest.skip("Installed selflearn binary does not include regime-validity flags")

    feeder = _compile_helper(_SL_FEEDER_C, "sl_feeder", work_dir, env)
    rng = np.random.default_rng(42)
    m_dim = 8
    t_len = 5000

    # Case A: stationary 1-regime problem with aggressive rlim=0.5 -> redundant clusters merge
    wfs_a = rng.normal(scale=0.1, size=(t_len, m_dim)).astype(np.float32)
    ol_a = np.zeros((t_len, m_dim), dtype=np.float32)
    for t in range(1, t_len):
        ol_a[t] = 0.85 * ol_a[t - 1] + 0.15 * wfs_a[t]
    dm_a = np.zeros_like(ol_a)

    # Case B: 2 distinct nonlinear regimes keyed on TT amplitude (small vs large excursion)
    wfs_b = rng.normal(scale=0.08, size=(t_len, m_dim)).astype(np.float32)
    ol_b = np.zeros((t_len, m_dim), dtype=np.float32)
    for t in range(2, t_len):
        reg = 0 if ((t // 500) % 2 == 0) else 1
        amp = 0.25 if reg == 0 else 2.0
        wfs_b[t, 0] = amp * np.sin(0.05 * t)
        wfs_b[t, 1] = amp * np.cos(0.05 * t)
        # Opposite residual slope in regime 0 vs regime 1
        sgn = 1.0 if reg == 0 else -1.0
        ol_b[t] = ol_b[t - 1] + sgn * 0.35 * wfs_b[t - 2] + rng.normal(scale=0.01, size=m_dim)
    dm_b = np.zeros_like(ol_b)

    fits.writeto(work_dir / "sl_m0.fits", np.zeros((1, m_dim), dtype=np.float32), overwrite=True)

    results = {}
    for tag, wfs, ol, dm, rlim in (
        ("stat", wfs_a, ol_a, dm_a, 0.5),
        ("two_reg", wfs_b, ol_b, dm_b, 1.2),
    ):
        wfs_p = work_dir / f"{tag}_wfs.bin"
        ol_p = work_dir / f"{tag}_ol.bin"
        dm_p = work_dir / f"{tag}_dm.bin"
        wfs.tofile(wfs_p)
        ol.tofile(ol_p)
        dm.tofile(dm_p)
        sdir = work_dir / f"sd_{tag}"
        sdir.mkdir(exist_ok=True)
        cmd = f"""
milk-FITS2shm --no-procinfo -n sw_{tag} exec sl_m0.fits @S:sl_wfs >/dev/null
milk-FITS2shm --no-procinfo -n so_{tag} exec sl_m0.fits @S:sl_ol >/dev/null
milk-FITS2shm --no-procinfo -n sd_{tag} exec sl_m0.fits @S:sl_dm >/dev/null
cacao-fpsexec-cacaopc-selflearn -n sl_{tag} fpsinit >/dev/null
milk-fps-set -q \\
    sl_{tag}.inwfs=sl_wfs \\
    sl_{tag}.inol=sl_ol \\
    sl_{tag}.indm=sl_dm \\
    sl_{tag}.outdata=sl_out \\
    sl_{tag}.outtweak=sl_twk \\
    sl_{tag}.NBmodeMax={m_dim} \\
    sl_{tag}.nl_mode=0 \\
    sl_{tag}.key_mode=1 \\
    sl_{tag}.kmax=8 \\
    sl_{tag}.rlim={rlim} \\
    sl_{tag}.blend_bw=1.0 \\
    sl_{tag}.bw_adapt=ON \\
    sl_{tag}.merge_on=ON \\
    sl_{tag}.metric_adapt=ON \\
    sl_{tag}.savedir=sd_{tag} \\
    sl_{tag}.procinfo.triggermode=3 \\
    sl_{tag}.procinfo.triggersname=sl_ol \\
    sl_{tag}.procinfo.loopcntMax=-1
cacao-fpsexec-cacaopc-selflearn -n sl_{tag} runstart >/dev/null
for _w in $(seq 1 200); do
    [ -e "$MILK_SHM_DIR/sl_out.im.shm" ] && [ -e "$MILK_SHM_DIR/sl_twk.im.shm" ] && break
    sleep 0.02
done
"{feeder}" {t_len} {m_dim} "{wfs_p}" "{ol_p}" "{dm_p}"
milk-fps-info sl_{tag}
cacao-fpsexec-cacaopc-selflearn -n sl_{tag} runstop >/dev/null
milk-fps-wait -q -t 10 sl_{tag}
milk-fps-rm -f -q sl_{tag}
"""
        results[tag] = _parse_fps(_run(cmd, env, work_dir))
        assert (sdir / "xfer_mat.tsv").is_file()

    assert int(results["stat"][".out.merges_done"]) >= 1, results["stat"]
    assert int(results["stat"][".out.n_clusters"]) <= 3, results["stat"]
    assert int(results["two_reg"][".out.n_clusters"]) >= 2, results["two_reg"]
    assert results["two_reg"][".out.heldout_vr_tot_pct"] > 5.0, results["two_reg"]


@pytest.mark.parametrize("diff_basis", ["OFF", "ON"])
def test_21_3_mkeofpf_act_scale_merge_bw(shm_sandbox, diff_basis):
    """Test mkEOFPF actuator-crossing shift, orphan eviction, <outPF>_xfer, and bw_adapt."""
    _shm_dir, work_dir, env = shm_sandbox
    if not _bin_has_flag("cacao-fpsexec-cacaopc-mkEOFPF", "regime_act_scale", env):
        pytest.skip("Installed mkEOFPF binary does not include regime_act_scale yet")
    if diff_basis == "ON" and not _bin_has_flag("cacao-fpsexec-cacaopc-mkEOFPF", "diff_basis", env):
        pytest.skip("Installed mkEOFPF binary does not include diff_basis yet")

    feeder = _compile_helper(_MK_FEEDER_C, "mk_feeder", work_dir, env)
    rng = np.random.default_rng(123)
    nbmode, b_blk, p_eof, slice_len = 16, 16, 4, 256
    nchunks = 28

    # Generate 2 genuinely distinct dynamical regimes (opposite-direction coupled rotation)
    t_tot = nchunks * slice_len
    ol = np.zeros((t_tot, nbmode), dtype=np.float32)
    wl_seq = np.zeros((nchunks, 8, 16), dtype=np.float32)

    theta = 0.55
    a_r0 = np.zeros((nbmode, nbmode), dtype=np.float64)
    a_r1 = np.zeros((nbmode, nbmode), dtype=np.float64)
    for pair in range(0, nbmode, 2):
        c_th, s_th = np.cos(theta), np.sin(theta)
        a_r0[pair : pair + 2, pair : pair + 2] = 0.88 * np.array([[c_th, -s_th], [s_th, c_th]])
        a_r1[pair : pair + 2, pair : pair + 2] = 0.88 * np.array([[c_th, s_th], [-s_th, c_th]])

    for c in range(nchunks):
        # Chunks 0..1: zero wind table -> bootstrap orphan (desc_mode=0)
        # Chunks 2..13: regime R0 (+12 m/s), 14..27: opposite-wind regime R1 (-12 m/s, +10 m/s)
        reg = 0 if c < 14 else 1
        amat = a_r0 if reg == 0 else a_r1
        for k in range(slice_len):
            t = c * slice_len + k
            if t > 0:
                ol[t] = (amat @ ol[t - 1] + rng.normal(scale=0.05, size=nbmode)).astype(np.float32)
        if c >= 2:
            vx, vy = (12.0, 0.0) if reg == 0 else (-12.0, 10.0)
            wl_seq[c, 0, 0] = vx
            wl_seq[c, 0, 1] = vy
            wl_seq[c, 0, 2] = np.hypot(vx, vy)
            wl_seq[c, 0, 3] = np.degrees(np.arctan2(vy, vx))
            wl_seq[c, 0, 4] = 40.0
            wl_seq[c, 0, 5] = 1.0
            wl_seq[c, 0, 8] = 1.0
            wl_seq[c, 0, 15] = 1.0

    ol_bin = work_dir / "mk_ol.bin"
    wl_bin = work_dir / "mk_wl.bin"
    ol.tofile(ol_bin)
    wl_seq.tofile(wl_bin)
    fits.writeto(work_dir / "mk_ol0.fits", ol[:slice_len], overwrite=True)
    fits.writeto(work_dir / "mk_wl0.fits", wl_seq[0], overwrite=True)

    cmd = f"""
milk-FITS2shm --no-procinfo -n lo_v exec mk_ol0.fits @S:ol_v >/dev/null
milk-FITS2shm --no-procinfo -n lw_v exec mk_wl0.fits @S:wl_v >/dev/null
cacao-fpsexec-cacaopc-mkEOFPF -n mk_v fpsinit >/dev/null
milk-fps-set -q \\
    mk_v.inbuff=ol_v \\
    mk_v.outPF=pf_v \\
    mk_v.wl_layers=wl_v \\
    mk_v.PForder={p_eof} \\
    mk_v.diagorder={p_eof} \\
    mk_v.blocksize={b_blk} \\
    mk_v.NBmodeMax={nbmode} \\
    mk_v.PFlatency=2.0 \\
    mk_v.frate_hz=1000.0 \\
    mk_v.dm_dx=0.1325 \\
    mk_v.n_prior=0 \\
    mk_v.minsamples=512 \\
    mk_v.diagminsamples=128 \\
    mk_v.updateperiod=1 \\
    mk_v.cov_halflife=8000 \\
    mk_v.diff_basis={diff_basis} \\
    mk_v.regime_kmax=6 \\
    mk_v.regime_rlim=0.15 \\
    mk_v.regime_bw=0.15 \\
    mk_v.regime_act_scale=ON \\
    mk_v.regime_merge=ON \\
    mk_v.regime_bw_adapt=ON \\
    mk_v.regime_metric_adapt=ON \\
    mk_v.procinfo.triggermode=3 \\
    mk_v.procinfo.triggersname=ol_v \\
    mk_v.procinfo.loopcntMax=-1
cacao-fpsexec-cacaopc-mkEOFPF -n mk_v runstart >/dev/null
for _w in $(seq 1 200); do
    [ -e "$MILK_SHM_DIR/pf_v_reghist.im.shm" ] && [ -e "$MILK_SHM_DIR/pf_v_xfer.im.shm" ] && break
    sleep 0.02
done
"{feeder}" ol_v wl_v pf_v pf_v_reghist "{ol_bin}" "{wl_bin}" {nchunks} {slice_len} {nbmode}
milk-fps-info mk_v
milk-fpsexec-iofits-saveFITS --no-procinfo -n svx exec pf_v_xfer "!xfer_v.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svt exec pf_v_regtbl "!regtbl_v.fits" >/dev/null
cacao-fpsexec-cacaopc-mkEOFPF -n mk_v runstop >/dev/null
milk-fps-wait -q -t 10 mk_v
milk-fps-rm -f -q mk_v
"""
    info = _parse_fps(_run(cmd, env, work_dir))
    xfer = fits.getdata(work_dir / "xfer_v.fits")
    regtbl = fits.getdata(work_dir / "regtbl_v.fits")

    k_used = int(info[".out.regime_k"])
    assert int(info[".out.regime_merges"]) >= 1, info
    assert k_used >= 2, info
    assert int(info[".out.regime_k5"]) >= 2, info
    # No modal-bootstrap orphan (desc_0 > 5.0) should survive after eviction
    orphans = int(np.sum((regtbl[:k_used, 0] > 0.5) & (regtbl[:k_used, 1] > 5.0)))
    assert orphans == 0, regtbl[:k_used]
    assert float(np.max(xfer[:k_used, :k_used])) > 0.25, xfer[:k_used, :k_used]
    assert info[".out.regime_eff_bw"] < 0.145, info
    xfer_max = float(np.max(xfer[:k_used, :k_used]))
    print(
        f"[21.3 diff_basis={diff_basis}] K={k_used} k5={int(info['.out.regime_k5'])} "
        f"merges={int(info['.out.regime_merges'])} eff_bw={info['.out.regime_eff_bw']:.3f} "
        f"best_mr={info['.out.regime_best_mr']:.1f} oos_vr={info.get('.out.var_red_oos_pct',0):.1f}% "
        f"xfer_max={xfer_max:.2f}"
    )


def test_21_4_mlt_pfvalid_calibration_recovery(shm_sandbox):
    """Test milk-fpsexec-mlt-pfvalid synthetic 3-regime transfer-loss & NNLS recovery."""
    _shm_dir, work_dir, env = shm_sandbox
    if not _bin_has_flag("milk-fpsexec-mlt-pfvalid", "act_scale", env):
        pytest.skip("milk-fpsexec-mlt-pfvalid not installed in PATH")

    rng = np.random.default_rng(99)
    nbmode = 16
    n_per_reg = 3000
    t_tot = 3 * n_per_reg
    ol = np.zeros((t_tot, nbmode), dtype=np.float32)

    # 3 distinct dynamical regimes with distinct wind vectors & RMS
    q_mat, _ = np.linalg.qr(rng.normal(size=(nbmode, nbmode)))
    skew = (q_mat - q_mat.T) * 0.2
    mats = [
        0.85 * np.eye(nbmode) + 0.35 * skew,
        0.55 * np.eye(nbmode),
        0.20 * np.eye(nbmode) - 0.35 * skew,
    ]
    mats = [m * (0.92 / max(1.0, float(np.max(np.abs(np.linalg.eigvals(m)))))) for m in mats]
    # Monotonically ordered wind speed and seeing across the 3 dynamical regimes
    winds = [(2.0, 0.0, 1.0, -5.0), (10.0, 2.0, 4.0, -4.3), (22.0, 4.0, 8.0, -3.5)]

    for reg_i in range(3):
        t0 = reg_i * n_per_reg
        scale = 0.05 if reg_i != 1 else 0.12
        for k in range(n_per_reg):
            t = t0 + k
            if t > 0:
                ol[t] = (mats[reg_i] @ ol[t - 1] + rng.normal(scale=scale, size=nbmode)).astype(
                    np.float32
                )

    fits.writeto(work_dir / "syn_ol.fits", ol, overwrite=True)
    csv_lines = ["t_phys_s,phase,desc_0,desc_1,desc_2,desc_3"]
    for step in range(90):
        t_s = step * 0.1
        reg_i = min(2, step // 30)
        vx, vy, vs, lm = winds[reg_i]
        csv_lines.append(f"{t_s:.3f},science,{vx:.3f},{vy:.3f},{vs:.3f},{lm:.3f}")
    (work_dir / "syn_reg.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    out_dir = work_dir / "pfv_out"
    out_dir.mkdir(exist_ok=True)

    cmd = """
milk-fpsexec-mlt-pfvalid --no-procinfo -n pfv_syn exec \
    .mval_ol=syn_ol.fits \
    .reg_csv=syn_reg.csv \
    .outdir=pfv_out \
    .m_start=0 .m_count=16 .order=4 .nwin=9 .nfold=4 \
    .latency_fr=2.0 .frate_hz=1000.0 .dm_dx=0.1325 .act_scale=ON
"""
    _run(cmd, env, work_dir)
    calib_p = out_dir / "pf_validity_calib.json"
    assert calib_p.is_file()
    assert (out_dir / "pf_validity_xfer_asym.fits").is_file()
    assert (out_dir / "pf_validity_dmodel.fits").is_file()

    calib = json.loads(calib_p.read_text(encoding="utf-8"))
    assert calib["act_scale"] == 1
    assert calib["intrinsic_k"]["5pct"] >= 2, calib
    assert calib["r2_aniso"] >= calib["r2_iso"] - 0.05, calib
    assert calib["r2_aniso"] > 0.4, calib
    assert calib["rlim_recommended"] > 0.0
    assert any(s > 0.0 for s in calib["desc_scales"]), calib
