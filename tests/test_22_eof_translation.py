# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end tests for block-free [Self, Dx, Dy] translation-basis EOF predictive control.

Covers:
  22.1  RKHS analytical continuation (Dx, Dy) behind spiders & central obstruction,
        FITS cache save/load, shift-derivative accuracy, and advecting turbulence OOS VR.
  22.2  Live mkEOFPF + applyEOFPF E2E numerical exactness (trans_nlo=0 and trans_nlo=8),
        lazy SHM attach of <PFmat>_trans and <PFmat>_lo, plus EOF/MEM + EOF/REG switch.
  22.3  Slow-wind/noisy anti-overfit check and live modalopt layout compatibility.
  22.4  Real AO3k 2301-mode Stage-1 telemetry speed & OOS accuracy check (if _work present).
"""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

_COPY_INPLACE_FN = """
copy_inplace() {
    local src_fits="$1"
    local tmp_shm="$2"
    local dst_shm="$3"
    milk-FITS2shm --no-procinfo -n "ld_${tmp_shm}" exec "${src_fits}" "@S:${tmp_shm}" >/dev/null
    milk-fps-init -q "cp_${tmp_shm}" milk-fpsexec-mem-streamcopy >/dev/null
    milk-fps-set -q \\
        "cp_${tmp_shm}.in_sname=${tmp_shm}" \\
        "cp_${tmp_shm}.out_sname=${dst_shm}" \\
        "cp_${tmp_shm}.procinfo.loopcntMax=1"
    milk-fps-runstart -q "cp_${tmp_shm}"
    milk-fps-wait -q -t 10 "cp_${tmp_shm}"
    milk-fps-rm -f -q "cp_${tmp_shm}"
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
            f"--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr[-2500:]}"
        )
    return res.stdout


def _parse_fps_info(txt: str) -> dict[str, float]:
    out: dict[str, float] = {}
    clean = re.sub(r"\x1b\[[0-9;]*m", "", txt)
    for line in clean.splitlines():
        parts = line.split()
        num_types = ("FLOAT32", "FLOAT64", "UINT32", "UINT64", "INT32", "INT64")
        if len(parts) >= 4 and parts[2] in num_types:
            key = "." + parts[1].lstrip(".")
            try:
                out[key] = float(parts[3])
            except ValueError:
                pass
    return out


def _wait_cnt(shm_name: str, target_cnt: int) -> str:
    del target_cnt
    return f"milk-stream-wait -q -t 20 '{shm_name}' && sleep 0.15"


def _make_spider_pupil_and_modes(
    n_grid: int = 24, n_modes: int = 48
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 2D pupil with central obstruction + 4 spiders and orthonormal Fourier-like modes."""
    yy, xx = np.mgrid[0:n_grid, 0:n_grid]
    cx = 0.5 * (n_grid - 1)
    cy = 0.5 * (n_grid - 1)
    rx = xx - cx
    ry = yy - cy
    rr = np.hypot(rx, ry)
    r_out = 0.44 * n_grid
    r_in = 0.14 * n_grid
    spider = (np.abs(rx - ry) < 0.9) | (np.abs(rx + ry) < 0.9)
    mask = ((rr <= r_out) & (rr >= r_in) & (~spider)).astype(np.float32)

    # Low-to-mid spatial-frequency Fourier modes sorted by radial frequency
    freqs: list[tuple[float, int, int, int]] = []
    for ky in range(-5, 6):
        for kx in range(-5, 6):
            if kx == 0 and ky == 0:
                continue
            if ky < 0 or (ky == 0 and kx < 0):
                continue
            fr = float(np.hypot(kx, ky))
            freqs.append((fr, kx, ky, 0))
            freqs.append((fr, kx, ky, 1))
    freqs.sort(key=lambda t: (t[0], abs(t[1]), abs(t[2]), t[3]))

    idx = mask > 0.5
    raw_vecs = []
    for _, kx, ky, is_sin in freqs[: n_modes + 8]:
        ang = 2.0 * np.pi * (kx * rx + ky * ry) / float(n_grid)
        v = np.sin(ang) if is_sin else np.cos(ang)
        v = v[idx] - np.mean(v[idx])
        raw_vecs.append(v)

    # Modified Gram-Schmidt orthonormalization on the spider-masked pupil
    basis = []
    for v in raw_vecs:
        w = v.astype(np.float64).copy()
        for b in basis:
            w -= float(np.dot(w, b)) * b
        nrm = float(np.linalg.norm(w))
        if nrm > 1.0e-6:
            basis.append(w / nrm)
        if len(basis) >= n_modes:
            break

    cube = np.zeros((n_modes, n_grid, n_grid), dtype=np.float32)
    m_mat = np.zeros((n_modes, int(np.sum(idx))), dtype=np.float64)
    for m in range(n_modes):
        cube[m, idx] = basis[m].astype(np.float32)
        m_mat[m] = basis[m]
    return mask, cube, m_mat


def _sim_frozen_flow_modes(
    mask: np.ndarray,
    m_mat: np.ndarray,
    n_frames: int,
    vx_act: float,
    vy_act: float,
    noise_std: float = 0.02,
    seed: int = 7,
) -> np.ndarray:
    """Simulate advecting von Karman turbulence projected onto pupil modes."""
    rng = np.random.default_rng(seed)
    n_grid = mask.shape[0]
    nf = 128
    f1 = np.fft.fftfreq(nf)
    fx, fy = np.meshgrid(f1, f1)
    fr2 = fx * fx + fy * fy
    psd = np.power(fr2 + (1.0 / 64.0) ** 2, -11.0 / 12.0) * np.exp(
        -np.power(np.sqrt(fr2) / 0.35, 6)
    )
    psd[0, 0] = 0.0
    scr_f = (rng.normal(size=(nf, nf)) + 1j * rng.normal(size=(nf, nf))) * psd
    scr0 = np.fft.ifft2(scr_f).real
    scr_f *= 1.0 / (np.std(scr0) + 1.0e-12)

    idx = mask > 0.5
    n_modes = m_mat.shape[0]
    out = np.empty((n_frames, n_modes), dtype=np.float32)
    for t in range(n_frames):
        phase = np.exp(-2j * np.pi * (fx * (vx_act * t) + fy * (vy_act * t)))
        scr = np.fft.ifft2(scr_f * phase).real[:n_grid, :n_grid]
        v = scr[idx]
        v = v - np.mean(v)
        out[t] = (m_mat @ v).astype(np.float32)
    if noise_std > 0.0:
        out += rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return out


def _apply_sparse_trans_py(
    ops_cube: np.ndarray, a_seq: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reference Python sparse (Dx, Dy) application from [3, M, K] cube."""
    col_idx = np.rint(ops_cube[0]).astype(np.int64)
    dx_w = ops_cube[1].astype(np.float64)
    dy_w = ops_cube[2].astype(np.float64)
    t_len, n_modes = a_seq.shape
    m_ops = col_idx.shape[0]
    gx = np.zeros((t_len, n_modes), dtype=np.float64)
    gy = np.zeros((t_len, n_modes), dtype=np.float64)
    a64 = a_seq.astype(np.float64)
    for m in range(min(m_ops, n_modes)):
        cols = col_idx[m]
        gx[:, m] = a64[:, cols] @ dx_w[m]
        gy[:, m] = a64[:, cols] @ dy_w[m]
    return gx, gy


def test_22_1_rkhs_translation_ops_and_advection_vr(shm_sandbox):
    """22.1: RKHS (Dx, Dy) behind spiders + FITS cache + strong advecting OOS VR vs Self-only."""
    _shm_dir, work_dir, env = shm_sandbox
    n_grid, n_modes, p_ord, k_sp, n_lo = 24, 48, 8, 32, 8
    mask, dm_cube, m_mat = _make_spider_pupil_and_modes(n_grid, n_modes)
    fits.writeto(work_dir / "dmmask.fits", mask, overwrite=True)
    fits.writeto(work_dir / "dmmodes.fits", dm_cube, overwrite=True)

    nsl = 256
    n_chunks = 6
    seq = _sim_frozen_flow_modes(mask, m_mat, nsl * n_chunks, vx_act=0.22, vy_act=-0.11, seed=11)
    for i in range(n_chunks):
        fits.writeto(work_dir / f"s{i}.fits", seq[i * nsl : (i + 1) * nsl], overwrite=True)

    # Run translation-mode mkEOFPF and save ops cache; also run diagonal-only (B=1) baseline
    cmd = f"""
{_COPY_INPLACE_FN}
milk-FITS2shm --no-procinfo -n l0 exec s0.fits @S:ol_t1 >/dev/null
milk-fps-init -q mk_t1 cacao-fpsexec-cacaopc-mkEOFPF
milk-fps-set -q \\
    mk_t1.inbuff=ol_t1 \\
    mk_t1.outPF=pf_t1 \\
    mk_t1.PForder={p_ord} \\
    mk_t1.diagorder={p_ord} \\
    mk_t1.blocksize=16 \\
    mk_t1.PFlatency=2.0 \\
    mk_t1.NBtrain=2048 \\
    mk_t1.diagminsamples=128 \\
    mk_t1.minsamples=384 \\
    mk_t1.updateperiod=1 \\
    mk_t1.reglambda=1e-3 \\
    mk_t1.maxnorm2=3.0 \\
    mk_t1.dmmodes={work_dir}/dmmodes.fits \\
    mk_t1.trans_dmmask={work_dir}/dmmask.fits \\
    mk_t1.trans_ops={work_dir}/ops_cache.fits \\
    mk_t1.trans_mode=ON \\
    mk_t1.trans_k={k_sp} \\
    mk_t1.trans_nlo={n_lo} \\
    mk_t1.trans_lo_perp=15.0 \\
    mk_t1.gram_halflife=4096 \\
    mk_t1.procinfo.triggermode=3 \\
    mk_t1.procinfo.triggersname=ol_t1 \\
    mk_t1.procinfo.loopcntMax=-1
milk-fps-runstart -q mk_t1
{_wait_cnt("pf_t1_trans", 1)}
for i in 0 1 2 3 4 5; do
    copy_inplace "s${{i}}.fits" "tmp_t1_${{i}}" ol_t1
    sleep 0.12
done
milk-fps-info mk_t1 > mk_t1.info
milk-fps-runstop -q mk_t1
milk-fps-wait -q -t 10 mk_t1
milk-fpsexec-iofits-saveFITS --no-procinfo -n sv1 exec pf_t1 "!pf_t1.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n sv2 exec pf_t1_trans "!pf_t1_trans.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n sv3 exec pf_t1_lo "!pf_t1_lo.fits" >/dev/null
milk-fps-rm -f -q mk_t1

# Diagonal-only (B=1, trans_mode=OFF) baseline for comparison
milk-FITS2shm --no-procinfo -n l0d exec s0.fits @S:ol_d1 >/dev/null
milk-fps-init -q mk_d1 cacao-fpsexec-cacaopc-mkEOFPF
milk-fps-set -q \\
    mk_d1.inbuff=ol_d1 \\
    mk_d1.outPF=pf_d1 \\
    mk_d1.PForder={p_ord} \\
    mk_d1.diagorder={p_ord} \\
    mk_d1.blocksize=1 \\
    mk_d1.PFlatency=2.0 \\
    mk_d1.NBtrain=2048 \\
    mk_d1.diagminsamples=128 \\
    mk_d1.minsamples=384 \\
    mk_d1.updateperiod=1 \\
    mk_d1.reglambda=1e-3 \\
    mk_d1.diff_basis=ON \\
    mk_d1.trans_mode=OFF \\
    mk_d1.procinfo.triggermode=3 \\
    mk_d1.procinfo.triggersname=ol_d1 \\
    mk_d1.procinfo.loopcntMax=-1
milk-fps-runstart -q mk_d1
sleep 0.1
for i in 0 1 2 3 4 5; do
    copy_inplace "s${{i}}.fits" "tmp_d1_${{i}}" ol_d1
    sleep 0.10
done
milk-fps-info mk_d1 > mk_d1.info
milk-fps-runstop -q mk_d1
milk-fps-wait -q -t 10 mk_d1
milk-fps-rm -f -q mk_d1
"""
    _run(cmd, env, work_dir)

    info_t = _parse_fps_info((work_dir / "mk_t1.info").read_text(encoding="utf-8"))
    info_d = _parse_fps_info((work_dir / "mk_d1.info").read_text(encoding="utf-8"))
    assert info_t[".out.trans_active"] == 1.0, info_t
    assert info_t[".out.eof_active"] == 2.0, info_t
    assert info_t[".out.n_eof_updates"] >= 2.0, info_t

    pf_mat = fits.getdata(work_dir / "pf_t1.fits")
    ops_shm = fits.getdata(work_dir / "pf_t1_trans.fits")
    ops_cache = fits.getdata(work_dir / "ops_cache.fits")
    pf_lo = fits.getdata(work_dir / "pf_t1_lo.fits")

    assert pf_mat.shape == (n_modes, 3 * p_ord)
    assert ops_shm.shape == (3, n_modes, k_sp)
    assert pf_lo.shape == (n_lo, n_lo * p_ord)
    assert np.all(np.isfinite(pf_mat))
    assert np.all(np.isfinite(ops_shm))
    assert np.all(np.isfinite(pf_lo))
    assert np.allclose(ops_shm, ops_cache, atol=0.0)

    # Verify ascending sorted columns, no self index m, and zero diagonal in pf_lo
    cols = np.rint(ops_shm[0]).astype(np.int64)
    for m in range(n_modes):
        assert np.all(np.diff(cols[m]) > 0), f"Non-ascending cols on mode {m}"
        assert m not in cols[m], f"Self column present in Dx/Dy on mode {m}"
    for m in range(n_lo):
        for k in range(p_ord):
            assert pf_lo[m, k * n_lo + m] == 0.0

    # Verify RKHS shift derivative physics: a(t+1) - a(t) ~= -(vx*Dx + vy*Dy) a(t) on noiseless
    clean = _sim_frozen_flow_modes(
        mask, m_mat, 40, vx_act=0.15, vy_act=-0.08, noise_std=0.0, seed=9
    )
    gx_c, gy_c = _apply_sparse_trans_py(ops_shm, clean[:-1])
    da_true = clean[1:].astype(np.float64) - clean[:-1].astype(np.float64)
    da_pred = -0.15 * gx_c - (-0.08) * gy_c
    r2_shift = 1.0 - float(np.sum((da_true - da_pred) ** 2) / np.sum(da_true**2))
    assert r2_shift > 0.75, f"RKHS shift derivative R^2 too low behind spiders: {r2_shift:.3f}"

    # Verify translation EOF achieves strong OOS VR and decisively beats Self-only diagonal AR
    vr_trans = info_t[".out.var_red_oos_pct"]
    vr_diag = info_d[".out.var_red_oos_pct"]
    assert vr_trans > 60.0, f"Expected strong trans OOS VR (>60%), got {vr_trans:.2f}%"
    assert vr_trans > vr_diag + 8.0, (
        f"Expected trans ({vr_trans:.2f}%) to beat diag AR ({vr_diag:.2f}%) by >8 pp"
    )
    assert info_t[".out.overfit_ratio"] < 1.20, info_t


@pytest.mark.parametrize("n_lo", [0, 8])
def test_22_2_applyeofpf_exactness_and_regime_switch(shm_sandbox, n_lo: int):
    """22.2: Live mkEOFPF + applyEOFPF exact float32 match (n_lo=0 and 8) + EOF/REG switch."""
    _shm_dir, work_dir, env = shm_sandbox
    n_grid, n_modes, p_ord, k_sp = 24, 48, 8, 28
    mask, dm_cube, m_mat = _make_spider_pupil_and_modes(n_grid, n_modes)
    fits.writeto(work_dir / "dmmask.fits", mask, overwrite=True)
    fits.writeto(work_dir / "dmmodes.fits", dm_cube, overwrite=True)

    nsl = 256
    # Regime A (vx=+0.22, vy=0), then Regime B (vx=0, vy=+0.22) via external descriptor
    seq_a = _sim_frozen_flow_modes(mask, m_mat, nsl * 3, vx_act=0.22, vy_act=0.0, seed=21)
    seq_b = _sim_frozen_flow_modes(mask, m_mat, nsl * 3, vx_act=0.0, vy_act=0.22, seed=22)
    chunks = [seq_a[i * nsl : (i + 1) * nsl] for i in range(3)] + [
        seq_b[i * nsl : (i + 1) * nsl] for i in range(3)
    ]
    for i, ch in enumerate(chunks):
        fits.writeto(work_dir / f"c{i}.fits", ch, overwrite=True)
    fits.writeto(
        work_dir / "desc_a.fits", np.array([[6.0, 0.0, 0.5, 0.0]], dtype=np.float32), overwrite=True
    )
    fits.writeto(
        work_dir / "desc_b.fits", np.array([[0.0, 6.0, 0.5, 0.0]], dtype=np.float32), overwrite=True
    )

    # Evaluation sequence fed one frame at a time to live applyEOFPF
    n_eval = 20
    eval_seq = _sim_frozen_flow_modes(mask, m_mat, n_eval, vx_act=0.0, vy_act=0.22, seed=29)
    for t in range(n_eval):
        fits.writeto(work_dir / f"ev{t}.fits", eval_seq[t : t + 1], overwrite=True)

    tag = f"nlo{n_lo}"
    save_lo = (
        f"milk-fpsexec-iofits-saveFITS --no-procinfo -n svlo exec "
        f'pf_{tag}_lo "!pf_{tag}_lo.fits" >/dev/null'
        if n_lo >= 2
        else ""
    )

    # Intentionally start applyEOFPF BEFORE mkEOFPF to test lazy SHM attach of _trans and _lo!
    cmd = f"""
{_COPY_INPLACE_FN}
milk-FITS2shm --no-procinfo -n lev0 exec ev0.fits @S:in_{tag} >/dev/null
milk-fps-init -q app_{tag} cacao-fpsexec-cacaopc-applyEOFPF
milk-fps-set -q \\
    app_{tag}.indata=in_{tag} \\
    app_{tag}.PFmat=pf_{tag} \\
    app_{tag}.outdata=out_{tag} \\
    app_{tag}.outPFstat=stat_{tag} \\
    app_{tag}.PForder={p_ord} \\
    app_{tag}.diagorder={p_ord} \\
    app_{tag}.blocksize=16 \\
    app_{tag}.rampsteps=1 \\
    app_{tag}.nthreads=2 \\
    app_{tag}.trans_mode=ON \\
    app_{tag}.procinfo.triggermode=3 \\
    app_{tag}.procinfo.triggersname=in_{tag} \\
    app_{tag}.procinfo.loopcntMax=-1
milk-fps-runstart -q app_{tag}
sleep 0.12

milk-FITS2shm --no-procinfo -n lreg exec desc_a.fits @S:reg_{tag} >/dev/null
milk-FITS2shm --no-procinfo -n lc0 exec c0.fits @S:ol_{tag} >/dev/null
milk-fps-init -q mk_{tag} cacao-fpsexec-cacaopc-mkEOFPF
milk-fps-set -q \\
    mk_{tag}.inbuff=ol_{tag} \\
    mk_{tag}.outPF=pf_{tag} \\
    mk_{tag}.PForder={p_ord} \\
    mk_{tag}.diagorder={p_ord} \\
    mk_{tag}.blocksize=16 \\
    mk_{tag}.PFlatency=2.0 \\
    mk_{tag}.NBtrain=2048 \\
    mk_{tag}.diagminsamples=128 \\
    mk_{tag}.minsamples=384 \\
    mk_{tag}.updateperiod=1 \\
    mk_{tag}.reglambda=1e-3 \\
    mk_{tag}.dmmodes={work_dir}/dmmodes.fits \\
    mk_{tag}.trans_dmmask={work_dir}/dmmask.fits \\
    mk_{tag}.trans_mode=ON \\
    mk_{tag}.trans_k={k_sp} \\
    mk_{tag}.trans_nlo={n_lo} \\
    mk_{tag}.gram_halflife=4096 \\
    mk_{tag}.regime_kmax=4 \\
    mk_{tag}.regime_rlim=2.5 \\
    mk_{tag}.regime_bw=2.0 \\
    mk_{tag}.regime_in=reg_{tag} \\
    mk_{tag}.procinfo.triggermode=3 \\
    mk_{tag}.procinfo.triggersname=ol_{tag} \\
    mk_{tag}.procinfo.loopcntMax=-1
milk-fps-runstart -q mk_{tag}
{_wait_cnt(f"pf_{tag}_trans", 1)}

for i in 0 1 2; do
    copy_inplace "c${{i}}.fits" "tc_{tag}_${{i}}" "ol_{tag}"
    sleep 0.12
done
copy_inplace desc_b.fits "td_{tag}" "reg_{tag}"
for i in 3 4 5; do
    copy_inplace "c${{i}}.fits" "tc_{tag}_${{i}}" "ol_{tag}"
    sleep 0.12
done
milk-fps-info mk_{tag} > mk_{tag}.info
milk-fps-runstop -q mk_{tag}
milk-fps-wait -q -t 10 mk_{tag}
milk-fpsexec-iofits-saveFITS --no-procinfo -n svp exec "pf_{tag}" "!pf_{tag}.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svt exec \\
    "pf_{tag}_trans" "!pf_{tag}_trans.fits" >/dev/null
{save_lo}
milk-fps-rm -f -q mk_{tag}

# Now stream eval frames into applyEOFPF and capture final frame output
for t in $(seq 0 {n_eval - 1}); do
    copy_inplace "ev${{t}}.fits" "tev_{tag}_${{t}}" "in_{tag}"
    sleep 0.03
done
sleep 0.10
milk-fpsexec-iofits-saveFITS --no-procinfo -n svo exec "out_{tag}" "!out_{tag}.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svs exec "stat_{tag}" "!stat_{tag}.fits" >/dev/null
milk-fps-runstop -q app_{tag}
milk-fps-wait -q -t 10 app_{tag}
milk-fps-rm -f -q app_{tag}
"""
    _run(cmd, env, work_dir)

    info = _parse_fps_info((work_dir / f"mk_{tag}.info").read_text(encoding="utf-8"))
    assert info[".out.trans_active"] == 1.0
    assert info[".out.eof_active"] == 2.0
    assert info[".out.regime_k"] >= 2.0, f"Expected >=2 regime anchors after switch, got {info}"
    assert info[".out.var_red_oos_pct"] > 50.0, info

    pf_mat = fits.getdata(work_dir / f"pf_{tag}.fits").astype(np.float64)
    ops_cube = fits.getdata(work_dir / f"pf_{tag}_trans.fits")
    out_live = fits.getdata(work_dir / f"out_{tag}.fits").reshape(-1).astype(np.float64)
    stat_live = fits.getdata(work_dir / f"stat_{tag}.fits").reshape(-1).astype(np.float64)
    assert np.allclose(stat_live, 1.0), stat_live

    # Exact reference evaluation for final frame t = n_eval - 1
    gx_e, gy_e = _apply_sparse_trans_py(ops_cube, eval_seq)
    t_last = n_eval - 1
    ref = np.zeros(n_modes, dtype=np.float64)
    for m in range(n_modes):
        w_s = pf_mat[m, 0:p_ord]
        w_x = pf_mat[m, p_ord : 2 * p_ord]
        w_y = pf_mat[m, 2 * p_ord : 3 * p_ord]
        acc = 0.0
        for k in range(p_ord):
            acc += (
                w_s[k] * float(eval_seq[t_last - k, m])
                + w_x[k] * float(gx_e[t_last - k, m])
                + w_y[k] * float(gy_e[t_last - k, m])
            )
        ref[m] = acc
    if n_lo >= 2:
        pf_lo = fits.getdata(work_dir / f"pf_{tag}_lo.fits").astype(np.float64)
        for m in range(n_lo):
            for k in range(p_ord):
                lk = pf_lo[m, k * n_lo : (k + 1) * n_lo]
                ref[m] += float(lk @ eval_seq[t_last - k, :n_lo].astype(np.float64))

    max_err = float(np.max(np.abs(out_live - ref)))
    assert max_err < 1.0e-4, f"applyEOFPF vs reference mismatch (n_lo={n_lo}): max_err={max_err}"


def test_22_3_slow_wind_anti_overfit_and_modalopt_layout(shm_sandbox):
    """22.3: Noisy slow-wind anti-overfit check + live modalopt [3*P x NBmode] compatibility."""
    _shm_dir, work_dir, env = shm_sandbox
    n_grid, n_modes, p_ord, k_sp = 24, 48, 8, 28
    mask, dm_cube, m_mat = _make_spider_pupil_and_modes(n_grid, n_modes)
    fits.writeto(work_dir / "dmmask.fits", mask, overwrite=True)
    fits.writeto(work_dir / "dmmodes.fits", dm_cube, overwrite=True)

    # Very slow wind (0.01 act/fr) + substantial white WFS noise (mimicking default-slow)
    nsl = 256
    n_chunks = 5
    seq = _sim_frozen_flow_modes(
        mask, m_mat, nsl * n_chunks, vx_act=0.01, vy_act=0.005, noise_std=0.20, seed=33
    )
    for i in range(n_chunks):
        fits.writeto(work_dir / f"sl{i}.fits", seq[i * nsl : (i + 1) * nsl], overwrite=True)

    # Build a 2-slice double buffer [2, nsl, n_modes] for modalopt
    ol_db = np.stack([seq[:nsl], seq[nsl : 2 * nsl]], axis=0).astype(np.float32)
    wfs_db = (0.2 * ol_db).astype(np.float32)
    pfstat = np.ones((1, n_modes), dtype=np.float32)
    fits.writeto(work_dir / "ol_db.fits", ol_db, overwrite=True)
    fits.writeto(work_dir / "wfs_db.fits", wfs_db, overwrite=True)
    fits.writeto(work_dir / "pfstat.fits", pfstat, overwrite=True)

    cmd = f"""
{_COPY_INPLACE_FN}
milk-FITS2shm --no-procinfo -n l0 exec sl0.fits @S:ol_sl >/dev/null
milk-fps-init -q mk_sl cacao-fpsexec-cacaopc-mkEOFPF
milk-fps-set -q \\
    mk_sl.inbuff=ol_sl \\
    mk_sl.outPF=pf_sl \\
    mk_sl.PForder={p_ord} \\
    mk_sl.diagorder={p_ord} \\
    mk_sl.blocksize=32 \\
    mk_sl.PFlatency=2.0 \\
    mk_sl.NBtrain=2048 \\
    mk_sl.diagminsamples=128 \\
    mk_sl.minsamples=384 \\
    mk_sl.updateperiod=1 \\
    mk_sl.reglambda=1e-3 \\
    mk_sl.zoh_ridge=ON \\
    mk_sl.zoh_decay=0.60 \\
    mk_sl.dmmodes={work_dir}/dmmodes.fits \\
    mk_sl.trans_dmmask={work_dir}/dmmask.fits \\
    mk_sl.trans_mode=ON \\
    mk_sl.trans_k={k_sp} \\
    mk_sl.trans_nlo=8 \\
    mk_sl.procinfo.triggermode=3 \\
    mk_sl.procinfo.triggersname=ol_sl \\
    mk_sl.procinfo.loopcntMax=-1
milk-fps-runstart -q mk_sl
{_wait_cnt("pf_sl_trans", 1)}
for i in 0 1 2 3 4; do
    copy_inplace "sl${{i}}.fits" "tsl_${{i}}" ol_sl
    sleep 0.12
done
milk-fps-info mk_sl > mk_sl.info
milk-fps-runstop -q mk_sl
milk-fps-wait -q -t 10 mk_sl
milk-fps-rm -f -q mk_sl

# Attach modalopt to pf_sl ([3*P x NBmode] = [24 x 48]) with pf_blocksize=32 (tests auto + flag)
milk-FITS2shm --no-procinfo -n ldb exec ol_db.fits @S:aol9_modevalOL_buff >/dev/null
milk-FITS2shm --no-procinfo -n lwfs exec wfs_db.fits @S:aol9_modevalWFS_buff >/dev/null
milk-FITS2shm --no-procinfo -n lps exec pfstat.fits @S:aol9_outPFstat >/dev/null
milk-fps-init -q mopt9 cacao-fpsexec-modalopt
milk-fps-set -q \\
    mopt9.AOloopindex=9 \\
    mopt9.inol=aol9_modevalOL_buff \\
    mopt9.inwfs=aol9_modevalWFS_buff \\
    mopt9.inpfstat=aol9_outPFstat \\
    mopt9.inpfmat=pf_sl \\
    mopt9.pf_order={p_ord} \\
    mopt9.pf_blocksize=32 \\
    mopt9.pf_trans=ON \\
    mopt9.fs_hz=1000 \\
    mopt9.latency_fr=2.0 \\
    mopt9.procinfo.triggermode=3 \\
    mopt9.procinfo.triggersname=aol9_modevalOL_buff \\
    mopt9.procinfo.loopcntMax=2
milk-fps-runstart -q mopt9
sleep 0.12
copy_inplace ol_db.fits tdb1 aol9_modevalOL_buff
sleep 0.15
copy_inplace ol_db.fits tdb2 aol9_modevalOL_buff
milk-fps-wait -q -t 15 mopt9
milk-fps-info mopt9 > mopt9.info
milk-fps-rm -f -q mopt9
"""
    _run(cmd, env, work_dir)

    info_sl = _parse_fps_info((work_dir / "mk_sl.info").read_text(encoding="utf-8"))
    info_mo = _parse_fps_info((work_dir / "mopt9.info").read_text(encoding="utf-8"))

    assert info_sl[".out.trans_active"] == 1.0
    assert info_sl[".out.eof_active"] == 2.0
    # Under noisy slow wind with EWMA prior, trans EOF must not degrade below ZOH (beats ZOH!)
    assert info_sl[".out.var_red_oos_pct"] > 0.0, (
        f"Expected positive OOS VR on noisy slow wind via EWMA prior, got {info_sl}"
    )
    assert info_sl[".out.offdiag_frac"] < 0.25, info_sl

    # modalopt ran cleanly on [3*P x NBmode] pf_sl
    assert info_mo[".out.n_updates"] >= 1.0, info_mo
    assert info_mo[".out.n_modes"] == float(n_modes), info_mo
    assert np.isfinite(info_mo[".out.g_med"]) and info_mo[".out.g_med"] > 0.0, info_mo


def test_22_4_real_ao3k_telemetry_speed_and_accuracy(repo_root: Path, shm_sandbox):
    """22.4: Real 2301-mode AO3k Stage-1 telemetry speed & OOS accuracy vs B=32 Block-EOF."""
    ref_dir = repo_root / "_work" / "ao3k_scexao_2stage_fourier_rnull_mopt"
    dmmodes = ref_dir / "telemetry" / "calib_stg1" / "CMmodesDM.fits"
    dmmask = ref_dir / "telemetry" / "calib_stg1" / "dmmask.fits"
    ol_files = sorted((ref_dir / "telemetry").glob("aol1_modevalOL_*.fits"))
    if not (dmmodes.is_file() and dmmask.is_file() and len(ol_files) >= 6):
        pytest.skip("Real AO3k Stage-1 telemetry artifacts absent in _work")

    _shm_dir, work_dir, env = shm_sandbox
    cubes = []
    for fp in ol_files:
        arr = fits.getdata(fp)
        if arr is None:
            continue
        arr2 = np.asarray(arr, dtype=np.float32)
        if arr2.ndim == 3:
            arr2 = arr2.reshape(-1, arr2.shape[-1])
        if arr2.ndim == 2 and arr2.shape[1] >= 1000:
            cubes.append(arr2)
    if not cubes:
        pytest.skip("No 2D/3D AO3k Stage-1 telemetry cubes found")
    ol_all = np.vstack(cubes)
    # Skip initial zeros/warmup frames to grab steady closed-loop PSOL telemetry
    nz = np.where(np.sum(ol_all[:, :16] ** 2, axis=1) > 1.0e-12)[0]
    if len(nz) > 0:
        start_i = int(nz[0]) + 1000
        if start_i + 8192 <= len(ol_all):
            ol_all = ol_all[start_i:]
    n_tot, nbmode = ol_all.shape
    if n_tot < 8192 or nbmode < 1000:
        pytest.skip("Insufficient AO3k Stage-1 telemetry frames")

    nsl = 1024
    n_sl = min(8, n_tot // nsl)
    for i in range(n_sl):
        fits.writeto(work_dir / f"ao{i}.fits", ol_all[i * nsl : (i + 1) * nsl], overwrite=True)

    (work_dir / "ao_dmmodes.fits").symlink_to(dmmodes.resolve())
    (work_dir / "ao_dmmask.fits").symlink_to(dmmask.resolve())

    p_ord = 24
    results: dict[str, tuple[dict[str, float], float]] = {}
    for mode_tag, extra_flags in (
        (
            "trans",
            (
                "mk_trans.dmmodes=ao_dmmodes.fits "
                "mk_trans.trans_dmmask=ao_dmmask.fits "
                "mk_trans.trans_mode=ON "
                "mk_trans.trans_k=64 "
                "mk_trans.trans_nlo=16 "
                "mk_trans.trans_lo_perp=15.0"
            ),
        ),
        (
            "block32",
            "mk_block32.diff_basis=ON mk_block32.trans_mode=OFF",
        ),
    ):
        t0 = time.monotonic()
        cmd = f"""
{_COPY_INPLACE_FN}
milk-FITS2shm --no-procinfo -n l0_{mode_tag} exec ao0.fits @S:ol_{mode_tag} >/dev/null
milk-fps-init -q mk_{mode_tag} cacao-fpsexec-cacaopc-mkEOFPF
milk-fps-set -q \\
    mk_{mode_tag}.inbuff=ol_{mode_tag} \\
    mk_{mode_tag}.outPF=pf_{mode_tag} \\
    mk_{mode_tag}.PForder={p_ord} \\
    mk_{mode_tag}.diagorder={p_ord} \\
    mk_{mode_tag}.blocksize=32 \\
    mk_{mode_tag}.PFlatency=2.15 \\
    mk_{mode_tag}.NBtrain=8192 \\
    mk_{mode_tag}.diagminsamples=512 \\
    mk_{mode_tag}.minsamples=4096 \\
    mk_{mode_tag}.updateperiod=1 \\
    mk_{mode_tag}.reglambda=2e-3 \\
    mk_{mode_tag}.zoh_ridge=ON \\
    mk_{mode_tag}.zoh_decay=0.60 \\
    mk_{mode_tag}.gram_halflife=16384 \\
    mk_{mode_tag}.procinfo.triggermode=3 \\
    mk_{mode_tag}.procinfo.triggersname=ol_{mode_tag} \\
    mk_{mode_tag}.procinfo.loopcntMax=-1 \\
    {extra_flags}
milk-fps-runstart -q mk_{mode_tag}
{"milk-stream-wait -q -t 60 pf_trans_trans && sleep 0.15" if mode_tag == "trans" else "sleep 0.4"}
for i in $(seq 0 {n_sl - 1}); do
    copy_inplace "ao${{i}}.fits" "tao_{mode_tag}_${{i}}" "ol_{mode_tag}"
    sleep 1.2
done
sleep 1.0
milk-fps-info mk_{mode_tag} > mk_{mode_tag}.info
milk-fps-runstop -q mk_{mode_tag}
milk-fps-wait -q -t 20 mk_{mode_tag}
milk-fps-rm -f -q mk_{mode_tag}
"""
        _run(cmd, env, work_dir, timeout=180)
        dt = time.monotonic() - t0
        info = _parse_fps_info((work_dir / f"mk_{mode_tag}.info").read_text(encoding="utf-8"))
        results[mode_tag] = (info, dt)

    info_tr, dt_tr = results["trans"]
    info_b32, dt_b32 = results["block32"]
    assert info_tr[".out.trans_active"] == 1.0
    assert info_tr[".out.eof_active"] == 2.0
    assert info_b32[".out.eof_active"] == 2.0
    vr_tr = info_tr[".out.var_red_oos_pct"]
    vr_b32 = info_b32[".out.var_red_oos_pct"]
    print(
        f"\n[22.4 AO3k 2301-mode] trans: OOS VR={vr_tr:.2f}% ({dt_tr:.2f}s) | "
        f"block32: OOS VR={vr_b32:.2f}% ({dt_b32:.2f}s)"
    )
    assert vr_tr > vr_b32 + 1.0, (
        f"Expected trans OOS VR ({vr_tr:.2f}%) to beat B=32 ({vr_b32:.2f}%) on real AO3k telemetry"
    )


def test_22_5_wind_anchored_phys_gram_prior(shm_sandbox):
    """22.5: Live multi-layer wind-anchored [Self,Dx,Dy] physics Gram prior + OOS safety."""
    _shm_dir, work_dir, env = shm_sandbox
    n_grid, n_modes, p_ord, k_sp = 24, 48, 12, 28
    dm_dx = 0.20
    frate_hz = 1000.0
    mask, dm_cube, m_mat = _make_spider_pupil_and_modes(n_grid, n_modes)
    fits.writeto(work_dir / "dmmask.fits", mask, overwrite=True)
    fits.writeto(work_dir / "dmmodes.fits", dm_cube, overwrite=True)

    # Two independent frozen-flow layers moving in different directions + WFS noise
    nsl = 192
    n_tot = nsl * 5
    lay0 = _sim_frozen_flow_modes(
        mask, m_mat, n_tot, vx_act=0.20, vy_act=-0.06, noise_std=0.0, seed=51
    )
    lay1 = _sim_frozen_flow_modes(
        mask, m_mat, n_tot, vx_act=-0.10, vy_act=0.26, noise_std=0.0, seed=52
    )
    rng = np.random.default_rng(53)
    seq = (
        np.sqrt(0.65) * lay0
        + np.sqrt(0.35) * lay1
        + rng.normal(0.0, 0.25, size=lay0.shape)
    ).astype(np.float32)
    for i in range(5):
        fits.writeto(work_dir / f"w{i}.fits", seq[i * nsl : (i + 1) * nsl], overwrite=True)

    # Live wl_layers FITS/SHM table: shape (nrow=2, ncol=16) in FITS -> size[0]=16, size[1]=2
    def _make_wl_table(layers: list[tuple[float, float, float]]) -> np.ndarray:
        tbl = np.zeros((len(layers), 16), dtype=np.float32)
        for idx, (vx_act, vy_act, frac) in enumerate(layers):
            tbl[idx, 0] = float(vx_act * dm_dx * frate_hz)
            tbl[idx, 1] = float(vy_act * dm_dx * frate_hz)
            tbl[idx, 5] = float(frac)
            tbl[idx, 8] = float(frac)
            tbl[idx, 15] = 1.0
        return tbl

    fits.writeto(
        work_dir / "wl_good.fits",
        _make_wl_table([(0.20, -0.06, 0.65), (-0.10, 0.26, 0.35)]),
        overwrite=True,
    )
    fits.writeto(
        work_dir / "wl_bad.fits",
        _make_wl_table([(-0.40, 0.12, 0.65), (0.20, -0.52, 0.35)]),
        overwrite=True,
    )

    infos: dict[str, dict[str, float]] = {}
    for tag, wl_fits, n_prior, n_feed in (
        ("noprior", "wl_good.fits", 0.0, 2),
        ("phys", "wl_good.fits", 1024.0, 2),
        ("fallback", "", 1024.0, 5),
        ("bad_oos", "wl_bad.fits", 1024.0, 5),
    ):
        wl_load = (
            f"milk-FITS2shm --no-procinfo -n lwl_{tag} exec {wl_fits} @S:wl_{tag} >/dev/null"
            if wl_fits
            else ""
        )
        wl_set = f"mk_{tag}.wl_layers=wl_{tag}" if wl_fits else ""
        cmd = f"""
{_COPY_INPLACE_FN}
{wl_load}
milk-FITS2shm --no-procinfo -n lol_{tag} exec w0.fits @S:ol_{tag} >/dev/null
milk-fps-init -q mk_{tag} cacao-fpsexec-cacaopc-mkEOFPF
milk-fps-set -q \\
    mk_{tag}.inbuff=ol_{tag} \\
    mk_{tag}.outPF=pf_{tag} \\
    mk_{tag}.PForder={p_ord} \\
    mk_{tag}.diagorder={p_ord} \\
    mk_{tag}.blocksize=16 \\
    mk_{tag}.PFlatency=2.2 \\
    mk_{tag}.NBtrain=2048 \\
    mk_{tag}.diagminsamples=64 \\
    mk_{tag}.minsamples=128 \\
    mk_{tag}.updateperiod=1 \\
    mk_{tag}.reglambda=1.5e-2 \\
    mk_{tag}.zoh_ridge=ON \\
    mk_{tag}.zoh_decay=0.60 \\
    mk_{tag}.gram_halflife=4096 \\
    mk_{tag}.dmmodes=dmmodes.fits \\
    mk_{tag}.trans_dmmask=dmmask.fits \\
    mk_{tag}.dm_dx={dm_dx} \\
    mk_{tag}.frate_hz={frate_hz} \\
    mk_{tag}.n_prior={n_prior} \\
    mk_{tag}.trans_mode=ON \\
    mk_{tag}.trans_k={k_sp} \\
    mk_{tag}.trans_nlo=0 \\
    mk_{tag}.procinfo.triggermode=3 \\
    mk_{tag}.procinfo.triggersname=ol_{tag} \\
    mk_{tag}.procinfo.loopcntMax=-1 {wl_set}
milk-fps-runstart -q mk_{tag}
milk-stream-wait -q -t 20 pf_{tag}_trans && sleep 0.15
for i in $(seq 0 {n_feed - 1}); do
    copy_inplace "w${{i}}.fits" "tw_{tag}_${{i}}" "ol_{tag}"
    sleep 0.25
done
sleep 0.25
milk-fps-info mk_{tag} > mk_{tag}.info
milk-fps-runstop -q mk_{tag}
milk-fps-wait -q -t 15 mk_{tag}
milk-fps-rm -f -q mk_{tag}
"""
        _run(cmd, env, work_dir, timeout=90)
        infos[tag] = _parse_fps_info((work_dir / f"mk_{tag}.info").read_text(encoding="utf-8"))

    i_no = infos["noprior"]
    i_ph = infos["phys"]
    i_fb = infos["fallback"]
    i_bd = infos["bad_oos"]
    assert i_no[".out.trans_active"] == 1.0
    assert i_no[".out.phys_active"] == 0.0
    assert i_no[".out.n_prior_eff"] == 0.0
    assert i_ph[".out.trans_active"] == 1.0
    assert i_ph[".out.phys_active"] == 1.0
    assert i_ph[".out.eof_active"] == 2.0
    assert i_ph[".out.n_prior_eff"] > 0.0
    assert i_fb[".out.phys_active"] == 1.0

    vr_no = i_no[".out.var_red_oos_pct"]
    vr_ph = i_ph[".out.var_red_oos_pct"]
    vr_fb = i_fb[".out.var_red_oos_pct"]
    vr_bd = i_bd[".out.var_red_oos_pct"]
    print(
        f"\n[22.5 Wind-Anchored Phys Gram] cold-start N=192: "
        f"no_prior={vr_no:.2f}% vs phys={vr_ph:.2f}% (Np_eff={i_ph['.out.n_prior_eff']:.0f}) | "
        f"fallback={vr_fb:.2f}% | biased_wind_OOS={vr_bd:.2f}% "
        f"(Np_eff={i_bd['.out.n_prior_eff']:.0f})"
    )
    assert vr_ph > vr_no + 5.0, (
        f"Expected wind-anchored phys Gram ({vr_ph:.2f}%) to decisively beat unanchored "
        f"({vr_no:.2f}%) at cold start N={nsl}"
    )
    assert vr_fb > 35.0, f"Expected standalone pooled-velocity fallback VR > 35%, got {vr_fb:.2f}%"
    assert vr_bd > 35.0, (
        f"Expected OOS N_prior ladder to protect against wrong wind layers, got {vr_bd:.2f}%"
    )
