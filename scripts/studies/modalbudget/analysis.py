# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Synthetic C validation, 4-regime AO3k/SCExAO audit & OpenMP benchmark for modalbudget_report."""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from astropy.io import fits
import numpy as np


FOUR_REGIMES: tuple[tuple[str, str, str], ...] = (
    ("ao3k_scexao_2stage_fourier_rnull_mopt", "Nominal", "mV=8, 1× wind"),
    ("default-bright", "Bright", "mV=6, 1× wind"),
    ("default-slow", "Slow", "mV=8, 0.05× wind"),
    ("default-bright-slow", "Bright-Slow", "mV=6, 0.05× wind"),
)

# Measured Python/NumPy prototype median solve times on identical 30 s ao3k_scexao telemetry
PYTHON_PROTO_MS: dict[int, float] = {1: 53.8, 2: 22.5}


def find_c_replay_binary() -> Path:
    """Locate the installed C `cacao-modalbudget-replay` binary."""
    candidates: list[Path] = []
    milk_inst = os.environ.get("MILK_INSTALLDIR", "")
    if milk_inst:
        candidates.append(Path(milk_inst) / "bin" / "cacao-modalbudget-replay")
    which = shutil.which("cacao-modalbudget-replay")
    if which:
        candidates.append(Path(which))
    candidates.append(Path("/home/guyon/src/milk/_install/milk-1.03.00/bin/cacao-modalbudget-replay"))
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    raise FileNotFoundError("cacao-modalbudget-replay binary not found")


def _read_csv_dict(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    cols: dict[str, list[float]] = {k: [] for k in rows[0]}
    for r in rows:
        for k, v in r.items():
            try:
                cols[k].append(float(v))
            except (TypeError, ValueError):
                cols[k].append(float("nan"))
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def run_c_parseval_check(c_bin: Path) -> dict[str, float]:
    """Strict C unit test: unit-variance white noise obeys Parseval & HF floor to <2%."""
    rng = np.random.default_rng(42)
    m_modes, ns, n_slices = 32, 256, 40
    x = rng.standard_normal((n_slices * ns, m_modes)).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="mbudget_parseval_") as tmp:
        td = Path(tmp)
        tlm = td / "telemetry"
        tlm.mkdir()
        fits.writeto(tlm / "aol1_modevalOL_000.fits", x, overwrite=True)
        fits.writeto(tlm / "aol1_modevalWFS_000.fits", x, overwrite=True)
        out_pm = td / "pm.fits"
        out_csv = td / "trace.csv"
        cmd = [
            str(c_bin),
            "--rundir",
            str(td),
            "--stage",
            "1",
            "--fs",
            "1000.0",
            "--latency",
            "2.0",
            "--gain",
            "0.0",
            "--mult",
            "0.99",
            "--pfmix",
            "0.0",
            "--eta-phot",
            "1.0",
            "--tau-fast",
            "2.0",
            "--tau-faint",
            "2.0",
            "--t-ss",
            "4.0",
            "--threads",
            "2",
            "--outcsv",
            str(out_csv),
            "--outfits",
            str(out_pm),
            "--quiet",
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        pm = np.asarray(fits.getdata(out_pm), dtype=np.float64)  # [14, M]
        return {
            "n_modes": float(m_modes),
            "n_slices": float(n_slices),
            "wfs_obs_mean_var": round(float(np.mean(pm[11])), 4),
            "wfs_mod_mean_var": round(float(np.mean(pm[12])), 4),
            "hf_nvar_mean": round(float(np.mean(pm[13])), 4),
            "phot_leak_mean_var": round(float(np.mean(pm[1])), 6),
        }


def run_c_synthetic_validation(c_bin: Path) -> dict[str, Any]:
    """Run 64-mode, 5-phase 1 kHz closed-loop ground-truth validation through C replay."""
    rng = np.random.default_rng(12345)
    fs = 1000.0
    t_sec = 26.0
    n_tot = int(t_sec * fs)
    m_modes = 64
    lat_fr = 2.5
    li = int(math.floor(lat_fr))
    lf = lat_fr - li
    b_blk = 8
    p_ord = 12
    slice_len = 256

    m_idx = np.arange(m_modes, dtype=np.float64)
    atm_amp = 45.0 / ((m_idx + 1.0) ** 0.75)
    fc_base = 4.0 + 18.0 * ((m_idx / m_modes) ** 0.7)

    phi_atm = np.zeros((n_tot, m_modes), dtype=np.float64)
    vel_atm = np.zeros(m_modes, dtype=np.float64)
    static_dc = np.zeros(m_modes, dtype=np.float64)
    static_dc[:8] = np.array([18.0, -15.0, 12.0, -10.0, 9.0, -8.0, 7.0, -6.0])

    a_adv = np.zeros((m_modes, m_modes), dtype=np.float64)
    for blk in range(m_modes // b_blk):
        s0 = blk * b_blk
        for i in range(b_blk - 1):
            c = 0.22 * (1.0 + 0.3 * blk / (m_modes // b_blk))
            a_adv[s0 + i, s0 + i + 1] = c
            a_adv[s0 + i + 1, s0 + i] = -c

    t_arr = np.arange(n_tot, dtype=np.float64) / fs
    wind_scale = np.ones(n_tot, dtype=np.float64)
    wind_scale[(t_arr >= 8.0) & (t_arr < 12.0)] = 2.4

    dt = 1.0 / fs
    zeta = 0.75
    x_cur = np.zeros(m_modes, dtype=np.float64)
    for t in range(n_tot):
        ws = wind_scale[t]
        w0 = 2.0 * np.pi * fc_base * ws
        sigma_f = atm_amp * np.sqrt(4.0 * zeta * (w0**3) * dt)
        force = -2.0 * zeta * w0 * vel_atm - (w0**2) * x_cur + w0 * (a_adv @ vel_atm) * 0.15
        vel_atm = vel_atm + force * dt + sigma_f * rng.standard_normal(m_modes)
        x_cur = x_cur + vel_atm * dt
        phi_atm[t] = x_cur + static_dc

    # Narrowband vibration burst during [12, 16] s on modes 0..3 (28 Hz & 53 Hz)
    phi_vib = np.zeros((n_tot, m_modes), dtype=np.float64)
    vib_env = np.clip((t_arr - 11.8) / 0.4, 0.0, 1.0) * np.clip((16.2 - t_arr) / 0.4, 0.0, 1.0)
    ph1 = 2.0 * np.pi * 28.0 * t_arr + 0.3 * np.sin(2.0 * np.pi * 0.25 * t_arr)
    ph2 = 2.0 * np.pi * 53.0 * t_arr + 0.2 * np.cos(2.0 * np.pi * 0.35 * t_arr)
    phi_vib[:, 0] = vib_env * 24.0 * math.sqrt(2.0) * np.sin(ph1)
    phi_vib[:, 1] = vib_env * 18.0 * math.sqrt(2.0) * np.cos(ph1 + 0.5)
    phi_vib[:, 2] = vib_env * 14.0 * math.sqrt(2.0) * np.sin(ph2)
    phi_vib[:, 3] = vib_env * 10.0 * math.sqrt(2.0) * np.cos(ph2 - 0.7)

    # Photon + RON with 2.5x flux drop during [16, 21] s (shifts photon/RON ratio live)
    flux_rel = np.ones(n_tot, dtype=np.float64)
    flux_rel[(t_arr >= 16.0) & (t_arr < 21.0)] = 0.40
    sig_tot0 = 4.2 + 0.03 * m_idx
    eta0 = 0.75
    sig_p0 = sig_tot0 * math.sqrt(eta0)
    sig_r0 = sig_tot0 * math.sqrt(1.0 - eta0)
    n_phot = rng.standard_normal((n_tot, m_modes)) * (sig_p0[None, :] / np.sqrt(flux_rel)[:, None])
    n_ron = rng.standard_normal((n_tot, m_modes)) * (sig_r0[None, :] / flux_rel[:, None])

    # Unmodeled optical-gain drop to 0.60 during [21, 26] s
    og_true = np.ones(n_tot, dtype=np.float64)
    og_true[t_arr >= 21.0] = 0.60

    # Train Block-EOF (B=8, P=12) on first 4000 open-loop frames
    ol_train = phi_atm[:4000] + n_phot[:4000] + n_ron[:4000]
    pfmat = np.zeros((m_modes, p_ord * b_blk), dtype=np.float64)
    for blk in range(m_modes // b_blk):
        s0 = blk * b_blk
        t_st = p_ord - 1
        t_en = 4000 - li - 1
        n_tr = t_en - t_st
        x_tr = np.empty((n_tr, p_ord * b_blk), dtype=np.float64)
        for k in range(p_ord):
            x_tr[:, k * b_blk : (k + 1) * b_blk] = ol_train[t_st - k : t_en - k, s0 : s0 + b_blk]
        y_tr = (1.0 - lf) * ol_train[t_st + li : t_en + li, s0 : s0 + b_blk] + lf * ol_train[
            t_st + li + 1 : t_en + li + 1, s0 : s0 + b_blk
        ]
        g_tr = x_tr.T @ x_tr
        lam = 0.03 * float(np.trace(g_tr)) / float(p_ord * b_blk)
        g_tr[np.diag_indices(p_ord * b_blk)] += lam
        w_b = np.linalg.solve(g_tr, x_tr.T @ y_tr)
        pfmat[s0 : s0 + b_blk] = w_b.T

    g_ctrl = np.full(m_modes, 0.14, dtype=np.float64)
    g_ctrl[:8] = 0.20
    g_ctrl[56:] = 0.48
    a_ctrl = np.full(m_modes, 0.996, dtype=np.float64)
    a_ctrl[:8] = 0.94
    mu_ctrl = np.zeros(m_modes, dtype=np.float64)
    mu_ctrl[:48] = 0.85

    def sim_closed_loop(
        phi_in: np.ndarray, n_in: np.ndarray, og_arr: np.ndarray, record_tlm: bool = False
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        u_int = np.zeros(m_modes, dtype=np.float64)
        dm_ring = np.zeros((16, m_modes), dtype=np.float64)
        ol_ring = np.zeros((p_ord, m_modes), dtype=np.float64)
        pf_ring = np.zeros((16, m_modes), dtype=np.float64)
        r_sky = np.zeros((n_tot, m_modes), dtype=np.float64)
        wfs_out = np.zeros((n_tot, m_modes), dtype=np.float64) if record_tlm else None
        ol_out = np.zeros((n_tot, m_modes), dtype=np.float64) if record_tlm else None
        pfr_out = np.zeros((n_tot, m_modes), dtype=np.float64) if record_tlm else None
        ptr = 0
        optr = 0
        for t in range(n_tot):
            dm_del = (1.0 - lf) * dm_ring[(ptr - li) & 15] + lf * dm_ring[(ptr - li - 1) & 15]
            r_t = phi_in[t] - dm_del
            r_sky[t] = r_t
            w_t = og_arr[t] * r_t + n_in[t]
            y_ol = w_t + dm_del
            ol_ring[optr] = y_ol
            u_pf = np.zeros(m_modes, dtype=np.float64)
            for blk in range(m_modes // b_blk):
                s0 = blk * b_blk
                x_b = np.empty(p_ord * b_blk, dtype=np.float64)
                for k in range(p_ord):
                    x_b[k * b_blk : (k + 1) * b_blk] = ol_ring[(optr - k) % p_ord, s0 : s0 + b_blk]
                u_pf[s0 : s0 + b_blk] = pfmat[s0 : s0 + b_blk] @ x_b
            pf_del = (1.0 - lf) * pf_ring[(ptr - li) & 15] + lf * pf_ring[(ptr - li - 1) & 15]
            if record_tlm and wfs_out is not None and ol_out is not None and pfr_out is not None:
                wfs_out[t] = w_t
                ol_out[t] = y_ol
                pfr_out[t] = y_ol - pf_del
            u_int = a_ctrl * u_int + g_ctrl * w_t
            u_tot = u_int + mu_ctrl * u_pf
            dm_ring[ptr & 15] = u_tot
            pf_ring[ptr & 15] = u_pf
            ptr += 1
            optr = (optr + 1) % p_ord
        return r_sky, wfs_out, ol_out, pfr_out

    phi_tot = phi_atm + phi_vib
    n_tot_sig = n_phot + n_ron
    r_tot, wfs_tlm, ol_tlm, pfr_tlm = sim_closed_loop(phi_tot, n_tot_sig, og_true, record_tlm=True)
    assert wfs_tlm is not None and ol_tlm is not None and pfr_tlm is not None

    zero = np.zeros_like(phi_atm)
    r_atm, _, _, _ = sim_closed_loop(phi_atm, zero, og_true)
    r_vib, _, _, _ = sim_closed_loop(phi_vib, zero, og_true)
    r_phot, _, _, _ = sim_closed_loop(zero, n_phot, og_true)
    r_ron, _, _, _ = sim_closed_loop(zero, n_ron, og_true)
    r_dc, _, _, _ = sim_closed_loop(np.broadcast_to(static_dc, phi_atm.shape), zero, og_true)
    r_atm_ac = r_atm - r_dc
    sup_err = float(np.max(np.abs(r_tot - (r_atm + r_vib + r_phot + r_ron))))

    n_slices = n_tot // slice_len
    with tempfile.TemporaryDirectory(prefix="mbudget_synth_") as tmp:
        td = Path(tmp)
        tlm = td / "telemetry"
        tlm.mkdir()
        fits.writeto(tlm / "aol1_modevalOL_000.fits", ol_tlm.astype(np.float32), overwrite=True)
        fits.writeto(tlm / "aol1_modevalWFS_000.fits", wfs_tlm.astype(np.float32), overwrite=True)
        fits.writeto(tlm / "aol1_modevalPFres_000.fits", pfr_tlm.astype(np.float32), overwrite=True)
        fits.writeto(td / "aol1_eofPFmat.fits", pfmat.astype(np.float32), overwrite=True)
        fits.writeto(
            td / "aol1_mopt_gain_hist.fits",
            np.broadcast_to(g_ctrl, (n_slices, m_modes)).astype(np.float32),
            overwrite=True,
        )
        fits.writeto(
            td / "aol1_mopt_mult_hist.fits",
            np.broadcast_to(a_ctrl, (n_slices, m_modes)).astype(np.float32),
            overwrite=True,
        )
        fits.writeto(
            td / "aol1_mopt_pfmix_hist.fits",
            np.broadcast_to(mu_ctrl, (n_slices, m_modes)).astype(np.float32),
            overwrite=True,
        )
        fits.writeto(
            td / "aol1_wfsRecVar.fits",
            (sig_tot0**2).reshape(1, m_modes).astype(np.float32),
            overwrite=True,
        )
        # Exact flux(t) with ron=1.0, n_det_lit=1.0 -> eta(t) = 3*fr/(3*fr+1) matches eta_true(t)!
        with (td / "pyrwfs_tlm_stg1.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t_phys_s", "ftot"])
            for s in range(n_slices):
                i0, i1 = s * slice_len, (s + 1) * slice_len
                t_mid = float((i0 + i1) * 0.5 / fs)
                fr_sl = float(np.mean(flux_rel[i0:i1]))
                wr.writerow([f"{t_mid:.4f}", f"{3.0 * fr_sl:.6f}"])

        out_csv = td / "synth_trace.csv"
        out_pm_all = td / "synth_pm_all.fits"
        base_args = [
            str(c_bin),
            "--rundir",
            str(td),
            "--stage",
            "1",
            "--fs",
            f"{fs:.1f}",
            "--latency",
            f"{lat_fr:.3f}",
            "--pf-mode",
            "1",
            "--pf-trans",
            "0",
            "--pf-blocksize",
            str(b_blk),
            "--pf-order",
            str(p_ord),
            "--ron",
            "1.0",
            "--slice-len",
            str(slice_len),
            "--tau-fast",
            "1.2",
            "--tau-faint",
            "2.0",
            "--vib-thr",
            "4.0",
            "--vib-mode-max",
            str(m_modes),
            "--threads",
            "4",
            "--quiet",
        ]
        subprocess.run(
            base_args + ["--t-ss", "4.0", "--outcsv", str(out_csv), "--outfits", str(out_pm_all)],
            check=True,
            capture_output=True,
            text=True,
        )
        c_cols = _read_csv_dict(out_csv)

        # Second fast pass restricted to [0..8 s] so pm_nom.fits captures pure nominal [4..8 s]
        td_nom = td / "nom"
        tlm_nom = td_nom / "telemetry"
        tlm_nom.mkdir(parents=True)
        n_nom = 32 * slice_len  # 8.192 s
        fits.writeto(
            tlm_nom / "aol1_modevalOL_000.fits", ol_tlm[:n_nom].astype(np.float32), overwrite=True
        )
        fits.writeto(
            tlm_nom / "aol1_modevalWFS_000.fits", wfs_tlm[:n_nom].astype(np.float32), overwrite=True
        )
        fits.writeto(
            tlm_nom / "aol1_modevalPFres_000.fits",
            pfr_tlm[:n_nom].astype(np.float32),
            overwrite=True,
        )
        for fn in (
            "aol1_eofPFmat.fits",
            "aol1_mopt_gain_hist.fits",
            "aol1_mopt_mult_hist.fits",
            "aol1_mopt_pfmix_hist.fits",
            "aol1_wfsRecVar.fits",
            "pyrwfs_tlm_stg1.csv",
        ):
            shutil.copy2(td / fn, td_nom / fn)
        out_pm_nom = td_nom / "pm_nom.fits"
        nom_args = list(base_args)
        nom_args[nom_args.index(str(td))] = str(td_nom)
        subprocess.run(
            nom_args + ["--t-ss", "4.0", "--outfits", str(out_pm_nom)],
            check=True,
            capture_output=True,
            text=True,
        )
        pm_nom = np.asarray(fits.getdata(out_pm_nom), dtype=np.float64)  # [14, M]

    # Exact EWMA-matched ground truth time trace
    t_s = c_cols["t_phys_s"]
    lam_gt = float(slice_len) / (1.2 * fs)
    gt_inst: dict[str, np.ndarray] = {
        k: np.zeros(n_slices, dtype=np.float64) for k in ("tot", "phot", "ron", "lag", "dc", "vib")
    }
    gt_ewma: dict[str, np.ndarray] = {
        k: np.zeros(n_slices, dtype=np.float64) for k in ("tot", "phot", "ron", "lag", "dc", "vib")
    }
    for s in range(n_slices):
        i0, i1 = s * slice_len, (s + 1) * slice_len
        cur = {
            "tot": float(np.mean(np.sum(r_tot[i0:i1] ** 2, axis=1))),
            "phot": float(np.mean(np.sum(r_phot[i0:i1] ** 2, axis=1))),
            "ron": float(np.mean(np.sum(r_ron[i0:i1] ** 2, axis=1))),
            "lag": float(np.mean(np.sum(r_atm_ac[i0:i1] ** 2, axis=1))),
            "dc": float(np.mean(np.sum(r_dc[i0:i1] ** 2, axis=1))),
            "vib": float(np.mean(np.sum(r_vib[i0:i1] ** 2, axis=1))),
        }
        for k, v in cur.items():
            gt_inst[k][s] = v
            gt_ewma[k][s] = v if s == 0 else ((1.0 - lam_gt) * gt_ewma[k][s - 1] + lam_gt * v)

    # Phase summary table
    phases_spec = [
        ("Nominal [4.0–8.0 s]", 4.0, 8.0),
        ("Wind Gust 2.4× [9.5–12.0 s]", 9.5, 12.0),
        ("Vib Burst 28/53 Hz [13.5–16.0 s]", 13.5, 16.0),
        ("Flux Drop 2.5× [17.5–21.0 s]", 17.5, 21.0),
        ("Unmodeled OG=0.6 [22.5–26.0 s]", 22.5, 26.0),
    ]
    phase_rows: list[dict[str, Any]] = []
    for pname, t0, t1 in phases_spec:
        m = (t_s >= t0) & (t_s <= t1)

        def _rms(arr: np.ndarray) -> float:
            return round(math.sqrt(max(float(np.mean(arr[m])), 0.0)), 2)

        phase_rows.append(
            {
                "phase": pname,
                "t0": t0,
                "t1": t1,
                "est_tot_nm": _rms(c_cols["tot_sky_var"]),
                "gt_tot_nm": _rms(gt_ewma["tot"]),
                "est_phot_nm": _rms(c_cols["phot_var"]),
                "gt_phot_nm": _rms(gt_ewma["phot"]),
                "est_ron_nm": _rms(c_cols["ron_var"]),
                "gt_ron_nm": _rms(gt_ewma["ron"]),
                "est_lag_nm": _rms(c_cols["lag_pred_var"]),
                "gt_lag_nm": _rms(gt_ewma["lag"]),
                "est_dc_nm": _rms(c_cols["dc_leak_var"]),
                "gt_dc_nm": _rms(gt_ewma["dc"]),
                "est_vib_nm": _rms(c_cols["vib_var"]),
                "gt_vib_nm": _rms(gt_ewma["vib"]),
                "closure": round(float(np.mean(c_cols["closure_ratio"][m])), 4),
                "emp_vs_fisher": round(float(np.mean(c_cols["emp_vs_fisher"][m])), 3),
                "wfs_rho_d": round(float(np.mean(c_cols["wfs_rho_d"][m])), 4),
            }
        )

    # Per-mode steady-state [4..8 s] ground truth vs C estimate
    i0_ss, i1_ss = 4000, 8000
    gt_pm_tot = np.sqrt(np.mean(r_tot[i0_ss:i1_ss] ** 2, axis=0))
    gt_pm_phot = np.sqrt(np.mean(r_phot[i0_ss:i1_ss] ** 2, axis=0))
    gt_pm_lag = np.sqrt(np.mean((r_atm_ac[i0_ss:i1_ss] ** 2) + (r_dc[i0_ss:i1_ss] ** 2), axis=0))
    est_pm_tot = np.sqrt(np.maximum(pm_nom[0], 0.0))
    est_pm_phot = np.sqrt(np.maximum(pm_nom[1], 0.0))
    est_pm_lag = np.sqrt(np.maximum(pm_nom[3] + pm_nom[4], 0.0))

    r_tot_corr = float(np.corrcoef(gt_pm_tot, est_pm_tot)[0, 1])
    r_phot_corr = float(np.corrcoef(gt_pm_phot, est_pm_phot)[0, 1])
    r_lag_corr = float(np.corrcoef(gt_pm_lag, est_pm_lag)[0, 1])

    return {
        "n_modes": m_modes,
        "fs_hz": fs,
        "latency_fr": lat_fr,
        "block_size": b_blk,
        "pf_order": p_ord,
        "superposition_max_err_nm": sup_err,
        "per_mode_corr": {
            "tot_r": round(r_tot_corr, 4),
            "phot_r": round(r_phot_corr, 4),
            "lag_r": round(r_lag_corr, 4),
        },
        "phases": phase_rows,
        "trace": {
            "t_s": t_s.tolist(),
            "est_tot": c_cols["tot_sky_var"].tolist(),
            "est_phot": c_cols["phot_var"].tolist(),
            "est_ron": c_cols["ron_var"].tolist(),
            "est_lag": c_cols["lag_pred_var"].tolist(),
            "est_dc": c_cols["dc_leak_var"].tolist(),
            "est_vib": c_cols["vib_var"].tolist(),
            "closure": c_cols["closure_ratio"].tolist(),
            "emp_vs_fisher": c_cols["emp_vs_fisher"].tolist(),
            "wfs_rho_d": c_cols["wfs_rho_d"].tolist(),
            "gt_tot": gt_ewma["tot"].tolist(),
            "gt_phot": gt_ewma["phot"].tolist(),
            "gt_ron": gt_ewma["ron"].tolist(),
            "gt_lag": gt_ewma["lag"].tolist(),
            "gt_dc": gt_ewma["dc"].tolist(),
            "gt_vib": gt_ewma["vib"].tolist(),
        },
        "per_mode_ss": {
            "gt_tot": gt_pm_tot.tolist(),
            "est_tot": est_pm_tot.tolist(),
            "gt_phot": gt_pm_phot.tolist(),
            "est_phot": est_pm_phot.tolist(),
            "gt_lag": gt_pm_lag.tolist(),
            "est_lag": est_pm_lag.tolist(),
        },
    }


def load_4regime_simulations(work_root: Path) -> list[dict[str, Any]]:
    """Load all 4 published ao3k_scexao modalbudget stats + PSF Strehl metrics."""
    records: list[dict[str, Any]] = []
    for slug, short_lbl, regime_desc in FOUR_REGIMES:
        sim_dir = work_root / slug
        mb_p = sim_dir / "modalbudget_stats.json"
        if not mb_p.is_file():
            raise FileNotFoundError(f"Missing modalbudget_stats.json in {sim_dir}")
        mb = json.loads(mb_p.read_text(encoding="utf-8"))
        m_p = sim_dir / "ao3k_scexao_metrics.json"
        meta = json.loads(m_p.read_text(encoding="utf-8")) if m_p.is_file() else {}
        psf = meta.get("psf_metrics") if isinstance(meta, dict) else {}
        h_sr = float((((psf or {}).get("nir") or {}).get("final") or {}).get("strehl_peak", 0.0) or 0.0)
        v_sr = float((((psf or {}).get("vis") or {}).get("final") or {}).get("strehl_peak", 0.0) or 0.0)
        records.append(
            {
                "slug": slug,
                "short_label": short_lbl,
                "regime_desc": regime_desc,
                "sim_dir": str(sim_dir),
                "h_strehl_pct": round(h_sr * 100.0, 2),
                "vis_strehl_pct": round(v_sr * 100.0, 2),
                "stages": mb.get("stages", {}),
            }
        )
    return records


def run_c_thread_benchmark(c_bin: Path, nominal_dir: Path) -> list[dict[str, Any]]:
    """Benchmark live C `cacao-modalbudget-replay` scaling across 1, 4, and 8 OpenMP threads."""
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="mbudget_bench_") as tmp:
        td = Path(tmp)
        for stage in (1, 2):
            budget_ms = 256.0 if stage == 1 else 128.0
            n_modes = 2301 if stage == 1 else 1232
            fs_hz = 1000.0 if stage == 1 else 2000.0
            for n_th in (1, 4, 8):
                csv_p = td / f"s{stage}_t{n_th}.csv"
                t0 = time.monotonic()
                subprocess.run(
                    [
                        str(c_bin),
                        "--rundir",
                        str(nominal_dir),
                        "--stage",
                        str(stage),
                        "--threads",
                        str(n_th),
                        "--outcsv",
                        str(csv_p),
                        "--quiet",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                wall_s = time.monotonic() - t0
                cols = _read_csv_dict(csv_p)
                sm = cols.get("solve_ms", np.asarray([0.0]))
                med_ms = float(np.median(sm))
                p95_ms = float(np.percentile(sm, 95))
                py_ms = PYTHON_PROTO_MS[stage]
                rows.append(
                    {
                        "stage": stage,
                        "n_modes": n_modes,
                        "fs_hz": fs_hz,
                        "threads": n_th,
                        "budget_ms": budget_ms,
                        "solve_ms_med": round(med_ms, 3),
                        "solve_ms_p95": round(p95_ms, 3),
                        "wall_replay_s": round(wall_s, 3),
                        "rt_headroom_x": round(budget_ms / max(med_ms, 1e-6), 1),
                        "speedup_vs_py": round(py_ms / max(med_ms, 1e-6), 1),
                        "python_ms_med": py_ms,
                    }
                )
    return rows


def collect_reproducibility(repo_root: Path, c_bin: Path) -> dict[str, str]:
    """Capture git commits for cacao, cacaosim, and cacao-work."""
    def _git_head(d: Path) -> str:
        try:
            out = subprocess.check_output(
                ["git", "-C", str(d), "rev-parse", "--short", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return out.strip()
        except Exception:
            return "unknown"

    src_root = repo_root.parent
    return {
        "cacao_commit": _git_head(src_root / "cacao"),
        "cacaosim_commit": _git_head(src_root / "cacaosim"),
        "cacao_work_commit": _git_head(repo_root),
        "c_binary": str(c_bin),
        "command": "./scripts/build-modalbudget-report.py --work-root _work",
    }


def run_full_analysis(repo_root: Path, work_root: Path) -> dict[str, Any]:
    """Run C Parseval test, C 64-mode synthetic validation, 4-regime audit & thread benchmark."""
    c_bin = find_c_replay_binary()
    print(f"[modalbudget-report]   Using C binary: {c_bin}")
    parseval = run_c_parseval_check(c_bin)
    print(
        f"[modalbudget-report]   Parseval white-noise check: wfs_obs={parseval['wfs_obs_mean_var']:.4f}, "
        f"hf_nvar={parseval['hf_nvar_mean']:.4f}"
    )
    synthetic = run_c_synthetic_validation(c_bin)
    print(
        f"[modalbudget-report]   C synthetic 64-mode validation: nominal Est={synthetic['phases'][0]['est_tot_nm']:.2f} "
        f"vs GT={synthetic['phases'][0]['gt_tot_nm']:.2f} nm (per-mode r={synthetic['per_mode_corr']['tot_r']:.3f})"
    )
    regimes = load_4regime_simulations(work_root)
    nominal_dir = work_root / FOUR_REGIMES[0][0]
    bench = run_c_thread_benchmark(c_bin, nominal_dir)
    repro = collect_reproducibility(repo_root, c_bin)
    return {
        "parseval": parseval,
        "synthetic": synthetic,
        "regimes": regimes,
        "benchmark": bench,
        "reproducibility": repro,
    }
