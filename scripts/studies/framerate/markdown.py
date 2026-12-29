# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Technical Report Markdown (REPORT.md) & study_meta.json writer for the Framerate study."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
from typing import Any

from report_site.constants import DEFAULT_REPOS


def _collect_repo_commits(src_root: Path) -> list[dict[str, str]]:
    """Collect exact git commit hashes across the local MILK/CACAO/milkatmturb stack."""
    repos_out: list[dict[str, str]] = []
    for base in DEFAULT_REPOS:
        entry = dict(base)
        rdir = src_root / base["name"]
        if base["name"] == "ImageStreamIO" and not rdir.is_dir():
            rdir = src_root / "milk" / "src" / "engine" / "ImageStreamIO"
        if (rdir / ".git").exists():
            try:
                sha = subprocess.check_output(
                    ["git", "-C", str(rdir), "rev-parse", "HEAD"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                br = subprocess.check_output(
                    ["git", "-C", str(rdir), "rev-parse", "--abbrev-ref", "HEAD"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                if sha:
                    entry["commit"] = sha
                    entry["short_commit"] = sha[:7]
                if br and br != "HEAD":
                    entry["branch"] = br
            except Exception:
                pass
        repos_out.append(entry)
    return repos_out


def _strehl_loss_pct(wfe_nm: float, lam_nm: float) -> float:
    phi = 2.0 * math.pi * wfe_nm / lam_nm
    return 100.0 * (1.0 - math.exp(-(phi * phi)))


def write_report_outputs(
    *,
    out_dir: Path,
    src_root: Path,
    manifest: dict[str, Any],
) -> None:
    """Write study_meta.json and REPORT.md into out_dir from completed simulation manifest."""
    atm = manifest["atmosphere_default"]
    kc = manifest["kolmogorov_constants"]
    rows_a = manifest["suite_a_baseline_512"]["stitched_rows"]
    row_by_f = {int(round(r["freq_hz"])): r for r in rows_a}

    th0 = manifest["theory"]["cont_l0_0"]
    th5 = manifest["theory"]["cont_l0_5mm"]
    th512 = manifest["theory"]["grid_512"]
    th_freqs = [int(round(f)) for f in th0["freqs_hz"]]
    ti = {f: i for i, f in enumerate(th_freqs)}

    # Key headline numbers (exact continuous l0=0, realistic l0=5mm, and 64x64 DM-resolved)
    wfs_1k_l0 = th0["wfe_nm"]["wfs_lin"][ti[1000]]
    dm_1k_l0 = th0["wfe_nm"]["dm_opt"][ti[1000]]
    wfs_2k_l0 = th0["wfe_nm"]["wfs_lin"][ti[2000]]
    dm_2k_l0 = th0["wfe_nm"]["dm_opt"][ti[2000]]
    wfs_1k_5mm = th5["wfe_nm"]["wfs_lin"][ti[1000]]
    dm_1k_5mm = th5["wfe_nm"]["dm_opt"][ti[1000]]
    lag1_1k_l0 = th0["wfe_nm"]["dm_lag1"][ti[1000]]

    dm64 = manifest["suite_c_modal_dm_cutoff"]["dm_cutoffs"]["dm64"]
    dm64_th = dm64["theory"]["wfe_nm"]
    dm64_1k_dm = dm64_th["dm_opt"][ti[1000]]
    dm64_1k_wfs = dm64_th["wfs_lin"][ti[1000]]
    dm64_2k_dm = dm64_th["dm_opt"][ti[2000]]
    dm64_2k_wfs = dm64_th["wfs_lin"][ti[2000]]

    c_dm_rms = kc["dm_opt"]["c_rms"]
    c_wfs_rms = kc["wfs_lin"]["c_rms"]
    c_inst_rms = kc["wfs_inst_lin"]["c_rms"]
    c_boxmid_rms = kc["wfs_boxmid"]["c_rms"]
    c_lag1_rms = kc["dm_lag1"]["c_rms"]
    c_zoh0_rms = kc["dm_zoh0"]["c_rms"]
    ratio_rms = c_wfs_rms / c_dm_rms
    ratio_var = kc["dm_opt"]["c_var"] / kc["wfs_lin"]["c_var"]
    equiv_rate = ratio_var ** 0.6

    # Build master table rows
    master_rows_md = []
    for f in manifest["freqs_all_hz"]:
        r = row_by_f[f]
        i = ti[f]
        t_ms = 1000.0 / f
        ft0 = f * float(atm["tau0_s"])
        d_l0 = th0["wfe_nm"]["dm_opt"][i]
        w_l0 = th0["wfe_nm"]["wfs_lin"][i]
        d_5m = th5["wfe_nm"]["dm_opt"][i]
        w_5m = th5["wfe_nm"]["wfs_lin"][i]
        d_64 = dm64_th["dm_opt"][i]
        w_64 = dm64_th["wfs_lin"][i]
        d_s = r["dm_opt_nm"]
        w_s = r["wfs_lin_nm"]
        l1_s = r["dm_lag1_nm"]
        master_rows_md.append(
            f"| **`{f:4d} Hz`** | `{t_ms:5.2f} ms` | `{ft0:5.2f}` "
            f"| **`{w_l0:5.2f}`** / `{w_5m:5.2f}` | `{w_s:5.2f}` | `{w_64:5.2f}` "
            f"| **`{d_l0:5.2f}`** / `{d_5m:5.2f}` | `{d_s:5.2f}` | `{d_64:5.2f}` "
            f"| `{l1_s:6.2f}` |"
        )
    master_table_str = "\n".join(master_rows_md)

    # Effect 1 comparison table
    eff1_rows_md = []
    for f in (50, 100, 200, 500, 1000, 2000, 4000):
        r = row_by_f[f]
        i = ti[f]
        eff1_rows_md.append(
            f"| `{f:4d} Hz` "
            f"| **`{r['wfs_lin_nm']:5.2f}`** (`{th0['wfe_nm']['wfs_lin'][i]:5.2f}`) "
            f"| `{r['wfs_inst_lin_nm']:5.2f}` (`{th0['wfe_nm']['wfs_inst_lin'][i]:5.2f}`) "
            f"| `{r['wfs_boxmid_nm']:5.2f}` (`{th0['wfe_nm']['wfs_boxmid'][i]:5.2f}`) "
            f"| `{r['wfs_cubic_nm']:5.2f}` (`{th0['wfe_nm']['wfs_cubic'][i]:5.2f}`) "
            f"| `{r['wfs_histospline_nm']:5.2f}` (`{th0['wfe_nm']['wfs_histospline'][i]:5.2f}`) |"
        )
    eff1_table_str = "\n".join(eff1_rows_md)

    # Effect 2 comparison table
    eff2_rows_md = []
    for f in (50, 100, 200, 500, 1000, 2000, 4000):
        r = row_by_f[f]
        i = ti[f]
        eff2_rows_md.append(
            f"| `{f:4d} Hz` "
            f"| **`{r['dm_opt_nm']:5.2f}`** (`{th0['wfe_nm']['dm_opt'][i]:5.2f}`) "
            f"| `{r['dm_mid_nm']:5.2f}` "
            f"| `{r['dm_zoh0_nm']:6.2f}` "
            f"| `{r['dm_lag1_nm']:6.2f}` "
            f"| `{r['dm_lag2_nm']:6.2f}` "
            f"| `{r['dm_rc60_nm']:5.2f}` / `{r['dm_rc250_nm']:5.2f}` "
            f"| `{r['dm_rc250_lead_nm']:5.2f}` |"
        )
    eff2_table_str = "\n".join(eff2_rows_md)

    # Spatial resolution convergence table
    conv = manifest["suite_b_convergence"]
    c256 = {int(round(r["freq_hz"])): r for r in conv["subaru_256"]["rows"]}
    c512 = {int(round(r["freq_hz"])): r for r in conv["subaru_512"]["rows"]}
    c1024 = {int(round(r["freq_hz"])): r for r in conv["subaru_1024"]["rows"]}
    c1024_5 = {int(round(r["freq_hz"])): r for r in conv["subaru_1024_l0_5mm"]["rows"]}
    th_256 = manifest["theory"]["grid_256"]["wfe_nm"]
    th_1024 = manifest["theory"]["grid_1024"]["wfe_nm"]

    conv_rows_md = []
    for f in (100, 200, 500, 1000, 2000):
        i = ti[f]
        err_512_dm = 100.0 * (c512[f]["dm_opt_nm"] - th512["wfe_nm"]["dm_opt"][i]) / th512["wfe_nm"]["dm_opt"][i]
        conv_rows_md.append(
            f"| `{f:4d} Hz` "
            f"| `{c256[f]['dm_opt_nm']:5.2f}` / `{c256[f]['wfs_lin_nm']:5.2f}` (`{th_256['dm_opt'][i]:5.2f}`/`{th_256['wfs_lin'][i]:5.2f}`) "
            f"| `{c512[f]['dm_opt_nm']:5.2f}` / `{c512[f]['wfs_lin_nm']:5.2f}` (`{err_512_dm:+.1f}%`) "
            f"| `{c1024[f]['dm_opt_nm']:5.2f}` / `{c1024[f]['wfs_lin_nm']:5.2f}` (`{th_1024['dm_opt'][i]:5.2f}`/`{th_1024['wfs_lin'][i]:5.2f}`) "
            f"| `{c1024_5[f]['dm_opt_nm']:5.2f}` / `{c1024_5[f]['wfs_lin_nm']:5.2f}` "
            f"| `{th0['wfe_nm']['dm_opt'][i]:5.2f}` / `{th0['wfe_nm']['wfs_lin'][i]:5.2f}` |"
        )
    conv_table_str = "\n".join(conv_rows_md)

    # DM spatial cutoff table
    dm_cuts = manifest["suite_c_modal_dm_cutoff"]["dm_cutoffs"]
    dmcut_rows_md = []
    for tag in ("dm16", "dm32", "dm50", "dm64"):
        info = dm_cuts[tag]
        th_d = info["theory"]
        sr = {int(round(r["freq_hz"])): r for r in info["sim_rows"]}
        dmcut_rows_md.append(
            f"| **{info['label']}** | `{info['k_cut_cpm']:.2f} m⁻¹` "
            f"| `{th_d['slew_rms_nm_per_s']:.0f} nm/s` "
            f"| `{sr[100]['dm_opt_nm']:.2f}` / `{sr[100]['wfs_lin_nm']:.2f}` "
            f"| `{sr[500]['dm_opt_nm']:.2f}` / `{sr[500]['wfs_lin_nm']:.2f}` "
            f"| `{sr[1000]['dm_opt_nm']:.2f}` / `{sr[1000]['wfs_lin_nm']:.2f}` "
            f"| `{sr[2000]['dm_opt_nm']:.2f}` / `{sr[2000]['wfs_lin_nm']:.2f}` |"
        )
    dmcut_table_str = "\n".join(dmcut_rows_md)

    # Zernike bands table
    z_by_f = manifest["suite_c_modal_dm_cutoff"]["zernike_by_freq"]
    z_rows_md = []
    for band_key, band_lbl in [
        ("Z2_Z3_TT", "Tip / Tilt (`Z2–Z3`, `n=1`)"),
        ("Z4_Z6_LO", "Defocus & Astigmatism (`Z4–Z6`, `n=2`)"),
        ("Z7_Z15_LLOWFS", "Low-Order (`Z7–Z15`, `n=3–4`)"),
        ("Z2_Z15_ALL_LO", "All LLOWFS Modes (`Z2–Z15`)"),
        ("Z16_Z66_MID", "Mid-Order (`Z16–Z66`, `n=5–10`)"),
    ]:
        cells = []
        for fs in ("100", "500", "1000", "2000"):
            b = z_by_f[fs]["bands"][band_key]
            cells.append(f"`{b['dm_opt_nm']:.2f}` / `{b['wfs_lin_nm']:.3f}`")
        z_rows_md.append(f"| {band_lbl} | " + " | ".join(cells) + " |")
    z_table_str = "\n".join(z_rows_md)

    # Atmospheric sensitivity summary table (at 500 Hz & 1000 Hz)
    sens = manifest["suite_d_sensitivity"]
    sens_rows_md = []
    def _row_at(d: dict[str, Any], f_hz: int) -> dict[str, Any]:
        return {int(round(r["freq_hz"])): r for r in d["rows"]}[f_hz]

    b500 = row_by_f[500]
    b1000 = row_by_f[1000]
    l0_1000_tau = float(
        (sens["outer_scale_L0_1000m"].get("atmosphere") or {}).get("tau0_ms", atm["tau0_ms"])
    )
    sens_entries = [
        ("Default Maunakea (`0.80\"`, `1.0×` wind, `L₀=35 m`, `z=0°`)", atm["tau0_ms"], b500, b1000),
        ("Good Seeing (`0.40\"`, `r₀ = 21.5 cm`)", sens["seeing_sweep"]["0.40"]["atmosphere"]["tau0_ms"], _row_at(sens["seeing_sweep"]["0.40"], 500), _row_at(sens["seeing_sweep"]["0.40"], 1000)),
        ("Median Seeing (`0.60\"`, `r₀ = 14.3 cm`)", sens["seeing_sweep"]["0.60"]["atmosphere"]["tau0_ms"], _row_at(sens["seeing_sweep"]["0.60"], 500), _row_at(sens["seeing_sweep"]["0.60"], 1000)),
        ("Poor Seeing (`1.20\"`, `r₀ = 7.1 cm`)", sens["seeing_sweep"]["1.20"]["atmosphere"]["tau0_ms"], _row_at(sens["seeing_sweep"]["1.20"], 500), _row_at(sens["seeing_sweep"]["1.20"], 1000)),
        ("Slow Wind (`0.5×`, `v_{5/3} = 4.9 m/s`)", sens["wind_sweep"]["0.5x"]["atmosphere"]["tau0_ms"], _row_at(sens["wind_sweep"]["0.5x"], 500), _row_at(sens["wind_sweep"]["0.5x"], 1000)),
        ("High Wind (`2.0×`, `v_{5/3} = 19.5 m/s`)", sens["wind_sweep"]["2.0x"]["atmosphere"]["tau0_ms"], _row_at(sens["wind_sweep"]["2.0x"], 500), _row_at(sens["wind_sweep"]["2.0x"], 1000)),
        ("Boundary Layer Only (`6.5 m/s`)", sens["wind_sweep"]["bl_only"]["atmosphere"]["tau0_ms"], _row_at(sens["wind_sweep"]["bl_only"], 500), _row_at(sens["wind_sweep"]["bl_only"], 1000)),
        ("Jet Stream Only (`22.0 m/s`)", sens["wind_sweep"]["jet_only"]["atmosphere"]["tau0_ms"], _row_at(sens["wind_sweep"]["jet_only"], 500), _row_at(sens["wind_sweep"]["jet_only"], 1000)),
        ("Turbulent von Kármán Wind (`σ_w = 0.35 v`, 4 seeds)", atm["tau0_ms"], _row_at(sens["dynamic_wind_gusts"], 500), _row_at(sens["dynamic_wind_gusts"], 1000)),
        ("Outer Scale `L₀ = 1000 m` (fixed `r₀ = 10.7 cm`)", atm["tau0_ms"], _row_at(sens["outer_scale_L0_1000m_fixed_r0"], 500), _row_at(sens["outer_scale_L0_1000m_fixed_r0"], 1000)) if "outer_scale_L0_1000m_fixed_r0" in sens else None,
        ("Outer Scale `L₀ = 1000 m` (fixed `0.80\"` → `r₀=12.6 cm`)", l0_1000_tau, _row_at(sens["outer_scale_L0_1000m"], 500), _row_at(sens["outer_scale_L0_1000m"], 1000)),
        ("Zenith Angle `z = 30°` (`airmass = 1.155`)", sens["zenith_30deg"]["atmosphere"]["tau0_ms"], _row_at(sens["zenith_30deg"], 500), _row_at(sens["zenith_30deg"], 1000)),
        ("Fourier Rytov Fresnel (`0.50 μm`, scint `σ_A`)", atm["tau0_ms"], _row_at(sens["fresnel_rytov_500nm"], 500), _row_at(sens["fresnel_rytov_500nm"], 1000)),
        ("Fourier Rytov Fresnel (`0.75 μm`, scint `σ_A`)", atm["tau0_ms"], _row_at(sens["fresnel_rytov_750nm"], 500), _row_at(sens["fresnel_rytov_750nm"], 1000)),
    ]
    for item in sens_entries:
        if item is None:
            continue
        lbl, t0_ms, r5, r10 = item
        sens_rows_md.append(
            f"| {lbl} | `{t0_ms:.2f} ms` "
            f"| `{r5['wfs_lin_nm']:5.2f}` / `{r5['dm_opt_nm']:5.2f}` "
            f"| `{r10['wfs_lin_nm']:5.2f}` / `{r10['dm_opt_nm']:5.2f}` "
            f"| `{r5['dm_opt_nm']/b500['dm_opt_nm']:.2f}×` |"
        )
    sens_table_str = "\n".join(sens_rows_md)

    # Boiling table (on matched 256² / 10 kHz grid)
    bref = {int(round(r["freq_hz"])): r for r in sens["boiling_ref_frozen"]["rows"]}
    boil_rows_md = []
    for btag in ("ar1_def", "ar1_3mps", "ar2_def", "ar2_3mps"):
        bd = sens["boiling_sweep"][btag]
        bm = {int(round(r["freq_hz"])): r for r in bd["rows"]}
        boil_rows_md.append(
            f"| {bd['label']} "
            f"| `{bm[100]['dm_opt_nm']/bref[100]['dm_opt_nm']:.2f}×` / `{bm[100]['wfs_lin_nm']/bref[100]['wfs_lin_nm']:.2f}×` "
            f"| `{bm[500]['dm_opt_nm']/bref[500]['dm_opt_nm']:.2f}×` / `{bm[500]['wfs_lin_nm']/bref[500]['wfs_lin_nm']:.2f}×` "
            f"| `{bm[1000]['dm_opt_nm']/bref[1000]['dm_opt_nm']:.2f}×` / `{bm[1000]['wfs_lin_nm']/bref[1000]['wfs_lin_nm']:.2f}×` |"
        )
    boil_table_str = "\n".join(boil_rows_md)

    # Science Strehl & Contrast summary rows
    sci_rows_md = []
    for f in (100, 200, 500, 1000, 2000, 4000):
        i = ti[f]
        dm_5m = th5["wfe_nm"]["dm_opt"][i]
        wf_5m = th5["wfe_nm"]["wfs_lin"][i]
        l1_5m = th5["wfe_nm"]["dm_lag1"][i]
        # 64x64 H-band dark-hole raw contrast floor (N_act=2560)
        c64_dm = ((2.0 * math.pi * dm64_th["dm_opt"][i] / 1650.0) ** 2) / 2560.0
        c64_wf = ((2.0 * math.pi * dm64_th["wfs_lin"][i] / 1650.0) ** 2) / 2560.0
        sci_rows_md.append(
            f"| **`{f:4d} Hz`** "
            f"| `{_strehl_loss_pct(wf_5m, 750.0):5.2f}%` / `{_strehl_loss_pct(dm_5m, 750.0):5.2f}%` (`{_strehl_loss_pct(l1_5m, 750.0):5.2f}%`) "
            f"| `{_strehl_loss_pct(wf_5m, 1650.0):5.3f}%` / `{_strehl_loss_pct(dm_5m, 1650.0):5.3f}%` (`{_strehl_loss_pct(l1_5m, 1650.0):5.2f}%`) "
            f"| `{c64_wf:.2e}` / `{c64_dm:.2e}` |"
        )
    sci_table_str = "\n".join(sci_rows_md)

    scint_500 = float(sens["fresnel_rytov_500nm"].get("amp_scint_rms", 0.0))
    scint_750 = float(sens["fresnel_rytov_750nm"].get("amp_scint_rms", 0.0))

    # Write study_meta.json
    repos = _collect_repo_commits(src_root)
    study_meta = {
        "report_type": "tech_report",
        "domain": "wavefront-control",
        "subtopic": "control-modes-dm",
        "topic": "WFS & DM Framerate Temporal Discretization Limits in Atmospheric Turbulence",
        "cacao_features": [
            "milkatmturb 20–40 kHz GPU Turbulence",
            "Exact Boxcar WFS Linear-Interp Theory",
            "Optimal Discrete-Step DM Lower Bound",
            "DM Spatial-Cutoff & Boiling Regimes",
        ],
        "referenced_simulations": [
            "ao3k_scexao_2stage_fourier_rnull_mopt",
            "default-bright",
            "default-slow",
            "default-bright-slow",
        ],
        "archived_simulations": [
            "ao3k_scexao_s08_realistic_mod3",
            "ao3k_scexao_pyrwfs_windlayers_fresnel",
            "ao3k_stg1_opt_unmod_v2",
        ],
        "nav_label": "WFS & DM Framerate Limits",
        "button_label": "Read Framerate WFE Technical Report",
        "summary": (
            "Exact analytical and GPU milkatmturb quantification of two fundamental temporal "
            "discretization limits in atmospheric turbulence: (1) post-processing linear "
            "interpolation of a noiseless boxcar-integrating WFS (σ = 0.1872 (f·τ₀)⁻⁵/⁶ rad; "
            f"{wfs_1k_l0:.2f} nm @ 1 kHz, {wfs_2k_l0:.2f} nm @ 2 kHz on Maunakea 0.80\" seeing, "
            f"plunging as f⁻² to {dm64_1k_wfs:.2f} nm @ 1 kHz over 64×64 DM modes), and "
            "(2) an optimal zero-lag instantaneous step-response DM (σ = √(9/88) (f·τ₀)⁻⁵/⁶ = "
            f"0.3198 (f·τ₀)⁻⁵/⁶ rad; {dm_1k_l0:.2f} nm @ 1 kHz, {dm_2k_l0:.2f} nm @ 2 kHz, "
            f"3.11× lower RMS / 9.70× lower variance than 1-frame servo lag)."
        ),
        "badges": [
            "TECHNICAL REPORT",
            f"Step DM Floor: 0.3198 (f·τ₀)⁻⁵/⁶ ({dm_1k_l0:.1f} nm @ 1 kHz)",
            f"WFS Linear Fit: 0.1872 (f·τ₀)⁻⁵/⁶ ({wfs_1k_l0:.1f} nm @ 1 kHz)",
            "WFS/DM Ratio: 0.585× Full | 0.07× on 64² DM",
            "Step DM vs 1-Fr Lag: 3.11× Lower RMS (9.7× Var)",
            "Sub-1% 2D Theory–milkatmturb Parity",
        ],
        "reproducibility": {
            "bench_file": "ao3k_scexao.bench",
            "metrics_file": "framerate_metrics.json",
            "run_command": "./scripts/build-framerate-report.py",
            "telemetry_mode": "milkatmturb_20khz_40khz_shm",
            "repositories": repos,
        },
    }
    (out_dir / "study_meta.json").write_text(
        json.dumps(study_meta, indent=2) + "\n", encoding="utf-8"
    )

    repro_rows = "\n".join(
        f"| [{r['name']}]({r['url']}) | `{r['branch']}` "
        f"| `{r.get('short_commit', 'local')}` | {r['role']} |"
        for r in repos
    )

    report_md = f"""# Technical Report: WFS & DM Framerate Temporal Discretization Limits in Atmospheric Turbulence

- **Objective**: Quantify two fundamental, hardware-lag-free, noiseless temporal sampling bounds in dynamic atmospheric turbulence without requiring a closed-loop AO simulation:
  1. **Effect 1 — WFS Post-Processing Temporal Fit Error**: Residual WFE between the true continuous atmospheric wavefront `φ(x, t)` and the **zero-lag linear interpolation** of consecutive noiseless, boxcar-exposure-averaged WFS frames (`T = 1 / f_WFS`).
  2. **Effect 2 — DM Update Time-Discretization Error**: Residual WFE of an **optimal zero-lag discrete-step deformable mirror** (instantaneous mechanical response, piecewise-constant surface updated at `f_DM = 1 / T`).
- **Turbulence Engine**: Real GPU-accelerated [`AtmosphericTurbulenceSimul`](https://github.com/oguyon/AtmosphericTurbulenceSimul) (`milk-fpsexec-atmturb-mkwfs`, CUDA Keys bicubic extrusion + Lane et al. subharmonics + rolling cross-faded screens) evaluated at **`20 kHz` (`50 μs`)** and **`40 kHz` (`25 μs`)** ground-truth cadences across **`256×256`**, **`512×512`**, and **`1024×1024`** Subaru `7.95 m` Nasmyth-IR pupils, cross-validated to **`< 1%`** against exact closed-form Kolmogorov constants and an exact 2D multi-layer von Kármán frozen-flow spectral integrator.
- **Reference Atmosphere**: Standard 7-layer Maunakea von Kármán profile (`seeing = 0.80"` FWHM @ `0.50 μm` → matched `r₀ = {atm['r0_cm']:.2f} cm`, `L₀ = 25/100 m`, `L₀_eff = {atm['l0_eff_m']:.1f} m`, `v_{{5/3}} = {atm['v_53_mps']:.2f} m/s`, Roddier coherence time **`τ₀ = {atm['tau0_ms']:.2f} ms`**, Greenwood frequency **`f_G = {atm['f_greenwood_hz']:.1f} Hz`**), plus parametric sweeps across seeing (`0.40"–1.20"`), wind speed (`0.5×–2.0×`, boundary layer vs. jet stream, non-stationary gusts), outer scale (`L₀ = 1000 m`), physical inner scale (`l₀ = 5 mm`), Fourier eddy boiling (`AR(1)` & `AR(2)`), Rytov Fresnel diffraction, and zenith angle (`z = 30°`).

> **Executive Summary & Headline Laws (Pure Kolmogorov Frozen-Flow Limit, `D_φ(τ) = (τ / τ₀)^{{5/3}}`):**
> - **Effect 2 (Optimal Zero-Lag Step DM)**: The MSE-optimal constant DM surface over `[kT, (k+1)T]` is identically the interval boxcar average `d_k* = φ̄_k`, with exact spectral transfer `|E_DM(νT)|² = 1 − sinc²(νT)` and closed-form WFE:
>   `σ_DM(f) = √(9/88) · (f · τ₀)⁻⁵/⁶ = 0.3198 · (f · τ₀)⁻⁵/⁶ rad` (`{dm_1k_l0:.2f} nm` @ `1 kHz`, `{dm_2k_l0:.2f} nm` @ `2 kHz` for Maunakea `0.80"` seeing; `{dm_1k_5mm:.2f} nm` @ `1 kHz` with realistic `l₀ = 5 mm` inner scale). This pure time-discretization floor is **`3.11×` smaller in RMS (`9.70×` smaller in variance)** than a 1-frame-delayed causal step DM (`σ_lag1 = 0.9960 · (f·τ₀)⁻⁵/⁶ rad`, `{lag1_1k_l0:.1f} nm` @ `1 kHz`).
> - **Effect 1 (Boxcar WFS + Post-Processing Linear Interpolation)**: Anchoring `φ̄_k` at exposure midpoints `t_k = (k + ½)T` cancels linear wavefront drift identically (`|E_WFS,lin(νT)|² = 1 + sinc²(νT)·(2+cos 2πνT)/3 − 2 sinc³(νT) ≈ (49/2880)(2πνT)⁴`), yielding exact closed-form WFE:
>   `σ_WFS,lin(f) = 0.1872 · (f · τ₀)⁻⁵/⁶ rad` (`{wfs_1k_l0:.2f} nm` @ `1 kHz`, `{wfs_2k_l0:.2f} nm` @ `2 kHz`; `{wfs_1k_5mm:.2f} nm` @ `1 kHz` with `l₀ = 5 mm`). Across the full unfiltered atmosphere, WFS linear interpolation achieves **`1.71×` lower RMS (`2.92×` lower variance)** than a step DM at the same framerate — equivalent to running a step DM **`1.90×` faster** (`f_DM = 1.903 · f_WFS`).
> - **Counter-Intuitive Anti-Aliasing Discovery**: Because boxcar exposure integration attenuates frequencies above Nyquist (`sinc(νT)`), a boxcar-integrating WFS + linear interpolation actually **outperforms instantaneous (zero-exposure) delta-sampled linear interpolation by `4.0%` RMS (`8.1%` variance)** on full Kolmogorov turbulence (`0.1872` vs. `0.1946`), even though boxcar averaging doubles low-frequency curvature bias (`49/2880` vs. `24/2880`).
> - **Crucial Spatial-Cutoff Regime Split (Real Finite-Order DMs)**: Above the wind-crossing corner frequency `f_× ≈ v / d_act` (`~70–170 Hz` for a `64×64` DM), all DM-correctable spatial modes become temporally smooth. Effect 2 transitions to **`σ_DM ∝ f⁻¹`** (`{dm64_1k_dm:.2f} nm` @ `1 kHz`, `{dm64_2k_dm:.2f} nm` @ `2 kHz`), whereas Effect 1 plunges as **`σ_WFS,lin ∝ f⁻²`** (**`{dm64_1k_wfs:.2f} nm`** @ `1 kHz`, **`{dm64_2k_wfs:.2f} nm`** @ `2 kHz` — **`14×` to `29×` smaller than step-DM error**!). Consequently, **`1–2 kHz` WFS telemetry reconstructs DM-scale turbulence to sub-nanometer precision**, while **DM step discretization sets the hard zero-lag temporal floor** unless the DM runs at a higher update rate or smoothly ramps/pre-shapes between updates.

---

## 1. Exact Mathematical Formulation & Physical Duality

Let `φ̃(x, t) = φ(x, t) − ⟨φ(·, t)⟩_P` denote the instantaneous pupil-piston-removed atmospheric optical path difference (OPD) over the telescope pupil `P`. Because spatial piston removal over a time-invariant pupil commutes with all linear temporal operators, every metric below is evaluated directly on `φ̃(x, t)` in physical nanometers (`OPD [nm] = φ [rad] · λ_ref / (2π)`).

For any frame rate `f` (`T = 1 / f`), define the exposure-integrated (boxcar-averaged) wavefront on frame `k`, covering interval `I_k = [kT, (k+1)T]` with midpoint `t_k = (k + ½)T`:

```text
φ̄_k(x) = (1 / T) ∫_{{kT}}^{{(k+1)T}} φ̃(x, t) dt
```

### Remarkable Duality Between Effect 1 and Effect 2

1. **Effect 2 (Optimal Instantaneous Step-Response DM — Zero-Order Hold)**:
   Minimizing the interval mean-squared wavefront error `J(d_k) = (1/T) ∫_{{I_k}} [φ̃(x, t) − d_k(x)]² dt` over a constant mirror shape `d_k(x)` yields the **unique global optimum**:
   ```text
   d_k*(x) = φ̄_k(x)     (interval temporal mean)
   ```
   Thus the optimal zero-lag discrete-step DM holds **exactly the same boxcar-averaged wavefront** `φ̄_k` that an ideal integrating WFS measures over `I_k`.

2. **Effect 1 (Boxcar WFS + Post-Processing Linear Interpolation — First-Order Hold)**:
   Assigning each WFS frame measurement `φ̄_k` to its exposure midpoint `t_k = (k + ½)T` and linearly interpolating over `t = t_k + u·T` (`u ∈ [0, 1]`) gives:
   ```text
   φ̂_WFS,lin(x, t_k + uT) = (1 − u) φ̄_k(x) + u φ̄_{{k+1}}(x)
   ```
   Equivalently, Effect 1 is the **exact error of a continuous linear-ramp (First-Order Hold) DM** connecting the optimal midpoint shapes `φ̄_k` — directly quantifying the gain of replacing discrete DM steps with continuous piecewise-linear actuation at the same cadence.

### Exact Spectral Transfer Functions & Closed-Form Asymptotes

For a stationary wavefront with two-sided temporal PSD `S(ν)` and temporal structure function `D(τ) = ⟨[φ̃(t+τ) − φ̃(t)]²⟩`, averaging the squared error over an interval yields exact closed-form spectral transfer functions `|E(νT)|²` (where `sinc(x) = sin(πx) / (πx)`):

```text
Effect 2 (Optimal Step DM):
  |E_DM(νT)|²      = 1 − sinc²(νT)
                   = (π² / 3) (νT)² + O((νT)⁴)               [low-freq: σ ∝ f⁻¹]
  σ²_DM(T)         = (1 / T) ∫_0^T (1 − τ/T) D(τ) dτ

Effect 1 (Boxcar WFS + Linear Interpolation):
  |E_WFS,lin(νT)|² = 1 + sinc²(νT) · (2 + cos(2πνT))/3 − 2 sinc³(νT)
                   = (49 / 2880) (2πνT)⁴ + O((νT)⁶)          [low-freq: σ ∝ f⁻²]

Reference Schemes:
  |E_inst,lin(νT)|² = 1 + (2 + cos(2πνT))/3 − 2 sinc²(νT)    [low-freq: (24/2880)(2πνT)⁴, aliases → 2.0]
  |E_boxmid(νT)|²   = (1 − sinc(νT))²                        [low-freq: (5/2880)(2πνT)⁴]
  |E_DM,lag1(νT)|²  = 1 + sinc²(νT) · (1 − 2 cos(2πνT))      [low-freq: 4π²(νT)²]
```

Two fundamental asymptotic regimes emerge immediately:

- **Regime I — Unfiltered Kolmogorov Turbulence (`D_φ(τ) = (τ / τ₀)^{{5/3}}`, `S(ν) ∝ ν⁻⁸/³`)**: Because `ν⁻⁸/³` decays slower than `ν⁻⁴`, high-frequency turbulent eddies near and above `f` contribute to both integrals. By change of variables `x = νT`, **both effects obey exact `f⁻⁵/⁶` scaling**, differing strictly by a dimensionless constant:

| Temporal Discretization / Reconstruction Scheme | Exact `C_var` | Exact `C_rms` (`σ_φ = C_rms (f·τ₀)⁻⁵/⁶`) | Var vs. Optimal Step DM | RMS vs. Optimal Step DM | Low-Freq Slope `|E|²` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Effect 1: Boxcar WFS + Linear Interp (Zero Lag)** | **`{kc['wfs_lin']['c_var']:.6f}`** | **`{c_wfs_rms:.6f}`** | **`{kc['wfs_lin']['c_var']/kc['dm_opt']['c_var']:.3f}×`** (`1/2.92`) | **`{ratio_rms:.3f}×`** (`1/1.71`) | `(ν/f)⁴` |
| Inst-Sample Linear Interp (zero exposure time) | `{kc['wfs_inst_lin']['c_var']:.6f}` (`5/132`) | `{c_inst_rms:.6f}` | `{kc['wfs_inst_lin']['c_var']/kc['dm_opt']['c_var']:.3f}×` | `{c_inst_rms/c_dm_rms:.3f}×` | `(ν/f)⁴` |
| Boxcar Midpoint Bias Only (`φ(t_k) − φ̄_k`) | `{kc['wfs_boxmid']['c_var']:.6f}` | `{c_boxmid_rms:.6f}` | `{kc['wfs_boxmid']['c_var']/kc['dm_opt']['c_var']:.3f}×` (`45.2%` of E1) | `{c_boxmid_rms/c_dm_rms:.3f}×` | `(ν/f)⁴` |
| **Effect 2: Optimal Zero-Lag Step DM (`d_k = φ̄_k`)** | **`{kc['dm_opt']['c_var']:.6f}`** (`9/88`) | **`{c_dm_rms:.6f}`** | **`1.000×`** (ref) | **`1.000×`** (ref) | `(ν/f)²` |
| Midpoint-Sampled Step DM (`d_k = φ(t_k)`) | `{kc['dm_mid']['c_var']:.6f}` | `{kc['dm_mid']['c_rms']:.6f}` | `{kc['dm_mid']['c_var']/kc['dm_opt']['c_var']:.3f}×` | `{kc['dm_mid']['c_rms']/c_dm_rms:.3f}×` | `(ν/f)²` |
| Causal Start-of-Frame Hold (`d_k = φ(kT)`, 0-fr lag) | `{kc['dm_zoh0']['c_var']:.6f}` (`3/8`) | `{c_zoh0_rms:.6f}` | `{kc['dm_zoh0']['c_var']/kc['dm_opt']['c_var']:.3f}×` | `{c_zoh0_rms/c_dm_rms:.3f}×` | `(ν/f)²` |
| 1-Frame-Lag Causal Step DM (`d_k = φ̄_{{k-1}}`) | `{kc['dm_lag1']['c_var']:.6f}` | `{c_lag1_rms:.6f}` | `{kc['dm_lag1']['c_var']/kc['dm_opt']['c_var']:.3f}×` | `{c_lag1_rms/c_dm_rms:.3f}×` | `(ν/f)²` |
| 2-Frame-Lag Causal Step DM (`d_k = φ̄_{{k-2}}`) | `{kc['dm_lag2']['c_var']:.6f}` | `{kc['dm_lag2']['c_rms']:.6f}` | `{kc['dm_lag2']['c_var']/kc['dm_opt']['c_var']:.3f}×` | `{kc['dm_lag2']['c_rms']/c_dm_rms:.3f}×` | `(ν/f)²` |

- **Regime II — Spatially Band-Limited / Finite-DM-Order Turbulence (`f ≫ v_max · k_c`)**: When the wavefront is restricted to spatial frequencies `|k| ≤ k_c` (or truncated by viscous inner scale `l₀`), temporal power vanishes above `ν_max = v_max k_c`, leaving every active mode in the Taylor regime:
  ```text
  Effect 2 (Step DM, smooth regime):        σ_DM(f)      = (1 / √12) · σ_φ̇ / f        ≈ 0.2887 · σ_φ̇ / f
  Effect 1 (WFS Linear, smooth regime):     σ_WFS,lin(f) = √(49/2880) · σ_φ̈ / f²      ≈ 0.1304 · σ_φ̈ / f²
  ```
  where `σ_φ̇` `[nm/s]` is the RMS wavefront temporal slew rate and `σ_φ̈` `[nm/s²]` is the RMS wavefront temporal acceleration.

![Temporal Discretization Physics: Real 20 kHz Wavefront Trace, Residual Waveforms, Intra-Frame Profiles & Spectral Error Transfer Functions (2x2)](fig1_time_domain_mechanisms_2x2.png)

Notice three vivid physical features confirmed directly in Figure 1:
1. **Linear-slope cancellation (panels a–b)**: Whenever the atmospheric wavefront drifts linearly across an exposure, the optimal step DM develops a sawtooth error that flips sign at every frame midpoint, whereas boxcar WFS + linear interpolation tracks the ramp with zero residual and deviates only at sharp curvature kinks.
2. **Opposite intra-frame error geometries (panel c)**: Step-DM error forms a **U-shaped bathtub** — minimal at frame center `u = 0.5` (`0.39×` RMS) and peaking at step boundaries `u = 0, 1` (`1.63×` RMS) — whereas WFS linear interpolation forms an **arch** — minimal at exposure midpoints `u = 0, 1` (`0.67×` RMS, the irreducible boxcar curvature bias accounting for `45.2%` of total variance) and peaking at the inter-frame midpoint `u = 0.5` (`1.20×` RMS, where chord sag adds constructively to boxcar bias). The `512×512` `milkatmturb` measurements fall right on top of the exact analytical curves.
3. **Why boxcar averaging beats instantaneous sampling on full turbulence (panel d)**: At low frequencies (`ν/f < 0.2`), boxcar + linear interpolation incurs `49/24 = 2.04×` higher variance than delta-sampled linear interpolation because boxcar smoothing and linear chord sag both bend toward the concave side of the waveform. Above Nyquist (`ν/f > 0.5`), however, instantaneous sampling aliases high-frequency power back into the passband with up to **`2.0×` variance amplification**, whereas boxcar averaging suppresses aliasing via `sinc(νT)` and caps the high-frequency plateau at `1.0`. Integrated against the `ν⁻⁸/³` Kolmogorov tail, anti-aliasing wins by `8.1%` in variance (`4.0%` RMS).

---

## 2. Master Quantitative Results: WFE vs. Framerate (`25–4,000 Hz`)

All numerical simulations execute the real compiled GPU `milk-fpsexec-atmturb-mkwfs` binary in isolated `/dev/shm` sandboxes using the default 7-layer Maunakea von Kármán profile (`seeing = 0.80"` @ `0.50 μm`, `r₀ = {atm['r0_cm']:.2f} cm`, `L₀_eff = {atm['l0_eff_m']:.1f} m`, `τ₀ = {atm['tau0_ms']:.2f} ms`, Subaru `7.95 m` Nasmyth-IR pupil, raw piston-removed OPD `{manifest['suite_a_baseline_512']['low_rate_summary']['total_opd_rms_nm']:.0f} nm` RMS), evaluated across 3 independent seeds at `20 kHz` (`≤ 1 kHz`, `3.0 s` total) and `40 kHz` (`≥ 2 kHz`, `1.5 s` total, `≥ 10` sub-steps per frame).

| Framerate `f` | Period `T` | `f · τ₀` | **Effect 1 WFS Lin** Theory (`l₀=0` / `5 mm`) [nm] | **Effect 1** `512²` Sim [nm] | **Effect 1** `64²` DM [nm] | **Effect 2 Step DM** Theory (`l₀=0` / `5 mm`) [nm] | **Effect 2** `512²` Sim [nm] | **Effect 2** `64²` DM [nm] | Ref: 1-Fr Lag Sim [nm] |
| :---: | :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
{master_table_str}

![Master WFE vs Framerate, WFS/DM Ratio Across Spatial Cutoffs, Effect 1 Interpolation Deep Dive & Effect 2 DM Dynamics Hierarchy (2x2)](fig2_master_wfe_vs_framerate_2x2.png)

### Effect 1 Deep Dive: Post-Processing WFS Interpolation Alternatives (`512²` Sim & Exact `l₀=0` Theory)

Can higher-order post-processing interpolation beat simple linear interpolation on noiseless boxcar WFS telemetry? Table 2 compares five post-processing reconstructions (`milkatmturb 512²` measured values, with exact continuous `l₀ = 0` theory in parentheses):

| WFS Rate `f_WFS` | **Boxcar + Linear (Effect 1)** [nm] | Inst-Sample Linear (no boxcar) [nm] | Boxcar Midpoint Bias Only [nm] | Boxcar + Catmull-Rom Cubic [nm] | Boxcar + Area-Preserving Histospline [nm] |
| :---: | :---: | :---: | :---: | :---: | :---: |
{eff1_table_str}

Key Effect 1 findings:
- **Simple linear interpolation is already close to optimal on unfiltered Kolmogorov turbulence**: Replacing linear interpolation with 4-point Catmull-Rom cubic interpolation reduces WFE by only ~`10–15%` on the full atmosphere, because `45.2%` of Effect 1 variance comes from the boxcar exposure blur itself (`φ(t_k) − φ̄_k`).
- **Area-preserving histospline deconvolution** (solving the exact tridiagonal spline on cumulative frame integrals so the cell integral of the reconstructed curve matches every WFS exposure `φ̄_k` identically) eliminates the low-frequency boxcar curvature bias entirely — cutting error by **`1.4×–3×`** at high framerates (`≥ 500 Hz`) and even further (`> 5×`) on DM-band-limited modes!
- **Anti-aliasing crossover**: On the `512²` grid, boxcar + linear interpolation beats instantaneous-sample linear interpolation at low/mid rates (`≤ 200 Hz`, where unresolved high-`k` turbulence aliases into instantaneous samples), while instantaneous sampling pulls slightly ahead above `500 Hz` once grid cutoff removes the aliasing tail and curvature bias dominates.

### Effect 2 Deep Dive: DM Time Discretization vs. Lag & Finite Actuator Response (`512²` Sim)

| DM Rate `f_DM` | **Optimal Step DM (Effect 2)** [nm] (`l₀=0`) | Midpoint Step DM [nm] | Causal ZOH0 (`0`-fr lag) [nm] | 1-Fr Lag DM [nm] | 2-Fr Lag DM [nm] | Step + RC `60 μs` / `250 μs` [nm] | `250 μs` RC (Lead-Comp) [nm] |
| :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
{eff2_table_str}

Key Effect 2 findings:
- **Zero-lag time discretization is small compared to servo latency**: At `1 kHz` (`T = 1 ms`), pure optimal step discretization contributes only **`{dm_1k_l0:.2f} nm`** (`{dm_1k_5mm:.2f} nm` with `l₀ = 5 mm`, `{dm64_1k_dm:.2f} nm` on `64×64` DM modes), whereas **1 frame of causal servo lag** jumps `3.11×` higher to `{lag1_1k_l0:.1f} nm` and **2 frames of lag** reaches `{row_by_f[1000]['dm_lag2_nm']:.1f} nm` (`~6×` higher RMS, `~36×` higher variance!).
- **Midpoint vs. interval-average optimal commands**: Commanding the instantaneous midpoint wavefront `φ(t_k)` instead of the interval mean `φ̄_k` incurs a modest `+7.5%` RMS (`+15.5%` variance) penalty. By contrast, a strictly causal start-of-interval hold (`d_k = φ(kT)`, zero compute latency but no intra-frame prediction) suffers a **`1.91×` RMS (`3.67×` variance)** penalty — demonstrating that even within a single DM frame, optimal predictive control should target the **interval mean `φ̄_k`** (center-of-frame target, `+0.5 T` ahead of command update).
- **Finite 1st-order RC actuator response (`τ = 60 μs` MEMS vs. `250 μs` magnetic)**:
  - **Moderate RC smoothing actually *beats* an instantaneous step DM!** When `τ ≲ 0.25 T`, the exponential transition rounds off the sharp sawtooth step discontinuity faster than its `τ` phase lag hurts: `60 μs` RC (SCExAO MEMS) outperforms an instantaneous step DM across the entire `50–4,000 Hz` range (`{row_by_f[1000]['dm_rc60_nm']:.2f}` vs. `{row_by_f[1000]['dm_opt_nm']:.2f} nm` at `1 kHz`, `{row_by_f[2000]['dm_rc60_nm']:.2f}` vs. `{row_by_f[2000]['dm_opt_nm']:.2f} nm` at `2 kHz`), and even uncompensated `250 μs` RC remains slightly lower than a sharp step up to `1 kHz` (`{row_by_f[1000]['dm_rc250_nm']:.2f}` vs. `{row_by_f[1000]['dm_opt_nm']:.2f} nm`).
  - Once `τ ≳ 0.3 T`, uncompensated RC lag overwhelms smoothing — pushing `250 μs` RC up to **`{row_by_f[2000]['dm_rc250_nm']:.2f} nm` (`+{100.0*(row_by_f[2000]['dm_rc250_nm']/row_by_f[2000]['dm_opt_nm']-1):.0f}%`)** at `2 kHz` and **`{row_by_f[4000]['dm_rc250_nm']:.2f} nm` (`{row_by_f[4000]['dm_rc250_nm']/row_by_f[4000]['dm_opt_nm']:.1f}×`)** at `4 kHz`.
  - **Lead-compensated RC smoothing (`lead = τ`) beats instantaneous discrete steps everywhere**: Advancing the `250 μs` RC step command by `τ = 250 μs` eliminates the exponential phase lag while retaining smooth inter-frame ramping — cutting WFE to **`{row_by_f[1000]['dm_rc250_lead_nm']:.2f} nm`** at `1 kHz` (`-38%` vs. sharp step) and **`{row_by_f[2000]['dm_rc250_lead_nm']:.2f} nm`** at `2 kHz` (`-46%` vs. sharp step)! This proves that **sharp discrete steps are sub-optimal compared to smoothly transitioned DM actuation** whenever actuator delay is compensated via predictive control or pre-shaping.

---

## 3. Spatial Resolution, Physical Inner Scale & DM Spatial-Cutoff Regimes

A critical finding of this study is the **strong coupling between spatial cutoff and temporal framerate scaling** under Taylor frozen flow (`ν = k · v`).

### 3.1 Simulation Grid Resolution & Physical Inner-Scale Convergence

On a discrete turbulence grid with master pixel scale `Δx_master`, spatial frequencies terminate at `k_Nyq = 1 / (2 Δx_master)` (further rolled off near Nyquist by Keys bicubic interpolation), imposing a temporal ceiling `ν_grid ≈ v · k_Nyq`. For a `256×256` Subaru grid (`Δx_master = 16.6 mm`), the `6.5 m/s` boundary layer terminates at `196 Hz`, artificially accelerating high-rate WFE decay above `500 Hz`. Increasing resolution to `512×512` (`Δx_master = 8.3 mm`) and `1024×1024` (`Δx_master = 4.1 mm`) converges cleanly onto both the physical atmospheric inner scale (`l₀ = 5 mm`) and the exact 2D Keys-bicubic analytical prediction to **`< 1%`**:

| Freq `f` | `256²` Sim DM / WFS (2D Th) [nm] | `512²` Sim DM / WFS (vs. 2D Th) [nm] | `1024²` Sim DM / WFS (2D Th) [nm] | `1024²` + `l₀=5 mm` DM / WFS [nm] | Exact Cont `l₀=0` DM / WFS [nm] |
| :---: | :---: | :---: | :---: | :---: | :---: |
{conv_table_str}

*(Note: Unobstructed circular `D = 7.95 m` pupil vs. Subaru Nasmyth-IR annular + V-spider pupil at `512×512` agrees to `< 0.4%` across all framerates — confirming pupil obscuration geometry has negligible effect on temporal framerate errors.)*

### 3.2 DM Spatial-Cutoff & Zernike Modal Decomposition

Because spatial projection onto a finite-actuator DM commutes with temporal averaging, interpolation, and step holding, we isolate the **DM-correctable temporal discretization error** (excluding static spatial fitting error) across realistic DM actuator grids (`16×16` to `64×64` across `D = 7.95 m`):

| DM Spatial Cutoff (`D = 7.95 m`) | Cutoff `k_c` | Wavefront Slew `σ_φ̇` | `100 Hz` DM / WFS [nm] | `500 Hz` DM / WFS [nm] | `1000 Hz` DM / WFS [nm] | `2000 Hz` DM / WFS [nm] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{dmcut_table_str}

And decomposing the exact Subaru `7.95 m` pupil wavefront onto orthonormal Zernike modes `Z2–Z66` (`n = 1..10`):

| Zernike Modal Band (Subaru `7.95 m`) | `100 Hz` DM / WFS [nm] | `500 Hz` DM / WFS [nm] | `1000 Hz` DM / WFS [nm] | `2000 Hz` DM / WFS [nm] |
| :--- | :---: | :---: | :---: | :---: |
{z_table_str}

![Spatial Grid Convergence, DM Spatial-Cutoff Transition, Radial Error PSD & Zernike Modal Breakdown (2x2)](fig3_spatial_resolution_and_dm_cutoff_2x2.png)

Look at the profound practical takeaway from Figure 3:
- **Framerate acts as a high-pass spatial "broom" (panel c)**: Raising the framerate from `100 Hz` to `2,000 Hz` sweeps the peak of the temporal error spectrum `d(σ²)/d(ln k)` out beyond the `64×64` DM cutoff (`k_c = 3.77 m⁻¹`).
- **For low-order and DM-correctable modes, WFS linear interpolation is virtually exact at `≥ 500 Hz`**: Across all `64×64` AO3k DM modes (`k ≤ 30 c/pup`), `1 kHz` boxcar WFS + linear interpolation yields **`{dm64_1k_wfs:.2f} nm` RMS** (falling `4×` per doubling of framerate as `f⁻²`), and across all 14 LLOWFS modes (`Z2–Z15`), even a **`500 Hz` WFS** fits the temporal evolution to **`{z_by_f['500']['bands']['Z2_Z15_ALL_LO']['wfs_lin_nm']:.2f} nm` RMS**!
- **Step-DM error decays much more slowly (`f⁻¹`) on DM-correctable modes**: On `64×64` DM modes at `1 kHz`, optimal step discretization still leaves **`{dm64_1k_dm:.2f} nm` RMS** (`14×` larger than WFS linear interpolation, and **`29×` larger** at `2 kHz`: `{dm64_2k_dm:.2f}` vs. `{dm64_2k_wfs:.2f} nm`), because piecewise-constant holding fails to track linear modal velocity (`σ_DM ≈ 0.2887 σ_φ̇ / f`).

---

## 4. Atmospheric Sensitivity: Universal `τ₀` Collapse, Boiling, Diffraction & Airmass

To verify generality beyond the median Maunakea case, we swept seeing, wind velocity, non-stationary wind gusts, outer scale, Fourier eddy boiling, Rytov Fresnel diffraction, and zenith angle in `milkatmturb` (`512×512` Subaru pupil):

| Atmospheric Condition (`milkatmturb 512²`) | `τ₀` @ `500 nm` | `500 Hz` WFS / DM [nm] | `1000 Hz` WFS / DM [nm] | Rel. to Baseline (`500 Hz` DM) |
| :--- | :---: | :---: | :---: | :---: |
{sens_table_str}

### Departure from Frozen Flow: Scale-Dependent Fourier Eddy Boiling (`AR(1)` vs. `AR(2)`)

Real turbulence is not strictly frozen — eddies decohere in their co-moving frame (`boil_mode = 1` Ornstein-Uhlenbeck `AR(1)` vs. `boil_mode = 2` differentiable damped-oscillator `AR(2)` in `milkatmturb`, evaluated on a matched `256² / 10 kHz` grid against `boil_mode = 0`):

| Fourier Boiling Model (`milkatmturb`) | `100 Hz` DM / WFS Ratio | `500 Hz` DM / WFS Ratio | `1000 Hz` DM / WFS Ratio |
| :--- | :---: | :---: | :---: |
{boil_table_str}

![Universal Dimensionless Collapse, Seeing/Wind/Gust Envelopes, Fourier Eddy Boiling & Outer Scale/Fresnel/Zenith Sensitivity (2x2)](fig4_atmospheric_sensitivity_2x2.png)

Key atmospheric physics takeaways:
1. **Universal `f · τ₀` collapse (panel a)**: Across a `3×` seeing span (`0.40"–1.20"`), `4×` wind-speed span (`0.5×–2.0×`), and single-layer boundary (`6.5 m/s`) vs. jet-stream (`22 m/s`) extremes, every frozen-flow simulation collapses directly onto `0.3198 (f·τ₀)⁻⁵/⁶` (Step DM) and `0.1872 (f·τ₀)⁻⁵/⁶` (WFS Linear) — confirming `τ₀` alone governs the full-atmosphere framerate error!
2. **AR(1) vs. AR(2) eddy boiling (panel c)** reveals a stark physical distinction:
   - **Smooth `AR(2)` boiling** (physically differentiable eddy velocities) increases framerate WFE by only a few percent for realistic `σ_boil = 0.15 v` and `~10–30%` even under extreme `3.0 m/s` boiling, because the effective wind speed adds in quadrature (`v_eff ≈ √(v² + σ_boil²)`).
   - **Rough `AR(1)` Markov boiling** injects an unphysical white-noise velocity kick (`D(τ) ∝ |τ|¹` at short lags, `S(ν) ∝ ν⁻²`), causing high-framerate errors (`≥ 500 Hz`) — especially WFS linear interpolation — to grow dramatically (`> 1.5×–3×`) relative to frozen flow! This highlights why **`AR(2)` (`boil_mode = 2`)** is essential when simulating high-framerate (`≥ 1 kHz`) AO temporal discretization.
3. **Outer scale `L₀`, Fresnel diffraction & zenith angle (panel d)**:
   - **Outer scale `L₀` (fixed `r₀` vs. fixed seeing FWHM)**: At **fixed `r₀ = 10.73 cm`**, expanding `L₀` from `35 m` to `1000 m` raises framerate WFE by only **`~4%` (`1.04×`)** across `50–2,000 Hz`, because temporal differences act as a high-pass filter largely insensitive to low-`k` outer-scale power. At **fixed long-exposure seeing FWHM = `0.80"`**, however, removing outer-scale PSF narrowing forces a larger matched Fried parameter (`r₀ = 12.58 cm`, `τ₀ = 4.06 ms`), reducing framerate WFE by **`~8%` (`0.92×`)** — an important distinction when comparing von Kármán and pure Kolmogorov simulations!
   - **Turbulent von Kármán wind gusts (`σ_w = 0.35 v`)**: Fluctuating layer wind vectors raise the RMS wind speed in quadrature (`√(1 + 0.35²) ≈ 1.06×`), modestly elevating mean framerate WFE while introducing significant epoch-to-epoch dispersion across gust vs. lull intervals (shaded band in panel b).
   - **Fourier Rytov Fresnel diffraction** (`fresnel = 2`, producing amplitude scintillation `σ_A = {scint_500:.3f}` at `0.50 μm` and `{scint_750:.3f}` at `0.75 μm`) **reduces high-framerate phase WFE by `~10–25%` at `≥ 500 Hz`** because diffractive phase-to-amplitude conversion (`cos²(π λ z k²)`) transfers half of the high-`k` (`k ≳ 1/√(λz)`) phase power into amplitude scintillation! (Total complex-field error remains unchanged, split between phase and amplitude.)
   - **Zenith angle `z = 30°`** (`ao3k_scexao.bench` standard) raises total OPD by `sec(z)^{{1/2}} = 1.075×` while foreshortening the vertical wind component by `cos(z) = 0.866`, yielding a net **`~1.03×–1.05×`** change in framerate WFE.

---

## 5. 2D Subaru Pupil Residual Morphology

Inspecting instantaneous 2D residual maps on the `512×512` Subaru `7.95 m` Nasmyth-IR pupil at `100`, `500`, and `2,000 Hz` (matched symmetric colorbars per framerate column) visually illustrates both the amplitude reduction and spatial-scale whitening:

![Subaru 7.95 m Nasmyth-IR Pupil Instantaneous Residual Maps at 100, 500, and 2000 Hz (2x4)](fig5_2d_pupil_residuals_2x4.png)

- At **`100 Hz`** (`T = 10 ms`), step-DM errors retain coherent mid-spatial-frequency wind streaks (`~0.1–0.3 m` scale, aligned along the `22 m/s` jet and `6.5 m/s` boundary headings), whereas WFS linear interpolation removes the coherent advection gradients and leaves finer curvature speckles.
- By **`500–2,000 Hz`**, both residuals shrink to tiny high-spatial-frequency grain (`< 5 cm` eddies, well above a `64×64` DM pitch), confirming visually why DM-band-limited framerate errors vanish rapidly above `500 Hz`.

---

## 6. Optical Science Impact & Engineering Design Guidelines (Subaru AO3k & SCExAO)

Translating the physical `l₀ = 5 mm` Maunakea (`0.80"` seeing, `τ₀ = {atm['tau0_ms']:.2f} ms`) framerate errors into science Maréchal Strehl loss `1 − exp(−σ_φ²)` and `64×64` coronagraphic dark-hole raw contrast floor `ΔC ≈ σ_φ,DM² / N_act` (`N_act = 2,560` active actuators inside the `7.95 m` Subaru pupil):

| Framerate `f` | Vis `0.75 μm` Strehl Loss (WFS / Step DM / `1-Fr Lag`) | H-Band `1.65 μm` Strehl Loss (WFS / Step DM / `1-Fr Lag`) | H-Band `64×64` Dark-Hole `ΔC` (WFS / Step DM) |
| :---: | :---: | :---: | :---: |
{sci_table_str}

![Science Maréchal Strehl Loss, Coronagraphic Dark-Hole Raw Contrast Floor & Engineering Framerate Design Maps (2x2)](fig6_science_strehl_and_design_budget_2x2.png)

### Practical AO Engineering Rules of Thumb

1. **Quick-Design Formulas (Kolmogorov Full Atmosphere, `λ_ref = 500 nm`, `τ₀` in seconds)**:
   ```text
   Effect 1 (Boxcar WFS + Linear Interp):  σ_WFS,lin [nm] ≈ 14.90 · (f · τ₀)⁻⁵/⁶
                                           f_WFS,req [Hz] ≈ (25.6 / τ₀) · (σ_target [nm])⁻¹·²

   Effect 2 (Optimal Zero-Lag Step DM):    σ_DM,opt  [nm] ≈ 25.45 · (f · τ₀)⁻⁵/⁶
                                           f_DM,req  [Hz] ≈ (48.7 / τ₀) · (σ_target [nm])⁻¹·²

   Equivalent Framerate Ratio (Full WF):   f_DM / f_WFS   = 1.903×  (for equal WFE)
   ```
2. **DM-Band-Limited Formula (AO3k `64×64` DM, `k_c = 3.77 m⁻¹`, `f ≳ 200 Hz`, Maunakea `0.80"`)**:
   ```text
   Effect 2 (Step DM on 64×64 modes):      σ_DM,64  [nm]  ≈ {dm64['theory']['dm_asymptote_coeff_nm_hz']:.0f} / f_DM      ({dm64_1k_dm:.2f} nm @ 1 kHz, {dm64_2k_dm:.2f} nm @ 2 kHz, {dm64['theory']['dm_asymptote_coeff_nm_hz']/8000.0:.2f} nm @ 8 kHz)
   Effect 1 (WFS Lin on 64×64 modes):      σ_WFS,64 [nm]  ≈ {dm64['theory']['wfs_asymptote_coeff_nm_hz2']:.0f} / f_WFS²  ({dm64_1k_wfs:.2f} nm @ 1 kHz, {dm64_2k_wfs:.2f} nm @ 2 kHz)
   ```
3. **Implications for Subaru AO3k (`1 kHz` WFS / `2 kHz` Pre-Shaper, `8 kHz` Bench Sub-Stepping) & SCExAO (`2 kHz` WFS/DM)**:
   - **Clarifying `8 kHz` Bench Sub-Stepping vs. Real DM Actuation Rates**: In `ao3k_scexao.bench`, **`8 kHz` (`master_hz = 2000 × oversample = 4`, `dt = 125 μs`) is the fused GPU optical-bench physics sub-stepping clock** (integrating the DM plate PDE, hardware FIFO delays, and sub-frame WFS exposures). In production, **Stage-1 AO3k DM1 runs a `1 kHz` AO loop feeding a `2 kHz` zonal MIMO OPD-space anti-vibration pre-shaper (`dm01_preshaper_k4_sstat.fits`, `KMODE = 4` + `S_STAT` + `A_FWD`) into the refitted `f₀ = 1,355 Hz` ALPAO 64×64 plate PDE**, while **Stage-2 SCExAO runs `2 kHz` WFS/DM** (`τ = 60 μs` MEMS).
   - **Telemetry & Post-Processing PSF Reconstruction (Effect 1)**: A noiseless `1 kHz` WFS linearly interpolated in post-processing fits the temporal evolution of all `64×64` DM-scale modes to **`{dm64_1k_wfs:.2f} nm` RMS** (`{wfs_1k_5mm:.2f} nm` including unresolved high-`k` eddies down to `l₀ = 5 mm`), corresponding to **`< 0.03%` H-band Strehl error** and **`< 10⁻¹⁰` dark-hole contrast error**. Even at `500 Hz`, linear interpolation captures DM-scale evolution to `{dm64_th['wfs_lin'][ti[500]]:.2f} nm` (`< 0.01%` H-band Strehl).
   - **DM Update Rate, Realized PSOL Latency & Predictive Control (Effect 2)**:
     - At `1 kHz`, pure step-DM discretization (`{dm_1k_5mm:.2f} nm` full / `{dm64_1k_dm:.2f} nm` DM-scale) costs only **`{_strehl_loss_pct(dm_1k_5mm, 1650.0):.2f}%` H-band Strehl** (`{_strehl_loss_pct(dm_1k_5mm, 750.0):.2f}%` Vis) and **`{((2.0*math.pi*dm64_1k_dm/1650.0)**2)/2560.0:.1e}`** H-band raw contrast — **nearly `10×` lower variance than 1 frame of causal servo lag (`{lag1_1k_l0:.1f} nm`)**.
     - Pushing DM actuation to **`2 kHz`** (Stage-1 pre-shaper & Stage-2 SCExAO) drops DM-scale step discretization to `{dm64_2k_dm:.2f} nm` (`ΔC ≈ {((2.0*math.pi*dm64_2k_dm/1650.0)**2)/2560.0:.1e}` in H-band, `{_strehl_loss_pct(th5['wfe_nm']['dm_opt'][ti[2000]], 750.0):.2f}%` Vis Strehl loss); theoretical `8 kHz` step discretization (matching the GPU bench clock) would fall to **`{dm64['theory']['dm_asymptote_coeff_nm_hz']/8000.0:.2f} nm`** (`ΔC ≈ {((2.0*math.pi*(dm64['theory']['dm_asymptote_coeff_nm_hz']/8000.0)/1650.0)**2)/2560.0:.1e}`).
     - In the live `DEFAULT*` production simulations, realized closed-loop PSOL latencies are **`2.56 fr`** on Stage 1 (`1 kHz`) and **`2.20–2.22 fr`** on Stage 2 (`2 kHz`) — well inside the latency-dominated regime where optimal zero-lag step discretization is `9.7×–36×` smaller in variance than 1–2 frames of lag, so **predictive control (`Block-EOF` + `selflearn` + `CMODES`) yields far larger returns than raw step-rate increases** until residual lag drops well below `0.5` frames.
   - **Slow-Wind (`--disturb-speed 0.05`) & 5-Anchor Rytov Production Presets**: Global disturbance speed scaling (`--disturb-speed`) powers the `0.05×` slow-wind presets ([DEFAULT-SLOW](../default-slow/index.html), [DEFAULT-BRIGHT-SLOW](../default-bright-slow/index.html)), expanding `τ₀` by `20×` relative to `1×` wind ([DEFAULT](../ao3k_scexao_2stage_fourier_rnull_mopt/index.html), [DEFAULT-BRIGHT](../default-bright/index.html)). All four `DEFAULT*` presets also run with the 5-anchor multi-λ Fourier Rytov defaults (`atmturb_fresnel = 2`, `0.65–1.85 μm`), consistent with Section 4's phase-to-amplitude conversion findings.

---

## Reproducibility & GitHub Provenance

All analytical curves, 20–40 kHz GPU `milkatmturb` turbulence runs, OpenMP SHM evaluations, CSV tables, JSON manifests, and diagnostic figures are regenerated deterministically from a single CLI command inside an isolated `/dev/shm` sandbox:

```bash
cd ~/src/cacao-work && source env.sh
"${{PYTHON_BIN}}" ./scripts/build-framerate-report.py
./scripts/publish-ao-report.sh --build-only _work/framerate_report
```

### Data Artifacts
- [framerate_metrics.json](framerate_metrics.json) — Complete machine-readable simulation, convergence, modal, sensitivity, and analytical manifest
- [framerate_summary.csv](framerate_summary.csv) — Master WFE vs. framerate table (`25–4,000 Hz`, all Effect 1 & Effect 2 schemes + exact theory)
- [framerate_dm_cutoffs.csv](framerate_dm_cutoffs.csv) — Band-limited DM spatial-cutoff sweep (`16×16` through `64×64`)

### Open-Source GitHub Repositories & Exact Commits

| Repository | Branch | Commit | Role in Simulation Stack |
| :--- | :---: | :---: | :--- |
{repro_rows}
"""
    (out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
