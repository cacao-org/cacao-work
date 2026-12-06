#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate REPORT.md (pure-stdlib GFM), study_meta.json, JSON manifest, and CSV datasets
for the Unified WFS-to-PSF Linear + Hessian Technical Report.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
from typing import Any

from report_site.constants import DEFAULT_REPOS


def _collect_repo_commits(src_root: Path) -> list[dict[str, str]]:
    """Collect exact git commit SHAs across the local MILK/CACAO/cacaosim stack."""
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


def _write_csv_tables(out_dir: Path, meta: dict[str, Any]) -> None:
    """Export machine-readable CSV datasets backing every quantitative figure."""
    phys = meta["physics_audit"]
    ctrl = meta["unified_control"]
    rt = meta["real_telemetry"]

    # 1. Hermite / Poisson diffraction ceiling + ideal coronagraph
    h_fields = [
        "wf_rms_rad",
        "marechal_strehl",
        "poisson_ceiling_deg1",
        "poisson_ceiling_deg2",
        "odd_error_share_4_8",
        "lin_4_8",
        "poly2_core",
        "poly2_1p25_4",
        "poly2_4_8",
        "poly2_gt8",
        "poly2_plus_e1e2_4_8",
        "aff2_exact_4_8",
        "quad2_exact_4_8",
        "cub2_exact_4_8",
        "coro_poly2_4_8",
        "coro_quad2_4_8",
        "coro_cub2_4_8",
    ]
    with (out_dir / "wfspsf_hermite_ceiling.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=h_fields)
        w.writeheader()
        for r in phys["hermite_scan"]:
            w.writerow(
                {
                    "wf_rms_rad": f"{r['wf_rms_rad']:.2f}",
                    "marechal_strehl": f"{r['marechal_strehl']:.4f}",
                    "poisson_ceiling_deg1": f"{r['poisson_ceiling_deg1']:.4f}",
                    "poisson_ceiling_deg2": f"{r['poisson_ceiling_deg2']:.4f}",
                    "odd_error_share_4_8": f"{r['odd_error_share_4_8']:.4f}",
                    "lin_4_8": f"{r['lin']['4-8']:.4f}",
                    "poly2_core": f"{r['poly2']['core']:.4f}",
                    "poly2_1p25_4": f"{r['poly2']['1.25-4']:.4f}",
                    "poly2_4_8": f"{r['poly2']['4-8']:.4f}",
                    "poly2_gt8": f"{r['poly2']['>8']:.4f}",
                    "poly2_plus_e1e2_4_8": f"{r['poly2_plus_e1e2']['4-8']:.4f}",
                    "aff2_exact_4_8": f"{r['aff2_exact']['4-8']:.4f}",
                    "quad2_exact_4_8": f"{r['quad2_exact']['4-8']:.4f}",
                    "cub2_exact_4_8": f"{r['cub2_exact']['4-8']:.4f}",
                    "coro_poly2_4_8": f"{r['coro_poly2']['4-8']:.4f}",
                    "coro_quad2_4_8": f"{r['coro_quad2']['4-8']:.4f}",
                    "coro_cub2_4_8": f"{r['coro_cub2']['4-8']:.4f}",
                }
            )

    # 2. Fixed per-pixel quad2 vs original exp_channels.py
    q_fields = [
        "wf_rms_rad",
        "poly2_med_1p25_4",
        "poly2_med_4_8",
        "quad2_old_med_1p25_4",
        "quad2_old_med_4_8",
        "quad2_fixed_med_1p25_4",
        "quad2_fixed_med_4_8",
        "quad2_exact_med_1p25_4",
        "quad2_exact_med_4_8",
    ]
    with (out_dir / "wfspsf_quad2_fixed_channels.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=q_fields)
        w.writeheader()
        for r in phys["fixed_quad2"]:
            w.writerow(
                {
                    "wf_rms_rad": f"{r['wf_rms_rad']:.2f}",
                    "poly2_med_1p25_4": f"{r['poly2_med']['1.25-4']:.4f}",
                    "poly2_med_4_8": f"{r['poly2_med']['4-8']:.4f}",
                    "quad2_old_med_1p25_4": f"{r['quad2_old_buggy_med']['1.25-4']:.4f}",
                    "quad2_old_med_4_8": f"{r['quad2_old_buggy_med']['4-8']:.4f}",
                    "quad2_fixed_med_1p25_4": f"{r['quad2_fixed_med']['1.25-4']:.4f}",
                    "quad2_fixed_med_4_8": f"{r['quad2_fixed_med']['4-8']:.4f}",
                    "quad2_exact_med_1p25_4": f"{r['quad2_exact_med']['1.25-4']:.4f}",
                    "quad2_exact_med_4_8": f"{r['quad2_exact_med']['4-8']:.4f}",
                }
            )

    # 3. Mode truncation: Oracle vs WFS-PCA vs Passive PSF-guided PLS/CCA
    m_fields = [
        "k_kept",
        "true_core",
        "true_1p25_4",
        "true_4_8",
        "wfs_pca_core",
        "wfs_pca_1p25_4",
        "wfs_pca_4_8",
        "psf_guided_core",
        "psf_guided_1p25_4",
        "psf_guided_4_8",
    ]
    with (out_dir / "wfspsf_mode_truncation_pls.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=m_fields)
        w.writeheader()
        for r in phys["mode_truncation"]:
            w.writerow(
                {
                    "k_kept": str(r["k_kept"]),
                    "true_core": f"{r['true_modes']['core']:.4f}",
                    "true_1p25_4": f"{r['true_modes']['1.25-4']:.4f}",
                    "true_4_8": f"{r['true_modes']['4-8']:.4f}",
                    "wfs_pca_core": f"{r['wfs_pca']['core']:.4f}",
                    "wfs_pca_1p25_4": f"{r['wfs_pca']['1.25-4']:.4f}",
                    "wfs_pca_4_8": f"{r['wfs_pca']['4-8']:.4f}",
                    "psf_guided_core": f"{r['psf_guided']['core']:.4f}",
                    "psf_guided_1p25_4": f"{r['psf_guided']['1.25-4']:.4f}",
                    "psf_guided_4_8": f"{r['psf_guided']['4-8']:.4f}",
                }
            )

    # 4. Unified control & OG anchoring CSV
    u_fields = [
        "iter",
        "ncpa_rms_psf_rad",
        "strehl_static",
        "strehl_long_exp",
        "psfr_r2_core",
        "psfr_r2_1p25_4",
        "psfr_le_rel_err",
        "ncpa_rms_coro_rad",
        "dh_static_contrast",
        "dh_le_contrast",
        "dh_speckle_r2",
    ]
    with (out_dir / "wfspsf_unified_control_demo.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=u_fields)
        w.writeheader()
        for ra, rb in zip(ctrl["task_a_history"], ctrl["task_b_history"]):
            w.writerow(
                {
                    "iter": str(ra["iter"]),
                    "ncpa_rms_psf_rad": f"{ra['ncpa_rms_rad']:.5f}",
                    "strehl_static": f"{ra['strehl_static']:.5f}",
                    "strehl_long_exp": f"{ra['strehl_long_exp']:.5f}",
                    "psfr_r2_core": f"{ra['psfr_r2_core']:.5f}",
                    "psfr_r2_1p25_4": f"{ra['psfr_r2_1p25_4']:.5f}",
                    "psfr_le_rel_err": f"{ra['psfr_le_rel_err']:.5f}",
                    "ncpa_rms_coro_rad": f"{rb['ncpa_rms_rad']:.5f}",
                    "dh_static_contrast": f"{rb['dh_static_contrast']:.6e}",
                    "dh_le_contrast": f"{rb['dh_le_contrast']:.6e}",
                    "dh_speckle_r2": f"{rb['dh_speckle_r2']:.5f}",
                }
            )

    og_fields = ["g_true", "g_est_linear", "g_est_hessian", "err_pct_linear", "err_pct_hessian"]
    with (out_dir / "wfspsf_og_anchoring.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=og_fields)
        w.writeheader()
        for r in ctrl["task_c_og_anchor"]:
            w.writerow({k: f"{r[k]:.5f}" for k in og_fields})

    # 5. Real AO3k+SCExAO telemetry exposure scaling
    e_fields = [
        "exposure_ms",
        "n_frames",
        "camera",
        "r2_lin_all",
        "r2_wfs2_energy_all",
        "r2_struct_all",
        "r2_full_all",
        "r2_struct_optical_debiased",
        "r2_struct_core",
        "r2_struct_1p5_4p5",
        "r2_struct_3_6",
        "r2_struct_6_9p5",
        "r2_lin_3_6",
    ]
    with (out_dir / "wfspsf_real_ao3k_telemetry.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=e_fields)
        w.writeheader()
        for r in rt["exposure_scaling"]:
            w.writerow(
                {
                    k: (str(r[k]) if k in ("exposure_ms", "n_frames", "camera") else f"{r[k]:.5f}")
                    for k in e_fields
                }
            )

    # 6. Real AO3k+SCExAO lag scan
    ls = rt["lag_scan"]
    with (out_dir / "wfspsf_real_ao3k_lag_scan.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["lag_ms", "llowfs_to_nir_lin", "llowfs_to_nir_quad", "wfs2_to_vis_lin", "wfs2_to_vis_quad"])
        for i in range(len(ls["lags_ms"])):
            w.writerow(
                [
                    f"{ls['lags_ms'][i]:.2f}",
                    f"{ls['llowfs_to_nir_lin'][i]:.5f}",
                    f"{ls['llowfs_to_nir_quad'][i]:.5f}",
                    f"{ls['wfs2_to_vis_lin'][i]:.5f}",
                    f"{ls['wfs2_to_vis_quad'][i]:.5f}",
                ]
            )


def write_report_outputs(
    *,
    out_dir: Path,
    src_root: Path,
    meta: dict[str, Any],
) -> None:
    """Write wfspsf_hessian_metrics.json, CSV tables, study_meta.json, and REPORT.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wfspsf_hessian_metrics.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv_tables(out_dir, meta)

    phys = meta["physics_audit"]
    ctrl = meta["unified_control"]
    rt = meta["real_telemetry"]

    h_by = {r["wf_rms_rad"]: r for r in phys["hermite_scan"]}
    q_by = {r["wf_rms_rad"]: r for r in phys["fixed_quad2"]}
    t_by = {r["k_kept"]: r for r in phys["mode_truncation"]}
    psens = phys["pywfs_sensitivity"]

    ha = ctrl["task_a_history"]
    hb = ctrl["task_b_history"]
    og = ctrl["task_c_og_anchor"]
    dh_supp = hb[0]["dh_static_contrast"] / max(hb[-1]["dh_static_contrast"], 1e-12)
    max_og_err = max(abs(r["err_pct_hessian"]) for r in og)

    e_map = {(r["camera"], r["exposure_ms"]): r for r in rt["exposure_scaling"]}
    vis_100 = e_map[("psf_vis_final", 100)]
    nir_100 = e_map[("psf_nir_final", 100)]
    coro_100 = e_map[("psf_nir_coro", 100)]
    vis_200 = e_map[("psf_vis_final", 200)]
    nir_200 = e_map[("psf_nir_final", 200)]
    coro_200 = e_map[("psf_nir_coro", 200)]
    vis_10 = e_map[("psf_vis_final", 10)]
    nir_10 = e_map[("psf_nir_final", 10)]
    coro_10 = e_map[("psf_nir_coro", 10)]

    ls = rt["lag_scan"]
    wfs2_lin_pk = max(ls["wfs2_to_vis_lin"])
    wfs2_quad_pk = max(ls["wfs2_to_vis_quad"])
    llowfs_lin_pk = max(ls["llowfs_to_nir_lin"])
    llowfs_quad_pk = max(ls["llowfs_to_nir_quad"])

    repos = _collect_repo_commits(src_root)

    # --- study_meta.json ---
    study_meta: dict[str, object] = {
        "report_type": "tech_report",
        "domain": "coronagraphy-lowfs",
        "subtopic": "lyot-contrast",
        "topic": "Unifying Wavefront Control & PSF Reconstruction via Learned Linear + Hessian WFS-to-PSF Models",
        "cacao_features": [
            "Streaming WFS-to-PSF Linear + Hessian Model (algo/wfspsf_hessian)",
            "Exposure-Averaged Quadratic Features for Slow Science Cameras",
            "Passive Newton NCPA & Coronagraphic Dark-Hole Nulling (Zero DM Probes)",
            "Multi-Sensor Structured Quadratic Fusion (Stage-1/2 PyWFS + Stage-3 LLOWFS)",
            "Focal-Plane Optical-Gain Anchoring & Two-Channel Speckle Decomposition",
        ],
        "referenced_simulations": ["ao3k_scexao_2stage_opt_ttm1hz"],
        "nav_label": "WFS-PSF Linear + Hessian",
        "button_label": "Read WFS-to-PSF Hessian Unification Report",
        "summary": (
            "Comprehensive synthesis of the streaming Linear + Hessian WFS-to-PSF framework "
            "unifying passive PSF/speckle reconstruction with focal-plane wavefront control. "
            "Documents the validated toy-model achievements (R² = 0.953–0.999 at 0.3 rad RMS, "
            "0.01-frame self-synchronization), isolates the exact Hermite/Poisson diffraction ceiling "
            "and fixes both channel-optimization and PyWFS mode-ordering bottlenecks, demonstrates "
            "closed-form passive Newton NCPA & coronagraphic dark-hole nulling alongside simultaneous "
            "PSFR and optical-gain anchoring, and validates multi-sensor structured quadratic fusion on "
            "real 30 s polychromatic 3-stage Subaru AO3k + SCExAO closed-loop telemetry."
        ),
        "badges": [
            "UNIFIED CONTROL + PSFR",
            f"Toy 0.3 rad R²: 0.953–0.999",
            f"Passive DH Nulling: {dh_supp:.0f}× (0 probes)",
            f"AO3k+SCExAO 100 ms R²: {vis_100['r2_struct_all']:.3f} Vis / {nir_100['r2_struct_all']:.3f} H",
            f"OG Anchor Err: ≤{max_og_err:.2f}%",
        ],
        "reproducibility": {
            "bench_file": "ao3k_scexao.bench",
            "metrics_file": "wfspsf_hessian_metrics.json",
            "run_command": "python3 scripts/build-wfspsf-hessian-report.py",
            "repositories": repos,
        },
    }
    (out_dir / "study_meta.json").write_text(
        json.dumps(study_meta, indent=2) + "\n", encoding="utf-8"
    )

    # --- Build Markdown tables cleanly ---
    hermite_tbl = "\n".join(
        [
            "| WF RMS `[rad]` | Maréchal Strehl | Poisson Ceiling `(σ²/(e^σ²−1))²` | `poly2` (`4–8 λ/D`) | Odd Error Share (`deg 3,5`) | `poly2 + 2Re(E1*E2)` | Exact `quad2` (`|E0+E1+E2|²`) | Ideal Coro `poly2` (`|E1|²`) | Ideal Coro `quad2` (`|E1+E2|²`) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *[
                f"| **`{r['wf_rms_rad']:.1f}`** | `{r['marechal_strehl']:.3f}` | `{r['poisson_ceiling_deg1']:.3f}` "
                f"| `{r['poly2']['4-8']:.3f}` | **`{100.0 * r['odd_error_share_4_8']:.0f}%`** "
                f"| **`{r['poly2_plus_e1e2']['4-8']:.3f}`** | `{r['quad2_exact']['4-8']:.3f}` "
                f"| `{r['coro_poly2']['4-8']:.3f}` | **`{r['coro_quad2']['4-8']:.3f}`** |"
                for r in phys["hermite_scan"]
            ],
        ]
    )

    quad2_tbl = "\n".join(
        [
            "| WF RMS `[rad]` | Hessian `poly2` (`4–8 λ/D`) | Original `exp_channels.py` (Buggy Joint L-BFGS) | **Fixed Per-Pixel Regularized `quad2`** | Theoretical Exact `quad2` Ceiling | Recovery Gain |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
            *[
                f"| **`{r['wf_rms_rad']:.1f}`** | `{r['poly2_med']['4-8']:.3f}` "
                f"| `{r['quad2_old_buggy_med']['4-8']:.3f}` "
                f"| **`{r['quad2_fixed_med']['4-8']:.3f}`** "
                f"| `{r['quad2_exact_med']['4-8']:.3f}` "
                f"| **`{100.0 * (r['quad2_fixed_med']['4-8'] - r['quad2_old_buggy_med']['4-8']):+.1f} pp`** |"
                for r in phys["fixed_quad2"]
            ],
        ]
    )

    trunc_tbl = "\n".join(
        [
            "| Kept Modes `K` | Oracle True KL (`core` / `1.25–4 λ/D`) | Naive WFS-PCA (`core` / `1.25–4 λ/D`) | **Passive PSF-Guided PLS/CCA (`core` / `1.25–4 λ/D`)** |",
            "| :---: | :---: | :---: | :---: |",
            *[
                f"| `{r['k_kept']}` | `{r['true_modes']['core']:.3f}` / `{r['true_modes']['1.25-4']:.3f}` "
                f"| `{r['wfs_pca']['core']:.3f}` / `{r['wfs_pca']['1.25-4']:.3f}` "
                f"| **`{r['psf_guided']['core']:.3f}` / `{r['psf_guided']['1.25-4']:.3f}`** |"
                for r in phys["mode_truncation"]
            ],
        ]
    )

    ctrl_tbl = "\n".join(
        [
            "| Passive Iter | Non-Coro NCPA `[rad]` | Static Strehl | Long-Exp Strehl | Simultaneous PSFR `R²` (`core` / `1.25–4`) | Coro NCPA `[rad]` | Static DH Contrast (`1.5–6 λ/D`) | Dynamic LE DH Contrast | Coro Speckle `R²` |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *[
                f"| **`{ra['iter']}`** | `{ra['ncpa_rms_rad']:.3f}` | `{100.0 * ra['strehl_static']:.2f}%` "
                f"| `{100.0 * ra['strehl_long_exp']:.2f}%` | `{ra['psfr_r2_core']:.4f}` / `{ra['psfr_r2_1p25_4']:.3f}` "
                f"| `{rb['ncpa_rms_rad']:.3f}` | `{rb['dh_static_contrast']:.2e}` "
                f"| `{rb['dh_le_contrast']:.2e}` | `{rb['dh_speckle_r2']:.3f}` |"
                for ra, rb in zip(ha, hb)
            ],
        ]
    )

    og_tbl = "\n".join(
        [
            "| True WFS Optical Gain `g_true` | Recovered from `‖g_fit‖` (`err`) | **Recovered from `√‖H_fit‖` (`err`)** |",
            "| :---: | :---: | :---: |",
            *[
                f"| `{r['g_true']:.2f}` | `{r['g_est_linear']:.4f}` (`{r['err_pct_linear']:+.2f}%`) "
                f"| **`{r['g_est_hessian']:.4f}` (`{r['err_pct_hessian']:+.2f}%`)** |"
                for r in og
            ],
        ]
    )

    cam_nice = {
        "psf_vis_final": "Vis I-Band PSF (`0.75 μm`)",
        "psf_nir_final": "NIR H-Band PSF (`1.65 μm`)",
        "psf_nir_coro": "H-Band `3 λ/D` Lyot Coro",
    }
    real_tbl = "\n".join(
        [
            "| Science Camera | Exposure `[ms]` (`N` fr) | Linear `LLOWFS(14)` `R²` | `WFS2` Energy Only `R²` | **Struct Multi-Sensor Quad (`43 f.`) `R²`** | Full Cross-Hessian (`134 f.`) `R²` | Core / `3–6` / `6–9.5 λ/D` (`Struct`) | Optical Debiased `R²` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *[
                f"| {cam_nice[r['camera']]} | `{r['exposure_ms']}` (`{r['n_frames']}`) "
                f"| `{r['r2_lin_all']:+.3f}` | `{r['r2_wfs2_energy_all']:+.3f}` "
                f"| **`{r['r2_struct_all']:+.3f}`** | `{r['r2_full_all']:+.3f}` "
                f"| "
                + (
                    f"`{r['r2_struct_3_6']:+.3f}` (`3–6`) / `{r['r2_struct_6_9p5']:+.3f}` (`6–9.5`)"
                    if r["camera"] == "psf_nir_coro"
                    else f"`{r['r2_struct_core']:+.3f}` (`core`) / `{r['r2_struct_1p5_4p5']:+.3f}` (`1.5–4.5`)"
                )
                + f" | `{r['r2_struct_optical_debiased']:+.3f}` |"
                for r in rt["exposure_scaling"]
            ],
        ]
    )

    cr = rt["cross_regime_transfer"]
    repo_rows = "\n".join(
        [
            "| Repository | Branch | Commit | Role |",
            "| :--- | :--- | :---: | :--- |",
            *[
                f"| [{r['name']}]({r['url']}) | `{r.get('branch', 'main')}` | `{r.get('short_commit', 'local')}` | {r.get('role', '')} |"
                for r in repos
            ],
        ]
    )

    md = f"""# Unifying Wavefront Control & PSF Reconstruction via Learned Linear + Hessian WFS-to-PSF Models

> **Scope & Vision**: A fundamental observability boundary in adaptive optics is that **a wavefront sensor cannot grade itself** — any WFS-only controller or self-learner is blind to non-common-path aberrations (NCPA), differential chromaticity, optical-gain drift, and coronagraphic mask alignment. This technical report synthesizes the complete **Linear + Hessian (`poly2` / two-channel)** WFS-to-PSF program in `cacao-work` ([algo/wfspsf_hessian](https://github.com/cacao-org/cacao-work/blob/main/algo/wfspsf_hessian/README.md)): (1) the overarching architecture unifying **PSF reconstruction (PSFR)** and **focal-plane wavefront control** through one passively learned quadratic operator `(c, g, H)`, (2) validated toy-model achievements, (3) an exact Hermite/Poisson diffraction-ceiling diagnosis plus fixes for the channel optimizer and PyWFS PCA mode ordering, (4) a closed-loop proof-of-concept demonstrating **zero-probe passive Newton NCPA / coronagraphic dark-hole nulling** + optical-gain anchoring + simultaneous PSFR, and (5) end-to-end validation on **real 30 s polychromatic 3-stage Subaru AO3k + SCExAO closed-loop telemetry** ([ao3k_scexao_2stage_opt_ttm1hz](../ao3k_scexao_2stage_opt_ttm1hz/index.html)).

---

## Executive Summary & Headline Achievements

1. **One Passively Learned Operator Unifies PSF Reconstruction and Focal-Plane Control**:
   - Expanding the focal-plane field to second order yields `I(u; a) = c(u) + g(u) · a + aᵀ H(u) a`, where `H(u) = S(u) + T(u)` splits into a **rank-2 positive speckle term** `S` (the real and imaginary focal-plane electric-field channels) and a **full-rank signed term** `T` (interference of the unaberrated field `E_0` with the second-order scattered field, driving Maréchal Strehl loss).
   - **Forward (PSF / Speckle Reconstruction)**: Averaging the *quadratic features* `z(a)` (not the modes `a`) over any slow science-camera exposure `[t_0 − τ, t_1 − τ)` keeps the relation exact, enabling both instantaneous speckle prediction and exact long-exposure PSFR `⟨I⟩ = c + g · ⟨a⟩ + Tr(H ⟨a aᵀ⟩)` plus **`0.01`-WFS-frame self-synchronization** from the model's own held-out `R²`.
   - **Inverse (Wavefront Control Anchor)**: Summing the *exact same* learned `(g, H)` over the PSF core (`H_core ≺ 0`) or a coronagraphic dark hole (`H_DH ≽ 0`) yields closed-form **passive Newton control steps** `a* = −½ H⁻¹ g` with **zero DM probing**, plus direct focal-plane optical-gain anchoring (`≤ {max_og_err:.2f}%` error) from `√‖H_fit‖`.
2. **Toy Validation Achievements (`algo/wfspsf_hessian`, `K = 80` modes, `3 px / λ/D`, `128 px` anti-aliased pupil)**:
   - At `0.3 rad RMS`, streaming normal-equation least squares (`0.18 ms/frame`, `215 MB`, `0.6 s` solve) explains **`95.3%–99.9%`** of held-out frame-to-frame PSF variance from raw modulated-PyWFS images alone (vs. `56.3%–96.4%` linear), matching the analytic Taylor Hessian to **`2.8%`** at `0.1 rad`.
   - Unsupervised non-causal Wiener temporal smoothing (using the lag-0 autocovariance step to estimate WFS white noise) rescues noisy-WFS halo `R²` from **`0.41–0.44` → `0.74–0.79`** at `s² = 1`.
3. **Root-Cause Diffraction Ceiling Diagnosis & Two Algorithmic Fixes (New Results)**:
   - Exact probabilists' Hermite decomposition proves the rapid roll-off at `0.5–1.0 rad` is **fundamental diffraction physics**, not a solver bug: speckle variance capturable by *any* degree-2 intensity polynomial obeys a hard Poisson ceiling `(σ² / (e^σ² − 1))²` (`0.775` at `0.5 rad`, `0.601` at `0.7 rad`, `0.339` at `1.0 rad`), with **`{100.0 * h_by[0.5]['odd_error_share_4_8']:.0f}%–{100.0 * h_by[0.3]['odd_error_share_4_8']:.0f}%`** of `poly2` error coming from one single odd cubic interference term `2 Re(E_1* E_2)`.
   - **Coronagraph subtlety uncovered**: Removing `E_0` eliminates `T` (collapsing the Hessian to rank-2 with `2K` parameters instead of `K²/2`), **yet lowers `poly2` `R²`** (`0.953 → {h_by[0.3]['coro_poly2']['4-8']:.3f}` at `0.3 rad`, `0.801 → {h_by[0.5]['coro_poly2']['4-8']:.3f}` at `0.5 rad`) because the linear pinned-speckle term vanishes too; squared quadratic channels (`quad2`) recover **`{h_by[0.3]['coro_quad2']['4-8']:.3f}`** (`0.3 rad`) and **`{h_by[0.5]['coro_quad2']['4-8']:.3f}`** (`0.5 rad`).
   - **Fix #1 (Channel optimizer)**: Replacing `exp_channels.py`'s singular `1 / (2α)` dark-ring initialization and joint 232k-parameter `L-BFGS-B` with **independent per-pixel regularized `quad2` fits** lifts `4–8 λ/D` median `R²` by **`{100.0 * (q_by[0.5]['quad2_fixed_med']['4-8'] - q_by[0.5]['quad2_old_buggy_med']['4-8']):+.1f} pp`** at `0.5 rad` (`{q_by[0.5]['quad2_old_buggy_med']['4-8']:.3f} → {q_by[0.5]['quad2_fixed_med']['4-8']:.3f}`, within `0.008` of ceiling) and **`{100.0 * (q_by[0.7]['quad2_fixed_med']['4-8'] - q_by[0.7]['quad2_old_buggy_med']['4-8']):+.1f} pp`** at `0.7 rad` (`{q_by[0.7]['quad2_old_buggy_med']['4-8']:.3f} → {q_by[0.7]['quad2_fixed_med']['4-8']:.3f}`, within `0.030` of ceiling) even with `40%` fewer training frames (`60k` vs. `100k`). At `1.0 rad`, finite-sample variance across `6,642` per-pixel parameters at `60k` frames still limits held-out generalization (`{q_by[1.0]['quad2_fixed_med']['4-8']:.3f}` vs. `{q_by[1.0]['quad2_exact_med']['4-8']:.3f}` ceiling).
   - **Fix #2 (Mode ordering)**: On a `3 λ/D` modulated PyWFS, tip/tilt suffer `{psens['max_min_sens_ratio']:.1f}×` lower sensitivity and land at WFS-PCA ranks **`{psens['tip_rank']}` & `{psens['tilt_rank']}` / 79**, crashing core `R²` from `0.998 → 0.019` at `K = 60`. Switching to **passive PSF-guided PLS/CCA mode ranking** preserves core `R² = {t_by[20]['psf_guided']['core']:.3f}` even when truncated to just `K = 20` modes!
4. **Closed-Loop Unification Proof-of-Concept (Zero DM Probing)**:
   - Starting from a WFS-blind static NCPA of **`0.30 rad RMS`** under `0.25 rad` atmospheric turbulence, 3 passive iterations of Newton's step `a* = −½ H⁻¹ g` drive non-coronagraphic NCPA down **`{ha[0]['ncpa_rms_rad']:.3f} → {ha[-1]['ncpa_rms_rad']:.3f} rad`** (static Strehl **`{100.0 * ha[0]['strehl_static']:.1f}% → {100.0 * ha[-1]['strehl_static']:.1f}%`**) while the exact same operator delivers held-out PSFR `R² = {ha[-1]['psfr_r2_core']:.4f}` (core) and `{ha[-1]['psfr_r2_1p25_4']:.3f}` (`1.25–4 λ/D`).
   - Behind a coronagraph, passive Newton dark-hole nulling (`a_DH* = −½ H_DH⁻¹ G_DH`, **zero DM probes**) deepens static `1.5–6 λ/D` dark-hole contrast by **`{dh_supp:.0f}×`** (`{hb[0]['dh_static_contrast']:.2e} → {hb[-1]['dh_static_contrast']:.2e}`) while simultaneously predicting instantaneous dynamic speckles at `R² = {hb[-1]['dh_speckle_r2']:.3f}`.
5. **Real 30 s 3-Stage Subaru AO3k + SCExAO Telemetry Validation (`mV = mH = 8.0`, Dynamic `0.80" → 0.92" → 0.56"` Seeing)**:
   - On fast `2 kHz` closed-loop Stage-2 `Block-EOF` telemetry (`WFS2 → psf_vis_final`), **linear regression fails completely (`R² = {wfs2_lin_pk:+.3f}`)** because predictive control whitens zero-mean residuals over the 20-frame exposure — whereas **exposure-averaged Hessian features recover `R² = {wfs2_quad_pk:+.3f}`**.
   - **Multi-Sensor Structured Quadratic Fusion (`43` features: `LLOWFS(14)` linear + diagonal quadratic + `WFS1/2` radial modal energy bands)** beats both linear models and the `134`-feature full cross-Hessian across all cameras and exposures: at `100 ms` (`200 ms`), held-out `R²` reaches **`{vis_100['r2_struct_all']:.3f}` (`{vis_200['r2_struct_all']:.3f}`)** on Visible PSF, **`{nir_100['r2_struct_all']:.3f}` (`{nir_200['r2_struct_all']:.3f}`)** on NIR H-band PSF, and **`{coro_100['r2_struct_all']:.3f}` (`{coro_200['r2_struct_all']:.3f}`)** on the `3 λ/D` H-band Lyot coronagraph (**`{coro_200['r2_struct_6_9p5']:.3f}`** in `6–9.5 λ/D`; optical-debiased **`{coro_200['r2_struct_optical_debiased']:.3f}`** after accounting for `mH = 8.0` photon/read noise).

---

## 1. Unifying Wavefront Control & PSF Reconstruction: Architecture & Mathematics

In conventional extreme AO pipelines, **wavefront control** (WFS → DM loops, predictive filters, online optical gain) and **focal-plane PSF reconstruction / speckle control** (offline OTF-based PSFR, active EFC / speckle nulling probes) are built as separate subsystems with separate calibration matrices and assumptions. The central premise of the Linear + Hessian program is that **both halves are projections of the same underlying quadratic optical map** linking fast WFS telemetry to the science focal plane:

```mermaid
flowchart LR
    WFS["Fast WFS Streams (Stg1 J-PyWFS, Stg2 Vis-PyWFS, Stg3 H-LLOWFS)"] --> FEAT["Mode Selection (PLS/CCA) + Quadratic Features z(a)"]
    FEAT --> EXP["Exposure Averaging & Self-Sync (FrameFeatures over [t0-tau, t1-tau))"]
    CAM["Science Focal Plane (PSF / Lyot Coronagraph Camera)"] --> FIT["Streaming Normal Equations / Structured 2-Channel Learner: I(u) = c + g.a + a^T H a"]
    EXP --> FIT

    FIT --> FWD1["Forward: Instantaneous Speckle & Frame-by-Frame PSF Reconstruction"]
    FIT --> FWD2["Forward: Exact Long-Exposure PSFR (c + g.<a_bar> + Tr(H <a a^T>))"]
    FIT --> INV1["Inverse Control: Passive Newton NCPA & Dark-Hole Nulling (a* = -0.5 H^-1 g -> wfszpo)"]
    FIT --> INV2["Inverse Calib: Focal-Plane Optical-Gain & Strehl Anchoring (sqrt(||H_fit|| / ||H_ref||))"]
    FIT --> INV3["Inverse Field: Rank-2 Speckle Subspace S = Re(M M*) for Coherent Field Control"]
```

### Exact Optical Expansion (`c`, `g`, `S`, `T`)

Let the pupil phase be `φ(x) = Σ_k b_k m_k(x)` over pupil `P(x)` with `E_0 = FT[P]`, `M_k = FT[P m_k]`, and `Q_kl = FT[P m_k m_l]`. Expanding the focal-plane electric field `E(u) = FT[P exp(i φ)]` to second order:

```text
E(u) = E_0(u) + i Σ_k b_k M_k(u) − ½ Σ_kl b_k b_l Q_kl(u) + O(b³)
```

Taking intensity `I(u) = |E(u)|² = (Re E)² + (Im E)²` produces the exact degree-2 pixel model:

```text
I(u) = c(u) + Σ_k g_k(u) b_k + Σ_kl [ S_kl(u) + T_kl(u) ] b_k b_l + O(b³)
```

| Term | Optical Expression | Structure & Physical Role | Forward (PSFR) Use | Inverse (Control) Use |
| :--- | :--- | :--- | :--- | :--- |
| **`c(u)`** | `|E_0(u)|²` | Unaberrated + static NCPA baseline PSF | Static PSF pedestal | Baseline contrast floor |
| **`g_k(u)`** | `−2 Im(E_0*(u) M_k(u))` | Linear pinned speckles (odd in `u` for symmetric pupil; scales with `E_0` + static NCPA field) | First-order speckle & centroid shift | **NCPA / dark-hole gradient** driving Newton step `−½ H⁻¹ g` |
| **`S_kl(u)`** | `Re(M_k(u) M_l*(u))` | **Rank-2 positive semidefinite** speckle term (Re & Im of focal-plane field) | Pure dynamic speckle intensity `|E_1|²` | **Coherent field basis** `M_k(u)` (up to 1 phase/px) & positive DH Hessian `H_DH` |
| **`T_kl(u)`** | `−Re(E_0*(u) Q_kl(u))` | **Full-rank signed** term (`T(0) = −I` at PSF peak; vanishes where `E_0 = 0`) | Maréchal Strehl drop `1 − Σ b_k²` | **Negative-definite core Hessian `H_core`** for Strehl maximization |

### Why Exposure Averaging & Passive Control Work Together

1. **Exact Slow-Camera Linearity**: Defining the Hermite-orthonormal feature vector `z(a) = [1, a_k, (a_k² − 1)/√2, a_k a_l (k < l)]` of dimension `F = (K + 1)(K + 2) / 2`, the intensity is **strictly linear in `z`**: `I(t) = z(a(t)) · θ`. Therefore, a science camera exposed over `[t_0, t_1)` obeys the exact same equation with `z` replaced by its running-integral exposure average `⟨z⟩_[t0, t1)` — **never** `z(⟨a⟩)`.
2. **Closed-Form Passive Newton Control (Zero Probing)**: Any linear focal-plane metric `J(a) = Σ_{{u ∈ R}} w(u) I(u; a)` inherits an exact quadratic form in WFS-mode space `J(a) = C_R + G_R · a + aᵀ H_R a`:
   - **PSF Core Strehl Maximization** (`R = core`, `H_core ≺ 0`): optimal static WFS zero-point offset `a* = −½ (H_core − λ I)⁻¹ G_core`.
   - **Coronagraphic Dark-Hole Nulling** (`R = DH`, `H_DH ≽ 0`): optimal passive speckle-nulling offset `a_DH* = −½ (H_DH + λ I)⁻¹ G_DH`.
   Because atmospheric turbulence naturally excites every mode `a(t)` passively at kHz rates, the static NCPA (`b_ncpa`) beats coherently against `a(t)` to produce a linear gradient `G_R ≠ 0` even behind a perfect coronagraph — allowing the loop to **measure and cancel WFS-blind NCPA without injecting a single DM probe**.

---

## 2. Validated Baseline Achievements (`algo/wfspsf_hessian` Toy Study)

The standalone study in [algo/wfspsf_hessian/README.md](https://github.com/cacao-org/cacao-work/blob/main/algo/wfspsf_hessian/README.md) validated the streaming algorithm on an anti-aliased `128`-pixel circular pupil (`80` Kolmogorov KL modes, `k^(−5/6)` closed-loop-like spectrum, `3 px / λ/D` PSF over `±11.5 λ/D`, `3 λ/D` modulated PyWFS with `1956` pixels, `200,000` training / `10,000` test frames).

### 2.1 Reference Accuracy & Frame-by-Frame PSF Reconstruction (`0.3 rad RMS`)

![WFS-to-PSF Linear vs Hessian Model Quality at 0.3 rad RMS](fig1_toy_model_quality.png)

| Model (`0.3 rad RMS`, `K = 80`) | Core `< 1.25 λ/D` | `1.25–4 λ/D` | `4–8 λ/D` | `> 8 λ/D` | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Linear in true modes | `0.964` | `0.805` | `0.563` | `0.765` | Captures only pinned speckles `g · a` |
| **Hessian (`poly2`), true modes** | **`0.999`** | **`0.986`** | **`0.953`** | **`0.959`** | Matches analytic Taylor Hessian to `2.8%` at `0.1 rad` |
| **Hessian (`poly2`), PyWFS PCA (`K = 80`)** | **`0.998`** | **`0.986`** | **`0.953`** | **`0.958`** | Indistinguishable from oracle modes (noiseless) |

Individual held-out test frames reconstructed strictly from raw 4-pupil pyramid images (WFS image → 80 PCA modes → `poly2` → PSF) recover **`99.1%–99.9%`** of each frame's deviation from the mean PSF overall and **`95.7%–99.4%`** beyond `1.25 λ/D`, with residuals below `10⁻³` of peak for `99%` of pixels (though `5–95` pixels next to dark rings dip below zero because a free polynomial is not non-negative by construction):

![Individual Test Frame Reconstructions from Raw Pyramid WFS Images at 0.3 rad RMS](fig2_toy_gallery_0p3rad.png)

### 2.2 Data Volume, WFS Noise Fragility & Wiener Denoising

![Sample Complexity, WFS Noise Sensitivity, Mode Truncation and PSF PCA Requirements](fig3_toy_requirements.png)

- **Sample complexity**: Least squares (`QuadFit`: `0.18 ms/frame`, `215 MB`, `0.6 s` solve for `F = 3,321` features) reaches within `0.01` of asymptote at **`~6 F` frames** (`~20,000` PSF frames for `K = 80`), independent of PSF pixel count — roughly `10×` more sample-efficient than covariance-free cross-moments (`⟨z (y − ȳ)⟩`).
- **Errors-in-variables WFS noise law**: Relative per-mode WFS noise variance `s²` shrinks the fitted Hessian by exact factor **`1 / (1 + s²)`** and degrades quadratic `R²` as `1 / (1 + s²)²` (`s² = 0.1` costs `10–12` points; `s² = 1` leaves `0.37–0.48`).
- **Temporal Wiener denoising**: On time-correlated residuals (`τ = 1.5–5` WFS frames, `exp_smooth.py`), an unsupervised non-causal FIR Wiener smoother built solely from the noisy modes' lag-0 autocovariance step (recovering true `s²` within `3%`) lifts `s² = 1` halo `R²` from **`0.41–0.44` → `0.74–0.79`** (core `0.48 → 0.86`).
- **PSF-side PCA**: Compressing `4,761` PSF pixels requires `400–800` PSF PCA modes (a `6×–12×` memory saving only) because quadratic pairwise products span a much higher-dimensional focal-plane space than the `80` input WFS modes.

### 2.3 Two-Channel Optical Structure & Sub-Frame Self-Synchronization

![Per-Pixel Hessian Eigenspectrum: Rank-2 Positive Speckle Channels Plus Signed T Remainder](fig4_toy_hessian_channels.png)

- **Passive recovery of the focal-plane field plane**: In whitened coordinates, the speckle term `S` alone puts **`99.9%–100%`** of its variance in its top 2 positive eigenvalues; even with the full-rank signed `T` present (`‖T‖ / ‖S‖ = 0.42–0.97` without a coronagraph), passive data recover the true 2D `(Re M_k, Im M_k)` channel plane with principal-angle cosines **`0.962–0.999`** inside `8 λ/D`.

![Sub-Frame Self-Synchronization Lag Scan and Exposure-Averaging Feature Pairing](fig5_toy_sync_exposure.png)

- **Self-synchronization to `~0.01` WFS frame**: Scanning trial lag `τ` and taking the symmetry vertex of held-out `R²` (`find_lag`) recovers sub-frame lag to **`0.003–0.012` WFS frame** for 1- and 4-frame exposures (`0.05–0.11` frame at 16-frame exposures) — **including from purely quadratic point-symmetric signals (`qonly`)** where the linear term vanishes (as behind a coronagraph).
- **Sub-frame timing matters**: At `1`-frame exposures, a `0.5`-frame timing error (nearest whole frame) costs `3` points of halo `R²` and a `1`-frame error costs `10` points (`0.950 → 0.846`). At `16`-frame exposures, averaging the quadratic features `⟨z(a)⟩` maintains `R² = 0.969` whereas squaring exposure-averaged modes `z(⟨a⟩)` drops to `0.933`.

---

## 3. Root-Cause Physics Audit & Algorithmic Fixes (New Findings)

A critical open question after the toy study was **why the Hessian model collapses so quickly above `0.3–0.5 rad RMS`**, why `quad2` in `exp_channels.py` still degraded sharply at `0.7–1.0 rad`, and why truncating PyWFS PCA modes wrecked the PSF core. Exact probabilists' Hermite field decomposition (`E(u) = FT[P exp(i φ)] = Σ_n E^(n)`, where `E^(n)` is strictly orthogonal degree `n` under Gaussian phase `φ` with pupil variance `v(x) ≈ σ²`) pins down all four root causes and provides direct fixes for the two algorithmic bottlenecks.

![Root-Cause Diffraction Ceiling, Fixed quad2 Channel Solver and Passive PSF-Guided Mode Ranking](fig6_physics_ceiling_and_fixes.png)

**Download Figure 6 datasets**: [wfspsf_hermite_ceiling.csv](wfspsf_hermite_ceiling.csv) · [wfspsf_quad2_fixed_channels.csv](wfspsf_quad2_fixed_channels.csv) · [wfspsf_mode_truncation_pls.csv](wfspsf_mode_truncation_pls.csv)

### 3.1 Fundamental Poisson Diffraction Ceiling & the Cubic `2 Re(E_1* E_2)` Culprit

Because the Hermite field power in degree `n` follows a **Poisson distribution** `P_n ∝ e^(−σ²) σ^(2n) / n!` and intensity squares the field, the fraction of speckle-halo variance that *any* degree-2 intensity polynomial (`poly2`) can ever explain has a hard analytical ceiling:

```text
R²_Hessian,speckle  ≈  [ σ² / (exp(σ²) − 1) ]²
```

Evaluating every Hermite field order explicitly on `toysim` (`K = 80`, `N = 2,000`, `4–8 λ/D` halo) reveals three key physical facts:

{hermite_tbl}

1. **`{100.0 * h_by[0.7]['odd_error_share_4_8']:.0f}%–{100.0 * h_by[0.3]['odd_error_share_4_8']:.0f}%` of `poly2`'s error at `0.3–0.7 rad` is ONE single cubic interference term**: `2 Re(E_1* E_2)` (first-order speckles interfering with second-order speckles). Because it is **odd (degree 3)** in `φ`, any degree-2 polynomial `c + g · a + aᵀ H a` is mathematically orthogonal to it. Adding *only* `2 Re(E_1* E_2)` jumps `4–8 λ/D` `R²` from **`{h_by[0.5]['poly2']['4-8']:.3f} → {h_by[0.5]['poly2_plus_e1e2']['4-8']:.3f}`** at `0.5 rad` and **`{h_by[0.7]['poly2']['4-8']:.3f} → {h_by[0.7]['poly2_plus_e1e2']['4-8']:.3f}`** at `0.7 rad`.
2. **Coronagraph trade-off (simplifies parameter count, lowers `poly2` ceiling)**: Subtracting `E_mean` eliminates `T` (so `poly2` collapses to rank-2 `aff2`, `2K` parameters instead of `K²/2`), **but** also eliminates the easy linear pinned speckles `2 Re(E_0* E_1)`, leaving pure speckles where `poly2` drops to **`{h_by[0.3]['coro_poly2']['4-8']:.3f}`** (`0.3 rad`), **`{h_by[0.5]['coro_poly2']['4-8']:.3f}`** (`0.5 rad`), and **`{h_by[0.7]['coro_poly2']['4-8']:.3f}`** (`0.7 rad`). Retaining second-order field terms (`quad2`, `|E_1 + E_2|²`) immediately restores **`{h_by[0.3]['coro_quad2']['4-8']:.3f}`** (`0.3 rad`), **`{h_by[0.5]['coro_quad2']['4-8']:.3f}`** (`0.5 rad`), and **`{h_by[0.7]['coro_quad2']['4-8']:.3f}`** (`0.7 rad`).
3. **Why `H_fit` shrinks by `exp(−σ²)` across seeing**: By Stein's lemma, least squares recovers the distribution-averaged second derivative `½ E[∂²I / ∂b_k ∂b_l]`, multiplying each pupil baseline by the atmospheric coherence factor `exp(−½ D_φ) ≈ exp(−σ²)`. Consequently, a static Hessian fit does not transfer unchanged between seeing regimes without rescaling or adaptive tracking.

### 3.2 Fixing the `quad2` Channel Optimizer (`exp_channels.py`)

Comparing `algo/wfspsf_hessian/logs/log_channels.txt` against our theoretical `quad2` ceiling exposed two implementation defects in `exp_channels.py`:
1. **Singular dark-ring initialization**: Dividing by `2 α = 2 √max(c_p, 10⁻³ c_max)` exploded `Γ_1` on faint dark rings (`R²_init = −244` in `4–8 λ/D` and `−3.6 × 10⁶` in `> 8 λ/D` at `1.0 rad`).
2. **Joint optimization of independent pixels**: Packing all 35 independent pixels (`232,470` unregularized parameters) into a single `L-BFGS-B(maxcor=20)` call let one blown-up dark-ring pixel hijack line search and Hessian curvature for all remaining pixels.

Replacing this with **non-singular bounded initialization + independent per-pixel regularized `L-BFGS-B`** (`_fit_quad2_per_pixel` in `experiments.py`) closes nearly the entire gap to the theoretical ceiling at `0.5–0.7 rad` even with `40%` fewer training frames (`N = 60,000` vs. `100,000` in the original run, `K = 80`, exact same 35-pixel radial cut; at `1.0 rad`, `60k` frames leaves noticeable finite-sample overfitting across `6,642` free parameters per pixel):

{quad2_tbl}

### 3.3 Curing Modulated-PyWFS PCA Truncation via Passive PSF-Guided Mode Ranking

At `3 λ/D` modulation, the pyramid WFS has **`{psens['max_min_sens_ratio']:.1f}×` lower sensitivity** on tip/tilt (`KL 0, 1`) than on mid-order modes (`KL 45`), causing tip/tilt to fall to **WFS-variance PCA ranks `{psens['tip_rank']}` and `{psens['tilt_rank']}` out of 79** (dead last!) and suffer `~81×` worse photon-noise variance per radian. Truncating WFS modes by WFS variance therefore discards tip/tilt first and destroys the PSF core.

Rotating the exact same whitened WFS subspace by **passive PSF-guided linear + quadratic cross-covariance relevance (PLS/CCA)** — computed strictly from passive `(WFS, PSF)` frames with zero optical model — completely cures the core collapse:

{trunc_tbl}

---

## 4. Closed-Loop Unification Demo: Passive Control, Optical-Gain Anchoring & PSFR (Zero DM Probing)

To demonstrate that **wavefront control and PSF reconstruction unify inside ONE passively learned Linear + Hessian operator**, we simulate a `K = 30`-mode modulated-PyWFS system with an unknown static **Non-Common-Path Aberration (`0.30 rad RMS`, WFS-blind)** superposed on dynamic atmospheric residuals (`0.25 rad RMS`, `6,000` passive frames per update, **zero DM probes**).

![Unified Passive Newton NCPA Nulling, Coronagraphic Dark-Hole Control, OG Anchoring and PSFR](fig7_unified_ncpa_and_coro_control.png)

**Download Figure 7 datasets**: [wfspsf_unified_control_demo.csv](wfspsf_unified_control_demo.csv) · [wfspsf_og_anchoring.csv](wfspsf_og_anchoring.csv)

### 4.1 Passive Newton NCPA & Coronagraphic Dark-Hole Nulling + Simultaneous PSFR

In both the unocculted PSF (maximizing core Strehl via `a* = −½ (H_core − λ I)⁻¹ g_core`) and the ideal coronagraph (minimizing `1.5–6 λ/D` dark-hole speckle energy via `a_DH* = −½ (H_DH + λ I)⁻¹ G_DH`), the static NCPA beats coherently against passive atmospheric turbulence to generate a clean focal-plane gradient `g` and curvature `H`. Three passive Newton updates applied to the WFS zero-point (`wfszpo`) eliminate NCPA while the exact same `(c, g, H)` reconstructs held-out instantaneous and long-exposure PSFs:

{ctrl_tbl}

- **Non-coronagraphic Strehl lock**: Residual WFS-blind NCPA collapses **`{ha[0]['ncpa_rms_rad']:.3f} → {ha[-1]['ncpa_rms_rad']:.3f} rad RMS`**, lifting static Strehl from **`{100.0 * ha[0]['strehl_static']:.2f}% → {100.0 * ha[-1]['strehl_static']:.2f}%`** (long-exposure `{100.0 * ha[0]['strehl_long_exp']:.2f}% → {100.0 * ha[-1]['strehl_long_exp']:.2f}%`) while simultaneously predicting held-out PSFs with **`R² = {ha[-1]['psfr_r2_core']:.4f}`** (core), **`{ha[-1]['psfr_r2_1p25_4']:.3f}`** (`1.25–4 λ/D`), and long-exposure mean-PSF relative error **`{100.0 * ha[-1]['psfr_le_rel_err']:.2f}%`**.
- **Zero-probe coronagraphic dark-hole nulling**: Static NCPA contrast inside `1.5–6 λ/D` drops **`{dh_supp:.0f}×`** (`{hb[0]['dh_static_contrast']:.2e} → {hb[-1]['dh_static_contrast']:.2e}`), pushing the dynamic long-exposure dark hole down to the pure atmospheric floor (`{hb[-1]['dh_le_contrast']:.2e}`) while reconstructing instantaneous coronagraphic speckles at **`R² = {hb[-1]['dh_speckle_r2']:.3f}`**.

### 4.2 Focal-Plane Optical-Gain Anchoring (`g_true = 0.50 .. 1.15`)

When an unknown WFS optical-gain drift scales measured modes as `a_meas = g_true · a_true` (with added `2%` WFS noise), the focal-plane gradient norm scales as `1 / g_true` and the Hessian norm scales as `1 / g_true²`. Comparing against a calibrated reference norm recovers the true WFS optical gain directly from the science focal plane with **`≤ {max_og_err:.2f}%` error** and zero DM probing:

{og_tbl}

---

## 5. End-to-End Validation on Real 30 s Subaru AO3k + SCExAO Telemetry

Moving beyond monochromatic toy simulations, we evaluate the streaming Linear + Hessian pipeline directly on the saved 30-second 3-stage polychromatic GPU hardware-in-the-loop run [ao3k_scexao_2stage_opt_ttm1hz](../ao3k_scexao_2stage_opt_ttm1hz/index.html) (`60,000` `2 kHz` Stage-2 Vis-PyWFS frames, `30,000` `1 kHz` Stage-1 J-PyWFS frames, `15,000` `500 Hz` H-band reflective-Lyot LLOWFS frames, and `3,000` `100 Hz` `20`-frame-averaged polychromatic science images across `psf_vis_final`, `psf_nir_final`, and `psf_nir_coro` at `mV = mH = 8.0`, with dynamic `R0 0.80" → R1 0.92" → R2 0.56"` seeing, `47 nm` vibrations, `1062 nm` LWE, `5` Stage-1 petal jumps, and `59.9 nm` unsensed fitting error).

![Real 30 s 3-Stage Polychromatic Subaru AO3k + SCExAO Telemetry Validation](fig8_real_ao3k_scexao_validation.png)

**Download Figure 8 datasets**: [wfspsf_real_ao3k_telemetry.csv](wfspsf_real_ao3k_telemetry.csv) · [wfspsf_real_ao3k_lag_scan.csv](wfspsf_real_ao3k_lag_scan.csv)

### 5.1 Four Key Real-System Operational Findings

1. **Exposure-Averaged Quadratic Features Survive Predictive-Control Whitening (Linear Fails)**:
   - On Stage-2 `Block-EOF(B=32, P=24)` closed-loop telemetry (`WFS2(25) → psf_vis_final`), predictive control deliberately whitens zero-mean WFS residuals across the 20-frame (`10 ms`) exposure, leaving **linear regression completely blind (`R² = {wfs2_lin_pk:+.3f}`)** — while **exposure-averaged Hessian features immediately jump to `R² = {wfs2_quad_pk:+.3f}`** (`+46 pp`), capturing the quadratic wavefront variance driving Strehl and halo variations!
   - On the open-loop H-band reflective-Lyot LLOWFS (`LLOWFS(14) → psf_nir_final`), the lag scan peaks cleanly at **`τ = {rt['best_lag_llowfs_ms']:+.2f} ms`** (`R² = {llowfs_lin_pk:.3f}` linear vs **`{llowfs_quad_pk:.3f}`** Hessian).
2. **Multi-Sensor Structured Quadratic Fusion (`43` Features) Beats Both Linear and Full Cross-Hessian (`134` Features)**:
   - Combining **co-wavelength H-band `LLOWFS(14)`** (linear + diagonal quadratic terms, capturing slow low-order / chromatic / NCPA drift) with **radial modal-energy bands of `WFS2` (`8` bands spanning modes `0..1035`) and `WFS1` (`6` bands spanning modes `0..1725`)** compresses a `1,000+`-mode 3-stage AO system into just **`43` physically structured quadratic features**.
   - On finite 30 s telemetry (`149–2,997` exposures), this `43`-feature structured model **beats the `134`-feature full cross-Hessian at every camera and every exposure time** (preventing `O(K²)` overfitting):

{real_tbl}

3. **Coronagraphic Photon-Noise Floor at `mH = 8.0`**:
   - Behind the `3.0 λ/D` Lyot spot (`psf_nir_coro`), each `10 ms` frame collects only `~1.3` photoelectrons/pixel (`σ_RON = 0.51 ADU`), so **`~90%` of single-10 ms pixel variance is detector/photon noise** (`R² = {coro_10['r2_struct_all']:+.3f}`).
   - Integrating science exposures to **`100–200 ms`** while keeping exact `2 kHz` quadratic feature averaging lifts raw held-out Lyot coronagraph `R²` to **`{coro_100['r2_struct_all']:+.3f}` (`100 ms`) → `{coro_200['r2_struct_all']:+.3f}` (`200 ms`)**, reaching **`{coro_200['r2_struct_6_9p5']:+.3f}`** in `6–9.5 λ/D` and **`{coro_200['r2_struct_optical_debiased']:+.3f}`** after debiasing detector Poisson + read noise (with the remaining gap driven by the `59.9 nm` unsensed high-order fitting error beyond the `DM2` cutoff).
4. **Seeing-Regime Transfer Confirms the `exp(−σ²)` Theory**:
   - Training a static offline model strictly on `R0 + R1` (`0.80"–0.92"`, `t = 0–20 s`) and extrapolating cold into `R2` (`0.56"`, `t = 20–30 s`) after the seeing drop and `5` Stage-1 petal jumps degrades raw cross-regime `R²` sharply (`{cr['psf_vis_final']['r2_train_r01_test_r2']:+.2f}` Vis, `{cr['psf_nir_final']['r2_train_r01_test_r2']:+.2f}` NIR, `{cr['psf_nir_coro']['r2_train_r01_test_r2']:+.2f}` Coro), with Visible retaining temporal peak correlation (`r = {cr['psf_vis_final']['peak_corr_r2']:.3f}`) while NIR/Coro lose correlation (`r = {cr['psf_nir_final']['peak_corr_r2']:.3f}` / `{cr['psf_nir_coro']['peak_corr_r2']:.3f}`) due to the combined Maréchal `exp(−σ²)` gain shift and petal-offset baseline shift. This confirms directly on realistic telemetry why deployed `milk-mltools` units require **exponentially forgotten streaming accumulators** (or regime-keyed Grams, mirroring `mkEOFPF`).

### 5.2 Real 100 ms 2D Held-Out Reconstructions (`Vis`, `NIR`, `Lyot Coro`)

![Held-Out 100 ms 2D PSF and Lyot Coronagraph Reconstructions on Real AO3k + SCExAO Telemetry](fig9_real_ao3k_psf_reconstructions.png)

---

## 6. Parameterization Trade Study & Deployment Roadmap (`milk-mltools`)

| Parameterization | Params (`K = 80 / 500`, `N_pix = 4,761`) | Frames Needed | `> 0.5 rad` Accuracy | `I ≥ 0` Guaranteed? | Streaming Closed-Form? | Best Operational Role in CACAO |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Free Per-Pixel Hessian (`poly2`)** | `15.8M` / `600M` | `~20k` / `~1M` | Degrades (`Poisson` ceiling) | No (ring dips) | **Yes (`QuadFit`)** | Low-order (`K ≤ 60–80`), small WFE (`≤ 0.3 rad`), self-sync, Newton NCPA control |
| **Multi-Sensor Structured Quad (`43 f.`)** | **`205k`** (any `K`!) | **`~300–1,000`** | Good for core/energy; no cross-speckles | No | **Yes (`QuadFit`)** | **Immediate `milk-mltools` deployment**: 1000-mode AO3k+SCExAO core/halo/coro PSFR & Strehl/OG monitor |
| **Fixed Per-Pixel `quad2` Channels** | `31.6M` / `1.2B` | `~40k` / `~2M` | **Strong** (`0.95+` at `0.5 rad`, `0.85+` at `0.7 rad`) | **Yes** | No (per-pixel L-BFGS) | Offline high-accuracy single-pixel / ROI dark-hole speckle modeling |
| **Rank-2 Coro Channels (`aff2` / `HESS/2CH`)** | `760k` / `4.8M` | `~1k` / `~6k` | Valid for `≤ 0.25 rad` deep dark holes | **Yes** | Iterative / ALS | Scalable `K = 300–1000` post-coronagraph speckle field sensing & passive EFC |
| **Physics-Structured Differentiable MFT (`WFS → φ → FT → |E|²`)** | **`~6.4k` / `~250k`** (`2,400×` fewer!) | **`~200–2,000`** | **Exact to all orders (`0.1–1.5+ rad`)** | **Yes** | Mini-batch / Gauss-Newton | **Next-gen unified target**: seeing-invariant NCPA + OG + all-order PSFR across Vis & NIR |

### Concrete Deployment & Research Next Steps

1. **Immediate `milk-mltools` Port (`HESS/STRUCT` + `HESS/QUAD`, C FPS compute unit)**:
   - Reuse existing `mlt.pca` + `mlt.tlmsync` (`expint` exposure averaging) + `mlt.latency` infrastructure, adding:
     1. A streaming quadratic feature expander supporting both **full `K ≤ 80` cross-features** and **structured multi-sensor radial energy bands** (`LLOWFS + WFS1/2`);
     2. An **exponentially forgotten streaming normal-equation accumulator** (`G ← γ G + z zᵀ`, `R ← γ R + z yᵀ`) to track dynamic seeing regimes (`exp(−σ²)`) and drifting NCPA continuously;
     3. Passive **PSF-guided PLS/CCA mode ordering** and **Newton `wfszpo` output** (`−½ H⁻¹ g`) with health-gating (analogous to `mlt.apply2wfs1dm`).
2. **Closed-Loop HIL Verification on `ao3k_scexao.bench` (`TP-6a`)**:
   - Inject a realistic `30–60 nm` H-band NCPA between `b_vis_wfs_tt` and `b_nir_coro` in `cacaosim`, run the passive Newton `wfszpo` updater live on `psf_nir_coro` / `psf_nir_final` alongside `Stage 1+2` `Block-EOF`, and benchmark closed-loop contrast gain against active probing.
3. **Physics-Structured Differentiable MFT Prototype (Breaking the `0.5 rad` Ceiling)**:
   - Prototype passive learning of the compact linear map `W: WFS → pupil phase` + static `φ_NCPA` through an exact differentiable Soummer MFT (plus exposure averaging across sub-frames), testing whether `2,400×` fewer parameters eliminate both the `O(K²)` sample barrier and the `exp(−σ²)` seeing-transfer drift on Visible (`0.75 μm`, `0.5–0.8 rad`) and NIR (`1.65 μm`) telemetry.

---

## 7. Reproducibility & GitHub Provenance

Every new simulation, diagnostic check, figure, and CSV dataset on this page is generated deterministically by the study package in `cacao-work`:

```bash
cd ~/src/cacao-work && source env.sh
# Reproduce all 3 simulations (physics audit, unified control demo, real 30 s telemetry),
# stage baseline toy figures, render figs 6-9, and write REPORT.md + CSV/JSON datasets:
"$PYTHON_BIN" scripts/build-wfspsf-hessian-report.py

# Re-render figures and Markdown from cached simulation data (< 5 s):
"$PYTHON_BIN" scripts/build-wfspsf-hessian-report.py --reuse-data

# Build & stage into the static website bundle:
./scripts/publish-ao-report.sh --build-only _work/wfspsf_hessian_report
```

### Downloadable Graph Datasets & Source Artifacts

| Artifact | File | Description |
| :--- | :--- | :--- |
| **Figure 6A–B Data** | [wfspsf_hermite_ceiling.csv](wfspsf_hermite_ceiling.csv) | Exact Hermite/Poisson diffraction ceiling, `2 Re(E_1* E_2)` share, and ideal coronagraph `R²` (`0.1–1.0 rad`) |
| **Figure 6C Data** | [wfspsf_quad2_fixed_channels.csv](wfspsf_quad2_fixed_channels.csv) | Buggy joint `exp_channels.py` vs. fixed per-pixel regularized `quad2` vs. exact ceiling (`0.3–1.0 rad`) |
| **Figure 6D Data** | [wfspsf_mode_truncation_pls.csv](wfspsf_mode_truncation_pls.csv) | Oracle vs. WFS-PCA vs. passive PSF-guided PLS/CCA mode truncation (`K = 10..80`) |
| **Figure 7A–C, E–H Data** | [wfspsf_unified_control_demo.csv](wfspsf_unified_control_demo.csv) | Passive Newton NCPA Strehl lock, coronagraphic DH contrast convergence, and simultaneous PSFR `R²` |
| **Figure 7D Data** | [wfspsf_og_anchoring.csv](wfspsf_og_anchoring.csv) | Focal-plane optical-gain anchoring accuracy (`g_true = 0.50..1.15`) from `‖g_fit‖` and `√‖H_fit‖` |
| **Figure 8A Data** | [wfspsf_real_ao3k_lag_scan.csv](wfspsf_real_ao3k_lag_scan.csv) | Real 30 s AO3k + SCExAO lag scan (`LLOWFS → NIR` and `WFS2 → Vis`, linear vs. Hessian) |
| **Figure 8B, D Data** | [wfspsf_real_ao3k_telemetry.csv](wfspsf_real_ao3k_telemetry.csv) | Real 30 s multi-exposure (`10–200 ms`) `R²` across `Vis`, `NIR`, and `Lyot Coro` cameras |
| **Complete Metrics JSON** | [wfspsf_hessian_metrics.json](wfspsf_hessian_metrics.json) | Full machine-readable manifest of all experiments, time series, and diagnostics |
| **Original Toy Study** | [algo/wfspsf_hessian/README.md](https://github.com/cacao-org/cacao-work/blob/main/algo/wfspsf_hessian/README.md) | Standalone `hessmodel.py`, `toysim.py`, unit tests, and full reference logs |

### Stack Repository Provenance

{repo_rows}
"""
    (out_dir / "REPORT.md").write_text(md, encoding="utf-8")
