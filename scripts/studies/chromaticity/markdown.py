#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate REPORT.md (pure-stdlib GFM), study_meta.json, and CSV data tables for
the Atmospheric Chromaticity & Dual-Wavelength Extrapolation Technical Report.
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


def _write_csv_tables(out_dir: Path, manifest: dict[str, Any]) -> None:
    """Export machine-readable CSV datasets for zenith scan and noise trade-off."""
    z_rows = manifest["zenith_scan"]
    z_fields = [
        "z_deg",
        "airmass",
        "dR_mas",
        "dr_jet_cm",
        "dr_max_cm",
        "disp_pr_nm",
        "shear_pr_nm",
        "shear_straight_pr_nm",
        "diff_pr_nm",
        "tot_unscaled_pr_nm",
        "tot_scaled_pr_nm",
        "tot_scaled_ptt_nm",
        "wiener1_pr_nm",
        "scint_s_nm",
        "strehl_chrom_scaled",
        "dm_disp_pr_nm",
        "dm_shear_pr_nm",
        "dm_diff_pr_nm",
        "dm_tot_unscaled_pr_nm",
        "dm_tot_scaled_pr_nm",
        "dm_tot_scaled_ptt_nm",
        "dm_wiener1_pr_nm",
        "dm_scint_s_nm",
    ]
    with (out_dir / "chromaticity_zenith_scan.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=z_fields)
        w.writeheader()
        for r in z_rows:
            w.writerow({k: f"{r[k]:.4f}" for k in z_fields})

    n_rows = manifest["extrap_noise"]
    n_fields = [
        "z_deg",
        "sigma_n0_nm",
        "m_R_approx",
        "wfe_1s",
        "wfe_1w",
        "wfe_1c",
        "wfe_2l",
        "wfe_2w",
        "wfe_2c",
        "gain_w2_vs_w1_pct",
    ]
    with (out_dir / "chromaticity_extrap_noise.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=n_fields)
        w.writeheader()
        for r in n_rows:
            row_out = {
                k: ("" if r[k] is None else f"{r[k]:.4f}")
                for k in n_fields
            }
            w.writerow(row_out)


def write_report_outputs(
    *,
    out_dir: Path,
    src_root: Path,
    manifest: dict[str, Any],
) -> None:
    """Write chromaticity_metrics.json, CSV tables, study_meta.json, and REPORT.md."""
    (out_dir / "chromaticity_metrics.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv_tables(out_dir, manifest)

    site = manifest["site"]
    disp = manifest["dispersion"]
    z_by_deg = {int(round(r["z_deg"])): r for r in manifest["zenith_scan"]}
    nl_by_deg = {int(round(r["z_deg"])): r for r in manifest["extrap_noiseless"]}
    mm_by_deg = {int(round(r["z_deg"])): r for r in manifest["mismatch"]}

    # Referenced simulations staged in cacao-work
    ref_sims = [
        "ao3k_scexao_2stage_fourier_rnull_mopt",
        "default-bright",
        "default-slow",
        "default-bright-slow",
    ]
    archived_sims = [
        "ao3k_scexao_pyrwfs_windlayers_fresnel",
        "ao3k_scexao_s08_realistic_mod3",
        "ao3k_scexao_unmod12_mh8_opt",
    ]
    repos = _collect_repo_commits(src_root)

    study_meta = {
        "report_type": "tech_report",
        "domain": "atmosphere-optics",
        "subtopic": "chromaticity",
        "topic": "Atmospheric Chromaticity (700 nm → 1650 nm) & Dual-Wavelength (600/750 nm) Extrapolation",
        "cacao_features": [
            "Ciddor (1996) Air Refractivity",
            "Spherical Bouguer Curved-Ray Shear",
            "Split-Step Fresnel Wave Optics",
            "2D Anisotropic 2λ Wiener Extrapolation",
        ],
        "referenced_simulations": ref_sims,
        "archived_simulations": archived_sims,
        "nav_label": "Atmospheric Chromaticity",
        "button_label": "Read Atmospheric Chromaticity Report",
        "summary": (
            "Quantifies atmospheric chromatic wavefront error between a 700 nm visible WFS and a "
            "1650 nm H-band science camera across zenith angles 0°–75° (bulk air dispersion, "
            "curved spherical-Earth Bouguer ray separation, and chromatic Fresnel diffraction), "
            "validated with multi-layer split-step wave optics on the Subaru 7.95 m Maunakea "
            "model, and evaluates dual-wavelength (600 & 750 nm) extrapolation under photon "
            "noise, coronagraphic contrast, Cn² mismatch, and pupil-registration constraints."
        ),
        "badges": [
            "FEATURED STUDY",
            f"700→1650 nm (DM25): {z_by_deg[45]['dm_tot_scaled_pr_nm']:.1f} nm @ 45° · {z_by_deg[60]['dm_tot_scaled_pr_nm']:.1f} nm @ 60°",
            f"600/750→1650 Leverage: E = {disp['E_moist']:.3f} (<0.01% height drift)",
            f"2λ Wiener @ 60°: {nl_by_deg[60]['dm_1s']:.1f} → {nl_by_deg[60]['dm_2w']:.1f} nm (312× contrast @ 3 λ/D)",
            "Reg. Tolerance: δx ≲ 2 mm (0.025% D)",
        ],
        "reproducibility": {
            "bench_file": "ao3k_scexao.bench",
            "metrics_file": "chromaticity_metrics.json",
            "run_command": "./scripts/build-chromaticity-report.py",
            "repositories": repos,
        },
    }
    (out_dir / "study_meta.json").write_text(
        json.dumps(study_meta, indent=2) + "\n", encoding="utf-8"
    )

    # Build Markdown tables
    disp_rows_md = []
    lam_labels = {
        500: "`500 nm` (Ref)",
        600: "**`600 nm` (WFS-1)**",
        700: "**`700 nm` (WFS)**",
        750: "**`750 nm` (WFS-2)**",
        1220: "`1220 nm` (AO3k J)",
        1650: "**`1650 nm` (Sci H)**",
    }
    for r in disp["rows"]:
        lnm = int(round(r["lam_nm"]))
        disp_rows_md.append(
            f"| {lam_labels.get(lnm, f'`{lnm} nm`')} "
            f"| `{r['N_tot_1e6']:.3f}` | `{r['N_dry_1e6']:.3f}` | `{r['N_wet_1e6']:.3f}` "
            f"| `{r['gamma_1650']:.6f}` | `{r['dN_1650_1e6']:.3f}` | `{r['inv_lam2']:.4f}` |"
        )

    ray_rows_md = []
    for r in manifest["ray_table"]:
        ray_rows_md.append(
            f"| `{r['z_deg']:.0f}°` | `{r['airmass']:.3f}` | `{r['dR_700_1650_mas']:.1f} mas` "
            f"| `{r['dr_bl3_cm']:.3f} cm` | `{r['dr_jet_cm']:.3f} cm` | `{r['dr_fa5_cm']:.3f} cm` "
            f"| **`{r['dr_fa6_cm']:.3f} cm`** | `{r['dr_straight_fa6_cm']:.3f} cm` "
            f"| `{r['E_jet']:.5f}` |"
        )

    zfull_rows_md = []
    for r in manifest["zenith_scan"]:
        zd = int(round(r["z_deg"]))
        bold = "**" if zd in (45, 60, 70) else ""
        zfull_rows_md.append(
            f"| {bold}`{zd}°`{bold} | `{r['airmass']:.2f}` | `{r['disp_pr_nm']:.2f}` "
            f"| `{r['shear_pr_nm']:.2f}` | `{r['shear_straight_pr_nm']:.2f}` "
            f"| `{r['diff_pr_nm']:.2f}` | `{r['tot_unscaled_pr_nm']:.2f}` "
            f"| {bold}`{r['tot_scaled_pr_nm']:.2f}`{bold} (`{r['tot_scaled_ptt_nm']:.2f}`) "
            f"| `{r['wiener1_pr_nm']:.2f}` | `{r['scint_s_nm']:.2f}` "
            f"| `{r['strehl_chrom_scaled'] * 100.0:.2f}%` |"
        )

    zdm_rows_md = []
    for r in manifest["zenith_scan"]:
        zd = int(round(r["z_deg"]))
        bold = "**" if zd in (45, 60, 70) else ""
        dom = "Fresnel Diffraction" if zd < 20 else ("Diffraction ≈ Shear" if zd == 20 else "**Refractive Beam Shear**")
        zdm_rows_md.append(
            f"| {bold}`{zd}°`{bold} | `{r['dm_disp_pr_nm']:.2f}` "
            f"| `{r['dm_shear_pr_nm']:.2f}` / `{r['dm_shear_ptt_nm']:.2f}` "
            f"| `{r['dm_diff_pr_nm']:.2f}` | `{r['dm_tot_unscaled_pr_nm']:.2f}` "
            f"| {bold}`{r['dm_tot_scaled_pr_nm']:.2f}` / `{r['dm_tot_scaled_ptt_nm']:.2f}`{bold} "
            f"| `{r['dm_wiener1_pr_nm']:.2f}` | `{r['dm_scint_s_nm']:.2f}` | {dom} |"
        )

    wo_rows_md = []
    for r in manifest["waveoptics_validation"]:
        wo_rows_md.append(
            f"| `{r['z_deg']:.0f}°` "
            f"| `{r['sim_shr']:.2f}` / `{r['ana_shr']:.2f}` "
            f"| `{r['sim_scl_full']:.2f}` / `{r['ana_scl_full']:.2f}` "
            f"| `{r['sim_scl_dm']:.2f}` / `{r['ana_scl_dm']:.2f}` "
            f"| `{r['sim_sub_full']:.1f}` / `{r['sim_sub_dm']:.1f}` "
            f"| `{r['sim_chi7']:.3f}` / `{r['ana_chi7']:.3f}` "
            f"| `{r['sim_chi6']:.3f}` "
            f"| `{r['sim_lin2_dm']:.2f}` / `{r['ana_lin2_dm']:.2f}` |"
        )

    sens_notes = [
        f"Reference (`r₀ = {site['r0_500_cm']:.1f} cm` @ 500 nm)",
        "Scales as `r₀⁻⁵/⁶ ≈ (seeing)⁵/⁶`",
        "Shear & diffraction nearly independent of `D`; unscaled disp. grows `12.8 → 22.9 nm`",
        "Larger `r₀` (`15.5 cm`) for same `0.65\"` FWHM reduces high-`f` power",
        "`+26%` WFE (`∝ f_FA¹/²`)",
        "`1.6×` denser air ⇒ `1.46×` larger shear (`48.6 → 71.0 nm` @ 60°)",
    ]
    sens_rows_md = []
    for item, note in zip(manifest["sensitivity"], sens_notes):
        bz = item["by_z"]
        sens_rows_md.append(
            f"| {item['label']} | `{bz[0]['tot_scaled_pr_nm']:.1f}` "
            f"| `{bz[30]['tot_scaled_pr_nm']:.1f}` | `{bz[45]['tot_scaled_pr_nm']:.1f}` "
            f"| `{bz[60]['tot_scaled_pr_nm']:.1f}` | {note} |"
        )

    nl_rows_md = []
    for r in manifest["extrap_noiseless"]:
        zd = int(round(r["z_deg"]))
        if zd not in (0, 15, 30, 45, 60, 70, 75):
            continue
        gain_str = "—" if zd == 0 else f"**`{r['dm_1s'] / max(r['dm_2w'], 1e-6):.1f}×`**"
        nl_rows_md.append(
            f"| `{zd}°` | `{r['dm_1u']:.2f}` | `{r['dm_1s']:.2f}` | `{r['dm_1w']:.2f}` "
            f"| `{r['dm_1c']:.2f}` | **`{r['dm_2l']:.2f}`** | **`{r['dm_2w']:.2f}`** "
            f"| `{r['dm_2c']:.2f}` | {gain_str} "
            f"| `{r['full_1s']:.1f}` / `{r['full_2l']:.1f}` / `{r['full_2w']:.1f}` |"
        )

    noise_sel = [
        (30, 1.0), (30, 2.0), (30, 5.0),
        (45, 1.0), (45, 2.0), (45, 5.0), (45, 10.0),
        (60, 1.0), (60, 2.0), (60, 5.0), (60, 10.0), (60, 20.0),
        (70, 2.0), (70, 5.0), (70, 10.0), (70, 20.0),
    ]
    n_lookup = {(int(round(r["z_deg"])), round(r["sigma_n0_nm"], 1)): r for r in manifest["extrap_noise"]}
    noise_rows_md = []
    last_z = -1
    for zd, sn in noise_sel:
        r = n_lookup[(zd, sn)]
        z_lbl = f"**`{zd}°`**" if zd != last_z else ""
        last_z = zd
        mr_s = f"`{r['m_R_approx']:.1f}`" if r["m_R_approx"] is not None else "bright"
        g_s = f"**`−{r['gain_w2_vs_w1_pct']:.1f}%`**" if r["gain_w2_vs_w1_pct"] >= 20.0 else f"`−{r['gain_w2_vs_w1_pct']:.1f}%`"
        noise_rows_md.append(
            f"| {z_lbl} | `{sn:.1f} nm` | {mr_s} | `{r['wfe_1s']:.2f}` | `{r['wfe_1w']:.2f}` "
            f"| `{r['wfe_1c']:.2f}` | `{r['wfe_2l']:.2f}` | **`{r['wfe_2w']:.2f}`** "
            f"| `{r['wfe_2c']:.2f}` | {g_s} |"
        )

    contrast_rows_md = []
    last_cz = -1
    for r in manifest["contrast"]:
        zd = int(round(r["z_deg"]))
        z_lbl = f"**`{zd}°`**" if zd != last_cz else ""
        last_cz = zd
        ratio = r["c_1s_par"] / max(r["c_2w_par"], 1e-30)
        ratio_str = f" (**`{ratio:.0f}×`**)" if ratio >= 30.0 else ""
        contrast_rows_md.append(
            f"| {z_lbl} | `{r['sep_ld']:.0f} λ/D` "
            f"| `{r['c_1s_par']:.2e}` / `{r['c_1s_perp']:.1e}` "
            f"| `{r['c_1w_par']:.2e}` | `{r['c_1c_par']:.2e}` | `{r['c_2l_par']:.2e}` "
            f"| **`{r['c_2w_par']:.2e}`**{ratio_str} | `{r['c_2c_par']:.2e}` | `{r['c_scint_h']:.2e}` |"
        )

    pair_rows_md = []
    for p in manifest["wavelength_pairs"]:
        b = p["by_sig"]
        pair_rows_md.append(
            f"| {p['label']} | `{p['E_lev']:.3f}` | `{p['noise_mult_rms']:.2f}×` "
            f"| `{b['0']['lin']:.2f}` / `{b['0']['wnr']:.2f}` "
            f"| `{b['2']['lin']:.2f}` / **`{b['2']['wnr']:.2f}`** "
            f"| `{b['10']['lin']:.2f}` / `{b['10']['wnr']:.2f}` | {p['note']} |"
        )

    reg_rows_md = []
    for r in manifest["registration"]:
        reg_rows_md.append(
            f"| `{r['dx_mm']:.1f} mm` | `{r['pct_D']:.3f}%` | `{r['scexao_act']:.3f} act` "
            f"| **`{r['wfe_dm25_nm']:.2f} nm`** | `{r['wfe_full_nm']:.2f} nm` |"
        )

    wv_rows_md = []
    for r in manifest["water_vapor"]:
        wv_rows_md.append(
            f"| {r['label']} | `{r['diff_disp_pct']:.3f}%` | `{r['opd_wv_nm']:.0f} nm` | `{r['wfe_wv_nm']:.2f} nm` |"
        )

    repro_rows = []
    for repo in repos:
        url = repo["url"]
        sha = repo.get("commit", "")
        short = repo.get("short_commit", sha[:7] if sha else "HEAD")
        c_cell = f"[`{short}`]({url}/commit/{sha})" if sha else "`HEAD`"
        repro_rows.append(
            f"| [{repo['name']}]({url}) | `{repo.get('branch', 'main')}` | {c_cell} | {repo.get('role', '')} |"
        )

    report_md = f"""# Atmospheric Chromaticity in Extreme Adaptive Optics: WFS (700 nm) vs. Science (1650 nm) & Dual-Wavelength (600 / 750 nm) Extrapolation

- **Observatory & Turbulence Baseline**: Maunakea summit (`h_site = 4,205 m` ASL, `P = 615 hPa`, `T = 2.0 °C`, `RH = 20%`, `CO₂ = 415 ppm`), exact 7-layer Maunakea von Kármán profile (`atmturb_profile.c`, `71.3%` boundary layer + `28.7%` free atmosphere, `L₀_eff = 34.4 m`), median seeing `0.65"` at `500 nm` (`r₀(500 nm) = {site['r0_500_cm']:.2f} cm`, `r₀(1650 nm) = {site['r0_1650_cm']:.1f} cm`), Subaru `D = 7.95 m` circular and Nasmyth-IR pupils (`DM25` control radius `f ≤ 25 c/p = 3.145 m⁻¹`).
- **Physical Engine**: Ciddor (1996) moist/dry air refractivity (`cacaosim_disp.c`), exact spherical-Earth Bouguer curved-ray tracing (`α(∞) = z_true`), spectral-accuracy 2D Fourier/Rytov chromatic transfer functions, and full nonlinear multi-layer split-step Fresnel wave-optics Monte-Carlo validation (`512×512`, 16 independent 7-layer realizations per zenith angle).
- **Companion Pages**: [Default Turbulence & Perturbation Model](../turbulence/index.html) · [DEFAULT (`m=8, 1× wind`)](../ao3k_scexao_2stage_fourier_rnull_mopt/index.html) · [DEFAULT-BRIGHT (`m=6, 1× wind`)](../default-bright/index.html) · [DEFAULT-SLOW](../default-slow/index.html) · [DEFAULT-BRIGHT-SLOW](../default-bright-slow/index.html) · [Options Reference](../reference/index.html)

> **Executive Summary**: After applying trivial scalar dry-air refractivity scaling (`g = N(1650)/N(700) = 0.9905`), the in-band (`f ≤ 25 c/p`, SCExAO 50×50 DM) chromatic WFE between a `700 nm` WFS and a `1650 nm` H-band science camera rises from **`{z_by_deg[0]['dm_tot_scaled_pr_nm']:.1f} nm`** at zenith to **`{z_by_deg[30]['dm_tot_scaled_pr_nm']:.1f} nm`** (`30°`), **`{z_by_deg[45]['dm_tot_scaled_pr_nm']:.1f} nm`** (`45°`), **`{z_by_deg[60]['dm_tot_scaled_pr_nm']:.1f} nm`** (`60°`), **`{z_by_deg[70]['dm_tot_scaled_pr_nm']:.1f} nm`** (`70°`), and **`{z_by_deg[75]['dm_tot_scaled_pr_nm']:.1f} nm`** (`75°`) — dominated above `z ≈ 20°` by **curved-ray refractive beam shear**, which drives a bright anisotropic "butterfly" coronagraphic halo along zenith (`2.04×10⁻⁴` raw contrast at `3 λ/D` at `z = 60°`, `24×` brighter than H-band scintillation). Using **dual-wavelength WFS measurements at `600 nm` and `750 nm`** benefits from a remarkably small, altitude-invariant Cauchy leverage factor **`E = {disp['E_moist']:.4f}`** (`< 0.01%` variation from `0` to `21 km` AGL): while naive pointwise linear extrapolation amplifies photon noise by **`{disp['noise_amp_5050_rms']:.2f}×` RMS** (`{disp['noise_amp_5050_var']:.1f}×` variance) and only helps on very bright stars, a **2D anisotropic spatial-frequency Wiener extrapolator** never degrades below 1λ performance, slashes bright-star chromatic WFE by **`4.6×–6.7×`** (`{nl_by_deg[60]['dm_1s']:.1f} → {nl_by_deg[60]['dm_2w']:.1f} nm` noiseless; `29.4 → 9.8 nm` at `σ_n0 = 2 nm` at `60°`), suppresses `3 λ/D` coronagraphic contrast by **`312×`**, and requires differential 600–750 nm pupil registration held to **`≲ 1–2 mm`** on the `7.95 m` primary (`0.025%` of `D`).

---

## 1. Atmospheric Dispersion & Curved-Ray Refraction Geometry

```mermaid
flowchart LR
    STAR["Distant Star<br/>True Zenith z_true (h → ∞)"] --> ATMO["7-Layer Maunakea Atmosphere<br/>Ciddor N(h, λ) + Curved Bouguer Rays"]
    ATMO -->|"λ = 600 nm, Δr⊥ = (1+E) δ_k"| WFS1["Visible WFS Ch. 1 (600 nm)<br/>Phase φ₆₀₀ (+ optional Amp χ₆₀₀)"]
    ATMO -->|"λ = 750 nm, Δr⊥ = E δ_k"| WFS2["Visible WFS Ch. 2 (750 nm)<br/>Phase φ₇₅₀ (+ optional Amp χ₇₅₀)"]
    ATMO -->|"λ = 1650 nm, Δr⊥ = 0"| SCI["H-Band Science / Coronagraph<br/>Target OPD W₁₆₅₀ + Scint. χ₁₆₅₀"]
    WFS1 --> WIENER["2D Anisotropic Wiener Filter w_opt(f∥, f⊥)<br/>Low-f: Linear Shear Extrap (E = 1.381)<br/>High-f / ⊥: Regularized Averaging"]
    WFS2 --> WIENER
    WIENER -->|"Optimal DM Command Ŵ₁₆₅₀"| DM["Achromatic Reflective DM<br/>Cancels Disp. + 1st/2nd-Order Shear"]
    DM -.->|"Residual ΔW → Butterfly Halo"| SCI
```

### 1.1 Maunakea Moist-Air Refractivity (Ciddor 1996)

At the Maunakea summit (`P = 615 hPa`, `T = 2.0 °C`, `RH = 20%`, water-vapor partial pressure `p_v = {site['p_v_pa']:.2f} Pa`, `0.23%` molar fraction), exact Ciddor (1996) refractivity `N(λ) = n(λ) − 1` (matching `cacaosim/src/common/cacaosim_disp.c`) gives:

| Wavelength `λ` | `N_tot × 10⁶` | `N_dry × 10⁶` | `N_wet × 10⁶` | `γ(λ) = N(λ)/N(1650)` | `(N − N₁₆₅₀) × 10⁶` | `1/λ²` [`μm⁻²`] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(disp_rows_md)}

Two physical properties govern the entire problem:
1. **Bulk OPD dispersion**: Air refractivity at `700 nm` exceeds `1650 nm` by **`+0.960%`**. Because an achromatic reflective DM driven to zero closed-loop residual on a `700 nm` WFS sets `W_DM = W₇₀₀`, it leaves `0.0096 × W_atm` uncorrected — **`12.8 nm` RMS** at zenith (`7.8 nm` tip/tilt-removed) rising to **`18.0 nm`** at `z = 60°`. Dynamically offsetting the WFS reference slopes by `(1 − N(1650)/N(700)) · W_DM = 0.00951 · W_DM` eliminates **100%** of dry-air dispersion at zero noise penalty.
2. **Favorable `1/λ²` extrapolation leverage**: Although `750 → 1650 nm` is `6×` wider in `λ` than `600 → 750 nm`, air dispersion follows Cauchy's `λ⁻²` law, yielding an exact extrapolation leverage ratio of only:

```text
E = [N(750 nm) − N(1650 nm)] / [N(600 nm) − N(750 nm)]
  = 1.38057  (moist air)   |   1.38043  (dry air)   |   1.41047  (pure 1/λ²)   |   1.42715  (water vapor)
```

### 1.2 Exact Spherical-Earth Bouguer Ray Tracing vs. Naive Straight-Ray Approximation

Rays at wavelengths `λ₁` and `λ₂` coming from the same distant star (identical true zenith angle `z_true` as `h → ∞`) and hitting the same pupil point at `r_site = R_⊕ + h_site` obey Bouguer's invariant in concentric spherical shells:

```text
n(r, λ) · r · sin θ(r, λ) = b(λ) = n(r_site, λ) · r_site · sin z_app(λ)
dψ / dr = tan θ(r, λ) / r,      with boundary condition:   θ(∞) + ψ(∞) = z_true
```

For isotropic 3D turbulence in a horizontal layer at altitude `h`, the Markov phase structure function between two nearly parallel rays separated horizontally by `Δx_horiz(h) = (R_⊕ + h) · Δψ(h)` depends strictly on their **perpendicular (pupil-plane) ray separation**:

```text
Δr⊥(h; λ₁, λ₂, z) = Δx_horiz(h) · cos θ(h)
                  ≈ tan(z) · sec(z) · ∫[h_site → h] ( N(h', λ₁) − N(h', λ₂) ) dh'
```

Because air density decays exponentially with an effective refractive column height of **`H_col = {site['H_col_m']:.0f} m`** above Maunakea, the two rays bend back toward parallel above `~10 km` AGL. Using a naive straight-ray approximation (`Δr_straight = ΔR_ground · (h − h_site) · sec z`) overestimates beam separation by **`1.48×`** at the jet stream (`7.8 km` AGL), **`1.81×`** at `12.0 km` AGL, and **`2.55×`** at `19.5 km` AGL — inflating geometric beam-shear WFE by **`1.66×`**.

> **Simulator Implementation Note (`AtmosphericTurbulenceSimul`)**: In `src/AtmosphericTurbulence/atmturb_geometry.c`, `atmturb_refraction_ray_shift_path()` integrates curved spherical Bouguer trajectories and returns horizontal arc shift `Δx_horiz = r_layer · Δθ`, while layer wind speeds along zenith are foreshortened onto the pupil plane by `cos(z)`. Applying the matching `cos(z)` projection to `delta_r = r_s − r_ref` avoids an extra `1/cos(z)` chromatic shift factor at large zenith angles (`2.0×` at `z = 60°`).

| Zenith `z` | Airmass `sec z` | `ΔR(700−1650)` | `Δr⊥` BL3 (`0.8 km`) | `Δr⊥` Jet (`7.8 km`) | `Δr⊥` FA5 (`12.0 km`) | **`Δr⊥` FA6 (`19.5 km`)** | Naive Straight FA6 | Leverage `E(Jet)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ray_rows_md)}

![Atmospheric Dispersion & Curved-Ray Refraction Geometry (Maunakea, 600 / 700 / 750 / 1650 nm)](fig1_refraction_geometry_and_dispersion.png)

---

## 2. Chromatic WFE Budget (700 nm WFS → 1650 nm Science) vs. Zenith Angle

### 2.1 Coupled 2D Fourier / Rytov Transfer Formalism

For spatial frequency vector `f = (f∥, f⊥)` (`f∥` along the elevation/refraction axis, `f⊥` orthogonal), each turbulent layer `k` with geometric OPD PSD `Φ_k(f)` at `1650 nm` contributes pupil-plane OPD and equivalent scintillation OPD `(λ/2π) χ` via:

```text
H_k(f; λ)   = [N(h_k, λ) / N(h_k, λ_s)] · exp(i · 2π · f∥ · Δr⊥,k(λ, λ_s; z)) · cos(π · λ · L_k(z) · |f|²)
H_χ,k(f; λ) = [N(h_k, λ) / N(h_k, λ_s)] · exp(i · 2π · f∥ · Δr⊥,k(λ, λ_s; z)) · sin(π · λ · L_k(z) · |f|²)
```

Piston-removed (PR) and piston+tip/tilt-removed (PTT) variances are integrated over the circular aperture using exact Noll (1976) MTF filters (`F_PR`, `F_PTT`) on a composite Gauss-Legendre polar grid verified to `< 0.02%` against exact Kolmogorov constants (`1.03242`, `0.13466`). The three mechanisms obey distinct zenith-angle scalings:
- **Bulk Dry-Air Dispersion (unscaled DM)**: `σ_disp(z) ∝ (sec z)¹/²` (isotropic, low-`f` dominated; completely removed by scalar scaling `g = N_s / N_w = 0.9905`).
- **Refractive Beam Shear**: `σ_shear(z) ∝ (tan z)⁵/⁶ · (sec z)⁴/³ = (sin z)⁵/⁶ / (cos z)¹³/⁶` (strictly anisotropic along `f∥`, peaking at mid-to-high spatial frequencies `f ~ 1/(2 Δr⊥)`).
- **Chromatic Fresnel Diffraction (Talbot Phase)**: `σ_diff(z) ∝ (sec z)¹¹/¹²` (isotropic, non-zero even at zenith `z = 0°`, localized around and above the Fresnel frequency `f_F = 1 / √(2 λ_s L_k)` — e.g., `3.5 m⁻¹` at `z = 60°`). Because `|e^(iθ) cos α_w − cos α_s|² = (cos α_w − cos α_s)² + 2 cos α_w cos α_s (1 − cos θ)`, diffractive conversion into amplitude scintillation slightly reduces coupled phase WFE *below* pure geometric shear at `z ≥ 65°`.

### 2.2 Full Spatial Bandwidth (`f → ∞`) Chromatic WFE Table [nm RMS, PR]

| Zenith `z` | `sec z` | Bulk Disp. (unscaled) | Beam Shear (curved) | Beam Shear (straight) | Fresnel Diff. (Talbot) | Total Unscaled | **Total Scaled (PR / PTT)** | 1λ Optimal Wiener | H-Band Scint. (uncorr.) | Chromatic Strehl @ 1650 nm |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
{chr(10).join(zfull_rows_md)}

### 2.3 In-Band AO Dark Hole (`f ≤ 25 c/p = 3.145 m⁻¹`, SCExAO 50×50 DM) [nm RMS]

| Zenith `z` | Bulk Disp. (unscaled) | Beam Shear (PR / PTT) | Fresnel Diff. (Talbot) | Total Unscaled (PR) | **Total Scaled (PR / PTT)** | 1λ Optimal Wiener | H-Band Scint. (in-band) | Dominant Scaled Term |
| :---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | :--- |
{chr(10).join(zdm_rows_md)}

![Chromatic Wavefront Error Budget (WFS 700 nm → Science 1650 nm) vs Zenith Angle](fig2_chromatic_wfe_vs_zenith.png)

### 2.4 Multi-Layer Nonlinear Split-Step Fresnel Wave-Optics Validation

Sixteen independent realizations of the 7-layer Maunakea von Kármán atmosphere were propagated top-down (`23.7 km → 4.205 km` ASL) via exact angular-spectrum Fresnel steps at `600`, `700`, `750`, and `1650 nm` on a `512×512` grid (`L = 16 m`, `Δx = 3.125 cm`, `f_Nyq = 16 m⁻¹`) over both circular and Subaru Nasmyth-IR pupils (`cobs = 0.307`, 4 offset-V spiders):

| Zenith `z` | Geom. Shear (Sim / Ana) [nm] | Tot. Scaled `f≤16 m⁻¹` (Sim / Ana) [nm] | Tot. Scaled DM25 (Sim / Ana) [nm] | Subaru Pupil (Full / DM25) [nm] | `σ_χ(700 nm)` (Sim / Ana) | `σ_χ(600 nm)` Sim | 2λ Linear DM25 (Sim / Ana) [nm] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(wo_rows_md)}

- Analytical Rytov theory matches full nonlinear split-step Fresnel within **`0.3%–3%`** inside the DM25 control band across `z = 0°–70°`, and the Subaru Nasmyth-IR spiders/obscuration alter chromatic WFE by **`< 0.5%`**.
- At **`z = 70°`**, visible scintillation enters the moderate-to-strong regime (`σ_χ(600 nm) = 0.474`, `σ_χ² = 0.225`), adding `+4%–6%` nonlinear second-order multi-layer diffraction excess and marking the onset of visible phase branch points above `z ≈ 70°`.

### 2.5 Sensitivity to Seeing, Turbulence Profile, Site Altitude, Aperture & Water Vapor

| Configuration (`f → ∞`, Total Scaled PR [nm RMS]) | `z = 0°` | `z = 30°` | `z = 45°` | `z = 60°` | Key Physical Scaling |
| :--- | ---: | ---: | ---: | ---: | :--- |
{chr(10).join(sens_rows_md)}

#### Water-Vapor Chromaticity Residual (After Dry-Air Scaling)

| Site Humidity Regime | `|Δγ_wet − Δγ_dry|` (`700 vs 1650 nm`) | Assumed Wet OPD RMS | Residual Water-Vapor WFE |
| :--- | :---: | :---: | :---: |
{chr(10).join(wv_rows_md)}

---

## 3. Dual-Wavelength Extrapolation: 600 nm & 750 nm → 1650 nm

### 3.1 Pointwise Linear Extrapolation vs. 2D Anisotropic Wiener Extrapolation

Define refractivity-normalized wavefront measurements `Ŵ_m(x) = W(x; λ_m) / γ(λ_m)` at `λ₁ = 600 nm` and `λ₂ = 750 nm`. Because `E(h) = 1.3805 ± 0.0001` is height-invariant across `0–21 km` AGL, the model-free linear combination:

```text
Ŵ_lin(x; 1650 nm) = (1 + E) · Ŵ₇₅₀(x) − E · Ŵ₆₀₀(x) ≈ 2.3805 · Ŵ₇₅₀(x) − 1.3805 · Ŵ₆₀₀(x)
```

cancels **1st-order refractive beam shear identically across every layer `k` simultaneously** without knowing `Cn²(h)` or zenith angle `z`. However, pointwise linear extrapolation has two major drawbacks:
1. **High-frequency amplification**: Where `2π f∥ δ_k ≳ 1`, linear weights amplify high-`f` phase differences by up to `2E + 1 = 3.76×` (unfiltered full-band `2λ Linear` is *worse* than `1λ Scaled` for `z ≤ 60°`!). It must be band-limited to the AO control radius.
2. **Severe photon-noise penalty**: Splitting a fixed visible photon budget 50/50 between `600 nm` and `750 nm` amplifies noise variance by **`{disp['noise_amp_5050_var']:.2f}×`** (**`{disp['noise_amp_5050_rms']:.2f}×` RMS**; optimal `{disp['opt_split_600_pct']:.1f}%/{disp['opt_split_750_pct']:.1f}%` split lowers this only to `{disp['noise_amp_opt_var']:.2f}×` variance / `{disp['noise_amp_opt_rms']:.2f}×` RMS).

By contrast, the **exact 2D spatial-frequency MMSE (Wiener) estimator** solves `w_opt(f) = C_yy(f)⁻¹ c_ys(f)` at every `(f∥, f⊥)`:
- **Complex chromatic tomography**: Uses imaginary (phase-shift) weights to separate Maunakea's bimodal boundary layer (`71%`) from the free atmosphere (`29%`), cutting noiseless WFE a further **`2.7×` below linear extrapolation** (`{nl_by_deg[60]['dm_2l']:.1f} → {nl_by_deg[60]['dm_2w']:.1f} nm` at `60°`).
- **Anisotropic SNR adaptation**: Averages `600` and `750 nm` along `f⊥` (zero shear, full broadband SNR) and smoothly tapers from `+2.38 / −1.38` extrapolation at high-SNR low `f∥` (`2–10 λ/D`) to regularized averaging at low-SNR high `f∥` (Figure 4d). It **never degrades below 1λ Wiener at any zenith angle or star magnitude**.
- **Pupil-amplitude augmentation (`1λ` / `2λ Pha+Amp`)**: Because ground-layer turbulence produces negligible scintillation (`sin(π λ L_BL f²) ≈ 0`), adding pupil intensity `χ` (measured for free by a PyWFS/SHWFS) directly isolates high-altitude layers.

### 3.2 Bright-Star (Noiseless) Limit Across Zenith Angle [nm RMS, DM25]

| Zenith `z` | 1λ 700 Unscaled | 1λ 700 Scaled | 1λ 700 Wiener | 1λ 700 Pha+Amp | **2λ 600/750 Linear** | **2λ 600/750 Wiener** | 2λ 600/750 Pha+Amp | Gain (2λ Wnr / 1λ Scl) | Full-Band: 1λ Scl / 2λ Lin / 2λ Wnr |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
{chr(10).join(nl_rows_md)}

### 3.3 Equal-Total-Flux Photon-Noise & Guide-Star Magnitude Trade-Off [nm RMS, DM25]

Total visible flux across `550–850 nm` (`Δλ = 300 nm`) is conserved and split 50/50 between `600 nm` and `750 nm` (`m_R` mapped to Subaru `A = 44.8 m²`, `20%` throughput, `τ_eff = 2 ms`, modulated PyWFS `β_p = 1.8`, `N_modes = 1,963`):

| Zenith `z` | Single-WFS Noise `σ_n0` | Approx. `m_R` | 1λ 700 Scaled | 1λ 700 Wiener | 1λ 700 Pha+Amp | 2λ 600/750 Linear | **2λ 600/750 Wiener** | 2λ 600/750 Pha+Amp | **2λ Wnr vs. 1λ Wnr** |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
{chr(10).join(noise_rows_md)}

![Dual-Wavelength Extrapolation Performance, Noise Trade-Off & Mechanics](fig4_dual_wavelength_extrapolation_performance.png)

### 3.4 Coronagraphic Contrast & the Anisotropic "Butterfly" Speckle Halo (`1650 nm`)

Evaluating `C_raw(α) = (1/A_pup) · (2π/λ_s)² · Φ_res(α/λ_s)` for Subaru (`A_pup = 45.0 m²`) at `σ_n0 = 2.0 nm` (`m_R ≈ 1.7`) reveals that **coronagraphic inner-working-angle contrast benefits far more than pupil-averaged RMS**:

| Zenith `z` | Separation `α` | 1λ 700 Scaled (`∥` / `⊥` zenith) | 1λ 700 Wiener (`∥`) | 1λ 700 Pha+Amp (`∥`) | 2λ 600/750 Linear (`∥`) | **2λ 600/750 Wiener (`∥`)** | 2λ 600/750 Pha+Amp (`∥`) | Uncorr. H-Band Scint. |
| :---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
{chr(10).join(contrast_rows_md)}

At `z = 60°`, `2λ Wiener` obliterates the `3–10 λ/D` chromatic butterfly halo by **`38×–312×`**, pushing chromatic phase speckles **`13–20×` below the uncorrectable H-band scintillation floor** (`8.7×10⁻⁶–1.3×10⁻⁵`). Notice also the striking complementarity with pupil-amplitude sensing: `2λ Wiener` beats `1λ Pha+Amp` by **`5.5×–14×` in raw contrast at `3–5 λ/D`** (where scintillation `∝ f²` is weak), while `1λ Pha+Amp` catches up at `15–25 λ/D` without splitting visible photons!

![Split-Step Wave-Optics Subaru Pupil Residuals & H-Band Coronagraphic Chromatic Halo (z = 60°)](fig3_waveoptics_2d_maps_and_butterfly.png)

---

## 4. Engineering Constraints, Robustness & Alternative Baselines

### 4.1 Inter-Channel Pupil Registration Tolerance & Calibration Constraints

A static differential pupil shift `δx_reg` between the `600 nm` and `750 nm` arms shifts **100% of the atmospheric turbulence** (including the `71%` ground layer), and the extrapolator multiplies the resulting differential error by `E = 1.381`:

| Differential Pupil Shift `δx_reg` (on `7.95 m` Primary) | Fraction of `D` | SCExAO DM Pitch (`50×50`) | **Injected WFE (DM25, `z=60°`)** | Injected WFE (Full Band) |
| :---: | :---: | :---: | ---: | ---: |
{chr(10).join(reg_rows_md)}

- **Hard registration spec**: Holding injected calibration WFE below the `5.3 nm` `2λ Wiener` floor at `z = 60°` requires **`δx_reg ≲ 1–2 mm` on sky (`0.013–0.025%` of `D`, or `~0.01` subapertures)**, strongly favoring a **common-path dual-band WFS** (dichroic/dispersive split after a shared pyramid/mask optic) with continuous ground-layer cross-correlation locking.
- **NCPA & spectral-type calibration**: Differential static NCPA between `600` and `750 nm` is likewise amplified by `E = 1.381`. Finite passbands shift `λ_eff` by `5–15 nm` between O/A stars and red M-dwarfs (`4–10%` shift in `E`), requiring a stellar-`T_eff` lookup for `E`.
- **Dry vs. wet dispersion separation**: The `2×2` dry/wet dispersion ratio matrix at `600` & `750 nm` has condition number **`κ = {disp['dry_wet_cond']:.1f}`** (`~725×` noise amplification), making dry/wet separation infeasible in the visible; at dry Maunakea (`< 0.3 nm` wet chromatic residual), this is negligible.
- **`Cn²(h)` model mismatch immunity**: Training `2λ Wiener` on Maunakea's `29%` FA median profile and testing on a `50%` FA-heavy night (`σ_n0 = 2 nm`) incurs only **`+{mm_by_deg[45]['wfe_2w_mism'] - mm_by_deg[45]['wfe_2w_oracle']:.2f} nm`** penalty at `45°` (`{mm_by_deg[45]['wfe_2w_oracle']:.2f} → {mm_by_deg[45]['wfe_2w_mism']:.2f} nm`) and **`+{mm_by_deg[60]['wfe_2w_mism'] - mm_by_deg[60]['wfe_2w_oracle']:.2f} nm`** at `60°` (`{mm_by_deg[60]['wfe_2w_oracle']:.2f} → {mm_by_deg[60]['wfe_2w_mism']:.2f} nm`), versus `+2.1 nm` for `1λ Wiener` (`{mm_by_deg[60]['wfe_1w_oracle']:.2f} → {mm_by_deg[60]['wfe_1w_mism']:.2f} nm`).

### 4.2 Alternative Dual-Wavelength Pairs (`z = 60°`, DM25 In-Band)

| Dual-Wavelength Pair | Leverage `E` | Linear Noise Mult. (RMS) | `σ_n0 = 0` (Lin / W2) [nm] | `σ_n0 = 2 nm` (Lin / W2) [nm] | `σ_n0 = 10 nm` (Lin / W2) [nm] | Architectural Trade-Off |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
{chr(10).join(pair_rows_md)}

![Engineering Trade-Offs: Wavelength Baselines, Registration Tolerance, Robustness & Amplitude Sensing](fig5_engineering_trades_and_baselines.png)

---

## 5. Practical AO Design Recommendations

1. **Zero-Hardware Priority 1 — Closed-Loop Refractivity Scaling**: Dynamically offset the `700 nm` WFS reference by `(1 − N(1650)/N(700)) · W_DM = 0.00951 · W_DM` (updated live for summit `P, T`). Eliminates **`12.8–25.1 nm` RMS** of bulk dispersion error — the #1 in-band chromatic term for `z < 48°` — with zero noise penalty.
2. **Software Priority 2 — 1λ Wiener Phase Shift & Pupil-Amplitude Telemetry**: Applying an elevation-aligned 1λ complex Wiener filter recovers `~17%` WFE (`35.4 → 29.4 nm` at `60°`). Exploiting the summed PyWFS pupil intensity `χ` (`1λ Pha+Amp`) offers a potential `2–3×` further reduction at `10–25 λ/D` without beam-splitting, subject to flat-field stability and weak-scintillation linearity.
3. **Operating Regime for `600 & 750 nm` Extrapolation**: Recommended for bright-star (`m_R ≲ 5–6`) coronagraphy at **`z ≥ 45°`** inside `2–10 λ/D`, strictly implemented with **2D anisotropic Wiener filtering** (never unfiltered pointwise linear subtraction) and a **common-path optical split** maintaining `δx_reg ≲ 1–2 mm`. Not justified for near-zenith (`z ≤ 30°`) or faint-star (`m_R ≳ 7`) operations.
4. **Superior Multi-Wavelength Baselines**: Within silicon visible detectors, widening to **`500 & 850 nm`** drops leverage `E` from `1.38 → 0.38` (`3.7×` smaller registration sensitivity, `2.39×` vs. `3.98×` noise RMS). On two-stage Vis + NIR architectures such as **Subaru AO3k (`1220 nm` J-band) + SCExAO (`750 nm` Vis)** (`ao3k_scexao.bench`), fusing the existing dual-band telemetry yields **`E = 0.272`** — reaching **`2.0 nm` noiseless / `7.0 nm` at `σ_n0 = 2 nm` at `z = 60°`** without splitting visible photons.

---

## Codebase Evolution (Nov 28 – Dec 2026): Production 5-Anchor Multi-λ Fourier Rytov Engine

1. **Production 5-Anchor Multi-λ Rytov Phase + Scintillation Pipeline (`AtmosphericTurbulenceSimul` `0eb76df`, `cacaosim` `8676bdf`)**: The multi-wavelength Fourier Rytov engine (`atmturb_fresnel = 2`, `chrom_lambdas = "0.65,0.75,1.22,1.65,1.85"` μm, streaming 3D `outarraypha` + `outarrayamp`) is now default-ON across all four live `DEFAULT*` simulations ([DEFAULT](../ao3k_scexao_2stage_fourier_rnull_mopt/index.html), [DEFAULT-BRIGHT](../default-bright/index.html), [DEFAULT-SLOW](../default-slow/index.html), [DEFAULT-BRIGHT-SLOW](../default-bright-slow/index.html)), also powering `mlt-windlayers` `wfsmode = 2` scintillation wind profiling.
2. **Confirmation of Section 1.2 `cos(z)` Refraction-Projection Note (`atmturb_chrom.c` HEAD)**: `atmturb_chrom.c` still passes `dr = r_m - r_ref` without multiplying by `cos(z)`, so the Simulator Implementation Note in Section 1.2 remains accurate.

---

## Reproducibility & GitHub Provenance

All Ciddor refractivity tables, spherical Bouguer ray integrals, 2D Fourier/Rytov Wiener sweeps, multi-layer split-step Fresnel Monte-Carlo validations, CSV/JSON artifacts, and diagnostic figures are regenerated deterministically from a single command:

```bash
cd ~/src/cacao-work && source env.sh
"${{PYTHON_BIN}}" ./scripts/build-chromaticity-report.py
./scripts/publish-ao-report.sh --build-only _work/chromaticity_report
```

### Data Artifacts
- [chromaticity_metrics.json](chromaticity_metrics.json) — Complete machine-readable dispersion, Bouguer ray, zenith-scan, wave-optics MC, Wiener noise, coronagraphic contrast, mismatch, and registration manifest
- [chromaticity_zenith_scan.csv](chromaticity_zenith_scan.csv) — Zenith-angle chromatic WFE scan (`0°–75°`, full bandwidth & DM25 in-band)
- [chromaticity_extrap_noise.csv](chromaticity_extrap_noise.csv) — Dual-wavelength `600 & 750 nm` extrapolation vs. WFS noise / `m_R` across zenith angles

### Open-Source GitHub Repositories & Exact Commits

| Repository | Branch | Commit | Role in Simulation Stack |
| :--- | :---: | :---: | :--- |
{chr(10).join(repro_rows)}
"""
    (out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
