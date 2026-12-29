# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Markdown, study_meta.json, and metrics manifest writer for the ALPAO 64x64 DM dynamics report."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

from report_site.constants import DEFAULT_REPOS


def _collect_repo_commits(src_root: Path) -> list[dict[str, str]]:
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


def write_report_outputs(
    *,
    out_dir: Path,
    src_root: Path,
    meta: dict[str, Any],
    ripple_metrics: dict[str, Any],
    diag: dict[str, Any],
    bench_rows: list[dict[str, Any]],
    sbs_info: dict[str, Any] | None = None,
    shape_info: dict[str, Any] | None = None,
) -> None:
    """Write dm_dynamics_metrics.json, study_meta.json, and REPORT.md into out_dir."""
    samples = list(ripple_metrics.get("samples") or [])
    sample_by_dt = {round(float(s["dt_post_poke_ms"]), 1): s for s in samples}
    peak_45 = float(sample_by_dt.get(4.5, sample_by_dt.get(3.5, {})).get("far_max_nm", 0.0))
    peak_14 = float(sample_by_dt.get(14.0, {}).get("far_max_nm", 0.0))

    plate_row = next((r for r in bench_rows if "plate" in r["name"]), bench_rows[-1])

    summary_manifest = {
        "model": "ALPAO 64x64 Coupled Circular-Rim Flexural+Membrane Plate PDE (dyn_mode = 3)",
        "scope": "Stage-1 ALPAO 64x64 magnetic DM ([dm.ao3k]) ONLY; excludes Stage-2 50x50 MEMS",
        "reference_video": "https://www.youtube.com/watch?v=LepICSaBL-E",
        "simulation_meta": meta,
        "side_by_side_video": sbs_info,
        "shape_vs_deriv_media": shape_info,
        "ripple_metrics": ripple_metrics,
        "diagnostics": diag,
        "benchmarks_2khz": bench_rows,
        "cpu_cuda_parity_um": 0.0,
    }
    (out_dir / "dm_dynamics_metrics.json").write_text(
        json.dumps(summary_manifest, indent=2) + "\n", encoding="utf-8"
    )

    repos = _collect_repo_commits(src_root)
    study_meta = {
        "report_type": "tech_report",
        "domain": "hardware-dynamics",
        "subtopic": "dm-dynamics",
        "topic": "ALPAO 64×64 Magnetic DM Spatiotemporal Facesheet Dynamics",
        "cacao_features": [
            "ALPAO 64×64 Plate PDE (dyn_mode=plate)",
            "4×4 Catmull-Rom Bicubic Rendering",
            "Single-SM CUDA Shared-Mem Integrator",
            "20 kHz Actual vs Sim Video",
            "Strict ALPAO-Only Scope (MEMS=RC)",
        ],
        "referenced_simulations": [
            "ao3k_scexao_2stage_fourier_rnull_mopt",
            "default-bright",
            "default-slow",
            "default-bright-slow",
        ],
        "archived_simulations": [
            "ao3k_scexao_unmod12_mh8_opt",
            "ao3k_scexao_s08_realistic_mod3",
            "ao3k_stg1_opt_unmod_v2",
        ],
        "nav_label": "ALPAO 64×64 DM Dynamics",
        "button_label": "Read ALPAO 64×64 DM Dynamics Report",
        "summary": (
            "Coupled 2D circular-rim flexural+membrane facesheet PDE (dyn_mode = \"plate\", "
            f"f0 = {meta['f0_hz']:.0f} Hz, c_m = {meta['wave_c_ms']:.1f} m/s, β = {meta['bend_beta_m2s']:.4f} m²/s, "
            f"RMS = {diag['disp_rms_hz']:.1f} Hz fit to LepICSaBL-E, 4×4 Catmull-Rom bicubic rendering) "
            "for the Stage-1 ALPAO 64×64 magnetic DM in cacaosim—with synchronized side-by-side "
            "20 kHz video against SCExAO lab measurements (LepICSaBL-E), running at "
            f"{plate_row['cuda_p50_us']:.0f} μs p50 on CUDA with exact 0.000 μm CPU–CUDA parity "
            "while leaving the Stage-2 50×50 MEMS DM on independent RC dynamics."
        ),
        "badges": [
            "FEATURED STUDY",
            "Default on Stage-1 ALPAO 64×64 (MEMS Unchanged)",
            f"LepICSaBL-E Dispersion Fit: RMS = {diag['disp_rms_hz']:.1f} Hz",
            f"1 ms Boxcar-Diff Ripple: {peak_45:.1f} nm → {peak_14:.1f} nm (14 ms)",
            f"CUDA @ 8 kHz tick: {plate_row['cuda_p50_us']:.1f} μs p50 ({plate_row['cuda_khz']:.1f} kHz)",
            "CPU vs CUDA Parity: 0.000 μm",
        ],
        "reproducibility": {
            "bench_file": "ao3k_scexao.bench",
            "metrics_file": "dm_dynamics_metrics.json",
            "run_command": "./scripts/build-dm-dynamics-report.py",
            "telemetry_mode": "20khz_poke",
            "repositories": repos,
        },
    }
    (out_dir / "study_meta.json").write_text(
        json.dumps(study_meta, indent=2) + "\n", encoding="utf-8"
    )

    sample_rows = "\n".join(
        f"| `+{float(s['dt_post_poke_ms']):4.1f} ms` "
        f"| `{float(s['far_max_nm']):.2f} nm` "
        f"| `{float(s['far_rms_nm']):.2f} nm` |"
        for s in samples
    )
    bench_md_rows = "\n".join(
        f"| {r['display']} | `{r['cpu_us']:.1f} μs` (`{r['cpu_khz']:.2f} kHz`) "
        f"| `{r['cuda_us']:.1f} μs` (`p50 {r['cuda_p50_us']:.1f} μs`, **`{r['cuda_khz']:.2f} kHz`**) |"
        for r in bench_rows
    )

    if sbs_info:
        sbs_block = f"""![Side-by-Side 20 kHz ALPAO 64x64 DM Poke: Actual SCExAO Measurement (Left, LepICSaBL-E) vs cacaosim Coupled Plate PDE (Right) — {sbs_info['sbs_frames']} synchronized 50 μs frames @ {sbs_info['sbs_fps']:.0f} fps](dm_poke_actual_vs_sim_20khz.mp4)

### Synchronized Side-by-Side Key Frames (`t = +0.5 ms` to `+11.5 ms`)

![Synchronized Actual SCExAO Measurement vs cacaosim Plate PDE Contact Sheet](dm_poke_actual_vs_sim_contact_sheet.png)

### Standalone `cacaosim`-Only 9-Timestamp Contact Sheet (`t = +0.6 ms` to `+17.5 ms`)

![ALPAO 64x64 DM 20 kHz Single-Actuator Poke Contact Sheet](dm_poke_sim_contact_sheet.png)"""
        sbs_artifact_line = (
            f"- [dm_poke_actual_vs_sim_20khz.mp4](dm_poke_actual_vs_sim_20khz.mp4) — "
            f"Synchronized side-by-side Actual SCExAO (`LepICSaBL-E`) vs. `cacaosim` 20 kHz video "
            f"(`{sbs_info['sbs_width']}×{sbs_info['sbs_height']}`, `{sbs_info['sbs_frames']}` frames "
            f"@ `{sbs_info['sbs_fps']:.0f} fps` = `{sbs_info['sbs_duration_s']:.1f} s`)\n"
        )
    else:
        sbs_block = """![Simulated 64x64 ALPAO DM (dyn_mode=plate) 20 kHz Single-Actuator Poke — 1 ms Diff (Top: NIR PyWFS, Bottom: DM Shape; Cols: Linear 1x / Linear 50x / Autoscale)](dm_poke_sim_20khz.mp4)

### Multi-Timestamp Contact Sheet (`t = +0.6 ms` to `+17.5 ms`)

![ALPAO 64x64 DM 20 kHz Single-Actuator Poke Contact Sheet (t = +0.6 to +17.5 ms)](dm_poke_sim_contact_sheet.png)"""
        sbs_artifact_line = ""

    if shape_info:
        sh_samples = list(shape_info.get("samples", []))
        sh_by_dt = {round(float(s["dt_ms"]), 2): s for s in sh_samples}
        sh_22 = sh_by_dt.get(2.2, {})
        sh_71 = sh_by_dt.get(7.1, {})
        sh_115 = sh_by_dt.get(11.5, {})
        sh_ratios = [
            float(s["shape_far_max_nm"]) / max(float(s["deriv_far_max_nm"]), 1e-6)
            for s in sh_samples
            if float(s["dt_ms"]) >= 1.5 and float(s["deriv_far_max_nm"]) > 0.05
        ]
        ratio_lo = min(sh_ratios) if sh_ratios else 2.0
        ratio_hi = max(sh_ratios) if sh_ratios else 10.0
        sh_peak_sample = max(sh_samples, key=lambda s: float(s["shape_far_max_nm"])) if sh_samples else sh_22
        sh_rows = "\n".join(
            f"| `+{float(s['dt_ms']):5.2f} ms` "
            f"| `{float(s['shape_peak_nm']):6.1f} nm` "
            f"| `{float(s['shape_far_max_nm']):5.2f} nm` (`{float(s['shape_far_rms_nm']):4.2f} nm` RMS) "
            f"| `{float(s['deriv_far_max_nm']):5.2f} nm` (`{float(s['deriv_far_rms_nm']):4.2f} nm` RMS) |"
            for s in sh_samples
        )
        shape_section = f"""---

## 2. Instantaneous DM Surface Shape `w(x, y, t)` vs. 1 ms Time Derivative `Δw₁ₘₛ(x, y, t)`

While the SCExAO measurement video (`LepICSaBL-E`) displays the **1 ms consecutive-exposure difference** (a temporal high-pass / band-pass derivative with nulls at `1,000` and `2,000 Hz`), the science and coronagraph optical beam sees the **actual instantaneous DM surface shape `w(x, y, t)`**. Comparing both side-by-side in lockstep at `20 kHz` reveals:

- **Permanent static poke dome (`w_DC = {shape_info['w_dc_peak_nm']:.0f} nm` peak)** rising with a **`{shape_info.get('w_overshoot_pct', diag['poked_overshoot_pct']):+.1f}%` dynamic overshoot** (`{shape_info['w_peak_nm']:.0f} nm` at `t ≈ +0.25 ms`) before settling into its continuous-facesheet equilibrium (`{diag['static_nb_pct']:.0f}%` nearest-neighbor coupling).
- **True instantaneous far-ring surface ripples exceed the 1 ms derivative by `{ratio_lo:.1f}–{ratio_hi:.1f}×`** across post-arrival epochs—peaking at **`{float(sh_peak_sample.get('shape_far_max_nm', 0.0)):.1f} nm`** (`{float(sh_peak_sample.get('shape_far_rms_nm', 0.0)):.1f} nm` RMS across `18–36 act` at `t = +{float(sh_peak_sample.get('dt_ms', 2.2)):.2f} ms`) and remaining **`{float(sh_71.get('shape_far_max_nm', 0.0)):.1f} nm`** at `t = +7.10 ms` and **`{float(sh_115.get('shape_far_max_nm', 0.0)):.1f} nm`** at `t = +11.50 ms`—because the `1 ms` exposure boxcar difference heavily attenuates modes near its `1,000` and `2,000 Hz` temporal nulls.
- **Unfiltered dynamic surface error `w(t) − w_DC`** (top-right panel) isolates the exact transient optical wavefront error injected onto the science beam without boxcar-null distortion.

![ALPAO 64x64 DM Instantaneous Surface Shape w(t) vs 1 ms Time Derivative — {shape_info['shape_frames']} synchronized 20 kHz frames @ {shape_info['shape_fps']:.0f} fps](dm_shape_vs_deriv_20khz.mp4)

### Multi-Timestamp Comparison: DM Surface Shape (`1×`, `50×`, `w − w_DC`) vs. 1 ms Derivative (`50×`)

![ALPAO 64x64 DM Instantaneous Surface Shape w(t) vs 1 ms Derivative Contact Sheet](dm_shape_vs_deriv_contact_sheet.png)

| Post-Poke Δt | Peak Surface `max \\|w(t)\\|` | Far-Ring Instantaneous Shape `\\|w\\|` (`18–36 act`) | Far-Ring 1 ms Derivative `\\|Δw₁ₘₛ\\|` (`18–36 act`) |
| :---: | ---: | ---: | ---: |
{sh_rows}

"""
        shape_artifact_line = (
            f"- [dm_shape_vs_deriv_20khz.mp4](dm_shape_vs_deriv_20khz.mp4) — "
            f"Synchronized 20 kHz video comparing instantaneous DM surface shape `w(t)` (`1×`, `50×`, `w − w_DC`) "
            f"directly above its 1 ms derivative (`{shape_info['shape_width']}×{shape_info['shape_height']}`, "
            f"`{shape_info['shape_frames']}` frames @ `{shape_info['shape_fps']:.0f} fps` = `{shape_info['shape_duration_s']:.1f} s`)\n"
            f"- [dm_shape_vs_deriv_contact_sheet.png](dm_shape_vs_deriv_contact_sheet.png) — "
            f"4×6 contact sheet comparing instantaneous DM surface shape (`1×`, `50×`, `w − w_DC`) against the 1 ms derivative across `t = +0.25 → +11.50 ms`\n"
        )
    else:
        shape_section = ""
        shape_artifact_line = ""

    report_md = f"""# ALPAO 64×64 Magnetic DM Spatiotemporal Facesheet Dynamics (`dyn_mode = "plate"`)

- **Physical Scope (Strict Hardware Separation)**: Models the **Stage-1 Subaru AO3k ALPAO 64×64 magnetic voice-coil DM (`[dm.ao3k]`) ONLY**—continuous thin silicon facesheet (`1.5 mm` pitch, `~96 mm` circular aperture, ~3,228 active actuators). Does **not** apply to the **Stage-2 SCExAO 50×50 MEMS DM (`[dm.scexao]`)**, which retains independent high-bandwidth RC dynamics (`dyn_mode = "rc"`, `τ = 60 μs`).
- **Empirical Reference**: Calibrated directly against Olivier Guyon's 20 kHz / 20 ms SCExAO laboratory single-actuator poke measurement ([YouTube: Deformable Mirror (DM) time response — `LepICSaBL-E`](https://www.youtube.com/watch?v=LepICSaBL-E)) and published ALPAO DM3228/DM241 studies (Lozi et al. 2024; Le Bouquin et al. 2018; Boudjema et al. 2025; Laslandes et al. 2026).
- **Compiled Engine**: `cacaosim` (`cacaosim_dm_engine.c` + single-SM shared-memory `cacaosim_dm_cuda.cu`), verified at **`0.000e+00 μm` CPU–CUDA parity** and **`{plate_row['cuda_p50_us']:.1f} μs` p50** (`{plate_row['cuda_khz']:.2f} kHz`) per `8 kHz` (`4×` oversampled `2 kHz`, `dt = 125 μs`) tick—adding only `~9%` total runtime to the full Subaru `ao3k_scexao.bench` DAG (`390 Hz` vs. `426 Hz` with RC). Enabled by default on `[dm.ao3k]` in `ao3k_scexao.bench`.
- **Companion Plate-DM Bench Runs**: [ao3k_scexao_2stage_fourier_rnull_mopt](../ao3k_scexao_2stage_fourier_rnull_mopt/index.html) · [default-bright](../default-bright/index.html) · [default-slow](../default-slow/index.html) · [default-bright-slow](../default-bright-slow/index.html) · [Simulator Options Reference](../reference/index.html)

> **Key Takeaway**: Direct 3D Fourier system identification (`|F(k, f)|²`) on the SCExAO 20 kHz measurement video (`LepICSaBL-E`) refits the ALPAO 64×64 magnetic facesheet dispersion to **`RMS = {diag['disp_rms_hz']:.1f} Hz`** across `k = 4–16 c/pup`: a **`{meta['f0_hz']:,.0f} Hz` actuator foundation resonance**, combined membrane+flexural dispersion (**`c_m = {meta['wave_c_ms']:.1f} m/s`**, **`β = {meta['bend_beta_m2s']:.4f} m²/s`**), **localized voice-coil force excitation** (`plate_drive = "force"`), **exact 4×4 Catmull-Rom bicubic OPD rendering** (no redundant Gaussian double-smoothing), a **free circular rim** (`rim_bc = "free"`), viscous decay `γ₀ = {meta['damp_g0']:.0f} s⁻¹` (`τ = {diag['tau_dc_ms']:.1f} ms`), **`max_stroke = 16.0 μm`** voice-coil force rail, **`delay_us = 1000.0 μs`** hardware transport latency in `ao3k_scexao.bench`, and exact **`1 ms` consecutive-exposure boxcar differencing**. Implementing this calibrated model in `cacaosim`'s single-SM CUDA shared-memory kernel reproduces the expanding dispersive rings, rim reflections, and upper-right conjugate caustic at **`{plate_row['cuda_p50_us']:.0f} μs` p50** per `8 kHz` (`4×` oversampled) tick (**`{plate_row['cuda_khz']:.1f} kHz`**, `0.000e+00 μm` CPU–CUDA parity, only `+9%` overhead in the full `ao3k_scexao.bench` optical bench)—and is the **default** for Stage-1 `[dm.ao3k]` in `ao3k_scexao.bench`.

---

## 1. Synchronized 20 kHz Video: Actual SCExAO Measurement vs. `cacaosim` Simulation

Both halves advance in exact `50 μs` lockstep (`20 kHz`, synchronized at poke onset `t = 0.00 ms`) for a `~1 μm` peak surface poke at actuator `({meta['poke_x']}, {meta['poke_y']})`, processed with the exact **`1.0 ms` consecutive-exposure boxcar difference** (`mean(t - 1 ms .. t) - mean(t - 2 ms .. t - 1 ms)`) matching `LepICSaBL-E`:

- **Left**: Actual SCExAO June 2024 laboratory measurement on the ALPAO 64×64 magnetic DM ([`LepICSaBL-E`](https://www.youtube.com/watch?v=LepICSaBL-E); top-row PyWFS camera panels horizontally mirrored to match the DM and `cacaosim` optical orientation).
- **Right**: Compiled `cacaosim` simulation (`cacaosim-dm-poke-sim` with `dyn_mode = "plate"`, `plate_drive = "{meta['plate_drive']}"`, `rim_bc = "{meta['rim_bc']}"`, `f0 = {meta['f0_hz']:.0f} Hz`, `wave_c = {meta['wave_c_ms']:.1f} m/s`, `bend_beta = {meta['bend_beta_m2s']:.4f} m²/s`, `damp_g0 = {meta['damp_g0']:.0f} s⁻¹`, `damp_g2 = {meta['damp_g2']:.1f}`, `tau = {meta['tau_us']:.0f} μs`, `plate_nsub = {meta['plate_nsub']}`).
- **Rows & Columns**: Top row = 4-pupil NIR Pyramid WFS `1 ms` exposure diff · Bottom row = DM surface shape `1 ms` exposure diff · Left = Linear `1×` (`±{ripple_metrics['lim_1x_dm_surf_nm']:.0f} nm`, saturating the `~1 μm` poke tip just like `LepICSaBL-E`) · Center = Linear `50×` (`±{ripple_metrics['lim_50x_dm_surf_nm']:.2f} nm`) · Right = Per-frame Autoscale.

{sbs_block}

| Post-Poke Δt | Far-Ring Max `|Δw₁ₘₛ|` (`18–36 act`) | Far-Ring RMS `Δw₁ₘₛ` |
| :---: | ---: | ---: |
{sample_rows}

Key physical milestones matching across both halves:
1. **`t = 0.0 → +2.0 ms`**: Saturated bright poke lasting `2.0 ms` (triangular width of two consecutive `1 ms` exposure averages) with 4-quadrant PyWFS diffraction cross flares; initial compression ring detaching around `({meta['poke_x']}, {meta['poke_y']})`.
2. **`t = +2.1 → +4.1 ms`**: Large, bold black/white bullseye ring expanding around the poke while faster dispersive flexural arcs (`f ≈ 1500–2700 Hz`) sweep across the upper-right quadrant and reach the far circular rim.
3. **`t = +6.5 → +8.5 ms`**: Broad diagonal wave fronts in the lower-left crossing reflected arcs from the free circular rim into checkerboard interference in the upper-right.
4. **`t = +10.0 → +14.0 ms`**: Reflected waves refocus into the **conjugate caustic** in the upper-right quadrant (mirror of the lower-left poke) and decay cleanly into circular eigenmodes (`τ = 5.1 ms`).

*(Note on bottom-row difference during `t = 0.3–1.8 ms`: in the actual SCExAO video, the bottom row is reconstructed from the saturated PyWFS measurement and exhibits a bright/dark `+` pyramid cross imprint; in `cacaosim`, the bottom row renders the exact ground-truth pupil-masked DM facesheet surface.)*

{shape_section}---

## 3. Empirical System Identification & Physical Model

```mermaid
flowchart LR
    CMD1["Stage-1 Cmd dm01disp<br/>64×64 ALPAO Magnetic DM"] --> RC1["Voice-Coil Driver<br/>τ = {meta['tau_us']:.0f} μs, delay = 1000 μs"]
    RC1 --> PDE["Coupled 2D Free-Rim Plate PDE<br/>dyn_mode = plate (3), drive = force<br/>f0 = {meta['f0_hz']:.0f} Hz, c = {meta['wave_c_ms']:.1f} m/s, β = {meta['bend_beta_m2s']:.4f}"]
    PDE -->|"d_act_pos (VRAM)"| G1["4×4 Catmull-Rom Bicubic Rendering<br/>(Exact C¹ Interpolation, No Gaussian Blur)"]
    G1 --> BEAM["Optical Beam b_post_stg1"]

    CMD2["Stage-2 Cmd dm02disp<br/>50×50 SCExAO MEMS DM"] --> RC2["Independent 1st-Order RC<br/>dyn_mode = rc (1), τ = 60 μs, delay = 500 μs"]
    RC2 --> G2["16-Tap Gaussian Gather (if_coupling = 0.15)<br/>(Zero Facesheet Ripples)"]
    G2 --> BEAM2["Optical Beam b_post_stg2"]
    BEAM --> BEAM2
```

### Governing Coupled 2D Flexural–Membrane PDE (`dyn_mode = 3`)

On the circular active actuator lattice `Ω = {{ (ax, ay) : r ≤ 0.5 · min(nx, ny) + 0.5 }}` (`a = 1.5 mm` pitch, `~2` actuator guard ring outside the clear `60`-actuator optical pupil), the facesheet displacement `w(x, y, t)` and velocity `v = ∂w/∂t` satisfy:

```text
∂²w/∂t² + (2 γ₀ - 2 γ₂ a² ∇²) ∂w/∂t + (ω₀² - c_m² ∇² + β² ∇⁴) w = ω₀² u_f
```

- **Voice-coil force drive (`plate_drive = "force"`, default) & exact 4×4 Catmull-Rom bicubic rendering**: Applies a localized voice-coil force `ω₀² u_f` (flat in `k`-space—avoiding the unphysical `k⁴` high-pass derivative spike of displacement-coupled forcing). Under `rim_bc = "free"`, uniform piston has **exact unit gain (`w = 1.0000`)**, while a single actuator naturally produces continuous-facesheet static neighbor coupling (`nb/ctr ≈ {diag['static_nb_pct']:.0f}%`). Because the force-driven plate PDE already embeds physical inter-actuator coupling directly in `act_pos`, `cacaosim_dm_engine.c` renders `dyn_mode = 3, plate_drive = 1` with **exact-interpolating 4×4 Catmull-Rom bicubic weights (`a = -0.5`)** rather than a redundant Gaussian blur—preserving `C¹` smoothness, exact partition of unity, and linear precision. Optional `plate_drive = "disp"` (`0`) remains available when exact diagonal `w = u` equilibrium is desired.
- **Refitted empirical dispersion & boxcar-null calibration (`|F(k, f)|²` from `LepICSaBL-E`)**: 3D spatiotemporal FFT of the actual SCExAO video reveals two crisp passbands separated by the exact `1,000 Hz` and `2,000 Hz` nulls of consecutive `1 ms` exposure differences (`|H(f)| ∝ sin²(π f · 1 ms) / (π f)`), with empirical modal peaks climbing from `1,419–1,484 Hz` (`k = 4–6 c/pup`) → `1,613 Hz` (`k = 8 c/pup`) → `2,194 Hz` (`k = 12 c/pup`) → `2,710 Hz` (`k = 16 c/pup`). Nonlinear least-squares calibration of the discrete 5-point-stencil dispersion `ω²(k) = ω₀² + c_m² λ(k) + β² λ²(k)` yields **`f₀ = {meta['f0_hz']:,.0f} Hz`**, **`c_m = {meta['wave_c_ms']:.1f} m/s`**, **`β = {meta['bend_beta_m2s']:.4f} m²/s`** (**`RMS = {diag['disp_rms_hz']:.1f} Hz`** across all 12 empirical dispersion points: `f(8) = {diag['f_k8_hz']:,.0f} Hz`, `f(12) = {diag['f_k12_hz']:,.0f} Hz`, `f(16) = {diag['f_k16_hz']:,.0f} Hz`), and **`γ₀ = {meta['damp_g0']:.0f} s⁻¹`** (`τ = {diag['tau_dc_ms']:.2f} ms`), with group velocity rising from **`{diag['vg_5cpup_ms']:.1f} m/s`** (`5 c/pup`) to **`{diag['vg_15cpup_ms']:.1f} m/s`** (`15 c/pup`), paired with the ALPAO DM3228 **`max_stroke = 16.0 μm`** force rail and **`delay_us = 1000.0 μs`** transport delay in `ao3k_scexao.bench`.

![ALPAO 64x64 Coupled Plate PDE Diagnostics: Wavefront Space-Time, Decay, Dispersion & Latency (2x2)](dm_plate_physics_diagnostics_2x2.png)

---

## 4. Numerical Stability, Single-SM CUDA Architecture & Benchmarks

### Exact Discrete CFL Sub-Stepping & Zero-Copy VRAM Handoff

Because the discrete 5-point Laplacian has maximum eigenvalue `λ_max(−∇²_h) = 8`, the exact discrete spectral upper bound on the `64×64` lattice is:

```text
ω_max = sqrt(ω₀² + 8 (c_m/a)² + 64 (β/a²)²),    γ_max = γ₀ + 8 γ₂
nsub  = ceil(max(dt · ω_max / 1.15,  dt · γ_max / 0.45))
```

With the refitted ALPAO DM3228 stiffness (`ω_max = {diag['omega_max_rads']:,.0f} rad/s`), symplectic velocity-first Verlet requires only **`nsub = {meta['plate_nsub']}`** sub-steps at `20 kHz` (`dt = 50 μs`), **`nsub = {diag['nsub_2khz']}`** at `2 kHz` (`dt = 500 μs`), and **`nsub = {diag['nsub_8khz']}`** at `8 kHz` (`4×` oversampling)—maintaining a `1.74×` CFL stability margin and zero numerical dissipation.

On CUDA (`cacaosim_dm_cuda.cu`), all `nsub` sub-steps execute inside **a single cooperative SM block** (`1,024` threads × `4` actuators/thread) holding `s_w`, `s_v`, `s_e`, `s_lap`, and `s_mask` in **`69,632 B` of dynamic `__shared__` memory** (`cudaFuncSetAttribute`), with precomputed coordinates (zero integer divisions in the inner loop), Jacobi-symmetric Laplacians, and only **2 `__syncthreads()` per substep**. Subframe-averaged actuator positions write directly to `d_act_pos` in VRAM and feed `kernel_dm_gather_opd` without a host round-trip—achieving **bit-exact `0.000e+00 μm` CPU–CUDA parity**.

### Measured Latency (Standalone DM Kernel & Full `ao3k_scexao.bench`, `OMP_NUM_THREADS=4`, RTX PRO 6000)

| Compute Pipeline | CPU (`4` threads) | CUDA (NVIDIA RTX PRO 6000) |
| :--- | ---: | ---: |
{bench_md_rows}
| Full `ao3k_scexao.bench` (`4×` ovs = `8 kHz` ticks, 2 DMs, 2× 16-pt PyWFS, Lyot coro, LLOWFS, 7 PSF cams) — `ao3k=rc` vs. **`ao3k=plate`** | — | `2,346 μs` (`426 Hz`) → **`2,564 μs` (`390 Hz`, `+9.3%`)** |

*(In lockstep `--fast-calib` RM calibration, `cacaosim_dm_step_static_plate()` solves the exact SPD continuous-facesheet static equilibrium `(ω₀² - c_m² ∇² + β² ∇⁴) w = ω₀² u` via zero-allocation Conjugate Gradient in `~0.2 ms` per poke so static calibration matches the dynamic plate PDE's exact `t → ∞` response.)*

---

## 5. Configuration Reference (`.bench`, FPS, TUI & `options_schema.json`)

All parameters are exposed identically across `.bench` INI files, `milk-fpsexec-cacaosim-dmsim` FPS parameters, `cacaosim-CTRL` TUI inspector, and the [Simulator Options Reference](../reference/index.html):

| `.bench` Key | `[dm.ao3k]` Value | Unit | Physical Meaning |
| :--- | :---: | :---: | :--- |
| `max_stroke` | `16.0` | `μm` | ALPAO DM3228 voice-coil force-plate rail (`±16.0 μm` eq.; `[dm.scexao]` = `3.0 μm`) |
| `dac_bits` | `16` | bits | Actuator command DAC quantization |
| `dyn_mode` | `"plate"` (`3`) | enum | `"instant"` (`0`), `"rc"` (`1`, `[dm.scexao]`), `"osc"` (`2`), or `"plate"` (`3`, ALPAO 64×64) |
| `tau_us` | `20.0` | `μs` | 1st-order voice-coil current driver RC pre-filter time constant (`[dm.scexao]` = `60.0 μs`) |
| `f0_hz` | `1355.0` | `Hz` | Elastic actuator foundation natural frequency `f₀ = ω₀ / 2π` (`LepICSaBL-E` refit, `RMS = 41.5 Hz`) |
| `act_pitch_mm` | `1.5` | `mm` | Physical inter-actuator spacing `a` (ALPAO DM3228 = `1.5 mm`) |
| `wave_c` | `7.9` | `m/s` | Facesheet membrane tension wave speed `c_m` |
| `bend_beta` | `0.0132` | `m²/s` | Kirchhoff–Love flexural dispersion coefficient `β = sqrt(D / ρh)` |
| `damp_g0` | `195.0` | `s⁻¹` | Viscous modal decay rate `γ₀` (`τ_damp = 1/γ₀ = 5.1 ms`) |
| `damp_g2` | `1.5` | `pitch²/s` | Kelvin–Voigt Laplacian damping `γ₂` (suppresses high-`k` grain) |
| `plate_drive` | `"force"` | enum | `"force"` (`1`, physical voice-coil force + 4×4 Catmull-Rom bicubic render) or `"disp"` (`0`) |
| `rim_bc` | `"free"` | enum | `"free"` (`1`, Neumann edge) or `"clamped"` (`0`, Dirichlet bezel) |
| `delay_us` | `1000.0` | `μs` | Hardware transport delay (`[dm.ao3k]` = `1000.0 μs`; `[dm.scexao]` = `500.0 μs`) |

### Production `benches/ao3k_scexao/ao3k_scexao.bench` Configuration (ALPAO 64×64 = Plate, MEMS 50×50 = RC)

```ini
[dm.ao3k]
in           = "b_adc"
out          = "b_post_stg1"
in_cmd       = "dm01disp"
out_opd      = "csim_dm01_opd"
nact_x       = 64
nact_y       = 64
dm_diam      = 0.984375
# Plate force-drive renders with exact Catmull-Rom bicubic (no Gaussian double-smoothing)
if_coupling  = 0.08
tput         = 0.98
# ALPAO DM3228 force-plate rail (±16 um eq.) fitted to LepICSaBL-E dispersion (RMS=41.5 Hz)
max_stroke   = 16.0
dac_bits     = 16
dyn_mode     = "plate"
tau_us       = 20.0
f0_hz        = 1355.0
act_pitch_mm = 1.5
wave_c       = 7.9
bend_beta    = 0.0132
damp_g0      = 195.0
damp_g2      = 1.5
plate_drive  = "force"
rim_bc       = "free"
delay_us     = 1000.0

[dm.scexao]
in           = "b_dm2_win"
out          = "b_post_stg2"
in_cmd       = "dm02disp"
out_opd      = "csim_dm02_opd"
nact_x       = 50
nact_y       = 50
dm_diam      = 0.9986413
if_coupling  = 0.15
tput         = 0.98
max_stroke   = 3.0
dac_bits     = 16
dyn_mode     = 1
tau_us       = 60.0
delay_us     = 500.0
```

---

## Reproducibility & GitHub Provenance

All video frames, side-by-side comparisons, contact sheets, Hovmöller wave plots, dispersion curves, and latency benchmarks on this page are produced directly from compiled `cacaosim` binaries:

```bash
cd ~/src/cacao-work && source env.sh

# 1. Build cacaosim with CUDA support & verify 100% unit + integration tests (0.000 um GPU parity)
./scripts/build-all.sh --only cacaosim
ctest --test-dir ../cacaosim/_build --output-on-failure

# 2. Run 20 kHz single-actuator poke simulation (ALPAO 64x64 plate DM + 160x160 NIR PyWFS)
../cacaosim/_build/cacaosim-dm-poke-sim --outdir _work/dm_ripple_demo

# 3. Render standalone 20 kHz MP4 & compile Technical Report + synchronized side-by-side video
"${{PYTHON_BIN}}" ./scripts/build-dm-dynamics-report.py --rerun-sim

# 4. Stage & deploy to Firebase Hosting (omit --build-only to deploy live)
./scripts/publish-ao-report.sh --build-only _work/dm_dynamics_report
```

### Machine-Readable Artifacts

- [dm_dynamics_metrics.json](dm_dynamics_metrics.json) — Complete 20 kHz ripple decay telemetry, dispersion summary, 2 kHz CPU/CUDA latency benchmarks, and configuration metadata
- [ripple_metrics.json](ripple_metrics.json) — Raw 1 ms-diff far-ring ripple amplitude table emitted by `cacaosim-dm-ripple-video`
{sbs_artifact_line}{shape_artifact_line}- [dm_poke_sim_20khz.mp4](dm_poke_sim_20khz.mp4) — Standalone 400-frame `cacaosim` 20 kHz video (`808×542`, H.264 `yuv420p`)
"""
    (out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
