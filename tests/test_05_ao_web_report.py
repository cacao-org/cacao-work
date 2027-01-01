# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify pure-stdlib AO Markdown-to-HTML web report builder and staging script."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
    b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _create_synthetic_report(report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    for png_name in (
        "cacaosim_gui_schematic.png",
        "cacaosim_gui_builder.png",
        "cacaosim_gui_tables.png",
        "cacaosim_gui_status.png",
        "chromatic_passbands_2x1.png",
        "psf_comparison_2x3.png",
        "wf_strehl_timeseries_4x1.png",
        "psf_inst_vis_5x3.png",
        "dm_samples_5x4.png",
        "wfs_samples_5x4.png",
        "wfs_psf_short_evolution_poster.png",
        "compute_timeline_4x1.png",
        "extra_wf_samples_5x3.png",
    ):
        (report_dir / png_name).write_bytes(TINY_PNG)
    (report_dir / "wfs_psf_short_evolution.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (report_dir / "wfs_psf_short_evolution_meta.json").write_text(
        '{"video_file": "wfs_psf_short_evolution.mp4"}\n', encoding="utf-8"
    )
    (report_dir / "ao3k_scexao.bench").write_text(
        '[bench]\nname = "subaru_ao3k_scexao"\n', encoding="utf-8"
    )
    (report_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {
                    "seeing_arcsec_500nm": 0.60,
                    "internal_bench_hz": 8000.0,
                    "internal_dt_us": 125.0,
                    "physical_time_s": 10.0,
                },
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.828}},
                    "nir": {"final": {"strehl_peak": 0.953}},
                },
                "wavefront_metrics": {
                    "locations": {"final": {"quad_total_rms_nm": 50.1}}
                },
                "reproducibility": {
                    "bench_file": "ao3k_scexao.bench",
                    "metrics_file": "ao3k_scexao_metrics.json",
                    "run_command": "./scripts/run-ao3k-scexao.sh --save-telemetry speckle",
                    "repositories": [
                        {
                            "name": "cacao-work",
                            "url": "https://github.com/cacao-org/cacao-work",
                            "branch": "main",
                            "commit": "1111111222222233333334444444555555566666",
                            "short_commit": "1111111",
                            "role": "Integration workspace & web report builder",
                        },
                        {
                            "name": "milk",
                            "url": "https://github.com/milk-org/milk",
                            "branch": "feat/bash-engine",
                            "commit": "abcdef0123456789abcdef0123456789abcdef01",
                            "short_commit": "abcdef0",
                            "role": "Core FPS shared-memory engine",
                        },
                    ],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (report_dir / "metrics.json").write_text('{"strehl": 0.36}\n', encoding="utf-8")
    (report_dir / "wf_timeseries.csv").write_text(
        "frame,t_phys_s,rms_raw_nm,rms_stg1_nm,rms_final_nm\n1,0.0005,900.0,300.0,150.0\n",
        encoding="utf-8",
    )
    (report_dir / "strehl_timeseries.csv").write_text(
        "exposure,frame,t_phys_s,vis_final_inst,vis_final_long\n1,20,0.0100,0.35,0.35\n",
        encoding="utf-8",
    )
    (report_dir / "cube.fits").write_bytes(b"SIMPLE  =                    T")

    report_md = "\n".join(
        [
            "# Synthetic AO Simulation Report",
            "",
            "- **Seeing**: `0.60\"` at 0.50 um | **Star**: mV=6.0, mH=6.0",
            "- **Internal Optical-Bench Clock**: **`8.0 kHz` (`dt = 0.125 ms = 125 us`), "
            "i.e., `4` sub-samples per `0.50 ms` (`2.0 kHz`) outer tick**",
            "- Code ref: `csim_htsim` and `b_post_stg1` stay literal",
            "",
            "> Companion report: [COMPUTE_REPORT.md](COMPUTE_REPORT.md)",
            "",
            "## Optical Bench & Hardware Configuration (`cacaosim-CTRL`)",
            "",
            "- **Declarative Bench**: [ao3k_scexao.bench](ao3k_scexao.bench)",
            "- **Views**: [Hardware Simulator GUI (`cacaosim-CTRL`)]"
            "(#hardware-simulator-gui-cacaosim-ctrl)",
            "",
            "![cacaosim-CTRL 2D Optical Bench Schematic](cacaosim_gui_schematic.png)",
            "",
            "### Internal Multi-Rate Timing & Sub-Stepping (`8.0 kHz` / `125 us`)",
            "",
            "> **Internal Timing Architecture**: `8.0 kHz` (`dt = 0.125 ms = 125 us`), "
            "`4` sub-samples per `0.50 ms` (`2.0 kHz`) outer tick.",
            "",
            "## Polychromatic Passbands, Sub-Band Sampling & Flux Scaling",
            "",
            "| Sensor | Bandpass [um] | Slices `N` |",
            "| :--- | :---: | ---: |",
            "| `wfs_nir` | 1.098-1.342 (`20%`) | 2 |",
            "",
            "![Optical Bench 32-Bin Spectra](chromatic_passbands_2x1.png)",
            "",
            "## Long-Exposure PSF Summary",
            "",
            "| Band | Strehl | Mode |",
            "| :--- | ---: | :---: |",
            "| Vis | 36.1% | `aol2_imWFS2` |",
            "",
            "```mermaid",
            "flowchart LR",
            "    ATM --> DM1",
            "```",
            "",
            "## Figures",
            "",
            "### Hardware Simulator GUI (cacaosim-CTRL)",
            "",
            "- ![cacaosim-CTRL Builder](cacaosim_gui_builder.png)",
            "- ![cacaosim-CTRL Tables](cacaosim_gui_tables.png)",
            "- ![cacaosim-CTRL Status](cacaosim_gui_status.png)",
            "",
            "### Time-Series & Sampled Instant Snapshots",
            "",
            "- ![PSF Comparison](psf_comparison_2x3.png)",
            "- ![Wavefront Error & Strehl Time Series](wf_strehl_timeseries_4x1.png)",
            "- ![Instantaneous Visible PSFs](psf_inst_vis_5x3.png)",
            "- ![Instantaneous DM Samples](dm_samples_5x4.png)",
            "- ![Instantaneous WFS Samples](wfs_samples_5x4.png)",
            "",
            "![Short-Timescale WFS & PSF Evolution](wfs_psf_short_evolution.mp4)",
            "",
            "- [metrics.json](metrics.json)",
            "- [wf_timeseries.csv](wf_timeseries.csv)",
            "- [strehl_timeseries.csv](strehl_timeseries.csv)",
            "- [cube.fits](cube.fits)",
            "- [rm_dir](../ao3k_scexao_rm)",
            "",
            "## Reproducibility & GitHub Provenance",
            "",
            "- [cacao-work](https://github.com/cacao-org/cacao-work) "
            "([`1111111`](https://github.com/cacao-org/cacao-work/commit/"
            "1111111222222233333334444444555555566666))",
        ]
    )
    compute_md = "\n".join(
        [
            "# Compute Performance Report",
            "",
            "> Optical report: [REPORT.md](REPORT.md)",
            "",
            "![Compute Timeline](compute_timeline_4x1.png)",
        ]
    )
    (report_dir / "REPORT.md").write_text(report_md + "\n", encoding="utf-8")
    (report_dir / "COMPUTE_REPORT.md").write_text(compute_md + "\n", encoding="utf-8")


def test_build_ao_web_report_markdown_and_staging(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify GFM tables, inline tokens, companion links, extra PNGs, and FITS filter."""
    report_dir = tmp_path / "demo_run"
    site_dir = tmp_path / "web_site"
    _create_synthetic_report(report_dir)

    script = repo_root / "scripts" / "build-ao-web-report.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(report_dir),
            "--site-dir",
            str(site_dir),
            "--slug",
            "demo_run",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout

    slug_out = site_dir / "public" / "demo_run"
    index_html = (slug_out / "index.html").read_text(encoding="utf-8")
    config_html = (slug_out / "config.html").read_text(encoding="utf-8")
    optical_html = (slug_out / "optical.html").read_text(encoding="utf-8")
    runtime_html = (slug_out / "runtime.html").read_text(encoding="utf-8")
    compute_html = (slug_out / "compute_report.html").read_text(encoding="utf-8")
    how_html = (slug_out / "how_to_run.html").read_text(encoding="utf-8")

    # All 5 simulation views exist cleanly.
    assert runtime_html == compute_html
    for sub in ("config.html", "optical.html", "runtime.html", "how_to_run.html"):
        assert f'href="{sub}"' in index_html

    # Preamble bullet list stays on index.html; GFM tables & optical tokens on optical/config.
    assert "<ul>" in index_html
    assert "<strong>Seeing</strong>:" in index_html
    assert "<strong>Internal Optical-Bench Clock</strong>:" in index_html
    assert "<code>8.0 kHz</code>" in index_html
    assert "<code>dt = 0.125 ms = 125 us</code>" in index_html
    assert "<code>csim_htsim</code>" in index_html
    assert "<code>b_post_stg1</code>" in index_html
    assert 'style="text-align: left;"' in optical_html
    assert 'style="text-align: right;"' in optical_html
    assert 'style="text-align: center;"' in optical_html
    assert "<code>aol2_imWFS2</code>" in optical_html

    # Configuration sub-page has GUI screenshots (tabbed, no duplicate), passbands, & .bench.
    assert 'src="cacaosim_gui_schematic.png"' in config_html
    assert config_html.count("cacaosim_gui_builder.png") == 2
    assert 'src="cacaosim_gui_builder.png"' in config_html
    assert 'src="cacaosim_gui_tables.png"' in config_html
    assert 'src="cacaosim_gui_status.png"' in config_html
    assert 'src="chromatic_passbands_2x1.png"' in config_html
    assert "<code>wfs_nir</code>" in config_html
    assert 'id="hardware-simulator-gui-cacaosim-ctrl"' in config_html
    assert 'href="#hardware-simulator-gui-cacaosim-ctrl"' in config_html
    assert 'href="ao3k_scexao.bench"' in config_html
    assert 'id="bench-card-grid"' in config_html
    assert "subaru_ao3k_scexao" in config_html
    assert (slug_out / "ao3k_scexao.bench").is_file()

    # Optical Performance sub-page has interactive explorer, optical figures, video, & Mermaid.
    assert 'id="optical-explorer-data"' in optical_html
    assert 'src="psf_comparison_2x3.png"' in optical_html
    assert 'src="wf_strehl_timeseries_4x1.png"' in optical_html
    assert 'src="psf_inst_vis_5x3.png"' in optical_html
    assert 'src="dm_samples_5x4.png"' in optical_html
    assert 'src="wfs_samples_5x4.png"' in optical_html
    assert "<em>" not in optical_html
    assert '<div class="figure-stack">' in optical_html
    assert "<li><img" not in optical_html
    assert '<pre class="mermaid">' in optical_html
    assert "mermaid.esm.min.mjs" in optical_html
    assert "mermaid.esm.min.mjs" not in compute_html

    # Bidirectional report link rewriting maps REPORT.md -> optical.html & COMPUTE -> runtime.html.
    assert 'href="runtime.html"' in index_html
    assert 'href="optical.html"' in compute_html

    # Extra optical PNG appears on optical.html; GUI, compute, & video poster NOT duplicated.
    assert 'src="extra_wf_samples_5x3.png"' in optical_html
    assert "Additional Diagnostic Figures" in optical_html
    assert 'src="compute_timeline_4x1.png"' in compute_html
    assert 'src="compute_timeline_4x1.png"' not in optical_html
    assert 'src="cacaosim_gui_builder.png"' not in optical_html
    assert '<video id="vs-video" controls loop autoplay muted playsinline' in optical_html
    assert optical_html.count("<video ") == 1
    assert 'poster="wfs_psf_short_evolution_poster.png"' in optical_html
    assert 'src="wfs_psf_short_evolution.mp4" type="video/mp4"' in optical_html
    assert 'src="wfs_psf_short_evolution_poster.png"' not in optical_html
    assert (slug_out / "wfs_psf_short_evolution.mp4").is_file()
    assert 'href="wfs_psf_short_evolution_meta.json"' not in index_html

    # Excluded .fits and external ../ paths do not produce broken <a href> links.
    assert not (slug_out / "cube.fits").exists()
    assert 'href="cube.fits"' not in index_html
    assert 'href="../ao3k_scexao_rm"' not in optical_html
    assert 'href="metrics.json"' in index_html
    assert 'href="wf_timeseries.csv"' in index_html
    assert 'href="strehl_timeseries.csv"' in index_html
    assert "(local artifact, omitted from web bundle)" in optical_html

    # How-to-Run page includes cacaosim launcher, CACAO compute units, checklist, & provenance.
    assert 'id="howtorun-defaults"' in how_html
    assert "cacaosim-bench deploy" in how_html
    assert 'id="compute-units-table"' in how_html
    assert "csim_htsim" in how_html
    assert "DMch2disp-01" in how_html
    assert "acquWFS-1" in how_html
    assert "mfilt-1" in how_html
    assert "deploy-step-cb" in how_html
    assert 'id="reproducibility-github-provenance"' in how_html
    assert (
        'href="https://github.com/cacao-org/cacao-work/commit/'
        '1111111222222233333334444444555555566666"'
    ) in how_html
    tokens_css = (site_dir / "public" / "assets" / "css" / "tokens.css").read_text(encoding="utf-8")
    assert 'href="../index.html">Home</a>' in how_html
    assert 'href="../assets/css/tokens.css"' in how_html
    assert "<style" not in how_html
    for cat_key in ("simulation", "calibration", "loop_operation", "analysis"):
        assert f"--cat-{cat_key}:" in tokens_css
        assert f'data-cu-cat="{cat_key}"' in how_html
        assert f"classDef cat_{cat_key} " in how_html
        assert f"classDef cat_{cat_key} " in index_html
    assert 'aria-pressed="true"' in how_html
    assert 'data-cu-action="all"' in how_html
    assert 'data-cu-action="none"' in how_html
    assert 'id="cu-visible-count"' in how_html
    assert 'id="cu-empty-msg"' in how_html
    pos_sim = how_html.index('<tbody class="cat-tbody cat-simulation"')
    pos_cal = how_html.index('<tbody class="cat-tbody cat-calibration"')
    pos_loop = how_html.index('<tbody class="cat-tbody cat-loop_operation"')
    pos_ana = how_html.index('<tbody class="cat-tbody cat-analysis"')
    assert pos_sim < pos_cal < pos_loop < pos_ana
    assert "2. Launching cacaosim for This Configuration</a>" in how_html
    assert "1. Step-by-Step" not in how_html
    assert "class=\"checklist-item cat-calibration\"" in how_html
    assert "class=\"checklist-item cat-analysis\"" in how_html

    # Root Executive Hub is served directly at / while simulations live under /simulations/
    # and the open-source stack & reproduction recipe live under /stack/.
    fb_cfg = json.loads((site_dir / "firebase.json").read_text(encoding="utf-8"))
    assert "redirects" not in fb_cfg["hosting"]
    assert "mp4" in fb_cfg["hosting"]["headers"][0]["source"]
    assert "css" in fb_cfg["hosting"]["headers"][1]["source"]
    assert "js" in fb_cfg["hosting"]["headers"][1]["source"]

    front_html = (site_dir / "public" / "index.html").read_text(encoding="utf-8")
    reports_html = (site_dir / "public" / "reports.html").read_text(encoding="utf-8")
    assert front_html == reports_html
    assert 'id="tech-reports-table"' in front_html
    assert "Knowledge Repository" in front_html
    assert 'id="quick-guide"' in front_html
    assert "Quick Guide" in front_html
    assert 'class="domain-card domain-wavefront-control"' in front_html
    assert 'href="./simulations/index.html"' in front_html
    assert 'href="./stack/index.html"' in front_html
    assert 'data-rel-root="."' in front_html

    sims_html = (site_dir / "public" / "simulations" / "index.html").read_text(encoding="utf-8")
    assert 'id="sim-reports-table"' in sims_html
    assert "82.8%" in sims_html
    assert "95.3%" in sims_html
    assert "../demo_run/config.html" in sims_html
    assert "../demo_run/optical.html" in sims_html
    assert "../demo_run/runtime.html" in sims_html
    assert "../demo_run/how_to_run.html" in sims_html
    assert 'class="sim-filter-panel"' in sims_html
    assert 'class="filter-cat-box cat-loop_operation"' in sims_html
    assert 'class="filter-cat-box cat-calibration"' in sims_html
    for ck in ("integrator", "ar", "eof"):
        assert f'data-sim-ctrl="{ck}"' in sims_html
    assert 'data-sim-tri="llowfs"' in sims_html
    assert 'data-sim-tri="calib2wfs"' in sims_html
    assert 'data-val="any"' in sims_html
    assert 'data-val="on"' in sims_html
    assert 'data-val="off"' in sims_html
    assert 'data-ctrl="' in sims_html
    assert 'data-llowfs="' in sims_html
    assert 'data-calib2wfs="' in sims_html
    assert 'id="sim-filter-reset"' in sims_html
    assert 'id="sim-empty-msg"' in sims_html
    assert 'class="nav-drop-menu"' in sims_html

    stack_html = (site_dir / "public" / "stack" / "index.html").read_text(encoding="utf-8")
    assert "https://github.com/cacao-org/cacao-work" in stack_html
    assert "https://github.com/milk-org/milk" in stack_html
    assert "git -C milk submodule update --init src/engine/ImageStreamIO" in stack_html
    assert "./scripts/build-all.sh" in stack_html
    assert "./scripts/run-ao3k-scexao.sh --save-telemetry speckle" in stack_html


def test_publish_ao_report_build_only_and_include_fits(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify publish-ao-report.sh --build-only, --include-fits, and multi-slug index."""
    rep_a = tmp_path / "run_a"
    rep_b = tmp_path / "run_b"
    site_dir = tmp_path / "web_site"
    _create_synthetic_report(rep_a)
    _create_synthetic_report(rep_b)

    pub_sh = str(repo_root / "scripts" / "publish-ao-report.sh")
    res1 = subprocess.run(
        [
            pub_sh,
            "--build-only",
            "--include-fits",
            "--site-dir",
            str(site_dir),
            str(rep_a),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res1.returncode == 0, res1.stderr + res1.stdout
    assert (site_dir / "public" / "run_a" / "cube.fits").is_file()
    index_a = (site_dir / "public" / "run_a" / "index.html").read_text(encoding="utf-8")
    assert 'href="cube.fits"' in index_a

    # Adding a second slug removes the single-slug "/" redirect and serves reports index.
    res2 = subprocess.run(
        [pub_sh, "--build-only", "--site-dir", str(site_dir), str(rep_b)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr + res2.stdout
    fb_cfg = json.loads((site_dir / "firebase.json").read_text(encoding="utf-8"))
    assert "redirects" not in fb_cfg["hosting"]
    root_idx = (site_dir / "public" / "index.html").read_text(encoding="utf-8")
    assert "run_a" in root_idx and "run_b" in root_idx


def test_publish_ao_report_requires_project_without_build_only(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify publish-ao-report.sh exits 2 when no --project, env, or .firebaserc exists."""
    rep_dir = tmp_path / "run_req"
    site_dir = tmp_path / "fresh_site"
    _create_synthetic_report(rep_dir)

    env = os.environ.copy()
    env.pop("FIREBASE_PROJECT", None)
    pub_sh = str(repo_root / "scripts" / "publish-ao-report.sh")
    res = subprocess.run(
        [pub_sh, "--site-dir", str(site_dir), str(rep_dir)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "specify --project <gcp-project> or set FIREBASE_PROJECT" in res.stderr


def test_cacaosim_telemetry_video_renderer(
    stack_env: dict[str, str],
    tmp_path: Path,
) -> None:
    """Verify cacaosim-telemetry-video slices synthetic FITS cubes into a valid H.264 MP4."""
    import numpy as np
    from astropy.io import fits

    rep_dir = tmp_path / "ao_out"
    tlm_dir = rep_dir / "telemetry"
    tlm_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    yy, xx = np.indices((64, 64), dtype=np.float32)
    dl_psf = np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * 1.8**2)).astype(np.float32)
    for bkey in ("vis", "nir"):
        fits.writeto(rep_dir / f"psf_{bkey}_dl.fits", dl_psf, overwrite=True)
        for skey in ("stg1", "final"):
            fits.writeto(
                rep_dir / f"det_{bkey}_{skey}_dl.fits",
                100.0 + 5000.0 * dl_psf,
                overwrite=True,
            )

    wf_rows = ["frame,t_phys_s,rms_raw_nm,rms_stg1_nm,rms_final_nm"]
    for i in range(1, 21):
        wf_rows.append(f"{i},{i*0.0005:.6f},850.0,190.0,85.0")
    (rep_dir / "wf_timeseries.csv").write_text("\n".join(wf_rows) + "\n", encoding="utf-8")
    (rep_dir / "ao3k_scexao.bench").write_text(
        "[bench]\nmaster_hz = 2000.0\noversample = 4\n", encoding="utf-8"
    )
    (tlm_dir / "telemetry_manifest.json").write_text(
        json.dumps(
            {
                "mode": "speckle",
                "seeing_arcsec": 0.6,
                "phys_time_s": 0.010,
                "master_ticks": 20,
                "psf_navg": 1,
                "fs_stg1_hz": 1000.0,
                "fs_stg2_hz": 2000.0,
            }
        ),
        encoding="utf-8",
    )

    def write_stream(name: str, nfr: int, ny: int, nx: int, base: float, scale: float) -> None:
        cube = (base + scale * rng.random((nfr, ny, nx), dtype=np.float32)).astype(np.float32)
        fits.writeto(tlm_dir / f"{name}_12:00:00.000000.fits", cube, overwrite=True)
        txt = [
            f"{k} {k} 12:00:00.000000 {1000.0 + k*1e-3:.9f} {1000.0 + k*1e-3:.9f} {100 + k} 0"
            for k in range(nfr)
        ]
        (tlm_dir / f"{name}_12:00:00.000000.txt").write_text(
            "\n".join(txt) + "\n", encoding="utf-8"
        )

    write_stream("csim_wfs_nir", 10, 40, 40, 100.0, 40.0)
    write_stream("csim_wfs_vis", 20, 32, 32, 100.0, 40.0)
    for bkey in ("vis", "nir"):
        for skey, sr in (("stg1", 0.25), ("final", 0.65)):
            pcube = np.empty((20, 64, 64), dtype=np.float32)
            for k in range(20):
                dx = 0.4 * np.sin(0.5 * k)
                sp = np.exp(-((xx - 32.0 - dx) ** 2 + (yy - 32.0) ** 2) / (2.0 * 1.9**2))
                pcube[k] = 100.0 + 5000.0 * sr * sp + 8.0 * rng.random((64, 64), dtype=np.float32)
            fits.writeto(
                tlm_dir / f"psf_{bkey}_{skey}_12:00:00.000000.fits", pcube, overwrite=True
            )
            txt = [
                f"{k} {k} 12:00:00.000000 {1000.0 + k*5e-4:.9f} {1000.0 + k*5e-4:.9f} {200 + k} 0"
                for k in range(20)
            ]
            (tlm_dir / f"psf_{bkey}_{skey}_12:00:00.000000.txt").write_text(
                "\n".join(txt) + "\n", encoding="utf-8"
            )

    out_mp4 = rep_dir / "wfs_psf_short_evolution.mp4"
    meta_out = rep_dir / "wfs_psf_short_evolution_meta.json"
    res = subprocess.run(
        [
            "cacaosim-telemetry-video",
            "--telemetry-dir",
            str(tlm_dir),
            "--report-dir",
            str(rep_dir),
            "--out",
            str(out_mp4),
            "--meta-out",
            str(meta_out),
            "--duration-ms",
            "8.0",
            "--fps",
            "10",
        ],
        env=stack_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1024
    assert (rep_dir / "wfs_psf_short_evolution_poster.png").is_file()
    vmeta = json.loads(meta_out.read_text(encoding="utf-8"))
    assert vmeta["n_frames"] >= 10
    assert vmeta["oversample"] == 4
    assert 99.5 <= vmeta["wfs1_raw_vmin"] <= 102.0
    assert 135.0 <= vmeta["wfs1_raw_vmax"] <= 140.5
    assert 99.5 <= vmeta["wfs2_raw_vmin"] <= 102.0
    assert 135.0 <= vmeta["wfs2_raw_vmax"] <= 140.5

    # Verify Incoming WF, DM1/DM2 shapes, and Residual WF row when wf_clip_* cubes are present.
    pup = np.ones((32, 32), dtype=np.float32)
    fits.writeto(tlm_dir / "csim_pup.fits", pup, overwrite=True)
    wf_raw = (800.0 * rng.standard_normal((20, 32, 32))).astype(np.float32)
    dm1_opd = (780.0 * rng.standard_normal((20, 32, 32))).astype(np.float32)
    dm2_opd = (120.0 * rng.standard_normal((20, 32, 32))).astype(np.float32)
    wf_fin = (wf_raw - dm1_opd - dm2_opd).astype(np.float32)
    fits.writeto(tlm_dir / "wf_clip_raw.fits", wf_raw, overwrite=True)
    fits.writeto(tlm_dir / "wf_clip_final.fits", wf_fin, overwrite=True)
    fits.writeto(tlm_dir / "dm_clip_opd_stg1.fits", dm1_opd, overwrite=True)
    fits.writeto(tlm_dir / "dm_clip_opd_stg2.fits", dm2_opd, overwrite=True)
    (tlm_dir / "wf_clip_meta.json").write_text(
        json.dumps(
            {
                "n_frames": 20,
                "nwf": 32,
                "dt_phys_s": 0.0005,
                "clip_start_frame": 1,
                "has_dm1_opd": True,
                "has_dm2_opd": True,
                "frames": list(range(1, 21)),
                "wfs2_cnt0": [100 + k for k in range(20)],
            }
        ),
        encoding="utf-8",
    )
    out_mp4_4r = rep_dir / "wfs_psf_short_evolution_4row.mp4"
    meta_out_4r = rep_dir / "wfs_psf_short_evolution_4row_meta.json"
    res2 = subprocess.run(
        [
            "cacaosim-telemetry-video",
            "--telemetry-dir",
            str(tlm_dir),
            "--report-dir",
            str(rep_dir),
            "--out",
            str(out_mp4_4r),
            "--meta-out",
            str(meta_out_4r),
            "--duration-ms",
            "8.0",
            "--fps",
            "10",
        ],
        env=stack_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr + res2.stdout
    vmeta2 = json.loads(meta_out_4r.read_text(encoding="utf-8"))
    assert vmeta2["has_wf_dm_row"] is True
    assert vmeta2["has_residual_wf"] is True
    assert vmeta2["wf_in_source"] == "wf_clip"
    assert vmeta2["dm1_source"] == "dm_clip"
    assert vmeta2["dm2_source"] == "dm_clip"
    assert vmeta2["width_px"] == 1760
    assert vmeta2["height_px"] == 1240
    assert vmeta2["has_wind_panel"] is True
    assert vmeta2["has_nonatm_panel"] is True

    # Verify 5-panel Row 0 (Incoming WF + PSOL + Diff + DM1 + DM2) when aol1_modevalOL exists.
    calib1_dir = tlm_dir / "calib_stg1"
    calib1_dir.mkdir(parents=True, exist_ok=True)
    cm1 = (0.05 * rng.standard_normal((4, 8, 8))).astype(np.float32)
    fits.writeto(calib1_dir / "CMmodesDM.fits", cm1, overwrite=True)
    write_stream("aol1_modevalOL", 10, 4, 1, 0.0, 1.0)
    out_mp4_5p = rep_dir / "wfs_psf_short_evolution_5panel.mp4"
    meta_out_5p = rep_dir / "wfs_psf_short_evolution_5panel_meta.json"
    res3 = subprocess.run(
        [
            "cacaosim-telemetry-video",
            "--telemetry-dir",
            str(tlm_dir),
            "--report-dir",
            str(rep_dir),
            "--out",
            str(out_mp4_5p),
            "--meta-out",
            str(meta_out_5p),
            "--duration-ms",
            "8.0",
            "--fps",
            "10",
        ],
        env=stack_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res3.returncode == 0, res3.stderr + res3.stdout
    vmeta3 = json.loads(meta_out_5p.read_text(encoding="utf-8"))
    assert vmeta3["has_wf_dm_row"] is True
    assert vmeta3["wf_dm_panel_count"] == 5
    assert vmeta3["wf_in_source"] == "wf_clip"
    assert vmeta3["psol_source"] == "aol1_modevalOL"
    assert vmeta3["has_psol_wf"] is True
    assert vmeta3["has_wf_psol_diff"] is True
    assert vmeta3["width_px"] == 1760
    assert vmeta3["height_px"] == 1240
    assert "wf_psol_diff_rms_mean_nm" in vmeta3

    # Verify full-duration real-time mode (--realtime) with wf_full_* cubes.
    fits.writeto(tlm_dir / "wf_full_raw.fits", wf_raw[::4], overwrite=True)
    fits.writeto(tlm_dir / "wf_full_final.fits", wf_fin[::4], overwrite=True)
    fits.writeto(tlm_dir / "dm_full_opd_stg1.fits", dm1_opd[::4], overwrite=True)
    fits.writeto(tlm_dir / "dm_full_opd_stg2.fits", dm2_opd[::4], overwrite=True)
    (tlm_dir / "wf_full_meta.json").write_text(
        json.dumps(
            {
                "n_frames": 5,
                "nwf": 32,
                "dt_phys_s": 0.0005,
                "full_step_frames": 4.0,
                "has_dm1_opd": True,
                "has_dm2_opd": True,
                "frames": [1, 5, 9, 13, 17],
                "wfs2_cnt0": [100, 104, 108, 112, 116],
            }
        ),
        encoding="utf-8",
    )
    out_mp4_rt = rep_dir / "wfs_psf_full_evolution.mp4"
    meta_out_rt = rep_dir / "wfs_psf_full_evolution_meta.json"
    res4 = subprocess.run(
        [
            "cacaosim-telemetry-video",
            "--telemetry-dir",
            str(tlm_dir),
            "--report-dir",
            str(rep_dir),
            "--out",
            str(out_mp4_rt),
            "--meta-out",
            str(meta_out_rt),
            "--realtime",
            "--fps",
            "10",
        ],
        env=stack_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res4.returncode == 0, res4.stderr + res4.stdout
    vmeta4 = json.loads(meta_out_rt.read_text(encoding="utf-8"))
    assert vmeta4["playback_mode"] == "realtime"
    assert vmeta4["wf_dm_panel_count"] == 5
    assert vmeta4["wf_in_source"] == "wf_full"
    assert vmeta4["dm1_source"] == "dm_full"
    assert vmeta4["has_wf_psol_diff"] is True
    assert vmeta4["width_px"] == 1760
    assert vmeta4["height_px"] == 1240

    # Verify Stage-1 passive petal-unwrap offset (aol1_petal_cmd + petal_dm_modes) is included in PSOL.
    # Inject a uniform +0.60 um DM surface (+1200 nm OPD) South-half step into wf_full_raw and
    # set aol1_modevalOL = 0 with aol1_petal_cmd[:, 3] = 1.0 so PSOL + petal cancels the step.
    pet_dir = rep_dir / "petal_ctrl"
    pet_dir.mkdir(parents=True, exist_ok=True)
    pdm = np.zeros((4, 8, 8), dtype=np.float32)
    pdm[3, :4, :] = 0.60
    pdm[3, 4:, :] = -0.60
    fits.writeto(pet_dir / "petal_dm_modes.fits", pdm, overwrite=True)
    wf_pet_step = np.zeros((5, 32, 32), dtype=np.float32)
    wf_pet_step[:, :16, :] = 1200.0
    wf_pet_step[:, 16:, :] = -1200.0
    fits.writeto(tlm_dir / "wf_full_raw.fits", wf_pet_step, overwrite=True)
    fits.writeto(
        tlm_dir / "aol1_modevalOL_12:00:00.000000.fits",
        np.zeros((10, 4, 1), dtype=np.float32),
        overwrite=True,
    )
    pcmd = np.zeros((10, 8, 1), dtype=np.float32)
    pcmd[:, 3, 0] = 1.0
    fits.writeto(tlm_dir / "aol1_petal_cmd_12:00:00.000000.fits", pcmd, overwrite=True)
    (tlm_dir / "aol1_petal_cmd_12:00:00.000000.txt").write_text(
        "\n".join(
            f"{k} {k} 12:00:00.000000 {1000.0 + k*1e-3:.9f} {1000.0 + k*1e-3:.9f} {100 + k} 0"
            for k in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    out_mp4_pet = rep_dir / "wfs_psf_full_petal.mp4"
    meta_out_pet = rep_dir / "wfs_psf_full_petal_meta.json"
    res5 = subprocess.run(
        [
            "cacaosim-telemetry-video",
            "--telemetry-dir",
            str(tlm_dir),
            "--report-dir",
            str(rep_dir),
            "--out",
            str(out_mp4_pet),
            "--meta-out",
            str(meta_out_pet),
            "--realtime",
            "--fps",
            "10",
        ],
        env=stack_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res5.returncode == 0, res5.stderr + res5.stdout
    vmeta5 = json.loads(meta_out_pet.read_text(encoding="utf-8"))
    assert vmeta5["psol_source"] == "aol1_modevalOL+petal"
    assert vmeta5["psol_rms_mean_nm"] > 500.0
    assert vmeta5["wf_psol_diff_rms_mean_nm"] < 0.60 * vmeta5["wf_in_rms_mean_nm"]

    # Verify faint-star raw PyWFS cubes (100..107 ADU) autoscale tightly instead of [95, 150].
    write_stream("csim_wfs_nir", 10, 40, 40, 100.0, 7.0)
    write_stream("csim_wfs_vis", 20, 32, 32, 100.0, 7.0)
    out_mp4_faint = rep_dir / "wfs_psf_faint.mp4"
    meta_out_faint = rep_dir / "wfs_psf_faint_meta.json"
    res6 = subprocess.run(
        [
            "cacaosim-telemetry-video",
            "--telemetry-dir",
            str(tlm_dir),
            "--report-dir",
            str(rep_dir),
            "--out",
            str(out_mp4_faint),
            "--meta-out",
            str(meta_out_faint),
            "--duration-ms",
            "8.0",
            "--fps",
            "10",
        ],
        env=stack_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res6.returncode == 0, res6.stderr + res6.stdout
    vmeta6 = json.loads(meta_out_faint.read_text(encoding="utf-8"))
    assert vmeta6["wfs1_raw_vmin"] > 99.0
    assert vmeta6["wfs1_raw_vmax"] < 110.0
    assert vmeta6["wfs1_raw_vmax"] > vmeta6["wfs1_raw_vmin"]
    assert vmeta6["wfs2_raw_vmin"] > 99.0
    assert vmeta6["wfs2_raw_vmax"] < 110.0
    assert vmeta6["wfs2_raw_vmax"] > vmeta6["wfs2_raw_vmin"]


def test_all_matrix_imshow_use_lower_origin(repo_root: Path) -> None:
    """Verify report plotters never use origin='upper' and always use origin='lower'."""
    import re

    targets = [
        repo_root / "scripts" / "build-calib-2wfs1dm-report.py",
        repo_root / "scripts" / "build-predictive-control-report.py",
        *sorted((repo_root / "scripts" / "studies").rglob("*.py")),
        repo_root.parent / "cacaosim" / "scripts" / "cacaosim-ao-report",
        repo_root.parent / "cacaosim" / "scripts" / "cacaosim-telemetry-video",
    ]
    for path in targets:
        if not path.is_file():
            continue
        txt = path.read_text(encoding="utf-8")
        assert 'origin="upper"' not in txt, f"Found origin='upper' in {path}"
        assert "origin='upper'" not in txt, f"Found origin='upper' in {path}"
        for m in re.finditer(r"\.imshow\(([^;]{0,300})", txt):
            snippet = m.group(1)
            assert 'origin="lower"' in snippet or "origin='lower'" in snippet, (
                f"imshow missing origin='lower' in {path}: {snippet[:80]}"
            )


def test_compute_unit_categories_and_multiselect(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify 4-category classification, grouping, colors, and multi-select pills."""
    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from report_site import COMPUTE_CATEGORY_ORDER
    from report_site.metrics import (
        build_compute_unit_catalog,
        classify_phase_category,
        classify_shm_category,
        classify_unit_category,
    )

    assert classify_unit_category("csim_atmturb") == "simulation"
    assert classify_unit_category("csim_htsim") == "simulation"
    assert classify_unit_category("milk-fpsexec-ca") == "simulation"
    assert classify_unit_category("mlat-1") == "calibration"
    assert classify_unit_category("compstrCM-2") == "calibration"
    assert classify_unit_category("mkEOFPF-1") == "calibration"
    assert classify_unit_category("DMch2disp-01") == "loop_operation"
    assert classify_unit_category("acquWFS-1") == "loop_operation"
    assert classify_unit_category("applyARPF-2") == "loop_operation"
    assert classify_unit_category("mctrlstats-1") == "analysis"
    assert classify_unit_category("tlog_00") == "analysis"

    assert classify_phase_category("deploy_bench") == "simulation"
    assert classify_phase_category("calib_stage1") == "calibration"
    assert classify_phase_category("closed_loop_10s") == "loop_operation"
    assert classify_phase_category("tlm_analysis") == "analysis"

    assert classify_shm_category("csim_wfs_nir_logbuff0") == "analysis"
    assert classify_shm_category("csim_wfs_nir") == "simulation"
    assert classify_shm_category("aol1_arPFmat") == "calibration"
    assert classify_shm_category("aol1_dmC") == "loop_operation"

    units = build_compute_unit_catalog({}, [], {}, {"telemetry": "speckle"})
    cat_ranks = [COMPUTE_CATEGORY_ORDER.index(str(u["category"])) for u in units]
    assert cat_ranks == sorted(cat_ranks)
    assert set(str(u["category"]) for u in units) == set(COMPUTE_CATEGORY_ORDER)

    report_dir = tmp_path / "rt_cat_run"
    site_dir = tmp_path / "rt_site"
    _create_synthetic_report(report_dir)
    (report_dir / "compute_perf_metrics.json").write_text(
        json.dumps(
            {
                "phases": [
                    {"id": "deploy_bench", "duration_s": 2.0, "gpu_util_mean_pct": 10.0},
                    {"id": "calib_stage1", "duration_s": 5.0, "gpu_util_mean_pct": 25.0},
                    {"id": "closed_loop_10s", "duration_s": 10.0, "gpu_util_mean_pct": 45.0},
                    {"id": "tlm_analysis", "duration_s": 3.0, "gpu_util_mean_pct": 5.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    (report_dir / "compute_telemetry.json").write_text(
        json.dumps(
            {
                "processes": [
                    {"name": "csim_htsim", "cl_cpu_pct": 120.0, "gpu_vram_peak_mib": 512.0},
                    {"name": "compstrCM-1", "cl_cpu_pct": 15.0},
                    {"name": "acquWFS-1", "cl_cpu_pct": 42.0},
                    {"name": "mctrlstats-1", "cl_cpu_pct": 8.0},
                    {"name": "tlog_00", "cl_cpu_pct": 12.0},
                ],
                "streams": [
                    {"name": "csim_wfs_nir", "dims": [160, 160], "mean_hz": 1000.0},
                    {"name": "aol1_arPFmat", "dims": [1255, 16], "mean_hz": 1.0},
                    {"name": "aol1_dmC", "dims": [64, 64], "mean_hz": 1000.0},
                    {"name": "csim_wfs_nir_logbuff0", "dims": [160, 160, 100], "nb_readers": 1},
                ],
            }
        ),
        encoding="utf-8",
    )

    script = repo_root / "scripts" / "build-ao-web-report.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(report_dir),
            "--site-dir",
            str(site_dir),
            "--slug",
            "rt_cat_run",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout

    slug_out = site_dir / "public" / "rt_cat_run"
    rt_html = (slug_out / "runtime.html").read_text(encoding="utf-8")
    how_html = (slug_out / "how_to_run.html").read_text(encoding="utf-8")

    assert "mermaid.esm.min.mjs" not in rt_html
    for cat_key in COMPUTE_CATEGORY_ORDER:
        assert f'data-rt-proc-cat="{cat_key}"' in rt_html
        assert f'data-rt-shm-cat="{cat_key}"' in rt_html
        assert f'<tbody class="cat-tbody cat-{cat_key}"' in rt_html
    rt_p_order = [
        rt_html.index(f'<tbody class="cat-tbody cat-{k}"') for k in COMPUTE_CATEGORY_ORDER
    ]
    assert rt_p_order == sorted(rt_p_order)
    assert '"category":"simulation"' in rt_html
    assert '"category":"calibration"' in rt_html
    assert '"category":"loop_operation"' in rt_html
    assert '"category":"analysis"' in rt_html
    assert 'class="checklist-item cat-simulation"' in how_html
    assert 'class="cat-badge cat-loop_operation"' in how_html


def test_topic_hierarchy_crossrefs_and_link_integrity(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify domain hubs, cross-refs, domain override, search index, and local link integrity."""
    from html.parser import HTMLParser

    site_dir = tmp_path / "web_site"
    script = repo_root / "scripts" / "build-ao-web-report.py"

    sim_specs = [
        (
            "ao3k_scexao_lowfs_closed",
            "AO3k + SCExAO Closed LLOWFS Baseline",
            "coronagraphy-lowfs",
            {"coronagraph_metrics": {"llowfs": {"enabled_closed_loop": True}}},
        ),
        (
            "ao3k_scexao_predictive_ar8",
            "AO3k + SCExAO PSOL AR(8)",
            "wavefront-control",
            {"predictive_control": {"enabled": True, "pf_order": 8}},
        ),
        (
            "ao3k_scexao_calib2wfs1dm",
            "AO3k + SCExAO 2-WFS/1-DM Calib",
            "calibration-sysid",
            {"calib_2wfs1dm": {"enabled": True}},
        ),
        ("ao3k_scexao", "AO3k + SCExAO Baseline Bench", "bench-runtime", {}),
    ]
    for idx, (slug, title, expected_dom, extra_metrics) in enumerate(sim_specs):
        rdir = tmp_path / slug
        rdir.mkdir(parents=True)
        (rdir / "REPORT.md").write_text(f"# {title}\n\nSummary body.\n", encoding="utf-8")
        metrics_payload: dict[str, object] = {
            "summary": {
                "total_wfe_nm": 90.0 + idx,
                "vis_strehl": 0.70 + 0.02 * idx,
                "nir_strehl": 0.90 + 0.01 * idx,
            },
            "parameters": {"bench_fps": 2000.0},
            **extra_metrics,
        }
        (rdir / "ao3k_scexao_metrics.json").write_text(
            json.dumps(metrics_payload),
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(rdir),
                "--site-dir",
                str(site_dir),
                "--slug",
                slug,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout
        staged_meta = json.loads(
            (site_dir / "public" / slug / "report_meta.json").read_text(encoding="utf-8")
        )
        assert staged_meta["domain"] == expected_dom

    # Stage 2 tech reports: one overriding domain explicitly, one using keyword classification.
    tr1 = tmp_path / "tr_calib_override"
    tr1.mkdir(parents=True)
    (tr1 / "REPORT.md").write_text("# Custom Calib Report\n\nBody.\n", encoding="utf-8")
    (tr1 / "study_meta.json").write_text(
        json.dumps(
            {
                "report_type": "tech_report",
                "domain": "calibration-sysid",
                "title": "Explicit Calibration Domain Study",
                "referenced_simulations": ["ao3k_scexao_calib2wfs1dm", "ao3k_scexao_lowfs_closed"],
            }
        ),
        encoding="utf-8",
    )
    tr2 = tmp_path / "tr_pred_kw"
    tr2.mkdir(parents=True)
    (tr2 / "REPORT.md").write_text("# Predictive Study\n\nBody.\n", encoding="utf-8")
    (tr2 / "study_meta.json").write_text(
        json.dumps(
            {
                "report_type": "tech_report",
                "title": "PSOL Predictive Control Overview",
                "referenced_simulations": ["ao3k_scexao_predictive_ar8", "ao3k_scexao_lowfs_closed"],
            }
        ),
        encoding="utf-8",
    )
    tr3 = tmp_path / "tr_chrom_kw"
    tr3.mkdir(parents=True)
    (tr3 / "REPORT.md").write_text("# Atmospheric Chromaticity Study\n\nBody.\n", encoding="utf-8")
    (tr3 / "study_meta.json").write_text(
        json.dumps(
            {
                "report_type": "tech_report",
                "title": "Atmospheric Dispersion & Chromaticity Error Budget",
                "referenced_simulations": ["ao3k_scexao"],
            }
        ),
        encoding="utf-8",
    )
    for tdir, tslug in (
        (tr1, "tr_calib_override"),
        (tr2, "tr_pred_kw"),
        (tr3, "tr_chrom_kw"),
    ):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(tdir),
                "--site-dir",
                str(site_dir),
                "--slug",
                tslug,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub_dir = site_dir / "public"
    for did in (
        "wavefront-control",
        "calibration-sysid",
        "coronagraphy-lowfs",
        "atmosphere-optics",
        "bench-runtime",
        "hardware-dynamics",
    ):
        hub = pub_dir / "topics" / did / "index.html"
        assert hub.is_file(), f"Missing topic hub: {hub}"
    cal_hub_html = (pub_dir / "topics" / "calibration-sysid" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "Custom Calib Report" in cal_hub_html
    assert "ao3k_scexao_lowfs_closed" in cal_hub_html
    assert "Cross-ref" in cal_hub_html
    atm_hub_html = (pub_dir / "topics" / "atmosphere-optics" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "Atmospheric Chromaticity Study" in atm_hub_html
    assert "Default Turbulence" in atm_hub_html
    bench_hub_html = (pub_dir / "topics" / "bench-runtime" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "Optical Bench, Compute &amp; Deployment Matrix" in bench_hub_html

    search_js = (pub_dir / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    assert search_js.startswith("window.CACAO_SEARCH_INDEX=")
    search_items = json.loads(search_js.removeprefix("window.CACAO_SEARCH_INDEX=").rstrip(";\n"))
    assert any(item["path"] == "topics/wavefront-control/index.html" for item in search_items)
    assert any(item["path"] == "topics/atmosphere-optics/index.html" for item in search_items)
    assert any(item["path"] == "tr_calib_override/index.html" for item in search_items)
    assert any(item["path"] == "tr_chrom_kw/index.html" for item in search_items)

    class LinkCollector(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.refs: list[str] = []
            self.ids: set[str] = set()
            self.has_style = False

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "style":
                self.has_style = True
            for k, v in attrs:
                if k == "id" and v:
                    self.ids.add(v)
                elif k in ("href", "src") and v:
                    self.refs.append(v)

    html_files = sorted(pub_dir.rglob("*.html"))
    assert len(html_files) >= 20
    parsed_pages: dict[Path, LinkCollector] = {}
    for html_path in html_files:
        parser = LinkCollector()
        parser.feed(html_path.read_text(encoding="utf-8"))
        assert not parser.has_style, f"Unexpected inline <style> in {html_path}"
        parsed_pages[html_path.resolve()] = parser

    for html_path, parser in parsed_pages.items():
        for ref in parser.refs:
            if ref.startswith(("http://", "https://", "data:", "javascript:", "mailto:")):
                continue
            if ref.startswith("#"):
                frag = ref[1:]
                if frag:
                    assert frag in parser.ids, f"Broken same-page anchor {ref!r} in {html_path}"
                continue
            rel_no_q = ref.split("?", 1)[0]
            rel_part, frag = (rel_no_q.split("#", 1) if "#" in rel_no_q else (rel_no_q, ""))
            if not rel_part:
                continue
            target = (html_path.parent / rel_part).resolve()
            assert target.exists(), f"Broken local link {ref!r} in {html_path}"
            if frag and target in parsed_pages:
                assert frag in parsed_pages[target].ids, (
                    f"Broken cross-page anchor {ref!r} in {html_path} (target={target})"
                )

    for cli_name in (
        "build-ao-web-report.py",
        "build-calib-2wfs1dm-report.py",
        "build-chromatic-dispersion-report.py",
        "build-chromaticity-report.py",
        "build-dm-dynamics-report.py",
        "build-dm-preshaper-demo-report.py",
        "build-dm64-dyn-rm-report.py",
        "build-framerate-report.py",
        "build-predictive-control-report.py",
        "build-wfspsf-hessian-report.py",
    ):
        res_help = subprocess.run(
            [sys.executable, str(repo_root / "scripts" / cli_name), "--help"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_help.returncode == 0, f"{cli_name} --help failed: {res_help.stderr}"


def test_eof_pf_extractor_and_optical_page(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify pure-stdlib EOF 3D PF extractor, int8 round-trip, and optical page."""
    import base64
    import numpy as np
    from astropy.io import fits

    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from report_site.extractors import extract_eof_pf_data

    rep_dir = tmp_path / "eof_synth"
    rep_dir.mkdir(parents=True)
    n_modes, b_sz, p_ord, diag_tail = 32, 16, 4, 8

    def build_eof_mat(diag_scale: float) -> tuple[np.ndarray, np.ndarray]:
        sub0 = np.zeros((b_sz, p_ord, b_sz), dtype=np.float32)
        taps = np.array([0.65, 0.25, -0.05, -0.15], dtype=np.float32) * diag_scale
        for m in range(b_sz):
            sub0[m, :, m] = taps
        quad = np.array([0.18, 0.14, 0.08, 0.02], dtype=np.float32)
        sub0[3, :, 4] = quad
        sub0[4, :, 3] = -quad
        fmat = np.zeros((n_modes, p_ord * b_sz + diag_tail), dtype=np.float32)
        fmat[:b_sz, : p_ord * b_sz] = sub0.reshape(b_sz, p_ord * b_sz)
        for m in range(b_sz, n_modes):
            for k in range(p_ord):
                fmat[m, k * b_sz + (m - b_sz)] = taps[k] * 0.8
        return fmat, sub0

    fmat1, sub0_1 = build_eof_mat(1.0)
    fmat2, _ = build_eof_mat(0.85)
    fits.writeto(rep_dir / "aol1_eofPFmat.fits", fmat1, overwrite=True)
    fits.writeto(rep_dir / "aol2_eofPFmat.fits", fmat2[:, : p_ord * b_sz], overwrite=True)

    metrics = {
        "star_and_atmosphere": {"seeing_arcsec_500nm": 0.60, "physical_time_s": 5.0},
        "psf_metrics": {
            "vis": {"final": {"strehl_peak": 0.81}},
            "nir": {"final": {"strehl_peak": 0.95}},
        },
        "wavefront_metrics": {"locations": {"final": {"quad_total_rms_nm": 56.0}}},
        "predictive_control": {
            "enabled": True,
            "pf_mode": "eof",
            "pf_blocksize": b_sz,
            "pf_order": p_ord,
            "stage1": {"pflatency_fr": 2.40, "var_red_pct": 41.8},
            "stage2": {"pflatency_fr": 2.58, "var_red_pct": 34.1},
        },
    }
    (rep_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps(metrics) + "\n", encoding="utf-8"
    )
    (rep_dir / "REPORT.md").write_text(
        "# EOF Synthetic Run\n\n## Summary\n\nBody.\n", encoding="utf-8"
    )

    extracted = extract_eof_pf_data(rep_dir, metrics)
    assert extracted is not None
    assert extracted["pf_mode"] == "eof"
    assert len(extracted["stages"]) == 2
    st1 = extracted["stages"][0]
    assert st1["blocksize"] == b_sz
    assert st1["order"] == p_ord
    assert st1["n_blocks"] == 2
    blk0 = st1["blocks"][0]
    assert blk0["top_pairs"][0][:2] in ([3, 4], [4, 3])
    raw_q = np.frombuffer(base64.b64decode(blk0["data_b64"]), dtype=np.int8)
    rec = np.sign(raw_q) * ((raw_q.astype(np.float64) / 127.0) ** 2) * blk0["vmax"]
    rec_3d = rec.reshape(b_sz, p_ord, b_sz)
    assert np.max(np.abs(rec_3d - sub0_1)) < 0.01

    site_dir = tmp_path / "web_site"
    script = repo_root / "scripts" / "build-ao-web-report.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(rep_dir),
            "--site-dir",
            str(site_dir),
            "--slug",
            "eof_synth",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    slug_out = site_dir / "public" / "eof_synth"
    assert (slug_out / "eof_pf_data.js").is_file()
    eof_html = (slug_out / "eof.html").read_text(encoding="utf-8")
    assert 'id="eof-pf-panel"' in eof_html
    assert 'id="eof-pf-vis-grid"' in eof_html
    assert 'id="eof-pf-slice-canvas"' in eof_html
    assert 'id="eof-pf-slice-pill"' in eof_html
    assert 'id="eof-pf-slice-autoscale"' in eof_html
    assert 'id="eof-pf-lag-prev"' in eof_html
    assert 'id="eof-pf-lag-next"' in eof_html
    assert "&amp;middot;" not in eof_html
    assert "eof_pf_viewer.js" in eof_html
    assert 'src="eof_pf_data.js"' in eof_html
    # optical.html links to eof.html instead of duplicating the 3D PF panel
    opt_html = (slug_out / "optical.html").read_text(encoding="utf-8")
    assert 'href="eof.html"' in opt_html
    assert 'id="eof-pf-panel"' not in opt_html
    assert "eof_pf_viewer.js" not in opt_html
    viewer_js = (site_dir / "public" / "assets" / "js" / "eof_pf_viewer.js").read_text(
        encoding="utf-8"
    )
    assert "renderSelectedSlice2D" in viewer_js
    assert "eof-pf-slice-canvas" in viewer_js

    ar_dir = tmp_path / "ar_synth"
    ar_dir.mkdir(parents=True)
    (ar_dir / "REPORT.md").write_text("# AR Run\n\nBody.\n", encoding="utf-8")
    (ar_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps({"predictive_control": {"enabled": True, "pf_mode": "ar", "pf_order": 8}}),
        encoding="utf-8",
    )
    res_ar = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(ar_dir),
            "--site-dir",
            str(site_dir),
            "--slug",
            "ar_synth",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ar.returncode == 0, res_ar.stderr + res_ar.stdout
    ar_out = site_dir / "public" / "ar_synth"
    assert not (ar_out / "eof_pf_data.js").exists()
    ar_opt = (ar_out / "optical.html").read_text(encoding="utf-8")
    assert 'id="eof-pf-panel"' not in ar_opt
    assert "eof_pf_viewer.js" not in ar_opt


def test_cacaosim_ao_report_replot_eof_pf(
    stack_env: dict[str, str],
    tmp_path: Path,
) -> None:
    """Verify cacaosim-ao-report --replot-eof-pf generates 3D PF plots & REPORT.md."""
    import numpy as np
    from astropy.io import fits

    rep_dir = tmp_path / "eof_replot"
    rep_dir.mkdir(parents=True)
    n_modes, b_sz, p_ord = 32, 16, 4
    mat = np.zeros((n_modes, p_ord * b_sz), dtype=np.float32)
    taps = np.array([0.6, 0.2, -0.05, -0.1], dtype=np.float32)
    for m in range(b_sz):
        for k in range(p_ord):
            mat[m, k * b_sz + m] = taps[k]
    mat[3, 4] = 0.16
    mat[4, 3] = -0.16
    fits.writeto(rep_dir / "aol1_eofPFmat.fits", mat, overwrite=True)
    fits.writeto(rep_dir / "aol2_eofPFmat.fits", mat * 0.9, overwrite=True)

    (rep_dir / "pf_stats.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "pf_mode": "eof",
                "pf_blocksize": b_sz,
                "pf_order": p_ord,
                "pf_mix": 0.90,
                "pf_reg": 0.0001,
                "stage1": {"pflatency_fr": 2.4, "var_red_pct": 40.0, "offdiag_frac": 0.2},
                "stage2": {"pflatency_fr": 2.5, "var_red_pct": 33.0, "offdiag_frac": 0.1},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (rep_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "configuration": "Synthetic EOF Run",
                "telescope": {"diameter_m": 7.95, "cobs": 0.307, "tput_tel": 0.20},
                "star_and_atmosphere": {"seeing_arcsec_500nm": 0.60, "physical_time_s": 5.0},
                "loops": {
                    "stage1_ao3k": {"n_cm_modes": n_modes, "gain": 0.35, "mult": 0.98},
                    "stage2_scexao": {"n_cm_modes": n_modes, "gain": 0.35, "mult": 0.98},
                },
                "psf_metrics": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    res = subprocess.run(
        ["cacaosim-ao-report", "--replot-eof-pf", str(rep_dir)],
        env=stack_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert (rep_dir / "eof_pf_matrix_3d.png").is_file()
    assert (rep_dir / "eof_pf_lag_slices.png").is_file()
    rep_txt = (rep_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "Block-EOF(B=16, P=4)" in rep_txt
    assert "eof_pf_matrix_3d.png" in rep_txt
    assert "eof_pf_lag_slices.png" in rep_txt


def test_runner_cli_and_cacaoloop_env_drift_guards(repo_root: Path) -> None:
    """Verify zero drift between sim-ao3k-scexao.milk, cacaoloop, usage(), and catalog."""
    import re

    sys.path.insert(0, str(repo_root / "scripts"))
    from report_site.extractors.options_catalog import (
        CACAOLOOP_ENV_VARS,
        RUNNER_CLI_OPTIONS,
        build_options_catalog,
    )

    sim_text = (repo_root / "benches" / "ao3k_scexao" / "sim-ao3k-scexao.milk").read_text(
        encoding="utf-8"
    )
    usage_m = re.search(r"usage\(\)\s*\{\s*cat <<EOF\n(.*?)\nEOF\n\}", sim_text, re.DOTALL)
    assert usage_m is not None, "Could not locate usage() heredoc in sim-ao3k-scexao.milk"
    usage_body = usage_m.group(1)

    case_m = re.search(r'case "\$1" in\n(.*?)\n\s*esac', sim_text, re.DOTALL)
    assert case_m is not None, "Could not locate option case block in sim-ao3k-scexao.milk"
    parsed_flags = set(re.findall(r"(--[a-z0-9-]+)", case_m.group(1)))
    usage_flags = set(re.findall(r"(--[a-z0-9-]+)", usage_body))
    catalog_flags = {
        tok
        for item in RUNNER_CLI_OPTIONS
        for tok in re.findall(r"(--[a-z0-9-]+)", str(item["flag"]))
    }

    assert len(parsed_flags) >= 54
    missing_usage = parsed_flags - usage_flags
    missing_catalog = parsed_flags - catalog_flags
    extra_catalog = catalog_flags - parsed_flags
    assert not missing_usage, f"Flags parsed in case but missing from usage(): {missing_usage}"
    assert not missing_catalog, f"Flags parsed in case but missing from catalog: {missing_catalog}"
    assert not extra_catalog, f"Stale flags in RUNNER_CLI_OPTIONS: {extra_catalog}"

    loop_text = (
        repo_root / "benches" / "ao3k_scexao" / "cacaoloop-ao3k-scexao.milk"
    ).read_text(encoding="utf-8")
    script_envs = set(re.findall(r"\$\{(CACAO_[A-Z0-9_]+):-", loop_text))
    catalog_envs = {item["name"] for item in CACAOLOOP_ENV_VARS}
    assert len(script_envs) >= 180
    assert not (script_envs - catalog_envs), (
        f"CACAO_* env vars missing from CACAOLOOP_ENV_VARS: {script_envs - catalog_envs}"
    )

    catalog = build_options_catalog()
    counts = catalog["counts"]
    assert counts["bench_options"] >= 160
    assert counts["cacaosim_units"] == 14
    assert counts["atmturb_units"] == 5
    assert counts["cacao_units"] >= 21
    assert counts["mltools_units"] >= 6
    assert counts["fps_params"] >= 1500
    unit_names = {(u["package"], u["unit"]) for u in catalog["fps_units"]}
    assert ("cacaosim", "adc") in unit_names
    assert ("cacaosim", "optic") in unit_names
    assert ("cacaosim", "wfstat") in unit_names
    assert ("cacaosim", "htsim") in unit_names
    assert ("milkatmturb", "mkwfs") in unit_names
    assert ("milkatmturb", "aoloop") in unit_names


def test_options_reference_config_and_run_options_tracking(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify /reference/, non-truncated config.html, Advanced customizer, & auto-diff."""
    from html.parser import HTMLParser

    class _Checker(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.has_style = False
            self.hrefs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "style":
                self.has_style = True
            for k, v in attrs:
                if k in ("href", "src") and v:
                    self.hrefs.append(v)

    def _make_run(slug: str, clock_skew: float, extra_bench: bool = False) -> Path:
        rdir = tmp_path / slug
        _create_synthetic_report(rdir)
        bench_lines = [
            "[bench]",
            'name = "subaru_ao3k_scexao"',
            "nwf = 256",
            "cobs = 0.307",
            "oversample = 4",
            "[pyrwfs.vis]",
            "in = b_vis",
            "out_cam = csim_wfs_vis",
            "ncam = 120",
            "lambda_um = 0.75",
            "bw_frac = 0.25",
            "n_lambda = 5",
            "mod_rad = 3.0",
            "mod_pts = 16",
            "mod_mode = circle",
            "mod_rev = 1",
            "mod_phase_deg = 0.0",
            "pup_sep = 1.15",
            "pup_rad_px = 24.0",
            "roof_rad = 0.0",
            "fstop_frac = 1.0",
            "pad_factor = 2",
            "chrom_sep = 1",
            "ron_e = 0.4",
            "qe = 0.85",
            "tput = 0.90",
            "rate_hz = 2000.0",
        ]
        if extra_bench:
            bench_lines.append("rng_seed = 4242")
        (rdir / "ao3k_scexao.bench").write_text("\n".join(bench_lines) + "\n", encoding="utf-8")
        (rdir / "run_options.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "runner": "sim-ao3k-scexao.milk",
                    "options": {
                        "seeing": 0.6,
                        "phys_time": 10.0,
                        "bench_mode": "fused",
                        "eff_oversample": 4,
                        "clock_skew_us": clock_skew,
                        "pf_mix2": 0.85,
                        "fast_calib": 0,
                        "save_telemetry": "speckle",
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return rdir

    r1 = _make_run("sim_skew_0", 0.0, extra_bench=True)
    r2 = _make_run("sim_skew_125", 125.0)
    site_dir = tmp_path / "web_site"
    script = repo_root / "scripts" / "build-ao-web-report.py"
    for rdir, slug in ((r1, "sim_skew_0"), (r2, "sim_skew_125")):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(rdir),
                "--site-dir",
                str(site_dir),
                "--slug",
                slug,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    ref_path = pub / "reference" / "index.html"
    assert ref_path.is_file()
    ref_html = ref_path.read_text(encoding="utf-8")
    assert 'id="ref-panel-bench"' in ref_html
    assert 'id="ref-panel-fps"' in ref_html
    assert 'id="ref-panel-cli"' in ref_html
    assert 'id="opt-bench-pyrwfs-mod_rad"' in ref_html
    assert 'id="opt-bench-bench-oversample"' in ref_html
    assert 'id="opt-fps-cacaosim-wfstat-trig_beam"' in ref_html
    assert 'id="opt-fps-milkatmturb-mkwfs-fresnel"' in ref_html
    assert 'id="opt-cli-run-ao3k-scexao-sh-pf-mix2"' in ref_html
    assert 'id="opt-cli-cacaoloop-env-cacao_pf_mode"' in ref_html
    assert "../sim_skew_0/config.html" in ref_html

    idx_js = (pub / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    assert idx_js.startswith("window.CACAO_SEARCH_INDEX=")
    idx_items = json.loads(idx_js[len("window.CACAO_SEARCH_INDEX=") :].rstrip(";\n"))
    paths = {it["path"] for it in idx_items}
    assert "reference/index.html" in paths
    assert "reference/index.html#opt-bench-pyrwfs-mod_rad" in paths
    assert "reference/index.html#opt-fps-milkatmturb-mkwfs-fresnel" in paths

    cfg_html = (pub / "sim_skew_0" / "config.html").read_text(encoding="utf-8")
    # 21 keys in [pyrwfs.vis] + rng_seed (22nd key) must ALL appear (no [:14] truncation)
    assert "rng_seed" in cfg_html
    assert "4242" in cfg_html
    assert "../reference/index.html#opt-bench-pyrwfs-mod_rad" in cfg_html
    assert "opt-nondefault" in cfg_html
    assert 'id="bench-flat-table"' in cfg_html
    assert 'id="resolved-runner-options"' in cfg_html
    assert "--clock-skew-us" in cfg_html

    htr_html = (pub / "sim_skew_0" / "how_to_run.html").read_text(encoding="utf-8")
    assert 'class="adv-customizer"' in htr_html
    assert 'id="howtorun-adv-specs"' in htr_html
    assert "../reference/index.html#opt-cli-run-ao3k-scexao-sh-seeing" in htr_html
    assert 'id="cust-adv-clock_skew_us"' in htr_html

    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")
    assert "Clock Skew" in sims_html
    assert "125 us" in sims_html

    # Verify /algorithms/ catalog, 2D matrix, per-entry webpages, and exclusion of 4-LGS/LTAO
    algos_idx = pub / "algorithms" / "index.html"
    assert algos_idx.is_file()
    algos_html = algos_idx.read_text(encoding="utf-8")
    assert 'id="algo-catalog-table"' in algos_html
    assert 'id="algo-matrix-table"' in algos_html
    assert 'id="algo-pipeline-board"' in algos_html
    assert 'id="algo-outline-legend"' in algos_html
    assert 'id="algo-pipe-svg"' not in algos_html
    assert 'data-pipe-code="EOF/BASE"' in algos_html
    assert 'data-pipe-code="EOF/WIND"' in algos_html
    assert 'href="./eof/index.html"' in algos_html
    assert 'href="./eof/index.html#opt-eof-wind"' in algos_html
    assert 'href="./psol/index.html#opt-psol-mimo"' in algos_html
    assert 'href="./og-poke/index.html"' in algos_html
    assert 'href="./2wfs-live/index.html"' in algos_html
    assert 'href="./mopt/index.html"' in algos_html
    assert 'href="./mopt/index.html#opt-mopt-faint"' in algos_html
    assert 'data-pipe-code="MOPT"' in algos_html
    assert "4-LGS" not in algos_html
    assert "LTAO" not in algos_html
    assert "algorithms/index.html" in paths
    assert "algorithms/eof/index.html" in paths
    assert "algorithms/eof/index.html#opt-eof-wind" in paths
    assert "algorithms/mopt/index.html" in paths
    assert "algorithms/mopt/index.html#opt-mopt-live" in paths

    eof_page = pub / "algorithms" / "eof" / "index.html"
    assert eof_page.is_file()
    eof_html = eof_page.read_text(encoding="utf-8")
    assert 'id="opt-eof-wind"' in eof_html
    assert 'id="algo-detail-flow"' in eof_html
    assert 'id="algo-detail-flow-svg"' not in eof_html
    assert "pipe-rel-up" in eof_html
    assert 'href="../wind/index.html"' in eof_html
    assert 'href="../../reference/index.html#opt-cli-run-ao3k-scexao-sh-pf-zoh-ridge"' in eof_html
    assert 'href="../index.html"' in eof_html
    assert (pub / "algorithms" / "3drm-fact" / "index.html").is_file()
    assert (pub / "algorithms" / "og-poke" / "index.html").is_file()
    assert (pub / "algorithms" / "2wfs-live" / "index.html").is_file()
    mopt_page = pub / "algorithms" / "mopt" / "index.html"
    assert mopt_page.is_file()
    mopt_html = mopt_page.read_text(encoding="utf-8")
    assert 'id="opt-mopt-live"' in mopt_html
    assert 'id="opt-mopt-faint"' in mopt_html
    assert 'href="../int/index.html"' in mopt_html
    assert 'href="../psol/index.html"' in mopt_html
    assert "AOloopControl/modalopt.c" in mopt_html
    assert not (pub / "algorithms" / "ltao").exists()

    # Pipeline Map: algorithmic choices (Sim top -> Calib Offline/Online -> Control -> Diag)
    assert 'id="algo-sim-strip"' in algos_html
    assert 'id="algo-group-calibration"' in algos_html
    assert 'id="algo-sub-offline"' in algos_html
    assert 'id="algo-sub-online"' in algos_html
    assert 'id="algo-group-control"' in algos_html
    assert 'id="algo-diag-strip"' in algos_html
    pos_sim = algos_html.index('id="algo-sim-strip"')
    pos_cal = algos_html.index('id="algo-group-calibration"')
    pos_ctrl = algos_html.index('id="algo-group-control"')
    pos_diag = algos_html.index('id="algo-diag-strip"')
    assert pos_sim < pos_cal < pos_ctrl < pos_diag

    sim_strip_html = algos_html[pos_sim:pos_cal]
    offline_html = algos_html.split('id="algo-sub-offline"', 1)[1].split('id="algo-sub-online"', 1)[
        0
    ]
    online_html = algos_html.split('id="algo-sub-online"', 1)[1].split(
        'id="algo-group-control"', 1
    )[0]
    control_html = algos_html[pos_ctrl:pos_diag]
    diag_html = algos_html[pos_diag:].split('id="algo-pipe-graph-data"', 1)[0]

    assert 'data-pipe-stage="stg1"' in sim_strip_html
    assert 'data-pipe-stage="stg2"' in sim_strip_html
    assert 'data-pipe-stage="stg3"' in sim_strip_html
    assert 'data-pipe-code="SIM/FUSED"' in sim_strip_html
    assert 'data-pipe-code="SIM/MOD"' in sim_strip_html
    assert 'data-pipe-code="SIM/PLATE"' in sim_strip_html
    assert 'data-pipe-code="SIM/IDEAL"' in sim_strip_html
    assert 'data-pipe-code="SIM/WROT"' in sim_strip_html
    assert 'data-pipe-code="WFS/MOD"' in sim_strip_html
    assert 'data-pipe-code="WFS/UNMOD"' in sim_strip_html
    assert 'id="algo-pipe-profile"' in algos_html
    assert 'data-pipe-code="RM/FAST"' in offline_html
    assert 'data-pipe-code="RM/HAD"' in offline_html
    assert 'data-pipe-code="3DRM/DIAG"' in offline_html
    assert 'data-pipe-code="3DRM/MIMO"' in offline_html
    assert 'data-pipe-code="OG/POKE"' in online_html
    assert 'data-pipe-code="2WFS/IV"' in online_html
    assert 'data-pipe-code="MOPT"' in online_html
    assert 'data-pipe-code="INT/LEAK"' in control_html
    assert 'data-pipe-code="INT/MGAIN"' in control_html
    assert 'data-pipe-code="PSOL/2TAP"' in control_html
    assert 'data-pipe-code="PSOL/MIMO"' in control_html
    assert 'data-pipe-code="PF/AR"' in control_html
    assert 'data-pipe-code="EOF/BASE"' in control_html
    assert 'data-pipe-code="EOF/WIND"' in control_html
    assert 'data-pipe-code="EOF/FX"' in control_html
    assert 'data-pipe-code="SL/GLOBAL"' in control_html
    assert 'data-pipe-code="SL/CLUST"' in control_html
    assert 'data-pipe-code="CMODES/ROT"' in control_html
    assert 'data-pipe-code="CMODES/NOTCH"' in control_html
    assert 'data-pipe-code="DM/MR"' in control_html
    assert 'data-pipe-code="WFS/SLOW"' in sim_strip_html
    assert 'id="algo-pipe-guidance"' in algos_html
    assert 'id="architecture-synthesis"' in algos_html
    assert 'id="algorithm-summary"' in algos_html
    assert 'id="algo-pipe-preset-select"' in algos_html
    assert 'id="algo-pipe-depth-select"' in algos_html
    assert 'id="algo-role-select"' in algos_html
    assert 'id="algo-stage-select"' in algos_html
    assert 'id="algo-trace-select"' in algos_html
    assert 'class="algo-ctrl-select"' in algos_html
    assert 'class="algo-lock-reason hidden"' in algos_html
    assert 'role="switch"' in algos_html
    assert algos_html.count('<select class="algo-ctrl-select"') >= 12
    assert (pub / "algorithms" / "selflearn" / "index.html").is_file()
    assert (pub / "algorithms" / "cmodes" / "index.html").is_file()
    assert (pub / "algorithms" / "mrdm" / "index.html").is_file()
    assert 'data-pipe-code="WHITE/RT"' in diag_html
    assert 'data-pipe-code="TLM/SYNC"' in diag_html
    assert "data-pipe-pin" not in algos_html

    pipe_json_txt = algos_html.split('id="algo-pipe-graph-data">', 1)[1].split("</script>", 1)[0]
    pipe_graph = json.loads(pipe_json_txt)
    assert "EOF/BASE" in pipe_graph["PF/AR"]["excl"]
    assert "PF/AR" in pipe_graph["EOF/BASE"]["excl"]
    assert "EOF/FX" in pipe_graph["EOF/WIND"]["excl"]
    assert "EOF/WIND" in pipe_graph["EOF/FX"]["excl"]
    assert "PSOL/MIMO" in pipe_graph["PSOL/2TAP"]["excl"]
    assert "RM/HAD" in pipe_graph["RM/FAST"]["excl"]
    assert pipe_graph["2WFS/IV"]["stage_req"] == {"mode": "all", "stages": ["stg1", "stg2"]}
    assert pipe_graph["ZPO/OG"]["stage_req"] == {"mode": "all", "stages": ["stg2", "stg3"]}

    # Verify exact physical constraints across canonical present & future AO simulations
    sys.path.insert(0, str(repo_root / "scripts"))
    from report_site.extractors.algorithms_catalog import validate_pipeline_selection

    valid_sims = [
        # 1. Pure integrator without PSOL or MLAT (fused fast calib, single stage)
        (
            {"stg1"},
            {"SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD", "RM/FAST", "INT/LEAK", "TLM/SYNC"},
        ),
        # 2. ao3k_scexao_lowfs_open (2-stage integrator + telemetry)
        (
            {"stg1", "stg2"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD",
                "MLAT", "RM/FAST", "SRM", "INT/MGAIN", "PSOL/2TAP",
                "TLM/SYNC", "TLM/OPT", "TLM/PSFR",
            },
        ),
        # 3. ao3k_scexao_lowfs_closed + AR predictive + post-loop 2WFS1DM
        (
            {"stg1", "stg2", "stg3"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD",
                "MLAT", "RM/FAST", "RM/DIR", "INT/MGAIN", "PSOL/2TAP",
                "PF/AR", "ZPO/FIX", "TLM/SYNC", "TLM/OPT", "TLM/PSFR", "2WFS/POST",
            },
        ),
        # 4. Phases 1-5 Wind-Switch Rescue + unmodulated PyWFS full stack
        (
            {"stg1", "stg2", "stg3"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/WROT", "WFS/UNMOD",
                "MLAT", "RM/FAST", "RM/DIR", "3DRM/MIMO", "SRM",
                "OG/POKE", "2WFS/IV", "WIND",
                "INT/MGAIN", "PSOL/MIMO", "EOF/BASE", "EOF/ZOH", "EOF/WIND",
                "PRESH/4K", "ZPO/OG", "OFFL/2TO1",
                "WHITE/RT", "WHITE/OOS", "TLM/SYNC", "TLM/OPT", "TLM/PSFR", "2WFS/POST",
            },
        ),
        # 5. Standalone Stage-2 SCExAO with OG/POKE + MOPT + HESS/CORO (no Stage 1)
        (
            {"stg2"},
            {
                "SIM/FUSED", "SIM/IDEAL", "SIM/TURB", "WFS/UNMOD",
                "MLAT", "RM/FAST", "3DRM/DIAG", "OG/POKE", "MOPT",
                "INT/LEAK", "PSOL/DIAG", "WHITE/RT", "TLM/SYNC", "HESS/CORO",
            },
        ),
        # 6. Modular bench real-time Hadamard RM + pure integrator + whiteness (no PSOL)
        (
            {"stg1", "stg2"},
            {
                "SIM/MOD", "SIM/PLATE", "SIM/TURB", "WFS/MOD",
                "MLAT", "RM/HAD", "INT/MGAIN", "2WFS/IV", "OFFL/2TO1", "WHITE/RT",
            },
        ),
        # 7. Standalone Stage-3 LLOWFS with MOPT
        (
            {"stg3"},
            {
                "SIM/FUSED", "SIM/IDEAL", "SIM/TURB", "WFS/MOD",
                "MLAT", "RM/DIR", "INT/LEAK", "PSOL/2TAP", "MOPT", "WHITE/RT",
            },
        ),
        # 8. Unshaped plate DM Filtered-X EOF (no PRESH/4K, no EOF/WIND)
        (
            {"stg1", "stg2"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD",
                "RM/FAST", "3DRM/MIMO", "INT/MGAIN", "PSOL/MIMO", "EOF/BASE", "EOF/FX",
                "WHITE/RT", "WHITE/OOS",
            },
        ),
        # 9. Full Decoupled Architecture: Block-EOF + Cascaded Self-Learning + Inner Modes + Pre-Shaper
        (
            {"stg1", "stg2", "stg3"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD",
                "MLAT", "RM/FAST", "RM/DIR", "3DRM/MIMO", "OG/POKE", "2WFS/IV", "WIND",
                "INT/MGAIN", "PSOL/MIMO", "EOF/BASE", "EOF/ZOH", "EOF/WIND",
                "SL/GLOBAL", "SL/CLUST", "CMODES/ROT", "CMODES/NOTCH",
                "PRESH/4K", "ZPO/OG", "OFFL/2TO1", "WHITE/RT", "WHITE/OOS",
            },
        ),
        # 10. Faint-Star m=10 Slow-WFS (250 Hz) + Block-EOF + Multi-Rate 1 kHz DM + Plate Pre-Shaper
        (
            {"stg1", "stg2"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD", "WFS/SLOW",
                "MLAT", "RM/FAST", "3DRM/MIMO", "WIND",
                "INT/MGAIN", "PSOL/MIMO", "EOF/BASE", "EOF/ZOH", "EOF/WIND",
                "DM/MR", "PRESH/4K", "WHITE/RT", "WHITE/OOS",
            },
        ),
    ]
    for st_set, sel_set in valid_sims:
        errs = validate_pipeline_selection(st_set, sel_set)
        assert not errs, f"Valid simulation failed constraints: {errs}"

    # Verify every UI preset in _PIPELINE_PRESETS satisfies all pipeline constraints
    from report_site.pages.algorithms import _PIPELINE_PRESETS

    for pid, _plbl, pcodes in _PIPELINE_PRESETS:
        pst: set[str] = set()
        for c in pcodes:
            sr = pipe_graph[c]["stage_req"]
            if sr["mode"] == "all":
                pst.update(sr["stages"])
        if not pst:
            pst.add("stg1")
        perrs = validate_pipeline_selection(pst, set(pcodes))
        assert not perrs, f"Preset {pid!r} failed constraints: {perrs}"

    invalid_sims = [
        # Standalone self-learning without Block-EOF is strictly forbidden
        (
            {"stg1"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD",
                "MLAT", "RM/FAST", "INT/MGAIN", "PSOL/2TAP", "SL/GLOBAL",
            },
        ),
        # Clustered self-learning requires Global Online Adaptive Filter + Block-EOF
        (
            {"stg1"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD",
                "MLAT", "RM/FAST", "INT/MGAIN", "PSOL/2TAP", "EOF/BASE", "SL/CLUST",
            },
        ),
        # Inner AR(48) vibration notch requires inner basis rotation Q
        (
            {"stg1"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD",
                "MLAT", "RM/FAST", "INT/MGAIN", "CMODES/NOTCH",
            },
        ),
        # Multi-rate DM pacing requires Block-EOF velocity channel (EOF/BASE)
        (
            {"stg1"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD", "WFS/SLOW",
                "MLAT", "RM/FAST", "INT/MGAIN", "PSOL/2TAP", "DM/MR",
            },
        ),
        # RM/FAST impossible under SIM/MOD
        ({"stg1"}, {"SIM/MOD", "SIM/PLATE", "SIM/TURB", "WFS/MOD", "RM/FAST"}),
        # PRESH/4K impossible under SIM/IDEAL
        (
            {"stg1"},
            {"SIM/FUSED", "SIM/IDEAL", "SIM/TURB", "WFS/MOD", "RM/FAST", "3DRM/MIMO", "PRESH/4K"},
        ),
        # PSOL/DIAG impossible without INT/*
        (
            {"stg1"},
            {"SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD", "RM/FAST", "3DRM/DIAG", "PSOL/DIAG"},
        ),
        # EOF/WIND and EOF/FX mutually exclusive
        (
            {"stg1"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD",
                "RM/FAST", "3DRM/MIMO", "WIND", "INT/MGAIN", "PSOL/MIMO",
                "EOF/BASE", "EOF/WIND", "EOF/FX",
            },
        ),
        # ZPO/OG impossible without 2WFS/*
        (
            {"stg2", "stg3"},
            {
                "SIM/FUSED", "SIM/IDEAL", "SIM/TURB", "WFS/MOD",
                "MLAT", "RM/FAST", "RM/DIR", "INT/MGAIN", "ZPO/OG",
            },
        ),
        # Stage-3 RM/DIR alone cannot unlock Stage-1/2 EOF/BASE
        (
            {"stg1", "stg3"},
            {
                "SIM/FUSED", "SIM/PLATE", "SIM/TURB", "WFS/MOD",
                "MLAT", "RM/DIR", "INT/LEAK", "PSOL/2TAP", "EOF/BASE",
            },
        ),
    ]
    for st_set, sel_set in invalid_sims:
        assert validate_pipeline_selection(st_set, sel_set), (
            f"Invalid simulation unexpectedly passed: {st_set}, {sel_set}"
        )

    exp_css = (pub / "assets" / "css" / "explorers.css").read_text(encoding="utf-8")
    assert ".algo-pipe-workspace .algo-pipe-card .pipe-rel-ribbon" in exp_css
    assert "position: absolute;" in exp_css
    focus_blk = exp_css.split(".algo-pipe-card.pipe-focus {", 1)[1].split("}", 1)[0]
    hover_blk = exp_css.split(".algo-pipe-card:hover {", 1)[1].split("}", 1)[0]
    assert "outline: 3px solid var(--accent);" in focus_blk
    assert "border:" not in focus_blk
    assert "transform:" not in hover_blk

    # Verify zero inline <style> tags and zero broken relative links across all pages
    for html_file in pub.rglob("*.html"):
        chk = _Checker()
        chk.feed(html_file.read_text(encoding="utf-8"))
        assert not chk.has_style, f"Inline <style> found in {html_file}"
        for raw_href in chk.hrefs:
            if raw_href.startswith(("http://", "https://", "#", "mailto:", "data:")):
                continue
            target = raw_href.split("#", 1)[0].split("?", 1)[0]
            if not target:
                continue
            resolved = (html_file.parent / target).resolve()
            assert resolved.exists(), f"Broken link {raw_href!r} in {html_file}"


def test_simulations_ordered_by_date_with_date_column(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify simulations default to newest-first date ordering with a Sim Date (UTC) column."""
    import re

    site_dir = tmp_path / "web_site"
    script = repo_root / "scripts" / "build-ao-web-report.py"

    # 1. Oldest run: baseline (LLOWFS open), timestamp from wf_stats.json mtime (2026-11-18 17:58)
    #    even though ao3k_scexao_metrics.json was replotted later (2026-11-22 10:00).
    r_old = tmp_path / "sim_baseline_old"
    _create_synthetic_report(r_old)
    (r_old / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 0.60, "physical_time_s": 5.0},
                "coronagraph_metrics": {"llowfs": {"enabled_closed_loop": False}},
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.72}},
                    "nir": {"final": {"strehl_peak": 0.91}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    wf_old = r_old / "wf_stats.json"
    wf_old.write_text('{"n_frames": 100}\n', encoding="utf-8")
    os.utime(wf_old, (1795024710, 1795024710))  # 2026-11-18 17:58:30 UTC
    os.utime(r_old / "ao3k_scexao_metrics.json", (1795341600, 1795341600))  # 2026-11-22 10:00 UTC

    # 2. Middle run: predictive AR(8), timestamp from wf_stats.json mtime (2026-11-19 08:30).
    r_mid = tmp_path / "sim_pred_mid"
    _create_synthetic_report(r_mid)
    (r_mid / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 0.60, "physical_time_s": 5.0},
                "coronagraph_metrics": {"llowfs": {"enabled_closed_loop": True}},
                "predictive_control": {"enabled": True, "pf_mode": "ar", "pf_order": 8},
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.80}},
                    "nir": {"final": {"strehl_peak": 0.95}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    wf_mid = r_mid / "wf_stats.json"
    wf_mid.write_text('{"n_frames": 100}\n', encoding="utf-8")
    os.utime(wf_mid, (1795077000, 1795077000))  # 2026-11-19 08:30:00 UTC

    # 3. Newest run: explicit simulation_utc in run_options.json (2026-11-24 21:46:28 UTC)
    #    overrides older wf_stats.json mtime.
    r_new = tmp_path / "sim_latest_eof"
    _create_synthetic_report(r_new)
    (r_new / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 0.80, "physical_time_s": 10.0},
                "coronagraph_metrics": {"llowfs": {"enabled_closed_loop": True}},
                "predictive_control": {
                    "enabled": True,
                    "pf_mode": "eof",
                    "pf_blocksize": 32,
                    "pf_order": 32,
                },
                "calib_2wfs1dm": {"enabled": True},
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.68}},
                    "nir": {"final": {"strehl_peak": 0.92}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    wf_new = r_new / "wf_stats.json"
    wf_new.write_text('{"n_frames": 100}\n', encoding="utf-8")
    os.utime(wf_new, (1794900000, 1794900000))  # intentionally older mtime
    (r_new / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runner": "sim-ao3k-scexao.milk",
                "simulation_utc": "2026-11-24T21:46:28Z",
                "options": {"seeing": 0.8, "phys_time": 10.0, "wfs2_mod_rad": 3.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Stage in non-chronological order to ensure sorting is driven strictly by simulation date.
    for rdir, slug in (
        (r_mid, "sim_pred_mid"),
        (r_old, "sim_baseline_old"),
        (r_new, "sim_latest_eof"),
    ):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(rdir),
                "--site-dir",
                str(site_dir),
                "--slug",
                slug,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")
    assert '<th class="sort-desc" style="text-align: left;">Sim Date (UTC)</th>' in sims_html
    assert 'data-sort-val="2026-11-24T21:46:28Z"' in sims_html
    assert "<code>2026-11-24 21:46</code>" in sims_html
    assert 'data-sort-val="2026-11-19T08:30:00Z"' in sims_html
    assert "<code>2026-11-19 08:30</code>" in sims_html
    assert 'data-sort-val="2026-11-18T17:58:30Z"' in sims_html
    assert "<code>2026-11-18 17:58</code>" in sims_html

    row_slugs = re.findall(r'class="sim-cmp-cb" value="([^"]+)"', sims_html)
    assert row_slugs == ["sim_latest_eof", "sim_pred_mid", "sim_baseline_old"]

    # Verify report_meta.json persisted simulation_utc and did not use replotted metrics mtime.
    old_meta = json.loads((pub / "sim_baseline_old" / "report_meta.json").read_text("utf-8"))
    assert old_meta["simulation_utc"] == "2026-11-18 17:58 UTC"
    assert old_meta["simulation_iso"] == "2026-11-18T17:58:30Z"

    # Verify legacy report_meta.json without simulation_utc still backfills cleanly on index build.
    legacy_meta_p = pub / "sim_pred_mid" / "report_meta.json"
    legacy_meta = json.loads(legacy_meta_p.read_text("utf-8"))
    for k in ("simulation_utc", "simulation_iso", "simulation_epoch"):
        legacy_meta.pop(k, None)
    legacy_meta_p.write_text(json.dumps(legacy_meta, indent=2) + "\n", encoding="utf-8")

    sys.path.insert(0, str(repo_root / "scripts"))
    from report_site.builder import write_root_indices_and_firebase

    write_root_indices_and_firebase(site_dir, None, None)
    sims_html_2 = (pub / "simulations" / "index.html").read_text(encoding="utf-8")
    row_slugs_2 = re.findall(r'class="sim-cmp-cb" value="([^"]+)"', sims_html_2)
    assert row_slugs_2 == ["sim_latest_eof", "sim_pred_mid", "sim_baseline_old"]
    assert "<code>2026-11-19 08:30</code>" in sims_html_2

    # Verify common.js guards ISO date strings from numeric year-only parsing and reads data-sort-val.
    common_js = (pub / "assets" / "js" / "common.js").read_text(encoding="utf-8")
    assert r"/^\d{4}-\d{2}-\d{2}/.test(s)" in common_js
    assert 'getAttribute("data-sort-val")' in common_js


def test_optical_explorer_wfe_ctrl_mode_breakdown(tmp_path: Path) -> None:
    """Verify WFE Time Series extracts both exact per-frame and snapshot-calibrated modal splits."""
    import sys as _sys

    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    if str(scripts_dir) not in _sys.path:
        _sys.path.insert(0, str(scripts_dir))
    from report_site.extractors.optical import extract_optical_explorer_data
    from report_site.builder import build_site

    # Case 1: exact per-frame 11-column wf_timeseries.csv
    d_exact = tmp_path / "exact_sim"
    _create_synthetic_report(d_exact)
    (d_exact / "wf_timeseries.csv").write_text(
        "frame,t_phys_s,rms_raw_nm,rms_stg1_nm,rms_final_nm,"
        "rms_raw_in_nm,rms_raw_out_nm,rms_stg1_in_nm,rms_stg1_out_nm,"
        "rms_final_in_nm,rms_final_out_nm\n"
        "1,0.0005,1000.0,100.0,50.0,998.9,46.0,60.0,80.0,30.0,40.0\n"
        "2,0.0010,1010.0,95.0,48.0,1008.9,47.0,55.0,77.5,28.0,39.0\n",
        encoding="utf-8",
    )
    (d_exact / "wf_stats.json").write_text(
        json.dumps(
            {
                "control_modes": {
                    "stg1_cm_modes": 340,
                    "stg2_cm_modes": 1059,
                    "stg1_basis_rank": 340,
                    "final_basis_rank": 1059,
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    site_dir = tmp_path / "_site"
    build_site(d_exact, site_dir, "exact_sim")
    opt_html = (site_dir / "public" / "exact_sim" / "optical.html").read_text(encoding="utf-8")
    assert 'id="opt-legend"' in opt_html
    assert '"rms_stg1_in_nm":[60.0,55.0]' in opt_html
    assert '"rms_stg1_out_nm":[80.0,77.5]' in opt_html
    assert '"source":"exact_per_frame"' in opt_html
    assert '"stg1_modes":340' in opt_html
    js_src = (site_dir / "public" / "assets" / "js" / "optical_explorer.js").read_text(
        encoding="utf-8"
    )
    assert "Within Ctrl Modes" in js_src
    assert "Outside Ctrl Modes" in js_src

    # Case 2: legacy 5-column wf_timeseries.csv + wf_ctrl_breakdown.json snapshot calibration
    d_snap = tmp_path / "snap_sim"
    _create_synthetic_report(d_snap)
    (d_snap / "wf_timeseries.csv").write_text(
        "frame,t_phys_s,rms_raw_nm,rms_stg1_nm,rms_final_nm\n"
        "1,1.0,1000.0,100.0,50.0\n"
        "2,3.0,900.0,90.0,50.0\n",
        encoding="utf-8",
    )
    (d_snap / "wf_ctrl_breakdown.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": "snapshot_calibrated",
                "stg1_cm_modes": 340,
                "stg2_cm_modes": 1059,
                "stg1_basis_rank": 340,
                "final_basis_rank": 1069,
                "planes": {
                    "raw": {"out_rms_nm": 45.0, "samples": [{"t_phys_s": 1.0, "out_nm": 45.0}]},
                    "stg1": {
                        "out_rms_nm": 80.0,
                        "samples": [
                            {"t_phys_s": 1.0, "out_nm": 80.0},
                            {"t_phys_s": 3.0, "out_nm": 72.0},
                        ],
                    },
                    "final": {"out_rms_nm": 40.0, "samples": [{"t_phys_s": 1.0, "out_nm": 40.0}]},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ex = extract_optical_explorer_data(d_snap, {})
    wf = ex["wf_timeseries"]
    assert wf["ctrl_meta"]["source"] == "snapshot_calibrated"
    assert abs(wf["rms_stg1_in_nm"][0] - 60.0) < 1e-3
    assert abs(wf["rms_stg1_out_nm"][0] - 80.0) < 1e-3
    assert abs(wf["rms_stg1_in_nm"][1] - 54.0) < 1e-3
    assert abs(wf["rms_final_in_nm"][0] - 30.0) < 1e-3
    assert abs(wf["rms_final_out_nm"][0] - 40.0) < 1e-3


def test_default_turbulence_model_page_and_per_sim_diffs(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify /turbulence/index.html, visuals, and per-sim diff linking across all regimes."""
    from html.parser import HTMLParser

    site_dir = tmp_path / "web_site"
    script = repo_root / "scripts" / "build-ao-web-report.py"

    # 1. Exact default model run (0.80" seeing, 500 nm thermal petaling, all perturbations ON)
    r_def = tmp_path / "sim_turb_default"
    _create_synthetic_report(r_def)
    (r_def / "perturb_summary_2x2.png").write_bytes(TINY_PNG)
    (r_def / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "options": {
                    "seeing": 0.8,
                    "wind_var": 1,
                    "wind_var_scale": 1.0,
                    "wind_burst": 1,
                    "wind_burst_scale": 1.0,
                    "vib_enable": 1,
                    "vib_rms_nm": 45.0,
                    "petal_enable": 1,
                    "petal_rms_nm": 1000.0,
                    "petal_tau_s": 3.0,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    def_metrics = json.loads((r_def / "ao3k_scexao_metrics.json").read_text(encoding="utf-8"))
    def_metrics["star_and_atmosphere"]["seeing_arcsec_500nm"] = 0.80
    def_metrics["timeseries_metrics"] = {
        "perturbations": {
            "wind_active": True,
            "burst_active": True,
            "vib_active": True,
            "petal_active": True,
            "wind_scale_min": 0.79,
            "wind_scale_mean": 1.06,
            "wind_scale_max": 1.88,
            "wind_deg_min": -18.5,
            "wind_deg_max": 21.0,
            "burst_peak": 0.96,
            "burst_frac_pct": 29.0,
            "cn2_scale_max": 1.28,
            "vib_rms_nm_quad": 44.6,
            "petal_rms_nm_mean": 964.0,
            "petal_ptv_nm_max": 3240.0,
        }
    }
    (r_def / "ao3k_scexao_metrics.json").write_text(
        json.dumps(def_metrics) + "\n", encoding="utf-8"
    )

    # 2. Custom run: seeing 0.60" (0.75x), wind speed 2x, petaling OFF, vib 90 nm, wind switch
    r_cust = tmp_path / "sim_turb_custom"
    _create_synthetic_report(r_cust)
    cust_metrics = json.loads((r_cust / "ao3k_scexao_metrics.json").read_text(encoding="utf-8"))
    cust_metrics["star_and_atmosphere"]["seeing_arcsec_500nm"] = 0.60
    (r_cust / "ao3k_scexao_metrics.json").write_text(
        json.dumps(cust_metrics) + "\n", encoding="utf-8"
    )
    (r_cust / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "options": {
                    "seeing": 0.6,
                    "wind_speed_scale": 2.0,
                    "wind_var": 1,
                    "wind_var_scale": 1.0,
                    "wind_burst": 1,
                    "wind_burst_scale": 1.0,
                    "vib_enable": 1,
                    "vib_rms_nm": 90.0,
                    "petal_enable": 0,
                    "petal_rms_nm": 1000.0,
                    "petal_tau_s": 3.0,
                    "wind_switch_sec": 5.0,
                    "wind_switch_deg": 45.0,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # 3. Half-petaling run (0.80" default seeing, 500 nm = 0.50x default petaling)
    r_half = tmp_path / "sim_turb_half_petal"
    _create_synthetic_report(r_half)
    half_metrics = json.loads((r_half / "ao3k_scexao_metrics.json").read_text(encoding="utf-8"))
    half_metrics["star_and_atmosphere"]["seeing_arcsec_500nm"] = 0.80
    (r_half / "ao3k_scexao_metrics.json").write_text(
        json.dumps(half_metrics) + "\n", encoding="utf-8"
    )
    (r_half / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "options": {
                    "seeing": 0.8,
                    "wind_var": 1,
                    "wind_var_scale": 1.0,
                    "wind_burst": 1,
                    "wind_burst_scale": 1.0,
                    "vib_enable": 1,
                    "vib_rms_nm": 45.0,
                    "petal_enable": 1,
                    "petal_rms_nm": 500.0,
                    "petal_tau_s": 3.0,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # 4. Legacy stationary run (no perturbation keys, no perturb_timeseries.csv)
    r_leg = tmp_path / "sim_turb_legacy"
    _create_synthetic_report(r_leg)

    for rdir, slug in (
        (r_def, "sim_turb_default"),
        (r_cust, "sim_turb_custom"),
        (r_half, "sim_turb_half_petal"),
        (r_leg, "sim_turb_legacy"),
    ):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(rdir),
                "--site-dir",
                str(site_dir),
                "--slug",
                slug,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    turb_dir = pub / "turbulence"
    turb_html = (turb_dir / "index.html").read_text(encoding="utf-8")

    # Dedicated turbulence page has all 5 visuals, sections, calculator, and simulation usage table
    expected_pngs = (
        "turb_profile_and_spectrum_2x2.png",
        "turb_wavefront_phase_screens_2x2.png",
        "turb_wind_dynamics_2x2.png",
        "turb_vibrations_2x2.png",
        "turb_petaling_lwe_2x2.png",
    )
    for png in expected_pngs:
        assert (turb_dir / png).is_file(), f"Missing staged visual {png}"
        assert f'src="{png}"' in turb_html
    for sec_id in (
        "parameter-calculator",
        "atmosphere-profile",
        "wind-dynamics",
        "vibrations-model",
        "petaling-model",
        "cli-overrides",
        "simulations-using-model",
    ):
        assert f'id="{sec_id}"' in turb_html
    assert "turbulence_explorer.js" in turb_html
    assert 'id="turb-model-data"' in turb_html
    assert "10.73 cm" in turb_html
    assert "45.0 nm" in turb_html
    assert "1000.0 nm" in turb_html
    assert "sim_turb_default" in turb_html
    assert "sim_turb_custom" in turb_html
    assert "sim_turb_half_petal" in turb_html
    assert "sim_turb_legacy" in turb_html

    # Search index includes /turbulence/index.html and sub-sections
    search_js = (pub / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    assert "turbulence/index.html" in search_js
    assert "turbulence/index.html#petaling-model" in search_js
    assert "turbulence/index.html#vibrations-model" in search_js

    # Default run links to /turbulence/index.html and reports default match + realized telemetry
    for page in ("index.html", "config.html", "optical.html", "how_to_run.html"):
        txt = (pub / "sim_turb_default" / page).read_text(encoding="utf-8")
        assert "../turbulence/index.html" in txt
        assert "Matches Default Model" in txt
    def_ov = (pub / "sim_turb_default" / "index.html").read_text(encoding="utf-8")
    assert "Realized Vib 44.6 nm RMS" in def_ov
    assert "Realized Petaling 964 nm mean" in def_ov
    assert 'href="perturb_summary_2x2.png"' in def_ov

    # Custom run clearly explains every changed parameter across Overview, Config, and Optical
    for page in ("index.html", "config.html", "optical.html"):
        txt = (pub / "sim_turb_custom" / page).read_text(encoding="utf-8")
        assert "../turbulence/index.html" in txt
        assert "Modified from Default" in txt
        assert "0.75x default" in txt
        assert "2x default" in txt
        assert "Additional thermally induced island petaling / LWE turned OFF" in txt
        assert "90.0 nm" in txt
        assert "+45 deg" in txt

    # Half-petaling run clearly explains 500 nm = 0.50x default vs 1000 nm
    half_ov = (pub / "sim_turb_half_petal" / "index.html").read_text(encoding="utf-8")
    assert "Modified from Default (1 change)" in half_ov
    assert "0.50x default" in half_ov
    assert "vs default 1000 nm" in half_ov

    # Legacy run explicitly notes stationary frozen-flow with perturbations OFF
    leg_ov = (pub / "sim_turb_legacy" / "index.html").read_text(encoding="utf-8")
    assert "../turbulence/index.html" in leg_ov
    assert "Stationary Frozen-Flow" in leg_ov
    assert "turned OFF" in leg_ov

    # Simulations catalog & Front page both link to /turbulence/index.html with status pills
    front_html = (pub / "index.html").read_text(encoding="utf-8")
    assert "./turbulence/index.html" in front_html
    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")
    assert "../turbulence/index.html" in sims_html
    assert "Default model" in sims_html
    assert "Speed 2x" in sims_html
    assert "Petal 500 nm (0.50x default)" in sims_html
    assert 'Seeing 0.60&quot; · perturb OFF' in sims_html or 'Seeing 0.60" · perturb OFF' in sims_html

    # Zero broken local links and zero inline <style> across the entire generated site
    class _LinkCheck(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.has_style = False
            self.refs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "style":
                self.has_style = True
            for k, v in attrs:
                if k in ("href", "src") and v:
                    self.refs.append(v)

    for html_file in sorted(pub.rglob("*.html")):
        chk = _LinkCheck()
        chk.feed(html_file.read_text(encoding="utf-8"))
        assert not chk.has_style, f"Inline <style> found in {html_file}"
        for raw in chk.refs:
            if raw.startswith(("http://", "https://", "#", "mailto:", "data:")):
                continue
            target = raw.split("#", 1)[0].split("?", 1)[0]
            if not target:
                continue
            assert (html_file.parent / target).resolve().exists(), (
                f"Broken link {raw!r} in {html_file}"
            )


def test_predictive_control_guide_and_cacao_fps_reference(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify /predictive-control/index.html and CACAO predictive FPS extraction."""
    from html.parser import HTMLParser

    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from report_site.extractors import build_options_catalog

    opt_cat = build_options_catalog()
    counts = opt_cat["counts"]
    assert counts["cacao_units"] == 22
    assert counts["mltools_units"] == 6
    unit_keys = {(u["package"], u["unit"]) for u in opt_cat["fps_units"]}
    for uname in (
        "mkARPF",
        "applyARPF",
        "mkEOFPF",
        "applyEOFPF",
        "selflearn",
        "modalfilter",
        "modalwhite",
        "modalbudget",
        "modalopt",
        "modalog",
        "dmpreshaper",
        "mvalpacer",
        "mkdmmodes",
        "pyWFSfft",
        "pyWFSfftcal",
        "pyWFStlm",
        "dmpsfacq",
        "dmpsfcal",
        "dmpsfstrobharm",
        "dmpsfvibfit",
    ):
        assert ("cacao", uname) in unit_keys, f"Missing cacao FPS unit {uname}"
    for mname in ("windlayers", "cmodes", "pfvalid", "sysid", "aoopt", "psfrecon"):
        assert ("milk-mltools", mname) in unit_keys, f"Missing milk-mltools FPS unit {mname}"

    site_dir = tmp_path / "web_site"
    rep_dir = tmp_path / "sim_pc_check"
    _create_synthetic_report(rep_dir)
    script = repo_root / "scripts" / "build-ao-web-report.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(rep_dir),
            "--site-dir",
            str(site_dir),
            "--slug",
            "sim_pc_check",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    pc_html = (pub / "predictive-control" / "index.html").read_text(encoding="utf-8")
    for sec_id in (
        "psol-prerequisite",
        "controller-ladder",
        "diagonal-ar",
        "block-eof",
        "self-learning",
        "setup-workflow",
        "tuning-presets",
        "troubleshooting",
        "deep-dives",
    ):
        assert f'id="{sec_id}"' in pc_html, f"Missing section #{sec_id}"
    assert "mermaid" in pc_html
    assert 'href="../reference/index.html#opt-fps-cacao-mkarpf-pforder"' in pc_html
    assert 'href="../reference/index.html#opt-fps-cacao-mkeofpf-zoh_prior"' in pc_html
    assert 'href="../reference/index.html#opt-fps-cacao-selflearn-shadow"' in pc_html
    assert 'href="../reference/index.html#opt-fps-cacao-modalwhite-out-alert_flags"' in pc_html

    # Verify Options Reference includes cacao package tab & introspected FPS anchors
    ref_html = (pub / "reference" / "index.html").read_text(encoding="utf-8")
    assert 'data-ref-pkg="cacao"' in ref_html
    assert 'id="opt-fps-cacao-mkeofpf-zoh_prior"' in ref_html
    assert 'id="opt-fps-cacao-selflearn-inbasepf"' in ref_html
    assert 'id="opt-fps-cacao-modalfilter-pf-mixcoeff"' in ref_html

    # Verify SELFLEARN algorithm detail page links CACAO_SELFLEARN_* & FPS anchors cleanly
    sl_html = (pub / "algorithms" / "selflearn" / "index.html").read_text(encoding="utf-8")
    assert "CACAO_SELFLEARN_LAM0" in sl_html
    assert 'href="../../reference/index.html#opt-fps-cacao-selflearn-shadow"' in sl_html
    assert 'href="../../predictive-control/index.html"' in sl_html
    assert "<code>u_total = u_EOF + delta_u_global + delta_u_cluster</code>" in sl_html

    # Verify front page, topic hub, algorithms hub, and search index all link to guide
    assert "./predictive-control/index.html" in (pub / "index.html").read_text(encoding="utf-8")
    assert "../../predictive-control/index.html" in (
        pub / "topics" / "wavefront-control" / "index.html"
    ).read_text(encoding="utf-8")
    assert "../predictive-control/index.html" in (
        pub / "algorithms" / "index.html"
    ).read_text(encoding="utf-8")
    search_js = (pub / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    assert "predictive-control/index.html" in search_js
    assert "predictive-control/index.html#self-learning" in search_js
    assert "predictive-control/index.html#troubleshooting" in search_js

    # Zero inline <style> and zero broken relative links across every generated page
    class _LinkCheck(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.has_style = False
            self.refs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "style":
                self.has_style = True
            for k, v in attrs:
                if k in ("href", "src") and v:
                    self.refs.append(v)

    for html_file in sorted(pub.rglob("*.html")):
        chk = _LinkCheck()
        chk.feed(html_file.read_text(encoding="utf-8"))
        assert not chk.has_style, f"Inline <style> found in {html_file}"
        for raw in chk.refs:
            if raw.startswith(("http://", "https://", "#", "mailto:", "data:")):
                continue
            target = raw.split("#", 1)[0].split("?", 1)[0]
            if not target:
                continue
            assert (html_file.parent / target).resolve().exists(), (
                f"Broken link {raw!r} in {html_file}"
            )


def test_pyrwfs_telemetry_subpage_and_backwards_compat(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify dedicated pyrwfs.html sub-page for new sims without altering older 5-tab sims."""
    old_dir = tmp_path / "legacy_sim"
    new_dir = tmp_path / "pyrwfs_sim"
    site_dir = tmp_path / "web_site"
    _create_synthetic_report(old_dir)
    _create_synthetic_report(new_dir)

    # Populate PyWFS telemetry CSVs, summary JSON, and 3 diagnostic PNGs on new_dir only
    csv_hdr = (
        "frame,t_phys_s,timestamp,ftot,bg_mean,bg_std,sat_hi_frac,sat_dark_frac,flux_ok,"
        "f_pup,f_diam,f_bH,f_bV,f_out,df_pup,aniso,nl_ratio,"
        "qx,qy,qx_mean,qy_mean,qx_rms,qy_rms,qdiag,"
        "scint_idx,curl_ratio,lwe_metric,"
        "pup_dx,pup_dy,pup_ds,pup_dast,pup_rot,pup_corr\n"
    )
    rows1 = [
        f"{i},{i * 0.05:.4f},{1000.0 + i * 0.05:.4f},250000.0,100.1,1.2,0.0,0.0,1,"
        f"0.780,0.065,0.045,0.043,0.067,0.042,0.022,0.180,"
        f"0.002,-0.001,0.001,-0.001,0.014,0.012,0.003,"
        f"0.038,0.295,0.045,0.04,-0.02,0.01,0.00,0.05,0.985\n"
        for i in range(12)
    ]
    rows2 = [
        f"{i},{i * 0.05:.4f},{1000.0 + i * 0.05:.4f},180000.0,100.2,0.9,0.0,0.0,1,"
        f"0.745,0.082,0.054,0.052,0.067,0.031,0.018,0.140,"
        f"-0.001,0.001,0.000,0.001,0.009,0.008,-0.002,"
        f"0.024,0.240,0.032,-0.03,0.02,-0.01,0.01,-0.04,0.991\n"
        for i in range(12)
    ]
    (new_dir / "pyrwfs_tlm_stg1.csv").write_text(csv_hdr + "".join(rows1), encoding="utf-8")
    (new_dir / "pyrwfs_tlm_stg2.csv").write_text(csv_hdr + "".join(rows2), encoding="utf-8")
    pyrwfs_summary = {
        "schema_version": 1,
        "enabled": True,
        "spider_angle_deg": 51.75,
        "reg_stride": 20,
        "stages": {
            "stage1": {
                "stage": 1,
                "label": "Stage 1 (AO3k J-Band PyWFS)",
                "short_label": "Stage 1 (AO3k NIR)",
                "lambda_um": 1.22,
                "mod_rad_ld": 0.0,
                "rate_hz": 1000.0,
                "eff_rate_hz": 200.0,
                "n_frames": 12,
                "f_pup0": 0.738,
                "csv_file": "pyrwfs_tlm_stg1.csv",
                "flux": {
                    "f_pup_mean": 0.780,
                    "f_pup_std": 0.005,
                    "df_pup_mean": 0.042,
                    "f_diam_mean": 0.065,
                    "f_bH_mean": 0.045,
                    "f_bV_mean": 0.043,
                    "f_out_mean": 0.067,
                    "aniso_mean": 0.022,
                    "nl_ratio_mean": 0.180,
                },
                "health": {"bg_mean": 100.1, "flux_ok_pct": 100.0},
                "jitter": {"qx_mean": 0.001, "qy_mean": -0.001, "q_tt_rms_quad": 0.0184},
                "wavefront": {
                    "scint_idx_mean": 0.038,
                    "scint_debias_mean": 0.012,
                    "curl_ratio_mean": 0.295,
                    "lwe_metric_mean": 0.045,
                },
                "alignment": {
                    "pup_dx_mean": 0.04,
                    "pup_dx_std": 0.01,
                    "pup_dx_max_abs": 0.05,
                    "pup_dy_mean": -0.02,
                    "pup_dy_std": 0.01,
                    "pup_dy_max_abs": 0.03,
                    "pup_ds_mean": 0.01,
                    "pup_dast_mean": 0.0,
                    "pup_rot_mrad_mean": 0.05,
                    "pup_corr_mean": 0.985,
                    "pup_corr_min": 0.982,
                    "pupgeom": [
                        {"quadrant": "BL (Q0)", "xc_pix": 40.1, "yc_pix": 40.2, "rout_pix": 31.5, "corr": 0.988},
                    ],
                },
                "crosscheck": {"corr_dfpup_vs_1mS": 0.87, "corr_lwe_vs_petal": 0.64},
            },
            "stage2": {
                "stage": 2,
                "label": "Stage 2 (SCExAO Vis PyWFS)",
                "short_label": "Stage 2 (SCExAO Vis)",
                "lambda_um": 0.75,
                "mod_rad_ld": 3.0,
                "rate_hz": 2000.0,
                "eff_rate_hz": 200.0,
                "n_frames": 12,
                "f_pup0": 0.714,
                "csv_file": "pyrwfs_tlm_stg2.csv",
                "flux": {
                    "f_pup_mean": 0.745,
                    "f_pup_std": 0.004,
                    "df_pup_mean": 0.031,
                    "f_diam_mean": 0.082,
                    "f_bH_mean": 0.054,
                    "f_bV_mean": 0.052,
                    "f_out_mean": 0.067,
                    "aniso_mean": 0.018,
                    "nl_ratio_mean": 0.140,
                },
                "health": {"bg_mean": 100.2, "flux_ok_pct": 100.0},
                "jitter": {"qx_mean": 0.0, "qy_mean": 0.001, "q_tt_rms_quad": 0.0120},
                "wavefront": {"scint_idx_mean": 0.024, "curl_ratio_mean": 0.240, "lwe_metric_mean": 0.032},
                "alignment": {
                    "pup_dx_mean": -0.03,
                    "pup_dx_std": 0.01,
                    "pup_dx_max_abs": 0.04,
                    "pup_dy_mean": 0.02,
                    "pup_dy_std": 0.01,
                    "pup_dy_max_abs": 0.03,
                    "pup_ds_mean": -0.01,
                    "pup_dast_mean": 0.01,
                    "pup_rot_mrad_mean": -0.04,
                    "pup_corr_mean": 0.991,
                    "pup_corr_min": 0.989,
                    "pupgeom": [],
                },
                "crosscheck": {"corr_dfpup_vs_1mS": 0.81, "corr_lwe_vs_petal": 0.52},
            },
        },
    }
    (new_dir / "pyrwfs_tlm_summary.json").write_text(
        json.dumps(pyrwfs_summary, indent=2) + "\n", encoding="utf-8"
    )
    wl_summary = {
        "schema_version": 1,
        "enabled": True,
        "stage": 1,
        "wfs_stream": "csim_wfs_nir",
        "pha_stream": "aol1_dmC",
        "in_pupgeom": "aol1_pyr_pupgeom",
        "autocal_pup": True,
        "atmturb_fresnel": 2,
        "atmturb_fresnel_label": "Fourier Rytov (fresnel=2)",
        "zenith_deg": 30.0,
        "airmass": 1.1547,
        "nframes": 5000,
        "nblocks": 19,
        "tint_s": 5.0,
        "nlayers": 2,
        "n_moving_layers": 2,
        "n_matched_gt": 2,
        "ksign": 1,
        "zvalid": True,
        "npix": 3980,
        "dx_m": 0.106,
        "diampix": 75.0,
        "bg_adu": 100.0,
        "corefrac": 0.92,
        "fluxin": 0.78,
        "lambda_um": 0.5,
        "modrad_ld": 3.0,
        "vmax_mps": 50.0,
        "dv_mps": 0.75,
        "has_vmaps": True,
        "layers": [
            {
                "index": 0,
                "vx_mps": 21.8,
                "vy_mps": -0.9,
                "speed_mps": 21.82,
                "dir_deg": 357.6,
                "snr": 42.5,
                "frac_k": 0.24,
                "frac_i": 0.55,
                "z_m": 9120.0,
                "zerr_m": 320.0,
                "coh": 0.84,
                "is_static": False,
                "matched_gt_index": 4,
                "matched_gt_regime": "Free Atm (Jet)",
                "matched_gt_speed_mps": 22.0,
                "matched_gt_dir_deg": 357.6,
                "matched_gt_z_los_m": 8989.3,
                "dv_mps": 0.2,
                "dz_m": 130.7,
            },
            {
                "index": 1,
                "vx_mps": -0.5,
                "vy_mps": -6.6,
                "speed_mps": 6.62,
                "dir_deg": 265.7,
                "snr": 88.0,
                "frac_k": 0.52,
                "frac_i": 0.14,
                "z_m": 250.0,
                "zerr_m": 110.0,
                "coh": 0.41,
                "is_static": False,
                "matched_gt_index": 0,
                "matched_gt_regime": "Boundary Layer",
                "matched_gt_speed_mps": 6.5,
                "matched_gt_dir_deg": 264.2,
                "matched_gt_z_los_m": 0.0,
                "dv_mps": 0.18,
                "dz_m": 250.0,
            },
        ],
        "ground_truth_layers": [
            {"index": 0, "regime": "Boundary Layer", "alt_agl_m": 0.0, "z_los_m": 0.0, "cn2_frac": 0.38, "speed_mps": 6.5, "dir_deg": 264.2},
            {"index": 4, "regime": "Free Atm (Jet)", "alt_agl_m": 7785.0, "z_los_m": 8989.3, "cn2_frac": 0.13, "speed_mps": 22.0, "dir_deg": 357.6},
        ],
        "report_text": "# windlayers: 5000 frames, 5.0 s, 2 layers",
    }
    (new_dir / "windlayers_summary.json").write_text(
        json.dumps(wl_summary, indent=2) + "\n", encoding="utf-8"
    )
    (new_dir / "wl1_report.txt").write_text(
        "# windlayers: 5000 frames, 5.0 s, 2 layers\n", encoding="utf-8"
    )
    for png in (
        "pyrwfs_flux_strehl_2x2.png",
        "pyrwfs_align_jitter_2x2.png",
        "pyrwfs_pupil_maps_2x4.png",
        "pyrwfs_windlayers_2x2.png",
    ):
        (new_dir / png).write_bytes(b"\x89PNG\r\n\x1a\n")

    script = repo_root / "scripts" / "build-ao-web-report.py"
    for rdir, rslug in ((old_dir, "legacy_sim"), (new_dir, "pyrwfs_sim")):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(rdir),
                "--site-dir",
                str(site_dir),
                "--slug",
                rslug,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    # Legacy sim keeps 5-tab layout without pyrwfs.html
    assert not (pub / "legacy_sim" / "pyrwfs.html").exists()
    legacy_idx = (pub / "legacy_sim" / "index.html").read_text(encoding="utf-8")
    assert 'href="pyrwfs.html"' not in legacy_idx

    # New sim generates pyrwfs.html and links it cleanly everywhere
    pyr_out = pub / "pyrwfs_sim"
    assert (pyr_out / "pyrwfs.html").is_file()
    pyr_meta = json.loads((pyr_out / "report_meta.json").read_text(encoding="utf-8"))
    assert pyr_meta["has_pyrwfs_report"] is True

    pyr_html = (pyr_out / "pyrwfs.html").read_text(encoding="utf-8")
    assert 'id="pyrwfs-explorer-data"' in pyr_html
    assert "pyrwfs_explorer.js" in pyr_html
    assert 'src="pyrwfs_flux_strehl_2x2.png"' in pyr_html
    assert 'src="pyrwfs_align_jitter_2x2.png"' in pyr_html
    assert 'src="pyrwfs_pupil_maps_2x4.png"' in pyr_html
    assert 'src="pyrwfs_windlayers_2x2.png"' in pyr_html
    assert 'id="wind-layers-reconstruction"' in pyr_html
    assert 'href="windlayers_summary.json"' in pyr_html
    assert 'href="wl1_report.txt"' in pyr_html
    assert "Fourier Rytov (fresnel=2)" in pyr_html
    assert "0.0120" in pyr_html
    assert 'href="pyrwfs_tlm_stg1.csv"' in pyr_html
    assert 'href="pyrwfs_tlm_stg2.csv"' in pyr_html
    assert 'href="pyrwfs_tlm_summary.json"' in pyr_html
    assert "Stage 1 (AO3k J-Band PyWFS)" in pyr_html
    assert "Stage 2 (SCExAO Vis PyWFS)" in pyr_html
    # Sim switcher on pyrwfs.html safely routes legacy_sim to index.html (never 404)
    assert 'value="../legacy_sim/index.html"' in pyr_html
    assert 'value="../pyrwfs_sim/pyrwfs.html"' in pyr_html

    # Overview links to pyrwfs.html; optical.html excludes PYRWFS_IMAGES (no duplicate)
    new_idx = (pyr_out / "index.html").read_text(encoding="utf-8")
    assert 'href="pyrwfs.html"' in new_idx
    assert "3. Pyramid WFS" in new_idx
    new_opt = (pyr_out / "optical.html").read_text(encoding="utf-8")
    assert 'href="pyrwfs.html"' in new_opt
    assert 'src="pyrwfs_flux_strehl_2x2.png"' not in new_opt
    assert 'src="pyrwfs_align_jitter_2x2.png"' not in new_opt
    assert 'src="pyrwfs_pupil_maps_2x4.png"' not in new_opt

    # Search index and simulation catalog link to pyrwfs.html for new_dir only
    search_js = (pub / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    assert "pyrwfs_sim/pyrwfs.html" in search_js
    assert "legacy_sim/pyrwfs.html" not in search_js
    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")
    assert "../pyrwfs_sim/pyrwfs.html" in sims_html
    assert "../legacy_sim/pyrwfs.html" not in sims_html


def test_archived_simulations_dynamic_presets_and_coro_crossrefs(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify archived_simulations callout, static-route exclusion, dynamic presets & coro hub."""
    from html.parser import HTMLParser

    site_dir = tmp_path / "web_site"
    script = repo_root / "scripts" / "build-ao-web-report.py"

    sim_dir = tmp_path / "ao3k_modern_eof"
    sim_dir.mkdir(parents=True)
    (sim_dir / "REPORT.md").write_text("# Modern Block-EOF Run\n\nBody.\n", encoding="utf-8")
    (sim_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "predictive_control": {"enabled": True, "pf_mode": "eof", "pf_order": 12},
                "coronagraph_metrics": {
                    "llowfs": {"enabled_closed_loop": True, "dm3_stroke_rms_nm": 12.0},
                    "closed_loop": {"mean_planet_contrast_3_10ld": 1.5e-4},
                },
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.72}},
                    "nir": {"final": {"strehl_peak": 0.91}},
                },
            }
        ),
        encoding="utf-8",
    )

    tr_dir = tmp_path / "archival_study"
    tr_dir.mkdir(parents=True)
    (tr_dir / "REPORT.md").write_text(
        "# Archival Study\n\n"
        "See [Algorithms](../algorithms/index.html) and [Reference](../reference/index.html).\n",
        encoding="utf-8",
    )
    (tr_dir / "study_meta.json").write_text(
        json.dumps(
            {
                "report_type": "tech_report",
                "domain": "wavefront-control",
                "title": "Archival Study",
                "referenced_simulations": ["ao3k_modern_eof"],
                "archived_simulations": ["ao3k_old_ar4", "ao3k_old_ar16"],
            }
        ),
        encoding="utf-8",
    )

    for src, slug in ((sim_dir, "ao3k_modern_eof"), (tr_dir, "archival_study")):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(src),
                "--site-dir",
                str(site_dir),
                "--slug",
                slug,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    tr_meta = json.loads((pub / "archival_study" / "report_meta.json").read_text(encoding="utf-8"))
    assert tr_meta["referenced_simulations"] == ["ao3k_modern_eof"]
    assert tr_meta["archived_simulations"] == ["ao3k_old_ar4", "ao3k_old_ar16"]

    tr_html = (pub / "archival_study" / "index.html").read_text(encoding="utf-8")
    assert "Archived study runs" in tr_html
    assert "ao3k_old_ar4" in tr_html
    assert "ao3k_old_ar16" in tr_html
    assert "../ao3k_old_ar4/" not in tr_html

    # Coronagraphy hub dynamically showcases modern coronagraphic runs when legacy runs are gone
    coro_hub = (pub / "topics" / "coronagraphy-lowfs" / "index.html").read_text(encoding="utf-8")
    assert "ao3k_modern_eof" in coro_hub

    # Dynamic compare presets show Compare All and hide legacy AR Sweep / EOF vs AR when absent
    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")
    assert 'data-cmp-preset="all"' in sims_html
    assert 'data-cmp-preset="ar-sweep"' not in sims_html
    assert 'data-cmp-preset="eof-vs-ar"' not in sims_html

    class LinkCheck(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.refs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            for k, v in attrs:
                if k in ("href", "src") and v:
                    self.refs.append(v)

    for html_path in sorted(pub.rglob("*.html")):
        lc = LinkCheck()
        lc.feed(html_path.read_text(encoding="utf-8"))
        for ref in lc.refs:
            if ref.startswith(("http://", "https://", "#", "data:", "javascript:", "mailto:")):
                continue
            rel = ref.split("#", 1)[0].split("?", 1)[0]
            if rel:
                assert (html_path.parent / rel).resolve().exists(), f"Broken {ref!r} in {html_path}"


def test_default_simulation_pinned_labeled_and_options_map_reset(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify DEFAULT sim badge, top pinning ahead of chronological order, and RESET TO DEFAULT."""
    import re
    from html.parser import HTMLParser

    sys.path.insert(0, str(repo_root / "scripts"))
    from report_site.constants import DEFAULT_SIMULATION_SLUG
    from report_site.extractors.algorithms_catalog import (
        DEFAULT_SIM_PIPELINE_PROFILE,
        validate_pipeline_selection,
    )

    site_dir = tmp_path / "web_site"
    script = repo_root / "scripts" / "build-ao-web-report.py"

    # 1. Older non-default simulation (2026-11-20)
    r_old = tmp_path / "sim_older_run"
    _create_synthetic_report(r_old)
    (r_old / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 0.60, "physical_time_s": 10.0},
                "coronagraph_metrics": {"llowfs": {"enabled_closed_loop": True}},
                "predictive_control": {
                    "enabled": True,
                    "pf_mode": "eof",
                    "pf_blocksize": 32,
                    "pf_order": 32,
                },
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.50}},
                    "nir": {"final": {"strehl_peak": 0.80}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (r_old / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runner": "sim-ao3k-scexao.milk",
                "simulation_utc": "2026-11-20T10:00:00Z",
                "options": {"seeing": 0.6, "phys_time": 10.0, "bench_mode": "fused"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. DEFAULT simulation (2026-11-24 — intentionally older than sim_newer_run!)
    r_def = tmp_path / DEFAULT_SIMULATION_SLUG
    _create_synthetic_report(r_def)
    (r_def / "ao3k_scexao.bench").write_text(
        '[bench]\nname = "subaru_ao3k_scexao"\n[dm.ao3k]\ndyn_mode = "plate"\n',
        encoding="utf-8",
    )
    (r_def / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 0.80, "physical_time_s": 30.0},
                "coronagraph_metrics": {"llowfs": {"enabled_closed_loop": True}},
                "predictive_control": {
                    "enabled": True,
                    "pf_mode": "eof",
                    "pf_blocksize": 32,
                    "pf_order": 24,
                },
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.546}},
                    "nir": {"final": {"strehl_peak": 0.869}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (r_def / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runner": "sim-ao3k-scexao.milk",
                "simulation_utc": "2026-11-24T12:00:00Z",
                "options": {
                    "preset": "DEFAULT",
                    "seeing": 0.8,
                    "phys_time": 30.0,
                    "pf_warmup_sec": 30.0,
                    "regime_profile": "standard",
                    "regime_ramp_s": 0.5,
                    "bench_mode": "fused",
                    "fast_calib": 1,
                    "wfs1_mod_rad": 0,
                    "wfs2_mod_rad": 0,
                    "wfs1_recon": "fft",
                    "wfs2_recon": "fft",
                    "fft_reg_mode": 1,
                    "wfs_bias": 1,
                    "pyrwfs_tlm": 1,
                    "wfs1_rate": 1000,
                    "mr_dm1": 0,
                    "enable_stage2": 1,
                    "enable_lowfs": 1,
                    "dm1_preshaper": "/tmp/dm01_preshaper_k4_sstat.fits",
                    "cm1_basis": "auto",
                    "cm2_basis": "auto",
                    "cm1_pin_petals": 1,
                    "cmodes_enable": 1,
                    "cmodes_stage2": 1,
                    "cmodes_notch": 1,
                    "mgain_alpha": 3.8,
                    "mgain_floor": 0.002,
                    "predictive": 1,
                    "pf_mode": "eof",
                    "pf_blend_mode": "parallel",
                    "pf_blocksize": 32,
                    "pf_order": 24,
                    "pf_zoh_ridge": "ON",
                    "pf_zoh_ridge2": "ON",
                    "pf_gram_halflife": 60000,
                    "pf_gram_halflife2": 120000,
                    "pf_regime_kmax": 8,
                    "pf_regime_act_scale": 1,
                    "pf_regime_merge": 1,
                    "pf_regime_bw_adapt": 1,
                    "pf_regime_metric_adapt": 1,
                    "selflearn": 1,
                    "selflearn_modes": 128,
                    "selflearn_kmax": 16,
                    "selflearn_nl_mode": 1,
                    "online_og1": 1,
                    "modalopt": 1,
                    "live_2wfs1dm_sec": 0,
                    "calib_2wfs1dm": 0,
                    "windlayers1": 1,
                    "run_modalwhite": 1,
                    "run_selfrm": 1,
                    "save_telemetry": "standard",
                    "run_tlm_analysis": 1,
                    "petal_ctrl": 1,
                    "petal_vernier": 1,
                    "vis_ttm_mode": "stage2",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (r_def / "calib_timings_stg1.json").write_text(
        json.dumps({"mlat_s": 0.0, "measlinresp_s": 8.26}) + "\n", encoding="utf-8"
    )
    (r_def / "pf_stats.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "pf_mode": "eof",
                "stage1": {"phys_active": 1, "fx_active": 0, "rms_pred_oos": 0.59},
                "stage2": {"phys_active": 0, "fx_active": 0, "rms_pred_oos": 0.008},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (r_def / "selflearn_stats.json").write_text(
        json.dumps({"enabled": True, "kmax": 16, "stage1": {"gric_active": 1}}) + "\n",
        encoding="utf-8",
    )
    (r_def / "modalwhite_stats.json").write_text(
        json.dumps({"enabled": True}) + "\n", encoding="utf-8"
    )
    (r_def / "multirate_preshaper_stats.json").write_text(
        json.dumps({"dmpreshaper01": {"enabled": True}}) + "\n", encoding="utf-8"
    )

    # 3. Newer non-default simulation (2026-11-28 — strictly newer than DEFAULT!)
    r_new = tmp_path / "sim_newer_run"
    _create_synthetic_report(r_new)
    (r_new / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 1.00, "physical_time_s": 10.0},
                "coronagraph_metrics": {"llowfs": {"enabled_closed_loop": False}},
                "predictive_control": {
                    "enabled": True,
                    "pf_mode": "eof",
                    "pf_blocksize": 64,
                    "pf_order": 16,
                },
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.62}},
                    "nir": {"final": {"strehl_peak": 0.89}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (r_new / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runner": "sim-ao3k-scexao.milk",
                "simulation_utc": "2026-11-28T23:55:00Z",
                "options": {"seeing": 1.0, "phys_time": 10.0, "bench_mode": "fused"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    for src, slug in (
        (r_old, "sim_older_run"),
        (r_new, "sim_newer_run"),
        (r_def, DEFAULT_SIMULATION_SLUG),
    ):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(src),
                "--site-dir",
                str(site_dir),
                "--slug",
                slug,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")

    # DEFAULT simulation MUST be pinned FIRST ahead of strictly newer chronological runs!
    row_slugs = re.findall(r'class="sim-cmp-cb" value="([^"]+)"', sims_html)
    assert row_slugs == [DEFAULT_SIMULATION_SLUG, "sim_newer_run", "sim_older_run"]
    assert 'class="sim-row-default" data-pinned-top="1" data-default-sim="1"' in sims_html
    assert 'class="default-sim-badge"' in sims_html
    assert "&#9733; DEFAULT" in sims_html
    assert "DEFAULT Standard" in sims_html
    assert f"../{DEFAULT_SIMULATION_SLUG}/index.html" in sims_html

    # Topic hub also pins DEFAULT above newer runs in the same domain
    wf_hub = (pub / "topics" / "wavefront-control" / "index.html").read_text(encoding="utf-8")
    wf_slugs = re.findall(r'class="sim-cmp-cb" value="([^"]+)"', wf_hub)
    assert wf_slugs[0] == DEFAULT_SIMULATION_SLUG
    assert wf_slugs == [DEFAULT_SIMULATION_SLUG, "sim_newer_run", "sim_older_run"]

    # Default simulation's own pages, subnav, switcher, navbar dropdown & search index show DEFAULT
    def_ov = (pub / DEFAULT_SIMULATION_SLUG / "index.html").read_text(encoding="utf-8")
    assert 'class="default-sim-badge"' in def_ov
    assert "default-sim-callout" in def_ov
    assert "../algorithms/index.html#dependency-graph" in def_ov
    assert '<div class="drop-group-title">Standard Reference</div>' in def_ov
    assert '<optgroup label="Standard Reference">' in def_ov
    assert f"&#9733; DEFAULT &middot; {DEFAULT_SIMULATION_SLUG}" in def_ov

    def_meta = json.loads(
        (pub / DEFAULT_SIMULATION_SLUG / "report_meta.json").read_text(encoding="utf-8")
    )
    assert def_meta.get("is_default") is True

    # Interactive AO Loop Algorithmic Options Map has RESET TO DEFAULT wired to exact DEFAULT sim
    algos_html = (pub / "algorithms" / "index.html").read_text(encoding="utf-8")
    assert ">RESET TO DEFAULT</button>" in algos_html
    assert "Reset Baseline" not in algos_html
    assert 'id="algo-default-banner"' in algos_html
    assert f'href="../{DEFAULT_SIMULATION_SLUG}/index.html"' in algos_html
    assert 'id="algo-pipe-default"' in algos_html

    def_json_txt = algos_html.split('id="algo-pipe-default">', 1)[1].split("</script>", 1)[0]
    def_cfg = json.loads(def_json_txt)
    assert def_cfg["slug"] == DEFAULT_SIMULATION_SLUG
    assert def_cfg["stages"] == DEFAULT_SIM_PIPELINE_PROFILE["stages"]
    assert def_cfg["codes"] == DEFAULT_SIM_PIPELINE_PROFILE["codes"]
    assert def_cfg["is_staged"] is True
    assert validate_pipeline_selection(def_cfg["stages"], def_cfg["codes"]) == []

    presets_txt = algos_html.split('id="algo-pipe-presets">', 1)[1].split("</script>", 1)[0]
    presets_cfg = json.loads(presets_txt)
    assert "default-sim" in presets_cfg
    assert presets_cfg["default-sim"]["stages"] == ["stg1", "stg2", "stg3"]
    assert presets_cfg["default-sim"]["codes"] == def_cfg["codes"]

    # Verify JS assets support pinned-top sorting and dynamic #algo-pipe-default reset
    common_js = (pub / "assets" / "js" / "common.js").read_text(encoding="utf-8")
    assert 'data-pinned-top' in common_js
    algos_js = (pub / "assets" / "js" / "algorithms.js").read_text(encoding="utf-8")
    assert 'getElementById("algo-pipe-default")' in algos_js
    assert "Reset to DEFAULT simulation" in algos_js

    # Verify search index marks DEFAULT simulation
    sidx = (pub / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    assert '"kind":"DEFAULT Simulation"' in sidx

    # Verify --default CLI flag works for a custom simulation with a distinct algorithm stack
    site_dir2 = tmp_path / "web_site_custom_default"
    r_custom = tmp_path / "sim_custom_3stg_int"
    _create_synthetic_report(r_custom)
    (r_custom / "ao3k_scexao.bench").write_text(
        '[bench]\nname = "subaru_ao3k_scexao"\n[dm.ao3k]\ndyn_mode = "plate"\n',
        encoding="utf-8",
    )
    (r_custom / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runner": "sim-ao3k-scexao.milk",
                "simulation_utc": "2026-11-19T00:00:00Z",
                "options": {
                    "bench_mode": "fused",
                    "fast_calib": 1,
                    "wfs1_mod_rad": 3.0,
                    "wfs2_mod_rad": 3.0,
                    "enable_stage2": 1,
                    "enable_lowfs": 1,
                    "predictive": 0,
                    "run_selfrm": 1,
                    "save_telemetry": "none",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    res_c = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(r_custom),
            "--site-dir",
            str(site_dir2),
            "--slug",
            "sim_custom_3stg_int",
            "--default",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_c.returncode == 0, res_c.stderr + res_c.stdout
    algos_html2 = (site_dir2 / "public" / "algorithms" / "index.html").read_text(encoding="utf-8")
    def_cfg2 = json.loads(
        algos_html2.split('id="algo-pipe-default">', 1)[1].split("</script>", 1)[0]
    )
    assert def_cfg2["slug"] == "sim_custom_3stg_int"
    assert def_cfg2["stages"] == ["stg1", "stg2", "stg3"]
    assert "WFS/MOD" in def_cfg2["codes"]
    assert "RM/DIR" in def_cfg2["codes"]
    assert "ZPO/FIX" in def_cfg2["codes"]
    assert "EOF/BASE" not in def_cfg2["codes"]
    assert validate_pipeline_selection(def_cfg2["stages"], def_cfg2["codes"]) == []

    # Verify zero broken links & zero inline <style> across both builds
    class _LinkCheck(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.has_style = False
            self.refs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "style":
                self.has_style = True
            for k, v in attrs:
                if k in ("href", "src") and v:
                    self.refs.append(v)

    for root_pub in (pub, site_dir2 / "public"):
        for html_path in sorted(root_pub.rglob("*.html")):
            lc = _LinkCheck()
            lc.feed(html_path.read_text(encoding="utf-8"))
            assert not lc.has_style, f"Inline <style> in {html_path}"
            for ref in lc.refs:
                if ref.startswith(("http://", "https://", "#", "data:", "javascript:", "mailto:")):
                    continue
                rel = ref.split("#", 1)[0].split("?", 1)[0]
                if rel:
                    assert (html_path.parent / rel).resolve().exists(), (
                        f"Broken {ref!r} in {html_path}"
                    )


def test_stage1_simulation_pinned_labeled_and_options_map(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify STAGE1 pinning (#2 below DEFAULT), Stage-2 OPEN pill, --stage1 CLI & Options Map."""
    import re
    from html.parser import HTMLParser

    sys.path.insert(0, str(repo_root / "scripts"))
    from report_site.constants import DEFAULT_SIMULATION_SLUG, STAGE1_SIMULATION_SLUG
    from report_site.extractors.algorithms_catalog import (
        STAGE1_SIM_PIPELINE_PROFILE,
        validate_pipeline_selection,
    )

    site_dir = tmp_path / "web_site"
    script = repo_root / "scripts" / "build-ao-web-report.py"

    # 1. DEFAULT simulation (2-stage, older date)
    r_def = tmp_path / DEFAULT_SIMULATION_SLUG
    _create_synthetic_report(r_def)
    (r_def / "ao3k_scexao.bench").write_text(
        '[bench]\nname = "subaru_ao3k_scexao"\n[dm.ao3k]\ndyn_mode = "plate"\n',
        encoding="utf-8",
    )
    (r_def / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 0.80, "physical_time_s": 10.0},
                "coronagraph_metrics": {"llowfs": {"enabled_closed_loop": False}},
                "predictive_control": {
                    "enabled": True,
                    "pf_mode": "eof",
                    "pf_blocksize": 32,
                    "pf_order": 24,
                },
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.535}},
                    "nir": {"final": {"strehl_peak": 0.846}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (r_def / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runner": "sim-ao3k-scexao.milk",
                "simulation_utc": "2026-11-24T12:00:00Z",
                "options": {
                    "preset": "DEFAULT",
                    "seeing": 0.8,
                    "phys_time": 10.0,
                    "bench_mode": "fused",
                    "enable_stage2": 1,
                    "enable_lowfs": 0,
                    "wfs1_mod_rad": 0,
                    "wfs2_mod_rad": 0,
                    "predictive": 1,
                    "pf_mode": "eof",
                    "pf_blocksize": 32,
                    "pf_order": 24,
                    "selflearn": 1,
                    "selflearn_kmax": 16,
                    "windlayers1": 1,
                    "run_modalwhite": 1,
                    "run_selfrm": 1,
                    "save_telemetry": "standard",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. STAGE1 simulation (Stage 1 only, intentionally older than sim_newer_run!)
    r_s1 = tmp_path / STAGE1_SIMULATION_SLUG
    _create_synthetic_report(r_s1)
    (r_s1 / "ao3k_scexao.bench").write_text(
        '[bench]\nname = "subaru_ao3k_scexao"\n[dm.ao3k]\ndyn_mode = "plate"\n',
        encoding="utf-8",
    )
    (r_s1 / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 0.80, "physical_time_s": 10.0},
                "coronagraph_metrics": {"llowfs": {"enabled_closed_loop": False}},
                "predictive_control": {
                    "enabled": True,
                    "pf_mode": "eof",
                    "pf_blocksize": 32,
                    "pf_order": 24,
                },
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.480}},
                    "nir": {"final": {"strehl_peak": 0.830}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (r_s1 / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runner": "sim-ao3k-scexao.milk",
                "simulation_utc": "2026-11-25T12:00:00Z",
                "options": {
                    "preset": "STAGE1",
                    "seeing": 0.8,
                    "phys_time": 30.0,
                    "pf_warmup_sec": 30.0,
                    "regime_profile": "standard",
                    "regime_ramp_s": 0.5,
                    "bench_mode": "fused",
                    "fast_calib": 1,
                    "wfs1_mod_rad": 0,
                    "wfs2_mod_rad": 0,
                    "wfs_bias": 1,
                    "pyrwfs_tlm": 1,
                    "wfs1_rate": 1000,
                    "mr_dm1": 0,
                    "enable_stage2": 0,
                    "enable_lowfs": 0,
                    "dm1_preshaper": "/tmp/dm01_preshaper_m32.fits",
                    "mgain_alpha": 0.6,
                    "mgain_floor": 0.22,
                    "predictive": 1,
                    "pf_mode": "eof",
                    "pf_blocksize": 32,
                    "pf_order": 24,
                    "pf_zoh_ridge": "ON",
                    "pf_zoh_ridge2": "OFF",
                    "pf_gram_halflife": 60000,
                    "pf_gram_halflife2": 120000,
                    "pf_regime_kmax": 8,
                    "selflearn": 1,
                    "selflearn_modes": 128,
                    "selflearn_kmax": 16,
                    "selflearn_nl_mode": 1,
                    "online_og1": 1,
                    "live_2wfs1dm_sec": 0,
                    "calib_2wfs1dm": 0,
                    "windlayers1": 1,
                    "run_modalwhite": 1,
                    "run_selfrm": 1,
                    "save_telemetry": "standard",
                    "run_tlm_analysis": 1,
                    "petal_ctrl": 1,
                    "petal_vernier": 0,
                    "vis_ttm_mode": "off",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (r_s1 / "pf_stats.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "pf_mode": "eof",
                "stage1": {"phys_active": 1, "fx_active": 0, "rms_pred_oos": 0.52},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (r_s1 / "selflearn_stats.json").write_text(
        json.dumps({"enabled": True, "kmax": 16, "stage1": {"gric_active": 1}}) + "\n",
        encoding="utf-8",
    )
    (r_s1 / "modalwhite_stats.json").write_text(
        json.dumps({"enabled": True}) + "\n", encoding="utf-8"
    )
    (r_s1 / "multirate_preshaper_stats.json").write_text(
        json.dumps({"dmpreshaper01": {"enabled": True}}) + "\n", encoding="utf-8"
    )

    # 3. Newer non-standard simulation (2026-11-28)
    r_new = tmp_path / "sim_newer_run"
    _create_synthetic_report(r_new)
    (r_new / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 1.00, "physical_time_s": 10.0},
                "coronagraph_metrics": {"llowfs": {"enabled_closed_loop": False}},
                "predictive_control": {
                    "enabled": True,
                    "pf_mode": "eof",
                    "pf_blocksize": 64,
                    "pf_order": 16,
                },
                "psf_metrics": {
                    "vis": {"final": {"strehl_peak": 0.62}},
                    "nir": {"final": {"strehl_peak": 0.89}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (r_new / "run_options.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runner": "sim-ao3k-scexao.milk",
                "simulation_utc": "2026-11-28T23:55:00Z",
                "options": {
                    "seeing": 1.0,
                    "phys_time": 10.0,
                    "bench_mode": "fused",
                    "enable_stage2": 1,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    for src, slug in (
        (r_new, "sim_newer_run"),
        (r_s1, STAGE1_SIMULATION_SLUG),
        (r_def, DEFAULT_SIMULATION_SLUG),
    ):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(src),
                "--site-dir",
                str(site_dir),
                "--slug",
                slug,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")

    # DEFAULT (#1) and STAGE1 (#2) MUST be pinned ahead of strictly newer chronological runs!
    row_slugs = re.findall(r'class="sim-cmp-cb" value="([^"]+)"', sims_html)
    assert row_slugs == [DEFAULT_SIMULATION_SLUG, STAGE1_SIMULATION_SLUG, "sim_newer_run"]
    assert 'class="sim-row-stage1" data-pinned-top="1" data-stage1-sim="1"' in sims_html
    assert 'class="stage1-sim-badge"' in sims_html
    assert "&#9733; STAGE 1" in sims_html
    assert "STAGE 1 Standard" in sims_html
    assert "Stage 2: <strong>OPEN</strong> (<code>--no-stage2</code>)" in sims_html

    # STAGE1 overview, switcher, dropdown, how-to-run, and meta
    s1_ov = (pub / STAGE1_SIMULATION_SLUG / "index.html").read_text(encoding="utf-8")
    assert 'class="stage1-sim-badge"' in s1_ov
    assert "stage1-sim-callout" in s1_ov
    assert "--preset STAGE1" in s1_ov
    assert f"&#9733; STAGE 1 &middot; {STAGE1_SIMULATION_SLUG}" in s1_ov
    assert "Stage 2 SCExAO<br/>OPEN (--no-stage2)" in s1_ov

    s1_htr = (pub / STAGE1_SIMULATION_SLUG / "how_to_run.html").read_text(encoding="utf-8")
    assert "./scripts/run-ao3k-scexao.sh --preset STAGE1" in s1_htr

    s1_meta = json.loads(
        (pub / STAGE1_SIMULATION_SLUG / "report_meta.json").read_text(encoding="utf-8")
    )
    assert s1_meta.get("is_stage1") is True
    assert s1_meta.get("parameters", {}).get("stage2") == "OPEN"

    # Options Map includes SET TO STAGE 1 button, #algo-pipe-stage1 payload, and stage1-sim preset
    algos_html = (pub / "algorithms" / "index.html").read_text(encoding="utf-8")
    assert ">SET TO STAGE 1</button>" in algos_html
    assert 'id="algo-pipe-load-stage1"' in algos_html
    assert algos_html.count('id="algo-pipe-stage1"') == 1
    assert f'href="../{STAGE1_SIMULATION_SLUG}/index.html"' in algos_html
    s1_json_txt = algos_html.split('id="algo-pipe-stage1">', 1)[1].split("</script>", 1)[0]
    s1_cfg = json.loads(s1_json_txt)
    assert s1_cfg["slug"] == STAGE1_SIMULATION_SLUG
    assert s1_cfg["stages"] == ["stg1"]
    assert s1_cfg["codes"] == STAGE1_SIM_PIPELINE_PROFILE["codes"]
    assert s1_cfg["is_staged"] is True
    assert validate_pipeline_selection(s1_cfg["stages"], s1_cfg["codes"]) == []

    presets_txt = algos_html.split('id="algo-pipe-presets">', 1)[1].split("</script>", 1)[0]
    presets_cfg = json.loads(presets_txt)
    assert "stage1-sim" in presets_cfg
    assert presets_cfg["stage1-sim"]["stages"] == ["stg1"]
    assert presets_cfg["stage1-sim"]["codes"] == s1_cfg["codes"]

    # Search index marks STAGE1 simulation
    sidx = (pub / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    assert '"kind":"STAGE 1 Simulation"' in sidx

    # Verify --stage1 CLI flag works for a custom slug
    site_dir2 = tmp_path / "web_site_custom_stage1"
    res_c = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(r_s1),
            "--site-dir",
            str(site_dir2),
            "--slug",
            "sim_custom_stg1",
            "--stage1",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_c.returncode == 0, res_c.stderr + res_c.stdout
    custom_meta = json.loads(
        (site_dir2 / "public" / "sim_custom_stg1" / "report_meta.json").read_text(encoding="utf-8")
    )
    assert custom_meta.get("is_stage1") is True

    # Verify zero broken links & zero inline <style>
    class _LinkCheck(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.has_style = False
            self.refs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "style":
                self.has_style = True
            for k, v in attrs:
                if k in ("href", "src") and v:
                    self.refs.append(v)

    for root_pub in (pub, site_dir2 / "public"):
        for html_path in sorted(root_pub.rglob("*.html")):
            lc = _LinkCheck()
            lc.feed(html_path.read_text(encoding="utf-8"))
            assert not lc.has_style, f"Inline <style> in {html_path}"
            for ref in lc.refs:
                if ref.startswith(("http://", "https://", "#", "data:", "javascript:", "mailto:")):
                    continue
                rel = ref.split("#", 1)[0].split("?", 1)[0]
                if rel:
                    assert (html_path.parent / rel).resolve().exists(), (
                        f"Broken {ref!r} in {html_path}"
                    )


def test_eof_regime_analysis_and_dedicated_eof_page(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify EOF/MEM + EOF/REG analysis, 3x2 plot, and dedicated <slug>/eof.html page."""
    from html.parser import HTMLParser
    import numpy as np
    from astropy.io import fits

    cacaosim_scripts = repo_root.parent / "cacaosim" / "scripts"
    if str(cacaosim_scripts) not in sys.path:
        sys.path.insert(0, str(cacaosim_scripts))
    from ao_report.eof_regime import analyze_eof_regimes, plot_eof_mem_reg_summary

    rep_dir = tmp_path / "eof_reg_full"
    rep_dir.mkdir(parents=True)

    # Synthetic 3-regime schedule: 30s warmup (R0/R1/R2) + 30s science (R0/R1/R2)
    reg_sched = {
        "schema_version": 1,
        "profile": "standard",
        "ramp_s": 0.5,
        "base_seeing_arcsec": 0.8,
        "warmup_sec": 30.0,
        "science_sec": 30.0,
        "warmup_segments": [
            {"id": "R0", "label": "Nominal", "t_start_s": 0.0, "t_end_s": 10.0, "wind_spd_scale": 1.0, "wind_rot_deg": 0.0, "seeing_arcsec": 0.8},
            {"id": "R1", "label": "Fast +55°", "t_start_s": 10.0, "t_end_s": 20.0, "wind_spd_scale": 1.35, "wind_rot_deg": 55.0, "seeing_arcsec": 0.92},
            {"id": "R2", "label": "Slow -50°", "t_start_s": 20.0, "t_end_s": 30.0, "wind_spd_scale": 0.65, "wind_rot_deg": -50.0, "seeing_arcsec": 0.56},
        ],
        "science_segments": [
            {"id": "R0", "label": "Nominal", "t_start_s": 0.0, "t_end_s": 10.0, "wind_spd_scale": 1.0, "wind_rot_deg": 0.0, "seeing_arcsec": 0.8, "wfe_stg1_rms_nm": 122.0, "wfe_final_rms_nm": 85.0, "nir_final_sr_mean": 0.91, "vis_final_sr_mean": 0.64},
            {"id": "R1", "label": "Fast +55°", "t_start_s": 10.0, "t_end_s": 20.0, "wind_spd_scale": 1.35, "wind_rot_deg": 55.0, "seeing_arcsec": 0.92, "wfe_stg1_rms_nm": 148.0, "wfe_final_rms_nm": 102.0, "nir_final_sr_mean": 0.87, "vis_final_sr_mean": 0.54},
            {"id": "R2", "label": "Slow -50°", "t_start_s": 20.0, "t_end_s": 30.0, "wind_spd_scale": 0.65, "wind_rot_deg": -50.0, "seeing_arcsec": 0.56, "wfe_stg1_rms_nm": 96.0, "wfe_final_rms_nm": 66.0, "nir_final_sr_mean": 0.94, "vis_final_sr_mean": 0.74},
        ],
    }
    (rep_dir / "regime_schedule.json").write_text(json.dumps(reg_sched, indent=2) + "\n", encoding="utf-8")

    centroids = [
        (10.0, 0.0, 2.5, -1.2),   # k=0 -> R0
        (7.7, 11.1, 3.3, -1.0),   # k=1 -> R1
        (4.2, -5.0, 1.6, -1.6),   # k=2 -> R2
    ]
    for stg_i, rate_hz, nbt in ((1, 1000.0, 12000), (2, 2000.0, 24000)):
        regtbl = np.zeros((16, 13), dtype=np.float32)
        for k, (vx, vy, vst, lrm) in enumerate(centroids):
            regtbl[k, 0] = 1.0
            regtbl[k, 1:5] = [vx, vy, vst, lrm]
            regtbl[k, 5] = 16000.0 * (rate_hz / 1000.0)
            regtbl[k, 6] = 20000.0 * (rate_hz / 1000.0)
            regtbl[k, 7] = 1.0 if k == 2 else 0.05
            regtbl[k, 8] = 0.90 if k == 2 else 0.05
            regtbl[k, 9] = 1.4
            regtbl[k, 10] = 0.65
            regtbl[k, 11] = 20.0
            regtbl[k, 12] = float((k * 10.0 + 0.5) * rate_hz)
        fits.writeto(rep_dir / f"aol{stg_i}_eofPFmat_regtbl.fits", regtbl, overwrite=True)

        reghist = np.zeros((2048, 48), dtype=np.float32)
        n_rows = 60
        weff = [0.0, 0.0, 0.0]
        sw = 0
        for ri in range(n_rows):
            t_s = -29.5 + ri * 1.0  # -29.5 .. +29.5
            tot_fr = (t_s + 30.0) * rate_hz
            reg_k = int(((t_s + 30.0) % 30.0) // 10.0)
            k_used = min(3, max(1, int((t_s + 30.0) // 10.0) + 1)) if t_s < 0 else 3
            if ri in (10, 20, 30, 40, 50):
                sw += 1
            weff[reg_k] += 1000.0 * (rate_hz / 1000.0)
            shares = [0.0, 0.0, 0.0]
            if k_used == 1:
                shares[0] = 1.0
            else:
                for kk in range(k_used):
                    shares[kk] = 0.90 if kk == reg_k else 0.10 / max(1, k_used - 1)
            reghist[ri, 0] = tot_fr
            reghist[ri, 1] = 2.0
            reghist[ri, 2] = float(k_used)
            reghist[ri, 3] = float(reg_k)
            reghist[ri, 4:8] = centroids[reg_k]
            reghist[ri, 8] = 1.0  # wind mode
            reghist[ri, 9] = weff[reg_k]
            reghist[ri, 10] = 800.0 if stg_i == 1 else 0.0
            reghist[ri, 11] = sum(weff)
            reghist[ri, 12] = 22.0 + reg_k * 2.0
            reghist[ri, 13] = 36.0 + reg_k * 3.0
            reghist[ri, 14] = 0.85
            reghist[ri, 15] = float(sw)
            for kk in range(3):
                reghist[ri, 16 + kk] = shares[kk]
                reghist[ri, 32 + kk] = weff[kk]
        fits.writeto(rep_dir / f"aol{stg_i}_eofPFmat_reghist.fits", reghist, overwrite=True)

        # Small valid EOF PF matrix so 3D viewer renders on eof.html too
        mat = np.zeros((16, 4 * 16), dtype=np.float32)
        for m in range(16):
            mat[m, m] = 0.7
        fits.writeto(rep_dir / f"aol{stg_i}_eofPFmat.fits", mat, overwrite=True)

    pred_info = {
        "enabled": True,
        "pf_mode": "eof",
        "pf_blocksize": 16,
        "pf_order": 4,
        "pf_mix": 0.75,
        "pf_mix2": 0.45,
        "pf_reg": 0.04,
        "pf_reg2": 0.10,
        "pf_warmup_sec": 30.0,
        "pf_gram_halflife": 60000,
        "pf_gram_halflife2": 120000,
        "pf_regime_kmax": 8,
        "pf_regime_kappa": 0.03,
        "pf_regime_bw": 3.5,
        "pf_regime_rlim": 4.5,
        "pf_n_prior": 800.0,
        "pf_wl_switch_decay": 0.20,
        "stage1": {
            "frate_hz": 1000.0, "nbtrain": 12000, "pflatency_fr": 2.5, "pflatency_ms": 2.5,
            "wfsfact": 1.0, "n_updates": 60, "n_eof_updates": 58, "eof_active": 2,
            "n_samples": 12000, "eff_samples": 24000.0, "total_frames": 60000,
            "science_start_frames": 30000, "reghist_rows": 60, "phys_active": 1,
            "regime_k": 3, "regime_cur_k": 2, "wl_switches": 5, "var_red_pct": 24.0,
            "rms_pred_oos": 0.51, "var_red_oos_pct": 39.0, "overfit_ratio": 0.85,
            "offdiag_frac": 0.05, "timeout_cnt": 0,
        },
        "stage2": {
            "frate_hz": 2000.0, "nbtrain": 24000, "pflatency_fr": 2.3, "pflatency_ms": 1.15,
            "wfsfact": 1.4, "n_updates": 60, "n_eof_updates": 55, "eof_active": 2,
            "n_samples": 24000, "eff_samples": 45000.0, "total_frames": 120000,
            "science_start_frames": 60000, "reghist_rows": 60, "phys_active": 0,
            "regime_k": 3, "regime_cur_k": 2, "wl_switches": 5, "var_red_pct": 21.0,
            "rms_pred_oos": 0.03, "var_red_oos_pct": 42.0, "overfit_ratio": 0.86,
            "offdiag_frac": 0.11, "timeout_cnt": 0,
        },
    }
    eof_reg = analyze_eof_regimes(
        str(rep_dir), pred_info, ts_metrics={"regimes": reg_sched}, phys_time=30.0
    )
    assert eof_reg is not None
    assert (rep_dir / "eof_regime_summary.json").is_file()
    assert (rep_dir / "eof_regime_trace_stg1.csv").is_file()
    assert (rep_dir / "eof_regime_trace_stg2.csv").is_file()
    assert plot_eof_mem_reg_summary(str(rep_dir), {"eof_regime": eof_reg}) is True
    assert (rep_dir / "eof_mem_reg_summary_3x2.png").is_file()

    st1_er = eof_reg["stages"]["stage1"]
    assert len(st1_er["anchors"]) == 3
    assert [a["mapped_regime"] for a in st1_er["anchors"]] == ["R0", "R1", "R2"]
    assert all(a["mapped_purity_pct"] > 80.0 for a in st1_er["anchors"])
    assert st1_er["memory"]["warmup_recall_share_pct"] == 100.0
    assert st1_er["memory"]["mem_gain_vs_nbtrain_total"] > 3.0

    metrics = {
        "configuration": "Subaru AO3k + SCExAO EOF/MEM + EOF/REG Synthetic",
        "predictive_control": pred_info,
        "eof_regime": eof_reg,
        "timeseries_metrics": {"regimes": reg_sched},
        "psf_metrics": {"vis": {"final": {"strehl_peak": 0.64}}, "nir": {"final": {"strehl_peak": 0.91}}},
        "wavefront_metrics": {"locations": {"final": {"quad_total_rms_nm": 85.0}}},
    }
    (rep_dir / "ao3k_scexao_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (rep_dir / "pf_stats.json").write_text(json.dumps(pred_info, indent=2) + "\n", encoding="utf-8")
    (rep_dir / "REPORT.md").write_text("# EOF/MEM & EOF/REG Synthetic Run\n\n## Summary\n\nBody.\n", encoding="utf-8")

    # Legacy EOF run (no eof_regime_summary.json)
    leg_dir = tmp_path / "eof_legacy"
    leg_dir.mkdir(parents=True)
    (leg_dir / "REPORT.md").write_text("# Legacy EOF Run\n\nBody.\n", encoding="utf-8")
    (leg_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps({"predictive_control": {"enabled": True, "pf_mode": "eof", "pf_blocksize": 32, "pf_order": 24, "stage1": {"var_red_pct": 25.0}}}),
        encoding="utf-8",
    )

    # Non-EOF AR run
    ar_dir = tmp_path / "ar_only"
    ar_dir.mkdir(parents=True)
    (ar_dir / "REPORT.md").write_text("# AR Run\n\nBody.\n", encoding="utf-8")
    (ar_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps({"predictive_control": {"enabled": True, "pf_mode": "ar", "pf_order": 8}}),
        encoding="utf-8",
    )

    site_dir = tmp_path / "web_site_eof"
    script = repo_root / "scripts" / "build-ao-web-report.py"
    for rdir, slug in ((rep_dir, "eof_reg_full"), (leg_dir, "eof_legacy"), (ar_dir, "ar_only")):
        res = subprocess.run(
            [sys.executable, str(script), "--report-dir", str(rdir), "--site-dir", str(site_dir), "--slug", slug],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    assert (pub / "assets" / "js" / "eof_regime_explorer.js").is_file()

    # Full telemetry EOF page checks
    full_eof = pub / "eof_reg_full" / "eof.html"
    assert full_eof.is_file()
    eof_html = full_eof.read_text(encoding="utf-8")
    assert 'id="eof-regime-explorer"' in eof_html
    assert 'id="eof-reg-canvas"' in eof_html
    assert 'id="eof-regime-explorer-data"' in eof_html
    assert "eof_regime_explorer.js" in eof_html
    assert 'id="eof-reg-clusters"' in eof_html
    assert 'id="eof-regime-recall"' in eof_html
    assert 'id="eof-pf-panel"' in eof_html
    assert "eof_pf_viewer.js" in eof_html
    assert "eof_mem_reg_summary_3x2.png" in eof_html
    assert 'href="eof.html"' in (pub / "eof_reg_full" / "index.html").read_text(encoding="utf-8")
    assert 'href="eof.html"' in (pub / "eof_reg_full" / "optical.html").read_text(encoding="utf-8")

    # Legacy EOF page degrades gracefully
    leg_eof = pub / "eof_legacy" / "eof.html"
    assert leg_eof.is_file()
    leg_html = leg_eof.read_text(encoding="utf-8")
    assert 'id="eof-config-summary"' in leg_html
    assert "eof_regime_explorer.js" not in leg_html

    # Non-EOF run omits eof.html & tab
    assert not (pub / "ar_only" / "eof.html").exists()
    assert 'href="eof.html"' not in (pub / "ar_only" / "index.html").read_text(encoding="utf-8")

    # Zero broken local links & zero inline <style> across all generated HTML pages
    class _LinkCheck2(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.has_style = False
            self.refs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "style":
                self.has_style = True
            for k, v in attrs:
                if k in ("href", "src") and v:
                    self.refs.append(v)

    for html_path in sorted(pub.rglob("*.html")):
        lc = _LinkCheck2()
        lc.feed(html_path.read_text(encoding="utf-8"))
        assert not lc.has_style, f"Inline <style> in {html_path}"
        for ref in lc.refs:
            if ref.startswith(("http://", "https://", "#", "data:", "javascript:", "mailto:")):
                continue
            rel = ref.split("#", 1)[0].split("?", 1)[0]
            if rel:
                assert (html_path.parent / rel).resolve().exists(), f"Broken {ref!r} in {html_path}"


def test_phase1_visual_polish_theme_lightbox_and_command_palette(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify Phase 1 visual polish, dark-mode Mermaid/canvas sync, Lightbox v2, and lazy search."""
    report_dir = tmp_path / "demo_p1"
    site_dir = tmp_path / "web_site_p1"
    _create_synthetic_report(report_dir)

    script = repo_root / "scripts" / "build-ao-web-report.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(report_dir),
            "--site-dir",
            str(site_dir),
            "--slug",
            "demo_p1",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    home_html = (pub / "index.html").read_text(encoding="utf-8")
    opt_html = (pub / "demo_p1" / "optical.html").read_text(encoding="utf-8")
    tokens_css = (pub / "assets" / "css" / "tokens.css").read_text(encoding="utf-8")
    layout_css = (pub / "assets" / "css" / "layout.css").read_text(encoding="utf-8")
    tables_css = (pub / "assets" / "css" / "tables.css").read_text(encoding="utf-8")
    comp_css = (pub / "assets" / "css" / "components.css").read_text(encoding="utf-8")
    common_js = (pub / "assets" / "js" / "common.js").read_text(encoding="utf-8")
    nav_js = (pub / "assets" / "js" / "nav.js").read_text(encoding="utf-8")

    # Anti-FOUC theme script, reading progress bar, dark-plots toggle, and Command Palette shell
    for page_html in (home_html, opt_html):
        assert 'localStorage.getItem("cacao_theme")' in page_html
        assert 'id="reading-progress"' in page_html
        assert 'id="dark-plots-toggle"' in page_html
        assert 'id="theme-toggle-icon"' in page_html
        assert 'id="global-search-filters"' in page_html
        assert 'id="global-search-status"' in page_html
        # Lazy-loaded search-index.js must NOT be eagerly embedded in page HTML
        assert 'assets/js/search-index.js"' not in page_html

    # search-index.js is still generated on disk for on-demand script injection
    assert (pub / "assets" / "js" / "search-index.js").is_file()
    assert "search-index.js" in nav_js
    assert "ensureSearchIndex" in nav_js
    assert "ArrowDown" in nav_js
    assert "search-mark" in nav_js

    # Theme-aware Mermaid re-rendering on cacao:themechange
    assert "data-mermaid-src" in opt_html or "mermaidSrc" in opt_html
    assert "cacao:themechange" in opt_html
    assert "theme: dark ? 'dark' : 'default'" in opt_html

    # CSS refinements: tabular numerals, scoped prose width, sticky tall tables, dark Mermaid
    assert "color-scheme: dark;" in tokens_css
    assert "--header-h:" in tokens_css
    assert "max-width: 82ch;" in layout_css
    assert ".reading-progress" in layout_css
    assert ".heading-anchor" in layout_css
    assert "font-variant-numeric: tabular-nums;" in tables_css
    assert ".table-wrap.is-tall thead th" in tables_css
    assert "background: var(--surface-alt);" in comp_css
    assert ".lightbox-filmstrip" in comp_css
    assert ".lightbox-stage.is-compare" in comp_css

    # Lightbox v2, theme event emitter, heading anchor copy, and canvas listeners
    assert "cacao:themechange" in common_js
    assert "lb-compare" in common_js
    assert "lb-filmstrip" in common_js
    assert "heading-anchor" in common_js
    assert "is-tall" in common_js
    for js_name in (
        "optical_explorer.js",
        "eof_pf_viewer.js",
        "live_dashboard.js",
        "pyrwfs_explorer.js",
        "eof_regime_explorer.js",
    ):
        txt = (pub / "assets" / "js" / js_name).read_text(encoding="utf-8")
        assert "cacao:themechange" in txt, f"Missing themechange hook in {js_name}"


def test_phase2_hero_explorers_and_comparison_studio(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify Phase 2 hero showcase, Optical/Runtime explorers v2, baseline refs, and Comparison Studio."""
    def_dir = tmp_path / "ao3k_scexao_default_m8"
    s1_dir = tmp_path / "ao3k_stage1"
    _create_synthetic_report(def_dir)
    _create_synthetic_report(s1_dir)

    # Add perturbation, LLOWFS, and compute timeseries to DEFAULT run
    (def_dir / "perturb_timeseries.csv").write_text(
        "frame,t_phys_s,wind_scale,wind_deg,burst_env,cn2_scale,vib_rms_nm,petal_rms_nm,petal_ptv_nm\n"
        + "\n".join(
            f"{i},{i * 0.1:.2f},{1.0 + 0.05 * i:.3f},12.0,{0.45 if i == 5 else 0.05:.2f},1.0,45.0,320.0,640.0"
            for i in range(16)
        )
        + "\n",
        encoding="utf-8",
    )
    (def_dir / "lowfs_light_timeseries.csv").write_text(
        "sample,frame,t_phys_s,frac_lowfs_inst,frac_lowfs_long,frac_pre_lyot_inst,frac_lyot_trans_inst,frac_fpm_abs_inst\n"
        + "\n".join(
            f"{i},{i * 20},{i * 0.1:.2f},0.72,0.71,0.95,0.23,0.05"
            for i in range(16)
        )
        + "\n",
        encoding="utf-8",
    )
    (def_dir / "compute_timeseries.csv").write_text(
        "t_rel_s,phase,sim_cores,total_cores,gpu_util_pct,gpu_power_w,gpu_vram_mib,shm_bw_mb_s,gpu_temp_c\n"
        + "\n".join(
            f"{i * 2.0:.1f},{'calib_stg1' if i < 4 else 'closed_loop_10s'},6.2,8.1,72.0,210.0,6144.0,380.0,64.0"
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )

    # Differentiate Stage 1 metrics so DEFAULT vs STAGE 1 deltas render clearly
    s1_metrics = json.loads((s1_dir / "ao3k_scexao_metrics.json").read_text(encoding="utf-8"))
    s1_metrics["psf_metrics"]["vis"]["final"]["strehl_peak"] = 0.25
    s1_metrics["psf_metrics"]["nir"]["final"]["strehl_peak"] = 0.72
    s1_metrics["wavefront_metrics"]["locations"]["final"]["quad_total_rms_nm"] = 140.0
    (s1_dir / "ao3k_scexao_metrics.json").write_text(json.dumps(s1_metrics) + "\n", encoding="utf-8")

    site_dir = tmp_path / "web_site_p2"
    script = repo_root / "scripts" / "build-ao-web-report.py"
    for rdir, slug, flag in (
        (def_dir, "ao3k_scexao_default_m8", "--default"),
        (s1_dir, "ao3k_stage1", "--stage1"),
    ):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(rdir),
                "--site-dir",
                str(site_dir),
                "--slug",
                slug,
                flag,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    home_html = (pub / "index.html").read_text(encoding="utf-8")
    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")
    opt_html = (pub / "ao3k_scexao_default_m8" / "optical.html").read_text(encoding="utf-8")
    rt_html = (pub / "ao3k_scexao_default_m8" / "runtime.html").read_text(encoding="utf-8")
    base_js = (pub / "assets" / "js" / "baseline-refs.js").read_text(encoding="utf-8")

    # 1. Front-page Hero Showcase + DEFAULT vs STAGE 1 delta chips + deep link
    assert 'class="hero-banner hero-split"' in home_html
    assert 'class="hero-showcase"' in home_html
    assert "wfs_psf_short_evolution.mp4" in home_html
    assert "vs S1" in home_html
    assert "?cmp=ao3k_scexao_default_m8,ao3k_stage1&amp;tab=visual" in home_html

    # 2. Optical Explorer v2: Perturbations, LLOWFS, Linked Strip, Smooth, FFT, Baseline, Export
    assert 'data-opt-tab="perturb"' in opt_html
    assert 'data-opt-tab="lowfs"' in opt_html
    assert 'data-opt-tab="strip"' in opt_html
    assert 'id="opt-smooth-sel"' in opt_html
    assert 'data-opt-domain="fft"' in opt_html
    assert 'id="opt-baseline-sel"' in opt_html
    assert 'id="opt-export-png"' in opt_html
    assert 'id="opt-export-csv"' in opt_html
    assert "perturb_timeseries" in opt_html
    assert "lowfs_timeseries" in opt_html
    assert "Peak wind gust" in opt_html

    # 3. Shared baseline-refs.js contains both DEFAULT and STAGE 1
    assert "window.CACAO_BASELINE_REFS=" in base_js
    assert '"default"' in base_js
    assert '"stage1"' in base_js

    # 4. Runtime Explorer v2: Interactive Compute Timeline
    assert 'id="rt-timeline-panel"' in rt_html
    assert 'id="rt-ts-canvas"' in rt_html
    assert "phase_spans" in rt_html

    # 5. Comparison Studio: Delta mode, Scatter, Visual A/B Curtain, Param Diff Matrix, Share link
    assert 'id="sim-delta-grp"' in sims_html
    assert 'data-delta-mode="default"' in sims_html
    assert 'data-delta-mode="stage1"' in sims_html
    assert 'data-cmp-tab="scatter"' in sims_html
    assert 'data-cmp-tab="visual"' in sims_html
    assert 'data-cmp-tab="diff"' in sims_html
    assert 'id="cmp-share-btn"' in sims_html
    assert 'data-metric="nir_sr_pct"' in sims_html
    assert '"figures":[' in sims_html
    assert "psf_comparison_2x3.png" in sims_html


def test_phase3_flagship_studios_and_live_runner_upgrades(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify Phase 3 Video Studio, Interactive Bench SVG, Turbulence Sandbox, Live Flow & Runner."""
    rep_dir = tmp_path / "p3_sim"
    _create_synthetic_report(rep_dir)
    # Multi-component .bench so Interactive SVG Optical Train renders
    (rep_dir / "ao3k_scexao.bench").write_text(
        "\n".join(
            [
                '[bench]',
                'name = "subaru_ao3k_scexao"',
                'out_beam = "b_pup"',
                '',
                '[dm.ao3k]',
                'in = "b_pup"',
                'out = "b_post_stg1"',
                '',
                '[splitter.dichroic_stg1]',
                'in = "b_post_stg1"',
                'out_refl = "b_nir_wfs"',
                'out_trans = "b_stg2_in"',
                '',
                '[pyrwfs.wfs_nir]',
                'in = "b_nir_wfs"',
                'out = "csim_wfs_nir"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    site_dir = tmp_path / "web_site_p3"
    script = repo_root / "scripts" / "build-ao-web-report.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(rep_dir),
            "--site-dir",
            str(site_dir),
            "--slug",
            "p3_sim",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    opt_html = (pub / "p3_sim" / "optical.html").read_text(encoding="utf-8")
    cfg_html = (pub / "p3_sim" / "config.html").read_text(encoding="utf-8")
    turb_html = (pub / "turbulence" / "index.html").read_text(encoding="utf-8")
    algo_html = (pub / "algorithms" / "index.html").read_text(encoding="utf-8")
    live_html = (pub / "live" / "index.html").read_text(encoding="utf-8")
    run_html = (pub / "run" / "index.html").read_text(encoding="utf-8")

    # 1. Synchronized WFS/PSF Telemetry Video Studio
    assert 'id="telemetry-video-studio"' in opt_html
    assert 'id="vs-video"' in opt_html
    assert 'id="vs-scrubber-canvas"' in opt_html
    assert 'id="video-studio-data"' in opt_html
    assert "video_studio.js" in opt_html
    assert (pub / "assets" / "js" / "video_studio.js").is_file()

    # 2. Interactive SVG Optical Bench Diagram
    assert 'id="bench-svg-panel"' in cfg_html
    assert 'id="bench-svg-stage"' in cfg_html
    assert 'id="bench-inspector"' in cfg_html
    assert 'id="bench-topology-data"' in cfg_html
    assert '"header":"dm.ao3k"' in cfg_html

    # 3. Live Turbulence Profile & Subaru 4-Petal Pupil Sandbox + Runner Bridges
    assert 'id="tc-sandbox"' in turb_html
    assert 'id="tc-profile-canvas"' in turb_html
    assert 'id="tc-pupil-canvas"' in turb_html
    assert 'id="tc-launch-runner"' in turb_html
    assert '"layers":[' in turb_html
    assert 'id="algo-pipe-launch-runner"' in algo_html
    algo_js = (pub / "assets" / "js" / "algorithms.js").read_text(encoding="utf-8")
    assert "matchesPresetCodes" not in algo_js
    assert "matchesStage1Config()" in algo_js
    assert "collectPipeTransitive" in algo_js

    # 4. Live Monitor & Simulation Runner Upgrades
    assert 'id="live-pause-btn"' in live_html
    assert 'id="live-notify-btn"' in live_html
    assert 'id="live-flow-svg"' in live_html
    assert 'id="live-chart-strehl-tip"' in live_html
    assert 'id="run-scenario-grid"' in run_html
    assert 'id="run-physics-strip"' in run_html
    assert 'id="rp-r0"' in run_html


def test_dynamic_figure_cards_sim_turbulence_and_tech_report(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify in-place Dynamic Figure Cards, Static PNG download/toggle, heatmaps, and CSV pivot."""
    import re

    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf"
        b"\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    site_dir = tmp_path / "web_site_dyn"
    script = repo_root / "scripts" / "build-ao-web-report.py"

    # 1. Synthetic simulation with CSV/DAT/JSON-backed figures
    sim_dir = tmp_path / "dyn_sim"
    sim_dir.mkdir(parents=True)
    for fn in (
        "wf_strehl_timeseries_4x1.png",
        "mlat_latency_1x2.png",
        "modal_gains_1x2.png",
        "psf_radial_profiles.png",
        "adc_dispersion_summary.png",
        "perturb_summary_2x2.png",
        "chromatic_passbands_2x1.png",
        "psf_comparison_2x3.png",
    ):
        (sim_dir / fn).write_bytes(png_bytes)

    (sim_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Dynamic Graphs Test Simulation",
                "",
                "## Polychromatic Passbands",
                "",
                "![Chromatic Passbands](chromatic_passbands_2x1.png)",
                "",
                "## Optical Performance",
                "",
                "![WFE & Strehl](wf_strehl_timeseries_4x1.png)",
                "",
                "![Latency](mlat_latency_1x2.png)",
                "",
                "![Modal Gains](modal_gains_1x2.png)",
                "",
                "![Radial PSF](psf_radial_profiles.png)",
                "",
                "![ADC Dispersion](adc_dispersion_summary.png)",
                "",
                "![Perturbations](perturb_summary_2x2.png)",
                "",
                "![PSF Raster](psf_comparison_2x3.png)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (sim_dir / "wf_timeseries.csv").write_text(
        "t_phys_s,raw_nm,stg1_nm,final_nm,final_in_ctrl_nm,final_out_ctrl_nm\n"
        + "\n".join(
            f"{i*0.05:.3f},{600+i},{120-i*0.5:.2f},{45-i*0.2:.2f},{30-i*0.1:.2f},32.0"
            for i in range(40)
        )
        + "\n",
        encoding="utf-8",
    )
    (sim_dir / "strehl_timeseries.csv").write_text(
        "t_phys_s,vis_final_sr,nir_final_sr\n"
        + "\n".join(f"{i*0.05:.3f},{0.60+i*0.002:.4f},{0.91+i*0.001:.4f}" for i in range(40))
        + "\n",
        encoding="utf-8",
    )
    (sim_dir / "perturb_timeseries.csv").write_text(
        "t_s,wind_scale,wind_deg,burst_env,cn2_scale,vib_rms_nm,vib_tip_nm,vib_tilt_nm,vib_foc_nm,petal_rms_nm,petal_ptv_nm\n"
        + "\n".join(
            f"{i*0.1:.2f},{1.0+0.1*(i%3):.2f},{5.0*(i%4):.1f},0.2,1.1,44.0,30.0,28.0,8.0,500.0,1100.0"
            for i in range(30)
        )
        + "\n",
        encoding="utf-8",
    )
    (sim_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "loops": {
                    "stage1_ao3k": {
                        "mgain_curve": [0.45, 0.42, 0.38, 0.30, 0.20, 0.10],
                        "mlat": {
                            "phys_frame_ms": 1.0,
                            "latency_fr": 2.15,
                            "latency_phys_ms": 2.15,
                            "dt_raw_fr": [-1.0, 0.0, 1.0, 2.0, 2.5, 3.0],
                            "val_raw": [0.00012, 0.00015, 0.00045, 0.00420, 0.00310, 0.00060],
                            "dt_med_fr": [-1.0, 0.0, 1.0, 2.15, 3.0],
                            "val_med": [0.00012, 0.00016, 0.00050, 0.00435, 0.00058],
                            "fit": {
                                "base_fit": 0.00012,
                                "amp_fit": 0.0042,
                                "tau_fit_fr": 2.15,
                                "sigma_fit_fr": 0.42,
                                "r2": 0.98,
                            },
                        },
                    },
                    "stage2_scexao": {
                        "mgain_curve": [0.35, 0.32, 0.28, 0.22],
                        "mlat": {
                            "phys_frame_ms": 0.5,
                            "latency_fr": 1.85,
                            "latency_phys_ms": 0.925,
                            "dt_raw_fr": [-1.0, 1.0, 1.85, 3.0],
                            "val_raw": [0.0001, 0.0005, 0.0038, 0.0004],
                            "dt_med_fr": [-1.0, 1.0, 1.85, 3.0],
                            "val_med": [0.0001, 0.0005, 0.0039, 0.0004],
                        },
                    },
                },
                "psf_metrics": {
                    "vis": {
                        "ld_mas": 19.4,
                        "dl": {
                            "rad_mas": [0.0, 10.0, 20.0, 40.0, 80.0],
                            "rad_ld": [0.0, 0.52, 1.03, 2.06, 4.12],
                            "rad_prof": [1.0, 0.35, 0.02, 0.005, 0.0008],
                            "ee_grid_mas": [0.0, 10.0, 20.0, 40.0, 80.0],
                            "ee_grid_val": [0.0, 0.42, 0.78, 0.89, 0.96],
                            "strehl_peak": 1.0,
                            "ee50_radius_mas": 12.1,
                        },
                        "final": {
                            "rad_mas": [0.0, 10.0, 20.0, 40.0, 80.0],
                            "rad_ld": [0.0, 0.52, 1.03, 2.06, 4.12],
                            "rad_prof": [0.68, 0.24, 0.018, 0.007, 0.002],
                            "ee_grid_mas": [0.0, 10.0, 20.0, 40.0, 80.0],
                            "ee_grid_val": [0.0, 0.30, 0.58, 0.74, 0.86],
                            "strehl_peak": 0.68,
                            "ee50_radius_mas": 17.4,
                        },
                    },
                    "nir": {
                        "ld_mas": 42.8,
                        "dl": {
                            "rad_mas": [0.0, 20.0, 40.0, 80.0, 160.0],
                            "rad_ld": [0.0, 0.47, 0.93, 1.87, 3.74],
                            "rad_prof": [1.0, 0.38, 0.025, 0.006, 0.001],
                            "ee_grid_mas": [0.0, 20.0, 40.0, 80.0, 160.0],
                            "ee_grid_val": [0.0, 0.44, 0.80, 0.91, 0.97],
                            "strehl_peak": 1.0,
                            "ee50_radius_mas": 24.5,
                        },
                        "final": {
                            "rad_mas": [0.0, 20.0, 40.0, 80.0, 160.0],
                            "rad_ld": [0.0, 0.47, 0.93, 1.87, 3.74],
                            "rad_prof": [0.92, 0.34, 0.023, 0.007, 0.0015],
                            "ee_grid_mas": [0.0, 20.0, 40.0, 80.0, 160.0],
                            "ee_grid_val": [0.0, 0.40, 0.74, 0.86, 0.94],
                            "strehl_peak": 0.92,
                            "ee50_radius_mas": 26.8,
                        },
                    },
                },
                "adc_dispersion": {
                    "config": {"zenith_deg": 45.0, "lam_ref_um": 1.25},
                    "curves": {
                        "lambda_um": [0.60, 0.80, 1.25, 1.65, 2.20],
                        "atm_mas": [180.0, 75.0, 0.0, -25.0, -40.0],
                        "adc_mas": [-174.0, -72.0, 0.0, 24.0, 38.0],
                        "res_par_mas": [6.0, 3.0, 0.0, -1.0, -2.0],
                    },
                    "bands": {
                        "vis": {"atm_mas": 95.0, "res_mas": 4.2, "ld_mas": 19.4},
                        "h": {"atm_mas": 28.0, "res_mas": 1.5, "ld_mas": 42.8},
                    },
                },
                "chromaticity": {
                    "lambda_bins_um": [0.60, 0.80, 1.20, 1.65],
                    "beams": {"b_pup": {"ph_s_per_um": [4e9, 3e9, 2e9, 1e9]}},
                    "sensors": [
                        {
                            "id": "vis_sci",
                            "chan_lam_um": [0.70, 0.75, 0.80],
                            "chan_weight": [0.3, 0.4, 0.3],
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    res_sim = subprocess.run(
        [sys.executable, str(script), "--report-dir", str(sim_dir), "--site-dir", str(site_dir), "--slug", "dyn_sim"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_sim.returncode == 0, res_sim.stderr + res_sim.stdout

    # 2. Synthetic technical report with 2D heatmap CSV + generic CSV match
    tr_dir = tmp_path / "dyn_tr"
    tr_dir.mkdir(parents=True)
    for fn in ("fig5_2d_maps_el_az_vis_i.png", "fig_custom.png"):
        (tr_dir / fn).write_bytes(png_bytes)
    (tr_dir / "study_meta.json").write_text(
        json.dumps({"report_type": "tech_report", "domain": "atmosphere-optics", "title": "Dynamic Tech Study"}),
        encoding="utf-8",
    )
    (tr_dir / "REPORT.md").write_text(
        "# Dynamic Tech Study\n\n![El-Az Map](fig5_2d_maps_el_az_vis_i.png)\n\n![Custom Curve](fig_custom.png)\n",
        encoding="utf-8",
    )
    hm_rows = ["band_key,el_deg,zenith_deg,az_phi_deg,def_pv_mas,opt_pv_mas,gain_pv,opt_pup_pv_pct,opt_sat"]
    for el in (30.0, 60.0, 90.0):
        for az in (0.0, 90.0, 180.0):
            hm_rows.append(f"VIS_600_800,{el},{90-el},{az},15.0,{1.0+el/100:.2f},10.0,0.05,{1 if el < 35 else 0}")
    (tr_dir / "fig5_2d_maps_el_az_vis_i.csv").write_text("\n".join(hm_rows) + "\n", encoding="utf-8")
    (tr_dir / "fig_custom.csv").write_text("x_hz,y_nm,z_nm\n10,12.5,4.1\n20,8.2,3.0\n40,5.1,2.2\n", encoding="utf-8")

    res_tr = subprocess.run(
        [sys.executable, str(script), "--report-dir", str(tr_dir), "--site-dir", str(site_dir), "--slug", "dyn_tr"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_tr.returncode == 0, res_tr.stderr + res_tr.stdout

    pub = site_dir / "public"
    opt_html = (pub / "dyn_sim" / "optical.html").read_text(encoding="utf-8")
    cfg_html = (pub / "dyn_sim" / "config.html").read_text(encoding="utf-8")
    turb_html = (pub / "turbulence" / "index.html").read_text(encoding="utf-8")
    tr_html = (pub / "dyn_tr" / "index.html").read_text(encoding="utf-8")

    # Simulation non-redundant dynamic cards (mlat, modal_gains, psf_radial, adc_dispersion)
    # Redundant explorer duplicates (wf_strehl, perturb) and rasters (psf_comparison) stay static!
    assert opt_html.count("dyn-fig-card") == 4
    assert 'data-dyn-view="dynamic"' in opt_html
    assert 'data-dyn-view="static"' in opt_html
    assert 'class="btn-sm dyn-dl-static" href="mlat_latency_1x2.png" download' in opt_html
    assert 'class="btn-sm dyn-dl-static" href="psf_radial_profiles.png" download' in opt_html
    assert 'class="btn-sm dyn-dl-static" href="adc_dispersion_summary.png" download' in opt_html
    assert 'href="wf_strehl_timeseries_4x1.png" download' not in opt_html
    assert 'href="perturb_summary_2x2.png" download' not in opt_html
    assert 'src="wf_strehl_timeseries_4x1.png"' in opt_html
    assert 'src="psf_comparison_2x3.png"' in opt_html
    assert "dynamic_charts.js" in opt_html
    assert "dyn-fig-card" in cfg_html and 'src="chromatic_passbands_2x1.png"' in cfg_html
    assert "dynamic_charts.js" in cfg_html

    # Turbulence page: 2 curated dynamic charts (profile+3D wind column, vibrations); wind_dynamics & petaling stay static
    assert turb_html.count("dyn-fig-card") == 2
    assert 'href="turb_profile_and_spectrum_2x2.png" download' in turb_html
    assert 'href="turb_vibrations_2x2.png" download' in turb_html
    assert 'href="turb_petaling_lwe_2x2.png" download' not in turb_html
    assert '"type":"wind3d"' in turb_html
    assert "dynamic_charts.js" in turb_html

    # Tech report: 3D polar sky dome + log-color heatmap + generic fallback + CSV Pivot Explorer
    assert tr_html.count("dyn-fig-card") >= 3  # fig5 + fig_custom + pivot card
    assert '"type":"surface3d"' in tr_html
    assert '"type":"heatmap"' in tr_html
    assert '"log_z":true' in tr_html
    assert '"type":"pivot"' in tr_html
    assert 'id="interactive-dataset-explorer"' in tr_html
    assert 'href="fig5_2d_maps_el_az_vis_i.png" download' in tr_html
    assert "dynamic_charts.js" in tr_html

    # Validate every embedded dyn-chart-spec JSON across all generated pages
    for page_txt in (opt_html, cfg_html, turb_html, tr_html):
        assert "<style" not in page_txt.lower()
        specs = re.findall(
            r'<script type="application/json" class="dyn-chart-spec">(.*?)</script>',
            page_txt,
            flags=re.DOTALL,
        )
        assert specs, "Expected embedded dynamic chart specs"
        for raw in specs:
            parsed = json.loads(raw.replace("<\\/", "</"))
            assert isinstance(parsed, dict)

    # Verify engine JS capabilities staged in public/assets/js/dynamic_charts.js
    dyn_js = (pub / "assets" / "js" / "dynamic_charts.js").read_text(encoding="utf-8")
    for token in (
        "Measure Δ",
        "PSD (FFT)",
        "Log X",
        "Log Y",
        "exportSnapshotPNG",
        "exportCSV",
        "openFullscreen",
        "_drawHeatmapSlices",
        "computeHannPSD",
        "cacao:themechange",
        "adaptColor",
        "_drawSurface3DPanel",
        "_drawWind3DPanel",
        "_drawCurve3DPanel",
        "_drawTensor3DPanel",
        "log_z",
        "reverse_x",
        "y2_scale",
        "sat_mask",
        "swim_bands",
    ):
        assert token in dyn_js, f"Missing interactive feature token {token!r} in dynamic_charts.js"


def test_dynamic_figure_static_parity_and_3d_views(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Wave 4 regression suite: verify static-vs-dynamic parity, 3D views, and non-redundancy."""
    import struct

    sys.path.insert(0, str(repo_root / "scripts"))
    from report_site.extractors.chart_specs import (
        extract_sim_dynamic_charts,
        extract_tech_report_dynamic_charts,
        extract_turbulence_dynamic_charts,
    )
    from report_site.markdown.parser import render_dynamic_figure_card

    # 1. Turbulence parity checks
    turb = extract_turbulence_dynamic_charts()
    assert set(turb.keys()) == {"turb_profile_and_spectrum_2x2.png", "turb_vibrations_2x2.png"}

    prof = turb["turb_profile_and_spectrum_2x2.png"]
    assert len(prof["views"]) == 2
    p2x2 = prof["views"][0]["panels"]
    assert len(p2x2) == 4
    # Panel 1: BL/FA per-bar colors
    assert len(p2x2[0]["series"][0]["colors"]) == len(p2x2[0]["categories"])
    # Panel 2: speed reference circles + Cn2-scaled marker sizes
    assert len(p2x2[1]["circles"]) >= 3
    assert len(p2x2[1]["series"][0]["marker_sizes"]) == len(p2x2[1]["series"][0]["x"])
    # Panel 3: structure function sqrt(D_OPD) in nm (not spatial PSD k^-11/3)
    assert "D_OPD" in p2x2[2]["title"] and p2x2[2]["y_unit"] == "nm"
    # Panel 4: dual Y-axis with Pupil OPD RMS on y_axis=2 and r0 @ 1.65 um
    assert any(s.get("y_axis") == 2 for s in p2x2[3]["series"])
    assert any("1.65" in s["name"] for s in p2x2[3]["series"])
    # View 2: 3D wind column
    assert prof["views"][1]["type"] == "wind3d"

    vib = turb["turb_vibrations_2x2.png"]
    assert len(vib["panels"]) == 4
    # Panel 1: Z2-Z6 AR(2) PSD (5 Zernike series)
    assert len(vib["panels"][0]["series"]) == 5
    # Panel 2: Reverse-cumulative RMS (>= f) decreases monotonically with frequency
    rcum_y = vib["panels"][1]["series"][0]["y"]
    assert rcum_y[0] > rcum_y[-1] and rcum_y[0] > 40.0 and rcum_y[-1] < 5.0
    # Panel 3: 0.5 s stochastic beating realization
    assert vib["panels"][2]["x"][-1] >= 490.0 and len(vib["panels"][2]["series"]) == 4
    # Panel 4: Per-line RMS bar chart
    assert vib["panels"][3]["type"] == "bar"

    # 2. Pure-stdlib 3D tensor .npy reader for dm64_dyn_rm_calib (runs even without _work/)
    dm_dir = tmp_path / "dm64_dyn_rm_calib"
    (dm_dir / "raw_calib").mkdir(parents=True)
    n_tau, n_m = 24, 28
    hdr = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({n_tau}, {n_m}, {n_m}), }}".encode("ascii")
    pad_len = (16 - (10 + len(hdr) + 1) % 16) % 16
    hdr_padded = hdr + b" " * pad_len + b"\n"
    vals = []
    for k in range(n_tau):
        env = 0.0 if k < 8 else (1.0 - 0.5 ** (k - 7))
        for i in range(n_m):
            for j in range(n_m):
                vals.append(env if i == j else (0.04 * env if abs(i - j) == 1 else 0.0))
    npy_bytes = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr_padded)) + hdr_padded + struct.pack(f"<{len(vals)}f", *vals)
    (dm_dir / "raw_calib" / "modal28_m3_norm.npy").write_bytes(npy_bytes)
    (dm_dir / "dm64_dyn_rm_metrics.json").write_text(
        json.dumps({"dt_us": 125.0, "q0_bin": 8, "n_modes": 28, "n_bins": n_tau}),
        encoding="utf-8",
    )
    dm_charts, _ = extract_tech_report_dynamic_charts(dm_dir, "dm64_dyn_rm_calib", src_dir=dm_dir)
    assert "dm64_3drm_modal_28x28_2x2.png" in dm_charts
    dm_sp = dm_charts["dm64_3drm_modal_28x28_2x2.png"]
    assert dm_sp["views"][0]["type"] == "tensor3d"
    assert len(dm_sp["views"][0]["lags_ms"]) == len(dm_sp["views"][0]["slices"])
    assert len(dm_sp["views"][0]["slices"][0]) == 28
    assert dm_sp["views"][1]["type"] == "multi" and len(dm_sp["views"][1]["panels"]) == 2

    # 3. default_view="static" + 3D badge HTML rendering check
    wl_dir = tmp_path / "sim_wl"
    wl_dir.mkdir()
    (wl_dir / "windlayers_summary.json").write_text(
        json.dumps(
            {
                "layers": [
                    {"index": 0, "vx_mps": 6.5, "vy_mps": -2.1, "speed_mps": 6.8, "z_m": 2500.0, "zerr_m": 400.0, "coh": 0.15, "frac_k": 0.36},
                    {"index": 1, "vx_mps": 14.0, "vy_mps": -4.0, "speed_mps": 14.6, "z_m": 8000.0, "zerr_m": 300.0, "coh": 0.85, "frac_k": 0.04},
                ],
                "ground_truth_layers": [
                    {"index": 0, "vx_mps": 6.2, "vy_mps": -2.0, "z_los_m": 2400.0, "cn2_frac": 0.36, "regime": "BL"},
                    {"index": 1, "vx_mps": 15.0, "vy_mps": -3.0, "z_los_m": 8500.0, "cn2_frac": 0.04, "regime": "Free Atm"},
                ],
            }
        ),
        encoding="utf-8",
    )
    sim_charts = extract_sim_dynamic_charts(wl_dir, {})
    assert list(sim_charts.keys()) == ["pyrwfs_windlayers_2x2.png"]
    wl_sp = sim_charts["pyrwfs_windlayers_2x2.png"]
    assert wl_sp["default_view"] == "static"
    assert wl_sp["views"][0]["type"] == "wind3d"
    # Symbol size scales strictly with WFE amplitude (sqrt(frac_k) & sqrt(cn2_frac)), NOT coherence
    rec_pts = wl_sp["views"][0]["series"][0]["points"]
    gt_pts = wl_sp["views"][0]["series"][1]["points"]
    assert rec_pts[0]["r"] > rec_pts[1]["r"] * 2.0  # sqrt(0.36)=0.6 vs sqrt(0.04)=0.2 (3x WFE amp)
    assert abs(rec_pts[0]["r"] - gt_pts[0]["r"]) < 0.2  # same common WFE-amp scale for rec & truth
    alt_panels = wl_sp["views"][1]["panels"]
    assert len(alt_panels[0]["series"][0]["marker_sizes"]) == 2
    assert len(alt_panels[1]["series"][0]["marker_sizes"]) == 2
    card_html = render_dynamic_figure_card("Wind Layers", "pyrwfs_windlayers_2x2.png", wl_sp)
    assert 'data-dyn-state="static"' in card_html
    assert "Static + 3D" in card_html
    assert 'class="dyn-fig-live hidden"' in card_html

    # 4. Real _work/ parity assertions (when workspace reports are present on disk)
    work = repo_root / "_work"
    if (work / "chromatic_dispersion_report" / "fig1_instrument_dispersion_and_aberrations.csv").is_file():
        cd_dir = work / "chromatic_dispersion_report"
        cd_charts, _ = extract_tech_report_dynamic_charts(cd_dir, "chromatic_dispersion_report", src_dir=cd_dir)
        assert len(cd_charts) == 8
        assert len(cd_charts["fig1_instrument_dispersion_and_aberrations.png"]["panels"]) == 4
        assert len(cd_charts["fig2_instrument_band_budget_summary.png"]["panels"]) == 4
        # fig3/fig4: phi defaults to 90 deg, non-flat X=dAz, 1 l/D circle, curve3d view
        f3 = cd_charts["fig3_2d_dispersion_trajectories_vis_i.png"]
        phi_grp = next(g for g in f3["view_groups"] if g["key"] == "phi")
        assert str(phi_grp.get("default", phi_grp["options"][0]["val"])) == "90"
        v2d = next(v for v in f3["views"] if v["id"] == "VIS_600_800|90|2d")
        assert "Az" in v2d["x_label"] and "El" in v2d["y_label"]
        assert v2d["circles"] and any(s.get("hidden_by_default") for s in v2d["series"])
        opt_s = next(s for s in v2d["series"] if not s.get("hidden_by_default"))
        assert max(opt_s["x"]) - min(opt_s["x"]) > 0.0
        assert any(v.get("type") == "curve3d" for v in f3["views"])
        # fig5/fig6: log_z, sat_mask, polar surface3d
        f5 = cd_charts["fig5_2d_maps_el_az_vis_i.png"]
        s3d = next(v for v in f5["views"] if v.get("type") == "surface3d")
        hm = next(v for v in f5["views"] if v.get("type") == "heatmap")
        assert s3d["polar"] is True and s3d["log_z"] is True and hm["log_z"] is True
        assert hm.get("sat_mask") is not None
        # fig7: log_y, reverse_x, all 3 azimuths
        f7 = cd_charts["fig7_elevation_azimuth_curves_all_bands.png"]
        assert f7["views"][0]["log_y"] is True and f7["views"][0]["reverse_x"] is True
        assert len(f7["views"][0]["series"]) >= 6
        # fig8: 4 panels incl. hardware_swap
        f8 = cd_charts["fig8_adc_angles_pupil_shear_and_configs.png"]
        assert len(f8["panels"]) == 4

    if (work / "chromaticity_report" / "chromaticity_report_data.json").is_file():
        ch_dir = work / "chromaticity_report"
        ch_charts, _ = extract_tech_report_dynamic_charts(ch_dir, "chromaticity_report", src_dir=ch_dir)
        assert "fig1_atmospheric_model_and_phase_scaling.png" not in ch_charts
        assert ch_charts["fig2_chromatic_wfe_vs_zenith.png"]["views"][0]["panels"][0]["log_y"] is True
        f4 = ch_charts["fig4_dual_wavelength_extrapolation_performance.png"]
        assert f4["views"][0]["panels"][1]["log_x"] is True and f4["views"][0]["panels"][1]["log_y"] is True
        assert sum(1 for v in f4["views"] if v.get("type") == "surface3d") == 2
        assert ch_charts["fig5_engineering_trades_and_baselines.png"]["default_view"] == "static"

    if (work / "framerate_report" / "framerate_metrics.json").is_file():
        fr_dir = work / "framerate_report"
        fr_charts, _ = extract_tech_report_dynamic_charts(fr_dir, "framerate_report", src_dir=fr_dir)
        assert len(fr_charts["fig2_master_wfe_vs_framerate_2x2.png"]["panels"]) == 4
        assert len(fr_charts["fig3_spatial_resolution_and_dm_cutoff_2x2.png"]["panels"]) == 4

    if (work / "predictive_control_report" / "predictive_control_comparison.json").is_file():
        pr_dir = work / "predictive_control_report"
        pr_charts, _ = extract_tech_report_dynamic_charts(pr_dir, "predictive_control_report", src_dir=pr_dir)
        assert "ar_order_psf_and_compute_2x3.png" not in pr_charts
        ar_sp = pr_charts["ar_order_optical_coro_summary_2x3.png"]
        assert len(ar_sp["panels"]) == 6
        assert len(ar_sp["panels"][0]["categories"]) == 8

    if (work / "unmod_pyrwfs_bias_report" / "unmod_bias_metrics.json").is_file():
        ub_dir = work / "unmod_pyrwfs_bias_report"
        ub_charts, _ = extract_tech_report_dynamic_charts(ub_dir, "unmod_pyrwfs_bias_report", src_dir=ub_dir)
        assert set(ub_charts.keys()) == {"fig2_unmod_bias_modulation_scaling.png"}
        ub2 = ub_charts["fig2_unmod_bias_modulation_scaling.png"]
        assert ub2["default_view"] == "static"
        assert any(v.get("type") == "surface3d" for v in ub2["views"])

    for static_slug in ("calib_2wfs1dm_report", "dm_dynamics_report", "dm_preshaper_demo"):
        sd = work / static_slug
        if sd.is_dir():
            sc, _ = extract_tech_report_dynamic_charts(sd, static_slug, src_dir=sd)
            assert sc == {}, f"Expected static-only figures for {static_slug}, got {list(sc.keys())}"


def test_optical_page_deduplication_and_subpage_routing(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify optical.html removes duplicated EOF/video/calib/perturbation blocks & routes cleanly."""
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf"
        b"\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    sim_dir = tmp_path / "dedup_sim"
    sim_dir.mkdir(parents=True)
    for fn in (
        "psf_comparison_2x3.png",
        "psf_radial_profiles.png",
        "wf_stats_2x3.png",
        "wf_strehl_timeseries_4x1.png",
        "perturb_summary_2x2.png",
        "psf_inst_vis_5x3.png",
        "dm_samples_5x4.png",
        "wfs_samples_5x4.png",
        "modal_gains_1x2.png",
        "modal_ctrl_dynamics_3x2.png",
        "mlat_latency_1x2.png",
        "selfrm_summary_2x4.png",
        "predictive_control_summary_2x2.png",
        "eof_pf_matrix_3d.png",
        "eof_pf_lag_slices.png",
        "pyrwfs_flux_strehl_2x2.png",
    ):
        (sim_dir / fn).write_bytes(png_bytes)
    for mp4 in ("wfs_psf_short_evolution.mp4", "wfs_psf_full_evolution.mp4"):
        (sim_dir / mp4).write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

    (sim_dir / "pyrwfs_tlm_summary.json").write_text(
        json.dumps(
            {
                "stages": {
                    "stage1": {
                        "label": "Stage 1",
                        "rate_hz": 1000.0,
                        "f_pup_mean": 0.78,
                        "strehl_proxy_mean": 0.62,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (sim_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "predictive_control": {
                    "enabled": True,
                    "pf_mode": "eof",
                    "pf_blocksize": 32,
                    "pf_order": 24,
                    "stage1": {"pflatency_fr": 2.4, "var_red_pct": 52.0},
                },
                "loops": {
                    "stage1_ao3k": {
                        "mgain_curve": [0.45, 0.40, 0.32, 0.20],
                        "mlat": {
                            "phys_frame_ms": 1.0,
                            "latency_fr": 2.1,
                            "latency_phys_ms": 2.1,
                            "dt_med_fr": [-1.0, 0.0, 2.1, 4.0],
                            "val_med": [0.0001, 0.0002, 0.0041, 0.0003],
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (sim_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Deduplication Test Run",
                "",
                "## Long-Exposure PSF Summary",
                "",
                "| Band | Strehl |",
                "| :--- | ---: |",
                "| H | 83.0% |",
                "",
                "## Wavefront OPD Statistics (20000 frames, 10.00 s)",
                "",
                "| Plane | RMS [nm] |",
                "| :--- | ---: |",
                "| Final | 110.0 |",
                "",
                "## PSOL Predictive Control Performance (`Block-EOF(B=32, P=24)`)",
                "",
                "![Pred Summary](predictive_control_summary_2x2.png)",
                "",
                "![3D PF](eof_pf_matrix_3d.png)",
                "",
                "### Closed-Loop Modal Whiteness Audit (`cacao-fpsexec-modalwhite`)",
                "",
                "| Stage | `Q_vw_b0` |",
                "| :--- | ---: |",
                "| Stage 1 | `80.51` |",
                "",
                "## Temporal Evolution Summary",
                "",
                "### Pupil RMS Wavefront Error vs Time",
                "",
                "| Plane | Mean [nm] |",
                "| :--- | ---: |",
                "| Final | 106.9 |",
                "",
                "### Short-Timescale WFS & PSF Evolution (Video)",
                "",
                "![Short](wfs_psf_short_evolution.mp4)",
                "",
                "### Full-Duration Real-Time WFS & PSF Evolution (Video)",
                "",
                "![Full](wfs_psf_full_evolution.mp4)",
                "",
                "## Figures",
                "",
                "### Long-Exposure PSF & Wavefront Summary",
                "",
                "- ![PSF Comp](psf_comparison_2x3.png)",
                "- ![PSF Rad](psf_radial_profiles.png)",
                "- ![WF Stats](wf_stats_2x3.png)",
                "",
                "### Time-Series & Sampled Instant Snapshots (S1-S5)",
                "",
                "- ![TS](wf_strehl_timeseries_4x1.png)",
                "- ![Perturb](perturb_summary_2x2.png)",
                "- ![Vis Inst](psf_inst_vis_5x3.png)",
                "- ![DM Inst](dm_samples_5x4.png)",
                "- ![WFS Inst](wfs_samples_5x4.png)",
                "",
                "### Loop Calibration, Latency & Modal Control",
                "",
                "- ![Modal Gains](modal_gains_1x2.png)",
                "- ![Modal Ctrl Dynamics](modal_ctrl_dynamics_3x2.png)",
                "- ![Latency](mlat_latency_1x2.png)",
                "- ![selfRM](selfrm_summary_2x4.png)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    site_dir = tmp_path / "web_dedup"
    script = repo_root / "scripts" / "build-ao-web-report.py"
    res = subprocess.run(
        [sys.executable, str(script), "--report-dir", str(sim_dir), "--site-dir", str(site_dir), "--slug", "dedup_sim"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public" / "dedup_sim"
    opt_html = (pub / "optical.html").read_text(encoding="utf-8")
    eof_html = (pub / "eof.html").read_text(encoding="utf-8")
    cfg_html = (pub / "config.html").read_text(encoding="utf-8")
    pyr_html = (pub / "pyrwfs.html").read_text(encoding="utf-8")

    # 1. optical.html has ZERO duplicated EOF, video, loop-calibration, perturbation, or PyWFS-snapshot blocks
    assert opt_html.count("<video ") == 1
    assert 'id="vs-video"' in opt_html
    assert 'id="eof-pf-panel"' not in opt_html
    assert "predictive_control_summary_2x2.png" not in opt_html
    assert "eof_pf_matrix_3d.png" not in opt_html
    assert "Closed-Loop Modal Whiteness Audit" not in opt_html
    assert "perturb_summary_2x2.png" not in opt_html
    assert "modal_gains_1x2.png" not in opt_html
    assert "modal_ctrl_dynamics_3x2.png" not in opt_html
    assert "mlat_latency_1x2.png" not in opt_html
    assert "selfrm_summary_2x4.png" not in opt_html
    assert "wfs_samples_5x4.png" not in opt_html
    assert '<h2 id="figures"' not in opt_html
    # Co-located PSF & WF figures + collapsible temporal/snapshots drawer
    assert opt_html.index("psf_comparison_2x3.png") < opt_html.index('<h2 id="wavefront-opd-statistics')
    assert opt_html.index("wf_stats_2x3.png") < opt_html.index('<details class="report-details" id="temporal-snapshots-details">')
    assert '<details class="report-details" id="temporal-snapshots-details">' in opt_html
    assert "psf_inst_vis_5x3.png" in opt_html

    # 2. eof.html owns EOF figures + Modal Whiteness Audit table
    assert "Closed-Loop Modal Whiteness Audit" in eof_html
    assert "80.51" in eof_html
    assert "predictive_control_summary_2x2.png" in eof_html
    assert "modal_ctrl_dynamics_3x2.png" in eof_html
    assert "eof_pf_matrix_3d.png" in eof_html

    # 3. config.html owns Loop Calibration (interactive!) + Perturbations plot
    assert 'id="loop-calibration-latency-modal-control"' in cfg_html
    assert "modal_gains_1x2.png" in cfg_html
    assert "modal_ctrl_dynamics_3x2.png" in cfg_html
    assert "mlat_latency_1x2.png" in cfg_html
    assert "selfrm_summary_2x4.png" in cfg_html
    assert "perturb_summary_2x2.png" in cfg_html
    assert "dynamic_charts.js" in cfg_html

    # 4. pyrwfs.html owns instantaneous PyWFS snapshots
    assert "wfs_samples_5x4.png" in pyr_html


def test_time_varying_windlayers_reconstruction_and_web_rendering(tmp_path):
    """Verify time-varying truth alignment, wl1_history.csv, per-regime snapshots & pyrwfs.html."""
    import math
    import numpy as np
    from astropy.io import fits

    cacaosim_scripts = Path(__file__).resolve().parents[2] / "cacaosim" / "scripts"
    if str(cacaosim_scripts) not in sys.path:
        sys.path.insert(0, str(cacaosim_scripts))
    from ao_report.tlm_loaders import load_windlayers_metrics

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from report_site.builder import build_site
    from report_site.extractors.chart_specs import extract_sim_dynamic_charts

    rep_dir = tmp_path / "tv_wl_sim"
    rep_dir.mkdir()
    (rep_dir / "REPORT.md").write_text("# TV Windlayers Sim\n\n## Overview\n\nTest.\n", encoding="utf-8")
    (rep_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps({"schema_version": 1, "preset": "STAGE1", "phys_time_s": 30.0}),
        encoding="utf-8",
    )
    (rep_dir / "run_options.json").write_text(
        json.dumps(
            {
                "options": {
                    "zenith_deg": 30.0,
                    "disp_pa_deg": 0.0,
                    "atmturb_fresnel": 2,
                    "wind_var": 0,
                    "wind_burst": 0,
                    "regime_profile": "standard",
                    "phys_time": 30.0,
                    "wfs1_rate": 1000,
                    "windlayers1": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    reg_sched = {
        "schema_version": 1,
        "profile": "standard",
        "ramp_s": 0.5,
        "base_seeing_arcsec": 0.8,
        "warmup_sec": 0.0,
        "science_sec": 30.0,
        "warmup_segments": [],
        "science_segments": [
            {"id": "R0", "label": "Nominal", "t_start_s": 0.0, "t_end_s": 10.0, "wind_spd_scale": 1.0, "wind_rot_deg": 0.0, "seeing_scale": 1.0, "seeing_arcsec": 0.8, "prev_id": "R0"},
            {"id": "R1", "label": "Fast +55° / Degraded Seeing", "t_start_s": 10.0, "t_end_s": 20.0, "wind_spd_scale": 1.35, "wind_rot_deg": 55.0, "seeing_scale": 1.15, "seeing_arcsec": 0.92, "prev_id": "R0"},
            {"id": "R2", "label": "Slow -50° / Good Seeing", "t_start_s": 20.0, "t_end_s": 30.0, "wind_spd_scale": 0.65, "wind_rot_deg": -50.0, "seeing_scale": 0.7, "seeing_arcsec": 0.56, "prev_id": "R1"},
        ],
    }
    (rep_dir / "regime_schedule.json").write_text(json.dumps(reg_sched), encoding="utf-8")

    # Build deterministic perturb_timeseries.csv following the 3 regimes exactly
    p_lines = ["frame,t_phys_s,wind_scale,wind_deg,burst_env,cn2_scale"]
    for i in range(61):
        ts = 0.5 * i
        if ts < 10.0:
            ws, wd = 1.0, 0.0
        elif ts < 20.0:
            ws, wd = 1.35, 55.0
        else:
            ws, wd = 0.65, -50.0
        p_lines.append(f"{i+1},{ts:.3f},{ws:.4f},{wd:.3f},0.0000,1.0000")
    (rep_dir / "perturb_timeseries.csv").write_text("\n".join(p_lines) + "\n", encoding="utf-8")

    # Helper to construct synthetic 2-layer FITS table (BL GT0 + Jet GT4) rotated/scaled for a regime
    def _rot_vec(vx0, vy0, sc, deg):
        rad = math.radians(deg)
        vx = sc * (math.cos(rad) * vx0 - math.sin(rad) * vy0)
        vy = sc * (math.sin(rad) * vx0 + math.cos(rad) * vy0)
        return vx, vy, math.hypot(vx, vy), (math.degrees(math.atan2(vy, vx)) + 360.0) % 360.0

    def _make_tbl(sc, deg):
        arr = np.zeros((6, 16), dtype=np.float32)
        # Nominal GT0=(-0.654,-5.601), GT4=(21.981,-0.792) at zenith=30 deg
        for idx, (vx0, vy0, z_m, fk) in enumerate(((-0.654, -5.601, 20.0, 0.55), (21.981, -0.792, 9000.0, 0.25))):
            vx, vy, spd, ang = _rot_vec(vx0, vy0, sc, deg)
            arr[idx] = [vx, vy, spd, ang, 80.0, 0.2, 0.01, 0.01, fk, 0.01, z_m, 250.0, 0.45, z_m, z_m, 1.0]
        return arr

    fits.writeto(rep_dir / "wl1_layers_R0.fits", _make_tbl(1.00, 0.0), overwrite=True)
    fits.writeto(rep_dir / "wl1_layers_R1.fits", _make_tbl(1.35, 55.0), overwrite=True)
    fits.writeto(rep_dir / "wl1_layers_R2.fits", _make_tbl(0.65, -50.0), overwrite=True)
    fits.writeto(rep_dir / "wl1_layers.fits", _make_tbl(0.65, -50.0), overwrite=True)
    (rep_dir / "wl1_info.txt").write_text(
        " --- frate FLOAT64 1000.0 2\n"
        " --- tavg FLOAT64 1.8 2\n"
        " --- tupdate FLOAT64 0.5 2\n"
        " --- res.nframes INT64 30000 15000\n"
        " --- res.nblocks INT64 20 60\n"
        " --- res.nupdates INT64 60 60\n"
        " --- res.tint FLOAT64 1.75 60\n"
        " --- res.diampix FLOAT64 76.8 2\n"
        " --- res.dx FLOAT64 0.1035 2\n"
        " --- res.bg FLOAT64 100.0 2\n",
        encoding="utf-8",
    )
    (rep_dir / "wl1_report.txt").write_text("# windlayers: 1800 frames, 1.8 s, 2 layers\n", encoding="utf-8")
    (rep_dir / "wl1_meta.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sci_start_wfs_cnt0": 10000,
                "sci_end_wfs_cnt0": 40000,
                "frate_hz": 1000.0,
                "phys_time_s": 30.0,
                "tavg_s": 1.8,
                "tupdate_s": 0.5,
                "history_csv": "wl1_history.csv",
                "snapshots": [
                    {"id": "R0", "t_phys_s": 10.0, "wfs_cnt0": 20000, "tint_s": 1.75, "nblocks": 15, "layers_fits": "wl1_layers_R0.fits"},
                    {"id": "R1", "t_phys_s": 20.0, "wfs_cnt0": 30000, "tint_s": 1.75, "nblocks": 15, "layers_fits": "wl1_layers_R1.fits"},
                    {"id": "R2", "t_phys_s": 30.0, "wfs_cnt0": 40000, "tint_s": 1.75, "nblocks": 15, "layers_fits": "wl1_layers_R2.fits"},
                ],
            }
        ),
        encoding="utf-8",
    )
    # Write synthetic per-update wl1_history.csv spanning all 3 regimes
    h_lines = [
        "update_idx,wfs_cnt0,nframes_cum,c_nframes,nblocks,tint_s,ksign,zvalid,"
        "layer_idx,vx_mps,vy_mps,speed_mps,dir_deg,snr,pk_k,pk_i,pk_x,frac_k,frac_i,"
        "z_m,zerr_m,coh,z_axis_m,z_diag_m"
    ]
    for uid in range(1, 31):
        ts = float(uid)
        wcnt = 10000 + uid * 1000
        sc, deg = (1.0, 0.0) if ts <= 10.0 else ((1.35, 55.0) if ts <= 20.0 else (0.65, -50.0))
        for lidx, (vx0, vy0, z_m, fk) in enumerate(((-0.654, -5.601, 20.0, 0.55), (21.981, -0.792, 9000.0, 0.25))):
            vx, vy, spd, ang = _rot_vec(vx0, vy0, sc, deg)
            h_lines.append(
                f"{uid},{wcnt},{uid*1000},1800,15,1.7500,1,1,{lidx},"
                f"{vx:.4f},{vy:.4f},{spd:.4f},{ang:.2f},80.00,0.20000,0.01000,0.01000,{fk:.5f},0.01000,"
                f"{z_m:.1f},250.0,0.4500,{z_m:.1f},{z_m:.1f}"
            )
    (rep_dir / "wl1_history.csv").write_text("\n".join(h_lines) + "\n", encoding="utf-8")

    # Stub PNGs so pyrwfs.html renders both figure cards
    for png_name in ("pyrwfs_windlayers_2x2.png", "pyrwfs_windlayers_evolution.png"):
        (rep_dir / png_name).write_bytes(b"\x89PNG\r\n\x1a\n")

    wl_res = load_windlayers_metrics(str(rep_dir), zenith_deg=30.0)
    assert wl_res is not None
    assert wl_res["is_time_varying"] is True
    assert wl_res["snapshot_window"]["regime_id"] == "R2"
    # Nominal base layers remain unrotated (for tlm_wind.c), while realized truth matches R2
    assert abs(wl_res["ground_truth_nominal_layers"][4]["speed_mps"] - 22.0) < 0.1
    assert abs(wl_res["ground_truth_layers"][4]["speed_mps"] - 14.3) < 0.2
    assert wl_res["n_matched_gt"] == 2
    assert all(l["dv_mps"] < 0.2 for l in wl_res["layers"])
    assert len(wl_res["regime_snapshots"]) == 3
    assert [s["id"] for s in wl_res["regime_snapshots"]] == ["R0", "R1", "R2"]
    assert all(s["n_matched_gt"] == 2 for s in wl_res["regime_snapshots"])

    evo = wl_res["evolution"]
    assert evo["source"] == "wl1_history"
    assert evo["has_per_layer_history"] is True
    assert len(evo["layer_points"]) == 60
    per_r = evo["tracking_metrics"]["per_regime"]
    assert [r["id"] for r in per_r] == ["R0", "R1", "R2"]
    assert all(r["jet_detect_pct"] == 100.0 and r["bl_detect_pct"] == 100.0 for r in per_r)

    # Verify dynamic chart specs include both snapshot (with per-regime hodographs) and evolution
    dyn = extract_sim_dynamic_charts(rep_dir, {})
    assert "pyrwfs_windlayers_2x2.png" in dyn
    assert "pyrwfs_windlayers_evolution.png" in dyn
    wl_vids = [v["id"] for v in dyn["pyrwfs_windlayers_2x2.png"]["views"]]
    assert wl_vids == ["wind3d", "panels2d", "regimes_hodo"]
    ev_vids = [v["id"] for v in dyn["pyrwfs_windlayers_evolution.png"]["views"]]
    assert ev_vids == ["time_tracking", "traj_2d"]
    assert len(dyn["pyrwfs_windlayers_evolution.png"]["views"][0]["panels"]) == 4

    # Verify full site build renders time-varying section cleanly on pyrwfs.html
    site_dir = tmp_path / "site"
    build_site(report_dir=rep_dir, site_dir=site_dir, slug="tv_wl_sim")
    pyr_html = (site_dir / "public" / "tv_wl_sim" / "pyrwfs.html").read_text(encoding="utf-8")
    assert "Time-Varying Wind Layers:" in pyr_html
    assert 'id="wind-layers-evolution"' in pyr_html
    assert "pyrwfs_windlayers_evolution.png" in pyr_html
    assert "Matched Realized R2 Truth" in pyr_html
    assert "wl1_history.csv" in pyr_html
    assert "Jet Detect" in pyr_html
    assert 'id="wl-anim-panel"' in pyr_html
    assert 'id="wl-anim-legend"' in pyr_html
    assert 'data-wl-scale="sqrt"' in pyr_html
    assert 'data-wl-scale="asinh"' in pyr_html
    assert 'data-wl-scale="linear"' in pyr_html
    assert 'src="windlayers_anim_data.js"' in pyr_html
    assert "windlayers_animator.js" in pyr_html
    assert (site_dir / "public" / "tv_wl_sim" / "windlayers_anim_data.js").is_file()
    assert (site_dir / "public" / "assets" / "js" / "windlayers_animator.js").is_file()
    # Overview preview card links straight to the interactive animator
    idx_html = (site_dir / "public" / "tv_wl_sim" / "index.html").read_text(encoding="utf-8")
    assert "pyrwfs.html#wind-layers-animator" in idx_html
    # /algorithms/wind/index.html embeds the featured animator wired to the staged simulation
    wind_algo_html = (site_dir / "public" / "algorithms" / "wind" / "index.html").read_text(encoding="utf-8")
    assert 'id="wl-anim-panel"' in wind_algo_html
    assert 'id="wl-anim-legend"' in wind_algo_html
    assert 'data-wl-scale="sqrt"' in wind_algo_html
    assert 'src="../../tv_wl_sim/windlayers_anim_data.js"' in wind_algo_html
    assert "windlayers_animator.js" in wind_algo_html


def test_windlayers_anim_vmap_hist_filmstrip_and_tiers(tmp_path):
    """Verify per-update WLVHIST1 filmstrip parsing (with ksign flip), Tier-2 bulk fallback & Tier-3 skip."""
    import base64
    import struct

    from report_site.extractors.windlayers_anim import extract_windlayers_anim_data

    # 1. Build a synthetic WLVHIST1 binary filmstrip with 3 frames (middle frame has flipped ksign=-1)
    rep_dir = tmp_path / "rep_film"
    rep_dir.mkdir()
    gn = 16
    n2 = gn * gn
    vmax = 40.0
    frames = []
    for uid, wcnt, ks in ((1, 1000, 1), (2, 1500, -1), (3, 2000, 1)):
        rec_hdr = struct.pack("<qQfi6f", uid, wcnt, 1.5, ks, 0.0, 0.05, 0.0, 0.001, -0.002, 0.002)
        vk = bytes([(i + uid * 17) % 256 for i in range(n2)])
        vi = bytes([40] * n2)
        vx = bytes([200 if ks > 0 else 55] * n2)  # ks=-1 flipped -> should invert 55 -> 200
        frames.append(rec_hdr + vk + vi + vx)
    fhdr = struct.pack("<8sIIIIff", b"WLVHIST1", 1, gn, 3, 1, vmax, 0.75)
    (rep_dir / "wl1_vmap_hist.bin").write_bytes(fhdr + b"".join(frames))
    (rep_dir / "wl1_meta.json").write_text(
        json.dumps(
            {
                "sci_start_wfs_cnt0": 0,
                "sci_end_wfs_cnt0": 3000,
                "frate_hz": 1000.0,
                "phys_time_s": 3.0,
                "history_csv": "wl1_history.csv",
                "vmap_hist_bin": "wl1_vmap_hist.bin",
            }
        ),
        encoding="utf-8",
    )
    (rep_dir / "wl1_history.csv").write_text(
        "update_idx,wfs_cnt0,nframes_cum,c_nframes,nblocks,tint_s,ksign,zvalid,"
        "layer_idx,vx_mps,vy_mps,speed_mps,dir_deg,snr,pk_k,pk_i,pk_x,frac_k,frac_i,"
        "z_m,zerr_m,coh,z_axis_m,z_diag_m\n"
        "1,1000,1000,800,4,1.5,1,1,0,22.0,-0.8,22.01,357.9,80.0,0.05,0.001,0.002,0.4,0.3,9000.0,450.0,0.6,8900.0,9100.0\n"
        "2,1500,1500,800,4,1.5,-1,1,0,22.1,-0.7,22.11,358.2,82.0,0.05,0.001,-0.002,0.4,0.3,-9000.0,450.0,-0.6,-8900.0,-9100.0\n"
        "3,2000,2000,800,4,1.5,1,1,0,22.2,-0.6,22.21,358.5,85.0,0.05,0.001,0.002,0.4,0.3,9000.0,450.0,0.6,8900.0,9100.0\n"
        "4,2500,2500,800,4,1.5,1,1,0,22.3,-0.5,22.31,358.7,85.0,0.05,0.001,0.002,0.4,0.3,9000.0,450.0,0.6,8900.0,9100.0\n"
        "5,2900,2900,800,4,1.5,1,1,0,22.4,-0.4,22.41,359.0,85.0,0.05,0.001,0.002,0.4,0.3,9000.0,450.0,0.6,8900.0,9100.0\n",
        encoding="utf-8",
    )
    wl_sum = {
        "enabled": True,
        "phys_time_s": 3.0,
        "tavg_s": 1.8,
        "tupdate_s": 0.5,
        "zenith_deg": 30.0,
        "airmass": 1.1547,
        "wind_var": True,
        "wind_burst": False,
        "ground_truth_nominal_layers": [
            {"index": 0, "regime": "Boundary Layer", "alt_agl_m": 10.0, "z_los_m": 11.5, "cn2_frac": 0.7, "vx_mps": -0.6, "vy_mps": -5.6},
            {"index": 4, "regime": "Free Atm (Jet)", "alt_agl_m": 7795.0, "z_los_m": 9000.9, "cn2_frac": 0.3, "vx_mps": 22.0, "vy_mps": -0.8},
        ],
        "evolution": {
            "source": "wl1_history",
            "regime_segments": [{"id": "R0", "label": "Nominal", "t_start_s": 0.0, "t_end_s": 3.0, "wind_spd_scale": 1.0, "wind_rot_deg": 0.0}],
            "ground_truth_trace": {
                "t_s": [0.0, 1.0, 2.0, 3.0],
                "wind_scale": [1.0, 1.0, 1.0, 1.0],
                "wind_deg": [0.0, 0.0, 0.0, 0.0],
                "burst_env": [0.0, 0.0, 0.0, 0.0],
                "macro_spd_scale": [1.0, 1.0, 1.0, 1.0],
                "macro_rot_deg": [0.0, 0.0, 0.0, 0.0],
            },
        },
    }
    (rep_dir / "windlayers_summary.json").write_text(json.dumps(wl_sum), encoding="utf-8")

    anim = extract_windlayers_anim_data(rep_dir, rep_dir, wl_data=wl_sum)
    assert anim is not None
    assert anim["tier"] == "layers"
    assert len(anim["updates"]) == 5
    # Majority ksign=+1 reconciled frame 2's z_m (-9000 -> +9.0 km) and zerr_m (0.45 km)
    assert anim["updates"][1]["layers"][0]["z"] == 9.0
    assert anim["updates"][1]["layers"][0]["ze"] == 0.45
    assert anim["vmaps"]["mode"] == "per_update"
    assert anim["vmaps"]["grid_n"] == gn
    assert anim["vmaps"]["t_s"] == [1.0, 1.5, 2.0]
    vx_raw = base64.b64decode(anim["vmaps"]["maps_b64"]["x"])
    # Frame 2 (offset n2) should have been polarity-inverted from 55 -> 200 to match frames 1 & 3
    assert vx_raw[0] == 200 and vx_raw[n2] == 200 and vx_raw[2 * n2] == 200

    # 2. Tier-2 bulk-only fallback (no wl1_history.csv, no layer_points)
    bulk_dir = tmp_path / "rep_bulk"
    bulk_dir.mkdir()
    wl_bulk = {
        **wl_sum,
        "evolution": {
            **wl_sum["evolution"],
            "source": "eof_regime_trace",
            "reconstructed_trace": {
                "t_s": [0.5, 1.5, 2.5],
                "phase": ["science", "science", "science"],
                "vbar_x": [6.1, 6.2, 6.3],
                "vbar_y": [-4.0, -4.1, -4.2],
                "vbar_speed_mps": [7.3, 7.4, 7.5],
                "vbar_dir_deg": [326.0, 326.5, 326.3],
                "v_std": [10.0, 10.1, 10.2],
            },
        },
    }
    anim_bulk = extract_windlayers_anim_data(bulk_dir, bulk_dir, wl_data=wl_bulk)
    assert anim_bulk is not None
    assert anim_bulk["tier"] == "bulk"
    assert len(anim_bulk["updates"]) == 3
    assert anim_bulk["updates"][0]["layers"] == []

    # 3. Tier-3 stationary run (no evolution block) -> None
    wl_stat = {k: v for k, v in wl_sum.items() if k != "evolution"}
    assert extract_windlayers_anim_data(bulk_dir, bulk_dir, wl_data=wl_stat) is None


def test_default_f_standard_simulation(repo_root: Path, tmp_path: Path) -> None:
    """Verify DEFAULT-F Fourier standard pinning (#2), badges, params, & --default-f CLI flag."""
    sys.path.insert(0, str(repo_root / "scripts"))
    from report_site.constants import (
        DEFAULT_F_SIMULATION_SLUG,
        DEFAULT_SIMULATION_SLUG,
        STAGE1_SIMULATION_SLUG,
    )

    script = repo_root / "scripts" / "build-ao-web-report.py"
    site_dir = tmp_path / "web_site_default_f"

    def _mk_sim(slug: str, iso_utc: str, is_fft: bool = False, stg2_on: bool = True) -> Path:
        rdir = tmp_path / slug
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "REPORT.md").write_text(
            f"# AO Report {slug}\n\n## Long-Exposure PSF Summary\n\nOK.\n",
            encoding="utf-8",
        )
        metrics: dict[str, object] = {
            "star_and_atmosphere": {"seeing_arcsec_500nm": 0.80, "physical_time_s": 30.0},
            "psf_metrics": {
                "vis_0.75um": {"stage1_and_2": {"strehl_peak": 0.50 if is_fft else 0.48}},
                "nir_H_1.65um": {"stage1_and_2": {"strehl_peak": 0.85}},
            },
            "wavefront_metrics": {
                "post_stage1_nm": {"total_rms": 100.0},
                "post_stage2_nm": {"total_rms": 94.0 if is_fft else 99.0},
            },
            "predictive_control": {
                "enabled": True,
                "pf_mode": "eof",
                "pf_blocksize": 32,
                "pf_order": 24,
            },
            "loops": {
                "stage1_ao3k": {"gain": 0.45, "mult": 0.99},
                "stage2_scexao": {"gain": 0.35 if stg2_on else 0.0, "loop_closed": stg2_on},
            },
        }
        if is_fft:
            metrics["pywfsfft"] = {
                "enabled": True,
                "wfs1_recon": "fft",
                "wfs2_recon": "fft",
                "fft_hotstart": 0,
                "stage1": {"nframes": 30000, "chi2": 0.90, "coh_sr": 0.99, "dt_us": 2100.0},
                "stage2": {"nframes": 60000, "chi2": 1.04, "coh_sr": 0.85, "dt_us": 1280.0},
            }
        (rdir / "ao3k_scexao_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        (rdir / "run_options.json").write_text(
            json.dumps({"simulation_iso": iso_utc, "enable_stage2": 1 if stg2_on else 0}),
            encoding="utf-8",
        )
        return rdir

    r_def = _mk_sim(DEFAULT_SIMULATION_SLUG, "2026-04-01T00:00:00Z", is_fft=False)
    r_deff = _mk_sim(DEFAULT_F_SIMULATION_SLUG, "2026-04-02T00:00:00Z", is_fft=True)
    r_s1 = _mk_sim(STAGE1_SIMULATION_SLUG, "2026-04-03T00:00:00Z", is_fft=False, stg2_on=False)
    r_new = _mk_sim("sim_newer_run", "2026-05-01T00:00:00Z", is_fft=False)

    for rdir, slug in (
        (r_def, DEFAULT_SIMULATION_SLUG),
        (r_deff, DEFAULT_F_SIMULATION_SLUG),
        (r_s1, STAGE1_SIMULATION_SLUG),
        (r_new, "sim_newer_run"),
    ):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(rdir),
                "--site-dir",
                str(site_dir),
                "--slug",
                slug,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    import re
    pub = site_dir / "public"
    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")
    row_slugs = re.findall(r'class="sim-cmp-cb" value="([^"]+)"', sims_html)
    assert row_slugs == [
        DEFAULT_SIMULATION_SLUG,
        DEFAULT_F_SIMULATION_SLUG,
        STAGE1_SIMULATION_SLUG,
        "sim_newer_run",
    ]
    assert 'class="sim-row-default-f" data-pinned-top="1" data-default-f-sim="1"' in sims_html
    assert 'class="default-f-sim-badge"' in sims_html
    assert "&#9733; DEFAULT-F" in sims_html
    assert "Fourier (Cal-FFT-GN)" in sims_html
    assert 'data-delta-mode="default_f"' in sims_html

    df_ov = (pub / DEFAULT_F_SIMULATION_SLUG / "index.html").read_text(encoding="utf-8")
    assert "default-f-sim-callout" in df_ov
    assert "--preset DEFAULT-F" in df_ov
    assert f"&#9733; DEFAULT-F &middot; {DEFAULT_F_SIMULATION_SLUG}" in df_ov

    df_htr = (pub / DEFAULT_F_SIMULATION_SLUG / "how_to_run.html").read_text(encoding="utf-8")
    assert "./scripts/run-ao3k-scexao.sh --preset DEFAULT-F" in df_htr

    df_meta = json.loads(
        (pub / DEFAULT_F_SIMULATION_SLUG / "report_meta.json").read_text(encoding="utf-8")
    )
    assert df_meta.get("is_default_f") is True
    assert df_meta.get("parameters", {}).get("wfs_recon") == "Fourier (Cal-FFT-GN)"

    home_html = (pub / "index.html").read_text(encoding="utf-8")
    assert (
        f"?cmp={DEFAULT_SIMULATION_SLUG},{DEFAULT_F_SIMULATION_SLUG}&amp;tab=visual" in home_html
    )

    sidx = (pub / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    assert '"kind":"DEFAULT-F Simulation"' in sidx

    # Verify --default-f CLI flag on a custom slug
    site_dir2 = tmp_path / "web_site_custom_deff"
    res2 = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(r_deff),
            "--site-dir",
            str(site_dir2),
            "--slug",
            "sim_custom_fourier",
            "--default-f",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr + res2.stdout
    cmeta = json.loads(
        (site_dir2 / "public" / "sim_custom_fourier" / "report_meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert cmeta.get("is_default_f") is True


def test_cal_fft_gn_guide_page_and_fps_reference(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify /cal-fft-gn/index.html, staged visuals, pyWFSfft FPS links, and site cross-links."""
    site_dir = tmp_path / "web_site_cal_fft_gn"
    rep_dir = tmp_path / "sim_fourier_doc"
    _create_synthetic_report(rep_dir)
    script = repo_root / "scripts" / "build-ao-web-report.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--report-dir",
            str(rep_dir),
            "--site-dir",
            str(site_dir),
            "--slug",
            "ao3k_scexao_2stage_fourier",
            "--default-f",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    cfg_dir = pub / "cal-fft-gn"
    cfg_html = (cfg_dir / "index.html").read_text(encoding="utf-8")

    for sec_id in (
        "motivation",
        "forward-model",
        "multigrid-solver",
        "rnull-regularization",
        "calibration",
        "c-avx512-unit",
        "eof-petal-synergy",
        "validation",
        "commissioning",
        "references",
    ):
        assert f'id="{sec_id}"' in cfg_html, f"Missing section #{sec_id}"

    assert "mermaid" in cfg_html
    for img_name in (
        "cal_fft_gn_optical_gain_vs_mvm.png",
        "cal_fft_gn_reconstruction_gallery.png",
        "cal_fft_gn_multigrid_and_halo.png",
    ):
        assert (cfg_dir / img_name).is_file(), f"Missing staged visual {img_name}"
        assert img_name in cfg_html

    ref_html = (pub / "reference" / "index.html").read_text(encoding="utf-8")
    for anchor in (
        "opt-fps-cacao-pywfsfft-lam_lap",
        "opt-fps-cacao-pywfsfft-reg_mode",
        "opt-fps-cacao-pywfsfft-lam_null",
        "opt-fps-cacao-pywfsfft-outrecgain",
        "opt-fps-cacao-pywfsfft-outrecvar",
        "opt-fps-cacao-pywfsfft-flux_conserve",
        "opt-fps-cacao-pywfsfft-use_alpha",
        "opt-fps-cacao-pywfsfft-alpha_ema",
        "opt-fps-cacao-pywfsfft-hotstart_mode",
        "opt-fps-cacao-pywfsfft-out-chi2",
        "opt-fps-cacao-pywfsfft-out-coh_sr",
        "opt-fps-cacao-pywfsfft-out-recgain_med",
        "opt-fps-cacao-pywfsfftcal-inwfsref",
        "opt-fps-cacao-pywfsfftcal-indmmodes",
        "opt-fps-cacao-pywfsfftcal-seg_islands",
        "opt-fps-cacao-pywfsfftcal-out-flat_corr_f",
    ):
        assert f'id="{anchor}"' in ref_html, f"Missing {anchor} in Options Reference"
        assert f'href="../reference/index.html#{anchor}"' in cfg_html

    assert "./cal-fft-gn/index.html" in (pub / "index.html").read_text(encoding="utf-8")
    assert "../../cal-fft-gn/index.html" in (
        pub / "topics" / "wavefront-control" / "index.html"
    ).read_text(encoding="utf-8")
    assert "../cal-fft-gn/index.html" in (
        pub / "predictive-control" / "index.html"
    ).read_text(encoding="utf-8")
    search_js = (pub / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    assert "cal-fft-gn/index.html" in search_js
    assert "cal-fft-gn/index.html#forward-model" in search_js
    assert "cal-fft-gn/index.html#rnull-regularization" in search_js
    assert "cal-fft-gn/index.html#c-avx512-unit" in search_js


def test_selfrm_extractor_viewer_pages_matrix_and_algo_showcase(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify selfRM FITS corner extraction, dynamic chart specs, all web pages, and /algorithms/srm/."""
    import base64
    import struct
    import numpy as np
    from astropy.io import fits

    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from report_site.builder import build_site
    from report_site.extractors.chart_specs import extract_sim_dynamic_charts
    from report_site.extractors.selfrm import extract_selfrm_data

    rep_dir = tmp_path / "selfrm_sim"
    _create_synthetic_report(rep_dir)

    # Build 3D FITS selfRM cubes (z, poked, sensed) with known diagonals + crosstalk
    rng = np.random.default_rng(42)
    zsize = 6

    def _make_pair(n_full: int, n_act: int, z_pk: int, cal_d: float, sky_d: float, xt_pair: tuple[int, int, float]):
        cal = np.zeros((zsize, n_full, n_full), dtype=np.float32)
        sky = np.zeros((zsize, n_full, n_full), dtype=np.float32)
        for z in range(zsize):
            scale_c = 0.0 if z < z_pk else cal_d
            scale_s = 0.0 if z < z_pk else sky_d * (0.85 ** max(0, z - z_pk))
            for m in range(n_act):
                cal[z, m, m] = scale_c
                sky[z, m, m] = scale_s
            if z >= z_pk:
                cal[z, :n_act, :n_act] += (rng.normal(0.0, 0.004, (n_act, n_act))).astype(np.float32)
                sky[z, :n_act, :n_act] += (rng.normal(0.0, 0.015, (n_act, n_act))).astype(np.float32)
                np.fill_diagonal(cal[z, :n_act, :n_act], scale_c)
                np.fill_diagonal(sky[z, :n_act, :n_act], scale_s)
        xp, xs, xv = xt_pair
        sky[z_pk, xp, xs] = xv
        return cal, sky

    c1, s1 = _make_pair(20, 12, 3, 0.95, 1.14, (3, 1, 0.42))
    c2, s2 = _make_pair(14, 8, 2, 1.01, 0.99, (4, 0, -0.28))
    c3, s3 = _make_pair(6, 6, 1, 1.00, 1.05, (2, 1, 0.19))
    fits.writeto(rep_dir / "selfRM_calib_stg1.fits", c1, overwrite=True)
    fits.writeto(rep_dir / "selfRM_onsky_stg1.fits", s1, overwrite=True)
    fits.writeto(rep_dir / "selfRM_calib_stg2.fits", c2, overwrite=True)
    fits.writeto(rep_dir / "selfRM_onsky_stg2.fits", s2, overwrite=True)
    fits.writeto(rep_dir / "selfRM_calib_stg3.fits", c3, overwrite=True)
    fits.writeto(rep_dir / "selfRM_onsky_stg3.fits", s3, overwrite=True)
    (rep_dir / "selfrm_summary_2x4.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    def _srm_dict(n_act: int, z_pk: int, cal_d: float, sky_d: float, off_c: float, off_s: float):
        rat = sky_d / cal_d
        return {
            "n_modes_probed": n_act,
            "zsize": zsize,
            "z_cal_slice": z_pk,
            "z_sky_slice": z_pk,
            "cal_diag_mean": cal_d,
            "cal_diag_std": 0.012,
            "cal_offdiag_rms": off_c,
            "sky_og_mean": sky_d,
            "sky_og_ratio_mean": rat,
            "sky_og_tt": sky_d * 1.04,
            "sky_og_low": sky_d * 1.01,
            "sky_og_high": sky_d * 0.98,
            "sky_ratio_tt": rat * 1.04,
            "sky_ratio_low": rat * 1.01,
            "sky_ratio_high": rat * 0.98,
            "sky_offdiag_rms": off_s,
            "cal_diag": [cal_d] * n_act,
            "sky_diag": [sky_d] * n_act,
            "sky_diag_smooth": [sky_d] * n_act,
            "og_ratio_smooth": [rat] * n_act,
            "trace_cal_mean": [0.0 if z < z_pk else cal_d for z in range(zsize)],
            "trace_sky_low": [0.0 if z < z_pk else sky_d * (0.8 ** (z - z_pk)) for z in range(zsize)],
            "trace_sky_high": [0.0 if z < z_pk else sky_d * (0.95 ** (z - z_pk)) for z in range(zsize)],
        }

    mpath = rep_dir / "ao3k_scexao_metrics.json"
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    mdata.setdefault("loops", {})
    mdata["loops"].setdefault("stage1_ao3k", {"phys_rate_hz": 1000.0, "mgain_curve": [0.4] * 12})
    mdata["loops"].setdefault("stage2_scexao", {"phys_rate_hz": 2000.0, "mgain_curve": [0.35] * 8})
    mdata["loops"].setdefault("stage3_llowfs", {"phys_rate_hz": 500.0})
    mdata["loops"]["stage1_ao3k"]["selfrm"] = _srm_dict(12, 3, 0.95, 1.14, 0.004, 0.032)
    mdata["loops"]["stage2_scexao"]["selfrm"] = _srm_dict(8, 2, 1.01, 0.99, 0.003, 0.021)
    mdata["loops"]["stage3_llowfs"]["selfrm"] = _srm_dict(6, 1, 1.00, 1.05, 0.002, 0.045)
    mpath.write_text(json.dumps(mdata, indent=2), encoding="utf-8")

    # Ensure REPORT.md contains Loop Calibration section with selfRM PNG
    rpt_txt = (rep_dir / "REPORT.md").read_text(encoding="utf-8")
    if "selfrm_summary_2x4.png" not in rpt_txt:
        rpt_txt += (
            "\n## Figures\n\n### Loop Calibration, Latency & Modal Control\n\n"
            "- ![Modal Self-Response Matrix Summary (selfRM, 3x4)](selfrm_summary_2x4.png)\n"
        )
        (rep_dir / "REPORT.md").write_text(rpt_txt, encoding="utf-8")

    # 1. Direct extractor + quantization accuracy check
    out_probe = tmp_path / "probe_out"
    out_probe.mkdir()
    srm_sum, srm_js = extract_selfrm_data(rep_dir, out_probe, mdata)
    assert srm_sum is not None and srm_js is not None
    assert srm_sum["has_cubes"] is True
    assert srm_sum["has_csv"] is True
    assert (out_probe / "selfrm_optical_gain.csv").is_file()
    assert len(srm_js["stages"]) == 3
    st1 = srm_js["stages"][0]
    assert st1["cube_n"] == 12 and st1["cube_z"] == zsize
    assert st1["top_pairs"][0]["poked"] == 3 and st1["top_pairs"][0]["sensed"] == 1
    assert abs(float(st1["top_pairs"][0]["sky"]) - 0.42) < 1e-3
    # Decode int16 base64 cube and verify round-trip precision (< 1e-4)
    raw_bytes = base64.b64decode(str(st1["sky_b64"]))
    q_vals = struct.unpack(f"<{len(raw_bytes) // 2}h", raw_bytes)
    scale_s1 = float(st1["sky_vmax"]) / 32767.0
    idx_xt = (3 * 12 + 3) * 12 + 1
    assert abs(q_vals[idx_xt] * scale_s1 - 0.42) < 1e-4
    idx_diag = (3 * 12 + 0) * 12 + 0
    assert abs(q_vals[idx_diag] * scale_s1 - 1.14) < 1e-4

    # 2. Dynamic chart spec check
    dyn = extract_sim_dynamic_charts(rep_dir, mdata)
    assert "selfrm_summary_2x4.png" in dyn
    srm_spec = dyn["selfrm_summary_2x4.png"]
    assert srm_spec["default_view"] == "static"
    assert [v["id"] for v in srm_spec["views"]] == ["diag_og", "temporal_step", "og_overlay"]
    assert len(srm_spec["views"][0]["panels"]) == 3

    # 3. Full site build + cross-page assertions
    site_dir = tmp_path / "web_selfrm"
    build_site(report_dir=rep_dir, site_dir=site_dir, slug="selfrm_sim", is_default=True)
    pub = site_dir / "public"
    sim_pub = pub / "selfrm_sim"

    assert (sim_pub / "selfrm_data.js").is_file()
    assert (sim_pub / "selfrm_optical_gain.csv").is_file()
    assert (pub / "assets" / "js" / "selfrm_viewer.js").is_file()

    # optical.html: dedicated selfRM section, interactive viewer, CSV download, Optical Explorer series
    opt_html = (sim_pub / "optical.html").read_text(encoding="utf-8")
    assert 'id="selfrm-analysis"' in opt_html
    assert 'id="selfrm-viewer-panel"' in opt_html
    assert 'src="selfrm_data.js"' in opt_html
    assert "selfrm_viewer.js" in opt_html
    assert "selfrm_optical_gain.csv" in opt_html
    assert "selfrm_og_ratio" in opt_html
    assert "selfrm_summary_2x4.png" in opt_html

    # config.html: interactive dynamic figure card + summary table + link to optical.html#selfrm-analysis
    cfg_html = (sim_pub / "config.html").read_text(encoding="utf-8")
    assert 'id="selfrm-calibration-summary"' in cfg_html
    assert "optical.html#selfrm-analysis" in cfg_html
    assert "Static + Interactive" in cfg_html
    assert "Calib OffRMS" in cfg_html

    # index.html (Overview): KPI card + Visual Preview link
    ov_html = (sim_pub / "index.html").read_text(encoding="utf-8")
    assert "On-Sky Optical Gain (S1/S2)" in ov_html
    assert "optical.html#selfrm-analysis" in ov_html
    assert "selfrm_summary_2x4.png" in ov_html

    # report_meta.json & simulations/index.html: comparison metrics + Visual A/B Curtain
    meta = json.loads((sim_pub / "report_meta.json").read_text(encoding="utf-8"))
    cmp_d = meta["comparison"]
    assert abs(float(cmp_d["selfrm_stg1_gopt"]) - (1.14 / 0.95)) < 1e-3
    assert abs(float(cmp_d["selfrm_stg2_gopt"]) - (0.99 / 1.01)) < 1e-3
    assert abs(float(cmp_d["selfrm_stg3_gopt"]) - 1.05) < 1e-3
    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")
    assert "selfRM g<sub>opt</sub> (S1/S2)" in sims_html
    assert 'value="selfrm_stg1_gopt"' in sims_html
    assert 'value="selfrm_stg2_gopt"' in sims_html
    assert "selfrm_summary_2x4.png" in sims_html

    # /algorithms/srm/index.html: featured live selfRM showcase
    srm_algo_html = (pub / "algorithms" / "srm" / "index.html").read_text(encoding="utf-8")
    assert 'id="live-selfrm-showcase"' in srm_algo_html
    assert 'id="selfrm-viewer-panel"' in srm_algo_html
    assert 'src="../../selfrm_sim/selfrm_data.js"' in srm_algo_html
    assert "selfrm_viewer.js" in srm_algo_html

    # search-index.js includes selfRM jump entry
    search_js = (pub / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    assert "selfrm_sim/optical.html#selfrm-analysis" in search_js


def test_selfrm_stage1_only_and_upstream_ao_report(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify Stage-1-only selfRM plotting & REPORT.md table generation in ao_report + no config duplication."""
    import numpy as np

    cacaosim_scripts = repo_root.parent / "cacaosim" / "scripts"
    if str(cacaosim_scripts) not in sys.path:
        sys.path.insert(0, str(cacaosim_scripts))
    from ao_report.markdown import write_ao_report_md
    from ao_report.plots_mpl_core import render_core_slots

    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from report_site.builder import build_site

    out_dir = tmp_path / "stage1_srm"
    out_dir.mkdir()
    nm = 10
    nz = 5
    np.save(out_dir / "srm_cal_stg1.npy", np.eye(nm, dtype=np.float32))
    np.save(out_dir / "srm_sky_stg1.npy", (0.88 * np.eye(nm)).astype(np.float32))

    srm1 = {
        "n_modes_probed": nm,
        "zsize": nz,
        "z_cal_slice": 2,
        "z_sky_slice": 2,
        "cal_diag_mean": 1.0,
        "cal_diag_std": 0.0,
        "cal_offdiag_rms": 0.0,
        "sky_og_mean": 0.88,
        "sky_og_ratio_mean": 0.88,
        "sky_og_tt": 0.90,
        "sky_og_low": 0.89,
        "sky_og_high": 0.86,
        "sky_ratio_tt": 0.90,
        "sky_ratio_low": 0.89,
        "sky_ratio_high": 0.86,
        "sky_offdiag_rms": 0.015,
        "cal_diag": [1.0] * nm,
        "sky_diag": [0.88] * nm,
        "sky_diag_smooth": [0.88] * nm,
        "og_ratio_smooth": [0.88] * nm,
        "trace_cal_mean": [0.0, 0.0, 1.0, 1.0, 1.0],
        "trace_sky_low": [0.0, 0.0, 0.88, 0.65, 0.45],
        "trace_sky_high": [0.0, 0.0, 0.88, 0.82, 0.78],
    }
    data = {
        "telescope": {"diameter_m": 7.95, "cobs": 0.30, "nwf": 256, "tput_tel": 0.8},
        "star_and_atmosphere": {"seeing_arcsec_500nm": 0.80, "physical_time_s": 10.0, "internal_bench_hz": 8000.0},
        "loops": {
            "stage1_ao3k": {"phys_rate_hz": 1000.0, "n_cm_modes": 100, "gain": 0.4, "mult": 0.99, "svdlim": 0.004, "selfrm": srm1},
            "stage2_scexao": {"phys_rate_hz": 2000.0, "n_cm_modes": 0},
        },
        "psf_metrics": {},
        "wavefront_metrics": {},
    }

    # Plot #10 must succeed even when Stage 2 has no selfrm
    render_core_slots(str(out_dir), data, lambda slot: slot == 10)
    assert (out_dir / "selfrm_summary_2x4.png").is_file()

    # write_ao_report_md must include the selfRM summary table and (selfRM, 1x4) caption
    write_ao_report_md(str(out_dir), data)
    md = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "Modal Self-Response Matrix (`selfRM` — Calibration vs. On-Sky)" in md
    assert "Calib OffRMS" in md
    assert "0.880" in md
    assert "(selfRM, 1x4)" in md

    # Building site from this REPORT.md must NOT duplicate the selfRM table in config.html
    (out_dir / "ao3k_scexao_metrics.json").write_text(json.dumps(data), encoding="utf-8")
    site_dir = tmp_path / "web_s1"
    build_site(report_dir=out_dir, site_dir=site_dir, slug="ao3k_stage1", is_stage1=True)
    cfg_html = (site_dir / "public" / "ao3k_stage1" / "config.html").read_text(encoding="utf-8")
    assert cfg_html.count("Calib OffRMS") == 1
    opt_html = (site_dir / "public" / "ao3k_stage1" / "optical.html").read_text(encoding="utf-8")
    assert 'id="selfrm-analysis"' in opt_html
    ov_html = (site_dir / "public" / "ao3k_stage1" / "index.html").read_text(encoding="utf-8")
    assert "On-Sky Optical Gain (S1/S2)" in ov_html


def test_selfrm_asymmetric_zsize_cal10_sky26_and_zero_residual(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify calib zsize=10 (padded in 26-slice cube) vs on-sky zsize=26 closed-loop decay."""
    import numpy as np
    from astropy.io import fits

    cacaosim_scripts = repo_root.parent / "cacaosim" / "scripts"
    if str(cacaosim_scripts) not in sys.path:
        sys.path.insert(0, str(cacaosim_scripts))
    from ao_report.calib_loaders import analyze_selfrm_pair
    from ao_report.plots_mpl_core import render_core_slots

    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from report_site.extractors.chart_specs import extract_sim_dynamic_charts
    from report_site.extractors.selfrm import extract_selfrm_data

    rep_dir = tmp_path / "asym_srm"
    rep_dir.mkdir()
    nm_full, nm_act = 12, 8
    z_max, z_cal_eff, z_pk = 26, 10, 4

    cal = np.zeros((z_max, nm_full, nm_full), dtype=np.float32)
    sky = np.zeros((z_max, nm_full, nm_full), dtype=np.float32)
    for z in range(z_cal_eff):
        val = 0.0 if z < z_pk else 1.0
        for m in range(nm_act):
            cal[z, m, m] = val
    for z in range(z_max):
        if z < z_pk:
            val = 0.0
        else:
            val = 0.96 * (0.84 ** (z - z_pk))
        for m in range(nm_act):
            sky[z, m, m] = val

    fits.writeto(rep_dir / "selfRM_calib_stg1.fits", cal, overwrite=True)
    fits.writeto(rep_dir / "selfRM_onsky_stg1.fits", sky, overwrite=True)

    tmp_npys: list[str] = []
    sr = analyze_selfrm_pair(str(rep_dir), str(rep_dir), 1, tmp_npys)
    assert sr is not None
    assert sr["zsize"] == 26
    assert sr["zsize_cal"] == 10
    assert sr["z_cal_slice"] == z_pk
    assert sr["z_sky_slice"] == z_pk
    assert len(sr["trace_cal_mean"]) == 10
    assert len(sr["trace_sky_low"]) == 26
    assert abs(sr["trace_cal_mean"][0]) < 1e-6
    assert abs(sr["trace_sky_low"][0]) < 1e-6
    assert abs(sr["trace_sky_low"][z_pk] - 0.96) < 1e-4
    assert sr["trace_sky_low"][-1] < 0.05  # decays over 20+ post-peak frames

    mdata = {
        "telescope": {"diameter_m": 7.95, "cobs": 0.30, "nwf": 256, "tput_tel": 0.8},
        "star_and_atmosphere": {"seeing_arcsec_500nm": 0.80},
        "loops": {"stage1_ao3k": {"phys_rate_hz": 1000.0, "selfrm": sr}},
    }

    # Matplotlib panel 4 must plot len(t_cal)=10 against len(t_sky)=26 cleanly
    render_core_slots(str(rep_dir), mdata, lambda slot: slot == 10)
    assert (rep_dir / "selfrm_summary_2x4.png").is_file()

    # report_site dynamic chart spec must preserve both 10-point calib & 26-point on-sky traces
    dyn = extract_sim_dynamic_charts(rep_dir, mdata)
    step_v = [v for v in dyn["selfrm_summary_2x4.png"]["views"] if v["id"] == "temporal_step"][0]
    ser_by_name = {s["name"]: s for s in step_v["panels"][0]["series"]}
    assert len(ser_by_name["Calib Open-Loop Step"]["y"]) == 10
    assert len(ser_by_name["On-Sky Low Modes (Fast CL)"]["y"]) == 26
    assert len(ser_by_name["On-Sky High Modes (Low Gain)"]["y"]) == 26

    # extract_selfrm_data must store compact cal_z=10 alongside sky_z=26
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    s_sum, s_js = extract_selfrm_data(rep_dir, out_dir, mdata)
    assert s_sum is not None and s_js is not None
    st1 = s_js["stages"][0]
    assert st1["cal_z"] == 10
    assert st1["sky_z"] == 26
    assert st1["cube_z"] == 26


def test_algorithms_catalog_sources_and_fps_refs_integrity(repo_root: Path) -> None:
    """Verify every source path and FPS ref in algorithms_catalog resolves cleanly."""
    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from report_site.extractors import build_algorithms_catalog, build_options_catalog

    opt_cat = build_options_catalog()
    algo_cat = build_algorithms_catalog()
    entries = algo_cat["entries"]
    assert len(entries) >= 36

    src_root = repo_root.parent
    cmodes = next(e for e in entries if e["code"] == "CMODES")
    assert cmodes["status"] == "verified"
    assert cmodes["role"] == "loop_operation"
    codes = {e["code"] for e in entries}
    for req in ("PYWFS/FFT", "PF/VALID", "DM/BASIS", "PETAL", "WFSBIAS", "PYR/TLM", "DMPSF", "FGATE"):
        assert req in codes, f"Missing expected catalog entry {req}"

    fps_index: dict[tuple[str, str], set[str]] = {}
    for u in opt_cat["fps_units"]:
        pkeys = {str(p["keyword"]) for p in u.get("params") or []}
        fps_index[(str(u["package"]), str(u["unit"]))] = pkeys

    missing_sources: list[str] = []
    missing_fps: list[str] = []
    for entry in entries:
        for repo, rel in entry.get("sources") or []:
            rdir = src_root / str(repo)
            if str(repo) == "ImageStreamIO" and not rdir.is_dir():
                rdir = src_root / "milk" / "src" / "engine" / "ImageStreamIO"
            if not (rdir / str(rel)).is_file():
                missing_sources.append(f"{entry['code']}:{repo}/{rel}")
        for pkg, unit, pkey in entry.get("fps_refs") or []:
            if pkey not in fps_index.get((str(pkg), str(unit)), set()):
                missing_fps.append(f"{entry['code']}:{pkg}.{unit}{pkey}")

    assert not missing_sources, f"Missing source files in algorithms_catalog: {missing_sources}"
    assert not missing_fps, f"Unresolved fps_refs in algorithms_catalog: {missing_fps}"


def test_media_opt_and_firebase_storage_budget_guard(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify lossless web PNG optimization, storage budget estimator, and Cache-Control."""
    import numpy as np
    from PIL import Image

    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from report_site.builder import build_site
    from report_site.media_opt import (
        format_storage_summary,
        optimize_png_for_web,
        summarize_site_storage,
    )

    # 1. Oversized opaque RGBA PNG should be downscaled to <=1600 px & RGB-stripped
    src_png = tmp_path / "big_plot.png"
    dst_png = tmp_path / "out_plot.png"
    rng = np.random.default_rng(7)
    arr = np.zeros((1800, 2400, 4), dtype=np.uint8)
    arr[:, :, 0] = rng.integers(0, 255, size=(1800, 2400), dtype=np.uint8)
    arr[:, :, 1] = np.linspace(0, 255, 2400, dtype=np.uint8)[None, :]
    arr[:, :, 2] = np.linspace(0, 255, 1800, dtype=np.uint8)[:, None]
    arr[:, :, 3] = 255
    Image.fromarray(arr, mode="RGBA").save(src_png, compress_level=1)

    res_opt = optimize_png_for_web(src_png, dst_png, cache_dir=None, max_width=1600)
    assert dst_png.is_file()
    assert res_opt["out_bytes"] < res_opt["raw_bytes"]
    with Image.open(dst_png) as im_out:
        assert im_out.width <= 1600
        assert im_out.mode == "RGB"

    # 2. Built site sets public max-age Cache-Control on media and reports storage summary
    rep_dir = tmp_path / "sim_storage"
    _create_synthetic_report(rep_dir)
    site_dir = tmp_path / "site_storage"
    build_site(rep_dir, site_dir, "sim_storage", optimize_media=True)
    fb_cfg = json.loads((site_dir / "firebase.json").read_text(encoding="utf-8"))
    hdrs = fb_cfg["hosting"]["headers"]
    media_hdr = next(h for h in hdrs if "mp4" in h["source"])
    assert "max-age=86400" in media_hdr["headers"][0]["value"]

    summary = summarize_site_storage(site_dir / "public", retained_releases=2)
    assert summary["total_raw_bytes"] > 0
    assert summary["estimated_version_bytes"] <= summary["total_raw_bytes"]
    assert summary["worst_case_retained_bytes"] == 2 * summary["estimated_version_bytes"]
    txt = format_storage_summary(summary)
    assert "10.00 GiB" in txt or "10 GiB" in txt or "free tier" in txt.lower()


def test_live_staged_site_integrity_and_storage_budget(repo_root: Path) -> None:
    """When _work/_web_site/public exists, audit all live HTML links, anchors, refs & budget."""
    from html.parser import HTMLParser

    pub = repo_root / "_work" / "_web_site" / "public"
    if not (pub / "index.html").is_file():
        pytest.skip("No locally staged _work/_web_site/public directory present")

    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from report_site.media_opt import summarize_site_storage

    class _Audit(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.refs: list[str] = []
            self.ids: set[str] = set()
            self.has_style = False

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "style":
                self.has_style = True
            for k, v in attrs:
                if k == "id" and v:
                    self.ids.add(v)
                elif k in ("href", "src") and v:
                    self.refs.append(v)

    pages: dict[Path, _Audit] = {}
    for hp in sorted(pub.rglob("*.html")):
        ap = _Audit()
        ap.feed(hp.read_text(encoding="utf-8"))
        assert not ap.has_style, f"Inline <style> in live page {hp}"
        pages[hp.resolve()] = ap

    assert len(pages) >= 50
    for hp, ap in pages.items():
        for ref in ap.refs:
            if ref.startswith(("http://", "https://", "data:", "javascript:", "mailto:")):
                continue
            if ref.startswith("#"):
                frag = ref[1:]
                if frag:
                    assert frag in ap.ids, f"Broken anchor {ref!r} in {hp}"
                continue
            no_q = ref.split("?", 1)[0]
            rel_part, frag = no_q.split("#", 1) if "#" in no_q else (no_q, "")
            if not rel_part:
                continue
            tgt = (hp.parent / rel_part).resolve()
            assert tgt.exists(), f"Broken live link {ref!r} in {hp}"
            if frag and tgt in pages:
                assert frag in pages[tgt].ids, f"Broken live cross-anchor {ref!r} in {hp}"

    for mp in sorted(pub.glob("*/report_meta.json")):
        d = json.loads(mp.read_text(encoding="utf-8"))
        if d.get("report_type") == "tech_report":
            txt = (mp.parent / "index.html").read_text(encoding="utf-8")
            assert "No matching simulation reports staged locally yet." not in txt, (
                f"Tech report {mp.parent.name} has zero live referenced_simulations"
            )

    summary = summarize_site_storage(pub, retained_releases=2)
    assert summary["estimated_version_bytes"] < 500 * 1024 * 1024, (
        f"Live site exceeds 500 MiB single-release cap: {summary['estimated_version_bytes']}"
    )
    assert summary["worst_case_retained_bytes"] < 2 * 1024 * 1024 * 1024, (
        f"Worst-case 2x retained exceeds 2 GiB safety target: "
        f"{summary['worst_case_retained_bytes']}"
    )


def test_observatory_redesign_nav_lab_bench_wipe_playgrounds_and_glossary(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify observatory dark-first redesign: mega-menu, collapsible sidebar, preset switcher,
    Interactive Lab, clickable optical bench SVG, drag-to-wipe comparator, guide playgrounds & glossary."""
    def_dir = tmp_path / "ao3k_scexao_2stage_fourier_rnull_mopt"
    bri_dir = tmp_path / "default-bright"
    _create_synthetic_report(def_dir)
    _create_synthetic_report(bri_dir)
    # Ensure both have multiple common optical PNGs so consistent panel selector renders
    png_stub = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    for d in (def_dir, bri_dir):
        (d / "coro_before_after_psf.png").write_bytes(png_stub)
        (d / "psf_comparison_2x3.png").write_bytes(png_stub)

    site_dir = tmp_path / "web_site_redesign"
    script = repo_root / "scripts" / "build-ao-web-report.py"
    for rdir, slug, extra in (
        (def_dir, "ao3k_scexao_2stage_fourier_rnull_mopt", ["--default"]),
        (bri_dir, "default-bright", []),
    ):
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--report-dir",
                str(rdir),
                "--site-dir",
                str(site_dir),
                "--slug",
                slug,
                *extra,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    home_html = (pub / "index.html").read_text(encoding="utf-8")
    lab_html = (pub / "lab" / "index.html").read_text(encoding="utf-8")
    pc_html = (pub / "predictive-control" / "index.html").read_text(encoding="utf-8")
    cfg_html = (pub / "cal-fft-gn" / "index.html").read_text(encoding="utf-8")
    def_ov = (pub / "ao3k_scexao_2stage_fourier_rnull_mopt" / "index.html").read_text(encoding="utf-8")
    def_opt = (pub / "ao3k_scexao_2stage_fourier_rnull_mopt" / "optical.html").read_text(encoding="utf-8")

    # 1. Slim top nav + 2-column mega-menu + Interactive Lab link + split Live/Run + observatory fonts
    assert "nav-mega-menu" in home_html
    assert "Plus+Jakarta+Sans" in home_html
    assert 'href="./lab/index.html"' in home_html
    assert "nav-split-pill" in home_html

    # 2. Live 4-preset hero switcher + clickable optical bench SVG + drag-to-wipe comparator + visual studies
    assert 'id="hero-preset-bar"' in home_html
    assert 'id="hero-presets-data"' in home_html
    assert 'data-optical-bench="1"' in home_html
    assert 'data-wipe-widget="1"' in home_html
    assert 'data-wipe-pair="0"' in home_html
    assert 'data-wipe-panel="0"' in home_html
    assert 'data-wipe-panel="1"' in home_html
    assert 'id="visual-reports-grid"' in home_html
    assert 'data-report-view="table"' in home_html
    assert "redesign_ui.js" in home_html

    # 3. Interactive Lab hub + dataset selector
    assert 'id="lab-preset-sel"' in lab_html
    assert 'data-optical-bench="1"' in lab_html
    assert "Optical &amp; Coronagraph Explorer" in lab_html
    assert "Predictive Control Bode Playground" in lab_html

    # 4. Collapsible domain sidebar + cross-preset switcher pills on simulation tabs
    assert 'class="sidebar-dom"' in def_ov
    assert 'class="preset-strip"' in def_opt
    assert "../default-bright/optical.html" in def_opt

    # 5. Guide interactive playgrounds + AO glossary script
    assert 'data-playground="predictive-bode"' in pc_html
    assert "guide_playgrounds.js" in pc_html
    assert 'data-playground="cal-fft-gn"' in cfg_html
    assert "guide_playgrounds.js" in cfg_html
    assert "ao_glossary.js" in pc_html
    assert (pub / "assets" / "js" / "ao_glossary.js").is_file()
    assert (pub / "assets" / "js" / "redesign_ui.js").is_file()
    assert (pub / "assets" / "js" / "guide_playgrounds.js").is_file()


def test_modalwhite_eof_wiring_plots_and_standalone_report(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Verify nested modalwhite_stats.json schema, optical->eof routing, 2x2 plot, and modalwhite_report wiring."""
    sim_dir = tmp_path / "sim_mwhite"
    _create_synthetic_report(sim_dir)

    mw_stats = {
        "enabled": True,
        "stages": {
            "stage1": {
                "stage": 1,
                "latency_fr": 2.503,
                "n_samples": 4096,
                "causal_lag": 3,
                "wfs_rms_nm": 14.19,
                "pred_wfe_nm": 2.58,
                "pred_var_pct": 3.30,
                "b0_pred_wfe_nm": 1.07,
                "tcorr_all": 12.38,
                "tcorr_b0": 25.27,
                "tcorr_lo20": 32.91,
                "tcorr_longlag_b0": 18.14,
                "xmode_b0": 1.48,
                "xblk_b01": 1.23,
                "acf_lagd_b0": -0.0427,
                "lag_drop_b0": 1.10,
                "wfs_dm_corr_lo20": -0.0772,
                "wfs_dm_leak_lo20": 41.01,
                "dm_pred_wfe_nm": 2.14,
                "alert_flags": 0,
            },
            "stage2": {
                "stage": 2,
                "latency_fr": 2.099,
                "n_samples": 4096,
                "causal_lag": 3,
                "wfs_rms_nm": 10.62,
                "pred_wfe_nm": 0.35,
                "pred_var_pct": 0.11,
                "b0_pred_wfe_nm": 0.17,
                "tcorr_all": 2.73,
                "tcorr_b0": 4.10,
                "tcorr_lo20": 4.82,
                "tcorr_longlag_b0": 2.14,
                "xmode_b0": 1.22,
                "xblk_b01": 1.39,
                "acf_lagd_b0": 0.0281,
                "lag_drop_b0": 1.74,
                "wfs_dm_corr_lo20": 0.0599,
                "wfs_dm_leak_lo20": 23.00,
                "dm_pred_wfe_nm": 0.87,
                "alert_flags": 0,
            },
        },
    }
    (sim_dir / "modalwhite_stats.json").write_text(json.dumps(mw_stats, indent=2) + "\n", encoding="utf-8")
    (sim_dir / "modalwhite_stg1_info.txt").write_text("mw-1 info\n", encoding="utf-8")
    (sim_dir / "modalwhite_stg2_info.txt").write_text("mw-2 info\n", encoding="utf-8")
    (sim_dir / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 0.8, "physical_time_s": 30.0},
                "predictive_control": {
                    "enabled": True,
                    "pf_mode": "eof",
                    "pf_blocksize": 32,
                    "pf_order": 24,
                    "stage1": {"loop_rate_hz": 1000.0, "var_red_pct": 29.4, "var_red_oos_pct": 62.6, "rms_pred_oos": 0.12, "overfit_ratio": 0.705, "timeout_cnt": 1},
                    "stage2": {"loop_rate_hz": 2000.0, "var_red_pct": 40.6, "var_red_oos_pct": 49.5, "rms_pred_oos": 0.05, "overfit_ratio": 0.866, "timeout_cnt": 2},
                },
                "modalwhite": mw_stats,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Render actual scalar-fallback modalwhite_summary_2x2.png via cacaosim ao_report
    cacaosim_scripts = repo_root.parent / "cacaosim" / "scripts"
    if str(cacaosim_scripts) not in sys.path:
        sys.path.insert(0, str(cacaosim_scripts))
    from ao_report.modalwhite_plots import plot_modalwhite_summary

    png_out = plot_modalwhite_summary(str(sim_dir), {"modalwhite": mw_stats, "predictive_control": {"pf_blocksize": 32, "pf_order": 24}})
    assert png_out is not None and Path(png_out).is_file() and Path(png_out).stat().st_size > 10_000

    # Place ### Closed-Loop Modal Whiteness Audit under Nonlinear Fourier PyWFS Reconstructor
    # (regression test for historical REPORT.md section ordering)
    (sim_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Modal Whiteness Routing Regression Sim",
                "",
                "## Long-Exposure PSF Summary",
                "",
                "| Band | Strehl |",
                "| :--- | ---: |",
                "| H | 91.0% |",
                "",
                "## PSOL Predictive Control Performance (`Block-EOF(B=32, P=24)`)",
                "",
                "| Stage | Var Red |",
                "| :--- | ---: |",
                "| Stage 1 | 62.6% |",
                "",
                "## Nonlinear Fourier PyWFS Reconstructor (`Cal-FFT-GN`)",
                "",
                "| Stage | chi2 |",
                "| :--- | ---: |",
                "| Stage 1 | 0.94 |",
                "",
                "### Closed-Loop Modal Whiteness Audit (`cacao-fpsexec-modalwhite`)",
                "",
                "| Stage | `Q_vw_b0` |",
                "| :--- | ---: |",
                "| Stage 1 | `25.27` |",
                "| Stage 2 | `4.10` |",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Create a minimal standalone modalwhite_report study directory
    mw_rep = tmp_path / "modalwhite_report"
    mw_rep.mkdir(parents=True, exist_ok=True)
    (mw_rep / "fig1_ma_d1_cliff.png").write_bytes(Path(png_out).read_bytes())
    (mw_rep / "study_meta.json").write_text(
        json.dumps(
            {
                "report_type": "tech_report",
                "domain": "calibration-sysid",
                "subtopic": "optical-gain",
                "topic": "Closed-Loop Residual Whiteness, Predictability & Plant-Mismatch Diagnostics (modalwhite)",
                "nav_label": "Modal Whiteness (modalwhite)",
                "summary": "Standalone modalwhite technical report test fixture.",
                "badges": ["FEATURED STUDY", "MA(d-1) Null: 1.012"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (mw_rep / "REPORT.md").write_text(
        "# Closed-Loop Residual Whiteness (`modalwhite`)\n\n![MA Cliff](fig1_ma_d1_cliff.png)\n",
        encoding="utf-8",
    )

    site_dir = tmp_path / "web_mwhite"
    script = repo_root / "scripts" / "build-ao-web-report.py"
    for rdir, slug in ((mw_rep, "modalwhite_report"), (sim_dir, "sim_mwhite")):
        res = subprocess.run(
            [sys.executable, str(script), "--report-dir", str(rdir), "--site-dir", str(site_dir), "--slug", slug],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout

    pub = site_dir / "public"
    ov_html = (pub / "sim_mwhite" / "index.html").read_text(encoding="utf-8")
    opt_html = (pub / "sim_mwhite" / "optical.html").read_text(encoding="utf-8")
    eof_html = (pub / "sim_mwhite" / "eof.html").read_text(encoding="utf-8")
    mw_html = (pub / "sim_mwhite" / "modalwhite.html").read_text(encoding="utf-8")
    white_algo_html = (pub / "algorithms" / "white" / "index.html").read_text(encoding="utf-8")
    pc_guide_html = (pub / "predictive-control" / "index.html").read_text(encoding="utf-8")
    topic_html = (pub / "topics" / "calibration-sysid" / "index.html").read_text(encoding="utf-8")
    sims_html = (pub / "simulations" / "index.html").read_text(encoding="utf-8")

    # 1. optical.html does NOT receive the misplaced whiteness table or figure, but crosslinks to modalwhite.html
    assert "Closed-Loop Modal Whiteness Audit" not in opt_html
    assert "modalwhite_summary_2x2.png" not in opt_html
    assert "Nonlinear Fourier PyWFS Reconstructor" in opt_html
    assert 'href="modalwhite.html"' in opt_html

    # 2. Dedicated per-simulation modalwhite.html report page is generated and wired across tabs/overview/catalog
    assert (pub / "sim_mwhite" / "modalwhite.html").is_file()
    assert 'href="modalwhite.html"' in ov_html
    assert "Open Modal Whiteness" in ov_html
    assert 'href="../sim_mwhite/modalwhite.html"' in sims_html
    assert "Modal Whiteness Report" in mw_html
    assert "Predictable Residual WFE" in mw_html
    assert "Temporal Correlation (B0)" in mw_html
    assert "Temporal Correlation Score" in mw_html
    assert "Cross-Mode Coupling Score" in mw_html
    assert "WFS&ndash;DM Leakage Score" in mw_html
    assert 'id="fn-1"' in mw_html and "Ljung" in mw_html
    assert 'id="fn-2"' in mw_html and "Bartlett" in mw_html
    assert 'id="fn-3"' in mw_html and "Isserlis" in mw_html
    assert "Bartlett-corrected Ljung" not in mw_html
    assert "Bartlett Q_vw" not in mw_html
    assert "Supervisory Alert Gate Audit" in mw_html
    assert "25.27" in mw_html
    assert "4.10" in mw_html
    assert "CLEAN" in mw_html
    assert "modalwhite_summary_2x2.png" in mw_html
    assert "mw-1 info" in mw_html
    assert "../modalwhite_report/index.html" in mw_html

    # 3. eof.html renders KPI card, populated core-metrics row, summary table, 2x2 plot & modalwhite.html link
    assert "Modal Whiteness (Stg1 / Stg2)" in eof_html
    assert "tcorr 25.3 / 4.1" in eof_html
    assert "tcorr=25.27" in eof_html
    assert "tcorr=4.10" in eof_html
    assert "closed-loop-modal-whiteness-audit" in eof_html
    assert "modalwhite_summary_2x2.png" in eof_html
    assert 'href="modalwhite.html"' in eof_html
    assert "../modalwhite_report/index.html" in eof_html
    assert "modalwhite_stg1_info.txt" in eof_html

    # 4. Standalone modalwhite_report is staged and cross-linked across catalog & guides
    assert (pub / "modalwhite_report" / "index.html").is_file()
    assert "../../modalwhite_report/index.html" in white_algo_html
    assert "../modalwhite_report/index.html" in pc_guide_html
    assert "../../modalwhite_report/index.html" in topic_html

    # 5. Zero broken local links across all pages including modalwhite.html
    from html.parser import HTMLParser

    class _MWLinkCheck(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.refs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            for k, v in attrs:
                if k in ("href", "src") and v:
                    self.refs.append(v)

    for hp in sorted(pub.rglob("*.html")):
        lc = _MWLinkCheck()
        lc.feed(hp.read_text(encoding="utf-8"))
        for ref in lc.refs:
            if ref.startswith(("http://", "https://", "#", "data:", "javascript:", "mailto:")):
                continue
            rel = ref.split("#", 1)[0].split("?", 1)[0]
            if rel:
                assert (hp.parent / rel).resolve().exists(), f"Broken {ref!r} in {hp}"


def test_modalbudget_tab_page_and_subnav(tmp_path: Path) -> None:
    """Verify per-simulation Modal Budget tab (<slug>/modalbudget.html), subnav & zero broken links."""
    repo_root = Path(__file__).resolve().parents[1]
    report_dir = tmp_path / "sim_mb"
    site_dir = tmp_path / "site"
    _create_synthetic_report(report_dir)

    mb_stats = {
        "enabled": True,
        "engine": "cacao-modalbudget-replay (AOloopControl/modalbudget)",
        "stages": {
            "stage1": {
                "stage": 1,
                "n_modes": 2301,
                "n_slices": 117,
                "n_ss_slices": 106,
                "t_end_s": 29.952,
                "t_ss_s": 3.0,
                "fs_hz": 1000.0,
                "tot_sky_nm": 50.06,
                "phot_nm": 28.18,
                "ron_nm": 15.16,
                "lag_pred_nm": 36.19,
                "dc_leak_nm": 7.22,
                "vib_nm": 10.94,
                "probe_nm": 0.0,
                "overshoot_nm": 13.78,
                "noise_xeof_nm": 4.07,
                "nopf_tot_nm": 104.53,
                "nopf_lag_nm": 103.38,
                "nopf_noise_nm": 15.47,
                "pf_var_red_pct": 77.06,
                "wfs_obs_nm": 56.10,
                "wfs_mod_nm": 56.03,
                "closure_ratio": 1.0012,
                "emp_vs_fisher": 0.964,
                "wfs_rho_d": 0.0128,
                "eta_phot": 0.776,
                "g_med": 0.28,
                "a_med": 0.99,
                "mu_med": 0.85,
                "solve_ms_med": 2.88,
                "solve_ms_p95": 3.30,
                "bands": [
                    {"label": "m0–16", "m0": 0, "m1": 16, "tot_nm": 22.1, "phot_nm": 5.4, "ron_nm": 2.9, "lag_nm": 15.2},
                    {"label": "m16–64", "m0": 16, "m1": 64, "tot_nm": 16.5, "phot_nm": 7.2, "ron_nm": 3.9, "lag_nm": 13.1},
                ],
                "csv_file": "modalbudget_stg1.csv",
                "gt_csv_file": "modalbudget_gt_stg1.csv",
                "ground_truth": {
                    "gt_tot_pupil_nm": 107.9,
                    "gt_stg_in_nm": 95.0,
                    "gt_stg_ac_nopet_nm": 83.0,
                    "gt_stg_petal_nm": 45.6,
                    "gt_stg_dc_ncpa_nm": 8.4,
                    "gt_colored_wfs_gap_nm": 66.2,
                    "gt_mid_oob_nm": 10.9,
                    "gt_out_fitting_nm": 50.0,
                    "tlm_share_of_in_ac_pct": 36.4,
                },
            },
            "stage2": {
                "stage": 2,
                "n_modes": 1232,
                "n_slices": 234,
                "n_ss_slices": 211,
                "t_end_s": 29.952,
                "t_ss_s": 3.0,
                "fs_hz": 2000.0,
                "tot_sky_nm": 31.83,
                "phot_nm": 17.96,
                "ron_nm": 2.25,
                "lag_pred_nm": 26.03,
                "dc_leak_nm": 2.77,
                "vib_nm": 0.48,
                "probe_nm": 0.0,
                "overshoot_nm": 1.53,
                "noise_xeof_nm": 1.11,
                "nopf_tot_nm": 46.23,
                "nopf_lag_nm": 45.69,
                "nopf_noise_nm": 7.02,
                "pf_var_red_pct": 52.61,
                "wfs_obs_nm": 34.10,
                "wfs_mod_nm": 34.24,
                "closure_ratio": 0.9960,
                "emp_vs_fisher": 0.728,
                "wfs_rho_d": 0.0354,
                "eta_phot": 0.985,
                "g_med": 0.31,
                "a_med": 0.992,
                "mu_med": 0.79,
                "solve_ms_med": 1.86,
                "solve_ms_p95": 2.15,
                "bands": [
                    {"label": "m0–16", "m0": 0, "m1": 16, "tot_nm": 12.0, "phot_nm": 4.0, "ron_nm": 0.5, "lag_nm": 10.9},
                ],
                "csv_file": "modalbudget_stg2.csv",
                "gt_csv_file": "modalbudget_gt_stg2.csv",
                "ground_truth": {
                    "gt_tot_pupil_nm": 98.4,
                    "gt_stg_in_nm": 67.7,
                    "gt_stg_ac_nopet_nm": 52.9,
                    "gt_stg_petal_nm": 40.6,
                    "gt_stg_dc_ncpa_nm": 11.3,
                    "gt_colored_wfs_gap_nm": 42.3,
                    "gt_mid_oob_nm": 50.2,
                    "gt_out_fitting_nm": 50.8,
                    "tlm_share_of_in_ac_pct": 36.2,
                },
            },
        },
    }
    (report_dir / "modalbudget_stats.json").write_text(json.dumps(mb_stats) + "\n", encoding="utf-8")
    (report_dir / "modalbudget_timetrace_3x2.png").write_bytes(TINY_PNG)
    (report_dir / "modalbudget_modal_2d.png").write_bytes(TINY_PNG)
    (report_dir / "modalbudget_stg1.csv").write_text(
        "update,t_phys_s,tot_sky_var,phot_var,ron_var,lag_pred_var,dc_leak_var,vib_var,probe_var,"
        "overshoot_var,noise_xeof_var,nopf_lag_var,nopf_noise_var,closure_ratio,emp_vs_fisher,wfs_rho_d\n"
        "1,0.256,2506,794,230,1310,52,120,0,190,17,10687,239,1.0012,0.964,0.0128\n"
        "2,0.512,2600,810,235,1375,55,125,0,200,18,10900,245,1.0010,0.970,0.0110\n",
        encoding="utf-8",
    )
    (report_dir / "modalbudget_stg2.csv").write_text(
        "update,t_phys_s,tot_sky_var,phot_var,ron_var,lag_pred_var,dc_leak_var,vib_var,probe_var,"
        "overshoot_var,noise_xeof_var,nopf_lag_var,nopf_noise_var,closure_ratio,emp_vs_fisher,wfs_rho_d\n"
        "1,0.128,1013,323,5,678,8,0.2,0,2.3,1.2,2088,49,0.9960,0.728,0.0354\n"
        "2,0.256,1050,330,5,705,8,0.3,0,2.5,1.3,2120,50,0.9965,0.730,0.0340\n",
        encoding="utf-8",
    )
    (report_dir / "modalbudget_gt_stg1.csv").write_text(
        "t_phys_s,gt_tot_var,gt_stg_in_var,gt_stg_pet_var,gt_stg_dc_var,gt_stg_ac_nopet_var,"
        "gt_colored_wfs_gap_var,gt_mid_oob_var,gt_fit_var\n"
        "0.256,11642,9025,2079,71,6889,4382,119,2500\n"
        "0.512,11900,9200,2100,72,7028,4428,120,2580\n",
        encoding="utf-8",
    )
    (report_dir / "modalbudget_gt_stg2.csv").write_text(
        "t_phys_s,gt_tot_var,gt_stg_in_var,gt_stg_pet_var,gt_stg_dc_var,gt_stg_ac_nopet_var,"
        "gt_colored_wfs_gap_var,gt_mid_oob_var,gt_fit_var\n"
        "0.128,9682,4583,1648,128,2798,1789,2520,2581\n"
        "0.256,9800,4650,1660,128,2862,1812,2550,2600\n",
        encoding="utf-8",
    )

    # Add modalbudget summary to metrics JSON and REPORT.md
    mp = report_dir / "ao3k_scexao_metrics.json"
    mdata = json.loads(mp.read_text(encoding="utf-8"))
    mdata["modalbudget"] = mb_stats
    mp.write_text(json.dumps(mdata) + "\n", encoding="utf-8")

    sys.path.insert(0, str(repo_root / "scripts"))
    from report_site.builder import build_site

    meta = build_site(
        report_dir=report_dir,
        site_dir=site_dir,
        slug="sim_mb",
        project_id="test-proj",
        site_id="test-site",
        optimize_media=False,
    )
    assert meta["has_modalbudget_report"] is True

    pub = site_dir / "public"
    sdir = pub / "sim_mb"
    mb_html_p = sdir / "modalbudget.html"
    assert mb_html_p.is_file()
    mb_html = mb_html_p.read_text(encoding="utf-8")

    # 1. Subnav & sidebar expose Modal Budget tab across simulation pages
    for page in ("index.html", "config.html", "optical.html", "modalbudget.html", "runtime.html", "how_to_run.html"):
        txt = (sdir / page).read_text(encoding="utf-8")
        assert 'href="modalbudget.html"' in txt and "Modal Budget" in txt, f"Missing Modal Budget tab on {page}"

    # 2. Modal Budget page renders KPIs, figures, steady-state & band tables, artifacts, and half-plane note
    assert "50.06 nm" in mb_html
    assert "31.83 nm" in mb_html
    assert "modalbudget_timetrace_3x2.png" in mb_html
    assert "modalbudget_modal_2d.png" in mb_html
    assert "modalbudget_stg1.csv" in mb_html
    assert "m0–16" in mb_html
    assert "1.0012" in mb_html
    assert "Half-Plane" in mb_html
    assert "modalbudget_explorer.js" in mb_html
    assert "modalbudget-explorer-data" in mb_html
    assert "Ground-Truth Reconciliation" in mb_html
    assert "modalbudget_gt_stg1.csv" in mb_html
    assert 'href="../algorithms/budget/index.html"' in mb_html
    assert (pub / "algorithms" / "budget" / "index.html").is_file()
    assert (pub / "assets" / "js" / "modalbudget_explorer.js").is_file()

    # 3. optical.html links to modalbudget.html and does not duplicate modalbudget figures
    opt_html = (sdir / "optical.html").read_text(encoding="utf-8")
    assert 'href="modalbudget.html"' in opt_html
    assert "modalbudget_timetrace_3x2.png" not in opt_html
    assert "modalbudget_modal_2d.png" not in opt_html

    # 4. Zero broken local links across all generated HTML pages
    from html.parser import HTMLParser

    class _MBLinkCheck(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.refs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            for k, v in attrs:
                if k in ("href", "src") and v:
                    self.refs.append(v)

    for hp in sorted(pub.rglob("*.html")):
        lc = _MBLinkCheck()
        lc.feed(hp.read_text(encoding="utf-8"))
        for ref in lc.refs:
            if ref.startswith(("http://", "https://", "#", "data:", "javascript:", "mailto:")):
                continue
            rel = ref.split("#", 1)[0].split("?", 1)[0]
            if rel:
                assert (hp.parent / rel).resolve().exists(), f"Broken {ref!r} in {hp}"

















