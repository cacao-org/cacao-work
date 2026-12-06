#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""CLI entrypoint for the Atmospheric Chromaticity & Dual-Wavelength Extrapolation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .markdown import write_report_outputs
from .physics import run_analytical_campaign
from .plots import render_all_figures
from .waveoptics import run_waveoptics_validation


def main(argv: list[str] | None = None) -> int:
    """Compute analytical & split-step wave-optics chromaticity metrics, figures, and REPORT.md."""
    parser = argparse.ArgumentParser(
        description="Build the Atmospheric Chromaticity & Dual-Wavelength Extrapolation Report."
    )
    parser.add_argument(
        "--outdir",
        default="",
        help="Output report directory (default: <repo>/_work/chromaticity_report)",
    )
    parser.add_argument(
        "--reuse-data",
        action="store_true",
        help="Reuse existing chromaticity_metrics.json and regenerate figures & REPORT.md only",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fewer wave-optics realizations (4 instead of 16) for fast smoke tests",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    src_root = repo_root.parent
    out_dir = (
        Path(args.outdir).resolve()
        if args.outdir
        else (repo_root / "_work" / "chromaticity_report").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "chromaticity_metrics.json"

    if args.reuse_data and metrics_path.is_file():
        print(f"[chromaticity] Reusing cached metrics from {metrics_path}")
        manifest = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        print("[chromaticity] Running exact Ciddor + spherical Bouguer + 2D Fourier/Wiener campaign...")
        manifest = run_analytical_campaign()
        n_real = 4 if args.quick else 16
        print(f"[chromaticity] Running 7-layer split-step Fresnel wave-optics MC (n_real={n_real})...")
        manifest["waveoptics_validation"] = run_waveoptics_validation(n_real=n_real)

    print("[chromaticity] Rendering 5 diagnostic figures...")
    figs = render_all_figures(out_dir, manifest)
    for fp in figs:
        print(f"[chromaticity]   - {fp.name}")

    print("[chromaticity] Writing REPORT.md, study_meta.json, and CSV/JSON datasets...")
    write_report_outputs(out_dir=out_dir, src_root=src_root, manifest=manifest)
    print(f"[chromaticity] Done -> {out_dir / 'REPORT.md'}")
    return 0
