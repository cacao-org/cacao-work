# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""CLI entrypoint for building the WFS & DM Framerate Temporal Discretization Technical Report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .markdown import write_report_outputs
from .plots import render_all_figures
from .sim import run_full_simulation_campaign


def main(argv: list[str] | None = None) -> int:
    """Run milkatmturb framerate simulations, render figures, and compile REPORT.md."""
    parser = argparse.ArgumentParser(
        description="Build the WFS & DM Framerate Temporal Discretization Technical Report."
    )
    parser.add_argument(
        "--outdir",
        default="",
        help="Output report directory (default: <repo>/_work/framerate_report)",
    )
    parser.add_argument(
        "--reuse-data",
        action="store_true",
        help="Reuse existing framerate_metrics.json and regenerate figures & REPORT.md only",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Shorter durations / fewer seeds for rapid smoke testing",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    src_root = repo_root.parent
    out_dir = (
        Path(args.outdir).resolve()
        if args.outdir
        else (repo_root / "_work" / "framerate_report").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "framerate_metrics.json"

    if args.reuse_data and metrics_path.is_file():
        print(f"[framerate] Reusing cached simulation metrics from {metrics_path}")
        manifest = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        manifest = run_full_simulation_campaign(out_dir, quick=args.quick)

    print("[framerate] Rendering 6 diagnostic figures...")
    figs = render_all_figures(out_dir, manifest)
    for fp in figs:
        print(f"[framerate]   - {fp.name}")

    print("[framerate] Writing REPORT.md & study_meta.json...")
    write_report_outputs(out_dir=out_dir, src_root=src_root, manifest=manifest)
    print(f"[framerate] Done -> {out_dir / 'REPORT.md'}")
    return 0
