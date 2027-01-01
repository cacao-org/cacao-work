# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""CLI entrypoint for the standalone Closed-Loop Modal Whiteness (modalwhite) Technical Report."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import run_full_analysis
from .markdown import write_outputs
from .plots import render_all_figures


def main(argv: list[str] | None = None) -> int:
    """Build _work/modalwhite_report with figures, CSVs, JSON, study_meta.json, and REPORT.md."""
    parser = argparse.ArgumentParser(
        description="Build the Closed-Loop Modal Whiteness (modalwhite) Technical Report."
    )
    parser.add_argument("--work-root", default="_work", help="Path to _work directory")
    parser.add_argument(
        "--outdir",
        default="",
        help="Output report directory (default: <work-root>/modalwhite_report)",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    work_root = Path(args.work_root)
    if not work_root.is_absolute():
        work_root = (repo_root / work_root).resolve()
    out_dir = Path(args.outdir).resolve() if args.outdir else (work_root / "modalwhite_report")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[modalwhite-report] Step 1/3: Running Monte Carlo null, 4-regime benchmark & live audits...")
    study = run_full_analysis(repo_root, work_root)

    print("[modalwhite-report] Step 2/3: Rendering 7 publication-grade diagnostic figures...")
    figs = render_all_figures(out_dir, study)
    print(f"[modalwhite-report]   -> Rendered {len(figs)} figures in {out_dir}")

    print("[modalwhite-report] Step 3/3: Writing CSVs, metrics JSON, study_meta.json & REPORT.md...")
    write_outputs(out_dir, repo_root, study)

    print(f"[modalwhite-report] Done -> {out_dir / 'REPORT.md'}")
    return 0
