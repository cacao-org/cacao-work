#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""CLI entrypoint for the Unified WFS-to-PSF Linear + Hessian Technical Report."""

from __future__ import annotations

import argparse
from pathlib import Path

from .experiments import run_all_experiments
from .markdown import write_report_outputs
from .plots import render_all_figures


def main(argv: list[str] | None = None) -> int:
    """Run simulations/validations (or reuse cache), render figures, and write REPORT.md."""
    parser = argparse.ArgumentParser(
        description="Build the Unified WFS-to-PSF Linear + Hessian Technical Report."
    )
    parser.add_argument(
        "--outdir",
        default="",
        help="Output report directory (default: <repo>/_work/wfspsf_hessian_report)",
    )
    parser.add_argument(
        "--reuse-data",
        action="store_true",
        help="Reuse cached simulation arrays/JSON and regenerate figures & REPORT.md only",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    src_root = repo_root.parent
    out_dir = (
        Path(args.outdir).resolve()
        if args.outdir
        else (repo_root / "_work" / "wfspsf_hessian_report").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_cache"

    print(f"[wfspsf_hessian] Running/loading experiments (cache={cache_dir})...")
    bundle = run_all_experiments(cache_dir, force=not args.reuse_data)
    meta = bundle["meta"]
    arrays = bundle["arrays"]

    print("[wfspsf_hessian] Rendering and staging figures...")
    figs = render_all_figures(out_dir, meta, arrays)
    for fp in figs:
        print(f"[wfspsf_hessian]   - {fp.name}")

    print("[wfspsf_hessian] Writing REPORT.md, study_meta.json, and CSV/JSON datasets...")
    write_report_outputs(out_dir=out_dir, src_root=src_root, meta=meta)
    print(f"[wfspsf_hessian] Done -> {out_dir / 'REPORT.md'}")
    return 0
