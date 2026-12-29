#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""CLI entrypoint for the Chromatic Dispersion & AO188 ADC Performance report."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from .markdown import write_report_outputs
from .physics import run_dispersion_campaign
from .plots import render_all_figures_and_csvs


def main(argv: list[str] | None = None) -> int:
    """Compute exact 3D Snell chromatic dispersion & IP-S FPM metrics, 9 figures + CSVs, and REPORT.md."""
    parser = argparse.ArgumentParser(
        description="Build the Chromatic Dispersion & AO188 ADC Performance Report."
    )
    parser.add_argument(
        "--outdir",
        default="",
        help="Output report directory (default: <repo>/_work/chromatic_dispersion_report)",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[3]
    src_root = repo_root.parent
    out_dir = (
        Path(args.outdir).resolve()
        if args.outdir
        else (repo_root / "_work" / "chromatic_dispersion_report").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[chromatic_dispersion] Running exact 3D Snell instrument + Maunakea + AO188 ADC campaign...")
    manifest = run_dispersion_campaign()
    cpar = manifest["c_parity"]
    if cpar.get("verified", 0.0) > 0.5:
        ips_msg = (
            f", ips_n={cpar['max_ips_n_err']:.2e}, ips_k={cpar['max_ips_k_err']:.2e}"
            if cpar.get("ips_verified", 0.0) > 0.5
            else ""
        )
        print(
            "[chromatic_dispersion] Verified against libmilkcacaosim.so: "
            f"optic_disp={cpar['max_optic_disp_err_mas']:.2e} mas, "
            f"optic_zern={cpar['max_optic_zern_err_nm']:.2e} nm, "
            f"atm={cpar['max_atm_disp_err_mas']:.2e} mas, "
            f"adc={cpar['max_adc_disp_err_mas']:.2e} mas"
            f"{ips_msg}"
        )

    print("[chromatic_dispersion] Rendering 9 diagnostic figures and 9 paired CSV datasets...")
    pairs = render_all_figures_and_csvs(out_dir, manifest)
    for png_p, csv_p in pairs:
        print(f"[chromatic_dispersion]   - {png_p.name}  <->  {csv_p.name}")

    print("[chromatic_dispersion] Writing REPORT.md, study_meta.json, and metrics manifest...")
    write_report_outputs(out_dir=out_dir, src_root=src_root, manifest=manifest)
    dt = time.perf_counter() - t0
    print(f"[chromatic_dispersion] Done in {dt:.1f}s -> {out_dir / 'REPORT.md'}")
    return 0
