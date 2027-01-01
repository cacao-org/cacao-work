#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unified option-catalog extractor spanning cacaosim, milkatmturb, and cacao-work runners."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess

from .bench import find_bench_path, parse_bench_file
from .common import _parse_cmd_flag, load_json_safe

_REPO_ROOT = Path(__file__).resolve().parents[3]

_C_DEFAULT_RE = re.compile(
    r"^\s*static\s+(?:const\s+)?[a-zA-Z0-9_]+\s+"
    r"(param_[a-zA-Z0-9_]+)(?:\s*\[[^\]]*\])?\s*=\s*([^;]+);",
    re.MULTILINE,
)

_C_STATIC_VAR_DEFAULT_RE = re.compile(
    r"^\s*static\s+(?:const\s+)?[a-zA-Z0-9_]+\s+"
    r"([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*\[[^\]]*\])?\s*=\s*([^;]+);",
    re.MULTILINE,
)

_X_MACRO_CALL_RE = re.compile(
    r'X\(\s*"([^"]+)"\s*,\s*&?(param_[a-zA-Z0-9_]+)\s*,\s*'
    r"(FPTYPE_[A-Z0-9_]+)\s*,\s*([01])\s*,\s*([^,]+?)\s*,\s*((?:\"[^\"]*\"\s*)+)\)",
    re.DOTALL,
)

_X_MACRO_ANY_CALL_RE = re.compile(
    r'X\(\s*"([^"]+)"\s*,\s*&?([a-zA-Z_][a-zA-Z0-9_]*(?:\[[0-9]+\])?)\s*,\s*'
    r'(FPTYPE_[A-Z0-9_]+)\s*,\s*([01])\s*,\s*([^,]+?)\s*,\s*((?:"(?:[^"\\]|\\.)*"\s*)+)\)',
    re.DOTALL,
)

_RUNNABLE_FIELD_RE = re.compile(
    r"\.(fps_name|cmdkey|description)\s*=\s*((?:\"[^\"]*\"\s*)+)",
    re.DOTALL,
)

_EXPORT_FPSEXEC_RE = re.compile(
    r'EXPORT_FPSEXEC\(\s*([a-zA-Z0-9_]+)\s*,\s*"([^"]+)"\s*,',
)

_FPTYPE_MAP: dict[str, str] = {
    "FPTYPE_INT32": "int32",
    "FPTYPE_INT64": "int64",
    "FPTYPE_UINT32": "uint32",
    "FPTYPE_UINT64": "uint64",
    "FPTYPE_FLOAT32": "float32",
    "FPTYPE_FLOAT64": "float64",
    "FPTYPE_ONOFF": "onoff",
    "FPTYPE_STRING": "string",
    "FPTYPE_FILENAME": "filename",
    "FPTYPE_FITSFILENAME": "fitsfile",
    "FPTYPE_DIRNAME": "dirname",
    "FPTYPE_STREAMNAME": "stream",
}


def slugify_opt_id(raw: str) -> str:
    """Convert an option identifier into a deterministic, URL-safe HTML anchor token."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw.strip().lower())
    return cleaned.strip("-")


def make_bench_opt_anchor(section: str, key: str) -> str:
    """Return canonical anchor ID for a .bench option."""
    return f"opt-bench-{slugify_opt_id(section)}-{slugify_opt_id(key)}"


def make_fps_unit_anchor(package: str, unit: str) -> str:
    """Return canonical anchor ID for an FPS compute unit."""
    return f"opt-unit-{slugify_opt_id(package)}-{slugify_opt_id(unit)}"


def make_fps_opt_anchor(package: str, unit: str, keyword: str) -> str:
    """Return canonical anchor ID for an FPS compute unit parameter."""
    kw = keyword.lstrip(".")
    return f"opt-fps-{slugify_opt_id(package)}-{slugify_opt_id(unit)}-{slugify_opt_id(kw)}"


def make_cli_opt_anchor(tool: str, flag: str) -> str:
    """Return canonical anchor ID for a CLI flag or environment variable."""
    primary = flag.split(",")[-1].strip()
    return f"opt-cli-{slugify_opt_id(tool)}-{slugify_opt_id(primary)}"


def make_runner_opt_anchor(flag: str) -> str:
    """Return canonical anchor ID for a run-ao3k-scexao.sh / sim-ao3k-scexao.milk flag."""
    return make_cli_opt_anchor("run-ao3k-scexao.sh", flag)


RUNNER_CLI_OPTIONS: list[dict[str, object]] = [
    {
        "flag": "--preset",
        "key": "preset",
        "arg": (
            "<DEFAULT|DEFAULT-BRIGHT|DEFAULT-SLOW|DEFAULT-BRIGHT-SLOW|"
            "DEFAULT-FAINT|DEFAULT-MVM|DEFAULT-F|DEFAULT-F-NULL|STAGE1>"
        ),
        "type": "choice",
        "choices": [
            "DEFAULT",
            "DEFAULT-BRIGHT",
            "DEFAULT-SLOW",
            "DEFAULT-BRIGHT-SLOW",
            "DEFAULT-FAINT",
            "DEFAULT-MVM",
            "DEFAULT-F",
            "DEFAULT-F-NULL",
            "STAGE1",
        ],
        "default": "",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Standard Simulation Preset",
        "description": (
            "Apply maintained standard simulation preset before explicit CLI flags: "
            "DEFAULT (m=8, 1x wind; Cal-FFT-GN R_null + dm-fourier + modalopt/EOF + CMODES), "
            "DEFAULT-BRIGHT (m=6, 1x wind), "
            "DEFAULT-SLOW (m=8, 0.05x / 20x slower disturbances), "
            "DEFAULT-BRIGHT-SLOW (m=6, 0.05x / 20x slower disturbances), "
            "DEFAULT-FAINT (m=10.5, 250 Hz both stages, 2-stage Cal-FFT-GN + MR-DM1), "
            "DEFAULT-MVM (linear SVD wfs-orth MVM baseline), "
            "DEFAULT-F (legacy pixel-Laplacian Cal-FFT-GN), "
            "DEFAULT-F-NULL (Cal-FFT-GN R_null without modalopt/CMODES), "
            "or STAGE1 (AO3k Stage 1 only)"
        ),
    },
    {
        "flag": "--seeing",
        "key": "seeing",
        "arg": "<arcsec>",
        "type": "float",
        "default": "0.8",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Seeing [arcsec]",
        "description": "Atmospheric seeing FWHM at 0.50 um reference wavelength [arcsec]",
    },
    {
        "flag": "--star-mag",
        "key": "star_mag",
        "arg": "<mag>",
        "type": "float",
        "default": "8.0 (bench)",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Star Mag [mV=mH]",
        "description": "Override guide/science star Vega magnitude mV=mH (A0V Teff=9600 K)",
    },
    {
        "flag": "--phys-time",
        "key": "phys_time",
        "arg": "<sec>",
        "type": "float",
        "default": "10.0",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Phys Time [s]",
        "description": "Physical closed-loop science integration time [s]",
    },
    {
        "flag": "--wall-rate",
        "key": "wall_rate",
        "arg": "<hz>",
        "type": "float",
        "default": "lockstep fused (1000 calib), 160 mod",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Wall Rate [Hz]",
        "description": "Optional wall-clock rate cap [Hz] on top of 1:1 lockstep pacing",
    },
    {
        "flag": "--calib-rate",
        "key": "calib_rate",
        "arg": "<hz>",
        "type": "float",
        "default": "matches --wall-rate",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Calib Rate [Hz]",
        "description": "Override wall-clock rate for mlat/takeref calibration steps [Hz]",
    },
    {
        "flag": "--no-fast-calib",
        "key": "no_fast_calib",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Disable Fast Calib",
        "description": "Disable fused lockstep step-and-shoot RM; use real-time paced RM",
    },
    {
        "flag": "--bench-mode",
        "key": "bench_mode",
        "arg": "<fused|modular>",
        "type": "choice",
        "choices": ["fused", "modular"],
        "default": "fused",
        "group": "Optical Bench",
        "tier": "core",
        "label": "cacaosim Mode",
        "description": "Optical bench engine: fused zero-hop htsim or modular per-element FPS",
    },
    {
        "flag": "--oversample",
        "key": "oversample",
        "arg": "<int>",
        "type": "int",
        "default": "0 (bench=4)",
        "group": "Optical Bench",
        "tier": "core",
        "label": "Oversample K",
        "description": "Temporal oversampling factor K (0 = inherit .bench value = 4 -> 8 kHz)",
    },
    {
        "flag": "--clock-skew-us",
        "key": "clock_skew_us",
        "arg": "<float>",
        "type": "float",
        "default": "",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "Clock Skew [us]",
        "description": "Stage-2 WFS clock trigger offset [us] relative to Stage 1",
    },
    {
        "flag": "--wfs1-mod-rad",
        "key": "wfs1_mod_rad",
        "arg": "<float>",
        "type": "float",
        "default": "3.0 (bench)",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "Stg1 PyWFS Mod [l/D]",
        "description": "Override Stage-1 NIR PyWFS modulation radius [l/D] (0 = unmodulated)",
    },
    {
        "flag": "--wfs2-mod-rad",
        "key": "wfs2_mod_rad",
        "arg": "<float>",
        "type": "float",
        "default": "3.0 (bench)",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "Stg2 PyWFS Mod [l/D]",
        "description": "Override Stage-2 Vis PyWFS modulation radius [l/D] (0 = unmodulated)",
    },
    {
        "flag": "--wfs1-rate",
        "key": "wfs1_rate",
        "arg": "<hz>",
        "type": "float",
        "default": "1000",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "Stg1 WFS Rate [Hz]",
        "description": (
            "Stage-1 NIR PyWFS frame rate [Hz], integer divisor of 2000 "
            "(e.g. 250/500/1000)"
        ),
    },
    {
        "flag": "--wfs2-rate",
        "key": "wfs2_rate",
        "arg": "<hz>",
        "type": "float",
        "default": "2000",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "Stg2 WFS Rate [Hz]",
        "description": (
            "Stage-2 Vis PyWFS frame rate [Hz], integer divisor of 2000 "
            "(e.g. 250/500/1000/2000)"
        ),
    },
    {
        "flag": "--mr-dm1",
        "key": "mr_dm1",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Control",
        "tier": "core",
        "label": "Stg1 Multi-Rate DM",
        "description": (
            "Enable Stage-1 multi-rate 1 kHz DM command pacing "
            "(mvalpacer-1 + EOF velocity)"
        ),
    },
    {
        "flag": "--no-mr-dm1",
        "key": "no_mr_dm1",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Disable Stg1 Multi-Rate DM",
        "description": "Disable Stage-1 multi-rate DM pacing (override preset default)",
    },
    {
        "flag": "--mr-substeps",
        "key": "mr_substeps",
        "arg": "<int>",
        "type": "int",
        "default": "1000 / wfs1-rate",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "MR DM Substeps K_sub",
        "description": "Override Stage-1 DM sub-steps K_sub per WFS1 exposure frame",
    },
    {
        "flag": "--mr-vel-gain",
        "key": "mr_vel_gain",
        "arg": "<float>",
        "type": "float",
        "default": "1.0",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "MR Velocity Gain",
        "description": "Stage-1 multi-rate centered linear-ramp velocity gain multiplier",
    },
    {
        "flag": "--mr-vel-reg-mult",
        "key": "mr_vel_reg_mult",
        "arg": "<float>",
        "type": "float",
        "default": "3.5",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "MR Vel Reg Mult",
        "description": (
            "Stage-1 multi-rate zero-DC temporal-difference velocity ridge multiplier"
        ),
    },
    {
        "flag": "--mr-dm2",
        "key": "mr_dm2",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stg2 Multi-Rate DM",
        "description": (
            "Enable Stage-2 multi-rate 2 kHz DM command pacing "
            "(mvalpacer-2 + EOF velocity)"
        ),
    },
    {
        "flag": "--no-mr-dm2",
        "key": "no_mr_dm2",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Disable Stg2 Multi-Rate DM",
        "description": "Disable Stage-2 multi-rate DM pacing (hold ZOH at WFS2 rate)",
    },
    {
        "flag": "--mr2-substeps",
        "key": "mr2_substeps",
        "arg": "<int>",
        "type": "int",
        "default": "2000 / wfs2-rate",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stg2 MR Substeps K_sub",
        "description": "Override Stage-2 DM sub-steps K_sub per WFS2 exposure frame",
    },
    {
        "flag": "--mr2-vel-gain",
        "key": "mr2_vel_gain",
        "arg": "<float>",
        "type": "float",
        "default": "1.0",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stg2 MR Velocity Gain",
        "description": "Stage-2 multi-rate centered linear-ramp velocity gain multiplier",
    },
    {
        "flag": "--mr2-vel-reg-mult",
        "key": "mr2_vel_reg_mult",
        "arg": "<float>",
        "type": "float",
        "default": "3.5",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stg2 MR Vel Reg Mult",
        "description": (
            "Stage-2 multi-rate zero-DC temporal-difference velocity ridge multiplier"
        ),
    },
    {
        "flag": "--no-stage2",
        "key": "no_stage2",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Disable Stage 2",
        "description": "Keep Stage-2 SCExAO loop open to isolate Stage-1 AO3k on final/coro cameras",
    },
    {
        "flag": "--wfs-dark-adu",
        "key": "wfs_dark_adu",
        "arg": "<float>",
        "type": "float",
        "default": "0.0",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "WFS Dark Pedestal [ADU]",
        "description": "Camera dark/bias pedestal [ADU] subtracted before WFS intensity normalization",
    },
    {
        "flag": "--wfs-bias",
        "key": "wfs_bias",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Control",
        "tier": "core",
        "label": "Dynamic WFS Bias Comp",
        "description": (
            "Enable dynamic unmodulated-PyWFS outer-cross diffraction-bias compensation "
            "(acquireWFSim .comp.WFSbias on imWFS2; under Cal-FFT-GN / DEFAULT, pyWFSfft "
            "reads raw imWFS0 natively while WFSbias on imWFS2 serves Stage-1 petal_unwrap, "
            "pyrwfstlm, and linear-MVM runs)"
        ),
    },
    {
        "flag": "--no-wfs-bias",
        "key": "no_wfs_bias",
        "arg": "",
        "type": "bool",
        "default": "ON",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Disable WFS Bias Comp",
        "description": "Disable dynamic unmodulated-PyWFS outer-cross diffraction-bias compensation",
    },
    {
        "flag": "--wfs-bias-gain",
        "key": "wfs_bias_gain",
        "arg": "<float>",
        "type": "float",
        "default": "1.0",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "WFS Bias Gain",
        "description": "Gain multiplier applied to dynamic unmodulated-PyWFS bias reference shift",
    },
    {
        "flag": "--wfs-bias-ema",
        "key": "wfs_bias_ema",
        "arg": "<float>",
        "type": "float",
        "default": "0.02",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "WFS Bias EMA Rate",
        "description": "Per-frame EMA smoothing rate (at 2 kHz; auto-scaled for Stage 1) for WFSbias_alpha",
    },
    {
        "flag": "--wfstat-validate",
        "key": "wfstat_validate",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "WFStat Validate",
        "description": "Fused mode: export beams and run CPU csim_wfstat cross-check",
    },
    {
        "flag": "--gain1",
        "key": "gain1",
        "arg": "<float>",
        "type": "float",
        "default": "0.35",
        "group": "Loop Control",
        "tier": "core",
        "label": "Stage-1 Gain",
        "description": "Stage-1 AO3k modal integrator loop gain",
    },
    {
        "flag": "--gain2",
        "key": "gain2",
        "arg": "<float>",
        "type": "float",
        "default": "0.35",
        "group": "Loop Control",
        "tier": "core",
        "label": "Stage-2 Gain",
        "description": "Stage-2 SCExAO modal integrator loop gain",
    },
    {
        "flag": "--gain3",
        "key": "gain3",
        "arg": "<float>",
        "type": "float",
        "default": "0.20",
        "group": "Loop Control",
        "tier": "core",
        "label": "Stage-3 Gain",
        "description": "Stage-3 LLOWFS modal integrator loop gain",
    },
    {
        "flag": "--mult1",
        "key": "mult1",
        "arg": "<float>",
        "type": "float",
        "default": "0.98",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stage-1 Mult",
        "description": "Stage-1 AO3k leaky integrator multiplier",
    },
    {
        "flag": "--mult2",
        "key": "mult2",
        "arg": "<float>",
        "type": "float",
        "default": "0.98",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stage-2 Mult",
        "description": "Stage-2 SCExAO leaky integrator multiplier",
    },
    {
        "flag": "--mult3",
        "key": "mult3",
        "arg": "<float>",
        "type": "float",
        "default": "0.99",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stage-3 Mult",
        "description": "Stage-3 LLOWFS leaky integrator multiplier",
    },
    {
        "flag": "--mgain-alpha",
        "key": "mgain_alpha",
        "arg": "<float>",
        "type": "float",
        "default": "0.8",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Modal Gain Alpha",
        "description": "Modal gain power-law rolloff exponent across mode index",
    },
    {
        "flag": "--mgain-floor",
        "key": "mgain_floor",
        "arg": "<float>",
        "type": "float",
        "default": "0.10",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Modal Gain Floor",
        "description": "Modal gain floor factor applied at the highest controlled mode",
    },
    {
        "flag": "--mgain-tt",
        "key": "mgain_tt",
        "arg": "<float>",
        "type": "float",
        "default": "1.0",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Tip/Tilt Gain Factor",
        "description": "Modal gain multiplier for Tip/Tilt modes 0 and 1",
    },
    {
        "flag": "--svdlim1",
        "key": "svdlim1",
        "arg": "<float>",
        "type": "float",
        "default": "0.004",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Stage-1 SVD Limit",
        "description": "Stage-1 AO3k SVD singular-value truncation threshold",
    },
    {
        "flag": "--svdlim2",
        "key": "svdlim2",
        "arg": "<float>",
        "type": "float",
        "default": "0.004",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Stage-2 SVD Limit",
        "description": "Stage-2 SCExAO SVD singular-value truncation threshold",
    },
    {
        "flag": "--svdlim3",
        "key": "svdlim3",
        "arg": "<float>",
        "type": "float",
        "default": "0.02",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Stage-3 SVD Limit",
        "description": "Stage-3 LLOWFS SVD singular-value truncation threshold",
    },
    {
        "flag": "--no-lowfs",
        "key": "no_lowfs",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Control",
        "tier": "core",
        "label": "Stage-3 LLOWFS",
        "description": "Keep Stage-3 Lyot LLOWFS loop open during science integration",
    },
    {
        "flag": "--psol-og1",
        "key": "psol_og1",
        "arg": "<float>",
        "type": "float",
        "default": "",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stg1 PSOL OG",
        "description": "Optional Stage-1 on-sky optical-gain scale for PSOL WFSfact (1/g_opt)",
    },
    {
        "flag": "--zpo-og",
        "key": "zpo_og",
        "arg": "<float>",
        "type": "float",
        "default": "1.0",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stage-2 ZPO OG",
        "description": "Stage-2 optical-gain scale applied to ZPO (0.95*g_opt) and PSOL (1/g_opt)",
    },
    {
        "flag": "--predictive",
        "key": "predictive",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "core",
        "label": "Predictive Control",
        "description": "Enable PSOL predictive control on Stage 1 (AO3k) and Stage 2 (SCExAO)",
    },
    {
        "flag": "--pf-mode",
        "key": "pf_mode",
        "arg": "<ar|eof>",
        "type": "choice",
        "choices": ["ar", "eof"],
        "default": "ar",
        "group": "Predictive Control",
        "tier": "core",
        "label": "PF Mode",
        "description": "Predictive filter architecture: ar (diagonal) or eof (block cross-mode)",
    },
    {
        "flag": "--pf-blocksize",
        "key": "pf_blocksize",
        "arg": "<int>",
        "type": "int",
        "default": "128",
        "group": "Predictive Control",
        "tier": "core",
        "label": "EOF Block Size B",
        "description": "Cross-mode Block-EOF coupled mode block size B",
    },
    {
        "flag": "--pf-trans",
        "key": "pf_trans",
        "arg": "",
        "type": "bool",
        "default": "ON (DEFAULT)",
        "group": "Predictive Control",
        "tier": "core",
        "label": "Translation-Basis EOF",
        "description": (
            "Enable block-free [Self, Dx, Dy] RKHS translation-basis EOF "
            "with wind-anchored multi-layer physics Gram prior"
        ),
    },
    {
        "flag": "--no-pf-trans",
        "key": "no_pf_trans",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "core",
        "label": "Disable Translation-Basis EOF",
        "description": "Revert to legacy B x B Block-EOF predictive control",
    },
    {
        "flag": "--pf-trans-k",
        "key": "pf_trans_k",
        "arg": "<int>",
        "type": "int",
        "default": "64",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Trans-EOF Sparse Top-K",
        "description": "Sparse top-K nonzeros per mode row in RKHS (Dx, Dy) operators",
    },
    {
        "flag": "--pf-trans-nlo",
        "key": "pf_trans_nlo",
        "arg": "<int>",
        "type": "int",
        "default": "16",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Trans-EOF Low-Order Core",
        "description": "Leading modes with anisotropically penalized free cross-coupling",
    },
    {
        "flag": "--pf-trans-lo-perp",
        "key": "pf_trans_lo_perp",
        "arg": "<float>",
        "type": "float",
        "default": "15.0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Trans-EOF Lo-Core Ridge Mult",
        "description": "Ridge multiplier on non-translational low-order cross-coupling",
    },
    {
        "flag": "--pf-mix",
        "key": "pf_mix",
        "arg": "<float>",
        "type": "float",
        "default": "0.90",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Mix (Both)",
        "description": "Predictive control mixing coefficient applied to both Stage 1 & Stage 2",
    },
    {
        "flag": "--pf-mix1",
        "key": "pf_mix1",
        "arg": "<float>",
        "type": "float",
        "default": "matches --pf-mix",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Mix Stage 1",
        "description": "Stage-1 AO3k predictive mixing coefficient override",
    },
    {
        "flag": "--pf-mix2",
        "key": "pf_mix2",
        "arg": "<float>",
        "type": "float",
        "default": "matches --pf-mix",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Mix Stage 2",
        "description": "Stage-2 SCExAO predictive mixing coefficient override",
    },
    {
        "flag": "--pf-order",
        "key": "pf_order",
        "arg": "<int>",
        "type": "int",
        "default": "8",
        "group": "Predictive Control",
        "tier": "core",
        "label": "PF Order P",
        "description": "Predictive filter temporal lookback tap order P",
    },
    {
        "flag": "--pf-reg",
        "key": "pf_reg",
        "arg": "<float>",
        "type": "float",
        "default": "0.005",
        "group": "Predictive Control",
        "tier": "core",
        "label": "PF Reg lambda",
        "description": "Stage-1 / default regularization damping parameter lambda",
    },
    {
        "flag": "--pf-reg2",
        "key": "pf_reg2",
        "arg": "<float>",
        "type": "float",
        "default": "matches --pf-reg",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Reg Stage 2",
        "description": "Optional Stage-2 SCExAO regularization damping lambda override",
    },
    {
        "flag": "--pf-maxnorm2",
        "key": "pf_maxnorm2",
        "arg": "<float>",
        "type": "float",
        "default": "",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Max ||F||^2",
        "description": "Optional per-row ||F_m||_2^2 noise amplification cap override",
    },
    {
        "flag": "--pf-nbtrain1",
        "key": "pf_nbtrain1",
        "arg": "<int>",
        "type": "int",
        "default": "2048 (ar) / 16384 (eof)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Train Win Stg1",
        "description": "Stage-1 predictive filter training window length [frames]",
    },
    {
        "flag": "--pf-nbtrain2",
        "key": "pf_nbtrain2",
        "arg": "<int>",
        "type": "int",
        "default": "2048 (ar) / 32768 (eof)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Train Win Stg2",
        "description": "Stage-2 predictive filter training window length [frames]",
    },
    {
        "flag": "--pf-minsamples1",
        "key": "pf_minsamples1",
        "arg": "<int>",
        "type": "int",
        "default": "256 (ar) / 12000 (eof)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Min Samples Stg1",
        "description": "Stage-1 minimum PSOL samples before AR/EOF filter activates",
    },
    {
        "flag": "--pf-minsamples2",
        "key": "pf_minsamples2",
        "arg": "<int>",
        "type": "int",
        "default": "256 (ar) / 24000 (eof)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Min Samples Stg2",
        "description": "Stage-2 minimum PSOL samples before AR/EOF filter activates",
    },
    {
        "flag": "--pf-warmup-sec",
        "key": "pf_warmup_sec",
        "arg": "<sec>",
        "type": "float",
        "default": "0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Warmup [s]",
        "description": "Extra closed-loop warmup [s] before starting science integration",
    },
    {
        "flag": "--pf-mgain-exp",
        "key": "pf_mgain_exp",
        "arg": "<float>",
        "type": "float",
        "default": "0.50",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Modal Exp",
        "description": "Stage-1/default modal PF mix rolloff exponent applied to mgainfact",
    },
    {
        "flag": "--pf-mgain-exp2",
        "key": "pf_mgain_exp2",
        "arg": "<float>",
        "type": "float",
        "default": "(same as --pf-mgain-exp)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Modal Exp (Stg 2)",
        "description": "Optional Stage-2 modal PF mix rolloff exponent applied to mgainfact (defaults to --pf-mgain-exp)",
    },
    {
        "flag": "--pf-blend-mode",
        "key": "pf_blend_mode",
        "arg": "<convex|parallel>",
        "type": "choice",
        "choices": ["convex", "parallel"],
        "default": "convex",
        "group": "Predictive Control",
        "tier": "core",
        "label": "PF Blend Law",
        "description": (
            "mfilt predictive blend law: convex (legacy) or parallel "
            "(residual-integrator u = u_int + mu * cmd_pf with bumpless transfer)"
        ),
    },
    {
        "flag": "--modalopt",
        "key": "modalopt",
        "arg": "",
        "type": "bool",
        "default": "off (on in DEFAULT)",
        "group": "Predictive Control",
        "tier": "core",
        "label": "Coordinated ModalOpt",
        "description": (
            "Enable online coordinated (gain, leak, pfmix) autotuner "
            "(cacao-fpsexec-modalopt) on Stage 1 & Stage 2"
        ),
    },
    {
        "flag": "--no-modalopt",
        "key": "no_modalopt",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable ModalOpt",
        "description": "Disable online coordinated modalopt autotuner (overrides DEFAULT)",
    },
    {
        "flag": "--modalopt-alpha-min",
        "key": "modalopt_alpha_min",
        "arg": "<float>",
        "type": "float",
        "default": "0.85",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "ModalOpt Min Leak",
        "description": "Lower bound on per-mode leak multiplier alpha in cacao-fpsexec-modalopt",
    },
    {
        "flag": "--modalopt-alpha-max",
        "key": "modalopt_alpha_max",
        "arg": "<float>",
        "type": "float",
        "default": "0.99998",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "ModalOpt Max Leak",
        "description": "Upper bound on per-mode leak multiplier alpha in cacao-fpsexec-modalopt",
    },
    {
        "flag": "--modalopt-dc-max",
        "key": "modalopt_dc_uncorr_max",
        "arg": "<float>",
        "type": "float",
        "default": "0.0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "ModalOpt Max DC Uncorrected",
        "description": "Max asymptotic DC uncorrected fraction enforced by modalopt (0 disables)",
    },
    {
        "flag": "--modalopt-dc-max1",
        "key": "modalopt_dc_uncorr_max1",
        "arg": "<float>",
        "type": "float",
        "default": "0.03 (DEFAULT)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "ModalOpt Stg1 Max DC Uncorrected",
        "description": "Stage-1 max asymptotic DC uncorrected fraction override for modalopt",
    },
    {
        "flag": "--modalopt-dc-max2",
        "key": "modalopt_dc_uncorr_max2",
        "arg": "<float>",
        "type": "float",
        "default": "0.10 (DEFAULT)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "ModalOpt Stg2 Max DC Uncorrected",
        "description": "Stage-2 max asymptotic DC uncorrected fraction override for modalopt",
    },
    {
        "flag": "--modalopt-rv-gdc-scale",
        "key": "modalopt_rv_gdc_scale",
        "arg": "<float>",
        "type": "float",
        "default": "60.0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "ModalOpt Fisher DC Ceiling Scale",
        "description": (
            "Fisher DC windup ceiling scale G0/kappa_m for modalopt regime-validity gating"
        ),
    },
    {
        "flag": "--modalopt-pf-mix-max",
        "key": "modalopt_pf_mix_max",
        "arg": "<float>",
        "type": "float",
        "default": "0.98",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "ModalOpt Max PF Mix",
        "description": (
            "Stage-1/global maximum per-mode predictive mix mu allowed by coordinated modalopt"
        ),
    },
    {
        "flag": "--modalopt-pf-mix-max1",
        "key": "modalopt_pf_mix_max1",
        "arg": "<float>",
        "type": "float",
        "default": "0.98",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "ModalOpt Stg1 Max PF Mix",
        "description": (
            "Stage-1 maximum per-mode predictive mix mu override for coordinated modalopt"
        ),
    },
    {
        "flag": "--modalopt-pf-mix-max2",
        "key": "modalopt_pf_mix_max2",
        "arg": "<float>",
        "type": "float",
        "default": "0.85 (<= mu_max)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "ModalOpt Stg2 Max PF Mix",
        "description": (
            "Stage-2 maximum per-mode predictive mix mu allowed by coordinated modalopt "
            "(defaults to min(mu_max, 0.85))"
        ),
    },
    {
        "flag": "--modalopt-pf-prior",
        "key": "modalopt_pf_prior_w",
        "arg": "<float>",
        "type": "float",
        "default": "0.0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "ModalOpt EOF Prior",
        "description": "Optional faint-mode eofPFmat->IIR transfer prior weight (0 = off)",
    },
    {
        "flag": "--no-modalopt-pfmix",
        "key": "no_modalopt_pfmix",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable ModalOpt PF Mix",
        "description": "Let modalopt optimize (gain, leak) only without writing aolX_mPFmixfact",
    },
    {
        "flag": "--cm-basis",
        "key": "cm_basis",
        "arg": "<auto|wfs-orth|dm-kl|dm-fourier>",
        "type": "choice",
        "choices": ["auto", "wfs-orth", "dm-kl", "dm-fourier"],
        "default": "auto",
        "group": "Wavefront Control",
        "tier": "core",
        "label": "Outer Control Basis",
        "description": (
            "Outer control mode basis for Stage 1 & 2: auto (dm-fourier under R_null Cal-FFT-GN, "
            "else wfs-orth), wfs-orth (SVD), dm-kl (von Karman KL), or dm-fourier (DM Laplacian)"
        ),
    },
    {
        "flag": "--cm1-basis",
        "key": "cm1_basis",
        "arg": "<auto|wfs-orth|dm-kl|dm-fourier>",
        "type": "choice",
        "choices": ["auto", "wfs-orth", "dm-kl", "dm-fourier"],
        "default": "auto",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stage-1 Control Basis",
        "description": "Stage-1 outer control mode basis override (auto, wfs-orth, dm-kl, or dm-fourier)",
    },
    {
        "flag": "--cm2-basis",
        "key": "cm2_basis",
        "arg": "<auto|wfs-orth|dm-kl|dm-fourier>",
        "type": "choice",
        "choices": ["auto", "wfs-orth", "dm-kl", "dm-fourier"],
        "default": "auto",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stage-2 Control Basis",
        "description": "Stage-2 outer control mode basis override (auto, wfs-orth, dm-kl, or dm-fourier)",
    },
    {
        "flag": "--cm-l0-diam",
        "key": "cm_l0_diam",
        "arg": "<float>",
        "type": "float",
        "default": "3.14465",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "DM-KL L0/D Ratio",
        "description": "von Karman outer-scale ratio L0/D for Track-B dm-kl control mode basis",
    },
    {
        "flag": "--cm-nbmode",
        "key": "cm_nbmode",
        "arg": "<int>",
        "type": "int",
        "default": "0",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Track-B Mode Count",
        "description": "Track-B DM control mode count override (0 = auto via --cm-mode-frac)",
    },
    {
        "flag": "--cm-mode-frac",
        "key": "cm_mode_frac",
        "arg": "<float>",
        "type": "float",
        "default": "0.94 (Stg1), 0.88 (Stg2)",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Controlled DM Fraction",
        "description": "Controlled active DM actuator fraction for both stages (Track-B basis)",
    },
    {
        "flag": "--cm1-mode-frac",
        "key": "cm1_mode_frac",
        "arg": "<float>",
        "type": "float",
        "default": "0.94",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stg1 Controlled DM Frac",
        "description": "Stage-1 controlled active DM actuator fraction override (Track-B basis)",
    },
    {
        "flag": "--cm2-mode-frac",
        "key": "cm2_mode_frac",
        "arg": "<float>",
        "type": "float",
        "default": "0.88",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stg2 Controlled DM Frac",
        "description": "Stage-2 controlled active DM actuator fraction override (Track-B basis)",
    },
    {
        "flag": "--cm-lap-sigma",
        "key": "cm_lap_sigma",
        "arg": "<float>",
        "type": "float",
        "default": "0.75",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "DM-Fourier Lap Sigma",
        "description": "dm-fourier Gaussian Laplacian kernel width [actuator pitch]",
    },
    {
        "flag": "--cm-pin-petals",
        "key": "cm1_pin_petals",
        "arg": "",
        "type": "bool",
        "default": "OFF (ON in DEFAULT)",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Pin Stage-1 Petals",
        "description": (
            "Pin canonical TT-orthogonal BFS pupil island-piston modes right after Tip/Tilt "
            "on Stage 1 (ON in DEFAULT presets)"
        ),
    },
    {
        "flag": "--no-cm-pin-petals",
        "key": "no_cm_pin_petals",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Unpin Stage-1 Petals",
        "description": "Keep pupil island-piston modes unpinned in Stage-1 outer control basis",
    },
    {
        "flag": "--cmodes",
        "key": "cmodes",
        "arg": "",
        "type": "bool",
        "default": "OFF (ON in DEFAULT)",
        "group": "Predictive Control",
        "tier": "core",
        "label": "Inner CMODES + Notch",
        "description": (
            "Enable decoupled inner CMODES orthogonal rotation and selective AR(P) vibration "
            "notch (milk-fpsexec-mlt-cmodes; ON in DEFAULT presets)"
        ),
    },
    {
        "flag": "--no-cmodes",
        "key": "no_cmodes",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable CMODES",
        "description": "Disable decoupled inner CMODES rotation & vibration notch (overrides DEFAULT)",
    },
    {
        "flag": "--cmodes-stage2",
        "key": "cmodes_stage2",
        "arg": "",
        "type": "bool",
        "default": "OFF (ON in DEFAULT)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES on Stage 2",
        "description": "Also enable decoupled inner CMODES rotation & AR(P) notch on Stage 2 (2 kHz)",
    },
    {
        "flag": "--no-cmodes-stage2",
        "key": "no_cmodes_stage2",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable Stage-2 CMODES",
        "description": "Disable decoupled inner CMODES on Stage 2 (overrides DEFAULT)",
    },
    {
        "flag": "--cmodes-rot-int",
        "key": "cmodes_rot_int",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES Rotated Integrator",
        "description": "Enable rotated-basis integrator update inside CMODES",
    },
    {
        "flag": "--no-cmodes-rot-int",
        "key": "no_cmodes_rot_int",
        "arg": "",
        "type": "bool",
        "default": "ON",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable CMODES Rot-Int",
        "description": "Disable rotated-basis integrator update inside CMODES (default)",
    },
    {
        "flag": "--cmodes-modes",
        "key": "cmodes_nbmode",
        "arg": "<int>",
        "type": "int",
        "default": "128",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES Subspace M_rot",
        "description": "Inner CMODES rotated subspace size M_rot (max 256)",
    },
    {
        "flag": "--cmodes-notch",
        "key": "cmodes_nbnotch",
        "arg": "<int>",
        "type": "int",
        "default": "16",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES Max Notch Modes",
        "description": "Maximum rotated CMODES channels eligible for selective AR(P) vibration notch",
    },
    {
        "flag": "--cmodes-order",
        "key": "cmodes_order",
        "arg": "<int>",
        "type": "int",
        "default": "96",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES AR(P) Order",
        "description": "Inner CMODES selective AR(P) vibration notch tap depth P (1..128)",
    },
    {
        "flag": "--cmodes-max-notch",
        "key": "cmodes_max_notch",
        "arg": "<float>",
        "type": "float",
        "default": "0.15",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES Notch Clamp [um]",
        "description": "Per-mode CMODES AR(P) notch delta command clamp [um DM]",
    },
    {
        "flag": "--cmodes-hp-hz",
        "key": "cmodes_cl_hp_hz",
        "arg": "<float>",
        "type": "float",
        "default": "8.0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES CL-PCA HP [Hz]",
        "description": "H1hp high-pass cutoff [Hz] for CMODES CL-PCA vibration extraction (0=full-band)",
    },
    {
        "flag": "--cmodes-vib-db",
        "key": "cmodes_vib_snr_db",
        "arg": "<float>",
        "type": "float",
        "default": "6.0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES Vib SNR [dB]",
        "description": "Narrowband spectral-line prominence threshold [dB] for CMODES notch gating",
    },
    {
        "flag": "--cmodes-oos-min",
        "key": "cmodes_oos_min",
        "arg": "<float>",
        "type": "float",
        "default": "0.03",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES Min OOS Gain",
        "description": "Minimum Fold-2 out-of-sample fractional MSE reduction to engage CMODES notch",
    },
    {
        "flag": "--cmodes-ar-reg",
        "key": "cmodes_ar_reg",
        "arg": "<float>",
        "type": "float",
        "default": "0.02",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES AR Ridge",
        "description": "Relative trace ridge regularization for CMODES AR(P) vibration notch solve",
    },
    {
        "flag": "--cmodes-win",
        "key": "cmodes_win_frames",
        "arg": "<int>",
        "type": "int",
        "default": "4096",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES Window [frames]",
        "description": "Sliding modal telemetry window length [frames] for CMODES solve",
    },
    {
        "flag": "--cmodes-min",
        "key": "cmodes_min_frames",
        "arg": "<int>",
        "type": "int",
        "default": "1024",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES Min Frames",
        "description": "Minimum modal telemetry frames before first CMODES basis/notch solve",
    },
    {
        "flag": "--cmodes-min-swap",
        "key": "cmodes_min_swap_sec",
        "arg": "<sec>",
        "type": "float",
        "default": "6.0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "CMODES Min Swap [s]",
        "description": "Minimum physical dwell time [s] between consecutive CMODES basis swaps",
    },
    {
        "flag": "--no-cmodes-notch",
        "key": "no_cmodes_notch",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable CMODES Notch",
        "description": "Disable inner AR(P) vibration notch while keeping CMODES Q rotation",
    },
    {
        "flag": "--cmodes-whiten",
        "key": "cmodes_whiten",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Enable CMODES Whitening",
        "description": "Enable bounded noise whitening in CMODES inner basis Q",
    },
    {
        "flag": "--no-cmodes-whiten",
        "key": "no_cmodes_whiten",
        "arg": "",
        "type": "bool",
        "default": "ON",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable CMODES Whitening",
        "description": "Disable bounded noise whitening in CMODES (pure orthogonal Q)",
    },
    {
        "flag": "--cmodes-psol-pca",
        "key": "cmodes_psol_pca",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Enable CMODES PSOL-PCA",
        "description": "Enable shrunk PSOL-PCA complement alongside CL-PCA vibration modes in CMODES",
    },
    {
        "flag": "--no-cmodes-psol-pca",
        "key": "no_cmodes_psol_pca",
        "arg": "",
        "type": "bool",
        "default": "ON",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable CMODES PSOL-PCA",
        "description": "Disable shrunk PSOL-PCA complement (rotate CL-PCA vibration modes only)",
    },
    {
        "flag": "--nbloop",
        "key": "nbloop",
        "arg": "<int>",
        "type": "int",
        "default": "1",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Hadamard Loops",
        "description": "Hadamard response-matrix averaging cycles per AO stage",
    },
    {
        "flag": "--selfrm-modes",
        "key": "selfrm_modes",
        "arg": "<int>",
        "type": "int",
        "default": "256",
        "group": "Calibration",
        "tier": "advanced",
        "label": "selfRM Modes",
        "description": "Maximum number of modes probed in selfRM optical-gain calibration",
    },
    {
        "flag": "--selfrm-iter",
        "key": "selfrm_iter",
        "arg": "<int>",
        "type": "int",
        "default": "1",
        "group": "Calibration",
        "tier": "advanced",
        "label": "selfRM Iterations",
        "description": "On-sky selfRM averaging iterations during closed-loop science",
    },
    {
        "flag": "--selfrm-zsize",
        "key": "selfrm_zsize",
        "arg": "<int>",
        "type": "int",
        "default": "26",
        "group": "Calibration",
        "tier": "advanced",
        "label": "selfRM On-Sky Steps",
        "description": "On-sky closed-loop selfRM time slices per poke (extends >=20 frames after arrival to capture loop decay)",
    },
    {
        "flag": "--selfrm-nbsettle",
        "key": "selfrm_nbsettle",
        "arg": "<int>",
        "type": "int",
        "default": "30",
        "group": "Calibration",
        "tier": "advanced",
        "label": "selfRM On-Sky Settle",
        "description": "Closed-loop settle iterations between pokes during on-sky selfRM to eliminate previous-mode residual at z=0",
    },
    {
        "flag": "--selfrm-calib-nbsettle",
        "key": "selfrm_calib_nbsettle",
        "arg": "<int>",
        "type": "int",
        "default": "8",
        "group": "Calibration",
        "tier": "advanced",
        "label": "selfRM Calib Settle",
        "description": "Open-loop settle iterations between pokes during calibration selfRM",
    },
    {
        "flag": "--no-selfrm",
        "key": "no_selfrm",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Skip selfRM",
        "description": "Skip calibration and on-sky selfRM acquisition",
    },
    {
        "flag": "--save-rm",
        "key": "save_rm",
        "arg": "<dir>",
        "type": "string",
        "default": "_work/ao3k_scexao_rm",
        "group": "Output & Telemetry",
        "tier": "advanced",
        "label": "Save RM Dir",
        "description": "Directory to archive Stage-1 & Stage-2 calibrated response matrices",
        "customizer_omit": True,
    },
    {
        "flag": "--load-rm",
        "key": "load_rm",
        "arg": "<dir>",
        "type": "string",
        "default": "",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Load RM Dir",
        "description": "Load pre-saved response matrices from <dir>/stage1 and <dir>/stage2",
    },
    {
        "flag": "--outdir",
        "key": "outdir",
        "arg": "<dir>",
        "type": "string",
        "default": "_work/ao3k_scexao",
        "group": "Output & Telemetry",
        "tier": "advanced",
        "label": "Output Dir",
        "description": "Output directory for REPORT.md, plots, metrics JSON, and run_options.json",
        "customizer_omit": True,
    },
    {
        "flag": "--save-telemetry",
        "key": "save_telemetry",
        "arg": "[none|standard|speckle|truth]",
        "type": "choice",
        "choices": ["none", "standard", "speckle", "truth"],
        "default": "none",
        "group": "Output & Telemetry",
        "tier": "core",
        "label": "Telemetry Mode",
        "description": "Record WFS, PSF, DM, and modal FITS cubes (none/standard/speckle/truth)",
    },
    {
        "flag": "--telemetry-dir",
        "key": "telemetry_dir",
        "arg": "<dir>",
        "type": "string",
        "default": "<outdir>/telemetry",
        "group": "Output & Telemetry",
        "tier": "advanced",
        "label": "Telemetry Dir",
        "description": (
            "Override telemetry FITS output directory (overwritten unless --keep-telemetry)"
        ),
    },
    {
        "flag": "--keep-telemetry",
        "key": "keep_telemetry",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Output & Telemetry",
        "tier": "advanced",
        "label": "Keep Telemetry",
        "description": "Archive previous telemetry directory (<dir>_<UTC>) instead of erasing it",
    },
    {
        "flag": "--psf-navg",
        "key": "psf_navg",
        "arg": "<int>",
        "type": "int",
        "default": "20 (standard) / 1 (speckle)",
        "group": "Output & Telemetry",
        "tier": "advanced",
        "label": "PSF Subframe N_avg",
        "description": "Science PSF subframe integration count (20 = 100 Hz; 1 = 2 kHz speckle)",
    },
    {
        "flag": "--no-tlm-analysis",
        "key": "no_tlm_analysis",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Analysis & SysID",
        "tier": "advanced",
        "label": "Skip TLM Analysis",
        "description": "Skip post-run milk-mlt-aotlm PSFR & AO optimization report",
    },
    {
        "flag": "--calib-2wfs1dm",
        "key": "calib_2wfs1dm",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Analysis & SysID",
        "tier": "core",
        "label": "2-WFS/1-DM Calib",
        "description": "Run post-loop 2-WFS + 1-DM telemetry calibration (Mab, Mdb, Mda_virt)",
    },
    {
        "flag": "--sysid-modes",
        "key": "sysid_modes",
        "arg": "<int>",
        "type": "int",
        "default": "40",
        "group": "Analysis & SysID",
        "tier": "advanced",
        "label": "SysID Modes",
        "description": "Leading Stage-2 modes solved in --calib-2wfs1dm system identification",
    },
    {
        "flag": "--sysid-whiten-order",
        "key": "sysid_whiten_order",
        "arg": "<int>",
        "type": "int",
        "default": "4",
        "group": "Analysis & SysID",
        "tier": "advanced",
        "label": "SysID Whiten AR(p)",
        "description": "Causal AR(p) temporal whitening filter order W(z) for --calib-2wfs1dm",
    },
    {
        "flag": "--skip-microbench",
        "key": "skip_microbench",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Analysis & SysID",
        "tier": "advanced",
        "label": "Skip Microbench",
        "description": "Skip cacaosim-benchmark kernel sweep when generating COMPUTE_REPORT.md",
    },
    {
        "flag": "--compare-modes",
        "key": "compare_modes",
        "arg": "<file.json>",
        "type": "string",
        "default": "",
        "group": "Analysis & SysID",
        "tier": "advanced",
        "label": "Compare Modes JSON",
        "description": "Optional modular-vs-fused comparison JSON embedded into COMPUTE_REPORT.md",
    },
    {
        "flag": "--dm1-preshaper",
        "key": "dm1_preshaper",
        "arg": "<fits>",
        "type": "string",
        "default": "",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Stg1 DM Pre-Shaper",
        "description": "Stage-1 4 kHz DM pre-shaper MIMO FIR kernel FITS (dmpreshaper)",
    },
    {
        "flag": "--dynpsol1",
        "key": "dynpsol1",
        "arg": "<fits>",
        "type": "string",
        "default": "",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stg1 Dyn PSOL Kernel",
        "description": "Stage-1 Dynamic PSOL impulse kernel FITS (H_mimo / H_diag)",
    },
    {
        "flag": "--dynpsol2",
        "key": "dynpsol2",
        "arg": "<fits>",
        "type": "string",
        "default": "",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stg2 Dyn PSOL Kernel",
        "description": "Stage-2 Dynamic PSOL impulse kernel FITS (H_diag / H_mimo)",
    },
    {
        "flag": "--online-og1",
        "key": "online_og1",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Calibration",
        "tier": "core",
        "label": "Stg1 Online OG",
        "description": "Enable Stage-1 closed-loop DM-poke online optical gain (modalog; ON in DEFAULT/STAGE1)",
    },
    {
        "flag": "--no-online-og1",
        "key": "no_online_og1",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Disable Stg1 Online OG",
        "description": "Disable Stage-1 closed-loop DM-poke online optical gain (overrides DEFAULT/STAGE1)",
    },
    {
        "flag": "--og1-ampl",
        "key": "og1_ampl",
        "arg": "<float>",
        "type": "float",
        "default": "0.0015",
        "group": "Calibration",
        "tier": "advanced",
        "label": "OG1 Probe Ampl",
        "description": "Stage-1 online-OG DM probe RMS amplitude [um]",
    },
    {
        "flag": "--og1-start",
        "key": "og1_start",
        "arg": "<int>",
        "type": "int",
        "default": "2",
        "group": "Calibration",
        "tier": "advanced",
        "label": "OG1 Start Mode",
        "description": "Stage-1 online-OG first probed mode index (2 skips Tip/Tilt)",
    },
    {
        "flag": "--og1-nbmode",
        "key": "og1_nbmode",
        "arg": "<int>",
        "type": "int",
        "default": "128",
        "group": "Calibration",
        "tier": "advanced",
        "label": "OG1 Mode Count",
        "description": "Stage-1 online-OG maximum probed modal index count",
    },
    {
        "flag": "--og1-stride",
        "key": "og1_stride",
        "arg": "<int>",
        "type": "int",
        "default": "8",
        "group": "Calibration",
        "tier": "advanced",
        "label": "OG1 Mode Stride",
        "description": "Stage-1 online-OG sparse modal probing stride",
    },
    {
        "flag": "--og1-hold",
        "key": "og1_hold",
        "arg": "<int>",
        "type": "int",
        "default": "3",
        "group": "Calibration",
        "tier": "advanced",
        "label": "OG1 Hold Frames",
        "description": "Stage-1 online-OG probe sample-and-hold length [frames]",
    },
    {
        "flag": "--og1-warmup-only",
        "key": "og1_warmup_only",
        "arg": "",
        "type": "bool",
        "default": "ON",
        "group": "Calibration",
        "tier": "advanced",
        "label": "OG1 Warmup-Only Probing",
        "description": (
            "Freeze Stage-1 mWFSfact and disable DM probe after R0 warmup for zero-probe "
            "science (default: ON)"
        ),
    },
    {
        "flag": "--og1-continuous",
        "key": "og1_continuous",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Calibration",
        "tier": "advanced",
        "label": "OG1 Continuous Probing",
        "description": "Keep Stage-1 modalog DM probe active throughout science integration",
    },
    {
        "flag": "--og1-no-apply",
        "key": "og1_no_apply",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Calibration",
        "tier": "advanced",
        "label": "OG1 Shadow Mode",
        "description": "Run Stage-1 modalog in shadow mode without writing aol1_mWFSfact",
    },
    {
        "flag": "--live-2wfs1dm-sec",
        "key": "live_2wfs1dm_sec",
        "arg": "<sec>",
        "type": "float",
        "default": "0",
        "group": "Calibration",
        "tier": "core",
        "label": "Live 2WFS1DM [s]",
        "description": "Capture live Stage-2 2WFS1DM ivdiff burst [s] and apply via mlt.apply2wfs1dm",
    },
    {
        "flag": "--windlayers1",
        "key": "windlayers1",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "core",
        "label": "Stg1 Windlayers",
        "description": "Enable live Stage-1 mlt-windlayers profiler feeding EOF physics-Gram prior",
    },
    {
        "flag": "--pf-zoh-ridge",
        "key": "pf_zoh_ridge",
        "arg": "<ON|OFF>",
        "type": "choice",
        "choices": ["ON", "OFF"],
        "default": "",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Stg1 PF ZOH Ridge",
        "description": "Stage-1 mkEOFPF ZOH-centered ridge regularization toggle (ON/OFF)",
    },
    {
        "flag": "--pf-zoh-ridge2",
        "key": "pf_zoh_ridge2",
        "arg": "<ON|OFF>",
        "type": "choice",
        "choices": ["ON", "OFF"],
        "default": "",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Stg2 PF ZOH Ridge",
        "description": "Stage-2 mkEOFPF ZOH-centered ridge regularization toggle (ON/OFF)",
    },
    {
        "flag": "--mult-tt",
        "key": "mult_tt",
        "arg": "<float>",
        "type": "float",
        "default": "",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stg1 TT Leak Mult",
        "description": "Optional Stage-1 Tip/Tilt (m=0,1) leak multiplier override",
    },
    {
        "flag": "--mmult-floor",
        "key": "mmult_floor",
        "arg": "<float>",
        "type": "float",
        "default": "",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stg1 Modal Leak Floor",
        "description": "Optional Stage-1 highest-mode leak multiplier floor (unset = flat mult1)",
    },
    {
        "flag": "--mmult-alpha",
        "key": "mmult_alpha",
        "arg": "<float>",
        "type": "float",
        "default": "1.0",
        "group": "Loop Control",
        "tier": "advanced",
        "label": "Stg1 Modal Leak Alpha",
        "description": "Stage-1 power-law exponent shaping per-mode leak multiplier rolloff",
    },
    {
        "flag": "--dmmask-rmax",
        "key": "dmmask_rmax",
        "arg": "<float>",
        "type": "float",
        "default": "",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Stg1 Active DM Mask Rmax",
        "description": "Optional Stage-1 active DM mask outer radius [act] for outer-rim slaving",
    },
    {
        "flag": "--dmmask-rmax2",
        "key": "dmmask_rmax2",
        "arg": "<float>",
        "type": "float",
        "default": "",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Stg2 Active DM Mask Rmax",
        "description": "Optional Stage-2 active DM mask outer radius [act] for outer-rim slaving",
    },
    {
        "flag": "--dmmask-rmin",
        "key": "dmmask_rmin",
        "arg": "<float>",
        "type": "float",
        "default": "",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Stg1 Active DM Mask Rmin",
        "description": "Optional Stage-1 active DM mask inner CO radius [act] for central-obstruction rim slaving",
    },
    {
        "flag": "--no-dmmask-cobs-slave",
        "key": "no_dmmask_cobs_slave",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Disable Harmonic CO/Rim DM Slaving",
        "description": "Disable harmonic slaving of central-obstruction and outer-rim DM actuators (default: ON)",
    },
    {
        "flag": "--dmmask-spider-thr",
        "key": "dmmask_spider_thr",
        "arg": "<float>",
        "type": "float",
        "default": "0.0",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Spider Slaving Threshold",
        "description": "Optional radial dmmap/p75(r) threshold for harmonic spider-actuator slaving (0 = off)",
    },
    {
        "flag": "--wfsmask-dilate",
        "key": "wfsmask_dilate",
        "arg": "<float>",
        "type": "float",
        "default": "2",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Stg1 WFS Mask Dilation [pix]",
        "description": "Stage-1 PyWFS mask CO-cavity dilation radius [pix] to capture Hilbert-darkened CO-edge flux without spider-shadow windup (0 = off)",
    },
    {
        "flag": "--wfsmask-dilate2",
        "key": "wfsmask_dilate2",
        "arg": "<float>",
        "type": "float",
        "default": "2",
        "group": "Calibration",
        "tier": "advanced",
        "label": "Stg2 WFS Mask Dilation [pix]",
        "description": "Stage-2 PyWFS mask CO-cavity dilation radius [pix] to capture Hilbert-darkened CO-edge flux without spider-shadow windup (0 = off)",
    },
    {
        "flag": "--pf-mix-tt",
        "key": "pf_mix_tt",
        "arg": "<float>",
        "type": "float",
        "default": "",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Stg1 LO PF Mix",
        "description": "Optional Stage-1 leading low-order (0..lo-1) predictive mix override [0..1]",
    },
    {
        "flag": "--pf-lo-nmode",
        "key": "pf_lo_nmode",
        "arg": "<int>",
        "type": "int",
        "default": "2",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Stg1 LO Override Modes",
        "description": "Number of leading Stage-1 modes receiving --pf-mix-tt / --mult-tt overrides",
    },
    {
        "flag": "--pf-diff-basis",
        "key": "pf_diff_basis",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Unified Diff-Basis EOF",
        "description": "Use unified temporal-difference basis block-EOF solver across all modes",
    },
    {
        "flag": "--no-pf-diff-basis",
        "key": "no_pf_diff_basis",
        "arg": "",
        "type": "bool",
        "default": "ON",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable Unified Diff-Basis",
        "description": "Disable unified difference-basis block-EOF (use legacy 2-path solver)",
    },
    {
        "flag": "--pf-diff-nmode",
        "key": "pf_diff_nmode",
        "arg": "<int>",
        "type": "int",
        "default": "0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Diff-Space Modes",
        "description": "Stage-1 leading modes solved in temporal-difference EOF space (0=off)",
    },
    {
        "flag": "--pf-diff-order",
        "key": "pf_diff_order",
        "arg": "<int>",
        "type": "int",
        "default": "0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Diff-Space Order",
        "description": "Difference-space EOF lookback tap order (0=diagorder, 2..64)",
    },
    {
        "flag": "--pf-diff-reg",
        "key": "pf_diff_reg",
        "arg": "<float>",
        "type": "float",
        "default": "0.05",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Diff-Space Reg",
        "description": "Difference-space EOF relative regularization damping lambda",
    },
    {
        "flag": "--pf-diff-maxnorm2",
        "key": "pf_diff_maxnorm2",
        "arg": "<float>",
        "type": "float",
        "default": "4.0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Diff MaxNorm2",
        "description": "Difference-space EOF position-equivalent ||W_m||_2^2 norm cap",
    },
    {
        "flag": "--pf-diff-maxdcgain",
        "key": "pf_diff_maxdcgain",
        "arg": "<float>",
        "type": "float",
        "default": "0.9995",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Diff MaxDCGain",
        "description": "Difference-space EOF exact self-DC gain (0.9..0.99995)",
    },
    {
        "flag": "--pf-gram-halflife",
        "key": "pf_gram_halflife",
        "arg": "<int>",
        "type": "int",
        "default": "0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Gram Halflife (Stg1)",
        "description": "Stage-1 extended-memory chunk-Gram exponential half-life [frames] (0=sliding; 60000 in DEFAULT)",
    },
    {
        "flag": "--pf-gram-halflife2",
        "key": "pf_gram_halflife2",
        "arg": "<int>",
        "type": "int",
        "default": "",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Gram Halflife (Stg2)",
        "description": "Stage-2 extended-memory chunk-Gram half-life [frames] (auto-scaled 2000/wfs1_rate; 120000 in DEFAULT)",
    },
    {
        "flag": "--pf-regime-kmax",
        "key": "pf_regime_kmax",
        "arg": "<int>",
        "type": "int",
        "default": "0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Regime Anchors",
        "description": "Regime-weighted Gram library max cluster anchor count K (0=off, <=16; 8 in DEFAULT)",
    },
    {
        "flag": "--pf-regime-kappa",
        "key": "pf_regime_kappa",
        "arg": "<float>",
        "type": "float",
        "default": "0.03",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Regime Kappa",
        "description": "Regime-weighted Gram floor weight kappa for dissimilar anchors",
    },
    {
        "flag": "--pf-regime-bw",
        "key": "pf_regime_bw",
        "arg": "<float>",
        "type": "float",
        "default": "3.5",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Regime Bandwidth",
        "description": "Regime Gaussian kernel bandwidth h in wind+seeing descriptor space",
    },
    {
        "flag": "--pf-regime-rlim",
        "key": "pf_regime_rlim",
        "arg": "<float>",
        "type": "float",
        "default": "4.5",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Regime Spawn Radius",
        "description": "Minimum descriptor-space distance to spawn a new EOF/REG anchor",
    },
    {
        "flag": "--pf-regime-act-scale",
        "key": "pf_regime_act_scale",
        "arg": "",
        "type": "bool",
        "default": "OFF (ON in DEFAULT)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Regime Actuator Scale",
        "description": (
            "Scale EOF/REG wind descriptor by actuator-crossing shift v*tau_lat/d_act "
            "(ON in DEFAULT presets)"
        ),
    },
    {
        "flag": "--no-pf-regime-act-scale",
        "key": "no_pf_regime_act_scale",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable Regime Act Scale",
        "description": "Disable actuator-crossing wind scaling in EOF/REG regime descriptor",
    },
    {
        "flag": "--pf-regime-merge",
        "key": "pf_regime_merge",
        "arg": "",
        "type": "bool",
        "default": "OFF (ON in DEFAULT)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Regime Gram Merge",
        "description": (
            "Enable closed-form Gram merge and bootstrap orphan eviction in EOF/REG library "
            "(ON in DEFAULT presets)"
        ),
    },
    {
        "flag": "--no-pf-regime-merge",
        "key": "no_pf_regime_merge",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable Regime Gram Merge",
        "description": "Disable closed-form Gram merge & orphan eviction in EOF/REG library",
    },
    {
        "flag": "--pf-regime-bw-adapt",
        "key": "pf_regime_bw_adapt",
        "arg": "",
        "type": "bool",
        "default": "OFF (ON in DEFAULT)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Regime BW Ladder",
        "description": (
            "Enable 4-bandwidth causal OOS ladder for EOF/REG Gaussian kernel blending "
            "(ON in DEFAULT presets)"
        ),
    },
    {
        "flag": "--no-pf-regime-bw-adapt",
        "key": "no_pf_regime_bw_adapt",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable Regime BW Ladder",
        "description": "Disable 4-bandwidth causal OOS ladder in EOF/REG regime blending",
    },
    {
        "flag": "--pf-regime-metric-adapt",
        "key": "pf_regime_metric_adapt",
        "arg": "",
        "type": "bool",
        "default": "OFF (ON in DEFAULT)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Regime NNLS Metric",
        "description": (
            "Enable online NNLS regime distance-metric refinement in EOF/REG "
            "(ON in DEFAULT presets)"
        ),
    },
    {
        "flag": "--no-pf-regime-metric-adapt",
        "key": "no_pf_regime_metric_adapt",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable Regime NNLS Metric",
        "description": "Disable online NNLS regime distance-metric refinement in EOF/REG",
    },
    {
        "flag": "--pf-regime-merge-thresh",
        "key": "pf_regime_merge_thresh",
        "arg": "<float>",
        "type": "float",
        "default": "1.25",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Regime Merge Thresh",
        "description": "Gram merge ratio threshold in EOF/REG library (<thresh triggers merge)",
    },
    {
        "flag": "--pf-fx1",
        "key": "pf_fx1",
        "arg": "<fits>",
        "type": "string",
        "default": "",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Stg1 FX-EOF Kernel",
        "description": "Stage-1 Pass-2 Filtered-X EOF DM impulse kernel FITS",
    },
    {
        "flag": "--pf-fx2",
        "key": "pf_fx2",
        "arg": "<fits>",
        "type": "string",
        "default": "",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Stg2 FX-EOF Kernel",
        "description": "Stage-2 Pass-2 Filtered-X EOF DM impulse kernel FITS",
    },
    {
        "flag": "--pf-dmmodes1",
        "key": "pf_dmmodes1",
        "arg": "<fits>",
        "type": "string",
        "default": "",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Stg1 PF DM Modes",
        "description": "Stage-1 DM modal basis FITS cube for windlayers Fourier physics Gram",
    },
    {
        "flag": "--pf-n-prior",
        "key": "pf_n_prior",
        "arg": "<float>",
        "type": "float",
        "default": "1024",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Wind Prior N",
        "description": "Equivalent sample weight N_prior for Stage-1 windlayers physics Gram",
    },
    {
        "flag": "--pf-wl-switch-decay",
        "key": "pf_wl_switch_decay",
        "arg": "<float>",
        "type": "float",
        "default": "0.20",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "PF Switch Decay",
        "description": "Empirical Gram decay multiplier applied upon windlayers switch trigger",
    },
    {
        "flag": "--regime-profile",
        "key": "regime_profile",
        "arg": "<none|standard>",
        "type": "choice",
        "choices": ["none", "standard"],
        "default": "none",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Regime Profile",
        "description": "Matched warmup + science 3-regime atmospheric schedule (R0 nominal, R1 fast/rotated/degraded, R2 slow/good; standard in DEFAULT/STAGE1)",
    },
    {
        "flag": "--regime-ramp-s",
        "key": "regime_ramp_s",
        "arg": "<sec>",
        "type": "float",
        "default": "0.5",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Regime Ramp [s]",
        "description": "Smooth C1 cosine slew duration [s] for regime wind-speed, direction, and seeing transitions",
    },
    {
        "flag": "--wind-switch-sec",
        "key": "wind_switch_sec",
        "arg": "<sec>",
        "type": "float",
        "default": "0",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Wind Switch [s]",
        "description": "Physical time [s] to trigger live phase-continuous wind rotation (0=off)",
    },
    {
        "flag": "--wind-switch-deg",
        "key": "wind_switch_deg",
        "arg": "<deg>",
        "type": "float",
        "default": "60.0",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Wind Switch [deg]",
        "description": "Phase-continuous wind direction rotation angle [deg] at --wind-switch-sec",
    },
    {
        "flag": "--disturb-speed",
        "key": "disturb_speed",
        "arg": "<float>",
        "type": "float",
        "default": "1.0",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Disturbance Speed Scale",
        "description": (
            "Global temporal speed multiplier for all disturbances "
            "(atmosphere, gusts, vibrations, petaling; 0.25 = 4x slower)"
        ),
    },
    {
        "flag": "--vib-freq-scale",
        "key": "vib_freq_scale",
        "arg": "<float>",
        "type": "float",
        "default": "1.0",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Vibration Freq Scale",
        "description": (
            "Frequency multiplier for the 5 telescope & bench vibration modes "
            "(defaults to --disturb-speed)"
        ),
    },
    {
        "flag": "--modalwhite",
        "key": "modalwhite",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Analysis & SysID",
        "tier": "core",
        "label": "Modal Whiteness",
        "description": "Run real-time lag>=ceil(tau) closed-loop whiteness monitor (modalwhite)",
    },
    {
        "flag": "--selflearn",
        "key": "selflearn",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "core",
        "label": "Cascaded Self-Learning",
        "description": "Cascade online Global + Clustered (libgric) self-learning on top of Block-EOF",
    },
    {
        "flag": "--selflearn-modes",
        "key": "selflearn_modes",
        "arg": "<int>",
        "type": "int",
        "default": "128",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Self-Learn Modes",
        "description": "Maximum controlled modal dimension tweaked by cacaopc-selflearn",
    },
    {
        "flag": "--selflearn-kmax",
        "key": "selflearn_kmax",
        "arg": "<int>",
        "type": "int",
        "default": "16",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Self-Learn Clusters",
        "description": "Maximum libgric cluster anchors maintained by cacaopc-selflearn",
    },
    {
        "flag": "--selflearn-nl-mode",
        "key": "selflearn_nl_mode",
        "arg": "<int>",
        "type": "int",
        "default": "0",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Self-Learn NL Mode",
        "description": "Self-learning PyWFS nonlinear basis mode (0=linear, 1=odd PyWFS terms, 2=odd+even; 1 in DEFAULT/STAGE1)",
    },
    {
        "flag": "--selflearn-bw-adapt",
        "key": "selflearn_bw_adapt",
        "arg": "",
        "type": "bool",
        "default": "OFF (ON in DEFAULT)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Self-Learn BW Ladder",
        "description": "Enable 4-bandwidth causal OOS kernel ladder in cacaopc-selflearn (ON in DEFAULT)",
    },
    {
        "flag": "--no-selflearn-bw-adapt",
        "key": "no_selflearn_bw_adapt",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable Self-Learn BW",
        "description": "Disable 4-bandwidth causal OOS ladder in cacaopc-selflearn",
    },
    {
        "flag": "--selflearn-merge",
        "key": "selflearn_merge_on",
        "arg": "",
        "type": "bool",
        "default": "OFF (ON in DEFAULT)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Self-Learn Cluster Merge",
        "description": "Enable closed-form Gram merge of redundant GRIC clusters in cacaopc-selflearn (ON in DEFAULT)",
    },
    {
        "flag": "--no-selflearn-merge",
        "key": "no_selflearn_merge",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable Self-Learn Merge",
        "description": "Disable closed-form Gram merge of redundant GRIC clusters in cacaopc-selflearn",
    },
    {
        "flag": "--selflearn-metric-adapt",
        "key": "selflearn_metric_adapt",
        "arg": "",
        "type": "bool",
        "default": "OFF (ON in DEFAULT)",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Self-Learn NNLS Metric",
        "description": "Enable online NNLS key-metric refinement in cacaopc-selflearn (ON in DEFAULT)",
    },
    {
        "flag": "--no-selflearn-metric-adapt",
        "key": "no_selflearn_metric_adapt",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Predictive Control",
        "tier": "advanced",
        "label": "Disable Self-Learn Metric",
        "description": "Disable online NNLS key-metric refinement in cacaopc-selflearn",
    },
    {
        "flag": "--no-pyrwfs-tlm",
        "key": "no_pyrwfs_tlm",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Telemetry & Reports",
        "tier": "common",
        "label": "Disable PyWFS Telemetry",
        "description": (
            "Disable live Stage-1 & Stage-2 Pyramid WFS telemetry monitors "
            "(cacao-fpsexec-pyrwfstlm; enabled by default)"
        ),
    },
    {
        "flag": "--pyrwfs-stride",
        "key": "pyrwfs_stride",
        "arg": "<int>",
        "type": "int",
        "default": "auto (~200 Hz)",
        "group": "Telemetry & Reports",
        "tier": "advanced",
        "label": "PyWFS Telemetry Stride",
        "description": (
            "Override Stage-1 frame decimation stride for cacao-fpsexec-pyrwfstlm "
            "(Stage-2 scales proportionally to match physical cadence)"
        ),
    },
    {
        "flag": "--petal-ctrl",
        "key": "petal_ctrl",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal-Unwrap Controller",
        "description": "Enable Stage-1 passive petal-unwrap JIT controller (petal-1 -> dm01disp06)",
    },
    {
        "flag": "--no-petal-ctrl",
        "key": "no_petal_ctrl",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Disable Petal-Unwrap Controller",
        "description": "Explicitly disable Stage-1 passive petal-unwrap JIT controller (overrides presets)",
    },
    {
        "flag": "--petal-use-sign",
        "key": "petal_use_sign",
        "arg": "<mode>",
        "type": "str",
        "default": "auto",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Sign Mode",
        "description": "Petal sign disambiguation mode: auto (from chrom_sep), 1 (fused-silica), or 0 (achrom trial)",
    },
    {
        "flag": "--petal-alpha",
        "key": "petal_alpha",
        "arg": "<float>",
        "type": "float",
        "default": "0.0018",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal EMA Alpha",
        "description": "Petal EMA smoothing factor per Stage-1 WFS frame",
    },
    {
        "flag": "--petal-warmup",
        "key": "petal_warmup",
        "arg": "<int>",
        "type": "int",
        "default": "900",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Warmup Frames",
        "description": "Petal averaging warmup frames before jump trigger is armed",
    },
    {
        "flag": "--petal-th-even",
        "key": "petal_th_even",
        "arg": "<float>",
        "type": "float",
        "default": "0.62",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Even Threshold",
        "description": "Petal even-mode jump detection threshold in waves",
    },
    {
        "flag": "--petal-th-sign",
        "key": "petal_th_sign",
        "arg": "<float>",
        "type": "float",
        "default": "0.65",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Sign Threshold",
        "description": "Petal odd chromatic sign confirmation threshold",
    },
    {
        "flag": "--petal-fast-alpha",
        "key": "petal_fast_alpha",
        "arg": "<float>",
        "type": "float",
        "default": "0.0",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Fast-Branch EMA Alpha",
        "description": "Dual-timescale fast-branch EMA smoothing factor per WFS1 frame (0=off)",
    },
    {
        "flag": "--petal-fast-warmup",
        "key": "petal_fast_warmup",
        "arg": "<int>",
        "type": "int",
        "default": "250",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Fast-Branch Warmup",
        "description": "Fast-branch warmup frames before jump trigger is armed",
    },
    {
        "flag": "--petal-fast-th-even",
        "key": "petal_fast_th_even",
        "arg": "<float>",
        "type": "float",
        "default": "0.85",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Fast Even Threshold",
        "description": "Fast-branch Even detection threshold in waves",
    },
    {
        "flag": "--petal-fast-th-sign",
        "key": "petal_fast_th_sign",
        "arg": "<float>",
        "type": "float",
        "default": "0.75",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Fast Sign Threshold",
        "description": "Fast-branch Odd chromatic sign confirmation threshold",
    },
    {
        "flag": "--petal-fast-th-con",
        "key": "petal_fast_th_con",
        "arg": "<float>",
        "type": "float",
        "default": "1.15",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Fast 3-Petal Contrast",
        "description": "Fast-branch 3-other-petal opposite-sign contrast threshold",
    },
    {
        "flag": "--petal-fast-dwell",
        "key": "petal_fast_dwell",
        "arg": "<int>",
        "type": "int",
        "default": "20",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Fast Dwell Frames",
        "description": "Consecutive frames required in fast-branch gate before triggering jump",
    },
    {
        "flag": "--petal-abort-win",
        "key": "petal_abort_win",
        "arg": "<int>",
        "type": "int",
        "default": "250",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Abort/Confirm Window",
        "description": "Post-jump frames before early unwrap confirmation or wrong-way -2w abort",
    },
    {
        "flag": "--petal-verify-win",
        "key": "petal_verify_win",
        "arg": "<int>",
        "type": "int",
        "default": "500",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Verify Rollback Window",
        "description": "Post-jump frames before false-alarm rollback evaluation",
    },
    {
        "flag": "--petal-base-alpha",
        "key": "petal_base_alpha",
        "arg": "<float>",
        "type": "float",
        "default": "0.0008",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Baseline EMA Alpha",
        "description": "Quiescent online baseline EMA alpha for ev_sn/ew zeroing (0=off)",
    },
    {
        "flag": "--petal-vernier",
        "key": "petal_vernier",
        "arg": "",
        "type": "bool",
        "default": "ON",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Stage-2 Vernier Branch",
        "description": "Enable Stage-2 Visible (0.75 um) DM2 Vernier coincidence branch",
    },
    {
        "flag": "--no-petal-vernier",
        "key": "no_petal_vernier",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Disable Petal Stage-2 Vernier",
        "description": "Disable Stage-2 Visible DM2 Vernier coincidence petal branch",
    },
    {
        "flag": "--petal-v2-th",
        "key": "petal_v2_th",
        "arg": "<float>",
        "type": "float",
        "default": "0.52",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Vernier DM2 Threshold",
        "description": "Stage-2 Vernier DM2 petal detection threshold in lambda_J waves",
    },
    {
        "flag": "--petal-v2-ev-th",
        "key": "petal_v2_ev_th",
        "arg": "<float>",
        "type": "float",
        "default": "0.38",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Vernier Stage-1 Even Gate",
        "description": "Stage-1 fast Even coincidence threshold for Vernier trigger",
    },
    {
        "flag": "--petal-v2-dwell",
        "key": "petal_v2_dwell",
        "arg": "<int>",
        "type": "int",
        "default": "25",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Vernier Dwell Frames",
        "description": "Consecutive coincidence frames required in Stage-2 Vernier gate",
    },
    {
        "flag": "--petal-lwe-offload",
        "key": "petal_lwe_offload",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Continuous LWE Offload",
        "description": "Enable proactive slow continuous-DM LWE offload (aol1_dmC -> dm01disp07)",
    },
    {
        "flag": "--no-petal-lwe-offload",
        "key": "no_petal_lwe_offload",
        "arg": "",
        "type": "bool",
        "default": "ON",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Disable Continuous LWE Offload",
        "description": "Disable proactive slow continuous-DM LWE offload",
    },
    {
        "flag": "--petal-off-gain",
        "key": "petal_off_gain",
        "arg": "<float>",
        "type": "float",
        "default": "0.0025",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal LWE Offload Gain",
        "description": "Slow continuous-DM LWE offload integrator gain per 1 kHz frame",
    },
    {
        "flag": "--petal-enable-at",
        "key": "petal_enable_at",
        "arg": "<phase>",
        "type": "str",
        "default": "warmup",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Enable Phase",
        "description": "When to enable petal jumps: warmup (default) or science (t_phys=0)",
    },
    {
        "flag": "--petal-test-inject",
        "key": "petal_test_inject",
        "arg": "<spec>",
        "type": "str",
        "default": "",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Test Injection",
        "description": "Optional test petal step (petal:waves@t_sec) injected directly into entrance-pupil LWE input",
    },
    {
        "flag": "--petal-engine",
        "key": "petal_engine",
        "arg": "<c|legacy>",
        "type": "choice",
        "choices": ["c", "legacy"],
        "default": "c",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Petal Unwrap Engine",
        "description": "Petal-unwrap implementation: legacy (Python+milk.calc) or c (generic pure-C pyWFSpetalcal + pyWFSpetal)",
    },
    {
        "flag": "--petal-c",
        "key": "petal_c",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Enable Pure-C Petal Engine",
        "description": "Enable the generic pure-C petal-unwrap engine (shorthand for --petal-ctrl --petal-engine c)",
    },
    {
        "flag": "--petal-use-fftres",
        "key": "petal_use_fftres",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Drive Petal from FFT Residual",
        "description": (
            "Drive Stage-1 petal-unwrap from the Stage-1 pyWFSfft monochromatic "
            "WFS residual stream (aol1_fft_res)"
        ),
    },
    {
        "flag": "--no-petal-use-fftres",
        "key": "no_petal_use_fftres",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Disable Petal FFT Residual",
        "description": (
            "Drive Stage-1 petal-unwrap from raw broadband imWFS2 instead of "
            "aol1_fft_res"
        ),
    },
    {
        "flag": "--petal-fftres-fresh",
        "key": "petal_fftres_fresh",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Fresh Forward FFT for Petal Residual",
        "description": "Recompute exact post-solve forward FFT for aol1_fft_res when driving petal-unwrap (OFF avoids extra FFTs)",
    },
    {
        "flag": "--petal-gopt1",
        "key": "petal_gopt1",
        "arg": "<float>",
        "type": "float",
        "default": "0.75",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Stage-1 Petal Optical Gain",
        "description": "Override Stage-1 petal matched-filter optical-gain scale g_opt",
    },
    {
        "flag": "--zenith-deg",
        "key": "zenith_deg",
        "arg": "<float>",
        "type": "float",
        "default": "30.0",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Target Zenith Distance",
        "description": "Target zenith distance [deg] for atmospheric dispersion and chromatic shear",
    },
    {
        "flag": "--disp-pa-deg",
        "key": "disp_pa_deg",
        "arg": "<float>",
        "type": "float",
        "default": "0.0",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Dispersion Position Angle",
        "description": "Atmospheric dispersion position angle [deg]",
    },
    {
        "flag": "--imr-mode",
        "key": "imr_mode",
        "arg": "<mode>",
        "type": "str",
        "default": "pupil_track",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Image Rotator Mode",
        "description": "Image rotator tracking mode (pupil_track or field_track)",
    },
    {
        "flag": "--parallactic-rate-dps",
        "key": "parallactic_rate_dps",
        "arg": "<float>",
        "type": "float",
        "default": "0.0",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Parallactic Rotation Rate",
        "description": "Parallactic angle rotation rate [deg/s]",
    },
    {
        "flag": "--adc-mode",
        "key": "adc_mode",
        "arg": "<mode>",
        "type": "str",
        "default": "lut",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "AO188 ADC Mode",
        "description": "AO188 ADC mode: lut (default), retracted, manual, shm, or lut_plus_shm",
    },
    {
        "flag": "--adc-preset",
        "key": "adc_preset",
        "arg": "<preset>",
        "type": "str",
        "default": "ao188",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "AO188 ADC Optical Preset",
        "description": (
            "AO188 ADC optical model preset: ao188 (default), ao188_nominal, "
            "ao188_zemax (S-LAH60/S-BAH27), or snell_doublet"
        ),
    },
    {
        "flag": "--adc-opt-band",
        "key": "adc_opt_band",
        "arg": "<band>",
        "type": "str",
        "default": "whole",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "ADC Optimization Band",
        "description": "AO188 ADC LUT optimization band: whole (default), H, J, z, K', K, or vis",
    },
    {
        "flag": "--adc-angles",
        "key": "adc_angles",
        "arg": "<a1,a2>",
        "type": "str",
        "default": "",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Manual ADC Prism Angles",
        "description": "Explicit manual AO188 ADC prism angles theta1,theta2 [deg]",
    },
    {
        "flag": "--adc-lut-err",
        "key": "adc_lut_err",
        "arg": "<sc,pa>",
        "type": "str",
        "default": "",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "ADC LUT Error Perturbation",
        "description": "Injected AO188 ADC LUT scale and PA error (scale_err,pa_err_deg)",
    },
    {
        "flag": "--adc-mech",
        "key": "adc_mech",
        "arg": "<mode>",
        "type": "str",
        "default": "ideal",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "ADC Stage Mechanics",
        "description": "AO188 ADC stage mechanics: ideal (default) or realistic (Egner Table 29)",
    },
    {
        "flag": "--chrom-turb",
        "key": "chrom_turb",
        "arg": "<0|1>",
        "type": "int",
        "default": "1",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Chromatic Turbulence Shear & Amp",
        "description": "Enable multi-wavelength chromatic atmospheric turbulence shear & Rytov amplitude (default: 1)",
    },
    {
        "flag": "--chrom-lambdas",
        "key": "chrom_lambdas",
        "arg": "<csv>",
        "type": "str",
        "default": "0.65,0.75,1.22,1.65,1.85",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Chromatic Anchor Wavelengths",
        "description": (
            "Comma-separated anchor wavelengths [um] for multi-wavelength phase + scintillation "
            "cube interpolated across all broadband sensors (default: 0.65,0.75,1.22,1.65,1.85)"
        ),
    },
    {
        "flag": "--no-chrom-turb",
        "key": "no_chrom_turb",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Disable Chromatic Turbulence",
        "description": "Disable chromatic atmospheric turbulence shear (achromatic phase screen)",
    },
    {
        "flag": "--atmturb-fresnel",
        "key": "atmturb_fresnel",
        "arg": "<0|1|2>",
        "type": "int",
        "default": "2",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Fresnel Scintillation Mode",
        "description": (
            "Diffractive Fresnel propagation in milkatmturb: 0=geometric (no scintillation), "
            "1=split-step Fresnel, 2=Fourier Rytov (default; generates multi-wavelength "
            "outarrayamp scintillation cube for all WFS/science arms and windlayers)"
        ),
    },
    {
        "flag": "--nir-ttm-mode",
        "key": "nir_ttm_mode",
        "arg": "<align|feedforward|off>",
        "type": "choice",
        "choices": ["align", "feedforward", "off"],
        "default": "align",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "NIR PyWFS Steering Mirror Mode",
        "description": (
            "AO3k NIR PyWFS steering mirror mode: align (optic+ADC feedforward + zero-turb "
            "bench nulling, default), feedforward (analytic only), or off"
        ),
    },
    {
        "flag": "--no-nir-ttm",
        "key": "no_nir_ttm",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Disable NIR PyWFS Steering Mirror",
        "description": (
            "Disable AO3k NIR PyWFS differential tip-tilt steering mirror "
            "(same as --nir-ttm-mode off)"
        ),
    },
    {
        "flag": "--vis-ttm-mode",
        "key": "vis_ttm_mode",
        "arg": "<mode>",
        "type": "str",
        "default": "closed",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Vis PyWFS TTM Mode",
        "description": (
            "SCExAO Vis PyWFS differential tip-tilt mount mode: closed (auto LLOWFS or Stage-2), "
            "stage2, ff+stage2, ff+closed, feedforward, or off"
        ),
    },
    {
        "flag": "--no-vis-ttm",
        "key": "no_vis_ttm",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Disable Vis PyWFS TTM",
        "description": "Disable SCExAO Vis PyWFS differential tip-tilt mount (same as --vis-ttm-mode off)",
    },
    {
        "flag": "--vis-ttm-gain",
        "key": "vis_ttm_gain",
        "arg": "<float>",
        "type": "float",
        "default": "auto (0.03 LLOWFS / 0.60 stage2)",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Vis PyWFS TTM Gain",
        "description": "Closed-loop offload gain for SCExAO Vis PyWFS differential tip-tilt mount",
    },
    {
        "flag": "--vis-ttm-period",
        "key": "vis_ttm_period",
        "arg": "<sec>",
        "type": "float",
        "default": "1.0",
        "group": "Loop Operation",
        "tier": "advanced",
        "label": "Vis PyWFS TTM Update Period",
        "description": "Physical-time update interval [s] for slow Stage-2 DM-to-Vis-TTM offload",
    },
    {
        "flag": "--ao188-hwp",
        "key": "ao188_hwp",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Optical Bench",
        "tier": "core",
        "label": "Insert AO188 HWP",
        "description": (
            "Insert AO188 achromatic half-wave plate (1.653mm Quartz + 1.291mm MgF2 @ f/13.6; "
            "retracted by default)"
        ),
    },
    {
        "flag": "--no-ao188-hwp",
        "key": "no_ao188_hwp",
        "arg": "",
        "type": "bool",
        "default": "ON",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "Retract AO188 HWP",
        "description": "Keep AO188 half-wave plate retracted / bypassed (default)",
    },
    {
        "flag": "--ao188-bs1",
        "key": "ao188_bs1",
        "arg": "<scexao|ircs|ltao|off>",
        "type": "choice",
        "choices": ["scexao", "ircs", "ltao", "off"],
        "default": "scexao",
        "group": "Optical Bench",
        "tier": "core",
        "label": "AO188 BS1 Beamsplitter",
        "description": (
            "Select AO188 BS1 transmissive substrate: scexao (3mm SiO2 @ 45deg, default), "
            "ircs (20.43mm CaF2 w=0.197deg), ltao (20mm SiO2 @ 45deg), or off"
        ),
    },
    {
        "flag": "--ltao-pickoff",
        "key": "ltao_pickoff",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Optical Bench",
        "tier": "core",
        "label": "Insert LTAO Pickoff & Comp",
        "description": (
            "Insert LTAO 589nm Na-laser pickoff (10.16mm SiO2) + crossed BaF2 (11mm) "
            "astigmatism compensator (retracted by default)"
        ),
    },
    {
        "flag": "--no-ltao-pickoff",
        "key": "no_ltao_pickoff",
        "arg": "",
        "type": "bool",
        "default": "ON",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "Retract LTAO Pickoff",
        "description": "Keep LTAO 589nm pickoff and BaF2 compensator retracted (default)",
    },
    {
        "flag": "--nirwfs-pickoff",
        "key": "nirwfs_pickoff",
        "arg": "<vis_hk|yjh50|yjh90|k_band|open>",
        "type": "choice",
        "choices": ["vis_hk", "yjh50", "yjh90", "k_band", "open"],
        "default": "vis_hk",
        "group": "Optical Bench",
        "tier": "core",
        "label": "NIRWFS v2 Pickoff Wheel",
        "description": (
            "Select NIRWFS v2 pickoff dichroic/beamsplitter wheel position (5mm SiO2 @ 12deg "
            "f/-13.92): vis_hk (default), yjh50, yjh90, k_band, or open"
        ),
    },
    {
        "flag": "--no-scexao-dm-win",
        "key": "no_scexao_dm_win",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "Bypass SCExAO 2kDM Window",
        "description": (
            "Bypass SCExAO 2kDM protective window (12mm SiO2 double-pass in 18mm collimated beam)"
        ),
    },
    {
        "flag": "--optic-static-wfe",
        "key": "optic_static_wfe",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Optical Bench",
        "tier": "advanced",
        "label": "Include Static Optic WFE",
        "description": (
            "Include static (reference-wavelength) + chromatic focus/astigmatism on transmissive "
            "optics (sets subtract_ref=0)"
        ),
    },
    {
        "flag": "--coro-fpm",
        "key": "coro_fpm",
        "arg": "<id>",
        "type": "choice",
        "default": "170",
        "choices": ["170", "200", "240", "290", "lyot_spot"],
        "group": "Optical Bench",
        "tier": "core",
        "label": "Coronagraph FPM",
        "description": (
            "SCExAO coronagraph focal-plane mask: 170 (default, D=170 um IP-S cone-on-pedestal), "
            "200, 240, 290 um IP-S cone masks, or legacy 3 l/D opaque lyot_spot"
        ),
    },
    {
        "flag": "--no-wind-var",
        "key": "no_wind_var",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Disable Wind Drift",
        "description": "Disable smooth wind speed & direction meandering (default: ON)",
    },
    {
        "flag": "--wind-var-scale",
        "key": "wind_var_scale",
        "arg": "<float>",
        "type": "float",
        "default": "1.0",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Wind Drift Scale",
        "description": "Amplitude multiplier for smooth wind speed & direction meandering",
    },
    {
        "flag": "--no-wind-burst",
        "key": "no_wind_burst",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Disable Wind Bursts",
        "description": "Disable stochastic atmospheric wind bursts & Cn2 surges (default: ON)",
    },
    {
        "flag": "--wind-burst-scale",
        "key": "wind_burst_scale",
        "arg": "<float>",
        "type": "float",
        "default": "1.0",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Wind Burst Scale",
        "description": "Strength multiplier for non-stationary atmospheric wind bursts",
    },
    {
        "flag": "--no-vib",
        "key": "no_vib",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Disable Vibrations",
        "description": "Disable stochastic telescope & optical-bench vibrations (default: ON)",
    },
    {
        "flag": "--vib-rms-nm",
        "key": "vib_rms_nm",
        "arg": "<float>",
        "type": "float",
        "default": "45.0",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Vibration RMS [nm]",
        "description": "Total telescope & optical-bench vibration OPD RMS [nm] (14.5..138 Hz)",
    },
    {
        "flag": "--no-petal",
        "key": "no_petal",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Disable Petaling",
        "description": "Disable thermally induced slow-varying pupil petaling / LWE (default: ON)",
    },
    {
        "flag": "--petal-rms-nm",
        "key": "petal_rms_nm",
        "arg": "<float>",
        "type": "float",
        "default": "1000.0",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Petaling RMS [nm]",
        "description": "Total thermally induced island petaling (LWE) OPD RMS [nm]",
    },
    {
        "flag": "--petal-tau-s",
        "key": "petal_tau_s",
        "arg": "<float>",
        "type": "float",
        "default": "3.0",
        "group": "Atmosphere & Timing",
        "tier": "advanced",
        "label": "Petaling Tau [s]",
        "description": "Correlation timescale [s] for slow thermal petaling evolution",
    },
    {
        "flag": "--no-perturb",
        "key": "no_perturb",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Atmosphere & Timing",
        "tier": "core",
        "label": "Disable All Perturb",
        "description": "Disable wind meandering, wind bursts, vibrations & thermal petaling",
    },
    {
        "flag": "--wfs-recon",
        "key": "wfs_recon",
        "arg": "<mvm|fft>",
        "type": "choice",
        "choices": ["mvm", "fft"],
        "default": "mvm",
        "group": "Wavefront Control",
        "tier": "core",
        "label": "PyWFS Reconstructor (Stg1+2)",
        "description": "PyWFS wavefront reconstructor for Stage 1 & 2: mvm (linear) or fft (Cal-FFT-GN)",
    },
    {
        "flag": "--wfs1-recon",
        "key": "wfs1_recon",
        "arg": "<mvm|fft>",
        "type": "choice",
        "choices": ["mvm", "fft"],
        "default": "mvm",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stage-1 PyWFS Reconstructor",
        "description": "Stage-1 NIR PyWFS reconstructor: mvm (linear) or fft (Cal-FFT-GN)",
    },
    {
        "flag": "--wfs2-recon",
        "key": "wfs2_recon",
        "arg": "<mvm|fft>",
        "type": "choice",
        "choices": ["mvm", "fft"],
        "default": "mvm",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stage-2 PyWFS Reconstructor",
        "description": "Stage-2 Vis PyWFS reconstructor: mvm (linear) or fft (Cal-FFT-GN)",
    },
    {
        "flag": "--fft-threads",
        "key": "fft_threads",
        "arg": "<int>",
        "type": "int",
        "default": "6",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier AVX-512 Threads",
        "description": "AVX-512 worker threads per cacao-fpsexec-pywfsfft stage",
    },
    {
        "flag": "--fft-hotstart",
        "key": "fft_hotstart",
        "arg": "<0|1|2|3>",
        "type": "int",
        "default": "2",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Hot-Start Mode",
        "description": "Cal-FFT-GN warm-start: 0=Cold TURBO (2x2 coarse->fine), 1=PSOL DM RTI, 2=EOF-guided RTI, 3=temporal RTI",
    },
    {
        "flag": "--fft-reg-mode",
        "key": "fft_reg_mode",
        "arg": "<0|1>",
        "type": "int",
        "default": "0",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Regularizer Mode",
        "description": "Cal-FFT-GN regularizer: 0=legacy pixel Laplacian, 1=null-space projected R_null (zero in-band bias)",
    },
    {
        "flag": "--fft-lam-null",
        "key": "fft_lam_null",
        "arg": "<float>",
        "type": "float",
        "default": "0.35",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Null-Space Reg Weight",
        "description": "Null-space Laplacian regularization weight lam_null when --fft-reg-mode 1",
    },
    {
        "flag": "--fft-faint-max",
        "key": "fft_faint_max",
        "arg": "<float>",
        "type": "float",
        "default": "0.0",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Faint-Star Safety Floor",
        "description": "Optional faint-star modal noise safety floor [rad RMS] activating R_mod (0=off)",
    },
    {
        "flag": "--fft-ws-jacobi",
        "key": "fft_ws_jacobi",
        "arg": "<int>",
        "type": "int",
        "default": "2",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Warm-Start Jacobi Steps",
        "description": "Branch-safe intra-quadrant Jacobi smoothing passes on warm-start phi_init",
    },
    {
        "flag": "--fft-ws-ema",
        "key": "fft_ws_ema",
        "arg": "<float>",
        "type": "float",
        "default": "0.0",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Warm-Start EMA Blend",
        "description": "Optional faint-star warm-start EMA blend weight on phi_init (0=off)",
    },
    {
        "flag": "--fft-no-flux-cons",
        "key": "fft_no_flux_cons",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Disable Fourier Flux Conservation",
        "description": "Disable flux-conserving Fisher normalization in Cal-FFT-GN (legacy non-conserving weights)",
    },
    {
        "flag": "--fft-solve-amp",
        "key": "fft_solve_amp",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Joint Amplitude Solve",
        "description": "Jointly solve pupil log-amplitude scintillation chi alongside phase in Cal-FFT-GN",
    },
    {
        "flag": "--fft-lap1",
        "key": "fft_lap1",
        "arg": "<float>",
        "type": "float",
        "default": "0.50",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stage-1 Fourier Laplacian Reg",
        "description": "Stage-1 spider-bridged symmetric 2D Laplacian regularization weight",
    },
    {
        "flag": "--fft-lap2",
        "key": "fft_lap2",
        "arg": "<float>",
        "type": "float",
        "default": "0.50",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stage-2 Fourier Laplacian Reg",
        "description": "Stage-2 spider-bridged symmetric 2D Laplacian regularization weight",
    },
    {
        "flag": "--fft-l2",
        "key": "fft_l2",
        "arg": "<float>",
        "type": "float",
        "default": "0.01",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier L2 Phase Reg",
        "description": "Weak L2 pupil-phase damping weight in Cal-FFT-GN",
    },
    {
        "flag": "--fft-ngn-rti",
        "key": "fft_ngn_rti",
        "arg": "<int>",
        "type": "int",
        "default": "1",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier RTI GN Iters",
        "description": "Fine-grid Gauss-Newton iterations per hot-start RTI frame",
    },
    {
        "flag": "--fft-ncg-rti",
        "key": "fft_ncg_rti",
        "arg": "<int>",
        "type": "int",
        "default": "2",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier RTI CG Iters",
        "description": "Inner preconditioned CG iterations per RTI Gauss-Newton step",
    },
    {
        "flag": "--fft-gamma",
        "key": "fft_gamma",
        "arg": "<float>",
        "type": "float",
        "default": "0.98",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Hot-Start Decay",
        "description": "Temporal phase persistence factor gamma on phi_prev in RTI mode",
    },
    {
        "flag": "--fft-eof-beta",
        "key": "fft_eof_beta",
        "arg": "<float>",
        "type": "float",
        "default": "1.00",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier EOF Step Weight",
        "description": "EOF prediction feed-forward step weight in hotstart_mode=2",
    },
    {
        "flag": "--fft-chi2-thr",
        "key": "fft_chi2_thr",
        "arg": "<float>",
        "type": "float",
        "default": "3.0",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Chi2 Rescue Thr",
        "description": "4x4-binned active reduced-chi2 threshold triggering Cold TURBO rescue",
    },
    {
        "flag": "--fft-alpha-ema",
        "key": "fft_alpha_ema",
        "arg": "<float>",
        "type": "float",
        "default": "0.04",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Halo Alpha EMA",
        "description": "Causal EMA smoothing rate for incoherent super-Nyquist halo alpha (0.04=smooth, 1.0=instant)",
    },
    {
        "flag": "--fft-pub-phi",
        "key": "fft_pub_phi",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Publish Fourier 2D Phase",
        "description": "Publish reconstructed 2D pupil phase streams (aolN_fft_phi) to SHM",
    },
    {
        "flag": "--fft-pub-res",
        "key": "fft_pub_res",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Publish Fourier 2D Residual",
        "description": "Publish 2D signed normalized monochromatic WFS residual stream (aolN_fft_res) to SHM",
    },
    {
        "flag": "--fft-res-fresh-fwd",
        "key": "fft_res_fresh_fwd",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fresh Forward FFT for Residual",
        "description": "Recompute exact post-solve forward FFT when publishing aolN_fft_res (default OFF for zero extra FFTs)",
    },
    {
        "flag": "--fft-dict",
        "key": "fft_dict",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Warm-Start Dictionary",
        "description": "Enable in-process clustered shock/petal warm-start dictionary on both FFT PyWFS stages",
    },
    {
        "flag": "--fft1-dict",
        "key": "fft1_dict",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stage-1 Fourier Dictionary",
        "description": "Enable in-process clustered warm-start dictionary on Stage 1 only",
    },
    {
        "flag": "--fft2-dict",
        "key": "fft2_dict",
        "arg": "",
        "type": "bool",
        "default": "OFF",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stage-2 Fourier Dictionary",
        "description": "Enable in-process clustered warm-start dictionary on Stage 2 only",
    },
    {
        "flag": "--fft-dict-cache",
        "key": "fft_dict_cache",
        "arg": "<dir>",
        "type": "str",
        "default": "",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Dictionary Cache Dir",
        "description": "Shared cache directory for prebuilt Stage-1/Stage-2 warm-start dictionaries",
    },
    {
        "flag": "--fft-dict-k",
        "key": "fft_dict_k",
        "arg": "<int>",
        "type": "int",
        "default": "5",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Fourier Dictionary k-NN",
        "description": "Nearest-neighbor anchor count k for Fourier warm-start dictionary lookups",
    },
    {
        "flag": "--fft-dict-ngnc",
        "key": "fft_dict_ngnc",
        "arg": "<int>",
        "type": "int",
        "default": "1",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Dict Coarse GN Iters",
        "description": "Warm-multigrid coarse Gauss-Newton iterations after a dictionary warm-start hit",
    },
    {
        "flag": "--fft-dict-ngnf",
        "key": "fft_dict_ngnf",
        "arg": "<int>",
        "type": "int",
        "default": "1",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Dict Fine GN Iters",
        "description": "Warm-multigrid fine Gauss-Newton iterations after a dictionary warm-start hit",
    },
    {
        "flag": "--fft-dict-max-dist",
        "key": "fft_dict_max_dist",
        "arg": "<float>",
        "type": "float",
        "default": "0.0",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Dict Max PCA Distance",
        "description": "Optional maximum PCA L2 distance for accepting a warm-start dictionary hit (0 = disabled)",
    },
    {
        "flag": "--fft-dict-npetals",
        "key": "fft_dict_npetals",
        "arg": "<int>",
        "type": "int",
        "default": "6000",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Dict Petal Training Frames",
        "description": "Synthetic petal-jump training frames used when building a Fourier warm-start dictionary",
    },
    {
        "flag": "--fft2-dict-npetals",
        "key": "fft2_dict_npetals",
        "arg": "<int>",
        "type": "int",
        "default": "",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Stg2 Dict Petal Frames",
        "description": "Override Stage-2 synthetic petal training frames (e.g. 0 for a gust-only visible dictionary)",
    },
    {
        "flag": "--fft-dict-ngusts",
        "key": "fft_dict_ngusts",
        "arg": "<int>",
        "type": "int",
        "default": "2000",
        "group": "Wavefront Control",
        "tier": "advanced",
        "label": "Dict Gust Training Frames",
        "description": "Synthetic strong-gust training frames used when building a Fourier warm-start dictionary",
    },
    {
        "flag": "-h, --help",
        "key": "help",
        "arg": "",
        "type": "bool",
        "default": "",
        "group": "General",
        "tier": "advanced",
        "label": "Help",
        "description": "Print runner CLI usage message and exit",
        "customizer_omit": True,
    },
]

CACAOLOOP_ENV_VARS: list[dict[str, str]] = [
    {"name": "CACAO_LOOPNAME", "default": "ao3k / scexao / llowfs", "group": "Loop Identity",
     "description": "CACAO loop name prefix for stage 1 / 2 / 3"},
    {"name": "CACAO_LOOPNUMBER", "default": "1 / 2 / 3", "group": "Loop Identity",
     "description": "Numeric CACAO loop index N (prefixes streams as aolN_*)"},
    {"name": "CACAO_DMINDEX", "default": "01 / 02 / 02", "group": "Hardware Geometry",
     "description": "Two-digit DM combiner index (dm01disp / dm02disp)"},
    {"name": "CACAO_DMX", "default": "64 / 50 / 50", "group": "Hardware Geometry",
     "description": "Deformable mirror actuator grid width X"},
    {"name": "CACAO_DMY", "default": "64 / 50 / 50", "group": "Hardware Geometry",
     "description": "Deformable mirror actuator grid height Y"},
    {"name": "CACAO_PUP_DIAM_ACT", "default": "60.0 / 46.0 / 46.0", "group": "Hardware Geometry",
     "description": "Illuminated telescope pupil diameter across DM actuators"},
    {"name": "CACAO_WFSSTREAM", "default": "csim_wfs_nir/vis/lowfs", "group": "Hardware Geometry",
     "description": "Input WFS camera SHM stream linked into aolN_wfsim"},
    {"name": "CACAO_WFSX", "default": "160 / 120 / 64", "group": "Hardware Geometry",
     "description": "Wavefront sensor camera frame width X [pixels]"},
    {"name": "CACAO_WFSY", "default": "160 / 120 / 64", "group": "Hardware Geometry",
     "description": "Wavefront sensor camera frame height Y [pixels]"},
    {"name": "CACAO_LOOPROOTDIR", "default": "${PWD}/${LOOPNAME}-rootdir", "group": "Runtime & GPU",
     "description": "Working root directory for loop configs, matrices, and FPS state"},
    {"name": "CACAO_GPUINDEX", "default": "0", "group": "Runtime & GPU",
     "description": "CUDA GPU device index for compstrCM SVD and default MVM device"},
    {"name": "CACAO_MVM_GPUINDEX", "default": "-1 (Stg1/2), 99 (Stg3)", "group": "Runtime & GPU",
     "description": "Override MVMextract GPUindex (<0 CUDA Graph, 0..N cuBLAS, 99 CPU BLAS)"},
    {"name": "CACAO_CUDA_MPS", "default": "1", "group": "Runtime & GPU",
     "description": "Enable per-sandbox NVIDIA CUDA MPS daemon in scripts/shm-sandbox.sh (0 disables MPS)"},
    {"name": "CACAO_WFSFRATE", "default": "100", "group": "Timing & Latency",
     "description": "Expected WFS wall-clock frame rate [Hz] for calibration pacing"},
    {"name": "CACAO_LATENCYHARDWFR", "default": "1.5", "group": "Timing & Latency",
     "description": "Measured hardware loop latency [WFS frames]"},
    {"name": "CACAO_LATENCYSOFTWFR", "default": "1.65", "group": "Timing & Latency",
     "description": "Effective software + hardware loop latency [WFS frames]"},
    {"name": "CACAO_PSOL_WFSFACT", "default": "1.0", "group": "Timing & Latency",
     "description": "Pseudo open-loop (PSOL) WFS residual scaling factor"},
    {"name": "CACAO_WFSZPO_GAIN", "default": "1.0", "group": "Timing & Latency",
     "description": "Optical-gain scaling factor applied to WFS zero-point offset (wfszpo)"},
    {"name": "CACAO_ZPO_TT_SCALE", "default": "1.0", "group": "Timing & Latency",
     "description": "Tip/Tilt-only relative optical-gain scale applied inside Stage-2 zrespM ZPO matrix"},
    {"name": "CACAO_TBUFF_SIZE", "default": "256", "group": "Timing & Latency",
     "description": "Modal telemetry ring-buffer depth [frames]"},
    {"name": "CACAO_PF_MODE", "default": "ar", "group": "Predictive Control",
     "description": "Predictive filter mode: 'ar' (diagonal AR) or 'eof' (block cross-mode EOF)"},
    {"name": "CACAO_PF_ORDER", "default": "8", "group": "Predictive Control",
     "description": "Predictive filter temporal tap lookback order P"},
    {"name": "CACAO_PF_DIAGORDER", "default": "16", "group": "Predictive Control",
     "description": "Bootstrap diagonal AR tap order used during Block-EOF warmup"},
    {"name": "CACAO_PF_BLOCKSIZE", "default": "128", "group": "Predictive Control",
     "description": "Block-EOF coupled modal block size B"},
    {"name": "CACAO_PF_NBTRAIN", "default": "2048", "group": "Predictive Control",
     "description": "Rolling PSOL training window size [frames] for mkARPF / mkEOFPF"},
    {"name": "CACAO_PF_MINSAMPLES", "default": "256", "group": "Predictive Control",
     "description": "Minimum PSOL samples required before activating full AR/EOF filter"},
    {"name": "CACAO_PF_DIAGMINSAMPLES", "default": "256", "group": "Predictive Control",
     "description": "Minimum PSOL samples before activating Block-EOF diagonal AR bootstrap"},
    {"name": "CACAO_PF_UPDATEPERIOD", "default": "4 (Stg1/3), 8 (Stg2)",
     "group": "Predictive Control", "description": "Filter re-solve cadence [WFS frames]"},
    {"name": "CACAO_PF_REG", "default": "0.005", "group": "Predictive Control",
     "description": "Regularization damping parameter lambda for PF solver"},
    {"name": "CACAO_PF_MAXNORM2", "default": "(unset)", "group": "Predictive Control",
     "description": "Optional per-row ||F_m||_2^2 filter norm ceiling"},
    {"name": "CACAO_PF_MAXDCGAIN", "default": "(unset)", "group": "Predictive Control",
     "description": "Optional mkEOFPF self-DC gain ceiling override"},
    {"name": "CACAO_PF_NTHREADS", "default": "4", "group": "Predictive Control",
     "description": "OpenMP thread count for real-time applyARPF / applyEOFPF execution"},
    {"name": "CACAO_PF_MKTHREADS", "default": "8", "group": "Predictive Control",
     "description": "OpenMP thread count for background mkARPF / mkEOFPF solver"},
    {"name": "CACAO_PF_MIX", "default": "0.90 (Stg1/2), 0.50 (Stg3)", "group": "Predictive Control",
     "description": "Predictive control mix weight [0..1] blending PF output with integrator"},
    {"name": "CACAO_PF_MIX_TT", "default": "(unset)", "group": "Predictive Control",
     "description": "Optional leading low-order (0..lo-1) predictive mix weight override [0..1]"},
    {"name": "CACAO_PF_LO_NMODE", "default": "2", "group": "Predictive Control",
     "description": "Leading modes receiving CACAO_PF_MIX_TT / CACAO_LOOPMULT_TT overrides"},
    {"name": "CACAO_PF_MGAIN_EXP", "default": "0.50", "group": "Predictive Control",
     "description": "Exponent rolling off PF mix across modes via mgainfact^exp"},
    {"name": "CACAO_PF_BLEND_MODE", "default": "convex", "group": "Predictive Control",
     "description": "mfilt PF blend mode: convex (0, legacy) or parallel (1, residual-integrator)"},
    {"name": "CACAO_MODALOPT_ENABLE", "default": "0", "group": "Predictive Control",
     "description": "Enable online coordinated cacao-fpsexec-modalopt unit (0/1)"},
    {"name": "CACAO_MODALOPT_ALPHA_MIN", "default": "0.85", "group": "Predictive Control",
     "description": "Minimum per-mode leak multiplier alpha in modalopt"},
    {"name": "CACAO_MODALOPT_ALPHA_MAX", "default": "0.9995", "group": "Predictive Control",
     "description": "Maximum per-mode leak multiplier alpha in modalopt"},
    {"name": "CACAO_MODALOPT_ALPHA_MAX_HI", "default": "0.0", "group": "Predictive Control",
     "description": "High-order (m>=100) leak multiplier ceiling alpha_max_hi in modalopt (0.0=disabled)"},
    {"name": "CACAO_MODALOPT_DC_UNCORR_MAX", "default": "0.0", "group": "Predictive Control",
     "description": "Max asymptotic DC uncorrected fraction enforced by modalopt (0.0=disabled)"},
    {"name": "CACAO_MODALOPT_G_MIN", "default": "0.005", "group": "Predictive Control",
     "description": "Minimum raw modal gain floor in modalopt"},
    {"name": "CACAO_MODALOPT_G_MAX", "default": "0.80", "group": "Predictive Control",
     "description": "Maximum raw modal gain clamp in modalopt"},
    {"name": "CACAO_MODALOPT_LAM_DM", "default": "0.004", "group": "Predictive Control",
     "description": "DM-effort regularization weight lam_dm in modalopt"},
    {"name": "CACAO_MODALOPT_LAM_SLEW", "default": "0.0", "group": "Predictive Control",
     "description": "DM frame-to-frame slew / preshaper regularizer lam_slew in modalopt"},
    {"name": "CACAO_MODALOPT_PF_MIX_MAX", "default": "0.98", "group": "Predictive Control",
     "description": "Maximum per-mode predictive mix mu in coordinated modalopt"},
    {"name": "CACAO_MODALOPT_PF_PRIOR_W", "default": "0.0", "group": "Predictive Control",
     "description": "Optional faint-mode eofPFmat->IIR transfer prior weight (0=off)"},
    {"name": "CACAO_MODALOPT_APPLY_PFMIX", "default": "1", "group": "Predictive Control",
     "description": "Allow modalopt to write live aol<N>_mPFmixfact (0/1)"},
    {"name": "CACAO_MODALOPT_TAU_FAST", "default": "3.0", "group": "Predictive Control",
     "description": "High-SNR adaptive memory timescale [s] in modalopt"},
    {"name": "CACAO_MODALOPT_TAU_FAINT", "default": "15.0", "group": "Predictive Control",
     "description": "Faint low-SNR adaptive memory timescale [s] in modalopt"},
    {"name": "CACAO_MODALOPT_FRATE_HZ", "default": "(PF_FRATE_HZ)", "group": "Predictive Control",
     "description": "Loop frame rate [Hz] passed to modalopt"},
    {"name": "CACAO_MODALOPT_RV_GDC_SCALE", "default": "60.0", "group": "Predictive Control",
     "description": "Realized-variance DC gain scaling constant rv_gdc_scale passed to modalopt"},
    {"name": "CACAO_PF_DIFF_BASIS", "default": "0", "group": "Predictive Control",
     "description": "Use unified temporal-difference basis block-EOF solver across all modes in mkEOFPF (0/1)"},
    {"name": "CACAO_PF_DIFF_NMODE", "default": "0", "group": "Predictive Control",
     "description": "Leading modes solved in temporal-difference EOF space (0=off)"},
    {"name": "CACAO_PF_DIFF_ORDER", "default": "0", "group": "Predictive Control",
     "description": "Difference-space EOF lookback tap order (0=diagorder, 2..64)"},
    {"name": "CACAO_PF_DIFF_REG", "default": "0.05", "group": "Predictive Control",
     "description": "Difference-space EOF relative regularization damping"},
    {"name": "CACAO_PF_DIFF_MAXNORM2", "default": "4.0", "group": "Predictive Control",
     "description": "Difference-space EOF position-equivalent ||W_m||_2^2 cap"},
    {"name": "CACAO_PF_DIFF_MAXDCGAIN", "default": "0.9995", "group": "Predictive Control",
     "description": "Difference-space EOF exact self-DC gain (0.9..0.99995)"},
    {"name": "CACAO_PF_MAXWAITUS", "default": "3000", "group": "Predictive Control",
     "description": "Maximum wait timeout [us] for applyPF synchronization with mfilt"},
    {"name": "CACAO_DYNPSOL_KERNEL", "default": "(unset)", "group": "Loop Control",
     "description": "Dynamic PSOL impulse kernel FITS path (H_mimo / H_diag) for modalfilter"},
    {"name": "CACAO_PF_ZOH_RIDGE", "default": "(unset)", "group": "Predictive Control",
     "description": "mkEOFPF ZOH-centered ridge regularization toggle (ON/OFF)"},
    {"name": "CACAO_PF_GRAM_HALFLIFE", "default": "0", "group": "Predictive Control",
     "description": "Extended-memory chunk-Gram exponential half-life [frames] (0=sliding)"},
    {"name": "CACAO_PF_DM_KERNEL", "default": "(unset)", "group": "Predictive Control",
     "description": "Pass-2 Filtered-X EOF DM impulse kernel FITS (H_diag / H_mimo)"},
    {"name": "CACAO_PF_WL_LAYERS", "default": "(unset)", "group": "Predictive Control",
     "description": "Live mlt-windlayers layer SHM stream consumed by mkEOFPF physics Gram"},
    {"name": "CACAO_PF_DMMODES", "default": "(unset)", "group": "Predictive Control",
     "description": "DM modal basis cube FITS for mkEOFPF Fourier-space physics Gram"},
    {"name": "CACAO_PF_PUP_DIAM", "default": "7.95", "group": "Predictive Control",
     "description": "Telescope pupil diameter [m] used by mkEOFPF windlayers physics Gram"},
    {"name": "CACAO_PF_DM_DX", "default": "0.0", "group": "Predictive Control",
     "description": "DM actuator pitch [m] override for mkEOFPF physics Gram (0=auto)"},
    {"name": "CACAO_PF_FRATE_HZ", "default": "1000.0", "group": "Predictive Control",
     "description": "Physical loop frame rate [Hz] for mkEOFPF wind-phase propagation"},
    {"name": "CACAO_PF_N_PRIOR", "default": "1024.0", "group": "Predictive Control",
     "description": "Equivalent sample weight N_prior for windlayers physics-Gram prior"},
    {"name": "CACAO_PF_WL_SWITCH_DECAY", "default": "0.20", "group": "Predictive Control",
     "description": "Empirical Gram decay multiplier upon windlayers switch trigger"},
    {"name": "CACAO_PF_REGIME_KMAX", "default": "0", "group": "Predictive Control",
     "description": "Regime-weighted Gram library max anchor count K (0=off, <=16)"},
    {"name": "CACAO_PF_REGIME_KAPPA", "default": "0.10", "group": "Predictive Control",
     "description": "Regime-weighted Gram similarity blending floor kappa"},
    {"name": "CACAO_PF_REGIME_BW", "default": "3.0", "group": "Predictive Control",
     "description": "Regime-weighted Gram Gaussian kernel bandwidth"},
    {"name": "CACAO_PF_REGIME_RLIM", "default": "4.0", "group": "Predictive Control",
     "description": "Regime-weighted Gram leader-clustering new-anchor radius threshold"},
    {"name": "CACAO_PF_REGIME_ACT_SCALE", "default": "0", "group": "Predictive Control",
     "description": "Scale mkEOFPF regime wind descriptor by actuator-crossing shift v*tau_lat/d_act (0/1)"},
    {"name": "CACAO_PF_REGIME_MERGE", "default": "0", "group": "Predictive Control",
     "description": "Enable closed-form Gram merge and bootstrap orphan eviction in mkEOFPF regime library (0/1)"},
    {"name": "CACAO_PF_REGIME_METRIC_ADAPT", "default": "0", "group": "Predictive Control",
     "description": "Enable online NNLS regime distance-metric refinement in mkEOFPF (0/1)"},
    {"name": "CACAO_PF_REGIME_BW_ADAPT", "default": "0", "group": "Predictive Control",
     "description": "Enable 4-bandwidth causal OOS ladder for mkEOFPF regime kernel blending (0/1)"},
    {"name": "CACAO_PF_REGIME_MERGE_THRESH", "default": "1.25", "group": "Predictive Control",
     "description": "Gram merge ratio threshold in mkEOFPF regime library (<thresh triggers merge)"},
    {"name": "CACAO_PF_REGIME_MERGE_TAU", "default": "2.5", "group": "Predictive Control",
     "description": "Minimum anchor age / dwell hysteresis [s] before regime Gram merge or eviction"},
    {"name": "CACAO_PF_MR_ENABLE", "default": "OFF", "group": "Predictive Control",
     "description": "Enable multi-rate zero-DC temporal-difference velocity output in mkEOFPF/applyEOFPF"},
    {"name": "CACAO_PF_MR_SUBSTEPS", "default": "1", "group": "Predictive Control",
     "description": "Multi-rate DM command sub-steps K_sub per WFS exposure frame"},
    {"name": "CACAO_PF_MR_VELGAIN", "default": "1.0", "group": "Predictive Control",
     "description": "Multi-rate centered linear-ramp velocity gain multiplier"},
    {"name": "CACAO_PF_MR_VEL_REG_MULT", "default": "3.5", "group": "Predictive Control",
     "description": "Multi-rate velocity ridge regularization multiplier on top of pf_reg"},
    {"name": "CACAO_PF_MR_PACER_OUT", "default": "OFF", "group": "Loop Control",
     "description": "Route modalfilter output via aolN_modevalDM_traj to mvalpacer (suppresses dual-writer race)"},
    {"name": "CACAO_WFS_DARK_ADU", "default": "0.0", "group": "Timing & Latency",
     "description": "Uniform WFS detector dark/bias pedestal [ADU] subtracted prior to normalization"},
    {"name": "CACAO_WFS_DARKSUB", "default": "OFF", "group": "Timing & Latency",
     "description": "Enable dark/bias pedestal subtraction in acquWFS (ON/OFF)"},
    {"name": "CACAO_WFS_NORMFLOOR", "default": "1.0", "group": "Timing & Latency",
     "description": "Minimum flux denominator floor in acquWFS intensity normalization (0.001 for faint stars)"},
    {"name": "CACAO_SELFLEARN_ENABLE", "default": "0", "group": "Predictive Control",
     "description": "Cascade cacaopc-selflearn (Global + Clustered libgric RLS) downstream of applyEOFPF (0/1)"},
    {"name": "CACAO_SELFLEARN_MODES", "default": "128", "group": "Predictive Control",
     "description": "Maximum modal dimension tweaked by cacaopc-selflearn"},
    {"name": "CACAO_SELFLEARN_KMAX", "default": "16", "group": "Predictive Control",
     "description": "Maximum libgric cluster anchors maintained by cacaopc-selflearn"},
    {"name": "CACAO_SELFLEARN_KEYMODE", "default": "0", "group": "Predictive Control",
     "description": "GRIC state key mode (0=TT2_E2, 1=E1, 2=WFS_LO4, 3=TT2_DM2_E2, 4=REGIME)"},
    {"name": "CACAO_SELFLEARN_QSHARED", "default": "2", "group": "Predictive Control",
     "description": "Shared low-order cross-mode feature count in cacaopc-selflearn (0..8)"},
    {"name": "CACAO_SELFLEARN_RLIM", "default": "2.0", "group": "Predictive Control",
     "description": "GRIC cluster spawn radius in standardized key space"},
    {"name": "CACAO_SELFLEARN_MAX_WFS_GAIN", "default": "0.40", "group": "Predictive Control",
     "description": "Physical stability cap on learned WFS optical-gain weight"},
    {"name": "CACAO_SELFLEARN_LAM0", "default": "20.0", "group": "Predictive Control",
     "description": "Level-0 global online RLS ridge regularization in cacaopc-selflearn"},
    {"name": "CACAO_SELFLEARN_LAM1", "default": "200.0", "group": "Predictive Control",
     "description": "Level-1 per-cluster RLS shrinkage ridge in cacaopc-selflearn"},
    {"name": "CACAO_SELFLEARN_MAX_TWEAK", "default": "0.25", "group": "Predictive Control",
     "description": "Hard per-mode absolute tweak clamp [modal units] in cacaopc-selflearn"},
    {"name": "CACAO_SELFLEARN_NWARMUP", "default": "40", "group": "Predictive Control",
     "description": "Per-cluster shrinkage warmup frame count in cacaopc-selflearn"},
    {"name": "CACAO_SELFLEARN_KEYWARMUP", "default": "200", "group": "Predictive Control",
     "description": "Key standardization warmup frame count in cacaopc-selflearn"},
    {"name": "CACAO_SELFLEARN_NL_MODE", "default": "0", "group": "Predictive Control",
     "description": "Nonlinear PyWFS basis (0=linear, 1=+odd sat/OG/TT, 2=+shared WFS xtalk)"},
    {"name": "CACAO_SELFLEARN_BW_ADAPT", "default": "0", "group": "Predictive Control",
     "description": "Enable 4-bandwidth causal OOS kernel-width ladder in cacaopc-selflearn (0/1)"},
    {"name": "CACAO_SELFLEARN_MERGE_ON", "default": "0", "group": "Predictive Control",
     "description": "Enable closed-form Gram merge of redundant GRIC clusters in cacaopc-selflearn (0/1)"},
    {"name": "CACAO_SELFLEARN_METRIC_ADAPT", "default": "0", "group": "Predictive Control",
     "description": "Enable online NNLS key-space metric refinement in cacaopc-selflearn (0/1)"},
    {"name": "CACAO_WFS_RECON", "default": "mvm", "group": "Loop Control",
     "description": "Stage PyWFS reconstructor: mvm (linear) or fft (cacao-fpsexec-pywfsfft)"},
    {"name": "CACAO_FFT_BENCH", "default": "", "group": "Loop Control",
     "description": "Active .bench path used by pyrwfs.fftcal (cacao-fpsexec-pywfsfftcal)"},
    {"name": "CACAO_FFT_PUP", "default": "", "group": "Loop Control",
     "description": "Entrance pupil FITS path used by pyrwfs.fftcal (cacao-fpsexec-pywfsfftcal)"},
    {"name": "CACAO_FFT_NTHREADS", "default": "6", "group": "Loop Control",
     "description": "AVX-512 worker threads for cacao-fpsexec-pywfsfft"},
    {"name": "CACAO_FFT_BASE_CPU", "default": "-1", "group": "Loop Control",
     "description": "Base CPU core for same-CCD pinning (-1=auto per stage, -2=off)"},
    {"name": "CACAO_FFT_OSAMP", "default": "0", "group": "Loop Control",
     "description": "Cal-FFT-GN optical oversampling (0=auto 2x if n_cam<=128 else 1x, 1, 2)"},
    {"name": "CACAO_FFT_HOTSTART", "default": "2", "group": "Loop Control",
     "description": "Cal-FFT-GN hot-start mode (0=cold TURBO, 1=PSOL DM RTI, 2=EOF-guided RTI, 3=temporal RTI)"},
    {"name": "CACAO_FFT_REG_MODE", "default": "0", "group": "Loop Control",
     "description": "Cal-FFT-GN regularizer mode (0=legacy pixel Laplacian, 1=null-space R_null)"},
    {"name": "CACAO_FFT_LAM_NULL", "default": "0.35", "group": "Loop Control",
     "description": "Null-space Laplacian regularization weight lam_null (reg_mode=1)"},
    {"name": "CACAO_FFT_FAINT_NOISE_MAX", "default": "0.0", "group": "Loop Control",
     "description": "Optional faint-star modal safety floor [rad RMS] activating R_mod (0=off)"},
    {"name": "CACAO_FFT_WS_JACOBI", "default": "2", "group": "Loop Control",
     "description": "Branch-safe intra-quadrant Jacobi smoothing passes on warm-start phi_init"},
    {"name": "CACAO_FFT_WS_EMA", "default": "0.0", "group": "Loop Control",
     "description": "Optional faint-star warm-start EMA blend weight on phi_init (0=off)"},
    {"name": "CACAO_FFT_FLUX_CONSERVE", "default": "1", "group": "Loop Control",
     "description": "Enable flux-conserving Fisher weighting inside Cal-FFT-GN (1=ON, 0=OFF)"},
    {"name": "CACAO_FFT_SOLVE_AMP", "default": "0", "group": "Loop Control",
     "description": "Jointly solve pupil log-amplitude scintillation chi alongside phase (0/1)"},
    {"name": "CACAO_FFT_NGN_C", "default": "3", "group": "Loop Control",
     "description": "Coarse 2x2 Gauss-Newton iterations in Cold TURBO"},
    {"name": "CACAO_FFT_NCG_C", "default": "3", "group": "Loop Control",
     "description": "Coarse 2x2 inner CG iterations in Cold TURBO"},
    {"name": "CACAO_FFT_NGN_FC", "default": "2", "group": "Loop Control",
     "description": "Fine-grid Gauss-Newton iterations in Cold TURBO"},
    {"name": "CACAO_FFT_NCG_FC", "default": "3", "group": "Loop Control",
     "description": "Fine-grid inner CG iterations in Cold TURBO"},
    {"name": "CACAO_FFT_NGN_RTI", "default": "1", "group": "Loop Control",
     "description": "Fine-grid Gauss-Newton iterations in hot-start RTI"},
    {"name": "CACAO_FFT_NCG_RTI", "default": "2", "group": "Loop Control",
     "description": "Fine-grid inner CG iterations in hot-start RTI"},
    {"name": "CACAO_FFT_NMODE_HOT", "default": "512", "group": "Loop Control",
     "description": "Leading modes used for DM/EOF hot-start phase synthesis"},
    {"name": "CACAO_FFT_LAM_LAP", "default": "0.50", "group": "Loop Control",
     "description": "Spider-bridged symmetric 2D Laplacian regularization weight"},
    {"name": "CACAO_FFT_LAM_L2", "default": "0.01", "group": "Loop Control",
     "description": "Weak L2 pupil-phase damping weight in Cal-FFT-GN"},
    {"name": "CACAO_FFT_RON_E", "default": "0.50", "group": "Loop Control",
     "description": "WFS detector readout noise [e- RMS] for Poisson-RON Fisher weighting"},
    {"name": "CACAO_FFT_GAMMA", "default": "0.98", "group": "Loop Control",
     "description": "Temporal decay factor gamma applied to phi_prev in RTI"},
    {"name": "CACAO_FFT_EOF_BETA", "default": "1.00", "group": "Loop Control",
     "description": "EOF prediction feed-forward step weight in hotstart_mode=2"},
    {"name": "CACAO_FFT_CHI2_THR", "default": "3.0", "group": "Loop Control",
     "description": "4x4-binned active reduced-chi2 threshold triggering Cold TURBO rescue"},
    {"name": "CACAO_FFT_ALPHA_EMA", "default": "0.04", "group": "Loop Control",
     "description": "Causal EMA smoothing rate for incoherent super-Nyquist halo alpha"},
    {"name": "CACAO_FFT_PUB_PHI", "default": "0", "group": "Loop Control",
     "description": "Publish 2D reconstructed pupil phase stream aolN_fft_phi (0/1)"},
    {"name": "CACAO_FFT_PUB_RES", "default": "0", "group": "Loop Control",
     "description": "Publish 2D signed normalized monochromatic WFS residual stream aolN_fft_res (0/1)"},
    {"name": "CACAO_FFT_RES_FRESH_FWD", "default": "0", "group": "Loop Control",
     "description": "Recompute exact post-solve forward FFT when publishing aolN_fft_res (0/1)"},
    {"name": "CACAO_FFT_DICT", "default": "0", "group": "Loop Control",
     "description": "Enable clustered warm-start shock/petal dictionary in pyWFSfft (0/1)"},
    {"name": "CACAO_FFT_DICT_DIR", "default": "(unset)", "group": "Loop Control",
     "description": "Directory holding prebuilt warm-start dictionary artifacts for pyWFSfft"},
    {"name": "CACAO_FFT_DICT_K", "default": "5", "group": "Loop Control",
     "description": "Nearest-neighbor count k for pyWFSfft warm-start dictionary lookups"},
    {"name": "CACAO_FFT_DICT_NGN_C", "default": "1", "group": "Loop Control",
     "description": "Coarse-grid Gauss-Newton iterations after a pyWFSfft dictionary warm-start hit"},
    {"name": "CACAO_FFT_DICT_NGN_F", "default": "1", "group": "Loop Control",
     "description": "Fine-grid Gauss-Newton iterations after a pyWFSfft dictionary warm-start hit"},
    {"name": "CACAO_FFT_DICT_MAX_DIST", "default": "0.0", "group": "Loop Control",
     "description": "Max PCA L2 distance to accept a warm-start dictionary hit (0=off)"},
    {"name": "CACAO_FFT_DICT_NPETALS", "default": "6000", "group": "Loop Control",
     "description": "Synthetic petal-jump training frames when calibrating a pyWFSfft dictionary"},
    {"name": "CACAO_FFT_DICT_NGUSTS", "default": "2000", "group": "Loop Control",
     "description": "Synthetic strong-gust training frames when calibrating a pyWFSfft dictionary"},
    {"name": "CACAO_CM_BASIS", "default": "auto", "group": "Calibration",
     "description": "Outer control mode basis: auto, wfs-orth (SVD), dm-kl (von Karman KL), or dm-fourier (DM Laplacian)"},
    {"name": "CACAO_CM_L0_DIAM", "default": "3.14465", "group": "Calibration",
     "description": "von Karman outer-scale ratio L0/D for Track-B dm-kl basis in mkdmmodes"},
    {"name": "CACAO_CM_NBMODE", "default": "0", "group": "Calibration",
     "description": "Track-B DM control mode count override in mkdmmodes (0=auto via CACAO_CM_MODE_FRAC)"},
    {"name": "CACAO_CM_MODE_FRAC", "default": "0.88", "group": "Calibration",
     "description": "Controlled active DM actuator fraction for Track-B modal truncation in mkdmmodes"},
    {"name": "CACAO_CM_LAP_SIGMA", "default": "0.75", "group": "Calibration",
     "description": "Gaussian Laplacian kernel width [actuator pitch] for dm-fourier basis in mkdmmodes"},
    {"name": "CACAO_CMODES_ENABLE", "default": "0", "group": "Predictive Control",
     "description": "Enable decoupled inner CMODES rotation + selective AR(P) vibration notch unit cmodes-<N> (0/1)"},
    {"name": "CACAO_CMODES_ROT_INT", "default": "0", "group": "Predictive Control",
     "description": "Enable rotated-basis integrator update inside CMODES (0/1)"},
    {"name": "CACAO_CMODES_NOTCH", "default": "1", "group": "Predictive Control",
     "description": "Enable selective inner AR(P) vibration notch inside CMODES (0/1)"},
    {"name": "CACAO_CMODES_NBMODE", "default": "128", "group": "Predictive Control",
     "description": "Inner CMODES rotated subspace size M_rot (max 256)"},
    {"name": "CACAO_CMODES_NBNOTCH", "default": "16", "group": "Predictive Control",
     "description": "Maximum rotated CMODES channels eligible for AR(P) vibration notch"},
    {"name": "CACAO_CMODES_ORDER", "default": "48", "group": "Predictive Control",
     "description": "Inner CMODES AR(P) vibration notch tap depth P (1..128)"},
    {"name": "CACAO_CMODES_MAX_NOTCH", "default": "0.15", "group": "Predictive Control",
     "description": "Per-mode CMODES AR(P) notch delta command clamp [um DM]"},
    {"name": "CACAO_CMODES_CL_HP_HZ", "default": "25.0", "group": "Predictive Control",
     "description": "Closed-loop high-pass cutoff [Hz] for CMODES CL-PCA vibration extraction (0=full-band)"},
    {"name": "CACAO_CMODES_VIB_SNR_DB", "default": "6.0", "group": "Predictive Control",
     "description": "Narrowband spectral-line prominence threshold [dB] for CMODES notch gating"},
    {"name": "CACAO_CMODES_OOS_MIN", "default": "0.03", "group": "Predictive Control",
     "description": "Minimum Fold-2 out-of-sample fractional MSE reduction to engage CMODES notch"},
    {"name": "CACAO_CMODES_AR_REG", "default": "0.02", "group": "Predictive Control",
     "description": "Relative trace ridge regularization for CMODES AR(P) vibration notch solve"},
    {"name": "CACAO_CMODES_WHITEN", "default": "1", "group": "Predictive Control",
     "description": "Enable bounded noise whitening in CMODES inner basis Q (0=pure orthogonal Q, 1=whitened)"},
    {"name": "CACAO_CMODES_PSOL_PCA", "default": "1", "group": "Predictive Control",
     "description": "Enable shrunk PSOL-PCA complement in CMODES (0=rotate CL-PCA vibration modes only)"},
    {"name": "CACAO_CMODES_WIN_FRAMES", "default": "4096", "group": "Predictive Control",
     "description": "Sliding modal telemetry window length [frames] for CMODES basis/notch solve"},
    {"name": "CACAO_CMODES_MIN_FRAMES", "default": "1024", "group": "Predictive Control",
     "description": "Minimum modal telemetry frames before first CMODES basis/notch solve"},
    {"name": "CACAO_CMODES_SWAP_THRESH", "default": "0.08", "group": "Predictive Control",
     "description": "Minimum subspace alignment / OOS improvement threshold to swap CMODES basis"},
    {"name": "CACAO_CMODES_MIN_SWAP_SEC", "default": "4.0", "group": "Predictive Control",
     "description": "Minimum dwell time [s] between consecutive CMODES basis swaps"},
    {"name": "CACAO_LOOPGAIN", "default": "0.35 / 0.35 / 0.20", "group": "Loop Control",
     "description": "Closed-loop modal integrator gain (stage 1 / 2 / 3)"},
    {"name": "CACAO_LOOPMULT", "default": "0.98 / 0.98 / 0.99", "group": "Loop Control",
     "description": "Closed-loop leaky integrator multiplier (stage 1 / 2 / 3)"},
    {"name": "CACAO_LOOPMULT_TT", "default": "(unset)", "group": "Loop Control",
     "description": "Optional Tip/Tilt (m=0,1) leaky integrator multiplier override"},
    {"name": "CACAO_MMULT_FLOOR", "default": "(unset)", "group": "Loop Control",
     "description": "Optional highest-mode leak multiplier floor for high-order rim stabilization"},
    {"name": "CACAO_MMULT_ALPHA", "default": "1.0", "group": "Loop Control",
     "description": "Power-law exponent shaping per-mode leak multiplier rolloff"},
    {"name": "CACAO_DMMASK_RMAX", "default": "(unset)", "group": "Calibration",
     "description": "Optional active DM mask outer radius [act] to slave unilluminated rim actuators"},
    {"name": "CACAO_DMMASK_RMIN", "default": "(unset)", "group": "Calibration",
     "description": "Optional active DM mask inner CO radius [act] to slave central-obstruction rim actuators"},
    {"name": "CACAO_DMMASK_COBS_SLAVE", "default": "1", "group": "Calibration",
     "description": "Enable harmonic central-obstruction and outer-rim DM actuator slaving (1=ON, 0=legacy maskextrapolate)"},
    {"name": "CACAO_DMMASK_SPIDER_THR", "default": "0.0", "group": "Calibration",
     "description": "Optional radial dmmap/p75(r) threshold for harmonic spider-actuator slaving (0=off)"},
    {"name": "CACAO_DMMASK_NULL_PETALS", "default": "0", "group": "Calibration",
     "description": "Project out pupil island-piston (petal) subspace from DM control modes in mkdmmodes (0/1)"},
    {"name": "CACAO_DMMASK_PIN_PETALS", "default": "0", "group": "Calibration",
     "description": "Pin canonical TT-orthogonal BFS island-piston modes right after Tip/Tilt in mkdmmodes (0/1)"},
    {"name": "CACAO_WFSMASK_DILATE", "default": "2 / 2 / 0", "group": "Calibration",
     "description": "PyWFS mask CO-cavity dilation radius [pix] (stage 1 / 2 / 3; 0=off)"},
    {"name": "CACAO_LOOPLIMIT", "default": "1.0 (Stg1/3), 0.35 (Stg2)", "group": "Loop Control",
     "description": "Global modal stroke limit [um] on modalfilter .looplimit"},
    {"name": "CACAO_LOOPLIMIT_TT", "default": "2.5 (Stg1), unset (Stg2/3)", "group": "Loop Control",
     "description": "Tip/Tilt (m=0,1) modal stroke limit [um] override on mlimitfact"},
    {"name": "CACAO_DMCLIP_ENABLE", "default": "1 (DM-owning stages)", "group": "Loop Control",
     "description": "Enable sparse actuator-stroke anti-windup and clipped-DM PSOL in modalfilter (0/1)"},
    {"name": "CACAO_DMCLIP_MAXSTROKE", "default": "16.0 (Stg1), 0.80 (Stg2)", "group": "Loop Control",
     "description": "DM actuator stroke rail [um] monitored by modalfilter .comp.dmclip anti-windup"},
    {"name": "CACAO_DMCLIP_GAIN", "default": "0.38", "group": "Loop Control",
     "description": "Anti-windup back-calculation gain projecting clipped DM excess onto modal commands"},
    {"name": "CACAO_DMCLIP_PSOL_GAIN", "default": "1.0", "group": "Loop Control",
     "description": "Scale on realized-OPD deficit correction applied to PSOL DM history buffer"},
    {"name": "CACAO_DMCLIP_START", "default": "5 (Stg1), 0 (Stg2)", "group": "Loop Control",
     "description": "First mode index receiving dmclip anti-windup (protects TT and pinned petals on Stg1)"},
    {"name": "CACAO_DMCLIP_ACTSTREAM", "default": "(unset)", "group": "Loop Control",
     "description": "Optional realized-OPD SHM stream (dm01actual) fed to modalfilter dmclip"},
    {"name": "CACAO_DMCLIP_DEFSTREAM", "default": "(unset)", "group": "Loop Control",
     "description": "Optional atomic OPD deficit SHM stream (dm01deficit) for modalfilter"},
    {"name": "CACAO_PF_LEAK", "default": "1.0 (Stg1), 0.0 (Stg2/3)", "group": "Predictive Control",
     "description": "Scale on (1 - mmult) applied to predictive-filter command cmd_pf (0=off, 1=match integrator)"},
    {"name": "CACAO_PF_LEAK_START", "default": "64", "group": "Predictive Control",
     "description": "First mode index where modalfilter .PF.leak applies (protects low orders)"},
    {"name": "CACAO_PF_ZOH_DECAY", "default": "0.60", "group": "Predictive Control",
     "description": "Zero-order-hold decay rate for stale applyPF predictions in modalfilter"},
    {"name": "CACAO_PF_TRANS", "default": "0", "group": "Predictive Control",
     "description": "Enable block-free [Self, Dx, Dy] translation-basis EOF in mkEOFPF/applyEOFPF (0/1)"},
    {"name": "CACAO_PF_TRANS_K", "default": "64", "group": "Predictive Control",
     "description": "Sparse top-K nonzeros per row for translation-basis (Dx, Dy) spatial derivative operators"},
    {"name": "CACAO_PF_TRANS_NLO", "default": "16", "group": "Predictive Control",
     "description": "Optional coupled low-order core size in translation-basis EOF mode (0..32)"},
    {"name": "CACAO_PF_TRANS_LO_PERP", "default": "15.0", "group": "Predictive Control",
     "description": "Anisotropic damping multiplier on non-translational low-order cross-modes"},
    {"name": "CACAO_PF_UP_BW_HZ", "default": "0.0", "group": "Predictive Control",
     "description": "Upstream Stage-1 closed-loop 0 dB bandwidth [Hz] for Stage-2 residual-PSD prior (0=off)"},
    {"name": "CACAO_PF_UP_LAT_MS", "default": "2.5", "group": "Predictive Control",
     "description": "Upstream Stage-1 loop latency [ms] for Stage-2 residual-PSD prior"},
    {"name": "CACAO_PF_UP_BW_STREAM", "default": "(unset)", "group": "Predictive Control",
     "description": "Optional live upstream modalopt bandwidth SHM stream (e.g. aol1_mopt_bw) for Stage-2 prior"},
    {"name": "CACAO_DM1_OPD_PRESHAPED", "default": "0", "group": "Loop Control",
     "description": "Flag indicating Stage-1 DM preshaper absorbs static OPD-to-force (0/1)"},
    {"name": "CACAO_DM1_CLIP_DIFF_MAX", "default": "0.55", "group": "Loop Control",
     "description": "Max inter-actuator step [um] inside dm01diffmask in dmpreshaper"},
    {"name": "CACAO_DM1_CLIP_DIFF_GAP", "default": "2.50", "group": "Loop Control",
     "description": "Max inter-actuator step [um] across spider/rim gaps in dmpreshaper"},
    {"name": "CACAO_DM1_CLIP_SLEW_MAX", "default": "0.16", "group": "Loop Control",
     "description": "Max per-tick actuator OPD step [um] before S_STAT+C_dyn in dmpreshaper"},
    {"name": "CACAO_DM1_TRIG_SYNC", "default": "ON", "group": "Loop Control",
     "description": "Latch dm01disp strictly on 2 kHz trigstream edges in dmpreshaper (ON/OFF)"},
    {"name": "CACAO_SVDLIM", "default": "0.004 / 0.004 / 0.02", "group": "Calibration",
     "description": "SVD singular-value cutoff threshold for control matrix inversion"},
    {"name": "CACAO_CPAMAX", "default": "30 / 23 / 4", "group": "Calibration",
     "description": "Maximum controlled spatial frequency [cycles/aperture] for KL/Zernike basis"},
    {"name": "CACAO_RCPAMAX", "default": "30.5 / 23.5 / 4.5", "group": "Calibration",
     "description": "Radial spatial frequency ceiling [cycles/aperture] for modal basis"},
    {"name": "CACAO_DELTACPA", "default": "1.0", "group": "Calibration",
     "description": "Spatial frequency bin step [cycles/aperture] for modal basis"},
    {"name": "CACAO_MGAIN_ALPHA", "default": "0.8 (Stg1/2), 0.4 (Stg3)", "group": "Loop Control",
     "description": "Power-law exponent shaping per-mode gain rolloff"},
    {"name": "CACAO_MGAIN_FLOOR", "default": "0.10 (Stg1/2), 0.40 (Stg3)", "group": "Loop Control",
     "description": "Minimum modal gain factor at the highest controlled mode"},
    {"name": "CACAO_MGAIN_TT", "default": "1.0", "group": "Loop Control",
     "description": "Modal gain scaling factor for tip/tilt modes 0 and 1"},
    {"name": "CACAO_MLAT_NBITER", "default": "30", "group": "Calibration",
     "description": "Number of poke-sequence iterations for mlat hardware latency measurement"},
    {"name": "CACAO_MLAT_CPA", "default": "4.0 (Stg1/2), 1.0 (Stg3)", "group": "Calibration",
     "description": "Spatial frequency [cpa] of Fourier poke pattern used by mlat"},
    {"name": "CACAO_NMODES_DIRECT", "default": "14", "group": "Calibration",
     "description": "Direct Zernike mode count used by Stage-3 LLOWFS modal calibration"},
    {"name": "CACAO_WFSMASK_RAD", "default": "20.0", "group": "Calibration",
     "description": "WFS active pupil mask radius [pixels] for Stage-3 LLOWFS"},
    {"name": "CACAO_SELFRM_ZSIZE", "default": "26", "group": "Calibration",
     "description": "Allocated selfRM temporal depth [frames] per mode (extends >=20 frames post-poke in closed loop)"},
    {"name": "CACAO_POKEAMPL", "default": "0.015 / 0.010 / 0.015", "group": "Calibration",
     "description": "DM poke amplitude [um RMS] during response-matrix acquisition"},
    {"name": "CACAO_FAST_CALIB", "default": "0", "group": "Calibration",
     "description": "Enable unthrottled lockstep step-and-shoot RM via csim_htsim (0/1)"},
    {"name": "CACAO_CALIB_TRIG", "default": "dm<DM>disp", "group": "Calibration",
     "description": "DM SHM stream triggering lockstep csim_htsim.calib_fast steps (e.g., dm01shaped with DM pre-shaper)"},
    {"name": "CACAO_CALIB_THREADS", "default": "16", "group": "Calibration",
     "description": "OpenMP/BLAS worker threads used during RM/CM/selfRM calibration"},
    {"name": "CACAO_HTSIM_UNIT", "default": "csim_htsim", "group": "Runtime & GPU",
     "description": "Fused cacaosim htsim FPS unit name targeted by fast calibration"},
]


def _find_cacaosim_schema_path() -> Path | None:
    """Locate compiled cacaosim options_schema.json across install and build trees."""
    candidates: list[Path] = []
    milk_root = os.environ.get("MILK_INSTALL_ROOT") or os.environ.get("MILK_ROOT")
    if milk_root:
        candidates.append(Path(milk_root) / "share" / "cacaosim" / "options_schema.json")
    src_parent = _REPO_ROOT.parent
    for inst in sorted((src_parent / "milk" / "_install").glob("milk-*"), reverse=True):
        candidates.append(inst / "share" / "cacaosim" / "options_schema.json")
    candidates.append(
        src_parent / "milk" / "_install" / "share" / "cacaosim" / "options_schema.json"
    )
    csim_dir = Path(os.environ.get("CACAOSIM_SRC_DIR", str(src_parent / "cacaosim")))
    candidates.append(csim_dir / "_build" / "options_schema.json")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_cacaosim_schema() -> dict[str, object]:
    """Load cacaosim's compiled options_schema.json (or invoke cacaosim-bench-view)."""
    path = _find_cacaosim_schema_path()
    if path is not None:
        loaded = load_json_safe(path)
        if loaded and isinstance(loaded.get("bench_options"), list):
            return loaded
    try:
        proc = subprocess.run(
            ["cacaosim-bench-view", "--list-options", "--format", "json"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, dict):
                return parsed
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        pass
    return {
        "schema_version": 1,
        "source": "cacaosim",
        "bench_options": [],
        "fps_units": [],
        "cli_options": [],
    }


def _clean_c_string_literal(raw: str) -> str:
    """Concatenate adjacent C string literals into a single clean string."""
    parts = re.findall(r'"((?:[^"\\]|\\.)*)"', raw)
    return "".join(parts).replace('\\"', '"').replace("\\n", " ").strip()


def _clean_c_default_val(raw: str, fptype_raw: str = "") -> str:
    """Normalize a C static initializer literal for table display."""
    s = raw.strip()
    if s.startswith('"') and s.endswith('"'):
        return s[1:-1]
    if fptype_raw == "FPTYPE_ONOFF":
        if s in ("0", "0u", "0U", "false"):
            return "OFF"
        if s in ("1", "1u", "1U", "true"):
            return "ON"
    if re.fullmatch(r"-?[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?[fF]", s):
        s = s[:-1]
    if re.fullmatch(r"-?[0-9]+[uUlL]+", s):
        s = re.sub(r"[uUlL]+$", "", s)
    if s.endswith(".0") and len(s) > 2:
        return s
    return s


def _parse_atmturb_fps_c(path: Path) -> dict[str, object] | None:
    """Parse one AtmosphericTurbulence/*_FPS.c file into a structured FPS unit dict."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    defaults: dict[str, str] = {}
    for m in _C_DEFAULT_RE.finditer(text):
        defaults[m.group(1)] = _clean_c_default_val(m.group(2))

    # Strip line-continuation backslashes inside macro blocks before matching X(...)
    unwrapped = text.replace("\\\n", "\n")

    meta: dict[str, str] = {}
    for m in _RUNNABLE_FIELD_RE.finditer(unwrapped):
        meta[m.group(1)] = _clean_c_string_literal(m.group(2))
    exp_m = _EXPORT_FPSEXEC_RE.search(unwrapped)
    binary = f"{exp_m.group(1)}-fpsexec-{exp_m.group(2)}" if exp_m else ""
    cmdkey = meta.get("cmdkey") or path.stem.replace("atmturb_", "").replace("_FPS", "")
    fps_name = meta.get("fps_name") or f"atmturb_{cmdkey}"
    desc = meta.get("description") or f"milkatmturb {cmdkey} compute unit"

    params: list[dict[str, object]] = []
    for m in _X_MACRO_CALL_RE.finditer(unwrapped):
        kw = m.group(1).strip()
        var_name = m.group(2).strip()
        fptype_raw = m.group(3).strip()
        is_primary = m.group(4).strip() == "1"
        flags_raw = m.group(5).strip()
        pdesc = _clean_c_string_literal(m.group(6))

        writerun = "FPFLAG_WRITERUN" in flags_raw
        is_output = "FPFLAG_DEFAULT_OUTPUT" in flags_raw or "FPFLAG_STATUS" in flags_raw
        access = "output" if is_output else ("live" if writerun else "init")
        params.append(
            {
                "keyword": kw,
                "type": _FPTYPE_MAP.get(fptype_raw, fptype_raw.lower()),
                "default": defaults.get(var_name, ""),
                "access": access,
                "writerun": writerun,
                "primary": is_primary,
                "trigger": "FPFLAG_STREAM_RUN_REQUIRED" in flags_raw,
                "description": pdesc,
                "anchor": make_fps_opt_anchor("milkatmturb", cmdkey, kw),
            }
        )

    return {
        "package": "milkatmturb",
        "unit": cmdkey,
        "cmdkey": cmdkey,
        "fps_name": fps_name,
        "binary": binary or f"milk-fpsexec-atmturb-{cmdkey}",
        "description": desc,
        "anchor": make_fps_unit_anchor("milkatmturb", cmdkey),
        "params": params,
    }


_CACAO_FPS_FILES: tuple[tuple[str, str], ...] = (
    ("AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_mkARPF.c", "mkARPF"),
    ("AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_applyARPF.c", "applyARPF"),
    ("AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_mkEOFPF.c", "mkEOFPF"),
    ("AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_applyEOFPF.c", "applyEOFPF"),
    ("AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_selflearn.c", "selflearn"),
    ("AOloopControl/modalfilter.c", "modalfilter"),
    ("AOloopControl/modalwhite.c", "modalwhite"),
    ("AOloopControl/modalbudget/modalbudget.c", "modalbudget"),
    ("AOloopControl/modalopt.c", "modalopt"),
    ("AOloopControl/modalog.c", "modalog"),
    ("AOloopControl_DM/AOloopControl_DM_preshaper.c", "dmpreshaper"),
    ("AOloopControl_DM/AOloopControl_DM_mvalpacer.c", "mvalpacer"),
    ("AOloopControl_DM/AOloopControl_DM_comb.c", "dmcomb"),
    ("AOloopControl_IOtools/acquireWFSim.c", "acquireWFS"),
    ("computeCalib/mkdmmodes.c", "mkdmmodes"),
    ("pyramidWFStools/pyWFSfft.c", "pyWFSfft"),
    ("pyramidWFStools/pyWFSfftcal.c", "pyWFSfftcal"),
    ("pyramidWFStools/pyWFStlm.c", "pyWFStlm"),
    ("DMpsfCalib/dmpsfacq.c", "dmpsfacq"),
    ("DMpsfCalib/dmpsfcal.c", "dmpsfcal"),
    ("DMpsfCalib/dmpsfstrobharm.c", "dmpsfstrobharm"),
    ("DMpsfCalib/dmpsfvibfit.c", "dmpsfvibfit"),
)
# Backwards-compatible alias
_CACAO_PREDICTIVE_FPS_FILES = _CACAO_FPS_FILES

_MLTOOLS_FPS_FILES: tuple[tuple[str, str], ...] = (
    ("mltools/windlayers_unit.c", "windlayers"),
    ("mltools/cmodes_unit.c", "cmodes"),
    ("mltools/pf_validity_unit.c", "pfvalid"),
    ("mltools/sysid_unit.c", "sysid"),
    ("mltools/ao_opt_unit.c", "aoopt"),
    ("mltools/psf_recon_unit.c", "psfrecon"),
)


def _parse_cacao_fps_c(
    path: Path,
    unit_fallback: str,
    *,
    package: str = "cacao",
) -> dict[str, object] | None:
    """Parse one MILK_RUNNABLE C source file (cacao or milk-mltools) into an FPS unit dict."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    raw_defaults: dict[str, str] = {}
    for m in _C_STATIC_VAR_DEFAULT_RE.finditer(text):
        raw_defaults[m.group(1)] = m.group(2).strip()

    unwrapped = text.replace("\\\n", "\n")

    meta: dict[str, str] = {}
    for m in _RUNNABLE_FIELD_RE.finditer(unwrapped):
        meta[m.group(1)] = _clean_c_string_literal(m.group(2))
    exp_m = _EXPORT_FPSEXEC_RE.search(unwrapped)
    binary = f"{exp_m.group(1)}-fpsexec-{exp_m.group(2)}" if exp_m else ""
    cmdkey = meta.get("cmdkey") or unit_fallback
    fps_name = meta.get("fps_name") or unit_fallback
    desc = meta.get("description") or f"{package} {cmdkey} compute unit"

    params: list[dict[str, object]] = []
    seen_kw: set[str] = set()
    for m in _X_MACRO_ANY_CALL_RE.finditer(unwrapped):
        kw = m.group(1).strip()
        if kw in seen_kw:
            continue
        seen_kw.add(kw)
        var_name = m.group(2).strip().split("[", 1)[0]
        fptype_raw = m.group(3).strip()
        is_primary = m.group(4).strip() == "1"
        flags_raw = m.group(5).strip()
        pdesc = _clean_c_string_literal(m.group(6))

        writerun = "FPFLAG_WRITERUN" in flags_raw
        is_output = "FPFLAG_DEFAULT_OUTPUT" in flags_raw or "FPFLAG_STATUS" in flags_raw
        access = "output" if is_output else ("live" if writerun else "init")
        raw_def = raw_defaults.get(var_name, "")
        params.append(
            {
                "keyword": kw,
                "type": _FPTYPE_MAP.get(fptype_raw, fptype_raw.lower()),
                "default": _clean_c_default_val(raw_def, fptype_raw) if raw_def else "",
                "access": access,
                "writerun": writerun,
                "primary": is_primary,
                "trigger": "FPFLAG_STREAM_RUN_REQUIRED" in flags_raw
                or "FPFLAG_DEFAULT_TRIGGER_STREAM" in flags_raw,
                "description": pdesc,
                "anchor": make_fps_opt_anchor(package, cmdkey, kw),
            }
        )

    if not params:
        return None
    bin_default = f"milk-fpsexec-mlt-{cmdkey}" if package == "milk-mltools" else f"cacao-fpsexec-{cmdkey}"
    return {
        "package": package,
        "unit": cmdkey,
        "cmdkey": cmdkey,
        "fps_name": fps_name,
        "binary": binary or bin_default,
        "description": desc,
        "anchor": make_fps_unit_anchor(package, cmdkey),
        "params": params,
    }


def extract_cacao_fps_units() -> list[dict[str, object]]:
    """Extract active CACAO loop, predictive, DM, calibration, and DMpsfCalib FPS units."""
    src_parent = _REPO_ROOT.parent
    cacao_root = Path(os.environ.get("CACAO_SRC_DIR", str(src_parent / "cacao")))
    units: list[dict[str, object]] = []
    if cacao_root.is_dir():
        for rel_path, unit_fb in _CACAO_FPS_FILES:
            cpath = cacao_root / rel_path
            if cpath.is_file():
                parsed = _parse_cacao_fps_c(cpath, unit_fb, package="cacao")
                if parsed is not None:
                    units.append(parsed)
    return units


def extract_cacao_predictive_fps_units() -> list[dict[str, object]]:
    """Backwards-compatible alias for extract_cacao_fps_units()."""
    return extract_cacao_fps_units()


def extract_mltools_fps_units() -> list[dict[str, object]]:
    """Extract core milk-mltools FPS units from C sources."""
    src_parent = _REPO_ROOT.parent
    mltools_root = Path(os.environ.get("MLTOOLS_SRC_DIR", str(src_parent / "milk-mltools")))
    units: list[dict[str, object]] = []
    if mltools_root.is_dir():
        for rel_path, unit_fb in _MLTOOLS_FPS_FILES:
            cpath = mltools_root / rel_path
            if cpath.is_file():
                parsed = _parse_cacao_fps_c(cpath, unit_fb, package="milk-mltools")
                if parsed is not None:
                    units.append(parsed)
    return units


def extract_atmturb_fps_units() -> list[dict[str, object]]:
    """Extract all 5 milkatmturb FPS units from AtmosphericTurbulenceSimul sources."""
    src_parent = _REPO_ROOT.parent
    atmturb_root = Path(
        os.environ.get("ATMTURB_SRC_DIR", str(src_parent / "AtmosphericTurbulenceSimul"))
    )
    fps_dir = atmturb_root / "src" / "AtmosphericTurbulence"
    units: list[dict[str, object]] = []
    if fps_dir.is_dir():
        for cpath in sorted(fps_dir.glob("atmturb_*_FPS.c")):
            parsed = _parse_atmturb_fps_c(cpath)
            if parsed is not None:
                units.append(parsed)
    return units


def _values_equal(val: str, default_str: str, opt_type: str) -> bool:
    """Compare a .bench value against a schema default with numeric/bool tolerance."""
    v = val.strip()
    d = default_str.strip()
    if not d or d == "(required)" or d.startswith("<"):
        return True
    if "(" in d:
        d = d.split("(", 1)[0].strip()
    if opt_type == "bool":
        v_b = v.lower() in ("1", "true", "on", "yes")
        d_b = d.lower() in ("1", "true", "on", "yes")
        return v_b == d_b
    try:
        return abs(float(v) - float(d)) <= 1e-6 * max(1.0, abs(float(d)))
    except ValueError:
        return v.lower() == d.lower()


def is_nondefault_bench_value(val: str, opt_meta: dict[str, object] | None) -> bool:
    """Return True when a .bench key value intentionally differs from its schema default."""
    if not opt_meta:
        return False
    d = str(opt_meta.get("default") or "").strip()
    if not d or d == "(required)" or d.startswith("<"):
        return False
    return not _values_equal(val, d, str(opt_meta.get("type") or ""))


def build_bench_opt_lookup(
    catalog: dict[str, object],
) -> dict[tuple[str, str], dict[str, object]]:
    """Build (section_category, key_or_alias) -> option metadata lookup map."""
    lookup: dict[tuple[str, str], dict[str, object]] = {}
    bench_opts = catalog.get("bench_options")
    if not isinstance(bench_opts, list):
        return lookup
    for opt in bench_opts:
        if not isinstance(opt, dict):
            continue
        sec = str(opt.get("section") or "")
        key = str(opt.get("key") or "")
        if "anchor" not in opt:
            opt = dict(opt)
            opt["anchor"] = make_bench_opt_anchor(sec, key)
        applies = [a.strip() for a in str(opt.get("applies_to") or sec).split(",") if a.strip()]
        keys = [key] + [a.strip() for a in str(opt.get("aliases") or "").split(",") if a.strip()]
        for cat in applies:
            for k in keys:
                if k:
                    lookup[(cat, k)] = opt
    return lookup


def _scan_used_in(
    public_dir: Path,
    bench_opts: list[dict[str, object]],
    runner_opts: list[dict[str, object]],
) -> None:
    """Populate `used_in` cross-references from staged simulations under public_dir."""
    if not public_dir.is_dir():
        return
    bench_lookup = build_bench_opt_lookup({"bench_options": bench_opts})
    runner_by_key = {str(o["key"]): o for o in runner_opts}
    runner_by_flag = {str(o["flag"]): o for o in runner_opts}

    for meta_path in sorted(public_dir.glob("*/report_meta.json")):
        meta = load_json_safe(meta_path)
        if not meta or meta.get("report_type") != "simulation":
            continue
        slug = str(meta.get("slug") or meta_path.parent.name)
        sim_dir = meta_path.parent

        bpath = find_bench_path(sim_dir)
        if bpath is not None:
            seen_opts: set[int] = set()
            for sec in parse_bench_file(bpath):
                cat = str(sec.get("category") or "")
                params = sec.get("params")
                if not isinstance(params, dict):
                    continue
                for k, v in params.items():
                    opt = bench_lookup.get((cat, str(k)))
                    if opt is None or id(opt) in seen_opts:
                        continue
                    seen_opts.add(id(opt))
                    used = opt.setdefault("used_in", [])
                    if isinstance(used, list):
                        used.append({"slug": slug, "value": str(v)})

        ropts_path = sim_dir / "run_options.json"
        ropts = load_json_safe(ropts_path) if ropts_path.is_file() else {}
        ropts_map = ropts.get("options") if isinstance(ropts.get("options"), dict) else {}
        seen_runner: set[str] = set()
        alias_map = {
            "cmodes_enable": "cmodes",
            "run_modalwhite": "modalwhite",
            "selfrm_onsky_iter": "selfrm_iter",
            "selfrm_onsky_zsize": "selfrm_zsize",
            "selfrm_onsky_nbsettle": "selfrm_nbsettle",
        }
        if isinstance(ropts_map, dict) and ropts_map:
            for k, v in ropts_map.items():
                if v is None or v == "":
                    continue
                rk = alias_map.get(str(k), str(k))
                opt = runner_by_key.get(rk)
                if opt is None:
                    continue
                seen_runner.add(rk)
                used = opt.setdefault("used_in", [])
                if isinstance(used, list):
                    used.append({"slug": slug, "value": str(v)})

        repro = meta.get("reproducibility")
        cmd = str(repro.get("run_command", "")) if isinstance(repro, dict) else ""
        if cmd:
            tokens = cmd.split()
            for flag, opt in runner_by_flag.items():
                if flag.startswith("-h"):
                    continue
                okey = str(opt["key"])
                if okey in seen_runner:
                    continue
                if opt.get("type") == "bool":
                    if flag in tokens:
                        used = opt.setdefault("used_in", [])
                        if isinstance(used, list):
                            used.append({"slug": slug, "value": "ON"})
                else:
                    val = _parse_cmd_flag(cmd, flag)
                    if val is not None:
                        used = opt.setdefault("used_in", [])
                        if isinstance(used, list):
                            used.append({"slug": slug, "value": str(val)})


def build_options_catalog(public_dir: Path | None = None) -> dict[str, object]:
    """Assemble the full multi-layer options catalog across cacaosim, milkatmturb, and runners."""
    raw_csim = load_cacaosim_schema()

    bench_opts: list[dict[str, object]] = []
    for raw_opt in raw_csim.get("bench_options") or []:
        if not isinstance(raw_opt, dict):
            continue
        opt = dict(raw_opt)
        sec = str(opt.get("section") or "")
        key = str(opt.get("key") or "")
        opt["anchor"] = make_bench_opt_anchor(sec, key)
        opt["used_in"] = []
        bench_opts.append(opt)

    fps_units: list[dict[str, object]] = []
    for raw_u in raw_csim.get("fps_units") or []:
        if not isinstance(raw_u, dict):
            continue
        u = dict(raw_u)
        pkg = str(u.get("package") or "cacaosim")
        uname = str(u.get("unit") or u.get("cmdkey") or "")
        u["package"] = pkg
        u["anchor"] = make_fps_unit_anchor(pkg, uname)
        params_out: list[dict[str, object]] = []
        for raw_p in u.get("params") or []:
            if not isinstance(raw_p, dict):
                continue
            p = dict(raw_p)
            p["anchor"] = make_fps_opt_anchor(pkg, uname, str(p.get("keyword") or ""))
            params_out.append(p)
        u["params"] = params_out
        fps_units.append(u)

    fps_units.extend(extract_atmturb_fps_units())
    fps_units.extend(extract_cacao_fps_units())
    fps_units.extend(extract_mltools_fps_units())

    cacaosim_cli: list[dict[str, object]] = []
    for raw_c in raw_csim.get("cli_options") or []:
        if not isinstance(raw_c, dict):
            continue
        c = dict(raw_c)
        c["anchor"] = make_cli_opt_anchor(str(c.get("tool") or ""), str(c.get("flag") or ""))
        c["used_in"] = []
        cacaosim_cli.append(c)

    runner_cli: list[dict[str, object]] = []
    for raw_r in RUNNER_CLI_OPTIONS:
        r = dict(raw_r)
        r["tool"] = "run-ao3k-scexao.sh"
        r["anchor"] = make_runner_opt_anchor(str(r["flag"]))
        r["used_in"] = []
        runner_cli.append(r)

    env_vars: list[dict[str, object]] = []
    for raw_e in CACAOLOOP_ENV_VARS:
        e = dict(raw_e)
        e["tool"] = "cacaoloop-ao3k-scexao.milk"
        e["flag"] = e["name"]
        e["arg"] = ""
        e["anchor"] = make_cli_opt_anchor("cacaoloop-env", str(e["name"]))
        env_vars.append(e)

    if public_dir is not None:
        _scan_used_in(public_dir, bench_opts, runner_cli)

    return {
        "bench_options": bench_opts,
        "fps_units": fps_units,
        "cacaosim_cli": cacaosim_cli,
        "runner_cli": runner_cli,
        "env_vars": env_vars,
        "counts": {
            "bench_options": len(bench_opts),
            "fps_units": len(fps_units),
            "fps_params": sum(len(u.get("params") or []) for u in fps_units),
            "cacaosim_units": sum(1 for u in fps_units if u.get("package") == "cacaosim"),
            "atmturb_units": sum(1 for u in fps_units if u.get("package") == "milkatmturb"),
            "cacao_units": sum(1 for u in fps_units if u.get("package") == "cacao"),
            "mltools_units": sum(1 for u in fps_units if u.get("package") == "milk-mltools"),
            "cacaosim_cli": len(cacaosim_cli),
            "runner_cli": len(runner_cli),
            "env_vars": len(env_vars),
        },
    }
