#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Declarative AO algorithm, calibration, option-variant, and dependency catalog."""

from __future__ import annotations

from pathlib import Path
import re

from ..constants import DEFAULT_SIMULATION_SLUG, STAGE1_SIMULATION_SLUG
from .bench import find_bench_path, parse_bench_file
from .common import find_metrics_path, load_json_safe
from .options_catalog import make_cli_opt_anchor, make_fps_opt_anchor, make_runner_opt_anchor

ALGO_ROLE_ORDER: tuple[str, ...] = (
    "calibration",
    "online_calib",
    "loop_operation",
    "analysis",
    "simulation",
    "planned",
)

ALGO_ROLES: dict[str, dict[str, str]] = {
    "calibration": {
        "key": "calibration",
        "label": "Offline Calibration",
        "short": "Offline Calib",
        "description": (
            "Pre-loop or startup calibrations producing response matrices, "
            "dynamic plant kernels, pre-shapers, and latency alignments"
        ),
        "mermaid_class": "algo_calibration",
        "mermaid_def": "fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f",
    },
    "online_calib": {
        "key": "online_calib",
        "label": "Online Calibration (In-Loop)",
        "short": "Online Calib",
        "description": (
            "Adaptive estimators running during closed-loop science to track "
            "time-varying optical gain, modal gains/leaks, wind layers, and ZPO scaling"
        ),
        "mermaid_class": "algo_online_calib",
        "mermaid_def": "fill:#ccfbf1,stroke:#0f766e,stroke-width:2px,color:#115e59",
    },
    "loop_operation": {
        "key": "loop_operation",
        "label": "Real-Time Loop Operation",
        "short": "RT Operation",
        "description": (
            "Frame-synchronous wavefront control loops, dynamic PSOL observers, "
            "pre-shapers, ZPO scaling, and predictive controllers"
        ),
        "mermaid_class": "algo_loop_operation",
        "mermaid_def": "fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e",
    },
    "analysis": {
        "key": "analysis",
        "label": "Diagnostics & Post-Loop Analysis",
        "short": "Diagnostics",
        "description": (
            "Non-intrusive whiteness monitors, telemetry sync, modal gain "
            "optimizers, offline SysID audits, and PSF reconstruction"
        ),
        "mermaid_class": "algo_analysis",
        "mermaid_def": "fill:#d1fae5,stroke:#059669,stroke-width:2px,color:#064e3b",
    },
    "simulation": {
        "key": "simulation",
        "label": "Simulation Physics",
        "short": "Sim Physics",
        "description": (
            "Coupled flexural+membrane DM plate PDE and phase-continuous "
            "atmospheric wind-rotation kernels used to stress-test AO algorithms"
        ),
        "mermaid_class": "algo_simulation",
        "mermaid_def": "fill:#f3e8ff,stroke:#7e22ce,stroke-width:2px,color:#3b0764",
    },
    "planned": {
        "key": "planned",
        "label": "Research Queue (Planned)",
        "short": "Planned",
        "description": "Validated offline research prototypes slated for C/milk-mltools deployment",
        "mermaid_class": "algo_planned",
        "mermaid_def": "fill:#f1f5f9,stroke:#64748b,stroke-width:2px,stroke-dasharray:5 3,color:#334155",
    },
}

STAGE_LABELS: dict[str, str] = {
    "stg1": "Stage 1 (AO3k)",
    "stg2": "Stage 2 (SCExAO)",
    "stg3": "Stage 3 (LLOWFS)",
    "2stg": "2-Stage Coupled",
}

MATRIX_COLUMN_CODES: tuple[str, ...] = (
    "MLAT",
    "RM",
    "3DRM/P1",
    "PRESH/CAL",
    "PRESH",
    "3DRM/P2",
    "3DRM/FACT",
    "LAG/2PT",
    "SRM",
    "INT",
    "PSOL",
    "EOF",
    "OG/POKE",
    "2WFS/LIVE",
    "MOPT",
    "WIND",
)


def make_algo_slug(code: str) -> str:
    """Convert a short code like '3DRM/FACT' into a URL-safe directory slug."""
    return re.sub(r"[^a-z0-9]+", "-", code.strip().lower()).strip("-")


def make_variant_anchor(vcode: str) -> str:
    """Convert an option variant like 'EOF/WIND' into an HTML anchor ID."""
    return "opt-" + make_algo_slug(vcode)


ALGORITHMS_RAW: list[dict[str, object]] = [
    # ------------------------------------------------------------------
    # Offline / Pre-Loop Calibration
    # ------------------------------------------------------------------
    {
        "code": "MLAT",
        "name": "Hardware Loop Latency Calibration",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1", "stg2", "stg3"],
        "summary": "Measures exact DM-to-WFS hardware and software loop latency in WFS frames.",
        "details": [
            "Drives repeated spatial Fourier poke bursts onto the DM while cross-correlating "
            "WFS response timing to measure fractional hardware latency (frames) and effective "
            "software+hardware lag.",
            "Provides the timing baseline required for synchronous Hadamard response matrix "
            "acquisition, 2-tap PSOL fallback alignment, and predictive filter lookahead.",
        ],
        "units": ["cacao-fpsexec-cacaoac-mlat"],
        "variants": [
            {
                "code": "MLAT/FAST",
                "summary": "Lockstep-paced latency probe under fused cacaosim htsim.",
                "flags": ["--calib-rate"],
            },
            {
                "code": "MLAT/RT",
                "summary": "Wall-clock paced latency calibration for modular bench or hardware.",
                "flags": ["--wall-rate", "--calib-rate"],
            },
        ],
        "requires": ["SIM/PLATE"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--calib-rate", "--wall-rate"],
        "env_vars": [
            "CACAO_MLAT_NBITER",
            "CACAO_MLAT_CPA",
            "CACAO_LATENCYHARDWFR",
            "CACAO_LATENCYSOFTWFR",
        ],
        "fps_refs": [],
        "sources": [
            ("cacao", "AOloopControl_acquireCalib/measure_linear_resp.c"),
            ("cacao-work", "benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk"),
        ],
        "tests": ["test_00_stack_sanity.py", "ao3k_scexao bench calibration"],
        "metrics": ["Sub-0.05 frame hardware delay accuracy across 500 Hz, 1 kHz, and 2 kHz loops"],
        "related_reports": ["predictive_control_report"],
    },
    {
        "code": "RM",
        "name": "Static Response Matrix & Modal Basis",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1", "stg2", "stg3"],
        "summary": "Acquires Hadamard/direct static RM and computes SVD modal control matrix.",
        "details": [
            "Takes a reference WFS image (`takeref`), probes zonal Hadamard or direct Zernike "
            "patterns (`RM`), and performs GPU SVD inversion (`compstrCM`) to build the modal "
            "basis (`DMmodes`), WFS reconstructor (`CM`), and modal-to-DM projection matrices.",
            "Supports unthrottled lockstep step-and-shoot calibration (`RM/FAST`) under fused "
            "`cacaosim` as well as archiving and reloading calibrated RMs across runs.",
        ],
        "units": ["cacao-fpsexec-cacaoac-measlinresp", "cacao-fpsexec-cacaocc-compstrcm"],
        "variants": [
            {
                "code": "RM/HAD",
                "summary": "Real-time paced Hadamard zonal RM + SVD KL/Fourier modal basis.",
                "flags": ["--nbloop", "--no-fast-calib", "--svdlim1", "--svdlim2"],
            },
            {
                "code": "RM/FAST",
                "summary": "Unthrottled fused-bench step-and-shoot RM acquisition (default).",
                "flags": ["--save-rm", "--load-rm"],
            },
            {
                "code": "RM/DIR",
                "summary": "Direct low-order Zernike modal RM used by Stage-3 LLOWFS.",
                "flags": ["--svdlim3"],
            },
        ],
        "requires": ["MLAT"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--nbloop",
            "--no-fast-calib",
            "--svdlim1",
            "--svdlim2",
            "--svdlim3",
            "--save-rm",
            "--load-rm",
        ],
        "env_vars": [
            "CACAO_SVDLIM",
            "CACAO_CPAMAX",
            "CACAO_RCPAMAX",
            "CACAO_DELTACPA",
            "CACAO_POKEAMPL",
            "CACAO_FAST_CALIB",
            "CACAO_NMODES_DIRECT",
        ],
        "fps_refs": [],
        "sources": [
            ("cacao", "computeCalib/compute_straight_CM.c"),
            ("cacao-work", "benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk"),
        ],
        "tests": ["test_00_stack_sanity.py", "ao3k_phases1to5_calib.milk"],
        "metrics": ["1,024+ controlled modes on Stage 1 (64x64) and 1,255 modes on Stage 2 (50x50)"],
        "related_reports": ["predictive_control_report", "calib_2wfs1dm_report"],
    },
    {
        "code": "3DRM/P1",
        "name": "Stroboscopic 3D Dynamic RM — Pass 1",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Sub-frame stroboscopic measurement of the raw DM+WFS spatio-temporal response.",
        "details": [
            "Injects periodic step pokes across modal channels at fine sub-frame phase offsets "
            "to record the full 3D spatiotemporal response tensor `H[lag, out_mode, in_mode]` "
            "plus dropped-bin sample counters and static gain.",
            "On the 64x64 ALPAO coupled plate DM, Pass-1 3D RM (8 kHz) directly resolves mechanical "
            "overshoot, ringing, and 52.5% peak cross-mode plate coupling that static RMs miss.",
        ],
        "units": ["cacao-fpsexec-cacaoac-measdynresp"],
        "variants": [
            {
                "code": "3DRM/P1",
                "summary": "Raw unshaped plant 3D impulse response (input to pre-shaper or Stage-2 factoring).",
                "flags": [],
            },
        ],
        "requires": ["RM"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [],
        "env_vars": [],
        "fps_refs": [],
        "sources": [
            ("cacao", "AOloopControl_acquireCalib/measure_dyn_resp.c"),
            ("cacao-work", "scripts/studies/ao3k_phases1to5_calib.milk"),
        ],
        "tests": ["test_09_measdynresp.py"],
        "metrics": ["8 kHz (125 us), 1.76 us stroboscopic timing jitter, r = 0.99999, 52.5% peak cross-mode coupling resolved"],
        "related_reports": ["dm_preshaper_demo", "dm64_dyn_rm_calib", "dm_dynamics_report"],
    },
    {
        "code": "PRESH/CAL",
        "name": "DM Pre-Shaper Kernel Synthesis",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1"],
        "summary": "Computes causal 2-8 kHz modal or per-actuator FIR inverse pre-shaper kernels from Pass-1 3D RM.",
        "details": [
            "Solves a Tikhonov-regularized causal FIR inversion of the Pass-1 3D response tensor "
            "(`H_raw`) with two-sided finite-support Toeplitz WFS-exposure deconvolution (`deconv_exp=ON`), "
            "physical WFS/actuator energy weighting (`energy_weight=ON`), and exact unity DC-gain preservation.",
            "Supports five kernel modes (`KMODE = 0..4`): modal MIMO (`0`), decoupled modal SISO (`1`), "
            "uniform broadcast SISO (`2`), per-actuator diagonal SISO (`3`, `[dmx, dmy, M_buf]`), and "
            "per-actuator spatially-varying `(2R+1)x(2R+1)` local-stencil MIMO (`4`, `[N_nb, dmx*dmy, M_buf]`, "
            "capturing free-rim edge asymmetry and actuator-to-actuator heterogeneity with optional `.fill_uncal`).",
        ],
        "units": ["cacao-fpsexec-cacaocc-compdmpreshaper"],
        "variants": [
            {
                "code": "PRESH/CAL",
                "summary": "Regularized causal MIMO/per-actuator FIR pre-shaper synthesis (`KMODE=0..4`, `deconv_exp=ON`).",
                "flags": [],
            },
        ],
        "requires": ["3DRM/P1"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [],
        "env_vars": [],
        "fps_refs": [],
        "sources": [
            ("cacao", "computeCalib/compute_dm_preshaper.c"),
            ("cacao-work", "scripts/studies/ao3k_phases1to5_calib.milk"),
        ],
        "tests": ["test_10_dmpreshaper.py"],
        "metrics": [
            "12x12 HIL: 5.12x modal MIMO ringing cut; per-actuator KMODE=4 cuts free-rim overshoot 9.5x (+6.25% -> +0.66%), ringing 4.5x, 2D waves 2.55x RMS",
            "64x64 ALPAO 8 kHz demo: 0.79% DC parity, 4-11x ringing suppression across rings/Zernike/Bessel modes",
        ],
        "related_reports": ["dm_preshaper_demo", "dm64_dyn_rm_calib", "dm_dynamics_report"],
    },
    {
        "code": "3DRM/P2",
        "name": "Stroboscopic 3D Dynamic RM — Pass 2",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1"],
        "summary": "Measures the effective shaped DM+WFS plant with high-rate `PRESH` active.",
        "details": [
            "Re-runs `cacaoac-measdynresp` through the live `dmpreshaper` (`PRESH`) path so the "
            "calibrated dynamic kernel captures the true post-shaping plant `H_eff[lag]` seen by "
            "Dynamic PSOL, Online OG, and Predictive Control.",
            "Live 64x64 ALPAO Pass-2 verified 3.87x full MIMO ringing reduction while revealing "
            "19.25% residual transient cross-mode coupling that justifies 3D MIMO PSOL.",
        ],
        "units": ["cacao-fpsexec-cacaoac-measdynresp"],
        "variants": [
            {
                "code": "3DRM/P2",
                "summary": "Shaped-plant 3D RM capturing exact group delay & residual cross-talk after PRESH.",
                "flags": ["--dm1-preshaper"],
            },
        ],
        "requires": ["RM", "PRESH"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--dm1-preshaper"],
        "env_vars": [],
        "fps_refs": [],
        "sources": [
            ("cacao", "AOloopControl_acquireCalib/measure_dyn_resp.c"),
            ("cacao-work", "scripts/studies/ao3k_phases1to5_calib.milk"),
        ],
        "tests": ["test_10_dmpreshaper.py", "ao3k_phases1to5_calib.milk"],
        "metrics": ["Overshoot +4.73% -> +2.82%, MIMO ringing RMS 3.64% -> 0.94% (3.87x), L=16 tail 0.60% -> 0.18%"],
        "related_reports": ["dm64_dyn_rm_calib"],
    },
    {
        "code": "3DRM/FACT",
        "name": "3D RM Factoring (Static Gain + Unit-DC Kernel)",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Factors 3D RM into static M_cal and causal unit-DC H_diag / H_mimo kernels.",
        "details": [
            "Repairs dropped stroboscopic bins via `*_cnt.fits`, auto-discovers static gains, "
            "enforces causal sampling (`H[0] = 0`, auto `phase_fr = 0.5/NBsubfr`), guarantees "
            "exact unity DC closure (`sum_l H_eff[l] = I`, err < 3e-7), and supports block or "
            "off-diagonal threshold pruning.",
            "Consumes `3DRM/P2` on pre-shaped Stage 1 and `3DRM/P1` on Stage-2 MEMS or unshaped DMs.",
        ],
        "units": ["cacao-fpsexec-cacaoac-factordynrm"],
        "variants": [
            {
                "code": "3DRM/MIMO",
                "summary": "Full 3D cross-mode kernel `H_mimo.fits` (0.10% Pass-2 64x64 PSOL err).",
                "flags": ["--dynpsol1"],
            },
            {
                "code": "3DRM/DIAG",
                "summary": "Fast per-mode diagonal FIR kernel `H_diag.fits` (Stage-2 MEMS default).",
                "flags": ["--dynpsol2"],
            },
        ],
        "requires": ["3DRM/P1"],
        "optional_requires": ["3DRM/P2"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--dynpsol1", "--dynpsol2", "--pf-fx1", "--pf-fx2"],
        "env_vars": ["CACAO_DYNPSOL_KERNEL", "CACAO_PF_DM_KERNEL"],
        "fps_refs": [],
        "sources": [
            ("cacao", "AOloopControl_acquireCalib/factor_dyn_resp.c"),
            ("cacao-work", "scripts/studies/ao3k_phases1to5_calib.milk"),
        ],
        "tests": ["test_12_dyn_psol.py"],
        "metrics": ["DC closure error < 3e-7; Pass-2 64x64 Kolmogorov PSOL: 1.40% diag vs 0.10% MIMO"],
        "related_reports": ["dm64_dyn_rm_calib"],
    },
    {
        "code": "LAG/2PT",
        "name": "Science-Cadence 2-Point Fractional Lag Alignment",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Aligns open-loop 3D RM kernels to exact closed-loop IPC latency (< 0.05 fr).",
        "details": [
            "Open-loop 3D RM calibration at 1 kHz wall clock can differ from 300 Hz science-cadence "
            "IPC scheduling by 0.3–0.4 frames, and `PRESH` adds +0.13..+0.30 frames of group delay "
            "to shaped modes relative to unshaped high-order modes.",
            "Paces `testOL` at science cadence and probes two modal anchors (mode 2 preshaped + "
            "mode 40 unshaped) to apply exact unity-DC fractional-delay shifts (`sum H = I`) to "
            "`H_mimo` and `H_diag` before closing the science loop.",
        ],
        "units": ["sim-ao3k-scexao.milk (Step 4c/7 aligner)"],
        "variants": [
            {
                "code": "LAG/2PT",
                "summary": "Two-band fractional kernel alignment preserving exact DC unity.",
                "flags": ["--dynpsol1", "--dynpsol2"],
            },
        ],
        "requires": ["RM", "3DRM/FACT"],
        "optional_requires": ["PRESH"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--dynpsol1", "--dynpsol2"],
        "env_vars": ["CACAO_LATENCYHARDWFR", "CACAO_LATENCYSOFTWFR"],
        "fps_refs": [],
        "sources": [("cacao-work", "benches/ao3k_scexao/sim-ao3k-scexao.milk")],
        "tests": ["ao3k_phases1to5_bench.py (Exp 1-3)"],
        "metrics": ["< 0.05 frame closed-loop lag mismatch; eliminated Stage-2 lag instability & modalog attenuation"],
        "related_reports": [],
    },
    {
        "code": "SRM",
        "name": "Modal Self-Response Matrix (Optical-Gain Reference)",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Active modal poke sweep measuring calibration and on-sky PyWFS optical gain.",
        "details": [
            "Applies controlled modal pokes through the DM and projects WFS responses back into "
            "modal space (`selfRM`) both on the internal calibration source and on sky to provide "
            "ground-truth optical gain curves for validating `OG/POKE` and `2WFS/LIVE`.",
            "When `PRESH` (`dmpreshaper`) is active on Stage 1, `selfRM` runs real-time paced "
            "(disabling `--fast` lockstep step-and-shoot) so the upsampled pre-shaper settles cleanly.",
        ],
        "units": ["cacaoloop-ao3k-scexao.milk (selfRM)"],
        "variants": [
            {
                "code": "SRM/CAL",
                "summary": "Pre-loop calibration-source selfRM baseline (unit optical gain reference).",
                "flags": ["--selfrm-modes", "--no-selfrm"],
            },
            {
                "code": "SRM/SKY",
                "summary": "On-sky active selfRM sweep measuring physical PyWFS optical gain truth.",
                "flags": ["--selfrm-modes", "--selfrm-iter", "--no-selfrm"],
            },
        ],
        "requires": ["RM"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--selfrm-modes",
            "--selfrm-iter",
            "--selfrm-zsize",
            "--selfrm-nbsettle",
            "--selfrm-calib-nbsettle",
            "--no-selfrm",
        ],
        "env_vars": ["CACAO_SELFRM_ZSIZE"],
        "fps_refs": [],
        "sources": [
            ("cacao-work", "benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk"),
            ("cacao-work", "benches/ao3k_scexao/sim-ao3k-scexao.milk"),
        ],
        "tests": ["test_14_calib2wfs1dm_live.py", "ao3k_phases1to5_bench.py"],
        "metrics": ["Matches live modalog to 0.6% (Exp 1) and live 2WFS1DM to 0.8-3.3% (Exp 2/3)"],
        "related_reports": ["calib_2wfs1dm_report"],
    },
    # ------------------------------------------------------------------
    # Online Calibration (In-Loop Adaptive)
    # ------------------------------------------------------------------
    {
        "code": "OG/POKE",
        "name": "Single-Stage Closed-Loop DM-Poke Online Optical Gain",
        "role": "online_calib",
        "status": "verified",
        "stages": ["stg1"],
        "summary": "Exogenous DM-poke IV optical-gain tracker with clamped local-linear smoothing.",
        "details": [
            "Injects low-amplitude held (`hold >= 3`) sparse modal probes inside `modalfilter` "
            "(`< 0.1 us` RT overhead) that are completely cancelled out of `modevalOL` by Dynamic "
            "PSOL. Async `cacao-fpsexec-modalog` convolves commands and probes through `H_eff`, "
            "computes differenced exogenous-IV gain estimates with autocorrelation-robust SEs, "
            "applies 1st-order local-linear radial smoothing clamped to the probed band `[f_lo, f_hi]`, "
            "and updates live `aol1_mWFSfact = 1/g_opt` (resetting scalar `comp.WFSfact = 1.0`).",
            "Primary online optical-gain solution for Stage 1 (which has no upstream WFS) and "
            "standalone single-stage loops; remains completely unbiased under closed-loop PF=ON.",
        ],
        "units": ["cacao-fpsexec-modalog", "modalfilter (.comp.ogprobe.*)"],
        "variants": [
            {
                "code": "OG/POKE",
                "summary": "Live closed-loop apply mode updating `aol1_mWFSfact` via clamped EMA.",
                "flags": ["--online-og1", "--og1-ampl", "--og1-nbmode", "--og1-stride", "--og1-hold"],
            },
            {
                "code": "OG/POKE-SHAD",
                "summary": "Shadow monitoring mode estimating optical gain without modifying loop gains.",
                "flags": ["--online-og1", "--og1-no-apply"],
            },
        ],
        "requires": ["RM", "3DRM/FACT", "LAG/2PT", "PSOL"],
        "optional_requires": ["SRM"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--online-og1",
            "--og1-ampl",
            "--og1-nbmode",
            "--og1-stride",
            "--og1-hold",
            "--og1-no-apply",
        ],
        "env_vars": ["CACAO_PSOL_WFSFACT"],
        "fps_refs": [],
        "sources": [
            ("cacao", "AOloopControl/modalog.c"),
            ("cacao", "AOloopControl/modalfilter.c"),
        ],
        "tests": ["test_13_online_og.py", "ao3k_phases1to5_bench.py"],
        "metrics": ["1.18% lockstep err (0.72% under PF=ON), 2.77% HIL with 4.24 nm probe, 0.6% live AO3k err"],
        "related_reports": [],
    },
    {
        "code": "2WFS/LIVE",
        "name": "2-Stage Passive 2WFS1DM Online Calibration",
        "role": "online_calib",
        "status": "verified",
        "stages": ["stg2", "2stg"],
        "summary": "Probe-free Differenced Lagged-A 2SLS calibrating Stage-2 OG, ZPO, and DM2->DM1 offload.",
        "details": [
            "Uses natural Stage-1 turbulence leakage as a zero-contrast-hit instrumental variable "
            "in native C (`milk-fpsexec-mlt-sysid`, `.method=ivdiff`): exposure-overlap alignment, "
            "jitter-immune `nearest_idx` counter pairing, `NA=160` plate DM1 projection, optional "
            "Stage-2 `H_eff` DM2 kernel ingestion, circular block bootstrap SEs, and `< 5%` "
            "`usable_ok` health gating.",
            "Pure-MILK `mlt.apply2wfs1dm` applies outlier-clamped per-mode `aol2_mWFSfact` (with "
            "`.psol_safety=0.90` and scalar `comp.WFSfact=1.0` reset) and updates Stage-2 "
            "`acquWFS-2.WFSzpogain = 0.95 * g_med`, plus solves level-IV `Mda_virt` for blind offload.",
        ],
        "units": ["milk-fpsexec-mlt-sysid", "mlt.apply2wfs1dm"],
        "variants": [
            {
                "code": "2WFS/IV",
                "summary": "Default Differenced Lagged-A 2SLS (`ivdiff`) with overlap alignment & health gate.",
                "flags": ["--live-2wfs1dm-sec", "--sysid-modes", "--clock-skew-us"],
            },
            {
                "code": "2WFS/W",
                "summary": "Legacy AR(p) temporal whitening estimator (`whiten`) retained for comparison.",
                "flags": ["--sysid-whiten-order"],
            },
        ],
        "requires": ["RM", "PSOL"],
        "optional_requires": ["3DRM/FACT", "SRM"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--live-2wfs1dm-sec",
            "--sysid-modes",
            "--sysid-whiten-order",
            "--clock-skew-us",
        ],
        "env_vars": ["CACAO_WFSZPO_GAIN"],
        "fps_refs": [],
        "sources": [
            ("milk-mltools", "mltools/sysid_iv.c"),
            ("milk-mltools", "mltools/sysid_unit.c"),
            ("milk-mltools", "mltools/commands.d/mltools.bash"),
        ],
        "tests": ["test_14_calib2wfs1dm_live.py", "test_07_calib_2wfs1dm.py", "test_mltools_e2e.py"],
        "metrics": ["4.66e-8 C-vs-Py parity; 0.8-3.3% live unmodulated Stage-2 OG err; 6.6x less ZPO fightback"],
        "related_reports": ["calib_2wfs1dm_report"],
    },
    {
        "code": "WIND",
        "name": "Live Wind Velocity & Altitude Profiler",
        "role": "online_calib",
        "status": "verified",
        "stages": ["stg1"],
        "summary": "Real-time spatiotemporal cross-correlation wind (vx, vy), altitude z, and Strehl monitor.",
        "details": [
            "Consumes live Stage-1 NIR PyWFS (`csim_wfs_nir`) and DM (`aol1_dmC`) streams in "
            "standalone C (`milk-fpsexec-mlt-windlayers`) to extract dominant frozen-flow wind "
            "layers `(vx, vy, frac_k)`, Fresnel/Rytov layer altitudes `z`, and coherent PyWFS "
            "`flux_in` auto-Strehl.",
            "Publishes live layer streams into `EOF` (`EOF/WIND`), enabling instantaneous "
            "Fourier-space physics-Gram cold-start priors and automatic wind-switch rescue.",
        ],
        "units": ["milk-fpsexec-mlt-windlayers"],
        "variants": [
            {
                "code": "WIND/2D",
                "summary": "Real-time multi-layer `(vx, vy, weight)` velocity tracking for EOF physics Gram.",
                "flags": ["--windlayers1"],
            },
            {
                "code": "WIND/ALT",
                "summary": "Coherent PyWFS Fresnel/Rytov altitude `z` & `flux_in` Strehl estimation.",
                "flags": ["--windlayers1"],
            },
        ],
        "requires": ["RM", "PSOL"],
        "optional_requires": ["SIM/WROT"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--windlayers1", "--pf-dmmodes1"],
        "env_vars": ["CACAO_PF_WL_LAYERS", "CACAO_PF_PUP_DIAM", "CACAO_PF_DM_DX"],
        "fps_refs": [],
        "sources": [
            ("milk-mltools", "mltools/windlayers_unit.c"),
            ("milk-mltools", "mltools/windlayers_core.h"),
        ],
        "tests": ["test_15_unified_eof_windlayers.py", "test_mltools_e2e.py"],
        "metrics": ["Tracks rotated Mauna Kea layers (6.46, 9.47, 22.03 m/s) to < 0.05 m/s & < 0.5 deg"],
        "related_reports": [],
    },
    {
        "code": "MOPT",
        "name": "Online Per-Mode Leaky-Integrator Gain & Leak Autotuner",
        "role": "online_calib",
        "status": "verified",
        "stages": ["stg1", "stg2", "stg3"],
        "summary": (
            "Coordinated per-mode (gain, leak, PF-mix) autotuner via 3-spectrum Parseval PSD, "
            "parallel residual-integrator law, faint-star adaptive memory, and ringing guard."
        ),
        "details": [
            "Subscribes asynchronously to `aol<N>_modevalOL_buff` plus synchronized "
            "`aol<N>_modevalPFres_buff`, `aol<N>_outPFstat`, `aol<N>_eofPFmat_reghist`, "
            "`aol<N>_wfsRecGain`, `aol<N>_wfsRecVar`, `aol<N>_modevalWFS_buff`, "
            "`aol<N>_og_smooth`/`aol<N>_mWFSfact`, `aol<N>_mlimitcntfrac`, and optional "
            "`dynpsol` `.kernel` in standalone C (`cacao-fpsexec-modalopt`). Pairs with "
            "`modalfilter.c` parallel residual-integrator `PF.mode = 1` "
            "(`u = u_int + mu * cmd_pf` with bumpless transfer) to jointly minimize "
            "J_m(g, a, mu) via 3 BLAS SGEMMs and exact closed-form continuous `mu*(c, m)`.",
            "Decouples fast buffer-flip cadence (~0.13-0.25 s) from faint-star statistical "
            "memory using cumulative 1/k warmup into per-mode SNR-adaptive EWMA memory "
            "(tau_fast=3 s to tau_faint=15 s), triple change-detector flush (low-order power, "
            "HF noise floor, and instantaneous `wfsRecVar` flux jumps), `reghist` regime-switch "
            "fast adaptation, James-Stein radial EB pooling over `(A, B, D)`, per-mode PF "
            "degradation fast-forget, and an innovation-aware lag-d WFS ringing guard. Publishes "
            "`aol<N>_mopt_{gain,mult,pfmix,snr,taumem,ring}` and live `mgainfact`/`mmultfact`/"
            "`mPFmixfact`.",
        ],
        "units": ["cacao-fpsexec-modalopt", "modalfilter (PF.mode=1 parallel + safety clamp)"],
        "variants": [
            {
                "code": "MOPT/COORD",
                "summary": (
                    "Coordinated `(gain, leak, mu)` parallel residual-integrator (`PF.mode=1`, "
                    "`--modalopt --pf-blend-mode parallel`, active in `DEFAULT`), jointly "
                    "optimizing integrator feedback and `aol<N>_mPFmixfact`."
                ),
                "flags": ["--modalopt", "--pf-blend-mode"],
            },
            {
                "code": "MOPT/SHAD",
                "summary": (
                    "Shadow monitoring mode (`.apply_gain=OFF`, `.apply_mult=OFF`, "
                    "`.apply_pfmix=OFF`) publishing `aol<N>_mopt_*` without touching loop."
                ),
                "flags": [],
            },
            {
                "code": "MOPT/LIVE",
                "summary": (
                    "Live joint `(gain, leak)` publisher writing `aol<N>_mgainfact` & "
                    "`aol<N>_mmultfact` (`--modalopt --no-modalopt-pfmix`)."
                ),
                "flags": ["--modalopt", "--no-modalopt-pfmix"],
            },
            {
                "code": "MOPT/FAINT",
                "summary": (
                    "Faint-star SNR-adaptive memory (`tau_fast..tau_faint`, `1/k` warmup), "
                    "James-Stein radial EB pooling, `wfsRecVar` SNR floor, and change-det flush."
                ),
                "flags": [
                    "--modalopt-alpha-min",
                    "--modalopt-pf-mix-max",
                    "--modalopt-pf-mix-max2",
                ],
            },
            {
                "code": "MOPT/KERN",
                "summary": (
                    "Exact discrete `dynpsol` `H_diag`/`H_mimo` FITS `.kernel` plant model "
                    "with Argument-Principle stability & innovation-aware lag-d ringing guard."
                ),
                "flags": ["--modalopt-pf-prior"],
            },
        ],
        "requires": ["MLAT", "RM", "PSOL"],
        "optional_requires": ["3DRM/FACT", "LAG/2PT", "OG/POKE", "2WFS/LIVE"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--modalopt",
            "--pf-blend-mode",
            "--modalopt-alpha-min",
            "--modalopt-pf-mix-max",
            "--modalopt-pf-mix-max2",
            "--modalopt-pf-prior",
            "--no-modalopt-pfmix",
        ],
        "env_vars": [
            "CACAO_LOOPGAIN",
            "CACAO_LOOPMULT",
            "CACAO_TBUFF_SIZE",
            "CACAO_DYNPSOL_KERNEL",
            "CACAO_PSOL_WFSFACT",
            "CACAO_LATENCYSOFTWFR",
        ],
        "fps_refs": [],
        "sources": [
            ("cacao", "AOloopControl/modalopt.c"),
            ("cacao", "AOloopControl/modalfilter.c"),
        ],
        "tests": ["test_16_modalopt.py"],
        "metrics": [
            "-29.8% WFE vs static integrator in live SHM test (0.69 ms solve); "
            "real cacaosim replay: Stg1 a_lo=0.996, Stg2 a_mid=0.852 (1.5 ms solve)",
            "Faint-star adaptive memory stretches tau_C = 12 s vs tau_A = 2 s; "
            "dual change detector flushes on flux drop; 2.2x OG jump bounded by lag-d guard",
        ],
        "related_reports": ["predictive_control_report"],
    },
    # ------------------------------------------------------------------
    # Real-Time Loop Operation
    # ------------------------------------------------------------------
    {
        "code": "PRESH",
        "name": "High-Rate DM Mechanical Anti-Vibration Pre-Shaper",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1"],
        "summary": (
            "Real-time 2-4 kHz MIMO FIR filter suppressing ALPAO plate mechanical "
            "vibrations, ringing, and cross-mode coupling downstream of DMch2disp."
        ),
        "details": [
            "Runs strictly downstream of `DMch2disp` (`mvalpacer -> mvalC2dm -> DMch2disp -> "
            "dmpreshaper -> DM`), convolving DM commands at 2-8 kHz with calibrated causal "
            "modal MIMO (`KMODE=0`), uniform SISO (`KMODE=2`), per-actuator SISO (`KMODE=3`), or "
            "per-actuator spatially-varying `(2R+1)x(2R+1)` local-stencil MIMO (`KMODE=4`) kernels "
            "(`PRESH/CAL`) to suppress mechanical plate overshoot, ringing (`f0 ~ 1 kHz`), free-rim "
            "edge reflections, and cross-actuator 2D wave coupling.",
            "Targets DM mechanical plate vibrations (distinct from 10-150 Hz optical/telescope "
            "vibrations cancelled in modal space by `CMODES/NOTCH` and `EOF`). Synergizes directly "
            "with upstream Multi-Rate DM Pacing (`MRDM`): smooth 1 kHz linear ramps reduce step "
            "derivatives seen by `dmpreshaper`, cutting peak pre-shaper stroke by 18-40% with "
            "zero actuator clips and -40% ALPAO 1 kHz plate-band energy.",
            "Requires Pass-2 3D RM (`3DRM/P2`) when paired with Dynamic PSOL so downstream observers "
            "see the exact shaped plant group delay and residual coupling.",
        ],
        "units": ["cacao-fpsexec-dmpreshaper"],
        "variants": [
            {
                "code": "PRESH/4K",
                "summary": "2-8 kHz real-time modal (`KMODE=0..2`) & per-actuator (`KMODE=3, 4`) FIR DM pre-shaper.",
                "flags": ["--dm1-preshaper"],
            },
        ],
        "requires": ["PRESH/CAL"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--dm1-preshaper"],
        "env_vars": [],
        "fps_refs": [],
        "sources": [("cacao", "AOloopControl_DM/AOloopControl_DM_preshaper.c")],
        "tests": ["test_10_dmpreshaper.py", "test_18_multirate_dm.py", "ao3k_phases1to5_bench.py"],
        "metrics": [
            "12x12 HIL: 5.12x modal MIMO ringing cut; per-actuator KMODE=4 cuts rim overshoot 9.5x, ringing 4.5x, 2D waves 2.55x RMS (2 & 4 kHz)",
            "64x64 ALPAO plate: 3.87x full MIMO ringing cut at 2 kHz; 4-11x at 8 kHz with exposure deconvolution",
            "Paired with upstream 1 kHz Multi-Rate DM Pacing (m=6, 250 Hz): -40% 1 kHz plate-band "
            "energy, -35% HF OPD ripple, -18..40% pre-shaper stroke, 0 clips, +2.7 pts Vis Strehl",
        ],
        "related_reports": ["dm_preshaper_demo", "control_architecture_synthesis", "control_implementation_plan", "dm64_dyn_rm_calib", "dm_dynamics_report"],
    },
    {
        "code": "INT",
        "name": "Modal Leaky Integrator",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2", "stg3"],
        "summary": "Core frame-synchronous modal leaky integrator with spatial-frequency gain rolloff.",
        "details": [
            "Executes hard real-time modal filtering inside `modalfilter`, applying per-mode loop "
            "gains shaped by spatial-frequency power law (`--mgain-alpha`, `--mgain-floor`), "
            "Tip/Tilt scaling (`--mgain-tt`), and leaky multipliers (`--mult1/2/3`).",
            "Serves as the baseline closed-loop feedback law and the parallel fallback path when "
            "blended with predictive control (`--pf-mix`).",
        ],
        "units": ["cacao-fpsexec-modalfilter"],
        "variants": [
            {
                "code": "INT/LEAK",
                "summary": "Standard modal leaky integrator (`u_k = mult * u_{k-1} - gain * w_k`).",
                "flags": ["--gain1", "--gain2", "--gain3", "--mult1", "--mult2", "--mult3"],
            },
            {
                "code": "INT/MGAIN",
                "summary": "Spatial-frequency power-law modal gain curve with Tip/Tilt override.",
                "flags": ["--mgain-alpha", "--mgain-floor", "--mgain-tt"],
            },
        ],
        "requires": ["MLAT", "RM"],
        "optional_requires": ["PRESH"],
        "feedback_from": ["MOPT"],
        "excludes": [],
        "cli_flags": [
            "--gain1",
            "--gain2",
            "--gain3",
            "--mult1",
            "--mult2",
            "--mult3",
            "--mgain-alpha",
            "--mgain-floor",
            "--mgain-tt",
        ],
        "env_vars": [
            "CACAO_LOOPGAIN",
            "CACAO_LOOPMULT",
            "CACAO_MGAIN_ALPHA",
            "CACAO_MGAIN_FLOOR",
            "CACAO_MGAIN_TT",
        ],
        "fps_refs": [],
        "sources": [("cacao", "AOloopControl/modalfilter.c")],
        "tests": ["test_00_stack_sanity.py", "test_12_dyn_psol.py"],
        "metrics": ["22.6 us baseline RT execution at NBmode = 1,255"],
        "related_reports": ["predictive_control_report"],
    },
    {
        "code": "PSOL",
        "name": "Dynamic FIR / MIMO Pseudo Open-Loop Observer",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2", "stg3"],
        "summary": "Reconstructs probe-free pseudo open-loop turbulence using 2-tap, diag, or 3D MIMO FIR.",
        "details": [
            "Upgrades `modalfilter.c` with live-toggleable `.comp.dynpsol.*` supporting 2-tap "
            "scalar lag, per-mode diagonal FIR (`H_diag.fits`), and full 3D cross-mode MIMO FIR "
            "(`H_mimo.fits` via `cblas_sgemv`) with hybrid fallback for high-order modes.",
            "Tracks total applied DM command (`u_ctrl + selfRM/testOL/ogprobe` pokes) for 0.0000% "
            "probe leakage into `modevalOL`, scales WFS residuals by live per-mode `aolN_mWFSfact`, "
            "fixes `mzeropoint` units when predictive control is active, and applies the exact "
            "exposure-averaged ramp correction `+0.5*alpha*(1-alpha)*(v_old - v_new)` when Stage-1 "
            "Multi-Rate DM Pacing (`MRDM`) is enabled. Requires camera dark-pedestal subtraction "
            "(`--wfs-dark-adu`) and low `WFSnormfloor` for faint-star magnitude/rate invariance.",
        ],
        "units": ["cacao-fpsexec-modalfilter (.comp.dynpsol.*)"],
        "variants": [
            {
                "code": "PSOL/2TAP",
                "summary": "Legacy fractional 2-tap scalar delay PSOL (default when no kernel given).",
                "flags": [],
            },
            {
                "code": "PSOL/DIAG",
                "summary": "Per-mode causal FIR PSOL (`+9.3 us` at 1,255 modes; Stage-2 MEMS default).",
                "flags": ["--dynpsol2"],
            },
            {
                "code": "PSOL/MIMO",
                "summary": "3D cross-mode MIMO FIR + hybrid fallback (`+24.2 us`; Stage-1 plate DM).",
                "flags": ["--dynpsol1"],
            },
        ],
        "requires": ["MLAT", "RM"],
        "optional_requires": ["PRESH", "3DRM/FACT", "LAG/2PT"],
        "feedback_from": ["OG/POKE", "2WFS/LIVE"],
        "excludes": [],
        "cli_flags": ["--dynpsol1", "--dynpsol2", "--wfs-dark-adu"],
        "env_vars": [
            "CACAO_DYNPSOL_KERNEL",
            "CACAO_PSOL_WFSFACT",
            "CACAO_TBUFF_SIZE",
            "CACAO_WFS_DARK_ADU",
            "CACAO_WFS_DARKSUB",
            "CACAO_WFS_NORMFLOOR",
        ],
        "fps_refs": [
            ("cacao", "modalfilter", ".comp.OLmodes"),
            ("cacao", "modalfilter", ".comp.WFSfact"),
            ("cacao", "modalfilter", ".comp.latencyhardwfr"),
            ("cacao", "modalfilter", ".comp.latencysoftwfr"),
            ("cacao", "modalfilter", ".comp.dynpsol.enable"),
            ("cacao", "modalfilter", ".comp.dynpsol.kernel"),
            ("cacao", "modalfilter", ".comp.tbuff"),
            ("cacao", "modalfilter", ".comp.tbuffsize"),
        ],
        "sources": [("cacao", "AOloopControl/modalfilter.c")],
        "tests": ["test_12_dyn_psol.py", "test_18_multirate_dm.py"],
        "metrics": [
            "12.2x live GPU plate PSOL error cut (34.14% -> 2.79%); 0.0000% probe leak; +24.2 us MIMO-64",
            "Exact exposure-averaged multi-rate ramp integral matches 1 kHz DM sub-steps to machine precision",
        ],
        "related_reports": ["control_architecture_synthesis", "dm64_dyn_rm_calib"],
    },
    {
        "code": "ZPO",
        "name": "WFS Zero-Point Offset & Optical-Gain Scaling",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg2", "stg3", "2stg"],
        "summary": "Transfers Stage-3 LLOWFS offsets into Stage-2 PyWFS reference scaled by live OG.",
        "details": [
            "Computes the Stage-2 WFS reference offset (`wfszpo`) corresponding to Stage-3 LLOWFS "
            "DM2 commands so the fast Stage-2 PyWFS does not fight the coronagraphic focal-plane "
            "pointing loop.",
            "Live `FPFLAG_WRITERUN` `.WFSzpogain` in `acquireWFSim.c` scales `wfszpo` by `0.95*g_opt` "
            "(either statically via `--zpo-og` or online from `2WFS/LIVE`), preventing ZPO wind-up "
            "and over-subtraction when on-sky PyWFS optical gain drops below 1.",
        ],
        "units": ["cacao-fpsexec-acquWFS (.WFSzpogain)", "cacaoloop setog"],
        "variants": [
            {
                "code": "ZPO/FIX",
                "summary": "Static unit-gain or manual `--zpo-og` WFS zero-point offset transfer.",
                "flags": ["--zpo-og", "--no-lowfs"],
            },
            {
                "code": "ZPO/OG",
                "summary": "Live optical-gain scaled `acquWFS-2.WFSzpogain` updated by `2WFS/LIVE`.",
                "flags": ["--live-2wfs1dm-sec", "--zpo-og"],
            },
        ],
        "requires": ["RM"],
        "optional_requires": ["2WFS/LIVE"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--zpo-og", "--no-lowfs"],
        "env_vars": ["CACAO_WFSZPO_GAIN"],
        "fps_refs": [],
        "sources": [
            ("cacao", "AOloopControl_IOtools/acquireWFSim.c"),
            ("cacao-work", "benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk"),
        ],
        "tests": ["test_11_whiteness_and_zpo.py", "test_14_calib2wfs1dm_live.py"],
        "metrics": ["-26% Stage-2 WFS TT RMS & Q_lo20 in live 8 s A/B; 6.6x less LLOWFS ZPO fightback"],
        "related_reports": ["calib_2wfs1dm_report"],
    },
    {
        "code": "OFFL",
        "name": "Blind DM2-to-DM1 Static Stroke Offload",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["2stg"],
        "summary": "Offloads low-order static DM2 stroke onto Stage-1 DM1 using passive Mda_virt.",
        "details": [
            "Projects accumulated Stage-2 MEMS DM commands onto Stage-1 high-stroke ALPAO DM1 "
            "using the virtual cross-stage matrix `Mda_virt = Mab^-1 Mdb` solved passively from "
            "closed-loop telemetry by `2WFS/LIVE` (`mlt-sysid` multivariate Lagged-A level-IV).",
            "Requires zero dedicated hardware DM2-to-WFS1 optical cross-calibration.",
        ],
        "units": ["milk-fpsexec-mlt-sysid (Mda_virt.fits)"],
        "variants": [
            {
                "code": "OFFL/2TO1",
                "summary": "Blind modal projection offload relieving Stage-2 MEMS stroke.",
                "flags": ["--live-2wfs1dm-sec", "--calib-2wfs1dm"],
            },
        ],
        "requires": ["2WFS/LIVE"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--live-2wfs1dm-sec", "--calib-2wfs1dm"],
        "env_vars": [],
        "fps_refs": [],
        "sources": [("milk-mltools", "mltools/sysid_iv.c")],
        "tests": ["test_14_calib2wfs1dm_live.py"],
        "metrics": ["Mda_virt cos = 0.987; 100.0% static DM2 stroke reduction in live coupled 2-stage HIL"],
        "related_reports": ["calib_2wfs1dm_report"],
    },
    {
        "code": "PF/AR",
        "name": "Diagonal Autoregressive Predictive Control",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Per-mode temporal AR(P) predictive filter trained online from PSOL telemetry.",
        "details": [
            "Solves independent per-mode ridge-regularized temporal linear predictors of order `P` "
            "over a rolling PSOL buffer (`mkARPF`) and applies predictions synchronously in "
            "`applyARPF` blended with the integrator via `--pf-mix`.",
            "Low sample complexity (`N ~ 256-2048`) makes `PF/AR` fast to converge and serves as "
            "the built-in bootstrap fallback inside Block-EOF.",
        ],
        "units": ["cacao-fpsexec-cacaopc-mkARPF", "cacao-fpsexec-cacaopc-applyARPF"],
        "variants": [
            {
                "code": "PF/AR",
                "summary": "Diagonal per-mode AR(P) predictive controller.",
                "flags": ["--predictive", "--pf-mode", "--pf-order", "--pf-reg", "--pf-mix"],
            },
        ],
        "requires": ["MLAT", "RM", "PSOL"],
        "optional_requires": ["OG/POKE", "2WFS/LIVE"],
        "feedback_from": [],
        "excludes": [
            {
                "code": "EOF",
                "reason": (
                    "Mutually exclusive predictive controller (--pf-mode ar vs --pf-mode eof): "
                    "selecting PF/AR turns EOF off."
                ),
            }
        ],
        "cli_flags": [
            "--predictive",
            "--pf-mode",
            "--pf-order",
            "--pf-reg",
            "--pf-reg2",
            "--pf-mix",
            "--pf-mix1",
            "--pf-mix2",
            "--pf-nbtrain1",
            "--pf-nbtrain2",
            "--pf-minsamples1",
            "--pf-minsamples2",
            "--pf-warmup-sec",
            "--pf-mgain-exp",
        ],
        "env_vars": [
            "CACAO_PF_MODE",
            "CACAO_PF_ORDER",
            "CACAO_PF_DIAGORDER",
            "CACAO_PF_NBTRAIN",
            "CACAO_PF_MINSAMPLES",
            "CACAO_PF_UPDATEPERIOD",
            "CACAO_PF_REG",
            "CACAO_PF_MAXNORM2",
            "CACAO_PF_MAXDCGAIN",
            "CACAO_PF_MIX",
            "CACAO_PF_MGAIN_EXP",
        ],
        "fps_refs": [
            ("cacao", "mkARPF", ".PForder"),
            ("cacao", "mkARPF", ".PFlatency"),
            ("cacao", "mkARPF", ".NBtrain"),
            ("cacao", "mkARPF", ".minsamples"),
            ("cacao", "mkARPF", ".reglambda"),
            ("cacao", "mkARPF", ".maxnorm2"),
            ("cacao", "mkARPF", ".maxdcgain"),
            ("cacao", "mkARPF", ".loopgain"),
            ("cacao", "applyARPF", ".rampsteps"),
            ("cacao", "modalfilter", ".PF.enable"),
            ("cacao", "modalfilter", ".PF.mixcoeff"),
        ],
        "sources": [
            ("cacao", "AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_mkARPF.c"),
            ("cacao", "AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_applyARPF.c"),
        ],
        "tests": ["test_11_whiteness_and_zpo.py"],
        "metrics": ["Fast warmup (256 frames) and strong single-mode wind/vibration cancellation"],
        "related_reports": ["predictive_control_report"],
    },
    {
        "code": "EOF",
        "name": "Unified Cross-Mode Block-EOF Predictive Control",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Spatio-temporal Block-EOF with ZOH ridge, extended/regime Grams, wind prior & FX-DM.",
        "details": [
            "Learns coupled cross-mode spatio-temporal predictors (`B` modes x `P` lags) inside "
            "`cacaopc-mkEOFPF` and applies them with zero changes to `applyEOFPF`. Unpriored "
            "high-order blocks automatically stay on diagonal AR bootstrap until `avail_samples >= "
            "eof_req`, preventing underdetermined (`N < D`) cross-mode overfitting.",
            "Combines five composable extensions: `EOF/ZOH` (ZOH-centered ridge, recommended ON for "
            "Stage 1 and OFF for Stage-2 high-pass residuals), `EOF/MEM` (exponentially forgotten "
            "chunk Gram beyond `NBtrain`), `EOF/REG` (multi-anchor regime-weighted Gram library), "
            "`EOF/WIND` (`windlayers` Fourier-space physics-Gram Bayesian prior + automatic wind-switch "
            "rescue), and `EOF/FX` (Pass-2 Filtered-X DM plant for unshaped ringing DMs).",
        ],
        "units": [
            "cacao-fpsexec-cacaopc-mkEOFPF",
            "cacao-fpsexec-cacaopc-applyEOFPF",
            "eoflin_phys.c",
        ],
        "variants": [
            {
                "code": "EOF/BASE",
                "summary": "Standard sliding-window Block-EOF (`--pf-mode eof --pf-blocksize 64`).",
                "flags": ["--predictive", "--pf-mode", "--pf-blocksize", "--pf-order", "--pf-reg"],
            },
            {
                "code": "EOF/ZOH",
                "summary": "ZOH-centered ridge toward `[I; 0; ...]` preventing DC-gain collapse (Stg1 ON, Stg2 OFF).",
                "flags": ["--pf-zoh-ridge", "--pf-zoh-ridge2"],
            },
            {
                "code": "EOF/MEM",
                "summary": "Extended-memory chunk-Gram accumulator remembering beyond rolling `NBtrain`.",
                "flags": ["--pf-gram-halflife"],
            },
            {
                "code": "EOF/REG",
                "summary": "Multi-anchor (`K <= 16`) regime-weighted Gram library with similarity floor kappa.",
                "flags": ["--pf-regime-kmax"],
            },
            {
                "code": "EOF/WIND",
                "summary": "`windlayers` Fourier physics-Gram prior + instant wind-switch empirical Gram decay.",
                "flags": ["--windlayers1", "--pf-dmmodes1", "--pf-n-prior", "--pf-wl-switch-decay"],
            },
            {
                "code": "EOF/FX",
                "summary": "Pass-2 Filtered-X regressor convolution through `H_eff` for unshaped ringing DMs.",
                "flags": ["--pf-fx1", "--pf-fx2"],
            },
        ],
        "requires": ["MLAT", "RM", "PSOL"],
        "optional_requires": ["OG/POKE", "2WFS/LIVE", "WIND", "3DRM/FACT", "LAG/2PT"],
        "feedback_from": [],
        "excludes": [
            {
                "code": "PF/AR",
                "reason": (
                    "Mutually exclusive predictive controller (--pf-mode eof vs --pf-mode ar): "
                    "selecting EOF turns PF/AR off."
                ),
            },
            {
                "code": "EOF",
                "reason": (
                    "Do not combine sub-option EOF/FX (Filtered-X coordinates) directly with "
                    "EOF/WIND (pure-delay physics Gram): when PRESH + PSOL/MIMO already linearize "
                    "the plate, use EOF/WIND without --pf-fx1."
                ),
            },
        ],
        "cli_flags": [
            "--predictive",
            "--pf-mode",
            "--pf-blocksize",
            "--pf-order",
            "--pf-reg",
            "--pf-reg2",
            "--pf-maxnorm2",
            "--pf-zoh-ridge",
            "--pf-zoh-ridge2",
            "--pf-gram-halflife",
            "--pf-regime-kmax",
            "--pf-fx1",
            "--pf-fx2",
            "--pf-dmmodes1",
            "--pf-n-prior",
            "--pf-wl-switch-decay",
        ],
        "env_vars": [
            "CACAO_PF_BLOCKSIZE",
            "CACAO_PF_ZOH_RIDGE",
            "CACAO_PF_GRAM_HALFLIFE",
            "CACAO_PF_DM_KERNEL",
            "CACAO_PF_WL_LAYERS",
            "CACAO_PF_DMMODES",
            "CACAO_PF_N_PRIOR",
            "CACAO_PF_WL_SWITCH_DECAY",
            "CACAO_PF_REGIME_KMAX",
            "CACAO_PF_REGIME_KAPPA",
            "CACAO_PF_REGIME_BW",
            "CACAO_PF_REGIME_RLIM",
            "CACAO_PF_DIFF_NMODE",
            "CACAO_PF_DIFF_ORDER",
            "CACAO_PF_DIFF_REG",
            "CACAO_PF_DIFF_MAXDCGAIN",
        ],
        "fps_refs": [
            ("cacao", "mkEOFPF", ".PForder"),
            ("cacao", "mkEOFPF", ".diagorder"),
            ("cacao", "mkEOFPF", ".blocksize"),
            ("cacao", "mkEOFPF", ".PFlatency"),
            ("cacao", "mkEOFPF", ".NBtrain"),
            ("cacao", "mkEOFPF", ".minsamples"),
            ("cacao", "mkEOFPF", ".reglambda"),
            ("cacao", "mkEOFPF", ".zoh_ridge"),
            ("cacao", "mkEOFPF", ".gram_halflife"),
            ("cacao", "mkEOFPF", ".n_prior"),
            ("cacao", "mkEOFPF", ".wl_switch_decay"),
            ("cacao", "mkEOFPF", ".regime_kmax"),
            ("cacao", "mkEOFPF", ".dm_kernel"),
            ("cacao", "mkEOFPF", ".diff_nmode"),
            ("cacao", "mkEOFPF", ".out.var_red_oos_pct"),
            ("cacao", "mkEOFPF", ".out.overfit_ratio"),
            ("cacao", "applyEOFPF", ".nthreads"),
        ],
        "sources": [
            ("cacao", "AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_mkEOFPF.c"),
            ("cacao", "AOloopControl_PredictiveControl/eoflin_phys.c"),
            ("cacao", "AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_applyEOFPF.c"),
        ],
        "tests": ["test_15_unified_eof_windlayers.py", "test_18_multirate_dm.py", "ao3k_phases1to5_bench.py"],
        "metrics": [
            "Real AO3k cold start -3,070% -> +69.9% VR; live +60 deg wind switch: 6.16x lower Stg1 WFE (8.3x post-switch); FX cuts ringing Q_vw 26.4x",
            "Faint-star m=10 live GPU WFS rate reduction (1000 -> 250 Hz): Stage-1 H-band Strehl climbs 68.2% -> 80.2% (80.4% with Multi-Rate DM) vs best integrator 50.7% @ 500 Hz",
            "Operates strictly in the fixed outer modal basis; serves as the mandatory linear anchor for Cascaded Online Self-Learning (SELFLEARN) and Multi-Rate DM Pacing (MRDM)",
        ],
        "related_reports": ["control_architecture_synthesis", "control_implementation_plan", "predictive_control_report"],
    },
    {
        "code": "SELFLEARN",
        "name": "Cascaded Online Self-Learning Residual Refiner",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": (
            "Cascaded Global Online Adaptive Filter (single-model RLS) and Clustered "
            "State-Dependent Self-Learning (libgric) on top of Fixed-Basis Block-EOF."
        ),
        "details": [
            "Runs strictly as a bounded residual refiner cascaded on top of Fixed-Basis Block-EOF "
            "(`u_total = u_EOF + delta_u_global + delta_u_cluster`) inside "
            "`cacao-fpsexec-cacaopc-selflearn`. Layer 1 (`SL/GLOBAL`, Global Online Adaptive Filter) "
            "learns a single continuously updated per-mode RLS residual model shared across all "
            "operating states; Layer 2 (`SL/CLUST`, Clustered State-Dependent Self-Learning) uses "
            "online `libgric` clustering (`K <= 12` state clusters) to track regime-dependent "
            "nonlinear optical-gain distortion (unmodulated PyWFS) and changing vibrations without "
            "forgetting prior regimes.",
            "Every residual layer is guarded by an independent causal James-Stein shrinkage gate "
            "computed from rolling out-of-sample prediction error. On the 40 nm pure white-noise "
            "null test, both gates close to 0.00 / 0.00, leaking only 1.43 nm RMS DM noise "
            "(1.000x null amplification) — in stark contrast to standalone self-learning without "
            "Block-EOF, which degrades pure turbulence (33.5 vs 19.2 nm) and leaks 18.35 nm "
            "(1.10x noise amplification). Must remain in the fixed outer modal basis.",
        ],
        "units": ["cacao-fpsexec-cacaopc-selflearn", "selflearn_core.c", "libgric"],
        "variants": [
            {
                "code": "SL/GLOBAL",
                "summary": (
                    "Global Online Adaptive Filter (single-model K=1 RLS + causal Stein gate) "
                    "cascaded on Block-EOF for fast tracking of global gain drift and shared dynamics."
                ),
                "flags": ["--predictive", "--pf-mode"],
            },
            {
                "code": "SL/CLUST",
                "summary": (
                    "Clustered State-Dependent Self-Learning (libgric K<=12 clusters + per-cluster "
                    "RLS + causal Stein gates) cascaded on top of Global Online Adaptive Filter."
                ),
                "flags": ["--predictive", "--pf-mode"],
            },
        ],
        "requires": ["RM", "PSOL", "EOF"],
        "optional_requires": ["OG/POKE", "2WFS/LIVE", "WIND"],
        "feedback_from": [],
        "excludes": [
            {
                "code": "SELFLEARN",
                "reason": (
                    "Do NOT run self-learning standalone (without Block-EOF): standalone RLS leaks "
                    "18.35 nm (1.10x) on pure white noise and degrades pure turbulence (33.5 vs 19.2 nm). "
                    "Always cascade SELFLEARN on Fixed-Basis Block-EOF and keep inner CMODES basis "
                    "rotations strictly decoupled inside modalfilter."
                ),
            }
        ],
        "cli_flags": ["--predictive", "--pf-mode"],
        "env_vars": [
            "CACAO_SELFLEARN_ENABLE",
            "CACAO_SELFLEARN_MODES",
            "CACAO_SELFLEARN_KMAX",
            "CACAO_SELFLEARN_KEYMODE",
            "CACAO_SELFLEARN_QSHARED",
            "CACAO_SELFLEARN_RLIM",
            "CACAO_SELFLEARN_MAX_WFS_GAIN",
            "CACAO_SELFLEARN_LAM0",
            "CACAO_SELFLEARN_LAM1",
            "CACAO_SELFLEARN_MAX_TWEAK",
            "CACAO_SELFLEARN_NWARMUP",
            "CACAO_SELFLEARN_KEYWARMUP",
            "CACAO_SELFLEARN_NL_MODE",
            "CACAO_PF_MODE",
            "CACAO_PF_BLOCKSIZE",
            "CACAO_PF_ORDER",
        ],
        "fps_refs": [
            ("cacao", "selflearn", ".inbasePF"),
            ("cacao", "selflearn", ".nl_mode"),
            ("cacao", "selflearn", ".key_mode"),
            ("cacao", "selflearn", ".NBmodeMax"),
            ("cacao", "selflearn", ".kmax"),
            ("cacao", "selflearn", ".rlim"),
            ("cacao", "selflearn", ".lam0"),
            ("cacao", "selflearn", ".lam1"),
            ("cacao", "selflearn", ".gamma0"),
            ("cacao", "selflearn", ".gamma1"),
            ("cacao", "selflearn", ".gate_eta"),
            ("cacao", "selflearn", ".max_wfs_gain"),
            ("cacao", "selflearn", ".max_tweak"),
            ("cacao", "selflearn", ".shadow"),
            ("cacao", "selflearn", ".enable_l0"),
            ("cacao", "selflearn", ".enable_l1"),
            ("cacao", "selflearn", ".apply_gain"),
            ("cacao", "selflearn", ".out.alpha_l0"),
            ("cacao", "selflearn", ".out.alpha_l1"),
        ],
        "sources": [
            ("cacao", "AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_selflearn.c"),
            ("cacao", "AOloopControl_PredictiveControl/selflearn_core.c"),
        ],
        "tests": ["test_17_selflearn.py", "Offline 7-regime + white-noise null + RT CPU benchmark"],
        "metrics": [
            "Unmodulated PyWFS residual: 16.16 -> 10.27 nm (-36.4% vs Fixed EOF); Combined OG+Vib stress: 33.46 -> 27.06 nm (-19.1%)",
            "Pure 40 nm white-noise null safety: 1.43 nm DM leakage (1.000x, Stein gates 0.00/0.00) vs 18.35 nm (1.10x) standalone",
            "Full decoupled RT CPU budget: 88.9 us @ 128 modes (17.8% of 2 kHz) and 113.9 us @ 256 modes (22.8%)",
        ],
        "related_reports": ["control_architecture_synthesis", "control_implementation_plan", "predictive_control_report"],
    },
    {
        "code": "MRDM",
        "name": "Multi-Rate DM Command Pacing & Slow-WFS Trajectory",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1"],
        "summary": (
            "Drives DM commands at a user-specified hardware-dependent rate f_DM (smooth centered "
            "linear ramps) even when a faint-star WFS slows to 200-500 Hz, sitting upstream of DMch2disp and dmpreshaper."
        ),
        "details": [
            "Decouples the DM command rate f_DM (hardware-dependent, explicitly supplied by the user "
            "— e.g. 1 kHz on AO3k ALPAO 64x64 or 2-4 kHz on fast MEMS DMs) from a slower faint-star "
            "WFS frame rate (200-500 Hz) via three coordinated C upgrades: (1) a zero-DC temporal-difference "
            "velocity predictor (`EOF/VEL`) inside `mkEOFPF`/`applyEOFPF` with exact Cholesky-trace "
            "James-Stein shrinkage that prevents noise-driven sawtooth ramps; (2) zero-latency "
            "j=0 waking `cacao-fpsexec-mvalpacer` emitting centered zero-mean linear-ramp sub-steps "
            "(`K_sub = round(f_DM / f_WFS)`, `0.000` fr added lag) upstream of `mvalC2dm -> DMch2disp -> dmpreshaper`; "
            "and (3) exact exposure-averaged ramp PSOL (`+0.5*alpha*(1-alpha)*(v_old - v_new)`) in "
            "`modalfilter.c` with dual-writer suppression (`PF.mr_pacer_out`).",
            "Verified across 23 live GPU `cacaosim` runs on AO3k (`f_DM = 1 kHz`): slowing Stage-1 WFS from 1000 Hz to "
            "250 Hz at m=10 under predictive control boosts Stage-1 H-band Strehl from 68.2% to "
            "80.4% (vs best integrator 50.7% @ 500 Hz) and full 2-stage H-band Strehl to 86.9% "
            "(94.0 nm, 9.19e-5 coronagraph contrast), while cutting downstream `dmpreshaper` "
            "stroke 18-40%, HF OPD ripple -35%, and ALPAO 1 kHz plate-band energy -40% with zero "
            "actuator clips. Subaru 4-spider island-petaling imposes a physical rate floor near "
            "~250 Hz at 0.6\" seeing.",
        ],
        "units": [
            "cacao-fpsexec-mvalpacer",
            "modalfilter (exact ramp PSOL + aolN_modevalDM_traj)",
            "mkEOFPF / applyEOFPF (EOF/VEL zero-DC velocity)",
        ],
        "variants": [
            {
                "code": "DM/MR",
                "summary": (
                    "Multi-rate centered linear-ramp DM command pacer (`mvalpacer`) driven at a "
                    "user-specified hardware-dependent rate `f_DM` upstream of `DMch2disp -> dmpreshaper` "
                    "with zero-latency j=0 wake."
                ),
                "flags": ["--mr-dm1", "--mr-substeps", "--mr-vel-gain", "--mr-vel-reg-mult"],
            },
            {
                "code": "EOF/VEL",
                "summary": (
                    "Zero-DC temporal-difference velocity solver with exact Cholesky-trace "
                    "James-Stein shrinkage inside `mkEOFPF` / `applyEOFPF`."
                ),
                "flags": ["--mr-dm1", "--mr-vel-gain", "--mr-vel-reg-mult"],
            },
            {
                "code": "WFS/SLOW",
                "summary": (
                    "Faint-star WFS frame-rate reduction (1000 -> 250-500 Hz) with camera "
                    "dark-pedestal subtraction (`--wfs-dark-adu`) and low `WFSnormfloor`."
                ),
                "flags": ["--wfs1-rate", "--wfs-dark-adu", "--star-mag"],
            },
        ],
        "requires": ["RM", "PSOL", "EOF"],
        "optional_requires": ["PRESH", "3DRM/FACT", "WIND"],
        "feedback_from": [],
        "excludes": [
            {
                "code": "MRDM",
                "reason": (
                    "Signal-flow order rule: `mvalpacer` MUST sit upstream of `mvalC2dm -> "
                    "DMch2disp -> dmpreshaper -> DM` (never downstream of the plate pre-shaper). "
                    "Avoid slowing Stage-1 WFS below ~250 Hz at 0.6\" seeing on Subaru's 4-spider "
                    "pupil where island-effect petaling dominates."
                ),
            }
        ],
        "cli_flags": [
            "--wfs1-rate",
            "--mr-dm1",
            "--mr-substeps",
            "--mr-vel-gain",
            "--mr-vel-reg-mult",
            "--wfs-dark-adu",
        ],
        "env_vars": [
            "CACAO_PF_MR_ENABLE",
            "CACAO_PF_MR_SUBSTEPS",
            "CACAO_PF_MR_VELGAIN",
            "CACAO_PF_MR_VEL_REG_MULT",
            "CACAO_PF_MR_PACER_OUT",
            "CACAO_WFS_DARK_ADU",
            "CACAO_WFS_DARKSUB",
            "CACAO_WFS_NORMFLOOR",
        ],
        "fps_refs": [],
        "sources": [
            ("cacao", "AOloopControl_DM/AOloopControl_DM_mvalpacer.c"),
            ("cacao", "AOloopControl/modalfilter.c"),
            ("cacao", "AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_mkEOFPF.c"),
            ("cacao", "AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_applyEOFPF.c"),
        ],
        "tests": ["test_18_multirate_dm.py (3/3 passed)", "23-run live GPU cacaosim shootout"],
        "metrics": [
            "m=10 live GPU Stage 1 (1000 -> 250 Hz): H-Strehl 68.2% -> 80.4% (129.3 nm total, 108.7 nm SS) vs best integrator 50.7% @ 500 Hz",
            "Full 2-stage m=10 (Stg1 250 Hz MR + Stg2 2 kHz): 94.0 nm final WFE, 86.9% H-Strehl, 53.8% Vis Strehl, 9.19e-5 coro 3-10 l/D",
            "m=6 250 Hz 2x2 ablation (MR + 2 kHz Pre-Shaper): -35% HF OPD ripple, -40% 1 kHz plate band, -18..40% pre-shaper stroke, 0 clips, 0.000 fr added lag",
        ],
        "related_reports": ["control_architecture_synthesis", "control_implementation_plan", "dm64_dyn_rm_calib", "predictive_control_report"],
    },
    # ------------------------------------------------------------------
    # Diagnostics & Post-Loop Analysis
    # ------------------------------------------------------------------
    {
        "code": "WHITE",
        "name": "Closed-Loop Whiteness & Predictability Monitor",
        "role": "analysis",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Lag >= ceil(tau) residual whiteness, cross-mode coupling, ZPO alarm & OOS EOF overfit.",
        "details": [
            "An optimal linear predictor leaves an `MA(d-1)` innovation whose autocorrelation and "
            "WFS-DM cross-covariance vanish at all lags `k >= ceil(tau)`. Standalone "
            "`cacao-fpsexec-modalwhite` scores `Q_vw` (temporal whiteness), `Q_xmode` (cross-mode "
            "coupling), `Q_wu_lo20` (ZPO wind-up alarm), and `recov_var_pct`.",
            "Paired with strict out-of-sample metrics inside `mkEOFPF` (`.out.var_red_oos_pct`, "
            "`.out.overfit_ratio`) and fixed 4-point white-noise statistics in `modalCTRL_stats.c`.",
        ],
        "units": ["cacao-fpsexec-modalwhite", "modalCTRL_stats.c", "mkEOFPF (.out.*_oos)"],
        "variants": [
            {
                "code": "WHITE/RT",
                "summary": "Real-time async whiteness & ZPO fightback monitor (`modalwhite`).",
                "flags": ["--modalwhite"],
            },
            {
                "code": "WHITE/OOS",
                "summary": "Built-in strict out-of-sample EOF variance reduction & overfit ratio.",
                "flags": ["--predictive", "--pf-mode"],
            },
        ],
        "requires": ["PSOL"],
        "optional_requires": ["PF/AR", "EOF"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--modalwhite"],
        "env_vars": [],
        "fps_refs": [
            ("cacao", "modalwhite", ".latency_fr"),
            ("cacao", "modalwhite", ".NBwin"),
            ("cacao", "modalwhite", ".out.Q_vw_b0"),
            ("cacao", "modalwhite", ".out.Q_xmode_b0"),
            ("cacao", "modalwhite", ".out.Q_wu_lo20"),
            ("cacao", "modalwhite", ".out.recov_wfe_nm"),
            ("cacao", "modalwhite", ".out.alert_flags"),
        ],
        "sources": [
            ("cacao", "AOloopControl/modalwhite.c"),
            ("cacao", "AOloopControl/modalCTRL_stats.c"),
        ],
        "tests": ["test_11_whiteness_and_zpo.py", "ao3k_phases1to5_bench.py"],
        "metrics": [
            "Catches ZPO ringing (>8-10x) & EOF overfit (1.57); live AO3k Stg2 Q_vw cut 2.5-14.5x",
            "40 nm pure white-noise null safety test: Cascaded Self-Learning 1.43 nm (1.000x) vs Standalone 18.35 nm (1.10x)",
        ],
        "related_reports": ["control_architecture_synthesis", "predictive_control_report"],
    },
    {
        "code": "TLM",
        "name": "Telemetry Sync, Gain Optimization & Polychromatic PSFR",
        "role": "analysis",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Native C telemetry indexing/sync, PCA/CCA, modal PSD/ETF gain opt & PSF reconstruction.",
        "details": [
            "Processes saved multi-rate FITS telemetry cubes (`--save-telemetry standard|speckle|truth`) "
            "in pure C via `milk-mltools`: timebase indexing and synchronization (`mlt-tlm*`), "
            "empirical transfer-function modal gain optimization (`mlt-aoopt`), and polychromatic "
            "PSF reconstruction (`mlt-psfrecon`).",
        ],
        "units": [
            "milk-fpsexec-mlt-tlmsync",
            "milk-fpsexec-mlt-aoopt",
            "milk-fpsexec-mlt-psfrecon",
        ],
        "variants": [
            {
                "code": "TLM/SYNC",
                "summary": "Multi-stream FITS telemetry indexing, sync, PCA/CCA, and latency check.",
                "flags": ["--save-telemetry", "--telemetry-dir", "--keep-telemetry"],
            },
            {
                "code": "TLM/OPT",
                "summary": "Modal PSD & error-transfer-function gain optimization (`mlt.aoopt`).",
                "flags": ["--no-tlm-analysis"],
            },
            {
                "code": "TLM/PSFR",
                "summary": "Polychromatic focal-plane PSF reconstruction (`mlt.psfr`).",
                "flags": ["--psf-navg"],
            },
        ],
        "requires": ["INT"],
        "optional_requires": ["PSOL"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--save-telemetry",
            "--telemetry-dir",
            "--keep-telemetry",
            "--psf-navg",
            "--no-tlm-analysis",
        ],
        "env_vars": [],
        "fps_refs": [],
        "sources": [
            ("milk-mltools", "mltools/tlm_sync_unit.c"),
            ("milk-mltools", "mltools/ao_opt_unit.c"),
            ("milk-mltools", "mltools/psf_recon_unit.c"),
        ],
        "tests": ["test_mltools_e2e.py (11/11 passed)"],
        "metrics": ["Zero-Python C telemetry analysis suite across all standard/speckle/truth runs"],
        "related_reports": ["calib_2wfs1dm_report"],
    },
    {
        "code": "2WFS/POST",
        "name": "Post-Loop 2WFS1DM Calibration Audit",
        "role": "analysis",
        "status": "verified",
        "stages": ["2stg"],
        "summary": "Offline 2WFS1DM system-identification report cross-checked against on-sky selfRM.",
        "details": [
            "Runs `milk-mlt-calib2wfs1dm` (`mlt-sysid` `ivdiff`) over full recorded closed-loop "
            "telemetry after science integration to validate `Mab`, `Mdb` (Stage-2 optical gain), "
            "`Mda_virt` (DM2->DM1 offload), bootstrap standard errors, and health-gate status "
            "directly against `SRM` (`selfRM`).",
        ],
        "units": ["milk-mlt-calib2wfs1dm", "milk-fpsexec-mlt-sysid"],
        "variants": [
            {
                "code": "2WFS/POST",
                "summary": "Post-run 2-WFS + 1-DM audit (auto-promotes `--save-telemetry standard`).",
                "flags": ["--calib-2wfs1dm", "--sysid-modes", "--sysid-whiten-order"],
            },
        ],
        "requires": ["TLM", "RM", "PSOL"],
        "optional_requires": ["3DRM/FACT", "SRM"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--calib-2wfs1dm", "--sysid-modes", "--sysid-whiten-order"],
        "env_vars": [],
        "fps_refs": [],
        "sources": [
            ("milk-mltools", "mltools/scripts/milk-mlt-calib2wfs1dm"),
            ("milk-mltools", "mltools/sysid_iv.c"),
        ],
        "tests": ["test_07_calib_2wfs1dm.py", "test_14_calib2wfs1dm_live.py"],
        "metrics": ["Cross-regime parity across Integrator, AR, Block-EOF, 3 l/D & 0 l/D, mH=6/8"],
        "related_reports": ["calib_2wfs1dm_report"],
    },
    # ------------------------------------------------------------------
    # Simulation Physics Algorithms
    # ------------------------------------------------------------------
    {
        "code": "SIM/PLATE",
        "name": "Coupled 64x64 Plate PDE DM & Polychromatic Bench",
        "role": "simulation",
        "status": "verified",
        "stages": ["stg1", "stg2", "stg3"],
        "summary": "GPU-fused polychromatic optical bench with calibrated ALPAO coupled plate PDE DM.",
        "details": [
            "Simulates full multi-stage Subaru AO3k + SCExAO + H-band Lyot coronagraph + LLOWFS "
            "optics at 8 kHz sub-stepping (`oversample=4`) with a calibrated 64x64 flexural + "
            "membrane plate PDE (`dyn_mode=plate`) matched to 20 kHz SCExAO interferometry.",
            "Drives both realistic plate cross-mode coupling (for `3DRM/P1`, `PRESH`, `PSOL/MIMO`) "
            "and modulated/unmodulated PyWFS optical-gain physics (for `OG/POKE`, `2WFS/LIVE`).",
        ],
        "units": ["cacaosim (csim_htsim / modular)", "cacaosim_dm_engine.c"],
        "variants": [
            {
                "code": "SIM/PLATE",
                "summary": "64x64 coupled flexural+membrane plate PDE DM (`[dm] dyn_mode = plate`).",
                "flags": ["--oversample"],
            },
            {
                "code": "SIM/FUSED",
                "summary": "Zero-hop fused GPU DAG engine (`csim_htsim`, lockstep calibration).",
                "flags": ["--bench-mode", "--wfstat-validate"],
            },
            {
                "code": "SIM/MOD",
                "summary": "Modular per-element FPS daemon topology.",
                "flags": ["--bench-mode", "--clock-skew-us"],
            },
        ],
        "requires": [],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--bench-mode",
            "--oversample",
            "--wfs1-mod-rad",
            "--wfs2-mod-rad",
            "--clock-skew-us",
            "--wfstat-validate",
        ],
        "env_vars": ["CACAO_HTSIM_UNIT", "CACAO_GPUINDEX", "CACAO_MVM_GPUINDEX"],
        "fps_refs": [("cacaosim", "htsim", ".oversample")],
        "sources": [("cacaosim", "src/cacaosim_dm_engine.c")],
        "tests": ["test_05_ao_web_report.py", "test_10_dmpreshaper.py"],
        "metrics": ["Matches 20 kHz LepICSaBL-E ALPAO 64x64 measurements; 52.5% peak plate cross-talk at 8 kHz"],
        "related_reports": ["dm_dynamics_report", "dm64_dyn_rm_calib"],
    },
    {
        "code": "SIM/WROT",
        "name": "Multi-Layer Turbulence & Phase-Continuous Wind Rotation",
        "role": "simulation",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Mauna Kea multi-layer atmosphere with live phase-continuous wind-direction switches.",
        "details": [
            "Generates frozen-flow and boiling multi-layer Mauna Kea phase screens via "
            "`atmturb_mkwfs` with live `FPFLAG_WRITERUN` `.wind_rot_deg` rotation: rotates "
            "`(vx_pix, vy_pix)` while shifting layer origins by `(v_old - v_new) * t_ref` so "
            "pupil wavefront phase remains 100% continuous across mid-run wind direction jumps.",
        ],
        "units": ["milk-fpsexec-atmturb-mkwfs"],
        "variants": [
            {
                "code": "SIM/TURB",
                "summary": "Steady multi-layer Mauna Kea frozen-flow + boiling turbulence.",
                "flags": ["--seeing", "--star-mag", "--phys-time"],
            },
            {
                "code": "SIM/WROT",
                "summary": "Live phase-continuous mid-run wind rotation stress test.",
                "flags": ["--wind-switch-sec", "--wind-switch-deg"],
            },
        ],
        "requires": [],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--seeing",
            "--star-mag",
            "--phys-time",
            "--wind-switch-sec",
            "--wind-switch-deg",
        ],
        "env_vars": [],
        "fps_refs": [("milkatmturb", "mkwfs", ".wind_rot_deg")],
        "sources": [
            ("AtmosphericTurbulenceSimul", "src/AtmosphericTurbulence/atmturb_wfs_stream.c"),
            ("AtmosphericTurbulenceSimul", "src/AtmosphericTurbulence/atmturb_mkwfs_FPS.c"),
        ],
        "tests": ["ao3k_phases1to5_bench.py (Exp 1 +60 deg switch)"],
        "metrics": ["Zero phase discontinuity on live +60 deg wind switch at t = 3.0 s"],
        "related_reports": [],
    },
    # ------------------------------------------------------------------
    # Research Queue (Planned — Inner Control Modes & Phase 6a)
    # ------------------------------------------------------------------
    {
        "code": "CMODES",
        "name": "Inner Control-Mode Optimization (On-the-Fly Rotation Matrix)",
        "role": "planned",
        "status": "planned",
        "stages": ["stg1", "stg2"],
        "summary": (
            "Noise-whitened inner modal rotation matrix Q and 16-mode AR(48) telescope "
            "vibration notch strictly decoupled inside modalfilter."
        ),
        "details": [
            "Continuously optimizes the inner closed-loop control modal basis via an orthogonal "
            "or noise-whitened rotation matrix `Q` (`WFS_rot = Q^T WFS`, `DM = Q DM_rot`) inside "
            "`modalfilter`, pairing rotated modes with optimal inner `(gain, leak)` (`CMODES/ROT`) "
            "and an optional 16-mode high-order `AR(48)` narrowband notch (`CMODES/NOTCH`) targeting "
            "10-150 Hz telescope and optical-bench structural vibrations.",
            "Strict Architectural Decoupling Rule: `Q` MUST remain strictly confined inside the "
            "inner `modalfilter` loop so the outer modal basis seen by `modevalOL`, Block-EOF, and "
            "Cascaded Self-Learning remains 100% invariant. At every atomic swap `Q_old -> Q_new`, "
            "the 48-frame inner AR history buffer is rotated in place (`H_new = (Q_new^T Q_old) H_old`), "
            "achieving 47.5 nm 100% bumpless swaps (vs 286.8 nm without history re-projection and "
            "213-367 nm catastrophic spikes if the basis is rotated underneath EOF/self-learning).",
        ],
        "units": [
            "modalfilter (inner Q rotation & AR(48) notch — planned)",
            "milk-fpsexec-mlt-cmodes (async covariance & Q solver — planned)",
        ],
        "variants": [
            {
                "code": "CMODES/ROT",
                "summary": (
                    "Noise-whitened on-the-fly inner modal rotation matrix Q inside modalfilter "
                    "with atomic basis swaps (leaves outer EOF/SELFLEARN basis 100% fixed)."
                ),
                "flags": [],
            },
            {
                "code": "CMODES/NOTCH",
                "summary": (
                    "Inner 16-mode narrowband AR(48) telescope-vibration notch with atomic "
                    "history re-projection `H_new = (Q_new^T Q_old) H_old` across basis swaps."
                ),
                "flags": [],
            },
        ],
        "requires": ["RM", "INT"],
        "optional_requires": ["MOPT", "PSOL", "EOF", "SELFLEARN"],
        "feedback_from": [],
        "excludes": [
            {
                "code": "CMODES",
                "reason": (
                    "NEVER rotate the outer modal basis underneath Block-EOF or Self-Learning "
                    "(causes 213-367 nm swap spikes and invalidates Gram/RLS memory), and NEVER "
                    "swap Q without re-projecting the inner AR(48) history buffer (286.8 nm spike "
                    "without re-projection vs 47.5 nm bumpless)."
                ),
            }
        ],
        "cli_flags": [],
        "env_vars": [],
        "fps_refs": [],
        "sources": [("cacao", "AOloopControl/modalfilter.c")],
        "tests": ["Offline 7-regime + live basis-swap + RT CPU timing benchmark (ready for C deployment)"],
        "metrics": [
            "Live mid-run basis swaps: 47.5 nm peak bumpless (vs 286.8 nm unrotated & 213-367 nm coupled EOF/selflearn)",
            "+30 nm narrowband telescope vibrations: 25.84 -> 22.22 nm (-14.0%); pure turb: 19.23 -> 18.17 nm",
            "Inner Q + AR(48) RT overhead: +2.4 us @ 128 modes (21.2 us total with Fixed EOF = 4.2% of 2 kHz)",
        ],
        "related_reports": ["control_architecture_synthesis", "control_implementation_plan"],
    },
    {
        "code": "HESS/CORO",
        "name": "SCExAO Real-Time Two-Channel WFS-to-PSF & Passive Control",
        "role": "planned",
        "status": "planned",
        "stages": ["stg2", "2stg"],
        "summary": "Unifies >2 kHz real-time PSFR, Strehl tracking & zero-probe 1-DM/2-DM Lyot dark-hole digging via a compact 2K+1 Two-Channel model on SCExAO's mod=0 PyWFS full Int frames.",
        "details": [
            "Strictly operates on SCExAO's close-packed `120x120` non-modulated PyWFS (`mod = 0`, full "
            "`1/sqrt(I_ref)` photon-whitened `Int` frames only; no modulated pyramid, no slopes). From "
            "the WFS PCA modal vector `a(t) in R^K`, each focal-plane pixel `u` is modeled as the "
            "incoherent sum of two squared affine channels (real + imaginary): "
            "`I(u, t) = [A0(u) + e_R(u)^T a(t)]^2 + [e_I(u)^T a(t)]^2` (`2K + 1` real parameters/px, "
            "guaranteed non-negative and Rank <= 2). Learned independently per pixel via Stage 1 Stein "
            "second-moment spectral initialization + Stage 2 Levenberg-Marquardt.",
            "Under realistic low+mid+high-order WFE (`0.5-10 l/D` AO residual + `10-28 l/D` Kolmogorov "
            "fitting tail, `sigma_tot = 0.40`, `10^5 ph/fr`, `K = 280`), end-to-end single-frame float32 "
            "CPU reconstruction runs in `0.30 ms/frame` (`3.34 kHz` — beating SCExAO's `2 kHz` loop rate!) "
            "with `core R^2 = 0.941`, `1.25-4 l/D R^2 = 0.916`, `4-8 l/D R^2 = 0.761`, and `SR MAE = 0.97 pp`. "
            "Full WFE breakdown scan (`sigma = 0.05-1.80 rad`, SR `99% -> 7%`) maps exact validity limits "
            "(`SR >= 70%` mid-halo/Lyot, `SR >= 40%` inner halo), while convex zero-probe `Eq. (7c)` digs "
            "real `3.0 l/D` Lyot dark holes `18.4x` (1-DM 1-sided) / `13.7x` (2-DM 2-sided) below DL in "
            "`2,000` passive frames/iter (`1 s @ 2 kHz`).",
        ],
        "units": ["algo/wfspsf_hessian", "scripts/studies/wfspsf_hessian (milk-mltools C port planned)"],
        "variants": [
            {
                "code": "HESS/2CH",
                "summary": "Flagship Global Two-Channel `(A0, e_R, e_I)` model (`2K + 1` params/px, Stage 1 Stein init + Stage 2 LM) on `mod=0` whitened `Int` PCA modes (`>3 kHz` real-time CPU inference, PSD Rank-2 `H_Omega`).",
                "flags": ["--save-telemetry"],
            },
            {
                "code": "HESS/GRIC",
                "summary": "GRIC-Clustered Local Two-Channel atlas (`libgric` in `d = 3-6` physical key space, gauge-shifted global-prior shrinkage, `1-NN` or Top-`m` intensity blend) extending validity to strong low-order, variable seeing & LWE petaling.",
                "flags": ["--save-telemetry"],
            },
            {
                "code": "HESS/STRUCT",
                "summary": "Multi-sensor structured quadratic fusion (`LLOWFS + unmod WFS1/2` radial energy bands, 43 features, scales to `K > 1000`).",
                "flags": ["--save-telemetry"],
            },
        ],
        "requires": ["PSOL", "TLM"],
        "optional_requires": ["ZPO"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--save-telemetry", "--psf-navg"],
        "env_vars": [],
        "fps_refs": [],
        "sources": [
            ("cacao-work", "algo/wfspsf_hessian/README.md"),
            ("cacao-work", "scripts/studies/wfspsf_hessian/two_channel.py"),
            ("cacao-work", "scripts/studies/wfspsf_hessian/gric_local.py"),
            ("cacao-work", "scripts/studies/wfspsf_hessian/scexao_optics.py"),
            ("cacao-work", "scripts/studies/wfspsf_hessian/experiments.py"),
        ],
        "tests": ["TP-6a (planned): live cacaosim SCExAO mod=0 Int Two-Channel real-time PSFR & Lyot DH passive nulling"],
        "metrics": [
            "Real-time CPU inference (Low+Mid+High WFE, sigma=0.40, 10^5 ph/fr, K=280): 0.30 ms/fr (3.34 kHz > 2 kHz SCExAO), core=0.941, 1.25-4=0.916, 4-8=0.761, SR MAE=0.97 pp",
            "WFE breakdown scan (sigma=0.05-1.80 rad, SR 99%->7%, K=200): ExAO sweet spot SR>=83% (1.25-4 R^2=0.90-0.94), mid-halo/Lyot break ~70% SR (0.60 rad), inner halo ~40% SR (1.00 rad)",
            "GRIC-local Two-Channel (libgric v1.0, 4.2 us lookup): +3.5-3.9 pp inner halo & -27-34% Strehl MAE at strong low-order breakdown (SR 25-33%), -30% SR MAE under variable seeing, 2.58 kHz CPU (1-NN @ K=280) / 2.93 kHz (Top-3 @ K=120)",
            "Two-Channel Eq.(7c) zero-probe Lyot DH (2,000 fr/it @ 10^4 ph/fr, static 8% amp + 0.15 rad phase): 1-DM 18.4x below DL (1-sided), 2-DM 13.7x below DL (2-sided)",
            "Real 30 s unmod AO3k+SCExAO (100-200 ms, 43-feat multi-sensor): R^2 = 0.95-0.96 Vis, 0.88-0.91 H-band (optical-debiased 0.94-0.99), 0.11-0.13 Lyot Coro (debiased 0.22-0.32)",
        ],
        "related_reports": ["wfspsf_hessian_report"],
    },
]


_STAGE_REQ_OVERRIDES: dict[str, dict[str, object]] = {
    "2WFS/LIVE": {"mode": "all", "stages": ["stg1", "stg2"]},
    "OFFL": {"mode": "all", "stages": ["stg1", "stg2"]},
    "2WFS/POST": {"mode": "all", "stages": ["stg1", "stg2"]},
    "ZPO": {"mode": "all", "stages": ["stg2", "stg3"]},
    "MRDM": {"mode": "all", "stages": ["stg1"]},
    "HESS/CORO": {"mode": "all", "stages": ["stg2"]},
}


def _compute_stage_req(entry: dict[str, object]) -> dict[str, object]:
    """Return explicit active-stage requirement {'mode': none|any|all, 'stages': [...]}."""
    code = str(entry["code"])
    if code in _STAGE_REQ_OVERRIDES:
        ov = _STAGE_REQ_OVERRIDES[code]
        return {"mode": str(ov["mode"]), "stages": list(ov["stages"])}  # type: ignore[arg-type]
    if str(entry.get("role")) == "simulation":
        return {"mode": "none", "stages": []}
    base_stages = [
        str(s) for s in (entry.get("stages") or []) if str(s) in ("stg1", "stg2", "stg3")
    ]
    if not base_stages:
        return {"mode": "none", "stages": []}
    mode = "all" if len(base_stages) == 1 else "any"
    return {"mode": mode, "stages": base_stages}


def build_algorithms_catalog() -> dict[str, object]:
    """Assemble and validate the AO algorithm catalog with reverse dependency maps."""
    entries: list[dict[str, object]] = []
    by_code: dict[str, dict[str, object]] = {}
    by_slug: dict[str, dict[str, object]] = {}

    for raw in ALGORITHMS_RAW:
        entry = dict(raw)
        code = str(entry["code"])
        slug = make_algo_slug(code)
        entry["slug"] = slug
        variants_out: list[dict[str, object]] = []
        for var in entry.get("variants") or []:
            if not isinstance(var, dict):
                continue
            vcopy = dict(var)
            vcopy["anchor"] = make_variant_anchor(str(vcopy["code"]))
            variants_out.append(vcopy)
        entry["variants"] = variants_out
        entry["stage_req"] = _compute_stage_req(entry)
        entry["enables"] = []
        entry["enables_optional"] = []
        entry["feeds_runtime"] = []
        entry["excludes_codes"] = []
        entries.append(entry)
        by_code[code] = entry
        by_slug[slug] = entry

    for entry in entries:
        src_code = str(entry["code"])
        for req_code in entry.get("requires") or []:
            if req_code not in by_code:
                raise ValueError(f"Unknown required code {req_code!r} in {src_code}")
            by_code[req_code]["enables"].append(src_code)  # type: ignore[union-attr]
        for opt_code in entry.get("optional_requires") or []:
            if opt_code not in by_code:
                raise ValueError(f"Unknown optional code {opt_code!r} in {src_code}")
            by_code[opt_code]["enables_optional"].append(src_code)  # type: ignore[union-attr]
        for fb_code in entry.get("feedback_from") or []:
            if fb_code not in by_code:
                raise ValueError(f"Unknown feedback code {fb_code!r} in {src_code}")
            by_code[fb_code]["feeds_runtime"].append(src_code)  # type: ignore[union-attr]
        for ex in entry.get("excludes") or []:
            if not isinstance(ex, dict):
                continue
            ex_code = str(ex.get("code") or "")
            if not ex_code or ex_code == src_code:
                continue
            if ex_code not in by_code:
                raise ValueError(f"Unknown excluded code {ex_code!r} in {src_code}")
            if ex_code not in entry["excludes_codes"]:  # type: ignore[operator]
                entry["excludes_codes"].append(ex_code)  # type: ignore[union-attr]
            rev_list = by_code[ex_code]["excludes_codes"]
            if src_code not in rev_list:  # type: ignore[operator]
                rev_list.append(src_code)  # type: ignore[union-attr]

    role_counts: dict[str, int] = {k: 0 for k in ALGO_ROLE_ORDER}
    total_variants = 0
    for entry in entries:
        rkey = str(entry["role"])
        role_counts[rkey] = role_counts.get(rkey, 0) + 1
        total_variants += len(entry.get("variants") or [])  # type: ignore[arg-type]

    return {
        "entries": entries,
        "by_code": by_code,
        "by_slug": by_slug,
        "role_order": ALGO_ROLE_ORDER,
        "roles": ALGO_ROLES,
        "matrix_columns": MATRIX_COLUMN_CODES,
        "pipeline_choices": build_pipeline_choices_catalog(),
        "counts": {
            "total": len(entries),
            "variants": total_variants,
            **role_counts,
        },
    }


# ----------------------------------------------------------------------
# Algorithmic-Choice Graph for the Interactive Pipeline Configurator
# (Choices represent AO algorithmic options, not 1-to-1 FPS binaries.)
# ----------------------------------------------------------------------
_RM_12 = ("RM/FAST", "RM/HAD")
_RM_ANY = ("RM/FAST", "RM/HAD", "RM/DIR")
_DYN_ANY = ("3DRM/DIAG", "3DRM/MIMO")
_LAG_ANY = ("MLAT", "3DRM/DIAG", "3DRM/MIMO")
_INT_ANY = ("INT/LEAK", "INT/MGAIN")
_PSOL_ANY = ("PSOL/2TAP", "PSOL/DIAG", "PSOL/MIMO")
_TWOWFS_ANY = ("2WFS/IV", "2WFS/W")

PIPELINE_CHOICES_RAW: list[dict[str, object]] = [
    # --- Simulation & Bench (Radio Choice Pairs) ---
    {
        "code": "SIM/FUSED",
        "name": "Fused GPU DAG (csim_htsim)",
        "role": "simulation",
        "zone": "sim_bench",
        "radio_group": "bench_mode",
        "stage_req": {"mode": "none", "stages": []},
        "req_clauses": [],
        "opt": [],
        "fb_in": [],
        "excl": ["SIM/MOD"],
        "doc_slug": "sim-plate",
        "doc_anchor": "opt-sim-fused",
    },
    {
        "code": "SIM/MOD",
        "name": "Modular Per-Element FPS Bench",
        "role": "simulation",
        "zone": "sim_bench",
        "radio_group": "bench_mode",
        "stage_req": {"mode": "none", "stages": []},
        "req_clauses": [],
        "opt": [],
        "fb_in": [],
        "excl": ["SIM/FUSED"],
        "doc_slug": "sim-plate",
        "doc_anchor": "opt-sim-mod",
    },
    {
        "code": "SIM/PLATE",
        "name": "64x64 Coupled Plate PDE DM",
        "role": "simulation",
        "zone": "sim_dm",
        "radio_group": "dm_phys",
        "stage_req": {"mode": "none", "stages": []},
        "req_clauses": [],
        "opt": [],
        "fb_in": [],
        "excl": ["SIM/IDEAL"],
        "doc_slug": "sim-plate",
        "doc_anchor": "opt-sim-plate",
    },
    {
        "code": "SIM/IDEAL",
        "name": "Ideal / Uncoupled DM",
        "role": "simulation",
        "zone": "sim_dm",
        "radio_group": "dm_phys",
        "stage_req": {"mode": "none", "stages": []},
        "req_clauses": [],
        "opt": [],
        "fb_in": [],
        "excl": ["SIM/PLATE"],
        "doc_slug": "sim-plate",
        "doc_anchor": "",
    },
    {
        "code": "SIM/TURB",
        "name": "Steady Mauna Kea Turbulence",
        "role": "simulation",
        "zone": "sim_atm",
        "radio_group": "atm_mode",
        "stage_req": {"mode": "none", "stages": []},
        "req_clauses": [],
        "opt": [],
        "fb_in": [],
        "excl": ["SIM/WROT"],
        "doc_slug": "sim-wrot",
        "doc_anchor": "opt-sim-turb",
    },
    {
        "code": "SIM/WROT",
        "name": "Multi-Regime Wind & Seeing / Live Switch",
        "role": "simulation",
        "zone": "sim_atm",
        "radio_group": "atm_mode",
        "stage_req": {"mode": "none", "stages": []},
        "req_clauses": [],
        "opt": [],
        "fb_in": [],
        "excl": ["SIM/TURB"],
        "doc_slug": "sim-wrot",
        "doc_anchor": "opt-sim-wrot",
    },
    {
        "code": "WFS/MOD",
        "name": "Modulated PyWFS (3 l/D)",
        "role": "simulation",
        "zone": "sim_wfs",
        "radio_group": "wfs_mod",
        "stage_req": {"mode": "none", "stages": []},
        "req_clauses": [],
        "opt": [],
        "fb_in": [],
        "excl": ["WFS/UNMOD"],
        "doc_slug": "sim-plate",
        "doc_anchor": "",
    },
    {
        "code": "WFS/UNMOD",
        "name": "Unmodulated PyWFS (0 l/D)",
        "role": "simulation",
        "zone": "sim_wfs",
        "radio_group": "wfs_mod",
        "stage_req": {"mode": "none", "stages": []},
        "req_clauses": [],
        "opt": [],
        "fb_in": [],
        "excl": ["WFS/MOD"],
        "doc_slug": "sim-plate",
        "doc_anchor": "",
    },
    {
        "code": "WFS/SLOW",
        "name": "Faint-Star Slow WFS (250-500 Hz)",
        "role": "simulation",
        "zone": "sim_rate",
        "stage_req": {"mode": "all", "stages": ["stg1"]},
        "req_clauses": [],
        "opt": [],
        "fb_in": [],
        "excl": [],
        "doc_slug": "mrdm",
        "doc_anchor": "opt-wfs-slow",
    },
    # --- Calibration: Offline ---
    {
        "code": "MLAT",
        "name": "Loop Latency Calibration",
        "role": "calibration",
        "zone": "calib_offline_base",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2", "stg3"]},
        "req_clauses": [],
        "opt": [],
        "fb_in": [],
        "excl": [],
        "doc_slug": "mlat",
        "doc_anchor": "",
    },
    {
        "code": "SRM",
        "name": "Self-RM Optical-Gain Reference",
        "role": "calibration",
        "zone": "calib_offline_base",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12)],
        "opt": ["WFS/UNMOD"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "srm",
        "doc_anchor": "",
    },
    {
        "code": "RM/FAST",
        "name": "Lockstep Step-and-Shoot RM",
        "role": "calibration",
        "zone": "calib_offline_rm",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["SIM/FUSED"]],
        "opt": [],
        "fb_in": [],
        "excl": ["RM/HAD"],
        "doc_slug": "rm",
        "doc_anchor": "opt-rm-fast",
    },
    {
        "code": "RM/HAD",
        "name": "RT Paced Hadamard RM",
        "role": "calibration",
        "zone": "calib_offline_rm",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["MLAT"]],
        "opt": [],
        "fb_in": [],
        "excl": ["RM/FAST"],
        "doc_slug": "rm",
        "doc_anchor": "opt-rm-had",
    },
    {
        "code": "RM/DIR",
        "name": "Direct Zernike RM (Stage 3)",
        "role": "calibration",
        "zone": "calib_offline_base",
        "stage_req": {"mode": "all", "stages": ["stg3"]},
        "req_clauses": [["SIM/FUSED", "MLAT"]],
        "opt": [],
        "fb_in": [],
        "excl": [],
        "doc_slug": "rm",
        "doc_anchor": "opt-rm-dir",
    },
    {
        "code": "3DRM/DIAG",
        "name": "3D Dynamic RM — Diagonal FIR",
        "role": "calibration",
        "zone": "calib_offline_3drm",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12)],
        "opt": [],
        "fb_in": [],
        "excl": ["3DRM/MIMO"],
        "doc_slug": "3drm-fact",
        "doc_anchor": "opt-3drm-diag",
    },
    {
        "code": "3DRM/MIMO",
        "name": "3D Dynamic RM — Cross-Mode MIMO",
        "role": "calibration",
        "zone": "calib_offline_3drm",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12)],
        "opt": ["SIM/PLATE"],
        "fb_in": [],
        "excl": ["3DRM/DIAG"],
        "doc_slug": "3drm-fact",
        "doc_anchor": "opt-3drm-mimo",
    },
    # --- Calibration: Online (In-Loop) ---
    {
        "code": "OG/POKE",
        "name": "Active DM-Poke IV Optical Gain",
        "role": "online_calib",
        "zone": "calib_online_og",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12), list(_INT_ANY), list(_LAG_ANY)],
        "opt": [*_DYN_ANY, "SRM", "WFS/UNMOD"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "og-poke",
        "doc_anchor": "opt-og-poke",
    },
    {
        "code": "2WFS/IV",
        "name": "Stage-2 Passive 2WFS1DM (2SLS)",
        "role": "online_calib",
        "zone": "calib_online_2wfs",
        "stage_req": {"mode": "all", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12), list(_INT_ANY)],
        "opt": [*_DYN_ANY, "SRM", "WFS/UNMOD"],
        "fb_in": [],
        "excl": ["2WFS/W"],
        "doc_slug": "2wfs-live",
        "doc_anchor": "opt-2wfs-iv",
    },
    {
        "code": "2WFS/W",
        "name": "Stage-2 Passive 2WFS1DM (AR Whiten)",
        "role": "online_calib",
        "zone": "calib_online_2wfs",
        "stage_req": {"mode": "all", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12), list(_INT_ANY)],
        "opt": [*_DYN_ANY, "SRM", "WFS/UNMOD"],
        "fb_in": [],
        "excl": ["2WFS/IV"],
        "doc_slug": "2wfs-live",
        "doc_anchor": "opt-2wfs-w",
    },
    {
        "code": "MOPT",
        "name": "Per-Mode Gain & Leak Autotuner",
        "role": "online_calib",
        "zone": "calib_online_adapt",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2", "stg3"]},
        "req_clauses": [list(_INT_ANY), list(_PSOL_ANY)],
        "opt": [*_DYN_ANY, "OG/POKE", *_TWOWFS_ANY],
        "fb_in": [],
        "excl": [],
        "doc_slug": "mopt",
        "doc_anchor": "",
    },
    {
        "code": "WIND",
        "name": "Live Wind Velocity & Altitude",
        "role": "online_calib",
        "zone": "calib_online_adapt",
        "stage_req": {"mode": "all", "stages": ["stg1"]},
        "req_clauses": [],
        "opt": [*_PSOL_ANY, "SIM/WROT"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "wind",
        "doc_anchor": "",
    },
    # --- Control ---
    {
        "code": "INT/LEAK",
        "name": "Uniform Leaky Integrator",
        "role": "loop_operation",
        "zone": "ctrl_int",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2", "stg3"]},
        "req_clauses": [list(_RM_ANY)],
        "opt": [],
        "fb_in": ["MOPT", "OG/POKE", *_TWOWFS_ANY],
        "excl": ["INT/MGAIN"],
        "doc_slug": "int",
        "doc_anchor": "opt-int-leak",
    },
    {
        "code": "INT/MGAIN",
        "name": "Power-Law Modal Gain Integrator",
        "role": "loop_operation",
        "zone": "ctrl_int",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2", "stg3"]},
        "req_clauses": [list(_RM_ANY)],
        "opt": [],
        "fb_in": ["MOPT", "OG/POKE", *_TWOWFS_ANY],
        "excl": ["INT/LEAK"],
        "doc_slug": "int",
        "doc_anchor": "opt-int-mgain",
    },
    {
        "code": "PSOL/2TAP",
        "name": "2-Tap Fractional Lag PSOL",
        "role": "loop_operation",
        "zone": "ctrl_psol",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2", "stg3"]},
        "req_clauses": [list(_INT_ANY), ["MLAT"]],
        "opt": [],
        "fb_in": ["OG/POKE", *_TWOWFS_ANY],
        "excl": ["PSOL/DIAG", "PSOL/MIMO"],
        "doc_slug": "psol",
        "doc_anchor": "opt-psol-2tap",
    },
    {
        "code": "PSOL/DIAG",
        "name": "Diagonal Causal FIR PSOL",
        "role": "loop_operation",
        "zone": "ctrl_psol",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_INT_ANY), list(_DYN_ANY)],
        "opt": [],
        "fb_in": ["OG/POKE", *_TWOWFS_ANY],
        "excl": ["PSOL/2TAP", "PSOL/MIMO"],
        "doc_slug": "psol",
        "doc_anchor": "opt-psol-diag",
    },
    {
        "code": "PSOL/MIMO",
        "name": "3D Cross-Mode MIMO PSOL",
        "role": "loop_operation",
        "zone": "ctrl_psol",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_INT_ANY), ["3DRM/MIMO"]],
        "opt": ["PRESH/4K"],
        "fb_in": ["OG/POKE", *_TWOWFS_ANY],
        "excl": ["PSOL/2TAP", "PSOL/DIAG"],
        "doc_slug": "psol",
        "doc_anchor": "opt-psol-mimo",
    },
    {
        "code": "PF/AR",
        "name": "Diagonal AR(P) Prediction",
        "role": "loop_operation",
        "zone": "ctrl_pred",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12), list(_PSOL_ANY)],
        "opt": ["OG/POKE", *_TWOWFS_ANY],
        "fb_in": [],
        "excl": ["EOF/BASE"],
        "doc_slug": "pf-ar",
        "doc_anchor": "opt-pf-ar",
    },
    {
        "code": "EOF/BASE",
        "name": "Cross-Mode Block-EOF",
        "role": "loop_operation",
        "zone": "ctrl_pred",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12), list(_PSOL_ANY)],
        "opt": ["OG/POKE", *_TWOWFS_ANY],
        "fb_in": [],
        "excl": ["PF/AR"],
        "doc_slug": "eof",
        "doc_anchor": "opt-eof-base",
    },
    {
        "code": "EOF/ZOH",
        "name": "ZOH-Centered Ridge",
        "role": "loop_operation",
        "zone": "ctrl_eof_ext",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["EOF/BASE"]],
        "opt": [],
        "fb_in": [],
        "excl": [],
        "doc_slug": "eof",
        "doc_anchor": "opt-eof-zoh",
    },
    {
        "code": "EOF/MEM",
        "name": "Extended Chunk-Gram Memory",
        "role": "loop_operation",
        "zone": "ctrl_eof_ext",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["EOF/BASE"]],
        "opt": [],
        "fb_in": [],
        "excl": [],
        "doc_slug": "eof",
        "doc_anchor": "opt-eof-mem",
    },
    {
        "code": "EOF/REG",
        "name": "Regime-Weighted Gram Library",
        "role": "loop_operation",
        "zone": "ctrl_eof_ext",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["EOF/BASE"]],
        "opt": [],
        "fb_in": [],
        "excl": [],
        "doc_slug": "eof",
        "doc_anchor": "opt-eof-reg",
    },
    {
        "code": "EOF/WIND",
        "name": "Wind Physics-Gram Prior",
        "role": "loop_operation",
        "zone": "ctrl_eof_ext",
        "stage_req": {"mode": "all", "stages": ["stg1"]},
        "req_clauses": [["EOF/BASE"], ["WIND"]],
        "opt": ["SIM/WROT"],
        "fb_in": [],
        "excl": ["EOF/FX"],
        "doc_slug": "eof",
        "doc_anchor": "opt-eof-wind",
    },
    {
        "code": "EOF/FX",
        "name": "Filtered-X DM Plant Coords",
        "role": "loop_operation",
        "zone": "ctrl_eof_ext",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["EOF/BASE"], list(_DYN_ANY)],
        "opt": ["SIM/PLATE"],
        "fb_in": [],
        "excl": ["EOF/WIND"],
        "doc_slug": "eof",
        "doc_anchor": "opt-eof-fx",
    },
    {
        "code": "SL/GLOBAL",
        "name": "Global Online Adaptive Filter (RLS)",
        "role": "loop_operation",
        "zone": "ctrl_selflearn",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["EOF/BASE"]],
        "opt": ["OG/POKE", *_TWOWFS_ANY, "WFS/UNMOD"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "selflearn",
        "doc_anchor": "opt-sl-global",
    },
    {
        "code": "SL/CLUST",
        "name": "Clustered Self-Learning (libgric)",
        "role": "loop_operation",
        "zone": "ctrl_selflearn",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["EOF/BASE"], ["SL/GLOBAL"]],
        "opt": ["OG/POKE", *_TWOWFS_ANY, "WFS/UNMOD"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "selflearn",
        "doc_anchor": "opt-sl-clust",
    },
    {
        "code": "CMODES/ROT",
        "name": "Inner Rotation Matrix Q (Whitened)",
        "role": "planned",
        "zone": "ctrl_cmodes",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_INT_ANY)],
        "opt": ["MOPT", "EOF/BASE", "SL/GLOBAL", "SL/CLUST"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "cmodes",
        "doc_anchor": "opt-cmodes-rot",
    },
    {
        "code": "CMODES/NOTCH",
        "name": "Inner 16-Mode AR(48) Vib Notch",
        "role": "planned",
        "zone": "ctrl_cmodes",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["CMODES/ROT"]],
        "opt": ["EOF/BASE"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "cmodes",
        "doc_anchor": "opt-cmodes-notch",
    },
    {
        "code": "DM/MR",
        "name": "Multi-Rate DM Pacing (user f_DM)",
        "role": "loop_operation",
        "zone": "ctrl_dm",
        "stage_req": {"mode": "all", "stages": ["stg1"]},
        "req_clauses": [["EOF/BASE"]],
        "opt": ["WFS/SLOW", "PRESH/4K", "EOF/WIND"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "mrdm",
        "doc_anchor": "opt-dm-mr",
    },
    {
        "code": "PRESH/4K",
        "name": "2-8 kHz DM Anti-Vib Pre-Shaper (K0-4)",
        "role": "loop_operation",
        "zone": "ctrl_dm",
        "stage_req": {"mode": "all", "stages": ["stg1"]},
        "req_clauses": [["SIM/PLATE"], ["3DRM/MIMO"]],
        "opt": ["DM/MR"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "presh",
        "doc_anchor": "opt-presh-4k",
    },
    {
        "code": "ZPO/FIX",
        "name": "Static WFS Zero-Point Offset",
        "role": "loop_operation",
        "zone": "ctrl_aux",
        "stage_req": {"mode": "all", "stages": ["stg2", "stg3"]},
        "req_clauses": [list(_RM_12), ["RM/DIR"], list(_INT_ANY)],
        "opt": [],
        "fb_in": [],
        "excl": ["ZPO/OG"],
        "doc_slug": "zpo",
        "doc_anchor": "opt-zpo-fix",
    },
    {
        "code": "ZPO/OG",
        "name": "Live OG-Scaled WFS ZPO",
        "role": "loop_operation",
        "zone": "ctrl_aux",
        "stage_req": {"mode": "all", "stages": ["stg2", "stg3"]},
        "req_clauses": [list(_RM_12), ["RM/DIR"], list(_INT_ANY), list(_TWOWFS_ANY)],
        "opt": ["WFS/UNMOD"],
        "fb_in": [],
        "excl": ["ZPO/FIX"],
        "doc_slug": "zpo",
        "doc_anchor": "opt-zpo-og",
    },
    {
        "code": "OFFL/2TO1",
        "name": "Blind DM2->DM1 Stroke Offload",
        "role": "loop_operation",
        "zone": "ctrl_aux",
        "stage_req": {"mode": "all", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_TWOWFS_ANY)],
        "opt": [],
        "fb_in": [],
        "excl": [],
        "doc_slug": "offl",
        "doc_anchor": "opt-offl-2to1",
    },
    # --- Diagnostics & Telemetry ---
    {
        "code": "WHITE/RT",
        "name": "RT Whiteness & ZPO Monitor",
        "role": "analysis",
        "zone": "diag",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2", "stg3"]},
        "req_clauses": [list(_INT_ANY), list(_LAG_ANY)],
        "opt": ["PF/AR", "EOF/BASE", "SL/GLOBAL", "SL/CLUST", "ZPO/FIX", "ZPO/OG"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "white",
        "doc_anchor": "opt-white-rt",
    },
    {
        "code": "WHITE/OOS",
        "name": "OOS EOF Overfit Guard",
        "role": "analysis",
        "zone": "diag",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["EOF/BASE"]],
        "opt": [],
        "fb_in": [],
        "excl": [],
        "doc_slug": "white",
        "doc_anchor": "opt-white-oos",
    },
    {
        "code": "TLM/SYNC",
        "name": "Telemetry Sync & PCA/CCA",
        "role": "analysis",
        "zone": "diag",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2", "stg3"]},
        "req_clauses": [list(_INT_ANY)],
        "opt": list(_PSOL_ANY),
        "fb_in": [],
        "excl": [],
        "doc_slug": "tlm",
        "doc_anchor": "opt-tlm-sync",
    },
    {
        "code": "TLM/OPT",
        "name": "Offline PSD/ETF Gain Opt",
        "role": "analysis",
        "zone": "diag",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2", "stg3"]},
        "req_clauses": [["TLM/SYNC"], ["MLAT", *_PSOL_ANY]],
        "opt": ["SRM"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "tlm",
        "doc_anchor": "opt-tlm-opt",
    },
    {
        "code": "TLM/PSFR",
        "name": "Polychromatic PSF Recon",
        "role": "analysis",
        "zone": "diag",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12), ["TLM/SYNC"]],
        "opt": ["SRM"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "tlm",
        "doc_anchor": "opt-tlm-psfr",
    },
    {
        "code": "2WFS/POST",
        "name": "Post-Loop 2WFS1DM Audit",
        "role": "analysis",
        "zone": "diag",
        "stage_req": {"mode": "all", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12), ["TLM/SYNC"]],
        "opt": [*_DYN_ANY, "SRM", "WFS/UNMOD"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "2wfs-post",
        "doc_anchor": "opt-2wfs-post",
    },
    {
        "code": "HESS/CORO",
        "name": "Coro WFS-to-PSF Hessian (Plan)",
        "role": "planned",
        "zone": "diag",
        "stage_req": {"mode": "all", "stages": ["stg2"]},
        "req_clauses": [list(_RM_12), ["TLM/SYNC"]],
        "opt": ["ZPO/FIX", "ZPO/OG", *_PSOL_ANY],
        "fb_in": [],
        "excl": [],
        "doc_slug": "hess-coro",
        "doc_anchor": "",
    },
]


def validate_pipeline_selection(
    stages: set[str] | list[str] | tuple[str, ...],
    selected: set[str] | list[str] | tuple[str, ...],
    pcat: dict[str, object] | None = None,
) -> list[str]:
    """Return a list of constraint-violation errors (empty list = exact valid simulation)."""
    cat = pcat if pcat is not None else build_pipeline_choices_catalog()
    by_code: dict[str, dict[str, object]] = cat["by_code"]  # type: ignore[assignment]
    st_set = set(stages)
    sel_set = set(selected)
    errors: list[str] = []

    radio_seen: dict[str, list[str]] = {}
    for code in sorted(sel_set):
        if code not in by_code:
            errors.append(f"Unknown choice code: {code}")
            continue
        node = by_code[code]
        rg = str(node.get("radio_group") or "")
        if rg:
            radio_seen.setdefault(rg, []).append(code)
        sr = node.get("stage_req") or {}
        if isinstance(sr, dict):
            mode = str(sr.get("mode") or "none")
            req_st = list(sr.get("stages") or [])
            if mode == "all" and not all(s in st_set for s in req_st):
                errors.append(f"{code} requires all stages {req_st} (active: {sorted(st_set)})")
            elif mode == "any" and req_st and not any(s in st_set for s in req_st):
                errors.append(f"{code} requires any stage in {req_st} (active: {sorted(st_set)})")
        for clause in node.get("req_clauses") or []:
            if clause and not any(r in sel_set for r in clause):
                errors.append(f"{code} requires one of {clause}")
        for ex in node.get("excl") or []:
            if ex in sel_set and code < ex:
                errors.append(f"Mutually exclusive choices both active: {code} and {ex}")

    all_radios = {
        str(n.get("radio_group"))
        for n in by_code.values()
        if str(n.get("radio_group") or "")
    }
    for rg in sorted(all_radios):
        chosen = radio_seen.get(rg, [])
        if len(chosen) != 1:
            errors.append(f"Simulation radio group {rg!r} must have 1 choice, got {chosen}")
    return errors


def build_pipeline_choices_catalog() -> dict[str, object]:
    """Assemble and validate the algorithmic-choice graph for the Pipeline Map."""
    items: list[dict[str, object]] = []
    by_code: dict[str, dict[str, object]] = {}

    for raw in PIPELINE_CHOICES_RAW:
        it = dict(raw)
        code = str(it["code"])
        it["req_clauses"] = [list(cl) for cl in (it.get("req_clauses") or [])]
        it["opt"] = list(it.get("opt") or [])
        it["fb_in"] = list(it.get("fb_in") or [])
        it["excl"] = list(it.get("excl") or [])
        it["radio_group"] = str(it.get("radio_group") or "")
        it["en"] = []
        it["en_opt"] = []
        it["fb_out"] = []
        slug = str(it["doc_slug"])
        anc = str(it.get("doc_anchor") or "")
        it["doc_href"] = f"./{slug}/index.html" + (f"#{anc}" if anc else "")
        items.append(it)
        by_code[code] = it

    for it in items:
        src = str(it["code"])
        for clause in it["req_clauses"]:  # type: ignore[union-attr]
            for rc in clause:
                if rc not in by_code:
                    raise ValueError(f"Unknown pipeline choice req {rc!r} in {src}")
                if src not in by_code[rc]["en"]:  # type: ignore[operator]
                    by_code[rc]["en"].append(src)  # type: ignore[union-attr]
        for oc in it["opt"]:  # type: ignore[union-attr]
            if oc not in by_code:
                raise ValueError(f"Unknown pipeline choice opt {oc!r} in {src}")
            if src not in by_code[oc]["en_opt"]:  # type: ignore[operator]
                by_code[oc]["en_opt"].append(src)  # type: ignore[union-attr]
        for fc in it["fb_in"]:  # type: ignore[union-attr]
            if fc not in by_code:
                raise ValueError(f"Unknown pipeline choice fb_in {fc!r} in {src}")
            if src not in by_code[fc]["fb_out"]:  # type: ignore[operator]
                by_code[fc]["fb_out"].append(src)  # type: ignore[union-attr]
        for xc in list(it["excl"]):  # type: ignore[arg-type]
            if xc not in by_code:
                raise ValueError(f"Unknown pipeline choice excl {xc!r} in {src}")
            if src not in by_code[xc]["excl"]:  # type: ignore[operator]
                by_code[xc]["excl"].append(src)  # type: ignore[union-attr]

    return {"items": items, "by_code": by_code}


DEFAULT_SIM_PIPELINE_PROFILE: dict[str, object] = {
    "slug": DEFAULT_SIMULATION_SLUG,
    "label": f"DEFAULT Simulation ({DEFAULT_SIMULATION_SLUG})",
    "stages": ["stg1", "stg2"],
    "codes": [
        "SIM/FUSED",
        "SIM/PLATE",
        "SIM/WROT",
        "WFS/UNMOD",
        "MLAT",
        "SRM",
        "RM/FAST",
        "3DRM/MIMO",
        "OG/POKE",
        "MOPT",
        "WIND",
        "INT/MGAIN",
        "PSOL/2TAP",
        "EOF/BASE",
        "EOF/ZOH",
        "EOF/MEM",
        "EOF/REG",
        "EOF/WIND",
        "SL/GLOBAL",
        "SL/CLUST",
        "PRESH/4K",
        "WHITE/RT",
        "WHITE/OOS",
        "TLM/SYNC",
        "TLM/OPT",
        "TLM/PSFR",
    ],
    "notes": (
        "Stage 1 (AO3k 1 kHz) + Stage 2 (SCExAO 2 kHz) + Stage 3 LLOWFS, "
        "30 s matched 3-regime warmup + 30 s science, unmodulated 0 l/D PyWFS with "
        "Nonlinear Fourier Cal-FFT-GN (R_null null-space regularizer), "
        "Coordinated Online ModalOpt + Parallel Residual-Integrator (PF.mode=1), "
        "Block-EOF(B=32, P=24) + ZOH ridge + Extended Gram Memory (EOF/MEM) + "
        "Multi-Anchor Regime Library (EOF/REG) + Wind prior + Stage-1 Online OG (OG/POKE) + "
        "Cascaded Nonlinear Self-Learning + 2 kHz DM1 Pre-Shaper + "
        "Vernier Petal Control + 1-Hz Vis TTM + AO188 ADC."
    ),
}

STAGE1_SIM_PIPELINE_PROFILE: dict[str, object] = {
    "slug": STAGE1_SIMULATION_SLUG,
    "label": f"STAGE 1 Simulation ({STAGE1_SIMULATION_SLUG})",
    "stages": ["stg1"],
    "codes": [
        "SIM/FUSED",
        "SIM/PLATE",
        "SIM/WROT",
        "WFS/UNMOD",
        "MLAT",
        "SRM",
        "RM/FAST",
        "3DRM/MIMO",
        "OG/POKE",
        "WIND",
        "INT/MGAIN",
        "PSOL/2TAP",
        "EOF/BASE",
        "EOF/ZOH",
        "EOF/MEM",
        "EOF/REG",
        "EOF/WIND",
        "SL/GLOBAL",
        "SL/CLUST",
        "PRESH/4K",
        "WHITE/RT",
        "WHITE/OOS",
        "TLM/SYNC",
        "TLM/OPT",
        "TLM/PSFR",
    ],
    "notes": (
        "Stage 1 only (AO3k 1 kHz, Stage 2 SCExAO & Stage 3 LLOWFS open), "
        "30 s matched 3-regime warmup + 30 s science, unmodulated 0 l/D PyWFS, "
        "Block-EOF(B=32, P=24) + ZOH ridge + Extended Gram Memory (EOF/MEM) + "
        "Multi-Anchor Regime Library (EOF/REG) + Wind prior + Stage-1 Online OG (OG/POKE) + "
        "Cascaded Nonlinear Self-Learning + 2 kHz DM1 Pre-Shaper + Passive Petal Control + AO188 ADC."
    ),
}


def _as_bool_flag(val: object, default: bool = False) -> bool:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val) != 0.0
    s = str(val).strip().lower()
    if s in ("0", "false", "off", "no", "none"):
        return False
    if s in ("1", "true", "on", "yes"):
        return True
    return default


def _as_float(val: object, default: float = 0.0) -> float:
    if val is None or val == "" or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def extract_pipeline_selection_from_sim(
    sim_dir: Path | None,
    meta: dict[str, object] | None = None,
    pcat: dict[str, object] | None = None,
    *,
    role: str = "DEFAULT",
) -> dict[str, object]:
    """Derive exact validated Options Map (stages, codes) from a staged simulation directory."""
    role_u = str(role or "DEFAULT").strip().upper()
    fallback_prof = (
        STAGE1_SIM_PIPELINE_PROFILE if role_u == "STAGE1" else DEFAULT_SIM_PIPELINE_PROFILE
    )
    fallback_slug = str(fallback_prof["slug"])
    slug = str((meta or {}).get("slug") or (sim_dir.name if sim_dir else fallback_slug))
    label_prefix = "STAGE 1 Simulation" if role_u == "STAGE1" else f"{role_u} Simulation"
    if sim_dir is None or not sim_dir.is_dir():
        return {
            "slug": slug,
            "label": f"{label_prefix} ({slug})",
            "stages": list(fallback_prof["stages"]),  # type: ignore[arg-type]
            "codes": list(fallback_prof["codes"]),  # type: ignore[arg-type]
            "notes": str(fallback_prof["notes"]),
        }

    ropts_raw = load_json_safe(sim_dir / "run_options.json")
    opts = (
        ropts_raw.get("options")
        if isinstance(ropts_raw.get("options"), dict)
        else ropts_raw
    )
    if not isinstance(opts, dict):
        opts = {}
    metrics_path = find_metrics_path(sim_dir)
    metrics = load_json_safe(metrics_path) if metrics_path is not None else {}
    pf_stats = load_json_safe(sim_dir / "pf_stats.json")
    sl_stats = load_json_safe(sim_dir / "selflearn_stats.json")
    mw_stats = load_json_safe(sim_dir / "modalwhite_stats.json")
    mr_stats = load_json_safe(sim_dir / "multirate_preshaper_stats.json")
    cal1 = load_json_safe(sim_dir / "calib_timings_stg1.json")

    if not opts and not metrics:
        return {
            "slug": slug,
            "label": f"{label_prefix} ({slug})",
            "stages": list(fallback_prof["stages"]),  # type: ignore[arg-type]
            "codes": list(fallback_prof["codes"]),  # type: ignore[arg-type]
            "notes": str(fallback_prof["notes"]),
        }

    repro = metrics.get("reproducibility") if isinstance(metrics.get("reproducibility"), dict) else {}
    run_cmd = str(repro.get("run_command") or "")
    pc = metrics.get("predictive_control") if isinstance(metrics.get("predictive_control"), dict) else {}
    cm = metrics.get("coronagraph_metrics") if isinstance(metrics.get("coronagraph_metrics"), dict) else {}
    lo = cm.get("llowfs") if isinstance(cm.get("llowfs"), dict) else {}
    c2d = metrics.get("calib_2wfs1dm") if isinstance(metrics.get("calib_2wfs1dm"), dict) else {}
    bench_path = find_bench_path(sim_dir)
    bench_sections = parse_bench_file(bench_path) if bench_path is not None else []

    # 1. Active AO stages
    stages: list[str] = ["stg1"]
    stg2_on = _as_bool_flag(opts.get("enable_stage2"), default=True)
    if stg2_on:
        stages.append("stg2")
    if "enable_lowfs" in opts:
        stg3_on = _as_bool_flag(opts.get("enable_lowfs"), default=True)
    elif "enabled_closed_loop" in lo:
        stg3_on = bool(lo.get("enabled_closed_loop"))
    else:
        stg3_on = "--no-lowfs" not in run_cmd
    if stg3_on:
        stages.append("stg3")

    codes: list[str] = []

    def _add(code: str) -> None:
        if code not in codes:
            codes.append(code)

    # 2. Simulation & Bench Setup
    bench_mode = str(opts.get("bench_mode") or "fused").strip().lower()
    _add("SIM/MOD" if bench_mode == "modular" else "SIM/FUSED")

    dm1_plate = True
    for sec in bench_sections:
        if str(sec.get("name", "")).startswith("dm.ao3k"):
            kv = sec.get("params") if isinstance(sec.get("params"), dict) else {}
            if "dyn_mode" in kv:
                dm1_plate = str(kv["dyn_mode"]).strip().strip('"').lower() == "plate"
            break
    _add("SIM/PLATE" if dm1_plate else "SIM/IDEAL")

    wind_switch = _as_float(opts.get("wind_switch_sec"), 0.0)
    regime_prof = str(opts.get("regime_profile") or "none").strip().lower()
    has_regime = regime_prof not in ("", "none") or (sim_dir / "regime_schedule.json").is_file()
    _add("SIM/WROT" if (wind_switch > 0.0 or has_regime) else "SIM/TURB")

    w1_mod = opts.get("wfs1_mod_rad")
    w2_mod = opts.get("wfs2_mod_rad")
    unmod = (w1_mod is not None and _as_float(w1_mod, 3.0) == 0.0) or (
        w2_mod is not None and _as_float(w2_mod, 3.0) == 0.0
    )
    _add("WFS/UNMOD" if unmod else "WFS/MOD")

    wfs1_rate = _as_float(opts.get("wfs1_rate"), 1000.0)
    if wfs1_rate > 0.0 and wfs1_rate < 1000.0:
        _add("WFS/SLOW")

    # 3. Offline Calibration
    _add("MLAT")
    if bench_mode == "modular" or "--no-fast-calib" in run_cmd:
        _add("RM/HAD")
    elif _as_bool_flag(opts.get("fast_calib"), default=True):
        _add("RM/FAST")
    elif _as_float(cal1.get("mlat_s"), -1.0) == 0.0:
        # --load-rm records USE_FAST_CALIB=0 while reloading a lockstep fused RM
        _add("RM/FAST")
    else:
        _add("RM/HAD")

    if stg3_on:
        _add("RM/DIR")

    if _as_bool_flag(opts.get("run_selfrm"), default=True):
        _add("SRM")

    presh_path = str(opts.get("dm1_preshaper") or "").strip()
    presh_stats_on = bool(
        isinstance(mr_stats.get("dmpreshaper01"), dict)
        and mr_stats["dmpreshaper01"].get("enabled")  # type: ignore[union-attr]
    )
    has_presh = bool(presh_path or presh_stats_on)
    dynpsol1 = str(opts.get("dynpsol1") or "").strip()
    dynpsol2 = str(opts.get("dynpsol2") or "").strip()
    has_3drm_mimo = has_presh or (bool(dynpsol1) and "diag" not in dynpsol1.lower())
    has_3drm_diag = (not has_3drm_mimo) and bool(dynpsol1 or dynpsol2)
    if has_3drm_mimo:
        _add("3DRM/MIMO")
    elif has_3drm_diag:
        _add("3DRM/DIAG")

    # 4. Core Integrator & PSOL
    mg_alpha = _as_float(opts.get("mgain_alpha"), 0.8)
    mg_floor = _as_float(opts.get("mgain_floor"), 0.1)
    _add("INT/MGAIN" if (mg_alpha > 0.0 or mg_floor < 1.0) else "INT/LEAK")

    if dynpsol1 and "diag" not in dynpsol1.lower():
        _add("PSOL/MIMO")
    elif dynpsol1 or dynpsol2:
        _add("PSOL/DIAG")
    else:
        _add("PSOL/2TAP")

    # 5. Online Calibration (In-Loop)
    if _as_bool_flag(opts.get("online_og1"), default=False):
        _add("OG/POKE")
    if _as_bool_flag(opts.get("modalopt"), default=False):
        _add("MOPT")
    live_2wfs_s = _as_float(opts.get("live_2wfs1dm_sec"), 0.0)
    if live_2wfs_s > 0.0 and stg2_on:
        c2_meth = str(c2d.get("method") or "ivdiff").lower()
        _add("2WFS/W" if "whiten" in c2_meth else "2WFS/IV")
    wind_on = _as_bool_flag(opts.get("windlayers1"), default=False)
    if wind_on:
        _add("WIND")

    # 6. Predictive Control & Cascaded Self-Learning
    pred_on = _as_bool_flag(opts.get("predictive"), default=bool(pc.get("enabled")))
    pf_mode = str(opts.get("pf_mode") or pc.get("pf_mode") or "ar").strip().lower()
    eof_on = pred_on and pf_mode == "eof"
    if eof_on:
        _add("EOF/BASE")
        zoh_raw = opts.get("pf_zoh_ridge")
        if zoh_raw is None or zoh_raw == "" or _as_bool_flag(zoh_raw, default=True):
            _add("EOF/ZOH")
        if (
            _as_float(opts.get("pf_gram_halflife"), 0.0) > 0.0
            or _as_float(pf_stats.get("pf_gram_halflife"), 0.0) > 0.0
        ):
            _add("EOF/MEM")
        s1_pf = pf_stats.get("stage1") if isinstance(pf_stats.get("stage1"), dict) else {}
        s2_pf = pf_stats.get("stage2") if isinstance(pf_stats.get("stage2"), dict) else {}
        if (
            _as_float(opts.get("pf_regime_kmax"), 0.0) > 0.0
            or _as_float(pf_stats.get("pf_regime_kmax"), 0.0) > 0.0
            or _as_float(s1_pf.get("regime_k"), 0.0) > 1.0
            or _as_float(s2_pf.get("regime_k"), 0.0) > 1.0
        ):
            _add("EOF/REG")
        fx_on = bool(
            opts.get("pf_fx1")
            or opts.get("pf_fx2")
            or _as_float(s1_pf.get("fx_active"), 0.0) > 0.0
            or _as_float(s2_pf.get("fx_active"), 0.0) > 0.0
        )
        phys_on = bool(_as_float(s1_pf.get("phys_active"), 0.0) > 0.0 or wind_on)
        if fx_on and (has_3drm_mimo or has_3drm_diag):
            _add("EOF/FX")
        elif phys_on and wind_on:
            _add("EOF/WIND")

        sl_on = _as_bool_flag(opts.get("selflearn"), default=bool(sl_stats.get("enabled")))
        if sl_on:
            _add("SL/GLOBAL")
            sl1 = sl_stats.get("stage1") if isinstance(sl_stats.get("stage1"), dict) else {}
            sl2 = sl_stats.get("stage2") if isinstance(sl_stats.get("stage2"), dict) else {}
            kmax = _as_float(opts.get("selflearn_kmax"), _as_float(sl_stats.get("kmax"), 0.0))
            if kmax > 0.0 or _as_float(sl1.get("gric_active"), 0.0) > 0.0 or _as_float(sl2.get("gric_active"), 0.0) > 0.0:
                _add("SL/CLUST")
    elif pred_on:
        _add("PF/AR")

    # 7. DM Control & Multi-Stage Actuation
    if eof_on and _as_bool_flag(opts.get("mr_dm1"), default=False):
        _add("DM/MR")
    if has_presh and dm1_plate and has_3drm_mimo:
        _add("PRESH/4K")
    if stg2_on and stg3_on:
        _add("ZPO/OG" if ("2WFS/IV" in codes or "2WFS/W" in codes) else "ZPO/FIX")

    # 8. Diagnostics & Telemetry
    if _as_bool_flag(opts.get("run_modalwhite"), default=bool(mw_stats.get("enabled"))):
        _add("WHITE/RT")
    if eof_on:
        s1_pf = pf_stats.get("stage1") if isinstance(pf_stats.get("stage1"), dict) else {}
        s2_pf = pf_stats.get("stage2") if isinstance(pf_stats.get("stage2"), dict) else {}
        if _as_float(s1_pf.get("rms_pred_oos"), 0.0) > 0.0 or _as_float(s2_pf.get("rms_pred_oos"), 0.0) > 0.0:
            _add("WHITE/OOS")

    tlm_mode = str(opts.get("save_telemetry") or repro.get("telemetry_mode") or "none").strip().lower()
    if tlm_mode not in ("", "none"):
        _add("TLM/SYNC")
        if _as_bool_flag(opts.get("run_tlm_analysis"), default=True):
            _add("TLM/OPT")
            _add("TLM/PSFR")
        if _as_bool_flag(opts.get("calib_2wfs1dm"), default=bool(c2d.get("enabled"))) and stg2_on:
            _add("2WFS/POST")

    # Order codes canonically to match PIPELINE_CHOICES_RAW and validate constraints
    cat = pcat if pcat is not None else build_pipeline_choices_catalog()
    order_idx = {str(it["code"]): i for i, it in enumerate(cat["items"])}  # type: ignore[arg-type]
    ordered_codes = sorted([c for c in codes if c in order_idx], key=lambda c: order_idx[c])
    errs = validate_pipeline_selection(stages, ordered_codes, pcat=cat)
    if errs:
        return {
            "slug": slug,
            "label": f"{label_prefix} ({slug})",
            "stages": list(fallback_prof["stages"]),  # type: ignore[arg-type]
            "codes": list(fallback_prof["codes"]),  # type: ignore[arg-type]
            "notes": str(fallback_prof["notes"]),
        }

    note_parts: list[str] = []
    if stg2_on and stg3_on:
        note_parts.append("3-Stage (AO3k + SCExAO + LLOWFS)")
    elif stg2_on:
        note_parts.append("2-Stage (AO3k + SCExAO, Stage-3 LLOWFS open)")
    else:
        note_parts.append("Stage 1 only (AO3k, Stage 2 & Stage 3 open)")
    note_parts.append("unmodulated 0 l/D PyWFS" if unmod else "modulated 3 l/D PyWFS")
    if eof_on:
        blk = int(_as_float(opts.get("pf_blocksize"), _as_float(pc.get("pf_blocksize"), 32)))
        ord_p = int(_as_float(opts.get("pf_order"), _as_float(pc.get("pf_order"), 24)))
        note_parts.append(f"Block-EOF(B={blk}, P={ord_p})")
    if "SL/CLUST" in ordered_codes:
        note_parts.append("Cascaded Self-Learning")
    if "PRESH/4K" in ordered_codes:
        note_parts.append("DM1 Pre-Shaper")
    if _as_bool_flag(opts.get("petal_ctrl"), default=False):
        vern_on = stg2_on and _as_bool_flag(opts.get("petal_vernier"), default=False)
        note_parts.append("Vernier Petal Control" if vern_on else "Passive Petal Control")
    vis_ttm = str(opts.get("vis_ttm_mode") or "").strip().lower()
    if stg2_on and vis_ttm and vis_ttm != "off":
        note_parts.append(f"Vis PyWFS TTM ({vis_ttm})")

    return {
        "slug": slug,
        "label": f"{label_prefix} ({slug})",
        "stages": stages,
        "codes": ordered_codes,
        "notes": " · ".join(note_parts),
    }


def resolve_option_anchor(
    kind: str,
    token: str,
    valid_anchors: set[str],
) -> str | None:
    """Return /reference/index.html anchor ID for a CLI flag, CACAO_* env var, or FPS ref."""
    if kind == "cli":
        cand = make_runner_opt_anchor(token)
        return cand if cand in valid_anchors else None
    if kind == "env":
        cand = make_cli_opt_anchor("cacaoloop-env", token)
        return cand if cand in valid_anchors else None
    if kind == "fps" and isinstance(token, tuple) and len(token) == 3:
        pkg, unit, kw = token
        cand = make_fps_opt_anchor(str(pkg), str(unit), str(kw))
        return cand if cand in valid_anchors else None
    return None
