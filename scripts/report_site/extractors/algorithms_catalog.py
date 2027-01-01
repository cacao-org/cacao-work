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
        "description": "Validated offline research prototypes slated for milk-mltools C deployment",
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
    "DM/BASIS",
    "3DRM/P1",
    "PRESH/CAL",
    "PRESH",
    "3DRM/P2",
    "3DRM/FACT",
    "LAG/2PT",
    "SRM",
    "PYWFS/FFT",
    "WFSBIAS",
    "INT",
    "PSOL",
    "EOF",
    "CMODES",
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
        "units": ["cacao-fpsexec-cacaopt-mlat", "cacao-fpsexec-cacaopt-mlatdecode"],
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
            ("cacao", "AOloopControl_perfTest/mlat.c"),
            ("cacao", "AOloopControl_perfTest/mlat_decode.c"),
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
        "summary": "Acquires Hadamard/direct static RM, harmonic slaving masks, and SVD modal CM (pairs with Track-B DM/BASIS).",
        "details": [
            "Takes a reference WFS image (`takeref`), probes zonal Hadamard or direct Zernike "
            "patterns (`RM`), applies multi-island-bridging spider trimming and harmonic slaving "
            "(`cacao-calib-maskslave`), and performs GPU SVD inversion (`compstrCM`) to build the "
            "Track-A WFS-orthogonal modal basis (`DMmodes`), WFS reconstructor (`CM`), and "
            "modal-to-DM projection matrices — or feeds directly into Track-B DM-orthogonal bases "
            "(`DM/BASIS`: `dm-fourier`/`dm-kl` + generic BFS petal pinning) for `PYWFS/FFT`.",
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
            "--dmmask-spider-thr",
            "--no-dmmask-cobs-slave",
            "--wfsmask-dilate",
        ],
        "env_vars": [
            "CACAO_SVDLIM",
            "CACAO_CPAMAX",
            "CACAO_RCPAMAX",
            "CACAO_DELTACPA",
            "CACAO_POKEAMPL",
            "CACAO_FAST_CALIB",
            "CACAO_NMODES_DIRECT",
            "CACAO_DMMASK_COBS_SLAVE",
            "CACAO_DMMASK_SPIDER_THR",
        ],
        "fps_refs": [],
        "sources": [
            ("cacao", "computeCalib/compute_straight_CM.c"),
            ("cacao", "pyramidWFStools/tools/cacao_calib_maskslave.c"),
            ("cacao-work", "benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk"),
        ],
        "tests": ["test_00_stack_sanity.py", "ao3k_phases1to5_calib.milk", "tests/test_19_cmodes.py"],
        "metrics": ["1,024+ controlled modes on Stage 1 (64x64) and 1,255 modes on Stage 2 (50x50)"],
        "related_reports": ["predictive_control_report", "calib_2wfs1dm_report"],
    },
    {
        "code": "DM/BASIS",
        "name": "DM-Orthogonal Control Bases & Automatic Petal Pinning",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Physics-clean DM-space Fourier/KL modal bases with automatic Voronoi island pinning/nulling and multi-island spider trimming.",
        "details": [
            "`cacao-fpsexec-cacaocc-mkdmmodes` (`computeCalib/mkdmmodes.c`) builds Track-B "
            "DM-orthogonal modal bases (`dm-fourier`, default in all 4 `DEFAULT*` presets under "
            "`--cm-basis auto` with `PYWFS/FFT`, and `dm-kl` Von Karman KL) alongside the legacy "
            "Track-A `wfs-orth` SVD basis (auto-interlocked for linear MVM). Decoupling outer modes "
            "from noisy empirical WFS singular vectors improves spatial localization, high-order "
            "ModalOpt leak ceilings (`alpha_max_hi=0.99`), and cross-mode EOF conditioning.",
            "Generic 4-neighbor BFS connected-components discovery on `.inpup` (up to 32 pupil "
            "islands) paired with exact isotropic separable Euclidean (Felzenszwalb-Huttenlocher "
            "L2^2) Voronoi dilation across spider shadows powers `.pin_petals` (pinning the K-1 "
            "TT-orthogonal canonical island-piston modes right after Tip/Tilt on Stage 1 while "
            "keeping all continuum modes 0.00% petal-free) and mutually exclusive `.null_petals`. "
            "`cacao-calib-maskslave` restricts spider-slaving trimming strictly to low-sensitivity "
            "actuators whose 3x3 neighborhood bridges >= 2 distinct pupil islands, preventing "
            "plate-DM neighbor-stroke clipping across spiders without creating cross-CO harmonic "
            "slaving cliffs on unobstructed rims.",
        ],
        "units": ["cacao-fpsexec-cacaocc-mkdmmodes", "cacao-calib-maskslave"],
        "variants": [
            {
                "code": "DM/BASIS-FOUR",
                "summary": "Track-B DM-orthogonal Fourier basis (`dm-fourier`, default under `PYWFS/FFT`) with Stage-1 `.pin_petals`.",
                "flags": ["--cm-basis", "--cm-pin-petals"],
            },
            {
                "code": "DM/BASIS-KL",
                "summary": "Track-B DM-orthogonal Von Karman KL basis (`dm-kl`) with canonical BFS island pinning/nulling.",
                "flags": ["--cm-basis", "--cm1-basis", "--cm2-basis"],
            },
            {
                "code": "DM/BASIS-WFS",
                "summary": "Track-A WFS-orthogonal SVD basis (`wfs-orth`, auto-selected for linear MVM loops).",
                "flags": ["--cm-basis"],
            },
        ],
        "requires": ["RM"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--cm-basis",
            "--cm1-basis",
            "--cm2-basis",
            "--cm-pin-petals",
            "--no-cm-pin-petals",
            "--dmmask-spider-thr",
            "--no-dmmask-cobs-slave",
        ],
        "env_vars": [
            "CACAO_CM_BASIS",
            "CACAO_CM_L0_DIAM",
            "CACAO_CM_NBMODE",
            "CACAO_CM_MODE_FRAC",
            "CACAO_CM_LAP_SIGMA",
            "CACAO_DMMASK_COBS_SLAVE",
            "CACAO_DMMASK_SPIDER_THR",
        ],
        "fps_refs": [],
        "sources": [
            ("cacao", "computeCalib/mkdmmodes.c"),
            ("cacao", "pyramidWFStools/tools/cacao_calib_maskslave.c"),
            ("cacao-work", "benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk"),
        ],
        "tests": ["tests/test_19_cmodes.py (19/19 passed: multi-geometry BFS & rotation-invariance tests)"],
        "metrics": [
            "0.00% petal leakage into continuum modes; canonical island-piston ordering invariant to BFS numbering & pupil rotation",
            "Multi-island-bridging spider trim spares CO-rim actuators and eliminates cross-CO Stage-2 phase-wrap nucleation",
            "Raises Stage-1 Track-B modalopt alpha_max_hi to 0.99 (+1.2% Vis SR, -8.6% 3-10 l/D contrast)",
        ],
        "related_reports": ["predictive_control_report"],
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
            ("cacao", "AOloopControl_acquireCalib/measure_dyn_resp_acq.c"),
            ("cacao", "AOloopControl_acquireCalib/measure_dyn_resp_io.c"),
            ("cacao", "AOloopControl_acquireCalib/measure_dyn_resp_util.c"),
            ("cacao-work", "scripts/studies/ao3k_phases1to5_calib.milk"),
        ],
        "tests": ["test_09_measdynresp.py"],
        "metrics": ["8 kHz (125 us), 1.76 us stroboscopic timing jitter, r = 0.99999, 52.5% peak cross-mode coupling resolved"],
        "related_reports": ["dm_preshaper_demo", "dm64_dyn_rm_calib", "dm_dynamics_report"],
    },
    {
        "code": "PRESH/CAL",
        "name": "DM Pre-Shaper & Zonal OPD-Space Kernel Synthesis",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1"],
        "summary": "Computes causal 2-8 kHz modal/per-actuator FIR pre-shapers plus S_STAT zonal MIMO OPD-space and A_FWD observer operators.",
        "details": [
            "Solves a Tikhonov-regularized causal FIR inversion of the Pass-1 3D response tensor "
            "(`H_raw` from `3DRM/P1` or focal-plane `DMPSF`) with two-sided finite-support Toeplitz "
            "WFS-exposure deconvolution (`deconv_exp=ON`), physical WFS/actuator energy weighting "
            "(`energy_weight=ON`), and exact unity DC-gain preservation across five kernel modes "
            "(`KMODE = 0..4`): modal MIMO (`0`), decoupled modal SISO (`1`), uniform broadcast "
            "SISO (`2`), per-actuator diagonal SISO (`3`), and per-actuator spatially-varying "
            "`(2R+1)x(2R+1)` local-stencil MIMO (`4`, `[N_nb, dmx*dmy, M_buf]`).",
            "`dmpreshaper_sstat.c` and `build-ao3k-zonal-preshaper.py` additionally synthesize the "
            "exact 5x5 biharmonic static OPD-to-force operator `S_STAT` (`dm01_preshaper_k4_sstat.fits`, "
            "active in all 4 `DEFAULT*` presets) and forward plate operator `A_FWD` so the real-time "
            "`dmpreshaper` unit drives OPD-space commands directly and runs a Jacobi-PCG observer "
            "publishing `dm01actual` and `dm01deficit` back to `mfilt`.",
        ],
        "units": ["cacao-fpsexec-cacaocc-compdmpreshaper", "build-ao3k-zonal-preshaper.py"],
        "variants": [
            {
                "code": "PRESH/CAL",
                "summary": "Regularized causal MIMO/per-actuator FIR & `S_STAT` OPD-space pre-shaper synthesis (`KMODE=0..4`).",
                "flags": ["--dm1-preshaper"],
            },
        ],
        "requires": ["3DRM/P1"],
        "optional_requires": ["DMPSF"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--dm1-preshaper"],
        "env_vars": ["CACAO_DM1_OPD_PRESHAPED"],
        "fps_refs": [],
        "sources": [
            ("cacao", "computeCalib/compute_dm_preshaper.c"),
            ("cacao", "computeCalib/dmpreshaper_io.c"),
            ("cacao", "computeCalib/dmpreshaper_linalg.c"),
            ("cacao", "computeCalib/dmpreshaper_pack.c"),
            ("cacao", "computeCalib/dmpreshaper_solve.c"),
            ("cacao", "computeCalib/dmpreshaper_sstat.c"),
            ("cacao-work", "scripts/build-ao3k-zonal-preshaper.py"),
            ("cacao-work", "scripts/studies/ao3k_phases1to5_calib.milk"),
        ],
        "tests": ["test_10_dmpreshaper.py"],
        "metrics": [
            "12x12 HIL: 5.12x modal MIMO ringing cut; per-actuator KMODE=4 cuts free-rim overshoot 9.5x (+6.25% -> +0.66%), ringing 4.5x, 2D waves 2.55x RMS",
            "64x64 ALPAO 8 kHz demo: 0.79% DC parity, 4-11x ringing suppression across rings/Zernike/Bessel modes",
            "Zonal MIMO OPD-space KMODE=4 + S_STAT + A_FWD bundle ships in all 4 DEFAULT* presets",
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
            ("cacao", "AOloopControl_acquireCalib/measure_dyn_resp_acq.c"),
            ("cacao", "AOloopControl_acquireCalib/measure_dyn_resp_io.c"),
            ("cacao", "AOloopControl_acquireCalib/measure_dyn_resp_util.c"),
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
            ("cacao", "AOloopControl_acquireCalib/factor_dyn_resp_io.c"),
            ("cacao", "AOloopControl_acquireCalib/factor_dyn_resp_kernel.c"),
            ("cacao", "AOloopControl_acquireCalib/factor_dyn_resp_latency.c"),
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
        "summary": "Active 26-step modal poke sweep (`WRITERUN` zsize, 30-fr settle, `--cold-fft`) measuring calibration and on-sky PyWFS optical gain.",
        "details": [
            "Applies controlled modal pokes through the DM and projects WFS responses back into "
            "modal space (`selfRM`) both on the internal calibration source and on sky to provide "
            "ground-truth optical gain curves for validating `PYWFS/FFT`, `OG/POKE`, and `2WFS/LIVE`. "
            "Extended closed-loop on-sky sweeps default to `zsize=26` steps with `nbsettle=30` "
            "frames settle via runtime-writable `.selfRM.zsize` (`FPFLAG_WRITERUN`).",
            "Supports `--cold-fft` to evaluate `PYWFS/FFT` cold-start reconstruction gain without "
            "temporal warm-start bias, and automatically runs real-time paced (disabling `--fast` "
            "lockstep) whenever `PRESH` (`dmpreshaper`) is active on Stage 1.",
        ],
        "units": ["cacaoloop-ao3k-scexao.milk (selfRM)", "cacao-fpsexec-mfilt (.selfRM.*)"],
        "variants": [
            {
                "code": "SRM/CAL",
                "summary": "Pre-loop calibration-source selfRM baseline (unit optical gain reference).",
                "flags": ["--selfrm-modes", "--selfrm-calib-nbsettle", "--no-selfrm"],
            },
            {
                "code": "SRM/SKY",
                "summary": "On-sky 26-step active selfRM sweep (`nbsettle=30`, `--cold-fft`) measuring physical PyWFS optical gain.",
                "flags": ["--selfrm-modes", "--selfrm-zsize", "--selfrm-nbsettle", "--selfrm-iter", "--cold-fft"],
            },
        ],
        "requires": ["RM"],
        "optional_requires": ["PYWFS/FFT"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--selfrm-modes",
            "--selfrm-iter",
            "--selfrm-zsize",
            "--selfrm-nbsettle",
            "--selfrm-calib-nbsettle",
            "--cold-fft",
            "--no-selfrm",
        ],
        "env_vars": ["CACAO_SELFRM_ZSIZE"],
        "fps_refs": [
            ("cacao", "modalfilter", ".selfRM.enable"),
            ("cacao", "modalfilter", ".selfRM.NBmode"),
            ("cacao", "modalfilter", ".selfRM.zsize"),
            ("cacao", "modalfilter", ".selfRM.nbsettle"),
        ],
        "sources": [
            ("cacao", "AOloopControl/modalfilter.c"),
            ("cacao-work", "benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk"),
            ("cacao-work", "benches/ao3k_scexao/sim-ao3k-scexao.milk"),
        ],
        "tests": ["test_14_calib2wfs1dm_live.py", "ao3k_phases1to5_bench.py"],
        "metrics": ["26-step asymmetric selfRM with 30-fr settle; matches live modalog to 0.6% and live 2WFS1DM to 0.8-3.3%"],
        "related_reports": ["calib_2wfs1dm_report"],
    },
    {
        "code": "DMPSF",
        "name": "Focal-Plane PSF DM Calibration & Stroboscopic Vibration Mapping",
        "role": "calibration",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Standalone cacao DMpsfCalib suite jointly calibrating DM geometry, pupil/NCPA, IF, per-actuator gains (Cramer-Rao), and super-Nyquist resonances from focal-plane PSFs.",
        "details": [
            "Phase 1 (`cacao-fpsexec-dmpsfacq` + `cacao-fpsexec-dmpsfcal`, turnkey `cacao-dmpsf-calib`) "
            "slowly steps settled DM calibration patterns on a linear focal-plane camera to jointly "
            "solve DM-to-focal-plane 2D affine geometry, oversampled entrance pupil amplitude and "
            "static NCPA, four influence-function models (anisotropic Gaussian, Super-Gaussian, "
            "biharmonic thin-plate, 25x25 B-spline) via polychromatic separable Matrix-DFT + exact "
            "reverse-mode adjoint L-BFGS, plus 16-color Gauss-Newton Fisher Cramer-Rao uncertainties "
            "(`act_gain_err.fits`, `act_mask.fits`) and multi-pass refinement (`--refine`).",
            "Phase 2 (`cacao-fpsexec-dmpsfstrobharm` + `cacao-fpsexec-dmpsfvibfit`, turnkey "
            "`cacao-dmpsf-vib`) maps super-Nyquist DM mechanical resonances (`f_vib >> f_cam / 2`) "
            "via Mode 2A sub-frame step responses (`cacaoac-measdynresp`) or Mode 2B beat-frequency "
            "harmonic lock-in with automatic phase-averaged incoherent speckle-excess fallback when "
            "`T_exp * f_drive >= 0.45` or phase jitter exceeds threshold, fits thin-plate dispersion "
            "`(f0, c_m, beta, g0, g2)`, and exports CACAO-compatible `resp3D.fits` directly into "
            "`PRESH/CAL` (`cacaocc-compdmpreshaper`).",
        ],
        "units": [
            "cacao-fpsexec-dmpsfacq",
            "cacao-fpsexec-dmpsfcal",
            "cacao-fpsexec-dmpsfstrobharm",
            "cacao-fpsexec-dmpsfvibfit",
        ],
        "variants": [
            {
                "code": "DMPSF/P1",
                "summary": "Phase-1 quasi-static joint DM geometry, pupil/NCPA, IF & per-actuator gain calibration with Cramer-Rao errors.",
                "flags": [],
            },
            {
                "code": "DMPSF/VIB",
                "summary": "Phase-2 super-Nyquist stroboscopic harmonic/step vibration & thin-plate dispersion mapping exporting `resp3D.fits`.",
                "flags": [],
            },
        ],
        "requires": ["SIM/PLATE"],
        "optional_requires": ["3DRM/P1"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [],
        "env_vars": [],
        "fps_refs": [],
        "sources": [
            ("cacao", "DMpsfCalib/DMpsfCalib.c"),
            ("cacao", "DMpsfCalib/dmpsf_core_api.c"),
            ("cacao", "DMpsfCalib/dmpsfacq.c"),
            ("cacao", "DMpsfCalib/dmpsfcal.c"),
            ("cacao", "DMpsfCalib/dmpsfstrobharm.c"),
            ("cacao", "DMpsfCalib/dmpsfvibfit.c"),
            ("cacao", "DMpsfCalib/README.md"),
        ],
        "tests": [
            "cacao/DMpsfCalib/tests/test_dmpsf_core.py",
            "cacao/DMpsfCalib/tests/test_dmpsf_phase1.py",
            "cacao/DMpsfCalib/tests/test_dmpsf_strob.py",
            "cacao/DMpsfCalib/tests/test_dmpsf_cacaosim.py",
        ],
        "metrics": [
            "Maps 1.35 kHz ALPAO resonances on a 100 Hz camera (>13x Nyquist) via coherent lock-in or incoherent speckle-excess fallback",
            "Exports CACAO-compatible resp3D.fits + inmodes.fits directly consumable by cacaocc-compdmpreshaper",
        ],
        "related_reports": ["dm_preshaper_demo", "dm64_dyn_rm_calib", "dm_dynamics_report"],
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
        "summary": "Exogenous DM-poke IV optical-gain tracker (`og1-start=2`, warmup-only mode, `.comp.use_recgain` aware) with clamped local-linear smoothing.",
        "details": [
            "Injects low-amplitude held (`hold >= 3`) sparse modal probes starting above Tip/Tilt "
            "(`--og1-start 2`) inside `mfilt` (`< 0.1 us` RT overhead) that are completely cancelled "
            "out of `modevalOL` by PSOL. Async `cacao-fpsexec-modalog` convolves commands and probes "
            "through `H_eff`, computes differenced exogenous-IV gain estimates with autocorrelation-"
            "robust SEs, applies 1st-order local-linear radial smoothing clamped to `[f_lo, f_hi]`, "
            "and updates live `aol1_mWFSfact = 1/g_opt` (integrating cleanly with `.comp.use_recgain` "
            "when `PYWFS/FFT` publishes `wfsRecGain`).",
            "Defaults to `--og1-warmup-only` in all 4 `DEFAULT*` presets so Stage-1 optical gain "
            "locks during warmup and stops poking before science integration (zero contrast penalty), "
            "or runs continuously via `--og1-continuous` under non-stationary seeing.",
        ],
        "units": ["cacao-fpsexec-modalog", "cacao-fpsexec-mfilt (.comp.ogprobe.*)"],
        "variants": [
            {
                "code": "OG/POKE",
                "summary": "Live closed-loop apply mode updating `aol1_mWFSfact` (warmup-only default or continuous).",
                "flags": ["--online-og1", "--og1-ampl", "--og1-start", "--og1-nbmode", "--og1-stride", "--og1-hold", "--og1-warmup-only / --og1-continuous"],
            },
            {
                "code": "OG/POKE-SHAD",
                "summary": "Shadow monitoring mode estimating optical gain without modifying loop gains.",
                "flags": ["--online-og1", "--og1-no-apply"],
            },
        ],
        "requires": ["RM", "3DRM/FACT", "LAG/2PT", "PSOL"],
        "optional_requires": ["SRM", "PYWFS/FFT"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--online-og1",
            "--no-online-og1",
            "--og1-ampl",
            "--og1-start",
            "--og1-nbmode",
            "--og1-stride",
            "--og1-hold",
            "--og1-warmup-only / --og1-continuous",
            "--og1-no-apply",
        ],
        "env_vars": ["CACAO_PSOL_WFSFACT"],
        "fps_refs": [
            ("cacao", "modalfilter", ".comp.ogprobe.enable"),
            ("cacao", "modalfilter", ".comp.ogprobe.start"),
            ("cacao", "modalfilter", ".comp.ogprobe.ampl"),
            ("cacao", "modalfilter", ".comp.ogprobe.hold"),
            ("cacao", "modalfilter", ".comp.use_recgain"),
        ],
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
        "summary": "Probe-free passive cross-stage calibration (two-stage least squares) for Stage-2 OG, ZPO, and DM2->DM1 offload (opt-in when PYWFS/FFT already linearizes OG).",
        "details": [
            "Uses natural Stage-1 turbulence leakage as a zero-contrast-hit instrumental variable "
            "in native C (`milk-fpsexec-mlt-sysid`, `.method=ivdiff`): exposure-overlap alignment, "
            "jitter-immune `nearest_idx` counter pairing, `NA=160` plate DM1 projection, optional "
            "Stage-2 `H_eff` DM2 kernel ingestion, circular block bootstrap SEs, and `< 5%` "
            "`usable_ok` health gating.",
            "Pure-MILK `mlt.apply2wfs1dm` applies outlier-clamped per-mode `aol2_mWFSfact` and "
            "updates Stage-2 ZPO scaling (`acquWFS-2.WFSzpogain` / `pyWFSfft .mzpo_gain`), plus "
            "solves level-IV `Mda_virt` for blind offload. In all 4 `DEFAULT*` presets, "
            "`LIVE_2WFS1DM_SEC=0` because `PYWFS/FFT` (`R_null`) + calibrated `mzpo_gain` already "
            "maintain near-unity optical gain; enable `--live-2wfs1dm-sec` for linear MVM loops "
            "(`DEFAULT-MVM`) or online cross-stage DM2->DM1 offload.",
        ],
        "units": ["milk-fpsexec-mlt-sysid", "mlt.apply2wfs1dm"],
        "variants": [
            {
                "code": "2WFS/IV",
                "summary": "Default probe-free differenced cross-stage calibration (`ivdiff`) with overlap alignment & health gate.",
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
        "summary": "Real-time spatiotemporal cross-correlation wind (vx, vy), altitude z & filmstrip profiler with pyWFSfft outamp (wfsmode=2), autolag, and live in_pupgeom.",
        "details": [
            "Consumes live Stage-1 NIR PyWFS frames (`.wfsmode=0` raw 4-pupil, `.wfsmode=1` pupil "
            "intensity, or `.wfsmode=2` joint pupil amplitude `.outamp` from `PYWFS/FFT`) and DM "
            "streams (`aol1_dmC`) in standalone C (`milk-fpsexec-mlt-windlayers`) to extract dominant "
            "frozen-flow wind layers `(vx, vy, frac_k)`, Fresnel/Rytov layer altitudes `z`, and "
            "coherent PyWFS `flux_in` auto-Strehl.",
            "Includes sub-frame `.autolag` alignment, live `.in_pupgeom` ingestion from `PYR/TLM` "
            "plus self-contained temporal-variance 4-pupil autocalibration (`windlayers_pupgeom.h`), "
            "force-driven plate-DM static stiffness transfer modeling, and per-update history CSV + "
            "quantized `vmap_hist` filmstrip outputs powering live wind-radar animations. Publishes "
            "layer streams into `EOF` (`EOF/WIND`) for instant physics-Gram priors and wind-switch rescue.",
        ],
        "units": ["milk-fpsexec-mlt-windlayers"],
        "variants": [
            {
                "code": "WIND/2D",
                "summary": "Real-time multi-layer `(vx, vy, weight)` velocity tracking (`wfsmode=0/2`, `autolag`, `in_pupgeom`) for EOF physics Gram.",
                "flags": ["--windlayers1"],
            },
            {
                "code": "WIND/ALT",
                "summary": "Coherent PyWFS Fresnel/Rytov altitude `z`, `flux_in` Strehl & `vmap_hist` filmstrip profiling.",
                "flags": ["--windlayers1"],
            },
        ],
        "requires": ["RM", "PSOL"],
        "optional_requires": ["SIM/WROT", "PYWFS/FFT", "PYR/TLM"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--windlayers1", "--pf-dmmodes1"],
        "env_vars": ["CACAO_PF_WL_LAYERS", "CACAO_PF_PUP_DIAM", "CACAO_PF_DM_DX"],
        "fps_refs": [],
        "sources": [
            ("milk-mltools", "mltools/windlayers_unit.c"),
            ("milk-mltools", "mltools/windlayers_core.h"),
            ("milk-mltools", "mltools/windlayers_pupgeom.h"),
        ],
        "tests": ["test_15_unified_eof_windlayers.py", "test_08_windlayers.py", "test_mltools_e2e.py"],
        "metrics": ["Tracks rotated Mauna Kea layers (6.46, 9.47, 22.03 m/s) to < 0.05 m/s & < 0.5 deg; sub-frame autolag + wfsmode=2 outamp"],
        "related_reports": [],
    },
    {
        "code": "MOPT",
        "name": "Online Per-Mode Leaky-Integrator Gain, Leak & PF-Mix Autotuner",
        "role": "online_calib",
        "status": "verified",
        "stages": ["stg1", "stg2", "stg3"],
        "summary": (
            "Coordinated per-mode (gain, leak, PF-mix) autotuner via 3-spectrum Parseval PSD, "
            "Fisher-Wiener DC+AC physics, rotated CMODES .inQ solver, and parallel PF.mode=1 law."
        ),
        "details": [
            "Subscribes asynchronously to `aol<N>_modevalOL_buff` plus synchronized "
            "`aol<N>_modevalPFres_buff`, `aol<N>_outPFstat`, `aol<N>_eofPFmat_reghist`, "
            "`aol<N>_wfsRecGain`, `aol<N>_wfsRecVar`, `aol<N>_modevalWFS_buff`, "
            "`aol<N>_og_smooth`/`aol<N>_mWFSfact`, `aol<N>_mlimitcntfrac`, and optional "
            "`dynpsol` `.kernel` in modular C (`cacao-fpsexec-modalopt`: `modalopt*.c`). Pairs with "
            "`mfilt` parallel residual-integrator `PF.mode = 1` (`u = u_int + mu * cmd_pf` with "
            "unconditional parallel-PF passivity bound and bumpless transfer) to jointly minimize "
            "`J_m(g, a, mu)` via 3 BLAS SGEMMs and exact closed-form continuous `mu*(c, m)`.",
            "Replaces legacy `gdc_base` heuristics with closed-form Fisher-Wiener DC+AC "
            "complementary cost physics plus Fisher-scaled Tikhonov DM regularization "
            "(`.rv_gdc_scale`), exposes high-order leak ceiling `.alpha_max_hi` (`0.99` on Stage 1 "
            "under Track-B bases), and includes a rotated-basis Parseval solver "
            "(`modalopt_diag_rot.c`, `.inQ` -> `aolN_cmodes_mopt_ga`) feeding `CMODES`. Decouples "
            "fast buffer flips (~0.13-0.25 s) from faint-star statistical memory (`tau_fast=3 s` to "
            "`tau_faint=15 s`), triple change-detector flush, James-Stein radial EB pooling, and an "
            "innovation-aware lag-d WFS ringing guard.",
        ],
        "units": ["cacao-fpsexec-modalopt", "cacao-fpsexec-mfilt (PF.mode=1 parallel + safety clamp)"],
        "variants": [
            {
                "code": "MOPT/COORD",
                "summary": (
                    "Coordinated `(gain, leak, mu)` parallel residual-integrator (`PF.mode=1`, "
                    "`--modalopt --pf-blend-mode parallel`, active in all 4 `DEFAULT*` presets)."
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
                    "Fisher-Wiener DC+AC cost (`rv_gdc_scale`), `alpha_max_hi`, and change-det flush."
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
        "optional_requires": ["3DRM/FACT", "LAG/2PT", "OG/POKE", "2WFS/LIVE", "PYWFS/FFT", "CMODES"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--modalopt",
            "--no-modalopt",
            "--pf-blend-mode",
            "--modalopt-alpha-min",
            "--modalopt-pf-mix-max",
            "--modalopt-pf-mix-max2",
            "--modalopt-pf-prior",
            "--no-modalopt-pfmix",
        ],
        "env_vars": [
            "CACAO_MODALOPT_ENABLE",
            "CACAO_MODALOPT_ALPHA_MIN",
            "CACAO_MODALOPT_ALPHA_MAX",
            "CACAO_MODALOPT_ALPHA_MAX_HI",
            "CACAO_MODALOPT_APPLY_PFMIX",
            "CACAO_PF_BLEND_MODE",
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
            ("cacao", "AOloopControl/modalopt_cost.c"),
            ("cacao", "AOloopControl/modalopt_diag_rot.c"),
            ("cacao", "AOloopControl/modalopt_plant.c"),
            ("cacao", "AOloopControl/modalopt_psd.c"),
            ("cacao", "AOloopControl/modalopt_select.c"),
            ("cacao", "AOloopControl/modalfilter.c"),
        ],
        "tests": ["test_16_modalopt.py", "tests/test_19_cmodes.py"],
        "metrics": [
            "-29.8% WFE vs static integrator in live SHM test (0.69 ms solve); real cacaosim replay: 1.5 ms solve",
            "Fisher-Wiener DC+AC physics eliminates gdc_base heuristics; Track-B alpha_max_hi=0.99 yields +1.2% Vis SR & -8.6% contrast",
            "Rotated-basis .inQ Parseval solver feeds optimal (g_rot, a_rot) directly to mlt-cmodes",
        ],
        "related_reports": ["predictive_control_report"],
    },
    {
        "code": "PF/VALID",
        "name": "Empirical EOF Regime Validity & Filter-Loss Metric Calibration",
        "role": "online_calib",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "K x K Gram transfer-loss & merge, actuator-shift descriptor, 4-BW causal OOS ladder, online NNLS metric learning, unified .diff_basis, and mlt-pfvalid.",
        "details": [
            "Replaces hand-tuned regime cluster thresholds with C-native empirical predictive-filter "
            "validity metrics shared between `mkEOFPF` (`regime_validity*.c`, `eoflin_gram_adapt.c`, "
            "`eofpf_diff_solver.c`) and the standalone calibrator `milk-fpsexec-mlt-pfvalid` "
            "(`pf_validity_unit.c`): computes the `K x K` cross-anchor Gram transfer-loss matrix "
            "`Delta_L(i -> j)` (`regime_validity_xfer.c`) and finite-sample anchor merging "
            "(`.regime_merge`, `.regime_merge_thresh`), scales wind descriptors by physical "
            "actuator-crossing shift `v * tau_lat / d_act` (`.regime_act_scale`), selects blending "
            "bandwidth on a 4-bandwidth causal OOS ladder (`.regime_bw_adapt`), and learns "
            "anisotropic descriptor weights online via Lawson-Hanson NNLS (`regime_validity_nnls.c`, "
            "`.regime_metric_adapt`).",
            "Also integrates the unified temporal-difference basis solver (`.diff_basis`, "
            "`eofpf_diff_solver.c`) and exports `K x K` Gram transfer-loss FITS matrices plus "
            "intrinsic cluster count `K*(eps)` rendered directly on per-simulation `eof.html` pages.",
        ],
        "units": [
            "milk-fpsexec-mlt-pfvalid",
            "cacao-fpsexec-cacaopc-mkEOFPF (regime_validity + diff_basis)",
        ],
        "variants": [
            {
                "code": "PF/VALID-ONLINE",
                "summary": "Online Gram transfer-loss merge, actuator-shift descriptor, 4-BW OOS ladder & NNLS metric learning (ON in all 4 `DEFAULT*` presets).",
                "flags": ["--pf-regime-act-scale", "--pf-regime-merge", "--pf-regime-bw-adapt", "--pf-regime-metric-adapt"],
            },
            {
                "code": "PF/VALID-DIFF",
                "summary": "Unified temporal-difference basis EOF prediction (`.diff_basis=ON`, `eofpf_diff_solver.c`).",
                "flags": ["--pf-diff-basis"],
            },
            {
                "code": "PF/VALID-CAL",
                "summary": "Offline/post-loop C calibrator `milk-fpsexec-mlt-pfvalid` computing `C x C` transfer loss, intrinsic `K*(eps)`, and NNLS metric weights.",
                "flags": ["--save-telemetry"],
            },
        ],
        "requires": ["EOF"],
        "optional_requires": ["WIND", "SELFLEARN", "TLM"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--pf-regime-kmax",
            "--pf-regime-bw",
            "--pf-regime-kappa",
            "--pf-regime-rlim",
            "--pf-regime-act-scale",
            "--pf-regime-merge",
            "--pf-regime-bw-adapt",
            "--pf-regime-metric-adapt",
            "--pf-diff-basis",
        ],
        "env_vars": [
            "CACAO_PF_REGIME_KMAX",
            "CACAO_PF_REGIME_BW",
            "CACAO_PF_REGIME_KAPPA",
            "CACAO_PF_REGIME_RLIM",
            "CACAO_PF_REGIME_ACT_SCALE",
            "CACAO_PF_REGIME_MERGE",
            "CACAO_PF_REGIME_METRIC_ADAPT",
            "CACAO_PF_REGIME_BW_ADAPT",
            "CACAO_PF_DIFF_BASIS",
        ],
        "fps_refs": [
            ("cacao", "mkEOFPF", ".regime_act_scale"),
            ("cacao", "mkEOFPF", ".regime_merge"),
            ("cacao", "mkEOFPF", ".regime_metric_adapt"),
            ("cacao", "mkEOFPF", ".regime_bw_adapt"),
            ("cacao", "mkEOFPF", ".regime_merge_thresh"),
            ("cacao", "mkEOFPF", ".diff_basis"),
            ("cacao", "mkEOFPF", ".out.regime_merges"),
            ("cacao", "mkEOFPF", ".out.regime_eff_bw"),
            ("cacao", "mkEOFPF", ".out.regime_best_mr"),
            ("cacao", "mkEOFPF", ".out.regime_k5"),
        ],
        "sources": [
            ("cacao", "AOloopControl_PredictiveControl/regime_validity.c"),
            ("cacao", "AOloopControl_PredictiveControl/regime_validity_nnls.c"),
            ("cacao", "AOloopControl_PredictiveControl/regime_validity_xfer.c"),
            ("cacao", "AOloopControl_PredictiveControl/eoflin_gram_adapt.c"),
            ("cacao", "AOloopControl_PredictiveControl/eofpf_diff_solver.c"),
            ("milk-mltools", "mltools/pf_validity_unit.c"),
        ],
        "tests": ["tests/test_21_regime_validity.py (diff_basis OFF & ON)"],
        "metrics": [
            "Calibrates (rlim, bw, K) directly to predictive-filter transfer loss Delta_L(i -> j) across changing wind/seeing regimes",
            "Exports K x K Gram transfer-loss FITS and intrinsic K*(eps) telemetry rendered interactively on per-sim eof.html",
        ],
        "related_reports": ["predictive_control_report"],
    },
    # ------------------------------------------------------------------
    # Real-Time Loop Operation
    # ------------------------------------------------------------------
    {
        "code": "PYWFS/FFT",
        "name": "Nonlinear Fourier PyWFS Reconstructor & Calibrator (Cal-FFT-GN)",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Multigrid Gauss-Newton Fourier-optics PyWFS solver with null-space regularization (R_null), smoothness-minimizing phase unwrap, noise-debiased halo alpha, live sensitivity engine, and native modal ZPO.",
        "details": [
            "Replaces linear MVM on unmodulated (`0 l/D`) and modulated PyWFS with an AVX-512 / "
            "FP16 / BF16 (`.gemv_prec`) hybrid spin-sleep (`.spin_us`) multi-threaded nonlinear "
            "Fourier-optics Gauss-Newton reconstructor (`cacao-fpsexec-pywfsfft`), calibrated "
            "offline from a flat reference and DM modes via `cacao-fpsexec-pywfsfftcal`. Supports "
            "`R_null` null-space-only regularization (`.reg_mode=1`, active in all 4 `DEFAULT*` "
            "presets), smoothness-minimizing coordinate-descent 2pi unwrapping, flux-scale-invariant bright "
            "conditioning, smooth coarse multigrid preconditioner (`lam_c=8.0`) & noise-debiased "
            "incoherent halo `alpha_ema`, native modal zero-point-offset "
            "subtraction (`.inmzpo` / `.mzpo_gain`), and optional joint pupil amplitude recovery "
            "(`.solve_amp`, `.outamp` -> `mlt-windlayers` `wfsmode=2`).",
            "An embedded asynchronous nonlinear wavefront-sensitivity engine (`pywfs_fft_fisher.c`, "
            "`pywfs_fft_fisher_prop.c`) publishes live per-mode `wfsRecGain`, `wfsRecVar`, "
            "`wfsSensDiag`, and coupled marginal `wfsSensBlk` streams directly into "
            "`MOPT`, `FGATE`, and `TLM/PSFR` (see the dedicated Nonlinear Fourier PyWFS Guide).",
        ],
        "units": ["cacao-fpsexec-pywfsfft", "cacao-fpsexec-pywfsfftcal"],
        "variants": [
            {
                "code": "PYWFS/FFT-RNULL",
                "summary": "Cal-FFT-GN with `R_null` null-space regularization (`.reg_mode=1`, default in all 4 `DEFAULT*` presets) + live Fisher engine.",
                "flags": ["--wfs-recon", "--wfs1-recon", "--wfs2-recon", "--fft-reg-mode", "--fft-lam-null"],
            },
            {
                "code": "PYWFS/FFT-LAP",
                "summary": "Cal-FFT-GN with Laplacian + L2 regularization (`.reg_mode=0`, `DEFAULT-F` preset).",
                "flags": ["--wfs-recon", "--fft-reg-mode", "--fft-lap1", "--fft-lap2", "--fft-l2"],
            },
            {
                "code": "PYWFS/FFT-AMP",
                "summary": "Joint phase + pupil amplitude recovery publishing `.outamp` into `mlt-windlayers` (`wfsmode=2`).",
                "flags": ["--fft-solve-amp"],
            },
        ],
        "requires": ["RM"],
        "optional_requires": ["DM/BASIS", "ZPO", "EOF"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--wfs-recon",
            "--wfs1-recon",
            "--wfs2-recon",
            "--fft-reg-mode",
            "--fft-lam-null",
            "--fft-threads",
            "--fft-hotstart",
            "--fft-ngn-rti",
            "--fft-ncg-rti",
            "--fft-lap1",
            "--fft-lap2",
            "--fft-l2",
            "--fft-gamma",
            "--fft-eof-beta",
            "--fft-chi2-thr",
            "--fft-alpha-ema",
            "--fft-ws-jacobi",
            "--fft-solve-amp",
            "--fft-pub-phi",
        ],
        "env_vars": [
            "CACAO_WFS_RECON",
            "CACAO_FFT_REG_MODE",
            "CACAO_FFT_LAM_NULL",
            "CACAO_FFT_NTHREADS",
            "CACAO_FFT_HOTSTART",
            "CACAO_FFT_NGN_RTI",
            "CACAO_FFT_NCG_RTI",
            "CACAO_FFT_LAM_LAP",
            "CACAO_FFT_LAM_L2",
            "CACAO_FFT_GAMMA",
            "CACAO_FFT_EOF_BETA",
            "CACAO_FFT_SOLVE_AMP",
            "CACAO_FFT_FLUX_CONSERVE",
        ],
        "fps_refs": [
            ("cacao", "pyWFSfft", ".reg_mode"),
            ("cacao", "pyWFSfft", ".lam_null"),
            ("cacao", "pyWFSfft", ".hotstart_mode"),
            ("cacao", "pyWFSfft", ".n_gn_rti"),
            ("cacao", "pyWFSfft", ".n_cg_rti"),
            ("cacao", "pyWFSfft", ".inmzpo"),
            ("cacao", "pyWFSfft", ".mzpo_gain"),
            ("cacao", "pyWFSfft", ".outrecgain"),
            ("cacao", "pyWFSfft", ".outrecvar"),
            ("cacao", "pyWFSfft", ".outsensdiag"),
            ("cacao", "pyWFSfft", ".outsensblk"),
            ("cacao", "pyWFSfft", ".outamp"),
            ("cacao", "pyWFSfft", ".gemv_prec"),
            ("cacao", "pyWFSfft", ".spin_us"),
            ("cacao", "pyWFSfftcal", ".sens_blk_nmode"),
            ("cacao", "pyWFSfftcal", ".gain_cal"),
        ],
        "sources": [
            ("cacao", "pyramidWFStools/pyWFSfft.c"),
            ("cacao", "pyramidWFStools/pyWFSfftcal.c"),
            ("cacao", "pyramidWFStools/pywfs_fft_core.h"),
            ("cacao", "pyramidWFStools/pywfs_fft_ctx.c"),
            ("cacao", "pyramidWFStools/pywfs_fft_prop.c"),
            ("cacao", "pyramidWFStools/pywfs_fft_rnull.c"),
            ("cacao", "pyramidWFStools/pywfs_fft_solve_lap.c"),
            ("cacao", "pyramidWFStools/pywfs_fft_pool_level.c"),
            ("cacao", "pyramidWFStools/pywfs_fft_fisher.c"),
            ("cacao", "pyramidWFStools/pywfs_fft_fisher_prop.c"),
            ("cacao", "pyramidWFStools/pywfs_fftcal_dm.c"),
            ("cacao", "pyramidWFStools/pywfs_fftcal_io.c"),
            ("cacao", "pyramidWFStools/pywfs_fftcal_optics.c"),
            ("cacao", "pyramidWFStools/pywfs_fftcal_rnull.c"),
        ],
        "tests": ["cacao/pyramidWFStools/tests/test_pywfs_fft.py (9/9 passed, incl. Richardson IV alpha)"],
        "metrics": [
            "Eliminates unmodulated PyWFS optical-gain collapse; R_null maintains near-unity live recgain_med",
            "Smooth coarse preconditioner (lam_c=8.0) + two-point Richardson IV halo alpha removes m=8 faint-flux corner bias",
            "AVX-512 + FP16/BF16 GEMV + hybrid spin-sleep executes within 1-2 kHz RT budget with async Fisher engine",
        ],
        "related_reports": ["predictive_control_report"],
    },
    {
        "code": "WFSBIAS",
        "name": "Dynamic Unmodulated-PyWFS Outer-Cross Bias Compensation",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Real-time outer-diffraction-cross Strehl estimator dynamically subtracting unmodulated PyWFS nonlinear bias in acquireWFSim.",
        "details": [
            "Unmodulated (`0 l/D`) Pyramid WFS frames exhibit a deterministic rank-1 diffraction "
            "bias proportional to `(1 - S)` driven by high-order residuals, injecting static Z4/Z11 "
            "aberrations into `imWFS2`. `acquireWFSim.c` (`.comp.WFSbias`, `.WFSbias_gain`, "
            "`.WFSbias_ema`, `.out.WFSbias_alpha`) projects dark-subtracted pixels strictly outside "
            "`wfsmask` onto an outer-cross matched filter (`wfsbias_out.fits`, built via 8-fold "
            "dihedral/antithetic high-order pokes in `cacao-pyrwfs-biascal` and orthogonalized against "
            "`petal_wfs_M`) to subtract `wfsbias_in.fits` dynamically in real time.",
            "Architectural note: `PYWFS/FFT` (`pyWFSfft`) reads raw dark-subtracted `imWFS0` natively "
            "and models diffraction nonlinearity directly, while `WFSBIAS` cleans `imWFS2` in "
            "parallel for `PETAL` (`cacao-fpsexec-pywfspetal`), `PYR/TLM` (`pyrwfstlm`), and linear "
            "`DEFAULT-MVM` loops.",
        ],
        "units": ["cacao-fpsexec-cacaoiot-acquireWFS (.comp.WFSbias)", "cacao-pyrwfs-biascal"],
        "variants": [
            {
                "code": "WFSBIAS/E2",
                "summary": "Disjoint outer-cross matched-filter dynamic reference blending (ON in `DEFAULT*`, `DEFAULT-MVM`, and `STAGE1`).",
                "flags": ["--wfs-bias", "--no-wfs-bias", "--wfs-bias-gain", "--wfs-bias-ema"],
            },
        ],
        "requires": ["RM"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--wfs-bias", "--no-wfs-bias", "--wfs-bias-gain", "--wfs-bias-ema"],
        "env_vars": [],
        "fps_refs": [],
        "sources": [
            ("cacao", "AOloopControl_IOtools/acquireWFSim.c"),
            ("cacao", "pyramidWFStools/tools/cacao_pyrwfs_biascal.c"),
            ("cacao-work", "benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk"),
        ],
        "tests": ["unmod_pyrwfs_bias_report closed-loop verification (WFSbias OFF vs ON)"],
        "metrics": [
            "Cancels unmodulated 0 l/D PyWFS Z4/Z11 diffraction bias in imWFS2 via strictly disjoint outer-cross estimator",
            "Orthogonalized against petal_wfs_M so Stage-1 PETAL Even/Odd detection stays unperturbed",
        ],
        "related_reports": ["unmod_pyrwfs_bias_report"],
    },
    {
        "code": "PRESH",
        "name": "High-Rate DM Anti-Vibration Pre-Shaper & OPD-Space Observer",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1"],
        "summary": (
            "Real-time 2-8 kHz MIMO FIR & S_STAT zonal OPD-space pre-shaper with differential-"
            "stroke/slew limiters and Jacobi-PCG A_FWD realized-OPD observer (dm01actual/dm01deficit)."
        ),
        "details": [
            "Runs strictly downstream of `DMch2disp` (`mvalpacer -> mvalC2dm -> DMch2disp -> "
            "dmpreshaper -> DM`) in modular C (`AOloopControl_DM_preshaper.c` + `dm_preshaper_*.c`), "
            "combining causal 2-8 kHz modal/per-actuator FIR pre-shaping (`KMODE=0..4`) with the "
            "`S_STAT` zonal MIMO OPD-space static stiffness operator (`CACAO_DM1_OPD_PRESHAPED`) "
            "to suppress ALPAO mechanical plate overshoot, ringing (`f0 ~ 1.35 kHz`), free-rim "
            "edge reflections, and 2D wave coupling.",
            "Includes per-actuator differential-stroke and frame-to-frame slew limiters "
            "(`CACAO_DM1_CLIP_DIFF_MAX`, `CACAO_DM1_CLIP_DIFF_GAP`, `CACAO_DM1_CLIP_SLEW_MAX`) "
            "paired with a Jacobi-PCG `A_FWD` realized-OPD observer (`dm_preshaper_static.c`) that "
            "publishes `dm01actual` and atomic `dm01deficit` back to `mfilt` (`INT`/`PSOL`) for "
            "exact anti-windup and unbiased PSOL when actuators clip.",
            "Targets DM mechanical plate vibrations (distinct from 10-150 Hz optical/telescope "
            "vibrations cancelled in modal space by `CMODES/NOTCH` and `EOF`). Synergizes with "
            "upstream Multi-Rate DM Pacing (`MRDM`) and requires `3DRM/P2` when paired with Dynamic PSOL.",
        ],
        "units": ["cacao-fpsexec-dmpreshaper"],
        "variants": [
            {
                "code": "PRESH/4K",
                "summary": "2-8 kHz real-time modal (`KMODE=0..2`), per-actuator (`KMODE=3, 4`) & `S_STAT` OPD-space FIR pre-shaper + `A_FWD` observer.",
                "flags": ["--dm1-preshaper"],
            },
        ],
        "requires": ["PRESH/CAL"],
        "optional_requires": [],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--dm1-preshaper"],
        "env_vars": [
            "CACAO_DM1_OPD_PRESHAPED",
            "CACAO_DM1_CLIP_DIFF_MAX",
            "CACAO_DM1_CLIP_DIFF_GAP",
            "CACAO_DM1_CLIP_SLEW_MAX",
            "CACAO_DM1_TRIG_SYNC",
        ],
        "fps_refs": [],
        "sources": [
            ("cacao", "AOloopControl_DM/AOloopControl_DM_preshaper.c"),
            ("cacao", "AOloopControl_DM/dm_preshaper_engine.c"),
            ("cacao", "AOloopControl_DM/dm_preshaper_kernel.c"),
            ("cacao", "AOloopControl_DM/dm_preshaper_static.c"),
            ("cacao", "AOloopControl_DM/dm_preshaper_timing.c"),
        ],
        "tests": ["test_10_dmpreshaper.py", "test_18_multirate_dm.py", "ao3k_phases1to5_bench.py"],
        "metrics": [
            "12x12 HIL: 5.12x modal MIMO ringing cut; per-actuator KMODE=4 cuts rim overshoot 9.5x, ringing 4.5x, 2D waves 2.55x RMS (2 & 4 kHz)",
            "64x64 ALPAO plate: 3.87x full MIMO ringing cut at 2 kHz; 4-11x at 8 kHz with exposure deconvolution",
            "Zonal MIMO S_STAT + A_FWD observer ships in all 4 DEFAULT* presets with dm01actual/dm01deficit anti-windup",
        ],
        "related_reports": ["dm_preshaper_demo", "control_architecture_synthesis", "control_implementation_plan", "dm64_dyn_rm_calib", "dm_dynamics_report"],
    },
    {
        "code": "INT",
        "name": "Modal Leaky Integrator & Real-Time Loop Core",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2", "stg3"],
        "summary": "Core frame-synchronous modal leaky integrator inside `mfilt` with parallel PF.mode=1 blending, dmclip deficit anti-windup, recgain, and fgate hooks.",
        "details": [
            "Executes hard real-time modal filtering inside `cacao-fpsexec-mfilt` (`modalfilter.c`), "
            "applying per-mode loop gains shaped by spatial-frequency power law (`--mgain-alpha`, "
            "`--mgain-floor`), Tip/Tilt scaling (`--mgain-tt`), and leaky multipliers (`--mult1/2/3`), "
            "plus live online updates from `MOPT` (`mgainfact`, `mmultfact`, `mPFmixfact`).",
            "Supports parallel residual-integrator blending (`.PF.mode=1`, `u = u_int + mu * cmd_pf` "
            "with bumpless transfer, active in all 4 `DEFAULT*` presets), realized-OPD `dmclip` "
            "anti-windup from `dmpreshaper` (`dm01actual`/`dm01deficit`, `.comp.dmclip.*`), live "
            "reconstructor gain compensation (`.comp.use_recgain`, `.comp.integrator_use_recgain`), "
            "live Fisher-information dynamical gating (`.comp.fgate.*` -> `FGATE`), and decoupled "
            "inner basis rotation + vibration notching (`.cmodes.*` -> `CMODES`).",
        ],
        "units": ["cacao-fpsexec-mfilt"],
        "variants": [
            {
                "code": "INT/LEAK",
                "summary": "Standard modal leaky integrator (`u_k = mult * u_{k-1} - gain * w_k`).",
                "flags": ["--gain1", "--gain2", "--gain3", "--mult1", "--mult2", "--mult3"],
            },
            {
                "code": "INT/MGAIN",
                "summary": "Spatial-frequency power-law modal gain curve with Tip/Tilt override & parallel `PF.mode=1` support.",
                "flags": ["--mgain-alpha", "--mgain-floor", "--mgain-tt", "--pf-blend-mode"],
            },
        ],
        "requires": ["MLAT", "RM"],
        "optional_requires": ["PRESH", "PYWFS/FFT", "DM/BASIS"],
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
            "--pf-blend-mode",
        ],
        "env_vars": [
            "CACAO_LOOPGAIN",
            "CACAO_LOOPMULT",
            "CACAO_MGAIN_ALPHA",
            "CACAO_MGAIN_FLOOR",
            "CACAO_MGAIN_TT",
            "CACAO_PF_BLEND_MODE",
            "CACAO_DMCLIP_ENABLE",
            "CACAO_DMCLIP_MAXSTROKE",
            "CACAO_DMCLIP_GAIN",
            "CACAO_DMCLIP_ACTSTREAM",
            "CACAO_DMCLIP_DEFSTREAM",
        ],
        "fps_refs": [
            ("cacao", "modalfilter", ".PF.mode"),
            ("cacao", "modalfilter", ".comp.use_recgain"),
            ("cacao", "modalfilter", ".comp.integrator_use_recgain"),
            ("cacao", "modalfilter", ".comp.dmclip.enable"),
            ("cacao", "modalfilter", ".comp.dmclip.actstream"),
            ("cacao", "modalfilter", ".comp.dmclip.defstream"),
            ("cacao", "modalfilter", ".comp.fgate.enable"),
        ],
        "sources": [("cacao", "AOloopControl/modalfilter.c")],
        "tests": ["test_00_stack_sanity.py", "test_12_dyn_psol.py", "cacao/AOloopControl/tests/test_mfilt_fgate.py"],
        "metrics": ["22.6 us baseline RT execution at NBmode = 1,255; zero-windup dm01deficit feedback"],
        "related_reports": ["predictive_control_report"],
    },
    {
        "code": "PSOL",
        "name": "Dynamic FIR / MIMO Pseudo Open-Loop Observer",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2", "stg3"],
        "summary": "Reconstructs probe-free PSOL turbulence in `mfilt` using 2-tap, diag, or 3D MIMO FIR with dmclip deficit, recgain, and fgate shielding.",
        "details": [
            "Upgrades `cacao-fpsexec-mfilt` (`modalfilter.c`) with live-toggleable `.comp.dynpsol.*` "
            "supporting 2-tap scalar lag, per-mode diagonal FIR (`H_diag.fits`), and full 3D "
            "cross-mode MIMO FIR (`H_mimo.fits` via `cblas_sgemv`) with hybrid fallback for "
            "high-order modes.",
            "Tracks total applied DM command (`u_ctrl + selfRM/testOL/ogprobe` pokes) plus realized-"
            "OPD `dmclip` deficit feedback (`dm01actual`/`dm01deficit`, `.comp.dmclip.psol_gain`) "
            "for 0.0000% probe leakage and clip-unbiased `modevalOL`. Integrates live `wfsRecGain` "
            "scaling (`.comp.use_recgain`) from `PYWFS/FFT`, optional Fisher-gated PSOL innovation "
            "shielding (`.comp.fgate.psol` -> `FGATE`), parallel `PF.mode=1` residual buffers, and "
            "exact exposure-averaged multi-rate ramp correction (`MRDM`). Requires camera dark-"
            "pedestal subtraction (`--wfs-dark-adu`) and low `WFSnormfloor` for faint-star invariance.",
        ],
        "units": ["cacao-fpsexec-mfilt (.comp.dynpsol.*, .comp.dmclip.*, .comp.fgate.*)"],
        "variants": [
            {
                "code": "PSOL/2TAP",
                "summary": "Fractional 2-tap scalar delay PSOL (default under S_STAT OPD-space preshaper or when no kernel given).",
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
        "optional_requires": ["PRESH", "3DRM/FACT", "LAG/2PT", "PYWFS/FFT"],
        "feedback_from": ["OG/POKE", "2WFS/LIVE"],
        "excludes": [],
        "cli_flags": ["--dynpsol1", "--dynpsol2", "--wfs-dark-adu"],
        "env_vars": [
            "CACAO_DYNPSOL_KERNEL",
            "CACAO_PSOL_WFSFACT",
            "CACAO_DMCLIP_ENABLE",
            "CACAO_DMCLIP_PSOL_GAIN",
            "CACAO_DMCLIP_ACTSTREAM",
            "CACAO_DMCLIP_DEFSTREAM",
            "CACAO_TBUFF_SIZE",
            "CACAO_WFS_DARK_ADU",
            "CACAO_WFS_DARKSUB",
            "CACAO_WFS_NORMFLOOR",
        ],
        "fps_refs": [
            ("cacao", "modalfilter", ".comp.OLmodes"),
            ("cacao", "modalfilter", ".comp.WFSfact"),
            ("cacao", "modalfilter", ".comp.use_recgain"),
            ("cacao", "modalfilter", ".comp.dmclip.enable"),
            ("cacao", "modalfilter", ".comp.dmclip.psol_gain"),
            ("cacao", "modalfilter", ".comp.fgate.psol"),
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
            "Realized-OPD dm01actual/dm01deficit feedback keeps PSOL unbiased during plate-DM neighbor-stroke clipping",
        ],
        "related_reports": ["control_architecture_synthesis", "dm64_dyn_rm_calib"],
    },
    {
        "code": "FGATE",
        "name": "Live Wavefront-Sensitivity Dynamical Gate Matrix",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Real-time sensitivity-gate operator W_k inside `mfilt` consuming live `pyWFSfft` sensitivity streams for instant blind-subspace rejection and EOF PSOL shielding.",
        "details": [
            "Consumes unregularized live wavefront-sensitivity streams published by `PYWFS/FFT` "
            "(`aol<N>_wfsSensDiag` 1D marginal precision and `aol<N>_wfsSensBlk` coupled "
            "low-order block `F_lo` up to `256 x 256`) inside `cacao-fpsexec-mfilt` "
            "(`AOloopControl/modalfilter_fgate.h`, `modalfilter.c .comp.fgate.*`).",
            "Computes the per-frame Bayesian sensitivity-gate operator `W_k` with eigenvalues "
            "strictly in `[w_min, 1]` across three modes: Absolute (`mode=1`, `(F_k + Lambda_0)^-1 F_k`), "
            "Incremental (`mode=0`, whitened relative to slow EMA `F_ref` so `W_k^inc == I` "
            "in steady state with zero double-shrinkage against `MOPT`/`EOF` yet instant blind-"
            "subspace rejection on bursts/dropouts), and Auto hybrid (`mode=2`, smooth handoff). "
            "Adds blind-subspace anti-windup leak (`-leak_blind * (I - W_bar_k) * u_{k-1}`), gated "
            "PSOL innovation shielding (`phi_OL_gated = phi_pred + W_k^psol * (phi_OL_raw - phi_pred)`) "
            "protecting `applyEOFPF`, and composes cleanly with decoupled inner `CMODES`.",
        ],
        "units": [
            "cacao-fpsexec-mfilt (.comp.fgate.*)",
            "cacao-fpsexec-pywfsfft (.outsensdiag, .outsensblk)",
        ],
        "variants": [
            {
                "code": "FGATE/AUTO",
                "summary": "Auto hybrid `abs -> inc` sensitivity gate matrix with coupled `wfsSensBlk` (`.comp.fgate.mode=2`).",
                "flags": [],
            },
            {
                "code": "FGATE/PSOL",
                "summary": "Gated PSOL innovation shielding protecting Block-EOF from instantaneous blind-subspace bursts (`.comp.fgate.psol=ON`).",
                "flags": [],
            },
        ],
        "requires": ["PYWFS/FFT", "INT", "PSOL"],
        "optional_requires": ["EOF", "MOPT", "CMODES"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [],
        "env_vars": [],
        "fps_refs": [
            ("cacao", "modalfilter", ".comp.fgate.enable"),
            ("cacao", "modalfilter", ".comp.fgate.mode"),
            ("cacao", "modalfilter", ".comp.fgate.blk_enable"),
            ("cacao", "modalfilter", ".comp.fgate.psol"),
            ("cacao", "modalfilter", ".comp.fgate.gamma"),
            ("cacao", "modalfilter", ".comp.fgate.leak_blind"),
            ("cacao", "modalfilter", ".comp.fgate.w_min"),
            ("cacao", "modalfilter", ".comp.fgate.w_lo_med"),
            ("cacao", "modalfilter", ".comp.fgate.dt_us"),
        ],
        "sources": [
            ("cacao", "AOloopControl/modalfilter_fgate.h"),
            ("cacao", "AOloopControl/modalfilter.c"),
            ("cacao", "pyramidWFStools/pywfs_fft_fisher.c"),
            ("cacao", "pyramidWFStools/pywfs_fft_fisher_prop.c"),
            ("cacao", "pyramidWFStools/pyWFSfft.c"),
        ],
        "tests": ["cacao/AOloopControl/tests/test_mfilt_fgate.py"],
        "metrics": [
            "1.5-3 us/frame RT gate matvec (10-40 us on Fisher block update); all eigenvalues strictly in [w_min, 1]",
            "Exact W_k^inc == I steady-state parity with modalopt/EOF while rejecting rotated blind subspaces instantaneously",
        ],
        "related_reports": ["predictive_control_report"],
    },
    {
        "code": "ZPO",
        "name": "WFS Zero-Point Offset & Optical-Gain Scaling",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg2", "stg3", "2stg"],
        "summary": "Transfers Stage-3 LLOWFS offsets into Stage-2 PyWFS via native modal `zpo_m` -> `pyWFSfft .inmzpo` or pixel-space `acquireWFS .WFSzpogain`.",
        "details": [
            "Transfers Stage-3 LLOWFS DM2 offsets into Stage-2 PyWFS so the fast Stage-2 loop does "
            "not fight the coronagraphic focal-plane pointing loop. Under `PYWFS/FFT` (all 4 "
            "`DEFAULT*` presets), `milk-fpsexec-linalg-MVMextract (zpo_m)` projects `aol2_dmzpo` "
            "through `dm2mM` into native modal ZPO `aol2_mzpo` consumed directly by "
            "`cacao-fpsexec-pywfsfft` (`.inmzpo` scaled by `.mzpo_gain`).",
            "Under linear MVM loops, `cacao-fpsexec-cacaoiot-acquireWFS` (`acquireWFSim.c`) applies "
            "pixel-space `wfszpo` scaled by live `FPFLAG_WRITERUN` `.WFSzpogain` (static `--zpo-og`, "
            "online `2WFS/LIVE`, or dynamic `.comp.WFSzpo_ogtrack` tracking `clamp(1 - WFSbias_alpha, "
            "0, 1)` for unmodulated PyWFS).",
        ],
        "units": [
            "cacao-fpsexec-cacaoiot-acquireWFS (.WFSzpogain, .comp.WFSzpo_ogtrack)",
            "cacao-fpsexec-pywfsfft (.inmzpo, .mzpo_gain)",
            "milk-fpsexec-linalg-MVMextract (zpo_m)",
        ],
        "variants": [
            {
                "code": "ZPO/FIX",
                "summary": "Native modal `zpo_m` -> `pyWFSfft .inmzpo` (`.mzpo_gain`) or static `--zpo-og` pixel WFS ZPO transfer.",
                "flags": ["--zpo-og", "--no-lowfs"],
            },
            {
                "code": "ZPO/OG",
                "summary": "Live optical-gain scaled ZPO updated by `2WFS/LIVE` or `.comp.WFSzpo_ogtrack`.",
                "flags": ["--live-2wfs1dm-sec", "--zpo-og"],
            },
        ],
        "requires": ["RM"],
        "optional_requires": ["2WFS/LIVE", "PYWFS/FFT", "WFSBIAS"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--zpo-og", "--no-lowfs"],
        "env_vars": ["CACAO_WFSZPO_GAIN", "CACAO_ZPO_TT_SCALE"],
        "fps_refs": [
            ("cacao", "pyWFSfft", ".inmzpo"),
            ("cacao", "pyWFSfft", ".mzpo_gain"),
        ],
        "sources": [
            ("cacao", "AOloopControl_IOtools/acquireWFSim.c"),
            ("cacao", "pyramidWFStools/pyWFSfft.c"),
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
        "code": "PETAL",
        "name": "Passive Stage-1/2 Vernier Petal-Unwrapping & LWE Offload",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2", "2stg"],
        "summary": "1 kHz pure-C generic K-island passive low-wind-effect petal unwrap controller with Stage-2 Vis Vernier coincidence (`use_v2=2`), continuous-DM LWE offload, and abort/rollback.",
        "details": [
            "Runs at 1 kHz inside `cacao-fpsexec-pywfspetal` using calibrated generic K-island "
            "zero-mean Voronoi DM1 petal modes and symmetry-clean Even/Odd matched "
            "filters (`cacao-pyrwfs-petalcal` / `cacao-fpsexec-pywfspetalcal`) to detect and unwrap integer-lambda_J low-wind-effect "
            "(LWE) island phase jumps onto dedicated DM1 channel `dm01disp06` without probing the sky.",
            "Combines four cooperative mechanisms: (1) online quiescent baseline tracking zeroing "
            "static ADC/plate bias; (2) Stage-2 Visible (0.75 um) Vernier coincidence fast branch "
            "(`use_v2=2`, hardened for degraded seeing, ~0.10 s lock via `+1 lambda_J = -0.393 "
            "lambda_Vis` DM2 projection + Stage-1 Even confirmation & dwell); (3) pure Stage-1 "
            "dual-timescale fast branch with all-3-other-petals sign contrast guard; and (4) "
            "proactive continuous-DM slow LWE offload (`aol1_dmC -> dm01disp07`) plus post-jump "
            "abort and automatic rollback verification (`petal_abort_win`, `petal_verify_win`).",
        ],
        "units": ["cacao-fpsexec-pywfspetal", "cacao-fpsexec-pywfspetalcal"],
        "variants": [
            {
                "code": "PETAL/VERN",
                "summary": "Dual-stage J+Vis Vernier coincidence unwrap (`use_v2=2`, ON in all 4 `DEFAULT*` presets) + proactive LWE offload (`dm01disp07`).",
                "flags": ["--petal-ctrl", "--petal-vernier", "--petal-lwe-offload", "--petal-off-gain"],
            },
            {
                "code": "PETAL/STG1",
                "summary": "Single-stage pure NIR PyWFS passive Even/Odd chromatic petal unwrapping (active in `STAGE1` preset).",
                "flags": ["--petal-ctrl", "--no-petal-vernier"],
            },
        ],
        "requires": ["RM", "INT"],
        "optional_requires": ["WFSBIAS", "DM/BASIS"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [
            "--petal-ctrl",
            "--no-petal-ctrl",
            "--petal-vernier",
            "--no-petal-vernier",
            "--petal-lwe-offload",
            "--petal-off-gain",
            "--petal-alpha",
            "--petal-warmup",
            "--petal-th-even",
            "--petal-th-sign",
            "--petal-v2-th",
            "--petal-v2-ev-th",
            "--petal-v2-dwell",
            "--petal-abort-win",
            "--petal-verify-win",
            "--petal-test-inject",
        ],
        "env_vars": [],
        "fps_refs": [],
        "sources": [
            ("cacao", "pyramidWFStools/pyWFSpetal.c"),
            ("cacao", "pyramidWFStools/pyWFSpetalcal.c"),
            ("cacao", "pyramidWFStools/pywfs_petal_graph.c"),
            ("cacao-work", "benches/ao3k_scexao/sim-ao3k-scexao.milk"),
        ],
        "tests": ["AO3k+SCExAO DEFAULT & STAGE1 live thermal petaling injection (3:1@3.0)"],
        "metrics": [
            "~0.10 s Stage-2 Vis Vernier unwrap detection; automatic abort/rollback prevents false-sign runaway",
            "Proactive LWE offload transfers multi-wave island piston off smooth KL modes onto exact Voronoi DM1 steps",
        ],
        "related_reports": ["unmod_pyrwfs_bias_report"],
    },
    {
        "code": "PF/AR",
        "name": "Diagonal Autoregressive Predictive Control",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Per-mode temporal AR(P) predictive filter trained online from PSOL telemetry (compatible with convex PF.mode=0 and parallel PF.mode=1).",
        "details": [
            "Solves independent per-mode ridge-regularized temporal linear predictors of order `P` "
            "over a rolling PSOL buffer (`mkARPF`) and applies predictions synchronously in "
            "`applyARPF` blended with `mfilt` via either convex (`PF.mode=0`, `--pf-mix`) or "
            "parallel residual-integrator (`PF.mode=1`, `--pf-blend-mode parallel`) laws.",
            "Low sample complexity (`N ~ 256-2048`) makes `PF/AR` fast to converge and serves as "
            "the built-in bootstrap fallback inside Block-EOF.",
        ],
        "units": ["cacao-fpsexec-cacaopc-mkARPF", "cacao-fpsexec-cacaopc-applyARPF"],
        "variants": [
            {
                "code": "PF/AR",
                "summary": "Diagonal per-mode AR(P) predictive controller (`PF.mode=0` convex or `PF.mode=1` parallel).",
                "flags": ["--predictive", "--pf-mode", "--pf-order", "--pf-reg", "--pf-mix", "--pf-blend-mode"],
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
            "--pf-blend-mode",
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
            "CACAO_PF_BLEND_MODE",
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
            ("cacao", "mkARPF", ".reg_damping"),
            ("cacao", "mkARPF", ".maxnorm2"),
            ("cacao", "mkARPF", ".maxdcgain"),
            ("cacao", "mkARPF", ".loopgain"),
            ("cacao", "applyARPF", ".rampsteps"),
            ("cacao", "modalfilter", ".PF.enable"),
            ("cacao", "modalfilter", ".PF.mode"),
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
        "summary": "Modular Block-EOF with ZOH ridge (Stage 1 & 2), extended/empirical-validity Grams, unified .diff_basis, DOF shrinkage, spectral passivity, wind prior & FX-DM.",
        "details": [
            "Learns coupled cross-mode spatio-temporal predictors (`B` modes x `P` lags) inside "
            "modular `cacaopc-mkEOFPF` (`eofpf_*.c`, `eoflin_*.c`) and applies them synchronously "
            "in `applyEOFPF` under `PF.mode=1` parallel residual-integrator blending. Unpriored "
            "high-order blocks stay on diagonal AR bootstrap until `avail_samples >= eof_req`, "
            "guarded by covariance shrinkage, spectral off-diagonal passivity (`.spec_off_ratio`), and "
            "strict held-out overfit gating (`.heldout_guard`).",
            "Combines six composable extensions: `EOF/ZOH` (ZOH-centered ridge, ON on both Stage 1 "
            "and Stage 2 in all 4 `DEFAULT*` presets), `EOF/MEM` (exponentially forgotten chunk "
            "Gram beyond `NBtrain`), `EOF/REG` + `PF/VALID` (multi-anchor regime Gram library with "
            "empirical Gram transfer-loss merge, actuator-shift wind scaling, 4-BW OOS ladder, and "
            "NNLS metric learning), unified `.diff_basis` temporal-difference solver "
            "(`eofpf_diff_solver.c`), `EOF/WIND` (`windlayers` Fourier physics-Gram Bayesian prior "
            "+ wind-switch rescue), and `EOF/FX` (Pass-2 Filtered-X DM plant for unshaped ringing DMs).",
        ],
        "units": [
            "cacao-fpsexec-cacaopc-mkEOFPF",
            "cacao-fpsexec-cacaopc-applyEOFPF",
            "eoflin_phys.c / eoflin_gram_adapt.c",
        ],
        "variants": [
            {
                "code": "EOF/BASE",
                "summary": "Standard sliding-window Block-EOF (`--pf-mode eof --pf-blocksize 32 --pf-order 24`) with DOF shrinkage & spectral passivity.",
                "flags": ["--predictive", "--pf-mode", "--pf-blocksize", "--pf-order", "--pf-reg"],
            },
            {
                "code": "EOF/ZOH",
                "summary": "ZOH-centered ridge toward `[I; 0; ...]` preventing DC-gain collapse (`ZOH1=ON`, `ZOH2=ON` in `DEFAULT*`).",
                "flags": ["--pf-zoh-ridge", "--pf-zoh-ridge2"],
            },
            {
                "code": "EOF/MEM",
                "summary": "Extended-memory chunk-Gram accumulator remembering beyond rolling `NBtrain`.",
                "flags": ["--pf-gram-halflife", "--pf-gram-halflife2"],
            },
            {
                "code": "EOF/REG",
                "summary": "Multi-anchor (`K <= 16`) regime-weighted Gram library coupled with `PF/VALID` empirical validity & `.diff_basis`.",
                "flags": ["--pf-regime-kmax", "--pf-regime-bw", "--pf-regime-kappa", "--pf-diff-basis"],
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
        "optional_requires": ["OG/POKE", "2WFS/LIVE", "WIND", "3DRM/FACT", "LAG/2PT", "DM/BASIS"],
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
                    "EOF/WIND (pure-delay physics Gram): when PRESH + PSOL already linearize "
                    "the plate, use EOF/WIND without --pf-fx1."
                ),
            },
        ],
        "cli_flags": [
            "--predictive",
            "--pf-mode",
            "--pf-blend-mode",
            "--pf-blocksize",
            "--pf-order",
            "--pf-reg",
            "--pf-reg2",
            "--pf-maxnorm2",
            "--pf-zoh-ridge",
            "--pf-zoh-ridge2",
            "--pf-gram-halflife",
            "--pf-gram-halflife2",
            "--pf-regime-kmax",
            "--pf-diff-basis",
            "--pf-fx1",
            "--pf-fx2",
            "--pf-dmmodes1",
            "--pf-n-prior",
            "--pf-wl-switch-decay",
        ],
        "env_vars": [
            "CACAO_PF_BLOCKSIZE",
            "CACAO_PF_BLEND_MODE",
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
            "CACAO_PF_DIFF_BASIS",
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
            ("cacao", "mkEOFPF", ".reg_damping"),
            ("cacao", "mkEOFPF", ".spec_off_ratio"),
            ("cacao", "mkEOFPF", ".heldout_guard"),
            ("cacao", "mkEOFPF", ".zoh_prior"),
            ("cacao", "mkEOFPF", ".cov_halflife"),
            ("cacao", "mkEOFPF", ".n_prior"),
            ("cacao", "mkEOFPF", ".wl_switch_decay"),
            ("cacao", "mkEOFPF", ".regime_kmax"),
            ("cacao", "mkEOFPF", ".dm_kernel"),
            ("cacao", "mkEOFPF", ".diff_basis"),
            ("cacao", "mkEOFPF", ".diff_nmode"),
            ("cacao", "mkEOFPF", ".out.var_red_oos_pct"),
            ("cacao", "mkEOFPF", ".out.overfit_ratio"),
            ("cacao", "applyEOFPF", ".nthreads"),
        ],
        "sources": [
            ("cacao", "AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_mkEOFPF.c"),
            ("cacao", "AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_applyEOFPF.c"),
            ("cacao", "AOloopControl_PredictiveControl/eofpf_block_solver.c"),
            ("cacao", "AOloopControl_PredictiveControl/eofpf_diag_solver.c"),
            ("cacao", "AOloopControl_PredictiveControl/eofpf_diff_solver.c"),
            ("cacao", "AOloopControl_PredictiveControl/eofpf_oos.c"),
            ("cacao", "AOloopControl_PredictiveControl/eofpf_regime_tlm.c"),
            ("cacao", "AOloopControl_PredictiveControl/eoflin_dm_kern.c"),
            ("cacao", "AOloopControl_PredictiveControl/eoflin_gram.c"),
            ("cacao", "AOloopControl_PredictiveControl/eoflin_gram_adapt.c"),
            ("cacao", "AOloopControl_PredictiveControl/eoflin_phys.c"),
        ],
        "tests": [
            "test_15_unified_eof_windlayers.py",
            "test_18_multirate_dm.py",
            "tests/test_21_regime_validity.py",
            "ao3k_phases1to5_bench.py",
        ],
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
            "State-Dependent Self-Learning (libgric, kmax=16, nl_mode=1, empirical validity) on Block-EOF."
        ),
        "details": [
            "Runs strictly as a bounded residual refiner cascaded on top of Fixed-Basis Block-EOF "
            "(`u_total = u_EOF + delta_u_global + delta_u_cluster`) inside modular "
            "`cacao-fpsexec-cacaopc-selflearn` (`selflearn_{core,cluster,features,rls}.c`). "
            "Layer 1 (`SL/GLOBAL`, Global Online Adaptive Filter) learns a continuously updated "
            "per-mode RLS residual model; Layer 2 (`SL/CLUST`, Clustered State-Dependent "
            "Self-Learning) uses online `libgric` clustering (`kmax=16`, nonlinear residual "
            "`nl_mode=1` active in all 4 `DEFAULT*` presets) with empirical validity adaptation "
            "(`.bw_adapt`, `.merge_on`, `.metric_adapt`, `.merge_thresh`, `.merge_tau`) to track "
            "regime-dependent nonlinear optical-gain distortion and changing vibrations without "
            "forgetting prior regimes.",
            "Every residual layer is guarded by an independent causal James-Stein shrinkage gate "
            "computed from rolling out-of-sample prediction error. On the 40 nm pure white-noise "
            "null test, both gates close to 0.00 / 0.00, leaking only 1.43 nm RMS DM noise "
            "(1.000x null amplification) — in stark contrast to standalone self-learning without "
            "Block-EOF, which degrades pure turbulence (33.5 vs 19.2 nm) and leaks 18.35 nm "
            "(1.10x noise amplification). Must remain in the fixed outer modal basis.",
        ],
        "units": ["cacao-fpsexec-cacaopc-selflearn", "selflearn_{core,cluster,features,rls}.c", "libgric"],
        "variants": [
            {
                "code": "SL/GLOBAL",
                "summary": (
                    "Global Online Adaptive Filter (single-model K=1 RLS + causal Stein gate) "
                    "cascaded on Block-EOF for fast tracking of global gain drift and shared dynamics."
                ),
                "flags": ["--selflearn", "--selflearn-modes"],
            },
            {
                "code": "SL/CLUST",
                "summary": (
                    "Clustered State-Dependent Self-Learning (libgric `kmax=16`, `nl_mode=1` + "
                    "empirical validity merge/BW/metric adapt + causal Stein gates) on Block-EOF."
                ),
                "flags": ["--selflearn", "--selflearn-kmax", "--selflearn-nl-mode"],
            },
        ],
        "requires": ["RM", "PSOL", "EOF"],
        "optional_requires": ["OG/POKE", "2WFS/LIVE", "WIND", "PF/VALID"],
        "feedback_from": [],
        "excludes": [
            {
                "code": "SELFLEARN",
                "reason": (
                    "Do NOT run self-learning standalone (without Block-EOF): standalone RLS leaks "
                    "18.35 nm (1.10x) on pure white noise and degrades pure turbulence (33.5 vs 19.2 nm). "
                    "Always cascade SELFLEARN on Fixed-Basis Block-EOF and keep inner CMODES basis "
                    "rotations strictly decoupled inside mfilt."
                ),
            }
        ],
        "cli_flags": [
            "--selflearn",
            "--selflearn-modes",
            "--selflearn-kmax",
            "--selflearn-nl-mode",
            "--predictive",
            "--pf-mode",
        ],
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
            ("cacao", "selflearn", ".bw_adapt"),
            ("cacao", "selflearn", ".merge_on"),
            ("cacao", "selflearn", ".metric_adapt"),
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
            ("cacao", "selflearn", ".out.safety_gate_l0"),
            ("cacao", "selflearn", ".out.safety_gate_l1"),
        ],
        "sources": [
            ("cacao", "AOloopControl_PredictiveControl/AOloopControl_PredictiveControl_selflearn.c"),
            ("cacao", "AOloopControl_PredictiveControl/selflearn_core.c"),
            ("cacao", "AOloopControl_PredictiveControl/selflearn_cluster.c"),
            ("cacao", "AOloopControl_PredictiveControl/selflearn_features.c"),
            ("cacao", "AOloopControl_PredictiveControl/selflearn_rls.c"),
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
        "code": "CMODES",
        "name": "Inner Control-Mode Optimization (H1hp Q-Rotation & Dual-Gated AR(P) Notch)",
        "role": "loop_operation",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": (
            "Deployed lock-free decoupled inner modal rotation [A_in; A_out] (H1hp CL-PCA + shrunk "
            "PSOL-PCA) and dual-gated AR(P<=128, P=96 in DEFAULT) vibration notch ON by default on Stage 1 & 2."
        ),
        "details": [
            "Shipped in production C and enabled by default on both Stage 1 (1 kHz) and Stage 2 "
            "(2 kHz) across all 4 `DEFAULT*` presets. Asynchronous `milk-fpsexec-mlt-cmodes` "
            "(`cmodes_core.{h,c}`, `cmodes_unit.c`) solves a Hybrid `H1hp` basis: high-pass "
            "closed-loop (or post-EOF residual) PCA with a Marchenko-Pastur eigenvalue cutoff "
            "isolating coherent vibration/cross-mode patterns (`k_cl <= nbnotch`), paired with "
            "adaptively diagonal-shrunk PSOL-PCA in the exact orthogonal complement, optional "
            "bounded relative noise whitening (`s_i in [0.5, 2.0]`), and greedy sign/permutation "
            "alignment with hysteresis gating.",
            "Synthesizes dual-gated narrowband `AR(P)` notch filters (`P <= 128`, default `P=96` "
            "in `DEFAULT*`) requiring both local PSD excess `> vib_snr_db` (6 dB) and causal "
            "Fold-2 out-of-sample MSE reduction `>= oos_gain_min` (0.03), guaranteeing exact 1.000x "
            "white-noise invariance. Publishes `[A_in; A_out]` and notch weights atomically via a "
            "lock-free C11 2-slice SHM seqlock (`milk_shm_seqlock.h`) into `cacao-fpsexec-mfilt` "
            "(`modalfilter.c .cmodes.*`, optional `.cmodes.rot_int` + `modalopt_diag_rot.c .inQ` "
            "-> `aolN_cmodes_mopt_ga`). Outer `modevalOL`, `EOF`, and `SELFLEARN` stay 100% "
            "invariant while AR history is rotated in place across swaps (`H_new = A_in_new A_out_old H_old`).",
        ],
        "units": [
            "milk-fpsexec-mlt-cmodes",
            "cacao-fpsexec-mfilt (.cmodes.*)",
            "cacao-fpsexec-modalopt (.inQ -> aolN_cmodes_mopt_ga)",
        ],
        "variants": [
            {
                "code": "CMODES/ROT",
                "summary": (
                    "Hybrid `H1hp` CL-PCA (Marchenko-Pastur) + shrunk PSOL-PCA inner rotation "
                    "`[A_in; A_out]` with lock-free C11 seqlock & optional `.cmodes.rot_int`."
                ),
                "flags": ["--cmodes", "--cmodes-stage2", "--cmodes-rot-int", "--cmodes-modes", "--cmodes-whiten", "--cmodes-psol-pca"],
            },
            {
                "code": "CMODES/NOTCH",
                "summary": (
                    "Dual-gated (PSD SNR dB + Fold-2 OOS MSE) `AR(P)` narrowband vibration notch "
                    "(`P <= 128`, `P=96` default in `DEFAULT*`) with atomic in-place history re-projection."
                ),
                "flags": ["--cmodes", "--cmodes-notch", "--cmodes-order", "--cmodes-vib-db", "--cmodes-oos-min", "--cmodes-max-notch"],
            },
        ],
        "requires": ["RM", "INT"],
        "optional_requires": ["MOPT", "PSOL", "EOF", "SELFLEARN", "FGATE"],
        "feedback_from": [],
        "excludes": [
            {
                "code": "CMODES",
                "reason": (
                    "NEVER rotate the outer modal basis underneath Block-EOF or Self-Learning "
                    "(causes 213-367 nm swap spikes and invalidates Gram/RLS memory), and NEVER "
                    "swap Q without re-projecting the inner AR(P) history buffer (286.8 nm spike "
                    "without re-projection vs 47.5 nm bumpless)."
                ),
            }
        ],
        "cli_flags": [
            "--cmodes",
            "--no-cmodes",
            "--cmodes-stage2",
            "--no-cmodes-stage2",
            "--cmodes-rot-int",
            "--cmodes-modes",
            "--cmodes-notch",
            "--cmodes-order",
            "--cmodes-max-notch",
            "--cmodes-hp-hz",
            "--cmodes-vib-db",
            "--cmodes-oos-min",
            "--cmodes-ar-reg",
            "--cmodes-whiten",
            "--cmodes-psol-pca",
            "--cmodes-win",
            "--cmodes-min",
            "--cmodes-min-swap",
        ],
        "env_vars": [
            "CACAO_CMODES_ENABLE",
            "CACAO_CMODES_ROT_INT",
            "CACAO_CMODES_NOTCH",
            "CACAO_CMODES_NBMODE",
            "CACAO_CMODES_NBNOTCH",
            "CACAO_CMODES_ORDER",
            "CACAO_CMODES_MAX_NOTCH",
            "CACAO_CMODES_CL_HP_HZ",
            "CACAO_CMODES_VIB_SNR_DB",
            "CACAO_CMODES_OOS_MIN",
            "CACAO_CMODES_AR_REG",
            "CACAO_CMODES_WHITEN",
            "CACAO_CMODES_PSOL_PCA",
        ],
        "fps_refs": [
            ("cacao", "modalfilter", ".cmodes.enable"),
            ("cacao", "modalfilter", ".cmodes.rot_int"),
            ("cacao", "modalfilter", ".cmodes.notch_enable"),
            ("cacao", "modalfilter", ".cmodes.nbmode"),
            ("cacao", "modalfilter", ".cmodes.nbnotch"),
            ("cacao", "modalfilter", ".cmodes.notch_order"),
            ("cacao", "modalfilter", ".cmodes.max_notch"),
            ("cacao", "modalfilter", ".cmodes.swaps"),
            ("cacao", "modalfilter", ".cmodes.orth_err"),
            ("cacao", "modalfilter", ".cmodes.notch_rms"),
        ],
        "sources": [
            ("milk-mltools", "mltools/cmodes_core.h"),
            ("milk-mltools", "mltools/cmodes_core.c"),
            ("milk-mltools", "mltools/cmodes_unit.c"),
            ("cacao", "AOloopControl/modalfilter.c"),
            ("cacao", "AOloopControl/modalopt_diag_rot.c"),
            ("milk", "src/engine/libmilkcommon/milk_shm_seqlock.h"),
        ],
        "tests": ["tests/test_19_cmodes.py (19/19 passed)", "Offline 7-regime + live basis-swap + RT CPU timing benchmark"],
        "metrics": [
            "Shipped & ON by default on Stage 1 (1 kHz) and Stage 2 (2 kHz) in all 4 DEFAULT* presets (P=96, M_rot=128, nbnotch=16)",
            "Live mid-run lock-free seqlock swaps: 47.5 nm bumpless (vs 286.8 nm unprojected & 213-367 nm coupled spikes)",
            "+30 nm narrowband telescope vibrations: 25.84 -> 22.22 nm (-14.0%); exact 1.000x white-noise invariance; +2.4 us RT cost @ 128 m",
        ],
        "related_reports": ["control_architecture_synthesis", "control_implementation_plan"],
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
            "`mfilt` (`modalfilter.c`) with dual-writer suppression (`PF.mr_pacer_out`).",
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
            "cacao-fpsexec-mfilt (exact ramp PSOL + aolN_modevalDM_traj)",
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
            ("cacao", "AOloopControl_PredictiveControl/eofpf_block_solver.c"),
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
            "`cacao-fpsexec-modalwhite` scores `tcorr_b0` (residual temporal correlation), `xmode_b0` (cross-mode "
            "coupling), `wfs_dm_leak_lo20` (WFS-DM / zero-point-offset alarm), and `pred_var_pct`.",
            "Paired with strict held-out metrics inside `mkEOFPF` (`.out.var_red_oos_pct`, "
            "`.out.overfit_ratio`) and fixed 4-point white-noise statistics in `modalCTRL_stats.c`.",
        ],
        "units": ["cacao-fpsexec-modalwhite", "modalCTRL_stats.c", "mkEOFPF (.out.*_oos)"],
        "variants": [
            {
                "code": "WHITE/RT",
                "summary": "Real-time async temporal correlation & zero-point-offset monitor (`modalwhite`).",
                "flags": ["--modalwhite"],
            },
            {
                "code": "WHITE/OOS",
                "summary": "Built-in held-out EOF variance reduction & overfit ratio.",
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
            ("cacao", "modalwhite", ".out.tcorr_b0"),
            ("cacao", "modalwhite", ".out.xmode_b0"),
            ("cacao", "modalwhite", ".out.wfs_dm_leak_lo20"),
            ("cacao", "modalwhite", ".out.pred_wfe_nm"),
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
        "related_reports": [
            "modalwhite_report",
            "control_architecture_synthesis",
            "predictive_control_report",
        ],
    },
    {
        "code": "BUDGET",
        "name": "Real-Time Per-Mode Residual Variance Breakdown",
        "role": "analysis",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": (
            "Live & offline Parseval 2-band PSD decomposition of per-mode on-sky residual variance "
            "into photon noise, RON, temporal lag/prediction, DC/leak, vibration, overshoot & No-PF."
        ),
        "details": [
            "A speed-optimized pure-C / SIMD / OpenMP diagnostic suite in "
            "`cacao/AOloopControl/modalbudget/` (`cacao-fpsexec-modalbudget` live daemon and "
            "`cacao-modalbudget-replay` offline FITS replay) that decomposes each AO control mode's "
            "on-sky residual variance in physical `nm^2 OPD` using `modalopt`'s exact 2-band Parseval "
            "multi-resolution PSD (`nseg_hi = 256` Hann Welch + `decim = 16`, `L_dec = 128` "
            "`sinc^-2`-deconvolved low-frequency ring).",
            "Evaluates exact parallel-PF and leaky-integrator transfer functions `|T_comb(w)|^2` and "
            "`|S_int(w)|^2` plus exact cross-mode EOF noise propagation (`[Self, Dx, Dy]` sparse "
            "translation basis + low-order coupled core or Block-EOF via OpenBLAS `SGEMM`). "
            "Separates **Photon** vs **Readout** noise via `eta_phys = i_bar / (i_bar + ron^2)` "
            "using the `pywfs_fft` reference participation ratio `n_det_lit = 1 / sum(I_ref^2)`, "
            "isolates narrowband vibrations and DC/leak droop, computes a counterfactual **No-PF "
            "Integrator** floor, and exports live `aol<N>_modal_varbudget` `[NBmode x 14]` plus "
            "self-consistency guards (**Linear Spectral Closure**, **Emp/Fisher**, and lag-`d` `rho`).",
        ],
        "units": [
            "cacao-fpsexec-modalbudget",
            "cacao-modalbudget-replay",
            "cacao-modalbudget",
            "modalbudget.bash",
        ],
        "variants": [
            {
                "code": "BUDGET/RT",
                "summary": (
                    "Async live SHM daemon (`cacao-fpsexec-modalbudget`) publishing "
                    "`aol<N>_modal_varbudget` `[NBmode x 14]` & `.out.*` at 1.9–2.8 ms/slice."
                ),
                "flags": [],
            },
            {
                "code": "BUDGET/REPLAY",
                "summary": (
                    "Zero-overhead offline FITS telemetry replay (`cacao-modalbudget-replay`) "
                    "embedded in `cacaosim-ao-report` with Ground-Truth Reconciliation."
                ),
                "flags": [],
            },
        ],
        "requires": ["PSOL"],
        "optional_requires": ["MOPT", "EOF", "PYWFS/FFT"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": [],
        "env_vars": [],
        "fps_refs": [
            ("cacao", "modalbudget", ".latency_fr"),
            ("cacao", "modalbudget", ".pf_mode"),
            ("cacao", "modalbudget", ".tau_fast"),
            ("cacao", "modalbudget", ".tau_faint"),
            ("cacao", "modalbudget", ".eta_phot"),
            ("cacao", "modalbudget", ".out.tot_sky_nm"),
            ("cacao", "modalbudget", ".out.phot_nm"),
            ("cacao", "modalbudget", ".out.ron_nm"),
            ("cacao", "modalbudget", ".out.lag_pred_nm"),
            ("cacao", "modalbudget", ".out.vib_nm"),
            ("cacao", "modalbudget", ".out.nopf_tot_nm"),
            ("cacao", "modalbudget", ".out.closure_ratio"),
            ("cacao", "modalbudget", ".out.emp_vs_fisher"),
            ("cacao", "modalbudget", ".out.solve_ms"),
        ],
        "sources": [
            ("cacao", "AOloopControl/modalbudget/modalbudget.c"),
            ("cacao", "AOloopControl/modalbudget/modalbudget_replay.c"),
            ("cacao", "AOloopControl/modalbudget/mbudget_budget.c"),
            ("cacao", "AOloopControl/modalbudget/mbudget_psd.c"),
            ("cacao", "AOloopControl/modalbudget/mbudget_eof.c"),
            ("cacao", "AOloopControl/modalbudget/mbudget_math.c"),
            ("cacao", "AOloopControl/modalbudget/mbudget_internal.h"),
        ],
        "tests": ["AOloopControl/tests/test_modalbudget.py (4/4 passed)"],
        "metrics": [
            "64-mode synthetic GT validation: Total 24.10 vs 24.10 nm, Photon 18.98 vs 18.97 nm, per-mode r = 0.981–0.994; catches OG=0.6 drop via Emp/Fisher = 1.47x",
            "AO3k/SCExAO 4-regime 30 s replay: Linear Spectral Closure 0.9916–1.0047 across all 8 stage-runs; Stg1 EOF cuts telemetry variance 77.1% (104.5 -> 50.1 nm)",
            "L1-fused 8-lane SIMD + OpenMP + OpenBLAS SGEMM: 2.81 ms/slice Stg1 (2301 m @ 1 kHz, 91x RT, 19.1x vs Python) and 1.89 ms/slice Stg2 (1232 m @ 2 kHz, 68x RT)",
        ],
        "related_reports": [
            "modalbudget_report",
            "modalwhite_report",
            "predictive_control_report",
            "control_architecture_synthesis",
        ],
    },
    {
        "code": "PYR/TLM",
        "name": "Live 29-Channel Pyramid WFS Telemetry & 6-DOF Pupil Registration",
        "role": "analysis",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Pure-C real-time 4-pupil zone photometry, Strehl proxy, 6-DOF pupil registration, quad-cell jitter, scintillation, and DM-to-pupil grid matching.",
        "details": [
            "`cacao-fpsexec-pyrwfstlm` (`pyWFStlm.c`, `pyrwfs_tlm_core.h`, `pyrwfs_tlm_engine.c`, "
            "`pyrwfs_pupreg.c`) extracts 29 live per-frame Pyramid WFS diagnostic channels (~200 Hz "
            "default stride): 10-zone flux partitioning (4 pupils, central apex diamond, H/V bridges, "
            "outer halo, far-corner background), defocus-invariant Strehl proxy, 6-DOF pupil "
            "registration (shift/scale/rotation/separation), quad-cell tip-tilt jitter, interior "
            "scintillation/curl/div, and spider-band LWE metrics.",
            "Companion `cacao-fpsexec-pywfsgridmatch` (`pyWFSgridmatch.c`) and modular cube/single "
            "pupil detectors (`pyrwfs_detect_cube*.c`, `pyrwfs_detect_single.c`, `pyrwfs_detect_align.c`, "
            "`pyrwfs_detect_xcov.c`, `pyrwfs_math.c`) auto-detect 4-pupil geometry with Voronoi/"
            "sensor cliff masking and publish live registered pupil geometry (`in_pupgeom`) into "
            "`WIND` (`mlt-windlayers`) and `PYWFS/FFT` (`pyWFSfftcal`).",
        ],
        "units": ["cacao-fpsexec-pyrwfstlm", "cacao-fpsexec-pywfsgridmatch"],
        "variants": [
            {
                "code": "PYR/TLM",
                "summary": "Live 29-channel PyWFS telemetry & 6-DOF pupil registration monitor (ON by default in all presets).",
                "flags": ["--no-pyrwfs-tlm", "--pyrwfs-stride"],
            },
            {
                "code": "PYR/GRID",
                "summary": "DM-to-4-pupil affine geometry calibration (`cacao-fpsexec-pywfsgridmatch`).",
                "flags": [],
            },
        ],
        "requires": ["SIM/PLATE"],
        "optional_requires": ["WFSBIAS"],
        "feedback_from": [],
        "excludes": [],
        "cli_flags": ["--no-pyrwfs-tlm", "--pyrwfs-stride"],
        "env_vars": [],
        "fps_refs": [],
        "sources": [
            ("cacao", "pyramidWFStools/pyWFStlm.c"),
            ("cacao", "pyramidWFStools/pyWFSgridmatch.c"),
            ("cacao", "pyramidWFStools/pyrwfs_tlm_core.h"),
            ("cacao", "pyramidWFStools/pyrwfs_tlm_engine.c"),
            ("cacao", "pyramidWFStools/pyrwfs_pupreg.c"),
            ("cacao", "pyramidWFStools/pyrwfs_detect_cube.c"),
            ("cacao", "pyramidWFStools/pyrwfs_detect_cube_coarse.c"),
            ("cacao", "pyramidWFStools/pyrwfs_detect_cube_refine.c"),
            ("cacao", "pyramidWFStools/pyrwfs_detect_single.c"),
            ("cacao", "pyramidWFStools/pyrwfs_detect_align.c"),
            ("cacao", "pyramidWFStools/pyrwfs_detect_xcov.c"),
            ("cacao", "pyramidWFStools/pyrwfs_math.c"),
        ],
        "tests": ["cacao/pyramidWFStools/tests/test_pyrwfs_tlm.py"],
        "metrics": [
            "29 live channels + 6-DOF pupil alignment + spider LWE bands powering per-sim pyrwfs.html dashboards",
            "Feeds live registered pupil geometry (in_pupgeom) directly to mlt-windlayers and pyWFSfftcal",
        ],
        "related_reports": ["unmod_pyrwfs_bias_report"],
    },
    {
        "code": "TLM",
        "name": "Telemetry Sync, Gain Opt, Polychromatic PSFR & Filter-Validity Audit",
        "role": "analysis",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Native C telemetry sync, PCA/CCA, ETF gain opt, wfsRecVar/wfsRecGain-denoised polychromatic PSFR, and mlt-pfvalid regime-validity calibration.",
        "details": [
            "Processes saved multi-rate FITS telemetry cubes (`--save-telemetry standard|speckle|truth`) "
            "in pure C via `milk-mltools`: timebase indexing and synchronization (`mlt-tlm*`), "
            "empirical transfer-function modal gain optimization (`mlt-aoopt`), polychromatic PSF "
            "reconstruction (`mlt-psfrecon`) ingesting analytical `wfsRecVar` and `wfsRecGain` "
            "telemetry from `PYWFS/FFT` for unbiased PSFR denoising, and empirical predictive-"
            "filter validity calibration (`mlt-pfvalid` -> `PF/VALID`).",
        ],
        "units": [
            "milk-fpsexec-mlt-tlmsync",
            "milk-fpsexec-mlt-aoopt",
            "milk-fpsexec-mlt-psfrecon",
            "milk-fpsexec-mlt-pfvalid",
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
                "summary": "Polychromatic focal-plane PSF reconstruction with analytical `wfsRecVar`/`wfsRecGain` denoising (`mlt.psfr`).",
                "flags": ["--psf-navg"],
            },
        ],
        "requires": ["INT"],
        "optional_requires": ["PSOL", "PYWFS/FFT", "PF/VALID"],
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
            ("milk-mltools", "mltools/pf_validity_unit.c"),
        ],
        "tests": ["test_mltools_e2e.py (11/11 passed)", "tests/test_21_regime_validity.py"],
        "metrics": ["Zero-Python C telemetry analysis suite; unbiased wfsRecVar/wfsRecGain PSFR denoising + mlt-pfvalid"],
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
        "summary": "GPU-fused polychromatic optical bench with refitted ALPAO plate PDE (1355/7.9/0.0132 Catmull-Rom), IP-S cone FPM, 20 mm reflective Lyot LLOWFS, AO188 ADC, TTMs & perturbations.",
        "details": [
            "Simulates full 3-stage Subaru AO3k + SCExAO + coronagraph + LLOWFS optics at 8 kHz "
            "sub-stepping (`oversample=4`) with a refitted 64x64 flexural + membrane ALPAO plate "
            "PDE (`dyn_mode=plate`, `f0_hz=1355 Hz`, `wave_c=7.9 m/s`, `bend_beta=0.0132`, exact-"
            "interpolating 4x4 Catmull-Rom bicubic render in `cacaosim_dm_engine.c` / "
            "`cacaosim_dm_cuda.cu`) matched to 20 kHz SCExAO interferometry.",
            "Models SCExAO's transparent Nanoscribe IP-S cone-on-pedestal coronagraph FPM "
            "(`170/200/240/290 um`, `cacaosim_coro_engine.c`) with 20 mm reflective Lyot stop "
            "(`2.222 D_pup`) feeding the +200 nm defocused LLOWFS, AO188 ADC dispersion "
            "(`cacaosim_adc.c`, Egner 2009 / Zemax), transmissive optics (`cacaosim_optic.c`), "
            "NIR & Vis PyWFS steering TTMs, and realistic telescope vibrations + thermal petaling.",
        ],
        "units": ["cacaosim (csim_htsim / modular)", "cacaosim_dm_engine.c", "cacaosim_coro_engine.c"],
        "variants": [
            {
                "code": "SIM/PLATE",
                "summary": "Refitted 64x64 coupled plate PDE DM (`1355 Hz / 7.9 m/s / 0.0132` Catmull-Rom) + IP-S cone coro + AO188 ADC.",
                "flags": ["--oversample", "--coro-fpm", "--adc-mode", "--adc-preset"],
            },
            {
                "code": "SIM/FUSED",
                "summary": "Zero-hop fused GPU DAG engine (`csim_htsim`, lockstep calibration & in-DAG wfstat).",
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
            "--coro-fpm",
            "--adc-mode",
            "--adc-preset",
            "--vis-ttm-mode",
            "--nir-ttm-mode",
            "--vib-rms-nm",
            "--petal-rms-nm",
            "--clock-skew-us",
            "--wfstat-validate",
        ],
        "env_vars": ["CACAO_HTSIM_UNIT", "CACAO_GPUINDEX", "CACAO_MVM_GPUINDEX"],
        "fps_refs": [
            ("cacaosim", "htsim", ".bench_file"),
            ("cacaosim", "htsim", ".dyn_mode"),
            ("cacaosim", "htsim", ".f0_hz"),
            ("cacaosim", "htsim", ".calib_fast"),
            ("cacaosim", "htsim", ".calib_temporal"),
            ("cacaosim", "htsim", ".vib_enable"),
            ("cacaosim", "htsim", ".petal_enable"),
            ("cacaosim", "htsim", ".adc_mode"),
            ("cacaosim", "htsim", ".wfstat_enable"),
        ],
        "sources": [
            ("cacaosim", "src/dm/cacaosim_dm_engine.c"),
            ("cacaosim", "src/dm/cacaosim_dm_cuda.cu"),
            ("cacaosim", "src/fused/cacaosim_htsim_FPS.c"),
            ("cacaosim", "src/coro/cacaosim_coro_engine.c"),
            ("cacaosim", "src/adc/cacaosim_adc.c"),
            ("cacaosim", "src/optic/cacaosim_optic.c"),
        ],
        "tests": ["test_05_ao_web_report.py", "test_10_dmpreshaper.py"],
        "metrics": ["Refitted 1355 Hz / 7.9 m/s / 0.0132 Catmull-Rom plate PDE matching 20 kHz LepICSaBL-E ALPAO 64x64 measurements"],
        "related_reports": ["dm_dynamics_report", "dm64_dyn_rm_calib"],
    },
    {
        "code": "SIM/WROT",
        "name": "5-Lambda Rytov Turbulence & Phase-Continuous Wind Slewing",
        "role": "simulation",
        "status": "verified",
        "stages": ["stg1", "stg2"],
        "summary": "Multi-layer Mauna Kea 5-lambda Rytov (fresnel=2) atmosphere with C^1 cosine regime slewing, wind meandering/gusts, and disturb_speed scaling.",
        "details": [
            "Generates polychromatic multi-layer Mauna Kea phase and scintillation amplitude screens "
            "across 5 anchor wavelengths (`--chrom-lambdas 0.65,0.75,1.22,1.65,1.85`, Rytov mode "
            "`--atmturb-fresnel 2`) via `milk-fpsexec-atmturb-mkwfs` (`atmturb_rytov.c`, "
            "`atmturb_dynwind.c`).",
            "Supports phase-continuous live wind rotation (`.wind_rot_deg`), smooth C^1 cosine "
            "multi-regime slewing (`--regime-profile standard`, `--regime-ramp-s 0.5`), wind "
            "meandering/gust bursts, and global disturbance time-dilation (`--disturb-speed`, e.g. "
            "`0.05x` in `DEFAULT-SLOW` and `DEFAULT-BRIGHT-SLOW` to isolate spatial/photon limits).",
        ],
        "units": ["milk-fpsexec-atmturb-mkwfs"],
        "variants": [
            {
                "code": "SIM/TURB",
                "summary": "Steady 5-lambda Rytov (`fresnel=2`) Mauna Kea frozen-flow + boiling turbulence.",
                "flags": ["--seeing", "--star-mag", "--phys-time", "--chrom-turb", "--atmturb-fresnel", "--disturb-speed"],
            },
            {
                "code": "SIM/WROT",
                "summary": "Multi-regime C^1 cosine slewing (`--regime-profile`) & live phase-continuous wind rotation stress tests.",
                "flags": ["--regime-profile", "--regime-ramp-s", "--wind-switch-sec", "--wind-switch-deg", "--disturb-speed"],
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
            "--chrom-turb",
            "--chrom-lambdas",
            "--atmturb-fresnel",
            "--regime-profile",
            "--regime-ramp-s",
            "--disturb-speed",
            "--wind-switch-sec",
            "--wind-switch-deg",
        ],
        "env_vars": [],
        "fps_refs": [
            ("milkatmturb", "mkwfs", ".fresnel"),
            ("milkatmturb", "mkwfs", ".chrom_lambdas"),
            ("milkatmturb", "mkwfs", ".wind_rot_deg"),
            ("milkatmturb", "mkwfs", ".wind_spd_scale"),
            ("milkatmturb", "mkwfs", ".regime_ramp_s"),
            ("milkatmturb", "mkwfs", ".wind_var"),
            ("milkatmturb", "mkwfs", ".wind_burst"),
        ],
        "sources": [
            ("AtmosphericTurbulenceSimul", "src/AtmosphericTurbulence/atmturb_wfs_stream.c"),
            ("AtmosphericTurbulenceSimul", "src/AtmosphericTurbulence/atmturb_mkwfs_FPS.c"),
            ("AtmosphericTurbulenceSimul", "src/AtmosphericTurbulence/atmturb_rytov.c"),
            ("AtmosphericTurbulenceSimul", "src/AtmosphericTurbulence/atmturb_dynwind.c"),
        ],
        "tests": ["ao3k_phases1to5_bench.py (Exp 1 +60 deg switch)", "test_01_turbulence_to_bench.py"],
        "metrics": ["5-lambda Rytov scintillation + C^1 cosine 3-regime slewing; zero phase discontinuity across wind jumps"],
        "related_reports": [],
    },
    # ------------------------------------------------------------------
    # Research Queue (Planned — Phase 6a Focal-Plane Control)
    # ------------------------------------------------------------------
    {
        "code": "HESS/CORO",
        "name": "SCExAO Real-Time Two-Channel WFS-to-PSF & Passive Control",
        "role": "planned",
        "status": "planned",
        "stages": ["stg2", "2stg"],
        "summary": "Unifies >2 kHz real-time PSFR (complementing offline TLM/PSFR), Strehl tracking & zero-probe Lyot dark-hole digging via a compact 2K+1 Two-Channel model on SCExAO's mod=0 PyWFS.",
        "details": [
            "Strictly operates on SCExAO's close-packed `120x120` non-modulated PyWFS (`mod = 0`, full "
            "`1/sqrt(I_ref)` photon-whitened `Int` frames only; no modulated pyramid, no slopes). "
            "Complements pure-C post-loop polychromatic `TLM/PSFR` (`mlt-psfrecon` with `wfsRecVar`/"
            "`wfsRecGain` denoising) by modeling each focal-plane pixel `u` in real time from the WFS "
            "PCA modal vector `a(t) in R^K` as two squared affine channels: "
            "`I(u, t) = [A0(u) + e_R(u)^T a(t)]^2 + [e_I(u)^T a(t)]^2` (`2K + 1` real parameters/px, "
            "guaranteed non-negative and Rank <= 2) via Stage 1 Stein initialization + Stage 2 LM.",
            "Under realistic low+mid+high-order WFE (`sigma_tot = 0.40`, `10^5 ph/fr`, `K = 280`), "
            "single-frame float32 CPU reconstruction runs in `0.30 ms/frame` (`3.34 kHz > 2 kHz` "
            "SCExAO loop rate) with `core R^2 = 0.941`, `1.25-4 l/D R^2 = 0.916`, and `SR MAE = 0.97 pp`, "
            "while convex zero-probe `Eq. (7c)` digs real `3.0 l/D` Lyot dark holes `18.4x` (1-DM) / "
            "`13.7x` (2-DM) below DL in `2,000` passive frames/iter (`1 s @ 2 kHz`). Future live C "
            "validation will target SCExAO's transparent Nanoscribe IP-S cone-on-pedestal FPM "
            "(`170-290 um`) + 20 mm reflective Lyot LLOWFS modeled in `SIM/PLATE`.",
        ],
        "units": ["algo/wfspsf_hessian", "scripts/studies/wfspsf_hessian (milk-mltools C port planned)"],
        "variants": [
            {
                "code": "HESS/2CH",
                "summary": "Flagship Global Two-Channel `(A0, e_R, e_I)` model (`2K + 1` params/px, shrinkage initialization + nonlinear least squares) on `mod=0` whitened `Int` PCA modes (`>3 kHz` real-time CPU inference, PSD Rank-2 `H_Omega`).",
                "flags": ["--save-telemetry"],
            },
            {
                "code": "HESS/GRIC",
                "summary": "Adaptive Local Regime Two-Channel atlas (`libgric` in `d = 3-6` physical key space, gauge-shifted global-prior shrinkage, `1-NN` or Top-`m` intensity blend) extending validity to strong low-order, variable seeing & LWE petaling.",
                "flags": ["--save-telemetry"],
            },
            {
                "code": "HESS/STRUCT",
                "summary": "Multi-sensor structured quadratic fusion (`LLOWFS + unmod WFS1/2` radial energy bands, 43 features, scales to `K > 1000`).",
                "flags": ["--save-telemetry"],
            },
        ],
        "requires": ["PSOL", "TLM"],
        "optional_requires": ["ZPO", "SIM/PLATE"],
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
        "tests": ["TP-6a (planned): live cacaosim SCExAO IP-S cone FPM / mod=0 Int Two-Channel real-time PSFR & Lyot DH nulling"],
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
        "code": "DM/BASIS",
        "name": "DM-Orthogonal Basis + Petal Pinning",
        "role": "calibration",
        "zone": "calib_offline_base",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12)],
        "opt": ["PYWFS/FFT", "PETAL"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "dm-basis",
        "doc_anchor": "opt-dm-basis-four",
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
        "name": "Stage-2 Passive Cross-Stage Calib",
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
        "code": "PYWFS/FFT",
        "name": "Cal-FFT-GN Fourier PyWFS Solver",
        "role": "loop_operation",
        "zone": "ctrl_wfs",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12)],
        "opt": ["DM/BASIS", "WFS/UNMOD"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "pywfs-fft",
        "doc_anchor": "opt-pywfs-fft-lap",
    },
    {
        "code": "PYWFS/RNULL",
        "name": "Cal-FFT-GN R_null Null-Space Reg",
        "role": "loop_operation",
        "zone": "ctrl_wfs",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["PYWFS/FFT"]],
        "opt": ["DM/BASIS", "MOPT"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "pywfs-fft",
        "doc_anchor": "opt-pywfs-fft-rnull",
    },
    {
        "code": "WFSBIAS",
        "name": "Dynamic Outer-Cross WFS Bias Comp",
        "role": "loop_operation",
        "zone": "ctrl_wfs",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_RM_12)],
        "opt": ["WFS/UNMOD"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "wfsbias",
        "doc_anchor": "opt-wfsbias-e2",
    },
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
        "code": "FGATE",
        "name": "Live Wavefront-Sensitivity Gate W_k",
        "role": "loop_operation",
        "zone": "ctrl_wfs",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["PYWFS/FFT"], list(_INT_ANY), list(_PSOL_ANY)],
        "opt": ["EOF/BASE", "MOPT", "CMODES/ROT"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "fgate",
        "doc_anchor": "opt-fgate-auto",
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
        "name": "ZOH-Centered Damping Prior",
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
        "name": "Decayed Covariance Memory",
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
        "name": "Regime-Weighted Covariance Library",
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
        "code": "EOF/VALID",
        "name": "Regime Validity & Learned Distance",
        "role": "online_calib",
        "zone": "ctrl_eof_ext",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [["EOF/BASE"]],
        "opt": ["EOF/REG", "WIND"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "pf-valid",
        "doc_anchor": "opt-pf-valid-online",
    },
    {
        "code": "EOF/WIND",
        "name": "Wind Physics-Covariance Prior",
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
        "name": "Inner H1hp Rotation [A_in; A_out]",
        "role": "loop_operation",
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
        "name": "Inner Dual-Gated AR(P<=128) Notch",
        "role": "loop_operation",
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
        "name": "2-8 kHz DM Pre-Shaper (K0-4 + S_STAT)",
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
        "code": "PETAL",
        "name": "Passive / Vernier Petal Unwrap + LWE",
        "role": "loop_operation",
        "zone": "ctrl_dm",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [list(_INT_ANY)],
        "opt": ["WFSBIAS", "DM/BASIS"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "petal",
        "doc_anchor": "opt-petal-vern",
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
        "code": "PYR/TLM",
        "name": "Live 29-Ch PyWFS TLM & 6-DOF Reg",
        "role": "analysis",
        "zone": "diag",
        "stage_req": {"mode": "any", "stages": ["stg1", "stg2"]},
        "req_clauses": [],
        "opt": ["WFSBIAS", "WIND"],
        "fb_in": [],
        "excl": [],
        "doc_slug": "pyr-tlm",
        "doc_anchor": "opt-pyr-tlm",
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
    "stages": ["stg1", "stg2", "stg3"],
    "codes": [
        "SIM/FUSED",
        "SIM/PLATE",
        "SIM/WROT",
        "WFS/UNMOD",
        "MLAT",
        "SRM",
        "RM/FAST",
        "RM/DIR",
        "DM/BASIS",
        "3DRM/MIMO",
        "OG/POKE",
        "MOPT",
        "WIND",
        "PYWFS/FFT",
        "PYWFS/RNULL",
        "WFSBIAS",
        "INT/MGAIN",
        "PSOL/2TAP",
        "EOF/BASE",
        "EOF/ZOH",
        "EOF/MEM",
        "EOF/REG",
        "EOF/VALID",
        "EOF/WIND",
        "SL/GLOBAL",
        "SL/CLUST",
        "CMODES/ROT",
        "CMODES/NOTCH",
        "PRESH/4K",
        "PETAL",
        "ZPO/FIX",
        "WHITE/RT",
        "WHITE/OOS",
        "PYR/TLM",
        "TLM/SYNC",
        "TLM/OPT",
        "TLM/PSFR",
    ],
    "notes": (
        "3-Stage (AO3k 1 kHz + SCExAO 2 kHz + LLOWFS), m=8, 1x wind, "
        "unmodulated 0 l/D PyWFS with Cal-FFT-GN (R_null), Track-B dm-fourier (+BFS petal pin), "
        "WFSbias, Coordinated ModalOpt + Parallel PF.mode=1, "
        "Block-EOF(B=32, P=24) + ZOH1/2 + EOF/MEM + EOF/REG + Empirical Validity + Wind prior + "
        "OG/POKE (warmup-only) + Cascaded Self-Learning (kmax=16, nl_mode=1) + "
        "CMODES (Stg1+2, H1hp + AR(96) notch) + S_STAT DM1 Pre-Shaper + "
        "Vernier Petal Control + Native Modal ZPO + 29-Ch PyWFS TLM + AO188 ADC."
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
        "WFSBIAS",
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
        "PETAL",
        "WHITE/RT",
        "WHITE/OOS",
        "PYR/TLM",
        "TLM/SYNC",
        "TLM/OPT",
        "TLM/PSFR",
    ],
    "notes": (
        "Stage 1 only (AO3k 1 kHz, Stage 2 SCExAO & Stage 3 LLOWFS open), m=8, 1x wind, "
        "unmodulated 0 l/D PyWFS, WFSbias, Block-EOF(B=32, P=24) + ZOH ridge + EOF/MEM + "
        "EOF/REG + Wind prior + Stage-1 Online OG (OG/POKE) + Cascaded Self-Learning + "
        "DM1 Pre-Shaper + Passive Petal Control + 29-Ch PyWFS TLM + AO188 ADC."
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

    cm1_basis = str(opts.get("cm1_basis") or "").strip().lower()
    cm2_basis = str(opts.get("cm2_basis") or "").strip().lower()
    cm1_pin_petals = _as_bool_flag(opts.get("cm1_pin_petals"), default=False)
    has_dm_basis = (
        cm1_basis in ("dm-fourier", "dm-kl")
        or (stg2_on and cm2_basis in ("dm-fourier", "dm-kl"))
        or cm1_pin_petals
    )
    if has_dm_basis:
        _add("DM/BASIS")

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

    # 4. WFS Reconstructor, Bias Comp, Core Integrator & PSOL
    wfs1_recon = str(opts.get("wfs1_recon") or "mvm").strip().lower()
    wfs2_recon = str(opts.get("wfs2_recon") or "mvm").strip().lower()
    fft_on = (wfs1_recon == "fft") or (stg2_on and wfs2_recon == "fft")
    fft_reg_mode = int(_as_float(opts.get("fft_reg_mode"), 0.0))
    if fft_on:
        _add("PYWFS/FFT")
        if fft_reg_mode == 1:
            _add("PYWFS/RNULL")

    wfs_bias_on = _as_bool_flag(opts.get("wfs_bias"), default=False)
    if wfs_bias_on:
        _add("WFSBIAS")

    mg_alpha = _as_float(opts.get("mgain_alpha"), 0.8)
    mg_floor = _as_float(opts.get("mgain_floor"), 0.1)
    _add("INT/MGAIN" if (mg_alpha > 0.0 or mg_floor < 1.0) else "INT/LEAK")

    if dynpsol1 and "diag" not in dynpsol1.lower():
        _add("PSOL/MIMO")
    elif dynpsol1 or dynpsol2:
        _add("PSOL/DIAG")
    else:
        _add("PSOL/2TAP")

    if fft_on and _as_bool_flag(opts.get("fgate_enable"), default=False):
        _add("FGATE")

    # 5. Online Calibration (In-Loop)
    if _as_bool_flag(opts.get("online_og1"), default=False):
        _add("OG/POKE")
    modalopt_on = _as_bool_flag(opts.get("modalopt"), default=False)
    if modalopt_on:
        _add("MOPT")
    live_2wfs_s = _as_float(opts.get("live_2wfs1dm_sec"), 0.0)
    if live_2wfs_s > 0.0 and stg2_on:
        c2_meth = str(c2d.get("method") or "ivdiff").lower()
        _add("2WFS/W" if "whiten" in c2_meth else "2WFS/IV")
    wind_on = _as_bool_flag(opts.get("windlayers1"), default=False)
    if wind_on:
        _add("WIND")

    # 6. Predictive Control, Empirical Validity & Cascaded Self-Learning
    pred_on = _as_bool_flag(opts.get("predictive"), default=bool(pc.get("enabled")))
    pf_mode = str(opts.get("pf_mode") or pc.get("pf_mode") or "ar").strip().lower()
    pf_blend_mode = str(opts.get("pf_blend_mode") or "convex").strip().lower()
    pf_diff_basis = _as_bool_flag(opts.get("pf_diff_basis"), default=False)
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
        if (
            _as_bool_flag(opts.get("pf_regime_act_scale"), default=False)
            or _as_bool_flag(opts.get("pf_regime_merge"), default=False)
            or _as_bool_flag(opts.get("pf_regime_bw_adapt"), default=False)
            or _as_bool_flag(opts.get("pf_regime_metric_adapt"), default=False)
            or pf_diff_basis
        ):
            _add("EOF/VALID")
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

    # 7. Inner Control Modes (CMODES)
    cmodes_stg1 = _as_bool_flag(opts.get("cmodes_enable"), default=False)
    cmodes_stg2 = stg2_on and _as_bool_flag(opts.get("cmodes_stage2"), default=False)
    cmodes_on = cmodes_stg1 or cmodes_stg2
    if cmodes_on:
        _add("CMODES/ROT")
        if "cmodes_notch" in opts:
            cmodes_notch_on = _as_bool_flag(opts.get("cmodes_notch"), default=True)
        else:
            cmodes_notch_on = _as_float(opts.get("cmodes_nbnotch"), 16.0) > 0.0
        if cmodes_notch_on:
            _add("CMODES/NOTCH")

    # 8. DM Control & Multi-Stage Actuation
    if eof_on and _as_bool_flag(opts.get("mr_dm1"), default=False):
        _add("DM/MR")
    if has_presh and dm1_plate and has_3drm_mimo:
        _add("PRESH/4K")
    petal_on = _as_bool_flag(opts.get("petal_ctrl"), default=False)
    if petal_on:
        _add("PETAL")
    if stg2_on and stg3_on:
        _add("ZPO/OG" if ("2WFS/IV" in codes or "2WFS/W" in codes) else "ZPO/FIX")

    # 9. Diagnostics & Telemetry
    if _as_bool_flag(opts.get("run_modalwhite"), default=bool(mw_stats.get("enabled"))):
        _add("WHITE/RT")
    if eof_on:
        s1_pf = pf_stats.get("stage1") if isinstance(pf_stats.get("stage1"), dict) else {}
        s2_pf = pf_stats.get("stage2") if isinstance(pf_stats.get("stage2"), dict) else {}
        if _as_float(s1_pf.get("rms_pred_oos"), 0.0) > 0.0 or _as_float(s2_pf.get("rms_pred_oos"), 0.0) > 0.0:
            _add("WHITE/OOS")

    if "pyrwfs_tlm" in opts:
        pyrwfs_tlm_on = _as_bool_flag(opts.get("pyrwfs_tlm"), default=False)
    else:
        pyrwfs_tlm_on = (sim_dir / "pyrwfs_tlm_summary.json").is_file()
    if pyrwfs_tlm_on:
        _add("PYR/TLM")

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

    # Target magnitude & disturbance speed (cleanly distinguishes DEFAULT / BRIGHT / SLOW / BRIGHT-SLOW)
    raw_mag = opts.get("star_mag")
    star_mag_val = _as_float(raw_mag, 8.0) if raw_mag not in (None, "") else 8.0
    mag_tag = f"m={star_mag_val:g} (bright)" if star_mag_val <= 6.5 else f"m={star_mag_val:g}"
    disturb_spd = _as_float(opts.get("disturb_speed"), 1.0)
    if disturb_spd > 0.0 and abs(disturb_spd - 1.0) > 1e-4:
        spd_tag = f"{disturb_spd:g}x speed (slow)" if disturb_spd < 0.5 else f"{disturb_spd:g}x speed"
    else:
        spd_tag = "1x wind"
    note_parts.append(f"{mag_tag}, {spd_tag}")

    mod_lbl = "unmodulated 0 l/D" if unmod else "modulated 3 l/D"
    if fft_on:
        reg_lbl = "R_null" if fft_reg_mode == 1 else "Laplacian"
        note_parts.append(f"{mod_lbl} Cal-FFT-GN ({reg_lbl})")
    else:
        note_parts.append(f"{mod_lbl} PyWFS MVM")

    if has_dm_basis:
        b_lbl = cm1_basis or cm2_basis or "dm-basis"
        note_parts.append(f"{b_lbl} (+BFS petal pin)" if cm1_pin_petals else b_lbl)

    if modalopt_on and pf_blend_mode == "parallel":
        note_parts.append("ModalOpt + Parallel PF.mode=1")
    elif modalopt_on:
        note_parts.append("ModalOpt")

    if eof_on:
        blk = int(_as_float(opts.get("pf_blocksize"), _as_float(pc.get("pf_blocksize"), 32)))
        ord_p = int(_as_float(opts.get("pf_order"), _as_float(pc.get("pf_order"), 24)))
        eof_lbl = f"Block-EOF(B={blk}, P={ord_p})"
        if pf_diff_basis:
            eof_lbl += " + diff_basis"
        if "EOF/VALID" in ordered_codes:
            eof_lbl += " + Empirical Validity"
        note_parts.append(eof_lbl)

    if "SL/CLUST" in ordered_codes:
        note_parts.append("Cascaded Self-Learning")

    if cmodes_on:
        cm_st = "Stg1+2" if (cmodes_stg1 and cmodes_stg2) else ("Stg2" if cmodes_stg2 else "Stg1")
        cm_ord = int(_as_float(opts.get("cmodes_order"), 96.0))
        if "CMODES/NOTCH" in ordered_codes:
            note_parts.append(f"CMODES ({cm_st}, AR({cm_ord}))")
        else:
            note_parts.append(f"CMODES ({cm_st}, Q-rot)")

    if wfs_bias_on:
        note_parts.append("WFSbias")
    if "PRESH/4K" in ordered_codes:
        note_parts.append("DM1 Pre-Shaper")
    if petal_on:
        vern_on = stg2_on and _as_bool_flag(opts.get("petal_vernier"), default=False)
        note_parts.append("Vernier Petal Control" if vern_on else "Passive Petal Control")
    vis_ttm = str(opts.get("vis_ttm_mode") or "").strip().lower()
    if stg2_on and vis_ttm and vis_ttm != "off":
        note_parts.append(f"Vis PyWFS TTM ({vis_ttm})")
    if pyrwfs_tlm_on:
        note_parts.append("29-Ch PyWFS TLM")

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
