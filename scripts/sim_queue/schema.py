#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Strict JSON job parameter validator, CLI argv builder, and deduplication hashing."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from report_site.extractors.options_catalog import (
    RUNNER_CLI_OPTIONS,
    make_runner_opt_anchor,
)


class ValidationError(ValueError):
    """Raised when a submitted simulation job configuration violates schema or tier bounds."""


# Flags that accept filesystem paths, keep huge raw cubes, or print help instead of running.
BLOCKED_OPTION_KEYS: frozenset[str] = frozenset(
    {
        "outdir",
        "save_rm",
        "load_rm",
        "telemetry_dir",
        "keep_telemetry",
        "compare_modes",
        "dm1_preshaper",
        "dynpsol1",
        "dynpsol2",
        "pf_fx1",
        "pf_fx2",
        "pf_dmmodes1",
        "help",
    }
)

# Explicit choice sets for runner string options that are enumerated in sim-ao3k-scexao.milk.
STRING_ENUM_CHOICES: dict[str, tuple[str, ...]] = {
    "preset": ("DEFAULT", "STAGE1"),
    "regime_profile": ("none", "standard"),
    "petal_use_sign": ("auto", "0", "1"),
    "petal_enable_at": ("warmup", "science"),
    "imr_mode": ("pupil_track", "field_track"),
    "adc_mode": ("lut", "retracted", "manual", "shm", "lut_plus_shm"),
    "adc_preset": ("ao188", "ao188_nominal", "ao188_zemax", "snell_doublet"),
    "adc_opt_band": ("whole", "H", "J", "z", "K'", "K", "vis"),
    "adc_mech": ("ideal", "realistic"),
    "vis_ttm_mode": ("closed", "stage2", "ff+stage2", "ff+closed", "feedforward", "off"),
}

# Safe regexes for compact numeric/spec CSV strings (no whitespace or shell metacharacters).
_CSV_FLOATS_RE = re.compile(r"^-?\d+(?:\.\d+)?(?:,-?\d+(?:\.\d+)?){0,15}$")
_PETAL_INJECT_RE = re.compile(r"^[0-9a-zA-Z_.,:=+-]{1,96}$")

STRING_PATTERNS: dict[str, re.Pattern[str]] = {
    "adc_angles": _CSV_FLOATS_RE,
    "adc_lut_err": _CSV_FLOATS_RE,
    "chrom_lambdas": _CSV_FLOATS_RE,
    "petal_test_inject": _PETAL_INJECT_RE,
}

# Explicit numeric bounds (min, max) for key runtime/physics parameters.
NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "seeing": (0.10, 3.00),
    "star_mag": (-2.0, 16.0),
    "phys_time": (0.5, 60.0),
    "wall_rate": (10.0, 5000.0),
    "calib_rate": (10.0, 5000.0),
    "oversample": (0, 8),
    "clock_skew_us": (-2000.0, 2000.0),
    "wfs1_mod_rad": (0.0, 20.0),
    "wfs2_mod_rad": (0.0, 20.0),
    "wfs1_rate": (100.0, 4000.0),
    "mr_substeps": (1, 16),
    "mr_vel_gain": (0.0, 5.0),
    "mr_vel_reg_mult": (0.0, 50.0),
    "wfs_dark_adu": (0.0, 10000.0),
    "wfs_bias_gain": (0.0, 2.0),
    "wfs_bias_ema": (0.0005, 1.0),
    "gain1": (0.0, 1.5),
    "gain2": (0.0, 1.5),
    "gain3": (0.0, 1.5),
    "mult1": (0.5, 1.0),
    "mult2": (0.5, 1.0),
    "mult3": (0.5, 1.0),
    "mgain_alpha": (0.0, 5.0),
    "mgain_floor": (0.0, 1.0),
    "mgain_tt": (0.0, 5.0),
    "svdlim1": (1e-5, 0.5),
    "svdlim2": (1e-5, 0.5),
    "svdlim3": (1e-5, 0.5),
    "psol_og1": (0.01, 5.0),
    "zpo_og": (0.0, 5.0),
    "pf_blocksize": (1, 512),
    "pf_mix": (0.0, 1.0),
    "pf_mix1": (0.0, 1.0),
    "pf_mix2": (0.0, 1.0),
    "pf_order": (1, 64),
    "pf_reg": (1e-6, 10.0),
    "pf_reg2": (1e-6, 10.0),
    "pf_maxnorm2": (0.0, 100.0),
    "pf_nbtrain1": (128, 100000),
    "pf_nbtrain2": (128, 100000),
    "pf_minsamples1": (64, 100000),
    "pf_minsamples2": (64, 100000),
    "pf_warmup_sec": (0.0, 90.0),
    "pf_mgain_exp": (0.0, 3.0),
    "pf_mgain_exp2": (0.0, 3.0),
    "modalopt_alpha_min": (0.5, 0.9995),
    "modalopt_pf_mix_max": (0.0, 1.0),
    "modalopt_pf_mix_max2": (0.0, 1.0),
    "modalopt_pf_prior_w": (0.0, 1.0),
    "nbloop": (1, 4),
    "selfrm_modes": (1, 1024),
    "selfrm_iter": (1, 3),
    "psf_navg": (1, 1000),
    "sysid_modes": (1, 512),
    "sysid_whiten_order": (0, 32),
    "og1_ampl": (1e-4, 0.2),
    "og1_nbmode": (1, 1024),
    "og1_stride": (1, 64),
    "og1_hold": (1, 32),
    "live_2wfs1dm_sec": (0.0, 30.0),
    "mult_tt": (0.5, 1.0),
    "mmult_floor": (0.5, 1.0),
    "mmult_alpha": (0.0, 5.0),
    "dmmask_rmax": (0.1, 1.5),
    "dmmask_rmax2": (0.1, 32.0),
    "dmmask_rmin": (0.0, 0.9),
    "wfsmask_dilate": (0.0, 10.0),
    "wfsmask_dilate2": (0.0, 10.0),
    "pf_mix_tt": (0.0, 1.0),
    "pf_lo_nmode": (0, 64),
    "pf_diff_nmode": (0, 256),
    "pf_diff_order": (0, 32),
    "pf_diff_reg": (1e-6, 10.0),
    "pf_diff_maxnorm2": (0.0, 100.0),
    "pf_diff_maxdcgain": (0.0, 1.0),
    "pf_gram_halflife": (0, 400000),
    "pf_gram_halflife2": (0, 400000),
    "pf_regime_kmax": (0, 32),
    "pf_regime_kappa": (0.0, 1.0),
    "pf_regime_bw": (0.1, 50.0),
    "pf_regime_rlim": (0.1, 50.0),
    "pf_n_prior": (0.0, 100000.0),
    "pf_wl_switch_decay": (0.0, 1.0),
    "regime_ramp_s": (0.0, 10.0),
    "wind_switch_sec": (0.0, 60.0),
    "wind_switch_deg": (-360.0, 360.0),
    "selflearn_modes": (1, 512),
    "selflearn_kmax": (1, 64),
    "selflearn_nl_mode": (0, 2),
    "pyrwfs_stride": (1, 200),
    "petal_alpha": (0.0, 1.0),
    "petal_warmup": (0, 20000),
    "petal_th_even": (0.0, 5.0),
    "petal_th_sign": (0.0, 5.0),
    "petal_fast_alpha": (0.0, 1.0),
    "petal_fast_warmup": (0, 20000),
    "petal_fast_th_even": (0.0, 5.0),
    "petal_fast_th_sign": (0.0, 5.0),
    "petal_fast_th_con": (0.0, 5.0),
    "petal_fast_dwell": (0, 1000),
    "petal_abort_win": (0, 10000),
    "petal_verify_win": (0, 10000),
    "petal_base_alpha": (0.0, 1.0),
    "petal_v2_th": (0.0, 5.0),
    "petal_v2_ev_th": (0.0, 5.0),
    "petal_v2_dwell": (0, 1000),
    "petal_off_gain": (0.0, 1.0),
    "zenith_deg": (0.0, 70.0),
    "disp_pa_deg": (-360.0, 360.0),
    "parallactic_rate_dps": (-2.0, 2.0),
    "chrom_turb": (0, 1),
    "atmturb_fresnel": (0, 2),
    "vis_ttm_gain": (0.0, 2.0),
    "vis_ttm_period": (0.01, 20.0),
    "wind_var_scale": (0.0, 5.0),
    "wind_burst_scale": (0.0, 5.0),
    "vib_rms_nm": (0.0, 1000.0),
    "petal_rms_nm": (0.0, 5000.0),
    "petal_tau_s": (0.1, 60.0),
}

# Per-tier caps applied on top of global numeric bounds.
TIER_PARAM_CAPS: dict[str, dict[str, float]] = {
    "collaborator": {
        "phys_time": 30.0,
        "pf_warmup_sec": 30.0,
        "oversample": 4,
        "nbloop": 2,
        "selfrm_iter": 2,
    },
    "group": {
        "phys_time": 45.0,
        "pf_warmup_sec": 45.0,
        "oversample": 8,
        "nbloop": 3,
        "selfrm_iter": 3,
    },
    "admin": {
        "phys_time": 60.0,
        "pf_warmup_sec": 60.0,
        "oversample": 8,
        "nbloop": 4,
        "selfrm_iter": 3,
    },
}

_LABEL_RE = re.compile(r"^[a-zA-Z0-9 _.:/()+-]{1,80}$")
_SLUG_SANITIZE_RE = re.compile(r"[^a-z0-9]+")


def _build_option_index() -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for opt in RUNNER_CLI_OPTIONS:
        key = str(opt.get("key") or "").strip()
        flag = str(opt.get("flag") or "").strip()
        if not key or not flag or key in BLOCKED_OPTION_KEYS:
            continue
        primary_flag = flag.split(",")[-1].strip()
        if not primary_flag.startswith("--"):
            continue
        otype = str(opt.get("type") or "str")
        choices = opt.get("choices")
        if choices is None and key in STRING_ENUM_CHOICES:
            choices = list(STRING_ENUM_CHOICES[key])
            otype = "choice"
        idx[key] = {
            "key": key,
            "flag": primary_flag,
            "type": otype,
            "choices": list(choices) if isinstance(choices, (list, tuple)) else None,
            "default": str(opt.get("default") or ""),
            "group": str(opt.get("group") or "Other"),
            "tier": str(opt.get("tier") or "advanced"),
            "label": str(opt.get("label") or primary_flag),
            "description": str(opt.get("description") or ""),
            "arg": str(opt.get("arg") or ""),
            "anchor": make_runner_opt_anchor(primary_flag),
            "bounds": NUMERIC_BOUNDS.get(key),
        }
    return idx


OPTION_INDEX: dict[str, dict[str, Any]] = _build_option_index()


def sanitize_label(raw: Any) -> str:
    """Validate and normalize a human-readable run label."""
    text = str(raw or "").strip()
    if not text:
        return "Custom AO3k+SCExAO Run"
    if len(text) > 80:
        raise ValidationError("Run label must be <= 80 characters")
    if not _LABEL_RE.match(text):
        raise ValidationError(
            "Run label contains unsupported characters "
            "(allowed: letters, digits, spaces, _ . : / ( ) + -)"
        )
    return text


def slugify_label(label: str, fallback: str = "run") -> str:
    """Convert a label into a safe lowercase slug segment."""
    s = _SLUG_SANITIZE_RE.sub("_", label.lower()).strip("_")
    return (s[:36].strip("_") or fallback)


def _coerce_bool(key: str, raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        lo = raw.strip().lower()
        if lo in ("1", "true", "yes", "on"):
            return True
        if lo in ("0", "false", "no", "off", ""):
            return False
    raise ValidationError(f"Option '{key}' expects a boolean")


def _coerce_int(key: str, raw: Any) -> int:
    if isinstance(raw, bool):
        raise ValidationError(f"Option '{key}' expects an integer, not boolean")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw.is_integer() and math.isfinite(raw):
        return int(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            fval = float(raw.strip())
        except ValueError as exc:
            raise ValidationError(f"Option '{key}' expects an integer") from exc
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValidationError(f"Option '{key}' expects an integer")
        return int(fval)
    raise ValidationError(f"Option '{key}' expects an integer")


def _coerce_float(key: str, raw: Any) -> float:
    if isinstance(raw, bool):
        raise ValidationError(f"Option '{key}' expects a float, not boolean")
    try:
        fval = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Option '{key}' expects a finite number") from exc
    if not math.isfinite(fval):
        raise ValidationError(f"Option '{key}' must be finite")
    return fval


def validate_job_params(
    raw_params: Any,
    *,
    tier: str = "collaborator",
    max_phys_time_override: float | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate raw JSON params against allowlist + tier caps and build safe CLI argv.

    Returns (normalized_params, argv_flags) where argv_flags are flags to pass to
    `./scripts/run-ao3k-scexao.sh` (excluding `--outdir`, which the worker controls).
    """
    if not isinstance(raw_params, dict):
        raise ValidationError("Job params must be a JSON object")
    if len(raw_params) > 120:
        raise ValidationError("Too many parameters in request (max 120)")

    caps = dict(TIER_PARAM_CAPS.get(tier, TIER_PARAM_CAPS["collaborator"]))
    if max_phys_time_override is not None and max_phys_time_override > 0:
        caps["phys_time"] = min(60.0, float(max_phys_time_override))

    normalized: dict[str, Any] = {}
    for raw_key, raw_val in raw_params.items():
        key = str(raw_key).strip()
        if key in BLOCKED_OPTION_KEYS:
            raise ValidationError(
                f"Option '{key}' is managed by the worker and cannot be set by users"
            )
        spec = OPTION_INDEX.get(key)
        if spec is None:
            raise ValidationError(f"Unknown or unsupported option '{key}'")
        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            continue

        otype = spec["type"]
        if otype == "bool":
            bval = _coerce_bool(key, raw_val)
            if bval:
                normalized[key] = True
        elif otype == "int":
            ival = _coerce_int(key, raw_val)
            bounds = spec.get("bounds")
            lo, hi = (int(bounds[0]), int(bounds[1])) if bounds else (-1000000, 1000000)
            if key in caps:
                hi = min(hi, int(caps[key]))
            if ival < lo or ival > hi:
                raise ValidationError(
                    f"Option '{key}' value {ival} out of allowed range [{lo}, {hi}] "
                    f"for tier '{tier}'"
                )
            normalized[key] = ival
        elif otype == "float":
            fval = _coerce_float(key, raw_val)
            bounds = spec.get("bounds")
            lo, hi = (float(bounds[0]), float(bounds[1])) if bounds else (-1e6, 1e6)
            if key in caps:
                hi = min(hi, float(caps[key]))
            if fval < lo or fval > hi:
                raise ValidationError(
                    f"Option '{key}' value {fval} out of allowed range [{lo}, {hi}] "
                    f"for tier '{tier}'"
                )
            normalized[key] = round(fval, 8)
        elif otype == "choice":
            sval = str(raw_val).strip()
            choices = spec.get("choices") or []
            if sval not in choices:
                raise ValidationError(
                    f"Option '{key}' value '{sval}' must be one of: {', '.join(choices)}"
                )
            if key == "save_telemetry" and sval == "truth" and tier == "collaborator":
                raise ValidationError(
                    "Option 'save_telemetry=truth' requires 'group' or 'admin' tier "
                    "(use 'speckle', 'standard', or 'none')"
                )
            normalized[key] = sval
        else:
            sval = str(raw_val).strip()
            pat = STRING_PATTERNS.get(key)
            if pat is None:
                raise ValidationError(f"String option '{key}' is not enabled for web jobs")
            if not pat.match(sval):
                raise ValidationError(
                    f"Option '{key}' value '{sval}' failed safety format validation"
                )
            normalized[key] = sval

    # Publication-grade default: if neither preset nor phys_time is explicitly set, default to 10s.
    if "phys_time" not in normalized and "preset" not in normalized:
        normalized["phys_time"] = min(10.0, float(caps.get("phys_time", 10.0)))

    # Keep bench_mode=modular restricted to short/group runs unless explicitly desired.
    if normalized.get("bench_mode") == "modular" and tier == "collaborator":
        if float(normalized.get("phys_time", 10.0)) > 5.0:
            raise ValidationError(
                "Modular bench mode (--bench-mode modular) is capped at phys_time <= 5.0 s "
                "for collaborator tier; use 'fused' for full 10 s runs"
            )

    argv = build_cli_argv(normalized)
    return normalized, argv


def build_cli_argv(normalized_params: dict[str, Any]) -> list[str]:
    """Convert validated normalized params dict into a deterministic CLI argv list."""
    argv: list[str] = []
    # Always place --preset first so explicit overrides follow in deterministic key order.
    if "preset" in normalized_params:
        argv.extend(["--preset", str(normalized_params["preset"])])

    for key in sorted(normalized_params.keys()):
        if key == "preset":
            continue
        spec = OPTION_INDEX[key]
        val = normalized_params[key]
        flag = str(spec["flag"])
        if spec["type"] == "bool":
            if val:
                argv.append(flag)
        else:
            argv.extend([flag, str(val)])
    return argv


def compute_params_hash(normalized_params: dict[str, Any], code_rev: str = "") -> str:
    """Compute a stable SHA-256 deduplication hash for (normalized_params, code_rev)."""
    payload = {
        "code_rev": str(code_rev or "").strip(),
        "params": normalized_params,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def estimate_runtime_sec(normalized_params: dict[str, Any]) -> int:
    """Estimate wall-clock duration [s] on scexaoda for queue ETA display."""
    preset = str(normalized_params.get("preset") or "")
    default_phys = 30.0 if preset in ("DEFAULT", "STAGE1") else 10.0
    phys = float(normalized_params.get("phys_time", default_phys))
    no_stage2 = bool(normalized_params.get("no_stage2")) or preset == "STAGE1"
    modular = str(normalized_params.get("bench_mode") or "fused") == "modular"
    predictive = bool(normalized_params.get("predictive")) or preset in ("DEFAULT", "STAGE1")
    pf_mode = str(
        normalized_params.get("pf_mode")
        or ("eof" if preset in ("DEFAULT", "STAGE1") else "ar")
    )
    default_warmup = (
        30.0
        if preset in ("DEFAULT", "STAGE1")
        else (14.0 if (predictive and pf_mode == "eof") else (2.0 if predictive else 0.0))
    )
    pf_warmup = float(normalized_params.get("pf_warmup_sec", default_warmup))
    no_selfrm = bool(normalized_params.get("no_selfrm"))

    # Empirical scexaoda RTX PRO 6000 scaling:
    # Calibration + bench setup + analysis/report ~= 165-225 s (100 s for Stage-1 only).
    base_s = 100.0 if no_stage2 else 210.0
    if no_selfrm:
        base_s -= 30.0
    if bool(normalized_params.get("no_fast_calib")):
        base_s += 55.0

    # Wall/phys ratio: ~7.0x (Stage-1) to ~11.0x (2-stage + EOF/MEM+REG), ~2.2x slower if modular.
    wall_per_phys = 7.0 if no_stage2 else (11.0 if (predictive and pf_mode == "eof") else 8.0)
    if modular:
        wall_per_phys *= 2.2

    total = base_s + (phys + pf_warmup * 0.90) * wall_per_phys
    return int(max(45, round(total)))


def export_runner_schema_for_ui() -> dict[str, Any]:
    """Export safe option metadata + tier limits for the static /run/ web page."""
    options_list: list[dict[str, Any]] = []
    for opt in RUNNER_CLI_OPTIONS:
        key = str(opt.get("key") or "")
        spec = OPTION_INDEX.get(key)
        if spec is None:
            continue
        item: dict[str, Any] = {
            "key": spec["key"],
            "flag": spec["flag"],
            "type": spec["type"],
            "default": spec["default"],
            "group": spec["group"],
            "tier": spec["tier"],
            "label": spec["label"],
            "description": spec["description"],
            "anchor": spec["anchor"],
        }
        if spec["choices"]:
            item["choices"] = spec["choices"]
        if spec["bounds"]:
            item["min"] = spec["bounds"][0]
            item["max"] = spec["bounds"][1]
        options_list.append(item)
    return {
        "options": options_list,
        "blocked_keys": sorted(BLOCKED_OPTION_KEYS),
        "tier_caps": TIER_PARAM_CAPS,
    }
