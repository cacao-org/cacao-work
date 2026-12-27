#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Extractor for dedicated EOF Predictor sub-page (<slug>/eof.html)."""

from __future__ import annotations

from pathlib import Path

from .common import load_json_safe


def extract_eof_regime_data(
    out_slug_dir: Path,
    metrics_data: dict[str, object],
    *,
    run_options: dict[str, object] | None = None,
    eof_pf_data: dict[str, object] | None = None,
) -> dict[str, object] | None:
    """Load EOF/MEM + EOF/REG telemetry and predictive-control metadata for eof.html.

    Returns None when the simulation is not an EOF predictive-control run.
    Gracefully handles both new runs (with eof_regime_summary.json) and legacy
    EOF runs (pf_stats.json / metrics_data["predictive_control"] only).
    """
    pc_metrics = metrics_data.get("predictive_control")
    pc = dict(pc_metrics) if isinstance(pc_metrics, dict) else {}

    pf_stats_path = out_slug_dir / "pf_stats.json"
    pf_stats = load_json_safe(pf_stats_path) if pf_stats_path.is_file() else None
    if isinstance(pf_stats, dict):
        for k, v in pf_stats.items():
            if k not in pc:
                pc[k] = v
            elif k in ("stage1", "stage2") and isinstance(v, dict) and isinstance(pc.get(k), dict):
                merged = dict(pc[k])  # type: ignore[arg-type]
                for sk, sv in v.items():
                    merged.setdefault(sk, sv)
                pc[k] = merged

    sum_path = out_slug_dir / "eof_regime_summary.json"
    reg_summary = load_json_safe(sum_path) if sum_path.is_file() else None
    if not isinstance(reg_summary, dict):
        mt_er = metrics_data.get("eof_regime")
        reg_summary = mt_er if isinstance(mt_er, dict) else None

    pf_mode = str(pc.get("pf_mode", "")).lower()
    is_eof = bool(
        reg_summary is not None
        or eof_pf_data is not None
        or (pc.get("enabled") and pf_mode == "eof")
    )
    if not is_eof:
        return None

    reg_sched_path = out_slug_dir / "regime_schedule.json"
    reg_sched = load_json_safe(reg_sched_path) if reg_sched_path.is_file() else None
    if not isinstance(reg_sched, dict):
        ts_m = metrics_data.get("timeseries_metrics")
        if isinstance(ts_m, dict) and isinstance(ts_m.get("regimes"), dict):
            reg_sched = ts_m["regimes"]

    mw = metrics_data.get("modalwhite")
    if not isinstance(mw, dict):
        mw_p = out_slug_dir / "modalwhite_stats.json"
        mw = load_json_safe(mw_p) if mw_p.is_file() else None

    wl = metrics_data.get("windlayers")
    if not isinstance(wl, dict):
        wl = None

    sl_p = out_slug_dir / "selflearn_stats.json"
    sl_stats = load_json_safe(sl_p) if sl_p.is_file() else None
    if not isinstance(sl_stats, dict):
        sl_stats = None

    has_telemetry = bool(
        isinstance(reg_summary, dict)
        and isinstance(reg_summary.get("stages"), dict)
        and len(reg_summary["stages"]) > 0
    )

    stages = (
        dict(reg_summary["stages"])
        if has_telemetry and isinstance(reg_summary, dict)
        else {}
    )
    cfg = (
        dict(reg_summary.get("config") or {})
        if isinstance(reg_summary, dict) and isinstance(reg_summary.get("config"), dict)
        else {}
    )
    for k in (
        "pf_blocksize",
        "pf_order",
        "pf_mix",
        "pf_mix2",
        "pf_reg",
        "pf_reg2",
        "pf_warmup_sec",
        "pf_mgain_exp",
        "pf_zoh_ridge",
        "pf_zoh_ridge2",
        "pf_gram_halflife",
        "pf_gram_halflife2",
        "pf_regime_kmax",
        "pf_regime_kappa",
        "pf_regime_bw",
        "pf_regime_rlim",
        "pf_regime_act_scale",
        "pf_regime_merge",
        "pf_regime_bw_adapt",
        "pf_regime_metric_adapt",
        "pf_regime_merge_thresh",
        "pf_n_prior",
        "pf_wl_switch_decay",
        "pf_diff_nmode",
        "pf_diff_order",
    ):
        if k not in cfg or cfg[k] is None:
            if k in pc:
                cfg[k] = pc[k]
            elif isinstance(run_options, dict) and k in run_options:
                cfg[k] = run_options[k]

    return {
        "has_telemetry": has_telemetry,
        "regime_profile": (
            str(reg_summary.get("regime_profile"))
            if isinstance(reg_summary, dict) and reg_summary.get("regime_profile")
            else (
                str(reg_sched.get("profile"))
                if isinstance(reg_sched, dict) and reg_sched.get("profile")
                else "stationary"
            )
        ),
        "warmup_sec": (
            reg_summary.get("warmup_sec")
            if isinstance(reg_summary, dict) and reg_summary.get("warmup_sec") is not None
            else (
                reg_sched.get("warmup_sec")
                if isinstance(reg_sched, dict)
                else cfg.get("pf_warmup_sec", 0.0)
            )
        ),
        "science_sec": (
            reg_summary.get("science_sec")
            if isinstance(reg_summary, dict) and reg_summary.get("science_sec") is not None
            else (
                reg_sched.get("science_sec")
                if isinstance(reg_sched, dict)
                else None
            )
        ),
        "config": cfg,
        "predictive_control": pc,
        "stages": stages,
        "regime_schedule": reg_sched,
        "modalwhite": mw if isinstance(mw, dict) else None,
        "windlayers": wl,
        "selflearn": sl_stats,
    }
