#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simulation run-parameter normalization and CLI fallback extraction."""

from __future__ import annotations

from pathlib import Path

from .common import _parse_cmd_flag

TRACKED_PARAMS: list[tuple[str, str]] = [
    ("control_law", "Control Law"),
    ("wfs_recon", "WFS Recon"),
    ("stage2", "Stage 2"),
    ("llowfs", "LLOWFS"),
    ("calib_2wfs1dm", "2-WFS/1-DM Calib"),
    ("preset", "Preset"),
    ("seeing", "Seeing"),
    ("star_mag", "Star Mag"),
    ("disturb_speed", "Disturb Speed"),
    ("wfs1_rate", "WFS1 Rate"),
    ("wfs2_rate", "WFS2 Rate"),
    ("mr_dm1", "MR-DM1"),
    ("phys_time", "Phys Time"),
    ("oversample", "Oversample"),
    ("bench_mode", "Bench"),
    ("cm1_basis", "CM1 Basis"),
    ("cm2_basis", "CM2 Basis"),
    ("cm1_pin_petals", "Pin Petals"),
    ("modalopt", "ModalOpt"),
    ("cmodes_enable", "CMODES"),
    ("cmodes_stage2", "CMODES Stg2"),
    ("pf_blend_mode", "PF Blend"),
    ("pf_diff_basis", "PF Diff Basis"),
    ("coro_fpm", "Coro FPM"),
    ("dm1_preshaper", "DM1 Preshaper"),
    ("petal_ctrl", "Petal Ctrl"),
    ("selflearn", "Self-Learn"),
    ("windlayers1", "Wind Layers"),
    ("gain1", "Gain1"),
    ("gain2", "Gain2"),
    ("gain3", "Gain3"),
    ("mult1", "Mult1"),
    ("mult2", "Mult2"),
    ("mult3", "Mult3"),
    ("mgain_alpha", "mgain α"),
    ("mgain_floor", "mgain floor"),
    ("mgain_tt", "mgain TT"),
    ("svdlim1", "SVDlim1"),
    ("svdlim2", "SVDlim2"),
    ("svdlim3", "SVDlim3"),
    ("pf_mix", "PF Mix"),
    ("pf_reg", "PF Reg"),
    ("pf_mgain_exp", "PF mgain exp"),
    ("pf_ntrain", "PF N_train"),
    ("telemetry", "Telemetry"),
]


def extract_run_parameters(
    data: dict[str, object],
    run_options: dict[str, object] | None = None,
) -> dict[str, str]:
    """Extract normalized simulation parameters from metrics JSON and optional run_options.json."""
    params: dict[str, str] = {}
    sa = data.get("star_and_atmosphere")
    repro = data.get("reproducibility")
    cmd = str(repro.get("run_command", "")) if isinstance(repro, dict) else ""
    loops = data.get("loops") if isinstance(data.get("loops"), dict) else {}
    l1 = loops.get("stage1_ao3k") if isinstance(loops.get("stage1_ao3k"), dict) else {}
    l2 = loops.get("stage2_scexao") if isinstance(loops.get("stage2_scexao"), dict) else {}
    l3 = loops.get("stage3_llowfs") if isinstance(loops.get("stage3_llowfs"), dict) else {}
    cm = data.get("coronagraph_metrics")
    lo = cm.get("llowfs") if isinstance(cm, dict) and isinstance(cm.get("llowfs"), dict) else None
    pc = data.get("predictive_control")
    pc_on = bool(isinstance(pc, dict) and pc.get("enabled"))
    c2d = data.get("calib_2wfs1dm")
    c2d_on = bool(isinstance(c2d, dict) and c2d.get("enabled"))

    has_ao_cfg = bool(
        loops or lo is not None or isinstance(pc, dict) or isinstance(c2d, dict)
    )
    if has_ao_cfg:
        if pc_on and isinstance(pc, dict):
            pf_mode = str(pc.get("pf_mode", "ar")).lower()
            pf_blk = int(pc.get("pf_blocksize", 128))
            pf_ord = int(pc.get("pf_order", 8))
            if pf_mode == "eof":
                params["control_law"] = f"PSOL Block-EOF(B={pf_blk}, P={pf_ord})"
            else:
                params["control_law"] = f"PSOL AR({pf_ord}) Predictive"
            if "pf_mix" in pc:
                params["pf_mix"] = f'{float(pc["pf_mix"]):.2f}'
            if "pf_reg" in pc:
                params["pf_reg"] = f'{float(pc["pf_reg"]):g}'
            if "pf_mgain_exp" in pc:
                params["pf_mgain_exp"] = f'{float(pc["pf_mgain_exp"]):.2f}'
            s1_pc = pc.get("stage1")
            if isinstance(s1_pc, dict) and s1_pc.get("n_samples"):
                params["pf_ntrain"] = str(int(s1_pc["n_samples"]))
        else:
            params["control_law"] = "Modal Integrator"

    raw_opts: dict[str, object] = {}
    if isinstance(run_options, dict):
        inner_opts = run_options.get("options")
        raw_opts = inner_opts if isinstance(inner_opts, dict) else run_options

    fft_sec = data.get("pywfsfft")
    w1_r = str(
        (fft_sec.get("wfs1_recon") if isinstance(fft_sec, dict) else None)
        or raw_opts.get("wfs1_recon")
        or _parse_cmd_flag(cmd, "--wfs1-recon")
        or _parse_cmd_flag(cmd, "--wfs-recon")
        or ""
    ).strip().lower()
    w2_r = str(
        (fft_sec.get("wfs2_recon") if isinstance(fft_sec, dict) else None)
        or raw_opts.get("wfs2_recon")
        or _parse_cmd_flag(cmd, "--wfs2-recon")
        or _parse_cmd_flag(cmd, "--wfs-recon")
        or ""
    ).strip().lower()
    if w1_r == "fft" and w2_r == "fft":
        _reg_m = int(fft_sec.get("fft_reg_mode", 0)) if isinstance(fft_sec, dict) else 0
        params["wfs_recon"] = (
            "Fourier (Cal-FFT-GN R_null)" if _reg_m == 1 else "Fourier (Cal-FFT-GN)"
        )
    elif w1_r == "fft" or w2_r == "fft":
        params["wfs_recon"] = f"Hybrid ({w1_r.upper()}/{w2_r.upper()})"
    elif has_ao_cfg:
        params["wfs_recon"] = "Linear MVM"

    stg2_closed: bool | None = None
    if "enable_stage2" in raw_opts and raw_opts["enable_stage2"] is not None:
        stg2_closed = str(raw_opts["enable_stage2"]).strip().lower() not in (
            "0",
            "false",
            "off",
            "no",
        )
    elif "--no-stage2" in cmd:
        stg2_closed = False
    elif isinstance(l2, dict) and l2:
        if "loop_closed" in l2:
            stg2_closed = bool(l2["loop_closed"])
        elif (
            l2.get("dm_rms_um") is not None
            and float(l2["dm_rms_um"]) == 0.0
            and l2.get("mgain_max") is not None
            and float(l2["mgain_max"]) == 0.0
        ):
            stg2_closed = False
        else:
            stg2_closed = True
    if stg2_closed is not None:
        params["stage2"] = "CLOSED" if stg2_closed else "OPEN"

    lo_closed: bool | None = None
    if lo is not None:
        lo_closed = bool(lo.get("enabled_closed_loop", True))
        params["llowfs"] = "CLOSED" if lo_closed else "OPEN"

    if has_ao_cfg:
        if c2d_on and isinstance(c2d, dict):
            db = int(c2d.get("dim_b", 40))
            wo = int(c2d.get("whiten_order", 4))
            params["calib_2wfs1dm"] = f"ON ({db}m, AR({wo}))"
        else:
            params["calib_2wfs1dm"] = "OFF"

    if isinstance(sa, dict):
        if "seeing_arcsec_500nm" in sa and sa["seeing_arcsec_500nm"] is not None:
            params["seeing"] = f'{float(sa["seeing_arcsec_500nm"]):.2f}"'
        if "star_mV" in sa and "star_mH" in sa:
            params["star_mag"] = (
                f'mV={float(sa["star_mV"]):.1f}/mH={float(sa["star_mH"]):.1f}'
            )
        if "disturb_speed" in sa and sa["disturb_speed"] is not None:
            params["disturb_speed"] = f'{float(sa["disturb_speed"]):g}x'
        if "physical_time_s" in sa and sa["physical_time_s"] is not None:
            params["phys_time"] = f'{float(sa["physical_time_s"]):.1f} s'
        if "oversample" in sa and sa["oversample"] is not None:
            params["oversample"] = f'{int(sa["oversample"])}x'
    if "disturb_speed" not in params:
        ds_f = _parse_cmd_flag(cmd, "--disturb-speed")
        if ds_f:
            try:
                params["disturb_speed"] = f"{float(ds_f):g}x"
            except ValueError:
                params["disturb_speed"] = f"{ds_f}x"
    if "preset" not in params:
        pr_f = _parse_cmd_flag(cmd, "--preset")
        if pr_f:
            params["preset"] = pr_f
    if "oversample" not in params:
        ov_f = _parse_cmd_flag(cmd, "--oversample")
        if ov_f:
            params["oversample"] = f"{ov_f}x"

    bmode = _parse_cmd_flag(cmd, "--bench-mode")
    if bmode:
        params["bench_mode"] = bmode

    if isinstance(l1, dict):
        for k_src, k_dst, fmt in (
            ("gain", "gain1", "{:.2f}"),
            ("mult", "mult1", "{:.3f}"),
            ("mgain_alpha", "mgain_alpha", "{:.2f}"),
            ("mgain_floor", "mgain_floor", "{:g}"),
            ("mgain_tt_factor", "mgain_tt", "{:.2f}"),
            ("svdlim", "svdlim1", "{:g}"),
        ):
            if k_src in l1 and l1[k_src] is not None:
                params[k_dst] = fmt.format(float(l1[k_src]))
    if isinstance(l2, dict) and stg2_closed is not False:
        for k_src, k_dst, fmt in (
            ("gain", "gain2", "{:.2f}"),
            ("mult", "mult2", "{:.3f}"),
            ("svdlim", "svdlim2", "{:g}"),
        ):
            if k_src in l2 and l2[k_src] is not None:
                params[k_dst] = fmt.format(float(l2[k_src]))
    if isinstance(l3, dict) and lo_closed is not False:
        for k_src, k_dst, fmt in (
            ("gain", "gain3", "{:.2f}"),
            ("mult", "mult3", "{:.3f}"),
            ("svdlim", "svdlim3", "{:g}"),
        ):
            if k_src in l3 and l3[k_src] is not None:
                params[k_dst] = fmt.format(float(l3[k_src]))

    if isinstance(repro, dict) and repro.get("telemetry_mode"):
        tlm_mode = str(repro["telemetry_mode"])
    else:
        tlm_mode = _parse_cmd_flag(cmd, "--save-telemetry")
    if tlm_mode:
        params["telemetry"] = tlm_mode

    if isinstance(run_options, dict):
        if isinstance(raw_opts, dict):
            if "bench_mode" not in params and raw_opts.get("bench_mode"):
                params["bench_mode"] = str(raw_opts["bench_mode"])
            if "oversample" not in params and raw_opts.get("eff_oversample"):
                params["oversample"] = f'{int(raw_opts["eff_oversample"])}x'
            if "telemetry" not in params and raw_opts.get("save_telemetry"):
                params["telemetry"] = str(raw_opts["save_telemetry"])
            extra_fmt: tuple[tuple[str, str], ...] = (
                ("preset", "{}"),
                ("disturb_speed", "{:g}x"),
                ("wfs1_rate", "{} Hz"),
                ("wfs2_rate", "{} Hz"),
                ("mr_dm1", "bool"),
                ("cm1_basis", "{}"),
                ("cm2_basis", "{}"),
                ("cm1_pin_petals", "bool"),
                ("cmodes_enable", "bool"),
                ("cmodes_stage2", "bool"),
                ("modalopt", "bool"),
                ("pf_blend_mode", "{}"),
                ("pf_diff_basis", "bool"),
                ("coro_fpm", "fpm"),
                ("dm1_preshaper", "preshaper"),
                ("petal_ctrl", "bool"),
                ("selflearn", "bool"),
                ("windlayers1", "bool"),
                ("clock_skew_us", "{:g} us"),
                ("pf_mix2", "{:.2f}"),
                ("pf_reg2", "{:g}"),
                ("pf_maxnorm2", "{:g}"),
                ("pf_warmup_sec", "{:g} s"),
                ("pf_nbtrain1", "{}"),
                ("pf_nbtrain2", "{}"),
                ("pf_minsamples1", "{}"),
                ("pf_minsamples2", "{}"),
                ("nbloop", "{}"),
                ("selfrm_modes", "{}"),
                ("eff_psf_navg", "{}"),
                ("wall_rate", "{} Hz"),
                ("wfstat_validate", "bool"),
                ("fast_calib", "bool"),
            )
            stg2_only_keys = {
                "cm2_basis",
                "cmodes_stage2",
                "pf_mix2",
                "pf_reg2",
                "pf_nbtrain2",
                "pf_minsamples2",
            }
            for ek, fmt in extra_fmt:
                if stg2_closed is False and ek in stg2_only_keys:
                    continue
                ev = raw_opts.get(ek)
                if ev is None or ev == "" or ek in params:
                    continue
                if fmt == "bool":
                    is_on = str(ev).strip().lower() not in (
                        "0",
                        "false",
                        "off",
                        "no",
                        "none",
                    )
                    params[ek] = "ON" if is_on else "OFF"
                elif fmt == "fpm":
                    sval = str(ev).strip()
                    try:
                        params[ek] = f"{float(sval):g} um"
                    except ValueError:
                        params[ek] = sval
                elif fmt == "preshaper":
                    sval = str(ev).strip()
                    if sval.lower() in ("0", "false", "off", "no", "none", ""):
                        params[ek] = "OFF"
                    elif sval.endswith(".fits") or "/" in sval:
                        params[ek] = Path(sval).stem
                    else:
                        params[ek] = "ON"
                elif ek == "disturb_speed":
                    try:
                        params[ek] = f"{float(ev):g}x"
                    except (ValueError, TypeError):
                        params[ek] = f"{ev}x"
                else:
                    try:
                        params[ek] = fmt.format(ev)
                    except (ValueError, TypeError):
                        params[ek] = str(ev)

    return params


def resolve_run_parameters(meta: dict[str, object]) -> dict[str, str]:
    """Return normalized parameter dict for a staged report meta (with legacy fallback)."""
    raw_p = meta.get("parameters")
    if isinstance(raw_p, dict) and raw_p:
        return {str(k): str(v) for k, v in raw_p.items() if v is not None}

    params: dict[str, str] = {}
    cmp_d = meta.get("comparison")
    if isinstance(cmp_d, dict):
        pc_on = bool(cmp_d.get("predictive_enabled", False))
        p_ord = int(cmp_d.get("pf_order", 8)) if pc_on else 0
        params["control_law"] = (
            f"PSOL AR({p_ord}) Predictive" if pc_on else "Modal Integrator"
        )
        if cmp_d.get("has_coro", "llowfs_closed" in cmp_d):
            params["llowfs"] = "CLOSED" if cmp_d.get("llowfs_closed", True) else "OPEN"
        c2d_on = bool(cmp_d.get("calib_2wfs1dm_enabled", False))
        if c2d_on:
            db = int(cmp_d.get("calib_2wfs1dm_dim_b", 40))
            wo = int(cmp_d.get("calib_2wfs1dm_whiten_order", 4))
            params["calib_2wfs1dm"] = f"ON ({db}m, AR({wo}))"
        else:
            params["calib_2wfs1dm"] = "OFF"
    repro = meta.get("reproducibility")
    cmd = str(repro.get("run_command", "")) if isinstance(repro, dict) else ""
    flag_map = (
        ("preset", "--preset", str),
        ("seeing", "--seeing", lambda s: f'{float(s):.2f}"'),
        ("disturb_speed", "--disturb-speed", lambda s: f"{float(s):g}x"),
        ("phys_time", "--phys-time", lambda s: f"{float(s):.1f} s"),
        ("oversample", "--oversample", lambda s: f"{int(s)}x"),
        ("bench_mode", "--bench-mode", str),
        ("gain1", "--gain1", lambda s: f"{float(s):.2f}"),
        ("gain2", "--gain2", lambda s: f"{float(s):.2f}"),
        ("mult1", "--mult1", lambda s: f"{float(s):.3f}"),
        ("mult2", "--mult2", lambda s: f"{float(s):.3f}"),
        ("mgain_alpha", "--mgain-alpha", lambda s: f"{float(s):.2f}"),
        ("mgain_floor", "--mgain-floor", lambda s: f"{float(s):g}"),
        ("mgain_tt", "--mgain-tt", lambda s: f"{float(s):.2f}"),
        ("svdlim1", "--svdlim1", lambda s: f"{float(s):g}"),
        ("svdlim2", "--svdlim2", lambda s: f"{float(s):g}"),
        ("telemetry", "--save-telemetry", str),
    )
    for key, flag, fmt in flag_map:
        val = _parse_cmd_flag(cmd, flag)
        if val is not None:
            try:
                params[key] = fmt(val)
            except ValueError:
                params[key] = val
    return params
