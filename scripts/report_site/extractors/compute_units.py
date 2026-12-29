#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compute-unit catalog builder and tech-report simulation cross-reference extractor."""

from __future__ import annotations

from ..constants import COMPUTE_CATEGORIES, COMPUTE_CATEGORY_ORDER
from .common import REL_SIBLING_RE


def _truthy(val: object) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    return str(val or "").strip().lower() not in ("", "0", "false", "off", "no", "none")


def build_compute_unit_catalog(
    metrics_data: dict[str, object],
    bench_sections: list[dict[str, object]],
    runtime_data: dict[str, object],
    params: dict[str, str],
    run_options: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """Build configuration-specific CACAO + cacaosim compute-unit inventory."""
    proc_map = {
        str(p["name"]): p
        for p in (runtime_data.get("processes") or [])
        if isinstance(p, dict) and p.get("name")
    }
    raw_opts: dict[str, object] = {}
    if isinstance(run_options, dict):
        inner = run_options.get("options")
        raw_opts = inner if isinstance(inner, dict) else run_options

    loops = metrics_data.get("loops") if isinstance(metrics_data.get("loops"), dict) else {}
    l1 = loops.get("stage1_ao3k") if isinstance(loops.get("stage1_ao3k"), dict) else {}
    l2 = loops.get("stage2_scexao") if isinstance(loops.get("stage2_scexao"), dict) else {}
    l3 = loops.get("stage3_llowfs") if isinstance(loops.get("stage3_llowfs"), dict) else {}
    cm = metrics_data.get("coronagraph_metrics")
    lo = cm.get("llowfs") if isinstance(cm, dict) and isinstance(cm.get("llowfs"), dict) else {}
    stg2_on = params.get("stage2", "CLOSED") != "OPEN"
    if "enable_stage2" in raw_opts and raw_opts["enable_stage2"] is not None:
        stg2_on = _truthy(raw_opts["enable_stage2"])
    elif "loop_closed" in l2:
        stg2_on = bool(l2["loop_closed"])
    lo_on = bool(lo.get("enabled_closed_loop", params.get("llowfs", "CLOSED") != "OPEN"))
    if not stg2_on:
        lo_on = False
    pc = metrics_data.get("predictive_control")
    pc_on = bool(isinstance(pc, dict) and pc.get("enabled"))
    pf_mode = str(pc.get("pf_mode", "ar")).lower() if isinstance(pc, dict) else "ar"
    pf_ord = int(pc.get("pf_order", 8)) if isinstance(pc, dict) else 8
    pf_blk = int(pc.get("pf_blocksize", 128)) if isinstance(pc, dict) else 128
    pf_mix = float(pc.get("pf_mix", 0.90)) if isinstance(pc, dict) else 0.90
    pf_reg = float(pc.get("pf_reg", 0.005)) if isinstance(pc, dict) else 0.005
    c2d = metrics_data.get("calib_2wfs1dm")
    c2d_on = bool(isinstance(c2d, dict) and c2d.get("enabled"))
    bench_mode = params.get("bench_mode", "fused")
    fft_sec = metrics_data.get("pywfsfft") if isinstance(metrics_data.get("pywfsfft"), dict) else {}
    wfs_recon_str = str(params.get("wfs_recon", ""))

    def _stage_is_fft(idx: str) -> bool:
        if idx not in ("1", "2"):
            return False
        opt_r = str(raw_opts.get(f"wfs{idx}_recon") or "").strip().lower()
        if opt_r:
            return opt_r == "fft"
        sec_r = str(fft_sec.get(f"wfs{idx}_recon") or "").strip().lower()
        if sec_r:
            return sec_r == "fft"
        if "Fourier" in wfs_recon_str:
            return True
        if idx == "1" and "Hybrid (FFT/" in wfs_recon_str:
            return True
        if idx == "2" and "/FFT)" in wfs_recon_str:
            return True
        if f"pywfsfftcal-{idx}" in proc_map:
            return True
        pm_w = proc_map.get(f"wfs2cmodeval-{idx}", {})
        if (
            pm_w
            and str(pm_w.get("backend", "")).startswith("CPU")
            and int(pm_w.get("threads", 1) or 1) >= 4
        ):
            return True
        return False

    wfs1_fft = _stage_is_fft("1")
    wfs2_fft = _stage_is_fft("2")
    fft_reg_mode = int(
        fft_sec.get("fft_reg_mode", raw_opts.get("fft_reg_mode", 1 if "R_null" in wfs_recon_str else 0))
        or 0
    )
    fft_hotstart = int(fft_sec.get("fft_hotstart", raw_opts.get("fft_hotstart", 0)) or 0)

    units: list[dict[str, object]] = []

    def add_unit(
        unit: str,
        binary: str,
        category: str,
        stage: str,
        rate: str,
        inputs: str,
        outputs: str,
        role: str,
        fps_params: dict[str, str],
        always_active: bool = True,
        default_backend: str = "CUDA/CPU",
    ) -> None:
        pm = proc_map.get(unit, {})
        cat_info = COMPUTE_CATEGORIES[category]
        units.append(
            {
                "unit": unit,
                "binary": binary,
                "category": category,
                "category_label": cat_info["label"],
                "stage": stage,
                "rate": rate,
                "inputs": inputs,
                "outputs": outputs,
                "role": role,
                "fps_params": fps_params,
                "active": always_active,
                "backend": pm.get("backend", default_backend),
                "cl_cpu_pct": pm.get("cl_cpu_pct"),
                "exec_p50_us": pm.get("exec_p50_us"),
                "exec_p99_us": pm.get("exec_p99_us"),
            }
        )

    sa = metrics_data.get("star_and_atmosphere")
    seeing = float(sa.get("seeing_arcsec_500nm", 0.80)) if isinstance(sa, dict) else 0.80
    ov = int(sa.get("oversample", 4)) if isinstance(sa, dict) else 4
    atm_pm = proc_map.get("csim_atmturb", {})
    atm_tm = atm_pm.get("triggermode")
    atm_ts = str(atm_pm.get("trigstream", "") or "").strip()
    if atm_tm == 3 and atm_ts:
        atm_trig_lbl = f"3 ({atm_ts})"
    elif atm_tm is not None:
        atm_trig_lbl = str(atm_tm)
    else:
        atm_trig_lbl = "3 (csim_wfs_vis)" if bench_mode == "fused" else "4"
    atm_params = {
        "seeing": f"{seeing:.2f}",
        "time_step": "0.0005",
        "fresnel": str(raw_opts.get("atmturb_fresnel", 2)),
        "triggermode": atm_trig_lbl,
    }
    if params.get("disturb_speed"):
        atm_params["disturb_speed"] = params["disturb_speed"]
    add_unit(
        "csim_atmturb",
        "milk-fpsexec-atmturb-mkwfs",
        "simulation",
        "Optical Sim",
        "2000 Hz",
        "Maunakea 7-layer config",
        "outarraypha (256x256x5), outarrayamp (5-λ Rytov)",
        "Frozen-flow + boiling multi-layer Maunakea OPD & 5-λ Rytov scintillation generator",
        atm_params,
    )
    preshaper_on = (
        "dmpreshaper-01" in proc_map
        or _truthy(raw_opts.get("dm1_preshaper"))
        or (params.get("dm1_preshaper", "OFF") != "OFF")
    )
    dm1_in = "dm01shaped" if preshaper_on else "dm01disp"
    coro_fpm_lbl = str(raw_opts.get("coro_fpm", params.get("coro_fpm", "170 um")))
    if coro_fpm_lbl.isdigit():
        coro_fpm_lbl = f"{coro_fpm_lbl} um"
    if bench_mode == "modular":
        for sec in bench_sections:
            hdr = str(sec.get("header", ""))
            if hdr == "bench":
                continue
            uid = f"csim_{sec.get('id', hdr.replace('.', '_'))}"
            ins = ", ".join(sec.get("in_streams") or [])  # type: ignore[arg-type]
            outs = ", ".join(sec.get("out_streams") or [])  # type: ignore[arg-type]
            sec_params = sec.get("params") or {}
            add_unit(
                uid,
                f"milk-fpsexec-cacaosim-{sec.get('category', 'bench')}",
                "simulation",
                "Optical Sim",
                "2000 Hz",
                ins or "upstream beam",
                outs or "downstream beam",
                f"Modular optical component [{hdr}]",
                {k: str(v) for k, v in sec_params.items()},  # type: ignore[union-attr]
            )
    else:
        add_unit(
            "csim_htsim",
            "milk-fpsexec-cacaosim-htsim",
            "simulation",
            "Optical Sim",
            f"{2000 * ov} Hz ({ov}x)",
            f"outarraypha, outarrayamp, {dm1_in}, dm02disp, dm_*_pyrwfs_tt, ao188_adc_cmd",
            "csim_wfs_nir, csim_wfs_vis, csim_wfs_lowfs, psf_*, coro_pre_lyot, ao188_adc_state",
            (
                "GPU-fused polychromatic DAG bench (AO188 ADC, TTMs, "
                f"IP-S cone FPM {coro_fpm_lbl} & 20 mm reflective Lyot) + wfstat"
            ),
            {"oversample": str(ov), "wfstat_enable": "ON", "triggermode": "3 (outarraypha)"},
        )

    if preshaper_on:
        add_unit(
            "dmpreshaper-01",
            "cacao-fpsexec-dmpreshaper",
            "loop_operation",
            "Stage 1 (AO3k)",
            "2000 Hz",
            "dm01disp (64x64), preshaper FIR/stencil kernel",
            "dm01shaped, dm01actual, dm01deficit",
            "ALPAO 64x64 magnetic plate anti-vibration pre-shaper + stroke/slew clipper",
            {
                "kernel": str(params.get("dm1_preshaper", "k4_sstat")),
                "clip_enable": "ON",
                "trig_sync": "ON",
            },
            default_backend="CPU",
        )

    stage_specs = [
        ("1", "Stage 1 (AO3k)", "01", "64x64", "160x160", "1000 Hz", "csim_wfs_nir", l1, True),
        ("2", "Stage 2 (SCExAO)", "02", "50x50", "120x120", "2000 Hz", "csim_wfs_vis", l2, stg2_on),
        (
            "3",
            "Stage 3 (LLOWFS)",
            "02",
            "50x50",
            "64x64",
            "500 Hz",
            "csim_wfs_lowfs",
            l3,
            lo_on,
        ),
    ]
    for idx, slbl, dm, dmsz, wfssz, rate, wfs_in, ld, is_act in stage_specs:
        g_val = ld.get("gain", params.get(f"gain{idx}", "0.35"))
        m_val = ld.get("mult", params.get(f"mult{idx}", "0.98"))
        svd_val = ld.get("svdlim", params.get(f"svdlim{idx}", "0.004"))
        n_cm = ld.get("n_cm_modes", "14" if idx == "3" else "1255")
        use_fft = (idx == "1" and wfs1_fft) or (idx == "2" and wfs2_fft)
        cm_basis = str(raw_opts.get(f"cm{idx}_basis") or params.get(f"cm{idx}_basis") or "")

        if idx in ("1", "2"):
            add_unit(
                f"DMch2disp-{dm}",
                "cacao-fpsexec-dmcomb",
                "loop_operation",
                slbl,
                rate,
                f"dm{dm}disp00..11 ({dmsz})",
                f"dm{dm}disp, aol{idx}_dmzpo",
                "12-channel DM summer + ZPO accumulator",
                {
                    "DMxsize": dmsz.split("x")[0],
                    "NBchannel": "12",
                    "zpoffset": "ON" if idx == "2" else "OFF",
                },
                always_active=is_act,
            )
        add_unit(
            f"acquWFS-{idx}",
            "cacao-fpsexec-cacaoiot-acquireWFS",
            "loop_operation",
            slbl,
            rate,
            f"{wfs_in} ({wfssz}), aol{idx}_wfsref",
            f"aol{idx}_imWFS0, aol{idx}_imWFS2",
            "WFS normalization, dark/reference & ZPO subtraction",
            {"WFSnormalize": "ON", "WFSrefsub": "ON", "wfszpo": f"aol{idx}_wfszpo"},
            always_active=is_act,
        )
        wfs_pm = proc_map.get(f"wfs2cmodeval-{idx}", {})
        if use_fft:
            fft_thr = int(
                wfs_pm.get("threads")
                or fft_sec.get("fft_threads")
                or raw_opts.get("fft_threads")
                or 8
            )
            reg_lbl = "1 (R_null)" if fft_reg_mode == 1 else "0 (Lap)"
            mzpo_in = ", aol2_mzpo" if (idx == "2" and lo_on) else ""
            add_unit(
                f"wfs2cmodeval-{idx}",
                "cacao-fpsexec-pywfsfft",
                "loop_operation",
                slbl,
                rate,
                f"aol{idx}_imWFS0, pywfsfft/cal, aol{idx}_modevalDM, aol{idx}_modevalPF{mzpo_in}",
                f"aol{idx}_modevalWFS ({n_cm}), aol{idx}_wfsRecGain, aol{idx}_wfsRecVar",
                "AVX-512 Cal-FFT-GN nonlinear 2D-FFT Gauss-Newton PyWFS reconstructor",
                {
                    "threads": str(fft_thr),
                    "reg_mode": reg_lbl,
                    "hotstart": str(fft_hotstart),
                    "outrecgain": f"aol{idx}_wfsRecGain",
                    "outrecvar": f"aol{idx}_wfsRecVar",
                },
                always_active=is_act,
                default_backend=f"CPU ({fft_thr} thr AVX-512)",
            )
            add_unit(
                f"pywfsfftcal-{idx}",
                "cacao-fpsexec-pywfsfftcal",
                "calibration",
                slbl,
                "Calib",
                f"wfsref_full, aol{idx}_CMmodesDM, wfsmask",
                f"conf/pywfsfft/* (dm2m, pupil/mask/gain cal)",
                f"Stage-{idx} Cal-FFT-GN forward-model & V-spider island calibration bundle",
                {"seg_islands": "1", "gain_cal": "1"},
                always_active=is_act,
                default_backend="CPU",
            )
        else:
            wfs_mvm_gpu = (
                "99 (CPU BLAS)"
                if (idx == "3" and float(wfs_pm.get("vram_mib", 0.0) or 0.0) <= 0.0)
                else ("-1 (CUDA Graph)" if idx in ("1", "2") else "0")
            )
            add_unit(
                f"wfs2cmodeval-{idx}",
                "milk-fpsexec-linalg-MVMextract",
                "loop_operation",
                slbl,
                rate,
                f"aol{idx}_imWFS2, aol{idx}_CMmodesWFS",
                f"aol{idx}_modevalWFS ({n_cm})",
                "GPU/CPU MVM projection from WFS pixels to control modes",
                {"axmode": "0", "MODENORM": "ON", "GPUindex": wfs_mvm_gpu},
                always_active=is_act,
            )
        add_unit(
            f"mfilt-{idx}",
            "cacao-fpsexec-mfilt",
            "loop_operation",
            slbl,
            rate,
            f"aol{idx}_modevalWFS, aol{idx}_modevalPF",
            f"aol{idx}_modevalDM, aol{idx}_modevalOL",
            f"Modal leaky integrator + PSOL reconstruction ({'CLOSED' if is_act else 'OPEN'})",
            {
                "loopgain": str(g_val),
                "loopmult": str(m_val),
                "OLmodes": "ON",
                "PF.enable": "ON" if (pc_on and idx in ("1", "2") and is_act) else "OFF",
            },
            always_active=is_act,
        )
        dm_out_ch = f"dm{dm}disp04" if idx == "3" else f"dm{dm}disp03"
        dm_mvm_pm = proc_map.get(f"mvalC2dm-{idx}", {})
        dm_mvm_gpu = (
            "99 (CPU BLAS)"
            if (idx == "3" and float(dm_mvm_pm.get("vram_mib", 0.0) or 0.0) <= 0.0)
            else ("-1 (CUDA Graph)" if idx in ("1", "2") else "0")
        )
        add_unit(
            f"mvalC2dm-{idx}",
            "milk-fpsexec-linalg-MVMextract",
            "loop_operation",
            slbl,
            rate,
            f"aol{idx}_modevalDM, aol{idx}_CMmodesDM",
            f"aol{idx}_dmC -> {dm_out_ch}",
            "GPU/CPU MVM synthesis from modal commands to DM grid",
            {"axmode": "1", "MODENORM": "OFF", "GPUindex": dm_mvm_gpu},
            always_active=is_act,
        )
        if idx in ("1", "2") and (
            f"mkdmmodes-{idx}" in proc_map
            or cm_basis in ("dm-fourier", "dm-kl")
            or use_fft
        ):
            add_unit(
                f"mkdmmodes-{idx}",
                "cacao-fpsexec-cacaocc-mkdmmodes",
                "calibration",
                slbl,
                "Calib",
                f"dm{dm}mask, basis={cm_basis or 'dm-fourier'}",
                f"aol{idx}_CMmodesDM ({n_cm} Track-B modes)",
                f"Stage-{idx} Track-B geometry-first outer DM modal basis generator",
                {
                    "basis": cm_basis or "dm-fourier",
                    **(
                        {"pin_petals": "ON"}
                        if (idx == "1" and _truthy(raw_opts.get("cm1_pin_petals")))
                        else {}
                    ),
                },
                always_active=is_act,
                default_backend="CPU",
            )
        add_unit(
            f"mlat-{idx}",
            "cacao-fpsexec-cacaopt-mlat",
            "calibration",
            slbl,
            "Calib",
            f"aol{idx}_dmRM, aol{idx}_imWFS2",
            "mlat_hardwlatency.dat",
            f"Stage-{idx} hardware loop latency measurement via poke bursts",
            {"CPA": "1.0" if idx == "3" else "4.0", "NBiter": "30"},
            always_active=is_act,
        )
        add_unit(
            f"measlinresp-{idx}",
            "cacao-fpsexec-cacaoac-measlinresp",
            "calibration",
            slbl,
            "Calib",
            f"aol{idx}_dmRM, aol{idx}_imWFS2, HpokeC.fits",
            "HrespC.fits -> zrespC.fits",
            f"Stage-{idx} Hadamard linear response matrix acquisition",
            {"NBave": "2", "NBexcl": "2"},
            always_active=is_act,
        )
        add_unit(
            f"compstrCM-{idx}",
            "cacao-fpsexec-cacaocc-compstrcm",
            "calibration",
            slbl,
            "Calib",
            f"RMsyn_modesDM/WFS, svdlim={svd_val}",
            f"CMmodesDM/WFS ({n_cm} modes)",
            f"Stage-{idx} SVD pseudo-inverse control matrix solver",
            {"svdlim": str(svd_val)},
            always_active=is_act,
        )
        add_unit(
            f"mctrlstats-{idx}",
            "cacao-fpsexec-modalCTRLstats",
            "analysis",
            slbl,
            rate,
            f"aol{idx}_modevalWFS, aol{idx}_modevalDM",
            f"aol{idx}_mvalWFSrms, aol{idx}_mvalDMrms",
            f"Stage-{idx} real-time modal RMS telemetry & stats monitor",
            {"AOloopindex": idx},
            always_active=is_act,
        )
        if idx == "2":
            add_unit(
                "zpo-2",
                "milk-fpsexec-linalg-MVMextract",
                "loop_operation",
                "Stage 2 -> 3 ZPO",
                "2000 Hz",
                "aol2_dmzpo (dm02disp04), aol2_zrespM",
                "aol2_wfszpo -> acquWFS-2",
                "Real-time zero-point offset feeding Stage-3 DM2 stroke into Stage-2 WFS",
                {"axmode": "1", "triggersname": "aol2_dmzpo"},
                always_active=stg2_on and lo_on,
            )
            if wfs2_fft or "zpo_m-2" in proc_map:
                add_unit(
                    "zpo_m-2",
                    "milk-fpsexec-linalg-MVMextract",
                    "loop_operation",
                    "Stage 2 -> 3 ZPO",
                    "2000 Hz",
                    "aol2_dmzpo, aol2_dm2mM",
                    "aol2_mzpo -> wfs2cmodeval-2",
                    "Modal zero-point offset projection feeding Stage-3 DM2 into Cal-FFT-GN",
                    {"axmode": "0", "GPUindex": "99 (CPU)", "triggersname": "aol2_dmzpo"},
                    always_active=stg2_on and lo_on,
                    default_backend="CPU",
                )
        if idx in ("1", "2") and (
            f"modalopt-{idx}" in proc_map
            or _truthy(raw_opts.get("modalopt"))
            or params.get("modalopt") == "ON"
            or isinstance(metrics_data.get("modalopt"), dict)
        ):
            add_unit(
                f"modalopt-{idx}",
                "cacao-fpsexec-modalopt",
                "loop_operation",
                slbl,
                "Async (~2 Hz)",
                f"aol{idx}_modevalWFS, aol{idx}_modevalOL, aol{idx}_wfsRecVar",
                f"aol{idx}_mgainfact, aol{idx}_mmultfact, aol{idx}_mPFmixfact",
                f"Stage-{idx} online coordinated (gain, leak, PF mix) modal autotuner",
                {
                    "apply_pfmix": "ON" if _truthy(raw_opts.get("modalopt_apply_pfmix", 1)) else "OFF",
                    "alpha_min": str(raw_opts.get("modalopt_alpha_min", "0.75")),
                },
                always_active=is_act,
                default_backend="CPU",
            )
        if idx in ("1", "2") and (
            f"cmodes-{idx}" in proc_map
            or (idx == "1" and (_truthy(raw_opts.get("cmodes_enable")) or params.get("cmodes_enable") == "ON"))
            or (idx == "2" and stg2_on and (_truthy(raw_opts.get("cmodes_stage2")) or params.get("cmodes_stage2") == "ON"))
        ):
            add_unit(
                f"cmodes-{idx}",
                "milk-fpsexec-mlt-cmodes",
                "loop_operation",
                slbl,
                "Async",
                f"aol{idx}_modevalOL, aol{idx}_modevalWFS",
                f"aol{idx}_cmodesQ, aol{idx}_cmodesNotch",
                f"Stage-{idx} decoupled inner CMODES rotation Q + selective AR(P) vibration notch",
                {
                    "nbmode": str(raw_opts.get("cmodes_nbmode", 128)),
                    "nbnotch": str(raw_opts.get("cmodes_nbnotch", 16)),
                    "order": str(raw_opts.get("cmodes_order", 96)),
                },
                always_active=is_act,
                default_backend="CPU",
            )
        if pc_on and idx in ("1", "2") and is_act:
            mk_u = f"{'mkEOFPF' if pf_mode == 'eof' else 'mkARPF'}-{idx}"
            ap_u = f"{'applyEOFPF' if pf_mode == 'eof' else 'applyARPF'}-{idx}"
            mk_bin = (
                "cacao-fpsexec-cacaopc-mkEOFPF"
                if pf_mode == "eof"
                else "cacao-fpsexec-cacaopc-mkARPF"
            )
            ap_bin = (
                "cacao-fpsexec-cacaopc-applyEOFPF"
                if pf_mode == "eof"
                else "cacao-fpsexec-cacaopc-applyARPF"
            )
            mat_s = f"aol{idx}_{'eofPFmat' if pf_mode == 'eof' else 'arPFmat'}"
            add_unit(
                mk_u,
                mk_bin,
                "calibration",
                slbl,
                "Async",
                f"aol{idx}_modevalOL_buff",
                mat_s,
                f"Online {'Block-EOF VAR' if pf_mode == 'eof' else 'Wiener AR'} filter solver",
                {
                    "PForder": str(pf_ord),
                    "reglambda": f"{pf_reg:g}",
                    **(
                        {"blocksize": str(pf_blk), "diagorder": "16"}
                        if pf_mode == "eof"
                        else {}
                    ),
                },
            )
            add_unit(
                ap_u,
                ap_bin,
                "loop_operation",
                slbl,
                rate,
                f"aol{idx}_modevalOL, {mat_s}",
                f"aol{idx}_modevalPF (mix={pf_mix:.2f})",
                "Real-time SIMD predictive inference synced with mfilt",
                {"PForder": str(pf_ord), "mixcoeff": f"{pf_mix:.2f}"},
            )
            if (
                f"selflearn-{idx}" in proc_map
                or _truthy(raw_opts.get("selflearn"))
                or params.get("selflearn") == "ON"
                or (isinstance(metrics_data.get("selflearn"), dict) and metrics_data["selflearn"].get("enabled"))  # type: ignore[union-attr]
            ):
                add_unit(
                    f"selflearn-{idx}",
                    "cacao-fpsexec-cacaopc-selflearn",
                    "loop_operation",
                    slbl,
                    rate,
                    f"aol{idx}_modevalOL, aol{idx}_modevalPF_eof",
                    f"aol{idx}_modevalPF, aol{idx}_selflearn_tweak",
                    f"Stage-{idx} cascaded online self-learning refiner (Global RLS + libgric + Stein gates)",
                    {
                        "modes": str(raw_opts.get("selflearn_modes", 128)),
                        "kmax": str(raw_opts.get("selflearn_kmax", 16)),
                    },
                    always_active=is_act,
                    default_backend="CPU",
                )
        if idx in ("1", "2") and (
            f"pyrwfstlm-{idx}" in proc_map
            or _truthy(raw_opts.get("pyrwfs_tlm"))
            or isinstance(metrics_data.get("pyrwfs_tlm"), dict)
        ):
            add_unit(
                f"pyrwfstlm-{idx}",
                "cacao-fpsexec-pyrwfstlm",
                "analysis",
                slbl,
                "~200 Hz",
                f"{wfs_in} ({wfssz})",
                f"pyrwfs_tlm_stg{idx}, pupgeom",
                f"Stage-{idx} live PyWFS zone flux, 6-DOF pupil registration, scintillation & LWE monitor",
                {"stage": idx},
                always_active=is_act,
                default_backend="CPU",
            )
        if idx in ("1", "2") and (
            f"modalwhite-{idx}" in proc_map
            or _truthy(raw_opts.get("run_modalwhite"))
            or isinstance(metrics_data.get("modalwhite"), dict)
        ):
            add_unit(
                f"modalwhite-{idx}",
                "cacao-fpsexec-modalwhite",
                "analysis",
                slbl,
                "Async",
                f"aol{idx}_modevalWFS",
                "modalwhite_stats.json",
                f"Stage-{idx} closed-loop modal residual spectral whiteness audit",
                {"stage": idx},
                always_active=is_act,
                default_backend="CPU",
            )

    if "modalog-1" in proc_map or _truthy(raw_opts.get("online_og1")):
        add_unit(
            "modalog-1",
            "cacao-fpsexec-modalog",
            "calibration",
            "Stage 1 (AO3k)",
            "1000 Hz",
            "aol1_modevalWFS, aol1_modevalDM",
            "aol1_mWFSfact, dm01disp05 (probe)",
            "Stage-1 online closed-loop DM-poke modal optical-gain tracker",
            {"warmup_only": "ON" if _truthy(raw_opts.get("og1_warmup_only", 1)) else "OFF"},
            default_backend="CPU",
        )
    if (
        "wl-1" in proc_map
        or _truthy(raw_opts.get("windlayers1"))
        or params.get("windlayers1") == "ON"
        or isinstance(metrics_data.get("windlayers"), dict)
    ):
        add_unit(
            "wl-1",
            "milk-fpsexec-mlt-windlayers",
            "calibration",
            "Stage 1 (AO3k)",
            "Async (~2 Hz)",
            "csim_wfs_nir / aol1_fft_amp, aol1_dmC",
            "wl1_layers, wl1_vmapk / vmapi / vmapx",
            "Live multi-layer atmospheric wind & altitude profiler (wfsmode=2 / autolag)",
            {"wfsmode": "2 (outamp)" if wfs1_fft else "1 (4-pupil)", "autolag": "ON"},
            default_backend="CPU",
        )
    if (
        "petal-1" in proc_map
        or _truthy(raw_opts.get("petal_ctrl"))
        or params.get("petal_ctrl") == "ON"
        or isinstance(metrics_data.get("petal_ctrl"), dict)
    ):
        add_unit(
            "petal-1",
            "milk-fpsexec-milk-calc",
            "loop_operation",
            "Stage 1 (AO3k)",
            "1000 Hz",
            "aol1_imWFS2",
            "dm01disp06 (petal unwrap)",
            "Stage-1 passive petal-unwrap & Vernier island-piston JIT controller",
            {
                "use_sign": str(raw_opts.get("petal_use_sign", "auto")),
                "vernier": "ON" if _truthy(raw_opts.get("petal_vernier", 1)) else "OFF",
            },
            default_backend="CPU",
        )
    if "vis_tt-2" in proc_map or (
        stg2_on
        and str(raw_opts.get("vis_ttm_mode", "")).lower() in ("stage2", "closed", "ff+stage2")
    ):
        add_unit(
            "vis_tt-2",
            "milk-fpsexec-milk-calc",
            "loop_operation",
            "Stage 2 (SCExAO)",
            "1 Hz",
            "aol2_dmC",
            "dm_vis_pyrwfs_tt",
            "Slow Stage-2 DM2 tip/tilt offload to SCExAO Vis PyWFS steering mirror",
            {
                "mode": str(raw_opts.get("vis_ttm_mode", "stage2")),
                "gain": str(raw_opts.get("vis_ttm_gain", "0.06")),
            },
            always_active=stg2_on,
            default_backend="CPU",
        )
    if "mvalpacer-1" in proc_map or _truthy(raw_opts.get("mr_dm1")):
        add_unit(
            "mvalpacer-1",
            "cacao-fpsexec-mvalpacer",
            "loop_operation",
            "Stage 1 (AO3k)",
            "1000 Hz",
            "aol1_modevalDM, aol1_modevalPF_vel",
            "aol1_modevalDM_paced -> mvalC2dm-1",
            "Stage-1 multi-rate sub-step DM command velocity pacer",
            {"vel_gain": str(raw_opts.get("mr_vel_gain", "1.0"))},
            default_backend="CPU",
        )

    if c2d_on:
        add_unit(
            "milk-mlt-calib2wfs1dm",
            "milk-mlt-calib2wfs1dm",
            "calibration",
            "Cross-Stage",
            "Post-loop",
            "aol1_modevalWFS, aol2_modevalWFS, aol2_modevalDM",
            "Mab, Mdb, Mda_virt",
            "2-WFS + inter-stage DM closed-loop system identification via AR whitening W(z)",
            {
                "sysid_modes": str(int(c2d.get("dim_b", 40) or 40)),
                "whiten_order": str(int(c2d.get("whiten_order", 4) or 4)),
            },
        )
    if params.get("telemetry", "none") != "none":
        add_unit(
            "tlog_00..26",
            "milk-fpsexec-mem-streamFITSlog",
            "analysis",
            "Telemetry",
            "Lockstep",
            "WFS, PSF, DM, modal SHM streams",
            "telemetry/*.fits + *.txt",
            f"Lossless paired FITS + timestamp telemetry logger ({params.get('telemetry')})",
            {"mode": str(params.get("telemetry", "standard"))},
        )
    cat_rank = {k: i for i, k in enumerate(COMPUTE_CATEGORY_ORDER)}
    units.sort(key=lambda u: cat_rank.get(str(u["category"]), 99))
    return units


NON_SIM_STATIC_ROUTES: frozenset[str] = frozenset(
    {
        "algorithms",
        "assets",
        "cal-fft-gn",
        "live",
        "predictive-control",
        "reference",
        "run",
        "simulations",
        "stack",
        "topics",
        "turbulence",
    }
)


def extract_referenced_simulations(
    md_text: str,
    study_meta: dict[str, object],
    known_sims: set[str] | None = None,
    excluded_slugs: set[str] | None = None,
) -> list[str]:
    """Extract ordered simulation slugs referenced by a technical report."""
    refs: list[str] = []
    seen: set[str] = set()
    excluded = set(NON_SIM_STATIC_ROUTES)
    if excluded_slugs:
        excluded.update(excluded_slugs)
    raw_list = study_meta.get("referenced_simulations")
    if isinstance(raw_list, list):
        for item in raw_list:
            slug = str(item).strip()
            if slug and slug not in seen and slug not in excluded:
                seen.add(slug)
                refs.append(slug)
    for m in REL_SIBLING_RE.finditer(md_text):
        cand = m.group(1).strip()
        if cand in seen or cand in excluded:
            continue
        if known_sims is not None and cand not in known_sims:
            continue
        if "report" in cand and (known_sims is None or cand not in known_sims):
            continue
        seen.add(cand)
        refs.append(cand)
    return refs
