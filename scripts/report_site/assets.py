#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Static CSS/JS asset stager and client-side search-index generator."""

from __future__ import annotations

import html
import json
from pathlib import Path
import shutil

from .extractors.common import (
    find_metrics_path,
    is_default_bright_simulation_meta,
    is_default_bright_slow_simulation_meta,
    is_default_f_simulation_meta,
    is_default_faint_simulation_meta,
    is_default_simulation_meta,
    is_default_slow_simulation_meta,
    is_stage1_simulation_meta,
    load_json_safe,
)
from .extractors.optical import extract_optical_explorer_data

STATIC_DIR = Path(__file__).resolve().parent / "static"

CSS_FILES: tuple[str, ...] = (
    "tokens.css",
    "layout.css",
    "nav.css",
    "components.css",
    "tables.css",
    "explorers.css",
    "live.css",
    "runner.css",
)

COMMON_JS_FILES: tuple[str, ...] = (
    "common.js",
    "nav.js",
    "live_badge.js",
    "ao_glossary.js",
)  # search-index.js (360 KB) is lazy-loaded by nav.js on first search open


def stage_site_assets(public_dir: Path) -> None:
    """Copy static CSS and JS files into <public_dir>/assets/{css,js}/."""
    css_dst = public_dir / "assets" / "css"
    js_dst = public_dir / "assets" / "js"
    css_dst.mkdir(parents=True, exist_ok=True)
    js_dst.mkdir(parents=True, exist_ok=True)

    for fname in CSS_FILES:
        src = STATIC_DIR / "css" / fname
        if src.is_file():
            shutil.copy2(src, css_dst / fname)

    js_src_dir = STATIC_DIR / "js"
    if js_src_dir.is_dir():
        for src in sorted(js_src_dir.glob("*.js")):
            shutil.copy2(src, js_dst / src.name)


def stage_turbulence_visuals(public_dir: Path) -> list[Path]:
    """Copy pre-rendered Default Turbulence & Perturbation Model PNGs into public/turbulence/."""
    src_dir = STATIC_DIR / "img" / "turbulence"
    dst_dir = public_dir / "turbulence"
    dst_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    if src_dir.is_dir():
        for src in sorted(src_dir.glob("*.png")):
            dest = dst_dir / src.name
            shutil.copy2(src, dest)
            staged.append(dest)
    return staged


def stage_cal_fft_gn_visuals(public_dir: Path) -> list[Path]:
    """Copy pre-rendered Cal-FFT-GN documentation PNGs into public/cal-fft-gn/."""
    src_dir = STATIC_DIR / "img" / "cal-fft-gn"
    dst_dir = public_dir / "cal-fft-gn"
    dst_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    if src_dir.is_dir():
        for src in sorted(src_dir.glob("*.png")):
            dest = dst_dir / src.name
            shutil.copy2(src, dest)
            staged.append(dest)
    return staged


def write_search_index_js(
    public_dir: Path,
    hierarchy: dict[str, object],
    *,
    options_catalog: dict[str, object] | None = None,
    algo_catalog: dict[str, object] | None = None,
) -> None:
    """Generate <public_dir>/assets/js/search-index.js for file:// and HTTP search."""
    entries: list[dict[str, str]] = [
        {
            "title": "Home — AO Knowledge Repository",
            "path": "index.html",
            "kind": "Hub",
            "domain": "All Domains",
            "summary": "Executive overview, AO research domains, and featured technical reports",
        },
        {
            "title": "Interactive AO Lab — Live Viewers & Physics Playgrounds",
            "path": "lab/index.html",
            "kind": "Lab",
            "domain": "Interactive Tools",
            "summary": (
                "One-click launchpad for Optical Explorer, 3D EOF Predictor, Wind-Layers Animator, "
                "selfRM Matrix Viewer, Video Studio, Bode & Cal-FFT-GN playgrounds, and AO3k+SCExAO bench"
            ),
        },
        {
            "title": "Live Simulation Status Monitor",
            "path": "live/index.html",
            "kind": "Live",
            "domain": "Real-Time Monitor",
            "summary": (
                "Near-realtime simulation status dashboard: active run progress, phase timeline, "
                "live Strehl & loop telemetry, SHM stream rates, GPU/CPU compute, and recent runs"
            ),
        },
        {
            "title": "Run AO3k + SCExAO Simulation on scexaoda",
            "path": "run/index.html",
            "kind": "Runner",
            "domain": "Interactive Simulation Runner",
            "summary": (
                "Configure and queue up to 30 s publication-grade AO3k+SCExAO simulations on "
                "scexaoda with Google/GitHub collaborator sign-in, quotas, and 14-day preview reports"
            ),
        },
        {
            "title": "All Simulation Suites Catalog",
            "path": "simulations/index.html",
            "kind": "Catalog",
            "domain": "All Domains",
            "summary": "Filterable and comparable simulation matrix across all runs",
        },
        {
            "title": "CACAO Predictive Control Guide (AR, Block-EOF & Self-Learning)",
            "path": "predictive-control/index.html",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": (
                "Practical human-readable guide to setting up and tuning CACAO predictive "
                "control: PSOL prerequisites, Diagonal AR(P), Cross-Mode Block-EOF (+ ZOH, "
                "difference-space, wind prior, regime Gram, FX, multi-rate), and Cascaded "
                "Self-Learning (Global RLS + Clustered libgric + causal Stein gates)"
            ),
        },
        {
            "title": "Predictive Control — PSOL Observer Prerequisite & Blending",
            "path": "predictive-control/index.html#psol-prerequisite",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "Physical motivation, PSOL reconstruction, optical gain, dark sub, and modalfilter mixing",
        },
        {
            "title": "Predictive Control — Diagonal AR(P) Tuning (mkARPF / applyARPF)",
            "path": "predictive-control/index.html#diagonal-ar",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "Cauchy-Schwarz phase lead vs noise gain, why AR(16) wins, and mkARPF FPS parameter guide",
        },
        {
            "title": "Predictive Control — Cross-Mode Block-EOF & Extensions (mkEOFPF)",
            "path": "predictive-control/index.html#block-eof",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "Frozen-flow quadrature coupling, AR(16) cold-start bootstrap, ZOH ridge, diff_nmode, wind prior, regime Gram, FX & multi-rate",
        },
        {
            "title": "Predictive Control — Cascaded Online Self-Learning (cacaopc-selflearn)",
            "path": "predictive-control/index.html#self-learning",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "Global RLS + libgric clustered state-dependent residual refiner, key_mode, nl_mode, Stein gates & white-noise safety",
        },
        {
            "title": "Predictive Control — Step-by-Step Setup & Regime Presets",
            "path": "predictive-control/index.html#setup-workflow",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "6-step commissioning checklist, shadow mode verification, CLI recipes, and observing-regime presets",
        },
        {
            "title": "Predictive Control — Diagnostics & Troubleshooting Cookbook",
            "path": "predictive-control/index.html#troubleshooting",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "Diagnosing overfitting, ringing, petal slips, ZPO fightback, Stein gates, RT timeouts & modalwhite alerts",
        },
        {
            "title": "Cal-FFT-GN: Nonlinear 2D-FFT Gauss-Newton Pyramid WFS Reconstructor",
            "path": "cal-fft-gn/index.html",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": (
                "Technical guide & reference for cacao-fpsexec-pywfsfft (DEFAULT across all "
                "4 presets, plus legacy DEFAULT-F): calibrated Fourier-optics forward model, "
                "R_null null-space regularization, super-Nyquist incoherent halo alpha EMA, "
                "V-spider quadrant isolation, C11/AVX-512 real-time engine & EOF synergy"
            ),
        },
        {
            "title": "Cal-FFT-GN — Forward Optics Model & Super-Nyquist Incoherent Halo",
            "path": "cal-fft-gn/index.html#forward-model",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "Subpixel pyramid mask, pixel-gain flat-field, Poisson-RON Fisher weighting, and causal chi2-gated halo EMA alpha",
        },
        {
            "title": "Cal-FFT-GN — Multi-Grid Cold TURBO, Spider Regularization & Hot-Start RTI",
            "path": "cal-fft-gn/index.html#multigrid-solver",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "Matrix-free Gauss-Newton CG, quadrant-isolated V-spider Laplacian & prolongation, coarse halo propagation, and RTI",
        },
        {
            "title": "Cal-FFT-GN — Null-Space R_null Regularization & wfsRecGain/wfsRecVar PSFR Telemetry",
            "path": "cal-fft-gn/index.html#rnull-regularization",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "Null-space projected R_null = P_perp^T L_quad P_perp (DEFAULT-F-NULL, reg_mode=1), flux-invariant unity optical gain, and analytical Fisher noise covariance for mlt.psfrecon",
        },
        {
            "title": "Cal-FFT-GN — C11/AVX-512 Engine & pyWFSfft FPS Parameter Reference",
            "path": "cal-fft-gn/index.html#c-avx512-unit",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "16-lane AVX-512 mixed-radix Stockham FFTs, same-CCD spin-barrier thread pool, and complete pyWFSfft FPS parameter table",
        },
        {
            "title": "Cal-FFT-GN — DEFAULT (Cal-FFT-GN R_null) vs DEFAULT-MVM Validation",
            "path": "cal-fft-gn/index.html#validation",
            "kind": "Guide",
            "domain": "Wavefront Control & Prediction",
            "summary": "Head-to-head optical gain (0.965/0.943 vs 0.79/0.61), Vis Strehl, coronagraphic contrast, 4-preset DEFAULT suite & CLI tuning",
        },
        {
            "title": "Default Atmospheric Turbulence & Perturbation Model",
            "path": "turbulence/index.html",
            "kind": "Model Spec",
            "domain": "Simulation Model",
            "summary": (
                "7-layer Maunakea von Karman turbulence (0.80\" seeing, r0=10.7 cm), "
                "Matern-3/2 wind meandering & gust bursts, 45 nm 5-line vibrations, "
                "and 1000 nm Subaru V-spider thermal petaling (LWE) with visuals"
            ),
        },
        {
            "title": "Atmospheric Profile & Seeing Statistics (7-Layer Maunakea)",
            "path": "turbulence/index.html#atmosphere-profile",
            "kind": "Model Spec",
            "domain": "Simulation Model",
            "summary": "Cn2 vertical profile, L0=25/100 m von Karman r0/tau0/fG/theta0 stats",
        },
        {
            "title": "Wind Statistics, Meandering & Gust Bursts (atmturb_dynwind)",
            "path": "turbulence/index.html#wind-dynamics",
            "kind": "Model Spec",
            "domain": "Simulation Model",
            "summary": "Matern-3/2 BL/FA wind speed & heading meandering and C1 gust bursts",
        },
        {
            "title": "Telescope & Optical-Bench Vibrations (5-Line AR(2), 45 nm)",
            "path": "turbulence/index.html#vibrations-model",
            "kind": "Model Spec",
            "domain": "Simulation Model",
            "summary": "14.5, 31.0, 49.5, 99.0, 138.0 Hz AR(2) resonators on orthonormal Z2-Z6",
        },
        {
            "title": "Thermally Induced Petaling / Low-Wind Effect (LWE, 1000 nm)",
            "path": "turbulence/index.html#petaling-model",
            "kind": "Model Spec",
            "domain": "Simulation Model",
            "summary": "Subaru V-spider 4-island BFS segmentation, 75% piston / 25% tip-tilt, tau=3 s",
        },
        {
            "title": "AO Algorithms, Calibration & Options Dependency Matrix",
            "path": "algorithms/index.html",
            "kind": "Algorithms",
            "domain": "Algorithms & Dependencies",
            "summary": (
                "Color-coded catalog and 2D calibration-to-operation dependency matrix "
                "using short CODE/OPT tags with dedicated per-algorithm pages"
            ),
        },
        {
            "title": "Simulator Options & Parameter Reference",
            "path": "reference/index.html",
            "kind": "Reference",
            "domain": "Options Reference",
            "summary": (
                "Complete .bench optical keys, cacaosim & milkatmturb FPS compute unit "
                "parameters, runner CLI flags, and CACAO_* environment variables"
            ),
        },
        {
            "title": "Open-Source Stack & Reproduction Guide",
            "path": "stack/index.html",
            "kind": "Guide",
            "domain": "Stack & Guides",
            "summary": "9 GitHub repositories, build-all.sh, CLI reproduction, and adding reports",
        },
    ]

    for dom in hierarchy.get("domains") or []:
        if not isinstance(dom, dict):
            continue
        did = str(dom["id"])
        dtitle = str(dom["title"])
        entries.append(
            {
                "title": dtitle,
                "path": f"topics/{did}/index.html",
                "kind": "Topic Hub",
                "domain": dtitle,
                "summary": str(dom.get("description") or ""),
            }
        )

    domain_map = hierarchy.get("domain_map") or {}
    domain_by_slug = hierarchy.get("domain_by_slug") or {}

    for tm in hierarchy.get("study_metas") or []:
        if not isinstance(tm, dict) or not tm.get("slug"):
            continue
        slug = str(tm["slug"])
        did = str(domain_by_slug.get(slug, ""))
        dtitle = str((domain_map.get(did) or {}).get("title") or did)
        entries.append(
            {
                "title": str(tm.get("title") or slug),
                "path": f"{slug}/index.html",
                "kind": "Tech Report",
                "domain": dtitle,
                "summary": str(tm.get("summary") or ""),
            }
        )

    for rm in hierarchy.get("run_metas") or []:
        if not isinstance(rm, dict) or not rm.get("slug"):
            continue
        slug = str(rm["slug"])
        is_def = is_default_simulation_meta(rm)
        is_db = is_default_bright_simulation_meta(rm)
        is_ds = is_default_slow_simulation_meta(rm)
        is_dbs = is_default_bright_slow_simulation_meta(rm)
        is_df = is_default_faint_simulation_meta(rm)
        is_deff = is_default_f_simulation_meta(rm)
        is_s1 = is_stage1_simulation_meta(rm)
        did = str(domain_by_slug.get(slug, ""))
        dtitle = str((domain_map.get(did) or {}).get("title") or did)
        params = rm.get("parameters") if isinstance(rm.get("parameters"), dict) else {}
        ctrl = str(params.get("control_law") or "")
        lo = str(params.get("llowfs") or "")
        if is_def:
            std_tag = "DEFAULT Standard Simulation (m=8, 1x wind)"
            title_s = f"{slug} (DEFAULT)"
            kind_s = "DEFAULT Simulation"
        elif is_db:
            std_tag = "DEFAULT-BRIGHT Standard Preset (m=6, 1x wind)"
            title_s = f"{slug} (DEFAULT-BRIGHT)"
            kind_s = "DEFAULT-BRIGHT Simulation"
        elif is_ds:
            std_tag = "DEFAULT-SLOW Standard Preset (m=8, 0.05x wind)"
            title_s = f"{slug} (DEFAULT-SLOW)"
            kind_s = "DEFAULT-SLOW Simulation"
        elif is_dbs:
            std_tag = "DEFAULT-BRIGHT-SLOW Standard Preset (m=6, 0.05x wind)"
            title_s = f"{slug} (DEFAULT-BRIGHT-SLOW)"
            kind_s = "DEFAULT-BRIGHT-SLOW Simulation"
        elif is_df:
            std_tag = "DEFAULT-FAINT Standard Preset (m=10.5, 250 Hz both stages)"
            title_s = f"{slug} (DEFAULT-FAINT)"
            kind_s = "DEFAULT-FAINT Simulation"
        elif is_deff:
            std_tag = "DEFAULT-F Standard Simulation (Nonlinear Fourier PyWFS)"
            title_s = f"{slug} (DEFAULT-F)"
            kind_s = "DEFAULT-F Simulation"
        elif is_s1:
            std_tag = "STAGE1 Standard Simulation (Stage 1 only)"
            title_s = f"{slug} (STAGE1)"
            kind_s = "STAGE 1 Simulation"
        else:
            std_tag = ""
            title_s = slug
            kind_s = "Simulation"
        sum_parts = [
            p
            for p in (
                std_tag,
                ctrl,
                f"LLOWFS {lo}" if lo else "",
            )
            if p
        ]
        summary = " | ".join(sum_parts)
        entries.append(
            {
                "title": title_s,
                "path": f"{slug}/index.html",
                "kind": kind_s,
                "domain": dtitle,
                "summary": summary or str(rm.get("title") or ""),
            }
        )
        sub_pages = [
            ("config.html", "Configuration"),
            ("optical.html", "Optical Performance"),
        ]
        if rm.get("has_eof_report"):
            sub_pages.append(("eof.html", "EOF Predictor"))
        if rm.get("has_pyrwfs_report"):
            sub_pages.append(("pyrwfs.html", "Pyramid WFS"))
        if rm.get("has_modalwhite_report"):
            sub_pages.append(("modalwhite.html", "Modal Whiteness"))
        if rm.get("has_modalbudget_report"):
            sub_pages.append(("modalbudget.html", "Modal Budget"))
        sub_pages.extend(
            [
                ("runtime.html", "Runtime Performance"),
                ("how_to_run.html", "How to Run It"),
            ]
        )
        for sub_file, sub_lbl in sub_pages:
            entries.append(
                {
                    "title": f"{slug} — {sub_lbl}",
                    "path": f"{slug}/{sub_file}",
                    "kind": f"Sim · {sub_lbl}",
                    "domain": dtitle,
                    "summary": summary,
                }
            )
        if (public_dir / slug / "selfrm_data.js").is_file() or (
            public_dir / slug / "selfrm_summary_2x4.png"
        ).is_file():
            entries.append(
                {
                    "title": f"{slug} — Modal Self-Response Matrix (selfRM)",
                    "path": f"{slug}/optical.html#selfrm-analysis",
                    "kind": "Sim · selfRM",
                    "domain": dtitle,
                    "summary": (
                        "Calibration vs. on-sky selfRM modal matrices, optical gain g_opt(m), "
                        f"and closed-loop step rejection ({summary})"
                    ),
                }
            )

    if isinstance(options_catalog, dict):
        for bo in options_catalog.get("bench_options") or []:
            if not isinstance(bo, dict):
                continue
            sec = str(bo.get("section") or "")
            key = str(bo.get("key") or "")
            al = str(bo.get("aliases") or "")
            anc = str(bo.get("anchor") or "")
            desc = str(bo.get("description") or "")
            summary = f"[{sec}] {desc}" + (f" (aliases: {al})" if al else "")
            entries.append(
                {
                    "title": f"[{sec}] {key}",
                    "path": f"reference/index.html#{anc}",
                    "kind": ".bench Option",
                    "domain": "Options Reference",
                    "summary": summary,
                }
            )
        for u in options_catalog.get("fps_units") or []:
            if not isinstance(u, dict):
                continue
            pkg = str(u.get("package") or "")
            uname = str(u.get("unit") or "")
            uanc = str(u.get("anchor") or "")
            entries.append(
                {
                    "title": f"{pkg}.{uname} ({u.get('binary', '')})",
                    "path": f"reference/index.html#{uanc}",
                    "kind": "FPS Unit",
                    "domain": "Options Reference",
                    "summary": str(u.get("description") or ""),
                }
            )
            for p in u.get("params") or []:
                if not isinstance(p, dict):
                    continue
                kw = str(p.get("keyword") or "")
                panc = str(p.get("anchor") or "")
                entries.append(
                    {
                        "title": f"{uname}{kw}",
                        "path": f"reference/index.html#{panc}",
                        "kind": f"FPS · {pkg}",
                        "domain": "Options Reference",
                        "summary": str(p.get("description") or ""),
                    }
                )
        for group_key, kind_lbl in (
            ("runner_cli", "Runner CLI"),
            ("env_vars", "CACAO_* Env"),
            ("cacaosim_cli", "cacaosim CLI"),
        ):
            for co in options_catalog.get(group_key) or []:
                if not isinstance(co, dict):
                    continue
                flag = str(co.get("flag") or "")
                tool = str(co.get("tool") or "")
                anc = str(co.get("anchor") or "")
                entries.append(
                    {
                        "title": f"{flag} ({tool})",
                        "path": f"reference/index.html#{anc}",
                        "kind": kind_lbl,
                        "domain": "Options Reference",
                        "summary": str(co.get("description") or ""),
                    }
                )

    if isinstance(algo_catalog, dict):
        roles_map = (
            algo_catalog.get("roles") if isinstance(algo_catalog.get("roles"), dict) else {}
        )
        for ae in algo_catalog.get("entries") or []:
            if not isinstance(ae, dict):
                continue
            acode = str(ae.get("code") or "")
            aslug = str(ae.get("slug") or "")
            aname = str(ae.get("name") or acode)
            arole = str(ae.get("role") or "")
            rlbl = str((roles_map.get(arole) or {}).get("short") or arole)
            entries.append(
                {
                    "title": f"{acode} — {aname}",
                    "path": f"algorithms/{aslug}/index.html",
                    "kind": f"Algo · {rlbl}",
                    "domain": "Algorithms & Dependencies",
                    "summary": str(ae.get("summary") or ""),
                }
            )
            for v in ae.get("variants") or []:
                if not isinstance(v, dict):
                    continue
                vcode = str(v.get("code") or "")
                vanc = str(v.get("anchor") or "")
                if vcode and vcode != acode:
                    entries.append(
                        {
                            "title": f"{vcode} ({aname})",
                            "path": f"algorithms/{aslug}/index.html#{vanc}",
                            "kind": f"Option · {rlbl}",
                            "domain": "Algorithms & Dependencies",
                            "summary": str(v.get("summary") or ""),
                        }
                    )

    js_dir = public_dir / "assets" / "js"
    js_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(entries, separators=(",", ":")).replace("</", "<\\/")
    (js_dir / "search-index.js").write_text(
        f"window.CACAO_SEARCH_INDEX={payload};\n", encoding="utf-8"
    )


def write_baseline_refs_js(
    public_dir: Path,
    hierarchy: dict[str, object],
) -> None:
    """Generate compact baseline-refs.js (DEFAULT* & legacy standard curves) for optical overlay."""
    run_metas = hierarchy.get("run_metas") or []
    targets: list[tuple[str, str, dict[str, object]]] = []
    for m in run_metas:
        if not isinstance(m, dict) or not m.get("slug"):
            continue
        if is_default_simulation_meta(m):
            targets.append(("default", "DEFAULT", m))
        elif is_default_bright_simulation_meta(m):
            targets.append(("default_bright", "DEFAULT-BRIGHT", m))
        elif is_default_slow_simulation_meta(m):
            targets.append(("default_slow", "DEFAULT-SLOW", m))
        elif is_default_bright_slow_simulation_meta(m):
            targets.append(("default_bright_slow", "DEFAULT-BRIGHT-SLOW", m))
        elif is_default_faint_simulation_meta(m):
            targets.append(("default_faint", "DEFAULT-FAINT", m))
        elif is_default_f_simulation_meta(m):
            targets.append(("default_f", "DEFAULT-F", m))
        elif is_stage1_simulation_meta(m):
            targets.append(("stage1", "STAGE 1", m))

    refs: dict[str, object] = {}
    for key, label, meta in targets:
        slug = str(meta["slug"])
        sdir = public_dir / slug
        if not sdir.is_dir():
            continue
        m_path = find_metrics_path(sdir)
        m_data = load_json_safe(m_path) if m_path is not None else {}
        opt = extract_optical_explorer_data(sdir, m_data)
        compact: dict[str, object] = {"slug": slug, "label": label}
        wf = opt.get("wf_timeseries")
        if isinstance(wf, dict) and wf.get("t_phys_s"):
            compact["wf_timeseries"] = {
                k: wf[k]
                for k in ("t_phys_s", "rms_stg1_nm", "rms_final_nm")
                if k in wf
            }
        sr = opt.get("strehl_timeseries")
        if isinstance(sr, dict) and sr.get("t_phys_s"):
            compact["strehl_timeseries"] = {
                k: sr[k]
                for k in ("t_phys_s", "vis_final_inst", "nir_final_inst", "vis_stg1_inst")
                if k in sr
            }
        if isinstance(opt.get("contrast_table"), list):
            compact["contrast_table"] = opt["contrast_table"]
        if len(compact) > 2:
            refs[key] = compact

    js_dir = public_dir / "assets" / "js"
    js_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(refs, separators=(",", ":")).replace("</", "<\\/")
    (js_dir / "baseline-refs.js").write_text(
        f"window.CACAO_BASELINE_REFS={payload};\n", encoding="utf-8"
    )


def render_css_tags(rel_root: str) -> str:
    """Return <link rel='stylesheet'> tags using relative paths from rel_root."""
    base = rel_root.rstrip("/") or "."
    return "\n".join(
        f'<link rel="stylesheet" href="{html.escape(base, quote=True)}/assets/css/{f}">'
        for f in CSS_FILES
    )


def render_js_tags(rel_root: str, page_scripts: tuple[str, ...] = ()) -> str:
    """Return <script src='...'> tags for common and page-specific scripts."""
    base = rel_root.rstrip("/") or "."
    all_scripts = list(COMMON_JS_FILES)
    for sc in page_scripts:
        if sc and sc not in all_scripts:
            all_scripts.append(sc)
    return "\n".join(
        f'<script src="{html.escape(base, quote=True)}/assets/js/{s}"></script>'
        for s in all_scripts
    )
