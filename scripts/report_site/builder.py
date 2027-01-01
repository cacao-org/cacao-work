#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Static Firebase Hosting knowledge-repository builder and asset stager."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from .assets import (
    stage_cal_fft_gn_visuals,
    stage_site_assets,
    stage_turbulence_visuals,
    write_baseline_refs_js,
    write_search_index_js,
)
from .constants import (
    ASSET_EXTS,
    DEFAULT_F_SIMULATION_SLUG,
    DEFAULT_SIMULATION_SLUG,
    STAGE1_SIMULATION_SLUG,
)
from .cross_links import refresh_cross_links
from .extractors import (
    build_algorithms_catalog,
    build_bench_opt_lookup,
    build_compute_unit_catalog,
    build_options_catalog,
    extract_eof_pf_data,
    extract_eof_regime_data,
    extract_metrics_highlights,
    extract_optical_explorer_data,
    extract_pipeline_selection_from_sim,
    extract_pyrwfs_telemetry_data,
    extract_referenced_simulations,
    extract_runtime_explorer_data,
    extract_runtime_summary,
    extract_selfrm_data,
    extract_sim_dynamic_charts,
    extract_simulation_timestamp,
    extract_tech_report_dynamic_charts,
    extract_turbulence_profile,
    extract_windlayers_anim_data,
    find_bench_path,
    find_metrics_path,
    is_default_f_simulation_meta,
    is_default_simulation_meta,
    is_stage1_simulation_meta,
    is_tech_report_meta,
    load_cacaosim_schema,
    load_json_safe,
    parse_bench_file,
    parse_utc_timestamp,
)
from .markdown import RenderContext, convert_markdown_to_html, split_simulation_markdown
from .media_opt import default_media_cache_dir, stage_and_optimize_asset
from .pages import (
    build_algorithm_detail_html,
    build_algorithms_index_html,
    build_cal_fft_gn_guide_html,
    build_extra_figures_section,
    build_front_page_html,
    build_interactive_lab_html,
    build_live_status_html,
    build_options_reference_html,
    build_predictive_control_guide_html,
    build_sim_config_html,
    build_sim_eof_html,
    build_sim_how_to_run_html,
    build_sim_modalbudget_html,
    build_sim_modalwhite_html,
    build_sim_optical_html,
    build_sim_overview_html,
    build_sim_pyrwfs_html,
    build_sim_runner_html,
    build_sim_runtime_html,
    build_simulations_catalog_html,
    build_stack_guide_html,
    build_tech_report_html,
    build_telemetry_files_section,
    build_topic_hub_html,
    build_turbulence_model_html,
    extract_modalbudget_stage_map,
    extract_modalwhite_stage_map,
)
from .pages.fragments import CURATED_STUDY_HERO_IMAGES, safe_json_embed
from .taxonomy import build_site_hierarchy, classify_report, load_taxonomy


def stage_assets(
    report_dir: Path,
    out_slug_dir: Path,
    include_fits: bool,
    *,
    optimize_media: bool = True,
    media_cache_dir: Path | None = None,
) -> list[Path]:
    """Recreate <site-dir>/public/<slug>/ and copy/optimize eligible report artifacts."""
    if out_slug_dir.exists():
        shutil.rmtree(out_slug_dir)
    out_slug_dir.mkdir(parents=True, exist_ok=True)
    allowed = set(ASSET_EXTS)
    if include_fits:
        allowed.add(".fits")
    cache_dir = (
        media_cache_dir
        if media_cache_dir is not None
        else (default_media_cache_dir(out_slug_dir) if optimize_media else None)
    )
    staged: list[Path] = []
    for item in sorted(report_dir.iterdir(), key=lambda p: p.name.lower()):
        if not item.is_file() or item.name == "report_meta.json":
            continue
        if item.suffix.lower() in allowed:
            dest = out_slug_dir / item.name
            if optimize_media:
                stage_and_optimize_asset(
                    item,
                    dest,
                    optimize_media=True,
                    cache_dir=cache_dir,
                )
            else:
                shutil.copy2(item, dest)
            staged.append(dest)
    return staged


def _load_staged_metas(public_dir: Path) -> list[dict[str, object]]:
    metas: list[dict[str, object]] = []
    if not public_dir.is_dir():
        return metas
    for meta_path in sorted(public_dir.glob("*/report_meta.json")):
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                if not is_tech_report_meta(loaded) and not loaded.get("simulation_utc"):
                    ropts = load_json_safe(meta_path.parent / "run_options.json")
                    sim_utc, sim_iso, sim_ep = extract_simulation_timestamp(
                        None,
                        meta_path.parent,
                        run_options=ropts or None,
                    )
                    if not sim_utc:
                        parsed = parse_utc_timestamp(loaded.get("updated_utc"))
                        if parsed is not None:
                            sim_utc, sim_iso, sim_ep = parsed
                    if sim_utc:
                        loaded["simulation_utc"] = sim_utc
                        loaded["simulation_iso"] = sim_iso
                        loaded["simulation_epoch"] = sim_ep
                if not is_tech_report_meta(loaded) and not isinstance(
                    loaded.get("turbulence_profile"), dict
                ):
                    m_path = find_metrics_path(meta_path.parent)
                    m_data = load_json_safe(m_path) if m_path is not None else {}
                    ropts = load_json_safe(meta_path.parent / "run_options.json")
                    loaded["turbulence_profile"] = extract_turbulence_profile(
                        m_data, ropts or None, meta_path.parent
                    )
                if is_default_simulation_meta(loaded):
                    loaded["is_default"] = True
                elif is_default_f_simulation_meta(loaded):
                    loaded["is_default_f"] = True
                elif is_stage1_simulation_meta(loaded):
                    loaded["is_stage1"] = True
                if not is_tech_report_meta(loaded):
                    sim_dir = meta_path.parent
                    curated_figs = (
                        "psf_comparison_2x3.png",
                        "coro_before_after_psf.png",
                        "wf_strehl_timeseries_4x1.png",
                        "psf_radial_profiles.png",
                        "perturb_summary_2x2.png",
                        "petal_ctrl_summary_3x2.png",
                        "adc_dispersion_summary.png",
                        "pyrwfs_flux_strehl_2x2.png",
                        "pyrwfs_pupil_maps_2x4.png",
                        "pyrwfs_align_jitter_2x2.png",
                        "pyrwfs_windlayers_evolution.png",
                        "pyrwfs_windlayers_2x2.png",
                        "pyrwfs_windlayers_regimes_1x3.png",
                        "modal_gains_1x2.png",
                        "modal_ctrl_dynamics_3x2.png",
                        "mlat_latency_1x2.png",
                        "selfrm_summary_2x4.png",
                        "predictive_control_summary_2x2.png",
                        "eof_mem_reg_summary_3x2.png",
                        "eof_pf_matrix_3d.png",
                        "compute_timeline_4x1.png",
                        "cacaosim_gui_schematic.png",
                        "dm_samples_5x4.png",
                        "wfs_samples_5x4.png",
                        "wf_samples_5x3.png",
                        "psf_inst_vis_5x3.png",
                        "psf_inst_nir_5x3.png",
                    )
                    avail_figs = [fn for fn in curated_figs if (sim_dir / fn).is_file()]
                    if avail_figs:
                        loaded["staged_figures"] = avail_figs
                    media: dict[str, str] = {}
                    for vname in ("wfs_psf_short_evolution.mp4", "wfs_psf_full_evolution.mp4"):
                        if (sim_dir / vname).is_file():
                            media["video"] = vname
                            pname = f"{Path(vname).stem}_poster.png"
                            if (sim_dir / pname).is_file():
                                media["poster"] = pname
                            break
                    for iname in (
                        "psf_comparison_2x3.png",
                        "coro_before_after_psf.png",
                        "wf_strehl_timeseries_4x1.png",
                    ):
                        if (sim_dir / iname).is_file():
                            media["img"] = iname
                            break
                    if media:
                        loaded["showcase_media"] = media
                else:
                    study_dir = meta_path.parent
                    study_slug = str(loaded.get("slug") or study_dir.name)
                    study_imgs = sorted(
                        p.name
                        for p in study_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg")
                    )
                    if study_imgs:
                        loaded["staged_figures"] = study_imgs
                        curated = CURATED_STUDY_HERO_IMAGES.get(study_slug, "")
                        loaded["hero_figure"] = (
                            curated if (curated and curated in study_imgs) else study_imgs[0]
                        )
                metas.append(loaded)
        except (OSError, json.JSONDecodeError):
            continue
    return metas


def write_root_indices_and_firebase(
    site_dir: Path,
    project_id: str | None,
    site_id: str | None,
) -> None:
    """Build Hub, Topic Hubs, Simulations Catalog, Stack Guide, Assets, & firebase.json."""
    public_dir = site_dir / "public"
    public_dir.mkdir(parents=True, exist_ok=True)
    taxonomy = load_taxonomy()
    metas = _load_staged_metas(public_dir)
    hierarchy = build_site_hierarchy(metas, taxonomy)

    stage_site_assets(public_dir)
    options_catalog = build_options_catalog(public_dir)
    algo_catalog = build_algorithms_catalog()
    write_search_index_js(
        public_dir,
        hierarchy,
        options_catalog=options_catalog,
        algo_catalog=algo_catalog,
    )
    write_baseline_refs_js(public_dir, hierarchy)

    front_html = build_front_page_html(hierarchy)
    (public_dir / "reports.html").write_text(front_html, encoding="utf-8")
    (public_dir / "index.html").write_text(front_html, encoding="utf-8")

    lab_dir = public_dir / "lab"
    lab_dir.mkdir(parents=True, exist_ok=True)
    (lab_dir / "index.html").write_text(
        build_interactive_lab_html(hierarchy), encoding="utf-8"
    )

    sims_dir = public_dir / "simulations"
    sims_dir.mkdir(parents=True, exist_ok=True)
    (sims_dir / "index.html").write_text(
        build_simulations_catalog_html(hierarchy), encoding="utf-8"
    )

    live_dir = public_dir / "live"
    live_dir.mkdir(parents=True, exist_ok=True)
    (live_dir / "index.html").write_text(
        build_live_status_html(hierarchy), encoding="utf-8"
    )

    run_dir = public_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "index.html").write_text(
        build_sim_runner_html(hierarchy, public_dir), encoding="utf-8"
    )

    turb_dir = public_dir / "turbulence"
    turb_dir.mkdir(parents=True, exist_ok=True)
    stage_turbulence_visuals(public_dir)
    (turb_dir / "index.html").write_text(
        build_turbulence_model_html(hierarchy, options_catalog), encoding="utf-8"
    )

    pc_dir = public_dir / "predictive-control"
    pc_dir.mkdir(parents=True, exist_ok=True)
    (pc_dir / "index.html").write_text(
        build_predictive_control_guide_html(hierarchy, options_catalog), encoding="utf-8"
    )

    cfg_dir = public_dir / "cal-fft-gn"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    stage_cal_fft_gn_visuals(public_dir)
    (cfg_dir / "index.html").write_text(
        build_cal_fft_gn_guide_html(hierarchy, options_catalog), encoding="utf-8"
    )

    algos_dir = public_dir / "algorithms"
    algos_dir.mkdir(parents=True, exist_ok=True)
    algo_entries: list[dict[str, object]] = algo_catalog["entries"]  # type: ignore[assignment]
    valid_algo_slugs = {str(e["slug"]) for e in algo_entries}
    for old_sub in list(algos_dir.iterdir()):
        if old_sub.is_dir() and old_sub.name not in valid_algo_slugs:
            shutil.rmtree(old_sub)
    default_sim_meta = next(
        (m for m in (hierarchy.get("run_metas") or []) if isinstance(m, dict) and is_default_simulation_meta(m)),
        None,
    )
    default_sim_dir = (
        public_dir / str(default_sim_meta["slug"])
        if isinstance(default_sim_meta, dict) and default_sim_meta.get("slug")
        else None
    )
    default_sim_profile = extract_pipeline_selection_from_sim(
        default_sim_dir,
        meta=default_sim_meta,
        pcat=algo_catalog.get("pipeline_choices"),  # type: ignore[arg-type]
        role="DEFAULT",
    )
    stage1_sim_meta = next(
        (m for m in (hierarchy.get("run_metas") or []) if isinstance(m, dict) and is_stage1_simulation_meta(m)),
        None,
    )
    stage1_sim_dir = (
        public_dir / str(stage1_sim_meta["slug"])
        if isinstance(stage1_sim_meta, dict) and stage1_sim_meta.get("slug")
        else None
    )
    stage1_sim_profile = extract_pipeline_selection_from_sim(
        stage1_sim_dir,
        meta=stage1_sim_meta,
        pcat=algo_catalog.get("pipeline_choices"),  # type: ignore[arg-type]
        role="STAGE1",
    )
    (algos_dir / "index.html").write_text(
        build_algorithms_index_html(
            hierarchy,
            algo_catalog,
            options_catalog,
            default_sim_profile=default_sim_profile,
            stage1_sim_profile=stage1_sim_profile,
        ),
        encoding="utf-8",
    )
    # Locate Default Simulation's windlayers animation payload for /algorithms/wind/
    featured_wind_anim: dict[str, object] | None = None
    cand_wl_metas: list[dict[str, object]] = []
    if isinstance(default_sim_meta, dict):
        cand_wl_metas.append(default_sim_meta)
    for rm in hierarchy.get("run_metas") or []:
        if isinstance(rm, dict) and rm is not default_sim_meta:
            cand_wl_metas.append(rm)
    for cm in cand_wl_metas:
        cslug = str(cm.get("slug") or "")
        if not cslug:
            continue
        cdir = public_dir / cslug
        anim_js = cdir / "windlayers_anim_data.js"
        if not anim_js.is_file():
            continue
        wsum = load_json_safe(cdir / "windlayers_summary.json")
        evo = wsum.get("evolution") if isinstance(wsum, dict) and isinstance(wsum.get("evolution"), dict) else {}
        is_bulk = evo.get("source") != "wl1_history" and not (evo.get("layer_points") or [])
        has_vm = bool(wsum.get("has_vmaps")) or bool(wsum.get("regime_snapshots")) if isinstance(wsum, dict) else False
        vmm = ""
        try:
            head_txt = anim_js.read_text(encoding="utf-8", errors="ignore")
            if '"mode":"per_update"' in head_txt:
                vmm = "per_update"
                has_vm = True
            elif '"mode":"regime_snapshots"' in head_txt:
                vmm = "regime_snapshots"
                has_vm = True
        except OSError:
            pass
        featured_wind_anim = {
            "slug": cslug,
            "title": str(cm.get("title") or cslug),
            "data_script": f"../../{cslug}/windlayers_anim_data.js",
            "has_vmaps": has_vm,
            "vmap_mode": vmm,
            "is_bulk_only": is_bulk,
        }
        break

    # Locate Default Simulation's selfRM payload for /algorithms/srm/
    featured_selfrm: dict[str, object] | None = None
    for cm in cand_wl_metas:
        cslug = str(cm.get("slug") or "")
        if not cslug:
            continue
        cdir = public_dir / cslug
        srm_js_p = cdir / "selfrm_data.js"
        if not srm_js_p.is_file():
            continue
        m_p = find_metrics_path(cdir)
        m_d = load_json_safe(m_p) if m_p is not None else {}
        srm_sum, _ = extract_selfrm_data(cdir, cdir, m_d, write_csv=False)
        if srm_sum is not None:
            featured_selfrm = {
                "slug": cslug,
                "title": str(cm.get("title") or cslug),
                "data_script": f"../../{cslug}/selfrm_data.js",
                "csv_href": f"../../{cslug}/selfrm_optical_gain.csv"
                if (cdir / "selfrm_optical_gain.csv").is_file()
                else "",
                "summary": srm_sum,
            }
            break

    for algo_entry in algo_entries:
        adir = algos_dir / str(algo_entry["slug"])
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "index.html").write_text(
            build_algorithm_detail_html(
                algo_entry,
                hierarchy,
                algo_catalog,
                options_catalog,
                featured_wind_anim=featured_wind_anim if algo_entry.get("code") == "WIND" else None,
                featured_selfrm=featured_selfrm if algo_entry.get("code") == "SRM" else None,
            ),
            encoding="utf-8",
        )

    ref_dir = public_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "index.html").write_text(
        build_options_reference_html(hierarchy, options_catalog), encoding="utf-8"
    )

    stack_dir = public_dir / "stack"
    stack_dir.mkdir(parents=True, exist_ok=True)
    (stack_dir / "index.html").write_text(
        build_stack_guide_html(hierarchy), encoding="utf-8"
    )

    topics_dir = public_dir / "topics"
    topics_dir.mkdir(parents=True, exist_ok=True)
    valid_dom_ids = {str(d["id"]) for d in taxonomy}
    for old in list(topics_dir.iterdir()):
        if old.is_dir() and old.name not in valid_dom_ids:
            shutil.rmtree(old)
    for dom in taxonomy:
        did = str(dom["id"])
        ddir = topics_dir / did
        ddir.mkdir(parents=True, exist_ok=True)
        (ddir / "index.html").write_text(
            build_topic_hub_html(did, hierarchy), encoding="utf-8"
        )

    refresh_cross_links(public_dir, hierarchy)

    hosting_cfg: dict[str, object] = {
        "public": "public",
        "ignore": ["firebase.json", "**/.*", "**/node_modules/**"],
        "cleanUrls": False,
        "headers": [
            {
                "source": "**/*.@(png|jpg|jpeg|svg|webp|mp4|webm)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=86400"}],
            },
            {
                "source": "**/*.@(html|css|js|json|csv|tsv|txt|dat|bench)",
                "headers": [{"key": "Cache-Control", "value": "no-cache"}],
            },
        ],
    }
    if site_id:
        hosting_cfg["site"] = site_id

    access_req_validate = (
        "newData.hasChildren(['email', 'name', 'requested_utc']) && "
        "newData.child('email').isString() && newData.child('email').val().length <= 160 && "
        "newData.child('name').isString() && newData.child('name').val().length <= 120 && "
        "(!newData.child('affiliation').exists() || "
        "(newData.child('affiliation').isString() && "
        "newData.child('affiliation').val().length <= 160)) && "
        "(!newData.child('note').exists() || "
        "(newData.child('note').isString() && newData.child('note').val().length <= 400))"
    )
    job_req_write = (
        "auth != null && auth.uid === $uid && !data.exists() && "
        "root.child('users').child($uid).child('approved').val() === true && "
        "(root.child('users').child($uid).child('tier').val() === 'admin' || "
        "root.child('users').child($uid).child('active_job_count').val() < "
        "root.child('users').child($uid).child('max_queued').val())"
    )
    job_req_validate = (
        "newData.hasChildren(['label', 'params', 'submitted_utc']) && "
        "newData.child('label').isString() && "
        "newData.child('label').val().length >= 1 && "
        "newData.child('label').val().length <= 80 && "
        "(!newData.child('notes').exists() || "
        "(newData.child('notes').isString() && newData.child('notes').val().length <= 280))"
    )
    cancel_req_write = (
        "auth != null && auth.uid === $uid && "
        "root.child('users').child($uid).child('approved').val() === true && "
        "(root.child('jobs').child($job_id).child('uid').val() === $uid || "
        "root.child('users').child($uid).child('tier').val() === 'admin')"
    )
    db_rules = {
        "rules": {
            ".read": False,
            ".write": False,
            "live_status": {
                ".read": True,
                ".write": False,
            },
            "worker_status": {
                ".read": True,
                ".write": False,
            },
            "users": {
                "$uid": {
                    ".read": "auth != null && auth.uid === $uid",
                    ".write": False,
                }
            },
            "access_requests": {
                "$uid": {
                    ".read": "auth != null && auth.uid === $uid",
                    ".write": "auth != null && auth.uid === $uid && !data.exists()",
                    ".validate": access_req_validate,
                }
            },
            "job_requests": {
                "$uid": {
                    ".read": "auth != null && auth.uid === $uid",
                    "$req_id": {
                        ".write": job_req_write,
                        ".validate": job_req_validate,
                    },
                }
            },
            "cancel_requests": {
                "$uid": {
                    "$job_id": {
                        ".read": "auth != null && auth.uid === $uid",
                        ".write": cancel_req_write,
                        ".validate": "newData.hasChildren(['requested_utc'])",
                    }
                }
            },
            "jobs": {
                ".read": (
                    "auth != null && "
                    "root.child('users').child(auth.uid).child('approved').val() === true"
                ),
                ".write": False,
            },
        }
    }
    (site_dir / "database.rules.json").write_text(
        json.dumps(db_rules, indent=2) + "\n", encoding="utf-8"
    )

    (site_dir / "firebase.json").write_text(
        json.dumps(
            {
                "hosting": hosting_cfg,
                "database": {"rules": "database.rules.json"},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if project_id:
        (site_dir / ".firebaserc").write_text(
            json.dumps({"projects": {"default": project_id}}, indent=2) + "\n",
            encoding="utf-8",
        )


def build_site(
    report_dir: Path,
    site_dir: Path,
    slug: str,
    project_id: str | None = None,
    site_id: str | None = None,
    include_fits: bool = False,
    *,
    skip_root_refresh: bool = False,
    is_default: bool = False,
    is_default_f: bool = False,
    is_stage1: bool = False,
    optimize_media: bool = True,
    media_cache_dir: Path | None = None,
) -> dict[str, object]:
    """Stage assets and build static web pages for report_dir into site_dir."""
    report_dir = report_dir.resolve()
    site_dir = site_dir.resolve()
    report_md_path = report_dir / "REPORT.md"
    if not report_md_path.is_file():
        raise FileNotFoundError(f"Missing REPORT.md in {report_dir}")

    md_text = report_md_path.read_text(encoding="utf-8")
    compute_md_path = report_dir / "COMPUTE_REPORT.md"
    has_compute = compute_md_path.is_file()
    out_slug_dir = site_dir / "public" / slug
    staged_files = stage_assets(
        report_dir,
        out_slug_dir,
        include_fits,
        optimize_media=optimize_media,
        media_cache_dir=media_cache_dir,
    )
    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    taxonomy = load_taxonomy()
    study_meta = load_json_safe(out_slug_dir / "study_meta.json")
    is_tech = is_tech_report_meta(study_meta)
    public_dir = site_dir / "public"
    existing_metas = [
        m for m in _load_staged_metas(public_dir) if str(m.get("slug", "")) != slug
    ]
    known_siblings = {str(m.get("slug", "")) for m in existing_metas if m.get("slug")}

    if is_tech:
        known_sim_slugs = {
            str(m.get("slug", ""))
            for m in existing_metas
            if m.get("slug") and not is_tech_report_meta(m)
        }
        known_tech_slugs = {
            str(m.get("slug", ""))
            for m in existing_metas
            if m.get("slug") and is_tech_report_meta(m)
        }
        ref_sims = extract_referenced_simulations(
            md_text,
            study_meta,
            known_sims=known_sim_slugs or None,
            excluded_slugs=known_tech_slugs,
        )
        archived_sims = (
            [str(a).strip() for a in study_meta.get("archived_simulations") or [] if str(a).strip()]
            if isinstance(study_meta.get("archived_simulations"), list)
            else []
        )
        tr_dyn_charts, tr_pivot_spec = extract_tech_report_dynamic_charts(
            out_slug_dir, slug, src_dir=report_dir
        )
        ctx = RenderContext(
            out_slug_dir,
            has_compute_report=False,
            is_simulation=False,
            known_siblings=known_siblings,
            dynamic_charts=tr_dyn_charts,
        )
        report_body, det_rtitle = convert_markdown_to_html(md_text, ctx)
        report_title = det_rtitle or f"Technical Report ({slug})"
        has_repro = 'id="reproducibility-github-provenance"' in report_body
        extra_figs_html = build_extra_figures_section(staged_files, ctx)
        data_files_html = build_telemetry_files_section(staged_files)

        all_slug_files = [p for p in out_slug_dir.iterdir() if p.is_file()]
        meta: dict[str, object] = {
            "title": report_title,
            "slug": slug,
            "report_type": "tech_report",
            "has_compute_report": False,
            "has_repro_section": has_repro,
            "badges": [str(b) for b in (study_meta.get("badges") or [])]
            if isinstance(study_meta.get("badges"), list)
            else [],
            "referenced_simulations": ref_sims,
            "updated_utc": updated_utc,
            "total_bytes": sum(p.stat().st_size for p in all_slug_files),
            "file_count": len(all_slug_files) + 1,
        }
        if archived_sims:
            meta["archived_simulations"] = archived_sims
        for skey in ("nav_label", "button_label", "summary", "topic", "domain", "subtopic"):
            if study_meta.get(skey):
                meta[skey] = str(study_meta[skey])
        if isinstance(study_meta.get("cacao_features"), list):
            meta["cacao_features"] = [str(f) for f in study_meta["cacao_features"]]
        if isinstance(study_meta.get("reproducibility"), dict):
            meta["reproducibility"] = study_meta["reproducibility"]

        dom_id, sub_id = classify_report(meta, taxonomy)
        meta["domain"] = dom_id
        meta["subtopic"] = sub_id
        hierarchy = build_site_hierarchy([*existing_metas, meta], taxonomy)

        tech_html = build_tech_report_html(
            slug=slug,
            title=report_title,
            domain_id=dom_id,
            study_meta=study_meta,
            hierarchy=hierarchy,
            report_body_html=report_body,
            extra_figs_html=extra_figs_html,
            data_files_html=data_files_html,
            has_repro_section=has_repro,
            has_mermaid=ctx.has_mermaid,
            updated_utc=updated_utc,
            has_dynamic_charts=ctx.has_dynamic_charts,
            pivot_spec=tr_pivot_spec,
        )
        (out_slug_dir / "index.html").write_text(tech_html, encoding="utf-8")
    else:
        sections = split_simulation_markdown(md_text)
        badges, repro_dict, cmp_dict, params_dict, metrics_data = extract_metrics_highlights(
            out_slug_dir
        )
        ropts_path = out_slug_dir / "run_options.json"
        run_options = load_json_safe(ropts_path) if ropts_path.is_file() else None
        turb_profile = extract_turbulence_profile(metrics_data, run_options, out_slug_dir)
        sim_utc, sim_iso, sim_epoch = extract_simulation_timestamp(
            report_dir,
            out_slug_dir,
            metrics_data=metrics_data,
            run_options=run_options,
        )
        bench_path = find_bench_path(out_slug_dir)
        bench_sections = parse_bench_file(bench_path)
        explorer_data = extract_optical_explorer_data(out_slug_dir, metrics_data)
        pyrwfs_data = extract_pyrwfs_telemetry_data(out_slug_dir, metrics_data)
        has_pyrwfs = pyrwfs_data is not None
        wl_anim_data = extract_windlayers_anim_data(
            report_dir,
            out_slug_dir,
            wl_data=pyrwfs_data.get("windlayers") if isinstance(pyrwfs_data, dict) else None,
        )
        if wl_anim_data is not None:
            (out_slug_dir / "windlayers_anim_data.js").write_text(
                f"window.CACAO_WL_ANIM_DATA={safe_json_embed(wl_anim_data)};\n",
                encoding="utf-8",
            )
        eof_pf_data = extract_eof_pf_data(report_dir, metrics_data)
        if eof_pf_data is not None:
            (out_slug_dir / "eof_pf_data.js").write_text(
                f"window.CACAO_EOF_PF_DATA={safe_json_embed(eof_pf_data)};\n",
                encoding="utf-8",
            )
        selfrm_summary, selfrm_js = extract_selfrm_data(
            report_dir, out_slug_dir, metrics_data
        )
        if selfrm_js is not None:
            (out_slug_dir / "selfrm_data.js").write_text(
                f"window.CACAO_SELFRM_DATA={safe_json_embed(selfrm_js)};\n",
                encoding="utf-8",
            )
            srm_csv_p = out_slug_dir / "selfrm_optical_gain.csv"
            if srm_csv_p.is_file() and srm_csv_p not in staged_files:
                staged_files.append(srm_csv_p)
        eof_regime_data = extract_eof_regime_data(
            out_slug_dir,
            metrics_data,
            run_options=run_options,
            eof_pf_data=eof_pf_data,
        )
        has_eof = eof_regime_data is not None
        modalwhite_data = metrics_data.get("modalwhite")
        if not isinstance(modalwhite_data, dict) or not extract_modalwhite_stage_map(modalwhite_data):
            mw_p = out_slug_dir / "modalwhite_stats.json"
            mw_file = load_json_safe(mw_p) if mw_p.is_file() else None
            if isinstance(mw_file, dict):
                modalwhite_data = mw_file
        has_modalwhite = bool(extract_modalwhite_stage_map(modalwhite_data))
        modalbudget_data = metrics_data.get("modalbudget")
        if not isinstance(modalbudget_data, dict) or not extract_modalbudget_stage_map(
            modalbudget_data
        ):
            mb_p = out_slug_dir / "modalbudget_stats.json"
            mb_file = load_json_safe(mb_p) if mb_p.is_file() else None
            if isinstance(mb_file, dict):
                modalbudget_data = mb_file
        has_modalbudget = bool(extract_modalbudget_stage_map(modalbudget_data))
        runtime_data = extract_runtime_explorer_data(out_slug_dir)
        runtime_summary = extract_runtime_summary(runtime_data)
        try:
            units = build_compute_unit_catalog(
                metrics_data,
                bench_sections,
                runtime_data,
                params_dict,
                run_options=run_options,
            )
        except TypeError:
            units = build_compute_unit_catalog(
                metrics_data, bench_sections, runtime_data, params_dict
            )

        sim_dyn_charts = extract_sim_dynamic_charts(
            out_slug_dir,
            metrics_data,
            runtime_data,
        )
        ctx = RenderContext(
            out_slug_dir,
            has_compute_report=has_compute,
            has_pyrwfs_report=has_pyrwfs,
            has_eof_report=has_eof,
            has_modalwhite_report=has_modalwhite,
            has_modalbudget_report=has_modalbudget,
            is_simulation=True,
            known_siblings=known_siblings,
            dynamic_charts=sim_dyn_charts,
        )
        preamble_html, _ = (
            convert_markdown_to_html(sections["preamble"], ctx, {})
            if sections["preamble"]
            else ("", "")
        )
        report_title = sections["title"] or f"AO Simulation Report ({slug})"

        all_slug_files = [p for p in out_slug_dir.iterdir() if p.is_file()]
        meta = {
            "title": report_title,
            "slug": slug,
            "report_type": "simulation",
            "has_compute_report": has_compute,
            "has_pyrwfs_report": has_pyrwfs,
            "has_eof_report": has_eof,
            "has_modalwhite_report": has_modalwhite,
            "has_modalbudget_report": has_modalbudget,
            "has_repro_section": True,
            "badges": badges,
            "updated_utc": updated_utc,
            "total_bytes": sum(p.stat().st_size for p in all_slug_files),
            "file_count": len(all_slug_files) + 1,
        }
        if sim_utc:
            meta["simulation_utc"] = sim_utc
            meta["simulation_iso"] = sim_iso
            meta["simulation_epoch"] = sim_epoch
        if repro_dict is not None:
            meta["reproducibility"] = repro_dict
        if cmp_dict is not None:
            meta["comparison"] = cmp_dict
        if params_dict:
            meta["parameters"] = params_dict
        if turb_profile:
            meta["turbulence_profile"] = turb_profile
        if runtime_summary:
            meta["runtime_summary"] = runtime_summary
        if is_default or bool(study_meta.get("is_default")) or slug == DEFAULT_SIMULATION_SLUG:
            meta["is_default"] = True
        elif (
            is_default_f
            or bool(study_meta.get("is_default_f"))
            or slug == DEFAULT_F_SIMULATION_SLUG
        ):
            meta["is_default_f"] = True
        elif is_stage1 or bool(study_meta.get("is_stage1")) or slug == STAGE1_SIMULATION_SLUG:
            meta["is_stage1"] = True
        for skey in ("domain", "subtopic"):
            if study_meta.get(skey):
                meta[skey] = str(study_meta[skey])

        dom_id, sub_id = classify_report(meta, taxonomy)
        meta["domain"] = dom_id
        meta["subtopic"] = sub_id
        hierarchy = build_site_hierarchy([*existing_metas, meta], taxonomy)

        overview_html = build_sim_overview_html(
            slug=slug,
            title=report_title,
            domain_id=dom_id,
            hierarchy=hierarchy,
            preamble_html=preamble_html,
            badges=badges,
            params=params_dict,
            cmp_dict=cmp_dict,
            runtime_summary=runtime_summary,
            metrics_data=metrics_data,
            out_slug_dir=out_slug_dir,
            staged_files=staged_files,
            has_compute_report=has_compute,
            has_pyrwfs_report=has_pyrwfs,
            has_eof_report=has_eof,
            has_modalwhite_report=has_modalwhite,
            has_modalbudget_report=has_modalbudget,
            updated_utc=updated_utc,
            turb_profile=turb_profile,
            selfrm_summary=selfrm_summary,
        )
        overview_html = overview_html.replace(
            'href="#reproducibility-github-provenance"',
            'href="how_to_run.html#reproducibility-github-provenance"',
        )
        (out_slug_dir / "index.html").write_text(overview_html, encoding="utf-8")

        bench_opt_lookup = build_bench_opt_lookup(load_cacaosim_schema())

        config_html = build_sim_config_html(
            slug=slug,
            title=report_title,
            domain_id=dom_id,
            hierarchy=hierarchy,
            config_md=sections["config"],
            gui_md=sections["gui_md"],
            loop_calib_md=sections.get("loop_calib_md", ""),
            metrics_data=metrics_data,
            bench_sections=bench_sections,
            bench_path=bench_path,
            out_slug_dir=out_slug_dir,
            ctx=ctx,
            has_compute_report=has_compute,
            has_pyrwfs_report=has_pyrwfs,
            has_eof_report=has_eof,
            has_modalwhite_report=has_modalwhite,
            has_modalbudget_report=has_modalbudget,
            updated_utc=updated_utc,
            bench_opt_lookup=bench_opt_lookup,
            turb_profile=turb_profile,
            selfrm_summary=selfrm_summary,
        )
        (out_slug_dir / "config.html").write_text(config_html, encoding="utf-8")

        optical_html = build_sim_optical_html(
            slug=slug,
            title=report_title,
            domain_id=dom_id,
            hierarchy=hierarchy,
            optical_md=sections["optical"],
            explorer_data=explorer_data,
            eof_pf_data=eof_pf_data,
            staged_files=staged_files,
            ctx=ctx,
            has_compute_report=has_compute,
            has_pyrwfs_report=has_pyrwfs,
            has_eof_report=has_eof,
            has_modalwhite_report=has_modalwhite,
            has_modalbudget_report=has_modalbudget,
            updated_utc=updated_utc,
            turb_profile=turb_profile,
            eof_md=sections.get("eof", ""),
            temporal_md=sections.get("temporal_md", ""),
            video_md=sections.get("video_md", ""),
            snapshots_md=sections.get("snapshots_md", ""),
            wfs_snap_md=sections.get("wfs_snap_md", ""),
            has_loop_calib=bool(sections.get("loop_calib_md")),
            selfrm_summary=selfrm_summary,
        )
        (out_slug_dir / "optical.html").write_text(optical_html, encoding="utf-8")

        if has_eof and eof_regime_data is not None:
            eof_html = build_sim_eof_html(
                slug=slug,
                title=report_title,
                domain_id=dom_id,
                hierarchy=hierarchy,
                eof_data=eof_regime_data,
                eof_pf_data=eof_pf_data,
                out_slug_dir=out_slug_dir,
                has_compute_report=has_compute,
                has_pyrwfs_report=has_pyrwfs,
                has_modalwhite_report=has_modalwhite,
                has_modalbudget_report=has_modalbudget,
                updated_utc=updated_utc,
                dynamic_charts=sim_dyn_charts,
                eof_md=sections.get("eof", ""),
            )
            (out_slug_dir / "eof.html").write_text(eof_html, encoding="utf-8")

        if has_pyrwfs and pyrwfs_data is not None:
            pyrwfs_html = build_sim_pyrwfs_html(
                slug=slug,
                title=report_title,
                domain_id=dom_id,
                hierarchy=hierarchy,
                pyrwfs_data=pyrwfs_data,
                out_slug_dir=out_slug_dir,
                has_compute_report=has_compute,
                has_eof_report=has_eof,
                has_modalwhite_report=has_modalwhite,
                has_modalbudget_report=has_modalbudget,
                updated_utc=updated_utc,
                dynamic_charts=sim_dyn_charts,
                wl_anim_data=wl_anim_data,
            )
            (out_slug_dir / "pyrwfs.html").write_text(pyrwfs_html, encoding="utf-8")

        if has_modalwhite and isinstance(modalwhite_data, dict):
            modalwhite_html = build_sim_modalwhite_html(
                slug=slug,
                title=report_title,
                domain_id=dom_id,
                hierarchy=hierarchy,
                modalwhite_data=modalwhite_data,
                out_slug_dir=out_slug_dir,
                has_compute_report=has_compute,
                has_pyrwfs_report=has_pyrwfs,
                has_eof_report=has_eof,
                has_modalbudget_report=has_modalbudget,
                updated_utc=updated_utc,
            )
            (out_slug_dir / "modalwhite.html").write_text(modalwhite_html, encoding="utf-8")

        if has_modalbudget and isinstance(modalbudget_data, dict):
            modalbudget_html = build_sim_modalbudget_html(
                slug=slug,
                title=report_title,
                domain_id=dom_id,
                hierarchy=hierarchy,
                modalbudget_data=modalbudget_data,
                out_slug_dir=out_slug_dir,
                has_compute_report=has_compute,
                has_pyrwfs_report=has_pyrwfs,
                has_eof_report=has_eof,
                has_modalwhite_report=has_modalwhite,
                updated_utc=updated_utc,
            )
            (out_slug_dir / "modalbudget.html").write_text(modalbudget_html, encoding="utf-8")

        runtime_html = build_sim_runtime_html(
            slug=slug,
            title=report_title,
            domain_id=dom_id,
            hierarchy=hierarchy,
            compute_md_path=compute_md_path,
            runtime_data=runtime_data,
            ctx=ctx,
            has_compute_report=has_compute,
            has_pyrwfs_report=has_pyrwfs,
            has_eof_report=has_eof,
            has_modalwhite_report=has_modalwhite,
            has_modalbudget_report=has_modalbudget,
            updated_utc=updated_utc,
        )
        (out_slug_dir / "runtime.html").write_text(runtime_html, encoding="utf-8")
        if has_compute:
            (out_slug_dir / "compute_report.html").write_text(runtime_html, encoding="utf-8")
            (out_slug_dir / "compute.html").write_text(runtime_html, encoding="utf-8")

        how_to_run_html = build_sim_how_to_run_html(
            slug=slug,
            title=report_title,
            domain_id=dom_id,
            hierarchy=hierarchy,
            params=params_dict,
            metrics_data=metrics_data,
            units=units,
            repro_md=sections["repro"],
            ctx=ctx,
            has_compute_report=has_compute,
            has_pyrwfs_report=has_pyrwfs,
            has_eof_report=has_eof,
            has_modalwhite_report=has_modalwhite,
            has_modalbudget_report=has_modalbudget,
            updated_utc=updated_utc,
            run_options=run_options,
            turb_profile=turb_profile,
        )
        (out_slug_dir / "how_to_run.html").write_text(how_to_run_html, encoding="utf-8")

        all_slug_files = [p for p in out_slug_dir.iterdir() if p.is_file()]
        meta["total_bytes"] = sum(p.stat().st_size for p in all_slug_files)
        meta["file_count"] = len(all_slug_files) + 1

    (out_slug_dir / "report_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    if not skip_root_refresh:
        write_root_indices_and_firebase(site_dir, project_id, site_id)
    return meta


def rebuild_all_published(
    work_root: Path,
    site_dir: Path,
    project_id: str | None = None,
    site_id: str | None = None,
    include_fits: bool = False,
    *,
    optimize_media: bool = True,
    media_cache_dir: Path | None = None,
) -> list[dict[str, object]]:
    """Rebuild every existing published slug in site_dir whose source dir is in work_root."""
    public_dir = site_dir.resolve() / "public"
    if not public_dir.is_dir():
        raise FileNotFoundError(f"Missing public directory: {public_dir}")
    sim_slugs: list[str] = []
    tech_slugs: list[str] = []
    for mpath in sorted(public_dir.glob("*/report_meta.json")):
        slug = mpath.parent.name
        src_dir = work_root / slug
        if not (src_dir / "REPORT.md").is_file():
            continue
        study_meta = load_json_safe(src_dir / "study_meta.json")
        if is_tech_report_meta(study_meta):
            tech_slugs.append(slug)
        else:
            sim_slugs.append(slug)
    slugs = sim_slugs + tech_slugs
    metas: list[dict[str, object]] = []
    for slug in slugs:
        print(f"[build-ao-web-report] Rebuilding {slug}...")
        metas.append(
            build_site(
                work_root / slug,
                site_dir,
                slug,
                project_id=project_id,
                site_id=site_id,
                include_fits=include_fits,
                skip_root_refresh=True,
                optimize_media=optimize_media,
                media_cache_dir=media_cache_dir,
            )
        )
    write_root_indices_and_firebase(site_dir, project_id, site_id)
    return metas
