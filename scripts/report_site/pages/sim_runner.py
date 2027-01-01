#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dedicated Interactive Simulation Runner & Queue Page (/run/index.html)."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from sim_queue.schema import OPTION_INDEX, export_runner_schema_for_ui  # noqa: E402

from ..constants import FIREBASE_SDK_VERSION, LIVE_STATUS_RTDB_URL, load_firebase_web_config
from ..extractors.common import is_default_simulation_meta, is_stage1_simulation_meta
from .fragments import safe_json_embed
from .shell import render_page_shell

_CORE_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Atmosphere, Target & ADC",
        (
            "preset",
            "seeing",
            "star_mag",
            "disturb_speed",
            "phys_time",
            "zenith_deg",
            "adc_mode",
            "adc_opt_band",
            "coro_fpm",
            "bench_mode",
            "oversample",
        ),
    ),
    (
        "AO Loops & Predictive Control",
        (
            "wfs_recon",
            "cm_basis",
            "gain1",
            "gain2",
            "gain3",
            "no_lowfs",
            "no_stage2",
            "predictive",
            "pf_mode",
            "pf_order",
            "pf_blocksize",
            "pf_reg",
            "modalopt",
            "cmodes",
            "mr_dm1",
            "petal_ctrl",
            "selflearn",
        ),
    ),
    (
        "Perturbations & Telemetry",
        (
            "no_perturb",
            "no_wind_var",
            "no_wind_burst",
            "no_vib",
            "no_petal",
            "save_telemetry",
        ),
    ),
)


def _extract_safe_preset_params(sim_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Extract safe runner CLI params from a staged simulation's run_options / meta."""
    out: dict[str, Any] = {}
    ro_path = sim_dir / "run_options.json"
    raw_opts: dict[str, Any] = {}
    if ro_path.is_file():
        try:
            data = json.loads(ro_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                inner = data.get("options")
                raw_opts = inner if isinstance(inner, dict) else data
        except (OSError, json.JSONDecodeError):
            pass

    neg_map = {
        "enable_stage2": "no_stage2",
        "enable_lowfs": "no_lowfs",
        "petal_enable": "no_petal",
        "vib_enable": "no_vib",
        "wind_var": "no_wind_var",
        "wind_burst": "no_wind_burst",
        "pyrwfs_tlm": "no_pyrwfs_tlm",
        "scexao_dm_win": "no_scexao_dm_win",
        "fast_calib": "no_fast_calib",
        "run_selfrm": "no_selfrm",
        "run_tlm_analysis": "no_tlm_analysis",
        "dmmask_cobs_slave": "no_dmmask_cobs_slave",
        "modalopt_apply_pfmix": "no_modalopt_pfmix",
    }
    alias_map = {
        "cmodes_enable": "cmodes",
        "run_modalwhite": "modalwhite",
        "selfrm_onsky_iter": "selfrm_iter",
        "selfrm_onsky_zsize": "selfrm_zsize",
        "selfrm_onsky_nbsettle": "selfrm_nbsettle",
    }
    for k, v in raw_opts.items():
        if v is None:
            continue
        if k in neg_map:
            if str(v).lower() in ("0", "false"):
                out[neg_map[k]] = True
            continue
        k = alias_map.get(k, k)
        spec = OPTION_INDEX.get(k)
        if spec is None:
            continue
        otype = spec["type"]
        if otype == "bool":
            if str(v).lower() in ("1", "true", "on", "yes"):
                out[k] = True
        elif otype == "int":
            try:
                out[k] = int(float(v))
            except (TypeError, ValueError):
                pass
        elif otype == "float":
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                pass
        else:
            sv = str(v).strip()
            if sv:
                choices = spec.get("choices")
                if choices is None or sv in choices:
                    out[k] = sv

    if not out:
        if is_default_simulation_meta(meta):
            out = {"preset": "DEFAULT", "phys_time": 30.0, "pf_warmup_sec": 30.0}
        elif is_stage1_simulation_meta(meta):
            out = {"preset": "STAGE1", "phys_time": 30.0, "pf_warmup_sec": 30.0}
        else:
            out = {"phys_time": 10.0}
    elif "phys_time" not in out and "preset" not in out:
        out["phys_time"] = 10.0
    return out


def _build_presets(public_dir: Path, hierarchy: dict[str, object]) -> list[dict[str, Any]]:
    presets: list[dict[str, Any]] = [
        {
            "id": "DEFAULT",
            "title": (
                "DEFAULT — 2-Stage Cal-FFT-GN R_null + dm-fourier + ModalOpt + CMODES "
                "+ IP-S Cone FPM (m=8, 1x wind, 30 s)"
            ),
            "badge": "DEFAULT",
            "params": {"preset": "DEFAULT", "phys_time": 30.0, "pf_warmup_sec": 30.0},
        },
        {
            "id": "DEFAULT-BRIGHT",
            "title": (
                "DEFAULT-BRIGHT — Bright Star m=6 Cal-FFT-GN R_null + dm-fourier + "
                "ModalOpt + CMODES (1x wind, 30 s)"
            ),
            "badge": "DEFAULT",
            "params": {"preset": "DEFAULT-BRIGHT", "phys_time": 30.0, "pf_warmup_sec": 30.0},
        },
        {
            "id": "DEFAULT-SLOW",
            "title": (
                "DEFAULT-SLOW — Slow Disturbance 0.05x Cal-FFT-GN R_null + dm-fourier + "
                "ModalOpt + CMODES (m=8, 30 s)"
            ),
            "badge": "DEFAULT",
            "params": {"preset": "DEFAULT-SLOW", "phys_time": 30.0, "pf_warmup_sec": 30.0},
        },
        {
            "id": "DEFAULT-BRIGHT-SLOW",
            "title": (
                "DEFAULT-BRIGHT-SLOW — Bright m=6 + Slow 0.05x Cal-FFT-GN R_null + "
                "dm-fourier + ModalOpt + CMODES (30 s)"
            ),
            "badge": "DEFAULT",
            "params": {"preset": "DEFAULT-BRIGHT-SLOW", "phys_time": 30.0, "pf_warmup_sec": 30.0},
        },
        {
            "id": "DEFAULT-FAINT",
            "title": (
                "DEFAULT-FAINT — Faint Star m=10.5 250 Hz Both Stages + MR-DM1 + "
                "Cal-FFT-GN R_null + dm-fourier + ModalOpt + CMODES (30 s)"
            ),
            "badge": "DEFAULT",
            "params": {"preset": "DEFAULT-FAINT", "phys_time": 30.0, "pf_warmup_sec": 30.0},
        },
        {
            "id": "DEFAULT-MVM",
            "title": (
                "DEFAULT-MVM — Linear SVD wfs-orth MVM 2-Stage Baseline "
                "(m=8, 1x wind, 30 s)"
            ),
            "badge": "MVM",
            "params": {"preset": "DEFAULT-MVM", "phys_time": 30.0, "pf_warmup_sec": 30.0},
        },
        {
            "id": "STAGE1",
            "title": "STAGE 1 — Stage-1 AO3k Only (30 s + 30 s warmup, 3-Regime, EOF/MEM+REG, OG/POKE)",
            "badge": "STAGE 1",
            "params": {"preset": "STAGE1", "phys_time": 30.0, "pf_warmup_sec": 30.0},
        },
        {
            "id": "QUICK_10S",
            "title": "QUICK 10 s — Fast 2-Stage DEFAULT Check (10 s + 10 s warmup)",
            "badge": "QUICK",
            "params": {"preset": "DEFAULT", "phys_time": 10.0, "pf_warmup_sec": 10.0},
        },
    ]
    for rm in hierarchy.get("run_metas") or []:
        if not isinstance(rm, dict) or not rm.get("slug"):
            continue
        slug = str(rm["slug"])
        sdir = public_dir / slug
        params = _extract_safe_preset_params(sdir, rm)
        badge = (
            "DEFAULT"
            if is_default_simulation_meta(rm)
            else ("STAGE 1" if is_stage1_simulation_meta(rm) else "CATALOG")
        )
        presets.append(
            {
                "id": slug,
                "title": f"{slug} — {str(rm.get('title') or slug)[:64]}",
                "badge": badge,
                "params": params,
            }
        )
    return presets


def _render_field_control(spec: dict[str, Any], *, prefix: str = "run-opt-") -> str:
    key = str(spec["key"])
    flag = str(spec["flag"])
    otype = str(spec["type"])
    lbl = str(spec["label"])
    desc = str(spec["description"])
    dflt = str(spec.get("default") or "")
    anc = str(spec["anchor"])
    cid = f"{prefix}{key}"
    lbl_html = (
        f'<label for="{html.escape(cid, quote=True)}" '
        f'title="{html.escape(desc, quote=True)}">'
        f'<a class="opt-ref-link" href="../reference/index.html#{html.escape(anc, quote=True)}" '
        f'target="_blank" rel="noopener">{html.escape(lbl, quote=False)}</a> '
        f'<code class="run-flag-tag">{html.escape(flag, quote=False)}</code></label>'
    )
    if otype == "bool":
        return (
            '<div class="field-box run-field-box">'
            f"{lbl_html}"
            '<div class="field-check-row">'
            f'<input id="{html.escape(cid, quote=True)}" data-opt-key="{html.escape(key, quote=True)}" '
            'type="checkbox">'
            f'<span class="muted">Enable <code>{html.escape(flag, quote=False)}</code></span>'
            "</div></div>"
        )
    if otype == "choice":
        choices = spec.get("choices") or []
        opts_html = ['<option value="">(default)</option>']
        for ch in choices:
            ch_s = str(ch)
            opts_html.append(
                f'<option value="{html.escape(ch_s, quote=True)}">'
                f"{html.escape(ch_s, quote=False)}</option>"
            )
        return (
            '<div class="field-box run-field-box">'
            f"{lbl_html}"
            f'<select id="{html.escape(cid, quote=True)}" '
            f'data-opt-key="{html.escape(key, quote=True)}">'
            f'{"".join(opts_html)}</select></div>'
        )
    ph = html.escape(dflt or str(spec.get("arg") or ""), quote=True)
    extra = ""
    if otype in ("int", "float"):
        itype = "number"
        step = "1" if otype == "int" else "any"
        extra = f' step="{step}"'
        if spec.get("min") is not None:
            extra += f' min="{spec["min"]}"'
        if spec.get("max") is not None:
            extra += f' max="{spec["max"]}"'
    else:
        itype = "text"
    return (
        '<div class="field-box run-field-box">'
        f"{lbl_html}"
        f'<input id="{html.escape(cid, quote=True)}" '
        f'data-opt-key="{html.escape(key, quote=True)}" '
        f'type="{itype}"{extra} placeholder="{ph}"></div>'
    )


def build_sim_runner_html(
    hierarchy: dict[str, object],
    public_dir: Path,
    *,
    firebase_web_config: dict[str, str] | None = None,
) -> str:
    """Render the interactive collaborator simulation runner & queue page (/run/index.html)."""
    schema = export_runner_schema_for_ui()
    by_key = {str(o["key"]): o for o in schema["options"]}
    presets = _build_presets(public_dir, hierarchy)
    fb_cfg = firebase_web_config if firebase_web_config is not None else load_firebase_web_config()
    rtdb_base = LIVE_STATUS_RTDB_URL.rsplit("/", 1)[0]
    if fb_cfg and not fb_cfg.get("databaseURL"):
        fb_cfg = dict(fb_cfg)
        fb_cfg["databaseURL"] = rtdb_base

    core_set: set[str] = set()
    core_sections: list[str] = []
    for grp_title, keys in _CORE_KEYS:
        fields: list[str] = []
        for k in keys:
            spec = by_key.get(k)
            if spec is None:
                continue
            core_set.add(k)
            fields.append(_render_field_control(spec))
        core_sections.append(
            '<div class="run-param-group">'
            f'<div class="run-param-group-hdr">{html.escape(grp_title, quote=False)}</div>'
            f'<div class="customizer-grid">{"".join(fields)}</div></div>'
        )

    adv_groups: dict[str, list[dict[str, Any]]] = {}
    for spec in schema["options"]:
        k = str(spec["key"])
        if k in core_set:
            continue
        adv_groups.setdefault(str(spec["group"]), []).append(spec)

    adv_blocks: list[str] = []
    adv_total = 0
    for grp_name, specs in adv_groups.items():
        adv_total += len(specs)
        cards = "".join(_render_field_control(sp) for sp in specs)
        adv_blocks.append(
            f'<div class="adv-customizer-group" data-adv-group="{html.escape(grp_name, quote=True)}">'
            f'<div class="adv-customizer-group-hdr">{html.escape(grp_name, quote=False)} '
            f"({len(specs)})</div>"
            f'<div class="customizer-grid">{cards}</div></div>'
        )

    preset_opts = "".join(
        f'<option value="{html.escape(str(p["id"]), quote=True)}">'
        f'{html.escape(str(p["title"]), quote=False)}</option>'
        for p in presets
    )

    body_html = f"""<div id="sim-runner-root">
  <div class="run-top-bar">
    <div class="run-worker-cluster">
      <span class="live-state-badge state-connecting" id="run-worker-badge">
        <span class="live-dot"></span><span id="run-worker-state">CONNECTING</span>
      </span>
      <span class="muted" id="run-worker-note">Connecting to scexaoda queue worker&hellip;</span>
      <span class="param-pill" id="run-queue-depth-pill">Queue: &mdash;</span>
      <span class="param-pill" title="Completed reports deploy to auto-expiring preview channels">
        14-day preview reports
      </span>
    </div>
    <div class="run-auth-cluster" id="run-auth-cluster">
      <div id="run-signed-out-btns" class="run-auth-btns">
        <button type="button" class="btn-sm run-btn-auth" id="btn-signin-google">
          Sign in with Google
        </button>
        <button type="button" class="btn-sm run-btn-auth" id="btn-signin-github">
          Sign in with GitHub
        </button>
      </div>
      <div id="run-signed-in-bar" class="run-user-bar hidden">
        <span class="run-user-id" id="run-user-identity"></span>
        <span class="metric-pill metric-pill-accent" id="run-user-tier">PENDING</span>
        <span class="param-pill" id="run-user-quota">Quota: &mdash;</span>
        <button type="button" class="btn-sm" id="btn-signout">Sign Out</button>
      </div>
    </div>
  </div>

  <header class="run-hero">
    <h1>Configure &amp; Run AO3k + SCExAO Simulation on <code>scexaoda</code></h1>
    <p class="run-hero-sub">Submit full 30 s publication-grade two-stage AO simulations directly
    to <code>scexaoda</code> (RTX PRO 6000 Blackwell). Jobs queue automatically, yield to active
    local runs, stream real-time telemetry to <a href="../live/index.html">Live Monitor</a>, and
    deploy standalone interactive multi-page reports to <strong>14-day auto-expiring</strong>
    Firebase preview links.</p>
  </header>

  <section id="run-gate-card" class="explorer-panel run-gate-card">
    <div id="run-gate-content"></div>
  </section>

  <section class="explorer-panel run-config-card" id="run-config-section">
    <div class="run-section-hdr">
      <div>
        <h2>1. Simulation Configuration</h2>
        <p class="muted">Start from <code>DEFAULT</code>, <code>DEFAULT-BRIGHT</code>,
        <code>DEFAULT-SLOW</code>, <code>DEFAULT-FAINT</code>, <code>DEFAULT-MVM</code>,
        <code>STAGE1</code>, or any published catalog run. All parameters are validated
        server-side against <a href="../reference/index.html">Options Reference</a>;
        filesystem flags are locked.</p>
      </div>
      <div class="run-preset-controls">
        <label for="run-preset-select" class="muted">Load Preset:</label>
        <select id="run-preset-select">{preset_opts}</select>
        <button type="button" class="btn-sm" id="btn-load-preset">Apply</button>
        <button type="button" class="btn-sm" id="btn-clear-form">Reset</button>
      </div>
    </div>

    <div class="run-scenario-grid" id="run-scenario-grid" aria-label="Quick scenario presets">
      <button type="button" class="run-scenario-card active" data-scenario="default">
        <strong>&#9733; DEFAULT 2-Stage (m=8)</strong>
        <span>Cal-FFT-GN R_null &middot; dm-fourier &middot; ModalOpt &middot; CMODES &middot; IP-S cone FPM</span>
      </button>
      <button type="button" class="run-scenario-card" data-scenario="default_bright">
        <strong>&#9733; DEFAULT-BRIGHT (m=6)</strong>
        <span>Bright m=6 &middot; 1x wind &middot; Cal-FFT-GN R_null + dm-fourier + ModalOpt + CMODES</span>
      </button>
      <button type="button" class="run-scenario-card" data-scenario="default_slow">
        <strong>&#9733; DEFAULT-SLOW (0.05x)</strong>
        <span>m=8 &middot; 20x slower disturbances &middot; quasi-static high-contrast benchmark</span>
      </button>
      <button type="button" class="run-scenario-card" data-scenario="default_bright_slow">
        <strong>&#9733; DEFAULT-BRIGHT-SLOW</strong>
        <span>m=6 &middot; 0.05x wind &middot; photon-rich quasi-static floor benchmark</span>
      </button>
      <button type="button" class="run-scenario-card" data-scenario="default_faint">
        <strong>&#9733; DEFAULT-FAINT (m=10.5)</strong>
        <span>m=10.5 &middot; 250 Hz both stages &middot; MR-DM1 + Cal-FFT-GN R_null</span>
      </button>
      <button type="button" class="run-scenario-card" data-scenario="default_mvm">
        <strong>Linear MVM (DEFAULT-MVM)</strong>
        <span>m=8 &middot; 1x wind &middot; linear SVD wfs-orth MVM + Block-EOF baseline</span>
      </button>
      <button type="button" class="run-scenario-card" data-scenario="stage1">
        <strong>&#9733; STAGE 1 Only</strong>
        <span>AO3k 1 kHz J-PyWFS isolated (Stg2/3 open)</span>
      </button>
      <button type="button" class="run-scenario-card" data-scenario="faint">
        <strong>Faint Guide Star (m=12)</strong>
        <span>Photon-starved WFS sensitivity stress test</span>
      </button>
      <button type="button" class="run-scenario-card" data-scenario="harsh_adc">
        <strong>Harsh Seeing + 60&deg; ADC</strong>
        <span>1.30" seeing &middot; 60&deg; zenith dispersion &amp; ADC</span>
      </button>
      <button type="button" class="run-scenario-card" data-scenario="clean_atm">
        <strong>Clean Atmosphere</strong>
        <span>Dynamic wind gusts, vib &amp; petaling OFF</span>
      </button>
    </div>

    <div class="run-meta-grid">
      <div class="field-box">
        <label for="run-job-label">Run Label <span class="muted">(required, max 80 chars)</span></label>
        <input id="run-job-label" type="text" maxlength="80"
          placeholder="e.g. Seeing 1.0 arcsec + ADC retracted + Block-EOF">
      </div>
      <div class="field-box">
        <label for="run-job-notes">Notes <span class="muted">(optional, max 280 chars)</span></label>
        <input id="run-job-notes" type="text" maxlength="280"
          placeholder="Purpose, study link, or comparison notes">
      </div>
      <div class="field-box">
        <label for="run-force-fresh">Deduplication Cache</label>
        <div class="field-check-row">
          <input id="run-force-fresh" type="checkbox">
          <span class="muted">Force fresh run (bypass identical-config cache)</span>
        </div>
      </div>
    </div>

    {"".join(core_sections)}

    <details class="adv-customizer" id="run-adv-details">
      <summary>Advanced Publication Options ({adv_total} validated flags from
        <code>run-ao3k-scexao.sh</code>)</summary>
      <div class="run-adv-toolbar">
        <input type="search" id="run-adv-search" class="search-input"
          placeholder="Filter advanced flags by name, group, or description...">
        <span class="muted" id="run-adv-count">{adv_total} flags</span>
      </div>
      {"".join(adv_blocks)}
    </details>

    <div class="run-physics-strip" id="run-physics-strip" aria-live="polite">
      <div class="run-phys-item"><span>r<sub>0</sub> (0.50 / 1.65 &mu;m)</span><strong id="rp-r0">&mdash;</strong></div>
      <div class="run-phys-item"><span>Coherence &tau;<sub>0</sub> / f<sub>G</sub></span><strong id="rp-tau0">&mdash;</strong></div>
      <div class="run-phys-item"><span>Zenith Airmass &amp; Disp.</span><strong id="rp-zen">&mdash;</strong></div>
      <div class="run-phys-item"><span>Est. scexaoda Wall Time</span><strong id="rp-eta">&mdash;</strong></div>
    </div>

    <div class="run-submit-footer">
      <div class="run-cmd-preview-wrap">
        <div class="run-cmd-hdr">
          <span><strong>Validated CLI Preview</strong>
            <span class="muted" id="run-eta-estimate"></span></span>
          <button type="button" class="btn-sm" id="btn-copy-cli">Copy CLI</button>
        </div>
        <pre><code id="run-cli-preview">./scripts/run-ao3k-scexao.sh --preset DEFAULT --phys-time 30</code></pre>
      </div>
      <div class="run-submit-actions">
        <div id="run-submit-msg" class="run-feedback muted" aria-live="polite"></div>
        <button type="button" class="run-btn-submit" id="btn-submit-job" disabled>
          Submit Simulation to scexaoda
        </button>
      </div>
    </div>
  </section>

  <section id="run-queue-section" class="run-jobs-section hidden">
    <div class="run-section-hdr">
      <div>
        <h2>2. Active Queue &amp; Running Jobs</h2>
        <p class="muted">Real-time queue on <code>scexaoda</code>. Queued jobs cancelled before
        execution automatically refund your daily quota.</p>
      </div>
      <a class="btn-sm" href="../live/index.html">Open Live Telemetry Monitor &rarr;</a>
    </div>
    <div id="run-active-list" class="run-active-list">
      <div class="live-empty-note">No active or queued simulations.</div>
    </div>

    <div class="run-section-hdr" style="margin-top:1.75rem;">
      <div>
        <h2>3. Completed &amp; Recent Collaborator Runs</h2>
        <p class="muted">Completed reports stay online for 30 days on auto-expiring preview
        channels and can be promoted to the main site by an admin.</p>
      </div>
      <div class="toolbar" style="margin:0;">
        <button type="button" class="chip-btn active" data-jobs-filter="all">All Runs</button>
        <button type="button" class="chip-btn" data-jobs-filter="mine">My Runs</button>
      </div>
    </div>
    <div class="table-wrap">
      <table id="run-history-table">
        <thead>
          <tr>
            <th>Run Label &amp; ID</th>
            <th>Submitted By</th>
            <th>Status</th>
            <th style="text-align:right;">H-Band SR</th>
            <th style="text-align:right;">Vis SR</th>
            <th style="text-align:right;">Final WFE</th>
            <th style="text-align:right;">Wall Time</th>
            <th>Report &amp; Expiry</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody id="run-history-tbody">
          <tr><td colspan="9" class="muted">Sign in as an approved collaborator to view runs.</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <details class="explorer-panel" style="margin-top:1.5rem;">
    <summary><strong>Operator &amp; Collaborator Guide (Approval, Quotas &amp; Worker CLI)</strong></summary>
    <p style="margin-top:0.65rem;">Access is gated to approved group members and collaborators
    using Google or GitHub sign-in via Firebase Authentication. Daily quotas and concurrency limits
    are enforced server-side:</p>
    <ul>
      <li><strong>Collaborator tier:</strong> 1 active/queued job, 5 runs/day, up to 30 s physical time.</li>
      <li><strong>Group tier:</strong> 2 queued jobs, 15 runs/day, up to 45 s physical time.</li>
      <li><strong>Admin tier:</strong> Priority queue, unlimited runs, up to 60 s physical time.</li>
      <li><strong>Cache hits:</strong> Re-submitting an identical parameter set on the same code
        revision returns the cached 14-day report instantly at 0 GPU cost and 0 quota usage.</li>
    </ul>
<pre><code># On scexaoda — manage collaborator approvals, pauses, and promoted reports:
./scripts/sim-queue-admin.py requests
./scripts/sim-queue-admin.py approve alice@naoj.org --tier collaborator
./scripts/sim-queue-admin.py users
./scripts/sim-queue-admin.py pause --reason "Running local study sweep"
./scripts/sim-queue-admin.py resume
./scripts/sim-queue-admin.py promote &lt;job_id&gt; --slug ao3k_custom_study --publish
./scripts/install-sim-worker-service.sh --status</code></pre>
  </details>

  <script id="runner-firebase-config" type="application/json">{safe_json_embed(fb_cfg or {})}</script>
  <script id="runner-schema-data" type="application/json">{safe_json_embed(schema)}</script>
  <script id="runner-presets-data" type="application/json">{safe_json_embed(presets)}</script>
</div>"""

    sdk_base = f"https://www.gstatic.com/firebasejs/{FIREBASE_SDK_VERSION}"
    external_scripts = (
        f"{sdk_base}/firebase-app-compat.js",
        f"{sdk_base}/firebase-auth-compat.js",
        f"{sdk_base}/firebase-database-compat.js",
    )

    return render_page_shell(
        title="Run Simulation · cacao-work AO Knowledge Repository",
        rel_root="..",
        hierarchy=hierarchy,
        body_html=body_html,
        active_nav="run",
        page_kind="runner",
        breadcrumbs=[("Home", "../index.html"), ("Run Simulation", None)],
        show_sidebar=False,
        external_scripts=external_scripts,
        page_scripts=("sim_runner.js",),
        footer_right="Interactive AO3k+SCExAO Runner · scexaoda Queue + 14d Preview Channels",
    )
