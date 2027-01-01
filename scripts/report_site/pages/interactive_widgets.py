#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reusable interactive HTML widgets: AO3k+SCExAO Optical Bench SVG,
Drag-to-Wipe Optical Comparator, and Guide Physics Playgrounds."""

from __future__ import annotations

import html

from .fragments import safe_json_embed


def render_optical_bench_widget(
    *,
    rel_root: str = ".",
    sim_meta: dict[str, object] | None = None,
    section_id: str = "interactive-optical-bench",
    heading: str = "Interactive Subaru AO3k + SCExAO Optical Bench & Control Loop",
    lead: str = "Click any optical or control subsystem below to inspect real telemetry and jump directly to its guide, algorithm spec, or live viewer.",
) -> str:
    """Render clickable 6-node Subaru AO3k + SCExAO optical train SVG + inspector drawer."""
    base = rel_root.rstrip("/") or "."
    cmp = sim_meta.get("comparison") if isinstance(sim_meta, dict) and isinstance(sim_meta.get("comparison"), dict) else {}
    slug = str(sim_meta.get("slug") or "") if isinstance(sim_meta, dict) else ""

    s1_wfe = f'{float(cmp["stg1_wfe_nm"]):.1f} nm' if cmp.get("stg1_wfe_nm") is not None else "115.4 nm"
    fin_wfe = f'{float(cmp["wfe_nm"]):.1f} nm' if cmp.get("wfe_nm") is not None else "118.6 nm"
    vis_sr = f'{float(cmp["vis_sr_pct"]):.2f}%' if cmp.get("vis_sr_pct") is not None else "54.56%"
    nir_sr = f'{float(cmp["nir_sr_pct"]):.2f}%' if cmp.get("nir_sr_pct") is not None else "86.85%"
    con_val = (
        f'{float(cmp["planet_contrast_3_10ld"]):.2e}'
        if cmp.get("planet_contrast_3_10ld") is not None
        else "1.72e-4"
    )
    sim_base = f"{base}/{html.escape(slug, quote=True)}" if slug else f"{base}/simulations"
    has_pyrwfs = bool(isinstance(sim_meta, dict) and sim_meta.get("has_pyrwfs_report"))
    has_eof = bool(isinstance(sim_meta, dict) and sim_meta.get("has_eof_report"))
    opt_href = f"{sim_base}/optical.html" if slug else f"{base}/simulations/index.html"
    pywfs_href = f"{sim_base}/pyrwfs.html" if (slug and has_pyrwfs) else opt_href
    eof_href = f"{sim_base}/eof.html" if (slug and has_eof) else opt_href
    cfg_href = f"{sim_base}/config.html" if slug else f"{base}/simulations/index.html"

    nodes_payload = {
        "atm": {
            "color": "#2dd4bf",
            "title": "7-Layer Maunakea Atmosphere + AO188 ADC",
            "desc": (
                "Polychromatic 5-λ Rytov propagation with non-stationary wind meandering, "
                "gust bursts, 45 nm telescope bench vibrations, and Subaru V-spider thermal petaling (LWE)."
            ),
            "metrics": [
                ["Turbulence", "7 Layers Cn²"],
                ["Bench Vib", "45 nm RMS"],
                ["Dispersion", "AO188 ADC"],
                ["Petaling", "Subaru V-Spider"],
            ],
            "links": [
                ["Turbulence Model + Calc →", f"{base}/turbulence/index.html"],
                ["Atmosphere Domain Hub →", f"{base}/topics/atmosphere-optics/index.html"],
                ["Bench Config →", cfg_href],
            ],
        },
        "dm1": {
            "color": "#f59e0b",
            "title": "Stage 1: ALPAO 64×64 Magnetic DM + Mechanical Pre-Shaper",
            "desc": (
                "Kirchhoff-Love magnetic facesheet simulated at 20 kHz with multirate anti-vibration "
                "feedforward pre-shaper (dmpreshaper) suppressing structural ringing modes."
            ),
            "metrics": [
                ["Actuators", "64 × 64"],
                ["Physics Sim", "20 kHz Plate"],
                ["Pre-Shaper", "dmpreshaper"],
                ["Petal Channel", "dm01disp06"],
            ],
            "links": [
                ["Hardware & DM Hub →", f"{base}/topics/hardware-dynamics/index.html"],
                ["Algorithms Catalog →", f"{base}/algorithms/index.html"],
                ["Bench Config →", cfg_href],
            ],
        },
        "wfs1": {
            "color": "#38bdf8",
            "title": "Stage 1: J-Band Pyramid WFS + Cal-FFT-GN Reconstructor",
            "desc": (
                "Unmodulated diffractive 2D-FFT Gauss-Newton reconstructor with null-space R_null "
                "conditioning (lam_null=0.55), Cold TURBO solver, and Richardson-debiased halo tracking."
            ),
            "metrics": [
                ["Post-AO3k WFE", s1_wfe],
                ["Loop Rate", "1.0 kHz"],
                ["Reg Mode", "R_null (0.55)"],
                ["RT Engine", "AVX-512 C11"],
            ],
            "links": [
                ["Cal-FFT-GN Guide + Lab →", f"{base}/cal-fft-gn/index.html"],
                ["Open PyWFS Telemetry →", pywfs_href],
                ["Algorithms Catalog →", f"{base}/algorithms/index.html"],
            ],
        },
        "dm2": {
            "color": "#38bdf8",
            "title": "Stage 2: SCExAO 50×50 MEMS DM (Track-B dm-fourier)",
            "desc": (
                "High-speed 2 kHz MEMS deformable mirror driven in Fourier modal basis for "
                "sharp dark-hole spatial-frequency control across 3–10 λ/D."
            ),
            "metrics": [
                ["Actuators", "50 × 50 MEMS"],
                ["Modal Basis", "dm-fourier"],
                ["Loop Rate", "2.0 kHz"],
                ["Post-SCExAO", fin_wfe],
            ],
            "links": [
                ["Calibration & SysID Hub →", f"{base}/topics/calibration-sysid/index.html"],
                ["Optical & selfRM View →", opt_href],
                ["Bench Config →", cfg_href],
            ],
        },
        "wfs2": {
            "color": "#38bdf8",
            "title": "Stage 2: Visible PyWFS + Block-EOF + ModalOpt + CMODES",
            "desc": (
                "2 kHz visible-band PyWFS feeding parallel Block-EOF(B=32, P=24) spatiotemporal "
                "prediction, coordinated online modal gain optimization, and vibration notch control."
            ),
            "metrics": [
                ["Vis Strehl", vis_sr],
                ["Predictor", "Block-EOF"],
                ["RT Inference", "24–114 µs"],
                ["Safety", "Stein + fgate"],
            ],
            "links": [
                ["Predictive Control + Bode Lab →", f"{base}/predictive-control/index.html"],
                ["3D EOF Predictor View →", eof_href],
                ["Optical Performance →", opt_href],
            ],
        },
        "coro": {
            "color": "#c084fc",
            "title": "Stage 3: H-Band IP-S Cone Coronagraph + 500 Hz LLOWFS",
            "desc": (
                "170 µm cone-on-pedestal focal plane mask with 20 mm reflective Lyot stop "
                "directing rejected starlight to a 500 Hz Lyot Low-Order WFS for ZPO stabilization."
            ),
            "metrics": [
                ["H-Band Strehl", nir_sr],
                ["Coro 3–10 λ/D", con_val],
                ["FPM Mask", "170 µm IP-S"],
                ["LLOWFS Rate", "500 Hz"],
            ],
            "links": [
                ["Coronagraphy & LLOWFS Hub →", f"{base}/topics/coronagraphy-lowfs/index.html"],
                ["Optical & Coronagraph View →", opt_href],
                ["Interactive Lab →", f"{base}/lab/index.html"],
            ],
        },
    }

    init_node = nodes_payload["wfs1"]
    init_metrics_html = "".join(
        f'<div class="bench-mini-stat"><span>{html.escape(k, quote=False)}</span>'
        f"<strong>{html.escape(v, quote=False)}</strong></div>"
        for k, v in init_node["metrics"]  # type: ignore[union-attr]
    )
    init_links_html = "".join(
        f'<a class="btn-sm" href="{html.escape(href, quote=True)}">{html.escape(lbl, quote=False)}</a>'
        for lbl, href in init_node["links"]  # type: ignore[union-attr]
    )
    data_json = safe_json_embed(nodes_payload)

    return (
        f'<section class="optical-bench-card" id="{html.escape(section_id, quote=True)}" '
        'data-optical-bench="1" aria-label="Interactive Subaru AO3k and SCExAO optical bench">\n'
        '  <div class="wipe-toolbar">\n'
        f'    <div><h2 style="margin:0;border:none;padding:0;">{html.escape(heading, quote=False)}</h2>'
        f'<p class="muted" style="margin:0.2rem 0 0;">{html.escape(lead, quote=False)}</p></div>\n'
        '    <span class="metric-pill metric-pill-accent">Click any node to inspect</span>\n'
        "  </div>\n"
        '  <div class="bench-svg-stage">\n'
        '    <svg viewBox="0 0 1120 218" width="100%" height="205" role="img" '
        'aria-label="Interactive 6-node Subaru AO3k SCExAO optical train and 3-stage control loop">\n'
        "      <defs>\n"
        '        <marker id="ob-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L10 5L0 9z" fill="#f59e0b"/></marker>\n'
        '        <marker id="ob-arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L10 5L0 9z" fill="#38bdf8"/></marker>\n'
        '        <marker id="ob-arr-violet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L10 5L0 9z" fill="#c084fc"/></marker>\n'
        "      </defs>\n"
        '      <path d="M 162 88 L 202 88" stroke="#f59e0b" stroke-width="2.4" marker-end="url(#ob-arr-amber)"/>\n'
        '      <path d="M 352 88 L 392 88" stroke="#f59e0b" stroke-width="2.4" marker-end="url(#ob-arr-amber)"/>\n'
        '      <path d="M 548 88 L 588 88" stroke="#38bdf8" stroke-width="2.4" marker-end="url(#ob-arr-cyan)"/>\n'
        '      <path d="M 738 88 L 778 88" stroke="#38bdf8" stroke-width="2.4" marker-end="url(#ob-arr-cyan)"/>\n'
        '      <path d="M 934 88 L 964 88" stroke="#c084fc" stroke-width="2.4" marker-end="url(#ob-arr-violet)"/>\n'
        '      <path d="M 470 132 C 470 184, 280 184, 280 136" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5 4" marker-end="url(#ob-arr-amber)"/>\n'
        '      <text x="375" y="196" fill="#f59e0b" font-size="11" font-family="JetBrains Mono, monospace" text-anchor="middle">1 kHz PSOL + Block-EOF + Petal-1</text>\n'
        '      <path d="M 856 132 C 856 184, 664 184, 664 136" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="5 4" marker-end="url(#ob-arr-cyan)"/>\n'
        '      <text x="760" y="196" fill="#38bdf8" font-size="11" font-family="JetBrains Mono, monospace" text-anchor="middle">2 kHz Block-EOF + ModalOpt + CMODES</text>\n'
        '      <path d="M 1038 44 C 1038 14, 856 14, 856 42" fill="none" stroke="#c084fc" stroke-width="1.5" stroke-dasharray="4 4" marker-end="url(#ob-arr-violet)"/>\n'
        '      <text x="948" y="18" fill="#c084fc" font-size="10.5" font-family="JetBrains Mono, monospace" text-anchor="middle">500 Hz ZPO / zpo_m-2</text>\n'
        '      <g class="bench-node" tabindex="0" role="button" data-bench-node="atm" transform="translate(14,46)">\n'
        '        <rect width="146" height="84" rx="11" fill="#0d1d29" stroke="#2dd4bf" stroke-width="1.5"/>\n'
        '        <text x="12" y="23" fill="#2dd4bf" font-size="9.5" font-family="JetBrains Mono, monospace" font-weight="700">INPUT &middot; 5-&lambda; RYTOV</text>\n'
        '        <text x="12" y="45" fill="#eef3fb" font-size="13.5" font-weight="700">Maunakea Atm</text>\n'
        '        <text x="12" y="64" fill="#94a3b8" font-size="11">7 Layers + AO188 ADC</text>\n'
        "      </g>\n"
        '      <g class="bench-node" tabindex="0" role="button" data-bench-node="dm1" transform="translate(206,46)">\n'
        '        <rect width="146" height="84" rx="11" fill="#1a1714" stroke="#f59e0b" stroke-width="1.5"/>\n'
        '        <text x="12" y="23" fill="#f59e0b" font-size="9.5" font-family="JetBrains Mono, monospace" font-weight="700">STAGE 1 &middot; ACTUATOR</text>\n'
        '        <text x="12" y="45" fill="#eef3fb" font-size="13.5" font-weight="700">DM1 ALPAO 64&times;64</text>\n'
        '        <text x="12" y="64" fill="#94a3b8" font-size="11">+ 20 kHz Pre-Shaper</text>\n'
        "      </g>\n"
        '      <g class="bench-node active" tabindex="0" role="button" data-bench-node="wfs1" transform="translate(396,46)">\n'
        '        <rect width="152" height="84" rx="11" fill="#12233c" stroke="#38bdf8" stroke-width="2.2"/>\n'
        '        <text x="12" y="23" fill="#f59e0b" font-size="9.5" font-family="JetBrains Mono, monospace" font-weight="700">STAGE 1 &middot; 1 kHz J-BAND</text>\n'
        '        <text x="12" y="45" fill="#eef3fb" font-size="13.5" font-weight="700">J-PyWFS + Cal-FFT</text>\n'
        f'        <text x="12" y="64" fill="#94a3b8" font-size="11">R_null &lambda;=0.55 &middot; {html.escape(s1_wfe, quote=False)}</text>\n'
        "      </g>\n"
        '      <g class="bench-node" tabindex="0" role="button" data-bench-node="dm2" transform="translate(592,46)">\n'
        '        <rect width="146" height="84" rx="11" fill="#0f1e33" stroke="#38bdf8" stroke-width="1.5"/>\n'
        '        <text x="12" y="23" fill="#38bdf8" font-size="9.5" font-family="JetBrains Mono, monospace" font-weight="700">STAGE 2 &middot; ACTUATOR</text>\n'
        '        <text x="12" y="45" fill="#eef3fb" font-size="13.5" font-weight="700">DM2 MEMS 50&times;50</text>\n'
        '        <text x="12" y="64" fill="#94a3b8" font-size="11">Track-B dm-fourier</text>\n'
        "      </g>\n"
        '      <g class="bench-node" tabindex="0" role="button" data-bench-node="wfs2" transform="translate(782,46)">\n'
        '        <rect width="152" height="84" rx="11" fill="#0f1e33" stroke="#38bdf8" stroke-width="1.5"/>\n'
        '        <text x="12" y="23" fill="#38bdf8" font-size="9.5" font-family="JetBrains Mono, monospace" font-weight="700">STAGE 2 &middot; 2 kHz VIS</text>\n'
        '        <text x="12" y="45" fill="#eef3fb" font-size="13.5" font-weight="700">Vis-PyWFS + EOF</text>\n'
        f'        <text x="12" y="64" fill="#94a3b8" font-size="11">Block-EOF &middot; {html.escape(vis_sr, quote=False)}</text>\n'
        "      </g>\n"
        '      <g class="bench-node" tabindex="0" role="button" data-bench-node="coro" transform="translate(968,46)">\n'
        '        <rect width="140" height="84" rx="11" fill="#1b122d" stroke="#c084fc" stroke-width="1.5"/>\n'
        '        <text x="12" y="23" fill="#c084fc" font-size="9.5" font-family="JetBrains Mono, monospace" font-weight="700">STAGE 3 &middot; H-BAND</text>\n'
        '        <text x="12" y="45" fill="#eef3fb" font-size="13.5" font-weight="700">IP-S Cone FPM</text>\n'
        f'        <text x="12" y="64" fill="#94a3b8" font-size="11">170 &mu;m &middot; {html.escape(con_val, quote=False)}</text>\n'
        "      </g>\n"
        "    </svg>\n"
        "  </div>\n"
        '  <div class="bench-inspector" data-bench-inspector="1">\n'
        "    <div>\n"
        f'      <h3 data-bench-title="1">{html.escape(str(init_node["title"]), quote=False)}</h3>\n'
        f'      <p data-bench-desc="1">{html.escape(str(init_node["desc"]), quote=False)}</p>\n'
        "    </div>\n"
        f'    <div class="bench-mini-grid" data-bench-metrics="1">{init_metrics_html}</div>\n'
        f'    <div class="bench-inspector-links" data-bench-links="1">{init_links_html}</div>\n'
        "  </div>\n"
        f'  <script type="application/json" data-bench-data="1">{data_json}</script>\n'
        "</section>"
    )


def render_wipe_comparator_widget(
    wipe_cfg: dict[str, object] | list[dict[str, str]],
    *,
    section_id: str = "optical-wipe-comparator",
    heading: str = "Before / After Optical Comparator (Drag to Wipe)",
    lead: str = "Drag the handle left or right to compare identical pixel-aligned optical panels across observing regimes.",
) -> str:
    """Render an inline draggable curtain before/after comparator with consistent panel selector."""
    if isinstance(wipe_cfg, list):
        if not wipe_cfg:
            return ""
        pairs = wipe_cfg
        panels: list[dict[str, str]] = []
        first_left_img = pairs[0]["left_img"]
        first_right_img = pairs[0]["right_img"]
    else:
        pairs = list(wipe_cfg.get("pairs") or [])  # type: ignore[arg-type]
        panels = list(wipe_cfg.get("panels") or [])  # type: ignore[arg-type]
        if not pairs or not panels:
            return ""
        first_file = panels[0]["file"]
        first_left_img = f'{pairs[0]["left_slug"]}/{first_file}'
        first_right_img = f'{pairs[0]["right_slug"]}/{first_file}'

    first_pair = pairs[0]
    pair_tabs_html = "".join(
        f'<button type="button" class="filter-chip{" active" if i == 0 else ""}" '
        f'data-wipe-pair="{i}">{html.escape(str(p["tab_label"]), quote=False)}</button>'
        for i, p in enumerate(pairs)
    )
    panel_bar_html = ""
    if len(panels) >= 2:
        panel_tabs_html = "".join(
            f'<button type="button" class="filter-chip{" active" if i == 0 else ""}" '
            f'data-wipe-panel="{i}">{html.escape(str(pl["label"]), quote=False)}</button>'
            for i, pl in enumerate(panels)
        )
        panel_bar_html = (
            '  <div class="wipe-controls-row">\n'
            '    <div class="wipe-ctrl-group"><span class="wipe-ctrl-lbl">Regime:</span>'
            f'<div class="filter-chip-row">{pair_tabs_html}</div></div>\n'
            '    <div class="wipe-ctrl-group"><span class="wipe-ctrl-lbl">Panel:</span>'
            f'<div class="filter-chip-row">{panel_tabs_html}</div></div>\n'
            "  </div>\n"
        )
    else:
        panel_bar_html = (
            '  <div class="wipe-controls-row">\n'
            '    <div class="wipe-ctrl-group"><span class="wipe-ctrl-lbl">Regime:</span>'
            f'<div class="filter-chip-row">{pair_tabs_html}</div></div>\n'
            "  </div>\n"
        )

    payload = safe_json_embed({"pairs": pairs, "panels": panels})
    return (
        f'<section class="wipe-card" id="{html.escape(section_id, quote=True)}" data-wipe-widget="1">\n'
        '  <div class="wipe-toolbar">\n'
        f'    <div><h2 style="margin:0;border:none;padding:0;">{html.escape(heading, quote=False)}</h2>'
        f'<p class="muted" style="margin:0.2rem 0 0;">{html.escape(lead, quote=False)}</p></div>\n'
        "  </div>\n"
        f"{panel_bar_html}"
        '  <div class="wipe-stage" data-wipe-stage="1" tabindex="0" '
        'aria-label="Draggable before/after optical image comparison slider">\n'
        '    <div class="wipe-layer">\n'
        f'      <img data-wipe-right-img="1" src="{html.escape(first_right_img, quote=True)}" '
        f'alt="{html.escape(str(first_pair["right_label"]), quote=True)}" loading="lazy">\n'
        "    </div>\n"
        '    <div class="wipe-layer wipe-top" data-wipe-top="1">\n'
        f'      <img data-wipe-left-img="1" src="{html.escape(first_left_img, quote=True)}" '
        f'alt="{html.escape(str(first_pair["left_label"]), quote=True)}" loading="lazy">\n'
        "    </div>\n"
        '    <div class="wipe-divider" data-wipe-divider="1">\n'
        '      <div class="wipe-handle" aria-hidden="true">&larr;&rarr;</div>\n'
        "    </div>\n"
        f'    <span class="wipe-label left" data-wipe-left-lbl="1">{html.escape(str(first_pair["left_label"]), quote=False)}</span>\n'
        f'    <span class="wipe-label right" data-wipe-right-lbl="1">{html.escape(str(first_pair["right_label"]), quote=False)}</span>\n'
        "  </div>\n"
        f'  <script type="application/json" data-wipe-data="1">{payload}</script>\n'
        "</section>"
    )


def render_predictive_control_playground() -> str:
    """Render interactive Bode Rejection Transfer Function playground for /predictive-control/."""
    return (
        '<section class="guide-playground-card" id="bode-playground" '
        'data-playground="predictive-bode" aria-label="Interactive Predictive Control Bode Playground">\n'
        '  <div class="pg-hdr">\n'
        '    <div><span class="metric-pill metric-pill-accent">Live Interactive Simulator</span> '
        '<h3 style="display:inline-block;margin-left:0.35rem;">Closed-Loop Rejection Transfer Function |RTF(f)| Playground</h3></div>\n'
        '    <div class="filter-chip-row" data-bode-modes="1">\n'
        '      <button type="button" class="filter-chip" data-cmode="int">Leaky Integrator</button>\n'
        '      <button type="button" class="filter-chip" data-cmode="ar">Diagonal AR(8)</button>\n'
        '      <button type="button" class="filter-chip active" data-cmode="eof">Block-EOF (B=32, P=24)</button>\n'
        "    </div>\n"
        "  </div>\n"
        '  <p class="muted" style="margin:0 0 0.85rem;">Explore the exact discrete-time trade-off between '
        "low-frequency turbulence rejection, loop delay &tau;, predictive phase-lead gain, and high-frequency "
        "waterbed noise amplification across Maunakea wind regimes.</p>\n"
        '  <div class="pg-grid">\n'
        '    <div class="pg-controls">\n'
        '      <div class="pg-slider-row"><label>Loop Gain <code>g</code> <code data-bode-lbl="gain">0.45</code></label>'
        '<input type="range" data-bode-in="gain" min="0.10" max="0.80" step="0.01" value="0.45"></div>\n'
        '      <div class="pg-slider-row"><label>Leak Factor <code data-bode-lbl="leak">0.995</code></label>'
        '<input type="range" data-bode-in="leak" min="0.900" max="1.000" step="0.001" value="0.995"></div>\n'
        '      <div class="pg-slider-row"><label>Total Delay &tau; <code data-bode-lbl="delay">1.5 fr</code></label>'
        '<input type="range" data-bode-in="delay" min="1.0" max="2.6" step="0.1" value="1.5"></div>\n'
        '      <div class="pg-slider-row"><label>Frame Rate <code data-bode-lbl="fs">1000 Hz</code></label>'
        '<input type="range" data-bode-in="fs" min="500" max="2000" step="250" value="1000"></div>\n'
        '      <div class="pg-slider-row"><label>Wind Speed Scale <code data-bode-lbl="wind">1.0&times;</code></label>'
        '<input type="range" data-bode-in="wind" min="0.2" max="2.0" step="0.1" value="1.0"></div>\n'
        "    </div>\n"
        '    <div class="pg-canvas-wrap">\n'
        '      <div class="pg-kpis">\n'
        '        <div class="pg-kpi"><span>0 dB Bandwidth</span><strong data-bode-kpi="bw">76 Hz</strong></div>\n'
        '        <div class="pg-kpi"><span>Waterbed Peak</span><strong data-bode-kpi="peak">+3.1 dB</strong></div>\n'
        '        <div class="pg-kpi"><span>Est. Temporal WFE Reduction</span><strong data-bode-kpi="red" style="color:#34d399;">&minus;27% var</strong></div>\n'
        "      </div>\n"
        '      <canvas data-bode-canvas="1" width="760" height="255" aria-label="Bode magnitude plot"></canvas>\n'
        "    </div>\n"
        "  </div>\n"
        "</section>"
    )


def render_cal_fft_gn_playground() -> str:
    """Render interactive Cal-FFT-GN Optical Gain & R_null Conditioning Playground for /cal-fft-gn/."""
    return (
        '<section class="guide-playground-card" id="calfft-playground" '
        'data-playground="cal-fft-gn" aria-label="Interactive Cal-FFT-GN Conditioning Playground">\n'
        '  <div class="pg-hdr">\n'
        '    <div><span class="metric-pill metric-pill-accent">Live Interactive Simulator</span> '
        '<h3 style="display:inline-block;margin-left:0.35rem;">PyWFS Optical Gain g(k) &amp; Null-Space R_null Playground</h3></div>\n'
        '    <div class="filter-chip-row" data-cfg-modes="1">\n'
        '      <button type="button" class="filter-chip active" data-regmode="rnull">Cal-FFT-GN (R_null)</button>\n'
        '      <button type="button" class="filter-chip" data-regmode="tikhonov">Cal-FFT-GN (Uniform Damping)</button>\n'
        '      <button type="button" class="filter-chip" data-regmode="mvm">Linear MVM Baseline</button>\n'
        "    </div>\n"
        "  </div>\n"
        '  <p class="muted" style="margin:0 0 0.85rem;">Compare modal optical gain vs. spatial frequency '
        "<code>k</code> (cycles/pupil) for unmodulated PyWFS under varying guide-star flux, seeing, and "
        "<code>lam_null</code> regularization strength.</p>\n"
        '  <div class="pg-grid">\n'
        '    <div class="pg-controls">\n'
        '      <div class="pg-slider-row"><label>Guide-Star Mag <code>m</code> <code data-cfg-lbl="mag">8.0</code></label>'
        '<input type="range" data-cfg-in="mag" min="4.0" max="12.0" step="0.5" value="8.0"></div>\n'
        '      <div class="pg-slider-row"><label>Residual WFE &sigma; <code data-cfg-lbl="wfe">118 nm</code></label>'
        '<input type="range" data-cfg-in="wfe" min="40" max="280" step="10" value="118"></div>\n'
        '      <div class="pg-slider-row"><label>Null-Space <code>lam_null</code> <code data-cfg-lbl="lam">0.55</code></label>'
        '<input type="range" data-cfg-in="lam" min="0.05" max="2.00" step="0.05" value="0.55"></div>\n'
        '      <div class="pg-slider-row"><label>Seeing (0.5 &mu;m) <code data-cfg-lbl="seeing">0.80&quot;</code></label>'
        '<input type="range" data-cfg-in="seeing" min="0.40" max="1.60" step="0.05" value="0.80"></div>\n'
        "    </div>\n"
        '    <div class="pg-canvas-wrap">\n'
        '      <div class="pg-kpis">\n'
        '        <div class="pg-kpi"><span>Mean Optical Gain g<sub>opt</sub></span><strong data-cfg-kpi="og">0.96</strong></div>\n'
        '        <div class="pg-kpi"><span>Super-Nyquist Halo &alpha;</span><strong data-cfg-kpi="halo">0.082</strong></div>\n'
        '        <div class="pg-kpi"><span>Est. Noise Floor</span><strong data-cfg-kpi="noise" style="color:#fbbf24;">14.2 nm</strong></div>\n'
        "      </div>\n"
        '      <canvas data-cfg-canvas="1" width="760" height="255" aria-label="Optical gain vs spatial frequency"></canvas>\n'
        "    </div>\n"
        "  </div>\n"
        "</section>"
    )
