#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dedicated per-simulation Modal Whiteness Report sub-page (<slug>/modalwhite.html)."""

from __future__ import annotations

import html
from pathlib import Path
import re

from ..constants import friendly_figure_caption
from ..extractors.common import human_bytes
from ..markdown.sim_split import extract_toc_html, extract_toc_items
from .fragments import kpi_card, render_section_badges
from .sim_shell import render_sim_page_shell

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def extract_modalwhite_stage_map(mw_data: object) -> dict[str, dict[str, object]]:
    """Return {'stage1': {...}, 'stage2': {...}} for stages with numeric modalwhite metrics."""
    if not isinstance(mw_data, dict):
        return {}
    raw_stages = mw_data.get("stages")
    src = raw_stages if isinstance(raw_stages, dict) else mw_data
    out: dict[str, dict[str, object]] = {}
    for sk in ("stage1", "stage2"):
        st = src.get(sk)
        if isinstance(st, dict) and (
            isinstance(st.get("tcorr_b0"), (int, float))
            or isinstance(st.get("n_samples"), (int, float))
        ):
            out[sk] = st
    return out


def _decode_alert_bits(flags: int) -> str:
    if flags == 0:
        return "CLEAN"
    tags: list[str] = []
    if flags & 0x1:
        tags.append("Lag / Under-Gain")
    if flags & 0x2:
        tags.append("Ringing / Over-Gain")
    if flags & 0x4:
        tags.append("Cross-Mode Wind")
    if flags & 0x8:
        tags.append("WFS–DM Leakage")
    plural = "Alert" if len(tags) == 1 else "Alerts"
    return f"{len(tags)} {plural}: {', '.join(tags)}"


def _fmt_num(st: dict[str, object] | None, key: str, digits: int = 2, signed: bool = False, suffix: str = "") -> str:
    if not isinstance(st, dict):
        return "&mdash;"
    val = st.get(key)
    if not isinstance(val, (int, float)):
        return "&mdash;"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return f"<code>{fmt.format(float(val))}{suffix}</code>"


def _build_kpi_strip(stages: dict[str, dict[str, object]]) -> str:
    cards: list[str] = []
    for sk, lbl in (("stage1", "Stage 1 (AO3k 1 kHz)"), ("stage2", "Stage 2 (SCExAO 2 kHz)")):
        st = stages.get(sk)
        if not isinstance(st, dict):
            continue
        q_b0 = float(st.get("tcorr_b0", 0.0) or 0.0)
        q_all = float(st.get("tcorr_all", 0.0) or 0.0)
        q_lo = float(st.get("tcorr_lo20", 0.0) or 0.0)
        q_bey = float(st.get("tcorr_longlag_b0", 0.0) or 0.0)
        recov = float(st.get("pred_wfe_nm", 0.0) or 0.0)
        recov_pct = float(st.get("pred_var_pct", 0.0) or 0.0)
        wfs_rms = float(st.get("wfs_rms_nm", 0.0) or 0.0)
        wu_recov = float(st.get("dm_pred_wfe_nm", 0.0) or 0.0)
        q_xm = float(st.get("xmode_b0", 0.0) or 0.0)
        q_xb = float(st.get("xblk_b01", 0.0) or 0.0)
        rho_d = float(st.get("acf_lagd_b0", 0.0) or 0.0)
        cliff = float(st.get("lag_drop_b0", 0.0) or 0.0)
        q_wu = float(st.get("wfs_dm_leak_lo20", 0.0) or 0.0)
        rwu = float(st.get("wfs_dm_corr_lo20", 0.0) or 0.0)
        flags = int(st.get("alert_flags", 0) or 0)
        d_ceil = int(st.get("causal_lag", 0) or 0)
        lat = float(st.get("latency_fr", 0.0) or 0.0)

        cards.append(
            kpi_card(
                f"{lbl} Predictable Residual WFE",
                f"{recov:.2f} nm ({recov_pct:.2f}%)",
                f"WFS RMS {wfs_rms:.2f} nm | DM-pred {wu_recov:.2f} nm | τ={lat:.2f} fr (d={d_ceil})",
            )
        )
        cards.append(
            kpi_card(
                f"{lbl} Temporal Correlation (B0)",
                f"{q_b0:.2f}",
                f"all {q_all:.2f} | lo20 {q_lo:.2f} | Long-lag {q_bey:.2f} (ideal=1.0)",
            )
        )
        cards.append(
            kpi_card(
                f"{lbl} Cross-Mode & Lag Drop",
                f"{q_xm:.2f} · {cliff:.2f}×",
                f"B0×B1 {q_xb:.2f} | lag-d ACF {rho_d:+.4f}",
            )
        )
        cards.append(
            kpi_card(
                f"{lbl} Alert Status",
                _decode_alert_bits(flags),
                f"mask 0x{flags:x} | WFS–DM corr {rwu:+.4f} | leak {q_wu:.2f}",
            )
        )
    return f'<div class="kpi-grid">{"".join(cards)}</div>' if cards else ""


def _build_diagnostic_verdict(stages: dict[str, dict[str, object]]) -> str:
    rows: list[str] = []
    for sk, st_lbl in (("stage1", "Stage 1 (AO3k 1 kHz)"), ("stage2", "Stage 2 (SCExAO 2 kHz)")):
        st = stages.get(sk)
        if not isinstance(st, dict):
            continue
        flags = int(st.get("alert_flags", 0) or 0)
        q_b0 = float(st.get("tcorr_b0", 0.0) or 0.0)
        q_bey = float(st.get("tcorr_longlag_b0", 0.0) or 0.0)
        q_xm = float(st.get("xmode_b0", 0.0) or 0.0)
        q_xb = float(st.get("xblk_b01", 0.0) or 0.0)
        rho_d = float(st.get("acf_lagd_b0", 0.0) or 0.0)
        rwu = float(st.get("wfs_dm_corr_lo20", 0.0) or 0.0)
        q_wu = float(st.get("wfs_dm_leak_lo20", 0.0) or 0.0)
        recov = float(st.get("pred_wfe_nm", 0.0) or 0.0)
        recov_pct = float(st.get("pred_var_pct", 0.0) or 0.0)

        def _pill(active: bool, ok_txt: str = "OK", bad_txt: str = "ALERT") -> str:
            cls = "pcg-tag-bad" if active else "pcg-tag-ok"
            return f'<span class="{cls}"><code>{bad_txt if active else ok_txt}</code></span>'

        b1 = bool(flags & 0x1)
        b2 = bool(flags & 0x2)
        b4 = bool(flags & 0x4)
        b8 = bool(flags & 0x8)

        notes: list[str] = []
        if flags == 0:
            notes.append(
                f"All 4 supervisory gates clear (<code>0x0</code>); "
                f"<code>{recov:.2f} nm</code> ({recov_pct:.2f}%) held-out predictable residual WFE."
            )
        else:
            if b1:
                notes.append(
                    f"Positive lag/under-gain tail (<code>tcorr_b0={q_b0:.1f} &gt; 10</code>, "
                    f"<code>acf_lagd={rho_d:+.3f} &gt; +0.08</code>)."
                )
            if b2:
                notes.append(
                    f"Negative lag-d overshoot/ringing (<code>acf_lagd={rho_d:+.3f} &lt; &minus;0.08</code>)."
                )
            if b4:
                notes.append(
                    f"Cross-mode wind advection above gate (<code>xmode_b0={q_xm:.2f} &gt; 2.5</code>; "
                    f"cross-block <code>xblk_b01={q_xb:.2f}</code>)."
                )
            if b8:
                sign_hint = "under-correction / zero-point-offset (ZPO) ramp" if rwu < 0 else "over-gain bias"
                notes.append(
                    f"Low-order WFS&ndash;DM leakage (<code>wfs_dm_leak={q_wu:.1f} &gt; 6.0</code>, "
                    f"<code>wfs_dm_corr={rwu:+.3f}</code> &rarr; {sign_hint})."
                )
        if q_bey > max(10.0, 1.15 * q_b0):
            notes.append(
                f"Long-lag correlation beyond controller lookback (<code>tcorr_longlag_b0={q_bey:.1f}</code>) "
                "exceeds primary lag window (check lookback order <code>P_ctrl</code>)."
            )

        rows.append(
            "<tr>"
            f"<td><strong>{st_lbl}</strong></td>"
            f'<td style="text-align:center;">{_pill(b1)}<br><span class="muted"><code>tcorr={q_b0:.1f}, acf={rho_d:+.3f}</code></span></td>'
            f'<td style="text-align:center;">{_pill(b2)}<br><span class="muted"><code>acf={rho_d:+.3f}</code></span></td>'
            f'<td style="text-align:center;">{_pill(b4)}<br><span class="muted"><code>xmode={q_xm:.2f}</code></span></td>'
            f'<td style="text-align:center;">{_pill(b8)}<br><span class="muted"><code>corr={rwu:+.3f}, leak={q_wu:.1f}</code></span></td>'
            f'<td class="wrap-cell">{" ".join(notes)}</td>'
            "</tr>"
        )

    if not rows:
        return ""
    return (
        '<h2 id="mw-verdict">Supervisory Alert Gate Audit &amp; Diagnostic Verdict '
        f'{render_section_badges(["analysis"])}</h2>\n'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Loop Stage</th>"
        "<th><code>0x1</code> Lag / Under-Gain<br><span class=\"muted\">tcorr_b0&gt;10 &amp; acf_lagd&gt;+0.08</span></th>"
        "<th><code>0x2</code> Ringing / Over-Gain<br><span class=\"muted\">acf_lagd&lt;&minus;0.08</span></th>"
        "<th><code>0x4</code> Cross-Mode Wind<br><span class=\"muted\">xmode_b0&gt;2.5</span></th>"
        "<th><code>0x8</code> WFS&ndash;DM / ZPO<br><span class=\"muted\">wfs_dm_leak&gt;6 &amp; |corr|&gt;0.15</span></th>"
        "<th>Automated Interpretation</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _build_full_metrics_table(stages: dict[str, dict[str, object]]) -> str:
    s1 = stages.get("stage1")
    s2 = stages.get("stage2")
    if not s1 and not s2:
        return ""

    specs: list[tuple[str, str, int, bool, str, str, str]] = [
        ("Active Window Frames", "n_samples", 0, False, " fr", "≥ 92 (default 2048–4096)", "Sliding ring length N analyzed by modalwhite"),
        ("Loop Latency τ", "latency_fr", 3, False, " fr", "Matched to mfilt.testOL", "Fractional physical loop delay [frames]"),
        ("Causal Lag Cutoff d", "causal_lag", 0, False, " fr", "ceil(τ − 1e-4)", "Integer horizon where post-latency drop occurs"),
        ("Closed-Loop WFS RMS", "wfs_rms_nm", 2, False, " nm", "Lower is better", "Quadrature modal WFS residual RMS over all analyzed modes"),
        ("Predictable Residual WFE (all)", "pred_wfe_nm", 2, False, " nm", "→ 0 nm (floor)", "Held-out (2-fold chronological split-half) lag ≥ d predictable RMS"),
        ("Predictable Residual Variance", "pred_var_pct", 2, False, "%", "< 2% optimal", "Fraction of total WFS residual variance linearly predictable at lag ≥ d"),
        ("Block-0 Predictable Residual WFE", "b0_pred_wfe_nm", 2, False, " nm", "→ 0 nm", "Held-out predictable residual RMS restricted to leading Block-0 modes"),
        ("DM-Predictable Residual WFE", "dm_pred_wfe_nm", 2, False, " nm", "→ 0 nm", "Held-out WFS residual RMS predictable strictly from past DM commands (lag ≥ d)"),
        ("Temporal Correlation Score — All Modes", "tcorr_all", 2, False, "", "1.0 ideal (3σ: 2.06)", "Energy-weighted post-latency (lag ≥ d) temporal correlation score across all modes [1,2]"),
        ("Temporal Correlation Score — Block 0", "tcorr_b0", 2, False, "", "1.0 ideal (< 10 gate)", "Energy-weighted lag d..d+K−1 temporal correlation score on Block 0 [1,2]"),
        ("Temporal Correlation Score — Low-Order", "tcorr_lo20", 2, False, "", "1.0 ideal", "Energy-weighted post-latency temporal correlation score on leading modes 0..19 [1,2]"),
        ("Long-Lag Correlation — Beyond Lookback", "tcorr_longlag_b0", 2, False, "", "1.0 ideal", "Block-0 correlation score at lags ≥ floor(τ) + P_ctrl (isolates lookback truncation) [1,2]"),
        ("Cross-Mode Coupling Score — Block 0", "xmode_b0", 2, False, "", "1.0 ideal (< 2.5 gate)", "Parameter-free lag ≥ d off-diagonal mode-to-mode coupling score (detects missed wind advection) [3]"),
        ("Cross-Block Coupling Score — B0 × B1", "xblk_b01", 2, False, "", "1.0 ideal", "Lag ≥ d cross-block coupling score verifying whether Block-0 size B encloses spatial advection [3]"),
        ("Signed Lag-d Autocorrelation", "acf_lagd_b0", 4, True, "", "|acf_lagd| ≤ 0.08", "Energy-weighted Block-0 autocorrelation at lag d (>0 lag/under-gain, <0 ringing)"),
        ("Post-Latency Drop Ratio", "lag_drop_b0", 2, False, "×", "> 4× sharp drop", "Block-0 ratio Σ v_m |ρ(d−1)| / Σ v_m |ρ(d)| measuring transition sharpness at lag d (MA(d−1) cliff)"),
        ("Signed WFS–DM Lag-d Correlation", "wfs_dm_corr_lo20", 4, True, "", "|corr| ≤ 0.15", "Lag-d WFS-to-DM cross-correlation on m0..19 (<0 under-gain / zero-point offset, >0 over-gain)"),
        ("WFS–DM Leakage Score — Low-Order", "wfs_dm_leak_lo20", 2, False, "", "1.0 ideal (< 6.0 gate)", "Post-latency WFS-to-DM cross-correlation score on modes 0..19 normalized for blind-window ACF [1,2]"),
    ]

    def _link_footnotes(text: str) -> str:
        esc = html.escape(text, quote=False)
        esc = esc.replace(
            "[1,2]",
            '<a href="#fn-1"><sup>[1]</sup></a><a href="#fn-2"><sup>[2]</sup></a>',
        )
        esc = esc.replace("[3]", '<a href="#fn-3"><sup>[3]</sup></a>')
        return esc

    rows: list[str] = []
    for label, key, digits, signed, suffix, target, note in specs:
        rows.append(
            "<tr>"
            f"<td><strong>{html.escape(label, quote=False)}</strong> <span class=\"muted\">(<code>.out.{html.escape(key, quote=False)}</code>)</span></td>"
            f'<td style="text-align:right;">{_fmt_num(s1, key, digits, signed, suffix)}</td>'
            f'<td style="text-align:right;">{_fmt_num(s2, key, digits, signed, suffix)}</td>'
            f'<td style="text-align:center;"><code>{html.escape(target, quote=False)}</code></td>'
            f'<td class="muted wrap-cell">{_link_footnotes(note)}</td>'
            "</tr>"
        )

    f1 = html.escape(_decode_alert_bits(int(s1.get("alert_flags", 0) or 0)), quote=False) if s1 else "&mdash;"
    f2 = html.escape(_decode_alert_bits(int(s2.get("alert_flags", 0) or 0)), quote=False) if s2 else "&mdash;"
    rows.append(
        "<tr>"
        '<td><strong>Supervisory Alert Bitmask</strong> <span class="muted">(<code>.out.alert_flags</code>)</span></td>'
        f'<td style="text-align:right;"><strong><code>{f1}</code></strong></td>'
        f'<td style="text-align:right;"><strong><code>{f2}</code></strong></td>'
        '<td style="text-align:center;"><code>CLEAN (0x0)</code></td>'
        '<td class="muted wrap-cell">Bitmask: 0x1=lag, 0x2=ringing, 0x4=cross-mode, 0x8=WFS-DM/zero-point offset (ZPO)</td>'
        "</tr>"
    )

    return (
        '<h2 id="mw-metrics-table">Complete <code>cacao-fpsexec-modalwhite</code> Output Telemetry '
        f'{render_section_badges(["analysis"])}</h2>\n'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Output Metric</th>"
        "<th>Stage 1 (AO3k 1 kHz)</th>"
        "<th>Stage 2 (SCExAO 2 kHz)</th>"
        "<th>Null / Gate Target</th>"
        "<th>Physical Interpretation</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _build_fps_dumps_section(out_slug_dir: Path) -> str:
    blocks: list[str] = []
    for fname, label in (
        ("modalwhite_stg1_info.txt", "Stage 1 (AO3k) — cacao-fpsexec-modalwhite FPS Parameter Snapshot"),
        ("modalwhite_stg2_info.txt", "Stage 2 (SCExAO) — cacao-fpsexec-modalwhite FPS Parameter Snapshot"),
    ):
        p = out_slug_dir / fname
        if not p.is_file():
            continue
        raw = _ANSI_RE.sub("", p.read_text(encoding="utf-8", errors="replace")).strip()
        if not raw:
            continue
        blocks.append(
            '<details class="report-details">\n'
            f'  <summary>{html.escape(label, quote=False)} (<code>{fname}</code>)</summary>\n'
            '  <div class="report-details-body">\n'
            f'    <pre><code>{html.escape(raw, quote=False)}</code></pre>\n'
            "  </div>\n"
            "</details>"
        )
    if not blocks:
        return ""
    return (
        '<h2 id="mw-fps-dumps">Raw MILK FPS Parameter Dumps '
        f'{render_section_badges(["analysis"])}</h2>\n'
        + "\n".join(blocks)
    )


def _build_artifacts_section(out_slug_dir: Path) -> str:
    candidates = [
        ("modalwhite_stats.json", "Structured per-stage modalwhite scalar telemetry snapshot (JSON)"),
        ("modalwhite_summary_2x2.png", "Per-simulation 2x2 closed-loop modal whiteness diagnostic figure (PNG)"),
        ("modalwhite_profiles.json", "Per-mode and lag-resolved ACF / temporal correlation profiles from live SHM (JSON)"),
        ("modalwhite_stg1_info.txt", "Stage-1 cacao-fpsexec-modalwhite full MILK FPS info dump (TXT)"),
        ("modalwhite_stg2_info.txt", "Stage-2 cacao-fpsexec-modalwhite full MILK FPS info dump (TXT)"),
    ]
    rows: list[str] = []
    for fname, desc in candidates:
        p = out_slug_dir / fname
        if not p.is_file():
            continue
        sz = human_bytes(p.stat().st_size)
        rows.append(
            f'<tr><td><a href="{fname}"><code>{fname}</code></a></td>'
            f"<td>{desc}</td>"
            f'<td style="text-align:right;"><code>{sz}</code></td></tr>'
        )
    if not rows:
        return ""
    return (
        '<h2 id="mw-artifacts">Modal Whiteness Data Artifacts</h2>\n'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>File</th><th>Description</th><th>Size</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _build_method_reference(has_mw_report: bool) -> str:
    study_link = (
        '<a href="../modalwhite_report/index.html"><strong>Modal Whiteness Technical Report</strong></a> &middot; '
        if has_mw_report
        else ""
    )
    return (
        '<h2 id="mw-reference">Methodology, Definitions &amp; References</h2>\n'
        "<ul>\n"
        "<li><strong>MA(d&minus;1) Causal Cliff:</strong> Under total loop delay <code>&tau;</code> frames "
        "(<code>d = max(1, ceil(&tau; &minus; 10<sup>&minus;4</sup>))</code>), even an ideal minimum-variance "
        "controller leaves correlated innovations for lags <code>1 &le; k &lt; d</code>; optimality is certified "
        "by autocorrelations and WFS&ndash;DM cross-covariances collapsing to zero for all lags <code>k &ge; d</code>.</li>\n"
        "<li><strong>Residual Temporal Correlation Score (<code>tcorr_all</code>, <code>tcorr_b0</code>, <code>tcorr_lo20</code>, <code>tcorr_longlag_b0</code>)"
        '<a href="#fn-1"><sup>[1]</sup></a><a href="#fn-2"><sup>[2]</sup></a>:</strong> '
        "Energy-weighted summary of post-latency autocorrelation strength across lags <code>[d, d+K&minus;1]</code>. "
        "Each mode's finite-sample portmanteau sum<a href=\"#fn-1\"><sup>[1]</sup></a> is divided by the blind-window "
        "moving-average variance factor<a href=\"#fn-2\"><sup>[2]</sup></a> "
        "<code>v<sub>m</sub> = 1 + 2 &Sigma;<sub>j=1..d&minus;1</sub> &rho;<sub>m</sub>(j)<sup>2</sup></code> so "
        "<code>E[tcorr<sub>m</sub>] = 1.0</code> under optimal MA(d&minus;1) control (avoiding &gt;2&times; "
        "false-alarm inflation from naive white-noise variance assumptions), then averaged across modes weighted by "
        "each mode's residual variance <code>Var(w<sub>m</sub>)</code>.</li>\n"
        "<li><strong>Cross-Mode Coupling Score (<code>xmode_b0</code>, <code>xblk_b01</code>)"
        '<a href="#fn-3"><sup>[3]</sup></a>:</strong> Evaluates parameter-free off-diagonal lag-<code>k &ge; d</code> '
        "cross-correlation matrices across Block 0 (and cross-block <code>B0 &times; B1</code>), normalized by "
        "<code>v<sub>ij</sub> = max(0.25, 1 + 2 &Sigma; &rho;<sub>i</sub>(l)&rho;<sub>j</sub>(l))</code> where all "
        "lag-<code>0..(d&minus;1)</code> spatial covariances cancel identically in the fourth-order Gaussian moment "
        "expansion<a href=\"#fn-3\"><sup>[3]</sup></a>.</li>\n"
        "<li><strong>Held-Out Predictable Residual WFE (<code>pred_wfe_nm</code>, <code>pred_var_pct</code>):</strong> Splits the sliding window in half chronologically (2-fold out-of-sample), "
        "demeans train/test folds independently, fits regularized AR(<code>pred_order=8</code>) "
        "at lags <code>&ge; d</code>, and aggregates <code>&Delta;WFE<sub>pred</sub> = 1000 &radic;(&Sigma; max(PRF<sub>m</sub>, 0) v<sub>y,m</sub>)</code> [nm].</li>\n"
        "<li><strong>WFS&ndash;DM Leakage Score (<code>wfs_dm_corr_lo20</code>, <code>wfs_dm_leak_lo20</code>, <code>dm_pred_wfe_nm</code>)"
        '<a href="#fn-1"><sup>[1]</sup></a><a href="#fn-2"><sup>[2]</sup></a>:</strong> Under CACAO&rsquo;s PSOL sign convention '
        "(<code>u<sub>t&minus;&tau;</sub> &approx; &minus;&phi;<sub>t</sub></code>), <code>wfs_dm_corr_lo20 &lt; 0</code> "
        "with <code>acf_lagd_b0 &gt; 0</code> flags under-gain, DC leak, or upstream zero-point-offset (ZPO) ramp, while "
        "<code>wfs_dm_corr_lo20 &gt; 0</code> with <code>acf_lagd_b0 &lt; 0</code> flags over-gain or period-2 ringing.</li>\n"
        "</ul>\n"
        "<h3>Footnotes &amp; Statistical References</h3>\n"
        '<ol class="muted">\n'
        '<li id="fn-1">G. M. Ljung &amp; G. E. P. Box (1978), <em>"On a measure of lack of fit in time series models,"</em> '
        "Biometrika 65(2), 297&ndash;303 &mdash; finite-sample lag-weighted portmanteau statistic <code>N(N+2)/(N&minus;k) &middot; &rho;(k)<sup>2</sup></code>.</li>\n"
        '<li id="fn-2">M. S. Bartlett (1946), <em>"On the Theoretical Specification and Sampling Properties of Autocorrelated Time-Series,"</em> '
        "J. Roy. Stat. Soc. Suppl. 8(1), 27&ndash;41 &mdash; moving-average variance correction <code>v<sub>m</sub> = 1 + 2 &Sigma;<sub>j=1..d&minus;1</sub> &rho;<sub>m</sub>(j)<sup>2</sup></code> for MA(d&minus;1) blind-window residuals.</li>\n"
        '<li id="fn-3">L. Isserlis (1918), <em>"On a formula for the product-moment coefficient of any order of a normal frequency distribution in any number of variables,"</em> '
        "Biometrika 12(1/2), 134&ndash;139 &mdash; fourth-order Gaussian contraction proving exact cancellation of lag-0..(d&minus;1) spatial covariances in <code>xmode_b0</code>.</li>\n"
        "</ol>\n"
        f'<p class="muted">Further reading: {study_link}'
        '<a href="../algorithms/white/index.html"><code>WHITE</code> Algorithm Specification</a> &middot; '
        '<a href="../predictive-control/index.html">Predictive Control Guide</a></p>'
    )


def build_sim_modalwhite_html(
    *,
    slug: str,
    title: str,
    domain_id: str,
    hierarchy: dict[str, object],
    modalwhite_data: dict[str, object],
    out_slug_dir: Path,
    has_compute_report: bool,
    has_pyrwfs_report: bool = False,
    has_eof_report: bool = False,
    has_modalbudget_report: bool = False,
    updated_utc: str,
) -> str:
    """Build the dedicated per-simulation Modal Whiteness Report (<slug>/modalwhite.html)."""
    stages = extract_modalwhite_stage_map(modalwhite_data)
    staged_slugs = {
        str(m.get("slug", ""))
        for m in (hierarchy.get("all_metas") or [])
        if isinstance(m, dict)
    }
    has_mw_report = (
        "modalwhite_report" in staged_slugs
        or (out_slug_dir.parent / "modalwhite_report" / "index.html").is_file()
    )

    mw_rep_btn = (
        '<a class="sim-crosslink-chip" href="../modalwhite_report/index.html">'
        "<strong>Standalone Technical Study &rarr;</strong> "
        "<span>MA(d&minus;1) theory, Monte Carlo calibration &amp; 8-run benchmark</span></a>"
        if has_mw_report
        else ""
    )
    eof_chip = (
        '<a class="sim-crosslink-chip" href="eof.html">'
        "<strong>EOF Predictor &rarr;</strong> "
        "<span>cluster library, held-out &Delta;Var &amp; 3D predictive tensor</span></a>"
        if has_eof_report
        else ""
    )
    crosslinks = (
        '<div class="sim-crosslink-strip" aria-label="Related modalwhite views">\n'
        f"{eof_chip}\n"
        '<a class="sim-crosslink-chip" href="optical.html">'
        "<strong>Optical Performance &rarr;</strong> "
        "<span>WFE/Strehl time series, PSF &amp; selfRM optical gain</span></a>\n"
        f"{mw_rep_btn}\n"
        '<a class="sim-crosslink-chip" href="../algorithms/white/index.html">'
        "<strong><code>WHITE</code> Algorithm Spec &rarr;</strong> "
        "<span>CLI flags, FPS keys &amp; C source links</span></a>\n"
        "</div>"
    )

    kpi_html = _build_kpi_strip(stages)
    verdict_html = _build_diagnostic_verdict(stages)

    fig_html = ""
    mw_fig = "modalwhite_summary_2x2.png"
    if (out_slug_dir / mw_fig).is_file():
        raw_cap = friendly_figure_caption(mw_fig)
        cap = html.escape(raw_cap, quote=False)
        fig_html = (
            '<h2 id="mw-figure">Diagnostic Plots (2&times;2) '
            f'{render_section_badges(["analysis"])}</h2>\n'
            f'<figure class="report-figure">'
            f'<a href="{mw_fig}" class="lightbox-trigger" data-caption="{html.escape(raw_cap, quote=True)}" target="_blank" rel="noopener">'
            f'<img src="{mw_fig}" alt="{cap}" loading="lazy"></a>'
            f"<figcaption>{cap}</figcaption></figure>"
        )

    metrics_html = _build_full_metrics_table(stages)
    dumps_html = _build_fps_dumps_section(out_slug_dir)
    artifacts_html = _build_artifacts_section(out_slug_dir)
    ref_html = _build_method_reference(has_mw_report)

    intro = (
        "<p>Controller-agnostic closed-loop residual temporal correlation, predictability, and plant-mismatch report "
        "computed by <code>cacao-fpsexec-modalwhite</code> (<code>AOloopControl/modalwhite.c</code>) on this "
        "simulation's closed-loop modal WFS and DM telemetry. Tests post-latency (lag &ge; &lceil;&tau;&rceil;) "
        "optimality via energy-weighted temporal correlation scores"
        '<a href="#fn-1"><sup>[1]</sup></a><a href="#fn-2"><sup>[2]</sup></a>, parameter-free '
        'cross-mode coupling<a href="#fn-3"><sup>[3]</sup></a>, held-out (2-fold chronological) predictable residual WFE, and WFS&ndash;DM '
        "leakage cross-correlation.</p>"
    )

    raw_body = "\n\n".join(
        p
        for p in (
            f"<h1>{html.escape(title, quote=False)} &middot; Modal Whiteness Report</h1>",
            intro,
            crosslinks,
            kpi_html,
            verdict_html,
            fig_html,
            metrics_html,
            dumps_html,
            artifacts_html,
            ref_html,
        )
        if p
    )
    toc = extract_toc_html(raw_body)
    if toc:
        h1_end = raw_body.find("</h1>") + 5
        raw_body = raw_body[:h1_end] + "\n\n" + toc + "\n\n" + raw_body[h1_end:]
    toc_items = extract_toc_items(raw_body)

    return render_sim_page_shell(
        title=f"{title} — Modal Whiteness Report",
        slug=slug,
        domain_id=domain_id,
        hierarchy=hierarchy,
        active_tab="modalwhite",
        has_compute_report=has_compute_report,
        has_pyrwfs_report=has_pyrwfs_report,
        has_eof_report=has_eof_report,
        has_modalwhite_report=True,
        has_modalbudget_report=has_modalbudget_report,
        body_html=raw_body,
        toc_items=toc_items,
        page_scripts=(),
        has_mermaid=False,
        updated_utc=updated_utc,
    )
