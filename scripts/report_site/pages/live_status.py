#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dedicated Near-Realtime AO Simulation Status Dashboard (/live/index.html)."""

from __future__ import annotations

import html

from ..constants import LIVE_STATUS_RTDB_URL
from .shell import render_page_shell


def build_live_status_html(
    hierarchy: dict[str, object],
    *,
    live_endpoint: str = LIVE_STATUS_RTDB_URL,
) -> str:
    """Render the dedicated near-realtime simulation status dashboard page."""
    endpoint_esc = html.escape(live_endpoint, quote=False)

    body_html = f"""<div id="live-dashboard-root">
  <div class="live-status-bar">
    <div class="live-status-bar-group">
      <span class="live-conn-pill" id="live-conn-pill">Connecting...</span>
      <span class="muted" id="live-updated-age">Awaiting live telemetry stream...</span>
    </div>
    <div class="live-status-bar-group">
      <span class="muted">Host: <strong id="live-host-short">&mdash;</strong></span>
      <button type="button" class="btn-sm" id="live-pause-btn" aria-pressed="false" title="Pause live stream updates to inspect charts">Pause</button>
      <button type="button" class="btn-sm" id="live-notify-btn" aria-pressed="false" title="Alert when the active simulation finishes">Notify on Done</button>
      <a class="btn-sm btn-run-cta" href="../run/index.html">Run Simulation &rarr;</a>
      <button type="button" class="btn-sm" id="live-refresh-btn">Refresh</button>
    </div>
  </div>

  <section class="live-hero-card state-connecting" id="live-hero-card" aria-live="polite">
    <div class="live-hero-hdr">
      <div>
        <span class="live-state-badge state-connecting">
          <span class="live-dot"></span>CONNECTING
        </span>
        <h2 class="live-hero-title">Connecting to Live Simulation Telemetry&hellip;</h2>
        <p class="live-hero-sub">Subscribing to near-realtime updates via Firebase Realtime
        Database Server-Sent Events (SSE).</p>
      </div>
    </div>
  </section>

  <h2 id="live-optical">Live Optical &amp; AO Loop Telemetry</h2>
  <div id="live-flow-svg" class="live-flow-card"></div>
  <div id="live-optical-section">
    <div class="live-empty-note">Waiting for telemetry stream&hellip;</div>
  </div>
  <div id="live-loops-section"></div>

  <h2 id="live-timeseries">Near-Realtime Telemetry Trends</h2>
  <div class="live-charts-grid">
    <div class="live-chart-card">
      <h3>Optical Strehl Ratio History</h3>
      <div class="canvas-wrap">
        <canvas id="live-chart-strehl" class="live-spark-canvas"
          aria-label="Live optical Strehl ratio time series"></canvas>
        <div id="live-chart-strehl-tip" class="canvas-tooltip"></div>
      </div>
      <div class="opt-legend"><span id="live-chart-strehl-note" class="muted"></span></div>
    </div>
    <div class="live-chart-card">
      <h3>Host GPU &amp; CPU Utilization</h3>
      <div class="canvas-wrap">
        <canvas id="live-chart-hw" class="live-spark-canvas"
          aria-label="Live host GPU and CPU utilization time series"></canvas>
        <div id="live-chart-hw-tip" class="canvas-tooltip"></div>
      </div>
      <div class="opt-legend"><span id="live-chart-hw-note" class="muted"></span></div>
    </div>
  </div>

  <h2 id="live-phases">Simulation Phase Timeline</h2>
  <div class="cat-legend">
    <span class="cat-legend-item"><span class="cat-badge cat-simulation">
      <span class="cat-dot"></span>Simulation</span></span>
    <span class="cat-legend-item"><span class="cat-badge cat-calibration">
      <span class="cat-dot"></span>Calibration</span></span>
    <span class="cat-legend-item"><span class="cat-badge cat-loop_operation">
      <span class="cat-dot"></span>Loop Operation</span></span>
    <span class="cat-legend-item"><span class="cat-badge cat-analysis">
      <span class="cat-dot"></span>Analysis</span></span>
  </div>
  <div id="live-phases-section">
    <div class="live-empty-note">Waiting for telemetry stream&hellip;</div>
  </div>

  <h2 id="live-compute">Workstation Hardware &amp; Shared-Memory Pipeline</h2>
  <div class="live-two-col">
    <section class="live-panel" id="live-host-panel">
      <h3>Host Hardware &amp; Compute</h3>
      <div class="live-empty-note">Waiting for telemetry stream&hellip;</div>
    </section>
    <section class="live-panel" id="live-shm-panel">
      <h3>Live SHM Streams &amp; MILK FPS Units</h3>
      <div class="live-empty-note">Waiting for telemetry stream&hellip;</div>
    </section>
  </div>

  <h2 id="live-recent">Recent Completed Simulations</h2>
  <p>Most recent closed-loop runs discovered in <code>_work/</code> on the simulation host,
  linked directly to their published multi-view reports when staged on this site.</p>
  <div class="table-wrap" data-sortable="1">
    <table id="live-recent-table">
      <thead>
        <tr>
          <th>Simulation Run</th>
          <th style="text-align:right;">H-Band SR</th>
          <th style="text-align:right;">Vis SR</th>
          <th style="text-align:right;">Final WFE</th>
          <th style="text-align:right;">Wall Time</th>
          <th style="text-align:right;">Completed (UTC)</th>
          <th data-nosort="1">Report</th>
        </tr>
      </thead>
      <tbody id="live-recent-tbody">
        <tr><td colspan="7" class="muted">Loading recent simulation history&hellip;</td></tr>
      </tbody>
    </table>
  </div>

  <details class="explorer-panel" style="margin-top:1.5rem;">
    <summary><strong>How Near-Realtime Telemetry Works (Publisher Daemon &amp; SSE Feed)</strong></summary>
    <p style="margin-top:0.65rem;">An always-on user <code>systemd</code> service
    (<code>cacao-live-status.service</code>) running on the simulation workstation auto-discovers
    active <code>run-ao3k-scexao.sh</code>, <code>live-bench.sh</code>, <code>cacaosim-bench</code>,
    and study sweeps, reads live MILK shared-memory streams, FPS states,
    <code>compute_phases.tsv</code>, and GPU/CPU metrics, and publishes compact JSON snapshots
    (every 2 s while running, 15 s heartbeat while idle) via authenticated REST writes to
    Firebase Realtime Database.</p>
    <p>This static page subscribes directly to the public read-only stream at
    <code>{endpoint_esc}</code> using browser-native Server-Sent Events
    (<code>EventSource</code>), with automatic polling fallback.</p>
<pre><code># Install / restart / inspect the workstation telemetry publisher:
./scripts/install-live-status-service.sh
./scripts/install-live-status-service.sh --status
./scripts/cacao-live-status.py --dry-run</code></pre>
  </details>
</div>"""

    return render_page_shell(
        title="Live Simulation Status · cacao-work AO Knowledge Repository",
        rel_root="..",
        hierarchy=hierarchy,
        body_html=body_html,
        active_nav="live",
        page_kind="live",
        breadcrumbs=[("Home", "../index.html"), ("Live Simulation Status", None)],
        show_sidebar=False,
        page_scripts=("live_dashboard.js",),
        footer_right="Near-realtime AO telemetry via Firebase RTDB SSE",
    )
