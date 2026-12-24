#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for near-realtime simulation status collector, publisher, and web UI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
from unittest.mock import patch

import pytest


def _import_live_modules(repo_root: Path):
    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from live_status import (  # noqa: PLC0415
        LiveStatusCollector,
        OAuthTokenProvider,
        RtdbPublisher,
        build_phase_timeline,
        parse_runner_cmdline,
    )
    from report_site.builder import build_site  # noqa: PLC0415

    return (
        LiveStatusCollector,
        OAuthTokenProvider,
        RtdbPublisher,
        build_phase_timeline,
        parse_runner_cmdline,
        build_site,
    )


def test_parse_runner_cmdline(repo_root: Path) -> None:
    _, _, _, _, parse_runner_cmdline, _ = _import_live_modules(repo_root)
    argv = [
        "bash",
        "./scripts/run-ao3k-scexao.sh",
        "--outdir",
        "_work/ao3k_test_run",
        "--seeing",
        "0.85",
        "--phys-time=10.0",
        "--bench-mode",
        "fused",
        "--predictive",
        "--pf-mode",
        "eof",
        "--pf-blocksize",
        "32",
        "--pf-order",
        "24",
        "--selflearn",
        "--petal-ctrl",
        "--vis-ttm-mode",
        "stage2",
        "--no-lowfs",
    ]
    opts = parse_runner_cmdline(argv)
    assert opts["outdir"] == "_work/ao3k_test_run"
    assert opts["seeing_arcsec"] == pytest.approx(0.85)
    assert opts["phys_time_s"] == pytest.approx(10.0)
    assert opts["bench_mode"] == "fused"
    assert opts["predictive"] is True
    assert opts["pf_mode"] == "eof"
    assert opts["pf_blocksize"] == 32
    assert opts["pf_order"] == 24
    assert opts["selflearn"] is True
    assert opts["petal_ctrl"] is True
    assert opts["vis_ttm_mode"] == "stage2"
    assert opts["no_lowfs"] is True


def test_build_phase_timeline_and_stale_guard(repo_root: Path, tmp_path: Path) -> None:
    _, _, _, build_phase_timeline, _, _ = _import_live_modules(repo_root)
    ptsv = tmp_path / "compute_phases.tsv"
    t0 = 1_795_910_000.0
    ptsv.write_text(
        f"{t0:.3f}\tdeploy_bench\tDeploy optical bench\n"
        f"{t0 + 4.5:.3f}\tcalib_stage1\tStage-1 calibration\n"
        f"{t0 + 24.5:.3f}\tclosed_loop_10s\tClosed-loop science\n",
        encoding="utf-8",
    )

    tl = build_phase_timeline(ptsv, now_epoch=t0 + 60.0, min_start_epoch=t0 - 1.0)
    assert tl["completed_count"] == 2
    assert tl["current"]["id"] == "closed_loop_10s"
    assert tl["current"]["category"] == "loop_operation"
    assert tl["current"]["state"] == "active"
    assert tl["current"]["duration_s"] == pytest.approx(35.5)
    assert tl["phases"][0]["state"] == "done"
    assert tl["phases"][0]["duration_s"] == pytest.approx(4.5)
    assert tl["phases"][1]["category"] == "calibration"

    # Guard against stale phases from an earlier run in the same outdir.
    stale_tl = build_phase_timeline(ptsv, now_epoch=t0 + 500.0, min_start_epoch=t0 + 400.0)
    assert stale_tl["phases"] == []
    assert stale_tl["current"] is None


def test_collector_active_discovery_and_recent_runs(repo_root: Path, tmp_path: Path) -> None:
    LiveStatusCollector, _, _, _, _, _ = _import_live_modules(repo_root)
    work_dir = tmp_path / "_work"
    site_dir = work_dir / "_web_site"
    run_done = work_dir / "ao3k_recent_demo"
    run_done.mkdir(parents=True)
    (run_done / "REPORT.md").write_text("# Demo Report\n", encoding="utf-8")
    (run_done / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "star_and_atmosphere": {"seeing_arcsec_500nm": 0.8, "physical_time_s": 10.0},
                "psf_metrics": {
                    "nir": {"final": {"strehl_peak": 0.842}},
                    "vis": {"final": {"strehl_peak": 0.531}},
                },
                "wavefront_metrics": {"locations": {"final": {"quad_total_rms_nm": 128.4}}},
                "coronagraph_metrics": {"planet_contrast_3_10ld": 1.25e-4},
            }
        ),
        encoding="utf-8",
    )
    (run_done / "compute_perf_metrics.json").write_text(
        json.dumps({"run": {"wall_duration_s": 312.4}}),
        encoding="utf-8",
    )
    pub_meta = site_dir / "public" / "ao3k_recent_demo" / "report_meta.json"
    pub_meta.parent.mkdir(parents=True)
    pub_meta.write_text(json.dumps({"slug": "ao3k_recent_demo"}), encoding="utf-8")

    # Active simulation outdir with live compute_phases.tsv
    active_out = work_dir / "ao3k_active_test"
    active_out.mkdir(parents=True)
    now = time.time()
    (active_out / "compute_phases.tsv").write_text(
        f"{now - 20.0:.3f}\tdeploy_bench\tDeploy fused bench\n"
        f"{now - 15.0:.3f}\tclosed_loop_10s\tScience integration\n",
        encoding="utf-8",
    )

    collector = LiveStatusCollector(
        repo_root=repo_root,
        work_dir=work_dir,
        site_dir=site_dir,
    )

    fake_procs = [
        {
            "pid": 1001,
            "ppid": 1,
            "argv": [
                "bash",
                "./scripts/run-ao3k-scexao.sh",
                "--outdir",
                str(active_out),
                "--seeing",
                "0.80",
                "--phys-time",
                "10.0",
                "--predictive",
            ],
            "cmd": (
                f"bash ./scripts/run-ao3k-scexao.sh --outdir {active_out} "
                "--seeing 0.80 --phys-time 10.0 --predictive"
            ),
            "start_epoch": now - 22.0,
        },
        {
            "pid": 1002,
            "ppid": 1001,
            "argv": ["milk-script", "-q", "sim-ao3k-scexao.milk", "--outdir", str(active_out)],
            "cmd": f"milk-script -q sim-ao3k-scexao.milk --outdir {active_out}",
            "start_epoch": now - 21.0,
        },
    ]
    fake_shm = {
        "streams": [
            {"name": "outarraypha", "type": "FLT32", "size": "256 x 256", "cnt0": 4200, "hz": 200.0}
        ],
        "fps_units": [{"name": "csim_htsim", "state": "RUN", "summary": "htsim RUN"}],
        "fps_running_count": 1,
        "fps_total_count": 1,
        "stream_total_count": 12,
        "optical": {"nir_final_sr": 0.855, "vis_final_sr": 0.562, "turb_gain": 1.0},
        "loops": {"stage1": {"loop_on": True, "gain": 0.45, "mult": 0.99}},
        "controllers": {},
        "progress": {"wfstat_enable": True, "wfstat_frames": 10000, "wfstat_ticks": 20000},
    }

    with (
        patch.object(collector, "_scan_processes", return_value=fake_procs),
        patch.object(collector, "_read_proc_env", return_value={"MILK_SHM_DIR": "/dev/shm/fake"}),
        patch.object(collector, "_query_shm_telemetry", return_value=fake_shm),
    ):
        snap = collector.collect()

    assert snap["state"] == "running"
    assert snap["other_active"] == []  # child sim-ao3k-scexao.milk deduplicated
    act = snap["active"]
    assert act["slug"] == "ao3k_active_test"
    assert act["progress"]["science_pct"] == pytest.approx(50.0)
    assert act["progress"]["phys_done_s"] == pytest.approx(5.0)
    assert act["timeline"]["current"]["id"] == "closed_loop_10s"
    assert "H SR 85.5%" in snap["headline"]
    assert len(snap["history"]) == 1
    assert snap["history"][0]["nir"] == pytest.approx(85.5)

    # Verify recent completed runs scanner
    assert len(snap["recent_runs"]) >= 1
    rec = next(r for r in snap["recent_runs"] if r["slug"] == "ao3k_recent_demo")
    assert rec["published"] is True
    assert rec["nir_sr_pct"] == pytest.approx(84.2)
    assert rec["wall_s"] == pytest.approx(312.4)


def test_rtdb_publisher_retry_and_local_mirror(repo_root: Path, tmp_path: Path) -> None:
    _, OAuthTokenProvider, RtdbPublisher, _, _, _ = _import_live_modules(repo_root)

    calls: list[bool] = []

    class FakeTokenProvider(OAuthTokenProvider):
        def get_token(self, *, force_refresh: bool = False) -> str:
            calls.append(force_refresh)
            return "fresh-tok" if force_refresh else "stale-tok"

    class FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    seen_auth: list[str] = []

    def fake_urlopen(req, timeout=8.0):
        auth = req.get_header("Authorization")
        seen_auth.append(auth)
        if auth == "Bearer stale-tok":
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)
        return FakeResp()

    local_json = tmp_path / "live_status.json"
    pub = RtdbPublisher(
        rtdb_url="https://example-rtdb.firebaseio.com",
        token_provider=FakeTokenProvider(),
        local_json=local_json,
    )
    payload = {"schema_version": 1, "state": "idle", "headline": "Idle"}
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        assert pub.publish(payload) is True

    assert calls == [False, True]
    assert seen_auth == ["Bearer stale-tok", "Bearer fresh-tok"]
    assert json.loads(local_json.read_text(encoding="utf-8")) == payload


def test_live_dashboard_page_and_navbar_integration(repo_root: Path, tmp_path: Path) -> None:
    _, _, _, _, _, build_site = _import_live_modules(repo_root)
    report_dir = tmp_path / "demo_live_sim"
    report_dir.mkdir()
    (report_dir / "REPORT.md").write_text("# Demo Simulation\n\nSummary text.\n", encoding="utf-8")
    site_dir = tmp_path / "site"
    build_site(report_dir, site_dir, "demo_live_sim")

    pub = site_dir / "public"
    live_html = (pub / "live" / "index.html").read_text(encoding="utf-8")
    home_html = (pub / "index.html").read_text(encoding="utf-8")
    sim_html = (pub / "demo_live_sim" / "index.html").read_text(encoding="utf-8")

    assert 'id="live-dashboard-root"' in live_html
    assert 'id="live-chart-strehl"' in live_html
    assert 'id="live-chart-hw"' in live_html
    assert 'id="live-recent-table"' in live_html
    assert 'src="../assets/js/live_dashboard.js"' in live_html
    assert 'src="../assets/js/live_badge.js"' in live_html
    assert 'href="../assets/css/live.css"' in live_html
    assert 'data-live-endpoint="https://scexao-og-default-rtdb.firebaseio.com/live_status.json"' in live_html

    assert 'id="home-live-banner"' in home_html
    assert 'id="nav-live-pill"' in home_html
    assert 'href="./live/index.html"' in home_html
    assert 'id="nav-live-pill"' in sim_html
    assert 'href="../live/index.html"' in sim_html

    assert (pub / "assets" / "css" / "live.css").is_file()
    assert (pub / "assets" / "js" / "live_badge.js").is_file()
    dash_js_path = pub / "assets" / "js" / "live_dashboard.js"
    assert dash_js_path.is_file()
    dash_js_txt = dash_js_path.read_text(encoding="utf-8")
    assert "cpu_sockets" in dash_js_txt
    assert "gpu_detected_name" in dash_js_txt

    fb_cfg = json.loads((site_dir / "firebase.json").read_text(encoding="utf-8"))
    assert fb_cfg["database"]["rules"] == "database.rules.json"
    rules = json.loads((site_dir / "database.rules.json").read_text(encoding="utf-8"))
    assert rules["rules"][".read"] is False
    assert rules["rules"][".write"] is False
    assert rules["rules"]["live_status"][".read"] is True
    assert rules["rules"]["live_status"][".write"] is False

    search_js = (pub / "assets" / "js" / "search-index.js").read_text(encoding="utf-8")
    search_items = json.loads(search_js.removeprefix("window.CACAO_SEARCH_INDEX=").rstrip(";\n"))
    assert any(it["path"] == "live/index.html" for it in search_items)

    # Verify CLI --help works cleanly.
    res = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "cacao-live-status.py"), "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_ansi_stream_and_fps_list_parsing(repo_root: Path, tmp_path: Path) -> None:
    LiveStatusCollector, _, _, _, _, _ = _import_live_modules(repo_root)
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    collector = LiveStatusCollector(
        repo_root=repo_root,
        work_dir=tmp_path,
        site_dir=tmp_path / "site",
        milk_bin_dir=fake_bin,
    )

    stream_out = (
        "\x1b[1;36mStream Name                    Type         Size                 Cnt0        \x1b[0m\n"
        "\x1b[2m-----------------------------------------------------------------------------\x1b[0m\n"
        "\x1b[1;32moutarraypha                   \x1b[0m \x1b[1;33mFLT32       \x1b[0m \x1b[1m256 x 256           \x1b[0m \x1b[1;35m1200        \x1b[0m\n"
        "\x1b[1;32mcsim_wfs                      \x1b[0m \x1b[1;33mFLT32       \x1b[0m \x1b[1m64 x 64             \x1b[0m \x1b[1;35m600         \x1b[0m\n"
    )
    fps_line_run = (
        f"\x1b[1;32m{'csim_htsim':<25}\x1b[0m "
        f"\x1b[1;33m{'milk-fpsexec-cacaosim-htsim':<30}\x1b[0m "
        f"\x1b[1;36m{'htsim':<20}\x1b[0m "
        f"{'stopped':<8} {'':>7} "
        f"\x1b[1;32m{'running':<8} {'12345':>7}\x1b[0m P   Optical bench\n"
    )
    fps_line_conf = (
        f"\x1b[1;32m{'mfilt-1':<25}\x1b[0m "
        f"\x1b[1;33m{'cacao-fpsexec-modalfilter':<30}\x1b[0m "
        f"\x1b[1;36m{'mfilt':<20}\x1b[0m "
        f"\x1b[1;32m{'running':<8} {'12346':>7}\x1b[0m "
        f"{'stopped':<8} {'':>7} P   Modal filter\n"
    )
    fps_out = (
        "\x1b[1;36mFPS Name                  Executable                     Cmd Key              CONF             RUN              P   Description\x1b[0m\n"
        "\x1b[2m--------------------------------------------------------------------------------------------------------------------\x1b[0m\n"
        + fps_line_run
        + fps_line_conf
    )

    class FakeProc:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    def fake_run(cmd, **_kwargs):
        exe = Path(cmd[0]).name
        if exe == "milk-stream-list":
            return FakeProc(stream_out)
        if exe == "milk-fps-list":
            return FakeProc(fps_out)
        return FakeProc("ht_sr_ave=0.82\nl1_on=ON\nl1_gain=0.4\n")

    with patch("subprocess.run", side_effect=fake_run):
        res1 = collector._query_shm_telemetry(str(shm_dir), 1000.0)
        assert res1["stream_total_count"] == 2
        assert [s["name"] for s in res1["streams"]] == ["outarraypha", "csim_wfs"]
        assert res1["streams"][0]["cnt0"] == 1200
        assert res1["fps_running_count"] == 1
        assert res1["fps_total_count"] == 2
        assert {u["name"]: u["state"] for u in res1["fps_units"]} == {
            "csim_htsim": "RUN",
            "mfilt-1": "CONF",
        }
        assert res1["optical"]["vis_final_sr"] == pytest.approx(0.82)
        assert res1["loops"]["stage1"]["loop_on"] is True


def test_cpu_topology_multisocket_parsing(repo_root: Path, tmp_path: Path) -> None:
    _import_live_modules(repo_root)
    from live_status.collector import _read_cpu_topology  # noqa: PLC0415

    cpuinfo = tmp_path / "cpuinfo"
    blocks: list[str] = []
    proc_idx = 0
    for sock in (0, 1):
        for core in (0, 1):
            for _thread in (0, 1):
                blocks.append(
                    f"processor\t: {proc_idx}\n"
                    "model name\t: AMD EPYC 9755 128-Core Processor\n"
                    f"physical id\t: {sock}\n"
                    f"core id\t\t: {core}\n"
                )
                proc_idx += 1
    cpuinfo.write_text("\n".join(blocks), encoding="utf-8")
    topo = _read_cpu_topology(cpuinfo)
    assert topo["cpu_model"] == "AMD EPYC 9755 128-Core Processor"
    assert topo["cpu_sockets"] == 2
    assert topo["cpu_cores"] == 4

    # Single-socket fallback without physical id lines.
    fallback = tmp_path / "cpuinfo_fallback"
    fallback.write_text(
        "processor\t: 0\nmodel name\t: Fallback CPU\n\n"
        "processor\t: 1\nmodel name\t: Fallback CPU\n",
        encoding="utf-8",
    )
    topo_fb = _read_cpu_topology(fallback)
    assert topo_fb["cpu_model"] == "Fallback CPU"
    assert topo_fb["cpu_sockets"] == 1
    assert topo_fb["cpu_cores"] == 2


def test_host_telemetry_gpu_fallback_and_ok(repo_root: Path, tmp_path: Path) -> None:
    LiveStatusCollector, _, _, _, _, _ = _import_live_modules(repo_root)
    from live_status.collector import _read_proc_nvidia_gpus  # noqa: PLC0415

    gpus_dir = tmp_path / "gpus"
    gpu_info = gpus_dir / "0000:71:00.0" / "information"
    gpu_info.parent.mkdir(parents=True)
    gpu_info.write_text(
        "Model: \t\t NVIDIA RTX PRO 6000 Blackwell Server Edition\n"
        "GPU Firmware: \t N/A\n",
        encoding="utf-8",
    )
    parsed = _read_proc_nvidia_gpus(gpus_dir)
    assert parsed == [
        {
            "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "firmware": "N/A",
        }
    ]

    collector = LiveStatusCollector(
        repo_root=repo_root,
        work_dir=tmp_path,
        site_dir=tmp_path / "site",
    )

    class FakeSmiRes:
        def __init__(self, rc: int, stdout: str, stderr: str = "") -> None:
            self.returncode = rc
            self.stdout = stdout
            self.stderr = stderr

    # Case A: nvidia-smi fails with "No devices were found" while /proc has GPU info.
    with (
        patch(
            "subprocess.run",
            return_value=FakeSmiRes(6, "No devices were found\n"),
        ),
        patch("live_status.collector._read_proc_nvidia_gpus", return_value=parsed),
    ):
        host_a = collector._collect_host_telemetry()
    assert host_a["gpu"] is None
    assert host_a["gpu_detected_name"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert "No devices were found" in host_a["gpu_error"]
    assert "GPU Firmware: N/A" in host_a["gpu_error"]

    # Case B: nvidia-smi succeeds with valid 8-column CSV.
    csv_line = (
        "NVIDIA RTX PRO 6000 Blackwell Server Edition, "
        "42, 15, 2048, 97887, 51, 145.5, 2100\n"
    )
    with patch("subprocess.run", return_value=FakeSmiRes(0, csv_line)):
        host_b = collector._collect_host_telemetry()
    assert host_b["gpu"]["name"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert host_b["gpu"]["util_pct"] == pytest.approx(42.0)
    assert "gpu_error" not in host_b
    assert "gpu_detected_name" not in host_b


def test_host_telemetry_gpu_cache_and_timeout(repo_root: Path, tmp_path: Path) -> None:
    LiveStatusCollector, _, _, _, _, _ = _import_live_modules(repo_root)
    collector = LiveStatusCollector(
        repo_root=repo_root,
        work_dir=tmp_path,
        site_dir=tmp_path / "site",
    )

    class FakeSmiRes:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    csv_line = (
        "NVIDIA RTX PRO 6000 Blackwell Server Edition, "
        "12, 3, 512, 97887, 30, 61.5, 997\n"
    )
    timeouts: list[float] = []

    def fake_run(_cmd, **kwargs):
        timeouts.append(float(kwargs.get("timeout", 0.0)))
        return FakeSmiRes(csv_line)

    with patch("subprocess.run", side_effect=fake_run) as mock_run:
        first = collector._collect_host_telemetry(min_gpu_poll_s=10.0)
        second = collector._collect_host_telemetry(min_gpu_poll_s=10.0)
        assert mock_run.call_count == 1
        assert len(timeouts) == 1
        assert timeouts[0] >= 5.0
        assert first["gpu"]["name"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        assert second["gpu"] == first["gpu"]

        third = collector._collect_host_telemetry(min_gpu_poll_s=0.0)
        assert mock_run.call_count == 2
        assert third["gpu"] == first["gpu"]

