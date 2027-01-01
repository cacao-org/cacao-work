# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit & integration tests for the web simulation queue, schema, worker, admin CLI, and /run/."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from sim_queue.rtdb import utc_day_str  # noqa: E402
from sim_queue.schema import (  # noqa: E402
    BLOCKED_OPTION_KEYS,
    ValidationError,
    compute_params_hash,
    estimate_runtime_sec,
    export_runner_schema_for_ui,
    sanitize_label,
    validate_job_params,
)
from sim_queue.worker import (  # noqa: E402
    SimQueueWorker,
    extract_headline_metrics,
    parse_channel_deploy_json,
)


def _load_admin_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "sim_queue_admin",
        SCRIPTS_DIR / "sim-queue-admin.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeRtdb:
    """In-memory Firebase RTDB double supporting get/put/patch/delete on slash paths."""

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self.data: dict[str, Any] = copy.deepcopy(initial or {})

    def _parts(self, path: str) -> list[str]:
        return [p for p in path.strip("/").split("/") if p]

    def get(self, path: str, *, shallow: bool = False) -> Any:
        cur: Any = self.data
        for p in self._parts(path):
            if not isinstance(cur, dict) or p not in cur:
                return None
            cur = cur[p]
        if shallow and isinstance(cur, dict):
            return {k: True for k in cur}
        return copy.deepcopy(cur)

    def put(self, path: str, value: Any) -> Any:
        parts = self._parts(path)
        if not parts:
            self.data = copy.deepcopy(value)
            return value
        cur = self.data
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        if value is None:
            cur.pop(parts[-1], None)
        else:
            cur[parts[-1]] = copy.deepcopy(value)
        return value

    def patch(self, path: str, updates: dict[str, Any]) -> Any:
        existing = self.get(path)
        if not isinstance(existing, dict):
            existing = {}
        for k, v in updates.items():
            if v is None:
                existing.pop(k, None)
            else:
                existing[k] = copy.deepcopy(v)
        return self.put(path, existing)

    def delete(self, path: str) -> None:
        parts = self._parts(path)
        if not parts:
            self.data = {}
            return
        cur = self.data
        for p in parts[:-1]:
            if not isinstance(cur, dict) or p not in cur:
                return
            cur = cur[p]
        if isinstance(cur, dict):
            cur.pop(parts[-1], None)


# ── 1. Schema Validation, Tier Caps & Security ─────────────────────────────────


def test_schema_valid_10s_publication_run() -> None:
    norm, argv = validate_job_params(
        {
            "preset": "DEFAULT",
            "seeing": 1.05,
            "star_mag": 8.0,
            "phys_time": 10.0,
            "zenith_deg": 40.0,
            "adc_mode": "retracted",
            "predictive": True,
            "pf_mode": "eof",
            "pf_order": 16,
            "pf_blocksize": 128,
            "petal_ctrl": True,
            "save_telemetry": "speckle",
            "adc_angles": "12.5,-12.5",
        },
        tier="collaborator",
    )
    assert norm["preset"] == "DEFAULT"
    assert norm["phys_time"] == 10.0
    assert norm["predictive"] is True
    assert argv[:2] == ["--preset", "DEFAULT"]
    assert "--seeing" in argv and "1.05" in argv
    assert "--adc-mode" in argv and "retracted" in argv
    assert "--petal-ctrl" in argv
    assert estimate_runtime_sec(norm) >= 120


def test_schema_blocks_all_filesystem_and_dangerous_flags() -> None:
    for bad_key in BLOCKED_OPTION_KEYS:
        with pytest.raises(ValidationError, match="managed by the worker"):
            validate_job_params({bad_key: "/etc/passwd"}, tier="admin")


def test_schema_rejects_shell_injection_and_unknown_flags() -> None:
    with pytest.raises(ValidationError):
        validate_job_params({"adc_angles": "10; rm -rf /"}, tier="admin")
    with pytest.raises(ValidationError):
        validate_job_params({"petal_test_inject": "$(whoami)"}, tier="admin")
    with pytest.raises(ValidationError):
        validate_job_params({"nonexistent_flag": 1}, tier="admin")
    with pytest.raises(ValidationError):
        sanitize_label("bad;label`id`")


def test_schema_enforces_tier_bounds() -> None:
    # Collaborator capped at phys_time <= 30.0 and no truth telemetry
    with pytest.raises(ValidationError):
        validate_job_params({"phys_time": 35.0}, tier="collaborator")
    with pytest.raises(ValidationError):
        validate_job_params({"save_telemetry": "truth"}, tier="collaborator")
    with pytest.raises(ValidationError):
        validate_job_params({"bench_mode": "modular", "phys_time": 10.0}, tier="collaborator")

    # Group tier permits up to 45 s and truth telemetry
    norm, _ = validate_job_params(
        {"phys_time": 45.0, "save_telemetry": "truth"},
        tier="group",
    )
    assert norm["phys_time"] == 45.0
    assert norm["save_telemetry"] == "truth"

    # Hash determinism across key order & code revisions
    h1 = compute_params_hash({"seeing": 0.8, "phys_time": 10.0}, code_rev="cw:abc")
    h2 = compute_params_hash({"phys_time": 10.0, "seeing": 0.8}, code_rev="cw:abc")
    h3 = compute_params_hash({"seeing": 0.8, "phys_time": 10.0}, code_rev="cw:def")
    assert h1 == h2 and h1 != h3

    ui_schema = export_runner_schema_for_ui()
    ui_keys = {o["key"] for o in ui_schema["options"]}
    assert "seeing" in ui_keys and "phys_time" in ui_keys
    assert not (ui_keys & BLOCKED_OPTION_KEYS)


# ── 2. Worker Lifecycle: Queue, Quota, Cache, Yielding, Cancel & 30d Deploy ───


def _make_approved_user(
    uid: str,
    *,
    tier: str = "collaborator",
    daily_quota: int = 5,
    max_queued: int = 1,
    runs_today: int = 0,
) -> dict[str, Any]:
    return {
        "uid": uid,
        "approved": True,
        "tier": tier,
        "email": f"{uid}@naoj.org",
        "name": f"User {uid}",
        "daily_quota": daily_quota,
        "max_queued": max_queued,
        "max_phys_time": 30.0 if tier == "collaborator" else 45.0,
        "active_job_count": 0,
        "runs_today": runs_today,
        "quota_day": utc_day_str(),
    }


def test_worker_end_to_end_execution_and_cache_hit(tmp_path: Path) -> None:
    rtdb = FakeRtdb(
        {
            "users": {"u1": _make_approved_user("u1")},
            "job_requests": {
                "u1": {
                    "req1": {
                        "label": "Seeing 0.9 Test",
                        "params": {"preset": "DEFAULT", "seeing": 0.9, "phys_time": 10.0},
                        "submitted_utc": "2026-11-28T18:00:00Z",
                    }
                }
            },
        }
    )

    sim_calls: list[list[str]] = []

    def fake_sim_runner(
        *,
        job_id: str,
        argv: list[str],
        outdir: Path,
        log_path: Path,
        stop_flag: list[bool],
        on_poll: Any,
    ) -> tuple[int, str]:
        sim_calls.append(list(argv))
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "REPORT.md").write_text("# Fake Report\n", encoding="utf-8")
        (outdir / "ao3k_scexao_metrics.json").write_text(
            json.dumps(
                {
                    "star_and_atmosphere": {"seeing_arcsec_500nm": 0.9, "physical_time_s": 10.0},
                    "psf_metrics": {
                        "nir": {"final": {"strehl_peak": 0.9412}},
                        "vis": {"final": {"strehl_peak": 0.7855}},
                    },
                    "wavefront_metrics": {"locations": {"final": {"quad_total_rms_nm": 54.3}}},
                }
            ),
            encoding="utf-8",
        )
        log_path.write_text("completed cleanly\n", encoding="utf-8")
        return 0, ""

    def fake_deploy(report_dir: Path, slug: str, channel_id: str) -> tuple[str, str, float]:
        assert (report_dir / "REPORT.md").is_file()
        assert channel_id.startswith("run-")
        exp = time.time() + 30 * 86400
        return (
            f"https://scexao-og--{channel_id}-abc123.web.app",
            "2026-12-28T18:05:00Z",
            exp,
        )

    worker = SimQueueWorker(
        repo_root=REPO_ROOT,
        rtdb=rtdb,  # type: ignore[arg-type]
        work_runs_dir=tmp_path / "web_runs",
        idle_grace_s=0.0,
        pause_file=tmp_path / "paused",
        host_busy_fn=lambda: None,
        sim_runner_fn=fake_sim_runner,
        channel_deploy_fn=fake_deploy,
    )

    state = worker.step([False])
    assert state == "completed_job"
    assert len(sim_calls) == 1
    assert "--seeing" in sim_calls[0] and "0.9" in sim_calls[0]
    assert rtdb.get("job_requests/u1/req1") is None

    jobs = rtdb.get("jobs")
    assert isinstance(jobs, dict) and len(jobs) == 1
    job = next(iter(jobs.values()))
    assert job["status"] == "completed"
    assert job["cache_hit"] is False
    assert job["report_url"].startswith("https://scexao-og--run-")
    assert job["report_url"].endswith("/index.html")
    assert job["expires_at"] == "2026-12-28T18:05:00Z"
    assert job["metrics"]["nir_strehl"] == 0.9412
    assert rtdb.get("users/u1/active_job_count") == 0
    assert rtdb.get("users/u1/runs_today") == 1

    # Submitting identical parameters hits deduplication cache with 0 GPU runs & 0 extra quota!
    rtdb.put(
        "job_requests/u1/req2",
        {
            "label": "Duplicate Seeing 0.9",
            "params": {"preset": "DEFAULT", "seeing": 0.9, "phys_time": 10.0},
            "submitted_utc": "2026-11-28T18:10:00Z",
        },
    )
    state2 = worker.step([False])
    assert state2 == "idle"
    assert len(sim_calls) == 1  # no second simulation executed
    assert rtdb.get("users/u1/runs_today") == 1  # quota not charged
    jobs2 = rtdb.get("jobs")
    assert len(jobs2) == 2
    cached_job = [j for j in jobs2.values() if j["req_id"] == "req2"][0]
    assert cached_job["status"] == "completed"
    assert cached_job["cache_hit"] is True
    assert cached_job["report_url"] == job["report_url"]


def test_worker_yielding_pause_quota_and_cancel(tmp_path: Path) -> None:
    rtdb = FakeRtdb(
        {
            "users": {
                "u_lim": _make_approved_user("u_lim", daily_quota=1, max_queued=1, runs_today=1),
                "u_ok": _make_approved_user("u_ok", daily_quota=5, max_queued=1, runs_today=0),
            },
            "job_requests": {
                "u_lim": {
                    "r1": {
                        "label": "Over Quota",
                        "params": {"seeing": 0.7, "phys_time": 10.0},
                        "submitted_utc": "2026-11-28T18:00:00Z",
                    }
                },
                "u_ok": {
                    "r2": {
                        "label": "Valid Queued Job",
                        "params": {"seeing": 1.1, "phys_time": 10.0},
                        "submitted_utc": "2026-11-28T18:00:01Z",
                    }
                },
            },
        }
    )

    busy_flag = ["Local run active on scexaoda"]
    ran = []

    worker = SimQueueWorker(
        repo_root=REPO_ROOT,
        rtdb=rtdb,  # type: ignore[arg-type]
        work_runs_dir=tmp_path / "web_runs",
        idle_grace_s=60.0,
        pause_file=tmp_path / "paused",
        host_busy_fn=lambda: busy_flag[0],
        sim_runner_fn=lambda **kw: (ran.append(kw["job_id"]) or (0, "")),
        channel_deploy_fn=lambda *a: ("https://example.web.app", "", None),
    )

    # First step ingests both, rejects u_lim, queues u_ok, and yields because host is busy.
    st = worker.step([False])
    assert st == "yielding"
    assert not ran
    jobs = rtdb.get("jobs")
    by_req = {j["req_id"]: j for j in jobs.values()}
    assert by_req["r1"]["status"] == "rejected"
    assert "Daily simulation quota" in by_req["r1"]["error"]
    assert by_req["r2"]["status"] == "queued"
    assert rtdb.get("users/u_ok/runs_today") == 1
    assert rtdb.get("users/u_ok/active_job_count") == 1

    # User cancels their queued job -> refunded quota + active_job_count back to 0!
    jid = by_req["r2"]["job_id"]
    rtdb.put(f"cancel_requests/u_ok/{jid}", {"requested_utc": "2026-11-28T18:01:00Z"})
    worker.process_cancel_requests()
    assert rtdb.get(f"jobs/{jid}/status") == "cancelled"
    assert rtdb.get("users/u_ok/runs_today") == 0
    assert rtdb.get("users/u_ok/active_job_count") == 0

    # Local pause file pauses worker cleanly.
    (tmp_path / "paused").write_text("maintenance\n", encoding="utf-8")
    assert worker.step([False]) == "paused"
    assert rtdb.get("worker_status/state") == "paused"


def test_parse_channel_deploy_json_and_metrics(tmp_path: Path) -> None:
    sample = json.dumps(
        {
            "status": "success",
            "result": {
                "scexao-og": {
                    "url": "https://scexao-og--run-j123-xyz.web.app",
                    "expireTime": "2026-12-28T18:00:00Z",
                }
            },
        }
    )
    url, exp_iso, exp_epoch = parse_channel_deploy_json("noise header\n" + sample, "scexao-og")
    assert url == "https://scexao-og--run-j123-xyz.web.app"
    assert exp_iso == "2026-12-28T18:00:00Z"
    assert exp_epoch is not None and exp_epoch > 1700000000

    (tmp_path / "ao3k_scexao_metrics.json").write_text(
        json.dumps(
            {
                "psf_metrics": {"nir": {"final": {"strehl_peak": 0.91}}},
                "wavefront_metrics": {"locations": {"final": {"quad_total_rms_nm": 61.2}}},
            }
        ),
        encoding="utf-8",
    )
    m = extract_headline_metrics(tmp_path)
    assert m["nir_strehl"] == 0.91
    assert m["final_wfe_nm"] == 61.2


# ── 3. Admin CLI & Web Builder Integration ─────────────────────────────────────


def test_admin_cli_approve_revoke_pause_resume(tmp_path: Path) -> None:
    admin = _load_admin_module()
    rtdb = FakeRtdb(
        {
            "access_requests": {
                "uid_alice": {
                    "email": "alice@naoj.org",
                    "name": "Alice AO",
                    "affiliation": "Subaru",
                    "requested_utc": "2026-11-28T18:00:00Z",
                }
            }
        }
    )
    pf = tmp_path / "paused"
    assert admin.main(["--pause-file", str(pf), "requests"], rtdb=rtdb) == 0
    assert (
        admin.main(
            ["--pause-file", str(pf), "approve", "alice@naoj.org", "--tier", "group"],
            rtdb=rtdb,
        )
        == 0
    )
    assert rtdb.get("access_requests/uid_alice") is None
    u = rtdb.get("users/uid_alice")
    assert u["approved"] is True
    assert u["tier"] == "group"
    assert u["daily_quota"] == 15
    assert u["max_queued"] == 2

    assert admin.main(["--pause-file", str(pf), "revoke", "alice@naoj.org"], rtdb=rtdb) == 0
    assert rtdb.get("users/uid_alice/approved") is False

    assert admin.main(["--pause-file", str(pf), "pause", "--reason", "test"], rtdb=rtdb) == 0
    assert pf.exists()
    assert rtdb.get("worker_control/paused") is True

    assert admin.main(["--pause-file", str(pf), "resume"], rtdb=rtdb) == 0
    assert not pf.exists()
    assert rtdb.get("worker_control/paused") is False


def test_builder_stages_runner_page_and_rtdb_rules(tmp_path: Path) -> None:
    from report_site.builder import write_root_indices_and_firebase

    site_dir = tmp_path / "site"
    write_root_indices_and_firebase(site_dir, project_id="scexao-og", site_id="scexao-og")

    run_html = (site_dir / "public" / "run" / "index.html").read_text(encoding="utf-8")
    assert "sim-runner-root" in run_html
    assert "btn-signin-google" in run_html
    assert "btn-signin-github" in run_html
    assert "firebase-auth-compat.js" in run_html
    assert "runner-schema-data" in run_html
    assert "14-day" in run_html

    index_html = (site_dir / "public" / "index.html").read_text(encoding="utf-8")
    assert "run/index.html" in index_html

    rules = json.loads((site_dir / "database.rules.json").read_text(encoding="utf-8"))["rules"]
    assert rules["live_status"] == {".read": True, ".write": False}
    assert rules["worker_status"] == {".read": True, ".write": False}
    assert "users" in rules and "$uid" in rules["users"]
    assert "access_requests" in rules and "job_requests" in rules
    assert "cancel_requests" in rules and "jobs" in rules
    assert rules["jobs"][".write"] is False
    assert (site_dir / "public" / "assets" / "css" / "runner.css").is_file()
    assert (site_dir / "public" / "assets" / "js" / "sim_runner.js").is_file()


def test_schema_validates_all_staged_default_presets() -> None:
    """Every staged DEFAULT* preset run_options.json must pass collaborator validation."""
    repo_root = Path(__file__).resolve().parents[1]
    work = repo_root / "_work"
    checked = 0
    for slug in (
        "ao3k_scexao_2stage_fourier_rnull_mopt",
        "default-bright",
        "default-slow",
        "default-bright-slow",
        "default-faint",
    ):
        ropts_p = work / slug / "run_options.json"
        if not ropts_p.is_file():
            continue
        raw_opts = json.loads(ropts_p.read_text(encoding="utf-8")).get("options") or {}
        safe_opts = {
            k: v
            for k, v in raw_opts.items()
            if k not in BLOCKED_OPTION_KEYS and v is not None and v != ""
        }
        from sim_queue.schema import OPTION_INDEX

        sub = {k: v for k, v in safe_opts.items() if k in OPTION_INDEX}
        norm, argv = validate_job_params(sub, tier="collaborator")
        assert norm["phys_time"] <= 30.0
        assert len(argv) > 10
        checked += 1
    assert checked >= 1

