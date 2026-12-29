#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""scexaoda simulation queue worker daemon with lab-priority yielding & 14d preview deploy."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
from typing import Any, Callable

from live_status.collector import LiveStatusCollector
from report_site.builder import build_site

from .rtdb import RtdbClient, get_tier_policy, iso_utc, utc_day_str
from .schema import (
    ValidationError,
    compute_params_hash,
    estimate_runtime_sec,
    sanitize_label,
    slugify_label,
    validate_job_params,
)

DEFAULT_PAUSE_FILE = Path.home() / ".config" / "cacao-sim-worker" / "paused"


def find_firebase_bin() -> str | None:
    """Locate the Firebase CLI binary."""
    env_bin = os.environ.get("FIREBASE_BIN", "").strip()
    if env_bin and os.access(env_bin, os.X_OK):
        return env_bin
    found = shutil.which("firebase")
    if found:
        return found
    cand = Path.home() / ".local" / "bin" / "firebase"
    if cand.is_file() and os.access(cand, os.X_OK):
        return str(cand)
    return None


def compute_stack_git_rev(repo_root: Path) -> str:
    """Return compact combined git HEAD revision across the 6 core AO stack repos."""
    parent = repo_root.parent
    repos = [
        ("cw", repo_root),
        ("cs", parent / "cacaosim"),
        ("ca", parent / "cacao"),
        ("mk", parent / "milk"),
        ("ml", parent / "milk-mltools"),
        ("at", parent / "AtmosphericTurbulenceSimul"),
    ]
    parts: list[str] = []
    for tag, rdir in repos:
        if not (rdir / ".git").exists():
            continue
        try:
            res = subprocess.run(
                ["git", "-C", str(rdir), "rev-parse", "--short=8", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            sha = res.stdout.strip()
            if res.returncode == 0 and sha:
                parts.append(f"{tag}:{sha}")
        except (OSError, subprocess.SubprocessError):
            pass
    return ",".join(parts) or "unknown"


def _parse_iso_epoch(raw: str | None) -> float | None:
    if not raw:
        return None
    text = str(raw).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def extract_headline_metrics(report_dir: Path) -> dict[str, Any]:
    """Extract compact headline metrics from ao3k_scexao_metrics.json for the job table."""
    mpath = report_dir / "ao3k_scexao_metrics.json"
    if not mpath.is_file():
        return {}
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    psf = data.get("psf_metrics") if isinstance(data.get("psf_metrics"), dict) else {}
    wf = data.get("wavefront_metrics") if isinstance(data.get("wavefront_metrics"), dict) else {}
    sa = (
        data.get("star_and_atmosphere")
        if isinstance(data.get("star_and_atmosphere"), dict)
        else {}
    )
    nir_final = (
        psf.get("nir", {}).get("final", {})
        if isinstance(psf.get("nir"), dict)
        else {}
    )
    vis_final = (
        psf.get("vis", {}).get("final", {})
        if isinstance(psf.get("vis"), dict)
        else {}
    )
    locs = wf.get("locations") if isinstance(wf.get("locations"), dict) else {}
    wf_final = locs.get("final") if isinstance(locs.get("final"), dict) else {}

    out: dict[str, Any] = {}
    if isinstance(nir_final, dict) and nir_final.get("strehl_peak") is not None:
        out["nir_strehl"] = round(float(nir_final["strehl_peak"]), 4)
    if isinstance(vis_final, dict) and vis_final.get("strehl_peak") is not None:
        out["vis_strehl"] = round(float(vis_final["strehl_peak"]), 4)
    if isinstance(wf_final, dict) and wf_final.get("quad_total_rms_nm") is not None:
        out["final_wfe_nm"] = round(float(wf_final["quad_total_rms_nm"]), 2)
    if sa.get("seeing_arcsec_500nm") is not None:
        out["seeing_arcsec"] = round(float(sa["seeing_arcsec_500nm"]), 3)
    if sa.get("physical_time_s") is not None:
        out["phys_time_s"] = round(float(sa["physical_time_s"]), 2)
    return out


def parse_channel_deploy_json(raw_stdout: str, site_id: str) -> tuple[str, str, float | None]:
    """Parse `firebase hosting:channel:deploy --json` output -> (url, expire_iso, expire_epoch)."""
    text = raw_stdout.strip()
    start = text.find("{")
    if start < 0:
        raise RuntimeError(f"No JSON found in firebase channel deploy output: {text[:300]}")
    data = json.loads(text[start:])
    if isinstance(data, dict) and data.get("status") == "error":
        raise RuntimeError(f"Firebase channel deploy error: {data.get('error')}")
    result = data.get("result") if isinstance(data, dict) else None
    entry: dict[str, Any] | None = None
    if isinstance(result, dict):
        if site_id in result and isinstance(result[site_id], dict):
            entry = result[site_id]
        elif "url" in result:
            entry = result
        else:
            for val in result.values():
                if isinstance(val, dict) and "url" in val:
                    entry = val
                    break
    if not isinstance(entry, dict) or not entry.get("url"):
        raise RuntimeError(f"Unexpected firebase channel deploy payload: {text[:300]}")
    url = str(entry["url"]).rstrip("/")
    exp_iso = str(entry.get("expireTime") or "")
    exp_epoch = _parse_iso_epoch(exp_iso)
    return url, exp_iso, exp_epoch


def read_log_tail(log_path: Path, max_lines: int = 40, max_chars: int = 3000) -> str:
    """Return the last N lines of a simulation log file for error diagnostics."""
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    tail = "\n".join(lines[-max_lines:])
    if len(tail) > max_chars:
        tail = tail[-max_chars:]
    return tail


class SimQueueWorker:
    """Pull-based simulation queue worker executing validated jobs on scexaoda."""

    def __init__(
        self,
        *,
        repo_root: Path,
        rtdb: RtdbClient,
        work_runs_dir: Path | None = None,
        firebase_project: str = "scexao-og",
        firebase_site: str = "scexao-og",
        channel_expires: str = "14d",
        idle_grace_s: float = 60.0,
        max_wall_sec: float = 2400.0,
        poll_interval_s: float = 4.0,
        local_retention_days: int = 60,
        rtdb_job_retention_days: int = 60,
        pause_file: Path = DEFAULT_PAUSE_FILE,
        rm_cache_dir: Path | None = None,
        host_busy_fn: Callable[[], str | None] | None = None,
        sim_runner_fn: Callable[..., tuple[int, str]] | None = None,
        channel_deploy_fn: Callable[[Path, str, str], tuple[str, str, float | None]] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.rtdb = rtdb
        self.work_runs_dir = (work_runs_dir or (self.repo_root / "_work" / "_web_runs")).resolve()
        self.firebase_project = firebase_project
        self.firebase_site = firebase_site
        self.channel_expires = channel_expires
        self.idle_grace_s = max(0.0, float(idle_grace_s))
        self.max_wall_sec = max(30.0, float(max_wall_sec))
        self.poll_interval_s = max(0.5, float(poll_interval_s))
        self.local_retention_days = max(1, int(local_retention_days))
        self.rtdb_job_retention_days = max(1, int(rtdb_job_retention_days))
        self.pause_file = pause_file
        self.rm_cache_dir = rm_cache_dir.resolve() if rm_cache_dir else None

        self._host_busy_fn = host_busy_fn or self._default_host_busy_reason
        self._sim_runner_fn = sim_runner_fn or self._default_run_simulation
        self._channel_deploy_fn = channel_deploy_fn or self._default_deploy_channel

        self._collector = LiveStatusCollector(
            repo_root=self.repo_root,
            work_dir=self.repo_root / "_work",
            site_dir=self.repo_root / "_work" / "_web_site",
        )
        self._last_external_busy_mono: float = 0.0
        self._last_prune_epoch: float = 0.0
        self._active_job_id: str | None = None
        self._active_proc: subprocess.Popen[Any] | None = None
        self.hostname = socket.gethostname()
        self.code_rev = compute_stack_git_rev(self.repo_root)

    def _log(self, msg: str) -> None:
        print(f"[cacao-sim-worker] {msg}", flush=True)

    def _default_host_busy_reason(self) -> str | None:
        """Return a reason string if another AO simulation or live bench is running on host."""
        try:
            snap = self._collector.collect(active_interval_s=2.0, idle_interval_s=15.0)
        except Exception as exc:  # noqa: BLE001
            self._log(f"Warning: LiveStatusCollector check failed: {exc}")
            return None
        state = str(snap.get("state") or "idle")
        if state in ("running", "live_bench"):
            headline = str(snap.get("headline") or state)
            return f"Yielding to active local job on {self.hostname}: {headline}"
        return None

    def is_paused(self) -> tuple[bool, str]:
        """Check local pause file and RTDB /worker_control/paused flag."""
        if self.pause_file.exists():
            return True, f"Paused locally ({self.pause_file})"
        try:
            ctrl = self.rtdb.get("worker_control")
            if isinstance(ctrl, dict) and bool(ctrl.get("paused")):
                reason = str(ctrl.get("reason") or "Paused via admin control")
                return True, reason
        except Exception:  # noqa: BLE001
            pass
        return False, ""

    def recover_orphaned_jobs(self) -> int:
        """Mark any jobs left in running/publishing state from a prior crash as failed."""
        jobs = self.rtdb.get("jobs")
        if not isinstance(jobs, dict):
            return 0
        recovered = 0
        affected_uids: set[str] = set()
        now_e = time.time()
        now_s = iso_utc(now_e)
        for jid, jdata in jobs.items():
            if not isinstance(jdata, dict):
                continue
            st = str(jdata.get("status") or "")
            if st in ("running", "publishing"):
                self.rtdb.patch(
                    f"jobs/{jid}",
                    {
                        "status": "failed",
                        "error": "Worker daemon restarted while job was in progress",
                        "completed_epoch": now_e,
                        "completed_utc": now_s,
                    },
                )
                uid = str(jdata.get("uid") or "")
                if uid:
                    affected_uids.add(uid)
                recovered += 1
        for uid in affected_uids:
            self.reconcile_user_active_count(uid)
        if recovered:
            self._log(f"Recovered {recovered} orphaned job(s) from previous worker session")
        return recovered

    def reconcile_user_active_count(self, uid: str) -> int:
        """Recompute /users/<uid>/active_job_count accurately from /jobs."""
        jobs = self.rtdb.get("jobs")
        count = 0
        if isinstance(jobs, dict):
            for jdata in jobs.values():
                if not isinstance(jdata, dict):
                    continue
                if str(jdata.get("uid") or "") != uid:
                    continue
                if str(jdata.get("status") or "") in ("queued", "running", "publishing"):
                    count += 1
        user = self.rtdb.get(f"users/{uid}")
        if isinstance(user, dict):
            self.rtdb.patch(f"users/{uid}", {"active_job_count": count})
        return count

    def _normalize_user_quota(self, uid: str, user: dict[str, Any], today: str) -> dict[str, Any]:
        tier = str(user.get("tier") or "collaborator").lower()
        pol = get_tier_policy(tier)
        runs_today = int(user.get("runs_today") or 0)
        quota_day = str(user.get("quota_day") or "")
        if quota_day != today:
            runs_today = 0
            self.rtdb.patch(
                f"users/{uid}",
                {"runs_today": 0, "quota_day": today},
            )
            user = dict(user)
            user["runs_today"] = 0
            user["quota_day"] = today
        user.setdefault("tier", tier)
        user.setdefault("daily_quota", pol["daily_quota"])
        user.setdefault("max_queued", pol["max_queued"])
        user.setdefault("max_phys_time", pol["max_phys_time"])
        user.setdefault("active_job_count", 0)
        return user

    def _make_job_id(self) -> str:
        stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        suffix = uuid.uuid4().hex[:6]
        return f"j{stamp}_{suffix}"

    def ingest_requests(self) -> int:
        """Pull new entries from /job_requests, validate, check cache/quotas, and enqueue."""
        raw_reqs = self.rtdb.get("job_requests")
        if not isinstance(raw_reqs, dict):
            return 0

        self.code_rev = compute_stack_git_rev(self.repo_root)
        today = utc_day_str()
        processed = 0

        for uid, user_reqs in list(raw_reqs.items()):
            if not isinstance(user_reqs, dict):
                continue
            user = self.rtdb.get(f"users/{uid}")
            for req_id, req_data in sorted(user_reqs.items()):
                processed += 1
                req_path = f"job_requests/{uid}/{req_id}"
                try:
                    self._process_single_request(
                        uid=str(uid),
                        req_id=str(req_id),
                        req_data=req_data,
                        user=user if isinstance(user, dict) else None,
                        today=today,
                    )
                    # Refresh user snapshot for subsequent requests from same uid
                    user = self.rtdb.get(f"users/{uid}")
                except Exception as exc:  # noqa: BLE001
                    self._log(f"Unexpected error ingesting {req_path}: {exc}")
                finally:
                    try:
                        self.rtdb.delete(req_path)
                    except Exception as exc:  # noqa: BLE001
                        self._log(f"Warning: failed to delete {req_path}: {exc}")
        return processed

    def _process_single_request(
        self,
        *,
        uid: str,
        req_id: str,
        req_data: Any,
        user: dict[str, Any] | None,
        today: str,
    ) -> None:
        now_e = time.time()
        now_s = iso_utc(now_e)
        job_id = self._make_job_id()

        if not isinstance(user, dict) or not bool(user.get("approved")):
            self._log(f"Dropping unapproved request {uid}/{req_id}")
            return

        user = self._normalize_user_quota(uid, user, today)
        tier = str(user.get("tier") or "collaborator").lower()
        pol = get_tier_policy(tier)
        daily_quota = int(user.get("daily_quota") or pol["daily_quota"])
        max_queued = int(user.get("max_queued") or pol["max_queued"])
        max_phys_override = (
            float(user["max_phys_time"]) if user.get("max_phys_time") is not None else None
        )
        active_count = self.reconcile_user_active_count(uid)
        runs_today = int(user.get("runs_today") or 0)

        def reject(reason: str, label_val: str = "Rejected Request") -> None:
            self._log(f"Rejected {uid}/{req_id}: {reason}")
            self.rtdb.put(
                f"jobs/{job_id}",
                {
                    "job_id": job_id,
                    "req_id": req_id,
                    "uid": uid,
                    "user_email": str(user.get("email") or ""),
                    "user_name": str(user.get("name") or ""),
                    "tier": tier,
                    "label": label_val,
                    "status": "rejected",
                    "error": reason,
                    "created_epoch": now_e,
                    "created_utc": now_s,
                    "completed_epoch": now_e,
                    "completed_utc": now_s,
                },
            )

        if not isinstance(req_data, dict):
            reject("Malformed request payload (expected JSON object)")
            return

        try:
            label = sanitize_label(req_data.get("label"))
        except ValidationError as exc:
            reject(str(exc))
            return

        notes = str(req_data.get("notes") or "").strip()[:280]
        force_fresh = bool(req_data.get("force_fresh"))

        try:
            norm_params, argv = validate_job_params(
                req_data.get("params") or {},
                tier=tier,
                max_phys_time_override=max_phys_override,
            )
        except ValidationError as exc:
            reject(str(exc), label_val=label)
            return

        params_hash = compute_params_hash(norm_params, code_rev=self.code_rev)
        est_sec = estimate_runtime_sec(norm_params)

        # Check deduplication cache BEFORE charging quota!
        if not force_fresh:
            cached = self.rtdb.get(f"cache/{params_hash}")
            if isinstance(cached, dict) and cached.get("report_url"):
                exp_epoch = float(cached.get("expires_epoch") or 0.0)
                if exp_epoch == 0.0 or exp_epoch > (now_e + 3600.0):
                    self._log(
                        f"Cache hit for {uid}/{req_id} -> {cached.get('job_id')} "
                        f"(hash={params_hash})"
                    )
                    self.rtdb.put(
                        f"jobs/{job_id}",
                        {
                            "job_id": job_id,
                            "req_id": req_id,
                            "uid": uid,
                            "user_email": str(user.get("email") or ""),
                            "user_name": str(user.get("name") or ""),
                            "tier": tier,
                            "priority": pol["priority"],
                            "label": label,
                            "notes": notes,
                            "params": norm_params,
                            "argv": argv,
                            "params_hash": params_hash,
                            "code_rev": self.code_rev,
                            "estimated_sec": 0,
                            "wall_sec": 0.0,
                            "status": "completed",
                            "cache_hit": True,
                            "cached_from_job_id": str(cached.get("job_id") or ""),
                            "report_url": str(cached["report_url"]),
                            "channel_id": str(cached.get("channel_id") or ""),
                            "channel_url": str(cached.get("channel_url") or ""),
                            "expires_at": str(cached.get("expires_at") or ""),
                            "expires_epoch": exp_epoch,
                            "metrics": cached.get("metrics") or {},
                            "created_epoch": now_e,
                            "created_utc": now_s,
                            "completed_epoch": now_e,
                            "completed_utc": now_s,
                        },
                    )
                    return

        # Enforce active-job and daily quotas for actual GPU execution.
        if tier != "admin":
            if active_count >= max_queued:
                reject(
                    f"Active/queued job limit reached ({active_count}/{max_queued} for "
                    f"tier '{tier}'). Wait for your current job or cancel it first.",
                    label_val=label,
                )
                return
            if runs_today >= daily_quota:
                reject(
                    f"Daily simulation quota reached ({runs_today}/{daily_quota} runs "
                    f"on {today} UTC for tier '{tier}').",
                    label_val=label,
                )
                return

        job_record = {
            "job_id": job_id,
            "req_id": req_id,
            "uid": uid,
            "user_email": str(user.get("email") or ""),
            "user_name": str(user.get("name") or ""),
            "tier": tier,
            "priority": pol["priority"],
            "label": label,
            "notes": notes,
            "params": norm_params,
            "argv": argv,
            "params_hash": params_hash,
            "code_rev": self.code_rev,
            "estimated_sec": est_sec,
            "status": "queued",
            "cache_hit": False,
            "created_epoch": now_e,
            "created_utc": now_s,
        }
        self.rtdb.put(f"jobs/{job_id}", job_record)
        self.rtdb.patch(
            f"users/{uid}",
            {
                "active_job_count": active_count + 1,
                "runs_today": runs_today + 1,
                "quota_day": today,
                "last_job_id": job_id,
                "last_job_utc": now_s,
            },
        )
        self._log(
            f"Queued {job_id} for {user.get('email') or uid} "
            f"(tier={tier}, est={est_sec}s, label={label!r})"
        )

    def process_cancel_requests(self) -> list[str]:
        """Process /cancel_requests/<uid>/<job_id>; return list of running job_ids to abort."""
        raw = self.rtdb.get("cancel_requests")
        if not isinstance(raw, dict):
            return []
        running_to_abort: list[str] = []
        now_e = time.time()
        now_s = iso_utc(now_e)
        today = utc_day_str(now_e)

        for req_uid, jobs_map in list(raw.items()):
            if not isinstance(jobs_map, dict):
                continue
            req_user = self.rtdb.get(f"users/{req_uid}")
            is_admin = bool(
                isinstance(req_user, dict)
                and req_user.get("approved")
                and str(req_user.get("tier") or "").lower() == "admin"
            )
            for jid in list(jobs_map.keys()):
                cpath = f"cancel_requests/{req_uid}/{jid}"
                try:
                    job = self.rtdb.get(f"jobs/{jid}")
                    if not isinstance(job, dict):
                        continue
                    owner_uid = str(job.get("uid") or "")
                    if not is_admin and str(req_uid) != owner_uid:
                        continue
                    st = str(job.get("status") or "")
                    if st == "queued":
                        self.rtdb.patch(
                            f"jobs/{jid}",
                            {
                                "status": "cancelled",
                                "error": "Cancelled before execution started",
                                "completed_epoch": now_e,
                                "completed_utc": now_s,
                            },
                        )
                        if owner_uid:
                            self.reconcile_user_active_count(owner_uid)
                            # Refund daily quota if cancelled on same UTC day before start
                            ouser = self.rtdb.get(f"users/{owner_uid}")
                            if isinstance(ouser, dict) and ouser.get("quota_day") == today:
                                prev_r = int(ouser.get("runs_today") or 0)
                                self.rtdb.patch(
                                    f"users/{owner_uid}",
                                    {"runs_today": max(0, prev_r - 1)},
                                )
                        self._log(f"Cancelled queued job {jid}")
                    elif st == "running":
                        running_to_abort.append(str(jid))
                finally:
                    try:
                        self.rtdb.delete(cpath)
                    except Exception:  # noqa: BLE001
                        pass
        return running_to_abort

    def select_next_queued_job(self) -> dict[str, Any] | None:
        """Select highest-priority FIFO queued job from /jobs."""
        jobs = self.rtdb.get("jobs")
        if not isinstance(jobs, dict):
            return None
        queued: list[dict[str, Any]] = []
        for jid, jdata in jobs.items():
            if not isinstance(jdata, dict):
                continue
            if str(jdata.get("status") or "") == "queued":
                rec = dict(jdata)
                rec.setdefault("job_id", jid)
                queued.append(rec)
        if not queued:
            return None
        queued.sort(
            key=lambda j: (
                int(j.get("priority") if j.get("priority") is not None else 10),
                float(j.get("created_epoch") or 0.0),
                str(j.get("job_id") or ""),
            )
        )
        return queued[0]

    def count_queued_jobs(self) -> int:
        """Return number of currently queued jobs."""
        jobs = self.rtdb.get("jobs")
        if not isinstance(jobs, dict):
            return 0
        return sum(
            1
            for j in jobs.values()
            if isinstance(j, dict) and str(j.get("status") or "") == "queued"
        )

    def publish_worker_status(
        self,
        *,
        state: str,
        note: str = "",
        active_job: dict[str, Any] | None = None,
        queue_depth: int | None = None,
    ) -> None:
        """Publish worker daemon heartbeat & state to /worker_status."""
        now_e = time.time()
        qdepth = self.count_queued_jobs() if queue_depth is None else queue_depth
        payload: dict[str, Any] = {
            "online": True,
            "state": state,
            "note": note,
            "host": self.hostname,
            "code_rev": self.code_rev,
            "queue_depth": qdepth,
            "channel_expires": self.channel_expires,
            "updated_epoch": now_e,
            "updated_utc": iso_utc(now_e),
        }
        if active_job is not None:
            payload["active_job_id"] = str(active_job.get("job_id") or "")
            payload["active_label"] = str(active_job.get("label") or "")
        try:
            self.rtdb.put("worker_status", payload)
        except Exception as exc:  # noqa: BLE001
            self._log(f"Warning: failed to publish /worker_status: {exc}")

    def _default_run_simulation(
        self,
        *,
        job_id: str,
        argv: list[str],
        outdir: Path,
        log_path: Path,
        stop_flag: list[bool],
        on_poll: Callable[[], bool],
    ) -> tuple[int, str]:
        """Run ./scripts/run-ao3k-scexao.sh with argv (shell=False) and hard timeout."""
        runner = self.repo_root / "scripts" / "run-ao3k-scexao.sh"
        cmd = [str(runner), *argv, "--outdir", str(outdir)]
        if self.rm_cache_dir and self.rm_cache_dir.is_dir():
            cmd.extend(["--load-rm", str(self.rm_cache_dir)])

        outdir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["CACAO_WEB_JOB_ID"] = job_id

        t0 = time.monotonic()
        with log_path.open("wb") as log_fh:
            log_fh.write(
                f"# job_id={job_id}\n# started_utc={iso_utc()}\n"
                f"# cmd={' '.join(cmd)}\n\n".encode("utf-8")
            )
            log_fh.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self._active_proc = proc
            abort_reason = ""
            try:
                while True:
                    rc = proc.poll()
                    if rc is not None:
                        return rc, abort_reason
                    if stop_flag[0]:
                        abort_reason = "Worker shutting down"
                        break
                    if (time.monotonic() - t0) > self.max_wall_sec:
                        abort_reason = (
                            f"Exceeded hard wall-clock limit ({int(self.max_wall_sec)} s)"
                        )
                        break
                    if on_poll():
                        abort_reason = "Cancelled by user or admin while running"
                        break
                    time.sleep(2.0)

                # Terminate the whole process group cleanly, then escalate if needed.
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=12.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=5.0)
                return proc.returncode if proc.returncode is not None else -15, abort_reason
            finally:
                self._active_proc = None

    def _default_deploy_channel(
        self,
        report_dir: Path,
        slug: str,
        channel_id: str,
    ) -> tuple[str, str, float | None]:
        """Build self-contained HTML report and deploy to a 14-day Firebase preview channel."""
        fb_bin = find_firebase_bin()
        if not fb_bin:
            raise RuntimeError(
                "Firebase CLI not found (checked FIREBASE_BIN, PATH, ~/.local/bin/firebase)"
            )
        channel_site_dir = report_dir / "_channel_site"
        if channel_site_dir.exists():
            shutil.rmtree(channel_site_dir)
        try:
            build_site(
                report_dir=report_dir,
                site_dir=channel_site_dir,
                slug=slug,
                project_id=self.firebase_project,
                site_id=self.firebase_site,
                include_fits=False,
                optimize_media=True,
            )
            cmd = [
                fb_bin,
                "hosting:channel:deploy",
                channel_id,
                "--project",
                self.firebase_project,
                "--expires",
                self.channel_expires,
                "--no-authorized-domains",
                "--json",
                "--non-interactive",
            ]
            res = subprocess.run(
                cmd,
                cwd=str(channel_site_dir),
                capture_output=True,
                text=True,
                timeout=300.0,
                check=False,
            )
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()[-400:]
                raise RuntimeError(
                    f"firebase hosting:channel:deploy failed (rc={res.returncode}): {detail}"
                )
            return parse_channel_deploy_json(res.stdout, self.firebase_site)
        finally:
            if channel_site_dir.exists():
                shutil.rmtree(channel_site_dir, ignore_errors=True)

    def execute_job(self, job: dict[str, Any], stop_flag: list[bool]) -> str:
        """Execute a single queued job end-to-end and return final status."""
        job_id = str(job["job_id"])
        uid = str(job.get("uid") or "")
        label = str(job.get("label") or job_id)
        argv = [str(x) for x in (job.get("argv") or [])]
        params_hash = str(job.get("params_hash") or "")
        slug = f"{slugify_label(label, fallback='run')}_{job_id[-6:]}"
        channel_id = f"run-{job_id.lower().replace('_', '-')}"[:48]
        outdir = self.work_runs_dir / job_id
        log_path = outdir / "worker_run.log"

        started_e = time.time()
        started_s = iso_utc(started_e)
        self._active_job_id = job_id
        self.rtdb.patch(
            f"jobs/{job_id}",
            {
                "status": "running",
                "started_epoch": started_e,
                "started_utc": started_s,
                "host": self.hostname,
                "slug": slug,
                "live_url": "../live/index.html",
            },
        )
        self.publish_worker_status(
            state="running",
            note=f"Executing {label}",
            active_job=job,
        )
        self._log(f"Starting job {job_id} ({label}) -> {outdir}")

        last_poll_t = time.monotonic()

        def on_poll() -> bool:
            nonlocal last_poll_t
            now_m = time.monotonic()
            if (now_m - last_poll_t) < 6.0:
                return False
            last_poll_t = now_m
            try:
                self.ingest_requests()
                aborts = self.process_cancel_requests()
                self.publish_worker_status(
                    state="running",
                    note=f"Executing {label}",
                    active_job=job,
                )
                return job_id in aborts
            except Exception as exc:  # noqa: BLE001
                self._log(f"Warning during run poll: {exc}")
                return False

        final_status = "failed"
        try:
            rc, abort_reason = self._sim_runner_fn(
                job_id=job_id,
                argv=argv,
                outdir=outdir,
                log_path=log_path,
                stop_flag=stop_flag,
                on_poll=on_poll,
            )
            wall_sec = round(time.time() - started_e, 2)

            if abort_reason:
                final_status = "cancelled" if "Cancelled" in abort_reason else "failed"
                self.rtdb.patch(
                    f"jobs/{job_id}",
                    {
                        "status": final_status,
                        "error": abort_reason,
                        "wall_sec": wall_sec,
                        "log_tail": read_log_tail(log_path),
                        "completed_epoch": time.time(),
                        "completed_utc": iso_utc(),
                    },
                )
                self._log(f"Job {job_id} ended ({final_status}): {abort_reason}")
                return final_status

            if rc != 0 or not (outdir / "REPORT.md").is_file():
                err = (
                    f"Simulation exited with code {rc}"
                    if rc != 0
                    else "Simulation finished without generating REPORT.md"
                )
                self.rtdb.patch(
                    f"jobs/{job_id}",
                    {
                        "status": "failed",
                        "error": err,
                        "wall_sec": wall_sec,
                        "log_tail": read_log_tail(log_path),
                        "completed_epoch": time.time(),
                        "completed_utc": iso_utc(),
                    },
                )
                self._log(f"Job {job_id} failed: {err}")
                return "failed"

            metrics = extract_headline_metrics(outdir)
            self.rtdb.patch(
                f"jobs/{job_id}",
                {
                    "status": "publishing",
                    "wall_sec": wall_sec,
                    "metrics": metrics,
                },
            )
            self.publish_worker_status(
                state="publishing",
                note=f"Building & deploying {self.channel_expires} preview channel for {label}",
                active_job=job,
            )

            channel_url, exp_iso, exp_epoch = self._channel_deploy_fn(
                outdir,
                slug,
                channel_id,
            )
            report_url = f"{channel_url.rstrip('/')}/{slug}/index.html"
            completed_e = time.time()
            completed_s = iso_utc(completed_e)
            total_wall = round(completed_e - started_e, 2)

            self.rtdb.patch(
                f"jobs/{job_id}",
                {
                    "status": "completed",
                    "report_url": report_url,
                    "channel_id": channel_id,
                    "channel_url": channel_url,
                    "expires_at": exp_iso,
                    "expires_epoch": exp_epoch or (completed_e + 14 * 86400),
                    "wall_sec": total_wall,
                    "metrics": metrics,
                    "completed_epoch": completed_e,
                    "completed_utc": completed_s,
                },
            )
            if params_hash:
                self.rtdb.put(
                    f"cache/{params_hash}",
                    {
                        "job_id": job_id,
                        "params_hash": params_hash,
                        "code_rev": str(job.get("code_rev") or self.code_rev),
                        "report_url": report_url,
                        "channel_id": channel_id,
                        "channel_url": channel_url,
                        "expires_at": exp_iso,
                        "expires_epoch": exp_epoch or (completed_e + 14 * 86400),
                        "metrics": metrics,
                        "completed_utc": completed_s,
                    },
                )
            final_status = "completed"
            self._log(f"Job {job_id} completed in {total_wall:.1f}s -> {report_url}")
            return final_status
        except Exception as exc:  # noqa: BLE001
            self._log(f"Job {job_id} exception: {exc}")
            self.rtdb.patch(
                f"jobs/{job_id}",
                {
                    "status": "failed",
                    "error": str(exc)[:500],
                    "wall_sec": round(time.time() - started_e, 2),
                    "log_tail": read_log_tail(log_path),
                    "completed_epoch": time.time(),
                    "completed_utc": iso_utc(),
                },
            )
            return "failed"
        finally:
            self._active_job_id = None
            if uid:
                self.reconcile_user_active_count(uid)

    def prune_old_rtdb_jobs(self, retention_days: int | None = None) -> int:
        """Delete terminal RTDB /jobs records older than retention_days and stale /cache entries."""
        days = max(
            1,
            int(self.rtdb_job_retention_days if retention_days is None else retention_days),
        )
        now_e = time.time()
        cutoff = now_e - (days * 86400.0)
        terminal_statuses = {"completed", "failed", "cancelled", "rejected"}
        removed_jobs = 0
        removed_cache = 0
        try:
            jobs = self.rtdb.get("jobs")
            if isinstance(jobs, dict):
                for jid, jdata in list(jobs.items()):
                    if not isinstance(jdata, dict):
                        continue
                    if str(jdata.get("status") or "") not in terminal_statuses:
                        continue
                    ref_epoch = jdata.get("completed_epoch") or jdata.get("created_epoch")
                    try:
                        ep = float(ref_epoch)
                    except (TypeError, ValueError):
                        continue
                    if 0.0 < ep < cutoff:
                        self.rtdb.delete(f"jobs/{jid}")
                        removed_jobs += 1
        except Exception as exc:  # noqa: BLE001
            self._log(f"Warning: RTDB /jobs cleanup failed: {exc}")

        try:
            cache_cutoff = now_e - (7 * 86400.0)
            cache = self.rtdb.get("cache")
            if isinstance(cache, dict):
                for phash, cdata in list(cache.items()):
                    if not isinstance(cdata, dict):
                        continue
                    try:
                        exp_ep = float(cdata.get("expires_epoch") or 0.0)
                    except (TypeError, ValueError):
                        continue
                    if 0.0 < exp_ep < cache_cutoff:
                        self.rtdb.delete(f"cache/{phash}")
                        removed_cache += 1
        except Exception as exc:  # noqa: BLE001
            self._log(f"Warning: RTDB /cache cleanup failed: {exc}")

        if removed_jobs or removed_cache:
            self._log(
                f"Pruned {removed_jobs} expired RTDB job record(s) (>{days}d) "
                f"and {removed_cache} expired cache entry(ies)"
            )
        return removed_jobs

    def prune_old_local_runs(self) -> int:
        """Remove local _work/_web_runs/<job_id> folders older than local_retention_days."""
        if not self.work_runs_dir.is_dir():
            return 0
        cutoff = time.time() - (self.local_retention_days * 86400.0)
        removed = 0
        for child in list(self.work_runs_dir.iterdir()):
            if not child.is_dir() or not child.name.startswith("j"):
                continue
            try:
                if child.stat().st_mtime < cutoff:
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
            except OSError:
                pass
        if removed:
            self._log(f"Pruned {removed} expired local web run dir(s)")
        return removed

    def step(self, stop_flag: list[bool]) -> str:
        """Run one poll/ingest/yield/dispatch iteration and return worker state."""
        self.ingest_requests()
        self.process_cancel_requests()

        now_e = time.time()
        if (now_e - self._last_prune_epoch) > 3600.0:
            self._last_prune_epoch = now_e
            self.prune_old_local_runs()
            self.prune_old_rtdb_jobs()

        paused, pause_reason = self.is_paused()
        if paused:
            self.publish_worker_status(state="paused", note=pause_reason)
            return "paused"

        nxt = self.select_next_queued_job()
        if nxt is None:
            busy_reason = self._host_busy_fn()
            if busy_reason:
                self._last_external_busy_mono = time.monotonic()
                self.publish_worker_status(state="host_busy", note=busy_reason)
                return "host_busy"
            self.publish_worker_status(
                state="idle",
                note=f"Idle on {self.hostname} — ready for queued simulations",
            )
            return "idle"

        # Check lab-priority yielding before launching a web job.
        busy_reason = self._host_busy_fn()
        if busy_reason:
            self._last_external_busy_mono = time.monotonic()
            self.publish_worker_status(state="yielding", note=busy_reason)
            return "yielding"

        if self._last_external_busy_mono > 0.0:
            since_busy = time.monotonic() - self._last_external_busy_mono
            if since_busy < self.idle_grace_s:
                rem = int(round(self.idle_grace_s - since_busy))
                self.publish_worker_status(
                    state="yielding",
                    note=f"Waiting {rem}s idle grace after local simulation",
                )
                return "yielding"

        self.execute_job(nxt, stop_flag)
        self.publish_worker_status(
            state="idle",
            note=f"Idle on {self.hostname} — ready for queued simulations",
        )
        return "completed_job"

    def run_forever(self, stop_flag: list[bool]) -> None:
        """Main daemon loop with startup recovery and periodic heartbeat."""
        self._log(
            f"Starting on {self.hostname} (code_rev={self.code_rev}, "
            f"expires={self.channel_expires}, idle_grace={self.idle_grace_s:.0f}s)"
        )
        self.recover_orphaned_jobs()
        while not stop_flag[0]:
            try:
                self.step(stop_flag)
            except Exception as exc:  # noqa: BLE001
                self._log(f"Loop error: {exc}")
            deadline = time.monotonic() + self.poll_interval_s
            while not stop_flag[0] and time.monotonic() < deadline:
                time.sleep(min(0.25, max(0.05, deadline - time.monotonic())))
        try:
            self.rtdb.put(
                "worker_status",
                {
                    "online": False,
                    "state": "offline",
                    "note": "Worker stopped cleanly",
                    "host": self.hostname,
                    "updated_epoch": time.time(),
                    "updated_utc": iso_utc(),
                },
            )
        except Exception:  # noqa: BLE001
            pass
        self._log("Stopped cleanly.")
