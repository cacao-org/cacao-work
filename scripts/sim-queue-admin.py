#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Admin CLI for managing collaborator access, quotas, queue, and promoted runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sim_queue.rtdb import DEFAULT_RTDB_URL, TIERS, RtdbClient, get_tier_policy, iso_utc, utc_day_str  # noqa: E402
from sim_queue.worker import DEFAULT_PAUSE_FILE, find_firebase_bin  # noqa: E402

FIREBASE_WEB_CONFIG_PATH = SCRIPT_DIR / "report_site" / "firebase_web_config.json"


def _resolve_uid_and_meta(
    rtdb: RtdbClient,
    target: str,
) -> tuple[str | None, dict[str, Any]]:
    """Resolve a UID or email address across /access_requests and /users."""
    needle = target.strip()
    needle_lo = needle.lower()
    reqs = rtdb.get("access_requests") or {}
    users = rtdb.get("users") or {}

    if isinstance(reqs, dict) and needle in reqs and isinstance(reqs[needle], dict):
        return needle, dict(reqs[needle])
    if isinstance(users, dict) and needle in users and isinstance(users[needle], dict):
        return needle, dict(users[needle])

    if isinstance(reqs, dict):
        for uid, data in reqs.items():
            if isinstance(data, dict) and str(data.get("email") or "").lower() == needle_lo:
                return str(uid), dict(data)
    if isinstance(users, dict):
        for uid, data in users.items():
            if isinstance(data, dict) and str(data.get("email") or "").lower() == needle_lo:
                return str(uid), dict(data)
    return None, {}


def cmd_requests(rtdb: RtdbClient, _args: argparse.Namespace) -> int:
    reqs = rtdb.get("access_requests") or {}
    if not isinstance(reqs, dict) or not reqs:
        print("No pending access requests.")
        return 0
    print(f"Pending access requests ({len(reqs)}):")
    for uid, data in sorted(reqs.items()):
        if not isinstance(data, dict):
            continue
        print(
            f"  uid={uid}  email={data.get('email', '')}  "
            f"name={data.get('name', '')!r}  affil={data.get('affiliation', '')!r}  "
            f"at={data.get('requested_utc', '')}"
        )
        if data.get("note"):
            print(f"    note: {data['note']}")
    return 0


def cmd_approve(rtdb: RtdbClient, args: argparse.Namespace) -> int:
    uid, found = _resolve_uid_and_meta(rtdb, args.target)
    if uid is None:
        if "@" in args.target:
            print(
                f"Error: No access request or existing user matches email '{args.target}'. "
                "Ask the user to sign in on /run/ and click 'Request Access' first, or pass "
                "their Firebase UID directly.",
                file=sys.stderr,
            )
            return 1
        uid = args.target.strip()
        found = {}

    tier = args.tier.lower()
    pol = get_tier_policy(tier)
    existing = rtdb.get(f"users/{uid}")
    existing = existing if isinstance(existing, dict) else {}

    email = args.email or str(found.get("email") or existing.get("email") or "")
    name = args.name or str(found.get("name") or existing.get("name") or "")
    affiliation = str(found.get("affiliation") or existing.get("affiliation") or "")
    today = utc_day_str()

    record: dict[str, Any] = {
        "uid": uid,
        "approved": True,
        "tier": tier,
        "email": email,
        "name": name,
        "affiliation": affiliation,
        "daily_quota": int(args.daily_quota if args.daily_quota is not None else pol["daily_quota"]),
        "max_queued": int(args.max_queued if args.max_queued is not None else pol["max_queued"]),
        "max_phys_time": float(
            args.max_phys_time if args.max_phys_time is not None else pol["max_phys_time"]
        ),
        "active_job_count": int(existing.get("active_job_count") or 0),
        "runs_today": int(existing.get("runs_today") or 0)
        if existing.get("quota_day") == today
        else 0,
        "quota_day": today,
        "approved_utc": iso_utc(),
    }
    rtdb.put(f"users/{uid}", record)
    try:
        rtdb.delete(f"access_requests/{uid}")
    except Exception:  # noqa: BLE001
        pass

    print(
        f"Approved uid={uid} ({email or name or 'no email'}) -> tier={tier}, "
        f"daily_quota={record['daily_quota']}, max_queued={record['max_queued']}, "
        f"max_phys_time={record['max_phys_time']}s"
    )
    return 0


def cmd_revoke(rtdb: RtdbClient, args: argparse.Namespace) -> int:
    uid, _ = _resolve_uid_and_meta(rtdb, args.target)
    if uid is None:
        print(f"Error: User '{args.target}' not found.", file=sys.stderr)
        return 1
    rtdb.patch(f"users/{uid}", {"approved": False, "revoked_utc": iso_utc()})
    print(f"Revoked approval for uid={uid}.")
    return 0


def cmd_users(rtdb: RtdbClient, _args: argparse.Namespace) -> int:
    users = rtdb.get("users") or {}
    if not isinstance(users, dict) or not users:
        print("No users registered in /users.")
        return 0
    today = utc_day_str()
    print(f"Registered users ({len(users)}):")
    for uid, u in sorted(users.items()):
        if not isinstance(u, dict):
            continue
        st = "APPROVED" if u.get("approved") else "REVOKED"
        used = int(u.get("runs_today") or 0) if u.get("quota_day") == today else 0
        print(
            f"  [{st:8s}] tier={str(u.get('tier', 'collaborator')):12s} "
            f"today={used}/{u.get('daily_quota', '?')} "
            f"active={u.get('active_job_count', 0)}/{u.get('max_queued', '?')} "
            f"email={u.get('email', '')} uid={uid}"
        )
    return 0


def cmd_jobs(rtdb: RtdbClient, args: argparse.Namespace) -> int:
    jobs = rtdb.get("jobs") or {}
    if not isinstance(jobs, dict) or not jobs:
        print("No jobs in /jobs.")
        return 0
    rows = [dict(v, job_id=k) for k, v in jobs.items() if isinstance(v, dict)]
    if args.status:
        rows = [r for r in rows if str(r.get("status") or "") == args.status]
    rows.sort(key=lambda r: float(r.get("created_epoch") or 0.0), reverse=True)
    rows = rows[: args.limit]
    print(f"Jobs ({len(rows)} shown):")
    for r in rows:
        url = r.get("report_url") or ""
        print(
            f"  {r['job_id']}  [{str(r.get('status', '?')):10s}]  "
            f"{str(r.get('user_email') or r.get('uid', ''))[:26]:26s}  "
            f"{str(r.get('label', ''))[:32]:32s}  {url}"
        )
    return 0


def cmd_cancel(rtdb: RtdbClient, args: argparse.Namespace) -> int:
    jid = args.job_id.strip()
    job = rtdb.get(f"jobs/{jid}")
    if not isinstance(job, dict):
        print(f"Error: Job '{jid}' not found.", file=sys.stderr)
        return 1
    st = str(job.get("status") or "")
    uid = str(job.get("uid") or "")
    if st == "queued":
        rtdb.patch(
            f"jobs/{jid}",
            {
                "status": "cancelled",
                "error": "Cancelled by admin CLI",
                "completed_epoch": time.time(),
                "completed_utc": iso_utc(),
            },
        )
        if uid:
            jobs = rtdb.get("jobs") or {}
            active = sum(
                1
                for j in (jobs.values() if isinstance(jobs, dict) else [])
                if isinstance(j, dict)
                and j.get("uid") == uid
                and j.get("status") in ("queued", "running", "publishing")
            )
            rtdb.patch(f"users/{uid}", {"active_job_count": active})
        print(f"Cancelled queued job {jid}.")
        return 0
    if st == "running":
        rtdb.put(f"cancel_requests/admin/{jid}", {"requested_utc": iso_utc(), "by": "admin_cli"})
        # Also trigger via job owner path so worker picks it up even if no 'admin' uid record exists.
        if uid:
            rtdb.put(f"cancel_requests/{uid}/{jid}", {"requested_utc": iso_utc(), "by": "admin_cli"})
        print(f"Signalled running job {jid} to abort (worker will terminate within ~6 s).")
        return 0
    print(f"Job {jid} is already in terminal state '{st}'.")
    return 0


def cmd_pause(rtdb: RtdbClient, args: argparse.Namespace) -> int:
    reason = args.reason or "Paused by admin for local scexaoda work"
    args.pause_file.parent.mkdir(parents=True, exist_ok=True)
    args.pause_file.write_text(f"{iso_utc()} {reason}\n", encoding="utf-8")
    rtdb.put("worker_control", {"paused": True, "reason": reason, "updated_utc": iso_utc()})
    print(f"Paused simulation worker: {reason}")
    return 0


def cmd_resume(rtdb: RtdbClient, args: argparse.Namespace) -> int:
    if args.pause_file.exists():
        args.pause_file.unlink()
    rtdb.put("worker_control", {"paused": False, "reason": "", "updated_utc": iso_utc()})
    print("Resumed simulation worker.")
    return 0


def cmd_promote(_rtdb: RtdbClient, args: argparse.Namespace) -> int:
    src = (REPO_ROOT / "_work" / "_web_runs" / args.job_id).resolve()
    if not (src / "REPORT.md").is_file():
        print(f"Error: Local web run report not found at {src}", file=sys.stderr)
        return 1
    slug = args.slug.strip()
    dst = (REPO_ROOT / "_work" / slug).resolve()
    if dst.exists() and not args.force:
        print(f"Error: Destination {dst} already exists (use --force to overwrite).", file=sys.stderr)
        return 1
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("_channel_site", "worker_run.log"))
    pub_cmd = [
        str(SCRIPT_DIR / "publish-ao-report.sh"),
        "--slug",
        slug,
        str(dst),
    ]
    if not args.publish:
        pub_cmd.insert(1, "--build-only")
    print(f"Promoted {src} -> {dst}")
    print(f"Running: {' '.join(pub_cmd)}")
    res = subprocess.run(pub_cmd, cwd=str(REPO_ROOT), check=False)
    return int(res.returncode)


def cmd_init_firebase_app(_rtdb: RtdbClient, args: argparse.Namespace) -> int:
    fb_bin = find_firebase_bin()
    if not fb_bin:
        print("Error: firebase CLI not found.", file=sys.stderr)
        return 1
    proj = args.project
    res = subprocess.run(
        [fb_bin, "apps:list", "WEB", "--project", proj, "--json", "--non-interactive"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        print(f"Error listing Firebase web apps: {res.stderr or res.stdout}", file=sys.stderr)
        return 1
    apps = json.loads(res.stdout).get("result") or []
    app_id = ""
    for app in apps:
        if isinstance(app, dict) and app.get("appId"):
            app_id = str(app["appId"])
            break
    if not app_id:
        print(f"Creating Firebase Web App '{args.display_name}' in project '{proj}'...")
        cres = subprocess.run(
            [
                fb_bin,
                "apps:create",
                "WEB",
                args.display_name,
                "--project",
                proj,
                "--json",
                "--non-interactive",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if cres.returncode != 0:
            print(f"Error creating web app: {cres.stderr or cres.stdout}", file=sys.stderr)
            return 1
        app_id = str(json.loads(cres.stdout).get("result", {}).get("appId") or "")
    if not app_id:
        print("Error: Could not resolve Firebase Web App ID.", file=sys.stderr)
        return 1

    sres = subprocess.run(
        [fb_bin, "apps:sdkconfig", "WEB", app_id, "--project", proj, "--json", "--non-interactive"],
        capture_output=True,
        text=True,
        check=False,
    )
    if sres.returncode != 0:
        print(f"Error fetching sdkconfig: {sres.stderr or sres.stdout}", file=sys.stderr)
        return 1
    payload = json.loads(sres.stdout).get("result") or {}
    sdk_cfg = payload.get("sdkConfig") if isinstance(payload, dict) else None
    if not isinstance(sdk_cfg, dict) or not sdk_cfg.get("apiKey"):
        print(f"Unexpected sdkconfig output: {sres.stdout[:300]}", file=sys.stderr)
        return 1

    cfg_out = {
        "apiKey": sdk_cfg.get("apiKey", ""),
        "authDomain": sdk_cfg.get("authDomain", f"{proj}.firebaseapp.com"),
        "databaseURL": sdk_cfg.get("databaseURL", DEFAULT_RTDB_URL),
        "projectId": sdk_cfg.get("projectId", proj),
        "storageBucket": sdk_cfg.get("storageBucket", ""),
        "messagingSenderId": sdk_cfg.get("messagingSenderId", ""),
        "appId": sdk_cfg.get("appId", app_id),
    }
    out_path = Path(args.out) if args.out else FIREBASE_WEB_CONFIG_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Firebase Web SDK config ({app_id}) -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Admin CLI for the cacao-work web simulation queue."
    )
    parser.add_argument(
        "--rtdb-url",
        default=os.environ.get("CACAO_LIVE_RTDB_URL", DEFAULT_RTDB_URL),
        help=f"Firebase RTDB base URL (default: {DEFAULT_RTDB_URL})",
    )
    parser.add_argument(
        "--pause-file",
        type=Path,
        default=DEFAULT_PAUSE_FILE,
        help=f"Local worker pause sentinel path (default: {DEFAULT_PAUSE_FILE})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("requests", help="List pending collaborator access requests")

    p_app = sub.add_parser("approve", help="Approve a user by email or Firebase UID")
    p_app.add_argument("target", help="User email (from access_requests) or Firebase UID")
    p_app.add_argument("--tier", choices=sorted(TIERS.keys()), default="collaborator")
    p_app.add_argument("--daily-quota", type=int, default=None)
    p_app.add_argument("--max-queued", type=int, default=None)
    p_app.add_argument("--max-phys-time", type=float, default=None)
    p_app.add_argument("--email", default="")
    p_app.add_argument("--name", default="")

    p_rev = sub.add_parser("revoke", help="Revoke approval for a user by email or UID")
    p_rev.add_argument("target", help="User email or Firebase UID")

    sub.add_parser("users", help="List all users and today's quota usage")

    p_jobs = sub.add_parser("jobs", help="List queued, running, and recent jobs")
    p_jobs.add_argument("--limit", type=int, default=20)
    p_jobs.add_argument("--status", default="")

    p_can = sub.add_parser("cancel", help="Cancel a queued or running job")
    p_can.add_argument("job_id", help="Job ID to cancel")

    p_pau = sub.add_parser("pause", help="Pause the scexaoda simulation worker")
    p_pau.add_argument("--reason", default="")

    sub.add_parser("resume", help="Resume the scexaoda simulation worker")

    p_pro = sub.add_parser("promote", help="Promote a local web run into the main site catalog")
    p_pro.add_argument("job_id", help="Completed job ID in _work/_web_runs/")
    p_pro.add_argument("--slug", required=True, help="Target slug in _work/<slug>")
    p_pro.add_argument("--force", action="store_true", help="Overwrite existing _work/<slug>")
    p_pro.add_argument(
        "--publish",
        action="store_true",
        help="Deploy to Firebase Hosting immediately (default: build-only)",
    )

    p_init = sub.add_parser(
        "init-firebase-app",
        help="Register/fetch the Firebase Web App SDK config for /run/ authentication",
    )
    p_init.add_argument("--project", default=os.environ.get("FIREBASE_PROJECT", "scexao-og"))
    p_init.add_argument("--display-name", default="scexao-og-web")
    p_init.add_argument("--out", default="")

    return parser


def main(argv: list[str] | None = None, *, rtdb: RtdbClient | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    client = rtdb or RtdbClient(rtdb_url=args.rtdb_url)
    handlers = {
        "requests": cmd_requests,
        "approve": cmd_approve,
        "revoke": cmd_revoke,
        "users": cmd_users,
        "jobs": cmd_jobs,
        "cancel": cmd_cancel,
        "pause": cmd_pause,
        "resume": cmd_resume,
        "promote": cmd_promote,
        "init-firebase-app": cmd_init_firebase_app,
    }
    return handlers[args.command](client, args)


if __name__ == "__main__":
    raise SystemExit(main())
