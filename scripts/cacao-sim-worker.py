#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Always-on scexaoda queue worker daemon for web-configured AO simulations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sim_queue.rtdb import DEFAULT_RTDB_URL, RtdbClient  # noqa: E402
from sim_queue.worker import DEFAULT_PAUSE_FILE, SimQueueWorker, compute_stack_git_rev  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Pull-based simulation queue worker on scexaoda: validates web requests from "
            "Firebase RTDB, yields to local simulations, runs full 10s AO3k+SCExAO jobs, "
            "and deploys 30-day auto-expiring Firebase Hosting preview channels."
        )
    )
    parser.add_argument(
        "--rtdb-url",
        default=os.environ.get("CACAO_LIVE_RTDB_URL", DEFAULT_RTDB_URL),
        help=f"Firebase RTDB base URL (default: {DEFAULT_RTDB_URL})",
    )
    parser.add_argument(
        "--project",
        default=os.environ.get("FIREBASE_PROJECT", "scexao-og"),
        help="Firebase project ID (default: scexao-og)",
    )
    parser.add_argument(
        "--site-id",
        default=os.environ.get("FIREBASE_HOSTING_SITE", "scexao-og"),
        help="Firebase Hosting site ID for preview channels (default: scexao-og)",
    )
    parser.add_argument(
        "--channel-expires",
        default=os.environ.get("CACAO_SIM_CHANNEL_EXPIRES", "30d"),
        help="Firebase preview channel TTL (default: 30d)",
    )
    parser.add_argument(
        "--work-runs-dir",
        type=Path,
        default=REPO_ROOT / "_work" / "_web_runs",
        help="Local staging root for web simulation outputs (default: _work/_web_runs)",
    )
    parser.add_argument(
        "--rm-cache-dir",
        type=Path,
        default=None,
        help="Optional precomputed RM directory to pass via --load-rm",
    )
    parser.add_argument(
        "--idle-grace",
        type=float,
        default=60.0,
        help="Seconds to wait after a local simulation ends before starting web jobs (default: 60)",
    )
    parser.add_argument(
        "--max-wall-sec",
        type=float,
        default=1500.0,
        help="Hard wall-clock kill timeout per job in seconds (default: 1500)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=4.0,
        help="RTDB poll interval in seconds while idle (default: 4.0)",
    )
    parser.add_argument(
        "--retention-days",
        type=int,
        default=60,
        help="Local disk retention days for _work/_web_runs/<job_id> (default: 60)",
    )
    parser.add_argument(
        "--pause-file",
        type=Path,
        default=DEFAULT_PAUSE_FILE,
        help=f"Local pause sentinel file (default: {DEFAULT_PAUSE_FILE})",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process one queue poll/execution cycle and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print worker configuration and host status without contacting Firebase",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Worker CLI entrypoint."""
    args = parse_args(argv)
    if args.dry_run:
        info = {
            "repo_root": str(REPO_ROOT),
            "rtdb_url": args.rtdb_url,
            "project": args.project,
            "site_id": args.site_id,
            "channel_expires": args.channel_expires,
            "work_runs_dir": str(args.work_runs_dir.resolve()),
            "idle_grace_s": args.idle_grace,
            "max_wall_sec": args.max_wall_sec,
            "pause_file": str(args.pause_file),
            "paused_locally": args.pause_file.exists(),
            "code_rev": compute_stack_git_rev(REPO_ROOT),
        }
        print(json.dumps(info, indent=2))
        return 0

    rtdb = RtdbClient(rtdb_url=args.rtdb_url)
    worker = SimQueueWorker(
        repo_root=REPO_ROOT,
        rtdb=rtdb,
        work_runs_dir=args.work_runs_dir,
        firebase_project=args.project,
        firebase_site=args.site_id,
        channel_expires=args.channel_expires,
        idle_grace_s=args.idle_grace,
        max_wall_sec=args.max_wall_sec,
        poll_interval_s=args.poll_interval,
        local_retention_days=args.retention_days,
        pause_file=args.pause_file,
        rm_cache_dir=args.rm_cache_dir,
    )

    stop_flag = [False]

    def _on_sig(signum: int, _frame: object) -> None:
        print(f"[cacao-sim-worker] Received signal {signum}; shutting down...", flush=True)
        stop_flag[0] = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    if args.once:
        worker.recover_orphaned_jobs()
        state = worker.step(stop_flag)
        print(f"[cacao-sim-worker] --once finished with state={state}")
        return 0

    worker.run_forever(stop_flag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
