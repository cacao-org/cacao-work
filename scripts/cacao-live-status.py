#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Near-realtime AO simulation status daemon publishing to Firebase RTDB."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from live_status import (  # noqa: E402
    DEFAULT_RTDB_URL,
    LiveStatusCollector,
    OAuthTokenProvider,
    RtdbPublisher,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Continuously monitor active cacao-work AO simulations, SHM telemetry, "
            "and host GPU/CPU metrics, publishing live status to Firebase RTDB."
        )
    )
    parser.add_argument(
        "--rtdb-url",
        default=os.environ.get("CACAO_LIVE_RTDB_URL", DEFAULT_RTDB_URL),
        help=f"Firebase Realtime Database base URL (default: {DEFAULT_RTDB_URL})",
    )
    parser.add_argument(
        "--rtdb-path",
        default=os.environ.get("CACAO_LIVE_RTDB_PATH", "live_status"),
        help="RTDB key path to write (default: live_status)",
    )
    parser.add_argument(
        "--active-interval",
        type=float,
        default=2.0,
        help="Publish cadence [s] while a simulation is active (default: 2.0)",
    )
    parser.add_argument(
        "--idle-interval",
        type=float,
        default=15.0,
        help="Heartbeat publish cadence [s] while idle (default: 15.0)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "_work",
        help="Simulation _work directory (default: <repo>/_work)",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=REPO_ROOT / "_work" / "_web_site",
        help="Staged website directory (default: <repo>/_work/_web_site)",
    )
    parser.add_argument(
        "--local-json",
        type=Path,
        default=None,
        help="Optional local JSON file path to mirror every published snapshot",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Collect and publish a single snapshot, then exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Collect and print JSON to stdout without pushing to Firebase RTDB",
    )
    return parser.parse_args(argv)


def _sleep_interruptible(seconds: float, stop_flag: list[bool]) -> None:
    deadline = time.monotonic() + max(0.1, seconds)
    while not stop_flag[0]:
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(0.25, rem))


def main(argv: list[str] | None = None) -> int:
    """Daemon entrypoint."""
    args = parse_args(argv)
    collector = LiveStatusCollector(
        repo_root=REPO_ROOT,
        work_dir=args.work_dir,
        site_dir=args.site_dir,
    )
    publisher = RtdbPublisher(
        rtdb_url=args.rtdb_url,
        rtdb_path=args.rtdb_path,
        token_provider=OAuthTokenProvider(),
        local_json=args.local_json,
    )

    if args.once or args.dry_run:
        # Warm CPU delta sample briefly so cpu_pct is populated on --once runs.
        collector._collect_host_telemetry()
        time.sleep(0.15)
        snap = collector.collect(
            active_interval_s=args.active_interval,
            idle_interval_s=args.idle_interval,
        )
        if args.dry_run:
            print(json.dumps(snap, indent=2))
            publisher.publish(snap, dry_run=True)
            return 0
        ok = publisher.publish(snap, dry_run=False)
        print(
            f"[cacao-live-status] Published once ({snap['state']}): {snap['headline']} "
            f"-> {'OK' if ok else 'FAILED'}",
            flush=True,
        )
        return 0 if ok else 1

    stop_flag = [False]

    def _handle_signal(signum: int, _frame: Any) -> None:
        stop_flag[0] = True
        print(f"[cacao-live-status] Received signal {signum}; shutting down...", flush=True)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    print(
        f"[cacao-live-status] Starting live telemetry daemon -> {publisher.endpoint} "
        f"(active={args.active_interval:.1f}s, idle={args.idle_interval:.1f}s)",
        flush=True,
    )

    last_state = ""
    last_push_mono = 0.0
    last_snap: dict[str, Any] | None = None

    while not stop_flag[0]:
        loop_t0 = time.monotonic()
        snap = collector.collect(
            active_interval_s=args.active_interval,
            idle_interval_s=args.idle_interval,
        )
        cur_state = str(snap["state"])
        is_active = cur_state != "idle"
        cadence = args.active_interval if is_active else args.idle_interval
        state_changed = cur_state != last_state
        due = (loop_t0 - last_push_mono) >= (cadence - 0.1)

        if state_changed or due:
            ok = publisher.publish(snap, dry_run=False)
            last_push_mono = time.monotonic()
            last_snap = snap
            if state_changed or not ok:
                print(
                    f"[cacao-live-status] state={cur_state} | {snap['headline']} "
                    f"-> {'OK' if ok else 'ERR'}",
                    flush=True,
                )
            last_state = cur_state

        # Poll at active_interval even while idle so state transitions publish within ~2s.
        step_sleep = min(args.active_interval, cadence)
        elapsed_iter = time.monotonic() - loop_t0
        _sleep_interruptible(max(0.2, step_sleep - elapsed_iter), stop_flag)

    if last_snap is not None:
        offline_snap = dict(last_snap)
        offline_snap["state"] = "offline"
        offline_snap["headline"] = "Live telemetry publisher stopped"
        offline_snap["active"] = None
        offline_snap["updated_epoch"] = round(time.time(), 2)
        publisher.publish(offline_snap, dry_run=False)

    print("[cacao-live-status] Stopped cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
