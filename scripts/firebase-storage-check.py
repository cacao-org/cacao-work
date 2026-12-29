#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Firebase Hosting storage governance CLI for scexao-og.

Inspects live and preview channel storage (`versionBytes`, `retainedReleaseCount`)
via the Firebase CLI, and optionally updates `retainedReleaseCount` or prunes
unreferenced historical Hosting versions via the official Firebase Hosting REST API
`v1beta1` using standard Google/Firebase OAuth credentials.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

HOSTING_API_BASE = "https://firebasehosting.googleapis.com/v1beta1"
FREE_TIER_LIMIT_BYTES = 10 * (1024**3)  # 10 GiB Spark free tier
MIB = 1024.0 * 1024.0
GIB = 1024.0 * 1024.0 * 1024.0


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


def find_gcloud_bin() -> str | None:
    """Locate the gcloud CLI binary."""
    env_bin = os.environ.get("GCLOUD_BIN", "").strip()
    if env_bin and os.access(env_bin, os.X_OK):
        return env_bin
    found = shutil.which("gcloud")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "gcloud",
        Path.home() / ".local" / "google-cloud-sdk" / "bin" / "gcloud",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _run_firebase_channel_list(
    fb_bin: str,
    *,
    project: str,
    site: str,
    site_dir: Path | None,
) -> list[dict[str, Any]]:
    """Run `firebase hosting:channel:list --json` and return the channel objects."""
    cmd = [
        fb_bin,
        "hosting:channel:list",
        "--project",
        project,
        "--site",
        site,
        "--json",
        "--non-interactive",
    ]

    def _exec(cwd: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )

    if site_dir is not None and (site_dir / "firebase.json").is_file():
        res = _exec(site_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="fb_storage_check_") as td:
            td_path = Path(td)
            (td_path / "firebase.json").write_text(
                json.dumps({"hosting": {"public": "public", "site": site}}) + "\n",
                encoding="utf-8",
            )
            res = _exec(td_path)

    raw = (res.stdout or "").strip()
    start = raw.find("{")
    if start < 0:
        detail = (res.stderr or raw)[:300]
        raise RuntimeError(
            f"firebase hosting:channel:list failed (rc={res.returncode}): {detail}"
        )
    parsed = json.loads(raw[start:])
    if parsed.get("status") == "error":
        raise RuntimeError(f"Firebase CLI error: {parsed.get('error')}")
    result = parsed.get("result")
    if isinstance(result, dict):
        chans = result.get("channels")
        if isinstance(chans, list):
            return [c for c in chans if isinstance(c, dict)]
    if isinstance(result, list):
        return [c for c in result if isinstance(c, dict)]
    return []


def acquire_oauth_token() -> tuple[str | None, str]:
    """Acquire an OAuth2 Bearer token via documented env/gcloud/firebase-tools paths.

    Returns (token_or_none, source_description). Never prints or logs token contents.
    """
    env_tok = os.environ.get("FIREBASE_OAUTH_TOKEN", "").strip()
    if env_tok:
        return env_tok, "FIREBASE_OAUTH_TOKEN"

    cfg_path = Path.home() / ".config" / "configstore" / "firebase-tools.json"
    cfg_status = "missing"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            tokens = data.get("tokens") if isinstance(data, dict) else None
            if isinstance(tokens, dict):
                access_tok = str(tokens.get("access_token") or "").strip()
                expires_ms = float(tokens.get("expires_at") or 0.0)
                if access_tok and (
                    expires_ms == 0.0 or expires_ms > (time.time() + 60.0) * 1000.0
                ):
                    return access_tok, "firebase-tools.json"
                if access_tok:
                    cfg_status = "firebase-tools.json token expired"
        except (OSError, ValueError, json.JSONDecodeError):
            cfg_status = "firebase-tools.json unreadable"

    gcloud = find_gcloud_bin()
    if gcloud:
        try:
            res = subprocess.run(
                [gcloud, "auth", "print-access-token"],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip().splitlines()[0], "gcloud auth print-access-token"
        except (OSError, subprocess.SubprocessError):
            pass

    return None, cfg_status


def _auth_fallback_help(site: str, source_note: str) -> str:
    return (
        f"No valid Google OAuth access token available for Firebase Hosting REST API "
        f"(checked FIREBASE_OAUTH_TOKEN, gcloud, ~/.config/configstore/firebase-tools.json; "
        f"status: {source_note}).\n"
        "To authenticate and retry:\n"
        "  1) Run `firebase projects:list` (refreshes firebase-tools.json token) or "
        "`firebase login --reauth`, OR\n"
        "  2) Run `gcloud auth login` and re-run this script, OR\n"
        "  3) Adjust retention manually in Firebase Console -> Hosting -> "
        f"Site `{site}` -> Release History -> Release Storage Settings."
    )


def _api_request(
    method: str,
    url: str,
    token: str,
    payload: dict[str, Any] | None = None,
    *,
    quota_project: str | None = None,
    timeout_s: float = 30.0,
) -> Any:
    body: bytes | None = None
    headers = {"Authorization": f"Bearer {token}"}
    if quota_project:
        headers["X-Goog-User-Project"] = quota_project
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except OSError:
            pass
        raise RuntimeError(
            f"Firebase Hosting API {method} {url} failed (HTTP {exc.code}): "
            f"{detail or exc.reason}"
        ) from exc


def _parse_iso_epoch(raw: str | None) -> float | None:
    if not raw:
        return None
    txt = str(raw).strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(txt).timestamp()
    except ValueError:
        return None


def summarize_channels(channels: list[dict[str, Any]]) -> dict[str, Any]:
    """Build structured summary from `hosting:channel:list` channel records."""
    rows: list[dict[str, Any]] = []
    live_bytes = 0
    live_retained = 1
    preview_bytes = 0
    preview_count = 0

    for ch in channels:
        full_name = str(ch.get("name") or "")
        chan_id = full_name.rsplit("/", 1)[-1] if full_name else "unknown"
        rel = ch.get("release") if isinstance(ch.get("release"), dict) else {}
        ver = rel.get("version") if isinstance(rel.get("version"), dict) else {}
        v_bytes = int(ver.get("versionBytes") or 0)
        f_cnt = int(ver.get("fileCount") or 0)
        ret_cnt = ch.get("retainedReleaseCount")
        ret_int = int(ret_cnt) if ret_cnt is not None else None
        is_live = chan_id == "live"
        if is_live:
            live_bytes = v_bytes
            live_retained = max(1, ret_int if ret_int is not None else 1)
        else:
            preview_bytes += v_bytes
            preview_count += 1
        rows.append(
            {
                "channel_id": chan_id,
                "url": str(ch.get("url") or ""),
                "version_name": str(ver.get("name") or ""),
                "version_id": str(ver.get("name") or "").rsplit("/", 1)[-1],
                "version_bytes": v_bytes,
                "file_count": f_cnt,
                "retained_release_count": ret_int,
                "release_time": str(rel.get("releaseTime") or ""),
                "expire_time": str(ch.get("expireTime") or ""),
                "is_live": is_live,
            }
        )

    worst_live = live_bytes * live_retained
    worst_total = worst_live + preview_bytes
    return {
        "channels": rows,
        "live_version_bytes": live_bytes,
        "live_retained_release_count": live_retained,
        "preview_channel_count": preview_count,
        "preview_version_bytes": preview_bytes,
        "worst_case_total_bytes": worst_total,
        "free_tier_limit_bytes": FREE_TIER_LIMIT_BYTES,
        "pct_of_free_tier": (100.0 * worst_total / FREE_TIER_LIMIT_BYTES),
    }


def print_channel_report(project: str, site: str, summary: dict[str, Any]) -> None:
    """Print human-readable Firebase Hosting channel & storage governance report."""
    print(f"[firebase-storage-check] Project: {project} | Site: {site}")
    print("-" * 76)
    for row in summary["channels"]:
        cid = row["channel_id"]
        vb_mib = row["version_bytes"] / MIB
        vb_mb = row["version_bytes"] / 1_000_000.0
        ret_s = (
            f"retained={row['retained_release_count']}"
            if row["retained_release_count"] is not None
            else "retained=n/a"
        )
        exp_s = f"expires={row['expire_time']}" if row["expire_time"] else "permanent"
        print(
            f"  {cid:<24s}  {vb_mib:7.2f} MiB ({vb_mb:6.1f} MB)  "
            f"{row['file_count']:4d} files  {ret_s}  {exp_s}"
        )
        if row["version_id"]:
            print(
                f"    version={row['version_id']}  released={row['release_time']}  "
                f"url={row['url']}"
            )
    print("-" * 76)
    live_mib = summary["live_version_bytes"] / MIB
    ret_n = summary["live_retained_release_count"]
    prev_mib = summary["preview_version_bytes"] / MIB
    worst_mib = summary["worst_case_total_bytes"] / MIB
    pct = summary["pct_of_free_tier"]
    print(
        f"  Live release      : {live_mib:7.2f} MiB x {ret_n} retained = "
        f"{live_mib * ret_n:7.2f} MiB"
    )
    print(
        f"  Preview channels  : {summary['preview_channel_count']} active, "
        f"{prev_mib:7.2f} MiB total"
    )
    print(
        f"  Worst-case total  : {worst_mib:7.2f} MiB / {FREE_TIER_LIMIT_BYTES / GIB:.1f} GiB "
        f"({pct:.2f}% of Spark free tier)"
    )


def set_live_retention(
    *,
    project: str,
    site: str,
    retained_count: int,
    token: str | None,
    token_src: str,
    dry_run: bool,
) -> int:
    """Update `retainedReleaseCount` on the `live` channel via REST API v1beta1."""
    if retained_count < 1 or retained_count > 100:
        print("Error: --set-retention must be between 1 and 100.", file=sys.stderr)
        return 2
    url = (
        f"{HOSTING_API_BASE}/sites/{urllib.parse.quote(site, safe='')}"
        "/channels/live?updateMask=retainedReleaseCount"
    )
    payload = {"retainedReleaseCount": int(retained_count)}
    if dry_run:
        print(f"[dry-run] PATCH {url}")
        print(f"[dry-run] Body: {json.dumps(payload)}")
        return 0
    if not token:
        print(_auth_fallback_help(site, token_src), file=sys.stderr)
        return 1
    try:
        resp = _api_request(
            "PATCH", url, token, payload=payload, quota_project=project
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(_auth_fallback_help(site, token_src), file=sys.stderr)
        return 1
    new_cnt = resp.get("retainedReleaseCount") if isinstance(resp, dict) else retained_count
    print(
        f"[firebase-storage-check] Updated live retainedReleaseCount -> {new_cnt} "
        f"(auth: {token_src})"
    )
    return 0


def _list_paginated(
    base_url: str,
    list_key: str,
    token: str,
    *,
    quota_project: str | None = None,
    page_size: int = 100,
    max_pages: int = 20,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    page_token = ""
    for _ in range(max_pages):
        params = {"pageSize": str(page_size)}
        if page_token:
            params["pageToken"] = page_token
        sep = "&" if "?" in base_url else "?"
        url = f"{base_url}{sep}{urllib.parse.urlencode(params)}"
        resp = _api_request("GET", url, token, quota_project=quota_project)
        if not isinstance(resp, dict):
            break
        batch = resp.get(list_key)
        if isinstance(batch, list):
            items.extend(x for x in batch if isinstance(x, dict))
        page_token = str(resp.get("nextPageToken") or "")
        if not page_token:
            break
    return items


def prune_unreferenced_versions(
    *,
    project: str,
    site: str,
    channels_summary: dict[str, Any],
    token: str | None,
    token_src: str,
    keep_recent: int | None,
    dry_run: bool,
) -> int:
    """List and optionally delete unreferenced non-active Hosting versions."""
    if not token:
        if dry_run:
            print(
                "[dry-run] Cannot list historical versions via REST API without OAuth token.",
                file=sys.stderr,
            )
        print(_auth_fallback_help(site, token_src), file=sys.stderr)
        return 1

    site_q = urllib.parse.quote(site, safe="")
    # Protect every channel's currently active version (keyed by version ID so
    # `projects/.../sites/.../versions/<id>` and `sites/.../versions/<id>` match).
    protected_ids: set[str] = {
        str(row["version_id"])
        for row in channels_summary.get("channels", [])
        if row.get("version_id")
    }

    # Protect the latest `keep_n` live releases so rollback history remains intact.
    keep_n = (
        max(1, int(keep_recent))
        if keep_recent is not None
        else max(1, int(channels_summary.get("live_retained_release_count") or 2))
    )
    try:
        releases = _list_paginated(
            f"{HOSTING_API_BASE}/sites/{site_q}/channels/live/releases",
            "releases",
            token,
            quota_project=project,
            page_size=min(100, max(10, keep_n * 2)),
            max_pages=2,
        )
        for rel in releases[:keep_n]:
            ver = rel.get("version")
            if isinstance(ver, dict) and ver.get("name"):
                protected_ids.add(str(ver["name"]).rsplit("/", 1)[-1])

        versions = _list_paginated(
            f"{HOSTING_API_BASE}/sites/{site_q}/versions",
            "versions",
            token,
            quota_project=project,
            page_size=100,
            max_pages=20,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(_auth_fallback_help(site, token_src), file=sys.stderr)
        return 1

    now_e = time.time()
    stored_count = 0
    expired_count = 0
    candidates: list[dict[str, Any]] = []
    for ver in versions:
        vname = str(ver.get("name") or "")
        vid = vname.rsplit("/", 1)[-1] if vname else ""
        status = str(ver.get("status") or "")
        if status in ("EXPIRED", "DELETED"):
            expired_count += 1
            continue
        if status not in ("FINALIZED", "CREATED"):
            continue
        stored_count += 1
        if not vid or vid in protected_ids:
            continue
        if status == "CREATED":
            ctime = _parse_iso_epoch(str(ver.get("createTime") or ""))
            if ctime is not None and (now_e - ctime) < 86400.0:
                continue  # Leave in-progress uploads < 24h old alone
        candidates.append(ver)

    reclaim_bytes = sum(int(v.get("versionBytes") or 0) for v in candidates)
    print(
        f"[firebase-storage-check] Stored versions: {stored_count} "
        f"(ignored {expired_count} expired/deleted metadata record(s)), "
        f"{len(protected_ids)} protected (active + latest {keep_n} live release(s)), "
        f"{len(candidates)} unreferenced candidate(s) "
        f"({reclaim_bytes / MIB:.2f} MiB reclaimable)."
    )
    for ver in candidates:
        vid = str(ver.get("name") or "").rsplit("/", 1)[-1]
        vbytes = int(ver.get("versionBytes") or 0)
        st = str(ver.get("status") or "")
        ftime = str(ver.get("finalizeTime") or ver.get("createTime") or "")
        prefix = "[dry-run] WOULD DELETE" if dry_run else "DELETING"
        print(f"  {prefix} {vid}  status={st:<9s}  {vbytes / MIB:7.2f} MiB  time={ftime}")
        if not dry_run:
            vpath = str(ver["name"]).lstrip("/")
            _api_request(
                "DELETE",
                f"{HOSTING_API_BASE}/{vpath}",
                token,
                quota_project=project,
            )

    if candidates and not dry_run:
        print(
            f"[firebase-storage-check] Deleted {len(candidates)} unreferenced version(s) "
            f"(~{reclaim_bytes / MIB:.2f} MiB freed)."
        )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect and govern Firebase Hosting storage usage for scexao-og."
    )
    parser.add_argument(
        "--project",
        default=os.environ.get("FIREBASE_PROJECT", "scexao-og"),
        help="Firebase project ID (default: scexao-og)",
    )
    parser.add_argument(
        "--site",
        default="scexao-og",
        help="Firebase Hosting site ID (default: scexao-og)",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "_work" / "_web_site",
        help="Directory containing firebase.json (default: _work/_web_site)",
    )
    parser.add_argument(
        "--set-retention",
        type=int,
        default=None,
        metavar="N",
        help="Set live channel retainedReleaseCount to N via Hosting REST API v1beta1",
    )
    parser.add_argument(
        "--prune-versions",
        action="store_true",
        help="Delete unreferenced historical Hosting versions via REST API v1beta1",
    )
    parser.add_argument(
        "--keep-versions",
        type=int,
        default=None,
        metavar="N",
        help="Number of recent live releases to keep protected during --prune-versions",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview REST API mutations without modifying Firebase Hosting",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit channel storage inspection summary as JSON",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fb_bin = find_firebase_bin()
    if not fb_bin:
        print(
            "Error: Firebase CLI not found (checked FIREBASE_BIN, PATH, ~/.local/bin/firebase).",
            file=sys.stderr,
        )
        return 1

    try:
        channels = _run_firebase_channel_list(
            fb_bin,
            project=args.project,
            site=args.site,
            site_dir=args.site_dir if args.site_dir.is_dir() else None,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    summary = summarize_channels(channels)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print_channel_report(args.project, args.site, summary)

    rc = 0
    if args.set_retention is not None or args.prune_versions:
        token, token_src = acquire_oauth_token()
        if args.set_retention is not None:
            rc = set_live_retention(
                project=args.project,
                site=args.site,
                retained_count=args.set_retention,
                token=token,
                token_src=token_src,
                dry_run=args.dry_run,
            )
            if rc != 0:
                return rc
        if args.prune_versions:
            effective_keep = (
                args.keep_versions
                if args.keep_versions is not None
                else args.set_retention
            )
            rc = prune_unreferenced_versions(
                project=args.project,
                site=args.site,
                channels_summary=summary,
                token=token,
                token_src=token_src,
                keep_recent=effective_keep,
                dry_run=args.dry_run,
            )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
