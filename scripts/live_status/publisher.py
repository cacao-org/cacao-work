#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Authenticated Firebase Realtime Database REST publisher with token caching."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

DEFAULT_RTDB_URL = "https://scexao-og-default-rtdb.firebaseio.com"
DEFAULT_RTDB_PATH = "live_status"


def find_gcloud_bin() -> str | None:
    """Locate the gcloud CLI binary."""
    env_bin = os.environ.get("GCLOUD_BIN")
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


class OAuthTokenProvider:
    """Provide cached Google OAuth2 Bearer tokens via gcloud auth print-access-token."""

    def __init__(
        self,
        *,
        gcloud_bin: str | None = None,
        refresh_after_s: float = 2700.0,
    ) -> None:
        self._gcloud = gcloud_bin or find_gcloud_bin()
        self._refresh_after_s = refresh_after_s
        self._token: str = ""
        self._fetched_at: float = 0.0

    def get_token(self, *, force_refresh: bool = False) -> str:
        env_tok = os.environ.get("FIREBASE_OAUTH_TOKEN", "").strip()
        if env_tok:
            return env_tok
        now = time.monotonic()
        if (
            not force_refresh
            and self._token
            and (now - self._fetched_at) < self._refresh_after_s
        ):
            return self._token
        if not self._gcloud:
            raise RuntimeError(
                "gcloud binary not found (set GCLOUD_BIN or install gcloud CLI)"
            )
        res = subprocess.run(
            [self._gcloud, "auth", "print-access-token"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            raise RuntimeError(
                f"gcloud auth print-access-token failed: {res.stderr.strip()}"
            )
        self._token = res.stdout.strip().splitlines()[0]
        self._fetched_at = now
        return self._token


class RtdbPublisher:
    """Publish live status JSON snapshots to Firebase Realtime Database."""

    def __init__(
        self,
        *,
        rtdb_url: str = DEFAULT_RTDB_URL,
        rtdb_path: str = DEFAULT_RTDB_PATH,
        token_provider: OAuthTokenProvider | None = None,
        local_json: Path | None = None,
        timeout_s: float = 8.0,
    ) -> None:
        self.rtdb_url = rtdb_url.rstrip("/")
        self.rtdb_path = rtdb_path.strip("/")
        self.endpoint = f"{self.rtdb_url}/{self.rtdb_path}.json"
        self.token_provider = token_provider or OAuthTokenProvider()
        self.local_json = local_json
        self.timeout_s = timeout_s

    def publish(self, payload: dict[str, Any], *, dry_run: bool = False) -> bool:
        """Write payload locally (optional) and PUT it to Firebase RTDB."""
        body_str = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
        if self.local_json is not None:
            self._write_local(body_str)
        if dry_run:
            return True

        body = body_str.encode("utf-8")
        for attempt in range(2):
            token = self.token_provider.get_token(force_refresh=(attempt == 1))
            req = urllib.request.Request(
                self.endpoint,
                data=body,
                method="PUT",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json; charset=utf-8",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    if 200 <= resp.status < 300:
                        return True
                    raise RuntimeError(f"RTDB HTTP {resp.status}")
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403) and attempt == 0:
                    continue
                print(
                    f"[cacao-live-status] RTDB PUT failed (HTTP {exc.code}): {exc.reason}",
                    file=sys.stderr,
                    flush=True,
                )
                return False
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                print(
                    f"[cacao-live-status] RTDB network error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                return False
        return False

    def _write_local(self, body_str: str) -> None:
        assert self.local_json is not None
        try:
            self.local_json.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.local_json.with_suffix(self.local_json.suffix + ".tmp")
            tmp.write_text(body_str + "\n", encoding="utf-8")
            tmp.replace(self.local_json)
        except OSError as exc:
            print(
                f"[cacao-live-status] Failed writing local JSON mirror: {exc}",
                file=sys.stderr,
                flush=True,
            )
