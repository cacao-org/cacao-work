#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Authenticated Firebase RTDB REST + SSE client and tier quota helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import http.client
import json
import sys
import time
from typing import Any, Iterator
import urllib.error
import urllib.parse
import urllib.request

from live_status.publisher import DEFAULT_RTDB_URL, OAuthTokenProvider

TIERS: dict[str, dict[str, Any]] = {
    "collaborator": {
        "daily_quota": 5,
        "max_queued": 1,
        "max_phys_time": 30.0,
        "priority": 10,
    },
    "group": {
        "daily_quota": 15,
        "max_queued": 2,
        "max_phys_time": 45.0,
        "priority": 5,
    },
    "admin": {
        "daily_quota": 1000,
        "max_queued": 10,
        "max_phys_time": 60.0,
        "priority": 0,
    },
}


def get_tier_policy(tier: str) -> dict[str, Any]:
    """Return quota and priority defaults for a named user tier."""
    return dict(TIERS.get(str(tier or "").lower(), TIERS["collaborator"]))


def utc_day_str(epoch: float | None = None) -> str:
    """Return YYYY-MM-DD in UTC for daily quota accounting."""
    ts = time.time() if epoch is None else epoch
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def iso_utc(epoch: float | None = None) -> str:
    """Return ISO-8601 UTC timestamp string."""
    ts = time.time() if epoch is None else epoch
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class RtdbClient:
    """Authenticated Firebase Realtime Database REST + SSE client."""

    def __init__(
        self,
        *,
        rtdb_url: str = DEFAULT_RTDB_URL,
        token_provider: OAuthTokenProvider | None = None,
        timeout_s: float = 12.0,
    ) -> None:
        self.rtdb_url = rtdb_url.rstrip("/")
        self.token_provider = token_provider or OAuthTokenProvider()
        self.timeout_s = timeout_s

    def _endpoint(self, path: str, query: dict[str, str] | None = None) -> str:
        clean = path.strip("/")
        url = f"{self.rtdb_url}/{clean}.json" if clean else f"{self.rtdb_url}/.json"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        return url

    def _request(
        self,
        method: str,
        path: str,
        payload: Any = None,
        *,
        query: dict[str, str] | None = None,
    ) -> Any:
        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

        url = self._endpoint(path, query=query)
        last_err: Exception | None = None
        for attempt in range(2):
            token = self.token_provider.get_token(force_refresh=(attempt == 1))
            headers = {"Authorization": f"Bearer {token}"}
            if body is not None:
                headers["Content-Type"] = "application/json; charset=utf-8"
            req = urllib.request.Request(url, data=body, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = resp.read().decode("utf-8", errors="replace").strip()
                    if not raw or raw == "null":
                        return None
                    return json.loads(raw)
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (401, 403) and attempt == 0:
                    continue
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:200]
                except OSError:
                    pass
                raise RuntimeError(
                    f"RTDB {method} /{path.strip('/')} failed (HTTP {exc.code}): "
                    f"{detail or exc.reason}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                raise RuntimeError(
                    f"RTDB {method} /{path.strip('/')} network error: {exc}"
                ) from exc
        raise RuntimeError(f"RTDB {method} failed: {last_err}")

    def get(self, path: str, *, shallow: bool = False) -> Any:
        query = {"shallow": "true"} if shallow else None
        return self._request("GET", path, query=query)

    def put(self, path: str, data: Any) -> Any:
        return self._request("PUT", path, payload=data)

    def patch(self, path: str, data: dict[str, Any]) -> Any:
        return self._request("PATCH", path, payload=data)

    def delete(self, path: str) -> None:
        self._request("DELETE", path)

    def stream_events(
        self,
        path: str,
        stop_flag: list[bool],
        *,
        read_timeout_s: float = 35.0,
    ) -> Iterator[tuple[str, Any]]:
        """Yield (event_name, parsed_data) tuples from an RTDB SSE stream until closed/stopped."""
        parsed = urllib.parse.urlparse(self._endpoint(path))
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        req_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        token = self.token_provider.get_token()

        conn_cls = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = conn_cls(host, port, timeout=read_timeout_s)
        try:
            conn.request(
                "GET",
                req_path,
                headers={
                    "Accept": "text/event-stream",
                    "Authorization": f"Bearer {token}",
                    "Cache-Control": "no-cache",
                },
            )
            resp = conn.getresponse()
            if resp.status in (301, 302, 307, 308):
                loc = resp.getheader("Location")
                if loc:
                    conn.close()
                    rparsed = urllib.parse.urlparse(loc)
                    rhost = rparsed.hostname or host
                    rport = rparsed.port or (443 if rparsed.scheme == "https" else 80)
                    rpath = rparsed.path + (f"?{rparsed.query}" if rparsed.query else "")
                    conn = conn_cls(rhost, rport, timeout=read_timeout_s)
                    conn.request(
                        "GET",
                        rpath,
                        headers={
                            "Accept": "text/event-stream",
                            "Authorization": f"Bearer {token}",
                            "Cache-Control": "no-cache",
                        },
                    )
                    resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"RTDB SSE HTTP {resp.status}: {resp.reason}")

            event_name = "message"
            data_lines: list[str] = []
            while not stop_flag[0]:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        raw_data = "\n".join(data_lines)
                        data_lines = []
                        if event_name == "keep-alive":
                            event_name = "message"
                            continue
                        if event_name in ("cancel", "auth_revoked"):
                            yield (event_name, raw_data)
                            break
                        try:
                            obj = json.loads(raw_data)
                        except json.JSONDecodeError:
                            obj = raw_data
                        yield (event_name, obj)
                    event_name = "message"
                    continue
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())
        except (TimeoutError, OSError, http.client.HTTPException) as exc:
            if not stop_flag[0]:
                print(
                    f"[sim-queue] RTDB SSE interrupted ({exc}); will fall back / reconnect",
                    file=sys.stderr,
                    flush=True,
                )
        finally:
            try:
                conn.close()
            except OSError:
                pass
