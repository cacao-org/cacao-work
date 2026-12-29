#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deterministic, hash-cached web media optimization and Firebase storage governance."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any
import zlib

FREE_TIER_LIMIT_BYTES: int = 10 * (1024**3)  # 10 GiB Spark Hosting limit

MP4_MIN_BYTES: int = 8 * 1024 * 1024  # 8 MiB
MP4_MAX_BITRATE_BPS: int = 6_000_000  # 6 Mbps
MP4_PROBE_MIN_BYTES: int = 256 * 1024  # Avoid probing tiny synthetic test files
MP4_MAX_WIDTH: int = 1280
MP4_CRF: int = 28
MP4_MAXRATE: str = "4500k"
MP4_BUFSIZE: str = "9000k"

PNG_MIN_BYTES: int = 120 * 1024  # 120 KiB
PNG_MAX_WIDTH: int = 1600

BINARY_STATIC_EXTS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".webm",
        ".png",
        ".webp",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".woff",
        ".woff2",
        ".pdf",
        ".gz",
        ".zip",
        ".fits",
    }
)

TEXT_GZIP_EXTS: frozenset[str] = frozenset(
    {
        ".html",
        ".htm",
        ".css",
        ".js",
        ".mjs",
        ".json",
        ".csv",
        ".tsv",
        ".txt",
        ".dat",
        ".bench",
        ".svg",
        ".xml",
        ".md",
    }
)

_BITRATE_RE = re.compile(r"bitrate:\s*(\d+)\s*kb/s")


def _sha256_prefix(path: Path, n_chars: int = 16) -> str:
    """Return the first n_chars hex characters of the SHA-256 digest of path."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def _find_ffmpeg() -> str | None:
    """Locate ffmpeg via PATH, ~/.local/bin, or imageio_ffmpeg without installing anything."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    local_cand = Path.home() / ".local" / "bin" / "ffmpeg"
    if local_cand.is_file() and os.access(local_cand, os.X_OK):
        return str(local_cand)
    try:
        import imageio_ffmpeg  # noqa: PLC0415

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except Exception:  # noqa: BLE001
        pass
    return None


def _probe_mp4_bitrate_bps(ffmpeg_exe: str, src: Path) -> int | None:
    """Probe overall MP4 bitrate in bits/sec using `ffmpeg -i` stderr output."""
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(src)],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = _BITRATE_RE.search(res.stderr or "")
    if not match:
        return None
    try:
        return int(match.group(1)) * 1000
    except ValueError:
        return None


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically write bytes to target using a sibling temp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_cache_copy(src_file: Path, cache_file: Path) -> None:
    """Atomically copy src_file into cache_file."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{cache_file.name}.", dir=str(cache_file.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src_file, tmp_path)
        os.replace(tmp_path, cache_file)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _touch_keep_orig(sentinel: Path) -> None:
    """Record that the original source file was already <= optimized size."""
    try:
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text("orig\n", encoding="utf-8")
    except OSError:
        pass


def default_media_cache_dir(out_slug_dir: Path) -> Path | None:
    """Return `<work_root>/_web_media_cache` or None when staging inside temp dirs."""
    resolved = out_slug_dir.resolve()
    tmp_roots = [Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve()]
    for troot in tmp_roots:
        try:
            resolved.relative_to(troot)
            return None
        except ValueError:
            continue
    # out_slug_dir is typically <work>/_web_site/public/<slug>
    return resolved.parent.parent.parent / "_web_media_cache"


def optimize_mp4_for_web(
    src: Path,
    dest: Path,
    cache_dir: Path | None = None,
    *,
    min_bytes: int = MP4_MIN_BYTES,
    max_bitrate_bps: int = MP4_MAX_BITRATE_BPS,
    max_width: int = MP4_MAX_WIDTH,
    crf: int = MP4_CRF,
    maxrate: str = MP4_MAXRATE,
    bufsize: str = MP4_BUFSIZE,
) -> dict[str, Any]:
    """Stage src MP4 to dest, transcoding large/high-bitrate videos with hash caching."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    src_size = src.stat().st_size

    ffmpeg_exe = _find_ffmpeg()
    if ffmpeg_exe is None:
        shutil.copy2(src, dest)
        return {
            "raw_bytes": src_size,
            "out_bytes": src_size,
            "optimized": False,
            "cached": False,
            "reason": "no_ffmpeg",
        }

    needs_transcode = src_size > min_bytes
    if not needs_transcode and src_size >= MP4_PROBE_MIN_BYTES:
        bitrate_bps = _probe_mp4_bitrate_bps(ffmpeg_exe, src)
        if bitrate_bps is not None and bitrate_bps > max_bitrate_bps:
            needs_transcode = True

    if not needs_transcode:
        shutil.copy2(src, dest)
        return {
            "raw_bytes": src_size,
            "out_bytes": src_size,
            "optimized": False,
            "cached": False,
            "reason": "below_threshold",
        }

    profile_tag = f"mp4_w{max_width}_crf{crf}_{maxrate}_v1"
    cache_file: Path | None = None
    keep_sentinel: Path | None = None
    if cache_dir is not None:
        sha16 = _sha256_prefix(src)
        cache_file = cache_dir / f"{sha16}_{profile_tag}.mp4"
        keep_sentinel = cache_dir / f"{sha16}_{profile_tag}.keep_orig"
        if cache_file.is_file():
            shutil.copy2(cache_file, dest)
            out_sz = dest.stat().st_size
            return {
                "raw_bytes": src_size,
                "out_bytes": out_sz,
                "optimized": out_sz < src_size,
                "cached": True,
                "reason": "cache_hit",
            }
        if keep_sentinel.is_file():
            shutil.copy2(src, dest)
            return {
                "raw_bytes": src_size,
                "out_bytes": src_size,
                "optimized": False,
                "cached": True,
                "reason": "cache_keep_orig",
            }

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.stem}.opt.",
        suffix=".mp4",
        dir=str(dest.parent),
    )
    os.close(fd)
    tmp_out = Path(tmp_name)
    try:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-v",
            "error",
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-maxrate",
            str(maxrate),
            "-bufsize",
            str(bufsize),
            "-pix_fmt",
            "yuv420p",
            "-vf",
            f"scale='min({int(max_width)},iw)':-2:flags=lanczos",
            "-movflags",
            "+faststart",
            "-c:a",
            "copy",
            str(tmp_out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600.0, check=False)
        if res.returncode != 0 or not tmp_out.is_file():
            tmp_out.unlink(missing_ok=True)
            shutil.copy2(src, dest)
            return {
                "raw_bytes": src_size,
                "out_bytes": src_size,
                "optimized": False,
                "cached": False,
                "reason": "ffmpeg_failed",
            }

        opt_size = tmp_out.stat().st_size
        if 0 < opt_size < src_size:
            os.replace(tmp_out, dest)
            if cache_file is not None:
                try:
                    _atomic_cache_copy(dest, cache_file)
                except OSError:
                    pass
            return {
                "raw_bytes": src_size,
                "out_bytes": opt_size,
                "optimized": True,
                "cached": False,
                "reason": "transcoded",
            }

        tmp_out.unlink(missing_ok=True)
        shutil.copy2(src, dest)
        if keep_sentinel is not None:
            _touch_keep_orig(keep_sentinel)
        return {
            "raw_bytes": src_size,
            "out_bytes": src_size,
            "optimized": False,
            "cached": False,
            "reason": "orig_smaller",
        }
    except (OSError, subprocess.SubprocessError):
        tmp_out.unlink(missing_ok=True)
        shutil.copy2(src, dest)
        return {
            "raw_bytes": src_size,
            "out_bytes": src_size,
            "optimized": False,
            "cached": False,
            "reason": "ffmpeg_error",
        }


def optimize_png_for_web(
    src: Path,
    dest: Path,
    cache_dir: Path | None = None,
    *,
    max_width: int = PNG_MAX_WIDTH,
    min_bytes: int = PNG_MIN_BYTES,
) -> dict[str, Any]:
    """Losslessly optimize PNGs > min_bytes (opaque alpha strip + Lanczos <= max_width)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    src_size = src.stat().st_size
    if src_size <= min_bytes:
        shutil.copy2(src, dest)
        return {
            "raw_bytes": src_size,
            "out_bytes": src_size,
            "optimized": False,
            "cached": False,
            "reason": "below_threshold",
        }

    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        shutil.copy2(src, dest)
        return {
            "raw_bytes": src_size,
            "out_bytes": src_size,
            "optimized": False,
            "cached": False,
            "reason": "no_pillow",
        }

    profile_tag = f"png_w{int(max_width)}_ll_v1"
    cache_file: Path | None = None
    keep_sentinel: Path | None = None
    if cache_dir is not None:
        sha16 = _sha256_prefix(src)
        cache_file = cache_dir / f"{sha16}_{profile_tag}.png"
        keep_sentinel = cache_dir / f"{sha16}_{profile_tag}.keep_orig"
        if cache_file.is_file():
            shutil.copy2(cache_file, dest)
            out_sz = dest.stat().st_size
            return {
                "raw_bytes": src_size,
                "out_bytes": out_sz,
                "optimized": out_sz < src_size,
                "cached": True,
                "reason": "cache_hit",
            }
        if keep_sentinel.is_file():
            shutil.copy2(src, dest)
            return {
                "raw_bytes": src_size,
                "out_bytes": src_size,
                "optimized": False,
                "cached": True,
                "reason": "cache_keep_orig",
            }

    try:
        with Image.open(src) as im:
            im.load()
            out = im
            if max_width > 0 and out.width > max_width:
                new_h = max(1, int(round(out.height * (max_width / out.width))))
                out = out.resize((int(max_width), new_h), Image.Resampling.LANCZOS)
            if out.mode == "RGBA":
                if out.getchannel("A").getextrema() == (255, 255):
                    out = out.convert("RGB")
            buf = io.BytesIO()
            out.save(buf, format="PNG", optimize=True, compress_level=9)
            best_bytes = buf.getvalue()

            # Exact lossless palette check when image already has <= 256 unique RGB colors.
            if out.mode == "RGB" and out.getcolors(maxcolors=256) is not None:
                pal_im = out.convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
                pbuf = io.BytesIO()
                pal_im.save(pbuf, format="PNG", optimize=True, compress_level=9)
                if pbuf.tell() < len(best_bytes):
                    best_bytes = pbuf.getvalue()
    except Exception:  # noqa: BLE001
        shutil.copy2(src, dest)
        return {
            "raw_bytes": src_size,
            "out_bytes": src_size,
            "optimized": False,
            "cached": False,
            "reason": "pillow_error",
        }

    if len(best_bytes) < src_size:
        _atomic_write_bytes(dest, best_bytes)
        if cache_file is not None:
            try:
                _atomic_write_bytes(cache_file, best_bytes)
            except OSError:
                pass
        return {
            "raw_bytes": src_size,
            "out_bytes": len(best_bytes),
            "optimized": True,
            "cached": False,
            "reason": "optimized",
        }

    shutil.copy2(src, dest)
    if keep_sentinel is not None:
        _touch_keep_orig(keep_sentinel)
    return {
        "raw_bytes": src_size,
        "out_bytes": src_size,
        "optimized": False,
        "cached": False,
        "reason": "orig_smaller",
    }


def stage_and_optimize_asset(
    src: Path,
    dest: Path,
    *,
    optimize_media: bool = True,
    cache_dir: Path | None = None,
    png_max_width: int = PNG_MAX_WIDTH,
    mp4_max_width: int = MP4_MAX_WIDTH,
) -> dict[str, Any]:
    """Copy src to dest, applying hash-cached web media optimization for MP4 and PNG."""
    if not optimize_media:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        sz = dest.stat().st_size
        return {
            "raw_bytes": sz,
            "out_bytes": sz,
            "optimized": False,
            "cached": False,
            "reason": "disabled",
        }

    ext = src.suffix.lower()
    if ext == ".mp4":
        return optimize_mp4_for_web(src, dest, cache_dir, max_width=mp4_max_width)
    if ext == ".png":
        return optimize_png_for_web(src, dest, cache_dir, max_width=png_max_width)

    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    sz = dest.stat().st_size
    return {
        "raw_bytes": sz,
        "out_bytes": sz,
        "optimized": False,
        "cached": False,
        "reason": "copied",
    }


def _estimate_hosted_file_bytes(path: Path, raw_size: int) -> int:
    """Estimate Firebase Hosting `versionBytes` (gzipped for text, 1.0x for binary)."""
    ext = path.suffix.lower()
    if ext in BINARY_STATIC_EXTS or raw_size == 0:
        return raw_size
    if ext in TEXT_GZIP_EXTS:
        try:
            # wbits=31 produces exact RFC 1952 gzip framing matching Firebase Hosting upload.
            comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=31)
            est = 0
            with path.open("rb") as fh:
                while True:
                    chunk = fh.read(256 * 1024)
                    if not chunk:
                        break
                    est += len(comp.compress(chunk))
            est += len(comp.flush())
            return min(raw_size, est)
        except OSError:
            return raw_size
    return raw_size


def summarize_site_storage(
    public_dir: Path,
    retained_releases: int = 2,
) -> dict[str, Any]:
    """Compute raw and estimated gzipped Firebase Hosting versionBytes for public_dir."""
    pub = Path(public_dir).resolve()
    retained = max(1, int(retained_releases))
    by_ext_acc: dict[str, dict[str, int]] = {}
    by_dir_acc: dict[str, dict[str, int]] = {}
    total_raw = 0
    total_est = 0
    file_count = 0

    if pub.is_dir():
        for path in sorted(pub.rglob("*")):
            if not path.is_file():
                continue
            try:
                raw_sz = path.stat().st_size
            except OSError:
                continue
            est_sz = _estimate_hosted_file_bytes(path, raw_sz)
            file_count += 1
            total_raw += raw_sz
            total_est += est_sz

            ext = path.suffix.lower() or "<none>"
            e_ent = by_ext_acc.setdefault(ext, {"count": 0, "raw_bytes": 0, "est_bytes": 0})
            e_ent["count"] += 1
            e_ent["raw_bytes"] += raw_sz
            e_ent["est_bytes"] += est_sz

            rel = path.relative_to(pub)
            top = rel.parts[0] if len(rel.parts) > 1 else "<root>"
            d_ent = by_dir_acc.setdefault(top, {"count": 0, "raw_bytes": 0, "est_bytes": 0})
            d_ent["count"] += 1
            d_ent["raw_bytes"] += raw_sz
            d_ent["est_bytes"] += est_sz

    by_ext = dict(
        sorted(by_ext_acc.items(), key=lambda kv: kv[1]["est_bytes"], reverse=True)
    )
    by_top_dir = dict(
        sorted(by_dir_acc.items(), key=lambda kv: kv[1]["est_bytes"], reverse=True)
    )
    worst_retained = total_est * retained
    return {
        "public_dir": str(pub),
        "file_count": file_count,
        "total_raw_bytes": total_raw,
        "estimated_version_bytes": total_est,
        "by_ext": by_ext,
        "by_top_dir": by_top_dir,
        "retained_releases": retained,
        "worst_case_retained_bytes": worst_retained,
        "free_tier_limit_bytes": FREE_TIER_LIMIT_BYTES,
        "pct_of_free_tier": (
            (100.0 * worst_retained / FREE_TIER_LIMIT_BYTES)
            if FREE_TIER_LIMIT_BYTES > 0
            else 0.0
        ),
    }


def format_storage_summary(
    summary: dict[str, Any],
    *,
    max_top_dirs: int = 8,
) -> str:
    """Format a summarize_site_storage() result as a crisp console table."""
    mib = 1024.0 * 1024.0
    gib = 1024.0 * 1024.0 * 1024.0
    raw_mib = float(summary["total_raw_bytes"]) / mib
    est_mib = float(summary["estimated_version_bytes"]) / mib
    est_mb = float(summary["estimated_version_bytes"]) / 1_000_000.0
    ret_n = int(summary["retained_releases"])
    worst_mib = float(summary["worst_case_retained_bytes"]) / mib
    limit_gib = float(summary["free_tier_limit_bytes"]) / gib
    pct = float(summary["pct_of_free_tier"])

    lines = [
        "[storage-budget] Firebase Hosting Site Storage Summary",
        f"  Public dir    : {summary['public_dir']}",
        f"  Files         : {summary['file_count']}",
        f"  Raw size      : {raw_mib:8.2f} MiB",
        f"  Est. version  : {est_mib:8.2f} MiB ({est_mb:.2f} MB gzipped versionBytes)",
        f"  Worst-case {ret_n}x : {worst_mib:8.2f} MiB / {limit_gib:.1f} GiB "
        f"({pct:.2f}% of Spark free tier)",
        "  By extension  :",
    ]
    by_ext: dict[str, dict[str, int]] = summary.get("by_ext") or {}
    for ext, info in by_ext.items():
        lines.append(
            f"    {ext:<8s}  {info['count']:4d} files  "
            f"raw {info['raw_bytes'] / mib:7.2f} MiB  "
            f"est {info['est_bytes'] / mib:7.2f} MiB"
        )
    by_dir: dict[str, dict[str, int]] = summary.get("by_top_dir") or {}
    if by_dir:
        lines.append(f"  Largest top dirs (top {min(max_top_dirs, len(by_dir))}):")
        for idx, (dname, info) in enumerate(by_dir.items()):
            if idx >= max_top_dirs:
                break
            lines.append(
                f"    {dname:<40s}  {info['count']:3d} files  "
                f"est {info['est_bytes'] / mib:7.2f} MiB"
            )
    return "\n".join(lines)
