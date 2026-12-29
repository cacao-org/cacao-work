#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pure-stdlib Modal Self-Response Matrix (selfRM) FITS & metrics extractor."""

from __future__ import annotations

import array
import base64
import csv
import math
from pathlib import Path
import sys

_STAGE_SPECS: tuple[tuple[int, str, str, float, str], ...] = (
    (1, "stage1_ao3k", "Stage 1 (AO3k, 1 kHz NIR)", 1000.0, "#d97706"),
    (2, "stage2_scexao", "Stage 2 (SCExAO, 2 kHz Vis)", 2000.0, "#1d4ed8"),
    (3, "stage3_llowfs", "Stage 3 (LLOWFS, 500 Hz Z2..Z15)", 500.0, "#059669"),
)

_MAX_CUBE_MODES = 128


def _sf(val: object) -> float | None:
    if val is None or val == "":
        return None
    try:
        v = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _r(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, digits)


def _read_fits_3d_corner(
    fits_path: Path,
    max_n1: int,
    max_n2: int,
    max_n3: int,
) -> tuple[tuple[int, int, int], list[list[list[float]]]] | None:
    """Read only the [0:c3, 0:c2, 0:c1] corner of a 3D big-endian IEEE float FITS cube.

    FITS stores (NAXIS1, NAXIS2, NAXIS3) with NAXIS1 varying fastest, so in
    standard row-major (z, row, col) order we seek straight to each active row
    without loading 100+ MB full-basis FITS cubes into memory.
    """
    if not fits_path.is_file():
        return None
    try:
        with fits_path.open("rb") as fh:
            cards: list[str] = []
            found_end = False
            while not found_end:
                blk = fh.read(2880)
                if len(blk) < 2880:
                    return None
                for off in range(0, 2880, 80):
                    card = blk[off : off + 80].decode("ascii", errors="ignore")
                    cards.append(card)
                    if card[:8].strip() == "END":
                        found_end = True
                        break
            data_offset = fh.tell()

            meta: dict[str, str] = {}
            for card in cards:
                key = card[:8].strip()
                if len(card) >= 10 and card[8:10] == "= ":
                    meta[key] = card[10:].split("/", 1)[0].strip()

            bitpix = int(meta.get("BITPIX", "0"))
            naxis = int(meta.get("NAXIS", "0"))
            if naxis != 3 or bitpix not in (-32, -64):
                return None
            n1 = int(meta.get("NAXIS1", "0"))
            n2 = int(meta.get("NAXIS2", "0"))
            n3 = int(meta.get("NAXIS3", "0"))
            if n1 <= 0 or n2 <= 0 or n3 <= 0:
                return None
            bscale = float(meta.get("BSCALE", "1.0"))
            bzero = float(meta.get("BZERO", "0.0"))
            has_scale = bscale != 1.0 or bzero != 0.0

            tcode = "f" if bitpix == -32 else "d"
            elem_sz = 4 if bitpix == -32 else 8
            c1 = min(n1, max_n1)
            c2 = min(n2, max_n2)
            c3 = min(n3, max_n3)
            if c1 <= 0 or c2 <= 0 or c3 <= 0:
                return None

            cube: list[list[list[float]]] = []
            for z in range(c3):
                plane: list[list[float]] = []
                z_base = z * n2
                for r in range(c2):
                    pos = data_offset + (z_base + r) * n1 * elem_sz
                    fh.seek(pos)
                    raw = fh.read(c1 * elem_sz)
                    if len(raw) < c1 * elem_sz:
                        return None
                    arr = array.array(tcode)
                    arr.frombytes(raw)
                    if sys.byteorder == "little":
                        arr.byteswap()
                    if has_scale:
                        plane.append([float(v) * bscale + bzero for v in arr])
                    else:
                        plane.append([float(v) for v in arr])
                cube.append(plane)
            return (n3, n2, n1), cube
    except (OSError, ValueError):
        return None


def _quantize_cube_int16_b64(
    cube: list[list[list[float]]],
) -> tuple[float, str]:
    """Encode 3D float cube [z][poked][sensed] as little-endian signed int16 + base64."""
    vmax = 0.0
    for plane in cube:
        for row in plane:
            for v in row:
                av = abs(v)
                if math.isfinite(av) and av > vmax:
                    vmax = av
    scale = vmax if vmax > 1.0e-6 else 1.0
    inv = 32767.0 / scale
    qvals = array.array("h")
    for plane in cube:
        for row in plane:
            for v in row:
                if not math.isfinite(v):
                    qvals.append(0)
                else:
                    q = int(round(v * inv))
                    if q > 32767:
                        q = 32767
                    elif q < -32767:
                        q = -32767
                    qvals.append(q)
    if sys.byteorder != "little":
        qvals.byteswap()
    return round(scale, 6), base64.b64encode(qvals.tobytes()).decode("ascii")


def _active_z_count(cube: list[list[list[float]]]) -> int:
    """Return active leading z-slice count (dropping trailing zero-padded slices)."""
    last = -1
    for z, plane in enumerate(cube):
        hit = False
        for row in plane:
            for v in row:
                if abs(v) > 1.0e-6:
                    hit = True
                    break
            if hit:
                break
        if hit:
            last = z
    return last + 1 if last >= 0 else len(cube)


def _compute_offdiag_rms_by_z(cube: list[list[list[float]]]) -> list[float]:
    """Compute per-lag off-diagonal RMS across cube[z][poked][sensed]."""
    out: list[float] = []
    for plane in cube:
        n = len(plane)
        if n <= 1:
            out.append(0.0)
            continue
        s2 = 0.0
        cnt = 0
        for i in range(n):
            row = plane[i]
            for j in range(len(row)):
                if i != j:
                    v = row[j]
                    if math.isfinite(v):
                        s2 += v * v
                        cnt += 1
        out.append(round(math.sqrt(s2 / max(cnt, 1)), 5))
    return out


def _top_crosstalk_pairs(
    sky_plane: list[list[float]],
    cal_plane: list[list[float]] | None,
    limit: int = 10,
) -> list[dict[str, object]]:
    """Find strongest off-diagonal (poked DM mode, sensed WFS mode) crosstalk pairs."""
    n = len(sky_plane)
    cands: list[tuple[float, int, int, float, float]] = []
    for poked in range(n):
        row = sky_plane[poked]
        cal_row = cal_plane[poked] if (cal_plane is not None and poked < len(cal_plane)) else None
        for sensed in range(len(row)):
            if poked == sensed:
                continue
            sv = row[sensed]
            if not math.isfinite(sv):
                continue
            av = abs(sv)
            if av <= 1.0e-5:
                continue
            cv = cal_row[sensed] if (cal_row is not None and sensed < len(cal_row)) else 0.0
            cands.append((av, poked, sensed, sv, cv))
    cands.sort(reverse=True)
    return [
        {
            "poked": p,
            "sensed": s,
            "sky": round(sv, 4),
            "cal": round(cv, 4),
        }
        for _, p, s, sv, cv in cands[:limit]
    ]


def _write_selfrm_csv(out_slug_dir: Path, stages_summary: list[dict[str, object]]) -> Path | None:
    """Write downloadable per-mode calibration & on-sky optical-gain CSV."""
    rows: list[list[object]] = []
    for st in stages_summary:
        snum = int(st.get("stage") or 0)
        slbl = str(st.get("short_label") or f"Stage {snum}")
        c_d = st.get("cal_diag")
        s_d = st.get("sky_diag")
        s_sm = st.get("sky_diag_smooth")
        r_sm = st.get("og_ratio_smooth")
        if not (isinstance(c_d, list) and isinstance(s_d, list)):
            continue
        n = min(len(c_d), len(s_d))
        for m in range(n):
            cv = _sf(c_d[m])
            sv = _sf(s_d[m])
            ratio = (sv / max(cv, 0.20)) if (cv is not None and sv is not None) else None
            ssm_v = _sf(s_sm[m]) if isinstance(s_sm, list) and m < len(s_sm) else None
            rsm_v = _sf(r_sm[m]) if isinstance(r_sm, list) and m < len(r_sm) else None
            rows.append(
                [
                    snum,
                    slbl,
                    m,
                    f"{cv:.6f}" if cv is not None else "",
                    f"{sv:.6f}" if sv is not None else "",
                    f"{ssm_v:.6f}" if ssm_v is not None else "",
                    f"{ratio:.6f}" if ratio is not None else "",
                    f"{rsm_v:.6f}" if rsm_v is not None else "",
                ]
            )
    if not rows:
        return None
    csv_path = out_slug_dir / "selfrm_optical_gain.csv"
    try:
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "stage",
                    "stage_label",
                    "mode_idx",
                    "cal_diag",
                    "sky_diag",
                    "sky_diag_smooth",
                    "og_ratio",
                    "og_ratio_smooth",
                ]
            )
            w.writerows(rows)
        return csv_path
    except OSError:
        return None


def extract_selfrm_data(
    report_dir: Path,
    out_slug_dir: Path,
    metrics_data: dict[str, object],
    *,
    write_csv: bool = True,
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    """Extract selfRM summary metadata + interactive JS cube payload.

    Returns ``(summary_meta, js_payload)``.
    - ``summary_meta`` is lightweight (scalars + 1D curves, no base64 cubes) for
      HTML tables, KPI cards, and Overview badges.
    - ``js_payload`` includes quantized ``int16`` active 3D sub-cubes
      ``[z][poked][sensed]`` when the ``selfRM_{calib,onsky}_stg*.fits`` files are
      present in ``report_dir`` (and falls back cleanly to 1D-only curves when
      only ``ao3k_scexao_metrics.json`` is available).
    """
    loops = metrics_data.get("loops")
    if not isinstance(loops, dict):
        return None, None

    sa = metrics_data.get("star_and_atmosphere")
    seeing = _sf(sa.get("seeing_arcsec_500nm")) if isinstance(sa, dict) else None

    stages_summary: list[dict[str, object]] = []
    stages_js: list[dict[str, object]] = []
    any_cubes = False

    for stg_num, stg_key, label, default_hz, color in _STAGE_SPECS:
        ld = loops.get(stg_key)
        if not isinstance(ld, dict):
            continue
        sr = ld.get("selfrm")
        if not isinstance(sr, dict):
            continue
        m_cnt = int(sr.get("n_modes_probed") or 0)
        zsize = int(sr.get("zsize") or 0)
        if m_cnt <= 0 or zsize <= 0:
            continue

        phys_hz = _sf(ld.get("phys_rate_hz")) or default_hz
        z_cal = int(sr.get("z_cal_slice") or 0)
        z_sky = int(sr.get("z_sky_slice") or 0)

        cal_diag = [_r(_sf(v), 5) for v in (sr.get("cal_diag") or [])]
        sky_diag = [_r(_sf(v), 5) for v in (sr.get("sky_diag") or [])]
        sky_smooth = [_r(_sf(v), 5) for v in (sr.get("sky_diag_smooth") or [])]
        og_smooth = [_r(_sf(v), 5) for v in (sr.get("og_ratio_smooth") or [])]
        trace_cal = [_r(_sf(v), 5) for v in (sr.get("trace_cal_mean") or [])]
        trace_lo = [_r(_sf(v), 5) for v in (sr.get("trace_sky_low") or [])]
        trace_hi = [_r(_sf(v), 5) for v in (sr.get("trace_sky_high") or [])]

        short_label = (
            "Stage 1 (AO3k)"
            if stg_num == 1
            else ("Stage 2 (SCExAO)" if stg_num == 2 else "Stage 3 (LLOWFS)")
        )

        st_base: dict[str, object] = {
            "stage": stg_num,
            "key": stg_key,
            "label": label,
            "short_label": short_label,
            "color": color,
            "rate_hz": round(phys_hz, 1),
            "dt_ms": round(1000.0 / max(phys_hz, 1.0), 4),
            "n_modes_probed": m_cnt,
            "zsize": zsize,
            "z_cal_slice": z_cal,
            "z_sky_slice": z_sky,
            "cal_diag_mean": _r(_sf(sr.get("cal_diag_mean")), 4),
            "cal_diag_std": _r(_sf(sr.get("cal_diag_std")), 4),
            "cal_offdiag_rms": _r(_sf(sr.get("cal_offdiag_rms")), 5),
            "sky_og_mean": _r(_sf(sr.get("sky_og_mean")), 4),
            "sky_og_ratio_mean": _r(_sf(sr.get("sky_og_ratio_mean")), 4),
            "sky_og_tt": _r(_sf(sr.get("sky_og_tt")), 4),
            "sky_og_low": _r(_sf(sr.get("sky_og_low")), 4),
            "sky_og_high": _r(_sf(sr.get("sky_og_high")), 4),
            "sky_ratio_tt": _r(_sf(sr.get("sky_ratio_tt")), 4),
            "sky_ratio_low": _r(_sf(sr.get("sky_ratio_low")), 4),
            "sky_ratio_high": _r(_sf(sr.get("sky_ratio_high")), 4),
            "sky_offdiag_rms": _r(_sf(sr.get("sky_offdiag_rms")), 5),
            "cal_diag": cal_diag,
            "sky_diag": sky_diag,
            "sky_diag_smooth": sky_smooth,
            "og_ratio_smooth": og_smooth,
            "trace_cal_mean": trace_cal,
            "trace_sky_low": trace_lo,
            "trace_sky_high": trace_hi,
        }

        st_js = dict(st_base)
        cube_n = min(m_cnt, _MAX_CUBE_MODES)
        z_cal_hint = int(sr.get("zsize_cal") or zsize)
        z_read = max(zsize, z_cal_hint, 64)
        cal_fits = report_dir / f"selfRM_calib_stg{stg_num}.fits"
        sky_fits = report_dir / f"selfRM_onsky_stg{stg_num}.fits"
        cal_parsed = _read_fits_3d_corner(cal_fits, cube_n, cube_n, z_read)
        sky_parsed = _read_fits_3d_corner(sky_fits, cube_n, cube_n, z_read)

        if cal_parsed is not None and sky_parsed is not None:
            _, cal_cube_raw = cal_parsed
            _, sky_cube_raw = sky_parsed
            actual_cal_z = _active_z_count(cal_cube_raw)
            actual_sky_z = _active_z_count(sky_cube_raw)
            actual_n = min(
                len(cal_cube_raw[0]),
                len(cal_cube_raw[0][0]),
                len(sky_cube_raw[0]),
                len(sky_cube_raw[0][0]),
            )
            cal_cube = [
                [row[:actual_n] for row in plane[:actual_n]]
                for plane in cal_cube_raw[:actual_cal_z]
            ]
            sky_cube = [
                [row[:actual_n] for row in plane[:actual_n]]
                for plane in sky_cube_raw[:actual_sky_z]
            ]

            cal_vmax, cal_b64 = _quantize_cube_int16_b64(cal_cube)
            sky_vmax, sky_b64 = _quantize_cube_int16_b64(sky_cube)
            z_sky_eff = min(max(0, z_sky), actual_sky_z - 1)
            z_cal_eff = min(max(0, z_cal), actual_cal_z - 1)
            top_pairs = _top_crosstalk_pairs(
                sky_cube[z_sky_eff], cal_cube[z_cal_eff], limit=10
            )
            st_js["has_cubes"] = True
            st_js["cube_n"] = actual_n
            st_js["cube_z"] = actual_sky_z
            st_js["cal_z"] = actual_cal_z
            st_js["sky_z"] = actual_sky_z
            st_js["cal_vmax"] = cal_vmax
            st_js["sky_vmax"] = sky_vmax
            st_js["cal_b64"] = cal_b64
            st_js["sky_b64"] = sky_b64
            st_js["trace_cal_offrms"] = _compute_offdiag_rms_by_z(cal_cube)
            st_js["trace_sky_offrms"] = _compute_offdiag_rms_by_z(sky_cube)
            st_js["top_pairs"] = top_pairs
            st_base["has_cubes"] = True
            st_base["cube_n"] = actual_n
            st_base["cube_z"] = actual_sky_z
            st_base["cal_z"] = actual_cal_z
            st_base["sky_z"] = actual_sky_z
            any_cubes = True
        else:
            st_js["has_cubes"] = False
            st_base["has_cubes"] = False

        stages_summary.append(st_base)
        stages_js.append(st_js)

    if not stages_summary:
        return None, None

    csv_written = _write_selfrm_csv(out_slug_dir, stages_summary) if write_csv else None
    summary_meta: dict[str, object] = {
        "seeing_arcsec": _r(seeing, 2),
        "has_cubes": any_cubes,
        "has_csv": (csv_written is not None) or (out_slug_dir / "selfrm_optical_gain.csv").is_file(),
        "stages": stages_summary,
    }
    js_payload: dict[str, object] = {
        "seeing_arcsec": _r(seeing, 2),
        "has_cubes": any_cubes,
        "stages": stages_js,
    }
    return summary_meta, js_payload
