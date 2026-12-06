#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pure-stdlib extractor for the interactive Wind Layers Recovery vs. Truth Animator.

Reads ``windlayers_summary.json``, optional ``wl1_history.csv`` / ``wl1_meta.json``,
and optional velocity-map filmstrips (``wl1_vmap_hist.bin`` from ``mlt-windlayers
.vmap_hist`` or per-regime ``wl1_vmap{k,i,x}_<tag>.fits`` snapshots) to produce a
compact ``windlayers_anim_data.js`` payload compatible with both ``file://`` and
Firebase Hosting.
"""

from __future__ import annotations

import array
import base64
import csv
import math
from pathlib import Path
import struct
import sys

from .common import load_json_safe


def _sf(val: object) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _r(val: float | None, nd: int = 2) -> float | None:
    return round(val, nd) if val is not None else None


def _read_fits_2d_f32_with_hdr(
    fits_path: Path,
) -> tuple[int, int, array.array, dict[str, str]] | None:
    """Read a 2D big-endian IEEE float FITS image and header without external deps."""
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

            meta: dict[str, str] = {}
            for card in cards:
                key = card[:8].strip()
                if len(card) >= 10 and card[8:10] == "= ":
                    meta[key] = card[10:].split("/", 1)[0].strip()

            bitpix = int(meta.get("BITPIX", "0"))
            naxis = int(meta.get("NAXIS", "0"))
            if naxis != 2 or bitpix not in (-32, -64):
                return None
            naxis1 = int(meta.get("NAXIS1", "0"))
            naxis2 = int(meta.get("NAXIS2", "0"))
            if naxis1 <= 0 or naxis2 <= 0:
                return None
            bscale = float(meta.get("BSCALE", "1.0"))
            bzero = float(meta.get("BZERO", "0.0"))

            tcode = "f" if bitpix == -32 else "d"
            elem_sz = 4 if bitpix == -32 else 8
            n_elems = naxis1 * naxis2
            raw = fh.read(n_elems * elem_sz)
            if len(raw) < n_elems * elem_sz:
                return None
    except (OSError, ValueError):
        return None

    arr = array.array(tcode)
    arr.frombytes(raw)
    if sys.byteorder == "little":
        arr.byteswap()
    if bitpix == -64 or bscale != 1.0 or bzero != 0.0:
        out = array.array("f", (float(v) * bscale + bzero for v in arr))
    else:
        out = arr
    return naxis1, naxis2, out, meta


def _transform_gt_layers(
    base_gt: list[dict[str, float | int | str]],
    reg_spd: float,
    reg_rot: float,
    ws_eff: float | None,
    wd_eff: float | None,
    be_eff: float,
    use_pert: bool,
) -> list[dict[str, float]]:
    """Exact BL/FA MMSE + burst partition matching cacaosim tlm_loaders.py."""
    c_bl = sum(float(g["cn2_frac"]) for g in base_gt if float(g["alt_agl_m"]) <= 2000.0)
    c_fa = sum(float(g["cn2_frac"]) for g in base_gt if float(g["alt_agl_m"]) > 2000.0)
    c_tot = max(c_bl + c_fa, 1e-9)
    c_bl /= c_tot
    c_fa /= c_tot

    var_bl_d = (0.78 * 22.0) ** 2 + (0.62 * 10.0) ** 2
    var_fa_d = (0.78 * 10.0) ** 2 + (0.62 * 5.0) ** 2
    den_d = max((c_bl ** 2) * var_bl_d + (c_fa ** 2) * var_fa_d, 1e-9)
    g_bl_d_mmse = (c_bl * var_bl_d) / den_d
    g_fa_d_mmse = (c_fa * var_fa_d) / den_d

    var_bl_s = (0.78 * 0.22) ** 2 + (0.62 * 0.12) ** 2
    var_fa_s = (0.78 * 0.14) ** 2 + (0.62 * 0.08) ** 2
    den_s = max((c_bl ** 2) * var_bl_s + (c_fa ** 2) * var_fa_s, 1e-9)
    g_bl_s_mmse = (c_bl * var_bl_s) / den_s
    g_fa_s_mmse = (c_fa * var_fa_s) / den_s

    w_b_norm = max(c_bl * 1.0 + c_fa * 0.35, 1e-9)
    g_bl_b = 1.0 / w_b_norm
    g_fa_b = 0.35 / w_b_norm

    g_frac = min(1.0, max(0.0, float(be_eff) * 1.5))
    g_bl_d = (1.0 - g_frac) * g_bl_d_mmse + g_frac * g_bl_b
    g_fa_d = (1.0 - g_frac) * g_fa_d_mmse + g_frac * g_fa_b
    g_bl_s = (1.0 - g_frac) * g_bl_s_mmse + g_frac * g_bl_b
    g_fa_s = (1.0 - g_frac) * g_fa_s_mmse + g_frac * g_fa_b

    has_pert = (
        use_pert
        and ws_eff is not None
        and wd_eff is not None
        and math.isfinite(ws_eff)
        and math.isfinite(wd_eff)
    )
    delta_spd = (ws_eff - reg_spd) if (has_pert and ws_eff is not None) else 0.0
    delta_deg = (wd_eff - reg_rot) if (has_pert and wd_eff is not None) else 0.0

    out: list[dict[str, float]] = []
    for g in base_gt:
        vx0 = float(g["vx_mps"])
        vy0 = float(g["vy_mps"])
        is_bl = float(g["alt_agl_m"]) <= 2000.0
        spdk = max(0.25, min(4.0, reg_spd + (g_bl_s if is_bl else g_fa_s) * delta_spd))
        degk = reg_rot + (g_bl_d if is_bl else g_fa_d) * delta_deg
        rad = math.radians(degk)
        cs, sn = math.cos(rad), math.sin(rad)
        vx = spdk * (cs * vx0 - sn * vy0)
        vy = spdk * (sn * vx0 + cs * vy0)
        out.append({"vx": vx, "vy": vy, "spd": math.hypot(vx, vy)})
    return out


def _bulk_from_xy_w(
    vxs: list[float], vys: list[float], ws: list[float]
) -> tuple[float, float, float, float, float] | None:
    wsum = sum(w for w in ws if w > 0.0)
    if wsum <= 1e-12:
        return None
    mx = sum(w * x for x, w in zip(vxs, ws) if w > 0.0) / wsum
    my = sum(w * y for y, w in zip(vys, ws) if w > 0.0) / wsum
    v2 = sum(
        w * ((x - mx) ** 2 + (y - my) ** 2)
        for x, y, w in zip(vxs, vys, ws)
        if w > 0.0
    ) / wsum
    spd = math.hypot(mx, my)
    ang = (math.degrees(math.atan2(my, mx)) + 360.0) % 360.0
    return mx, my, spd, ang, math.sqrt(max(0.0, v2))


def _load_wl_history_csv(
    hist_fp: Path, meta: dict[str, object], phys_time_s: float, frate_hz: float
) -> tuple[list[dict[str, object]], int | None] | None:
    """Parse wl1_history.csv and apply majority-polarity ksign reconciliation."""
    if not hist_fp.is_file():
        return None
    sci_start = _sf(meta.get("sci_start_wfs_cnt0"))
    sci_end = _sf(meta.get("sci_end_wfs_cnt0"))
    frate = _sf(meta.get("frate_hz")) or frate_hz or 1000.0
    if frate <= 0.0:
        frate = 1000.0

    grouped: dict[int, dict[str, object]] = {}
    order: list[int] = []
    try:
        with hist_fp.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "update_idx" not in reader.fieldnames:
                return None
            for row in reader:
                try:
                    uid = int(row["update_idx"])
                    wcnt = int(float(row["wfs_cnt0"]))
                    nblk = int(float(row.get("nblocks", "0") or 0))
                    tint = float(row.get("tint_s", "0") or 0.0)
                    lidx = int(row["layer_idx"])
                except (KeyError, TypeError, ValueError):
                    continue
                ks_raw = int(float(row.get("ksign", "1") or 1))
                ks_val = -1 if ks_raw < 0 else 1
                if uid not in grouped:
                    grouped[uid] = {
                        "update_idx": uid,
                        "wfs_cnt0": wcnt,
                        "nblocks": nblk,
                        "tint_s": tint,
                        "ksign": ks_val,
                        "ksign_raw": ks_val,
                        "layers_raw": [],
                    }
                    order.append(uid)
                if lidx >= 0:
                    vx = _sf(row.get("vx_mps"))
                    vy = _sf(row.get("vy_mps"))
                    spd = _sf(row.get("speed_mps"))
                    ang = _sf(row.get("dir_deg"))
                    if vx is not None and vy is not None and spd is not None and ang is not None:
                        layers_raw = grouped[uid]["layers_raw"]
                        assert isinstance(layers_raw, list)
                        layers_raw.append(
                            {
                                "layer_idx": lidx,
                                "vx_mps": vx,
                                "vy_mps": vy,
                                "speed_mps": spd,
                                "dir_deg": ang % 360.0,
                                "snr": _sf(row.get("snr")),
                                "frac_k": _sf(row.get("frac_k")),
                                "frac_i": _sf(row.get("frac_i")),
                                "z_m": _sf(row.get("z_m")),
                                "zerr_m": _sf(row.get("zerr_m")),
                                "coh": _sf(row.get("coh")),
                            }
                        )
    except OSError:
        return None

    if not order:
        return None

    if sci_start is not None:
        c0 = sci_start
    elif sci_end is not None and phys_time_s > 0.0:
        c0 = sci_end - phys_time_s * frate
    else:
        c_last = float(grouped[order[-1]]["wfs_cnt0"])  # type: ignore[arg-type]
        c0 = c_last - phys_time_s * frate if phys_time_s > 0.0 else float(grouped[order[0]]["wfs_cnt0"])  # type: ignore[arg-type]

    updates: list[dict[str, object]] = []
    for uid in order:
        rec = grouped[uid]
        wcnt_f = float(rec["wfs_cnt0"])  # type: ignore[arg-type]
        rec["t_s"] = round((wcnt_f - c0) / frate, 3)
        updates.append(rec)

    # Reconcile minority ksign flips if >=70% majority exists
    ksign_maj: int | None = None
    if len(updates) >= 5:
        n_pos = sum(1 for u in updates if int(u["ksign_raw"]) > 0)  # type: ignore[arg-type]
        n_neg = len(updates) - n_pos
        if max(n_pos, n_neg) >= 0.70 * len(updates):
            ksign_maj = 1 if n_pos >= n_neg else -1
            for u in updates:
                if int(u["ksign_raw"]) != ksign_maj:  # type: ignore[arg-type]
                    u["ksign"] = ksign_maj
                    for ld in u["layers_raw"]:  # type: ignore[attr-defined]
                        if isinstance(ld, dict):
                            for k in ("z_m", "coh"):
                                if ld.get(k) is not None:
                                    ld[k] = -float(ld[k])
    return updates, ksign_maj


def _match_layers_to_gt(
    raw_layers: list[dict[str, object]],
    gt_nom: list[dict[str, float | int | str]],
    gt_xy: list[tuple[float, float]],
    max_dv_mps: float = 6.5,
) -> list[dict[str, object]]:
    """Match detected layers against realized ground-truth layers at a given time."""
    out: list[dict[str, object]] = []
    for idx, r in enumerate(raw_layers):
        vx = float(r["vx_mps"])  # type: ignore[arg-type]
        vy = float(r["vy_mps"])  # type: ignore[arg-type]
        spd = float(r["speed_mps"])  # type: ignore[arg-type]
        ang = float(r["dir_deg"]) % 360.0  # type: ignore[arg-type]
        zm = _sf(r.get("z_m"))
        zerr = _sf(r.get("zerr_m"))
        coh = _sf(r.get("coh"))
        fk = _sf(r.get("frac_k"))
        fi = _sf(r.get("frac_i"))
        snr = _sf(r.get("snr"))
        is_static = spd < 0.5

        best_gi: int | None = None
        best_dv = 1e9
        best_score = 1e9
        if not is_static and gt_nom and len(gt_xy) == len(gt_nom):
            for gi, (g, (gvx, gvy)) in enumerate(zip(gt_nom, gt_xy)):
                dv = math.hypot(vx - gvx, vy - gvy)
                if dv > max_dv_mps:
                    continue
                score = dv
                if zm is not None and coh is not None and coh >= 0.15:
                    z_km_diff = abs(zm - float(g["z_los_m"])) / 1000.0
                    score += 0.08 * min(z_km_diff, 15.0)
                if score < best_score:
                    best_score = score
                    best_dv = dv
                    best_gi = gi

        dz_m: float | None = None
        if best_gi is not None and zm is not None:
            dz_m = round(zm - float(gt_nom[best_gi]["z_los_m"]), 0)

        out.append(
            {
                "i": int(r.get("layer_idx", idx)),  # type: ignore[arg-type]
                "vx": round(vx, 2),
                "vy": round(vy, 2),
                "spd": round(spd, 2),
                "dir": round(ang, 1),
                "z": round(zm / 1000.0, 2) if zm is not None else None,
                "ze": round(abs(zerr) / 1000.0, 2) if zerr is not None else None,
                "coh": round(coh, 2) if coh is not None else None,
                "fk": round(fk, 4) if fk is not None else None,
                "fi": round(fi, 4) if fi is not None else None,
                "snr": round(snr, 1) if snr is not None else None,
                "st": 1 if is_static else 0,
                "gt": int(gt_nom[best_gi]["index"]) if best_gi is not None else None,
                "dv": round(best_dv, 2) if best_gi is not None else None,
                "dz": round(dz_m / 1000.0, 2) if dz_m is not None else None,
            }
        )
    return out


def _interp_gt_xy(
    gt_t: list[float],
    gt_vx_grid: list[list[float]],
    gt_vy_grid: list[list[float]],
    t_s: float,
) -> list[tuple[float, float]]:
    """Linearly interpolate 7-layer (vx, vy) vectors at arbitrary science time t_s."""
    n = len(gt_t)
    if n == 0:
        return []
    if t_s <= gt_t[0]:
        return list(zip(gt_vx_grid[0], gt_vy_grid[0]))
    if t_s >= gt_t[-1]:
        return list(zip(gt_vx_grid[-1], gt_vy_grid[-1]))
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if gt_t[mid] <= t_s:
            lo = mid
        else:
            hi = mid
    span = gt_t[hi] - gt_t[lo]
    w = (t_s - gt_t[lo]) / span if span > 1e-12 else 0.0
    return [
        (
            gt_vx_grid[lo][k] * (1.0 - w) + gt_vx_grid[hi][k] * w,
            gt_vy_grid[lo][k] * (1.0 - w) + gt_vy_grid[hi][k] * w,
        )
        for k in range(len(gt_vx_grid[lo]))
    ]


def _quantize_2d_f32(
    nx: int, ny: int, data: array.array, out_n: int, *, symmetric: bool
) -> tuple[bytes, float, float]:
    """Bilinearly resample (nx x ny) float32 map to (out_n x out_n) uint8 with robust stretch."""
    gn = min(out_n, nx, ny) if min(nx, ny) > 0 else 1
    vals: list[float] = [0.0] * (gn * gn)
    sx_step = (nx - 1) / (gn - 1) if gn > 1 else 0.0
    sy_step = (ny - 1) / (gn - 1) if gn > 1 else 0.0
    for oy in range(gn):
        sy = oy * sy_step
        y0 = int(sy)
        y1 = min(y0 + 1, ny - 1)
        fy = sy - y0
        row0 = y0 * nx
        row1 = y1 * nx
        o_row = oy * gn
        for ox in range(gn):
            sx = ox * sx_step
            x0 = int(sx)
            x1 = min(x0 + 1, nx - 1)
            fx = sx - x0
            v = (1.0 - fy) * ((1.0 - fx) * data[row0 + x0] + fx * data[row0 + x1]) + fy * (
                (1.0 - fx) * data[row1 + x0] + fx * data[row1 + x1]
            )
            vals[o_row + ox] = v if math.isfinite(v) else 0.0

    n2 = len(vals)
    if symmetric:
        s_abs = sorted(abs(v) for v in vals)
        lim = max(s_abs[int(0.996 * (n2 - 1))], 1e-9)
        vlo, vhi = -lim, lim
    else:
        s_v = sorted(vals)
        p10 = s_v[int(0.10 * (n2 - 1))]
        p997 = s_v[int(0.997 * (n2 - 1))]
        vlo = max(p10, 0.0)
        vhi = max(p997, 1e-9)
        if vlo >= 0.8 * vhi:
            vlo = 0.0

    inv_span = 255.0 / (vhi - vlo)
    q = bytearray(n2)
    for i, v in enumerate(vals):
        u = int(round((v - vlo) * inv_span))
        q[i] = 0 if u <= 0 else (255 if u >= 255 else u)
    return bytes(q), vlo, vhi


def _resample_u8_square(src: bytes, src_n: int, dst_n: int) -> bytes:
    """Bilinearly resample a (src_n x src_n) uint8 grid to (dst_n x dst_n)."""
    if src_n == dst_n:
        return src
    out = bytearray(dst_n * dst_n)
    step = (src_n - 1) / (dst_n - 1) if dst_n > 1 else 0.0
    for oy in range(dst_n):
        sy = oy * step
        y0 = int(sy)
        y1 = min(y0 + 1, src_n - 1)
        fy = sy - y0
        r0 = y0 * src_n
        r1 = y1 * src_n
        orow = oy * dst_n
        for ox in range(dst_n):
            sx = ox * step
            x0 = int(sx)
            x1 = min(x0 + 1, src_n - 1)
            fx = sx - x0
            v = (1.0 - fy) * ((1.0 - fx) * src[r0 + x0] + fx * src[r0 + x1]) + fy * (
                (1.0 - fx) * src[r1 + x0] + fx * src[r1 + x1]
            )
            u = int(round(v))
            out[orow + ox] = 0 if u <= 0 else (255 if u >= 255 else u)
    return bytes(out)


def _extract_vmap_filmstrip_bin(
    bin_fp: Path,
    meta: dict[str, object],
    phys_time_s: float,
    frate_hz: float,
    ksign_maj: int | None,
    out_n: int = 64,
) -> dict[str, object] | None:
    """Parse wl1_vmap_hist.bin (WLVHIST1) into a compact base64 science filmstrip."""
    if not bin_fp.is_file():
        return None
    try:
        raw = bin_fp.read_bytes()
    except OSError:
        return None
    if len(raw) < 32 or raw[:8] != b"WLVHIST1":
        return None

    ver, gn, nmaps, _flags, vmax_mps, _dvo = struct.unpack_from("<IIIIff", raw, 8)
    if ver != 1 or gn <= 0 or nmaps < 1 or nmaps > 3 or not math.isfinite(vmax_mps) or vmax_mps <= 0.0:
        return None

    n2 = gn * gn
    rec_sz = 48 + nmaps * n2
    if rec_sz <= 48:
        return None
    n_tot = (len(raw) - 32) // rec_sz
    if n_tot <= 0:
        return None

    sci_start = _sf(meta.get("sci_start_wfs_cnt0"))
    sci_end = _sf(meta.get("sci_end_wfs_cnt0"))
    frate = _sf(meta.get("frate_hz")) or frate_hz or 1000.0
    if frate <= 0.0:
        frate = 1000.0

    # Parse all records first to establish c0 fallback if needed
    recs: list[tuple[int, int, float, int, tuple[float, ...], int]] = []
    off = 32
    for _ in range(n_tot):
        uid, wcnt, tint, ks, k0, k1, i0, i1, x0, x1 = struct.unpack_from("<qQfi6f", raw, off)
        recs.append((uid, wcnt, tint, ks, (k0, k1, i0, i1, x0, x1), off + 48))
        off += rec_sz

    if sci_start is not None:
        c0 = sci_start
    elif sci_end is not None and phys_time_s > 0.0:
        c0 = sci_end - phys_time_s * frate
    else:
        c_last = float(recs[-1][1])
        c0 = c_last - phys_time_s * frate if phys_time_s > 0.0 else float(recs[0][1])

    target_n = min(gn, out_n)
    t_list: list[float] = []
    uid_list: list[int] = []
    ranges: list[list[float]] = []
    bufs: list[bytearray] = [bytearray() for _ in range(nmaps)]

    for uid, wcnt, _tint, ks, vr, data_off in recs:
        t_s = (float(wcnt) - c0) / frate
        if t_s < -1e-6:
            continue
        if phys_time_s > 0.0 and t_s > phys_time_s + 0.35:
            continue
        flip_x = ksign_maj is not None and (1 if ks >= 0 else -1) != ksign_maj
        vr_eff = list(vr)
        if flip_x and nmaps >= 3:
            vr_eff[4], vr_eff[5] = -vr_eff[5], -vr_eff[4]

        t_list.append(round(t_s, 3))
        uid_list.append(int(uid))
        ranges.append([round(v, 6) for v in vr_eff[: 2 * nmaps]])

        for m in range(nmaps):
            sl = raw[data_off + m * n2 : data_off + (m + 1) * n2]
            if flip_x and m == 2:
                sl = bytes(255 - b for b in sl)
            bufs[m].extend(_resample_u8_square(sl, gn, target_n))

    if not t_list:
        return None

    keys = ("k", "i", "x")
    maps_b64 = {keys[m]: base64.b64encode(bytes(bufs[m])).decode("ascii") for m in range(nmaps)}
    return {
        "mode": "per_update",
        "grid_n": target_n,
        "vmax_mps": round(float(vmax_mps), 2),
        "t_s": t_list,
        "update_idx": uid_list,
        "ranges": ranges,
        "maps_b64": maps_b64,
    }


def _extract_vmap_regime_snapshots(
    search_dirs: list[Path],
    wl_data: dict[str, object],
    out_n: int = 72,
) -> dict[str, object] | None:
    """Fallback backdrop from per-regime wl1_vmap{k,i,x}_<tag>.fits or end-of-run FITS."""
    vmax_default = _sf(wl_data.get("vmax_mps")) or 50.0
    reg_snaps = [s for s in (wl_data.get("regime_snapshots") or []) if isinstance(s, dict)]

    def _find_fits(fname: str) -> Path | None:
        for d in search_dirs:
            p = d / fname
            if p.is_file():
                return p
        return None

    snaps_out: list[dict[str, object]] = []
    vmax_found = vmax_default
    grid_used = out_n

    specs: list[tuple[str, float, str]] = []
    for sp in reg_snaps:
        sid = str(sp.get("id") or "").strip()
        if not sid:
            continue
        t_sp = _sf(sp.get("t_phys_s")) or 0.0
        specs.append((sid, t_sp, f"_{sid}"))
    if not specs:
        sw = wl_data.get("snapshot_window") if isinstance(wl_data.get("snapshot_window"), dict) else {}
        rid = str(sw.get("regime_id") or "Final")
        t_sp = _sf(sw.get("t_end_s")) or (_sf(wl_data.get("phys_time_s")) or 0.0)
        specs.append((rid, t_sp, ""))

    for sid, t_sp, suffix in specs:
        entry_maps: dict[str, str] = {}
        entry_ranges: dict[str, list[float]] = {}
        for mkey, fname, sym in (
            ("k", f"wl1_vmapk{suffix}.fits", False),
            ("i", f"wl1_vmapi{suffix}.fits", False),
            ("x", f"wl1_vmapx{suffix}.fits", True),
        ):
            fp = _find_fits(fname)
            if fp is None:
                continue
            parsed = _read_fits_2d_f32_with_hdr(fp)
            if parsed is None:
                continue
            nx, ny, arr, hdr = parsed
            vm_hdr = _sf(hdr.get("VMAX"))
            if vm_hdr is not None and vm_hdr > 0.0:
                vmax_found = vm_hdr
            grid_used = min(out_n, nx, ny)
            qbytes, vlo, vhi = _quantize_2d_f32(nx, ny, arr, grid_used, symmetric=sym)
            entry_maps[mkey] = base64.b64encode(qbytes).decode("ascii")
            entry_ranges[mkey] = [round(vlo, 6), round(vhi, 6)]
        if entry_maps:
            snaps_out.append(
                {
                    "id": sid,
                    "t_s": round(t_sp, 2),
                    "maps_b64": entry_maps,
                    "ranges": entry_ranges,
                }
            )

    if not snaps_out:
        return None
    return {
        "mode": "regime_snapshots",
        "grid_n": grid_used,
        "vmax_mps": round(float(vmax_found), 2),
        "snapshots": snaps_out,
    }


def extract_windlayers_anim_data(
    report_dir: Path | None,
    out_slug_dir: Path,
    wl_data: dict[str, object] | None = None,
) -> dict[str, object] | None:
    """Extract time-resolved Recovery vs. Truth animation dataset for windlayers."""
    if wl_data is None:
        wl_fp = out_slug_dir / "windlayers_summary.json"
        if not wl_fp.is_file() and report_dir is not None:
            wl_fp = report_dir / "windlayers_summary.json"
        loaded = load_json_safe(wl_fp)
        wl_data = loaded if isinstance(loaded, dict) else None
    if not isinstance(wl_data, dict) or not wl_data.get("enabled"):
        return None

    evo = wl_data.get("evolution")
    if not isinstance(evo, dict):
        return None
    gtt = evo.get("ground_truth_trace")
    if not isinstance(gtt, dict) or not (gtt.get("t_s") or []):
        return None

    raw_gt_nom = wl_data.get("ground_truth_nominal_layers") or wl_data.get("ground_truth_layers") or []
    gt_nom: list[dict[str, float | int | str]] = []
    for g in raw_gt_nom:
        if not isinstance(g, dict):
            continue
        vx0 = _sf(g.get("vx_mps"))
        vy0 = _sf(g.get("vy_mps"))
        if vx0 is None or vy0 is None:
            continue
        alt = _sf(g.get("alt_agl_m")) or 0.0
        zlos = _sf(g.get("z_los_m"))
        if zlos is None:
            zlos = alt * (_sf(wl_data.get("airmass")) or 1.0)
        cn2 = _sf(g.get("cn2_frac")) or 0.0
        gt_nom.append(
            {
                "index": int(g.get("index", len(gt_nom))),
                "regime": str(g.get("regime", "")),
                "alt_agl_m": round(alt, 1),
                "z_los_m": round(zlos, 1),
                "z_los_km": round(zlos / 1000.0, 2),
                "cn2_frac": round(cn2, 4),
                "speed_mps": round(math.hypot(vx0, vy0), 2),
                "dir_deg": round((math.degrees(math.atan2(vy0, vx0)) + 360.0) % 360.0, 1),
                "vx_mps": round(vx0, 3),
                "vy_mps": round(vy0, 3),
                "is_bl": 1 if alt <= 2000.0 else 0,
            }
        )
    if not gt_nom:
        return None

    t_gt = [float(x) for x in gtt["t_s"]]
    n_gt = len(t_gt)
    if n_gt < 2:
        return None

    ws_arr = gtt.get("wind_scale") or [1.0] * n_gt
    wd_arr = gtt.get("wind_deg") or [0.0] * n_gt
    be_arr = gtt.get("burst_env") or [0.0] * n_gt
    ms_arr = gtt.get("macro_spd_scale") or ws_arr
    mr_arr = gtt.get("macro_rot_deg") or wd_arr
    use_pert = bool(wl_data.get("wind_var") or wl_data.get("wind_burst"))
    tavg_s = _sf(wl_data.get("tavg_s")) or 1.8
    tupdate_s = _sf(wl_data.get("tupdate_s")) or 0.5
    phys_time_s = _sf(wl_data.get("phys_time_s")) or t_gt[-1]
    frate_hz = 1000.0

    cn2_weights = [float(g["cn2_frac"]) for g in gt_nom]
    n_lay = len(gt_nom)

    gt_inst_vx: list[list[float]] = []
    gt_inst_vy: list[list[float]] = []
    gt_inst_vbar_x: list[float] = []
    gt_inst_vbar_y: list[float] = []
    gt_inst_vbar_spd: list[float] = []
    gt_inst_vstd: list[float] = []
    gt_burst: list[float] = []
    gt_wscale: list[float] = []

    for i in range(n_gt):
        r_sp = _sf(ms_arr[i]) if i < len(ms_arr) else 1.0
        r_rt = _sf(mr_arr[i]) if i < len(mr_arr) else 0.0
        ws_i = _sf(ws_arr[i]) if i < len(ws_arr) else r_sp
        wd_i = _sf(wd_arr[i]) if i < len(wd_arr) else r_rt
        be_i = _sf(be_arr[i]) if i < len(be_arr) else 0.0
        inst = _transform_gt_layers(
            gt_nom,
            r_sp if r_sp is not None else 1.0,
            r_rt if r_rt is not None else 0.0,
            ws_i,
            wd_i,
            be_i if be_i is not None else 0.0,
            use_pert or (ws_i != r_sp) or (wd_i != r_rt),
        )
        vxs = [round(item["vx"], 2) for item in inst]
        vys = [round(item["vy"], 2) for item in inst]
        gt_inst_vx.append(vxs)
        gt_inst_vy.append(vys)
        blk = _bulk_from_xy_w(vxs, vys, cn2_weights)
        gt_inst_vbar_x.append(round(blk[0], 2) if blk else 0.0)
        gt_inst_vbar_y.append(round(blk[1], 2) if blk else 0.0)
        gt_inst_vbar_spd.append(round(blk[2], 2) if blk else 0.0)
        gt_inst_vstd.append(round(blk[4], 2) if blk else 0.0)
        gt_burst.append(round(be_i if be_i is not None else 0.0, 3))
        gt_wscale.append(round(ws_i if ws_i is not None else 1.0, 3))

    # Causal exponentially-weighted target truth (matching mlt-windlayers forgetting kernel tavg_s)
    gt_win_vx: list[list[float]] = []
    gt_win_vy: list[list[float]] = []
    gt_win_vbar_x: list[float] = []
    gt_win_vbar_y: list[float] = []
    for i in range(n_gt):
        ti = t_gt[i]
        if tavg_s <= 1e-6 or i == 0:
            wvx = list(gt_inst_vx[i])
            wvy = list(gt_inst_vy[i])
        else:
            t_lo = max(t_gt[0], ti - 4.0 * tavg_s)
            acc_vx = [0.0] * n_lay
            acc_vy = [0.0] * n_lay
            wsum = 0.0
            for j in range(i, -1, -1):
                if t_gt[j] < t_lo - 1e-9:
                    break
                wj = math.exp(-(ti - t_gt[j]) / tavg_s)
                wsum += wj
                for k in range(n_lay):
                    acc_vx[k] += wj * gt_inst_vx[j][k]
                    acc_vy[k] += wj * gt_inst_vy[j][k]
            if wsum > 1e-12:
                wvx = [round(acc_vx[k] / wsum, 2) for k in range(n_lay)]
                wvy = [round(acc_vy[k] / wsum, 2) for k in range(n_lay)]
            else:
                wvx = list(gt_inst_vx[i])
                wvy = list(gt_inst_vy[i])
        gt_win_vx.append(wvx)
        gt_win_vy.append(wvy)
        wblk = _bulk_from_xy_w(wvx, wvy, cn2_weights)
        gt_win_vbar_x.append(round(wblk[0], 2) if wblk else 0.0)
        gt_win_vbar_y.append(round(wblk[1], 2) if wblk else 0.0)

    rsegs = [s for s in (evo.get("regime_segments") or []) if isinstance(s, dict)]

    def _regime_at(t_s: float) -> str:
        if not rsegs:
            return "Nominal"
        cur = str(rsegs[0].get("id") or "R0")
        for s in rsegs:
            if t_s >= float(s.get("t_start_s", 0.0)) - 1e-6:
                cur = str(s.get("id") or cur)
        return cur

    # Load wl1_meta.json and optional full per-update wl1_history.csv
    search_dirs: list[Path] = [d for d in (out_slug_dir, report_dir) if d is not None and d.is_dir()]
    wl_meta: dict[str, object] = {}
    for d in search_dirs:
        mp = d / "wl1_meta.json"
        if mp.is_file():
            loaded_m = load_json_safe(mp)
            if isinstance(loaded_m, dict):
                wl_meta = loaded_m
                break
    if _sf(wl_meta.get("frate_hz")):
        frate_hz = float(_sf(wl_meta.get("frate_hz")) or 1000.0)

    hist_csv_name = str(wl_meta.get("history_csv") or "wl1_history.csv")
    hist_fp: Path | None = None
    for d in search_dirs:
        cand = d / hist_csv_name
        if cand.is_file():
            hist_fp = cand
            break

    hist_loaded = (
        _load_wl_history_csv(hist_fp, wl_meta, phys_time_s, frate_hz)
        if hist_fp is not None
        else None
    )
    ksign_maj: int | None = hist_loaded[1] if hist_loaded is not None else None

    updates_out: list[dict[str, object]] = []
    tier = "bulk"

    if hist_loaded is not None and hist_loaded[0]:
        tier = "layers"
        for u in hist_loaded[0]:
            ts = float(u["t_s"])  # type: ignore[arg-type]
            if ts < -1e-6 or (phys_time_s > 0.0 and ts > phys_time_s + 0.35):
                continue
            gt_xy_win = _interp_gt_xy(t_gt, gt_win_vx, gt_win_vy, max(0.0, ts))
            gt_xy_inst = _interp_gt_xy(t_gt, gt_inst_vx, gt_inst_vy, max(0.0, ts))
            matched = _match_layers_to_gt(u["layers_raw"], gt_nom, gt_xy_win)  # type: ignore[arg-type]
            mov = [m for m in matched if not m["st"]]
            rb = _bulk_from_xy_w(
                [float(m["vx"]) for m in mov],
                [float(m["vy"]) for m in mov],
                [float(m["fk"] or 0.0) for m in mov],
            )
            gw_blk = _bulk_from_xy_w(
                [p[0] for p in gt_xy_win], [p[1] for p in gt_xy_win], cn2_weights
            )
            gi_blk = _bulk_from_xy_w(
                [p[0] for p in gt_xy_inst], [p[1] for p in gt_xy_inst], cn2_weights
            )
            bdv_win = (
                round(math.hypot(rb[0] - gw_blk[0], rb[1] - gw_blk[1]), 2)
                if (rb and gw_blk)
                else None
            )
            bdv_inst = (
                round(math.hypot(rb[0] - gi_blk[0], rb[1] - gi_blk[1]), 2)
                if (rb and gi_blk)
                else None
            )
            updates_out.append(
                {
                    "uid": int(u["update_idx"]),  # type: ignore[arg-type]
                    "t": round(max(0.0, ts), 3),
                    "reg": _regime_at(max(0.0, ts)),
                    "tint": round(float(u["tint_s"]), 2),  # type: ignore[arg-type]
                    "nblk": int(u["nblocks"]),  # type: ignore[arg-type]
                    "bvx": round(rb[0], 2) if rb else None,
                    "bvy": round(rb[1], 2) if rb else None,
                    "bspd": round(rb[2], 2) if rb else None,
                    "bdir": round(rb[3], 1) if rb else None,
                    "vstd": round(rb[4], 2) if rb else None,
                    "bdv": bdv_win,
                    "bdv_i": bdv_inst,
                    "layers": matched,
                }
            )

    # Fallback: use evolution.layer_points from windlayers_summary.json if wl1_history.csv wasn't found
    if not updates_out and isinstance(evo.get("layer_points"), list) and evo["layer_points"]:
        tier = "layers"
        by_t: dict[float, list[dict[str, object]]] = {}
        for lp in evo["layer_points"]:
            if not isinstance(lp, dict):
                continue
            ts = _sf(lp.get("t_s"))
            if ts is None:
                continue
            by_t.setdefault(round(ts, 3), []).append(lp)
        rct = evo.get("reconstructed_trace") if isinstance(evo.get("reconstructed_trace"), dict) else {}
        rc_by_t: dict[float, dict[str, object]] = {}
        if isinstance(rct.get("t_s"), list):
            for idx_r, tr in enumerate(rct["t_s"]):
                tf = _sf(tr)
                if tf is None:
                    continue
                rc_by_t[round(tf, 3)] = {
                    "bvx": _r(_sf(rct["vbar_x"][idx_r]), 2) if idx_r < len(rct.get("vbar_x") or []) else None,
                    "bvy": _r(_sf(rct["vbar_y"][idx_r]), 2) if idx_r < len(rct.get("vbar_y") or []) else None,
                    "bspd": _r(_sf(rct["vbar_speed_mps"][idx_r]), 2) if idx_r < len(rct.get("vbar_speed_mps") or []) else None,
                    "bdir": _r(_sf(rct["vbar_dir_deg"][idx_r]), 1) if idx_r < len(rct.get("vbar_dir_deg") or []) else None,
                    "vstd": _r(_sf(rct["v_std"][idx_r]), 2) if idx_r < len(rct.get("v_std") or []) else None,
                    "bdv": _r(_sf(rct["bulk_dv_mps"][idx_r]), 2) if idx_r < len(rct.get("bulk_dv_mps") or []) else None,
                }
        for uid_f, ts in enumerate(sorted(by_t.keys()), start=1):
            gt_xy_win = _interp_gt_xy(t_gt, gt_win_vx, gt_win_vy, max(0.0, ts))
            gt_xy_inst = _interp_gt_xy(t_gt, gt_inst_vx, gt_inst_vy, max(0.0, ts))
            matched = _match_layers_to_gt(by_t[ts], gt_nom, gt_xy_win)
            rc_m = rc_by_t.get(ts, {})
            bvx, bvy = _sf(rc_m.get("bvx")), _sf(rc_m.get("bvy"))
            if bvx is None or bvy is None:
                rb = _bulk_from_xy_w(
                    [float(m["vx"]) for m in matched if not m["st"]],
                    [float(m["vy"]) for m in matched if not m["st"]],
                    [float(m["fk"] or 0.0) for m in matched if not m["st"]],
                )
                if rb:
                    bvx, bvy = round(rb[0], 2), round(rb[1], 2)
                    rc_m = {
                        "bvx": bvx,
                        "bvy": bvy,
                        "bspd": round(rb[2], 2),
                        "bdir": round(rb[3], 1),
                        "vstd": round(rb[4], 2),
                    }
            gw_blk = _bulk_from_xy_w([p[0] for p in gt_xy_win], [p[1] for p in gt_xy_win], cn2_weights)
            gi_blk = _bulk_from_xy_w([p[0] for p in gt_xy_inst], [p[1] for p in gt_xy_inst], cn2_weights)
            bdv_w = _sf(rc_m.get("bdv"))
            if bdv_w is None and bvx is not None and bvy is not None and gw_blk:
                bdv_w = round(math.hypot(bvx - gw_blk[0], bvy - gw_blk[1]), 2)
            bdv_i = (
                round(math.hypot(bvx - gi_blk[0], bvy - gi_blk[1]), 2)
                if (bvx is not None and bvy is not None and gi_blk)
                else None
            )
            updates_out.append(
                {
                    "uid": uid_f,
                    "t": ts,
                    "reg": _regime_at(ts),
                    "tint": round(tavg_s, 2),
                    "nblk": 0,
                    "bvx": bvx,
                    "bvy": bvy,
                    "bspd": _sf(rc_m.get("bspd")),
                    "bdir": _sf(rc_m.get("bdir")),
                    "vstd": _sf(rc_m.get("vstd")),
                    "bdv": bdv_w,
                    "bdv_i": bdv_i,
                    "layers": matched,
                }
            )

    # Tier 2 fallback: bulk-only reconstructed_trace (e.g. eof_regime_trace)
    if not updates_out:
        rct = evo.get("reconstructed_trace") if isinstance(evo.get("reconstructed_trace"), dict) else {}
        t_rc = rct.get("t_s") or []
        ph_rc = rct.get("phase") or []
        for idx_r, tr in enumerate(t_rc):
            if idx_r < len(ph_rc) and ph_rc[idx_r] != "science":
                continue
            ts = _sf(tr)
            bvx = _sf(rct["vbar_x"][idx_r]) if idx_r < len(rct.get("vbar_x") or []) else None
            bvy = _sf(rct["vbar_y"][idx_r]) if idx_r < len(rct.get("vbar_y") or []) else None
            if ts is None or bvx is None or bvy is None:
                continue
            gt_xy_win = _interp_gt_xy(t_gt, gt_win_vx, gt_win_vy, max(0.0, ts))
            gt_xy_inst = _interp_gt_xy(t_gt, gt_inst_vx, gt_inst_vy, max(0.0, ts))
            gw_blk = _bulk_from_xy_w([p[0] for p in gt_xy_win], [p[1] for p in gt_xy_win], cn2_weights)
            gi_blk = _bulk_from_xy_w([p[0] for p in gt_xy_inst], [p[1] for p in gt_xy_inst], cn2_weights)
            bdv_w = round(math.hypot(bvx - gw_blk[0], bvy - gw_blk[1]), 2) if gw_blk else None
            bdv_i = round(math.hypot(bvx - gi_blk[0], bvy - gi_blk[1]), 2) if gi_blk else None
            updates_out.append(
                {
                    "uid": len(updates_out) + 1,
                    "t": round(ts, 3),
                    "reg": _regime_at(ts),
                    "tint": round(tavg_s, 2),
                    "nblk": 0,
                    "bvx": round(bvx, 2),
                    "bvy": round(bvy, 2),
                    "bspd": _r(_sf(rct["vbar_speed_mps"][idx_r]), 2) if idx_r < len(rct.get("vbar_speed_mps") or []) else round(math.hypot(bvx, bvy), 2),
                    "bdir": _r(_sf(rct["vbar_dir_deg"][idx_r]), 1) if idx_r < len(rct.get("vbar_dir_deg") or []) else round((math.degrees(math.atan2(bvy, bvx)) + 360.0) % 360.0, 1),
                    "vstd": _r(_sf(rct["v_std"][idx_r]), 2) if idx_r < len(rct.get("v_std") or []) else None,
                    "bdv": bdv_w,
                    "bdv_i": bdv_i,
                    "layers": [],
                }
            )

    if not updates_out:
        return None

    # Compute radar vmax (clean round ring ceiling covering all true & recovered speeds)
    max_spd = 25.0
    for vxs, vys in zip(gt_inst_vx, gt_inst_vy):
        for vx, vy in zip(vxs, vys):
            sp = math.hypot(vx, vy)
            if sp > max_spd:
                max_spd = sp
    for u in updates_out:
        for lay in u["layers"]:  # type: ignore[attr-defined]
            sp = float(lay.get("spd") or 0.0)
            if sp > max_spd and sp < 65.0:
                max_spd = sp
    radar_vmax = float(min(60, max(30, int(math.ceil((max_spd * 1.06) / 5.0) * 5))))

    # Extract velocity-map filmstrip (prefer per-update wl1_vmap_hist.bin, fallback to regime FITS snapshots)
    vmap_hist_name = str(wl_meta.get("vmap_hist_bin") or "wl1_vmap_hist.bin")
    vmap_data: dict[str, object] | None = None
    for d in search_dirs:
        cand_bin = d / vmap_hist_name
        if cand_bin.is_file():
            vmap_data = _extract_vmap_filmstrip_bin(
                cand_bin, wl_meta, phys_time_s, frate_hz, ksign_maj, out_n=72
            )
            if vmap_data is not None:
                break
    if vmap_data is None:
        vmap_data = _extract_vmap_regime_snapshots(search_dirs, wl_data, out_n=96)

    # Curated jump-to events
    events: list[dict[str, object]] = []
    for idx_s, s in enumerate(rsegs):
        t0_s = _sf(s.get("t_start_s"))
        if t0_s is not None and t0_s > 0.05:
            prev_id = str(rsegs[idx_s - 1].get("id") or "") if idx_s > 0 else ""
            rid = str(s.get("id") or "")
            lbl = f"{prev_id}→{rid}" if prev_id else rid
            events.append({"t": round(t0_s, 2), "label": f"{lbl} Switch", "kind": "regime"})
    if gt_burst:
        max_b = max(gt_burst)
        if max_b > 0.15:
            bi = gt_burst.index(max_b)
            events.append(
                {
                    "t": round(t_gt[bi], 2),
                    "label": f"Peak Gust ({int(round(max_b * 100))}%)",
                    "kind": "gust",
                }
            )
    bdv_pairs = [
        (float(u["t"]), float(u["bdv"]))  # type: ignore[arg-type]
        for u in updates_out
        if u.get("bdv") is not None
    ]
    if bdv_pairs:
        pk_t, pk_v = max(bdv_pairs, key=lambda x: x[1])
        events.append({"t": round(pk_t, 2), "label": f"Peak |Δv| ({pk_v:.1f} m/s)", "kind": "err"})

    # Jet & BL layer indices for scrubber curves
    jet_idx = next((i for i, g in enumerate(gt_nom) if "jet" in str(g["regime"]).lower()), None)
    if jet_idx is None:
        jet_idx = max(range(n_lay), key=lambda i: float(gt_nom[i]["speed_mps"]))
    bl_idx = next((i for i, g in enumerate(gt_nom) if g["is_bl"]), 0)

    return {
        "schema_version": 1,
        "tier": tier,
        "source": str(evo.get("source") or ("wl1_history" if tier == "layers" else "eof_regime_trace")),
        "t_min": round(t_gt[0], 3),
        "t_max": round(t_gt[-1], 3),
        "tavg_s": round(tavg_s, 2),
        "tupdate_s": round(tupdate_s, 2),
        "zenith_deg": round(_sf(wl_data.get("zenith_deg")) or 30.0, 1),
        "airmass": round(_sf(wl_data.get("airmass")) or 1.155, 4),
        "radar_vmax": radar_vmax,
        "jet_idx": jet_idx,
        "bl_idx": bl_idx,
        "regime_profile": str(wl_data.get("regime_profile") or "dynamic"),
        "regimes": [
            {
                "id": str(s.get("id") or ""),
                "label": str(s.get("label") or ""),
                "t0": round(_sf(s.get("t_start_s")) or 0.0, 2),
                "t1": round(_sf(s.get("t_end_s")) or t_gt[-1], 2),
                "spd": round(_sf(s.get("wind_spd_scale")) or 1.0, 2),
                "rot": round(_sf(s.get("wind_rot_deg")) or 0.0, 1),
            }
            for s in rsegs
        ],
        "gt_nominal": gt_nom,
        "gt_t": [round(t, 3) for t in t_gt],
        "gt_burst": gt_burst,
        "gt_wscale": gt_wscale,
        "gt_inst": {
            "vx": gt_inst_vx,
            "vy": gt_inst_vy,
            "bvx": gt_inst_vbar_x,
            "bvy": gt_inst_vbar_y,
            "bspd": gt_inst_vbar_spd,
            "vstd": gt_inst_vstd,
        },
        "gt_win": {
            "vx": gt_win_vx,
            "vy": gt_win_vy,
            "bvx": gt_win_vbar_x,
            "bvy": gt_win_vbar_y,
        },
        "updates": updates_out,
        "events": events,
        "vmaps": vmap_data,
    }
