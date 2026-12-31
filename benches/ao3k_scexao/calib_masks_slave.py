#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Calibration helpers for PyWFS mask dilation and harmonic DM actuator slaving.

Subcommands:
  dilate-wfsmask    Central-obstruction-cavity (default) or full Euclidean-disk
                    dilation of a 2D PyWFS pixel mask.
  harmonic-slave-dm Strictly linear discrete harmonic slaving (Laplacian = 0) of
                    uncontrolled central-obstruction and outer-rim DM actuators
                    across a 3D DM modal basis cube.

Why CO-cavity PyWFS mask dilation (instead of isotropic dilation into spider arms):
  On an unmodulated PyWFS, the Hilbert transform pushes flat-wavefront flux out of
  the inner central-obstruction edge, carving oversized CO holes in `wfsmask`.
  Dilating inward into each quadrant's CO cavity (`r <= cobs_scale * r_co`) recovers
  sensitivity to CO-rim/corner phase wraps without adding outer dark-bias pixels or
  radial spider-arm shadow pixels (where strictly positive quadratic diffraction
  from thermal petaling across the spider can drive high-order across-spider dipole
  modes past the plate-DM stroke rail).

Why harmonic slaving on a continuous-facesheet plate DM:
  For the ALPAO force-driven plate PDE `(w0^2 I - c_m^2 L + beta^2 L^2) w = w0^2 u`,
  a harmonic field (`L u = 0`) on the slaved region S = D \\ A with free/Neumann
  boundary conditions on the outer rim of D and Dirichlet boundary values on the
  actively controlled mask A satisfies:
    1. Exact linearity `u_S = S u_A`, preserved identically through SVD (`CMmodesDM`)
       and live closed-loop MVM (`mvalC2dm`), with zero real-time latency cost.
    2. Discrete Maximum Principle (`min_d u <= u_S <= max_d u`), preventing high-order
       SVD modal amplification inside the central obstruction.
    3. Stress-free smooth equilibrium (`L w = 0 => L^2 w = 0 => u = w`) spanning the
       central obstruction instead of pinning unilluminated CO actuators to zero.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import sparse
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, label
from scipy.sparse.linalg import factorized


def _cobs_hole_region(mask: np.ndarray, cobs_scale: float) -> np.ndarray:
    """Identify central-obstruction cavities across the 4 PyWFS pupil quadrants.

    Uses binary_fill_holes + Euclidean distance transform per quadrant to locate
    each pupil's CO center (cy, cx) and inscribed radius r_co automatically,
    returning enclosed hole pixels within r <= cobs_scale * r_co (excluding outer
    background and radial spider-arm shadows beyond cobs_scale * r_co).
    """
    ny, nx = mask.shape
    holes = binary_fill_holes(mask) & (~mask)
    if not np.any(holes):
        return holes
    hy, hx = ny // 2, nx // 2
    yy, xx = np.mgrid[:ny, :nx]
    region = np.zeros_like(mask)
    for y0, y1, x0, x1 in ((0, hy, 0, hx), (0, hy, hx, nx), (hy, ny, 0, hx), (hy, ny, hx, nx)):
        qh = holes[y0:y1, x0:x1]
        if not np.any(qh):
            continue
        edt = distance_transform_edt(qh)
        iy, ix = np.unravel_index(int(np.argmax(edt)), edt.shape)
        r_co = float(edt[iy, ix])
        if r_co < 1.5:
            continue
        cy = y0 + iy
        cx = x0 + ix
        region |= (np.hypot(xx - cx, yy - cy) <= (r_co * cobs_scale)) & holes
    return region


def dilate_wfsmask(
    in_path: Path,
    out_path: Path,
    radius: float,
    mode: str = "cobs",
    cobs_scale: float = 1.37,
) -> None:
    raw = np.asarray(fits.getdata(in_path), dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D wfsmask in {in_path}, got shape {raw.shape}")
    mask = raw > 0.5
    n_orig = int(mask.sum())
    eff_mode = mode
    if radius > 0.0:
        ir = int(np.ceil(radius))
        gy, gx = np.mgrid[-ir : ir + 1, -ir : ir + 1]
        struct = (gx * gx + gy * gy) <= (radius * radius + 1e-9)
        dil = binary_dilation(mask, structure=struct)
        if mode == "inward":
            holes = binary_fill_holes(mask) & (~mask)
            if np.any(holes):
                dil = mask | (dil & holes)
            else:
                eff_mode = "full-fallback"
        elif mode == "cobs":
            co_reg = _cobs_hole_region(mask, cobs_scale)
            if np.any(co_reg):
                dil = mask | (dil & co_reg)
            else:
                eff_mode = "full-fallback"
    else:
        dil = mask
    n_new = int(dil.sum())
    fits.writeto(out_path, dil.astype(np.float32), overwrite=True)
    print(
        f"[calib_masks_slave] dilate-wfsmask r={radius:g} ({eff_mode}) pix: "
        f"{n_orig} -> {n_new} active pixels (+{n_new - n_orig})"
    )


def build_harmonic_slaving_operator(
    ctrl_mask: np.ndarray,
    act_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, sparse.csc_matrix, sparse.csc_matrix, np.ndarray]:
    """Build discrete 5-point Laplace operator blocks on slaved actuators S = D \\ A.

    Uses free/Neumann boundary conditions outside D (`act_mask`) and Dirichlet
    boundary values on A (`ctrl_mask`).
    """
    ny, nx = ctrl_mask.shape
    a_mask = ctrl_mask > 0.5
    d_mask = (act_mask > 0.5) | a_mask
    s_mask = d_mask & (~a_mask)

    # Keep only slaved components that are 4-connected to at least one active actuator.
    # (Disconnected islands, if any, have no Dirichlet anchor and remain zero.)
    lbl, ncomp = label(s_mask)
    if ncomp > 0:
        touch_a = binary_dilation(a_mask)  # default 4-connected cross
        keep = np.zeros_like(s_mask)
        for cid in range(1, ncomp + 1):
            comp = lbl == cid
            if np.any(comp & touch_a):
                keep |= comp
        s_mask = keep

    a_idx = np.flatnonzero(a_mask.ravel())
    s_idx = np.flatnonzero(s_mask.ravel())
    n_pix = ny * nx

    if s_idx.size == 0 or a_idx.size == 0:
        empty = sparse.csc_matrix((s_idx.size, s_idx.size), dtype=np.float64)
        empty_sa = sparse.csc_matrix((s_idx.size, a_idx.size), dtype=np.float64)
        return a_idx, s_idx, empty, empty_sa, d_mask

    # Map global flat index -> local row in S or col in A
    s_pos = np.full(n_pix, -1, dtype=np.int64)
    s_pos[s_idx] = np.arange(s_idx.size, dtype=np.int64)
    a_pos = np.full(n_pix, -1, dtype=np.int64)
    a_pos[a_idx] = np.arange(a_idx.size, dtype=np.int64)

    ss_r: list[int] = []
    ss_c: list[int] = []
    ss_v: list[float] = []
    sa_r: list[int] = []
    sa_c: list[int] = []
    sa_v: list[float] = []

    for loc_i, flat_i in enumerate(s_idx):
        ay = int(flat_i // nx)
        ax = int(flat_i % nx)
        diag = 0.0
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny2 = ay + dy
            nx2 = ax + dx
            if 0 <= ny2 < ny and 0 <= nx2 < nx and d_mask[ny2, nx2]:
                nb = ny2 * nx + nx2
                diag -= 1.0
                sp = s_pos[nb]
                if sp >= 0:
                    ss_r.append(loc_i)
                    ss_c.append(int(sp))
                    ss_v.append(1.0)
                else:
                    ap = a_pos[nb]
                    if ap >= 0:
                        sa_r.append(loc_i)
                        sa_c.append(int(ap))
                        sa_v.append(1.0)
            # Neighbors outside D obey free/Neumann BC (u_nb = u_i => zero flux).
        ss_r.append(loc_i)
        ss_c.append(loc_i)
        ss_v.append(diag)

    l_ss = sparse.csc_matrix((ss_v, (ss_r, ss_c)), shape=(s_idx.size, s_idx.size), dtype=np.float64)
    l_sa = sparse.csc_matrix((sa_v, (sa_r, sa_c)), shape=(s_idx.size, a_idx.size), dtype=np.float64)
    return a_idx, s_idx, l_ss, l_sa, d_mask


def _build_tt_orth_petal_basis(
    ctrl_mask: np.ndarray,
    a_idx: np.ndarray,
    spider_deg: float = 51.75,
    pup_path: Path | None = None,
    dm_diam: float = 0.0,
) -> np.ndarray:
    """Build orthonormal TT-orthogonal pupil island-piston modes on active mask A.

    Uses generic 4-neighbor BFS connected-components on the true entrance pupil image
    `pup_path` (when provided) or `ctrl_mask` itself (when spiders split the DM mask),
    with multi-source nearest-island Voronoi assignment across thin spider shadows.
    Works identically for any spider count, angle, offset (e.g. Subaru offset-V), or rotation.
    """
    ny, nx = ctrl_mask.shape
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    cy = 0.5 * (ny - 1)
    cx = 0.5 * (nx - 1)
    dy = yy - cy
    dx = xx - cx

    ux = dx.ravel()[a_idx]
    uy = dy.ravel()[a_idx]
    tt = np.column_stack([np.ones_like(ux), ux, uy])
    u_tt, _, _ = np.linalg.svd(tt, full_matrices=False)

    act_isl = np.zeros(a_idx.size, dtype=np.int32)
    n_isl = 0
    pup_checked = False
    if pup_path is not None and pup_path.is_file():
        pup = np.asarray(fits.getdata(pup_path), dtype=np.float64)
        if pup.ndim == 2 and float(pup.max()) > 1e-12:
            pup_checked = True
            npy, npx = pup.shape
            bin_p = pup > (0.55 * float(pup.max()))
            lbl, ncomp = label(bin_p)
            min_area = max(4, int(0.02 * int(bin_p.sum())))
            comps = [
                (int((lbl == cid).sum()), cid)
                for cid in range(1, ncomp + 1)
                if int((lbl == cid).sum()) >= min_area
            ]
            comps.sort(reverse=True)
            comps = comps[:32]
            if len(comps) == 1:
                return np.zeros((a_idx.size, 0), dtype=np.float64)
            if len(comps) >= 2:
                n_isl = len(comps)
                isl_map = np.zeros((npy, npx), dtype=np.int32)
                for j, (_, cid) in enumerate(comps, start=1):
                    isl_map[lbl == cid] = j
                # Nearest-island Voronoi assignment across spider gaps and edges
                _, nearest = distance_transform_edt(isl_map == 0, return_indices=True)
                isl_full = isl_map[nearest[0], nearest[1]]
                pcy, pcx = 0.5 * (npy - 1), 0.5 * (npx - 1)
                if dm_diam > 0.05:
                    span_x = dm_diam * float(npx)
                    span_y = dm_diam * float(npy)
                else:
                    py_on, px_on = np.where(bin_p)
                    r_pup = float(np.hypot(px_on - pcx, py_on - pcy).max())
                    r_dm = float(np.hypot(ux, uy).max())
                    pitch = r_pup / max(r_dm, 1.0)
                    span_x = pitch * float(nx - 1)
                    span_y = pitch * float(ny - 1)
                px_x = span_x / max(float(nx - 1), 1.0)
                px_y = span_y / max(float(ny - 1), 1.0)
                x0 = pcx - 0.5 * span_x
                y0 = pcy - 0.5 * span_y
                ax = xx.ravel()[a_idx]
                ay = yy.ravel()[a_idx]
                ix = np.clip(np.rint(x0 + ax * px_x).astype(np.int64), 0, npx - 1)
                iy = np.clip(np.rint(y0 + ay * px_y).astype(np.int64), 0, npy - 1)
                act_isl = isl_full[iy, ix]

    if n_isl < 2 and not pup_checked:
        lbl, ncomp = label(ctrl_mask > 0.5)
        min_area = max(4, int(0.02 * a_idx.size))
        comps = [
            (int((lbl == cid).sum()), cid)
            for cid in range(1, ncomp + 1)
            if int((lbl == cid).sum()) >= min_area
        ]
        comps.sort(reverse=True)
        if len(comps) >= 2:
            n_isl = min(len(comps), 32)
            for j, (_, cid) in enumerate(comps[:n_isl], start=1):
                act_isl[lbl.ravel()[a_idx] == cid] = j

    if n_isl >= 2:
        q_mat = np.column_stack([(act_isl == j).astype(np.float64) for j in range(1, n_isl + 1)])
    else:
        slope = float(np.tan(np.deg2rad(spider_deg)))
        is_ns = np.abs(dx) < slope * np.abs(dy)
        q_e = (~is_ns) & (dx >= 0.0)
        q_w = (~is_ns) & (dx < 0.0)
        q_n = is_ns & (dy >= 0.0)
        q_s = is_ns & (dy < 0.0)
        q_mat = np.column_stack(
            [q_e.ravel()[a_idx], q_n.ravel()[a_idx], q_w.ravel()[a_idx], q_s.ravel()[a_idx]]
        ).astype(np.float64)

    q_orth = q_mat - u_tt @ (u_tt.T @ q_mat)
    u_po, s_po, _ = np.linalg.svd(q_orth, full_matrices=False)
    keep = s_po > (1e-6 * max(float(s_po[0]), 1e-12))
    return u_po[:, keep]


def _map_pup_islands_to_dm(
    ctrl_mask: np.ndarray,
    pup_path: Path | None,
    dm_diam: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Map generic 4-neighbor BFS pupil islands (Voronoi-extended across spiders) onto DM grid.

    Returns (dm_isl[ny, nx], pup_act[ny, nx], n_isl, pup_checked), where `pup_act` is
    the rotation-invariant bilinearly interpolated normalized pupil transmission in [0, 1]
    at each DM actuator center. Returns n_isl=1 on a single unobstructed island (no spiders).
    """
    ny, nx = ctrl_mask.shape
    dm_isl = np.zeros((ny, nx), dtype=np.int32)
    pup_act = np.ones((ny, nx), dtype=np.float64)
    if pup_path is None or not pup_path.is_file():
        return dm_isl, pup_act, 0, False
    pup = np.asarray(fits.getdata(pup_path), dtype=np.float64)
    pmax = float(pup.max()) if pup.size > 0 else 0.0
    if pup.ndim != 2 or pmax <= 1e-12:
        return dm_isl, pup_act, 0, False

    npy, npx = pup.shape
    bin_p = pup > (0.55 * pmax)
    lbl, ncomp = label(bin_p)
    min_area = max(4, int(0.02 * int(bin_p.sum())))
    comps = [
        (int((lbl == cid).sum()), cid)
        for cid in range(1, ncomp + 1)
        if int((lbl == cid).sum()) >= min_area
    ]
    comps.sort(reverse=True)
    comps = comps[:32]
    if len(comps) <= 1:
        return dm_isl, pup_act, len(comps), True

    n_isl = len(comps)
    isl_map = np.zeros((npy, npx), dtype=np.int32)
    for j, (_, cid) in enumerate(comps, start=1):
        isl_map[lbl == cid] = j
    _, nearest = distance_transform_edt(isl_map == 0, return_indices=True)
    isl_full = isl_map[nearest[0], nearest[1]]

    yy, xx = np.indices((ny, nx), dtype=np.float64)
    pcy, pcx = 0.5 * (npy - 1), 0.5 * (npx - 1)
    if dm_diam > 0.05:
        span_x = dm_diam * float(npx)
        span_y = dm_diam * float(npy)
    else:
        a_mask = ctrl_mask > 0.5
        py_on, px_on = np.where(bin_p)
        r_pup = float(np.hypot(px_on - pcx, py_on - pcy).max())
        r_dm = (
            float(np.hypot(xx[a_mask] - 0.5 * (nx - 1), yy[a_mask] - 0.5 * (ny - 1)).max())
            if np.any(a_mask)
            else 1.0
        )
        pitch = r_pup / max(r_dm, 1.0)
        span_x = pitch * float(nx - 1)
        span_y = pitch * float(ny - 1)
    px_x = span_x / max(float(nx - 1), 1.0)
    px_y = span_y / max(float(ny - 1), 1.0)
    x0 = pcx - 0.5 * span_x
    y0 = pcy - 0.5 * span_y
    fx = x0 + xx * px_x
    fy = y0 + yy * px_y
    ix = np.clip(np.rint(fx).astype(np.int64), 0, npx - 1)
    iy = np.clip(np.rint(fy).astype(np.int64), 0, npy - 1)
    dm_isl = isl_full[iy, ix]

    x0f = np.floor(fx).astype(np.int64)
    y0f = np.floor(fy).astype(np.int64)
    dxf = fx - x0f
    dyf = fy - y0f
    x0c = np.clip(x0f, 0, npx - 1)
    x1c = np.clip(x0f + 1, 0, npx - 1)
    y0c = np.clip(y0f, 0, npy - 1)
    y1c = np.clip(y0f + 1, 0, npy - 1)
    pup_act = (
        (1.0 - dyf) * (1.0 - dxf) * pup[y0c, x0c]
        + (1.0 - dyf) * dxf * pup[y0c, x1c]
        + dyf * (1.0 - dxf) * pup[y1c, x0c]
        + dyf * dxf * pup[y1c, x1c]
    ) / pmax
    return dm_isl, pup_act, n_isl, True


def _trim_spider_mask_from_dmmap(
    ctrl_mask: np.ndarray,
    dmmap: np.ndarray,
    spider_thr: float,
    pup_path: Path | None = None,
    dm_diam: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Remove low-sensitivity or opaque spider-bridging actuators from ctrl_mask.

    Normalizes each active actuator's RM sensitivity `dmmap` by the 75th percentile
    in its radial annulus `|r - r_i| < 1.5` around the DM grid center so radial
    illumination / PyWFS-gain falloff cancels out.

    When an entrance pupil `pup_path` is provided, generic BFS island segmentation
    drops any opaque actuator (`pup_act < 0.06`, whether inside spider shadows or
    deep inside the central obstruction) plus any spider-bridging actuator whose
    3x3 active neighborhood bridges >= 2 distinct pupil islands and whose normalized
    RM sensitivity falls below `spider_thr`. This eliminates across-spider dipole
    wind-up and dark CO-interior actuator runaway while sparing all lit single-island
    CO-rim / outer-rim actuators and remaining an exact no-op on 1-island pupils.
    """
    if spider_thr <= 0.0:
        return ctrl_mask, 0
    ny, nx = ctrl_mask.shape
    a_mask = ctrl_mask > 0.5
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    cy = 0.5 * (ny - 1)
    cx = 0.5 * (nx - 1)
    rr = np.hypot(xx - cx, yy - cy)
    max_r = int(np.ceil(float(rr.max()))) + 2
    rad_p75 = np.zeros(max_r, dtype=np.float64)
    for ri in range(max_r):
        m_r = a_mask & (np.abs(rr - ri) < 1.5)
        if int(m_r.sum()) >= 5:
            rad_p75[ri] = float(np.percentile(dmmap[m_r], 75))
    r_idx = np.clip(np.rint(rr).astype(np.int64), 0, max_r - 1)
    denom = rad_p75[r_idx]
    low_sens = a_mask & (denom > 1e-12) & ((dmmap / np.maximum(denom, 1e-12)) < spider_thr)

    dm_isl, pup_act, n_isl, pup_checked = _map_pup_islands_to_dm(
        ctrl_mask, pup_path, dm_diam=dm_diam
    )
    if pup_checked:
        if n_isl <= 1:
            return ctrl_mask.astype(np.float64), 0
        cand = low_sens | (a_mask & (pup_act < 0.06))
        drop = np.zeros_like(a_mask)
        for ay, ax in np.argwhere(cand):
            if pup_act[ay, ax] < 0.06:
                drop[ay, ax] = True
                continue
            y0b, y1b = max(0, int(ay) - 1), min(ny, int(ay) + 2)
            x0b, x1b = max(0, int(ax) - 1), min(nx, int(ax) + 2)
            sub_isl = dm_isl[y0b:y1b, x0b:x1b][a_mask[y0b:y1b, x0b:x1b]]
            if np.unique(sub_isl).size >= 2:
                drop[ay, ax] = True
    else:
        drop = low_sens

    keep = a_mask & (~drop)
    n_drop = int(a_mask.sum()) - int(keep.sum())
    return keep.astype(np.float64), n_drop


def harmonic_slave_dm(
    modes_path: Path,
    ctrl_mask_path: Path,
    act_mask_path: Path,
    out_path: Path,
    null_petals: bool = False,
    spider_deg: float = 51.75,
    pup_path: Path | None = None,
    dm_diam: float = 0.0,
    dmmap_path: Path | None = None,
    spider_thr: float = 0.0,
    out_ctrl_mask_path: Path | None = None,
) -> None:
    with fits.open(modes_path) as hdul:
        modes = np.asarray(hdul[0].data, dtype=np.float64)
        in_hdr = hdul[0].header.copy()
    ctrl_mask = np.asarray(fits.getdata(ctrl_mask_path), dtype=np.float64)
    act_mask = np.asarray(fits.getdata(act_mask_path), dtype=np.float64)

    if modes.ndim != 3:
        raise ValueError(f"Expected 3D DM modes cube in {modes_path}, got shape {modes.shape}")
    nmodes, ny, nx = modes.shape
    if ctrl_mask.shape != (ny, nx) or act_mask.shape != (ny, nx):
        raise ValueError(
            f"Mask shapes ctrl={ctrl_mask.shape}, act={act_mask.shape} do not match DM ({ny}, {nx})"
        )

    n_sp_drop = 0
    if spider_thr > 0.0 and dmmap_path is not None and dmmap_path.is_file():
        dmmap = np.asarray(fits.getdata(dmmap_path), dtype=np.float64)
        if dmmap.shape == (ny, nx):
            ctrl_mask, n_sp_drop = _trim_spider_mask_from_dmmap(
                ctrl_mask, dmmap, spider_thr, pup_path=pup_path, dm_diam=dm_diam
            )
            if out_ctrl_mask_path is not None and n_sp_drop > 0:
                fits.writeto(out_ctrl_mask_path, ctrl_mask.astype(np.float32), overwrite=True)

    a_idx, s_idx, l_ss, l_sa, d_mask = build_harmonic_slaving_operator(ctrl_mask, act_mask)

    flat_in = modes.reshape(nmodes, ny * nx)
    flat_out = np.zeros_like(flat_in)
    n_null_pet = 0
    if a_idx.size > 0:
        u_a = flat_in[:, a_idx].T  # (n_act, nmodes)
        if null_petals:
            p_basis = _build_tt_orth_petal_basis(
                ctrl_mask, a_idx, spider_deg=spider_deg, pup_path=pup_path, dm_diam=dm_diam
            )
            if p_basis.shape[1] > 0:
                u_a = u_a - p_basis @ (p_basis.T @ u_a)
                n_null_pet = int(p_basis.shape[1])
        flat_out[:, a_idx] = u_a.T
        if s_idx.size > 0:
            solve_lss = factorized(l_ss)
            rhs = -(l_sa @ u_a)  # (n_slave, nmodes)
            u_s = solve_lss(rhs)
            flat_out[:, s_idx] = u_s.T

    out_cube = flat_out.reshape(nmodes, ny, nx).astype(np.float32)
    out_hdr = fits.Header()
    for key in (
        "CMBASIS", "NACT_CTR", "L0_DIAM", "PIN_TT", "NULLPET", "PINPET",
        "NISLANDS", "NPETALS", "NPETPIN", "NPETNULL", "DM_ORTH", "DM_COND",
    ):
        if key in in_hdr:
            out_hdr[key] = (in_hdr[key], in_hdr.comments[key])
    if n_null_pet > 0:
        out_hdr["NULLPET"] = (1, "Pupil island-piston modes nulled")
        out_hdr["NPETNULL"] = (n_null_pet, "Nulled island-piston mode count")
    fits.writeto(out_path, out_cube, header=out_hdr, overwrite=True)
    pet_msg = f", null_petals={n_null_pet}" if n_null_pet > 0 else ""
    sp_msg = f", spider_slaved={n_sp_drop}(thr={spider_thr:.2f})" if n_sp_drop > 0 else ""
    print(
        f"[calib_masks_slave] harmonic-slave-dm: {nmodes} modes ({nx}x{ny}), "
        f"active={a_idx.size}, slaved={s_idx.size}, total_act={int(d_mask.sum())}{sp_msg}{pet_msg}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="PyWFS mask dilation and harmonic DM slaving helpers")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dil = sub.add_parser("dilate-wfsmask", help="Binary disk dilation of 2D WFS mask")
    p_dil.add_argument("--in", dest="in_path", required=True, type=Path)
    p_dil.add_argument("--out", dest="out_path", required=True, type=Path)
    p_dil.add_argument("--radius", required=True, type=float)
    p_dil.add_argument("--mode", choices=("cobs", "inward", "full"), default="cobs")
    p_dil.add_argument("--cobs-scale", type=float, default=1.37)

    p_slv = sub.add_parser("harmonic-slave-dm", help="Harmonic slaving of DM modes on act \\ ctrl")
    p_slv.add_argument("--modes", required=True, type=Path)
    p_slv.add_argument("--ctrl-mask", required=True, type=Path)
    p_slv.add_argument("--act-mask", required=True, type=Path)
    p_slv.add_argument("--out", required=True, type=Path)
    p_slv.add_argument("--null-petals", action="store_true", help="Project out TT-orth pupil island-piston modes")
    p_slv.add_argument("--spider-deg", type=float, default=51.75)
    p_slv.add_argument("--pup", type=Path, default=None, help="Optional 2D entrance pupil amplitude FITS for generic BFS island nulling")
    p_slv.add_argument("--dm-diam", type=float, default=0.0, help="Optional DM span fraction of --pup box (0=auto)")
    p_slv.add_argument("--dmmap", type=Path, default=None, help="Optional RM sensitivity map dmmap.fits for spider slaving")
    p_slv.add_argument("--spider-thr", type=float, default=0.0, help="Radially-normalized dmmap/p75(r) threshold below which actuators are harmonically slaved (0=off)")
    p_slv.add_argument("--out-ctrl-mask", type=Path, default=None, help="Optional path to write updated ctrl-mask after spider trimming")

    p_sp = sub.add_parser("trim-spider-mask", help="Trim spider-bridging low-sensitivity actuators from ctrl_mask")
    p_sp.add_argument("--ctrl-mask", required=True, type=Path)
    p_sp.add_argument("--dmmap", required=True, type=Path)
    p_sp.add_argument("--spider-thr", required=True, type=float)
    p_sp.add_argument("--out", required=True, type=Path)
    p_sp.add_argument("--pup", type=Path, default=None, help="Optional 2D entrance pupil FITS for multi-island spider-bridge gating")
    p_sp.add_argument("--dm-diam", type=float, default=0.0, help="Optional DM span fraction of --pup box (0=auto)")

    args = ap.parse_args()
    if args.cmd == "dilate-wfsmask":
        dilate_wfsmask(args.in_path, args.out_path, args.radius, mode=args.mode, cobs_scale=args.cobs_scale)
    elif args.cmd == "trim-spider-mask":
        cm = np.asarray(fits.getdata(args.ctrl_mask), dtype=np.float64)
        dm = np.asarray(fits.getdata(args.dmmap), dtype=np.float64)
        if cm.shape != dm.shape:
            raise ValueError(f"ctrl-mask shape {cm.shape} != dmmap shape {dm.shape}")
        kept, n_drop = _trim_spider_mask_from_dmmap(
            cm, dm, float(args.spider_thr), pup_path=args.pup, dm_diam=float(args.dm_diam)
        )
        fits.writeto(args.out, kept.astype(np.float32), overwrite=True)
        print(
            f"[calib_masks_slave] trim-spider-mask thr={args.spider_thr:.2f} "
            f"(pup={'yes' if (args.pup is not None and args.pup.is_file()) else 'no'}): "
            f"{int((cm > 0.5).sum())} -> {int((kept > 0.5).sum())} active (-{n_drop} spider-bridging)"
        )
    elif args.cmd == "harmonic-slave-dm":
        harmonic_slave_dm(
            args.modes,
            args.ctrl_mask,
            args.act_mask,
            args.out,
            null_petals=bool(args.null_petals),
            spider_deg=float(args.spider_deg),
            pup_path=args.pup,
            dm_diam=float(args.dm_diam),
            dmmap_path=args.dmmap,
            spider_thr=float(args.spider_thr),
            out_ctrl_mask_path=args.out_ctrl_mask,
        )


if __name__ == "__main__":
    main()
