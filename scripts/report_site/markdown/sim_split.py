#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Simulation REPORT.md section splitter and HTML heading TOC extraction."""

from __future__ import annotations

import html
import re

from .parser import FENCE_OPEN_RE

H_TAG_RE = re.compile(r'<h([23])\s+id="([^"]+)">(.*?)</h\1>', re.DOTALL)
_MD_IMG_SRC_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")

_PSF_SUMMARY_IMGS = {"psf_comparison_2x3.png", "psf_radial_profiles.png"}
_WF_STATS_IMGS = {"wf_stats_2x3.png"}
_CONFIG_PERTURB_IMGS = {"perturb_summary_2x2.png"}
_PYRWFS_SNAP_IMGS = {"wfs_samples_5x4.png"}


def _line_img_target(line: str) -> str:
    """Return the bare filename referenced by a markdown image line, or ''."""
    m = _MD_IMG_SRC_RE.search(line)
    if not m:
        return ""
    return m.group(1).strip().split("/")[-1]


def _split_h3_subsections(sec_lines: list[str]) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Split lines after an H2 heading into (preamble_lines, [(h3_title, h3_lines), ...])."""
    sub_pre: list[str] = []
    sub_groups: list[tuple[str, list[str]]] = []
    cur_h3: str | None = None
    cur_sub: list[str] = []
    sub_fence = False
    for sl in sec_lines[1:]:
        if FENCE_OPEN_RE.match(sl.strip()) or (
            sub_fence and sl.strip().startswith("```")
        ):
            sub_fence = not sub_fence
        if not sub_fence and sl.startswith("### "):
            if cur_h3 is not None:
                sub_groups.append((cur_h3, cur_sub))
            cur_h3 = sl[4:].strip()
            cur_sub = [sl]
        elif cur_h3 is None:
            sub_pre.append(sl)
        else:
            cur_sub.append(sl)
    if cur_h3 is not None:
        sub_groups.append((cur_h3, cur_sub))
    return sub_pre, sub_groups


def extract_modalwhite_markdown(eof_md: str) -> str:
    """Extract 'Closed-Loop Modal Whiteness Audit' from EOF markdown and normalize to H2."""
    if not eof_md:
        return ""
    lines = eof_md.splitlines()
    out: list[str] = []
    capturing = False
    in_fence = False
    for ln in lines:
        if FENCE_OPEN_RE.match(ln.strip()) or (in_fence and ln.strip().startswith("```")):
            in_fence = not in_fence
        if not in_fence and (ln.startswith("### ") or ln.startswith("## ")):
            low_h = ln.lower()
            if "whiteness" in low_h or "modalwhite" in low_h:
                capturing = True
                title_txt = ln[4:].strip() if ln.startswith("### ") else ln[3:].strip()
                out.append("## " + title_txt)
                continue
            if capturing:
                break
        if capturing:
            out.append(ln)
    return "\n".join(out).strip()


def strip_video_lines_from_markdown(md_text: str, video_names: set[str]) -> str:
    """Remove standalone markdown video embed lines already shown in the Video Studio."""
    if not md_text or not video_names:
        return md_text
    kept: list[str] = []
    for ln in md_text.splitlines():
        tgt = _line_img_target(ln)
        if tgt and tgt in video_names:
            continue
        kept.append(ln)
    return "\n".join(kept).strip()


def split_simulation_markdown(md_text: str) -> dict[str, str]:
    """Split simulation REPORT.md cleanly across Configuration, Optical, EOF, and Repro.

    Key deduplication & organization rules:
    - ``PSOL Predictive Control Performance`` routes to ``eof`` (moved to eof.html when active).
    - ``Loop Calibration, Latency & Modal Control`` routes to ``loop_calib_md`` (for config.html).
    - ``perturb_summary_2x2.png`` routes out of optical figures (lives on config.html).
    - ``psf_comparison_2x3.png`` / ``psf_radial_profiles.png`` co-locate into Long-Exposure PSF Summary.
    - ``wf_stats_2x3.png`` co-locates into Wavefront OPD Statistics.
    - ``Temporal Evolution Summary`` separates duplicate inline video subsections (``video_md``)
      from percentile tables (``temporal_md``) and instantaneous snapshot sheets (``snapshots_md``).
    """
    lines = md_text.splitlines()
    title = ""
    preamble_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    cur_h2: str | None = None
    cur_lines: list[str] = []
    in_fence = False

    for line in lines:
        if FENCE_OPEN_RE.match(line.strip()) or (in_fence and line.strip().startswith("```")):
            in_fence = not in_fence
        if not in_fence and line.startswith("# ") and not title:
            title = re.sub(r"`([^`]*)`", r"\1", line[2:].strip())
            continue
        if not in_fence and line.startswith("## "):
            if cur_h2 is not None:
                sections.append((cur_h2, cur_lines))
            cur_h2 = line[3:].strip()
            cur_lines = [line]
        elif cur_h2 is None:
            preamble_lines.append(line)
        else:
            cur_lines.append(line)

    if cur_h2 is not None:
        sections.append((cur_h2, cur_lines))

    # First pass: check whether co-location target H2 sections exist in this REPORT.md
    has_psf_summary_h2 = any("long-exposure psf summary" in h.lower() for h, _ in sections)
    has_wf_stats_h2 = any("wavefront opd statistics" in h.lower() for h, _ in sections)

    config_parts: list[str] = []
    gui_parts: list[str] = []
    loop_calib_parts: list[str] = []
    eof_parts: list[str] = []
    temporal_parts: list[str] = []
    video_parts: list[str] = []
    snapshots_lines: list[str] = []
    wfs_snap_lines: list[str] = []
    repro_parts: list[str] = []

    psf_coloc_lines: list[str] = []
    wf_coloc_lines: list[str] = []
    optical_entries: list[tuple[str, list[str]]] = []

    for h2_title, sec_lines in sections:
        low = h2_title.lower()
        if "optical bench" in low or "polychromatic passbands" in low:
            config_parts.append("\n".join(sec_lines).strip())
        elif "reproducibility" in low:
            repro_parts.append("\n".join(sec_lines).strip())
        elif "predictive control" in low or "modal whiteness" in low or "modalwhite" in low or "modal residual variance" in low or "modalbudget" in low:
            eof_parts.append("\n".join(sec_lines).strip())
        elif "temporal evolution summary" in low:
            sub_pre, sub_groups = _split_h3_subsections(sec_lines)
            t_keep: list[str] = [*sub_pre]
            for h3_title, h3_lines in sub_groups:
                h3_low = h3_title.lower()
                if "(video)" in h3_low or "evolution (video)" in h3_low:
                    video_parts.append("\n".join(h3_lines).strip())
                else:
                    t_keep.extend(["", *h3_lines])
            if any(x.strip() for x in t_keep):
                temporal_parts.append("\n".join(t_keep).strip())
        elif low == "figures":
            sub_pre, sub_groups = _split_h3_subsections(sec_lines)
            opt_figs: list[str] = ["## Figures", *sub_pre]
            for h3_title, h3_lines in sub_groups:
                h3_low = h3_title.lower()
                if "hardware simulator gui" in h3_low:
                    gui_parts.append("\n".join(h3_lines).strip())
                elif "loop calibration" in h3_low or "latency & modal control" in h3_low:
                    promoted = ["## " + h3_title, *h3_lines[1:]]
                    loop_calib_parts.append("\n".join(promoted).strip())
                elif "long-exposure psf & wavefront" in h3_low and (
                    has_psf_summary_h2 or has_wf_stats_h2
                ):
                    leftover: list[str] = []
                    for ln in h3_lines[1:]:
                        tgt = _line_img_target(ln)
                        if tgt in _PSF_SUMMARY_IMGS and has_psf_summary_h2:
                            psf_coloc_lines.append(ln.lstrip("- ").strip())
                        elif tgt in _WF_STATS_IMGS and has_wf_stats_h2:
                            wf_coloc_lines.append(ln.lstrip("- ").strip())
                        elif ln.strip():
                            leftover.append(ln)
                    if leftover:
                        opt_figs.extend(["", h3_lines[0], *leftover])
                elif "time-series" in h3_low and "snapshot" in h3_low:
                    for ln in h3_lines[1:]:
                        if not ln.strip():
                            snapshots_lines.append("")
                            continue
                        tgt = _line_img_target(ln)
                        if tgt in _CONFIG_PERTURB_IMGS:
                            # Already interactive in Optical Explorer & displayed on config.html
                            continue
                        if tgt in _PSF_SUMMARY_IMGS and has_psf_summary_h2:
                            psf_coloc_lines.append(ln.lstrip("- ").strip())
                            continue
                        if tgt in _PYRWFS_SNAP_IMGS:
                            wfs_snap_lines.append(ln)
                        else:
                            snapshots_lines.append(ln)
                else:
                    opt_figs.extend(["", *h3_lines])
            if len(opt_figs) > 1 and any(x.strip() for x in opt_figs[1:]):
                optical_entries.append(("figures", opt_figs))
        else:
            sub_pre, sub_groups = _split_h3_subsections(sec_lines)
            mw_subs = [
                (h3_t, h3_l)
                for h3_t, h3_l in sub_groups
                if any(
                    k in h3_t.lower()
                    for k in ("whiteness", "modalwhite", "modal residual variance", "modalbudget")
                )
            ]
            if mw_subs:
                kept_lines: list[str] = [sec_lines[0], *sub_pre]
                for h3_t, h3_l in sub_groups:
                    if any(
                        k in h3_t.lower()
                        for k in ("whiteness", "modalwhite", "modal residual variance", "modalbudget")
                    ):
                        eof_parts.append("\n".join(h3_l).strip())
                    else:
                        kept_lines.extend(["", *h3_l])
                optical_entries.append((low, kept_lines))
            else:
                optical_entries.append((low, list(sec_lines)))

    # Second pass: co-locate PSF & WF summary figures into their owning sections
    optical_parts: list[str] = []
    for low, sec_lines in optical_entries:
        if "long-exposure psf summary" in low and psf_coloc_lines:
            sec_lines = [*sec_lines, "", *psf_coloc_lines]
        elif "wavefront opd statistics" in low and wf_coloc_lines:
            sec_lines = [*sec_lines, "", *wf_coloc_lines]
        optical_parts.append("\n".join(sec_lines).strip())

    preamble_text = "\n".join(preamble_lines).strip()
    if not optical_parts and not temporal_parts and not eof_parts and preamble_text:
        optical_parts.append(preamble_text)

    return {
        "title": title,
        "preamble": preamble_text,
        "config": "\n\n".join(p for p in config_parts if p),
        "gui_md": "\n\n".join(p for p in gui_parts if p),
        "loop_calib_md": "\n\n".join(p for p in loop_calib_parts if p),
        "eof": "\n\n".join(p for p in eof_parts if p),
        "optical": "\n\n".join(p for p in optical_parts if p),
        "temporal_md": "\n\n".join(p for p in temporal_parts if p),
        "video_md": "\n\n".join(p for p in video_parts if p),
        "snapshots_md": "\n".join(snapshots_lines).strip(),
        "wfs_snap_md": "\n".join(wfs_snap_lines).strip(),
        "repro": "\n\n".join(p for p in repro_parts if p),
    }


def extract_toc_items(body_html: str) -> list[tuple[str, str]]:
    """Extract ordered (heading_id, label) pairs for all <h2> headings in body_html."""
    items: list[tuple[str, str]] = []
    for match in H_TAG_RE.finditer(body_html):
        lvl, hid, inner = match.groups()
        if lvl != "2":
            continue
        stripped = re.sub(
            r'<small class="section-cat-badges">.*?</small>',
            "",
            inner,
            flags=re.DOTALL,
        )
        plain = html.unescape(re.sub(r"<[^>]+>", "", stripped)).strip()
        if plain:
            items.append((hid, plain))
    return items


def extract_toc_html(body_html: str, title: str = "On This Page") -> str:
    """Build a compact inline Table of Contents bar from <h2> headings."""
    items = extract_toc_items(body_html)
    if len(items) < 2:
        return ""
    links = "".join(
        f'<a class="toc-chip" href="#{html.escape(hid, quote=True)}">'
        f"{html.escape(lbl, quote=False)}</a>"
        for hid, lbl in items
    )
    return (
        '<nav class="toc-bar" aria-label="Section navigation">'
        f'<span class="toc-label">{html.escape(title, quote=False)}:</span>'
        f"{links}</nav>"
    )
