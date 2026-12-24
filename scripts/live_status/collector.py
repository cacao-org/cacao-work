#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Auto-discover active AO simulations, SHM telemetry, phases, and host metrics."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from typing import Any

# Canonical category mapping for sysmon phase identifiers (matches report_site categories).
PHASE_CATEGORIES: dict[str, str] = {
    "deploy_bench": "simulation",
    "dl_reference": "simulation",
    "deploy_loops": "loop_operation",
    "calib_stage1": "calibration",
    "calib_stage2": "calibration",
    "calib_stage3": "calibration",
    "selfrm_calib": "calibration",
    "testol_calib": "calibration",
    "closed_loop_warmup": "loop_operation",
    "pf_warmup": "calibration",
    "closed_loop_10s": "loop_operation",
    "flush_tlm": "analysis",
    "save_psfs": "analysis",
    "modalwhite": "analysis",
    "selfrm_onsky": "calibration",
    "calib_2wfs1dm": "calibration",
    "tlm_analysis": "analysis",
    "ao_report": "analysis",
    "microbench": "analysis",
}

PHASE_ORDER: tuple[str, ...] = (
    "deploy_bench",
    "dl_reference",
    "deploy_loops",
    "calib_stage1",
    "calib_stage2",
    "calib_stage3",
    "selfrm_calib",
    "testol_calib",
    "closed_loop_warmup",
    "pf_warmup",
    "closed_loop_10s",
    "flush_tlm",
    "save_psfs",
    "modalwhite",
    "selfrm_onsky",
    "tlm_analysis",
    "ao_report",
)

KEY_STREAMS: tuple[str, ...] = (
    "outarraypha",
    "csim_wfs_nir",
    "csim_wfs_vis",
    "csim_wfs_lowfs",
    "psf_nir_stg1_long",
    "psf_nir_final_long",
    "psf_vis_final_long",
    "psf_nir_coro_long",
    "coro_pre_lyot_long",
    "dm01disp",
    "dm02disp",
    "csim_wfs",
    "csim_fpcam",
    "csim_fplong",
    "dm00disp",
)

_BATCH_SHM_SCRIPT = r"""
_g() {
    local k="$1" expr="$2" v=""
    if @get v="${expr}" 2>/dev/null; then
        printf '%s=%s\n' "${k}" "${v}"
    fi
}
_g nir_stg1_sr  "s.psf_nir_stg1_long.kw.STREHL"
_g nir_final_sr "s.psf_nir_final_long.kw.STREHL"
_g vis_final_sr "s.psf_vis_final_long.kw.STREHL"
_g coro_sr      "s.psf_nir_coro_long.kw.STREHL"
_g lowfs_frac   "s.coro_pre_lyot_long.kw.F_LOWFS"
_g ht_sr_ave    "f.csim_htsim.strehl_ave"
_g ht_sr_inst   "f.csim_htsim.strehl_inst"
_g ht_turb      "f.csim_htsim.turb_gain"
_g ht_wfs_en    "f.csim_htsim.wfstat_enable"
_g ht_wfs_fr    "f.csim_htsim.wfstat_frames"
_g ht_wfs_tk    "f.csim_htsim.wfstat_ticks"
_g mod_s1_sr    "f.csim_nir_stg1.strehl_ave"
_g mod_s2_sr    "f.csim_nir_final.strehl_ave"
_g mod_vis_sr   "f.csim_vis_final.strehl_ave"
_g mod_coro_sr  "f.csim_nir_coro.strehl_ave"
_g sci_sr_ave   "f.csim_sci.strehl_ave"
_g sci_sr_inst  "f.csim_sci.strehl_inst"
_g atm_seeing   "f.csim_atmturb.seeing"
_g atm_wrot     "f.csim_atmturb.wind_rot_deg"
_g l1_on        "f.mfilt-1.loopON"
_g l1_gain      "f.mfilt-1.loopgain"
_g l1_mult      "f.mfilt-1.loopmult"
_g l2_on        "f.mfilt-2.loopON"
_g l2_gain      "f.mfilt-2.loopgain"
_g l2_mult      "f.mfilt-2.loopmult"
_g l3_on        "f.mfilt-3.loopON"
_g l3_gain      "f.mfilt-3.loopgain"
_g l3_mult      "f.mfilt-3.loopmult"
_g pf1_mix      "f.applyPF-1.pf_mix"
_g pf2_mix      "f.applyPF-2.pf_mix"
_g petal_en     "f.petal-1.enable"
_g petal_j      "f.petal-1.n_jumps"
_g petal_we     "f.petal-1.w_e"
_g petal_wn     "f.petal-1.w_n"
_g petal_ww     "f.petal-1.w_w"
_g petal_ws     "f.petal-1.w_s"
_g vtt_en       "f.vis_tt-2.enable"
_g vtt_steps    "f.vis_tt-2.n_steps"
_g vtt_cx       "f.vis_tt-2.cmd_x_mas"
_g vtt_cy       "f.vis_tt-2.cmd_y_mas"
"""


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if fval != fval or fval in (float("inf"), float("-inf")):
        return None
    return fval


def _safe_int(val: Any) -> int | None:
    fval = _safe_float(val)
    if fval is None:
        return None
    return int(round(fval))


def _parse_bool_flag(val: str | None) -> bool | None:
    if val is None or val == "":
        return None
    low = val.strip().lower()
    if low in ("on", "1", "true", "yes"):
        return True
    if low in ("off", "0", "false", "no"):
        return False
    return None


def _iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _human_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def parse_runner_cmdline(argv: list[str]) -> dict[str, Any]:
    """Extract normalized configuration parameters from a simulation CLI argv."""
    opts: dict[str, Any] = {}
    value_flags = {
        "--preset": ("preset", str),
        "--outdir": ("outdir", str),
        "--seeing": ("seeing_arcsec", float),
        "--phys-time": ("phys_time_s", float),
        "--bench-mode": ("bench_mode", str),
        "--mode": ("bench_mode", str),
        "--rate": ("rate_hz", float),
        "--wall-rate": ("wall_rate_hz", float),
        "--wfs1-rate": ("wfs1_rate_hz", float),
        "--pf-mode": ("pf_mode", str),
        "--pf-order": ("pf_order", int),
        "--pf-blocksize": ("pf_blocksize", int),
        "--pf-warmup-sec": ("pf_warmup_s", float),
        "--wfs1-mod-rad": ("wfs1_mod_rad", float),
        "--wfs2-mod-rad": ("wfs2_mod_rad", float),
        "--vis-ttm-mode": ("vis_ttm_mode", str),
        "--vis-ttm-period": ("vis_ttm_period_s", float),
        "--nir-ttm-mode": ("nir_ttm_mode", str),
        "--load-rm": ("load_rm", str),
        "--save-rm": ("save_rm", str),
        "--save-telemetry": ("save_telemetry", str),
        "--star-mag": ("star_mag", float),
        "--gain1": ("gain1", float),
        "--gain2": ("gain2", float),
        "--petal-test-inject": ("petal_test_inject", str),
    }
    bool_flags = {
        "--predictive": "predictive",
        "--selflearn": "selflearn",
        "--petal-ctrl": "petal_ctrl",
        "--no-lowfs": "no_lowfs",
        "--no-stage2": "no_stage2",
        "--calib-2wfs1dm": "calib_2wfs1dm",
        "--windlayers1": "windlayers1",
        "--modalwhite": "modalwhite",
        "--fast-calib": "fast_calib",
        "--calibrate": "calibrate",
        "--close": "close",
    }
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok in bool_flags:
            opts[bool_flags[tok]] = True
            i += 1
            continue
        if tok in value_flags and i + 1 < n:
            key, caster = value_flags[tok]
            raw = argv[i + 1]
            try:
                opts[key] = caster(raw)
            except (TypeError, ValueError):
                opts[key] = raw
            i += 2
            continue
        if tok.startswith("--") and "=" in tok:
            flag, raw = tok.split("=", 1)
            if flag in value_flags:
                key, caster = value_flags[flag]
                try:
                    opts[key] = caster(raw)
                except (TypeError, ValueError):
                    opts[key] = raw
        i += 1
    preset_raw = str(opts.get("preset") or "").strip().upper()
    if preset_raw in ("DEFAULT", "STAGE1"):
        preset_defaults: dict[str, Any] = {
            "preset": preset_raw,
            "seeing_arcsec": 0.8,
            "star_mag": 8.0,
            "phys_time_s": 30.0,
            "bench_mode": "fused",
            "wfs1_rate_hz": 1000.0,
            "wfs1_mod_rad": 0.0,
            "wfs2_mod_rad": 0.0,
            "pf_mode": "eof",
            "pf_order": 24,
            "pf_blocksize": 32,
            "pf_warmup_s": 30.0,
            "gain1": 0.45,
            "gain2": 0.35,
            "nir_ttm_mode": "align",
            "save_telemetry": "standard",
            "petal_test_inject": "3:1@3.0",
            "predictive": True,
            "selflearn": True,
            "petal_ctrl": True,
            "no_lowfs": True,
            "windlayers1": True,
            "modalwhite": True,
        }
        if preset_raw == "DEFAULT":
            preset_defaults.update(
                {
                    "outdir": "_work/ao3k_scexao_2stage_opt_ttm1hz",
                    "vis_ttm_mode": "stage2",
                    "vis_ttm_period_s": 1.0,
                }
            )
        else:
            preset_defaults.update(
                {
                    "outdir": "_work/ao3k_stage1",
                    "no_stage2": True,
                    "vis_ttm_mode": "off",
                }
            )
        for pk, pv in preset_defaults.items():
            opts.setdefault(pk, pv)
    return opts


def build_phase_timeline(
    phases_path: Path,
    *,
    now_epoch: float,
    min_start_epoch: float | None = None,
) -> dict[str, Any]:
    """Parse sysmon compute_phases.tsv into structured completed + active phases."""
    if not phases_path.is_file():
        return {"phases": [], "current": None, "completed_count": 0, "total_expected": 0}
    try:
        lines = phases_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {"phases": [], "current": None, "completed_count": 0, "total_expected": 0}

    raw_rows: list[tuple[float, str, str]] = []
    for line in lines:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        ts = _safe_float(parts[0])
        if ts is None:
            continue
        pid = parts[1].strip()
        label = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else pid
        raw_rows.append((ts, pid, label))

    if not raw_rows:
        return {"phases": [], "current": None, "completed_count": 0, "total_expected": 0}

    # Guard against stale compute_phases.tsv left over from an earlier run in same outdir.
    if min_start_epoch is not None and raw_rows[0][0] < min_start_epoch - 10.0:
        return {"phases": [], "current": None, "completed_count": 0, "total_expected": 0}

    phases: list[dict[str, Any]] = []
    for idx, (ts, pid, label) in enumerate(raw_rows):
        is_last = idx == len(raw_rows) - 1
        end_ts = now_epoch if is_last else raw_rows[idx + 1][0]
        dur = max(0.0, end_ts - ts)
        phases.append(
            {
                "id": pid,
                "label": label,
                "category": PHASE_CATEGORIES.get(pid, "simulation"),
                "start_epoch": round(ts, 2),
                "duration_s": round(dur, 1),
                "state": "active" if is_last else "done",
            }
        )

    current = phases[-1]
    seen_ids = {p["id"] for p in phases}
    expected_total = len(PHASE_ORDER)
    for pid in seen_ids:
        if pid not in PHASE_ORDER:
            expected_total += 1

    return {
        "phases": phases,
        "current": current,
        "completed_count": max(0, len(phases) - 1),
        "total_expected": max(expected_total, len(phases)),
    }


def _read_boot_time() -> float:
    try:
        for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
            if line.startswith("btime "):
                return float(line.split()[1])
    except OSError:
        pass
    return 0.0


def _read_cpu_topology(
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
) -> dict[str, Any]:
    """Read CPU model name, physical socket count, and physical core count."""
    model = ""
    sockets: set[str] = set()
    cores: set[tuple[str, str]] = set()
    logical = 0
    stanza: dict[str, str] = {}

    def _flush() -> None:
        nonlocal model, logical
        if not stanza:
            return
        if "processor" in stanza:
            logical += 1
        if not model and stanza.get("model name"):
            model = stanza["model name"]
        phys = stanza.get("physical id")
        cid = stanza.get("core id")
        if phys is not None:
            sockets.add(phys)
            if cid is not None:
                cores.add((phys, cid))
        elif cid is not None:
            cores.add(("0", cid))

    try:
        for raw_line in cpuinfo_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if not raw_line.strip():
                _flush()
                stanza = {}
                continue
            if ":" in raw_line:
                k, v = raw_line.split(":", 1)
                stanza[k.strip().lower()] = v.strip()
        _flush()
    except OSError:
        pass

    fallback_logical = logical or (os.cpu_count() or 1)
    return {
        "cpu_model": model or "Linux CPU",
        "cpu_sockets": len(sockets) if sockets else 1,
        "cpu_cores": len(cores) if cores else fallback_logical,
    }


def _read_cpu_model() -> str:
    return str(_read_cpu_topology()["cpu_model"])


def _read_proc_nvidia_gpus(
    gpus_dir: Path = Path("/proc/driver/nvidia/gpus"),
) -> list[dict[str, str]]:
    """Read NVIDIA GPU model and firmware status from /proc/driver/nvidia/gpus."""
    gpus: list[dict[str, str]] = []
    try:
        if not gpus_dir.is_dir():
            return gpus
        for info_path in sorted(gpus_dir.glob("*/information")):
            try:
                text = info_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            name = ""
            firmware = ""
            for line in text.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                kl = k.strip().lower()
                if kl == "model":
                    name = v.strip()
                elif kl == "gpu firmware":
                    firmware = v.strip()
            if name:
                gpus.append({"name": name, "firmware": firmware})
    except OSError:
        pass
    return gpus


class LiveStatusCollector:
    """Collect live simulation, SHM telemetry, hardware, and recent run snapshots."""

    def __init__(
        self,
        *,
        repo_root: Path,
        work_dir: Path | None = None,
        site_dir: Path | None = None,
        milk_bin_dir: Path | None = None,
        history_len: int = 120,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.work_dir = (work_dir or (self.repo_root / "_work")).resolve()
        self.site_dir = (site_dir or (self.work_dir / "_web_site")).resolve()
        self.milk_bin_dir = milk_bin_dir or self._detect_milk_bin_dir()
        self._boot_time = _read_boot_time()
        self._clk_tck = float(os.sysconf("SC_CLK_TCK"))
        self._hostname = socket.gethostname()
        topo = _read_cpu_topology()
        self._cpu_model = str(topo["cpu_model"])
        self._cpu_sockets = int(topo["cpu_sockets"])
        self._cpu_cores = int(topo["cpu_cores"])
        self._cpu_count = os.cpu_count() or 1
        self._started_epoch = time.time()
        self._seq = 0
        self._prev_cpu_totals: tuple[int, int] | None = None
        self._prev_stream_counts: dict[str, tuple[float, int]] = {}
        self._active_run_key: str = ""
        self._history: deque[dict[str, Any]] = deque(maxlen=history_len)
        self._recent_cache: list[dict[str, Any]] = []
        self._recent_cache_ts: float = 0.0
        self._gpu_cache: tuple[dict[str, Any] | None, str, str] = (None, "", "")
        self._gpu_cache_ts: float = 0.0

    def _detect_milk_bin_dir(self) -> Path | None:
        env_root = os.environ.get("MILK_INSTALL_ROOT") or os.environ.get("MILK_ROOT")
        if env_root:
            cand = Path(env_root) / "bin"
            if (cand / "milk-stream-list").is_file():
                return cand
        milk_src = self.repo_root.parent / "milk" / "_install"
        if milk_src.is_dir():
            for sub in sorted(milk_src.glob("milk-*"), reverse=True):
                cand = sub / "bin"
                if (cand / "milk-stream-list").is_file():
                    return cand
        return None

    def _milk_env(self, shm_dir: str | None = None) -> dict[str, str]:
        env = os.environ.copy()
        if self.milk_bin_dir is not None:
            install_root = self.milk_bin_dir.parent
            env["MILK_INSTALL_ROOT"] = str(install_root)
            env["MILK_INSTALLDIR"] = str(install_root)
            env["MILK_ROOT"] = str(install_root)
            env["PATH"] = f"{self.milk_bin_dir}:{env.get('PATH', '')}"
            lib_dir = install_root / "lib"
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else str(lib_dir)
        if shm_dir:
            env["MILK_SHM_DIR"] = shm_dir
            env["MILK_PROC_DIR"] = str(Path(shm_dir) / "proc")
        env["MILK_QUIET"] = "1"
        return env

    def _scan_processes(self) -> list[dict[str, Any]]:
        """Read current user's processes from /proc without spawning ps."""
        my_uid = os.getuid()
        procs: list[dict[str, Any]] = []
        proc_root = Path("/proc")
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                st = entry.stat()
                if st.st_uid != my_uid:
                    continue
                raw_cmd = (entry / "cmdline").read_bytes()
                if not raw_cmd:
                    continue
                argv = [
                    part.decode("utf-8", errors="replace")
                    for part in raw_cmd.split(b"\x00")
                    if part
                ]
                stat_text = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rparen = stat_text.rfind(")")
            if rparen < 0:
                continue
            fields = stat_text[rparen + 2 :].split()
            if len(fields) < 20:
                continue
            ppid = int(fields[1])
            start_ticks = int(fields[19])
            start_epoch = self._boot_time + (start_ticks / self._clk_tck)
            procs.append(
                {
                    "pid": pid,
                    "ppid": ppid,
                    "argv": argv,
                    "cmd": " ".join(argv),
                    "start_epoch": start_epoch,
                }
            )
        return procs

    @staticmethod
    def _read_proc_env(pid: int) -> dict[str, str]:
        env: dict[str, str] = {}
        try:
            raw = Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            return env
        for item in raw.split(b"\x00"):
            if b"=" not in item:
                continue
            k, v = item.split(b"=", 1)
            key = k.decode("utf-8", errors="replace")
            if key in (
                "MILK_SHM_DIR",
                "MILK_PROC_DIR",
                "CACAOSIM_WORKDIR",
                "CACAO_LOOPNAME",
                "CACAO_LOOPNUMBER",
                "CACAO_WORK_ROOT",
            ):
                env[key] = v.decode("utf-8", errors="replace")
        return env

    @staticmethod
    def _read_proc_cwd(pid: int) -> Path | None:
        try:
            return Path(os.readlink(f"/proc/{pid}/cwd"))
        except OSError:
            return None

    def _discover_active_simulations(
        self,
        procs: list[dict[str, Any]],
        now_epoch: float,
    ) -> list[dict[str, Any]]:
        """Identify active AO simulations, study sweeps, and live benches."""
        by_pid = {p["pid"]: p for p in procs}

        def find_ancestor_study(pid: int) -> str | None:
            cur = by_pid.get(pid)
            depth = 0
            while cur is not None and depth < 12:
                cmd = cur["cmd"]
                m = re.search(r"scripts/studies/([A-Za-z0-9_./-]+)", cmd)
                if m:
                    return m.group(1)
                cur = by_pid.get(cur["ppid"])
                depth += 1
            return None

        # Index active milk-sysmon processes by ppid/ancestor to resolve exact outdir.
        sysmon_outdirs: dict[int, Path] = {}
        for p in procs:
            if p["argv"] and Path(p["argv"][0]).name == "milk-sysmon":
                argv = p["argv"]
                for i, tok in enumerate(argv):
                    if tok in ("-p", "-o") and i + 1 < len(argv):
                        pdir = Path(argv[i + 1]).parent
                        cur_pid = p["pid"]
                        for _ in range(8):
                            sysmon_outdirs[cur_pid] = pdir
                            parent = by_pid.get(cur_pid)
                            if parent is None:
                                break
                            cur_pid = parent["ppid"]
                        break

        runs: list[dict[str, Any]] = []
        claimed_shm: set[str] = set()
        claimed_roots: set[int] = set()

        # Pass 1: Orchestrator scripts (sim-ao3k-scexao.milk, run-ao3k-scexao.sh, run-scao-*)
        for p in sorted(procs, key=lambda x: x["start_epoch"]):
            cmd = p["cmd"]
            argv = p["argv"]
            kind = ""
            runner = ""
            if "sim-ao3k-scexao.milk" in cmd:
                kind = "ao3k_scexao"
                runner = "sim-ao3k-scexao.milk"
            elif "run-ao3k-scexao.sh" in cmd:
                kind = "ao3k_scexao"
                runner = "run-ao3k-scexao.sh"
            elif "run-scao-headless.sh" in cmd:
                kind = "scao_headless"
                runner = "run-scao-headless.sh"
            elif "run-scao-cacao-workflow.sh" in cmd:
                kind = "scao_cacao"
                runner = "run-scao-cacao-workflow.sh"
            else:
                continue

            # Deduplicate run-ao3k-scexao.sh parent vs sim-ao3k-scexao.milk child.
            anc = p["ppid"]
            is_dup = False
            for _ in range(5):
                if anc in claimed_roots:
                    is_dup = True
                    break
                ap = by_pid.get(anc)
                if ap is None:
                    break
                anc = ap["ppid"]
            if is_dup:
                continue

            # Prefer descendant processes for exact MILK_SHM_DIR (exported after shell exec).
            env = self._read_proc_env(p["pid"])
            shm_dir = env.get("MILK_SHM_DIR", "")
            if not shm_dir:
                frontier = {p["pid"]}
                for _ in range(3):
                    next_frontier: set[int] = set()
                    for ch in procs:
                        if ch["ppid"] in frontier:
                            next_frontier.add(ch["pid"])
                            ch_env = self._read_proc_env(ch["pid"])
                            if ch_env.get("MILK_SHM_DIR"):
                                shm_dir = ch_env["MILK_SHM_DIR"]
                                env = ch_env
                                break
                    if shm_dir or not next_frontier:
                        break
                    frontier = next_frontier
            if not shm_dir and kind == "ao3k_scexao":
                cand = f"/dev/shm/cacao_work_ao3k_{p['pid']}"
                if Path(cand).is_dir():
                    shm_dir = cand

            opts = parse_runner_cmdline(argv)
            outdir_path: Path | None = sysmon_outdirs.get(p["pid"])
            if outdir_path is None and opts.get("outdir"):
                raw_out = Path(str(opts["outdir"]))
                if raw_out.is_absolute():
                    outdir_path = raw_out
                else:
                    cwd = self._read_proc_cwd(p["pid"]) or self.repo_root
                    outdir_path = (cwd / raw_out).resolve()
            if outdir_path is None and kind == "ao3k_scexao":
                outdir_path = self.work_dir / "ao3k_scexao"

            slug = outdir_path.name if outdir_path is not None else kind
            claimed_roots.add(p["pid"])
            if shm_dir:
                claimed_shm.add(shm_dir)
            runs.append(
                {
                    "run_id": f"{slug}:{p['pid']}:{int(p['start_epoch'])}",
                    "pid": p["pid"],
                    "kind": kind,
                    "runner": runner,
                    "slug": slug,
                    "outdir": str(outdir_path) if outdir_path is not None else "",
                    "shm_dir": shm_dir,
                    "start_epoch": round(p["start_epoch"], 2),
                    "elapsed_s": round(max(0.0, now_epoch - p["start_epoch"]), 1),
                    "options": opts,
                    "study_parent": find_ancestor_study(p["pid"]),
                }
            )

        # Pass 2: Persistent live-bench.sh state file.
        user = os.environ.get("USER") or "guyon"
        live_state = Path(
            os.environ.get("CACAO_LIVE_STATE_FILE", f"/tmp/cacao_work_live_{user}.state")
        )
        if live_state.is_file():
            try:
                lb_shm = live_state.read_text(encoding="utf-8").strip()
            except OSError:
                lb_shm = ""
            if lb_shm and lb_shm not in claimed_shm and Path(lb_shm).is_dir():
                lb_alive = any(
                    self._read_proc_env(p["pid"]).get("MILK_SHM_DIR") == lb_shm
                    for p in procs
                    if "cacaosim" in p["cmd"] or "fpsexec" in p["cmd"]
                )
                if lb_alive:
                    lb_opts = self._parse_env_file(Path(lb_shm) / "live_bench.env")
                    st_epoch = live_state.stat().st_mtime
                    claimed_shm.add(lb_shm)
                    runs.append(
                        {
                            "run_id": f"live_bench:{Path(lb_shm).name}",
                            "pid": 0,
                            "kind": "live_bench",
                            "runner": "live-bench.sh",
                            "slug": lb_opts.get("CACAO_LOOPNAME", "scao_pyr"),
                            "outdir": "",
                            "shm_dir": lb_shm,
                            "start_epoch": round(st_epoch, 2),
                            "elapsed_s": round(max(0.0, now_epoch - st_epoch), 1),
                            "options": {
                                "bench_mode": lb_opts.get("BENCH_MODE", "fused"),
                                "rate_hz": _safe_float(lb_opts.get("BENCH_RATE")),
                                "seeing_arcsec": _safe_float(lb_opts.get("BENCH_SEEING")),
                                "workflow": lb_opts.get("WORKFLOW", "fpspipe"),
                            },
                            "study_parent": None,
                        }
                    )

        # Pass 3: Standalone cacaosim engines (e.g., cacaosim-bench or test_closed_loop).
        for p in procs:
            exe = Path(p["argv"][0]).name if p["argv"] else ""
            if exe not in (
                "milk-fpsexec-cacaosim-htsim",
                "milk-fpsexec-cacaosim-mkbeam",
            ):
                continue
            env = self._read_proc_env(p["pid"])
            shm_dir = env.get("MILK_SHM_DIR", "")
            if shm_dir and shm_dir in claimed_shm:
                continue
            if shm_dir and not Path(shm_dir).is_dir():
                continue
            label = Path(shm_dir).name if shm_dir else f"cacaosim_{p['pid']}"
            if shm_dir:
                claimed_shm.add(shm_dir)
            runs.append(
                {
                    "run_id": f"{label}:{p['pid']}",
                    "pid": p["pid"],
                    "kind": "cacaosim",
                    "runner": exe,
                    "slug": label,
                    "outdir": "",
                    "shm_dir": shm_dir,
                    "start_epoch": round(p["start_epoch"], 2),
                    "elapsed_s": round(max(0.0, now_epoch - p["start_epoch"]), 1),
                    "options": {
                        "bench_mode": "fused" if "htsim" in exe else "modular",
                    },
                    "study_parent": find_ancestor_study(p["pid"]),
                }
            )

        # Pass 4: Standalone study sweep scripts running between sub-runs (analysis/plotting).
        if not runs:
            for p in procs:
                m = re.search(r"scripts/studies/([A-Za-z0-9_./-]+)", p["cmd"])
                if not m:
                    continue
                study_rel = m.group(1)
                slug = Path(study_rel).stem
                runs.append(
                    {
                        "run_id": f"study:{slug}:{p['pid']}",
                        "pid": p["pid"],
                        "kind": "study_sweep",
                        "runner": f"scripts/studies/{study_rel}",
                        "slug": slug,
                        "outdir": "",
                        "shm_dir": "",
                        "start_epoch": round(p["start_epoch"], 2),
                        "elapsed_s": round(max(0.0, now_epoch - p["start_epoch"]), 1),
                        "options": {},
                        "study_parent": study_rel,
                    }
                )
                break

        return runs

    @staticmethod
    def _parse_env_file(path: Path) -> dict[str, str]:
        out: dict[str, str] = {}
        if not path.is_file():
            return out
        try:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r'^\s*(?:export\s+)?([A-Z0-9_]+)="?([^"]*)"?\s*$', line)
                if m:
                    out[m.group(1)] = m.group(2)
        except OSError:
            pass
        return out

    def _query_shm_telemetry(self, shm_dir: str, now_epoch: float) -> dict[str, Any]:
        """Query live SHM stream counters, FPS units, and optical/loop keywords."""
        result: dict[str, Any] = {
            "streams": [],
            "fps_units": [],
            "fps_running_count": 0,
            "fps_total_count": 0,
            "optical": {},
            "loops": {},
            "controllers": {},
            "progress": {},
        }
        if not shm_dir or not Path(shm_dir).is_dir() or self.milk_bin_dir is None:
            return result

        env = self._milk_env(shm_dir)

        # 1. Stream counters + computed real-time Hz rates.
        streams: list[dict[str, Any]] = []
        try:
            res = subprocess.run(
                [str(self.milk_bin_dir / "milk-stream-list")],
                env=env,
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode == 0:
                stream_map: dict[str, dict[str, Any]] = {}
                for raw_line in res.stdout.splitlines():
                    line = _strip_ansi(raw_line).strip()
                    m = re.match(
                        r"^(\S+)\s+([A-Z0-9_]+)\s+([0-9 x]+?)\s+(\d+)\s*$",
                        line,
                    )
                    if not m or m.group(1) == "Stream":
                        continue
                    sname = m.group(1)
                    dtype = m.group(2)
                    dims = re.sub(r"\s+", " ", m.group(3).strip())
                    cnt0 = int(m.group(4))
                    cache_key = f"{shm_dir}:{sname}"
                    hz: float | None = None
                    prev = self._prev_stream_counts.get(cache_key)
                    if prev is not None and now_epoch > prev[0] and cnt0 >= prev[1]:
                        dt = now_epoch - prev[0]
                        if dt >= 0.2:
                            hz = round((cnt0 - prev[1]) / dt, 1)
                    self._prev_stream_counts[cache_key] = (now_epoch, cnt0)
                    stream_map[sname] = {
                        "name": sname,
                        "type": dtype,
                        "size": dims,
                        "cnt0": cnt0,
                        "hz": hz,
                    }
                for key in KEY_STREAMS:
                    if key in stream_map:
                        streams.append(stream_map[key])
                result["stream_total_count"] = len(stream_map)
        except (OSError, subprocess.SubprocessError):
            pass
        result["streams"] = streams

        # 2. Active FPS units via milk-fps-list (fixed columns, ANSI-colored).
        fps_units: list[dict[str, Any]] = []
        running_cnt = 0
        try:
            res = subprocess.run(
                [str(self.milk_bin_dir / "milk-fps-list")],
                env=env,
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode == 0:
                for raw_line in res.stdout.splitlines():
                    clean = _strip_ansi(raw_line)
                    stripped = clean.strip()
                    if (
                        not stripped
                        or stripped.startswith(("FPS ", "---", "==="))
                        or "active FPS" in stripped
                        or stripped.startswith("No ")
                    ):
                        continue
                    cols = stripped.split()
                    if len(cols) < 4:
                        continue
                    fname = cols[0]
                    # Fixed-width columns: CONF [78:94], RUN [95:111]
                    conf_seg = clean[78:94].lower() if len(clean) >= 94 else ""
                    run_seg = clean[95:111].lower() if len(clean) >= 111 else ""
                    if "running" in run_seg or "starting" in run_seg:
                        run_state = "RUN"
                        running_cnt += 1
                    elif "running" in conf_seg or "starting" in conf_seg:
                        run_state = "CONF"
                    elif "failed" in run_seg or "failed" in conf_seg:
                        run_state = "FAIL"
                    elif any(t.lower() in ("running", "run") for t in cols[3:7]):
                        run_state = "RUN"
                        running_cnt += 1
                    else:
                        run_state = "IDLE"
                    fps_units.append(
                        {
                            "name": fname,
                            "state": run_state,
                            "summary": cols[1] if len(cols) > 1 else "",
                        }
                    )
        except (OSError, subprocess.SubprocessError):
            pass
        result["fps_units"] = fps_units[:24]
        result["fps_running_count"] = running_cnt
        result["fps_total_count"] = len(fps_units)

        # 3. Batched optical/loop/controller live telemetry via milk-script.
        kv: dict[str, str] = {}
        try:
            res = subprocess.run(
                [str(self.milk_bin_dir / "milk-script"), "-q", "-e"],
                input=_BATCH_SHM_SCRIPT,
                env=env,
                capture_output=True,
                text=True,
                timeout=2.2,
                check=False,
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    if "=" in line and not line.startswith("milk:"):
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip()
                        if k and v:
                            kv[k] = v
        except (OSError, subprocess.SubprocessError):
            pass

        nir_stg1 = _safe_float(kv.get("nir_stg1_sr")) or _safe_float(kv.get("mod_s1_sr"))
        nir_final = _safe_float(kv.get("nir_final_sr")) or _safe_float(kv.get("mod_s2_sr"))
        vis_final = (
            _safe_float(kv.get("vis_final_sr"))
            or _safe_float(kv.get("mod_vis_sr"))
            or _safe_float(kv.get("ht_sr_ave"))
            or _safe_float(kv.get("sci_sr_ave"))
        )
        coro_sr = _safe_float(kv.get("coro_sr")) or _safe_float(kv.get("mod_coro_sr"))
        sr_inst = _safe_float(kv.get("ht_sr_inst")) or _safe_float(kv.get("sci_sr_inst"))
        lowfs_frac = _safe_float(kv.get("lowfs_frac"))
        turb_gain = _safe_float(kv.get("ht_turb"))

        optical: dict[str, Any] = {}
        if nir_stg1 is not None:
            optical["nir_stg1_sr"] = round(nir_stg1, 4)
        if nir_final is not None:
            optical["nir_final_sr"] = round(nir_final, 4)
        if vis_final is not None:
            optical["vis_final_sr"] = round(vis_final, 4)
        if coro_sr is not None:
            optical["coro_sr"] = float(f"{coro_sr:.3e}")
        if sr_inst is not None:
            optical["strehl_inst"] = round(sr_inst, 4)
        if lowfs_frac is not None:
            optical["lowfs_light_pct"] = round(lowfs_frac * 100.0, 2)
        if turb_gain is not None:
            optical["turb_gain"] = round(turb_gain, 3)
        if _safe_float(kv.get("atm_seeing")) is not None:
            optical["seeing_arcsec"] = round(float(kv["atm_seeing"]), 3)
        if _safe_float(kv.get("atm_wrot")) is not None:
            optical["wind_rot_deg"] = round(float(kv["atm_wrot"]), 1)
        result["optical"] = optical

        loops: dict[str, Any] = {}
        for idx, label in ((1, "stage1"), (2, "stage2"), (3, "stage3")):
            lon = _parse_bool_flag(kv.get(f"l{idx}_on"))
            lg = _safe_float(kv.get(f"l{idx}_gain"))
            lm = _safe_float(kv.get(f"l{idx}_mult"))
            pfm = _safe_float(kv.get(f"pf{idx}_mix"))
            if lon is not None or lg is not None or lm is not None:
                entry: dict[str, Any] = {"loop_on": lon}
                if lg is not None:
                    entry["gain"] = round(lg, 4)
                if lm is not None:
                    entry["mult"] = round(lm, 4)
                if pfm is not None:
                    entry["pf_mix"] = round(pfm, 3)
                loops[label] = entry
        result["loops"] = loops

        controllers: dict[str, Any] = {}
        if kv.get("petal_en") is not None or kv.get("petal_j") is not None:
            controllers["petal"] = {
                "enabled": _parse_bool_flag(kv.get("petal_en")),
                "n_jumps": _safe_int(kv.get("petal_j")),
                "wraps": [
                    _safe_float(kv.get("petal_we")),
                    _safe_float(kv.get("petal_wn")),
                    _safe_float(kv.get("petal_ww")),
                    _safe_float(kv.get("petal_ws")),
                ],
            }
        if kv.get("vtt_en") is not None or kv.get("vtt_steps") is not None:
            controllers["vis_ttm"] = {
                "enabled": _parse_bool_flag(kv.get("vtt_en")),
                "n_steps": _safe_int(kv.get("vtt_steps")),
                "cmd_x_mas": _safe_float(kv.get("vtt_cx")),
                "cmd_y_mas": _safe_float(kv.get("vtt_cy")),
            }
        result["controllers"] = controllers

        wf_frames = _safe_int(kv.get("ht_wfs_fr"))
        wf_ticks = _safe_int(kv.get("ht_wfs_tk"))
        wf_en = _parse_bool_flag(kv.get("ht_wfs_en"))
        if wf_frames is not None or wf_ticks is not None:
            result["progress"] = {
                "wfstat_enable": wf_en,
                "wfstat_frames": wf_frames,
                "wfstat_ticks": wf_ticks,
            }

        return result

    def _collect_host_telemetry(self, *, min_gpu_poll_s: float = 0.0) -> dict[str, Any]:
        """Collect host CPU%, load average, RAM, and NVIDIA GPU telemetry."""
        cpu_pct: float | None = None
        try:
            first = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
            parts = [int(x) for x in first.split()[1:9]]
            idle = parts[3] + parts[4]
            total = sum(parts)
            if self._prev_cpu_totals is not None:
                d_total = total - self._prev_cpu_totals[0]
                d_idle = idle - self._prev_cpu_totals[1]
                if d_total > 0:
                    cpu_pct = round(100.0 * (1.0 - d_idle / d_total), 1)
            self._prev_cpu_totals = (total, idle)
        except (OSError, ValueError, IndexError):
            pass

        load_1m = load_5m = load_15m = None
        try:
            l1, l5, l15 = os.getloadavg()
            load_1m, load_5m, load_15m = round(l1, 2), round(l5, 2), round(l15, 2)
        except OSError:
            pass

        mem_total_gib = mem_used_gib = None
        try:
            mem_kv: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    toks = v.strip().split()
                    if toks and toks[0].isdigit():
                        mem_kv[k] = int(toks[0])
            tot_kb = mem_kv.get("MemTotal", 0)
            avail_kb = mem_kv.get("MemAvailable", mem_kv.get("MemFree", 0))
            if tot_kb > 0:
                mem_total_gib = round(tot_kb / 1048576.0, 1)
                mem_used_gib = round(max(0, tot_kb - avail_kb) / 1048576.0, 1)
        except OSError:
            pass

        gpu: dict[str, Any] | None = None
        gpu_detected_name = ""
        smi_err = ""
        now_mono = time.monotonic()
        use_gpu_cache = (
            min_gpu_poll_s > 0.0
            and self._gpu_cache_ts > 0.0
            and (now_mono - self._gpu_cache_ts) < min_gpu_poll_s
        )
        if use_gpu_cache:
            gpu, gpu_detected_name, smi_err = self._gpu_cache
        else:
            try:
                res = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,utilization.gpu,utilization.memory,"
                        "memory.used,memory.total,temperature.gpu,power.draw,"
                        "clocks.current.sm",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    cols = [
                        c.strip()
                        for c in res.stdout.strip().splitlines()[0].split(",")
                    ]
                    if len(cols) >= 8:
                        gpu = {
                            "name": cols[0],
                            "util_pct": _safe_float(cols[1]),
                            "mem_util_pct": _safe_float(cols[2]),
                            "mem_used_mib": _safe_float(cols[3]),
                            "mem_total_mib": _safe_float(cols[4]),
                            "temp_c": _safe_float(cols[5]),
                            "power_w": _safe_float(cols[6]),
                            "sm_clock_mhz": _safe_float(cols[7]),
                        }
                if gpu is None:
                    raw_err = (res.stderr or "").strip() or (res.stdout or "").strip()
                    if raw_err:
                        smi_err = raw_err.splitlines()[0].strip()[:160]
            except subprocess.TimeoutExpired:
                smi_err = "nvidia-smi timed out"
            except FileNotFoundError:
                smi_err = ""
            except (OSError, subprocess.SubprocessError) as exc:
                smi_err = str(exc).splitlines()[0].strip()[:160]

            if gpu is None:
                proc_gpus = _read_proc_nvidia_gpus()
                if proc_gpus:
                    names = [g["name"] for g in proc_gpus]
                    uniq = list(dict.fromkeys(names))
                    if len(uniq) == 1 and len(names) > 1:
                        gpu_detected_name = f"{len(names)}x {uniq[0]}"
                    else:
                        gpu_detected_name = ", ".join(uniq)
                    if any(g.get("firmware", "").upper() == "N/A" for g in proc_gpus):
                        if not smi_err:
                            smi_err = "GPU Firmware: N/A"
                        elif "firmware" not in smi_err.lower():
                            smi_err = f"{smi_err} (GPU Firmware: N/A)"

            self._gpu_cache = (gpu, gpu_detected_name, smi_err)
            self._gpu_cache_ts = time.monotonic()

        host_info: dict[str, Any] = {
            "hostname": self._hostname,
            "cpu_model": self._cpu_model,
            "cpu_sockets": self._cpu_sockets,
            "cpu_cores": self._cpu_cores,
            "cpu_count": self._cpu_count,
            "cpu_pct": cpu_pct,
            "load_avg": [load_1m, load_5m, load_15m],
            "mem_used_gib": mem_used_gib,
            "mem_total_gib": mem_total_gib,
            "gpu": gpu,
        }
        if gpu is None:
            if gpu_detected_name:
                host_info["gpu_detected_name"] = gpu_detected_name
            if smi_err and (gpu_detected_name or "nvml" in smi_err.lower()):
                host_info["gpu_error"] = smi_err
        return host_info

    def _scan_recent_runs(self, now_epoch: float) -> list[dict[str, Any]]:
        """Scan _work/ for recent completed simulation runs & match published site slugs."""
        if now_epoch - self._recent_cache_ts < 15.0 and self._recent_cache:
            return self._recent_cache

        published_slugs: set[str] = set()
        pub_dir = self.site_dir / "public"
        if pub_dir.is_dir():
            for mp in pub_dir.glob("*/report_meta.json"):
                published_slugs.add(mp.parent.name)

        entries: list[tuple[float, dict[str, Any]]] = []
        if self.work_dir.is_dir():
            for sub in self.work_dir.iterdir():
                if not sub.is_dir():
                    continue
                name = sub.name
                if name.startswith("_") or name in ("bin",) or name.endswith("_rm"):
                    continue
                metrics_path = None
                for cand in (
                    sub / "ao3k_scexao_metrics.json",
                    sub / "metrics.json",
                    sub / "ao_metrics.json",
                ):
                    if cand.is_file():
                        metrics_path = cand
                        break
                report_md = sub / "REPORT.md"
                study_meta_path = sub / "study_meta.json"
                if metrics_path is None and not report_md.is_file():
                    continue

                is_tech = False
                if study_meta_path.is_file():
                    try:
                        sm = json.loads(study_meta_path.read_text(encoding="utf-8"))
                        if isinstance(sm, dict) and sm.get("report_type") == "tech_report":
                            is_tech = True
                    except (OSError, json.JSONDecodeError):
                        pass
                if is_tech:
                    continue

                ref_file = report_md if report_md.is_file() else metrics_path
                assert ref_file is not None
                try:
                    mtime = ref_file.stat().st_mtime
                except OSError:
                    continue

                item: dict[str, Any] = {
                    "slug": name,
                    "updated_epoch": round(mtime, 1),
                    "updated_utc": _human_utc(mtime),
                    "published": name in published_slugs,
                    "report_href": f"../{name}/index.html" if name in published_slugs else "",
                }
                if metrics_path is not None:
                    try:
                        mdata = json.loads(metrics_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        mdata = {}
                    if isinstance(mdata, dict):
                        pm = mdata.get("psf_metrics")
                        if isinstance(pm, dict):
                            nir_f = (pm.get("nir") or {}).get("final") or {}
                            vis_f = (pm.get("vis") or {}).get("final") or {}
                            if isinstance(nir_f, dict) and "strehl_peak" in nir_f:
                                item["nir_sr_pct"] = round(float(nir_f["strehl_peak"]) * 100.0, 2)
                            if isinstance(vis_f, dict) and "strehl_peak" in vis_f:
                                item["vis_sr_pct"] = round(float(vis_f["strehl_peak"]) * 100.0, 2)
                        wm = mdata.get("wavefront_metrics")
                        if isinstance(wm, dict):
                            locs = wm.get("locations") or {}
                            fin = locs.get("final") if isinstance(locs, dict) else None
                            if isinstance(fin, dict) and "quad_total_rms_nm" in fin:
                                item["wfe_nm"] = round(float(fin["quad_total_rms_nm"]), 1)
                        sa = mdata.get("star_and_atmosphere")
                        if isinstance(sa, dict):
                            if "seeing_arcsec_500nm" in sa:
                                item["seeing_arcsec"] = round(float(sa["seeing_arcsec_500nm"]), 2)
                            if "physical_time_s" in sa:
                                item["phys_time_s"] = round(float(sa["physical_time_s"]), 1)
                        cm = mdata.get("coronagraph_metrics")
                        if isinstance(cm, dict):
                            c310 = _safe_float(cm.get("planet_contrast_3_10ld"))
                            if c310 is not None and c310 > 0:
                                item["coro_contrast"] = float(f"{c310:.2e}")

                # Prefer exact wall_duration_s from compute_perf_metrics.json.
                cperf = sub / "compute_perf_metrics.json"
                wall_s: float | None = None
                if cperf.is_file():
                    try:
                        cdata = json.loads(cperf.read_text(encoding="utf-8"))
                        if isinstance(cdata, dict) and isinstance(cdata.get("run"), dict):
                            wall_s = _safe_float(cdata["run"].get("wall_duration_s"))
                    except (OSError, json.JSONDecodeError):
                        pass
                if wall_s is None:
                    ptsv = sub / "compute_phases.tsv"
                    if ptsv.is_file():
                        try:
                            ts_vals = [
                                _safe_float(ln.split("\t")[0])
                                for ln in ptsv.read_text(encoding="utf-8").splitlines()
                                if "\t" in ln
                            ]
                            ts_clean = [t for t in ts_vals if t is not None]
                            if len(ts_clean) >= 2 and ts_clean[-1] >= ts_clean[0]:
                                wall_s = ts_clean[-1] - ts_clean[0]
                        except OSError:
                            pass
                if wall_s is not None:
                    item["wall_s"] = round(wall_s, 1)

                entries.append((mtime, item))

        entries.sort(key=lambda pair: pair[0], reverse=True)
        self._recent_cache = [it for _, it in entries[:10]]
        self._recent_cache_ts = now_epoch
        return self._recent_cache

    def _merge_wf_stats(
        self,
        outdir: str,
        start_epoch: float,
        optical: dict[str, Any],
    ) -> None:
        if not outdir:
            return
        wf_path = Path(outdir) / "wf_stats.json"
        if not wf_path.is_file():
            return
        try:
            if wf_path.stat().st_mtime < start_epoch:
                return
            wdata = json.loads(wf_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(wdata, dict):
            return
        locs = wdata.get("locations")
        if isinstance(locs, dict):
            for key, out_key in (("stg1", "stg1_wfe_nm"), ("final", "final_wfe_nm")):
                loc = locs.get(key)
                if isinstance(loc, dict) and "quad_total_rms_nm" in loc:
                    optical[out_key] = round(float(loc["quad_total_rms_nm"]), 1)

    def collect(self, *, active_interval_s: float = 2.0, idle_interval_s: float = 15.0) -> dict[str, Any]:
        """Collect a complete near-realtime snapshot dict ready for RTDB."""
        now_epoch = time.time()
        self._seq += 1
        procs = self._scan_processes()
        active_runs = self._discover_active_simulations(procs, now_epoch)
        gpu_poll_s = 0.0 if active_runs else max(0.0, idle_interval_s - 1.0)
        host = self._collect_host_telemetry(min_gpu_poll_s=gpu_poll_s)
        recent_runs = self._scan_recent_runs(now_epoch)

        primary: dict[str, Any] | None = None
        state = "idle"

        if active_runs:
            primary = active_runs[0]
            state = "live_bench" if primary["kind"] == "live_bench" else "running"

            # Attach live phase timeline from compute_phases.tsv when available.
            outdir = str(primary.get("outdir") or "")
            if outdir:
                timeline = build_phase_timeline(
                    Path(outdir) / "compute_phases.tsv",
                    now_epoch=now_epoch,
                    min_start_epoch=float(primary["start_epoch"]),
                )
            else:
                timeline = {
                    "phases": [],
                    "current": None,
                    "completed_count": 0,
                    "total_expected": 0,
                }
            primary["timeline"] = timeline

            # Attach live SHM / FPS / optical / loop telemetry.
            shm_dir = str(primary.get("shm_dir") or "")
            shm_data = self._query_shm_telemetry(shm_dir, now_epoch) if shm_dir else {
                "streams": [],
                "fps_units": [],
                "fps_running_count": 0,
                "fps_total_count": 0,
                "optical": {},
                "loops": {},
                "controllers": {},
                "progress": {},
            }
            self._merge_wf_stats(outdir, float(primary["start_epoch"]), shm_data["optical"])

            # Compute science integration progress & ETA if wfstat is active.
            prog = dict(shm_data.get("progress") or {})
            opts = primary.get("options") or {}
            phys_total = _safe_float(opts.get("phys_time_s"))
            if phys_total is not None:
                prog["phys_total_s"] = phys_total
            wf_fr = prog.get("wfstat_frames")
            wf_tk = prog.get("wfstat_ticks")
            if isinstance(wf_fr, int) and isinstance(wf_tk, int) and wf_tk > 0:
                frac = min(1.0, max(0.0, wf_fr / float(wf_tk)))
                prog["science_pct"] = round(frac * 100.0, 1)
                if phys_total is not None:
                    prog["phys_done_s"] = round(frac * phys_total, 2)
                cur_phase = timeline.get("current")
                if (
                    isinstance(cur_phase, dict)
                    and cur_phase.get("id") == "closed_loop_10s"
                    and frac > 0.02
                ):
                    el = float(cur_phase.get("duration_s") or 0.0)
                    if el > 1.0:
                        prog["science_eta_s"] = round(max(0.0, el * (1.0 - frac) / frac), 1)
            shm_data["progress"] = prog

            # Compute overall progress heuristic combining phase index & science progress.
            total_exp = int(timeline.get("total_expected") or 0)
            done_cnt = int(timeline.get("completed_count") or 0)
            if total_exp > 0:
                sub_frac = (
                    (float(prog["science_pct"]) / 100.0)
                    if isinstance(prog.get("science_pct"), (int, float))
                    and isinstance(timeline.get("current"), dict)
                    and timeline["current"].get("id") == "closed_loop_10s"
                    else 0.35
                )
                prog["overall_pct"] = round(
                    min(99.0, max(1.0, ((done_cnt + sub_frac) / float(total_exp)) * 100.0)),
                    1,
                )

            primary["optical"] = shm_data["optical"]
            primary["loops"] = shm_data["loops"]
            primary["controllers"] = shm_data["controllers"]
            primary["progress"] = prog
            primary["streams"] = shm_data["streams"]
            primary["fps_units"] = shm_data["fps_units"]
            primary["fps_running_count"] = shm_data["fps_running_count"]
            primary["fps_total_count"] = shm_data["fps_total_count"]
            primary["stream_total_count"] = shm_data.get("stream_total_count", len(shm_data["streams"]))

            run_key = str(primary["run_id"])
            if run_key != self._active_run_key:
                self._active_run_key = run_key
                self._history.clear()
        else:
            if self._active_run_key:
                self._active_run_key = ""

        # Append compact history sample for live charts.
        gpu = host.get("gpu") or {}
        opt = (primary.get("optical") or {}) if primary is not None else {}
        master_hz: float | None = None
        if primary is not None:
            for st in primary.get("streams") or []:
                if st.get("name") in ("outarraypha", "csim_wfs_vis", "csim_wfs") and st.get("hz"):
                    master_hz = float(st["hz"])
                    break
        sample: dict[str, Any] = {
            "t": round(now_epoch, 1),
            "cpu": host.get("cpu_pct"),
            "gpu": gpu.get("util_pct"),
            "w": gpu.get("power_w"),
        }
        if opt.get("nir_final_sr") is not None:
            sample["nir"] = round(float(opt["nir_final_sr"]) * 100.0, 2)
        if opt.get("nir_stg1_sr") is not None:
            sample["s1"] = round(float(opt["nir_stg1_sr"]) * 100.0, 2)
        if opt.get("vis_final_sr") is not None:
            sample["vis"] = round(float(opt["vis_final_sr"]) * 100.0, 2)
        if master_hz is not None:
            sample["hz"] = master_hz
        self._history.append(sample)

        # Build concise human-readable headline for navbar pill & Home banner.
        headline = self._format_headline(state, primary)

        other_runs = [
            {
                "run_id": r["run_id"],
                "slug": r["slug"],
                "kind": r["kind"],
                "runner": r["runner"],
                "elapsed_s": r["elapsed_s"],
            }
            for r in active_runs[1:]
        ]

        return {
            "schema_version": 1,
            "state": state,
            "headline": headline,
            "updated_epoch": round(now_epoch, 2),
            "updated_utc": _iso_utc(now_epoch),
            "updated_human": _human_utc(now_epoch),
            "heartbeat_seq": self._seq,
            "poll_interval_s": active_interval_s if active_runs else idle_interval_s,
            "publisher": {
                "hostname": self._hostname,
                "pid": os.getpid(),
                "uptime_s": round(max(0.0, now_epoch - self._started_epoch), 1),
            },
            "active": primary,
            "other_active": other_runs,
            "host": host,
            "history": list(self._history),
            "recent_runs": recent_runs,
        }

    @staticmethod
    def _format_headline(state: str, primary: dict[str, Any] | None) -> str:
        if primary is None or state == "idle":
            return "Idle — no active AO simulation"
        slug = str(primary.get("slug") or primary.get("kind") or "simulation")
        parts: list[str] = [slug]
        tl = primary.get("timeline") or {}
        cur = tl.get("current") if isinstance(tl, dict) else None
        if isinstance(cur, dict) and cur.get("id"):
            parts.append(str(cur["id"]))
        elif state == "live_bench":
            loops = primary.get("loops") or {}
            l1 = loops.get("stage1") if isinstance(loops, dict) else None
            if isinstance(l1, dict) and l1.get("loop_on") is not None:
                parts.append("Loop CLOSED" if l1["loop_on"] else "Loop OPEN")
        prog = primary.get("progress") or {}
        if prog.get("phys_done_s") is not None and prog.get("phys_total_s") is not None:
            parts.append(f"{prog['phys_done_s']:.1f}/{prog['phys_total_s']:.1f}s")
        opt = primary.get("optical") or {}
        if opt.get("nir_final_sr") is not None:
            parts.append(f"H SR {float(opt['nir_final_sr']) * 100.0:.1f}%")
        elif opt.get("vis_final_sr") is not None:
            parts.append(f"SR {float(opt['vis_final_sr']) * 100.0:.1f}%")
        return " · ".join(parts)
