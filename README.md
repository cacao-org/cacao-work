<!--
SPDX-FileCopyrightText: 2026 Olivier Guyon et al
SPDX-License-Identifier: LGPL-3.0-or-later
-->

# cacao-work

Open-source Adaptive Optics (AO) hardware-in-the-loop simulation, real-time control, and
benchmarking workspace wiring the complete MILK/CACAO ecosystem into one relocatable install
prefix (`$MILK_INSTALL_ROOT`, typically `$MILK_SRC_DIR/_install/milk-<version>`):

| Repository | Branch | Role in Simulation Stack |
| :--- | :---: | :--- |
| [cacao-work][r-cw] | `main` | 4-preset AO3k+SCExAO bench, live monitor, pytest & web builder |
| [cacaosim][r-cs] | `main` | GPU polychromatic sim, C+OpenMP plots/video, IP-S FPM, optics |
| [cacao][r-ca] | `feat/bash-engine` | `pyWFSfft`+`R_null`, `modalopt`, `dmpreshaper`, `fgate` |
| [milk][r-mk] | `feat/bash-engine` | FPS SHM (`MILK_NO_CLI`, `moka.aoalg`, seqlock, `ON_CLOCK`) |
| [ImageStreamIO][r-is] | `dev` | POSIX/CUDA SHM stream transport (`milk` submodule) |
| [milk-mltools][r-ml] | `main` | `mlt-cmodes`, `mlt-pfvalid`, `mlt-windlayers`, PSFR |
| [AtmosphericTurbulenceSimul][r-at] | `feat/bash-engine` | 5-λ Rytov & $C^1$ wind (`milkatmturb`) |
| [OpticsMaterials][r-om] | `feat/bash-engine` | 21 solids + Nanoscribe IP-S + air dispersion |
| [WFpropagate][r-wf] | `feat/bash-engine` | Fresnel & angular-spectrum (`milk_runnable.h`) |

[r-cw]: https://github.com/cacao-org/cacao-work
[r-cs]: https://github.com/cacao-org/cacaosim
[r-ca]: https://github.com/cacao-org/cacao
[r-mk]: https://github.com/milk-org/milk
[r-is]: https://github.com/milk-org/ImageStreamIO
[r-ml]: https://github.com/milk-org/milk-mltools
[r-at]: https://github.com/oguyon/AtmosphericTurbulenceSimul
[r-om]: https://github.com/milk-org/OpticsMaterials
[r-wf]: https://github.com/milk-org/WFpropagate

Published live simulation reports & reproduction guide: <https://scexao-og.web.app/>

Override any checkout or install path in the environment before sourcing `env.sh` when using a
custom directory layout.

Every test and automated run isolates shared memory and process registries under
`/dev/shm/cacao_*` via `MILK_SHM_DIR` and `MILK_PROC_DIR`, sets `MILK_ROOT` and `CACAOSIM_WORKDIR`,
and leaves `/milk/shm` untouched.

## End-to-End Clone & Build (Clean Workspace / AI Agent Ready)

```bash
mkdir -p ~/src && cd ~/src
git clone -b feat/bash-engine https://github.com/milk-org/milk.git milk
git -C milk submodule update --init src/engine/ImageStreamIO
git clone -b feat/bash-engine https://github.com/cacao-org/cacao.git cacao
git clone -b main https://github.com/milk-org/milk-mltools.git milk-mltools
git clone -b feat/bash-engine https://github.com/milk-org/OpticsMaterials.git OpticsMaterials
git clone -b feat/bash-engine https://github.com/milk-org/WFpropagate.git WFpropagate
git clone -b feat/bash-engine \
    https://github.com/oguyon/AtmosphericTurbulenceSimul.git AtmosphericTurbulenceSimul
git clone -b main https://github.com/cacao-org/cacaosim.git cacaosim
git clone -b main https://github.com/cacao-org/cacao-work.git cacao-work

cd ~/src/cacao-work
source env.sh
./scripts/build-all.sh                   # configure, build & install all checkouts
pytest -v                                # run full isolated integration test suite
```

## Optical & AO Control Architecture

Bench [`scao_pyr`](benches/scao_pyr/scao_pyr.bench) simulates an 8.0 m telescope at 400 Hz with
Gaussian-filtered Kolmogorov phase screens (`0.7"` seeing, `1024x1024` scrolling master screen), a
12x12 Shack/zonal-grid DM (`dm00disp`), a 64x64 4-sided Pyramid WFS (`csim_wfs`), and a 128x128
H-band (`1.65 um`) focal-plane Strehl camera (`csim_fpcam` / `csim_fplong`).

Bench orchestration uses the `fpspipe` / `cacaoloop` / `cacaosim.deploy` framework (`milk-script`,
`milk-fps-init/set/wait`, `milk-stream-link/wait/rm`, and `cacaosim-bench deploy/teardown`) without
any terminal multiplexer.

```mermaid
flowchart LR
    AT["milkatmturb<br/>csim_atmturb -> outarraypha"]
    SIM["cacaosim optical bench<br/>csim_htsim (fused) or modular"]
    AT --> SIM
    DM["dmcomb DMch2disp-00<br/>dm00disp00..11 -> dm00disp"] --> SIM
    SIM --> FPS["Science Camera<br/>csim_fpcam / csim_fplong<br/>.strehl_inst / .strehl_ave"]
    SIM --> WFS["Pyramid WFS<br/>csim_wfs -> aol1_wfsim"]
    WFS --> ACQ["acquireWFS acquWFS-1<br/>aol1_imWFS2"]
    ACQ --> W2M["MVMextract wfs2cmodeval-1<br/>aol1_modevalWFS"]
    W2M --> FILT["modalfilter mfilt-1<br/>aol1_modevalDM"]
    FILT --> M2D["MVMextract mvalC2dm-1<br/>aol1_dmC -> dm00disp03"]
    M2D --> DM
```

## Quickstart

```bash
source env.sh
./scripts/build-all.sh                   # build and install all local checkouts
pytest -v                                # run full isolated integration test suite
```

To verify installed binaries, shared libraries, and `commands.d` modules without recompiling:

```bash
./scripts/build-all.sh --check-only
```

## Workflows

### 1. Headless `fpspipe` + `.milk` Closed-Loop Validation (`run-scao-headless.sh`)

Runs the full sequence via `cacaosim-bench deploy` and
[`cacaoloop-scao-pyr.milk`](benches/scao_pyr/cacaoloop-scao-pyr.milk) (`deploy`, `calibrate`,
`close`, `zero`, `teardown --purge-dm`), using `milk-stream-wait` and `milk-fps-wait`:

```bash
source env.sh
./scripts/run-scao-headless.sh --mode fused --rate 400 --eval-frames 240 --save-rm _work/scao_pyr_rm
./scripts/run-scao-headless.sh --mode fused --rate 400 --eval-frames 240 --load-rm _work/scao_pyr_rm
./scripts/run-scao-headless.sh --mode modular --rate 400 --eval-frames 100
```

Passing `--save-rm <dir>` exports the calibrated Pyramid WFS response matrix (`zpokeC.fits`,
`zrespC.fits`, `HpokeC.fits`, `HrespC.fits`, standard CACAO `RMmodesDM.fits` / `RMmodesWFS.fits` /
`zrespM.fits` aliases, DM/WFS sensitivity maps and masks, `wfsref.fits`, `CMmodes*.fits`, and
`rm_meta.env`) so subsequent reruns with `--load-rm <dir>` skip Hadamard poking and recompute the
SVD control matrix directly.

You can also drive [`cacaoloop-scao-pyr.milk`](benches/scao_pyr/cacaoloop-scao-pyr.milk) directly
inside any initialized sandbox (use `-h1` or `-hm` for usage, including `save-rm` and `load-rm`):

```bash
./benches/scao_pyr/cacaoloop-scao-pyr.milk -hm
```

### 2. `fpspipe` Init + `cacao-aorun-*` Workflow (`run-scao-cacao-workflow.sh`)

Deploys the optical bench via `cacaosim-bench deploy`, initializes the AO workdir and FPS pipeline
with `cacaoloop-scao-pyr.milk deploy --init-only`, and runs native `cacao-aorun-000-dm`,
`025-acqWFS`, `026-takeref`, `020-mlat`, `cacao-mkDMpokemodes`, `030-acqlinResp`,
`031-RMHdecode`, `032-RMmkmask`, `039-compstrCM`, `050-wfs2cmval`, `060..063`, and `070-cmval2dm`:

```bash
source env.sh
./scripts/run-scao-cacao-workflow.sh --rate 400 --eval-frames 120
```

### 3. Persistent Interactive Live Bench (`live-bench.sh`)

Keeps the bench, turbulence, and optional calibrated AO loop alive using `cacaosim-bench deploy`
and `cacaoloop-scao-pyr.milk` for interactive inspection and tuning:

```bash
source env.sh
./scripts/live-bench.sh start --calibrate --close
eval "$(./scripts/live-bench.sh env)"
./scripts/live-bench.sh status
./scripts/live-bench.sh open
./scripts/live-bench.sh close 0.35
./scripts/live-bench.sh zero
./scripts/live-bench.sh turb 0.5
./scripts/live-bench.sh stop
```

### Interactive TUI Inspection

Once a live bench is running, connect directly to any milk/cacao/cacaosim TUI:

```bash
./scripts/live-bench.sh tui milk      # milk-CTRL (SHM streams)
./scripts/live-bench.sh tui fps       # milk-fpsCTRL (FPS units)
./scripts/live-bench.sh tui proc      # milk-procCTRL (process registry)
./scripts/live-bench.sh tui cacaosim  # cacaosim-CTRL (live optical bench DAG)
./scripts/live-bench.sh tui mstat     # cacao-modalstatsTUI 1 (modal telemetry)
```

Or connect manually in any shell with `eval "$(./scripts/live-bench.sh env)"`.

### 4. Cascaded Subaru AO3k + SCExAO + Lyot Coronagraph & LLOWFS (`run-ao3k-scexao.sh`)

Bench [`ao3k_scexao`](benches/ao3k_scexao/ao3k_scexao.bench) and controller
[`cacaoloop-ao3k-scexao.milk`](benches/ao3k_scexao/cacaoloop-ao3k-scexao.milk) model the Subaru
Nasmyth-IR (`7.95 m`, `cobs = 30.7%`, off-center `51.75 deg` V-spiders, `20%` optical throughput)
multi-stage AO and coronagraphic system (`8.0 kHz` / `125 us` sub-stepping) with 7-layer Maunakea
5-λ Rytov turbulence (`0.80"` seeing, `1000 nm` thermal petaling, `45 nm` bench vibrations):

- Fore-optics & chromatic train: AO188 ADC (Egner 2009 / Zemax S-LAH60 + S-BAH27), AO188 BS1
  (`ao188_bs_scexao`), `nirwfs_v2` pickoff, SCExAO `2kDM` protective window, main `0.94 um` VIS/IR
  dichroic, and 2-axis NIR/Vis PyWFS steering TTMs (`dm_nir_pyrwfs_tt`, `dm_vis_pyrwfs_tt`)
- Stage 1 (`ao3k`, `aol1`): 64x64 ALPAO plate-PDE DM (`dm01disp` -> `dmpreshaper-01` ->
  `dm01shaped`, D=60) + 160x160 J-band (1.22 um, 20% BW) PyWFS at 1.0 kHz with `Cal-FFT-GN`
  (`cacao-fpsexec-pywfsfft`, `R_null` regularization), Track-B `dm-fourier` outer basis with pinned
  island-piston petal modes, Block-EOF + `selflearn`, coordinated `modalopt`, decoupled inner
  `CMODES` vibration notch, and passive `petal-1` unwrap (`dm01disp06`)
- Stage 2 (`scexao`, `aol2`): 50x50 DM (`dm02disp`, D=46) + 120x120 Vis (0.75 um, 20% BW) PyWFS
  at 2.0 kHz with `Cal-FFT-GN` (`R_null`), Track-B `dm-fourier`, `modalopt`, `CMODES`, real-time
  pixel & modal ZPO (`zpo-2`, `zpo_m-2`), and slow Vis-TTM offload (`vis_tt-2`)
- Stage 3 (`llowfs`, `aol3`): H-band Nanoscribe IP-S cone-on-pedestal FPM (`170/200/240/290 um`,
  default `170 um` @ `f/28.33`) + 20 mm reflective Lyot stop (`2.222 D_pup`) feeding a 500 Hz 64x64
  defocused (`+200 nm` `Z4`) LLOWFS driving 14 Zernike modes (`Z2..Z15`) on `dm02disp04`
- Maintained 4-preset benchmark suite (plus `DEFAULT-MVM` linear and `STAGE1` single-stage
  baselines): `DEFAULT` (`m=8, 1x wind`), `DEFAULT-BRIGHT` (`m=6, 1x wind`), `DEFAULT-SLOW`
  (`m=8, 0.05x wind`), and `DEFAULT-BRIGHT-SLOW` (`m=6, 0.05x wind`)

```bash
source env.sh
./scripts/run-ao3k-scexao.sh --preset DEFAULT
./scripts/run-ao3k-scexao.sh --preset DEFAULT-BRIGHT
./scripts/run-ao3k-scexao.sh --preset DEFAULT-SLOW
./scripts/run-ao3k-scexao.sh --preset DEFAULT-BRIGHT-SLOW
./scripts/run-ao3k-scexao.sh --preset DEFAULT-MVM --calib-2wfs1dm --save-telemetry speckle
```

Outputs (integrated FITS PSFs, wavefront stats, metrics JSON, diagnostic plots, and `REPORT.md` /
`COMPUTE_REPORT.md`) are written under `_work/ao3k_scexao` (or `--outdir`). Passing
`--save-telemetry [standard|speckle|truth]` flushes paired `.fits`/`.txt` cubes into
`_work/ao3k_scexao/telemetry` (`speckle` also records 2.0 kHz Stage-1/Final science PSFs and renders
`wfs_psf_short_evolution.mp4`), and runs `milk-mlt-aotlm` (`mlt.aoopt` + `mlt.psfrecon`) to
generate `_work/ao3k_scexao/telemetry/analysis/TELEMETRY_REPORT.md`. Passing `--calib-2wfs1dm`
activates post-loop 2-WFS + inter-stage DM telemetry calibration (`milk-mlt-calib2wfs1dm` /
`mlt.sysid`) to solve `B = Mab A + Mdb D + b0` and virtual upstream `A = Mba B - Mda_virt D + a0`,
rendering `calib_2wfs1dm_summary_2x2.png` and its full section in `REPORT.md`.

#### Publishing Reports to Firebase Hosting

Build static HTML pages (Front Page with GitHub provenance & CLI/AI reproduction guide,
`REPORT.md`, `COMPUTE_REPORT.md`, diagnostic PNGs/MP4, and JSON/CSV telemetry) under
`_work/_web_site` and publish publicly under a Firebase-enabled GCP project:

```bash
./scripts/publish-ao-report.sh --build-only
./scripts/publish-ao-report.sh --project <gcp-project>
```

## Extending Benches & Tests

- Add new optical configurations under `benches/<bench_name>/` with a `<bench_name>.bench` plan and
  a `cacaoloop-<bench_name>.milk` (`milk-script`) controller using `fpspipe` and `cacaoloop`.
- Reuse `shm_sandbox` in `tests/conftest.py` for new pytest files under `tests/`. Keep all sandbox
  directories short to respect milk's 63-character `FPTYPE_FILENAME` limit, and keep all source
  and documentation lines within 100 characters.
