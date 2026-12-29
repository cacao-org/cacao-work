#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate publication-grade figures for the /cal-fft-gn/ documentation page.

Reads real closed-loop telemetry from the 4 current `R_null` DEFAULT presets
(`ao3k_scexao_2stage_fourier_rnull_mopt`, `default-bright`, `default-slow`,
`default-bright-slow`) plus the legacy Linear MVM baseline
(`ao3k_scexao_2stage_opt_ttm1hz`), calibrates both stages via the C11 unit
`cacao-pyrwfs-fftcal` (`cacao-fpsexec-pywfsfftcal`), and compiles & links the
live modular C11/AVX-512 `pywfs_fft_*.c` engine directly to produce three
figures in `scripts/report_site/static/img/cal-fft-gn/`:
  1. cal_fft_gn_optical_gain_vs_mvm.png  (2x2: Stg1/2 selfRM g_opt, 4-preset Vis SR, Coro contrast)
  2. cal_fft_gn_reconstruction_gallery.png (3x4: real DEFAULT Stg1/Stg2/3:1@3.0 Y, I_hat, wres, phi)
  3. cal_fft_gn_multigrid_and_halo.png   (1x3: coarse halo ablation, R_null AVX-512 speed, OG & halo)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.fft import fft2, ifft2

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "_work"
D_MVM = WORK_DIR / "ao3k_scexao_2stage_opt_ttm1hz"
D_DEF = WORK_DIR / "ao3k_scexao_2stage_fourier_rnull_mopt"
D_BRIGHT = WORK_DIR / "default-bright"
D_SLOW = WORK_DIR / "default-slow"
D_BSLOW = WORK_DIR / "default-bright-slow"
RM_DIR = WORK_DIR / "ao3k_scexao_rm"
OUT_DIR = REPO_ROOT / "scripts" / "report_site" / "static" / "img" / "cal-fft-gn"

PYWFS_FFT_SRC_DIR = REPO_ROOT.parent / "cacao" / "pyramidWFStools"
PYWFS_FFT_UNITS = (
    "pywfs_fft_pool_level.c",
    "pywfs_fft_prop.c",
    "pywfs_fft_solve_lap.c",
    "pywfs_fft_rnull.c",
    "pywfs_fft_ctx.c",
)

C_HELPER_SRC = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fitsio.h>
#include "pywfs_fft_core.h"

static float *load_f32(const char *p, long *nx, long *ny) {
    fitsfile *fptr = NULL; int status = 0; long naxes[3] = {1,1,1}; int naxis = 0;
    if (fits_open_file(&fptr, p, READONLY, &status)) return NULL;
    fits_get_img_dim(fptr, &naxis, &status);
    fits_get_img_size(fptr, 3, naxes, &status);
    size_t n = (size_t)naxes[0]*(size_t)naxes[1]*(size_t)(naxis>=3?naxes[2]:1);
    float *buf = calloc(n, sizeof(float));
    fits_read_img(fptr, TFLOAT, 1, (long)n, NULL, buf, NULL, &status);
    fits_close_file(fptr, &status);
    if (nx) *nx = naxes[0];
    if (ny) *ny = naxes[1];
    return buf;
}
static uint8_t *load_u8(const char *p) {
    fitsfile *fptr = NULL; int status = 0; long naxes[2] = {1,1};
    if (fits_open_file(&fptr, p, READONLY, &status)) return NULL;
    fits_get_img_size(fptr, 2, naxes, &status);
    size_t n = (size_t)naxes[0]*(size_t)naxes[1];
    uint8_t *buf = calloc(n, 1);
    fits_read_img(fptr, TBYTE, 1, (long)n, NULL, buf, NULL, &status);
    fits_close_file(fptr, &status);
    return buf;
}
static int save_f32(const char *p, const float *buf, long nx, long ny) {
    fitsfile *fptr = NULL; int status = 0;
    remove(p);
    long naxes[2] = {nx, ny};
    fits_create_file(&fptr, p, &status);
    fits_create_img(fptr, FLOAT_IMG, 2, naxes, &status);
    fits_write_img(fptr, TFLOAT, 1, nx * ny, (void *)buf, &status);
    fits_close_file(fptr, &status);
    return status;
}
static void unpack_ihat(const pywfs_fft_level_t *lv, float *out2d) {
    int N = lv->N;
    for (int s = 0; s < lv->n_strips; s++)
        for (int y = 0; y < N; y++)
            for (int l = 0; l < 16; l++) {
                int x = s * 16 + l;
                if (x < N) out2d[y * N + x] = lv->I_hat[(s * N + y) * 16 + l];
            }
}
static void unpack_phi(const pywfs_fft_level_t *lv, float *out2d) {
    int nwf = lv->n_wf;
    memset(out2d, 0, (size_t)nwf * nwf * sizeof(float));
    for (int i = 0; i < lv->n_pup; i++) out2d[lv->pup_yx[i]] = lv->phi[i];
}
static int find_south_island(const pywfs_fft_level_t *lv) {
    double sum_y[16] = {0};
    int cnt[16] = {0};
    int nwf = lv->n_wf;
    for (int i = 0; i < lv->n_pup; i++) {
        int q = (int)lv->wf_quad[lv->pup_yx[i]];
        if (q > 0 && q < 16) {
            sum_y[q] += (double)(lv->pup_yx[i] / nwf);
            cnt[q]++;
        }
    }
    int best_q = 1;
    double best_my = 1e30;
    for (int q = 1; q < 16; q++) {
        if (cnt[q] > 0) {
            double my = sum_y[q] / (double)cnt[q];
            if (my < best_my) { best_my = my; best_q = q; }
        }
    }
    return best_q;
}

static int load_ctx(pywfs_fft_ctx_t *ctx, const char *cal, int nth) {
    char p[512]; long nx=0, ny=0;
    memset(ctx, 0, sizeof(*ctx));
    snprintf(p, sizeof(p), "%s/pup_amp_f.fits", cal); float *pf = load_f32(p, &nx, &ny);
    snprintf(p, sizeof(p), "%s/pup_mask_f.fits", cal); uint8_t *mf = load_u8(p);
    snprintf(p, sizeof(p), "%s/mfoc_re_f.fits", cal); float *hre = load_f32(p, &nx, &ny);
    snprintf(p, sizeof(p), "%s/mfoc_im_f.fits", cal); float *him = load_f32(p, NULL, NULL);
    snprintf(p, sizeof(p), "%s/pg_f.fits", cal); float *pgf = load_f32(p, NULL, NULL);
    snprintf(p, sizeof(p), "%s/i_inc_f.fits", cal); float *iif = load_f32(p, NULL, NULL);
    if (!pf || !mf || !hre || !him || !pgf || !iif) return -1;
    if (pywfs_level_init(&ctx->fine, (int)nx, pf, mf, hre, him, pgf, iif) != 0) return -1;
    free(pf); free(mf); free(hre); free(him); free(pgf); free(iif);

    snprintf(p, sizeof(p), "%s/pup_amp_c.fits", cal); float *pc = load_f32(p, NULL, NULL);
    snprintf(p, sizeof(p), "%s/pup_mask_c.fits", cal); uint8_t *mc = load_u8(p);
    snprintf(p, sizeof(p), "%s/mfoc_re_c.fits", cal); float *hrec = load_f32(p, &nx, &ny);
    snprintf(p, sizeof(p), "%s/mfoc_im_c.fits", cal); float *himc = load_f32(p, NULL, NULL);
    snprintf(p, sizeof(p), "%s/pg_c.fits", cal); float *pgc = load_f32(p, NULL, NULL);
    snprintf(p, sizeof(p), "%s/i_inc_c.fits", cal); float *iic = load_f32(p, NULL, NULL);
    if (!pc || !mc || !hrec || !himc || !pgc || !iic) return -1;
    if (pywfs_level_init(&ctx->coarse, (int)nx, pc, mc, hrec, himc, pgc, iic) != 0) return -1;
    free(pc); free(mc); free(hrec); free(himc); free(pgc); free(iic);
    ctx->has_coarse = 1;
    pywfs_ctx_init_prolong_table(ctx);

    long p2m_c=0, p2m_r=0;
    snprintf(p, sizeof(p), "%s/p2m.fits", cal); float *p2m_raw = load_f32(p, &p2m_c, &p2m_r);
    snprintf(p, sizeof(p), "%s/m2p.fits", cal); float *m2p_raw = load_f32(p, NULL, NULL);
    if (!p2m_raw || !m2p_raw) return -1;
    int nm = (int)p2m_r, np = ctx->fine.n_pup, npp = ctx->fine.n_pup_pad;
    ctx->n_mode = nm; ctx->n_mode_hot = (nm < 512) ? nm : 512;
    ctx->p2m = pywfs_aligned_calloc((size_t)nm * npp, sizeof(float));
    ctx->m2p = pywfs_aligned_calloc((size_t)ctx->n_mode_hot * npp, sizeof(float));
    for (int r=0; r<nm; r++) memcpy(ctx->p2m + (size_t)r*npp, p2m_raw + (size_t)r*np, np*sizeof(float));
    for (int r=0; r<ctx->n_mode_hot; r++) memcpy(ctx->m2p + (size_t)r*npp, m2p_raw + (size_t)r*np, np*sizeof(float));
    free(p2m_raw); free(m2p_raw);
    pywfs_ctx_init_lowprec(ctx);

    /* Load optional null-space regularizer R_null bundle (reg_mode=1) */
    long bn_c=0, bn_r=0;
    snprintf(p, sizeof(p), "%s/b_null.fits", cal); float *b_raw = load_f32(p, &bn_c, &bn_r);
    snprintf(p, sizeof(p), "%s/q_dm.fits", cal); float *q_raw = load_f32(p, NULL, NULL);
    snprintf(p, sizeof(p), "%s/rnull_diag.fits", cal); float *rd_raw = load_f32(p, NULL, NULL);
    snprintf(p, sizeof(p), "%s/mode_fish_q.fits", cal); float *mfq = load_f32(p, NULL, NULL);
    snprintf(p, sizeof(p), "%s/mode_nvar_q.fits", cal); float *mnq = load_f32(p, NULL, NULL);
    snprintf(p, sizeof(p), "%s/mode_nvar_m.fits", cal); float *mnm = load_f32(p, NULL, NULL);
    if (b_raw && rd_raw && (int)bn_c == np && bn_r > 0) {
        pywfs_ctx_init_rnull(ctx, b_raw, (int)bn_r, q_raw, rd_raw, mfq, mnq, mnm, nth);
    }
    free(b_raw); free(q_raw); free(rd_raw); free(mfq); free(mnq); free(mnm);

    ctx->phi_prev = pywfs_aligned_calloc(npp, sizeof(float));
    ctx->chi_prev = pywfs_aligned_calloc(npp, sizeof(float));
    ctx->dm_ring = pywfs_aligned_calloc(PYWFS_FFT_RING_LEN*nm, sizeof(float));
    ctx->pf_ring = pywfs_aligned_calloc(PYWFS_FFT_RING_LEN*nm, sizeof(float));
    ctx->dm_del_prev = pywfs_aligned_calloc(nm, sizeof(float));
    ctx->pf_del_prev = pywfs_aligned_calloc(nm, sizeof(float));
    ctx->dm_del_cur = pywfs_aligned_calloc(nm, sizeof(float));
    ctx->pf_del_cur = pywfs_aligned_calloc(nm, sizeof(float));
    ctx->delta_c = pywfs_aligned_calloc(nm, sizeof(float));
    pywfs_pool_init(&ctx->pool, nth, (nth > 1) ? 32 : -2);
    return 0;
}

static pywfs_solve_cfg_t make_default_cfg(int hs, int reg_mode) {
    pywfs_solve_cfg_t cfg = {0};
    cfg.hotstart_mode = hs;
    cfg.reg_mode = reg_mode;
    cfg.use_alpha = 1;
    cfg.flux_conserve = 1;
    cfg.gemv_prec = 1;
    cfg.alpha_ema_rate = 0.04f;
    cfg.n_gn_c = (reg_mode == 1) ? 2 : 4;
    cfg.n_cg_c = 3;
    cfg.n_gn_f_cold = 2;
    cfg.n_cg_f_cold = 3;
    cfg.n_gn_rti = 2;
    cfg.n_cg_rti = 3;
    cfg.lam_lap = 2.20f;
    cfg.lam_null = 0.55f;
    cfg.lam_l2 = (reg_mode == 1) ? 0.002f : 0.015f;
    cfg.ws_jacobi = 2;
    cfg.ron_e = 0.5f;
    cfg.gamma = 0.96f;
    cfg.chi2_cold_thr = 2.0f;
    return cfg;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    const char *mode = argv[1];
    if (strcmp(mode, "solve_seq") == 0) {
        /* solve_seq <caldir> <wfs_cube> <f_start> <f_target> <dark> <out_prefix> */
        const char *cal = argv[2], *cube_p = argv[3], *out_pre = argv[7];
        int f0 = atoi(argv[4]), ft = atoi(argv[5]);
        float dark = (float)atof(argv[6]);
        pywfs_fft_ctx_t ctx;
        if (load_ctx(&ctx, cal, 6) != 0) return 1;
        long nx=0, ny=0;
        float *cube = load_f32(cube_p, &nx, &ny);
        size_t npix = (size_t)nx * ny;
        float *Y = calloc(npix, sizeof(float));
        float *out = calloc(ctx.n_mode, sizeof(float));
        pywfs_solve_cfg_t cfg = make_default_cfg(0, ctx.rnull.active ? 1 : 0);
        pywfs_solve_stats_t st;
        for (int fr = f0; fr <= ft; fr++) {
            for (size_t i=0; i<npix; i++) {
                float v = cube[(size_t)fr*npix + i] - dark;
                Y[i] = v > 0.0f ? v : 0.0f;
            }
            pywfs_fft_solve_frame(&ctx, Y, NULL, NULL, NULL, &cfg, out, &st);
        }
        float *ihat = calloc(npix, sizeof(float));
        float *phi2d = calloc((size_t)ctx.fine.n_wf * ctx.fine.n_wf, sizeof(float));
        unpack_ihat(&ctx.fine, ihat);
        unpack_phi(&ctx.fine, phi2d);
        char fn[512];
        snprintf(fn, sizeof(fn), "%s_Y.fits", out_pre); save_f32(fn, Y, nx, ny);
        snprintf(fn, sizeof(fn), "%s_Ihat.fits", out_pre); save_f32(fn, ihat, nx, ny);
        snprintf(fn, sizeof(fn), "%s_phi.fits", out_pre); save_f32(fn, phi2d, ctx.fine.n_wf, ctx.fine.n_wf);
        printf("{\"chi2\": %.4f, \"coh_sr\": %.4f, \"rms_rad\": %.4f, \"flux\": %.1f, \"recgain\": %.4f}\n",
               st.chi2_final, st.coh_sr, st.rms_rad, st.flux_ph, st.recgain_med);
        return 0;
    } else if (strcmp(mode, "trace_halo") == 0) {
        /* trace_halo <caldir> <wfs_cube> <frame> <alpha_init> */
        const char *cal = argv[2], *cube_p = argv[3];
        int fr = atoi(argv[4]);
        float alpha_val = (float)atof(argv[5]);
        pywfs_fft_ctx_t ctx;
        if (load_ctx(&ctx, cal, 4) != 0) return 1;
        long nx=0, ny=0;
        float *cube = load_f32(cube_p, &nx, &ny);
        size_t npix = (size_t)nx * ny;
        float *Y = calloc(npix, sizeof(float));
        for (size_t i=0; i<npix; i++) {
            float v = cube[(size_t)fr*npix + i] - 100.0f;
            Y[i] = v > 0.0f ? v : 0.0f;
        }
        float flux_f, flux_c, chi2;
        pywfs_level_pack_y(&ctx.fine, Y, &flux_f);
        pywfs_level_pack_y_bin2_mt(&ctx.pool, 1, &ctx.coarse, Y, ctx.fine.N, &flux_c);
        memset(ctx.coarse.phi, 0, ctx.coarse.n_pup_pad * sizeof(float));
        int use_a = (alpha_val > 0.0f) ? 1 : 0;
        /* Step 0: flat */
        pywfs_level_build_ep(&ctx.coarse);
        pywfs_level_run_prop(&ctx.pool, 1, &ctx.coarse, 0, flux_c, alpha_val, 1.0f, 0.25f, NULL, NULL);
        float c2_0 = pywfs_level_compute_chi2(&ctx.coarse, 1.0f, 0.25f);
        printf("0 coarse %.4f %.4f\n", c2_0, 0.0f);
        int qs_c = find_south_island(&ctx.coarse);
        int qs_f = find_south_island(&ctx.fine);
        /* Coarse GN steps 1..3 (smooth coarse preconditioner lam_c = 8.0 under R_null) */
        for (int it = 1; it <= 3; it++) {
            float ac = alpha_val;
            pywfs_level_solve(&ctx.pool, 1, &ctx.coarse, flux_c, 1.0f, 8.0f, 0.002f, 1, 3, 0, use_a, 0, &ac, &chi2);
            double s=0; int sc=0;
            for (int i=0; i<ctx.coarse.n_pup; i++)
                if (ctx.coarse.wf_quad[ctx.coarse.pup_yx[i]] == qs_c) { s += ctx.coarse.phi[i]; sc++; }
            printf("%d coarse %.4f %.4f\n", it, chi2, sc ? (float)(s/sc) : 0.0f);
        }
        /* Prolong via precomputed 4-tap island-isolated stencil -> Fine GN steps 4..6 under R_null */
        for (int i = 0; i < ctx.fine.n_pup; i++) {
            int b = i * 4;
            ctx.fine.phi[i] = ctx.prol_w[b + 0] * ctx.coarse.phi[ctx.prol_i[b + 0]]
                            + ctx.prol_w[b + 1] * ctx.coarse.phi[ctx.prol_i[b + 1]]
                            + ctx.prol_w[b + 2] * ctx.coarse.phi[ctx.prol_i[b + 2]]
                            + ctx.prol_w[b + 3] * ctx.coarse.phi[ctx.prol_i[b + 3]];
        }
        float af = 0.25f;
        for (int it = 1; it <= 3; it++) {
            if (ctx.rnull.active) {
                pywfs_rnull_solve_ex(&ctx.pool, 4, 4, 1, &ctx.fine, &ctx.rnull, flux_f, 0.5f,
                                     0.55f, 0.002f, NULL, 1, 3, 0, 1, 0, &af, &chi2, 0, 0, 30.0f, 8.0f);
            } else {
                pywfs_level_solve(&ctx.pool, 4, &ctx.fine, flux_f, 0.5f, 2.20f, 0.002f, 1, 3, 0, 1, 0, &af, &chi2);
            }
            double s=0; int sc=0;
            for (int i=0; i<ctx.fine.n_pup; i++)
                if (ctx.fine.wf_quad[ctx.fine.pup_yx[i]] == qs_f) { s += ctx.fine.phi[i]; sc++; }
            printf("%d fine %.4f %.4f\n", 3 + it, chi2, sc ? (float)(s/sc) : 0.0f);
        }
        return 0;
    } else if (strcmp(mode, "bench") == 0) {
        /* bench <caldir> <wfs_cube> <nth> <hotstart> */
        const char *cal = argv[2], *cube_p = argv[3];
        int nth = atoi(argv[4]), hs = atoi(argv[5]);
        pywfs_fft_ctx_t ctx;
        if (load_ctx(&ctx, cal, nth) != 0) return 1;
        long nx=0, ny=0;
        float *cube = load_f32(cube_p, &nx, &ny);
        size_t npix = (size_t)nx * ny;
        float *Y = calloc(npix, sizeof(float));
        float *out = calloc(ctx.n_mode, sizeof(float));
        pywfs_solve_cfg_t cfg = make_default_cfg(hs, ctx.rnull.active ? 1 : 0);
        cfg.n_gn_rti = 1; cfg.n_cg_rti = 3; cfg.chi2_cold_thr = 100.0f;
        pywfs_solve_stats_t st;
        for (int k = 0; k < 10; k++) {
            for (size_t i=0; i<npix; i++) { float v = cube[(size_t)(100+k)*npix + i] - 100.0f; Y[i] = v>0?v:0; }
            pywfs_fft_solve_frame(&ctx, Y, NULL, NULL, NULL, &cfg, out, &st);
        }
        int nrep = 50;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int k = 0; k < nrep; k++) {
            for (size_t i=0; i<npix; i++) { float v = cube[(size_t)(200+(k%20))*npix + i] - 100.0f; Y[i] = v>0?v:0; }
            pywfs_fft_solve_frame(&ctx, Y, NULL, NULL, NULL, &cfg, out, &st);
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) * 1e-3) / nrep;
        printf("%.1f\n", us);
        return 0;
    } else if (strcmp(mode, "solve_file") == 0) {
        /* solve_file <caldir> <Y_fits> <out_phi> <out_mval> */
        const char *cal = argv[2], *yf = argv[3], *out_phi = argv[4], *out_m = argv[5];
        pywfs_fft_ctx_t ctx;
        if (load_ctx(&ctx, cal, 6) != 0) return 1;
        long nx=0, ny=0;
        float *Y = load_f32(yf, &nx, &ny);
        float *out = calloc(ctx.n_mode, sizeof(float));
        pywfs_solve_cfg_t cfg = make_default_cfg(0, ctx.rnull.active ? 1 : 0);
        cfg.alpha_ema_rate = 1.0f;
        pywfs_solve_stats_t st;
        pywfs_fft_solve_frame(&ctx, Y, NULL, NULL, NULL, &cfg, out, &st);
        float *phi2d = calloc((size_t)ctx.fine.n_wf * ctx.fine.n_wf, sizeof(float));
        unpack_phi(&ctx.fine, phi2d);
        save_f32(out_phi, phi2d, ctx.fine.n_wf, ctx.fine.n_wf);
        save_f32(out_m, out, ctx.n_mode, 1);
        printf("{\"chi2\": %.4f, \"coh_sr\": %.4f, \"rms_rad\": %.4f, \"recgain\": %.4f}\n",
               st.chi2_final, st.coh_sr, st.rms_rad, st.recgain_med);
        return 0;
    }
    return 1;
}
"""


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fcfdff",
            "savefig.facecolor": "#ffffff",
        }
    )


def _smooth(x: np.ndarray, w: int = 7) -> np.ndarray:
    k = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def _peak_z_diag(cube: np.ndarray) -> np.ndarray:
    z_best = int(np.argmax([np.median(np.abs(np.diag(cube[z, 2:128, 2:128]))) for z in range(cube.shape[0])]))
    return np.diag(cube[z_best, :128, :128])


def build_fig1_optical_gain_and_science(out_path: Path) -> None:
    """2x2 head-to-head DEFAULT-MVM vs. current R_null DEFAULT / BRIGHT / SLOW / BRIGHT-SLOW."""
    m_mvm = json.loads((D_MVM / "ao3k_scexao_metrics.json").read_text())
    m_def = json.loads((D_DEF / "ao3k_scexao_metrics.json").read_text())
    m_bri = json.loads((D_BRIGHT / "ao3k_scexao_metrics.json").read_text())
    m_slo = json.loads((D_SLOW / "ao3k_scexao_metrics.json").read_text())
    m_bsl = json.loads((D_BSLOW / "ao3k_scexao_metrics.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), dpi=160)
    fig.subplots_adjust(hspace=0.35, wspace=0.24, top=0.90, bottom=0.08, left=0.068, right=0.97)
    fig.suptitle(
        "Cal-FFT-GN (R_null DEFAULT Presets) vs. Legacy Linear MVM — Closed-Loop Subaru AO3k + SCExAO (30 s, 0.80\" Seeing)",
        fontsize=12.6,
        fontweight="bold",
        y=0.965,
    )

    c_mvm = "#d97706"   # amber
    c_def = "#0f766e"   # deep teal
    c_bri = "#2563eb"   # cobalt blue
    c_slo = "#7c3aed"   # violet
    c_bsl = "#059669"   # emerald
    c_dl = "#475569"    # slate

    # Panels A & B: Stage-1 & Stage-2 On-Sky Optical Gain Ratio g_opt(m) = OnSky/Cal
    for idx, (stg, title) in enumerate(
        [
            (1, "A. Stage 1 (AO3k 1.22 µm, 1 kHz) On-Sky Optical Gain g_opt(m)"),
            (2, "B. Stage 2 (SCExAO 0.75 µm, 2 kHz) On-Sky Optical Gain g_opt(m)"),
        ]
    ):
        ax = axes[0, idx]
        d_mvm_c = _peak_z_diag(fits.getdata(D_MVM / f"selfRM_calib_stg{stg}.fits"))
        d_mvm_o = _peak_z_diag(fits.getdata(D_MVM / f"selfRM_onsky_stg{stg}.fits"))
        d_def_c = _peak_z_diag(fits.getdata(D_DEF / f"selfRM_calib_stg{stg}.fits"))
        d_def_o = _peak_z_diag(fits.getdata(D_DEF / f"selfRM_onsky_stg{stg}.fits"))
        d_bri_c = _peak_z_diag(fits.getdata(D_BRIGHT / f"selfRM_calib_stg{stg}.fits"))
        d_bri_o = _peak_z_diag(fits.getdata(D_BRIGHT / f"selfRM_onsky_stg{stg}.fits"))

        g_mvm = d_mvm_o / np.maximum(d_mvm_c, 1e-6)
        g_def = d_def_o / np.maximum(d_def_c, 1e-6)
        g_bri = d_bri_o / np.maximum(d_bri_c, 1e-6)
        modes = np.arange(128)
        g_mvm_c = np.clip(g_mvm[2:], 0.2, 1.35)
        g_def_c = np.clip(g_def[2:], 0.2, 1.35)
        g_bri_c = np.clip(g_bri[2:], 0.2, 1.35)

        ax.axhline(1.0, color="#64748b", ls=":", lw=1.3, label="Ideal unity (g_opt = 1.00)")
        ax.scatter(modes[2:], g_mvm_c, s=10, alpha=0.22, color=c_mvm, edgecolors="none")
        ax.scatter(modes[2:], g_def_c, s=10, alpha=0.22, color=c_def, edgecolors="none")
        ax.scatter(modes[2:], g_bri_c, s=10, alpha=0.20, color=c_bri, edgecolors="none")
        ax.plot(
            modes[2:],
            _smooth(g_mvm_c, 9),
            color=c_mvm,
            lw=2.2,
            label=f"DEFAULT-MVM (m=8: med={np.median(g_mvm[2:]):.2f}, lo={np.median(g_mvm[2:20]):.2f})",
        )
        ax.plot(
            modes[2:],
            _smooth(g_def_c, 9),
            color=c_def,
            lw=2.4,
            label=f"DEFAULT R_null (m=8: med={np.median(g_def[2:]):.2f}, lo={np.median(g_def[2:20]):.2f})",
        )
        ax.plot(
            modes[2:],
            _smooth(g_bri_c, 9),
            color=c_bri,
            lw=2.1,
            ls="--",
            label=f"DEFAULT-BRIGHT R_null (m=6: med={np.median(g_bri[2:]):.2f}, lo={np.median(g_bri[2:20]):.2f})",
        )
        ax.fill_between(modes[2:], _smooth(g_mvm_c, 9), _smooth(g_def_c, 9), color=c_def, alpha=0.09)
        ax.set_title(title)
        ax.set_xlabel("Controlled Modal Index m (dm-fourier / KL)")
        ax.set_ylabel("Optical Gain Ratio (selfRM On-Sky / Calib)")
        ax.set_xlim(0, 128)
        ax.set_ylim(0.32, 1.28)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.94)

    # Panel C: Visible I-Band (0.75 um) & NIR H-Band (1.65 um) Strehl across MVM + 4 Maintained Presets
    ax_c = axes[1, 0]
    presets = [
        ("DEFAULT-MVM\n(m=8, 1x)", m_mvm, c_mvm),
        ("DEFAULT\n(m=8, 1x)", m_def, c_def),
        ("DEFAULT-SLOW\n(m=8, 0.05x)", m_slo, c_slo),
        ("DEFAULT-BRIGHT\n(m=6, 1x)", m_bri, c_bri),
        ("DEFAULT-\nBRIGHT-SLOW", m_bsl, c_bsl),
    ]
    x = np.arange(len(presets))
    vis_vals = [float(m["psf_metrics"]["vis"]["final"]["strehl_peak"]) * 100.0 for _, m, _ in presets]
    nir_vals = [float(m["psf_metrics"]["nir"]["final"]["strehl_peak"]) * 100.0 for _, m, _ in presets]
    w = 0.36
    for i, (_, _, col) in enumerate(presets):
        ax_c.bar(x[i] - w / 2, vis_vals[i], width=w, color=col, alpha=0.92, edgecolor="#0f172a", lw=0.6)
        ax_c.bar(x[i] + w / 2, nir_vals[i], width=w, color=col, alpha=0.38, edgecolor=col, lw=1.1, hatch="//")
        ax_c.text(x[i] - w / 2, vis_vals[i] + 1.0, f"{vis_vals[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a")
        ax_c.text(x[i] + w / 2, nir_vals[i] + 1.0, f"{nir_vals[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#334155")
    # Delta badge cleanly centered inside the DEFAULT Vis bar
    dv = vis_vals[1] - vis_vals[0]
    ax_c.text(x[1] - w / 2, vis_vals[1] * 0.55, f"{dv:+.1f} pp", ha="center", va="center", fontsize=7.3, color="#ffffff", fontweight="bold")
    from matplotlib.patches import Patch
    ax_c.legend(
        handles=[
            Patch(facecolor="#0f766e", edgecolor="#0f172a", label="Vis I-Band (0.75 µm) Long-Exp SR"),
            Patch(facecolor="#0f766e", alpha=0.38, edgecolor="#0f766e", hatch="//", label="NIR H-Band (1.65 µm) Long-Exp SR"),
        ],
        loc="upper left",
        fontsize=8.2,
        framealpha=0.94,
    )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([p[0] for p in presets], fontsize=8.2)
    ax_c.set_ylabel("30 s Long-Exposure Strehl Ratio [%]")
    ax_c.set_ylim(0, 108)
    ax_c.set_title("C. Science Strehl Across Legacy MVM & All 4 Maintained Presets")

    # Panel D: H-band Lyot Coronagraphic Contrast (3..25 l/D)
    ax_d = axes[1, 1]
    def _plot_coro(m_obj: dict, col: str, lbl_prefix: str, lw: float = 2.0, show_5s: bool = False) -> None:
        pr = m_obj["coronagraph_metrics"]["profiles"]
        ccl = m_obj["coronagraph_metrics"]["closed_loop"]
        rad = np.array(pr["rad_ld"], dtype=np.float64)
        msk = (rad >= 3.0) & (rad <= 25.0)
        p520 = float(ccl["mean_planet_contrast_5_20ld"])
        ax_d.semilogy(rad[msk], np.array(pr["cl_planet"])[msk], color=col, lw=lw, label=f"{lbl_prefix} (5–20 λ/D: {p520:.2e})")
        if show_5s:
            s5 = np.array(pr["cl_5sigma_planet"])[msk]
            s3 = float(np.interp(3.0, rad, np.array(pr["cl_5sigma_planet"])))
            ax_d.semilogy(rad[msk], s5, color=col, ls="--", lw=1.45, alpha=0.88, label=f"{lbl_prefix} 5σ (3 λ/D: {s3:.2e})")

    pm = m_mvm["coronagraph_metrics"]["profiles"]
    rm = np.array(pm["rad_ld"], dtype=np.float64)
    mm = (rm >= 3.0) & (rm <= 25.0)
    ax_d.semilogy(rm[mm], np.array(pm["dl_planet"])[mm], color=c_dl, ls=":", lw=1.4, label="Diffraction-Limited Floor")
    _plot_coro(m_mvm, c_mvm, "DEFAULT-MVM", lw=1.9, show_5s=True)
    _plot_coro(m_def, c_def, "DEFAULT (m=8)", lw=2.3, show_5s=True)
    _plot_coro(m_bri, c_bri, "DEFAULT-BRIGHT (m=6)", lw=1.9, show_5s=False)
    _plot_coro(m_bsl, c_bsl, "DEFAULT-BRIGHT-SLOW", lw=1.9, show_5s=False)

    ax_d.axvspan(0, 3.0, color="#cbd5e1", alpha=0.28)
    ax_d.axvline(23.0, color="#16a34a", ls=":", lw=1.1, alpha=0.7)
    ax_d.text(22.6, 2.0e-6, "SCExAO 23 λ/D", rotation=90, ha="right", va="bottom", fontsize=7.6, color="#15803d")
    ax_d.set_xlim(2.8, 25.0)
    ax_d.set_ylim(1.2e-6, 1.8e-3)
    ax_d.set_xlabel("Angular Separation [λ/D at 1.65 µm]")
    ax_d.set_ylabel("Normalized Planet / 5σ Contrast")
    ax_d.set_title("D. H-Band Lyot Coronagraphic Dark-Hole Contrast (3–25 λ/D)")
    ax_d.legend(loc="upper right", fontsize=7.3, framealpha=0.94)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved {out_path}")


def calibrate_both_stages(tmp: Path) -> tuple[Path, Path]:
    """Run C11 cacao-pyrwfs-fftcal (cacao-fpsexec-pywfsfftcal) for Stage 1 & Stage 2."""
    c1 = tmp / "cal_s1"
    c2 = tmp / "cal_s2"
    pup = D_DEF / "csim_pup.fits"
    fftcal_bin = shutil.which("cacao-pyrwfs-fftcal")
    if not fftcal_bin:
        raise RuntimeError("cacao-pyrwfs-fftcal not found on PATH (source env.sh first)")

    stage_specs = [
        (1, c1, RM_DIR / "stage1", 1.22, 0.50, 0.45, 0.984375, 0.0, 0.0, 0.0),
        (2, c2, RM_DIR / "stage2", 0.75, 0.50, 0.45, 0.9986413, 0.15, 0.0, 0.0),
    ]
    for stg, cdir, rm_sub, lam, sep, fstop, diam, ifc, k2, k4 in stage_specs:
        wref = rm_sub / "wfsref_full.fits"
        if not wref.exists():
            wref = rm_sub / "wfsref.fits"
        cmd = [
            fftcal_bin,
            f".wfsref={wref}",
            f".dmmodes={rm_sub / 'CMmodesDM.fits'}",
            f".outcaldir={cdir}",
            f".pup={pup}",
            f".wfsmask={rm_sub / 'wfsmask.fits'}",
            f".cmwfs={rm_sub / 'CMmodesWFS.fits'}",
            f".lambda_um={lam}",
            f".pup_sep={sep}",
            f".fstop_frac={fstop}",
            f".dm_diam={diam}",
            f".if_coupling={ifc}",
            f".plate_k2={k2}",
            f".plate_k4={k4}",
            ".seg_islands=1",
            ".gain_cal=1",
            ".null_islands=0",
            f".fpsname=fig_fftcal_s{stg}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        meta = json.loads((cdir / "cal_meta.json").read_text())
        print(
            f"  Calib stage {stg}: n_mode={meta.get('n_mode')}, n_pup_f={meta.get('n_pup_f')}, "
            f"n_null={meta.get('n_null')}, corr_f={meta.get('corr_flat_f'):.5f}, "
            f"t={meta.get('calib_sec'):.2f}s"
        )
    return c1, c2


def compile_helper(tmp: Path) -> Path:
    """Compile and link C helper against all split pywfs_fft_*.c implementation units."""
    src = tmp / "cal_fft_gn_fig_helper.c"
    exe = tmp / "cal_fft_gn_fig_helper"
    src.write_text(C_HELPER_SRC, encoding="utf-8")
    env_inc = "/home/guyon/.local/envs/cacao/include"
    env_lib = "/home/guyon/.local/envs/cacao/lib"
    unit_paths = [str(PYWFS_FFT_SRC_DIR / u) for u in PYWFS_FFT_UNITS]
    cmd = [
        "gcc",
        "-O3",
        "-march=native",
        "-fno-finite-math-only",
        f"-I{PYWFS_FFT_SRC_DIR}",
        f"-I{env_inc}",
        f"-L{env_lib}",
        f"-Wl,-rpath,{env_lib}",
        str(src),
        *unit_paths,
        "-o",
        str(exe),
        "-lcfitsio",
        "-lfftw3f",
        "-lm",
        "-lpthread",
    ]
    subprocess.run(cmd, check=True)
    return exe


def build_fig2_reconstruction_gallery(exe: Path, c1: Path, c2: Path, tmp: Path, out_path: Path) -> None:
    """3x4 gallery of real DEFAULT Stage-1, Stage-2 nominal, and Stage-2 3:1@3.0 reconstructions."""
    nir_cube = sorted((D_DEF / "telemetry").glob("csim_wfs_nir_*.fits"))[1]  # t=2.5..5.0s
    vis_cube = sorted((D_DEF / "telemetry").glob("csim_wfs_vis_*.fits"))[2]  # t=2.5..3.75s

    cases = [
        (
            "Stage 1 (AO3k 1.22 µm, 160×160)\nDEFAULT R_null Nominal Frame",
            c1,
            nir_cube,
            400,
            460,
            100.0,
            tmp / "s1_nom",
        ),
        (
            "Stage 2 (SCExAO 0.75 µm, 120×120)\nDEFAULT R_null Nominal Frame",
            c2,
            vis_cube,
            920,
            980,
            100.0,
            tmp / "s2_nom",
        ),
        (
            "Stage 2 (SCExAO 0.75 µm, 120×120)\n3:1@3.0 (+1λ_J ≡ −2.35 rad S-Petal)",
            c2,
            vis_cube,
            920,
            997,
            100.0,
            tmp / "s2_petal",
        ),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(14.2, 10.2), dpi=160)
    fig.subplots_adjust(hspace=0.26, wspace=0.28, top=0.91, bottom=0.04, left=0.08, right=0.945)
    fig.suptitle(
        "Cal-FFT-GN (R_null, λ_null = 0.55) Live Reconstruction Gallery — Real Closed-Loop DEFAULT Frames",
        fontsize=13,
        fontweight="bold",
        y=0.968,
    )
    col_titles = [
        "1. Observed WFS Frame Y [ph]",
        "2. Fitted Model Î (Coherent + Halo)",
        "3. Whitened Residual (Y − Î) / √(Î + σ²)",
        "4. Reconstructed Pupil Phase φ̂ [rad]",
    ]

    for row, (row_lbl, cdir, cube, f0, ft, dark, pre) in enumerate(cases):
        res = subprocess.run(
            [str(exe), "solve_seq", str(cdir), str(cube), str(f0), str(ft), str(dark), str(pre)],
            capture_output=True,
            text=True,
            check=True,
        )
        stats = json.loads(res.stdout.strip())
        Y = fits.getdata(f"{pre}_Y.fits").astype(np.float64)
        Ihat = fits.getdata(f"{pre}_Ihat.fits").astype(np.float64)
        phi = fits.getdata(f"{pre}_phi.fits").astype(np.float64)
        pmask = (fits.getdata(cdir / "pup_mask_f.fits").astype(np.uint8) & 1) != 0

        vmax_i = float(np.percentile(Y, 99.6))
        wres = (Y - Ihat) / np.sqrt(np.maximum(Ihat, 0.25) + 0.25)

        phi_disp = np.where(pmask, phi, np.nan)
        p_lim = max(1.0, float(np.percentile(np.abs(phi[pmask]), 99.0)))

        ax = axes[row, 0]
        im0 = ax.imshow(Y, origin="lower", cmap="inferno", vmin=0, vmax=vmax_i)
        ax.set_ylabel(row_lbl, fontsize=9.2, fontweight="bold")
        ax.text(
            0.03, 0.96, f"Φ = {stats['flux']:,.0f} ph", transform=ax.transAxes,
            color="#ffffff", fontsize=8.2, va="top", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="none", alpha=0.72),
        )
        plt.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)

        ax = axes[row, 1]
        im1 = ax.imshow(Ihat, origin="lower", cmap="inferno", vmin=0, vmax=vmax_i)
        ax.text(
            0.03, 0.96, f"cohSR = 1−α = {stats['coh_sr']:.2f}", transform=ax.transAxes,
            color="#ffffff", fontsize=8.2, va="top", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="none", alpha=0.72),
        )
        plt.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)

        ax = axes[row, 2]
        im2 = ax.imshow(wres, origin="lower", cmap="RdBu_r", vmin=-3.5, vmax=3.5)
        ax.text(
            0.03, 0.96, f"χ²_ν = {stats['chi2']:.2f}", transform=ax.transAxes,
            color="#ffffff", fontsize=8.5, va="top", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#0f766e", ec="none", alpha=0.86),
        )
        plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.03)

        ax = axes[row, 3]
        cmap_phi = plt.get_cmap("RdBu_r").copy()
        cmap_phi.set_bad("#0f172a")
        im3 = ax.imshow(phi_disp, origin="lower", cmap=cmap_phi, vmin=-p_lim, vmax=p_lim)
        ax.text(
            0.03, 0.96, f"RMS = {stats['rms_rad']:.2f} rad  (g={stats['recgain']:.2f})",
            transform=ax.transAxes, color="#ffffff", fontsize=8.0, va="top", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="none", alpha=0.76),
        )
        plt.colorbar(im3, ax=ax, fraction=0.046, pad=0.03)

        for col in range(4):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=9.8)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved {out_path}")


def build_fig3_multigrid_speed_and_halo(exe: Path, c1: Path, c2: Path, tmp: Path, out_path: Path) -> None:
    """1x3: (A) Coarse halo propagation ablation, (B) R_null AVX-512 thread scaling, (C) OG & halo linearity."""
    nir_cube = sorted((D_DEF / "telemetry").glob("csim_wfs_nir_*.fits"))[1]
    vis_cube = sorted((D_DEF / "telemetry").glob("csim_wfs_vis_*.fits"))[2]

    # Panel A: trace coarse(lam_c=8.0)->fine(R_null, lam_null=0.55) on Stage-2 3:1@3.0 step frame (997)
    def _parse_trace(alpha_v: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        res = subprocess.run(
            [str(exe), "trace_halo", str(c2), str(vis_cube), "997", f"{alpha_v:.3f}"],
            capture_output=True, text=True, check=True,
        )
        steps, chi2s, phis = [], [], []
        for ln in res.stdout.strip().splitlines():
            p = ln.split()
            steps.append(int(p[0]))
            chi2s.append(float(p[2]))
            phis.append(float(p[3]))
        return np.array(steps), np.array(chi2s), np.array(phis)

    st_ok, c2_ok, ph_ok = _parse_trace(0.25)
    st_bad, c2_bad, ph_bad = _parse_trace(0.00)

    # Panel B: live R_null C11/AVX-512 wall-clock latency across worker threads
    threads = [1, 2, 4, 6, 8]
    t_s2_cold, t_s2_rti, t_s1_cold, t_s1_rti = [], [], [], []
    for nth in threads:
        for cal, cube, hs, dst in [
            (c2, vis_cube, 0, t_s2_cold),
            (c2, vis_cube, 1, t_s2_rti),
            (c1, nir_cube, 0, t_s1_cold),
            (c1, nir_cube, 1, t_s1_rti),
        ]:
            res = subprocess.run(
                [str(exe), "bench", str(cal), str(cube), str(nth), str(hs)],
                capture_output=True, text=True, check=True,
            )
            dst.append(float(res.stdout.strip()) / 1000.0)  # ms

    # Panel C: Optical-gain linearity & halo recovery vs turbulence strength (Stage 2, R_null)
    pup_f = fits.getdata(c2 / "pup_mask_f.fits").astype(np.uint8)
    amp_f = fits.getdata(c2 / "pup_amp_f.fits").astype(np.float64)
    H_f = fits.getdata(c2 / "mfoc_re_f.fits").astype(np.float64) + 1j * fits.getdata(c2 / "mfoc_im_f.fits").astype(np.float64)
    pg_f = fits.getdata(c2 / "pg_f.fits").astype(np.float64)
    i_inc_f = fits.getdata(c2 / "i_inc_f.fits").astype(np.float64)
    m2p = fits.getdata(c2 / "m2p.fits").astype(np.float64)
    wfs2m = fits.getdata(RM_DIR / "stage2" / "CMmodesWFS.fits").astype(np.float64)
    msk2 = fits.getdata(RM_DIR / "stage2" / "wfsmask.fits").astype(np.float64)

    act = (pup_f & 1) != 0
    Nf, Npf = H_f.shape[0], pup_f.shape[0]
    p0 = (Nf - Npf) // 2

    def fwd_s2(phi_p: np.ndarray, alpha_hf: float) -> np.ndarray:
        u = np.zeros((Nf, Nf), dtype=np.complex128)
        u[p0:p0 + Npf, p0:p0 + Npf] = amp_f * np.exp(1j * phi_p)
        w = ifft2(fft2(u) * H_f)
        icoh = pg_f * (np.abs(w) ** 2)
        return (1.0 - alpha_hf) * icoh + alpha_hf * i_inc_f

    rng = np.random.default_rng(42)
    ky, kx = np.meshgrid(np.fft.fftfreq(Npf), np.fft.fftfreq(Npf), indexing="ij")
    kr = np.sqrt(kx**2 + ky**2)
    kr_safe = np.where(kr > 0, kr, 1.0)
    psd = np.where(kr > 0, kr_safe ** (-11.0 / 6.0), 0.0)
    bg_raw = np.real(ifft2(fft2(rng.standard_normal((Npf, Npf))) * psd))
    bg_raw[~act] = 0.0
    bg_raw[act] -= np.mean(bg_raw[act])
    bg_unit = bg_raw / np.std(bg_raw[act])

    probe_idx = 4
    probe_2d = np.zeros((Npf, Npf))
    probe_2d[act] = m2p[probe_idx, :]
    eps_p = 0.05

    I_flat_p = fwd_s2(+eps_p * probe_2d, 0.0)
    I_flat_m = fwd_s2(-eps_p * probe_2d, 0.0)
    dI_flat = (I_flat_p * msk2 / np.sum(I_flat_p * msk2)) - (I_flat_m * msk2 / np.sum(I_flat_m * msk2))
    mvm_flat = float(np.sum(wfs2m[probe_idx] * dI_flat)) / (2.0 * eps_p)

    rms_grid = np.array([0.05, 0.25, 0.50, 0.80, 1.10, 1.40, 1.75])
    g_mvm_list, g_fft_list, coh_est_list, coh_true_list = [], [], [], []
    flux_s2 = 15900.0
    for sig in rms_grid:
        alpha_hf = float(1.0 - np.exp(-((0.48 * sig) ** 2)))
        coh_true_list.append(1.0 - alpha_hf)
        phi_bg = sig * bg_unit
        I_p = fwd_s2(phi_bg + eps_p * probe_2d, alpha_hf) * flux_s2
        I_m = fwd_s2(phi_bg - eps_p * probe_2d, alpha_hf) * flux_s2
        dI_n = (I_p * msk2 / np.sum(I_p * msk2)) - (I_m * msk2 / np.sum(I_m * msk2))
        g_mvm = (float(np.sum(wfs2m[probe_idx] * dI_n)) / (2.0 * eps_p)) / mvm_flat
        g_mvm_list.append(g_mvm)

        vals, cohs = [], []
        for tag, I_img in [("p", I_p), ("m", I_m)]:
            yf = tmp / f"lin_{tag}.fits"
            pf = tmp / f"phi_{tag}.fits"
            mf = tmp / f"m_{tag}.fits"
            fits.writeto(yf, I_img.astype(np.float32), overwrite=True)
            res = subprocess.run(
                [str(exe), "solve_file", str(c2), str(yf), str(pf), str(mf)],
                capture_output=True, text=True, check=True,
            )
            st_j = json.loads(res.stdout.strip())
            mvec = fits.getdata(mf).ravel()
            vals.append(float(mvec[probe_idx]))
            cohs.append(float(st_j["coh_sr"]))
        g_fft_list.append((vals[0] - vals[1]) / (2.0 * eps_p))
        coh_est_list.append(0.5 * (cohs[0] + cohs[1]))
    g_fft_arr = np.array(g_fft_list) / g_fft_list[0]
    g_mvm_arr = np.array(g_mvm_list) / g_mvm_list[0]

    # Plot 1x3 figure
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0), dpi=160)
    fig.subplots_adjust(wspace=0.40, top=0.84, bottom=0.14, left=0.055, right=0.97)
    fig.suptitle(
        "Cal-FFT-GN (R_null, λ_null = 0.55) Convergence, AVX-512 Scaling & Optical-Gain / Halo Recovery",
        fontsize=12.8,
        fontweight="bold",
        y=0.96,
    )

    c_fft = "#0f766e"
    c_mvm = "#d97706"
    c_bad = "#dc2626"
    c_blue = "#2563eb"

    # Panel A: Smooth Coarse Preconditioner (lam_c=8.0) -> Fine R_null Convergence
    ax = axes[0]
    ax2 = ax.twinx()
    ax.axvspan(3.5, 6.25, color="#ccfbf1", alpha=0.35)
    ax.axvline(3.5, color="#0f766e", ls=":", lw=1.2)
    ymax_c2 = max(12.0, float(max(np.max(c2_bad[1:]), np.max(c2_ok[1:]))) * 1.18)
    ax.text(2.0, ymax_c2 * 0.96, "Coarse 60×60\n(λ_c=8.0 precond.)", ha="center", va="top", fontsize=7.8, color="#475569")
    ax.text(4.85, ymax_c2 * 0.96, "Fine 120×120\n(R_null, λ_null=0.55)", ha="center", va="top", fontsize=7.8, color="#0f766e", fontweight="bold")

    l1, = ax.plot(st_bad[1:], c2_bad[1:], "o--", color=c_bad, lw=1.9, ms=5, label="χ²_ν (α_c = 0, no coarse halo)")
    l2, = ax.plot(st_ok[1:], c2_ok[1:], "s-", color=c_fft, lw=2.3, ms=5.5, label="χ²_ν (α_c = α_cur, causal halo)")
    l3, = ax2.plot(st_bad[1:], ph_bad[1:], "^:", color="#f97316", lw=1.8, ms=5, label="φ̂_S [rad] (α_c = 0)")
    l4, = ax2.plot(st_ok[1:], ph_ok[1:], "D-", color=c_blue, lw=2.1, ms=5, label="φ̂_S [rad] (α_c = α_cur)")
    ax2.axhline(0.0, color="#94a3b8", ls="-", lw=0.8, alpha=0.6)
    ax.set_xlabel("Multi-Grid Gauss-Newton Iteration")
    ax.set_ylabel("Reduced χ²_ν", color="#0f172a")
    ax2.set_ylabel("South-Petal Phase φ̂_S [rad]", color=c_blue)
    ax.set_xlim(0.7, 6.25)
    ax.set_ylim(0, ymax_c2)
    pmin = min(-1.4, float(min(np.min(ph_ok[1:]), np.min(ph_bad[1:]))) - 0.25)
    pmax = max(0.5, float(max(np.max(ph_ok[1:]), np.max(ph_bad[1:]))) + 0.35)
    ax2.set_ylim(pmin, pmax)
    ax.set_title("A. Multi-Grid Convergence (t=3.00s Petal Step)")
    lines = [l1, l2, l3, l4]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", bbox_to_anchor=(0.99, 0.84), fontsize=7.0, framealpha=0.94)

    # Panel B: AVX-512 Thread Scaling (R_null Cold TURBO vs Hot-Start RTI)
    ax = axes[1]
    ax.plot(threads, t_s1_cold, "s-", color=c_blue, lw=2.2, ms=6, label=f"Stg1 160² R_null Cold ({t_s1_cold[-1]:.2f} ms @ 8T)")
    ax.plot(threads, t_s2_cold, "o-", color=c_fft, lw=2.3, ms=6, label=f"Stg2 120² R_null Cold ({t_s2_cold[-1]:.2f} ms @ 8T)")
    ax.plot(threads, t_s1_rti, "s--", color="#60a5fa", lw=1.8, ms=5.5, label=f"Stg1 160² R_null RTI 1×3 ({t_s1_rti[-1]:.2f} ms @ 8T)")
    ax.plot(threads, t_s2_rti, "o--", color="#2dd4bf", lw=1.9, ms=5.5, label=f"Stg2 120² R_null RTI 1×3 ({t_s2_rti[-1]:.2f} ms @ 8T)")
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.1)
    ax.text(7.95, 1.04, "1 kHz budget (1.0 ms)", ha="right", va="bottom", fontsize=7.4, color="#475569")
    ax.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax.text(7.95, 0.53, "2 kHz budget (0.5 ms)", ha="right", va="bottom", fontsize=7.4, color="#475569")
    ax.set_xticks(threads)
    ax.set_xlabel("AVX-512 Worker Threads (Dekker Hybrid Pool)")
    ax.set_ylabel("Per-Frame Wall Solve Time [ms]")
    ax.set_ylim(0, max(t_s1_cold) * 1.15)
    ax.set_title("B. R_null C11/AVX-512 Real-Time Solve Scaling")
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.94)

    # Panel C: Optical-Gain Linearity & Halo Tracking vs Aberration RMS
    ax = axes[2]
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.2)
    ax.plot(rms_grid, g_mvm_arr, "o-", color=c_mvm, lw=2.2, ms=5.5, label="Linear MVM optical gain g_opt")
    ax.plot(rms_grid, g_fft_arr, "s-", color=c_fft, lw=2.4, ms=5.8, label="Cal-FFT-GN R_null optical gain (flat!)")
    ax.plot(rms_grid, coh_true_list, "^:", color="#64748b", lw=1.5, ms=5, label="True HF coherent SR (1 − α_true)")
    ax.plot(rms_grid, coh_est_list, "D--", color=c_blue, lw=1.9, ms=5, label="Cal-FFT-GN est. cohSR (1 − α̂)")
    ax.set_xlabel("Background Turbulence Phase RMS [rad @ 0.75 µm]")
    ax.set_ylabel("Normalized Modal Gain / Coherent Strehl")
    ax.set_xlim(0.0, 1.85)
    ax.set_ylim(0.15, 1.18)
    ax.set_title("C. Optical-Gain Immunity & Joint Halo Tracking")
    ax.legend(loc="lower left", fontsize=7.4, framealpha=0.94)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(
        f"Saved {out_path} | bench 8T: S1 cold={t_s1_cold[-1]:.2f}ms rti={t_s1_rti[-1]:.2f}ms, "
        f"S2 cold={t_s2_cold[-1]:.2f}ms rti={t_s2_rti[-1]:.2f}ms"
    )


def main() -> None:
    _setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_fig1_optical_gain_and_science(OUT_DIR / "cal_fft_gn_optical_gain_vs_mvm.png")
    with tempfile.TemporaryDirectory(prefix="cal_fft_gn_figs_") as td:
        tmp = Path(td)
        c1, c2 = calibrate_both_stages(tmp)
        exe = compile_helper(tmp)
        build_fig2_reconstruction_gallery(exe, c1, c2, tmp, OUT_DIR / "cal_fft_gn_reconstruction_gallery.png")
        build_fig3_multigrid_speed_and_halo(exe, c1, c2, tmp, OUT_DIR / "cal_fft_gn_multigrid_and_halo.png")
    print("All Cal-FFT-GN documentation figures generated cleanly.")


if __name__ == "__main__":
    main()
