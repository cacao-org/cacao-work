// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
// SPDX-License-Identifier: LGPL-3.0-or-later
/**
 * @file    atmturb_eval.c
 * @brief   High-throughput OpenMP evaluator for WFS & DM framerate WFE on ImageStreamIO 3D cubes
 *
 * Opens a 3D atmospheric phase cube directly from isolated ImageStreamIO shared memory (zero
 * FITS disk I/O), applies the exact 4x4 anti-aliased Subaru Nasmyth-IR pupil mask (or circular /
 * full mask), removes instantaneous pupil piston in double precision, and evaluates both
 * primary framerate effects plus reference estimators across arbitrary sub-sample factors M.
 */

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "ImageStreamIO/ImageStreamIO.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAX_FREQS    32
#define PROFILE_BINS 32

typedef struct
{
    int    M;
    double dm_opt_var;
    double dm_mid_var;
    double dm_zoh0_var;
    double dm_lag1_var;
    double dm_lag2_var;
    double dm_rc60_var;
    double dm_rc250_var;
    double dm_rc60_lead_var;
    double dm_rc250_lead_var;
    double wfs_lin_var;
    double wfs_boxmid_var;
    double wfs_inst_lin_var;
    double wfs_cubic_var;
    double wfs_histospline_var;
    double dm_prof[PROFILE_BINS];
    double wfs_prof[PROFILE_BINS];
} freq_accum_t;

static void build_pupil_mask(
    int          nx,
    int          ny,
    const char  *mode,
    uint8_t     *mask_out,
    size_t      *npup_out,
    int         *rep_idx_out)
{
    const double pup_diam      = 0.9375;
    const double cobs          = 0.307;
    const double spider_w      = 0.02314;
    const double spider_deg    = 51.75;
    const double spider_offset = 0.08289;

    const double r_out  = 0.5 * pup_diam * (double) nx;
    const double r_out2 = r_out * r_out;
    const double r_in2  = (cobs * r_out) * (cobs * r_out);
    const double cx     = 0.5 * (double) (nx - 1);
    const double cy     = 0.5 * (double) (ny - 1);
    const double half_w = 0.5 * spider_w * (2.0 * r_out);
    const double off_px = spider_offset * (2.0 * r_out);
    const double ang    = spider_deg * (M_PI / 180.0);
    const double ca     = cos(ang);
    const double sa     = sin(ang);

    const double sp[4][4] = {
        { off_px, 0.0,  ca,  sa},
        { off_px, 0.0,  ca, -sa},
        {-off_px, 0.0, -ca,  sa},
        {-off_px, 0.0, -ca, -sa},
    };
    const double offs[4] = {-0.375, -0.125, 0.125, 0.375};

    int is_full = (strcmp(mode, "full") == 0);
    int is_circ = (strcmp(mode, "circ") == 0);

    size_t npup = 0;
    int rep_best_idx = -1;
    double rep_best_dist = 1e30;
    double target_x = cx + 0.55 * r_out;
    double target_y = cy + 0.10 * r_out;

    for (int y = 0; y < ny; y++)
    {
        for (int x = 0; x < nx; x++)
        {
            uint8_t active = 0;
            if (is_full)
            {
                active = 1;
            }
            else if (is_circ)
            {
                double rx = (double) x - cx;
                double ry = (double) y - cy;
                active = (rx * rx + ry * ry <= r_out2) ? 1 : 0;
            }
            else
            {
                int cnt = 0;
                for (int oy = 0; oy < 4; oy++)
                {
                    double ry = (double) y + offs[oy] - cy;
                    for (int ox = 0; ox < 4; ox++)
                    {
                        double rx = (double) x + offs[ox] - cx;
                        double r2 = rx * rx + ry * ry;
                        if (r2 > r_out2 || r2 < r_in2)
                        {
                            continue;
                        }
                        int blocked = 0;
                        for (int s = 0; s < 4; s++)
                        {
                            double vx    = rx - sp[s][0];
                            double vy    = ry - sp[s][1];
                            double along = vx * sp[s][2] + vy * sp[s][3];
                            double perp  = fabs(vx * (-sp[s][3]) + vy * sp[s][2]);
                            if (along >= 0.0 && perp <= half_w)
                            {
                                blocked = 1;
                                break;
                            }
                        }
                        if (!blocked)
                        {
                            cnt++;
                        }
                    }
                }
                active = (cnt > 8) ? 1 : 0;
            }
            size_t idx = (size_t) y * (size_t) nx + (size_t) x;
            mask_out[idx] = active;
            if (active)
            {
                double d = hypot((double) x - target_x, (double) y - target_y);
                if (d < rep_best_dist)
                {
                    rep_best_dist = d;
                    rep_best_idx  = (int) npup;
                }
                npup++;
            }
        }
    }
    *npup_out = npup;
    if (rep_idx_out != NULL)
    {
        *rep_idx_out = (rep_best_idx >= 0) ? rep_best_idx : 0;
    }
}

static int parse_int_csv(const char *s, int *out, int max_n)
{
    int n = 0;
    const char *p = s;
    while (*p != '\0' && n < max_n)
    {
        while (*p == ',' || isspace((unsigned char) *p))
        {
            p++;
        }
        if (*p == '\0')
        {
            break;
        }
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p)
        {
            break;
        }
        if (v >= 2)
        {
            out[n++] = (int) v;
        }
        p = end;
    }
    return n;
}

static void solve_histospline_derivs(
    const double *bar,
    int           nb,
    double       *d_out,
    double       *cp_buf,
    double       *rhs_buf)
{
    /* Solve tridiagonal system for nodal derivatives d[0..nb] of natural C^2 cubic spline
     * interpolating cumulative sums F[k] (F[k+1] - F[k] = bar[k]):
     *   row 0:    2 d[0] + d[1]           = 3 bar[0]
     *   row k:    d[k-1] + 4 d[k] + d[k+1] = 3 (bar[k-1] + bar[k])   (1 <= k <= nb-1)
     *   row nb:   d[nb-1] + 2 d[nb]       = 3 bar[nb-1]
     */
    const int n = nb + 1;
    double diag = 2.0;
    cp_buf[0]  = 1.0 / diag;
    rhs_buf[0] = (3.0 * bar[0]) / diag;

    for (int k = 1; k < n - 1; k++)
    {
        double m = 4.0 - cp_buf[k - 1];
        cp_buf[k]  = 1.0 / m;
        rhs_buf[k] = (3.0 * (bar[k - 1] + bar[k]) - rhs_buf[k - 1]) / m;
    }
    double m_last = 2.0 - cp_buf[n - 2];
    rhs_buf[n - 1] = (3.0 * bar[nb - 1] - rhs_buf[n - 2]) / m_last;

    d_out[n - 1] = rhs_buf[n - 1];
    for (int k = n - 2; k >= 0; k--)
    {
        d_out[k] = rhs_buf[k] - cp_buf[k] * d_out[k + 1];
    }
}

static void eval_rc_dm(
    const double *x,
    const double *bar,
    int           nb,
    int           M,
    double        dt_s,
    double        tau_s,
    int           lead_sub,
    double       *var_out)
{
    const double alpha = exp(-dt_s / tau_s);
    const double one_m = 1.0 - alpha;
    const int    nt    = nb * M;
    double y = bar[0];
    double acc = 0.0;
    long   cnt = 0;
    /* Skip first 2 frames to eliminate initial transient */
    const int k_start = 2;
    const int k_end   = nb - 1;
    for (int i = 0; i < nt; i++)
    {
        int i_cmd = i + lead_sub;
        int k_cmd = i_cmd / M;
        if (k_cmd < 0)
        {
            k_cmd = 0;
        }
        if (k_cmd >= nb)
        {
            k_cmd = nb - 1;
        }
        double u_cmd = bar[k_cmd];
        y = alpha * y + one_m * u_cmd;
        int k_cur = i / M;
        if (k_cur >= k_start && k_cur < k_end)
        {
            double e = x[i] - y;
            acc += e * e;
            cnt++;
        }
    }
    *var_out = (cnt > 0) ? (acc / (double) cnt) : 0.0;
}

static void eval_pixel_all_freqs(
    const double *x,
    int           nt,
    double        dt_s,
    const int    *M_list,
    int           n_freqs,
    freq_accum_t *acc_local,
    double       *bar_buf,
    double       *d_buf,
    double       *cp_buf,
    double       *rhs_buf)
{
    for (int fi = 0; fi < n_freqs; fi++)
    {
        const int    M     = M_list[fi];
        const int    nb    = nt / M;
        const double inv_M = 1.0 / (double) M;
        if (nb < 6)
        {
            continue;
        }

        /* 1. Boxcar frame averages bar[k] over [k*M .. (k+1)*M - 1] */
        for (int k = 0; k < nb; k++)
        {
            const double *seg = x + (size_t) k * (size_t) M;
            double s = 0.0;
            for (int m = 0; m < M; m++)
            {
                s += seg[m];
            }
            bar_buf[k] = s * inv_M;
        }

        /* 2. Effect 2: Optimal step DM + midpoint + causal ZOH + lags */
        double dm_opt_s  = 0.0;
        double dm_mid_s  = 0.0;
        double dm_zoh0_s = 0.0;
        double dm_lag1_s = 0.0;
        double dm_lag2_s = 0.0;
        double dm_prof_l[PROFILE_BINS];
        double dm_prof_c[PROFILE_BINS];
        memset(dm_prof_l, 0, sizeof(dm_prof_l));
        memset(dm_prof_c, 0, sizeof(dm_prof_c));

        const int half_M = M / 2;
        for (int k = 0; k < nb; k++)
        {
            const double *seg = x + (size_t) k * (size_t) M;
            const double  bk  = bar_buf[k];
            const double  mk  = seg[half_M];
            const double  zk  = seg[0];
            for (int m = 0; m < M; m++)
            {
                double v   = seg[m];
                double e   = v - bk;
                double e2  = e * e;
                dm_opt_s  += e2;
                double em  = v - mk;
                dm_mid_s  += em * em;
                double ez  = v - zk;
                dm_zoh0_s += ez * ez;
                int bin = (int) ((((double) m + 0.5) * inv_M) * (double) PROFILE_BINS);
                if (bin < 0)
                {
                    bin = 0;
                }
                if (bin >= PROFILE_BINS)
                {
                    bin = PROFILE_BINS - 1;
                }
                dm_prof_l[bin] += e2;
                dm_prof_c[bin] += 1.0;
            }
            if (k >= 1)
            {
                const double b1 = bar_buf[k - 1];
                for (int m = 0; m < M; m++)
                {
                    double e = seg[m] - b1;
                    dm_lag1_s += e * e;
                }
            }
            if (k >= 2)
            {
                const double b2 = bar_buf[k - 2];
                for (int m = 0; m < M; m++)
                {
                    double e = seg[m] - b2;
                    dm_lag2_s += e * e;
                }
            }
        }
        acc_local[fi].dm_opt_var  += dm_opt_s / (double) ((size_t) nb * (size_t) M);
        acc_local[fi].dm_mid_var  += dm_mid_s / (double) ((size_t) nb * (size_t) M);
        acc_local[fi].dm_zoh0_var += dm_zoh0_s / (double) ((size_t) nb * (size_t) M);
        acc_local[fi].dm_lag1_var += dm_lag1_s / (double) ((size_t) (nb - 1) * (size_t) M);
        acc_local[fi].dm_lag2_var += dm_lag2_s / (double) ((size_t) (nb - 2) * (size_t) M);
        for (int b = 0; b < PROFILE_BINS; b++)
        {
            if (dm_prof_c[b] > 0.0)
            {
                acc_local[fi].dm_prof[b] += dm_prof_l[b] / dm_prof_c[b];
            }
        }

        /* Finite RC step-response DM (60 us MEMS & 250 us magnetic, raw + optimal lead) */
        double v_rc60 = 0.0, v_rc250 = 0.0, v_rc60_l = 0.0, v_rc250_l = 0.0;
        int lead60  = (int) llround(60e-6 / dt_s);
        int lead250 = (int) llround(250e-6 / dt_s);
        eval_rc_dm(x, bar_buf, nb, M, dt_s, 60e-6, 0, &v_rc60);
        eval_rc_dm(x, bar_buf, nb, M, dt_s, 250e-6, 0, &v_rc250);
        eval_rc_dm(x, bar_buf, nb, M, dt_s, 60e-6, lead60, &v_rc60_l);
        eval_rc_dm(x, bar_buf, nb, M, dt_s, 250e-6, lead250, &v_rc250_l);
        acc_local[fi].dm_rc60_var      += v_rc60;
        acc_local[fi].dm_rc250_var     += v_rc250;
        acc_local[fi].dm_rc60_lead_var += v_rc60_l;
        acc_local[fi].dm_rc250_lead_var += v_rc250_l;

        /* 3. Effect 1: Boxcar WFS + midpoint linear interp + decompositions */
        double wfs_lin_s  = 0.0;
        double wfs_mid_s  = 0.0;
        double wfs_inst_s = 0.0;
        double wfs_cub_s  = 0.0;
        double wfs_prof_l[PROFILE_BINS];
        double wfs_prof_c[PROFILE_BINS];
        memset(wfs_prof_l, 0, sizeof(wfs_prof_l));
        memset(wfs_prof_c, 0, sizeof(wfs_prof_c));

        /* Boxcar midpoint bias: error at exact exposure center t_k */
        const double u_off = (M % 2 == 0) ? 0.5 : 0.0;
        for (int k = 0; k < nb; k++)
        {
            const double *seg = x + (size_t) k * (size_t) M;
            double v_mid = (M % 2 == 0)
                               ? 0.5 * (seg[half_M - 1] + seg[half_M])
                               : seg[half_M];
            double em = v_mid - bar_buf[k];
            wfs_mid_s += em * em;
        }
        acc_local[fi].wfs_boxmid_var += wfs_mid_s / (double) nb;

        /* Linear & instantaneous-sample linear interpolation over [t_k, t_{k+1}] */
        for (int k = 0; k < nb - 1; k++)
        {
            const double *seg = x + (size_t) k * (size_t) M + (size_t) half_M;
            const double  b0  = bar_buf[k];
            const double  b1  = bar_buf[k + 1];
            const double  s0  = seg[0];
            const double  s1  = seg[M];
            for (int m = 0; m < M; m++)
            {
                double u   = ((double) m + u_off) * inv_M;
                double hat = (1.0 - u) * b0 + u * b1;
                double e   = seg[m] - hat;
                double e2  = e * e;
                wfs_lin_s += e2;

                int bin = (int) (u * (double) PROFILE_BINS);
                if (bin < 0)
                {
                    bin = 0;
                }
                if (bin >= PROFILE_BINS)
                {
                    bin = PROFILE_BINS - 1;
                }
                wfs_prof_l[bin] += e2;
                wfs_prof_c[bin] += 1.0;

                double ui   = (double) m * inv_M;
                double hati = (1.0 - ui) * s0 + ui * s1;
                double ei   = seg[m] - hati;
                wfs_inst_s += ei * ei;
            }
        }
        acc_local[fi].wfs_lin_var      += wfs_lin_s / (double) ((size_t) (nb - 1) * (size_t) M);
        acc_local[fi].wfs_inst_lin_var += wfs_inst_s / (double) ((size_t) (nb - 1) * (size_t) M);
        for (int b = 0; b < PROFILE_BINS; b++)
        {
            if (wfs_prof_c[b] > 0.0)
            {
                acc_local[fi].wfs_prof[b] += wfs_prof_l[b] / wfs_prof_c[b];
            }
        }

        /* Catmull-Rom 4-point cubic interpolation on boxcar averages */
        if (nb >= 5)
        {
            for (int k = 1; k < nb - 2; k++)
            {
                const double *seg = x + (size_t) k * (size_t) M + (size_t) half_M;
                const double  bm1 = bar_buf[k - 1];
                const double  b0  = bar_buf[k];
                const double  bp1 = bar_buf[k + 1];
                const double  bp2 = bar_buf[k + 2];
                for (int m = 0; m < M; m++)
                {
                    double u   = ((double) m + u_off) * inv_M;
                    double u2  = u * u;
                    double u3  = u2 * u;
                    double wm1 = -0.5 * u + u2 - 0.5 * u3;
                    double w0  = 1.0 - 2.5 * u2 + 1.5 * u3;
                    double wp1 = 0.5 * u + 2.0 * u2 - 1.5 * u3;
                    double wp2 = -0.5 * u2 + 0.5 * u3;
                    double hat = wm1 * bm1 + w0 * b0 + wp1 * bp1 + wp2 * bp2;
                    double e   = seg[m] - hat;
                    wfs_cub_s += e * e;
                }
            }
            acc_local[fi].wfs_cubic_var +=
                wfs_cub_s / (double) ((size_t) (nb - 3) * (size_t) M);
        }

        /* Area-preserving cubic-antiderivative histospline (deconvolves boxcar!) */
        if (nb >= 8)
        {
            solve_histospline_derivs(bar_buf, nb, d_buf, cp_buf, rhs_buf);
            double hs_s = 0.0;
            for (int k = 2; k < nb - 2; k++)
            {
                const double *seg = x + (size_t) k * (size_t) M;
                const double  bk  = bar_buf[k];
                const double  d0  = d_buf[k];
                const double  d1  = d_buf[k + 1];
                for (int m = 0; m < M; m++)
                {
                    double u   = ((double) m + 0.5) * inv_M;
                    double u2  = u * u;
                    double hat = (6.0 * u - 6.0 * u2) * bk
                                 + (3.0 * u2 - 4.0 * u + 1.0) * d0
                                 + (3.0 * u2 - 2.0 * u) * d1;
                    double e = seg[m] - hat;
                    hs_s += e * e;
                }
            }
            acc_local[fi].wfs_histospline_var +=
                hs_s / (double) ((size_t) (nb - 4) * (size_t) M);
        }
    }
}

static void write_snapshots(
    const float  *cube,
    const double *piston,
    const uint8_t *mask,
    int           nx,
    int           ny,
    int           nt,
    double        rad_to_nm,
    const int    *snap_Ms,
    int           n_snap,
    const char   *out_path)
{
    const size_t npix = (size_t) nx * (size_t) ny;
    int max_M = 2;
    for (int s = 0; s < n_snap; s++)
    {
        if (snap_Ms[s] > max_M)
        {
            max_M = snap_Ms[s];
        }
    }
    /* Choose snapshot instant near middle of cube, at edge/mid-interval u=0.5 of largest M */
    int k_ref  = (nt / max_M) / 2;
    int t_snap = k_ref * max_M + max_M / 4;
    if (t_snap < max_M || t_snap >= nt - max_M)
    {
        t_snap = nt / 2;
    }

    FILE *fp = fopen(out_path, "wb");
    if (fp == NULL)
    {
        fprintf(stderr, "atmturb_eval: cannot open snapshot output '%s'\n", out_path);
        return;
    }

    int32_t hdr[4] = {nx, ny, n_snap, t_snap};
    fwrite(hdr, sizeof(int32_t), 4, fp);

    float *buf_raw = (float *) calloc(npix, sizeof(float));
    float *buf_dm  = (float *) calloc(npix, sizeof(float));
    float *buf_wfs = (float *) calloc(npix, sizeof(float));

    const float *fr_snap = cube + (size_t) t_snap * npix;
    for (size_t p = 0; p < npix; p++)
    {
        buf_raw[p] = mask[p] ? (float) ((double) fr_snap[p] * rad_to_nm - piston[t_snap]) : 0.0f;
    }
    fwrite(buf_raw, sizeof(float), npix, fp);

    for (int s = 0; s < n_snap; s++)
    {
        const int M = snap_Ms[s];
        const int half_M = M / 2;
        const int k_dm = t_snap / M;
        /* For WFS linear interp, locate k_wfs such that t_snap in [k_wfs*M + M/2, (k_wfs+1)*M + M/2) */
        const int shifted = t_snap - half_M;
        const int k_wfs   = (shifted >= 0) ? (shifted / M) : 0;
        const int m_wfs   = shifted - k_wfs * M;
        /* Evaluate at mid-interval u = 0.5 (peak WFS interp error) & near step edge for DM */
        const int t_dm_s  = k_dm * M; /* start of step (peak DM step error) */
        const int t_wfs_s = k_wfs * M + half_M + half_M; /* exact mid-interval u = 0.5 */
        (void) m_wfs;

        const int t_dm_use  = (t_dm_s >= 0 && t_dm_s < nt) ? t_dm_s : t_snap;
        const int t_wfs_use = (t_wfs_s >= M && t_wfs_s < nt - M) ? t_wfs_s : t_snap;
        const int k_dm_use  = t_dm_use / M;
        const int k_wfs_use = (t_wfs_use - half_M) / M;
        const double u_wfs  = ((double) (t_wfs_use - (k_wfs_use * M + half_M)) + 0.5) / (double) M;

#pragma omp parallel for schedule(static)
        for (size_t p = 0; p < npix; p++)
        {
            if (!mask[p])
            {
                buf_dm[p]  = 0.0f;
                buf_wfs[p] = 0.0f;
                continue;
            }
            /* DM average over [k_dm_use*M .. (k_dm_use+1)*M - 1] */
            double avg_dm = 0.0;
            for (int m = 0; m < M; m++)
            {
                int ti = k_dm_use * M + m;
                avg_dm += (double) cube[(size_t) ti * npix + p] * rad_to_nm - piston[ti];
            }
            avg_dm /= (double) M;
            double v_dm = (double) cube[(size_t) t_dm_use * npix + p] * rad_to_nm - piston[t_dm_use];
            buf_dm[p] = (float) (v_dm - avg_dm);

            /* WFS averages k_wfs_use and k_wfs_use + 1 */
            double b0 = 0.0, b1 = 0.0;
            for (int m = 0; m < M; m++)
            {
                int t0 = k_wfs_use * M + m;
                int t1 = (k_wfs_use + 1) * M + m;
                b0 += (double) cube[(size_t) t0 * npix + p] * rad_to_nm - piston[t0];
                b1 += (double) cube[(size_t) t1 * npix + p] * rad_to_nm - piston[t1];
            }
            b0 /= (double) M;
            b1 /= (double) M;
            double v_wfs = (double) cube[(size_t) t_wfs_use * npix + p] * rad_to_nm
                           - piston[t_wfs_use];
            buf_wfs[p] = (float) (v_wfs - ((1.0 - u_wfs) * b0 + u_wfs * b1));
        }
        fwrite(buf_dm, sizeof(float), npix, fp);
        fwrite(buf_wfs, sizeof(float), npix, fp);
    }

    free(buf_raw);
    free(buf_dm);
    free(buf_wfs);
    fclose(fp);
}

int main(int argc, char **argv)
{
    if (argc < 7)
    {
        fprintf(stderr,
                "Usage: %s <shm_name> <ref_lambda_nm> <f_truth_hz> <pup_mode> "
                "<M_list_csv> <out_json> [--trace <file>] [--snap <file> <M_csv>] "
                "[--no-piston-rm]\n",
                argv[0]);
        return 2;
    }

    const char  *shm_name      = argv[1];
    const double ref_lambda_nm = strtod(argv[2], NULL);
    const double f_truth_hz    = strtod(argv[3], NULL);
    const char  *pup_mode      = argv[4];
    const char  *m_csv         = argv[5];
    const char  *out_json      = argv[6];

    const char *trace_path = NULL;
    const char *snap_path  = NULL;
    const char *snap_m_csv = NULL;
    int remove_piston      = 1;

    for (int a = 7; a < argc; a++)
    {
        if (strcmp(argv[a], "--trace") == 0 && a + 1 < argc)
        {
            trace_path = argv[++a];
        }
        else if (strcmp(argv[a], "--snap") == 0 && a + 2 < argc)
        {
            snap_path  = argv[++a];
            snap_m_csv = argv[++a];
        }
        else if (strcmp(argv[a], "--no-piston-rm") == 0)
        {
            remove_piston = 0;
        }
    }

    int M_list[MAX_FREQS];
    int n_freqs = parse_int_csv(m_csv, M_list, MAX_FREQS);
    if (n_freqs <= 0)
    {
        fprintf(stderr, "atmturb_eval: empty M_list '%s'\n", m_csv);
        return 2;
    }

    IMAGE im;
    memset(&im, 0, sizeof(im));
    if (ImageStreamIO_openIm(&im, shm_name) != IMAGESTREAMIO_SUCCESS)
    {
        fprintf(stderr, "atmturb_eval: failed to open SHM '%s'\n", shm_name);
        return 1;
    }
    if (im.md->naxis < 3)
    {
        fprintf(stderr, "atmturb_eval: expected 3D SHM cube, got naxis=%d\n", (int) im.md->naxis);
        ImageStreamIO_closeIm(&im);
        return 1;
    }

    const int    nx       = (int) im.md->size[0];
    const int    ny       = (int) im.md->size[1];
    const int    nt       = (int) im.md->size[2];
    const size_t npix     = (size_t) nx * (size_t) ny;
    const float *cube     = im.array.F;
    const double rad2nm   = ref_lambda_nm / (2.0 * M_PI);
    const double dt_s     = 1.0 / f_truth_hz;

    uint8_t *mask = (uint8_t *) calloc(npix, sizeof(uint8_t));
    size_t npup = 0;
    int rep_pup_idx = 0;
    build_pupil_mask(nx, ny, pup_mode, mask, &npup, &rep_pup_idx);

    size_t *pup_indices = (size_t *) malloc(npup * sizeof(size_t));
    size_t k_idx = 0;
    for (size_t p = 0; p < npix; p++)
    {
        if (mask[p])
        {
            pup_indices[k_idx++] = p;
        }
    }

    /* Step 1: Compute per-frame pupil piston and total piston-removed variance */
    double *piston = (double *) calloc((size_t) nt, sizeof(double));
    double total_var_sum = 0.0;

#pragma omp parallel for reduction(+ : total_var_sum) schedule(static)
    for (int t = 0; t < nt; t++)
    {
        const float *fr = cube + (size_t) t * npix;
        double sum = 0.0;
        if (remove_piston)
        {
            for (size_t j = 0; j < npup; j++)
            {
                sum += (double) fr[pup_indices[j]];
            }
            piston[t] = (sum / (double) npup) * rad2nm;
        }
        else
        {
            piston[t] = 0.0;
        }
        const double pist_t = piston[t];
        double v2 = 0.0;
        for (size_t j = 0; j < npup; j++)
        {
            double val = (double) fr[pup_indices[j]] * rad2nm - pist_t;
            v2 += val * val;
        }
        total_var_sum += v2 / (double) npup;
    }
    const double total_opd_rms_nm = sqrt(total_var_sum / (double) nt);

    /* Optional representative pixel time-series dump */
    if (trace_path != NULL && npup > 0)
    {
        FILE *tfp = fopen(trace_path, "wb");
        if (tfp != NULL)
        {
            const size_t p_rep = pup_indices[rep_pup_idx];
            int n_tr = (nt < 4000) ? nt : 4000;
            double *tr = (double *) malloc((size_t) n_tr * sizeof(double));
            for (int t = 0; t < n_tr; t++)
            {
                tr[t] = (double) cube[(size_t) t * npix + p_rep] * rad2nm - piston[t];
            }
            int32_t n32 = (int32_t) n_tr;
            fwrite(&n32, sizeof(int32_t), 1, tfp);
            fwrite(tr, sizeof(double), (size_t) n_tr, tfp);
            free(tr);
            fclose(tfp);
        }
    }

    /* Optional 2D snapshot dump */
    if (snap_path != NULL && snap_m_csv != NULL)
    {
        int snap_Ms[16];
        int n_snap = parse_int_csv(snap_m_csv, snap_Ms, 16);
        if (n_snap > 0)
        {
            write_snapshots(cube, piston, mask, nx, ny, nt, rad2nm, snap_Ms, n_snap, snap_path);
        }
    }

    /* Step 2: Process pupil pixels in cache-line tiled slabs (64 consecutive pixels per pass) */
    freq_accum_t global_acc[MAX_FREQS];
    memset(global_acc, 0, sizeof(global_acc));
    for (int fi = 0; fi < n_freqs; fi++)
    {
        global_acc[fi].M = M_list[fi];
    }

    const size_t tile_sz = 64;
    const size_t n_tiles = (npup + tile_sz - 1) / tile_sz;
    int max_nb = nt / 2 + 4;

#pragma omp parallel
    {
        freq_accum_t local_acc[MAX_FREQS];
        memset(local_acc, 0, sizeof(local_acc));
        for (int fi = 0; fi < n_freqs; fi++)
        {
            local_acc[fi].M = M_list[fi];
        }

        double *slab    = (double *) malloc(tile_sz * (size_t) nt * sizeof(double));
        double *bar_buf = (double *) malloc((size_t) max_nb * sizeof(double));
        double *d_buf   = (double *) malloc((size_t) (max_nb + 2) * sizeof(double));
        double *cp_buf  = (double *) malloc((size_t) (max_nb + 2) * sizeof(double));
        double *rhs_buf = (double *) malloc((size_t) (max_nb + 2) * sizeof(double));

#pragma omp for schedule(static)
        for (size_t tile = 0; tile < n_tiles; tile++)
        {
            const size_t j0  = tile * tile_sz;
            const size_t cnt = (j0 + tile_sz <= npup) ? tile_sz : (npup - j0);
            /* Gather cnt adjacent pixels per frame (sequential within each cache line!) */
            for (int t = 0; t < nt; t++)
            {
                const float *fr     = cube + (size_t) t * npix;
                const double pist_t = piston[t];
                for (size_t c = 0; c < cnt; c++)
                {
                    slab[c * (size_t) nt + (size_t) t] =
                        (double) fr[pup_indices[j0 + c]] * rad2nm - pist_t;
                }
            }
            for (size_t c = 0; c < cnt; c++)
            {
                eval_pixel_all_freqs(slab + c * (size_t) nt, nt, dt_s, M_list, n_freqs,
                                     local_acc, bar_buf, d_buf, cp_buf, rhs_buf);
            }
        }

        free(slab);
        free(bar_buf);
        free(d_buf);
        free(cp_buf);
        free(rhs_buf);

#pragma omp critical
        {
            for (int fi = 0; fi < n_freqs; fi++)
            {
                global_acc[fi].dm_opt_var          += local_acc[fi].dm_opt_var;
                global_acc[fi].dm_mid_var          += local_acc[fi].dm_mid_var;
                global_acc[fi].dm_zoh0_var         += local_acc[fi].dm_zoh0_var;
                global_acc[fi].dm_lag1_var         += local_acc[fi].dm_lag1_var;
                global_acc[fi].dm_lag2_var         += local_acc[fi].dm_lag2_var;
                global_acc[fi].dm_rc60_var         += local_acc[fi].dm_rc60_var;
                global_acc[fi].dm_rc250_var        += local_acc[fi].dm_rc250_var;
                global_acc[fi].dm_rc60_lead_var    += local_acc[fi].dm_rc60_lead_var;
                global_acc[fi].dm_rc250_lead_var   += local_acc[fi].dm_rc250_lead_var;
                global_acc[fi].wfs_lin_var         += local_acc[fi].wfs_lin_var;
                global_acc[fi].wfs_boxmid_var      += local_acc[fi].wfs_boxmid_var;
                global_acc[fi].wfs_inst_lin_var    += local_acc[fi].wfs_inst_lin_var;
                global_acc[fi].wfs_cubic_var       += local_acc[fi].wfs_cubic_var;
                global_acc[fi].wfs_histospline_var += local_acc[fi].wfs_histospline_var;
                for (int b = 0; b < PROFILE_BINS; b++)
                {
                    global_acc[fi].dm_prof[b]  += local_acc[fi].dm_prof[b];
                    global_acc[fi].wfs_prof[b] += local_acc[fi].wfs_prof[b];
                }
            }
        }
    }

    /* Step 3: Write compact JSON summary */
    FILE *jfp = fopen(out_json, "w");
    if (jfp == NULL)
    {
        fprintf(stderr, "atmturb_eval: cannot open '%s' for writing\n", out_json);
        free(piston);
        free(pup_indices);
        free(mask);
        ImageStreamIO_closeIm(&im);
        return 1;
    }

    const double inv_npup = 1.0 / (double) npup;
    fprintf(jfp, "{\n");
    fprintf(jfp, "  \"nx\": %d,\n", nx);
    fprintf(jfp, "  \"ny\": %d,\n", ny);
    fprintf(jfp, "  \"nt\": %d,\n", nt);
    fprintf(jfp, "  \"npup\": %zu,\n", npup);
    fprintf(jfp, "  \"f_truth_hz\": %.6f,\n", f_truth_hz);
    fprintf(jfp, "  \"duration_s\": %.6f,\n", (double) nt * dt_s);
    fprintf(jfp, "  \"piston_removed\": %s,\n", remove_piston ? "true" : "false");
    fprintf(jfp, "  \"total_opd_rms_nm\": %.6f,\n", total_opd_rms_nm);
    fprintf(jfp, "  \"rows\": [\n");
    for (int fi = 0; fi < n_freqs; fi++)
    {
        const freq_accum_t *a = &global_acc[fi];
        double f_hz = f_truth_hz / (double) a->M;
        fprintf(jfp, "    {\n");
        fprintf(jfp, "      \"M\": %d,\n", a->M);
        fprintf(jfp, "      \"freq_hz\": %.6f,\n", f_hz);
        fprintf(jfp, "      \"dm_opt_nm\": %.6f,\n", sqrt(fmax(a->dm_opt_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"dm_mid_nm\": %.6f,\n", sqrt(fmax(a->dm_mid_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"dm_zoh0_nm\": %.6f,\n", sqrt(fmax(a->dm_zoh0_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"dm_lag1_nm\": %.6f,\n", sqrt(fmax(a->dm_lag1_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"dm_lag2_nm\": %.6f,\n", sqrt(fmax(a->dm_lag2_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"dm_rc60_nm\": %.6f,\n", sqrt(fmax(a->dm_rc60_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"dm_rc250_nm\": %.6f,\n", sqrt(fmax(a->dm_rc250_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"dm_rc60_lead_nm\": %.6f,\n",
                sqrt(fmax(a->dm_rc60_lead_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"dm_rc250_lead_nm\": %.6f,\n",
                sqrt(fmax(a->dm_rc250_lead_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"wfs_lin_nm\": %.6f,\n", sqrt(fmax(a->wfs_lin_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"wfs_boxmid_nm\": %.6f,\n",
                sqrt(fmax(a->wfs_boxmid_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"wfs_inst_lin_nm\": %.6f,\n",
                sqrt(fmax(a->wfs_inst_lin_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"wfs_cubic_nm\": %.6f,\n",
                sqrt(fmax(a->wfs_cubic_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"wfs_histospline_nm\": %.6f,\n",
                sqrt(fmax(a->wfs_histospline_var * inv_npup, 0.0)));
        fprintf(jfp, "      \"dm_prof_nm\": [");
        for (int b = 0; b < PROFILE_BINS; b++)
        {
            fprintf(jfp, "%.5f%s", sqrt(fmax(a->dm_prof[b] * inv_npup, 0.0)),
                    (b + 1 < PROFILE_BINS) ? ", " : "");
        }
        fprintf(jfp, "],\n");
        fprintf(jfp, "      \"wfs_prof_nm\": [");
        for (int b = 0; b < PROFILE_BINS; b++)
        {
            fprintf(jfp, "%.5f%s", sqrt(fmax(a->wfs_prof[b] * inv_npup, 0.0)),
                    (b + 1 < PROFILE_BINS) ? ", " : "");
        }
        fprintf(jfp, "]\n");
        fprintf(jfp, "    }%s\n", (fi + 1 < n_freqs) ? "," : "");
    }
    fprintf(jfp, "  ]\n");
    fprintf(jfp, "}\n");
    fclose(jfp);

    free(piston);
    free(pup_indices);
    free(mask);
    ImageStreamIO_closeIm(&im);
    return 0;
}
