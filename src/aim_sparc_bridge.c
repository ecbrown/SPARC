/* Copyright (C) 2026 Eric Brown */
/**
 * @file    aim_sparc_bridge.c
 * @brief   Direct in-process libaim 0.0.1 ISO C17 bridge for SPARC real-space grids.
 *          Wires a thread-safe tricubic B-spline aim_density_source callback for
 *          critical-point search and Biegler-Koenig natural-flow basin integration.
 */

#include "aim_sparc_bridge.h"

#ifdef USE_AIM_DIRECT

#include "aim.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct sparc_aim_grid_ctx {
    int32_t nx;
    int32_t ny;
    int32_t nz;
    int32_t bcs[3];
    double spacing[3];
    double origin[3];
    double inv_lat[9];
    const double *rho_grid;
    int32_t n_atoms;
    const double *atom_xyz;
} sparc_aim_grid_ctx;

static void sparc_bspline_weights(double t, double w[4], double dw[4], double d2w[4]) {
    double omt = 1.0 - t;
    double t2 = t * t;
    double omt2 = omt * omt;

    w[0] = (omt2 * omt) / 6.0;
    w[1] = (3.0 * t2 * t - 6.0 * t2 + 4.0) / 6.0;
    w[2] = (-3.0 * t2 * t + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    w[3] = (t2 * t) / 6.0;

    dw[0] = -0.5 * omt2;
    dw[1] = 1.5 * t2 - 2.0 * t;
    dw[2] = -1.5 * t2 + t + 0.5;
    dw[3] = 0.5 * t2;

    d2w[0] = omt;
    d2w[1] = 3.0 * t - 2.0;
    d2w[2] = -3.0 * t + 1.0;
    d2w[3] = t;
}

static int32_t sparc_index_axis(int32_t idx, int32_t n, int32_t is_periodic) {
    if (n <= 1) return 0;
    if (is_periodic) {
        int32_t m = idx % n;
        return (m < 0) ? (m + n) : m;
    }
    if (idx < 0) return 0;
    if (idx >= n) return n - 1;
    return idx;
}

static double sparc_grid_sample(const sparc_aim_grid_ctx *g, int32_t ix, int32_t iy, int32_t iz) {
    int32_t cx = sparc_index_axis(ix, g->nx, g->bcs[0] == 0);
    int32_t cy = sparc_index_axis(iy, g->ny, g->bcs[1] == 0);
    int32_t cz = sparc_index_axis(iz, g->nz, g->bcs[2] == 0);
    size_t idx = (size_t)cx + (size_t)g->nx * ((size_t)cy + (size_t)g->ny * (size_t)cz);
    double val = g->rho_grid[idx];
    return (val > 0.0 && isfinite(val)) ? val : 0.0;
}

static void sparc_eval_interior_bspline(
    const sparc_aim_grid_ctx *g, const double u[3], int32_t deriv_order,
    double *rho_out, double grad_u[3], double hess_u[9]) {
    int32_t i0[3];
    double t[3];
    double w[3][4], dw[3][4], d2w[3][4];
    int32_t n[3] = {g->nx, g->ny, g->nz};

    for (int d = 0; d < 3; ++d) {
        double uc = u[d];
        if (g->bcs[d] == 0) {
            double dn = (double)n[d];
            uc = fmod(uc, dn);
            if (uc < 0.0) uc += dn;
            int32_t idx = (int32_t)floor(uc);
            if (idx >= n[d]) idx -= n[d];
            if (idx < 0) idx = 0;
            i0[d] = idx;
            t[d] = uc - (double)idx;
        } else {
            if (uc < 0.0) uc = 0.0;
            if (uc > (double)(n[d] - 1)) uc = (double)(n[d] - 1);
            int32_t idx = (int32_t)floor(uc);
            if (idx >= n[d] - 1 && n[d] >= 2) idx = n[d] - 2;
            if (idx < 0) idx = 0;
            i0[d] = idx;
            t[d] = uc - (double)idx;
        }
        sparc_bspline_weights(t[d], w[d], dw[d], d2w[d]);
    }

    double val = 0.0;
    double gu[3] = {0.0, 0.0, 0.0};
    double hu[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};

    for (int a = 0; a < 4; ++a) {
        int32_t ix = i0[0] + a - 1;
        double wx = w[0][a], dwx = dw[0][a], d2wx = d2w[0][a];
        for (int b = 0; b < 4; ++b) {
            int32_t iy = i0[1] + b - 1;
            double wy = w[1][b], dwy = dw[1][b], d2wy = d2w[1][b];
            double wxy = wx * wy;
            for (int c = 0; c < 4; ++c) {
                int32_t iz = i0[2] + c - 1;
                double wz = w[2][c], dwz = dw[2][c], d2wz = d2w[2][c];
                double f = sparc_grid_sample(g, ix, iy, iz);
                val += f * wxy * wz;
                if (deriv_order >= 1) {
                    gu[0] += f * dwx * wy * wz;
                    gu[1] += f * wx * dwy * wz;
                    gu[2] += f * wxy * dwz;
                }
                if (deriv_order >= 2) {
                    hu[0][0] += f * d2wx * wy * wz;
                    hu[1][1] += f * wx * d2wy * wz;
                    hu[2][2] += f * wxy * d2wz;
                    hu[0][1] += f * dwx * dwy * wz;
                    hu[0][2] += f * dwx * wy * dwz;
                    hu[1][2] += f * wx * dwy * dwz;
                }
            }
        }
    }

    *rho_out = (val > 1e-300) ? val : 1e-300;
    if (deriv_order >= 1 && grad_u) {
        grad_u[0] = gu[0];
        grad_u[1] = gu[1];
        grad_u[2] = gu[2];
    }
    if (deriv_order >= 2 && hess_u) {
        hu[1][0] = hu[0][1];
        hu[2][0] = hu[0][2];
        hu[2][1] = hu[1][2];
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
                hess_u[3 * p + q] = hu[p][q];
            }
        }
    }
}

static int32_t sparc_aim_density_eval_cb(
    void *user, const double xyz[3], int32_t deriv_order, double *scratch,
    double *rho_out, double grad_out[3], double hess_out[9]) {
    (void)scratch;
    const sparc_aim_grid_ctx *g = (const sparc_aim_grid_ctx *)user;
    if (!g || !xyz || !rho_out || g->nx < 2 || g->ny < 2 || g->nz < 2) {
        return AIM_ERR_ARG;
    }
    if (!isfinite(xyz[0]) || !isfinite(xyz[1]) || !isfinite(xyz[2])) {
        return AIM_ERR_RANGE;
    }

    double dx[3] = {
        xyz[0] - g->origin[0],
        xyz[1] - g->origin[1],
        xyz[2] - g->origin[2],
    };
    double chi[3];
    double u[3];
    for (int a = 0; a < 3; ++a) {
        chi[a] = g->inv_lat[3 * a + 0] * dx[0] +
                 g->inv_lat[3 * a + 1] * dx[1] +
                 g->inv_lat[3 * a + 2] * dx[2];
        u[a] = chi[a] / g->spacing[a];
    }

    double umax[3] = {(double)(g->nx - 1), (double)(g->ny - 1), (double)(g->nz - 1)};
    double uc[3];
    double du[3] = {0.0, 0.0, 0.0};
    int outside = 0;
    for (int a = 0; a < 3; ++a) {
        if (g->bcs[a] == 0) {
            uc[a] = u[a];
        } else if (u[a] < 0.0) {
            uc[a] = 0.0;
            du[a] = u[a];
            outside = 1;
        } else if (u[a] > umax[a]) {
            uc[a] = umax[a];
            du[a] = u[a] - umax[a];
            outside = 1;
        } else {
            uc[a] = u[a];
        }
    }

    double rho_b = 0.0;
    double gu[3] = {0.0, 0.0, 0.0};
    double hu[9] = {0.0};
    sparc_eval_interior_bspline(g, uc, outside ? 0 : deriv_order, &rho_b, gu, hu);

    if (outside) {
        double d2 = 0.0;
        double dv[3];
        for (int a = 0; a < 3; ++a) {
            dv[a] = du[a] * g->spacing[a];
            d2 += dv[a] * dv[a];
        }
        const double eps2 = 0.25;
        const double kappa = 2.0;
        double s = sqrt(d2 + eps2);
        double s0 = sqrt(eps2);
        double rho_val = rho_b * exp(-kappa * (s - s0));
        if (rho_val < 1e-300) rho_val = 1e-300;
        *rho_out = rho_val;

        if (deriv_order >= 1 && grad_out) {
            double g_chi[3];
            for (int a = 0; a < 3; ++a) {
                g_chi[a] = -kappa * rho_val * (dv[a] / s);
            }
            for (int i = 0; i < 3; ++i) {
                grad_out[i] = g->inv_lat[0 * 3 + i] * g_chi[0] +
                              g->inv_lat[1 * 3 + i] * g_chi[1] +
                              g->inv_lat[2 * 3 + i] * g_chi[2];
            }
        }
        if (deriv_order >= 2 && hess_out) {
            double h_chi[3][3];
            double s2 = s * s;
            double s3 = s2 * s;
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    double d_ab = (a == b) ? 1.0 : 0.0;
                    double term = (kappa * kappa) * (dv[a] * dv[b]) / s2 -
                                  kappa * (d_ab / s - (dv[a] * dv[b]) / s3);
                    h_chi[a][b] = rho_val * term;
                }
            }
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    double sum = 0.0;
                    for (int a = 0; a < 3; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            sum += g->inv_lat[3 * a + i] * h_chi[a][b] * g->inv_lat[3 * b + j];
                        }
                    }
                    hess_out[3 * i + j] = sum;
                }
            }
        }
        return AIM_OK;
    }

    *rho_out = rho_b;
    if (deriv_order >= 1 && grad_out) {
        double g_chi[3];
        for (int a = 0; a < 3; ++a) {
            g_chi[a] = gu[a] / g->spacing[a];
        }
        for (int i = 0; i < 3; ++i) {
            grad_out[i] = g->inv_lat[0 * 3 + i] * g_chi[0] +
                          g->inv_lat[1 * 3 + i] * g_chi[1] +
                          g->inv_lat[2 * 3 + i] * g_chi[2];
        }
    }
    if (deriv_order >= 2 && hess_out) {
        double h_chi[3][3];
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                h_chi[a][b] = hu[3 * a + b] / (g->spacing[a] * g->spacing[b]);
            }
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double sum = 0.0;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        sum += g->inv_lat[3 * a + i] * h_chi[a][b] * g->inv_lat[3 * b + j];
                    }
                }
                hess_out[3 * i + j] = sum;
            }
        }
    }
    return AIM_OK;
}

int32_t sparc_aim_run_direct(
    int32_t nx,
    int32_t ny,
    int32_t nz,
    const int32_t bcs[3],
    const double spacing[3],
    const double origin[3],
    const double inv_lat[9],
    const double *rho_grid,
    int32_t n_atoms,
    const double *atom_xyz,
    double cp_rho_floor,
    int32_t n_threads,
    int32_t *n_cps_out,
    int32_t *euler_out,
    int32_t *nbrc_out4,
    int32_t *n_basins_out,
    double *basin_N_out,
    double *basin_q_out,
    double *sum_N_out,
    double *closure_residual_out) {
    if (n_cps_out) *n_cps_out = 0;
    if (euler_out) *euler_out = 0;
    if (nbrc_out4) memset(nbrc_out4, 0, 4u * sizeof(int32_t));
    if (n_basins_out) *n_basins_out = 0;
    if (sum_N_out) *sum_N_out = 0.0;
    if (closure_residual_out) *closure_residual_out = 0.0;

    if (!bcs || !spacing || !origin || !inv_lat || !rho_grid || !atom_xyz ||
        nx < 2 || ny < 2 || nz < 2 || n_atoms < 1) {
        return AIM_ERR_ARG;
    }

    sparc_aim_grid_ctx gctx;
    gctx.nx = nx;
    gctx.ny = ny;
    gctx.nz = nz;
    memcpy(gctx.bcs, bcs, 3u * sizeof(int32_t));
    memcpy(gctx.spacing, spacing, 3u * sizeof(double));
    memcpy(gctx.origin, origin, 3u * sizeof(double));
    memcpy(gctx.inv_lat, inv_lat, 9u * sizeof(double));
    gctx.rho_grid = rho_grid;
    gctx.n_atoms = n_atoms;
    gctx.atom_xyz = atom_xyz;

    aim_density_source src;
    memset(&src, 0, sizeof(src));
    src.eval = sparc_aim_density_eval_cb;
    src.user = &gctx;
    src.n_scratch = 0;
    src.n_centers = n_atoms;
    src.center_xyz = atom_xyz;

    aim_ctx *ctx = aim_ctx_create(AIM_EXEC_OSTHREAD, n_threads);
    if (!ctx) return AIM_ERR_NOMEM;

    aim_cp_search_options cp_opt;
    memset(&cp_opt, 0, sizeof(cp_opt));
    if (cp_rho_floor > 0.0) {
        cp_opt.rho_floor = cp_rho_floor;
    }

    int32_t max_cps = 64 * n_atoms + 256;
    aim_cp *cps = (aim_cp *)calloc((size_t)max_cps, sizeof(aim_cp));
    int32_t max_basins = n_atoms + 32;
    aim_basin_flow_result *basins =
        (aim_basin_flow_result *)calloc((size_t)max_basins, sizeof(aim_basin_flow_result));
    if (!cps || !basins) {
        free(cps);
        free(basins);
        aim_ctx_destroy(ctx);
        return AIM_ERR_NOMEM;
    }

    aim_cp_search_report cp_rep;
    memset(&cp_rep, 0, sizeof(cp_rep));
    int32_t rc_cp = aim_search_critical_points_source(ctx, &src, &cp_opt, max_cps, cps, &cp_rep);
    if (n_cps_out) *n_cps_out = cp_rep.n_found;
    if (euler_out) *euler_out = cp_rep.euler;
    if (nbrc_out4) memcpy(nbrc_out4, cp_rep.counts_nbrc, 4u * sizeof(int32_t));

    aim_basin_flow_options flow_opt;
    memset(&flow_opt, 0, sizeof(flow_opt));
    aim_density_basins_report db_rep;
    memset(&db_rep, 0, sizeof(db_rep));
    int32_t rc_bas = aim_integrate_density_basins_flow_source(
        ctx, &src, &cp_opt, &flow_opt, max_basins, basins, &db_rep);

    if (n_basins_out) *n_basins_out = db_rep.n_basins;
    if (sum_N_out) *sum_N_out = db_rep.sum_N;
    if (closure_residual_out) *closure_residual_out = db_rep.closure_residual;
    for (int32_t i = 0; i < db_rep.n_basins && i < n_atoms; ++i) {
        if (basin_N_out) basin_N_out[i] = basins[i].N;
        if (basin_q_out) basin_q_out[i] = basins[i].q;
    }

    free(cps);
    free(basins);
    aim_ctx_destroy(ctx);
    if (rc_bas != AIM_OK) return rc_bas;
    return rc_cp;
}

#else

int32_t sparc_aim_run_direct(
    int32_t nx, int32_t ny, int32_t nz, const int32_t bcs[3], const double spacing[3],
    const double origin[3], const double inv_lat[9], const double *rho_grid, int32_t n_atoms,
    const double *atom_xyz, double cp_rho_floor, int32_t n_threads, int32_t *n_cps_out,
    int32_t *euler_out, int32_t *nbrc_out4, int32_t *n_basins_out, double *basin_N_out,
    double *basin_q_out, double *sum_N_out, double *closure_residual_out) {
    (void)nx; (void)ny; (void)nz; (void)bcs; (void)spacing; (void)origin; (void)inv_lat;
    (void)rho_grid; (void)n_atoms; (void)atom_xyz; (void)cp_rho_floor; (void)n_threads;
    (void)n_cps_out; (void)euler_out; (void)nbrc_out4; (void)n_basins_out;
    (void)basin_N_out; (void)basin_q_out; (void)sum_N_out; (void)closure_residual_out;
    return -8;
}

#endif
