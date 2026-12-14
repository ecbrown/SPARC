/* Copyright (C) 2026 Eric Brown */
/**
 * @file    aim_sparc_bridge.h
 * @brief   Optional direct in-process libaim 0.0.1 C17 bridge (AIM_DIRECT=0 by default) for SPARC.
 */

#ifndef SPARC_AIM_BRIDGE_H
#define SPARC_AIM_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief   Run in-process libaim 0.0.1 critical-point search and natural-flow basin
 *          integration on a SPARC real-space electron density grid using tricubic
 *          B-spline interpolation.
 * @return  0 on success, -8 when compiled with AIM_DIRECT=0, or libaim error code.
 */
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
    double *closure_residual_out);

#ifdef __cplusplus
}
#endif

#endif /* SPARC_AIM_BRIDGE_H */
