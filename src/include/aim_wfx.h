/**
 * @file    aim_wfx.h
 * @brief   Standalone AIM-WFX-3.0 / PGA-WFX-2.0 real-space wavefunction/field exporter for SPARC.
 */

#ifndef SPARC_AIM_WFX_H
#define SPARC_AIM_WFX_H

#include <stdint.h>
#include <stdio.h>
#include "isddft.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief   Initialize AIM exporter input defaults on SPARC_INPUT_OBJ.
 */
void sparc_aim_init_defaults(SPARC_INPUT_OBJ *pSPARC_Input);

/**
 * @brief   Broadcast AIM exporter input settings across MPI_COMM_WORLD.
 */
void sparc_aim_bcast_input(SPARC_INPUT_OBJ *pSPARC_Input);

/**
 * @brief   Copy AIM exporter settings from SPARC_INPUT_OBJ to SPARC_OBJ.
 */
void sparc_aim_copy_input(SPARC_OBJ *pSPARC, const SPARC_INPUT_OBJ *pSPARC_Input);

/**
 * @brief   Parse AIM_* keywords from a SPARC .inpt file.
 * @return  1 if the keyword was recognized and parsed, 0 otherwise.
 */
int sparc_aim_read_keyword(const char *key, FILE *input_fp, SPARC_INPUT_OBJ *pSPARC_Input);

/**
 * @brief   Standalone ISO C17 AIM-WFX-3.0 writer for real-space grid DFT fields.
 * @return  0 on success, negative error code on failure.
 */
int32_t sparc_aim_write_wfx_file(
    const char *wfx_path,
    const char *title,
    const char *model_desc,
    const char *xc_name,
    int32_t n_atoms,
    const char *atom_names_16,
    const int32_t *z_atom,
    const double *z_val,
    const double *atom_xyz,
    double n_elec,
    double n_alpha,
    double n_beta,
    int32_t multiplicity,
    double e_tot,
    double e_fermi,
    int32_t bc,
    const int32_t bcs[3],
    int32_t fd_order,
    int32_t nx,
    int32_t ny,
    int32_t nz,
    const double spacing3[3],
    double dV,
    const double lat_vec9[9],
    int64_t n_points,
    const double *mesh_xyz,
    const double *mesh_w,
    const double *rho_tot,
    const double *rho_up,
    const double *rho_dn,
    const double *rho_core,
    int32_t n_spin,
    int32_t n_kpts,
    int32_t n_states,
    const double *mo_occ,
    const double *mo_eig,
    const double *k_weights,
    int32_t is_md,
    int32_t step_idx,
    double time_au);

/**
 * @brief   Post-run hook called after SCF/property evaluation to export AIM-WFX-3.0
 *          (and HDF5 / direct bridge when enabled).
 */
void sparc_aim_post_run_export(SPARC_OBJ *pSPARC);

#ifdef __cplusplus
}
#endif

#endif /* SPARC_AIM_WFX_H */
