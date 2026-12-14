/**
 * @file    aim_h5.h
 * @brief   Canonical 14-group AIM HDF5 (aimh5 1.0.0, libver V110) exporter for SPARC.
 */

#ifndef SPARC_AIM_H5_H
#define SPARC_AIM_H5_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief   Write a canonical 14-group aimh5 1.0.0 HDF5 container (libver V110)
 *          from SPARC real-space grid fields, protected by a recursive pthread mutex.
 * @return  0 on success, -8 if built without HDF5 support, negative on error.
 */
int32_t sparc_aim_write_h5_file(
    const char *h5_path,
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
    int32_t cell_typ,
    int32_t fd_order,
    int32_t nx,
    int32_t ny,
    int32_t nz,
    const double spacing3[3],
    double dV,
    const double lat_vec9[9],
    const double cell_len3[3],
    int64_t n_points,
    const double *mesh_xyz,
    const double *mesh_w,
    const double *rho_tot,
    const double *rho_up,
    const double *rho_dn,
    const double *rho_core,
    int32_t is_spinor,
    int32_t n_spin,
    int32_t n_kpts,
    int32_t n_states,
    const double *mo_occ,
    const double *mo_eig,
    const double *k_weights,
    int32_t is_md,
    int32_t step_idx,
    double time_au);

#ifdef __cplusplus
}
#endif

#endif /* SPARC_AIM_H5_H */
