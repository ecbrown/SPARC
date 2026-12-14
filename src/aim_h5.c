/**
 * @file    aim_h5.c
 * @brief   Standalone ISO C17 canonical 14-group AIM HDF5 (aimh5 1.0.0, libver V110)
 *          real-space density, pseudopotential/NLCC, and MD trajectory exporter for SPARC.
 */

#define _POSIX_C_SOURCE 200809L

#include "aim_h5.h"

#ifdef USE_AIM_H5

#include <hdf5.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static pthread_once_t g_sparc_aim_h5_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_sparc_aim_h5_mu;
static int g_sparc_aim_h5_mu_ready = 0;

static void sparc_aim_h5_init_mu(void) {
    pthread_mutexattr_t attr;
    if (pthread_mutexattr_init(&attr) == 0) {
        (void)pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
        if (pthread_mutex_init(&g_sparc_aim_h5_mu, &attr) == 0) {
            g_sparc_aim_h5_mu_ready = 1;
        }
        (void)pthread_mutexattr_destroy(&attr);
    }
}

static void sparc_aim_h5_lock(void) {
    (void)pthread_once(&g_sparc_aim_h5_once, sparc_aim_h5_init_mu);
    if (g_sparc_aim_h5_mu_ready) {
        (void)pthread_mutex_lock(&g_sparc_aim_h5_mu);
    }
}

static void sparc_aim_h5_unlock(void) {
    if (g_sparc_aim_h5_mu_ready) {
        (void)pthread_mutex_unlock(&g_sparc_aim_h5_mu);
    }
}

static hid_t sparc_h5_make_gcpl(void) {
    hid_t gcpl = H5Pcreate(H5P_GROUP_CREATE);
    if (gcpl >= 0) {
        (void)H5Pset_link_creation_order(gcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
        (void)H5Pset_attr_creation_order(gcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
    }
    return gcpl;
}

static hid_t sparc_h5_group_create(hid_t parent, const char *name) {
    hid_t gcpl = sparc_h5_make_gcpl();
    hid_t gid = H5Gcreate2(parent, name, H5P_DEFAULT, gcpl >= 0 ? gcpl : H5P_DEFAULT, H5P_DEFAULT);
    if (gcpl >= 0) (void)H5Pclose(gcpl);
    return gid;
}

static hid_t sparc_h5_group_open_or_create(hid_t parent, const char *name) {
    if (H5Lexists(parent, name, H5P_DEFAULT) > 0) {
        return H5Gopen2(parent, name, H5P_DEFAULT);
    }
    return sparc_h5_group_create(parent, name);
}

static hid_t sparc_h5_make_str_type(size_t len_with_nul) {
    hid_t tid = H5Tcopy(H5T_C_S1);
    if (tid < 0) return -1;
    if (H5Tset_size(tid, len_with_nul > 0u ? len_with_nul : 1u) < 0 ||
        H5Tset_strpad(tid, H5T_STR_NULLTERM) < 0 ||
        H5Tset_cset(tid, H5T_CSET_UTF8) < 0) {
        (void)H5Tclose(tid);
        return -1;
    }
    return tid;
}

static int sparc_h5_put_str_attr(hid_t loc, const char *name, const char *val) {
    const char *s = val ? val : "";
    hid_t tid = sparc_h5_make_str_type(strlen(s) + 1u);
    hid_t sid = H5Screate(H5S_SCALAR);
    hid_t aid = -1;
    int ok = 0;
    if (H5Aexists(loc, name) > 0) (void)H5Adelete(loc, name);
    if (tid >= 0 && sid >= 0) {
        aid = H5Acreate2(loc, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT);
        if (aid >= 0 && H5Awrite(aid, tid, s) >= 0) ok = 1;
    }
    if (aid >= 0) (void)H5Aclose(aid);
    if (sid >= 0) (void)H5Sclose(sid);
    if (tid >= 0) (void)H5Tclose(tid);
    return ok;
}

static int sparc_h5_put_i32_attr(hid_t loc, const char *name, int32_t val) {
    hid_t sid = H5Screate(H5S_SCALAR);
    hid_t aid = -1;
    int ok = 0;
    if (H5Aexists(loc, name) > 0) (void)H5Adelete(loc, name);
    if (sid >= 0) {
        aid = H5Acreate2(loc, name, H5T_NATIVE_INT32, sid, H5P_DEFAULT, H5P_DEFAULT);
        if (aid >= 0 && H5Awrite(aid, H5T_NATIVE_INT32, &val) >= 0) ok = 1;
    }
    if (aid >= 0) (void)H5Aclose(aid);
    if (sid >= 0) (void)H5Sclose(sid);
    return ok;
}

static void sparc_h5_unlink_if_exists(hid_t parent, const char *name) {
    if (H5Lexists(parent, name, H5P_DEFAULT) > 0) {
        (void)H5Ldelete(parent, name, H5P_DEFAULT);
    }
}

static int sparc_h5_put_str_scalar(hid_t parent, const char *name, const char *val) {
    const char *s = val ? val : "";
    hid_t tid = sparc_h5_make_str_type(strlen(s) + 1u);
    hid_t sid = H5Screate(H5S_SCALAR);
    hid_t did = -1;
    int ok = 0;
    sparc_h5_unlink_if_exists(parent, name);
    if (tid >= 0 && sid >= 0) {
        did = H5Dcreate2(parent, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0 && H5Dwrite(did, tid, H5S_ALL, H5S_ALL, H5P_DEFAULT, s) >= 0) ok = 1;
    }
    if (did >= 0) (void)H5Dclose(did);
    if (sid >= 0) (void)H5Sclose(sid);
    if (tid >= 0) (void)H5Tclose(tid);
    return ok;
}

static int sparc_h5_put_str_arr(hid_t parent, const char *name, size_t n, size_t stride, const char *buf) {
    hsize_t dims[1] = {(hsize_t)n};
    hid_t tid = sparc_h5_make_str_type(stride);
    hid_t sid = H5Screate_simple(1, dims, NULL);
    hid_t did = -1;
    int ok = 0;
    sparc_h5_unlink_if_exists(parent, name);
    if (tid >= 0 && sid >= 0) {
        did = H5Dcreate2(parent, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0 && (n == 0u || H5Dwrite(did, tid, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) >= 0)) ok = 1;
    }
    if (did >= 0) (void)H5Dclose(did);
    if (sid >= 0) (void)H5Sclose(sid);
    if (tid >= 0) (void)H5Tclose(tid);
    return ok;
}

static int sparc_h5_put_i32_scalar(hid_t parent, const char *name, int32_t val) {
    hid_t sid = H5Screate(H5S_SCALAR);
    hid_t did = -1;
    int ok = 0;
    sparc_h5_unlink_if_exists(parent, name);
    if (sid >= 0) {
        did = H5Dcreate2(parent, name, H5T_NATIVE_INT32, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0 && H5Dwrite(did, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val) >= 0) ok = 1;
    }
    if (did >= 0) (void)H5Dclose(did);
    if (sid >= 0) (void)H5Sclose(sid);
    return ok;
}

static int sparc_h5_put_i64_scalar(hid_t parent, const char *name, int64_t val) {
    hid_t sid = H5Screate(H5S_SCALAR);
    hid_t did = -1;
    int ok = 0;
    sparc_h5_unlink_if_exists(parent, name);
    if (sid >= 0) {
        did = H5Dcreate2(parent, name, H5T_NATIVE_INT64, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0 && H5Dwrite(did, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val) >= 0) ok = 1;
    }
    if (did >= 0) (void)H5Dclose(did);
    if (sid >= 0) (void)H5Sclose(sid);
    return ok;
}

static int sparc_h5_put_f64_scalar(hid_t parent, const char *name, double val) {
    hid_t sid = H5Screate(H5S_SCALAR);
    hid_t did = -1;
    int ok = 0;
    sparc_h5_unlink_if_exists(parent, name);
    if (sid >= 0) {
        did = H5Dcreate2(parent, name, H5T_NATIVE_DOUBLE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0 && H5Dwrite(did, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val) >= 0) ok = 1;
    }
    if (did >= 0) (void)H5Dclose(did);
    if (sid >= 0) (void)H5Sclose(sid);
    return ok;
}

static int sparc_h5_put_i32_arr(hid_t parent, const char *name, int rank, const hsize_t *dims, const int32_t *data) {
    hid_t sid = H5Screate_simple(rank, dims, NULL);
    hid_t did = -1;
    int ok = 0;
    sparc_h5_unlink_if_exists(parent, name);
    if (sid >= 0) {
        did = H5Dcreate2(parent, name, H5T_NATIVE_INT32, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0 && H5Dwrite(did, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) >= 0) ok = 1;
    }
    if (did >= 0) (void)H5Dclose(did);
    if (sid >= 0) (void)H5Sclose(sid);
    return ok;
}

static int sparc_h5_put_f64_arr(hid_t parent, const char *name, int rank, const hsize_t *dims, const double *data) {
    hid_t sid = H5Screate_simple(rank, dims, NULL);
    hid_t did = -1;
    int ok = 0;
    sparc_h5_unlink_if_exists(parent, name);
    if (sid >= 0) {
        did = H5Dcreate2(parent, name, H5T_NATIVE_DOUBLE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0 && H5Dwrite(did, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) >= 0) ok = 1;
    }
    if (did >= 0) (void)H5Dclose(did);
    if (sid >= 0) (void)H5Sclose(sid);
    return ok;
}

static int sparc_h5_read_i32_scalar(hid_t parent, const char *name, int32_t *out) {
    if (H5Lexists(parent, name, H5P_DEFAULT) <= 0) return 0;
    hid_t did = H5Dopen2(parent, name, H5P_DEFAULT);
    if (did < 0) return 0;
    herr_t st = H5Dread(did, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, out);
    (void)H5Dclose(did);
    return st >= 0;
}

static int32_t sparc_h5_periodic_dim(int32_t bc, const int32_t bcs[3]) {
    if (bcs[0] >= 0 && bcs[1] >= 0 && bcs[2] >= 0) {
        return (bcs[0] == 0 ? 1 : 0) + (bcs[1] == 0 ? 1 : 0) + (bcs[2] == 0 ? 1 : 0);
    }
    if (bc == 2) return 3;
    if (bc == 3) return 2;
    if (bc == 4) return 1;
    return 0;
}

static int sparc_h5_write_fields_payload(
    hid_t g_fields, int64_t n_points, const double *rho_tot,
    const double *rho_up, const double *rho_dn, const double *rho_core,
    int32_t is_md, int32_t step_idx, double time_au) {
    hsize_t d1[1] = {(hsize_t)(n_points > 0 ? n_points : 1)};
    int ok = sparc_h5_put_i32_scalar(g_fields, "has_ext_field_frame", is_md ? 1 : 0) &&
             sparc_h5_put_i32_scalar(g_fields, "iter_index", step_idx) &&
             sparc_h5_put_f64_scalar(g_fields, "time_au", time_au) &&
             sparc_h5_put_i32_scalar(g_fields, "has_nlcc_core_density", rho_core ? 1 : 0) &&
             sparc_h5_put_i32_scalar(g_fields, "has_spin_densities", (rho_up && rho_dn) ? 1 : 0);
    if (ok && n_points > 0 && rho_tot) {
        ok = sparc_h5_put_f64_arr(g_fields, "real_space_density_au", 1, d1, rho_tot);
    }
    if (ok && n_points > 0 && rho_up && rho_dn) {
        ok = sparc_h5_put_f64_arr(g_fields, "real_space_spin_up_au", 1, d1, rho_up) &&
             sparc_h5_put_f64_arr(g_fields, "real_space_spin_down_au", 1, d1, rho_dn);
    }
    if (ok && n_points > 0 && rho_core) {
        ok = sparc_h5_put_f64_arr(g_fields, "real_space_nlcc_core_au", 1, d1, rho_core);
    }
    return ok;
}

static int sparc_h5_write_traj_frame(
    hid_t g_traj, int32_t frame_idx, int32_t step_idx, double time_au,
    int32_t n_atoms, const double *atom_xyz, int64_t n_points, const double *rho_tot) {
    char fname[64];
    snprintf(fname, sizeof(fname), "frame_%06d", (int)frame_idx);
    sparc_h5_unlink_if_exists(g_traj, fname);
    hid_t gf = sparc_h5_group_create(g_traj, fname);
    if (gf < 0) return 0;

    hsize_t dc[2] = {(hsize_t)(n_atoms > 0 ? n_atoms : 1), 3};
    hsize_t d1[1] = {(hsize_t)(n_points > 0 ? n_points : 1)};
    int ok = sparc_h5_put_i32_scalar(gf, "frame_index", frame_idx) &&
             sparc_h5_put_i32_scalar(gf, "time_step_index", step_idx) &&
             sparc_h5_put_f64_scalar(gf, "time_au", time_au) &&
             sparc_h5_put_str_scalar(gf, "time_units", "AU") &&
             sparc_h5_put_f64_arr(gf, "coordinates_bohr", 2, dc, atom_xyz) &&
             sparc_h5_put_f64_arr(gf, "real_space_density_au", 1, d1, rho_tot);
    (void)H5Gclose(gf);
    return ok;
}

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
    double time_au) {
    if (!h5_path || !*h5_path || n_atoms < 1 || n_points < 1 || !z_atom || !z_val ||
        !atom_xyz || !mesh_xyz || !mesh_w || !rho_tot || !spacing3 || !bcs || !lat_vec9 || !cell_len3) {
        return -1;
    }

    const char *title_s = (title && *title) ? title : "SPARC Real-Space State";
    const char *model_s = (model_desc && *model_desc) ? model_desc : "Kohn-Sham DFT (real-space FD)";
    const char *xc_s = (xc_name && *xc_name) ? xc_name : "UNKNOWN";

    double *z_tot_f = (double *)calloc((size_t)n_atoms, sizeof(double));
    double *z_core = (double *)calloc((size_t)n_atoms, sizeof(double));
    char *nuc_names = (char *)calloc((size_t)n_atoms, 16u);
    if (!z_tot_f || !z_core || !nuc_names) {
        free(z_tot_f);
        free(z_core);
        free(nuc_names);
        return -2;
    }

    double core_nelec = 0.0;
    double sum_zval = 0.0;
    int32_t n_edf = 0;
    for (int32_t a = 0; a < n_atoms; ++a) {
        double zt = (double)z_atom[a];
        double zc = zt - z_val[a];
        if (zc < 0.0) zc = 0.0;
        z_tot_f[a] = zt;
        z_core[a] = zc;
        core_nelec += zc;
        sum_zval += z_val[a];
        if (zc > 0.5) ++n_edf;
        if (atom_names_16 && atom_names_16[(size_t)a * 16u] != '\0') {
            memcpy(nuc_names + (size_t)a * 16u, atom_names_16 + (size_t)a * 16u, 15u);
            nuc_names[(size_t)a * 16u + 15u] = '\0';
        } else {
            snprintf(nuc_names + (size_t)a * 16u, 16u, "X%d", (int)(a + 1));
        }
    }
    double net_chg = sum_zval - n_elec;

    int32_t *edf_atom0 = (n_edf > 0) ? (int32_t *)calloc((size_t)n_edf, sizeof(int32_t)) : NULL;
    int32_t *edf_l0 = (n_edf > 0) ? (int32_t *)calloc((size_t)n_edf, sizeof(int32_t)) : NULL;
    double *edf_exp = (n_edf > 0) ? (double *)calloc((size_t)n_edf, sizeof(double)) : NULL;
    double *edf_coeff = (n_edf > 0) ? (double *)calloc((size_t)n_edf, sizeof(double)) : NULL;
    if (n_edf > 0 && (!edf_atom0 || !edf_l0 || !edf_exp || !edf_coeff)) {
        free(z_tot_f); free(z_core); free(nuc_names);
        free(edf_atom0); free(edf_l0); free(edf_exp); free(edf_coeff);
        return -2;
    }
    if (n_edf > 0) {
        int32_t idx = 0;
        for (int32_t a = 0; a < n_atoms; ++a) {
            if (z_core[a] > 0.5) {
                double zt = z_tot_f[a];
                double alpha_edf = (zt * zt > 1.0) ? (zt * zt) : 1.0;
                edf_atom0[idx] = a;
                edf_l0[idx] = 0;
                edf_exp[idx] = alpha_edf;
                edf_coeff[idx] = z_core[a] * pow(alpha_edf / M_PI, 1.5);
                ++idx;
            }
        }
    }

    sparc_aim_h5_lock();

    H5E_auto2_t old_func = NULL;
    void *old_data = NULL;
    (void)H5Eget_auto2(H5E_DEFAULT, &old_func, &old_data);
    (void)H5Eset_auto2(H5E_DEFAULT, NULL, NULL);

    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    if (fapl >= 0) {
        (void)H5Pset_libver_bounds(fapl, H5F_LIBVER_V110, H5F_LIBVER_V110);
        (void)H5Pset_fclose_degree(fapl, H5F_CLOSE_STRONG);
    }

    if (is_md && step_idx > 0 && access(h5_path, F_OK) == 0 && H5Fis_accessible(h5_path, fapl) > 0) {
        hid_t fid = H5Fopen(h5_path, H5F_ACC_RDWR, fapl);
        if (fapl >= 0) (void)H5Pclose(fapl);
        int ok = (fid >= 0);
        if (ok) {
            hid_t g_geom = sparc_h5_group_open_or_create(fid, "geometry");
            hid_t g_fields = sparc_h5_group_open_or_create(fid, "fields");
            hid_t g_traj = sparc_h5_group_open_or_create(fid, "trajectory");
            if (g_geom < 0 || g_fields < 0 || g_traj < 0) ok = 0;
            if (ok) {
                hsize_t dc[2] = {(hsize_t)n_atoms, 3};
                ok = sparc_h5_put_f64_arr(g_geom, "coordinates_bohr", 2, dc, atom_xyz) &&
                     sparc_h5_write_fields_payload(
                         g_fields, n_points, rho_tot, rho_up, rho_dn, rho_core, is_md, step_idx, time_au);
            }
            if (ok) {
                int32_t prev_n = 0;
                (void)sparc_h5_read_i32_scalar(g_traj, "n_frames", &prev_n);
                if (prev_n < 0) prev_n = 0;
                ok = sparc_h5_write_traj_frame(
                         g_traj, prev_n, step_idx, time_au, n_atoms, atom_xyz, n_points, rho_tot) &&
                     sparc_h5_put_i32_scalar(g_traj, "n_frames", prev_n + 1);
            }
            if (g_traj >= 0) (void)H5Gclose(g_traj);
            if (g_fields >= 0) (void)H5Gclose(g_fields);
            if (g_geom >= 0) (void)H5Gclose(g_geom);
            if (H5Fclose(fid) < 0) ok = 0;
        }
        (void)H5Eset_auto2(H5E_DEFAULT, old_func, old_data);
        sparc_aim_h5_unlock();
        free(z_tot_f); free(z_core); free(nuc_names);
        free(edf_atom0); free(edf_l0); free(edf_exp); free(edf_coeff);
        return ok ? 0 : -5;
    }

    size_t path_len = strlen(h5_path);
    char *tmp_path = (char *)malloc(path_len + 48u);
    if (!tmp_path) {
        if (fapl >= 0) (void)H5Pclose(fapl);
        (void)H5Eset_auto2(H5E_DEFAULT, old_func, old_data);
        sparc_aim_h5_unlock();
        free(z_tot_f); free(z_core); free(nuc_names);
        free(edf_atom0); free(edf_l0); free(edf_exp); free(edf_coeff);
        return -2;
    }
    snprintf(tmp_path, path_len + 48u, "%s.tmp.%ld", h5_path, (long)getpid());

    hid_t fcpl = H5Pcreate(H5P_FILE_CREATE);
    if (fcpl >= 0) {
        (void)H5Pset_link_creation_order(fcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
        (void)H5Pset_attr_creation_order(fcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
    }

    hid_t fid = (fcpl >= 0 && fapl >= 0) ? H5Fcreate(tmp_path, H5F_ACC_TRUNC, fcpl, fapl) : -1;
    if (fcpl >= 0) (void)H5Pclose(fcpl);
    if (fapl >= 0) (void)H5Pclose(fapl);

    int ok = (fid >= 0);
    if (ok) {
        ok = sparc_h5_put_i32_attr(fid, "index_base", 0) &&
             sparc_h5_put_str_attr(fid, "format", "aimh5") &&
             sparc_h5_put_str_attr(fid, "format_name", "AIM HDF5") &&
             sparc_h5_put_str_attr(fid, "format_version", "1.0.0") &&
             sparc_h5_put_str_attr(fid, "container_kind", "single_molecule") &&
             sparc_h5_put_str_attr(fid, "units", "hartree_atomic_units") &&
             sparc_h5_put_str_attr(fid, "producer", "SPARC") &&
             sparc_h5_put_str_attr(fid, "source_format", "AIM-WFX-3.0") &&
             sparc_h5_put_str_attr(fid, "title", title_s);
    }

    /* Canonical 14 groups of aimh5 v1.0 */
    hid_t g_geom   = ok ? sparc_h5_group_create(fid, "geometry") : -1;
    hid_t g_sys    = ok ? sparc_h5_group_create(fid, "system") : -1;
    hid_t g_basis  = ok ? sparc_h5_group_create(fid, "basis") : -1;
    hid_t g_orb    = ok ? sparc_h5_group_create(fid, "orbitals") : -1;
    hid_t g_rdm    = ok ? sparc_h5_group_create(fid, "rdm") : -1;
    hid_t g_fields = ok ? sparc_h5_group_create(fid, "fields") : -1;
    hid_t g_mc     = ok ? sparc_h5_group_create(fid, "multicomponent") : -1;
    hid_t g_int    = ok ? sparc_h5_group_create(fid, "integrals") : -1;
    hid_t g_approx = ok ? sparc_h5_group_create(fid, "approx_density") : -1;
    hid_t g_aim    = ok ? sparc_h5_group_create(fid, "aim") : -1;
    hid_t g_meta   = ok ? sparc_h5_group_create(fid, "metadata") : -1;
    hid_t g_traj   = ok ? sparc_h5_group_create(fid, "trajectory") : -1;
    hid_t g_resp   = ok ? sparc_h5_group_create(fid, "response") : -1;
    hid_t g_pass   = ok ? sparc_h5_group_create(fid, "wfx_passthrough") : -1;

    if (g_geom < 0 || g_sys < 0 || g_basis < 0 || g_orb < 0 || g_rdm < 0 || g_fields < 0 ||
        g_mc < 0 || g_int < 0 || g_approx < 0 || g_aim < 0 || g_meta < 0 || g_traj < 0 ||
        g_resp < 0 || g_pass < 0) {
        ok = 0;
    }

    if (ok) {
        hsize_t da[1] = {(hsize_t)n_atoms};
        hsize_t dc[2] = {(hsize_t)n_atoms, 3};
        hsize_t dl[2] = {3, 3};
        hsize_t d3[1] = {3};
        ok = sparc_h5_put_i32_scalar(g_geom, "n_atoms", n_atoms) &&
             sparc_h5_put_f64_arr(g_geom, "atomic_numbers", 1, da, z_tot_f) &&
             sparc_h5_put_f64_arr(g_geom, "nuclear_charges", 1, da, z_val) &&
             sparc_h5_put_f64_arr(g_geom, "core_charges", 1, da, z_core) &&
             sparc_h5_put_f64_arr(g_geom, "coordinates_bohr", 2, dc, atom_xyz) &&
             sparc_h5_put_str_arr(g_geom, "nuclear_names", (size_t)n_atoms, 16u, nuc_names) &&
             sparc_h5_put_f64_arr(g_geom, "lattice_vectors_bohr", 2, dl, lat_vec9) &&
             sparc_h5_put_f64_arr(g_geom, "cell_lengths_bohr", 1, d3, cell_len3) &&
             sparc_h5_put_i32_arr(g_geom, "boundary_conditions", 1, d3, bcs) &&
             sparc_h5_put_i32_scalar(g_geom, "cell_type", cell_typ);
    }

    if (ok) {
        const char *prov = (core_nelec > 0.5) ? "PSEUDO_VALENCE_ONLY" : "ALL_ELECTRON_VALENCE";
        ok = sparc_h5_put_str_scalar(g_sys, "title", title_s) &&
             sparc_h5_put_str_scalar(g_sys, "keywords", is_md ? "REALSPACE FD-DFT MD" : "REALSPACE FD-DFT") &&
             sparc_h5_put_str_scalar(g_sys, "model", model_s) &&
             sparc_h5_put_str_scalar(g_sys, "representation", "real_space_grid") &&
             sparc_h5_put_str_scalar(g_sys, "density_provenance", prov) &&
             sparc_h5_put_f64_scalar(g_sys, "net_charge", net_chg) &&
             sparc_h5_put_f64_scalar(g_sys, "n_electrons", n_elec) &&
             sparc_h5_put_f64_scalar(g_sys, "n_core_electrons", core_nelec) &&
             sparc_h5_put_i32_scalar(g_sys, "n_alpha_electrons", (int32_t)llround(n_alpha)) &&
             sparc_h5_put_i32_scalar(g_sys, "n_beta_electrons", (int32_t)llround(n_beta)) &&
             sparc_h5_put_i32_scalar(g_sys, "multiplicity", multiplicity > 0 ? multiplicity : 1) &&
             sparc_h5_put_f64_scalar(g_sys, "energy_hartree", e_tot) &&
             sparc_h5_put_f64_scalar(g_sys, "fermi_energy_hartree", e_fermi) &&
             sparc_h5_put_i32_scalar(g_sys, "is_four_component", 0) &&
             sparc_h5_put_i32_scalar(g_sys, "is_spinor", is_spinor ? 1 : 0) &&
             sparc_h5_put_i32_scalar(g_sys, "is_spin_free", is_spinor ? 0 : 1) &&
             sparc_h5_put_i32_scalar(g_sys, "has_nlcc", rho_core ? 1 : 0) &&
             sparc_h5_put_str_scalar(g_sys, "aim_extended_wfx_version", "AIM-WFX-3.0  SPARC") &&
             sparc_h5_put_i32_scalar(g_sys, "pair_density_unavailable", 1);
    }

    if (ok) {
        ok = sparc_h5_put_str_scalar(g_basis, "representation", "real_space_grid");
        hid_t grs = ok ? sparc_h5_group_create(g_basis, "electronic_real_space") : -1;
        if (grs < 0) ok = 0;
        if (ok) {
            int32_t pdim = sparc_h5_periodic_dim(bc, bcs);
            int32_t gshape[3] = {nx, ny, nz};
            hsize_t d3[1] = {3};
            hsize_t dm[2] = {(hsize_t)n_points, 3};
            hsize_t dw[1] = {(hsize_t)n_points};
            ok = sparc_h5_put_i32_scalar(grs, "dim", 3) &&
                 sparc_h5_put_i32_scalar(grs, "periodic_dim", pdim) &&
                 sparc_h5_put_i32_scalar(grs, "fd_order", fd_order) &&
                 sparc_h5_put_i32_arr(grs, "grid_shape", 1, d3, gshape) &&
                 sparc_h5_put_i64_scalar(grs, "n_points", n_points) &&
                 sparc_h5_put_f64_arr(grs, "spacing_bohr", 1, d3, spacing3) &&
                 sparc_h5_put_f64_scalar(grs, "volume_element", dV) &&
                 sparc_h5_put_f64_arr(grs, "mesh_coordinates_bohr", 2, dm, mesh_xyz) &&
                 sparc_h5_put_f64_arr(grs, "mesh_weights", 1, dw, mesh_w);
        }
        if (grs >= 0) (void)H5Gclose(grs);

        if (ok && n_edf > 0) {
            hid_t gedf = sparc_h5_group_create(g_basis, "edf");
            hid_t gu = (gedf >= 0) ? sparc_h5_group_create(gedf, "unrolled_primitives") : -1;
            if (gu < 0) ok = 0;
            if (ok) {
                hsize_t de[1] = {(hsize_t)n_edf};
                ok = sparc_h5_put_i32_scalar(gu, "n_primitives", n_edf) &&
                     sparc_h5_put_i32_arr(gu, "center_index", 1, de, edf_atom0) &&
                     sparc_h5_put_i32_arr(gu, "lx", 1, de, edf_l0) &&
                     sparc_h5_put_i32_arr(gu, "ly", 1, de, edf_l0) &&
                     sparc_h5_put_i32_arr(gu, "lz", 1, de, edf_l0) &&
                     sparc_h5_put_f64_arr(gu, "exponents", 1, de, edf_exp) &&
                     sparc_h5_put_f64_arr(gu, "coefficients", 1, de, edf_coeff);
            }
            if (gu >= 0) (void)H5Gclose(gu);
            if (gedf >= 0) (void)H5Gclose(gedf);
        }
    }

    if (ok) {
        ok = sparc_h5_put_i32_scalar(g_orb, "mo_count", n_states) &&
             sparc_h5_put_i32_scalar(g_orb, "n_kpoints", n_kpts) &&
             sparc_h5_put_i32_scalar(g_orb, "spin_channels", n_spin);
        if (ok && n_states > 0 && n_kpts > 0 && n_spin > 0 && mo_occ && mo_eig) {
            hsize_t d_sn[3] = {(hsize_t)n_spin, (hsize_t)n_kpts, (hsize_t)n_states};
            hsize_t d_k[1] = {(hsize_t)n_kpts};
            ok = sparc_h5_put_f64_arr(g_orb, "occupations", 3, d_sn, mo_occ) &&
                 sparc_h5_put_f64_arr(g_orb, "energies_hartree", 3, d_sn, mo_eig);
            if (ok && k_weights) {
                ok = sparc_h5_put_f64_arr(g_orb, "kweights", 1, d_k, k_weights);
            }
        }
    }

    if (ok) {
        ok = sparc_h5_put_i32_scalar(g_rdm, "pair_density_unavailable", 1) &&
             sparc_h5_write_fields_payload(
                 g_fields, n_points, rho_tot, rho_up, rho_dn, rho_core, is_md, step_idx, time_au);
    }

    if (ok) {
        ok = sparc_h5_put_i32_scalar(g_mc, "n_species", 0) &&
             sparc_h5_put_i32_scalar(g_int, "has_integrals", 0) &&
             sparc_h5_put_i32_attr(g_approx, "present", 0) &&
             sparc_h5_put_str_scalar(g_aim, "status", "pending") &&
             sparc_h5_put_i32_scalar(g_aim, "has_topology", 0) &&
             sparc_h5_put_i32_scalar(g_aim, "has_basins", 0) &&
             sparc_h5_put_i32_scalar(g_aim, "has_iqa", 0) &&
             sparc_h5_put_str_scalar(g_meta, "producer", "SPARC") &&
             sparc_h5_put_str_scalar(g_meta, "format_version", "1.0.0") &&
             sparc_h5_put_str_scalar(g_meta, "wfx_source_tag", "AIM-WFX-3.0  SPARC") &&
             sparc_h5_put_str_scalar(g_meta, "molecule_title", title_s) &&
             sparc_h5_put_str_scalar(g_meta, "xc_functional", xc_s) &&
             sparc_h5_put_i32_scalar(g_resp, "has_response", 0);
    }

    if (ok) {
        if (is_md) {
            ok = sparc_h5_put_i32_scalar(g_traj, "n_frames", 1) &&
                 sparc_h5_write_traj_frame(
                     g_traj, 0, step_idx, time_au, n_atoms, atom_xyz, n_points, rho_tot);
        } else {
            ok = sparc_h5_put_i32_scalar(g_traj, "n_frames", 0);
        }
    }

    if (g_pass   >= 0) (void)H5Gclose(g_pass);
    if (g_resp   >= 0) (void)H5Gclose(g_resp);
    if (g_traj   >= 0) (void)H5Gclose(g_traj);
    if (g_meta   >= 0) (void)H5Gclose(g_meta);
    if (g_aim    >= 0) (void)H5Gclose(g_aim);
    if (g_approx >= 0) (void)H5Gclose(g_approx);
    if (g_int    >= 0) (void)H5Gclose(g_int);
    if (g_mc     >= 0) (void)H5Gclose(g_mc);
    if (g_fields >= 0) (void)H5Gclose(g_fields);
    if (g_rdm    >= 0) (void)H5Gclose(g_rdm);
    if (g_orb    >= 0) (void)H5Gclose(g_orb);
    if (g_basis  >= 0) (void)H5Gclose(g_basis);
    if (g_sys    >= 0) (void)H5Gclose(g_sys);
    if (g_geom   >= 0) (void)H5Gclose(g_geom);

    if (fid >= 0) {
        if (H5Fclose(fid) < 0) ok = 0;
    }

    if (ok) {
        if (rename(tmp_path, h5_path) != 0) {
            ok = 0;
            (void)unlink(tmp_path);
        }
    } else {
        (void)unlink(tmp_path);
    }

    (void)H5Eset_auto2(H5E_DEFAULT, old_func, old_data);
    sparc_aim_h5_unlock();

    free(tmp_path);
    free(z_tot_f);
    free(z_core);
    free(nuc_names);
    free(edf_atom0);
    free(edf_l0);
    free(edf_exp);
    free(edf_coeff);
    return ok ? 0 : -5;
}

#else

int32_t sparc_aim_write_h5_file(
    const char *h5_path, const char *title, const char *model_desc, const char *xc_name,
    int32_t n_atoms, const char *atom_names_16, const int32_t *z_atom, const double *z_val,
    const double *atom_xyz, double n_elec, double n_alpha, double n_beta, int32_t multiplicity,
    double e_tot, double e_fermi, int32_t bc, const int32_t bcs[3], int32_t cell_typ,
    int32_t fd_order, int32_t nx, int32_t ny, int32_t nz, const double spacing3[3], double dV,
    const double lat_vec9[9], const double cell_len3[3], int64_t n_points, const double *mesh_xyz,
    const double *mesh_w, const double *rho_tot, const double *rho_up, const double *rho_dn,
    const double *rho_core, int32_t is_spinor, int32_t n_spin, int32_t n_kpts, int32_t n_states,
    const double *mo_occ, const double *mo_eig, const double *k_weights, int32_t is_md,
    int32_t step_idx, double time_au) {
    (void)h5_path; (void)title; (void)model_desc; (void)xc_name; (void)n_atoms;
    (void)atom_names_16; (void)z_atom; (void)z_val; (void)atom_xyz; (void)n_elec;
    (void)n_alpha; (void)n_beta; (void)multiplicity; (void)e_tot; (void)e_fermi;
    (void)bc; (void)bcs; (void)cell_typ; (void)fd_order; (void)nx; (void)ny; (void)nz;
    (void)spacing3; (void)dV; (void)lat_vec9; (void)cell_len3; (void)n_points;
    (void)mesh_xyz; (void)mesh_w; (void)rho_tot; (void)rho_up; (void)rho_dn;
    (void)rho_core; (void)is_spinor; (void)n_spin; (void)n_kpts; (void)n_states;
    (void)mo_occ; (void)mo_eig; (void)k_weights; (void)is_md; (void)step_idx; (void)time_au;
    return -8;
}

#endif
