/* Copyright (C) 2026 Eric Brown */
/**
 * @file    aim_wfx.c
 * @brief   Standalone AIM-WFX-3.0 / PGA-WFX-2.0 real-space wavefunction/field exporter
 *          and silent SPARC_AIM_EXPORT_DIR post-run hook for SPARC.
 */

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "aim_wfx.h"
#include "aim_h5.h"
#include "aim_sparc_bridge.h"
#include "initialization.h"
#include "parallelization.h"
#include "tools.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void sparc_aim_sanitize_token(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0u) return;
    if (!src || !*src) {
        snprintf(dst, cap, "sparc_state");
        return;
    }
    const char *base = strrchr(src, '/');
    const char *p = base ? (base + 1) : src;
    size_t k = 0u;
    for (; *p && k + 1u < cap; ++p) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '_' || c == '-' || c == '.') {
            dst[k++] = (char)c;
        } else {
            dst[k++] = '_';
        }
    }
    dst[k] = '\0';
    if (k == 0u) {
        snprintf(dst, cap, "sparc_state");
    }
}

static int sparc_aim_mkdir_p(const char *dir_path) {
    if (!dir_path || !*dir_path) return -1;
    char tmp[1024];
    size_t len = strlen(dir_path);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, dir_path, len + 1u);
    while (len > 1u && tmp[len - 1u] == '/') {
        tmp[--len] = '\0';
    }
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0775) != 0 && errno != EEXIST) {
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0775) != 0 && errno != EEXIST) {
        return -1;
    }
    return 0;
}

void sparc_aim_init_defaults(SPARC_INPUT_OBJ *pSPARC_Input) {
    if (!pSPARC_Input) return;
    pSPARC_Input->PrintAimWfxFlag = 0;
    pSPARC_Input->PrintAimH5Flag = 0;
    pSPARC_Input->AimDirectFlag = 0;
    pSPARC_Input->AimDirectCpFloor = 1.0e-8;
    memset(pSPARC_Input->AimExportPrefix, 0, sizeof(pSPARC_Input->AimExportPrefix));
}

void sparc_aim_bcast_input(SPARC_INPUT_OBJ *pSPARC_Input) {
    if (!pSPARC_Input) return;
    MPI_Bcast(&pSPARC_Input->PrintAimWfxFlag, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&pSPARC_Input->PrintAimH5Flag, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&pSPARC_Input->AimDirectFlag, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&pSPARC_Input->AimDirectCpFloor, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(pSPARC_Input->AimExportPrefix, L_STRING, MPI_CHAR, 0, MPI_COMM_WORLD);
}

void sparc_aim_copy_input(SPARC_OBJ *pSPARC, const SPARC_INPUT_OBJ *pSPARC_Input) {
    if (!pSPARC || !pSPARC_Input) return;
    pSPARC->PrintAimWfxFlag = pSPARC_Input->PrintAimWfxFlag;
    pSPARC->PrintAimH5Flag = pSPARC_Input->PrintAimH5Flag;
    pSPARC->AimDirectFlag = pSPARC_Input->AimDirectFlag;
    pSPARC->AimDirectCpFloor = pSPARC_Input->AimDirectCpFloor;
    strncpy(pSPARC->AimExportPrefix, pSPARC_Input->AimExportPrefix, sizeof(pSPARC->AimExportPrefix) - 1u);
    pSPARC->AimExportPrefix[sizeof(pSPARC->AimExportPrefix) - 1u] = '\0';
}

int sparc_aim_read_keyword(const char *key, FILE *input_fp, SPARC_INPUT_OBJ *pSPARC_Input) {
    if (!key || !input_fp || !pSPARC_Input) return 0;
    if (strcmpi(key, "AIM_EXPORT_WFX:") == 0) {
        if (fscanf(input_fp, "%d", &pSPARC_Input->PrintAimWfxFlag) != 1) {
            pSPARC_Input->PrintAimWfxFlag = 0;
        }
        (void)fscanf(input_fp, "%*[^\n]\n");
        return 1;
    }
    if (strcmpi(key, "AIM_EXPORT_H5:") == 0) {
        if (fscanf(input_fp, "%d", &pSPARC_Input->PrintAimH5Flag) != 1) {
            pSPARC_Input->PrintAimH5Flag = 0;
        }
        (void)fscanf(input_fp, "%*[^\n]\n");
        return 1;
    }
    if (strcmpi(key, "AIM_EXPORT_DIRECT:") == 0) {
        if (fscanf(input_fp, "%d", &pSPARC_Input->AimDirectFlag) != 1) {
            pSPARC_Input->AimDirectFlag = 0;
        }
        (void)fscanf(input_fp, "%*[^\n]\n");
        return 1;
    }
    if (strcmpi(key, "AIM_DIRECT_CP_FLOOR:") == 0) {
        if (fscanf(input_fp, "%lf", &pSPARC_Input->AimDirectCpFloor) != 1) {
            pSPARC_Input->AimDirectCpFloor = 1.0e-8;
        }
        (void)fscanf(input_fp, "%*[^\n]\n");
        return 1;
    }
    if (strcmpi(key, "AIM_EXPORT_PREFIX:") == 0) {
        if (fscanf(input_fp, "%511s", pSPARC_Input->AimExportPrefix) != 1) {
            pSPARC_Input->AimExportPrefix[0] = '\0';
        }
        (void)fscanf(input_fp, "%*[^\n]\n");
        return 1;
    }
    return 0;
}

static int sparc_aim_count_periodic_dims(int32_t bc, const int32_t bcs[3]) {
    if (bcs[0] >= 0 && bcs[1] >= 0 && bcs[2] >= 0) {
        return (bcs[0] == 0 ? 1 : 0) + (bcs[1] == 0 ? 1 : 0) + (bcs[2] == 0 ? 1 : 0);
    }
    if (bc == 2) return 3;
    if (bc == 3) return 2;
    if (bc == 4) return 1;
    return 0;
}

static int sparc_aim_copy_prev_frames(
    const char *wfx_path, const char *prev_path, int32_t *n_prev_out) {
    *n_prev_out = 0;
    FILE *in = fopen(wfx_path, "r");
    if (!in) return 0;
    FILE *out = fopen(prev_path, "w");
    if (!out) {
        fclose(in);
        return -1;
    }
    char line[4096];
    int in_frames = 0;
    int in_single = 0;
    int32_t n_prev = 0;
    while (fgets(line, (int)sizeof(line), in) != NULL) {
        if (strstr(line, "<Time-Dependent Wavefunction Frames>") != NULL) {
            in_frames = 1;
            continue;
        }
        if (strstr(line, "</Time-Dependent Wavefunction Frames>") != NULL) {
            in_frames = 0;
            break;
        }
        if (in_frames) {
            if (strstr(line, "<Frame>") != NULL) {
                in_single = 1;
                ++n_prev;
            }
            if (in_single) {
                fputs(line, out);
            }
            if (strstr(line, "</Frame>") != NULL) {
                in_single = 0;
            }
        }
    }
    fclose(out);
    fclose(in);
    *n_prev_out = n_prev;
    return 0;
}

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
    double time_au) {
    if (!wfx_path || !*wfx_path || n_atoms < 1 || n_points < 1 || !z_atom || !z_val ||
        !atom_xyz || !mesh_xyz || !mesh_w || !rho_tot || !spacing3 || !bcs || !lat_vec9) {
        return -1;
    }

    size_t path_len = strlen(wfx_path);
    char *tmp_path = (char *)malloc(path_len + 64u);
    char *prev_path = (char *)malloc(path_len + 64u);
    if (!tmp_path || !prev_path) {
        free(tmp_path);
        free(prev_path);
        return -2;
    }
    snprintf(tmp_path, path_len + 64u, "%s.tmp.%ld", wfx_path, (long)getpid());
    snprintf(prev_path, path_len + 64u, "%s.prev.%ld", wfx_path, (long)getpid());

    int32_t n_prev_frames = 0;
    if (is_md && step_idx > 0) {
        if (sparc_aim_copy_prev_frames(wfx_path, prev_path, &n_prev_frames) != 0) {
            n_prev_frames = 0;
            (void)unlink(prev_path);
        }
    }

    FILE *fp = fopen(tmp_path, "w");
    if (!fp) {
        (void)unlink(prev_path);
        free(tmp_path);
        free(prev_path);
        return -3;
    }

    const char *title_s = (title && *title) ? title : "SPARC Real-Space State";
    const char *model_s = (model_desc && *model_desc) ? model_desc : "Kohn-Sham DFT (real-space FD)";
    const char *xc_s = (xc_name && *xc_name) ? xc_name : "UNKNOWN";

    double z_core_tot = 0.0;
    int32_t n_edf = 0;
    for (int32_t a = 0; a < n_atoms; ++a) {
        double zc = (double)z_atom[a] - z_val[a];
        if (zc < 0.0) zc = 0.0;
        z_core_tot += zc;
        if (zc > 0.5) ++n_edf;
    }
    int32_t pdim = sparc_aim_count_periodic_dims(bc, bcs);

    fprintf(fp, "<Title>\n%s\n</Title>\n", title_s);
    fprintf(fp, "<Keywords>\n%s\n</Keywords>\n", is_md ? "REALSPACE FD-DFT MD" : "REALSPACE FD-DFT");
    fprintf(fp, "<AIM Extended WFX Version>\nAIM-WFX-3.0  SPARC\n</AIM Extended WFX Version>\n");
    fprintf(fp, "<Number of Nuclei>\n%10d\n</Number of Nuclei>\n", (int)n_atoms);
    fprintf(fp, "<Number of Electrons>\n%20.12f\n</Number of Electrons>\n", n_elec);
    fprintf(fp, "<Number of Alpha Electrons>\n%10d\n</Number of Alpha Electrons>\n",
            (int)llround(n_alpha));
    fprintf(fp, "<Number of Beta Electrons>\n%10d\n</Number of Beta Electrons>\n",
            (int)llround(n_beta));
    fprintf(fp, "<Electronic Spin Multiplicity>\n%10d\n</Electronic Spin Multiplicity>\n",
            (int)(multiplicity > 0 ? multiplicity : 1));
    if (z_core_tot > 0.5) {
        fprintf(fp, "<Number of Core Electrons>\n%20.12f\n</Number of Core Electrons>\n", z_core_tot);
    }

    fprintf(fp, "<Nuclear Names>\n");
    for (int32_t a = 0; a < n_atoms; ++a) {
        char nm[16];
        if (atom_names_16 && atom_names_16[(size_t)a * 16u] != '\0') {
            memcpy(nm, atom_names_16 + (size_t)a * 16u, 15u);
            nm[15] = '\0';
        } else {
            snprintf(nm, sizeof(nm), "X%d", (int)(a + 1));
        }
        fprintf(fp, "%s\n", nm);
    }
    fprintf(fp, "</Nuclear Names>\n");

    fprintf(fp, "<Atomic Numbers>\n");
    for (int32_t a = 0; a < n_atoms; ++a) {
        fprintf(fp, "%10d\n", (int)z_atom[a]);
    }
    fprintf(fp, "</Atomic Numbers>\n");

    fprintf(fp, "<Nuclear Charges>\n");
    for (int32_t a = 0; a < n_atoms; ++a) {
        fprintf(fp, "%24.16E\n", z_val[a]);
    }
    fprintf(fp, "</Nuclear Charges>\n");

    fprintf(fp, "<Nuclear Cartesian Coordinates>\n");
    for (int32_t a = 0; a < n_atoms; ++a) {
        fprintf(fp, " %24.16E %24.16E %24.16E\n",
                atom_xyz[3 * a + 0], atom_xyz[3 * a + 1], atom_xyz[3 * a + 2]);
    }
    fprintf(fp, "</Nuclear Cartesian Coordinates>\n");

    fprintf(fp, "<Model>\n%s (XC=%s)\n</Model>\n", model_s, xc_s);
    fprintf(fp, "<Energy = T + Vne + Vee + Vnn>\n%24.16E\n</Energy = T + Vne + Vee + Vnn>\n", e_tot);
    fprintf(fp, "<Fermi Energy Hartree>\n%24.16E\n</Fermi Energy Hartree>\n", e_fermi);

    fprintf(fp, "<Pseudopotential and Core Reconstruction>\n");
    fprintf(fp, "MODE %s\n", n_edf > 0 ? "SEMILOCAL_ECP" : "ALL_ELECTRON_REALSPACE");
    fprintf(fp, "DENSITY_PROVENANCE %s\n",
            n_edf > 0 ? "PSEUDO_VALENCE_ONLY" : "ALL_ELECTRON_VALENCE");
    fprintf(fp, "HAS_NLCC %d\n", rho_core ? 1 : 0);
    for (int32_t a = 0; a < n_atoms; ++a) {
        double zt = (double)z_atom[a];
        double zv = z_val[a];
        double zc = zt > zv ? (zt - zv) : 0.0;
        char nm[16];
        if (atom_names_16 && atom_names_16[(size_t)a * 16u] != '\0') {
            memcpy(nm, atom_names_16 + (size_t)a * 16u, 15u);
            nm[15] = '\0';
        } else {
            snprintf(nm, sizeof(nm), "X%d", (int)(a + 1));
        }
        fprintf(fp, "ATOM %d %s %24.16E %24.16E %24.16E\n", (int)(a + 1), nm, zt, zv, zc);
    }
    fprintf(fp, "</Pseudopotential and Core Reconstruction>\n");

    if (n_edf > 0) {
        fprintf(fp, "<Number of EDF Primitives>\n%10d\n</Number of EDF Primitives>\n", (int)n_edf);
        fprintf(fp, "<EDF Primitive Centers>\n");
        for (int32_t a = 0; a < n_atoms; ++a) {
            double zc = (double)z_atom[a] - z_val[a];
            if (zc > 0.5) fprintf(fp, "%10d\n", (int)(a + 1));
        }
        fprintf(fp, "</EDF Primitive Centers>\n");
        fprintf(fp, "<EDF Primitive Types>\n");
        for (int32_t a = 0; a < n_atoms; ++a) {
            double zc = (double)z_atom[a] - z_val[a];
            if (zc > 0.5) fprintf(fp, "%10d\n", 1);
        }
        fprintf(fp, "</EDF Primitive Types>\n");
        fprintf(fp, "<EDF Primitive Exponents>\n");
        for (int32_t a = 0; a < n_atoms; ++a) {
            double zt = (double)z_atom[a];
            double zc = zt - z_val[a];
            if (zc > 0.5) {
                double alpha_edf = (zt * zt > 1.0) ? (zt * zt) : 1.0;
                fprintf(fp, "%24.16E\n", alpha_edf);
            }
        }
        fprintf(fp, "</EDF Primitive Exponents>\n");
        fprintf(fp, "<EDF Primitive Coefficients>\n");
        for (int32_t a = 0; a < n_atoms; ++a) {
            double zt = (double)z_atom[a];
            double zc = zt - z_val[a];
            if (zc > 0.5) {
                double alpha_edf = (zt * zt > 1.0) ? (zt * zt) : 1.0;
                double c_edf = zc * pow(alpha_edf / M_PI, 1.5);
                fprintf(fp, "%24.16E\n", c_edf);
            }
        }
        fprintf(fp, "</EDF Primitive Coefficients>\n");
    }

    fprintf(fp, "<Real-Space Grid Provenance>\n");
    fprintf(fp, "DIM 3 PERIODIC_DIM %d BC %d (%d,%d,%d) NP_GLOBAL %lld\n",
            (int)pdim, (int)bc, (int)bcs[0], (int)bcs[1], (int)bcs[2], (long long)n_points);
    fprintf(fp, "GRID_SHAPE %d %d %d FD_ORDER %d\n", (int)nx, (int)ny, (int)nz, (int)fd_order);
    fprintf(fp, "SPACING_BOHR %24.16E %24.16E %24.16E\n",
            spacing3[0], spacing3[1], spacing3[2]);
    fprintf(fp, "VOLUME_ELEMENT %24.16E\n", dV);
    fprintf(fp, "LATTICE_VECTORS_BOHR");
    for (int k = 0; k < 9; ++k) {
        fprintf(fp, " %24.16E", lat_vec9[k]);
    }
    fprintf(fp, "\nEXACT_NATIVE_REPRESENTATION REALSPACE_MESH\n");
    fprintf(fp, "</Real-Space Grid Provenance>\n");

    fprintf(fp, "<Real-Space Mesh Coordinates>\n");
    for (int64_t ip = 0; ip < n_points; ++ip) {
        fprintf(fp, " %24.16E %24.16E %24.16E %24.16E\n",
                mesh_xyz[3 * ip + 0], mesh_xyz[3 * ip + 1], mesh_xyz[3 * ip + 2], mesh_w[ip]);
    }
    fprintf(fp, "</Real-Space Mesh Coordinates>\n");

    fprintf(fp, "<Real-Space Density>\n");
    for (int64_t ip = 0; ip < n_points; ++ip) {
        fprintf(fp, "%24.16E\n", rho_tot[ip]);
    }
    fprintf(fp, "</Real-Space Density>\n");

    if (rho_up && rho_dn) {
        fprintf(fp, "<Real-Space Spin Up Density>\n");
        for (int64_t ip = 0; ip < n_points; ++ip) {
            fprintf(fp, "%24.16E\n", rho_up[ip]);
        }
        fprintf(fp, "</Real-Space Spin Up Density>\n");
        fprintf(fp, "<Real-Space Spin Down Density>\n");
        for (int64_t ip = 0; ip < n_points; ++ip) {
            fprintf(fp, "%24.16E\n", rho_dn[ip]);
        }
        fprintf(fp, "</Real-Space Spin Down Density>\n");
    }

    if (rho_core) {
        fprintf(fp, "<Real-Space NLCC Core Density>\n");
        for (int64_t ip = 0; ip < n_points; ++ip) {
            fprintf(fp, "%24.16E\n", rho_core[ip]);
        }
        fprintf(fp, "</Real-Space NLCC Core Density>\n");
    }

    if (n_spin > 0 && n_kpts > 0 && n_states > 0 && mo_occ && mo_eig) {
        int32_t total_mo = n_spin * n_kpts * n_states;
        fprintf(fp, "<Molecular Orbital Occupation Numbers>\n");
        for (int32_t i = 0; i < total_mo; ++i) {
            fprintf(fp, "%24.16E\n", mo_occ[i]);
        }
        fprintf(fp, "</Molecular Orbital Occupation Numbers>\n");
        fprintf(fp, "<Molecular Orbital Energies>\n");
        for (int32_t i = 0; i < total_mo; ++i) {
            fprintf(fp, "%24.16E\n", mo_eig[i]);
        }
        fprintf(fp, "</Molecular Orbital Energies>\n");
        if (k_weights) {
            fprintf(fp, "<K-Point Weights>\n");
            for (int32_t ik = 0; ik < n_kpts; ++ik) {
                fprintf(fp, "%24.16E\n", k_weights[ik]);
            }
            fprintf(fp, "</K-Point Weights>\n");
        }
    }

    fprintf(fp, "<AIM Pair Density Unavailable>\n1\n</AIM Pair Density Unavailable>\n");

    if (is_md) {
        fprintf(fp, "<Time-Dependent Wavefunction Frames>\n");
        fprintf(fp, "<Number of Frames>\n%10d\n</Number of Frames>\n", (int)(n_prev_frames + 1));
        if (n_prev_frames > 0) {
            FILE *pfp = fopen(prev_path, "r");
            if (pfp) {
                char buf[4096];
                while (fgets(buf, (int)sizeof(buf), pfp) != NULL) {
                    fputs(buf, fp);
                }
                fclose(pfp);
            }
            (void)unlink(prev_path);
        }
        fprintf(fp, "<Frame>\n");
        fprintf(fp, "<Frame Index>\n%10d\n</Frame Index>\n", (int)n_prev_frames);
        fprintf(fp, "<Time Step Index>\n%10d\n</Time Step Index>\n", (int)step_idx);
        fprintf(fp, "<Time>\n%24.16E\n</Time>\n", time_au);
        fprintf(fp, "<Time Units>\nAU\n</Time Units>\n");
        fprintf(fp, "<Nuclear Cartesian Coordinates>\n");
        for (int32_t a = 0; a < n_atoms; ++a) {
            fprintf(fp, " %24.16E %24.16E %24.16E\n",
                    atom_xyz[3 * a + 0], atom_xyz[3 * a + 1], atom_xyz[3 * a + 2]);
        }
        fprintf(fp, "</Nuclear Cartesian Coordinates>\n");
        fprintf(fp, "<Real-Space Density>\n");
        for (int64_t ip = 0; ip < n_points; ++ip) {
            fprintf(fp, "%24.16E\n", rho_tot[ip]);
        }
        fprintf(fp, "</Real-Space Density>\n");
        fprintf(fp, "</Frame>\n");
        fprintf(fp, "</Time-Dependent Wavefunction Frames>\n");
    } else {
        (void)unlink(prev_path);
    }

    fprintf(fp, "<End of WFX File>\n");
    int ferr = ferror(fp);
    if (fclose(fp) != 0 || ferr) {
        (void)unlink(tmp_path);
        free(tmp_path);
        free(prev_path);
        return -4;
    }
    if (rename(tmp_path, wfx_path) != 0) {
        (void)unlink(tmp_path);
        free(tmp_path);
        free(prev_path);
        return -5;
    }
    free(tmp_path);
    free(prev_path);
    return 0;
}

static void sparc_aim_gather_phi_array(
    SPARC_OBJ *pSPARC, const double *local_arr, double *world0_out, int world_rank, int phi_root_world) {
    int Nd = pSPARC->Nd;
    if (pSPARC->dmcomm_phi != MPI_COMM_NULL) {
        int nproc_phi = 1, rank_phi = 0;
        MPI_Comm_size(pSPARC->dmcomm_phi, &nproc_phi);
        MPI_Comm_rank(pSPARC->dmcomm_phi, &rank_phi);
        double *gathered = NULL;
        if (nproc_phi > 1) {
            int gridsizes[3] = {pSPARC->Nx, pSPARC->Ny, pSPARC->Nz};
            int sdims[3] = {pSPARC->npNdx_phi, pSPARC->npNdy_phi, pSPARC->npNdz_phi};
            int rdims[3] = {1, 1, 1};
            int rDMVert[6] = {0, pSPARC->Nx - 1, 0, pSPARC->Ny - 1, 0, pSPARC->Nz - 1};
            MPI_Comm recv_comm = MPI_COMM_NULL;
            if (rank_phi == 0) {
                int dims[3] = {1, 1, 1}, periods[3] = {1, 1, 1};
                MPI_Cart_create(MPI_COMM_SELF, 3, dims, periods, 0, &recv_comm);
                gathered = (world_rank == 0) ? world0_out : (double *)malloc((size_t)Nd * sizeof(double));
            }
            D2D_OBJ d2d_sender, d2d_recvr;
            Set_D2D_Target(&d2d_sender, &d2d_recvr, gridsizes, pSPARC->DMVertices, rDMVert,
                           pSPARC->dmcomm_phi, sdims, recv_comm, rdims, pSPARC->dmcomm_phi);
            D2D(&d2d_sender, &d2d_recvr, gridsizes, pSPARC->DMVertices, (void *)local_arr, rDMVert,
                gathered, pSPARC->dmcomm_phi, sdims, recv_comm, rdims, pSPARC->dmcomm_phi, sizeof(double));
            Free_D2D_Target(&d2d_sender, &d2d_recvr, pSPARC->dmcomm_phi, recv_comm);
            if (rank_phi == 0) {
                MPI_Comm_free(&recv_comm);
            }
        } else if (rank_phi == 0) {
            if (world_rank == 0) {
                memcpy(world0_out, local_arr, (size_t)Nd * sizeof(double));
            } else {
                gathered = (double *)malloc((size_t)Nd * sizeof(double));
                if (gathered) memcpy(gathered, local_arr, (size_t)Nd * sizeof(double));
            }
        }
        if (rank_phi == 0 && world_rank != 0 && phi_root_world == world_rank) {
            MPI_Send(gathered, Nd, MPI_DOUBLE, 0, 7901, MPI_COMM_WORLD);
            free(gathered);
        }
    }
    if (world_rank == 0 && phi_root_world > 0) {
        MPI_Recv(world0_out, Nd, MPI_DOUBLE, phi_root_world, 7901, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
}

void sparc_aim_post_run_export(SPARC_OBJ *pSPARC) {
    if (!pSPARC || pSPARC->Nd <= 0 || pSPARC->n_atom <= 0) return;

    int world_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    const char *env_dir = getenv("SPARC_AIM_EXPORT_DIR");
    const char *env_direct = getenv("SPARC_AIM_DIRECT");
    int do_env = (env_dir && *env_dir) ? 1 : 0;
    int do_wfx = pSPARC->PrintAimWfxFlag || do_env;
    int do_h5 = pSPARC->PrintAimH5Flag || do_env;
    int do_direct = pSPARC->AimDirectFlag || (env_direct && *env_direct && atoi(env_direct) != 0);
    MPI_Bcast(&do_env, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&do_wfx, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&do_h5, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&do_direct, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (!do_wfx && !do_h5 && !do_direct) return;

    int rank_phi = -1;
    if (pSPARC->dmcomm_phi != MPI_COMM_NULL) {
        MPI_Comm_rank(pSPARC->dmcomm_phi, &rank_phi);
    }
    int local_phi_root = (rank_phi == 0) ? world_rank : -1;
    int phi_root_world = -1;
    MPI_Allreduce(&local_phi_root, &phi_root_world, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (phi_root_world < 0) return;

    int has_dens = (pSPARC->electronDens != NULL) ? 1 : 0;
    int has_spin_ud = (pSPARC->Nspdentd > 1 && pSPARC->electronDens != NULL) ? 1 : 0;
    int has_core = (pSPARC->NLCC_flag && pSPARC->electronDens_core != NULL) ? 1 : 0;
    int has_wt = (pSPARC->CyclixFlag && pSPARC->Intgwt_phi != NULL) ? 1 : 0;
    if (world_rank != phi_root_world) {
        has_dens = 0; has_spin_ud = 0; has_core = 0; has_wt = 0;
    }
    MPI_Bcast(&has_dens, 1, MPI_INT, phi_root_world, MPI_COMM_WORLD);
    MPI_Bcast(&has_spin_ud, 1, MPI_INT, phi_root_world, MPI_COMM_WORLD);
    MPI_Bcast(&has_core, 1, MPI_INT, phi_root_world, MPI_COMM_WORLD);
    MPI_Bcast(&has_wt, 1, MPI_INT, phi_root_world, MPI_COMM_WORLD);
    if (!has_dens) return;

    int64_t Nd = (int64_t)pSPARC->Nd;
    int DMnd = pSPARC->Nd_d;
    double *rho_tot = NULL;
    double *rho_up = NULL;
    double *rho_dn = NULL;
    double *rho_core = NULL;
    double *mesh_w = NULL;

    if (world_rank == 0) {
        rho_tot = (double *)calloc((size_t)Nd, sizeof(double));
        if (has_spin_ud) {
            rho_up = (double *)calloc((size_t)Nd, sizeof(double));
            rho_dn = (double *)calloc((size_t)Nd, sizeof(double));
        }
        if (has_core) rho_core = (double *)calloc((size_t)Nd, sizeof(double));
        mesh_w = (double *)calloc((size_t)Nd, sizeof(double));
    }

    sparc_aim_gather_phi_array(pSPARC, pSPARC->electronDens, rho_tot, world_rank, phi_root_world);
    if (has_spin_ud) {
        sparc_aim_gather_phi_array(pSPARC, pSPARC->electronDens + DMnd, rho_up, world_rank, phi_root_world);
        sparc_aim_gather_phi_array(pSPARC, pSPARC->electronDens + 2 * DMnd, rho_dn, world_rank, phi_root_world);
    }
    if (has_core) {
        sparc_aim_gather_phi_array(pSPARC, pSPARC->electronDens_core, rho_core, world_rank, phi_root_world);
    }
    if (has_wt) {
        sparc_aim_gather_phi_array(pSPARC, pSPARC->Intgwt_phi, mesh_w, world_rank, phi_root_world);
    }

    if (world_rank == 0 && rho_tot && mesh_w) {
        double *mesh_xyz = (double *)calloc((size_t)Nd * 3u, sizeof(double));
        double *atom_xyz = (double *)calloc((size_t)pSPARC->n_atom * 3u, sizeof(double));
        char *atom_names = (char *)calloc((size_t)pSPARC->n_atom, 16u);
        int32_t *z_atom = (int32_t *)calloc((size_t)pSPARC->n_atom, sizeof(int32_t));
        double *z_val = (double *)calloc((size_t)pSPARC->n_atom, sizeof(double));

        if (mesh_xyz && atom_xyz && atom_names && z_atom && z_val) {
            int Nx = pSPARC->Nx;
            int Ny = pSPARC->Ny;
            int Nz = pSPARC->Nz;
            double x0_grid = pSPARC->CyclixFlag ? pSPARC->xin : 0.0;
            for (int k = 0; k < Nz; ++k) {
                for (int j = 0; j < Ny; ++j) {
                    for (int i = 0; i < Nx; ++i) {
                        int64_t idx = (int64_t)i + (int64_t)j * Nx + (int64_t)k * Nx * Ny;
                        double gx = x0_grid + (double)i * pSPARC->delta_x;
                        double gy = (double)j * pSPARC->delta_y;
                        double gz = (double)k * pSPARC->delta_z;
                        if (pSPARC->cell_typ != 0) {
                            nonCart2Cart_coord(pSPARC, &gx, &gy, &gz);
                        }
                        mesh_xyz[3 * idx + 0] = gx;
                        mesh_xyz[3 * idx + 1] = gy;
                        mesh_xyz[3 * idx + 2] = gz;
                        if (!has_wt) {
                            mesh_w[idx] = pSPARC->dV;
                        }
                    }
                }
            }

            int atm = 0;
            for (int ityp = 0; ityp < pSPARC->Ntypes; ++ityp) {
                const char *sym = &pSPARC->atomType[ityp * L_ATMTYPE];
                for (int ia = 0; ia < pSPARC->nAtomv[ityp]; ++ia) {
                    double ax = pSPARC->atom_pos[3 * atm + 0];
                    double ay = pSPARC->atom_pos[3 * atm + 1];
                    double az = pSPARC->atom_pos[3 * atm + 2];
                    if (pSPARC->cell_typ != 0 && !(pSPARC->MDFlag == 1 || pSPARC->RelaxFlag == 1)) {
                        nonCart2Cart_coord(pSPARC, &ax, &ay, &az);
                    }
                    atom_xyz[3 * atm + 0] = ax;
                    atom_xyz[3 * atm + 1] = ay;
                    atom_xyz[3 * atm + 2] = az;
                    z_atom[atm] = (int32_t)pSPARC->Zatom[ityp];
                    z_val[atm] = (double)pSPARC->Znucl[ityp];
                    char nm_tmp[32];
                    snprintf(nm_tmp, sizeof(nm_tmp), "%.4s%d", sym, atm + 1);
                    memcpy(atom_names + (size_t)atm * 16u, nm_tmp, 15u);
                    atom_names[(size_t)atm * 16u + 15u] = '\0';
                    ++atm;
                }
            }

            double n_elec = (double)pSPARC->Nelectron;
            double n_alpha = 0.5 * n_elec;
            double n_beta = n_elec - n_alpha;
            if (pSPARC->spin_typ == 1 && rho_up && rho_dn) {
                double su = 0.0, sd = 0.0;
                for (int64_t ip = 0; ip < Nd; ++ip) {
                    su += rho_up[ip] * mesh_w[ip];
                    sd += rho_dn[ip] * mesh_w[ip];
                }
                n_alpha = su;
                n_beta = sd;
            } else if (pSPARC->spin_typ == 2) {
                n_alpha = n_elec;
                n_beta = 0.0;
            }
            int32_t mult = (int32_t)llround(fabs(n_alpha - n_beta)) + 1;

            const char *model_desc = pSPARC->OFDFTFlag ? "Orbital-Free DFT (real-space FD)"
                                   : (pSPARC->SQ3Flag ? "Spectral Quadrature DFT (real-space FD)"
                                                      : "Kohn-Sham DFT (real-space FD)");
            double spacing3[3] = {pSPARC->delta_x, pSPARC->delta_y, pSPARC->delta_z};
            int32_t bcs[3] = {pSPARC->BCx, pSPARC->BCy, pSPARC->BCz};
            double lat9[9];
            for (int row = 0; row < 3; ++row) {
                double sc = (row == 0) ? pSPARC->range_x : (row == 1 ? pSPARC->range_y : pSPARC->range_z);
                for (int col = 0; col < 3; ++col) {
                    lat9[3 * row + col] = pSPARC->LatUVec[3 * row + col] * sc;
                }
            }
            double cell_len3[3] = {pSPARC->range_x, pSPARC->range_y, pSPARC->range_z};
            int32_t is_spinor = (pSPARC->Nspinor_eig > 1) ? 1 : 0;

            int is_md = (pSPARC->MDFlag == 1) ? 1 : 0;
            int32_t step_idx = is_md ? (int32_t)pSPARC->MDCount : (int32_t)pSPARC->elecgs_Count;
            double time_au = is_md ? ((double)pSPARC->MDCount * pSPARC->MD_dt) : 0.0;

            char prefix[L_STRING];
            if (pSPARC->AimExportPrefix[0] != '\0') {
                sparc_aim_sanitize_token(pSPARC->AimExportPrefix, prefix, sizeof(prefix));
            } else {
                sparc_aim_sanitize_token(pSPARC->filename_out, prefix, sizeof(prefix));
            }

            char title_buf[640];
            snprintf(title_buf, sizeof(title_buf), "SPARC %s (%s)", prefix, pSPARC->XC);

            if (pSPARC->PrintAimWfxFlag) {
                char out_wfx[1024];
                if (pSPARC->suffixNum > 0) {
                    snprintf(out_wfx, sizeof(out_wfx), "%s_%02d.aim.wfx",
                             pSPARC->filename_out, pSPARC->suffixNum);
                } else {
                    snprintf(out_wfx, sizeof(out_wfx), "%s.aim.wfx", pSPARC->filename_out);
                }
                (void)sparc_aim_write_wfx_file(
                    out_wfx, title_buf, model_desc, pSPARC->XC,
                    pSPARC->n_atom, atom_names, z_atom, z_val, atom_xyz,
                    n_elec, n_alpha, n_beta, mult, pSPARC->Etot, pSPARC->Efermi,
                    pSPARC->BC, bcs, pSPARC->order, pSPARC->Nx, pSPARC->Ny, pSPARC->Nz,
                    spacing3, pSPARC->dV, lat9, Nd, mesh_xyz, mesh_w,
                    rho_tot, rho_up, rho_dn, rho_core,
                    pSPARC->Nspin, pSPARC->Nkpts_sym, pSPARC->Nstates,
                    NULL, NULL, NULL, is_md, step_idx, time_au);
            }

            if (pSPARC->PrintAimH5Flag) {
                char out_h5[1024];
                if (pSPARC->suffixNum > 0) {
                    snprintf(out_h5, sizeof(out_h5), "%s_%02d.aim.h5",
                             pSPARC->filename_out, pSPARC->suffixNum);
                } else {
                    snprintf(out_h5, sizeof(out_h5), "%s.aim.h5", pSPARC->filename_out);
                }
                (void)sparc_aim_write_h5_file(
                    out_h5, title_buf, model_desc, pSPARC->XC,
                    pSPARC->n_atom, atom_names, z_atom, z_val, atom_xyz,
                    n_elec, n_alpha, n_beta, mult, pSPARC->Etot, pSPARC->Efermi,
                    pSPARC->BC, bcs, pSPARC->cell_typ, pSPARC->order,
                    pSPARC->Nx, pSPARC->Ny, pSPARC->Nz,
                    spacing3, pSPARC->dV, lat9, cell_len3, Nd, mesh_xyz, mesh_w,
                    rho_tot, rho_up, rho_dn, rho_core,
                    is_spinor, pSPARC->Nspin, pSPARC->Nkpts_sym, pSPARC->Nstates,
                    NULL, NULL, NULL, is_md, step_idx, time_au);
            }

            if (do_env && env_dir && *env_dir) {
                if (sparc_aim_mkdir_p(env_dir) == 0) {
                    char env_wfx[2048];
                    char env_h5[2048];
                    const char *tag = is_md ? "md" : "scf";
                    if (snprintf(env_wfx, sizeof(env_wfx), "%s/%s_%s.aim.wfx", env_dir, prefix, tag) < (int)sizeof(env_wfx)) {
                        (void)sparc_aim_write_wfx_file(
                            env_wfx, title_buf, model_desc, pSPARC->XC,
                            pSPARC->n_atom, atom_names, z_atom, z_val, atom_xyz,
                            n_elec, n_alpha, n_beta, mult, pSPARC->Etot, pSPARC->Efermi,
                            pSPARC->BC, bcs, pSPARC->order, pSPARC->Nx, pSPARC->Ny, pSPARC->Nz,
                            spacing3, pSPARC->dV, lat9, Nd, mesh_xyz, mesh_w,
                            rho_tot, rho_up, rho_dn, rho_core,
                            pSPARC->Nspin, pSPARC->Nkpts_sym, pSPARC->Nstates,
                            NULL, NULL, NULL, is_md, step_idx, time_au);
                    }
                    if (snprintf(env_h5, sizeof(env_h5), "%s/%s_%s.aim.h5", env_dir, prefix, tag) < (int)sizeof(env_h5)) {
                        (void)sparc_aim_write_h5_file(
                            env_h5, title_buf, model_desc, pSPARC->XC,
                            pSPARC->n_atom, atom_names, z_atom, z_val, atom_xyz,
                            n_elec, n_alpha, n_beta, mult, pSPARC->Etot, pSPARC->Efermi,
                            pSPARC->BC, bcs, pSPARC->cell_typ, pSPARC->order,
                            pSPARC->Nx, pSPARC->Ny, pSPARC->Nz,
                            spacing3, pSPARC->dV, lat9, cell_len3, Nd, mesh_xyz, mesh_w,
                            rho_tot, rho_up, rho_dn, rho_core,
                            is_spinor, pSPARC->Nspin, pSPARC->Nkpts_sym, pSPARC->Nstates,
                            NULL, NULL, NULL, is_md, step_idx, time_au);
                    }
                }
            }

            if (do_direct) {
                double origin[3] = {pSPARC->CyclixFlag ? pSPARC->xin : 0.0, 0.0, 0.0};
                if (pSPARC->cell_typ != 0) {
                    nonCart2Cart_coord(pSPARC, &origin[0], &origin[1], &origin[2]);
                }
                int32_t ncps = 0, euler = 0, nbrc[4] = {0, 0, 0, 0}, nbas = 0;
                double sumN = 0.0, cres = 0.0;
                double *bN = (double *)calloc((size_t)pSPARC->n_atom, sizeof(double));
                double *bq = (double *)calloc((size_t)pSPARC->n_atom, sizeof(double));
                if (bN && bq) {
                    int32_t drc = sparc_aim_run_direct(
                        pSPARC->Nx, pSPARC->Ny, pSPARC->Nz, bcs, spacing3, origin,
                        pSPARC->gradT, rho_tot, pSPARC->n_atom, atom_xyz,
                        pSPARC->AimDirectCpFloor, 0,
                        &ncps, &euler, nbrc, &nbas, bN, bq, &sumN, &cres);
                    if (drc == 0 && pSPARC->Verbosity > 0) {
                        printf("AIM_DIRECT: CPs=%d (%d,%d,%d,%d chi=%d) basins=%d sum_N=%.8f residual=%.3e\n",
                               (int)ncps, (int)nbrc[0], (int)nbrc[1], (int)nbrc[2], (int)nbrc[3],
                               (int)euler, (int)nbas, sumN, cres);
                    }
                }
                free(bN);
                free(bq);
            }
        }

        free(mesh_xyz);
        free(atom_xyz);
        free(atom_names);
        free(z_atom);
        free(z_val);
    }

    free(rho_tot);
    free(rho_up);
    free(rho_dn);
    free(rho_core);
    free(mesh_w);
}
