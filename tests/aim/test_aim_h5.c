/**
 * @file    test_aim_h5.c
 * @brief   Offline unit test for SPARC canonical 14-group aimh5 v1.0 (libver V110) exporter.
 */

#include <hdf5.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aim_h5.h"

int main(void) {
    const int32_t nx = 4, ny = 4, nz = 4;
    const int64_t np = (int64_t)nx * ny * nz;
    double *mesh_xyz = (double *)calloc((size_t)np * 3u, sizeof(double));
    double *mesh_w = (double *)calloc((size_t)np, sizeof(double));
    double *rho = (double *)calloc((size_t)np, sizeof(double));
    if (!mesh_xyz || !mesh_w || !rho) return 1;

    const double h = 0.5;
    const double dV = h * h * h;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int64_t idx = (int64_t)i + (int64_t)j * nx + (int64_t)k * nx * ny;
                double x = (double)i * h;
                double y = (double)j * h;
                double z = (double)k * h;
                mesh_xyz[3 * idx + 0] = x;
                mesh_xyz[3 * idx + 1] = y;
                mesh_xyz[3 * idx + 2] = z;
                mesh_w[idx] = dV;
                double r2 = (x - 0.75) * (x - 0.75) + (y - 0.75) * (y - 0.75) + (z - 0.75) * (z - 0.75);
                rho[idx] = 2.0 * exp(-r2);
            }
        }
    }

    char names[32];
    memset(names, 0, sizeof(names));
    snprintf(names, 16u, "Si1");
    snprintf(names + 16u, 16u, "H2");
    int32_t z_atom[2] = {14, 1};
    double z_val[2] = {4.0, 1.0};
    double atom_xyz[6] = {0.75, 0.75, 0.75, 1.5, 0.75, 0.75};
    double spacing3[3] = {h, h, h};
    int32_t bcs[3] = {1, 1, 1};
    double lat9[9] = {2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0};
    double clen[3] = {2.0, 2.0, 2.0};
    double occ[2] = {2.0, 2.0};
    double eig[2] = {-0.5, -0.2};
    double kwt[1] = {1.0};

    const char *out_path = "test_sparc_aim_out.aim.h5";
    int32_t rc = sparc_aim_write_h5_file(
        out_path, "SPARC H5 Offline Test", "Kohn-Sham DFT (real-space FD)", "GGA_PBE",
        2, names, z_atom, z_val, atom_xyz,
        5.0, 2.5, 2.5, 1, -4.123456, -0.1,
        1, bcs, 0, 12, nx, ny, nz, spacing3, dV, lat9, clen,
        np, mesh_xyz, mesh_w, rho, NULL, NULL, NULL,
        0, 1, 1, 2, occ, eig, kwt, 0, 0, 0.0);

    int ok = (rc == 0);
    if (ok) {
        hid_t fid = H5Fopen(out_path, H5F_ACC_RDONLY, H5P_DEFAULT);
        if (fid < 0) {
            ok = 0;
        } else {
            static const char *const groups[14] = {
                "geometry", "system", "basis", "orbitals", "rdm", "fields", "multicomponent",
                "integrals", "approx_density", "aim", "metadata", "trajectory", "response",
                "wfx_passthrough"
            };
            for (int g = 0; g < 14; ++g) {
                if (H5Lexists(fid, groups[g], H5P_DEFAULT) <= 0) {
                    ok = 0;
                }
            }
            hid_t fapl = H5Fget_access_plist(fid);
            if (fapl >= 0) {
                H5F_libver_t lo = H5F_LIBVER_EARLIEST, hi = H5F_LIBVER_LATEST;
                if (H5Pget_libver_bounds(fapl, &lo, &hi) < 0 ||
                    lo != H5F_LIBVER_V110 || hi != H5F_LIBVER_V110) {
                    ok = 0;
                }
                H5Pclose(fapl);
            }
            H5Fclose(fid);
        }
    }

    (void)remove(out_path);
    free(mesh_xyz);
    free(mesh_w);
    free(rho);
    return ok ? 0 : 2;
}
