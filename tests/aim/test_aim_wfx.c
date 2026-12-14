/**
 * @file    test_aim_wfx.c
 * @brief   Offline unit test for SPARC standalone AIM-WFX-3.0 writer.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aim_wfx.h"

static int file_contains(const char *path, const char *needle) {
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    char buf[4096];
    int found = 0;
    while (fgets(buf, (int)sizeof(buf), fp) != NULL) {
        if (strstr(buf, needle) != NULL) {
            found = 1;
            break;
        }
    }
    fclose(fp);
    return found;
}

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
    double occ[2] = {2.0, 2.0};
    double eig[2] = {-0.5, -0.2};
    double kwt[1] = {1.0};

    const char *out_path = "test_sparc_aim_out.wfx";
    int32_t rc = sparc_aim_write_wfx_file(
        out_path, "SPARC Offline Test", "Kohn-Sham DFT (real-space FD)", "GGA_PBE",
        2, names, z_atom, z_val, atom_xyz,
        5.0, 2.5, 2.5, 1, -4.123456, -0.1,
        1, bcs, 12, nx, ny, nz, spacing3, dV, lat9,
        np, mesh_xyz, mesh_w, rho, NULL, NULL, NULL,
        1, 1, 2, occ, eig, kwt, 0, 0, 0.0);

    int ok = (rc == 0) &&
             file_contains(out_path, "<AIM Extended WFX Version>") &&
             file_contains(out_path, "<Number of EDF Primitives>") &&
             file_contains(out_path, "<Real-Space Grid Provenance>") &&
             file_contains(out_path, "<Real-Space Mesh Coordinates>") &&
             file_contains(out_path, "<Real-Space Density>") &&
             file_contains(out_path, "<AIM Pair Density Unavailable>") &&
             file_contains(out_path, "<End of WFX File>");

    (void)remove(out_path);
    free(mesh_xyz);
    free(mesh_w);
    free(rho);
    return ok ? 0 : 2;
}
