/* Copyright (C) 2026 Eric Brown */
/**
 * @file    test_aim_direct.c
 * @brief   Offline unit test for SPARC optional AIM_DIRECT libaim 0.0.1 C17 bridge.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "aim_sparc_bridge.h"

int main(void) {
    const int32_t nx = 16, ny = 16, nz = 16;
    const int64_t np = (int64_t)nx * ny * nz;
    double *rho = (double *)calloc((size_t)np, sizeof(double));
    if (!rho) return 1;

    const double h = 0.25;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int64_t idx = (int64_t)i + (int64_t)j * nx + (int64_t)k * nx * ny;
                double x = (double)i * h;
                double y = (double)j * h;
                double z = (double)k * h;
                double r1 = sqrt((x - 1.5) * (x - 1.5) + (y - 2.0) * (y - 2.0) + (z - 2.0) * (z - 2.0));
                double r2 = sqrt((x - 2.5) * (x - 2.5) + (y - 2.0) * (y - 2.0) + (z - 2.0) * (z - 2.0));
                rho[idx] = 0.5 * exp(-2.0 * r1) + 0.5 * exp(-2.0 * r2);
            }
        }
    }

    int32_t bcs[3] = {1, 1, 1};
    double spacing[3] = {h, h, h};
    double origin[3] = {0.0, 0.0, 0.0};
    double inv_lat[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    double atom_xyz[6] = {1.5, 2.0, 2.0, 2.5, 2.0, 2.0};
    int32_t ncps = 0, euler = 0, nbrc[4] = {0, 0, 0, 0}, nbas = 0;
    double bN[2] = {0.0, 0.0}, bq[2] = {0.0, 0.0}, sumN = 0.0, cres = 0.0;

    int32_t rc = sparc_aim_run_direct(
        nx, ny, nz, bcs, spacing, origin, inv_lat, rho, 2, atom_xyz, 1.0e-8, 0,
        &ncps, &euler, nbrc, &nbas, bN, bq, &sumN, &cres);

#ifdef USE_AIM_DIRECT
    int ok = (rc == 0 && nbas == 2 && ncps >= 3 && euler == 1);
#else
    int ok = (rc == -8);
#endif
    free(rho);
    return ok ? 0 : 2;
}
