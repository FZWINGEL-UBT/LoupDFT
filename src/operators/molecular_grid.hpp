#pragma once
#include "core/gpu_api.hpp"
#include "numerics/direct_gaussian.hpp"
namespace ldft::molecular {
// Tile of weighted Cartesian integration points in Bohr. Buffers reside on device.
// Scratch: 12 * nao * ngrid doubles. E and V are accumulators, zero before first tile.
// The caller owns the BLAS handle and sets its stream and host pointer mode.
gpuError_t xc_tile(gpublasHandle_t blas,const Gaussian* basis,int nao,const Primitive* p,
                    const double* xyzw,int ngrid,const double* density,double* scratch,
                    double* energy,double* potential);
}
