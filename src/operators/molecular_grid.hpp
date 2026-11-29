#pragma once
#include <cublas_v2.h>
#include "numerics/direct_gaussian.hpp"
namespace ldft::molecular {
// Tile of weighted Cartesian integration points in Bohr. Buffers reside on device.
// Scratch: 12 * nao * ngrid doubles. E and V are accumulators, zero before first tile.
// The caller owns the BLAS handle and sets its stream and host pointer mode.
cudaError_t xc_tile(cublasHandle_t blas,const Gaussian* basis,int nao,const Primitive* p,
                    const double* xyzw,int ngrid,const double* density,double* scratch,
                    double* energy,double* potential,const double* occupied=nullptr,int nocc=0);
cudaError_t xc_force_tile(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
  const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,const double* points,int ng,
  const double* occ,int no,double* scratch,double* energy,double* grad);
}
