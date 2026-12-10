#pragma once
#include <cublas_v2.h>
#include "numerics/direct_gaussian.hpp"
namespace ldft::molecular {
// Tile of weighted Cartesian integration points in Bohr. Buffers reside on device.
// Scratch: 12 * nao * ngrid doubles. E and V are accumulators, zero before first tile.
// The caller owns the BLAS handle and sets its stream and host pointer mode.
cudaError_t xc_tile(cublasHandle_t blas,const Gaussian* basis,int nao,const Primitive* p,
                    const double* xyzw,int ngrid,const double* density,double* scratch,
                    double* energy,double* potential,const double* occupied=nullptr,int nocc=0,
                    float* single_potential=nullptr);
cudaError_t xc_tile_anchor(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
                    const double* points,int ng,const double* den,double* scratch,double* energy,double* v,
                    const double* occupied,int nocc,float* single_potential,double* save_weights,const double* base_weights,bool lower_only=false);
cudaError_t xc_tile_anchor(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
                    const double* points,int ng,const double* den,double* scratch,double* energy,double* v,
                    const double* occupied,int nocc,float* single_potential,double* save_weights,const double* base_weights,bool lower_only,bool occupied_action);
cudaError_t xc_force_tile_cached(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
  const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,const double* points,int ng,
  const double* occ,int no,double* scratch,double* energy,double* grad,const double2* pairs,bool adjusted);
cudaError_t xc_force_tile_cached(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
  const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,const double* points,int ng,
  const double* occ,int no,double* scratch,double* energy,double* grad,const double2* pairs,bool adjusted,bool compact,bool bounded);
cudaError_t xc_force_tile_cached(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
  const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,const double* points,int ng,
  const double* occ,int no,double* scratch,double* energy,double* grad,const double2* pairs,bool adjusted,bool compact,bool bounded,float* work);
cudaError_t pbe_seed_tile(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* ps,
                          const double* points,int ng,const double* density,double* scratch,double* energy,double* v);
cudaError_t xc_force_tile(cublasHandle_t blas,const Gaussian* basis,int n,const Primitive* p,
  const Nucleus* atoms,int nat,const int* ao_owner,const int* grid_owner,const double* points,int ng,
  const double* occ,int no,double* scratch,double* energy,double* grad);
}
