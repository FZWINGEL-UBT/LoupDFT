#pragma once
#include "numerics/direct_gaussian.hpp"
namespace ldft::molecular {
// A real spherical auxiliary function is a sparse weighted sum of Cartesian Gaussians.
struct FitFunction { int first, count; };
struct FitTerm { int gaussian; double coefficient; };
// Output column-major [auxiliary, pair]. In metric mode, pairs index the packed
// lower triangle of auxiliary functions; output has a single row.
cudaError_t fit_integrals(cudaStream_t stream, const Gaussian* gaussian, const Primitive* primitives,
                          int constant, const FitFunction* funcs, const FitTerm* terms, int naux,
                          bool metric, long long first, int count, double omega, double* out,const int* pairs=nullptr);
cudaError_t fit_derivative(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
                           const FitFunction* funcs,const FitTerm* terms,const int* ao_atom,const int* aux_atom,
                           int aux,const int* pairs,int count,int n,bool metric,double omega,
                           const double* weights,double* grad);
cudaError_t fit_metric_derivative(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
  const FitFunction* funcs,const FitTerm* terms,const int* owner,int aux,int first,int count,
  double omega,const double* weights,double* grad);
}

