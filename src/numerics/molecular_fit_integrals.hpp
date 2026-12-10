#pragma once
#include "numerics/direct_gaussian.hpp"
namespace ldft::molecular {
// A real spherical auxiliary function is a sparse weighted sum of Cartesian Gaussians.
struct FitFunction { int first, count; };
struct FitTerm { int gaussian; double coefficient; };
cudaError_t fit_three_center_ordered(cudaStream_t stream,const Gaussian* g,const Primitive* ps,
                          const FitFunction* funcs,const FitTerm* terms,int naux,long long first,
                          int count,double omega,double* out,const int* pairs,const int* order);
// Output column-major [auxiliary, pair]. In metric mode, pairs index the packed
// lower triangle of auxiliary functions; output has a single row.
cudaError_t fit_integrals(cudaStream_t stream, const Gaussian* gaussian, const Primitive* primitives,
                          int constant, const FitFunction* funcs, const FitTerm* terms, int naux,
                          bool metric, long long first, int count, double omega, double* out,const int* pairs=nullptr);
cudaError_t fit_derivative(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
                           const FitFunction* funcs,const FitTerm* terms,const int* ao_atom,const int* aux_atom,
                           int aux,const int* pairs,int count,int n,bool metric,double omega,
                           const double* weights,double* grad);
cudaError_t fit_charge_pair_bounds(cudaStream_t stream,const Gaussian* g,const Primitive* ps,
  const int* ids,int count,int n,const double* density,double* pref);
cudaError_t fit_charge_derivative(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
  const FitFunction* funcs,const FitTerm* terms,const int* ao_atom,const int* owner,
  int aux,const int* pairs,int count,int n,const double* density,const double* charges,double* grad);
cudaError_t fit_charge_derivative_budgeted(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
  const FitFunction* funcs,const FitTerm* terms,const int* ao_atom,const int* owner,
  int aux,const int* pairs,int count,int n,const double* density,const double* charges,double* grad,
  const double* pref,const double* local,double cutoff);
cudaError_t fit_metric_derivative_tile(cudaStream_t stream,const Gaussian* g,const Primitive* ps,int unit,
  const FitFunction* funcs,const FitTerm* terms,const int* owner,int row,int rows,int col,int cols,
  double omega,const double* weights,double* grad);
}

