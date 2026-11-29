#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace ldft::molecular {
// Cartesian basis functions are contracted, unnormalised monomials times exp(-alpha*r^2).
// The supplied coefficients include primitive and contraction normalization.
struct Gaussian { double center[3]; int power[3], first, count; };
struct Primitive { double exponent, coefficient; };
struct Quartet { int a,b,c,d; };
struct Nucleus { double center[3], charge; };
// One Coulomb self-norm per unique AO pair, packed by a*(a+1)/2+b with b<=a.
cudaError_t schwarz_bounds(cudaStream_t stream,const Gaussian* basis,const Primitive* primitives,
                           int nao,double* bounds);

// Row-major Cartesian overlap, kinetic and nuclear-attraction matrices, in atomic units.
cudaError_t one_electron(cudaStream_t stream, const Gaussian* basis, int nao,
                         const Primitive* primitives, const Nucleus* atoms, int natoms,
                         double* overlap, double* kinetic, double* attraction);

// All pointers refer to device storage. Supply each unique eightfold-symmetric quartet
// once. J and K are accumulated in row-major arrays and must be zeroed by the caller.
// K uses short_exchange/r + (long_exchange-short_exchange)*erf(omega*r)/r.
// Supported orbital angular momentum is s through f (all CHNO def2-TZVPPD shells).
cudaError_t direct_jk(cudaStream_t stream, const Gaussian* basis, const Primitive* primitives,
                      const Quartet* quartets, int count, const double* density, int nao,
                      double omega, double short_exchange, double long_exchange,
                      double* coulomb, double* exchange);
// Atomic gradient of E_ee = Tr[D(J - K/2)]/2 for symmetric spin-summed D.
cudaError_t direct_jk_gradient(cudaStream_t stream,const Gaussian* basis,const Primitive* primitives,
                               const Quartet* quartets,int count,const int* ao_to_atom,
                               const double* density,int nao,double omega,double short_exchange,
                               double long_exchange,double* atomic_gradient);
cudaError_t one_electron_gradient(cudaStream_t stream,const Gaussian* g,int n,const Primitive* p,
                                  const Nucleus* atoms,int nat,const int* owner,const double* density,
                                  const double* weighted,double* grad);
}
