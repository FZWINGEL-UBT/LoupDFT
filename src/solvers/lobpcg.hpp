// Layer 4 (solvers): batched locally optimal block preconditioned conjugate gradient eigensolver
// (three blocks: Ritz vectors X, preconditioned residuals W, conjugate directions P), in single or
// double precision.
//
// Compared with a two-block Davidson step it adds the direction of the previous update, which turns
// steepest-descent convergence into conjugate-gradient convergence where the gap above the block is small.
// H P is kept consistent by applying to it every linear operation applied to P, so an iteration costs one
// Hamiltonian application per band. If [W, P] becomes ill-conditioned the conjugate block is dropped for
// that iteration. All channels take the same steps (batched GEMMs and factorisations). The small
// Rayleigh-Ritz and Gram matrices are always solved in double precision.
//
// The ten wavefunction-sized work blocks come from a WaveBlocks object. A single-precision and a
// double-precision solver can share one: the single-precision solver uses the first half of each block.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "operators/hamiltonian.hpp"
#include "solvers/eigensolver.hpp"

namespace ldft {

// Ten device blocks of nks * nband * npw_pad double-complex elements.
class WaveBlocks {
 public:
  static constexpr int kCount = 10;
  WaveBlocks(Device& dev, i64 elements);
  void* block(int i) const { return b_[i]; }
  i64 elements() const { return n_; }

 private:
  void* b_[kCount];
  i64 n_;
};

// Random starting vectors x[nks][nband][npw_pad], damped at large |k+G| (deterministic for a seed).
template <class R>
void random_start(Device& dev, const PwBasis& basis, int nks, int nband, unsigned seed, Cplx<R>* x);

// Orthonormalise the search blocks [W, P] (or W alone) of every channel, applying the same transformation
// to [HW, HP]. P and HP are first scaled to unit columns. Returns false if the block is ill-conditioned or
// rank deficient; with P that is decided before anything but the scaling is done.
template <class R>
bool orthonormalize_search_blocks(Device& dev, Cplx<R>* w, Cplx<R>* hw, Cplx<R>* p, Cplx<R>* hp, int nks, int nband,
                                  int npw, bool with_p);

template <class R>
class Lobpcg : public EigensolverT<R> {
 public:
  using C = Cplx<R>;
  Lobpcg(Device& dev, Hamiltonian& ham, int nband, WaveBlocks& blocks);

  int nband() const override { return nb_; }
  C* psi() override { return x_; }
  const std::vector<double>& eigenvalues() const override { return eps_; }
  void randomize(unsigned seed) override;
  EigenResult solve(const EigenOptions& opt) override;

  // Take over vectors held in the other precision (src lives in one of the shared blocks or elsewhere).
  template <class S>
  void adopt(const Cplx<S>* src);

 private:
  Device& dev_;
  Hamiltonian& ham_;
  WaveBlocks& blocks_;
  int nb_, nks_, npw_;
  C *x_, *hx_, *w_, *hw_, *p_, *hp_, *t1_, *t2_, *t3_, *t4_;
  double* d_eps_;
  std::vector<double> eps_;
};

}  // namespace ldft
