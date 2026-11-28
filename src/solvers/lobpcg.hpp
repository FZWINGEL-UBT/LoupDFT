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

// The bands an iteration searches along (EigenOptions::shrink): those whose weighted residual is above a
// fifth of the target and the first two from band nconv on. Returns the search width: nband (all bands;
// `selected` untouched) or the largest number of wanted bands of a channel, in fours (the transforms are
// planned per batch size), with selected[nks][width] ascending per channel; a channel with fewer wanted
// bands takes its largest other residuals along. norms: squared residual norms [nks][nband].
int select_search_bands(const EigenOptions& opt, const std::vector<double>& norms, int nks, int nband, int nconv,
                        std::vector<i32>& selected);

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

// Orthonormalise the search blocks W and (with_p) P of every channel, applying the same transformations to
// H W and H P. W is orthonormalised first, P is scaled to unit columns, projected against W and then
// orthonormalised. Each block goes through two tiers:
//   1. Cholesky QR twice, if the Gram matrix factorises with a diagonal that is not small;
//   2. otherwise the eigen-decomposition of the Gram matrix (in double precision): directions whose
//      eigenvalue is below a threshold are removed, the rest scaled to unit length.
// Tier 2 always succeeds. Removed directions leave zero columns; alive_w / alive_p[nks][nband] (device) are
// 1 for the columns that remain and 0 for those. Linearly dependent residuals (many nearly degenerate
// bands; measured on a Li supercell with 16 semicore bands, where single-precision Cholesky QR failed
// even with a shift) and residuals that vanish (converged bands) are thereby taken out of the search space
// instead of stopping the solver.
// scratch: nks * nband * npw elements of work space.
// Diagonal entry (Ha) given to a removed column in the Rayleigh-Ritz matrix: above every band energy, so
// that its decoupled Ritz value is never among the wanted ones, and no larger. The dense eigensolver's
// absolute error scales with the largest entry: with 1e8 here the wanted eigenpairs lost eight digits and
// SCF runs stalled at eigen-residuals of 3e-7 (measured on Li54 and Si64, 28 Nov 2026).
inline constexpr double kDeadColumnEnergy = 1.0e3;

template <class R>
void orthonormalize_search_blocks(Device& dev, Cplx<R>* w, Cplx<R>* hw, Cplx<R>* p, Cplx<R>* hp, int nks, int nband,
                                  int npw, bool with_p, Cplx<R>* scratch, double* alive_w, double* alive_p,
                                  bool real = false, Cplx<R>* sw = nullptr, Cplx<R>* sp = nullptr);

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
  // Single-precision solver with real wavefunctions: solve the Rayleigh-Ritz problems in single precision
  // (default) or in double precision.
  void set_fp32_ritz(bool on) { fp32_ritz_ = on; }

 private:
  Device& dev_;
  Hamiltonian& ham_;
  WaveBlocks& blocks_;
  int nb_, nks_, npw_;
  C *x_, *hx_, *w_, *hw_, *p_, *hp_, *t1_, *t2_, *t3_, *t4_;
  // with an overlap operator (ultrasoft): S X, S W, S P carried like H X, H W, H P, and two more targets
  C *sx_ = nullptr, *sw_ = nullptr, *sp_ = nullptr, *t5_ = nullptr, *t6_ = nullptr;
  double* d_eps_;
  std::vector<double> eps_;
  bool fp32_ritz_ = true;
};

}  // namespace ldft
