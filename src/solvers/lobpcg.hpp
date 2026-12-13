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
#include <functional>
#include <vector>

#include "core/device.hpp"
#include "numerics/distributed_ritz.hpp"
#include "operators/hamiltonian.hpp"
#include "solvers/eigensolver.hpp"

namespace ldft {

// Both LOBPCG solvers decide convergence and the width of the next search from the same
// residuals. Only if the iteration continues do they need to fill the search indices.
class LobpcgSearch {
 public:
  LobpcgSearch(const EigenOptions& opt, int nks, int nb, int nconv, bool allow_shrink = true, int first = 0);
  // Squared norms [nks][nb]; reuse their square roots when the solver already reports them.
  double measure(const std::vector<double>& norms, const double* lengths = nullptr);
  // nb (all bands; selected untouched) or the widest channel rounded up to four.
  // selected[nks][width] is ascending, padded with the largest other residuals.
  int select(const std::vector<double>& norms, std::vector<i32>& selected);

 private:
  const EigenOptions& opt_;
  int nks_, nb_, nconv_, first_, widest_ = 0;
  std::vector<char> wanted_;
  std::vector<int> others_;
};

// The single-precision search metric for the mixed solver's tail (LobpcgMixed::set_tail_metric): U with
// (V U)^H (V U) = 1 for V = [W, P] (false: none, make the tall blocks orthonormal); the Ritz matrix a[nks][m][m]
// (m = nb + d) of [X, V] turned into that of [X, V U] (the X corner stays in double precision); the search
// rows coef[nks][nb][d] of its eigenvectors back to coefficients of V.
bool mixed_search_metric(Device& dev, bool real, int nks, int na, int npw, bool have_p, const c32* w, const c32* p,
                         c32* u, double* alive);
void mixed_whiten_ritz(Device& dev, bool real, int nks, int nb, int d, c64* a, const c32* u);
void mixed_unwhiten_coefficients(Device& dev, bool real, int nks, int nb, int d, c32* coef, const c32* u);

// Ten device blocks of nks * nband * npw_pad double-complex elements.
class WaveBlocks {
 public:
  static constexpr int kCount = 10;
  WaveBlocks(Device& dev, i64 elements);
  void* block(int i) const { return b_[i]; }
  i64 elements() const { return n_; }
  // The precision phases share one device grid, not one per step.
  DistributedRitz distributed_ritz;

 private:
  void* b_[kCount];
  i64 n_;
};

// Random starting vectors x[nks][nband][npw_pad], normal coefficients damped by 1 / (1 + |k+G|^2 / 2): the
// stream of std::normal_distribution over std::mt19937_64(seed), drawn on the GPU or on the host (the same
// numbers; random_start.cu). where: 1 the GPU, 0 the host, -1 the process default (set_random_start_gpu,
// initially the GPU). The GPU falls back to the host when its scratch does not fit in the arena.
template <class R>
void random_start(Device& dev, const PwBasis& basis, int nks, int nband, unsigned seed, Cplx<R>* x, int where = -1,
                  const KSlice* slice = nullptr);
void set_random_start_gpu(bool on);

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
void orthonormalize_search_blocks(Device& dev, Cplx<R>*& w, Cplx<R>*& hw, Cplx<R>*& p, Cplx<R>*& hp, int nks, int nband,
                                  int npw, bool with_p, Cplx<R>*& scratch, double* alive_w, double* alive_p,
                                  bool real, Cplx<R>* sw = nullptr, Cplx<R>* sp = nullptr);

template <class R>
class Lobpcg : public EigensolverT<R> {
 public:
  using C = Cplx<R>;
  Lobpcg(Device& dev, Hamiltonian& ham, int nband, WaveBlocks& blocks);
  // out of line: HIP-Clang otherwise infers the implicit virtual destructor of the explicit instantiations
  // as host+device and rejects std::vector's host-only destructor in it (ROCm 7.2)
  ~Lobpcg() override;

  int nband() const override { return nb_; }
  C* psi() override { return x_; }
  const std::vector<double>& eigenvalues() const override { return eps_; }
  void randomize(unsigned seed) override;
  EigenResult solve(const EigenOptions& opt) override;
  // A fixed Hermitian addition for this solve only: hx += A x first on the complete
  // starting block after QR, then on search directions. Never stored in the Hamiltonian.
  // For an invariant lowest prefix of the combined operator, keep those columns in
  // Rayleigh-Ritz but search and test only the remaining bands (norm-conserving).
  using ExtraAction = std::function<void(const C* x, C* hx, int nband)>;
  EigenResult solve_with_extra(const EigenOptions& opt, const ExtraAction& add, int locked = 0);
  // Public for device lambdas. The ordinary solve compiles out both additional applications.
  template <bool WithExtra>
  EigenResult solve_impl(const EigenOptions& opt, const ExtraAction* add, int locked = 0);
  bool vectors_changed() override { return true; }  // (each solve starts by orthonormalising its block)
  // |H x - eps x| of every vector [nks][nband] at the last residual test of the last solve (LOBPCG
  // solves only): System::label_packed judges each frame by its own channels
  const std::vector<double>& residual_norms() const { return res_norms_; }
  // RMM-DIIS (Wood and Zunger 1985; Kresse and Furthmueller 1996), what solve() does for opt.rmm > 0
  // without an overlap operator (rmm_diis.cu): a Rayleigh-Ritz step in span X, then for every band apart
  // the residual minimised, min |(H - e) x| / |x| with e its Rayleigh quotient, over x0 and the successive
  // preconditioned residuals (opt.rmm of them, one application of H each), then the Rayleigh-Ritz step in
  // the span of the new vectors with their overlap. No subspace problem of the search block (3 nband) and
  // no orthonormalisation of search blocks: what a step of a molecular dynamics frame near its states pays
  // per iteration of solve().
  EigenResult solve_rmm(const EigenOptions& opt);

  // Take over vectors held in the other precision (src lives in one of the shared blocks or elsewhere).
  template <class S>
  void adopt(const Cplx<S>* src);
  // Single-precision solver with real wavefunctions: solve the Rayleigh-Ritz problems in single precision
  // (default) or in double precision.
  void set_fp32_ritz(bool on) { fp32_ritz_ = on; }
  // The search vectors V = [W, P] of an iteration (single precision, no overlap matrix): 0 made orthonormal
  // as tall blocks (two Cholesky QR passes on W and on P, each rotating the block and its H image);
  // 1 left as they are and made orthonormal in the small problem: with their Gram matrix G = V^H V scaled
  // to a unit diagonal and U from its Cholesky factor, U^H G U = 1, the blocks X^H H V and V^H H V of the
  // Rayleigh-Ritz matrix become (X^H H V) U and U^H (V^H H V) U, and the search coefficients it returns
  // are multiplied by U: three tall products for the Gram matrix instead of twelve and no rotated block
  // (the tall orthonormalisation remains the fallback when the scaled Gram matrix has no good factor);
  // 2 also takes the blocks known at a fixed Hamiltonian from what they are: X^H H X is the diagonal of
  // the Ritz values, and X^H H P vanishes for the projected conjugate directions (eighth external review,
  // 28 Nov 2026: 3 to 6% of an SCF on 64-atom cells at the same applications of H).
  void set_search_metric(int mode) { search_metric_ = mode; }
  // The new X as X c_x + P_new instead of a product of every block with its X rows (solve).
  void set_conj_reuse(bool on) { conj_reuse_ = on; }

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
  std::vector<double> res_norms_;
  bool fp32_ritz_ = true;
  int search_metric_ = 2;
  bool conj_reuse_ = true;
};

}  // namespace ldft
