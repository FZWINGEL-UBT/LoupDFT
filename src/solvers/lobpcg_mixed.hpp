// Layer 4 (solvers): LOBPCG with double-precision Ritz vectors and single-precision search directions.
//
// Near self-consistency an eigensolver step is a small correction to vectors that are already good. Only
// the vectors X and H X need double precision then; the correction is the product of search directions
// and small coefficients, so its rounding error is scaled down by the size of the step:
//
//   * X and H X are held in double precision; the residual H X - X theta is formed in double precision
//     (theta: the Rayleigh quotients) and stored in single;
//   * the preconditioned residuals W, the conjugate directions P, H W and H P are single precision, and so
//     are their projections, their orthonormalisation and their blocks of the Rayleigh-Ritz matrix;
//   * the new block X c_x + V c_v (V = [W, P]) is made orthonormal exactly: the two terms that need double
//     precision, X^H (V c_v) and (V c_v)^H (V c_v), are measured with double-precision GEMMs and folded
//     into the coefficients, so that an iteration costs four double-precision GEMMs of band-block size
//     where the double-precision solver needs about fifty.
//
// What single precision leaves behind is an inconsistency between H X and H applied to X that grows with
// the steps taken (by about 1e-7 |H| |c_v| per iteration). H X is therefore recomputed in double precision,
// with a Rayleigh-Ritz rotation within the block, at the start of every solve and whenever the residual has
// fallen to 1/100 of its value at the last such refresh.
//
// Between solves only the local fields change (norm-conserving, no Hubbard term): the solver keeps the
// fields its H X belongs to and, at the next solve, adds the difference of the local operators applied to
// X in single precision, since the difference is small: FFT[(V_new - V_old) IFFT[X]], and for a meta-GGA
// the paired form of the Hamiltonian with the changes of A = V + (1/4) lap v_tau and of v_tau. The full
// double-precision application is then needed only when the 1/100 rule above asks for it, counted across
// solves.
//
// With an overlap operator S (ultrasoft and PAW data sets) X is S-orthonormal: S X is held in double
// precision beside H X and updated with it, S W, S P and the step's S T are single precision, the
// projections take S X, the residual is H X - S X theta and the new block's Gram matrix is Y^H S Y (from the
// tall product, never assembled from single-precision terms). The search vectors are made S-orthonormal as
// tall blocks. Such data sets have D_ij that change with the potential, so H X is recomputed in double
// precision at the start of every solve, and S X with it (the updates carry the drift of single-precision
// S T, so X is S-orthonormalised again first).
//
// The solver shares the WaveBlocks of the single-precision solver whose vectors it adopts.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "operators/hamiltonian.hpp"
#include "solvers/eigensolver.hpp"
#include "solvers/lobpcg.hpp"

namespace ldft {

class LobpcgMixed : public EigensolverT<double> {
 public:
  LobpcgMixed(Device& dev, Hamiltonian& ham, int nband, WaveBlocks& blocks);

  int nband() const override { return nb_; }
  c64* psi() override { return x_; }
  const std::vector<double>& eigenvalues() const override { return eps_; }
  void randomize(unsigned seed) override;
  EigenResult solve(const EigenOptions& opt) override;
  void hamiltonian_changed() override { hx_valid_ = false; }
  bool vectors_changed() override {
    need_ortho_ = true;
    hx_valid_ = false;
    return true;
  }

  // Take over single-precision vectors (src lives in one of the shared blocks or elsewhere).
  void adopt(const c32* src);

  // Double-precision recomputations of H X in the last solve (the one at its start included).
  int refreshes() const { return refreshes_; }
  // The projected eigenproblem of an iteration (up to three times the bands): 0 the batched routine, 1 the
  // single-matrix divide and conquer, 2 only its lowest pairs, which are all the step uses (real
  // wavefunctions only; see heev_lowest).
  void set_tail_eig(int method) { tail_eig_ = method; }
  // The search vectors of an iteration orthonormal in the small problem (the single-precision solver's
  // search metric) instead of as tall blocks; the tall blocks remain the fallback.
  void set_tail_metric(bool on) { tail_metric_ = on; }
  // The new block's normalisation: 0 from its Gram matrix assembled from X^H T and T^H T (two tall
  // double-precision products), 1 from the Gram matrix of the new vectors themselves (one; direct_update),
  // 2 as 1, but the converged bands' part from c, X_s^H T and T^H T in single precision while their steps are
  // small (the other bands' columns from Y^H Y; direct_update), the block's orthonormality restored once at
  // the end of a solve that did so. Default 1: with the other bands' columns exact, 2 saves nothing (PLAN.md,
  // r22: 1 to 4% slower on Si216, O2 and Si8 3x3x3).
  void set_tail_gram(int mode) { tail_gram_ = mode; }
  // With the direct Gram matrix: X c and H X c as a block-diagonal part of c in double precision (the
  // diagonal and the rotations inside degenerate levels) and the small rest in single precision, instead of
  // two double-precision products (falls back to those when the blocks are wide). 0 off, 1 in the update,
  // 2 also in the Rayleigh-Ritz rotation after H X is made consistent with the potential.
  void set_tail_rot(int mode) { tail_rot_ = mode; }
  // A block that is orthonormal to about single precision (the single-precision phase's, handed over) is
  // orthonormalised by its double-precision Gram matrix and a single-precision correction X + X_s (R^-1 - 1)
  // instead of two Cholesky QR passes with triangular solves in double precision; blocks further from
  // orthonormal take those passes.
  void set_tail_ortho(bool on) { tail_ortho_ = on; }

 private:
  void assign(int xblock);
  bool orthonormalize_near(bool real);
  // A failed factorisation leaves X untouched. All ranks reject the step together.
  int restore_orthonormality(bool real, Comm* comm);
  int restore_s_orthonormality(bool real, Comm* comm);
  int direct_update(bool real, c64* cx, c32* cross, c64* gram, c64* inverse, c32* correction, int nconv,
                    bool& used_single_gram, Comm* comm);
  EigenResult restart_double(const EigenOptions& opt, int completed, int bad);

  Device& dev_;
  Hamiltonian& ham_;
  WaveBlocks& blocks_;
  int nb_, nks_, npw_;
  c64 *x_, *hx_, *t1_, *t2_;
  c32 *w_, *hw_, *p_, *hp_, *tp_, *thp_, *xs_, *hxs_, *rs_;
  // with an overlap operator (the solver's own arrays, not shared blocks): S X and a work block for it in
  // double precision; S W, S P, S T and S X in single precision
  c64 *sx_ = nullptr, *t3_ = nullptr;
  c32 *sw_ = nullptr, *sp_ = nullptr, *tsp_ = nullptr, *sxs_ = nullptr;
  double* d_eps_;
  std::vector<double> eps_;
  bool need_ortho_ = true;
  int refreshes_ = 0;
  int tail_eig_ = 2;
  bool tail_metric_ = true;
  int tail_gram_ = 1;
  int tail_rot_ = 2;
  bool tail_ortho_ = true;
  double* v_prev_ = nullptr;   // the local field H X was last made consistent with [nspin][nfft]
  double* vtau_prev_ = nullptr;  // and the v_tau, when there was one (prev_tau_)
  bool prev_tau_ = false;
  bool hx_valid_ = false;      // hx_ = H[v_prev_] x_ up to the drift the refresh rule bounds
  double r_full_ = 0.0;        // residual right after the last double-precision application
};

}  // namespace ldft
