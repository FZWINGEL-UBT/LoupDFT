// Layer 5: finite-band orbital TenXC in a supplied orthonormal plane-wave subspace.
#pragma once
#include <array>
#include <vector>

#include "core/types.hpp"
#include "operators/periodic_exchange.hpp"

namespace ldft {
class System;
class TenXcLocalOperator;

// Fixed-gauge Pulay histories shared by the projected Fock and full-PW fixed-point solves.
// Fill value() and error() on device, then mix their history into a distinct device buffer.
class GksPulay {
 public:
  static constexpr int history = 6;
  struct Weights { double c[history]{}; };
  GksPulay(Arena& arena, i64 size, int capacity = history);
  c64* value() const { return values_ + next_ * size_; }
  c64* error() const { return errors_ + next_ * size_; }
  bool mix(Device& dev, c64* out);
  void reset() { used_ = next_ = 0; }

 private:
  Weights weights(int last);
  i64 size_;
  int capacity_, used_ = 0, next_ = 0;
  double gram_[history][history]{};
  c64 *values_, *errors_;
};

struct GksResult {
  // Hartree per cell. Exchange and semilocal components are unscaled. e_base excludes singles.
  double e_one, e_hartree, e_ewald, e_x_lr, e_x_sr, e_x_sr_semilocal, e_c_sr_semilocal;
  double e_scf, e_base, e_c_rse;
  double gap, last_de;  // reference indirect gap and last signed change of reference energy
  // Max-k Frobenius norms, Ha. The band-space solve gates only the occupied–virtual block;
  // outside_residual measures the complementary occupied coupling OUTSIDE the retained space.
  double residual, outside_residual;
  // Full plane-wave norms of (1-P_occ)H psi_occ and (1-P_vir)H psi_vir respectively.
  double full_residual, virtual_residual;
  int iterations;
  std::vector<double> energies;  // [nk][nbands] canonical reference eigenvalues, not target Fock energies
};

// Shared exact evaluations for both orbital spaces. kpsi, when supplied, also receives the
// signed exchange part of hpsi. All wave buffers have the same size and layout as psi.
ExxResult gks_apply(System& s, TenXcLocalOperator& local, const std::array<int, 3>& mesh, int nocc,
                    const c64* psi, c64* hpsi, bool target, GksResult& r, c64* kpsi = nullptr);
void gks_check_basis(System& s, const c64* psi);
void gks_residuals(System& s, int nocc, const c64* psi, const c64* hpsi, GksResult& r, c64* work = nullptr);
// On entry hpsi is the exact current reference action. Canonicalizes psi in place, consumes hpsi,
// computes the target and singles, and leaves reference eigenvalues and diagnostics in r.
void gks_finish(System& s, TenXcLocalOperator& local, const std::array<int, 3>& mesh, int nocc,
                c64* psi, c64* hpsi, GksResult& r);

// The caller validates the current parent SCF and full uniform mesh, and owns the output device
// buffer psi[nk][nbands][npw_pad] in solver layout (half sphere for real Gamma). The entire retained
// span defines the Galerkin problem; the parent's empty states need not be converged eigenvectors.
GksResult periodic_gks(System& s, c64* psi, const std::array<int, 3>& mesh, int nocc, int max_iter,
                       double etol, double gtol);
}  // namespace ldft
