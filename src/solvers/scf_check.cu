// Layer 4 (solvers): the residual of the converged bands in the Hamiltonian rebuilt at the SCF's output state
// (the second review's precision programme, PLAN.md section 10).
//
// The SCF converges with H built from the mixed input density; its bands are eigenvectors of that H. The
// state a label stands for is the output density's: this check rebuilds V_eff (and v_tau, the screened D of
// ultrasoft and PAW data sets with the output becsum's D1, the Hubbard potential of the output occupations)
// from it and measures how far the bands are from spanning an invariant subspace of that H:
//
//   R = H X - S X (X^H H X),   r = max_b f_b |R_b|,
//
// with X the solver's bands made S-orthonormal again (a copy), f_b the band's filling (0 .. 1; empty bands do
// not enter the density). Invariant under rotations of X. The bands' own departure from orthonormality,
// max |X^H S X - 1|, is reported beside it: the density is built from them as if it were zero.
// Afterwards the Hamiltonian holds the input potential again, as the forces and the stress expect.
#include <algorithm>
#include <cmath>
#include <vector>
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "solvers/scf.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

std::pair<double, double> ScfDriver::output_residual(const std::vector<double>& occ, const std::vector<double>& pb_out,
                                                     const std::vector<double>& ns_out) {
  ScopedTimer timer(dev_, "residual at the output density");
  const i64 n = grid_.nfft();
  const int nspin = nspin_;
  const int nks = ham_.nks(), m = davidson_.nband();
  const int npw = ham_.basis().npw_pad();
  const bool real = ham_.basis().gamma_half();
  const double g = 2.0 / nspin;
  const i64 sx = static_cast<i64>(m) * npw, len = nks * sx, sg = static_cast<i64>(m) * m, nvec = static_cast<i64>(nks) * m;
  if (occ.size() != static_cast<std::size_t>(nvec)) return {std::nan(""), std::nan("")};

  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  double* veff = ar.alloc<double>(static_cast<i64>(nspin) * n);
  double* vtau = tau_out_ ? ar.alloc<double>(static_cast<i64>(nspin) * n) : nullptr;
  c64* x = ar.alloc<c64>(len);
  c64* hx = ar.alloc<c64>(len);
  c64* sxv = aug_ ? ar.alloc<c64>(len) : nullptr;
  c64* gram = ar.alloc<c64>(nks * sg);
  double* norms = ar.alloc<double>(nvec);

  // the bands, their departure from (S-)orthonormality, and a copy made orthonormal
  dev_.copy(x, davidson_.psi(), static_cast<std::size_t>(len) * sizeof(c64));
  double orth_err = 0.0;
  if (aug_) {
    ham_.apply_s(x, sxv, m);
    wave_gemm(dev_, real, 'C', 'N', m, m, npw, c64{1, 0}, x, npw, sx, sxv, npw, sx, c64{0, 0}, gram, m, sg, nks);
    std::vector<c64> gh(static_cast<std::size_t>(nks) * sg);
    dev_.download(gh.data(), gram, gh.size() * sizeof(c64));
    for (int k = 0; k < nks; ++k)
      for (int j = 0; j < m; ++j)
        for (int i = 0; i < m; ++i) {
          const c64 v = gh[static_cast<std::size_t>(k) * sg + i + static_cast<std::size_t>(j) * m];
          const double re = v.re - (i == j ? 1.0 : 0.0);
          orth_err = std::max(orth_err, std::sqrt(re * re + v.im * v.im));
        }
    orthonormalize_s(dev_, x, sxv, nks, m, npw, real);
    ham_.apply_s(x, sxv, m);
  } else {
    orth_err = orthonormality_error(dev_, x, nks, m, npw, real);
    orthonormalize(dev_, x, nks, m, npw, real);
  }

  potential_.compute(rho_out_, veff, tau_out_, vtau);
  ham_.set_potential(veff, vtau);
  if (hubbard_ && !ns_out.empty()) hubbard_->set_potential(ns_out);
  std::vector<double> dsave;
  if (aug_) {
    dsave = dmat_;
    std::vector<double> dm;
    aug_->screened_d(veff, dm);
    if (paw_ && !pb_out.empty()) {
      std::vector<double> d1;
      paw_->evaluate(pb_out, &d1);
      paw_->symmetrize(d1);
      for (std::size_t i = 0; i < dm.size(); ++i) dm[i] += d1[i];
    }
    nonlocal_->set_dmat(dm);
  }

  ham_.apply(x, hx, m);
  // gram = X^H H X; hx -= S X gram
  wave_gemm(dev_, real, 'C', 'N', m, m, npw, c64{1, 0}, x, npw, sx, hx, npw, sx, c64{0, 0}, gram, m, sg, nks);
  wave_gemm(dev_, real, 'N', 'N', npw, m, m, c64{-1, 0}, aug_ ? sxv : x, npw, sx, gram, m, sg, c64{1, 0}, hx, npw,
            sx, nks);
  const c64* r = hx;
  // (real vectors on the half sphere: the other half doubles every coefficient's weight but G = 0's)
  const double fac = real ? 2.0 : 1.0;
  reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 q) {
    const double re = r[v * npw + q].re, im = r[v * npw + q].im;
    return fac * (re * re + im * im);
  }, norms);
  std::vector<double> h(nvec);
  dev_.download(h.data(), norms, nvec * sizeof(double));
  double worst = 0.0;
  for (i64 v = 0; v < nvec; ++v) worst = std::max(worst, std::min(1.0, std::fabs(occ[v]) / g) * std::sqrt(h[v]));

  // the input state back
  ham_.set_potential(veff_, vtau_);
  if (aug_) nonlocal_->set_dmat(dsave);
  return {worst, orth_err};
}

}  // namespace ldft
