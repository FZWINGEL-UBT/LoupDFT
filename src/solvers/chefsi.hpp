// Layer 4 (solvers): Chebyshev-filtered subspace iteration, batched over the (k, spin) channels.
//
// One iteration filters the block with a degree-m Chebyshev polynomial of H that damps the spectrum above
// the wanted bands (scaled three-term recurrence of Zhou and Saad), orthonormalises it once and does one
// nband x nband Rayleigh-Ritz step. The polynomial sweep is back-to-back H applications with no
// factorisation or host round trip in between. Bounds per channel: the upper end of the spectrum from a
// few Lanczos steps, the lower filter edge from the highest Ritz value of the block.
// Degree 0: adaptive. Each iteration takes the degree that would bring the slowest wanted band still above
// the tolerance down to it: a band at t = (eps - c) / e (|t| > 1 below the damped interval) gains
// |t| + sqrt(t^2 - 1) a degree against the interval, so it needs log(residual / tol) / log of that
// (Zhou and Saad; ChASE takes the same estimate per vector). Between kMinDegree and kMaxDegree.
// With an overlap operator (ultrasoft and PAW data sets) the filter is a polynomial of S^-1 H, which is
// self-adjoint in the S inner product (S^-1 by Woodbury, Hamiltonian::apply_s_inv); the Rayleigh-Ritz step
// orthonormalises plainly first (the filtered block is ill-conditioned), then in the S metric, and the
// Lanczos bounds run in the S inner product. One more block (S x).
// Real wavefunctions at Gamma (a Hamiltonian on the half sphere): the block products are real GEMMs
// (wave_gemm) and the Rayleigh-Ritz problem is real symmetric.
// The filter in single precision (single_filter). With A = H (or S^-1 H), a Ritz pair (x, eps) and its
// residual r = A x - eps x, the filtered vector is p(A) x = p(eps) x + d: the scalars c_k = p_k(eps) follow
// the recurrence at eps, and d_k = y_k - c_k x follows it with a source,
//   d_1 = (sigma_1 / e) r,   d_k = a_k (A - c) d_{k-1} - b_k d_{k-2} + a_k c_{k-1} r.
// d is of the size of the residual, so computing it in single precision leaves an error relative to the
// residual, not to the vector: every application of H inside the filter is single precision down to
// convergence, and the block is c_m x (double) + d. The Rayleigh-Ritz step stays double. Four
// single-precision blocks (two double ones) more.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "operators/hamiltonian.hpp"
#include "solvers/eigensolver.hpp"

namespace ldft {

// Extremal estimates from a short Lanczos run on each channel. They include the last Lanczos residual;
// these are estimates, not certified bounds for the whole operator.
struct ChefsiSpectrum {
  double low, high;
};
std::vector<ChefsiSpectrum> chefsi_spectrum(Device& dev, Hamiltonian& ham, const KSlice* slice, int steps, unsigned seed);

class Chefsi : public Eigensolver {
 public:
  // single_filter: the polynomial in single precision (the Hamiltonian's projectors need their
  // single-precision table), see the notes above.
  Chefsi(Device& dev, Hamiltonian& ham, int nband, int degree, bool single_filter = false);
  bool single_filter() const { return single_; }

  int nband() const override { return nb_; }
  c64* psi() override { return x_; }
  const std::vector<double>& eigenvalues() const override { return eps_; }
  void randomize(unsigned seed) override;
  EigenResult solve(const EigenOptions& opt) override;

  static constexpr int kMinDegree = 4, kMaxDegree = 40;
  int degree() const { return degree_; }  // 0: adaptive
  int last_degree() const { return last_degree_; }  // of the last filter applied
  // (public: device lambdas) one filter of the given degree in single precision; par[nks][3] = c, e, sigma_1
  void filter_single(int degree, const std::vector<double>& par, const double* d_par, double* d_coef);

 private:
  Device& dev_;
  Hamiltonian& ham_;
  int nb_, nks_, npw_, degree_;
  int last_degree_ = 0;
  c64 *x_, *y_, *z_, *hx_;
  c64* sx_ = nullptr;  // S x, with an overlap operator
  bool ov_ = false;
  bool real_ = false;  // real wavefunctions at Gamma (the Hamiltonian's basis is a half sphere)
  bool single_ = false;
  c32 *x32_ = nullptr, *y32_ = nullptr, *z32_ = nullptr, *r32_ = nullptr;  // the filter's blocks, single precision
  double* d_band_ = nullptr;  // [nks][nband]: the scalar the residual enters the recurrence with
  double* d_eps_;
  std::vector<double> eps_;
  bool have_ritz_ = false;
};

}  // namespace ldft
