// Layer 4 (solvers): density mixing on the density sphere (device).
//
// The mixed variables are the charge rho = rho_up + rho_dn and, for nspin = 2, the magnetisation
// m = rho_up - rho_dn, as coefficients on the density sphere. Anderson (Pulay) mixing over a history of
// residuals R = rho_out - rho_in, with inner products weighted by the Coulomb-emphasising metric
// (G^2 + q1^2) / G^2, and the preconditioned step
//   charge:        alpha G^2 / (G^2 + q0^2)   (Kerker; q0 = 0 gives plain linear mixing)
//   magnetisation: alpha_mag                   (no long-wavelength suppression)
// The history is restarted when its Gram matrix becomes ill-conditioned.
//
// LDOS preconditioning (Herbst and Levitt, J. Phys.: Condens. Matter 33, 085503 (2021)): in a metal the
// density responds to a potential change V roughly by chi0 V = -D(r) V(r) + D(r) int D V / int D, with D
// the local density of states at the Fermi level. The charge step is then alpha times the solution y of
//   (1 - chi0 v_c) y = R,   v_c the Coulomb kernel,
// found by GMRES on the density sphere. Where D vanishes (vacuum, a gap) the step is the plain one; in the
// metal it is screened: the long-wavelength charge sloshing of slabs and elongated cells is damped
// without a parameter. It replaces the Kerker filter when an LDOS is given.
//
// Auxiliary quantities (the Hubbard occupations of DFT+U) can ride along: a host vector that enters the
// inner products with the weight 1 / Omega^2 per element (an occupation counts like the density n / Omega),
// is combined with the same Anderson coefficients and takes the step alpha.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "operators/rho_grid.hpp"

namespace ldft {

struct MixerOptions {
  // Charge mixing fraction; < 0: automatic, 0.9 with a Kerker filter and 0.6 without.
  double alpha = -1.0;
  double alpha_mag = 1.0;  // magnetisation mixing fraction
  // Bohr^-1; 0: no Kerker damping; < 0: automatic (resolve_mixer): kerker_auto_q0 for fixed occupations (the
  // metals have the LDOS rule below) in a cell with reciprocal vectors shorter than kerker_gmin and without
  // vacuum (fewer than vacuum_fraction of the grid points below vacuum_rho in the starting density), else 0.
  // A bulk insulator screens its long-wavelength response (Si: epsilon about 12), and the plain step
  // overshoots there by that factor; G^2 / (G^2 + q0^2) at q0 = 0.65 brings it to about 1 / epsilon at the
  // shortest G of Si216. In vacuum the response is unscreened and the filter only slows the steps (water in
  // an 8 A box: 19 steps instead of 13), and small cells have no long wavelengths to damp.
  double kerker_q0 = -1.0;
  double kerker_auto_q0 = 0.65;   // Bohr^-1
  double kerker_gmin = 0.45;      // Bohr^-1 (cells longer than about 14 Bohr)
  double vacuum_rho = 1e-4;       // electrons / Bohr^3
  double vacuum_fraction = 0.02;
  double metric_q1 = 0.8;  // Bohr^-1 (about 1.5 A^-1)
  int history = 8;
  int fcc_repeats = 0;  // N repeats per conventional FCC axis; 0 uses one fit for the full density sphere
  // LDOS preconditioning of the charge step (needs a smearing): 1 on, 0 off, -1 automatic: on when the cell
  // has reciprocal vectors shorter than ldos_gmin. Measured (PLAN.md): it saves a third of the SCF steps of
  // metal slabs against a Kerker filter, and costs twice the steps in small bulk cells, where every G is
  // large and the local model screens too much.
  int ldos = -1;
  double ldos_gmin = 0.6;  // Bohr^-1
  int ldos_model = 1;      // 1: the local density of states; 2: its cell average everywhere (a Kerker filter
                           // with q0^2 = 4 pi D, for comparison)
  double aux_weight = 1.0; // weight of auxiliary quantities in the inner products, in units of 1 / Omega^2
};

// The automatic choices of opt (kerker_q0 < 0, alpha < 0) for a cell whose shortest reciprocal vector is gmin,
// with fixed occupations or not, and the fraction of its grid points in vacuum.
MixerOptions resolve_mixer(const MixerOptions& opt, double gmin, bool fixed_occupations, double vacuum);

class Mixer {
 public:
  Mixer(Device& dev, const PwBasis& basis, int ncomp, const MixerOptions& opt);

  // x_in, x_out: [ncomp][ng] on the device (component 0 the charge, component 1 the magnetisation).
  // Writes the next input into x_next (may alias x_in). Returns the weighted residual norm.
  double mix(const c64* x_in, const c64* x_out, c64* x_next) { return mix(x_in, x_out, x_next, nullptr, nullptr, nullptr); }
  // The same with auxiliary quantities (all three vectors given, of equal length, or all null).
  double mix(const c64* x_in, const c64* x_out, c64* x_next, const std::vector<double>* aux_in,
             const std::vector<double>* aux_out, std::vector<double>* aux_next);
  // The local density of states at the Fermi level on the grid (1 / (Ha Bohr^3), device, nfft values) for
  // the next mix() calls; null switches the preconditioner off. The pointers are kept.
  void set_ldos(RhoGrid* grid, const double* ldos_r) {
    grid_ = grid;
    ldos_r_ = ldos_r;
  }
  // y = (1 - chi0 v_c)^-1 b on the density sphere by GMRES; returns the iterations used (public: device
  // lambdas, and the tests call it).
  int ldos_solve(const c64* b, c64* y, double tol = 1e-3, int max_iter = 30);
  int last_ldos_iterations() const { return last_ldos_it_; }
  void reset() {
    count_ = 0;
    head_ = 0;
  }
  int history_size() const { return count_; }
  // Weighted inner product (real part). Public because it holds a device lambda (nvcc refuses those in
  // private member functions).
  double dot(const c64* a, const c64* b) const;
  // out[c] = dot(a[c], b[c]) for c < k, in one reduction per 16 products (the same sums as dot).
  template <bool Partitioned = false>
  void dots(const c64* const* a, const c64* const* b, int k, double* out, int group = -1) const;
  // x_next = x_in - sum_j gamma_j dx_j, res -= sum_j gamma_j dR_j, and (step) x_next += P res, in one pass per
  // 16 history slots.
  template <bool Partitioned = false>
  void combine(const c64* x_in, c64* x_next, const double* gamma, int m, bool step, double q0sq,
               const double* gamma_fcc = nullptr) const;

 private:
  Device& dev_;
  const PwBasis& basis_;
  int ncomp_, ng_;
  MixerOptions opt_;
  i64 len_;
  c64* hist_x_;   // [history][len]: differences of inputs
  c64* hist_r_;   // [history][len]: differences of residuals
  c64* last_x_;   // previous input
  c64* last_r_;   // previous residual
  c64* res_;      // work
  int count_ = 0, head_ = 0;
  bool have_last_ = false;
  // Gram matrix of the residual differences [history][history] by slot: a slot's row is computed when the slot
  // is written, so a step needs 2m + 1 products instead of 1 + m + m (m + 1) / 2 (45 synchronous reductions at
  // m = 8 before, two now).
  std::vector<double> gram_, gram_fcc_;
  unsigned char* fcc_group_ = nullptr;
  bool split_was_active_ = false;
  // auxiliary quantities (host): differences of inputs and of residuals per history slot, previous values
  std::vector<std::vector<double>> hist_ax_, hist_ar_;
  std::vector<double> last_ax_, last_ar_;
  RhoGrid* grid_ = nullptr;
  const double* ldos_r_ = nullptr;
  int last_ldos_it_ = 0;
};

}  // namespace ldft
