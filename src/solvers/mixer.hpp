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
// Dielectric model for gapped regions (the second half of Herbst and Levitt's stack, in the form of DFTK's
// DielectricModel: Resta's model of a semiconductor, Phys. Rev. B 16, 2717 (1977), without its oscillating
// part): chi0 V = w - L <w> / <L>, w = sqrt(L) K sqrt(L) V, with
//   K(G) = -(eps - 1) kTF^2 G^2 / (4 pi (kTF^2 + (eps - 1) G^2))
// (the second term keeps the cell's charge, which DFTK's form moves where L varies),
// which makes 1 - chi0 v_c tend to eps at long wavelengths and to 1 at short ones (kTF: the Thomas-Fermi wave
// vector of the valence electrons, 1.1 / Bohr in Si). L(r) in [0, 1] says where the dielectric is. With L = 1
// the step is diagonal on the sphere,
//   alpha (kTF^2 + (eps - 1) G^2) / (eps kTF^2 + (eps - 1) G^2),
// the Kerker filter's limit eps -> infinity with q0 = kTF; with a local L (vacuum next to the material: slabs,
// molecules on surfaces) it is solved by the same GMRES as the LDOS term, both terms together for a metal on
// an insulator.
//
// Auxiliary quantities (the Hubbard occupations of DFT+U) can ride along: a host vector that enters the
// inner products with the weight 1 / Omega^2 per element (an occupation counts like the density n / Omega),
// is combined with the same Anderson coefficients and takes the step alpha.
//
// A passenger (the meta-GGA's kinetic energy density tau on the grid; blueprint, Track 4: tau mixed with the
// density's coefficients) is a device vector that takes the density's Anderson coefficients and the plain
// step alpha without entering the inner products. It is not clipped: the output tau of the two-transform
// forms dips below zero where the density is 1e-9, and a clipped input never met it there (H2 in a 16 Bohr
// box in mixed precision on sm_89: 34 steps clipped, 29 unclipped).
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "operators/rho_grid.hpp"

namespace ldft {

constexpr int kScreenKrylov = 30;  // the Krylov space of one GMRES cycle (Mixer::screening_solve)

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
  // The dielectric model: relative permittivity (0 or 1: off; < 0: automatic) and Thomas-Fermi wave vector
  // (Bohr^-1). It replaces the Kerker filter (an automatic kerker_q0 becomes 0; both explicitly set is an
  // error). Automatic: on for fixed occupations in a cell with reciprocal vectors shorter than kerker_gmin and
  // vacuum (vacuum_fraction; bulk cells keep the Kerker rule), with eps from each step's band gap,
  //   eps = 1 + (diel_gap_ref / gap)^0.92, at most diel_eps_max,
  // a fit to the PBE gaps and measured eps_inf of Si, LiF, GaN, MgO, NaCl, SiC, SiO2 and Ar (within a factor 2
  // but for diamond and ZnO). Measured (PLAN.md): H-terminated Si(111) slabs of 8 to 16 bilayers take 14 to 18
  // steps against 20 to 29 with a Kerker filter and 33 to over 80 with the plain step; an ionic slab (LiF(001))
  // with eps 2 as many as with the plain step, with eps 12 a third more.
  double diel_eps = -1.0;
  double diel_ktf = 0.8;
  double diel_gap_ref = 0.29;  // Ha (7.9 eV)
  double diel_eps_max = 20.0;
  // Its localisation L = rho / (rho + diel_rho0) from the input density of each step: 1 always, 0 never
  // (L = 1, the diagonal step), -1 where the starting density has vacuum (vacuum_fraction, as for Kerker).
  int diel_local = -1;
  double diel_rho0 = 1e-3;  // electrons / Bohr^3
  // The screening solve of the LDOS and dielectric terms (GMRES, restarted every kScreenKrylov iterations):
  // the relative residual it stops at, and the most operator applications it may spend. The cases measured
  // before 30 Nov 2026 stop within 30. Pt(111)+CO (4 layers, 4x4x1) needs 60 to 100 for 1e-4: capped at 30
  // its SCF took 44 steps; at 90, 39; at tolerances 1e-2 to 1e-5 without a cap, 37 to 42 (leto). The
  // accuracy hardly matters; a solve cut off before its tolerance (a different operator each step) does.
  double screen_tol = 1e-3;
  int screen_iter = 90;
  double aux_weight = 1.0; // weight of auxiliary quantities in the inner products, in units of 1 / Omega^2
  long aux_measured = -1;  // how many of them (the first ones) enter the inner products; -1: all
};

// The automatic choices of opt (kerker_q0 < 0, alpha < 0, diel_eps < 0, diel_local < 0) for a cell whose
// shortest reciprocal vector is gmin, with fixed occupations or not, and the fraction of its grid points in
// vacuum. An automatic dielectric model comes back with diel_eps = diel_eps_max until the gap is known
// (diel_eps_from_gap, Mixer::set_diel_eps).
MixerOptions resolve_mixer(const MixerOptions& opt, double gmin, bool fixed_occupations, double vacuum);
// The automatic model's permittivity for a band gap (Ha; <= 0: diel_eps_max).
double diel_eps_from_gap(const MixerOptions& opt, double gap);

class Mixer {
 public:
  // passenger: the length of the passenger vector (0: none)
  Mixer(Device& dev, const PwBasis& basis, int ncomp, const MixerOptions& opt, i64 passenger = 0);

  // The passenger's input, output and next input (device, `passenger` values; next may alias in) for the
  // next mix() calls; every mix() of a mixer with a passenger needs them. The pointers are kept.
  void set_passenger(const double* in, const double* out, double* next) {
    p_in_ = in;
    p_out_ = out;
    p_next_ = next;
  }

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
  // The dielectric model's localisation L(r) on the grid (device, nfft values in [0, 1]) for the next mix()
  // calls; null: L = 1 (the diagonal step, unless an LDOS is set). The pointers are kept. Needs diel_eps > 1.
  void set_dielectric(RhoGrid* grid, const double* l_r) {
    grid_ = grid;
    diel_l_ = l_r;
  }
  bool dielectric() const { return opt_.diel_eps > 1.0; }
  // A new permittivity for the next steps (the automatic model's, from the gap); the model must be on.
  void set_diel_eps(double eps) {
    LDFT_REQUIRE(dielectric() && eps > 1.0, "mixer: set_diel_eps needs the dielectric model and eps > 1");
    opt_.diel_eps = eps;
  }
  double diel_eps() const { return opt_.diel_eps; }
  // Optional 2D Coulomb truncation factor f_2D(G) [ng] on device (Sohier et al., PRB 96, 075448, 2017):
  // applied inside screening_solve so GMRES solves (1 - chi0 v_c^{2D}) y = R while keeping the strictly
  // positive 3D Anderson metric (G^2 + q1^2) / G^2 unchanged. Null uses 3D v_c.
  void set_coulomb_2d(const double* d_f2d) { f2d_ = d_f2d; }
  // y = (1 - chi0 v_c)^-1 b on the density sphere by GMRES, chi0 the LDOS term and the dielectric one (each
  // where set); returns the iterations used (public: device lambdas, and the tests call it).
  int screening_solve(const c64* b, c64* y, double tol = 1e-3, int max_iter = 30);
  int last_solve_iterations() const { return last_solve_it_; }
  double last_solve_residual() const { return last_solve_res_; }  // |b - A y| / |b| of the last solve
  // Empties the history; forget_last also drops the previous input, so the next step is a plain one.
  void reset(bool forget_last = false) {
    count_ = 0;
    head_ = 0;
    if (forget_last) have_last_ = false;
  }
  int history_size() const { return count_; }
  // Weighted inner product (real part). Public because it holds a device lambda (nvcc refuses those in
  // private member functions).
  double dot(const c64* a, const c64* b) const;
  // out[c] = dot(a[c], b[c]) for c < k, in one reduction per 16 products (the same sums as dot).
  template <bool Partitioned = false>
  void dots(const c64* const* a, const c64* const* b, int k, double* out, int group = -1) const;
  // x_next = x_in - sum_j gamma_j dx_j, res -= sum_j gamma_j dR_j, and (step) x_next += P res, in one pass per
  // 16 history slots; the charge's P = alpha (fa + G^2) / (fb + G^2) for fb > 0 (Kerker: fa = 0, fb = q0^2;
  // the uniform dielectric model), alpha for fb = 0.
  template <bool Partitioned = false>
  void combine(const c64* x_in, c64* x_next, const double* gamma, int m, bool step, double fa, double fb,
               const double* gamma_fcc = nullptr) const;
  // The passenger's residual and history slot (the first pass of mix()), and its next value.
  void passenger_record(bool write, int newest);
  void passenger_combine(const double* gamma, int m);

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
  const double* diel_l_ = nullptr;
  const double* f2d_ = nullptr;
  int last_solve_it_ = 0;
  double last_solve_res_ = 0.0;
  // the passenger: [history][plen] differences of inputs and of residuals, previous values, residual
  i64 plen_ = 0;
  double *hist_px_ = nullptr, *hist_pr_ = nullptr, *last_px_ = nullptr, *last_pr_ = nullptr, *pres_ = nullptr;
  const double *p_in_ = nullptr, *p_out_ = nullptr;
  double* p_next_ = nullptr;
};

}  // namespace ldft
