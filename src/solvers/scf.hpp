// Layer 4 (solvers): the self-consistent field loop.
//
// Each iteration: potential of the input density, a few Davidson steps, occupations, output density,
// the Kohn-Sham energy of the output state, density mixing. The energy reported is the free energy
//   F = sum_k w_k f eps - int V_in rho_out + E_H[rho_out] + E_xc[rho_out + rho_core] + E_loc[rho_out]
//       + E_Ewald - T S
// which is variational in the wavefunctions (its error is second order in theirs). With a meta-GGA
// functional the Hamiltonian also holds -(1/2) div (v_tau grad), E_xc depends on the kinetic energy
// density tau as well, and "- int v_tau,in tau_out" joins the double-counting term. The density is mixed;
// tau is not: each step's v_tau is made from the tau of the previous step's wavefunctions (the first
// step's from the estimate tau_unif + tau_W of the starting density).
// Wavefunctions, densities and potentials stay on the device; the host sees eigenvalues, a handful of
// scalars per iteration, and the small mixing matrices.
#pragma once
#include <functional>
#include <vector>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "operators/density.hpp"
#include "operators/effective_potential.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/hubbard.hpp"
#include "operators/ionic_fields.hpp"
#include "operators/rho_grid.hpp"
#include "operators/species_tables.hpp"
#include "operators/symmetrizer.hpp"
#include "solvers/eigensolver.hpp"
#include "solvers/mixer.hpp"
#include "solvers/occupations.hpp"

namespace ldft {

struct ScfOptions {
  int max_iter = 100;
  double etol = 1e-9;   // Ha per atom: change of the free energy between iterations
  double rtol = 1e-7;   // electrons per electron: integral of |rho_out - rho_in| / N_e
  Smearing smearing = Smearing::None;
  double width = 0.0;   // Ha
  MixerOptions mixer;
  int eig_iter = 4;             // eigensolver iterations per SCF step
  double eig_tol_floor = 1e-11; // residual norm the eigensolver is never asked to go below
  double eig_tol_factor = 0.1;  // residual norm asked of the eigensolver, as a fraction of the density error
  // With a smearing, the run fails if the highest band is filled beyond this fraction at any k-point:
  // states above it would be occupied too, and the energy is wrong without any other sign of it.
  double max_top_occupation = 1e-3;
  unsigned seed = 1;
  std::vector<double> start_mag;  // per species, in [-1, 1] (nspin = 2)
  bool verbose = false;
  // Precision schedule (needs a single-precision solver): single-precision wavefunctions until the density
  // error falls below fp32_until or stops improving, then double precision to convergence.
  bool mixed_precision = true;
  double fp32_until = 1e-4;       // electrons per electron
  double fp32_eig_floor = 2e-5;   // residual norm the single-precision solver is never asked to go below
};

struct ScfResult {
  bool converged = false;
  int iterations = 0;
  double energy = 0.0;         // free energy F
  double e_band = 0.0;         // sum of occupied eigenvalues
  double e_one = 0.0;          // kinetic + non-local + local: e_band - int V_in rho_out + E_loc
  double e_hartree = 0.0, e_xc = 0.0, e_local = 0.0, e_ewald = 0.0;
  double e_hubbard = 0.0;      // E_U of DFT+U
  double hubbard_err = 0.0;    // largest change of a Hubbard occupation in the last step
  std::vector<double> hubbard_ns;  // output occupations [nspin][natoms][nmax][nmax]
  double smearing_term = 0.0;  // -TS
  double fermi = 0.0;
  double rho_err = 0.0, de = 0.0, eig_residual = 0.0;
  double magnetization = 0.0, abs_magnetization = 0.0;
  i64 h_applications = 0;
  int fp32_iterations = 0;     // SCF iterations done with single-precision wavefunctions
  double top_occupation = 0.0; // largest |filling| (0 .. 1) of the highest band over the k-points and spins
  std::vector<double> eigenvalues, occupations;  // [nks][nband]
  std::vector<double> energy_history;
};

class ScfDriver {
 public:
  ScfDriver(Device& dev, RhoGrid& grid, IonicFields& ions, EffectivePotential& potential, Hamiltonian& ham,
            DensityBuilder& density, Eigensolver& davidson, const AtomList& atoms, const SpeciesTables& tables,
            double nelec, DensitySymmetrizer* symmetrizer = nullptr, EigensolverT<float>* solver32 = nullptr,
            std::function<void()> promote = {}, HubbardU* hubbard = nullptr);

  ScfResult run(const ScfOptions& opt);

  // After run(): the output density [nspin][nfft] and the potential it was computed in.
  const double* rho() const { return rho_out_; }
  const double* veff() const { return veff_; }
  // The kinetic energy density [nspin][nfft] of the output state (null unless the functional is a meta-GGA).
  const double* tau() const { return tau_out_; }
  const double* d_weights() const { return d_weight_; }  // [nks][nband]: w_k * occupation
  // Fills the input density with the scaled superposition of atomic densities (public: device lambdas).
  void starting_density(const ScfOptions& opt);

 private:
  Device& dev_;
  RhoGrid& grid_;
  IonicFields& ions_;
  EffectivePotential& potential_;
  Hamiltonian& ham_;
  DensityBuilder& density_;
  Eigensolver& davidson_;
  const AtomList& atoms_;
  const SpeciesTables& tables_;
  double nelec_;
  DensitySymmetrizer* symmetrizer_;
  EigensolverT<float>* solver32_;   // optional single-precision solver sharing the work blocks
  std::function<void()> promote_;   // hands its vectors to the double-precision solver
  HubbardU* hubbard_;               // DFT+U: occupations join the mixed variables and the energy
  int nspin_;
  double *rho_in_, *rho_out_, *veff_, *d_weight_;
  double *tau_in_ = nullptr, *tau_out_ = nullptr, *vtau_ = nullptr;  // meta-GGA only
  bool have_waves_ = false, waves_single_ = false;
};

}  // namespace ldft
