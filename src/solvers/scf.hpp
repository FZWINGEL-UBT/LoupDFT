// Layer 4 (solvers): the self-consistent field loop.
//
// Each iteration: potential of the input density, a few Davidson steps, occupations, output density,
// the Kohn-Sham energy of the output state, density mixing. The energy reported is the free energy
//   F = sum_k w_k f eps - int V_in rho_out + E_H[rho_out] + E_xc[rho_out + rho_core] + E_loc[rho_out]
//       + E_Ewald - T S
// which is variational in the wavefunctions (its error is second order in theirs).
// Wavefunctions, densities and potentials stay on the device; the host sees eigenvalues, a handful of
// scalars per iteration, and the small mixing matrices.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "operators/density.hpp"
#include "operators/effective_potential.hpp"
#include "operators/hamiltonian.hpp"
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
  unsigned seed = 1;
  std::vector<double> start_mag;  // per species, in [-1, 1] (nspin = 2)
  bool verbose = false;
};

struct ScfResult {
  bool converged = false;
  int iterations = 0;
  double energy = 0.0;         // free energy F
  double e_band = 0.0;         // sum of occupied eigenvalues
  double e_one = 0.0;          // kinetic + non-local + local: e_band - int V_in rho_out + E_loc
  double e_hartree = 0.0, e_xc = 0.0, e_local = 0.0, e_ewald = 0.0;
  double smearing_term = 0.0;  // -TS
  double fermi = 0.0;
  double rho_err = 0.0, de = 0.0, eig_residual = 0.0;
  double magnetization = 0.0, abs_magnetization = 0.0;
  i64 h_applications = 0;
  std::vector<double> eigenvalues, occupations;  // [nks][nband]
  std::vector<double> energy_history;
};

class ScfDriver {
 public:
  ScfDriver(Device& dev, RhoGrid& grid, IonicFields& ions, EffectivePotential& potential, Hamiltonian& ham,
            DensityBuilder& density, Eigensolver& davidson, const AtomList& atoms, const SpeciesTables& tables,
            double nelec, DensitySymmetrizer* symmetrizer = nullptr);

  ScfResult run(const ScfOptions& opt);

  // After run(): the output density [nspin][nfft] and the potential it was computed in.
  const double* rho() const { return rho_out_; }
  const double* veff() const { return veff_; }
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
  int nspin_;
  double *rho_in_, *rho_out_, *veff_, *d_weight_;
  bool have_waves_ = false;
};

}  // namespace ldft
