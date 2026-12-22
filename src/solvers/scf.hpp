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
// Densities and potentials stay on the device. Wavefunctions are resident too except in k-point windows
// and the streamed single-channel solver, which back the other channels on the host.
#pragma once
#include <array>
#include <cmath>
#include <functional>
#include <utility>
#include <limits>
#include <vector>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "operators/augmentation.hpp"
#include "operators/density.hpp"
#include "operators/effective_potential.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/hubbard.hpp"
#include "operators/paw.hpp"
#include "operators/ionic_fields.hpp"
#include "operators/rho_grid.hpp"
#include "operators/species_tables.hpp"
#include "operators/symmetrizer.hpp"
#include "solvers/channel_driver.hpp"
#include "solvers/eigensolver.hpp"
#include "solvers/kwindows.hpp"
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
  // meta-GGA: 1 mixes tau with the density's Anderson coefficients and the plain step (blueprint, Track 4),
  // its relative residual int |tau_out - tau_in| / int tau below 10 rtol for convergence; 0 takes each step's
  // output tau whole (the earlier way)
  int mix_tau = 1;
  // Direct minimisation of the energy over the occupied subspace (blueprint, Track 4: the Grassmann
  // fallback; ScfDriver::direct_minimize): preconditioned conjugate gradients on the occupied bands with a
  // parabolic line search, the density and potential rebuilt from the vectors at every trial point, no
  // mixing. Norm-conserving data sets with fixed occupations; DFT+U included (the occupation matrices of
  // the vectors at every point). 0 off; 1 when the SCF has not
  // converged within max_iter; 2 after direct_min_start SCF steps in any case. At most direct_min_iter
  // iterations; the convergence test is the SCF's energy change and eigenvector residual. The arena
  // reserves its five blocks of wavefunctions when this is set before the system is built.
  int direct_min = 0;
  // After a converged run: the occupied bands' residual in the Hamiltonian rebuilt at the output density
  // (ScfResult::final_residual; scf_check.cu). 1 on (not after a step budget's run, nor with k-point
  // windows), 0 off.
  int final_residual = 1;
  int direct_min_start = 4;
  int direct_min_iter = 200;
  int eig_iter = 4;             // eigensolver iterations per SCF step
  // Smeared cells with vacuum whose material spans the cell along some axis (slabs): at least this many
  // eigensolver iterations per step (0: eig_iter). Al(100), 12 layers: 22 steps at 4, 18 at 5, 14 at 6
  // (1 Dec 2026); the bulk spin metals gain nothing from more (section 9).
  int eig_iter_slab = 0;
  // Wavefunctions of a cold start in the single-precision phase (solvers/start_guess.hpp): 0 damped random
  // numbers, 1 low plane waves, 2 atomic orbitals, 3 both with a Ritz step. Which helps depends on the
  // material, so the default stays 0 until that is measured more widely.
  int start_guess = 0;
  // After a move of the atoms: the earlier geometries the starting density is extrapolated from (1: the
  // last density carried along with the atoms, 2: linear continuation, 3: a fit with the last two steps)
  int restart_history = 3;
  // After a move: the wavefunctions follow the same fit (ScfDriver::after_move): 1 extrapolated from the
  // last geometries' converged ones, each first rotated onto the next by the unitary closest to their
  // overlap (the polar factor: bands that crossed or mixed between the geometries line up again); 0 the
  // last ones carried along as they are. The history is three single-precision copies of the wavefunctions,
  // allocated at the first move outside the arena (without it, when the device has no room). Off by
  // default: the first eigensolve starts nearer (one iteration instead of three), but the steps of a warm
  // start are set by the density's first error, which the wavefunctions do not change; with the
  // single-precision restart it cost steps (Si64 0.70 -> 0.94 s per geometry, Li54 0.64 -> 1.17 s on an
  // RTX 4000 Ada, PLAN.md section 9), in double precision 3 to 16% fewer H applications at the same steps.
  // -1 (the default): 1 for an XL-BOMD step budget (restart_xl_steps) unless all its steps are in single
  // precision, 0 otherwise. With a fixed number of steps the nearer start is what it saves: NVE Si64, three
  // steps with the last in double 0.235 -> 0.217 s, two in double 0.314 -> 0.244 s; Li54, three in double
  // 0.450 -> 0.356 s, at the same fluctuation; one single-precision step tripled the fluctuation.
  int restart_waves = -1;
  // After a move: hand the wavefunctions back to the single-precision solver for the first steps (until
  // the density error is below fp32_until, as in a cold start) instead of running the whole SCF in the
  // double-precision tail solver. Off by default: the third external review measured 13% on three warm
  // Si64 steps, but from a well-predicted start at tight tolerances it costs steps (Si2 path: 28 instead of
  // 14; the extrapolation test: 16 and 18 instead of 9 and 8).
  bool restart_fp32 = true;
  // After a move: the dissipative extended-Lagrangian propagation of the density for dynamics (XL-BOMD,
  // Niklasson et al., J. Chem. Phys. 130, 214109 (2009)). An auxiliary density n, beyond the atoms'
  // superposition as the extrapolation's, follows
  //   n_k+1 = 2 n_k - n_k-1 + kappa (d[n_k] - n_k) + alpha sum_m=0..K c_m n_k-m,
  // where d[n_k] is what the output of the SCF started from n_k has beyond the superposition, and the next
  // SCF starts from n_k+1. The integration is time-reversible but for the weak dissipation term, so an
  // error of d[n] does not accumulate along a trajectory as it does when each start is extrapolated from
  // earlier outputs. restart_xl: the order K (3 to 7; the dissipation is weaker the higher), 0 off. The
  // first K + 1 geometries start from the extrapolation and fill the history with their outputs.
  // restart_xl_steps: at most this many SCF steps from a propagated start, the state then accepted as it is
  // (ScfResult::xl_accepted; 0: to the tolerances).
  int restart_xl = 0;
  int restart_xl_steps = 0;
  // The precision of such a budgeted run: 0 double throughout; 1 single for the steps before the last,
  // whose solve is in double precision; 2 single throughout (the state promoted to double precision
  // after it, for forces and stress); -1 (the default) 1 with fixed occupations and 0 with a smearing.
  // NVE Si64 at Gamma, 2 ps of 2 fs steps on an RTX 4000 Ada: three steps a geometry 0.393 s in double,
  // 0.235 s with 1, drift and fluctuation unchanged; metallic Li54 (Marzari-Vanderbilt): single-precision
  // steps made the propagated starts' first density errors five times larger, the drift 10 to 40 times.
  int restart_xl_fp32 = -1;
  // The eigensolver of such a budget's single-precision steps before the last: 0 LOBPCG (eig_iter
  // iterations), n = 1 to 4 RMM-DIIS with n residual directions per band (EigenOptions::rmm; norm-conserving
  // data sets). The last step stays LOBPCG and searches along all bands (EigenOptions::shrink off): RMM-DIIS
  // lets the empty bands drift. Used only before a double-precision last step and from extrapolated
  // wavefunctions (otherwise LOBPCG). NVE Si64, 2 fs: drift and fluctuation as LOBPCG's, 0.134 s a frame
  // against 0.159 s; but beta-cristobalite SiO2 (1 fs, 1160 K) drifted +22.8 meV/atom/ps against
  // LOBPCG's +0.9, from a force error along the velocities (its power F_err.v biased positive), without a
  // larger residual or a smaller gap; taking each direction's part in span X out did not change it
  // (PLAN.md section 9). Opt-in for that reason.
  int restart_xl_rmm = 0;
  // The eigensolver iterations of each step of such a budget, the first step twice as many (0: eig_iter).
  // NVE Si64 (LOBPCG, mode 1): 4 iterations 0.190 s a frame, 2 0.172 s at the same drift and fluctuation,
  // 1 +0.16 meV/atom/ps; Li54 (double precision): 4, 3 and 2 the same run, 1 +1.15 meV/atom/ps.
  // (One iteration in the double-precision last step alone: Li54 unchanged, Si64 after RMM-DIIS steps
  // +13 meV/atom/ps.)
  int restart_xl_eig = 2;
  // ... and of its last step (0: restart_xl_eig). One: Si64 0.159 -> 0.139 s a frame (-0.011 -> +0.026
  // meV/atom/ps, fluctuation 0.036 -> 0.038), SiO2 at 1160 K 0.070 -> 0.061 s (+0.91 -> +0.60 and +0.70),
  // Li54 unchanged. (The first step's count matters more: two instead of four heated SiO2 by 17 meV/atom/ps.)
  int restart_xl_eig_last = 1;
  // The full H X at the start of such a budget's double-precision steps (after the atoms moved) in single
  // precision (EigenOptions::single_refresh): 1 on, 0 off, -1 (the default) on where the device's double
  // precision is slow (as restart_xl_forces_fp32). The eigenvalues are then 1e-7 |H x| off (Si2: their sum
  // 5e-7 Ha), so such a step's band energy comes from the wavefunctions instead (kinetic and non-local terms
  // in double precision, one projection; Hamiltonian::kinetic_nonlocal_energy). NVE on an RTX 4000 Ada, with
  // one iteration in the last step: Si64 0.138 -> 0.115 s a frame, SiO2 0.060 -> 0.053 s, Li54 0.333 ->
  // 0.269 s, drifts unchanged.
  int restart_xl_h_fp32 = -1;
  // The forces of an accepted state of such a budget (ScfResult::xl_accepted) with the non-local term's
  // products of the wavefunctions and the projectors in single precision (Forces::set_single_adjoints;
  // Si64 on an RTX 4000 Ada 11.9 of the forces' 14.1 ms in double): 1 on, 0 off, -1 (the default) on when
  // the budget has single-precision steps (restart_xl_fp32 resolved to 1 or 2) and the device's double
  // precision is slow (single to double rate above 4: not on an A100 or H100).
  int restart_xl_forces_fp32 = -1;
  // A propagated start whose first density error is above this has gone astray (the integration unstable,
  // or a jump of the trajectory): that geometry runs to the tolerances and the history starts again from
  // its density (ScfResult::xl_reset). On the gated cells an extrapolated start's is 1e-5 to 2.5e-4, a
  // propagated one's 2e-5 to 1.2e-3 (the most while the integration settles after the history filled), the
  // second geometry's (a linear extrapolation from two) 2e-3 to 5e-3. 0: never.
  double restart_xl_reset = 1e-2;
  // The eigensolver's search directions (EigenOptions::precond_eta): 0 the kinetic preconditioner, 2 the
  // Hamiltonian's diagonal in every solve, 1 the diagonal once the bands' occupations are known and none
  // of them is fractional (between 0.001 and 0.999 of a full band). The guard is the seventh review's:
  // the first solve of a cold start and metals keep their established directions (H2 in a box took 32
  // instead of 24 steps with the diagonal from the start, metallic Li54 8% more H applications).
  int precond = 1;
  // ... and with precond = 1 for a smeared cell holding d- or f-block atoms (set by the system from its
  // species): the diagonal in every solve, as precond = 2. Their localised shells are what the kinetic
  // directions miss: H applications on the stress suite's metals (1 Dec 2026) Fe2 bcc 10368 -> 8064, Ni fcc
  // 20592 -> 14664 (16 -> 15 steps), bench Fe 8288 -> 6944, at equal steps; the sp metal Li54 keeps the guard
  // (12 steps instead of 11 with the diagonal from the start).
  int precond_dblock = 0;
  double precond_eta = 0.3;     // Ha
  // The eigensolver searches only along the bands that still have something to gain (EigenOptions::shrink),
  // once the occupations are known and none is fractional (as precond): 0 never, 1 in the double-precision
  // tail, 2 in the single-precision phase as well. There it costs SCF steps: far from self-consistency the
  // empty bands' directions are part of what the next density is made of (Si64 PBE 17 -> 20 steps, and no
  // fewer applications of H; in the tail alone 17 steps and 7% fewer).
  int shrink = 1;
  double eig_tol_floor = 1e-11; // residual norm the eigensolver is never asked to go below
  double eig_tol_factor = 0.1;  // residual norm asked of the eigensolver, as a fraction of the density error
  // A step whose eigenvector residual is more than eig_noise_ratio times its density error measured the
  // eigenvectors, not the density (a restart from a well predicted density with the wavefunctions of
  // the previous positions; their contribution to the density error is a fraction of the residual, 0.06
  // on a silicon cell). It is not mixed -- the noise would sit in the mixer's history for that history's
  // length (23 steps instead of 4 moving back to known positions) -- but repeated at the same potential
  // with the tolerance its density error asks for. 0: every step is mixed.
  double eig_noise_ratio = 5.0;
  // PAW: 1 evaluates the one-centre energy of every step's output becsum; 0 takes it to first order from
  // the input's evaluation (which D1 needs anyway) and exactly at the last step only (one evaluation less a
  // step: 1.5 s of 8.7 s for Si64 at Gamma on an RTX 4000 Ada). The converged energy is the same.
  int paw_step_energy = 0;
  // With a smearing, the run fails if the highest band is filled beyond this fraction at any k-point:
  // states above it would be occupied too, and the energy is wrong without any other sign of it.
  double max_top_occupation = 1e-3;
  unsigned seed = 1;
  std::vector<double> start_mag;  // per species, in [-1, 1] (nspin = 2)
  // nspin = 2: the total moment N_up - N_down held fixed (each spin filled to its own Fermi level; with
  // fixed occupations, required). NaN: free.
  double fixed_moment = std::numeric_limits<double>::quiet_NaN();
  bool verbose = false;
  // Precision schedule (needs a single-precision solver): single-precision wavefunctions until the density
  // error falls below fp32_until or stops improving, then double precision to convergence.
  bool mixed_precision = true;
  double fp32_until = 1e-4;       // electrons per electron
  // The mixer's history at the switch to double precision: 0 kept, 1 emptied (with the last input, so the
  // next step is a plain one) when single precision is left because it stalled, 2 emptied at every switch,
  // 3 (the default) emptied with fixed occupations when it is left by a stall or a repeated step (a step
  // whose density error is the noise of the eigenvectors), not when the density error fell below
  // fp32_until. Si64 PAW over 10 seeds: 15-23 steps -> 15-17, mean 3.75 -> 3.37 s; norm-conserving
  // insulators unchanged; with a smearing it cost Fe16 PAW a step on every seed, so metals keep it.
  int fp32_mix_reset = 3;
  // The mixer's history is emptied when the density error has not fallen below 0.7 of its lowest value for
  // this many steps in double precision (0: never): a history of stale pairs can hold Anderson near a floor
  // (MixerOptions::history).
  int mix_stall_reset = 0;
  // Replay H products as CUDA Graphs (Hamiltonian::set_graphs): fewer launches for small cells.
  int cuda_graphs = 0;
  double fp32_eig_floor = 2e-5;   // residual norm the single-precision solver is never asked to go below
  // ... nor below this times the plane-wave cutoff (Ha): the rounding of H x grows with the kinetic
  // energies. At 30 Ha a solve asked for 6e-5 improved to 8.5e-5 and then diverged (spin-polarised Fe,
  // 27 k-points: 3.3e-4 and 1.4e-3 in the next two iterations). Off by default: the solvers end a solve
  // whose residual turns up, which was enough for that case, and a floor of 3e-6 per Hartree cost steps
  // elsewhere (Si8: 19 instead of 16; LiF64: 2.29 instead of 2.21 s).
  double fp32_eig_floor_per_ecut = 0.0;
};

struct ScfResult {
  bool converged = false;
  int iterations = 0;
  double energy = 0.0;         // free energy F
  double e_band = 0.0;         // sum of occupied eigenvalues
  double e_one = 0.0;          // kinetic + non-local + local: e_band - int V_in rho_out + E_loc
  double e_hartree = 0.0, e_xc = 0.0, e_local = 0.0, e_ewald = 0.0;
  double e_hubbard = 0.0;      // E_U of DFT+U
  double e_dipole = 0.0;       // self-consistent z-dipole and/or external sawtooth field energy (Ha)
  double e_countercharge = 0.0, e_solvation = 0.0;
  double v_reference = 0.0;  // dE/dq at fixed electronic density (zero for periodic jellium)
  double dipole_countercharge = 0.0;
  // Slab electrostatics diagnostics (NaN when inactive, or when eamp != 0 for vacuum levels / work functions):
  double dipole = std::numeric_limits<double>::quiet_NaN();
  double dipole_el = std::numeric_limits<double>::quiet_NaN();
  double dipole_ion = std::numeric_limits<double>::quiet_NaN();
  double dipole_field = std::numeric_limits<double>::quiet_NaN();
  double v_vac_low = std::numeric_limits<double>::quiet_NaN();
  double v_vac_high = std::numeric_limits<double>::quiet_NaN();
  double work_function_low = std::numeric_limits<double>::quiet_NaN();
  double work_function_high = std::numeric_limits<double>::quiet_NaN();
  double dipole_jump_charge = std::numeric_limits<double>::quiet_NaN();
  double vacuum_slope = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> v_elstat_planar, rho_planar;  // [n3] electrostatic planar average (no v_xc) & density
  double aug_charge = 0.0;     // electrons in the augmentation charges of ultrasoft data sets
  double e_paw = 0.0;          // PAW: the one-centre energy of the output becsum (part of energy)
  PawEnergy paw;               // ... and its parts
  double hubbard_err = 0.0;    // largest change of a Hubbard occupation in the last step
  std::vector<double> hubbard_ns;  // output occupations [nspin][natoms][nmax][nmax]
  double smearing_term = 0.0;  // -TS
  double fermi = 0.0;
  std::vector<double> fermi_spin;  // fixed_moment: the two spins' Fermi levels
  double rho_err = 0.0, de = 0.0, eig_residual = 0.0;
  // max_b f_b |H_out X - S X (X^H H_out X)|_b with H_out built from the output density, tau, becsum and
  // Hubbard occupations (ScfOptions::final_residual); NaN when not evaluated
  double final_residual = std::nan("");
  double final_orthonormality = std::nan("");  // ... and the bands' max |X^H S X - 1| then
  double tau_err = 0.0;  // meta-GGA with mix_tau: int |tau_out - tau_in| / int tau_out of the last step
  double rho_err_first = 0.0;  // the density error of the first iteration: how good the start was
  double magnetization = 0.0, abs_magnetization = 0.0;
  i64 h_applications = 0;
  int fp32_iterations = 0;     // SCF iterations done with single-precision wavefunctions
  int repeated_steps = 0;      // of the iterations: repeated at the same potential (eig_noise_ratio)
  int mix_resets = 0;          // ScfOptions::mix_stall_reset: the mixer's history emptied
  i64 graph_replays = 0;       // ScfOptions::cuda_graphs: H products replayed from a graph
  int eig_iter_used = 0;       // the eigensolver iterations allowed per step (eig_iter_slab resolved)
  int direct_iterations = 0;   // of the iterations: direct minimisation (ScfOptions::direct_min)
  int start_guess = 0;         // the starting guess that was built (it may be a simpler one than asked for)
  bool xl_propagated = false;  // started from the propagated density (ScfOptions::restart_xl)
  bool xl_accepted = false;    // ... and stopped after restart_xl_steps steps, not by the tolerances
  bool xl_reset = false;       // ... or its start was too far off (restart_xl_reset): converged, history anew
  double top_occupation = 0.0; // largest |filling| (0 .. 1) of the highest band over the k-points and spins
  double mix_kerker_q0 = 0.0, mix_alpha = 0.0;  // the mixing parameters used (automatic ones resolved)
  int mix_diel_local = -1;  // the dielectric model: -1 off, 0 uniform, 1 localised by the density
  double mix_diel_eps = 0.0;  // its permittivity in the last step (0: off)
  std::vector<double> eigenvalues, occupations;  // [nks][nband]
  std::vector<double> energy_history;
};

class ScfDriver {
 public:
  ScfDriver(Device& dev, RhoGrid& grid, IonicFields& ions, EffectivePotential& potential, Hamiltonian& ham,
            DensityBuilder& density, Eigensolver& davidson, const AtomList& atoms, const SpeciesTables& tables,
            double nelec, DensitySymmetrizer* symmetrizer = nullptr, EigensolverT<float>* solver32 = nullptr,
            std::function<void()> promote = {}, HubbardU* hubbard = nullptr, Augmentation* augmentation = nullptr,
            NonlocalProjectors* nonlocal = nullptr, std::function<void()> demote = {}, PawOneCentre* paw = nullptr);
  ~ScfDriver();
  ScfDriver(const ScfDriver&) = delete;
  ScfDriver& operator=(const ScfDriver&) = delete;

  // A fresh driver whose single-precision solver holds wavefunctions brought from elsewhere (another
  // cell's converged ones on this basis): they are orthonormalised, the density and tau of the weights
  // weight[nks][nband] = w_k f are built from them, and the next run() starts as after a move of the atoms.
  void seed_from_waves(const std::vector<double>& weight);
  ScfResult run(const ScfOptions& opt);
  static constexpr int kHistory = 3;

  // After run(): the output density [nspin][nfft] and the potential it was computed in.
  const double* rho() const { return rho_out_; }
  const double* vtau() const { return vtau_; }
  const double* veff() const { return veff_; }
  // The kinetic energy density [nspin][nfft] of the output state (null unless the functional is a meta-GGA).
  const double* tau() const { return tau_out_; }
  const double* d_weights() const { return d_weight_; }  // [nks][nband]: w_k * occupation
  // PAW: the symmetrised becsum of the output wavefunctions [nspin][natoms][nmax][nmax]
  const std::vector<double>& paw_becsum() const { return paw_out_; }
  // Fills the input density with the scaled superposition of atomic densities (public: device lambdas).
  void starting_density(const ScfOptions& opt);

  // The atoms move in a fixed cell: call before_move() while the atom list still holds the old positions
  // and after_move() once it holds the new ones. The next run() then starts from a predicted density and
  // the wavefunctions, kinetic energy density and Hubbard occupations it has, instead of the superposition
  // of atomic densities. Without an earlier run() the calls do nothing.
  //
  // The prediction: what the converged densities of the last geometries had beyond the atoms'
  // superposition, d_n = rho_n - rho_atoms(R_n), extrapolated to the new positions and added to their
  // superposition. The coefficients fit the new displacement by the last two,
  // R_new - R_n ~ a (R_n - R_n-1) + b (R_n-1 - R_n-2), and d_new = d_n + a (d_n - d_n-1) + b (d_n-1 - d_n-2):
  // for a uniform motion the linear continuation, for the first move d_new = d_n (the density carried along
  // with the atoms), for a return to an earlier geometry its density.
  // waves (ScfOptions::restart_waves): the wavefunctions alike, X_new = X_n + a (X_n - X_n-1 U_1)
  // + b (X_n-1 U_1 - X_n-2 U_2) with U_1 the unitary closest to X_n-1^H X_n and U_2 to X_n-2^H X_n-1 U_1
  // (per k-point and spin over all bands), then orthonormalised.
  // xl (ScfOptions::restart_xl): the order of the density's propagation; it replaces the extrapolated
  // start once the history holds K + 1 geometries (0: none, and its history is dropped).
  void before_move(bool waves = false, int xl = 0);
  void after_move(int history = kHistory, bool waves = false);
  static constexpr int kXlMaxOrder = 7;
  // The coefficients (a, b) of the last prediction, and whether the wavefunctions were extrapolated with them.
  std::array<double, 2> move_coefficients() const { return {move_a_, move_b_}; }
  bool waves_extrapolated() const { return waves_extrapolated_; }
  // Whether the last run() started from an earlier state that way.
  bool restarted() const { return restarted_; }
  // The input density of a restart from the moved output density (public: device lambdas).
  void restart_density();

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
  std::function<void()> demote_;    // ... and back to the single-precision solver (warm restarts)
  HubbardU* hubbard_;               // DFT+U: occupations join the mixed variables and the energy
  // ultrasoft: the augmentation charge joins the output density; the projectors' coupling matrices are
  // screened by the input potential in every step
  Augmentation* aug_;
  NonlocalProjectors* nonlocal_;
  std::vector<double> bec_, dmat_;
  // PAW: the one-centre terms; the mixed input becsum's D1 joins the screened D, the symmetrised output
  // becsum the energy, and the becsum is mixed with the density (QE's rho%bec)
  PawOneCentre* paw_ = nullptr;
  std::vector<double> paw_out_;
  int nspin_;
  double *rho_in_, *rho_out_, *veff_, *d_weight_;
  double *tau_in_ = nullptr, *tau_out_ = nullptr, *vtau_ = nullptr;  // meta-GGA only
  bool have_waves_ = false, waves_single_ = false;
  double* drho_hist_[kHistory] = {nullptr, nullptr, nullptr};  // d_n, d_n-1, d_n-2 [nspin][nfft]
  double* tau_hist_[kHistory] = {nullptr, nullptr, nullptr};   // meta-GGA: tau_n, tau_n-1, tau_n-2
  std::vector<Vec3> frac_hist_[kHistory];                      // their positions
  int nhist_ = 0;
  // the converged wavefunctions of the same geometries, X_n, X_n-1, X_n-2 in single precision (one
  // allocation of their own, made at the first move; null if the device had no room)
  c32* wave_hist_[kHistory] = {nullptr, nullptr, nullptr};
  void* wave_mem_ = nullptr;
  bool wave_mem_failed_ = false;
  int nwave_ = 0;
  bool waves_extrapolated_ = false;
  double move_a_ = 0.0, move_b_ = 0.0;
  // XL-BOMD: the auxiliary densities n_k (the start of the current geometry's run, or its output during
  // the first K + 1 geometries), n_k-1, ..., n_k-K, and a spare slot [nspin][nfft] each (one allocation of
  // their own, made at the first move with restart_xl)
  double* xl_[kXlMaxOrder + 2] = {};
  double* xl_mem_ = nullptr;
  int xl_order_ = 0, nxl_ = 0;
  bool xl_next_ = false;        // after_move: the next run starts from xl_[0]
  bool xl_pending_ = false;     // xl_[0] is the start of the coming (or last) run
  bool xl_propagated_ = false;  // the last run started from it
  bool xl_mixed_ = false;       // ... and ended by its step budget: its result is the mixed input
 public:  // (device lambdas)
  void push_waves();
  void extrapolate_waves(double a, double b, int nuse);
  void xl_update(int order, const double* sup);

 private:
  bool have_state_ = false;    // rho_out_ is the output density of a run at the current positions
  bool moved_ = false;         // rho_out_ is a prediction for new positions: the next run restarts from it
  // r[nfft] = the superposition of the atoms' densities at their current positions (public: device lambdas)
 public:
  void atomic_superposition(double* r);

 private:
  bool restarted_ = false;
 public:  // (device lambdas)
  // ScfOptions::direct_min after the SCF steps of run() (scf_direct.cu): from the current vectors with the
  // occupations of d_weight_, until converged or opt.direct_min_iter iterations; fills res.
  void direct_minimize(const ScfOptions& opt, ScfResult& res);
  // with a smearing: the free energy over the bands and an auxiliary subspace Hamiltonian (scf_direct_ensemble.cu)
  // (ultrasoft and PAW data sets as well, with fixed occupations too; pb_out: the PAW becsum of the result)
  void direct_minimize_ensemble(const ScfOptions& opt, ScfResult& res, std::vector<double>& pb_out);
  // the residual of ScfOptions::final_residual (scf_check.cu); occ [nks][nband] as ScfResult::occupations
  // (and the bands' max |X^H S X - 1|)
  std::pair<double, double> output_residual(const std::vector<double>& occ, const std::vector<double>& pb_out,
                                            const std::vector<double>& ns_out);
  // Populates slab dipole, planar-averaged electrostatic potential (V_loc + V_H + V_saw, no v_xc), vacuum
  // levels and work functions once at the end of SCF when dipole or 2D Coulomb truncation is active.
  void finalize_slab_outputs(const double* rho, ScfResult& res);
 public:
  // k-points in windows (solvers/kwindows.hpp): the eigensolver given at construction is this object, the
  // Hamiltonian and the density builder are its window's. run() then takes the k-points and their weights
  // from it and lets it build the densities.
  void set_kwindows(KWindows* kw) { kw_ = kw; }
  // Several GPUs (PLAN.md section 15): this driver is rank comm->rank() of a group, its Hamiltonian, solvers
  // and density builder hold the k-points of slice (with the weights of all k-points in kweight_all). The
  // eigenvalues are gathered, the output density, becsum and Hubbard occupations summed over the group;
  // the rest of each step runs on every rank on the same data. Null: one GPU.
  void set_comm(Comm* comm, const KSlice* slice, std::vector<double> kweight_all);
  // Several GPUs splitting the bands of one k-point (stage B): every rank holds all wavefunctions and runs
  // the whole step; the Hamiltonian's products and the density builder are split over the bands (their
  // set_band_split), and the partial densities summed here.
  void set_band_comm(Comm* comm);
 private:
  KWindows* kw_ = nullptr;
  ChannelDriver* channels_ = nullptr;
  Comm* comm_ = nullptr;
  const KSlice* slice_ = nullptr;
  std::vector<double> kweight_all_;
  // [nspin][nk][per] of this rank's k-points <-> [nspin][nk_all][per] of all
  std::vector<double> gather_channels(const std::vector<double>& mine, int per) const;
  std::vector<double> own_channels(const std::vector<double>& all, int per) const;

 private:
  // The bands' relative occupations of the last run, and whether any was fractional: a restart after a
  // move begins with them (the eigensolver's convergence weights, search directions and search block of
  // its first solve), as a cold start cannot.
  std::vector<double> last_eig_weight_;
  bool last_fractional_ = false;
  int last_nconv_ = 0;
  std::vector<double> ns_last_;
};

}  // namespace ldft
