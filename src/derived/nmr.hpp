// Layer 5 (derived): NMR shielding tensors of a closed-shell insulator by GIPAW (Pickard and Mauri, PRB 63,
// 245101 (2001); ultrasoft and PAW data sets below), from a converged ground state.
//
// For every k-point and each of the shifts q = 0, +-q e_x, +-q e_y, +-q e_z: the occupied states of
// H_{k+q} (an eigensolve started from those of k), the first-order states y_d = G_{k+q}(eps_o) v_d u_o of the
// velocity v_{k+q,k} = -i grad + k + d/dk V_nl (Eq. 50) by a batched preconditioned conjugate-gradient
// Sternheimer solve, and from them
//   - the f-sum rule 4 sum_k w sum_o Re <p_a u|G_k v_b|u> (q = 0; -2 N_occ in a complete basis),
//   - the bare macroscopic susceptibility chi (Eqs. 64, 65), with p (pGv) and v (vGv) on the left,
//   - the bare current j(r) = lim (S(q) - S(-q)) / 2q (Eqs. 45, 52) and its field at the nuclei by
//     Biot-Savart in reciprocal space (Eq. 61), the G = 0 term from chi_pGv for a spherical sample (Eq. 63),
//   - the on-site paramagnetic field of the GIPAW reconstruction (Eqs. 46, 54; the operator -(1/c) L/r^3),
//   - the on-site diamagnetic term (Eqs. 58, 59) and the all-electron core's (crystal/gipaw.hpp).
// sigma = -dB_in/dB in ppm, sigma[atom][b][a] = -B_in,a for B = e_b (the index order QE-GIPAW prints).
//
// Ultrasoft data sets (Yates, Pickard and Mauri, PRB 76, 024401 (2007), from its open restatements; see
// .scratch/nmr/us_gipaw_equations.md): the eigenproblems at k + q and the Sternheimer equations with S
// (solutions S-orthogonal to the occupied states, residuals in the dual space), the screened couplings D of
// the SCF, the velocity d/dk (V_nl - eps_o Q), the occupied-space part -P_occ(k+q) d/dk Q u of the first-order
// states (in the bare current and para_oo; weight 1 in this q-difference form) and the response to the
// one-centre L_R Q_R term, a q = 0 Sternheimer solve per field direction (in the bare current and para_lq).
// The GIPAW projectors and one-centre integrals reach to the ultrasoft radius rc_us. Quartz with QE-GIPAW's
// rrkjus oxygen at 40 Ry: every term within 0.01 ppm of gipaw.x 7.5 but O para / para_lq (-0.28 / +0.21, sum
// 0.07); totals within 0.07. PAW data sets (paw_as_gipaw) run the same way with the partial waves as GIPAW
// orbitals out to the augmentation radius cutoff_r: QE-GIPAW's PAW quartz in PBE within 0.05 ppm per term.
//
// All projectors here carry the engine's phases exp(-i (k + G).r_a); the q-shifted operators of the paper
// weight each atom by exp(i q.R), which turns into a factor exp(+-i q.r_a) on the projections (nmr.cu).
#pragma once
#include <string>
#include <vector>

#include "core/comm.hpp"
#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/gipaw.hpp"
#include "crystal/species.hpp"
#include "numerics/fft3d.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/species_tables.hpp"
#include "operators/wave_fft.hpp"

namespace ldft {

struct NmrOptions {
  double q = 0.01;            // finite-difference step of the q -> 0 limits, Bohr^-1
  double cg_tol = 1e-7;       // Sternheimer: residual norm per first-order state (quartz: 1e-7 and 1e-9
                              // agree to 1e-3 ppm and 2e-5 in chi; 1e-5 moves chi by 2e-4 relative)
  int cg_max_iter = 400;
  double eig_tol = 1e-8;      // occupied states at k + q: residual norm (quartz: 1e-8 and 1e-10 agree to
                              // 1e-3 ppm, 1e-6 moves chi by 1.5e-4 relative)
  int eig_max_iter = 200;
  int eig_method = 1;         // 0 LOBPCG, 1 shift-local or 2 band-shared Newton correction
  int extra_bands = 4;        // bands beyond the occupied ones in the k + q eigensolves
  std::string projector = "smooth";  // GIPAW projector shape (crystal/gipaw.hpp)
  double rs_ratio = 1.5;
  int k_chunk = 0;            // k-points per pass (0: all)
  // Time reversal: on a k-set that holds -k (with the same weight) for every k, the passes at -q are the
  // complex conjugates of those at +q on the mirrored k-points: Q(-q) = Q(q), and their para and current
  // terms equal those of +q. Only the +q passes then run (4 of 7).
  bool time_reversal = true;
  // Sternheimer equations by iterative refinement: residuals in double precision, corrections from PCG in
  // single precision (a tenth of the cost of a double-precision H application on GPUs with slow FP64)
  bool mixed = true;
  // Several GPUs (PLAN.md section 15): kfrac_all / kweight_all cover the whole mesh for the time-reversal
  // test. Each rank runs its own k-points, or, at a single replicated k-point, its share of the zero-shift
  // right-hand sides and independent nonzero shifts. The group sums the induced fields, f-sum,
  // Q, para terms and dia; only rank zero assembles susceptibility, shape and totals. Null: one GPU.
  Comm* comm = nullptr;
  const std::vector<Vec3>* kfrac_all = nullptr;
  const std::vector<double>* kweight_all = nullptr;
};

struct NmrResult {
  double fsum[9]{}, chi_pgv[9]{}, chi_vgv[9]{};   // [a][b]; chi dimensionless (volume, Gaussian units)
  double shape[9]{};                              // ppm, -(8 pi / 3) chi_pgv
  std::vector<double> bare, para, dia, total;     // [atom][a][b], ppm
  std::vector<double> para_oo, para_lq;           // ultrasoft: occupied-space and L_R Q_R parts of para
  std::vector<double> core;                       // [atom], ppm (isotropic)
  int cg_iterations = 0;                          // largest number of CG steps of a pass
  int eig_iterations = 0;                         // largest number of eigensolver steps of a pass
  bool time_reversal = false;                     // only the +q passes ran (NmrOptions::time_reversal)
  int cg_rounds = 0;                              // refinement rounds (mixed precision), all passes
  i64 zero_rhs = 0, shifted_k = 0;                // rank-local q=0 velocity columns and (k, nonzero q) solves
  i64 eig_rhs = 0, eig_newton = 0;               // correction columns solved here, shifted solves accepted here
  bool warm_start = false;                        // the shifted passes started from the q = 0 response
  int k_chunk = 0;                                // k-points per pass
  double cg_residual = 0.0;                       // largest final residual
  double eig_residual = 0.0;                      // largest eigensolver residual at k + q
  // wall seconds (device synchronised at each mark): k+q eigensolves, Sternheimer CG, current density and
  // its transforms, everything else (bases, projections, right-hand sides, dots, host terms)
  double t_eig = 0.0, t_cg = 0.0, t_current = 0.0, t_other = 0.0;
};

// nl: full-sphere projectors, screened_d: the SCF's screened couplings (ultrasoft / PAW).
// veff: the SCF potential on wfft's grid; psi [nk][nbands][npw_pad] with eigenvalues
// eps [nk][nbands]; nocc doubly occupied bands. Builds and frees its own objects in the device's arena.
NmrResult nmr_shielding(Device& dev, const NonlocalProjectors& nl, const double* screened_d, WaveFft& wfft, const double* veff,
                        const SpeciesTables& tables, const GipawData& gipaw, const std::vector<Species>& species, const AtomList& atoms,
                        const c64* psi, int nbands, const std::vector<double>& eps, int nocc,
                        const NmrOptions& opt);

}  // namespace ldft
