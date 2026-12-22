/* LoupDFT C interface.
 *
 * Every function returns 0 on success. On failure it returns a non-zero code and
 * ldft_last_error() gives the message (per thread).
 *
 * Units: Hartree atomic units (energies in Ha, lengths in Bohr) unless a parameter says otherwise.
 * Arrays are C-ordered (last index fastest); complex arrays are interleaved (re, im).
 */
#ifndef LOUPDFT_H
#define LOUPDFT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOUPDFT_VERSION_MAJOR 0
#define LOUPDFT_VERSION_MINOR 1
#define LOUPDFT_VERSION_PATCH 0

const char* ldft_version(void);
const char* ldft_last_error(void);

/* Small dense eigen- and Cholesky problems go to a host LAPACK opened at run time (process-wide).
 * path: a shared library with dsyevd/zheevd/potrf/trtri (LP64, or ILP64 with the _64_ suffix); "" = automatic
 * (LOUPDFT_LAPACK, then the usual system names); "none" = keep everything on the GPU. */
void ldft_set_host_lapack(const char* path);
/* the library in use ("" if none could be opened) */
const char* ldft_host_lapack(void);

/* A freed system's device (stream, library handles, memory arena and the cuFFT plans of its grids) is kept
 * for the next system of a similar size in the process (up to eight of them, at most an eighth of the GPU's
 * memory; LOUPDFT_DEVICE_POOL=0 in the environment turns this off): building a system of a few atoms takes
 * 3-6 ms instead of 9-15, and freeing it no longer waits for the GPU. The results are those of a new device.
 * One idle NCCL/RCCL group can also be reused in the same GPU order. ldft_release_cached_devices frees
 * both caches; its return value and ldft_cached_devices count devices only. (Integer cached_fft_plans
 * of a system: the plans waiting on its device.) */
int ldft_release_cached_devices(void);
int ldft_cached_devices(void);

/* ---- A calculation ------------------------------------------------------------------- */

typedef struct ldft_system ldft_system;

ldft_system* ldft_system_new(void);
void ldft_system_free(ldft_system* s);

/* cell: 3x3, rows are the lattice vectors (Bohr). */
int ldft_system_set_cell(ldft_system* s, const double* cell);
/* Adds a species from a UPF file; species are numbered in the order they are added. */
int ldft_system_add_species(ldft_system* s, const char* upf_path);
/* species[natoms]: species number of each atom; frac[natoms][3]: fractional coordinates. */
int ldft_system_set_atoms(ldft_system* s, int natoms, const int* species, const double* frac);
/* kfrac[nk][3] in reciprocal-lattice units; weights sum to 1. Default: Gamma only. */
int ldft_system_set_kpoints(ldft_system* s, int nk, const double* kfrac, const double* weights);
/* Monkhorst-Pack mesh k = (i + shift/2) / n instead of an explicit list. With use_symmetry the crystal's
 * space group (found by the engine) and time reversal reduce the mesh to its irreducible points, and
 * density, forces and stress are symmetrised. Atoms meant to differ (e.g. antiferromagnetic sublattices)
 * must be given as different species. */
int ldft_system_set_kmesh(ldft_system* s, const int* n, const int* shift, int use_symmetry);
/* Parameters by name. Real: ecut (Ha), arena_mb, tot_charge (+ removes electrons). Integer: fft1 fft2 fft3
 * nbands nspin empty_bands (nonnegative, instead of nbands; set fixed_moment before commit). String: xc.
 * Bulk uses uniform neutralization. Dipole-corrected or 2D slabs use an external plane at countercharge_z
 * (fractional; charged default .8; set explicitly also at neutrality for a charge series). With the plane
 * or solvent the default dipole jump is centered at the cell boundary. Fixed planar dielectric: solvent_epsilon,
 * solvent_zmin, solvent_zmax (fractions, ion-free, dipole correction only). No charged or environment stress. */
int ldft_system_set_d(ldft_system* s, const char* key, double value);
int ldft_system_set_i(ldft_system* s, const char* key, int value);
int ldft_system_set_s(ldft_system* s, const char* key, const char* value);
/* eigensolver="streamed": double-precision, norm-conserving, one active k/spin per rank.
 * Set band_tile, projector_tile and the maximum mix_history before commit. Preflight uses
 * only the host, including for a list of GPUs not installed on this machine. */
typedef struct ldft_streamed_shape {
  int npw_pad, ng, fft1, fft2, fft3, nbands, nspin, nk;  /* nk local to this rank */
  int mix_history, band_tile, projector_tile, fft_batch, rho_real_fft;
  int natoms, nspecies;
} ldft_streamed_shape;

typedef struct ldft_streamed_plan {
  ldft_streamed_shape shape;
  int ngpu, gpu, nproj, nproj_hubbard, projector_capacity, hubbard_capacity;
  /* Automatic arena reservation vs. actual request (arena_mb override); neither measures
   * device memory. Host orbitals exclude basis, tables and other host allocations. */
  int64_t arena_bytes, requested_arena_bytes, host_orbital_bytes;
  /* Additive terms of arena_bytes; scratch_bytes is the largest overlapping work set. */
  int64_t orbital_bytes, basis_bytes, fft_bytes, fields_bytes, projector_bytes, mixer_bytes;
  int64_t scratch_bytes, guard_bytes;
  /* Alternatives within scratch_bytes, not additional allocations. */
  int64_t solver_bytes, potential_bytes, screening_bytes, force_bytes;
  /* HIP dense-library planning allowance only (not a measured requirement or upper bound). */
  int64_t external_dense_allowance_bytes;
} ldft_streamed_plan;

/* One rank (0..ngpu-1) of an uncommitted System. Does not mutate it or select a device. */
int ldft_system_streamed_memory(const ldft_system* s, int rank, ldft_streamed_plan* plan);
/* Dimension-only version for a single rank. atom_species[natoms] indexes projectors[nspecies]
 * and hubbard[nspecies] (angular multiplicities included, zero for inactive species).
 * Assumes no crystal symmetrisation. Requires no UPF files. */
int ldft_streamed_memory_for_shape(const ldft_streamed_shape* shape, const int* atom_species,
                                   const int* projectors, const int* hubbard, ldft_streamed_plan* plan);
/* Builds the basis, the tables and the device state. */
int ldft_system_commit(ldft_system* s);

/* Self-consistent field calculation with the current parameters. Results are read with the getters:
 * reals energy (free energy, Ha), e_one, e_hartree, e_xc, e_local, e_ewald, smearing_term, fermi, rho_err,
 * tau_err (meta-GGA), magnetization; integers scf_converged, scf_iterations, h_applications; arrays
 * eigenvalues and occupations [nks][nbands], rho and veff [nspin][nfft].
 * hirshfeld [natoms][2] (valence charge, magnetic moment) is evaluated on demand after convergence.
 * Reals nelec, tot_charge, e_countercharge, e_solvation, dipole_countercharge, countercharge_z, v_reference
 * (electrostatic potential energy of an electron at the sheet, or zero for bulk), electron_mu = fermi -
 * v_reference (dF/dN at fixed moment for smearing); integer countercharge_side (-1 low, +1 high, 0 absent).
 * Parameters: smearing (none, gaussian, fermi-dirac, methfessel-paxton, marzari-vanderbilt),
 * smearing_width (Ha), scf_max_iter, scf_etol (Ha/atom), scf_rtol, mix_alpha, mix_alpha_mag, mix_kerker_q0,
 * mix_history, mix_fcc_repeats (0 disables; N for an N by N by N conventional FCC supercell),
 * mix_tau (meta-GGA: 1 tau mixed with the density, 0 taken from the last output), mix_ldos,
 * mix_diel_eps (0: off, < 0: automatic), mix_diel_ktf (Bohr^-1), mix_diel_local,
 * eig_iter, seed, verbose, start_mag:<species>, fixed_moment (nspin = 2: N_up - N_down held, each spin
 * filled to its own Fermi level, fermi_up / fermi_down; needed for fixed occupations), direct_min (norm-conserving, fixed occupations, with or without U: 1 direct
 * minimisation of the energy when the SCF has not converged, 2 after direct_min_start SCF steps;
 * direct_min_iter iterations at most; set it before commit to reserve its memory). After the SCF: reals
 * mix_kerker_q0_used, mix_alpha_used, mix_diel_eps_used, integers mix_diel_local_used (the automatic
 * choices resolved) and direct_iterations (of scf_iterations). */
int ldft_system_scf(ldft_system* s);

/* Frozen valence exchange after a converged, spin-unpolarized insulator SCF.
 * Full uniform k mesh, fixed occupations, norm-conserving, resident on one GPU.
 * omega >= 0 in Bohr^-1 (0: all short range). values[7] in Ha: exchange per
 * input cell (full, erf, erfc), corresponding Broqvist zero-mode coefficients,
 * indirect gap. counts[3]: occupied bands, k-points, pair FFT batch limit. */
int ldft_system_exx(ldft_system* s, double omega, double* values, int* counts);
/* As above at omega=.42 on frozen r2SCAN orbitals without NLCC or Hubbard U.
 * values[10] appends unscaled semilocal SR exchange, SR correlation and the
 * base energy per input cell. No self-consistency, post-SCF correlation or forces. */
int ldft_system_tenxc_base(ldft_system* s, double* values, int* counts);
/* Restricted periodic TenXC starting from the same r2SCAN reference, with reciprocal-space
 * projectors. orbital_space: 0 full plane-wave GKS, 1 restrict to the retained r2SCAN
 * span. ncore omits that many lowest occupied bands per k from dRPA and OS only.
 * etol gates |dE| per cell; gtol gates both occupied and empty residuals in PW mode
 * or just max_k ||F_ov||_F in bands mode. Does not replace the SCF state or its derivatives.
 * On success values[21] in Ha: one-body, Hartree, Ewald, LR and SR exact exchange,
 * semilocal SR exchange and correlation (all unscaled), GKS energy, target base,
 * rSE, LR dRPA, full OS, LR OS, half their difference, total, GKS indirect gap,
 * signed dE, projected, outside-subspace, full occupied and full empty residuals
 * (maximum Frobenius norms over k in Ha). counts[8]: iterations,
 * k-points, bands, occupied, ncore, transitions per q, q-points, max product modes.
 * On any failure, including nonconvergence, both output arrays are unchanged. */
int ldft_system_tenxc(ldft_system* s, int orbital_space, int ncore, int max_iter,
                      double etol, double gtol, double* values, int* counts);

/* Periodic rVV10 nonlocal van der Waals correlation energy (Ha/cell) on the
 * current converged valence SCF density (Sabatini, Gorni & de Gironcoli, PRB 87, 041108(R), 2013). */
int ldft_system_rvv10(ldft_system* s, double b, double c, double* energy);

/* Periodic TenXC v4/v5: supports collinear spin (nspin=1,2), metallic smearing, NLCC,
 * exact-constraint ITYH SR-r2SCAN exchange, SR-r2SCAN or SR-PBE correlation, self-consistent
 * dielectric-dependent hybrid (DDH) GKS screening (a_lr_scf < 0 -> 1/eps_inf, or 0 for metals),
 * rank-revealing ACE PW GKS, tiny G-space LR-dRPA with exact q->0 optical head/wings, and rVV10.
 * orbital_space: 0 full PW GKS, 1 band-space GKS, 2 frozen parent orbitals + rSE.
 * sr_x: 0 legacy HJS ratio, 1 ITYH r2SCAN.  sr_c: 0 sr_r2scan_drpa, 1 sr_pbe_drpa.
 * a_lr_scf: >=0 fixed LR EXX in SCF; -1 auto DDH (1/eps_inf); -2 global DDH (a_sr_scf = a_lr_scf = 1/eps_inf).
 * ddh_init_alpha: <0 auto iter-0 probe (<= -1.5 enables false-metal escape); >=0 explicit seed alpha in [0, 1].
 * flags bitmask: bit 0 = include_head_wings, bit 1 = include_exx_velocity, bit 2 = include_exx_quadrupole,
 *                bit 3 = ddh_escape_false_metal.
 * values[27] in Ha (plus eps_inf, omega_p^2, a_lr_scf_used, e_x_lr_quad); counts[8]. */
int ldft_system_tenxc_v4(ldft_system* s, int orbital_space, int ncore, int max_iter,
                         double etol, double gtol, double omega, int sr_x, int sr_c,
                         double a_lr_scf, double a_sr_scf, double a_sr, double c_sr_c, double vtau_floor,
                         double vv10_scale, double vv10_b, double vv10_c,
                         int nomega, double pcut_sigma, int ddh_max_iter, double ddh_init_alpha, int flags,
                         double* values, int* counts);

/* Periodic TenXC v6: extends v4/v5 with exact periodic G-space LR-AC-SOSEX / LR-AXK exchange-ring
 * correlation (analytic EX2 + low-rank Delta M_x, TR+IBZ folding, q->0 Lebedev head/wings + p->0 dipole head,
 * auto dual contraction order, Mode-1 d_T handoff, optional multi-GPU response_gpus), unified non-negative
 * SR correlation modes, exact resummed rSE(inf), and upgraded false-metal DDH escape (cubic LiMn2O4 / Ge).
 * sr_c: 0 sr_r2scan_drpa, 1 sr_pbe_drpa, 2 sr_r2scan (pure), 3 sr_r2scan_sosex, 4 sr_r2scan_axk,
 *       5 sr_r2scan_drpa_damp, 6 sr_pbe (pure).
 * xring_mode: 0 none, 1 AC-SOSEX (exact 1e cancellation), 2 AXK.
 * rse_mode: 0 legacy v4/v5, 1 exact resummed rSE(inf), 2 occ-detected semicanonical PT2.
 * xring_flags: bit 0 = use_ibz, bit 1 = fp64_body, bits 2..3 = contraction_order (0 auto, 1 Order A, 2 Order B).
 * values[30] (values[0..26] match v4/v5 with e_tot including e_c_xring; 27=ex2, 28=ho, 29=xring);
 * counts[11] (counts[0..7] match v4/v5; 8=nq_xring, 9=xring_avg_rank, 10=xring_flags_used). */
int ldft_system_tenxc_v6(ldft_system* s, int orbital_space, int ncore, int max_iter,
                         double etol, double gtol, double omega, int sr_x, int sr_c,
                         double a_lr_scf, double a_sr_scf, double a_sr, double c_sr_c, double vtau_floor,
                         double vv10_scale, double vv10_b, double vv10_c,
                         int nomega, double pcut_sigma, int ddh_max_iter, double ddh_init_alpha, int flags,
                         int xring_mode, int nomega_xring, double xring_lr_tol, int rse_mode, int xring_flags,
                         int n_response_gpus, const int* response_gpus,
                         double* values, int* counts);

/* Periodic TenXC v7.1: SEX-1shot (W_0 = W[r2SCAN], zero outer DDH loop; sex_mode: 0 frozen, 1 1shot, 2 scf)
 * + exact resummed metallic rSE(inf) (rse_mode: 1 rSE(inf), 2 semicanonical PT2)
 * + pure LR-only LR-ph-Dyson (lr_mode: 0 dRPA, 1 Full-PGG [default], 2 exact-FFT PGG+UEG(c_s=1.0), 3 Iso-PGG;
 *   neutral-X(iw) rALDA floor max(x, 0) enforced in BOTH nspin=1 and nspin=2 + q=0 ISDF G=0 projection)
 * + optional Periodic MR-OS-Ring (mr_mode: 0 none, 1 ring; zero sigma^2, strictly O(N_k N_mu^3))
 * paired with exact UEG-matched SR-r2SCAN correlation. Unresummed sigma^2 OS-MP2_diff is intentionally excluded.
 * flags bitmask: bit 0 = include_head_wings, bit 1 = include_exx_velocity, bit 2 = include_exx_quadrupole.
 * values[37] (appends final SEX commutator_norm, delta_e, and ISDF rank residual),
 * counts[14] (appends n_w_updates, sex_status, sex_stop_reason, isdf_rank_status;
 * flags_used bit2 = parent_converged). Layout in src/api/periodic_tenxc_v7.hpp & loupdft/periodic_tenxc_v7.py. */
int ldft_system_tenxc_v7(ldft_system* s, int sex_mode, int lr_mode, int mr_mode, int rse_mode,
                         int ncore, int max_sex_iter, double etol, double gtol,
                         double omega_x, double omega_lo, double omega_hi,
                         double a_sr, double alpha_mr, double c_s, double vtau_floor,
                         int nomega, double pcut_sigma, int n_mu, int use_isdf_pi, int flags,
                         double* values, int* counts);

/* Pointwise UEG & SR-r2SCAN_c v7 analytic derivative verification hook (tests/test_periodic_tenxc_v7.py). */
int ldft_test_v7_ueg(int n, const double* ra, const double* rb, const double* sig_tot,
                     const double* tau_tot, double omega_lo, int mr_mode, double omega_hi,
                     double alpha_mr, double* out_g_lr, double* out_f_ueg, double* out_ec_mr,
                     double* out_ec, double* out_va, double* out_vb, double* out_vs, double* out_vt);

/* Exact analytic nuclear forces (Ha/Bohr) and Cauchy stress (Ha/Bohr^3, sigma = -(1/Omega) dE/d eps at
 * constant basis_cell) for Periodic Plane-Wave TenXC v7 on converged closed-shell insulating cells
 * (PLAN.md §5.5: nspin=1, smearing=none, symmetry=false, norm-conserving, reciprocal projectors,
 * sex_mode=0, mr_mode=0, lr_mode in {0 (drpa), 2 (pgg_ueg), 3 (iso_pgg)}, rse_mode in {1, 2}, pure FP64).
 * values[37] and counts[14] match ldft_system_tenxc_v7; forces_out[natoms*3] (when want_forces != 0),
 * stress_out[9] (when want_stress != 0), and diag_out[4] = {stern_iters, stern_res, dfpt_iters, dfpt_res}. */
int ldft_system_tenxc_v7_derivatives(ldft_system* s, int sex_mode, int lr_mode, int mr_mode, int rse_mode,
                                     int ncore, int max_sex_iter, double etol, double gtol,
                                     double omega_x, double omega_lo, double omega_hi,
                                     double a_sr, double alpha_mr, double c_s, double vtau_floor,
                                     int nomega, double pcut_sigma, int n_mu, int use_isdf_pi, int flags,
                                     int want_forces, int want_stress, double cg_tol, int max_cg_iter,
                                     double* values, int* counts, double* forces_out, double* stress_out,
                                     double* diag_out);

/* Optional, before commit: the cell whose plane-wave sets and FFT grid are used, while wave vectors follow
 * the actual cell. Keeps the basis constant under strain (finite-difference stress, variable-cell work). */
int ldft_system_set_basis_cell(ldft_system* s, const double* cell);

/* Forces and stress of the last SCF state. Arrays: forces [natoms][3] (Ha/Bohr), stress [3][3] (Ha/Bohr^3,
 * sigma = -(1/Omega) dE/d eps), and their terms forces_ewald/local/core/nonlocal,
 * stress_kinetic/hartree/local/xc/core/nonlocal/ewald. */
int ldft_system_forces(ldft_system* s);
/* Either of them alone (non-zero: compute). */
int ldft_system_derivatives(ldft_system* s, int forces, int stress);
/* GIPAW shielding tensors (norm-conserving, ultrasoft or PAW, one spin; Gamma, a full mesh or
 * a symmetric wedge) of the last SCF state. Arrays:
 * nmr_work [ngpu][2] (int64, q=0 velocity right-hand sides and nonzero (k,q) pairs per rank),
 * nmr_eig_work [ngpu][2] (int64, projected eigen-correction columns and accepted Newton solves per rank),
 * nmr_total/bare/para/dia [natoms][3][3] ppm, nmr_core [natoms], nmr_fsum/chi_pgv/chi_vgv/shape [3][3],
 * nmr_stats [12] (CG steps, CG residual, eigensolver residual, seconds in k+q eigensolves, CG, current, rest,
 * eigensolver steps, 1 if the shifted passes started from the q = 0 response, k-points per pass, 1 if time reversal
 * halved the passes, mixed-precision refinement rounds). q in
 * 1/Bohr, projector "smooth" (default), "step" or
 * "single" (one projector per channel; the last two for tests of the reconstruction); time_reversal: only the
 * +q passes when the k-set allows (results unchanged); eig_tol: residual of the k+q states (0: 1e-8).
 * Build key nmr_eig: 0 LOBPCG, 1 (default) correct each shifted subspace on its owner, 2 share the
 * first correction across ranks where possible (single k, time reversal, at least three ranks).
 * Corrections require a mixed-precision warm start and fall back to LOBPCG on nonconvergence. */
int ldft_system_nmr(ldft_system* s, double q, const char* projector, double cg_tol, int time_reversal,
                    double eig_tol);

/* After commit: new fractional positions [natoms][3] of the same atoms in the same cell. Basis, transforms
 * and the electronic state stay; the next ldft_system_scf starts from the wavefunctions and the density it
 * has, the density carried along with the atoms (integer scf_restarted tells). Fails, changing nothing,
 * if a symmetry operation in use does not map the new positions onto themselves: such positions need a new
 * system. From the second move on the density is extrapolated from the last three geometries (integer
 * parameter restart_history), with restart_waves = 1 the wavefunctions as well (-1, the default: with an
 * XL-BOMD step budget, below, unless all its steps are in single precision; integer waves_extrapolated
 * tells). For dynamics, restart_xl = K (3 to 7) propagates the density instead once K + 1 geometries are
 * known (dissipative extended-Lagrangian Born-Oppenheimer dynamics, Niklasson 2009: the start of each SCF
 * follows a time-reversible integration of the earlier starts and outputs); restart_xl_steps = N > 0
 * then ends each such SCF after at most N steps and accepts its state (integers xl_propagated and
 * xl_accepted tell; scf_converged stays 0 for an accepted state that did not reach the tolerances), with
 * restart_xl_fp32 = 1 the steps before the last in single precision, 2 all of them, 0 none (-1, the
 * default: 1 with fixed occupations, 0 with a smearing); restart_xl_rmm = n (1 to 4) solves the
 * single-precision steps before a double-precision last one (restart_xl_fp32 = 1, wavefunctions
 * extrapolated, norm-conserving data sets) by RMM-DIIS with n residual directions per band instead of
 * LOBPCG, the last step then searching along the empty bands as well (0, the default: LOBPCG; RMM-DIIS
 * heated beta-cristobalite SiO2 NVE at 1160 K by 23 meV/atom/ps);
 * restart_xl_eig = m: the eigensolver iterations of each step of a budget, the first twice as many (2, the
 * default; 0: eig_iter), restart_xl_eig_last those of its last step (1, the default; 0: restart_xl_eig).
 * Where the device's double precision is slow (not on an A100 or H100), the budget's double-precision
 * steps compute H applied to the moved wavefunctions in single precision (restart_xl_h_fp32: 1 on, 0 off,
 * -1 the default: on there), and the forces of an accepted state take the non-local term's products in
 * single precision (restart_xl_forces_fp32: 1 on, 0 off, -1 the default: on there when the budget has
 * single-precision steps). The single-precision steps
 * before the last evaluate no energy (NaN in the array energy_history). */
int ldft_system_set_positions(ldft_system* s, const double* frac);

/* After commit: nframes frames of this system (fractional positions [nframes][natoms][3] of the same atoms in
 * the same cell) solved together as one packed SCF, every frame a channel of one Hamiltonian. Writes
 * energy[nframes], converged[nframes], iterations[nframes] and, with want_forces, forces[nframes][natoms][3]
 * (zero for a frame that did not converge). The system's own state is untouched. Norm-conserving data
 * sets, nspin 1, real_gamma 0, symmetry off, no Hubbard term or k-point windows. Integer
 * packed_h_applications: the H applications of the call. */
int ldft_system_label_packed(ldft_system* s, int nframes, const double* frac, int want_forces, double* energy,
                             double* forces, int* converged, int* iterations);

/* After commit and before the first SCF of s: start s from the converged state of source, a system of the
 * same atoms, pseudopotentials, spin channels and bands in a slightly different cell (a step of a cell
 * relaxation or of a strain series). The wavefunctions are carried over by their Miller indices and the
 * density and kinetic energy density rebuilt on s's grid; the next ldft_system_scf starts from them
 * (scf_restarted tells). Both systems must be alive; source is not changed. Mixed precision, norm-conserving,
 * no Hubbard shells. */
int ldft_system_adopt(ldft_system* s, ldft_system* source);

/* With the integer parameter profile = 1: wall time per phase since commit or since profile was last set
 * (the count starts again), one line per phase (name,
 * calls, seconds), sorted by time. The text stays valid until the next call. */
const char* ldft_system_profile(ldft_system* s);

/* Introspection (tests and tools): named integers, reals and arrays of a committed system. */
int ldft_system_get_i(const ldft_system* s, const char* key, int64_t* value);
int ldft_system_get_d(const ldft_system* s, const char* key, double* value);
int ldft_system_get_array(const ldft_system* s, const char* name, int index, void* buf, int64_t bytes);

/* ---- Test hooks (operator-level gates; not a stable interface) ------------------------ */

/* Runs the named operator of a committed system on host buffers (see src/api/system_ops.cu for the names
 * and layouts). Buffer sizes are checked. */
int ldft_system_test_op(ldft_system* s, const char* op, const void* in, int64_t in_bytes, void* out,
                        int64_t out_bytes);

/* Batched dense 3D FFT of [batch][n1][n2][n3] complex data. direction: +1 inverse (exp(+i)),
 * -1 forward (exp(-i)); both unnormalised. single: 0 complex128, 1 complex64. */
int ldft_test_fft3d(int n1, int n2, int n3, int batch, int direction, int single, const void* in, void* out);

/* Sum of f(i) = x[i] * y[i] over n doubles through the device reduction (checks parallel_for / reduce_sum). */
int ldft_test_reduce_dot(int64_t n, const double* x, const double* y, double* result);

/* The orthonormalisation ladder on sets x[nks][nb][npw] (complex128): orthonormalised columns into out, the
 * tier used into tier. real: the columns are real functions on the half sphere (real inner product of the
 * coefficients); single: the ladder in single precision (inputs rounded). */
int ldft_test_orthonormalize(int npw, int nb, int nks, int real, int single, const void* x, void* out, int* tier);

/* Device evaluation of the special functions: xyz[n][3] -> solid harmonics ylm[n][16] and their
 * gradients dylm[n][16][3]; x[n] -> spherical Bessel functions jl[n][4] (l = 0..3). */
int ldft_test_special(int64_t n, const double* xyz, const double* x, double* ylm, double* dylm, double* jl);

/* The same for the augmentation charges' range: real spherical harmonics ylm[n][49] (l <= 6) of the
 * directions xyz[n][3] and spherical Bessel functions jl[n][7] (l = 0..6) of x[n]. */
int ldft_test_special6(int64_t n, const double* xyz, const double* x, double* ylm, double* jl);
/* Occupations occ[nspin * nk][nband] and Fermi level of eigenvalues eps (same layout) with k-weights
 * kweight[nk]; smearing by name, width in the units of eps (host). */
int ldft_test_occupations(int nk, int nband, int nspin, const double* eps, const double* kweight, double nelec,
                          const char* smearing, double width, double* occ, double* fermi);
/* Gaunt coefficients of the real harmonics, out[(2 lmax + 1)^2][(lmax + 1)^2][(lmax + 1)^2] (host). */
int ldft_test_gaunt(int lmax, double* out);

/* Device interpolation of a species' radial table at q[n]. kind: vloc_sr, rho_core, rho_atom, beta. */
int ldft_test_table_eval(const ldft_system* s, int species, const char* kind, int ibeta, int64_t n, const double* q,
                         double* val, double* deriv);

/* Ewald sum of point charges z[natoms] at frac[natoms][3] in cell[3][3]: energy (Ha), forces[natoms][3]
 * (Ha/Bohr), stress[3][3] (Ha/Bohr^3). eta_scale multiplies the default splitting parameter. */
int ldft_test_ewald(const double* cell, int natoms, const double* frac, const double* z, double eta_scale,
                    double* energy, double* forces, double* stress);

/* 2D-truncated Ewald sum along z (a_2 = (0, 0, L_z)): Parry (1975) analytic 2D sum plus the Sohier, Calandra
 * and Mauri (PRB 96, 075448, 2017) G = 0 offset +pi L_z Q^2 / (4 A). Same layout and units as ldft_test_ewald. */
int ldft_test_ewald_2d(const double* cell, int natoms, const double* frac, const double* z, double eta_scale,
                       double* energy, double* forces, double* stress);

/* Pointwise exchange-correlation on the device. functional: 0 lda_pz, 1 lda_pw, 2 pbe, 3 lda_pw_qe, 4 pbe_qe.
 * in[n][5] = (rho_up, rho_dn, sigma_upup, sigma_updn, sigma_dndn);
 * out[n][6] = (e per volume, d/d rho_up, d/d rho_dn, d/d sigma_upup, d/d sigma_updn, d/d sigma_dndn). */
int ldft_test_xc_points(int functional, int64_t n, const double* in, double* out);
/* The same with kinetic energy densities (meta-GGAs; functional 5: r2scan).
 * in[n][7] = (rho_up, rho_dn, sigma_upup, sigma_updn, sigma_dndn, tau_up, tau_dn);
 * out[n][8] = the six values above, then d/d tau_up, d/d tau_dn. */
int ldft_test_xc_points_unpolarised(int functional, int64_t n, const double* in, double* out, int alpha_reg);
int ldft_test_xc_points_tau(int functional, int64_t n, const double* in, double* out, int alpha_reg);

#ifdef __cplusplus
}
#endif
#endif /* LOUPDFT_H */
