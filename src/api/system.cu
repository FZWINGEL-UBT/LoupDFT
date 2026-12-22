#include "api/system.hpp"
#include "api/streamed_memory.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>

#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "derived/hirshfeld.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/host_lapack.hpp"
#include "operators/xc_functional.hpp"

namespace ldft {

namespace {
// Parameters that shape what commit() builds. Setting one afterwards would silently have no effect (the
// ASE calculator did exactly that with the Hubbard parameters: review of 28 Nov 2026), so it is refused.
// Transition metals, lanthanides and actinides (ScfOptions::precond_dblock).
bool d_or_f_block(const std::string& element) {
  static const char* const names[] = {
      "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd",
      "Ag", "Cd", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf",
      "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm"};
  for (const char* n : names)
    if (element == n) return true;
  return false;
}

bool build_time_key(const std::string& key) {
  static const char* const names[] = {"ecut", "ecut_rho", "arena_mb", "fft1", "fft2", "fft3", "nbands", "fft_batch", "nspin",
                                      "chefsi_degree", "symmetry_all_translations", "gemm_emulation", "k_window", "mgga_core_tau", "mgga_alpha_reg",
                                      "gemm_mantissa_bits", "gemm_emulation_work", "xc", "eigensolver", "precision",
                                      "tau_gradient_form", "real_gamma", "fp32_ritz", "tail_eig", "dual_grid", "nmr_dual", "nmr_eig",
                                      "fft_prune", "fft_fused", "sym_orbits", "xc_orbits", "rho_real_fft", "table_cache", "search_metric",
                                      "conj_reuse", "tail_metric", "tail_gram", "fft_coop", "tail_rot",
                                      "tail_ortho", "paw_device", "paw_device_share", "rs_projectors", "rs_mask", "hubbard_projectors", "nmr",
                                      "gpus", "ngpu", "gpu_split", "gpu_split_rows", "band_tile", "projector_tile",
                                      "tot_charge", "empty_bands", "countercharge_z", "solvent_epsilon", "solvent_zmin", "solvent_zmax",
                                      "dipole_correction", "dipole_emaxpos", "dipole_eopreg", "dipole_eamp", "coulomb_truncation"};
  for (const char* n : names)
    if (key == n) return true;
  return key.rfind("hubbard_u:", 0) == 0 || key.rfind("hubbard_shell:", 0) == 0;
}
}  // namespace

void System::check_settable(const std::string& key) const {
  LDFT_REQUIRE(!committed() || !build_time_key(key),
               "parameter '" << key << "' is fixed when the system is built: pass it at construction");
}

void System::set_d(const std::string& key, double v) {
  check_settable(key);
  if (key == "ecut") params.ecut = v;
  else if (key == "ecut_rho") params.ecut_rho = v;
  else if (key == "arena_mb") params.arena_mb = v;
  else if (key == "gemm_emulation_work") params.gemm_emulation_work = v;
  else if (key == "paw_device_share") params.paw_device_share = v;
  else if (key == "rs_projectors") params.rs_projectors = v;
  else if (key == "rs_mask") params.rs_mask = v;
  else if (key == "tot_charge") {
    LDFT_REQUIRE(std::isfinite(v), "tot_charge must be finite");
    params.planar.charge = v;
  }
  else if (key == "countercharge_z") {
    LDFT_REQUIRE(v >= 0.0 && v < 1.0, "countercharge_z must be in [0, 1)");
    params.planar.sheet = v;
  }
  else if (key == "solvent_epsilon") {
    LDFT_REQUIRE(std::isfinite(v) && v >= 1.0, "solvent_epsilon must be finite and at least 1");
    params.planar.epsilon = v;
  }
  else if (key == "solvent_zmin" || key == "solvent_zmax") {
    LDFT_REQUIRE(v >= 0.0 && v <= 1.0, key << " must be in [0, 1]");
    (key == "solvent_zmin" ? params.planar.zmin : params.planar.zmax) = v;
  }
  else if (key == "dipole_emaxpos") {
    LDFT_REQUIRE(std::isfinite(v) && v < 1.0, "dipole_emaxpos must be in [0, 1) or negative for 'auto'");
    params.dipole_emaxpos = v;
  }
  else if (key == "dipole_eopreg") {
    LDFT_REQUIRE(std::isfinite(v) && v > 0.0 && v < 1.0, "dipole_eopreg must lie strictly in (0, 1)");
    params.dipole_eopreg = v;
  }
  else if (key == "dipole_eamp") {
    LDFT_REQUIRE(std::isfinite(v), "dipole_eamp must be finite");
    params.dipole_eamp = v;
  }
  else if (key == "mgga_vtau_floor") {
    params.mgga_vtau_floor = v;
    if (potential) potential->xc().set_vtau_floor(v < -1e10 ? -1e300 : v);
  }
  else if (key == "smearing_width") params.scf.width = v;
  else if (key == "fixed_moment") params.scf.fixed_moment = v;
  else if (key == "scf_etol") params.scf.etol = v;
  else if (key == "scf_rtol") params.scf.rtol = v;
  else if (key == "mix_alpha") params.scf.mixer.alpha = v;
  else if (key == "mix_alpha_mag") params.scf.mixer.alpha_mag = v;
  else if (key == "mix_kerker_q0") params.scf.mixer.kerker_q0 = v;
  else if (key == "mix_metric_q1") params.scf.mixer.metric_q1 = v;
  else if (key == "mix_aux_weight") params.scf.mixer.aux_weight = v;
  else if (key == "mix_diel_eps") params.scf.mixer.diel_eps = v;
  else if (key == "mix_screen_tol") params.scf.mixer.screen_tol = v;
  else if (key == "mix_diel_ktf") params.scf.mixer.diel_ktf = v;
  else if (key == "mix_diel_rho0") params.scf.mixer.diel_rho0 = v;
  else if (key == "mix_diel_gap_ref") params.scf.mixer.diel_gap_ref = v;
  else if (key == "mix_diel_eps_max") params.scf.mixer.diel_eps_max = v;
  else if (key == "eig_tol_floor") params.scf.eig_tol_floor = v;
  else if (key == "eig_tol_factor") params.scf.eig_tol_factor = v;
  else if (key == "eig_noise_ratio") params.scf.eig_noise_ratio = v;
  else if (key == "paw_step_energy") params.scf.paw_step_energy = v != 0.0;
  else if (key == "precond_eta") params.scf.precond_eta = v;
  else if (key == "fp32_eig_floor_per_ecut") params.scf.fp32_eig_floor_per_ecut = v;
  else if (key == "max_top_occupation") params.scf.max_top_occupation = v;
  else if (key == "fp32_until") params.scf.fp32_until = v;
  else if (key == "restart_xl_reset") params.scf.restart_xl_reset = v;
  else if (key == "fp32_mix_reset") params.scf.fp32_mix_reset = static_cast<int>(v);
  else if (key.rfind("hubbard_u:", 0) == 0) {
    const std::size_t i = std::stoul(key.substr(10));
    if (hubbard_u.size() <= i) hubbard_u.resize(i + 1, 0.0);
    hubbard_u[i] = v;
  }
  else if (key.rfind("start_mag:", 0) == 0) {
    const std::size_t i = std::stoul(key.substr(10));
    if (params.scf.start_mag.size() <= i) params.scf.start_mag.resize(i + 1, 0.0);
    params.scf.start_mag[i] = v;
  }
  else LDFT_FAIL("unknown parameter '" << key << "'");
}

void System::set_i(const std::string& key, int v) {
  check_settable(key);
  if (key == "fft1") params.fft[0] = v;
  else if (key == "fft2") params.fft[1] = v;
  else if (key == "fft3") params.fft[2] = v;
  else if (key == "nbands") params.nbands = v;
  else if (key == "empty_bands") {
    LDFT_REQUIRE(v >= 0, "empty_bands must be nonnegative");
    params.empty_bands = v;
  }
  else if (key == "nmr") params.nmr = v;
  else if (key == "ngpu") {  // GPUs 0 .. v-1 (params.gpus)
    LDFT_REQUIRE(v >= 0, "ngpu must be nonnegative");
    params.gpus.clear();
    for (int g = 0; g < v; ++g) params.gpus += (g ? "," : "") + std::to_string(g);
  }
  else if (key == "fft_batch") params.fft_batch = v;
  else if (key == "band_tile" || key == "projector_tile") {
    LDFT_REQUIRE(v > 0, key << " must be positive");
    (key == "band_tile" ? params.band_tile : params.projector_tile) = v;
  }
  else if (key == "mgga_core_tau") params.mgga_core_tau = v != 0;
  else if (key == "mgga_alpha_reg") params.mgga_alpha_reg = v;
  else if (key == "k_window") {
    LDFT_REQUIRE(v >= 0, "k_window is 0 (all k-points on the device) or a number of k-points");
    params.k_window = v;
  }
  else if (key == "scf_max_iter") params.scf.max_iter = v;
  else if (key == "final_residual") params.scf.final_residual = v;
  else if (key == "mix_stall_reset") params.scf.mix_stall_reset = v;
  else if (key == "cuda_graphs") params.scf.cuda_graphs = v;
  else if (key == "mix_history") params.scf.mixer.history = v;
  else if (key == "mix_screen_iter") params.scf.mixer.screen_iter = v;
  else if (key == "mix_fcc_repeats") {
    LDFT_REQUIRE(v >= 0, "mix_fcc_repeats must be nonnegative");
    params.scf.mixer.fcc_repeats = v;
  }
  else if (key == "mix_tau") params.scf.mix_tau = v != 0;
  else if (key == "direct_min") params.scf.direct_min = v;
  else if (key == "direct_min_start") params.scf.direct_min_start = v;
  else if (key == "direct_min_iter") params.scf.direct_min_iter = v;
  else if (key == "mix_ldos") params.scf.mixer.ldos = v;
  else if (key == "mix_ldos_model") params.scf.mixer.ldos_model = v;
  else if (key == "mix_diel_local") params.scf.mixer.diel_local = v;
  else if (key == "eig_iter") params.scf.eig_iter = v;
  else if (key == "eig_iter_slab") params.scf.eig_iter_slab = v;
  else if (key == "shrink") {
    LDFT_REQUIRE(v >= 0 && v <= 2, "shrink must be 0 (never), 1 (the tail solver) or 2 (the single-precision phase as well)");
    params.scf.shrink = v;
  }
  else if (key == "precond") {
    LDFT_REQUIRE(v >= 0 && v <= 2, "precond must be 0 (kinetic), 1 (the Hamiltonian's diagonal, guarded) or 2 (always)");
    params.scf.precond = v;
  }
  else if (key == "start_guess") {
    LDFT_REQUIRE(v >= 0 && v <= 3, "start_guess is 0 (random), 1 (kinetic), 2 (atomic) or 3 (mixed)");
    params.scf.start_guess = static_cast<int>(v);
  }
  else if (key == "restart_history") params.scf.restart_history = v;
  else if (key == "restart_fp32") params.scf.restart_fp32 = v != 0;
  else if (key == "restart_waves") params.scf.restart_waves = static_cast<int>(v);
  else if (key == "restart_xl") {
    LDFT_REQUIRE(v == 0 || (v >= 3 && v <= ScfDriver::kXlMaxOrder), "restart_xl is 0 (off) or an order from 3 to "
                                                                        << ScfDriver::kXlMaxOrder);
    params.scf.restart_xl = static_cast<int>(v);
  }
  else if (key == "restart_xl_steps") params.scf.restart_xl_steps = static_cast<int>(v);
  else if (key == "restart_xl_fp32") {
    LDFT_REQUIRE(v >= -1 && v <= 2, "restart_xl_fp32 is -1 (automatic), 0, 1 or 2");
    params.scf.restart_xl_fp32 = static_cast<int>(v);
  }
  else if (key == "restart_xl_rmm") {
    LDFT_REQUIRE(v >= 0 && v <= 4, "restart_xl_rmm is 0 (LOBPCG) or 1 to 4 RMM-DIIS directions");
    params.scf.restart_xl_rmm = static_cast<int>(v);
  }
  else if (key == "restart_xl_forces_fp32") {
    LDFT_REQUIRE(v >= -1 && v <= 1, "restart_xl_forces_fp32 is -1 (automatic), 0 or 1");
    params.scf.restart_xl_forces_fp32 = static_cast<int>(v);
  }
  else if (key == "restart_xl_eig_last") {
    LDFT_REQUIRE(v >= 0, "restart_xl_eig_last is 0 (restart_xl_eig) or an iteration count");
    params.scf.restart_xl_eig_last = static_cast<int>(v);
  } else if (key == "restart_xl_h_fp32") {
    LDFT_REQUIRE(v >= -1 && v <= 1, "restart_xl_h_fp32 is -1 (automatic), 0 or 1");
    params.scf.restart_xl_h_fp32 = static_cast<int>(v);
  } else if (key == "restart_xl_eig") {
    LDFT_REQUIRE(v >= 0, "restart_xl_eig is 0 (eig_iter) or an iteration count");
    params.scf.restart_xl_eig = static_cast<int>(v);
  }
  else if (key == "chefsi_degree") {
    params.chefsi_degree = v;
    params.degree_set = true;
  }
  else if (key == "tau_gradient_form") params.tau_gradient_form = v;
  else if (key == "real_gamma") params.real_gamma = v;
  else if (key == "gpu_split_rows") {
    LDFT_REQUIRE(0 <= v && v <= 2, "gpu_split_rows must be 0, 1 or 2");
    params.gpu_split_rows = v;
  }
  else if (key == "fp32_ritz") params.fp32_ritz = v;
  else if (key == "dual_grid") params.dual_grid = static_cast<int>(v);
  else if (key == "nmr_dual") params.nmr_dual = static_cast<int>(v);
  else if (key == "nmr_eig") {
    LDFT_REQUIRE(0 <= v && v <= 2, "nmr_eig must be 0, 1 or 2");
    params.nmr_eig = static_cast<int>(v);
  }
  else if (key == "tail_eig") {
    LDFT_REQUIRE(v >= 0 && v <= 2, "tail_eig is 0, 1 or 2");
    params.tail_eig = static_cast<int>(v);
  }
  else if (key == "fft_prune") params.fft_prune = v;
  else if (key == "fft_fused") params.fft_fused = v;
  else if (key == "fft_coop") {
    LDFT_REQUIRE(v >= 0 && v <= 2, "fft_coop is 0, 1 or 2");
    params.fft_coop = static_cast<int>(v);
  }
  else if (key == "symmetry_all_translations") symmetry_all_translations = v != 0;
  else if (key == "gemm_emulation") params.gemm_emulation = v;
  else if (key == "sym_orbits") params.sym_orbits = v;
  else if (key == "xc_orbits") params.xc_orbits = v;
  else if (key == "search_metric") params.search_metric = v;
  else if (key == "conj_reuse") params.conj_reuse = v;
  else if (key == "tail_metric") params.tail_metric = v;
  else if (key == "tail_ortho") params.tail_ortho = v;
  else if (key == "paw_device") params.paw_device = v;
  else if (key == "paw_device_share") params.paw_device_share = v;  // 0 or 1 given as integers
  else if (key == "paw_single") {
    LDFT_REQUIRE(v >= 0 && v <= 2, "paw_single is 0, 1 or 2");
    params.paw_single = static_cast<int>(v);
    if (paw) paw->set_single(params.paw_single);
  }
  else if (key == "tail_rot") {
    LDFT_REQUIRE(v >= 0 && v <= 2, "tail_rot is 0, 1 or 2");
    params.tail_rot = static_cast<int>(v);
  }
  else if (key == "tail_gram") {
    LDFT_REQUIRE(v == 0 || v == 1 || v == 2, "tail_gram is 0, 1 or 2");
    params.tail_gram = static_cast<int>(v);
  }
  else if (key == "chol_single") set_cholesky_single(v != 0);  // process-wide (for comparisons)
  else if (key == "host_eig") host_lapack::set_max_order(static_cast<int>(v));  // process-wide
  else if (key == "host_eig_batch") host_lapack::set_max_batch(static_cast<int>(v));  // process-wide
  else if (key == "host_eig_threads") host_lapack::set_threads(static_cast<int>(v));  // process-wide
  else if (key == "rng_gpu") set_random_start_gpu(v != 0);                     // process-wide (comparisons)
  else if (key == "table_cache") params.table_cache = v;
  else if (key == "rho_real_fft") params.rho_real_fft = v;
  else if (key == "gemm_mantissa_bits") params.gemm_mantissa_bits = v;
  else if (key == "profile") {
    // (on a built system the count starts again: a profile of the steps after a warm-up)
    params.profile = v;
    if (dev) {
      dev->profiler().enabled = v != 0;
      dev->profiler().reset();
    }
  }
  else if (key == "seed") params.scf.seed = static_cast<unsigned>(v);
  else if (key == "verbose") params.scf.verbose = v != 0;
  else if (key == "nspin") params.nspin = v;
  else if (key == "dipole_correction") {
    LDFT_REQUIRE(v == 0 || v == 1, "dipole_correction must be 0 or 1");
    params.dipole_correction = v;
  }
  else set_d(key, static_cast<double>(v));  // a whole number for a real parameter (mix_kerker_q0=0)
}

void System::set_s(const std::string& key, const std::string& v) {
  check_settable(key);
  if (key == "xc") params.xc = v;
  else if (key == "smearing") params.smearing = v;
  else if (key == "eigensolver") params.eigensolver = v;
  else if (key == "precision") {
    params.precision = v;
    params.precision_set = true;
  }
  else if (key == "gpus") {
    (void)parse_gpu_list(v);  // (checked now)
    params.gpus = v;
  }
  else if (key == "gpu_split") {
    LDFT_REQUIRE(v == "auto" || v == "k" || v == "bands", "gpu_split: auto, k or bands (got " << v << ")");
    params.gpu_split = v;
  }
  else if (key.rfind("hubbard_shell:", 0) == 0) {
    const std::size_t i = std::stoul(key.substr(14));
    if (hubbard_shell.size() <= i) hubbard_shell.resize(i + 1);
    hubbard_shell[i] = v;
  }
  else if (key == "hubbard_projectors") {
    LDFT_REQUIRE(v == "atomic" || v == "ortho-atomic",
                 "hubbard_projectors must be 'atomic' or 'ortho-atomic', not '" << v << "'");
    hubbard_projectors = v;
  }
  else if (key == "dipole_emaxpos") {
    std::string low = v;
    for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    LDFT_REQUIRE(low == "auto", "dipole_emaxpos string value must be 'auto', not '" << v << "'");
    params.dipole_emaxpos = -1.0;
  }
  else if (key == "coulomb_truncation") {
    std::string low = v;
    for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    LDFT_REQUIRE(low == "none" || low == "2d", "coulomb_truncation must be 'none' or '2d', not '" << v << "'");
    params.coulomb_truncation = low;
  }
  else LDFT_FAIL("unknown string parameter '" << key << "'");
}

int System::fft_batch() const {
  if (params.fft_batch > 0) return params.fft_batch;
  // about 128 MB of double-complex work boxes
  return static_cast<int>(std::min<i64>(256, std::max<i64>(1, (128ll << 20) / (basis->nfft() * 16))));
}

std::size_t System::estimate_arena_bytes() const {
  if (params.eigensolver == "streamed") return streamed_memory_plan(*this).arena_bytes;
  // Every persistent buffer and the largest scratch use, from the basis sizes; 20% and 96 MiB on top
  // for alignment, the library work areas whose size is not known beforehand, and small tables.
  const double n = static_cast<double>(basis->nfft()), ng = basis->ng();
  // (real wavefunctions at Gamma: half the coefficients in the blocks and the projector table; forces and
  // stress then expand the wavefunctions and build a full-sphere table as scratch)
  const double npw_full = basis->npw_pad(), npw = gamma_real ? basis_g->npw_pad() : npw_full;
  // (k-point windows: only the basis arrays are those of all k-points)
  const double nk_all = basis->nk();
  const double nk = params.k_window > 0 && params.k_window < basis->nk() ? params.k_window : nk_all;
  const double nspin = params.nspin, nks = nk * nspin, nb = nbands;
  const double batch = std::max(3, fft_batch());
  double nproj = 0.0;
  for (int a = 0; a < natoms(); ++a) nproj += species[atom_species[a]].nproj();
  // Hubbard shells with real wavefunctions: the projector tables of the half sphere (both precisions and
  // their derivative scratch), and those of the full sphere for the test operators
  int nhub = 0;
  if (gamma_real)
    for (int s : atom_species) {
      if (s >= static_cast<int>(hubbard_u.size()) || hubbard_u[s] == 0.0) continue;
      int bound = 0;
      for (const auto& w : species[s].wfcs) bound = std::max(bound, 2 * w.l + 1);
      nhub += bound;
    }
  const double psi = nks * nb * npw * 16.0;
  double bytes = static_cast<double>(nhub) * nk * (40.0 * npw + 16.0 * npw_full);
  bytes += nk_all * npw * 36.0 + ng * 36.0;                   // basis
  if (nk < nk_all) bytes += 2.0 * nspin * n * 8.0 + nks * nb * 8.0;  // a window's density, tau and weights
  bytes += 2.0 * batch * n * 16.0 + 3.0 * n * 16.0;           // FFT work area, wavefunction boxes, grid boxes
  bytes += 3.0 * ng * 16.0 + n * 8.0;                         // ionic fields
  bytes += nk * nproj * npw * 16.0 * 2.5;                     // projector table (both precisions), strain derivative
  double nshape = 0.0;  // the projectors' position-independent factors: one set per species
  for (std::size_t s = 0; s < species.size(); ++s)
    if (std::find(atom_species.begin(), atom_species.end(), static_cast<int>(s)) != atom_species.end())
      nshape += species[s].nproj();
  bytes += nshape * nk * (npw + (gamma_real ? npw_full : 0.0)) * 16.0;
  bytes += (params.eigensolver == "chefsi" ? (ultrasoft ? 5.0 : 4.0) : params.eigensolver == "davidson" ? 6.0 : 10.0) *
           psi;  // blocks (CheFSI: one more, S x, with an overlap)
  // CheFSI's S^-1 (Woodbury): K [nk][nproj][nproj] and its setup's scratch (B^H B and three nproj^2 blocks)
  if (params.eigensolver == "chefsi" && ultrasoft) bytes += 5.5 * nk * nproj * nproj * 16.0;
  if (params.eigensolver == "chefsi" && params.precision == "mixed") bytes += 2.0 * psi;  // the filter's single blocks
  bytes += nks * (3.0 * nb) * (3.0 * nb) * 16.0 * 6.0;        // subspace matrices
  bytes += static_cast<double>(heev_workspace_bound(3 * nbands, static_cast<int>(nks)));  // dense solver's work
  bytes += 3.0 * nspin * n * 8.0 + nks * nb * 8.0;            // SCF densities, potential, weights
  bytes += 3.0 * nspin * n * 8.0;                             // paired local field, the solver's previous fields
  bytes += 3.0 * nspin * n * 8.0;                             // densities of earlier geometries (restarts)
  if (params.xc == "r2scan") bytes += 3.0 * nspin * n * 8.0 + nspin * ng * 16.0;  // tau in and out, v_tau
  bytes += ng;  // an FCC mixing mask can be requested after commit
  bytes += (2.0 * params.scf.mixer.history + 5.0) * nspin * ng * 16.0 + 2.0 * n * 8.0;  // mixer, components
  bytes += (7.0 * nspin + 4.0) * n * 8.0 + 4.0 * ng * 16.0;   // potential scratch (gradients, h, divergence)
  bytes += psi + 4.0 * nks * nb * nproj * 16.0;               // forces / stress scratch
  if (params.scf.direct_min != 0) bytes += 5.0 * psi;         // direct minimisation (ScfDriver::direct_minimize)
  bytes += 0.5 * psi + nks * nproj * npw * 8.0;               // ... single-precision copies (XL-BOMD budgets)
  if (gamma_real) bytes += nks * nb * npw_full * 16.0 + nproj * npw_full * 16.0 + nspin * static_cast<double>(n) * 8.0;
  if (params.dual_grid != 0 && basis->ecut_rho() > 4.0 * params.ecut * (1.0 + 1e-12)) {
    // the wavefunctions' own grid: its transforms' work area, boxes, basis arrays and field copies
    const auto d = PwBasis::default_fft_dims(have_basis_cell ? Lattice(basis_cell) : lat, params.ecut);
    const double ns = static_cast<double>(d[0]) * d[1] * d[2];
    bytes += (batch + 3.0) * ns * 16.0 + 8.0 * nspin * ns * 8.0 + nk * npw * 36.0 + ng * 36.0;
  }
  bool with_u = false;
  for (double v : hubbard_u) with_u = with_u || v != 0.0;
  if (with_u && hubbard_projectors == "ortho-atomic") {
    // all atomic wavefunctions Phi (and S Phi) on the solvers' basis and, with real wavefunctions, on the
    // full sphere; the adjoints of the forces and stress (y_Phi, L, y_B); the small matrices and the solver
    double natwfc = 0.0;
    for (int s : atom_species)
      for (const auto& w : species[s].wfcs)
        if (w.occupation >= 0.0) natwfc += 2.0 * w.l + 1.0;
    const double tab = ultrasoft ? 2.0 : 1.0;
    bytes += natwfc * nk * 16.0 * tab * (npw + (gamma_real ? npw_full : 0.0));
    bytes += natwfc * nk * npw_full * 16.0 * (nspin + 1.0) + (ultrasoft ? nks * nproj * npw_full * 16.0 : 0.0);
    bytes += nk * natwfc * natwfc * 16.0 * 8.0 +
             static_cast<double>(heev_workspace_bound(static_cast<int>(natwfc), static_cast<int>(nk)));
  }
  if (ultrasoft) {
    // S X, S W, S P and two targets in single precision, and in double (the mixed tail's S X and its target
    // in double, S W, S P, S T and S X in single: 4 of these 5); the Q_ij(G) tables of the species
    bytes += 7.5 * psi;
    for (const Species& sp : species)
      if (sp.ultrasoft) bytes += 0.5 * sp.nproj() * (sp.nproj() + 1.0) * (0.5 * ng + 1.0) * 16.0;  // half sphere
  }
  if (symmetry.nops() > 1) {
    // The symmetriser: the group sum's tables (a lookup on the grid, Miller indices, the operations) and
    // its copy of the components, or the orbits' (offsets, members, phases, extinct members). (Until 28
    // Nov 2026 four bytes per operation and vector were reserved here, for a dense table that no longer
    // exists: 1.2 GiB of a symmetric Si64's reservation; seventh external review.)
    bytes += std::max(4.0 * n + 12.0 * ng + 60.0 * symmetry.nops() + 16.0 * nspin * ng, 24.0 * ng + 4.0) + 2048.0;
  }
  {
    const bool coulomb_2d_on = params.coulomb_truncation == "2d";
    const bool dipole_active = params.dipole_correction != 0 || std::fabs(params.dipole_eamp) > 0.0;
    if (coulomb_2d_on) bytes += static_cast<double>(Coulomb2D::arena_bytes(*basis));
    if (dipole_active) {
      const std::size_t n3 = static_cast<std::size_t>(basis->fft_dims()[2]);
      const std::size_t one = ((n3 * sizeof(double)) + 255) & ~std::size_t(255);
      bytes += static_cast<double>(2 * one + 512);
    }
    if (coulomb_2d_on || dipole_active) bytes += n * 8.0;  // transient v_elstat for planar averages
  }
  if (params.nmr != 0) {
    // NMR (derived/nmr.cu): per k-point the eigensolver's blocks at k + q, nine first-order blocks of the
    // occupied states, the k + q projector tables (KB and GIPAW); the q = 0 response kept as start vectors;
    // the current's boxes. As much of it as three quarters of the free memory hold (the rest in passes).
    double ngp = 0.0;
    for (int s : atom_species)
      for (const auto& o : species[s].gipaw_orbitals) ngp += 2.0 * o.l + 1.0;
    const double npw_e = 1.1 * npw_full + 64.0;
    const double per_k = 1.2 * 16.0 * npw_e * (43.5 * nb + 4.0 * nproj + ngp + 8.0);
    double extra = nk_all * per_k + 16.0 * nk_all * 3.0 * nb * npw_full + 32.0 * n * 16.0 + 64.0 * 1048576.0;
    std::size_t free_b = 0, total_b = 0;
    if (gpuMemGetInfo(&free_b, &total_b) == gpuSuccess) {
      const double room = (0.75 * static_cast<double>(free_b) - (96u << 20)) / 1.2 - bytes;
      extra = std::min(extra, std::max(0.0, room));
    }
    bytes += extra;
  }
  return static_cast<std::size_t>(bytes * 1.2) + (96u << 20);
}

Symmetry System::invariant_operations() const {
  LDFT_REQUIRE(committed(), "system not committed");
  const bool at_gamma = kfrac.size() == 1 && kfrac[0][0] == 0.0 && kfrac[0][1] == 0.0 && kfrac[0][2] == 0.0;
  if (!have_kmesh && !at_gamma)  // the identity, with its atom map
    return Symmetry::from_ops(lat, atom_species, atom_frac, {SymOp{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {0.0, 0.0, 0.0}}});
  Symmetry s = Symmetry::find(lat, atom_species, atom_frac);
  const bool dipole_active = params.dipole_correction != 0 || std::fabs(params.dipole_eamp) > 0.0;
  if (dipole_active || environment) s = s.dipole_compatible(2);
  else if (params.coulomb_truncation == "2d") s = s.coulomb_2d_compatible(2);
  s = s.grid_compatible(basis->fft_dims());
  if (basis_w) s = s.grid_compatible(basis_w->fft_dims());
  if (have_kmesh) s = s.mesh_compatible(kmesh, kshift, true);
  return s;
}

const std::string& System::profile_report() {
  LDFT_REQUIRE(committed(), "system not committed");
  profile_text = dev->profiler().report();
  return profile_text;
}

System::~System() { drop_group(); }

void System::drop_group() noexcept {
  // the peers are destroyed in their own threads (their devices' streams and handles belong to their GPUs)
  if (rank_threads && !peers.empty()) {
    try {
      rank_threads->run([this](int r) {
        // Even a rank error can leave previously matched operations on rank zero's stream.
        System& s = rank_system(r);
        if (s.dev && gpuStreamSynchronize(s.dev->stream()) != gpuSuccess)
          s.comm->abort("rank stream failed during teardown");
        if (r > 0) peers[r - 1].reset();
      });
      comms.front()->retire_device_group();
    } catch (...) {
    }
  }
  peers.clear();
  rank_threads.reset();
  comm = nullptr;
  comms.clear();
}

void System::copy_inputs(const System& src) {
  cell = src.cell;
  have_cell = src.have_cell;
  basis_cell = src.basis_cell;
  have_basis_cell = src.have_basis_cell;
  species = src.species;
  atom_species = src.atom_species;
  atom_frac = src.atom_frac;
  kfrac = src.kfrac;
  kweight = src.kweight;
  have_kmesh = src.have_kmesh;
  kmesh = src.kmesh;
  kshift = src.kshift;
  use_symmetry = src.use_symmetry;
  symmetry_all_translations = src.symmetry_all_translations;
  hubbard_u = src.hubbard_u;
  hubbard_shell = src.hubbard_shell;
  hubbard_projectors = src.hubbard_projectors;
  params = src.params;
}

int System::home_gpu() const {
  const std::vector<int> g = parse_gpu_list(params.gpus);
  return g.empty() ? -1 : g[0];
}

void System::on_ranks(const std::function<void(System&)>& f) {
  if (!rank_threads) {
    f(*this);
    return;
  }
  for (auto& p : peers) p->params = params;  // (the parameters that may change after commit)
  rank_threads->run([&](int r) {
    // (band split: wave_gemm's row split is live while every rank runs the same call)
    System& s = rank_system(r);
    const bool was = s.dev->pause_row_split(false);
    try {
      f(s);
    } catch (...) {
      s.dev->pause_row_split(was);
      throw;
    }
    s.dev->pause_row_split(was);
  });
}

std::vector<double> System::own_channels(const std::vector<double>& v, int per) const {
  if (!kpar()) return v;
  const int nall = kslice.nk_all, nk = basis->nk(), ns = params.nspin;
  LDFT_REQUIRE(v.size() == static_cast<std::size_t>(ns) * nall * per, "own_channels: wrong size");
  std::vector<double> out(static_cast<std::size_t>(ns) * nk * per);
  for (int s = 0; s < ns; ++s)
    std::copy(v.begin() + (static_cast<std::size_t>(s) * nall + kslice.k_first) * per,
              v.begin() + (static_cast<std::size_t>(s) * nall + kslice.k_first + nk) * per,
              out.begin() + static_cast<std::size_t>(s) * nk * per);
  return out;
}

void System::reduce_terms(ForceTerms& f) {
  if (!kpar()) return;
  for (auto* v : {&f.ewald, &f.local, &f.core, &f.nonlocal, &f.hubbard, &f.augmentation, &f.dipole, &f.total})
    if (!v->empty()) comm->allreduce(&(*v)[0][0], 3 * v->size());
}

void System::reduce_terms(StressTerms& t) {
  if (!kpar()) return;
  for (auto* m : {&t.kinetic, &t.hartree, &t.local, &t.xc, &t.core, &t.nonlocal, &t.hubbard, &t.augmentation,
                  &t.ewald, &t.dipole, &t.total})
    comm->allreduce(&m->m[0][0], 9);
}

void System::commit() {
  LDFT_REQUIRE(!committed(), "system already committed");
  const std::vector<int> gpus = parse_gpu_list(params.gpus);
  if (gpus.size() > 1 && !comm) {
    // several GPUs: rank 0 is this system, the others are built alike in their threads
    LDFT_REQUIRE(params.k_window == 0, "several GPUs: not with k_window");
    const int g = static_cast<int>(gpus.size());
    comms = Comm::group(g);
    std::vector<Comm*> cp;
    for (auto& c : comms) cp.push_back(c.get());
    for (int r = 1; r < g; ++r) {
      peers.push_back(std::make_unique<System>());
      peers.back()->copy_inputs(*this);
    }
    for (int r = 0; r < g; ++r) rank_system(r).comm = comms[r].get();
    try {
      rank_threads = std::make_unique<RankThreads>(gpus, cp);
      rank_threads->run([this](int r) { rank_system(r).commit_rank(); });
      // Join any cold vendor initialization before exposing the system. Keep initialization
      // errors on the commit path, including for a system that never runs an SCF.
      (void)comm->backend();
    } catch (...) {
      drop_group();
      throw;
    }
    return;
  }
  commit_rank();
}

void System::check_streamed_options() const {
  const ScfOptions& o = params.scf;
  LDFT_REQUIRE(!o.direct_min && !o.cuda_graphs && !o.start_guess,
               "streamed: direct_min, cuda_graphs and nonrandom start_guess are not supported");
  LDFT_REQUIRE(!o.restart_xl && !o.restart_xl_steps && o.restart_waves <= 0,
               "streamed: restart_xl and restart_waves are not supported; the last orbitals are reused");
  LDFT_REQUIRE(o.mixer.history > 0 && o.mixer.history <= stream_history_capacity_,
               "streamed: mix_history must be positive and cannot exceed its build-time capacity of "
                   << stream_history_capacity_);
}

void System::prepare_basis(int rank, int nranks) {
  LDFT_REQUIRE(have_cell, "no cell set");
  LDFT_REQUIRE(!atom_species.empty(), "no atoms set");
  LDFT_REQUIRE(params.ecut > 0.0, "no plane-wave cutoff set (ecut)");
  LDFT_REQUIRE(params.nspin == 1 || params.nspin == 2, "nspin must be 1 or 2");
  const bool coulomb_2d_on = params.coulomb_truncation == "2d";
  const bool dipole_active = params.dipole_correction != 0 || std::fabs(params.dipole_eamp) > 0.0;
  LDFT_REQUIRE(!(coulomb_2d_on && params.dipole_correction != 0),
               "dipole_correction and coulomb_truncation='2d' cannot both be enabled (double-counts dipole removal)");
  auto& planar = params.planar;
  const bool slab = coulomb_2d_on || params.dipole_correction != 0;
  LDFT_REQUIRE(planar.sheet < 0.0 || slab, "countercharge_z requires dipole_correction or coulomb_truncation='2d'");
  LDFT_REQUIRE(planar.charge == 0.0 || !dipole_active || slab,
               "a charged slab with dipole_eamp requires dipole_correction or coulomb_truncation='2d'");
  if (planar.charge != 0.0 && slab && planar.sheet < 0.0) planar.sheet = .8;
  if (planar.epsilon > 1.0 || planar.zmin >= 0.0 || planar.zmax >= 0.0) {
    LDFT_REQUIRE(params.dipole_correction && params.dipole_eamp == 0.0,
                 "planar solvent requires dipole_correction without an external field");
    LDFT_REQUIRE(planar.zmin >= 0.0 && planar.zmin < planar.zmax,
                 "solvent requires 0 <= solvent_zmin < solvent_zmax <= 1");
  }
  // An external plane/continuum does not move with the atoms. Freeze even the
  // default discontinuity at the cell boundary, including across fresh builds.
  if (planar.active() && dipole_active && params.dipole_emaxpos < 0.0)
    params.dipole_emaxpos = 1.0 - .5 * params.dipole_eopreg;
  LDFT_REQUIRE(params.empty_bands < 0 || params.nbands == 0, "specify either nbands or empty_bands, not both");
  lat = Lattice(cell);
  bool with_u = false;
  for (double u : hubbard_u) with_u = with_u || u != 0.0;
  symmetry = use_symmetry ? Symmetry::find(lat, atom_species, atom_frac) : Symmetry();
  if (use_symmetry) {
    if (dipole_active || planar.active()) symmetry = symmetry.dipole_compatible(2);
    else if (coulomb_2d_on) symmetry = symmetry.coulomb_2d_compatible(2);
  }
  ultrasoft = false;
  for (int a = 0; a < natoms(); ++a)
    if (atom_species[a] >= 0 && atom_species[a] < static_cast<int>(species.size()))
      ultrasoft = ultrasoft || species[atom_species[a]].ultrasoft;
  LDFT_REQUIRE(!ultrasoft || params.eigensolver == "lobpcg" || params.eigensolver == "chefsi",
               "ultrasoft and PAW data sets need the lobpcg or chefsi eigensolver");
  static const std::map<std::string, int> xc_names = {
      {"lda_pz", kXcLdaPz}, {"pz", kXcLdaPz},       {"lda_pw", kXcLdaPw},   {"pw", kXcLdaPw}, {"pbe", kXcPbe},
      {"lda_pw_qe", kXcLdaPwQe}, {"pbe_qe", kXcPbeQe}, {"r2scan", kXcR2scan}};
  const auto it = xc_names.find(params.xc);
  LDFT_REQUIRE(it != xc_names.end(), "unknown exchange-correlation functional '" << params.xc << "'");
  xc_id = it->second;
  const bool streamed = params.eigensolver == "streamed";
  if (streamed) {
    // The projector builder consumes the entire species table, even unused entries.
    for (const Species& sp : species)
      LDFT_REQUIRE(!sp.paw && !sp.ultrasoft, "streamed: all species must be norm-conserving, including " << sp.element);
    if (!params.precision_set) params.precision = "double";
    if (!params.degree_set) params.chefsi_degree = 0;
    LDFT_REQUIRE(params.precision == "double", "streamed requires double precision, not mixed");
    LDFT_REQUIRE(params.chefsi_degree == 0 || params.chefsi_degree >= 2, "streamed: chefsi_degree is 0 or at least 2");
    LDFT_REQUIRE(!params.k_window && params.gpu_split != "bands",
                 "streamed: use k-point parallelism without k_window or band splitting");
    LDFT_REQUIRE(!params.nmr && params.rs_projectors == 0.0 && params.real_gamma != 1,
                 "streamed: complex reciprocal-space projectors, no real_gamma or NMR");
    LDFT_REQUIRE(!with_u || hubbard_projectors == "atomic", "streamed: only atomic Hubbard projectors");
    LDFT_REQUIRE(!xc_is_mgga(xc_id), "streamed: meta-GGA is not supported");
    LDFT_REQUIRE(params.ecut_rho <= 4.0 * params.ecut * (1.0 + 1e-12), "streamed: use ecut_rho = 4 * ecut");
    stream_history_capacity_ = params.scf.mixer.history;
    check_streamed_options();
  }
  if (use_symmetry && !symmetry_all_translations) {
    std::array<int, 3> dims = params.fft;
    if (dims[0] == 0 && dims[1] == 0 && dims[2] == 0)
      dims = PwBasis::default_fft_dims(have_basis_cell ? Lattice(basis_cell) : lat, params.ecut, params.ecut_rho);
    symmetry = symmetry.grid_compatible(dims);
  }
  if (have_kmesh) {
    // only the operations that keep the mesh: the same group reduces it and completes its sums
    if (use_symmetry) symmetry = symmetry.mesh_compatible(kmesh, kshift, true);
    const KMesh mesh = monkhorst_pack(kmesh, kshift, use_symmetry ? &symmetry : nullptr, use_symmetry);
    kfrac = mesh.k;
    kweight = mesh.w;
    // A mesh the operations did not reduce (e.g. the Gamma point alone) is complete: density, forces and
    // stress come out symmetric by themselves, and the operations (thousands in a supercell) are dropped.
    if (static_cast<int>(kfrac.size()) == kmesh[0] * kmesh[1] * kmesh[2]) symmetry = Symmetry();
  }
  if (kfrac.empty()) {
    kfrac.push_back({{0.0, 0.0, 0.0}});
    kweight.push_back(1.0);
  }
  kfrac_all = kfrac;
  kweight_all = kweight;
  double kweight_sum = 1.0;
  band_split = nranks > 1 && (params.gpu_split == "bands" ||
                              (params.gpu_split == "auto" && static_cast<int>(kfrac.size()) < nranks));
  LDFT_REQUIRE(!streamed || !band_split, "streamed: need at least one irreducible k-point per GPU");
  if (band_split) {
    // several GPUs on one k-point: every rank holds all of it, the bands' transforms are split (stage B)
    LDFT_REQUIRE(kfrac.size() == 1, "several GPUs: " << kfrac.size() << " k-points for " << nranks
                                                     << " GPUs (the bands are split for one k-point only; with "
                                                        "several, give each GPU a k-point of its own)");
    kslice.nk_all = 1;
    kslice.k_first = 0;
  } else if (nranks > 1) {
    // several GPUs: this rank's slice of the k-points (rank q: [nk q / G, nk (q + 1) / G)), with their weights
    const int nall = static_cast<int>(kfrac.size()), g = nranks, r = rank;
    LDFT_REQUIRE(nall >= g, "several GPUs: " << nall << " k-points for " << g
                                             << " GPUs (each GPU needs a k-point of its own)");
    const int k0 = static_cast<int>(static_cast<long long>(nall) * r / g);
    const int k1 = static_cast<int>(static_cast<long long>(nall) * (r + 1) / g);
    kfrac.assign(kfrac_all.begin() + k0, kfrac_all.begin() + k1);
    kweight.assign(kweight_all.begin() + k0, kweight_all.begin() + k1);
    kweight_sum = 0.0;
    for (double w : kweight) kweight_sum += w;
    kslice.nk_all = nall;
    kslice.k_first = k0;
  }
  atom_cart.clear();
  // Uniform compensating background in 3D: Ewald removes ionic G=0 (including
  // its background term), Hartree omits G=0 and the local PP keeps only the
  // finite short-range alpha term there. Never rescale the ionic valences.
  nelec = -planar.charge;
  for (int a = 0; a < natoms(); ++a) {
    LDFT_REQUIRE(atom_species[a] >= 0 && atom_species[a] < static_cast<int>(species.size()),
                 "atom " << a << " names species " << atom_species[a] << " which was not added");
    atom_cart.push_back(lat.frac_to_cart(atom_frac[a]));
    nelec += species[atom_species[a]].zval;
  }
  LDFT_REQUIRE(nelec > 0.0 && nelec < std::numeric_limits<int>::max(),
               "tot_charge gives an invalid electron count: " << nelec);
  Lattice blat;
  if (have_basis_cell) blat = Lattice(basis_cell);
  basis = std::make_unique<PwBasis>(lat, params.ecut, kfrac, kweight, params.fft, have_basis_cell ? &blat : nullptr,
                                    false, params.ecut_rho, kweight_sum);
  {
    // A k-point shard containing only Gamma is still part of a complex calculation. All ranks
    // must use the same representation and participate in the wave-force and stress reductions.
    const bool at_gamma = kfrac_all.size() == 1 && kfrac[0][0] == 0.0 && kfrac[0][1] == 0.0 && kfrac[0][2] == 0.0;
    const bool can = at_gamma && (params.eigensolver == "lobpcg" || params.eigensolver == "chefsi") &&
                     params.tau_gradient_form == 0;
    LDFT_REQUIRE(params.real_gamma != 1 || can,
                 "real_gamma = 1 needs the single k-point Gamma, the lobpcg or chefsi eigensolver and "
                 "tau_gradient_form = 0");
    gamma_real = can && params.real_gamma != 0;
    if (gamma_real) basis_g = std::make_unique<PwBasis>(*basis, PwBasis::HalfOf{});
  }
  nbands = params.nbands;
  if (nbands <= 0) {
    // occupied bands plus a margin of empty ones (with a fixed moment, those of the majority spin)
    const double moment = params.nspin == 2 && std::isfinite(params.scf.fixed_moment) ? std::fabs(params.scf.fixed_moment) : 0.0;
    LDFT_REQUIRE(moment <= nelec + 1e-9, "fixed_moment exceeds the electron count");
    const int nocc = std::max(1, static_cast<int>(std::ceil((nelec + moment) / 2.0 - 1e-9)));
    const bool smear = smearing_from_name(params.smearing) != Smearing::None;
    const i64 margin = params.empty_bands >= 0 ? params.empty_bands :
        smear ? std::max<i64>(8, (2LL * nocc + 4) / 5) : std::max(4, nocc / 5);
    LDFT_REQUIRE(margin <= std::numeric_limits<int>::max() - nocc, "empty_bands exceeds supported band count");
    nbands = nocc + static_cast<int>(margin);
  }
  LDFT_REQUIRE(!band_split || nbands >= nranks, "band split requires at least one band per rank");
  if (with_u) {
    hubbard_shell_index.assign(species.size(), -1);
    hubbard_u_species.assign(species.size(), 0.0);
    for (std::size_t s = 0; s < species.size(); ++s) {
      if (s >= hubbard_u.size() || hubbard_u[s] == 0.0) continue;
      LDFT_REQUIRE(s < hubbard_shell.size() && !hubbard_shell[s].empty(),
                   "DFT+U: species " << s << " has a U but no shell (hubbard_shell:" << s << ")");
      auto upper = [](std::string t) {
        for (char& ch : t) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        return t;
      };
      for (std::size_t w = 0; w < species[s].wfcs.size(); ++w)
        if (upper(species[s].wfcs[w].label) == upper(hubbard_shell[s])) hubbard_shell_index[s] = static_cast<int>(w);
      LDFT_REQUIRE(hubbard_shell_index[s] >= 0, "DFT+U: the pseudopotential of species " << s
                   << " has no atomic wavefunction '" << hubbard_shell[s] << "'");
      hubbard_u_species[s] = hubbard_u[s];
    }
  }
  if (streamed) {
    for (int k = 0; k < basis->nk(); ++k)
      LDFT_REQUIRE(nbands <= basis->ndim(k), "streamed: nbands exceeds the plane-wave count at k=" << kslice.k_first + k);
    for (int s : atom_species) {
      const int w = with_u ? hubbard_shell_index[s] : -1;
      const int count = std::max(species[s].nproj(), w < 0 ? 0 : 2 * species[s].wfcs[w].l + 1);
      LDFT_REQUIRE(params.projector_tile >= count, "streamed: projector_tile must fit a whole atom ("
                   << species[s].element << " needs " << count << ")");
    }
  }
}

void System::commit_rank() {
  prepare_basis(comm ? comm->rank() : 0, ranks());
  const bool streamed = params.eigensolver == "streamed";
  const bool with_u = !hubbard_shell_index.empty();
  const bool coulomb_2d_on = params.coulomb_truncation == "2d";
  const bool dipole_active = params.dipole_correction != 0 || std::fabs(params.dipole_eamp) > 0.0;
  const auto& planar = params.planar;
  // The streamed plan also validates BLAS panel sizes, even with an explicit arena override.
  const std::size_t arena_bytes = streamed ? streamed_memory_plan(*this).requested_arena_bytes :
      params.arena_mb > 0.0 ? static_cast<std::size_t>(params.arena_mb * 1048576.0) : estimate_arena_bytes();
  dev.reset(Device::acquire(arena_bytes));
  dev->set_row_split(nullptr, 0, 0.0);  // (set below for a band-split group)
  dev->pause_row_split(false);
  dev->profiler().enabled = params.profile != 0;
  if (params.gemm_emulation) {
    const bool per_product = params.gemm_emulation == 3;
    dev->set_gemm_emulation(params.gemm_emulation,
                            per_product && params.gemm_mantissa_bits == 0 ? 46 : params.gemm_mantissa_bits);
    if (per_product) {
      // The largest double-precision products are the band blocks' (bands x bands x coefficients): a
      // system whose largest is below any crossover seen so far (1e9 on an RTX 4000 Ada) is not measured for.
      const double largest = static_cast<double>(nbands) * nbands * 4.0 * basis->npw_pad() * (gamma_real ? 0.25 : 1.0);
      if (params.gemm_emulation_work > 0.0) dev->set_gemm_emulation_work(params.gemm_emulation_work);
      else if (largest > 2e8 && (!comm || comm->rank() == 0)) dev->calibrate_gemm_emulation();
      if (comm) {  // (several GPUs: rank 0's measured crossover on every rank, so that they all round alike)
        double w = dev->gemm_emulation_work();
        comm->broadcast(&w, sizeof(w));
        dev->set_gemm_emulation_work(w);
      }
    }
  }
  if (comm) {
    comm->attach(*dev);
    // All ranks have their arenas. Overlap a fresh NCCL/RCCL team with the independent
    // basis uploads, tables, FFTs and operators. Peer setup still finishes here.
    comm->setup_device(true);
  }
  basis->upload(*dev);
  const bool windows = params.k_window > 0 && params.k_window < basis->nk();
  if (windows) {
    LDFT_REQUIRE(!ultrasoft && !with_u && !gamma_real && params.eigensolver == "lobpcg" && params.scf.direct_min == 0 &&
                     !(basis->ecut_rho() > 4.0 * params.ecut * (1.0 + 1e-12)),
                 "k_window: norm-conserving data sets without DFT+U, the lobpcg eigensolver, no direct_min, a "
                 "density cutoff of four times the wavefunctions'");
    basis_k = std::make_unique<PwBasis>(*basis, PwBasis::Window{0, params.k_window});
  }
  if (streamed) basis_k = std::make_unique<PwBasis>(*basis, PwBasis::Window{0, 1});
  const PwBasis& wave_basis = basis_k ? *basis_k : *basis;
  const int wave_spins = streamed ? 1 : params.nspin;
  if (gamma_real) {
    basis_g->upload(*dev);
    const std::vector<i32> pos = basis_g->positions_in(*basis, false), neg = basis_g->positions_in(*basis, true);
    d_gamma_pos = dev->arena().alloc<i32>(pos.size());
    d_gamma_neg = dev->arena().alloc<i32>(neg.size());
    dev->upload(d_gamma_pos, pos.data(), pos.size() * sizeof(i32));
    dev->upload(d_gamma_neg, neg.data(), neg.size() * sizeof(i32));
  }

  const double qmax_rho = std::sqrt(2.0 * basis->ecut_rho()) * 1.1;
  const double qmax_wfc = std::sqrt(2.0 * params.ecut) * 1.1;
  ff.clear();
  for (const Species& sp : species)
    ff.push_back(params.table_cache != 0 ? FormFactors::cached(sp, qmax_rho, qmax_wfc) : FormFactors(sp, qmax_rho, qmax_wfc));

  atoms = std::make_unique<AtomList>(*dev, lat, atom_species, atom_frac);
  tables = std::make_unique<SpeciesTables>(*dev, species, ff);
  const int batch = fft_batch();
  fft = std::make_unique<Fft3d>(*dev, basis->fft_dims()[0], basis->fft_dims()[1], basis->fft_dims()[2],
                                std::max(batch, 3));
  grid = std::make_unique<RhoGrid>(*dev, *basis, *fft, params.rho_real_fft != 0);
  coulomb_2d.reset();
  dipole.reset();
  if (coulomb_2d_on) {
    coulomb_2d = std::make_unique<Coulomb2D>(*dev, *basis);
    coulomb_2d->validate_atoms(*atoms, *tables);
  }
  if (dipole_active) {
    DipoleOptions dopt;
    dopt.dipfield = params.dipole_correction != 0;
    dopt.emaxpos = params.dipole_emaxpos;
    dopt.eopreg = params.dipole_eopreg;
    dopt.eamp = params.dipole_eamp;
    if (planar.sheet >= 0.0)
      dopt.counter_dipole = -planar.charge * lat.a_len(2) *
                           DipoleCorrection::saw(dopt.emaxpos, dopt.eopreg, planar.sheet);
    dipole = std::make_unique<DipoleCorrection>(*dev, *grid, *atoms, *tables, dopt, &species);
  }
  if (planar.active())
    environment = std::make_unique<PlanarEnvironment>(planar, *grid, *tables, *atoms, species, dipole.get(),
                                                       coulomb_2d_on);
  ions = std::make_unique<IonicFields>(*dev, *grid, *tables, coulomb_2d.get());
  ions->set_core_tau(params.mgga_core_tau != 0);
  if (xc_is_mgga(xc_id) && params.mgga_core_tau != 0) {
    // A model core's tau needs more Fourier components than its charge (PLAN.md 5): say so where the density
    // cutoff leaves |tau_c(q)| above 1e-3 of tau_c(0). The kernels' smooth floor of tau keeps the energy smooth
    // there, but the forces meet the energy's differences only to about 1e-5 Ha/Bohr (LiF at 20 Ha).
    const double qrho = std::sqrt(2.0 * basis->ecut_rho());
    for (const Species& sp : species) {
      if (!sp.nlcc) continue;
      const double t0 = FormFactors::tau_core_at(sp, 0.0);
      if (!(t0 > 0.0)) continue;
      double qneed = 0.0;
      for (double q = 0.25; q <= 40.0; q += 0.25)
        if (std::fabs(FormFactors::tau_core_at(sp, q)) > 1e-3 * t0) qneed = q;
      if (qneed > qrho)
        std::fprintf(stderr,
                     "loupdft: warning: the core tau of %s needs ecut_rho %.0f Ha (ecut %.0f Ha at 4x) to be resolved; "
                     "ecut_rho is %.0f Ha (mgga_core_tau = 0 drops it)\n",
                     sp.element.c_str(), 0.5 * qneed * qneed, 0.125 * qneed * qneed, basis->ecut_rho());
    }
  }
  ions->update(*atoms);
  potential = std::make_unique<EffectivePotential>(*dev, *grid, *ions, xc_id, params.nspin, coulomb_2d.get(),
                                                   dipole.get(), environment.get());
  if (params.xc_orbits) potential->xc().set_orbits(symmetry);
  potential->xc().set_vtau_floor(params.mgga_vtau_floor < -1e10 ? -1e300 : params.mgga_vtau_floor);
  potential->xc().set_alpha_reg(params.mgga_alpha_reg > 0);  // (ultrasoft and PAW: on below, whatever it says)
  wfft = std::make_unique<WaveFft>(*dev, wave_basis, *fft, batch);
  wfft->set_pruning(params.fft_prune != 0);
  wfft->set_fused(params.fft_fused);
  wfft->set_coop(params.fft_coop);
  LDFT_REQUIRE(params.precision == "mixed" || params.precision == "double", "precision must be 'mixed' or 'double'");
  const bool mixed = params.precision == "mixed" && params.eigensolver == "lobpcg" && !windows;
  // CheFSI's filter in single precision needs the single-precision projector tables as well
  const bool chefsi_single = params.precision == "mixed" && params.eigensolver == "chefsi";
  const bool tables32 = mixed || chefsi_single;
  if (gamma_real) {
    wfft_g = std::make_unique<WaveFft>(*dev, *basis_g, *fft, batch, wfft->buffer());
    wfft_g->set_pruning(params.fft_prune != 0);
    wfft_g->set_fused(params.fft_fused);
    wfft_g->set_coop(params.fft_coop);
    nonlocal_g = std::make_unique<NonlocalProjectors>(*dev, *basis_g, *tables, species, *atoms, tables32,
                                                      ultrasoft ? params.nspin : 1);
    ham_g = std::make_unique<Hamiltonian>(*dev, *wfft_g, *nonlocal_g, params.nspin);
    density_g = std::make_unique<DensityBuilder>(*dev, *wfft_g, params.nspin);
  } else {
    nonlocal = std::make_unique<NonlocalProjectors>(*dev, wave_basis, *tables, species, *atoms, tables32,
                                                    ultrasoft ? params.nspin : 1, streamed ? params.projector_tile : 0);
    ham = std::make_unique<Hamiltonian>(*dev, *wfft, *nonlocal, wave_spins);
    ham->set_tau_form(params.tau_gradient_form == 0);
  }
  if (params.rs_projectors > 0.0) {
    LDFT_REQUIRE(gamma_real && !ultrasoft, "rs_projectors: real wavefunctions at Gamma (real_gamma = 1) and "
                                           "norm-conserving data sets");
    rs_proj = std::make_unique<RealSpaceProjectors>(*dev, *basis_g, species, *atoms, *nonlocal_g, params.rs_projectors,
                                                    params.rs_mask);
    ham_g->set_real_space(rs_proj.get());
  }
  if (ultrasoft) {
    // the projectors of the wavefunctions' basis (the half sphere for real wavefunctions) carry the overlap
    // and the screened D; the augmentation charges and the one-centre terms live on the density grid
    NonlocalProjectors& nl = scf_nonlocal();
    augmentation = std::make_unique<Augmentation>(*dev, *grid, *tables, species, *atoms, nl, params.nspin);
    nl.set_qmat(augmentation->qmat());  // before the solvers are built: they carry S X then
    potential->xc().set_alpha_reg(true);  // (the grid's tau carries no augmentation: xc_tau_alpha_reg)
    paw = std::make_unique<PawOneCentre>(species, *atoms, augmentation->nmax(), params.nspin, xc_id,
                                         params.mgga_core_tau != 0);
    if (paw->active()) {
      paw->set_symmetry(symmetry, lat);
      if (params.paw_device) paw->set_device(dev.get(), params.paw_device_share);
      paw->set_single(params.paw_single);
    } else {
      paw.reset();
    }
  }
  if (with_u) {
    // The Hubbard projectors are pseudo-atomic orbitals, real functions, and the occupation and coupling
    // matrices are real and symmetric: the operator keeps real wavefunctions real, so with them it lives
    // on the half sphere like the pseudopotential's projectors (seventh external review, 28 Nov 2026: a
    // system with U used to fall back to complex wavefunctions; LiF8 and Fe2 with r2SCAN+U 39% faster).
    hubbard = std::make_unique<HubbardU>(*dev, gamma_real ? *basis_g : wave_basis, *tables, species, *atoms,
                                         hubbard_shell_index, hubbard_u_species, params.nspin, tables32,
                                         hubbard_projectors == "ortho-atomic", streamed ? params.projector_tile : 0);
    // (with ultrasoft and PAW data sets the projectors are S phi: the overlap was set above)
    if (ultrasoft) hubbard->set_overlap(&scf_nonlocal(), *atoms);
    hubbard->set_symmetry(symmetry, lat);
    scf_ham().set_hubbard(&hubbard->projectors(), hubbard->ortho());
  }
  if (!gamma_real) {
    density = std::make_unique<DensityBuilder>(*dev, *wfft, wave_spins);
    density->set_tau_form(params.tau_gradient_form == 0);
  }
  Hamiltonian* const ham_scf = &scf_ham();  // (the name ham below: the one the solvers and the SCF use)
  if (params.dual_grid != 0 && basis->ecut_rho() > 4.0 * params.ecut * (1.0 + 1e-12)) {
    // the same plane-wave spheres on the grid of four times the wavefunction cutoff
    const Lattice blat = have_basis_cell ? Lattice(basis_cell) : lat;
    double kweight_sum = 0.0;
    for (double w : kweight) kweight_sum += w;
    auto bw = std::make_unique<PwBasis>(lat, params.ecut, kfrac, kweight, std::array<int, 3>{0, 0, 0},
                                        have_basis_cell ? &blat : nullptr, gamma_real, 0.0, kweight_sum);
    const auto& small = bw->rho_sphere().miller;
    const auto& fine = basis->rho_sphere().miller;
    bool fits = bw->nfft() < basis->nfft() && small.size() <= fine.size() &&
                std::equal(small.begin(), small.end(), fine.begin());
    for (int k = 0; fits && k < basis->nk(); ++k) fits = bw->sphere(k).miller == ham_scf->basis().sphere(k).miller;
    if (fits) {
      basis_w = std::move(bw);
      basis_w->upload(*dev);
      const auto d = basis_w->fft_dims();
      fft_w = std::make_unique<Fft3d>(*dev, d[0], d[1], d[2], std::max(batch, 3));
      grid_w = std::make_unique<RhoGrid>(*dev, *basis_w, *fft_w, params.rho_real_fft != 0);
      wfft_w = std::make_unique<WaveFft>(*dev, *basis_w, *fft_w, batch, wfft->buffer());
      wfft_w->set_pruning(params.fft_prune != 0);
      wfft_w->set_fused(params.fft_fused);
      wfft_w->set_coop(params.fft_coop);
      ham_w = std::make_unique<Hamiltonian>(*dev, *wfft_w, ham_scf->nonlocal(), params.nspin);
      ham_w->set_tau_form(params.tau_gradient_form == 0);
      ham_scf->set_dual(*grid, *grid_w, *ham_w);
      density_w = std::make_unique<DensityBuilder>(*dev, *wfft_w, params.nspin);
      density_w->set_tau_form(params.tau_gradient_form == 0);
      (gamma_real ? *density_g : *density).set_dual(*grid, *grid_w, *density_w);
    }
  }
  std::function<void()> promote, demote;
  if (streamed) {
    auto driver = std::make_unique<ChannelDriver>(*dev, *basis, *basis_k, *nonlocal, *atoms, *ham, *density,
                                                  hubbard.get(), params.nspin, nbands, params.band_tile, params.chefsi_degree);
    channels = driver.get();
    davidson = std::move(driver);
  } else if (params.eigensolver == "lobpcg") {
    blocks = std::make_unique<WaveBlocks>(
        *dev, static_cast<i64>(ham_scf->nks()) * nbands * ham_scf->basis().npw_pad());
    if (mixed) {
      // single precision first; then double-precision vectors with single-precision search directions (with
      // an overlap operator as well)
      auto tail = std::make_unique<LobpcgMixed>(*dev, *ham_scf, nbands, *blocks);
      solver32 = std::make_unique<Lobpcg<float>>(*dev, *ham_scf, nbands, *blocks);
      tail->set_tail_eig(params.tail_eig);
      tail->set_tail_metric(params.tail_metric != 0);
      tail->set_tail_gram(params.tail_gram);
      tail->set_tail_rot(params.tail_rot);
      tail->set_tail_ortho(params.tail_ortho != 0);
      LobpcgMixed* s64 = tail.get();
      Lobpcg<float>* s32 = solver32.get();
      promote = [s64, s32] { s64->adopt(s32->psi()); };
      demote = [s64, s32] { s32->adopt(s64->psi()); };
      davidson = std::move(tail);
    } else {
      davidson = std::make_unique<Lobpcg<double>>(*dev, *ham_scf, nbands, *blocks);
    }
  }
  else if (params.eigensolver == "davidson") davidson = std::make_unique<Davidson>(*dev, *ham, nbands);
  else if (params.eigensolver == "chefsi") davidson = std::make_unique<Chefsi>(*dev, *ham_scf, nbands, params.chefsi_degree, chefsi_single);
  else LDFT_FAIL("unknown eigensolver '" << params.eigensolver << "'");
  if (solver32) solver32->set_fp32_ritz(params.fp32_ritz != 0);
  if (solver32) solver32->set_search_metric(params.search_metric);
  if (solver32) solver32->set_conj_reuse(params.conj_reuse != 0);
  if (auto* l = dynamic_cast<Lobpcg<double>*>(davidson.get())) l->set_conj_reuse(params.conj_reuse != 0);
  symmetrizer = std::make_unique<DensitySymmetrizer>(*dev, *basis, symmetry, params.sym_orbits != 0);
  if (windows)
    kwindows = std::make_unique<KWindows>(*dev, *basis, *basis_k, *nonlocal, *atoms, *ham, *density, *davidson,
                                          params.nspin);
  scf_driver = std::make_unique<ScfDriver>(*dev, *grid, *ions, *potential, *ham_scf,
                                           gamma_real ? *density_g : *density,
                                           windows ? static_cast<Eigensolver&>(*kwindows) : *davidson, *atoms, *tables,
                                           nelec, symmetrizer.get(), solver32.get(), promote, hubbard.get(),
                                           augmentation.get(), ultrasoft ? &scf_nonlocal() : nullptr, demote,
                                           paw.get());
  if (windows) scf_driver->set_kwindows(kwindows.get());
  if (band_split) {
    scf_ham().set_band_split(comm);
    if (params.gpu_split_rows) {  // Gram products (row slices) and rotations (column slices), live inside on_ranks only
      dev->set_row_split(comm, scf_ham().basis().npw_pad(), params.gpu_split_rows >= 2 ? 0.0 : double(1 << 24));
      dev->pause_row_split(true);
    }
    scf_driver->set_band_comm(comm);
  } else if (comm) {
    // several GPUs: the plane waves of every k-point (the random start's stream), the solvers' slice
    std::vector<double> mine;
    for (int k = 0; k < basis->nk(); ++k) mine.push_back(static_cast<double>(basis->sphere(k).n()));
    const std::vector<double> all = comm->allgather(mine);
    kslice.npw_all.assign(all.begin(), all.end());
    davidson->set_k_slice(&kslice);
    if (solver32) solver32->set_k_slice(&kslice);
    scf_driver->set_comm(comm, &kslice, kweight_all);
  }
}

void System::adopt(System& src) {
  LDFT_REQUIRE(committed() && src.committed() && this != &src, "adopt needs two committed systems");
  LDFT_REQUIRE(!comm && !src.comm, "adopt is not built for several GPUs");
  LDFT_REQUIRE(!channels && !src.channels, "adopt requires resident wavefunctions, not streamed");
  LDFT_REQUIRE(solver32 && last_scf.iterations == 0, "adopt needs a fresh system in mixed precision");
  LDFT_REQUIRE(src.last_scf.iterations > 0 && src.last_scf.converged, "the source has no converged state");
  LDFT_REQUIRE(params.nspin == src.params.nspin && nbands == src.nbands && atom_species == src.atom_species &&
                   species.size() == src.species.size() && std::fabs(nelec - src.nelec) < 1e-10,
               "adopt: the systems differ in atoms, spin channels, electrons or bands");
  LDFT_REQUIRE(!ultrasoft && !src.ultrasoft, "adopt is not built for ultrasoft data sets");
  LDFT_REQUIRE(static_cast<bool>(hubbard) == static_cast<bool>(src.hubbard) &&
                   (!hubbard || (hubbard_shell_index == src.hubbard_shell_index &&
                                 hubbard_u_species == src.hubbard_u_species)),
               "adopt: the systems differ in their Hubbard shells");
  for (std::size_t i = 0; i < species.size(); ++i)
    LDFT_REQUIRE(species[i].path == src.species[i].path, "adopt: different pseudopotentials");
  {
    bool emax_ok = static_cast<bool>(dipole) == static_cast<bool>(src.dipole);
    if (emax_ok && dipole) {
      double de = dipole->emaxpos_used() - src.dipole->emaxpos_used();
      de -= std::round(de);
      emax_ok = std::fabs(de) < 1e-9;
    }
    LDFT_REQUIRE(params.coulomb_truncation == src.params.coulomb_truncation &&
                     params.planar.sheet == src.params.planar.sheet && params.planar.epsilon == src.params.planar.epsilon &&
                     params.planar.zmin == src.params.planar.zmin && params.planar.zmax == src.params.planar.zmax &&
                     params.dipole_correction == src.params.dipole_correction &&
                     std::fabs(params.dipole_eopreg - src.params.dipole_eopreg) < 1e-12 &&
                     std::fabs(params.dipole_eamp - src.params.dipole_eamp) < 1e-12 && emax_ok,
                 "adopt: the systems differ in slab electrostatics (coulomb_truncation or dipole settings)");
  }
  LDFT_REQUIRE(!gamma_real || src.gamma_real, "adopt: real wavefunctions cannot start from complex ones");
  const PwBasis& a = src.scf_ham().basis();
  const PwBasis& b = scf_ham().basis();
  const int na = a.nk(), nk = b.nk(), ns = params.nspin, nb = nbands, pa = a.npw_pad(), pb = b.npw_pad();
  // where each plane wave of the source sits (index + 1; of a real source also minus that for -G, whose
  // coefficient is the conjugate)
  using Key = std::array<i32, 3>;
  std::vector<std::map<Key, int>> where(na);
  for (int k = 0; k < na; ++k) {
    const GSphere& s = a.sphere(k);
    for (int g = 0; g < s.n(); ++g) {
      const i32* m = &s.miller[3 * g];
      where[k][{m[0], m[1], m[2]}] = g + 1;
      if (src.gamma_real && g > 0) where[k][{-m[0], -m[1], -m[2]}] = -(g + 1);
    }
  }
  std::vector<i32> from_k(nk), from_g(static_cast<std::size_t>(nk) * pb, 0);
  std::vector<double> weight(static_cast<std::size_t>(ns) * nk * nb);
  // A target of lower symmetry needs k-points the source did not keep: they are in the stars of the
  // source's k-points, and the wavefunction there is the source's rotated by one of its operations,
  // psi_Rk(G) = exp(-i (Rk + G) . t) psi_k(R^-1 G) (eighth external review, 28 Nov 2026: a displaced and
  // strained LiF8 on a 3x3x3 mesh, 4 -> 14 k-points, 18% less than a cold start). Without spin only.
  const bool use_star = ns == 1;
  std::vector<c64> phases;  // [nk][npw]: the translations' phases, where an operation was needed
  for (int k = 0; k < nk; ++k) {
    int operation = -1;
    // the nearest k-point of the source, or of its time-reversed set, up to a reciprocal lattice vector
    double best = 1e100;
    Key shift{};
    int sign = 1;
    for (int j = 0; j < na; ++j)
      for (int tr : {1, -1}) {
        Vec3 dk;
        Key t{};
        for (int c = 0; c < 3; ++c) {
          const double u = b.kfrac()[k][c] - tr * a.kfrac()[j][c];
          t[c] = static_cast<i32>(std::round(u));
          dk[c] = u - t[c];
        }
        const Vec3 q = b.lattice().recip_to_cart(dk);
        const double d = dot(q, q);
        if (d < best - 1e-14) {
          best = d;
          from_k[k] = j;
          sign = tr;
          shift = t;
        }
      }
    // not among the source's k-points (nor their time-reversed partners): a member of one of their stars
    if (best >= 1e-12 && use_star) {
      for (int op = 0; op < src.symmetry.nops() && operation < 0; ++op) {
        const auto rot = src.symmetry.recip(op);
        for (int j = 0; j < na && operation < 0; ++j) {
          for (int tr : {1, -1}) {
            Key wrap{};
            Vec3 dk{};
            for (int c = 0; c < 3; ++c) {
              double q = b.kfrac()[k][c];
              for (int d = 0; d < 3; ++d) q -= tr * rot[c][d] * a.kfrac()[j][d];
              wrap[c] = static_cast<int>(std::round(q));
              dk[c] = q - wrap[c];
            }
            const Vec3 residual = b.lattice().recip_to_cart(dk);
            if (dot(residual, residual) < 1e-12) {
              best = dot(residual, residual);
              operation = op;
              from_k[k] = j;
              sign = tr;
              shift = wrap;
              break;
            }
          }
        }
      }
    }
    if (operation >= 0 && phases.empty())
      phases.assign(static_cast<std::size_t>(nk) * pb, c64{1.0, 0.0});
    // every k-point must have its counterpart: wavefunctions of another k-point would only be a guess (a
    // strain or a move that changes the irreducible set starts cold)
    LDFT_REQUIRE(best < 1e-12, "adopt: the k-points of the two systems differ");
    const GSphere& s = b.sphere(k);
    for (int g = 0; g < s.n(); ++g) {
      const i32* m = &s.miller[3 * g];
      Key miller{sign * (m[0] + shift[0]), sign * (m[1] + shift[1]), sign * (m[2] + shift[2])};
      if (operation >= 0) {
        const SymOp& op = src.symmetry.op(operation);
        Key back{};
        double angle = 0.0;
        for (int c = 0; c < 3; ++c) {
          for (int d = 0; d < 3; ++d) back[c] += op.w[d][c] * miller[d];
          angle -= 6.2831853071795864769 * (m[c] + b.kfrac()[k][c]) * op.t[c];
        }
        miller = back;
        phases[static_cast<std::size_t>(k) * pb + g] = c64{std::cos(angle), std::sin(angle)};
      }
      const auto pos = where[from_k[k]].find(miller);
      if (pos != where[from_k[k]].end()) from_g[static_cast<std::size_t>(k) * pb + g] = sign * pos->second;
    }
    for (int spin = 0; spin < ns; ++spin)
      for (int band = 0; band < nb; ++band)
        weight[(static_cast<std::size_t>(spin) * nk + k) * nb + band] =
            b.kweight()[k] * src.last_scf.occupations[(static_cast<std::size_t>(spin) * na + from_k[k]) * nb + band];
  }
  src.dev->sync();
  {
    ArenaScope scope(dev->arena());
    i32* d_k = dev->arena().alloc<i32>(nk);
    i32* d_g = dev->arena().alloc<i32>(static_cast<i64>(from_g.size()));
    dev->upload(d_k, from_k.data(), from_k.size() * sizeof(i32));
    dev->upload(d_g, from_g.data(), from_g.size() * sizeof(i32));
    c64* phase = nullptr;
    if (!phases.empty()) {
      phase = dev->arena().alloc<c64>(phases.size());
      dev->upload(phase, phases.data(), phases.size() * sizeof(c64));
    }
    const c64* from = src.davidson->psi();
    c32* to = solver32->psi();
    // a real source on the half sphere carries sqrt(2) c(G) for G != 0; complex wavefunctions take c(G)
    const bool expand = src.gamma_real && !gamma_real;
    parallel_for(*dev, static_cast<i64>(ns) * nk * nb * pb, [=] __device__(i64 i) {
      const int g = static_cast<int>(i % pb), band = static_cast<int>((i / pb) % nb);
      const int k = static_cast<int>((i / pb / nb) % nk), spin = static_cast<int>(i / pb / nb / nk);
      const int code = d_g[static_cast<i64>(k) * pb + g];
      c64 val{0.0, 0.0};
      if (code) {
        const int j = (code < 0 ? -code : code) - 1;
        const c64 x = from[((static_cast<i64>(spin) * na + d_k[k]) * nb + band) * pa + j];
        const double f = expand && j != 0 ? 0.70710678118654752 : 1.0;
        val = c64{f * x.re, (code < 0 ? -f : f) * x.im};
        if (phase) {
          const c64 z = phase[static_cast<i64>(k) * pb + g];
          val = c64{val.re * z.re - val.im * z.im, val.re * z.im + val.im * z.re};
        }
      }
      to[i] = c32{static_cast<float>(val.re), static_cast<float>(val.im)};
    });
    dev->sync();
  }
  scf_driver->seed_from_waves(weight);
}

void System::ensure_full() {
  if (ham) return;
  LDFT_REQUIRE(gamma_real, "the system has no Hamiltonian");
  // (with ultrasoft data sets the overlap operator, and the bare D: the screened one is the half sphere's)
  nonlocal = std::make_unique<NonlocalProjectors>(*dev, *basis, *tables, species, *atoms, false,
                                                  ultrasoft ? params.nspin : 1);
  if (augmentation) nonlocal->set_qmat(augmentation->qmat());
  ham = std::make_unique<Hamiltonian>(*dev, *wfft, *nonlocal, params.nspin);
  density = std::make_unique<DensityBuilder>(*dev, *wfft, params.nspin);
  if (hubbard) {
    hubbard_full = std::make_unique<HubbardU>(*dev, *basis, *tables, species, *atoms, hubbard_shell_index,
                                              hubbard_u_species, params.nspin, false, hubbard->ortho() != nullptr);
    if (ultrasoft) hubbard_full->set_overlap(nonlocal.get(), *atoms);
    hubbard_full->set_symmetry(symmetry, lat);
    if (!last_scf.hubbard_ns.empty()) hubbard_full->set_potential(last_scf.hubbard_ns);
    ham->set_hubbard(&hubbard_full->projectors(), hubbard_full->ortho());
  }
}

c64* System::expand_gamma(const c64* half, int nband) {
  const i64 nh = basis_g->npw(0), nph = basis_g->npw_pad(), npf = basis->npw_pad();
  const i64 nvec = static_cast<i64>(params.nspin) * nband;
  c64* full = dev->arena().alloc_zero<c64>(nvec * npf);
  const i32* pos = d_gamma_pos;
  const i32* neg = d_gamma_neg;
  parallel_for(*dev, nvec * nh, [=] __device__(i64 i) {
    const i64 v = i / nh, g = i % nh;
    const c64 s = half[v * nph + g];
    if (g == 0) {
      full[v * npf + pos[0]] = c64{s.re, 0.0};
    } else {
      const c64 c = s * 0.70710678118654752;
      full[v * npf + pos[g]] = c;
      full[v * npf + neg[g]] = c64{c.re, -c.im};
    }
  });
  return full;
}

c64* System::contract_gamma(const c64* full, int nband) {
  const i64 nh = basis_g->npw(0), nph = basis_g->npw_pad(), npf = basis->npw_pad();
  const i64 nvec = static_cast<i64>(params.nspin) * nband;
  c64* half = dev->arena().alloc_zero<c64>(nvec * nph);
  const i32* pos = d_gamma_pos;
  parallel_for(*dev, nvec * nh, [=] __device__(i64 i) {
    const i64 v = i / nh, g = i % nh;
    const c64 c = full[v * npf + pos[g]];
    half[v * nph + g] = g == 0 ? c64{c.re, 0.0} : c * 1.4142135623730951;
  });
  return half;
}

void System::derivatives(bool want_forces, bool want_stress) {
  LDFT_REQUIRE(!channels || !want_stress, "stress is not available with the streamed eigensolver");
  LDFT_REQUIRE(!want_stress || (params.planar.charge == 0.0 && !environment),
               "stress is not available with net charge, a fixed counterplane or a planar solvent");
  on_ranks([&](System& s) { s.derivatives_rank(want_forces, want_stress); });
}

void System::derivatives_rank(bool want_forces, bool want_stress) {
  LDFT_REQUIRE(!kwindows || !want_stress, "stress is not available with k_window");
  LDFT_REQUIRE(committed() && last_scf.iterations > 0, "run the SCF before asking for forces or stress");
  if (augmentation) {
    // the potential of the output density screens D and holds the augmentation charges
    ArenaScope scope(dev->arena());
    const i64 nv = static_cast<i64>(params.nspin) * basis->nfft();
    double* veff = dev->arena().alloc<double>(nv);
    // (meta-GGAs: with the output tau, as the SCF's energy)
    potential->compute(scf_driver->rho(), veff, scf_driver->tau(), nullptr);
    std::vector<double> dmat, bec;
    augmentation->screened_d(veff, dmat);
    if (paw) {
      // PAW: D1 of the output becsum (QE's deeq after its last PAW_potential)
      std::vector<double> d1;
      paw->evaluate(scf_driver->paw_becsum(), &d1);
      paw->symmetrize(d1);
      for (std::size_t i = 0; i < dmat.size(); ++i) dmat[i] += d1[i];
    }
    scf_nonlocal().set_dmat(dmat);
    augmentation->becsum(davidson->psi(), scf_driver->d_weights(), nbands, bec);
    if (kpar()) comm->allreduce(bec);
    const std::vector<double> eps = own_channels(last_scf.eigenvalues, nbands);
    double* d_eps = dev->arena().alloc<double>(eps.size());
    dev->upload(d_eps, eps.data(), eps.size() * sizeof(double));
    UltrasoftState us{augmentation.get(), veff, &bec, d_eps};
    if (want_forces) {
      if (!forces)
        forces = std::make_unique<Forces>(*dev, *grid, *ions, *potential, scf_ham(), *atoms, *tables, dipole.get());
      forces->set_waves_only(kpar() && comm->rank() > 0);
      last_forces = forces->compute(davidson->psi(), scf_driver->d_weights(), nbands, scf_driver->rho(), scf_driver->tau(), &us);
      reduce_terms(last_forces);
    }
    if (want_stress) {
      if (!stress)
        stress = std::make_unique<Stress>(*dev, *grid, *ions, *potential, scf_ham(), *atoms, *tables, dipole.get());
      stress->set_waves_only(kpar() && comm->rank() > 0);
      last_stress =
          stress->compute(davidson->psi(), scf_driver->d_weights(), nbands, scf_driver->rho(), scf_driver->tau(), nullptr, &us);
      reduce_terms(last_stress);
    }
    dev->sync();
    // sums over the irreducible k-points (and the becsum made from them) are completed by the operations
    if (symmetry.nops() > 1) {
      if (want_forces)
        for (auto* f : {&last_forces.ewald, &last_forces.local, &last_forces.core, &last_forces.nonlocal,
                        &last_forces.hubbard, &last_forces.augmentation, &last_forces.dipole, &last_forces.total})
          symmetry.symmetrize_forces(lat, *f);
      if (want_stress)
        for (auto* m : {&last_stress.kinetic, &last_stress.hartree, &last_stress.local, &last_stress.xc,
                        &last_stress.core, &last_stress.nonlocal, &last_stress.hubbard, &last_stress.augmentation,
                        &last_stress.ewald, &last_stress.dipole, &last_stress.total})
          symmetry.symmetrize_tensor(lat, *m);
    }
    return;
  }
  // an accepted state of a budget with single-precision steps, on a device whose double precision is slow
  // (an A100's or H100's is half its single-precision rate, an RTX 4000 Ada's a 64th): the projector
  // products in single precision
  const int xl_forces = params.scf.restart_xl_forces_fp32;
  const bool slow_fp64 = dev->fp64_ratio() <= 0 || dev->fp64_ratio() > 4;
  const bool single_adjoints =
      last_scf.xl_accepted && (xl_forces >= 0 ? xl_forces == 1 : xl_fp32_mode() > 0 && slow_fp64);
  // asked for together, forces and stress share the density-sphere fields and the bands' adjoint
  ArenaScope share_scope(dev->arena());
  DerivativeShare share_storage;
  DerivativeShare* share = nullptr;
  if (want_forces && want_stress) {
    share_storage = DerivativeShare::allocate(*dev, *grid, gamma_real ? *ham_g : *ham);
    share = &share_storage;
  }
  if (gamma_real) {
    // real wavefunctions: forces and stress come directly from the half sphere (their sums over it with the
    // scaled coefficients are the full-sphere sums; a single complete k-point needs no symmetry operations)
    if (want_forces) {
      Forces f(*dev, *grid, *ions, *potential, *ham_g, *atoms, *tables, dipole.get());
      f.set_single_adjoints(single_adjoints);
      last_forces = f.compute(davidson->psi(), scf_driver->d_weights(), nbands, scf_driver->rho(), scf_driver->tau(),
                              nullptr, share);
    }
    if (want_stress) {
      Stress s(*dev, *grid, *ions, *potential, *ham_g, *atoms, *tables, dipole.get());
      last_stress = s.compute(davidson->psi(), scf_driver->d_weights(), nbands, scf_driver->rho(), scf_driver->tau(),
                              share);
    }
    dev->sync();
    return;
  }
  // sums over the irreducible k-points are completed by the crystal's operations
  if (want_forces) {
    if (!forces) forces = std::make_unique<Forces>(*dev, *grid, *ions, *potential, *ham, *atoms, *tables, dipole.get());
    forces->set_single_adjoints(single_adjoints);
    if (channels) {
      forces->set_waves_only(kpar() && comm->rank() > 0);
      last_forces = forces->common(scf_driver->rho());
      channels->visit([&](int ks, int spin, const c64* x) {
        const double* w = scf_driver->d_weights() + static_cast<i64>(ks) * nbands;
        forces->add_channel(last_forces, x, w, nbands, spin, params.band_tile);
      });
      reduce_terms(last_forces);
    } else if (kwindows) {
      // The density (including tau) is already global. Only the nonlocal force depends on the
      // window for norm-conserving sets without U. Sum before completing the irreducible mesh.
      for (int j = 0; j < kwindows->nwindows(); ++j) {
        const auto w = kwindows->load_occupied(j, last_scf.occupations);
        forces->set_waves_only(j != 0);
        auto part = forces->compute(w.psi, w.weight, nbands, scf_driver->rho(), scf_driver->tau());
        if (j == 0) {
          last_forces = std::move(part);
        } else {
          for (int a = 0; a < natoms(); ++a)
            for (int c = 0; c < 3; ++c) {
              last_forces.nonlocal[a][c] += part.nonlocal[a][c];
              last_forces.total[a][c] += part.nonlocal[a][c];
            }
        }
      }
    } else {
      forces->set_waves_only(kpar() && comm->rank() > 0);
      last_forces = forces->compute(davidson->psi(), scf_driver->d_weights(), nbands, scf_driver->rho(),
                                    scf_driver->tau(), nullptr, share);
      reduce_terms(last_forces);
    }
    if (symmetry.nops() > 1)
      for (auto* f : {&last_forces.ewald, &last_forces.local, &last_forces.core, &last_forces.nonlocal,
                      &last_forces.hubbard, &last_forces.dipole, &last_forces.total})
        symmetry.symmetrize_forces(lat, *f);
  }
  if (want_stress) {
    if (!stress) stress = std::make_unique<Stress>(*dev, *grid, *ions, *potential, *ham, *atoms, *tables, dipole.get());
    stress->set_waves_only(kpar() && comm->rank() > 0);
    last_stress = stress->compute(davidson->psi(), scf_driver->d_weights(), nbands, scf_driver->rho(),
                                  scf_driver->tau(), share);
    reduce_terms(last_stress);
    if (symmetry.nops() > 1)
      for (auto* m : {&last_stress.kinetic, &last_stress.hartree, &last_stress.local, &last_stress.xc,
                      &last_stress.core, &last_stress.nonlocal, &last_stress.hubbard, &last_stress.ewald,
                      &last_stress.dipole, &last_stress.total})
        symmetry.symmetrize_tensor(lat, *m);
  }
}

int System::xl_fp32_mode() const {
  const ScfOptions& o = params.scf;
  if (o.restart_xl == 0 || o.restart_xl_steps <= 0) return 0;
  const bool fixed = smearing_from_name(params.smearing) == Smearing::None;
  return o.restart_xl_fp32 >= 0 ? o.restart_xl_fp32 : fixed ? 1 : 0;
}

bool System::extrapolate_waves() const {
  const ScfOptions& o = params.scf;
  if (o.restart_waves >= 0) return o.restart_waves != 0;
  if (o.restart_xl == 0 || o.restart_xl_steps <= 0) return false;
  return xl_fp32_mode() != 2;
}

void System::set_positions(const std::vector<Vec3>& frac) {
  if (channels) check_streamed_options();
  on_ranks([&](System& s) { s.set_positions_rank(frac); });
}

void System::set_positions_rank(const std::vector<Vec3>& frac) {
  LDFT_REQUIRE(committed(), "system not committed");
  LDFT_REQUIRE(static_cast<int>(frac.size()) == natoms(), "set_positions: " << frac.size() << " positions for "
                                                                             << natoms() << " atoms");
  Symmetry moved = symmetry;
  LDFT_REQUIRE(moved.remap(lat, atom_species, frac),
               "set_positions: the " << symmetry.nops() << " symmetry operations in use do not all map the new "
                                        "positions onto themselves; build a new system for them");
  // Validate slab electrostatics BEFORE mutating state (strong exception safety if an atom enters the frozen
  // sawtooth jump region or exceeds the 2D truncation half-cell).
  if (coulomb_2d || dipole) {
    ArenaScope check_scope(dev->arena());
    AtomList cand(*dev, lat, atom_species, frac);
    if (coulomb_2d) coulomb_2d->validate_atoms(cand, *tables);
    if (environment) environment->validate(cand);
    if (dipole) dipole->update_ions(cand, *tables, &species);
  }
  last_scf = ScfResult();  // invalidate before the first change, even if a later update fails
  {
    ScopedTimer t(*dev, "move: density history");
    scf_driver->before_move(extrapolate_waves(), params.scf.restart_xl);
  }
  symmetry = moved;
  atom_frac = frac;
  for (int a = 0; a < natoms(); ++a) atom_cart[a] = lat.frac_to_cart(frac[a]);
  atoms->set_positions(*dev, lat, frac);
  if (environment) environment->update(*atoms);
  {
    ScopedTimer t(*dev, "move: ionic fields");
    ions->update(*atoms);
  }
  {
    ScopedTimer t(*dev, "move: projectors");
    if (nonlocal) nonlocal->update(*atoms);
    if (nonlocal_g) nonlocal_g->update(*atoms);
    if (rs_proj) rs_proj->update(*atoms);
  }
  if (paw) paw->set_symmetry(symmetry, lat);  // the operations' atom maps after the move
  if (hubbard) {
    hubbard->update(*atoms);
    hubbard->set_symmetry(symmetry, lat);
  }
  if (hubbard_full) {
    hubbard_full->update(*atoms);
    hubbard_full->set_symmetry(symmetry, lat);
  }
  {
    ScopedTimer t(*dev, "move: start density");
    scf_driver->after_move(params.scf.restart_history, extrapolate_waves());
  }
  davidson->hamiltonian_changed();
  if (solver32) solver32->hamiltonian_changed();
}

void System::scf() {
  LDFT_REQUIRE(committed(), "system not committed");
  if (channels) check_streamed_options();
  LDFT_REQUIRE(!comm || params.scf.direct_min == 0, "several GPUs: direct_min is not supported");
  on_ranks([](System& s) { s.scf_rank(); });
}

void System::scf_rank() {
  // A failed solve can leave partially updated wavefunctions. Never associate
  // those with the previous solve's converged energies or occupations.
  last_scf = ScfResult();
  params.scf.smearing = smearing_from_name(params.smearing);
  params.scf.precond_dblock = 0;
  for (const Species& sp : species) params.scf.precond_dblock |= d_or_f_block(sp.element) ? 1 : 0;
  last_scf = scf_driver->run(params.scf);
  if (hubbard_full && !last_scf.hubbard_ns.empty()) hubbard_full->set_potential(last_scf.hubbard_ns);
}

i64 System::get_i(const std::string& key) const {
  LDFT_REQUIRE(committed(), "system not committed");
  if (key == "nk") return comm ? kslice.nk_all : basis->nk();  // (several GPUs: all k-points)
  if (key == "ngpu") return ranks();
  if (key == "band_split") return band_split;
  if (key == "streamed") return channels != nullptr;
  if (key == "band_tile") return channels ? params.band_tile : 0;
  if (key == "projector_tile") return channels ? params.projector_tile : 0;
  if (key == "host_wave_bytes") return channels ? channels->host_bytes() : 0;
  if (key == "nsym") return symmetry.nops();
  if (key == "invariant_nsym") return invariant_operations().nops();
  if (key == "hubbard_nmax") return hubbard ? hubbard->nmax() : 0;
  if (key == "scf_converged") return last_scf.converged ? 1 : 0;
  if (key == "scf_restarted") return scf_driver->restarted() ? 1 : 0;
  if (key == "waves_extrapolated") return scf_driver->waves_extrapolated() ? 1 : 0;
  if (key == "xl_propagated") return last_scf.xl_propagated ? 1 : 0;
  if (key == "xl_accepted") return last_scf.xl_accepted ? 1 : 0;
  if (key == "xl_reset") return last_scf.xl_reset ? 1 : 0;
  if (key == "cached_fft_plans") return dev->cached_fft_plans();  // freed transforms' plans left on the device
  if (key == "scf_iterations") return last_scf.iterations;
  if (key == "h_applications") return last_scf.h_applications;
  if (key == "fp32_iterations") return last_scf.fp32_iterations;
  if (key == "mix_diel_local_used") return last_scf.mix_diel_local;
  if (key == "repeated_steps") return last_scf.repeated_steps;
  if (key == "mix_resets") return last_scf.mix_resets;
  if (key == "graph_replays") return last_scf.graph_replays;
  if (key == "packed_h_applications") return last_packed_h_;
  if (key == "eig_iter_used") return last_scf.eig_iter_used;
  if (key == "rs_points") return rs_proj ? rs_proj->npoints() : 0;
  if (key == "projector_columns") return nonlocal ? nonlocal->moved_columns() : 0;  // atoms' columns written
  if (key == "direct_iterations") return last_scf.direct_iterations;
  if (key == "start_guess") return last_scf.start_guess;
  if (key == "sym_orbits") return symmetrizer->norbits();
  if (key == "xc_orbits") return potential->xc().norbits();
  if (key == "rho_real_fft") return grid->real_fft() ? 1 : 0;
  if (key == "npw_pad") return basis->npw_pad();
  if (key == "solver_npw_pad") return gamma_real ? basis_g->npw_pad() : basis->npw_pad();  // the half sphere if real
  if (key == "npw_max") return basis->npw_max();
  if (key == "ng") return basis->ng();
  if (key == "fft1") return basis->fft_dims()[0];
  if (key == "fft2") return basis->fft_dims()[1];
  if (key == "fft3") return basis->fft_dims()[2];
  if (key == "natoms") return natoms();
  if (key == "nbands") return nbands;
  if (key == "nspin") return params.nspin;
  if (key == "nproj") return (nonlocal ? nonlocal : nonlocal_g)->nproj();
  if (key == "nmax") return (nonlocal ? nonlocal : nonlocal_g)->nmax();
  if (key == "real_gamma") return gamma_real ? 1 : 0;
  if (key == "fft_prune") return wfft_g && wfft_g->pruned() ? 1 : 0;
  if (key == "dual_grid") return basis_w ? 1 : 0;
  if (key == "fft1_wave") return (basis_w ? basis_w : basis)->fft_dims()[0];
  if (key == "fft_fused") {
    // the transforms of the wavefunctions the SCF solves for: real ones at Gamma, complex ones otherwise
    if (wfft_g) return wfft_g->fused<double>() ? 2 : wfft_g->fused<float>() ? 1 : 0;
    return wfft->fused_k<double>() ? 2 : wfft->fused_k<float>() ? 1 : 0;
  }
  if (key == "fft_coop") {
    // 2: lane-split in both precisions, 1: in single precision only, 0: never (of the fused transforms)
    const WaveFft& w = wfft_g ? *wfft_g : *wfft;
    const bool f64 = wfft_g ? w.fused<double>() : w.fused_k<double>(), f32 = wfft_g ? w.fused<float>() : w.fused_k<float>();
    return f64 && w.coop<double>() ? 2 : f32 && w.coop<float>() ? 1 : 0;
  }
  if (key == "ultrasoft") return ultrasoft ? 1 : 0;
  if (key == "dipole_correction") return params.dipole_correction != 0 ? 1 : 0;
  if (key == "coulomb_2d") return coulomb_2d ? 1 : 0;
  if (key == "countercharge_side") return environment ? environment->side() : 0;
  // 1: the single-precision SCF steps take the PAW one-centre terms in single precision (paw_single)
  if (key == "paw_single") return paw && paw->single_ok() ? 1 : 0;
  if (key == "fft_batch") return wfft->batch();
  if (key == "k_windows") return kwindows ? kwindows->nwindows() : 1;
  if (key == "nspecies") return static_cast<i64>(species.size());
  if (key.rfind("npw:", 0) == 0) return basis->npw(std::stoi(key.substr(4)));
  if (key.rfind("mesh:", 0) == 0) return species.at(std::stoi(key.substr(5))).mesh();
  if (key.rfind("nbeta:", 0) == 0) return species.at(std::stoi(key.substr(6))).nbeta();
  if (key.rfind("msh:", 0) == 0) return species.at(std::stoi(key.substr(4))).msh();
  if (key.rfind("kkbeta:", 0) == 0) return species.at(std::stoi(key.substr(7))).kkbeta();
  if (key.rfind("beta_l:", 0) == 0) {
    // beta_l:<species>:<beta>
    const auto p = key.find(':', 7);
    return species.at(std::stoi(key.substr(7, p - 7))).betas.at(std::stoi(key.substr(p + 1))).l;
  }
  LDFT_FAIL("unknown integer query '" << key << "'");
}

double System::get_d(const std::string& key) const {
  LDFT_REQUIRE(committed(), "system not committed");
  if (key == "move_a") return scf_driver->move_coefficients()[0];
  if (key == "move_b") return scf_driver->move_coefficients()[1];
  if (key == "paw_device_share") return paw && paw->on_device() ? paw->device_share() : 0.0;
  if (key == "volume") return lat.volume();
  if (key == "ecut_rho") return basis->ecut_rho();
  if (key == "energy") return last_scf.energy;
  if (key == "rho_err_first") return last_scf.rho_err_first;
  if (key == "mix_kerker_q0_used") return last_scf.mix_kerker_q0;
  if (key == "mix_alpha_used") return last_scf.mix_alpha;
  if (key == "mix_diel_eps_used") return last_scf.mix_diel_eps;
  if (key == "e_band") return last_scf.e_band;
  if (key == "e_one") return last_scf.e_one;
  if (key == "e_hartree") return last_scf.e_hartree;
  if (key == "e_xc") return last_scf.e_xc;
  if (key == "e_local") return last_scf.e_local;
  if (key == "e_ewald") return last_scf.e_ewald;
  if (key == "e_hubbard") return last_scf.e_hubbard;
  if (key == "e_dipole") return last_scf.e_dipole;
  if (key == "e_countercharge") return last_scf.e_countercharge;
  if (key == "e_solvation") return last_scf.e_solvation;
  if (key == "dipole_countercharge") return last_scf.dipole_countercharge;
  if (key == "tot_charge") return params.planar.charge;
  if (key == "countercharge_z") return params.planar.sheet < 0.0 ? std::nan("") : params.planar.sheet;
  if (key == "v_reference") return last_scf.v_reference;
  if (key == "electron_mu") return last_scf.fermi - last_scf.v_reference;
  if (key == "dipole") return last_scf.dipole;
  if (key == "dipole_el") return last_scf.dipole_el;
  if (key == "dipole_ion") return last_scf.dipole_ion;
  if (key == "dipole_field") return last_scf.dipole_field;
  if (key == "dipole_emaxpos_used") return dipole ? dipole->emaxpos_used() : std::numeric_limits<double>::quiet_NaN();
  if (key == "v_vac_low") return last_scf.v_vac_low;
  if (key == "v_vac_high") return last_scf.v_vac_high;
  if (key == "work_function_low") return last_scf.work_function_low;
  if (key == "work_function_high") return last_scf.work_function_high;
  if (key == "dipole_jump_charge") return last_scf.dipole_jump_charge;
  if (key == "vacuum_slope") return last_scf.vacuum_slope;
  if (key == "aug_charge") return last_scf.aug_charge;
  if (key == "e_paw") return last_scf.e_paw;
  if (key == "e_paw_hartree_ae") return last_scf.paw.hartree_ae;
  if (key == "e_paw_hartree_ps") return last_scf.paw.hartree_ps;
  if (key == "e_paw_xc_ae") return last_scf.paw.xc_ae;
  if (key == "e_paw_xc_ps") return last_scf.paw.xc_ps;
  if (key == "top_occupation") return last_scf.top_occupation;
  if (key == "hubbard_err") return last_scf.hubbard_err;
  if (key == "smearing_term") return last_scf.smearing_term;
  if (key == "fermi") return last_scf.fermi;
  if (key == "fermi_up") return last_scf.fermi_spin.size() == 2 ? last_scf.fermi_spin[0] : std::nan("");
  if (key == "fermi_down") return last_scf.fermi_spin.size() == 2 ? last_scf.fermi_spin[1] : std::nan("");
  if (key == "rho_err") return last_scf.rho_err;
  if (key == "tau_err") return last_scf.tau_err;
  if (key == "scf_de") return last_scf.de;
  if (key == "eig_residual") return last_scf.eig_residual;
  if (key == "final_residual") return last_scf.final_residual;
  if (key == "final_orthonormality") return last_scf.final_orthonormality;
  if (key == "magnetization") return last_scf.magnetization;
  if (key == "abs_magnetization") return last_scf.abs_magnetization;
  if (key == "nelec") return nelec;
  if (key == "arena_used_mb") return dev->arena().used() / 1048576.0;
  if (key == "arena_mb") return dev->arena().capacity() / 1048576.0;
  if (key == "gemm_emulation_work") return dev->gemm_emulation_work();
  if (key == "arena_high_mb") return dev->arena().high_water() / 1048576.0;
  if (key == "arena_used_mb") return dev->arena().used() / 1048576.0;  // persistent buffers (outside any call)
  if (key.rfind("zval:", 0) == 0) return species.at(std::stoi(key.substr(5))).zval;
  if (key.rfind("vloc_g0:", 0) == 0) return ff.at(std::stoi(key.substr(8))).vloc_g0;
  LDFT_FAIL("unknown real query '" << key << "'");
}

namespace {
template <class T>
void copy_host(const std::vector<T>& v, void* buf, i64 bytes, const std::string& name) {
  LDFT_REQUIRE(static_cast<i64>(v.size() * sizeof(T)) == bytes,
               "array '" << name << "' has " << v.size() * sizeof(T) << " bytes, buffer has " << bytes);
  std::memcpy(buf, v.data(), static_cast<std::size_t>(bytes));
}
}  // namespace

void System::get_array(const std::string& name, int index, void* buf, i64 bytes) const {
  LDFT_REQUIRE(committed(), "system not committed");
  auto dev_copy = [&](const void* src, i64 n) {
    LDFT_REQUIRE(n == bytes, "array '" << name << "' has " << n << " bytes, buffer has " << bytes);
    dev->download(buf, src, static_cast<std::size_t>(n));
  };
  const i64 nk = basis->nk(), np = basis->npw_pad(), ng = basis->ng();
  auto vec3s = [&](const std::vector<Vec3>& v) {
    LDFT_REQUIRE(static_cast<i64>(v.size() * 24) == bytes, "array '" << name << "' has " << v.size() * 24 << " bytes, buffer has " << bytes);
    std::memcpy(buf, v.data(), static_cast<std::size_t>(bytes));
  };
  auto mat3 = [&](const Mat3& m) {
    LDFT_REQUIRE(bytes == 72, "array '" << name << "' has 72 bytes, buffer has " << bytes);
    std::memcpy(buf, m.m, 72);
  };
  if (name == "gpu_backend") {
    const std::string backend = comm ? comm->backend() : "single";
    LDFT_REQUIRE(bytes > static_cast<i64>(backend.size()), "gpu_backend: buffer too small");
    std::memcpy(buf, backend.c_str(), backend.size() + 1);
    return;
  }
  if (name == "gpu_ranks") {
    std::vector<i64> layout;
    layout.reserve(3 * ranks());
    for (int r = 0; r < ranks(); ++r) {
      const System& s = r ? *peers[r - 1] : *this;
      const i64 first = band_split ? static_cast<i64>(nbands) * r / ranks() : s.kslice.k_first;
      const i64 count = band_split ? static_cast<i64>(nbands) * (r + 1) / ranks() - first : s.basis->nk();
      layout.insert(layout.end(), {s.dev->id(), first, count});
    }
    return copy_host(layout, buf, bytes, name);
  }
  if (name == "kpoints") return vec3s(comm ? kfrac_all : kfrac);  // (several GPUs: all k-points)
  if (name == "kweights") return copy_host(comm ? kweight_all : kweight, buf, bytes, name);
  if (name == "sym_rot" || name == "sym_trans") {
    std::vector<i32> rot;
    std::vector<double> tr;
    for (int s = 0; s < symmetry.nops(); ++s)
      for (int i = 0; i < 3; ++i) {
        tr.push_back(symmetry.op(s).t[i]);
        for (int j = 0; j < 3; ++j) rot.push_back(symmetry.op(s).w[i][j]);
      }
    if (name == "sym_rot") return copy_host(rot, buf, bytes, name);
    return copy_host(tr, buf, bytes, name);
  }
  if (name == "invariant_rot" || name == "invariant_trans" || name == "invariant_map") {
    // [n][3][3] integers, [n][3] reals, [n][natoms] integers (the atom an operation sends each atom to)
    const Symmetry s = invariant_operations();
    std::vector<i32> rot, map;
    std::vector<double> tr;
    for (int o = 0; o < s.nops(); ++o) {
      for (int i = 0; i < 3; ++i) {
        tr.push_back(s.op(o).t[i]);
        for (int j = 0; j < 3; ++j) rot.push_back(s.op(o).w[i][j]);
      }
      for (int a = 0; a < natoms(); ++a) map.push_back(s.image(o, a));
    }
    if (name == "invariant_rot") return copy_host(rot, buf, bytes, name);
    if (name == "invariant_map") return copy_host(map, buf, bytes, name);
    return copy_host(tr, buf, bytes, name);
  }
  if (name == "forces") return vec3s(last_forces.total);
  if (name == "forces_ewald") return vec3s(last_forces.ewald);
  if (name == "forces_local") return vec3s(last_forces.local);
  if (name == "forces_core") return vec3s(last_forces.core);
  if (name == "forces_nonlocal") return vec3s(last_forces.nonlocal);
  if (name == "forces_hubbard") return vec3s(last_forces.hubbard);
  if (name == "forces_augmentation") return vec3s(last_forces.augmentation);
  if (name == "forces_dipole") return vec3s(last_forces.dipole);
  if (name == "stress_hubbard") return mat3(last_stress.hubbard);
  if (name == "stress_augmentation") return mat3(last_stress.augmentation);
  if (name == "stress_dipole") return mat3(last_stress.dipole);
  if (name == "v_elstat_planar") {
    if (!last_scf.v_elstat_planar.empty()) return copy_host(last_scf.v_elstat_planar, buf, bytes, name);
    LDFT_REQUIRE(last_scf.iterations > 0, "run the SCF before asking for v_elstat_planar");
    ArenaScope scope(dev->arena());
    double* v_elstat = dev->arena().alloc<double>(basis->nfft());
    potential->electrostatic_potential(scf_driver->rho(), v_elstat);
    std::vector<double> planar;
    DipoleCorrection::planar_average_z(*dev, *grid, v_elstat, 1, false, planar);
    return copy_host(planar, buf, bytes, name);
  }
  if (name == "rho_planar") {
    if (!last_scf.rho_planar.empty()) return copy_host(last_scf.rho_planar, buf, bytes, name);
    LDFT_REQUIRE(last_scf.iterations > 0, "run the SCF before asking for rho_planar");
    std::vector<double> planar;
    DipoleCorrection::planar_average_z(*dev, *grid, scf_driver->rho(), params.nspin, true, planar);
    return copy_host(planar, buf, bytes, name);
  }
  if (name == "hirshfeld") {
    LDFT_REQUIRE(last_scf.converged, "Hirshfeld populations require a converged SCF");
    std::vector<double> rho(params.nspin * basis->nfft());
    dev->download(rho.data(), scf_driver->rho(), rho.size() * sizeof(double));
    return copy_host(hirshfeld(lat, basis->fft_dims(), atom_species, atom_frac, species, params.nspin, rho.data()),
                     buf, bytes, name);
  }
  if (name == "hubbard_ns") return copy_host(last_scf.hubbard_ns, buf, bytes, name);
  if (name == "stress") return mat3(last_stress.total);
  if (name.rfind("nmr_", 0) == 0) {
    const NmrResult& n = last_nmr;
    auto arr9 = [&](const double* v) { return copy_host(std::vector<double>(v, v + 9), buf, bytes, name); };
    if (name == "nmr_total") return copy_host(n.total, buf, bytes, name);
    if (name == "nmr_bare") return copy_host(n.bare, buf, bytes, name);
    if (name == "nmr_para") return copy_host(n.para, buf, bytes, name);
    if (name == "nmr_dia") return copy_host(n.dia, buf, bytes, name);
    if (name == "nmr_para_oo") return copy_host(n.para_oo, buf, bytes, name);
    if (name == "nmr_para_lq") return copy_host(n.para_lq, buf, bytes, name);
    if (name == "nmr_core") return copy_host(n.core, buf, bytes, name);
    if (name == "nmr_fsum") return arr9(n.fsum);
    if (name == "nmr_chi_pgv") return arr9(n.chi_pgv);
    if (name == "nmr_chi_vgv") return arr9(n.chi_vgv);
    if (name == "nmr_shape") return arr9(n.shape);
    if (name == "nmr_work" || name == "nmr_eig_work") {
      std::vector<i64> work;
      work.reserve(2 * ranks());
      for (int r = 0; r < ranks(); ++r) {
        const NmrResult& part = r ? peers[r - 1]->last_nmr : n;
        if (name == "nmr_work") work.insert(work.end(), {part.zero_rhs, part.shifted_k});
        else work.insert(work.end(), {part.eig_rhs, part.eig_newton});
      }
      return copy_host(work, buf, bytes, name);
    }
    if (name == "nmr_stats")
      return copy_host(std::vector<double>{double(n.cg_iterations), n.cg_residual, n.eig_residual, n.t_eig, n.t_cg,
                                           n.t_current, n.t_other, double(n.eig_iterations), double(n.warm_start), double(n.k_chunk), double(n.time_reversal), double(n.cg_rounds)},
                       buf, bytes, name);
  }
  if (name == "stress_kinetic") return mat3(last_stress.kinetic);
  if (name == "stress_hartree") return mat3(last_stress.hartree);
  if (name == "stress_local") return mat3(last_stress.local);
  if (name == "stress_xc") return mat3(last_stress.xc);
  if (name == "stress_core") return mat3(last_stress.core);
  if (name == "stress_nonlocal") return mat3(last_stress.nonlocal);
  if (name == "stress_ewald") return mat3(last_stress.ewald);
  if (name == "rho_miller") return copy_host(basis->rho_sphere().miller, buf, bytes, name);
  if (name == "eigenvalues") return copy_host(last_scf.eigenvalues, buf, bytes, name);
  if (name == "occupations") return copy_host(last_scf.occupations, buf, bytes, name);
  if (name == "energy_history") return copy_host(last_scf.energy_history, buf, bytes, name);
  if (name == "psi") {  // the SCF's wavefunctions [nks][nband][npw_pad] (complex; the measurements' copy)
    LDFT_REQUIRE(!gamma_real && resident_waves(),
                 "array 'psi': complex wavefunctions (real_gamma = 0), no windows or streaming");
    return dev_copy(davidson->psi(), static_cast<i64>(params.nspin) * nk * nbands * np * static_cast<i64>(sizeof(c64)));
  }
  if (name == "rho") return dev_copy(scf_driver->rho(), params.nspin * basis->nfft() * sizeof(double));
  if (name == "veff") return dev_copy(scf_driver->veff(), params.nspin * basis->nfft() * sizeof(double));
  if (name == "tau" || name == "vtau") {
    // meta-GGA only: the kinetic energy density of the output state, and the v_tau of the last input potential
    const double* field = name == "tau" ? scf_driver->tau() : (gamma_real ? ham_g : ham)->vtau();
    LDFT_REQUIRE(field != nullptr, "'" << name << "' exists for meta-GGA functionals after an SCF run");
    return dev_copy(field, params.nspin * basis->nfft() * sizeof(double));
  }
  if (name == "rho_q2") return copy_host(basis->rho_sphere().q2, buf, bytes, name);
  if (name == "sphere_miller") return copy_host(basis->sphere(index).miller, buf, bytes, name);
  if (name == "sphere_q2") return copy_host(basis->sphere(index).q2, buf, bytes, name);
  if (name == "d_fft_index") return dev_copy(basis->d_fft_index(), nk * np * sizeof(i32));
  if (name == "d_kin") return dev_copy(basis->d_kin(), nk * np * sizeof(double));
  if (name == "d_kpg") return dev_copy(basis->d_kpg(), nk * np * 3 * sizeof(double));
  if (name == "d_rho_index") return dev_copy(basis->d_rho_index(), ng * sizeof(i32));
  if (name == "d_rho_g") return dev_copy(basis->d_rho_g(), ng * 3 * sizeof(double));
  LDFT_REQUIRE(nonlocal || (name != "nl_table" && name != "nl_dmat"),
               "the full-sphere projectors are not built with real wavefunctions: use real_gamma=0 to read them");
  if (name == "nl_table") {
    LDFT_REQUIRE(!channels && !kwindows, "array 'nl_table' requires resident projectors");
    return dev_copy(nonlocal->d_table(), nk * nonlocal->nproj() * np * sizeof(c64));
  }
  if (name == "nl_dmat")
    return dev_copy(nonlocal->d_dmat(), static_cast<i64>(natoms()) * nonlocal->nmax() * nonlocal->nmax() * sizeof(double));
  if (name == "vloc_g") return dev_copy(ions->vloc_g(), ng * sizeof(c64));
  if (name == "rho_core_g") return dev_copy(ions->rho_core_g(), ng * sizeof(c64));
  if (name == "rho_atom_g") return dev_copy(ions->rho_atom_g(), ng * sizeof(c64));
  if (name == "rho_core_r") return dev_copy(ions->rho_core_r(), basis->nfft() * sizeof(double));
  const Species& sp = species.at(index < static_cast<int>(species.size()) ? index : 0);
  if (name == "sp_r") return copy_host(sp.r, buf, bytes, name);
  if (name == "sp_rab") return copy_host(sp.rab, buf, bytes, name);
  if (name == "sp_vloc") return copy_host(sp.vloc, buf, bytes, name);
  if (name == "sp_rho_atom") return copy_host(sp.rho_atom, buf, bytes, name);
  if (name == "sp_rho_core") return copy_host(sp.rho_core, buf, bytes, name);
  if (name == "sp_dij") return copy_host(sp.dij, buf, bytes, name);
  if (name.rfind("sp_rbeta:", 0) == 0) return copy_host(sp.betas.at(std::stoi(name.substr(9))).rbeta, buf, bytes, name);
  LDFT_FAIL("unknown array '" << name << "'");
}

}  // namespace ldft
