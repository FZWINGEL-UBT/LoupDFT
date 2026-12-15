// Layer 3 (operators): AO-level fixed-Becke-grid Least-Squares Tensor Hypercontraction (LS-THC) operator.
//
// References:
//   - Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 137, 224106 (2012) (LS-THC formulation).
//   - Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 138, 194107 (2013) (discrete Becke-grid LS-THC).
//   - Song & Martinez, J. Chem. Phys. 147, 161723 (2017) (smooth analytic LS-THC nuclear gradients).
//   - Matthews, J. Chem. Theory Comput. 16, 1382 (2020) (pivoted-Cholesky grid pruning in LS-THC).
//   - Lee, Lin & Head-Gordon, J. Chem. Theory Comput. 16, 243 (2020) (O(N^4) ISDF/THC exchange correlation).
//
// Given a fixed atom-centered Becke-weighted THC grid {(r_g, w_g)}_{g=0}^{nmu-1} and density-fitted
// 3-center integrals B_{P, alpha beta} from GtoDf:
//   X_{alpha, g}   = w_g^{1/4} chi_alpha(r_g)                              (nao x nmu, col-major),
//   S_thc(g, h)    = ((X^T X)_{gh})^2,                                     (nmu x nmu, symmetric PSD),
//   S^-1           = (S_thc + lambda I)^{-1}                               (smooth C^inf Tikhonov inverse),
//   E_{P, g}       = sum_{alpha, beta} B_{P, alpha beta} X_{alpha, g} X_{beta, g},
//   Theta          = E S^-1                                                (naux x nmu, col-major),
//   Z              = Theta^T Theta = S^-1 E^T E S^-1                       (nmu x nmu, symmetric PSD).
// For ground-state correlation energy paths (when LOUPDFT_THC_PRUNE != 0 and !build_mag), GtoThc also
// provides a compact GPU energy-weighted OV-LS-THC operator selected via blocked integral-driven
// Schur-complement column subset selection (B-OMP) on the orthonormal MO pair space (o, v), eliminating
// core-core/virtual-virtual AO-pair pollution and cutting N_mu by 2x-3x while achieving < 0.05 kcal/mol.
// All persistent device buffers are O(N^2) (allocated via gpuMalloc and freed in ~GtoThc()); arena memory
// is used strictly as scoped build/call scratch.
#pragma once

#include <cstdint>
#include <vector>

#include "core/device.hpp"
#include "core/types.hpp"
#include "operators/gto_df.hpp"

namespace ldft::gto {

struct SrThcPair {
  int g;       // 0 <= g < nmu
  int h;       // 0 <= h < nmu
  double val;  // Z_sr(g, h)
};

// Compact O(N^2)-VRAM energy-weighted OV-LS-THC operator selected by GPU blocked B-OMP.
// Owned and freed deterministically by GtoThc.
struct OvThcData {
  int nmu = 0;            // compressed grid size (<= raw nmu)
  int naux_lr = 0;
  int naux_full = 0;
  int nspin = 0;
  int nocc[2] = {0, 0};
  int nvirt[2] = {0, 0};
  bool has_full = false;
  double* d_xo[2] = {nullptr, nullptr};      // nocc[s] x nmu (equilibrated)
  float*  d_xo_f32[2] = {nullptr, nullptr};
  double* d_xv[2] = {nullptr, nullptr};      // nvirt[s] x nmu (equilibrated)
  float*  d_xv_f32[2] = {nullptr, nullptr};
  double* d_theta_lr = nullptr;              // naux_lr x nmu (if !has_full)
  float*  d_theta_lr_f32 = nullptr;
  double* d_z_lr = nullptr;                  // nmu x nmu symmetric PSD (if !has_full)
  float*  d_z_lr_f32 = nullptr;
  double* d_theta_full = nullptr;            // naux_full x nmu (if has_full)
  float*  d_theta_full_f32 = nullptr;
  double* d_z_full = nullptr;                // nmu x nmu symmetric PSD (if has_full)
  float*  d_z_full_f32 = nullptr;
};

struct ThcOptions {
  double tikhonov = 1.0e-10;    // smooth C^inf Tikhonov regularization for (S_thc + lambda I)^-1
  double sr_omega = 0.0;        // > 0: build O(N)-sparse Z_sr for erfc(sr_omega * r)/r
  double sr_pair_thr = 1.0e-10; // drop |Z_sr(g,h)| below threshold
  double sr_rcut_mult = 4.6;    // spatial cutoff R_sr = sr_rcut_mult / sr_omega (~10.95 bohr at 0.42; erfc < 1e-10)
  bool build_mag = false;       // build AO-level magnetic collocation X_mag[3 x nao x nmu] for GIAO Theorem 3
  bool theta_only = false;      // v7 energy-only mode: build Theta_lr via factored S solve, skip S^-1 and Z_lr (saves 20m^2)
};

class GtoThc {
 public:
  // Fixed atom-centered Becke-weighted THC grid: points[nmu * 4] = [x, y, z, w] (Bohr),
  // ao_centers[nao * 3] = [Rx, Ry, Rz] (Bohr, needed if build_mag=true; optional nullptr otherwise).
  // Builds X_{alpha,g} = w_g^{1/4} chi_alpha(r_g), smooth regularized S^{-1} = (S_thc + lambda I)^{-1},
  // and symmetric core Z = S^{-1} E^T E S^{-1} = Theta^T Theta from `df_lr` in O(N^3) without storing B_{P,ia}.
  // If `df_full != nullptr`, also builds Theta_full and Z_full; if additionally `opt.sr_omega > 0`, builds
  // O(N)-sparse Z_sr = Z_full - Z_lr stored in `d_sr_pairs_` (all ordered pairs (g, h), sorted by (g, h)).
  GtoThc(Device& dev, const GtoDf& df_lr, const std::vector<double>& points,
         const double* ao_centers = nullptr, const GtoDf* df_full = nullptr,
         ThcOptions opt = {});
  ~GtoThc();
  GtoThc(const GtoThc&) = delete;
  GtoThc& operator=(const GtoThc&) = delete;

  Device& dev() const { return dev_; }
  const GtoDf& df_lr() const { return df_lr_; }
  const GtoDf* df_full() const { return df_full_; }
  int nao() const { return nao_; }
  int nmu() const { return nmu_; }
  int naux_lr() const { return naux_lr_; }
  int naux_full() const { return naux_full_; }
  double tikhonov() const { return opt_.tikhonov; }
  bool has_sr() const { return sr_npairs_ > 0; }
  bool has_mag() const { return d_x_mag_ != nullptr; }
  bool has_full_df() const { return df_full_ != nullptr; }
  bool prune_enabled() const { return prune_enabled_; }
  bool theta_only() const { return opt_.theta_only; }
  // 0=not yet built, 1=factored Cholesky+TRSM (theta_only), 2=factored Cholesky U (TRSM), 3=syevd eigensolver fallback.
  int ao_solver_mode() const { return ao_solver_mode_; }
  double ao_solve_residual() const { return ao_solve_residual_; }
  const std::vector<double>& points() const { return points_; }

  // Column-major device arrays (O(N^2) storage!). AO-level S^-1/Theta/Z are built lazily if
  // deferred under LOUPDFT_THC_PRUNE=1 (ground-state energy mode) and eagerly when build_mag=true,
  // sr_omega > 0, or LOUPDFT_THC_PRUNE=0.
  const double* d_x_ao() const { return d_x_ao_; }          // nao x nmu (w_g^{1/4} chi_alpha(r_g))
  const float*  d_x_ao_f32() const { return d_x_ao_f32_; }  // nao x nmu (FP32)
  const double* d_sinv() const;
  const double* d_theta_lr() const { ensure_ao_built(); return d_theta_lr_; }
  const float*  d_theta_lr_f32() const { ensure_ao_built(); return d_theta_lr_f32_; }
  const double* d_z_lr() const {
    LDFT_REQUIRE(!opt_.theta_only, "GtoThc::d_z_lr() unavailable in theta_only mode");
    ensure_ao_built();
    return d_z_lr_;
  }
  const float*  d_z_lr_f32() const {
    LDFT_REQUIRE(!opt_.theta_only, "GtoThc::d_z_lr_f32() unavailable in theta_only mode");
    ensure_ao_built();
    return d_z_lr_f32_;
  }
  const double* d_theta_full() const { ensure_ao_built(); return d_theta_full_; }
  const float*  d_theta_full_f32() const { ensure_ao_built(); return d_theta_full_f32_; }
  const double* d_z_full() const { ensure_ao_built(); return d_z_full_; }
  const float*  d_z_full_f32() const { ensure_ao_built(); return d_z_full_f32_; }

  // O(N)-sparse short-range core Z_sr = Z_full - Z_lr (zero for |r_g - r_h| > R_sr):
  // stores all ordered pairs (g, h) sorted lexicographically by (g, h) with exact val(g, h) == val(h, g).
  const SrThcPair* d_sr_pairs() const { ensure_ao_built(); return d_sr_pairs_; }
  int sr_npairs() const { return sr_npairs_; }

  // Build (or return cached) GPU energy-weighted OV-BOMP-THC operator for ground-state correlation.
  // - want_full == false: compact LR grid (G_lr) holding Theta_lr & Z_lr for LR-dRPA + AC-SOSEX/AXK & LR-SS-MP2.
  // - want_full == true:  compact Full grid (G_full) holding Theta_full & Z_full for decoupled full-Coulomb MP2.
  // - use_f32 == true:    uses 24-bit FP32 SIMT GEMMs for E_ew assembly (~8x faster on gaming/workstation GPUs)
  //                       while keeping S_ew, S_eq^-1, Theta, and Z in exact FP64.
  const OvThcData& build_or_get_ov_thc(int nspin, const double* const* h_co, const int* nocc,
                                       const double* const* h_cv, const int* nvirt,
                                       const double* const* h_eo, const double* const* h_ev,
                                       bool want_full, bool use_f32 = false) const;

  // AO-level magnetic collocation for GIAO Theorem 3: 3 x (nao x nmu) col-major,
  // X_mag[dir, alpha, g] = 0.5 * (R_alpha x r_g)_dir * X_{alpha, g}
  const double* d_x_mag() const { return d_x_mag_; }

  // MO collocation: d_x_mo (ncol x nmu, col-major) = C^T @ X_ao (C: nao x ncol col-major on device).
  void eval_mo(const double* d_c, int ncol, double* d_x_mo) const;
  void eval_mo_f32(const double* d_c, int ncol, float* d_x_mo_f32) const;

  // Magnetic MO collocation (Theorem 3): d_x_mag_mo (3 x ncol x nmu) = C^T @ X_mag[dir].
  void eval_mo_mag(const double* d_c, int ncol, double* d_x_mag_mo) const;

  // Smooth C^inf gradient pullback of dE/dZ_lr (nmu x nmu symmetric on device) into:
  //   (1) d_e_bar [naux_lr x nmu] = 2 * Theta_lr * dZ_lr * S^-1 so caller contracts with GtoDf::grad_corr
  //   (2) d_x_bar [nao x nmu col-major]: total dE/dX_ao including dS_thc/dX_ao and dE/dX_ao contributions.
  // Both output arrays are overwritten; either pointer may be nullptr if that pullback is not needed.
  void grad_pullback_lr(const double* d_dz_lr, double* d_e_bar, double* d_x_bar) const;

  // General smooth C^inf gradient pullback of dE/dTheta_lr (naux_lr x nmu col-major on device) into:
  //   (1) d_e_bar [naux_lr x nmu] = dE/dTheta_lr * S^-1 = dE/dE_mat
  //   (2) d_x_bar [nao x nmu col-major]: total dE/dX_ao including dS_thc/dX_ao and dE_mat/dX_ao
  // (Song & Martinez, J. Chem. Phys. 147, 161723 (2017)). Either output pointer may be nullptr.
  void grad_pullback_theta(const double* d_dtheta_lr, double* d_e_bar, double* d_x_bar) const;

 private:
  struct SpatialChunk {
    int p0 = 0;
    int n = 0;
    int a0 = 0;
    int na = 0;
    bool dense = false;
  };

  void apply_sinv_right(const double* d_a, int m, double* d_out) const;
  void grad_pullback_x_from_ebar(const double* d_e_bar, double* d_x_bar) const;
  void ensure_ao_built() const;
  void release_ov_slot(OvThcData& slot) const noexcept;
  void release_all() noexcept;

  Device& dev_;
  const GtoDf& df_lr_;
  const GtoDf* df_full_ = nullptr;
  ThcOptions opt_;
  std::vector<double> points_;
  int nao_ = 0;
  int nmu_ = 0;
  int naux_lr_ = 0;
  int naux_full_ = 0;
  bool prune_enabled_ = true;
  mutable bool ao_built_ = false;
  mutable int ao_solver_mode_ = 0;
  mutable double ao_solve_residual_ = 0.0;

  double* d_x_ao_ = nullptr;
  float*  d_x_ao_f32_ = nullptr;
  mutable double* d_chol_u_ = nullptr;
  mutable double* d_sinv_ = nullptr;
  mutable double* d_theta_lr_ = nullptr;
  mutable float*  d_theta_lr_f32_ = nullptr;
  mutable double* d_z_lr_ = nullptr;
  mutable float*  d_z_lr_f32_ = nullptr;
  mutable double* d_theta_full_ = nullptr;
  mutable float*  d_theta_full_f32_ = nullptr;
  mutable double* d_z_full_ = nullptr;
  mutable float*  d_z_full_f32_ = nullptr;

  mutable SrThcPair* d_sr_pairs_ = nullptr;
  mutable int sr_npairs_ = 0;

  double* d_x_mag_ = nullptr;

  mutable std::vector<SpatialChunk> chunks_;
  mutable int* d_chunk_pts_ = nullptr;
  mutable int* d_chunk_act_ = nullptr;
  mutable int max_chunk_n_ = 0;
  mutable int max_chunk_na_ = 0;
  mutable int max_sparse_na_ = 0;
  mutable bool any_sparse_chunk_ = false;

  mutable std::uint64_t ov_key_lr_ = 0;
  mutable OvThcData ov_lr_{};
  mutable std::uint64_t ov_key_full_ = 0;
  mutable OvThcData ov_full_{};
};

}  // namespace ldft::gto
