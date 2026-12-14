// Layer 3 (operators): AO-level fixed-Becke-grid Least-Squares Tensor Hypercontraction (LS-THC) operator.
//
// References:
//   - Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 137, 224106 (2012) (LS-THC formulation).
//   - Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 138, 194107 (2013) (discrete Becke-grid LS-THC).
//   - Song & Martinez, J. Chem. Phys. 147, 161723 (2017) (smooth analytic LS-THC nuclear gradients).
//
// Given a fixed atom-centered Becke-weighted THC grid {(r_g, w_g)}_{g=0}^{nmu-1} and density-fitted
// 3-center integrals B_{P, alpha beta} from GtoDf:
//   X_{alpha, g}   = w_g^{1/4} chi_alpha(r_g)                              (nao x nmu, col-major),
//   S_thc(g, h)    = ((X^T X)_{gh})^2,                                     (nmu x nmu, symmetric PSD),
//   S^-1           = (S_thc + lambda I)^{-1}                               (smooth C^inf Tikhonov inverse),
//   E_{P, g}       = sum_{alpha, beta} B_{P, alpha beta} X_{alpha, g} X_{beta, g},
//   Theta          = E S^-1                                                (naux x nmu, col-major),
//   Z              = Theta^T Theta = S^-1 E^T E S^-1                       (nmu x nmu, symmetric PSD).
// All persistent device buffers are O(N^2) (allocated via gpuMalloc and freed in ~GtoThc()); arena memory
// is used strictly as scoped build/call scratch.
#pragma once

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

struct ThcOptions {
  double tikhonov = 1.0e-10;    // smooth C^inf Tikhonov regularization for (S_thc + lambda I)^-1
  double sr_omega = 0.0;        // > 0: build O(N)-sparse Z_sr for erfc(sr_omega * r)/r
  double sr_pair_thr = 1.0e-10; // drop |Z_sr(g,h)| below threshold
  double sr_rcut_mult = 4.6;    // spatial cutoff R_sr = sr_rcut_mult / sr_omega (~10.95 bohr at 0.42; erfc < 1e-10)
  bool build_mag = false;       // build AO-level magnetic collocation X_mag[3 x nao x nmu] for GIAO Theorem 3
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
  int nao() const { return nao_; }
  int nmu() const { return nmu_; }
  int naux_lr() const { return naux_lr_; }
  int naux_full() const { return naux_full_; }
  double tikhonov() const { return opt_.tikhonov; }
  bool has_sr() const { return sr_npairs_ > 0; }
  bool has_mag() const { return d_x_mag_ != nullptr; }

  // Column-major device arrays (O(N^2) storage!):
  const double* d_x_ao() const { return d_x_ao_; }          // nao x nmu (w_g^{1/4} chi_alpha(r_g))
  const float*  d_x_ao_f32() const { return d_x_ao_f32_; }  // nao x nmu (FP32)
  const double* d_sinv() const { return d_sinv_; }          // nmu x nmu symmetric (S_thc + lambda I)^-1
  const double* d_theta_lr() const { return d_theta_lr_; }  // naux_lr x nmu (Theta_lr = E_lr S^-1, Z_lr = Theta^T Theta)
  const float*  d_theta_lr_f32() const { return d_theta_lr_f32_; }
  const double* d_z_lr() const { return d_z_lr_; }          // nmu x nmu symmetric PSD Z_lr = Theta_lr^T Theta_lr
  const float*  d_z_lr_f32() const { return d_z_lr_f32_; }
  const double* d_theta_full() const { return d_theta_full_; } // optional naux_full x nmu (nullptr if !df_full)
  const float*  d_theta_full_f32() const { return d_theta_full_f32_; }
  const double* d_z_full() const { return d_z_full_; }      // optional nmu x nmu (nullptr if !df_full)
  const float*  d_z_full_f32() const { return d_z_full_f32_; }

  // O(N)-sparse short-range core Z_sr = Z_full - Z_lr (zero for |r_g - r_h| > R_sr):
  // stores all ordered pairs (g, h) sorted lexicographically by (g, h) with exact val(g, h) == val(h, g).
  const SrThcPair* d_sr_pairs() const { return d_sr_pairs_; }
  int sr_npairs() const { return sr_npairs_; }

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

 private:
  struct SpatialChunk {
    int p0 = 0;
    int n = 0;
    int a0 = 0;
    int na = 0;
    bool dense = false;
  };

  void release_all() noexcept;

  Device& dev_;
  const GtoDf& df_lr_;
  ThcOptions opt_;
  int nao_ = 0;
  int nmu_ = 0;
  int naux_lr_ = 0;
  int naux_full_ = 0;

  double* d_x_ao_ = nullptr;
  float*  d_x_ao_f32_ = nullptr;
  double* d_sinv_ = nullptr;
  double* d_theta_lr_ = nullptr;
  float*  d_theta_lr_f32_ = nullptr;
  double* d_z_lr_ = nullptr;
  float*  d_z_lr_f32_ = nullptr;
  double* d_theta_full_ = nullptr;
  float*  d_theta_full_f32_ = nullptr;
  double* d_z_full_ = nullptr;
  float*  d_z_full_f32_ = nullptr;

  SrThcPair* d_sr_pairs_ = nullptr;
  int sr_npairs_ = 0;

  double* d_x_mag_ = nullptr;

  std::vector<SpatialChunk> chunks_;
  int* d_chunk_pts_ = nullptr;
  int* d_chunk_act_ = nullptr;
  int max_chunk_n_ = 0;
  int max_chunk_na_ = 0;
  int max_sparse_na_ = 0;
  bool any_sparse_chunk_ = false;
};

}  // namespace ldft::gto
