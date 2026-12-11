// Layer 2 (crystal): the plane-wave basis of a calculation in the unified padded layout.
//
// Every k-point's sphere (|k+G|^2 / 2 <= ecut) is padded to the same length npw_pad (a multiple of 32),
// so wavefunctions are one strided tensor [nk * nspin][nband][npw_pad]. Padded slots carry FFT index -1,
// zero k+G and the kinetic sentinel kPadKinetic; their coefficients are zero by construction.
// The density sphere (|G|^2 / 2 <= ecut_rho, by default 4 ecut: every product of two wavefunctions) carries
// rho(G), the Hartree and local potentials. A larger ecut_rho gives a finer grid for the density (ultrasoft
// augmentation charges need 8 to 12 times the wavefunction cutoff).
//
// gamma_half: one k-point, k = 0, whose wavefunctions are real functions. Their coefficients obey
// c(-G) = conj(c(G)), so the sphere keeps G = 0 (first) and one of every pair +-G (npw is that half count),
// and a wavefunction is stored as s(0) = c(0) (real: the imaginary part is zero) and
// s(G) = sqrt(2) c(G). With the scaling the inner product of two functions is the real part of
// sum conj(s) s', i.e. the real dot product of the 2 npw real numbers: all block algebra can be real
// (wave_gemm). d_fft_index_conj() is the box position of -G.
#pragma once
#include <array>
#include <vector>

#include "core/device.hpp"
#include "crystal/gsphere.hpp"
#include "crystal/lattice.hpp"

namespace ldft {

inline constexpr double kPadKinetic = 1.0e30;

class PwBasis {
 public:
  // fft_dims: all zero to choose the smallest grid that holds the density sphere.
  // basis_lat: if given, the plane-wave sets (Miller indices) and the grid are those of this lattice at
  // the cutoff, and only the wave vectors are taken from lat: a constant basis under strain.
  // The constructor works on the host only; upload() places the device arrays in a device's arena.
  PwBasis(const Lattice& lat, double ecut, const std::vector<Vec3>& kfrac, const std::vector<double>& kweight,
          std::array<int, 3> fft_dims, const Lattice* basis_lat = nullptr, bool gamma_half = false,
          double ecut_rho = 0.0, double weight_sum = 1.0);
  // (weight_sum: what the weights add up to; below 1 for one GPU's slice of the k-points, PLAN.md section 15)
  // The gamma_half basis of a full basis at k = 0 (same cell, cutoffs, box): its density sphere is copied and its
  // plane waves are selected from full's sphere, instead of enumerating and sorting both again (the density
  // sphere is eight times the wavefunction sphere; the same spheres, in the same order, as the constructor
  // with gamma_half = true). positions_in(full, ...) is then a lookup.
  struct HalfOf {};
  PwBasis(const PwBasis& full, HalfOf);
  // A view of n consecutive k-points of `all`, from k0 on (k-point windows, solvers/kwindows.hpp): its own
  // host data for those k-points, the device arrays of `all` (which must be uploaded and outlive the view)
  // at their offsets, the same padded length and density sphere. move_window re-points it.
  struct Window {
    int k0;
    int n;
  };
  PwBasis(const PwBasis& all, Window w);
  // n consecutive k-points of `base` from k0 on, moved to the wave vectors kfrac: the same plane waves
  // (Miller sets, order, padded length and box), only k + G and the kinetic energies new. Response at
  // k + q (derived/nmr.cu): quantities then vary smoothly with q, no plane wave enters or leaves the
  // sphere. Equal weights 1 / n.
  struct Shifted {
    int k0;
    std::vector<Vec3> kfrac;
  };
  PwBasis(const PwBasis& base, const Shifted& s);
  void move_window(const PwBasis& all, int k0);
  // The largest |m_x| over the spheres (of all the k-points behind a window): what the pruned transforms keep.
  int miller_x_max() const;
  double ecut_rho() const { return ecut_rho_; }
  bool gamma_half() const { return gamma_half_; }
  // Dimension of the space the wavefunctions of k-point ik live in, as the solvers count it (complex
  // dimensions, or real ones for gamma_half).
  int ndim(int ik) const { return gamma_half_ ? 2 * spheres_[ik].n() - 1 : spheres_[ik].n(); }
  // For a gamma_half basis: the positions of its plane waves G, and of -G, in the sphere of a full basis
  // of the same cell and cutoff at k = 0 (to expand half-sphere coefficients).
  std::vector<i32> positions_in(const PwBasis& full, bool negated) const;
  void upload(Device& dev);

  // The FFT grid the constructor chooses for this lattice and cutoff (the smallest that holds the
  // density sphere). ecut_rho = 0: 4 ecut.
  static std::array<int, 3> default_fft_dims(const Lattice& lat, double ecut, double ecut_rho = 0.0);

  const Lattice& lattice() const { return lat_; }
  double ecut() const { return ecut_; }
  int nk() const { return static_cast<int>(spheres_.size()); }
  int npw(int ik) const { return spheres_[ik].n(); }
  int npw_pad() const { return npw_pad_; }
  int npw_max() const { return npw_max_; }
  const GSphere& sphere(int ik) const { return spheres_[ik]; }
  const GSphere& rho_sphere() const { return rho_; }
  int ng() const { return rho_.n(); }
  const std::array<int, 3>& fft_dims() const { return dims_; }
  i64 nfft() const { return static_cast<i64>(dims_[0]) * dims_[1] * dims_[2]; }
  const std::vector<Vec3>& kfrac() const { return kfrac_; }
  const std::vector<double>& kweight() const { return kweight_; }

  // Device arrays (all persistent in the arena).
  const i32* d_fft_index() const { return d_fft_index_; }  // [nk][npw_pad]
  const i32* d_fft_index_conj() const { return d_fft_index_conj_; }  // [npw_pad], gamma_half only: -G
  const double* d_kin() const { return d_kin_; }           // [nk][npw_pad]  |k+G|^2 / 2
  const double* d_kpg() const { return d_kpg_; }           // [nk][npw_pad][3]  Cartesian k+G
  const i32* d_rho_index() const { return d_rho_index_; }  // [ng]
  const double* d_rho_g2() const { return d_rho_g2_; }     // [ng]
  const double* d_rho_g() const { return d_rho_g_; }       // [ng][3]

 private:
  Lattice lat_;
  double ecut_;
  double ecut_rho_ = 0.0;
  std::vector<Vec3> kfrac_;
  std::vector<double> kweight_;
  std::vector<GSphere> spheres_;
  GSphere rho_;
  std::array<int, 3> dims_{};
  int npw_pad_ = 0, npw_max_ = 0;
  i32* d_fft_index_ = nullptr;
  i32* d_fft_index_conj_ = nullptr;
  bool gamma_half_ = false;
  std::vector<i32> conj_index_;  // gamma_half: box position of -G for the plane waves of sphere 0
  double* d_kin_ = nullptr;
  double* d_kpg_ = nullptr;
  i32* d_rho_index_ = nullptr;
  double* d_rho_g2_ = nullptr;
  double* d_rho_g_ = nullptr;
  int window_n_ = 0;   // Window: its number of k-points
  int mx_all_ = -1;    // Window: miller_x_max of the full basis
  const PwBasis* half_of_ = nullptr;     // HalfOf: the full basis (identity only, never dereferenced later)
  std::vector<i32> plus_pos_, minus_pos_;  // HalfOf: positions of G and -G in its sphere
};

}  // namespace ldft
