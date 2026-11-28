// Layer 2 (crystal): the plane-wave basis of a calculation in the unified padded layout.
//
// Every k-point's sphere (|k+G|^2 / 2 <= ecut) is padded to the same length npw_pad (a multiple of 32),
// so wavefunctions are one strided tensor [nk * nspin][nband][npw_pad]. Padded slots carry FFT index -1,
// zero k+G and the kinetic sentinel kPadKinetic; their coefficients are zero by construction.
// The density sphere (|G|^2 / 2 <= 4 ecut) carries rho(G), the Hartree and local potentials.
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
          std::array<int, 3> fft_dims, const Lattice* basis_lat = nullptr);
  void upload(Device& dev);

  // The FFT grid the constructor chooses for this lattice and cutoff (the smallest that holds the
  // density sphere).
  static std::array<int, 3> default_fft_dims(const Lattice& lat, double ecut);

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
  const double* d_kin() const { return d_kin_; }           // [nk][npw_pad]  |k+G|^2 / 2
  const double* d_kpg() const { return d_kpg_; }           // [nk][npw_pad][3]  Cartesian k+G
  const i32* d_rho_index() const { return d_rho_index_; }  // [ng]
  const double* d_rho_g2() const { return d_rho_g2_; }     // [ng]
  const double* d_rho_g() const { return d_rho_g_; }       // [ng][3]

 private:
  Lattice lat_;
  double ecut_;
  std::vector<Vec3> kfrac_;
  std::vector<double> kweight_;
  std::vector<GSphere> spheres_;
  GSphere rho_;
  std::array<int, 3> dims_{};
  int npw_pad_ = 0, npw_max_ = 0;
  i32* d_fft_index_ = nullptr;
  double* d_kin_ = nullptr;
  double* d_kpg_ = nullptr;
  i32* d_rho_index_ = nullptr;
  double* d_rho_g2_ = nullptr;
  double* d_rho_g_ = nullptr;
};

}  // namespace ldft
