// Layer 2 (crystal): the GIPAW reconstruction data of one species for NMR shielding (Pickard and Mauri,
// PRB 63, 245101 (2001)): projectors dual to the pseudo partial waves, the one-centre radial integrals of
// the paramagnetic (1/r^3) and diamagnetic (1/r) operators, their angular matrices in the engine's real
// harmonics (numerics/special.hpp: real_ylm, lm_index), and the core's diamagnetic shielding.
#pragma once
#include <array>
#include <string>
#include <vector>

#include "crystal/species.hpp"
#include "numerics/radial_table.hpp"

namespace ldft {

inline constexpr double kSpeedOfLight = 137.035999084;  // atomic units

class GipawSpecies {
 public:
  // projector = "smooth": p~_n = sum_m f phi~_m (O^-1)_{mn}, O_nm = <phi~_n|f|phi~_m> over the channels of
  // one l, f = 1 below rs = rc / rs_ratio, 0 beyond rc, a cubic step between; "step": f = 1 up to rc.
  GipawSpecies(const Species& sp, const std::string& projector = "smooth", double rs_ratio = 1.5);

  int norb() const { return static_cast<int>(l.size()); }
  int nproj() const;  // projector functions (orbital, m)

  std::vector<int> l;                     // per orbital
  std::vector<std::vector<double>> rp;    // r p~(r) on the first npt mesh points
  int npt = 0;
  std::vector<double> r3, r1;             // [norb][norb]: int (u_a u_b - u~_a u~_b) / r^3 (same l > 0) and / r
  double core_sigma = 0.0;                // ppm
  // projector functions in order (orbital, m = -l..l): orbital and m of each
  std::vector<int> proj_orb, proj_m;
  // one-centre operator matrices over the projector functions [nproj][nproj]:
  //   para[a]: f_a = r3 <Y_lm|L_a|Y_lm'> (purely imaginary; stored as its imaginary part)
  //   dia[a][b]: r1 <Y_lm|delta_ab - rhat_a rhat_b|Y_l'm'>
  std::array<std::vector<double>, 3> para_im;
  std::array<std::array<std::vector<double>, 3>, 3> dia;
};

// Position-independent reconstruction data for the fixed species of one committed system.
struct GipawData {
  GipawData(const std::vector<Species>& species, const std::string& shape, double ratio, double limit);
  std::string projector;
  double rs_ratio, qmax;
  std::vector<GipawSpecies> sets;
  std::vector<RadialTable> radial;  // species-major, then orbital
};

// <Y_lm|L_a|Y_lm'> (imaginary part; the real part is zero) for a = x, y, z: [3][(2l+1)^2], m-major in
// lm_index order; and <Y_l1m|delta_ab - rhat_a rhat_b|Y_l2m'>: [9][(2l1+1)(2l2+1)].
const std::vector<double>& angular_l_im(int l);
const std::vector<double>& angular_dia(int l1, int l2);

}  // namespace ldft
