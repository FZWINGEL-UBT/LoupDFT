#include "crystal/pw_basis.hpp"

#include <algorithm>
#include <cmath>

#include "core/error.hpp"

namespace ldft {

std::array<int, 3> PwBasis::default_fft_dims(const Lattice& lat, double ecut) {
  return fft_dims_for(enumerate_sphere(lat, {{0.0, 0.0, 0.0}}, 8.0 * ecut));
}

PwBasis::PwBasis(const Lattice& lat, double ecut, const std::vector<Vec3>& kfrac,
                 const std::vector<double>& kweight, std::array<int, 3> fft_dims, const Lattice* basis_lat)
    : lat_(lat), ecut_(ecut), kfrac_(kfrac), kweight_(kweight) {
  const Lattice& ref = basis_lat ? *basis_lat : lat;
  LDFT_REQUIRE(ecut > 0.0, "plane-wave cutoff must be positive");
  LDFT_REQUIRE(!kfrac.empty() && kfrac.size() == kweight.size(), "k-points and weights do not match");
  double wsum = 0.0;
  for (double w : kweight) wsum += w;
  LDFT_REQUIRE(std::fabs(wsum - 1.0) < 1e-10, "k-point weights must sum to 1 (sum = " << wsum << ")");

  // density sphere: |G|^2 / 2 <= 4 ecut
  rho_ = enumerate_sphere(ref, {{0.0, 0.0, 0.0}}, 8.0 * ecut);
  if (basis_lat) recompute_cartesian(rho_, lat, {{0.0, 0.0, 0.0}});
  const auto min_dims = fft_dims_for(rho_);
  if (fft_dims[0] == 0 && fft_dims[1] == 0 && fft_dims[2] == 0) {
    dims_ = min_dims;
  } else {
    dims_ = fft_dims;
  }
  assign_fft_index(rho_, dims_);

  for (const Vec3& k : kfrac) {
    spheres_.push_back(enumerate_sphere(ref, k, 2.0 * ecut));
    if (basis_lat) recompute_cartesian(spheres_.back(), lat, k);
    assign_fft_index(spheres_.back(), dims_);
    npw_max_ = std::max(npw_max_, spheres_.back().n());
  }
  npw_pad_ = (npw_max_ + 31) / 32 * 32;
}

void PwBasis::upload(Device& dev) {
  const int nk = this->nk();
  std::vector<i32> idx(static_cast<std::size_t>(nk) * npw_pad_, -1);
  std::vector<double> kin(static_cast<std::size_t>(nk) * npw_pad_, kPadKinetic);
  std::vector<double> kpg(static_cast<std::size_t>(nk) * npw_pad_ * 3, 0.0);
  for (int ik = 0; ik < nk; ++ik) {
    const GSphere& s = spheres_[ik];
    for (int g = 0; g < s.n(); ++g) {
      const std::size_t o = static_cast<std::size_t>(ik) * npw_pad_ + g;
      idx[o] = s.fft_index[g];
      kin[o] = 0.5 * s.q2[g];
      for (int a = 0; a < 3; ++a) kpg[3 * o + a] = s.q[3 * g + a];
    }
  }
  Arena& ar = dev.arena();
  d_fft_index_ = ar.alloc<i32>(idx.size());
  d_kin_ = ar.alloc<double>(kin.size());
  d_kpg_ = ar.alloc<double>(kpg.size());
  d_rho_index_ = ar.alloc<i32>(rho_.n());
  d_rho_g2_ = ar.alloc<double>(rho_.n());
  d_rho_g_ = ar.alloc<double>(static_cast<i64>(rho_.n()) * 3);
  dev.upload(d_fft_index_, idx.data(), idx.size() * sizeof(i32));
  dev.upload(d_kin_, kin.data(), kin.size() * sizeof(double));
  dev.upload(d_kpg_, kpg.data(), kpg.size() * sizeof(double));
  dev.upload(d_rho_index_, rho_.fft_index.data(), rho_.fft_index.size() * sizeof(i32));
  dev.upload(d_rho_g2_, rho_.q2.data(), rho_.q2.size() * sizeof(double));
  dev.upload(d_rho_g_, rho_.q.data(), rho_.q.size() * sizeof(double));
}

}  // namespace ldft
