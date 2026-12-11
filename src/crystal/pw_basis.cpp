#include "crystal/pw_basis.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>

#include "core/error.hpp"

namespace ldft {
namespace {

// Of a full sphere at k = 0: G = 0 and, of each pair +-G, the one whose first non-zero Miller index is
// positive; the order by |G|^2 stays, with G = 0 first. minus: the same plane waves negated; kept: their
// positions in full.
GSphere half_sphere(const GSphere& full, GSphere& minus, std::vector<i32>* kept) {
  GSphere half;
  for (int g = 0; g < full.n(); ++g) {
    const i32* m = &full.miller[3 * g];
    const int lead = m[0] != 0 ? m[0] : (m[1] != 0 ? m[1] : m[2]);
    if (lead < 0) continue;
    for (int c = 0; c < 3; ++c) {
      half.miller.push_back(m[c]);
      half.q.push_back(full.q[3 * g + c]);
      minus.miller.push_back(-m[c]);
      minus.q.push_back(-full.q[3 * g + c]);
    }
    half.q2.push_back(full.q2[g]);
    minus.q2.push_back(full.q2[g]);
    if (kept) kept->push_back(g);
  }
  LDFT_REQUIRE(half.n() > 0 && half.q2[0] == 0.0, "half sphere: G = 0 is not first");
  return half;
}

}  // namespace

std::array<int, 3> PwBasis::default_fft_dims(const Lattice& lat, double ecut, double ecut_rho) {
  return fft_dims_for(lat, 2.0 * (ecut_rho > 0.0 ? ecut_rho : 4.0 * ecut));
}

PwBasis::PwBasis(const Lattice& lat, double ecut, const std::vector<Vec3>& kfrac,
                 const std::vector<double>& kweight, std::array<int, 3> fft_dims, const Lattice* basis_lat,
                 bool gamma_half, double ecut_rho, double weight_sum)
    : lat_(lat), ecut_(ecut), ecut_rho_(ecut_rho > 0.0 ? ecut_rho : 4.0 * ecut), kfrac_(kfrac), kweight_(kweight),
      gamma_half_(gamma_half) {
  const Lattice& ref = basis_lat ? *basis_lat : lat;
  LDFT_REQUIRE(ecut > 0.0, "plane-wave cutoff must be positive");
  LDFT_REQUIRE(!kfrac.empty() && kfrac.size() == kweight.size(), "k-points and weights do not match");
  double wsum = 0.0;
  for (double w : kweight) wsum += w;
  LDFT_REQUIRE(std::fabs(wsum - weight_sum) < 1e-10, "k-point weights must sum to " << weight_sum << " (sum = " << wsum << ")");

  // density sphere: |G|^2 / 2 <= ecut_rho; it must hold every difference of two wavefunction plane waves
  LDFT_REQUIRE(ecut_rho_ >= 4.0 * ecut * (1.0 - 1e-12),
               "the density cutoff " << ecut_rho_ << " Ha is below four times the wavefunction cutoff " << ecut);
  rho_ = enumerate_sphere(ref, {{0.0, 0.0, 0.0}}, 2.0 * ecut_rho_);
  if (basis_lat) recompute_cartesian(rho_, lat, {{0.0, 0.0, 0.0}});
  const auto min_dims = fft_dims_for(rho_);
  if (fft_dims[0] == 0 && fft_dims[1] == 0 && fft_dims[2] == 0) {
    dims_ = min_dims;
  } else {
    dims_ = fft_dims;
  }
  assign_fft_index(rho_, dims_);

  if (gamma_half) {
    LDFT_REQUIRE(kfrac.size() == 1 && kfrac[0][0] == 0.0 && kfrac[0][1] == 0.0 && kfrac[0][2] == 0.0,
                 "real wavefunctions need the single k-point Gamma");
  }
  for (const Vec3& k : kfrac) {
    GSphere full = enumerate_sphere(ref, k, 2.0 * ecut);
    if (basis_lat) recompute_cartesian(full, lat, k);
    if (gamma_half) {
      GSphere minus;
      GSphere half = half_sphere(full, minus, nullptr);
      assign_fft_index(minus, dims_);
      conj_index_ = minus.fft_index;
      full = std::move(half);
    }
    spheres_.push_back(std::move(full));
    assign_fft_index(spheres_.back(), dims_);
    npw_max_ = std::max(npw_max_, spheres_.back().n());
  }
  npw_pad_ = (npw_max_ + 31) / 32 * 32;
}

PwBasis::PwBasis(const PwBasis& full, HalfOf)
    : lat_(full.lat_), ecut_(full.ecut_), ecut_rho_(full.ecut_rho_), kfrac_(full.kfrac_), kweight_(full.kweight_),
      rho_(full.rho_), dims_(full.dims_), gamma_half_(true), half_of_(&full) {
  LDFT_REQUIRE(!full.gamma_half_ && full.nk() == 1 && kfrac_[0][0] == 0.0 && kfrac_[0][1] == 0.0 && kfrac_[0][2] == 0.0,
               "HalfOf: a full basis with the single k-point Gamma");
  const GSphere& fs = full.spheres_[0];
  GSphere minus;
  GSphere half = half_sphere(fs, minus, &plus_pos_);
  assign_fft_index(minus, dims_);
  conj_index_ = minus.fft_index;
  // -G in the full sphere through its box position
  std::vector<i32> at(static_cast<std::size_t>(full.nfft()), -1);
  for (int g = 0; g < fs.n(); ++g) at[fs.fft_index[g]] = g;
  minus_pos_.resize(conj_index_.size());
  for (std::size_t g = 0; g < conj_index_.size(); ++g) {
    minus_pos_[g] = at[conj_index_[g]];
    LDFT_REQUIRE(minus_pos_[g] >= 0, "HalfOf: -G of a plane wave is missing from the full sphere");
  }
  spheres_.push_back(std::move(half));
  assign_fft_index(spheres_.back(), dims_);
  npw_max_ = spheres_.back().n();
  npw_pad_ = (npw_max_ + 31) / 32 * 32;
}

PwBasis::PwBasis(const PwBasis& all, Window w)
    : lat_(all.lat_), ecut_(all.ecut_), ecut_rho_(all.ecut_rho_), rho_(all.rho_), dims_(all.dims_),
      npw_pad_(all.npw_pad_), npw_max_(all.npw_max_), d_rho_index_(all.d_rho_index_), d_rho_g2_(all.d_rho_g2_),
      d_rho_g_(all.d_rho_g_), window_n_(w.n) {
  LDFT_REQUIRE(!all.gamma_half_ && all.d_kin_ != nullptr, "a k-point window needs an uploaded basis of complex wavefunctions");
  LDFT_REQUIRE(w.n > 0 && w.n <= all.nk(), "a k-point window holds between one and all k-points");
  mx_all_ = all.miller_x_max();
  move_window(all, w.k0);
}

PwBasis::PwBasis(const PwBasis& base, const Shifted& s)
    : lat_(base.lat_), ecut_(base.ecut_), ecut_rho_(base.ecut_rho_), kfrac_(s.kfrac),
      kweight_(s.kfrac.size(), 1.0 / static_cast<double>(std::max<std::size_t>(s.kfrac.size(), 1))), rho_(base.rho_),
      dims_(base.dims_), npw_pad_(base.npw_pad_) {
  const int n = static_cast<int>(s.kfrac.size());
  LDFT_REQUIRE(!base.gamma_half_ && base.window_n_ == 0 && n > 0 && s.k0 >= 0 && s.k0 + n <= base.nk(),
               "Shifted: k-points " << s.k0 << " + " << n << " of a full basis of " << base.nk());
  for (int j = 0; j < n; ++j) {
    GSphere sp = base.spheres_[s.k0 + j];
    recompute_cartesian(sp, lat_, s.kfrac[j]);
    npw_max_ = std::max(npw_max_, sp.n());
    spheres_.push_back(std::move(sp));
  }
}

void PwBasis::move_window(const PwBasis& all, int k0) {
  LDFT_REQUIRE(window_n_ > 0 && k0 >= 0 && k0 + window_n_ <= all.nk(), "k-point window out of range");
  kfrac_.assign(all.kfrac_.begin() + k0, all.kfrac_.begin() + k0 + window_n_);
  kweight_.assign(all.kweight_.begin() + k0, all.kweight_.begin() + k0 + window_n_);
  spheres_.assign(all.spheres_.begin() + k0, all.spheres_.begin() + k0 + window_n_);
  const i64 off = static_cast<i64>(k0) * npw_pad_;
  d_fft_index_ = all.d_fft_index_ + off;
  d_kin_ = all.d_kin_ + off;
  d_kpg_ = all.d_kpg_ + 3 * off;
}

int PwBasis::miller_x_max() const {
  if (mx_all_ >= 0) return mx_all_;
  int mx = 0;
  for (const GSphere& s : spheres_)
    for (int g = 0; g < s.n(); ++g) mx = std::max(mx, std::abs(static_cast<int>(s.miller[3 * g])));
  return mx;
}

std::vector<i32> PwBasis::positions_in(const PwBasis& full, bool negated) const {
  LDFT_REQUIRE(gamma_half_ && !full.gamma_half_ && full.nk() == 1, "positions_in: a half and a full Gamma basis");
  if (&full == half_of_) return negated ? minus_pos_ : plus_pos_;
  std::map<std::array<i32, 3>, i32> where;
  const GSphere& fs = full.spheres_[0];
  for (int g = 0; g < fs.n(); ++g) where[{fs.miller[3 * g], fs.miller[3 * g + 1], fs.miller[3 * g + 2]}] = g;
  const GSphere& hs = spheres_[0];
  const i32 sign = negated ? -1 : 1;
  std::vector<i32> out(hs.n());
  for (int g = 0; g < hs.n(); ++g) {
    const auto it = where.find({sign * hs.miller[3 * g], sign * hs.miller[3 * g + 1], sign * hs.miller[3 * g + 2]});
    LDFT_REQUIRE(it != where.end(), "positions_in: the spheres do not belong together");
    out[g] = it->second;
  }
  return out;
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
  if (gamma_half_) {
    std::vector<i32> cidx(static_cast<std::size_t>(npw_pad_), -1);
    std::copy(conj_index_.begin(), conj_index_.end(), cidx.begin());
    d_fft_index_conj_ = ar.alloc<i32>(cidx.size());
    dev.upload(d_fft_index_conj_, cidx.data(), cidx.size() * sizeof(i32));
  }
}

}  // namespace ldft
