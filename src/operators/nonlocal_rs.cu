#include "operators/nonlocal_rs.hpp"

#include <algorithm>
#include <cmath>

#include "core/parallel_for.cuh"
#include "crystal/form_factors.hpp"
#include "numerics/simpson.hpp"
#include "numerics/special.hpp"

namespace ldft {

namespace {
constexpr double kPi = 3.14159265358979323846;

// Simpson weights on n (odd) equal intervals' points
double simpson_weight(int i, int n) {
  if (i == 0 || i == n - 1) return 1.0 / 3.0;
  return (i % 2) ? 4.0 / 3.0 : 2.0 / 3.0;
}
}  // namespace

RealSpaceProjectors::RealSpaceProjectors(Device& dev, const PwBasis& basis, const std::vector<Species>& species,
                                         const AtomList& atoms, const NonlocalProjectors& nl, double radius_factor,
                                         double mask)
    : dev_(dev), basis_(basis), species_(species), nl_(nl), nproj_(nl.nproj()), natoms_(atoms.natoms()) {
  LDFT_REQUIRE(basis.gamma_half(), "real-space projectors: real wavefunctions at Gamma only");
  LDFT_REQUIRE(!nl.has_overlap(), "real-space projectors: norm-conserving data sets only");
  LDFT_REQUIRE(radius_factor >= 1.0, "real-space projectors: the radius factor is at least 1");
  // King-Smith's construction (Phys. Rev. B 44, 13063 (1991)) with a Gaussian mask m(x) = exp(-mask x^2),
  // x = d / R0, R0 the sphere's radius:
  //   g_l(q) = int r^2 beta(r) / m(r / R0) j_l(q r) dr,
  //   f_l(d) = m(d / R0) (2 / pi) int_0^qmax q^2 g_l(q) j_l(q d) dq,
  // so that inside the projectors' range f_l is beta filtered at q_max (what the plane waves see), and the
  // mask takes it smoothly to zero at R0 (a sharp sphere in q leaves j_l(q_max d) / d tails, whose truncation
  // error does not fall with the radius). mask = 0: the band-limited beta itself, exact for a radius that
  // holds its whole periodic sum. Simpson in q on [0, q_max].
  const double qmax = std::sqrt(2.0 * basis.ecut());
  const int nq = 1201;
  const double dq = qmax / (nq - 1);
  for (const Species& sp : species) {
    ftab_of_.push_back(static_cast<int>(ftab_.size()));
    const double rb = sp.r[std::max(sp.kkbeta() - 1, 0)];
    const double r0 = radius_factor * rb;
    radius_.push_back(r0);
    auto m = [&](double d) { return mask > 0.0 ? std::exp(-mask * (d / r0) * (d / r0)) : 1.0; };
    const int nd = static_cast<int>(std::ceil(r0 / h_)) + 2;
    const int kk = sp.kkbeta();
    for (int b = 0; b < sp.nbeta(); ++b) {
      const int l = sp.betas[b].l;
      std::vector<double> gq(nq), aux(kk);
      for (int iq = 0; iq < nq; ++iq) {
        const double q = iq * dq;
        for (int i = 0; i < kk; ++i) aux[i] = sp.r[i] * sp.betas[b].rbeta[i] / m(sp.r[i]) * sph_bessel(l, q * sp.r[i]);
        gq[iq] = simpson(kk, aux.data(), sp.rab.data());
      }
      std::vector<double> f(nd, 0.0);
      for (int id = 0; id < nd; ++id) {
        const double d = id * h_;
        double s = 0.0;
        for (int iq = 0; iq < nq; ++iq) {
          const double q = iq * dq;
          s += simpson_weight(iq, nq) * q * q * gq[iq] * sph_bessel(l, q * d);
        }
        f[id] = m(d) * 2.0 / kPi * s * dq;
      }
      ftab_.push_back(std::move(f));
    }
  }
  // capacity: the points of every sphere at the start, with room for moves
  update(atoms);
}

void RealSpaceProjectors::update(const AtomList& atoms) {
  if (nproj_ == 0) return;
  const Lattice& lat = basis_.lattice();
  const auto& dims = basis_.fft_dims();
  const int nd3[3] = {dims[0], dims[1], dims[2]};
  const double pref = std::sqrt(lat.volume()) / static_cast<double>(static_cast<i64>(nd3[0]) * nd3[1] * nd3[2]);
  std::vector<i32> pt_index, pt_atom, atom_pt;
  std::vector<i64> atom_val;
  std::vector<double> vals;
  int maxpts = 0;
  for (int a = 0; a < natoms_; ++a) {
    const int s = atoms.species()[a];
    const Species& sp = species_[s];
    const double rad = radius_[s];
    const Vec3 c = atoms.cart()[a];
    const Vec3 fa = atoms.frac()[a];
    // index ranges: the planes of axis i are 2 pi / |b_i| apart
    int lo[3], hi[3];
    for (int i = 0; i < 3; ++i) {
      const double bn = std::sqrt(lat.b().m[i][0] * lat.b().m[i][0] + lat.b().m[i][1] * lat.b().m[i][1] +
                                  lat.b().m[i][2] * lat.b().m[i][2]);
      const double span = rad * bn / (2.0 * kPi) * nd3[i];
      lo[i] = static_cast<int>(std::floor(fa[i] * nd3[i] - span)) - 1;
      hi[i] = static_cast<int>(std::ceil(fa[i] * nd3[i] + span)) + 1;
    }
    atom_pt.push_back(static_cast<i32>(pt_index.size()));
    atom_val.push_back(static_cast<i64>(vals.size()));
    std::vector<i32> idx;
    std::vector<Vec3> dvec;
    for (int i0 = lo[0]; i0 <= hi[0]; ++i0)
      for (int i1 = lo[1]; i1 <= hi[1]; ++i1)
        for (int i2 = lo[2]; i2 <= hi[2]; ++i2) {
          const Vec3 fr{{static_cast<double>(i0) / nd3[0], static_cast<double>(i1) / nd3[1],
                         static_cast<double>(i2) / nd3[2]}};
          const Vec3 r = lat.frac_to_cart(fr);
          const Vec3 d{{r[0] - c[0], r[1] - c[1], r[2] - c[2]}};
          if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] >= rad * rad) continue;
          const int w0 = ((i0 % nd3[0]) + nd3[0]) % nd3[0], w1 = ((i1 % nd3[1]) + nd3[1]) % nd3[1],
                    w2 = ((i2 % nd3[2]) + nd3[2]) % nd3[2];
          idx.push_back(static_cast<i32>((static_cast<i64>(w0) * nd3[1] + w1) * nd3[2] + w2));
          dvec.push_back(d);
        }
    const int np = static_cast<int>(idx.size());
    maxpts = std::max(maxpts, np);
    for (int k = 0; k < np; ++k) {
      pt_index.push_back(idx[k]);
      pt_atom.push_back(a);
    }
    // values [local projector][point], in the order of the reciprocal set: beta b, then m = -l..l
    for (int b = 0; b < sp.nbeta(); ++b) {
      const int l = sp.betas[b].l;
      const std::vector<double>& f = ftab_[ftab_of_[s] + b];
      for (int m = -l; m <= l; ++m) {
        for (int k = 0; k < np; ++k) {
          const Vec3& d = dvec[k];
          const double dist = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
          const double x = dist / h_;
          const int i = std::min(static_cast<int>(x), static_cast<int>(f.size()) - 2);
          const double t = x - i;
          const double fl = (1.0 - t) * f[i] + t * f[i + 1];
          double ang;
          if (l == 0) {
            ang = 0.28209479177387814;
          } else if (dist < 1e-12) {
            ang = 0.0;
          } else {
            double y[16];
            solid_harmonics(l, d[0], d[1], d[2], y);
            ang = y[lm_index(l, m)];
            for (int j = 0; j < l; ++j) ang /= dist;
          }
          vals.push_back(pref * fl * ang);
        }
      }
    }
  }
  atom_pt.push_back(static_cast<i32>(pt_index.size()));
  LDFT_REQUIRE(static_cast<int>(atom_val.size()) == natoms_, "real-space projectors: atoms");
  const i64 npts = static_cast<i64>(pt_index.size()), nvals = static_cast<i64>(vals.size());
  Arena& ar = dev_.arena();
  if (!d_pt_index_) {  // (first call, at set-up: persistent, with room for moves)
    cap_pts_ = npts + npts / 4 + 64;
    cap_vals_ = nvals + nvals / 4 + 64;
    d_pt_index_ = ar.alloc<i32>(cap_pts_);
    d_pt_atom_ = ar.alloc<i32>(cap_pts_);
    d_atom_pt_ = ar.alloc<i32>(natoms_ + 1);
    d_atom_val_ = ar.alloc<i64>(natoms_);
    d_vals_ = ar.alloc<double>(cap_vals_);
  }
  LDFT_REQUIRE(npts <= cap_pts_ && nvals <= cap_vals_, "real-space projectors: the spheres outgrew their buffers");
  npts_ = npts;
  maxpts_ = maxpts;
  dev_.upload(d_pt_index_, pt_index.data(), npts * sizeof(i32));
  dev_.upload(d_pt_atom_, pt_atom.data(), npts * sizeof(i32));
  dev_.upload(d_atom_pt_, atom_pt.data(), atom_pt.size() * sizeof(i32));
  dev_.upload(d_atom_val_, atom_val.data(), atom_val.size() * sizeof(i64));
  dev_.upload(d_vals_, vals.data(), nvals * sizeof(double));
}

template <class R>
void RealSpaceProjectors::gather(const Cplx<R>* box, const BoxLayout& lay, int nbox, int nb, Cplx<R>* p) const {
  if (nproj_ == 0 || nbox == 0) return;
  const int nproj = nproj_;
  const i32* p_atom = nl_.d_proj_atom_list();
  const i32* p_local = nl_.d_proj_local_list();
  const i32* a_pt = d_atom_pt_;
  const i64* a_val = d_atom_val_;
  const i32* pt_index = d_pt_index_;
  const double* vals = d_vals_;
  const BoxLayout L = lay;
  ArenaScope scope(dev_.arena());
  double* out = dev_.arena().alloc<double>(2 * static_cast<i64>(nproj) * nbox);
  reduce_rows_k<2>(dev_, static_cast<i64>(nproj) * nbox, maxpts_, [=] __device__(i64 row, i64 col, double* acc) {
    const int q = static_cast<int>(row % nproj);
    const i64 j = row / nproj;
    const int a = p_atom[q];
    const i64 n = a_pt[a + 1] - a_pt[a];
    if (col >= n) return;
    const double b = vals[a_val[a] + p_local[q] * n + col];
    const Cplx<R> v = box[L.at(j, pt_index[a_pt[a] + col])];
    acc[0] += b * static_cast<double>(v.re);
    acc[1] += b * static_cast<double>(v.im);
  }, out);
  parallel_for(dev_, static_cast<i64>(nproj) * nbox, [=] __device__(i64 row) {
    const int q = static_cast<int>(row % nproj);
    const i64 j = row / nproj;
    p[(2 * j) * nproj + q] = Cplx<R>{static_cast<R>(out[2 * row]), R(0)};
    if (2 * j + 1 < nb) p[(2 * j + 1) * nproj + q] = Cplx<R>{static_cast<R>(out[2 * row + 1]), R(0)};
  });
}

template <class R>
void RealSpaceProjectors::scatter(const Cplx<R>* dp, int nb, Cplx<R>* box, const BoxLayout& lay, int nbox) const {
  const i64 n = lay.n;
  parallel_for(dev_, static_cast<i64>(nbox) * n, [=] __device__(i64 i) { box[i] = Cplx<R>{R(0), R(0)}; });
  if (nproj_ == 0 || nbox == 0) return;
  const int nproj = nproj_;
  const i32* a_off = nl_.d_atom_offset();
  const i32* a_n = nl_.d_atom_count();
  const i32* a_pt = d_atom_pt_;
  const i64* a_val = d_atom_val_;
  const i32* pt_index = d_pt_index_;
  const i32* pt_atom = d_pt_atom_;
  const double* vals = d_vals_;
  const BoxLayout L = lay;
  parallel_for(dev_, npts_ * nbox, [=] __device__(i64 i) {
    const i64 pt = i / nbox;  // (point-major)
    const i64 j = i % nbox;
    const int a = pt_atom[pt];
    const i64 n = a_pt[a + 1] - a_pt[a], col = pt - a_pt[a];
    const double* bv = vals + a_val[a] + col;
    const Cplx<R>* d0 = dp + (2 * j) * nproj + a_off[a];
    const Cplx<R>* d1 = dp + (2 * j + 1) * nproj + a_off[a];
    const bool two = 2 * j + 1 < nb;
    double re = 0.0, im = 0.0;
    for (int k = 0; k < a_n[a]; ++k) {
      const double b = bv[k * n];
      re += b * static_cast<double>(d0[k].re);
      if (two) im += b * static_cast<double>(d1[k].re);
    }
    Cplx<R>* e = box + L.at(j, pt_index[pt]);
    atomicAdd(&e->re, static_cast<R>(re));
    if (two) atomicAdd(&e->im, static_cast<R>(im));
  });
}

template void RealSpaceProjectors::gather<double>(const c64*, const BoxLayout&, int, int, c64*) const;
template void RealSpaceProjectors::gather<float>(const c32*, const BoxLayout&, int, int, c32*) const;
template void RealSpaceProjectors::scatter<double>(const c64*, int, c64*, const BoxLayout&, int) const;
template void RealSpaceProjectors::scatter<float>(const c32*, int, c32*, const BoxLayout&, int) const;

}  // namespace ldft
