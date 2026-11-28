#include "operators/symmetrizer.hpp"

#include <array>
#include <cmath>
#include <map>
#include <vector>

#include "core/parallel_for.cuh"

namespace ldft {

namespace {

// |x - nearest integer|
double off_integer(double x) { return std::fabs(x - std::round(x)); }

// The operations are a group: closed under composition, and none of them twice. Composition of
// x -> Wa x + ta after x -> Wb x + tb is x -> Wa Wb x + (Wa tb + ta); translations are compared modulo
// lattice vectors. Every operation is reached from the identity through products with generators taken
// from the list, and every product has to be in the list: the list then is the group they generate.
bool is_group(const Symmetry& sym) {
  const int n = sym.nops();
  const double tol = 1e-6;
  std::map<std::array<int, 9>, std::vector<int>> by_rotation;
  auto rotation = [&](int o) {
    std::array<int, 9> w{};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) w[3 * a + b] = sym.op(o).w[a][b];
    return w;
  };
  for (int o = 0; o < n; ++o) by_rotation[rotation(o)].push_back(o);
  auto find = [&](const std::array<int, 9>& w, const double* t) {
    const auto hit = by_rotation.find(w);
    if (hit == by_rotation.end()) return -1;
    for (int o : hit->second) {
      const double* u = sym.op(o).t;
      if (off_integer(t[0] - u[0]) < tol && off_integer(t[1] - u[1]) < tol && off_integer(t[2] - u[2]) < tol) return o;
    }
    return -1;
  };
  const std::array<int, 9> unit{1, 0, 0, 0, 1, 0, 0, 0, 1};
  const double zero[3] = {0.0, 0.0, 0.0};
  const int identity = find(unit, zero);
  if (identity < 0) return false;
  std::vector<char> seen(n, 0);
  std::vector<int> reached{identity}, generators;
  seen[identity] = 1;
  auto compose = [&](int a, int b) {
    const SymOp &pa = sym.op(a), &pb = sym.op(b);
    std::array<int, 9> w{};
    double t[3];
    for (int i = 0; i < 3; ++i) {
      t[i] = pa.t[i];
      for (int j = 0; j < 3; ++j) {
        t[i] += pa.w[i][j] * pb.t[j];
        for (int k = 0; k < 3; ++k) w[3 * i + k] += pa.w[i][j] * pb.w[j][k];
      }
    }
    return find(w, t);
  };
  for (int o = 0; o < n; ++o) {
    if (seen[o]) continue;
    // a new generator: applied to everything reached so far; what that adds gets every generator
    const std::size_t before = reached.size();
    generators.push_back(o);
    for (std::size_t k = 0; k < reached.size(); ++k) {
      const std::size_t first = k < before ? generators.size() - 1 : 0;
      for (std::size_t g = first; g < generators.size(); ++g) {
        const int c = compose(generators[g], reached[k]);
        if (c < 0) return false;
        if (!seen[c]) {
          seen[c] = 1;
          reached.push_back(c);
        }
      }
    }
    if (!seen[o]) return false;  // a second copy of an operation
  }
  return static_cast<int>(reached.size()) == n;
}

}  // namespace

bool DensitySymmetrizer::build_orbits(const PwBasis& basis, const Symmetry& sym, const std::vector<i32>& box,
                                      const std::vector<i32>& rec, const std::vector<double>& t) {
  if (!is_group(sym)) return false;
  // one operation per distinct rotation of the Miller indices, and the pure translations
  std::map<std::array<int, 9>, int> first;
  std::vector<int> rotations, translations;
  const std::array<int, 9> unit{1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (int o = 0; o < nops_; ++o) {
    std::array<int, 9> r{};
    for (int a = 0; a < 9; ++a) r[a] = rec[9 * o + a];
    if (first.emplace(r, o).second) rotations.push_back(o);
    if (r == unit) translations.push_back(o);
  }
  // Phases are compared in cycles. A stabiliser's or a translation's phase is a root of unity of low
  // order (far above 1e-3 when it is not 1); the operations' translations carry the tolerance of the
  // symmetry search times a Miller index (far below).
  const double tol = 1e-3;
  const GSphere& s = basis.rho_sphere();
  std::vector<i32> which(ng_, -1), members, active, zeros, offsets{0};
  std::vector<double> phase(ng_, 0.0);
  std::vector<c64> factors;
  const double two_pi = 6.283185307179586476925;
  for (int g = 0; g < ng_; ++g) {
    if (which[g] >= 0) continue;
    const i32* m = &s.miller[3 * g];
    bool extinct = false;
    for (int o : translations)
      if (off_integer(m[0] * t[3 * o] + m[1] * t[3 * o + 1] + m[2] * t[3 * o + 2]) > tol) extinct = true;
    members.clear();
    for (int o : rotations) {
      const i32* r = &rec[9 * o];
      i64 pos = 0;
      double ph = 0.0;
      for (int a = 0; a < 3; ++a) {
        const int v = r[3 * a] * m[0] + r[3 * a + 1] * m[1] + r[3 * a + 2] * m[2];
        if (2 * std::abs(v) >= dims_[a] + dims_[a] % 2) return false;
        pos = pos * dims_[a] + ((v % dims_[a]) + dims_[a]) % dims_[a];
        ph += v * t[3 * o + a];
      }
      const i32 j = box[pos];
      if (j < 0 || (which[j] >= 0 && which[j] != g)) return false;  // out of the sphere, or not a partition
      ph -= std::floor(ph);
      if (which[j] < 0) {
        which[j] = g;
        phase[j] = ph;
        members.push_back(j);
      } else if (off_integer(ph - phase[j]) > tol) {
        extinct = true;
      }
    }
    if (extinct) {
      zeros.insert(zeros.end(), members.begin(), members.end());
      continue;
    }
    for (i32 j : members) {
      active.push_back(j);
      factors.push_back(c64{std::cos(two_pi * phase[j]), std::sin(two_pi * phase[j])});
    }
    offsets.push_back(static_cast<i32>(active.size()));
  }
  if (active.size() + zeros.size() != static_cast<std::size_t>(ng_)) return false;
  Arena& ar = dev_.arena();
  d_offsets_ = ar.alloc<i32>(offsets.size());
  dev_.upload(d_offsets_, offsets.data(), offsets.size() * sizeof(i32));
  if (!active.empty()) {
    d_members_ = ar.alloc<i32>(active.size());
    d_factors_ = ar.alloc<c64>(factors.size());
    dev_.upload(d_members_, active.data(), active.size() * sizeof(i32));
    dev_.upload(d_factors_, factors.data(), factors.size() * sizeof(c64));
  }
  if (!zeros.empty()) {
    d_zeros_ = ar.alloc<i32>(zeros.size());
    dev_.upload(d_zeros_, zeros.data(), zeros.size() * sizeof(i32));
  }
  norbits_ = static_cast<int>(offsets.size()) - 1;
  nzeros_ = static_cast<int>(zeros.size());
  return true;
}

DensitySymmetrizer::DensitySymmetrizer(Device& dev, const PwBasis& basis, const Symmetry& sym, bool orbits)
    : dev_(dev), nops_(sym.nops()), ng_(basis.ng()) {
  for (int a = 0; a < 3; ++a) dims_[a] = basis.fft_dims()[a];
  if (trivial()) return;
  const GSphere& s = basis.rho_sphere();
  std::vector<i32> box(static_cast<std::size_t>(basis.nfft()), -1);
  for (int g = 0; g < ng_; ++g) box[s.fft_index[g]] = g;
  std::vector<i32> rec(static_cast<std::size_t>(nops_) * 9);
  std::vector<double> t(static_cast<std::size_t>(nops_) * 3);
  // every operation must keep the sphere: check on the host for the largest shell only would not be
  // enough for a strained reference basis, so each image is tested once here
  for (int o = 0; o < nops_; ++o) {
    const auto r = sym.recip(o);
    for (int a = 0; a < 3; ++a) {
      t[3 * o + a] = sym.op(o).t[a];
      for (int b = 0; b < 3; ++b) rec[9 * o + 3 * a + b] = r[a][b];
    }
  }
  for (int o = 0; o < nops_; ++o) {
    const i32* r = &rec[9 * o];
    for (int g = 0; g < ng_; g += std::max(1, ng_ / 4096)) {  // a sample of the sphere, including its edge region
      const int* m = &s.miller[3 * g];
      int idx[3];
      bool inside = true;
      for (int a = 0; a < 3; ++a) {
        const int v = r[3 * a] * m[0] + r[3 * a + 1] * m[1] + r[3 * a + 2] * m[2];
        if (2 * std::abs(v) >= dims_[a] + dims_[a] % 2) inside = false;
        idx[a] = ((v % dims_[a]) + dims_[a]) % dims_[a];
      }
      LDFT_REQUIRE(inside && box[(static_cast<std::size_t>(idx[0]) * dims_[1] + idx[1]) * dims_[2] + idx[2]] >= 0,
                   "a symmetry operation maps a G-vector out of the density sphere "
                   "(symmetry cannot be combined with a strained reference basis)");
    }
  }
  if (orbits && build_orbits(basis, sym, box, rec, t)) return;
  Arena& ar = dev.arena();
  d_box_to_sphere_ = ar.alloc<i32>(box.size());
  d_miller_ = ar.alloc<i32>(static_cast<i64>(ng_) * 3);
  d_recip_ = ar.alloc<i32>(rec.size());
  d_t_ = ar.alloc<double>(t.size());
  dev.upload(d_box_to_sphere_, box.data(), box.size() * sizeof(i32));
  dev.upload(d_miller_, s.miller.data(), s.miller.size() * sizeof(i32));
  dev.upload(d_recip_, rec.data(), rec.size() * sizeof(i32));
  dev.upload(d_t_, t.data(), t.size() * sizeof(double));
}

void DensitySymmetrizer::apply(c64* x, int ncomp) {
  if (trivial()) return;
  ScopedTimer timer(dev_, "symmetrise density");
  const int nops = nops_, ng = ng_;
  if (norbits_ >= 0) {
    const int no = norbits_, nz = nzeros_;
    const i32 *offset = d_offsets_, *member = d_members_, *zero = d_zeros_;
    const c64* factor = d_factors_;
    if (nz > 0)
      parallel_for(dev_, static_cast<i64>(nz) * ncomp, [=] __device__(i64 i) {
        x[(i / nz) * ng + zero[i % nz]] = c64{0.0, 0.0};
      });
    // an orbit's members are written by its own thread only: in place
    parallel_for(dev_, static_cast<i64>(no) * ncomp, [=] __device__(i64 i) {
      const i64 c0 = (i / no) * ng;
      const int lo = offset[i % no], hi = offset[i % no + 1];
      double re = 0.0, im = 0.0;
      for (int j = lo; j < hi; ++j) {
        const c64 f = x[c0 + member[j]], p = factor[j];
        re += f.re * p.re - f.im * p.im;
        im += f.re * p.im + f.im * p.re;
      }
      const double inv = 1.0 / (hi - lo);
      re *= inv;
      im *= inv;
      for (int j = lo; j < hi; ++j) {
        const c64 p = factor[j];  // times the conjugate phase
        x[c0 + member[j]] = c64{re * p.re + im * p.im, im * p.re - re * p.im};
      }
    });
    return;
  }
  const int n1 = dims_[0], n2 = dims_[1], n3 = dims_[2];
  const i32* box = d_box_to_sphere_;
  const i32* miller = d_miller_;
  const i32* rec = d_recip_;
  const double* t = d_t_;
  ArenaScope scope(dev_.arena());
  c64* tmp = dev_.arena().alloc<c64>(static_cast<i64>(ncomp) * ng);
  dev_.copy(tmp, x, static_cast<std::size_t>(ncomp) * ng * sizeof(c64));
  const double inv_n = 1.0 / nops;
  parallel_for(dev_, static_cast<i64>(ncomp) * ng, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % ng);
    const i64 c0 = i - g;
    const int m0 = miller[3 * g], m1 = miller[3 * g + 1], m2 = miller[3 * g + 2];
    double re = 0.0, im = 0.0;
    for (int o = 0; o < nops; ++o) {
      const i32* r = rec + 9 * o;
      // source Miller index W^-T m' and its phase
      const int s0 = r[0] * m0 + r[1] * m1 + r[2] * m2;
      const int s1 = r[3] * m0 + r[4] * m1 + r[5] * m2;
      const int s2 = r[6] * m0 + r[7] * m1 + r[8] * m2;
      const int i0 = ((s0 % n1) + n1) % n1, i1 = ((s1 % n2) + n2) % n2, i2 = ((s2 % n3) + n3) % n3;
      const i32 j = box[(static_cast<i64>(i0) * n2 + i1) * n3 + i2];
      if (j < 0) continue;
      const double ph = 2.0 * 3.14159265358979323846 * (s0 * t[3 * o] + s1 * t[3 * o + 1] + s2 * t[3 * o + 2]);
      double sn, cs;
      sincos(ph, &sn, &cs);
      const c64 f = tmp[c0 + j];
      re += f.re * cs - f.im * sn;
      im += f.re * sn + f.im * cs;
    }
    x[i] = c64{re * inv_n, im * inv_n};
  });
  dev_.sync();  // tmp is scratch
}

}  // namespace ldft
