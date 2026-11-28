#include "operators/symmetrizer.hpp"

#include <unordered_map>
#include <vector>

#include "core/parallel_for.cuh"

namespace ldft {
namespace {

inline std::uint64_t key_of(int a, int b, int c) {
  const std::uint64_t o = 1u << 20;
  return ((static_cast<std::uint64_t>(a + o)) << 42) | ((static_cast<std::uint64_t>(b + o)) << 21) |
         static_cast<std::uint64_t>(c + o);
}

}  // namespace

DensitySymmetrizer::DensitySymmetrizer(Device& dev, const PwBasis& basis, const Symmetry& sym)
    : dev_(dev), nops_(sym.nops()), ng_(basis.ng()) {
  if (trivial()) return;
  const GSphere& s = basis.rho_sphere();
  std::unordered_map<std::uint64_t, i32> index;
  index.reserve(static_cast<std::size_t>(ng_) * 2);
  for (int g = 0; g < ng_; ++g) index[key_of(s.miller[3 * g], s.miller[3 * g + 1], s.miller[3 * g + 2])] = g;
  std::vector<i32> src(static_cast<std::size_t>(nops_) * ng_);
  std::vector<double> t(static_cast<std::size_t>(nops_) * 3);
  for (int o = 0; o < nops_; ++o) {
    const auto r = sym.recip(o);
    for (int a = 0; a < 3; ++a) t[3 * o + a] = sym.op(o).t[a];
    for (int g = 0; g < ng_; ++g) {
      const int* m = &s.miller[3 * g];
      const int v[3] = {r[0][0] * m[0] + r[0][1] * m[1] + r[0][2] * m[2], r[1][0] * m[0] + r[1][1] * m[1] + r[1][2] * m[2],
                        r[2][0] * m[0] + r[2][1] * m[1] + r[2][2] * m[2]};
      const auto it = index.find(key_of(v[0], v[1], v[2]));
      LDFT_REQUIRE(it != index.end(), "a symmetry operation maps a G-vector out of the density sphere "
                                      "(symmetry cannot be combined with a strained reference basis)");
      src[static_cast<std::size_t>(o) * ng_ + g] = it->second;
    }
  }
  Arena& ar = dev.arena();
  d_src_ = ar.alloc<i32>(src.size());
  d_miller_ = ar.alloc<i32>(static_cast<i64>(ng_) * 3);
  d_t_ = ar.alloc<double>(t.size());
  dev.upload(d_src_, src.data(), src.size() * sizeof(i32));
  dev.upload(d_miller_, s.miller.data(), s.miller.size() * sizeof(i32));
  dev.upload(d_t_, t.data(), t.size() * sizeof(double));
}

void DensitySymmetrizer::apply(c64* x, int ncomp) {
  if (trivial()) return;
  const int nops = nops_, ng = ng_;
  const i32* src = d_src_;
  const i32* miller = d_miller_;
  const double* t = d_t_;
  ArenaScope scope(dev_.arena());
  c64* tmp = dev_.arena().alloc<c64>(static_cast<i64>(ncomp) * ng);
  dev_.copy(tmp, x, static_cast<std::size_t>(ncomp) * ng * sizeof(c64));
  const double inv_n = 1.0 / nops;
  parallel_for(dev_, static_cast<i64>(ncomp) * ng, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % ng);
    const i64 c0 = i - g;
    double re = 0.0, im = 0.0;
    for (int o = 0; o < nops; ++o) {
      const i32 j = src[static_cast<i64>(o) * ng + g];
      const double ph = 2.0 * 3.14159265358979323846 *
                        (miller[3 * j] * t[3 * o] + miller[3 * j + 1] * t[3 * o + 1] + miller[3 * j + 2] * t[3 * o + 2]);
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
