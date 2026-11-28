#include "operators/symmetrizer.hpp"

#include <vector>

#include "core/parallel_for.cuh"

namespace ldft {

DensitySymmetrizer::DensitySymmetrizer(Device& dev, const PwBasis& basis, const Symmetry& sym)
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
