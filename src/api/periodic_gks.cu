#include "api/periodic_gks.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "api/system.hpp"
#include "api/tenxc_local.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "operators/periodic_exchange.hpp"

namespace ldft {
namespace {

// Keep the plane-wave basis and the small matrices in their native column-major layouts. The
// Gamma coefficients already carry sqrt(2); only products involving waves use a real inner product.
struct Space {
  int nk, n, no, npw;
  bool real;
  i64 sw, sf;  // strides between k points, in complex elements

  Space(System& s, int nocc)
      : nk(s.basis->nk()), n(s.nbands), no(nocc), npw((s.gamma_real ? s.basis_g : s.basis)->npw_pad()),
        real(s.gamma_real), sw(i64(n) * npw), sf(i64(n) * n) {}

  void project(Device& dev, const c64* q, const c64* hpsi, c64* y) const {
    wave_gemm(dev, real, 'C', 'N', n, n, npw, c64{1, 0}, q, npw, sw, hpsi, npw, sw, c64{0, 0}, y, n, sf, nk);
  }

  void rotate(Device& dev, const c64* q, const c64* u, c64* psi) const {
    wave_gemm(dev, real, 'N', 'N', npw, n, n, c64{1, 0}, q, npw, sw, u, n, sf, c64{0, 0}, psi, npw, sw, nk);
  }
};

// Max-k Frobenius norms; do not let an invalid channel disappear in a max operation.
template <class F>
double max_norm(Device& dev, int nk, i64 size, F f) {
  ArenaScope scope(dev.arena());
  double* sums = dev.arena().alloc<double>(nk);
  reduce_rows_tiled_k<1>(dev, nk, size, [=] __device__(i64 k, i64 i, double* acc) { acc[0] += norm2(f(k, i)); }, sums);
  std::vector<double> host(nk);
  dev.download(host.data(), sums, nk * sizeof(double));
  double peak = 0.;
  for (double v : host) {
    LDFT_REQUIRE(std::isfinite(v), "TenXC GKS: nonfinite orbital matrix");
    peak = std::max(peak, v);
  }
  return std::sqrt(peak);
}

void check_gram(Device& dev, Space b, const c64* psi, c64* work) {
  b.project(dev, psi, psi, work);
  const double err = max_norm(dev, b.nk, b.sf, [=] __device__(i64 k, i64 i) {
    return work[k * b.sf + i] - c64{double(i % (b.n + 1) == 0), 0.};
  });
  LDFT_REQUIRE(err <= 1.e-8, "TenXC GKS: nonorthonormal retained band space (Gram error " << err << ")");
}

// Check the actual projected action, not the Hermitian matrix the eigensolver implicitly makes
// from its upper triangle. Round both triangles to the same Hermitian part before a Ritz solve.
void check_fock(Device& dev, Space b, c64* f) {
  const double err = max_norm(dev, b.nk, b.sf, [=] __device__(i64 k, i64 i) {
    return f[k * b.sf + i] - conj(f[k * b.sf + (i % b.n) * b.n + i / b.n]);
  });
  LDFT_REQUIRE(err <= 1.e-8, "TenXC GKS: non-Hermitian projected Fock (error " << err << ")");
  parallel_for(dev, b.nk * b.sf, [=] __device__(i64 i) {
    const i64 j = i / b.sf * b.sf + (i % b.n) * b.n + i % b.sf / b.n;
    if (i <= j) {
      const c64 a = (f[i] + conj(f[j])) * .5;
      f[i] = a;
      f[j] = conj(a);
    }
  });
}

}  // namespace

GksPulay::GksPulay(Arena& arena, i64 size, int capacity)
    : size_(size), capacity_(capacity), values_(arena.alloc<c64>(capacity * size)),
      errors_(arena.alloc<c64>(capacity * size)) {}

// Pulay DIIS (J. Comput. Chem. 3, 556, 1982). Minimise ||r_last + sum c_j (r_j - r_last)||.
// Restart on a rank-deficient difference Gram.
GksPulay::Weights GksPulay::weights(int last) {
  Weights w;
  w.c[last] = 1.;
  if (used_ == 1) return w;
  const int n = used_ - 1;
  int idx[history];
  for (int i = 0; i < n; ++i) idx[i] = (last + 1 + i) % used_;
  double a[history][history];
  double scale = 0.;
  for (int i = 0; i < n; ++i) {
    const int p = idx[i];
    a[i][n] = gram_[last][last] - gram_[p][last];
    for (int j = 0; j < n; ++j)
      a[i][j] = gram_[p][idx[j]] - gram_[last][idx[j]] + a[i][n];
    scale = std::max(scale, a[i][i]);
  }
  for (int i = 0; i < n; ++i) {
    if (!(a[i][i] > 1.e-13 * scale)) {
      reset();
      return w;
    }
    for (int j = i + 1; j < n; ++j) {
      const double t = a[j][i] / a[i][i];
      for (int p = i + 1; p <= n; ++p) a[j][p] -= t * a[i][p];
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    double t = a[i][n];
    for (int j = i + 1; j < n; ++j) t -= a[i][j] * w.c[idx[j]];
    w.c[idx[i]] = t / a[i][i];
    w.c[last] -= w.c[idx[i]];
  }
  return w;
}

bool GksPulay::mix(Device& dev, c64* out) {
  const int last = next_;
  next_ = (next_ + 1) % capacity_;
  const int count = used_ = std::min(capacity_, used_ + 1);
  const i64 size = size_;
  const c64 *values = values_, *errors = errors_, *r = errors + last * size;
  const auto dots = reduce_sum<history>(dev, size, [=] __device__(i64 i, double* acc) {
    for (int j = 0; j < count; ++j) acc[j] += conj_mul(r[i], errors[j * size + i]).re;
  });
  for (int j = 0; j < count; ++j) gram_[last][j] = gram_[j][last] = dots[j];
  const Weights w = weights(last);
  parallel_for(dev, size, [=] __device__(i64 i) {
    c64 a{};
    for (int j = 0; j < count; ++j) a += values[j * size + i] * w.c[j];
    out[i] = a;
  });
  return used_ > 1;
}

namespace {

// Fock and commutator in the fixed parent basis. Y = Q^H H psi, U = Q^H psi.
// FP = Y_occ U_occ^H, so [F,P] = FP - (FP)^H.
void mix_fock(Device& dev, Space b, GksPulay& pulay, const c64* y, c64* u, double* eps) {
  c64* r = pulay.error();
  gemm_batched(dev, 'N', 'C', b.n, b.n, b.n, c64{1, 0}, y, b.n, b.sf, u, b.n, b.sf,
               c64{0, 0}, pulay.value(), b.n, b.sf, b.nk);
  gemm_batched(dev, 'N', 'C', b.n, b.n, b.no, c64{1, 0}, y, b.n, b.sf, u, b.n, b.sf,
               c64{0, 0}, r, b.n, b.sf, b.nk);
  parallel_for(dev, b.nk * b.sf, [=] __device__(i64 i) {
    const i64 j = i / b.sf * b.sf + i % b.n * b.n + i % b.sf / b.n;
    if (i <= j) {
      const c64 a = r[i] - conj(r[j]);
      r[i] = a;
      r[j] = -conj(a);
    }
  });
  pulay.mix(dev, u);
  heev_batched(dev, u, b.n, eps, b.nk, b.real);
}

// Diagonalise occupied and virtual blocks independently. This preserves the determinant even
// at finite iteration tolerance, and never uses eigenvalues of a DIIS extrapolate as band energies.
double canonicalize(Device& dev, Space b, const c64* f, c64* rotation, double* eps, std::vector<double>& energies) {
  ArenaScope scope(dev.arena());
  const int nv = b.n - b.no;
  const i64 count = i64(b.nk) * b.n;
  c64* block = dev.arena().alloc<c64>(i64(b.nk) * std::max(i64(b.no) * b.no, i64(nv) * nv));
  dev.zero(rotation, b.nk * b.sf * sizeof(c64));
  for (const int start : {0, b.no}) {
    const int m = start == 0 ? b.no : nv;
    const i64 mm = i64(m) * m;
    parallel_for(dev, b.nk * mm, [=] __device__(i64 i) {
      block[i] = f[i / mm * b.sf + (start + i % mm / m) * b.n + start + i % m];
    });
    heev_batched(dev, block, m, eps + i64(start) * b.nk, b.nk, b.real);
    parallel_for(dev, b.nk * mm, [=] __device__(i64 i) {
      rotation[i / mm * b.sf + (start + i % mm / m) * b.n + start + i % m] = block[i];
    });
  }
  std::vector<double> packed(count);
  dev.download(packed.data(), eps, count * sizeof(double));
  energies.resize(count);
  double homo = -std::numeric_limits<double>::infinity(), lumo = -homo;
  for (int k = 0; k < b.nk; ++k) {
    double* out = energies.data() + i64(k) * b.n;
    std::copy_n(packed.data() + i64(k) * b.no, b.no, out);
    std::copy_n(packed.data() + i64(b.nk) * b.no + i64(k) * nv, nv, out + b.no);
    for (int j = 0; j < b.n; ++j) LDFT_REQUIRE(std::isfinite(out[j]), "TenXC GKS: invalid band energy");
    homo = std::max(homo, out[b.no - 1]);
    lumo = std::min(lumo, out[b.no]);
  }
  return lumo - homo;
}

// Ren et al., Phys. Rev. B 88, 035120 (2013): semicanonical singles, without freezing any
// occupied bands. At a uniform twist the matrix elements can be complex. Occupancy is two.
double singles(Device& dev, Space b, const c64* f, const c64* rotation, const double* eps) {
  ArenaScope scope(dev.arena());
  const int no = b.no, nv = b.n - no;
  const i64 ov = i64(no) * nv;
  c64* tmp = dev.arena().alloc<c64>(b.nk * ov);
  c64* ia = dev.arena().alloc<c64>(b.nk * ov);
  gemm_batched(dev, 'C', 'N', no, nv, no, c64{1, 0}, rotation, b.n, b.sf, f + i64(no) * b.n, b.n, b.sf,
               c64{0, 0}, tmp, no, ov, b.nk);
  gemm_batched(dev, 'N', 'N', no, nv, nv, c64{1, 0}, tmp, no, ov, rotation + i64(no) * (b.n + 1), b.n, b.sf,
               c64{0, 0}, ia, no, ov, b.nk);
  const auto sum = reduce_sum<1>(dev, b.nk * ov, [=] __device__(i64 i, double* acc) {
    const i64 k = i / ov;
    acc[0] += norm2(ia[i]) / (eps[k * no + i % no] - eps[i64(b.nk) * no + k * nv + i % ov / no]);
  });
  return 2. * sum[0] / b.nk;
}

// For each k separately, split the full residual into orthogonal outside-space and occupied-
// virtual parts. Subtract the projection in wave space, not by cancellation of squared norms.
// All four diagnostics are invariant to separate occupied/virtual canonicalizations.
void measure(Device& dev, Space b, const c64* psi, const c64* hpsi, c64* f, c64* work, GksResult& r) {
  ArenaScope scope(dev.arena());
  b.project(dev, psi, hpsi, f);
  check_fock(dev, b, f);
  if (work != hpsi) dev.copy(work, hpsi, b.nk * b.sw * sizeof(c64));
  wave_gemm(dev, b.real, 'N', 'N', b.npw, b.n, b.n, c64{-1, 0}, psi, b.npw, b.sw, f, b.n, b.sf,
            c64{1, 0}, work, b.npw, b.sw, b.nk);
  double* sums = dev.arena().alloc<double>(3LL * b.nk);
  const int nv = b.n - b.no;
  reduce_rows_tiled_k<2>(dev, b.nk, b.sw, [=] __device__(i64 k, i64 i, double* acc) {
    acc[i >= i64(b.no) * b.npw] += norm2(work[k * b.sw + i]);
  }, sums);
  reduce_rows(dev, b.nk, i64(b.no) * nv, [=] __device__(i64 k, i64 i) {
    return norm2(f[k * b.sf + i / nv * b.n + b.no + i % nv]);
  }, sums + 2LL * b.nk);
  std::vector<double> host(3LL * b.nk);
  dev.download(host.data(), sums, host.size() * sizeof(double));
  r.residual = r.outside_residual = r.full_residual = r.virtual_residual = 0.;
  for (i64 k = 0; k < b.nk; ++k) {
    const double o = host[2 * k], v = host[2 * k + 1], ov = host[2LL * b.nk + k];
    LDFT_REQUIRE(std::isfinite(o + v + ov), "TenXC GKS: nonfinite orbital residual");
    r.residual = std::max(r.residual, std::sqrt(ov));
    r.outside_residual = std::max(r.outside_residual, std::sqrt(o));
    r.full_residual = std::max(r.full_residual, std::sqrt(o + ov));
    r.virtual_residual = std::max(r.virtual_residual, std::sqrt(v + ov));
  }
}

}  // namespace

void gks_check_basis(System& s, const c64* psi) {
  const Space b(s, 0);
  ArenaScope scope(s.dev->arena());
  check_gram(*s.dev, b, psi, s.dev->arena().alloc<c64>(b.nk * b.sf));
}

void gks_residuals(System& s, int nocc, const c64* psi, const c64* hpsi, GksResult& r, c64* work) {
  const Space b(s, nocc);
  Arena& a = s.dev->arena();
  ArenaScope scope(a);
  if (!work) work = a.alloc<c64>(b.nk * b.sw);
  measure(*s.dev, b, psi, hpsi, a.alloc<c64>(b.nk * b.sf), work, r);
}

ExxResult gks_apply(System& s, TenXcLocalOperator& op, const std::array<int, 3>& mesh, int nocc,
                    const c64* psi, c64* hpsi, bool target, GksResult& r, c64* kpsi) {
  const auto local = op.apply(psi, s.nbands, nocc, target, hpsi);
  WaveFft& wf = s.wfft_w ? *s.wfft_w : (s.gamma_real ? *s.wfft_g : *s.wfft);
  const Space b(s, nocc);
  if (kpsi) s.dev->zero(kpsi, b.nk * b.sw * sizeof(c64));
  const auto x = add_exchange(*s.dev, wf, *s.basis, psi, s.nbands, nocc, mesh, .42, target ? .5 : 0.,
                              s.params.rho_real_fft != 0, kpsi ? kpsi : hpsi);
  if (kpsi) parallel_for(*s.dev, b.nk * b.sw, [=] __device__(i64 i) { hpsi[i] += kpsi[i]; });
  r.e_one = local.e_one;
  r.e_hartree = local.e_hartree;
  r.e_ewald = local.e_ewald;
  r.e_x_sr_semilocal = local.e_x_sr_semilocal;
  r.e_c_sr_semilocal = local.e_c_sr_semilocal;
  r.e_x_lr = x.e_x_lr;
  r.e_x_sr = x.e_x_sr;
  const double common = r.e_one + r.e_hartree + r.e_ewald + r.e_x_lr + .5 * r.e_c_sr_semilocal;
  if (target) r.e_base = common + .5 * (r.e_x_sr + r.e_x_sr_semilocal);
  else r.e_scf = common + r.e_x_sr_semilocal;
  LDFT_REQUIRE(std::isfinite(target ? r.e_base : r.e_scf), "TenXC GKS: nonfinite energy");
  return x;
}

void gks_finish(System& s, TenXcLocalOperator& local, const std::array<int, 3>& mesh, int nocc,
                c64* psi, c64* hpsi, GksResult& r) {
  Device& dev = *s.dev;
  Arena& a = dev.arena();
  ArenaScope scope(a);
  const Space b(s, nocc);
  c64* f = a.alloc<c64>(b.nk * b.sf);
  c64* rotation = a.alloc<c64>(b.nk * b.sf);
  double* eps = a.alloc<double>(i64(b.nk) * b.n);
  check_gram(dev, b, psi, rotation);
  measure(dev, b, psi, hpsi, f, hpsi, r);
  r.gap = canonicalize(dev, b, f, rotation, eps, r.energies);
  LDFT_REQUIRE(r.gap > 2. * r.residual, "TenXC GKS: unresolved reference gap (" << r.gap << " Ha)");
  b.rotate(dev, psi, rotation, hpsi);
  dev.copy(psi, hpsi, b.nk * b.sw * sizeof(c64));
  check_gram(dev, b, psi, rotation);

  // The target does not replace the reference orbitals and gaps supplied to the response.
  gks_apply(s, local, mesh, nocc, psi, hpsi, true, r);
  b.project(dev, psi, hpsi, f);
  check_fock(dev, b, f);
  std::vector<double> target;
  const double gap = canonicalize(dev, b, f, rotation, eps, target);
  LDFT_REQUIRE(gap > 0., "TenXC GKS: nonpositive semicanonical target gap (" << gap << " Ha)");
  r.e_c_rse = singles(dev, b, f, rotation, eps);
  LDFT_REQUIRE(std::isfinite(r.e_c_rse), "TenXC GKS: nonfinite rSE");
}

GksResult periodic_gks(System& s, c64* psi, const std::array<int, 3>& mesh, int nocc, int max_iter,
                       double etol, double gtol) {
  LDFT_REQUIRE(max_iter > 0 && etol > 0. && std::isfinite(etol) && gtol > 0. && std::isfinite(gtol),
               "TenXC GKS: require positive iteration limit and finite positive tolerances");
  LDFT_REQUIRE(nocc > 0 && nocc < s.nbands, "TenXC GKS: need occupied and empty bands");
  Device& dev = *s.dev;
  Arena& a = dev.arena();
  ArenaScope scope(a);
  const Space b(s, nocc);
  const i64 size = b.nk * b.sf;
  const c64* q = s.davidson->psi();
  c64* hpsi = a.alloc<c64>(b.nk * b.sw);
  gks_check_basis(s, q);
  dev.copy(psi, q, b.nk * b.sw * sizeof(c64));
  TenXcLocalOperator local(s);
  GksResult r{};
  {
    ArenaScope history(a);
    c64* y = a.alloc<c64>(size);
    c64* u = a.alloc<c64>(size);
    c64* f = a.alloc<c64>(size);
    double* eps = a.alloc<double>(i64(b.nk) * b.n);
    parallel_for(dev, size, [=] __device__(i64 i) { u[i] = {double(i % b.sf % (b.n + 1) == 0), 0.}; });
    GksPulay pulay(a, size);
    for (int it = 1;; ++it) {
      const double previous = r.e_scf;
      gks_apply(s, local, mesh, nocc, psi, hpsi, false, r);
      b.project(dev, q, hpsi, y);
      gemm_batched(dev, 'C', 'N', b.n, b.n, b.n, c64{1, 0}, u, b.n, b.sf, y, b.n, b.sf,
                   c64{0, 0}, f, b.n, b.sf, b.nk);
      check_fock(dev, b, f);
      const int nv = b.n - nocc;
      r.residual = max_norm(dev, b.nk, i64(nocc) * nv, [=] __device__(i64 k, i64 i) {
        return f[k * b.sf + i / nv * b.n + nocc + i % nv];
      });
      r.iterations = it;
      r.last_de = r.e_scf - previous;
      if (it > 1 && std::abs(r.last_de) <= etol && r.residual <= gtol) break;
      LDFT_REQUIRE(it < max_iter, "TenXC GKS did not converge in " << it << " iterations (dE " << r.last_de
                   << ", projected residual " << r.residual << " Ha)");
      mix_fock(dev, b, pulay, y, u, eps);
      b.rotate(dev, q, u, psi);
    }
  }
  gks_finish(s, local, mesh, nocc, psi, hpsi, r);
  LDFT_REQUIRE(r.residual <= gtol, "TenXC GKS: final projected residual exceeds tolerance");
  return r;
}

}  // namespace ldft
