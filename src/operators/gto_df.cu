// Layer 3 (operators): density-fitted J and K over a Gaussian basis (gto_df.hpp).
#include "operators/gto_df.hpp"

#include <algorithm>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/gto_rys.hpp"

namespace ldft::gto {
namespace {

int ncart(int l) { return (l + 1) * (l + 2) / 2; }

void gemm(const Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
          const double* b, int ldb, double beta, double* c, int ldc) {
  gemm_batched(dev, ta, tb, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

}  // namespace

GtoDf::DevBasis GtoDf::upload(HostBasis& h) {
  DevBasis d;
  d.nshell = static_cast<int>(h.shells.size());
  d.ncart = 0;
  for (Shell& s : h.shells) {
    s.cart = d.ncart;
    d.ncart += ncart(s.l);
  }
  d.nsph = h.nsph;
  LDFT_REQUIRE(static_cast<i64>(h.c2s.size()) == static_cast<i64>(d.ncart) * d.nsph,
               "gto: cart2sph of " << h.c2s.size() << " for " << d.ncart << " x " << d.nsph);
  std::vector<double> cm(h.c2s.size());
  for (int i = 0; i < d.ncart; ++i)
    for (int j = 0; j < d.nsph; ++j) cm[static_cast<i64>(j) * d.ncart + i] = h.c2s[static_cast<i64>(i) * d.nsph + j];
  auto& ar = dev_.arena();
  d.c2s = ar.alloc<double>(cm.size());
  dev_.upload(d.c2s, cm.data(), cm.size() * sizeof(double));
  return d;
}

GtoDf::GtoDf(Device& dev, HostBasis orb, HostBasis aux) : dev_(dev), orb_h_(std::move(orb)), aux_h_(std::move(aux)) {
  for (const Shell& s : orb_h_.shells) LDFT_REQUIRE(2 * s.l <= kMaxLPair, "gto: orbital l " << s.l);
  for (const Shell& s : aux_h_.shells) LDFT_REQUIRE(s.l <= kMaxLAux, "gto: auxiliary l " << s.l);
  orb_ = upload(orb_h_);
  aux_ = upload(aux_h_);
  // one device list: orbital shells, auxiliary shells, the unit shell; primitives likewise
  std::vector<Shell> all = orb_h_.shells;
  const int np_orb = static_cast<int>(orb_h_.exps.size());
  for (Shell s : aux_h_.shells) {
    s.prim += np_orb;
    all.push_back(s);
  }
  std::vector<double> e = orb_h_.exps, c = orb_h_.coefs;
  e.insert(e.end(), aux_h_.exps.begin(), aux_h_.exps.end());
  c.insert(c.end(), aux_h_.coefs.begin(), aux_h_.coefs.end());
  Shell unit{};
  unit.fac = 1.0;
  unit.l = 0;
  unit.nprim = 1;
  unit.prim = static_cast<int>(e.size());
  unit.cart = 0;
  all.push_back(unit);
  e.push_back(0.0);
  c.push_back(1.0);
  auto& ar = dev_.arena();
  Shell* d_all = ar.alloc<Shell>(all.size());
  dev_.upload(d_all, all.data(), all.size() * sizeof(Shell));
  double* d_e = ar.alloc<double>(e.size());
  double* d_c = ar.alloc<double>(c.size());
  dev_.upload(d_e, e.data(), e.size() * sizeof(double));
  dev_.upload(d_c, c.data(), c.size() * sizeof(double));
  orb_.shells = d_all;
  aux_.shells = d_all + orb_.nshell;
  unit_ = d_all + orb_.nshell + aux_.nshell;
  orb_.exps = aux_.exps = d_e;
  orb_.coefs = aux_.coefs = d_c;
  const std::vector<double> tab = build_rys_table();
  rys_ = ar.alloc<double>(tab.size());
  dev_.upload(rys_, tab.data(), tab.size() * sizeof(double));
}

std::vector<double> GtoDf::metric() {
  ArenaScope sc(dev_.arena());
  const int nc = aux_.ncart, ns = aux_.nsph, na = aux_.nshell, iu = orb_.nshell + na;
  std::vector<Triple> tr;
  for (int p = 0; p < na; ++p)
    for (int q = 0; q < na; ++q) tr.push_back({orb_.nshell + p, iu, orb_.nshell + q});
  Triple* d_tr = dev_.arena().alloc<Triple>(tr.size());
  dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
  double* m = dev_.arena().alloc<double>(static_cast<i64>(nc) * nc);
  coulomb_3c(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), m, nc, 0, 1);
  // spherical: T^T M T (column-major T, M symmetric)
  double* y = dev_.arena().alloc<double>(static_cast<i64>(nc) * ns);
  double* z = dev_.arena().alloc<double>(static_cast<i64>(ns) * ns);
  gemm(dev_, 'N', 'N', nc, ns, nc, 1.0, m, nc, aux_.c2s, nc, 0.0, y, nc);
  gemm(dev_, 'T', 'N', ns, ns, nc, 1.0, aux_.c2s, nc, y, nc, 0.0, z, ns);
  std::vector<double> out(static_cast<std::size_t>(ns) * ns);
  dev_.download(out.data(), z, out.size() * sizeof(double));
  return out;  // symmetric: row-major = column-major
}

void GtoDf::build(const std::vector<double>& w) {
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  LDFT_REQUIRE(static_cast<i64>(w.size()) == static_cast<i64>(nau) * nau, "gto: fitting matrix size");
  auto& ar = dev_.arena();
  if (!b_) b_ = ar.alloc<double>(nn * nau);
  ArenaScope sc(ar);
  // auxiliary shells in blocks of at most cmax Cartesian functions
  const std::size_t room = ar.capacity() - ar.used();
  const double per_c = 8.0 * (static_cast<double>(nco) * nco + static_cast<double>(nco) * ns + nn);
  const int cmax = static_cast<int>(std::min<double>(4096.0, std::max(1.0, 0.45 * room / per_c)));
  double* x = ar.alloc<double>(static_cast<i64>(nco) * nco * cmax);
  double* y = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
  double* z = ar.alloc<double>(nn * cmax);
  Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(orb_.nshell) * orb_.nshell * std::max(1, aux_.nshell));
  std::vector<Triple> tr;
  int s0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0;
    while (s1 < aux_.nshell && cb + ncart(aux_h_.shells[s1].l) <= cmax) cb += ncart(aux_h_.shells[s1++].l);
    LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell");
    tr.clear();
    for (int c = s0; c < s1; ++c)
      for (int a = 0; a < orb_.nshell; ++a)
        for (int b = 0; b < orb_.nshell; ++b) tr.push_back({a, b, orb_.nshell + c});
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    // x[c][b][a]: column-major nco x nco per auxiliary function c (local index)
    const i64 sxc = static_cast<i64>(nco) * nco;
    coulomb_3c(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), x - c0 * sxc, 1,
               nco, sxc);
    gemm_batched(dev_, 'N', 'N', nco, ns, nco, 1.0, x, nco, sxc, orb_.c2s, nco, 0, 0.0, y, nco,
                 static_cast<i64>(nco) * ns, cb);
    gemm_batched(dev_, 'T', 'N', ns, ns, nco, 1.0, orb_.c2s, nco, 0, y, nco, static_cast<i64>(nco) * ns, 0.0, z, ns,
                 nn, cb);
    // spherical auxiliary functions of these shells: columns p0 .. p1 of the auxiliary c2s
    int p0 = 0, p1 = 0;
    for (int s = 0; s < s1; ++s) {
      const int np = 2 * aux_h_.shells[s].l + 1;
      if (s < s0) p0 += np;
      p1 += np;
    }
    // cartesian aux functions may map to spherical ones only within their shell, so this block suffices
    // (Cartesian auxiliary bases: np = ncart, handled by the caller's c2s shape)
    if (aux_.nsph == aux_.ncart) {  // Cartesian auxiliary basis: identity-like c2s, columns = Cartesian
      p0 = c0;
      p1 = c0 + cb;
    }
    gemm(dev_, 'N', 'N', static_cast<int>(nn), p1 - p0, cb, 1.0, z, static_cast<int>(nn),
         aux_.c2s + static_cast<i64>(p0) * aux_.ncart + c0, aux_.ncart, 0.0, b_ + p0 * nn, static_cast<int>(nn));
    s0 = s1;
  }
  // B <- B_raw W^T, in row blocks (rows: the nao^2 index)
  double* d_w = ar.alloc<double>(static_cast<i64>(nau) * nau);
  dev_.upload(d_w, w.data(), w.size() * sizeof(double));  // row-major W = column-major W^T
  const i64 room2 = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  const int rb = static_cast<int>(std::min<i64>(nn, std::max<i64>(1, room2 / nau)));
  double* t = ar.alloc<double>(static_cast<i64>(rb) * nau);
  double* b = b_;
  for (i64 r0 = 0; r0 < nn; r0 += rb) {
    const int m = static_cast<int>(std::min<i64>(rb, nn - r0));
    gemm(dev_, 'N', 'N', m, nau, nau, 1.0, b + r0, static_cast<int>(nn), d_w, nau, 0.0, t, m);
    parallel_for(dev_, static_cast<i64>(m) * nau, [=] __device__(i64 i) {
      const i64 p = i / m, r = i % m;
      b[r0 + r + p * nn] = t[i];
    });
  }
}

void GtoDf::coulomb(const double* d, double* j) {
  ArenaScope sc(dev_.arena());
  const int nau = aux_.nsph;
  const int nn = orb_.nsph * orb_.nsph;
  double* c = dev_.arena().alloc<double>(nau);
  gemm(dev_, 'T', 'N', nau, 1, nn, 1.0, b_, nn, d, nn, 0.0, c, nau);
  gemm(dev_, 'N', 'N', nn, 1, nau, 1.0, b_, nn, c, nau, 0.0, j, nn);
}

void GtoDf::exchange(const double* x, const double* y, int ncol, double* k) {
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = aux_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns, per = static_cast<i64>(ns) * ncol;
  const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  const int pb = static_cast<int>(std::min<i64>(nau, std::max<i64>(1, room / (2 * per))));
  double* bx = ar.alloc<double>(per * pb);
  double* by = (x == y) ? bx : ar.alloc<double>(per * pb);
  for (int p0 = 0; p0 < nau; p0 += pb) {
    const int np = std::min(pb, nau - p0);
    gemm_batched(dev_, 'N', 'N', ns, ncol, ns, 1.0, b_ + p0 * nn, ns, nn, x, ns, 0, 0.0, bx, ns, per, np);
    if (y != x) gemm_batched(dev_, 'N', 'N', ns, ncol, ns, 1.0, b_ + p0 * nn, ns, nn, y, ns, 0, 0.0, by, ns, per, np);
    gemm(dev_, 'N', 'T', ns, ns, ncol * np, 1.0, bx, ns, by, ns, 1.0, k, ns);
  }
}

}  // namespace ldft::gto
