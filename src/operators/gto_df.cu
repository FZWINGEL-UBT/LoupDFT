// Layer 3 (operators): density-fitted J and K over a Gaussian basis (gto_df.hpp).
#include "operators/gto_df.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/gto_rys.hpp"

namespace ldft::gto {
namespace {

int ncart(int l) { return (l + 1) * (l + 2) / 2; }

// LOUPDFT_GTO_PROFILE=1: synchronised wall time per phase, printed to stderr when the scope ends.
class PhaseTimer {
 public:
  PhaseTimer(const Device& dev, const char* what) : dev_(dev), what_(what) {
    const char* e = std::getenv("LOUPDFT_GTO_PROFILE");
    on_ = e && *e && *e != '0';
    if (on_) {
      dev_.sync();
      last_ = std::chrono::steady_clock::now();
    }
  }
  void mark(const char* phase) {
    if (!on_) return;
    dev_.sync();
    const auto now = std::chrono::steady_clock::now();
    t_[phase] += std::chrono::duration<double>(now - last_).count();
    last_ = now;
  }
  ~PhaseTimer() {
    if (!on_) return;
    std::fprintf(stderr, "[gto %s]", what_);
    for (const auto& kv : t_) std::fprintf(stderr, " %s %.3f", kv.first.c_str(), kv.second);
    std::fprintf(stderr, "\n");
  }

 private:
  const Device& dev_;
  const char* what_;
  bool on_ = false;
  std::chrono::steady_clock::time_point last_;
  std::map<std::string, double> t_;
};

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
  // shells in function order: 2l + 1 spherical functions each (all Cartesian ones in a Cartesian basis)
  const bool cart = d.nsph == d.ncart;
  std::vector<int> st, cn;
  for (const Shell& s : h.shells) {
    const int np = cart ? ncart(s.l) : 2 * s.l + 1;
    for (int j = 0; j < np; ++j) {
      st.push_back(s.cart);
      cn.push_back(ncart(s.l));
    }
  }
  LDFT_REQUIRE(static_cast<int>(st.size()) == d.nsph,
               "gto: " << st.size() << " spherical functions in the shells, " << d.nsph << " in cart2sph");
  d.sph_start = ar.alloc<int>(d.nsph);
  d.sph_cnt = ar.alloc<int>(d.nsph);
  dev_.upload(d.sph_start, st.data(), st.size() * sizeof(int));
  dev_.upload(d.sph_cnt, cn.data(), cn.size() * sizeof(int));
  return d;
}

void GtoDf::sph_axis(const DevBasis& b, int j0, int nj, int cbase, i64 na, i64 nouter, const double* in, i64 is_j,
                     i64 is_o, double* out, i64 os_j, i64 os_o) {
  const int* st = b.sph_start;
  const int* cn = b.sph_cnt;
  const double* t = b.c2s;
  const i64 ldc = b.ncart;
  parallel_for(dev_, na * nj * nouter, [=] __device__(i64 i) {
    const i64 a = i % na, j = (i / na) % nj, o = i / (na * nj);
    const i64 jj = j0 + j;
    const int s = st[jj], n = cn[jj];
    const double* col = t + jj * ldc + s;
    const double* src = in + a + (s - cbase) * is_j + o * is_o;
    double acc = 0.0;
    for (int k = 0; k < n; ++k) acc += col[k] * src[k * is_j];
    out[a + j * os_j + o * os_o] = acc;
  });
}

void GtoDf::orb_to_sph(const double* cart, double* tmp, double* out, int cb) {
  const i64 nco = orb_.ncart, ns = orb_.nsph;
  // columns (second index) first: tmp[mu + nco (n + ns c)], then rows: out[m + ns (n + ns c)]
  sph_axis(orb_, 0, static_cast<int>(ns), 0, nco, cb, cart, nco, nco * nco, tmp, nco, nco * ns);
  sph_axis(orb_, 0, static_cast<int>(ns), 0, 1, ns * cb, tmp, 1, nco, out, 1, ns);
}

GtoDf::GtoDf(Device& dev, HostBasis orb, HostBasis aux) : dev_(dev), orb_h_(std::move(orb)), aux_h_(std::move(aux)) {
  for (const Shell& s : orb_h_.shells) LDFT_REQUIRE(2 * s.l + 1 <= kMaxLPair, "gto: orbital l " << s.l);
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
  if (!w_) w_ = ar.alloc<double>(static_cast<i64>(nau) * nau);
  dev_.upload(w_, w.data(), w.size() * sizeof(double));  // row-major W = column-major W^T
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "build");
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
        for (int b = 0; b <= a; ++b) tr.push_back({a, b, orb_.nshell + c});
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    // x[c][b][a]: column-major nco x nco per auxiliary function c (local index)
    const i64 sxc = static_cast<i64>(nco) * nco;
    pt.mark("setup");
    coulomb_3c(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), x - c0 * sxc, 1,
               nco, sxc, true);
    pt.mark("int3c");
    orb_to_sph(x, y, z, cb);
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
    // into B's layout m + P nao + n nao naux, per auxiliary shell
    sph_axis(aux_, p0, p1 - p0, c0, ns, ns, z, nn, ns, b_ + static_cast<i64>(p0) * ns, ns,
             static_cast<i64>(ns) * nau);
    pt.mark("to_sph");
    s0 = s1;
  }
  // B <- B_raw W^T for each n (an nao x naux block), in chunks of n
  const i64 blk = static_cast<i64>(ns) * nau;
  const i64 room2 = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  const int nb = static_cast<int>(std::min<i64>(ns, std::max<i64>(1, room2 / blk)));
  double* t = ar.alloc<double>(nb * blk);
  for (int n0 = 0; n0 < ns; n0 += nb) {
    const int m = std::min(nb, ns - n0);
    gemm_batched(dev_, 'N', 'N', ns, nau, nau, 1.0, b_ + n0 * blk, ns, blk, w_, nau, 0, 0.0, t, ns, blk, m);
    dev_.copy(b_ + n0 * blk, t, m * blk * sizeof(double));
  }
  pt.mark("fit_W");
}

void GtoDf::fit_coeffs(const double* d, double* c) {
  ArenaScope sc(dev_.arena());
  const int ns = orb_.nsph, nau = aux_.nsph;
  const i64 blk = static_cast<i64>(ns) * nau;
  double* t = dev_.arena().alloc<double>(blk);
  double* one = dev_.arena().alloc<double>(ns);
  parallel_for(dev_, ns, [=] __device__(i64 i) { one[i] = 1.0; });
  // t[P][n] = sum_m B[m, P, n] d[m, n], then c = t 1
  gemm_batched(dev_, 'T', 'N', nau, 1, ns, 1.0, b_, ns, blk, d, ns, ns, 0.0, t, nau, nau, ns);
  gemm(dev_, 'N', 'N', nau, 1, ns, 1.0, t, nau, one, ns, 0.0, c, nau);
}

void GtoDf::coulomb(const double* d, double* j) {
  ArenaScope sc(dev_.arena());
  const int ns = orb_.nsph, nau = aux_.nsph;
  double* c = dev_.arena().alloc<double>(nau);
  fit_coeffs(d, c);
  // j[:, n] = B[:, :, n] c
  gemm_batched(dev_, 'N', 'N', ns, 1, nau, 1.0, b_, ns, static_cast<i64>(ns) * nau, c, nau, 0, 0.0, j, ns, ns, ns);
}

void GtoDf::exchange(const double* x, const double* y, int ncol, double* k) {
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = aux_.nsph;
  const i64 blk = static_cast<i64>(ns) * nau;  // one column of B X
  const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, room / (2 * blk))));
  double* bx = ar.alloc<double>(blk * cc);
  double* by = (x == y) ? bx : ar.alloc<double>(blk * cc);
  for (int i0 = 0; i0 < ncol; i0 += cc) {
    const int nc = std::min(cc, ncol - i0);
    // (B X)[m + P nao, i] for all P at once; as an nao x (naux nc) matrix its columns are (P, i)
    gemm(dev_, 'N', 'N', static_cast<int>(blk), nc, ns, 1.0, b_, static_cast<int>(blk), x + static_cast<i64>(i0) * ns,
         ns, 0.0, bx, static_cast<int>(blk));
    if (y != x)
      gemm(dev_, 'N', 'N', static_cast<int>(blk), nc, ns, 1.0, b_, static_cast<int>(blk),
           y + static_cast<i64>(i0) * ns, ns, 0.0, by, static_cast<int>(blk));
    gemm(dev_, 'N', 'T', ns, ns, nau * nc, 1.0, bx, ns, by, ns, 1.0, k, ns);
  }
}

void GtoDf::reserve_exchange_right(int ncol) {
  if (by_) return;
  by_ = dev_.arena().alloc<double>(static_cast<i64>(orb_.nsph) * aux_.nsph * ncol);
  by_cap_ = ncol;
}

void GtoDf::set_exchange_right(const double* y, int ncol) {
  const int ns = orb_.nsph, nau = aux_.nsph;
  const i64 blk = static_cast<i64>(ns) * nau;
  reserve_exchange_right(ncol);
  LDFT_REQUIRE(ncol <= by_cap_, "gto: exchange_right factor of " << ncol << " columns, room for " << by_cap_);
  by_cols_ = ncol;
  gemm(dev_, 'N', 'N', static_cast<int>(blk), ncol, ns, 1.0, b_, static_cast<int>(blk), y, ns, 0.0, by_,
       static_cast<int>(blk));
}

void GtoDf::exchange_right(const double* x, int nset, double* k, bool anti) {
  LDFT_REQUIRE(by_ && by_cols_ > 0, "gto: exchange_right without set_exchange_right");
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int ns = orb_.nsph, nau = aux_.nsph, nc = by_cols_;
  const i64 blk = static_cast<i64>(ns) * nau, nn = static_cast<i64>(ns) * ns;
  const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  const int sb = static_cast<int>(std::min<i64>(nset, std::max<i64>(1, room / (blk * nc))));
  double* bx = ar.alloc<double>(blk * nc * sb);
  for (int s0 = 0; s0 < nset; s0 += sb) {
    const int m = std::min(sb, nset - s0);
    gemm(dev_, 'N', 'N', static_cast<int>(blk), nc * m, ns, 1.0, b_, static_cast<int>(blk),
         x + static_cast<i64>(s0) * nc * ns, ns, 0.0, bx, static_cast<int>(blk));
    for (int s = 0; s < m; ++s)
      gemm(dev_, 'N', 'T', ns, ns, nau * nc, 1.0, bx + s * blk * nc, ns, by_, ns, 0.0, k + (s0 + s) * nn, ns);
  }
  if (!anti) return;
  double* kk = k;
  parallel_for(dev_, nset * nn, [=] __device__(i64 i) {
    const i64 b = i / nn, j = i % nn, r = j % ns, q = j / ns;
    if (r >= q) return;
    const i64 t = b * nn + q + r * ns;
    const double a = kk[i], c = kk[t];
    kk[i] = a - c;
    kk[t] = c - a;
  });
  parallel_for(dev_, nset * static_cast<i64>(ns), [=] __device__(i64 i) {
    const i64 b = i / ns, r = i % ns;
    kk[b * nn + r + r * ns] = 0.0;
  });
}

void GtoDf::giao_jk(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj,
                    double* vk) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "giao_jk");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns, sbc = static_cast<i64>(ns) * nocc;
  // c_fit = M^-1 (P|D) = W (B^T vec D);  BC'_P = sum_R W_PR B_R Co
  double* cw = ar.alloc<double>(nau);
  double* cfit = ar.alloc<double>(nau);
  fit_coeffs(d, cw);
  gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, w_, nau, cw, nau, 0.0, cfit, nau);
  double* bcp = ar.alloc<double>(sbc * nau);  // [m][o][P]
  {
    ArenaScope s2(ar);
    const i64 blk = static_cast<i64>(ns) * nau;
    double* bc = ar.alloc<double>(blk * nocc);   // (B_R Co)[m, R, o]
    double* bw = ar.alloc<double>(blk * nocc);   // sum_R W_PR (B_R Co)[m, P, o]
    gemm(dev_, 'N', 'N', static_cast<int>(blk), nocc, ns, 1.0, b_, static_cast<int>(blk), co, ns, 0.0, bc,
         static_cast<int>(blk));
    gemm_batched(dev_, 'N', 'N', ns, nau, nau, 1.0, bc, ns, blk, w_, nau, 0, 0.0, bw, ns, blk, nocc);
    const double* bwc = bw;
    double* out = bcp;
    parallel_for(dev_, blk * nocc, [=] __device__(i64 i) {  // i = m + o ns + P ns nocc
      const i64 m = i % ns, o = (i / ns) % nocc, P = i / (static_cast<i64>(ns) * nocc);
      out[i] = bwc[m + P * ns + o * blk];
    });
  }
  pt.mark("bcp");
  double* rn = ar.alloc<double>(3LL * ns);
  dev_.upload(rn, centres.data(), 3LL * ns * sizeof(double));
  dev_.zero(vj, 3 * nn * sizeof(double));
  dev_.zero(vk, 3 * nn * sizeof(double));
  // auxiliary blocks
  const std::size_t room = ar.capacity() - ar.used();
  const double per_c = 8.0 * (4.0 * nco * nco + static_cast<double>(nco) * ns + 6.0 * nn + sbc);
  const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * room / per_c)));
  double* x = ar.alloc<double>(4LL * nco * nco * cmax);  // Cartesian (mn|P), (m r_d n|P)
  double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);    // transform temporary
  double* z = ar.alloc<double>(nn * cmax);                            // (m n|P) spherical orbitals
  double* r = ar.alloc<double>(3 * nn * cmax);                        // (m r_d n|P)
  double* g = ar.alloc<double>(nn * cmax);                            // (g_x m n|P), then spherical aux
  double* gs = ar.alloc<double>(nn * cmax);
  double* gc = ar.alloc<double>(sbc * cmax);
  const int nraw = orb_.nshell;
  Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(nraw) * (nraw + 1) / 2 * std::max(1, aux_.nshell));
  std::vector<Triple> tr;
  auto to_sph = [&](const double* cart, double* out, int cb) { orb_to_sph(cart, t, out, cb); };
  int s0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0;
    while (s1 < aux_.nshell && cb + ncart(aux_h_.shells[s1].l) <= cmax) cb += ncart(aux_h_.shells[s1++].l);
    LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (GIAO)");
    const i64 sxc = static_cast<i64>(nco) * nco;
    tr.clear();
    for (int c = s0; c < s1; ++c)
      for (int a = 0; a < nraw; ++a)
        for (int b = 0; b <= a; ++b) tr.push_back({a, b, orb_.nshell + c});
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    pt.mark("setup");
    const i64 sblk = sxc * cmax;
    double* const outs[4] = {x - c0 * sxc, x + sblk - c0 * sxc, x + 2 * sblk - c0 * sxc, x + 3 * sblk - c0 * sxc};
    coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), outs, 1, nco, sxc,
                 true);
    pt.mark("int3c");
    to_sph(x, z, cb);
    for (int dd = 0; dd < 3; ++dd) to_sph(x + (dd + 1) * sblk, r + static_cast<i64>(dd) * nn * cmax, cb);
    int p0 = 0, p1 = 0;
    for (int s = 0; s < s1; ++s) {
      const int np = 2 * aux_h_.shells[s].l + 1;
      if (s < s0) p0 += np;
      p1 += np;
    }
    if (aux_.nsph == aux_.ncart) {
      p0 = c0;
      p1 = c0 + cb;
    }
    const int pb = p1 - p0;
    pt.mark("r_to_sph");
    for (int xx = 0; xx < 3; ++xx) {
      const int y = (xx + 1) % 3, zc = (xx + 2) % 3;
      const double* ry = r + static_cast<i64>(y) * nn * cmax;
      const double* rz = r + static_cast<i64>(zc) * nn * cmax;
      const double* R = rn;
      double* gg = g;
      parallel_for(dev_, nn * cb, [=] __device__(i64 i) {
        const i64 j = i % nn, mu = j % ns, nu = j / ns;
        const double dy = R[3 * mu + y] - R[3 * nu + y], dz = R[3 * mu + zc] - R[3 * nu + zc];
        gg[i] = -0.5 * (dy * rz[i] - dz * ry[i]);
      });
      sph_axis(aux_, p0, pb, c0, nn, 1, g, nn, 0, gs, nn, 0);
      gemm(dev_, 'N', 'N', static_cast<int>(nn), 1, pb, 1.0, gs, static_cast<int>(nn), cfit + p0, pb, 1.0,
           vj + static_cast<i64>(xx) * nn, static_cast<int>(nn));
      gemm_batched(dev_, 'N', 'N', ns, nocc, ns, 1.0, gs, ns, nn, co, ns, 0, 0.0, gc, ns, sbc, pb);
      gemm(dev_, 'N', 'T', ns, ns, nocc * pb, 2.0, gc, ns, bcp + static_cast<i64>(p0) * sbc, ns, 1.0,
           vk + static_cast<i64>(xx) * nn, ns);
    }
    pt.mark("contract");
    s0 = s1;
  }
  // vk - vk^T
  double* tmp = ar.alloc<double>(3 * nn);
  dev_.copy(tmp, vk, 3 * nn * sizeof(double));
  const double* tp = tmp;
  parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
    const i64 k = i / nn, j = i % nn, a = j % ns, b = j / ns;
    vk[i] = tp[i] - tp[k * nn + a * ns + b];
  });
}

}  // namespace ldft::gto
