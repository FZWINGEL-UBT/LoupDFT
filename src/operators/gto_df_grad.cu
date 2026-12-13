// Layer 3 (operators): nuclear gradient of the density-fitted J and K (gto_df.hpp: GtoDf::grad_jk).
//
// The energy of the fits for D = X X^T (X: nao x nocc, the occupation's square root folded in):
//   E = 1/2 d^T M^-1 d - hyb / 4 sum_ij sum_PQ (ij|P) (M^-1)_PQ (Q|ij),   d_P = sum_mn (P|mn) D_mn,
// (ij|P) = sum_mn X_mi X_nj (mn|P). With c = M^-1 d and Y^P_ij = sum_Q (M^-1)_PQ (Q|ij) its derivative is
//   dE = sum_mnP G_mn,P d(mn|P) - 1/2 sum_PQ L_PQ d(P|Q),
//   G_P = c_P D - hyb/2 X Y^P X^T,   L = c c^T - hyb/2 sum_ij Y^P_ij Y^Q_ij
// (RI-J: Weigend, Haeser, Patzelt, Ahlrichs, Chem. Phys. Lett. 294, 143 (1998); RI-K the same way, e.g.
// Weigend, Phys. Chem. Chem. Phys. 4, 4285 (2002)). M^-1 = W^T W with the fitting matrix of build() (the
// pseudo-inverse where build() dropped metric eigenvalues). With BC'_P = sum_R W_RP B_R X (giao_jk's
// intermediate; W_RP = (W^T)_PR), Y^P = X^T BC'_P and X Y^P X^T = D BC'_P X^T.
// (mn|P) depends on the centres of m, n and P; with X_d[m, n, P] = d/dR_m,d (mn|P) (coulomb_3c_ip, the
// derivative by the centre of the first function) and the symmetry of G, translational invariance gives
//   per orbital function m:     2 sum_nP G_mn,P X_d[m, n, P]
//   per auxiliary function P:  -2 sum_mn G_mn,P X_d[m, n, P] - sum_Q L_PQ d/dR_P,d (P|Q).
// The three-centre derivatives are streamed over blocks of auxiliary shells (Cartesian, then spherical as in
// build()); the same shell-pair list and primitive cut as the energy's integrals.
#include <algorithm>
#include <cmath>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "core/phase_timer.hpp"
#include "numerics/ozaki.hpp"
#include "operators/gto_df.hpp"

namespace ldft::gto {
namespace {

int ncart_l(int l) { return (l + 1) * (l + 2) / 2; }

void gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda, const double* b,
          int ldb, double beta, double* c, int ldc) {
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

}  // namespace

void GtoDf::grad_jk(const double* x, int ncol, double hyb, double* h_ao, double* h_aux) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "grad_jk");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph, nocc = ncol;
  const i64 nn = static_cast<i64>(ns) * ns, sbc = static_cast<i64>(ns) * nocc;
  const bool hk = hyb != 0.0;
  dev_.zero(h_ao, 3LL * ns * sizeof(double));
  dev_.zero(h_aux, 3LL * nau * sizeof(double));
  double* d = ar.alloc<double>(nn);
  gemm(dev_, 'N', 'T', ns, ns, nocc, 1.0, x, ns, x, ns, 0.0, d, ns);
  double* cw = ar.alloc<double>(nau);
  double* cfit = ar.alloc<double>(nau);
  fit_coeffs(d, cw);
  gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, w_, nau, cw, nau, 0.0, cfit, nau);
  struct Pinned {
    Device& dev;
    double* p = nullptr;
    ~Pinned() {
      if (p) {
        gpuStreamSynchronize(dev.stream());
        gpuFreeHost(p);
      }
    }
  } bch{dev_};
  double* bcp = (hk && !work_host_) ? ar.alloc<double>(sbc * nau) : nullptr;  // BC'_P: [m + o ns + P ns nocc]
  if (hk) {
    if (work_host_) {
      void* hp = nullptr;
      const std::size_t hb = static_cast<std::size_t>(sbc) * nau * sizeof(double);
      if (gpuMallocHost(&hp, hb) != gpuSuccess || !hp)
        throw std::runtime_error("gto: cannot pin " + std::to_string(hb / 1073741824.0) +
                                 " GiB of host memory for BC'");
      bch.p = static_cast<double*>(hp);
      const double room = static_cast<double>(ar.capacity() - ar.used());
      int oc = static_cast<int>(std::min<double>(nocc, std::max(1.0, 0.3 * room / (8.0 * ns * nau))));
      if (const char* e = std::getenv("LOUPDFT_GTO_OCHUNK")) oc = std::max(1, std::min(oc, std::atoi(e)));
      for (int o0 = 0; o0 < nocc; o0 += oc) {
        ArenaScope s2(ar);
        const int oq = std::min(oc, nocc - o0);
        double* a = ar.alloc<double>(static_cast<i64>(ns) * oq * nau);
        co_aux(x + static_cast<i64>(o0) * ns, oq, a);
        mul_w(a, static_cast<i64>(ns) * oq, false);
        LDFT_CUDA(gpuMemcpy2DAsync(bch.p + static_cast<i64>(o0) * ns, sbc * sizeof(double), a,
                                   static_cast<std::size_t>(ns) * oq * sizeof(double),
                                   static_cast<std::size_t>(ns) * oq * sizeof(double), nau, gpuMemcpyDeviceToHost,
                                   dev_.stream()));
      }
    } else if (direct_) {
      ArenaScope s2(ar);
      co_aux(x, nocc, bcp);
      mul_w(bcp, sbc, false);
    } else {
      ArenaScope s2(ar);
      double* u = ar.alloc<double>(static_cast<i64>(ns) * pblk_ * ns);
      double* bcb = ar.alloc<double>(sbc * pblk_);
      const int kcap = std::min(nau, std::max(pblk_, static_cast<int>(1024.0 * 1024 * 1024 / (8.0 * sbc)) / pblk_ * pblk_));
      double* bwb = ar.alloc<double>(sbc * kcap);
      int g0 = 0;
      for (int p0 = 0; p0 < nau; p0 += pblk_) {
        const int pb = std::min(pblk_, nau - p0), rows = ns * pb;
        unpack(p0, pb, u);
        gemm(dev_, 'N', 'N', rows, nocc, ns, 1.0, u, rows, x, ns, 0.0, bcb, rows);
        const double* bcc = bcb;
        double* bw = bwb + static_cast<i64>(p0 - g0) * sbc;
        const i64 rws = rows;
        parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
          const i64 m = i % ns, o = (i / ns) % nocc, r = i / sbc;
          bw[i] = bcc[m + r * ns + o * rws];
        });
        const int filled = p0 + pb - g0;
        if (p0 + pb == nau || filled + pblk_ > kcap) {
          gemm(dev_, 'N', 'T', static_cast<int>(sbc), nau, filled, 1.0, bwb, static_cast<int>(sbc),
               w_ + static_cast<i64>(g0) * nau, nau, g0 == 0 ? 0.0 : 1.0, bcp, static_cast<int>(sbc));
          g0 = p0 + pb;
        }
      }
    }
  }
  pt.mark("bcp");
  // L = c c^T - hyb/2 Y^T Y (Y: nocc^2 x naux)
  double* lam = ar.alloc<double>(static_cast<i64>(nau) * nau);
  gemm(dev_, 'N', 'T', nau, nau, 1, 1.0, cfit, nau, cfit, nau, 0.0, lam, nau);
  if (hk) {
    ArenaScope s2(ar);
    double* yall = ar.alloc<double>(static_cast<i64>(nocc) * nocc * nau);
    if (bch.p) {
      const int pb_max = std::max(1, std::min(nau, pblk_));
      double* btmp = ar.alloc<double>(sbc * pb_max);
      for (int p0 = 0; p0 < nau; p0 += pb_max) {
        const int pb = std::min(pb_max, nau - p0);
        LDFT_CUDA(gpuMemcpyAsync(btmp, bch.p + static_cast<i64>(p0) * sbc,
                                 static_cast<std::size_t>(sbc) * pb * sizeof(double), gpuMemcpyHostToDevice,
                                 dev_.stream()));
        gemm(dev_, 'T', 'N', nocc, nocc * pb, ns, 1.0, x, ns, btmp, ns, 0.0,
             yall + static_cast<i64>(p0) * nocc * nocc, nocc);
      }
    } else {
      gemm(dev_, 'T', 'N', nocc, nocc * nau, ns, 1.0, x, ns, bcp, ns, 0.0, yall, nocc);
    }
    gemm(dev_, 'T', 'N', nau, nau, nocc * nocc, -0.5 * hyb, yall, nocc * nocc, yall, nocc * nocc, 1.0, lam, nau);
  }
  pt.mark("lambda");
  // metric: Z_d[p + nau q] = d/dR_p,d (p|q) (spherical), h_aux -= sum_q L_pq Z_d[p, q]
  {
    ArenaScope s2(ar);
    const int nc = aux_.ncart, na = aux_.nshell, iu = orb_.nshell + na;
    std::vector<Triple> tr;
    tr.reserve(static_cast<std::size_t>(na) * na);
    for (int p = 0; p < na; ++p)
      for (int q = 0; q < na; ++q) tr.push_back({orb_.nshell + p, iu, orb_.nshell + q});
    Triple* d_tr = ar.alloc<Triple>(tr.size());
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    const i64 ncc = static_cast<i64>(nc) * nc, nq = static_cast<i64>(nau) * nau;
    double* m3 = ar.alloc<double>(3 * ncc);
    double* const outs[3] = {m3, m3 + ncc, m3 + 2 * ncc};
    coulomb_3c_ip(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), outs, 1, 0, nc,
                  false);
    double* y = ar.alloc<double>(static_cast<i64>(nc) * nau);
    double* z = ar.alloc<double>(3 * nq);
    for (int dd = 0; dd < 3; ++dd) {
      gemm(dev_, 'N', 'N', nc, nau, nc, 1.0, m3 + dd * ncc, nc, aux_.c2s, nc, 0.0, y, nc);
      gemm(dev_, 'T', 'N', nau, nau, nc, 1.0, aux_.c2s, nc, y, nc, 0.0, z + dd * nq, nau);
    }
    const double* zz = z;
    const double* ll = lam;
    double* ha = h_aux;
    parallel_for(dev_, 3LL * nau, [=] __device__(i64 i) {
      const i64 p = i % nau, dd = i / nau;
      const double* zd = zz + dd * nq;
      double s = 0.0;
      for (i64 q = 0; q < nau; ++q) s += ll[p + nau * q] * zd[p + nau * q];
      ha[i] -= s;
    });
  }
  pt.mark("metric");
  // three-centre terms, by blocks of auxiliary shells
  const std::size_t room = ar.capacity() - ar.used();
  const double per_c = 8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 5.0 * nn +
                              (hk ? 2.0 * sbc + (bch.p ? 1.0 * sbc : 0.0) : 0.0) + 3.0 * ns) +
                       sizeof(Triple) * static_cast<double>(pairs_.size());
  const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * room / per_c)));
  const i64 sxc = static_cast<i64>(nco) * nco, sblk = sxc * cmax;
  double* bslot = bch.p ? ar.alloc<double>(sbc * cmax) : nullptr;
  double* xc3 = ar.alloc<double>(3 * sblk);
  double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
  double* z = ar.alloc<double>(nn * cmax);
  double* sd = ar.alloc<double>(3 * nn * cmax);
  double* gam = ar.alloc<double>(nn * cmax);
  double* v = hk ? ar.alloc<double>(sbc * cmax) : nullptr;
  double* vp = hk ? ar.alloc<double>(sbc * cmax) : nullptr;
  double* hb = ar.alloc<double>(3LL * ns * cmax);
  Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(pairs_.size()) * max_block_shells(cmax) + 1);
  std::vector<Triple> tr;
  const int nraw = orb_.nshell;
  int s0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0;
    while (s1 < aux_.nshell && cb + ncart_l(aux_h_.shells[s1].l) <= cmax) cb += ncart_l(aux_h_.shells[s1++].l);
    LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (gradient)");
    const int nsmall = block_triples(s0, s1, tr, kSmallLIp);
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    if (pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
      for (int o = 0; o < 3; ++o) dev_.zero(xc3 + o * sblk, sxc * cb * sizeof(double));
    pt.mark("setup");
    double* const outs[3] = {xc3 - c0 * sxc, xc3 + sblk - c0 * sxc, xc3 + 2 * sblk - c0 * sxc};
    coulomb_3c_ip(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), outs, 1, nco,
                  sxc, true, nsmall);
    pt.mark("int3c_ip");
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
    for (int dd = 0; dd < 3; ++dd) {
      orb_to_sph(xc3 + dd * sblk, t, z, cb);
      sph_axis(aux_, p0, pb, c0, nn, 1, z, nn, 0, sd + dd * nn * cmax, nn, 0);
    }
    pt.mark("to_sph");
    // G block: gam[m + ns n + nn p] = c_P D_mn - hyb/2 (D BC'_P X^T)_mn
    if (hk) {
      if (bch.p)
        LDFT_CUDA(gpuMemcpyAsync(bslot, bch.p + static_cast<i64>(p0) * sbc,
                                 static_cast<std::size_t>(sbc) * pb * sizeof(double), gpuMemcpyHostToDevice,
                                 dev_.stream()));
      const double* bblk = bch.p ? bslot : bcp + static_cast<i64>(p0) * sbc;
      gemm(dev_, 'N', 'N', ns, nocc * pb, ns, 1.0, d, ns, bblk, ns, 0.0, v, ns);
      const double* vv = v;
      double* vq = vp;
      parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {  // vp[o + nocc (m + ns p)] = v[m + ns (o + nocc p)]
        const i64 o = i % nocc, m = (i / nocc) % ns, p = i / sbc;
        vq[i] = vv[m + ns * (o + nocc * p)];
      });
      gemm(dev_, 'N', 'N', ns, ns * pb, nocc, -0.5 * hyb, x, ns, vp, nocc, 0.0, gam, ns);
    } else {
      dev_.zero(gam, nn * pb * sizeof(double));
    }
    {
      const double* cf = cfit + p0;
      const double* dm = d;
      double* gg = gam;
      parallel_for(dev_, nn * pb, [=] __device__(i64 i) { gg[i] += cf[i / nn] * dm[i % nn]; });
    }
    pt.mark("gamma");
    {
      const double* gg = gam;
      const double* ss = sd;
      double* hh = hb;
      const i64 sdb = nn * cmax, hbs = static_cast<i64>(ns) * pb;
      parallel_for(dev_, 3 * hbs, [=] __device__(i64 i) {
        const i64 m = i % ns, p = (i / ns) % pb, dd = i / hbs;
        const double* g = gg + m + nn * p;
        const double* s = ss + dd * sdb + m + nn * p;
        double acc = 0.0;
        for (i64 n = 0; n < ns; ++n) acc += g[ns * n] * s[ns * n];
        hh[i] = acc;
      });
      double* ho = h_ao;
      parallel_for(dev_, 3LL * ns, [=] __device__(i64 i) {
        const i64 m = i % ns, dd = i / ns;
        double acc = 0.0;
        for (int p = 0; p < pb; ++p) acc += hh[m + ns * p + dd * hbs];
        ho[i] += 2.0 * acc;
      });
      double* ha = h_aux;
      const int pp0 = p0;
      parallel_for(dev_, 3LL * pb, [=] __device__(i64 i) {
        const i64 p = i % pb, dd = i / pb;
        double acc = 0.0;
        for (i64 m = 0; m < ns; ++m) acc += hh[m + ns * p + dd * hbs];
        ha[pp0 + p + nau * dd] -= 2.0 * acc;
      });
    }
    pt.mark("contract");
    s0 = s1;
  }
}

void GtoDf::grad_jk_uks(const double* dm_tot, const double* ca, int na, const double* cb, int nb, double hyb,
                        double* h_ao, double* h_aux) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "grad_jk_uks");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  dev_.zero(h_ao, 3LL * ns * sizeof(double));
  dev_.zero(h_aux, 3LL * nau * sizeof(double));
  if (na <= 0 && nb <= 0 && !dm_tot) return;
  const bool hka = (hyb != 0.0 && na > 0 && ca != nullptr);
  const bool hkb = (hyb != 0.0 && nb > 0 && cb != nullptr);
  const bool hk = hka || hkb;
  double* da = (na > 0 && ca) ? ar.alloc<double>(nn) : nullptr;
  double* db = (nb > 0 && cb) ? ar.alloc<double>(nn) : nullptr;
  if (da) gemm(dev_, 'N', 'T', ns, ns, na, 1.0, ca, ns, ca, ns, 0.0, da, ns);
  if (db) gemm(dev_, 'N', 'T', ns, ns, nb, 1.0, cb, ns, cb, ns, 0.0, db, ns);
  double* d = ar.alloc<double>(nn);
  if (dm_tot) {
    dev_.copy(d, dm_tot, nn * sizeof(double));
  } else if (da && db) {
    const double *a_p = da, *b_p = db;
    double* dp = d;
    parallel_for(dev_, nn, [=] __device__(i64 i) { dp[i] = a_p[i] + b_p[i]; });
  } else if (da) {
    dev_.copy(d, da, nn * sizeof(double));
  } else if (db) {
    dev_.copy(d, db, nn * sizeof(double));
  } else {
    dev_.zero(d, nn * sizeof(double));
  }
  double* cw = ar.alloc<double>(nau);
  double* cfit = ar.alloc<double>(nau);
  fit_coeffs(d, cw);
  gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, w_, nau, cw, nau, 0.0, cfit, nau);
  struct Pinned {
    Device& dev;
    double* p = nullptr;
    ~Pinned() {
      if (p) {
        gpuStreamSynchronize(dev.stream());
        gpuFreeHost(p);
      }
    }
  } bch[2]{{dev_}, {dev_}};
  const double* xs[2] = {ca, cb};
  const double* ds[2] = {da, db};
  const int nocs[2] = {hka ? na : 0, hkb ? nb : 0};
  double* bcp[2] = {nullptr, nullptr};
  auto build_bcp = [&](int spin) {
    const int nocc = nocs[spin];
    if (nocc <= 0) return;
    const double* x = xs[spin];
    const i64 sbc = static_cast<i64>(ns) * nocc;
    if (work_host_) {
      void* hp = nullptr;
      const std::size_t hb = static_cast<std::size_t>(sbc) * nau * sizeof(double);
      if (gpuMallocHost(&hp, hb) != gpuSuccess || !hp)
        throw std::runtime_error("gto: cannot pin " + std::to_string(hb / 1073741824.0) +
                                 " GiB of host memory for BC'");
      bch[spin].p = static_cast<double*>(hp);
      const double room = static_cast<double>(ar.capacity() - ar.used());
      int oc = static_cast<int>(std::min<double>(nocc, std::max(1.0, 0.3 * room / (8.0 * ns * nau))));
      if (const char* e = std::getenv("LOUPDFT_GTO_OCHUNK")) oc = std::max(1, std::min(oc, std::atoi(e)));
      for (int o0 = 0; o0 < nocc; o0 += oc) {
        ArenaScope s2(ar);
        const int oq = std::min(oc, nocc - o0);
        double* a = ar.alloc<double>(static_cast<i64>(ns) * oq * nau);
        co_aux(x + static_cast<i64>(o0) * ns, oq, a);
        mul_w(a, static_cast<i64>(ns) * oq, false);
        LDFT_CUDA(gpuMemcpy2DAsync(bch[spin].p + static_cast<i64>(o0) * ns, sbc * sizeof(double), a,
                                   static_cast<std::size_t>(ns) * oq * sizeof(double),
                                   static_cast<std::size_t>(ns) * oq * sizeof(double), nau, gpuMemcpyDeviceToHost,
                                   dev_.stream()));
      }
    } else if (direct_) {
      bcp[spin] = ar.alloc<double>(sbc * nau);
      ArenaScope s2(ar);
      co_aux(x, nocc, bcp[spin]);
      mul_w(bcp[spin], sbc, false);
    } else {
      bcp[spin] = ar.alloc<double>(sbc * nau);
      ArenaScope s2(ar);
      double* u = ar.alloc<double>(static_cast<i64>(ns) * pblk_ * ns);
      double* bcb = ar.alloc<double>(sbc * pblk_);
      const int kcap =
          std::min(nau, std::max(pblk_, static_cast<int>(1024.0 * 1024 * 1024 / (8.0 * sbc)) / pblk_ * pblk_));
      double* bwb = ar.alloc<double>(sbc * kcap);
      int g0 = 0;
      for (int p0 = 0; p0 < nau; p0 += pblk_) {
        const int pb = std::min(pblk_, nau - p0), rows = ns * pb;
        unpack(p0, pb, u);
        gemm(dev_, 'N', 'N', rows, nocc, ns, 1.0, u, rows, x, ns, 0.0, bcb, rows);
        const double* bcc = bcb;
        double* bw = bwb + static_cast<i64>(p0 - g0) * sbc;
        const i64 rws = rows;
        parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
          const i64 m = i % ns, o = (i / ns) % nocc, r = i / sbc;
          bw[i] = bcc[m + r * ns + o * rws];
        });
        const int filled = p0 + pb - g0;
        if (p0 + pb == nau || filled + pblk_ > kcap) {
          gemm(dev_, 'N', 'T', static_cast<int>(sbc), nau, filled, 1.0, bwb, static_cast<int>(sbc),
               w_ + static_cast<i64>(g0) * nau, nau, g0 == 0 ? 0.0 : 1.0, bcp[spin], static_cast<int>(sbc));
          g0 = p0 + pb;
        }
      }
    }
  };
  build_bcp(0);
  build_bcp(1);
  pt.mark("bcp");
  // L = c c^T - hyb (Y_a^T Y_a + Y_b^T Y_b)
  double* lam = ar.alloc<double>(static_cast<i64>(nau) * nau);
  gemm(dev_, 'N', 'T', nau, nau, 1, 1.0, cfit, nau, cfit, nau, 0.0, lam, nau);
  for (int spin = 0; spin < 2; ++spin) {
    const int nocc = nocs[spin];
    if (nocc <= 0) continue;
    const i64 sbc = static_cast<i64>(ns) * nocc;
    ArenaScope s2(ar);
    double* yall = ar.alloc<double>(static_cast<i64>(nocc) * nocc * nau);
    if (bch[spin].p) {
      const int pb_max = std::max(1, std::min(nau, pblk_));
      double* btmp = ar.alloc<double>(sbc * pb_max);
      for (int p0 = 0; p0 < nau; p0 += pb_max) {
        const int pb = std::min(pb_max, nau - p0);
        LDFT_CUDA(gpuMemcpyAsync(btmp, bch[spin].p + static_cast<i64>(p0) * sbc,
                                 static_cast<std::size_t>(sbc) * pb * sizeof(double), gpuMemcpyHostToDevice,
                                 dev_.stream()));
        gemm(dev_, 'T', 'N', nocc, nocc * pb, ns, 1.0, xs[spin], ns, btmp, ns, 0.0,
             yall + static_cast<i64>(p0) * nocc * nocc, nocc);
      }
    } else {
      gemm(dev_, 'T', 'N', nocc, nocc * nau, ns, 1.0, xs[spin], ns, bcp[spin], ns, 0.0, yall, nocc);
    }
    gemm(dev_, 'T', 'N', nau, nau, nocc * nocc, -hyb, yall, nocc * nocc, yall, nocc * nocc, 1.0, lam, nau);
  }
  pt.mark("lambda");
  // metric: Z_d[p + nau q] = d/dR_p,d (p|q) (spherical), h_aux -= sum_q L_pq Z_d[p, q]
  {
    ArenaScope s2(ar);
    const int nc = aux_.ncart, na_sh = aux_.nshell, iu = orb_.nshell + na_sh;
    std::vector<Triple> tr;
    tr.reserve(static_cast<std::size_t>(na_sh) * na_sh);
    for (int p = 0; p < na_sh; ++p)
      for (int q = 0; q < na_sh; ++q) tr.push_back({orb_.nshell + p, iu, orb_.nshell + q});
    Triple* d_tr = ar.alloc<Triple>(tr.size());
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    const i64 ncc = static_cast<i64>(nc) * nc, nq = static_cast<i64>(nau) * nau;
    double* m3 = ar.alloc<double>(3 * ncc);
    double* const outs[3] = {m3, m3 + ncc, m3 + 2 * ncc};
    coulomb_3c_ip(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), outs, 1, 0, nc,
                  false);
    double* y = ar.alloc<double>(static_cast<i64>(nc) * nau);
    double* z = ar.alloc<double>(3 * nq);
    for (int dd = 0; dd < 3; ++dd) {
      gemm(dev_, 'N', 'N', nc, nau, nc, 1.0, m3 + dd * ncc, nc, aux_.c2s, nc, 0.0, y, nc);
      gemm(dev_, 'T', 'N', nau, nau, nc, 1.0, aux_.c2s, nc, y, nc, 0.0, z + dd * nq, nau);
    }
    const double* zz = z;
    const double* ll = lam;
    double* ha = h_aux;
    parallel_for(dev_, 3LL * nau, [=] __device__(i64 i) {
      const i64 p = i % nau, dd = i / nau;
      const double* zd = zz + dd * nq;
      double s = 0.0;
      for (i64 q = 0; q < nau; ++q) s += ll[p + nau * q] * zd[p + nau * q];
      ha[i] -= s;
    });
  }
  pt.mark("metric");
  // three-centre terms, by blocks of auxiliary shells
  const int nmax = std::max(nocs[0], nocs[1]);
  const i64 sbc_max = static_cast<i64>(ns) * nmax;
  const bool any_host = (bch[0].p != nullptr || bch[1].p != nullptr);
  const std::size_t room = ar.capacity() - ar.used();
  const double per_c = 8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 5.0 * nn +
                              (hk ? 2.0 * sbc_max + (any_host ? 1.0 * sbc_max : 0.0) : 0.0) + 3.0 * ns) +
                       sizeof(Triple) * static_cast<double>(pairs_.size());
  const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * room / per_c)));
  const i64 sxc = static_cast<i64>(nco) * nco, sblk = sxc * cmax;
  double* bslot = any_host ? ar.alloc<double>(sbc_max * cmax) : nullptr;
  double* xc3 = ar.alloc<double>(3 * sblk);
  double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
  double* z = ar.alloc<double>(nn * cmax);
  double* sd = ar.alloc<double>(3 * nn * cmax);
  double* gam = ar.alloc<double>(nn * cmax);
  double* v = hk ? ar.alloc<double>(sbc_max * cmax) : nullptr;
  double* vp = hk ? ar.alloc<double>(sbc_max * cmax) : nullptr;
  double* hb = ar.alloc<double>(3LL * ns * cmax);
  Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(pairs_.size()) * max_block_shells(cmax) + 1);
  std::vector<Triple> tr;
  const int nraw = orb_.nshell;
  int s0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0;
    while (s1 < aux_.nshell && cb + ncart_l(aux_h_.shells[s1].l) <= cmax) cb += ncart_l(aux_h_.shells[s1++].l);
    LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (UKS gradient)");
    const int nsmall = block_triples(s0, s1, tr, kSmallLIp);
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    if (pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
      for (int o = 0; o < 3; ++o) dev_.zero(xc3 + o * sblk, sxc * cb * sizeof(double));
    pt.mark("setup");
    double* const outs[3] = {xc3 - c0 * sxc, xc3 + sblk - c0 * sxc, xc3 + 2 * sblk - c0 * sxc};
    coulomb_3c_ip(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), outs, 1, nco,
                  sxc, true, nsmall);
    pt.mark("int3c_ip");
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
    for (int dd = 0; dd < 3; ++dd) {
      orb_to_sph(xc3 + dd * sblk, t, z, cb);
      sph_axis(aux_, p0, pb, c0, nn, 1, z, nn, 0, sd + dd * nn * cmax, nn, 0);
    }
    pt.mark("to_sph");
    // G block: gam[m + ns n + nn p] = c_P D_tot_mn - hyb (D_a BC'_a,P C_a^T + D_b BC'_b,P C_b^T)_mn
    {
      const double* cf = cfit + p0;
      const double* dm = d;
      double* gg = gam;
      parallel_for(dev_, nn * pb, [=] __device__(i64 i) { gg[i] = cf[i / nn] * dm[i % nn]; });
    }
    for (int spin = 0; spin < 2; ++spin) {
      const int nocc = nocs[spin];
      if (nocc <= 0) continue;
      const i64 sbc = static_cast<i64>(ns) * nocc;
      if (bch[spin].p)
        LDFT_CUDA(gpuMemcpyAsync(bslot, bch[spin].p + static_cast<i64>(p0) * sbc,
                                 static_cast<std::size_t>(sbc) * pb * sizeof(double), gpuMemcpyHostToDevice,
                                 dev_.stream()));
      const double* bblk = bch[spin].p ? bslot : bcp[spin] + static_cast<i64>(p0) * sbc;
      gemm(dev_, 'N', 'N', ns, nocc * pb, ns, 1.0, ds[spin], ns, bblk, ns, 0.0, v, ns);
      const double* vv = v;
      double* vq = vp;
      parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
        const i64 o = i % nocc, m = (i / nocc) % ns, p = i / sbc;
        vq[i] = vv[m + ns * (o + nocc * p)];
      });
      gemm(dev_, 'N', 'N', ns, ns * pb, nocc, -hyb, xs[spin], ns, vp, nocc, 1.0, gam, ns);
    }
    pt.mark("gamma");
    {
      const double* gg = gam;
      const double* ss = sd;
      double* hh = hb;
      const i64 sdb = nn * cmax, hbs = static_cast<i64>(ns) * pb;
      parallel_for(dev_, 3 * hbs, [=] __device__(i64 i) {
        const i64 m = i % ns, p = (i / ns) % pb, dd = i / hbs;
        const double* g = gg + m + nn * p;
        const double* s = ss + dd * sdb + m + nn * p;
        double acc = 0.0;
        for (i64 n = 0; n < ns; ++n) acc += g[ns * n] * s[ns * n];
        hh[i] = acc;
      });
      double* ho = h_ao;
      parallel_for(dev_, 3LL * ns, [=] __device__(i64 i) {
        const i64 m = i % ns, dd = i / ns;
        double acc = 0.0;
        for (int p = 0; p < pb; ++p) acc += hh[m + ns * p + dd * hbs];
        ho[i] += 2.0 * acc;
      });
      double* ha = h_aux;
      const int pp0 = p0;
      parallel_for(dev_, 3LL * pb, [=] __device__(i64 i) {
        const i64 p = i % pb, dd = i / pb;
        double acc = 0.0;
        for (i64 m = 0; m < ns; ++m) acc += hh[m + ns * p + dd * hbs];
        ha[pp0 + p + nau * dd] -= 2.0 * acc;
      });
    }
    pt.mark("contract");
    s0 = s1;
  }
}

}  // namespace ldft::gto
