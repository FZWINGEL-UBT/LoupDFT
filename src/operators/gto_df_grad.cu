// Layer 3 (operators): nuclear gradient of the density-fitted J, K, and correlated 2-RDM terms
// (gto_df.hpp: GtoDf::grad_jk, GtoDf::grad_jk_uks, GtoDf::grad_corr, GtoDf::grad_corr_uks).
//
// Range-separated & global-hybrid DF energy for D_0 = X X^T (X: nao x nocc, sqrt(occ) folded in), plus optional
// separable correlated 1-RDM cross-term Tr[P_corr (j_scale J[D_0] - hyb/2 K[D_0])]:
//   E_sep = j_scale * (1/2 d0^T M^-1 d0 + dp^T M^-1 d0)
//         - hyb / 4 * (Tr[D_0 K[D_0]] + 2 Tr[P_corr K[D_0]]),
// where d0_P = sum_mn (P|mn) D_{0,mn}, dp_P = sum_mn (P|mn) P_{corr,mn}, c0 = M^-1 d0, cp = M^-1 dp, and
// M^-1 = W_col W_col^T (uncompressed Cholesky/spectral inverse metric). Its nuclear derivative is:
//   dE_sep = sum_mnP G_{mn,P} d(mn|P) - 1/2 sum_PQ L_{PQ} d(P|Q),
//   G_P = j_scale * (c0_P (D_0 + P_corr) + cp_P D_0) - hyb/2 * sym((D_eff BC'_P) X^T),   D_eff = D_0 + 2 P_corr,
//   L   = j_scale * (c0 (c0 + cp)^T + cp c0^T) - hyb/2 * BC'^T (D_eff BC').
// (RI-J: Weigend, Haeser, Patzelt, Ahlrichs, Chem. Phys. Lett. 294, 143 (1998);
//  RI-K: Weigend, Phys. Chem. Chem. Phys. 4, 4285 (2002);
//  RSH Rys derivatives: Gill & Adamson, CPL 261, 105 (1996); Ahlrichs, PCCP 8, 3072 (2006);
//  RI-MP2 / RI-dRPA non-separable 3c & 2c DF gradient: Weigend & Haeser, TCA 97, 331 (1997);
//  Burow, Bates, Furche & Eshuis, JCTC 10, 180 (2014)).
//
// For non-separable correlation (RI-MP2, RI-dRPA, etc.) with 3-index amplitude Gamma_{P,ia} (dE_corr/dB^P_{ia} = 2 Gamma):
//   tilde_Gamma_{Q,ia} = sum_P (W_col)_{QP} Gamma_{P,ia},
//   G^{corr}_{mn,Q}    = sum_sigma sum_{ia} (C^sigma_{mi} C^sigma_{na} + C^sigma_{ni} C^sigma_{ma}) tilde_Gamma^sigma_{Q,ia},
//   L^{corr}_{QR}      = [W_col (sum_sigma (B^sigma Gamma^{sigma T} + Gamma^sigma B^{sigma T})) W_col^T]_{QR}.
// Translational invariance on symmetric G_{mn,P} gives:
//   per orbital function m:    +2 sum_nP G_{mn,P} d/dR_{m,d} (mn|P)
//   per auxiliary function P:  -2 sum_mn G_{mn,P} d/dR_{m,d} (mn|P) - sum_Q L_{PQ} d/dR_{P,d} (P|Q).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "core/phase_timer.hpp"
#include "numerics/ozaki.hpp"
#include "operators/gto_df.hpp"
#include "operators/gto_fit.cuh"

namespace ldft::gto {
namespace {

int ncart_l(int l) { return (l + 1) * (l + 2) / 2; }

void gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda, const double* b,
          int ldb, double beta, double* c, int ldc) {
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// Metric derivative contraction: Z_d[p + nau q] = d/dR_{p,d} (p|q) (spherical, kernel omega),
// h_aux[p + nau d] -= sum_q L[p + nau q] Z_d[p + nau q].
void contract_metric_ip(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, const double* rys,
                        double omega, const double* lam, double* h_aux) {
  auto& ar = dev.arena();
  ArenaScope s2(ar);
  const int nc = aux.ncart, nau = aux.nsph, na = aux.nshell, iu = orb.nshell + na;
  std::vector<Triple> tr;
  tr.reserve(static_cast<std::size_t>(na) * na);
  for (int p = 0; p < na; ++p)
    for (int q = 0; q < na; ++q) tr.push_back({orb.nshell + p, iu, orb.nshell + q});
  Triple* d_tr = ar.alloc<Triple>(tr.size());
  dev.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
  const i64 ncc = static_cast<i64>(nc) * nc, nq = static_cast<i64>(nau) * nau;
  double* m3 = ar.alloc<double>(3 * ncc);
  double* const outs[3] = {m3, m3 + ncc, m3 + 2 * ncc};
  coulomb_3c_ip(dev, orb.shells, orb.exps, orb.coefs, rys, d_tr, static_cast<int>(tr.size()), outs, 1, 0, nc, false, 0,
                omega);
  double* y = ar.alloc<double>(static_cast<i64>(nc) * nau);
  double* z = ar.alloc<double>(3 * nq);
  for (int dd = 0; dd < 3; ++dd) {
    gemm(dev, 'N', 'N', nc, nau, nc, 1.0, m3 + dd * ncc, nc, aux.c2s, nc, 0.0, y, nc);
    gemm(dev, 'T', 'N', nau, nau, nc, 1.0, aux.c2s, nc, y, nc, 0.0, z + dd * nq, nau);
  }
  const double* zz = z;
  const double* ll = lam;
  double* ha = h_aux;
  parallel_for(dev, 3LL * nau, [=] __device__(i64 i) {
    const i64 p = i % nau, dd = i / nau;
    const double* zd = zz + dd * nq;
    double s = 0.0;
    for (i64 q = 0; q < nau; ++q) s += ll[p + nau * q] * zd[p + nau * q];
    ha[i] -= s;
  });
}

// Contract symmetric 3c density block gam[m + ns n + nn p] (p in [0, pb)) against spherical 3c derivatives
// sd[m + ns n + nn p + dd * (nn * cmax)] into h_ao (+2) and h_aux (-2).
void contract_3c_block(Device& dev, int ns, int nau, int p0, int pb, int cmax, const double* gam, const double* sd,
                       double* hb, double* h_ao, double* h_aux) {
  const i64 nn = static_cast<i64>(ns) * ns;
  const i64 sdb = nn * cmax, hbs = static_cast<i64>(ns) * pb;
  parallel_for(dev, 3 * hbs, [=] __device__(i64 i) {
    const i64 m = i % ns, p = (i / ns) % pb, dd = i / hbs;
    const double* g = gam + m + nn * p;
    const double* s = sd + dd * sdb + m + nn * p;
    double acc = 0.0;
    for (i64 n = 0; n < ns; ++n) acc += g[ns * n] * s[ns * n];
    hb[i] = acc;
  });
  parallel_for(dev, 3LL * ns, [=] __device__(i64 i) {
    const i64 m = i % ns, dd = i / ns;
    double acc = 0.0;
    for (int p = 0; p < pb; ++p) acc += hb[m + ns * p + dd * hbs];
    h_ao[i] += 2.0 * acc;
  });
  const int pp0 = p0;
  parallel_for(dev, 3LL * pb, [=] __device__(i64 i) {
    const i64 p = i % pb, dd = i / pb;
    double acc = 0.0;
    for (i64 m = 0; m < ns; ++m) acc += hb[m + ns * p + dd * hbs];
    h_aux[pp0 + p + nau * dd] -= 2.0 * acc;
  });
}

// Symmetrize each ns x ns slice of gam (nn * pb) in place: scale == 0.5 for (A + A^T)/2, 1.0 for A + A^T.
void symmetrize_3c_slices(Device& dev, int ns, int pb, double scale, double* gam) {
  const i64 nn = static_cast<i64>(ns) * ns;
  parallel_for(dev, nn * pb, [=] __device__(i64 i) {
    const i64 mn = i % nn, p = i / nn;
    const i64 m = mn % ns, n = mn / ns;
    if (m > n) return;
    if (m == n) {
      gam[m + ns * m + nn * p] *= 2.0 * scale;
      return;
    }
    const i64 i1 = m + ns * n + nn * p, i2 = n + ns * m + nn * p;
    const double s = scale * (gam[i1] + gam[i2]);
    gam[i1] = s;
    gam[i2] = s;
  });
}

// Accumulate lam[:, p0:p0+pb] += alpha * BC'^T @ V_blk, where V_blk = D_eff @ BC'_{p0:p0+pb} (sbc x pb on device),
// supporting both device-resident bcp and pinned host bch_p.
void accum_lambda_k_eff(Device& dev, int nau, int p0, int pb, int pblk, i64 sbc, double alpha, const double* bcp,
                        const double* bch_p, const double* v_blk, double* lam) {
  if (!bch_p) {
    gemm(dev, 'T', 'N', nau, pb, static_cast<int>(sbc), alpha, bcp, static_cast<int>(sbc), v_blk,
         static_cast<int>(sbc), 1.0, lam + static_cast<i64>(p0) * nau, nau);
    return;
  }
  auto& ar = dev.arena();
  ArenaScope s2(ar);
  const int qb_max = std::max(1, std::min(nau, pblk));
  double* btmp = ar.alloc<double>(sbc * qb_max);
  for (int q0 = 0; q0 < nau; q0 += qb_max) {
    const int qb = std::min(qb_max, nau - q0);
    LDFT_CUDA(gpuMemcpyAsync(btmp, bch_p + static_cast<i64>(q0) * sbc,
                             static_cast<std::size_t>(sbc) * qb * sizeof(double), gpuMemcpyHostToDevice,
                             dev.stream()));
    gemm(dev, 'T', 'N', qb, pb, static_cast<int>(sbc), alpha, btmp, static_cast<int>(sbc), v_blk,
         static_cast<int>(sbc), 1.0, lam + q0 + static_cast<i64>(p0) * nau, nau);
  }
}

}  // namespace

void GtoDf::grad_jk(const double* x, int ncol, double hyb, double* h_ao, double* h_aux, double j_scale,
                    const double* p_corr) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "grad_jk");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph, nocc = ncol;
  const i64 nn = static_cast<i64>(ns) * ns, sbc = static_cast<i64>(ns) * nocc;
  const bool hj = (j_scale != 0.0);
  const bool hk = (hyb != 0.0 && nocc > 0 && x != nullptr);
  const bool hp = (p_corr != nullptr);
  dev_.zero(h_ao, 3LL * ns * sizeof(double));
  dev_.zero(h_aux, 3LL * nau * sizeof(double));
  if ((!hj && !hk) || nocc <= 0) return;

  double* d = ar.alloc<double>(nn);
  gemm(dev_, 'N', 'T', ns, ns, nocc, 1.0, x, ns, x, ns, 0.0, d, ns);
  double* d_j = d;
  double* d_k = d;
  if (hp) {
    if (hj) {
      d_j = ar.alloc<double>(nn);
      const double *d0 = d, *pc = p_corr;
      double* dj = d_j;
      parallel_for(dev_, nn, [=] __device__(i64 i) { dj[i] = d0[i] + pc[i]; });
    }
    if (hk) {
      d_k = ar.alloc<double>(nn);
      const double *d0 = d, *pc = p_corr;
      double* dk = d_k;
      parallel_for(dev_, nn, [=] __device__(i64 i) { dk[i] = d0[i] + 2.0 * pc[i]; });
    }
  }
  double* cfit = hj ? ar.alloc<double>(nau) : nullptr;
  double* cfit_p = (hj && hp) ? ar.alloc<double>(nau) : nullptr;
  if (hj) {
    ArenaScope s2(ar);
    double* cw = ar.alloc<double>(nau);
    fit_coeffs(d, cw);
    gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, w_, nau, cw, nau, 0.0, cfit, nau);
    if (hp) {
      fit_coeffs(p_corr, cw);
      gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, w_, nau, cw, nau, 0.0, cfit_p, nau);
    }
  }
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
      void* hp_mem = nullptr;
      const std::size_t hb = static_cast<std::size_t>(sbc) * nau * sizeof(double);
      if (gpuMallocHost(&hp_mem, hb) != gpuSuccess || !hp_mem)
        throw std::runtime_error("gto: cannot pin " + std::to_string(hb / 1073741824.0) +
                                 " GiB of host memory for BC'");
      bch.p = static_cast<double*>(hp_mem);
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
               w_ + static_cast<i64>(g0) * nau, nau, g0 == 0 ? 0.0 : 1.0, bcp, static_cast<int>(sbc));
          g0 = p0 + pb;
        }
      }
    }
  }
  pt.mark("bcp");

  // L = j_scale * (c0 c0^T + c0 cp^T + cp c0^T) - hyb/2 * BC'^T (D_eff BC')
  double* lam = ar.alloc<double>(static_cast<i64>(nau) * nau);
  if (hj) {
    gemm(dev_, 'N', 'T', nau, nau, 1, j_scale, cfit, nau, cfit, nau, 0.0, lam, nau);
    if (hp) {
      gemm(dev_, 'N', 'T', nau, nau, 1, j_scale, cfit, nau, cfit_p, nau, 1.0, lam, nau);
      gemm(dev_, 'N', 'T', nau, nau, 1, j_scale, cfit_p, nau, cfit, nau, 1.0, lam, nau);
    }
  } else {
    dev_.zero(lam, static_cast<i64>(nau) * nau * sizeof(double));
  }
  if (hk && !hp) {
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

  // Three-centre terms, by blocks of auxiliary shells (also accumulates L^K when hk && hp, reusing v = D_eff BC').
  {
    ArenaScope s3c(ar);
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
    TripleBlocks triples(dev_, orb_h_, aux_h_, pairs_, kSmallLIp, false);
    Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(triples.np) * max_block_shells(cmax));
    const int nraw = orb_.nshell;
    int s0 = 0;
    while (s0 < aux_.nshell) {
      const int c0 = aux_h_.shells[s0].cart;
      int s1 = s0, cb = 0;
      while (s1 < aux_.nshell && cb + ncart_l(aux_h_.shells[s1].l) <= cmax) cb += ncart_l(aux_h_.shells[s1++].l);
      LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (gradient)");
      const auto [nt, nsmall] = triples.expand(dev_, nraw, s0, s1, d_tr);
      if (pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
        for (int o = 0; o < 3; ++o) dev_.zero(xc3 + o * sblk, sxc * cb * sizeof(double));
      pt.mark("setup");
      double* const outs[3] = {xc3 - c0 * sxc, xc3 + sblk - c0 * sxc, xc3 + 2 * sblk - c0 * sxc};
      coulomb_3c_ip(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, outs, 1, nco, sxc, true, nsmall, omega_);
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
        orb_to_sph(dev_, orb_, xc3 + dd * sblk, t, z, cb);
        sph_axis(dev_, aux_, p0, pb, c0, nn, 1, z, sd + dd * nn * cmax);
      }
      pt.mark("to_sph");
      // G block: gam[m + ns n + nn p] = j_scale (c0_P D_j + cp_P D_0) - hyb/2 sym((D_k BC'_P) X^T)
      if (hk) {
        if (bch.p)
          LDFT_CUDA(gpuMemcpyAsync(bslot, bch.p + static_cast<i64>(p0) * sbc,
                                   static_cast<std::size_t>(sbc) * pb * sizeof(double), gpuMemcpyHostToDevice,
                                   dev_.stream()));
        const double* bblk = bch.p ? bslot : bcp + static_cast<i64>(p0) * sbc;
        gemm(dev_, 'N', 'N', ns, nocc * pb, ns, 1.0, d_k, ns, bblk, ns, 0.0, v, ns);
        if (hp) accum_lambda_k_eff(dev_, nau, p0, pb, pblk_, sbc, -0.5 * hyb, bcp, bch.p, v, lam);
        const double* vv = v;
        double* vq = vp;
        parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {  // vp[o + nocc (m + ns p)] = v[m + ns (o + nocc p)]
          const i64 o = i % nocc, m = (i / nocc) % ns, p = i / sbc;
          vq[i] = vv[m + ns * (o + nocc * p)];
        });
        gemm(dev_, 'N', 'N', ns, ns * pb, nocc, -0.5 * hyb, x, ns, vp, nocc, 0.0, gam, ns);
        if (hp) symmetrize_3c_slices(dev_, ns, pb, 0.5, gam);
      } else {
        dev_.zero(gam, nn * pb * sizeof(double));
      }
      if (hj) {
        const double* cf = cfit + p0;
        const double* cfp = hp ? (cfit_p + p0) : nullptr;
        const double* dmj = d_j;
        const double* dm0 = d;
        double* gg = gam;
        const double js = j_scale;
        parallel_for(dev_, nn * pb, [=] __device__(i64 i) {
          const i64 p = i / nn, mn = i % nn;
          double add = cf[p] * dmj[mn];
          if (cfp) add += cfp[p] * dm0[mn];
          gg[i] += js * add;
        });
      }
      pt.mark("gamma");
      contract_3c_block(dev_, ns, nau, p0, pb, cmax, gam, sd, hb, h_ao, h_aux);
      pt.mark("contract");
      s0 = s1;
    }
  }

  contract_metric_ip(dev_, orb_, aux_, rys_, omega_, lam, h_aux);
  pt.mark("metric");
}

void GtoDf::grad_jk_uks(const double* dm_tot, const double* ca, int na, const double* cb, int nb, double hyb,
                        double* h_ao, double* h_aux, double j_scale, const double* pa_corr, const double* pb_corr) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "grad_jk_uks");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  dev_.zero(h_ao, 3LL * ns * sizeof(double));
  dev_.zero(h_aux, 3LL * nau * sizeof(double));
  const bool hj = (j_scale != 0.0);
  const bool hka = (hyb != 0.0 && na > 0 && ca != nullptr);
  const bool hkb = (hyb != 0.0 && nb > 0 && cb != nullptr);
  const bool hk = hka || hkb;
  const bool hpa = (pa_corr != nullptr);
  const bool hpb = (pb_corr != nullptr);
  const bool hp = hpa || hpb;
  if ((!hj && !hk) || (na <= 0 && nb <= 0 && !dm_tot)) return;

  double* da = (na > 0 && ca) ? ar.alloc<double>(nn) : nullptr;
  double* db = (nb > 0 && cb) ? ar.alloc<double>(nn) : nullptr;
  if (da) gemm(dev_, 'N', 'T', ns, ns, na, 1.0, ca, ns, ca, ns, 0.0, da, ns);
  if (db) gemm(dev_, 'N', 'T', ns, ns, nb, 1.0, cb, ns, cb, ns, 0.0, db, ns);

  double* d = hj ? ar.alloc<double>(nn) : nullptr;
  if (hj) {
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
  }

  double* p_tot = (hj && hp) ? ar.alloc<double>(nn) : nullptr;
  double* d_j = d;
  if (hj && hp) {
    d_j = ar.alloc<double>(nn);
    const double *d0 = d, *pa = pa_corr, *pb = pb_corr;
    double *ptot = p_tot, *dj = d_j;
    parallel_for(dev_, nn, [=] __device__(i64 i) {
      const double p = (pa ? pa[i] : 0.0) + (pb ? pb[i] : 0.0);
      ptot[i] = p;
      dj[i] = d0[i] + p;
    });
  }

  double* dk[2] = {da, db};
  const double* psp[2] = {pa_corr, pb_corr};
  const bool hks[2] = {hka, hkb};
  for (int spin = 0; spin < 2; ++spin) {
    if (hks[spin] && psp[spin]) {
      dk[spin] = ar.alloc<double>(nn);
      const double *d0 = (spin == 0 ? da : db), *pc = psp[spin];
      double* dst = dk[spin];
      parallel_for(dev_, nn, [=] __device__(i64 i) { dst[i] = d0[i] + 2.0 * pc[i]; });
    }
  }

  double* cfit = hj ? ar.alloc<double>(nau) : nullptr;
  double* cfit_p = (hj && hp) ? ar.alloc<double>(nau) : nullptr;
  if (hj) {
    ArenaScope s2(ar);
    double* cw = ar.alloc<double>(nau);
    fit_coeffs(d, cw);
    gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, w_, nau, cw, nau, 0.0, cfit, nau);
    if (hp) {
      fit_coeffs(p_tot, cw);
      gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, w_, nau, cw, nau, 0.0, cfit_p, nau);
    }
  }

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
  const int nocs[2] = {hka ? na : 0, hkb ? nb : 0};
  double* bcp[2] = {nullptr, nullptr};
  auto build_bcp = [&](int spin) {
    const int nocc = nocs[spin];
    if (nocc <= 0) return;
    const double* x = xs[spin];
    const i64 sbc = static_cast<i64>(ns) * nocc;
    if (work_host_) {
      void* hp_mem = nullptr;
      const std::size_t hb = static_cast<std::size_t>(sbc) * nau * sizeof(double);
      if (gpuMallocHost(&hp_mem, hb) != gpuSuccess || !hp_mem)
        throw std::runtime_error("gto: cannot pin " + std::to_string(hb / 1073741824.0) +
                                 " GiB of host memory for BC'");
      bch[spin].p = static_cast<double*>(hp_mem);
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

  // L = j_scale * (c0 c0^T + c0 cp^T + cp c0^T) - hyb * sum_s BC'_s^T (D_{eff,s} BC'_s)
  double* lam = ar.alloc<double>(static_cast<i64>(nau) * nau);
  if (hj) {
    gemm(dev_, 'N', 'T', nau, nau, 1, j_scale, cfit, nau, cfit, nau, 0.0, lam, nau);
    if (hp) {
      gemm(dev_, 'N', 'T', nau, nau, 1, j_scale, cfit, nau, cfit_p, nau, 1.0, lam, nau);
      gemm(dev_, 'N', 'T', nau, nau, 1, j_scale, cfit_p, nau, cfit, nau, 1.0, lam, nau);
    }
  } else {
    dev_.zero(lam, static_cast<i64>(nau) * nau * sizeof(double));
  }
  for (int spin = 0; spin < 2; ++spin) {
    const int nocc = nocs[spin];
    if (nocc <= 0 || psp[spin] != nullptr) continue;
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

  // Three-centre terms, by blocks of auxiliary shells
  {
    ArenaScope s3c(ar);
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
    TripleBlocks triples(dev_, orb_h_, aux_h_, pairs_, kSmallLIp, false);
    Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(triples.np) * max_block_shells(cmax));
    const int nraw = orb_.nshell;
    int s0 = 0;
    while (s0 < aux_.nshell) {
      const int c0 = aux_h_.shells[s0].cart;
      int s1 = s0, cb = 0;
      while (s1 < aux_.nshell && cb + ncart_l(aux_h_.shells[s1].l) <= cmax) cb += ncart_l(aux_h_.shells[s1++].l);
      LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (UKS gradient)");
      const auto [nt, nsmall] = triples.expand(dev_, nraw, s0, s1, d_tr);
      if (pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
        for (int o = 0; o < 3; ++o) dev_.zero(xc3 + o * sblk, sxc * cb * sizeof(double));
      pt.mark("setup");
      double* const outs[3] = {xc3 - c0 * sxc, xc3 + sblk - c0 * sxc, xc3 + 2 * sblk - c0 * sxc};
      coulomb_3c_ip(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, outs, 1, nco, sxc, true, nsmall, omega_);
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
        orb_to_sph(dev_, orb_, xc3 + dd * sblk, t, z, cb);
        sph_axis(dev_, aux_, p0, pb, c0, nn, 1, z, sd + dd * nn * cmax);
      }
      pt.mark("to_sph");
      if (hj) {
        const double* cf = cfit + p0;
        const double* cfp = hp ? (cfit_p + p0) : nullptr;
        const double* dmj = d_j;
        const double* dm0 = d;
        double* gg = gam;
        const double js = j_scale;
        parallel_for(dev_, nn * pb, [=] __device__(i64 i) {
          const i64 p = i / nn, mn = i % nn;
          double val = cf[p] * dmj[mn];
          if (cfp) val += cfp[p] * dm0[mn];
          gg[i] = js * val;
        });
      } else {
        dev_.zero(gam, nn * pb * sizeof(double));
      }
      bool need_sym = false;
      for (int spin = 0; spin < 2; ++spin) {
        const int nocc = nocs[spin];
        if (nocc <= 0) continue;
        const i64 sbc = static_cast<i64>(ns) * nocc;
        if (bch[spin].p)
          LDFT_CUDA(gpuMemcpyAsync(bslot, bch[spin].p + static_cast<i64>(p0) * sbc,
                                   static_cast<std::size_t>(sbc) * pb * sizeof(double), gpuMemcpyHostToDevice,
                                   dev_.stream()));
        const double* bblk = bch[spin].p ? bslot : bcp[spin] + static_cast<i64>(p0) * sbc;
        gemm(dev_, 'N', 'N', ns, nocc * pb, ns, 1.0, dk[spin], ns, bblk, ns, 0.0, v, ns);
        if (psp[spin] != nullptr) {
          accum_lambda_k_eff(dev_, nau, p0, pb, pblk_, sbc, -hyb, bcp[spin], bch[spin].p, v, lam);
          need_sym = true;
        }
        const double* vv = v;
        double* vq = vp;
        parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
          const i64 o = i % nocc, m = (i / nocc) % ns, p = i / sbc;
          vq[i] = vv[m + ns * (o + nocc * p)];
        });
        gemm(dev_, 'N', 'N', ns, ns * pb, nocc, -hyb, xs[spin], ns, vp, nocc, 1.0, gam, ns);
      }
      if (need_sym) symmetrize_3c_slices(dev_, ns, pb, 0.5, gam);
      pt.mark("gamma");
      contract_3c_block(dev_, ns, nau, p0, pb, cmax, gam, sd, hb, h_ao, h_aux);
      pt.mark("contract");
      s0 = s1;
    }
  }

  contract_metric_ip(dev_, orb_, aux_, rys_, omega_, lam, h_aux);
  pt.mark("metric");
}

void GtoDf::grad_corr_uks(const double* co_a, int noc_a, const double* cv_a, int nv_a, const double* b0_a,
                          const double* gam0_a, const double* co_b, int noc_b, const double* cv_b, int nv_b,
                          const double* b0_b, const double* gam0_b, double* h_ao, double* h_aux) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "grad_corr");
  const int ns = orb_.nsph, nau = aux_.nsph;
  dev_.zero(h_ao, 3LL * ns * sizeof(double));
  dev_.zero(h_aux, 3LL * nau * sizeof(double));

  const bool has_a = (noc_a > 0 && nv_a > 0 && co_a && cv_a && b0_a && gam0_a);
  const bool has_b = (noc_b > 0 && nv_b > 0 && co_b && cv_b && b0_b && gam0_b);
  if (!has_a && !has_b) return;
  LDFT_REQUIRE(naux_eff_ == aux_.nsph, "gto: grad_corr requires uncompressed DF");

  const double* cos[2] = {co_a, co_b};
  const double* cvs[2] = {cv_a, cv_b};
  const double* b0s[2] = {b0_a, b0_b};
  const double* g0s[2] = {gam0_a, gam0_b};
  const int nocs[2] = {has_a ? noc_a : 0, has_b ? noc_b : 0};
  const int nvs[2] = {has_a ? nv_a : 0, has_b ? nv_b : 0};
  const i64 novs[2] = {static_cast<i64>(nocs[0]) * nvs[0], static_cast<i64>(nocs[1]) * nvs[1]};

  // 1) Build metric Lagrangian L_corr = W_col (sum_s (B_s Gamma_s^T + Gamma_s B_s^T)) W_col^T.
  double* lam = ar.alloc<double>(static_cast<i64>(nau) * nau);
  {
    ArenaScope s2(ar);
    double* s_aux = ar.alloc<double>(static_cast<i64>(nau) * nau);
    double* tmp = ar.alloc<double>(static_cast<i64>(nau) * nau);
    bool first = true;
    for (int sp = 0; sp < 2; ++sp) {
      if (novs[sp] <= 0) continue;
      gemm(dev_, 'T', 'N', nau, nau, static_cast<int>(novs[sp]), 1.0, b0s[sp], static_cast<int>(novs[sp]), g0s[sp],
           static_cast<int>(novs[sp]), first ? 0.0 : 1.0, s_aux, nau);
      first = false;
    }
    const double* sa = s_aux;
    double* ss = tmp;
    parallel_for(dev_, static_cast<i64>(nau) * nau, [=] __device__(i64 i) {
      const i64 r = i % nau, c = i / nau;
      ss[i] = sa[i] + sa[c + nau * r];
    });
    gemm(dev_, 'N', 'N', nau, nau, nau, 1.0, w_, nau, tmp, nau, 0.0, s_aux, nau);
    gemm(dev_, 'N', 'T', nau, nau, nau, 1.0, s_aux, nau, w_, nau, 0.0, lam, nau);
  }
  pt.mark("setup_corr");

  // 2) Two-centre metric derivative contraction: h_aux -= sum_q L_corr[p, q] d/dR_p (p|q)
  contract_metric_ip(dev_, orb_, aux_, rys_, omega_, lam, h_aux);
  pt.mark("metric");

  const i64 sbc_max = static_cast<i64>(ns) * std::max(nocs[0], nocs[1]);
  const i64 nov_max = std::max(novs[0], novs[1]);
  grad_3c_contract(omega_, 2 * sbc_max + nov_max, h_ao, h_aux,
                   [&](int p0, int pb, double* gam, double* work) {
    double* graw = work;
    double* v1 = work + nov_max * pb;
    double* v2 = v1 + sbc_max * pb;
    bool first = true;
    for (int sp = 0; sp < 2; ++sp) {
      const int noc = nocs[sp], nv = nvs[sp];
      if (noc <= 0 || nv <= 0) continue;
      const i64 nov = novs[sp], sbc = static_cast<i64>(ns) * noc;
      // tilde_Gamma = Gamma @ W_col[p0:p1, :]^T (streamed by auxiliary shell block).
      gemm(dev_, 'N', 'T', static_cast<int>(nov), pb, nau, 1.0, g0s[sp], static_cast<int>(nov), w_ + p0, nau, 0.0,
           graw, static_cast<int>(nov));
      gemm(dev_, 'N', 'N', ns, noc * pb, nv, 1.0, cvs[sp], ns, graw, nv, 0.0, v1, ns);
      parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
        const i64 o = i % noc, n = (i / noc) % ns, p = i / sbc;
        v2[i] = v1[n + ns * (o + noc * p)];
      });
      gemm(dev_, 'N', 'N', ns, ns * pb, noc, 1.0, cos[sp], ns, v2, noc, first ? 0.0 : 1.0, gam, ns);
      first = false;
    }
    symmetrize_3c_slices(dev_, ns, pb, 1.0, gam);
  });
}

void GtoDf::grad_exchange_contract(const double* gamma, const double* lam, double omega, double* ho, double* ha) {
  contract_metric_ip(dev_, orb_, aux_, rys_, omega, lam, ha);
  const int ns = nao(), np = npair_;
  const int* index = row_index_;
  const i64 nn = i64(ns) * ns;
  grad_3c_contract(omega, 0, ho, ha, [&](int p0, int pb, double* gam, double*) {
    parallel_for(dev_, nn * pb, [=] __device__(i64 i) {
      const int m = i % ns, n = (i / ns) % ns;
      const int row = fit_row(index, pair_index(m, n, ns));
      gam[i] = row < 0 ? 0 : gamma[row + np * (p0 + i / nn)] * (m == n ? 1 : 0.7071067811865475244);
    });
  });
}

template <class F>
void GtoDf::grad_3c_contract(double omega_, i64 work_per_aux, double* h_ao, double* h_aux, F&& assemble) {
  auto& ar = dev_.arena();
  PhaseTimer pt(dev_, "grad_3c");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  {
    ArenaScope s3c(ar);
    const std::size_t room = ar.capacity() - ar.used();
    const double per_c =
        8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 5.0 * nn + work_per_aux + 3.0 * ns) +
        sizeof(Triple) * static_cast<double>(pairs_.size());
    const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * room / per_c)));
    const i64 sxc = static_cast<i64>(nco) * nco, sblk = sxc * cmax;
    double* xc3 = ar.alloc<double>(3 * sblk);
    double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
    double* z = ar.alloc<double>(nn * cmax);
    double* sd = ar.alloc<double>(3 * nn * cmax);
    double* gam = ar.alloc<double>(nn * cmax);
    double* work = work_per_aux ? ar.alloc<double>(work_per_aux * cmax) : nullptr;
    double* hb = ar.alloc<double>(3LL * ns * cmax);
    TripleBlocks triples(dev_, orb_h_, aux_h_, pairs_, kSmallLIp, false);
    Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(triples.np) * max_block_shells(cmax));
    const int nraw = orb_.nshell;
    int s0 = 0;
    while (s0 < aux_.nshell) {
      const int c0 = aux_h_.shells[s0].cart;
      int s1 = s0, cb = 0;
      while (s1 < aux_.nshell && cb + ncart_l(aux_h_.shells[s1].l) <= cmax) cb += ncart_l(aux_h_.shells[s1++].l);
      LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (corr gradient)");
      const auto [nt, nsmall] = triples.expand(dev_, nraw, s0, s1, d_tr);
      if (pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
        for (int o = 0; o < 3; ++o) dev_.zero(xc3 + o * sblk, sxc * cb * sizeof(double));
      double* const outs[3] = {xc3 - c0 * sxc, xc3 + sblk - c0 * sxc, xc3 + 2 * sblk - c0 * sxc};
      coulomb_3c_ip(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, outs, 1, nco, sxc, true, nsmall, omega_);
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
        orb_to_sph(dev_, orb_, xc3 + dd * sblk, t, z, cb);
        sph_axis(dev_, aux_, p0, pb, c0, nn, 1, z, sd + dd * nn * cmax);
      }
      pt.mark("to_sph");
      assemble(p0, pb, gam, work);
      pt.mark("gamma");
      contract_3c_block(dev_, ns, nau, p0, pb, cmax, gam, sd, hb, h_ao, h_aux);
      pt.mark("contract");
      s0 = s1;
    }
  }
}

void GtoDf::grad_corr(const double* co_act, int noc, const double* cv, int nv, const double* b0_ia,
                      const double* gam0, double* h_ao, double* h_aux) {
  grad_corr_uks(co_act, noc, cv, nv, b0_ia, gam0, nullptr, 0, nullptr, 0, nullptr, nullptr, h_ao, h_aux);
}

void GtoDf::grad_corr_thc(const double* d_x_ao, int nmu, const double* d_e_bar, const double* d_l_j_aux, double* h_ao,
                          double* h_aux) {
  // Smooth AO-LS-THC 3-center + 2-center DF integral derivative (Song & Martinez, JCP 147, 161723 (2017)):
  //   L_thc         = W_col @ L_j_aux^sym @ W_col^T               (metric derivative -1/2 Tr[L_thc dJ_2c]),
  //   tilde_E_bar_Q = sum_P (W_col)_{Q, P} E_bar_{P, g}           (streamed per aux shell block [p0, p0+pb)),
  //   G^{thc}_{mn,Q}= sum_g tilde_E_bar_{Q, g} X_{m, g} X_{n, g}  (symmetric in (m,n), exact scale 1.0).
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "grad_corr_thc");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  dev_.zero(h_ao, 3LL * ns * sizeof(double));
  dev_.zero(h_aux, 3LL * nau * sizeof(double));
  if (nmu <= 0 || nau <= 0 || ns <= 0 || !d_x_ao || !d_e_bar || !d_l_j_aux) return;
  LDFT_REQUIRE(naux_eff_ == aux_.nsph, "gto: grad_corr_thc requires uncompressed DF");

  // 1) Two-centre metric derivative contraction: h_aux -= sum_q L_thc[p, q] d/dR_p (p|q).
  {
    ArenaScope s2(ar);
    double* tmp = ar.alloc<double>(static_cast<i64>(nau) * nau);
    double* lam = ar.alloc<double>(static_cast<i64>(nau) * nau);
    const double* lsrc = d_l_j_aux;
    parallel_for(dev_, static_cast<i64>(nau) * nau, [=] __device__(i64 i) {
      const i64 r = i % nau, c = i / nau;
      lam[i] = 0.5 * (lsrc[i] + lsrc[c + nau * r]);
    });
    gemm(dev_, 'N', 'N', nau, nau, nau, 1.0, w_, nau, lam, nau, 0.0, tmp, nau);
    gemm(dev_, 'N', 'T', nau, nau, nau, 1.0, tmp, nau, w_, nau, 0.0, lam, nau);
    contract_metric_ip(dev_, orb_, aux_, rys_, omega_, lam, h_aux);
  }
  pt.mark("metric");

  // 2) Three-centre derivative contraction over auxiliary shell blocks (O(N^2) scratch, zero B_{P,ia}).
  {
    ArenaScope s3c(ar);
    const i64 nx = static_cast<i64>(ns) * nmu;
    double* d_x_sc = ar.alloc<double>(nx);
    const std::size_t room = ar.capacity() - ar.used();
    const double per_c =
        8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 5.0 * nn + static_cast<double>(nmu) + 3.0 * ns) +
        sizeof(Triple) * static_cast<double>(pairs_.size());
    const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * room / per_c)));
    const i64 sxc = static_cast<i64>(nco) * nco, sblk = sxc * cmax;
    double* xc3 = ar.alloc<double>(3 * sblk);
    double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
    double* z = ar.alloc<double>(nn * cmax);
    double* sd = ar.alloc<double>(3 * nn * cmax);
    double* gam = ar.alloc<double>(nn * cmax);
    double* eb_raw = ar.alloc<double>(static_cast<i64>(cmax) * nmu);
    double* hb = ar.alloc<double>(3LL * ns * cmax);
    TripleBlocks triples(dev_, orb_h_, aux_h_, pairs_, kSmallLIp, false);
    Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(triples.np) * max_block_shells(cmax));
    const int nraw = orb_.nshell;
    int s0 = 0;
    while (s0 < aux_.nshell) {
      const int c0 = aux_h_.shells[s0].cart;
      int s1 = s0, cb = 0;
      while (s1 < aux_.nshell && cb + ncart_l(aux_h_.shells[s1].l) <= cmax) cb += ncart_l(aux_h_.shells[s1++].l);
      LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (THC corr gradient)");
      const auto [nt, nsmall] = triples.expand(dev_, nraw, s0, s1, d_tr);
      if (pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
        for (int o = 0; o < 3; ++o) dev_.zero(xc3 + o * sblk, sxc * cb * sizeof(double));
      double* const outs[3] = {xc3 - c0 * sxc, xc3 + sblk - c0 * sxc, xc3 + 2 * sblk - c0 * sxc};
      coulomb_3c_ip(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, outs, 1, nco, sxc, true, nsmall, omega_);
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
        orb_to_sph(dev_, orb_, xc3 + dd * sblk, t, z, cb);
        sph_axis(dev_, aux_, p0, pb, c0, nn, 1, z, sd + dd * nn * cmax);
      }
      pt.mark("to_sph");
      // eb_raw[p, g] = sum_P W_col[p0 + p, P] * d_e_bar[P, g]  (pb x nmu col-major)
      gemm(dev_, 'N', 'N', pb, nmu, nau, 1.0, w_ + p0, nau, d_e_bar, nau, 0.0, eb_raw, pb);
      for (int p = 0; p < pb; ++p) {
        const double* ebr = eb_raw;
        const double* xao = d_x_ao;
        double* xsc = d_x_sc;
        parallel_for(dev_, nx, [=] __device__(i64 idx) {
          const i64 g = idx / ns;
          xsc[idx] = xao[idx] * ebr[p + static_cast<i64>(pb) * g];
        });
        gemm(dev_, 'N', 'T', ns, ns, nmu, 1.0, d_x_sc, ns, d_x_ao, ns, 0.0, gam + static_cast<i64>(p) * nn, ns);
      }
      symmetrize_3c_slices(dev_, ns, pb, 0.5, gam);
      pt.mark("gamma");
      contract_3c_block(dev_, ns, nau, p0, pb, cmax, gam, sd, hb, h_ao, h_aux);
      pt.mark("contract");
      s0 = s1;
    }
  }
}

}  // namespace ldft::gto
