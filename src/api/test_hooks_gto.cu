// Layer 5 (api): test hooks of the Gaussian-basis integrals (PLAN.md section 14).
#include <vector>

#include "api/guard.hpp"
#include "loupdft.h"
#include "numerics/gto_coulomb.hpp"
#include "numerics/gto_rys.cuh"

using namespace ldft;

extern "C" {

// Rys rule of order n at T from the device table (x[n], w[n]) and the reference procedure (xr, wr).
int ldft_test_rys(int n, int count, const double* T, double* x, double* w, double* xr, double* wr);

// Cartesian (ab|c) over all shell triples a, b in [0, nbas), c in [nbas, nbas + naux_bas): shells given as
// ints [l, nprim, prim offset] and doubles [x, y, z, fac]; out (nao, nao, naux) for nao / naux Cartesian
// functions in shell order.
int ldft_test_gto_3c(int nbas, int nauxbas, const int* shell_int, const double* shell_dbl, int nprim_total,
                     const double* exps, const double* coefs, double* out);

int ldft_test_rys(int n, int count, const double* T, double* x, double* w, double* xr, double* wr) {
  return guarded([&] {
    const std::vector<double> tab = gto::build_rys_table();
    for (int i = 0; i < count; ++i) {
      gto::rys_rule(n, T[i], xr + static_cast<i64>(i) * n, wr + static_cast<i64>(i) * n);
      for (int v = 0; v < n; ++v) {
        x[static_cast<i64>(i) * n + v] = gto::rys_value(tab.data(), n, T[i], v);
        w[static_cast<i64>(i) * n + v] = gto::rys_value(tab.data(), n, T[i], n + v);
      }
    }
  });
}

int ldft_test_gto_3c(int nbas, int nauxbas, const int* shell_int, const double* shell_dbl, int nprim_total,
                     const double* exps, const double* coefs, double* out) {
  return guarded([&] {
    Device& dev = test_device();
    ArenaScope scope(dev.arena());
    const int ns = nbas + nauxbas;
    std::vector<gto::Shell> sh(ns);
    int nao = 0, naux = 0;
    for (int s = 0; s < ns; ++s) {
      gto::Shell& x = sh[s];
      x.l = shell_int[3 * s];
      x.nprim = shell_int[3 * s + 1];
      x.prim = shell_int[3 * s + 2];
      for (int k = 0; k < 3; ++k) x.center[k] = shell_dbl[4 * s + k];
      x.fac = shell_dbl[4 * s + 3];
      const int nc = (x.l + 1) * (x.l + 2) / 2;
      LDFT_REQUIRE(x.l <= (s < nbas ? gto::kMaxLPair / 2 : gto::kMaxLAux), "gto: l " << x.l << " too large");
      if (s < nbas) {
        x.cart = nao;
        nao += nc;
      } else {
        x.cart = naux;
        naux += nc;
      }
    }
    std::vector<gto::Triple> tr;
    for (int a = 0; a < nbas; ++a)
      for (int b = 0; b < nbas; ++b)
        for (int c = nbas; c < ns; ++c) tr.push_back({a, b, c});
    const int nsmall = gto::order_small_first(tr, sh);
    const std::vector<double> tab = gto::build_rys_table();
    auto& ar = dev.arena();
    auto* d_sh = ar.alloc<gto::Shell>(ns);
    auto* d_tr = ar.alloc<gto::Triple>(tr.size());
    auto* d_e = ar.alloc<double>(nprim_total);
    auto* d_c = ar.alloc<double>(nprim_total);
    auto* d_tab = ar.alloc<double>(tab.size());
    const i64 n = static_cast<i64>(nao) * nao * naux;
    auto* d_out = ar.alloc_zero<double>(n);
    dev.upload(d_sh, sh.data(), ns * sizeof(gto::Shell));
    dev.upload(d_tr, tr.data(), tr.size() * sizeof(gto::Triple));
    dev.upload(d_e, exps, nprim_total * sizeof(double));
    dev.upload(d_c, coefs, nprim_total * sizeof(double));
    dev.upload(d_tab, tab.data(), tab.size() * sizeof(double));
    gto::coulomb_3c(dev, d_sh, d_e, d_c, d_tab, d_tr, static_cast<int>(tr.size()), d_out, static_cast<i64>(nao) * naux, naux, 1,
                    false, nsmall);
    dev.download(out, d_out, n * sizeof(double));
  });
}

}  // extern "C"
