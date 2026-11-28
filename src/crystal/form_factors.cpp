#include "crystal/form_factors.hpp"

#include <algorithm>
#include <cmath>
#include <map>

#include "core/error.hpp"
#include "numerics/simpson.hpp"
#include "numerics/special.hpp"

namespace ldft {

double FormFactors::vloc_sr_at(const Species& sp, double q) {
  const int n = sp.msh();
  std::vector<double> aux(n);
  for (int i = 0; i < n; ++i) {
    const double r = sp.r[i];
    // sin(q r)/q = r j0(q r), finite at q = 0
    aux[i] = (r * sp.vloc[i] + sp.zval * std::erf(r)) * r * sph_bessel(0, q * r);
  }
  return simpson(n, aux.data(), sp.rab.data());
}

double FormFactors::rho_core_at(const Species& sp, double q) {
  if (!sp.nlcc) return 0.0;
  const int n = sp.msh();
  std::vector<double> aux(n);
  for (int i = 0; i < n; ++i) aux[i] = sp.r[i] * sp.r[i] * sp.rho_core[i] * sph_bessel(0, q * sp.r[i]);
  return simpson(n, aux.data(), sp.rab.data());
}

double FormFactors::rho_atom_at(const Species& sp, double q) {
  const int n = sp.msh();
  std::vector<double> aux(n);
  for (int i = 0; i < n; ++i) aux[i] = sp.rho_atom[i] * sph_bessel(0, q * sp.r[i]);
  return simpson(n, aux.data(), sp.rab.data());
}

double FormFactors::beta_at(const Species& sp, int ib, double q) {
  const int n = sp.kkbeta();
  const BetaProjector& b = sp.betas[ib];
  std::vector<double> aux(n);
  for (int i = 0; i < n; ++i) aux[i] = sp.r[i] * b.rbeta[i] * sph_bessel(b.l, q * sp.r[i]);
  return simpson(n, aux.data(), sp.rab.data());
}

double FormFactors::wfc_at(const Species& sp, int iw, double q) {
  const int n = sp.msh();
  const AtomicWfc& w = sp.wfcs[iw];
  std::vector<double> aux(n);
  for (int i = 0; i < n; ++i) aux[i] = sp.r[i] * w.rchi[i] * sph_bessel(w.l, q * sp.r[i]);
  return simpson(n, aux.data(), sp.rab.data());
}

double FormFactors::qaug_at(const Species& sp, int iq, double q) {
  // the range of the projectors, as Quantum ESPRESSO integrates the augmentation functions
  const int n = sp.kkbeta();
  const AugmentationFunction& f = sp.qfunc[iq];
  std::vector<double> aux(n);
  for (int i = 0; i < n; ++i) aux[i] = f.q[i] * sph_bessel(f.L, q * sp.r[i]);
  return simpson(n, aux.data(), sp.rab.data());
}

FormFactors::FormFactors(const Species& sp, double qmax_rho, double qmax_wfc, double dq) {
  LDFT_REQUIRE(dq > 0.0 && qmax_rho > 0.0 && qmax_wfc > 0.0, "bad form-factor table range");
  const int n_rho = static_cast<int>(std::ceil(qmax_rho / dq)) + 8;
  const int n_wfc = static_cast<int>(std::ceil(qmax_wfc / dq)) + 8;

  // Every table is  int f(r) j_l(q r) dr  on the radial mesh. The channels of equal l share their Bessel
  // values: j_l(q r) is evaluated once per l, q and r for all of them, and each channel's q-independent
  // factor f once (fifth external review, 28 Nov 2026: an ultrasoft Au species 125 -> 41 ms, tables equal
  // to 8.9e-16 over 227 UPF files). The integrands and the Simpson rule are those of the *_at functions.
  struct Channel {
    int l, nq;
    RadialTable* dest;
    std::vector<double> f, table;
  };
  std::vector<Channel> channels;
  auto add = [&](RadialTable& dest, int l, int nq, int nr, auto&& integrand) {
    std::vector<double> f(nr);
    for (int j = 0; j < nr; ++j) f[j] = integrand(j);
    channels.push_back({l, nq, &dest, std::move(f), std::vector<double>(nq)});
  };
  const int nr = sp.msh(), np = sp.kkbeta();
  // reserve: the channels are referred to by pointer below
  channels.reserve(3 + sp.betas.size() + sp.wfcs.size() + sp.qfunc.size());
  add(vloc_sr, 0, n_rho, nr, [&](int j) { return (sp.r[j] * sp.vloc[j] + sp.zval * std::erf(sp.r[j])) * sp.r[j]; });
  if (sp.nlcc) add(rho_core, 0, n_rho, nr, [&](int j) { return sp.r[j] * sp.r[j] * sp.rho_core[j]; });
  else rho_core = RadialTable(dq, std::vector<double>(n_rho, 0.0), +1);
  add(rho_atom, 0, n_rho, nr, [&](int j) { return sp.rho_atom[j]; });
  beta.resize(sp.nbeta());
  for (int ib = 0; ib < sp.nbeta(); ++ib)
    add(beta[ib], sp.betas[ib].l, n_wfc, np, [&](int j) { return sp.r[j] * sp.betas[ib].rbeta[j]; });
  wfc.resize(sp.wfcs.size());
  for (std::size_t iw = 0; iw < wfc.size(); ++iw)
    add(wfc[iw], sp.wfcs[iw].l, n_wfc, nr, [&](int j) { return sp.r[j] * sp.wfcs[iw].rchi[j]; });
  // (the range of the projectors, as Quantum ESPRESSO integrates the augmentation functions)
  qaug.resize(sp.qfunc.size());
  for (std::size_t iq = 0; iq < qaug.size(); ++iq)
    add(qaug[iq], sp.qfunc[iq].L, n_rho, np, [&](int j) { return sp.qfunc[iq].q[j]; });

  std::map<int, std::vector<Channel*>> by_l;
  for (Channel& c : channels) by_l[c.l].push_back(&c);
  const int nq_max = std::max(n_rho, n_wfc);
#pragma omp parallel
  {
    std::vector<double> jl(std::max(nr, np)), product(jl.size());
#pragma omp for schedule(static)
    for (int iq = 0; iq < nq_max; ++iq) {
      const double q = iq * dq;
      for (const auto& [l, group] : by_l) {
        int needed = 0;
        for (const Channel* c : group)
          if (iq < c->nq) needed = std::max(needed, static_cast<int>(c->f.size()));
        for (int j = 0; j < needed; ++j) jl[j] = sph_bessel(l, q * sp.r[j]);
        for (Channel* c : group) {
          if (iq >= c->nq) continue;
          const int count = static_cast<int>(c->f.size());
          for (int j = 0; j < count; ++j) product[j] = c->f[j] * jl[j];
          c->table[iq] = simpson(count, product.data(), sp.rab.data());
        }
      }
    }
  }
  for (Channel& c : channels) *c.dest = RadialTable(dq, std::move(c.table), c.l % 2 == 0 ? +1 : -1);

  {
    std::vector<double> aux(nr);
    for (int i = 0; i < nr; ++i) aux[i] = sp.r[i] * (sp.r[i] * sp.vloc[i] + sp.zval);
    vloc_g0 = simpson(nr, aux.data(), sp.rab.data());
  }
}

}  // namespace ldft
