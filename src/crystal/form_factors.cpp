#include "crystal/form_factors.hpp"

#include <cmath>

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

  std::vector<double> v(n_rho), c(n_rho), a(n_rho);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n_rho; ++i) {
    v[i] = vloc_sr_at(sp, i * dq);
    c[i] = rho_core_at(sp, i * dq);
    a[i] = rho_atom_at(sp, i * dq);
  }
  vloc_sr = RadialTable(dq, std::move(v), +1);
  rho_core = RadialTable(dq, std::move(c), +1);
  rho_atom = RadialTable(dq, std::move(a), +1);

  {
    const int n = sp.msh();
    std::vector<double> aux(n);
    for (int i = 0; i < n; ++i) aux[i] = sp.r[i] * (sp.r[i] * sp.vloc[i] + sp.zval);
    vloc_g0 = simpson(n, aux.data(), sp.rab.data());
  }

  beta.resize(sp.nbeta());
  for (int ib = 0; ib < sp.nbeta(); ++ib) {
    std::vector<double> t(n_wfc);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n_wfc; ++i) t[i] = beta_at(sp, ib, i * dq);
    beta[ib] = RadialTable(dq, std::move(t), sp.betas[ib].l % 2 == 0 ? +1 : -1);
  }
  qaug.resize(sp.qfunc.size());
  for (int iq = 0; iq < static_cast<int>(sp.qfunc.size()); ++iq) {
    std::vector<double> t(n_rho);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n_rho; ++i) t[i] = qaug_at(sp, iq, i * dq);
    qaug[iq] = RadialTable(dq, std::move(t), sp.qfunc[iq].L % 2 == 0 ? +1 : -1);
  }
  wfc.resize(sp.wfcs.size());
  for (int iw = 0; iw < static_cast<int>(sp.wfcs.size()); ++iw) {
    std::vector<double> t(n_wfc);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n_wfc; ++i) t[i] = wfc_at(sp, iw, i * dq);
    wfc[iw] = RadialTable(dq, std::move(t), sp.wfcs[iw].l % 2 == 0 ? +1 : -1);
  }
}

}  // namespace ldft
