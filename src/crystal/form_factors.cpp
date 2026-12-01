#include "crystal/form_factors.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <list>
#include <map>
#include <mutex>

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

std::vector<double> FormFactors::von_weizsaecker(const std::vector<double>& rho, const std::vector<double>& rab, int n) {
  std::vector<double> t(n, 0.0);
  if (n < 3) return t;
  double rmax = 0.0;
  for (int i = 0; i < n; ++i) rmax = std::max(rmax, rho[i]);
  // d rho / dr = (d rho / di) / (dr / di), central differences in the mesh index (one-sided at the ends);
  // zero where the density is below 1e-12 of its largest value (the tail, and a mesh's cut-off end)
  const double floor = 1e-12 * rmax;
  for (int i = 0; i < n; ++i) {
    const double c = rho[i];
    if (!(c > floor) || rab[i] <= 0.0) continue;
    double d;
    if (i == 0) d = rho[1] - rho[0];
    else if (i == n - 1) d = rho[n - 1] - rho[n - 2];
    else d = 0.5 * (rho[i + 1] - rho[i - 1]);
    d /= rab[i];
    t[i] = d * d / (8.0 * c);
  }
  return t;
}

std::vector<double> FormFactors::gaussian_smooth_radial(const std::vector<double>& f, const std::vector<double>& r,
                                                        const std::vector<double>& rab, int n, double sigma) {
  // (f * G)(r) = 2 / (sqrt(2 pi) sigma) int r' f(r') exp(-(r^2 + r'^2) / (2 sigma^2)) sinh(r r' / sigma^2) / r dr'
  const double s2 = sigma * sigma;
  const double pre = 2.0 / (std::sqrt(2.0 * 3.14159265358979323846) * sigma);
  std::vector<double> out(n, 0.0), aux(n);
  for (int i = 0; i < n; ++i) {
    const double ri = r[i];
    for (int j = 0; j < n; ++j) {
      const double rj = r[j], x = ri * rj / s2;
      double w;  // exp(-(ri^2 + rj^2) / (2 s2)) sinh(x) / ri
      if (x < 20.0) w = std::exp(-(ri * ri + rj * rj) / (2.0 * s2)) * (x > 1e-8 ? std::sinh(x) / x : 1.0) * rj / s2;
      else w = 0.5 * (std::exp(-(ri - rj) * (ri - rj) / (2.0 * s2)) - std::exp(-(ri + rj) * (ri + rj) / (2.0 * s2))) / ri;
      aux[j] = rj * f[j] * w;
    }
    out[i] = pre * simpson(n, aux.data(), rab.data());
  }
  return out;
}

std::vector<double> FormFactors::model_core_tau(const Species& sp) {
  if (!sp.nlcc) return std::vector<double>(sp.msh(), 0.0);
  const int n = sp.msh();
  std::vector<double> t = von_weizsaecker(sp.rho_core, sp.rab, n);
  if (sp.ultrasoft) return t;  // (ultrasoft and PAW: the bare form; see the header)
  return gaussian_smooth_radial(t, sp.r, sp.rab, n, kCoreTauSmoothing);
}

std::vector<double> FormFactors::core_tau_radial(const Species& sp) {
  if (!sp.nlcc) return std::vector<double>(sp.msh(), 0.0);
  if (static_cast<int>(sp.core_tau.size()) == sp.msh()) return sp.core_tau;
  return model_core_tau(sp);
}

double FormFactors::tau_core_at(const Species& sp, double q) {
  if (!sp.nlcc) return 0.0;
  const int n = sp.msh();
  const std::vector<double> tc = core_tau_radial(sp);
  std::vector<double> aux(n);
  for (int i = 0; i < n; ++i) aux[i] = sp.r[i] * sp.r[i] * tc[i] * sph_bessel(0, q * sp.r[i]);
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

namespace {

bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

// Everything the tables are made from (see the constructor and the *_at functions).
bool same_radial_data(const Species& a, const Species& b) {
  if (std::memcmp(&a.zval, &b.zval, sizeof(double)) != 0 || a.nlcc != b.nlcc || a.betas.size() != b.betas.size() ||
      a.wfcs.size() != b.wfcs.size() || a.qfunc.size() != b.qfunc.size() || !same(a.r, b.r) || !same(a.rab, b.rab) ||
      !same(a.vloc, b.vloc) || !same(a.rho_atom, b.rho_atom) || !same(a.rho_core, b.rho_core))
    return false;
  for (std::size_t i = 0; i < a.betas.size(); ++i)
    if (a.betas[i].l != b.betas[i].l || a.betas[i].cutoff_index != b.betas[i].cutoff_index ||
        !same(a.betas[i].rbeta, b.betas[i].rbeta))
      return false;
  for (std::size_t i = 0; i < a.wfcs.size(); ++i)
    if (a.wfcs[i].l != b.wfcs[i].l || !same(a.wfcs[i].rchi, b.wfcs[i].rchi)) return false;
  for (std::size_t i = 0; i < a.qfunc.size(); ++i)
    if (a.qfunc[i].L != b.qfunc[i].L || !same(a.qfunc[i].q, b.qfunc[i].q)) return false;
  return true;
}

RadialTable leading(const RadialTable& t, int n) {
  return RadialTable(t.dq(), std::vector<double>(t.values().begin(), t.values().begin() + n), t.parity());
}

FormFactors leading(const FormFactors& t, int n_rho, int n_wfc) {
  FormFactors f;
  f.vloc_g0 = t.vloc_g0;
  f.vloc_sr = leading(t.vloc_sr, n_rho);
  f.rho_core = leading(t.rho_core, n_rho);
  f.tau_core = leading(t.tau_core, n_rho);
  f.rho_atom = leading(t.rho_atom, n_rho);
  for (const RadialTable& x : t.beta) f.beta.push_back(leading(x, n_wfc));
  for (const RadialTable& x : t.wfc) f.wfc.push_back(leading(x, n_wfc));
  for (const RadialTable& x : t.qaug) f.qaug.push_back(leading(x, n_rho));
  return f;
}

std::size_t kept_bytes(const Species& s, const FormFactors& t) {
  std::size_t n = s.r.size() + s.rab.size() + s.vloc.size() + s.rho_atom.size() + s.rho_core.size() + s.dij.size() +
                  s.qqq.size();
  for (const auto& b : s.betas) n += b.rbeta.size();
  for (const auto& w : s.wfcs) n += w.rchi.size();
  for (const auto& q : s.qfunc) n += q.q.size();
  n += t.rho_atom.size() + t.vloc_sr.size() + t.rho_core.size() + t.tau_core.size();
  for (const RadialTable& x : t.beta) n += x.size();
  for (const RadialTable& x : t.wfc) n += x.size();
  for (const RadialTable& x : t.qaug) n += x.size();
  return n * sizeof(double);
}

struct KeptTables {
  Species species;
  FormFactors tables;
  int n_rho, n_wfc;
  double dq;
  std::size_t bytes;
};

}  // namespace

FormFactors FormFactors::cached(const Species& sp, double qmax_rho, double qmax_wfc, double dq) {
  LDFT_REQUIRE(dq > 0.0 && qmax_rho > 0.0 && qmax_wfc > 0.0, "bad form-factor table range");
  const int n_rho = static_cast<int>(std::ceil(qmax_rho / dq)) + 8;  // as the constructor sizes them
  const int n_wfc = static_cast<int>(std::ceil(qmax_wfc / dq)) + 8;
  static std::mutex guard;
  static std::list<KeptTables> kept;
  static std::size_t total = 0;
  const auto serves = [&](const KeptTables& k) {
    return k.dq == dq && k.n_rho >= n_rho && k.n_wfc >= n_wfc && same_radial_data(sp, k.species);
  };
  {
    const std::lock_guard<std::mutex> lock(guard);
    const auto it = std::find_if(kept.begin(), kept.end(), serves);
    if (it != kept.end()) {
      kept.splice(kept.begin(), kept, it);  // most recently used first
      return it->n_rho == n_rho && it->n_wfc == n_wfc ? it->tables : leading(it->tables, n_rho, n_wfc);
    }
  }
  FormFactors f(sp, qmax_rho, qmax_wfc, dq);  // outside the lock: two threads may both build a new species
  const std::size_t bytes = kept_bytes(sp, f);
  constexpr std::size_t max_bytes = std::size_t(32) << 20, max_entries = 16;
  if (bytes <= max_bytes) {
    const std::lock_guard<std::mutex> lock(guard);
    if (std::none_of(kept.begin(), kept.end(), serves)) {
      while (!kept.empty() && (total + bytes > max_bytes || kept.size() >= max_entries)) {
        total -= kept.back().bytes;
        kept.pop_back();
      }
      kept.push_front({sp, f, n_rho, n_wfc, dq, bytes});
      total += bytes;
    }
  }
  return f;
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
  channels.reserve(4 + sp.betas.size() + sp.wfcs.size() + sp.qfunc.size());
  add(vloc_sr, 0, n_rho, nr, [&](int j) { return (sp.r[j] * sp.vloc[j] + sp.zval * std::erf(sp.r[j])) * sp.r[j]; });
  if (sp.nlcc) add(rho_core, 0, n_rho, nr, [&](int j) { return sp.r[j] * sp.r[j] * sp.rho_core[j]; });
  else rho_core = RadialTable(dq, std::vector<double>(n_rho, 0.0), +1);
  if (sp.nlcc) {
    const std::vector<double> tc = core_tau_radial(sp);
    add(tau_core, 0, n_rho, nr, [&](int j) { return sp.r[j] * sp.r[j] * tc[j]; });
  } else {
    tau_core = RadialTable(dq, std::vector<double>(n_rho, 0.0), +1);
  }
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
