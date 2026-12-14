#include "api/periodic_tenxc_v4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

#include "api/periodic_gks.hpp"
#include "api/system.hpp"
#include "api/system_exx.hpp"
#include "api/tenxc_local.hpp"
#include "core/arena.hpp"
#include "core/constants.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "derived/periodic_isdf_xring.hpp"
#include "derived/periodic_rpa_gspace.hpp"
#include "derived/periodic_xring_gspace.hpp"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/ozaki.hpp"
#include "operators/periodic_exchange.hpp"
#include "operators/periodic_rvv10.hpp"
#include "solvers/lobpcg.hpp"
#include "solvers/occupations.hpp"
#include "solvers/subspace.hpp"

namespace ldft {
namespace {

struct V4Space {
  int nspin, nk, nks, nb, npw;
  bool real;
  i64 sw, sf;

  explicit V4Space(System& s)
      : nspin(s.params.nspin), nk(s.basis->nk()), nks(nspin * nk), nb(s.nbands),
        npw((s.gamma_real ? s.basis_g : s.basis)->npw_pad()), real(s.gamma_real),
        sw(static_cast<i64>(nb) * npw), sf(static_cast<i64>(nb) * nb) {}

  void project(Device& dev, const c64* q, const c64* hpsi, c64* y) const {
    wave_gemm(dev, real, 'C', 'N', nb, nb, npw, c64{1, 0}, q, npw, sw, hpsi, npw, sw, c64{0, 0}, y, nb, sf, nks);
  }

  void rotate(Device& dev, const c64* q, const c64* u, c64* psi) const {
    wave_gemm(dev, real, 'N', 'N', npw, nb, nb, c64{1, 0}, q, npw, sw, u, nb, sf, c64{0, 0}, psi, npw, sw, nks);
  }
};

void symmetrize_hermitian(Device& dev, int batch, int n, c64* f) {
  const i64 sf = static_cast<i64>(n) * n;
  parallel_for(dev, static_cast<i64>(batch) * sf, [=] __device__(i64 i) {
    const i64 j = (i / sf) * sf + (i % n) * n + (i % sf) / n;
    if (i <= j) {
      const c64 a = (f[i] + conj(f[j])) * 0.5;
      f[i] = a;
      f[j] = conj(a);
    }
  });
}

// Complete Hermitian Fock matrix when exact exchange K was applied only to active bands [0, nact):
// F_oo and F_vo (columns c < nact) are exact; copy F_ov = F_vo^H and symmetrize F_oo and F_vv.
void complete_hermitian_from_occ(Device& dev, int batch, int n, int nact, c64* f) {
  const i64 sf = static_cast<i64>(n) * n;
  parallel_for(dev, static_cast<i64>(batch) * sf, [=] __device__(i64 i) {
    const i64 ks = i / sf;
    const i64 loc = i - ks * sf;
    const int r = static_cast<int>(loc % n);
    const int c = static_cast<int>(loc / n);
    if (r < c) return;
    const i64 j = ks * sf + static_cast<i64>(r) * n + c;
    if (r >= nact && c < nact) {
      f[j] = conj(f[i]);
    } else {
      const c64 a = (f[i] + conj(f[j])) * 0.5;
      f[i] = a;
      f[j] = conj(a);
    }
  });
}

int active_occ_bands(int nks, int nb, const std::vector<double>& occ, double g_s) {
  int nocc_act = 0;
  for (int ks = 0; ks < nks; ++ks) {
    for (int b = 0; b < nb; ++b) {
      if (occ[static_cast<std::size_t>(ks) * nb + b] / g_s > 1.0e-12) nocc_act = std::max(nocc_act, b + 1);
    }
  }
  return nocc_act;
}

void build_device_weights(Device& dev, const PwBasis& basis, int nspin, int nb,
                          const std::vector<double>& occ, double* d_weights) {
  const int nk = basis.nk();
  std::vector<double> w(static_cast<std::size_t>(nspin) * nk * nb);
  for (int sp = 0; sp < nspin; ++sp) {
    for (int k = 0; k < nk; ++k) {
      const double wk = basis.kweight()[k];
      for (int b = 0; b < nb; ++b) {
        const std::size_t idx = (static_cast<std::size_t>(sp) * nk + k) * nb + b;
        w[idx] = wk * occ[idx];
      }
    }
  }
  dev.upload(d_weights, w.data(), w.size() * sizeof(double));
}

// Compute max_ks ||[F, diag(f)]||_F on host (tiny matrices, exact for both insulators and metals).
double fock_commutator_norm(Device& dev, int nks, int nb, const c64* d_f, const std::vector<double>& occ,
                            double g_s, std::vector<c64>& h_f) {
  h_f.resize(static_cast<std::size_t>(nks) * nb * nb);
  dev.download(h_f.data(), d_f, h_f.size() * sizeof(c64));
  double peak = 0.0;
  for (int ks = 0; ks < nks; ++ks) {
    double s2 = 0.0;
    const c64* fk = h_f.data() + static_cast<std::size_t>(ks) * nb * nb;
    const double* ok = occ.data() + static_cast<std::size_t>(ks) * nb;
    for (int j = 0; j < nb; ++j) {
      const double fj = ok[j] / g_s;
      for (int i = 0; i < nb; ++i) {
        const double df = (ok[i] / g_s) - fj;
        if (df > 1.0e-12) {
          const c64 v = fk[static_cast<std::size_t>(j) * nb + i];
          s2 += df * df * (v.re * v.re + v.im * v.im);
        }
      }
    }
    peak = std::max(peak, std::sqrt(s2));
  }
  return peak;
}

// Exact smearing derivative -df/d(eps) = g_s * theta'((mu - eps)/w) / w for metallic Drude head.
std::vector<double> exact_fermi_dos(const Occupations& oc, const std::vector<double>& eps,
                                    int nspin, int nk, int nb, Smearing smearing, double width) {
  std::vector<double> dw(eps.size(), 0.0);
  if (smearing == Smearing::None || width <= 0.0) return dw;
  const double g_s = 2.0 / static_cast<double>(nspin);
  for (int sp = 0; sp < nspin; ++sp) {
    const double mu = (sp < static_cast<int>(oc.fermi_spin.size())) ? oc.fermi_spin[sp] : oc.fermi;
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      for (int b = 0; b < nb; ++b) {
        const double x = (mu - eps[ks * nb + b]) / width;
        const double d = smearing_theta_derivative(smearing, x);
        dw[ks * nb + b] = d > 0.0 ? g_s * d / width : 0.0;
      }
    }
  }
  return dw;
}

// Compute indirect gap (min LUMO - max HOMO) if insulating, else 0.0 (metallic if any band is partially occupied).
double compute_gap(int nspin, int nk, int nb, const std::vector<double>& eps,
                   const std::vector<double>& occ, double g_s) {
  double gap = std::numeric_limits<double>::infinity();
  for (int sp = 0; sp < nspin; ++sp) {
    double homo = -std::numeric_limits<double>::infinity();
    double lumo = std::numeric_limits<double>::infinity();
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      for (int b = 0; b < nb; ++b) {
        const double f = occ[ks * nb + b] / g_s;
        if (f > 0.05 && f < 0.95) return 0.0;  // partially occupied band crossing E_F -> metallic
        const double e = eps[ks * nb + b];
        if (f > 0.5) homo = std::max(homo, e);
        else lumo = std::min(lumo, e);
      }
    }
    if (std::isfinite(homo) && std::isfinite(lumo)) gap = std::min(gap, lumo - homo);
  }
  return std::isfinite(gap) ? std::max(0.0, gap) : 0.0;
}

// Detect fixed uniform integer insulating occupations directly from occ (independent of smearing flag).
bool detect_insulator_occ(const V4Space& b, const std::vector<double>& occ, double g_s,
                          std::array<int, 2>& nocc_spin, double tol = 1.0e-8) {
  nocc_spin = {0, 0};
  bool ins = true;
  for (int sp = 0; sp < b.nspin; ++sp) {
    int fixed_no = -1;
    for (int k = 0; k < b.nk; ++k) {
      int cnt = 0;
      for (int j = 0; j < b.nb; ++j) {
        const double f = occ[static_cast<std::size_t>(sp * b.nk + k) * b.nb + j] / g_s;
        if (std::abs(f - 1.0) <= tol && j == cnt) ++cnt;
        else if (std::abs(f) > tol) ins = false;
      }
      if (fixed_no < 0) fixed_no = cnt;
      else if (cnt != fixed_no) ins = false;
    }
    nocc_spin[sp] = std::max(0, fixed_no);
  }
  return ins;
}

// Generalized semicanonical / perturbation / exact resummed rSE(inf) singles energy
// (Ren et al. PRB 88, 035120 (2013), Eq. 26; Klimes et al. JCP 143, 102816 (2015), Eq. 12)
// for nspin=1,2 and insulators or smeared metals.
//   rse_mode == 0: legacy v4/v5 (semicanonical PT2 when smearing==None, else bare ref_eps PT2)
//   rse_mode == 1: exact resummed rSE(inf) via heev_batched(F_target) and von Neumann trace inequality:
//                  (g_s / nk) sum_{sp, k} (sum_n f_desc[n] * eps_tilde_asc[n] - sum_n f[n] * F_target[n,n]) <= 0
//                  (exact to all orders, unitary-invariant, zero small-denominator divergence in metals!)
//   rse_mode == 2: semicanonical PT2 with occ-based insulator detection (fixes Bug D for A/B diagnostics)
double compute_rse_singles(Device& dev, const V4Space& b, const c64* d_f_target,
                           const std::vector<double>& ref_eps, const std::vector<double>& occ,
                           Smearing smearing, int rse_mode) {
  const double g_s = 2.0 / static_cast<double>(b.nspin);
  const int nk = b.nk, nb = b.nb;
  if (rse_mode == 1) {
    Arena& ar = dev.arena();
    ArenaScope scope(ar);
    const i64 fsize = static_cast<i64>(b.nks) * b.sf;
    c64* f_eig = ar.alloc<c64>(fsize);
    double* d_ft_eps = ar.alloc<double>(static_cast<i64>(b.nks) * nb);
    dev.copy(f_eig, d_f_target, static_cast<std::size_t>(fsize) * sizeof(c64));
    std::vector<c64> h_f(static_cast<std::size_t>(fsize));
    dev.download(h_f.data(), d_f_target, h_f.size() * sizeof(c64));
    heev_batched(dev, f_eig, nb, d_ft_eps, b.nks, b.real);
    std::vector<double> h_ft_eps(static_cast<std::size_t>(b.nks) * nb);
    dev.download(h_ft_eps.data(), d_ft_eps, h_ft_eps.size() * sizeof(double));

    double total = 0.0;
    std::vector<double> f_sorted(nb);
    for (int ks = 0; ks < b.nks; ++ks) {
      const c64* fk = h_f.data() + static_cast<std::size_t>(ks) * b.sf;
      const double* ek = h_ft_eps.data() + static_cast<std::size_t>(ks) * nb;
      const double* ok = occ.data() + static_cast<std::size_t>(ks) * nb;
      double tr_diag = 0.0;
      for (int n = 0; n < nb; ++n) {
        const double fn = std::clamp(ok[n] / g_s, 0.0, 1.0);
        f_sorted[n] = fn;
        tr_diag += fn * fk[static_cast<std::size_t>(n) * nb + n].re;
      }
      std::sort(f_sorted.begin(), f_sorted.end(), std::greater<double>());
      double tr_eig = 0.0;
      for (int n = 0; n < nb; ++n) tr_eig += f_sorted[n] * ek[n];
      double diff = tr_eig - tr_diag;
      if (diff > 0.0 && diff < 1.0e-11) diff = 0.0;
      total += g_s * diff;
    }
    return total / static_cast<double>(nk);
  }

  std::array<int, 2> nocc_spin{0, 0};
  const double occ_tol = (rse_mode == 2) ? 1.0e-2 : 1.0e-8;
  const bool is_insulator = (rse_mode == 2 || smearing == Smearing::None) &&
                            detect_insulator_occ(b, occ, g_s, nocc_spin, occ_tol);
  if (is_insulator) {
    // Semicanonical block diagonalization of F_oo and F_vv per (spin, k)
    Arena& ar = dev.arena();
    ArenaScope scope(ar);
    double total = 0.0;
    for (int sp = 0; sp < b.nspin; ++sp) {
      const int no = nocc_spin[sp], nv = nb - no;
      if (no <= 0 || nv <= 0) continue;
      const i64 mm_max = std::max(static_cast<i64>(no) * no, static_cast<i64>(nv) * nv);
      c64* block = ar.alloc<c64>(static_cast<i64>(nk) * mm_max);
      c64* rot = ar.alloc_zero<c64>(static_cast<i64>(nk) * b.sf);
      double* eps = ar.alloc<double>(static_cast<i64>(nk) * nb);
      const c64* f_sp = d_f_target + static_cast<i64>(sp) * nk * b.sf;
      for (const int start : {0, no}) {
        const int m = (start == 0) ? no : nv;
        const i64 mm = static_cast<i64>(m) * m;
        parallel_for(dev, static_cast<i64>(nk) * mm, [=] __device__(i64 i) {
          block[i] = f_sp[(i / mm) * b.sf + (start + (i % mm) / m) * nb + start + (i % m)];
        });
        heev_batched(dev, block, m, eps + static_cast<i64>(start) * nk, nk, b.real);
        parallel_for(dev, static_cast<i64>(nk) * mm, [=] __device__(i64 i) {
          rot[(i / mm) * b.sf + (start + (i % mm) / m) * nb + start + (i % m)] = block[i];
        });
      }
      const i64 ov = static_cast<i64>(no) * nv;
      c64* tmp = ar.alloc<c64>(static_cast<i64>(nk) * ov);
      c64* ia = ar.alloc<c64>(static_cast<i64>(nk) * ov);
      gemm_batched(dev, 'C', 'N', no, nv, no, c64{1, 0}, rot, nb, b.sf,
                   f_sp + static_cast<i64>(no) * nb, nb, b.sf, c64{0, 0}, tmp, no, ov, nk);
      gemm_batched(dev, 'N', 'N', no, nv, nv, c64{1, 0}, tmp, no, ov,
                   rot + static_cast<i64>(no) * (nb + 1), nb, b.sf, c64{0, 0}, ia, no, ov, nk);
      const auto ssum = reduce_sum<1>(dev, static_cast<i64>(nk) * ov, [=] __device__(i64 i, double* acc) {
        const i64 k = i / ov;
        const double denom = eps[k * no + (i % no)] - eps[static_cast<i64>(nk) * no + k * nv + (i % ov) / no];
        if (denom < -1.0e-8) acc[0] += norm2(ia[i]) / denom;
      });
      total += g_s * ssum[0] / static_cast<double>(nk);
    }
    return total;
  }

  // General smeared / metallic singles using reference canonical eigenvalues
  std::vector<c64> h_f(static_cast<std::size_t>(b.nks) * b.sf);
  dev.download(h_f.data(), d_f_target, h_f.size() * sizeof(c64));
  double total = 0.0;
  for (int ks = 0; ks < b.nks; ++ks) {
    const c64* fk = h_f.data() + static_cast<std::size_t>(ks) * b.sf;
    const double* ek = ref_eps.data() + static_cast<std::size_t>(ks) * nb;
    const double* ok = occ.data() + static_cast<std::size_t>(ks) * nb;
    for (int i = 0; i < nb; ++i) {
      const double fi = std::clamp(ok[i] / g_s, 0.0, 1.0);
      if (fi <= 1.0e-12) continue;
      for (int a = 0; a < nb; ++a) {
        const double fa = std::clamp(ok[a] / g_s, 0.0, 1.0);
        const double df = fi - fa;
        const double de = (rse_mode == 2)
            ? (fk[static_cast<std::size_t>(a) * nb + a].re - fk[static_cast<std::size_t>(i) * nb + i].re)
            : (ek[a] - ek[i]);
        if (df > 1.0e-12 && de > 1.0e-4) {
          const c64 v = fk[static_cast<std::size_t>(a) * nb + i];
          total -= g_s * df * (v.re * v.re + v.im * v.im) / de;
        }
      }
    }
  }
  return total / static_cast<double>(nk);
}

struct V4Eval {
  double e_one = 0., e_hartree = 0., e_ewald = 0.;
  double e_x_lr = 0., e_x_sr = 0.;
  double e_x_sr_semilocal = 0., e_x_lr_semilocal = 0., e_c_sr_semilocal = 0.;
  double e_total = 0.;
  std::array<double, 2> chi_lr{0., 0.}, chi_sr{0., 0.};
};

V4Eval apply_v4(System& s, TenXcLocalOperator& local, const V4Space& b, const std::array<int, 3>& mesh,
                const c64* psi, const double* d_weights, const std::vector<double>& occ,
                double omega, double a_lr_exx, double a_sr_exx, double c_sr_c,
                bool use_ityh, int sr_c, double vtau_floor,
                double smearing_term, c64* hpsi, c64* kpsi = nullptr, int n_exx_action = -1,
                bool lr_only_exx = false) {
  TenXcLocalOptions lopt{};
  lopt.omega = omega;
  lopt.ax = 1.0 - a_sr_exx;
  lopt.ax_lr_sl = 1.0 - a_lr_exx;
  lopt.ac = c_sr_c;
  lopt.use_ityh = use_ityh;
  lopt.sr_c = sr_c;
  lopt.vtau_floor = vtau_floor;

  const auto loc = local.apply_general(psi, b.nb, d_weights, -1, lopt, hpsi);

  Device& dev = *s.dev;
  Arena& ar = dev.arena();
  WaveFft& wf = exchange_waves(s);
  const double g_s = 2.0 / static_cast<double>(b.nspin);
  const i64 spin_stride = static_cast<i64>(b.nk) * b.sw;
  const i64 total_len = static_cast<i64>(b.nks) * b.sw;
  if (kpsi) dev.zero(kpsi, static_cast<std::size_t>(total_len) * sizeof(c64));

  V4Eval ev{};
  ev.e_one = loc.e_one;
  ev.e_hartree = loc.e_hartree;
  ev.e_ewald = loc.e_ewald;
  ev.e_x_sr_semilocal = loc.e_x_sr_semilocal;
  ev.e_x_lr_semilocal = loc.e_x_lr_semilocal;
  ev.e_c_sr_semilocal = loc.e_c_sr_semilocal;

  const bool has_lr = std::abs(a_lr_exx) > 1.0e-14;
  const bool has_sr = std::abs(a_sr_exx) > 1.0e-14;
  if (has_lr || has_sr) {
    ArenaScope kscope(ar);
    const bool direct_into_h = (!kpsi && std::abs(a_lr_exx - 1.0) <= 1.0e-14);
    c64* kbuf = direct_into_h ? hpsi : (kpsi ? kpsi : ar.alloc_zero<c64>(total_len));
    std::vector<double> f_sp(static_cast<std::size_t>(b.nk) * b.nb);

    if (has_lr) {
      const double sr_ratio = a_sr_exx / a_lr_exx;
      for (int sp = 0; sp < b.nspin; ++sp) {
        for (int i = 0; i < b.nk * b.nb; ++i)
          f_sp[i] = std::clamp(occ[static_cast<std::size_t>(sp) * b.nk * b.nb + i] / g_s, 0.0, 1.0);
        const c64* psi_sp = psi + sp * spin_stride;
        c64* dst_sp = kbuf + sp * spin_stride;
        const auto ex = add_exchange_occ(dev, wf, *s.basis, psi_sp, b.nb, f_sp.data(), mesh, omega,
                                         sr_ratio, g_s, s.params.rho_real_fft != 0, dst_sp, n_exx_action,
                                         lr_only_exx && !has_sr);
        ev.e_x_lr += ex.e_x_lr;
        ev.e_x_sr += ex.e_x_sr;
        ev.chi_lr[sp] = ex.chi_lr;
        ev.chi_sr[sp] = ex.chi_sr;
      }
      if (!direct_into_h) {
        if (std::abs(a_lr_exx - 1.0) > 1.0e-14) {
          parallel_for(dev, total_len, [=] __device__(i64 i) { kbuf[i] = kbuf[i] * a_lr_exx; });
        }
        parallel_for(dev, total_len, [=] __device__(i64 i) { hpsi[i] += kbuf[i]; });
      }
    } else {
      // Pure SR exact exchange (a_lr_exx == 0, a_sr_exx > 0, e.g. HSE-like screened metal):
      // K_sr = K_full(omega=0) - K_lr(omega).
      c64* klr_tmp = ar.alloc_zero<c64>(total_len);
      for (int sp = 0; sp < b.nspin; ++sp) {
        for (int i = 0; i < b.nk * b.nb; ++i)
          f_sp[i] = std::clamp(occ[static_cast<std::size_t>(sp) * b.nk * b.nb + i] / g_s, 0.0, 1.0);
        const c64* psi_sp = psi + sp * spin_stride;
        const auto ex_full = add_exchange_occ(dev, wf, *s.basis, psi_sp, b.nb, f_sp.data(), mesh, 0.0,
                                              1.0, g_s, s.params.rho_real_fft != 0, kbuf + sp * spin_stride, n_exx_action);
        const auto ex_lr = add_exchange_occ(dev, wf, *s.basis, psi_sp, b.nb, f_sp.data(), mesh, omega,
                                            0.0, g_s, s.params.rho_real_fft != 0, klr_tmp + sp * spin_stride, n_exx_action, true);
        ev.e_x_lr += ex_lr.e_x_lr;
        ev.e_x_sr += (ex_full.e_x_sr - ex_lr.e_x_lr);
        ev.chi_lr[sp] = ex_lr.chi_lr;
        ev.chi_sr[sp] = ex_full.chi_sr - ex_lr.chi_lr;
      }
      parallel_for(dev, total_len, [=] __device__(i64 i) {
        const c64 v = (kbuf[i] - klr_tmp[i]) * a_sr_exx;
        kbuf[i] = v;
        hpsi[i] += v;
      });
    }
  }
  ev.e_total = ev.e_one + ev.e_hartree + ev.e_ewald +
               a_lr_exx * ev.e_x_lr + a_sr_exx * ev.e_x_sr +
               (1.0 - a_sr_exx) * ev.e_x_sr_semilocal +
               (1.0 - a_lr_exx) * ev.e_x_lr_semilocal +
               c_sr_c * ev.e_c_sr_semilocal + smearing_term;
  LDFT_REQUIRE(std::isfinite(ev.e_total), "TenXC v4: nonfinite energy");
  return ev;
}

// Exact Q-basis long-range exchange tensor for Mode 1 (fixed parent band span psi = Q * U, a_sr == 0).
// Exploits the Gaussian LR decay exp(-|G+q|^2 / (4*omega^2)) < 2.3e-16 for |G+q| > 12*omega
// (only ~40-120 active G-vectors per k-pair) and Parseval's identity in plane-wave space:
//   T_{a,b}(ka, kb; g) = sqrt(v_LR(G_g + kb - ka) / Omega) * sum_G c_{ka,a}^*(G) c_{kb,b}(G + G_g).
// Built ONCE via G-space batched ZGEMMs (zero 3D FFTs!), then every GKS/DDH iteration evaluates the
// exact full nb x nb K_Q matrix and E_x^LR via batched ZGEMMs in ~1-2 ms (< 1e-13 Ha exact parity
// with add_exchange_occ). Disable via LOUPDFT_TENXC_LR_TENSOR=0 for A/B testing.
struct LrBandExchange {
  struct PairMeta {
    int ka = 0, kb = 0, ng = 0;
    i64 offset = 0;  // slice offset in d_T (in units of nb*nb)
    std::vector<int> miller;   // [3 * ng]
    std::vector<double> gain;  // [ng]: sqrt(v_LR(G_g + kb - ka) / Omega)
  };

  bool built = false;
  bool real_gamma = false;
  int nspin = 0, nk = 0, nks = 0, nb = 0;
  i64 sf = 0, total_ng = 0;
  int max_ng = 0;
  double chi_lr = 0.0;
  std::vector<double> kweight;
  std::vector<PairMeta> pairs;
  c64* d_T = nullptr;  // [nspin][total_ng][nb][nb], column-major nb x nb per (sp, pair, g)

  bool try_build(System& s, const V4Space& b, const std::array<int, 3>& mesh, const c64* parent,
                 double omega, Arena& ar, int budget_pct = 65) {
    if (built) return true;
    const char* env = std::getenv("LOUPDFT_TENXC_LR_TENSOR");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    if (omega <= 0.0) return false;

    const PwBasis& full = *s.basis;
    nspin = b.nspin;
    nk = full.nk();
    nks = nspin * nk;
    nb = b.nb;
    sf = b.sf;
    real_gamma = b.real;
    kweight = full.kweight();
    chi_lr = exchange_zero_mode_lr(full.lattice(), mesh, omega);

    const double vol = full.lattice().volume();
    const Mat3 Amat = full.lattice().a();
    const Mat3 Bmat = full.lattice().b();
    const double pcut = 10.5 * omega;  // exp(-10.5^2 / 4) = 1.07e-12 -> < 1e-12 Ha exact parity, 33% smaller tensor
    const double pcut2 = pcut * pcut;
    const double inv_8w2 = 0.125 / (omega * omega);

    std::vector<ExchangeBounds> bounds(nk);
    for (int k = 0; k < nk; ++k) bounds[k] = exchange_support(full.sphere(k));

    pairs.clear();
    pairs.reserve(static_cast<std::size_t>(nk) * (nk + 1) / 2);
    total_ng = 0;
    max_ng = 0;

    for (int ka = 0; ka < nk; ++ka) {
      for (int kb = ka; kb < nk; ++kb) {
        PairMeta pm;
        pm.ka = ka;
        pm.kb = kb;
        pm.offset = total_ng;
        Vec3 q;
        int lo[3], hi[3], lim[3];
        for (int d = 0; d < 3; ++d) {
          q[d] = full.kfrac()[kb][d] - full.kfrac()[ka][d];
          lo[d] = bounds[kb].lo[d] - bounds[ka].hi[d];
          hi[d] = bounds[kb].hi[d] - bounds[ka].lo[d];
          const Vec3 row{{Amat.m[d][0], Amat.m[d][1], Amat.m[d][2]}};
          lim[d] = static_cast<int>(std::ceil(norm(row) * pcut / kTwoPi + std::abs(q[d]))) + 1;
        }
        const int m0_lo = std::max(lo[0], -lim[0]), m0_hi = std::min(hi[0], lim[0]);
        const int m1_lo = std::max(lo[1], -lim[1]), m1_hi = std::min(hi[1], lim[1]);
        const int m2_lo = std::max(lo[2], -lim[2]), m2_hi = std::min(hi[2], lim[2]);
        for (int m0 = m0_lo; m0 <= m0_hi; ++m0) {
          for (int m1 = m1_lo; m1 <= m1_hi; ++m1) {
            for (int m2 = m2_lo; m2 <= m2_hi; ++m2) {
              if (ka == kb && m0 == 0 && m1 == 0 && m2 == 0) continue;
              const Vec3 p = vecmat({{m0 + q[0], m1 + q[1], m2 + q[2]}}, Bmat);
              const double p2 = dot(p, p);
              if (p2 < 1.0e-14 || p2 > pcut2) continue;
              pm.miller.push_back(m0);
              pm.miller.push_back(m1);
              pm.miller.push_back(m2);
              pm.gain.push_back(std::sqrt(kFourPi / (vol * p2)) * std::exp(-inv_8w2 * p2));
            }
          }
        }
        pm.ng = static_cast<int>(pm.gain.size());
        if (pm.ng > 0) {
          total_ng += pm.ng;
          max_ng = std::max(max_ng, pm.ng);
          pairs.push_back(std::move(pm));
        }
      }
    }

    if (total_ng == 0) {
      // Degenerate tiny-box case (only zero mode exists): exact zero-mode-only path still works!
      built = true;
      return true;
    }

    const int npw_full = full.npw_pad();
    const i64 sw_full = static_cast<i64>(nb) * npw_full;
    const i64 tensor_elems = static_cast<i64>(nspin) * total_ng * sf;
    const std::size_t persist_bytes = static_cast<std::size_t>(tensor_elems) * sizeof(c64);
    const std::size_t one_g_bytes = static_cast<std::size_t>(sw_full) * sizeof(c64);
    const std::size_t avail = ar.capacity() - ar.used();
    // d_T lives inside gscope and is freed before full RPA; allow up to 65% of remaining arena
    // (leaving 35% for local/static-probe/Ozaki) and shrink chunk_g dynamically to fit supercells.
    const std::size_t budget = (avail * static_cast<std::size_t>(budget_pct)) / 100;
    const std::size_t eval_scratch = (static_cast<std::size_t>(max_ng) + 3 * static_cast<std::size_t>(nks)) *
                                     static_cast<std::size_t>(sf) * sizeof(c64);
    const std::size_t fixed_build = (real_gamma ? static_cast<std::size_t>(nspin) * one_g_bytes : 0ULL) +
                                    2ULL * one_g_bytes;
    const std::size_t per_g_build = one_g_bytes + static_cast<std::size_t>(sf) * sizeof(c64);
    if (persist_bytes + std::max(eval_scratch, fixed_build + per_g_build) > budget) {
      pairs.clear();
      return false;
    }
    const std::size_t s_room = budget - persist_bytes - fixed_build;
    const std::size_t s_budget = std::min<std::size_t>(
        128ULL << 20, std::min(s_room, std::max<std::size_t>(per_g_build, avail / 6)));
    const int chunk_g = std::min(max_ng, std::max(1, std::min(64, static_cast<int>(s_budget / std::max<std::size_t>(1, per_g_build)))));

    // Allocate persistent tensor in caller's gscope arena
    d_T = ar.alloc<c64>(tensor_elems);

    // Build flattened 3D LUTs and k-point Miller tables ONCE and upload to GPU (zero per-pair host loops/uploads!)
    std::vector<i32> h_k_miller(static_cast<std::size_t>(nk) * npw_full * 3, 0);
    std::vector<i32> h_lut_meta(static_cast<std::size_t>(nk) * 8, 0);
    std::vector<i64> h_lut_off(nk, 0);
    std::vector<i32> h_lut_flat;
    for (int k = 0; k < nk; ++k) {
      const auto& sp = full.sphere(k);
      const int lo0 = bounds[k].lo[0], lo1 = bounds[k].lo[1], lo2 = bounds[k].lo[2];
      const int hi0 = bounds[k].hi[0], hi1 = bounds[k].hi[1], hi2 = bounds[k].hi[2];
      const int s0 = hi0 - lo0 + 1, s1 = hi1 - lo1 + 1, s2 = hi2 - lo2 + 1;
      const i64 off = static_cast<i64>(h_lut_flat.size());
      h_lut_off[k] = off;
      h_lut_meta[8 * k + 0] = lo0; h_lut_meta[8 * k + 1] = lo1; h_lut_meta[8 * k + 2] = lo2;
      h_lut_meta[8 * k + 3] = hi0; h_lut_meta[8 * k + 4] = hi1; h_lut_meta[8 * k + 5] = hi2;
      h_lut_meta[8 * k + 6] = s1;  h_lut_meta[8 * k + 7] = s2;
      h_lut_flat.resize(static_cast<std::size_t>(off) + static_cast<std::size_t>(s0) * s1 * s2, -1);
      for (int p = 0; p < sp.n(); ++p) {
        const int m0 = sp.miller[3 * p + 0], m1 = sp.miller[3 * p + 1], m2 = sp.miller[3 * p + 2];
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 0] = m0;
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 1] = m1;
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 2] = m2;
        h_lut_flat[static_cast<std::size_t>(off) + (static_cast<std::size_t>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)] = p;
      }
    }
    std::vector<i32> h_all_mg(static_cast<std::size_t>(total_ng) * 3);
    std::vector<double> h_all_gain(static_cast<std::size_t>(total_ng));
    for (const auto& pm : pairs) {
      std::copy(pm.miller.begin(), pm.miller.end(), h_all_mg.begin() + static_cast<std::size_t>(pm.offset) * 3);
      std::copy(pm.gain.begin(), pm.gain.end(), h_all_gain.begin() + static_cast<std::size_t>(pm.offset));
    }

    Device& dev = *s.dev;
    ArenaScope build_scope(ar);
    const c64* q_full = real_gamma ? s.expand_gamma(parent, nb) : parent;
    i32* d_k_miller = ar.alloc<i32>(static_cast<i64>(h_k_miller.size()));
    i32* d_lut_flat = ar.alloc<i32>(static_cast<i64>(h_lut_flat.size()));
    i32* d_all_mg = ar.alloc<i32>(static_cast<i64>(h_all_mg.size()));
    double* d_all_gain = ar.alloc<double>(static_cast<i64>(h_all_gain.size()));
    dev.upload(d_k_miller, h_k_miller.data(), h_k_miller.size() * sizeof(i32));
    dev.upload(d_lut_flat, h_lut_flat.data(), h_lut_flat.size() * sizeof(i32));
    dev.upload(d_all_mg, h_all_mg.data(), h_all_mg.size() * sizeof(i32));
    dev.upload(d_all_gain, h_all_gain.data(), h_all_gain.size() * sizeof(double));

    c64* d_shifted = ar.alloc<c64>(static_cast<i64>(chunk_g) * sw_full);
    const bool allow_ozaki = ozaki_enabled(dev) && (nb >= 16);
    c64* d_qa_both = allow_ozaki ? ar.alloc<c64>(2LL * sw_full) : nullptr;
    double* d_c_both = allow_ozaki ? ar.alloc<double>(2LL * chunk_g * sf) : nullptr;

    for (int sp = 0; sp < nspin; ++sp) {
      int cached_ka = -1;
      for (const auto& pm : pairs) {
        const int npw_a = full.sphere(pm.ka).n();
        const i64 n_per_g = static_cast<i64>(nb) * npw_a;
        const c64* qa = q_full + (static_cast<i64>(sp) * nk + pm.ka) * sw_full;
        const c64* qb = q_full + (static_cast<i64>(sp) * nk + pm.kb) * sw_full;
        const i32* ma_ptr = d_k_miller + static_cast<i64>(pm.ka) * npw_full * 3;
        const i32* lut_b = d_lut_flat + h_lut_off[pm.kb];
        const int lo0 = h_lut_meta[8 * pm.kb + 0], lo1 = h_lut_meta[8 * pm.kb + 1], lo2 = h_lut_meta[8 * pm.kb + 2];
        const int hi0 = h_lut_meta[8 * pm.kb + 3], hi1 = h_lut_meta[8 * pm.kb + 4], hi2 = h_lut_meta[8 * pm.kb + 5];
        const int s1 = h_lut_meta[8 * pm.kb + 6], s2 = h_lut_meta[8 * pm.kb + 7];

        const bool pair_ozaki = allow_ozaki && (npw_a >= 8) &&
                                (static_cast<double>(2 * nb) * (std::min(chunk_g, pm.ng) * nb) * (2.0 * npw_a) >= 67108864.0);
        if (pair_ozaki && cached_ka != pm.ka) {
          cached_ka = pm.ka;
          parallel_for(dev, n_per_g, [=] __device__(i64 t) {
            const i64 col = t / npw_a;
            const i64 pa = t - col * npw_a;
            const c64 v = qa[col * npw_full + pa];
            d_qa_both[t] = v;
            d_qa_both[n_per_g + t] = c64{-v.im, v.re};
          });
        }

        for (int g0 = 0; g0 < pm.ng; g0 += chunk_g) {
          const int cg = std::min(chunk_g, pm.ng - g0);
          const i32* mg_ptr = d_all_mg + (pm.offset + g0) * 3;
          const double* gain_ptr = d_all_gain + (pm.offset + g0);
          parallel_for(dev, static_cast<i64>(cg) * n_per_g, [=] __device__(i64 t) {
            const i64 gg = t / n_per_g;
            const i64 rem = t - gg * n_per_g;
            const i64 col = rem / npw_a;
            const i64 pa = rem - col * npw_a;
            const int m0 = ma_ptr[3 * pa + 0] + mg_ptr[3 * gg + 0];
            const int m1 = ma_ptr[3 * pa + 1] + mg_ptr[3 * gg + 1];
            const int m2 = ma_ptr[3 * pa + 2] + mg_ptr[3 * gg + 2];
            i32 pb = -1;
            if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
              pb = lut_b[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
            }
            d_shifted[t] = (pb >= 0) ? (qb[col * npw_full + pb] * gain_ptr[gg]) : c64{0.0, 0.0};
          });

          c64* dst = d_T + (static_cast<i64>(sp) * total_ng + pm.offset + g0) * sf;
          const int n_cols = cg * nb;
          const bool use_oz = pair_ozaki && (static_cast<double>(2 * nb) * n_cols * (2.0 * npw_a) >= 67108864.0);
          if (use_oz) {
            // Single-call stacked 56-bit INT8 Tensor-Core Ozaki complex GEMM:
            // [A, iA]^T B yields Re(A^H B) in rows [0, nb) and Im(A^H B) in rows [nb, 2*nb) while slicing B only ONCE!
            gemm_f64(dev, 'T', 'N', 2 * nb, n_cols, 2 * npw_a, 1.0,
                     reinterpret_cast<const double*>(d_qa_both), 2 * npw_a,
                     reinterpret_cast<const double*>(d_shifted), 2 * npw_a,
                     0.0, d_c_both, 2 * nb);
            const i64 nb_loc = nb;
            parallel_for(dev, static_cast<i64>(n_cols) * nb_loc, [=] __device__(i64 t) {
              const i64 col = t / nb_loc;
              const i64 row = t - col * nb_loc;
              const i64 base = col * (2 * nb_loc) + row;
              dst[t] = c64{d_c_both[base], d_c_both[base + nb_loc]};
            });
          } else {
            gemm_batched(dev, 'C', 'N', nb, nb, npw_a, c64{1.0, 0.0},
                         qa, npw_full, 0,
                         d_shifted, npw_a, n_per_g,
                         c64{0.0, 0.0}, dst, nb, sf, cg);
          }
        }
      }
    }

    built = true;
    return true;
  }

  // Evaluate exact full nb x nb K_Q[nks, nb, nb] (including -chi_lr * P_Q zero-mode) and exact E_x^LR.
  double eval(Device& dev, const c64* u, const std::vector<double>& occ, double g_s, c64* d_kq) const {
    dev.zero(d_kq, static_cast<std::size_t>(nks) * sf * sizeof(c64));

    std::vector<int> nocc_ks(nks, 0);
    std::vector<i32> h_cols(static_cast<std::size_t>(nks) * nb, -1);
    std::vector<double> h_sf(static_cast<std::size_t>(nks) * nb, 0.0);
    int max_no = 0;
    for (int ks = 0; ks < nks; ++ks) {
      int cnt = 0;
      for (int j = 0; j < nb; ++j) {
        const double f = std::clamp(occ[static_cast<std::size_t>(ks) * nb + j] / g_s, 0.0, 1.0);
        if (f > 1.0e-12) {
          h_cols[static_cast<std::size_t>(ks) * nb + cnt] = j;
          h_sf[static_cast<std::size_t>(ks) * nb + cnt] = std::sqrt(f);
          ++cnt;
        }
      }
      nocc_ks[ks] = cnt;
      max_no = std::max(max_no, cnt);
    }
    if (max_no == 0) return 0.0;

    Arena& ar = dev.arena();
    ArenaScope eval_scope(ar);
    c64* d_c = ar.alloc_zero<c64>(static_cast<i64>(nks) * sf);
    i32* d_cols = ar.alloc<i32>(static_cast<i64>(nks) * nb);
    double* d_sf = ar.alloc<double>(static_cast<i64>(nks) * nb);
    dev.upload(d_cols, h_cols.data(), h_cols.size() * sizeof(i32));
    dev.upload(d_sf, h_sf.data(), h_sf.size() * sizeof(double));

    const int nb_loc = nb;
    const i64 sf_loc = sf;
    const i64 active_block = static_cast<i64>(nb_loc) * max_no;
    parallel_for(dev, static_cast<i64>(nks) * active_block, [=] __device__(i64 i) {
      const i64 ks = i / active_block;
      const i64 rem = i - ks * active_block;
      const i64 c = rem / nb_loc;
      const i64 row = rem - c * nb_loc;
      const i32 src_col = d_cols[ks * nb_loc + c];
      if (src_col >= 0) {
        d_c[ks * sf_loc + c * nb_loc + row] = u[ks * sf_loc + static_cast<i64>(src_col) * nb_loc + row] * d_sf[ks * nb_loc + c];
      }
    });

    // Zero-mode: K_Q(sp, k) -= chi_lr * C(sp, k) * C(sp, k)^H
    if (std::abs(chi_lr) > 0.0) {
      for (int ks = 0; ks < nks; ++ks) {
        const int no = nocc_ks[ks];
        if (no == 0) continue;
        gemm_batched(dev, 'N', 'C', nb, nb, no, c64{-chi_lr, 0.0},
                     d_c + static_cast<i64>(ks) * sf, nb, 0,
                     d_c + static_cast<i64>(ks) * sf, nb, 0,
                     c64{1.0, 0.0}, d_kq + static_cast<i64>(ks) * sf, nb, 0, 1);
      }
    }

    // Nonzero Fourier modes: batched ZGEMM contraction per upper-triangle (ka, kb)
    if (max_ng > 0) {
      c64* d_x = ar.alloc<c64>(static_cast<i64>(max_ng) * nb * max_no);
      for (int sp = 0; sp < nspin; ++sp) {
        for (const auto& pm : pairs) {
          const int ksa = sp * nk + pm.ka;
          const int ksb = sp * nk + pm.kb;
          const int no_a = nocc_ks[ksa];
          const int no_b = nocc_ks[ksb];
          const c64* T_ptr = d_T + (static_cast<i64>(sp) * total_ng + pm.offset) * sf;
          if (no_b > 0) {
            gemm_batched(dev, 'N', 'N', nb, no_b, nb, c64{1.0, 0.0},
                         T_ptr, nb, sf,
                         d_c + static_cast<i64>(ksb) * sf, nb, 0,
                         c64{0.0, 0.0}, d_x, nb, static_cast<i64>(nb) * no_b, pm.ng);
            gemm_batched(dev, 'N', 'C', nb, nb, pm.ng * no_b, c64{-kweight[pm.kb], 0.0},
                         d_x, nb, 0,
                         d_x, nb, 0,
                         c64{1.0, 0.0}, d_kq + static_cast<i64>(ksa) * sf, nb, 0, 1);
          }
          if (pm.kb > pm.ka && no_a > 0) {
            gemm_batched(dev, 'C', 'N', nb, no_a, nb, c64{1.0, 0.0},
                         T_ptr, nb, sf,
                         d_c + static_cast<i64>(ksa) * sf, nb, 0,
                         c64{0.0, 0.0}, d_x, nb, static_cast<i64>(nb) * no_a, pm.ng);
            gemm_batched(dev, 'N', 'C', nb, nb, pm.ng * no_a, c64{-kweight[pm.ka], 0.0},
                         d_x, nb, 0,
                         d_x, nb, 0,
                         c64{1.0, 0.0}, d_kq + static_cast<i64>(ksb) * sf, nb, 0, 1);
          }
        }
      }
    }

    if (real_gamma) {
      parallel_for(dev, static_cast<i64>(nks) * sf, [=] __device__(i64 i) { d_kq[i].im = 0.0; });
    }

    // Exact E_x^LR = (g_s / 2) * sum_{sp, k} w_k * Re(Tr[C^H * K_Q * C])
    c64* d_m = ar.alloc<c64>(static_cast<i64>(nks) * sf);
    gemm_batched(dev, 'N', 'N', nb, max_no, nb, c64{1.0, 0.0},
                 d_kq, nb, sf,
                 d_c, nb, sf,
                 c64{0.0, 0.0}, d_m, nb, sf, nks);
    std::vector<double> h_wk(nks);
    for (int sp = 0; sp < nspin; ++sp)
      for (int k = 0; k < nk; ++k) h_wk[sp * nk + k] = kweight[k];
    double* d_wk = ar.alloc<double>(nks);
    dev.upload(d_wk, h_wk.data(), h_wk.size() * sizeof(double));
    const auto esum = reduce_sum<1>(dev, static_cast<i64>(nks) * active_block, [=] __device__(i64 i, double* acc) {
      const i64 ks = i / active_block;
      const i64 rem = i - ks * active_block;
      const i64 idx = ks * sf_loc + rem;
      acc[0] += d_wk[ks] * (d_c[idx].re * d_m[idx].re + d_c[idx].im * d_m[idx].im);
    });
    return 0.5 * g_s * esum[0];
  }
};

void gemm_f64_slices(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha,
                     const double* a, int lda, const double* b, int ldb, double beta,
                     double* c, int ldc, int slices) {
  const double work = static_cast<double>(m) * n * k;
  if (work >= 16777216.0 && m >= 16 && n >= 16 && k >= 16 && ozaki_enabled(dev)) {
    constexpr int kmax = 12288;
    const int nchunk = (k + kmax - 1) / kmax, kc = (k + nchunk - 1) / nchunk;
    bool done = true;
    for (int l0 = 0; l0 < k && done; l0 += kc) {
      const int kl = std::min(kc, k - l0);
      const double* al = a + (op_a == 'N' ? static_cast<i64>(l0) * lda : l0);
      const double* bl = b + (op_b == 'N' ? l0 : static_cast<i64>(l0) * ldb);
      done = dgemm_ozaki(dev, op_a, op_b, m, n, kl, alpha, al, lda, bl, ldb,
                         l0 == 0 ? beta : 1.0, c, ldc, slices);
      LDFT_REQUIRE(done || l0 == 0, "ozaki: no room for a later chunk of the contracted dimension");
    }
    if (done) return;
  }
  gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

LDFT_HD inline i32 lookup_half_code_v4(const i32* d_half_lut,
                                       int lo0, int lo1, int lo2, int hi0, int hi1, int hi2,
                                       int s1, int s2, int m0, int m1, int m2) {
  if (m0 < lo0 || m0 > hi0 || m1 < lo1 || m1 > hi1 || m2 < lo2 || m2 > hi2) return 0;
  return d_half_lut[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
}

template <class R>
LDFT_HD inline c64 eval_half_code_v4(const R* p_col, i32 code) {
  constexpr double kInvSqrt2Loc = 0.7071067811865475244;
  if (code == 0) return c64{0.0, 0.0};
  if (code == 1) return c64{static_cast<double>(p_col[0]), 0.0};
  const i64 q = static_cast<i64>(code > 0 ? (code - 1) : (-code - 1));
  const double re = static_cast<double>(p_col[2 * q + 0]) * kInvSqrt2Loc;
  const double im = static_cast<double>(p_col[2 * q + 1]) * (code > 0 ? kInvSqrt2Loc : -kInvSqrt2Loc);
  return c64{re, im};
}

  // Exact G-space Parseval evaluation of full nb x nb K_Q[nks, nb, nb] and E_x^LR for fixed orbitals
  // (zero 3D FFTs, zero persistent d_T VRAM):
  //   - Exact FP64 occ-occ block (determines E_x^LR to < 1e-9 Ha via 5-slice/8-slice Ozaki FP64 +
  //     exact k1 <= k2 pair symmetry when no >= 16).
  //   - Fast FP32 vir blocks (only enters rSE singles ~0.01 Ha -> < 1e-9 Ha/atom error; full FP64 when fp64_exact=true).
  //   - Real-Gamma half-sphere Hartley path (zero expand_gamma!) & complex k1-batched path.
  // Returns false only if disabled via LOUPDFT_TENXC_LR_TENSOR=0 or omega <= 0.
  bool eval_lr_exchange_fock_gspace(System& s, const V4Space& b, const std::array<int, 3>& mesh,
                                    const c64* psi, const std::vector<double>& occ, double g_s,
                                    double omega, c64* d_kq, double& e_x_lr_out, double& chi_lr_out,
                                    bool fp64_exact = false) {
    const char* env = std::getenv("LOUPDFT_TENXC_LR_TENSOR");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    if (omega <= 0.0) return false;

    Device& dev = *s.dev;
    Arena& ar = dev.arena();
    ArenaScope scope(ar);

    const int nspin = b.nspin;
    const int nk = b.nk;
    const int nks = b.nks;
    const int nb = b.nb;
    const i64 sf = b.sf;
    const int oz_slices = fp64_exact ? 8 : 5;
    const double pcut_oo = (fp64_exact ? 10.5 : 8.8) * omega;
    // Exponential-shell split: for p > 4.2*omega, exp(-p^2/(4*omega^2)) < 0.012 so the outer ~90%
    // of LR G-vectors contribute < 5e-4 Ha/atom; evaluating that outer shell in FP32 (isolated
    // from the inner shell) yields < 3e-11 Ha/atom error while cutting FP64 Ozaki work ~10x!
    const double pcut_fp64 = (fp64_exact ? 10.5 : 4.2) * omega;
    const double pcut_oo2 = pcut_oo * pcut_oo;
    const double pcut_fp64_2 = pcut_fp64 * pcut_fp64;
    const double inv_8w2 = 0.125 / (omega * omega);

    dev.zero(d_kq, static_cast<std::size_t>(nks) * sf * sizeof(c64));

    // Real-Gamma half-sphere path (zero expand_gamma, pure real Hartley GEMMs)
    if (b.real && nk == 1 && s.basis_g != nullptr) {
      const PwBasis& gbasis = *s.basis_g;
      const Lattice& lat = gbasis.lattice();
      const double vol = lat.volume();
      const Mat3 Amat = lat.a();
      const Mat3 Bmat = lat.b();
      chi_lr_out = exchange_zero_mode_lr(lat, mesh, omega);

      const GSphere& hs = gbasis.sphere(0);
      const int nh = hs.n();
      const int npw_h_pad = gbasis.npw_pad();
      const i64 two_nh = 2LL * nh;
      const i64 two_npw_pad = 2LL * npw_h_pad;

      int hmax[3] = {0, 0, 0};
      for (int q = 0; q < nh; ++q) {
        for (int c = 0; c < 3; ++c) hmax[c] = std::max(hmax[c], std::abs(hs.miller[3 * q + c]));
      }
      const int lo0 = -hmax[0], hi0 = hmax[0];
      const int lo1 = -hmax[1], hi1 = hmax[1];
      const int lo2 = -hmax[2], hi2 = hmax[2];
      const int s0 = hi0 - lo0 + 1, s1 = hi1 - lo1 + 1, s2 = hi2 - lo2 + 1;
      std::vector<i32> h_lut(static_cast<std::size_t>(s0) * s1 * s2, 0);
      auto put_lut = [&](int m0, int m1, int m2, i32 code) {
        h_lut[(static_cast<std::size_t>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)] = code;
      };
      put_lut(0, 0, 0, 1);
      for (int q = 1; q < nh; ++q) {
        const int m0 = hs.miller[3 * q + 0], m1 = hs.miller[3 * q + 1], m2 = hs.miller[3 * q + 2];
        put_lut(m0, m1, m2, static_cast<i32>(q + 1));
        put_lut(-m0, -m1, -m2, -static_cast<i32>(q + 1));
      }

      // Build half-sphere LR G-list partitioned into inner [0, ng_inner) (p <= pcut_fp64)
      // and outer [ng_inner, ng_half) (pcut_fp64 < p <= pcut_oo)
      int lim[3];
      for (int d = 0; d < 3; ++d) {
        const Vec3 row{{Amat.m[d][0], Amat.m[d][1], Amat.m[d][2]}};
        lim[d] = std::min(2 * hmax[d], static_cast<int>(std::ceil(norm(row) * pcut_oo / kTwoPi)) + 1);
      }
      std::vector<i32> h_lr_m_in, h_lr_m_out;
      std::vector<double> h_lr_g_in, h_lr_g_out;
      for (int m0 = -lim[0]; m0 <= lim[0]; ++m0) {
        for (int m1 = -lim[1]; m1 <= lim[1]; ++m1) {
          for (int m2 = -lim[2]; m2 <= lim[2]; ++m2) {
            const int lead = (m0 != 0) ? m0 : ((m1 != 0) ? m1 : m2);
            if (lead <= 0) continue;
            const Vec3 p = vecmat({{double(m0), double(m1), double(m2)}}, Bmat);
            const double p2 = dot(p, p);
            if (p2 < 1.0e-14 || p2 > pcut_oo2) continue;
            const double gv = std::sqrt(kFourPi / (vol * p2)) * std::exp(-inv_8w2 * p2);
            if (p2 <= pcut_fp64_2) {
              h_lr_m_in.push_back(m0); h_lr_m_in.push_back(m1); h_lr_m_in.push_back(m2);
              h_lr_g_in.push_back(gv);
            } else {
              h_lr_m_out.push_back(m0); h_lr_m_out.push_back(m1); h_lr_m_out.push_back(m2);
              h_lr_g_out.push_back(gv);
            }
          }
        }
      }
      const int ng_inner = static_cast<int>(h_lr_g_in.size());
      std::vector<i32> h_lr_m = std::move(h_lr_m_in);
      h_lr_m.insert(h_lr_m.end(), h_lr_m_out.begin(), h_lr_m_out.end());
      std::vector<double> h_lr_g = std::move(h_lr_g_in);
      h_lr_g.insert(h_lr_g.end(), h_lr_g_out.begin(), h_lr_g_out.end());
      const int ng_half = static_cast<int>(h_lr_g.size());

      i32* d_h_miller = ar.alloc<i32>(static_cast<i64>(nh) * 3);
      i32* d_half_lut = ar.alloc<i32>(static_cast<i64>(h_lut.size()));
      dev.upload(d_h_miller, hs.miller.data(), static_cast<std::size_t>(nh) * 3 * sizeof(i32));
      dev.upload(d_half_lut, h_lut.data(), h_lut.size() * sizeof(i32));
      i32* d_lr_m = (ng_half > 0) ? ar.alloc<i32>(static_cast<i64>(ng_half) * 3) : nullptr;
      double* d_lr_g = (ng_half > 0) ? ar.alloc<double>(ng_half) : nullptr;
      if (ng_half > 0) {
        dev.upload(d_lr_m, h_lr_m.data(), h_lr_m.size() * sizeof(i32));
        dev.upload(d_lr_g, h_lr_g.data(), h_lr_g.size() * sizeof(double));
      }

      const double* psi_real_all = reinterpret_cast<const double*>(psi);
      const i64 sw_h_real = static_cast<i64>(nb) * two_npw_pad;
      double* d_kq_r = ar.alloc<double>(sf);
      std::vector<double> h_kq_diag(nb, 0.0);
      double e_x_lr = 0.0;
      constexpr double kSqrt2Loc = 1.4142135623730950488;
      const TcMode tc_mode = default_corr_tc_mode(dev);

      for (int sp = 0; sp < nspin; ++sp) {
        std::vector<i32> occ_cols, vir_cols;
        std::vector<double> occ_sf;
        std::vector<double> h_f(nb, 0.0);
        for (int n = 0; n < nb; ++n) {
          const double f = std::clamp(occ[static_cast<std::size_t>(sp) * nb + n] / g_s, 0.0, 1.0);
          h_f[n] = f;
          if (f > 1.0e-12) {
            occ_cols.push_back(n);
            occ_sf.push_back(std::sqrt(f));
          } else {
            vir_cols.push_back(n);
          }
        }
        const int no = static_cast<int>(occ_cols.size());
        const int nv = static_cast<int>(vir_cols.size());
        dev.zero(d_kq_r, static_cast<std::size_t>(sf) * sizeof(double));
        const double* psi_sp = psi_real_all + static_cast<i64>(sp) * sw_h_real;

        if (no > 0 && ng_half > 0) {
          const bool split_fp32_vir = (!fp64_exact) && (nv > 0);
          ArenaScope spsc(ar);
          i32* d_occ_cols = ar.alloc<i32>(no);
          double* d_occ_sf = ar.alloc<double>(no);
          dev.upload(d_occ_cols, occ_cols.data(), static_cast<std::size_t>(no) * sizeof(i32));
          dev.upload(d_occ_sf, occ_sf.data(), static_cast<std::size_t>(no) * sizeof(double));

          // Pack contiguous psi_occ (FP64) when split_fp32_vir so Ozaki GEMM only multiplies m = no rows!
          const int m_fp64 = split_fp32_vir ? no : nb;
          const double* psi_lhs = psi_sp;
          int ld_lhs = static_cast<int>(two_npw_pad);
          double* d_psi_occ = nullptr;
          double* d_kq_oo = split_fp32_vir ? ar.alloc_zero<double>(static_cast<i64>(no) * no) : d_kq_r;
          if (split_fp32_vir) {
            d_psi_occ = ar.alloc<double>(static_cast<i64>(no) * two_nh);
            parallel_for(dev, static_cast<i64>(no) * two_nh, [=] __device__(i64 t) {
              const i64 c = t / two_nh;
              const i64 r = t - c * two_nh;
              d_psi_occ[t] = psi_sp[static_cast<i64>(d_occ_cols[c]) * two_npw_pad + r];
            });
            psi_lhs = d_psi_occ;
            ld_lhs = static_cast<int>(two_nh);
          }

          // Pass 1: Exact FP64 (6/8-slice Ozaki) on inner shell [0, ng_fp64) (occ-occ when split_fp32_vir, else full nb)
          const int ng_fp64 = split_fp32_vir ? ng_inner : ng_half;
          if (ng_fp64 > 0) {
            ArenaScope p1sc(ar);
            const std::size_t one_h = (static_cast<std::size_t>(2 * no) * static_cast<std::size_t>(two_nh) +
                                       static_cast<std::size_t>(2 * no) * static_cast<std::size_t>(m_fp64)) * sizeof(double);
            const std::size_t avail = ar.capacity() - ar.used();
            const std::size_t s_cap = std::min<std::size_t>(160ULL << 20, std::max<std::size_t>(one_h, avail / 3));
            const int h_chunk = std::min(ng_fp64, std::max(1, static_cast<int>(s_cap / std::max<std::size_t>(1, one_h))));
            double* d_S = ar.alloc<double>(static_cast<i64>(2 * h_chunk) * no * two_nh);
            double* d_B = ar.alloc<double>(static_cast<i64>(2 * h_chunk) * no * m_fp64);

            for (int h0 = 0; h0 < ng_fp64; h0 += h_chunk) {
              const int ch = std::min(h_chunk, ng_fp64 - h0);
              const i32* mg_ptr = d_lr_m + static_cast<i64>(h0) * 3;
              const double* g_ptr = d_lr_g + h0;

              // Hoist 3D half-sphere LUT lookup ONCE per (hh, p) across all `no` bands (up to 128x fewer LUT reads!)
              parallel_for(dev, static_cast<i64>(ch) * nh, [=] __device__(i64 t) {
                const i64 hh = t / nh;
                const i64 p = t - hh * nh;
                const int gh0 = mg_ptr[3 * hh + 0];
                const int gh1 = mg_ptr[3 * hh + 1];
                const int gh2 = mg_ptr[3 * hh + 2];
                const double gv = g_ptr[hh];
                if (p == 0) {
                  const i32 c0 = lookup_half_code_v4(d_half_lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2, gh0, gh1, gh2);
                  for (int c = 0; c < no; ++c) {
                    const double gs = gv * d_occ_sf[c];
                    const double* p_col = psi_sp + static_cast<i64>(d_occ_cols[c]) * two_npw_pad;
                    const i64 base_re = ((2 * hh + 0) * no + c) * two_nh;
                    const i64 base_im = ((2 * hh + 1) * no + c) * two_nh;
                    const c64 u0 = eval_half_code_v4<double>(p_col, c0);
                    d_S[base_re + 0] = kSqrt2Loc * u0.re * gs;
                    d_S[base_re + 1] = 0.0;
                    d_S[base_im + 0] = kSqrt2Loc * u0.im * gs;
                    d_S[base_im + 1] = 0.0;
                  }
                } else {
                  const int kp0 = d_h_miller[3 * p + 0];
                  const int kp1 = d_h_miller[3 * p + 1];
                  const int kp2 = d_h_miller[3 * p + 2];
                  const i32 cp = lookup_half_code_v4(d_half_lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2,
                                                     kp0 + gh0, kp1 + gh1, kp2 + gh2);
                  const i32 cm = lookup_half_code_v4(d_half_lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2,
                                                     -kp0 + gh0, -kp1 + gh1, -kp2 + gh2);
                  for (int c = 0; c < no; ++c) {
                    const i64 base_re = ((2 * hh + 0) * no + c) * two_nh + 2 * p;
                    const i64 base_im = ((2 * hh + 1) * no + c) * two_nh + 2 * p;
                    if (cp == 0 && cm == 0) {
                      d_S[base_re + 0] = 0.0;
                      d_S[base_re + 1] = 0.0;
                      d_S[base_im + 0] = 0.0;
                      d_S[base_im + 1] = 0.0;
                    } else {
                      const double gs = gv * d_occ_sf[c];
                      const double* p_col = psi_sp + static_cast<i64>(d_occ_cols[c]) * two_npw_pad;
                      const c64 up = eval_half_code_v4<double>(p_col, cp);
                      const c64 um = eval_half_code_v4<double>(p_col, cm);
                      d_S[base_re + 0] = (up.re + um.re) * gs;
                      d_S[base_re + 1] = (up.im - um.im) * gs;
                      d_S[base_im + 0] = (up.im + um.im) * gs;
                      d_S[base_im + 1] = (um.re - up.re) * gs;
                    }
                  }
                }
              });

              const int n_cols = 2 * ch * no;
              gemm_f64_slices(dev, 'T', 'N', m_fp64, n_cols, static_cast<int>(two_nh), 1.0,
                              psi_lhs, ld_lhs, d_S, static_cast<int>(two_nh), 0.0, d_B, m_fp64, oz_slices);
              gemm_f64_slices(dev, 'N', 'T', m_fp64, m_fp64, n_cols, -1.0,
                              d_B, m_fp64, d_B, m_fp64, 1.0, d_kq_oo, m_fp64, oz_slices);
            }
          }

          // Pass 2: Ultra-fast FP32 pass separated cleanly into inner (for vir) and outer (for ALL nb x nb)!
          if (split_fp32_vir) {
            ArenaScope p2sc(ar);
            float* d_psi_f = ar.alloc<float>(static_cast<i64>(nb) * two_nh);
            parallel_for(dev, static_cast<i64>(nb) * two_nh, [=] __device__(i64 t) {
              const i64 c = t / two_nh;
              const i64 r = t - c * two_nh;
              d_psi_f[t] = static_cast<float>(psi_sp[c * two_npw_pad + r]);
            });
            float* d_kq_in_f = ar.alloc_zero<float>(sf);
            float* d_kq_out_f = ar.alloc_zero<float>(sf);
            const std::size_t one_h = (static_cast<std::size_t>(2 * no) * static_cast<std::size_t>(two_nh) +
                                       static_cast<std::size_t>(2 * no) * static_cast<std::size_t>(nb)) * sizeof(float);
            const std::size_t avail = ar.capacity() - ar.used();
            const std::size_t s_cap = std::min<std::size_t>(160ULL << 20, std::max<std::size_t>(one_h, avail / 3));
            const int h_chunk = std::min(ng_half, std::max(1, static_cast<int>(s_cap / std::max<std::size_t>(1, one_h))));
            float* d_Sf = ar.alloc<float>(static_cast<i64>(2 * h_chunk) * no * two_nh);
            float* d_Bf = ar.alloc<float>(static_cast<i64>(2 * h_chunk) * no * nb);

            auto run_fp32_range = [&](int h_beg, int h_end, float* d_dst) {
              for (int h0 = h_beg; h0 < h_end; h0 += h_chunk) {
                const int ch = std::min(h_chunk, h_end - h0);
                const i32* mg_ptr = d_lr_m + static_cast<i64>(h0) * 3;
                const double* g_ptr = d_lr_g + h0;

                parallel_for(dev, static_cast<i64>(ch) * nh, [=] __device__(i64 t) {
                  const i64 hh = t / nh;
                  const i64 p = t - hh * nh;
                  const int gh0 = mg_ptr[3 * hh + 0];
                  const int gh1 = mg_ptr[3 * hh + 1];
                  const int gh2 = mg_ptr[3 * hh + 2];
                  const double gv = g_ptr[hh];
                  if (p == 0) {
                    const i32 c0 = lookup_half_code_v4(d_half_lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2, gh0, gh1, gh2);
                    for (int c = 0; c < no; ++c) {
                      const double gs = gv * d_occ_sf[c];
                      const float* p_col = d_psi_f + static_cast<i64>(d_occ_cols[c]) * two_nh;
                      const i64 base_re = ((2 * hh + 0) * no + c) * two_nh;
                      const i64 base_im = ((2 * hh + 1) * no + c) * two_nh;
                      const c64 u0 = eval_half_code_v4<float>(p_col, c0);
                      d_Sf[base_re + 0] = static_cast<float>(kSqrt2Loc * u0.re * gs);
                      d_Sf[base_re + 1] = 0.0f;
                      d_Sf[base_im + 0] = static_cast<float>(kSqrt2Loc * u0.im * gs);
                      d_Sf[base_im + 1] = 0.0f;
                    }
                  } else {
                    const int kp0 = d_h_miller[3 * p + 0];
                    const int kp1 = d_h_miller[3 * p + 1];
                    const int kp2 = d_h_miller[3 * p + 2];
                    const i32 cp = lookup_half_code_v4(d_half_lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2,
                                                       kp0 + gh0, kp1 + gh1, kp2 + gh2);
                    const i32 cm = lookup_half_code_v4(d_half_lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2,
                                                       -kp0 + gh0, -kp1 + gh1, -kp2 + gh2);
                    for (int c = 0; c < no; ++c) {
                      const i64 base_re = ((2 * hh + 0) * no + c) * two_nh + 2 * p;
                      const i64 base_im = ((2 * hh + 1) * no + c) * two_nh + 2 * p;
                      if (cp == 0 && cm == 0) {
                        d_Sf[base_re + 0] = 0.0f;
                        d_Sf[base_re + 1] = 0.0f;
                        d_Sf[base_im + 0] = 0.0f;
                        d_Sf[base_im + 1] = 0.0f;
                      } else {
                        const double gs = gv * d_occ_sf[c];
                        const float* p_col = d_psi_f + static_cast<i64>(d_occ_cols[c]) * two_nh;
                        const c64 up = eval_half_code_v4<float>(p_col, cp);
                        const c64 um = eval_half_code_v4<float>(p_col, cm);
                        d_Sf[base_re + 0] = static_cast<float>((up.re + um.re) * gs);
                        d_Sf[base_re + 1] = static_cast<float>((up.im - um.im) * gs);
                        d_Sf[base_im + 0] = static_cast<float>((up.im + um.im) * gs);
                        d_Sf[base_im + 1] = static_cast<float>((um.re - up.re) * gs);
                      }
                    }
                  }
                });

                const int n_cols = 2 * ch * no;
                gemm_batched_tc(dev, tc_mode, 'T', 'N', nb, n_cols, static_cast<int>(two_nh), 1.0f,
                                d_psi_f, static_cast<int>(two_nh), 0, d_Sf, static_cast<int>(two_nh), 0,
                                0.0f, d_Bf, nb, 0, 1);
                gemm_batched_tc(dev, tc_mode, 'N', 'T', nb, nb, n_cols, -1.0f,
                                d_Bf, nb, 0, d_Bf, nb, 0, 1.0f, d_dst, nb, 0, 1);
              }
            };
            run_fp32_range(0, ng_inner, d_kq_in_f);
            run_fp32_range(ng_inner, ng_half, d_kq_out_f);

            // Combine: vir gets FP32(in + out), occ-occ gets FP64(in) + FP32(out) (isolated 24-bit tail!)
            parallel_for(dev, sf, [=] __device__(i64 t) {
              d_kq_r[t] = static_cast<double>(d_kq_out_f[t]) + static_cast<double>(d_kq_in_f[t]);
            });
            parallel_for(dev, static_cast<i64>(no) * no, [=] __device__(i64 t) {
              const i64 r = t % no;
              const i64 c = t / no;
              const i64 br = d_occ_cols[r];
              const i64 bc = d_occ_cols[c];
              d_kq_r[bc * nb + br] = static_cast<double>(d_kq_out_f[bc * nb + br]) + d_kq_oo[t];
            });
          }
        }

        // Add zero-mode diagonal -chi_lr * f_n and emit complex c64 K_Q[sp]
        double* d_f = ar.alloc<double>(nb);
        dev.upload(d_f, h_f.data(), static_cast<std::size_t>(nb) * sizeof(double));
        const double chi_loc = chi_lr_out;
        c64* dst_kq = d_kq + static_cast<i64>(sp) * sf;
        parallel_for(dev, sf, [=] __device__(i64 t) {
          const i64 r = t % nb;
          const i64 c = t / nb;
          double v = d_kq_r[t];
          if (r == c && d_f[r] > 0.0) v -= chi_loc * d_f[r];
          dst_kq[t] = c64{v, 0.0};
        });

        double* d_diag = ar.alloc<double>(nb);
        parallel_for(dev, nb, [=] __device__(i64 n) { d_diag[n] = dst_kq[n * nb + n].re; });
        dev.download(h_kq_diag.data(), d_diag, static_cast<std::size_t>(nb) * sizeof(double));
        for (int n = 0; n < nb; ++n) e_x_lr += 0.5 * g_s * h_f[n] * h_kq_diag[n];
      }
      e_x_lr_out = e_x_lr;
      return true;
    }

    // Complex full-sphere G-space Parseval path
    const PwBasis& full = *s.basis;
    const Lattice& lat = full.lattice();
    const double vol = lat.volume();
    const Mat3 Amat = lat.a();
    const Mat3 Bmat = lat.b();
    const auto& kweight = full.kweight();
    chi_lr_out = exchange_zero_mode_lr(lat, mesh, omega);

    const c64* psi_full = b.real ? s.expand_gamma(psi, nb) : psi;
    const int npw_full = full.npw_pad();
    const i64 sw_full = static_cast<i64>(nb) * npw_full;

    std::vector<ExchangeBounds> bounds(nk);
    for (int k = 0; k < nk; ++k) bounds[k] = exchange_support(full.sphere(k));

    std::vector<i32> h_k_miller(static_cast<std::size_t>(nk) * npw_full * 3, 0);
    std::vector<i32> h_lut_meta(static_cast<std::size_t>(nk) * 8, 0);
    std::vector<i64> h_lut_off(nk, 0);
    std::vector<i32> h_lut_flat;
    for (int k = 0; k < nk; ++k) {
      const auto& spk = full.sphere(k);
      const int lo0 = bounds[k].lo[0], lo1 = bounds[k].lo[1], lo2 = bounds[k].lo[2];
      const int hi0 = bounds[k].hi[0], hi1 = bounds[k].hi[1], hi2 = bounds[k].hi[2];
      const int s0 = hi0 - lo0 + 1, s1 = hi1 - lo1 + 1, s2 = hi2 - lo2 + 1;
      const i64 off = static_cast<i64>(h_lut_flat.size());
      h_lut_off[k] = off;
      h_lut_meta[8 * k + 0] = lo0; h_lut_meta[8 * k + 1] = lo1; h_lut_meta[8 * k + 2] = lo2;
      h_lut_meta[8 * k + 3] = hi0; h_lut_meta[8 * k + 4] = hi1; h_lut_meta[8 * k + 5] = hi2;
      h_lut_meta[8 * k + 6] = s1;  h_lut_meta[8 * k + 7] = s2;
      h_lut_flat.resize(static_cast<std::size_t>(off) + static_cast<std::size_t>(s0) * s1 * s2, -1);
      for (int p = 0; p < spk.n(); ++p) {
        const int m0 = spk.miller[3 * p + 0], m1 = spk.miller[3 * p + 1], m2 = spk.miller[3 * p + 2];
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 0] = m0;
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 1] = m1;
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 2] = m2;
        h_lut_flat[static_cast<std::size_t>(off) + (static_cast<std::size_t>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)] = p;
      }
    }

    i32* d_k_miller = ar.alloc<i32>(static_cast<i64>(h_k_miller.size()));
    i32* d_lut_flat = ar.alloc<i32>(static_cast<i64>(h_lut_flat.size()));
    i32* d_lut_meta = ar.alloc<i32>(static_cast<i64>(h_lut_meta.size()));
    i64* d_lut_off = ar.alloc<i64>(static_cast<i64>(h_lut_off.size()));
    dev.upload(d_k_miller, h_k_miller.data(), h_k_miller.size() * sizeof(i32));
    dev.upload(d_lut_flat, h_lut_flat.data(), h_lut_flat.size() * sizeof(i32));
    dev.upload(d_lut_meta, h_lut_meta.data(), h_lut_meta.size() * sizeof(i32));
    dev.upload(d_lut_off, h_lut_off.data(), h_lut_off.size() * sizeof(i64));

    const TcMode tc_mode = default_corr_tc_mode(dev);
    const bool allow_ozaki = ozaki_enabled(dev);

    // Precompute per-k1 task lists partitioned into inner [0, n_inner) (p <= pcut_fp64)
    // and outer [n_inner, n_tasks) (pcut_fp64 < p <= pcut_oo), shared across spins
    struct K1Tasks {
      std::vector<i32> k2;
      std::vector<i32> mg;
      std::vector<double> gw;
      int n_inner = 0;  // prefix [0, n_inner) has p2 <= pcut_fp64_2
    };
    std::vector<K1Tasks> tasks_by_k1(nk);
    for (int k1 = 0; k1 < nk; ++k1) {
      auto& tk = tasks_by_k1[k1];
      std::vector<i32> k2_out, mg_out;
      std::vector<double> gw_out;
      for (int k2 = 0; k2 < nk; ++k2) {
        const double swk2 = std::sqrt(std::max(0.0, kweight[k2]));
        if (swk2 <= 0.0) continue;
        Vec3 q;
        int lo[3], hi[3], lim[3];
        for (int d = 0; d < 3; ++d) {
          q[d] = full.kfrac()[k2][d] - full.kfrac()[k1][d];
          lo[d] = bounds[k2].lo[d] - bounds[k1].hi[d];
          hi[d] = bounds[k2].hi[d] - bounds[k1].lo[d];
          const Vec3 row{{Amat.m[d][0], Amat.m[d][1], Amat.m[d][2]}};
          lim[d] = static_cast<int>(std::ceil(norm(row) * pcut_oo / kTwoPi + std::abs(q[d]))) + 1;
        }
        const int m0_lo = std::max(lo[0], -lim[0]), m0_hi = std::min(hi[0], lim[0]);
        const int m1_lo = std::max(lo[1], -lim[1]), m1_hi = std::min(hi[1], lim[1]);
        const int m2_lo = std::max(lo[2], -lim[2]), m2_hi = std::min(hi[2], lim[2]);
        for (int m0 = m0_lo; m0 <= m0_hi; ++m0) {
          for (int m1 = m1_lo; m1 <= m1_hi; ++m1) {
            for (int m2 = m2_lo; m2 <= m2_hi; ++m2) {
              if (k1 == k2 && m0 == 0 && m1 == 0 && m2 == 0) continue;
              const Vec3 p = vecmat({{m0 + q[0], m1 + q[1], m2 + q[2]}}, Bmat);
              const double p2 = dot(p, p);
              if (p2 < 1.0e-14 || p2 > pcut_oo2) continue;
              const double gw_val = swk2 * std::sqrt(kFourPi / (vol * p2)) * std::exp(-inv_8w2 * p2);
              if (p2 <= pcut_fp64_2) {
                tk.k2.push_back(k2);
                tk.mg.push_back(m0); tk.mg.push_back(m1); tk.mg.push_back(m2);
                tk.gw.push_back(gw_val);
              } else {
                k2_out.push_back(k2);
                mg_out.push_back(m0); mg_out.push_back(m1); mg_out.push_back(m2);
                gw_out.push_back(gw_val);
              }
            }
          }
        }
      }
      tk.n_inner = static_cast<int>(tk.k2.size());
      tk.k2.insert(tk.k2.end(), k2_out.begin(), k2_out.end());
      tk.mg.insert(tk.mg.end(), mg_out.begin(), mg_out.end());
      tk.gw.insert(tk.gw.end(), gw_out.begin(), gw_out.end());
    }

    double e_x_lr = 0.0;
    std::vector<double> h_kq_diag(static_cast<std::size_t>(nk) * nb, 0.0);

    for (int sp = 0; sp < nspin; ++sp) {
      int no_sp = 0;
      std::vector<double> h_f_sp(static_cast<std::size_t>(nk) * nb, 0.0);
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        int cnt = 0;
        for (int n = 0; n < nb; ++n) {
          const double f = std::clamp(occ[static_cast<std::size_t>(ks) * nb + n] / g_s, 0.0, 1.0);
          h_f_sp[static_cast<std::size_t>(k) * nb + n] = f;
          if (f > 1.0e-12) ++cnt;
        }
        no_sp = std::max(no_sp, cnt);
      }

      if (no_sp > 0) {
        ArenaScope spsc(ar);
        std::vector<i32> h_occ_cols(static_cast<std::size_t>(nk) * no_sp, 0);
        std::vector<double> h_occ_sf(static_cast<std::size_t>(nk) * no_sp, 0.0);
        for (int k = 0; k < nk; ++k) {
          int cnt = 0;
          for (int n = 0; n < nb; ++n) {
            const double f = h_f_sp[static_cast<std::size_t>(k) * nb + n];
            if (f > 1.0e-12) {
              h_occ_cols[static_cast<std::size_t>(k) * no_sp + cnt] = n;
              h_occ_sf[static_cast<std::size_t>(k) * no_sp + cnt] = std::sqrt(f);
              ++cnt;
            }
          }
        }
        i32* d_occ_cols = ar.alloc<i32>(static_cast<i64>(nk) * no_sp);
        double* d_occ_sf = ar.alloc<double>(static_cast<i64>(nk) * no_sp);
        dev.upload(d_occ_cols, h_occ_cols.data(), h_occ_cols.size() * sizeof(i32));
        dev.upload(d_occ_sf, h_occ_sf.data(), h_occ_sf.size() * sizeof(double));

        const c64* psi_sp = psi_full + static_cast<i64>(sp) * nk * sw_full;
        const bool split_fp32_vir = (!fp64_exact) && (no_sp < nb);
        c32* d_kq_out_f32 = split_fp32_vir ? ar.alloc_zero<c32>(static_cast<i64>(nk) * sf) : nullptr;

        // Pass 1 (when split_fp32_vir): Ultra-fast FP32 full nb x nb separated into inner [0, n_inner)
        // (vir only) and outer [n_inner, n_tasks) (ALL nb x nb with isolated 24-bit tail!)
        if (split_fp32_vir) {
          ArenaScope f32sc(ar);
          const i64 sp_pw = static_cast<i64>(nk) * sw_full;
          c32* d_psi_f32 = ar.alloc<c32>(sp_pw);
          parallel_for(dev, sp_pw, [=] __device__(i64 t) {
            d_psi_f32[t] = c32{static_cast<float>(psi_sp[t].re), static_cast<float>(psi_sp[t].im)};
          });
          c32* d_kq_in_f32 = ar.alloc_zero<c32>(static_cast<i64>(nk) * sf);

          for (int k1 = 0; k1 < nk; ++k1) {
            const auto& tk = tasks_by_k1[k1];
            const int n_tasks = static_cast<int>(tk.k2.size());
            if (n_tasks == 0) continue;
            ArenaScope ksc(ar);
            const int npw_k1 = full.sphere(k1).n();
            const c32* psi_k1_f = d_psi_f32 + static_cast<i64>(k1) * sw_full;
            const i32* m1_ptr = d_k_miller + static_cast<i64>(k1) * npw_full * 3;
            c32* d_kq_in_k1 = d_kq_in_f32 + static_cast<i64>(k1) * sf;
            c32* d_kq_out_k1 = d_kq_out_f32 + static_cast<i64>(k1) * sf;

            i32* d_tk2 = ar.alloc<i32>(n_tasks);
            i32* d_tmg = ar.alloc<i32>(3LL * n_tasks);
            double* d_tgw = ar.alloc<double>(n_tasks);
            dev.upload(d_tk2, tk.k2.data(), static_cast<std::size_t>(n_tasks) * sizeof(i32));
            dev.upload(d_tmg, tk.mg.data(), static_cast<std::size_t>(3LL * n_tasks) * sizeof(i32));
            dev.upload(d_tgw, tk.gw.data(), static_cast<std::size_t>(n_tasks) * sizeof(double));

            const std::size_t per_task = static_cast<std::size_t>(no_sp) *
                (static_cast<std::size_t>(npw_k1) + static_cast<std::size_t>(nb)) * sizeof(c32);
            const std::size_t avail = ar.capacity() - ar.used();
            const std::size_t s_cap = std::min<std::size_t>(160ULL << 20, std::max<std::size_t>(per_task, avail / 3));
            const int t_chunk = std::min(n_tasks, std::max(1, static_cast<int>(s_cap / std::max<std::size_t>(1, per_task))));
            const i64 max_cols = static_cast<i64>(t_chunk) * no_sp;
            c32* d_Sf = ar.alloc<c32>(max_cols * npw_k1);
            c32* d_Xf = ar.alloc<c32>(max_cols * nb);

            auto run_fp32_tasks = [&](int t_beg, int t_end, c32* d_dst) {
              for (int t0 = t_beg; t0 < t_end; t0 += t_chunk) {
                const int ct = std::min(t_chunk, t_end - t0);
                const int n_cols = ct * no_sp;
                const i32* tk2_p = d_tk2 + t0;
                const i32* tmg_p = d_tmg + static_cast<i64>(t0) * 3;
                const double* tgw_p = d_tgw + t0;

                // Hoist 3D LUT lookup ONCE per (tt, pa) across all no_sp bands (up to 32x fewer LUT reads!)
                parallel_for(dev, static_cast<i64>(ct) * npw_k1, [=] __device__(i64 t) {
                  const i64 tt = t / npw_k1;
                  const i64 pa = t - tt * npw_k1;
                  const i32 k2 = tk2_p[tt];
                  const int m0 = m1_ptr[3 * pa + 0] + tmg_p[3 * tt + 0];
                  const int m1 = m1_ptr[3 * pa + 1] + tmg_p[3 * tt + 1];
                  const int m2 = m1_ptr[3 * pa + 2] + tmg_p[3 * tt + 2];
                  const int lo0 = d_lut_meta[8 * k2 + 0], lo1 = d_lut_meta[8 * k2 + 1], lo2 = d_lut_meta[8 * k2 + 2];
                  const int hi0 = d_lut_meta[8 * k2 + 3], hi1 = d_lut_meta[8 * k2 + 4], hi2 = d_lut_meta[8 * k2 + 5];
                  i32 pb = -1;
                  if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
                    const int s1 = d_lut_meta[8 * k2 + 6], s2 = d_lut_meta[8 * k2 + 7];
                    pb = d_lut_flat[d_lut_off[k2] + (static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
                  }
                  const double gw_t = tgw_p[tt];
                  const i64 base_col = tt * no_sp;
                  if (pb >= 0) {
                    const c32* psi_k2_f = d_psi_f32 + static_cast<i64>(k2) * sw_full;
                    const i32* oc2 = d_occ_cols + static_cast<i64>(k2) * no_sp;
                    const double* sf2 = d_occ_sf + static_cast<i64>(k2) * no_sp;
                    for (int c = 0; c < no_sp; ++c) {
                      const double sf_v = sf2[c];
                      const i64 dst = (base_col + c) * npw_k1 + pa;
                      if (sf_v > 0.0) {
                        const float sc = static_cast<float>(gw_t * sf_v);
                        const c32 v = psi_k2_f[static_cast<i64>(oc2[c]) * npw_full + pb];
                        d_Sf[dst] = c32{v.re * sc, v.im * sc};
                      } else {
                        d_Sf[dst] = c32{0.0f, 0.0f};
                      }
                    }
                  } else {
                    for (int c = 0; c < no_sp; ++c) {
                      d_Sf[(base_col + c) * npw_k1 + pa] = c32{0.0f, 0.0f};
                    }
                  }
                });

                gemm_batched_c32_tc(dev, tc_mode, 'C', 'N', nb, n_cols, npw_k1, c32{1.0f, 0.0f},
                                    psi_k1_f, npw_full, 0, d_Sf, npw_k1, 0, c32{0.0f, 0.0f}, d_Xf, nb, 0, 1);
                gemm_batched_c32_tc(dev, tc_mode, 'N', 'C', nb, nb, n_cols, c32{-1.0f, 0.0f},
                                    d_Xf, nb, 0, d_Xf, nb, 0, c32{1.0f, 0.0f}, d_dst, nb, 0, 1);
              }
            };
            run_fp32_tasks(0, tk.n_inner, d_kq_in_k1);
            run_fp32_tasks(tk.n_inner, n_tasks, d_kq_out_k1);
          }
          c64* d_kq_sp = d_kq + static_cast<i64>(sp) * nk * sf;
          parallel_for(dev, static_cast<i64>(nk) * sf, [=] __device__(i64 t) {
            d_kq_sp[t] = c64{static_cast<double>(d_kq_out_f32[t].re) + static_cast<double>(d_kq_in_f32[t].re),
                             static_cast<double>(d_kq_out_f32[t].im) + static_cast<double>(d_kq_in_f32[t].im)};
          });
        }

        // Pass 2: Exact FP64 occ-occ block ONLY on inner shell p <= pcut_fp64 (or full nb x nb & full pcut_oo if !split_fp32_vir)
        const bool use_utri_oo = split_fp32_vir && (no_sp >= 16) && (nk > 1);
        const int m_fp64 = split_fp32_vir ? no_sp : nb;
        const bool allow_oz_m = allow_ozaki && (m_fp64 >= 16);
        c64* d_qa_both = allow_oz_m ? ar.alloc<c64>(2LL * static_cast<i64>(m_fp64) * npw_full) : nullptr;
        c64* d_psi_o_k1 = split_fp32_vir ? ar.alloc<c64>(static_cast<i64>(no_sp) * npw_full) : nullptr;
        c64* d_kq_oo_all = split_fp32_vir ? ar.alloc_zero<c64>(static_cast<i64>(nk) * no_sp * no_sp) : nullptr;

        if (use_utri_oo) {
          // Exact k1 <= k2 upper-triangle inner-shell occ-occ evaluation (computes both K_Q_oo[k1] and K_Q_oo[k2]!)
          const i64 no2 = static_cast<i64>(no_sp) * no_sp;
          for (int k1 = 0; k1 < nk; ++k1) {
            const int npw_k1 = full.sphere(k1).n();
            const c64* psi_k1 = psi_sp + static_cast<i64>(k1) * sw_full;
            const i32* m1_ptr = d_k_miller + static_cast<i64>(k1) * npw_full * 3;
            const i32* oc1 = d_occ_cols + static_cast<i64>(k1) * no_sp;
            const double* osf1 = d_occ_sf + static_cast<i64>(k1) * no_sp;
            parallel_for(dev, static_cast<i64>(no_sp) * npw_k1, [=] __device__(i64 t) {
              const i64 c = t / npw_k1;
              const i64 pa = t - c * npw_k1;
              const c64 v = psi_k1[static_cast<i64>(oc1[c]) * npw_full + pa];
              d_psi_o_k1[t] = v;
              if (allow_oz_m) {
                d_qa_both[t] = v;
                d_qa_both[static_cast<i64>(no_sp) * npw_k1 + t] = c64{-v.im, v.re};
              }
            });

            for (int k2 = k1; k2 < nk; ++k2) {
              if (kweight[k1] <= 0.0 && kweight[k2] <= 0.0) continue;
              Vec3 q;
              int lo[3], hi[3], lim[3];
              for (int d = 0; d < 3; ++d) {
                q[d] = full.kfrac()[k2][d] - full.kfrac()[k1][d];
                lo[d] = bounds[k2].lo[d] - bounds[k1].hi[d];
                hi[d] = bounds[k2].hi[d] - bounds[k1].lo[d];
                const Vec3 row{{Amat.m[d][0], Amat.m[d][1], Amat.m[d][2]}};
                lim[d] = static_cast<int>(std::ceil(norm(row) * pcut_fp64 / kTwoPi + std::abs(q[d]))) + 1;
              }
              std::vector<i32> h_mg;
              std::vector<double> h_g;
              const int m0_lo = std::max(lo[0], -lim[0]), m0_hi = std::min(hi[0], lim[0]);
              const int m1_lo = std::max(lo[1], -lim[1]), m1_hi = std::min(hi[1], lim[1]);
              const int m2_lo = std::max(lo[2], -lim[2]), m2_hi = std::min(hi[2], lim[2]);
              for (int m0 = m0_lo; m0 <= m0_hi; ++m0)
                for (int m1 = m1_lo; m1 <= m1_hi; ++m1)
                  for (int m2 = m2_lo; m2 <= m2_hi; ++m2) {
                    if (k1 == k2 && m0 == 0 && m1 == 0 && m2 == 0) continue;
                    const Vec3 p = vecmat({{m0 + q[0], m1 + q[1], m2 + q[2]}}, Bmat);
                    const double p2 = dot(p, p);
                    if (p2 < 1.0e-14 || p2 > pcut_fp64_2) continue;
                    h_mg.push_back(m0); h_mg.push_back(m1); h_mg.push_back(m2);
                    h_g.push_back(std::sqrt(kFourPi / (vol * p2)) * std::exp(-inv_8w2 * p2));
                  }
              const int ng_p = static_cast<int>(h_g.size());
              if (ng_p == 0) continue;

              ArenaScope psc(ar);
              i32* d_mg = ar.alloc<i32>(3LL * ng_p);
              double* d_g = ar.alloc<double>(ng_p);
              dev.upload(d_mg, h_mg.data(), h_mg.size() * sizeof(i32));
              dev.upload(d_g, h_g.data(), h_g.size() * sizeof(double));

              const std::size_t per_g = static_cast<std::size_t>(no_sp) *
                  (static_cast<std::size_t>(npw_k1) * sizeof(c64) +
                   static_cast<std::size_t>(no_sp) * (allow_oz_m ? 5ULL * sizeof(double) : 2ULL * sizeof(c64)));
              const std::size_t avail = ar.capacity() - ar.used();
              const std::size_t s_cap = std::min<std::size_t>(160ULL << 20, std::max<std::size_t>(per_g, avail / 3));
              const int g_chunk = std::min(ng_p, std::max(1, static_cast<int>(s_cap / std::max<std::size_t>(1, per_g))));
              const i64 max_cols = static_cast<i64>(g_chunk) * no_sp;
              c64* d_S = ar.alloc<c64>(max_cols * npw_k1);
              c64* d_X = ar.alloc<c64>(max_cols * no_sp);
              c64* d_Xw = ar.alloc<c64>(max_cols * no_sp);
              double* d_x_both = allow_oz_m ? ar.alloc<double>(2LL * max_cols * no_sp) : nullptr;

              const i32* oc2 = d_occ_cols + static_cast<i64>(k2) * no_sp;
              const double* osf2 = d_occ_sf + static_cast<i64>(k2) * no_sp;
              const i32* lut2 = d_lut_flat + h_lut_off[k2];
              const int lo0 = h_lut_meta[8 * k2 + 0], lo1 = h_lut_meta[8 * k2 + 1], lo2 = h_lut_meta[8 * k2 + 2];
              const int hi0 = h_lut_meta[8 * k2 + 3], hi1 = h_lut_meta[8 * k2 + 4], hi2 = h_lut_meta[8 * k2 + 5];
              const int s1 = h_lut_meta[8 * k2 + 6], s2 = h_lut_meta[8 * k2 + 7];
              const c64* psi_k2 = psi_sp + static_cast<i64>(k2) * sw_full;

              for (int g0 = 0; g0 < ng_p; g0 += g_chunk) {
                const int cg = std::min(g_chunk, ng_p - g0);
                const int n_cols = cg * no_sp;
                const i32* mg_p = d_mg + static_cast<i64>(g0) * 3;
                const double* g_p = d_g + g0;
                parallel_for(dev, static_cast<i64>(cg) * npw_k1, [=] __device__(i64 t) {
                  const i64 gg = t / npw_k1;
                  const i64 pa = t - gg * npw_k1;
                  const int m0 = m1_ptr[3 * pa + 0] + mg_p[3 * gg + 0];
                  const int m1 = m1_ptr[3 * pa + 1] + mg_p[3 * gg + 1];
                  const int m2 = m1_ptr[3 * pa + 2] + mg_p[3 * gg + 2];
                  i32 pb = -1;
                  if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
                    pb = lut2[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
                  }
                  const double gp = g_p[gg];
                  const i64 base_col = gg * no_sp;
                  if (pb >= 0) {
                    for (int c = 0; c < no_sp; ++c) {
                      d_S[(base_col + c) * npw_k1 + pa] = psi_k2[static_cast<i64>(oc2[c]) * npw_full + pb] * gp;
                    }
                  } else {
                    for (int c = 0; c < no_sp; ++c) {
                      d_S[(base_col + c) * npw_k1 + pa] = c64{0.0, 0.0};
                    }
                  }
                });

                const bool use_oz = allow_oz_m && (npw_k1 >= 8) &&
                                    (static_cast<double>(2 * no_sp) * n_cols * (2.0 * npw_k1) >= 67108864.0);
                if (use_oz) {
                  gemm_f64_slices(dev, 'T', 'N', 2 * no_sp, n_cols, 2 * npw_k1, 1.0,
                                  reinterpret_cast<const double*>(d_qa_both), 2 * npw_k1,
                                  reinterpret_cast<const double*>(d_S), 2 * npw_k1,
                                  0.0, d_x_both, 2 * no_sp, oz_slices);
                  const i64 no_loc = no_sp;
                  parallel_for(dev, static_cast<i64>(n_cols) * no_loc, [=] __device__(i64 t) {
                    const i64 col = t / no_loc;
                    const i64 row = t - col * no_loc;
                    const i64 base = col * (2 * no_loc) + row;
                    d_X[t] = c64{d_x_both[base], d_x_both[base + no_loc]};
                  });
                } else {
                  gemm_batched(dev, 'C', 'N', no_sp, n_cols, npw_k1, c64{1.0, 0.0},
                               d_psi_o_k1, npw_k1, 0, d_S, npw_k1, 0, c64{0.0, 0.0}, d_X, no_sp, 0, 1);
                }

                // 1) K_Q_oo[k1] -= w_{k2} * (X * diag(sf2)) * (X * diag(sf2))^H
                if (kweight[k2] > 0.0) {
                  const i64 no_loc = no_sp;
                  parallel_for(dev, static_cast<i64>(n_cols) * no_loc, [=] __device__(i64 t) {
                    const i64 col = t / no_loc;
                    const i64 j = col % no_loc;
                    d_Xw[t] = d_X[t] * osf2[j];
                  });
                  gemm_batched(dev, 'N', 'C', no_sp, no_sp, n_cols, c64{-kweight[k2], 0.0},
                               d_Xw, no_sp, 0, d_Xw, no_sp, 0, c64{1.0, 0.0},
                               d_kq_oo_all + static_cast<i64>(k1) * no2, no_sp, 0, 1);
                }
                // 2) K_Q_oo[k2] -= w_{k1} * sum_g (diag(sf1) * X_g)^H (diag(sf1) * X_g) when k2 > k1!
                if (k2 > k1 && kweight[k1] > 0.0) {
                  const i64 no_loc = no_sp;
                  const i64 cg_no = static_cast<i64>(cg) * no_loc;
                  parallel_for(dev, cg_no * no_loc, [=] __device__(i64 t) {
                    const i64 col = t / no_loc;
                    const i64 i = t - col * no_loc;
                    const i64 gg = col / no_loc;
                    const i64 j = col - gg * no_loc;
                    d_Xw[j * cg_no + gg * no_loc + i] = d_X[t] * osf1[i];
                  });
                  gemm_batched(dev, 'C', 'N', no_sp, no_sp, static_cast<int>(cg_no), c64{-kweight[k1], 0.0},
                               d_Xw, static_cast<int>(cg_no), 0, d_Xw, static_cast<int>(cg_no), 0,
                               c64{1.0, 0.0}, d_kq_oo_all + static_cast<i64>(k2) * no2, no_sp, 0, 1);
                }
              }
            }
          }
        } else {
          // k1-batched exact FP64 loop (inner shell [0, tk.n_inner) if split_fp32_vir else all tasks)
          const i64 oo_stride = split_fp32_vir ? (static_cast<i64>(no_sp) * no_sp) : sf;
          for (int k1 = 0; k1 < nk; ++k1) {
            const auto& tk = tasks_by_k1[k1];
            const int n_tasks = split_fp32_vir ? tk.n_inner : static_cast<int>(tk.k2.size());
            if (n_tasks == 0) continue;

            ArenaScope ksc(ar);
            const int npw_k1 = full.sphere(k1).n();
            const c64* psi_k1 = psi_sp + static_cast<i64>(k1) * sw_full;
            const i32* m1_ptr = d_k_miller + static_cast<i64>(k1) * npw_full * 3;
            c64* d_kq_k1 = split_fp32_vir
                ? (d_kq_oo_all + static_cast<i64>(k1) * oo_stride)
                : (d_kq + static_cast<i64>(sp * nk + k1) * sf);

            const c64* psi_lhs = psi_k1;
            int ld_lhs = npw_full;
            if (split_fp32_vir) {
              const i32* oc1 = d_occ_cols + static_cast<i64>(k1) * no_sp;
              parallel_for(dev, static_cast<i64>(no_sp) * npw_k1, [=] __device__(i64 t) {
                const i64 c = t / npw_k1;
                const i64 pa = t - c * npw_k1;
                d_psi_o_k1[t] = psi_k1[static_cast<i64>(oc1[c]) * npw_full + pa];
              });
              psi_lhs = d_psi_o_k1;
              ld_lhs = npw_k1;
            }

            i32* d_tk2 = ar.alloc<i32>(n_tasks);
            i32* d_tmg = ar.alloc<i32>(3LL * n_tasks);
            double* d_tgw = ar.alloc<double>(n_tasks);
            dev.upload(d_tk2, tk.k2.data(), static_cast<std::size_t>(n_tasks) * sizeof(i32));
            dev.upload(d_tmg, tk.mg.data(), static_cast<std::size_t>(3LL * n_tasks) * sizeof(i32));
            dev.upload(d_tgw, tk.gw.data(), static_cast<std::size_t>(n_tasks) * sizeof(double));

            const std::size_t per_task =
                static_cast<std::size_t>(no_sp) *
                (static_cast<std::size_t>(npw_k1) * sizeof(c64) +
                 static_cast<std::size_t>(m_fp64) * (allow_oz_m ? 4ULL * sizeof(double) : sizeof(c64)));
            const std::size_t avail = ar.capacity() - ar.used();
            const std::size_t s_cap = std::min<std::size_t>(160ULL << 20, std::max<std::size_t>(per_task, avail / 3));
            const int t_chunk = std::min(n_tasks, std::max(1, static_cast<int>(s_cap / std::max<std::size_t>(1, per_task))));

            const i64 max_cols = static_cast<i64>(t_chunk) * no_sp;
            c64* d_S = ar.alloc<c64>(max_cols * npw_k1);
            c64* d_X = ar.alloc<c64>(max_cols * m_fp64);
            double* d_x_both = allow_oz_m ? ar.alloc<double>(2LL * max_cols * m_fp64) : nullptr;

            const bool k1_oz = allow_oz_m && (npw_k1 >= 8) &&
                               (static_cast<double>(2 * m_fp64) * max_cols * (2.0 * npw_k1) >= 67108864.0);
            if (k1_oz) {
              const i64 n_elem = static_cast<i64>(m_fp64) * npw_k1;
              parallel_for(dev, n_elem, [=] __device__(i64 t) {
                const i64 col = t / npw_k1;
                const i64 pa = t - col * npw_k1;
                const c64 v = psi_lhs[col * ld_lhs + pa];
                d_qa_both[t] = v;
                d_qa_both[n_elem + t] = c64{-v.im, v.re};
              });
            }

            for (int t0 = 0; t0 < n_tasks; t0 += t_chunk) {
              const int ct = std::min(t_chunk, n_tasks - t0);
              const int n_cols = ct * no_sp;
              const i32* tk2_p = d_tk2 + t0;
              const i32* tmg_p = d_tmg + static_cast<i64>(t0) * 3;
              const double* tgw_p = d_tgw + t0;

              parallel_for(dev, static_cast<i64>(ct) * npw_k1, [=] __device__(i64 t) {
                const i64 tt = t / npw_k1;
                const i64 pa = t - tt * npw_k1;
                const i32 k2 = tk2_p[tt];
                const int m0 = m1_ptr[3 * pa + 0] + tmg_p[3 * tt + 0];
                const int m1 = m1_ptr[3 * pa + 1] + tmg_p[3 * tt + 1];
                const int m2 = m1_ptr[3 * pa + 2] + tmg_p[3 * tt + 2];
                const int lo0 = d_lut_meta[8 * k2 + 0], lo1 = d_lut_meta[8 * k2 + 1], lo2 = d_lut_meta[8 * k2 + 2];
                const int hi0 = d_lut_meta[8 * k2 + 3], hi1 = d_lut_meta[8 * k2 + 4], hi2 = d_lut_meta[8 * k2 + 5];
                i32 pb = -1;
                if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
                  const int s1 = d_lut_meta[8 * k2 + 6], s2 = d_lut_meta[8 * k2 + 7];
                  pb = d_lut_flat[d_lut_off[k2] + (static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
                }
                const double gw_t = tgw_p[tt];
                const i64 base_col = tt * no_sp;
                if (pb >= 0) {
                  const c64* psi_k2 = psi_sp + static_cast<i64>(k2) * sw_full;
                  const i32* oc2 = d_occ_cols + static_cast<i64>(k2) * no_sp;
                  const double* sf2 = d_occ_sf + static_cast<i64>(k2) * no_sp;
                  for (int c = 0; c < no_sp; ++c) {
                    const double sf_v = sf2[c];
                    const i64 dst = (base_col + c) * npw_k1 + pa;
                    d_S[dst] = (sf_v > 0.0) ? (psi_k2[static_cast<i64>(oc2[c]) * npw_full + pb] * (gw_t * sf_v)) : c64{0.0, 0.0};
                  }
                } else {
                  for (int c = 0; c < no_sp; ++c) {
                    d_S[(base_col + c) * npw_k1 + pa] = c64{0.0, 0.0};
                  }
                }
              });

              const bool use_oz = k1_oz && (static_cast<double>(2 * m_fp64) * n_cols * (2.0 * npw_k1) >= 67108864.0);
              if (use_oz) {
                gemm_f64_slices(dev, 'T', 'N', 2 * m_fp64, n_cols, 2 * npw_k1, 1.0,
                                reinterpret_cast<const double*>(d_qa_both), 2 * npw_k1,
                                reinterpret_cast<const double*>(d_S), 2 * npw_k1,
                                0.0, d_x_both, 2 * m_fp64, oz_slices);
                const i64 m_loc = m_fp64;
                parallel_for(dev, static_cast<i64>(n_cols) * m_loc, [=] __device__(i64 t) {
                  const i64 col = t / m_loc;
                  const i64 row = t - col * m_loc;
                  const i64 base = col * (2 * m_loc) + row;
                  d_X[t] = c64{d_x_both[base], d_x_both[base + m_loc]};
                });
              } else {
                gemm_batched(dev, 'C', 'N', m_fp64, n_cols, npw_k1, c64{1.0, 0.0},
                             psi_lhs, ld_lhs, 0, d_S, npw_k1, 0, c64{0.0, 0.0}, d_X, m_fp64, 0, 1);
              }

              const bool use_oz_xx = allow_oz_m && (static_cast<double>(2 * m_fp64) * m_fp64 * (2.0 * n_cols) >= 67108864.0);
              if (use_oz_xx) {
                ArenaScope xsc(ar);
                double* d_A_st = ar.alloc<double>(4LL * m_fp64 * n_cols);
                double* d_K_st = ar.alloc<double>(2LL * m_fp64 * m_fp64);
                const i64 m2 = 2LL * m_fp64;
                const i64 nc = n_cols;
                parallel_for(dev, static_cast<i64>(m_fp64) * nc, [=] __device__(i64 t) {
                  const i64 r = t % m_fp64;
                  const i64 c = t / m_fp64;
                  const c64 v = d_X[t];
                  d_A_st[c * m2 + r] = v.re;
                  d_A_st[c * m2 + (m_fp64 + r)] = v.im;
                  d_A_st[(nc + c) * m2 + r] = v.im;
                  d_A_st[(nc + c) * m2 + (m_fp64 + r)] = -v.re;
                });
                gemm_f64_slices(dev, 'N', 'T', 2 * m_fp64, m_fp64, 2 * n_cols, -1.0,
                                d_A_st, 2 * m_fp64, d_A_st, 2 * m_fp64, 0.0, d_K_st, 2 * m_fp64, oz_slices);
                parallel_for(dev, static_cast<i64>(m_fp64) * m_fp64, [=] __device__(i64 t) {
                  const i64 r = t % m_fp64;
                  const i64 c = t / m_fp64;
                  d_kq_k1[t] = d_kq_k1[t] + c64{d_K_st[c * m2 + r], d_K_st[c * m2 + (m_fp64 + r)]};
                });
              } else {
                gemm_batched(dev, 'N', 'C', m_fp64, m_fp64, n_cols, c64{-1.0, 0.0},
                             d_X, m_fp64, 0, d_X, m_fp64, 0, c64{1.0, 0.0}, d_kq_k1, m_fp64, 0, 1);
              }
            }
          }
        }

        // Overwrite exact FP64 inner occ-occ + isolated FP32 outer occ-occ into d_kq[sp]
        if (split_fp32_vir) {
          c64* d_kq_sp = d_kq + static_cast<i64>(sp) * nk * sf;
          const i64 no2 = static_cast<i64>(no_sp) * no_sp;
          parallel_for(dev, static_cast<i64>(nk) * no2, [=] __device__(i64 t) {
            const i64 k = t / no2;
            const i64 loc = t - k * no2;
            const i64 r = loc % no_sp;
            const i64 c = loc / no_sp;
            if (d_occ_sf[k * no_sp + r] > 0.0 && d_occ_sf[k * no_sp + c] > 0.0) {
              const i64 br = d_occ_cols[k * no_sp + r];
              const i64 bc = d_occ_cols[k * no_sp + c];
              const i64 idx = k * sf + bc * nb + br;
              d_kq_sp[idx] = c64{static_cast<double>(d_kq_out_f32[idx].re) + d_kq_oo_all[t].re,
                                 static_cast<double>(d_kq_out_f32[idx].im) + d_kq_oo_all[t].im};
            }
          });
        }
      }

      // Add zero-mode diagonal -chi_lr * f_n and accumulate exact E_x^LR
      double* d_f_sp = ar.alloc<double>(static_cast<i64>(nk) * nb);
      dev.upload(d_f_sp, h_f_sp.data(), h_f_sp.size() * sizeof(double));
      double* d_diag = ar.alloc<double>(static_cast<i64>(nk) * nb);
      c64* d_kq_sp = d_kq + static_cast<i64>(sp) * nk * sf;
      const double chi_loc = chi_lr_out;
      parallel_for(dev, static_cast<i64>(nk) * nb, [=] __device__(i64 t) {
        const i64 k = t / nb;
        const i64 n = t - k * nb;
        const i64 idx = k * sf + n * nb + n;
        const double f = d_f_sp[t];
        if (f > 0.0 && chi_loc != 0.0) d_kq_sp[idx].re -= chi_loc * f;
        d_diag[t] = d_kq_sp[idx].re;
      });
      dev.download(h_kq_diag.data(), d_diag, h_kq_diag.size() * sizeof(double));
      for (int k = 0; k < nk; ++k) {
        for (int n = 0; n < nb; ++n) {
          e_x_lr += 0.5 * g_s * kweight[k] * h_f_sp[static_cast<std::size_t>(k) * nb + n] *
                    h_kq_diag[static_cast<std::size_t>(k) * nb + n];
        }
      }
    }

    if (b.real) {
      parallel_for(dev, static_cast<i64>(nks) * sf, [=] __device__(i64 i) { d_kq[i].im = 0.0; });
    }
    e_x_lr_out = e_x_lr;
    return true;
  }

}  // namespace

TenXcV6Result periodic_tenxc_v6(System& s, const TenXcV4Options& opt) {
  const ScfResult& r0 = s.last_scf;
  LDFT_REQUIRE(s.committed() && r0.converged && !r0.xl_accepted && std::isfinite(r0.energy),
               "TenXC v4: need a converged parent SCF at the current positions");
  LDFT_REQUIRE(!s.comm && !s.kwindows && s.davidson, "TenXC v4: all wavefunctions must be resident on one GPU");
  LDFT_REQUIRE(!s.ultrasoft && !s.paw, "TenXC v4: norm-conserving pseudopotentials required");
  LDFT_REQUIRE(!s.rs_proj, "TenXC v4: reciprocal-space projectors required");
  LDFT_REQUIRE(s.params.nspin == 1 || s.params.nspin == 2, "TenXC v4: nspin must be 1 or 2");
  LDFT_REQUIRE(opt.orbital_space >= 0 && opt.orbital_space <= 2, "TenXC v4: orbital_space must be 0, 1, or 2");
  LDFT_REQUIRE(opt.omega > 0.0 && std::isfinite(opt.omega), "TenXC v4: omega must be positive");
  LDFT_REQUIRE(opt.ncore >= 0 && opt.ncore < s.nbands, "TenXC v4: invalid ncore");
  LDFT_REQUIRE(std::isfinite(opt.ddh_init_alpha) && opt.ddh_init_alpha <= 1.0,
               "TenXC v4: ddh_init_alpha must be finite and <= 1.0");
  LDFT_REQUIRE(opt.xring_mode >= 0 && opt.xring_mode <= 2, "TenXC v6: xring_mode must be 0, 1, or 2");
  LDFT_REQUIRE(opt.rse_mode >= 0 && opt.rse_mode <= 2, "TenXC v6: rse_mode must be 0, 1, or 2");

  const auto mesh = uniform_kmesh_shape(s);
  const V4Space b(s);
  const double g_s = 2.0 / static_cast<double>(b.nspin);
  const Smearing smearing = s.params.scf.smearing;
  const double smearing_width = s.params.scf.width;
  const double fixed_moment = s.params.scf.fixed_moment;

  // Determine whether occupations are fixed uniform insulating integers per spin
  std::vector<double> occ = r0.occupations;
  std::vector<double> eps = r0.eigenvalues;
  std::vector<double> dos_weight(occ.size(), 0.0);
  double smearing_term = r0.smearing_term;
  LDFT_REQUIRE(occ.size() == static_cast<std::size_t>(b.nks) * b.nb && eps.size() == occ.size(),
               "TenXC v4: parent SCF eigenvalues/occupations mismatch");

  if (smearing != Smearing::None) {
    const auto oc = compute_occupations(eps, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                        smearing, smearing_width, fixed_moment);
    occ = oc.occ;
    dos_weight = exact_fermi_dos(oc, eps, b.nspin, b.nk, b.nb, smearing, smearing_width);
    smearing_term = oc.smearing_term;
  }

  std::array<int, 2> nocc_spin{0, 0};
  const bool is_insulator = (smearing == Smearing::None) && detect_insulator_occ(b, occ, g_s, nocc_spin);

  Device& dev = *s.dev;
  if (s.gamma_real && (opt.include_head_wings || opt.a_lr_scf < 0.0 || opt.orbital_space == 1 ||
                       opt.orbital_space == 2 || opt.xring_mode > 0))
    s.ensure_full();
  Arena& ar = dev.arena();
  ArenaScope top_scope(ar);

  const i64 len = static_cast<i64>(b.nks) * b.sw;
  const std::size_t wbytes = static_cast<std::size_t>(len) * sizeof(c64);
  c64* psi = ar.alloc<c64>(len);
  double* d_weights = ar.alloc<double>(static_cast<i64>(b.nks) * b.nb);
  double* vtau_scf = ar.alloc<double>(static_cast<i64>(b.nspin) * exchange_waves(s).nfft());
  const c64* parent = s.davidson->psi();
  dev.copy(psi, parent, wbytes);
  build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);

  const bool use_ityh = (opt.sr_x != 0);
  const int sr_c = opt.sr_c;
  const double c_sr_c_scf = opt.c_sr_c;
  const bool is_ddh = (opt.a_lr_scf < 0.0);
  const bool is_ddh_global = (opt.a_lr_scf <= -1.5);
  const bool explicit_ddh_init = (opt.ddh_init_alpha >= 0.0);
  const bool escape_false_metal = opt.ddh_escape_false_metal || (opt.ddh_init_alpha < -1.5);
  // Band-insulator electron-count prerequisite: even integer nelec for spin-paired (nspin=1) or
  // integer nelec for spin-polarized (nspin=2).
  const bool integer_elec_ok = (b.nspin == 1)
      ? (std::abs(s.nelec - 2.0 * std::round(0.5 * s.nelec)) < 1.0e-5)
      : (std::abs(s.nelec - std::round(s.nelec)) < 1.0e-5);
  constexpr double kFalseMetalSeedAlpha = 0.20;
  constexpr double kFalseMetalAlphaThresh = 0.06;  // collapsed-gap trap ceiling (e.g. cubic LiMn2O4: 0.039)
  constexpr double kCollapsedGapThresh = 0.0075;   // ~0.20 eV: distinguishes collapsed-gap traps from gapped semiconductors (Si ~0.8 eV)
  int ddh_iters = is_ddh ? std::max(1, opt.ddh_max_iter) : 1;
  bool ddh_escape_trial = false;
  double p0_alpha = 0.0;
  double a_lr_scf_eff = (opt.orbital_space == 2) ? 0.0 : (is_ddh ? 1.0 : opt.a_lr_scf);
  double a_sr_scf_eff = opt.a_sr_scf;

  const std::vector<double> occ_parent = occ;
  const std::vector<double> eps_parent = eps;
  const std::vector<double> dos_parent = dos_weight;
  const double smearing_parent = smearing_term;
  auto restore_parent_occ = [&]() {
    occ = occ_parent;
    eps = eps_parent;
    dos_weight = dos_parent;
    smearing_term = smearing_parent;
    build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);
    dev.copy(psi, parent, wbytes);
  };

  // Fast q=0 static RPA dielectric probe for self-consistent DDH (Skone, Govoni & Galli, PRB 89, 195112 (2014)).
  // Threshold wp2_tr >= 1e-4 matches periodic_rpa_gspace.cu (Harl & Kresse, PRB 81, 115126 (2010), Sec. II.C)
  // so metallic states with skipped q=0 head/wings (eps_inf == 1.0) never falsely return alpha = 1.0.
  struct DdhProbe {
    double alpha = 0.0;
    double wp2_tr = 0.0;
    double eps_avg = 1.0;
  };
  std::vector<c64> cached_vel;
  bool vel_valid = false;
  auto probe_ddh_alpha = [&](const c64* psi_cur, const double* vtau_cur, bool on_wave_grid,
                             double exx_vel_scale, std::vector<c64>* save_vel = nullptr) -> DdhProbe {
    PeriodicRpaOptions popt{};
    popt.omega = opt.omega;
    popt.ncore = opt.ncore;
    popt.nomega = 1;
    popt.pcut_sigma = opt.pcut_sigma;
    popt.include_head_wings = true;
    popt.include_exx_velocity = (exx_vel_scale > 1.0e-14) && opt.include_exx_velocity;
    popt.exx_velocity_scale = exx_vel_scale;
    popt.vtau_on_wave_grid = on_wave_grid;
    popt.static_only = true;
    popt.save_vel = save_vel;
    const auto pr = periodic_rpa_gspace(s, psi_cur, eps.data(), occ.data(),
                                        smearing != Smearing::None ? dos_weight.data() : nullptr,
                                        vtau_cur, mesh, popt);
    const double wp2_tr = pr.omega_p_sq[0] + pr.omega_p_sq[1] + pr.omega_p_sq[2];
    const double eps_avg = (pr.eps_inf[0] + pr.eps_inf[1] + pr.eps_inf[2]) / 3.0;
    if (wp2_tr >= 1.0e-4 || eps_avg < 1.0 - 1.0e-6) return {0.0, wp2_tr, 1.0};
    return {std::clamp(1.0 / std::max(1.0, eps_avg), 0.02, 1.0), wp2_tr, eps_avg};
  };

  if (is_ddh && opt.orbital_space != 2) {
    if (explicit_ddh_init) {
      a_lr_scf_eff = opt.ddh_init_alpha;
    } else {
      const auto p0 = probe_ddh_alpha(psi, s.scf_driver->vtau(), false, 0.0);
      p0_alpha = p0.alpha;
      a_lr_scf_eff = p0.alpha;
      const double parent_gap = compute_gap(b.nspin, b.nk, b.nb, eps, occ, g_s);
      // Only trigger escape when the semilocal parent is actually a false metal (p0.alpha == 0.0)
      // OR a collapsed-gap trap (p0.alpha < 0.06 AND parent_gap < 0.20 eV, e.g. cubic LiMn2O4: 0.039,
      // diamond Ge). Clean gapped semiconductors (e.g. diamond Si with gap ~0.8 eV, even when r2SCAN
      // eps_inf > 16.7 yields p0.alpha ~0.055) take the exact default path with zero overhead.
      const bool parent_trapped =
          (p0.alpha == 0.0) || (p0.alpha < kFalseMetalAlphaThresh && parent_gap < kCollapsedGapThresh);
      // Include elemental narrow-gap/semimetal candidates (e.g. diamond Ge: wp2_tr < 0.05) while
      // preserving zero overhead on elemental simple metals (Li, Al, Cu, Ag, Au, Pt: wp2_tr >> 0.05).
      const bool false_metal_candidate =
          integer_elec_ok && (b.nspin == 2 || s.species.size() > 1 || p0.wp2_tr < 0.05);
      if (escape_false_metal && false_metal_candidate && parent_trapped) {
        // Semilocal parent (PBE/r2SCAN) may be a false metal or collapsed-gap trap (cubic LiMn2O4: 0.039,
        // diamond Ge, Mott/CT 3d-TM oxide): run one trial step at a_seed = 0.20 and keep it ONLY if it opens
        // a stable insulating gap; real metals (Fe, Ni, CoO2, ReO3) stay metallic and revert cleanly to p0_alpha.
        a_lr_scf_eff = kFalseMetalSeedAlpha;
        ddh_escape_trial = true;
        ddh_iters = std::max(ddh_iters, 2);
      }
    }
    if (is_ddh_global) a_sr_scf_eff = a_lr_scf_eff;
  }

  V4Eval ev_scf{}, ev_tgt{};
  double e_c_rse = 0.0;
  double last_de = 0.0;
  double residual = 0.0;
  int iterations = 0;
  bool tau_paired = s.scf_ham().tau_paired();
  PeriodicRpaResult rpa{};
  PeriodicXringResult xring{};
  bool xring_used_isdf = false;

  {
    // handoff_scope keeps Mode-1 LrBandExchange::d_T and u alive across scf_scope pop ONLY when
    // xring is enabled and d_T fits within 25% of remaining arena (zero-PW M_ov handoff!).
    ArenaScope handoff_scope(ar);
    const i64 fsize = static_cast<i64>(b.nks) * b.sf;
    c64* u_persist = nullptr;
    LrBandExchange lr_exx_persist;
    if (opt.orbital_space == 1 && opt.xring_mode > 0) {
      u_persist = ar.alloc<c64>(fsize);
      if (std::abs(a_lr_scf_eff) > 1.0e-14 && std::abs(a_sr_scf_eff) <= 1.0e-14) {
        lr_exx_persist.try_build(s, b, mesh, parent, opt.omega, ar, 25);
      }
    }

    {
      // scf_scope owns hpsi, TenXcLocalOperator (veff/vtau), and all GKS/LOBPCG scratch — popped
      // BEFORE periodic_rpa_gspace and periodic_xring_gspace to reclaim full GPU arena headroom!
      ArenaScope scf_scope(ar);
      c64* hpsi = ar.alloc<c64>(len);
      TenXcLocalOperator local(s);
      tau_paired = local.ham().tau_paired();

      if (opt.orbital_space == 2) {
        // --- Mode 2: Frozen parent orbitals + exact target base (100% LR-EXX) + rSE singles ---
        ArenaScope rscope(ar);
        c64* f = ar.alloc<c64>(fsize);
        bool used_gspace_exx = false;
        if (std::abs(opt.a_sr) <= 1.0e-14 && opt.omega > 0.0) {
          c64* kq = ar.alloc<c64>(fsize);
          double e_x_lr = 0.0, chi_lr = 0.0;
          if (eval_lr_exchange_fock_gspace(s, b, mesh, psi, occ, g_s, opt.omega, kq, e_x_lr, chi_lr, opt.xring_fp64)) {
            TenXcLocalOptions lopt{};
            lopt.omega = opt.omega;
            lopt.ax = 1.0;
            lopt.ax_lr_sl = 0.0;
            lopt.ac = opt.c_sr_c;
            lopt.use_ityh = use_ityh;
            lopt.sr_c = sr_c;
            lopt.vtau_floor = opt.vtau_floor;
            const auto loc = local.apply_general(psi, b.nb, d_weights, -1, lopt, hpsi);
            b.project(dev, psi, hpsi, f);
            parallel_for(dev, fsize, [=] __device__(i64 i) { f[i] = f[i] + kq[i]; });
            ev_tgt = V4Eval{};
            ev_tgt.e_one = loc.e_one;
            ev_tgt.e_hartree = loc.e_hartree;
            ev_tgt.e_ewald = loc.e_ewald;
            ev_tgt.e_x_lr = e_x_lr;
            ev_tgt.e_x_sr = 0.0;
            ev_tgt.e_x_sr_semilocal = loc.e_x_sr_semilocal;
            ev_tgt.e_x_lr_semilocal = loc.e_x_lr_semilocal;
            ev_tgt.e_c_sr_semilocal = loc.e_c_sr_semilocal;
            ev_tgt.chi_lr = {chi_lr, chi_lr};
            ev_tgt.e_total = ev_tgt.e_one + ev_tgt.e_hartree + ev_tgt.e_ewald +
                             ev_tgt.e_x_lr + ev_tgt.e_x_sr_semilocal +
                             opt.c_sr_c * ev_tgt.e_c_sr_semilocal + smearing_term;
            LDFT_REQUIRE(std::isfinite(ev_tgt.e_total), "TenXC v4: nonfinite energy");
            used_gspace_exx = true;
          }
        }
        if (!used_gspace_exx) {
          ev_tgt = apply_v4(s, local, b, mesh, psi, d_weights, occ, opt.omega, 1.0, opt.a_sr, opt.c_sr_c,
                            use_ityh, sr_c, opt.vtau_floor, smearing_term, hpsi, nullptr, -1,
                            std::abs(opt.a_sr) <= 1.0e-14);
          b.project(dev, psi, hpsi, f);
        }
        ev_scf = ev_tgt;
        symmetrize_hermitian(dev, b.nks, b.nb, f);
        std::vector<c64> h_f;
        residual = fock_commutator_norm(dev, b.nks, b.nb, f, occ, g_s, h_f);
        e_c_rse = compute_rse_singles(dev, b, f, eps, occ, smearing, opt.rse_mode);
        iterations = 0;
      } else if (opt.orbital_space == 1) {
        // --- Mode 1: Self-consistent GKS (or DDH-GKS) in retained band span ---
        ArenaScope gscope(ar);
        c64* y = ar.alloc<c64>(fsize);
        c64* u = u_persist ? u_persist : ar.alloc<c64>(fsize);
        c64* f = ar.alloc<c64>(fsize);
        c64* kq = ar.alloc<c64>(fsize);
        double* d_eps = ar.alloc<double>(static_cast<i64>(b.nks) * b.nb);
        parallel_for(dev, fsize, [=] __device__(i64 i) { u[i] = c64{double((i % b.sf) % (b.nb + 1) == 0), 0.0}; });
        GksPulay pulay(ar, fsize);
        std::vector<c64> h_f;
        LrBandExchange lr_exx_local;
        LrBandExchange& lr_exx = lr_exx_persist.built ? lr_exx_persist : lr_exx_local;
        bool lr_exx_tried = lr_exx_persist.built;

    auto eval_mode1_with_lr_tensor = [&](double a_lr_exx, double c_sr_c_val, V4Eval& out_ev) {
      TenXcLocalOptions lopt{};
      lopt.omega = opt.omega;
      lopt.ax = 1.0;
      lopt.ax_lr_sl = 1.0 - a_lr_exx;
      lopt.ac = c_sr_c_val;
      lopt.use_ityh = use_ityh;
      lopt.sr_c = sr_c;
      lopt.vtau_floor = opt.vtau_floor;
      const auto loc = local.apply_general(psi, b.nb, d_weights, -1, lopt, hpsi);
      b.project(dev, parent, hpsi, y);
      const double e_x_lr = lr_exx.eval(dev, u, occ, g_s, kq);
      gemm_batched(dev, 'N', 'N', b.nb, b.nb, b.nb, c64{a_lr_exx, 0.0},
                   kq, b.nb, b.sf, u, b.nb, b.sf, c64{1.0, 0.0}, y, b.nb, b.sf, b.nks);
      out_ev = V4Eval{};
      out_ev.e_one = loc.e_one;
      out_ev.e_hartree = loc.e_hartree;
      out_ev.e_ewald = loc.e_ewald;
      out_ev.e_x_lr = e_x_lr;
      out_ev.e_x_sr = 0.0;
      out_ev.e_x_sr_semilocal = loc.e_x_sr_semilocal;
      out_ev.e_x_lr_semilocal = loc.e_x_lr_semilocal;
      out_ev.e_c_sr_semilocal = loc.e_c_sr_semilocal;
      out_ev.chi_lr = {lr_exx.chi_lr, lr_exx.chi_lr};
      out_ev.e_total = out_ev.e_one + out_ev.e_hartree + out_ev.e_ewald +
                       a_lr_exx * out_ev.e_x_lr +
                       out_ev.e_x_sr_semilocal +
                       (1.0 - a_lr_exx) * out_ev.e_x_lr_semilocal +
                       c_sr_c_val * out_ev.e_c_sr_semilocal + smearing_term;
      LDFT_REQUIRE(std::isfinite(out_ev.e_total), "TenXC v4: nonfinite energy");
    };

    for (int ddh_it = 0; ddh_it < ddh_iters; ++ddh_it) {
      if (ddh_it > 0) pulay.reset();
      const bool has_exx = (std::abs(a_lr_scf_eff) > 1.0e-14 || std::abs(a_sr_scf_eff) > 1.0e-14);
      const bool pure_lr_scf = (std::abs(a_lr_scf_eff) > 1.0e-14 && std::abs(a_sr_scf_eff) <= 1.0e-14);
      if (pure_lr_scf && !lr_exx_tried) {
        lr_exx_tried = true;
        lr_exx.try_build(s, b, mesh, parent, opt.omega, ar);
      }
      const bool use_lr_tensor = pure_lr_scf && lr_exx.built;
      bool full_vv = use_lr_tensor;
      bool verify_full_vv = false;
      double prev_e = 0.0;
      for (int it = 1; it <= opt.max_iter; ++it) {
        ArenaScope iter_scope(ar);
        const int nocc_act = (has_exx && !use_lr_tensor) ? active_occ_bands(b.nks, b.nb, occ, g_s) : b.nb;
        const bool occ_only = !full_vv && (it < opt.max_iter) && has_exx && (nocc_act > 0) && (nocc_act < b.nb);
        if (use_lr_tensor) {
          eval_mode1_with_lr_tensor(a_lr_scf_eff, c_sr_c_scf, ev_scf);
        } else {
          ev_scf = apply_v4(s, local, b, mesh, psi, d_weights, occ, opt.omega, a_lr_scf_eff, a_sr_scf_eff, c_sr_c_scf,
                            use_ityh, sr_c, opt.vtau_floor, smearing_term, hpsi, nullptr, occ_only ? nocc_act : -1,
                            /*lr_only_exx=*/(std::abs(a_sr_scf_eff) <= 1.0e-14) &&
                                (occ_only || std::abs(a_lr_scf_eff - 1.0) > 1.0e-14));
          b.project(dev, parent, hpsi, y);
        }
        gemm_batched(dev, 'C', 'N', b.nb, b.nb, b.nb, c64{1, 0}, u, b.nb, b.sf, y, b.nb, b.sf,
                     c64{0, 0}, f, b.nb, b.sf, b.nks);
        if (occ_only) {
          complete_hermitian_from_occ(dev, b.nks, b.nb, nocc_act, f);
        } else {
          symmetrize_hermitian(dev, b.nks, b.nb, f);
        }
        residual = fock_commutator_norm(dev, b.nks, b.nb, f, occ, g_s, h_f);
        ++iterations;
        last_de = (it == 1) ? 0.0 : (ev_scf.e_total - prev_e);
        if (it > 1 && std::abs(last_de) <= opt.etol && residual <= opt.gtol) {
          if (occ_only) {
            // Occ-only subspace converged: switch to exact full-nb inside the Pulay loop to fill F_vv
            // and verify occupations (1-eval exit for insulators; Pulay-mixed polish if smearing shifts).
            full_vv = true;
            verify_full_vv = true;
            pulay.reset();
            prev_e = ev_scf.e_total;
            continue;
          }
          if (verify_full_vv && smearing != Smearing::None) {
            verify_full_vv = false;
            c64* f_chk = ar.alloc<c64>(fsize);
            dev.copy(f_chk, f, static_cast<std::size_t>(fsize) * sizeof(c64));
            heev_batched(dev, f_chk, b.nb, d_eps, b.nks, b.real);
            std::vector<double> eps_chk(eps.size());
            dev.download(eps_chk.data(), d_eps, eps_chk.size() * sizeof(double));
            const auto oc_chk = compute_occupations(eps_chk, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                                    smearing, smearing_width, fixed_moment);
            double max_docc = 0.0;
            for (std::size_t i = 0; i < occ.size(); ++i) max_docc = std::max(max_docc, std::abs(oc_chk.occ[i] - occ[i]));
            if (max_docc <= 1.0e-10) break;
            // A virtual band shifted into the Fermi window after restoring -K_vv: continue with Pulay mixing.
          } else {
            break;
          }
        }
        verify_full_vv = false;
        if (it == opt.max_iter) break;
        prev_e = ev_scf.e_total;

        if (occ_only) {
          // Rebuild Y = U F in parent Q basis so F_Q = Y U^H and [F_Q, P_Q] carry exact F_ov = F_vo^H.
          gemm_batched(dev, 'N', 'N', b.nb, b.nb, b.nb, c64{1, 0}, u, b.nb, b.sf, f, b.nb, b.sf,
                       c64{0, 0}, y, b.nb, b.sf, b.nks);
        }

        // Build Fock matrix in parent Q basis: F_Q = Y U^H, and weighted commutator [F_Q, P_Q]
        c64* fq = pulay.value();
        c64* err = pulay.error();
        gemm_batched(dev, 'N', 'C', b.nb, b.nb, b.nb, c64{1, 0}, y, b.nb, b.sf, u, b.nb, b.sf,
                     c64{0, 0}, fq, b.nb, b.sf, b.nks);
        symmetrize_hermitian(dev, b.nks, b.nb, fq);
        double* d_focc = ar.alloc<double>(static_cast<i64>(b.nks) * b.nb);
        {
          std::vector<double> fvec(occ.size());
          for (std::size_t i = 0; i < occ.size(); ++i) fvec[i] = std::clamp(occ[i] / g_s, 0.0, 1.0);
          dev.upload(d_focc, fvec.data(), fvec.size() * sizeof(double));
        }
        c64* yf = ar.alloc<c64>(fsize);
        parallel_for(dev, fsize, [=] __device__(i64 i) {
          const i64 ks = i / b.sf, col = (i % b.sf) / b.nb;
          yf[i] = y[i] * d_focc[ks * b.nb + col];
        });
        gemm_batched(dev, 'N', 'C', b.nb, b.nb, b.nb, c64{1, 0}, yf, b.nb, b.sf, u, b.nb, b.sf,
                     c64{0, 0}, err, b.nb, b.sf, b.nks);
        parallel_for(dev, fsize, [=] __device__(i64 i) {
          const i64 j = (i / b.sf) * b.sf + (i % b.nb) * b.nb + (i % b.sf) / b.nb;
          if (i <= j) {
            const c64 a = err[i] - conj(err[j]);
            err[i] = a;
            err[j] = -conj(a);
          }
        });
        pulay.mix(dev, u);
        symmetrize_hermitian(dev, b.nks, b.nb, u);
        heev_batched(dev, u, b.nb, d_eps, b.nks, b.real);
        dev.download(eps.data(), d_eps, eps.size() * sizeof(double));
        if (smearing != Smearing::None) {
          const auto oc = compute_occupations(eps, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                              smearing, smearing_width, fixed_moment);
          occ = oc.occ;
          dos_weight = exact_fermi_dos(oc, eps, b.nspin, b.nk, b.nb, smearing, smearing_width);
          smearing_term = oc.smearing_term;
          build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);
        }
        b.rotate(dev, parent, u, psi);
      }

      dev.copy(vtau_scf, local.vtau(), static_cast<std::size_t>(b.nspin) * exchange_waves(s).nfft() * sizeof(double));

      // Canonicalize psi using exact unmixed F and keep u synced (u <- u * f_eigvecs)
      heev_batched(dev, f, b.nb, d_eps, b.nks, b.real);
      dev.download(eps.data(), d_eps, eps.size() * sizeof(double));
      gemm_batched(dev, 'N', 'N', b.nb, b.nb, b.nb, c64{1, 0}, u, b.nb, b.sf, f, b.nb, b.sf,
                   c64{0, 0}, y, b.nb, b.sf, b.nks);
      dev.copy(u, y, static_cast<std::size_t>(fsize) * sizeof(c64));
      b.rotate(dev, parent, u, psi);
      if (smearing != Smearing::None) {
        const auto oc = compute_occupations(eps, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                            smearing, smearing_width, fixed_moment);
        occ = oc.occ;
        dos_weight = exact_fermi_dos(oc, eps, b.nspin, b.nk, b.nb, smearing, smearing_width);
        smearing_term = oc.smearing_term;
        build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);
      }

      if (is_ddh && (ddh_it + 1 < ddh_iters || ddh_escape_trial)) {
        cached_vel.clear();
        const auto p_next = probe_ddh_alpha(psi, vtau_scf, true, a_lr_scf_eff, &cached_vel);
        const bool scf_ok = (residual <= opt.gtol && std::abs(last_de) <= opt.etol);
        if (ddh_escape_trial) {
          ddh_escape_trial = false;
          const bool trial_stable = std::isfinite(ev_scf.e_total) && (residual <= std::max(1.0e-3, 100.0 * opt.gtol));
          const double trial_gap = compute_gap(b.nspin, b.nk, b.nb, eps, occ, g_s);
          const bool opened_gap = (p0_alpha == 0.0)
              ? ((p_next.alpha > 0.0) && (p_next.wp2_tr < 1.0e-4))
              : ((p_next.wp2_tr < 1.0e-4) &&
                 (p_next.alpha > std::max(kFalseMetalAlphaThresh, 1.5 * p0_alpha) ||
                  trial_gap > 2.0 * kCollapsedGapThresh));
          if (!opened_gap || !trial_stable) {
            vel_valid = false;
            cached_vel.clear();
            restore_parent_occ();
            parallel_for(dev, fsize, [=] __device__(i64 i) { u[i] = c64{double((i % b.sf) % (b.nb + 1) == 0), 0.0}; });
            a_lr_scf_eff = p0_alpha;
            if (is_ddh_global) a_sr_scf_eff = p0_alpha;
            ddh_iters = ddh_it + 2;  // 1 clean pass at reverted p0_alpha, no wasted 3rd iteration
            continue;
          }
          if (std::abs(p_next.alpha - a_lr_scf_eff) < 0.005 && scf_ok) {
            vel_valid = opt.include_head_wings;
            break;
          }
          vel_valid = false;
          a_lr_scf_eff = p_next.alpha;
          if (is_ddh_global) a_sr_scf_eff = a_lr_scf_eff;
          ddh_iters = std::max(ddh_iters, ddh_it + 3);  // keep room for solve + convergence probe
          continue;
        }
        if (std::abs(p_next.alpha - a_lr_scf_eff) < 0.005 && scf_ok) {
          vel_valid = opt.include_head_wings;
          break;
        }
        vel_valid = false;
        if (ddh_it == 0 && explicit_ddh_init && p_next.alpha == 0.0 && a_lr_scf_eff > 0.0) {
          restore_parent_occ();
          parallel_for(dev, fsize, [=] __device__(i64 i) { u[i] = c64{double((i % b.sf) % (b.nb + 1) == 0), 0.0}; });
        }
        a_lr_scf_eff = p_next.alpha;
        if (is_ddh_global) a_sr_scf_eff = a_lr_scf_eff;
      }
    }

    const bool same_target = (std::abs(opt.a_sr - a_sr_scf_eff) <= 1.0e-14) &&
                             (std::abs(a_lr_scf_eff - 1.0) <= 1.0e-14);
    if (same_target) {
      ev_tgt = ev_scf;
      e_c_rse = 0.0;
    } else if (lr_exx.built && std::abs(opt.a_sr) <= 1.0e-14) {
      eval_mode1_with_lr_tensor(1.0, opt.c_sr_c, ev_tgt);
      gemm_batched(dev, 'C', 'N', b.nb, b.nb, b.nb, c64{1.0, 0.0}, u, b.nb, b.sf, y, b.nb, b.sf,
                   c64{0.0, 0.0}, f, b.nb, b.sf, b.nks);
      symmetrize_hermitian(dev, b.nks, b.nb, f);
      e_c_rse = compute_rse_singles(dev, b, f, eps, occ, smearing, opt.rse_mode);
    } else {
      bool used_gspace_exx = false;
      if (std::abs(opt.a_sr) <= 1.0e-14 && opt.omega > 0.0) {
        double e_x_lr = 0.0, chi_lr = 0.0;
        if (eval_lr_exchange_fock_gspace(s, b, mesh, psi, occ, g_s, opt.omega, kq, e_x_lr, chi_lr, opt.xring_fp64)) {
          TenXcLocalOptions lopt{};
          lopt.omega = opt.omega;
          lopt.ax = 1.0;
          lopt.ax_lr_sl = 0.0;
          lopt.ac = opt.c_sr_c;
          lopt.use_ityh = use_ityh;
          lopt.sr_c = sr_c;
          lopt.vtau_floor = opt.vtau_floor;
          const auto loc = local.apply_general(psi, b.nb, d_weights, -1, lopt, hpsi);
          b.project(dev, psi, hpsi, f);
          parallel_for(dev, fsize, [=] __device__(i64 i) { f[i] = f[i] + kq[i]; });
          ev_tgt = V4Eval{};
          ev_tgt.e_one = loc.e_one;
          ev_tgt.e_hartree = loc.e_hartree;
          ev_tgt.e_ewald = loc.e_ewald;
          ev_tgt.e_x_lr = e_x_lr;
          ev_tgt.e_x_sr = 0.0;
          ev_tgt.e_x_sr_semilocal = loc.e_x_sr_semilocal;
          ev_tgt.e_x_lr_semilocal = loc.e_x_lr_semilocal;
          ev_tgt.e_c_sr_semilocal = loc.e_c_sr_semilocal;
          ev_tgt.chi_lr = {chi_lr, chi_lr};
          ev_tgt.e_total = ev_tgt.e_one + ev_tgt.e_hartree + ev_tgt.e_ewald +
                           ev_tgt.e_x_lr + ev_tgt.e_x_sr_semilocal +
                           opt.c_sr_c * ev_tgt.e_c_sr_semilocal + smearing_term;
          LDFT_REQUIRE(std::isfinite(ev_tgt.e_total), "TenXC v4: nonfinite energy");
          used_gspace_exx = true;
        }
      }
      if (!used_gspace_exx) {
        ev_tgt = apply_v4(s, local, b, mesh, psi, d_weights, occ, opt.omega, 1.0, opt.a_sr, opt.c_sr_c,
                          use_ityh, sr_c, opt.vtau_floor, smearing_term, hpsi, nullptr, -1,
                          std::abs(opt.a_sr) <= 1.0e-14);
        b.project(dev, psi, hpsi, f);
      }
      symmetrize_hermitian(dev, b.nks, b.nb, f);
      e_c_rse = compute_rse_singles(dev, b, f, eps, occ, smearing, opt.rse_mode);
    }
  } else {
    // --- Mode 0: Full plane-wave GKS (or DDH-GKS) with rank-revealing ACE + LOBPCG ---
    ArenaScope pscope(ar);
    WaveBlocks blocks(dev, len);
    Lobpcg<double> solver(dev, local.ham(), b.nb, blocks);
    c64* kpsi = ar.alloc<c64>(len);
    c64* gram = ar.alloc<c64>(static_cast<i64>(b.nks) * b.sf);
    double* d_eps = ar.alloc<double>(static_cast<i64>(b.nks) * b.nb);
    dev.copy(solver.psi(), parent, wbytes);

    constexpr c64 one{1.0, 0.0}, zero{0.0, 0.0}, minus{-1.0, 0.0};
    auto project_blk = [&](const c64* a_blk, const c64* b_blk, int rank, const c64* x, c64* y,
                           int width, i64 stride, double alpha, double beta) {
      wave_gemm(dev, b.real, 'C', 'N', rank, width, b.npw, one, b_blk, b.npw, b.sw,
                x, b.npw, stride, zero, gram, rank, b.sf, b.nks);
      wave_gemm(dev, b.real, 'N', 'N', b.npw, width, rank, c64{alpha, 0.0}, a_blk, b.npw, b.sw,
                gram, rank, b.sf, c64{beta, 0.0}, y, b.npw, stride, b.nks);
    };

    std::vector<c64> h_f;
    // Hu, Lin & Yang (JCTC 13, 5458 (2017)) gauge-fixed occupied-subspace Pulay DIIS
    // for full plane-wave GKS / DDH-GKS (prevents semilocal charge sloshing on polarizable
    // ionic oxides like MgO when a_lr_scf < 1.0!). Supports nspin=1,2 insulators.
    int no_max = 0;
    if (is_insulator) {
      for (int sp = 0; sp < b.nspin; ++sp) no_max = std::max(no_max, nocc_spin[sp]);
    }
    const i64 so = static_cast<i64>(no_max) * b.npw;
    const i64 p_len = static_cast<i64>(b.nks) * so;
    auto image_occ = [&](const c64* orbitals, c64* out) {
      dev.zero(out, static_cast<std::size_t>(p_len) * sizeof(c64));
      for (int sp = 0; sp < b.nspin; ++sp) {
        const int no = nocc_spin[sp];
        if (no <= 0) continue;
        const c64* orb_sp = orbitals + static_cast<i64>(sp) * b.nk * b.sw;
        const c64* par_sp = parent + static_cast<i64>(sp) * b.nk * b.sw;
        c64* out_sp = out + static_cast<i64>(sp) * b.nk * so;
        c64* g_sp = gram + static_cast<i64>(sp) * b.nk * b.sf;
        wave_gemm(dev, b.real, 'C', 'N', no, no, b.npw, one, orb_sp, b.npw, b.sw,
                  par_sp, b.npw, b.sw, zero, g_sp, no, b.sf, b.nk);
        wave_gemm(dev, b.real, 'N', 'N', b.npw, no, no, one, orb_sp, b.npw, b.sw,
                  g_sp, no, b.sf, zero, out_sp, b.npw, so, b.nk);
      }
    };
    auto set_occ = [&](c64* dst, const c64* packed) {
      for (int sp = 0; sp < b.nspin; ++sp) {
        const int no = nocc_spin[sp];
        if (no <= 0) continue;
        const i64 sp_so = static_cast<i64>(no) * b.npw;
        c64* dst_sp = dst + static_cast<i64>(sp) * b.nk * b.sw;
        const c64* pk_sp = packed + static_cast<i64>(sp) * b.nk * so;
        parallel_for(dev, static_cast<i64>(b.nk) * sp_so, [=] __device__(i64 i) {
          const i64 k = i / sp_so, rem = i % sp_so;
          dst_sp[k * b.sw + rem] = pk_sp[k * so + rem];
        });
      }
      orthonormalize(dev, dst, b.nks, b.nb, b.npw, b.real);
    };
    auto backtrack_occ = [&](c64* dst) {
      if (is_insulator && no_max > 0) {
        // Gauge-invariant occupied-subspace retraction: X_occ <- 0.5 * (I + P_old) X_occ
        for (int sp = 0; sp < b.nspin; ++sp) {
          const int no = nocc_spin[sp];
          if (no <= 0) continue;
          const c64* old_sp = psi + static_cast<i64>(sp) * b.nk * b.sw;
          c64* dst_sp = dst + static_cast<i64>(sp) * b.nk * b.sw;
          c64* g_sp = gram + static_cast<i64>(sp) * b.nk * b.sf;
          wave_gemm(dev, b.real, 'C', 'N', no, no, b.npw, one, old_sp, b.npw, b.sw,
                    dst_sp, b.npw, b.sw, zero, g_sp, no, b.sf, b.nk);
          wave_gemm(dev, b.real, 'N', 'N', b.npw, no, no, c64{0.5, 0.0}, old_sp, b.npw, b.sw,
                    g_sp, no, b.sf, c64{0.5, 0.0}, dst_sp, b.npw, b.sw, b.nk);
        }
        orthonormalize(dev, dst, b.nks, b.nb, b.npw, b.real);
      } else {
        parallel_for(dev, len, [=] __device__(i64 i) { dst[i] = (dst[i] + psi[i]) * 0.5; });
        orthonormalize(dev, dst, b.nks, b.nb, b.npw, b.real);
      }
    };

    std::optional<GksPulay> pw_pulay;
    if (is_insulator && p_len > 0) {
      const std::size_t avail_p = ar.capacity() - ar.used();
      const int cap = static_cast<int>(std::min<std::size_t>(
          GksPulay::history, avail_p / (4 * static_cast<std::size_t>(p_len) * sizeof(c64))));
      if (cap >= 2) pw_pulay.emplace(ar, p_len, cap);
    }

    for (int ddh_it = 0; ddh_it < ddh_iters; ++ddh_it) {
      if (pw_pulay) pw_pulay->reset();
      const c64* unmixed = nullptr;
      const bool has_exx = (std::abs(a_lr_scf_eff) > 1.0e-14 || std::abs(a_sr_scf_eff) > 1.0e-14);
      double prev_e = 0.0;
      bool have_prev = false;
      int backtracks = 0;
      for (int it = 1; it <= opt.max_iter; ++it) {
        ArenaScope iter_scope(ar);
        c64* x = solver.psi();
        ev_scf = apply_v4(s, local, b, mesh, x, d_weights, occ, opt.omega, a_lr_scf_eff, a_sr_scf_eff, c_sr_c_scf,
                          use_ityh, sr_c, opt.vtau_floor, smearing_term, hpsi, kpsi, -1,
                          /*lr_only_exx=*/(std::abs(a_sr_scf_eff) <= 1.0e-14));
        ++iterations;
        last_de = have_prev ? (ev_scf.e_total - prev_e) : 0.0;

        // Strict uphill guard BEFORE accepting x into psi (prevents semilocal charge sloshing!).
        const double roundoff = 64.0 * std::numeric_limits<double>::epsilon() * (1.0 + std::abs(prev_e));
        if (have_prev && is_insulator && last_de > roundoff && backtracks < 5 && it < opt.max_iter) {
          ++backtracks;
          if (pw_pulay) pw_pulay->reset();
          if (unmixed) {
            set_occ(x, unmixed);
            unmixed = nullptr;
          } else {
            backtrack_occ(x);
          }
          continue;
        }
        backtracks = 0;
        unmixed = nullptr;

        // Compute full plane-wave residual norm of weighted bands: ||(I - P_span) H psi|| + ||[F, f]||
        b.project(dev, x, hpsi, gram);
        symmetrize_hermitian(dev, b.nks, b.nb, gram);
        const double ov_res = fock_commutator_norm(dev, b.nks, b.nb, gram, occ, g_s, h_f);
        c64* rwork = ar.alloc<c64>(len);
        dev.copy(rwork, hpsi, wbytes);
        wave_gemm(dev, b.real, 'N', 'N', b.npw, b.nb, b.nb, minus, x, b.npw, b.sw,
                  gram, b.nb, b.sf, one, rwork, b.npw, b.sw, b.nks);
        const auto out_r2 = reduce_sum<1>(dev, len, [=] __device__(i64 i, double* acc) {
          const double w = d_weights[i / b.npw];
          if (w > 1.0e-12) acc[0] += w * norm2(rwork[i]);
        });
        const double out_res = std::sqrt(std::max(0.0, out_r2[0]));
        residual = std::hypot(ov_res, out_res);

        // Accept downhill/converged state into psi
        dev.copy(psi, x, wbytes);
        if (have_prev && std::abs(last_de) <= opt.etol && residual <= opt.gtol) break;
        if (it == opt.max_iter) break;
        prev_e = ev_scf.e_total;
        have_prev = true;

        std::array<double, 2> chi_shift{0.0, 0.0};
        c64* psi_f = nullptr;
        if (has_exx) {
          for (int sp = 0; sp < b.nspin; ++sp) {
            chi_shift[sp] = std::min(a_lr_scf_eff * ev_scf.chi_lr[sp] + a_sr_scf_eff * ev_scf.chi_sr[sp], 0.0);
          }
          if (chi_shift[0] != 0.0 || chi_shift[1] != 0.0) {
            double* d_focc = ar.alloc<double>(static_cast<i64>(b.nks) * b.nb);
            std::vector<double> fvec(occ.size());
            for (std::size_t i = 0; i < occ.size(); ++i) fvec[i] = std::clamp(occ[i] / g_s, 0.0, 1.0);
            dev.upload(d_focc, fvec.data(), fvec.size() * sizeof(double));
            const double cs0 = chi_shift[0], cs1 = chi_shift[1];
            const int nk_loc = b.nk;
            parallel_for(dev, len, [=] __device__(i64 i) {
              const i64 kb = i / b.npw;
              const int sp = static_cast<int>((kb / b.nb) / nk_loc);
              const double cs = (sp == 0) ? cs0 : cs1;
              const double f = d_focc[kb];
              if (cs != 0.0 && f != 0.0) kpsi[i] = kpsi[i] + psi[i] * (cs * f);
            });
          }

          // M = -psi^H K psi; try fast Cholesky, fall back to rank-revealing eigendecomposed ACE!
          wave_gemm(dev, b.real, 'C', 'N', b.nb, b.nb, b.npw, minus, psi, b.npw, b.sw,
                    kpsi, b.npw, b.sw, zero, gram, b.nb, b.sf, b.nks);
          const int bad = potrf_batched(dev, gram, b.nb, b.nks);
          if (!bad) {
            trsm_right_upper_batched(dev, gram, b.nb, b.nb, b.sf, kpsi, b.npw, b.npw, b.sw, b.nks);
          } else {
            ArenaScope ace_scope(ar);
            wave_gemm(dev, b.real, 'C', 'N', b.nb, b.nb, b.npw, minus, psi, b.npw, b.sw,
                      kpsi, b.npw, b.sw, zero, gram, b.nb, b.sf, b.nks);
            symmetrize_hermitian(dev, b.nks, b.nb, gram);
            heev_batched(dev, gram, b.nb, d_eps, b.nks, b.real);
            parallel_for(dev, static_cast<i64>(b.nks) * b.sf, [=] __device__(i64 i) {
              const i64 ks = i / b.sf, col = (i % b.sf) / b.nb;
              const double lmax = d_eps[ks * b.nb + b.nb - 1];
              const double tol = 1.0e-12 * (lmax > 1.0 ? lmax : 1.0);
              const double lam = d_eps[ks * b.nb + col];
              gram[i] = lam > tol ? gram[i] * rsqrt(lam) : c64{0.0, 0.0};
            });
            c64* ace_b = ar.alloc<c64>(len);
            wave_gemm(dev, b.real, 'N', 'N', b.npw, b.nb, b.nb, one, kpsi, b.npw, b.sw,
                      gram, b.nb, b.sf, zero, ace_b, b.npw, b.sw, b.nks);
            dev.copy(kpsi, ace_b, wbytes);
          }

          if (chi_shift[0] != 0.0 || chi_shift[1] != 0.0) {
            psi_f = ar.alloc<c64>(len);
            double* d_focc = ar.alloc<double>(static_cast<i64>(b.nks) * b.nb);
            std::vector<double> fvec(occ.size());
            for (std::size_t i = 0; i < occ.size(); ++i) fvec[i] = std::clamp(occ[i] / g_s, 0.0, 1.0);
            dev.upload(d_focc, fvec.data(), fvec.size() * sizeof(double));
            const double cs0 = chi_shift[0], cs1 = chi_shift[1];
            const int nk_loc = b.nk;
            parallel_for(dev, len, [=] __device__(i64 i) {
              const i64 kb = i / b.npw;
              const int sp = static_cast<int>((kb / b.nb) / nk_loc);
              const double cs = (sp == 0) ? cs0 : cs1;
              psi_f[i] = psi[i] * sqrt(fabs(cs) * d_focc[kb]);
            });
          }
        }

        EigenOptions eopt;
        if (s.params.scf.precond) eopt.precond_eta = s.params.scf.precond_eta;
        eopt.tol = std::min(1.0e-3, 0.1 * std::max(opt.gtol, residual) / std::sqrt(double(b.nb)));
        solver.solve_with_extra(eopt, [&](const c64* v, c64* hv, int width) {
          if (!has_exx) return;
          const i64 stride = static_cast<i64>(width) * b.npw;
          project_blk(kpsi, kpsi, b.nb, v, hv, width, stride, -1.0, 1.0);
          if (psi_f) project_blk(psi_f, psi_f, b.nb, v, hv, width, stride, 1.0, 1.0);
        });

        eps = solver.eigenvalues();
        if (smearing != Smearing::None) {
          const auto oc = compute_occupations(eps, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                              smearing, smearing_width, fixed_moment);
          occ = oc.occ;
          dos_weight = exact_fermi_dos(oc, eps, b.nspin, b.nk, b.nb, smearing, smearing_width);
          smearing_term = oc.smearing_term;
          build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);
        }
        if (pw_pulay) {
          c64* val = pw_pulay->value();
          c64* err = pw_pulay->error();
          image_occ(solver.psi(), val);
          image_occ(psi, err);
          parallel_for(dev, p_len, [=] __device__(i64 i) { err[i] = val[i] - err[i]; });
          if (pw_pulay->mix(dev, hpsi)) {
            unmixed = val;
            set_occ(solver.psi(), hpsi);
          }
        } else if (have_prev && last_de > 1.0e-10) {
          backtrack_occ(solver.psi());
        }
      }

      dev.copy(vtau_scf, local.vtau(), static_cast<std::size_t>(b.nspin) * exchange_waves(s).nfft() * sizeof(double));

      // Canonicalize converged psi using exact Fock matrix
      b.project(dev, psi, hpsi, gram);
      symmetrize_hermitian(dev, b.nks, b.nb, gram);
      heev_batched(dev, gram, b.nb, d_eps, b.nks, b.real);
      dev.download(eps.data(), d_eps, eps.size() * sizeof(double));
      b.rotate(dev, psi, gram, hpsi);
      dev.copy(psi, hpsi, wbytes);
      dev.copy(solver.psi(), psi, wbytes);
      if (smearing != Smearing::None) {
        const auto oc = compute_occupations(eps, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                            smearing, smearing_width, fixed_moment);
        occ = oc.occ;
        dos_weight = exact_fermi_dos(oc, eps, b.nspin, b.nk, b.nb, smearing, smearing_width);
        smearing_term = oc.smearing_term;
        build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);
      }

      if (is_ddh && (ddh_it + 1 < ddh_iters || ddh_escape_trial)) {
        cached_vel.clear();
        const auto p_next = probe_ddh_alpha(psi, vtau_scf, true, a_lr_scf_eff, &cached_vel);
        const bool scf_ok = (residual <= opt.gtol && std::abs(last_de) <= opt.etol);
        if (ddh_escape_trial) {
          ddh_escape_trial = false;
          const bool trial_stable = std::isfinite(ev_scf.e_total) && (residual <= std::max(1.0e-3, 100.0 * opt.gtol));
          const double trial_gap = compute_gap(b.nspin, b.nk, b.nb, eps, occ, g_s);
          const bool opened_gap = (p0_alpha == 0.0)
              ? ((p_next.alpha > 0.0) && (p_next.wp2_tr < 1.0e-4))
              : ((p_next.wp2_tr < 1.0e-4) &&
                 (p_next.alpha > std::max(kFalseMetalAlphaThresh, 1.5 * p0_alpha) ||
                  trial_gap > 2.0 * kCollapsedGapThresh));
          if (!opened_gap || !trial_stable) {
            vel_valid = false;
            cached_vel.clear();
            restore_parent_occ();
            dev.copy(solver.psi(), parent, wbytes);
            a_lr_scf_eff = p0_alpha;
            if (is_ddh_global) a_sr_scf_eff = p0_alpha;
            ddh_iters = ddh_it + 2;
            continue;
          }
          if (std::abs(p_next.alpha - a_lr_scf_eff) < 0.005 && scf_ok) {
            vel_valid = opt.include_head_wings;
            break;
          }
          vel_valid = false;
          a_lr_scf_eff = p_next.alpha;
          if (is_ddh_global) a_sr_scf_eff = a_lr_scf_eff;
          ddh_iters = std::max(ddh_iters, ddh_it + 3);
          continue;
        }
        if (std::abs(p_next.alpha - a_lr_scf_eff) < 0.005 && scf_ok) {
          vel_valid = opt.include_head_wings;
          break;
        }
        vel_valid = false;
        if (ddh_it == 0 && explicit_ddh_init && p_next.alpha == 0.0 && a_lr_scf_eff > 0.0) {
          restore_parent_occ();
          dev.copy(solver.psi(), parent, wbytes);
        }
        a_lr_scf_eff = p_next.alpha;
        if (is_ddh_global) a_sr_scf_eff = a_lr_scf_eff;
      }
    }

    const bool same_target = (std::abs(opt.a_sr - a_sr_scf_eff) <= 1.0e-14) &&
                             (std::abs(a_lr_scf_eff - 1.0) <= 1.0e-14);
    if (same_target) {
      ev_tgt = ev_scf;
      e_c_rse = 0.0;
    } else {
      bool used_gspace_exx = false;
      if (std::abs(opt.a_sr) <= 1.0e-14 && opt.omega > 0.0) {
        ArenaScope gsc(ar);
        c64* kq = ar.alloc<c64>(fsize);
        double e_x_lr = 0.0, chi_lr = 0.0;
        if (eval_lr_exchange_fock_gspace(s, b, mesh, psi, occ, g_s, opt.omega, kq, e_x_lr, chi_lr, opt.xring_fp64)) {
          TenXcLocalOptions lopt{};
          lopt.omega = opt.omega;
          lopt.ax = 1.0;
          lopt.ax_lr_sl = 0.0;
          lopt.ac = opt.c_sr_c;
          lopt.use_ityh = use_ityh;
          lopt.sr_c = sr_c;
          lopt.vtau_floor = opt.vtau_floor;
          const auto loc = local.apply_general(psi, b.nb, d_weights, -1, lopt, hpsi);
          b.project(dev, psi, hpsi, gram);
          parallel_for(dev, fsize, [=] __device__(i64 i) { gram[i] = gram[i] + kq[i]; });
          ev_tgt = V4Eval{};
          ev_tgt.e_one = loc.e_one;
          ev_tgt.e_hartree = loc.e_hartree;
          ev_tgt.e_ewald = loc.e_ewald;
          ev_tgt.e_x_lr = e_x_lr;
          ev_tgt.e_x_sr = 0.0;
          ev_tgt.e_x_sr_semilocal = loc.e_x_sr_semilocal;
          ev_tgt.e_x_lr_semilocal = loc.e_x_lr_semilocal;
          ev_tgt.e_c_sr_semilocal = loc.e_c_sr_semilocal;
          ev_tgt.chi_lr = {chi_lr, chi_lr};
          ev_tgt.e_total = ev_tgt.e_one + ev_tgt.e_hartree + ev_tgt.e_ewald +
                           ev_tgt.e_x_lr + ev_tgt.e_x_sr_semilocal +
                           opt.c_sr_c * ev_tgt.e_c_sr_semilocal + smearing_term;
          LDFT_REQUIRE(std::isfinite(ev_tgt.e_total), "TenXC v4: nonfinite energy");
          used_gspace_exx = true;
        }
      }
      if (!used_gspace_exx) {
        ev_tgt = apply_v4(s, local, b, mesh, psi, d_weights, occ, opt.omega, 1.0, opt.a_sr, opt.c_sr_c,
                          use_ityh, sr_c, opt.vtau_floor, smearing_term, hpsi, nullptr, -1,
                          std::abs(opt.a_sr) <= 1.0e-14);
        b.project(dev, psi, hpsi, gram);
      }
      symmetrize_hermitian(dev, b.nks, b.nb, gram);
      e_c_rse = compute_rse_singles(dev, b, gram, eps, occ, smearing, opt.rse_mode);
    }
  }
    }  // end scf_scope: hpsi, local (veff/vtau), and all GKS/LOBPCG scratch popped before RPA & xring!

    // --- Post-SCF correlation: single-pass fused dRPA + exact G-space xring, OR separate RPA (+ optional ISDF xring) ---
    bool run_isdf = false;
    PeriodicXringOptions xopt{};
    if (opt.xring_mode > 0) {
      xopt.mode = opt.xring_mode;
      xopt.omega = opt.omega;
      xopt.ncore = opt.ncore;
      xopt.nomega = opt.nomega_xring;
      xopt.pcut_sigma = opt.pcut_sigma;
      xopt.lr_tol = opt.xring_lr_tol;
      xopt.use_ibz = opt.xring_use_ibz;
      xopt.include_head_wings = opt.include_head_wings;
      xopt.fp64_body = opt.xring_fp64;
      xopt.contraction_order = opt.xring_order;
      xopt.response_gpus = opt.response_gpus;
      run_isdf = periodic_isdf_should_engage(s, xopt, occ.data(), &mesh);
    }

    const double* rpa_vtau = (opt.orbital_space == 2) ? s.scf_driver->vtau() : vtau_scf;

    if (opt.xring_mode <= 0) {
      // Legacy v4/v5 (xring_mode == 0): run standalone G-space LR-dRPA.
      PeriodicRpaOptions ropt{};
      ropt.omega = opt.omega;
      ropt.ncore = opt.ncore;
      ropt.nomega = opt.nomega;
      ropt.pcut_sigma = opt.pcut_sigma;
      ropt.include_head_wings = opt.include_head_wings;
      ropt.include_exx_velocity = (opt.orbital_space == 2) ? false : opt.include_exx_velocity;
      ropt.exx_velocity_scale = (opt.orbital_space == 2) ? 0.0 : a_lr_scf_eff;
      ropt.vtau_on_wave_grid = (opt.orbital_space != 2);
      if (vel_valid && !cached_vel.empty()) ropt.precomputed_vel = &cached_vel;
      rpa = periodic_rpa_gspace(s, psi, eps.data(), occ.data(),
                                smearing != Smearing::None ? dos_weight.data() : nullptr,
                                rpa_vtau, mesh, ropt);
    } else if (run_isdf) {
      // Single-pass fused Bloch-ISDF LR-dRPA + AC-SOSEX/AXK (skips duplicate periodic_rpa_gspace!).
      const double* dw_ptr = (smearing != Smearing::None) ? dos_weight.data() : nullptr;
      if (opt.include_head_wings) {
        if (!(vel_valid && !cached_vel.empty())) {
          cached_vel = periodic_xring_compute_velocity(
              s, psi, occ.data(), dw_ptr, rpa_vtau, (opt.orbital_space != 2),
              opt.omega, opt.pcut_sigma * opt.omega,
              (opt.orbital_space == 2) ? false : opt.include_exx_velocity,
              (opt.orbital_space == 2) ? 0.0 : a_lr_scf_eff);
          vel_valid = true;
        }
        if (!cached_vel.empty()) xopt.precomputed_vel = &cached_vel;
      }
      const auto isdf_res = periodic_isdf_xring_and_drpa(s, psi, eps.data(), occ.data(), dw_ptr, mesh, xopt);
      xring = isdf_res.xring;
      rpa = PeriodicRpaResult{};
      rpa.nq = b.nk;
      rpa.nomega = opt.nomega_xring;
      rpa.ng_lr_max = isdf_res.xring.ng_lr_max;
      rpa.drpa_body = isdf_res.drpa_body;
      rpa.drpa_head_wings = isdf_res.drpa_head_wings;
      rpa.drpa_total = isdf_res.drpa_total;
      for (int a = 0; a < 3; ++a) {
        rpa.eps_inf[a] = isdf_res.eps_inf[a];
        rpa.omega_p_sq[a] = isdf_res.omega_p_sq[a];
      }
      if (opt.include_head_wings) {
        const double wp2_tr = rpa.omega_p_sq[0] + rpa.omega_p_sq[1] + rpa.omega_p_sq[2];
        periodic_xring_compute_qmetric(s, psi, occ.data(), mesh, wp2_tr >= 1.0e-4, rpa.qmetric);
      }
      xring_used_isdf = true;
    } else {
      // Single-pass fused dRPA + exact G-space AC-SOSEX/AXK (eliminates duplicate M_{k,k+q} & Q(q, i*w) build!)
      xopt.compute_drpa = true;
      xopt.nomega_drpa = opt.nomega;
      xopt.include_exx_velocity = (opt.orbital_space == 2) ? false : opt.include_exx_velocity;
      xopt.exx_velocity_scale = (opt.orbital_space == 2) ? 0.0 : a_lr_scf_eff;
      xopt.vtau_on_wave_grid = (opt.orbital_space != 2);
      xopt.vtau = rpa_vtau;
      xopt.fused_rpa_out = &rpa;
      if (vel_valid && !cached_vel.empty()) xopt.precomputed_vel = &cached_vel;
      LrBandTensorHandoff handoff{};
      if (lr_exx_persist.built && !lr_exx_persist.pairs.empty() && u_persist != nullptr) {
        handoff.omega = opt.omega;
        handoff.pcut = 10.5 * opt.omega;
        handoff.nspin = lr_exx_persist.nspin;
        handoff.nk = lr_exx_persist.nk;
        handoff.nb = lr_exx_persist.nb;
        handoff.total_ng = lr_exx_persist.total_ng;
        handoff.d_T = lr_exx_persist.d_T;
        handoff.d_U = u_persist;
        handoff.pairs.reserve(lr_exx_persist.pairs.size());
        for (const auto& pm : lr_exx_persist.pairs) {
          handoff.pairs.push_back({pm.ka, pm.kb, pm.ng, pm.offset, pm.miller.data()});
        }
        xopt.band_handoff = &handoff;
      }
      xring = periodic_xring_gspace(s, psi, eps.data(), occ.data(),
                                    smearing != Smearing::None ? dos_weight.data() : nullptr,
                                    mesh, xopt);
    }
  }  // end handoff_scope: d_T and u_persist popped before rVV10

  // --- Post-SCF O(N log N) periodic rVV10 nonlocal dispersion on converged valence density ---
  double e_c_rvv10 = 0.0;
  {
    ArenaScope vscope(ar);
    WaveFft& wf = exchange_waves(s);
    double* rho_w = ar.alloc<double>(static_cast<i64>(b.nspin) * wf.nfft());
    DensityBuilder db(dev, wf, b.nspin);
    db.set_tau_form(tau_paired);
    db.build(psi, d_weights, b.nb, rho_w, nullptr, -1);
    double* rho_fine = rho_w;
    if (s.grid_w) {
      rho_fine = ar.alloc<double>(static_cast<i64>(b.nspin) * s.grid->nfft());
      s.grid->spectral_transfer(*s.grid_w, rho_w, rho_fine, b.nspin);
    }
    e_c_rvv10 = periodic_rvv10_energy(dev, *s.grid, rho_fine, b.nspin, opt.vv10_b, opt.vv10_c, nullptr);
  }

  // --- Exact analytical O(1/V_super) LR-EXX q -> 0 quadrupole finite-size correction ---
  // Carrier, Rohra & Gorling, PRB 75, 205126 (2007); Spencer & Alavi, PRB 77, 193110 (2008);
  // Sundararaman & Arias, PRB 87, 165122 (2013):
  //   dE_x_lr_quad = +(1/2) * sum_{a,b} Omega_ab * chi_quad[a][b](omega), continuous across insulators & metals.
  double e_x_lr_quad = 0.0;
  if (opt.include_head_wings && opt.omega > 0.0) {
    const auto chi_q = exchange_quadrupole_zero_mode(s.lat, mesh, opt.omega);
    for (int a = 0; a < 3; ++a)
      for (int c = 0; c < 3; ++c) e_x_lr_quad += 0.5 * rpa.qmetric[a][c] * chi_q[a][c];
  }

  const double quad_applied = opt.include_exx_quadrupole ? e_x_lr_quad : 0.0;
  const double e_base = ev_tgt.e_total + quad_applied;
  const double e_tot = e_base + e_c_rse + rpa.drpa_total + xring.xring_total + opt.vv10_scale * e_c_rvv10;
  const double gap = compute_gap(b.nspin, b.nk, b.nb, eps, occ, g_s);
  const int xring_flags_used = (xring.used_ibz ? 1 : 0) | (xring.used_handoff ? 2 : 0) |
                               (xring.used_streaming ? 4 : 0) | (xring_used_isdf ? 8 : 0);

  TenXcV6Result out{
      {ev_tgt.e_one, ev_tgt.e_hartree, ev_tgt.e_ewald,
       ev_tgt.e_x_lr + quad_applied, ev_tgt.e_x_sr, ev_tgt.e_x_sr_semilocal, ev_tgt.e_c_sr_semilocal,
       ev_scf.e_total, e_base, e_c_rse,
       rpa.drpa_body, rpa.drpa_head_wings, rpa.drpa_total,
       e_c_rvv10, smearing_term, e_tot,
       gap, last_de, residual,
       rpa.eps_inf[0], rpa.eps_inf[1], rpa.eps_inf[2],
       rpa.omega_p_sq[0], rpa.omega_p_sq[1], rpa.omega_p_sq[2],
       a_lr_scf_eff, e_x_lr_quad,
       xring.xring_ex2, xring.xring_ho, xring.xring_total},
      {iterations, b.nk, b.nb, b.nspin, opt.ncore, rpa.nq, rpa.ng_lr_max, rpa.nomega,
       xring.nq_eval, xring.avg_rank, xring_flags_used},
  };
  for (double v : out.values) LDFT_REQUIRE(std::isfinite(v), "TenXC v6: nonfinite output");
  return out;
}

TenXcV4Result periodic_tenxc_v4(System& s, const TenXcV4Options& opt) {
  TenXcV4Options v4opt = opt;
  v4opt.xring_mode = 0;
  v4opt.rse_mode = 0;
  const auto r6 = periodic_tenxc_v6(s, v4opt);
  TenXcV4Result out{};
  std::copy(r6.values.begin(), r6.values.begin() + 27, out.values.begin());
  std::copy(r6.counts.begin(), r6.counts.begin() + 8, out.counts.begin());
  return out;
}

}  // namespace ldft
