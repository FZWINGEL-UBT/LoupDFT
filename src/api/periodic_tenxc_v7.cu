// Layer 5 (api): Native GPU Periodic Plane-Wave TenXC v7.1 driver + C-API export ldft_system_tenxc_v7.
//
// References:
//   - Range-separated hybrid & ITYH SR-r2SCAN exchange: Iikura, Tsuneda, Yanai & Hirao, JCP 115, 3540 (2001);
//     Furness, Kaplan, Ning, Perdew & Sun, JPCL 11, 8208 (2020).
//   - Exact UEG LR-dRPA / Full-PGG / MR-OS-Ring short-range correlation matching:
//     Toulouse, Colonna & Savin, PRA 70, 062505 (2004); Paziani et al., PRB 73, 155111 (2006).
//   - Resummed singles rSE(inf): Ren, Rinke, Scuseria & Scheffler, PRB 88, 035120 (2013);
//     Klimes, Kaltak, Maggio & Kresse, JCP 143, 102816 (2015).
//   - Static screened exchange (SEX) & Bloch-ISDF: Hedin, Phys. Rev. 139, A796 (1965);
//     Hu, Lin & Yang, JCTC 13, 5420 (2017); Dong, Hu & Lin, JCTC 14, 1311 (2018).
//   - LR-EXX quadrupole finite-size correction: Carrier, Rohra & Gorling, PRB 75, 205126 (2007);
//     Sundararaman & Arias, PRB 87, 165122 (2013).
#include "api/periodic_tenxc_v7.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

#include "api/guard.hpp"
#include "api/periodic_gks.hpp"
#include "api/system.hpp"
#include "api/system_exx.hpp"
#include "core/arena.hpp"
#include "core/constants.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "derived/periodic_dyson_v7.hpp"
#include "loupdft.h"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "operators/density.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/periodic_exchange.hpp"
#include "operators/xc_sr.hpp"
#include "solvers/occupations.hpp"

struct ldft_system {
  ldft::System sys;
};

namespace ldft {
namespace {

struct V7Space {
  int nspin, nk, nks, nb, npw;
  bool real;
  i64 sw, sf;

  explicit V7Space(System& s)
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
        if (f > 0.05 && f < 0.95) return 0.0;
        const double e = eps[ks * nb + b];
        if (f > 0.5) homo = std::max(homo, e);
        else lumo = std::min(lumo, e);
      }
    }
    if (std::isfinite(homo) && std::isfinite(lumo)) gap = std::min(gap, lumo - homo);
  }
  return std::isfinite(gap) ? std::max(0.0, gap) : 0.0;
}

bool detect_insulator_occ(const V7Space& b, const std::vector<double>& occ, double g_s,
                          std::array<int, 2>& nocc_spin, double tol = 1.0e-2) {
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

// Exact resummed rSE(inf) (rse_mode == 1, von Neumann trace inequality, exact in both insulators and metals!)
// or semicanonical PT2 (rse_mode == 2).
double compute_rse_singles_v7(Device& dev, const PwBasis& basis, const V7Space& b, const c64* d_f_target,
                              const std::vector<double>& occ, int rse_mode) {
  const double g_s = 2.0 / static_cast<double>(b.nspin);
  const int nk = b.nk, nb = b.nb;
  const auto& kw = basis.kweight();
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
    for (int sp = 0; sp < b.nspin; ++sp) {
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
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
        total += kw[k] * g_s * diff;
      }
    }
    return total;
  }

  // Semicanonical PT2 (rse_mode == 2)
  std::array<int, 2> nocc_spin{0, 0};
  const bool is_ins = detect_insulator_occ(b, occ, g_s, nocc_spin, 1.0e-2);
  if (is_ins) {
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

  std::vector<c64> h_f(static_cast<std::size_t>(b.nks) * b.sf);
  dev.download(h_f.data(), d_f_target, h_f.size() * sizeof(c64));
  double total = 0.0;
  for (int sp = 0; sp < b.nspin; ++sp) {
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      const c64* fk = h_f.data() + static_cast<std::size_t>(ks) * b.sf;
      const double* ok = occ.data() + static_cast<std::size_t>(ks) * nb;
      for (int i = 0; i < nb; ++i) {
        const double fi = std::clamp(ok[i] / g_s, 0.0, 1.0);
        if (fi <= 1.0e-12) continue;
        for (int a = 0; a < nb; ++a) {
          const double fa = std::clamp(ok[a] / g_s, 0.0, 1.0);
          const double df = fi - fa;
          const double de = fk[static_cast<std::size_t>(a) * nb + a].re - fk[static_cast<std::size_t>(i) * nb + i].re;
          if (df > 1.0e-12 && de > 1.0e-4) {
            const c64 v = fk[static_cast<std::size_t>(a) * nb + i];
            total -= kw[k] * g_s * df * (v.re * v.re + v.im * v.im) / de;
          }
        }
      }
    }
  }
  return total;
}

struct V7LocalEnergy {
  double e_one = 0.0, e_hartree = 0.0, e_ewald = 0.0;
  double e_x_sr_semilocal = 0.0, e_c_sr_semilocal = 0.0;
};

struct V7LocalEvalOptions {
  double omega_x = 0.45;       // SR exchange range-separation parameter
  double ax = 0.75;            // SR semilocal exchange weight (1 - a_sr)
  double ac = 1.0;             // SR semilocal correlation weight
  double omega_lo = 0.45;      // LR/SR correlation range-separation parameter
  int mr_mode = 0;             // 0 = pure LR-only (eta = 1 - g_lr), 1 = MR-OS-Ring (eta_mr_os_ring)
  double omega_hi = 2.20;
  double alpha_mr = 1.0;
  double vtau_floor = -0.9;
};

// Local + Hartree + ITYH SR-r2SCAN_x + exact UEG-matched v7 SR-r2SCAN_c mGGA operator.
// Also exports valence (rho_fine, grad_fine, tau_fine) on *s.grid for periodic_dyson_v7.
class TenXcV7LocalOperator {
 public:
  explicit TenXcV7LocalOperator(System& s)
      : s_(s), wf_(s.wfft_w ? *s.wfft_w : (s.gamma_real ? *s.wfft_g : *s.wfft)),
        nspin_(s.params.nspin),
        ham_(*s.dev, wf_, s.scf_nonlocal(), nspin_),
        veff_(s.dev->arena().alloc<double>(static_cast<i64>(nspin_) * wf_.nfft())),
        vtau_(s.dev->arena().alloc<double>(static_cast<i64>(nspin_) * wf_.nfft())) {
    ham_.set_tau_form(s.scf_ham().tau_paired());
  }

  const double* vtau() const { return vtau_; }

  // Build valence (rho_fine, grad_fine, tau_fine) on *s.grid without applying H.
  void build_fine_fields(const c64* psi, int nbands, const double* d_weights,
                         double* d_rho_fine, double* d_grad_fine, double* d_tau_fine) {
    Device& dev = *s_.dev;
    Arena& ar = dev.arena();
    ArenaScope sc(ar);
    RhoGrid& fine = *s_.grid;
    const i64 n = fine.nfft(), ng = fine.ng();

    DensityBuilder density(dev, wf_, nspin_);
    density.set_tau_form(ham_.tau_paired());
    density.build(psi, d_weights, nbands, veff_, vtau_, -1);

    if (s_.grid_w) {
      fine.spectral_transfer(*s_.grid_w, veff_, d_rho_fine, nspin_);
      fine.spectral_transfer(*s_.grid_w, vtau_, d_tau_fine, nspin_);
    } else {
      dev.copy(d_rho_fine, veff_, static_cast<std::size_t>(nspin_) * n * sizeof(double));
      dev.copy(d_tau_fine, vtau_, static_cast<std::size_t>(nspin_) * n * sizeof(double));
    }

    c64* rg = ar.alloc<c64>(ng);
    for (int sp = 0; sp < nspin_; ++sp) {
      fine.r_to_g(d_rho_fine + sp * n, rg);
      fine.grad_g_to_r(rg, d_grad_fine + sp * 3 * n);
    }
  }

  V7LocalEnergy apply(const c64* psi, int nbands, const double* d_weights,
                      const V7LocalEvalOptions& opt, c64* hpsi,
                      double* save_rho_fine = nullptr, double* save_grad_fine = nullptr,
                      double* save_tau_fine = nullptr) {
    System& s = s_;
    LDFT_REQUIRE(nbands == s.nbands, "TenXC v7: band stride mismatch");
    Device& dev = *s.dev;
    Arena& ar = dev.arena();
    ArenaScope scope(ar);
    RhoGrid& fine = *s.grid;
    const int nspin = nspin_;
    const i64 n = fine.nfft(), ng = fine.ng();
    const double dv = s.lat.volume() / static_cast<double>(n);

    DensityBuilder density(dev, wf_, nspin);
    density.set_tau_form(ham_.tau_paired());
    density.build(psi, d_weights, nbands, veff_, vtau_, -1);

    V7LocalEnergy e{};
    double xc_trace = 0.0;
    {
      ArenaScope fields(ar);
      double* rho_val = veff_;
      double* tau_val = vtau_;
      if (s.grid_w) {
        rho_val = ar.alloc<double>(nspin * n);
        tau_val = ar.alloc<double>(nspin * n);
        fine.spectral_transfer(*s.grid_w, veff_, rho_val, nspin);
        fine.spectral_transfer(*s.grid_w, vtau_, tau_val, nspin);
      }

      double* rtot_val = ar.alloc<double>(n);
      parallel_for(dev, n, [=] __device__(i64 i) {
        rtot_val[i] = (nspin == 1) ? rho_val[i] : (rho_val[i] + rho_val[n + i]);
      });
      c64* rg = ar.alloc<c64>(ng);
      c64* vh = ar.alloc<c64>(ng);
      fine.r_to_g(rtot_val, rg);
      e.e_hartree = s.potential->hartree(rg, vh);

      const bool has_core = s.ions->has_core();
      const double* rho_core = has_core ? s.ions->rho_core_r() : nullptr;
      const double* tau_core = has_core ? s.ions->tau_core_r() : nullptr;

      double* grad_val = ar.alloc<double>(nspin * 3 * n);
      if (nspin == 1) {
        fine.grad_g_to_r(rg, grad_val);
      } else {
        for (int sp = 0; sp < 2; ++sp) {
          fine.r_to_g(rho_val + sp * n, rg);
          fine.grad_g_to_r(rg, grad_val + sp * 3 * n);
        }
      }

      if (save_rho_fine) dev.copy(save_rho_fine, rho_val, static_cast<std::size_t>(nspin) * n * sizeof(double));
      if (save_tau_fine) dev.copy(save_tau_fine, tau_val, static_cast<std::size_t>(nspin) * n * sizeof(double));
      if (save_grad_fine) dev.copy(save_grad_fine, grad_val, static_cast<std::size_t>(nspin) * 3 * n * sizeof(double));

      double* grad_core = nullptr;
      if (has_core) {
        grad_core = ar.alloc<double>(3 * n);
        fine.r_to_g(rho_core, rg);
        fine.grad_g_to_r(rg, grad_core);
      }

      double* vr_out = ar.alloc<double>(nspin * n);
      double* vt_out = ar.alloc<double>(nspin * n);
      double* h_out = ar.alloc<double>(nspin * 3 * n);

      const double mu_x = opt.omega_x;
      const double ax = opt.ax;
      const double ac = opt.ac;
      const double om_lo = opt.omega_lo;
      const int mr_m = opt.mr_mode;
      const double om_hi = opt.omega_hi;
      const double al_mr = opt.alpha_mr;
      const double vt_floor = opt.vtau_floor;

      if (nspin == 1) {
        const auto sr = reduce_sum<3>(dev, n, [=] __device__(i64 i, double* acc) {
          const double rv = rho_val[i], tv = tau_val[i];
          const double gvx = grad_val[i], gvy = grad_val[n + i], gvz = grad_val[2 * n + i];
          const double rt = rv + (rho_core ? rho_core[i] : 0.0);
          const double tt = tv + (tau_core ? tau_core[i] : 0.0);
          const double gx = gvx + (grad_core ? grad_core[i] : 0.0);
          const double gy = gvy + (grad_core ? grad_core[n + i] : 0.0);
          const double gz = gvz + (grad_core ? grad_core[2 * n + i] : 0.0);
          const double sigma = gx * gx + gy * gy + gz * gz;

          double ex = 0.0, xr = 0.0, xs = 0.0, xt = 0.0;
          double ec = 0.0, cr = 0.0, cs = 0.0, ct = 0.0;
          gto::xcg_sr_r2scan_x_ityh(rt, sigma, tt, mu_x, ex, xr, xs, xt);
          v7_ueg::sr_r2scan_c_v7_unpol(rt, sigma, tt, om_lo, mr_m, om_hi, al_mr, ec, cr, cs, ct);

          const double vr = ax * xr + ac * cr;
          const double vs2 = 2.0 * (ax * xs + ac * cs);
          double vt = ax * xt + ac * ct;
          if (vt < vt_floor) vt = vt_floor;

          const double hx = vs2 * gx, hy = vs2 * gy, hz = vs2 * gz;
          acc[0] += ex;
          acc[1] += ec;
          acc[2] += rv * vr + (gvx * hx + gvy * hy + gvz * hz) + tv * vt;

          vr_out[i] = vr;
          vt_out[i] = vt;
          h_out[i] = hx;
          h_out[n + i] = hy;
          h_out[2 * n + i] = hz;
        });
        e.e_x_sr_semilocal = sr[0] * dv;
        e.e_c_sr_semilocal = sr[1] * dv;
        xc_trace = sr[2] * dv;
      } else {
        const auto sr = reduce_sum<3>(dev, n, [=] __device__(i64 i, double* acc) {
          const double ra_v = rho_val[i], rb_v = rho_val[n + i];
          const double ta_v = tau_val[i], tb_v = tau_val[n + i];
          const double gax_v = grad_val[i], gay_v = grad_val[n + i], gaz_v = grad_val[2 * n + i];
          const double gbx_v = grad_val[3 * n + i], gby_v = grad_val[4 * n + i], gbz_v = grad_val[5 * n + i];

          const double rc_half = rho_core ? 0.5 * rho_core[i] : 0.0;
          const double tc_half = tau_core ? 0.5 * tau_core[i] : 0.0;
          const double gcx_h = grad_core ? 0.5 * grad_core[i] : 0.0;
          const double gcy_h = grad_core ? 0.5 * grad_core[n + i] : 0.0;
          const double gcz_h = grad_core ? 0.5 * grad_core[2 * n + i] : 0.0;

          const double ra = ra_v + rc_half, rb = rb_v + rc_half;
          const double ta = ta_v + tc_half, tb = tb_v + tc_half;
          const double gax = gax_v + gcx_h, gay = gay_v + gcy_h, gaz = gaz_v + gcz_h;
          const double gbx = gbx_v + gcx_h, gby = gby_v + gcy_h, gbz = gbz_v + gcz_h;

          const double saa = gax * gax + gay * gay + gaz * gaz;
          const double sbb = gbx * gbx + gby * gby + gbz * gbz;
          const double gtx = gax + gbx, gty = gay + gby, gtz = gaz + gbz;
          const double stot = gtx * gtx + gty * gty + gtz * gtz;

          double exa = 0.0, xra = 0.0, xsa = 0.0, xta = 0.0;
          double exb = 0.0, xrb = 0.0, xsb = 0.0, xtb = 0.0;
          gto::xcg_sr_r2scan_x_ityh(2.0 * ra, 4.0 * saa, 2.0 * ta, mu_x, exa, xra, xsa, xta);
          gto::xcg_sr_r2scan_x_ityh(2.0 * rb, 4.0 * sbb, 2.0 * tb, mu_x, exb, xrb, xsb, xtb);
          const double ex = 0.5 * (exa + exb);

          double ec = 0.0, cra = 0.0, crb = 0.0, cs_tot = 0.0, ct_tot = 0.0;
          v7_ueg::sr_r2scan_c_v7_uks(ra, rb, stot, ta + tb, om_lo, mr_m, om_hi, al_mr,
                                     ec, cra, crb, cs_tot, ct_tot);

          const double vra = ax * xra + ac * cra;
          const double vrb = ax * xrb + ac * crb;
          double vta = ax * xta + ac * ct_tot;
          double vtb = ax * xtb + ac * ct_tot;
          if (vta < vt_floor) vta = vt_floor;
          if (vtb < vt_floor) vtb = vt_floor;

          const double c_xa = 4.0 * ax * xsa;
          const double c_xb = 4.0 * ax * xsb;
          const double c_c = 2.0 * ac * cs_tot;
          const double hax = c_xa * gax + c_c * gtx;
          const double hay = c_xa * gay + c_c * gty;
          const double haz = c_xa * gaz + c_c * gtz;
          const double hbx = c_xb * gbx + c_c * gtx;
          const double hby = c_xb * gby + c_c * gty;
          const double hbz = c_xb * gbz + c_c * gtz;

          acc[0] += ex;
          acc[1] += ec;
          acc[2] += ra_v * vra + rb_v * vrb +
                    (gax_v * hax + gay_v * hay + gaz_v * haz) +
                    (gbx_v * hbx + gby_v * hby + gbz_v * hbz) +
                    ta_v * vta + tb_v * vtb;

          vr_out[i] = vra;
          vr_out[n + i] = vrb;
          vt_out[i] = vta;
          vt_out[n + i] = vtb;
          h_out[i] = hax;
          h_out[n + i] = hay;
          h_out[2 * n + i] = haz;
          h_out[3 * n + i] = hbx;
          h_out[4 * n + i] = hby;
          h_out[5 * n + i] = hbz;
        });
        e.e_x_sr_semilocal = sr[0] * dv;
        e.e_c_sr_semilocal = sr[1] * dv;
        xc_trace = sr[2] * dv;
      }

      const c64* vi = s.ions->vloc_g();
      double* tmp_r = ar.alloc<double>(n);
      for (int sp = 0; sp < nspin; ++sp) {
        fine.div_r_to_g(h_out + sp * 3 * n, rg);
        parallel_for(dev, ng, [=] __device__(i64 g) { rg[g] = vi[g] + vh[g] - rg[g]; });
        fine.g_to_r(rg, tmp_r);
        double* vs = vr_out + sp * n;
        parallel_for(dev, n, [=] __device__(i64 i) { vs[i] += tmp_r[i]; });
      }

      if (s.grid_w) {
        s.grid_w->spectral_transfer(fine, vr_out, veff_, nspin);
        s.grid_w->spectral_transfer(fine, vt_out, vtau_, nspin);
      } else {
        dev.copy(veff_, vr_out, static_cast<std::size_t>(nspin) * n * sizeof(double));
        dev.copy(vtau_, vt_out, static_cast<std::size_t>(nspin) * n * sizeof(double));
      }
    }

    ham_.set_potential(veff_, vtau_);
    ham_.apply(psi, hpsi, nbands);

    const i64 npw = wf_.basis().npw_pad();
    const i64 nks = static_cast<i64>(nspin) * wf_.basis().nk();
    const i64 total_w = nks * nbands;
    const auto trace = reduce_sum<1>(dev, total_w * npw, [=] __device__(i64 i, double* acc) {
      const double w = d_weights[i / npw];
      if (w != 0.0) acc[0] += w * conj_mul(psi[i], hpsi[i]).re;
    });
    e.e_one = trace[0] - 2.0 * e.e_hartree - xc_trace;
    e.e_ewald = s.last_scf.e_ewald;
    LDFT_REQUIRE(std::isfinite(e.e_one) && std::isfinite(e.e_x_sr_semilocal) && std::isfinite(e.e_c_sr_semilocal),
                 "TenXC v7: nonfinite local energy");
    return e;
  }

 private:
  System& s_;
  WaveFft& wf_;
  int nspin_;
  Hamiltonian ham_;
  double* veff_;
  double* vtau_;
};

struct V7ExxEval {
  double e_x_lr = 0.0;
  double e_x_sr = 0.0;
};

// Add exact GPU (a_lr * K_LR(omega) + a_sr * K_SR(omega)) * psi into hpsi.
// Returns unscaled e_x_lr and e_x_sr.
V7ExxEval add_exact_exchange_v7(System& s, const V7Space& b, const std::array<int, 3>& mesh,
                                const c64* psi, const std::vector<double>& occ,
                                double omega, double a_lr, double a_sr, c64* hpsi) {
  V7ExxEval out{};
  const bool has_lr = std::abs(a_lr) > 1.0e-14;
  const bool has_sr = std::abs(a_sr) > 1.0e-14;
  if (!has_lr && !has_sr) return out;

  Device& dev = *s.dev;
  Arena& ar = dev.arena();
  ArenaScope ksc(ar);
  WaveFft& wf = exchange_waves(s);
  const double g_s = 2.0 / static_cast<double>(b.nspin);
  const i64 spin_stride = static_cast<i64>(b.nk) * b.sw;
  const i64 total_len = static_cast<i64>(b.nks) * b.sw;
  std::vector<double> f_sp(static_cast<std::size_t>(b.nk) * b.nb);

  if (has_lr) {
    const double sr_ratio = a_sr / a_lr;
    const bool direct = std::abs(a_lr - 1.0) <= 1.0e-14;
    c64* kbuf = direct ? hpsi : ar.alloc_zero<c64>(total_len);
    for (int sp = 0; sp < b.nspin; ++sp) {
      for (int i = 0; i < b.nk * b.nb; ++i)
        f_sp[i] = std::clamp(occ[static_cast<std::size_t>(sp) * b.nk * b.nb + i] / g_s, 0.0, 1.0);
      const auto ex = add_exchange_occ(dev, wf, *s.basis, psi + sp * spin_stride, b.nb, f_sp.data(),
                                       mesh, omega, sr_ratio, g_s, s.params.rho_real_fft != 0,
                                       kbuf + sp * spin_stride, -1, !has_sr);
      out.e_x_lr += ex.e_x_lr;
      out.e_x_sr += ex.e_x_sr;
    }
    if (!direct) {
      parallel_for(dev, total_len, [=] __device__(i64 i) { hpsi[i] += kbuf[i] * a_lr; });
    }
  } else {
    // Pure SR exact exchange: K_sr(omega) = K_full(0) - K_lr(omega)
    c64* kfull = ar.alloc_zero<c64>(total_len);
    c64* klr = ar.alloc_zero<c64>(total_len);
    for (int sp = 0; sp < b.nspin; ++sp) {
      for (int i = 0; i < b.nk * b.nb; ++i)
        f_sp[i] = std::clamp(occ[static_cast<std::size_t>(sp) * b.nk * b.nb + i] / g_s, 0.0, 1.0);
      const auto ex_full = add_exchange_occ(dev, wf, *s.basis, psi + sp * spin_stride, b.nb, f_sp.data(),
                                            mesh, 0.0, 1.0, g_s, s.params.rho_real_fft != 0,
                                            kfull + sp * spin_stride, -1);
      const auto ex_lr = add_exchange_occ(dev, wf, *s.basis, psi + sp * spin_stride, b.nb, f_sp.data(),
                                          mesh, omega, 0.0, g_s, s.params.rho_real_fft != 0,
                                          klr + sp * spin_stride, -1, true);
      out.e_x_lr += ex_lr.e_x_lr;
      out.e_x_sr += (ex_full.e_x_sr - ex_lr.e_x_lr);
    }
    parallel_for(dev, total_len, [=] __device__(i64 i) { hpsi[i] += (kfull[i] - klr[i]) * a_sr; });
  }
  return out;
}

// Device RAII guard matching capi_system.cu
class OnHomeGpuV7 {
 public:
  explicit OnHomeGpuV7(const System& sys) {
    if (sys.params.gpus.empty()) return;
    const int home = sys.home_gpu();
    if (home < 0) return;
    LDFT_CUDA(gpuGetDevice(&prev_));
    if (prev_ == home) return;
    int count = 0;
    LDFT_CUDA(gpuGetDeviceCount(&count));
    LDFT_REQUIRE(home < count, "gpus: invalid GPU ordinal " << home);
    LDFT_CUDA(gpuSetDevice(home));
    set_ = true;
  }
  ~OnHomeGpuV7() {
    if (set_) (void)gpuSetDevice(prev_);
  }
  OnHomeGpuV7(const OnHomeGpuV7&) = delete;
  OnHomeGpuV7& operator=(const OnHomeGpuV7&) = delete;

 private:
  int prev_ = 0;
  bool set_ = false;
};

}  // namespace

TenXcV7Result periodic_tenxc_v7(System& s, const TenXcV7Options& opt) {
  const ScfResult& r0 = s.last_scf;
  LDFT_REQUIRE(s.committed() && r0.converged && !r0.xl_accepted && std::isfinite(r0.energy),
               "TenXC v7: need a converged parent SCF at the current positions");
  LDFT_REQUIRE(!s.comm && !s.kwindows && s.davidson, "TenXC v7: all wavefunctions must be resident on one GPU");
  LDFT_REQUIRE(!s.ultrasoft && !s.paw, "TenXC v7: norm-conserving pseudopotentials required");
  LDFT_REQUIRE(!s.rs_proj, "TenXC v7: reciprocal-space projectors required");
  LDFT_REQUIRE(s.params.nspin == 1 || s.params.nspin == 2, "TenXC v7: nspin must be 1 or 2");
  LDFT_REQUIRE(opt.sex_mode >= 0 && opt.sex_mode <= 2, "TenXC v7: sex_mode must be 0 (frozen), 1 (1shot), or 2 (scf)");
  LDFT_REQUIRE(opt.lr_mode >= 0 && opt.lr_mode <= 3, "TenXC v7: lr_mode must be 0 (drpa), 1 (full_pgg), 2 (pgg_ueg), or 3 (iso_pgg)");
  LDFT_REQUIRE(opt.mr_mode >= 0 && opt.mr_mode <= 1, "TenXC v7: mr_mode must be 0 (none) or 1 (ring)");
  LDFT_REQUIRE(opt.rse_mode == 1 || opt.rse_mode == 2, "TenXC v7: rse_mode must be 1 (resum) or 2 (pt2)");
  LDFT_REQUIRE(opt.omega_x > 0.0 && std::isfinite(opt.omega_x), "TenXC v7: omega_x must be positive");
  LDFT_REQUIRE(opt.omega_lo > 0.0 && std::isfinite(opt.omega_lo), "TenXC v7: omega_lo must be positive");
  LDFT_REQUIRE(opt.ncore >= 0 && opt.ncore < s.nbands, "TenXC v7: invalid ncore");
  LDFT_REQUIRE(opt.nomega >= 4, "TenXC v7: nomega must be >= 4");
  if (opt.mr_mode == 1) {
    LDFT_REQUIRE(opt.omega_hi > opt.omega_lo + 1.0e-6 && opt.alpha_mr >= 0.0,
                 "TenXC v7: MR-OS-Ring requires omega_hi > omega_lo and alpha_mr >= 0");
  }

  const auto mesh = uniform_kmesh_shape(s);
  const V7Space b(s);
  const double g_s = 2.0 / static_cast<double>(b.nspin);
  const Smearing smearing = s.params.scf.smearing;
  const double smearing_width = s.params.scf.width;
  const double fixed_moment = s.params.scf.fixed_moment;

  std::vector<double> occ = r0.occupations;
  std::vector<double> eps = r0.eigenvalues;
  std::vector<double> dos_weight(occ.size(), 0.0);
  double smearing_term = r0.smearing_term;
  LDFT_REQUIRE(occ.size() == static_cast<std::size_t>(b.nks) * b.nb && eps.size() == occ.size(),
               "TenXC v7: parent SCF eigenvalues/occupations mismatch");

  if (smearing != Smearing::None) {
    const auto oc = compute_occupations(eps, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                        smearing, smearing_width, fixed_moment);
    occ = oc.occ;
    dos_weight = exact_fermi_dos(oc, eps, b.nspin, b.nk, b.nb, smearing, smearing_width);
    smearing_term = oc.smearing_term;
  }

  const double gap_r2scan = compute_gap(b.nspin, b.nk, b.nb, eps, occ, g_s);

  // Ensure full complex sphere + fine grid are live BEFORE creating ArenaScope!
  Device& dev = *s.dev;
  if (s.gamma_real) s.ensure_full();
  Arena& ar = dev.arena();
  ArenaScope top_scope(ar);

  const i64 len = static_cast<i64>(b.nks) * b.sw;
  const i64 fsize = static_cast<i64>(b.nks) * b.sf;
  const std::size_t wbytes = static_cast<std::size_t>(len) * sizeof(c64);
  const i64 nfft_fine = s.grid->nfft();
  const i64 nfft_wave = exchange_waves(s).nfft();

  c64* psi = ar.alloc<c64>(len);
  c64* d_u = ar.alloc<c64>(fsize);
  double* d_weights = ar.alloc<double>(static_cast<i64>(b.nks) * b.nb);
  double* d_rho_fine = ar.alloc<double>(static_cast<i64>(b.nspin) * nfft_fine);
  double* d_grad_fine = ar.alloc<double>(static_cast<i64>(b.nspin) * 3 * nfft_fine);
  double* d_tau_fine = ar.alloc<double>(static_cast<i64>(b.nspin) * nfft_fine);
  double* d_vtau_sex = ar.alloc<double>(static_cast<i64>(b.nspin) * nfft_wave);

  const c64* parent = s.davidson->psi();
  dev.copy(psi, parent, wbytes);
  parallel_for(dev, fsize, [=] __device__(i64 i) {
    d_u[i] = c64{static_cast<double>((i % b.sf) % (b.nb + 1) == 0), 0.0};
  });
  build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);

  // Determine whether Bloch-ISDF is needed (for SEX W_0, Full-PGG, MR-OS-Ring, or explicit use_isdf_pi==1)
  const bool need_isdf = (opt.sex_mode > 0) || (opt.lr_mode == 1) || (opt.mr_mode == 1) || (opt.use_isdf_pi == 1);
  PeriodicIsdfV7 isdf_obj{};

  double gap_sex_1shot = gap_r2scan;
  double w_lr_00_ratio = 0.0;
  std::array<double, 3> eps_inf_rpa_sex{1.0, 1.0, 1.0};
  std::array<double, 3> eps_inf_px_sex{1.0, 1.0, 1.0};
  std::array<double, 3> omega_p2_sex{0.0, 0.0, 0.0};
  double k_tf2_sex = 0.0;
  int sex_iters_done = 0;

  V7LocalEnergy loc_tgt{};
  V7ExxEval exx_tgt{};
  double e_c_rse = 0.0;

  {
    // scf_scope owns hpsi, TenXcV7LocalOperator, and SEX/Pulay scratch — popped BEFORE dynamic periodic_dyson_v7!
    ArenaScope scf_scope(ar);
    c64* hpsi = ar.alloc<c64>(len);
    TenXcV7LocalOperator local(s);

    // Compute parent valence fields on fine grid (needed for ISDF CVT weights and SEX W_0)
    local.build_fine_fields(parent, b.nb, d_weights, d_rho_fine, d_grad_fine, d_tau_fine);

    if (need_isdf) {
      // Compute pcut_cache covering LR G-spheres (plus 1st BZ q-shift) and MR-OS-Ring when active!
      const Mat3 B = s.basis->lattice().b();
      double q_bz_max = 0.0;
      for (int d = 0; d < 3; ++d) {
        const Vec3 brow{{B.m[d][0], B.m[d][1], B.m[d][2]}};
        q_bz_max += 0.5 * norm(brow);
      }
      double pcut_cache = opt.pcut_sigma * std::max(opt.omega_x, opt.omega_lo) + q_bz_max + 0.25;
      if (opt.mr_mode == 1 && opt.omega_hi > opt.omega_lo + 1.0e-6) {
        // exp(-7.5^2 / 4) = 7.8e-7 -> < 1e-7 Ha MR-OS-Ring accuracy while keeping zeta_g_act compact on slabs
        pcut_cache = std::max(pcut_cache, 7.5 * opt.omega_hi + q_bz_max + 0.25);
      }
      ArenaScope isdf_sc(ar);
      const c64* psi_full_0 = s.gamma_real ? s.expand_gamma(parent, b.nb) : parent;
      isdf_obj = build_periodic_isdf_v7(s, psi_full_0, occ.data(), d_rho_fine, mesh, opt.n_mu, pcut_cache);
    }

    // -------------------------------------------------------------------------
    // Step 1: SEX-1shot (sex_mode == 1, default) or iterated SEX-SCF (sex_mode == 2)
    // -------------------------------------------------------------------------
    if (opt.sex_mode > 0) {
      int n_sex_max = opt.max_sex_iter;
      if (opt.sex_mode == 1 && n_sex_max < 1) n_sex_max = 1;
      if (opt.sex_mode == 2 && n_sex_max < 2) n_sex_max = 5;

      std::vector<c64> W_sex_q;
      auto build_static_w = [&](bool first_iter) {
        PeriodicDysonV7Options wopt{};
        wopt.lr_mode = 2;  // Iso-PGG + UEG static dielectric screening
        wopt.mr_mode = 0;
        wopt.omega_lo = opt.omega_x;
        wopt.c_s = opt.c_s;
        wopt.ncore = opt.ncore;
        wopt.nomega = 1;
        wopt.pcut_sigma = opt.pcut_sigma;
        wopt.use_isdf_pi = (opt.use_isdf_pi == 0) ? 0 : 1;
        wopt.include_head_wings = opt.include_head_wings;
        wopt.include_exx_velocity = false;
        wopt.vtau_on_wave_grid = !first_iter;
        wopt.static_only = true;
        wopt.build_w_isdf = true;
        wopt.compute_qmetric = false;
        const double* vt_ptr = first_iter ? s.scf_driver->vtau() : d_vtau_sex;
        const auto sr = periodic_dyson_v7(s, &isdf_obj, psi, first_iter ? nullptr : d_u,
                                          eps.data(), occ.data(),
                                          smearing != Smearing::None ? dos_weight.data() : nullptr,
                                          d_rho_fine, d_grad_fine, d_tau_fine, vt_ptr, mesh, wopt);
        W_sex_q = sr.W_isdf_q;
        w_lr_00_ratio = sr.w_lr_00_ratio;
        eps_inf_rpa_sex = sr.eps_inf_rpa;
        eps_inf_px_sex = sr.eps_inf_px;
        omega_p2_sex = sr.omega_p_sq;
        k_tf2_sex = sr.k_tf2;
      };

      ArenaScope sex_sc(ar);
      c64* y = ar.alloc<c64>(fsize);
      c64* fq_cur = ar.alloc<c64>(fsize);
      c64* f_eig = ar.alloc<c64>(fsize);
      c64* kw_q = ar.alloc<c64>(fsize);
      double* d_eps = ar.alloc<double>(static_cast<i64>(b.nks) * b.nb);
      GksPulay pulay(ar, fsize);
      std::vector<c64> h_f;

      V7LocalEvalOptions sex_lopt{};
      sex_lopt.omega_x = opt.omega_x;
      sex_lopt.ax = 1.0 - opt.a_sr;
      sex_lopt.ac = 1.0;
      sex_lopt.omega_lo = opt.omega_lo;
      sex_lopt.mr_mode = opt.mr_mode;
      sex_lopt.omega_hi = opt.omega_hi;
      sex_lopt.alpha_mr = opt.alpha_mr;
      sex_lopt.vtau_floor = opt.vtau_floor;

      double prev_e = 0.0;
      for (int it = 0; it < n_sex_max; ++it) {
        if (it == 0 || (opt.sex_mode == 2 && (it == 2 || (it == n_sex_max - 1 && n_sex_max > 3)))) {
          if (it > 0) pulay.reset();
          build_static_w(it == 0);
        }

        // 1. Local mGGA (H_core + V_H + (1-a_sr)*V_x^SR(omega_x) + V_c^SR) + exact GPU a_sr * K_SR(omega_x)
        const auto eloc = local.apply(psi, b.nb, d_weights, sex_lopt, hpsi, d_rho_fine, d_grad_fine, d_tau_fine);
        const auto eexx = add_exact_exchange_v7(s, b, mesh, psi, occ, opt.omega_x, 0.0, opt.a_sr, hpsi);
        dev.copy(d_vtau_sex, local.vtau(), static_cast<std::size_t>(b.nspin) * nfft_wave * sizeof(double));

        // 2. Project local+SR-EXX into parent band basis: y = parent^H * hpsi, then F_loc_Q = y * U^H
        b.project(dev, parent, hpsi, y);
        if (it == 0) {
          dev.copy(fq_cur, y, static_cast<std::size_t>(fsize) * sizeof(c64));
        } else {
          gemm_batched(dev, 'N', 'C', b.nb, b.nb, b.nb, c64{1.0, 0.0},
                       y, b.nb, b.sf, d_u, b.nb, b.sf, c64{0.0, 0.0}, fq_cur, b.nb, b.sf, b.nks);
        }

        // 3. Add Bloch-ISDF static screened exchange K[W_0] in parent band basis
        const double e_x_w = apply_isdf_exchange_v7(s, isdf_obj, W_sex_q, (it == 0) ? nullptr : d_u,
                                                    occ.data(), kw_q);
        if (b.real) {
          parallel_for(dev, fsize, [=] __device__(i64 i) { kw_q[i].im = 0.0; });
        }
        parallel_for(dev, fsize, [=] __device__(i64 i) { fq_cur[i] += kw_q[i]; });
        symmetrize_hermitian(dev, b.nks, b.nb, fq_cur);

        const double e_sex_it = eloc.e_one + eloc.e_hartree + eloc.e_ewald +
                                opt.a_sr * eexx.e_x_sr + (1.0 - opt.a_sr) * eloc.e_x_sr_semilocal +
                                eloc.e_c_sr_semilocal + e_x_w + smearing_term;
        ++sex_iters_done;

        // Fast exact SEX-1shot exit: diagonalize F_Q directly, rotate psi = parent * U_1shot, done!
        if (n_sex_max == 1) {
          dev.copy(d_u, fq_cur, static_cast<std::size_t>(fsize) * sizeof(c64));
          heev_batched(dev, d_u, b.nb, d_eps, b.nks, b.real);
          dev.download(eps.data(), d_eps, eps.size() * sizeof(double));
          if (smearing != Smearing::None) {
            const auto oc = compute_occupations(eps, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                                smearing, smearing_width, fixed_moment);
            occ = oc.occ;
            dos_weight = exact_fermi_dos(oc, eps, b.nspin, b.nk, b.nb, smearing, smearing_width);
            smearing_term = oc.smearing_term;
            build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);
          }
          gap_sex_1shot = compute_gap(b.nspin, b.nk, b.nb, eps, occ, g_s);
          b.rotate(dev, parent, d_u, psi);
          break;
        }

        // Multi-iteration SEX-SCF: check convergence in current orbital basis F_cur = U^H F_Q U
        gemm_batched(dev, 'N', 'N', b.nb, b.nb, b.nb, c64{1.0, 0.0},
                     fq_cur, b.nb, b.sf, d_u, b.nb, b.sf, c64{0.0, 0.0}, y, b.nb, b.sf, b.nks);
        gemm_batched(dev, 'C', 'N', b.nb, b.nb, b.nb, c64{1.0, 0.0},
                     d_u, b.nb, b.sf, y, b.nb, b.sf, c64{0.0, 0.0}, f_eig, b.nb, b.sf, b.nks);
        symmetrize_hermitian(dev, b.nks, b.nb, f_eig);
        const double res_it = fock_commutator_norm(dev, b.nks, b.nb, f_eig, occ, g_s, h_f);
        const double de_it = (it == 0) ? 0.0 : (e_sex_it - prev_e);

        if (it == 0) {
          // Record exact 1-shot gap from the first diagonalization
          ArenaScope g1sc(ar);
          c64* f1 = ar.alloc<c64>(fsize);
          dev.copy(f1, fq_cur, static_cast<std::size_t>(fsize) * sizeof(c64));
          heev_batched(dev, f1, b.nb, d_eps, b.nks, b.real);
          std::vector<double> eps1(eps.size());
          dev.download(eps1.data(), d_eps, eps1.size() * sizeof(double));
          std::vector<double> occ1 = occ;
          if (smearing != Smearing::None) {
            occ1 = compute_occupations(eps1, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                       smearing, smearing_width, fixed_moment).occ;
          }
          gap_sex_1shot = compute_gap(b.nspin, b.nk, b.nb, eps1, occ1, g_s);
        }

        const bool converged = (it > 0) && (std::abs(de_it) <= opt.etol) && (res_it <= opt.gtol);
        if (converged || it == n_sex_max - 1) {
          // Canonicalize with exact unmixed fq_cur
          dev.copy(d_u, fq_cur, static_cast<std::size_t>(fsize) * sizeof(c64));
          heev_batched(dev, d_u, b.nb, d_eps, b.nks, b.real);
          dev.download(eps.data(), d_eps, eps.size() * sizeof(double));
          if (smearing != Smearing::None) {
            const auto oc = compute_occupations(eps, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                                smearing, smearing_width, fixed_moment);
            occ = oc.occ;
            dos_weight = exact_fermi_dos(oc, eps, b.nspin, b.nk, b.nb, smearing, smearing_width);
            smearing_term = oc.smearing_term;
            build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);
          }
          b.rotate(dev, parent, d_u, psi);
          break;
        }
        prev_e = e_sex_it;

        // Pulay DIIS on F_Q with exact weighted commutator [F_Q, P_Q]
        c64* fq_hist = pulay.value();
        c64* err_hist = pulay.error();
        dev.copy(fq_hist, fq_cur, static_cast<std::size_t>(fsize) * sizeof(c64));
        ArenaScope psc(ar);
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
        gemm_batched(dev, 'N', 'C', b.nb, b.nb, b.nb, c64{1.0, 0.0},
                     yf, b.nb, b.sf, d_u, b.nb, b.sf, c64{0.0, 0.0}, err_hist, b.nb, b.sf, b.nks);
        parallel_for(dev, fsize, [=] __device__(i64 i) {
          const i64 j = (i / b.sf) * b.sf + (i % b.nb) * b.nb + (i % b.sf) / b.nb;
          if (i <= j) {
            const c64 a = err_hist[i] - conj(err_hist[j]);
            err_hist[i] = a;
            err_hist[j] = -conj(a);
          }
        });
        pulay.mix(dev, d_u);
        symmetrize_hermitian(dev, b.nks, b.nb, d_u);
        heev_batched(dev, d_u, b.nb, d_eps, b.nks, b.real);
        dev.download(eps.data(), d_eps, eps.size() * sizeof(double));
        if (smearing != Smearing::None) {
          const auto oc = compute_occupations(eps, s.basis->kweight(), b.nspin, b.nb, s.nelec,
                                              smearing, smearing_width, fixed_moment);
          occ = oc.occ;
          dos_weight = exact_fermi_dos(oc, eps, b.nspin, b.nk, b.nb, smearing, smearing_width);
          smearing_term = oc.smearing_term;
          build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);
        }
        b.rotate(dev, parent, d_u, psi);
      }
    }

    // -------------------------------------------------------------------------
    // Step 2: Exact Target Base Energy at omega_lo + Exact Resummed rSE(inf)
    // -------------------------------------------------------------------------
    V7LocalEvalOptions tgt_lopt{};
    tgt_lopt.omega_x = opt.omega_lo;
    tgt_lopt.ax = 1.0 - opt.a_sr;
    tgt_lopt.ac = 1.0;
    tgt_lopt.omega_lo = opt.omega_lo;
    tgt_lopt.mr_mode = opt.mr_mode;
    tgt_lopt.omega_hi = opt.omega_hi;
    tgt_lopt.alpha_mr = opt.alpha_mr;
    tgt_lopt.vtau_floor = opt.vtau_floor;

    loc_tgt = local.apply(psi, b.nb, d_weights, tgt_lopt, hpsi, d_rho_fine, d_grad_fine, d_tau_fine);
    exx_tgt = add_exact_exchange_v7(s, b, mesh, psi, occ, opt.omega_lo, 1.0, opt.a_sr, hpsi);

    ArenaScope rse_sc(ar);
    c64* f_tgt = ar.alloc<c64>(fsize);
    b.project(dev, psi, hpsi, f_tgt);
    symmetrize_hermitian(dev, b.nks, b.nb, f_tgt);
    e_c_rse = compute_rse_singles_v7(dev, *s.basis, b, f_tgt, occ, opt.rse_mode);
  }  // end scf_scope: hpsi, local, Pulay, and f_tgt freed BEFORE dynamic periodic_dyson_v7!

  // ---------------------------------------------------------------------------
  // Step 3: Dynamic LR-ph-Dyson (Full-PGG / PGG+UEG / Iso-PGG / dRPA) + MR-OS-Ring
  // ---------------------------------------------------------------------------
  PeriodicDysonV7Options dopt{};
  dopt.lr_mode = opt.lr_mode;
  dopt.mr_mode = opt.mr_mode;
  dopt.omega_lo = opt.omega_lo;
  dopt.omega_hi = opt.omega_hi;
  dopt.alpha_mr = opt.alpha_mr;
  dopt.c_s = opt.c_s;
  dopt.ncore = opt.ncore;
  dopt.nomega = opt.nomega;
  dopt.pcut_sigma = opt.pcut_sigma;
  dopt.use_isdf_pi = opt.use_isdf_pi;
  dopt.include_head_wings = opt.include_head_wings;
  dopt.include_exx_velocity = (opt.sex_mode > 0) && opt.include_exx_velocity;
  dopt.exx_velocity_scale = (opt.sex_mode > 0) ? w_lr_00_ratio : 0.0;
  dopt.vtau_on_wave_grid = (opt.sex_mode > 0);
  dopt.static_only = false;
  dopt.build_w_isdf = false;
  dopt.compute_qmetric = opt.include_head_wings;

  const double* dyn_vtau = (opt.sex_mode > 0) ? d_vtau_sex : s.scf_driver->vtau();
  const auto dyn = periodic_dyson_v7(s, isdf_obj.built ? &isdf_obj : nullptr,
                                     psi, (opt.sex_mode > 0) ? d_u : nullptr,
                                     eps.data(), occ.data(),
                                     smearing != Smearing::None ? dos_weight.data() : nullptr,
                                     d_rho_fine, d_grad_fine, d_tau_fine, dyn_vtau, mesh, dopt);

  // Exact analytical O(1/V_super) LR-EXX q -> 0 quadrupole finite-size correction
  double e_x_lr_quad = 0.0;
  if (opt.include_head_wings && opt.omega_lo > 0.0) {
    const auto chi_q = exchange_quadrupole_zero_mode(s.lat, mesh, opt.omega_lo);
    for (int a = 0; a < 3; ++a)
      for (int c = 0; c < 3; ++c) e_x_lr_quad += 0.5 * dyn.qmetric[a][c] * chi_q[a][c];
  }

  const double quad_applied = opt.include_exx_quadrupole ? e_x_lr_quad : 0.0;
  const double e_x_lr_tot = exx_tgt.e_x_lr + quad_applied;
  const double e_base = loc_tgt.e_one + loc_tgt.e_hartree + loc_tgt.e_ewald +
                        e_x_lr_tot + opt.a_sr * exx_tgt.e_x_sr +
                        (1.0 - opt.a_sr) * loc_tgt.e_x_sr_semilocal +
                        loc_tgt.e_c_sr_semilocal + smearing_term;
  const double e_tot = e_base + e_c_rse + dyn.e_c_dyson_total + dyn.e_c_mr_ring;
  const double gap = compute_gap(b.nspin, b.nk, b.nb, eps, occ, g_s);

  double mag_sex = 0.0;
  if (b.nspin == 2) {
    const auto& kw = s.basis->kweight();
    for (int k = 0; k < b.nk; ++k) {
      double m_k = 0.0;
      for (int j = 0; j < b.nb; ++j) m_k += occ[k * b.nb + j] - occ[(b.nk + k) * b.nb + j];
      mag_sex += kw[k] * m_k;
    }
  }

  const auto& eps_rpa_out = (opt.include_head_wings && !dyn.is_metal) ? dyn.eps_inf_rpa : eps_inf_rpa_sex;
  const auto& eps_px_out = (opt.include_head_wings && !dyn.is_metal) ? dyn.eps_inf_px : eps_inf_px_sex;
  const auto& wp2_out = dyn.is_metal ? dyn.omega_p_sq : omega_p2_sex;
  const double k_tf2_out = (dyn.k_tf2 > 0.0) ? dyn.k_tf2 : k_tf2_sex;
  const int flags_used = (dyn.is_metal ? 1 : 0) | (dyn.used_isdf_pi ? 2 : 0);

  TenXcV7Result out{
      {loc_tgt.e_one, loc_tgt.e_hartree, loc_tgt.e_ewald,
       e_x_lr_tot, exx_tgt.e_x_sr, loc_tgt.e_x_sr_semilocal, loc_tgt.e_c_sr_semilocal,
       smearing_term, e_base, e_c_rse,
       dyn.e_c_drpa_body, dyn.e_c_drpa_hw, dyn.e_c_drpa_total,
       dyn.e_c_dyson_body, dyn.e_c_dyson_hw, dyn.e_c_dyson_total,
       dyn.e_c_mr_ring, e_tot,
       gap_r2scan, gap_sex_1shot, gap,
       eps_rpa_out[0], eps_rpa_out[1], eps_rpa_out[2],
       eps_px_out[0], eps_px_out[1], eps_px_out[2],
       wp2_out[0], wp2_out[1], wp2_out[2],
       w_lr_00_ratio, e_x_lr_quad, k_tf2_out, mag_sex},
      {sex_iters_done, b.nk, b.nb, b.nspin, opt.ncore,
       dyn.nq, dyn.ng_lr_max, dyn.nomega, isdf_obj.nmu, flags_used},
  };
  for (double v : out.values) LDFT_REQUIRE(std::isfinite(v), "TenXC v7: nonfinite output");
  return out;
}

}  // namespace ldft

extern "C" int ldft_system_tenxc_v7(ldft_system* s, int sex_mode, int lr_mode, int mr_mode, int rse_mode,
                                    int ncore, int max_sex_iter, double etol, double gtol,
                                    double omega_x, double omega_lo, double omega_hi,
                                    double a_sr, double alpha_mr, double c_s, double vtau_floor,
                                    int nomega, double pcut_sigma, int n_mu, int use_isdf_pi, int flags,
                                    double* values, int* counts) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(s != nullptr, "TenXC v7: null system");
    LDFT_REQUIRE(values && counts, "TenXC v7: missing output buffers");
    ldft::OnHomeGpuV7 on(s->sys);
    ldft::TenXcV7Options opt{};
    opt.sex_mode = sex_mode;
    opt.lr_mode = lr_mode;
    opt.mr_mode = mr_mode;
    opt.rse_mode = rse_mode;
    opt.ncore = ncore;
    opt.max_sex_iter = max_sex_iter;
    opt.etol = etol;
    opt.gtol = gtol;
    opt.omega_x = omega_x;
    opt.omega_lo = omega_lo;
    opt.omega_hi = omega_hi;
    opt.a_sr = a_sr;
    opt.alpha_mr = alpha_mr;
    opt.c_s = c_s;
    opt.vtau_floor = vtau_floor;
    opt.nomega = nomega;
    opt.pcut_sigma = pcut_sigma;
    opt.n_mu = n_mu;
    opt.use_isdf_pi = use_isdf_pi;
    opt.include_head_wings = (flags & 1) != 0;
    opt.include_exx_velocity = (flags & 2) != 0;
    opt.include_exx_quadrupole = (flags & 4) != 0;
    const auto r = ldft::periodic_tenxc_v7(s->sys, opt);
    std::copy(r.values.begin(), r.values.end(), values);
    std::copy(r.counts.begin(), r.counts.end(), counts);
  });
}

// Pointwise UEG & SR-r2SCAN_c v7 verification hook (for exact parity & FD derivative tests).
extern "C" int ldft_test_v7_ueg(int n, const double* ra, const double* rb, const double* sig_tot,
                                const double* tau_tot, double omega_lo, int mr_mode, double omega_hi,
                                double alpha_mr, double* out_g_lr, double* out_f_ueg, double* out_ec_mr,
                                double* out_ec, double* out_va, double* out_vb, double* out_vs, double* out_vt) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(n > 0 && ra && rb && sig_tot && tau_tot, "ldft_test_v7_ueg: null input");
    for (int i = 0; i < n; ++i) {
      const double rho_a = ra[i], rho_b = rb[i];
      const double rtot = rho_a + rho_b;
      double rs = 100.0, zeta = 0.0;
      if (rtot > 1.0e-18) {
        rs = 0.62035049089940001667 / std::cbrt(rtot);
        zeta = std::clamp((rho_a - rho_b) / rtot, -1.0, 1.0);
      }
      double glr = 0.0, dglr_r = 0.0, dglr_z = 0.0;
      ldft::v7_ueg::g_lr_exact_spin(rs, zeta, omega_lo, glr, dglr_r, dglr_z);
      if (out_g_lr) out_g_lr[i] = glr;
      if (out_f_ueg) out_f_ueg[i] = ldft::v7_ueg::f_xc_lr_ueg(rs, zeta, omega_lo);
      double ecmr = 0.0, dmr_r = 0.0, dmr_z = 0.0;
      ldft::v7_ueg::ec_mr_os_ring(rs, zeta, alpha_mr, omega_lo, omega_hi, ecmr, dmr_r, dmr_z);
      if (out_ec_mr) out_ec_mr[i] = ecmr;
      double ec = 0.0, va = 0.0, vb = 0.0, vs = 0.0, vt = 0.0;
      ldft::v7_ueg::sr_r2scan_c_v7_uks(rho_a, rho_b, sig_tot[i], tau_tot[i], omega_lo, mr_mode,
                                       omega_hi, alpha_mr, ec, va, vb, vs, vt);
      if (out_ec) out_ec[i] = ec;
      if (out_va) out_va[i] = va;
      if (out_vb) out_vb[i] = vb;
      if (out_vs) out_vs[i] = vs;
      if (out_vt) out_vt[i] = vt;
    }
  });
}
