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
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <unordered_map>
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
#include "operators/ewald.hpp"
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

// Exact resummed rSE(inf) (rse_mode == 1, von Neumann trace inequality, exact in both insulators and metals!)
// or semicanonical PT2 (rse_mode == 2). Supports arbitrary k-point weights (full BZ or IBZ).
double compute_rse_singles_v7(Device& dev, const std::vector<double>& kw, int nspin, int nk, int nb, bool real,
                              const c64* d_f_target, const std::vector<double>& occ, int rse_mode) {
  const double g_s = 2.0 / static_cast<double>(nspin);
  const i64 sf = static_cast<i64>(nb) * nb;
  const int nks = nspin * nk;
  if (rse_mode == 1) {
    Arena& ar = dev.arena();
    ArenaScope scope(ar);
    const i64 fsize = static_cast<i64>(nks) * sf;
    c64* f_eig = ar.alloc<c64>(fsize);
    double* d_ft_eps = ar.alloc<double>(static_cast<i64>(nks) * nb);
    dev.copy(f_eig, d_f_target, static_cast<std::size_t>(fsize) * sizeof(c64));
    std::vector<c64> h_f(static_cast<std::size_t>(fsize));
    dev.download(h_f.data(), d_f_target, h_f.size() * sizeof(c64));
    heev_batched(dev, f_eig, nb, d_ft_eps, nks, real);
    std::vector<double> h_ft_eps(static_cast<std::size_t>(nks) * nb);
    dev.download(h_ft_eps.data(), d_ft_eps, h_ft_eps.size() * sizeof(double));

    double total = 0.0;
    std::vector<double> f_sorted(nb);
    for (int sp = 0; sp < nspin; ++sp) {
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        const c64* fk = h_f.data() + static_cast<std::size_t>(ks) * sf;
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
  bool is_ins = true;
  for (int sp = 0; sp < nspin; ++sp) {
    int fixed_no = -1;
    for (int k = 0; k < nk; ++k) {
      int cnt = 0;
      for (int j = 0; j < nb; ++j) {
        const double f = occ[static_cast<std::size_t>(sp * nk + k) * nb + j] / g_s;
        if (std::abs(f - 1.0) <= 1.0e-2 && j == cnt) ++cnt;
        else if (std::abs(f) > 1.0e-2) is_ins = false;
      }
      if (fixed_no < 0) fixed_no = cnt;
      else if (cnt != fixed_no) is_ins = false;
    }
    nocc_spin[sp] = std::max(0, fixed_no);
  }
  if (is_ins) {
    Arena& ar = dev.arena();
    ArenaScope scope(ar);
    double* d_kw = ar.alloc<double>(nk);
    dev.upload(d_kw, kw.data(), kw.size() * sizeof(double));
    double total = 0.0;
    for (int sp = 0; sp < nspin; ++sp) {
      const int no = nocc_spin[sp], nv = nb - no;
      if (no <= 0 || nv <= 0) continue;
      const i64 mm_max = std::max(static_cast<i64>(no) * no, static_cast<i64>(nv) * nv);
      c64* block = ar.alloc<c64>(static_cast<i64>(nk) * mm_max);
      c64* rot = ar.alloc_zero<c64>(static_cast<i64>(nk) * sf);
      double* eps = ar.alloc<double>(static_cast<i64>(nk) * nb);
      const c64* f_sp = d_f_target + static_cast<i64>(sp) * nk * sf;
      for (const int start : {0, no}) {
        const int m = (start == 0) ? no : nv;
        const i64 mm = static_cast<i64>(m) * m;
        parallel_for(dev, static_cast<i64>(nk) * mm, [=] __device__(i64 i) {
          block[i] = f_sp[(i / mm) * sf + (start + (i % mm) / m) * nb + start + (i % m)];
        });
        heev_batched(dev, block, m, eps + static_cast<i64>(start) * nk, nk, real);
        parallel_for(dev, static_cast<i64>(nk) * mm, [=] __device__(i64 i) {
          rot[(i / mm) * sf + (start + (i % mm) / m) * nb + start + (i % m)] = block[i];
        });
      }
      const i64 ov = static_cast<i64>(no) * nv;
      c64* tmp = ar.alloc<c64>(static_cast<i64>(nk) * ov);
      c64* ia = ar.alloc<c64>(static_cast<i64>(nk) * ov);
      gemm_batched(dev, 'C', 'N', no, nv, no, c64{1, 0}, rot, nb, sf,
                   f_sp + static_cast<i64>(no) * nb, nb, sf, c64{0, 0}, tmp, no, ov, nk);
      gemm_batched(dev, 'N', 'N', no, nv, nv, c64{1, 0}, tmp, no, ov,
                   rot + static_cast<i64>(no) * (nb + 1), nb, sf, c64{0, 0}, ia, no, ov, nk);
      const auto ssum = reduce_sum<1>(dev, static_cast<i64>(nk) * ov, [=] __device__(i64 i, double* acc) {
        const i64 k = i / ov;
        const double denom = eps[k * no + (i % no)] - eps[static_cast<i64>(nk) * no + k * nv + (i % ov) / no];
        if (denom < -1.0e-8) acc[0] += d_kw[k] * norm2(ia[i]) / denom;
      });
      total += g_s * ssum[0];
    }
    return total;
  }

  std::vector<c64> h_f(static_cast<std::size_t>(nks) * sf);
  dev.download(h_f.data(), d_f_target, h_f.size() * sizeof(c64));
  double total = 0.0;
  for (int sp = 0; sp < nspin; ++sp) {
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      const c64* fk = h_f.data() + static_cast<std::size_t>(ks) * sf;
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

    if (s_.symmetrizer && !s_.symmetrizer->trivial()) {
      c64* fg = ar.alloc<c64>(static_cast<i64>(nspin_) * ng);
      for (int sp = 0; sp < nspin_; ++sp) fine.r_to_g(d_rho_fine + sp * n, fg + sp * ng);
      s_.symmetrizer->apply(fg, nspin_);
      for (int sp = 0; sp < nspin_; ++sp) {
        fine.g_to_r(fg + sp * ng, d_rho_fine + sp * n);
        fine.grad_g_to_r(fg + sp * ng, d_grad_fine + sp * 3 * n);
      }
      for (int sp = 0; sp < nspin_; ++sp) fine.r_to_g(d_tau_fine + sp * n, fg + sp * ng);
      s_.symmetrizer->apply(fg, nspin_);
      for (int sp = 0; sp < nspin_; ++sp) fine.g_to_r(fg + sp * ng, d_tau_fine + sp * n);
    } else {
      c64* rg = ar.alloc<c64>(ng);
      for (int sp = 0; sp < nspin_; ++sp) {
        fine.r_to_g(d_rho_fine + sp * n, rg);
        fine.grad_g_to_r(rg, d_grad_fine + sp * 3 * n);
      }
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
      if (s.symmetrizer && !s.symmetrizer->trivial()) {
        ArenaScope sym_sc(ar);
        c64* fg = ar.alloc<c64>(static_cast<i64>(nspin) * ng);
        for (int sp = 0; sp < nspin; ++sp) fine.r_to_g(rho_val + sp * n, fg + sp * ng);
        s.symmetrizer->apply(fg, nspin);
        for (int sp = 0; sp < nspin; ++sp) fine.g_to_r(fg + sp * ng, rho_val + sp * n);
        for (int sp = 0; sp < nspin; ++sp) fine.r_to_g(tau_val + sp * n, fg + sp * ng);
        s.symmetrizer->apply(fg, nspin);
        for (int sp = 0; sp < nspin; ++sp) fine.g_to_r(fg + sp * ng, tau_val + sp * n);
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
      // Optional strictly-local iso-orbital alpha-blend for SR-r2SCAN exchange (default c_alpha=1.0 = full r2SCAN;
      // c_alpha=0.0 / LOUPDFT_V7_ALPHA_ONE=1 sets alpha=1 to isolate meta-GGA alpha sensitivity in itinerant
      // 3d magnets per Mejia-Rodriguez & Trickey, Phys. Rev. B 100, 041113 (2019)). Preserves exact UEG,
      // exact size consistency (zero global cell-averaged terms), and exact 1-e self-correlation zero.
      double alpha_blend = 1.0;
      if (const char* env_ao = std::getenv("LOUPDFT_V7_ALPHA_ONE")) {
        if (std::atoi(env_ao) != 0) alpha_blend = 0.0;
      }
      if (const char* env_ab = std::getenv("LOUPDFT_V7_ALPHA_BLEND")) {
        alpha_blend = std::clamp(std::atof(env_ab), 0.0, 1.0);
      }
      const bool blend_alpha_x = (alpha_blend < 1.0 - 1.0e-12);
      const double c_alp = alpha_blend;
      const double omc_alp = 1.0 - alpha_blend;
      constexpr double kCtfUnpol = 2.8712340001881911;  // (3/10) * (3*pi^2)^(2/3)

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
          if (blend_alpha_x && rt > 1.0e-18) {
            const double r23 = cbrt(rt * rt);
            const double t_a1 = sigma / (8.0 * rt) + kCtfUnpol * rt * r23;
            const double teff = omc_alp * t_a1 + c_alp * tt;
            gto::xcg_sr_r2scan_x_ityh(rt, sigma, teff, mu_x, ex, xr, xs, xt);
            xr += omc_alp * xt * (-sigma / (8.0 * rt * rt) + (5.0 / 3.0) * kCtfUnpol * r23);
            xs += omc_alp * xt / (8.0 * rt);
            xt *= c_alp;
          } else {
            gto::xcg_sr_r2scan_x_ityh(rt, sigma, tt, mu_x, ex, xr, xs, xt);
          }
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
          if (blend_alpha_x) {
            const double ra2 = 2.0 * ra, saa4 = 4.0 * saa, ta2 = 2.0 * ta;
            if (ra2 > 1.0e-18) {
              const double r23 = cbrt(ra2 * ra2);
              const double t_a1 = saa4 / (8.0 * ra2) + kCtfUnpol * ra2 * r23;
              const double teff = omc_alp * t_a1 + c_alp * ta2;
              gto::xcg_sr_r2scan_x_ityh(ra2, saa4, teff, mu_x, exa, xra, xsa, xta);
              xra += omc_alp * xta * (-saa4 / (8.0 * ra2 * ra2) + (5.0 / 3.0) * kCtfUnpol * r23);
              xsa += omc_alp * xta / (8.0 * ra2);
              xta *= c_alp;
            }
            const double rb2 = 2.0 * rb, sbb4 = 4.0 * sbb, tb2 = 2.0 * tb;
            if (rb2 > 1.0e-18) {
              const double r23 = cbrt(rb2 * rb2);
              const double t_a1 = sbb4 / (8.0 * rb2) + kCtfUnpol * rb2 * r23;
              const double teff = omc_alp * t_a1 + c_alp * tb2;
              gto::xcg_sr_r2scan_x_ityh(rb2, sbb4, teff, mu_x, exb, xrb, xsb, xtb);
              xrb += omc_alp * xtb * (-sbb4 / (8.0 * rb2 * rb2) + (5.0 / 3.0) * kCtfUnpol * r23);
              xsb += omc_alp * xtb / (8.0 * rb2);
              xtb *= c_alp;
            }
          } else {
            gto::xcg_sr_r2scan_x_ityh(2.0 * ra, 4.0 * saa, 2.0 * ta, mu_x, exa, xra, xsa, xta);
            gto::xcg_sr_r2scan_x_ityh(2.0 * rb, 4.0 * sbb, 2.0 * tb, mu_x, exb, xrb, xsb, xtb);
          }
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
// Exact range-separated Coulomb kernel v(G+q) = {v_LR, v_SR} matching periodic_exchange.cu:make_kernel.
void make_exx_kernel_v7(Device& dev, const PwBasis& basis, const ExchangeBounds& left,
                        const ExchangeBounds& right, int ka, int kb, double omega, c64* kernel) {
  const auto& dims = basis.fft_dims();
  const int nx = dims[0], ny = dims[1], nz = dims[2];
  const Mat3 b = basis.lattice().b();
  Vec3 q;
  ExchangeBounds bounds;
  for (int a = 0; a < 3; ++a) {
    q[a] = basis.kfrac()[kb][a] - basis.kfrac()[ka][a];
    bounds.lo[a] = right.lo[a] - left.hi[a];
    bounds.hi[a] = right.hi[a] - left.lo[a];
    LDFT_REQUIRE(bounds.hi[a] - bounds.lo[a] < dims[a], "TenXC v7 EXX: FFT grid aliases orbital differences");
  }
  const i64 nfft = static_cast<i64>(nx) * ny * nz;
  parallel_for(dev, nfft, [=] __device__(i64 r) {
    const int d[3] = {nx, ny, nz};
    i64 idx = r;
    Vec3 gq;
    kernel[r] = {0.0, 0.0};  // G+q=0 handled analytically via Broqvist-Alkauskas-Pasquarello chi
    if (ka == kb && r == 0) return;
    for (int a = 2; a >= 0; --a) {
      const int m = bounds.lo[a] + (static_cast<int>(idx % d[a]) - bounds.lo[a] + d[a]) % d[a];
      if (m > bounds.hi[a]) return;
      gq[a] = static_cast<double>(m) + q[a];
      idx /= d[a];
    }
    const Vec3 p = vecmat(gq, b);
    const double p2 = dot(p, p);
    const double bare = kFourPi / p2;
    if (omega == 0.0) {
      kernel[r] = {0.0, bare};
    } else {
      const double arg = -0.25 * p2 / (omega * omega);
      kernel[r] = {bare * exp(arg), -bare * expm1(arg)};
    }
  });
}

void project_exx_action_v7(Device& dev, WaveFft& wf, int k, int first, int count, int nbands,
                           const c64* field, double scale, c64* hpsi) {
  const i64 n = wf.nfft(), npw = wf.basis().npw_pad();
  const i32* index = wf.basis().d_fft_index() + k * npw;
  c64* box = wf.buffer();
  for (int j = 0; j < count; j += wf.batch()) {
    const int chunk = std::min(count - j, wf.batch());
    dev.copy(box, field + static_cast<i64>(j) * n, static_cast<std::size_t>(chunk) * n * sizeof(c64));
    wf.fft().forward(box, chunk);
    c64* dst = hpsi + (static_cast<i64>(k) * nbands + first + j) * npw;
    parallel_for(dev, static_cast<i64>(chunk) * npw, [=] __device__(i64 t) {
      const int g = index[t % npw];
      if (g < 0) return;
      dst[t] -= scale * box[(t / npw) * n + g];
    });
  }
}

// Single-pass, multi-kb batched, bounded-VRAM weighted range-separated EXX for complex k-meshes.
// Computes exact unscaled (e_x_lr, e_x_sr) AND adds signed -(a_lr * K_LR + a_sr * K_SR) psi to hpsi
// in ONE pass (eliminating the 2-pass K_full - K_lr subtraction for pure SR a_lr=0, a_sr>0, packing
// pairs across bands & kb up to wf.batch() for full GPU occupancy, and caching only occupied tiles
// instead of all nk * nbands * 2 orbitals/actions).
// Ref: Broqvist, Alkauskas & Pasquarello, PRB 80, 085114 (2009) for Born-von Karman zero modes.
V7ExxEval add_exchange_weighted_complex_v7(Device& dev, WaveFft& wf, const PwBasis& full,
                                           const c64* psi, int nb, const double* occ_k,
                                           const std::array<int, 3>& mesh, double omega,
                                           double a_lr, double a_sr, double spin_weight, c64* hpsi) {
  V7ExxEval out{};
  const int nk = full.nk();
  int nocc_max = 0;
  for (int k = 0; k < nk; ++k)
    for (int b = 0; b < nb; ++b)
      if (occ_k[k * nb + b] > 1.0e-12) nocc_max = std::max(nocc_max, b + 1);
  if (nocc_max == 0) return out;

  // Exact Broqvist-Alkauskas-Pasquarello Born-von Karman zero modes (PRB 80, 085114 (2009))
  Mat3 a_super = full.lattice().a();
  for (int d = 0; d < 3; ++d)
    for (double& x : a_super.m[d]) x *= mesh[d];
  const Lattice super(a_super);
  const double chi = -2.0 * Ewald::compute(super, {{{0.0, 0.0, 0.0}}}, {1.0}).energy;
  const double chi_lr = (omega == 0.0) ? 0.0 : exchange_zero_mode_lr(full.lattice(), mesh, omega);
  const double chi_sr = chi - chi_lr;

  Arena& ar = dev.arena();
  ArenaScope scope(ar);
  const i64 n = wf.nfft();
  const int d0 = wf.fft().n1(), ny = wf.fft().n2(), nz = wf.fft().n3();
  const i64 nyz = static_cast<i64>(ny) * nz;
  const double scale = 1.0 / (full.lattice().volume() * static_cast<double>(n) * static_cast<double>(n));
  const int bmax = std::max(1, wf.batch());
  c64* box = wf.buffer();

  const bool lr_only = (omega > 0.0) && (std::abs(a_sr) <= 1.0e-14);
  double max_dqa = 0.0;
  for (int ka = 0; ka < nk; ++ka)
    for (int kb = 0; kb < nk; ++kb)
      max_dqa = std::max(max_dqa, std::abs(full.kfrac()[kb][0] - full.kfrac()[ka][0]));
  const Vec3 a0{{full.lattice().a().m[0][0], full.lattice().a().m[0][1], full.lattice().a().m[0][2]}};
  const int mx_global = lr_only ? static_cast<int>(std::ceil((12.0 * omega) * norm(a0) / kTwoPi + max_dqa)) : d0;
  const bool use_slab_lr = lr_only && (2 * mx_global + 1 < d0);
  const int nslabs = 2 * mx_global + 1;

  std::vector<ExchangeBounds> bounds(nk);
  for (int k = 0; k < nk; ++k) bounds[k] = exchange_support(full.sphere(k));

  // Bounded kernel cache for up to max_k_blk simultaneous kb values (<= 16 MiB)
  const int k_blk_mem = std::max(1, static_cast<int>((16ULL << 20) / std::max<std::size_t>(1, static_cast<std::size_t>(n) * sizeof(c64))));
  const int max_k_blk = std::min(16, std::min(nk, k_blk_mem));
  c64* d_ker = ar.alloc<c64>(static_cast<i64>(max_k_blk) * n);
  double* d_partial = ar.alloc<double>(2 * bmax);
  double* d_esum = ar.alloc_zero<double>(2);

  // Bounded pair descriptor buffers (<= bmax entries each, tiny ~32 KiB)
  i32* d_p_kbloc = ar.alloc<i32>(bmax);
  i32* d_p_i = ar.alloc<i32>(bmax);
  i32* d_p_j = ar.alloc<i32>(bmax);
  double* d_p_wen = ar.alloc<double>(bmax);
  double* d_p_wfwd = ar.alloc<double>(bmax);
  double* d_p_wrev = ar.alloc<double>(bmax);
  // CSR scatter lists for atomic-free, deterministic accumulation
  const int max_dst = std::max(nb, max_k_blk * nocc_max);
  i32* d_csr_off = ar.alloc<i32>(max_dst + 1);
  i32* d_csr_idx = ar.alloc<i32>(bmax);

  std::vector<i32> h_p_kbloc, h_p_i, h_p_j;
  std::vector<double> h_p_wen, h_p_wfwd, h_p_wrev;
  h_p_kbloc.reserve(bmax);
  h_p_i.reserve(bmax);
  h_p_j.reserve(bmax);
  h_p_wen.reserve(bmax);
  h_p_wfwd.reserve(bmax);
  h_p_wrev.reserve(bmax);
  std::vector<i32> h_csr_off, h_csr_idx;

  // Bounded occupied orbital/action tile sizing (replaces full nk*nb*2 cache that spiked 2.5-5.5 GiB!)
  const std::size_t avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
  const std::size_t occ_k_bytes = static_cast<std::size_t>(nocc_max) * n * sizeof(c64);
  const std::size_t all_occ_bytes = static_cast<std::size_t>(nk) * occ_k_bytes * (hpsi ? 2 : 1);
  const bool all_occ_in_mem = (all_occ_bytes <= (384ULL << 20)) && (all_occ_bytes < avail / 3);
  const int k_tile = all_occ_in_mem
      ? nk
      : std::max(1, std::min(nk, static_cast<int>((128ULL << 20) / std::max<std::size_t>(1, occ_k_bytes * (hpsi ? 2 : 1)))));

  c64* orb_A = ar.alloc<c64>(static_cast<i64>(k_tile) * nocc_max * n);
  c64* k_A = hpsi ? ar.alloc<c64>(static_cast<i64>(k_tile) * nocc_max * n) : nullptr;
  c64* orb_B = (!all_occ_in_mem && nk > k_tile) ? ar.alloc<c64>(static_cast<i64>(k_tile) * nocc_max * n) : nullptr;
  c64* k_B = (hpsi && !all_occ_in_mem && nk > k_tile) ? ar.alloc<c64>(static_cast<i64>(k_tile) * nocc_max * n) : nullptr;

  auto run_batch = [&](int B, const c64* u_ka, const c64* u_B_base, int n_dst_a, c64* dst_a,
                       int n_dst_b, c64* dst_b, bool need_energy, bool need_fwd) {
    if (B <= 0) return;
    dev.upload(d_p_kbloc, h_p_kbloc.data(), static_cast<std::size_t>(B) * sizeof(i32));
    dev.upload(d_p_i, h_p_i.data(), static_cast<std::size_t>(B) * sizeof(i32));
    dev.upload(d_p_j, h_p_j.data(), static_cast<std::size_t>(B) * sizeof(i32));
    if (need_energy) dev.upload(d_p_wen, h_p_wen.data(), static_cast<std::size_t>(B) * sizeof(double));
    if (hpsi && need_fwd) dev.upload(d_p_wfwd, h_p_wfwd.data(), static_cast<std::size_t>(B) * sizeof(double));
    if (hpsi) dev.upload(d_p_wrev, h_p_wrev.data(), static_cast<std::size_t>(B) * sizeof(double));

    const i64 B64 = B;
    const i64 nocc64 = nocc_max;
    if (use_slab_lr) {
      parallel_for(dev, B64 * n, [=] __device__(i64 t) {
        const i64 p = t / n;
        const i64 r = t - p * n;
        const i64 x = r / nyz;
        const i64 yz = r - x * nyz;
        const i64 ii = d_p_i[p];
        const i64 kb_slot = static_cast<i64>(d_p_kbloc[p]) * nocc64 + d_p_j[p];
        box[(x * B64 + p) * nyz + yz] = conj_mul(u_ka[ii * n + r], u_B_base[kb_slot * n + r]);
      });
      wf.fft().slab<double>(box, B, mx_global, false);
      if (need_energy) {
        reduce_rows_tiled_k<2>(dev, B, static_cast<i64>(nslabs) * nyz,
                               [=] __device__(i64 p, i64 idx, double* acc) {
          const i64 s = idx / nyz;
          const i64 yz = idx - s * nyz;
          const i64 x = (s <= mx_global) ? s : (d0 - nslabs + s);
          const i64 g = x * nyz + yz;
          const c64 v = d_ker[static_cast<i64>(d_p_kbloc[p]) * n + g];
          acc[0] += norm2(box[(x * B64 + p) * nyz + yz]) * v.re;
          acc[1] += 0.0;
        }, d_partial);
        parallel_for(dev, 1, [=] __device__(i64) {
          double lr_a = 0.0;
          for (int p = 0; p < B; ++p) lr_a += d_p_wen[p] * d_partial[2 * p];
          d_esum[0] += lr_a;
        });
      }
      if (hpsi) {
        const i64 pnyz = B64 * nyz;
        parallel_for(dev, static_cast<i64>(nslabs) * pnyz, [=] __device__(i64 t) {
          const i64 s = t / pnyz;
          const i64 rem = t - s * pnyz;
          const i64 p = rem / nyz;
          const i64 yz = rem - p * nyz;
          const i64 x = (s <= mx_global) ? s : (d0 - nslabs + s);
          const i64 g = x * nyz + yz;
          const c64 v = d_ker[static_cast<i64>(d_p_kbloc[p]) * n + g];
          const i64 idx = x * pnyz + rem;
          box[idx] = box[idx] * (a_lr * v.re);
        });
        dev.zero(box + static_cast<i64>(mx_global + 1) * pnyz,
                 static_cast<std::size_t>(d0 - nslabs) * pnyz * sizeof(c64));
        wf.fft().slab<double>(box, B, mx_global, true);
      }
    } else {
      parallel_for(dev, B64 * n, [=] __device__(i64 t) {
        const i64 p = t / n;
        const i64 r = t - p * n;
        const i64 ii = d_p_i[p];
        const i64 kb_slot = static_cast<i64>(d_p_kbloc[p]) * nocc64 + d_p_j[p];
        box[t] = conj_mul(u_ka[ii * n + r], u_B_base[kb_slot * n + r]);
      });
      wf.fft().forward(box, B);
      if (need_energy) {
        reduce_rows_tiled_k<2>(dev, B, n, [=] __device__(i64 p, i64 g, double* acc) {
          const double pw = norm2(box[p * n + g]);
          const c64 v = d_ker[static_cast<i64>(d_p_kbloc[p]) * n + g];
          acc[0] += pw * v.re;
          acc[1] += pw * v.im;
        }, d_partial);
        parallel_for(dev, 1, [=] __device__(i64) {
          double lr_a = 0.0, sr_a = 0.0;
          for (int p = 0; p < B; ++p) {
            const double w = d_p_wen[p];
            lr_a += w * d_partial[2 * p];
            sr_a += w * d_partial[2 * p + 1];
          }
          d_esum[0] += lr_a;
          d_esum[1] += sr_a;
        });
      }
      if (hpsi) {
        parallel_for(dev, B64 * n, [=] __device__(i64 t) {
          const i64 p = t / n;
          const i64 g = t - p * n;
          const c64 v = d_ker[static_cast<i64>(d_p_kbloc[p]) * n + g];
          box[t] = box[t] * (a_lr * v.re + a_sr * v.im);
        });
        wf.fft().inverse(box, B);
      }
    }

    if (!hpsi) return;

    // 1. Atomic-free CSR reverse accumulation into dst_a[0..n_dst_a-1]
    if (dst_a != nullptr && n_dst_a > 0) {
      h_csr_off.assign(static_cast<std::size_t>(n_dst_a) + 1, 0);
      for (int p = 0; p < B; ++p)
        if (h_p_wrev[p] != 0.0) ++h_csr_off[h_p_i[p] + 1];
      for (int d = 0; d < n_dst_a; ++d) h_csr_off[d + 1] += h_csr_off[d];
      const int nnz = h_csr_off[n_dst_a];
      if (nnz > 0) {
        h_csr_idx.resize(nnz);
        std::vector<i32> cur(h_csr_off.begin(), h_csr_off.begin() + n_dst_a);
        for (int p = 0; p < B; ++p)
          if (h_p_wrev[p] != 0.0) h_csr_idx[cur[h_p_i[p]]++] = p;
        dev.upload(d_csr_off, h_csr_off.data(), h_csr_off.size() * sizeof(i32));
        dev.upload(d_csr_idx, h_csr_idx.data(), h_csr_idx.size() * sizeof(i32));
        const bool slab_mode = use_slab_lr;
        parallel_for(dev, static_cast<i64>(n_dst_a) * n, [=] __device__(i64 t) {
          const i64 i = t / n;
          const i64 r = t - i * n;
          const int p0 = d_csr_off[i], p1 = d_csr_off[i + 1];
          if (p0 == p1) return;
          const i64 x = slab_mode ? (r / nyz) : 0;
          const i64 yz = slab_mode ? (r - x * nyz) : 0;
          c64 sum{0.0, 0.0};
          for (int q = p0; q < p1; ++q) {
            const int p = d_csr_idx[q];
            const c64 w = slab_mode ? box[(x * B64 + p) * nyz + yz] : box[static_cast<i64>(p) * n + r];
            const i64 kb_slot = static_cast<i64>(d_p_kbloc[p]) * nocc64 + d_p_j[p];
            sum += conj_mul(w, u_B_base[kb_slot * n + r]) * d_p_wrev[p];
          }
          dst_a[t] += sum;
        });
      }
    }

    // 2. Atomic-free CSR forward accumulation into dst_b[0..n_dst_b-1] (occ-occ only)
    if (need_fwd && dst_b != nullptr && n_dst_b > 0) {
      h_csr_off.assign(static_cast<std::size_t>(n_dst_b) + 1, 0);
      for (int p = 0; p < B; ++p)
        if (h_p_wfwd[p] != 0.0) ++h_csr_off[h_p_kbloc[p] * nocc_max + h_p_j[p] + 1];
      for (int d = 0; d < n_dst_b; ++d) h_csr_off[d + 1] += h_csr_off[d];
      const int nnz = h_csr_off[n_dst_b];
      if (nnz > 0) {
        h_csr_idx.resize(nnz);
        std::vector<i32> cur(h_csr_off.begin(), h_csr_off.begin() + n_dst_b);
        for (int p = 0; p < B; ++p)
          if (h_p_wfwd[p] != 0.0) h_csr_idx[cur[h_p_kbloc[p] * nocc_max + h_p_j[p]]++] = p;
        dev.upload(d_csr_off, h_csr_off.data(), h_csr_off.size() * sizeof(i32));
        dev.upload(d_csr_idx, h_csr_idx.data(), h_csr_idx.size() * sizeof(i32));
        const bool slab_mode = use_slab_lr;
        parallel_for(dev, static_cast<i64>(n_dst_b) * n, [=] __device__(i64 t) {
          const i64 slot = t / n;
          const i64 r = t - slot * n;
          const int p0 = d_csr_off[slot], p1 = d_csr_off[slot + 1];
          if (p0 == p1) return;
          const i64 x = slab_mode ? (r / nyz) : 0;
          const i64 yz = slab_mode ? (r - x * nyz) : 0;
          c64 sum{0.0, 0.0};
          for (int q = p0; q < p1; ++q) {
            const int p = d_csr_idx[q];
            const c64 w = slab_mode ? box[(x * B64 + p) * nyz + yz] : box[static_cast<i64>(p) * n + r];
            sum += (u_ka[static_cast<i64>(d_p_i[p]) * n + r] * d_p_wfwd[p]) * w;
          }
          dst_b[t] += sum;
        });
      }
    }
  };

  // ---------------------------------------------------------------------------
  // Phase A: Occupied-Occupied exchange (ka <= kb, energy + action on 0..nocc_max-1)
  // ---------------------------------------------------------------------------
  const int occ_k_blk = std::max(1, std::min(max_k_blk, bmax / std::max(1, nocc_max * nocc_max)));
  for (int ka_t = 0; ka_t < nk; ka_t += k_tile) {
    const int na_k = std::min(k_tile, nk - ka_t);
    for (int ak = 0; ak < na_k; ++ak) {
      exchange_orbitals<c64>(dev, wf, psi, nb, ka_t + ak, 0, nocc_max,
                             orb_A + static_cast<i64>(ak) * nocc_max * n);
    }
    if (hpsi) dev.zero(k_A, static_cast<std::size_t>(na_k) * nocc_max * n * sizeof(c64));

    for (int kb_t = ka_t; kb_t < nk; kb_t += k_tile) {
      const int nb_k = std::min(k_tile, nk - kb_t);
      const bool diag_tile = (kb_t == ka_t);
      c64* uB_tile = diag_tile ? orb_A : orb_B;
      c64* kB_tile = hpsi ? (diag_tile ? k_A : k_B) : nullptr;
      if (!diag_tile) {
        for (int bk = 0; bk < nb_k; ++bk) {
          exchange_orbitals<c64>(dev, wf, psi, nb, kb_t + bk, 0, nocc_max,
                                 uB_tile + static_cast<i64>(bk) * nocc_max * n);
        }
        if (hpsi) dev.zero(kB_tile, static_cast<std::size_t>(nb_k) * nocc_max * n * sizeof(c64));
      }

      for (int ak = 0; ak < na_k; ++ak) {
        const int ka = ka_t + ak;
        const double wa = full.kweight()[ka];
        const c64* u_ka = orb_A + static_cast<i64>(ak) * nocc_max * n;
        c64* dst_a = hpsi ? (k_A + static_cast<i64>(ak) * nocc_max * n) : nullptr;
        const int bk_start = diag_tile ? ak : 0;

        for (int bk0 = bk_start; bk0 < nb_k; bk0 += occ_k_blk) {
          const int cnt_kb = std::min(occ_k_blk, nb_k - bk0);
          for (int c = 0; c < cnt_kb; ++c) {
            make_exx_kernel_v7(dev, wf.basis(), bounds[ka], bounds[kb_t + bk0 + c],
                               ka, kb_t + bk0 + c, omega, d_ker + static_cast<i64>(c) * n);
          }
          const c64* u_B_blk = uB_tile + static_cast<i64>(bk0) * nocc_max * n;
          c64* dst_b_blk = hpsi ? (kB_tile + static_cast<i64>(bk0) * nocc_max * n) : nullptr;

          h_p_kbloc.clear();
          h_p_i.clear();
          h_p_j.clear();
          h_p_wen.clear();
          h_p_wfwd.clear();
          h_p_wrev.clear();

          auto flush_a = [&] {
            if (h_p_kbloc.empty()) return;
            run_batch(static_cast<int>(h_p_kbloc.size()), u_ka, u_B_blk,
                      nocc_max, dst_a, cnt_kb * nocc_max, dst_b_blk, true, true);
            h_p_kbloc.clear();
            h_p_i.clear();
            h_p_j.clear();
            h_p_wen.clear();
            h_p_wfwd.clear();
            h_p_wrev.clear();
          };

          for (int c = 0; c < cnt_kb; ++c) {
            const int kb = kb_t + bk0 + c;
            const double wb = full.kweight()[kb];
            const bool diag_k = (ka == kb);
            for (int i = 0; i < nocc_max; ++i) {
              const double fi = occ_k[ka * nb + i];
              const int j0 = diag_k ? i : 0;
              for (int j = j0; j < nocc_max; ++j) {
                const double fj = occ_k[kb * nb + j];
                if (fi <= 1.0e-12 && fj <= 1.0e-12) continue;
                const bool self = diag_k && (i == j);
                const double w_en = (fi > 1.0e-12 && fj > 1.0e-12)
                    ? ((self ? 1.0 : 2.0) * (wa * wb) * (fi * fj)) : 0.0;
                const double w_fwd = (fi > 1.0e-12) ? (wa * fi) : 0.0;
                const double w_rev = (!self && fj > 1.0e-12) ? (wb * fj) : 0.0;
                h_p_kbloc.push_back(c);
                h_p_i.push_back(i);
                h_p_j.push_back(j);
                h_p_wen.push_back(w_en);
                h_p_wfwd.push_back(w_fwd);
                h_p_wrev.push_back(w_rev);
                if (static_cast<int>(h_p_kbloc.size()) == bmax) flush_a();
              }
            }
          }
          flush_a();
        }
      }

      if (hpsi && !diag_tile) {
        for (int bk = 0; bk < nb_k; ++bk) {
          project_exx_action_v7(dev, wf, kb_t + bk, 0, nocc_max, nb,
                                kB_tile + static_cast<i64>(bk) * nocc_max * n, scale, hpsi);
        }
      }
    }

    if (hpsi) {
      for (int ak = 0; ak < na_k; ++ak) {
        project_exx_action_v7(dev, wf, ka_t + ak, 0, nocc_max, nb,
                              k_A + static_cast<i64>(ak) * nocc_max * n, scale, hpsi);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Phase B: Virtual-Occupied exchange action (bands nocc_max..nb-1, zero energy)
  // ---------------------------------------------------------------------------
  const int nvirt = nb - nocc_max;
  if (hpsi && nvirt > 0) {
    ArenaScope vsc(ar);
    c64* orb_v = ar.alloc<c64>(static_cast<i64>(nvirt) * n);
    c64* k_v = ar.alloc<c64>(static_cast<i64>(nvirt) * n);
    const int virt_k_blk = std::max(1, std::min(max_k_blk, bmax / std::max(1, nvirt * nocc_max)));

    for (int kb_t = 0; kb_t < nk; kb_t += k_tile) {
      const int nb_k = std::min(k_tile, nk - kb_t);
      // When all_occ_in_mem is true, orb_A ALREADY holds all nk occupied orbitals from Phase A!
      c64* uB_tile = all_occ_in_mem ? orb_A : orb_B;
      if (!all_occ_in_mem) {
        if (!uB_tile) uB_tile = orb_A;
        for (int bk = 0; bk < nb_k; ++bk) {
          exchange_orbitals<c64>(dev, wf, psi, nb, kb_t + bk, 0, nocc_max,
                                 uB_tile + static_cast<i64>(bk) * nocc_max * n);
        }
      }

      for (int ka = 0; ka < nk; ++ka) {
        exchange_orbitals<c64>(dev, wf, psi, nb, ka, nocc_max, nvirt, orb_v);
        dev.zero(k_v, static_cast<std::size_t>(nvirt) * n * sizeof(c64));

        for (int bk0 = 0; bk0 < nb_k; bk0 += virt_k_blk) {
          const int cnt_kb = std::min(virt_k_blk, nb_k - bk0);
          for (int c = 0; c < cnt_kb; ++c) {
            make_exx_kernel_v7(dev, wf.basis(), bounds[ka], bounds[kb_t + bk0 + c],
                               ka, kb_t + bk0 + c, omega, d_ker + static_cast<i64>(c) * n);
          }
          const c64* u_B_blk = uB_tile + static_cast<i64>(bk0) * nocc_max * n;

          h_p_kbloc.clear();
          h_p_i.clear();
          h_p_j.clear();
          h_p_wrev.clear();

          auto flush_b = [&] {
            if (h_p_kbloc.empty()) return;
            run_batch(static_cast<int>(h_p_kbloc.size()), orb_v, u_B_blk,
                      nvirt, k_v, 0, nullptr, false, false);
            h_p_kbloc.clear();
            h_p_i.clear();
            h_p_j.clear();
            h_p_wrev.clear();
          };

          for (int iv = 0; iv < nvirt; ++iv) {
            for (int c = 0; c < cnt_kb; ++c) {
              const int kb = kb_t + bk0 + c;
              const double wb = full.kweight()[kb];
              for (int j = 0; j < nocc_max; ++j) {
                const double fj = occ_k[kb * nb + j];
                if (fj <= 1.0e-12) continue;
                h_p_kbloc.push_back(c);
                h_p_i.push_back(iv);
                h_p_j.push_back(j);
                h_p_wrev.push_back(wb * fj);
                if (static_cast<int>(h_p_kbloc.size()) == bmax) flush_b();
              }
            }
          }
          flush_b();
        }
        project_exx_action_v7(dev, wf, ka, nocc_max, nvirt, nb, k_v, scale, hpsi);
      }
    }
  }

  // Zero-mode action on hpsi: -(a_lr * chi_lr + a_sr * chi_sr) * f_{k, b} * psi_{k, b}
  if (hpsi) {
    ArenaScope zsc(ar);
    const i64 npw = wf.basis().npw_pad();
    const double chi_eff = a_lr * chi_lr + a_sr * chi_sr;
    double* d_occ = ar.alloc<double>(static_cast<i64>(nk) * nb);
    dev.upload(d_occ, occ_k, static_cast<std::size_t>(nk) * nb * sizeof(double));
    parallel_for(dev, static_cast<i64>(nk) * nb * npw, [=] __device__(i64 t) {
      const i64 kb = t / npw;
      const double f = d_occ[kb];
      if (f != 0.0) hpsi[t] -= (chi_eff * f) * psi[t];
    });
  }

  double h_esum[2] = {0.0, 0.0};
  dev.download(h_esum, d_esum, 2 * sizeof(double));
  double zero_sum = 0.0;
  for (int k = 0; k < nk; ++k) {
    const double wk = full.kweight()[k];
    for (int i = 0; i < nb; ++i) {
      const double f = occ_k[k * nb + i];
      zero_sum += wk * f * f;
    }
  }
  const double half_gs = 0.5 * spin_weight;
  out.e_x_lr = -half_gs * (scale * h_esum[0] + zero_sum * chi_lr);
  out.e_x_sr = -half_gs * (scale * h_esum[1] + zero_sum * chi_sr);
  LDFT_REQUIRE(std::isfinite(out.e_x_lr) && std::isfinite(out.e_x_sr), "TenXC v7 EXX: nonfinite exchange energy");
  return out;
}

// Forward-only, matrix-element range-separated EXX for complex k-meshes:
// Computes exact unscaled (e_x_lr, e_x_sr) AND adds signed K_k[q, p] = <psi_{k,q} | -(a_lr K_LR + a_sr K_SR) | psi_{k,p}>
// directly into FP64 d_k_mat[nk][nb x nb] using Parseval's theorem on forward pair-density FFTs ONLY!
// Template R = float (pure SIMT IEEE-754 c32 FFT + CGEMM accumulated into FP64 K_mat, zero tensor-core bias,
// gated < 1 uHa/atom) or R = double (full FP64 < 1e-12 Ha exact).
// Eliminates ALL inverse 3D FFTs, ALL k_A/k_B/k_v buffers, ALL CSR scatter, ALL project_exx_action FFTs,
// and ALL per-batch H2D/D2H syncs; compacts active G-vectors to the exact 2*G_wf sphere (or 12*omega LR sphere).
// Ref: Broqvist, Alkauskas & Pasquarello, PRB 80, 085114 (2009) for Born-von Karman zero modes.
template <class R>
V7ExxEval compute_exx_matrix_complex_v7_t(Device& dev, WaveFft& wf, const PwBasis& full,
                                          const c64* psi, int nb, const double* occ_k,
                                          const std::array<int, 3>& mesh, double omega,
                                          double a_lr, double a_sr, double spin_weight, c64* d_k_mat,
                                          const std::vector<int>* ka_subset = nullptr,
                                          const std::vector<double>* ka_weights = nullptr) {
  using C = Cplx<R>;
  V7ExxEval out{};
  const int nk = full.nk();
  const int n_ka = ka_subset ? static_cast<int>(ka_subset->size()) : nk;
  const i64 sb = static_cast<i64>(nb) * nb;
  dev.zero(d_k_mat, static_cast<std::size_t>(n_ka) * sb * sizeof(c64));

  int nocc_max = 0;
  for (int k = 0; k < nk; ++k)
    for (int b = 0; b < nb; ++b)
      if (occ_k[k * nb + b] > 1.0e-12) nocc_max = std::max(nocc_max, b + 1);
  if (nocc_max == 0) return out;

  // Exact Broqvist-Alkauskas-Pasquarello Born-von Karman zero modes (PRB 80, 085114 (2009))
  Mat3 a_super = full.lattice().a();
  for (int d = 0; d < 3; ++d)
    for (double& x : a_super.m[d]) x *= mesh[d];
  const Lattice super(a_super);
  const double chi = -2.0 * Ewald::compute(super, {{{0.0, 0.0, 0.0}}}, {1.0}).energy;
  const double chi_lr = (omega == 0.0) ? 0.0 : exchange_zero_mode_lr(full.lattice(), mesh, omega);
  const double chi_sr = chi - chi_lr;

  Arena& ar = dev.arena();
  ArenaScope scope(ar);
  const i64 n = wf.nfft();
  const int d0 = wf.fft().n1(), ny = wf.fft().n2(), nz = wf.fft().n3();
  const i64 nyz = static_cast<i64>(ny) * nz;
  const double scale = 1.0 / (full.lattice().volume() * static_cast<double>(n) * static_cast<double>(n));
  const double sqrt_scale = std::sqrt(scale);
  const int bmax = std::max(1, wf.batch());
  C* box = wf.box<R>();
  const Mat3 Bmat = full.lattice().b();
  const Mat3 Amat = full.lattice().a();

  std::vector<ExchangeBounds> bounds(nk);
  double g_wf_max = 0.0;
  for (int k = 0; k < nk; ++k) {
    const GSphere& sp = full.sphere(k);
    bounds[k] = exchange_support(sp);
    const Vec3 kf = full.kfrac()[k];
    for (int g = 0; g < sp.n(); ++g) {
      const Vec3 p = vecmat({{kf[0] + sp.miller[3 * g], kf[1] + sp.miller[3 * g + 1], kf[2] + sp.miller[3 * g + 2]}}, Bmat);
      const double pn = norm(p);
      if (pn > g_wf_max) g_wf_max = pn;
    }
  }
  double q_half_bz = 0.0;
  for (int d = 0; d < 3; ++d) {
    const Vec3 brow{{Bmat.m[d][0], Bmat.m[d][1], Bmat.m[d][2]}};
    q_half_bz += 0.5 * norm(brow);
  }

  const bool lr_only = (omega > 0.0) && (std::abs(a_sr) <= 1.0e-14);
  const bool need_split_lr = (omega > 0.0) && (std::abs(a_lr) > 1.0e-14) && (std::abs(a_sr) > 1.0e-14);
  const double p_cut = lr_only ? std::min(2.0 * g_wf_max + 1.0e-4, 12.0 * omega) : (2.0 * g_wf_max + 1.0e-4);
  const double r_lim = p_cut + q_half_bz + 1.0e-4;
  const double r_lim2 = r_lim * r_lim;

  int lim[3] = {0, 0, 0};
  int max_abs_s0 = 0;
  for (int ka = 0; ka < nk; ++ka) {
    for (int kb = 0; kb < nk; ++kb) {
      for (int d = 0; d < 3; ++d) {
        const int s = static_cast<int>(std::llround(full.kfrac()[ka][d] - full.kfrac()[kb][d]));
        if (d == 0) max_abs_s0 = std::max(max_abs_s0, std::abs(s));
        const int lo = bounds[ka].lo[d] - bounds[kb].hi[d] + s;
        const int hi = bounds[ka].hi[d] - bounds[kb].lo[d] + s;
        lim[d] = std::max(lim[d], std::max(std::abs(lo), std::abs(hi)));
      }
    }
  }
  if (lr_only) {
    for (int d = 0; d < 3; ++d) {
      const Vec3 arow{{Amat.m[d][0], Amat.m[d][1], Amat.m[d][2]}};
      const int lcap = static_cast<int>(std::ceil(r_lim * norm(arow) / kTwoPi)) + 1;
      lim[d] = std::min(lim[d], lcap);
    }
  }
  const int mx_global = lr_only ? std::min(d0, lim[0] + max_abs_s0) : d0;
  const bool use_slab = lr_only && (2 * mx_global + 1 < d0);

  std::vector<i32> h_mrel;
  h_mrel.reserve(static_cast<std::size_t>(n) * 3 / 2);
  for (int m0 = -lim[0]; m0 <= lim[0]; ++m0) {
    for (int m1 = -lim[1]; m1 <= lim[1]; ++m1) {
      for (int m2 = -lim[2]; m2 <= lim[2]; ++m2) {
        const Vec3 v = vecmat({{static_cast<double>(m0), static_cast<double>(m1), static_cast<double>(m2)}}, Bmat);
        if (dot(v, v) <= r_lim2) {
          h_mrel.push_back(m0);
          h_mrel.push_back(m1);
          h_mrel.push_back(m2);
        }
      }
    }
  }
  const int n_act = static_cast<int>(h_mrel.size() / 3);
  if (n_act == 0) return out;

  // Upload all static metadata ONCE before loops (ZERO per-batch H2D/D2H syncs!)
  i32* d_mrel = ar.alloc<i32>(3LL * n_act);
  dev.upload(d_mrel, h_mrel.data(), h_mrel.size() * sizeof(i32));

  std::vector<i32> h_blo(3 * nk), h_bhi(3 * nk);
  std::vector<double> h_kfrac(3 * nk);
  for (int k = 0; k < nk; ++k) {
    for (int d = 0; d < 3; ++d) {
      h_blo[3 * k + d] = bounds[k].lo[d];
      h_bhi[3 * k + d] = bounds[k].hi[d];
      h_kfrac[3 * k + d] = full.kfrac()[k][d];
    }
  }
  i32* d_blo = ar.alloc<i32>(3LL * nk);
  i32* d_bhi = ar.alloc<i32>(3LL * nk);
  double* d_kfrac = ar.alloc<double>(3LL * nk);
  double* d_occ_k = ar.alloc<double>(static_cast<i64>(nk) * nb);
  i32* d_ka_idx = ar.alloc<i32>(n_ka);
  double* d_ka_w = ar.alloc<double>(n_ka);
  {
    std::vector<i32> h_ka_idx(n_ka);
    std::vector<double> h_ka_w(n_ka);
    for (int ia = 0; ia < n_ka; ++ia) {
      h_ka_idx[ia] = ka_subset ? (*ka_subset)[ia] : ia;
      h_ka_w[ia] = ka_weights ? (*ka_weights)[ia] : full.kweight()[h_ka_idx[ia]];
    }
    dev.upload(d_ka_idx, h_ka_idx.data(), h_ka_idx.size() * sizeof(i32));
    dev.upload(d_ka_w, h_ka_w.data(), h_ka_w.size() * sizeof(double));
  }
  dev.upload(d_blo, h_blo.data(), h_blo.size() * sizeof(i32));
  dev.upload(d_bhi, h_bhi.data(), h_bhi.size() * sizeof(i32));
  dev.upload(d_kfrac, h_kfrac.data(), h_kfrac.size() * sizeof(double));
  dev.upload(d_occ_k, occ_k, static_cast<std::size_t>(nk) * nb * sizeof(double));

  // Bounded occupied orbital tile cache in precision C (50% smaller in c32!)
  const std::size_t avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
  const std::size_t occ_k_bytes = static_cast<std::size_t>(nocc_max) * n * sizeof(C);
  const std::size_t all_occ_bytes = static_cast<std::size_t>(nk) * occ_k_bytes;
  const bool all_occ_in_mem = (all_occ_bytes <= (320ULL << 20)) && (all_occ_bytes < avail / 3);
  const int k_tile = all_occ_in_mem
      ? nk
      : std::max(1, std::min(nk, static_cast<int>((128ULL << 20) / std::max<std::size_t>(1, occ_k_bytes))));

  C* orb_B = ar.alloc<C>(static_cast<i64>(k_tile) * nocc_max * n);
  C* orb_ka = ar.alloc<C>(static_cast<i64>(nb) * n);
  c64* orb_tmp = std::is_same_v<R, float> ? ar.alloc<c64>(static_cast<i64>(std::max(nb, nocc_max)) * n) : nullptr;

  auto fetch_orbitals_c = [&](int k, int count, C* dst) {
    if constexpr (std::is_same_v<R, double>) {
      exchange_orbitals<c64>(dev, wf, psi, nb, k, 0, count, dst);
    } else {
      exchange_orbitals<c64>(dev, wf, psi, nb, k, 0, count, orb_tmp);
      parallel_for(dev, static_cast<i64>(count) * n, [=] __device__(i64 t) {
        dst[t] = c32{static_cast<float>(orb_tmp[t].re), static_cast<float>(orb_tmp[t].im)};
      });
    }
  };

  const std::size_t avail_a = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (32ULL << 20);
  const std::size_t one_j_a_bytes = static_cast<std::size_t>(nb) * n_act * sizeof(C);
  const int max_J_fft = (bmax >= nb) ? (bmax / nb) : 1;
  const int max_J_mem = std::max(1, static_cast<int>(std::min<std::size_t>(192ULL << 20, avail_a / 2) /
                                                     std::max<std::size_t>(1, one_j_a_bytes)));
  const int max_J = std::max(1, std::min(max_J_fft, max_J_mem));
  const i64 n_act64 = n_act;
  const i64 max_K = static_cast<i64>(max_J) * n_act64;

  C* d_A = ar.alloc<C>(static_cast<i64>(nb) * max_K);
  c32* d_k_tmp32 = std::is_same_v<R, float> ? ar.alloc<c32>(sb) : nullptr;
  double* d_diag64 = std::is_same_v<R, float> ? ar.alloc<double>(nb) : nullptr;
  i32* d_fft_map = ar.alloc<i32>(max_K);
  R* d_sv_eff = ar.alloc<R>(max_K);
  double* d_v_lr = need_split_lr ? ar.alloc<double>(max_K) : nullptr;
  double* d_elr_part = need_split_lr ? ar.alloc<double>(nocc_max) : nullptr;
  double* d_elr_tot = need_split_lr ? ar.alloc_zero<double>(1) : nullptr;
  i32* d_jb_kb = ar.alloc<i32>(static_cast<i64>(k_tile) * nocc_max);
  i32* d_jb_slot = ar.alloc<i32>(static_cast<i64>(k_tile) * nocc_max);
  double* d_jb_wj = ar.alloc<double>(static_cast<i64>(k_tile) * nocc_max);

  std::vector<i32> h_jb_kb, h_jb_slot;
  std::vector<double> h_jb_wj;
  h_jb_kb.reserve(static_cast<std::size_t>(k_tile) * nocc_max);
  h_jb_slot.reserve(static_cast<std::size_t>(k_tile) * nocc_max);
  h_jb_wj.reserve(static_cast<std::size_t>(k_tile) * nocc_max);

  const double inv_4w2 = (omega > 0.0) ? (0.25 / (omega * omega)) : 0.0;

  for (int kb_t = 0; kb_t < nk; kb_t += k_tile) {
    const int nb_k = std::min(k_tile, nk - kb_t);
    h_jb_kb.clear();
    h_jb_slot.clear();
    h_jb_wj.clear();
    for (int bk = 0; bk < nb_k; ++bk) {
      const int kb = kb_t + bk;
      fetch_orbitals_c(kb, nocc_max, orb_B + static_cast<i64>(bk) * nocc_max * n);
      const double wb = full.kweight()[kb];
      for (int j = 0; j < nocc_max; ++j) {
        const double fj = occ_k[kb * nb + j];
        if (fj > 1.0e-12) {
          h_jb_kb.push_back(kb);
          h_jb_slot.push_back(bk * nocc_max + j);
          h_jb_wj.push_back(wb * fj);
        }
      }
    }
    const int n_J_tile = static_cast<int>(h_jb_kb.size());
    if (n_J_tile == 0) continue;
    dev.upload(d_jb_kb, h_jb_kb.data(), h_jb_kb.size() * sizeof(i32));
    dev.upload(d_jb_slot, h_jb_slot.data(), h_jb_slot.size() * sizeof(i32));
    dev.upload(d_jb_wj, h_jb_wj.data(), h_jb_wj.size() * sizeof(double));

    for (int ia = 0; ia < n_ka; ++ia) {
      const int ka = ka_subset ? (*ka_subset)[ia] : ia;
      fetch_orbitals_c(ka, nb, orb_ka);
      const double wa = ka_weights ? (*ka_weights)[ia] : full.kweight()[ka];

      for (int j0 = 0; j0 < n_J_tile; j0 += max_J) {
        const int J_cnt = std::min(max_J, n_J_tile - j0);
        const i64 K = static_cast<i64>(J_cnt) * n_act64;

        // 1. Compute active-G FFT map & sqrt(scale * w_j * v_eff) (pre-scaled so d_A is O(1)!)
        parallel_for(dev, K, [=] __device__(i64 row) {
          const i64 jl = row / n_act64;
          const i64 g = row - jl * n_act64;
          const int kb = d_jb_kb[j0 + jl];
          const double q0 = d_kfrac[3 * ka + 0] - d_kfrac[3 * kb + 0];
          const double q1 = d_kfrac[3 * ka + 1] - d_kfrac[3 * kb + 1];
          const double q2 = d_kfrac[3 * ka + 2] - d_kfrac[3 * kb + 2];
          const int s0 = static_cast<int>(llrint(q0));
          const int s1 = static_cast<int>(llrint(q1));
          const int s2 = static_cast<int>(llrint(q2));
          const int m0 = d_mrel[3 * g + 0] - s0;
          const int m1 = d_mrel[3 * g + 1] - s1;
          const int m2 = d_mrel[3 * g + 2] - s2;
          const int lo0 = d_blo[3 * ka + 0] - d_bhi[3 * kb + 0];
          const int hi0 = d_bhi[3 * ka + 0] - d_blo[3 * kb + 0];
          const int lo1 = d_blo[3 * ka + 1] - d_bhi[3 * kb + 1];
          const int hi1 = d_bhi[3 * ka + 1] - d_blo[3 * kb + 1];
          const int lo2 = d_blo[3 * ka + 2] - d_bhi[3 * kb + 2];
          const int hi2 = d_bhi[3 * ka + 2] - d_blo[3 * kb + 2];
          if (m0 < lo0 || m0 > hi0 || m1 < lo1 || m1 > hi1 || m2 < lo2 || m2 > hi2 ||
              (ka == kb && m0 == 0 && m1 == 0 && m2 == 0)) {
            d_fft_map[row] = -1;
            d_sv_eff[row] = R(0);
            if (d_v_lr) d_v_lr[row] = 0.0;
            return;
          }
          const Vec3 gq{{static_cast<double>(m0) + q0, static_cast<double>(m1) + q1, static_cast<double>(m2) + q2}};
          const Vec3 p = vecmat(gq, Bmat);
          const double p2 = dot(p, p);
          if (p2 <= 1.0e-14) {
            d_fft_map[row] = -1;
            d_sv_eff[row] = R(0);
            if (d_v_lr) d_v_lr[row] = 0.0;
            return;
          }
          const double bare = kFourPi / p2;
          double vlr = 0.0, vsr = bare;
          if (omega > 0.0) {
            const double arg = -inv_4w2 * p2;
            vlr = bare * exp(arg);
            vsr = -bare * expm1(arg);
          }
          const double wj = d_jb_wj[j0 + jl];
          const double veff = a_lr * vlr + a_sr * vsr;
          int i0 = m0 % d0; if (i0 < 0) i0 += d0;
          int i1 = m1 % ny; if (i1 < 0) i1 += ny;
          int i2 = m2 % nz; if (i2 < 0) i2 += nz;
          d_fft_map[row] = static_cast<i32>((i0 * ny + i1) * nz + i2);
          d_sv_eff[row] = (veff > 0.0) ? static_cast<R>(sqrt_scale * sqrt(wj * veff)) : R(0);
          if (d_v_lr) d_v_lr[row] = scale * wj * vlr;
        });

        // 2. Forward-only FFTs & active-G gather into d_A[K x nb] (in chunks of p_blk <= nb when bmax < nb)
        const int p_blk = (bmax >= nb) ? nb : bmax;
        for (int p0 = 0; p0 < nb; p0 += p_blk) {
          const int p_cnt = std::min(p_blk, nb - p0);
          const int B = p_cnt * J_cnt;
          const i64 B64 = B;
          const i64 J64 = J_cnt;
          if (use_slab) {
            parallel_for(dev, B64 * n, [=] __device__(i64 t) {
              const i64 pair = t / n;
              const i64 r = t - pair * n;
              const i64 pl = pair / J64;
              const i64 jl = pair - pl * J64;
              const i64 x = r / nyz;
              const i64 yz = r - x * nyz;
              const i64 slot = d_jb_slot[j0 + jl];
              box[(x * B64 + pair) * nyz + yz] = conj_mul(orb_B[slot * n + r], orb_ka[(p0 + pl) * n + r]);
            });
            wf.fft().slab<R>(box, B, mx_global, false);
          } else {
            parallel_for(dev, B64 * n, [=] __device__(i64 t) {
              const i64 pair = t / n;
              const i64 r = t - pair * n;
              const i64 pl = pair / J64;
              const i64 jl = pair - pl * J64;
              const i64 slot = d_jb_slot[j0 + jl];
              box[t] = conj_mul(orb_B[slot * n + r], orb_ka[(p0 + pl) * n + r]);
            });
            wf.fft().forward(box, B);
          }

          // Async device-only LR energy accumulation (ZERO host syncs inside loop!)
          if (need_split_lr && p0 < nocc_max) {
            const int nocc_c = std::min(p_cnt, nocc_max - p0);
            reduce_rows_tiled_k<1>(dev, nocc_c, K, [=] __device__(i64 pl, i64 row, double* acc) {
              const double wvlr = d_v_lr[row];
              if (wvlr <= 0.0) return;
              const i32 r_idx = d_fft_map[row];
              if (r_idx < 0) return;
              const i64 jl = row / n_act64;
              const i64 pair = pl * J64 + jl;
              C val;
              if (use_slab) {
                const i64 x = r_idx / nyz;
                const i64 yz = r_idx - x * nyz;
                val = box[(x * B64 + pair) * nyz + yz];
              } else {
                val = box[pair * n + r_idx];
              }
              const double vr = static_cast<double>(val.re);
              const double vi = static_cast<double>(val.im);
              acc[0] += wvlr * (vr * vr + vi * vi);
            }, d_elr_part);
            parallel_for(dev, 1, [=] __device__(i64) {
              double s = 0.0;
              for (int pl = 0; pl < nocc_c; ++pl) {
                const double fi = d_occ_k[ka * nb + p0 + pl];
                if (fi > 1.0e-12) s += (wa * fi) * d_elr_part[pl];
              }
              d_elr_tot[0] += s;
            });
          }

          C* d_A_dst = d_A + static_cast<i64>(p0) * K;
          parallel_for(dev, static_cast<i64>(p_cnt) * K, [=] __device__(i64 idx) {
            const i64 pl = idx / K;
            const i64 row = idx - pl * K;
            const i32 r_idx = d_fft_map[row];
            if (r_idx < 0) {
              d_A_dst[idx] = C{R(0), R(0)};
              return;
            }
            const i64 jl = row / n_act64;
            const i64 pair = pl * J64 + jl;
            C val;
            if (use_slab) {
              const i64 x = r_idx / nyz;
              const i64 yz = r_idx - x * nyz;
              val = box[(x * B64 + pair) * nyz + yz];
            } else {
              val = box[pair * n + r_idx];
            }
            d_A_dst[idx] = val * d_sv_eff[row];
          });
        }

        // 3. Accumulate K_ka[q, p] -= (d_A^H * d_A)[q, p] directly into FP64 d_k_mat!
        c64* dst_k = d_k_mat + static_cast<i64>(ia) * sb;
        if constexpr (std::is_same_v<R, double>) {
          gemm_batched(dev, 'C', 'N', nb, nb, static_cast<int>(K),
                       c64{-1.0, 0.0}, d_A, static_cast<int>(K), 0,
                       d_A, static_cast<int>(K), 0,
                       c64{1.0, 0.0}, dst_k, nb, 0, 1);
        } else {
          gemm_batched(dev, 'C', 'N', nb, nb, static_cast<int>(K),
                       c32{1.0f, 0.0f}, d_A, static_cast<int>(K), 0,
                       d_A, static_cast<int>(K), 0,
                       c32{0.0f, 0.0f}, d_k_tmp32, nb, 0, 1);
          // Exact FP64 reduction of positive-definite diagonal sum_row |d_A[row, p]|^2
          // eliminates long-K FP32 CGEMM downward truncation bias on E_x.
          reduce_rows_tiled_k<1>(dev, nb, K, [=] __device__(i64 p, i64 row, double* acc) {
            const c32 v = d_A[p * K + row];
            const double vr = static_cast<double>(v.re);
            const double vi = static_cast<double>(v.im);
            acc[0] += vr * vr + vi * vi;
          }, d_diag64);
          const i64 nb64_l = nb;
          parallel_for(dev, sb, [=] __device__(i64 i) {
            const i64 q = i % nb64_l;
            const i64 p = i / nb64_l;
            if (p == q) {
              dst_k[i].re -= d_diag64[p];
            } else {
              dst_k[i].re -= static_cast<double>(d_k_tmp32[i].re);
              dst_k[i].im -= static_cast<double>(d_k_tmp32[i].im);
            }
          });
        }
      }
    }
  }

  // Zero-mode diagonal + exact Hermitian symmetrization (FP64)
  const double chi_eff = a_lr * chi_lr + a_sr * chi_sr;
  const i64 nb64 = nb;
  parallel_for(dev, static_cast<i64>(n_ka) * nb64, [=] __device__(i64 t) {
    const i64 ia = t / nb64;
    const i64 p = t - ia * nb64;
    const i64 ka = d_ka_idx[ia];
    const double f = d_occ_k[ka * nb64 + p];
    if (f != 0.0) d_k_mat[ia * sb + p * nb64 + p].re -= chi_eff * f;
  });
  symmetrize_hermitian(dev, n_ka, nb, d_k_mat);

  // Extract exact exchange energies from FP64 K_mat diagonal
  const auto eff_acc = reduce_sum<1>(dev, static_cast<i64>(n_ka) * nocc_max, [=] __device__(i64 t, double* acc) {
    const i64 ia = t / nocc_max;
    const i64 i = t - ia * nocc_max;
    const i64 ka = d_ka_idx[ia];
    const double f = d_occ_k[ka * nb64 + i];
    if (f > 1.0e-12) acc[0] += d_ka_w[ia] * f * d_k_mat[ia * sb + i * nb64 + i].re;
  });
  const double e_eff = 0.5 * spin_weight * eff_acc[0];

  if (std::abs(a_sr) <= 1.0e-14) {
    out.e_x_lr = e_eff / a_lr;
    out.e_x_sr = 0.0;
  } else if (std::abs(a_lr) <= 1.0e-14) {
    out.e_x_lr = 0.0;
    out.e_x_sr = e_eff / a_sr;
  } else {
    double elr_scaled = 0.0;
    dev.download(&elr_scaled, d_elr_tot, sizeof(double));
    double zero_sum = 0.0;
    for (int ia = 0; ia < n_ka; ++ia) {
      const int ka = ka_subset ? (*ka_subset)[ia] : ia;
      const double wk = ka_weights ? (*ka_weights)[ia] : full.kweight()[ka];
      for (int i = 0; i < nb; ++i) {
        const double f = occ_k[ka * nb + i];
        zero_sum += wk * f * f;
      }
    }
    out.e_x_lr = -0.5 * spin_weight * (elr_scaled + zero_sum * chi_lr);
    out.e_x_sr = (e_eff - a_lr * out.e_x_lr) / a_sr;
  }
  LDFT_REQUIRE(std::isfinite(out.e_x_lr) && std::isfinite(out.e_x_sr), "TenXC v7 EXX: nonfinite exchange energy");
  return out;
}

V7ExxEval add_exact_exchange_mat_v7(System& s, const PwBasis& full_basis, WaveFft& wf_exx,
                                    int nspin, int nb, const std::array<int, 3>& mesh,
                                    const c64* psi_full, const std::vector<double>& occ_full,
                                    double omega, double a_lr, double a_sr,
                                    c64* d_k_mat, bool& used_mat_path, bool force_mat = false,
                                    const std::vector<int>* ka_subset = nullptr,
                                    const std::vector<double>* ka_weights = nullptr,
                                    bool force_fp64 = false) {
  V7ExxEval out{};
  used_mat_path = false;
  const int nk_full = full_basis.nk();
  const int n_ka = ka_subset ? static_cast<int>(ka_subset->size()) : nk_full;
  const i64 sf = static_cast<i64>(nb) * nb;
  const i64 sw_full = static_cast<i64>(nb) * full_basis.npw_pad();
  const bool has_lr = std::abs(a_lr) > 1.0e-14;
  const bool has_sr = std::abs(a_sr) > 1.0e-14;
  if (!has_lr && !has_sr) {
    used_mat_path = true;
    s.dev->zero(d_k_mat, static_cast<std::size_t>(nspin) * n_ka * sf * sizeof(c64));
    return out;
  }
  bool use_mat = !wf_exx.basis().gamma_half() && a_lr >= 0.0 && a_sr >= 0.0;
  if (!force_mat) {
    if (const char* env_fe = std::getenv("LOUPDFT_V7_FAST_EXX")) {
      if (std::atoi(env_fe) == 0) use_mat = false;
    }
    if (const char* env_me = std::getenv("LOUPDFT_V7_MAT_EXX")) {
      if (std::atoi(env_me) == 0) use_mat = false;
    }
  }
  if (!use_mat) return out;

  // SIMT IEEE-754 FP32 pair FFTs + CGEMM accumulated in FP64 K_mat (default on; LOUPDFT_V7_F32=0 or fixed ISDF anchors force pure FP64).
  bool use_f32 = !force_fp64;
  if (const char* env_f32 = std::getenv("LOUPDFT_V7_F32")) {
    if (std::atoi(env_f32) == 0) use_f32 = false;
  }

  used_mat_path = true;
  Device& dev = *s.dev;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const i64 spin_stride = static_cast<i64>(nk_full) * sw_full;
  const i64 mat_stride = static_cast<i64>(n_ka) * sf;
  std::vector<double> f_sp(static_cast<std::size_t>(nk_full) * nb);
  for (int sp = 0; sp < nspin; ++sp) {
    for (int i = 0; i < nk_full * nb; ++i)
      f_sp[i] = std::clamp(occ_full[static_cast<std::size_t>(sp) * nk_full * nb + i] / g_s, 0.0, 1.0);
    const auto ex = use_f32
        ? compute_exx_matrix_complex_v7_t<float>(
            dev, wf_exx, full_basis, psi_full + sp * spin_stride, nb, f_sp.data(),
            mesh, omega, a_lr, a_sr, g_s, d_k_mat + sp * mat_stride, ka_subset, ka_weights)
        : compute_exx_matrix_complex_v7_t<double>(
            dev, wf_exx, full_basis, psi_full + sp * spin_stride, nb, f_sp.data(),
            mesh, omega, a_lr, a_sr, g_s, d_k_mat + sp * mat_stride, ka_subset, ka_weights);
    out.e_x_lr += ex.e_x_lr;
    out.e_x_sr += ex.e_x_sr;
  }
  return out;
}

V7ExxEval add_exact_exchange_v7(System& s, const V7Space& b, const std::array<int, 3>& mesh,
                                const c64* psi, const std::vector<double>& occ,
                                double omega, double a_lr, double a_sr, c64* hpsi) {
  V7ExxEval out{};
  const bool has_lr = std::abs(a_lr) > 1.0e-14;
  const bool has_sr = std::abs(a_sr) > 1.0e-14;
  if (!has_lr && !has_sr) return out;

  Device& dev = *s.dev;
  WaveFft& wf = exchange_waves(s);
  const double g_s = 2.0 / static_cast<double>(b.nspin);
  const i64 spin_stride = static_cast<i64>(b.nk) * b.sw;
  const i64 total_len = static_cast<i64>(b.nks) * b.sw;
  std::vector<double> f_sp(static_cast<std::size_t>(b.nk) * b.nb);

  bool use_fast_exx = !wf.basis().gamma_half();
  if (const char* env_fe = std::getenv("LOUPDFT_V7_FAST_EXX")) {
    if (std::atoi(env_fe) == 0) use_fast_exx = false;
  }
  if (use_fast_exx) {
    for (int sp = 0; sp < b.nspin; ++sp) {
      for (int i = 0; i < b.nk * b.nb; ++i)
        f_sp[i] = std::clamp(occ[static_cast<std::size_t>(sp) * b.nk * b.nb + i] / g_s, 0.0, 1.0);
      const auto ex = add_exchange_weighted_complex_v7(
          dev, wf, *s.basis, psi + sp * spin_stride, b.nb, f_sp.data(),
          mesh, omega, a_lr, a_sr, g_s, hpsi + sp * spin_stride);
      out.e_x_lr += ex.e_x_lr;
      out.e_x_sr += ex.e_x_sr;
    }
    return out;
  }

  Arena& ar = dev.arena();
  ArenaScope ksc(ar);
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
    // Pure SR exact exchange fallback (real Gamma): K_sr(omega) = K_full(0) - K_lr(omega)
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

// Exact GPU Bloch wavefunction & unitary-matrix unfolder for Level-2 native symmetry=True parent SCF:
//   c_{n, k_f}(G') = exp(-2*pi*i G' . t) * conj^{tr}(c_{n, k_i}(G)),
// where G = (tr ? -1 : +1) * W^T * (G' - G_0), G_0 = round((tr ? -1 : +1) * R * k_i - k_f).
// All device tables live inside the caller's ArenaScope (zero persistent leak!).
struct BlochUnfolderV7 {
  int nk_ibz = 1, nk_full = 1, npw_ibz = 0, npw_full = 0;
  i32* d_src_g = nullptr;   // [nk_full * npw_full] -> g_src in [0, npw_ibz) or -1
  c64* d_src_ph = nullptr;  // [nk_full * npw_full] -> exp(-2pi i G'.t)
  i32* d_kf_ki = nullptr;   // [nk_full] -> ki
  i32* d_kf_tr = nullptr;   // [nk_full] -> 0 or 1
  const PeriodicBzSymmetryV7* sym = nullptr;

  BlochUnfolderV7(Device& dev, const PwBasis& ibz_basis, const PwBasis& full_basis,
                  const PeriodicBzSymmetryV7& bz_sym)
      : nk_ibz(ibz_basis.nk()), nk_full(full_basis.nk()),
        npw_ibz(ibz_basis.npw_pad()), npw_full(full_basis.npw_pad()), sym(&bz_sym) {
    auto pack_m = [](int a, int b, int c) -> i64 {
      return (static_cast<i64>(a + 2048) << 24) | (static_cast<i64>(b + 2048) << 12) | static_cast<i64>(c + 2048);
    };
    std::vector<std::unordered_map<i64, int>> ibz_lut(nk_ibz);
    for (int ki = 0; ki < nk_ibz; ++ki) {
      const GSphere& sp = ibz_basis.sphere(ki);
      ibz_lut[ki].reserve(static_cast<std::size_t>(sp.n()) * 2);
      for (int g = 0; g < sp.n(); ++g) {
        ibz_lut[ki][pack_m(sp.miller[3 * g + 0], sp.miller[3 * g + 1], sp.miller[3 * g + 2])] = g;
      }
    }

    std::vector<i32> h_src_g(static_cast<std::size_t>(nk_full) * npw_full, -1);
    std::vector<c64> h_src_ph(static_cast<std::size_t>(nk_full) * npw_full, c64{1.0, 0.0});
    std::vector<i32> h_kf_ki(nk_full), h_kf_tr(nk_full);
    const auto& kf_ibz = ibz_basis.kfrac();
    const auto& kf_full = full_basis.kfrac();

    for (int kf = 0; kf < nk_full; ++kf) {
      const int ki = bz_sym.k_full_to_ibz[kf];
      const int op = bz_sym.k_full_op[kf];
      const int tr = bz_sym.k_full_tr[kf];
      h_kf_ki[kf] = ki;
      h_kf_tr[kf] = tr;
      const auto& R = bz_sym.recip[op];
      const auto& w = bz_sym.ops[op].w;
      const auto& t = bz_sym.ops[op].t;
      const int sgn = tr ? -1 : +1;
      int g0[3];
      for (int a = 0; a < 3; ++a) {
        double rk = 0.0;
        for (int b = 0; b < 3; ++b) rk += static_cast<double>(sgn * R[a][b]) * kf_ibz[ki][b];
        g0[a] = static_cast<int>(std::llround(rk - kf_full[kf][a]));
      }
      const GSphere& spf = full_basis.sphere(kf);
      for (int gd = 0; gd < spf.n(); ++gd) {
        const int gp0 = spf.miller[3 * gd + 0];
        const int gp1 = spf.miller[3 * gd + 1];
        const int gp2 = spf.miller[3 * gd + 2];
        const int d0 = gp0 - g0[0], d1 = gp1 - g0[1], d2 = gp2 - g0[2];
        // G = sgn * W^T * (G' - G_0)
        const int gs0 = sgn * (w[0][0] * d0 + w[1][0] * d1 + w[2][0] * d2);
        const int gs1 = sgn * (w[0][1] * d0 + w[1][1] * d1 + w[2][1] * d2);
        const int gs2 = sgn * (w[0][2] * d0 + w[1][2] * d1 + w[2][2] * d2);
        auto it = ibz_lut[ki].find(pack_m(gs0, gs1, gs2));
        LDFT_REQUIRE(it != ibz_lut[ki].end(),
                     "TenXC v7 IBZ unfold: rotated G-vector missing from IBZ k-sphere (ki=" << ki << ", kf=" << kf << ")");
        const std::size_t off = static_cast<std::size_t>(kf) * npw_full + gd;
        h_src_g[off] = it->second;
        const double ang = -kTwoPi * (gp0 * t[0] + gp1 * t[1] + gp2 * t[2]);
        h_src_ph[off] = c64{std::cos(ang), std::sin(ang)};
      }
    }

    Arena& ar = dev.arena();
    d_src_g = ar.alloc<i32>(static_cast<i64>(nk_full) * npw_full);
    d_src_ph = ar.alloc<c64>(static_cast<i64>(nk_full) * npw_full);
    d_kf_ki = ar.alloc<i32>(nk_full);
    d_kf_tr = ar.alloc<i32>(nk_full);
    dev.upload(d_src_g, h_src_g.data(), h_src_g.size() * sizeof(i32));
    dev.upload(d_src_ph, h_src_ph.data(), h_src_ph.size() * sizeof(c64));
    dev.upload(d_kf_ki, h_kf_ki.data(), h_kf_ki.size() * sizeof(i32));
    dev.upload(d_kf_tr, h_kf_tr.data(), h_kf_tr.size() * sizeof(i32));
  }

  void unfold_psi(Device& dev, int nspin, int nb, const c64* psi_ibz, c64* psi_full) const {
    const i64 nkf64 = nk_full, nki64 = nk_ibz, nb64 = nb, pf64 = npw_full, pi64 = npw_ibz;
    const i64 tot = static_cast<i64>(nspin) * nkf64 * nb64 * pf64;
    const i32* sg = d_src_g;
    const c64* ph = d_src_ph;
    const i32* ki_arr = d_kf_ki;
    const i32* tr_arr = d_kf_tr;
    parallel_for(dev, tot, [=] __device__(i64 idx) {
      const i64 g = idx % pf64;
      const i64 t1 = idx / pf64;
      const i64 b = t1 % nb64;
      const i64 ks_f = t1 / nb64;
      const i64 kf = ks_f % nkf64;
      const i64 sp = ks_f / nkf64;
      const i64 map_off = kf * pf64 + g;
      const i32 g_src = sg[map_off];
      if (g_src < 0) {
        psi_full[idx] = c64{0.0, 0.0};
        return;
      }
      const i64 ki = ki_arr[kf];
      const c64 v = psi_ibz[((sp * nki64 + ki) * nb64 + b) * pi64 + g_src];
      const c64 vc = tr_arr[kf] ? conj(v) : v;
      psi_full[idx] = vc * ph[map_off];
    });
  }

  void unfold_u(Device& dev, int nspin, int nb, const c64* u_ibz, c64* u_full) const {
    const i64 nkf64 = nk_full, nki64 = nk_ibz, sf64 = static_cast<i64>(nb) * nb;
    const i64 tot = static_cast<i64>(nspin) * nkf64 * sf64;
    const i32* ki_arr = d_kf_ki;
    const i32* tr_arr = d_kf_tr;
    parallel_for(dev, tot, [=] __device__(i64 idx) {
      const i64 p = idx % sf64;
      const i64 ks_f = idx / sf64;
      const i64 kf = ks_f % nkf64;
      const i64 sp = ks_f / nkf64;
      const i64 ki = ki_arr[kf];
      const c64 v = u_ibz[(sp * nki64 + ki) * sf64 + p];
      u_full[idx] = tr_arr[kf] ? conj(v) : v;
    });
  }

  std::vector<double> unfold_vec(int nspin, int nb, const std::vector<double>& v_ibz) const {
    std::vector<double> out(static_cast<std::size_t>(nspin) * nk_full * nb);
    for (int sp = 0; sp < nspin; ++sp) {
      for (int kf = 0; kf < nk_full; ++kf) {
        const int ki = sym->k_full_to_ibz[kf];
        const double* src = v_ibz.data() + static_cast<std::size_t>(sp * nk_ibz + ki) * nb;
        double* dst = out.data() + static_cast<std::size_t>(sp * nk_full + kf) * nb;
        for (int b = 0; b < nb; ++b) dst[b] = src[b];
      }
    }
    return out;
  }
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

  std::array<int, 3> mesh{1, 1, 1};
  bool is_level2 = false;
  if (s.have_kmesh) {
    const i64 n_full_mesh = static_cast<i64>(s.kmesh[0]) * s.kmesh[1] * s.kmesh[2];
    if (s.use_symmetry && s.basis->nk() < n_full_mesh) {
      LDFT_REQUIRE(!s.gamma_real && s.nonlocal != nullptr,
                   "TenXC v7: Level-2 symmetry=True requires complex non-Gamma k-mesh");
      LDFT_REQUIRE(!opt.include_exx_velocity,
                   "TenXC v7: include_exx_velocity is not yet supported with symmetry=True");
      mesh = s.kmesh;
      is_level2 = true;
    } else {
      mesh = uniform_kmesh_shape(s);
    }
  } else {
    mesh = uniform_kmesh_shape(s);
  }
  const V7Space b(s);
  const int nk_full = is_level2 ? (mesh[0] * mesh[1] * mesh[2]) : b.nk;
  const double g_s = 2.0 / static_cast<double>(b.nspin);
  const Smearing smearing = s.params.scf.smearing;
  const double smearing_width = s.params.scf.width;
  const double fixed_moment = s.params.scf.fixed_moment;

  // Optional empty-band polish: parent SCF weights residuals by band occupation (and shrinks
  // empty bands on insulators), leaving unoccupied KS orbitals partially unconverged. When
  // polish_bands is requested (e.g. smooth PES / FD force & stress comparisons), converge all nb
  // bands on the converged KS Hamiltonian.
  if (opt.polish_bands && s.davidson && s.scf_driver && s.scf_driver->veff() &&
      !s.comm && !s.kwindows) {
    const double polish_tol = std::clamp(0.1 * s.params.scf.rtol, 1.0e-11, 1.0e-8);
    s.scf_ham().set_potential(s.scf_driver->veff(), s.scf_driver->vtau());
    EigenOptions eopt;
    eopt.max_iter = 40;
    eopt.tol = polish_tol;
    eopt.nconv = 0;  // all nb bands
    eopt.weights = nullptr;
    eopt.shrink = false;
    eopt.precond_eta = 0.25;
    for (int rep = 0; rep < 25; ++rep) {
      const EigenResult eres = s.davidson->solve(eopt);
      if (eres.converged || eres.max_residual <= polish_tol) break;
    }
    s.last_scf.eigenvalues = s.davidson->eigenvalues();
  }

  std::vector<double> occ = s.last_scf.occupations;
  std::vector<double> eps = s.last_scf.eigenvalues;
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

  // For Level-2 native symmetry=True parent SCF: build host full-BZ PwBasis (uploaded inside top_scope so 0 leak!)
  std::unique_ptr<PwBasis> full_basis_uptr;
  std::unique_ptr<PwBasis> full_basis_w_uptr;
  if (is_level2) {
    const KMesh full_km = monkhorst_pack(s.kmesh, s.kshift, nullptr, false);
    Lattice blat;
    if (s.have_basis_cell) blat = Lattice(s.basis_cell);
    full_basis_uptr = std::make_unique<PwBasis>(
        s.lat, s.params.ecut, full_km.k, full_km.w, s.basis->fft_dims(),
        s.have_basis_cell ? &blat : nullptr, false, s.basis->ecut_rho(), 1.0);
    if (s.basis_w) {
      full_basis_w_uptr = std::make_unique<PwBasis>(
          s.lat, s.params.ecut, full_km.k, full_km.w, s.basis_w->fft_dims(),
          s.have_basis_cell ? &blat : nullptr, false, 0.0, 1.0);
    }
  }

  Arena& ar = dev.arena();
  ArenaScope top_scope(ar);

  std::unique_ptr<WaveFft> full_wf_uptr;
  std::unique_ptr<WaveFft> full_wf_w_uptr;
  if (is_level2) {
    full_basis_uptr->upload(dev);
    full_wf_uptr = std::make_unique<WaveFft>(dev, *full_basis_uptr, *s.fft, s.wfft->batch(), s.wfft->buffer());
    full_wf_uptr->set_pruning(s.params.fft_prune != 0);
    full_wf_uptr->set_fused(s.params.fft_fused);
    full_wf_uptr->set_coop(s.params.fft_coop);
    if (full_basis_w_uptr && s.fft_w && s.wfft_w) {
      full_basis_w_uptr->upload(dev);
      full_wf_w_uptr = std::make_unique<WaveFft>(dev, *full_basis_w_uptr, *s.fft_w, s.wfft_w->batch(), s.wfft_w->buffer());
      full_wf_w_uptr->set_pruning(s.params.fft_prune != 0);
      full_wf_w_uptr->set_fused(s.params.fft_fused);
      full_wf_w_uptr->set_coop(s.params.fft_coop);
    }
  }
  const PwBasis& full_basis = is_level2 ? *full_basis_uptr : *s.basis;
  WaveFft& full_wf_exx = is_level2 ? (full_wf_w_uptr ? *full_wf_w_uptr : *full_wf_uptr) : exchange_waves(s);
  const PwBasis* full_basis_ovr = is_level2 ? full_basis_uptr.get() : nullptr;
  WaveFft* full_wf_ovr = is_level2 ? full_wf_uptr.get() : nullptr;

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

  // Full-BZ unfolded wavefunction & rotation buffers (allocated ONLY for Level-2; ~29-184 MiB!)
  c64* psi_full_buf = is_level2
      ? ar.alloc<c64>(static_cast<i64>(b.nspin) * nk_full * b.nb * full_basis.npw_pad())
      : nullptr;
  c64* d_u_full_buf = is_level2
      ? ar.alloc<c64>(static_cast<i64>(b.nspin) * nk_full * b.sf)
      : nullptr;

  const c64* parent = s.davidson->psi();
  dev.copy(psi, parent, wbytes);
  parallel_for(dev, fsize, [=] __device__(i64 i) {
    d_u[i] = c64{static_cast<double>((i % b.sf) % (b.nb + 1) == 0), 0.0};
  });
  build_device_weights(dev, *s.basis, b.nspin, b.nb, occ, d_weights);

  // Determine whether Bloch-ISDF is needed (for SEX W_0, Full-PGG, MR-OS-Ring, or explicit use_isdf_pi==1)
  const bool need_isdf = (opt.sex_mode > 0) || (opt.lr_mode == 1) || (opt.mr_mode == 1) || (opt.use_isdf_pi == 1);
  PeriodicIsdfV7 isdf_obj{};
  PeriodicBzSymmetryV7 bz_sym{};
  std::vector<double> eps_full, occ_full, dos_full;

  double gap_sex_1shot = gap_r2scan;
  double w_lr_00_ratio = 0.0;
  std::array<double, 3> eps_inf_rpa_sex{1.0, 1.0, 1.0};
  std::array<double, 3> eps_inf_px_sex{1.0, 1.0, 1.0};
  std::array<double, 3> omega_p2_sex{0.0, 0.0, 0.0};
  double k_tf2_sex = 0.0;
  int sex_iters_done = 0;
  int n_w_updates = 0;
  int sex_status = 0;       // 0=disabled, 1=oneshot_complete, 2=converged, 3=max_iter_reached
  int sex_stop_reason = 0;  // 0=disabled, 1=oneshot_complete, 2=tolerance_met, 3=max_iter_reached
  double sex_commutator_norm = 0.0;
  double sex_delta_e = 0.0;
  double isdf_rank_rel_err = -1.0;
  int isdf_rank_status = 0;  // 0=not_checked, 1=ok, 2=escalated, 3=warning
  const bool parent_converged = r0.converged;

  V7LocalEnergy loc_tgt{};
  V7ExxEval exx_tgt{};
  double e_c_rse = 0.0;

  {
    // scf_scope owns TenXcV7LocalOperator, BlochUnfolderV7, hpsi, and SEX/Pulay scratch — popped BEFORE dynamic periodic_dyson_v7!
    ArenaScope scf_scope(ar);
    std::unique_ptr<BlochUnfolderV7> unfolder;
    TenXcV7LocalOperator local(s);

    // Compute parent valence fields on fine grid (needed for IBZ verification, ISDF CVT, and SEX W_0)
    {
      ScopedTimer t_ff(dev, "v7: fine_fields");
      local.build_fine_fields(parent, b.nb, d_weights, d_rho_fine, d_grad_fine, d_tau_fine);
    }

    // Build verified crystal IBZ k/q symmetry tables (Level-1 spin-density guarded or Level-2 native s.symmetry).
    // Skip Level-1 symmetry folding when fixed_isdf_idx is pinned so FD / geometry-opt trajectories never suffer
    // a discrete symmetry-switch jump when moving off a high-symmetry point with non-star fixed anchors.
    if (is_level2 || opt.fixed_isdf_idx.empty()) {
      bz_sym = build_v7_bz_symmetry(s, full_basis, mesh,
                                    is_level2 ? nullptr : eps.data(),
                                    is_level2 ? nullptr : occ.data(),
                                    (!is_level2 && smearing != Smearing::None) ? dos_weight.data() : nullptr,
                                    d_rho_fine, d_tau_fine, is_level2);
    }
    if (is_level2) {
      unfolder = std::make_unique<BlochUnfolderV7>(dev, *s.basis, full_basis, bz_sym);
      unfolder->unfold_psi(dev, b.nspin, b.nb, parent, psi_full_buf);
      unfolder->unfold_u(dev, b.nspin, b.nb, d_u, d_u_full_buf);
      eps_full = unfolder->unfold_vec(b.nspin, b.nb, eps);
      occ_full = unfolder->unfold_vec(b.nspin, b.nb, occ);
      dos_full = unfolder->unfold_vec(b.nspin, b.nb, dos_weight);
    }

    if (need_isdf) {
      // Keep cached Bloch-ISDF Fourier table strictly at LR cutoff (~4.05 + q_bz_max bohr^-1) and stream
      // higher MR reciprocal shells (~16.5 bohr^-1) directly into compact V_mr_q when mr_mode == 1.
      const Lattice sphere_lat_v7 = s.have_basis_cell ? Lattice(s.basis_cell) : full_basis.lattice();
      const Mat3 B = sphere_lat_v7.b();
      double q_bz_max = 0.0;
      for (int d = 0; d < 3; ++d) {
        const Vec3 brow{{B.m[d][0], B.m[d][1], B.m[d][2]}};
        q_bz_max += 0.5 * norm(brow);
      }
      const double pcut_lr_cache = opt.pcut_sigma * std::max(opt.omega_x, opt.omega_lo) + q_bz_max + 0.25;
      const bool build_mr_v = (opt.mr_mode == 1 && opt.omega_hi > opt.omega_lo + 1.0e-6);
      ArenaScope isdf_sc(ar);
      const c64* psi_full_0 = is_level2 ? psi_full_buf : (s.gamma_real ? s.expand_gamma(parent, b.nb) : parent);
      const double* eps_0_ptr = is_level2 ? eps_full.data() : eps.data();
      const double* occ_0_ptr = is_level2 ? occ_full.data() : occ.data();
      const double* dos_0_ptr = (smearing != Smearing::None) ? (is_level2 ? dos_full.data() : dos_weight.data()) : nullptr;
      const std::vector<int>* fixed_ptr = opt.fixed_isdf_idx.empty() ? nullptr : &opt.fixed_isdf_idx;
      isdf_obj = build_periodic_isdf_v7(s, psi_full_0, occ_0_ptr, d_rho_fine, mesh, opt.n_mu,
                                        pcut_lr_cache, build_mr_v, opt.omega_lo, opt.omega_hi, fixed_ptr,
                                        full_basis_ovr, full_wf_ovr, &bz_sym);

      // Residual-checked Bloch-ISDF rank adequacy check against exact-FFT q-points
      // (Yeh & Morales, JCTC 19, 6197 (2023), arXiv:2306.04880): escalate auto rank once if residual > 2%.
      bool do_rank_check = isdf_obj.built && (fixed_ptr == nullptr) &&
                           (opt.lr_mode == 1 || opt.use_isdf_pi == 1 || opt.sex_mode > 0);
      if (const char* env_rc = std::getenv("LOUPDFT_V7_RANK_CHECK")) {
        if (std::atoi(env_rc) == 0) do_rank_check = false;
      }
      if (do_rank_check) {
        constexpr double kRankTol = 2.0e-2;
        isdf_rank_rel_err = check_isdf_rank_residual_v7(
            s, isdf_obj, psi_full_0, nullptr, eps_0_ptr, occ_0_ptr, dos_0_ptr,
            mesh, opt.omega_lo, opt.pcut_sigma, opt.ncore, full_basis_ovr, full_wf_ovr);
        if (isdf_rank_rel_err <= kRankTol) {
          isdf_rank_status = 1;  // ok
        } else if (opt.n_mu == 0 && isdf_obj.nmu < 840) {
          const int nmu_esc = std::min(840, std::max(isdf_obj.nmu + 40, (isdf_obj.nmu * 3) / 2));
          isdf_obj = build_periodic_isdf_v7(s, psi_full_0, occ_0_ptr, d_rho_fine, mesh, nmu_esc,
                                            pcut_lr_cache, build_mr_v, opt.omega_lo, opt.omega_hi, nullptr,
                                            full_basis_ovr, full_wf_ovr, &bz_sym);
          isdf_rank_rel_err = check_isdf_rank_residual_v7(
              s, isdf_obj, psi_full_0, nullptr, eps_0_ptr, occ_0_ptr, dos_0_ptr,
              mesh, opt.omega_lo, opt.pcut_sigma, opt.ncore, full_basis_ovr, full_wf_ovr);
          isdf_rank_status = (isdf_rank_rel_err <= kRankTol) ? 2 : 3;  // 2=escalated, 3=warning
        } else {
          isdf_rank_status = 3;  // warning (user-pinned n_mu or hit cap)
        }
      }
    }

    // Allocate hpsi AFTER build_periodic_isdf_v7 so peak ISDF build VRAM doesn't overlap hpsi!
    c64* hpsi = ar.alloc<c64>(len);

    // -------------------------------------------------------------------------
    // Step 1: SEX-1shot (sex_mode == 1, default) or iterated SEX-SCF (sex_mode == 2)
    // -------------------------------------------------------------------------
    if (opt.sex_mode > 0) {
      int n_sex_max = opt.max_sex_iter;
      if (opt.sex_mode == 1) {
        n_sex_max = 1;
      } else if (n_sex_max < 1) {
        n_sex_max = 5;
      }

      std::vector<c64> W_sex_q;
      auto build_static_w = [&](bool first_iter) {
        ScopedTimer t_w(dev, "v7: sex_build_w");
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
        wopt.full_basis_override = full_basis_ovr;
        wopt.full_wfft_override = full_wf_ovr;
        wopt.bz_sym = &bz_sym;
        const double* vt_ptr = first_iter ? s.scf_driver->vtau() : d_vtau_sex;
        std::vector<c64> vel_stat;
        if (is_level2 && (opt.include_head_wings || smearing != Smearing::None)) {
          vel_stat = build_v7_velocity_ibz_unfolded(s, psi, vt_ptr, !first_iter, bz_sym);
          wopt.precomputed_vel = &vel_stat;
        }
        const c64* psi_w_in = is_level2 ? psi_full_buf : psi;
        const c64* du_w_in = first_iter ? nullptr : (is_level2 ? d_u_full_buf : d_u);
        const double* eps_w_in = is_level2 ? eps_full.data() : eps.data();
        const double* occ_w_in = is_level2 ? occ_full.data() : occ.data();
        const double* dos_w_in = (smearing != Smearing::None) ? (is_level2 ? dos_full.data() : dos_weight.data()) : nullptr;
        const auto sr = periodic_dyson_v7(s, &isdf_obj, psi_w_in, du_w_in,
                                          eps_w_in, occ_w_in, dos_w_in,
                                          d_rho_fine, d_grad_fine, d_tau_fine, vt_ptr, mesh, wopt);
        // Damped W-refresh (beta_W = 0.5) on iterated SEX-SCF updates prevents discontinuous screening
        // jumps on narrow-gap/metallic cathodes (e.g. CoO2, LiMn2O4) while leaving it=0 (SEX-1shot) untouched.
        if (!first_iter && W_sex_q.size() == sr.W_isdf_q.size()) {
          constexpr double kBetaW = 0.5;
          for (std::size_t i = 0; i < W_sex_q.size(); ++i) {
            W_sex_q[i] = W_sex_q[i] * (1.0 - kBetaW) + sr.W_isdf_q[i] * kBetaW;
          }
        } else {
          W_sex_q = sr.W_isdf_q;
        }
        w_lr_00_ratio = sr.w_lr_00_ratio;
        eps_inf_rpa_sex = sr.eps_inf_rpa;
        eps_inf_px_sex = sr.eps_inf_px;
        omega_p2_sex = sr.omega_p_sq;
        k_tf2_sex = sr.k_tf2;
        ++n_w_updates;
      };

      ArenaScope sex_sc(ar);
      c64* y = ar.alloc<c64>(fsize);
      c64* fq_cur = ar.alloc<c64>(fsize);
      c64* f_eig = (opt.sex_mode == 2) ? ar.alloc<c64>(fsize) : nullptr;
      c64* fq_prev = (opt.sex_mode == 2) ? ar.alloc<c64>(fsize) : nullptr;
      bool have_fq_prev = false;
      c64* kw_q = ar.alloc<c64>(fsize);
      double* d_eps = ar.alloc<double>(static_cast<i64>(b.nks) * b.nb);
      std::unique_ptr<GksPulay> pulay;
      if (opt.sex_mode == 2) pulay = std::make_unique<GksPulay>(ar, fsize);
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
        // Fixed, iteration-cap-independent W-refresh schedule (it = 0, 2, 4) so
        // comparing max_sex_iter=5 vs larger caps runs identical trajectories up to step 5.
        if (it == 0 || (opt.sex_mode == 2 && (it == 2 || it == 4))) {
          if (it > 0 && pulay) pulay->reset();
          build_static_w(it == 0);
        }

        // 1. Local mGGA (H_core + V_H + (1-a_sr)*V_x^SR(omega_x) + V_c^SR) + exact GPU a_sr * K_SR(omega_x)
        V7LocalEnergy eloc{};
        {
          ScopedTimer t_sl(dev, "v7: sex_local");
          eloc = local.apply(psi, b.nb, d_weights, sex_lopt, hpsi, d_rho_fine, d_grad_fine, d_tau_fine);
        }
        dev.copy(d_vtau_sex, local.vtau(), static_cast<std::size_t>(b.nspin) * nfft_wave * sizeof(double));

        V7ExxEval eexx{};
        bool used_mat_exx = false;
        {
          ScopedTimer t_sx(dev, "v7: sex_exx");
          const c64* psi_exx_in = is_level2 ? psi_full_buf : psi;
          const auto& occ_exx_in = is_level2 ? occ_full : occ;
          const std::vector<int>* ka_sub_sex = is_level2 ? &bz_sym.k_ibz_rep : nullptr;
          const std::vector<double>* ka_w_sex = is_level2 ? &bz_sym.k_ibz_weight : nullptr;
          eexx = add_exact_exchange_mat_v7(s, full_basis, full_wf_exx, b.nspin, b.nb, mesh,
                                           psi_exx_in, occ_exx_in, opt.omega_x, 0.0, opt.a_sr,
                                           kw_q, used_mat_exx, /*force_mat=*/is_level2,
                                           ka_sub_sex, ka_w_sex, /*force_fp64=*/!opt.fixed_isdf_idx.empty());
          if (!used_mat_exx) {
            eexx = add_exact_exchange_v7(s, b, mesh, psi, occ, opt.omega_x, 0.0, opt.a_sr, hpsi);
          }
        }

        // 2. Project local (+ SR-EXX if hpsi path) into parent band basis: F_loc_Q = (parent^H * hpsi) * U^H
        b.project(dev, parent, hpsi, y);
        if (it == 0) {
          dev.copy(fq_cur, y, static_cast<std::size_t>(fsize) * sizeof(c64));
          if (used_mat_exx) {
            parallel_for(dev, fsize, [=] __device__(i64 i) { fq_cur[i] += kw_q[i]; });
          }
        } else {
          gemm_batched(dev, 'N', 'C', b.nb, b.nb, b.nb, c64{1.0, 0.0},
                       y, b.nb, b.sf, d_u, b.nb, b.sf, c64{0.0, 0.0}, fq_cur, b.nb, b.sf, b.nks);
          if (used_mat_exx) {
            // Since psi = parent * U, parent^H K psi U^H = U (psi^H K psi) U^H = U * kw_q * U^H!
            gemm_batched(dev, 'N', 'N', b.nb, b.nb, b.nb, c64{1.0, 0.0},
                         d_u, b.nb, b.sf, kw_q, b.nb, b.sf, c64{0.0, 0.0}, y, b.nb, b.sf, b.nks);
            gemm_batched(dev, 'N', 'C', b.nb, b.nb, b.nb, c64{1.0, 0.0},
                         y, b.nb, b.sf, d_u, b.nb, b.sf, c64{1.0, 0.0}, fq_cur, b.nb, b.sf, b.nks);
          }
        }

        // 3. Add Bloch-ISDF static screened exchange K[W_0] in parent band basis
        double e_x_w = 0.0;
        {
          ScopedTimer t_sw(dev, "v7: sex_isdf_exx");
          const c64* du_isdf_in = (it == 0) ? nullptr : (is_level2 ? d_u_full_buf : d_u);
          const double* occ_isdf_in = is_level2 ? occ_full.data() : occ.data();
          const std::vector<int>* ka_sub_isdf = is_level2 ? &bz_sym.k_ibz_rep : nullptr;
          const std::vector<double>* ka_w_isdf = is_level2 ? &bz_sym.k_ibz_weight : nullptr;
          e_x_w = apply_isdf_exchange_v7(s, isdf_obj, W_sex_q, du_isdf_in, occ_isdf_in, kw_q,
                                         full_basis_ovr, ka_sub_isdf, ka_w_isdf);
        }
        if (b.real) {
          parallel_for(dev, fsize, [=] __device__(i64 i) { kw_q[i].im = 0.0; });
        }
        parallel_for(dev, fsize, [=] __device__(i64 i) { fq_cur[i] += kw_q[i]; });
        symmetrize_hermitian(dev, b.nks, b.nb, fq_cur);

        const double e_sex_it = eloc.e_one + eloc.e_hartree + eloc.e_ewald +
                                opt.a_sr * eexx.e_x_sr + (1.0 - opt.a_sr) * eloc.e_x_sr_semilocal +
                                eloc.e_c_sr_semilocal + e_x_w + smearing_term;
        ++sex_iters_done;

        auto sync_level2_state = [&] {
          if (!is_level2) return;
          unfolder->unfold_psi(dev, b.nspin, b.nb, psi, psi_full_buf);
          unfolder->unfold_u(dev, b.nspin, b.nb, d_u, d_u_full_buf);
          eps_full = unfolder->unfold_vec(b.nspin, b.nb, eps);
          occ_full = unfolder->unfold_vec(b.nspin, b.nb, occ);
          dos_full = unfolder->unfold_vec(b.nspin, b.nb, dos_weight);
        };

        // Fast exact SEX-1shot exit: diagonalize F_Q directly, rotate psi = parent * U_1shot, done!
        if (opt.sex_mode == 1) {
          sex_commutator_norm = fock_commutator_norm(dev, b.nks, b.nb, fq_cur, occ, g_s, h_f);
          sex_delta_e = 0.0;
          sex_status = 1;       // oneshot_complete
          sex_stop_reason = 1;  // oneshot_complete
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
          sync_level2_state();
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
        sex_commutator_norm = res_it;
        sex_delta_e = de_it;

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

        const bool sex_conv = (it > 0) && (std::abs(de_it) <= opt.etol) && (res_it <= opt.gtol);
        if (sex_conv || it == n_sex_max - 1) {
          sex_status = sex_conv ? 2 : 3;       // 2=converged, 3=max_iter_reached
          sex_stop_reason = sex_conv ? 2 : 3;  // 2=tolerance_met, 3=max_iter_reached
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
          sync_level2_state();
          break;
        }
        prev_e = e_sex_it;

        // Pulay DIIS on F_Q (Pulay, JCC 3, 556 (1982)) with damped mixing & adaptive Saunders-Hillier
        // virtual level shift (Saunders & Hillier, IJQC 7, 699 (1973)) for narrow-gap/metallic SEX-SCF.
        c64* fq_hist = pulay->value();
        c64* err_hist = pulay->error();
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
        // Compute current density projector P_Q = U diag(f) U^H in y BEFORE pulay->mix overwrites d_u!
        const bool want_lshift = (res_it > 1.0e-3) &&
                                 (smearing != Smearing::None || de_it > 1.0e-6 || res_it > 2.0e-2);
        const double lshift = want_lshift
            ? std::clamp(1.5 * res_it + (de_it > 1.0e-6 ? 0.05 : 0.0), 0.0, 0.15)
            : 0.0;
        if (lshift > 0.0) {
          parallel_for(dev, fsize, [=] __device__(i64 i) {
            const i64 ks = i / b.sf, col = (i % b.sf) / b.nb;
            yf[i] = d_u[i] * d_focc[ks * b.nb + col];
          });
          gemm_batched(dev, 'N', 'C', b.nb, b.nb, b.nb, c64{1.0, 0.0},
                       yf, b.nb, b.sf, d_u, b.nb, b.sf, c64{0.0, 0.0}, y, b.nb, b.sf, b.nks);
        }
        pulay->mix(dev, d_u);
        if (have_fq_prev) {
          double alpha_mix = 1.0;
          if (de_it > 1.0e-6 || res_it > 5.0e-2) {
            alpha_mix = 0.35;
          } else if (res_it > 5.0e-3) {
            alpha_mix = 0.60;
          }
          if (alpha_mix < 1.0) {
            const double om_a = 1.0 - alpha_mix;
            parallel_for(dev, fsize, [=] __device__(i64 i) {
              d_u[i] = d_u[i] * alpha_mix + fq_prev[i] * om_a;
            });
          }
        }
        symmetrize_hermitian(dev, b.nks, b.nb, d_u);
        dev.copy(fq_prev, d_u, static_cast<std::size_t>(fsize) * sizeof(c64));
        have_fq_prev = true;
        if (lshift > 0.0) {
          parallel_for(dev, fsize, [=] __device__(i64 i) {
            const i64 loc = i % b.sf;
            const i64 r = loc % b.nb, c = loc / b.nb;
            d_u[i].re += lshift * ((r == c ? 1.0 : 0.0) - y[i].re);
            d_u[i].im -= lshift * y[i].im;
          });
          symmetrize_hermitian(dev, b.nks, b.nb, d_u);
        }
        heev_batched(dev, d_u, b.nb, d_eps, b.nks, b.real);
        if (lshift > 0.0 && smearing != Smearing::None) {
          // Evaluate exact unshifted Rayleigh diagonal Re(U^H F_mix U)_bb so smearing sees zero fake gap!
          gemm_batched(dev, 'N', 'N', b.nb, b.nb, b.nb, c64{1.0, 0.0},
                       fq_prev, b.nb, b.sf, d_u, b.nb, b.sf, c64{0.0, 0.0}, y, b.nb, b.sf, b.nks);
          const i64 ntot_b = static_cast<i64>(b.nks) * b.nb;
          parallel_for(dev, ntot_b, [=] __device__(i64 idx) {
            const i64 ks = idx / b.nb, col = idx % b.nb;
            const c64* ucol = d_u + ks * b.sf + col * b.nb;
            const c64* ycol = y + ks * b.sf + col * b.nb;
            double acc = 0.0;
            for (int r = 0; r < b.nb; ++r) acc += ucol[r].re * ycol[r].re + ucol[r].im * ycol[r].im;
            d_eps[idx] = acc;
          });
        }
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
        sync_level2_state();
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

    {
      ScopedTimer t_tl(dev, "v7: tgt_local");
      loc_tgt = local.apply(psi, b.nb, d_weights, tgt_lopt, hpsi, d_rho_fine, d_grad_fine, d_tau_fine);
    }

    // Re-verify Level-1 IBZ symmetry on the rotated SEX orbitals/density before target EXX & dynamic Dyson!
    // Use post_sex_isdf=true tolerance (2e-4 Ha / 1e-4 rel rho) to accommodate O(1e-5) K-means ISDF
    // rotational anisotropy while still rejecting any genuine symmetry breaking (JT / AFM / displaced atoms).
    if (!is_level2 && opt.sex_mode > 0 && bz_sym.active) {
      bz_sym = build_v7_bz_symmetry(s, full_basis, mesh, eps.data(), occ.data(),
                                    smearing != Smearing::None ? dos_weight.data() : nullptr,
                                    d_rho_fine, d_tau_fine, false, /*post_sex_isdf=*/true);
    }

    {
      ArenaScope rse_sc(ar);
      // Level-2 (symmetry=True) unfolds exact symmetric orbitals from IBZ, and frozen/star-ISDF Level-1
      // preserves exact k-star parity; non-star K-means ISDF SEX-1shot in Level-1 evaluates full-BZ EXX
      // so FAST_EXX 1 vs 0 matches to < 1e-12 Ha while Dyson still uses IBZ q-folding.
      const bool use_ibz_tgt = is_level2 || (bz_sym.active && bz_sym.nk_ibz < nk_full &&
                                             (opt.sex_mode == 0 || isdf_obj.star_symmetrized));
      const int nk_tgt = use_ibz_tgt ? bz_sym.nk_ibz : b.nk;
      const i64 fsize_tgt = static_cast<i64>(b.nspin) * nk_tgt * b.sf;
      c64* f_tgt = ar.alloc<c64>(fsize);
      c64* k_tgt = ar.alloc<c64>(fsize_tgt);
      bool used_mat_tgt = false;
      {
        ScopedTimer t_tx(dev, "v7: tgt_exx");
        const c64* psi_exx_in = is_level2 ? psi_full_buf : psi;
        const auto& occ_exx_in = is_level2 ? occ_full : occ;
        const std::vector<int>* ka_sub_tgt = use_ibz_tgt ? &bz_sym.k_ibz_rep : nullptr;
        const std::vector<double>* ka_w_tgt = use_ibz_tgt ? &bz_sym.k_ibz_weight : nullptr;
        exx_tgt = add_exact_exchange_mat_v7(s, full_basis, full_wf_exx, b.nspin, b.nb, mesh,
                                            psi_exx_in, occ_exx_in, opt.omega_lo, 1.0, opt.a_sr,
                                            k_tgt, used_mat_tgt, /*force_mat=*/is_level2,
                                            ka_sub_tgt, ka_w_tgt, /*force_fp64=*/!opt.fixed_isdf_idx.empty());
        if (!used_mat_tgt) {
          exx_tgt = add_exact_exchange_v7(s, b, mesh, psi, occ, opt.omega_lo, 1.0, opt.a_sr, hpsi);
        }
      }
      {
        ScopedTimer t_rse(dev, "v7: rse");
        b.project(dev, psi, hpsi, f_tgt);
        if (used_mat_tgt && use_ibz_tgt && !is_level2) {
          // Level-1 IBZ: gather local F_tgt at the nk_ibz representatives, add IBZ K_tgt, evaluate weighted rSE!
          c64* f_ibz = ar.alloc<c64>(fsize_tgt);
          std::vector<double> occ_ibz(static_cast<std::size_t>(b.nspin) * nk_tgt * b.nb);
          for (int sp = 0; sp < b.nspin; ++sp) {
            for (int ki = 0; ki < nk_tgt; ++ki) {
              const int kr = bz_sym.k_ibz_rep[ki];
              dev.copy(f_ibz + static_cast<i64>(sp * nk_tgt + ki) * b.sf,
                       f_tgt + static_cast<i64>(sp * b.nk + kr) * b.sf,
                       static_cast<std::size_t>(b.sf) * sizeof(c64));
              for (int j = 0; j < b.nb; ++j)
                occ_ibz[(static_cast<std::size_t>(sp * nk_tgt + ki)) * b.nb + j] =
                    occ[(static_cast<std::size_t>(sp * b.nk + kr)) * b.nb + j];
            }
          }
          parallel_for(dev, fsize_tgt, [=] __device__(i64 i) { f_ibz[i] += k_tgt[i]; });
          symmetrize_hermitian(dev, b.nspin * nk_tgt, b.nb, f_ibz);
          e_c_rse = compute_rse_singles_v7(dev, bz_sym.k_ibz_weight, b.nspin, nk_tgt, b.nb, b.real,
                                           f_ibz, occ_ibz, opt.rse_mode);
        } else {
          if (used_mat_tgt) {
            parallel_for(dev, fsize, [=] __device__(i64 i) { f_tgt[i] += k_tgt[i]; });
          }
          symmetrize_hermitian(dev, b.nks, b.nb, f_tgt);
          e_c_rse = compute_rse_singles_v7(dev, s.basis->kweight(), b.nspin, b.nk, b.nb, b.real,
                                           f_tgt, occ, opt.rse_mode);
        }
      }
    }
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
  dopt.full_basis_override = full_basis_ovr;
  dopt.full_wfft_override = full_wf_ovr;
  dopt.bz_sym = &bz_sym;

  const double* dyn_vtau = (opt.sex_mode > 0) ? d_vtau_sex : s.scf_driver->vtau();
  std::vector<c64> vel_dyn;
  if (is_level2 && (opt.include_head_wings || smearing != Smearing::None)) {
    vel_dyn = build_v7_velocity_ibz_unfolded(s, psi, dyn_vtau, opt.sex_mode > 0, bz_sym);
    dopt.precomputed_vel = &vel_dyn;
  }
  PeriodicDysonV7Result dyn{};
  {
    ScopedTimer t_dyn(dev, "v7: dyson_total");
    const c64* psi_d_in = is_level2 ? psi_full_buf : psi;
    const c64* du_d_in = (opt.sex_mode > 0) ? (is_level2 ? d_u_full_buf : d_u) : nullptr;
    const double* eps_d_in = is_level2 ? eps_full.data() : eps.data();
    const double* occ_d_in = is_level2 ? occ_full.data() : occ.data();
    const double* dos_d_in = (smearing != Smearing::None) ? (is_level2 ? dos_full.data() : dos_weight.data()) : nullptr;
    dyn = periodic_dyson_v7(s, isdf_obj.built ? &isdf_obj : nullptr,
                            psi_d_in, du_d_in, eps_d_in, occ_d_in, dos_d_in,
                            d_rho_fine, d_grad_fine, d_tau_fine, dyn_vtau, mesh, dopt);
  }

  // Exact analytical O(1/V_super) LR-EXX q -> 0 quadrupole finite-size correction
  double e_x_lr_quad = 0.0;
  if (opt.include_head_wings && opt.omega_lo > 0.0) {
    const auto chi_q = exchange_quadrupole_zero_mode(s.lat, mesh, opt.omega_lo);
    for (int a = 0; a < 3; ++a)
      for (int c = 0; c < 3; ++c) e_x_lr_quad += 0.5 * dyn.qmetric[a][c] * chi_q[a][c];
  }

  const double quad_applied = opt.include_exx_quadrupole ? e_x_lr_quad : 0.0;
  const double e_x_lr_tot = exx_tgt.e_x_lr + quad_applied;
  const double e_x_sr_out = (std::abs(opt.a_sr) > 1.0e-14) ? exx_tgt.e_x_sr : 0.0;
  const double e_base = loc_tgt.e_one + loc_tgt.e_hartree + loc_tgt.e_ewald +
                        e_x_lr_tot + opt.a_sr * e_x_sr_out +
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
  const int flags_used = (dyn.is_metal ? 1 : 0) | (dyn.used_isdf_pi ? 2 : 0) | (parent_converged ? 4 : 0);

  TenXcV7Result out{
      {loc_tgt.e_one, loc_tgt.e_hartree, loc_tgt.e_ewald,
       e_x_lr_tot, e_x_sr_out, loc_tgt.e_x_sr_semilocal, loc_tgt.e_c_sr_semilocal,
       smearing_term, e_base, e_c_rse,
       dyn.e_c_drpa_body, dyn.e_c_drpa_hw, dyn.e_c_drpa_total,
       dyn.e_c_dyson_body, dyn.e_c_dyson_hw, dyn.e_c_dyson_total,
       dyn.e_c_mr_ring, e_tot,
       gap_r2scan, gap_sex_1shot, gap,
       eps_rpa_out[0], eps_rpa_out[1], eps_rpa_out[2],
       eps_px_out[0], eps_px_out[1], eps_px_out[2],
       wp2_out[0], wp2_out[1], wp2_out[2],
       w_lr_00_ratio, e_x_lr_quad, k_tf2_out, mag_sex,
       sex_commutator_norm, sex_delta_e, isdf_rank_rel_err},
      {sex_iters_done, nk_full, b.nb, b.nspin, opt.ncore,
       dyn.nq, dyn.ng_lr_max, dyn.nomega, isdf_obj.nmu, flags_used,
       n_w_updates, sex_status, sex_stop_reason, isdf_rank_status},
      isdf_obj.built ? isdf_obj.idx_mu : std::vector<int>{},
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
    opt.polish_bands = (flags & 8) != 0;
    const auto r = ldft::periodic_tenxc_v7(s->sys, opt);
    std::copy(r.values.begin(), r.values.end(), values);
    std::copy(r.counts.begin(), r.counts.end(), counts);
  });
}

// Zero-ABI-break extended entry point supporting pinned Bloch-ISDF grid anchor indices (`fixed_idx`)
// and returning the chosen anchor indices (`out_idx_buf`) for smooth fixed-anchor geometry/FD trajectories.
extern "C" int ldft_system_tenxc_v7_fixed_isdf(ldft_system* s, int sex_mode, int lr_mode, int mr_mode, int rse_mode,
                                               int ncore, int max_sex_iter, double etol, double gtol,
                                               double omega_x, double omega_lo, double omega_hi,
                                               double a_sr, double alpha_mr, double c_s, double vtau_floor,
                                               int nomega, double pcut_sigma, int n_mu, int use_isdf_pi, int flags,
                                               int n_fixed_idx, const int* fixed_idx,
                                               int* out_idx_buf, int out_idx_cap,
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
    opt.polish_bands = (flags & 8) != 0;
    if (n_fixed_idx > 0) {
      LDFT_REQUIRE(fixed_idx != nullptr, "TenXC v7: fixed_idx is null with n_fixed_idx > 0");
      opt.fixed_isdf_idx.assign(fixed_idx, fixed_idx + n_fixed_idx);
    }
    const auto r = ldft::periodic_tenxc_v7(s->sys, opt);
    std::copy(r.values.begin(), r.values.end(), values);
    std::copy(r.counts.begin(), r.counts.end(), counts);
    if (out_idx_buf && out_idx_cap > 0) {
      const int ncopy = std::min(out_idx_cap, static_cast<int>(r.isdf_idx.size()));
      for (int i = 0; i < ncopy; ++i) out_idx_buf[i] = r.isdf_idx[i];
    }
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
