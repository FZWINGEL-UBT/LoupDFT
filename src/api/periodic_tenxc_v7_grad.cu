// Layer 5 (api): Exact analytic nuclear forces and Cauchy stress tensor for Periodic Plane-Wave
// TenXC v7 on insulating periodic cells (both closed-shell nspin=1 and spin-polarized nspin=2)
// via reverse-mode adjoint differentiation and Kohn-Sham Sternheimer DFPT Z-vector relaxation.
//
// References:
//   - Baroni, de Gironcoli, Dal Corso & Giannozzi, Rev. Mod. Phys. 73, 515 (2001) (DFPT / Sternheimer)
//   - Burow, Bates, Furche & Eshuis, J. Chem. Theory Comput. 10, 180 (2014) (RPA analytic gradients)
//   - Broqvist, Alkauskas & Pasquarello, Phys. Rev. B 80, 085114 (2009) (EXX zero-mode strain)
//   - Carrier, Rohra & Gorling, PRB 75, 205126 (2007); Sundararaman & Arias, PRB 87, 165122 (2013)
//   - Gajdos et al., PRB 73, 045112 (2006); Harl & Kresse, PRB 81, 115126 (2010) (q->0 optical response)
//   - Petersilka, Gossmann & Gross, PRL 76, 1212 (1996); Olsen & Thygesen, PRB 86, 081103(R) (2012)
//   - Ren, Rinke, Scuseria & Scheffler, PRB 88, 035120 (2013) (resummed rSE singles)
//   - Iikura, Tsuneda, Yanai & Hirao, JCP 115, 3540 (2001); Furness et al., JPCL 11, 8208 (2020)
#include "api/periodic_tenxc_v7_grad.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "api/guard.hpp"
#include "api/system.hpp"
#include "api/system_exx.hpp"
#include "core/arena.hpp"
#include "core/constants.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "derived/periodic_dyson_v7.hpp"
#include "derived/periodic_rpa_gspace.hpp"
#include "loupdft.h"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/isdf_solver.hpp"
#include "numerics/radial_table.hpp"
#include "numerics/special.hpp"
#include "operators/density.hpp"
#include "operators/ewald.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/periodic_exchange.hpp"
#include "operators/xc_grid.hpp"
#include "operators/xc_sr.hpp"

struct ldft_system {
  ldft::System sys;
};

namespace ldft {
namespace {

using Index = std::array<int, 3>;

constexpr int kRow6[6] = {0, 1, 2, 1, 0, 0};
constexpr int kCol6[6] = {0, 1, 2, 2, 2, 1};
constexpr double kDegTolGrad = 1.0e-3;

struct LebedevDirG {
  double x, y, z, w;
};

// 13 inversion-unique directions of the 26-point octahedral Lebedev rule (matches periodic_dyson_v7.cu).
constexpr std::array<LebedevDirG, 13> kLebedev26G = {{
    {1.0, 0.0, 0.0, 2.0 / 21.0},
    {0.0, 1.0, 0.0, 2.0 / 21.0},
    {0.0, 0.0, 1.0, 2.0 / 21.0},
    {0.70710678118654752, 0.70710678118654752, 0.0, 8.0 / 105.0},
    {0.70710678118654752, -0.70710678118654752, 0.0, 8.0 / 105.0},
    {0.70710678118654752, 0.0, 0.70710678118654752, 8.0 / 105.0},
    {0.70710678118654752, 0.0, -0.70710678118654752, 8.0 / 105.0},
    {0.0, 0.70710678118654752, 0.70710678118654752, 8.0 / 105.0},
    {0.0, 0.70710678118654752, -0.70710678118654752, 8.0 / 105.0},
    {0.57735026918962576, 0.57735026918962576, 0.57735026918962576, 9.0 / 140.0},
    {0.57735026918962576, 0.57735026918962576, -0.57735026918962576, 9.0 / 140.0},
    {0.57735026918962576, -0.57735026918962576, 0.57735026918962576, 9.0 / 140.0},
    {0.57735026918962576, -0.57735026918962576, -0.57735026918962576, 9.0 / 140.0},
}};

inline int wrap_mod(int v, int n) {
  int r = v % n;
  return r < 0 ? r + n : r;
}

inline int shifted_code(const Index& k, const Index& q, int sgn, const Index& mesh) {
  int code = 0;
  for (int d = 0; d < 3; ++d) code = code * mesh[d] + wrap_mod(k[d] + sgn * q[d], mesh[d]);
  return code;
}

inline Mat3 mat3_from6(const double v[6], double scale) {
  Mat3 m{};
  for (int c = 0; c < 6; ++c) m.m[kRow6[c]][kCol6[c]] = m.m[kCol6[c]][kRow6[c]] = v[c] * scale;
  return m;
}

inline void add_mat3_to6(const Mat3& m, double scale, double out6[6]) {
  for (int c = 0; c < 6; ++c) out6[c] += 0.5 * (m.m[kRow6[c]][kCol6[c]] + m.m[kCol6[c]][kRow6[c]]) * scale;
}

LDFT_HD inline double dyson_f_pos_g(double x) {
  if (x <= 0.0) return 0.0;
  if (x < 1.0e-4) return x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x)));
  return 1.0 - log1p(x) / x;
}

LDFT_HD inline double dyson_df_pos_g(double x) {
  if (x <= 0.0) return 0.0;
  if (x < 1.0e-4) return 0.5 - x * (2.0 / 3.0 - x * (0.75 - x * (0.8 - (5.0 / 6.0) * x)));
  return log1p(x) / (x * x) - 1.0 / (x * (1.0 + x));
}

LDFT_HD inline double dyson_f_signed_g(double x) {
  if (x <= -0.999999) x = -0.999999;
  if (fabs(x) < 1.0e-4) return x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x)));
  return 1.0 - log1p(x) / x;
}

LDFT_HD inline double dyson_df_signed_g(double x) {
  if (x <= -0.999999) return 0.0;
  if (fabs(x) < 1.0e-4) return 0.5 - x * (2.0 / 3.0 - x * (0.75 - x * (0.8 - (5.0 / 6.0) * x)));
  return log1p(x) / (x * x) - 1.0 / (x * (1.0 + x));
}

inline void make_freq_quadrature_g(int n, double omega0, std::vector<double>& omegas, std::vector<double>& weights) {
  omegas.resize(n);
  weights.resize(n);
  for (int i = 0; i < (n + 1) / 2; ++i) {
    double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
    double pp = 0.0;
    for (int it = 0; it < 60; ++it) {
      double p1 = 1.0, p2 = 0.0;
      for (int j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1.0);
      const double dz = p1 / pp;
      z -= dz;
      if (std::abs(dz) <= 1.0e-15) break;
    }
    const double w = 2.0 / ((1.0 - z * z) * pp * pp);
    const double t_lo = -z, t_hi = z;
    omegas[i] = omega0 * (1.0 + t_lo) / (1.0 - t_lo);
    weights[i] = (w / kTwoPi) * 2.0 * omega0 / ((1.0 - t_lo) * (1.0 - t_lo));
    const int j = n - 1 - i;
    omegas[j] = omega0 * (1.0 + t_hi) / (1.0 - t_hi);
    weights[j] = (w / kTwoPi) * 2.0 * omega0 / ((1.0 - t_hi) * (1.0 - t_hi));
  }
}

void build_kmesh_tables_g(const PwBasis& basis, const Index& mesh,
                          std::vector<Index>& kpos, std::vector<int>& kslot, std::vector<int>& neg_q) {
  const int nk = basis.nk();
  kpos.assign(nk, Index{0, 0, 0});
  kslot.assign(nk, 0);
  neg_q.assign(nk, 0);
  const auto& kf = basis.kfrac();
  for (int k = 0; k < nk; ++k) {
    for (int d = 0; d < 3; ++d) {
      const int step = static_cast<int>(std::llround((kf[k][d] - kf[0][d]) * mesh[d]));
      kpos[k][d] = wrap_mod(step, mesh[d]);
    }
    const int code = (kpos[k][0] * mesh[1] + kpos[k][1]) * mesh[2] + kpos[k][2];
    kslot[code] = k;
  }
  for (int q = 0; q < nk; ++q) {
    const int c0 = wrap_mod(-kpos[q][0], mesh[0]);
    const int c1 = wrap_mod(-kpos[q][1], mesh[1]);
    const int c2 = wrap_mod(-kpos[q][2], mesh[2]);
    neg_q[q] = kslot[(c0 * mesh[1] + c1) * mesh[2] + c2];
  }
}

void sym_herm(Device& dev, c64* d_a, int n, int batch = 1) {
  if (n <= 0 || batch <= 0) return;
  const i64 n64 = n, nn = n64 * n64;
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 idx) {
    const i64 b = idx / nn;
    const i64 loc = idx - b * nn;
    const i64 r = loc % n64, c = loc / n64;
    if (r < c) {
      const i64 j = b * nn + c + r * n64;
      const c64 v = (d_a[idx] + conj(d_a[j])) * 0.5;
      d_a[idx] = v;
      d_a[j] = conj(v);
    } else if (r == c) {
      d_a[idx] = c64{d_a[idx].re, 0.0};
    }
  });
}

class OnHomeGpuGrad {
 public:
  explicit OnHomeGpuGrad(const System& sys) {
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
  ~OnHomeGpuGrad() {
    if (set_) (void)gpuSetDevice(prev_);
  }
  OnHomeGpuGrad(const OnHomeGpuGrad&) = delete;
  OnHomeGpuGrad& operator=(const OnHomeGpuGrad&) = delete;

 private:
  int prev_ = 0;
  bool set_ = false;
};

// =============================================================================
// Section 1: Exact Range-Separated EXX Zero-Mode & General Bilinear Action/Strain
// =============================================================================

struct ZeroModeDeriv {
  double chi_lr = 0.0;
  double chi_sr = 0.0;
  double dchi_lr[6] = {};  // d chi_lr / d eps_c
  double dchi_sr[6] = {};  // d chi_sr / d eps_c
};

// Analytic strain derivatives of Broqvist-Alkauskas-Pasquarello zero modes
// (PRB 80, 085114 (2009), Eqs. 11-25) on the Born-von Karman supercell.
ZeroModeDeriv zero_mode_and_strain(const Lattice& cell, const Index& mesh, double omega) {
  ZeroModeDeriv out{};
  Mat3 a = cell.a();
  for (int i = 0; i < 3; ++i)
    for (double& x : a.m[i]) x *= mesh[i];
  const Lattice super(a);
  const double v = super.volume();
  const auto ew = Ewald::compute(super, {{{0.0, 0.0, 0.0}}}, {1.0});
  const double chi = -2.0 * ew.energy;
  double dchi[6] = {};
  // Ewald::compute returns sigma = -(1/V) dE/d eps => dE/d eps = -V sigma => d chi/d eps = +2 V sigma
  add_mat3_to6(ew.stress, 2.0 * v, dchi);

  if (omega == 0.0) {
    out.chi_lr = 0.0;
    out.chi_sr = chi;
    for (int c = 0; c < 6; ++c) out.dchi_sr[c] = dchi[c];
    return out;
  }

  const bool reciprocal = omega <= std::sqrt(kPi) / std::cbrt(v);
  const double cutoff = reciprocal ? 14.0 * omega : 7.0 / omega;
  const Mat3& vectors = reciprocal ? super.b() : super.a();
  const Mat3& dual = reciprocal ? super.a() : super.b();
  int limit[3];
  for (int i = 0; i < 3; ++i) {
    const Vec3 row{{dual.m[i][0], dual.m[i][1], dual.m[i][2]}};
    limit[i] = static_cast<int>(std::ceil(norm(row) * cutoff / kTwoPi));
  }
  const double cutoff2 = cutoff * cutoff;
  const double inv_4w2 = 0.25 / (omega * omega);
  const double inv_sqrt_pi = 1.0 / std::sqrt(kPi);

  double sum = 0.0;
  double dsum[6] = {};
  for (int i = -limit[0]; i <= limit[0]; ++i)
    for (int j = -limit[1]; j <= limit[1]; ++j)
      for (int k = -limit[2]; k <= limit[2]; ++k) {
        if (i == 0 && j == 0 && k == 0) continue;
        const Vec3 r = vecmat({{double(i), double(j), double(k)}}, vectors);
        const double r2 = dot(r, r);
        if (r2 > cutoff2) continue;
        if (reciprocal) {
          const double e = std::exp(-inv_4w2 * r2) / r2;
          sum += e;
          const double fac = 2.0 * e * (1.0 / r2 + inv_4w2);
          for (int c = 0; c < 6; ++c) {
            dsum[c] += (kRow6[c] == kCol6[c] ? -e : 0.0) + fac * r[kRow6[c]] * r[kCol6[c]];
          }
        } else {
          const double rn = std::sqrt(r2);
          const double wr = omega * rn;
          const double er = std::erfc(wr);
          sum += er / rn;
          // d/d eps_ab [erfc(w R)/R] = -(erfc(w R)/R^3 + (2w/sqrt(pi)) exp(-w^2 R^2)/R^2) R_a R_b
          const double df = -(er / (r2 * rn) + 2.0 * omega * inv_sqrt_pi * std::exp(-wr * wr) / r2);
          for (int c = 0; c < 6; ++c) dsum[c] += df * r[kRow6[c]] * r[kCol6[c]];
        }
      }

  if (reciprocal) {
    out.chi_lr = 2.0 * omega * inv_sqrt_pi - (kFourPi / v) * sum;
    out.chi_sr = chi - out.chi_lr;
    for (int c = 0; c < 6; ++c) {
      out.dchi_lr[c] = -(kFourPi / v) * dsum[c];
      out.dchi_sr[c] = dchi[c] - out.dchi_lr[c];
    }
  } else {
    const double g0 = kPi / (v * omega * omega);
    out.chi_sr = g0 - sum;
    out.chi_lr = chi - out.chi_sr;
    for (int c = 0; c < 6; ++c) {
      out.dchi_sr[c] = (kRow6[c] == kCol6[c] ? -g0 : 0.0) - dsum[c];
      out.dchi_lr[c] = dchi[c] - out.dchi_sr[c];
    }
  }
  return out;
}

// Compute exact range-separated EXX kernel {v_LR, v_SR} AND optionally its strain derivative
// dv_eff / d eps_c = -(delta_ab) v_eff + 2 p_a p_b (-dv_eff/d(p^2)) for v_eff = a_lr * v_LR + a_sr * v_SR.
void make_exx_kernel_and_strain(Device& dev, const PwBasis& basis, const ExchangeBounds& left,
                                const ExchangeBounds& right, int ka, int kb, double omega,
                                double a_lr, double a_sr, c64* d_ker, double* d_dker6) {
  const auto& dims = basis.fft_dims();
  const int nx = dims[0], ny = dims[1], nz = dims[2];
  const Mat3 b = basis.lattice().b();
  Vec3 q;
  ExchangeBounds bounds;
  for (int a = 0; a < 3; ++a) {
    q[a] = basis.kfrac()[kb][a] - basis.kfrac()[ka][a];
    bounds.lo[a] = right.lo[a] - left.hi[a];
    bounds.hi[a] = right.hi[a] - left.lo[a];
    LDFT_REQUIRE(bounds.hi[a] - bounds.lo[a] < dims[a], "TenXC v7 grad EXX: FFT grid aliases orbital differences");
  }
  const i64 nfft = static_cast<i64>(nx) * ny * nz;
  const double inv_4w2 = (omega > 0.0) ? (0.25 / (omega * omega)) : 0.0;
  parallel_for(dev, nfft, [=] __device__(i64 r) {
    const int d[3] = {nx, ny, nz};
    i64 idx = r;
    Vec3 gq;
    d_ker[r] = c64{0.0, 0.0};
    if (d_dker6) {
      for (int c = 0; c < 6; ++c) d_dker6[c * nfft + r] = 0.0;
    }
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
    double vlr = 0.0, vsr = bare;
    double neg_dvlr_dp2 = 0.0, neg_dvsr_dp2 = bare / p2;
    if (omega > 0.0) {
      const double x = inv_4w2 * p2;
      const double ex = exp(-x);
      vlr = bare * ex;
      vsr = -bare * expm1(-x);
      neg_dvlr_dp2 = vlr * (1.0 / p2 + inv_4w2);
      // (vsr/p2 - vlr/(4w^2)) = 4pi/(p2^2) * (1 - e^-x - x e^-x)
      if (x < 1.0e-4) {
        const double inv_w4 = inv_4w2 * inv_4w2;
        neg_dvsr_dp2 = kFourPi * inv_w4 * (0.5 - x * (1.0 / 3.0 - x * (0.125 - x / 30.0)));
      } else {
        neg_dvsr_dp2 = vsr / p2 - vlr * inv_4w2;
      }
    }
    d_ker[r] = c64{vlr, vsr};
    if (d_dker6) {
      const double veff = a_lr * vlr + a_sr * vsr;
      const double neg_dv = a_lr * neg_dvlr_dp2 + a_sr * neg_dvsr_dp2;
      const double pp[6] = {p[0] * p[0], p[1] * p[1], p[2] * p[2], p[1] * p[2], p[0] * p[2], p[0] * p[1]};
      for (int c = 0; c < 6; ++c) {
        d_dker6[c * nfft + r] = ((c < 3) ? -veff : 0.0) + 2.0 * pp[c] * neg_dv;
      }
    }
  });
}

// General bilinear exact-exchange evaluator in pure FP64 on the full complex sphere:
// Evaluates E = -sum_{ka, i < na} sum_{kb, j < nb_b} (1 / nk) * wA[ka, i] * wB[kb, j] *
//                 [ (1 / vol) sum_{G+q != 0} (a_lr v_LR + a_sr v_SR) |d_{ka i, kb j}(G)|^2
//                   + delta_{ka, kb} (a_lr chi_lr + a_sr chi_sr) |<psiA[ka,i] | psiB[ka,j]>|^2 ]
// Optional outputs:
//   - d_hA[nk][na][npw]: adds signed ket gradient -(1/nk) * wA_act * K_eff[psiB, wB] |psiA> (if non-null,
//                        where caller controls whether wA[ka,i] is baked in via scale_by_wA).
//   - dE_deps6[6]:       adds exact explicit strain derivative dE / d eps_c (if non-null).
//   - out_lr, out_sr:    unscaled LR and SR exchange energies (before a_lr, a_sr) if non-null.
void eval_bilinear_exx_fp64(Device& dev, WaveFft& wf, const PwBasis& full, const Index& mesh,
                            const c64* d_psiA, int strideA, int na, const std::vector<double>& wA,
                            const c64* d_psiB, int strideB, int nb_b, const std::vector<double>& wB,
                            double omega, double a_lr, double a_sr,
                            c64* d_hA, int stride_hA, bool scale_hA_by_wA,
                            double* dE_deps6, double* out_lr = nullptr, double* out_sr = nullptr) {
  const int nk = full.nk(), npw = full.npw_pad();
  const i64 n = wf.nfft();
  const double vol = full.lattice().volume();
  const double inv_nk = 1.0 / static_cast<double>(nk);
  const double scale_fft = 1.0 / (vol * static_cast<double>(n) * static_cast<double>(n));
  const ZeroModeDeriv zm = zero_mode_and_strain(full.lattice(), mesh, omega);
  const double chi_eff = a_lr * zm.chi_lr + a_sr * zm.chi_sr;

  std::vector<ExchangeBounds> bounds(nk);
  for (int k = 0; k < nk; ++k) bounds[k] = exchange_support(full.sphere(k));

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  // Transform A and B orbitals to real space (bounded per k-point so VRAM stays tiny)
  c64* d_uA = ar.alloc<c64>(static_cast<i64>(na) * n);
  c64* d_uB = ar.alloc<c64>(static_cast<i64>(nb_b) * n);
  c64* d_kA = d_hA ? ar.alloc<c64>(static_cast<i64>(na) * n) : nullptr;
  c64* d_ker = ar.alloc<c64>(n);
  double* d_dker6 = dE_deps6 ? ar.alloc<double>(6LL * n) : nullptr;
  const int bmax = std::max(1, wf.batch());
  c64* box = wf.buffer();
  double* d_pair_e = ar.alloc<double>(static_cast<i64>(bmax) * 8);
  std::vector<double> h_pair_e(static_cast<std::size_t>(bmax) * 8);

  double e_lr_acc = 0.0, e_sr_acc = 0.0;
  double de_acc[6] = {};

  const i64 swA = static_cast<i64>(strideA) * npw;
  const i64 swB = static_cast<i64>(strideB) * npw;
  const i64 swh = static_cast<i64>(stride_hA) * npw;

  for (int ka = 0; ka < nk; ++ka) {
    // Check if ka has any nonzero wA (or if d_hA is requested without wA scaling)
    bool anyA = (d_hA != nullptr && !scale_hA_by_wA);
    for (int i = 0; i < na; ++i)
      if (std::abs(wA[ka * na + i]) > 1.0e-15) anyA = true;
    if (!anyA) continue;

    exchange_orbitals<c64>(dev, wf, d_psiA, strideA, ka, 0, na, d_uA);
    if (d_kA) dev.zero(d_kA, static_cast<std::size_t>(na) * n * sizeof(c64));

    for (int kb = 0; kb < nk; ++kb) {
      std::vector<int> actB;
      for (int j = 0; j < nb_b; ++j)
        if (std::abs(wB[kb * nb_b + j]) > 1.0e-15) actB.push_back(j);
      if (actB.empty()) continue;

      exchange_orbitals<c64>(dev, wf, d_psiB, strideB, kb, 0, nb_b, d_uB);
      make_exx_kernel_and_strain(dev, full, bounds[ka], bounds[kb], ka, kb, omega, a_lr, a_sr, d_ker, d_dker6);

      // Process pairs (i, j) in chunks of <= bmax
      std::vector<int> p_i, p_j;
      p_i.reserve(bmax);
      p_j.reserve(bmax);
      auto flush = [&]() {
        const int B = static_cast<int>(p_i.size());
        if (B == 0) return;
        ArenaScope fsc(ar);
        i32* d_pi = ar.alloc<i32>(B);
        i32* d_pj = ar.alloc<i32>(B);
        dev.upload(d_pi, p_i.data(), static_cast<std::size_t>(B) * sizeof(i32));
        dev.upload(d_pj, p_j.data(), static_cast<std::size_t>(B) * sizeof(i32));
        parallel_for(dev, static_cast<i64>(B) * n, [=] __device__(i64 t) {
          const i64 p = t / n, r = t - p * n;
          box[t] = conj_mul(d_uA[static_cast<i64>(d_pi[p]) * n + r],
                            d_uB[static_cast<i64>(d_pj[p]) * n + r]);
        });
        wf.fft().forward(box, B);

        if (out_lr || out_sr || dE_deps6) {
          reduce_rows_tiled_k<8>(dev, B, n, [=] __device__(i64 p, i64 g, double* acc) {
            const double pw = norm2(box[p * n + g]);
            const c64 kv = d_ker[g];
            acc[0] += pw * kv.re;
            acc[1] += pw * kv.im;
            if (d_dker6) {
              for (int c = 0; c < 6; ++c) acc[2 + c] += pw * d_dker6[c * n + g];
            }
          }, d_pair_e);
          dev.download(h_pair_e.data(), d_pair_e, static_cast<std::size_t>(B) * 8 * sizeof(double));
          for (int p = 0; p < B; ++p) {
            const double w = inv_nk * wA[ka * na + p_i[p]] * wB[kb * nb_b + p_j[p]] * scale_fft;
            e_lr_acc -= w * h_pair_e[8 * p + 0];
            e_sr_acc -= w * h_pair_e[8 * p + 1];
            if (dE_deps6) {
              for (int c = 0; c < 6; ++c) de_acc[c] -= w * h_pair_e[8 * p + 2 + c];
            }
          }
        }

        if (d_kA) {
          parallel_for(dev, static_cast<i64>(B) * n, [=] __device__(i64 t) {
            const i64 g = t % n;
            const c64 kv = d_ker[g];
            box[t] = box[t] * (a_lr * kv.re + a_sr * kv.im);
          });
          wf.fft().inverse(box, B);
          // Accumulate into d_kA[i, r] += (wB[kb,j] * inv_nk) * conj(W_p(r)) * uB[j, r]
          // Note: W_p(r) = IFFT[v(G+q) FFT[uA^* uB]](r) => conj(W_p(r)) * uB(r) = IFFT[v FFT[uB^* uA]] * uB!
          // Wait: in K |psiA_i> = sum_j wB_j uB_j(r) IFFT[v(G+q) FFT[uB_j^* uA_i]](r),
          // since FFT[uB^* uA](G) = conj(FFT[uA^* uB](-G)) and v(-G-q) = v(G+q),
          // IFFT[v(G+q) FFT[uB^* uA]] = conj(IFFT[v(G+q) FFT[uA^* uB]]) = conj(box[p, r])!
          for (int p = 0; p < B; ++p) {
            const int ii = p_i[p], jj = p_j[p];
            const double wf_p = inv_nk * wB[kb * nb_b + jj] * (scale_hA_by_wA ? wA[ka * na + ii] : 1.0);
            if (std::abs(wf_p) <= 1.0e-18) continue;
            c64* dst = d_kA + static_cast<i64>(ii) * n;
            const c64* wp = box + static_cast<i64>(p) * n;
            const c64* ub = d_uB + static_cast<i64>(jj) * n;
            parallel_for(dev, n, [=] __device__(i64 r) { dst[r] += conj_mul(wp[r], ub[r]) * wf_p; });
          }
        }
        p_i.clear();
        p_j.clear();
      };

      for (int i = 0; i < na; ++i) {
        const bool need_i = (std::abs(wA[ka * na + i]) > 1.0e-15) || (d_hA && !scale_hA_by_wA);
        if (!need_i) continue;
        for (int j : actB) {
          p_i.push_back(i);
          p_j.push_back(j);
          if (static_cast<int>(p_i.size()) == bmax) flush();
        }
      }
      flush();
    }

    // Project d_kA(r) -> d_hA(G) with -scale_fft
    if (d_hA) {
      const i32* fidx = full.d_fft_index() + static_cast<i64>(ka) * npw;
      for (int i0 = 0; i0 < na; i0 += bmax) {
        const int cnt = std::min(bmax, na - i0);
        dev.copy(box, d_kA + static_cast<i64>(i0) * n, static_cast<std::size_t>(cnt) * n * sizeof(c64));
        wf.fft().forward(box, cnt);
        c64* dst = d_hA + ka * swh + static_cast<i64>(i0) * npw;
        parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 t) {
          const int g = fidx[t % npw];
          if (g >= 0) dst[t] -= box[(t / npw) * n + g] * scale_fft;
        });
      }
    }

    // Zero mode (ka == kb): overlap S_{ji} = <psiB[ka, j] | psiA[ka, i]>
    {
      ArenaScope zsc(ar);
      c64* d_ov = ar.alloc<c64>(static_cast<i64>(nb_b) * na);
      gemm_batched(dev, 'C', 'N', nb_b, na, npw, c64{1.0, 0.0},
                   d_psiB + ka * swB, npw, 0, d_psiA + ka * swA, npw, 0,
                   c64{0.0, 0.0}, d_ov, nb_b, 0, 1);
      std::vector<c64> h_ov(static_cast<std::size_t>(nb_b) * na);
      dev.download(h_ov.data(), d_ov, h_ov.size() * sizeof(c64));
      for (int i = 0; i < na; ++i) {
        for (int j = 0; j < nb_b; ++j) {
          // Zero mode is a single k-sum (ka == kb), NOT a double k-sum: no inv_nk!
          const double w = wA[ka * na + i] * wB[ka * nb_b + j];
          const double s2 = norm2(h_ov[static_cast<std::size_t>(i) * nb_b + j]);
          e_lr_acc -= w * zm.chi_lr * s2;
          e_sr_acc -= w * zm.chi_sr * s2;
          if (dE_deps6) {
            for (int c = 0; c < 6; ++c) de_acc[c] -= w * (a_lr * zm.dchi_lr[c] + a_sr * zm.dchi_sr[c]) * s2;
          }
        }
      }
      if (d_hA && std::abs(chi_eff) > 1.0e-18) {
        // d_hA[ka, i] -= sum_j (chi_eff * wB[ka, j] * (scale_hA_by_wA ? wA[ka, i] : 1.0) * S_{ji}) * psiB[ka, j]
        std::vector<c64> h_coef(static_cast<std::size_t>(nb_b) * na);
        for (int i = 0; i < na; ++i) {
          const double wa_i = scale_hA_by_wA ? wA[ka * na + i] : 1.0;
          for (int j = 0; j < nb_b; ++j) {
            const double fac = -chi_eff * wB[ka * nb_b + j] * wa_i;
            h_coef[static_cast<std::size_t>(i) * nb_b + j] = h_ov[static_cast<std::size_t>(i) * nb_b + j] * fac;
          }
        }
        dev.upload(d_ov, h_coef.data(), h_coef.size() * sizeof(c64));
        gemm_batched(dev, 'N', 'N', npw, na, nb_b, c64{1.0, 0.0},
                     d_psiB + ka * swB, npw, 0, d_ov, nb_b, 0,
                     c64{1.0, 0.0}, d_hA + ka * swh, npw, 0, 1);
      }
    }
  }

  if (out_lr) *out_lr = e_lr_acc;
  if (out_sr) *out_sr = e_sr_acc;
  if (dE_deps6) {
    for (int c = 0; c < 6; ++c) dE_deps6[c] += de_acc[c];
  }
}

// =============================================================================
// Section 2: Target SR-r2SCAN XC Evaluator, Strain Derivative & Kernel Response
// =============================================================================

struct TargetSrXcOut {
  double e_x_sr_sl = 0.0;
  double e_c_sr_sl = 0.0;
  double strain6[6] = {};  // d E_srxc / d eps_c at fixed PW coefficients (excluding anisotropic tau & core)
};

// Closed-shell (nspin == 1) and spin-polarized (nspin == 2) target SR-r2SCAN exchange +
// v7 UEG-matched SR-r2SCAN correlation on the fine grid `*s.grid`.
// Matches TenXcV7LocalOperator in periodic_tenxc_v7.cu bit-for-bit.
TargetSrXcOut eval_target_srxc(System& s, int nspin, const double* d_rho_val, const double* d_tau_val,
                               const TenXcV7Options& opt,
                               double* d_vxc_out, double* d_vtau_exact_out, double* d_vtau_clamped_out,
                               bool want_strain) {
  Device& dev = *s.dev;
  RhoGrid& fine = *s.grid;
  const i64 n = fine.nfft(), ng = fine.ng();
  const double dv = s.lat.volume() / static_cast<double>(n);
  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  const bool has_core = s.ions->has_core();
  const double* rho_core = has_core ? s.ions->rho_core_r() : nullptr;
  const double* tau_core = has_core ? s.ions->tau_core_r() : nullptr;

  double* d_rtot = ar.alloc<double>(static_cast<i64>(nspin) * n);
  const double core_w = 1.0 / static_cast<double>(nspin);
  parallel_for(dev, static_cast<i64>(nspin) * n, [=] __device__(i64 i) {
    d_rtot[i] = d_rho_val[i] + (rho_core ? core_w * rho_core[i % n] : 0.0);
  });

  c64* d_rg = ar.alloc<c64>(ng);
  double* d_grad = ar.alloc<double>(static_cast<i64>(nspin) * 3 * n);
  for (int sp = 0; sp < nspin; ++sp) {
    fine.r_to_g(d_rtot + sp * n, d_rg);
    fine.grad_g_to_r(d_rg, d_grad + sp * 3 * n);
  }

  double* d_h = d_vxc_out ? ar.alloc<double>(static_cast<i64>(nspin) * 3 * n) : nullptr;
  const double mu_x = (opt.omega_x > 0.0) ? opt.omega_x : opt.omega_lo;
  const double ax = 1.0 - opt.a_sr;
  const double ac = 1.0;
  const double om_lo = opt.omega_lo;
  const int mr_m = opt.mr_mode;
  const double om_hi = opt.omega_hi;
  const double al_mr = opt.alpha_mr;
  const double vt_floor = opt.vtau_floor;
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
  constexpr double kCtfUnpol = 2.8712340001881911;

  std::array<double, 8> sums{};
  if (nspin == 1) {
    sums = reduce_sum<8>(dev, n, [=] __device__(i64 i, double* acc) {
      const double rt = d_rtot[i];
      const double tt = d_tau_val[i] + (tau_core ? tau_core[i] : 0.0);
      const double gx = d_grad[i], gy = d_grad[n + i], gz = d_grad[2 * n + i];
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
      const double vt_exact = ax * xt + ac * ct;
      const double vt_clamp = (vt_exact < vt_floor) ? vt_floor : vt_exact;

      acc[0] += ex;
      acc[1] += ec;
      if (d_vxc_out) {
        d_vxc_out[i] = vr;
        d_h[i] = vs2 * gx;
        d_h[n + i] = vs2 * gy;
        d_h[2 * n + i] = vs2 * gz;
      }
      if (d_vtau_exact_out) d_vtau_exact_out[i] = vt_exact;
      if (d_vtau_clamped_out) d_vtau_clamped_out[i] = vt_clamp;
      if (want_strain) {
        const double e_tot = ax * ex + ac * ec;
        const double iso = e_tot - vr * rt - vs2 * sigma - vt_exact * tt;
        const double gg[6] = {gx * gx, gy * gy, gz * gz, gy * gz, gx * gz, gx * gy};
        for (int c = 0; c < 6; ++c) acc[2 + c] += ((c < 3) ? iso : 0.0) - vs2 * gg[c];
      }
    });
  } else {
    sums = reduce_sum<8>(dev, n, [=] __device__(i64 i, double* acc) {
      const double ra = d_rtot[i], rb = d_rtot[n + i];
      const double tc_h = tau_core ? 0.5 * tau_core[i] : 0.0;
      const double ta = d_tau_val[i] + tc_h, tb = d_tau_val[n + i] + tc_h;
      const double gax = d_grad[i], gay = d_grad[n + i], gaz = d_grad[2 * n + i];
      const double gbx = d_grad[3 * n + i], gby = d_grad[4 * n + i], gbz = d_grad[5 * n + i];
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
      const double vta_ex = ax * xta + ac * ct_tot;
      const double vtb_ex = ax * xtb + ac * ct_tot;
      const double vta_cl = (vta_ex < vt_floor) ? vt_floor : vta_ex;
      const double vtb_cl = (vtb_ex < vt_floor) ? vt_floor : vtb_ex;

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
      if (d_vxc_out) {
        d_vxc_out[i] = vra;
        d_vxc_out[n + i] = vrb;
        d_h[i] = hax;
        d_h[n + i] = hay;
        d_h[2 * n + i] = haz;
        d_h[3 * n + i] = hbx;
        d_h[4 * n + i] = hby;
        d_h[5 * n + i] = hbz;
      }
      if (d_vtau_exact_out) {
        d_vtau_exact_out[i] = vta_ex;
        d_vtau_exact_out[n + i] = vtb_ex;
      }
      if (d_vtau_clamped_out) {
        d_vtau_clamped_out[i] = vta_cl;
        d_vtau_clamped_out[n + i] = vtb_cl;
      }
      if (want_strain) {
        const double e_tot = ax * ex + ac * ec;
        const double iso = e_tot - vra * ra - vrb * rb - (c_xa * saa + c_xb * sbb + c_c * stot) -
                           vta_ex * ta - vtb_ex * tb;
        const double gga[6] = {gax * gax, gay * gay, gaz * gaz, gay * gaz, gax * gaz, gax * gay};
        const double ggb[6] = {gbx * gbx, gby * gby, gbz * gbz, gby * gbz, gbx * gbz, gbx * gby};
        const double ggt[6] = {gtx * gtx, gty * gty, gtz * gtz, gty * gtz, gtx * gtz, gtx * gty};
        for (int c = 0; c < 6; ++c) {
          acc[2 + c] += ((c < 3) ? iso : 0.0) - (c_xa * gga[c] + c_xb * ggb[c] + c_c * ggt[c]);
        }
      }
    });
  }

  if (d_vxc_out) {
    double* d_div = ar.alloc<double>(n);
    for (int sp = 0; sp < nspin; ++sp) {
      fine.div_r_to_g(d_h + sp * 3 * n, d_rg);
      fine.g_to_r(d_rg, d_div);
      double* vs = d_vxc_out + sp * n;
      parallel_for(dev, n, [=] __device__(i64 i) { vs[i] -= d_div[i]; });
    }
  }

  TargetSrXcOut out{};
  out.e_x_sr_sl = sums[0] * dv;
  out.e_c_sr_sl = sums[1] * dv;
  if (want_strain) {
    for (int c = 0; c < 6; ++c) out.strain6[c] = sums[2 + c] * dv;
  }
  return out;
}

double field_max_abs(Device& dev, i64 n, const double* d_x) {
  std::vector<double> h(static_cast<std::size_t>(n));
  dev.download(h.data(), d_x, h.size() * sizeof(double));
  double m = 0.0;
  for (double v : h) m = std::max(m, std::abs(v));
  return m;
}

// Central directional derivative of target SR-XC potential AND (optionally) Clairaut strain derivative
// along (drho, dtau) for both nspin == 1 and nspin == 2.
void target_srxc_directional(System& s, int nspin, const double* d_rho0, const double* d_tau0,
                             const double* d_drho, const double* d_dtau,
                             const TenXcV7Options& opt,
                             double* d_dvxc, double* d_dvtau, double* d_strain6_out) {
  Device& dev = *s.dev;
  const i64 n = s.grid->nfft();
  const i64 ns = static_cast<i64>(nspin) * n;
  if (d_dvxc) dev.zero(d_dvxc, static_cast<std::size_t>(ns) * sizeof(double));
  if (d_dvtau) dev.zero(d_dvtau, static_cast<std::size_t>(ns) * sizeof(double));
  if (d_strain6_out)
    for (int c = 0; c < 6; ++c) d_strain6_out[c] = 0.0;

  const double nr = field_max_abs(dev, ns, d_drho);
  const double nt = d_dtau ? field_max_abs(dev, ns, d_dtau) : 0.0;
  if (nr <= 1.0e-22 && nt <= 1.0e-22) return;

  const double r0_max = std::max(1.0e-6, field_max_abs(dev, ns, d_rho0));
  const double t0_max = std::max(1.0e-6, field_max_abs(dev, ns, d_tau0));
  double h = 1.0e30;
  if (nr > 1.0e-22) h = std::min(h, 5.0e-6 * r0_max / nr);
  if (nt > 1.0e-22) h = std::min(h, 5.0e-6 * t0_max / nt);
  const double inv_2h = 0.5 / h;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  double* rp = ar.alloc<double>(ns);
  double* tp = ar.alloc<double>(ns);
  double* vp = d_dvxc ? ar.alloc<double>(ns) : nullptr;
  double* vtp = d_dvtau ? ar.alloc<double>(ns) : nullptr;
  double* vm = d_dvxc ? ar.alloc<double>(ns) : nullptr;
  double* vtm = d_dvtau ? ar.alloc<double>(ns) : nullptr;

  parallel_for(dev, ns, [=] __device__(i64 i) {
    rp[i] = d_rho0[i] + h * d_drho[i];
    tp[i] = d_tau0[i] + (d_dtau ? h * d_dtau[i] : 0.0);
  });
  const auto op = eval_target_srxc(s, nspin, rp, tp, opt, vp, nullptr, vtp, d_strain6_out != nullptr);

  parallel_for(dev, ns, [=] __device__(i64 i) {
    rp[i] = d_rho0[i] - h * d_drho[i];
    tp[i] = d_tau0[i] - (d_dtau ? h * d_dtau[i] : 0.0);
  });
  const auto om = eval_target_srxc(s, nspin, rp, tp, opt, vm, nullptr, vtm, d_strain6_out != nullptr);

  if (d_dvxc) parallel_for(dev, ns, [=] __device__(i64 i) { d_dvxc[i] = (vp[i] - vm[i]) * inv_2h; });
  if (d_dvtau) parallel_for(dev, ns, [=] __device__(i64 i) { d_dvtau[i] = (vtp[i] - vtm[i]) * inv_2h; });
  if (d_strain6_out) {
    for (int c = 0; c < 6; ++c) d_strain6_out[c] = (op.strain6[c] - om.strain6[c]) * inv_2h;
  }
}

// Central directional derivative of parent KS XC potential (+ optional Clairaut strain derivative)
// along (drho, dtau), using an orbit-free XcGrid so arbitrary non-symmetric perturbations are exact.
void parent_ks_xc_directional(System& s, int nspin, XcGrid& xc_ks, const double* d_rho0, const double* d_tau0,
                              const double* d_drho, const double* d_dtau,
                              double* d_dvxc, double* d_dvtau, double* d_strain6_out) {
  Device& dev = *s.dev;
  const i64 n = s.grid->nfft();
  const i64 ns = static_cast<i64>(nspin) * n;
  const bool mgga = xc_ks.needs_tau();
  if (d_dvxc) dev.zero(d_dvxc, static_cast<std::size_t>(ns) * sizeof(double));
  if (d_dvtau) dev.zero(d_dvtau, static_cast<std::size_t>(ns) * sizeof(double));
  if (d_strain6_out)
    for (int c = 0; c < 6; ++c) d_strain6_out[c] = 0.0;

  const double nr = field_max_abs(dev, ns, d_drho);
  const double nt = (mgga && d_dtau) ? field_max_abs(dev, ns, d_dtau) : 0.0;
  if (nr <= 1.0e-22 && nt <= 1.0e-22) return;

  const double r0_max = std::max(1.0e-6, field_max_abs(dev, ns, d_rho0));
  const double t0_max = (mgga && d_tau0) ? std::max(1.0e-6, field_max_abs(dev, ns, d_tau0)) : 1.0;
  double h = 1.0e30;
  if (nr > 1.0e-22) h = std::min(h, 5.0e-6 * r0_max / nr);
  if (nt > 1.0e-22) h = std::min(h, 5.0e-6 * t0_max / nt);
  const double inv_2h = 0.5 / h;

  const bool has_core = s.ions->has_core();
  const double* rcore = has_core ? s.ions->rho_core_r() : nullptr;
  const double* tcore = (has_core && mgga) ? s.ions->tau_core_r() : nullptr;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  double* rp = ar.alloc<double>(ns);
  double* tp = mgga ? ar.alloc<double>(ns) : nullptr;
  double* vp = d_dvxc ? ar.alloc<double>(ns) : nullptr;
  double* vtp = (mgga && d_dvtau) ? ar.alloc<double>(ns) : nullptr;
  double* vm = d_dvxc ? ar.alloc<double>(ns) : nullptr;
  double* vtm = (mgga && d_dvtau) ? ar.alloc<double>(ns) : nullptr;
  double sp6[6] = {}, sm6[6] = {};

  parallel_for(dev, ns, [=] __device__(i64 i) {
    rp[i] = d_rho0[i] + h * d_drho[i];
    if (tp) tp[i] = d_tau0[i] + (d_dtau ? h * d_dtau[i] : 0.0);
  });
  if (vp || vtp) xc_ks.evaluate(rp, rcore, vp, tp, vtp, tcore);
  if (d_strain6_out) xc_ks.strain_derivative(rp, rcore, sp6, tp, tcore);

  parallel_for(dev, ns, [=] __device__(i64 i) {
    rp[i] = d_rho0[i] - h * d_drho[i];
    if (tp) tp[i] = d_tau0[i] - (d_dtau ? h * d_dtau[i] : 0.0);
  });
  if (vm || vtm) xc_ks.evaluate(rp, rcore, vm, tp, vtm, tcore);
  if (d_strain6_out) xc_ks.strain_derivative(rp, rcore, sm6, tp, tcore);

  if (d_dvxc) parallel_for(dev, ns, [=] __device__(i64 i) { d_dvxc[i] = (vp[i] - vm[i]) * inv_2h; });
  if (mgga && d_dvtau) parallel_for(dev, ns, [=] __device__(i64 i) { d_dvtau[i] = (vtp[i] - vtm[i]) * inv_2h; });
  if (d_strain6_out) {
    for (int c = 0; c < 6; ++c) d_strain6_out[c] = (sp6[c] - sm6[c]) * inv_2h;
  }
}

// Add linear Hartree potential dV_H[sum_s drho_s](r) into EVERY spin channel of d_v_out[nspin][nfft] (zero G=0).
void add_hartree_potential(Device& dev, RhoGrid& fine, int nspin, const double* d_drho, double* d_v_out) {
  const i64 n = fine.nfft(), ng = fine.ng();
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const double* d_tot = d_drho;
  if (nspin == 2) {
    double* tmp = ar.alloc<double>(n);
    parallel_for(dev, n, [=] __device__(i64 i) { tmp[i] = d_drho[i] + d_drho[n + i]; });
    d_tot = tmp;
  }
  c64* d_rg = ar.alloc<c64>(ng);
  double* d_vh = ar.alloc<double>(n);
  const double* g2v = fine.basis().d_rho_g2();
  fine.r_to_g(d_tot, d_rg);
  parallel_for(dev, ng, [=] __device__(i64 g) {
    const double g2 = g2v[g];
    d_rg[g] = (g2 > 1.0e-14) ? (d_rg[g] * (kFourPi / g2)) : c64{0.0, 0.0};
  });
  fine.g_to_r(d_rg, d_vh);
  for (int sp = 0; sp < nspin; ++sp) {
    double* dst = d_v_out + sp * n;
    parallel_for(dev, n, [=] __device__(i64 i) { dst[i] += d_vh[i]; });
  }
}

// Transform spin-summed (scale=1.0) or spin-averaged (scale=1.0/nspin) real-space field [nspin][nfft] to density sphere.
void spin_combine_to_g(Device& dev, RhoGrid& fine, int nspin, const double* d_field, double scale, c64* d_out_g) {
  const i64 n = fine.nfft();
  if (nspin == 1 && scale == 1.0) {
    fine.r_to_g(d_field, d_out_g);
    return;
  }
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  double* tmp = ar.alloc<double>(n);
  parallel_for(dev, n, [=] __device__(i64 i) {
    tmp[i] = scale * ((nspin == 1) ? d_field[i] : (d_field[i] + d_field[n + i]));
  });
  fine.r_to_g(tmp, d_out_g);
}

// =============================================================================
// Section 3: Bilinear Density/Tau, Tau-Strain, and External H_KS Contractions
// =============================================================================

// Compute exact bilinear response density & kinetic energy density on fine grid `*s.wfft`:
//   drho_s(r) = (1 / vol) * sum_{k, b < nuse_sp[s]} 2 Re(conj(u_s(r)) * psi_s(r))
//   dtau_s(r) = (1 / (2 vol)) * sum_{k, b < nuse_sp[s]} sum_a 2 Re(conj(d_a u_s(r)) * d_a psi_s(r))
void build_bilinear_density_tau(Device& dev, WaveFft& wf, int nspin,
                                const c64* d_u, int stride_u,
                                const c64* d_psi, int stride_psi, const int nuse_sp[2],
                                double* d_drho, double* d_dtau) {
  const PwBasis& wb = wf.basis();
  const int nk = wb.nk();
  const i64 n = wf.nfft();
  const double inv_vol = 1.0 / wb.lattice().volume();
  dev.zero(d_drho, static_cast<std::size_t>(nspin) * n * sizeof(double));
  if (d_dtau) dev.zero(d_dtau, static_cast<std::size_t>(nspin) * n * sizeof(double));

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const int bmax = std::max(1, wf.batch());
  c64* box = wf.buffer();
  c64* tmp_u = ar.alloc<c64>(static_cast<i64>(bmax) * n);

  for (int sp = 0; sp < nspin; ++sp) {
    const int nuse = nuse_sp[sp];
    if (nuse <= 0) continue;
    double* dr_s = d_drho + static_cast<i64>(sp) * n;
    double* dt_s = d_dtau ? (d_dtau + static_cast<i64>(sp) * n) : nullptr;
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      for (int b0 = 0; b0 < nuse; b0 += bmax) {
        const int cnt = std::min(bmax, nuse - b0);
        const i64 wu = static_cast<i64>(ks) * stride_u + b0;
        const i64 wp = static_cast<i64>(ks) * stride_psi + b0;

        wf.to_real<double>(d_u, wu, cnt, stride_u);
        dev.copy(tmp_u, box, static_cast<std::size_t>(cnt) * n * sizeof(c64));
        wf.to_real<double>(d_psi, wp, cnt, stride_psi);
        parallel_for(dev, n, [=] __device__(i64 r) {
          double acc = 0.0;
          for (int j = 0; j < cnt; ++j) {
            const c64 u = tmp_u[j * n + r], p = box[j * n + r];
            acc += 2.0 * (u.re * p.re + u.im * p.im);
          }
          dr_s[r] += acc * inv_vol;
        });

        if (!dt_s) continue;
        for (int axis = 0; axis < 3; ++axis) {
          wf.to_real_grad(d_u, wu, cnt, stride_u, axis);
          dev.copy(tmp_u, box, static_cast<std::size_t>(cnt) * n * sizeof(c64));
          wf.to_real_grad(d_psi, wp, cnt, stride_psi, axis);
          parallel_for(dev, n, [=] __device__(i64 r) {
            double acc = 0.0;
            for (int j = 0; j < cnt; ++j) {
              const c64 u = tmp_u[j * n + r], p = box[j * n + r];
              acc += (u.re * p.re + u.im * p.im);
            }
            dt_s[r] += acc * inv_vol;
          });
        }
      }
    }
  }
}

// Compute bilinear anisotropic tau-strain integral (summed over spins):
//   out6[c] = (1/n) sum_s sum_r vtau_s(r) * sum_{k, b < nuse_sp[s]} Re[ conj(d_a u_s) d_b psi_s + conj(d_b u_s) d_a psi_s ]
// Matches Hamiltonian::tau_strain_gradient normalization (returns +int vtau T_resp, subtracted from dE/d eps).
void bilinear_tau_strain(Device& dev, WaveFft& wf, int nspin,
                         const c64* d_u, int stride_u,
                         const c64* d_psi, int stride_psi, const int nuse_sp[2],
                         const double* d_vtau, double out6[6]) {
  for (int c = 0; c < 6; ++c) out6[c] = 0.0;
  if (!d_vtau) return;
  const PwBasis& wb = wf.basis();
  const int nk = wb.nk();
  const i64 n = wf.nfft();
  const double inv_n = 1.0 / static_cast<double>(n);
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const int bmax = std::max(1, wf.batch());
  c64* box = wf.buffer();
  c64* gu = ar.alloc<c64>(3LL * bmax * n);
  c64* gp = ar.alloc<c64>(3LL * bmax * n);

  for (int sp = 0; sp < nspin; ++sp) {
    const int nuse = nuse_sp[sp];
    if (nuse <= 0) continue;
    const double* vt_s = d_vtau + static_cast<i64>(sp) * n;
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      for (int b0 = 0; b0 < nuse; b0 += bmax) {
        const int cnt = std::min(bmax, nuse - b0);
        const i64 wu = static_cast<i64>(ks) * stride_u + b0;
        const i64 wp = static_cast<i64>(ks) * stride_psi + b0;
        for (int a = 0; a < 3; ++a) {
          wf.to_real_grad(d_u, wu, cnt, stride_u, a);
          dev.copy(gu + static_cast<i64>(a) * bmax * n, box, static_cast<std::size_t>(cnt) * n * sizeof(c64));
          wf.to_real_grad(d_psi, wp, cnt, stride_psi, a);
          dev.copy(gp + static_cast<i64>(a) * bmax * n, box, static_cast<std::size_t>(cnt) * n * sizeof(c64));
        }
        const auto s = reduce_sum<6>(dev, n, [=] __device__(i64 r, double* acc) {
          const double vt = vt_s[r] * inv_n;
          double t[6] = {};
          for (int j = 0; j < cnt; ++j) {
            c64 ua[3], pa[3];
            for (int a = 0; a < 3; ++a) {
              ua[a] = gu[(static_cast<i64>(a) * bmax + j) * n + r];
              pa[a] = gp[(static_cast<i64>(a) * bmax + j) * n + r];
            }
            const int row6[6] = {0, 1, 2, 1, 0, 0}, col6[6] = {0, 1, 2, 2, 2, 1};
            for (int c = 0; c < 6; ++c) {
              const int a = row6[c], b = col6[c];
              t[c] += (ua[a].re * pa[b].re + ua[a].im * pa[b].im) +
                      (ua[b].re * pa[a].re + ua[b].im * pa[a].im);
            }
          }
          for (int c = 0; c < 6; ++c) acc[c] += vt * t[c];
        });
        for (int c = 0; c < 6; ++c) out6[c] += s[c];
      }
    }
  }
}

// Compute weighted tau-strain integral (summed over spins) for a single orbital set with arbitrary vtau[nspin][nfft]:
//   out6[c] = sum_s int vtau_s(r) * sum_{k, b} weight[s, k, b] Re[conj(d_a psi) d_b psi] d^3r
void weighted_tau_strain(Device& dev, WaveFft& wf, int nspin, const c64* d_psi, int nb,
                         const double* d_weight, const double* d_vtau, double out6[6]) {
  for (int c = 0; c < 6; ++c) out6[c] = 0.0;
  if (!d_vtau) return;
  const PwBasis& wb = wf.basis();
  const int nk = wb.nk();
  const i64 n = wf.nfft();
  const double inv_n = 1.0 / static_cast<double>(n);
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const int bmax = std::max(1, wf.batch());
  c64* box = wf.buffer();
  c64* gp = ar.alloc<c64>(3LL * bmax * n);

  for (int sp = 0; sp < nspin; ++sp) {
    const double* vt_s = d_vtau + static_cast<i64>(sp) * n;
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      for (int b0 = 0; b0 < nb; b0 += bmax) {
        const int cnt = std::min(bmax, nb - b0);
        const i64 wp = static_cast<i64>(ks) * nb + b0;
        for (int a = 0; a < 3; ++a) {
          wf.to_real_grad(d_psi, wp, cnt, nb, a);
          dev.copy(gp + static_cast<i64>(a) * bmax * n, box, static_cast<std::size_t>(cnt) * n * sizeof(c64));
        }
        const auto s = reduce_sum<6>(dev, n, [=] __device__(i64 r, double* acc) {
          const double vt = vt_s[r] * inv_n;
          double t[6] = {};
          for (int j = 0; j < cnt; ++j) {
            const double w = d_weight[wp + j];
            if (w == 0.0) continue;
            c64 pa[3];
            for (int a = 0; a < 3; ++a) pa[a] = gp[(static_cast<i64>(a) * bmax + j) * n + r];
            const int row6[6] = {0, 1, 2, 1, 0, 0}, col6[6] = {0, 1, 2, 2, 2, 1};
            for (int c = 0; c < 6; ++c) {
              const int a = row6[c], b = col6[c];
              t[c] += w * (pa[a].re * pa[b].re + pa[a].im * pa[b].im);
            }
          }
          for (int c = 0; c < 6; ++c) acc[c] += vt * t[c];
        });
        for (int c = 0; c < 6; ++c) out6[c] += s[c];
      }
    }
  }
}

// Nonlocal projector force contraction (exact Forces::add_set_forces):
//   target[atom of q] -= 2 sum_s sum_k sum_G (k+G) Im[table_q(G) conj(y_{s,q}(G))]
void add_projector_forces_g(Device& dev, const PwBasis& wb, const NonlocalProjectors& nl, int nspin,
                            const c64* table, const c64* y, std::vector<Vec3>& target) {
  const int nk = wb.nk(), npw = wb.npw_pad(), nproj = nl.nproj();
  if (nproj == 0) return;
  ArenaScope scope(dev.arena());
  double* d_g = dev.arena().alloc<double>(static_cast<i64>(nproj) * 3);
  const double* kpg = wb.d_kpg();
  const i64 y_sp_stride = static_cast<i64>(nk) * nproj * npw;
  for (int sp = 0; sp < nspin; ++sp) {
    const c64* y_s = y + static_cast<i64>(sp) * y_sp_stride;
    reduce_rows_tiled_k<3>(dev, nproj, static_cast<i64>(nk) * npw, [=] __device__(i64 q, i64 col, double* acc) {
      const i64 ik = col / npw;
      const int g = static_cast<int>(col % npw);
      const c64 bq = table[(ik * nproj + q) * npw + g];
      const c64 yv = y_s[(ik * nproj + q) * npw + g];
      const double zi = bq.im * yv.re - bq.re * yv.im;
      const i64 kg = (ik * npw + g) * 3;
      acc[0] += kpg[kg] * zi;
      acc[1] += kpg[kg + 1] * zi;
      acc[2] += kpg[kg + 2] * zi;
    }, d_g);
    std::vector<double> gh(static_cast<std::size_t>(nproj) * 3, 0.0);
    dev.download(gh.data(), d_g, gh.size() * sizeof(double));
    for (int q = 0; q < nproj; ++q)
      for (int c = 0; c < 3; ++c) target[nl.proj_atom()[q]][c] -= 2.0 * gh[3 * q + c];
  }
}

// Build bilinear projector adjoint Y[nspin][nk][nproj][npw]:
//   Y_{s,k} = sum_{b < nuse_sp[s]} ( u_{s,k,b} (D B^H psi_{s,k,b})^H + psi_{s,k,b} (D B^H u_{s,k,b})^H )
// Contracting with add_projector_forces_g gives -d/dR [2 Re sum <u| V_nl |psi>],
// and nl.contract_strain(atoms, Y, nspin, v6) gives +d/d eps [2 Re sum <u| V_nl |psi>].
void build_bilinear_projector_adjoint(Device& dev, const PwBasis& wb, const NonlocalProjectors& nl, int nspin,
                                      const c64* d_u, int stride_u, const c64* d_psi, int stride_psi,
                                      const int nuse_sp[2], c64* d_y) {
  const int nk = wb.nk(), npw = wb.npw_pad(), nproj = nl.nproj();
  if (nproj == 0) return;
  const i64 st = static_cast<i64>(nproj) * npw;
  dev.zero(d_y, static_cast<std::size_t>(nspin) * nk * st * sizeof(c64));
  Arena& ar = dev.arena();
  const i64 su = static_cast<i64>(stride_u) * npw;
  const i64 sp_str = static_cast<i64>(stride_psi) * npw;
  for (int sp = 0; sp < nspin; ++sp) {
    const int nuse = nuse_sp[sp];
    if (nuse <= 0) continue;
    ArenaScope sc(ar);
    const i64 sb = static_cast<i64>(nproj) * nuse;
    const c64* u_s = d_u + static_cast<i64>(sp) * nk * su;
    const c64* p_s = d_psi + static_cast<i64>(sp) * nk * sp_str;
    c64* y_s = d_y + static_cast<i64>(sp) * nk * st;
    c64* pu = ar.alloc<c64>(static_cast<i64>(nk) * sb);
    c64* dpu = ar.alloc<c64>(static_cast<i64>(nk) * sb);
    c64* pp = ar.alloc<c64>(static_cast<i64>(nk) * sb);
    c64* dpp = ar.alloc<c64>(static_cast<i64>(nk) * sb);
    gemm_batched(dev, 'C', 'N', nproj, nuse, npw, c64{1.0, 0.0},
                 nl.d_table(), npw, nl.table_stride(), u_s, npw, su, c64{0.0, 0.0}, pu, nproj, sb, nk);
    gemm_batched(dev, 'C', 'N', nproj, nuse, npw, c64{1.0, 0.0},
                 nl.d_table(), npw, nl.table_stride(), p_s, npw, sp_str, c64{0.0, 0.0}, pp, nproj, sb, nk);
    nl.apply_d(pu, dpu, static_cast<i64>(nk) * nuse, nuse);
    nl.apply_d(pp, dpp, static_cast<i64>(nk) * nuse, nuse);
    gemm_batched(dev, 'N', 'C', npw, nproj, nuse, c64{1.0, 0.0},
                 u_s, npw, su, dpp, nproj, sb, c64{0.0, 0.0}, y_s, npw, st, nk);
    gemm_batched(dev, 'N', 'C', npw, nproj, nuse, c64{1.0, 0.0},
                 p_s, npw, sp_str, dpu, nproj, sb, c64{1.0, 0.0}, y_s, npw, st, nk);
  }
}

// Local ionic & NLCC core forces/stress for an arbitrary density field `rho_g` and optional
// XC potential fields `(vxc_g, vtau_g)` on the density sphere:
//   - forces_out[a] += -(d/dR_a) [ int V_loc rho + int (vxc rho_core + vtau tau_core) ]
//   - dE_deps6[c]   += +(d/d eps_c) [ int V_loc rho + int (vxc rho_core + vtau tau_core) ]
void add_local_and_core_derivs(System& s, const c64* d_rho_g, const c64* d_vxc_g, const c64* d_vtau_g,
                               std::vector<Vec3>* forces_out, double* dE_deps6) {
  Device& dev = *s.dev;
  const PwBasis& basis = s.grid->basis();
  const int ng = s.grid->ng(), natoms = s.atoms->natoms(), nsp = s.tables->nspecies();
  const double vol = basis.lattice().volume();
  const double* gv = basis.d_rho_g();
  const double* g2v = basis.d_rho_g2();
  const double* cart = s.atoms->d_cart();
  const i32* spec = s.atoms->d_species();
  const SpeciesView* sv = s.tables->d_species();
  const bool has_core = s.ions->has_core() && (d_vxc_g != nullptr);
  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  if (forces_out) {
    double* d_f = ar.alloc<double>(static_cast<i64>(natoms) * 6);
    c64* fv = ar.alloc<c64>(static_cast<i64>(nsp) * ng);
    c64* fc = has_core ? ar.alloc<c64>(static_cast<i64>(nsp) * ng) : nullptr;
    parallel_for(dev, static_cast<i64>(nsp) * ng, [=] __device__(i64 i) {
      const int sp_i = static_cast<int>(i / ng);
      const i64 g = i % ng;
      const double g2 = g2v[g];
      const SpeciesView& sp = sv[sp_i];
      if (g2 < 1.0e-14) {
        fv[i] = c64{0.0, 0.0};
        if (fc) fc[i] = c64{0.0, 0.0};
        return;
      }
      const double q = sqrt(g2);
      const double lr = sp.zval * exp(-0.25 * g2) / g2;
      const double vl = kFourPi * (table_eval(sp.vloc_sr, q) - lr);
      fv[i] = d_rho_g ? c64{vl * d_rho_g[g].re, vl * d_rho_g[g].im} : c64{0.0, 0.0};
      if (fc) {
        const double vc = sp.nlcc ? kFourPi * table_eval(sp.rho_core, q) : 0.0;
        const double vt = (sp.nlcc && d_vtau_g) ? kFourPi * table_eval(sp.tau_core, q) : 0.0;
        fc[i] = c64{vc * d_vxc_g[g].re + (d_vtau_g ? vt * d_vtau_g[g].re : 0.0),
                    vc * d_vxc_g[g].im + (d_vtau_g ? vt * d_vtau_g[g].im : 0.0)};
      }
    });
    reduce_rows_tiled_k<6>(dev, natoms, ng, [=] __device__(i64 a, i64 g, double* acc) {
      const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
      const double ph = -(gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2]);
      double sn, cs;
      sincos(ph, &sn, &cs);
      const i64 sg = static_cast<i64>(spec[a]) * ng + g;
      const double il = fv[sg].re * sn - fv[sg].im * cs;
      acc[0] -= il * gx;
      acc[1] -= il * gy;
      acc[2] -= il * gz;
      if (fc) {
        const double ic = fc[sg].re * sn - fc[sg].im * cs;
        acc[3] -= ic * gx;
        acc[4] -= ic * gy;
        acc[5] -= ic * gz;
      }
    }, d_f);
    std::vector<double> h(static_cast<std::size_t>(natoms) * 6);
    dev.download(h.data(), d_f, h.size() * sizeof(double));
    for (int a = 0; a < natoms; ++a)
      for (int c = 0; c < 3; ++c) (*forces_out)[a][c] += h[6 * a + c] + h[6 * a + 3 + c];
  }

  if (dE_deps6) {
    const c64* vloc = s.ions->vloc_g();
    if (d_rho_g) {
      const auto sl = reduce_sum<7>(dev, ng, [=] __device__(i64 g, double* acc) {
        const double g2 = g2v[g];
        acc[6] += d_rho_g[g].re * vloc[g].re + d_rho_g[g].im * vloc[g].im;
        if (g2 < 1.0e-14) return;
        const double q = sqrt(g2);
        const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
        const double gg[6] = {gx * gx, gy * gy, gz * gz, gy * gz, gx * gz, gx * gy};
        double sre[kMaxSpecies], sim[kMaxSpecies];
        for (int t = 0; t < nsp; ++t) sre[t] = sim[t] = 0.0;
        for (int a = 0; a < natoms; ++a) {
          double sn, cs;
          sincos(gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2], &sn, &cs);
          sre[spec[a]] += cs;
          sim[spec[a]] -= sn;
        }
        const double exp_g = exp(-0.25 * g2);
        const double c_lr = 2.0 * exp_g / (g2 * g2) * (1.0 + 0.25 * g2);
        double loc_val = 0.0;
        for (int t = 0; t < nsp; ++t) {
          double dv;
          table_eval(sv[t].vloc_sr, q, &dv);
          const double rs = d_rho_g[g].re * sre[t] + d_rho_g[g].im * sim[t];
          loc_val += (kFourPi * (dv / q) + kFourPi * sv[t].zval * c_lr) * rs;
        }
        for (int c = 0; c < 6; ++c) acc[c] += loc_val * gg[c];
      });
      const double e_loc = vol * sl[6];
      // Stress::compute has sigma_loc[c] = sl[c]/vol + delta_ab * e_loc/vol => dE_loc/deps = -sl[c] - delta_ab * e_loc
      for (int c = 0; c < 6; ++c) dE_deps6[c] -= sl[c] + ((c < 3) ? e_loc : 0.0);
    }

    if (has_core) {
      const auto sc = reduce_sum<6>(dev, ng, [=] __device__(i64 g, double* acc) {
        const double g2 = g2v[g];
        if (g2 < 1.0e-14) return;
        const double q = sqrt(g2);
        const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
        const double gg[6] = {gx * gx, gy * gy, gz * gz, gy * gz, gx * gz, gx * gy};
        double sre[kMaxSpecies], sim[kMaxSpecies];
        for (int t = 0; t < nsp; ++t) sre[t] = sim[t] = 0.0;
        for (int a = 0; a < natoms; ++a) {
          double sn, cs;
          sincos(gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2], &sn, &cs);
          sre[spec[a]] += cs;
          sim[spec[a]] -= sn;
        }
        double val = 0.0;
        for (int t = 0; t < nsp; ++t) {
          if (!sv[t].nlcc) continue;
          double dc;
          table_eval(sv[t].rho_core, q, &dc);
          val += kFourPi * dc * (d_vxc_g[g].re * sre[t] + d_vxc_g[g].im * sim[t]);
          if (d_vtau_g) {
            table_eval(sv[t].tau_core, q, &dc);
            val += kFourPi * dc * (d_vtau_g[g].re * sre[t] + d_vtau_g[g].im * sim[t]);
          }
        }
        val /= q;
        for (int c = 0; c < 6; ++c) acc[c] += val * gg[c];
      });
      // Stress::compute has sigma_core[c] = +sc[c]/vol => dE_core/deps = -sc[c]
      for (int c = 0; c < 6; ++c) dE_deps6[c] -= sc[c];
    }
  }
}

// Bilinear Hartree strain derivative:
//   B_H[drho, rho0] = vol * sum_{G != 0} (4pi/G^2) Re(drho_g^* rho0_g)
//   dB_H / d eps_ab = -delta_ab * B_H + 2 * vol * sum_{G != 0} (4pi/G^4) G_a G_b Re(drho_g^* rho0_g)
// Note: for E_H = (1/2) B_H[rho0, rho0], scale by 0.5!
void add_bilinear_hartree_strain(Device& dev, const PwBasis& basis, const c64* d_drho_g, const c64* d_rho0_g,
                                 double scale, double dE_deps6[6]) {
  const int ng = basis.ng();
  const double vol = basis.lattice().volume();
  const double* gv = basis.d_rho_g();
  const double* g2v = basis.d_rho_g2();
  const auto s = reduce_sum<7>(dev, ng, [=] __device__(i64 g, double* acc) {
    const double g2 = g2v[g];
    if (g2 < 1.0e-14) return;
    const double re = d_drho_g[g].re * d_rho0_g[g].re + d_drho_g[g].im * d_rho0_g[g].im;
    acc[6] += (kFourPi / g2) * re;
    const double fac = 2.0 * (kFourPi / (g2 * g2)) * re;
    const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
    acc[0] += fac * gx * gx;
    acc[1] += fac * gy * gy;
    acc[2] += fac * gz * gz;
    acc[3] += fac * gy * gz;
    acc[4] += fac * gx * gz;
    acc[5] += fac * gx * gy;
  });
  for (int c = 0; c < 6; ++c) {
    dE_deps6[c] += scale * vol * (s[c] - ((c < 3) ? s[6] : 0.0));
  }
}

// =============================================================================
// Section 4: Exact rSE Matrix Pullback (Resummed rSE(inf) & Semicanonical PT2)
// =============================================================================

// Compute rSE energy AND Hermitian adjoint bar_F[nspin][nk][nb][nb] (nspin in {1, 2})
// such that delta E_rSE = sum_{s,k} Tr(bar_F[s,k] * delta F_tgt[s,k]) (col-major: bar_F[p + q*nb] = bar_F_{pq}).
double rse_forward_and_pullback(Device& dev, const PwBasis& basis, int nspin, int nb, const int nocc_sp[2],
                                int rse_mode, const c64* d_f_tgt, c64* d_bar_f) {
  const int nk = basis.nk();
  const i64 sf = static_cast<i64>(nb) * nb;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const auto& kw = basis.kweight();
  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  dev.zero(d_bar_f, static_cast<std::size_t>(nspin) * nk * sf * sizeof(c64));
  double* d_kw = ar.alloc<double>(nk);
  dev.upload(d_kw, kw.data(), static_cast<std::size_t>(nk) * sizeof(double));
  double e_rse = 0.0;

  for (int sp = 0; sp < nspin; ++sp) {
    const int nocc = nocc_sp[sp];
    const c64* f_s = d_f_tgt + static_cast<i64>(sp) * nk * sf;
    c64* bf_s = d_bar_f + static_cast<i64>(sp) * nk * sf;
    if (nocc <= 0 || nocc >= nb) continue;
    ArenaScope ssc(ar);

    if (rse_mode == 1) {
      // Resummed rSE(inf): E = sum_k w_k g_s [ sum_{i < nocc} eps_tilde_i - sum_{i < nocc} F_{ii} ]
      // Exact derivative: bar_F[s, k] = w_k g_s * (U_occ * U_occ^H - P_occ)!
      c64* d_u = ar.alloc<c64>(static_cast<i64>(nk) * sf);
      double* d_ev = ar.alloc<double>(static_cast<i64>(nk) * nb);
      dev.copy(d_u, f_s, static_cast<std::size_t>(nk) * sf * sizeof(c64));
      heev_batched(dev, d_u, nb, d_ev, nk, false);

      std::vector<c64> h_f(static_cast<std::size_t>(nk) * sf);
      std::vector<double> h_ev(static_cast<std::size_t>(nk) * nb);
      dev.download(h_f.data(), f_s, h_f.size() * sizeof(c64));
      dev.download(h_ev.data(), d_ev, h_ev.size() * sizeof(double));
      for (int k = 0; k < nk; ++k) {
        double tr_d = 0.0, tr_e = 0.0;
        for (int i = 0; i < nocc; ++i) {
          tr_d += h_f[static_cast<std::size_t>(k) * sf + i * nb + i].re;
          tr_e += h_ev[static_cast<std::size_t>(k) * nb + i];
        }
        double diff = tr_e - tr_d;
        if (diff > 0.0 && diff < 1.0e-11) diff = 0.0;
        e_rse += kw[k] * g_s * diff;
      }

      gemm_batched(dev, 'N', 'C', nb, nb, nocc, c64{1.0, 0.0},
                   d_u, nb, sf, d_u, nb, sf, c64{0.0, 0.0}, bf_s, nb, sf, nk);
      parallel_for(dev, static_cast<i64>(nk) * sf, [=] __device__(i64 idx) {
        const i64 k = idx / sf;
        const i64 loc = idx - k * sf;
        const i64 r = loc % nb, c = loc / nb;
        c64 v = bf_s[idx];
        if (r == c && r < nocc) v.re -= 1.0;
        bf_s[idx] = v * (d_kw[k] * g_s);
      });
      sym_herm(dev, bf_s, nb, nk);
    } else {
      // Semicanonical PT2 (rse_mode == 2):
      // E = sum_k w_k g_s sum_{i<no, a<nv} |F_tilde_{ia}|^2 / (e_{o,i} - e_{v,a})
      const int no = nocc, nv = nb - nocc;
      const i64 oo = static_cast<i64>(no) * no, vv = static_cast<i64>(nv) * nv, ov = static_cast<i64>(no) * nv;
      c64* d_uo = ar.alloc<c64>(static_cast<i64>(nk) * oo);
      c64* d_uv = ar.alloc<c64>(static_cast<i64>(nk) * vv);
      double* d_eo = ar.alloc<double>(static_cast<i64>(nk) * no);
      double* d_ev = ar.alloc<double>(static_cast<i64>(nk) * nv);
      parallel_for(dev, static_cast<i64>(nk) * oo, [=] __device__(i64 idx) {
        const i64 k = idx / oo, loc = idx - k * oo;
        d_uo[idx] = f_s[k * sf + (loc / no) * nb + (loc % no)];
      });
      parallel_for(dev, static_cast<i64>(nk) * vv, [=] __device__(i64 idx) {
        const i64 k = idx / vv, loc = idx - k * vv;
        d_uv[idx] = f_s[k * sf + (no + loc / nv) * nb + (no + loc % nv)];
      });
      heev_batched(dev, d_uo, no, d_eo, nk, false);
      heev_batched(dev, d_uv, nv, d_ev, nk, false);

      c64* d_tmp = ar.alloc<c64>(static_cast<i64>(nk) * ov);
      c64* d_fov = ar.alloc<c64>(static_cast<i64>(nk) * ov);
      c64* d_T = ar.alloc<c64>(static_cast<i64>(nk) * ov);
      gemm_batched(dev, 'C', 'N', no, nv, no, c64{1.0, 0.0},
                   d_uo, no, oo, f_s + static_cast<i64>(no) * nb, nb, sf, c64{0.0, 0.0}, d_tmp, no, ov, nk);
      gemm_batched(dev, 'N', 'N', no, nv, nv, c64{1.0, 0.0},
                   d_tmp, no, ov, d_uv, nv, vv, c64{0.0, 0.0}, d_fov, no, ov, nk);

      const auto esum = reduce_sum<1>(dev, static_cast<i64>(nk) * ov, [=] __device__(i64 idx, double* acc) {
        const i64 k = idx / ov, loc = idx - k * ov;
        const i64 i = loc % no, a = loc / no;
        const double den = d_eo[k * no + i] - d_ev[k * nv + a];
        if (den < -1.0e-8) {
          const c64 v = d_fov[idx];
          d_T[idx] = v * (1.0 / den);
          acc[0] += d_kw[k] * g_s * norm2(v) / den;
        } else {
          d_T[idx] = c64{0.0, 0.0};
        }
      });
      e_rse += esum[0];

      c64* d_bov = ar.alloc<c64>(static_cast<i64>(nk) * ov);
      c64* d_boo = ar.alloc<c64>(static_cast<i64>(nk) * oo);
      c64* d_bvv = ar.alloc<c64>(static_cast<i64>(nk) * vv);
      gemm_batched(dev, 'N', 'N', no, nv, no, c64{1.0, 0.0}, d_uo, no, oo, d_T, no, ov, c64{0.0, 0.0}, d_tmp, no, ov, nk);
      gemm_batched(dev, 'N', 'C', no, nv, nv, c64{1.0, 0.0}, d_tmp, no, ov, d_uv, nv, vv, c64{0.0, 0.0}, d_bov, no, ov, nk);
      gemm_batched(dev, 'N', 'C', no, no, nv, c64{-1.0, 0.0}, d_bov, no, ov, d_bov, no, ov, c64{0.0, 0.0}, d_boo, no, oo, nk);
      gemm_batched(dev, 'C', 'N', nv, nv, no, c64{1.0, 0.0}, d_bov, no, ov, d_bov, no, ov, c64{0.0, 0.0}, d_bvv, nv, vv, nk);

      parallel_for(dev, static_cast<i64>(nk) * sf, [=] __device__(i64 idx) {
        const i64 k = idx / sf, loc = idx - k * sf;
        const i64 r = loc % nb, c = loc / nb;
        const double s_k = d_kw[k] * g_s;
        c64 v{0.0, 0.0};
        if (r < no && c < no) v = d_boo[k * oo + r + c * no];
        else if (r >= no && c >= no) v = d_bvv[k * vv + (r - no) + (c - no) * nv];
        else if (r < no && c >= no) v = d_bov[k * ov + r + (c - no) * no];
        else v = conj(d_bov[k * ov + c + (r - no) * no]);
        bf_s[idx] = v * s_k;
      });
      sym_herm(dev, bf_s, nb, nk);
    }
  }
  return e_rse;
}

// =============================================================================
// Section 5: Exact-FFT LR-ph-Dyson Pullback (dRPA / PGG+UEG / Iso-PGG + Head/Wings)
// =============================================================================

struct LrSphereG {
  std::vector<i32> miller;
  std::vector<double> p_cart;  // [3 * ng]
  std::vector<double> p2;
  std::vector<double> v_lr;
  int ng() const { return static_cast<int>(p2.size()); }
};

LrSphereG build_lr_sphere_g(const Lattice& lat, const Lattice& sphere_lat,
                            const Vec3& q_frac, double omega, double pcut) {
  LrSphereG sp;
  const Mat3 A_s = sphere_lat.a(), B_s = sphere_lat.b(), B = lat.b();
  int lim[3];
  for (int d = 0; d < 3; ++d) {
    const Vec3 row{{A_s.m[d][0], A_s.m[d][1], A_s.m[d][2]}};
    lim[d] = static_cast<int>(std::ceil(norm(row) * pcut / kTwoPi)) + 1;
  }
  const double pcut2 = pcut * pcut;
  const double inv_4w2 = (omega > 0.0) ? (0.25 / (omega * omega)) : 0.0;
  for (int m0 = -lim[0]; m0 <= lim[0]; ++m0)
    for (int m1 = -lim[1]; m1 <= lim[1]; ++m1)
      for (int m2 = -lim[2]; m2 <= lim[2]; ++m2) {
        const Vec3 mq{{m0 + q_frac[0], m1 + q_frac[1], m2 + q_frac[2]}};
        const Vec3 p_s = vecmat(mq, B_s);
        const double p2_s = dot(p_s, p_s);
        if (p2_s < 1.0e-14 || p2_s > pcut2) continue;
        const Vec3 p = vecmat(mq, B);
        const double p2 = dot(p, p);
        if (p2 < 1.0e-14) continue;
        sp.miller.push_back(m0);
        sp.miller.push_back(m1);
        sp.miller.push_back(m2);
        sp.p_cart.push_back(p[0]);
        sp.p_cart.push_back(p[1]);
        sp.p_cart.push_back(p[2]);
        sp.p2.push_back(p2);
        sp.v_lr.push_back((kFourPi / p2) * std::exp(-inv_4w2 * p2));
      }
  return sp;
}

void build_field_toeplitz_g(Device& dev, Fft3d& fft, const double* d_field_r,
                            const i32* d_miller, int ng, c64* d_mat) {
  if (ng <= 0) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const int n1 = fft.n1(), n2 = fft.n2(), n3 = fft.n3(), n3h = n3 / 2 + 1;
  const i64 nfft = fft.size(), nhalf = fft.half_size();
  const double inv_nf = 1.0 / static_cast<double>(nfft);
  double* d_in = ar.alloc<double>(nfft);
  dev.copy(d_in, d_field_r, static_cast<std::size_t>(nfft) * sizeof(double));
  c64* d_fg = ar.alloc<c64>(nhalf);
  fft.forward_real(d_in, d_fg, 1);
  const i64 ng64 = ng;
  parallel_for(dev, ng64 * ng64, [=] __device__(i64 idx) {
    const i64 g1 = idx % ng64, g2 = idx / ng64;
    const int i0 = ((d_miller[3 * g1 + 0] - d_miller[3 * g2 + 0]) % n1 + n1) % n1;
    const int i1 = ((d_miller[3 * g1 + 1] - d_miller[3 * g2 + 1]) % n2 + n2) % n2;
    const int i2 = ((d_miller[3 * g1 + 2] - d_miller[3 * g2 + 2]) % n3 + n3) % n3;
    c64 val;
    if (i2 <= n3 / 2) {
      val = d_fg[(static_cast<i64>(i0) * n2 + i1) * n3h + i2];
    } else {
      const int j0 = (i0 == 0) ? 0 : (n1 - i0);
      const int j1 = (i1 == 0) ? 0 : (n2 - i1);
      val = conj(d_fg[(static_cast<i64>(j0) * n2 + j1) * n3h + (n3 - i2)]);
    }
    d_mat[idx] = val * inv_nf;
  });
  sym_herm(dev, d_mat, ng, 1);
}

// Exact adjoint of build_field_toeplitz_g:
// Given Hermitian bar_T[ng x ng] (delta E = Tr(bar_T * delta T)), adds dE/df(r) into d_field_bar[nfft].
void pullback_field_toeplitz_g(Device& dev, Fft3d& fft, const c64* d_bar_t,
                               const std::vector<i32>& h_miller, int ng, double* d_field_bar) {
  if (ng <= 0) return;
  const int n1 = fft.n1(), n2 = fft.n2(), n3 = fft.n3();
  const i64 nfft = fft.size();
  const double inv_nf = 1.0 / static_cast<double>(nfft);
  std::vector<c64> h_t(static_cast<std::size_t>(ng) * ng);
  dev.download(h_t.data(), d_bar_t, h_t.size() * sizeof(c64));
  std::vector<c64> h_box(static_cast<std::size_t>(nfft), c64{0.0, 0.0});
  for (int g2 = 0; g2 < ng; ++g2) {
    const int m20 = h_miller[3 * g2 + 0], m21 = h_miller[3 * g2 + 1], m22 = h_miller[3 * g2 + 2];
    for (int g1 = 0; g1 < ng; ++g1) {
      const int i0 = wrap_mod(h_miller[3 * g1 + 0] - m20, n1);
      const int i1 = wrap_mod(h_miller[3 * g1 + 1] - m21, n2);
      const int i2 = wrap_mod(h_miller[3 * g1 + 2] - m22, n3);
      const c64 v = h_t[static_cast<std::size_t>(g2) * ng + g1];
      h_box[(static_cast<std::size_t>(i0) * n2 + i1) * n3 + i2] += v;
    }
  }
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  c64* d_box = ar.alloc<c64>(nfft);
  dev.upload(d_box, h_box.data(), h_box.size() * sizeof(c64));
  fft.inverse(d_box, 1);
  parallel_for(dev, nfft, [=] __device__(i64 r) { d_field_bar[r] += d_box[r].re * inv_nf; });
}

// Compute RKS/UKS Iso-PGG w_pgg[nspin][nfft] and UEG f_ueg[nfft] fields + bookkeeping for exact pullback.
struct IsoUegState {
  double r_sum[2] = {};
  double z2_avg[2] = {};
  double r_max[2] = {};
  double eps_r[2] = {};
  i64 r_argmax[2] = {};
  double w_pgg_mean[2] = {};
};

IsoUegState compute_iso_ueg_g(Device& dev, int nspin, i64 nfft, const double* d_rho, const double* d_grad,
                              const double* d_tau, double omega_lo, double c_s,
                              double* d_z2, double* d_w_pgg, double* d_f_ueg) {
  IsoUegState st{};
  std::vector<double> h_rho(static_cast<std::size_t>(nfft));
  for (int sp = 0; sp < nspin; ++sp) {
    const double* rho_s = d_rho + static_cast<i64>(sp) * nfft;
    const double* grad_s = d_grad + static_cast<i64>(sp) * 3 * nfft;
    const double* tau_s = d_tau + static_cast<i64>(sp) * nfft;
    double* z2_s = d_z2 + static_cast<i64>(sp) * nfft;
    double* wp_s = d_w_pgg + static_cast<i64>(sp) * nfft;

    const auto sums = reduce_sum<2>(dev, nfft, [=] __device__(i64 i, double* acc) {
      const double rv = fmax(rho_s[i], 0.0);
      const double gx = grad_s[i], gy = grad_s[nfft + i], gz = grad_s[2 * nfft + i];
      const double sig = gx * gx + gy * gy + gz * gz;
      const double tau_w = (rv > 1.0e-25) ? (sig / (8.0 * rv)) : 0.0;
      const double tau_eff = fmax(tau_s[i], tau_w);
      const double z = (tau_eff > 1.0e-25) ? fmin(fmax(tau_w / tau_eff, 0.0), 1.0) : 1.0;
      const double z2 = z * z;
      z2_s[i] = z2;
      acc[0] += rv;
      acc[1] += rv * z2;
    });
    st.r_sum[sp] = sums[0];
    dev.download(h_rho.data(), rho_s, h_rho.size() * sizeof(double));
    st.r_max[sp] = 0.0;
    st.r_argmax[sp] = 0;
    for (i64 r = 0; r < nfft; ++r) {
      if (h_rho[r] > st.r_max[sp]) {
        st.r_max[sp] = h_rho[r];
        st.r_argmax[sp] = r;
      }
    }
    if (st.r_sum[sp] > 1.0e-12) {
      st.z2_avg[sp] = sums[1] / st.r_sum[sp];
      st.eps_r[sp] = 1.0e-8 * st.r_max[sp] + 1.0e-30;
      const double eps_r = st.eps_r[sp], z2_avg = st.z2_avg[sp];
      const auto wsum = reduce_sum<1>(dev, nfft, [=] __device__(i64 i, double* acc) {
        const double rv = fmax(rho_s[i], 0.0);
        const double s_rho = rv / (rv + eps_r);
        const double w = s_rho * z2_s[i] + (1.0 - s_rho) * z2_avg;
        wp_s[i] = w;
        acc[0] += w;
      });
      st.w_pgg_mean[sp] = wsum[0] / static_cast<double>(nfft);
    } else {
      parallel_for(dev, nfft, [=] __device__(i64 i) { wp_s[i] = 1.0; });
      st.w_pgg_mean[sp] = 1.0;
    }
  }

  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kSDenom = 4.0 * 9.5707798374837794;
  parallel_for(dev, nfft, [=] __device__(i64 i) {
    double ra = 0.0, rb = 0.0, rtot = 0.0, sig_t = 0.0, z_tot2 = 0.0;
    if (nspin == 1) {
      rtot = fmax(d_rho[i], 0.0);
      ra = rb = 0.5 * rtot;
      const double gx = d_grad[i], gy = d_grad[nfft + i], gz = d_grad[2 * nfft + i];
      sig_t = gx * gx + gy * gy + gz * gz;
      z_tot2 = d_z2[i];
    } else {
      ra = fmax(d_rho[i], 0.0);
      rb = fmax(d_rho[nfft + i], 0.0);
      rtot = ra + rb;
      const double gx = d_grad[i] + d_grad[3 * nfft + i];
      const double gy = d_grad[nfft + i] + d_grad[4 * nfft + i];
      const double gz = d_grad[2 * nfft + i] + d_grad[5 * nfft + i];
      sig_t = gx * gx + gy * gy + gz * gz;
      const double tau_wt = (rtot > 1.0e-25) ? (sig_t / (8.0 * rtot)) : 0.0;
      const double tau_t = fmax(d_tau[i] + d_tau[nfft + i], tau_wt);
      const double zt = (tau_t > 1.0e-25) ? fmin(fmax(tau_wt / tau_t, 0.0), 1.0) : 1.0;
      z_tot2 = zt * zt;
    }
    if (rtot <= 1.0e-14) {
      d_f_ueg[i] = 0.0;
      return;
    }
    const double r13 = cbrt(rtot);
    const double rs = fmin(fmax(kRsC / r13, 0.05), 50.0);
    const double zeta = fmin(fmax((ra - rb) / rtot, -1.0), 1.0);
    const double f_plus = v7_ueg::f_xc_lr_ueg(rs, zeta, omega_lo);
    const double r83 = rtot * rtot * r13 * r13;
    const double s2 = (rtot > 1.0e-16) ? fmin(sig_t / (kSDenom * r83), 1.0e6) : 1.0e6;
    const double gd_base = 1.0 + c_s * s2;
    const double grad_damp = 1.0 / (gd_base * gd_base);
    const double vf = rtot / (rtot + 1.0e-5);
    d_f_ueg[i] = (1.0 - z_tot2) * grad_damp * (vf * vf) * f_plus;
  });
  return st;
}

// Exact pullback from (d_bar_wpgg[nspin][nfft], d_bar_fueg[nfft], bar_w_pgg_mean[nspin]) to
// functional potential (d_v_ker[nspin][nfft], d_vtau_ker[nspin][nfft]) and explicit strain derivative dE_deps6[6].
void pullback_iso_ueg_g(System& s, int nspin, const IsoUegState& st,
                        const double* d_rho, const double* d_grad, const double* d_tau,
                        const double* d_z2, const double* d_bar_wpgg, const double* d_bar_fueg,
                        const double bar_w_pgg_mean[2], double omega_lo, double c_s,
                        const c64* d_psi, int nb, const double* d_w_occ,
                        double* d_v_ker, double* d_vtau_ker, double* dE_deps6) {
  Device& dev = *s.dev;
  RhoGrid& fine = *s.grid;
  const i64 nfft = fine.nfft(), ng = fine.ng();
  const double dvol = s.lat.volume() / static_cast<double>(nfft);
  const double inv_dv = 1.0 / dvol;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_bw = ar.alloc<double>(static_cast<i64>(nspin) * nfft);
  double bar_z2_avg[2] = {}, bar_eps_r[2] = {};
  for (int sp = 0; sp < nspin; ++sp) {
    const double* rho_s = d_rho + static_cast<i64>(sp) * nfft;
    const double* z2_s = d_z2 + static_cast<i64>(sp) * nfft;
    const double* bwp_s = d_bar_wpgg + static_cast<i64>(sp) * nfft;
    double* bw_s = d_bw + static_cast<i64>(sp) * nfft;
    const double mean_shift = bar_w_pgg_mean[sp] / static_cast<double>(nfft);
    parallel_for(dev, nfft, [=] __device__(i64 i) { bw_s[i] = bwp_s[i] + mean_shift; });
    if (st.r_sum[sp] > 1.0e-12) {
      const double eps_r = st.eps_r[sp], z2_avg = st.z2_avg[sp];
      const auto s2 = reduce_sum<2>(dev, nfft, [=] __device__(i64 i, double* acc) {
        const double rv = fmax(rho_s[i], 0.0);
        const double den = rv + eps_r;
        const double s_rho = rv / den;
        acc[0] += bw_s[i] * (1.0 - s_rho);
        acc[1] += bw_s[i] * (z2_s[i] - z2_avg) * (-rv / (den * den));
      });
      bar_z2_avg[sp] = s2[0];
      bar_eps_r[sp] = s2[1];
    }
  }

  double* d_h_grad = ar.alloc<double>(static_cast<i64>(nspin) * 3 * nfft);
  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kSDenom = 4.0 * 9.5707798374837794;
  std::array<double, 6> st_acc{};

  if (nspin == 1) {
    const double r_sum = st.r_sum[0], eps_r = st.eps_r[0], z2_avg = st.z2_avg[0];
    const double bz2_avg = bar_z2_avg[0], beps_r = bar_eps_r[0];
    const i64 r_argmax = st.r_argmax[0];
    const bool have_rsum = (r_sum > 1.0e-12);
    st_acc = reduce_sum<6>(dev, nfft, [=] __device__(i64 i, double* acc) {
      const double rv = fmax(d_rho[i], 0.0);
      const double gx = d_grad[i], gy = d_grad[nfft + i], gz = d_grad[2 * nfft + i];
      const double sig = gx * gx + gy * gy + gz * gz;
      const double z2 = d_z2[i];

      double br = 0.0, bs = 0.0, bt = 0.0, bz2 = 0.0;
      if (have_rsum) {
        const double den = rv + eps_r;
        const double s_rho = rv / den;
        bz2 += d_bw[i] * s_rho + bz2_avg * (rv / r_sum);
        if (d_rho[i] > 0.0) {
          br += d_bw[i] * (z2 - z2_avg) * (eps_r / (den * den)) + bz2_avg * ((z2 - z2_avg) / r_sum);
        }
        if (i == r_argmax && d_rho[i] > 0.0) br += 1.0e-8 * beps_r;
      }

      const double bf = d_bar_fueg[i];
      if (rv > 1.0e-14 && bf != 0.0) {
        const double r13 = cbrt(rv);
        const double rs_raw = kRsC / r13;
        const double rs = fmin(fmax(rs_raw, 0.05), 50.0);
        const double f_plus = v7_ueg::f_xc_lr_ueg(rs, 0.0, omega_lo);
        const double r83 = rv * rv * r13 * r13;
        const double s2_raw = (rv > 1.0e-16) ? (sig / (kSDenom * r83)) : 1.0e6;
        const double s2 = fmin(s2_raw, 1.0e6);
        const double gd_base = 1.0 + c_s * s2;
        const double grad_damp = 1.0 / (gd_base * gd_base);
        const double vf_den = rv + 1.0e-5;
        const double vf = rv / vf_den;
        const double vf2 = vf * vf;

        bz2 += -bf * grad_damp * vf2 * f_plus;
        const double d_vf2_dr = 2.0 * vf * (1.0e-5 / (vf_den * vf_den));
        br += bf * (1.0 - z2) * grad_damp * d_vf2_dr * f_plus;

        if (rs_raw > 0.05 && rs_raw < 50.0) {
          const double hrs = 1.0e-6 * rs;
          const double df_drs = (v7_ueg::f_xc_lr_ueg(rs + hrs, 0.0, omega_lo) -
                                 v7_ueg::f_xc_lr_ueg(rs - hrs, 0.0, omega_lo)) / (2.0 * hrs);
          br += bf * (1.0 - z2) * grad_damp * vf2 * df_drs * (-rs / (3.0 * rv));
        }
        if (rv > 1.0e-16 && s2_raw < 1.0e6) {
          const double dgd_ds2 = -2.0 * c_s / (gd_base * gd_base * gd_base);
          const double b_s2 = bf * (1.0 - z2) * dgd_ds2 * vf2 * f_plus;
          bs += b_s2 / (kSDenom * r83);
          br += b_s2 * (-(8.0 / 3.0) * s2_raw / rv);
        }
      }

      if (bz2 != 0.0 && rv > 1.0e-25) {
        const double tau_w = sig / (8.0 * rv);
        const double tv = d_tau[i];
        if (tv > tau_w && tv > 1.0e-25 && tau_w > 0.0) {
          const double z = tau_w / tv;
          const double dz2_dtw = 2.0 * z / tv;
          const double dz2_dt = -2.0 * z * z / tv;
          br += bz2 * dz2_dtw * (-tau_w / rv);
          bs += bz2 * dz2_dtw * (1.0 / (8.0 * rv));
          bt += bz2 * dz2_dt;
        }
      }

      d_v_ker[i] = br * inv_dv;
      d_vtau_ker[i] = bt * inv_dv;
      const double vs2 = 2.0 * bs * inv_dv;
      d_h_grad[i] = vs2 * gx;
      d_h_grad[nfft + i] = vs2 * gy;
      d_h_grad[2 * nfft + i] = vs2 * gz;

      if (dE_deps6) {
        const double iso = -(br * rv + 2.0 * bs * sig + bt * d_tau[i]);
        const double gg[6] = {gx * gx, gy * gy, gz * gz, gy * gz, gx * gz, gx * gy};
        for (int c = 0; c < 6; ++c) acc[c] += ((c < 3) ? iso : 0.0) - 2.0 * bs * gg[c];
      }
    });
  } else {
    const double r_sum0 = st.r_sum[0], eps_r0 = st.eps_r[0], z2_avg0 = st.z2_avg[0];
    const double r_sum1 = st.r_sum[1], eps_r1 = st.eps_r[1], z2_avg1 = st.z2_avg[1];
    const double bz2_avg0 = bar_z2_avg[0], beps_r0 = bar_eps_r[0];
    const double bz2_avg1 = bar_z2_avg[1], beps_r1 = bar_eps_r[1];
    const i64 r_argmax0 = st.r_argmax[0], r_argmax1 = st.r_argmax[1];
    st_acc = reduce_sum<6>(dev, nfft, [=] __device__(i64 i, double* acc) {
      const double ra = fmax(d_rho[i], 0.0), rb = fmax(d_rho[nfft + i], 0.0);
      const double ta = d_tau[i], tb = d_tau[nfft + i];
      const double gax = d_grad[i], gay = d_grad[nfft + i], gaz = d_grad[2 * nfft + i];
      const double gbx = d_grad[3 * nfft + i], gby = d_grad[4 * nfft + i], gbz = d_grad[5 * nfft + i];
      const double saa = gax * gax + gay * gay + gaz * gaz;
      const double sbb = gbx * gbx + gby * gby + gbz * gbz;
      const double gtx = gax + gbx, gty = gay + gby, gtz = gaz + gbz;
      const double sig_t = gtx * gtx + gty * gty + gtz * gtz;

      double bra = 0.0, brb = 0.0, bsa = 0.0, bsb = 0.0, bta = 0.0, btb = 0.0;
      double b_rtot = 0.0, b_zeta = 0.0, b_sigt = 0.0, b_taut = 0.0;

      // 1. Per-spin w_pgg[0] and w_pgg[1]
      {
        const double z2a = d_z2[i];
        double bz2a = 0.0;
        if (r_sum0 > 1.0e-12) {
          const double den = ra + eps_r0;
          const double s_rho = ra / den;
          bz2a = d_bw[i] * s_rho + bz2_avg0 * (ra / r_sum0);
          if (d_rho[i] > 0.0) {
            bra += d_bw[i] * (z2a - z2_avg0) * (eps_r0 / (den * den)) + bz2_avg0 * ((z2a - z2_avg0) / r_sum0);
          }
          if (i == r_argmax0 && d_rho[i] > 0.0) bra += 1.0e-8 * beps_r0;
        }
        if (bz2a != 0.0 && ra > 1.0e-25) {
          const double tw = saa / (8.0 * ra);
          if (ta > tw && ta > 1.0e-25 && tw > 0.0) {
            const double z = tw / ta;
            const double dz2_dtw = 2.0 * z / ta;
            bra += bz2a * dz2_dtw * (-tw / ra);
            bsa += bz2a * dz2_dtw * (1.0 / (8.0 * ra));
            bta += bz2a * (-2.0 * z * z / ta);
          }
        }
      }
      {
        const double z2b = d_z2[nfft + i];
        double bz2b = 0.0;
        if (r_sum1 > 1.0e-12) {
          const double den = rb + eps_r1;
          const double s_rho = rb / den;
          bz2b = d_bw[nfft + i] * s_rho + bz2_avg1 * (rb / r_sum1);
          if (d_rho[nfft + i] > 0.0) {
            brb += d_bw[nfft + i] * (z2b - z2_avg1) * (eps_r1 / (den * den)) + bz2_avg1 * ((z2b - z2_avg1) / r_sum1);
          }
          if (i == r_argmax1 && d_rho[nfft + i] > 0.0) brb += 1.0e-8 * beps_r1;
        }
        if (bz2b != 0.0 && rb > 1.0e-25) {
          const double tw = sbb / (8.0 * rb);
          if (tb > tw && tb > 1.0e-25 && tw > 0.0) {
            const double z = tw / tb;
            const double dz2_dtw = 2.0 * z / tb;
            brb += bz2b * dz2_dtw * (-tw / rb);
            bsb += bz2b * dz2_dtw * (1.0 / (8.0 * rb));
            btb += bz2b * (-2.0 * z * z / tb);
          }
        }
      }

      // 2. Total f_ueg(ra, rb, sig_t, ta + tb)
      const double rtot = ra + rb;
      const double bf = d_bar_fueg[i];
      if (rtot > 1.0e-14 && bf != 0.0) {
        const double tau_wt = sig_t / (8.0 * rtot);
        const double tau_tot_raw = ta + tb;
        const double tau_t = fmax(tau_tot_raw, tau_wt);
        const double zt = (tau_t > 1.0e-25) ? fmin(fmax(tau_wt / tau_t, 0.0), 1.0) : 1.0;
        const double z_tot2 = zt * zt;

        const double r13 = cbrt(rtot);
        const double rs_raw = kRsC / r13;
        const double rs = fmin(fmax(rs_raw, 0.05), 50.0);
        const double zeta = fmin(fmax((ra - rb) / rtot, -1.0), 1.0);
        const double f_plus = v7_ueg::f_xc_lr_ueg(rs, zeta, omega_lo);
        const double r83 = rtot * rtot * r13 * r13;
        const double s2_raw = (rtot > 1.0e-16) ? (sig_t / (kSDenom * r83)) : 1.0e6;
        const double s2 = fmin(s2_raw, 1.0e6);
        const double gd_base = 1.0 + c_s * s2;
        const double grad_damp = 1.0 / (gd_base * gd_base);
        const double vf_den = rtot + 1.0e-5;
        const double vf = rtot / vf_den;
        const double vf2 = vf * vf;

        const double b_ztot2 = -bf * grad_damp * vf2 * f_plus;
        const double d_vf2_dr = 2.0 * vf * (1.0e-5 / (vf_den * vf_den));
        b_rtot += bf * (1.0 - z_tot2) * grad_damp * d_vf2_dr * f_plus;

        if (rs_raw > 0.05 && rs_raw < 50.0) {
          const double hrs = 1.0e-6 * rs;
          const double df_drs = (v7_ueg::f_xc_lr_ueg(rs + hrs, zeta, omega_lo) -
                                 v7_ueg::f_xc_lr_ueg(rs - hrs, zeta, omega_lo)) / (2.0 * hrs);
          b_rtot += bf * (1.0 - z_tot2) * grad_damp * vf2 * df_drs * (-rs / (3.0 * rtot));
        }
        if (1.0 - fabs(zeta) > 1.0e-10) {
          const double hz = fmin(1.0e-6, 0.25 * (1.0 - fabs(zeta)));
          const double df_dz = (v7_ueg::f_xc_lr_ueg(rs, zeta + hz, omega_lo) -
                                v7_ueg::f_xc_lr_ueg(rs, zeta - hz, omega_lo)) / (2.0 * hz);
          b_zeta += bf * (1.0 - z_tot2) * grad_damp * vf2 * df_dz;
        }
        if (rtot > 1.0e-16 && s2_raw < 1.0e6) {
          const double dgd_ds2 = -2.0 * c_s / (gd_base * gd_base * gd_base);
          const double b_s2 = bf * (1.0 - z_tot2) * dgd_ds2 * vf2 * f_plus;
          b_sigt += b_s2 / (kSDenom * r83);
          b_rtot += b_s2 * (-(8.0 / 3.0) * s2_raw / rtot);
        }
        if (b_ztot2 != 0.0 && tau_tot_raw > tau_wt && tau_tot_raw > 1.0e-25 && tau_wt > 0.0) {
          const double z = tau_wt / tau_tot_raw;
          const double dz2_dtw = 2.0 * z / tau_tot_raw;
          b_rtot += b_ztot2 * dz2_dtw * (-tau_wt / rtot);
          b_sigt += b_ztot2 * dz2_dtw * (1.0 / (8.0 * rtot));
          b_taut += b_ztot2 * (-2.0 * z * z / tau_tot_raw);
        }

        if (d_rho[i] > 0.0) bra += b_rtot + b_zeta * ((1.0 - zeta) / rtot);
        if (d_rho[nfft + i] > 0.0) brb += b_rtot - b_zeta * ((1.0 + zeta) / rtot);
        bta += b_taut;
        btb += b_taut;
      }

      d_v_ker[i] = bra * inv_dv;
      d_v_ker[nfft + i] = brb * inv_dv;
      d_vtau_ker[i] = bta * inv_dv;
      d_vtau_ker[nfft + i] = btb * inv_dv;
      const double c_a = 2.0 * bsa * inv_dv, c_b = 2.0 * bsb * inv_dv, c_t = 2.0 * b_sigt * inv_dv;
      d_h_grad[i] = c_a * gax + c_t * gtx;
      d_h_grad[nfft + i] = c_a * gay + c_t * gty;
      d_h_grad[2 * nfft + i] = c_a * gaz + c_t * gtz;
      d_h_grad[3 * nfft + i] = c_b * gbx + c_t * gtx;
      d_h_grad[4 * nfft + i] = c_b * gby + c_t * gty;
      d_h_grad[5 * nfft + i] = c_b * gbz + c_t * gtz;

      if (dE_deps6) {
        const double iso = -(bra * ra + brb * rb + 2.0 * (bsa * saa + bsb * sbb + b_sigt * sig_t) +
                             bta * ta + btb * tb);
        const double gga[6] = {gax * gax, gay * gay, gaz * gaz, gay * gaz, gax * gaz, gax * gay};
        const double ggb[6] = {gbx * gbx, gby * gby, gbz * gbz, gby * gbz, gbx * gbz, gbx * gby};
        const double ggt[6] = {gtx * gtx, gty * gty, gtz * gtz, gty * gtz, gtx * gtz, gtx * gty};
        for (int c = 0; c < 6; ++c) {
          acc[c] += ((c < 3) ? iso : 0.0) - 2.0 * (bsa * gga[c] + bsb * ggb[c] + b_sigt * ggt[c]);
        }
      }
    });
  }

  c64* d_dg = ar.alloc<c64>(ng);
  double* d_div = ar.alloc<double>(nfft);
  for (int sp = 0; sp < nspin; ++sp) {
    fine.div_r_to_g(d_h_grad + static_cast<i64>(sp) * 3 * nfft, d_dg);
    fine.g_to_r(d_dg, d_div);
    double* vk_s = d_v_ker + static_cast<i64>(sp) * nfft;
    parallel_for(dev, nfft, [=] __device__(i64 i) { vk_s[i] -= d_div[i]; });
  }

  if (dE_deps6) {
    double t6[6];
    weighted_tau_strain(dev, *s.wfft, nspin, d_psi, nb, d_w_occ, d_vtau_ker, t6);
    for (int c = 0; c < 6; ++c) dE_deps6[c] += st_acc[c] - t6[c];
  }
}

// Spectral Daleckii-Krein pullback of RKS Dyson body:
//   E = -w_fac * Tr( (S V S) * f(S K1 S) ),   S = Pi^{1/2} (cutoff tol * max(1, p_max))
// Outputs exact Hermitian (bar_Pi, bar_V_diag, bar_K1, optional bar_V_full) added to caller buffers!
double dyson_body_rks_forward_and_pullback(Device& dev, int ng, double w_fac,
                                           const c64* d_Pi, const double* d_vlr,
                                           const c64* d_V, const c64* d_K1,
                                           c64* d_bar_Pi, double* d_bar_V_diag, c64* d_bar_K1,
                                           c64* d_bar_V_full = nullptr) {
  if (ng <= 0) return 0.0;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 n64 = ng, nn = n64 * n64;

  // 1. Eigendecomposition of Pi = U_pi * diag(p) * U_pi^H -> S = Pi^{1/2}
  c64* d_Upi = ar.alloc<c64>(nn);
  double* d_p = ar.alloc<double>(ng);
  dev.copy(d_Upi, d_Pi, static_cast<std::size_t>(nn) * sizeof(c64));
  sym_herm(dev, d_Upi, ng, 1);
  heev_batched(dev, d_Upi, ng, d_p, 1, false);
  double pmax = 1.0;
  dev.download(&pmax, d_p + (ng - 1), sizeof(double));
  const double pcut = 1.0e-13 * std::max(1.0, pmax);

  c64* d_Us = ar.alloc<c64>(nn);
  c64* d_S = ar.alloc<c64>(nn);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const double ev = d_p[idx / n64];
    d_Us[idx] = d_Upi[idx] * ((ev > pcut) ? sqrt(sqrt(ev)) : 0.0);
  });
  gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_Us, ng, 0, d_Us, ng, 0, c64{0.0, 0.0}, d_S, ng, 0, 1);
  sym_herm(dev, d_S, ng, 1);

  // 2. A = S V S, X = S K1 S = Q diag(x) Q^H
  c64* d_tmp = ar.alloc<c64>(nn);
  c64* d_A = ar.alloc<c64>(nn);
  c64* d_Q = ar.alloc<c64>(nn);
  double* d_x = ar.alloc<double>(ng);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_S, ng, 0, d_V, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_S, ng, 0, c64{0.0, 0.0}, d_A, ng, 0, 1);
  sym_herm(dev, d_A, ng, 1);

  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_S, ng, 0, d_K1, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_S, ng, 0, c64{0.0, 0.0}, d_Q, ng, 0, 1);
  sym_herm(dev, d_Q, ng, 1);
  heev_batched(dev, d_Q, ng, d_x, 1, false);

  // A_tilde = Q^H A Q
  c64* d_At = ar.alloc<c64>(nn);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_A, ng, 0, d_Q, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'C', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Q, ng, 0, d_tmp, ng, 0, c64{0.0, 0.0}, d_At, ng, 0, 1);

  const auto e_acc = reduce_sum<1>(dev, n64, [=] __device__(i64 r, double* acc) {
    const double fx = dyson_f_pos_g(fmax(d_x[r], 0.0));
    if (fx > 0.0) acc[0] += fx * d_At[r + r * n64].re;
  });
  const double energy = -w_fac * e_acc[0];

  // 3. Pullback to bar_A = -w_fac * Q diag(f(x)) Q^H, bar_X = -w_fac * Q (At .* D_f) Q^H
  c64* d_barA = ar.alloc<c64>(nn);
  c64* d_barX = ar.alloc<c64>(nn);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const double fx = dyson_f_pos_g(fmax(d_x[idx / n64], 0.0));
    d_tmp[idx] = d_Q[idx] * (-w_fac * fx);
  });
  gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Q, ng, 0, c64{0.0, 0.0}, d_barA, ng, 0, 1);
  sym_herm(dev, d_barA, ng, 1);

  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 r = idx % n64, c = idx / n64;
    const double xi = d_x[r], xj = d_x[c];
    const double fi = dyson_f_pos_g(fmax(xi, 0.0));
    const double fj = dyson_f_pos_g(fmax(xj, 0.0));
    double dij = 0.0;
    if (fabs(xi - xj) < 1.0e-8) {
      dij = (xi > 0.0) ? dyson_df_pos_g(xi) : 0.0;
    } else {
      dij = (fi - fj) / (xi - xj);
    }
    d_At[idx] = d_At[idx] * (-w_fac * dij);
  });
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Q, ng, 0, d_At, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Q, ng, 0, c64{0.0, 0.0}, d_barX, ng, 0, 1);
  sym_herm(dev, d_barX, ng, 1);

  // 4. bar_V += S bar_A S (diagonal and/or full), bar_K1 += S bar_X S
  if (d_bar_V_diag || d_bar_V_full) {
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_S, ng, 0, d_barA, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    c64* d_bv = ar.alloc<c64>(nn);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_S, ng, 0, c64{0.0, 0.0}, d_bv, ng, 0, 1);
    if (d_bar_V_diag) {
      parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_bv[g + g * n64].re; });
    }
    if (d_bar_V_full) {
      parallel_for(dev, nn, [=] __device__(i64 idx) { d_bar_V_full[idx] += d_bv[idx]; });
    }
  }
  if (d_bar_K1) {
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_S, ng, 0, d_barX, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_S, ng, 0, c64{1.0, 0.0}, d_bar_K1, ng, 0, 1);
  }

  // 5. bar_S = bar_A S V + V S bar_A + bar_X S K1 + K1 S bar_X -> Daleckii-Krein pullback through S = Pi^{1/2}
  c64* d_barS = ar.alloc<c64>(nn);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_barA, ng, 0, d_S, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_V, ng, 0, c64{0.0, 0.0}, d_barS, ng, 0, 1);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_barX, ng, 0, d_S, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_K1, ng, 0, c64{1.0, 0.0}, d_barS, ng, 0, 1);
  // Symmetrize: barS_herm = barS + barS^H
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 r = idx % n64, c = idx / n64;
    if (r <= c) {
      const i64 j = c + r * n64;
      const c64 v = d_barS[idx] + conj(d_barS[j]);
      d_barS[idx] = v;
      d_barS[j] = conj(v);
    }
  });

  // Transform to Pi eigenbasis and divide by (sqrt(p_i) + sqrt(p_j))
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_barS, ng, 0, d_Upi, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'C', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Upi, ng, 0, d_tmp, ng, 0, c64{0.0, 0.0}, d_At, ng, 0, 1);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 r = idx % n64, c = idx / n64;
    const double si = (d_p[r] > pcut) ? sqrt(d_p[r]) : 0.0;
    const double sj = (d_p[c] > pcut) ? sqrt(d_p[c]) : 0.0;
    const double den = si + sj;
    d_At[idx] = (den > 1.0e-14) ? (d_At[idx] * (1.0 / den)) : c64{0.0, 0.0};
  });
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Upi, ng, 0, d_At, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Upi, ng, 0, c64{1.0, 0.0}, d_bar_Pi, ng, 0, 1);
  (void)d_vlr;
  return energy;
}

// Spectral Daleckii-Krein pullback of UKS (2ng x 2ng) Dyson body:
//   E = -w_fac * Tr( A * f(X) ),  A = [Su; Sd] V [Su, Sd],  X = [[Su Kuu Su, Su Kud Sd], [Sd Kud Su, Sd Kdd Sd]],
//   Su = Pi_u^{1/2}, Sd = Pi_d^{1/2}.
// Outputs exact Hermitian (bar_Pi_u, bar_Pi_d, bar_V_diag, bar_V_full, bar_Kuu, bar_Kud, bar_Kdd) added to caller buffers!
double dyson_body_uks_forward_and_pullback(Device& dev, int ng, double w_fac,
                                           const c64* d_Pi_u, const c64* d_Pi_d,
                                           const c64* d_V, const c64* d_Kuu, const c64* d_Kud, const c64* d_Kdd,
                                           c64* d_bar_Pi_u, c64* d_bar_Pi_d,
                                           double* d_bar_V_diag, c64* d_bar_V_full,
                                           c64* d_bar_Kuu, c64* d_bar_Kud, c64* d_bar_Kdd) {
  if (ng <= 0) return 0.0;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 n64 = ng, nn = n64 * n64;
  const int n2 = 2 * ng;
  const i64 n2_64 = n2, n2n2 = n2_64 * n2_64;

  // 1. Eigendecomposition of Pi_u -> Su and Pi_d -> Sd
  auto sqrt_pi = [&](const c64* d_Pi, c64* d_U, double* d_p, c64* d_S, double& pcut_out) {
    dev.copy(d_U, d_Pi, static_cast<std::size_t>(nn) * sizeof(c64));
    sym_herm(dev, d_U, ng, 1);
    heev_batched(dev, d_U, ng, d_p, 1, false);
    double pmax = 1.0;
    dev.download(&pmax, d_p + (ng - 1), sizeof(double));
    const double pcut = 1.0e-13 * std::max(1.0, pmax);
    pcut_out = pcut;
    ArenaScope lsc(ar);
    c64* d_Us = ar.alloc<c64>(nn);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const double ev = d_p[idx / n64];
      d_Us[idx] = d_U[idx] * ((ev > pcut) ? sqrt(sqrt(ev)) : 0.0);
    });
    gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_Us, ng, 0, d_Us, ng, 0, c64{0.0, 0.0}, d_S, ng, 0, 1);
    sym_herm(dev, d_S, ng, 1);
  };

  c64* d_Uu = ar.alloc<c64>(nn);
  c64* d_Ud = ar.alloc<c64>(nn);
  double* d_pu = ar.alloc<double>(ng);
  double* d_pd = ar.alloc<double>(ng);
  c64* d_Su = ar.alloc<c64>(nn);
  c64* d_Sd = ar.alloc<c64>(nn);
  double pcut_u = 0.0, pcut_d = 0.0;
  sqrt_pi(d_Pi_u, d_Uu, d_pu, d_Su, pcut_u);
  sqrt_pi(d_Pi_d, d_Ud, d_pd, d_Sd, pcut_d);

  // 2. Build 2ng x 2ng Hermitian A = [Su; Sd] V [Su, Sd] and X = [[Su Kuu Su, Su Kud Sd], [Sd Kud Su, Sd Kdd Sd]]
  c64* d_tmp = ar.alloc<c64>(nn);
  c64* d_blk = ar.alloc<c64>(nn);
  c64* d_A = ar.alloc<c64>(n2n2);
  c64* d_Q = ar.alloc<c64>(n2n2);
  double* d_x = ar.alloc<double>(n2);

  auto place_diag = [&](c64* dst2, const c64* src, int off) {
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 r = idx % n64, c = idx / n64;
      dst2[(r + off) + (c + off) * n2_64] = src[idx];
    });
  };
  auto place_offdiag = [&](c64* dst2, const c64* src01) {
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 r = idx % n64, c = idx / n64;
      const c64 v = src01[idx];
      dst2[r + (c + n64) * n2_64] = v;
      dst2[(c + n64) + r * n2_64] = conj(v);
    });
  };

  // A blocks
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Su, ng, 0, d_V, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Su, ng, 0, c64{0.0, 0.0}, d_blk, ng, 0, 1);
  place_diag(d_A, d_blk, 0);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Sd, ng, 0, c64{0.0, 0.0}, d_blk, ng, 0, 1);
  place_offdiag(d_A, d_blk);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Sd, ng, 0, d_V, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Sd, ng, 0, c64{0.0, 0.0}, d_blk, ng, 0, 1);
  place_diag(d_A, d_blk, ng);
  sym_herm(dev, d_A, n2, 1);

  // X blocks
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Su, ng, 0, d_Kuu, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Su, ng, 0, c64{0.0, 0.0}, d_blk, ng, 0, 1);
  place_diag(d_Q, d_blk, 0);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Su, ng, 0, d_Kud, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Sd, ng, 0, c64{0.0, 0.0}, d_blk, ng, 0, 1);
  place_offdiag(d_Q, d_blk);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Sd, ng, 0, d_Kdd, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
  gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Sd, ng, 0, c64{0.0, 0.0}, d_blk, ng, 0, 1);
  place_diag(d_Q, d_blk, ng);
  sym_herm(dev, d_Q, n2, 1);
  heev_batched(dev, d_Q, n2, d_x, 1, false);

  // At = Q^H A Q
  c64* d_tmp2 = ar.alloc<c64>(n2n2);
  c64* d_At = ar.alloc<c64>(n2n2);
  gemm_batched(dev, 'N', 'N', n2, n2, n2, c64{1.0, 0.0}, d_A, n2, 0, d_Q, n2, 0, c64{0.0, 0.0}, d_tmp2, n2, 0, 1);
  gemm_batched(dev, 'C', 'N', n2, n2, n2, c64{1.0, 0.0}, d_Q, n2, 0, d_tmp2, n2, 0, c64{0.0, 0.0}, d_At, n2, 0, 1);

  double uks_xfloor = 0.0;
  if (const char* env_xf = std::getenv("LOUPDFT_V7_UKS_XFLOOR")) {
    uks_xfloor = std::clamp(std::atof(env_xf), -0.99, 0.0);
  }
  const auto e_acc = reduce_sum<1>(dev, n2_64, [=] __device__(i64 r, double* acc) {
    const double xc = fmax(d_x[r], uks_xfloor);
    const double fx = (uks_xfloor < 0.0) ? dyson_f_signed_g(xc) : dyson_f_pos_g(xc);
    if (fx != 0.0) acc[0] += fx * d_At[r + r * n2_64].re;
  });
  const double energy = -w_fac * e_acc[0];

  // 3. Pullback to 2ng x 2ng Hermitian bar_A and bar_X
  c64* d_barA = ar.alloc<c64>(n2n2);
  c64* d_barX = ar.alloc<c64>(n2n2);
  parallel_for(dev, n2n2, [=] __device__(i64 idx) {
    const double xc = fmax(d_x[idx / n2_64], uks_xfloor);
    const double fx = (uks_xfloor < 0.0) ? dyson_f_signed_g(xc) : dyson_f_pos_g(xc);
    d_tmp2[idx] = d_Q[idx] * (-w_fac * fx);
  });
  gemm_batched(dev, 'N', 'C', n2, n2, n2, c64{1.0, 0.0}, d_tmp2, n2, 0, d_Q, n2, 0, c64{0.0, 0.0}, d_barA, n2, 0, 1);
  sym_herm(dev, d_barA, n2, 1);

  parallel_for(dev, n2n2, [=] __device__(i64 idx) {
    const i64 r = idx % n2_64, c = idx / n2_64;
    const double xi = d_x[r], xj = d_x[c];
    const double xic = fmax(xi, uks_xfloor), xjc = fmax(xj, uks_xfloor);
    const double fi = (uks_xfloor < 0.0) ? dyson_f_signed_g(xic) : dyson_f_pos_g(xic);
    const double fj = (uks_xfloor < 0.0) ? dyson_f_signed_g(xjc) : dyson_f_pos_g(xjc);
    double dij = 0.0;
    if (fabs(xi - xj) < 1.0e-8) {
      if (xi > uks_xfloor) {
        dij = (uks_xfloor < 0.0) ? dyson_df_signed_g(xi) : dyson_df_pos_g(xi);
      }
    } else {
      dij = (fi - fj) / (xi - xj);
    }
    d_At[idx] = d_At[idx] * (-w_fac * dij);
  });
  gemm_batched(dev, 'N', 'N', n2, n2, n2, c64{1.0, 0.0}, d_Q, n2, 0, d_At, n2, 0, c64{0.0, 0.0}, d_tmp2, n2, 0, 1);
  gemm_batched(dev, 'N', 'C', n2, n2, n2, c64{1.0, 0.0}, d_tmp2, n2, 0, d_Q, n2, 0, c64{0.0, 0.0}, d_barX, n2, 0, 1);
  sym_herm(dev, d_barX, n2, 1);

  // Extract 4 ng x ng blocks of bar_A and bar_X
  c64* d_A00 = ar.alloc<c64>(nn);
  c64* d_A01 = ar.alloc<c64>(nn);
  c64* d_A10 = ar.alloc<c64>(nn);
  c64* d_A11 = ar.alloc<c64>(nn);
  c64* d_X00 = ar.alloc<c64>(nn);
  c64* d_X01 = ar.alloc<c64>(nn);
  c64* d_X10 = ar.alloc<c64>(nn);
  c64* d_X11 = ar.alloc<c64>(nn);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 r = idx % n64, c = idx / n64;
    d_A00[idx] = d_barA[r + c * n2_64];
    d_A01[idx] = d_barA[r + (c + n64) * n2_64];
    d_A10[idx] = d_barA[(r + n64) + c * n2_64];
    d_A11[idx] = d_barA[(r + n64) + (c + n64) * n2_64];
    d_X00[idx] = d_barX[r + c * n2_64];
    d_X01[idx] = d_barX[r + (c + n64) * n2_64];
    d_X10[idx] = d_barX[(r + n64) + c * n2_64];
    d_X11[idx] = d_barX[(r + n64) + (c + n64) * n2_64];
  });

  // 4. bar_V += Su A00 Su + Su A01 Sd + Sd A10 Su + Sd A11 Sd
  if (d_bar_V_diag || d_bar_V_full) {
    c64* d_bv = ar.alloc_zero<c64>(nn);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Su, ng, 0, d_A00, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Su, ng, 0, c64{1.0, 0.0}, d_bv, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Su, ng, 0, d_A01, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Sd, ng, 0, c64{1.0, 0.0}, d_bv, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Sd, ng, 0, d_A10, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Su, ng, 0, c64{1.0, 0.0}, d_bv, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Sd, ng, 0, d_A11, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Sd, ng, 0, c64{1.0, 0.0}, d_bv, ng, 0, 1);
    if (d_bar_V_diag) {
      parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_bv[g + g * n64].re; });
    }
    if (d_bar_V_full) {
      parallel_for(dev, nn, [=] __device__(i64 idx) { d_bar_V_full[idx] += d_bv[idx]; });
    }
  }

  // 5. bar_Kuu += Su X00 Su, bar_Kdd += Sd X11 Sd, bar_Kud += Su X01 Sd + Sd X10 Su
  if (d_bar_Kuu) {
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Su, ng, 0, d_X00, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Su, ng, 0, c64{1.0, 0.0}, d_bar_Kuu, ng, 0, 1);
  }
  if (d_bar_Kdd) {
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Sd, ng, 0, d_X11, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Sd, ng, 0, c64{1.0, 0.0}, d_bar_Kdd, ng, 0, 1);
  }
  if (d_bar_Kud) {
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Su, ng, 0, d_X01, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Sd, ng, 0, c64{1.0, 0.0}, d_bar_Kud, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Sd, ng, 0, d_X10, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Su, ng, 0, c64{1.0, 0.0}, d_bar_Kud, ng, 0, 1);
  }

  // 6. Pullback through Su = Pi_u^{1/2} and Sd = Pi_d^{1/2}
  auto pullback_sqrt = [&](const c64* d_Traw, const c64* d_U, const double* d_p, double pcut, c64* d_bar_Pi) {
    ArenaScope lsc(ar);
    c64* d_barS = ar.alloc<c64>(nn);
    c64* d_bt = ar.alloc<c64>(nn);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 r = idx % n64, c = idx / n64;
      d_barS[idx] = d_Traw[idx] + conj(d_Traw[c + r * n64]);
    });
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_barS, ng, 0, d_U, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'C', 'N', ng, ng, ng, c64{1.0, 0.0}, d_U, ng, 0, d_tmp, ng, 0, c64{0.0, 0.0}, d_bt, ng, 0, 1);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 r = idx % n64, c = idx / n64;
      const double si = (d_p[r] > pcut) ? sqrt(d_p[r]) : 0.0;
      const double sj = (d_p[c] > pcut) ? sqrt(d_p[c]) : 0.0;
      const double den = si + sj;
      d_bt[idx] = (den > 1.0e-14) ? (d_bt[idx] * (1.0 / den)) : c64{0.0, 0.0};
    });
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_U, ng, 0, d_bt, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_U, ng, 0, c64{1.0, 0.0}, d_bar_Pi, ng, 0, 1);
  };

  if (d_bar_Pi_u) {
    // T_u = (A00 Su + A01 Sd) V + X00 Su Kuu + X01 Sd Kud
    c64* d_Tu = ar.alloc<c64>(nn);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_A00, ng, 0, d_Su, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_A01, ng, 0, d_Sd, ng, 0, c64{1.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_V, ng, 0, c64{0.0, 0.0}, d_Tu, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_X00, ng, 0, d_Su, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Kuu, ng, 0, c64{1.0, 0.0}, d_Tu, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_X01, ng, 0, d_Sd, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Kud, ng, 0, c64{1.0, 0.0}, d_Tu, ng, 0, 1);
    pullback_sqrt(d_Tu, d_Uu, d_pu, pcut_u, d_bar_Pi_u);
  }
  if (d_bar_Pi_d) {
    // T_d = (A11 Sd + A10 Su) V + X11 Sd Kdd + X10 Su Kud
    c64* d_Td = ar.alloc<c64>(nn);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_A11, ng, 0, d_Sd, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_A10, ng, 0, d_Su, ng, 0, c64{1.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_V, ng, 0, c64{0.0, 0.0}, d_Td, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_X11, ng, 0, d_Sd, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Kdd, ng, 0, c64{1.0, 0.0}, d_Td, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_X10, ng, 0, d_Su, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Kud, ng, 0, c64{1.0, 0.0}, d_Td, ng, 0, 1);
    pullback_sqrt(d_Td, d_Ud, d_pd, pcut_d, d_bar_Pi_d);
  }
  return energy;
}

// Exact pullback of dRPA body: E = w_fac * [ ln det(I + V^{1/2} Pi V^{1/2}) - Tr(V^{1/2} Pi V^{1/2}) ]
double drpa_body_forward_and_pullback(Device& dev, int ng, double w_fac,
                                      const c64* d_Pi, const double* d_vlr,
                                      c64* d_bar_Pi, double* d_bar_V_diag) {
  if (ng <= 0) return 0.0;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 n64 = ng, nn = n64 * n64;
  c64* d_B = ar.alloc<c64>(nn);
  double* d_ev = ar.alloc<double>(ng);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 r = idx % n64, c = idx / n64;
    d_B[idx] = d_Pi[idx] * sqrt(d_vlr[r] * d_vlr[c]);
  });
  sym_herm(dev, d_B, ng, 1);
  heev_batched(dev, d_B, ng, d_ev, 1, false);  // d_B holds U_B

  std::vector<double> h_ev(ng);
  dev.download(h_ev.data(), d_ev, h_ev.size() * sizeof(double));
  double e = 0.0;
  for (double x : h_ev) {
    if (x > 0.0) {
      if (x < 1.0e-4) e += -x * x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x)));
      else e += std::log1p(x) - x;
    }
  }
  e *= w_fac;

  // M_B = (I + B)^{-1} - I = U_B diag(-x/(1+x)) U_B^H
  c64* d_tmp = ar.alloc<c64>(nn);
  c64* d_MB = ar.alloc<c64>(nn);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const double x = fmax(d_ev[idx / n64], 0.0);
    d_tmp[idx] = d_B[idx] * (-w_fac * x / (1.0 + x));
  });
  gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_B, ng, 0, c64{0.0, 0.0}, d_MB, ng, 0, 1);

  // bar_Pi += V^{1/2} M_B V^{1/2}
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 r = idx % n64, c = idx / n64;
    d_bar_Pi[idx] += d_MB[idx] * sqrt(d_vlr[r] * d_vlr[c]);
  });

  // bar_V_diag[g] += (V^{-1/2} M_B V^{1/2} Pi)_{gg} = Re( sum_k M_B[g, k] sqrt(v_k / v_g) Pi[k, g] )
  // Wait: check! dE = w_fac * Tr( [(I+B)^{-1} - I] * d(V^{1/2} Pi V^{1/2}) )
  // For diagonal V: d(V^{1/2})_{gg} = dV_g / (2 sqrt(V_g)), so
  // bar_V_diag[g] = Re( (M_B * V^{1/2} * Pi)_{gg} ) / sqrt(V_g) = Re( sum_k M_B[g, k] * sqrt(v_k/v_g) * Pi[k, g] )!
  if (d_bar_V_diag) {
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 r = idx % n64, c = idx / n64;
      d_tmp[idx] = d_MB[idx] * sqrt(d_vlr[c] / d_vlr[r]);
    });
    const auto d_v = ar.alloc<c64>(nn);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Pi, ng, 0, c64{0.0, 0.0}, d_v, ng, 0, 1);
    parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_v[g + g * n64].re; });
  }
  return e;
}

// Compute eigendecomposition (d_eigU, d_ev) and PSD matrix square root d_S = (A)_+^{1/2}
// with exact cutoff tol * max(1, lmax) matching periodic_dyson_v7.cu::psd_sqrt_herm.
void psd_sqrt_herm_g(Device& dev, int n, const c64* d_A, c64* d_eigU, double* d_ev, c64* d_S,
                     double tol = 1.0e-13) {
  if (n <= 0) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 n64 = n, nn = n64 * n64;
  dev.copy(d_eigU, d_A, static_cast<std::size_t>(nn) * sizeof(c64));
  sym_herm(dev, d_eigU, n, 1);
  heev_batched(dev, d_eigU, n, d_ev, 1, false);
  double lmax = 1.0;
  dev.download(&lmax, d_ev + (n - 1), sizeof(double));
  const double cut = tol * std::max(1.0, lmax);
  c64* d_Us = ar.alloc<c64>(nn);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const double ev = d_ev[idx / n64];
    d_Us[idx] = d_eigU[idx] * ((ev > cut) ? sqrt(sqrt(ev)) : 0.0);
  });
  gemm_batched(dev, 'N', 'C', n, n, n, c64{1.0, 0.0}, d_Us, n, 0, d_Us, n, 0, c64{0.0, 0.0}, d_S, n, 0, 1);
  sym_herm(dev, d_S, n, 1);
}

// Exact Daleckii-Krein pullback of S = (A)_+^{1/2}: adds Hermitian pullback of d_bar_S into d_bar_A.
void pullback_psd_sqrt_herm_g(Device& dev, int n, const c64* d_eigU, const double* d_ev, double tol,
                              const c64* d_bar_S, c64* d_bar_A) {
  if (n <= 0) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 n64 = n, nn = n64 * n64;
  double lmax = 1.0;
  dev.download(&lmax, d_ev + (n - 1), sizeof(double));
  const double cut = tol * std::max(1.0, lmax);
  c64* d_bs = ar.alloc<c64>(nn);
  dev.copy(d_bs, d_bar_S, static_cast<std::size_t>(nn) * sizeof(c64));
  sym_herm(dev, d_bs, n, 1);
  c64* d_tmp = ar.alloc<c64>(nn);
  c64* d_bt = ar.alloc<c64>(nn);
  gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_bs, n, 0, d_eigU, n, 0, c64{0.0, 0.0}, d_tmp, n, 0, 1);
  gemm_batched(dev, 'C', 'N', n, n, n, c64{1.0, 0.0}, d_eigU, n, 0, d_tmp, n, 0, c64{0.0, 0.0}, d_bt, n, 0, 1);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 r = idx % n64, c = idx / n64;
    const double li = d_ev[r], lj = d_ev[c];
    const double si = (li > cut) ? sqrt(li) : 0.0;
    const double sj = (lj > cut) ? sqrt(lj) : 0.0;
    double dij = 0.0;
    if (li > cut && lj > cut) {
      dij = 1.0 / (si + sj);
    } else if (li > cut && lj <= cut) {
      dij = (fabs(li - lj) > 1.0e-14) ? (si / (li - lj)) : 0.0;
    } else if (lj > cut && li <= cut) {
      dij = (fabs(lj - li) > 1.0e-14) ? (sj / (lj - li)) : 0.0;
    }
    d_bt[idx] = d_bt[idx] * dij;
  });
  gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_eigU, n, 0, d_bt, n, 0, c64{0.0, 0.0}, d_tmp, n, 0, 1);
  gemm_batched(dev, 'N', 'C', n, n, n, c64{1.0, 0.0}, d_tmp, n, 0, d_eigU, n, 0, c64{1.0, 0.0}, d_bar_A, n, 0, 1);
}

// Forward & exact pullback of Periodic MR-OS-Ring at a single (q, iw) in Bloch-ISDF nmu-space:
//   nspin=1: w_fac * [ln det(I + a S Pi S) - 2 ln det(I + 0.5 a S Pi S)]
//   nspin=2: w_fac * [ln det(I + a S (Pi_u + Pi_d) S) - ln det(I + a S Pi_u S) - ln det(I + a S Pi_d S)]
// Adds Hermitian adjoints into (d_bar_Pi_u, d_bar_Pi_d, d_bar_Vmr_sq).
double mr_ring_isdf_forward_and_pullback(Device& dev, int nmu, int nspin, double w_fac, double alpha_mr,
                                         const c64* d_Vmr_sq, const c64* d_Pi_u, const c64* d_Pi_d,
                                         c64* d_bar_Pi_u, c64* d_bar_Pi_d, c64* d_bar_Vmr_sq) {
  if (nmu <= 0 || alpha_mr <= 0.0) return 0.0;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 n64 = nmu, nn = n64 * n64;
  c64* d_tmp = ar.alloc<c64>(nn);
  c64* d_B1 = ar.alloc<c64>(nn);
  double* d_ev = ar.alloc<double>(nmu);

  auto eval_B = [&](const c64* d_Pi, c64* d_B) {
    gemm_batched(dev, 'N', 'N', nmu, nmu, nmu, c64{1.0, 0.0}, d_Vmr_sq, nmu, 0, d_Pi, nmu, 0, c64{0.0, 0.0}, d_tmp, nmu, 0, 1);
    gemm_batched(dev, 'N', 'N', nmu, nmu, nmu, c64{1.0, 0.0}, d_tmp, nmu, 0, d_Vmr_sq, nmu, 0, c64{0.0, 0.0}, d_B, nmu, 0, 1);
    sym_herm(dev, d_B, nmu, 1);
  };
  auto accum_bar_pi_and_sv = [&](const c64* d_barB, const c64* d_Pi, c64* d_bar_Pi) {
    if (d_bar_Pi) {
      gemm_batched(dev, 'N', 'N', nmu, nmu, nmu, c64{1.0, 0.0}, d_Vmr_sq, nmu, 0, d_barB, nmu, 0, c64{0.0, 0.0}, d_tmp, nmu, 0, 1);
      gemm_batched(dev, 'N', 'N', nmu, nmu, nmu, c64{1.0, 0.0}, d_tmp, nmu, 0, d_Vmr_sq, nmu, 0, c64{1.0, 0.0}, d_bar_Pi, nmu, 0, 1);
    }
    if (d_bar_Vmr_sq) {
      c64* d_t2 = ar.alloc<c64>(nn);
      gemm_batched(dev, 'N', 'N', nmu, nmu, nmu, c64{1.0, 0.0}, d_barB, nmu, 0, d_Vmr_sq, nmu, 0, c64{0.0, 0.0}, d_tmp, nmu, 0, 1);
      gemm_batched(dev, 'N', 'N', nmu, nmu, nmu, c64{1.0, 0.0}, d_tmp, nmu, 0, d_Pi, nmu, 0, c64{0.0, 0.0}, d_t2, nmu, 0, 1);
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const i64 r = idx % n64, c = idx / n64;
        d_bar_Vmr_sq[idx] += d_t2[idx] + conj(d_t2[c + r * n64]);
      });
    }
  };

  if (nspin == 1) {
    eval_B(d_Pi_u, d_B1);
    heev_batched(dev, d_B1, nmu, d_ev, 1, false);
    std::vector<double> h_ev(nmu);
    dev.download(h_ev.data(), d_ev, h_ev.size() * sizeof(double));
    double e = 0.0;
    for (double x : h_ev) {
      const double xp = std::max(0.0, x);
      e += std::log1p(alpha_mr * xp) - 2.0 * std::log1p(0.5 * alpha_mr * xp);
    }
    e *= w_fac;
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const double x = fmax(0.0, d_ev[idx / n64]);
      const double df = (x > 0.0) ? (-0.5 * alpha_mr * alpha_mr * x / ((1.0 + alpha_mr * x) * (1.0 + 0.5 * alpha_mr * x))) : 0.0;
      d_tmp[idx] = d_B1[idx] * (w_fac * df);
    });
    c64* d_barB = ar.alloc<c64>(nn);
    gemm_batched(dev, 'N', 'C', nmu, nmu, nmu, c64{1.0, 0.0}, d_tmp, nmu, 0, d_B1, nmu, 0, c64{0.0, 0.0}, d_barB, nmu, 0, 1);
    sym_herm(dev, d_barB, nmu, 1);
    accum_bar_pi_and_sv(d_barB, d_Pi_u, d_bar_Pi_u);
    return e;
  }

  // nspin == 2
  c64* d_B2 = ar.alloc<c64>(nn);
  c64* d_Bt = ar.alloc<c64>(nn);
  eval_B(d_Pi_u, d_B1);
  eval_B(d_Pi_d, d_B2);
  parallel_for(dev, nn, [=] __device__(i64 i) { d_Bt[i] = d_B1[i] + d_B2[i]; });

  auto logdet_and_inv = [&](c64* d_B, c64* d_M_out) -> double {
    heev_batched(dev, d_B, nmu, d_ev, 1, false);
    std::vector<double> h_ev(nmu);
    dev.download(h_ev.data(), d_ev, h_ev.size() * sizeof(double));
    double ld = 0.0;
    for (double x : h_ev) ld += std::log1p(alpha_mr * std::max(0.0, x));
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const double x = fmax(0.0, d_ev[idx / n64]);
      d_tmp[idx] = d_B[idx] * (alpha_mr / (1.0 + alpha_mr * x));
    });
    gemm_batched(dev, 'N', 'C', nmu, nmu, nmu, c64{1.0, 0.0}, d_tmp, nmu, 0, d_B, nmu, 0, c64{0.0, 0.0}, d_M_out, nmu, 0, 1);
    sym_herm(dev, d_M_out, nmu, 1);
    return ld;
  };

  c64* d_Mt = ar.alloc<c64>(nn);
  c64* d_Mu = ar.alloc<c64>(nn);
  c64* d_Md = ar.alloc<c64>(nn);
  const double ld_t = logdet_and_inv(d_Bt, d_Mt);
  const double ld_u = logdet_and_inv(d_B1, d_Mu);
  const double ld_d = logdet_and_inv(d_B2, d_Md);
  const double e = w_fac * (ld_t - ld_u - ld_d);

  c64* d_barBu = ar.alloc<c64>(nn);
  c64* d_barBd = ar.alloc<c64>(nn);
  parallel_for(dev, nn, [=] __device__(i64 i) {
    d_barBu[i] = (d_Mt[i] - d_Mu[i]) * w_fac;
    d_barBd[i] = (d_Mt[i] - d_Md[i]) * w_fac;
  });
  accum_bar_pi_and_sv(d_barBu, d_Pi_u, d_bar_Pi_u);
  accum_bar_pi_and_sv(d_barBd, d_Pi_d, d_bar_Pi_d);
  return e;
}

// Project Hermitian n x n matrix d_pi orthogonal to unit real vector d_uhat: P Pi P, P = I - u u^T.
void project_out_real_unit_g(Device& dev, int n, c64* d_pi, const c64* d_uhat) {
  if (n <= 0 || !d_uhat) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  c64* d_v = ar.alloc<c64>(n);
  gemm_batched(dev, 'N', 'N', n, 1, n, c64{1.0, 0.0}, d_pi, n, 0, d_uhat, n, 0, c64{0.0, 0.0}, d_v, n, 0, 1);
  const auto s_acc = reduce_sum<1>(dev, n, [=] __device__(i64 i, double* acc) {
    acc[0] += d_uhat[i].re * d_v[i].re + d_uhat[i].im * d_v[i].im;
  });
  const double s = s_acc[0];
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 r = idx % n64, c = idx / n64;
    const c64 ur = d_uhat[r], uc = conj(d_uhat[c]);
    const c64 vr = d_v[r], vc = conj(d_v[c]);
    d_pi[idx] = d_pi[idx] - vr * uc - ur * vc + (ur * uc) * s;
  });
  sym_herm(dev, d_pi, n, 1);
}

// Exact reverse pullback of Pi_proj = P Pi_raw P (P = I - u u^T, u real unit vector):
//   d_bar_pi_raw += P * d_bar_pi_proj * P
//   h_bar_uhat   += -2 Re( d_bar_pi_proj * P * Pi_raw * u + Pi_raw * P * d_bar_pi_proj * u )
void pullback_project_out_real_unit_g(Device& dev, int n, const c64* d_pi_raw, const c64* d_uhat,
                                      const c64* d_bar_pi_proj, c64* d_bar_pi_raw,
                                      std::vector<double>& h_bar_uhat) {
  if (n <= 0 || !d_uhat) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 n64 = n, nn = n64 * n64;

  // 1. d_bar_pi_raw += P * B * P
  c64* d_pbp = ar.alloc<c64>(nn);
  dev.copy(d_pbp, d_bar_pi_proj, static_cast<std::size_t>(nn) * sizeof(c64));
  project_out_real_unit_g(dev, n, d_pbp, d_uhat);
  parallel_for(dev, nn, [=] __device__(i64 i) { d_bar_pi_raw[i] += d_pbp[i]; });

  // 2. h_bar_uhat += -2 Re( B * (P (A u)) + A * (P (B u)) )
  c64* d_au = ar.alloc<c64>(n);
  c64* d_bu = ar.alloc<c64>(n);
  c64* d_v1 = ar.alloc<c64>(n);
  c64* d_v2 = ar.alloc<c64>(n);
  gemm_batched(dev, 'N', 'N', n, 1, n, c64{1.0, 0.0}, d_pi_raw, n, 0, d_uhat, n, 0, c64{0.0, 0.0}, d_au, n, 0, 1);
  gemm_batched(dev, 'N', 'N', n, 1, n, c64{1.0, 0.0}, d_bar_pi_proj, n, 0, d_uhat, n, 0, c64{0.0, 0.0}, d_bu, n, 0, 1);
  const auto dots = reduce_sum<2>(dev, n, [=] __device__(i64 i, double* acc) {
    acc[0] += d_uhat[i].re * d_au[i].re;
    acc[1] += d_uhat[i].re * d_bu[i].re;
  });
  const double uau = dots[0], ubu = dots[1];
  parallel_for(dev, n, [=] __device__(i64 i) {
    d_au[i] = d_au[i] - d_uhat[i] * uau;
    d_bu[i] = d_bu[i] - d_uhat[i] * ubu;
  });
  gemm_batched(dev, 'N', 'N', n, 1, n, c64{1.0, 0.0}, d_bar_pi_proj, n, 0, d_au, n, 0, c64{0.0, 0.0}, d_v1, n, 0, 1);
  gemm_batched(dev, 'N', 'N', n, 1, n, c64{1.0, 0.0}, d_pi_raw, n, 0, d_bu, n, 0, c64{0.0, 0.0}, d_v2, n, 0, 1);
  std::vector<c64> h1(n), h2(n);
  dev.download(h1.data(), d_v1, h1.size() * sizeof(c64));
  dev.download(h2.data(), d_v2, h2.size() * sizeof(c64));
  for (int i = 0; i < n; ++i) h_bar_uhat[i] += -2.0 * (h1[i].re + h2[i].re);
}

// Helper: contract strain derivative of NonlocalProjectors::gradient_table (dB_a, a=0,1,2) against
// adjoint Y_dB[3][nk][nproj][npw]:
//   out6[c] = sum_{a=0..2} 2 Re sum_{k,p,G} conj(Y_dB[a,k,p,G]) * (d (dB_a) / d eps_c)[k,p,G]
// Evaluates exact 6-point Lagrange radial spline + solid harmonics derivative using central FD in q (h = 1e-5).
void contract_grad_table_strain(System& s, const c64* d_y_db3, double out6[6]) {
  for (int c = 0; c < 6; ++c) out6[c] = 0.0;
  const NonlocalProjectors& nl = *s.nonlocal;
  const int nproj = nl.nproj();
  if (nproj == 0) return;

  Device& dev = *s.dev;
  const PwBasis& wb = *s.basis;
  const int nk = wb.nk(), npw = wb.npw_pad(), natoms = s.atoms->natoms();
  const double pref = kFourPi / std::sqrt(wb.lattice().volume());

  // Reconstruct per-projector (atom, global beta index, l, lm) from public s.species & s.tables
  std::vector<i32> h_atom, h_beta, h_l, h_lm;
  h_atom.reserve(nproj);
  h_beta.reserve(nproj);
  h_l.reserve(nproj);
  h_lm.reserve(nproj);
  for (int a = 0; a < natoms; ++a) {
    const int sp_i = s.atom_species[a];
    const Species& sp = s.species[sp_i];
    const int boff = s.tables->beta_offset(sp_i);
    for (int b = 0; b < sp.nbeta(); ++b) {
      const int l = sp.betas[b].l;
      for (int m = -l; m <= l; ++m) {
        h_atom.push_back(a);
        h_beta.push_back(boff + b);
        h_l.push_back(l);
        h_lm.push_back(l * l + l + m);
      }
    }
  }
  LDFT_REQUIRE(static_cast<int>(h_atom.size()) == nproj, "contract_grad_table_strain: projector count mismatch");

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  i32* d_pa = ar.alloc<i32>(nproj);
  i32* d_pb = ar.alloc<i32>(nproj);
  i32* d_pl = ar.alloc<i32>(nproj);
  i32* d_plm = ar.alloc<i32>(nproj);
  dev.upload(d_pa, h_atom.data(), h_atom.size() * sizeof(i32));
  dev.upload(d_pb, h_beta.data(), h_beta.size() * sizeof(i32));
  dev.upload(d_pl, h_l.data(), h_l.size() * sizeof(i32));
  dev.upload(d_plm, h_lm.data(), h_lm.size() * sizeof(i32));

  const double* kpg = wb.d_kpg();
  const i32* fidx = wb.d_fft_index();
  const double* cart = s.atoms->d_cart();
  const BetaView* betas = s.tables->d_betas();
  const i64 stride = static_cast<i64>(nk) * nproj * npw;

  const auto sum = reduce_sum<6>(dev, stride, [=] __device__(i64 i, double* acc) {
    const int g = static_cast<int>(i % npw);
    const int p = static_cast<int>((i / npw) % nproj);
    const int ik = static_cast<int>(i / (static_cast<i64>(npw) * nproj));
    const i64 kg = static_cast<i64>(ik) * npw + g;
    if (fidx[kg] < 0) return;

    const double qv[3] = {kpg[3 * kg], kpg[3 * kg + 1], kpg[3 * kg + 2]};
    const int l = d_pl[p], lm = d_plm[p];
    const RadialTableView tab = betas[d_pb[p]].table;

    auto eval_df = [&](double qx, double qy, double qz, double df_out[3]) {
      df_out[0] = df_out[1] = df_out[2] = 0.0;
      const double q = sqrt(qx * qx + qy * qy + qz * qz);
      double drad = 0.0;
      const double rad = table_eval(tab, q, &drad);
      if (q > 1.0e-10) {
        double y[16], dy[48];
        solid_harmonics(l, qx, qy, qz, y);
        solid_harmonics_grad(l, qx, qy, qz, dy);
        double ql = 1.0;
        for (int j = 0; j < l; ++j) ql *= q;
        const double c = rad / ql, dc = (drad - l * rad / q) / ql;
        df_out[0] = dc * (qx / q) * y[lm] + c * dy[3 * lm + 0];
        df_out[1] = dc * (qy / q) * y[lm] + c * dy[3 * lm + 1];
        df_out[2] = dc * (qz / q) * y[lm] + c * dy[3 * lm + 2];
      } else if (l == 1) {
        double dy[12];
        solid_harmonics_grad(1, 0.0, 0.0, 0.0, dy);
        df_out[0] = drad * dy[3 * lm + 0];
        df_out[1] = drad * dy[3 * lm + 1];
        df_out[2] = drad * dy[3 * lm + 2];
      }
    };

    double df0[3];
    eval_df(qv[0], qv[1], qv[2], df0);
    // d2f[dir_gamma][comp_a] = d(df_a) / dq_gamma via central FD (h = 1e-5)
    const double hq = 1.0e-5;
    double d2f[3][3];
    for (int gam = 0; gam < 3; ++gam) {
      double qp[3] = {qv[0], qv[1], qv[2]};
      double qm[3] = {qv[0], qv[1], qv[2]};
      qp[gam] += hq;
      qm[gam] -= hq;
      double fp[3], fm[3];
      eval_df(qp[0], qp[1], qp[2], fp);
      eval_df(qm[0], qm[1], qm[2], fm);
      for (int a = 0; a < 3; ++a) d2f[gam][a] = (fp[a] - fm[a]) / (2.0 * hq);
    }

    const int at = d_pa[p];
    double sn, cs;
    sincos(-(qv[0] * cart[3 * at] + qv[1] * cart[3 * at + 1] + qv[2] * cart[3 * at + 2]), &sn, &cs);
    c64 v;
    switch (l & 3) {
      case 0: v = c64{cs, sn}; break;
      case 1: v = c64{sn, -cs}; break;
      case 2: v = c64{-cs, -sn}; break;
      default: v = c64{-sn, cs}; break;
    }

    for (int a = 0; a < 3; ++a) {
      const c64 w = d_y_db3[a * stride + i];
      const double fac = 2.0 * pref * (v.re * w.re + v.im * w.im);
      const int row6[6] = {0, 1, 2, 1, 0, 0}, col6[6] = {0, 1, 2, 2, 2, 1};
      for (int c = 0; c < 6; ++c) {
        const int ea = row6[c], eb = col6[c];
        acc[c] += fac * (-(ea == eb ? 0.5 * df0[a] : 0.0) -
                         0.5 * (qv[eb] * d2f[ea][a] + qv[ea] * d2f[eb][a]));
      }
    }
  });
  for (int c = 0; c < 6; ++c) out6[c] = sum[c];
}

// =============================================================================
// Section 6: Marzari-Vanderbilt Quantum Metric & LR-EXX Quadrupole Pullback
// =============================================================================

double qmetric_quadrupole_forward_and_pullback(System& s, int nspin, const c64* d_psi, int nb, const int nocc_sp[2],
                                               const Index& mesh, const std::vector<Index>& kpos,
                                               const std::vector<int>& kslot, double omega_lo,
                                               bool apply_quad, c64* d_g_ket, double* dE_deps6) {
  if (omega_lo <= 0.0 || (nocc_sp[0] <= 0 && (nspin < 2 || nocc_sp[1] <= 0))) return 0.0;
  Device& dev = *s.dev;
  const PwBasis& full = *s.basis;
  const int nk = full.nk(), npw = full.npw_pad();
  const i64 sw = static_cast<i64>(nb) * npw;
  const double g_s = 2.0 / static_cast<double>(nspin);

  const auto chi_q = exchange_quadrupole_zero_mode(s.lat, mesh, omega_lo);

  // Strain derivative of chi_quad[a][b](eps) via 4th-order Richardson FD on 3x3 lattice (< 1 ms, ~1e-14 accuracy!)
  double dchi_q[6][3][3] = {};
  if (apply_quad && dE_deps6) {
    auto strained_lat = [&](int comp, double h) {
      Mat3 e{};
      const int a = kRow6[comp], b = kCol6[comp];
      if (a == b) {
        e.m[a][a] = h;
      } else {
        e.m[a][b] = 0.5 * h;
        e.m[b][a] = 0.5 * h;
      }
      Mat3 A_new{};
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          double v = s.lat.a().m[i][j];
          for (int k = 0; k < 3; ++k) v += s.lat.a().m[i][k] * e.m[j][k];
          A_new.m[i][j] = v;
        }
      return Lattice(A_new);
    };
    const double h1 = 1.0e-4, h2 = 0.5e-4;
    for (int c = 0; c < 6; ++c) {
      const auto p1 = exchange_quadrupole_zero_mode(strained_lat(c, +h1), mesh, omega_lo);
      const auto m1 = exchange_quadrupole_zero_mode(strained_lat(c, -h1), mesh, omega_lo);
      const auto p2 = exchange_quadrupole_zero_mode(strained_lat(c, +h2), mesh, omega_lo);
      const auto m2 = exchange_quadrupole_zero_mode(strained_lat(c, -h2), mesh, omega_lo);
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
          const double d1 = (p1[a][b] - m1[a][b]) / (2.0 * h1);
          const double d2 = (p2[a][b] - m2[a][b]) / (2.0 * h2);
          dchi_q[c][a][b] = (4.0 * d2 - d1) / 3.0;
        }
    }
  }

  std::vector<ExchangeBounds> kbounds(nk);
  std::vector<std::array<int, 3>> kspan(nk);
  std::vector<std::vector<int>> kbox(nk);
  for (int k = 0; k < nk; ++k) {
    const GSphere& spk = full.sphere(k);
    kbounds[k] = exchange_support(spk);
    for (int c = 0; c < 3; ++c) kspan[k][c] = kbounds[k].hi[c] - kbounds[k].lo[c] + 1;
    kbox[k].assign(static_cast<std::size_t>(kspan[k][0]) * kspan[k][1] * kspan[k][2], -1);
    for (int g = 0; g < spk.n(); ++g) {
      const int i0 = spk.miller[3 * g] - kbounds[k].lo[0];
      const int i1 = spk.miller[3 * g + 1] - kbounds[k].lo[1];
      const int i2 = spk.miller[3 * g + 2] - kbounds[k].lo[2];
      kbox[k][(static_cast<std::size_t>(i0) * kspan[k][1] + i1) * kspan[k][2] + i2] = g;
    }
  }

  const Lattice sphere_lat = s.have_basis_cell ? Lattice(s.basis_cell) : full.lattice();
  const Mat3& Bmat = sphere_lat.b();
  Vec3 qvec[3];
  for (int i = 0; i < 3; ++i)
    qvec[i] = {{Bmat.m[i][0] / mesh[i], Bmat.m[i][1] / mesh[i], Bmat.m[i][2] / mesh[i]}};
  const int sgn_pair[3] = {
      dot(qvec[0], qvec[1]) > 0.0 ? -1 : 1,
      dot(qvec[0], qvec[2]) > 0.0 ? -1 : 1,
      dot(qvec[1], qvec[2]) > 0.0 ? -1 : 1,
  };
  const Index steps[6] = {
      {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
      {1, sgn_pair[0], 0}, {1, 0, sgn_pair[1]}, {0, 1, sgn_pair[2]},
  };

  const int no_max = std::max(nocc_sp[0], nspin == 2 ? nocc_sp[1] : 0);
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  i32* d_map = ar.alloc<i32>(static_cast<i64>(nk) * npw);
  i32* d_kp = ar.alloc<i32>(nk);
  c64* d_sh = ar.alloc<c64>(static_cast<i64>(nk) * no_max * npw);
  c64* d_M = ar.alloc<c64>(static_cast<i64>(nk) * no_max * no_max);
  c64* d_G = ar.alloc<c64>(static_cast<i64>(nk) * no_max * no_max);
  double* d_lam = ar.alloc<double>(static_cast<i64>(nk) * no_max);

  std::vector<std::vector<i32>> all_maps(6, std::vector<i32>(static_cast<std::size_t>(nk) * npw, -1));
  std::vector<std::vector<i32>> all_kps(6, std::vector<i32>(nk));
  std::vector<double> h_lam(static_cast<std::size_t>(nk) * no_max);
  double y_step[6] = {};

  for (int d = 0; d < 6; ++d) {
    auto& h_map = all_maps[d];
    auto& h_kp = all_kps[d];
    for (int k = 0; k < nk; ++k) {
      Index pkp{};
      for (int c = 0; c < 3; ++c) pkp[c] = wrap_mod(kpos[k][c] + steps[d][c], mesh[c]);
      const int kp = kslot[(pkp[0] * mesh[1] + pkp[1]) * mesh[2] + pkp[2]];
      h_kp[k] = kp;
      int fold[3];
      for (int c = 0; c < 3; ++c) {
        fold[c] = static_cast<int>(std::llround(
            full.kfrac()[k][c] + static_cast<double>(steps[d][c]) / mesh[c] - full.kfrac()[kp][c]));
      }
      const GSphere& spk = full.sphere(k);
      const auto& kb = kbounds[kp];
      const auto& ks = kspan[kp];
      const auto& bx = kbox[kp];
      for (int g = 0; g < spk.n(); ++g) {
        const int m0 = spk.miller[3 * g] + fold[0];
        const int m1 = spk.miller[3 * g + 1] + fold[1];
        const int m2 = spk.miller[3 * g + 2] + fold[2];
        if (m0 >= kb.lo[0] && m0 <= kb.hi[0] && m1 >= kb.lo[1] && m1 <= kb.hi[1] &&
            m2 >= kb.lo[2] && m2 <= kb.hi[2]) {
          h_map[static_cast<std::size_t>(k) * npw + g] =
              bx[(static_cast<std::size_t>(m0 - kb.lo[0]) * ks[1] + (m1 - kb.lo[1])) * ks[2] + (m2 - kb.lo[2])];
        }
      }
    }
    dev.upload(d_map, h_map.data(), h_map.size() * sizeof(i32));
    dev.upload(d_kp, h_kp.data(), h_kp.size() * sizeof(i32));
    for (int sp = 0; sp < nspin; ++sp) {
      const int nocc = nocc_sp[sp];
      if (nocc <= 0) continue;
      const c64* psi_sp = d_psi + static_cast<i64>(sp) * nk * sw;
      const i64 s_sh = static_cast<i64>(nocc) * npw;
      const i64 sg = static_cast<i64>(nocc) * nocc;
      parallel_for(dev, static_cast<i64>(nk) * s_sh, [=] __device__(i64 i) {
        const i64 k = i / s_sh, rem = i - k * s_sh;
        const i64 b = rem / npw, g = rem - b * npw;
        const i32 gp = d_map[k * npw + g];
        d_sh[i] = (gp >= 0) ? psi_sp[static_cast<i64>(d_kp[k]) * sw + b * npw + gp] : c64{0.0, 0.0};
      });
      gemm_batched(dev, 'C', 'N', nocc, nocc, npw, c64{1.0, 0.0},
                   psi_sp, npw, sw, d_sh, npw, s_sh, c64{0.0, 0.0}, d_M, nocc, sg, nk);
      gemm_batched(dev, 'C', 'N', nocc, nocc, nocc, c64{1.0, 0.0},
                   d_M, nocc, sg, d_M, nocc, sg, c64{0.0, 0.0}, d_G, nocc, sg, nk);
      heev_batched(dev, d_G, nocc, d_lam, nk, false);
      dev.download(h_lam.data(), d_lam, static_cast<std::size_t>(nk) * nocc * sizeof(double));
      double sum_d = 0.0;
      for (int k = 0; k < nk; ++k)
        for (int i = 0; i < nocc; ++i)
          sum_d += -std::log(std::clamp(h_lam[static_cast<std::size_t>(k) * nocc + i], 1.0e-14, 1.0));
      y_step[d] += (g_s / static_cast<double>(nk)) * sum_d;
    }
  }

  double Ot[3][3] = {};
  Ot[0][0] = y_step[0];
  Ot[1][1] = y_step[1];
  Ot[2][2] = y_step[2];
  Ot[0][1] = Ot[1][0] = 0.5 * sgn_pair[0] * (y_step[3] - y_step[0] - y_step[1]);
  Ot[0][2] = Ot[2][0] = 0.5 * sgn_pair[1] * (y_step[4] - y_step[0] - y_step[2]);
  Ot[1][2] = Ot[2][1] = 0.5 * sgn_pair[2] * (y_step[5] - y_step[1] - y_step[2]);

  const Mat3& Amat = full.lattice().a();
  const double inv_4pi2 = 1.0 / (kTwoPi * kTwoPi);
  double qm[3][3] = {};
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      double acc = 0.0;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) acc += (mesh[i] * Amat.m[i][a]) * Ot[i][j] * (mesh[j] * Amat.m[j][b]);
      qm[a][b] = inv_4pi2 * acc;
    }

  double e_quad = 0.0;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) e_quad += 0.5 * qm[a][b] * chi_q[a][b];
  if (!apply_quad) return e_quad;

  if (dE_deps6) {
    for (int c = 0; c < 6; ++c) {
      double acc = 0.0;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) acc += 0.5 * qm[a][b] * dchi_q[c][a][b];
      const int ea = kRow6[c], eb = kCol6[c];
      double s_qm = 0.0;
      for (int k = 0; k < 3; ++k) s_qm += 0.5 * (qm[ea][k] * chi_q[k][eb] + qm[eb][k] * chi_q[k][ea]);
      dE_deps6[c] += acc + s_qm;
    }
  }

  double bar_Ot[3][3] = {};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double acc = 0.0;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) acc += 0.5 * chi_q[a][b] * inv_4pi2 * (mesh[i] * Amat.m[i][a]) * (mesh[j] * Amat.m[j][b]);
      bar_Ot[i][j] = acc;
    }
  double bar_y[6] = {};
  bar_y[0] = bar_Ot[0][0] - sgn_pair[0] * bar_Ot[0][1] - sgn_pair[1] * bar_Ot[0][2];
  bar_y[1] = bar_Ot[1][1] - sgn_pair[0] * bar_Ot[0][1] - sgn_pair[2] * bar_Ot[1][2];
  bar_y[2] = bar_Ot[2][2] - sgn_pair[1] * bar_Ot[0][2] - sgn_pair[2] * bar_Ot[1][2];
  bar_y[3] = sgn_pair[0] * bar_Ot[0][1];
  bar_y[4] = sgn_pair[1] * bar_Ot[0][2];
  bar_y[5] = sgn_pair[2] * bar_Ot[1][2];

  c64* d_Ginv = ar.alloc<c64>(static_cast<i64>(nk) * no_max * no_max);
  c64* d_Gi = ar.alloc<c64>(static_cast<i64>(nk) * no_max * no_max);
  c64* d_A = ar.alloc<c64>(static_cast<i64>(nk) * no_max * no_max);
  c64* d_g_sh = ar.alloc<c64>(static_cast<i64>(nk) * no_max * npw);
  for (int d = 0; d < 6; ++d) {
    if (std::abs(bar_y[d]) <= 1.0e-18) continue;
    const auto& h_map = all_maps[d];
    const auto& h_kp = all_kps[d];
    dev.upload(d_map, h_map.data(), h_map.size() * sizeof(i32));
    dev.upload(d_kp, h_kp.data(), h_kp.size() * sizeof(i32));
    for (int sp = 0; sp < nspin; ++sp) {
      const int nocc = nocc_sp[sp];
      if (nocc <= 0) continue;
      const c64* psi_sp = d_psi + static_cast<i64>(sp) * nk * sw;
      c64* gket_sp = d_g_ket + static_cast<i64>(sp) * nk * sw;
      const i64 s_sh = static_cast<i64>(nocc) * npw;
      const i64 sg = static_cast<i64>(nocc) * nocc;
      const i64 no64 = nocc;
      parallel_for(dev, static_cast<i64>(nk) * s_sh, [=] __device__(i64 i) {
        const i64 k = i / s_sh, rem = i - k * s_sh;
        const i64 b = rem / npw, g = rem - b * npw;
        const i32 gp = d_map[k * npw + g];
        d_sh[i] = (gp >= 0) ? psi_sp[static_cast<i64>(d_kp[k]) * sw + b * npw + gp] : c64{0.0, 0.0};
      });
      gemm_batched(dev, 'C', 'N', nocc, nocc, npw, c64{1.0, 0.0},
                   psi_sp, npw, sw, d_sh, npw, s_sh, c64{0.0, 0.0}, d_M, nocc, sg, nk);
      gemm_batched(dev, 'C', 'N', nocc, nocc, nocc, c64{1.0, 0.0},
                   d_M, nocc, sg, d_M, nocc, sg, c64{0.0, 0.0}, d_G, nocc, sg, nk);
      heev_batched(dev, d_G, nocc, d_lam, nk, false);

      const double fac = -(g_s / static_cast<double>(nk)) * bar_y[d];
      parallel_for(dev, static_cast<i64>(nk) * sg, [=] __device__(i64 idx) {
        const i64 k = idx / sg, col = (idx - k * sg) / no64;
        const double lam = fmax(d_lam[k * no64 + col], 1.0e-14);
        d_Ginv[idx] = d_G[idx] * (fac / lam);
      });
      gemm_batched(dev, 'N', 'C', nocc, nocc, nocc, c64{1.0, 0.0},
                   d_Ginv, nocc, sg, d_G, nocc, sg, c64{0.0, 0.0}, d_Gi, nocc, sg, nk);
      gemm_batched(dev, 'N', 'N', nocc, nocc, nocc, c64{1.0, 0.0},
                   d_M, nocc, sg, d_Gi, nocc, sg, c64{0.0, 0.0}, d_A, nocc, sg, nk);

      gemm_batched(dev, 'N', 'C', npw, nocc, nocc, c64{1.0, 0.0},
                   d_sh, npw, s_sh, d_A, nocc, sg, c64{1.0, 0.0}, gket_sp, npw, sw, nk);
      gemm_batched(dev, 'N', 'N', npw, nocc, nocc, c64{1.0, 0.0},
                   psi_sp, npw, sw, d_A, nocc, sg, c64{0.0, 0.0}, d_g_sh, npw, s_sh, nk);
      for (int k = 0; k < nk; ++k) {
        const int kp = h_kp[k];
        const i32* d_mk = d_map + static_cast<i64>(k) * npw;
        const c64* src = d_g_sh + static_cast<i64>(k) * s_sh;
        c64* dst = gket_sp + static_cast<i64>(kp) * sw;
        parallel_for(dev, s_sh, [=] __device__(i64 i) {
          const i64 b = i / npw, g = i - b * npw;
          const i32 gp = d_mk[g];
          if (gp >= 0) dst[b * npw + gp] += src[i];
        });
      }
    }
  }
  return e_quad;
}

// =============================================================================
// Section 6b: Fixed-Anchor Bloch-ISDF, Full-PGG, MR-OS-Ring & SEX-1shot Pullback
// =============================================================================

// Persistent FP64 fixed-anchor Bloch-ISDF forward state & adjoint accumulators for 4C-2.
// Lives inside caller's ArenaScope; zero arena leak!
struct FixedIsdfGradState {
  PeriodicIsdfV7 isdf{};
  int nspin = 1, nk = 1, nks = 1, nb = 0, nmu = 0;
  i64 nfft = 0, mm = 0;
  std::vector<i32> mr_extra_miller;
  double pcut_lr_cache = 0.0;
  double pcut_mr = 0.0;
  double lam_max = 1.0;
  double reg = 1.0e-9;

  i32* d_idx_mu = nullptr;          // [nmu]
  c64* d_u0_mu = nullptr;           // [nks * nmu * nb] col-major [nmu x nb] per ks
  c64* d_phi_phase = nullptr;       // [nk * nmu]
  double* d_Z = nullptr;            // [nfft * nmu] col-major (nfft fastest)
  double* d_C_eigV = nullptr;       // [nmu * nmu] eigenvectors of C
  double* d_C_ev = nullptr;         // [nmu] eigenvalues of C (ascending)
  double* d_C_inv = nullptr;        // [nmu * nmu] symmetric regularized C^{-1}
  c64* d_uhat_z0 = nullptr;         // [nmu] real unit vector z0 / ||z0||
  double z0_norm = 0.0;

  // Adjoint accumulators (cleared on build, populated by Stage 1 & Stage 2, pulled back at end of Stage 1)
  c64* d_bar_u0_mu = nullptr;       // [nks * nmu * nb] Wirtinger: dE = 2 Re <bar_u0_mu | du0_mu>
  double* d_bar_zeta_r = nullptr;   // [nfft * nmu] REAL: dE = sum bar_zeta_r * d(zeta_r)
};

// Helper: extract subset of G-vectors from cuFFT half-spectrum d_zg_half[nhalf x cnt] into col-major d_dst[ng_sub x cnt].
void extract_g_subset_grad(Device& dev, const std::array<int, 3>& dims, i64 nhalf,
                           const c64* d_zg_half, const i32* d_mil_sub, int ng_sub, int cnt,
                           c64* d_dst, i64 dst_col_stride) {
  if (ng_sub <= 0 || cnt <= 0) return;
  const int n1 = dims[0], n2 = dims[1], n3 = dims[2], n3h = n3 / 2 + 1;
  const double inv_nf = 1.0 / (static_cast<double>(n1) * n2 * n3);
  const i64 ng_s64 = ng_sub;
  parallel_for(dev, ng_s64 * cnt, [=] __device__(i64 t) {
    const i64 g = t % ng_s64, m = t / ng_s64;
    int i0 = d_mil_sub[3 * g + 0]; if (i0 < 0) i0 += n1;
    int i1 = d_mil_sub[3 * g + 1]; if (i1 < 0) i1 += n2;
    int i2 = d_mil_sub[3 * g + 2]; if (i2 < 0) i2 += n3;
    const c64* box = d_zg_half + m * nhalf;
    c64 val;
    if (i2 <= n3 / 2) {
      val = box[(static_cast<i64>(i0) * n2 + i1) * n3h + i2];
    } else {
      const int j0 = (i0 == 0) ? 0 : (n1 - i0);
      const int j1 = (i1 == 0) ? 0 : (n2 - i1);
      val = conj(box[(static_cast<i64>(j0) * n2 + j1) * n3h + (n3 - i2)]);
    }
    d_dst[g + m * dst_col_stride] = val * inv_nf;
  });
}

// Helper: scatter Wirtinger d_bar_zg[ng_sub x nmu] on Miller list h_mil into real d_bar_zeta_r[nfft x nmu]:
//   bar_zeta_r(r, mu) += (2 / nfft) * Re( IFFT[bar_zg(:, mu)](r) ).
void add_bar_zeta_g_to_r(Device& dev, WaveFft& wf, int nmu, const std::vector<i32>& h_mil, int ng_sub,
                         const c64* d_bar_zg, double* d_bar_zeta_r) {
  if (ng_sub <= 0 || nmu <= 0) return;
  const auto dims = wf.basis().fft_dims();
  const int n1 = dims[0], n2 = dims[1], n3 = dims[2];
  const i64 nfft = wf.nfft();
  const double scale = 2.0 / static_cast<double>(nfft);
  std::vector<i32> h_fidx(ng_sub);
  for (int g = 0; g < ng_sub; ++g) {
    const int i0 = wrap_mod(h_mil[3 * g + 0], n1);
    const int i1 = wrap_mod(h_mil[3 * g + 1], n2);
    const int i2 = wrap_mod(h_mil[3 * g + 2], n3);
    h_fidx[g] = (i0 * n2 + i1) * n3 + i2;
  }
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  i32* d_fidx = ar.alloc<i32>(ng_sub);
  dev.upload(d_fidx, h_fidx.data(), h_fidx.size() * sizeof(i32));
  const int bmax = std::max(1, wf.batch());
  c64* box = wf.buffer();
  const i64 ng64 = ng_sub;
  for (int mu0 = 0; mu0 < nmu; mu0 += bmax) {
    const int cnt = std::min(bmax, nmu - mu0);
    dev.zero(box, static_cast<std::size_t>(cnt) * nfft * sizeof(c64));
    const c64* src = d_bar_zg + static_cast<i64>(mu0) * ng64;
    parallel_for(dev, ng64 * cnt, [=] __device__(i64 t) {
      const i64 g = t % ng64, m = t / ng64;
      box[m * nfft + d_fidx[g]] = src[t];
    });
    wf.fft().inverse(box, cnt);
    double* dst = d_bar_zeta_r + static_cast<i64>(mu0) * nfft;
    parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 t) {
      dst[t] += box[t].re * scale;
    });
  }
}

// Helper: pull Wirtinger d_bar_Zq[ng x nmu] (where Zq[g, mu] = zeta_G(G_g, mu) * exp(-i q.r_mu)) into d_bar_zeta_r.
void add_bar_zq_to_zeta_r(Device& dev, WaveFft& wf, const PeriodicIsdfV7& isdf,
                          const Vec3& q_cart, const std::vector<i32>& h_mil, int ng,
                          const c64* d_bar_zq, double* d_bar_zeta_r) {
  if (ng <= 0 || isdf.nmu <= 0) return;
  const int nmu = isdf.nmu;
  std::vector<c64> h_ph(nmu);
  for (int mu = 0; mu < nmu; ++mu) {
    const double ang = +(q_cart[0] * isdf.r_cart_mu[3 * mu + 0] +
                         q_cart[1] * isdf.r_cart_mu[3 * mu + 1] +
                         q_cart[2] * isdf.r_cart_mu[3 * mu + 2]);
    h_ph[mu] = c64{std::cos(ang), std::sin(ang)};
  }
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  c64* d_ph = ar.alloc<c64>(nmu);
  dev.upload(d_ph, h_ph.data(), h_ph.size() * sizeof(c64));
  c64* d_bzg = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
  const i64 ng64 = ng;
  parallel_for(dev, ng64 * nmu, [=] __device__(i64 t) {
    d_bzg[t] = d_bar_zq[t] * d_ph[t / ng64];
  });
  add_bar_zeta_g_to_r(dev, wf, nmu, h_mil, ng, d_bzg, d_bar_zeta_r);
}

// Build pure-FP64 fixed-anchor Bloch-ISDF state from parent real-space orbitals d_u0_all[nks][nb][nfft].
// Matches build_periodic_isdf_v7(..., fixed_idx) bit-for-bit and retains (Z, C_eigV, C_ev, C_inv) for exact pullback.
FixedIsdfGradState build_fixed_isdf_grad_state(System& s, const c64* d_u0_all, const int nocc_sp[2],
                                               const Index& mesh, const std::vector<int>& fixed_idx,
                                               const TenXcV7Options& opt, bool build_mr_v) {
  Device& dev = *s.dev;
  const PwBasis& full = *s.basis;
  WaveFft& wf = *s.wfft;
  const int nspin = s.params.nspin, nk = full.nk(), nks = nspin * nk, nb = s.nbands;
  const auto dims = full.fft_dims();
  const int n1 = dims[0], n2 = dims[1], n3 = dims[2];
  const i64 nfft = static_cast<i64>(n1) * n2 * n3;
  const double vol = full.lattice().volume();
  const int nmu = static_cast<int>(fixed_idx.size());
  LDFT_REQUIRE(nmu > 0 && nmu <= nfft, "TenXC v7 grad ISDF: invalid fixed_idx count");

  FixedIsdfGradState st{};
  st.nspin = nspin;
  st.nk = nk;
  st.nks = nks;
  st.nb = nb;
  st.nmu = nmu;
  st.nfft = nfft;
  st.mm = static_cast<i64>(nmu) * nmu;

  PeriodicIsdfV7& isdf = st.isdf;
  isdf.built = true;
  isdf.fixed_anchors = true;
  isdf.nspin = nspin;
  isdf.nk = nk;
  isdf.nb = nb;
  isdf.nmu = nmu;
  isdf.dims = dims;
  isdf.mesh = mesh;
  isdf.vol = vol;
  build_kmesh_tables_g(full, mesh, isdf.kpos, isdf.kslot, isdf.neg_q);

  isdf.idx_mu = fixed_idx;
  for (int idx : isdf.idx_mu) {
    LDFT_REQUIRE(idx >= 0 && idx < nfft, "TenXC v7 grad ISDF: fixed_idx out of FFT range");
  }
  std::sort(isdf.idx_mu.begin(), isdf.idx_mu.end());
  for (std::size_t i = 1; i < isdf.idx_mu.size(); ++i) {
    LDFT_REQUIRE(isdf.idx_mu[i] != isdf.idx_mu[i - 1], "TenXC v7 grad ISDF: fixed_idx must contain unique grid indices");
  }

  Arena& ar = dev.arena();
  st.d_idx_mu = ar.alloc<i32>(nmu);
  dev.upload(st.d_idx_mu, isdf.idx_mu.data(), static_cast<std::size_t>(nmu) * sizeof(i32));

  // Precompute r_cart_mu, phi_phase[nk * nmu], q_phase[nk * nmu * nmu]
  const Mat3 A = full.lattice().a();
  const Mat3 B = full.lattice().b();
  isdf.r_cart_mu.resize(static_cast<std::size_t>(nmu) * 3);
  std::vector<Vec3> r_frac_mu(nmu);
  for (int mu = 0; mu < nmu; ++mu) {
    const int idx = isdf.idx_mu[mu];
    const int i2 = idx % n3, tmp = idx / n3, i1 = tmp % n2, i0 = tmp / n2;
    r_frac_mu[mu] = {{static_cast<double>(i0) / n1, static_cast<double>(i1) / n2, static_cast<double>(i2) / n3}};
    const Vec3 rc = vecmat(r_frac_mu[mu], A);
    isdf.r_cart_mu[3 * mu + 0] = rc[0];
    isdf.r_cart_mu[3 * mu + 1] = rc[1];
    isdf.r_cart_mu[3 * mu + 2] = rc[2];
  }
  isdf.phi_phase.resize(static_cast<std::size_t>(nk) * nmu);
  const auto& kfrac = full.kfrac();
  for (int k = 0; k < nk; ++k) {
    for (int mu = 0; mu < nmu; ++mu) {
      const double ang = kTwoPi * (kfrac[k][0] * r_frac_mu[mu][0] + kfrac[k][1] * r_frac_mu[mu][1] +
                                   kfrac[k][2] * r_frac_mu[mu][2]);
      isdf.phi_phase[static_cast<std::size_t>(k) * nmu + mu] = c64{std::cos(ang), std::sin(ang)};
    }
  }
  isdf.q_phase.resize(static_cast<std::size_t>(nk) * st.mm);
  for (int qi = 0; qi < nk; ++qi) {
    Vec3 qf{};
    for (int d = 0; d < 3; ++d) {
      const int qp = isdf.kpos[qi][d];
      qf[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
    }
    const Vec3 qc = vecmat(qf, B);
    c64* dst = isdf.q_phase.data() + static_cast<std::size_t>(qi) * st.mm;
    for (int nu = 0; nu < nmu; ++nu) {
      const double xnu = isdf.r_cart_mu[3 * nu + 0], ynu = isdf.r_cart_mu[3 * nu + 1], znu = isdf.r_cart_mu[3 * nu + 2];
      for (int mu = 0; mu < nmu; ++mu) {
        const double ang = qc[0] * (isdf.r_cart_mu[3 * mu + 0] - xnu) +
                           qc[1] * (isdf.r_cart_mu[3 * mu + 1] - ynu) +
                           qc[2] * (isdf.r_cart_mu[3 * mu + 2] - znu);
        dst[mu + static_cast<i64>(nu) * nmu] = c64{std::cos(ang), std::sin(ang)};
      }
    }
  }

  // Allocate persistent state & adjoint accumulators in caller's ArenaScope
  st.d_u0_mu = ar.alloc<c64>(static_cast<i64>(nks) * nb * nmu);
  st.d_phi_phase = ar.alloc<c64>(static_cast<i64>(nk) * nmu);
  st.d_Z = ar.alloc<double>(nfft * nmu);
  st.d_C_eigV = ar.alloc<double>(st.mm);
  st.d_C_ev = ar.alloc<double>(nmu);
  st.d_C_inv = ar.alloc<double>(st.mm);
  st.d_bar_u0_mu = ar.alloc_zero<c64>(static_cast<i64>(nks) * nb * nmu);
  st.d_bar_zeta_r = ar.alloc_zero<double>(nfft * nmu);
  dev.upload(st.d_phi_phase, isdf.phi_phase.data(), isdf.phi_phase.size() * sizeof(c64));

  // Gather u0_mu[ks, b, mu] = u0_all[ks, b, idx_mu[mu]]
  const i64 nmu64 = nmu, nb64 = nb;
  const i32* d_idx = st.d_idx_mu;
  c64* d_u0m = st.d_u0_mu;
  parallel_for(dev, static_cast<i64>(nks) * nb64 * nmu64, [=] __device__(i64 t) {
    const i64 mu = t % nmu64;
    const i64 rem = t / nmu64;
    const i64 b = rem % nb64;
    const i64 ks = rem / nb64;
    d_u0m[t] = d_u0_all[(ks * nb64 + b) * nfft + d_idx[mu]];
  });
  isdf.u0_mu.resize(static_cast<std::size_t>(nks) * nb * nmu);
  dev.download(isdf.u0_mu.data(), st.d_u0_mu, isdf.u0_mu.size() * sizeof(c64));

  // Build pure-FP64 Z(r, mu) = Re(P1^* P2) in bounded mu-slabs
  {
    ArenaScope zsc(ar);
    const std::size_t rem_b = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
    const std::size_t slab_budget = std::min<std::size_t>(128ULL << 20, std::max<std::size_t>(32ULL << 20, rem_b / 2));
    const int s_mu = std::min(nmu, std::max(1, static_cast<int>(slab_budget / std::max<std::size_t>(1, 32ULL * nfft))));
    c64* d_P1 = ar.alloc<c64>(nfft * s_mu);
    c64* d_P2 = ar.alloc<c64>(nfft * s_mu);
    c64* d_sub = ar.alloc<c64>(static_cast<i64>(s_mu) * nb);
    c64* d_sub_w = ar.alloc<c64>(static_cast<i64>(s_mu) * nb);
    double* d_wocc = ar.alloc<double>(nb);
    const c64 sp_scale{1.0 / static_cast<double>(nspin), 0.0};

    for (int mu0 = 0; mu0 < nmu; mu0 += s_mu) {
      const int sm = std::min(s_mu, nmu - mu0);
      const i64 sm64 = sm;
      double* d_Z_dst = st.d_Z + static_cast<i64>(mu0) * nfft;
      dev.zero(d_P1, static_cast<std::size_t>(nfft) * sm * sizeof(c64));
      dev.zero(d_P2, static_cast<std::size_t>(nfft) * sm * sizeof(c64));
      for (int sp = 0; sp < nspin; ++sp) {
        std::vector<double> h_w(nb);
        for (int b = 0; b < nb; ++b) h_w[b] = (b < nocc_sp[sp]) ? 1.0 : 0.10;
        dev.upload(d_wocc, h_w.data(), h_w.size() * sizeof(double));
        for (int k = 0; k < nk; ++k) {
          const int ks = sp * nk + k;
          const c64* uk = d_u0_all + static_cast<i64>(ks) * nb * nfft;
          const c64* um = st.d_u0_mu + static_cast<i64>(ks) * nb * nmu;
          parallel_for(dev, sm64 * nb64, [=] __device__(i64 t) {
            const i64 m = t % sm64, b = t / sm64;
            const c64 v = um[(mu0 + m) + b * nmu64];
            d_sub[t] = v;
            d_sub_w[t] = v * d_wocc[b];
          });
          gemm_batched(dev, 'N', 'C', static_cast<int>(nfft), sm, nb, sp_scale,
                       uk, static_cast<int>(nfft), 0, d_sub_w, sm, 0, c64{1.0, 0.0}, d_P1, static_cast<int>(nfft), 0, 1);
          gemm_batched(dev, 'N', 'C', static_cast<int>(nfft), sm, nb, sp_scale,
                       uk, static_cast<int>(nfft), 0, d_sub, sm, 0, c64{1.0, 0.0}, d_P2, static_cast<int>(nfft), 0, 1);
        }
      }
      parallel_for(dev, nfft * sm, [=] __device__(i64 t) {
        const c64 p1 = d_P1[t], p2 = d_P2[t];
        d_Z_dst[t] = p1.re * p2.re + p1.im * p2.im;
      });
    }
  }

  // Form C = 0.5 * (Z[idx_mu, :] + Z[idx_mu, :]^T), eigendecompose, and form regularized C_inv
  {
    ArenaScope csc(ar);
    const double* d_Z = st.d_Z;
    double* d_Cv = st.d_C_eigV;
    parallel_for(dev, st.mm, [=] __device__(i64 t) {
      const i64 r = t % nmu64, c = t / nmu64;
      d_Cv[t] = 0.5 * (d_Z[static_cast<i64>(d_idx[r]) + c * nfft] + d_Z[static_cast<i64>(d_idx[c]) + r * nfft]);
    });
    dense_solver::syevd_real(dev, st.d_C_eigV, nmu, st.d_C_ev);
    dev.download(&st.lam_max, st.d_C_ev + (nmu - 1), sizeof(double));
    st.reg = 1.0e-9 * std::max(st.lam_max, 1.0e-12);
    const double reg = st.reg;
    const double* d_ev = st.d_C_ev;
    double* d_vs = ar.alloc<double>(st.mm);
    parallel_for(dev, st.mm, [=] __device__(i64 t) {
      const double ev = d_ev[t / nmu64];
      d_vs[t] = d_Cv[t] * rsqrt(ev > reg ? ev : reg);
    });
    gemm_batched(dev, 'N', 'T', nmu, nmu, nmu, 1.0, d_vs, nmu, 0, d_vs, nmu, 0, 0.0, st.d_C_inv, nmu, 0, 1);
  }

  // Partition G-vectors into LR sphere (isdf.g_miller) and extra MR shells (st.mr_extra_miller) using sphere_lat!
  const Lattice sphere_lat = s.have_basis_cell ? Lattice(s.basis_cell) : full.lattice();
  const Mat3 B_s = sphere_lat.b();
  double q_bz_max = 0.0;
  for (int d = 0; d < 3; ++d) {
    const Vec3 brow{{B_s.m[d][0], B_s.m[d][1], B_s.m[d][2]}};
    q_bz_max += 0.5 * norm(brow);
  }
  st.pcut_lr_cache = opt.pcut_sigma * std::max(opt.omega_x, opt.omega_lo) + q_bz_max + 0.25;
  const bool do_mr_stream = build_mr_v && (opt.omega_hi > opt.omega_lo + 1.0e-6);
  st.pcut_mr = do_mr_stream ? std::max(st.pcut_lr_cache, 7.5 * opt.omega_hi + q_bz_max + 0.25) : 0.0;
  const double pcut_lr2 = st.pcut_lr_cache * st.pcut_lr_cache;
  const double pcut_mr2 = st.pcut_mr * st.pcut_mr;

  isdf.pcut_cached = st.pcut_lr_cache;
  isdf.fft_to_act.assign(static_cast<std::size_t>(nfft), -1);
  for (int i0 = 0; i0 < n1; ++i0) {
    const int m0 = (i0 <= n1 / 2) ? i0 : (i0 - n1);
    for (int i1 = 0; i1 < n2; ++i1) {
      const int m1 = (i1 <= n2 / 2) ? i1 : (i1 - n2);
      for (int i2 = 0; i2 < n3; ++i2) {
        const int m2 = (i2 <= n3 / 2) ? i2 : (i2 - n3);
        const Vec3 gv = vecmat({{static_cast<double>(m0), static_cast<double>(m1), static_cast<double>(m2)}}, B_s);
        const double g2 = dot(gv, gv);
        if (g2 <= pcut_lr2 || (m0 == 0 && m1 == 0 && m2 == 0)) {
          const int gidx = static_cast<int>(isdf.g_fft_idx.size());
          const int lidx = (i0 * n2 + i1) * n3 + i2;
          isdf.fft_to_act[lidx] = gidx;
          isdf.g_fft_idx.push_back(lidx);
          isdf.g_miller.push_back(m0);
          isdf.g_miller.push_back(m1);
          isdf.g_miller.push_back(m2);
        } else if (do_mr_stream && g2 <= pcut_mr2) {
          st.mr_extra_miller.push_back(m0);
          st.mr_extra_miller.push_back(m1);
          st.mr_extra_miller.push_back(m2);
        }
      }
    }
  }
  isdf.ng_act = static_cast<int>(isdf.g_fft_idx.size());
  isdf.z0.assign(nmu, 0.0);
  isdf.zeta_g_act.assign(static_cast<std::size_t>(isdf.ng_act) * nmu, c64{0.0, 0.0});

  // Compute zeta_g_act, z0, and (if do_mr_stream) pure-FP64 V_mr_q
  {
    ArenaScope fsc(ar);
    const i64 nhalf = wf.fft().half_size();
    const int b_fft = (nfft % 2 == 0) ? std::min(nmu, std::min(16, std::max(1, wf.fft().max_batch()))) : 1;
    double* d_zeta_strip = ar.alloc<double>(nfft * b_fft);
    c64* d_zg_half = ar.alloc<c64>(nhalf * b_fft);
    c64* d_zg_out = ar.alloc<c64>(static_cast<i64>(isdf.ng_act) * b_fft);
    i32* d_g_mil = ar.alloc<i32>(3LL * isdf.ng_act);
    dev.upload(d_g_mil, isdf.g_miller.data(), isdf.g_miller.size() * sizeof(i32));
    const int g0_act = isdf.fft_to_act[0];
    std::vector<c64> h_strip(static_cast<std::size_t>(isdf.ng_act) * b_fft);

    for (int mu0 = 0; mu0 < nmu; mu0 += b_fft) {
      const int cnt = std::min(b_fft, nmu - mu0);
      gemm_batched(dev, 'N', 'N', static_cast<int>(nfft), cnt, nmu, 1.0,
                   st.d_Z, static_cast<int>(nfft), 0, st.d_C_inv + static_cast<i64>(mu0) * nmu, nmu, 0,
                   0.0, d_zeta_strip, static_cast<int>(nfft), 0, 1);
      wf.fft().forward_real(d_zeta_strip, d_zg_half, cnt);
      extract_g_subset_grad(dev, dims, nhalf, d_zg_half, d_g_mil, isdf.ng_act, cnt, d_zg_out, isdf.ng_act);
      dev.download(h_strip.data(), d_zg_out, static_cast<std::size_t>(isdf.ng_act) * cnt * sizeof(c64));
      for (int m = 0; m < cnt; ++m) {
        std::memcpy(isdf.zeta_g_act.data() + static_cast<std::size_t>(mu0 + m) * isdf.ng_act,
                    h_strip.data() + static_cast<std::size_t>(m) * isdf.ng_act,
                    static_cast<std::size_t>(isdf.ng_act) * sizeof(c64));
        if (g0_act >= 0) isdf.z0[mu0 + m] = h_strip[static_cast<std::size_t>(m) * isdf.ng_act + g0_act].re;
      }
    }

    if (do_mr_stream) {
      isdf.has_v_mr = true;
      isdf.v_mr_omega_lo = opt.omega_lo;
      isdf.v_mr_omega_hi = opt.omega_hi;
      isdf.V_mr_q.assign(static_cast<std::size_t>(nk) * st.mm, c64{0.0, 0.0});
      const double inv_4lo2 = 0.25 / (opt.omega_lo * opt.omega_lo);
      const double inv_4hi2 = 0.25 / (opt.omega_hi * opt.omega_hi);
      const double v_mr_0 = kPi * (1.0 / (opt.omega_lo * opt.omega_lo) - 1.0 / (opt.omega_hi * opt.omega_hi));
      const double vcut = 1.0e-14;

      c64* d_m = ar.alloc<c64>(st.mm);
      c64* d_qph = ar.alloc<c64>(st.mm);
      std::vector<c64> h_m(static_cast<std::size_t>(st.mm));
      std::vector<i32> h_sel;
      std::vector<double> h_sv;

      auto accum_mr_chunk = [&](const c64* d_zg_blk, const i32* mil_ptr, int ng_blk) {
        if (ng_blk <= 0) return;
        const i64 ng_blk64 = ng_blk;
        for (int qi = 0; qi < nk; ++qi) {
          if (qi > isdf.neg_q[qi]) continue;
          Vec3 qf{};
          for (int d = 0; d < 3; ++d) {
            const int qp = isdf.kpos[qi][d];
            qf[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
          }
          h_sel.clear();
          h_sv.clear();
          for (int g = 0; g < ng_blk; ++g) {
            const Vec3 p = vecmat({{mil_ptr[3 * g] + qf[0], mil_ptr[3 * g + 1] + qf[1], mil_ptr[3 * g + 2] + qf[2]}}, B);
            const double p2 = dot(p, p);
            const double v = (p2 > 1.0e-14)
                ? (kFourPi / p2) * std::exp(-inv_4hi2 * p2) * (-std::expm1(-(inv_4lo2 - inv_4hi2) * p2))
                : v_mr_0;
            if (v > vcut) {
              h_sel.push_back(g);
              h_sv.push_back(std::sqrt(v / vol));
            }
          }
          const int nsel = static_cast<int>(h_sel.size());
          if (nsel == 0) continue;
          ArenaScope qsc(ar);
          i32* d_sel = ar.alloc<i32>(nsel);
          double* d_sv = ar.alloc<double>(nsel);
          c64* d_a = ar.alloc<c64>(static_cast<i64>(nsel) * nmu);
          dev.upload(d_sel, h_sel.data(), h_sel.size() * sizeof(i32));
          dev.upload(d_sv, h_sv.data(), h_sv.size() * sizeof(double));
          const i64 nsel64 = nsel;
          parallel_for(dev, nsel64 * nmu, [=] __device__(i64 t) {
            const i64 a = t % nsel64, mu = t / nsel64;
            d_a[t] = d_zg_blk[d_sel[a] + mu * ng_blk64] * d_sv[a];
          });
          gemm_batched(dev, 'C', 'N', nmu, nmu, nsel, c64{1.0, 0.0},
                       d_a, nsel, 0, d_a, nsel, 0, c64{0.0, 0.0}, d_m, nmu, 0, 1);
          dev.download(h_m.data(), d_m, h_m.size() * sizeof(c64));
          c64* dst = isdf.V_mr_q.data() + static_cast<std::size_t>(qi) * st.mm;
          for (i64 p = 0; p < st.mm; ++p) dst[p] += h_m[p];
        }
      };

      {
        ArenaScope lrsc(ar);
        c64* d_zg_lr = ar.alloc<c64>(static_cast<i64>(isdf.ng_act) * nmu);
        dev.upload(d_zg_lr, isdf.zeta_g_act.data(), isdf.zeta_g_act.size() * sizeof(c64));
        accum_mr_chunk(d_zg_lr, isdf.g_miller.data(), isdf.ng_act);
      }

      const int ng_mr_extra = static_cast<int>(st.mr_extra_miller.size() / 3);
      if (ng_mr_extra > 0) {
        const std::size_t rem_mr = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
        const std::size_t mr_cap = std::min<std::size_t>(128ULL << 20, std::max<std::size_t>(32ULL << 20, rem_mr / 2));
        const int mr_chunk_g = std::max(1, static_cast<int>(mr_cap / std::max<std::size_t>(1, static_cast<std::size_t>(nmu) * sizeof(c64))));
        ArenaScope chsc(ar);
        c64* d_zg_chk = ar.alloc<c64>(static_cast<i64>(std::min(ng_mr_extra, mr_chunk_g)) * nmu);
        i32* d_mil_chk = ar.alloc<i32>(3LL * std::min(ng_mr_extra, mr_chunk_g));
        for (int g0 = 0; g0 < ng_mr_extra; g0 += mr_chunk_g) {
          const int gc = std::min(mr_chunk_g, ng_mr_extra - g0);
          dev.upload(d_mil_chk, st.mr_extra_miller.data() + 3LL * g0, static_cast<std::size_t>(3 * gc) * sizeof(i32));
          for (int mu0 = 0; mu0 < nmu; mu0 += b_fft) {
            const int cnt = std::min(b_fft, nmu - mu0);
            gemm_batched(dev, 'N', 'N', static_cast<int>(nfft), cnt, nmu, 1.0,
                         st.d_Z, static_cast<int>(nfft), 0, st.d_C_inv + static_cast<i64>(mu0) * nmu, nmu, 0,
                         0.0, d_zeta_strip, static_cast<int>(nfft), 0, 1);
            wf.fft().forward_real(d_zeta_strip, d_zg_half, cnt);
            extract_g_subset_grad(dev, dims, nhalf, d_zg_half, d_mil_chk, gc, cnt,
                                  d_zg_chk + static_cast<i64>(mu0) * gc, gc);
          }
          accum_mr_chunk(d_zg_chk, st.mr_extra_miller.data() + 3LL * g0, gc);
        }
      }

      for (int qi = 0; qi < nk; ++qi) {
        if (qi > isdf.neg_q[qi]) continue;
        c64* dst = isdf.V_mr_q.data() + static_cast<std::size_t>(qi) * st.mm;
        dev.upload(d_m, dst, static_cast<std::size_t>(st.mm) * sizeof(c64));
        dev.upload(d_qph, isdf.q_phase.data() + static_cast<std::size_t>(qi) * st.mm, static_cast<std::size_t>(st.mm) * sizeof(c64));
        parallel_for(dev, st.mm, [=] __device__(i64 i) { d_m[i] = d_m[i] * d_qph[i]; });
        sym_herm(dev, d_m, nmu, 1);
        dev.download(dst, d_m, static_cast<std::size_t>(st.mm) * sizeof(c64));
        const int qinv = isdf.neg_q[qi];
        if (qinv != qi) {
          c64* dst_inv = isdf.V_mr_q.data() + static_cast<std::size_t>(qinv) * st.mm;
          for (i64 p = 0; p < st.mm; ++p) dst_inv[p] = conj(dst[p]);
        }
      }
    }
  }

  // Unit vector d_uhat_z0 = z0 / ||z0||
  double zn2 = 0.0;
  for (double v : isdf.z0) zn2 += v * v;
  if (zn2 > 1.0e-24) {
    st.z0_norm = std::sqrt(zn2);
    const double inv_n = 1.0 / st.z0_norm;
    std::vector<c64> h_uh(nmu);
    for (int mu = 0; mu < nmu; ++mu) h_uh[mu] = c64{isdf.z0[mu] * inv_n, 0.0};
    st.d_uhat_z0 = ar.alloc<c64>(nmu);
    dev.upload(st.d_uhat_z0, h_uh.data(), h_uh.size() * sizeof(c64));
  }
  return st;
}

// Exact pullback of Bloch-ISDF Coulomb matrices V_q[nk][nmu x nmu] (kernel_type == 0 LR with Broqvist zero mode,
// or kernel_type == 2 MR including both LR G-table and mr_extra_miller shells) -> st.d_bar_zeta_r & dE_deps[6]!
void pullback_isdf_coulomb_q_g(System& s, const FixedIsdfGradState& st, int kernel_type,
                               double omega_lo, double omega_hi,
                               const std::vector<c64>& bar_V_q_in,
                               bool want_stress, double dE_deps6[6]) {
  const PeriodicIsdfV7& isdf = st.isdf;
  const int nk = isdf.nk, nmu = isdf.nmu;
  const i64 mm = st.mm, nfft = st.nfft;
  if (nmu <= 0 || bar_V_q_in.size() != static_cast<std::size_t>(nk) * mm) return;

  Device& dev = *s.dev;
  const PwBasis& full = *s.basis;
  WaveFft& wf = *s.wfft;
  const Mat3 B = full.lattice().b();
  const auto dims = full.fft_dims();
  const double vol = isdf.vol;

  // Fold qinv into unique qi <= neg_q[qi] and strip q_phase: B_q = bar_V_tot * conj(q_phase) (Hermitian!)
  std::vector<int> uniq_q;
  std::vector<Vec3> uniq_qf;
  std::vector<std::vector<c64>> h_Bq;
  for (int qi = 0; qi < nk; ++qi) {
    const int qinv = isdf.neg_q[qi];
    if (qi > qinv) continue;
    std::vector<c64> bv(static_cast<std::size_t>(mm));
    const c64* s1 = bar_V_q_in.data() + static_cast<std::size_t>(qi) * mm;
    const c64* s2 = (qinv != qi) ? (bar_V_q_in.data() + static_cast<std::size_t>(qinv) * mm) : nullptr;
    const c64* qph = isdf.q_phase.data() + static_cast<std::size_t>(qi) * mm;
    double max_abs = 0.0;
    for (int c = 0; c < nmu; ++c) {
      for (int r = 0; r <= c; ++r) {
        const i64 p1 = r + static_cast<i64>(c) * nmu;
        const i64 p2 = c + static_cast<i64>(r) * nmu;
        c64 v1 = s1[p1] + (s2 ? conj(s2[p1]) : c64{0.0, 0.0});
        c64 v2 = s1[p2] + (s2 ? conj(s2[p2]) : c64{0.0, 0.0});
        c64 vh = (r == c) ? c64{0.5 * (v1.re + v2.re), 0.0}
                          : c64{0.5 * (v1.re + v2.re), 0.5 * (v1.im - v2.im)};
        const c64 b1 = vh * conj(qph[p1]);
        bv[p1] = b1;
        bv[p2] = conj(b1);
        max_abs = std::max(max_abs, std::abs(b1.re) + std::abs(b1.im));
      }
    }
    if (max_abs <= 1.0e-22) continue;
    uniq_q.push_back(qi);
    Vec3 qf{};
    for (int d = 0; d < 3; ++d) {
      const int qp = isdf.kpos[qi][d];
      qf[d] = static_cast<double>(qp > isdf.mesh[d] / 2 ? qp - isdf.mesh[d] : qp) / static_cast<double>(isdf.mesh[d]);
    }
    uniq_qf.push_back(qf);
    h_Bq.push_back(std::move(bv));
  }
  if (uniq_q.empty()) return;

  const ZeroModeDeriv zm = (kernel_type == 0) ? zero_mode_and_strain(full.lattice(), isdf.mesh, omega_lo) : ZeroModeDeriv{};
  const double inv_4lo2 = (omega_lo > 0.0) ? (0.25 / (omega_lo * omega_lo)) : 0.0;
  const double inv_4hi2 = (omega_hi > 0.0) ? (0.25 / (omega_hi * omega_hi)) : 0.0;
  const double v_mr_0 = (kernel_type == 2 && omega_hi > omega_lo)
      ? (kPi * (1.0 / (omega_lo * omega_lo) - 1.0 / (omega_hi * omega_hi))) : 0.0;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  c64* d_Bq = ar.alloc<c64>(mm);

  auto pullback_chunk = [&](const c64* d_zg_blk, const std::vector<i32>& h_mil_sub, int ng_blk,
                            const std::vector<double>& vcut_per_u) {
    if (ng_blk <= 0) return;
    ArenaScope csc(ar);
    c64* d_bar_zg_blk = ar.alloc_zero<c64>(static_cast<i64>(ng_blk) * nmu);
    const i64 ng_blk64 = ng_blk;
    std::vector<i32> h_sel;
    std::vector<double> h_u;       // v_G / vol
    std::vector<double> h_du6;     // [6 * nsel] d(v_G / vol) / d eps_c

    for (std::size_t ui = 0; ui < uniq_q.size(); ++ui) {
      const int qi = uniq_q[ui];
      const Vec3& qf = uniq_qf[ui];
      const bool is_q0 = (isdf.kpos[qi][0] == 0 && isdf.kpos[qi][1] == 0 && isdf.kpos[qi][2] == 0);
      const double vcut = vcut_per_u[ui];

      h_sel.clear();
      h_u.clear();
      h_du6.clear();
      for (int g = 0; g < ng_blk; ++g) {
        const Vec3 p = vecmat({{h_mil_sub[3 * g] + qf[0], h_mil_sub[3 * g + 1] + qf[1], h_mil_sub[3 * g + 2] + qf[2]}}, B);
        const double p2 = dot(p, p);
        double v = 0.0;
        double du6[6] = {};
        if (kernel_type == 0) {
          if (p2 > 1.0e-14) {
            v = (kFourPi / p2) * std::exp(-inv_4lo2 * p2);
            if (want_stress && v > vcut) {
              const double neg_dv = v * (1.0 / p2 + inv_4lo2);
              const double pp[6] = {p[0] * p[0], p[1] * p[1], p[2] * p[2], p[1] * p[2], p[0] * p[2], p[0] * p[1]};
              for (int c = 0; c < 6; ++c) du6[c] = (((c < 3) ? -v : 0.0) + 2.0 * pp[c] * neg_dv) / vol;
            }
          } else if (is_q0) {
            v = vol * static_cast<double>(nk) * zm.chi_lr;
            if (want_stress && v > vcut) {
              for (int c = 0; c < 6; ++c) du6[c] = static_cast<double>(nk) * zm.dchi_lr[c];
            }
          }
        } else if (kernel_type == 2 && omega_hi > omega_lo) {
          if (p2 > 1.0e-14) {
            v = (kFourPi / p2) * std::exp(-inv_4hi2 * p2) * (-std::expm1(-(inv_4lo2 - inv_4hi2) * p2));
            if (want_stress && v > vcut) {
              double neg_dv = 0.0;
              if (inv_4lo2 * p2 < 1.0e-4) {
                const double a2 = inv_4lo2 * inv_4lo2 - inv_4hi2 * inv_4hi2;
                const double a3 = inv_4lo2 * inv_4lo2 * inv_4lo2 - inv_4hi2 * inv_4hi2 * inv_4hi2;
                const double a4 = inv_4lo2 * inv_4lo2 * inv_4lo2 * inv_4lo2 - inv_4hi2 * inv_4hi2 * inv_4hi2 * inv_4hi2;
                neg_dv = kFourPi * (0.5 * a2 - (p2 / 3.0) * a3 + 0.125 * p2 * p2 * a4);
              } else {
                const double vhi = (kFourPi / p2) * std::exp(-inv_4hi2 * p2);
                const double vlo = (kFourPi / p2) * std::exp(-inv_4lo2 * p2);
                neg_dv = vhi * (1.0 / p2 + inv_4hi2) - vlo * (1.0 / p2 + inv_4lo2);
              }
              const double pp[6] = {p[0] * p[0], p[1] * p[1], p[2] * p[2], p[1] * p[2], p[0] * p[2], p[0] * p[1]};
              for (int c = 0; c < 6; ++c) du6[c] = (((c < 3) ? -v : 0.0) + 2.0 * pp[c] * neg_dv) / vol;
            }
          } else {
            v = v_mr_0;
            if (want_stress && v > vcut) {
              for (int c = 0; c < 3; ++c) du6[c] = -v_mr_0 / vol;
            }
          }
        }
        if (v > vcut) {
          h_sel.push_back(g);
          h_u.push_back(v / vol);
          if (want_stress) {
            for (int c = 0; c < 6; ++c) h_du6.push_back(du6[c]);
          }
        }
      }
      const int nsel = static_cast<int>(h_sel.size());
      if (nsel == 0) continue;

      ArenaScope qsc(ar);
      dev.upload(d_Bq, h_Bq[ui].data(), static_cast<std::size_t>(mm) * sizeof(c64));
      i32* d_sel = ar.alloc<i32>(nsel);
      double* d_u = ar.alloc<double>(nsel);
      c64* d_Zs = ar.alloc<c64>(static_cast<i64>(nsel) * nmu);
      c64* d_ZB = ar.alloc<c64>(static_cast<i64>(nsel) * nmu);
      dev.upload(d_sel, h_sel.data(), h_sel.size() * sizeof(i32));
      dev.upload(d_u, h_u.data(), h_u.size() * sizeof(double));
      const i64 nsel64 = nsel;
      parallel_for(dev, nsel64 * nmu, [=] __device__(i64 t) {
        const i64 a = t % nsel64, mu = t / nsel64;
        d_Zs[t] = d_zg_blk[d_sel[a] + mu * ng_blk64];
      });
      gemm_batched(dev, 'N', 'N', nsel, nmu, nmu, c64{1.0, 0.0},
                   d_Zs, nsel, 0, d_Bq, nmu, 0, c64{0.0, 0.0}, d_ZB, nsel, 0, 1);

      // Accumulate Wirtinger d_bar_zg_blk[sel[a], mu] += u[a] * d_ZB[a, mu]
      parallel_for(dev, nsel64 * nmu, [=] __device__(i64 t) {
        const i64 a = t % nsel64, mu = t / nsel64;
        d_bar_zg_blk[d_sel[a] + mu * ng_blk64] += d_ZB[t] * d_u[a];
      });

      if (want_stress) {
        double* d_sg = ar.alloc<double>(nsel);
        reduce_rows_tiled_k<1>(dev, nsel, nmu, [=] __device__(i64 a, i64 mu, double* acc) {
          const c64 zb = d_ZB[a + mu * nsel64], z = d_Zs[a + mu * nsel64];
          acc[0] += zb.re * z.re + zb.im * z.im;
        }, d_sg);
        std::vector<double> h_sg(nsel);
        dev.download(h_sg.data(), d_sg, h_sg.size() * sizeof(double));
        for (int a = 0; a < nsel; ++a) {
          for (int c = 0; c < 6; ++c) dE_deps6[c] += h_sg[a] * h_du6[static_cast<std::size_t>(a) * 6 + c];
        }
      }
    }

    add_bar_zeta_g_to_r(dev, wf, nmu, h_mil_sub, ng_blk, d_bar_zg_blk, st.d_bar_zeta_r);
  };

  // Compute exact vcut per unique q (matching build_isdf_coulomb_q_v7 for kernel_type==0, 1e-14 for MR)
  std::vector<double> vcut_per_u(uniq_q.size(), 1.0e-14);
  if (kernel_type == 0) {
    for (std::size_t ui = 0; ui < uniq_q.size(); ++ui) {
      const int qi = uniq_q[ui];
      const Vec3& qf = uniq_qf[ui];
      const bool is_q0 = (isdf.kpos[qi][0] == 0 && isdf.kpos[qi][1] == 0 && isdf.kpos[qi][2] == 0);
      double vmax = 0.0;
      for (int g = 0; g < isdf.ng_act; ++g) {
        const Vec3 p = vecmat({{isdf.g_miller[3 * g] + qf[0], isdf.g_miller[3 * g + 1] + qf[1], isdf.g_miller[3 * g + 2] + qf[2]}}, B);
        const double p2 = dot(p, p);
        double v = 0.0;
        if (p2 > 1.0e-14) v = (kFourPi / p2) * std::exp(-inv_4lo2 * p2);
        else if (is_q0) v = vol * static_cast<double>(nk) * zm.chi_lr;
        vmax = std::max(vmax, std::abs(v));
      }
      vcut_per_u[ui] = 1.0e-13 * std::max(1.0, vmax);
    }
  }

  // 1. Pull back LR G-table (isdf.g_miller)
  {
    ArenaScope lrsc(ar);
    c64* d_zg_lr = ar.alloc<c64>(static_cast<i64>(isdf.ng_act) * nmu);
    dev.upload(d_zg_lr, isdf.zeta_g_act.data(), isdf.zeta_g_act.size() * sizeof(c64));
    pullback_chunk(d_zg_lr, isdf.g_miller, isdf.ng_act, vcut_per_u);
  }

  // 2. For MR (kernel_type == 2), also pull back extra MR reciprocal shells (st.mr_extra_miller) in bounded chunks!
  const int ng_mr_extra = (kernel_type == 2) ? static_cast<int>(st.mr_extra_miller.size() / 3) : 0;
  if (ng_mr_extra > 0) {
    ArenaScope chsc(ar);
    const i64 nhalf = wf.fft().half_size();
    const int b_fft = (nfft % 2 == 0) ? std::min(nmu, std::min(16, std::max(1, wf.fft().max_batch()))) : 1;
    double* d_zeta_strip = ar.alloc<double>(nfft * b_fft);
    c64* d_zg_half = ar.alloc<c64>(nhalf * b_fft);
    const std::size_t rem_mr = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
    const std::size_t mr_cap = std::min<std::size_t>(128ULL << 20, std::max<std::size_t>(32ULL << 20, rem_mr / 2));
    const int mr_chunk_g = std::max(1, static_cast<int>(mr_cap / std::max<std::size_t>(1, static_cast<std::size_t>(nmu) * sizeof(c64))));
    c64* d_zg_chk = ar.alloc<c64>(static_cast<i64>(std::min(ng_mr_extra, mr_chunk_g)) * nmu);
    i32* d_mil_chk = ar.alloc<i32>(3LL * std::min(ng_mr_extra, mr_chunk_g));
    std::vector<i32> h_mil_chunk;
    for (int g0 = 0; g0 < ng_mr_extra; g0 += mr_chunk_g) {
      const int gc = std::min(mr_chunk_g, ng_mr_extra - g0);
      h_mil_chunk.assign(st.mr_extra_miller.begin() + 3LL * g0, st.mr_extra_miller.begin() + 3LL * (g0 + gc));
      dev.upload(d_mil_chk, h_mil_chunk.data(), h_mil_chunk.size() * sizeof(i32));
      for (int mu0 = 0; mu0 < nmu; mu0 += b_fft) {
        const int cnt = std::min(b_fft, nmu - mu0);
        gemm_batched(dev, 'N', 'N', static_cast<int>(nfft), cnt, nmu, 1.0,
                     st.d_Z, static_cast<int>(nfft), 0, st.d_C_inv + static_cast<i64>(mu0) * nmu, nmu, 0,
                     0.0, d_zeta_strip, static_cast<int>(nfft), 0, 1);
        wf.fft().forward_real(d_zeta_strip, d_zg_half, cnt);
        extract_g_subset_grad(dev, dims, nhalf, d_zg_half, d_mil_chk, gc, cnt,
                              d_zg_chk + static_cast<i64>(mu0) * gc, gc);
      }
      pullback_chunk(d_zg_chk, h_mil_chunk, gc, vcut_per_u);
    }
  }
}

// Forward periodic Full-PGG ISDF kernel F_pgg[sp][nk][nmu x nmu] + gx_means[2] (insulating integer nocc_sp).
// Matches periodic_dyson_v7.cu::build_full_pgg_isdf_q_gpu bit-for-bit.
void build_full_pgg_isdf_q_g(Device& dev, const PeriodicIsdfV7& isdf, const c64* d_phi_cur_mu,
                             const int nocc_sp[2], const std::vector<c64>& V_lr_q,
                             std::vector<std::vector<c64>>& F_pgg_out, double gx_means[2]) {
  const int nspin = isdf.nspin, nk = isdf.nk, nb = isdf.nb, nmu = isdf.nmu;
  const i64 mm = static_cast<i64>(nmu) * nmu, nmu64 = nmu;
  F_pgg_out.assign(nspin, std::vector<c64>(static_cast<std::size_t>(nk) * mm, c64{0.0, 0.0}));
  gx_means[0] = gx_means[1] = 0.0;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  c64* d_v_mesh = ar.alloc<c64>(mm * nk);
  {
    std::vector<c64> h_vm(static_cast<std::size_t>(mm) * nk);
    for (int qi = 0; qi < nk; ++qi) {
      const int code = (isdf.kpos[qi][0] * isdf.mesh[1] + isdf.kpos[qi][1]) * isdf.mesh[2] + isdf.kpos[qi][2];
      const c64* src = V_lr_q.data() + static_cast<std::size_t>(qi) * mm;
      for (i64 p = 0; p < mm; ++p) h_vm[static_cast<std::size_t>(p) * nk + code] = src[p];
    }
    dev.upload(d_v_mesh, h_vm.data(), h_vm.size() * sizeof(c64));
  }
  if (nk > 1) {
    isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_v_mesh);
    const double inv_nk = 1.0 / static_cast<double>(nk);
    parallel_for(dev, mm * nk, [=] __device__(i64 i) { d_v_mesh[i] = d_v_mesh[i] * inv_nk; });
  }

  c64* d_g_mesh = ar.alloc<c64>(mm * nk);
  c64* d_gk = ar.alloc<c64>(mm);
  double* d_rho_mu = ar.alloc<double>(nmu);

  for (int sp = 0; sp < nspin; ++sp) {
    const int nocc = nocc_sp[sp];
    if (nocc <= 0) {
      for (std::size_t i = 0; i < V_lr_q.size(); ++i) F_pgg_out[sp][i] = c64{-V_lr_q[i].re, -V_lr_q[i].im};
      gx_means[sp] = 1.0;
      continue;
    }
    dev.zero(d_g_mesh, static_cast<std::size_t>(mm * nk) * sizeof(c64));
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      const c64* phi_k = d_phi_cur_mu + static_cast<i64>(ks) * nmu * nb;
      gemm_batched(dev, 'N', 'C', nmu, nmu, nocc, c64{1.0, 0.0},
                   phi_k, nmu, 0, phi_k, nmu, 0, c64{0.0, 0.0}, d_gk, nmu, 0, 1);
      const int code = (isdf.kpos[k][0] * isdf.mesh[1] + isdf.kpos[k][1]) * isdf.mesh[2] + isdf.kpos[k][2];
      parallel_for(dev, mm, [=] __device__(i64 p) { d_g_mesh[p * nk + code] = d_gk[p]; });
    }
    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_g_mesh);
      const double inv_nk = 1.0 / static_cast<double>(nk);
      parallel_for(dev, mm * nk, [=] __device__(i64 i) { d_g_mesh[i] = d_g_mesh[i] * inv_nk; });
    }
    parallel_for(dev, nmu64, [=] __device__(i64 mu) {
      const double rv = d_g_mesh[(mu + mu * nmu64) * nk + 0].re;
      d_rho_mu[mu] = (rv > 0.0) ? rv : 0.0;
    });
    const double r_max = field_max_abs(dev, nmu, d_rho_mu);
    const double den_cut = 1.0e-26 * std::max(r_max * r_max, 1.0e-16);

    const auto gbar = reduce_sum<2>(dev, mm, [=] __device__(i64 p, double* acc) {
      const i64 mu = p % nmu64, nu = p / nmu64;
      const double w = d_rho_mu[mu] * d_rho_mu[nu];
      if (w > den_cut) {
        acc[0] += w;
        acc[1] += w * fmin(1.0, norm2(d_g_mesh[p * nk + 0]) / w);
      }
    });
    gx_means[sp] = (gbar[0] > 1.0e-24) ? std::clamp(gbar[1] / gbar[0], 0.0, 1.0) : 0.0;

    parallel_for(dev, mm * nk, [=] __device__(i64 t) {
      const i64 p = t / nk, mu = p % nmu64, nu = p / nmu64;
      const double denom = d_rho_mu[mu] * d_rho_mu[nu];
      const double gx = (denom > den_cut) ? fmin(1.0, norm2(d_g_mesh[t]) / denom) : 0.0;
      d_g_mesh[t] = d_v_mesh[t] * (-gx);
    });
    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/false, d_g_mesh);
    }
    std::vector<c64> h_fm(static_cast<std::size_t>(mm) * nk);
    dev.download(h_fm.data(), d_g_mesh, h_fm.size() * sizeof(c64));
    for (int qi = 0; qi < nk; ++qi) {
      const int code = (isdf.kpos[qi][0] * isdf.mesh[1] + isdf.kpos[qi][1]) * isdf.mesh[2] + isdf.kpos[qi][2];
      c64* dst = F_pgg_out[sp].data() + static_cast<std::size_t>(qi) * mm;
      for (int c = 0; c < nmu; ++c) {
        for (int r = 0; r <= c; ++r) {
          const c64 v1 = h_fm[static_cast<std::size_t>(r + c * nmu) * nk + code];
          const c64 v2 = h_fm[static_cast<std::size_t>(c + r * nmu) * nk + code];
          if (r == c) {
            dst[r + c * nmu] = c64{0.5 * (v1.re + v2.re), 0.0};
          } else {
            const c64 avg{0.5 * (v1.re + v2.re), 0.5 * (v1.im - v2.im)};
            dst[r + c * nmu] = avg;
            dst[c + r * nmu] = conj(avg);
          }
        }
      }
    }
  }
}

// Exact reverse pullback of build_full_pgg_isdf_q_g:
//   Given Hermitian bar_F_pgg[sp][nk][mm] and scalar bar_gx_means[2],
//   adds Hermitian adjoint to bar_V_lr_q[nk][mm] and Wirtinger adjoint to d_bar_phi_cur_mu[nks][nmu x nb].
void pullback_full_pgg_isdf_q_g(Device& dev, const PeriodicIsdfV7& isdf, const c64* d_phi_cur_mu,
                                const int nocc_sp[2], const std::vector<c64>& V_lr_q,
                                const std::vector<std::vector<c64>>& bar_F_pgg,
                                const double bar_gx_means[2],
                                std::vector<c64>& bar_V_lr_q, c64* d_bar_phi_cur_mu) {
  const int nspin = isdf.nspin, nk = isdf.nk, nb = isdf.nb, nmu = isdf.nmu;
  const i64 mm = static_cast<i64>(nmu) * nmu, nmu64 = nmu;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  c64* d_v_mesh = ar.alloc<c64>(mm * nk);
  {
    std::vector<c64> h_vm(static_cast<std::size_t>(mm) * nk);
    for (int qi = 0; qi < nk; ++qi) {
      const int code = (isdf.kpos[qi][0] * isdf.mesh[1] + isdf.kpos[qi][1]) * isdf.mesh[2] + isdf.kpos[qi][2];
      const c64* src = V_lr_q.data() + static_cast<std::size_t>(qi) * mm;
      for (i64 p = 0; p < mm; ++p) h_vm[static_cast<std::size_t>(p) * nk + code] = src[p];
    }
    dev.upload(d_v_mesh, h_vm.data(), h_vm.size() * sizeof(c64));
  }
  if (nk > 1) {
    isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_v_mesh);
    const double inv_nk = 1.0 / static_cast<double>(nk);
    parallel_for(dev, mm * nk, [=] __device__(i64 i) { d_v_mesh[i] = d_v_mesh[i] * inv_nk; });
  }

  c64* d_g_mesh = ar.alloc<c64>(mm * nk);
  c64* d_bf_mesh = ar.alloc<c64>(mm * nk);
  c64* d_bv_mesh = ar.alloc<c64>(mm * nk);
  c64* d_bg_mesh = ar.alloc<c64>(mm * nk);
  c64* d_gk = ar.alloc<c64>(mm);
  double* d_rho_mu = ar.alloc<double>(nmu);
  double* d_bar_gx = ar.alloc<double>(mm * nk);
  double* d_bar_rho = ar.alloc<double>(nmu);

  for (int sp = 0; sp < nspin; ++sp) {
    const int nocc = nocc_sp[sp];
    if (nocc <= 0) {
      for (std::size_t i = 0; i < bar_V_lr_q.size(); ++i) {
        bar_V_lr_q[i].re -= bar_F_pgg[sp][i].re;
        bar_V_lr_q[i].im -= bar_F_pgg[sp][i].im;
      }
      continue;
    }

    // Recompute forward gamma_R and rho_mu
    dev.zero(d_g_mesh, static_cast<std::size_t>(mm * nk) * sizeof(c64));
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      const c64* phi_k = d_phi_cur_mu + static_cast<i64>(ks) * nmu * nb;
      gemm_batched(dev, 'N', 'C', nmu, nmu, nocc, c64{1.0, 0.0},
                   phi_k, nmu, 0, phi_k, nmu, 0, c64{0.0, 0.0}, d_gk, nmu, 0, 1);
      const int code = (isdf.kpos[k][0] * isdf.mesh[1] + isdf.kpos[k][1]) * isdf.mesh[2] + isdf.kpos[k][2];
      parallel_for(dev, mm, [=] __device__(i64 p) { d_g_mesh[p * nk + code] = d_gk[p]; });
    }
    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_g_mesh);
      const double inv_nk = 1.0 / static_cast<double>(nk);
      parallel_for(dev, mm * nk, [=] __device__(i64 i) { d_g_mesh[i] = d_g_mesh[i] * inv_nk; });
    }
    parallel_for(dev, nmu64, [=] __device__(i64 mu) {
      const double rv = d_g_mesh[(mu + mu * nmu64) * nk + 0].re;
      d_rho_mu[mu] = (rv > 0.0) ? rv : 0.0;
    });
    const double r_max = field_max_abs(dev, nmu, d_rho_mu);
    const double den_cut = 1.0e-26 * std::max(r_max * r_max, 1.0e-16);

    const auto gbar = reduce_sum<2>(dev, mm, [=] __device__(i64 p, double* acc) {
      const i64 mu = p % nmu64, nu = p / nmu64;
      const double w = d_rho_mu[mu] * d_rho_mu[nu];
      if (w > den_cut) {
        acc[0] += w;
        acc[1] += w * fmin(1.0, norm2(d_g_mesh[p * nk + 0]) / w);
      }
    });
    const double sw = gbar[0];
    const double gx_bar_raw = (sw > 1.0e-24) ? (gbar[1] / sw) : 0.0;

    // 1. Pack Hermitian bar_F_pgg[sp] into d_bf_mesh and run IFFT_3D (no 1/nk) -> bar_FR
    {
      std::vector<c64> h_bf(static_cast<std::size_t>(mm) * nk, c64{0.0, 0.0});
      for (int qi = 0; qi < nk; ++qi) {
        const int code = (isdf.kpos[qi][0] * isdf.mesh[1] + isdf.kpos[qi][1]) * isdf.mesh[2] + isdf.kpos[qi][2];
        const c64* src = bar_F_pgg[sp].data() + static_cast<std::size_t>(qi) * mm;
        for (int c = 0; c < nmu; ++c) {
          for (int r = 0; r <= c; ++r) {
            const c64 v1 = src[r + c * nmu], v2 = src[c + r * nmu];
            const c64 vh = (r == c) ? c64{0.5 * (v1.re + v2.re), 0.0}
                                    : c64{0.5 * (v1.re + v2.re), 0.5 * (v1.im - v2.im)};
            h_bf[static_cast<std::size_t>(r + c * nmu) * nk + code] = vh;
            h_bf[static_cast<std::size_t>(c + r * nmu) * nk + code] = conj(vh);
          }
        }
      }
      dev.upload(d_bf_mesh, h_bf.data(), h_bf.size() * sizeof(c64));
    }
    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_bf_mesh);
    }

    // 2. Pull through F_R = -gx * V_R -> bar_VR, bar_gx
    parallel_for(dev, mm * nk, [=] __device__(i64 t) {
      const i64 p = t / nk, mu = p % nmu64, nu = p / nmu64;
      const double denom = d_rho_mu[mu] * d_rho_mu[nu];
      const double gx = (denom > den_cut) ? fmin(1.0, norm2(d_g_mesh[t]) / denom) : 0.0;
      const c64 bfr = d_bf_mesh[t], vr = d_v_mesh[t];
      d_bv_mesh[t] = bfr * (-gx);
      d_bar_gx[t] = -(bfr.re * vr.re + bfr.im * vr.im);
    });

    // 2b. Pull bar_VR -> bar_V_lr_q via (1/nk) FFT_3D
    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/false, d_bv_mesh);
    }
    {
      std::vector<c64> h_bv(static_cast<std::size_t>(mm) * nk);
      dev.download(h_bv.data(), d_bv_mesh, h_bv.size() * sizeof(c64));
      const double inv_nk = 1.0 / static_cast<double>(nk);
      for (int qi = 0; qi < nk; ++qi) {
        const int code = (isdf.kpos[qi][0] * isdf.mesh[1] + isdf.kpos[qi][1]) * isdf.mesh[2] + isdf.kpos[qi][2];
        c64* dst = bar_V_lr_q.data() + static_cast<std::size_t>(qi) * mm;
        for (int c = 0; c < nmu; ++c) {
          for (int r = 0; r <= c; ++r) {
            const c64 v1 = h_bv[static_cast<std::size_t>(r + c * nmu) * nk + code] * inv_nk;
            const c64 v2 = h_bv[static_cast<std::size_t>(c + r * nmu) * nk + code] * inv_nk;
            if (r == c) {
              dst[r + c * nmu].re += 0.5 * (v1.re + v2.re);
            } else {
              const c64 avg{0.5 * (v1.re + v2.re), 0.5 * (v1.im - v2.im)};
              dst[r + c * nmu] += avg;
              dst[c + r * nmu] += conj(avg);
            }
          }
        }
      }
    }

    // 3. Pull bar_gx_means[sp] into d_bar_gx(R=0) & d_bar_rho
    const double bgm = bar_gx_means[sp];
    const bool act_gm = (sw > 1.0e-24 && std::abs(bgm) > 1.0e-22 && gx_bar_raw > 0.0 && gx_bar_raw < 1.0);
    if (act_gm) {
      parallel_for(dev, mm, [=] __device__(i64 p) {
        const i64 mu = p % nmu64, nu = p / nmu64;
        const double w = d_rho_mu[mu] * d_rho_mu[nu];
        if (w > den_cut) d_bar_gx[p * nk + 0] += bgm * (w / sw);
      });
    }

    // 4. Pull d_bar_gx(R, mu, nu) -> d_bg_mesh(R, mu, nu) and race-free d_bar_rho[mu] (reduced over (nu, R)!)
    parallel_for(dev, mm * nk, [=] __device__(i64 t) {
      const i64 p = t / nk, mu = p % nmu64, nu = p / nmu64;
      const double denom = d_rho_mu[mu] * d_rho_mu[nu];
      if (denom > den_cut) {
        const c64 gam = d_g_mesh[t];
        const double n2 = norm2(gam);
        if (n2 < denom) {
          d_bg_mesh[t] = gam * (2.0 * d_bar_gx[t] / denom);
          return;
        }
      }
      d_bg_mesh[t] = c64{0.0, 0.0};
    });

    reduce_rows_tiled_k<1>(dev, nmu, nmu64 * nk, [=] __device__(i64 mu, i64 col, double* acc) {
      const i64 nu = col / nk, R = col - nu * nk;
      const double rmu = d_rho_mu[mu], rnu = d_rho_mu[nu];
      const double denom = rmu * rnu;
      if (denom <= den_cut || rmu <= 0.0) return;
      // Contribution from (mu, nu) row AND (nu, mu) column -> sum both into bar_rho[mu]!
      const i64 p1 = mu + nu * nmu64;
      const double n2_1 = norm2(d_g_mesh[p1 * nk + R]);
      if (n2_1 < denom) acc[0] += -d_bar_gx[p1 * nk + R] * (n2_1 / denom) / rmu;
      const i64 p2 = nu + mu * nmu64;
      const double n2_2 = norm2(d_g_mesh[p2 * nk + R]);
      if (n2_2 < denom) acc[0] += -d_bar_gx[p2 * nk + R] * (n2_2 / denom) / rmu;
      if (act_gm && R == 0) {
        const double g0_1 = fmin(1.0, n2_1 / denom);
        const double g0_2 = fmin(1.0, n2_2 / denom);
        acc[0] += bgm * ((g0_1 - gx_bar_raw) + (g0_2 - gx_bar_raw)) * rnu / sw;
      }
    }, d_bar_rho);

    // Add d_bar_rho[mu] into Re(d_bg_mesh[(mu, mu), R=0])
    parallel_for(dev, nmu64, [=] __device__(i64 mu) {
      const i64 idx0 = (mu + mu * nmu64) * nk + 0;
      if (d_g_mesh[idx0].re > 0.0) d_bg_mesh[idx0].re += d_bar_rho[mu];
    });

    // 5. Pull d_bg_mesh -> bar_Gk via (1/nk) FFT_3D, then bar_phi_cur_mu[ks, 0..nocc) += bar_Gk * phi_cur_mu[ks, 0..nocc)!
    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/false, d_bg_mesh);
    }
    const double inv_nk = 1.0 / static_cast<double>(nk);
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      const int code = (isdf.kpos[k][0] * isdf.mesh[1] + isdf.kpos[k][1]) * isdf.mesh[2] + isdf.kpos[k][2];
      parallel_for(dev, mm, [=] __device__(i64 p) { d_gk[p] = d_bg_mesh[p * nk + code] * inv_nk; });
      sym_herm(dev, d_gk, nmu, 1);
      const c64* phi_k = d_phi_cur_mu + static_cast<i64>(ks) * nmu * nb;
      c64* bphi_k = d_bar_phi_cur_mu + static_cast<i64>(ks) * nmu * nb;
      gemm_batched(dev, 'N', 'N', nmu, nocc, nmu, c64{1.0, 0.0},
                   d_gk, nmu, 0, phi_k, nmu, 0, c64{1.0, 0.0}, bphi_k, nmu, 0, 1);
    }
  }
}

// Exact reverse pullback of FixedIsdfGradState:
//   Pulls accumulated (st.d_bar_zeta_r, st.d_bar_u0_mu) through (zeta = Z C_inv, C_inv(C), Z = Re(P1^* P2), u0_mu)
//   and adds Wirtinger gradient directly into d_g_real_0[nks][nb][nfft]!
void pullback_fixed_isdf_state(Device& dev, const FixedIsdfGradState& st,
                               const c64* d_u0_all, const int nocc_sp[2], c64* d_g_real_0) {
  const int nspin = st.nspin, nk = st.nk, nks = st.nks, nb = st.nb, nmu = st.nmu;
  const i64 nfft = st.nfft, mm = st.mm, nmu64 = nmu, nb64 = nb;
  if (nmu <= 0) return;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  // Local working copy of d_bar_u0_mu so caller's buffer is not clobbered unexpectedly
  c64* d_bu0m = ar.alloc<c64>(static_cast<i64>(nks) * nb * nmu);
  dev.copy(d_bu0m, st.d_bar_u0_mu, static_cast<std::size_t>(nks) * nb * nmu * sizeof(c64));

  const bool has_zeta_bar = (field_max_abs(dev, nfft * nmu, st.d_bar_zeta_r) > 1.0e-22);
  if (has_zeta_bar) {
    // 1. bar_Z = bar_zeta_r * C_inv, bar_C_inv = sym(Z^T * bar_zeta_r)
    double* d_bar_Z = ar.alloc<double>(nfft * nmu);
    double* d_bar_Cinv = ar.alloc<double>(mm);
    gemm_batched(dev, 'N', 'N', static_cast<int>(nfft), nmu, nmu, 1.0,
                 st.d_bar_zeta_r, static_cast<int>(nfft), 0, st.d_C_inv, nmu, 0,
                 0.0, d_bar_Z, static_cast<int>(nfft), 0, 1);
    gemm_batched(dev, 'T', 'N', nmu, nmu, static_cast<int>(nfft), 1.0,
                 st.d_Z, static_cast<int>(nfft), 0, st.d_bar_zeta_r, static_cast<int>(nfft), 0,
                 0.0, d_bar_Cinv, nmu, 0, 1);
    parallel_for(dev, mm, [=] __device__(i64 idx) {
      const i64 r = idx % nmu64, c = idx / nmu64;
      if (r < c) {
        const i64 j = c + r * nmu64;
        const double v = 0.5 * (d_bar_Cinv[idx] + d_bar_Cinv[j]);
        d_bar_Cinv[idx] = d_bar_Cinv[j] = v;
      }
    });

    // 2. Daleckii-Krein pullback of C_inv = V diag(1 / max(ev, reg)) V^T (including d(reg)/d(lam_max)!)
    double* d_tmp = ar.alloc<double>(mm);
    double* d_bt = ar.alloc<double>(mm);
    double* d_bar_C = ar.alloc<double>(mm);
    gemm_batched(dev, 'N', 'N', nmu, nmu, nmu, 1.0, d_bar_Cinv, nmu, 0, st.d_C_eigV, nmu, 0, 0.0, d_tmp, nmu, 0, 1);
    gemm_batched(dev, 'T', 'N', nmu, nmu, nmu, 1.0, st.d_C_eigV, nmu, 0, d_tmp, nmu, 0, 0.0, d_bt, nmu, 0, 1);
    const double reg = st.reg, lam_max = st.lam_max;
    const double* d_ev = st.d_C_ev;
    double reg_corr = 0.0;
    if (lam_max > 1.0e-12) {
      const auto rc = reduce_sum<1>(dev, nmu64, [=] __device__(i64 i, double* acc) {
        if (d_ev[i] < reg) acc[0] += d_bt[i + i * nmu64];
      });
      reg_corr = -rc[0] / (reg * lam_max);
    }
    parallel_for(dev, mm, [=] __device__(i64 idx) {
      const i64 r = idx % nmu64, c = idx / nmu64;
      const double li = d_ev[r], lj = d_ev[c];
      const double fi = 1.0 / (li > reg ? li : reg);
      const double fj = 1.0 / (lj > reg ? lj : reg);
      double dij = 0.0;
      if (fabs(li - lj) > 1.0e-11) {
        dij = (fi - fj) / (li - lj);
      } else if (li > reg) {
        dij = -1.0 / (li * li);
      }
      double v = d_bt[idx] * dij;
      if (r == nmu64 - 1 && c == nmu64 - 1) v += reg_corr;
      d_bt[idx] = v;
    });
    gemm_batched(dev, 'N', 'N', nmu, nmu, nmu, 1.0, st.d_C_eigV, nmu, 0, d_bt, nmu, 0, 0.0, d_tmp, nmu, 0, 1);
    gemm_batched(dev, 'N', 'T', nmu, nmu, nmu, 1.0, d_tmp, nmu, 0, st.d_C_eigV, nmu, 0, 0.0, d_bar_C, nmu, 0, 1);

    // 3. Scatter bar_C into bar_Z[idx_mu[r], c] += bar_C[r, c] (race-free since idx_mu sorted & unique!)
    const i32* d_idx = st.d_idx_mu;
    parallel_for(dev, mm, [=] __device__(i64 idx) {
      const i64 r = idx % nmu64, c = idx / nmu64;
      d_bar_Z[static_cast<i64>(d_idx[r]) + c * nfft] += d_bar_C[idx];
    });

    // 4. Pull bar_Z through Z = Re(P1^* P2) in mu-slabs -> d_g_real_0 & d_bu0m!
    {
      ArenaScope zsc(ar);
      const std::size_t rem_b = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
      const std::size_t slab_budget = std::min<std::size_t>(128ULL << 20, std::max<std::size_t>(32ULL << 20, rem_b / 2));
      const int s_mu = std::min(nmu, std::max(1, static_cast<int>(slab_budget / std::max<std::size_t>(1, 32ULL * nfft))));
      c64* d_P1 = ar.alloc<c64>(nfft * s_mu);
      c64* d_P2 = ar.alloc<c64>(nfft * s_mu);
      c64* d_sub = ar.alloc<c64>(static_cast<i64>(s_mu) * nb);
      c64* d_sub_w = ar.alloc<c64>(static_cast<i64>(s_mu) * nb);
      c64* d_bu_tmp = ar.alloc<c64>(static_cast<i64>(s_mu) * nb);
      double* d_wocc = ar.alloc<double>(nb);
      const c64 sp_scale{1.0 / static_cast<double>(nspin), 0.0};
      const c64 half_sp{0.5 / static_cast<double>(nspin), 0.0};

      for (int mu0 = 0; mu0 < nmu; mu0 += s_mu) {
        const int sm = std::min(s_mu, nmu - mu0);
        const i64 sm64 = sm;
        const double* d_bZ_sl = d_bar_Z + static_cast<i64>(mu0) * nfft;
        dev.zero(d_P1, static_cast<std::size_t>(nfft) * sm * sizeof(c64));
        dev.zero(d_P2, static_cast<std::size_t>(nfft) * sm * sizeof(c64));
        for (int sp = 0; sp < nspin; ++sp) {
          std::vector<double> h_w(nb);
          for (int b = 0; b < nb; ++b) h_w[b] = (b < nocc_sp[sp]) ? 1.0 : 0.10;
          dev.upload(d_wocc, h_w.data(), h_w.size() * sizeof(double));
          for (int k = 0; k < nk; ++k) {
            const int ks = sp * nk + k;
            const c64* uk = d_u0_all + static_cast<i64>(ks) * nb * nfft;
            const c64* um = st.d_u0_mu + static_cast<i64>(ks) * nb * nmu;
            parallel_for(dev, sm64 * nb64, [=] __device__(i64 t) {
              const i64 m = t % sm64, b = t / sm64;
              const c64 v = um[(mu0 + m) + b * nmu64];
              d_sub[t] = v;
              d_sub_w[t] = v * d_wocc[b];
            });
            gemm_batched(dev, 'N', 'C', static_cast<int>(nfft), sm, nb, sp_scale,
                         uk, static_cast<int>(nfft), 0, d_sub_w, sm, 0, c64{1.0, 0.0}, d_P1, static_cast<int>(nfft), 0, 1);
            gemm_batched(dev, 'N', 'C', static_cast<int>(nfft), sm, nb, sp_scale,
                         uk, static_cast<int>(nfft), 0, d_sub, sm, 0, c64{1.0, 0.0}, d_P2, static_cast<int>(nfft), 0, 1);
          }
        }
        // Q_slab = bar_Z * P2 (stored in d_P2), R_slab = bar_Z * P1 (stored in d_P1)
        parallel_for(dev, nfft * sm, [=] __device__(i64 t) {
          const double bz = d_bZ_sl[t];
          d_P1[t] = d_P1[t] * bz;  // R
          d_P2[t] = d_P2[t] * bz;  // Q
        });
        for (int sp = 0; sp < nspin; ++sp) {
          std::vector<double> h_w(nb);
          for (int b = 0; b < nb; ++b) h_w[b] = (b < nocc_sp[sp]) ? 1.0 : 0.10;
          dev.upload(d_wocc, h_w.data(), h_w.size() * sizeof(double));
          for (int k = 0; k < nk; ++k) {
            const int ks = sp * nk + k;
            const c64* uk = d_u0_all + static_cast<i64>(ks) * nb * nfft;
            const c64* um = st.d_u0_mu + static_cast<i64>(ks) * nb * nmu;
            c64* gk = d_g_real_0 + static_cast<i64>(ks) * nb * nfft;
            c64* bum = d_bu0m + static_cast<i64>(ks) * nb * nmu;
            parallel_for(dev, sm64 * nb64, [=] __device__(i64 t) {
              const i64 m = t % sm64, b = t / sm64;
              const c64 v = um[(mu0 + m) + b * nmu64];
              d_sub[t] = v;
              d_sub_w[t] = v * d_wocc[b];
            });
            // g_real += (0.5/nspin) * (Q * u0_mu_w + R * u0_mu)
            gemm_batched(dev, 'N', 'N', static_cast<int>(nfft), nb, sm, half_sp,
                         d_P2, static_cast<int>(nfft), 0, d_sub_w, sm, 0, c64{1.0, 0.0}, gk, static_cast<int>(nfft), 0, 1);
            gemm_batched(dev, 'N', 'N', static_cast<int>(nfft), nb, sm, half_sp,
                         d_P1, static_cast<int>(nfft), 0, d_sub, sm, 0, c64{1.0, 0.0}, gk, static_cast<int>(nfft), 0, 1);
            // bar_u0_mu += (0.5/nspin) * (w_b * Q^H * u0 + R^H * u0)
            gemm_batched(dev, 'C', 'N', sm, nb, static_cast<int>(nfft), half_sp,
                         d_P2, static_cast<int>(nfft), 0, uk, static_cast<int>(nfft), 0, c64{0.0, 0.0}, d_bu_tmp, sm, 0, 1);
            parallel_for(dev, sm64 * nb64, [=] __device__(i64 t) {
              const i64 m = t % sm64, b = t / sm64;
              bum[(mu0 + m) + b * nmu64] += d_bu_tmp[t] * d_wocc[b];
            });
            gemm_batched(dev, 'C', 'N', sm, nb, static_cast<int>(nfft), half_sp,
                         d_P1, static_cast<int>(nfft), 0, uk, static_cast<int>(nfft), 0, c64{0.0, 0.0}, d_bu_tmp, sm, 0, 1);
            parallel_for(dev, sm64 * nb64, [=] __device__(i64 t) {
              const i64 m = t % sm64, b = t / sm64;
              bum[(mu0 + m) + b * nmu64] += d_bu_tmp[t];
            });
          }
        }
      }
    }
  }

  // 5. Scatter final d_bu0m into d_g_real_0 at fixed anchor points (race-free since idx_mu unique!)
  const i32* d_idx = st.d_idx_mu;
  parallel_for(dev, static_cast<i64>(nks) * nb64 * nmu64, [=] __device__(i64 t) {
    const i64 mu = t % nmu64;
    const i64 rem = t / nmu64;
    const i64 b = rem % nb64;
    const i64 ks = rem / nb64;
    d_g_real_0[(ks * nb64 + b) * nfft + d_idx[mu]] += d_bu0m[t];
  });
}

// Exact reverse pullback of apply_isdf_exchange_v7(..., d_u = nullptr) for SEX-1shot (it == 0):
//   Given Hermitian d_bar_K[nks][nb x nb], adds Hermitian adjoint to bar_W_sex_q[nk][nmu x nmu]
//   and Wirtinger adjoint to st.d_bar_u0_mu[nks][nmu x nb].
void pullback_isdf_exchange_v7_g(Device& dev, const FixedIsdfGradState& st,
                                 const std::vector<c64>& W_sex_q, const int nocc_sp[2],
                                 const c64* d_bar_K, std::vector<c64>& bar_W_sex_q) {
  const PeriodicIsdfV7& isdf = st.isdf;
  const int nspin = isdf.nspin, nk = isdf.nk, nb = isdf.nb, nmu = isdf.nmu;
  const i64 mm = st.mm, sf = static_cast<i64>(nb) * nb, nmu64 = nmu;
  bar_W_sex_q.assign(static_cast<std::size_t>(nk) * mm, c64{0.0, 0.0});
  if (nmu <= 0) return;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  // Pack W_sex_q and forward FFT over k-mesh
  c64* d_w_fft = ar.alloc<c64>(mm * nk);
  {
    std::vector<c64> h_wm(static_cast<std::size_t>(mm) * nk);
    for (int qi = 0; qi < nk; ++qi) {
      const int code = (isdf.kpos[qi][0] * isdf.mesh[1] + isdf.kpos[qi][1]) * isdf.mesh[2] + isdf.kpos[qi][2];
      const c64* src = W_sex_q.data() + static_cast<std::size_t>(qi) * mm;
      for (i64 p = 0; p < mm; ++p) h_wm[static_cast<std::size_t>(p) * nk + code] = src[p];
    }
    dev.upload(d_w_fft, h_wm.data(), h_wm.size() * sizeof(c64));
  }
  if (nk > 1) {
    isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/false, d_w_fft);
  }

  c64* d_g_fft = ar.alloc<c64>(mm * nk);
  c64* d_m_mesh = ar.alloc<c64>(mm * nk);
  c64* d_bm_fft = ar.alloc<c64>(mm * nk);
  c64* d_bw_mesh = ar.alloc<c64>(mm * nk);
  c64* d_bg_mesh = ar.alloc<c64>(mm * nk);
  c64* d_phi0_k = ar.alloc<c64>(static_cast<i64>(nmu) * nb);
  c64* d_bphi0_k = ar.alloc<c64>(static_cast<i64>(nmu) * nb);
  c64* d_tmp_mb = ar.alloc<c64>(static_cast<i64>(nmu) * nb);
  c64* d_mat_m = ar.alloc<c64>(mm);
  const double conv_scale = (nk > 1) ? (-1.0 / (static_cast<double>(nk) * static_cast<double>(nk))) : -1.0;

  for (int sp = 0; sp < nspin; ++sp) {
    const int nocc = nocc_sp[sp];
    if (nocc <= 0) continue;

    // 1. Forward G_k -> d_g_fft, M_k -> d_m_mesh
    dev.zero(d_g_fft, static_cast<std::size_t>(mm * nk) * sizeof(c64));
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      const c64* u0_k = st.d_u0_mu + static_cast<i64>(ks) * nmu * nb;
      const c64* ph_k = st.d_phi_phase + static_cast<i64>(k) * nmu;
      parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) { d_phi0_k[t] = u0_k[t] * ph_k[t % nmu64]; });
      gemm_batched(dev, 'N', 'C', nmu, nmu, nocc, c64{1.0, 0.0},
                   d_phi0_k, nmu, 0, d_phi0_k, nmu, 0, c64{0.0, 0.0}, d_mat_m, nmu, 0, 1);
      const int code = (isdf.kpos[k][0] * isdf.mesh[1] + isdf.kpos[k][1]) * isdf.mesh[2] + isdf.kpos[k][2];
      parallel_for(dev, mm, [=] __device__(i64 p) { d_g_fft[p * nk + code] = d_mat_m[p]; });
    }
    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/false, d_g_fft);
    }
    parallel_for(dev, mm * nk, [=] __device__(i64 i) { d_m_mesh[i] = d_w_fft[i] * d_g_fft[i]; });
    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_m_mesh);
    }

    // 2. Pull bar_K_k -> bar_M_k (into d_bm_fft) AND first bar_Phi0_k += M_k * Phi0_k * bar_K_k!
    dev.zero(d_bm_fft, static_cast<std::size_t>(mm * nk) * sizeof(c64));
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      const int code = (isdf.kpos[k][0] * isdf.mesh[1] + isdf.kpos[k][1]) * isdf.mesh[2] + isdf.kpos[k][2];
      const c64* u0_k = st.d_u0_mu + static_cast<i64>(ks) * nmu * nb;
      const c64* ph_k = st.d_phi_phase + static_cast<i64>(k) * nmu;
      const c64* bkk = d_bar_K + static_cast<i64>(ks) * sf;
      parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) { d_phi0_k[t] = u0_k[t] * ph_k[t % nmu64]; });
      parallel_for(dev, mm, [=] __device__(i64 p) { d_mat_m[p] = d_m_mesh[p * nk + code] * conv_scale; });
      // bar_Phi0_k = M_k * (Phi0_k * bar_K_k)
      gemm_batched(dev, 'N', 'N', nmu, nb, nb, c64{1.0, 0.0}, d_phi0_k, nmu, 0, bkk, nb, 0, c64{0.0, 0.0}, d_tmp_mb, nmu, 0, 1);
      gemm_batched(dev, 'N', 'N', nmu, nb, nmu, c64{1.0, 0.0}, d_mat_m, nmu, 0, d_tmp_mb, nmu, 0, c64{0.0, 0.0}, d_bphi0_k, nmu, 0, 1);
      c64* bu0_k = st.d_bar_u0_mu + static_cast<i64>(ks) * nmu * nb;
      parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) { bu0_k[t] += d_bphi0_k[t] * conj(ph_k[t % nmu64]); });
      // bar_M_k = (Phi0_k * bar_K_k) * Phi0_k^H
      gemm_batched(dev, 'N', 'C', nmu, nmu, nb, c64{1.0, 0.0}, d_tmp_mb, nmu, 0, d_phi0_k, nmu, 0, c64{0.0, 0.0}, d_mat_m, nmu, 0, 1);
      sym_herm(dev, d_mat_m, nmu, 1);
      parallel_for(dev, mm, [=] __device__(i64 p) { d_bm_fft[p * nk + code] = d_mat_m[p]; });
    }

    // 3. Convolution pullback via 3D k-FFT:
    //    bar_W(q) += conv_scale * IFFT( FFT[bar_M] * conj(FFT[G]) )(q)
    //    bar_G(k') = conv_scale * IFFT( FFT[bar_M] * conj(FFT[W]) )(k')
    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/false, d_bm_fft);
    }
    parallel_for(dev, mm * nk, [=] __device__(i64 i) {
      d_bw_mesh[i] = d_bm_fft[i] * conj(d_g_fft[i]);
      d_bg_mesh[i] = d_bm_fft[i] * conj(d_w_fft[i]);
    });
    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_bw_mesh);
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_bg_mesh);
    }
    {
      std::vector<c64> h_bw(static_cast<std::size_t>(mm) * nk);
      dev.download(h_bw.data(), d_bw_mesh, h_bw.size() * sizeof(c64));
      for (int qi = 0; qi < nk; ++qi) {
        const int code = (isdf.kpos[qi][0] * isdf.mesh[1] + isdf.kpos[qi][1]) * isdf.mesh[2] + isdf.kpos[qi][2];
        c64* dst = bar_W_sex_q.data() + static_cast<std::size_t>(qi) * mm;
        for (int c = 0; c < nmu; ++c) {
          for (int r = 0; r <= c; ++r) {
            const c64 v1 = h_bw[static_cast<std::size_t>(r + c * nmu) * nk + code] * conv_scale;
            const c64 v2 = h_bw[static_cast<std::size_t>(c + r * nmu) * nk + code] * conv_scale;
            if (r == c) {
              dst[r + c * nmu].re += 0.5 * (v1.re + v2.re);
            } else {
              const c64 avg{0.5 * (v1.re + v2.re), 0.5 * (v1.im - v2.im)};
              dst[r + c * nmu] += avg;
              dst[c + r * nmu] += conj(avg);
            }
          }
        }
      }
    }

    // 4. Pull bar_G_k -> bar_Phi0_k[:, 0..nocc) -> st.d_bar_u0_mu
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      const int code = (isdf.kpos[k][0] * isdf.mesh[1] + isdf.kpos[k][1]) * isdf.mesh[2] + isdf.kpos[k][2];
      parallel_for(dev, mm, [=] __device__(i64 p) { d_mat_m[p] = d_bg_mesh[p * nk + code] * conv_scale; });
      sym_herm(dev, d_mat_m, nmu, 1);
      const c64* u0_k = st.d_u0_mu + static_cast<i64>(ks) * nmu * nb;
      const c64* ph_k = st.d_phi_phase + static_cast<i64>(k) * nmu;
      parallel_for(dev, nmu64 * nocc, [=] __device__(i64 t) { d_phi0_k[t] = u0_k[t] * ph_k[t % nmu64]; });
      gemm_batched(dev, 'N', 'N', nmu, nocc, nmu, c64{1.0, 0.0},
                   d_mat_m, nmu, 0, d_phi0_k, nmu, 0, c64{0.0, 0.0}, d_bphi0_k, nmu, 0, 1);
      c64* bu0_k = st.d_bar_u0_mu + static_cast<i64>(ks) * nmu * nb;
      parallel_for(dev, nmu64 * nocc, [=] __device__(i64 t) { bu0_k[t] += d_bphi0_k[t] * conj(ph_k[t % nmu64]); });
    }
  }
}

// Reusable pullback of Tr(bar_F * delta(psi^H (H_loc_srxc[opt_op] - a_lr K_LR - a_sr K_SR) psi)):
// Used for BOTH Stage 2 rSE pullback AND Stage 1 SEX-1shot F_loc_Q pullback!
void pullback_herm_operator_fmat_g(System& s, int nspin, int nb, const int nocc_sp[2], const Index& mesh,
                                   const c64* d_psi, const double* d_rho, const double* d_tau,
                                   const c64* d_rho_g, const double* d_w_occ,
                                   const c64* d_hpsi, const double* d_vtau_clamped,
                                   Hamiltonian& ham_op, const TenXcV7Options& opt_op,
                                   double a_lr_op, double a_sr_op, const c64* d_bar_f,
                                   bool want_forces, bool want_stress,
                                   c64* d_g_ket, std::vector<Vec3>& forces, double dE_deps[6]) {
  Device& dev = *s.dev;
  const PwBasis& full = *s.basis;
  WaveFft& wf = *s.wfft;
  RhoGrid& fine = *s.grid;
  const int nk = full.nk(), nks = nspin * nk, npw = full.npw_pad();
  const i64 nfft = fine.nfft(), ng_rho = fine.ng(), ns_fft = static_cast<i64>(nspin) * nfft;
  const i64 sw = static_cast<i64>(nb) * npw, sf = static_cast<i64>(nb) * nb, len = static_cast<i64>(nks) * sw;
  const int nb_sp[2] = {nb, nb};
  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  // 1. Direct ket pullback: g_ket += hpsi * bar_F
  gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
               d_hpsi, npw, sw, d_bar_f, nb, sf, c64{1.0, 0.0}, d_g_ket, npw, sw, nks);

  // 2. Local + Hartree + SR-XC + nonlocal + kinetic operator variation
  c64* d_half_w = ar.alloc<c64>(len);
  gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{0.5, 0.0},
               d_psi, npw, sw, d_bar_f, nb, sf, c64{0.0, 0.0}, d_half_w, npw, sw, nks);
  double* d_dr = ar.alloc<double>(ns_fft);
  double* d_dt = ar.alloc<double>(ns_fft);
  build_bilinear_density_tau(dev, wf, nspin, d_half_w, nb, d_psi, nb, nb_sp, d_dr, d_dt);

  double* d_dv = ar.alloc<double>(ns_fft);
  double* d_dvt = ar.alloc<double>(ns_fft);
  double sr_cl6[6] = {};
  target_srxc_directional(s, nspin, d_rho, d_tau, d_dr, d_dt, opt_op, d_dv, d_dvt, want_stress ? sr_cl6 : nullptr);
  c64* d_dv_g = nullptr;
  c64* d_dvt_g = nullptr;
  if (s.ions->has_core()) {
    d_dv_g = ar.alloc<c64>(ng_rho);
    d_dvt_g = ar.alloc<c64>(ng_rho);
    const double inv_ns = 1.0 / static_cast<double>(nspin);
    spin_combine_to_g(dev, fine, nspin, d_dv, inv_ns, d_dv_g);
    spin_combine_to_g(dev, fine, nspin, d_dvt, inv_ns, d_dvt_g);
  }
  if (want_stress) {
    double t1[6], t2[6];
    weighted_tau_strain(dev, wf, nspin, d_psi, nb, d_w_occ, d_dvt, t1);
    bilinear_tau_strain(dev, wf, nspin, d_half_w, nb, d_psi, nb, nb_sp, d_vtau_clamped, t2);
    for (int c = 0; c < 6; ++c) dE_deps[c] += sr_cl6[c] - t1[c] - t2[c];
  }

  add_hartree_potential(dev, fine, nspin, d_dr, d_dv);
  if (ham_op.tau_paired()) {
    for (int sp = 0; sp < nspin; ++sp) {
      wf.add_laplacian(d_dvt + static_cast<i64>(sp) * nfft, d_dv + static_cast<i64>(sp) * nfft, 0.25);
    }
  }
  {
    ArenaScope vsc(ar);
    c64* d_vpsi = ar.alloc<c64>(len);
    ham_op.apply_potential<double>(d_psi, d_vpsi, nb, d_dv, d_dvt);
    parallel_for(dev, len, [=] __device__(i64 i) {
      const double ww = d_w_occ[i / npw];
      if (ww != 0.0) d_g_ket[i] += d_vpsi[i] * ww;
    });
  }

  c64* d_dr_g = ar.alloc<c64>(ng_rho);
  spin_combine_to_g(dev, fine, nspin, d_dr, 1.0, d_dr_g);
  add_local_and_core_derivs(s, d_dr_g, d_dv_g, d_dvt_g,
                            want_forces ? &forces : nullptr, want_stress ? dE_deps : nullptr);
  if (s.nonlocal->nproj() > 0) {
    ArenaScope nsc(ar);
    c64* d_y = ar.alloc<c64>(static_cast<i64>(nks) * s.nonlocal->nproj() * npw);
    build_bilinear_projector_adjoint(dev, full, *s.nonlocal, nspin, d_half_w, nb, d_psi, nb, nb_sp, d_y);
    if (want_forces) add_projector_forces_g(dev, full, *s.nonlocal, nspin, s.nonlocal->d_table(), d_y, forces);
    if (want_stress) {
      double v6[6];
      s.nonlocal->contract_strain(*s.atoms, d_y, nspin, v6);
      for (int c = 0; c < 6; ++c) dE_deps[c] += v6[c];
    }
  }
  if (want_stress) {
    const double* kpg = full.d_kpg();
    const auto sk = reduce_sum<6>(dev, len, [=] __device__(i64 i, double* acc) {
      const int g = static_cast<int>(i % npw);
      const int ik = static_cast<int>(((i / npw) / nb) % nk);
      const double* q = kpg + (static_cast<i64>(ik) * npw + g) * 3;
      const double re = 2.0 * (d_half_w[i].re * d_psi[i].re + d_half_w[i].im * d_psi[i].im);
      acc[0] -= re * q[0] * q[0];
      acc[1] -= re * q[1] * q[1];
      acc[2] -= re * q[2] * q[2];
      acc[3] -= re * q[1] * q[2];
      acc[4] -= re * q[0] * q[2];
      acc[5] -= re * q[0] * q[1];
    });
    for (int c = 0; c < 6; ++c) dE_deps[c] += sk[c];
    add_bilinear_hartree_strain(dev, full, d_dr_g, d_rho_g, 1.0, dE_deps);
  }

  // 3. Exact range-separated EXX response & explicit strain of Tr(bar_F * (-(a_lr K_LR + a_sr K_SR)))
  if (std::abs(a_lr_op) > 1.0e-14 || std::abs(a_sr_op) > 1.0e-14) {
    const double omega_x_eff = (opt_op.omega_x > 0.0) ? opt_op.omega_x : opt_op.omega_lo;
    for (int sp = 0; sp < nspin; ++sp) {
      const int nocc = nocc_sp[sp];
      if (nocc <= 0) continue;
      ArenaScope esc(ar);
      c64* d_V = ar.alloc<c64>(static_cast<i64>(nk) * sf);
      double* d_lam = ar.alloc<double>(static_cast<i64>(nk) * nb);
      dev.copy(d_V, d_bar_f + static_cast<i64>(sp) * nk * sf, static_cast<std::size_t>(nk) * sf * sizeof(c64));
      heev_batched(dev, d_V, nb, d_lam, nk, false);
      c64* d_phi = ar.alloc<c64>(static_cast<i64>(nk) * sw);
      const c64* psi_sp = d_psi + static_cast<i64>(sp) * nk * sw;
      gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
                   psi_sp, npw, sw, d_V, nb, sf, c64{0.0, 0.0}, d_phi, npw, sw, nk);
      std::vector<double> h_lam(static_cast<std::size_t>(nk) * nb);
      dev.download(h_lam.data(), d_lam, h_lam.size() * sizeof(double));
      std::vector<double> wB_occ(static_cast<std::size_t>(nk) * nocc, 1.0);
      eval_bilinear_exx_fp64(dev, wf, full, mesh,
                             psi_sp, nb, nocc, wB_occ,
                             d_phi, nb, nb, h_lam,
                             omega_x_eff, a_lr_op, a_sr_op,
                             d_g_ket + static_cast<i64>(sp) * nk * sw, nb, /*scale_hA_by_wA=*/true,
                             want_stress ? dE_deps : nullptr);
    }
  }
}

// Reusable exact pullback of velocity adjoint h_bar_v[3][nks][nb x nb] -> d_g_ket, forces, dE_deps, d_dtau_extra.
void pullback_velocity_g(System& s, int nspin, int nb, const c64* d_psi, const double* d_vtau_vel,
                         const std::vector<c64>& h_bar_v, bool want_forces, bool want_stress,
                         c64* d_g_ket, std::vector<Vec3>& forces, double dE_deps[6],
                         double* d_dtau_extra) {
  if (h_bar_v.empty()) return;
  Device& dev = *s.dev;
  const PwBasis& full = *s.basis;
  WaveFft& wf = *s.wfft;
  const int nk = full.nk(), nks = nspin * nk, npw = full.npw_pad();
  const i64 nfft = wf.nfft(), sw = static_cast<i64>(nb) * npw, sf = static_cast<i64>(nb) * nb;
  const i64 len = static_cast<i64>(nks) * sw;
  const double vol = s.lat.volume();
  const bool has_vtau = (d_vtau_vel != nullptr);

  Arena& ar = dev.arena();
  ArenaScope vsc(ar);
  c64* d_bv3 = ar.alloc<c64>(3LL * nks * sf);
  dev.upload(d_bv3, h_bar_v.data(), h_bar_v.size() * sizeof(c64));

  const double* kpg = full.d_kpg();
  const i32* fidx = full.d_fft_index();
  const double inv_nf = 1.0 / static_cast<double>(nfft);
  const double inv_vol = 1.0 / vol;
  c64* d_vt_psi = nullptr;
  if (has_vtau) {
    d_vt_psi = ar.alloc<c64>(len);
    const int bmax = std::max(1, wf.batch());
    c64* box = wf.buffer();
    const i64 total_w = static_cast<i64>(nks) * nb;
    for (i64 w0 = 0; w0 < total_w; w0 += bmax) {
      const int cnt = static_cast<int>(std::min<i64>(bmax, total_w - w0));
      wf.to_real<double>(d_psi, w0, cnt, nb);
      parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 i) {
        const i64 w = w0 + i / nfft;
        const int sp = static_cast<int>((w / nb) / nk);
        box[i] = box[i] * (0.5 * d_vtau_vel[static_cast<i64>(sp) * nfft + (i % nfft)] * inv_nf);
      });
      wf.to_recip<double>(cnt);
      parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
        const int g = static_cast<int>(i % npw);
        const i64 j = i / npw, w = w0 + j;
        const int ik = static_cast<int>((w / nb) % nk);
        const i32 idx = fidx[static_cast<i64>(ik) * npw + g];
        d_vt_psi[w * npw + g] = (idx >= 0) ? box[j * nfft + idx] : c64{0.0, 0.0};
      });
    }
  }

  const NonlocalProjectors& nl = *s.nonlocal;
  const int nproj = nl.nproj();
  const i64 tstride = nl.table_stride();
  const i64 pstride = static_cast<i64>(nproj) * nb;
  c64* d_dB3 = (nproj > 0) ? ar.alloc<c64>(3LL * nk * tstride) : nullptr;
  c64* d_P = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nks) * pstride) : nullptr;
  c64* d_DP = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nks) * pstride) : nullptr;
  c64* d_yB_tot = (nproj > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nk) * tstride) : nullptr;
  c64* d_ydB3 = (nproj > 0) ? ar.alloc_zero<c64>(3LL * nk * tstride) : nullptr;
  if (nproj > 0) {
    nl.gradient_table(*s.atoms, d_dB3);
    for (int sp = 0; sp < nspin; ++sp) {
      gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                   nl.d_table(), npw, tstride,
                   d_psi + static_cast<i64>(sp) * nk * sw, npw, sw,
                   c64{0.0, 0.0}, d_P + static_cast<i64>(sp) * nk * pstride, nproj, pstride, nk);
    }
    nl.apply_d(d_P, d_DP, static_cast<i64>(nks) * nb, nb);
  }

  c64* d_va_psi = ar.alloc<c64>(len);
  c64* d_W_vel = ar.alloc<c64>(len);
  c64* d_dP = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nks) * pstride) : nullptr;
  c64* d_DdP = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nks) * pstride) : nullptr;
  c64* d_Q = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nks) * pstride) : nullptr;
  c64* d_DQ = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nks) * pstride) : nullptr;
  c64* d_dQ = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nks) * pstride) : nullptr;
  c64* d_DdQ = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nks) * pstride) : nullptr;

  for (int alpha = 0; alpha < 3; ++alpha) {
    const c64* d_bva = d_bv3 + static_cast<i64>(alpha) * nks * sf;
    parallel_for(dev, len, [=] __device__(i64 i) {
      const int g = static_cast<int>(i % npw);
      const int ik = static_cast<int>(((i / npw) / nb) % nk);
      const i64 kg = static_cast<i64>(ik) * npw + g;
      const double pa = (fidx[kg] >= 0) ? kpg[3 * kg + alpha] : 0.0;
      d_va_psi[i] = d_psi[i] * pa;
    });
    if (has_vtau) {
      const int bmax = std::max(1, wf.batch());
      c64* box = wf.buffer();
      const i64 total_w = static_cast<i64>(nks) * nb;
      for (i64 w0 = 0; w0 < total_w; w0 += bmax) {
        const int cnt = static_cast<int>(std::min<i64>(bmax, total_w - w0));
        wf.to_real<double>(d_va_psi, w0, cnt, nb);
        parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 i) {
          const i64 w = w0 + i / nfft;
          const int sp = static_cast<int>((w / nb) / nk);
          box[i] = box[i] * (0.5 * d_vtau_vel[static_cast<i64>(sp) * nfft + (i % nfft)] * inv_nf);
        });
        wf.to_recip<double>(cnt);
        parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw);
          const i64 j = i / npw, w = w0 + j;
          const int ik = static_cast<int>((w / nb) % nk);
          const i64 kg = static_cast<i64>(ik) * npw + g;
          const i32 idx = fidx[kg];
          if (idx >= 0) d_va_psi[w * npw + g] += box[j * nfft + idx] + d_vt_psi[w * npw + g] * kpg[3 * kg + alpha];
        });
      }
    }
    if (nproj > 0) {
      const c64* d_dBa = d_dB3 + static_cast<i64>(alpha) * nk * tstride;
      for (int sp = 0; sp < nspin; ++sp) {
        gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                     d_dBa, npw, tstride,
                     d_psi + static_cast<i64>(sp) * nk * sw, npw, sw,
                     c64{0.0, 0.0}, d_dP + static_cast<i64>(sp) * nk * pstride, nproj, pstride, nk);
      }
      nl.apply_d(d_dP, d_DdP, static_cast<i64>(nks) * nb, nb);
      for (int sp = 0; sp < nspin; ++sp) {
        gemm_batched(dev, 'N', 'N', npw, nb, nproj, c64{1.0, 0.0},
                     d_dBa, npw, tstride,
                     d_DP + static_cast<i64>(sp) * nk * pstride, nproj, pstride,
                     c64{1.0, 0.0}, d_va_psi + static_cast<i64>(sp) * nk * sw, npw, sw, nk);
        gemm_batched(dev, 'N', 'N', npw, nb, nproj, c64{1.0, 0.0},
                     nl.d_table(), npw, tstride,
                     d_DdP + static_cast<i64>(sp) * nk * pstride, nproj, pstride,
                     c64{1.0, 0.0}, d_va_psi + static_cast<i64>(sp) * nk * sw, npw, sw, nk);
      }
    }

    gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
                 d_va_psi, npw, sw, d_bva, nb, sf, c64{1.0, 0.0}, d_g_ket, npw, sw, nks);
    gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
                 d_psi, npw, sw, d_bva, nb, sf, c64{0.0, 0.0}, d_W_vel, npw, sw, nks);

    if (want_stress) {
      const auto sk = reduce_sum<6>(dev, len, [=] __device__(i64 i, double* acc) {
        const int g = static_cast<int>(i % npw);
        const int ik = static_cast<int>(((i / npw) / nb) % nk);
        const i64 kg = static_cast<i64>(ik) * npw + g;
        if (fidx[kg] < 0) return;
        const double re = d_W_vel[i].re * d_psi[i].re + d_W_vel[i].im * d_psi[i].im;
        const double q[3] = {kpg[3 * kg], kpg[3 * kg + 1], kpg[3 * kg + 2]};
        const int row6[6] = {0, 1, 2, 1, 0, 0}, col6[6] = {0, 1, 2, 2, 2, 1};
        for (int c = 0; c < 6; ++c) {
          const int ea = row6[c], eb = col6[c];
          double dq = 0.0;
          if (alpha == ea) dq -= 0.5 * q[eb];
          if (alpha == eb) dq -= 0.5 * q[ea];
          acc[c] += re * dq;
        }
      });
      for (int c = 0; c < 6; ++c) dE_deps[c] += sk[c];
    }

    if (has_vtau && d_dtau_extra) {
      ArenaScope tsc(ar);
      const int bmax = std::max(1, wf.batch());
      c64* box = wf.buffer();
      c64* tmp1 = ar.alloc<c64>(static_cast<i64>(bmax) * nfft);
      c64* tmp2 = ar.alloc<c64>(static_cast<i64>(bmax) * nfft);
      for (int sp = 0; sp < nspin; ++sp) {
        double* dt_s = d_dtau_extra + static_cast<i64>(sp) * nfft;
        for (int k = 0; k < nk; ++k) {
          const int ks = sp * nk + k;
          for (int b0 = 0; b0 < nb; b0 += bmax) {
            const int cnt = std::min(bmax, nb - b0);
            const i64 w0 = static_cast<i64>(ks) * nb + b0;
            wf.to_real<double>(d_W_vel, w0, cnt, nb);
            dev.copy(tmp1, box, static_cast<std::size_t>(cnt) * nfft * sizeof(c64));
            wf.to_real_grad(d_psi, w0, cnt, nb, alpha);
            dev.copy(tmp2, box, static_cast<std::size_t>(cnt) * nfft * sizeof(c64));
            parallel_for(dev, nfft, [=] __device__(i64 r) {
              double acc = 0.0;
              for (int j = 0; j < cnt; ++j) {
                const c64 a = tmp1[j * nfft + r], b = tmp2[j * nfft + r];
                acc += a.re * b.re + a.im * b.im;
              }
              dt_s[r] += 0.5 * acc * inv_vol;
            });
            wf.to_real_grad(d_W_vel, w0, cnt, nb, alpha);
            dev.copy(tmp1, box, static_cast<std::size_t>(cnt) * nfft * sizeof(c64));
            wf.to_real<double>(d_psi, w0, cnt, nb);
            parallel_for(dev, nfft, [=] __device__(i64 r) {
              double acc = 0.0;
              for (int j = 0; j < cnt; ++j) {
                const c64 a = tmp1[j * nfft + r], b = box[j * nfft + r];
                acc += a.re * b.re + a.im * b.im;
              }
              dt_s[r] += 0.5 * acc * inv_vol;
            });
          }
        }
      }
      if (want_stress) {
        c64* d_vt_W = ar.alloc<c64>(len);
        const i64 total_w = static_cast<i64>(nks) * nb;
        for (i64 w0 = 0; w0 < total_w; w0 += bmax) {
          const int cnt = static_cast<int>(std::min<i64>(bmax, total_w - w0));
          wf.to_real<double>(d_W_vel, w0, cnt, nb);
          parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 i) {
            const i64 w = w0 + i / nfft;
            const int sp = static_cast<int>((w / nb) / nk);
            box[i] = box[i] * (0.5 * d_vtau_vel[static_cast<i64>(sp) * nfft + (i % nfft)] * inv_nf);
          });
          wf.to_recip<double>(cnt);
          parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
            const int g = static_cast<int>(i % npw);
            const i64 j = i / npw, w = w0 + j;
            const int ik = static_cast<int>((w / nb) % nk);
            const i32 idx = fidx[static_cast<i64>(ik) * npw + g];
            d_vt_W[w * npw + g] = (idx >= 0) ? box[j * nfft + idx] : c64{0.0, 0.0};
          });
        }
        const auto st_v = reduce_sum<6>(dev, len, [=] __device__(i64 i, double* acc) {
          const int g = static_cast<int>(i % npw);
          const int ik = static_cast<int>(((i / npw) / nb) % nk);
          const i64 kg = static_cast<i64>(ik) * npw + g;
          if (fidx[kg] < 0) return;
          const double re = (d_W_vel[i].re * d_vt_psi[i].re + d_W_vel[i].im * d_vt_psi[i].im) +
                            (d_vt_W[i].re * d_psi[i].re + d_vt_W[i].im * d_psi[i].im);
          const double q[3] = {kpg[3 * kg], kpg[3 * kg + 1], kpg[3 * kg + 2]};
          const int row6[6] = {0, 1, 2, 1, 0, 0}, col6[6] = {0, 1, 2, 2, 2, 1};
          for (int c = 0; c < 6; ++c) {
            const int ea = row6[c], eb = col6[c];
            double dq = 0.0;
            if (alpha == ea) dq -= 0.5 * q[eb];
            if (alpha == eb) dq -= 0.5 * q[ea];
            acc[c] += re * dq;
          }
        });
        for (int c = 0; c < 6; ++c) dE_deps[c] += st_v[c];
      }
    }

    if (nproj > 0) {
      const c64* d_dBa = d_dB3 + static_cast<i64>(alpha) * nk * tstride;
      for (int sp = 0; sp < nspin; ++sp) {
        gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                     nl.d_table(), npw, tstride,
                     d_W_vel + static_cast<i64>(sp) * nk * sw, npw, sw,
                     c64{0.0, 0.0}, d_Q + static_cast<i64>(sp) * nk * pstride, nproj, pstride, nk);
        gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                     d_dBa, npw, tstride,
                     d_W_vel + static_cast<i64>(sp) * nk * sw, npw, sw,
                     c64{0.0, 0.0}, d_dQ + static_cast<i64>(sp) * nk * pstride, nproj, pstride, nk);
      }
      nl.apply_d(d_Q, d_DQ, static_cast<i64>(nks) * nb, nb);
      nl.apply_d(d_dQ, d_DdQ, static_cast<i64>(nks) * nb, nb);

      c64* d_ydBa = d_ydB3 + static_cast<i64>(alpha) * nk * tstride;
      for (int sp = 0; sp < nspin; ++sp) {
        const c64* w_s = d_W_vel + static_cast<i64>(sp) * nk * sw;
        const c64* p_s = d_psi + static_cast<i64>(sp) * nk * sw;
        const c64* ddp_s = d_DdP + static_cast<i64>(sp) * nk * pstride;
        const c64* ddq_s = d_DdQ + static_cast<i64>(sp) * nk * pstride;
        const c64* dp_s = d_DP + static_cast<i64>(sp) * nk * pstride;
        const c64* dq_s = d_DQ + static_cast<i64>(sp) * nk * pstride;
        gemm_batched(dev, 'N', 'C', npw, nproj, nb, c64{0.5, 0.0},
                     w_s, npw, sw, ddp_s, nproj, pstride, c64{1.0, 0.0}, d_yB_tot, npw, tstride, nk);
        gemm_batched(dev, 'N', 'C', npw, nproj, nb, c64{0.5, 0.0},
                     p_s, npw, sw, ddq_s, nproj, pstride, c64{1.0, 0.0}, d_yB_tot, npw, tstride, nk);
        gemm_batched(dev, 'N', 'C', npw, nproj, nb, c64{0.5, 0.0},
                     w_s, npw, sw, dp_s, nproj, pstride, c64{1.0, 0.0}, d_ydBa, npw, tstride, nk);
        gemm_batched(dev, 'N', 'C', npw, nproj, nb, c64{0.5, 0.0},
                     p_s, npw, sw, dq_s, nproj, pstride, c64{1.0, 0.0}, d_ydBa, npw, tstride, nk);
      }
    }
  }

  if (nproj > 0) {
    if (want_forces) {
      add_projector_forces_g(dev, full, nl, 1, nl.d_table(), d_yB_tot, forces);
      for (int alpha = 0; alpha < 3; ++alpha) {
        add_projector_forces_g(dev, full, nl, 1, d_dB3 + static_cast<i64>(alpha) * nk * tstride,
                               d_ydB3 + static_cast<i64>(alpha) * nk * tstride, forces);
      }
    }
    if (want_stress) {
      double v6[6], dv6[6];
      nl.contract_strain(*s.atoms, d_yB_tot, 1, v6);
      contract_grad_table_strain(s, d_ydB3, dv6);
      for (int c = 0; c < 6; ++c) dE_deps[c] += v6[c] + dv6[c];
    }
  }
}

// Race-free pullback of transition matrix d_bar_M_mu[nmu x nt] into d_bar_phi_cur_mu[ks/ksp][nmu x nb]!
void pullback_m_mu_to_phi_g(Device& dev, int nmu, int nb, int nt,
                            const std::vector<int>& ns, const std::vector<int>& ms,
                            const c64* d_phi_L, const c64* d_phi_R,
                            const c64* d_bar_M_mu, c64* d_bar_phi_L, c64* d_bar_phi_R) {
  if (nt <= 0 || nmu <= 0) return;
  // Build compact per-band CSR lists on host (nt <= nb*nb, tiny!) so GPU kernel is 100% race-free!
  std::vector<std::vector<int>> t_by_n(nb), t_by_m(nb);
  for (int t = 0; t < nt; ++t) {
    t_by_n[ns[t]].push_back(t);
    t_by_m[ms[t]].push_back(t);
  }
  std::vector<i32> h_off_n(nb + 1, 0), h_lst_n, h_ms_n;
  std::vector<i32> h_off_m(nb + 1, 0), h_lst_m, h_ns_m;
  h_lst_n.reserve(nt); h_ms_n.reserve(nt);
  h_lst_m.reserve(nt); h_ns_m.reserve(nt);
  for (int b = 0; b < nb; ++b) {
    for (int t : t_by_n[b]) { h_lst_n.push_back(t); h_ms_n.push_back(ms[t]); }
    h_off_n[b + 1] = static_cast<i32>(h_lst_n.size());
    for (int t : t_by_m[b]) { h_lst_m.push_back(t); h_ns_m.push_back(ns[t]); }
    h_off_m[b + 1] = static_cast<i32>(h_lst_m.size());
  }

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  i32* d_off_n = ar.alloc<i32>(nb + 1);
  i32* d_lst_n = ar.alloc<i32>(nt);
  i32* d_ms_n = ar.alloc<i32>(nt);
  i32* d_off_m = ar.alloc<i32>(nb + 1);
  i32* d_lst_m = ar.alloc<i32>(nt);
  i32* d_ns_m = ar.alloc<i32>(nt);
  dev.upload(d_off_n, h_off_n.data(), h_off_n.size() * sizeof(i32));
  dev.upload(d_lst_n, h_lst_n.data(), h_lst_n.size() * sizeof(i32));
  dev.upload(d_ms_n, h_ms_n.data(), h_ms_n.size() * sizeof(i32));
  dev.upload(d_off_m, h_off_m.data(), h_off_m.size() * sizeof(i32));
  dev.upload(d_lst_m, h_lst_m.data(), h_lst_m.size() * sizeof(i32));
  dev.upload(d_ns_m, h_ns_m.data(), h_ns_m.size() * sizeof(i32));

  const i64 nmu64 = nmu;
  parallel_for(dev, nmu64 * nb, [=] __device__(i64 idx) {
    const i64 mu = idx % nmu64, b = idx / nmu64;
    c64 accL{0.0, 0.0};
    for (int j = d_off_n[b]; j < d_off_n[b + 1]; ++j) {
      const i64 t = d_lst_n[j], m = d_ms_n[j];
      accL += conj_mul(d_bar_M_mu[mu + t * nmu64], d_phi_R[mu + m * nmu64]);
    }
    d_bar_phi_L[idx] += accL;
    c64 accR{0.0, 0.0};
    for (int j = d_off_m[b]; j < d_off_m[b + 1]; ++j) {
      const i64 t = d_lst_m[j], n = d_ns_m[j];
      accR += d_bar_M_mu[mu + t * nmu64] * d_phi_L[mu + n * nmu64];
    }
    d_bar_phi_R[idx] += accR;
  });
}

// Static SEX W_0(q) forward (when bar_W_sex_q == nullptr) OR exact reverse pullback (when bar_W_sex_q != nullptr)!
// Matches periodic_tenxc_v7.cu::build_static_w(first_iter=true) bit-for-bit on insulating cells (nspin=1, 2).
void sex_1shot_w0_forward_or_pullback(System& s, FixedIsdfGradState& st,
                                      const c64* d_psi_0, const c64* d_u0_all,
                                      const std::vector<double>& eps_0, const int nocc_sp[2],
                                      const double* d_rho0, const double* d_grad0, const double* d_tau0,
                                      const double* d_w_occ, const double* d_vtau_ks,
                                      const std::vector<c64>& h_vel_0, const TenXcV7Options& opt,
                                      bool fast_pi_sex, Hamiltonian& ham_ks,
                                      std::vector<c64>* W_sex_q_out,
                                      const std::vector<c64>* bar_W_sex_q_in,
                                      bool want_forces, bool want_stress,
                                      c64* d_g_ket_0, c64* d_g_real_0,
                                      std::vector<double>* h_d_eps_0, double* d_dtau_extra_ks,
                                      std::vector<Vec3>* forces_out, double* dE_deps) {
  Device& dev = *s.dev;
  const PwBasis& full = *s.basis;
  WaveFft& wf = *s.wfft;
  const PeriodicIsdfV7& isdf = st.isdf;
  const int nspin = st.nspin, nk = st.nk, nks = st.nks, nb = st.nb, nmu = st.nmu;
  const i64 nfft = st.nfft, mm = st.mm, sf = static_cast<i64>(nb) * nb;
  const i64 ns_fft = static_cast<i64>(nspin) * nfft;
  const i64 sw = static_cast<i64>(nb) * full.npw_pad(), len = static_cast<i64>(nks) * sw;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const double vol = isdf.vol, inv_vol_nk = 1.0 / (vol * static_cast<double>(nk));
  const double head_scale = std::sqrt(kFourPi * inv_vol_nk);
  const double sqrt_inv_vol_nk = std::sqrt(inv_vol_nk);
  const double omega_x = (opt.omega_x > 0.0) ? opt.omega_x : opt.omega_lo;
  const double inv_4w2 = 0.25 / (omega_x * omega_x);
  const bool do_bwd = (bar_W_sex_q_in != nullptr);
  const auto dims = full.fft_dims();
  const Mat3 B = full.lattice().b();
  const auto& kfrac = full.kfrac();

  if (W_sex_q_out) W_sex_q_out->assign(static_cast<std::size_t>(nk) * mm, c64{0.0, 0.0});

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  // Build parent Bloch orbitals at anchors: phi0_mu[ks, mu, b] = u0_mu[ks, mu, b] * phi_phase[k, mu]
  c64* d_phi0_mu = ar.alloc<c64>(static_cast<i64>(nks) * nmu * nb);
  c64* d_bar_phi0_mu = do_bwd ? ar.alloc_zero<c64>(static_cast<i64>(nks) * nmu * nb) : nullptr;
  {
    const i64 nmu64 = nmu, nb64 = nb;
    const c64* d_u0m = st.d_u0_mu;
    const c64* d_ph = st.d_phi_phase;
    parallel_for(dev, static_cast<i64>(nks) * nb64 * nmu64, [=] __device__(i64 t) {
      const i64 mu = t % nmu64;
      const i64 ks = t / (nmu64 * nb64);
      const i64 k = ks % nk;
      d_phi0_mu[t] = d_u0m[t] * d_ph[k * nmu64 + mu];
    });
  }

  // Iso-PGG & UEG fields at omega_x
  double* d_z2 = ar.alloc<double>(ns_fft);
  double* d_w_pgg = ar.alloc<double>(ns_fft);
  double* d_f_ueg = ar.alloc<double>(nfft);
  double* d_bar_wpgg = do_bwd ? ar.alloc_zero<double>(ns_fft) : nullptr;
  double* d_bar_fueg = do_bwd ? ar.alloc_zero<double>(nfft) : nullptr;
  double bar_w_pgg_mean[2] = {0.0, 0.0};
  const IsoUegState iso_st = compute_iso_ueg_g(dev, nspin, nfft, d_rho0, d_grad0, d_tau0, omega_x, opt.c_s,
                                               d_z2, d_w_pgg, d_f_ueg);

  std::vector<c64> h_bar_v_0(do_bwd && opt.include_head_wings ? static_cast<std::size_t>(3) * nks * sf : 0, c64{0.0, 0.0});

  const ZeroModeDeriv zm_x = zero_mode_and_strain(full.lattice(), isdf.mesh, omega_x);
  const double v_lr_00_eff = vol * static_cast<double>(nk) * zm_x.chi_lr;

  const Lattice sphere_lat = s.have_basis_cell ? Lattice(s.basis_cell) : full.lattice();
  double pcut = opt.pcut_sigma * omega_x;
  const double est_ng = (kFourPi / 3.0) * (pcut * pcut * pcut) * sphere_lat.volume() / (kTwoPi * kTwoPi * kTwoPi);
  if (est_ng > 900.0) pcut = std::min(pcut, 6.2 * omega_x);

  for (int qi = 0; qi < nk; ++qi) {
    const int qinv = isdf.neg_q[qi];
    if (qi > qinv) continue;
    const bool is_q0 = (isdf.kpos[qi][0] == 0 && isdf.kpos[qi][1] == 0 && isdf.kpos[qi][2] == 0);
    const bool do_hw = is_q0 && opt.include_head_wings;

    // Fold bar_W_sex_q[qinv] into qi when doing backward!
    std::vector<c64> h_bWq;
    if (do_bwd) {
      h_bWq.resize(static_cast<std::size_t>(mm));
      const c64* s1 = bar_W_sex_q_in->data() + static_cast<std::size_t>(qi) * mm;
      const c64* s2 = (qinv != qi) ? (bar_W_sex_q_in->data() + static_cast<std::size_t>(qinv) * mm) : nullptr;
      double max_a = 0.0;
      for (int c = 0; c < nmu; ++c) {
        for (int r = 0; r <= c; ++r) {
          const i64 p1 = r + static_cast<i64>(c) * nmu, p2 = c + static_cast<i64>(r) * nmu;
          const c64 v1 = s1[p1] + (s2 ? conj(s2[p1]) : c64{0.0, 0.0});
          const c64 v2 = s1[p2] + (s2 ? conj(s2[p2]) : c64{0.0, 0.0});
          const c64 vh = (r == c) ? c64{0.5 * (v1.re + v2.re), 0.0}
                                  : c64{0.5 * (v1.re + v2.re), 0.5 * (v1.im - v2.im)};
          h_bWq[p1] = vh;
          h_bWq[p2] = conj(vh);
          max_a = std::max(max_a, std::abs(vh.re) + std::abs(vh.im));
        }
      }
      if (max_a <= 1.0e-22) continue;
    }

    Vec3 q_frac{};
    for (int d = 0; d < 3; ++d) {
      const int qp = isdf.kpos[qi][d];
      q_frac[d] = static_cast<double>(qp > isdf.mesh[d] / 2 ? qp - isdf.mesh[d] : qp) / static_cast<double>(isdf.mesh[d]);
    }
    const Vec3 q_cart = vecmat(q_frac, B);
    const LrSphereG sp_g = build_lr_sphere_g(full.lattice(), sphere_lat, q_frac, omega_x, pcut);
    const int ng = sp_g.ng();
    if (ng == 0 && !is_q0) continue;

    ArenaScope qsc(ar);
    const i64 n64 = ng, ngg = n64 * n64;

    // Build Z_q_col[ng x nmu]
    c64* d_Zq = (ng > 0) ? ar.alloc<c64>(static_cast<i64>(ng) * nmu) : nullptr;
    c64* d_bar_Zq = (do_bwd && ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(ng) * nmu) : nullptr;
    if (ng > 0) {
      std::vector<c64> h_zq(static_cast<std::size_t>(ng) * nmu, c64{0.0, 0.0});
      std::vector<int> g_to_act(ng, -1);
      for (int g = 0; g < ng; ++g) {
        const int i0 = wrap_mod(sp_g.miller[3 * g + 0], dims[0]);
        const int i1 = wrap_mod(sp_g.miller[3 * g + 1], dims[1]);
        const int i2 = wrap_mod(sp_g.miller[3 * g + 2], dims[2]);
        g_to_act[g] = isdf.fft_to_act[(i0 * dims[1] + i1) * dims[2] + i2];
      }
      for (int mu = 0; mu < nmu; ++mu) {
        const double ang = -(q_cart[0] * isdf.r_cart_mu[3 * mu + 0] +
                             q_cart[1] * isdf.r_cart_mu[3 * mu + 1] +
                             q_cart[2] * isdf.r_cart_mu[3 * mu + 2]);
        const c64 ph{std::cos(ang), std::sin(ang)};
        const c64* zsrc = isdf.zeta_g_act.data() + static_cast<std::size_t>(mu) * isdf.ng_act;
        c64* zdst = h_zq.data() + static_cast<std::size_t>(mu) * ng;
        for (int g = 0; g < ng; ++g) {
          const int ag = g_to_act[g];
          if (ag >= 0) zdst[g] = zsrc[ag] * ph;
        }
      }
      dev.upload(d_Zq, h_zq.data(), h_zq.size() * sizeof(c64));
    }

    // Build insulating static transitions & H_stat
    struct KTransS {
      int kp = 0;
      std::vector<int> ns, ms;
      std::vector<double> df, de, ws;
      std::vector<c64> h_head;
      std::vector<i32> sidx;
    };
    std::vector<KTransS> kts(nks);
    double H_stat[2][3][3] = {};
    for (int sp = 0; sp < nspin; ++sp) {
      const int nocc = nocc_sp[sp];
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        auto& kt = kts[ks];
        kt.kp = isdf.kslot[shifted_code(isdf.kpos[k], isdf.kpos[qi], +1, isdf.mesh)];
        const int ksp = sp * nk + kt.kp;
        if (nocc > 0) {
          for (int n = opt.ncore; n < nb; ++n) {
            const double fn = (n < nocc) ? 1.0 : 0.0;
            const double en = eps_0[static_cast<std::size_t>(ks) * nb + n];
            for (int m = opt.ncore; m < nb; ++m) {
              const double fm = (m < nocc) ? 1.0 : 0.0;
              const double df = fn - fm;
              const double de = eps_0[static_cast<std::size_t>(ksp) * nb + m] - en;
              if (std::abs(df) > 1.0e-12 && std::abs(de) > 1.0e-7) {
                const double wst = std::max(0.0, g_s * df / de);
                if (wst > 1.0e-14) {
                  kt.ns.push_back(n);
                  kt.ms.push_back(m);
                  kt.df.push_back(df);
                  kt.de.push_back(de);
                  kt.ws.push_back(wst);
                }
              }
            }
          }
        }
        const int nt = static_cast<int>(kt.ns.size());
        if (do_hw && nt > 0) {
          kt.h_head.assign(static_cast<std::size_t>(3) * nt, c64{0.0, 0.0});
          for (int t = 0; t < nt; ++t) {
            if (std::abs(kt.de[t]) >= kDegTolGrad) {
              const double fac = head_scale / kt.de[t];
              for (int a = 0; a < 3; ++a) {
                const c64 vnm = h_vel_0[(static_cast<i64>(a) * nks + ks) * sf + static_cast<i64>(kt.ms[t]) * nb + kt.ns[t]];
                kt.h_head[3 * t + a] = vnm * fac;
              }
              for (int a = 0; a < 3; ++a) {
                const c64 ha = kt.h_head[3 * t + a];
                for (int b = 0; b < 3; ++b) {
                  const c64 hb = kt.h_head[3 * t + b];
                  H_stat[sp][a][b] += kt.ws[t] * (ha.re * hb.re + ha.im * hb.im);
                }
              }
            }
          }
        }
        if (!fast_pi_sex && ng > 0) {
          int fold[3];
          for (int d = 0; d < 3; ++d) fold[d] = static_cast<int>(std::llround(kfrac[kt.kp][d] - kfrac[k][d] - q_frac[d]));
          kt.sidx.resize(ng);
          for (int g = 0; g < ng; ++g) {
            const int i0 = wrap_mod(sp_g.miller[3 * g + 0] - fold[0], dims[0]);
            const int i1 = wrap_mod(sp_g.miller[3 * g + 1] - fold[1], dims[1]);
            const int i2 = wrap_mod(sp_g.miller[3 * g + 2] - fold[2], dims[2]);
            kt.sidx[g] = (i0 * dims[1] + i1) * dims[2] + i2;
          }
        }
      }
    }

    // Build Pi_stat[nspin][ng x ng] and W_stat[nspin][3 x ng] (via ISDF when fast_pi_sex, else exact-FFT)
    c64* d_Pi_stat = (ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * ngg) : nullptr;
    c64* d_Pi_stat_mu = fast_pi_sex ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * mm) : nullptr;
    c64* d_W_stat = (do_hw && ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * 3 * ng) : nullptr;
    c64* d_W_stat_mu = (do_hw && fast_pi_sex) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * 3 * nmu) : nullptr;
    std::vector<std::vector<c64>> h_M_cache(do_bwd ? nks : 0);

    for (int sp = 0; sp < nspin; ++sp) {
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        const auto& kt = kts[ks];
        const int nt = static_cast<int>(kt.ns.size());
        if (nt == 0 || (ng == 0 && !fast_pi_sex)) continue;
        ArenaScope ksc(ar);
        const int dim = fast_pi_sex ? nmu : ng;
        const i64 d64 = dim;
        c64* d_M = ar.alloc<c64>(d64 * nt);
        if (fast_pi_sex) {
          i32* d_ns = ar.alloc<i32>(nt);
          i32* d_ms = ar.alloc<i32>(nt);
          dev.upload(d_ns, kt.ns.data(), kt.ns.size() * sizeof(i32));
          dev.upload(d_ms, kt.ms.data(), kt.ms.size() * sizeof(i32));
          const c64* phiL = d_phi0_mu + static_cast<i64>(ks) * nmu * nb;
          const c64* phiR = d_phi0_mu + static_cast<i64>(sp * nk + kt.kp) * nmu * nb;
          parallel_for(dev, d64 * nt, [=] __device__(i64 idx) {
            const i64 mu = idx % d64, t = idx / d64;
            d_M[idx] = conj_mul(phiL[mu + static_cast<i64>(d_ns[t]) * d64], phiR[mu + static_cast<i64>(d_ms[t]) * d64]);
          });
        } else {
          i32* d_sidx = ar.alloc<i32>(ng);
          dev.upload(d_sidx, kt.sidx.data(), kt.sidx.size() * sizeof(i32));
          const int bmax = std::max(1, wf.batch());
          c64* box = wf.buffer();
          const double inv_nf = 1.0 / static_cast<double>(nfft);
          i32* d_nc = ar.alloc<i32>(bmax);
          i32* d_mc = ar.alloc<i32>(bmax);
          const c64* uL = d_u0_all + static_cast<i64>(ks) * nb * nfft;
          const c64* uR = d_u0_all + static_cast<i64>(sp * nk + kt.kp) * nb * nfft;
          for (int t0 = 0; t0 < nt; t0 += bmax) {
            const int cnt = std::min(bmax, nt - t0);
            dev.upload(d_nc, kt.ns.data() + t0, static_cast<std::size_t>(cnt) * sizeof(i32));
            dev.upload(d_mc, kt.ms.data() + t0, static_cast<std::size_t>(cnt) * sizeof(i32));
            parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 idx) {
              const i64 j = idx / nfft, r = idx - j * nfft;
              box[idx] = conj_mul(uL[r + static_cast<i64>(d_nc[j]) * nfft], uR[r + static_cast<i64>(d_mc[j]) * nfft]);
            });
            wf.fft().forward(box, cnt);
            c64* dst = d_M + static_cast<i64>(t0) * ng;
            parallel_for(dev, d64 * cnt, [=] __device__(i64 idx) {
              dst[idx] = box[(idx / d64) * nfft + d_sidx[idx % d64]] * inv_nf;
            });
          }
        }
        if (do_bwd) {
          h_M_cache[ks].resize(static_cast<std::size_t>(dim) * nt);
          dev.download(h_M_cache[ks].data(), d_M, h_M_cache[ks].size() * sizeof(c64));
        }
        double* d_ws = ar.alloc<double>(nt);
        dev.upload(d_ws, kt.ws.data(), kt.ws.size() * sizeof(double));
        c64* d_Msc = ar.alloc<c64>(d64 * nt);
        parallel_for(dev, d64 * nt, [=] __device__(i64 idx) { d_Msc[idx] = d_M[idx] * (d_ws[idx / d64] * inv_vol_nk); });
        c64* d_Pi_dst = fast_pi_sex ? (d_Pi_stat_mu + static_cast<i64>(sp) * mm) : (d_Pi_stat + static_cast<i64>(sp) * ngg);
        gemm_batched(dev, 'N', 'C', dim, dim, nt, c64{1.0, 0.0}, d_Msc, dim, 0, d_M, dim, 0, c64{1.0, 0.0}, d_Pi_dst, dim, 0, 1);
        if (do_hw && (fast_pi_sex || ng > 0)) {
          c64* d_hd = ar.alloc<c64>(3LL * nt);
          c64* d_hsc = ar.alloc<c64>(3LL * nt);
          dev.upload(d_hd, kt.h_head.data(), kt.h_head.size() * sizeof(c64));
          parallel_for(dev, 3LL * nt, [=] __device__(i64 idx) { d_hsc[idx] = d_hd[idx] * (d_ws[idx / 3] * sqrt_inv_vol_nk); });
          c64* d_W_dst = fast_pi_sex ? (d_W_stat_mu + static_cast<i64>(sp) * 3 * nmu) : (d_W_stat + static_cast<i64>(sp) * 3 * ng);
          gemm_batched(dev, 'N', 'C', 3, dim, nt, c64{1.0, 0.0}, d_hsc, 3, 0, d_M, dim, 0, c64{1.0, 0.0}, d_W_dst, 3, 0, 1);
        }
      }
    }
    if (d_Pi_stat_mu) sym_herm(dev, d_Pi_stat_mu, nmu, nspin);
    if (fast_pi_sex && ng > 0 && d_Zq) {
      ArenaScope psc(ar);
      c64* d_tmp = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
      for (int sp = 0; sp < nspin; ++sp) {
        gemm_batched(dev, 'N', 'N', ng, nmu, nmu, c64{1.0, 0.0}, d_Zq, ng, 0, d_Pi_stat_mu + static_cast<i64>(sp) * mm, nmu, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
        gemm_batched(dev, 'N', 'C', ng, ng, nmu, c64{1.0, 0.0}, d_tmp, ng, 0, d_Zq, ng, 0, c64{0.0, 0.0}, d_Pi_stat + static_cast<i64>(sp) * ngg, ng, 0, 1);
        if (do_hw && d_W_stat && d_W_stat_mu) {
          gemm_batched(dev, 'N', 'C', 3, ng, nmu, c64{1.0, 0.0}, d_W_stat_mu + static_cast<i64>(sp) * 3 * nmu, 3, 0, d_Zq, ng, 0, c64{0.0, 0.0}, d_W_stat + static_cast<i64>(sp) * 3 * ng, 3, 0, 1);
        }
      }
    }
    if (d_Pi_stat) sym_herm(dev, d_Pi_stat, ng, nspin);

    // Build G-space V, W_iso, F_pgg, F_ueg, K_ch_body, K_ch_sq, and W_body
    double* d_vlr = (ng > 0) ? ar.alloc<double>(ng) : nullptr;
    c64* d_V = (ng > 0) ? ar.alloc_zero<c64>(ngg) : nullptr;
    c64* d_V_sq = (ng > 0) ? ar.alloc_zero<c64>(ngg) : nullptr;
    c64* d_W_iso[2] = {nullptr, nullptr};
    c64* d_Fpgg[2] = {nullptr, nullptr};
    c64* d_Kch_eigU = (ng > 0) ? ar.alloc<c64>(ngg) : nullptr;
    double* d_Kch_ev = (ng > 0) ? ar.alloc<double>(ng) : nullptr;
    c64* d_K_ch_sq = (ng > 0) ? ar.alloc<c64>(ngg) : nullptr;
    c64* d_Pi_tot = (ng > 0) ? ar.alloc<c64>(ngg) : nullptr;
    c64* d_Mscr = (ng > 0) ? ar.alloc<c64>(ngg) : nullptr;
    c64* d_X_invV = (ng > 0) ? ar.alloc<c64>(ngg) : nullptr;  // Mscr^{-1} * V_sq
    c64* d_Wbody = (ng > 0) ? ar.alloc<c64>(ngg) : nullptr;

    double tru_s = 0.0, trd_s = 0.0, trt_s = 0.0, wu_f_stat = 0.5, wd_f_stat = 0.5;
    double tr0_raw = 0.0, tr1_raw = 0.0;
    if (ng > 0) {
      dev.upload(d_vlr, sp_g.v_lr.data(), static_cast<std::size_t>(ng) * sizeof(double));
      parallel_for(dev, n64, [=] __device__(i64 g) {
        d_V[g + g * n64] = c64{d_vlr[g], 0.0};
        d_V_sq[g + g * n64] = c64{sqrt(d_vlr[g]), 0.0};
      });
      if (nspin == 1) {
        dev.copy(d_Pi_tot, d_Pi_stat, static_cast<std::size_t>(ngg) * sizeof(c64));
      } else {
        parallel_for(dev, ngg, [=] __device__(i64 i) { d_Pi_tot[i] = d_Pi_stat[i] + d_Pi_stat[ngg + i]; });
        const auto t0 = reduce_sum<1>(dev, n64, [=] __device__(i64 g, double* acc) { acc[0] += d_Pi_stat[g + g * n64].re; });
        const auto t1 = reduce_sum<1>(dev, n64, [=] __device__(i64 g, double* acc) { acc[0] += d_Pi_stat[ngg + g + g * n64].re; });
        tr0_raw = t0[0];
        tr1_raw = t1[0];
        tru_s = std::max(0.0, tr0_raw) + (do_hw ? (H_stat[0][0][0] + H_stat[0][1][1] + H_stat[0][2][2]) : 0.0);
        trd_s = std::max(0.0, tr1_raw) + (do_hw ? (H_stat[1][0][0] + H_stat[1][1][1] + H_stat[1][2][2]) : 0.0);
        trt_s = tru_s + trd_s;
        if (trt_s > 1.0e-25) {
          wu_f_stat = (tru_s * tru_s) / (trt_s * trt_s);
          wd_f_stat = (trd_s * trd_s) / (trt_s * trt_s);
        } else {
          wu_f_stat = wd_f_stat = 0.0;
        }
      }

      for (int sp = 0; sp < nspin; ++sp) {
        d_W_iso[sp] = ar.alloc<c64>(ngg);
        d_Fpgg[sp] = ar.alloc<c64>(ngg);
      }
      ArenaScope tsc(ar);
      i32* d_mil = ar.alloc<i32>(3LL * ng);
      dev.upload(d_mil, sp_g.miller.data(), sp_g.miller.size() * sizeof(i32));
      c64* d_Fueg = ar.alloc<c64>(ngg);
      build_field_toeplitz_g(dev, wf.fft(), d_f_ueg, d_mil, ng, d_Fueg);
      c64* d_Wsc = ar.alloc<c64>(ngg);
      for (int sp = 0; sp < nspin; ++sp) {
        build_field_toeplitz_g(dev, wf.fft(), d_w_pgg + static_cast<i64>(sp) * nfft, d_mil, ng, d_W_iso[sp]);
        c64* wi = d_W_iso[sp];
        parallel_for(dev, ngg, [=] __device__(i64 idx) { d_Wsc[idx] = wi[idx] * (-d_vlr[idx / n64]); });
        gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Wsc, ng, 0, wi, ng, 0, c64{0.0, 0.0}, d_Fpgg[sp], ng, 0, 1);
        sym_herm(dev, d_Fpgg[sp], ng, 1);
      }
      c64* d_K_raw = ar.alloc<c64>(ngg);
      if (nspin == 1) {
        c64* fp0 = d_Fpgg[0];
        parallel_for(dev, ngg, [=] __device__(i64 i) { d_K_raw[i] = d_V[i] + d_Fueg[i] + fp0[i] * 0.5; });
      } else {
        c64* fp0 = d_Fpgg[0];
        c64* fp1 = d_Fpgg[1];
        const double wuf = wu_f_stat, wdf = wd_f_stat;
        parallel_for(dev, ngg, [=] __device__(i64 i) { d_K_raw[i] = d_V[i] + d_Fueg[i] + fp0[i] * wuf + fp1[i] * wdf; });
      }
      psd_sqrt_herm_g(dev, ng, d_K_raw, d_Kch_eigU, d_Kch_ev, d_K_ch_sq, 1.0e-13);

      // Mscr = I + K_ch_sq * Pi_tot * K_ch_sq -> X_invV = Mscr^{-1} * V_sq, W_body = V_sq * X_invV
      c64* d_tmp = ar.alloc<c64>(ngg);
      gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_K_ch_sq, ng, 0, d_Pi_tot, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
      gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_K_ch_sq, ng, 0, c64{0.0, 0.0}, d_Mscr, ng, 0, 1);
      parallel_for(dev, n64, [=] __device__(i64 g) { d_Mscr[g + g * n64].re += 1.0; });
      sym_herm(dev, d_Mscr, ng, 1);
      c64* d_m_ev = ar.alloc<c64>(ngg);
      double* d_mev = ar.alloc<double>(ng);
      dev.copy(d_m_ev, d_Mscr, static_cast<std::size_t>(ngg) * sizeof(c64));
      heev_batched(dev, d_m_ev, ng, d_mev, 1, false);
      // X_invV = U diag(1/max(ev, 1e-12)) U^H V_sq
      parallel_for(dev, ngg, [=] __device__(i64 idx) {
        d_tmp[idx] = d_m_ev[idx] * (1.0 / fmax(d_mev[idx / n64], 1.0e-12));
      });
      c64* d_Minv = ar.alloc<c64>(ngg);
      gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_m_ev, ng, 0, c64{0.0, 0.0}, d_Minv, ng, 0, 1);
      parallel_for(dev, ngg, [=] __device__(i64 idx) {
        const i64 r = idx % n64, c = idx / n64;
        const double sc = sqrt(d_vlr[c]);
        d_X_invV[idx] = d_Minv[idx] * sc;
        d_Wbody[idx] = d_Minv[idx] * (sqrt(d_vlr[r]) * sc);
      });
      sym_herm(dev, d_Wbody, ng, 1);
    }

    // For q == 0: compute eps_inf_px, w00, and static wing Schur factor Y_px
    double H_tot_s[3][3] = {}, A_px_s[3][3] = {}, L_px_s[3][3] = {};
    double eps_inf_px[3] = {1.0, 1.0, 1.0};
    double head_k_fac_raw = 1.0, head_k_fac = 1.0, hu_h = 0.0, hd_h = 0.0, ht_h = 0.0, puu_h = 0.0, pdd_h = 0.0;
    double k00_fac_raw = 1.0, k00_fac = 1.0, inv_eps_avg = 1.0, eps_eff = 1.0, pi00_tot = 0.0, w00_val = 0.0;
    c64* d_W_tot_s = (do_hw && ng > 0) ? ar.alloc<c64>(3LL * ng) : nullptr;
    c64* d_Y_px_s = (do_hw && ng > 0) ? ar.alloc<c64>(static_cast<i64>(ng) * 3) : nullptr;
    if (is_q0) {
      if (do_hw) {
        for (int sp = 0; sp < nspin; ++sp)
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) H_tot_s[a][b] += H_stat[sp][a][b];
        for (int a = 0; a < 3; ++a)
          for (int b = a + 1; b < 3; ++b) H_tot_s[a][b] = H_tot_s[b][a] = 0.5 * (H_tot_s[a][b] + H_tot_s[b][a]);
        if (nspin == 1) {
          head_k_fac_raw = 1.0 - 0.5 * iso_st.w_pgg_mean[0] * iso_st.w_pgg_mean[0];
        } else {
          hu_h = std::max(0.0, H_stat[0][0][0] + H_stat[0][1][1] + H_stat[0][2][2]);
          hd_h = std::max(0.0, H_stat[1][0][0] + H_stat[1][1][1] + H_stat[1][2][2]);
          ht_h = hu_h + hd_h;
          if (ht_h > 1.0e-25) {
            puu_h = (hu_h * hu_h) / (ht_h * ht_h);
            pdd_h = (hd_h * hd_h) / (ht_h * ht_h);
            head_k_fac_raw = 1.0 - puu_h * iso_st.w_pgg_mean[0] * iso_st.w_pgg_mean[0] -
                             pdd_h * iso_st.w_pgg_mean[1] * iso_st.w_pgg_mean[1];
          }
        }
        head_k_fac = std::max(0.0, head_k_fac_raw);
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) A_px_s[a][b] = head_k_fac * H_tot_s[a][b];
        if (ng > 0) {
          if (nspin == 1) dev.copy(d_W_tot_s, d_W_stat, static_cast<std::size_t>(3 * ng) * sizeof(c64));
          else parallel_for(dev, 3LL * ng, [=] __device__(i64 i) { d_W_tot_s[i] = d_W_stat[i] + d_W_stat[3LL * ng + i]; });
          ArenaScope hsc(ar);
          c64* d_WK = ar.alloc<c64>(3LL * ng);
          c64* d_M_ev = ar.alloc<c64>(ngg);
          double* d_mev = ar.alloc<double>(ng);
          dev.copy(d_M_ev, d_Mscr, static_cast<std::size_t>(ngg) * sizeof(c64));
          heev_batched(dev, d_M_ev, ng, d_mev, 1, false);
          gemm_batched(dev, 'N', 'N', 3, ng, ng, c64{std::sqrt(head_k_fac), 0.0},
                       d_W_tot_s, 3, 0, d_K_ch_sq, ng, 0, c64{0.0, 0.0}, d_WK, 3, 0, 1);
          c64* d_uwh = ar.alloc<c64>(static_cast<i64>(ng) * 3);
          gemm_batched(dev, 'C', 'C', ng, 3, ng, c64{1.0, 0.0}, d_M_ev, ng, 0, d_WK, 3, 0, c64{0.0, 0.0}, d_uwh, ng, 0, 1);
          parallel_for(dev, 3LL * ng, [=] __device__(i64 idx) {
            d_uwh[idx] = d_uwh[idx] * (1.0 / fmax(d_mev[idx % n64], 1.0e-12));
          });
          gemm_batched(dev, 'N', 'N', ng, 3, ng, c64{1.0, 0.0}, d_M_ev, ng, 0, d_uwh, ng, 0, c64{0.0, 0.0}, d_Y_px_s, ng, 0, 1);
          c64* d_L = ar.alloc<c64>(9);
          gemm_batched(dev, 'N', 'N', 3, 3, ng, c64{1.0, 0.0}, d_WK, 3, 0, d_Y_px_s, ng, 0, c64{0.0, 0.0}, d_L, 3, 0, 1);
          c64 h_L[9];
          dev.download(h_L, d_L, 9 * sizeof(c64));
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
              L_px_s[a][b] = 0.5 * (h_L[a + 3 * b].re + h_L[b + 3 * a].re);
              A_px_s[a][b] -= L_px_s[a][b];
            }
        }
        for (int a = 0; a < 3; ++a) eps_inf_px[a] = 1.0 + std::max(0.0, A_px_s[a][a]);
      }

      if (do_hw && v_lr_00_eff > 1.0e-12) {
        inv_eps_avg = 0.0;
        for (const auto& dir : kLebedev26G) {
          const double qeq = dir.x * dir.x * eps_inf_px[0] + dir.y * dir.y * eps_inf_px[1] + dir.z * dir.z * eps_inf_px[2];
          inv_eps_avg += dir.w / std::max(1.0, qeq);
        }
        eps_eff = 1.0 / std::max(inv_eps_avg, 1.0e-6);
        pi00_tot = std::max(0.0, eps_eff - 1.0) / v_lr_00_eff;
      }
      if (nspin == 1) {
        k00_fac_raw = 1.0 - 0.5 * iso_st.w_pgg_mean[0] * iso_st.w_pgg_mean[0];
      } else {
        k00_fac_raw = 1.0 - wu_f_stat * iso_st.w_pgg_mean[0] * iso_st.w_pgg_mean[0] -
                      wd_f_stat * iso_st.w_pgg_mean[1] * iso_st.w_pgg_mean[1];
      }
      k00_fac = std::max(0.0, k00_fac_raw);
      const double v00_pos = std::max(v_lr_00_eff, 1.0e-12);
      const double k00_val = k00_fac * std::max(v_lr_00_eff, 0.0);
      w00_val = v00_pos / (1.0 + k00_val * pi00_tot);
    }

    // Build W_isdf_q[qi] (needed both for forward output AND for 1/vol strain in backward!)
    c64* d_W_isdf_q = ar.alloc_zero<c64>(mm);
    if (ng > 0) {
      ArenaScope wsc(ar);
      c64* d_wz = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
      gemm_batched(dev, 'N', 'N', ng, nmu, ng, c64{1.0, 0.0}, d_Wbody, ng, 0, d_Zq, ng, 0, c64{0.0, 0.0}, d_wz, ng, 0, 1);
      gemm_batched(dev, 'C', 'N', nmu, nmu, ng, c64{1.0 / vol, 0.0}, d_Zq, ng, 0, d_wz, ng, 0, c64{0.0, 0.0}, d_W_isdf_q, nmu, 0, 1);
    }
    if (is_q0) {
      double* d_z0 = ar.alloc<double>(nmu);
      dev.upload(d_z0, isdf.z0.data(), isdf.z0.size() * sizeof(double));
      const double fac0 = w00_val / vol;
      const i64 nmu64 = nmu;
      parallel_for(dev, mm, [=] __device__(i64 idx) {
        d_W_isdf_q[idx].re += fac0 * d_z0[idx % nmu64] * d_z0[idx / nmu64];
      });
    }
    sym_herm(dev, d_W_isdf_q, nmu, 1);

    if (W_sex_q_out) {
      c64* dst = W_sex_q_out->data() + static_cast<std::size_t>(qi) * mm;
      dev.download(dst, d_W_isdf_q, static_cast<std::size_t>(mm) * sizeof(c64));
      if (qinv != qi) {
        c64* dst_inv = W_sex_q_out->data() + static_cast<std::size_t>(qinv) * mm;
        for (i64 p = 0; p < mm; ++p) dst_inv[p] = conj(dst[p]);
      }
    }
    if (!do_bwd) continue;

    // ---------------------- REVERSE PASS AT qi ----------------------
    c64* d_bWq = ar.alloc<c64>(mm);
    dev.upload(d_bWq, h_bWq.data(), h_bWq.size() * sizeof(c64));

    // 1/vol explicit strain of W_isdf_q
    if (want_stress && dE_deps) {
      const auto tr_w = reduce_sum<1>(dev, mm, [=] __device__(i64 i, double* acc) {
        acc[0] += d_bWq[i].re * d_W_isdf_q[i].re + d_bWq[i].im * d_W_isdf_q[i].im;
      });
      for (int c = 0; c < 3; ++c) dE_deps[c] -= tr_w[0];
    }

    // Pull d_bWq -> d_bar_Wbody, d_bar_Zq, and (if is_q0) bar_w00 & bar_z0
    c64* d_bar_Wbody = (ng > 0) ? ar.alloc_zero<c64>(ngg) : nullptr;
    c64* d_bar_Pi_tot = (ng > 0) ? ar.alloc_zero<c64>(ngg) : nullptr;
    c64* d_bar_Pi_sp = (ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * ngg) : nullptr;
    c64* d_bar_W_sp = (do_hw && ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * 3 * ng) : nullptr;
    c64* d_bar_Kch_sq = (ng > 0) ? ar.alloc_zero<c64>(ngg) : nullptr;
    double* d_bar_V_diag = (ng > 0) ? ar.alloc_zero<double>(ng) : nullptr;
    double bar_H_stat[2][3][3] = {};
    double bar_wuf = 0.0, bar_wdf = 0.0;

    if (ng > 0) {
      ArenaScope bsc(ar);
      c64* d_tmp_gm = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
      gemm_batched(dev, 'N', 'N', ng, nmu, nmu, c64{1.0 / vol, 0.0}, d_Zq, ng, 0, d_bWq, nmu, 0, c64{0.0, 0.0}, d_tmp_gm, ng, 0, 1);
      gemm_batched(dev, 'N', 'C', ng, ng, nmu, c64{1.0, 0.0}, d_tmp_gm, ng, 0, d_Zq, ng, 0, c64{0.0, 0.0}, d_bar_Wbody, ng, 0, 1);
      sym_herm(dev, d_bar_Wbody, ng, 1);
      // bar_Zq += (1/vol) * W_body * Z_q * bar_W_q = W_body * d_tmp_gm
      gemm_batched(dev, 'N', 'N', ng, nmu, ng, c64{1.0, 0.0}, d_Wbody, ng, 0, d_tmp_gm, ng, 0, c64{1.0, 0.0}, d_bar_Zq, ng, 0, 1);

      // Pull d_bar_Wbody through W_body = V^{1/2} Mscr^{-1} V^{1/2}
      c64* d_ww = ar.alloc<c64>(ngg);
      gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_bar_Wbody, ng, 0, d_Wbody, ng, 0, c64{0.0, 0.0}, d_ww, ng, 0, 1);
      parallel_for(dev, n64, [=] __device__(i64 g) {
        if (d_vlr[g] > 1.0e-20) d_bar_V_diag[g] += d_ww[g + g * n64].re / d_vlr[g];
      });
      c64* d_tmp_gg = ar.alloc<c64>(ngg);
      c64* d_bar_M = ar.alloc<c64>(ngg);
      gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{-1.0, 0.0}, d_X_invV, ng, 0, d_bar_Wbody, ng, 0, c64{0.0, 0.0}, d_tmp_gg, ng, 0, 1);
      gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_tmp_gg, ng, 0, d_X_invV, ng, 0, c64{0.0, 0.0}, d_bar_M, ng, 0, 1);
      sym_herm(dev, d_bar_M, ng, 1);

      // Pull d_bar_M through Mscr = I + K_ch_sq * Pi_tot * K_ch_sq
      gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_K_ch_sq, ng, 0, d_bar_M, ng, 0, c64{0.0, 0.0}, d_tmp_gg, ng, 0, 1);
      gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp_gg, ng, 0, d_K_ch_sq, ng, 0, c64{1.0, 0.0}, d_bar_Pi_tot, ng, 0, 1);

      gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_bar_M, ng, 0, d_K_ch_sq, ng, 0, c64{0.0, 0.0}, d_tmp_gg, ng, 0, 1);
      gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp_gg, ng, 0, d_Pi_tot, ng, 0, c64{0.0, 0.0}, d_ww, ng, 0, 1);
      parallel_for(dev, ngg, [=] __device__(i64 idx) {
        const i64 r = idx % n64, c = idx / n64;
        d_bar_Kch_sq[idx] += d_ww[idx] + conj(d_ww[c + r * n64]);
      });
    }

    // Pull q == 0 w00 -> eps_inf_px -> H_stat, W_stat, Pi_tot, K_ch_sq, w_pgg_mean, wu_f_stat/wd_f_stat, v_lr_00_eff, z0!
    if (is_q0) {
      double bar_w00 = 0.0;
      std::vector<double> bar_z0(nmu, 0.0);
      for (int nu = 0; nu < nmu; ++nu) {
        for (int mu = 0; mu < nmu; ++mu) {
          const double b_re = h_bWq[mu + static_cast<i64>(nu) * nmu].re;
          bar_w00 += b_re * isdf.z0[mu] * isdf.z0[nu] / vol;
          bar_z0[mu] += (2.0 * w00_val / vol) * b_re * isdf.z0[nu];
        }
      }
      double* d_bz0 = ar.alloc<double>(nmu);
      dev.upload(d_bz0, bar_z0.data(), bar_z0.size() * sizeof(double));
      const double inv_nf = 1.0 / static_cast<double>(nfft);
      double* d_bzr = st.d_bar_zeta_r;
      parallel_for(dev, nfft * nmu, [=] __device__(i64 t) {
        d_bzr[t] += d_bz0[t / nfft] * inv_nf;
      });

      const double v00_pos = std::max(v_lr_00_eff, 1.0e-12);
      const double k00_val = k00_fac * std::max(v_lr_00_eff, 0.0);
      const double denom = 1.0 + k00_val * pi00_tot;
      // Note: w00 = v00_pos / (1 + k00_fac * max(0, eps_eff - 1)) when do_hw && v_lr_00_eff > 1e-12!
      if (want_stress && dE_deps && v_lr_00_eff > 1.0e-12) {
        const double bar_v00 = bar_w00 / denom;
        for (int c = 0; c < 6; ++c) {
          dE_deps[c] += bar_v00 * (((c < 3) ? v_lr_00_eff : 0.0) + vol * static_cast<double>(nk) * zm_x.dchi_lr[c]);
        }
      }
      if (do_hw && v_lr_00_eff > 1.0e-12 && eps_eff > 1.0) {
        const double bar_k00_fac = -bar_w00 * v00_pos * (eps_eff - 1.0) / (denom * denom);
        const double bar_eps_eff = -bar_w00 * v00_pos * k00_fac / (denom * denom);
        if (k00_fac_raw > 0.0) {
          if (nspin == 1) {
            bar_w_pgg_mean[0] -= bar_k00_fac * iso_st.w_pgg_mean[0];
          } else {
            bar_w_pgg_mean[0] -= bar_k00_fac * 2.0 * wu_f_stat * iso_st.w_pgg_mean[0];
            bar_w_pgg_mean[1] -= bar_k00_fac * 2.0 * wd_f_stat * iso_st.w_pgg_mean[1];
            bar_wuf -= bar_k00_fac * iso_st.w_pgg_mean[0] * iso_st.w_pgg_mean[0];
            bar_wdf -= bar_k00_fac * iso_st.w_pgg_mean[1] * iso_st.w_pgg_mean[1];
          }
        }
        double bar_A_px[3][3] = {};
        if (inv_eps_avg > 1.0e-6) {
          const double bar_inv_avg = -bar_eps_eff * (eps_eff * eps_eff);
          double bar_eps_px[3] = {};
          for (const auto& dir : kLebedev26G) {
            const double qeq = dir.x * dir.x * eps_inf_px[0] + dir.y * dir.y * eps_inf_px[1] + dir.z * dir.z * eps_inf_px[2];
            if (qeq > 1.0) {
              const double d_qeq = -bar_inv_avg * dir.w / (qeq * qeq);
              bar_eps_px[0] += d_qeq * dir.x * dir.x;
              bar_eps_px[1] += d_qeq * dir.y * dir.y;
              bar_eps_px[2] += d_qeq * dir.z * dir.z;
            }
          }
          for (int a = 0; a < 3; ++a) {
            if (A_px_s[a][a] > 0.0) bar_A_px[a][a] = bar_eps_px[a];
          }
        }
        // Pull bar_A_px through A_px_s = head_k_fac * H_tot_s - L_px_s
        double bar_hf = 0.0;
        for (int a = 0; a < 3; ++a) {
          bar_hf += bar_A_px[a][a] * H_tot_s[a][a];
          if (head_k_fac > 0.0) bar_hf -= bar_A_px[a][a] * (L_px_s[a][a] / head_k_fac);
          for (int sp = 0; sp < nspin; ++sp) bar_H_stat[sp][a][a] += head_k_fac * bar_A_px[a][a];
        }
        if (head_k_fac_raw > 0.0) {
          if (nspin == 1) {
            bar_w_pgg_mean[0] -= bar_hf * iso_st.w_pgg_mean[0];
          } else if (ht_h > 1.0e-25) {
            const double w0 = iso_st.w_pgg_mean[0], w1 = iso_st.w_pgg_mean[1];
            bar_w_pgg_mean[0] -= bar_hf * 2.0 * puu_h * w0;
            bar_w_pgg_mean[1] -= bar_hf * 2.0 * pdd_h * w1;
            const double bar_puu = -bar_hf * w0 * w0;
            const double bar_pdd = -bar_hf * w1 * w1;
            const double inv_h3 = 1.0 / (ht_h * ht_h * ht_h);
            const double bar_hu = (2.0 * hu_h * hd_h * bar_puu - 2.0 * hd_h * hd_h * bar_pdd) * inv_h3;
            const double bar_hd = (-2.0 * hu_h * hu_h * bar_puu + 2.0 * hu_h * hd_h * bar_pdd) * inv_h3;
            if (H_stat[0][0][0] + H_stat[0][1][1] + H_stat[0][2][2] > 0.0) {
              for (int a = 0; a < 3; ++a) bar_H_stat[0][a][a] += bar_hu;
            }
            if (H_stat[1][0][0] + H_stat[1][1][1] + H_stat[1][2][2] > 0.0) {
              for (int a = 0; a < 3; ++a) bar_H_stat[1][a][a] += bar_hd;
            }
          }
        }
        if (ng > 0 && d_W_tot_s && d_Y_px_s) {
          ArenaScope hsc(ar);
          c64 h_bL[9] = {};
          for (int a = 0; a < 3; ++a) h_bL[a + 3 * a] = c64{-bar_A_px[a][a], 0.0};
          c64* d_bL = ar.alloc<c64>(9);
          dev.upload(d_bL, h_bL, 9 * sizeof(c64));
          c64* d_bWK = ar.alloc<c64>(3LL * ng);
          c64* d_bW_tot = ar.alloc_zero<c64>(3LL * ng);
          const double shf = std::sqrt(head_k_fac);
          gemm_batched(dev, 'N', 'C', 3, ng, 3, c64{1.0, 0.0}, d_bL, 3, 0, d_Y_px_s, ng, 0, c64{0.0, 0.0}, d_bWK, 3, 0, 1);
          gemm_batched(dev, 'N', 'N', 3, ng, ng, c64{shf, 0.0}, d_bWK, 3, 0, d_K_ch_sq, ng, 0, c64{1.0, 0.0}, d_bW_tot, 3, 0, 1);
          for (int sp = 0; sp < nspin; ++sp) {
            c64* dst = d_bar_W_sp + static_cast<i64>(sp) * 3 * ng;
            parallel_for(dev, 3LL * ng, [=] __device__(i64 i) { dst[i] += d_bW_tot[i]; });
          }
          c64* d_YbL = ar.alloc<c64>(3LL * ng);
          c64* d_bM = ar.alloc<c64>(ngg);
          gemm_batched(dev, 'N', 'N', ng, 3, 3, c64{-1.0, 0.0}, d_Y_px_s, ng, 0, d_bL, 3, 0, c64{0.0, 0.0}, d_YbL, ng, 0, 1);
          gemm_batched(dev, 'N', 'C', ng, ng, 3, c64{1.0, 0.0}, d_YbL, ng, 0, d_Y_px_s, ng, 0, c64{0.0, 0.0}, d_bM, ng, 0, 1);
          sym_herm(dev, d_bM, ng, 1);
          c64* d_tmp = ar.alloc<c64>(ngg);
          gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_K_ch_sq, ng, 0, d_bM, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
          gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_K_ch_sq, ng, 0, c64{1.0, 0.0}, d_bar_Pi_tot, ng, 0, 1);
          c64* d_bS = ar.alloc<c64>(ngg);
          gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_bM, ng, 0, d_K_ch_sq, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
          gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Pi_tot, ng, 0, c64{0.0, 0.0}, d_bS, ng, 0, 1);
          gemm_batched(dev, 'C', 'N', ng, ng, 3, c64{shf, 0.0}, d_W_tot_s, 3, 0, d_bWK, 3, 0, c64{1.0, 0.0}, d_bS, ng, 0, 1);
          parallel_for(dev, ngg, [=] __device__(i64 idx) {
            const i64 r = idx % n64, c = idx / n64;
            d_bar_Kch_sq[idx] += d_bS[idx] + conj(d_bS[c + r * n64]);
          });
        }
      }
    }

    // Pull d_bar_Kch_sq -> d_bar_Kraw -> d_bar_V_diag, d_bar_fueg, d_bar_wpgg, (nspin=2) bar_wuf/bar_wdf -> bar_Pi_sp & bar_H_stat
    if (ng > 0) {
      ArenaScope ksc(ar);
      c64* d_bar_Kraw = ar.alloc_zero<c64>(ngg);
      pullback_psd_sqrt_herm_g(dev, ng, d_Kch_eigU, d_Kch_ev, 1.0e-13, d_bar_Kch_sq, d_bar_Kraw);
      sym_herm(dev, d_bar_Kraw, ng, 1);

      parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_bar_Kraw[g + g * n64].re; });
      pullback_field_toeplitz_g(dev, wf.fft(), d_bar_Kraw, sp_g.miller, ng, d_bar_fueg);

      auto pullback_fpgg_s = [&](const c64* d_bFpgg, const c64* d_Wi, double* d_bwp_s) {
        ArenaScope fsc(ar);
        c64* d_tmp = ar.alloc<c64>(ngg);
        c64* d_bw = ar.alloc<c64>(ngg);
        gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_bFpgg, ng, 0, d_Wi, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
        gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{-1.0, 0.0}, d_Wi, ng, 0, d_tmp, ng, 0, c64{0.0, 0.0}, d_bw, ng, 0, 1);
        parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_bw[g + g * n64].re; });
        parallel_for(dev, ngg, [=] __device__(i64 idx) { d_tmp[idx] = d_tmp[idx] * (-d_vlr[idx / n64]); });
        parallel_for(dev, ngg, [=] __device__(i64 idx) {
          const i64 r = idx % n64, c = idx / n64;
          d_bw[idx] = d_tmp[idx] + conj(d_tmp[c + r * n64]);
        });
        pullback_field_toeplitz_g(dev, wf.fft(), d_bw, sp_g.miller, ng, d_bwp_s);
      };

      if (nspin == 1) {
        c64* d_bFp0 = ar.alloc<c64>(ngg);
        parallel_for(dev, ngg, [=] __device__(i64 i) { d_bFp0[i] = d_bar_Kraw[i] * 0.5; });
        pullback_fpgg_s(d_bFp0, d_W_iso[0], d_bar_wpgg);
      } else {
        c64* d_bFp0 = ar.alloc<c64>(ngg);
        c64* d_bFp1 = ar.alloc<c64>(ngg);
        const double wuf = wu_f_stat, wdf = wd_f_stat;
        parallel_for(dev, ngg, [=] __device__(i64 i) {
          d_bFp0[i] = d_bar_Kraw[i] * wuf;
          d_bFp1[i] = d_bar_Kraw[i] * wdf;
        });
        pullback_fpgg_s(d_bFp0, d_W_iso[0], d_bar_wpgg);
        pullback_fpgg_s(d_bFp1, d_W_iso[1], d_bar_wpgg + nfft);
        const c64* fp0 = d_Fpgg[0];
        const c64* fp1 = d_Fpgg[1];
        const auto bw = reduce_sum<2>(dev, ngg, [=] __device__(i64 i, double* acc) {
          acc[0] += d_bar_Kraw[i].re * fp0[i].re + d_bar_Kraw[i].im * fp0[i].im;
          acc[1] += d_bar_Kraw[i].re * fp1[i].re + d_bar_Kraw[i].im * fp1[i].im;
        });
        bar_wuf += bw[0];
        bar_wdf += bw[1];
      }

      // Copy d_bar_Pi_tot into each spin channel of d_bar_Pi_sp, plus UKS trace weights
      for (int sp = 0; sp < nspin; ++sp) {
        c64* dst = d_bar_Pi_sp + static_cast<i64>(sp) * ngg;
        parallel_for(dev, ngg, [=] __device__(i64 i) { dst[i] += d_bar_Pi_tot[i]; });
      }
      if (nspin == 2 && trt_s > 1.0e-25) {
        const double inv_t3 = 1.0 / (trt_s * trt_s * trt_s);
        const double bar_tru = (2.0 * tru_s * trd_s * bar_wuf - 2.0 * trd_s * trd_s * bar_wdf) * inv_t3;
        const double bar_trd = (-2.0 * tru_s * tru_s * bar_wuf + 2.0 * tru_s * trd_s * bar_wdf) * inv_t3;
        if (tr0_raw > 0.0) {
          parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_Pi_sp[g + g * n64].re += bar_tru; });
        }
        if (tr1_raw > 0.0) {
          parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_Pi_sp[ngg + g + g * n64].re += bar_trd; });
        }
        if (do_hw) {
          for (int a = 0; a < 3; ++a) {
            bar_H_stat[0][a][a] += bar_tru;
            bar_H_stat[1][a][a] += bar_trd;
          }
        }
      }
      sym_herm(dev, d_bar_Pi_sp, ng, nspin);

      // Explicit strain of v_LR(omega_x)
      if (want_stress && dE_deps) {
        std::vector<double> h_bV(ng);
        dev.download(h_bV.data(), d_bar_V_diag, h_bV.size() * sizeof(double));
        for (int g = 0; g < ng; ++g) {
          const double p2 = sp_g.p2[g];
          const double fac = h_bV[g] * sp_g.v_lr[g] * 2.0 * (1.0 / p2 + inv_4w2);
          const double px = sp_g.p_cart[3 * g], py = sp_g.p_cart[3 * g + 1], pz = sp_g.p_cart[3 * g + 2];
          const double pp[6] = {px * px, py * py, pz * pz, py * pz, px * pz, px * py};
          for (int c = 0; c < 6; ++c) dE_deps[c] += fac * pp[c];
        }
      }
    }

    // Pull d_bar_Pi_sp & d_bar_W_sp back through Z_q (if fast_pi_sex) and then through transitions!
    c64* d_bar_Pi_mu = fast_pi_sex ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * mm) : nullptr;
    c64* d_bar_W_mu = (do_hw && fast_pi_sex) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * 3 * nmu) : nullptr;
    if (fast_pi_sex && ng > 0 && d_Zq) {
      ArenaScope psc(ar);
      c64* d_tmp = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
      for (int sp = 0; sp < nspin; ++sp) {
        const c64* bPi = d_bar_Pi_sp + static_cast<i64>(sp) * ngg;
        const c64* Pi_m = d_Pi_stat_mu + static_cast<i64>(sp) * mm;
        c64* bPi_m = d_bar_Pi_mu + static_cast<i64>(sp) * mm;
        gemm_batched(dev, 'N', 'N', ng, nmu, ng, c64{1.0, 0.0}, bPi, ng, 0, d_Zq, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
        gemm_batched(dev, 'C', 'N', nmu, nmu, ng, c64{1.0, 0.0}, d_Zq, ng, 0, d_tmp, ng, 0, c64{1.0, 0.0}, bPi_m, nmu, 0, 1);
        gemm_batched(dev, 'N', 'N', ng, nmu, nmu, c64{1.0, 0.0}, d_tmp, ng, 0, Pi_m, nmu, 0, c64{1.0, 0.0}, d_bar_Zq, ng, 0, 1);
        if (do_hw && d_bar_W_sp && d_bar_W_mu && d_W_stat_mu) {
          const c64* bW = d_bar_W_sp + static_cast<i64>(sp) * 3 * ng;
          const c64* Wm = d_W_stat_mu + static_cast<i64>(sp) * 3 * nmu;
          c64* bWm = d_bar_W_mu + static_cast<i64>(sp) * 3 * nmu;
          gemm_batched(dev, 'N', 'N', 3, nmu, ng, c64{1.0, 0.0}, bW, 3, 0, d_Zq, ng, 0, c64{1.0, 0.0}, bWm, 3, 0, 1);
          gemm_batched(dev, 'C', 'N', ng, nmu, 3, c64{1.0, 0.0}, bW, 3, 0, Wm, 3, 0, c64{1.0, 0.0}, d_bar_Zq, ng, 0, 1);
        }
      }
      sym_herm(dev, d_bar_Pi_mu, nmu, nspin);
    }

    // Pull d_bar_Zq -> st.d_bar_zeta_r
    if (ng > 0 && d_bar_Zq) {
      add_bar_zq_to_zeta_r(dev, wf, isdf, q_cart, sp_g.miller, ng, d_bar_Zq, st.d_bar_zeta_r);
    }

    // Explicit 1/vol strain of Pi_stat and W_stat
    if (want_stress && dE_deps) {
      if (fast_pi_sex && d_bar_Pi_mu && d_Pi_stat_mu) {
        const auto tp = reduce_sum<1>(dev, static_cast<i64>(nspin) * mm, [=] __device__(i64 i, double* acc) {
          acc[0] += d_bar_Pi_mu[i].re * d_Pi_stat_mu[i].re + d_bar_Pi_mu[i].im * d_Pi_stat_mu[i].im;
        });
        for (int c = 0; c < 3; ++c) dE_deps[c] -= tp[0];
        if (do_hw && d_bar_W_mu && d_W_stat_mu) {
          const auto tw = reduce_sum<1>(dev, static_cast<i64>(nspin) * 3 * nmu, [=] __device__(i64 i, double* acc) {
            acc[0] += d_bar_W_mu[i].re * d_W_stat_mu[i].re + d_bar_W_mu[i].im * d_W_stat_mu[i].im;
          });
          for (int c = 0; c < 3; ++c) dE_deps[c] -= tw[0];
        }
      } else if (!fast_pi_sex && ng > 0 && d_bar_Pi_sp && d_Pi_stat) {
        const auto tp = reduce_sum<1>(dev, static_cast<i64>(nspin) * ngg, [=] __device__(i64 i, double* acc) {
          acc[0] += d_bar_Pi_sp[i].re * d_Pi_stat[i].re + d_bar_Pi_sp[i].im * d_Pi_stat[i].im;
        });
        for (int c = 0; c < 3; ++c) dE_deps[c] -= tp[0];
        if (do_hw && d_bar_W_sp && d_W_stat) {
          const auto tw = reduce_sum<1>(dev, static_cast<i64>(nspin) * 3 * ng, [=] __device__(i64 i, double* acc) {
            acc[0] += d_bar_W_sp[i].re * d_W_stat[i].re + d_bar_W_sp[i].im * d_W_stat[i].im;
          });
          for (int c = 0; c < 3; ++c) dE_deps[c] -= tw[0];
        }
      }
    }

    // Pull static (bar_Pi, bar_W, bar_H_stat) back to transitions -> (d_bar_phi0_mu / d_g_real_0, h_d_eps_0, h_bar_v_0)!
    const int dim = fast_pi_sex ? nmu : ng;
    const i64 d64 = dim;
    for (int sp = 0; sp < nspin; ++sp) {
      const c64* d_bPi_s = fast_pi_sex ? (d_bar_Pi_mu + static_cast<i64>(sp) * mm)
                                       : (ng > 0 ? d_bar_Pi_sp + static_cast<i64>(sp) * ngg : nullptr);
      const c64* d_bW_s = (do_hw && dim > 0)
          ? (fast_pi_sex ? (d_bar_W_mu + static_cast<i64>(sp) * 3 * nmu) : (d_bar_W_sp + static_cast<i64>(sp) * 3 * ng))
          : nullptr;
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        const int ksp = sp * nk + kts[ks].kp;
        const auto& kt = kts[ks];
        const int nt = static_cast<int>(kt.ns.size());
        if (nt == 0) continue;
        ArenaScope ksc(ar);

        c64* d_M = (dim > 0) ? ar.alloc<c64>(d64 * nt) : nullptr;
        c64* d_bar_M = (dim > 0) ? ar.alloc_zero<c64>(d64 * nt) : nullptr;
        c64* d_tmp_M = (dim > 0) ? ar.alloc<c64>(d64 * nt) : nullptr;
        if (dim > 0) dev.upload(d_M, h_M_cache[ks].data(), h_M_cache[ks].size() * sizeof(c64));

        std::vector<double> h_s_pi(dim > 0 ? nt : 0, 0.0);
        std::vector<c64> h_bW_M((do_hw && dim > 0) ? static_cast<std::size_t>(3) * nt : 0, c64{0.0, 0.0});
        std::vector<c64> h_bar_h(do_hw ? static_cast<std::size_t>(3) * nt : 0, c64{0.0, 0.0});
        double* d_ws = (dim > 0) ? ar.alloc<double>(nt) : nullptr;
        if (dim > 0) {
          dev.upload(d_ws, kt.ws.data(), kt.ws.size() * sizeof(double));
          gemm_batched(dev, 'N', 'N', dim, nt, dim, c64{1.0, 0.0}, d_bPi_s, dim, 0, d_M, dim, 0, c64{0.0, 0.0}, d_tmp_M, dim, 0, 1);
          double* d_sp_acc = ar.alloc<double>(nt);
          reduce_rows_tiled_k<1>(dev, nt, dim, [=] __device__(i64 t, i64 g, double* acc) {
            const c64 a = d_M[t * d64 + g], b = d_tmp_M[t * d64 + g];
            acc[0] += a.re * b.re + a.im * b.im;
          }, d_sp_acc);
          dev.download(h_s_pi.data(), d_sp_acc, h_s_pi.size() * sizeof(double));
          parallel_for(dev, d64 * nt, [=] __device__(i64 idx) {
            d_bar_M[idx] += d_tmp_M[idx] * (d_ws[idx / d64] * inv_vol_nk);
          });
        }
        if (do_hw && dim > 0 && d_bW_s) {
          c64* d_hd = ar.alloc<c64>(3LL * nt);
          c64* d_hsc = ar.alloc<c64>(3LL * nt);
          c64* d_bWM = ar.alloc<c64>(3LL * nt);
          dev.upload(d_hd, kt.h_head.data(), kt.h_head.size() * sizeof(c64));
          gemm_batched(dev, 'N', 'N', 3, nt, dim, c64{1.0, 0.0}, d_bW_s, 3, 0, d_M, dim, 0, c64{0.0, 0.0}, d_bWM, 3, 0, 1);
          dev.download(h_bW_M.data(), d_bWM, h_bW_M.size() * sizeof(c64));
          parallel_for(dev, 3LL * nt, [=] __device__(i64 idx) {
            d_hsc[idx] = d_hd[idx] * (d_ws[idx / 3] * sqrt_inv_vol_nk);
          });
          gemm_batched(dev, 'C', 'N', dim, nt, 3, c64{1.0, 0.0}, d_bW_s, 3, 0, d_hsc, 3, 0, c64{1.0, 0.0}, d_bar_M, dim, 0, 1);
        }

        // Static transition weight ws = g_s * df / de => d(ws)/d(de) = -ws / de
        for (int t = 0; t < nt; ++t) {
          double s_tot = (dim > 0) ? (h_s_pi[t] * inv_vol_nk) : 0.0;
          if (do_hw) {
            const auto& bHs = bar_H_stat[sp];
            for (int a = 0; a < 3; ++a) {
              const c64 ha = kt.h_head[3 * t + a];
              c64 bH_ha{0.0, 0.0};
              for (int b = 0; b < 3; ++b) bH_ha += kt.h_head[3 * t + b] * bHs[a][b];
              s_tot += ha.re * bH_ha.re + ha.im * bH_ha.im;
              h_bar_h[3 * t + a] += bH_ha * kt.ws[t];
              if (dim > 0) {
                const c64 bwm = h_bW_M[3 * t + a];
                s_tot += 2.0 * sqrt_inv_vol_nk * (ha.re * bwm.re + ha.im * bwm.im);
                h_bar_h[3 * t + a] += bwm * (kt.ws[t] * sqrt_inv_vol_nk);
              }
            }
          }
          const double dws_dde = -kt.ws[t] / kt.de[t];
          const double s_de = dws_dde * s_tot;
          (*h_d_eps_0)[static_cast<std::size_t>(ksp) * nb + kt.ms[t]] += s_de;
          (*h_d_eps_0)[static_cast<std::size_t>(ks) * nb + kt.ns[t]] -= s_de;
        }

        if (do_hw) {
          double sum_hh = 0.0;
          for (int t = 0; t < nt; ++t) {
            if (std::abs(kt.de[t]) < kDegTolGrad) continue;
            const double fac = head_scale / kt.de[t];
            double hh_t = 0.0;
            for (int a = 0; a < 3; ++a) {
              const c64 bh = h_bar_h[3 * t + a], h0 = kt.h_head[3 * t + a];
              hh_t += bh.re * h0.re + bh.im * h0.im;
              const c64 c = bh * fac;
              c64* bv = h_bar_v_0.data() + (static_cast<std::size_t>(a) * nks + ks) * sf;
              bv[static_cast<std::size_t>(kt.ms[t]) * nb + kt.ns[t]] += c;
              bv[static_cast<std::size_t>(kt.ns[t]) * nb + kt.ms[t]] += conj(c);
            }
            sum_hh += hh_t;
            const double de_c = -2.0 * hh_t / kt.de[t];
            (*h_d_eps_0)[static_cast<std::size_t>(ksp) * nb + kt.ms[t]] += de_c;
            (*h_d_eps_0)[static_cast<std::size_t>(ks) * nb + kt.ns[t]] -= de_c;
          }
          if (want_stress && dE_deps) {
            for (int c = 0; c < 3; ++c) dE_deps[c] -= sum_hh;
          }
        }

        if (dim > 0) {
          if (fast_pi_sex) {
            pullback_m_mu_to_phi_g(dev, nmu, nb, nt, kt.ns, kt.ms,
                                   d_phi0_mu + static_cast<i64>(ks) * nmu * nb,
                                   d_phi0_mu + static_cast<i64>(ksp) * nmu * nb,
                                   d_bar_M,
                                   d_bar_phi0_mu + static_cast<i64>(ks) * nmu * nb,
                                   d_bar_phi0_mu + static_cast<i64>(ksp) * nmu * nb);
          } else {
            i32* d_sidx = ar.alloc<i32>(ng);
            dev.upload(d_sidx, kt.sidx.data(), kt.sidx.size() * sizeof(i32));
            const int bmax = std::max(1, wf.batch());
            c64* box = wf.buffer();
            const double inv_nf = 1.0 / static_cast<double>(nfft);
            const c64* uL = d_u0_all + static_cast<i64>(ks) * nb * nfft;
            const c64* uR = d_u0_all + static_cast<i64>(ksp) * nb * nfft;
            c64* gL = d_g_real_0 + static_cast<i64>(ks) * nb * nfft;
            c64* gR = d_g_real_0 + static_cast<i64>(ksp) * nb * nfft;
            for (int t0 = 0; t0 < nt; t0 += bmax) {
              const int cnt = std::min(bmax, nt - t0);
              dev.zero(box, static_cast<std::size_t>(cnt) * nfft * sizeof(c64));
              const c64* src_m = d_bar_M + static_cast<i64>(t0) * ng;
              parallel_for(dev, d64 * cnt, [=] __device__(i64 idx) {
                box[(idx / d64) * nfft + d_sidx[idx % d64]] = src_m[idx] * inv_nf;
              });
              wf.fft().inverse(box, cnt);
              for (int j = 0; j < cnt; ++j) {
                const int nn = kt.ns[t0 + j], mm_b = kt.ms[t0 + j];
                const c64* wt = box + static_cast<i64>(j) * nfft;
                const c64* ur_m = uR + static_cast<i64>(mm_b) * nfft;
                const c64* ul_n = uL + static_cast<i64>(nn) * nfft;
                c64* gl_n = gL + static_cast<i64>(nn) * nfft;
                c64* gr_m = gR + static_cast<i64>(mm_b) * nfft;
                parallel_for(dev, nfft, [=] __device__(i64 r) {
                  gl_n[r] += conj_mul(wt[r], ur_m[r]);
                  gr_m[r] += wt[r] * ul_n[r];
                });
              }
            }
          }
        }
      }
    }
  }

  if (!do_bwd) return;

  // Pull d_bar_phi0_mu -> st.d_bar_u0_mu
  if (fast_pi_sex && d_bar_phi0_mu) {
    const i64 nmu64 = nmu, nb64 = nb;
    const c64* d_ph = st.d_phi_phase;
    c64* d_bu0m = st.d_bar_u0_mu;
    parallel_for(dev, static_cast<i64>(nks) * nb64 * nmu64, [=] __device__(i64 t) {
      const i64 mu = t % nmu64;
      const i64 k = (t / (nmu64 * nb64)) % nk;
      d_bu0m[t] += d_bar_phi0_mu[t] * conj(d_ph[k * nmu64 + mu]);
    });
  }

  // Pull Iso-PGG & UEG adjoints at omega_x -> occupied d_g_ket_0 + explicit strain!
  {
    ArenaScope ksc(ar);
    double* d_v_ker = ar.alloc<double>(ns_fft);
    double* d_vt_ker = ar.alloc<double>(ns_fft);
    pullback_iso_ueg_g(s, nspin, iso_st, d_rho0, d_grad0, d_tau0, d_z2,
                       d_bar_wpgg, d_bar_fueg, bar_w_pgg_mean, omega_x, opt.c_s,
                       d_psi_0, nb, d_w_occ, d_v_ker, d_vt_ker, want_stress ? dE_deps : nullptr);
    if (ham_ks.tau_paired()) {
      for (int sp = 0; sp < nspin; ++sp) {
        wf.add_laplacian(d_vt_ker + static_cast<i64>(sp) * nfft, d_v_ker + static_cast<i64>(sp) * nfft, 0.25);
      }
    }
    c64* d_vpsi = ar.alloc<c64>(len);
    ham_ks.apply_potential<double>(d_psi_0, d_vpsi, nb, d_v_ker, d_vt_ker);
    const int npw = full.npw_pad();
    parallel_for(dev, len, [=] __device__(i64 i) {
      const double ww = d_w_occ[i / npw];
      if (ww != 0.0) d_g_ket_0[i] += d_vpsi[i] * ww;
    });
  }

  // Pull velocity adjoint h_bar_v_0 (parent velocity with d_vtau_ks!) -> d_g_ket_0, forces, dE_deps, d_dtau_extra_ks!
  if (opt.include_head_wings) {
    pullback_velocity_g(s, nspin, nb, d_psi_0, d_vtau_ks, h_bar_v_0, want_forces, want_stress,
                        d_g_ket_0, *forces_out, dE_deps, d_dtau_extra_ks);
  }
}

// Compute exact GKS velocity matrices V[3][nks][nb x nb] directly on full complex-sphere wavefunctions d_psi_full.
// Matches periodic_rpa_gspace.cu::compute_velocity_matrices (kinetic + vtau + nonlocal, include_exx_velocity=false)
// for both Gamma-real (expanded) and multi-k cells, and for both parent psi_0 and SEX-1shot psi_1!
std::vector<c64> compute_velocity_full_g(System& s, int nspin, int nb, const c64* d_psi_full,
                                         const double* d_vtau_vel) {
  Device& dev = *s.dev;
  const PwBasis& full = *s.basis;
  WaveFft& wf = *s.wfft;
  NonlocalProjectors& nl = *s.nonlocal;
  const int nk = full.nk(), nks = nspin * nk, npw = full.npw_pad();
  const i64 nfft = wf.nfft(), sw = static_cast<i64>(nb) * npw, sf = static_cast<i64>(nb) * nb;
  const i64 len = static_cast<i64>(nks) * sw;
  const double inv_nf = 1.0 / static_cast<double>(nfft);

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  c64* d_v = ar.alloc_zero<c64>(3LL * nks * sf);

  // Piece 1: Kinetic + meta-GGA vtau anticommutator
  {
    ArenaScope ksc(ar);
    c64* d_work = ar.alloc<c64>(len);
    const double* kpg = full.d_kpg();
    const i32* fidx = full.d_fft_index();
    c64* d_vt_psi = nullptr;
    if (d_vtau_vel) {
      d_vt_psi = ar.alloc<c64>(len);
      const int bmax = std::max(1, wf.batch());
      c64* box = wf.buffer();
      const i64 total_w = static_cast<i64>(nks) * nb;
      for (i64 w0 = 0; w0 < total_w; w0 += bmax) {
        const int cnt = static_cast<int>(std::min<i64>(bmax, total_w - w0));
        wf.to_real<double>(d_psi_full, w0, cnt, nb);
        parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 i) {
          const i64 w = w0 + i / nfft;
          const int sp = static_cast<int>((w / nb) / nk);
          box[i] = box[i] * (0.5 * d_vtau_vel[static_cast<i64>(sp) * nfft + (i % nfft)] * inv_nf);
        });
        wf.to_recip<double>(cnt);
        parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw);
          const i64 j = i / npw, w = w0 + j;
          const int ik = static_cast<int>((w / nb) % nk);
          const i32 idx = fidx[static_cast<i64>(ik) * npw + g];
          d_vt_psi[w * npw + g] = (idx >= 0) ? box[j * nfft + idx] : c64{0.0, 0.0};
        });
      }
    }
    for (int alpha = 0; alpha < 3; ++alpha) {
      parallel_for(dev, len, [=] __device__(i64 i) {
        const int g = static_cast<int>(i % npw);
        const int ik = static_cast<int>(((i / npw) / nb) % nk);
        const i64 kg = static_cast<i64>(ik) * npw + g;
        const double pa = (fidx[kg] >= 0) ? kpg[3 * kg + alpha] : 0.0;
        d_work[i] = d_psi_full[i] * pa;
      });
      if (d_vtau_vel) {
        const int bmax = std::max(1, wf.batch());
        c64* box = wf.buffer();
        const i64 total_w = static_cast<i64>(nks) * nb;
        for (i64 w0 = 0; w0 < total_w; w0 += bmax) {
          const int cnt = static_cast<int>(std::min<i64>(bmax, total_w - w0));
          wf.to_real<double>(d_work, w0, cnt, nb);
          parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 i) {
            const i64 w = w0 + i / nfft;
            const int sp = static_cast<int>((w / nb) / nk);
            box[i] = box[i] * (0.5 * d_vtau_vel[static_cast<i64>(sp) * nfft + (i % nfft)] * inv_nf);
          });
          wf.to_recip<double>(cnt);
          parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
            const int g = static_cast<int>(i % npw);
            const i64 j = i / npw, w = w0 + j;
            const int ik = static_cast<int>((w / nb) % nk);
            const i64 kg = static_cast<i64>(ik) * npw + g;
            const i32 idx = fidx[kg];
            if (idx >= 0) d_work[w * npw + g] += box[j * nfft + idx] + d_vt_psi[w * npw + g] * kpg[3 * kg + alpha];
          });
        }
      }
      gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0}, d_psi_full, npw, sw,
                   d_work, npw, sw, c64{1.0, 0.0}, d_v + static_cast<i64>(alpha) * nks * sf, nb, sf, nks);
    }
  }

  // Piece 2: Nonlocal pseudopotential commutator i[V_nl, r] = dV_nl/dk
  const int nproj = nl.nproj();
  if (nproj > 0) {
    ArenaScope nsc(ar);
    const i64 tstride = nl.table_stride();
    const i64 pstride = static_cast<i64>(nproj) * nb;
    c64* d_dB = ar.alloc<c64>(3LL * nk * tstride);
    nl.gradient_table(*s.atoms, d_dB);
    c64* d_P = ar.alloc<c64>(static_cast<i64>(nks) * pstride);
    c64* d_DP = ar.alloc<c64>(static_cast<i64>(nks) * pstride);
    c64* d_dP = ar.alloc<c64>(static_cast<i64>(nks) * pstride);
    c64* d_DdP = ar.alloc<c64>(static_cast<i64>(nks) * pstride);
    for (int sp = 0; sp < nspin; ++sp) {
      gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0}, nl.d_table(), npw, tstride,
                   d_psi_full + static_cast<i64>(sp) * nk * sw, npw, sw,
                   c64{0.0, 0.0}, d_P + static_cast<i64>(sp) * nk * pstride, nproj, pstride, nk);
    }
    nl.apply_d(d_P, d_DP, static_cast<i64>(nks) * nb, nb);
    for (int alpha = 0; alpha < 3; ++alpha) {
      const c64* d_dBa = d_dB + static_cast<i64>(alpha) * nk * tstride;
      for (int sp = 0; sp < nspin; ++sp) {
        gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0}, d_dBa, npw, tstride,
                     d_psi_full + static_cast<i64>(sp) * nk * sw, npw, sw,
                     c64{0.0, 0.0}, d_dP + static_cast<i64>(sp) * nk * pstride, nproj, pstride, nk);
      }
      nl.apply_d(d_dP, d_DdP, static_cast<i64>(nks) * nb, nb);
      c64* va = d_v + static_cast<i64>(alpha) * nks * sf;
      gemm_batched(dev, 'C', 'N', nb, nb, nproj, c64{1.0, 0.0}, d_dP, nproj, pstride,
                   d_DP, nproj, pstride, c64{1.0, 0.0}, va, nb, sf, nks);
      gemm_batched(dev, 'C', 'N', nb, nb, nproj, c64{1.0, 0.0}, d_P, nproj, pstride,
                   d_DdP, nproj, pstride, c64{1.0, 0.0}, va, nb, sf, nks);
    }
  }
  sym_herm(dev, d_v, nb, 3 * nks);
  std::vector<c64> h_v(static_cast<std::size_t>(3) * nks * sf);
  dev.download(h_v.data(), d_v, h_v.size() * sizeof(c64));
  return h_v;
}

// =============================================================================
// Section 7: Sternheimer Out-of-Subspace PCG & Parent KS DFPT Z-Vector PCG
// =============================================================================

// Solve Q_{s,k} (H_KS,s - eps_{s,k,p}) Q_{s,k} |z^perp_{s,k,p}> = -Q_{s,k} |g_{s,k,p}> for ALL (s, k, p < nb),
// where Q_{s,k} = I - sum_{q=0}^{nb-1} |psi_{s,k,q}><psi_{s,k,q}| (strictly SPD when eps_{nb} > eps_{nb-1}).
int solve_sternheimer_bands_pcg(Device& dev, Hamiltonian& ham_ks, int nb,
                                const c64* d_psi, const double* d_eps, const c64* d_g_ket,
                                c64* d_z_perp, double tol, int max_it, double& out_rmax) {
  const PwBasis& wb = ham_ks.basis();
  const int nspin = ham_ks.nspin();
  const int nk = wb.nk(), nks = nspin * nk, npw = wb.npw_pad();
  const i64 sw = static_cast<i64>(nb) * npw;
  const i64 sf = static_cast<i64>(nb) * nb;
  const i64 nvec = static_cast<i64>(nks) * nb;
  const i64 ntot = nvec * npw;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  c64* r = ar.alloc<c64>(ntot);
  c64* z = ar.alloc<c64>(ntot);
  c64* p = ar.alloc<c64>(ntot);
  c64* ap = ar.alloc<c64>(ntot);
  c64* cbuf = ar.alloc<c64>(static_cast<i64>(nks) * sf);
  double* rz = ar.alloc<double>(nvec);
  double* rzn = ar.alloc<double>(nvec);
  double* pap = ar.alloc<double>(nvec);
  double* rr = ar.alloc<double>(nvec);

  auto project_q = [&](c64* v) {
    gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0},
                 d_psi, npw, sw, v, npw, sw, c64{0.0, 0.0}, cbuf, nb, sf, nks);
    gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{-1.0, 0.0},
                 d_psi, npw, sw, cbuf, nb, sf, c64{1.0, 0.0}, v, npw, sw, nks);
  };

  auto dot_cols = [&](const c64* a, const c64* b, double* out) {
    reduce_rows(dev, nvec, npw, [=] __device__(i64 v, i64 g) {
      const c64 xa = a[v * npw + g], xb = b[v * npw + g];
      return xa.re * xb.re + xa.im * xb.im;
    }, out);
  };

  const double* mean = ham_ks.field_means();
  const double* kin = wb.d_kin();
  const i32* fidx = wb.d_fft_index();
  auto precond = [&](const c64* in, c64* out) {
    parallel_for(dev, ntot, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const i64 ks = v / nb;
      const i64 sp = ks / nk, ik = ks % nk;
      const i64 kg = ik * npw + (i % npw);
      if (fidx[kg] < 0) {
        out[i] = c64{0.0, 0.0};
        return;
      }
      const double diag = 0.25 + kin[kg] * (1.0 + fmax(0.0, mean[2 * sp + 1])) + fmax(0.0, mean[2 * sp] - d_eps[v]);
      out[i] = in[i] * (1.0 / diag);
    });
    project_q(out);
  };

  auto apply_op = [&](const c64* in, c64* out) {
    ham_ks.apply<double>(in, out, nb);
    parallel_for(dev, ntot, [=] __device__(i64 i) { out[i] = out[i] - in[i] * d_eps[i / npw]; });
    project_q(out);
  };

  dev.zero(d_z_perp, static_cast<std::size_t>(ntot) * sizeof(c64));
  parallel_for(dev, ntot, [=] __device__(i64 i) { r[i] = d_g_ket[i] * (-1.0); });
  project_q(r);
  dot_cols(r, r, rr);
  std::vector<double> h_rr(nvec), h_pap(nvec);
  auto check_rmax = [&]() {
    dev.download(h_rr.data(), rr, h_rr.size() * sizeof(double));
    double m = 0.0;
    for (double v : h_rr) m = std::isfinite(v) ? std::max(m, std::sqrt(std::max(0.0, v))) : INFINITY;
    return m;
  };
  out_rmax = check_rmax();
  if (out_rmax <= tol) return 0;

  precond(r, p);
  dot_cols(r, p, rz);

  int it = 0;
  while (it < max_it && out_rmax > tol) {
    apply_op(p, ap);
    dot_cols(p, ap, pap);
    dev.download(h_pap.data(), pap, h_pap.size() * sizeof(double));
    for (i64 v = 0; v < nvec; ++v) {
      if (h_rr[v] > tol * tol && h_pap[v] <= 0.0) {
        LDFT_REQUIRE(false, "TenXC v7 grad: Sternheimer operator Q(H_KS - eps_p)Q is not positive definite "
                            "(nbands likely splits a degenerate virtual band shell; increase nbands)");
      }
    }
    reduce_rows_tiled_k<1>(dev, nvec, npw, [=] __device__(i64 v, i64 g, double* acc) {
      const i64 i = v * npw + g;
      const double al = (pap[v] > 0.0 && rr[v] > tol * tol * 1.0e-4) ? (rz[v] / pap[v]) : 0.0;
      d_z_perp[i] = d_z_perp[i] + p[i] * al;
      const c64 ri = r[i] - ap[i] * al;
      r[i] = ri;
      acc[0] += ri.re * ri.re + ri.im * ri.im;
    }, rr);
    ++it;
    out_rmax = check_rmax();
    if (out_rmax <= tol || it == max_it) break;
    precond(r, z);
    dot_cols(r, z, rzn);
    parallel_for(dev, ntot, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const double be = (rz[v] > 1.0e-30 && rr[v] > tol * tol * 1.0e-4) ? (rzn[v] / rz[v]) : 0.0;
      p[i] = z[i] + p[i] * be;
    });
    std::swap(rz, rzn);
  }
  project_q(d_z_perp);
  return it;
}

// Solve the spin-coupled symmetric SPD parent KS DFPT Z-vector linear system on the occupied subspace
// (supports both nspin=1 and general nspin=2 with nocc_sp[0] != nocc_sp[1]):
//   (1 / (w_k g_s)) Q_occ,s (H_KS,s - eps_{s,k,i}) Q_occ,s |z_occ_{s,k,i}> + Q_occ,s dV_Hxc,s[drho(z_occ), dtau(z_occ)] |psi_{s,k,i}>
//     = -Q_occ,s dV_Hxc,s[drho0, dtau0] |psi_{s,k,i}>
// Packed with stride no_max = max(nocc_sp) (padding bands i >= nocc_sp[s] kept identically zero).
int solve_dfpt_zvector_pcg(System& s, int nspin, Hamiltonian& ham_ks, XcGrid& xc_ks,
                           int nb, const int nocc_sp[2], const c64* d_psi, const double* d_eps,
                           const double* d_rho0, const double* d_tau0,
                           const double* d_drho0, const double* d_dtau0,
                           c64* d_z_occ, double tol, int max_it, double& out_res) {
  Device& dev = *s.dev;
  WaveFft& wf = *s.wfft;
  RhoGrid& fine = *s.grid;
  const PwBasis& wb = *s.basis;
  const int nk = wb.nk(), nks = nspin * nk, npw = wb.npw_pad();
  const int no_max = std::max(nocc_sp[0], nspin == 2 ? nocc_sp[1] : 0);
  const i64 nfft = fine.nfft();
  const i64 ns_fft = static_cast<i64>(nspin) * nfft;
  const i64 sw = static_cast<i64>(nb) * npw;
  const i64 so = static_cast<i64>(no_max) * npw;
  const i64 soo = static_cast<i64>(no_max) * no_max;
  const i64 nvec = static_cast<i64>(nks) * no_max;
  const i64 ntot = nvec * npw;
  const bool has_tau = xc_ks.needs_tau();
  const double g_s = 2.0 / static_cast<double>(nspin);

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  // Compact copy of occupied wavefunctions psi_occ[nspin][nk][no_max][npw] (padding bands zeroed)
  c64* d_psi_occ = ar.alloc_zero<c64>(ntot);
  double* d_eps_occ = ar.alloc<double>(nvec);
  double* d_inv_w = ar.alloc<double>(nvec);
  i32* d_active = ar.alloc<i32>(nvec);
  {
    std::vector<double> h_eps(static_cast<std::size_t>(nks) * nb);
    dev.download(h_eps.data(), d_eps, h_eps.size() * sizeof(double));
    std::vector<double> h_eo(nvec, 0.0), h_iw(nvec, 1.0);
    std::vector<i32> h_act(nvec, 0);
    for (int sp = 0; sp < nspin; ++sp) {
      const int no = nocc_sp[sp];
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        const double iw = 1.0 / (wb.kweight()[k] * g_s);
        for (int i = 0; i < no; ++i) {
          h_eo[static_cast<std::size_t>(ks) * no_max + i] = h_eps[static_cast<std::size_t>(ks) * nb + i];
          h_iw[static_cast<std::size_t>(ks) * no_max + i] = iw;
          h_act[static_cast<std::size_t>(ks) * no_max + i] = 1;
        }
        if (no > 0) {
          dev.copy(d_psi_occ + ks * so, d_psi + ks * sw, static_cast<std::size_t>(no) * npw * sizeof(c64));
        }
      }
    }
    dev.upload(d_eps_occ, h_eo.data(), h_eo.size() * sizeof(double));
    dev.upload(d_inv_w, h_iw.data(), h_iw.size() * sizeof(double));
    dev.upload(d_active, h_act.data(), h_act.size() * sizeof(i32));
  }

  c64* r = ar.alloc<c64>(ntot);
  c64* z = ar.alloc<c64>(ntot);
  c64* p = ar.alloc<c64>(ntot);
  c64* ap = ar.alloc<c64>(ntot);
  c64* vpsi = ar.alloc<c64>(ntot);
  c64* cbuf = ar.alloc<c64>(static_cast<i64>(nks) * soo);
  double* d_dr = ar.alloc<double>(ns_fft);
  double* d_dt = has_tau ? ar.alloc<double>(ns_fft) : nullptr;
  double* d_dv = ar.alloc<double>(ns_fft);
  double* d_dvt = has_tau ? ar.alloc<double>(ns_fft) : nullptr;

  auto project_q_occ = [&](c64* v) {
    for (int sp = 0; sp < nspin; ++sp) {
      const int no = nocc_sp[sp];
      c64* v_s = v + static_cast<i64>(sp) * nk * so;
      const c64* p_s = d_psi_occ + static_cast<i64>(sp) * nk * so;
      if (no > 0) {
        gemm_batched(dev, 'C', 'N', no, no, npw, c64{1.0, 0.0},
                     p_s, npw, so, v_s, npw, so, c64{0.0, 0.0}, cbuf, no, soo, nk);
        gemm_batched(dev, 'N', 'N', npw, no, no, c64{-1.0, 0.0},
                     p_s, npw, so, cbuf, no, soo, c64{1.0, 0.0}, v_s, npw, so, nk);
      }
    }
    if (nspin == 2 && nocc_sp[0] != nocc_sp[1]) {
      parallel_for(dev, ntot, [=] __device__(i64 i) {
        if (!d_active[i / npw]) v[i] = c64{0.0, 0.0};
      });
    }
  };

  auto apply_hxc_on_psi_occ = [&](const double* drho, const double* dtau, c64* out) {
    parent_ks_xc_directional(s, nspin, xc_ks, d_rho0, d_tau0, drho, dtau, d_dv, d_dvt, nullptr);
    add_hartree_potential(dev, fine, nspin, drho, d_dv);
    if (has_tau && ham_ks.tau_paired()) {
      for (int sp = 0; sp < nspin; ++sp) {
        wf.add_laplacian(d_dvt + static_cast<i64>(sp) * nfft, d_dv + static_cast<i64>(sp) * nfft, 0.25);
      }
    }
    ham_ks.apply_potential<double>(d_psi_occ, out, no_max, d_dv, d_dvt);
    project_q_occ(out);
  };

  auto apply_dfpt_op = [&](const c64* x, c64* out) {
    ham_ks.apply<double>(x, out, no_max);
    parallel_for(dev, ntot, [=] __device__(i64 i) {
      const i64 v = i / npw;
      out[i] = d_active[v] ? ((out[i] - x[i] * d_eps_occ[v]) * d_inv_w[v]) : c64{0.0, 0.0};
    });
    project_q_occ(out);
    build_bilinear_density_tau(dev, wf, nspin, x, no_max, d_psi_occ, no_max, nocc_sp, d_dr, d_dt);
    apply_hxc_on_psi_occ(d_dr, d_dt, vpsi);
    parallel_for(dev, ntot, [=] __device__(i64 i) { out[i] += vpsi[i]; });
  };

  const double* mean = ham_ks.field_means();
  const double* kin = wb.d_kin();
  const i32* fidx = wb.d_fft_index();
  auto precond = [&](const c64* in, c64* out) {
    parallel_for(dev, ntot, [=] __device__(i64 i) {
      const i64 v = i / npw;
      if (!d_active[v]) {
        out[i] = c64{0.0, 0.0};
        return;
      }
      const i64 ks = v / no_max;
      const i64 sp = ks / nk, ik = ks % nk;
      const i64 kg = ik * npw + (i % npw);
      if (fidx[kg] < 0) {
        out[i] = c64{0.0, 0.0};
        return;
      }
      const double diag = (0.25 + kin[kg] * (1.0 + fmax(0.0, mean[2 * sp + 1])) +
                           fmax(0.0, mean[2 * sp] - d_eps_occ[v])) * d_inv_w[v];
      out[i] = in[i] * (1.0 / diag);
    });
    project_q_occ(out);
  };

  auto dot_all = [&](const c64* a, const c64* b) -> double {
    const auto s2 = reduce_sum<1>(dev, ntot, [=] __device__(i64 i, double* acc) {
      acc[0] += a[i].re * b[i].re + a[i].im * b[i].im;
    });
    return s2[0];
  };

  dev.zero(d_z_occ, static_cast<std::size_t>(ntot) * sizeof(c64));
  apply_hxc_on_psi_occ(d_drho0, d_dtau0, r);
  parallel_for(dev, ntot, [=] __device__(i64 i) { r[i] = r[i] * (-1.0); });

  double rr = dot_all(r, r);
  out_res = std::sqrt(std::max(0.0, rr));
  const double rhs_norm = std::max(1.0, out_res);
  if (out_res <= tol * rhs_norm) return 0;

  precond(r, p);
  double rz = dot_all(r, p);
  int it = 0;
  while (it < max_it && out_res > tol * rhs_norm) {
    apply_dfpt_op(p, ap);
    const double pap = dot_all(p, ap);
    LDFT_REQUIRE(pap > 0.0, "TenXC v7 grad: parent KS DFPT operator is not positive definite (pap=" << pap << ")");
    const double al = rz / pap;
    parallel_for(dev, ntot, [=] __device__(i64 i) {
      d_z_occ[i] = d_z_occ[i] + p[i] * al;
      r[i] = r[i] - ap[i] * al;
    });
    ++it;
    rr = dot_all(r, r);
    out_res = std::sqrt(std::max(0.0, rr));
    if (out_res <= tol * rhs_norm || it == max_it) break;
    precond(r, z);
    const double rzn = dot_all(r, z);
    const double be = (rz > 1.0e-30) ? (rzn / rz) : 0.0;
    parallel_for(dev, ntot, [=] __device__(i64 i) { p[i] = z[i] + p[i] * be; });
    rz = rzn;
  }
  project_q_occ(d_z_occ);
  return it;
}

}  // namespace

// =============================================================================
// Section 8: Top-Level Analytic Forces & Stress Driver + C-API Export
// =============================================================================

TenXcV7GradResult periodic_tenxc_v7_derivatives(System& s, const TenXcV7Options& opt,
                                                bool want_forces, bool want_stress,
                                                double cg_tol, int max_cg_iter) {
  const ScfResult& r0 = s.last_scf;
  LDFT_REQUIRE(s.committed() && r0.converged && !r0.xl_accepted && std::isfinite(r0.energy),
               "TenXC v7 grad: need a converged parent SCF at the current positions");
  LDFT_REQUIRE(!s.comm && s.resident_waves(), "TenXC v7 grad: single-GPU resident wavefunctions required");
  LDFT_REQUIRE(!want_stress || s.params.planar.charge == 0.0, "TenXC v7 grad: stress is not available with net charge");
  LDFT_REQUIRE(!s.ultrasoft && !s.paw && !s.rs_proj, "TenXC v7 grad: norm-conserving reciprocal projectors required");
  LDFT_REQUIRE(!s.hubbard && !s.dipole && !s.coulomb_2d,
               "TenXC v7 grad: Hubbard U, slab dipole, and 2D Coulomb truncation are not yet supported");
  LDFT_REQUIRE(s.params.nspin == 1 || s.params.nspin == 2,
               "TenXC v7 grad: nspin must be 1 or 2");
  LDFT_REQUIRE(s.params.scf.smearing == Smearing::None && !s.use_symmetry,
               "TenXC v7 grad: requires insulating smearing=='none' and full uniform k-mesh (symmetry==False)");
  LDFT_REQUIRE(opt.sex_mode == 0 || opt.sex_mode == 1,
               "TenXC v7 grad: supports sex_mode in {0 (frozen), 1 (1shot)}");
  LDFT_REQUIRE(opt.mr_mode == 0 || opt.mr_mode == 1,
               "TenXC v7 grad: supports mr_mode in {0 (none), 1 (ring)}");
  LDFT_REQUIRE(opt.lr_mode >= 0 && opt.lr_mode <= 3,
               "TenXC v7 grad: lr_mode must be in {0 (drpa), 1 (full_pgg), 2 (pgg_ueg), 3 (iso_pgg)}");
  LDFT_REQUIRE(opt.use_isdf_pi >= -1 && opt.use_isdf_pi <= 1,
               "TenXC v7 grad: use_isdf_pi must be in {-1 (auto), 0 (exact), 1 (isdf)}");
  LDFT_REQUIRE(opt.rse_mode == 1 || opt.rse_mode == 2, "TenXC v7 grad: rse_mode must be 1 (resum) or 2 (pt2)");
  LDFT_REQUIRE(!opt.include_exx_velocity, "TenXC v7 grad: include_exx_velocity is not yet supported for analytic gradients");
  LDFT_REQUIRE(opt.omega_lo > 0.0 && std::isfinite(opt.omega_lo), "TenXC v7 grad: omega_lo must be positive");
  LDFT_REQUIRE(opt.nomega >= 4, "TenXC v7 grad: nomega must be >= 4");
  LDFT_REQUIRE(!s.grid_w, "TenXC v7 grad: single density/wavefunction grid required (ecut_rho == 4*ecut)");

  const bool want_full_pgg = (opt.lr_mode == 1);
  const bool want_mr_ring = (opt.mr_mode == 1 && opt.alpha_mr > 0.0 && opt.omega_hi > opt.omega_lo + 1.0e-6);
  const bool need_isdf = (opt.sex_mode > 0) || want_full_pgg ||
                         (opt.mr_mode == 1 && opt.omega_hi > opt.omega_lo + 1.0e-6) ||
                         (opt.use_isdf_pi == 1);
  const bool fast_pi_dyn = (opt.use_isdf_pi == 1) ? need_isdf : ((opt.use_isdf_pi == 0) ? false : want_full_pgg);
  const bool fast_pi_sex = (opt.use_isdf_pi != 0);
  const bool need_iso_ueg_dyn = (opt.lr_mode == 2 || opt.lr_mode == 3);

  TenXcV7Options opt_tgt = opt;
  opt_tgt.omega_x = opt.omega_lo;
  TenXcV7Options opt_sex = opt;
  opt_sex.omega_x = (opt.omega_x > 0.0) ? opt.omega_x : opt.omega_lo;

  const auto mesh = uniform_kmesh_shape(s);
  const int nspin = s.params.nspin;
  const int nk = s.basis->nk(), nks = nspin * nk, nb = s.nbands, natoms = s.atoms->natoms();
  const double g_s = 2.0 / static_cast<double>(nspin);

  // Polish all nb bands (occupied + virtual) to exact KS eigenstates on the converged KS Hamiltonian
  // so Sternheimer and DFPT equations match the exact smooth energy surface (F = -grad E).
  if (s.davidson && s.scf_driver && s.scf_driver->veff()) {
    const double polish_tol = std::min(std::clamp(0.1 * s.params.scf.rtol, 1.0e-11, 1.0e-8),
                                       std::max(1.0e-11, cg_tol));
    s.scf_ham().set_potential(s.scf_driver->veff(), s.scf_driver->vtau());
    EigenOptions eopt;
    eopt.max_iter = 40;
    eopt.tol = polish_tol;
    eopt.nconv = 0;
    eopt.weights = nullptr;
    eopt.shrink = false;
    eopt.precond_eta = 0.25;
    for (int rep = 0; rep < 25; ++rep) {
      const EigenResult eres = s.davidson->solve(eopt);
      if (eres.converged || eres.max_residual <= polish_tol) break;
    }
    s.last_scf.eigenvalues = s.davidson->eigenvalues();
  }

  // Verify strict insulator with uniform integer nocc_sp[sp] across all k-points for each spin channel
  const auto& occ = s.last_scf.occupations;
  const auto& eps = s.last_scf.eigenvalues;
  LDFT_REQUIRE(occ.size() == static_cast<std::size_t>(nks) * nb && eps.size() == occ.size(),
               "TenXC v7 grad: parent SCF eigenvalues/occupations mismatch");
  int nocc_sp[2] = {0, 0};
  for (int sp = 0; sp < nspin; ++sp) {
    int nocc = -1;
    double homo = -1.0e30, lumo = 1.0e30;
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      int cnt = 0;
      for (int b = 0; b < nb; ++b) {
        const double f = occ[static_cast<std::size_t>(ks) * nb + b] / g_s;
        if (std::abs(f - 1.0) <= 1.0e-6 && b == cnt) {
          ++cnt;
          homo = std::max(homo, eps[static_cast<std::size_t>(ks) * nb + b]);
        } else {
          LDFT_REQUIRE(std::abs(f) <= 1.0e-6, "TenXC v7 grad: fractional occupations detected; insulating cell required");
          lumo = std::min(lumo, eps[static_cast<std::size_t>(ks) * nb + b]);
        }
      }
      if (nocc < 0) nocc = cnt;
      else LDFT_REQUIRE(cnt == nocc, "TenXC v7 grad: k-dependent nocc detected; insulating cell required");
    }
    LDFT_REQUIRE(nocc >= 0 && nocc < nb, "TenXC v7 grad: need 0 <= nocc < nbands");
    if (nocc > 0) {
      LDFT_REQUIRE(opt.ncore >= 0 && opt.ncore < nocc, "TenXC v7 grad: invalid ncore");
      LDFT_REQUIRE(lumo - homo > 1.0e-4, "TenXC v7 grad: zero/tiny parent KS band gap (" << (lumo - homo) << " Ha)");
    }
    nocc_sp[sp] = nocc;
  }
  LDFT_REQUIRE(nocc_sp[0] + nocc_sp[1] > 0, "TenXC v7 grad: zero occupied bands");

  // Ensure full complex sphere is initialized BEFORE creating ArenaScope!
  Device& dev = *s.dev;
  if (s.gamma_real) s.ensure_full();
  s.nonlocal->update(*s.atoms);

  // Pin Bloch-ISDF interpolation anchors once if ISDF is active and caller did not supply fixed_isdf_idx,
  // ensuring pure-FP64 forward energy parity and smooth differentiable surface F = -grad E!
  std::vector<int> fixed_idx;
  if (need_isdf) {
    if (!opt.fixed_isdf_idx.empty()) {
      fixed_idx = opt.fixed_isdf_idx;
      std::sort(fixed_idx.begin(), fixed_idx.end());
    } else {
      ArenaScope sel_sc(dev.arena());
      const c64* psi_sel = s.gamma_real ? s.expand_gamma(s.davidson->psi(), nb) : s.davidson->psi();
      double* d_w_sel = dev.arena().alloc<double>(static_cast<i64>(nks) * nb);
      std::vector<double> h_ws(static_cast<std::size_t>(nks) * nb, 0.0);
      for (int sp = 0; sp < nspin; ++sp)
        for (int k = 0; k < nk; ++k)
          for (int i = 0; i < nocc_sp[sp]; ++i)
            h_ws[(static_cast<std::size_t>(sp * nk + k)) * nb + i] = s.basis->kweight()[k] * g_s;
      dev.upload(d_w_sel, h_ws.data(), h_ws.size() * sizeof(double));
      double* d_r_sel = dev.arena().alloc<double>(static_cast<i64>(nspin) * s.grid->nfft());
      DensityBuilder db_sel(dev, *s.wfft, nspin);
      db_sel.set_tau_form(false);
      db_sel.build<double>(psi_sel, d_w_sel, nb, d_r_sel, nullptr, -1);
      const PeriodicIsdfV7 tmp_isdf = build_periodic_isdf_v7(s, psi_sel, occ.data(), d_r_sel, mesh,
                                                             opt.n_mu, 0.5, false, opt.omega_lo, opt.omega_hi, nullptr);
      fixed_idx = tmp_isdf.idx_mu;
    }
  }

  // Exact reference TenXcV7Result (pure FP64 whenever fixed_isdf_idx is pinned; bands already polished)
  TenXcV7Options opt_ref = opt;
  opt_ref.polish_bands = false;
  if (need_isdf) {
    opt_ref.fixed_isdf_idx = fixed_idx;
  } else {
    opt_ref.use_isdf_pi = 0;
  }
  const TenXcV7Result energy_res = periodic_tenxc_v7(s, opt_ref);

  TenXcV7GradResult out{};
  out.energy = energy_res;
  out.forces.assign(natoms, Vec3{{0.0, 0.0, 0.0}});
  out.stress = Mat3{};
  if (!want_forces && !want_stress) return out;

  const PwBasis& full = *s.basis;
  WaveFft& wf = *s.wfft;
  RhoGrid& fine = *s.grid;
  const int npw = full.npw_pad();
  const i64 nfft = fine.nfft(), ng_rho = fine.ng();
  const i64 ns_fft = static_cast<i64>(nspin) * nfft;
  const i64 sw = static_cast<i64>(nb) * npw;
  const i64 sf = static_cast<i64>(nb) * nb;
  const i64 len = static_cast<i64>(nks) * sw;
  const double vol = s.lat.volume();
  const double inv_vol_nk = 1.0 / (vol * static_cast<double>(nk));
  const int nb_sp[2] = {nb, nb};

  std::vector<Vec3> forces(natoms, Vec3{{0.0, 0.0, 0.0}});
  double dE_deps[6] = {};

  Arena& ar = dev.arena();
  ArenaScope top_sc(ar);

  // 1. Expand parent wavefunctions to full complex sphere & build exact parent KS state
  const c64* d_psi_0 = s.gamma_real ? s.expand_gamma(s.davidson->psi(), nb) : s.davidson->psi();
  double* d_eps_0 = ar.alloc<double>(static_cast<i64>(nks) * nb);
  dev.upload(d_eps_0, eps.data(), eps.size() * sizeof(double));
  double* d_w_occ = ar.alloc<double>(static_cast<i64>(nks) * nb);
  std::vector<double> h_w_occ(static_cast<std::size_t>(nks) * nb, 0.0);
  for (int sp = 0; sp < nspin; ++sp) {
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      for (int i = 0; i < nocc_sp[sp]; ++i) {
        h_w_occ[static_cast<std::size_t>(ks) * nb + i] = full.kweight()[k] * g_s;
      }
    }
  }
  dev.upload(d_w_occ, h_w_occ.data(), h_w_occ.size() * sizeof(double));

  auto build_density_fields = [&](const c64* d_p, double* d_r, double* d_g, double* d_t, c64* d_rg) {
    ArenaScope dsc(ar);
    DensityBuilder db(dev, wf, nspin);
    db.set_tau_form(false);
    db.build<double>(d_p, d_w_occ, nb, d_r, d_t, -1);
    c64* d_tmp_g = ar.alloc<c64>(ng_rho);
    for (int sp = 0; sp < nspin; ++sp) {
      fine.r_to_g(d_r + static_cast<i64>(sp) * nfft, d_tmp_g);
      fine.grad_g_to_r(d_tmp_g, d_g + static_cast<i64>(sp) * 3 * nfft);
    }
    spin_combine_to_g(dev, fine, nspin, d_r, 1.0, d_rg);
  };

  auto add_real_to_ket = [&](const c64* d_gr, c64* d_gk) {
    const int bmax = std::max(1, wf.batch());
    c64* box = wf.buffer();
    for (int sp = 0; sp < nspin; ++sp) {
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        const i32* fidx = full.d_fft_index() + static_cast<i64>(k) * npw;
        for (int b0 = 0; b0 < nb; b0 += bmax) {
          const int cnt = std::min(bmax, nb - b0);
          dev.copy(box, d_gr + (static_cast<i64>(ks) * nb + b0) * nfft,
                   static_cast<std::size_t>(cnt) * nfft * sizeof(c64));
          wf.fft().forward(box, cnt);
          c64* dst = d_gk + (static_cast<i64>(ks) * nb + b0) * npw;
          parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 t) {
            const int g = fidx[t % npw];
            if (g >= 0) dst[t] += box[(t / npw) * nfft + g];
          });
        }
      }
    }
  };

  // Build parent valence (rho0[nspin][nfft], grad0[nspin][3][nfft], tau0[nspin][nfft]) and total rho0_g
  double* d_rho0 = ar.alloc<double>(ns_fft);
  double* d_tau0 = ar.alloc<double>(ns_fft);
  double* d_grad0 = ar.alloc<double>(static_cast<i64>(nspin) * 3 * nfft);
  c64* d_rho0_g = ar.alloc<c64>(ng_rho);
  build_density_fields(d_psi_0, d_rho0, d_grad0, d_tau0, d_rho0_g);

  // Orbit-free parent KS XcGrid & Hamiltonian consistent with (rho0, tau0)
  XcGrid xc_ks(dev, fine, s.xc_id, nspin);
  xc_ks.set_vtau_floor(s.potential->xc().vtau_floor());
  xc_ks.set_alpha_reg(s.potential->xc().alpha_reg());
  const bool has_ks_tau = xc_ks.needs_tau();

  double* d_veff_ks = ar.alloc<double>(ns_fft);
  double* d_vtau_ks = has_ks_tau ? ar.alloc<double>(ns_fft) : nullptr;
  {
    ArenaScope psc(ar);
    c64* d_vh_g = ar.alloc<c64>(ng_rho);
    s.potential->hartree(d_rho0_g, d_vh_g);
    const c64* vi = s.ions->vloc_g();
    parallel_for(dev, ng_rho, [=] __device__(i64 g) { d_vh_g[g] = d_vh_g[g] + vi[g]; });
    double* d_vloc_h = ar.alloc<double>(nfft);
    fine.g_to_r(d_vh_g, d_vloc_h);
    xc_ks.evaluate(d_rho0, s.ions->has_core() ? s.ions->rho_core_r() : nullptr, d_veff_ks,
                   has_ks_tau ? d_tau0 : nullptr, d_vtau_ks,
                   (s.ions->has_core() && has_ks_tau) ? s.ions->tau_core_r() : nullptr);
    for (int sp = 0; sp < nspin; ++sp) {
      double* vs = d_veff_ks + static_cast<i64>(sp) * nfft;
      parallel_for(dev, nfft, [=] __device__(i64 i) { vs[i] += d_vloc_h[i]; });
    }
  }
  Hamiltonian ham_ks(dev, wf, *s.nonlocal, nspin);
  ham_ks.set_tau_form(true);
  ham_ks.set_potential(d_veff_ks, d_vtau_ks);

  // Parent-level Wirtinger ket gradient d_g_ket_0, eigenvalue gradient h_d_eps_0, extra KS tau adjoint
  c64* d_g_ket_0 = ar.alloc_zero<c64>(len);
  std::vector<double> h_d_eps_0(static_cast<std::size_t>(nks) * nb, 0.0);
  double* d_dtau_extra_ks = has_ks_tau ? ar.alloc_zero<double>(ns_fft) : nullptr;

  // Parent real-space orbital cache & real-space ket-gradient accumulator d_g_real_0
  c64* d_u0_all = ar.alloc<c64>(static_cast<i64>(nks) * nb * nfft);
  c64* d_g_real_0 = ar.alloc_zero<c64>(static_cast<i64>(nks) * nb * nfft);
  for (int sp = 0; sp < nspin; ++sp) {
    const c64* psi_sp = d_psi_0 + static_cast<i64>(sp) * nk * sw;
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      exchange_orbitals<c64>(dev, wf, psi_sp, nb, k, 0, nb, d_u0_all + static_cast<i64>(ks) * nb * nfft);
    }
  }

  // Build pure-FP64 fixed-anchor Bloch-ISDF state when ISDF is active
  FixedIsdfGradState isdf_st{};
  if (need_isdf) {
    isdf_st = build_fixed_isdf_grad_state(s, d_u0_all, nocc_sp, mesh, fixed_idx, opt, want_mr_ring);
  }

  // ===========================================================================
  // Stage 1 Forward (sex_mode == 1): Build Static W_0, F_Q, U_1, eps_1, psi_1
  // ===========================================================================
  std::vector<c64> h_vel_0;
  std::vector<c64> W_sex_q;
  double* d_vxc_sex = nullptr;
  double* d_vtau_sex_exact = nullptr;
  double* d_vtau_sex_clamped = nullptr;
  double* d_veff_sex = nullptr;
  c64* d_hpsi_sex = nullptr;
  c64* d_U1 = nullptr;
  c64* d_psi_1 = nullptr;
  double* d_rho1 = nullptr;
  double* d_grad1 = nullptr;
  double* d_tau1 = nullptr;
  c64* d_rho1_g = nullptr;
  std::vector<double> eps_1;
  std::unique_ptr<Hamiltonian> ham_sex;

  if (opt.sex_mode == 1) {
    if (opt_sex.include_head_wings) {
      h_vel_0 = compute_velocity_full_g(s, nspin, nb, d_psi_0, has_ks_tau ? d_vtau_ks : nullptr);
    }
    sex_1shot_w0_forward_or_pullback(s, isdf_st, d_psi_0, d_u0_all, eps, nocc_sp,
                                     d_rho0, d_grad0, d_tau0, d_w_occ,
                                     has_ks_tau ? d_vtau_ks : nullptr, h_vel_0, opt_sex, fast_pi_sex, ham_ks,
                                     &W_sex_q, nullptr, false, false,
                                     nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

    d_vxc_sex = ar.alloc<double>(ns_fft);
    d_vtau_sex_exact = ar.alloc<double>(ns_fft);
    d_vtau_sex_clamped = ar.alloc<double>(ns_fft);
    (void)eval_target_srxc(s, nspin, d_rho0, d_tau0, opt_sex, d_vxc_sex, d_vtau_sex_exact, d_vtau_sex_clamped, false);

    d_veff_sex = ar.alloc<double>(ns_fft);
    {
      ArenaScope tsc(ar);
      c64* d_vh_g = ar.alloc<c64>(ng_rho);
      s.potential->hartree(d_rho0_g, d_vh_g);
      const c64* vi = s.ions->vloc_g();
      parallel_for(dev, ng_rho, [=] __device__(i64 g) { d_vh_g[g] = d_vh_g[g] + vi[g]; });
      double* d_vloc_h = ar.alloc<double>(nfft);
      fine.g_to_r(d_vh_g, d_vloc_h);
      for (int sp = 0; sp < nspin; ++sp) {
        double* dst = d_veff_sex + static_cast<i64>(sp) * nfft;
        const double* vs = d_vxc_sex + static_cast<i64>(sp) * nfft;
        parallel_for(dev, nfft, [=] __device__(i64 i) { dst[i] = d_vloc_h[i] + vs[i]; });
      }
    }
    ham_sex = std::make_unique<Hamiltonian>(dev, wf, *s.nonlocal, nspin);
    ham_sex->set_tau_form(true);
    ham_sex->set_potential(d_veff_sex, d_vtau_sex_clamped);

    d_hpsi_sex = ar.alloc<c64>(len);
    ham_sex->apply<double>(d_psi_0, d_hpsi_sex, nb);
    if (std::abs(opt.a_sr) > 1.0e-14) {
      for (int sp = 0; sp < nspin; ++sp) {
        const int nocc = nocc_sp[sp];
        if (nocc <= 0) continue;
        std::vector<double> wA_dummy(static_cast<std::size_t>(nk) * nb, 0.0);
        std::vector<double> wB_occ(static_cast<std::size_t>(nk) * nocc, 1.0);
        eval_bilinear_exx_fp64(dev, wf, full, mesh,
                               d_psi_0 + static_cast<i64>(sp) * nk * sw, nb, nb, wA_dummy,
                               d_psi_0 + static_cast<i64>(sp) * nk * sw, nb, nocc, wB_occ,
                               opt_sex.omega_x, 0.0, opt.a_sr,
                               d_hpsi_sex + static_cast<i64>(sp) * nk * sw, nb, /*scale_hA_by_wA=*/false, nullptr);
      }
    }

    d_U1 = ar.alloc<c64>(static_cast<i64>(nks) * sf);
    {
      ArenaScope fsc(ar);
      c64* d_kw_q = ar.alloc<c64>(static_cast<i64>(nks) * sf);
      double* d_eps1 = ar.alloc<double>(static_cast<i64>(nks) * nb);
      gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0},
                   d_psi_0, npw, sw, d_hpsi_sex, npw, sw, c64{0.0, 0.0}, d_U1, nb, sf, nks);
      (void)apply_isdf_exchange_v7(s, isdf_st.isdf, W_sex_q, nullptr, occ.data(), d_kw_q);
      const i64 fsz = static_cast<i64>(nks) * sf;
      if (s.gamma_real) {
        parallel_for(dev, fsz, [=] __device__(i64 i) { d_U1[i] = c64{d_U1[i].re + d_kw_q[i].re, 0.0}; });
      } else {
        parallel_for(dev, fsz, [=] __device__(i64 i) { d_U1[i] += d_kw_q[i]; });
      }
      sym_herm(dev, d_U1, nb, nks);
      heev_batched(dev, d_U1, nb, d_eps1, nks, s.gamma_real);
      eps_1.resize(static_cast<std::size_t>(nks) * nb);
      dev.download(eps_1.data(), d_eps1, eps_1.size() * sizeof(double));
    }

    for (int sp = 0; sp < nspin; ++sp) {
      const int nocc = nocc_sp[sp];
      if (nocc <= 0) continue;
      double homo = -1.0e30, lumo = 1.0e30;
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        for (int b = 0; b < nocc; ++b) homo = std::max(homo, eps_1[static_cast<std::size_t>(ks) * nb + b]);
        for (int b = nocc; b < nb; ++b) lumo = std::min(lumo, eps_1[static_cast<std::size_t>(ks) * nb + b]);
      }
      LDFT_REQUIRE(lumo - homo > 1.0e-4, "TenXC v7 grad: zero/tiny SEX-1shot band gap (" << (lumo - homo) << " Ha)");
    }

    d_psi_1 = ar.alloc<c64>(len);
    gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
                 d_psi_0, npw, sw, d_U1, nb, sf, c64{0.0, 0.0}, d_psi_1, npw, sw, nks);

    d_rho1 = ar.alloc<double>(ns_fft);
    d_tau1 = ar.alloc<double>(ns_fft);
    d_grad1 = ar.alloc<double>(static_cast<i64>(nspin) * 3 * nfft);
    d_rho1_g = ar.alloc<c64>(ng_rho);
    build_density_fields(d_psi_1, d_rho1, d_grad1, d_tau1, d_rho1_g);
  }

  // Stage 2 active pointers (parent psi_0 when sex_mode==0, rotated psi_1 when sex_mode==1)
  const c64* d_psi_cur = (opt.sex_mode == 1) ? d_psi_1 : d_psi_0;
  const std::vector<double>& eps_cur = (opt.sex_mode == 1) ? eps_1 : eps;
  const double* d_rho_cur = (opt.sex_mode == 1) ? d_rho1 : d_rho0;
  const double* d_grad_cur = (opt.sex_mode == 1) ? d_grad1 : d_grad0;
  const double* d_tau_cur = (opt.sex_mode == 1) ? d_tau1 : d_tau0;
  const c64* d_rho_cur_g = (opt.sex_mode == 1) ? d_rho1_g : d_rho0_g;
  const double* d_vtau_vel_cur = (opt.sex_mode == 1) ? d_vtau_sex_clamped : (has_ks_tau ? d_vtau_ks : nullptr);

  c64* d_g_ket_cur = (opt.sex_mode == 1) ? ar.alloc_zero<c64>(len) : d_g_ket_0;
  std::vector<double> h_d_eps_1((opt.sex_mode == 1) ? static_cast<std::size_t>(nks) * nb : 0, 0.0);
  std::vector<double>& h_d_eps_cur = (opt.sex_mode == 1) ? h_d_eps_1 : h_d_eps_0;
  c64* d_bar_U_direct = (opt.sex_mode == 1) ? ar.alloc_zero<c64>(static_cast<i64>(nks) * sf) : nullptr;
  double* d_dtau_sex_vel = (opt.sex_mode == 1 && opt.include_head_wings) ? ar.alloc_zero<double>(ns_fft) : nullptr;

  // ===========================================================================
  // Step A: Target Base Energy (E_base at omega_lo) & Exact Resummed / PT2 rSE Pullback
  // ===========================================================================
  {
    ArenaScope bsc(ar);
    double* d_vxc_sr = ar.alloc<double>(ns_fft);
    double* d_vtau_sr_exact = ar.alloc<double>(ns_fft);
    double* d_vtau_sr = ar.alloc<double>(ns_fft);
    const auto sr_out = eval_target_srxc(s, nspin, d_rho_cur, d_tau_cur, opt_tgt,
                                         d_vxc_sr, d_vtau_sr_exact, d_vtau_sr, want_stress);

    double* d_veff_tgt = ar.alloc<double>(ns_fft);
    {
      ArenaScope tsc(ar);
      c64* d_vh_g = ar.alloc<c64>(ng_rho);
      s.potential->hartree(d_rho_cur_g, d_vh_g);
      const c64* vi = s.ions->vloc_g();
      parallel_for(dev, ng_rho, [=] __device__(i64 g) { d_vh_g[g] = d_vh_g[g] + vi[g]; });
      double* d_vloc_h = ar.alloc<double>(nfft);
      fine.g_to_r(d_vh_g, d_vloc_h);
      for (int sp = 0; sp < nspin; ++sp) {
        double* dst = d_veff_tgt + static_cast<i64>(sp) * nfft;
        const double* vsr = d_vxc_sr + static_cast<i64>(sp) * nfft;
        parallel_for(dev, nfft, [=] __device__(i64 i) { dst[i] = d_vloc_h[i] + vsr[i]; });
      }
    }
    Hamiltonian ham_tgt(dev, wf, *s.nonlocal, nspin);
    ham_tgt.set_tau_form(true);
    ham_tgt.set_potential(d_veff_tgt, d_vtau_sr);

    c64* d_hpsi_tgt = ar.alloc<c64>(len);
    ham_tgt.apply<double>(d_psi_cur, d_hpsi_tgt, nb);

    // Exact FP64 range-separated EXX action -(K_LR(omega_lo) + a_sr * K_SR(omega_lo)) & E_base strain
    for (int sp = 0; sp < nspin; ++sp) {
      const int nocc = nocc_sp[sp];
      if (nocc <= 0) continue;
      std::vector<double> wA_base(static_cast<std::size_t>(nk) * nb, 0.0);
      std::vector<double> wB_occ(static_cast<std::size_t>(nk) * nocc, 1.0);
      for (int k = 0; k < nk; ++k)
        for (int i = 0; i < nocc; ++i) wA_base[static_cast<std::size_t>(k) * nb + i] = 0.5 * g_s * full.kweight()[k];
      eval_bilinear_exx_fp64(dev, wf, full, mesh,
                             d_psi_cur + static_cast<i64>(sp) * nk * sw, nb, nb, wA_base,
                             d_psi_cur + static_cast<i64>(sp) * nk * sw, nb, nocc, wB_occ,
                             opt.omega_lo, 1.0, opt.a_sr,
                             d_hpsi_tgt + static_cast<i64>(sp) * nk * sw, nb, /*scale_hA_by_wA=*/false,
                             want_stress ? dE_deps : nullptr);
    }

    // E_base ket gradient into d_g_ket_cur (occupied bands only) using unclamped d_vtau_sr_exact!
    parallel_for(dev, len, [=] __device__(i64 i) {
      const double ww = d_w_occ[i / npw];
      if (ww != 0.0) d_g_ket_cur[i] += d_hpsi_tgt[i] * ww;
    });
    {
      ArenaScope dsc(ar);
      double* d_dvt_clamp = ar.alloc<double>(ns_fft);
      parallel_for(dev, ns_fft, [=] __device__(i64 i) { d_dvt_clamp[i] = d_vtau_sr_exact[i] - d_vtau_sr[i]; });
      if (field_max_abs(dev, ns_fft, d_dvt_clamp) > 1.0e-18) {
        double* d_dv_clamp = ar.alloc_zero<double>(ns_fft);
        if (ham_tgt.tau_paired()) {
          for (int sp = 0; sp < nspin; ++sp) {
            wf.add_laplacian(d_dvt_clamp + static_cast<i64>(sp) * nfft, d_dv_clamp + static_cast<i64>(sp) * nfft, 0.25);
          }
        }
        c64* d_vpsi = ar.alloc<c64>(len);
        ham_tgt.apply_potential<double>(d_psi_cur, d_vpsi, nb, d_dv_clamp, d_dvt_clamp);
        parallel_for(dev, len, [=] __device__(i64 i) {
          const double ww = d_w_occ[i / npw];
          if (ww != 0.0) d_g_ket_cur[i] += d_vpsi[i] * ww;
        });
      }
    }

    // E_base explicit nuclear forces & strain derivatives
    if (want_forces || want_stress) {
      const auto ew = s.ions->ewald(*s.atoms);
      if (want_forces) {
        for (int a = 0; a < natoms; ++a)
          for (int c = 0; c < 3; ++c) forces[a][c] += ew.forces[a][c];
      }
      if (want_stress) add_mat3_to6(ew.stress, -vol, dE_deps);

      c64* d_vsr_g = nullptr;
      c64* d_vtsr_g = nullptr;
      if (s.ions->has_core()) {
        d_vsr_g = ar.alloc<c64>(ng_rho);
        d_vtsr_g = ar.alloc<c64>(ng_rho);
        const double inv_ns = 1.0 / static_cast<double>(nspin);
        spin_combine_to_g(dev, fine, nspin, d_vxc_sr, inv_ns, d_vsr_g);
        spin_combine_to_g(dev, fine, nspin, d_vtau_sr_exact, inv_ns, d_vtsr_g);
      }
      add_local_and_core_derivs(s, d_rho_cur_g, d_vsr_g, d_vtsr_g,
                                want_forces ? &forces : nullptr, want_stress ? dE_deps : nullptr);

      if (s.nonlocal->nproj() > 0) {
        ArenaScope nsc(ar);
        c64* d_y = ar.alloc<c64>(static_cast<i64>(nks) * s.nonlocal->nproj() * npw);
        projector_adjoint(dev, ham_tgt, *s.nonlocal, d_psi_cur, d_w_occ, nb, nspin, nullptr, d_y);
        if (want_forces) add_projector_forces_g(dev, full, *s.nonlocal, nspin, s.nonlocal->d_table(), d_y, forces);
        if (want_stress) {
          double v6[6];
          s.nonlocal->contract_strain(*s.atoms, d_y, nspin, v6);
          for (int c = 0; c < 6; ++c) dE_deps[c] += v6[c];
        }
      }

      if (want_stress) {
        const double* kpg = full.d_kpg();
        const auto sk = reduce_sum<6>(dev, len, [=] __device__(i64 i, double* acc) {
          const int g = static_cast<int>(i % npw);
          const i64 w = i / npw;
          const double ww = d_w_occ[w];
          if (ww == 0.0) return;
          const int ik = static_cast<int>((w / nb) % nk);
          const double* q = kpg + (static_cast<i64>(ik) * npw + g) * 3;
          const double c2 = ww * norm2(d_psi_cur[i]);
          acc[0] -= c2 * q[0] * q[0];
          acc[1] -= c2 * q[1] * q[1];
          acc[2] -= c2 * q[2] * q[2];
          acc[3] -= c2 * q[1] * q[2];
          acc[4] -= c2 * q[0] * q[2];
          acc[5] -= c2 * q[0] * q[1];
        });
        for (int c = 0; c < 6; ++c) dE_deps[c] += sk[c];

        add_bilinear_hartree_strain(dev, full, d_rho_cur_g, d_rho_cur_g, 0.5, dE_deps);

        double ts6[6];
        weighted_tau_strain(dev, wf, nspin, d_psi_cur, nb, d_w_occ, d_vtau_sr_exact, ts6);
        for (int c = 0; c < 6; ++c) dE_deps[c] += sr_out.strain6[c] - ts6[c];
      }
    }

    // rSE singles pullback: F_tgt = psi_cur^H * hpsi_tgt -> bar_F -> pullback_herm_operator_fmat_g!
    c64* d_f_tgt = ar.alloc<c64>(static_cast<i64>(nks) * sf);
    c64* d_bar_f = ar.alloc<c64>(static_cast<i64>(nks) * sf);
    gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0},
                 d_psi_cur, npw, sw, d_hpsi_tgt, npw, sw, c64{0.0, 0.0}, d_f_tgt, nb, sf, nks);
    sym_herm(dev, d_f_tgt, nb, nks);
    (void)rse_forward_and_pullback(dev, full, nspin, nb, nocc_sp, opt.rse_mode, d_f_tgt, d_bar_f);
    pullback_herm_operator_fmat_g(s, nspin, nb, nocc_sp, mesh, d_psi_cur, d_rho_cur, d_tau_cur, d_rho_cur_g,
                                  d_w_occ, d_hpsi_tgt, d_vtau_sr, ham_tgt, opt_tgt, 1.0, opt.a_sr, d_bar_f,
                                  want_forces, want_stress, d_g_ket_cur, forces, dE_deps);
  }

  // ===========================================================================
  // Step B: Unified Exact-FFT + Bloch-ISDF Dynamic LR-ph-Dyson (dRPA / Full-PGG /
  //         PGG+UEG / Iso-PGG) + Periodic MR-OS-Ring + q->0 Head/Wings + Quadrupole
  // ===========================================================================
  std::vector<Index> kpos;
  std::vector<int> kslot, neg_q;
  build_kmesh_tables_g(full, mesh, kpos, kslot, neg_q);

  // 1. Marzari-Vanderbilt LR-EXX quadrupole pullback (evaluated on d_psi_cur!)
  if (opt.include_head_wings && opt.omega_lo > 0.0) {
    (void)qmetric_quadrupole_forward_and_pullback(s, nspin, d_psi_cur, nb, nocc_sp, mesh, kpos, kslot, opt.omega_lo,
                                                  opt.include_exx_quadrupole, d_g_ket_cur,
                                                  want_stress ? dE_deps : nullptr);
  }

  // 2. Dynamic LR-ph-Dyson + Full-PGG + MR-OS-Ring pullback
  {
    ArenaScope dsc(ar);
    const int n_dyn = opt.nomega;
    std::vector<double> omegas, w_omegas;
    make_freq_quadrature_g(n_dyn, 0.5, omegas, w_omegas);

    // Precompute velocity matrices at d_psi_cur with d_vtau_vel_cur
    std::vector<c64> h_vel_cur;
    if (opt.include_head_wings) {
      h_vel_cur = compute_velocity_full_g(s, nspin, nb, d_psi_cur, d_vtau_vel_cur);
    }

    // Real-space Iso-PGG & UEG fields (needed for lr_mode in {2, 3})
    double* d_z2 = need_iso_ueg_dyn ? ar.alloc<double>(ns_fft) : nullptr;
    double* d_w_pgg = need_iso_ueg_dyn ? ar.alloc<double>(ns_fft) : nullptr;
    double* d_f_ueg = need_iso_ueg_dyn ? ar.alloc<double>(nfft) : nullptr;
    double* d_bar_wpgg = need_iso_ueg_dyn ? ar.alloc_zero<double>(ns_fft) : nullptr;
    double* d_bar_fueg = need_iso_ueg_dyn ? ar.alloc_zero<double>(nfft) : nullptr;
    double bar_w_pgg_mean[2] = {0.0, 0.0};
    IsoUegState iso_st{};
    if (need_iso_ueg_dyn) {
      iso_st = compute_iso_ueg_g(dev, nspin, nfft, d_rho_cur, d_grad_cur, d_tau_cur, opt.omega_lo, opt.c_s,
                                 d_z2, d_w_pgg, d_f_ueg);
    }

    // Velocity adjoint matrix bar_v_cur[3][nks][nb][nb] (col-major, Hermitian)
    std::vector<c64> h_bar_v_cur(opt.include_head_wings ? static_cast<std::size_t>(3) * nks * sf : 0, c64{0.0, 0.0});

    // Real-space orbital cache & real-space ket-gradient accumulator for exact-FFT path
    const bool need_fft_dyn = !fast_pi_dyn;
    const c64* d_u_cur_all = nullptr;
    c64* d_g_real_cur = nullptr;
    if (need_fft_dyn) {
      if (opt.sex_mode == 0) {
        d_u_cur_all = d_u0_all;
        d_g_real_cur = d_g_real_0;
      } else {
        c64* d_u1 = ar.alloc<c64>(static_cast<i64>(nks) * nb * nfft);
        for (int sp = 0; sp < nspin; ++sp) {
          const c64* psi_sp = d_psi_1 + static_cast<i64>(sp) * nk * sw;
          for (int k = 0; k < nk; ++k) {
            const int ks = sp * nk + k;
            exchange_orbitals<c64>(dev, wf, psi_sp, nb, k, 0, nb, d_u1 + static_cast<i64>(ks) * nb * nfft);
          }
        }
        d_u_cur_all = d_u1;
        d_g_real_cur = ar.alloc_zero<c64>(static_cast<i64>(nks) * nb * nfft);
      }
    }

    // Bloch-ISDF anchor orbitals d_phi_cur_mu[nks][nmu x nb] & adjoint d_bar_phi_cur_mu
    const int nmu = need_isdf ? isdf_st.nmu : 0;
    const i64 mm = static_cast<i64>(nmu) * nmu;
    const i64 nmu64 = nmu;
    const bool need_pi_mu_dyn = need_isdf && (fast_pi_dyn || want_full_pgg || want_mr_ring) && (nmu > 0);
    c64* d_phi_cur_mu = need_pi_mu_dyn ? ar.alloc<c64>(static_cast<i64>(nks) * nmu * nb) : nullptr;
    c64* d_bar_phi_cur_mu = need_pi_mu_dyn ? ar.alloc_zero<c64>(static_cast<i64>(nks) * nmu * nb) : nullptr;
    if (need_pi_mu_dyn) {
      const i64 nb64 = nb;
      const c64* d_ph = isdf_st.d_phi_phase;
      if (opt.sex_mode == 0) {
        const c64* d_u0m = isdf_st.d_u0_mu;
        parallel_for(dev, static_cast<i64>(nks) * nb64 * nmu64, [=] __device__(i64 t) {
          const i64 mu = t % nmu64;
          const i64 k = (t / (nmu64 * nb64)) % nk;
          d_phi_cur_mu[t] = d_u0m[t] * d_ph[k * nmu64 + mu];
        });
      } else {
        gemm_batched(dev, 'N', 'N', nmu, nb, nb, c64{1.0, 0.0},
                     isdf_st.d_u0_mu, nmu, nmu64 * nb, d_U1, nb, sf,
                     c64{0.0, 0.0}, d_phi_cur_mu, nmu, nmu64 * nb, nks);
        parallel_for(dev, static_cast<i64>(nks) * nb64 * nmu64, [=] __device__(i64 t) {
          const i64 mu = t % nmu64;
          const i64 k = (t / (nmu64 * nb64)) % nk;
          d_phi_cur_mu[t] = d_phi_cur_mu[t] * d_ph[k * nmu64 + mu];
        });
      }
    }

    // Full-PGG ISDF kernels & adjoint buffers
    std::vector<c64> V_lr_q, bar_V_lr_q;
    std::vector<std::vector<c64>> F_full_pgg_q, bar_F_full_pgg_q;
    double gx_means[2] = {0.0, 0.0};
    double bar_gx_means[2] = {0.0, 0.0};
    if (want_full_pgg) {
      V_lr_q = build_isdf_coulomb_q_v7(s, isdf_st.isdf, /*kernel_type=*/0, opt.omega_lo, 2.2);
      build_full_pgg_isdf_q_g(dev, isdf_st.isdf, d_phi_cur_mu, nocc_sp, V_lr_q, F_full_pgg_q, gx_means);
      bar_V_lr_q.assign(static_cast<std::size_t>(nk) * mm, c64{0.0, 0.0});
      bar_F_full_pgg_q.assign(nspin, std::vector<c64>(static_cast<std::size_t>(nk) * mm, c64{0.0, 0.0}));
    }

    // MR-OS-Ring ISDF adjoint buffer
    std::vector<c64> bar_V_mr_q;
    if (want_mr_ring) {
      bar_V_mr_q.assign(static_cast<std::size_t>(nk) * mm, c64{0.0, 0.0});
    }

    const Lattice sphere_lat = s.have_basis_cell ? Lattice(s.basis_cell) : full.lattice();
    double pcut = opt.pcut_sigma * opt.omega_lo;
    const double est_ng = (kFourPi / 3.0) * (pcut * pcut * pcut) * sphere_lat.volume() / (kTwoPi * kTwoPi * kTwoPi);
    if (est_ng > 900.0) pcut = std::min(pcut, 6.2 * opt.omega_lo);

    const double head_scale = std::sqrt(kFourPi * inv_vol_nk);
    const double sqrt_inv_vol_nk = std::sqrt(inv_vol_nk);
    const double inv_4w2 = 0.25 / (opt.omega_lo * opt.omega_lo);
    const auto& kfrac = full.kfrac();
    const Mat3 B = full.lattice().b();
    const auto dims = full.fft_dims();

    for (int qi = 0; qi < nk; ++qi) {
      const int qinv = neg_q[qi];
      if (qi > qinv) continue;
      const bool is_q0 = (kpos[qi][0] == 0 && kpos[qi][1] == 0 && kpos[qi][2] == 0);
      const double q_weight = ((qi == qinv) ? 1.0 : 2.0) / static_cast<double>(nk);

      Vec3 q_frac{};
      for (int d = 0; d < 3; ++d) {
        const int qp = kpos[qi][d];
        q_frac[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
      }
      const Vec3 q_cart = vecmat(q_frac, B);
      const LrSphereG sp_g = build_lr_sphere_g(full.lattice(), sphere_lat, q_frac, opt.omega_lo, pcut);
      const int ng = sp_g.ng();
      if (ng == 0 && !is_q0 && !want_full_pgg && !want_mr_ring) continue;
      const bool do_hw = is_q0 && opt.include_head_wings;

      const bool need_pi_g_from_fft = (!fast_pi_dyn) && (ng > 0) && (opt.lr_mode != 1 || do_hw);
      const bool need_pi_g_from_isdf = fast_pi_dyn && (ng > 0) && (opt.lr_mode != 1 || do_hw);
      const bool need_pi_g_q = need_pi_g_from_fft || need_pi_g_from_isdf;
      const bool need_w_mu_q = do_hw && fast_pi_dyn && (ng > 0);
      const bool need_w_g_from_fft = do_hw && (!fast_pi_dyn) && (ng > 0);
      const bool need_w_g_q = do_hw && (ng > 0);
      const bool need_pi_mu_q = need_pi_mu_dyn && (need_pi_g_from_isdf || want_full_pgg || want_mr_ring);

      ArenaScope qsc(ar);
      const i64 n64 = ng, ngg = n64 * n64;

      // Build Z_q[ng x nmu] if projecting Pi_mu / W_mu -> G-space
      c64* d_Zq = need_pi_g_from_isdf ? ar.alloc<c64>(static_cast<i64>(ng) * nmu) : nullptr;
      c64* d_bar_Zq = need_pi_g_from_isdf ? ar.alloc_zero<c64>(static_cast<i64>(ng) * nmu) : nullptr;
      if (need_pi_g_from_isdf) {
        std::vector<c64> h_zq(static_cast<std::size_t>(ng) * nmu, c64{0.0, 0.0});
        std::vector<int> g_to_act(ng, -1);
        for (int g = 0; g < ng; ++g) {
          const int i0 = wrap_mod(sp_g.miller[3 * g + 0], dims[0]);
          const int i1 = wrap_mod(sp_g.miller[3 * g + 1], dims[1]);
          const int i2 = wrap_mod(sp_g.miller[3 * g + 2], dims[2]);
          g_to_act[g] = isdf_st.isdf.fft_to_act[(i0 * dims[1] + i1) * dims[2] + i2];
        }
        for (int mu = 0; mu < nmu; ++mu) {
          const double ang = -(q_cart[0] * isdf_st.isdf.r_cart_mu[3 * mu + 0] +
                               q_cart[1] * isdf_st.isdf.r_cart_mu[3 * mu + 1] +
                               q_cart[2] * isdf_st.isdf.r_cart_mu[3 * mu + 2]);
          const c64 ph{std::cos(ang), std::sin(ang)};
          const c64* zsrc = isdf_st.isdf.zeta_g_act.data() + static_cast<std::size_t>(mu) * isdf_st.isdf.ng_act;
          c64* zdst = h_zq.data() + static_cast<std::size_t>(mu) * ng;
          for (int g = 0; g < ng; ++g) {
            const int ag = g_to_act[g];
            if (ag >= 0) zdst[g] = zsrc[ag] * ph;
          }
        }
        dev.upload(d_Zq, h_zq.data(), h_zq.size() * sizeof(c64));
      }

      struct KTransG {
        int kp = 0;
        std::vector<int> ns, ms;
        std::vector<double> df, de;
        std::vector<c64> h_head;  // [3 * nt] if do_hw
        std::vector<i32> sidx;    // [ng] FFT gather index if need_pi_g_from_fft
      };
      std::vector<KTransG> kts(nks);
      for (int sp = 0; sp < nspin; ++sp) {
        const int nocc = nocc_sp[sp];
        for (int k = 0; k < nk; ++k) {
          const int ks = sp * nk + k;
          auto& kt = kts[ks];
          kt.kp = kslot[shifted_code(kpos[k], kpos[qi], +1, mesh)];
          const int ksp = sp * nk + kt.kp;
          if (nocc > 0) {
            for (int n = opt.ncore; n < nb; ++n) {
              const double fn = (n < nocc) ? 1.0 : 0.0;
              const double en = eps_cur[static_cast<std::size_t>(ks) * nb + n];
              for (int m = opt.ncore; m < nb; ++m) {
                const double fm = (m < nocc) ? 1.0 : 0.0;
                const double df = fn - fm;
                const double de = eps_cur[static_cast<std::size_t>(ksp) * nb + m] - en;
                if (std::abs(df) > 1.0e-12 && std::abs(de) > 1.0e-9) {
                  kt.ns.push_back(n);
                  kt.ms.push_back(m);
                  kt.df.push_back(df);
                  kt.de.push_back(de);
                }
              }
            }
          }
          const int nt = static_cast<int>(kt.ns.size());
          if (do_hw && nt > 0) {
            kt.h_head.assign(static_cast<std::size_t>(3) * nt, c64{0.0, 0.0});
            for (int t = 0; t < nt; ++t) {
              if (std::abs(kt.de[t]) >= kDegTolGrad) {
                const double fac = head_scale / kt.de[t];
                for (int a = 0; a < 3; ++a) {
                  const c64 vnm = h_vel_cur[(static_cast<i64>(a) * nks + ks) * sf + static_cast<i64>(kt.ms[t]) * nb + kt.ns[t]];
                  kt.h_head[static_cast<std::size_t>(t) * 3 + a] = vnm * fac;
                }
              }
            }
          }
          if (need_pi_g_from_fft) {
            int fold[3];
            for (int d = 0; d < 3; ++d)
              fold[d] = static_cast<int>(std::llround(kfrac[kt.kp][d] - kfrac[k][d] - q_frac[d]));
            kt.sidx.resize(ng);
            for (int g = 0; g < ng; ++g) {
              const int i0 = wrap_mod(sp_g.miller[3 * g + 0] - fold[0], dims[0]);
              const int i1 = wrap_mod(sp_g.miller[3 * g + 1] - fold[1], dims[1]);
              const int i2 = wrap_mod(sp_g.miller[3 * g + 2] - fold[2], dims[2]);
              kt.sidx[g] = (i0 * dims[1] + i1) * dims[2] + i2;
            }
          }
        }
      }

      // Accumulate Pi_dyn_mu, W_dyn_mu (ISDF), Pi_dyn, W_dyn (G-space), H_dyn, H_stat
      std::vector<std::vector<c64>> h_Mg(need_pi_g_from_fft ? nks : 0);
      std::vector<std::vector<c64>> h_Mmu(need_pi_mu_q ? nks : 0);
      c64* d_Pi_dyn_mu = need_pi_mu_q ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * n_dyn * mm) : nullptr;
      c64* d_W_dyn_mu = need_w_mu_q ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * n_dyn * 3 * nmu) : nullptr;
      c64* d_Pi_dyn = need_pi_g_q ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * n_dyn * ngg) : nullptr;
      c64* d_W_dyn = need_w_g_q ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * n_dyn * 3 * ng) : nullptr;
      std::vector<std::array<std::array<double, 3>, 3>> H_dyn(static_cast<std::size_t>(nspin) * n_dyn);
      for (auto& m : H_dyn)
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) m[a][b] = 0.0;
      double H_stat[2][3][3] = {};

      for (int sp = 0; sp < nspin; ++sp) {
        c64* d_Pi_mu_sp = d_Pi_dyn_mu ? (d_Pi_dyn_mu + static_cast<i64>(sp) * n_dyn * mm) : nullptr;
        c64* d_W_mu_sp = d_W_dyn_mu ? (d_W_dyn_mu + static_cast<i64>(sp) * n_dyn * 3 * nmu) : nullptr;
        c64* d_Pi_g_sp = (need_pi_g_from_fft && d_Pi_dyn) ? (d_Pi_dyn + static_cast<i64>(sp) * n_dyn * ngg) : nullptr;
        c64* d_W_g_sp = (need_w_g_from_fft && d_W_dyn) ? (d_W_dyn + static_cast<i64>(sp) * n_dyn * 3 * ng) : nullptr;
        for (int k = 0; k < nk; ++k) {
          const int ks = sp * nk + k;
          const auto& kt = kts[ks];
          const int nt = static_cast<int>(kt.ns.size());
          if (nt == 0) continue;

          if (do_hw) {
            for (int t = 0; t < nt; ++t) {
              const double num = g_s * kt.df[t] * kt.de[t];
              if (num <= 0.0) continue;
              const double de2 = kt.de[t] * kt.de[t];
              const double wd0 = num / de2;
              for (int a = 0; a < 3; ++a) {
                const c64 ha = kt.h_head[3 * t + a];
                for (int b = 0; b < 3; ++b) {
                  const c64 hb = kt.h_head[3 * t + b];
                  H_stat[sp][a][b] += wd0 * (ha.re * hb.re + ha.im * hb.im);
                }
              }
              for (int iw = 0; iw < n_dyn; ++iw) {
                const double wd = num / (de2 + omegas[iw] * omegas[iw]);
                auto& Hm = H_dyn[static_cast<std::size_t>(sp) * n_dyn + iw];
                for (int a = 0; a < 3; ++a) {
                  const c64 ha = kt.h_head[3 * t + a];
                  for (int b = 0; b < 3; ++b) {
                    const c64 hb = kt.h_head[3 * t + b];
                    Hm[a][b] += wd * (ha.re * hb.re + ha.im * hb.im);
                  }
                }
              }
            }
          }

          if (!need_pi_mu_q && !need_pi_g_from_fft) continue;
          ArenaScope ksc(ar);
          std::vector<double> h_wd(static_cast<std::size_t>(n_dyn) * nt);
          for (int iw = 0; iw < n_dyn; ++iw) {
            const double w2 = omegas[iw] * omegas[iw];
            for (int t = 0; t < nt; ++t) {
              const double num = g_s * kt.df[t] * kt.de[t];
              h_wd[static_cast<std::size_t>(iw) * nt + t] = (num > 0.0) ? (num * inv_vol_nk / (kt.de[t] * kt.de[t] + w2)) : 0.0;
            }
          }
          double* d_wd = ar.alloc<double>(static_cast<i64>(n_dyn) * nt);
          dev.upload(d_wd, h_wd.data(), h_wd.size() * sizeof(double));
          c64* d_hd = do_hw ? ar.alloc<c64>(3LL * nt) : nullptr;
          c64* d_hsc = do_hw ? ar.alloc<c64>(3LL * nt) : nullptr;
          if (do_hw) dev.upload(d_hd, kt.h_head.data(), kt.h_head.size() * sizeof(c64));
          const double hw_rat = sqrt_inv_vol_nk / inv_vol_nk;

          if (need_pi_mu_q) {
            ArenaScope msc(ar);
            c64* d_Mmu = ar.alloc<c64>(nmu64 * nt);
            i32* d_ns = ar.alloc<i32>(nt);
            i32* d_ms = ar.alloc<i32>(nt);
            dev.upload(d_ns, kt.ns.data(), kt.ns.size() * sizeof(i32));
            dev.upload(d_ms, kt.ms.data(), kt.ms.size() * sizeof(i32));
            const c64* phiL = d_phi_cur_mu + static_cast<i64>(ks) * nmu * nb;
            const c64* phiR = d_phi_cur_mu + static_cast<i64>(sp * nk + kt.kp) * nmu * nb;
            parallel_for(dev, nmu64 * nt, [=] __device__(i64 idx) {
              const i64 mu = idx % nmu64, t = idx / nmu64;
              d_Mmu[idx] = conj_mul(phiL[mu + static_cast<i64>(d_ns[t]) * nmu64],
                                    phiR[mu + static_cast<i64>(d_ms[t]) * nmu64]);
            });
            h_Mmu[ks].resize(static_cast<std::size_t>(nmu) * nt);
            dev.download(h_Mmu[ks].data(), d_Mmu, h_Mmu[ks].size() * sizeof(c64));
            c64* d_Msc = ar.alloc<c64>(nmu64 * nt);
            for (int iw = 0; iw < n_dyn; ++iw) {
              const double* dw = d_wd + static_cast<i64>(iw) * nt;
              parallel_for(dev, nmu64 * nt, [=] __device__(i64 idx) { d_Msc[idx] = d_Mmu[idx] * dw[idx / nmu64]; });
              gemm_batched(dev, 'N', 'C', nmu, nmu, nt, c64{1.0, 0.0},
                           d_Msc, nmu, 0, d_Mmu, nmu, 0, c64{1.0, 0.0}, d_Pi_mu_sp + static_cast<i64>(iw) * mm, nmu, 0, 1);
              if (need_w_mu_q) {
                parallel_for(dev, 3LL * nt, [=] __device__(i64 idx) { d_hsc[idx] = d_hd[idx] * (dw[idx / 3] * hw_rat); });
                gemm_batched(dev, 'N', 'C', 3, nmu, nt, c64{1.0, 0.0},
                             d_hsc, 3, 0, d_Mmu, nmu, 0, c64{1.0, 0.0}, d_W_mu_sp + static_cast<i64>(iw) * 3 * nmu, 3, 0, 1);
              }
            }
          }

          if (need_pi_g_from_fft) {
            ArenaScope gsc(ar);
            c64* d_Mg = ar.alloc<c64>(n64 * nt);
            i32* d_sidx = ar.alloc<i32>(ng);
            dev.upload(d_sidx, kt.sidx.data(), kt.sidx.size() * sizeof(i32));
            const int bmax = std::max(1, wf.batch());
            c64* box = wf.buffer();
            const double inv_nf = 1.0 / static_cast<double>(nfft);
            i32* d_nc = ar.alloc<i32>(bmax);
            i32* d_mc = ar.alloc<i32>(bmax);
            const c64* uL = d_u_cur_all + static_cast<i64>(ks) * nb * nfft;
            const c64* uR = d_u_cur_all + static_cast<i64>(sp * nk + kt.kp) * nb * nfft;
            for (int t0 = 0; t0 < nt; t0 += bmax) {
              const int cnt = std::min(bmax, nt - t0);
              dev.upload(d_nc, kt.ns.data() + t0, static_cast<std::size_t>(cnt) * sizeof(i32));
              dev.upload(d_mc, kt.ms.data() + t0, static_cast<std::size_t>(cnt) * sizeof(i32));
              parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 idx) {
                const i64 j = idx / nfft, r = idx - j * nfft;
                box[idx] = conj_mul(uL[r + static_cast<i64>(d_nc[j]) * nfft],
                                    uR[r + static_cast<i64>(d_mc[j]) * nfft]);
              });
              wf.fft().forward(box, cnt);
              c64* dst = d_Mg + static_cast<i64>(t0) * ng;
              parallel_for(dev, n64 * cnt, [=] __device__(i64 idx) {
                dst[idx] = box[(idx / n64) * nfft + d_sidx[idx % n64]] * inv_nf;
              });
            }
            h_Mg[ks].resize(static_cast<std::size_t>(ng) * nt);
            dev.download(h_Mg[ks].data(), d_Mg, h_Mg[ks].size() * sizeof(c64));
            c64* d_Msc = ar.alloc<c64>(n64 * nt);
            for (int iw = 0; iw < n_dyn; ++iw) {
              const double* dw = d_wd + static_cast<i64>(iw) * nt;
              parallel_for(dev, n64 * nt, [=] __device__(i64 idx) { d_Msc[idx] = d_Mg[idx] * dw[idx / n64]; });
              gemm_batched(dev, 'N', 'C', ng, ng, nt, c64{1.0, 0.0},
                           d_Msc, ng, 0, d_Mg, ng, 0, c64{1.0, 0.0}, d_Pi_g_sp + static_cast<i64>(iw) * ngg, ng, 0, 1);
              if (need_w_g_from_fft) {
                parallel_for(dev, 3LL * nt, [=] __device__(i64 idx) { d_hsc[idx] = d_hd[idx] * (dw[idx / 3] * hw_rat); });
                gemm_batched(dev, 'N', 'C', 3, ng, nt, c64{1.0, 0.0},
                             d_hsc, 3, 0, d_Mg, ng, 0, c64{1.0, 0.0}, d_W_g_sp + static_cast<i64>(iw) * 3 * ng, 3, 0, 1);
              }
            }
          }
        }
      }
      if (d_Pi_dyn_mu) sym_herm(dev, d_Pi_dyn_mu, nmu, nspin * n_dyn);

      // Project ISDF Pi_dyn_mu -> Pi_dyn and W_dyn_mu -> W_dyn BEFORE q=0 z0 projection!
      if (need_pi_g_from_isdf && d_Zq && d_Pi_dyn_mu && d_Pi_dyn) {
        ArenaScope psc(ar);
        c64* d_tmp = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
        for (int sp = 0; sp < nspin; ++sp) {
          for (int iw = 0; iw < n_dyn; ++iw) {
            const i64 si = static_cast<i64>(sp) * n_dyn + iw;
            gemm_batched(dev, 'N', 'N', ng, nmu, nmu, c64{1.0, 0.0},
                         d_Zq, ng, 0, d_Pi_dyn_mu + si * mm, nmu, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
            gemm_batched(dev, 'N', 'C', ng, ng, nmu, c64{1.0, 0.0},
                         d_tmp, ng, 0, d_Zq, ng, 0, c64{0.0, 0.0}, d_Pi_dyn + si * ngg, ng, 0, 1);
            if (need_w_mu_q && d_W_dyn && d_W_dyn_mu) {
              gemm_batched(dev, 'N', 'C', 3, ng, nmu, c64{1.0, 0.0},
                           d_W_dyn_mu + si * 3 * nmu, 3, 0, d_Zq, ng, 0, c64{0.0, 0.0}, d_W_dyn + si * 3 * ng, 3, 0, 1);
            }
          }
        }
      }
      if (d_Pi_dyn) sym_herm(dev, d_Pi_dyn, ng, nspin * n_dyn);

      // Build G-space kernel matrices V, W_iso, F_pgg, F_ueg, K1 / (Kuu, Kud, Kdd), K_ch_sq (only when need_pi_g_q)
      double* d_vlr = need_pi_g_q ? ar.alloc<double>(ng) : nullptr;
      c64* d_V = need_pi_g_q ? ar.alloc_zero<c64>(ngg) : nullptr;
      c64* d_V_sq = need_pi_g_q ? ar.alloc_zero<c64>(ngg) : nullptr;
      c64* d_W_iso[2] = {nullptr, nullptr};
      c64* d_Fpgg[2] = {nullptr, nullptr};
      c64* d_K1 = (need_pi_g_q && need_iso_ueg_dyn && nspin == 1) ? ar.alloc<c64>(ngg) : nullptr;
      c64* d_Kuu = (need_pi_g_q && need_iso_ueg_dyn && nspin == 2) ? ar.alloc<c64>(ngg) : nullptr;
      c64* d_Kud = (need_pi_g_q && need_iso_ueg_dyn && nspin == 2) ? ar.alloc<c64>(ngg) : nullptr;
      c64* d_Kdd = (need_pi_g_q && need_iso_ueg_dyn && nspin == 2) ? ar.alloc<c64>(ngg) : nullptr;
      c64* d_Kch_eigU = (need_pi_g_q && need_iso_ueg_dyn && do_hw) ? ar.alloc<c64>(ngg) : nullptr;
      double* d_Kch_ev = (need_pi_g_q && need_iso_ueg_dyn && do_hw) ? ar.alloc<double>(ng) : nullptr;
      c64* d_K_ch_sq = (need_pi_g_q && need_iso_ueg_dyn && do_hw) ? ar.alloc<c64>(ngg) : nullptr;
      double hu_stat = 0.0, hd_stat = 0.0, ht_stat = 0.0, wuf_stat = 0.0, wdf_stat = 0.0;

      if (need_pi_g_q) {
        dev.upload(d_vlr, sp_g.v_lr.data(), static_cast<std::size_t>(ng) * sizeof(double));
        parallel_for(dev, n64, [=] __device__(i64 g) {
          d_V[g + g * n64] = c64{d_vlr[g], 0.0};
          d_V_sq[g + g * n64] = c64{sqrt(d_vlr[g]), 0.0};
        });
        if (need_iso_ueg_dyn) {
          for (int sp = 0; sp < nspin; ++sp) {
            d_W_iso[sp] = ar.alloc<c64>(ngg);
            d_Fpgg[sp] = ar.alloc<c64>(ngg);
          }
          ArenaScope ksc(ar);
          i32* d_mil = ar.alloc<i32>(3LL * ng);
          dev.upload(d_mil, sp_g.miller.data(), sp_g.miller.size() * sizeof(i32));
          c64* d_Fueg = ar.alloc<c64>(ngg);
          c64* d_Wsc = ar.alloc<c64>(ngg);
          if (opt.lr_mode == 2) build_field_toeplitz_g(dev, wf.fft(), d_f_ueg, d_mil, ng, d_Fueg);
          else dev.zero(d_Fueg, static_cast<std::size_t>(ngg) * sizeof(c64));
          for (int sp = 0; sp < nspin; ++sp) {
            build_field_toeplitz_g(dev, wf.fft(), d_w_pgg + static_cast<i64>(sp) * nfft, d_mil, ng, d_W_iso[sp]);
            c64* wi = d_W_iso[sp];
            parallel_for(dev, ngg, [=] __device__(i64 idx) { d_Wsc[idx] = wi[idx] * (-d_vlr[idx / n64]); });
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Wsc, ng, 0, wi, ng, 0, c64{0.0, 0.0}, d_Fpgg[sp], ng, 0, 1);
            sym_herm(dev, d_Fpgg[sp], ng, 1);
          }
          if (nspin == 1) {
            c64* fp0 = d_Fpgg[0];
            parallel_for(dev, ngg, [=] __device__(i64 i) { d_K1[i] = d_V[i] + fp0[i] * 0.5 + d_Fueg[i]; });
            sym_herm(dev, d_K1, ng, 1);
            if (do_hw) dev.copy(d_Kch_eigU, d_K1, static_cast<std::size_t>(ngg) * sizeof(c64));
          } else {
            c64* fp0 = d_Fpgg[0];
            c64* fp1 = d_Fpgg[1];
            parallel_for(dev, ngg, [=] __device__(i64 i) {
              const c64 base = d_V[i] + d_Fueg[i];
              d_Kud[i] = base;
              d_Kuu[i] = base + fp0[i];
              d_Kdd[i] = base + fp1[i];
            });
            sym_herm(dev, d_Kud, ng, 1);
            sym_herm(dev, d_Kuu, ng, 1);
            sym_herm(dev, d_Kdd, ng, 1);
            if (do_hw) {
              hu_stat = std::max(0.0, H_stat[0][0][0] + H_stat[0][1][1] + H_stat[0][2][2]);
              hd_stat = std::max(0.0, H_stat[1][0][0] + H_stat[1][1][1] + H_stat[1][2][2]);
              ht_stat = hu_stat + hd_stat;
              wuf_stat = (ht_stat > 1.0e-25) ? ((hu_stat * hu_stat) / (ht_stat * ht_stat)) : 0.0;
              wdf_stat = (ht_stat > 1.0e-25) ? ((hd_stat * hd_stat) / (ht_stat * ht_stat)) : 0.0;
              const double wuf = wuf_stat, wdf = wdf_stat;
              parallel_for(dev, ngg, [=] __device__(i64 i) {
                d_Kch_eigU[i] = d_V[i] + d_Fueg[i] + fp0[i] * wuf + fp1[i] * wdf;
              });
              sym_herm(dev, d_Kch_eigU, ng, 1);
            }
          }
          if (do_hw) {
            psd_sqrt_herm_g(dev, ng, d_Kch_eigU, d_Kch_eigU, d_Kch_ev, d_K_ch_sq, 1.0e-13);
          }
        }
      }

      // Adjoint accumulators for this q-point
      c64* d_bar_Pi_dyn = need_pi_g_q ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * n_dyn * ngg) : nullptr;
      c64* d_bar_W_dyn = need_w_g_q ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * n_dyn * 3 * ng) : nullptr;
      c64* d_bar_Pi_dyn_mu = need_pi_mu_q ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * n_dyn * mm) : nullptr;
      c64* d_bar_W_dyn_mu = need_w_mu_q ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * n_dyn * 3 * nmu) : nullptr;
      double* d_bar_V_diag = need_pi_g_q ? ar.alloc_zero<double>(ng) : nullptr;
      c64* d_bar_K1 = (need_pi_g_q && need_iso_ueg_dyn && nspin == 1) ? ar.alloc_zero<c64>(ngg) : nullptr;
      c64* d_bar_Kuu = (need_pi_g_q && need_iso_ueg_dyn && nspin == 2) ? ar.alloc_zero<c64>(ngg) : nullptr;
      c64* d_bar_Kud = (need_pi_g_q && need_iso_ueg_dyn && nspin == 2) ? ar.alloc_zero<c64>(ngg) : nullptr;
      c64* d_bar_Kdd = (need_pi_g_q && need_iso_ueg_dyn && nspin == 2) ? ar.alloc_zero<c64>(ngg) : nullptr;
      c64* d_bar_Kch_sq = (need_pi_g_q && need_iso_ueg_dyn && do_hw) ? ar.alloc_zero<c64>(ngg) : nullptr;
      std::vector<std::array<std::array<double, 3>, 3>> bar_H_dyn(static_cast<std::size_t>(nspin) * n_dyn);
      for (auto& m : bar_H_dyn)
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) m[a][b] = 0.0;
      double bar_H_stat[2][3][3] = {};

      c64* d_Pi_tot_buf = (need_pi_g_q && nspin == 2) ? ar.alloc<c64>(ngg) : nullptr;
      c64* d_bPi_tot_buf = (need_pi_g_q && nspin == 2) ? ar.alloc<c64>(ngg) : nullptr;
      c64* d_W_tot_buf = (need_w_g_q && nspin == 2) ? ar.alloc<c64>(3LL * ng) : nullptr;
      c64* d_bW_tot_buf = (need_w_g_q && nspin == 2) ? ar.alloc<c64>(3LL * ng) : nullptr;

      // Per-frequency G-space body (when lr_mode != 1) + q->0 head/wings (for ALL lr_mode in {0, 1, 2, 3}!)
      for (int iw = 0; iw < n_dyn; ++iw) {
        const double w_fac = q_weight * w_omegas[iw];
        const c64* d_Pi_u = d_Pi_dyn ? (d_Pi_dyn + static_cast<i64>(iw) * ngg) : nullptr;
        const c64* d_Pi_d = (d_Pi_dyn && nspin == 2) ? (d_Pi_dyn + static_cast<i64>(n_dyn + iw) * ngg) : nullptr;
        c64* d_bPi_u = d_bar_Pi_dyn ? (d_bar_Pi_dyn + static_cast<i64>(iw) * ngg) : nullptr;
        c64* d_bPi_d = (d_bar_Pi_dyn && nspin == 2) ? (d_bar_Pi_dyn + static_cast<i64>(n_dyn + iw) * ngg) : nullptr;

        const c64* d_Pi_tot_w = d_Pi_u;
        c64* d_bPi_tot_w = d_bPi_u;
        if (need_pi_g_q && nspin == 2) {
          parallel_for(dev, ngg, [=] __device__(i64 i) { d_Pi_tot_buf[i] = d_Pi_u[i] + d_Pi_d[i]; });
          dev.zero(d_bPi_tot_buf, static_cast<std::size_t>(ngg) * sizeof(c64));
          d_Pi_tot_w = d_Pi_tot_buf;
          d_bPi_tot_w = d_bPi_tot_buf;
        }

        if (need_pi_g_q && opt.lr_mode != 1) {
          if (opt.lr_mode == 0) {
            (void)drpa_body_forward_and_pullback(dev, ng, w_fac, d_Pi_tot_w, d_vlr, d_bPi_tot_w, d_bar_V_diag);
          } else if (nspin == 1) {
            (void)dyson_body_rks_forward_and_pullback(dev, ng, w_fac, d_Pi_u, d_vlr, d_V, d_K1,
                                                      d_bPi_u, d_bar_V_diag, d_bar_K1);
          } else {
            (void)dyson_body_uks_forward_and_pullback(dev, ng, w_fac, d_Pi_u, d_Pi_d, d_V,
                                                      d_Kuu, d_Kud, d_Kdd,
                                                      d_bPi_u, d_bPi_d, d_bar_V_diag, nullptr,
                                                      d_bar_Kuu, d_bar_Kud, d_bar_Kdd);
          }
        }

        // Exact q -> 0 optical head & local-field wings pullback (ALL lr_mode in {0, 1, 2, 3}!)
        if (do_hw) {
          ArenaScope hwsc(ar);
          double H_w[3][3] = {};
          for (int sp = 0; sp < nspin; ++sp) {
            const auto& Hm = H_dyn[static_cast<std::size_t>(sp) * n_dyn + iw];
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) H_w[a][b] += Hm[a][b];
          }
          for (int a = 0; a < 3; ++a)
            for (int b = a + 1; b < 3; ++b) H_w[a][b] = H_w[b][a] = 0.5 * (H_w[a][b] + H_w[b][a]);

          const c64* d_W_u = d_W_dyn ? (d_W_dyn + static_cast<i64>(iw) * 3 * ng) : nullptr;
          const c64* d_W_d = (d_W_dyn && nspin == 2) ? (d_W_dyn + static_cast<i64>(n_dyn + iw) * 3 * ng) : nullptr;
          c64* d_bW_u = d_bar_W_dyn ? (d_bar_W_dyn + static_cast<i64>(iw) * 3 * ng) : nullptr;
          c64* d_bW_d = (d_bar_W_dyn && nspin == 2) ? (d_bar_W_dyn + static_cast<i64>(n_dyn + iw) * 3 * ng) : nullptr;

          const c64* d_W_w = d_W_u;
          c64* d_bW_w = d_bW_u;
          if (need_w_g_q && nspin == 2) {
            parallel_for(dev, 3LL * ng, [=] __device__(i64 i) { d_W_tot_buf[i] = d_W_u[i] + d_W_d[i]; });
            dev.zero(d_bW_tot_buf, static_cast<std::size_t>(3 * ng) * sizeof(c64));
            d_W_w = d_W_tot_buf;
            d_bW_w = d_bW_tot_buf;
          }

          auto schur_fwd = [&](const c64* d_S_mat, const c64* d_W_in, double w_scale,
                               double L_out[3][3], c64* d_Y_out) {
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) L_out[a][b] = 0.0;
            if (ng == 0 || !d_W_in || !d_S_mat) return;
            ArenaScope ssc(ar);
            c64* d_tmp = ar.alloc<c64>(ngg);
            c64* d_M = ar.alloc<c64>(ngg);
            c64* d_WS = ar.alloc<c64>(3LL * ng);
            double* d_ev = ar.alloc<double>(ng);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_S_mat, ng, 0, d_Pi_tot_w, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_S_mat, ng, 0, c64{0.0, 0.0}, d_M, ng, 0, 1);
            parallel_for(dev, n64, [=] __device__(i64 g) { d_M[g + g * n64].re += 1.0; });
            sym_herm(dev, d_M, ng, 1);
            heev_batched(dev, d_M, ng, d_ev, 1, false);
            gemm_batched(dev, 'N', 'N', 3, ng, ng, c64{w_scale, 0.0}, d_W_in, 3, 0, d_S_mat, ng, 0, c64{0.0, 0.0}, d_WS, 3, 0, 1);
            c64* d_T = ar.alloc<c64>(3LL * ng);
            c64* d_Tinv = ar.alloc<c64>(3LL * ng);
            gemm_batched(dev, 'N', 'N', 3, ng, ng, c64{1.0, 0.0}, d_WS, 3, 0, d_M, ng, 0, c64{0.0, 0.0}, d_T, 3, 0, 1);
            parallel_for(dev, 3LL * ng, [=] __device__(i64 i) {
              d_Tinv[i] = d_T[i] * (1.0 / fmax(d_ev[i / 3], 1.0e-12));
            });
            c64* d_L = ar.alloc<c64>(9);
            gemm_batched(dev, 'N', 'C', 3, 3, ng, c64{1.0, 0.0}, d_Tinv, 3, 0, d_T, 3, 0, c64{0.0, 0.0}, d_L, 3, 0, 1);
            c64 h_L[9];
            dev.download(h_L, d_L, 9 * sizeof(c64));
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) L_out[a][b] = 0.5 * (h_L[a + 3 * b].re + h_L[b + 3 * a].re);
            gemm_batched(dev, 'N', 'C', ng, 3, ng, c64{1.0, 0.0}, d_M, ng, 0, d_Tinv, 3, 0, c64{0.0, 0.0}, d_Y_out, ng, 0, 1);
          };

          double L_rpa[3][3] = {}, L_px[3][3] = {};
          c64* d_Y_rpa = need_w_g_q ? ar.alloc<c64>(3LL * ng) : nullptr;
          c64* d_Y_px = (need_w_g_q && need_iso_ueg_dyn) ? ar.alloc<c64>(3LL * ng) : nullptr;
          schur_fwd(d_V_sq, d_W_w, 1.0, L_rpa, d_Y_rpa);
          double A_rpa[3][3];
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) A_rpa[a][b] = H_w[a][b] - L_rpa[a][b];

          double h_fac = 1.0, h_fac_raw = 1.0;
          double tru_w = 0.0, trd_w = 0.0, trt_w = 0.0, puu_w = 0.0, pdd_w = 0.0;
          double A_dys[3][3];
          if (opt.lr_mode == 0) {
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) A_dys[a][b] = A_rpa[a][b];
          } else if (opt.lr_mode == 1) {
            if (nspin == 1) {
              h_fac_raw = 1.0 - 0.5 * gx_means[0];
            } else {
              const auto& Hu = H_dyn[iw];
              const auto& Hd = H_dyn[static_cast<std::size_t>(n_dyn) + iw];
              tru_w = std::max(0.0, Hu[0][0] + Hu[1][1] + Hu[2][2]);
              trd_w = std::max(0.0, Hd[0][0] + Hd[1][1] + Hd[2][2]);
              trt_w = tru_w + trd_w;
              if (trt_w > 1.0e-25) {
                puu_w = (tru_w * tru_w) / (trt_w * trt_w);
                pdd_w = (trd_w * trd_w) / (trt_w * trt_w);
                h_fac_raw = 1.0 - puu_w * gx_means[0] - pdd_w * gx_means[1];
              }
            }
            h_fac = std::max(0.0, h_fac_raw);
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) A_dys[a][b] = h_fac * A_rpa[a][b];
          } else {
            if (nspin == 1) {
              h_fac_raw = 1.0 - 0.5 * iso_st.w_pgg_mean[0] * iso_st.w_pgg_mean[0];
            } else {
              const auto& Hu = H_dyn[iw];
              const auto& Hd = H_dyn[static_cast<std::size_t>(n_dyn) + iw];
              tru_w = std::max(0.0, Hu[0][0] + Hu[1][1] + Hu[2][2]);
              trd_w = std::max(0.0, Hd[0][0] + Hd[1][1] + Hd[2][2]);
              trt_w = tru_w + trd_w;
              if (trt_w > 1.0e-25) {
                puu_w = (tru_w * tru_w) / (trt_w * trt_w);
                pdd_w = (trd_w * trd_w) / (trt_w * trt_w);
                h_fac_raw = 1.0 - puu_w * iso_st.w_pgg_mean[0] * iso_st.w_pgg_mean[0] -
                            pdd_w * iso_st.w_pgg_mean[1] * iso_st.w_pgg_mean[1];
              }
            }
            h_fac = std::max(0.0, h_fac_raw);
            schur_fwd(d_K_ch_sq, d_W_w, std::sqrt(h_fac), L_px, d_Y_px);
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) A_dys[a][b] = h_fac * H_w[a][b] - L_px[a][b];
          }

          double bH[3][3] = {}, bAr[3][3] = {}, bAd[3][3] = {};
          for (const auto& dir : kLebedev26G) {
            const double qv[3] = {dir.x, dir.y, dir.z};
            auto qf = [&](const double M[3][3]) {
              double v = 0.0;
              for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) v += qv[a] * M[a][b] * qv[b];
              return std::max(0.0, v);
            };
            const double xH = qf(H_w), xAr = qf(A_rpa), xAd = qf(A_dys);
            double gxH = 0.0, gxAr = 0.0, gxAd = 0.0;
            if (opt.lr_mode == 0) {
              gxAr = w_fac * dir.w * ((xAr > 0.0) ? (1.0 / (1.0 + xAr)) : 1.0);
              gxH = -w_fac * dir.w;
            } else {
              const double alpha = (xAr > 1.0e-12) ? std::min(1.0, xAd / xAr) : 0.0;
              const double diff_h = std::max(0.0, xH - xAr);
              gxAr = -w_fac * dir.w * dyson_f_pos_g(xAd);
              gxAd = -w_fac * dir.w * xAr * dyson_df_pos_g(xAd);
              if (xH > xAr) {
                gxH += -w_fac * dir.w * alpha;
                gxAr += +w_fac * dir.w * alpha;
                if (xAr > 1.0e-12 && xAd < xAr) {
                  gxAd += -w_fac * dir.w * diff_h / xAr;
                  gxAr += +w_fac * dir.w * diff_h * xAd / (xAr * xAr);
                }
              }
            }
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) {
                const double qq = qv[a] * qv[b];
                bH[a][b] += gxH * qq;
                bAr[a][b] += gxAr * qq;
                bAd[a][b] += gxAd * qq;
              }
          }

          auto schur_bwd = [&](const double bar_L[3][3], const c64* d_S_mat, const c64* d_W_in,
                               double w_scale, const c64* d_Y, bool is_diag_V, c64* d_bar_S_out) {
            if (ng == 0 || !d_W_in || !d_Y || !d_S_mat) return;
            ArenaScope ssc(ar);
            c64 h_bL[9];
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) h_bL[a + 3 * b] = c64{bar_L[a][b], 0.0};
            c64* d_bL = ar.alloc<c64>(9);
            dev.upload(d_bL, h_bL, 9 * sizeof(c64));

            c64* d_bWS = ar.alloc<c64>(3LL * ng);
            gemm_batched(dev, 'N', 'C', 3, ng, 3, c64{1.0, 0.0}, d_bL, 3, 0, d_Y, ng, 0, c64{0.0, 0.0}, d_bWS, 3, 0, 1);
            gemm_batched(dev, 'N', 'N', 3, ng, ng, c64{w_scale, 0.0}, d_bWS, 3, 0, d_S_mat, ng, 0, c64{1.0, 0.0}, d_bW_w, 3, 0, 1);

            c64* d_YbL = ar.alloc<c64>(3LL * ng);
            c64* d_bM = ar.alloc<c64>(ngg);
            gemm_batched(dev, 'N', 'N', ng, 3, 3, c64{-1.0, 0.0}, d_Y, ng, 0, d_bL, 3, 0, c64{0.0, 0.0}, d_YbL, ng, 0, 1);
            gemm_batched(dev, 'N', 'C', ng, ng, 3, c64{1.0, 0.0}, d_YbL, ng, 0, d_Y, ng, 0, c64{0.0, 0.0}, d_bM, ng, 0, 1);
            sym_herm(dev, d_bM, ng, 1);

            c64* d_tmp = ar.alloc<c64>(ngg);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_S_mat, ng, 0, d_bM, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_S_mat, ng, 0, c64{1.0, 0.0}, d_bPi_tot_w, ng, 0, 1);

            c64* d_bS = ar.alloc<c64>(ngg);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_bM, ng, 0, d_S_mat, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Pi_tot_w, ng, 0, c64{0.0, 0.0}, d_bS, ng, 0, 1);
            gemm_batched(dev, 'C', 'N', ng, ng, 3, c64{w_scale, 0.0}, d_W_in, 3, 0, d_bWS, 3, 0, c64{1.0, 0.0}, d_bS, ng, 0, 1);
            if (is_diag_V) {
              parallel_for(dev, n64, [=] __device__(i64 g) {
                d_bar_V_diag[g] += d_bS[g + g * n64].re / sqrt(d_vlr[g]);
              });
            } else if (d_bar_S_out) {
              parallel_for(dev, ngg, [=] __device__(i64 idx) {
                const i64 r = idx % n64, c = idx / n64;
                d_bar_S_out[idx] += d_bS[idx] + conj(d_bS[c + r * n64]);
              });
            }
          };

          double bar_tru_w = 0.0, bar_trd_w = 0.0;
          if (opt.lr_mode == 1) {
            double bar_hf = 0.0;
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) {
                bAr[a][b] += h_fac * bAd[a][b];
                bar_hf += bAd[a][b] * A_rpa[a][b];
              }
            if (h_fac_raw > 0.0) {
              if (nspin == 1) {
                bar_gx_means[0] -= 0.5 * bar_hf;
              } else if (trt_w > 1.0e-25) {
                bar_gx_means[0] -= bar_hf * puu_w;
                bar_gx_means[1] -= bar_hf * pdd_w;
                const double bar_puu = -bar_hf * gx_means[0];
                const double bar_pdd = -bar_hf * gx_means[1];
                const double inv_t3 = 1.0 / (trt_w * trt_w * trt_w);
                bar_tru_w = (2.0 * tru_w * trd_w * bar_puu - 2.0 * trd_w * trd_w * bar_pdd) * inv_t3;
                bar_trd_w = (-2.0 * tru_w * tru_w * bar_puu + 2.0 * tru_w * trd_w * bar_pdd) * inv_t3;
              }
            }
          }

          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) bH[a][b] += bAr[a][b];
          double bLr[3][3];
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) bLr[a][b] = -bAr[a][b];
          schur_bwd(bLr, d_V_sq, d_W_w, 1.0, d_Y_rpa, /*is_diag_V=*/true, nullptr);

          if (need_iso_ueg_dyn) {
            double bar_hf = 0.0;
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) {
                bH[a][b] += h_fac * bAd[a][b];
                bar_hf += bAd[a][b] * H_w[a][b];
                if (h_fac > 0.0) bar_hf -= bAd[a][b] * (L_px[a][b] / h_fac);
              }
            if (h_fac_raw > 0.0) {
              if (nspin == 1) {
                bar_w_pgg_mean[0] -= bar_hf * iso_st.w_pgg_mean[0];
              } else if (trt_w > 1.0e-25) {
                const double w0 = iso_st.w_pgg_mean[0], w1 = iso_st.w_pgg_mean[1];
                bar_w_pgg_mean[0] -= bar_hf * 2.0 * puu_w * w0;
                bar_w_pgg_mean[1] -= bar_hf * 2.0 * pdd_w * w1;
                const double bar_puu = -bar_hf * w0 * w0;
                const double bar_pdd = -bar_hf * w1 * w1;
                const double inv_t3 = 1.0 / (trt_w * trt_w * trt_w);
                bar_tru_w = (2.0 * tru_w * trd_w * bar_puu - 2.0 * trd_w * trd_w * bar_pdd) * inv_t3;
                bar_trd_w = (-2.0 * tru_w * tru_w * bar_puu + 2.0 * tru_w * trd_w * bar_pdd) * inv_t3;
              }
            }
            double bLp[3][3];
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) bLp[a][b] = -bAd[a][b];
            schur_bwd(bLp, d_K_ch_sq, d_W_w, std::sqrt(h_fac), d_Y_px, /*is_diag_V=*/false, d_bar_Kch_sq);
          }

          for (int sp = 0; sp < nspin; ++sp) {
            auto& bHm = bar_H_dyn[static_cast<std::size_t>(sp) * n_dyn + iw];
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) bHm[a][b] = 0.5 * (bH[a][b] + bH[b][a]);
          }
          if (nspin == 2 && (need_iso_ueg_dyn || opt.lr_mode == 1)) {
            const auto& Hu = H_dyn[iw];
            const auto& Hd = H_dyn[static_cast<std::size_t>(n_dyn) + iw];
            if (Hu[0][0] + Hu[1][1] + Hu[2][2] > 0.0) {
              for (int a = 0; a < 3; ++a) bar_H_dyn[iw][a][a] += bar_tru_w;
            }
            if (Hd[0][0] + Hd[1][1] + Hd[2][2] > 0.0) {
              for (int a = 0; a < 3; ++a) bar_H_dyn[static_cast<std::size_t>(n_dyn) + iw][a][a] += bar_trd_w;
            }
          }
          if (need_w_g_q && nspin == 2) {
            parallel_for(dev, 3LL * ng, [=] __device__(i64 i) {
              d_bW_u[i] += d_bW_tot_buf[i];
              d_bW_d[i] += d_bW_tot_buf[i];
            });
          }
        }

        if (need_pi_g_q && nspin == 2) {
          parallel_for(dev, ngg, [=] __device__(i64 i) {
            d_bPi_u[i] += d_bPi_tot_buf[i];
            d_bPi_d[i] += d_bPi_tot_buf[i];
          });
        }
      }

      // Symmetrize d_bar_Pi_dyn & pull d_bar_Kch_sq / G-space Iso-PGG+UEG kernel adjoints
      if (d_bar_Pi_dyn) sym_herm(dev, d_bar_Pi_dyn, ng, nspin * n_dyn);
      c64* d_bar_Kch_raw = (need_pi_g_q && need_iso_ueg_dyn && do_hw && nspin == 2) ? ar.alloc_zero<c64>(ngg) : nullptr;
      if (d_bar_Kch_sq && d_Kch_eigU) {
        c64* dst_kch = (nspin == 1) ? d_bar_K1 : d_bar_Kch_raw;
        pullback_psd_sqrt_herm_g(dev, ng, d_Kch_eigU, d_Kch_ev, 1.0e-13, d_bar_Kch_sq, dst_kch);
      }

      if (need_pi_g_q && need_iso_ueg_dyn) {
        ArenaScope ksc(ar);
        auto pullback_fpgg = [&](const c64* d_bFpgg, const c64* d_Wi, double* d_bwp_s) {
          ArenaScope fsc(ar);
          c64* d_tmp = ar.alloc<c64>(ngg);
          c64* d_bw = ar.alloc<c64>(ngg);
          gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_bFpgg, ng, 0, d_Wi, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
          gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{-1.0, 0.0}, d_Wi, ng, 0, d_tmp, ng, 0, c64{0.0, 0.0}, d_bw, ng, 0, 1);
          parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_bw[g + g * n64].re; });
          parallel_for(dev, ngg, [=] __device__(i64 idx) { d_tmp[idx] = d_tmp[idx] * (-d_vlr[idx / n64]); });
          parallel_for(dev, ngg, [=] __device__(i64 idx) {
            const i64 r = idx % n64, c = idx / n64;
            d_bw[idx] = d_tmp[idx] + conj(d_tmp[c + r * n64]);
          });
          pullback_field_toeplitz_g(dev, wf.fft(), d_bw, sp_g.miller, ng, d_bwp_s);
        };

        if (nspin == 1 && d_bar_K1) {
          sym_herm(dev, d_bar_K1, ng, 1);
          parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_bar_K1[g + g * n64].re; });
          if (opt.lr_mode == 2) pullback_field_toeplitz_g(dev, wf.fft(), d_bar_K1, sp_g.miller, ng, d_bar_fueg);
          c64* d_bFp0 = ar.alloc<c64>(ngg);
          parallel_for(dev, ngg, [=] __device__(i64 i) { d_bFp0[i] = d_bar_K1[i] * 0.5; });
          pullback_fpgg(d_bFp0, d_W_iso[0], d_bar_wpgg);
        } else if (nspin == 2) {
          sym_herm(dev, d_bar_Kuu, ng, 1);
          sym_herm(dev, d_bar_Kud, ng, 1);
          sym_herm(dev, d_bar_Kdd, ng, 1);
          c64* d_bBase = ar.alloc<c64>(ngg);
          c64* d_bFp0 = ar.alloc<c64>(ngg);
          c64* d_bFp1 = ar.alloc<c64>(ngg);
          parallel_for(dev, ngg, [=] __device__(i64 i) {
            d_bBase[i] = d_bar_Kuu[i] + d_bar_Kud[i] + d_bar_Kdd[i];
            d_bFp0[i] = d_bar_Kuu[i];
            d_bFp1[i] = d_bar_Kdd[i];
          });
          if (d_bar_Kch_raw) {
            sym_herm(dev, d_bar_Kch_raw, ng, 1);
            const double wuf = wuf_stat, wdf = wdf_stat;
            parallel_for(dev, ngg, [=] __device__(i64 i) {
              d_bBase[i] += d_bar_Kch_raw[i];
              d_bFp0[i] += d_bar_Kch_raw[i] * wuf;
              d_bFp1[i] += d_bar_Kch_raw[i] * wdf;
            });
            if (ht_stat > 1.0e-25) {
              const c64* fp0 = d_Fpgg[0];
              const c64* fp1 = d_Fpgg[1];
              const auto bw = reduce_sum<2>(dev, ngg, [=] __device__(i64 i, double* acc) {
                const c64 bk = d_bar_Kch_raw[i];
                acc[0] += bk.re * fp0[i].re + bk.im * fp0[i].im;
                acc[1] += bk.re * fp1[i].re + bk.im * fp1[i].im;
              });
              const double inv_ht3 = 1.0 / (ht_stat * ht_stat * ht_stat);
              const double bar_hu = (2.0 * hu_stat * hd_stat * bw[0] - 2.0 * hd_stat * hd_stat * bw[1]) * inv_ht3;
              const double bar_hd = (-2.0 * hu_stat * hu_stat * bw[0] + 2.0 * hu_stat * hd_stat * bw[1]) * inv_ht3;
              if (H_stat[0][0][0] + H_stat[0][1][1] + H_stat[0][2][2] > 0.0) {
                for (int a = 0; a < 3; ++a) bar_H_stat[0][a][a] += bar_hu;
              }
              if (H_stat[1][0][0] + H_stat[1][1][1] + H_stat[1][2][2] > 0.0) {
                for (int a = 0; a < 3; ++a) bar_H_stat[1][a][a] += bar_hd;
              }
            }
          }
          parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_bBase[g + g * n64].re; });
          if (opt.lr_mode == 2) pullback_field_toeplitz_g(dev, wf.fft(), d_bBase, sp_g.miller, ng, d_bar_fueg);
          pullback_fpgg(d_bFp0, d_W_iso[0], d_bar_wpgg);
          pullback_fpgg(d_bFp1, d_W_iso[1], d_bar_wpgg + nfft);
        }
      }

      // Pull G-space (d_bar_Pi_dyn, d_bar_W_dyn) back through Z_q when need_pi_g_from_isdf!
      if (need_pi_g_from_isdf && d_Zq && d_bar_Pi_dyn && d_bar_Pi_dyn_mu) {
        ArenaScope psc(ar);
        c64* d_tmp = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
        for (int sp = 0; sp < nspin; ++sp) {
          for (int iw = 0; iw < n_dyn; ++iw) {
            const i64 si = static_cast<i64>(sp) * n_dyn + iw;
            const c64* bPi = d_bar_Pi_dyn + si * ngg;
            const c64* Pi_m = d_Pi_dyn_mu + si * mm;
            c64* bPi_m = d_bar_Pi_dyn_mu + si * mm;
            gemm_batched(dev, 'N', 'N', ng, nmu, ng, c64{1.0, 0.0}, bPi, ng, 0, d_Zq, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
            gemm_batched(dev, 'C', 'N', nmu, nmu, ng, c64{1.0, 0.0}, d_Zq, ng, 0, d_tmp, ng, 0, c64{1.0, 0.0}, bPi_m, nmu, 0, 1);
            gemm_batched(dev, 'N', 'N', ng, nmu, nmu, c64{1.0, 0.0}, d_tmp, ng, 0, Pi_m, nmu, 0, c64{1.0, 0.0}, d_bar_Zq, ng, 0, 1);
            if (need_w_mu_q && d_bar_W_dyn && d_bar_W_dyn_mu && d_W_dyn_mu) {
              const c64* bW = d_bar_W_dyn + si * 3 * ng;
              const c64* Wm = d_W_dyn_mu + si * 3 * nmu;
              c64* bWm = d_bar_W_dyn_mu + si * 3 * nmu;
              gemm_batched(dev, 'N', 'N', 3, nmu, ng, c64{1.0, 0.0}, bW, 3, 0, d_Zq, ng, 0, c64{1.0, 0.0}, bWm, 3, 0, 1);
              gemm_batched(dev, 'C', 'N', ng, nmu, 3, c64{1.0, 0.0}, bW, 3, 0, Wm, 3, 0, c64{1.0, 0.0}, d_bar_Zq, ng, 0, 1);
            }
          }
        }
        add_bar_zq_to_zeta_r(dev, wf, isdf_st.isdf, q_cart, sp_g.miller, ng, d_bar_Zq, isdf_st.d_bar_zeta_r);
      }

      // Bloch-ISDF Full-PGG Dyson body & Periodic MR-OS-Ring pullback (with exact q=0 z0 projection & vol scaling!)
      if ((want_full_pgg || want_mr_ring) && d_Pi_dyn_mu && nmu > 0) {
        ArenaScope msc(ar);
        const i64 nsp_dyn = static_cast<i64>(nspin) * n_dyn;
        c64* d_Pi_mu_sc = ar.alloc<c64>(nsp_dyn * mm);
        c64* d_bar_Pi_mu_sc = ar.alloc_zero<c64>(nsp_dyn * mm);
        dev.copy(d_Pi_mu_sc, d_Pi_dyn_mu, static_cast<std::size_t>(nsp_dyn * mm) * sizeof(c64));
        if (is_q0 && isdf_st.d_uhat_z0) {
          for (i64 si = 0; si < nsp_dyn; ++si) {
            project_out_real_unit_g(dev, nmu, d_Pi_mu_sc + si * mm, isdf_st.d_uhat_z0);
          }
        }
        parallel_for(dev, nsp_dyn * mm, [=] __device__(i64 i) { d_Pi_mu_sc[i] = d_Pi_mu_sc[i] * vol; });

        // Helper: accumulate symmetric q / neg_q split so bar_F_R is strictly real & matches q==0 and q!=0!
        auto accum_q_split = [&](const c64* d_mat, std::vector<c64>& target_q) {
          std::vector<c64> h_m(static_cast<std::size_t>(mm));
          dev.download(h_m.data(), d_mat, h_m.size() * sizeof(c64));
          c64* dst1 = target_q.data() + static_cast<std::size_t>(qi) * mm;
          if (qi == qinv) {
            for (i64 p = 0; p < mm; ++p) dst1[p] += h_m[p];
          } else {
            c64* dst2 = target_q.data() + static_cast<std::size_t>(qinv) * mm;
            for (i64 p = 0; p < mm; ++p) {
              dst1[p] += h_m[p] * 0.5;
              dst2[p] += conj(h_m[p]) * 0.5;
            }
          }
        };

        if (want_full_pgg) {
          ArenaScope fpsc(ar);
          c64* d_Vlr_m = ar.alloc<c64>(mm);
          c64* d_bar_Vlr_m = ar.alloc_zero<c64>(mm);
          dev.upload(d_Vlr_m, V_lr_q.data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
          if (nspin == 1) {
            c64* d_Fp0 = ar.alloc<c64>(mm);
            c64* d_K1_fp = ar.alloc<c64>(mm);
            c64* d_bar_K1_fp = ar.alloc_zero<c64>(mm);
            dev.upload(d_Fp0, F_full_pgg_q[0].data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
            parallel_for(dev, mm, [=] __device__(i64 i) { d_K1_fp[i] = d_Vlr_m[i] + d_Fp0[i] * 0.5; });
            sym_herm(dev, d_K1_fp, nmu, 1);
            for (int iw = 0; iw < n_dyn; ++iw) {
              const double w_fac = q_weight * w_omegas[iw];
              (void)dyson_body_rks_forward_and_pullback(dev, nmu, w_fac,
                                                        d_Pi_mu_sc + static_cast<i64>(iw) * mm,
                                                        nullptr, d_Vlr_m, d_K1_fp,
                                                        d_bar_Pi_mu_sc + static_cast<i64>(iw) * mm,
                                                        nullptr, d_bar_K1_fp, d_bar_Vlr_m);
            }
            sym_herm(dev, d_bar_K1_fp, nmu, 1);
            parallel_for(dev, mm, [=] __device__(i64 i) {
              d_bar_Vlr_m[i] += d_bar_K1_fp[i];
              d_bar_K1_fp[i] = d_bar_K1_fp[i] * 0.5;
            });
            sym_herm(dev, d_bar_Vlr_m, nmu, 1);
            accum_q_split(d_bar_Vlr_m, bar_V_lr_q);
            accum_q_split(d_bar_K1_fp, bar_F_full_pgg_q[0]);
          } else {
            c64* d_Fp0 = ar.alloc<c64>(mm);
            c64* d_Fp1 = ar.alloc<c64>(mm);
            c64* d_Kuu_fp = ar.alloc<c64>(mm);
            c64* d_Kdd_fp = ar.alloc<c64>(mm);
            c64* d_bar_Kuu_fp = ar.alloc_zero<c64>(mm);
            c64* d_bar_Kud_fp = ar.alloc_zero<c64>(mm);
            c64* d_bar_Kdd_fp = ar.alloc_zero<c64>(mm);
            dev.upload(d_Fp0, F_full_pgg_q[0].data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
            dev.upload(d_Fp1, F_full_pgg_q[1].data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
            parallel_for(dev, mm, [=] __device__(i64 i) {
              d_Kuu_fp[i] = d_Vlr_m[i] + d_Fp0[i];
              d_Kdd_fp[i] = d_Vlr_m[i] + d_Fp1[i];
            });
            sym_herm(dev, d_Kuu_fp, nmu, 1);
            sym_herm(dev, d_Kdd_fp, nmu, 1);
            for (int iw = 0; iw < n_dyn; ++iw) {
              const double w_fac = q_weight * w_omegas[iw];
              (void)dyson_body_uks_forward_and_pullback(dev, nmu, w_fac,
                                                        d_Pi_mu_sc + static_cast<i64>(iw) * mm,
                                                        d_Pi_mu_sc + static_cast<i64>(n_dyn + iw) * mm,
                                                        d_Vlr_m, d_Kuu_fp, d_Vlr_m, d_Kdd_fp,
                                                        d_bar_Pi_mu_sc + static_cast<i64>(iw) * mm,
                                                        d_bar_Pi_mu_sc + static_cast<i64>(n_dyn + iw) * mm,
                                                        nullptr, d_bar_Vlr_m,
                                                        d_bar_Kuu_fp, d_bar_Kud_fp, d_bar_Kdd_fp);
            }
            sym_herm(dev, d_bar_Kuu_fp, nmu, 1);
            sym_herm(dev, d_bar_Kud_fp, nmu, 1);
            sym_herm(dev, d_bar_Kdd_fp, nmu, 1);
            parallel_for(dev, mm, [=] __device__(i64 i) {
              d_bar_Vlr_m[i] += d_bar_Kuu_fp[i] + d_bar_Kud_fp[i] + d_bar_Kdd_fp[i];
            });
            sym_herm(dev, d_bar_Vlr_m, nmu, 1);
            accum_q_split(d_bar_Vlr_m, bar_V_lr_q);
            accum_q_split(d_bar_Kuu_fp, bar_F_full_pgg_q[0]);
            accum_q_split(d_bar_Kdd_fp, bar_F_full_pgg_q[1]);
          }
        }

        if (want_mr_ring) {
          ArenaScope mrsc(ar);
          c64* d_Vmr = ar.alloc<c64>(mm);
          c64* d_Vmr_eigU = ar.alloc<c64>(mm);
          double* d_Vmr_ev = ar.alloc<double>(nmu);
          c64* d_Vmr_sq = ar.alloc<c64>(mm);
          c64* d_bar_Vmr_sq = ar.alloc_zero<c64>(mm);
          c64* d_bar_Vmr = ar.alloc_zero<c64>(mm);
          dev.upload(d_Vmr, isdf_st.isdf.V_mr_q.data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
          psd_sqrt_herm_g(dev, nmu, d_Vmr, d_Vmr_eigU, d_Vmr_ev, d_Vmr_sq, 1.0e-13);
          for (int iw = 0; iw < n_dyn; ++iw) {
            const double w_fac = q_weight * w_omegas[iw];
            (void)mr_ring_isdf_forward_and_pullback(dev, nmu, nspin, w_fac, opt.alpha_mr, d_Vmr_sq,
                                                    d_Pi_mu_sc + static_cast<i64>(iw) * mm,
                                                    (nspin == 2) ? (d_Pi_mu_sc + static_cast<i64>(n_dyn + iw) * mm) : nullptr,
                                                    d_bar_Pi_mu_sc + static_cast<i64>(iw) * mm,
                                                    (nspin == 2) ? (d_bar_Pi_mu_sc + static_cast<i64>(n_dyn + iw) * mm) : nullptr,
                                                    d_bar_Vmr_sq);
          }
          pullback_psd_sqrt_herm_g(dev, nmu, d_Vmr_eigU, d_Vmr_ev, 1.0e-13, d_bar_Vmr_sq, d_bar_Vmr);
          sym_herm(dev, d_bar_Vmr, nmu, 1);
          accum_q_split(d_bar_Vmr, bar_V_mr_q);
        }

        // Pull d_bar_Pi_mu_sc through (* vol) and (if is_q0) q=0 z0 projection -> d_bar_Pi_dyn_mu & d_bar_zeta_r!
        sym_herm(dev, d_bar_Pi_mu_sc, nmu, static_cast<int>(nsp_dyn));
        if (want_stress) {
          const auto tr_sc = reduce_sum<1>(dev, nsp_dyn * mm, [=] __device__(i64 i, double* acc) {
            acc[0] += d_bar_Pi_mu_sc[i].re * d_Pi_mu_sc[i].re + d_bar_Pi_mu_sc[i].im * d_Pi_mu_sc[i].im;
          });
          for (int c = 0; c < 3; ++c) dE_deps[c] += tr_sc[0];
        }
        parallel_for(dev, nsp_dyn * mm, [=] __device__(i64 i) { d_bar_Pi_mu_sc[i] = d_bar_Pi_mu_sc[i] * vol; });
        if (is_q0 && isdf_st.d_uhat_z0) {
          std::vector<double> h_bar_uhat(nmu, 0.0);
          for (i64 si = 0; si < nsp_dyn; ++si) {
            pullback_project_out_real_unit_g(dev, nmu, d_Pi_dyn_mu + si * mm, isdf_st.d_uhat_z0,
                                             d_bar_Pi_mu_sc + si * mm, d_bar_Pi_dyn_mu + si * mm, h_bar_uhat);
          }
          double udot = 0.0;
          const double inv_zn = 1.0 / isdf_st.z0_norm;
          for (int mu = 0; mu < nmu; ++mu) udot += (isdf_st.isdf.z0[mu] * inv_zn) * h_bar_uhat[mu];
          std::vector<double> h_bar_z0(nmu);
          for (int mu = 0; mu < nmu; ++mu) h_bar_z0[mu] = inv_zn * (h_bar_uhat[mu] - udot * (isdf_st.isdf.z0[mu] * inv_zn));
          double* d_bz0 = ar.alloc<double>(nmu);
          dev.upload(d_bz0, h_bar_z0.data(), h_bar_z0.size() * sizeof(double));
          const double inv_nf = 1.0 / static_cast<double>(nfft);
          double* d_bzr = isdf_st.d_bar_zeta_r;
          parallel_for(dev, nfft * nmu, [=] __device__(i64 t) { d_bzr[t] += d_bz0[t / nfft] * inv_nf; });
        } else {
          parallel_for(dev, nsp_dyn * mm, [=] __device__(i64 i) { d_bar_Pi_dyn_mu[i] += d_bar_Pi_mu_sc[i]; });
        }
      }
      if (d_bar_Pi_dyn_mu) sym_herm(dev, d_bar_Pi_dyn_mu, nmu, nspin * n_dyn);

      // Explicit strain derivative of v_LR(|G+q|) AND explicit 1/vol strain derivative of Pi_dyn / Pi_dyn_mu & W_dyn / W_dyn_mu
      if (want_stress) {
        if (need_pi_g_q && d_bar_V_diag) {
          std::vector<double> h_bV(ng);
          dev.download(h_bV.data(), d_bar_V_diag, h_bV.size() * sizeof(double));
          for (int g = 0; g < ng; ++g) {
            const double bv = h_bV[g];
            const double p2 = sp_g.p2[g];
            const double fac = bv * sp_g.v_lr[g] * 2.0 * (1.0 / p2 + inv_4w2);
            const double px = sp_g.p_cart[3 * g], py = sp_g.p_cart[3 * g + 1], pz = sp_g.p_cart[3 * g + 2];
            const double pp[6] = {px * px, py * py, pz * pz, py * pz, px * pz, px * py};
            for (int c = 0; c < 6; ++c) dE_deps[c] += fac * pp[c];
          }
        }
        if (need_pi_mu_q && d_bar_Pi_dyn_mu && d_Pi_dyn_mu) {
          const auto tr_pm = reduce_sum<1>(dev, static_cast<i64>(nspin) * n_dyn * mm, [=] __device__(i64 i, double* acc) {
            acc[0] += d_bar_Pi_dyn_mu[i].re * d_Pi_dyn_mu[i].re + d_bar_Pi_dyn_mu[i].im * d_Pi_dyn_mu[i].im;
          });
          for (int c = 0; c < 3; ++c) dE_deps[c] -= tr_pm[0];
        }
        if (need_w_mu_q && d_bar_W_dyn_mu && d_W_dyn_mu) {
          const auto tr_wm = reduce_sum<1>(dev, static_cast<i64>(nspin) * n_dyn * 3 * nmu, [=] __device__(i64 i, double* acc) {
            acc[0] += d_bar_W_dyn_mu[i].re * d_W_dyn_mu[i].re + d_bar_W_dyn_mu[i].im * d_W_dyn_mu[i].im;
          });
          for (int c = 0; c < 3; ++c) dE_deps[c] -= tr_wm[0];
        }
        if (need_pi_g_from_fft && d_bar_Pi_dyn && d_Pi_dyn) {
          const auto tr_pg = reduce_sum<1>(dev, static_cast<i64>(nspin) * n_dyn * ngg, [=] __device__(i64 i, double* acc) {
            acc[0] += d_bar_Pi_dyn[i].re * d_Pi_dyn[i].re + d_bar_Pi_dyn[i].im * d_Pi_dyn[i].im;
          });
          for (int c = 0; c < 3; ++c) dE_deps[c] -= tr_pg[0];
        }
        if (need_w_g_from_fft && d_bar_W_dyn && d_W_dyn) {
          const auto tr_wg = reduce_sum<1>(dev, static_cast<i64>(nspin) * n_dyn * 3 * ng, [=] __device__(i64 i, double* acc) {
            acc[0] += d_bar_W_dyn[i].re * d_W_dyn[i].re + d_bar_W_dyn[i].im * d_W_dyn[i].im;
          });
          for (int c = 0; c < 3; ++c) dE_deps[c] -= tr_wg[0];
        }
      }

      // Pull back (d_bar_Pi_dyn_mu / d_bar_Pi_dyn, d_bar_W_dyn_mu / d_bar_W_dyn, bar_H_dyn, bar_H_stat) -> transitions!
      for (int sp = 0; sp < nspin; ++sp) {
        const c64* d_bPi_mu_sp = d_bar_Pi_dyn_mu ? (d_bar_Pi_dyn_mu + static_cast<i64>(sp) * n_dyn * mm) : nullptr;
        const c64* d_bW_mu_sp = d_bar_W_dyn_mu ? (d_bar_W_dyn_mu + static_cast<i64>(sp) * n_dyn * 3 * nmu) : nullptr;
        const c64* d_bPi_g_sp = (need_pi_g_from_fft && d_bar_Pi_dyn) ? (d_bar_Pi_dyn + static_cast<i64>(sp) * n_dyn * ngg) : nullptr;
        const c64* d_bW_g_sp = (need_w_g_from_fft && d_bar_W_dyn) ? (d_bar_W_dyn + static_cast<i64>(sp) * n_dyn * 3 * ng) : nullptr;
        for (int k = 0; k < nk; ++k) {
          const int ks = sp * nk + k;
          const int ksp = sp * nk + kts[ks].kp;
          const auto& kt = kts[ks];
          const int nt = static_cast<int>(kt.ns.size());
          if (nt == 0) continue;
          ArenaScope ksc(ar);

          c64* d_Mmu = need_pi_mu_q ? ar.alloc<c64>(nmu64 * nt) : nullptr;
          c64* d_bar_Mmu = need_pi_mu_q ? ar.alloc_zero<c64>(nmu64 * nt) : nullptr;
          c64* d_tmp_Mmu = need_pi_mu_q ? ar.alloc<c64>(nmu64 * nt) : nullptr;
          if (need_pi_mu_q) dev.upload(d_Mmu, h_Mmu[ks].data(), h_Mmu[ks].size() * sizeof(c64));

          c64* d_Mg = need_pi_g_from_fft ? ar.alloc<c64>(n64 * nt) : nullptr;
          c64* d_bar_Mg = need_pi_g_from_fft ? ar.alloc_zero<c64>(n64 * nt) : nullptr;
          c64* d_tmp_Mg = need_pi_g_from_fft ? ar.alloc<c64>(n64 * nt) : nullptr;
          if (need_pi_g_from_fft) dev.upload(d_Mg, h_Mg[ks].data(), h_Mg[ks].size() * sizeof(c64));

          std::vector<c64> h_bar_h(do_hw ? static_cast<std::size_t>(3) * nt : 0, c64{0.0, 0.0});
          std::vector<double> h_s_de(nt, 0.0);
          const bool has_wings_q = need_w_mu_q || need_w_g_from_fft;
          c64* d_hd = has_wings_q ? ar.alloc<c64>(3LL * nt) : nullptr;
          c64* d_hsc = has_wings_q ? ar.alloc<c64>(3LL * nt) : nullptr;
          c64* d_bW_M = has_wings_q ? ar.alloc<c64>(3LL * nt) : nullptr;
          std::vector<c64> h_bW_M(has_wings_q ? static_cast<std::size_t>(3) * nt : 0);
          if (d_hd) dev.upload(d_hd, kt.h_head.data(), kt.h_head.size() * sizeof(c64));
          double* d_s_pi = (need_pi_mu_q || need_pi_g_from_fft) ? ar.alloc<double>(nt) : nullptr;
          std::vector<double> h_s_pi_mu(need_pi_mu_q ? nt : 0, 0.0);
          std::vector<double> h_s_pi_g(need_pi_g_from_fft ? nt : 0, 0.0);
          double* d_wd_w = (need_pi_mu_q || need_pi_g_from_fft) ? ar.alloc<double>(nt) : nullptr;
          std::vector<double> h_wd_w(nt);

          // Static head pullback (nspin == 2 && do_hw && need_iso_ueg_dyn)
          if (do_hw && nspin == 2 && need_iso_ueg_dyn) {
            const auto& bHs = bar_H_stat[sp];
            for (int t = 0; t < nt; ++t) {
              const double num = g_s * kt.df[t] * kt.de[t];
              if (num <= 0.0) continue;
              const double de = kt.de[t];
              const double wd0 = g_s * kt.df[t] / de;
              const double dwd0_dde = -wd0 / de;
              double s0 = 0.0;
              for (int a = 0; a < 3; ++a) {
                const c64 ha = kt.h_head[3 * t + a];
                c64 bH_ha{0.0, 0.0};
                for (int b = 0; b < 3; ++b) bH_ha += kt.h_head[3 * t + b] * bHs[a][b];
                s0 += ha.re * bH_ha.re + ha.im * bH_ha.im;
                h_bar_h[3 * t + a] += bH_ha * wd0;
              }
              h_s_de[t] += dwd0_dde * s0;
            }
          }

          for (int iw = 0; iw < n_dyn; ++iw) {
            const double w2 = omegas[iw] * omegas[iw];
            for (int t = 0; t < nt; ++t) {
              const double num = g_s * kt.df[t] * kt.de[t];
              h_wd_w[t] = (num > 0.0) ? (num / (kt.de[t] * kt.de[t] + w2)) : 0.0;
            }
            if (d_wd_w) dev.upload(d_wd_w, h_wd_w.data(), h_wd_w.size() * sizeof(double));

            if (need_pi_mu_q) {
              gemm_batched(dev, 'N', 'N', nmu, nt, nmu, c64{1.0, 0.0},
                           d_bPi_mu_sp + static_cast<i64>(iw) * mm, nmu, 0,
                           d_Mmu, nmu, 0, c64{0.0, 0.0}, d_tmp_Mmu, nmu, 0, 1);
              reduce_rows_tiled_k<1>(dev, nt, nmu, [=] __device__(i64 t, i64 m, double* acc) {
                const c64 a = d_Mmu[t * nmu64 + m], b = d_tmp_Mmu[t * nmu64 + m];
                acc[0] += a.re * b.re + a.im * b.im;
              }, d_s_pi);
              dev.download(h_s_pi_mu.data(), d_s_pi, h_s_pi_mu.size() * sizeof(double));
              parallel_for(dev, nmu64 * nt, [=] __device__(i64 idx) {
                d_bar_Mmu[idx] += d_tmp_Mmu[idx] * (d_wd_w[idx / nmu64] * inv_vol_nk);
              });
            }
            if (need_pi_g_from_fft) {
              gemm_batched(dev, 'N', 'N', ng, nt, ng, c64{1.0, 0.0},
                           d_bPi_g_sp + static_cast<i64>(iw) * ngg, ng, 0,
                           d_Mg, ng, 0, c64{0.0, 0.0}, d_tmp_Mg, ng, 0, 1);
              reduce_rows_tiled_k<1>(dev, nt, ng, [=] __device__(i64 t, i64 g, double* acc) {
                const c64 a = d_Mg[t * n64 + g], b = d_tmp_Mg[t * n64 + g];
                acc[0] += a.re * b.re + a.im * b.im;
              }, d_s_pi);
              dev.download(h_s_pi_g.data(), d_s_pi, h_s_pi_g.size() * sizeof(double));
              parallel_for(dev, n64 * nt, [=] __device__(i64 idx) {
                d_bar_Mg[idx] += d_tmp_Mg[idx] * (d_wd_w[idx / n64] * inv_vol_nk);
              });
            }

            if (need_w_mu_q) {
              const c64* d_bW_w = d_bW_mu_sp + static_cast<i64>(iw) * 3 * nmu;
              gemm_batched(dev, 'N', 'N', 3, nt, nmu, c64{1.0, 0.0},
                           d_bW_w, 3, 0, d_Mmu, nmu, 0, c64{0.0, 0.0}, d_bW_M, 3, 0, 1);
              dev.download(h_bW_M.data(), d_bW_M, h_bW_M.size() * sizeof(c64));
              parallel_for(dev, 3LL * nt, [=] __device__(i64 idx) {
                d_hsc[idx] = d_hd[idx] * (d_wd_w[idx / 3] * sqrt_inv_vol_nk);
              });
              gemm_batched(dev, 'C', 'N', nmu, nt, 3, c64{1.0, 0.0},
                           d_bW_w, 3, 0, d_hsc, 3, 0, c64{1.0, 0.0}, d_bar_Mmu, nmu, 0, 1);
            } else if (need_w_g_from_fft) {
              const c64* d_bW_w = d_bW_g_sp + static_cast<i64>(iw) * 3 * ng;
              gemm_batched(dev, 'N', 'N', 3, nt, ng, c64{1.0, 0.0},
                           d_bW_w, 3, 0, d_Mg, ng, 0, c64{0.0, 0.0}, d_bW_M, 3, 0, 1);
              dev.download(h_bW_M.data(), d_bW_M, h_bW_M.size() * sizeof(c64));
              parallel_for(dev, 3LL * nt, [=] __device__(i64 idx) {
                d_hsc[idx] = d_hd[idx] * (d_wd_w[idx / 3] * sqrt_inv_vol_nk);
              });
              gemm_batched(dev, 'C', 'N', ng, nt, 3, c64{1.0, 0.0},
                           d_bW_w, 3, 0, d_hsc, 3, 0, c64{1.0, 0.0}, d_bar_Mg, ng, 0, 1);
            }

            for (int t = 0; t < nt; ++t) {
              const double num = g_s * kt.df[t] * kt.de[t];
              if (num <= 0.0) continue;
              const double de = kt.de[t], denom = de * de + w2;
              const double dwd_dde = g_s * kt.df[t] * (w2 - de * de) / (denom * denom);
              double s_tot = 0.0;
              if (need_pi_mu_q) s_tot += h_s_pi_mu[t] * inv_vol_nk;
              if (need_pi_g_from_fft) s_tot += h_s_pi_g[t] * inv_vol_nk;
              if (do_hw) {
                const auto& bH = bar_H_dyn[static_cast<std::size_t>(sp) * n_dyn + iw];
                for (int a = 0; a < 3; ++a) {
                  const c64 ha = kt.h_head[3 * t + a];
                  c64 bH_ha{0.0, 0.0};
                  for (int b = 0; b < 3; ++b) bH_ha += kt.h_head[3 * t + b] * bH[a][b];
                  s_tot += ha.re * bH_ha.re + ha.im * bH_ha.im;
                  h_bar_h[3 * t + a] += bH_ha * h_wd_w[t];
                  if (has_wings_q) {
                    const c64 bwm = h_bW_M[3 * t + a];
                    s_tot += 2.0 * sqrt_inv_vol_nk * (ha.re * bwm.re + ha.im * bwm.im);
                    h_bar_h[3 * t + a] += bwm * (h_wd_w[t] * sqrt_inv_vol_nk);
                  }
                }
              }
              h_s_de[t] += dwd_dde * s_tot;
            }
          }

          for (int t = 0; t < nt; ++t) {
            h_d_eps_cur[static_cast<std::size_t>(ksp) * nb + kt.ms[t]] += h_s_de[t];
            h_d_eps_cur[static_cast<std::size_t>(ks) * nb + kt.ns[t]] -= h_s_de[t];
          }

          if (do_hw) {
            double sum_hh = 0.0;
            for (int t = 0; t < nt; ++t) {
              if (std::abs(kt.de[t]) < kDegTolGrad) continue;
              const double fac = head_scale / kt.de[t];
              double hh_t = 0.0;
              for (int a = 0; a < 3; ++a) {
                const c64 bh = h_bar_h[3 * t + a], h0 = kt.h_head[3 * t + a];
                hh_t += bh.re * h0.re + bh.im * h0.im;
                const c64 c = bh * fac;
                c64* bv = h_bar_v_cur.data() + (static_cast<std::size_t>(a) * nks + ks) * sf;
                bv[static_cast<std::size_t>(kt.ms[t]) * nb + kt.ns[t]] += c;
                bv[static_cast<std::size_t>(kt.ns[t]) * nb + kt.ms[t]] += conj(c);
              }
              sum_hh += hh_t;
              const double de_c = -2.0 * hh_t / kt.de[t];
              h_d_eps_cur[static_cast<std::size_t>(ksp) * nb + kt.ms[t]] += de_c;
              h_d_eps_cur[static_cast<std::size_t>(ks) * nb + kt.ns[t]] -= de_c;
            }
            if (want_stress) {
              for (int c = 0; c < 3; ++c) dE_deps[c] -= sum_hh;
            }
          }

          if (need_pi_mu_q) {
            pullback_m_mu_to_phi_g(dev, nmu, nb, nt, kt.ns, kt.ms,
                                   d_phi_cur_mu + static_cast<i64>(ks) * nmu * nb,
                                   d_phi_cur_mu + static_cast<i64>(ksp) * nmu * nb,
                                   d_bar_Mmu,
                                   d_bar_phi_cur_mu + static_cast<i64>(ks) * nmu * nb,
                                   d_bar_phi_cur_mu + static_cast<i64>(ksp) * nmu * nb);
          }

          if (need_pi_g_from_fft) {
            i32* d_sidx = ar.alloc<i32>(ng);
            dev.upload(d_sidx, kt.sidx.data(), kt.sidx.size() * sizeof(i32));
            const int bmax = std::max(1, wf.batch());
            c64* box = wf.buffer();
            const double inv_nf = 1.0 / static_cast<double>(nfft);
            const c64* uL = d_u_cur_all + static_cast<i64>(ks) * nb * nfft;
            const c64* uR = d_u_cur_all + static_cast<i64>(ksp) * nb * nfft;
            c64* gL = d_g_real_cur + static_cast<i64>(ks) * nb * nfft;
            c64* gR = d_g_real_cur + static_cast<i64>(ksp) * nb * nfft;
            for (int t0 = 0; t0 < nt; t0 += bmax) {
              const int cnt = std::min(bmax, nt - t0);
              dev.zero(box, static_cast<std::size_t>(cnt) * nfft * sizeof(c64));
              const c64* src_m = d_bar_Mg + static_cast<i64>(t0) * ng;
              parallel_for(dev, n64 * cnt, [=] __device__(i64 idx) {
                box[(idx / n64) * nfft + d_sidx[idx % n64]] = src_m[idx] * inv_nf;
              });
              wf.fft().inverse(box, cnt);
              for (int j = 0; j < cnt; ++j) {
                const int nn = kt.ns[t0 + j], mm_b = kt.ms[t0 + j];
                const c64* wt = box + static_cast<i64>(j) * nfft;
                const c64* ur_m = uR + static_cast<i64>(mm_b) * nfft;
                const c64* ul_n = uL + static_cast<i64>(nn) * nfft;
                c64* gl_n = gL + static_cast<i64>(nn) * nfft;
                c64* gr_m = gR + static_cast<i64>(mm_b) * nfft;
                parallel_for(dev, nfft, [=] __device__(i64 r) {
                  gl_n[r] += conj_mul(wt[r], ur_m[r]);
                  gr_m[r] += wt[r] * ul_n[r];
                });
              }
            }
          }
        }
      }
    }

    // Pull Full-PGG kernel & V_lr_q adjoints -> bar_V_lr_q, d_bar_phi_cur_mu, isdf_st.d_bar_zeta_r, dE_deps
    if (want_full_pgg) {
      pullback_full_pgg_isdf_q_g(dev, isdf_st.isdf, d_phi_cur_mu, nocc_sp, V_lr_q,
                                 bar_F_full_pgg_q, bar_gx_means, bar_V_lr_q, d_bar_phi_cur_mu);
      pullback_isdf_coulomb_q_g(s, isdf_st, /*kernel_type=*/0, opt.omega_lo, 2.2,
                                bar_V_lr_q, want_stress, dE_deps);
    }

    // Pull MR-OS-Ring V_mr_q adjoint -> isdf_st.d_bar_zeta_r, dE_deps
    if (want_mr_ring) {
      pullback_isdf_coulomb_q_g(s, isdf_st, /*kernel_type=*/2, opt.omega_lo, opt.omega_hi,
                                bar_V_mr_q, want_stress, dE_deps);
    }

    // Pull d_bar_phi_cur_mu -> isdf_st.d_bar_u0_mu (+ d_bar_U_direct if sex_mode == 1)!
    if (need_pi_mu_dyn && d_bar_phi_cur_mu) {
      const i64 nb64 = nb;
      const c64* d_ph = isdf_st.d_phi_phase;
      parallel_for(dev, static_cast<i64>(nks) * nb64 * nmu64, [=] __device__(i64 t) {
        const i64 mu = t % nmu64;
        const i64 k = (t / (nmu64 * nb64)) % nk;
        d_bar_phi_cur_mu[t] = d_bar_phi_cur_mu[t] * conj(d_ph[k * nmu64 + mu]);
      });
      if (opt.sex_mode == 0) {
        c64* d_bu0m = isdf_st.d_bar_u0_mu;
        parallel_for(dev, static_cast<i64>(nks) * nb64 * nmu64, [=] __device__(i64 t) {
          d_bu0m[t] += d_bar_phi_cur_mu[t];
        });
      } else {
        gemm_batched(dev, 'N', 'C', nmu, nb, nb, c64{1.0, 0.0},
                     d_bar_phi_cur_mu, nmu, nmu64 * nb, d_U1, nb, sf,
                     c64{1.0, 0.0}, isdf_st.d_bar_u0_mu, nmu, nmu64 * nb, nks);
        gemm_batched(dev, 'C', 'N', nb, nb, nmu, c64{1.0, 0.0},
                     isdf_st.d_u0_mu, nmu, nmu64 * nb, d_bar_phi_cur_mu, nmu, nmu64 * nb,
                     c64{1.0, 0.0}, d_bar_U_direct, nb, sf, nks);
      }
    }

    // For sex_mode == 1 with exact-FFT dynamic response, convert d_g_real_cur -> d_g_ket_cur now
    // (for sex_mode == 0, d_g_real_cur aliases d_g_real_0 and is converted once after ISDF pullback!).
    if (opt.sex_mode == 1 && need_fft_dyn && d_g_real_cur) {
      add_real_to_ket(d_g_real_cur, d_g_ket_cur);
    }

    // Pull back accumulated (d_bar_wpgg, d_bar_fueg, bar_w_pgg_mean) -> occupied d_g_ket_cur + explicit strain!
    if (need_iso_ueg_dyn) {
      ArenaScope ksc(ar);
      double* d_v_ker = ar.alloc<double>(ns_fft);
      double* d_vt_ker = ar.alloc<double>(ns_fft);
      pullback_iso_ueg_g(s, nspin, iso_st, d_rho_cur, d_grad_cur, d_tau_cur, d_z2,
                         d_bar_wpgg, d_bar_fueg, bar_w_pgg_mean, opt.omega_lo, opt.c_s,
                         d_psi_cur, nb, d_w_occ, d_v_ker, d_vt_ker, want_stress ? dE_deps : nullptr);
      if (ham_ks.tau_paired()) {
        for (int sp = 0; sp < nspin; ++sp) {
          wf.add_laplacian(d_vt_ker + static_cast<i64>(sp) * nfft, d_v_ker + static_cast<i64>(sp) * nfft, 0.25);
        }
      }
      c64* d_vpsi = ar.alloc<c64>(len);
      ham_ks.apply_potential<double>(d_psi_cur, d_vpsi, nb, d_v_ker, d_vt_ker);
      parallel_for(dev, len, [=] __device__(i64 i) {
        const double ww = d_w_occ[i / npw];
        if (ww != 0.0) d_g_ket_cur[i] += d_vpsi[i] * ww;
      });
    }

    // Pull back Stage 2 velocity adjoint h_bar_v_cur -> d_g_ket_cur, forces, strain, and (d_dtau_sex_vel or d_dtau_extra_ks)!
    if (opt.include_head_wings) {
      pullback_velocity_g(s, nspin, nb, d_psi_cur, d_vtau_vel_cur, h_bar_v_cur, want_forces, want_stress,
                          d_g_ket_cur, forces, dE_deps,
                          (opt.sex_mode == 1) ? d_dtau_sex_vel : d_dtau_extra_ks);
    }
  }

  // ===========================================================================
  // Stage 1 Reverse (sex_mode == 1): Pull Stage 2 Adjoints Back Through
  //   vtau_sex_vel -> (psi_1, eps_1, U_1) -> F_Q -> (F_loc_Q, K_ISDF[W_0]) -> W_0!
  // ===========================================================================
  if (opt.sex_mode == 1) {
    ArenaScope s1sc(ar);

    // 1. Pull Stage 2 velocity vtau_sex adjoint d_dtau_sex_vel -> parent occupied d_g_ket_0, NLCC core, and strain!
    if (d_dtau_sex_vel) {
      const double vtf = opt_sex.vtau_floor;
      parallel_for(dev, ns_fft, [=] __device__(i64 i) {
        if (d_vtau_sex_exact[i] <= vtf) d_dtau_sex_vel[i] = 0.0;
      });
      if (field_max_abs(dev, ns_fft, d_dtau_sex_vel) > 1.0e-22) {
        ArenaScope vsc(ar);
        double* d_zero = ar.alloc_zero<double>(ns_fft);
        double* d_dv = ar.alloc<double>(ns_fft);
        double* d_dvt = ar.alloc<double>(ns_fft);
        double sr_vel_cl6[6] = {};
        target_srxc_directional(s, nspin, d_rho0, d_tau0, d_zero, d_dtau_sex_vel, opt_sex,
                                d_dv, d_dvt, want_stress ? sr_vel_cl6 : nullptr);
        if (s.ions->has_core()) {
          c64* d_dv_g = ar.alloc<c64>(ng_rho);
          c64* d_dvt_g = ar.alloc<c64>(ng_rho);
          const double inv_ns = 1.0 / static_cast<double>(nspin);
          spin_combine_to_g(dev, fine, nspin, d_dv, inv_ns, d_dv_g);
          spin_combine_to_g(dev, fine, nspin, d_dvt, inv_ns, d_dvt_g);
          add_local_and_core_derivs(s, nullptr, d_dv_g, d_dvt_g,
                                    want_forces ? &forces : nullptr, want_stress ? dE_deps : nullptr);
        }
        if (want_stress) {
          double t1[6];
          weighted_tau_strain(dev, wf, nspin, d_psi_0, nb, d_w_occ, d_dvt, t1);
          for (int c = 0; c < 6; ++c) dE_deps[c] += sr_vel_cl6[c] - t1[c];
        }
        if (ham_sex->tau_paired()) {
          for (int sp = 0; sp < nspin; ++sp) {
            wf.add_laplacian(d_dvt + static_cast<i64>(sp) * nfft, d_dv + static_cast<i64>(sp) * nfft, 0.25);
          }
        }
        c64* d_vpsi = ar.alloc<c64>(len);
        ham_sex->apply_potential<double>(d_psi_0, d_vpsi, nb, d_dv, d_dvt);
        parallel_for(dev, len, [=] __device__(i64 i) {
          const double ww = d_w_occ[i / npw];
          if (ww != 0.0) d_g_ket_0[i] += d_vpsi[i] * ww;
        });
      }
    }

    // 2. Pull (d_g_ket_1, h_d_eps_1, d_bar_U_direct) through psi_1 = psi_0 * U_1 & F_Q = U_1 diag(eps_1) U_1^H -> d_bar_FQ!
    gemm_batched(dev, 'N', 'C', npw, nb, nb, c64{1.0, 0.0},
                 d_g_ket_cur, npw, sw, d_U1, nb, sf, c64{1.0, 0.0}, d_g_ket_0, npw, sw, nks);
    gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0},
                 d_psi_0, npw, sw, d_g_ket_cur, npw, sw, c64{1.0, 0.0}, d_bar_U_direct, nb, sf, nks);

    c64* d_M_u = ar.alloc<c64>(static_cast<i64>(nks) * sf);
    gemm_batched(dev, 'C', 'N', nb, nb, nb, c64{1.0, 0.0},
                 d_U1, nb, sf, d_bar_U_direct, nb, sf, c64{0.0, 0.0}, d_M_u, nb, sf, nks);
    std::vector<c64> h_M_u(static_cast<std::size_t>(nks) * sf);
    dev.download(h_M_u.data(), d_M_u, h_M_u.size() * sizeof(c64));

    std::vector<c64> h_bar_Feig(static_cast<std::size_t>(nks) * sf, c64{0.0, 0.0});
    for (int ks = 0; ks < nks; ++ks) {
      const c64* Mk = h_M_u.data() + static_cast<std::size_t>(ks) * sf;
      c64* Fk = h_bar_Feig.data() + static_cast<std::size_t>(ks) * sf;
      for (int p = 0; p < nb; ++p) {
        Fk[p + p * nb] = c64{h_d_eps_1[static_cast<std::size_t>(ks) * nb + p], 0.0};
        for (int q = 0; q < nb; ++q) {
          if (q == p) continue;
          const double de = eps_1[static_cast<std::size_t>(ks) * nb + p] - eps_1[static_cast<std::size_t>(ks) * nb + q];
          if (std::abs(de) > 1.0e-9) {
            Fk[q + p * nb] = (Mk[q + p * nb] - conj(Mk[p + q * nb])) * (1.0 / de);
          }
        }
      }
    }
    c64* d_bar_FQ = ar.alloc<c64>(static_cast<i64>(nks) * sf);
    c64* d_tmp_f = ar.alloc<c64>(static_cast<i64>(nks) * sf);
    dev.upload(d_M_u, h_bar_Feig.data(), h_bar_Feig.size() * sizeof(c64));
    gemm_batched(dev, 'N', 'N', nb, nb, nb, c64{1.0, 0.0}, d_U1, nb, sf, d_M_u, nb, sf, c64{0.0, 0.0}, d_tmp_f, nb, sf, nks);
    gemm_batched(dev, 'N', 'C', nb, nb, nb, c64{1.0, 0.0}, d_tmp_f, nb, sf, d_U1, nb, sf, c64{0.0, 0.0}, d_bar_FQ, nb, sf, nks);
    if (s.gamma_real) {
      parallel_for(dev, static_cast<i64>(nks) * sf, [=] __device__(i64 i) { d_bar_FQ[i].im = 0.0; });
    }
    sym_herm(dev, d_bar_FQ, nb, nks);

    // 3. Pull d_bar_FQ through F_loc_Q (with opt_sex, a_lr=0.0, a_sr=opt.a_sr) & K_ISDF[W_sex_q] -> bar_W_sex_q!
    pullback_herm_operator_fmat_g(s, nspin, nb, nocc_sp, mesh, d_psi_0, d_rho0, d_tau0, d_rho0_g,
                                  d_w_occ, d_hpsi_sex, d_vtau_sex_clamped, *ham_sex, opt_sex, 0.0, opt.a_sr, d_bar_FQ,
                                  want_forces, want_stress, d_g_ket_0, forces, dE_deps);

    std::vector<c64> bar_W_sex_q;
    pullback_isdf_exchange_v7_g(dev, isdf_st, W_sex_q, nocc_sp, d_bar_FQ, bar_W_sex_q);

    // 4. Pull bar_W_sex_q back through static SEX W_0 -> isdf_st, d_g_ket_0, d_g_real_0, h_d_eps_0, d_dtau_extra_ks, forces, dE_deps!
    sex_1shot_w0_forward_or_pullback(s, isdf_st, d_psi_0, d_u0_all, eps, nocc_sp,
                                     d_rho0, d_grad0, d_tau0, d_w_occ,
                                     has_ks_tau ? d_vtau_ks : nullptr, h_vel_0, opt_sex, fast_pi_sex, ham_ks,
                                     nullptr, &bar_W_sex_q, want_forces, want_stress,
                                     d_g_ket_0, d_g_real_0, &h_d_eps_0, d_dtau_extra_ks, &forces, dE_deps);
  }

  // Final fixed-anchor Bloch-ISDF pullback (zeta_r, u0_mu -> d_g_real_0) and FFT d_g_real_0 -> d_g_ket_0!
  if (need_isdf) {
    pullback_fixed_isdf_state(dev, isdf_st, d_u0_all, nocc_sp, d_g_real_0);
  }
  add_real_to_ket(d_g_real_0, d_g_ket_0);

  // ===========================================================================
  // Step C: Out-of-Subspace Sternheimer PCG + In-Subspace DeltaGamma_par
  //         + Spin-Coupled Parent KS DFPT Z-Vector PCG + Final H_KS^ext Contraction
  // ===========================================================================
  {
    ArenaScope csc(ar);
    c64* d_u_tot = ar.alloc<c64>(len);
    out.sternheimer_iters = solve_sternheimer_bands_pcg(dev, ham_ks, nb, d_psi_0, d_eps_0, d_g_ket_0,
                                                        d_u_tot, cg_tol, max_cg_iter, out.sternheimer_res);
    LDFT_REQUIRE(out.sternheimer_res <= std::max(1.0e-7, 100.0 * cg_tol),
                 "TenXC v7 grad: Sternheimer PCG did not converge (res=" << out.sternheimer_res << ")");

    {
      ArenaScope isc(ar);
      c64* d_M = ar.alloc<c64>(static_cast<i64>(nks) * sf);
      gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0},
                   d_psi_0, npw, sw, d_g_ket_0, npw, sw, c64{0.0, 0.0}, d_M, nb, sf, nks);
      std::vector<c64> h_M(static_cast<std::size_t>(nks) * sf);
      dev.download(h_M.data(), d_M, h_M.size() * sizeof(c64));
      std::vector<c64> h_dg(static_cast<std::size_t>(nks) * sf, c64{0.0, 0.0});
      for (int ks = 0; ks < nks; ++ks) {
        const c64* Mk = h_M.data() + static_cast<std::size_t>(ks) * sf;
        c64* Dk = h_dg.data() + static_cast<std::size_t>(ks) * sf;
        for (int p = 0; p < nb; ++p) {
          Dk[p + p * nb] = c64{0.5 * h_d_eps_0[static_cast<std::size_t>(ks) * nb + p], 0.0};
          for (int q = 0; q < nb; ++q) {
            if (q == p) continue;
            const double de = eps[static_cast<std::size_t>(ks) * nb + p] - eps[static_cast<std::size_t>(ks) * nb + q];
            if (std::abs(de) > 1.0e-9) {
              const c64 num = Mk[q + p * nb] - conj(Mk[p + q * nb]);
              Dk[q + p * nb] = num * (0.5 / de);
            }
          }
        }
      }
      dev.upload(d_M, h_dg.data(), h_dg.size() * sizeof(c64));
      gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
                   d_psi_0, npw, sw, d_M, nb, sf, c64{1.0, 0.0}, d_u_tot, npw, sw, nks);
    }

    double* d_drho = ar.alloc<double>(ns_fft);
    double* d_dtau = has_ks_tau ? ar.alloc<double>(ns_fft) : nullptr;
    build_bilinear_density_tau(dev, wf, nspin, d_u_tot, nb, d_psi_0, nb, nb_sp, d_drho, d_dtau);
    if (has_ks_tau && d_dtau_extra_ks) {
      parallel_for(dev, ns_fft, [=] __device__(i64 i) { d_dtau[i] += d_dtau_extra_ks[i]; });
    }

    const int no_max = std::max(nocc_sp[0], nspin == 2 ? nocc_sp[1] : 0);
    const i64 so = static_cast<i64>(no_max) * npw;
    c64* d_z_occ = ar.alloc<c64>(static_cast<i64>(nks) * so);
    out.dfpt_iters = solve_dfpt_zvector_pcg(s, nspin, ham_ks, xc_ks, nb, nocc_sp, d_psi_0, d_eps_0,
                                            d_rho0, has_ks_tau ? d_tau0 : nullptr,
                                            d_drho, d_dtau, d_z_occ, cg_tol, max_cg_iter, out.dfpt_res);
    LDFT_REQUIRE(out.dfpt_res <= std::max(1.0e-7, 100.0 * cg_tol),
                 "TenXC v7 grad: parent KS DFPT Z-vector PCG did not converge (res=" << out.dfpt_res << ")");

    for (int sp = 0; sp < nspin; ++sp) {
      const i64 n_cp = static_cast<i64>(nocc_sp[sp]) * npw;
      if (n_cp <= 0) continue;
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        c64* dst = d_u_tot + static_cast<i64>(ks) * sw;
        const c64* src = d_z_occ + static_cast<i64>(ks) * so;
        parallel_for(dev, n_cp, [=] __device__(i64 i) { dst[i] += src[i]; });
      }
    }

    build_bilinear_density_tau(dev, wf, nspin, d_u_tot, nb, d_psi_0, nb, nb_sp, d_drho, d_dtau);
    if (has_ks_tau && d_dtau_extra_ks) {
      parallel_for(dev, ns_fft, [=] __device__(i64 i) { d_dtau[i] += d_dtau_extra_ks[i]; });
    }

    c64* d_drho_g = ar.alloc<c64>(ng_rho);
    spin_combine_to_g(dev, fine, nspin, d_drho, 1.0, d_drho_g);

    double* d_dvxc_ks = (s.ions->has_core() || (want_stress && has_ks_tau)) ? ar.alloc<double>(ns_fft) : nullptr;
    double* d_dvtau_ks = (has_ks_tau && (s.ions->has_core() || want_stress)) ? ar.alloc<double>(ns_fft) : nullptr;
    double ks_xc_cl6[6] = {};
    if (d_dvxc_ks || d_dvtau_ks || want_stress) {
      parent_ks_xc_directional(s, nspin, xc_ks, d_rho0, has_ks_tau ? d_tau0 : nullptr, d_drho, d_dtau,
                               d_dvxc_ks, d_dvtau_ks, want_stress ? ks_xc_cl6 : nullptr);
    }

    c64* d_dvxc_ks_g = nullptr;
    c64* d_dvtau_ks_g = nullptr;
    if (s.ions->has_core()) {
      const double inv_ns = 1.0 / static_cast<double>(nspin);
      d_dvxc_ks_g = ar.alloc<c64>(ng_rho);
      spin_combine_to_g(dev, fine, nspin, d_dvxc_ks, inv_ns, d_dvxc_ks_g);
      if (has_ks_tau) {
        d_dvtau_ks_g = ar.alloc<c64>(ng_rho);
        spin_combine_to_g(dev, fine, nspin, d_dvtau_ks, inv_ns, d_dvtau_ks_g);
      }
    }
    add_local_and_core_derivs(s, d_drho_g, d_dvxc_ks_g, d_dvtau_ks_g,
                              want_forces ? &forces : nullptr, want_stress ? dE_deps : nullptr);

    if (s.nonlocal->nproj() > 0) {
      ArenaScope nsc(ar);
      c64* d_y = ar.alloc<c64>(static_cast<i64>(nks) * s.nonlocal->nproj() * npw);
      build_bilinear_projector_adjoint(dev, full, *s.nonlocal, nspin, d_u_tot, nb, d_psi_0, nb, nb_sp, d_y);
      if (want_forces) add_projector_forces_g(dev, full, *s.nonlocal, nspin, s.nonlocal->d_table(), d_y, forces);
      if (want_stress) {
        double v6[6];
        s.nonlocal->contract_strain(*s.atoms, d_y, nspin, v6);
        for (int c = 0; c < 6; ++c) dE_deps[c] += v6[c];
      }
    }

    if (want_stress) {
      const double* kpg = full.d_kpg();
      const auto sk = reduce_sum<6>(dev, len, [=] __device__(i64 i, double* acc) {
        const int g = static_cast<int>(i % npw);
        const int ik = static_cast<int>(((i / npw) / nb) % nk);
        const double* q = kpg + (static_cast<i64>(ik) * npw + g) * 3;
        const double re = 2.0 * (d_u_tot[i].re * d_psi_0[i].re + d_u_tot[i].im * d_psi_0[i].im);
        acc[0] -= re * q[0] * q[0];
        acc[1] -= re * q[1] * q[1];
        acc[2] -= re * q[2] * q[2];
        acc[3] -= re * q[1] * q[2];
        acc[4] -= re * q[0] * q[2];
        acc[5] -= re * q[0] * q[1];
      });
      for (int c = 0; c < 6; ++c) dE_deps[c] += sk[c];

      add_bilinear_hartree_strain(dev, full, d_drho_g, d_rho0_g, 1.0, dE_deps);

      for (int c = 0; c < 6; ++c) dE_deps[c] += ks_xc_cl6[c];
      if (has_ks_tau) {
        double t1[6], t2[6];
        weighted_tau_strain(dev, wf, nspin, d_psi_0, nb, d_w_occ, d_dvtau_ks, t1);
        bilinear_tau_strain(dev, wf, nspin, d_u_tot, nb, d_psi_0, nb, nb_sp, d_vtau_ks, t2);
        for (int c = 0; c < 6; ++c) dE_deps[c] -= t1[c] + t2[c];
      }
    }
  }

  if (want_forces) {
    out.forces = forces;
    for (int a = 0; a < natoms; ++a)
      for (int c = 0; c < 3; ++c) LDFT_REQUIRE(std::isfinite(out.forces[a][c]), "TenXC v7 grad: nonfinite force");
  }
  if (want_stress) {
    out.stress = mat3_from6(dE_deps, -1.0 / vol);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) LDFT_REQUIRE(std::isfinite(out.stress.m[i][j]), "TenXC v7 grad: nonfinite stress");
  }
  return out;
}

}  // namespace ldft

extern "C" int ldft_system_tenxc_v7_derivatives(ldft_system* s, int sex_mode, int lr_mode, int mr_mode, int rse_mode,
                                                int ncore, int max_sex_iter, double etol, double gtol,
                                                double omega_x, double omega_lo, double omega_hi,
                                                double a_sr, double alpha_mr, double c_s, double vtau_floor,
                                                int nomega, double pcut_sigma, int n_mu, int use_isdf_pi, int flags,
                                                int want_forces, int want_stress, double cg_tol, int max_cg_iter,
                                                double* values, int* counts, double* forces_out, double* stress_out,
                                                double* diag_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(s != nullptr, "TenXC v7 grad: null system");
    LDFT_REQUIRE(values && counts, "TenXC v7 grad: missing energy output buffers");
    if (want_forces) LDFT_REQUIRE(forces_out != nullptr, "TenXC v7 grad: missing forces_out buffer");
    if (want_stress) LDFT_REQUIRE(stress_out != nullptr, "TenXC v7 grad: missing stress_out buffer");
    ldft::OnHomeGpuGrad on(s->sys);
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
    const auto res = ldft::periodic_tenxc_v7_derivatives(
        s->sys, opt, want_forces != 0, want_stress != 0,
        cg_tol > 0.0 ? cg_tol : 1.0e-11, max_cg_iter > 0 ? max_cg_iter : 200);
    std::copy(res.energy.values.begin(), res.energy.values.end(), values);
    std::copy(res.energy.counts.begin(), res.energy.counts.end(), counts);
    if (want_forces) {
      const int nat = static_cast<int>(res.forces.size());
      for (int a = 0; a < nat; ++a)
        for (int c = 0; c < 3; ++c) forces_out[3 * a + c] = res.forces[a][c];
    }
    if (want_stress) {
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) stress_out[3 * i + j] = res.stress.m[i][j];
    }
    if (diag_out) {
      diag_out[0] = static_cast<double>(res.sternheimer_iters);
      diag_out[1] = res.sternheimer_res;
      diag_out[2] = static_cast<double>(res.dfpt_iters);
      diag_out[3] = res.dfpt_res;
    }
  });
}

extern "C" int ldft_system_tenxc_v7_derivatives_fixed_isdf(
    ldft_system* s, int sex_mode, int lr_mode, int mr_mode, int rse_mode,
    int ncore, int max_sex_iter, double etol, double gtol,
    double omega_x, double omega_lo, double omega_hi,
    double a_sr, double alpha_mr, double c_s, double vtau_floor,
    int nomega, double pcut_sigma, int n_mu, int use_isdf_pi, int flags,
    int n_fixed_idx, const int* fixed_idx, int* out_idx_buf, int out_idx_cap,
    int want_forces, int want_stress, double cg_tol, int max_cg_iter,
    double* values, int* counts, double* forces_out, double* stress_out,
    double* diag_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(s != nullptr, "TenXC v7 grad: null system");
    LDFT_REQUIRE(values && counts, "TenXC v7 grad: missing energy output buffers");
    if (want_forces) LDFT_REQUIRE(forces_out != nullptr, "TenXC v7 grad: missing forces_out buffer");
    if (want_stress) LDFT_REQUIRE(stress_out != nullptr, "TenXC v7 grad: missing stress_out buffer");
    ldft::OnHomeGpuGrad on(s->sys);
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
    if (n_fixed_idx > 0) {
      LDFT_REQUIRE(fixed_idx != nullptr, "TenXC v7 grad: fixed_idx is null with n_fixed_idx > 0");
      opt.fixed_isdf_idx.assign(fixed_idx, fixed_idx + n_fixed_idx);
    }
    const auto res = ldft::periodic_tenxc_v7_derivatives(
        s->sys, opt, want_forces != 0, want_stress != 0,
        cg_tol > 0.0 ? cg_tol : 1.0e-11, max_cg_iter > 0 ? max_cg_iter : 200);
    std::copy(res.energy.values.begin(), res.energy.values.end(), values);
    std::copy(res.energy.counts.begin(), res.energy.counts.end(), counts);
    if (out_idx_buf && out_idx_cap > 0) {
      const int ncopy = std::min(out_idx_cap, static_cast<int>(res.energy.isdf_idx.size()));
      for (int i = 0; i < ncopy; ++i) out_idx_buf[i] = res.energy.isdf_idx[i];
    }
    if (want_forces) {
      const int nat = static_cast<int>(res.forces.size());
      for (int a = 0; a < nat; ++a)
        for (int c = 0; c < 3; ++c) forces_out[3 * a + c] = res.forces[a][c];
    }
    if (want_stress) {
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) stress_out[3 * i + j] = res.stress.m[i][j];
    }
    if (diag_out) {
      diag_out[0] = static_cast<double>(res.sternheimer_iters);
      diag_out[1] = res.sternheimer_res;
      diag_out[2] = static_cast<double>(res.dfpt_iters);
      diag_out[3] = res.dfpt_res;
    }
  });
}
