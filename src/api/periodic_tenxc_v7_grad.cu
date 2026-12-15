// Layer 5 (api): Exact analytic nuclear forces and Cauchy stress tensor for Periodic Plane-Wave
// TenXC v7 on closed-shell insulating periodic cells via reverse-mode adjoint differentiation
// and Kohn-Sham Sternheimer DFPT Z-vector relaxation.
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

// Closed-shell (nspin == 1) target SR-r2SCAN exchange + v7 UEG-matched SR-r2SCAN correlation
// on the fine grid `*s.grid`. Matches TenXcV7LocalOperator in periodic_tenxc_v7.cu bit-for-bit.
TargetSrXcOut eval_target_srxc_rks(System& s, const double* d_rho_val, const double* d_tau_val,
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

  double* d_rtot = ar.alloc<double>(n);
  parallel_for(dev, n, [=] __device__(i64 i) { d_rtot[i] = d_rho_val[i] + (rho_core ? rho_core[i] : 0.0); });

  c64* d_rg = ar.alloc<c64>(ng);
  double* d_grad = ar.alloc<double>(3 * n);
  fine.r_to_g(d_rtot, d_rg);
  fine.grad_g_to_r(d_rg, d_grad);

  double* d_h = d_vxc_out ? ar.alloc<double>(3 * n) : nullptr;
  const double mu_x = opt.omega_lo;
  const double ax = 1.0 - opt.a_sr;
  const double ac = 1.0;
  const double om_lo = opt.omega_lo;
  const double vt_floor = opt.vtau_floor;
  bool alpha_one_x = false;
  if (const char* env_ao = std::getenv("LOUPDFT_V7_ALPHA_ONE")) {
    if (std::atoi(env_ao) != 0) alpha_one_x = true;
  }
  constexpr double kCtfUnpol = 2.8712340001881911;

  const auto sums = reduce_sum<8>(dev, n, [=] __device__(i64 i, double* acc) {
    const double rt = d_rtot[i];
    const double tt = d_tau_val[i] + (tau_core ? tau_core[i] : 0.0);
    const double gx = d_grad[i], gy = d_grad[n + i], gz = d_grad[2 * n + i];
    const double sigma = gx * gx + gy * gy + gz * gz;

    double ex = 0.0, xr = 0.0, xs = 0.0, xt = 0.0;
    double ec = 0.0, cr = 0.0, cs = 0.0, ct = 0.0;
    if (alpha_one_x && rt > 1.0e-18) {
      const double r23 = cbrt(rt * rt);
      const double teff = sigma / (8.0 * rt) + kCtfUnpol * rt * r23;
      gto::xcg_sr_r2scan_x_ityh(rt, sigma, teff, mu_x, ex, xr, xs, xt);
      xr += xt * (-sigma / (8.0 * rt * rt) + (5.0 / 3.0) * kCtfUnpol * r23);
      xs += xt / (8.0 * rt);
      xt = 0.0;
    } else {
      gto::xcg_sr_r2scan_x_ityh(rt, sigma, tt, mu_x, ex, xr, xs, xt);
    }
    v7_ueg::sr_r2scan_c_v7_unpol(rt, sigma, tt, om_lo, 0, opt.omega_hi, opt.alpha_mr, ec, cr, cs, ct);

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

  if (d_vxc_out) {
    double* d_div = ar.alloc<double>(n);
    fine.div_r_to_g(d_h, d_rg);
    fine.g_to_r(d_rg, d_div);
    parallel_for(dev, n, [=] __device__(i64 i) { d_vxc_out[i] -= d_div[i]; });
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
// along (drho, dtau).
void target_srxc_directional(System& s, const double* d_rho0, const double* d_tau0,
                             const double* d_drho, const double* d_dtau,
                             const TenXcV7Options& opt,
                             double* d_dvxc, double* d_dvtau, double* d_strain6_out) {
  Device& dev = *s.dev;
  const i64 n = s.grid->nfft();
  if (d_dvxc) dev.zero(d_dvxc, static_cast<std::size_t>(n) * sizeof(double));
  if (d_dvtau) dev.zero(d_dvtau, static_cast<std::size_t>(n) * sizeof(double));
  if (d_strain6_out)
    for (int c = 0; c < 6; ++c) d_strain6_out[c] = 0.0;

  const double nr = field_max_abs(dev, n, d_drho);
  const double nt = d_dtau ? field_max_abs(dev, n, d_dtau) : 0.0;
  if (nr <= 1.0e-22 && nt <= 1.0e-22) return;

  const double r0_max = std::max(1.0e-6, field_max_abs(dev, n, d_rho0));
  const double t0_max = std::max(1.0e-6, field_max_abs(dev, n, d_tau0));
  double h = 1.0e30;
  if (nr > 1.0e-22) h = std::min(h, 5.0e-6 * r0_max / nr);
  if (nt > 1.0e-22) h = std::min(h, 5.0e-6 * t0_max / nt);
  const double inv_2h = 0.5 / h;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  double* rp = ar.alloc<double>(n);
  double* tp = ar.alloc<double>(n);
  double* vp = d_dvxc ? ar.alloc<double>(n) : nullptr;
  double* vtp = d_dvtau ? ar.alloc<double>(n) : nullptr;
  double* vm = d_dvxc ? ar.alloc<double>(n) : nullptr;
  double* vtm = d_dvtau ? ar.alloc<double>(n) : nullptr;

  parallel_for(dev, n, [=] __device__(i64 i) {
    rp[i] = d_rho0[i] + h * d_drho[i];
    tp[i] = d_tau0[i] + (d_dtau ? h * d_dtau[i] : 0.0);
  });
  // Differentiates the clamped F_tgt potential (vtau_clamped) used inside rSE;
  // Clairaut strain uses the exact unclamped energy strain of E_xc_sr only when clamping is inactive.
  const auto op = eval_target_srxc_rks(s, rp, tp, opt, vp, nullptr, vtp, d_strain6_out != nullptr);

  parallel_for(dev, n, [=] __device__(i64 i) {
    rp[i] = d_rho0[i] - h * d_drho[i];
    tp[i] = d_tau0[i] - (d_dtau ? h * d_dtau[i] : 0.0);
  });
  const auto om = eval_target_srxc_rks(s, rp, tp, opt, vm, nullptr, vtm, d_strain6_out != nullptr);

  if (d_dvxc) parallel_for(dev, n, [=] __device__(i64 i) { d_dvxc[i] = (vp[i] - vm[i]) * inv_2h; });
  if (d_dvtau) parallel_for(dev, n, [=] __device__(i64 i) { d_dvtau[i] = (vtp[i] - vtm[i]) * inv_2h; });
  if (d_strain6_out) {
    for (int c = 0; c < 6; ++c) d_strain6_out[c] = (op.strain6[c] - om.strain6[c]) * inv_2h;
  }
}

// Central directional derivative of parent KS XC potential (+ optional Clairaut strain derivative)
// along (drho, dtau), using an orbit-free XcGrid so arbitrary non-symmetric perturbations are exact.
void parent_ks_xc_directional(System& s, XcGrid& xc_ks, const double* d_rho0, const double* d_tau0,
                              const double* d_drho, const double* d_dtau,
                              double* d_dvxc, double* d_dvtau, double* d_strain6_out) {
  Device& dev = *s.dev;
  const i64 n = s.grid->nfft();
  const bool mgga = xc_ks.needs_tau();
  if (d_dvxc) dev.zero(d_dvxc, static_cast<std::size_t>(n) * sizeof(double));
  if (d_dvtau) dev.zero(d_dvtau, static_cast<std::size_t>(n) * sizeof(double));
  if (d_strain6_out)
    for (int c = 0; c < 6; ++c) d_strain6_out[c] = 0.0;

  const double nr = field_max_abs(dev, n, d_drho);
  const double nt = (mgga && d_dtau) ? field_max_abs(dev, n, d_dtau) : 0.0;
  if (nr <= 1.0e-22 && nt <= 1.0e-22) return;

  const double r0_max = std::max(1.0e-6, field_max_abs(dev, n, d_rho0));
  const double t0_max = (mgga && d_tau0) ? std::max(1.0e-6, field_max_abs(dev, n, d_tau0)) : 1.0;
  double h = 1.0e30;
  if (nr > 1.0e-22) h = std::min(h, 5.0e-6 * r0_max / nr);
  if (nt > 1.0e-22) h = std::min(h, 5.0e-6 * t0_max / nt);
  const double inv_2h = 0.5 / h;

  const bool has_core = s.ions->has_core();
  const double* rcore = has_core ? s.ions->rho_core_r() : nullptr;
  const double* tcore = (has_core && mgga) ? s.ions->tau_core_r() : nullptr;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  double* rp = ar.alloc<double>(n);
  double* tp = mgga ? ar.alloc<double>(n) : nullptr;
  double* vp = d_dvxc ? ar.alloc<double>(n) : nullptr;
  double* vtp = (mgga && d_dvtau) ? ar.alloc<double>(n) : nullptr;
  double* vm = d_dvxc ? ar.alloc<double>(n) : nullptr;
  double* vtm = (mgga && d_dvtau) ? ar.alloc<double>(n) : nullptr;
  double sp6[6] = {}, sm6[6] = {};

  parallel_for(dev, n, [=] __device__(i64 i) {
    rp[i] = d_rho0[i] + h * d_drho[i];
    if (tp) tp[i] = d_tau0[i] + (d_dtau ? h * d_dtau[i] : 0.0);
  });
  if (vp || vtp) xc_ks.evaluate(rp, rcore, vp, tp, vtp, tcore);
  if (d_strain6_out) xc_ks.strain_derivative(rp, rcore, sp6, tp, tcore);

  parallel_for(dev, n, [=] __device__(i64 i) {
    rp[i] = d_rho0[i] - h * d_drho[i];
    if (tp) tp[i] = d_tau0[i] - (d_dtau ? h * d_dtau[i] : 0.0);
  });
  if (vm || vtm) xc_ks.evaluate(rp, rcore, vm, tp, vtm, tcore);
  if (d_strain6_out) xc_ks.strain_derivative(rp, rcore, sm6, tp, tcore);

  if (d_dvxc) parallel_for(dev, n, [=] __device__(i64 i) { d_dvxc[i] = (vp[i] - vm[i]) * inv_2h; });
  if (mgga && d_dvtau) parallel_for(dev, n, [=] __device__(i64 i) { d_dvtau[i] = (vtp[i] - vtm[i]) * inv_2h; });
  if (d_strain6_out) {
    for (int c = 0; c < 6; ++c) d_strain6_out[c] = (sp6[c] - sm6[c]) * inv_2h;
  }
}

// Add linear Hartree potential dV_H[drho](r) into d_v_out(r) (zero G=0).
void add_hartree_potential(Device& dev, RhoGrid& fine, const double* d_drho, double* d_v_out) {
  const i64 n = fine.nfft(), ng = fine.ng();
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  c64* d_rg = ar.alloc<c64>(ng);
  double* d_vh = ar.alloc<double>(n);
  const double* g2v = fine.basis().d_rho_g2();
  fine.r_to_g(d_drho, d_rg);
  parallel_for(dev, ng, [=] __device__(i64 g) {
    const double g2 = g2v[g];
    d_rg[g] = (g2 > 1.0e-14) ? (d_rg[g] * (kFourPi / g2)) : c64{0.0, 0.0};
  });
  fine.g_to_r(d_rg, d_vh);
  parallel_for(dev, n, [=] __device__(i64 i) { d_v_out[i] += d_vh[i]; });
}

// =============================================================================
// Section 3: Bilinear Density/Tau, Tau-Strain, and External H_KS Contractions
// =============================================================================

// Compute exact bilinear response density & kinetic energy density on fine grid `*s.wfft`:
//   drho(r) = (1 / vol) * sum_{k, b < nuse} 2 Re(conj(u(r)) * psi(r))
//   dtau(r) = (1 / (2 vol)) * sum_{k, b < nuse} sum_a 2 Re(conj(d_a u(r)) * d_a psi(r))
void build_bilinear_density_tau(Device& dev, WaveFft& wf, const c64* d_u, int stride_u,
                                const c64* d_psi, int stride_psi, int nuse,
                                double* d_drho, double* d_dtau) {
  const PwBasis& wb = wf.basis();
  const int nk = wb.nk(), npw = wb.npw_pad();
  const i64 n = wf.nfft();
  const double inv_vol = 1.0 / wb.lattice().volume();
  dev.zero(d_drho, static_cast<std::size_t>(n) * sizeof(double));
  if (d_dtau) dev.zero(d_dtau, static_cast<std::size_t>(n) * sizeof(double));
  if (nuse <= 0) return;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const int bmax = std::max(1, wf.batch());
  c64* box = wf.buffer();
  c64* tmp_u = ar.alloc<c64>(static_cast<i64>(bmax) * n);

  for (int k = 0; k < nk; ++k) {
    for (int b0 = 0; b0 < nuse; b0 += bmax) {
      const int cnt = std::min(bmax, nuse - b0);
      const i64 wu = static_cast<i64>(k) * stride_u + b0;
      const i64 wp = static_cast<i64>(k) * stride_psi + b0;

      wf.to_real<double>(d_u, wu, cnt, stride_u);
      dev.copy(tmp_u, box, static_cast<std::size_t>(cnt) * n * sizeof(c64));
      wf.to_real<double>(d_psi, wp, cnt, stride_psi);
      parallel_for(dev, n, [=] __device__(i64 r) {
        double acc = 0.0;
        for (int j = 0; j < cnt; ++j) {
          const c64 u = tmp_u[j * n + r], p = box[j * n + r];
          acc += 2.0 * (u.re * p.re + u.im * p.im);
        }
        d_drho[r] += acc * inv_vol;
      });

      if (!d_dtau) continue;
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
          d_dtau[r] += acc * inv_vol;
        });
      }
    }
  }
  (void)npw;
}

// Compute bilinear anisotropic tau-strain integral:
//   out6[c] = (1/n) sum_r vtau(r) * sum_{k, b < nuse} Re[ conj(d_a u) d_b psi + conj(d_b u) d_a psi ]
// Matches Hamiltonian::tau_strain_gradient normalization (returns +int vtau T_resp, subtracted from dE/d eps).
void bilinear_tau_strain(Device& dev, WaveFft& wf, const c64* d_u, int stride_u,
                         const c64* d_psi, int stride_psi, int nuse,
                         const double* d_vtau, double out6[6]) {
  for (int c = 0; c < 6; ++c) out6[c] = 0.0;
  if (!d_vtau || nuse <= 0) return;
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

  for (int k = 0; k < nk; ++k) {
    for (int b0 = 0; b0 < nuse; b0 += bmax) {
      const int cnt = std::min(bmax, nuse - b0);
      const i64 wu = static_cast<i64>(k) * stride_u + b0;
      const i64 wp = static_cast<i64>(k) * stride_psi + b0;
      for (int a = 0; a < 3; ++a) {
        wf.to_real_grad(d_u, wu, cnt, stride_u, a);
        dev.copy(gu + static_cast<i64>(a) * bmax * n, box, static_cast<std::size_t>(cnt) * n * sizeof(c64));
        wf.to_real_grad(d_psi, wp, cnt, stride_psi, a);
        dev.copy(gp + static_cast<i64>(a) * bmax * n, box, static_cast<std::size_t>(cnt) * n * sizeof(c64));
      }
      const auto s = reduce_sum<6>(dev, n, [=] __device__(i64 r, double* acc) {
        const double vt = d_vtau[r] * inv_n;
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

// Compute weighted tau-strain integral for a single orbital set with arbitrary vtau field:
//   out6[c] = int vtau(r) * sum_{k, b} weight[k, b] Re[conj(d_a psi) d_b psi] d^3r
void weighted_tau_strain(Device& dev, WaveFft& wf, const c64* d_psi, int nb,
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

  for (int k = 0; k < nk; ++k) {
    for (int b0 = 0; b0 < nb; b0 += bmax) {
      const int cnt = std::min(bmax, nb - b0);
      const i64 wp = static_cast<i64>(k) * nb + b0;
      for (int a = 0; a < 3; ++a) {
        wf.to_real_grad(d_psi, wp, cnt, nb, a);
        dev.copy(gp + static_cast<i64>(a) * bmax * n, box, static_cast<std::size_t>(cnt) * n * sizeof(c64));
      }
      const auto s = reduce_sum<6>(dev, n, [=] __device__(i64 r, double* acc) {
        const double vt = d_vtau[r] * inv_n;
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

// Nonlocal projector force contraction (exact Forces::add_set_forces):
//   target[atom of q] -= 2 sum_k sum_G (k+G) Im[table_q(G) conj(y_q(G))]
void add_projector_forces_g(Device& dev, const PwBasis& wb, const NonlocalProjectors& nl,
                            const c64* table, const c64* y, std::vector<Vec3>& target) {
  const int nk = wb.nk(), npw = wb.npw_pad(), nproj = nl.nproj();
  if (nproj == 0) return;
  ArenaScope scope(dev.arena());
  double* d_g = dev.arena().alloc<double>(static_cast<i64>(nproj) * 3);
  const double* kpg = wb.d_kpg();
  reduce_rows_tiled_k<3>(dev, nproj, static_cast<i64>(nk) * npw, [=] __device__(i64 q, i64 col, double* acc) {
    const i64 ik = col / npw;
    const int g = static_cast<int>(col % npw);
    const c64 bq = table[(ik * nproj + q) * npw + g];
    const c64 yv = y[(ik * nproj + q) * npw + g];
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

// Build bilinear projector adjoint Y[nk][nproj][npw]:
//   Y_k = sum_{b < nuse} ( u_{k,b} (D B^H psi_{k,b})^H + psi_{k,b} (D B^H u_{k,b})^H )
// Contracting with add_projector_forces_g gives -d/dR [2 Re sum <u| V_nl |psi>],
// and nl.contract_strain(atoms, Y, 1, v6) gives +d/d eps [2 Re sum <u| V_nl |psi>].
void build_bilinear_projector_adjoint(Device& dev, const PwBasis& wb, const NonlocalProjectors& nl,
                                      const c64* d_u, int stride_u, const c64* d_psi, int stride_psi,
                                      int nuse, c64* d_y) {
  const int nk = wb.nk(), npw = wb.npw_pad(), nproj = nl.nproj();
  if (nproj == 0) return;
  dev.zero(d_y, static_cast<std::size_t>(nk) * nproj * npw * sizeof(c64));
  if (nuse <= 0) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 su = static_cast<i64>(stride_u) * npw;
  const i64 sp = static_cast<i64>(stride_psi) * npw;
  const i64 sb = static_cast<i64>(nproj) * nuse;
  const i64 st = static_cast<i64>(nproj) * npw;
  c64* pu = ar.alloc<c64>(static_cast<i64>(nk) * sb);
  c64* dpu = ar.alloc<c64>(static_cast<i64>(nk) * sb);
  c64* pp = ar.alloc<c64>(static_cast<i64>(nk) * sb);
  c64* dpp = ar.alloc<c64>(static_cast<i64>(nk) * sb);
  gemm_batched(dev, 'C', 'N', nproj, nuse, npw, c64{1.0, 0.0},
               nl.d_table(), npw, nl.table_stride(), d_u, npw, su, c64{0.0, 0.0}, pu, nproj, sb, nk);
  gemm_batched(dev, 'C', 'N', nproj, nuse, npw, c64{1.0, 0.0},
               nl.d_table(), npw, nl.table_stride(), d_psi, npw, sp, c64{0.0, 0.0}, pp, nproj, sb, nk);
  nl.apply_d(pu, dpu, static_cast<i64>(nk) * nuse, nuse);
  nl.apply_d(pp, dpp, static_cast<i64>(nk) * nuse, nuse);
  // Y = u * (dpp)^H + psi * (dpu)^H
  gemm_batched(dev, 'N', 'C', npw, nproj, nuse, c64{1.0, 0.0},
               d_u, npw, su, dpp, nproj, sb, c64{0.0, 0.0}, d_y, npw, st, nk);
  gemm_batched(dev, 'N', 'C', npw, nproj, nuse, c64{1.0, 0.0},
               d_psi, npw, sp, dpu, nproj, sb, c64{1.0, 0.0}, d_y, npw, st, nk);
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

// Compute closed-shell (nspin == 1) rSE energy AND Hermitian adjoint bar_F[nk][nb][nb]
// such that delta E_rSE = sum_k Tr(bar_F[k] * delta F_tgt[k]) (col-major: bar_F[p + q*nb] = bar_F_{pq}).
double rse_forward_and_pullback(Device& dev, const PwBasis& basis, int nb, int nocc, int rse_mode,
                                const c64* d_f_tgt, c64* d_bar_f) {
  const int nk = basis.nk();
  const i64 sf = static_cast<i64>(nb) * nb;
  const double g_s = 2.0;
  const auto& kw = basis.kweight();
  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  if (rse_mode == 1) {
    // Resummed rSE(inf): E = sum_k w_k g_s [ sum_{i < nocc} eps_tilde_i - sum_{i < nocc} F_{ii} ]
    // Exact derivative: bar_F[k] = w_k g_s * (U_occ * U_occ^H - P_occ)!
    c64* d_u = ar.alloc<c64>(static_cast<i64>(nk) * sf);
    double* d_ev = ar.alloc<double>(static_cast<i64>(nk) * nb);
    dev.copy(d_u, d_f_tgt, static_cast<std::size_t>(nk) * sf * sizeof(c64));
    heev_batched(dev, d_u, nb, d_ev, nk, false);

    std::vector<c64> h_f(static_cast<std::size_t>(nk) * sf);
    std::vector<double> h_ev(static_cast<std::size_t>(nk) * nb);
    dev.download(h_f.data(), d_f_tgt, h_f.size() * sizeof(c64));
    dev.download(h_ev.data(), d_ev, h_ev.size() * sizeof(double));
    double e_rse = 0.0;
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

    // d_bar_f[k] = U_k[:, 0:nocc] * U_k[:, 0:nocc]^H
    gemm_batched(dev, 'N', 'C', nb, nb, nocc, c64{1.0, 0.0},
                 d_u, nb, sf, d_u, nb, sf, c64{0.0, 0.0}, d_bar_f, nb, sf, nk);
    double* d_kw = ar.alloc<double>(nk);
    dev.upload(d_kw, kw.data(), static_cast<std::size_t>(nk) * sizeof(double));
    parallel_for(dev, static_cast<i64>(nk) * sf, [=] __device__(i64 idx) {
      const i64 k = idx / sf;
      const i64 loc = idx - k * sf;
      const i64 r = loc % nb, c = loc / nb;
      c64 v = d_bar_f[idx];
      if (r == c && r < nocc) v.re -= 1.0;
      d_bar_f[idx] = v * (d_kw[k] * g_s);
    });
    sym_herm(dev, d_bar_f, nb, nk);
    return e_rse;
  }

  // Semicanonical PT2 (rse_mode == 2):
  // E = sum_k w_k g_s sum_{i<no, a<nv} |F_tilde_{ia}|^2 / (e_{o,i} - e_{v,a})
  // Exact degeneracy-safe pullback:
  //   bar_F_ov = w_k g_s * U_o T U_v^H,  bar_F_vo = bar_F_ov^H,
  //   bar_F_oo = -w_k g_s * U_o T T^H U_o^H,  bar_F_vv = +w_k g_s * U_v T^H T U_v^H!
  const int no = nocc, nv = nb - nocc;
  dev.zero(d_bar_f, static_cast<std::size_t>(nk) * sf * sizeof(c64));
  if (no <= 0 || nv <= 0) return 0.0;

  const i64 oo = static_cast<i64>(no) * no, vv = static_cast<i64>(nv) * nv, ov = static_cast<i64>(no) * nv;
  c64* d_uo = ar.alloc<c64>(static_cast<i64>(nk) * oo);
  c64* d_uv = ar.alloc<c64>(static_cast<i64>(nk) * vv);
  double* d_eo = ar.alloc<double>(static_cast<i64>(nk) * no);
  double* d_ev = ar.alloc<double>(static_cast<i64>(nk) * nv);
  parallel_for(dev, static_cast<i64>(nk) * oo, [=] __device__(i64 idx) {
    const i64 k = idx / oo, loc = idx - k * oo;
    d_uo[idx] = d_f_tgt[k * sf + (loc / no) * nb + (loc % no)];
  });
  parallel_for(dev, static_cast<i64>(nk) * vv, [=] __device__(i64 idx) {
    const i64 k = idx / vv, loc = idx - k * vv;
    d_uv[idx] = d_f_tgt[k * sf + (no + loc / nv) * nb + (no + loc % nv)];
  });
  heev_batched(dev, d_uo, no, d_eo, nk, false);
  heev_batched(dev, d_uv, nv, d_ev, nk, false);

  c64* d_tmp = ar.alloc<c64>(static_cast<i64>(nk) * ov);
  c64* d_fov = ar.alloc<c64>(static_cast<i64>(nk) * ov);
  c64* d_T = ar.alloc<c64>(static_cast<i64>(nk) * ov);
  gemm_batched(dev, 'C', 'N', no, nv, no, c64{1.0, 0.0},
               d_uo, no, oo, d_f_tgt + static_cast<i64>(no) * nb, nb, sf, c64{0.0, 0.0}, d_tmp, no, ov, nk);
  gemm_batched(dev, 'N', 'N', no, nv, nv, c64{1.0, 0.0},
               d_tmp, no, ov, d_uv, nv, vv, c64{0.0, 0.0}, d_fov, no, ov, nk);
  double* d_kw = ar.alloc<double>(nk);
  dev.upload(d_kw, kw.data(), static_cast<std::size_t>(nk) * sizeof(double));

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

  // Back-transform blocks:
  //   bar_ov = U_o T U_v^H, bar_oo = -U_o (T T^H) U_o^H, bar_vv = +U_v (T^H T) U_v^H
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
    d_bar_f[idx] = v * s_k;
  });
  sym_herm(dev, d_bar_f, nb, nk);
  return esum[0];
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

// Compute RKS Iso-PGG w_pgg(r) and UEG f_ueg(r) fields + bookkeeping for exact pullback.
struct IsoUegState {
  double r_sum = 0.0;
  double z2_avg = 0.0;
  double r_max = 0.0;
  double eps_r = 0.0;
  i64 r_argmax = 0;
  double w_pgg_mean = 0.0;
};

IsoUegState compute_iso_ueg_rks_g(Device& dev, i64 nfft, const double* d_rho, const double* d_grad,
                                  const double* d_tau, double omega_lo, double c_s,
                                  double* d_z2, double* d_w_pgg, double* d_f_ueg) {
  IsoUegState st{};
  const auto sums = reduce_sum<2>(dev, nfft, [=] __device__(i64 i, double* acc) {
    const double rv = fmax(d_rho[i], 0.0);
    const double gx = d_grad[i], gy = d_grad[nfft + i], gz = d_grad[2 * nfft + i];
    const double sig = gx * gx + gy * gy + gz * gz;
    const double tau_w = (rv > 1.0e-25) ? (sig / (8.0 * rv)) : 0.0;
    const double tau_eff = fmax(d_tau[i], tau_w);
    const double z = (tau_eff > 1.0e-25) ? fmin(fmax(tau_w / tau_eff, 0.0), 1.0) : 1.0;
    const double z2 = z * z;
    d_z2[i] = z2;
    acc[0] += rv;
    acc[1] += rv * z2;
  });
  st.r_sum = sums[0];
  std::vector<double> h_rho(static_cast<std::size_t>(nfft));
  dev.download(h_rho.data(), d_rho, h_rho.size() * sizeof(double));
  st.r_max = 0.0;
  st.r_argmax = 0;
  for (i64 r = 0; r < nfft; ++r) {
    if (h_rho[r] > st.r_max) {
      st.r_max = h_rho[r];
      st.r_argmax = r;
    }
  }
  if (st.r_sum > 1.0e-12) {
    st.z2_avg = sums[1] / st.r_sum;
    st.eps_r = 1.0e-8 * st.r_max + 1.0e-30;
    const double eps_r = st.eps_r, z2_avg = st.z2_avg;
    const auto wsum = reduce_sum<1>(dev, nfft, [=] __device__(i64 i, double* acc) {
      const double rv = fmax(d_rho[i], 0.0);
      const double s_rho = rv / (rv + eps_r);
      const double w = s_rho * d_z2[i] + (1.0 - s_rho) * z2_avg;
      d_w_pgg[i] = w;
      acc[0] += w;
    });
    st.w_pgg_mean = wsum[0] / static_cast<double>(nfft);
  } else {
    parallel_for(dev, nfft, [=] __device__(i64 i) { d_w_pgg[i] = 1.0; });
    st.w_pgg_mean = 1.0;
  }

  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kSDenom = 4.0 * 9.5707798374837794;
  parallel_for(dev, nfft, [=] __device__(i64 i) {
    const double rtot = fmax(d_rho[i], 0.0);
    if (rtot <= 1.0e-14) {
      d_f_ueg[i] = 0.0;
      return;
    }
    const double gx = d_grad[i], gy = d_grad[nfft + i], gz = d_grad[2 * nfft + i];
    const double sig_t = gx * gx + gy * gy + gz * gz;
    const double r13 = cbrt(rtot);
    const double rs = fmin(fmax(kRsC / r13, 0.05), 50.0);
    const double f_plus = v7_ueg::f_xc_lr_ueg(rs, 0.0, omega_lo);
    const double r83 = rtot * rtot * r13 * r13;
    const double s2 = (rtot > 1.0e-16) ? fmin(sig_t / (kSDenom * r83), 1.0e6) : 1.0e6;
    const double gd_base = 1.0 + c_s * s2;
    const double grad_damp = 1.0 / (gd_base * gd_base);
    const double vf = rtot / (rtot + 1.0e-5);
    d_f_ueg[i] = (1.0 - d_z2[i]) * grad_damp * (vf * vf) * f_plus;
  });
  return st;
}

// Exact pullback from (d_bar_wpgg[nfft], d_bar_fueg[nfft], bar_w_pgg_mean) to
// functional potential (d_v_ker, d_vtau_ker) and explicit strain derivative dE_deps6[6].
void pullback_iso_ueg_rks_g(System& s, const IsoUegState& st,
                            const double* d_rho, const double* d_grad, const double* d_tau,
                            const double* d_z2, const double* d_bar_wpgg, const double* d_bar_fueg,
                            double bar_w_pgg_mean, double omega_lo, double c_s,
                            const c64* d_psi, int nb, const double* d_w_occ,
                            double* d_v_ker, double* d_vtau_ker, double* dE_deps6) {
  Device& dev = *s.dev;
  RhoGrid& fine = *s.grid;
  const i64 nfft = fine.nfft(), ng = fine.ng();
  const double dvol = s.lat.volume() / static_cast<double>(nfft);
  const double inv_dv = 1.0 / dvol;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_bw = ar.alloc<double>(nfft);
  const double mean_shift = bar_w_pgg_mean / static_cast<double>(nfft);
  parallel_for(dev, nfft, [=] __device__(i64 i) { d_bw[i] = d_bar_wpgg[i] + mean_shift; });

  double bar_z2_avg = 0.0, bar_eps_r = 0.0;
  if (st.r_sum > 1.0e-12) {
    const double eps_r = st.eps_r, z2_avg = st.z2_avg;
    const auto s2 = reduce_sum<2>(dev, nfft, [=] __device__(i64 i, double* acc) {
      const double rv = fmax(d_rho[i], 0.0);
      const double den = rv + eps_r;
      const double s_rho = rv / den;
      acc[0] += d_bw[i] * (1.0 - s_rho);
      acc[1] += d_bw[i] * (d_z2[i] - z2_avg) * (-rv / (den * den));
    });
    bar_z2_avg = s2[0];
    bar_eps_r = s2[1];
  }

  double* d_h_grad = ar.alloc<double>(3 * nfft);
  const double r_sum = st.r_sum, eps_r = st.eps_r, z2_avg = st.z2_avg;
  const i64 r_argmax = st.r_argmax;
  const bool have_rsum = (st.r_sum > 1.0e-12);
  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kSDenom = 4.0 * 9.5707798374837794;

  const auto st_acc = reduce_sum<6>(dev, nfft, [=] __device__(i64 i, double* acc) {
    const double rv = fmax(d_rho[i], 0.0);
    const double gx = d_grad[i], gy = d_grad[nfft + i], gz = d_grad[2 * nfft + i];
    const double sig = gx * gx + gy * gy + gz * gz;
    const double z2 = d_z2[i];

    double br = 0.0, bs = 0.0, bt = 0.0, bz2 = 0.0;

    // 1. From w_pgg(r)
    if (have_rsum) {
      const double den = rv + eps_r;
      const double s_rho = rv / den;
      bz2 += d_bw[i] * s_rho + bar_z2_avg * (rv / r_sum);
      if (d_rho[i] > 0.0) {
        br += d_bw[i] * (z2 - z2_avg) * (eps_r / (den * den)) + bar_z2_avg * ((z2 - z2_avg) / r_sum);
      }
      if (i == r_argmax && d_rho[i] > 0.0) br += 1.0e-8 * bar_eps_r;
    }

    // 2. From f_ueg(r) = (1 - z2) * grad_damp * vf^2 * f_plus(rs)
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
        const double drs_dr = -rs / (3.0 * rv);
        br += bf * (1.0 - z2) * grad_damp * vf2 * df_drs * drs_dr;
      }

      if (rv > 1.0e-16 && s2_raw < 1.0e6) {
        const double dgd_ds2 = -2.0 * c_s / (gd_base * gd_base * gd_base);
        const double b_s2 = bf * (1.0 - z2) * dgd_ds2 * vf2 * f_plus;
        bs += b_s2 / (kSDenom * r83);
        br += b_s2 * (-(8.0 / 3.0) * s2_raw / rv);
      }
    }

    // 3. From z2(rho, sig, tau) = (tau_w / tau_eff)^2 where tau_w = sig / (8 * rho)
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

  c64* d_dg = ar.alloc<c64>(ng);
  double* d_div = ar.alloc<double>(nfft);
  fine.div_r_to_g(d_h_grad, d_dg);
  fine.g_to_r(d_dg, d_div);
  parallel_for(dev, nfft, [=] __device__(i64 i) { d_v_ker[i] -= d_div[i]; });

  if (dE_deps6) {
    double t6[6];
    weighted_tau_strain(dev, *s.wfft, d_psi, nb, d_w_occ, d_vtau_ker, t6);
    for (int c = 0; c < 6; ++c) dE_deps6[c] += st_acc[c] - t6[c];
  }
}

// Spectral Daleckii-Krein pullback of RKS Dyson body:
//   E = -w_fac * Tr( (S V S) * f(S K1 S) ),   S = Pi^{1/2} (cutoff tol * max(1, p_max))
// Outputs exact Hermitian (bar_Pi, bar_V_diag, bar_K1) added to caller buffers!
double dyson_body_rks_forward_and_pullback(Device& dev, int ng, double w_fac,
                                           const c64* d_Pi, const double* d_vlr,
                                           const c64* d_V, const c64* d_K1,
                                           c64* d_bar_Pi, double* d_bar_V_diag, c64* d_bar_K1) {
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

  // 4. bar_V += S bar_A S (diagonal only), bar_K1 += S bar_X S
  if (d_bar_V_diag) {
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_S, ng, 0, d_barA, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    c64* d_bv = ar.alloc<c64>(nn);
    gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_S, ng, 0, c64{0.0, 0.0}, d_bv, ng, 0, 1);
    parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_bv[g + g * n64].re; });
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

double qmetric_quadrupole_forward_and_pullback(System& s, const c64* d_psi, int nb, int nocc,
                                               const Index& mesh, const std::vector<Index>& kpos,
                                               const std::vector<int>& kslot, double omega_lo,
                                               bool apply_quad, c64* d_g_ket, double* dE_deps6) {
  if (omega_lo <= 0.0 || nocc <= 0) return 0.0;
  Device& dev = *s.dev;
  const PwBasis& full = *s.basis;
  const int nk = full.nk(), npw = full.npw_pad();
  const i64 sw = static_cast<i64>(nb) * npw;
  const i64 s_sh = static_cast<i64>(nocc) * npw;
  const i64 sg = static_cast<i64>(nocc) * nocc;
  const double g_s = 2.0;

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
      // A_strained = A * (I + e)^T  (matches loupdft/pyref/ewald.py::strained!)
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
      // Note: for off-diagonal c >= 3, strained_lat applies symmetric 0.5*h on BOTH (a,b) and (b,a),
      // so dF/dh = (dF/d eps_ab) * (1/2) + (dF/d eps_ba) * (1/2) = dF/d eps_ab!
      // Wait: check test_g6_forces_stress.py! For e = 0.5*(E_ab + E_ba), sum_{ij} sigma_ij e_ij = sigma_ab,
      // and dE/dh = -vol * sigma_ab = dE/d eps_ab! YES!
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
          const double d1 = (p1[a][b] - m1[a][b]) / (2.0 * h1);
          const double d2 = (p2[a][b] - m2[a][b]) / (2.0 * h2);
          dchi_q[c][a][b] = (4.0 * d2 - d1) / 3.0;
        }
    }
  }

  // Build k-point shift maps matching compute_quantum_metric_v7 bit-for-bit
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

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  i32* d_map = ar.alloc<i32>(static_cast<i64>(nk) * npw);
  i32* d_kp = ar.alloc<i32>(nk);
  c64* d_sh = ar.alloc<c64>(static_cast<i64>(nk) * s_sh);
  c64* d_M = ar.alloc<c64>(static_cast<i64>(nk) * sg);
  c64* d_G = ar.alloc<c64>(static_cast<i64>(nk) * sg);
  double* d_lam = ar.alloc<double>(static_cast<i64>(nk) * nocc);

  std::vector<std::vector<i32>> all_maps(6, std::vector<i32>(static_cast<std::size_t>(nk) * npw, -1));
  std::vector<std::vector<i32>> all_kps(6, std::vector<i32>(nk));
  std::vector<double> h_lam(static_cast<std::size_t>(nk) * nocc);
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
    parallel_for(dev, static_cast<i64>(nk) * s_sh, [=] __device__(i64 i) {
      const i64 k = i / s_sh, rem = i - k * s_sh;
      const i64 b = rem / npw, g = rem - b * npw;
      const i32 gp = d_map[k * npw + g];
      d_sh[i] = (gp >= 0) ? d_psi[static_cast<i64>(d_kp[k]) * sw + b * npw + gp] : c64{0.0, 0.0};
    });
    gemm_batched(dev, 'C', 'N', nocc, nocc, npw, c64{1.0, 0.0},
                 d_psi, npw, sw, d_sh, npw, s_sh, c64{0.0, 0.0}, d_M, nocc, sg, nk);
    gemm_batched(dev, 'C', 'N', nocc, nocc, nocc, c64{1.0, 0.0},
                 d_M, nocc, sg, d_M, nocc, sg, c64{0.0, 0.0}, d_G, nocc, sg, nk);
    heev_batched(dev, d_G, nocc, d_lam, nk, false);
    dev.download(h_lam.data(), d_lam, h_lam.size() * sizeof(double));
    double sum_d = 0.0;
    for (int k = 0; k < nk; ++k)
      for (int i = 0; i < nocc; ++i)
        sum_d += -std::log(std::clamp(h_lam[static_cast<std::size_t>(k) * nocc + i], 1.0e-14, 1.0));
    y_step[d] = (g_s / static_cast<double>(nk)) * sum_d;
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

  // Explicit strain derivative:
  //   d(0.5 * sum qm[a][b] chi_q[a][b]) / d eps_c
  //   = 0.5 * sum qm[a][b] dchi_q[c][a][b] + 0.5 * sum (dqm[a][b]/deps_c) chi_q[a][b]
  // Under strain, A_{ia} -> A_{ia} + sum_mu A_{i,mu} eps_{mu, a}, so
  //   qm_{ab} -> qm_{ab} + sum_mu (eps_{a,mu} qm_{mu,b} + qm_{a,mu} eps_{mu,b})
  if (dE_deps6) {
    for (int c = 0; c < 6; ++c) {
      double acc = 0.0;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) acc += 0.5 * qm[a][b] * dchi_q[c][a][b];
      const int ea = kRow6[c], eb = kCol6[c];
      // For symmetric strain: sum_{a,b} 0.5 * (delta_{a,ea} qm_{eb,b} + ...) chi_q[a][b]
      // Note: sum_{a,b} (eps_{a,mu} qm_{mu,b} + qm_{a,mu} eps_{mu,b}) * (0.5 * chi_q[a][b])
      //     = sum_{a,mu} eps_{a,mu} * (qm * chi_q)_{mu, a}  (since both qm and chi_q are symmetric!)
      double s_qm = 0.0;
      for (int k = 0; k < 3; ++k) s_qm += 0.5 * (qm[ea][k] * chi_q[k][eb] + qm[eb][k] * chi_q[k][ea]);
      dE_deps6[c] += acc + s_qm;
    }
  }

  // Pullback to Ot[i][j] -> bar_y[0..5] -> d_g_ket!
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

  c64* d_Ginv = ar.alloc<c64>(static_cast<i64>(nk) * sg);
  c64* d_Gi = ar.alloc<c64>(static_cast<i64>(nk) * sg);
  c64* d_A = ar.alloc<c64>(static_cast<i64>(nk) * sg);
  c64* d_g_sh = ar.alloc<c64>(static_cast<i64>(nk) * s_sh);
  const i64 no64 = nocc;
  for (int d = 0; d < 6; ++d) {
    if (std::abs(bar_y[d]) <= 1.0e-18) continue;
    const auto& h_map = all_maps[d];
    const auto& h_kp = all_kps[d];
    dev.upload(d_map, h_map.data(), h_map.size() * sizeof(i32));
    dev.upload(d_kp, h_kp.data(), h_kp.size() * sizeof(i32));
    parallel_for(dev, static_cast<i64>(nk) * s_sh, [=] __device__(i64 i) {
      const i64 k = i / s_sh, rem = i - k * s_sh;
      const i64 b = rem / npw, g = rem - b * npw;
      const i32 gp = d_map[k * npw + g];
      d_sh[i] = (gp >= 0) ? d_psi[static_cast<i64>(d_kp[k]) * sw + b * npw + gp] : c64{0.0, 0.0};
    });
    gemm_batched(dev, 'C', 'N', nocc, nocc, npw, c64{1.0, 0.0},
                 d_psi, npw, sw, d_sh, npw, s_sh, c64{0.0, 0.0}, d_M, nocc, sg, nk);
    gemm_batched(dev, 'C', 'N', nocc, nocc, nocc, c64{1.0, 0.0},
                 d_M, nocc, sg, d_M, nocc, sg, c64{0.0, 0.0}, d_G, nocc, sg, nk);
    heev_batched(dev, d_G, nocc, d_lam, nk, false);

    // G^{-1} = U diag(1/lam) U^H, A = -(g_s/nk) * bar_y[d] * M * G^{-1}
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

    // d_g_ket[k, 0:nocc] += d_sh[k] * A_k^H
    gemm_batched(dev, 'N', 'C', npw, nocc, nocc, c64{1.0, 0.0},
                 d_sh, npw, s_sh, d_A, nocc, sg, c64{1.0, 0.0}, d_g_ket, npw, sw, nk);
    // d_g_sh[k] = d_psi[k, 0:nocc] * A_k, scatter via d_map into d_g_ket[kp, 0:nocc]!
    gemm_batched(dev, 'N', 'N', npw, nocc, nocc, c64{1.0, 0.0},
                 d_psi, npw, sw, d_A, nocc, sg, c64{0.0, 0.0}, d_g_sh, npw, s_sh, nk);
    // Build inverse map (kp -> k) per k so scatter is race-free (each kp appears once since step is a bijection!)
    for (int k = 0; k < nk; ++k) {
      const int kp = h_kp[k];
      const i32* d_mk = d_map + static_cast<i64>(k) * npw;
      const c64* src = d_g_sh + static_cast<i64>(k) * s_sh;
      c64* dst = d_g_ket + static_cast<i64>(kp) * sw;
      parallel_for(dev, s_sh, [=] __device__(i64 i) {
        const i64 b = i / npw, g = i - b * npw;
        const i32 gp = d_mk[g];
        if (gp >= 0) dst[b * npw + gp] += src[i];
      });
    }
  }
  return e_quad;
}

// =============================================================================
// Section 7: Sternheimer Out-of-Subspace PCG & Parent KS DFPT Z-Vector PCG
// =============================================================================

// Solve Q_k (H_KS - eps_{k,p}) Q_k |z^perp_{k,p}> = -Q_k |g_{k,p}> for ALL k and ALL p in [0, nb),
// where Q_k = I - sum_{q=0}^{nb-1} |psi_{k,q}><psi_{k,q}| (strictly SPD when eps_{nb} > eps_{nb-1}).
int solve_sternheimer_bands_pcg(Device& dev, Hamiltonian& ham_ks, int nb,
                                const c64* d_psi, const double* d_eps, const c64* d_g_ket,
                                c64* d_z_perp, double tol, int max_it, double& out_rmax) {
  const PwBasis& wb = ham_ks.basis();
  const int nk = wb.nk(), npw = wb.npw_pad();
  const i64 sw = static_cast<i64>(nb) * npw;
  const i64 sf = static_cast<i64>(nb) * nb;
  const i64 nvec = static_cast<i64>(nk) * nb;
  const i64 ntot = nvec * npw;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  c64* r = ar.alloc<c64>(ntot);
  c64* z = ar.alloc<c64>(ntot);
  c64* p = ar.alloc<c64>(ntot);
  c64* ap = ar.alloc<c64>(ntot);
  c64* cbuf = ar.alloc<c64>(static_cast<i64>(nk) * sf);
  double* rz = ar.alloc<double>(nvec);
  double* rzn = ar.alloc<double>(nvec);
  double* pap = ar.alloc<double>(nvec);
  double* rr = ar.alloc<double>(nvec);

  auto project_q = [&](c64* v) {
    gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0},
                 d_psi, npw, sw, v, npw, sw, c64{0.0, 0.0}, cbuf, nb, sf, nk);
    gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{-1.0, 0.0},
                 d_psi, npw, sw, cbuf, nb, sf, c64{1.0, 0.0}, v, npw, sw, nk);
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
      const i64 kg = (v / nb) * npw + (i % npw);
      if (fidx[kg] < 0) {
        out[i] = c64{0.0, 0.0};
        return;
      }
      const double diag = 0.25 + kin[kg] * (1.0 + fmax(0.0, mean[1])) + fmax(0.0, mean[0] - d_eps[v]);
      out[i] = in[i] * (1.0 / diag);
    });
    project_q(out);
  };

  auto apply_op = [&](const c64* in, c64* out) {
    ham_ks.apply<double>(in, out, nb);
    parallel_for(dev, ntot, [=] __device__(i64 i) { out[i] = out[i] - in[i] * d_eps[i / npw]; });
    project_q(out);
  };

  // Initialize z_perp = 0, r = -Q g_ket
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

// Solve the single symmetric SPD parent KS DFPT Z-vector linear system on the occupied subspace:
//   (1 / (w_k g_s)) Q_occ (H_KS - eps_{k,i}) Q_occ |z_occ_{k,i}> + Q_occ dV_Hxc[drho(z_occ), dtau(z_occ)] |psi_{k,i}>
//     = -Q_occ dV_Hxc[drho0, dtau0] |psi_{k,i}>
// where |z_occ> lives in range(Q_occ) for i = 0..nocc-1 (Baroni et al., RMP 73, 515 (2001)).
int solve_dfpt_zvector_pcg(System& s, Hamiltonian& ham_ks, XcGrid& xc_ks,
                           int nb, int nocc, const c64* d_psi, const double* d_eps,
                           const double* d_rho0, const double* d_tau0,
                           const double* d_drho0, const double* d_dtau0,
                           c64* d_z_occ, double tol, int max_it, double& out_res) {
  Device& dev = *s.dev;
  WaveFft& wf = *s.wfft;
  RhoGrid& fine = *s.grid;
  const PwBasis& wb = *s.basis;
  const int nk = wb.nk(), npw = wb.npw_pad();
  const i64 nfft = fine.nfft();
  const i64 sw = static_cast<i64>(nb) * npw;
  const i64 so = static_cast<i64>(nocc) * npw;
  const i64 soo = static_cast<i64>(nocc) * nocc;
  const i64 nvec = static_cast<i64>(nk) * nocc;
  const i64 ntot = nvec * npw;
  const bool has_tau = xc_ks.needs_tau();
  const double g_s = 2.0;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  // Compact copy of occupied wavefunctions psi_occ[nk][nocc][npw] and eps_occ[nk][nocc]
  c64* d_psi_occ = ar.alloc<c64>(ntot);
  double* d_eps_occ = ar.alloc<double>(nvec);
  double* d_inv_w = ar.alloc<double>(nvec);
  {
    std::vector<double> h_eps(static_cast<std::size_t>(nk) * nb);
    dev.download(h_eps.data(), d_eps, h_eps.size() * sizeof(double));
    std::vector<double> h_eo(nvec), h_iw(nvec);
    for (int k = 0; k < nk; ++k) {
      const double iw = 1.0 / (wb.kweight()[k] * g_s);
      for (int i = 0; i < nocc; ++i) {
        h_eo[k * nocc + i] = h_eps[k * nb + i];
        h_iw[k * nocc + i] = iw;
      }
    }
    dev.upload(d_eps_occ, h_eo.data(), h_eo.size() * sizeof(double));
    dev.upload(d_inv_w, h_iw.data(), h_iw.size() * sizeof(double));
    for (int k = 0; k < nk; ++k) {
      dev.copy(d_psi_occ + k * so, d_psi + k * sw, static_cast<std::size_t>(so) * sizeof(c64));
    }
  }

  c64* r = ar.alloc<c64>(ntot);
  c64* z = ar.alloc<c64>(ntot);
  c64* p = ar.alloc<c64>(ntot);
  c64* ap = ar.alloc<c64>(ntot);
  c64* vpsi = ar.alloc<c64>(ntot);
  c64* cbuf = ar.alloc<c64>(static_cast<i64>(nk) * soo);
  double* d_dr = ar.alloc<double>(nfft);
  double* d_dt = has_tau ? ar.alloc<double>(nfft) : nullptr;
  double* d_dv = ar.alloc<double>(nfft);
  double* d_dvt = has_tau ? ar.alloc<double>(nfft) : nullptr;

  auto project_q_occ = [&](c64* v) {
    gemm_batched(dev, 'C', 'N', nocc, nocc, npw, c64{1.0, 0.0},
                 d_psi_occ, npw, so, v, npw, so, c64{0.0, 0.0}, cbuf, nocc, soo, nk);
    gemm_batched(dev, 'N', 'N', npw, nocc, nocc, c64{-1.0, 0.0},
                 d_psi_occ, npw, so, cbuf, nocc, soo, c64{1.0, 0.0}, v, npw, so, nk);
  };

  auto apply_hxc_on_psi_occ = [&](const double* drho, const double* dtau, c64* out) {
    parent_ks_xc_directional(s, xc_ks, d_rho0, d_tau0, drho, dtau, d_dv, d_dvt, nullptr);
    add_hartree_potential(dev, fine, drho, d_dv);
    if (has_tau && ham_ks.tau_paired()) {
      wf.add_laplacian(d_dvt, d_dv, 0.25);
    }
    ham_ks.apply_potential<double>(d_psi_occ, out, nocc, d_dv, d_dvt);
    project_q_occ(out);
  };

  auto apply_dfpt_op = [&](const c64* x, c64* out) {
    ham_ks.apply<double>(x, out, nocc);
    parallel_for(dev, ntot, [=] __device__(i64 i) {
      const i64 v = i / npw;
      out[i] = (out[i] - x[i] * d_eps_occ[v]) * d_inv_w[v];
    });
    project_q_occ(out);
    build_bilinear_density_tau(dev, wf, x, nocc, d_psi_occ, nocc, nocc, d_dr, d_dt);
    apply_hxc_on_psi_occ(d_dr, d_dt, vpsi);
    parallel_for(dev, ntot, [=] __device__(i64 i) { out[i] += vpsi[i]; });
  };

  const double* mean = ham_ks.field_means();
  const double* kin = wb.d_kin();
  const i32* fidx = wb.d_fft_index();
  auto precond = [&](const c64* in, c64* out) {
    parallel_for(dev, ntot, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const i64 kg = (v / nocc) * npw + (i % npw);
      if (fidx[kg] < 0) {
        out[i] = c64{0.0, 0.0};
        return;
      }
      const double diag = (0.25 + kin[kg] * (1.0 + fmax(0.0, mean[1])) + fmax(0.0, mean[0] - d_eps_occ[v])) * d_inv_w[v];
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

  // Global preconditioned CG: RHS = -Q_occ dV_Hxc[drho0, dtau0] |psi_occ>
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
  LDFT_REQUIRE(!s.comm && !s.kwindows && s.davidson, "TenXC v7 grad: single-GPU resident wavefunctions required");
  LDFT_REQUIRE(!s.ultrasoft && !s.paw && !s.rs_proj, "TenXC v7 grad: norm-conserving reciprocal projectors required");
  LDFT_REQUIRE(!s.hubbard && !s.dipole && !s.coulomb_2d,
               "TenXC v7 grad: Hubbard U, slab dipole, and 2D Coulomb truncation are not yet supported");
  LDFT_REQUIRE(s.params.nspin == 1, "TenXC v7 grad: closed-shell insulating cells (nspin == 1) required");
  LDFT_REQUIRE(s.params.scf.smearing == Smearing::None && !s.use_symmetry,
               "TenXC v7 grad: requires insulating smearing=='none' and full uniform k-mesh (symmetry==False)");
  LDFT_REQUIRE(opt.sex_mode == 0,
               "TenXC v7 grad: dense insulating scope currently supports sex_mode == 0 ('frozen')");
  LDFT_REQUIRE(opt.mr_mode == 0,
               "TenXC v7 grad: MR-OS-Ring derivatives are not yet enabled (insulating pure LR-only scope)");
  LDFT_REQUIRE(opt.lr_mode == 0 || opt.lr_mode == 2 || opt.lr_mode == 3,
               "TenXC v7 grad: dense exact-FFT insulating scope supports lr_mode in {0 (drpa), 2 (pgg_ueg), 3 (iso_pgg)}");
  LDFT_REQUIRE(opt.use_isdf_pi != 1, "TenXC v7 grad: requires exact-FFT response (use_isdf_pi != 1)");
  LDFT_REQUIRE(opt.rse_mode == 1 || opt.rse_mode == 2, "TenXC v7 grad: rse_mode must be 1 (resum) or 2 (pt2)");
  LDFT_REQUIRE(!opt.include_exx_velocity, "TenXC v7 grad: include_exx_velocity must be false for sex_mode == 0");
  LDFT_REQUIRE(opt.omega_lo > 0.0 && std::isfinite(opt.omega_lo), "TenXC v7 grad: omega_lo must be positive");
  LDFT_REQUIRE(opt.nomega >= 4, "TenXC v7 grad: nomega must be >= 4");
  LDFT_REQUIRE(!s.grid_w, "TenXC v7 grad: single density/wavefunction grid required (ecut_rho == 4*ecut)");

  const auto mesh = uniform_kmesh_shape(s);
  const int nk = s.basis->nk(), nb = s.nbands, natoms = s.atoms->natoms();
  const double g_s = 2.0;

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

  // Verify strict closed-shell insulator with uniform integer nocc across all k-points
  const auto& occ = s.last_scf.occupations;
  const auto& eps = s.last_scf.eigenvalues;
  LDFT_REQUIRE(occ.size() == static_cast<std::size_t>(nk) * nb && eps.size() == occ.size(),
               "TenXC v7 grad: parent SCF eigenvalues/occupations mismatch");
  int nocc = -1;
  double homo = -1.0e30, lumo = 1.0e30;
  for (int k = 0; k < nk; ++k) {
    int cnt = 0;
    for (int b = 0; b < nb; ++b) {
      const double f = occ[static_cast<std::size_t>(k) * nb + b] / g_s;
      if (std::abs(f - 1.0) <= 1.0e-6 && b == cnt) {
        ++cnt;
        homo = std::max(homo, eps[static_cast<std::size_t>(k) * nb + b]);
      } else {
        LDFT_REQUIRE(std::abs(f) <= 1.0e-6, "TenXC v7 grad: fractional occupations detected; insulating cell required");
        lumo = std::min(lumo, eps[static_cast<std::size_t>(k) * nb + b]);
      }
    }
    if (nocc < 0) nocc = cnt;
    else LDFT_REQUIRE(cnt == nocc, "TenXC v7 grad: k-dependent nocc detected; insulating cell required");
  }
  LDFT_REQUIRE(nocc > 0 && nocc < nb, "TenXC v7 grad: need 0 < nocc < nbands");
  LDFT_REQUIRE(opt.ncore >= 0 && opt.ncore < nocc, "TenXC v7 grad: invalid ncore");
  LDFT_REQUIRE(lumo - homo > 1.0e-4, "TenXC v7 grad: zero/tiny parent KS band gap (" << (lumo - homo) << " Ha)");

  // Ensure full complex sphere is initialized BEFORE creating ArenaScope!
  Device& dev = *s.dev;
  if (s.gamma_real) s.ensure_full();
  s.nonlocal->update(*s.atoms);

  // Also get the exact reference TenXcV7Result (guarantees matching energy & counts struct; bands already polished)
  TenXcV7Options opt_fp64 = opt;
  opt_fp64.use_isdf_pi = 0;
  opt_fp64.polish_bands = false;
  const TenXcV7Result energy_res = periodic_tenxc_v7(s, opt_fp64);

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
  const i64 sw = static_cast<i64>(nb) * npw;
  const i64 sf = static_cast<i64>(nb) * nb;
  const i64 len = static_cast<i64>(nk) * sw;
  const double vol = s.lat.volume();
  const double inv_vol_nk = 1.0 / (vol * static_cast<double>(nk));

  std::vector<Vec3> forces(natoms, Vec3{{0.0, 0.0, 0.0}});
  double dE_deps[6] = {};

  Arena& ar = dev.arena();
  ArenaScope top_sc(ar);

  // 1. Expand parent wavefunctions to full complex sphere & build exact parent KS state
  const c64* d_psi = s.gamma_real ? s.expand_gamma(s.davidson->psi(), nb) : s.davidson->psi();
  double* d_eps = ar.alloc<double>(static_cast<i64>(nk) * nb);
  dev.upload(d_eps, eps.data(), eps.size() * sizeof(double));
  double* d_w_occ = ar.alloc<double>(static_cast<i64>(nk) * nb);
  std::vector<double> h_w_occ(static_cast<std::size_t>(nk) * nb, 0.0);
  std::vector<double> h_f_occ(static_cast<std::size_t>(nk) * nb, 0.0);
  for (int k = 0; k < nk; ++k) {
    for (int i = 0; i < nocc; ++i) {
      h_w_occ[static_cast<std::size_t>(k) * nb + i] = full.kweight()[k] * g_s;
      h_f_occ[static_cast<std::size_t>(k) * nb + i] = 1.0;
    }
  }
  dev.upload(d_w_occ, h_w_occ.data(), h_w_occ.size() * sizeof(double));

  // Build parent valence (rho0, grad0, tau0) on fine grid
  double* d_rho0 = ar.alloc<double>(nfft);
  double* d_tau0 = ar.alloc<double>(nfft);
  double* d_grad0 = ar.alloc<double>(3 * nfft);
  c64* d_rho0_g = ar.alloc<c64>(ng_rho);
  {
    DensityBuilder db(dev, wf, 1);
    db.set_tau_form(false);  // exact gradient form for tau0
    db.build<double>(d_psi, d_w_occ, nb, d_rho0, d_tau0, -1);
    fine.r_to_g(d_rho0, d_rho0_g);
    fine.grad_g_to_r(d_rho0_g, d_grad0);
  }

  // Orbit-free parent KS XcGrid & Hamiltonian consistent with (rho0, tau0)
  XcGrid xc_ks(dev, fine, s.xc_id, 1);
  xc_ks.set_vtau_floor(s.potential->xc().vtau_floor());
  xc_ks.set_alpha_reg(s.potential->xc().alpha_reg());
  const bool has_ks_tau = xc_ks.needs_tau();

  double* d_veff_ks = ar.alloc<double>(nfft);
  double* d_vtau_ks = has_ks_tau ? ar.alloc<double>(nfft) : nullptr;
  {
    // Build exact V_eff_ks = V_loc + V_H[rho0] + V_xc_ks[rho0, tau0]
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
    parallel_for(dev, nfft, [=] __device__(i64 i) { d_veff_ks[i] += d_vloc_h[i]; });
  }
  Hamiltonian ham_ks(dev, wf, *s.nonlocal, 1);
  ham_ks.set_tau_form(true);  // paired form required by Hamiltonian::apply_potential with dvtau
  ham_ks.set_potential(d_veff_ks, d_vtau_ks);

  // Total Wirtinger ket gradient d_g_ket[nk][nb][npw] and eigenvalue gradient h_d_eps[nk * nb]
  c64* d_g_ket = ar.alloc_zero<c64>(len);
  std::vector<double> h_d_eps(static_cast<std::size_t>(nk) * nb, 0.0);
  // Extra tau adjoint from meta-GGA velocity operator in q->0 head/wings (adds to drho0/dtau0 before DFPT!)
  double* d_dtau_extra = has_ks_tau ? ar.alloc_zero<double>(nfft) : nullptr;

  // ===========================================================================
  // Step A: Target Base Energy (E_base) & Exact Resummed / PT2 rSE Pullback
  // ===========================================================================
  {
    ArenaScope bsc(ar);
    // 1. Target local + SR-r2SCAN XC operator applied to ALL nb bands -> d_hpsi_tgt
    //    Keep BOTH unclamped d_vtau_sr_exact (exact variational derivative of E_xc_sr in E_base)
    //    and clamped d_vtau_sr (F_tgt operator inside rSE, matching TenXcV7LocalOperator).
    double* d_vxc_sr = ar.alloc<double>(nfft);
    double* d_vtau_sr_exact = ar.alloc<double>(nfft);
    double* d_vtau_sr = ar.alloc<double>(nfft);
    const auto sr_out = eval_target_srxc_rks(s, d_rho0, d_tau0, opt, d_vxc_sr, d_vtau_sr_exact, d_vtau_sr, want_stress);

    double* d_veff_tgt = ar.alloc<double>(nfft);
    {
      ArenaScope tsc(ar);
      c64* d_vh_g = ar.alloc<c64>(ng_rho);
      s.potential->hartree(d_rho0_g, d_vh_g);
      const c64* vi = s.ions->vloc_g();
      parallel_for(dev, ng_rho, [=] __device__(i64 g) { d_vh_g[g] = d_vh_g[g] + vi[g]; });
      fine.g_to_r(d_vh_g, d_veff_tgt);
      parallel_for(dev, nfft, [=] __device__(i64 i) { d_veff_tgt[i] += d_vxc_sr[i]; });
    }
    Hamiltonian ham_tgt(dev, wf, *s.nonlocal, 1);
    ham_tgt.set_tau_form(true);
    ham_tgt.set_potential(d_veff_tgt, d_vtau_sr);

    c64* d_hpsi_tgt = ar.alloc<c64>(len);
    ham_tgt.apply<double>(d_psi, d_hpsi_tgt, nb);

    // 2. Exact FP64 range-separated EXX action -(K_LR + a_sr * K_SR) on ALL nb bands
    //    AND exact E_base EXX strain derivative!
    //    Note: for energy & strain of E_base, weight is (0.5 * g_s * w_k) on A and (1.0) on B (with nocc bands);
    //    Wait: eval_bilinear_exx_fp64 computes -sum (1/nk) wA[ka,i] wB[kb,j] [v|d|^2 + chi|S|^2].
    //    For E_x = -(g_s / (2 nk^2)) sum_{ka,kb, i<no, j<no} [v|d|^2 + chi|S|^2]:
    //    Take wA = (0.5 * g_s / nk) for i < nocc (0 for virt), wB = 1.0 for j < nocc!
    //    And with scale_hA_by_wA = false, d_hA gets -(1/nk) sum_{kb, j<no} K |psi_{ka, p}> for ALL p < nb!
    //    EXACTLY matching F_tgt |psi_{ka, p}>!
    std::vector<double> wA_base(static_cast<std::size_t>(nk) * nb, 0.0);
    std::vector<double> wB_occ(static_cast<std::size_t>(nk) * nocc, 1.0);
    for (int k = 0; k < nk; ++k)
      for (int i = 0; i < nocc; ++i) wA_base[static_cast<std::size_t>(k) * nb + i] = 0.5 * g_s * full.kweight()[k];
    eval_bilinear_exx_fp64(dev, wf, full, mesh,
                           d_psi, nb, nb, wA_base,
                           d_psi, nb, nocc, wB_occ,
                           opt.omega_lo, 1.0, opt.a_sr,
                           d_hpsi_tgt, nb, /*scale_hA_by_wA=*/false,
                           want_stress ? dE_deps : nullptr);

    // 3. E_base ket gradient into d_g_ket (occupied bands only): g_ket[k, i] += (w_k * g_s) * hpsi_base[k, i]
    //    where hpsi_base uses UNCLAMPED d_vtau_sr_exact (exact variational derivative of E_xc_sr)!
    parallel_for(dev, len, [=] __device__(i64 i) {
      const i64 w = i / npw;
      const double ww = d_w_occ[w];
      if (ww != 0.0) d_g_ket[i] += d_hpsi_tgt[i] * ww;
    });
    {
      ArenaScope dsc(ar);
      double* d_dvt_clamp = ar.alloc<double>(nfft);
      parallel_for(dev, nfft, [=] __device__(i64 i) { d_dvt_clamp[i] = d_vtau_sr_exact[i] - d_vtau_sr[i]; });
      if (field_max_abs(dev, nfft, d_dvt_clamp) > 1.0e-18) {
        double* d_dv_clamp = ar.alloc_zero<double>(nfft);
        if (ham_tgt.tau_paired()) wf.add_laplacian(d_dvt_clamp, d_dv_clamp, 0.25);
        c64* d_vpsi = ar.alloc<c64>(len);
        ham_tgt.apply_potential<double>(d_psi, d_vpsi, nb, d_dv_clamp, d_dvt_clamp);
        parallel_for(dev, len, [=] __device__(i64 i) {
          const double ww = d_w_occ[i / npw];
          if (ww != 0.0) d_g_ket[i] += d_vpsi[i] * ww;
        });
      }
    }

    // 4. E_base explicit nuclear forces & strain derivatives
    if (want_forces || want_stress) {
      const auto ew = s.ions->ewald(*s.atoms);
      if (want_forces) {
        for (int a = 0; a < natoms; ++a)
          for (int c = 0; c < 3; ++c) forces[a][c] += ew.forces[a][c];
      }
      if (want_stress) add_mat3_to6(ew.stress, -vol, dE_deps);

      // Local ionic + target SR-XC NLCC core (unclamped d_vtau_sr_exact for E_base!)
      c64* d_vsr_g = nullptr;
      c64* d_vtsr_g = nullptr;
      if (s.ions->has_core()) {
        d_vsr_g = ar.alloc<c64>(ng_rho);
        d_vtsr_g = ar.alloc<c64>(ng_rho);
        fine.r_to_g(d_vxc_sr, d_vsr_g);
        fine.r_to_g(d_vtau_sr_exact, d_vtsr_g);
      }
      add_local_and_core_derivs(s, d_rho0_g, d_vsr_g, d_vtsr_g,
                                want_forces ? &forces : nullptr, want_stress ? dE_deps : nullptr);

      // Nonlocal projectors on occupied bands
      if (s.nonlocal->nproj() > 0) {
        ArenaScope nsc(ar);
        c64* d_y = ar.alloc<c64>(static_cast<i64>(nk) * s.nonlocal->nproj() * npw);
        projector_adjoint(dev, ham_tgt, *s.nonlocal, d_psi, d_w_occ, nb, 1, nullptr, d_y);
        if (want_forces) add_projector_forces_g(dev, full, *s.nonlocal, s.nonlocal->d_table(), d_y, forces);
        if (want_stress) {
          double v6[6];
          s.nonlocal->contract_strain(*s.atoms, d_y, 1, v6);
          for (int c = 0; c < 6; ++c) dE_deps[c] += v6[c];
        }
      }

      if (want_stress) {
        // Kinetic stress: dE_kin/deps = -sum w q_a q_b |c|^2
        const double* kpg = full.d_kpg();
        const auto sk = reduce_sum<6>(dev, len, [=] __device__(i64 i, double* acc) {
          const int g = static_cast<int>(i % npw);
          const i64 w = i / npw;
          const double ww = d_w_occ[w];
          if (ww == 0.0) return;
          const int ik = static_cast<int>(w / nb);
          const double* q = kpg + (static_cast<i64>(ik) * npw + g) * 3;
          const double c2 = ww * norm2(d_psi[i]);
          acc[0] -= c2 * q[0] * q[0];
          acc[1] -= c2 * q[1] * q[1];
          acc[2] -= c2 * q[2] * q[2];
          acc[3] -= c2 * q[1] * q[2];
          acc[4] -= c2 * q[0] * q[2];
          acc[5] -= c2 * q[0] * q[1];
        });
        for (int c = 0; c < 6; ++c) dE_deps[c] += sk[c];

        // Hartree stress (E_H = 0.5 * B_H[rho0, rho0])
        add_bilinear_hartree_strain(dev, full, d_rho0_g, d_rho0_g, 0.5, dE_deps);

        // Target SR-XC stress + anisotropic tau-strain (unclamped d_vtau_sr_exact for E_base!)
        double ts6[6];
        weighted_tau_strain(dev, wf, d_psi, nb, d_w_occ, d_vtau_sr_exact, ts6);
        for (int c = 0; c < 6; ++c) dE_deps[c] += sr_out.strain6[c] - ts6[c];
      }
    }

    // 5. rSE singles pullback: F_tgt = psi^H * hpsi_tgt -> bar_F
    c64* d_f_tgt = ar.alloc<c64>(static_cast<i64>(nk) * sf);
    c64* d_bar_f = ar.alloc<c64>(static_cast<i64>(nk) * sf);
    gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0},
                 d_psi, npw, sw, d_hpsi_tgt, npw, sw, c64{0.0, 0.0}, d_f_tgt, nb, sf, nk);
    sym_herm(dev, d_f_tgt, nb, nk);
    (void)rse_forward_and_pullback(dev, full, nb, nocc, opt.rse_mode, d_f_tgt, d_bar_f);

    // 5a. Direct rSE ket pullback: g_ket += hpsi_tgt * bar_F
    gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
                 d_hpsi_tgt, npw, sw, d_bar_f, nb, sf, c64{1.0, 0.0}, d_g_ket, npw, sw, nk);

    // 5b. Operator variation Tr(bar_F * dF_tgt) = 2 Re <0.5 * w_rse | dF_tgt | psi> where w_rse = psi * bar_F
    c64* d_half_w = ar.alloc<c64>(len);
    gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{0.5, 0.0},
                 d_psi, npw, sw, d_bar_f, nb, sf, c64{0.0, 0.0}, d_half_w, npw, sw, nk);
    double* d_dr_rse = ar.alloc<double>(nfft);
    double* d_dt_rse = ar.alloc<double>(nfft);
    build_bilinear_density_tau(dev, wf, d_half_w, nb, d_psi, nb, nb, d_dr_rse, d_dt_rse);

    // Hartree + target SR-XC kernel response into occupied d_g_ket + Clairaut SR-XC strain + NLCC
    double* d_dv_rse = ar.alloc<double>(nfft);
    double* d_dvt_rse = ar.alloc<double>(nfft);
    double sr_cl6[6] = {};
    target_srxc_directional(s, d_rho0, d_tau0, d_dr_rse, d_dt_rse, opt, d_dv_rse, d_dvt_rse,
                            want_stress ? sr_cl6 : nullptr);
    // Keep pure target SR-XC (dv_rse, dvt_rse) copy for NLCC core derivs before adding Hartree + lap!
    c64* d_dvsr_g = nullptr;
    c64* d_dvtsr_g = nullptr;
    if (s.ions->has_core()) {
      d_dvsr_g = ar.alloc<c64>(ng_rho);
      d_dvtsr_g = ar.alloc<c64>(ng_rho);
      fine.r_to_g(d_dv_rse, d_dvsr_g);
      fine.r_to_g(d_dvt_rse, d_dvtsr_g);
    }
    if (want_stress) {
      double t1[6], t2[6];
      weighted_tau_strain(dev, wf, d_psi, nb, d_w_occ, d_dvt_rse, t1);
      bilinear_tau_strain(dev, wf, d_half_w, nb, d_psi, nb, nb, d_vtau_sr, t2);
      for (int c = 0; c < 6; ++c) dE_deps[c] += sr_cl6[c] - t1[c] - t2[c];
    }

    add_hartree_potential(dev, fine, d_dr_rse, d_dv_rse);
    if (ham_tgt.tau_paired()) wf.add_laplacian(d_dvt_rse, d_dv_rse, 0.25);
    {
      ArenaScope vsc(ar);
      c64* d_vpsi = ar.alloc<c64>(len);
      ham_tgt.apply_potential<double>(d_psi, d_vpsi, nb, d_dv_rse, d_dvt_rse);
      parallel_for(dev, len, [=] __device__(i64 i) {
        const double ww = d_w_occ[i / npw];
        if (ww != 0.0) d_g_ket[i] += d_vpsi[i] * ww;
      });
    }

    // Explicit forces & strain of 2 Re <0.5 * w_rse | d^ext F_tgt | psi>
    c64* d_dr_rse_g = ar.alloc<c64>(ng_rho);
    fine.r_to_g(d_dr_rse, d_dr_rse_g);
    add_local_and_core_derivs(s, d_dr_rse_g, d_dvsr_g, d_dvtsr_g,
                              want_forces ? &forces : nullptr, want_stress ? dE_deps : nullptr);
    if (s.nonlocal->nproj() > 0) {
      ArenaScope nsc(ar);
      c64* d_y = ar.alloc<c64>(static_cast<i64>(nk) * s.nonlocal->nproj() * npw);
      build_bilinear_projector_adjoint(dev, full, *s.nonlocal, d_half_w, nb, d_psi, nb, nb, d_y);
      if (want_forces) add_projector_forces_g(dev, full, *s.nonlocal, s.nonlocal->d_table(), d_y, forces);
      if (want_stress) {
        double v6[6];
        s.nonlocal->contract_strain(*s.atoms, d_y, 1, v6);
        for (int c = 0; c < 6; ++c) dE_deps[c] += v6[c];
      }
    }
    if (want_stress) {
      // Bilinear kinetic & Hartree strain
      const double* kpg = full.d_kpg();
      const auto sk = reduce_sum<6>(dev, len, [=] __device__(i64 i, double* acc) {
        const int g = static_cast<int>(i % npw);
        const int ik = static_cast<int>((i / npw) / nb);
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
      add_bilinear_hartree_strain(dev, full, d_dr_rse_g, d_rho0_g, 1.0, dE_deps);
    }

    // 5c. EXX response & explicit EXX strain of Tr(bar_F * (-K_eff)):
    // Diagonalize bar_F[k] = V[k] diag(lam[k]) V[k]^H, phi[k] = psi[k] * V[k],
    // then -sum_{k,m} lam[k,m] <phi[k,m] | K_eff[psi_occ] | phi[k,m]> -> eval_bilinear_exx_fp64!
    {
      ArenaScope esc(ar);
      c64* d_V = ar.alloc<c64>(static_cast<i64>(nk) * sf);
      double* d_lam = ar.alloc<double>(static_cast<i64>(nk) * nb);
      dev.copy(d_V, d_bar_f, static_cast<std::size_t>(nk) * sf * sizeof(c64));
      heev_batched(dev, d_V, nb, d_lam, nk, false);
      c64* d_phi = ar.alloc<c64>(len);
      gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
                   d_psi, npw, sw, d_V, nb, sf, c64{0.0, 0.0}, d_phi, npw, sw, nk);
      std::vector<double> h_lam(static_cast<std::size_t>(nk) * nb);
      dev.download(h_lam.data(), d_lam, h_lam.size() * sizeof(double));
      // Notice: Tr(bar_F (-K)) = -sum_{ka, i<nocc} sum_{kb, m} (1/nk) * 1.0 * lam[kb, m] * [v|d|^2 + chi|S|^2]
      // Wait: d/d<psi_{ka, i}| gives -(1/nk) sum_{kb, m} lam[kb, m] K_eff[phi_{kb, m}] |psi_{ka, i}> into d_g_ket!
      // With wA = 1.0 on nocc bands, wB = h_lam on nb bands, scale_hA_by_wA = true -> EXACT!
      eval_bilinear_exx_fp64(dev, wf, full, mesh,
                             d_psi, nb, nocc, wB_occ,
                             d_phi, nb, nb, h_lam,
                             opt.omega_lo, 1.0, opt.a_sr,
                             d_g_ket, nb, /*scale_hA_by_wA=*/true,
                             want_stress ? dE_deps : nullptr);
    }
  }

  // ===========================================================================
  // Step B: Exact-FFT LR-ph-Dyson (dRPA / PGG+UEG / Iso-PGG) + q->0 Head/Wings
  //         + Marzari-Vanderbilt LR-EXX Quadrupole Pullback
  // ===========================================================================
  std::vector<Index> kpos;
  std::vector<int> kslot, neg_q;
  build_kmesh_tables_g(full, mesh, kpos, kslot, neg_q);

  // 1. Marzari-Vanderbilt LR-EXX quadrupole pullback
  if (opt.include_head_wings && opt.omega_lo > 0.0) {
    (void)qmetric_quadrupole_forward_and_pullback(s, d_psi, nb, nocc, mesh, kpos, kslot, opt.omega_lo,
                                                  opt.include_exx_quadrupole, d_g_ket,
                                                  want_stress ? dE_deps : nullptr);
  }

  // 2. Dynamic LR-ph-Dyson pullback
  {
    ArenaScope dsc(ar);
    const int n_dyn = opt.nomega;
    std::vector<double> omegas, w_omegas;
    make_freq_quadrature_g(n_dyn, 0.5, omegas, w_omegas);

    // Precompute velocity matrices if include_head_wings
    std::vector<c64> h_vel;
    if (opt.include_head_wings) {
      PeriodicRpaOptions popt{};
      popt.omega = opt.omega_lo;
      popt.ncore = opt.ncore;
      popt.nomega = 4;
      popt.pcut_sigma = opt.pcut_sigma;
      popt.include_head_wings = true;
      popt.include_exx_velocity = false;
      popt.vtau_on_wave_grid = false;
      popt.static_only = true;
      popt.save_vel = &h_vel;
      (void)periodic_rpa_gspace(s, s.davidson->psi(), eps.data(), occ.data(), nullptr,
                                has_ks_tau ? d_vtau_ks : nullptr, mesh, popt);
    }

    // Real-space Iso-PGG & UEG fields (needed for lr_mode in {2, 3})
    const bool need_iso_ueg = (opt.lr_mode == 2 || opt.lr_mode == 3);
    double* d_z2 = need_iso_ueg ? ar.alloc<double>(nfft) : nullptr;
    double* d_w_pgg = need_iso_ueg ? ar.alloc<double>(nfft) : nullptr;
    double* d_f_ueg = need_iso_ueg ? ar.alloc<double>(nfft) : nullptr;
    double* d_bar_wpgg = need_iso_ueg ? ar.alloc_zero<double>(nfft) : nullptr;
    double* d_bar_fueg = need_iso_ueg ? ar.alloc_zero<double>(nfft) : nullptr;
    double bar_w_pgg_mean = 0.0;
    IsoUegState iso_st{};
    if (need_iso_ueg) {
      iso_st = compute_iso_ueg_rks_g(dev, nfft, d_rho0, d_grad0, d_tau0, opt.omega_lo, opt.c_s,
                                     d_z2, d_w_pgg, d_f_ueg);
    }

    // Velocity adjoint matrix bar_v[3][nk][nb][nb] (col-major, Hermitian)
    std::vector<c64> h_bar_v(opt.include_head_wings ? static_cast<std::size_t>(3) * nk * sf : 0, c64{0.0, 0.0});

    // Real-space orbital cache & real-space ket-gradient accumulator d_g_real[nk][nb][nfft]
    c64* d_u_all = ar.alloc<c64>(static_cast<i64>(nk) * nb * nfft);
    c64* d_g_real = ar.alloc_zero<c64>(static_cast<i64>(nk) * nb * nfft);
    for (int k = 0; k < nk; ++k) {
      exchange_orbitals<c64>(dev, wf, d_psi, nb, k, 0, nb, d_u_all + static_cast<i64>(k) * nb * nfft);
    }

    const Lattice sphere_lat = s.have_basis_cell ? Lattice(s.basis_cell) : full.lattice();
    double pcut = opt.pcut_sigma * opt.omega_lo;
    const double est_ng = (kFourPi / 3.0) * (pcut * pcut * pcut) * sphere_lat.volume() / (kTwoPi * kTwoPi * kTwoPi);
    if (est_ng > 900.0) pcut = std::min(pcut, 6.2 * opt.omega_lo);

    const double head_scale = std::sqrt(kFourPi * inv_vol_nk);
    const double sqrt_inv_vol_nk = std::sqrt(inv_vol_nk);
    const double inv_4w2 = 0.25 / (opt.omega_lo * opt.omega_lo);
    const auto& kfrac = full.kfrac();

    // Loop over inversion-unique q-points (matches periodic_dyson_v7.cu)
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
      const LrSphereG sp_g = build_lr_sphere_g(full.lattice(), sphere_lat, q_frac, opt.omega_lo, pcut);
      const int ng = sp_g.ng();
      if (ng == 0 && !is_q0) continue;
      const bool do_hw = is_q0 && opt.include_head_wings;

      ArenaScope qsc(ar);
      const i64 n64 = ng, ngg = n64 * n64;

      // Build transitions for each k (closed-shell insulator: n < nocc, m >= nocc, AND n >= nocc, m < nocc!)
      struct KTransG {
        int kp = 0;
        std::vector<int> ns, ms;
        std::vector<double> df, de;
        std::vector<c64> h_head;  // [3 * nt] if do_hw
        std::vector<i32> sidx;    // [ng] FFT gather index
      };
      std::vector<KTransG> kts(nk);
      for (int k = 0; k < nk; ++k) {
        auto& kt = kts[k];
        kt.kp = kslot[shifted_code(kpos[k], kpos[qi], +1, mesh)];
        for (int n = opt.ncore; n < nb; ++n) {
          const double fn = (n < nocc) ? 1.0 : 0.0;
          const double en = eps[k * nb + n];
          for (int m = opt.ncore; m < nb; ++m) {
            const double fm = (m < nocc) ? 1.0 : 0.0;
            const double df = fn - fm;
            const double de = eps[kt.kp * nb + m] - en;
            if (std::abs(df) > 1.0e-12 && std::abs(de) > 1.0e-9) {
              kt.ns.push_back(n);
              kt.ms.push_back(m);
              kt.df.push_back(df);
              kt.de.push_back(de);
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
                const c64 vnm = h_vel[(static_cast<i64>(a) * nk + k) * sf + static_cast<i64>(kt.ms[t]) * nb + kt.ns[t]];
                kt.h_head[static_cast<std::size_t>(t) * 3 + a] = vnm * fac;
              }
            }
          }
        }
        if (ng > 0) {
          int fold[3];
          for (int d = 0; d < 3; ++d)
            fold[d] = static_cast<int>(std::llround(kfrac[kt.kp][d] - kfrac[k][d] - q_frac[d]));
          const auto dims = full.fft_dims();
          kt.sidx.resize(ng);
          for (int g = 0; g < ng; ++g) {
            const int i0 = wrap_mod(sp_g.miller[3 * g + 0] - fold[0], dims[0]);
            const int i1 = wrap_mod(sp_g.miller[3 * g + 1] - fold[1], dims[1]);
            const int i2 = wrap_mod(sp_g.miller[3 * g + 2] - fold[2], dims[2]);
            kt.sidx[g] = (i0 * dims[1] + i1) * dims[2] + i2;
          }
        }
      }

      // Build M_g[k][ng x nt] on host cache (or device per k) and accumulate Pi_dyn[n_dyn][ng x ng], H_dyn, W_dyn
      std::vector<std::vector<c64>> h_Mg(nk);
      c64* d_Pi_dyn = (ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(n_dyn) * ngg) : nullptr;
      c64* d_W_dyn = (do_hw && ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(n_dyn) * 3 * ng) : nullptr;
      std::vector<std::array<std::array<double, 3>, 3>> H_dyn(n_dyn);
      for (auto& m : H_dyn)
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) m[a][b] = 0.0;

      for (int k = 0; k < nk; ++k) {
        const auto& kt = kts[k];
        const int nt = static_cast<int>(kt.ns.size());
        if (nt == 0) continue;

        if (do_hw) {
          for (int t = 0; t < nt; ++t) {
            const double num = g_s * kt.df[t] * kt.de[t];
            if (num <= 0.0) continue;
            const double de2 = kt.de[t] * kt.de[t];
            for (int iw = 0; iw < n_dyn; ++iw) {
              const double wd = num / (de2 + omegas[iw] * omegas[iw]);
              for (int a = 0; a < 3; ++a) {
                const c64 ha = kt.h_head[3 * t + a];
                for (int b = 0; b < 3; ++b) {
                  const c64 hb = kt.h_head[3 * t + b];
                  H_dyn[iw][a][b] += wd * (ha.re * hb.re + ha.im * hb.im);
                }
              }
            }
          }
        }

        if (ng == 0) continue;
        ArenaScope ksc(ar);
        c64* d_Mg = ar.alloc<c64>(static_cast<i64>(ng) * nt);
        i32* d_sidx = ar.alloc<i32>(ng);
        dev.upload(d_sidx, kt.sidx.data(), kt.sidx.size() * sizeof(i32));
        const int bmax = std::max(1, wf.batch());
        c64* box = wf.buffer();
        const double inv_nf = 1.0 / static_cast<double>(nfft);
        i32* d_nc = ar.alloc<i32>(bmax);
        i32* d_mc = ar.alloc<i32>(bmax);
        const c64* uL = d_u_all + static_cast<i64>(k) * nb * nfft;
        const c64* uR = d_u_all + static_cast<i64>(kt.kp) * nb * nfft;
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
            const i64 g = idx % n64, j = idx / n64;
            dst[idx] = box[j * nfft + d_sidx[g]] * inv_nf;
          });
        }
        h_Mg[k].resize(static_cast<std::size_t>(ng) * nt);
        dev.download(h_Mg[k].data(), d_Mg, h_Mg[k].size() * sizeof(c64));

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
        c64* d_Msc = ar.alloc<c64>(static_cast<i64>(ng) * nt);
        c64* d_hd = do_hw ? ar.alloc<c64>(3LL * nt) : nullptr;
        c64* d_hsc = do_hw ? ar.alloc<c64>(3LL * nt) : nullptr;
        if (do_hw) dev.upload(d_hd, kt.h_head.data(), kt.h_head.size() * sizeof(c64));
        const double hw_rat = sqrt_inv_vol_nk / inv_vol_nk;
        for (int iw = 0; iw < n_dyn; ++iw) {
          const double* dw = d_wd + static_cast<i64>(iw) * nt;
          parallel_for(dev, n64 * nt, [=] __device__(i64 idx) { d_Msc[idx] = d_Mg[idx] * dw[idx / n64]; });
          gemm_batched(dev, 'N', 'C', ng, ng, nt, c64{1.0, 0.0},
                       d_Msc, ng, 0, d_Mg, ng, 0, c64{1.0, 0.0}, d_Pi_dyn + static_cast<i64>(iw) * ngg, ng, 0, 1);
          if (do_hw) {
            parallel_for(dev, 3LL * nt, [=] __device__(i64 idx) { d_hsc[idx] = d_hd[idx] * (dw[idx / 3] * hw_rat); });
            gemm_batched(dev, 'N', 'C', 3, ng, nt, c64{1.0, 0.0},
                         d_hsc, 3, 0, d_Mg, ng, 0, c64{1.0, 0.0}, d_W_dyn + static_cast<i64>(iw) * 3 * ng, 3, 0, 1);
          }
        }
      }
      if (d_Pi_dyn) sym_herm(dev, d_Pi_dyn, ng, n_dyn);

      // Build G-space kernel matrices V, W_iso, F_ueg, K1, and (if do_hw && lr_mode >= 2) K_ch_sq = sqrt((K1)_+)
      double* d_vlr = (ng > 0) ? ar.alloc<double>(ng) : nullptr;
      c64* d_V = (ng > 0) ? ar.alloc_zero<c64>(ngg) : nullptr;
      c64* d_V_sq = (ng > 0) ? ar.alloc_zero<c64>(ngg) : nullptr;
      c64* d_W_iso = (ng > 0 && need_iso_ueg) ? ar.alloc<c64>(ngg) : nullptr;
      c64* d_K1 = (ng > 0 && need_iso_ueg) ? ar.alloc<c64>(ngg) : nullptr;
      c64* d_K1_eigU = (ng > 0 && need_iso_ueg && do_hw) ? ar.alloc<c64>(ngg) : nullptr;
      double* d_K1_ev = (ng > 0 && need_iso_ueg && do_hw) ? ar.alloc<double>(ng) : nullptr;
      c64* d_K_ch_sq = (ng > 0 && need_iso_ueg && do_hw) ? ar.alloc<c64>(ngg) : nullptr;

      if (ng > 0) {
        dev.upload(d_vlr, sp_g.v_lr.data(), static_cast<std::size_t>(ng) * sizeof(double));
        parallel_for(dev, n64, [=] __device__(i64 g) {
          d_V[g + g * n64] = c64{d_vlr[g], 0.0};
          d_V_sq[g + g * n64] = c64{sqrt(d_vlr[g]), 0.0};
        });
        if (need_iso_ueg) {
          ArenaScope ksc(ar);
          i32* d_mil = ar.alloc<i32>(3LL * ng);
          dev.upload(d_mil, sp_g.miller.data(), sp_g.miller.size() * sizeof(i32));
          c64* d_Fueg = ar.alloc<c64>(ngg);
          c64* d_Wsc = ar.alloc<c64>(ngg);
          c64* d_Fpgg = ar.alloc<c64>(ngg);
          if (opt.lr_mode == 2) build_field_toeplitz_g(dev, wf.fft(), d_f_ueg, d_mil, ng, d_Fueg);
          else dev.zero(d_Fueg, static_cast<std::size_t>(ngg) * sizeof(c64));
          build_field_toeplitz_g(dev, wf.fft(), d_w_pgg, d_mil, ng, d_W_iso);
          parallel_for(dev, ngg, [=] __device__(i64 idx) { d_Wsc[idx] = d_W_iso[idx] * (-d_vlr[idx / n64]); });
          gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_Wsc, ng, 0, d_W_iso, ng, 0, c64{0.0, 0.0}, d_Fpgg, ng, 0, 1);
          sym_herm(dev, d_Fpgg, ng, 1);
          parallel_for(dev, ngg, [=] __device__(i64 i) { d_K1[i] = d_V[i] + d_Fpgg[i] * 0.5 + d_Fueg[i]; });
          sym_herm(dev, d_K1, ng, 1);
          if (do_hw) {
            dev.copy(d_K1_eigU, d_K1, static_cast<std::size_t>(ngg) * sizeof(c64));
            heev_batched(dev, d_K1_eigU, ng, d_K1_ev, 1, false);
            double lmax = 1.0;
            dev.download(&lmax, d_K1_ev + (ng - 1), sizeof(double));
            const double kcut = 1.0e-13 * std::max(1.0, lmax);
            c64* d_ks = ar.alloc<c64>(ngg);
            parallel_for(dev, ngg, [=] __device__(i64 idx) {
              const double ev = d_K1_ev[idx / n64];
              d_ks[idx] = d_K1_eigU[idx] * ((ev > kcut) ? sqrt(sqrt(ev)) : 0.0);
            });
            gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_ks, ng, 0, d_ks, ng, 0, c64{0.0, 0.0}, d_K_ch_sq, ng, 0, 1);
            sym_herm(dev, d_K_ch_sq, ng, 1);
          }
        }
      }

      // Adjoint accumulators for this q-point
      c64* d_bar_Pi_dyn = (ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(n_dyn) * ngg) : nullptr;
      c64* d_bar_W_dyn = (do_hw && ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(n_dyn) * 3 * ng) : nullptr;
      double* d_bar_V_diag = (ng > 0) ? ar.alloc_zero<double>(ng) : nullptr;
      c64* d_bar_K1 = (ng > 0 && need_iso_ueg) ? ar.alloc_zero<c64>(ngg) : nullptr;
      c64* d_bar_Kch_sq = (ng > 0 && need_iso_ueg && do_hw) ? ar.alloc_zero<c64>(ngg) : nullptr;
      std::vector<std::array<std::array<double, 3>, 3>> bar_H_dyn(n_dyn);
      for (auto& m : bar_H_dyn)
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) m[a][b] = 0.0;

      // Per-frequency body + head/wings pullback
      for (int iw = 0; iw < n_dyn; ++iw) {
        const double w_fac = q_weight * w_omegas[iw];
        const c64* d_Pi_w = d_Pi_dyn ? (d_Pi_dyn + static_cast<i64>(iw) * ngg) : nullptr;
        c64* d_bPi_w = d_bar_Pi_dyn ? (d_bar_Pi_dyn + static_cast<i64>(iw) * ngg) : nullptr;

        if (ng > 0) {
          if (opt.lr_mode == 0) {
            (void)drpa_body_forward_and_pullback(dev, ng, w_fac, d_Pi_w, d_vlr, d_bPi_w, d_bar_V_diag);
          } else {
            (void)dyson_body_rks_forward_and_pullback(dev, ng, w_fac, d_Pi_w, d_vlr, d_V, d_K1,
                                                      d_bPi_w, d_bar_V_diag, d_bar_K1);
          }
        }

        // Exact q -> 0 optical head & local-field wings pullback
        if (do_hw) {
          ArenaScope hwsc(ar);
          double H_w[3][3];
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) H_w[a][b] = 0.5 * (H_dyn[iw][a][b] + H_dyn[iw][b][a]);

          const c64* d_W_w = d_W_dyn ? (d_W_dyn + static_cast<i64>(iw) * 3 * ng) : nullptr;
          c64* d_bW_w = d_bar_W_dyn ? (d_bar_W_dyn + static_cast<i64>(iw) * 3 * ng) : nullptr;

          // Helper: spectral Schur complement L = Re(W_S * M^{-1} * W_S^H) returning Y = M^{-1} W_S^H (ng x 3)
          auto schur_fwd = [&](const c64* d_S_mat, const c64* d_W_in, double w_scale,
                               double L_out[3][3], c64* d_Y_out) {
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) L_out[a][b] = 0.0;
            if (ng == 0 || !d_W_in) return;
            ArenaScope ssc(ar);
            c64* d_tmp = ar.alloc<c64>(ngg);
            c64* d_M = ar.alloc<c64>(ngg);
            c64* d_WS = ar.alloc<c64>(3LL * ng);
            double* d_ev = ar.alloc<double>(ng);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_S_mat, ng, 0, d_Pi_w, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_S_mat, ng, 0, c64{0.0, 0.0}, d_M, ng, 0, 1);
            parallel_for(dev, n64, [=] __device__(i64 g) { d_M[g + g * n64].re += 1.0; });
            sym_herm(dev, d_M, ng, 1);
            heev_batched(dev, d_M, ng, d_ev, 1, false);  // d_M = U_M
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
          c64* d_Y_rpa = (ng > 0) ? ar.alloc<c64>(3LL * ng) : nullptr;
          c64* d_Y_px = (ng > 0 && need_iso_ueg) ? ar.alloc<c64>(3LL * ng) : nullptr;
          schur_fwd(d_V_sq, d_W_w, 1.0, L_rpa, d_Y_rpa);
          double A_rpa[3][3];
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) A_rpa[a][b] = H_w[a][b] - L_rpa[a][b];

          double h_fac = 1.0;
          double A_dys[3][3];
          if (opt.lr_mode == 0) {
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) A_dys[a][b] = A_rpa[a][b];
          } else {
            h_fac = std::max(0.0, 1.0 - 0.5 * iso_st.w_pgg_mean * iso_st.w_pgg_mean);
            schur_fwd(d_K_ch_sq, d_W_w, std::sqrt(h_fac), L_px, d_Y_px);
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) A_dys[a][b] = h_fac * H_w[a][b] - L_px[a][b];
          }

          // Lebedev 13-direction pullback -> bar_H, bar_A_rpa, bar_A_dys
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
              // w_fac * dir.w * (log1p(xAr) - xH)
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

          // Helper: pull symmetric bar_L[3][3] back through Schur complement (S, W_in, w_scale, Y)
          auto schur_bwd = [&](const double bar_L[3][3], const c64* d_S_mat, const c64* d_W_in,
                               double w_scale, const c64* d_Y, bool is_diag_V, c64* d_bar_S_out) {
            if (ng == 0 || !d_W_in || !d_Y) return;
            ArenaScope ssc(ar);
            c64 h_bL[9];
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) h_bL[a + 3 * b] = c64{bar_L[a][b], 0.0};
            c64* d_bL = ar.alloc<c64>(9);
            dev.upload(d_bL, h_bL, 9 * sizeof(c64));

            // bar_WS = bar_L * Y^H (3 x ng, Wirtinger)
            c64* d_bWS = ar.alloc<c64>(3LL * ng);
            gemm_batched(dev, 'N', 'C', 3, ng, 3, c64{1.0, 0.0}, d_bL, 3, 0, d_Y, ng, 0, c64{0.0, 0.0}, d_bWS, 3, 0, 1);
            // bar_W += w_scale * bar_WS * S
            gemm_batched(dev, 'N', 'N', 3, ng, ng, c64{w_scale, 0.0}, d_bWS, 3, 0, d_S_mat, ng, 0, c64{1.0, 0.0}, d_bW_w, 3, 0, 1);

            // bar_M = -Y * bar_L * Y^H (ng x ng Hermitian)
            c64* d_YbL = ar.alloc<c64>(3LL * ng);
            c64* d_bM = ar.alloc<c64>(ngg);
            gemm_batched(dev, 'N', 'N', ng, 3, 3, c64{-1.0, 0.0}, d_Y, ng, 0, d_bL, 3, 0, c64{0.0, 0.0}, d_YbL, ng, 0, 1);
            gemm_batched(dev, 'N', 'C', ng, ng, 3, c64{1.0, 0.0}, d_YbL, ng, 0, d_Y, ng, 0, c64{0.0, 0.0}, d_bM, ng, 0, 1);
            sym_herm(dev, d_bM, ng, 1);

            // bar_Pi += S * bar_M * S
            c64* d_tmp = ar.alloc<c64>(ngg);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_S_mat, ng, 0, d_bM, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_S_mat, ng, 0, c64{1.0, 0.0}, d_bPi_w, ng, 0, 1);

            // Pullback to S:
            //   d_bar_S = bar_M * S * Pi + Pi * S * bar_M + w_scale * (W^H * bar_WS + bar_WS^H * W)
            // Note: check factor on W^H bar_WS!
            //   delta L_W = 2 Re Tr(bar_WS^H * w_scale * W * dS) = Tr( [w_scale * (W^H bar_WS + bar_WS^H W)] * dS )!
            //   EXACT! (For diagonal V: dS_{gg} = dV_g / (2 sqrt(V_g)), so bar_V_diag[g] = 0.5 * bar_S[g,g].re / sqrt(V_g)!)
            c64* d_bS = ar.alloc<c64>(ngg);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_bM, ng, 0, d_S_mat, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_Pi_w, ng, 0, c64{0.0, 0.0}, d_bS, ng, 0, 1);
            gemm_batched(dev, 'C', 'N', ng, ng, 3, c64{w_scale, 0.0}, d_W_in, 3, 0, d_bWS, 3, 0, c64{1.0, 0.0}, d_bS, ng, 0, 1);
            // Add conjugate transpose
            if (is_diag_V) {
              parallel_for(dev, n64, [=] __device__(i64 g) {
                // d_bS + d_bS^H has diagonal 2 * d_bS[g,g].re; divided by 2*sqrt(vlr[g]) = d_bS[g,g].re / sqrt(vlr[g])!
                d_bar_V_diag[g] += d_bS[g + g * n64].re / sqrt(d_vlr[g]);
              });
            } else if (d_bar_S_out) {
              parallel_for(dev, ngg, [=] __device__(i64 idx) {
                const i64 r = idx % n64, c = idx / n64;
                d_bar_S_out[idx] += d_bS[idx] + conj(d_bS[c + r * n64]);
              });
            }
          };

          // Pull back bar_A_rpa = bar_H - bar_L_rpa
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) bH[a][b] += bAr[a][b];
          double bLr[3][3];
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) bLr[a][b] = -bAr[a][b];
          schur_bwd(bLr, d_V_sq, d_W_w, 1.0, d_Y_rpa, /*is_diag_V=*/true, nullptr);

          // Pull back bar_A_dys (lr_mode in {2, 3})
          if (need_iso_ueg) {
            double bar_hf = 0.0;
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) {
                bH[a][b] += h_fac * bAd[a][b];
                bar_hf += bAd[a][b] * H_w[a][b];
                if (h_fac > 0.0) bar_hf -= bAd[a][b] * (L_px[a][b] / h_fac);
              }
            if (1.0 - 0.5 * iso_st.w_pgg_mean * iso_st.w_pgg_mean > 0.0) {
              bar_w_pgg_mean -= bar_hf * iso_st.w_pgg_mean;
            }
            double bLp[3][3];
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) bLp[a][b] = -bAd[a][b];
            schur_bwd(bLp, d_K_ch_sq, d_W_w, std::sqrt(h_fac), d_Y_px, /*is_diag_V=*/false, d_bar_Kch_sq);
          }

          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) bar_H_dyn[iw][a][b] = 0.5 * (bH[a][b] + bH[b][a]);
        }
      }

      // Symmetrize d_bar_Pi_dyn & pull d_bar_Kch_sq back into d_bar_K1 via Daleckii-Krein on K_ch^{1/2} = sqrt((K1)_+)
      if (d_bar_Pi_dyn) sym_herm(dev, d_bar_Pi_dyn, ng, n_dyn);
      if (d_bar_Kch_sq && d_bar_K1 && d_K1_eigU) {
        ArenaScope ksc(ar);
        sym_herm(dev, d_bar_Kch_sq, ng, 1);
        double lmax = 1.0;
        dev.download(&lmax, d_K1_ev + (ng - 1), sizeof(double));
        const double kcut = 1.0e-13 * std::max(1.0, lmax);
        c64* d_tmp = ar.alloc<c64>(ngg);
        c64* d_bt = ar.alloc<c64>(ngg);
        gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_bar_Kch_sq, ng, 0, d_K1_eigU, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
        gemm_batched(dev, 'C', 'N', ng, ng, ng, c64{1.0, 0.0}, d_K1_eigU, ng, 0, d_tmp, ng, 0, c64{0.0, 0.0}, d_bt, ng, 0, 1);
        parallel_for(dev, ngg, [=] __device__(i64 idx) {
          const i64 r = idx % n64, c = idx / n64;
          const double li = d_K1_ev[r], lj = d_K1_ev[c];
          const double si = (li > kcut) ? sqrt(li) : 0.0;
          const double sj = (lj > kcut) ? sqrt(lj) : 0.0;
          double dij = 0.0;
          if (li > kcut && lj > kcut) {
            dij = 1.0 / (si + sj);
          } else if (li > kcut && lj <= kcut) {
            dij = (fabs(li - lj) > 1.0e-14) ? (si / (li - lj)) : 0.0;
          } else if (lj > kcut && li <= kcut) {
            dij = (fabs(lj - li) > 1.0e-14) ? (sj / (lj - li)) : 0.0;
          }
          d_bt[idx] = d_bt[idx] * dij;
        });
        gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_K1_eigU, ng, 0, d_bt, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
        gemm_batched(dev, 'N', 'C', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_K1_eigU, ng, 0, c64{1.0, 0.0}, d_bar_K1, ng, 0, 1);
      }

      // Pull back d_bar_K1 -> d_bar_V_diag, d_bar_fueg, d_bar_wpgg, and d_bar_V_diag -> explicit strain dE_deps!
      if (ng > 0 && need_iso_ueg && d_bar_K1) {
        ArenaScope ksc(ar);
        sym_herm(dev, d_bar_K1, ng, 1);
        // 1. K1 = V + 0.5*(-W_iso V W_iso) + 1_{lr_mode==2} F_ueg
        parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_bar_K1[g + g * n64].re; });
        if (opt.lr_mode == 2) pullback_field_toeplitz_g(dev, wf.fft(), d_bar_K1, sp_g.miller, ng, d_bar_fueg);
        // From -0.5 * W_iso V W_iso:
        //   bar_V_diag += -0.5 * diag(W_iso * bar_K1 * W_iso)
        //   bar_W_iso  = -0.5 * (bar_K1 * W_iso * V + V * W_iso * bar_K1)
        c64* d_tmp = ar.alloc<c64>(ngg);
        c64* d_bw = ar.alloc<c64>(ngg);
        gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_bar_K1, ng, 0, d_W_iso, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
        gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{-0.5, 0.0}, d_W_iso, ng, 0, d_tmp, ng, 0, c64{0.0, 0.0}, d_bw, ng, 0, 1);
        parallel_for(dev, n64, [=] __device__(i64 g) { d_bar_V_diag[g] += d_bw[g + g * n64].re; });
        parallel_for(dev, ngg, [=] __device__(i64 idx) { d_tmp[idx] = d_tmp[idx] * (-0.5 * d_vlr[idx / n64]); });
        parallel_for(dev, ngg, [=] __device__(i64 idx) {
          const i64 r = idx % n64, c = idx / n64;
          d_bw[idx] = d_tmp[idx] + conj(d_tmp[c + r * n64]);
        });
        pullback_field_toeplitz_g(dev, wf.fft(), d_bw, sp_g.miller, ng, d_bar_wpgg);
      }

      // Explicit strain derivative of v_LR(|G+q|) AND explicit 1/vol strain derivative of Pi_dyn & W_dyn
      if (want_stress && ng > 0) {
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
        // Explicit -delta_ab * Tr(bar_Pi * Pi) from 1/vol in Pi
        const auto tr_pi = reduce_sum<1>(dev, static_cast<i64>(n_dyn) * ngg, [=] __device__(i64 i, double* acc) {
          acc[0] += d_bar_Pi_dyn[i].re * d_Pi_dyn[i].re + d_bar_Pi_dyn[i].im * d_Pi_dyn[i].im;
        });
        for (int c = 0; c < 3; ++c) dE_deps[c] -= tr_pi[0];
        // Explicit -delta_ab * Re(Tr(bar_W^H * W)) from 1/sqrt(vol) in W (note 2 Re <bar_W | -0.5 dW>)
        if (do_hw && d_W_dyn && d_bar_W_dyn) {
          const auto tr_w = reduce_sum<1>(dev, static_cast<i64>(n_dyn) * 3 * ng, [=] __device__(i64 i, double* acc) {
            acc[0] += d_bar_W_dyn[i].re * d_W_dyn[i].re + d_bar_W_dyn[i].im * d_W_dyn[i].im;
          });
          for (int c = 0; c < 3; ++c) dE_deps[c] -= tr_w[0];
        }
      }

      // Pull back (d_bar_Pi_dyn, d_bar_W_dyn, bar_H_dyn) to transitions -> (d_g_real, h_d_eps, h_bar_v)!
      for (int k = 0; k < nk; ++k) {
        const auto& kt = kts[k];
        const int nt = static_cast<int>(kt.ns.size());
        if (nt == 0) continue;
        ArenaScope ksc(ar);

        c64* d_Mg = (ng > 0) ? ar.alloc<c64>(static_cast<i64>(ng) * nt) : nullptr;
        c64* d_bar_Mg = (ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(ng) * nt) : nullptr;
        c64* d_tmp_Mg = (ng > 0) ? ar.alloc<c64>(static_cast<i64>(ng) * nt) : nullptr;
        if (ng > 0) dev.upload(d_Mg, h_Mg[k].data(), h_Mg[k].size() * sizeof(c64));

        std::vector<c64> h_bar_h(do_hw ? static_cast<std::size_t>(3) * nt : 0, c64{0.0, 0.0});
        std::vector<double> h_s_de(nt, 0.0);
        c64* d_hd = (do_hw && ng > 0) ? ar.alloc<c64>(3LL * nt) : nullptr;
        c64* d_hsc = (do_hw && ng > 0) ? ar.alloc<c64>(3LL * nt) : nullptr;
        c64* d_bW_Mg = (do_hw && ng > 0) ? ar.alloc<c64>(3LL * nt) : nullptr;
        std::vector<c64> h_bW_Mg(do_hw && ng > 0 ? static_cast<std::size_t>(3) * nt : 0);
        if (d_hd) dev.upload(d_hd, kt.h_head.data(), kt.h_head.size() * sizeof(c64));
        double* d_s_pi = (ng > 0) ? ar.alloc<double>(nt) : nullptr;
        std::vector<double> h_s_pi(ng > 0 ? nt : 0);
        double* d_wd_w = (ng > 0) ? ar.alloc<double>(nt) : nullptr;
        std::vector<double> h_wd_w(nt);

        for (int iw = 0; iw < n_dyn; ++iw) {
          const double w2 = omegas[iw] * omegas[iw];
          for (int t = 0; t < nt; ++t) {
            const double num = g_s * kt.df[t] * kt.de[t];
            h_wd_w[t] = (num > 0.0) ? (num / (kt.de[t] * kt.de[t] + w2)) : 0.0;
          }
          if (ng > 0) {
            // d_tmp_Mg = bar_Pi_dyn[iw] * M_g  (ng x nt)
            gemm_batched(dev, 'N', 'N', ng, nt, ng, c64{1.0, 0.0},
                         d_bar_Pi_dyn + static_cast<i64>(iw) * ngg, ng, 0,
                         d_Mg, ng, 0, c64{0.0, 0.0}, d_tmp_Mg, ng, 0, 1);
            // s_pi[t] = inv_vol_nk * Re(M_g[:, t]^H * tmp_Mg[:, t])
            reduce_rows_tiled_k<1>(dev, nt, ng, [=] __device__(i64 t, i64 g, double* acc) {
              const c64 a = d_Mg[t * n64 + g], b = d_tmp_Mg[t * n64 + g];
              acc[0] += a.re * b.re + a.im * b.im;
            }, d_s_pi);
            dev.download(h_s_pi.data(), d_s_pi, h_s_pi.size() * sizeof(double));
            dev.upload(d_wd_w, h_wd_w.data(), h_wd_w.size() * sizeof(double));
            // d_bar_Mg += (wd_raw[t] * inv_vol_nk) * d_tmp_Mg[:, t]
            parallel_for(dev, n64 * nt, [=] __device__(i64 idx) {
              d_bar_Mg[idx] += d_tmp_Mg[idx] * (d_wd_w[idx / n64] * inv_vol_nk);
            });
          }

          if (do_hw && ng > 0) {
            const c64* d_bW_w = d_bar_W_dyn + static_cast<i64>(iw) * 3 * ng;
            // bW_Mg = bar_W_w * M_g (3 x nt)
            gemm_batched(dev, 'N', 'N', 3, nt, ng, c64{1.0, 0.0},
                         d_bW_w, 3, 0, d_Mg, ng, 0, c64{0.0, 0.0}, d_bW_Mg, 3, 0, 1);
            dev.download(h_bW_Mg.data(), d_bW_Mg, h_bW_Mg.size() * sizeof(c64));
            // d_bar_Mg += (wd_raw[t] * sqrt_inv_vol_nk) * (bar_W_w^H * h_head)
            parallel_for(dev, 3LL * nt, [=] __device__(i64 idx) {
              d_hsc[idx] = d_hd[idx] * (d_wd_w[idx / 3] * sqrt_inv_vol_nk);
            });
            gemm_batched(dev, 'C', 'N', ng, nt, 3, c64{1.0, 0.0},
                         d_bW_w, 3, 0, d_hsc, 3, 0, c64{1.0, 0.0}, d_bar_Mg, ng, 0, 1);
          }

          // Eigenvalue derivative dw_raw / d(de) and head pullback bar_h
          for (int t = 0; t < nt; ++t) {
            const double num = g_s * kt.df[t] * kt.de[t];
            if (num <= 0.0) continue;
            const double de = kt.de[t], denom = de * de + w2;
            const double dwd_dde = g_s * kt.df[t] * (w2 - de * de) / (denom * denom);
            double s_tot = (ng > 0) ? (h_s_pi[t] * inv_vol_nk) : 0.0;
            if (do_hw) {
              const auto& bH = bar_H_dyn[iw];
              for (int a = 0; a < 3; ++a) {
                const c64 ha = kt.h_head[3 * t + a];
                c64 bH_ha{0.0, 0.0};
                for (int b = 0; b < 3; ++b) bH_ha += kt.h_head[3 * t + b] * bH[a][b];
                s_tot += ha.re * bH_ha.re + ha.im * bH_ha.im;
                h_bar_h[3 * t + a] += bH_ha * h_wd_w[t];
                if (ng > 0) {
                  const c64 bwmg = h_bW_Mg[3 * t + a];
                  s_tot += 2.0 * sqrt_inv_vol_nk * (ha.re * bwmg.re + ha.im * bwmg.im);
                  h_bar_h[3 * t + a] += bwmg * (h_wd_w[t] * sqrt_inv_vol_nk);
                }
              }
            }
            h_s_de[t] += dwd_dde * s_tot;
          }
        }

        // Accumulate h_s_de into h_d_eps
        for (int t = 0; t < nt; ++t) {
          h_d_eps[kt.kp * nb + kt.ms[t]] += h_s_de[t];
          h_d_eps[k * nb + kt.ns[t]] -= h_s_de[t];
        }

        // Pull back h_bar_h[3 * nt] -> explicit volume strain, h_d_eps, and Hermitian h_bar_v[3][nk][nb x nb]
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
              c64* bv = h_bar_v.data() + (static_cast<std::size_t>(a) * nk + k) * sf;
              bv[static_cast<std::size_t>(kt.ms[t]) * nb + kt.ns[t]] += c;
              bv[static_cast<std::size_t>(kt.ns[t]) * nb + kt.ms[t]] += conj(c);
            }
            sum_hh += hh_t;
            // From 1/de_t in h_head: d/d(de_t) -> -2 Re(bh^* h0) / de_t
            const double de_c = -2.0 * hh_t / kt.de[t];
            h_d_eps[kt.kp * nb + kt.ms[t]] += de_c;
            h_d_eps[k * nb + kt.ns[t]] -= de_c;
          }
          if (want_stress) {
            for (int c = 0; c < 3; ++c) dE_deps[c] -= sum_hh;
          }
        }

        // Pull back d_bar_Mg[ng x nt] -> d_g_real[k, n] and d_g_real[kp, m]!
        if (ng > 0) {
          i32* d_sidx = ar.alloc<i32>(ng);
          dev.upload(d_sidx, kt.sidx.data(), kt.sidx.size() * sizeof(i32));
          const int bmax = std::max(1, wf.batch());
          c64* box = wf.buffer();
          const double inv_nf = 1.0 / static_cast<double>(nfft);
          const c64* uL = d_u_all + static_cast<i64>(k) * nb * nfft;
          const c64* uR = d_u_all + static_cast<i64>(kt.kp) * nb * nfft;
          c64* gL = d_g_real + static_cast<i64>(k) * nb * nfft;
          c64* gR = d_g_real + static_cast<i64>(kt.kp) * nb * nfft;
          for (int t0 = 0; t0 < nt; t0 += bmax) {
            const int cnt = std::min(bmax, nt - t0);
            dev.zero(box, static_cast<std::size_t>(cnt) * nfft * sizeof(c64));
            const c64* src_m = d_bar_Mg + static_cast<i64>(t0) * ng;
            parallel_for(dev, n64 * cnt, [=] __device__(i64 idx) {
              const i64 g = idx % n64, j = idx / n64;
              box[j * nfft + d_sidx[g]] = src_m[idx] * inv_nf;
            });
            wf.fft().inverse(box, cnt);
            // Accumulate into gL[n_t] += conj(W_t) * uR[m_t] and gR[m_t] += W_t * uL[n_t]
            // (sequential over j in chunk so zero write race on shared band index n or m!)
            for (int j = 0; j < cnt; ++j) {
              const int nn = kt.ns[t0 + j], mm = kt.ms[t0 + j];
              const c64* wt = box + static_cast<i64>(j) * nfft;
              const c64* ur_m = uR + static_cast<i64>(mm) * nfft;
              const c64* ul_n = uL + static_cast<i64>(nn) * nfft;
              c64* gl_n = gL + static_cast<i64>(nn) * nfft;
              c64* gr_m = gR + static_cast<i64>(mm) * nfft;
              parallel_for(dev, nfft, [=] __device__(i64 r) {
                gl_n[r] += conj_mul(wt[r], ur_m[r]);
                gr_m[r] += wt[r] * ul_n[r];
              });
            }
          }
        }
      }
    }

    // Convert accumulated real-space d_g_real[nk][nb][nfft] -> reciprocal space d_g_ket[nk][nb][npw]!
    {
      const int bmax = std::max(1, wf.batch());
      c64* box = wf.buffer();
      for (int k = 0; k < nk; ++k) {
        const i32* fidx = full.d_fft_index() + static_cast<i64>(k) * npw;
        for (int b0 = 0; b0 < nb; b0 += bmax) {
          const int cnt = std::min(bmax, nb - b0);
          dev.copy(box, d_g_real + (static_cast<i64>(k) * nb + b0) * nfft,
                   static_cast<std::size_t>(cnt) * nfft * sizeof(c64));
          wf.fft().forward(box, cnt);
          c64* dst = d_g_ket + (static_cast<i64>(k) * nb + b0) * npw;
          parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 t) {
            const int g = fidx[t % npw];
            if (g >= 0) dst[t] += box[(t / npw) * nfft + g];
          });
        }
      }
    }

    // Pull back accumulated (d_bar_wpgg, d_bar_fueg, bar_w_pgg_mean) -> occupied d_g_ket + explicit strain!
    if (need_iso_ueg) {
      ArenaScope ksc(ar);
      double* d_v_ker = ar.alloc<double>(nfft);
      double* d_vt_ker = ar.alloc<double>(nfft);
      pullback_iso_ueg_rks_g(s, iso_st, d_rho0, d_grad0, d_tau0, d_z2,
                             d_bar_wpgg, d_bar_fueg, bar_w_pgg_mean, opt.omega_lo, opt.c_s,
                             d_psi, nb, d_w_occ, d_v_ker, d_vt_ker, want_stress ? dE_deps : nullptr);
      if (ham_ks.tau_paired()) wf.add_laplacian(d_vt_ker, d_v_ker, 0.25);
      c64* d_vpsi = ar.alloc<c64>(len);
      ham_ks.apply_potential<double>(d_psi, d_vpsi, nb, d_v_ker, d_vt_ker);
      parallel_for(dev, len, [=] __device__(i64 i) {
        const double ww = d_w_occ[i / npw];
        if (ww != 0.0) d_g_ket[i] += d_vpsi[i] * ww;
      });
    }

    // Pull back velocity adjoint h_bar_v[3][nk][nb x nb] -> d_g_ket, forces, strain, and d_dtau_extra!
    if (opt.include_head_wings) {
      ArenaScope vsc(ar);
      c64* d_bv3 = ar.alloc<c64>(3LL * nk * sf);
      dev.upload(d_bv3, h_bar_v.data(), h_bar_v.size() * sizeof(c64));

      // Precompute vtau_psi if parent KS has meta-GGA tau
      const double* kpg = full.d_kpg();
      const i32* fidx = full.d_fft_index();
      const double inv_nf = 1.0 / static_cast<double>(nfft);
      const double inv_vol = 1.0 / vol;
      c64* d_vt_psi = nullptr;
      if (has_ks_tau) {
        d_vt_psi = ar.alloc<c64>(len);
        const int bmax = std::max(1, wf.batch());
        c64* box = wf.buffer();
        const i64 total_w = static_cast<i64>(nk) * nb;
        for (i64 w0 = 0; w0 < total_w; w0 += bmax) {
          const int cnt = static_cast<int>(std::min<i64>(bmax, total_w - w0));
          wf.to_real<double>(d_psi, w0, cnt, nb);
          parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 i) {
            box[i] = box[i] * (0.5 * d_vtau_ks[i % nfft] * inv_nf);
          });
          wf.to_recip<double>(cnt);
          parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
            const int g = static_cast<int>(i % npw);
            const i64 j = i / npw, w = w0 + j;
            const i32 idx = fidx[(w / nb) * npw + g];
            d_vt_psi[w * npw + g] = (idx >= 0) ? box[j * nfft + idx] : c64{0.0, 0.0};
          });
        }
      }

      // Nonlocal velocity tables B and dB_a
      const NonlocalProjectors& nl = *s.nonlocal;
      const int nproj = nl.nproj();
      const i64 tstride = nl.table_stride();
      const i64 pstride = static_cast<i64>(nproj) * nb;
      c64* d_dB3 = (nproj > 0) ? ar.alloc<c64>(3LL * nk * tstride) : nullptr;
      c64* d_P = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nk) * pstride) : nullptr;
      c64* d_DP = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nk) * pstride) : nullptr;
      c64* d_yB_tot = (nproj > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nk) * tstride) : nullptr;
      c64* d_ydB3 = (nproj > 0) ? ar.alloc_zero<c64>(3LL * nk * tstride) : nullptr;
      if (nproj > 0) {
        nl.gradient_table(*s.atoms, d_dB3);
        gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                     nl.d_table(), npw, tstride, d_psi, npw, sw, c64{0.0, 0.0}, d_P, nproj, pstride, nk);
        nl.apply_d(d_P, d_DP, static_cast<i64>(nk) * nb, nb);
      }

      c64* d_va_psi = ar.alloc<c64>(len);
      c64* d_W_vel = ar.alloc<c64>(len);
      c64* d_dP = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nk) * pstride) : nullptr;
      c64* d_DdP = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nk) * pstride) : nullptr;
      c64* d_Q = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nk) * pstride) : nullptr;
      c64* d_DQ = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nk) * pstride) : nullptr;
      c64* d_dQ = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nk) * pstride) : nullptr;
      c64* d_DdQ = (nproj > 0) ? ar.alloc<c64>(static_cast<i64>(nk) * pstride) : nullptr;

      for (int alpha = 0; alpha < 3; ++alpha) {
        const c64* d_bva = d_bv3 + static_cast<i64>(alpha) * nk * sf;

        // 1. Form d_va_psi = v_a |psi> (kinetic + meta-GGA vtau + nonlocal i[V_nl, r_a])
        parallel_for(dev, len, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw);
          const i64 kg = (i / npw / nb) * npw + g;
          const double pa = (fidx[kg] >= 0) ? kpg[3 * kg + alpha] : 0.0;
          d_va_psi[i] = d_psi[i] * pa;
        });
        if (has_ks_tau) {
          const int bmax = std::max(1, wf.batch());
          c64* box = wf.buffer();
          const i64 total_w = static_cast<i64>(nk) * nb;
          for (i64 w0 = 0; w0 < total_w; w0 += bmax) {
            const int cnt = static_cast<int>(std::min<i64>(bmax, total_w - w0));
            wf.to_real<double>(d_va_psi, w0, cnt, nb);
            parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 i) {
              box[i] = box[i] * (0.5 * d_vtau_ks[i % nfft] * inv_nf);
            });
            wf.to_recip<double>(cnt);
            parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
              const int g = static_cast<int>(i % npw);
              const i64 j = i / npw, w = w0 + j;
              const i64 kg = (w / nb) * npw + g;
              const i32 idx = fidx[kg];
              if (idx >= 0) d_va_psi[w * npw + g] += box[j * nfft + idx] + d_vt_psi[w * npw + g] * kpg[3 * kg + alpha];
            });
          }
        }
        if (nproj > 0) {
          const c64* d_dBa = d_dB3 + static_cast<i64>(alpha) * nk * tstride;
          gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                       d_dBa, npw, tstride, d_psi, npw, sw, c64{0.0, 0.0}, d_dP, nproj, pstride, nk);
          nl.apply_d(d_dP, d_DdP, static_cast<i64>(nk) * nb, nb);
          // v_nl_a |psi> = dB_a DP + B DdP
          gemm_batched(dev, 'N', 'N', npw, nb, nproj, c64{1.0, 0.0},
                       d_dBa, npw, tstride, d_DP, nproj, pstride, c64{1.0, 0.0}, d_va_psi, npw, sw, nk);
          gemm_batched(dev, 'N', 'N', npw, nb, nproj, c64{1.0, 0.0},
                       nl.d_table(), npw, tstride, d_DdP, nproj, pstride, c64{1.0, 0.0}, d_va_psi, npw, sw, nk);
        }

        // 2. Direct ket gradient: g_ket += (v_a psi) * bar_v_a
        gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
                     d_va_psi, npw, sw, d_bva, nb, sf, c64{1.0, 0.0}, d_g_ket, npw, sw, nk);

        // 3. Operator variation Re sum_m <W_vel_a[m] | d(v_a) | psi[m]> where W_vel_a = psi * bar_v_a
        gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
                     d_psi, npw, sw, d_bva, nb, sf, c64{0.0, 0.0}, d_W_vel, npw, sw, nk);

        // 3a. Kinetic velocity strain: d(q_alpha)/d eps_c = -0.5 * (delta_{alpha, ea} q_{eb} + delta_{alpha, eb} q_{ea})
        if (want_stress) {
          const auto sk = reduce_sum<6>(dev, len, [=] __device__(i64 i, double* acc) {
            const int g = static_cast<int>(i % npw);
            const i64 kg = (i / npw / nb) * npw + g;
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

        // 3b. Meta-GGA v_tau in velocity operator -> d_dtau_extra + explicit q_alpha strain!
        if (has_ks_tau) {
          ArenaScope tsc(ar);
          const int bmax = std::max(1, wf.batch());
          c64* box = wf.buffer();
          c64* tmp1 = ar.alloc<c64>(static_cast<i64>(bmax) * nfft);
          c64* tmp2 = ar.alloc<c64>(static_cast<i64>(bmax) * nfft);
          for (int k = 0; k < nk; ++k) {
            for (int b0 = 0; b0 < nb; b0 += bmax) {
              const int cnt = std::min(bmax, nb - b0);
              const i64 w0 = static_cast<i64>(k) * nb + b0;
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
                d_dtau_extra[r] += 0.5 * acc * inv_vol;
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
                d_dtau_extra[r] += 0.5 * acc * inv_vol;
              });
            }
          }
          if (want_stress) {
            // Explicit q_alpha strain of <W_vel | 0.5 * (v_tau q_alpha + q_alpha v_tau) | psi>:
            // = Re <W_vel | v_tau (dq_alpha) | psi> + Re <(dq_alpha) W_vel | v_tau | psi>
            // = sum_G Re[ (W_vel^* * vt_psi + vt_W^* * psi) * dq_alpha ]!
            // Note: vt_psi already holds 0.5 * FFT[v_tau * IFFT[psi]]!
            c64* d_vt_W = ar.alloc<c64>(len);
            const i64 total_w = static_cast<i64>(nk) * nb;
            for (i64 w0 = 0; w0 < total_w; w0 += bmax) {
              const int cnt = static_cast<int>(std::min<i64>(bmax, total_w - w0));
              wf.to_real<double>(d_W_vel, w0, cnt, nb);
              parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 i) {
                box[i] = box[i] * (0.5 * d_vtau_ks[i % nfft] * inv_nf);
              });
              wf.to_recip<double>(cnt);
              parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
                const int g = static_cast<int>(i % npw);
                const i64 j = i / npw, w = w0 + j;
                const i32 idx = fidx[(w / nb) * npw + g];
                d_vt_W[w * npw + g] = (idx >= 0) ? box[j * nfft + idx] : c64{0.0, 0.0};
              });
            }
            const auto st_v = reduce_sum<6>(dev, len, [=] __device__(i64 i, double* acc) {
              const int g = static_cast<int>(i % npw);
              const i64 kg = (i / npw / nb) * npw + g;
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

        // 3c. Nonlocal commutator i[V_nl, r_alpha] adjoints Y^{(B)} and Y^{(dB_alpha)} (factor 0.5 for 2 Re convention!)
        if (nproj > 0) {
          const c64* d_dBa = d_dB3 + static_cast<i64>(alpha) * nk * tstride;
          gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                       nl.d_table(), npw, tstride, d_W_vel, npw, sw, c64{0.0, 0.0}, d_Q, nproj, pstride, nk);
          nl.apply_d(d_Q, d_DQ, static_cast<i64>(nk) * nb, nb);
          gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                       d_dBa, npw, tstride, d_W_vel, npw, sw, c64{0.0, 0.0}, d_dQ, nproj, pstride, nk);
          nl.apply_d(d_dQ, d_DdQ, static_cast<i64>(nk) * nb, nb);

          // Y^{(B)} += 0.5 * (W_vel * DdP^H + psi * DdQ^H)
          gemm_batched(dev, 'N', 'C', npw, nproj, nb, c64{0.5, 0.0},
                       d_W_vel, npw, sw, d_DdP, nproj, pstride, c64{1.0, 0.0}, d_yB_tot, npw, tstride, nk);
          gemm_batched(dev, 'N', 'C', npw, nproj, nb, c64{0.5, 0.0},
                       d_psi, npw, sw, d_DdQ, nproj, pstride, c64{1.0, 0.0}, d_yB_tot, npw, tstride, nk);

          // Y^{(dB_alpha)} = 0.5 * (W_vel * DP^H + psi * DQ^H)
          c64* d_ydBa = d_ydB3 + static_cast<i64>(alpha) * nk * tstride;
          gemm_batched(dev, 'N', 'C', npw, nproj, nb, c64{0.5, 0.0},
                       d_W_vel, npw, sw, d_DP, nproj, pstride, c64{0.0, 0.0}, d_ydBa, npw, tstride, nk);
          gemm_batched(dev, 'N', 'C', npw, nproj, nb, c64{0.5, 0.0},
                       d_psi, npw, sw, d_DQ, nproj, pstride, c64{1.0, 0.0}, d_ydBa, npw, tstride, nk);
        }
      }

      if (nproj > 0) {
        if (want_forces) {
          add_projector_forces_g(dev, full, nl, nl.d_table(), d_yB_tot, forces);
          for (int alpha = 0; alpha < 3; ++alpha) {
            add_projector_forces_g(dev, full, nl, d_dB3 + static_cast<i64>(alpha) * nk * tstride,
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
  }

  // ===========================================================================
  // Step C: Out-of-Subspace Sternheimer PCG + In-Subspace DeltaGamma_par
  //         + Parent KS DFPT Z-Vector PCG + Final H_KS^ext Force/Stress Contraction
  // ===========================================================================
  {
    ArenaScope csc(ar);
    // 1. Out-of-nb-subspace Sternheimer PCG: Q_k (H_KS - eps_p) Q_k |z^perp_p> = -Q_k |g_p>
    c64* d_u_tot = ar.alloc<c64>(len);
    out.sternheimer_iters = solve_sternheimer_bands_pcg(dev, ham_ks, nb, d_psi, d_eps, d_g_ket,
                                                        d_u_tot, cg_tol, max_cg_iter, out.sternheimer_res);
    LDFT_REQUIRE(out.sternheimer_res <= std::max(1.0e-7, 100.0 * cg_tol),
                 "TenXC v7 grad: Sternheimer PCG did not converge (res=" << out.sternheimer_res << ")");

    // 2. In-subspace Hermitian DeltaGamma_par[k, q, p] = (<g_p | psi_q> - <psi_p | g_q>) / (eps_p - eps_q) (p!=q), d_p (p==q)
    //    Combine into |u^(0)_p> = |z^perp_p> + 0.5 * sum_q DeltaGamma_par[k, q, p] |psi_q>
    //    Notice col-major M[q + p*nb] = <psi_q | g_p> => <g_p | psi_q> = conj(M[q + p*nb]), <psi_p | g_q> = M[p + q*nb]!
    //    Wait: check index carefully!
    //    We derived: |u^(0)_p> = |z^perp_p> + 0.5 * sum_q DeltaGamma_par_{qp} |psi_q>,
    //    where DeltaGamma_par_{pq} = (<g_p|psi_q> - <psi_p|g_q>) / (eps_p - eps_q) = conj(DeltaGamma_par_{qp})!
    //    So DeltaGamma_par_{qp} = (<g_q|psi_p> - <psi_q|g_p>) / (eps_q - eps_p)
    //                           = (conj(M[p + q*nb]) - M[q + p*nb]) / (eps_q - eps_p)
    //                           = (M[q + p*nb] - conj(M[p + q*nb])) / (eps_p - eps_q)!
    {
      ArenaScope isc(ar);
      c64* d_M = ar.alloc<c64>(static_cast<i64>(nk) * sf);
      gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0},
                   d_psi, npw, sw, d_g_ket, npw, sw, c64{0.0, 0.0}, d_M, nb, sf, nk);
      std::vector<c64> h_M(static_cast<std::size_t>(nk) * sf);
      dev.download(h_M.data(), d_M, h_M.size() * sizeof(c64));
      std::vector<c64> h_dg(static_cast<std::size_t>(nk) * sf, c64{0.0, 0.0});
      for (int k = 0; k < nk; ++k) {
        const c64* Mk = h_M.data() + static_cast<std::size_t>(k) * sf;
        c64* Dk = h_dg.data() + static_cast<std::size_t>(k) * sf;
        for (int p = 0; p < nb; ++p) {
          Dk[p + p * nb] = c64{0.5 * h_d_eps[k * nb + p], 0.0};
          for (int q = 0; q < nb; ++q) {
            if (q == p) continue;
            const double de = eps[k * nb + p] - eps[k * nb + q];
            if (std::abs(de) > 1.0e-9) {
              const c64 num = Mk[q + p * nb] - conj(Mk[p + q * nb]);
              Dk[q + p * nb] = num * (0.5 / de);
            }
          }
        }
      }
      dev.upload(d_M, h_dg.data(), h_dg.size() * sizeof(c64));
      gemm_batched(dev, 'N', 'N', npw, nb, nb, c64{1.0, 0.0},
                   d_psi, npw, sw, d_M, nb, sf, c64{1.0, 0.0}, d_u_tot, npw, sw, nk);
    }

    // 3. Build unrelaxed response density & tau (drho0, dtau0) from (u^(0), psi^(0)), plus d_dtau_extra!
    double* d_drho = ar.alloc<double>(nfft);
    double* d_dtau = has_ks_tau ? ar.alloc<double>(nfft) : nullptr;
    build_bilinear_density_tau(dev, wf, d_u_tot, nb, d_psi, nb, nb, d_drho, d_dtau);
    if (has_ks_tau && d_dtau_extra) {
      parallel_for(dev, nfft, [=] __device__(i64 i) { d_dtau[i] += d_dtau_extra[i]; });
    }

    // 4. Solve parent KS DFPT Z-vector PCG for occupied relaxation |z_occ> in range(Q_occ)
    const i64 so = static_cast<i64>(nocc) * npw;
    c64* d_z_occ = ar.alloc<c64>(static_cast<i64>(nk) * so);
    out.dfpt_iters = solve_dfpt_zvector_pcg(s, ham_ks, xc_ks, nb, nocc, d_psi, d_eps,
                                            d_rho0, has_ks_tau ? d_tau0 : nullptr,
                                            d_drho, d_dtau, d_z_occ, cg_tol, max_cg_iter, out.dfpt_res);
    LDFT_REQUIRE(out.dfpt_res <= std::max(1.0e-7, 100.0 * cg_tol),
                 "TenXC v7 grad: parent KS DFPT Z-vector PCG did not converge (res=" << out.dfpt_res << ")");

    // Combine |u_tot[k, i]> = |u^(0)[k, i]> + |z_occ[k, i]> for occupied i < nocc
    for (int k = 0; k < nk; ++k) {
      c64* dst = d_u_tot + static_cast<i64>(k) * sw;
      const c64* src = d_z_occ + static_cast<i64>(k) * so;
      parallel_for(dev, so, [=] __device__(i64 i) { dst[i] += src[i]; });
    }

    // Rebuild total relaxed response density & tau (drho_tot, dtau_tot)
    build_bilinear_density_tau(dev, wf, d_u_tot, nb, d_psi, nb, nb, d_drho, d_dtau);
    if (has_ks_tau && d_dtau_extra) {
      parallel_for(dev, nfft, [=] __device__(i64 i) { d_dtau[i] += d_dtau_extra[i]; });
    }

    // 5. Final contraction with d^ext H_KS / dR and d^ext H_KS / d eps!
    c64* d_drho_g = ar.alloc<c64>(ng_rho);
    fine.r_to_g(d_drho, d_drho_g);

    // Parent KS XC directional derivative (needed for NLCC core force/stress AND Clairaut XC strain + meta-GGA tau)
    double* d_dvxc_ks = (s.ions->has_core() || (want_stress && has_ks_tau)) ? ar.alloc<double>(nfft) : nullptr;
    double* d_dvtau_ks = (has_ks_tau && (s.ions->has_core() || want_stress)) ? ar.alloc<double>(nfft) : nullptr;
    double ks_xc_cl6[6] = {};
    if (d_dvxc_ks || d_dvtau_ks || want_stress) {
      parent_ks_xc_directional(s, xc_ks, d_rho0, has_ks_tau ? d_tau0 : nullptr, d_drho, d_dtau,
                               d_dvxc_ks, d_dvtau_ks, want_stress ? ks_xc_cl6 : nullptr);
    }

    c64* d_dvxc_ks_g = nullptr;
    c64* d_dvtau_ks_g = nullptr;
    if (s.ions->has_core()) {
      d_dvxc_ks_g = ar.alloc<c64>(ng_rho);
      fine.r_to_g(d_dvxc_ks, d_dvxc_ks_g);
      if (has_ks_tau) {
        d_dvtau_ks_g = ar.alloc<c64>(ng_rho);
        fine.r_to_g(d_dvtau_ks, d_dvtau_ks_g);
      }
    }
    add_local_and_core_derivs(s, d_drho_g, d_dvxc_ks_g, d_dvtau_ks_g,
                              want_forces ? &forces : nullptr, want_stress ? dE_deps : nullptr);

    if (s.nonlocal->nproj() > 0) {
      ArenaScope nsc(ar);
      c64* d_y = ar.alloc<c64>(static_cast<i64>(nk) * s.nonlocal->nproj() * npw);
      build_bilinear_projector_adjoint(dev, full, *s.nonlocal, d_u_tot, nb, d_psi, nb, nb, d_y);
      if (want_forces) add_projector_forces_g(dev, full, *s.nonlocal, s.nonlocal->d_table(), d_y, forces);
      if (want_stress) {
        double v6[6];
        s.nonlocal->contract_strain(*s.atoms, d_y, 1, v6);
        for (int c = 0; c < 6; ++c) dE_deps[c] += v6[c];
      }
    }

    if (want_stress) {
      // Bilinear kinetic strain: -sum_{k,p,G} 2 Re(u_tot^* psi) q_a q_b
      const double* kpg = full.d_kpg();
      const auto sk = reduce_sum<6>(dev, len, [=] __device__(i64 i, double* acc) {
        const int g = static_cast<int>(i % npw);
        const int ik = static_cast<int>((i / npw) / nb);
        const double* q = kpg + (static_cast<i64>(ik) * npw + g) * 3;
        const double re = 2.0 * (d_u_tot[i].re * d_psi[i].re + d_u_tot[i].im * d_psi[i].im);
        acc[0] -= re * q[0] * q[0];
        acc[1] -= re * q[1] * q[1];
        acc[2] -= re * q[2] * q[2];
        acc[3] -= re * q[1] * q[2];
        acc[4] -= re * q[0] * q[2];
        acc[5] -= re * q[0] * q[1];
      });
      for (int c = 0; c < 6; ++c) dE_deps[c] += sk[c];

      // Bilinear Hartree strain
      add_bilinear_hartree_strain(dev, full, d_drho_g, d_rho0_g, 1.0, dE_deps);

      // Clairaut parent KS XC strain + meta-GGA anisotropic tau-strain
      for (int c = 0; c < 6; ++c) dE_deps[c] += ks_xc_cl6[c];
      if (has_ks_tau) {
        double t1[6], t2[6];
        weighted_tau_strain(dev, wf, d_psi, nb, d_w_occ, d_dvtau_ks, t1);
        bilinear_tau_strain(dev, wf, d_u_tot, nb, d_psi, nb, nb, d_vtau_ks, t2);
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
