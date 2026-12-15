// Layer 3 (operators): nuclear gradient of the grid XC energy (gto_grid.hpp: GtoGrid::xc_grad, xc_grad_uks,
// xc_grad_relaxed, xc_grad_relaxed_uks).
//
// E_xc = sum_g w_g f(rho(r_g), sigma(r_g), tau(r_g)), D = X X^T, rho = Phi D Phi^T,
// tau = 1/2 sum_{mn} D_{mn} (grad phi_m . grad phi_n). Each point r_g moves with its atom (owner), its weight
// w_g = vol_g P_own(r_g) / sum_B P_B(r_g) is Becke's partition (Becke, J. Chem. Phys. 88, 2547 (1988);
// Treutler-Ahlrichs size adjustment, J. Chem. Phys. 102, 346 (1995)) and depends on every atom.
// Full SCF derivative (Johnson, Gill, Pople, J. Chem. Phys. 98, 5612 (1993); mGGA tau term: e.g. Furche &
// Perdew, JCP 124, 044103 (2006)):
//   orbitals: dE/dR_A -= 2 sum_g sum_{m on A} t_m(g),
//   points:   dE/dR_own(g) += 2 sum_m t_m(g)  (the density moving with the point),
//   weights:  dE/dR_K += sum_g f_g d w_g / dR_K,
//   t^x_m(g) = d_x phi_m [a Q0_m + b . Q_m] + (b . grad) d_x phi_m Q0_m + (1/2 w v_tau) sum_y H_{m,xy} Q_{m,y},
// where Q0 = Phi D, Q_y = d_y Phi D, H_{m,xy} = d_x d_y phi_m, a = w v_rho, b = w d e / d(grad rho), and
// pv[4 n + g] = 0.25 w v_tau (so 1/2 w v_tau = 2 pv[4 n + g]).
//
// For correlated relaxed gradients, the separable XC cross-term is
//   d/dR_A (E_xc[D_0] + Tr[P_corr V_xc[D_0]])|_{C fixed}
//   = (1 + d/dh|_{h=0}) (d/dR_A E_xc[D_0 + h P_corr]|_{D fixed})
// By bilinearity of t^x_m(v, Q), in ONE fused GPU pass per chunk:
//   t^x_{m,tot}(g) = T^x_m(v_0, Q_0 + Q_P) + T^x_m(v_dot, Q_0),   f_tot(g) = (ew_0(g) + ew_dot(g)) / w_g,
// where (v_dot, ew_dot) = d/dh|_{h=0} (v, ew)[D_0 + h P_corr] (Burow et al., JCTC 10, 180 (2014)).
#include <algorithm>
#include <cmath>
#include <vector>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/ozaki.hpp"
#include "operators/gto_grid.hpp"

namespace ldft::gto {
namespace {

constexpr int kBeckeThreads = 128;

__device__ inline void becke_s(double nu, double& s, double& ds) {
  const double p0 = nu, p1 = 0.5 * (3.0 - p0 * p0) * p0, p2 = 0.5 * (3.0 - p1 * p1) * p1,
               p3 = 0.5 * (3.0 - p2 * p2) * p2;
  s = 0.5 * (1.0 - p3);
  ds = -0.5 * 27.0 / 8.0 * (1.0 - p2 * p2) * (1.0 - p1 * p1) * (1.0 - p0 * p0);
}

// Adjacent lanes share an atom and process consecutive points. This keeps
// the serial, atom-ordered normalization in a few warps, not one lane per
// warp. Each point still multiplies the same factors in the same order.
constexpr int kWeightThreads = 512;
__global__ void weight_kernel(int n, int natm, const double* atoms, const double* inv, const double* radii,
                              const double* pts, const int* owner, double* weights) {
  __shared__ double dist[kWeightThreads], part[kWeightThreads];
  const int lane = threadIdx.x, b = threadIdx.y, stride = blockDim.x;
  const int i = blockIdx.x * stride + lane, t = b * stride + lane;
  if (i < n) {
    const double x = pts[4LL * i] - atoms[3 * b], y = pts[4LL * i + 1] - atoms[3 * b + 1],
                 z = pts[4LL * i + 2] - atoms[3 * b + 2];
    dist[t] = sqrt(x * x + y * y + z * z);
  }
  __syncthreads();
  if (i < n) {
    const double db = dist[t];
    double p = 1.0;
#pragma unroll 4
    for (int c = 0; c < natm; ++c) {
      const double mu = (db - dist[c * stride + lane]) * inv[c * natm + b];
      double s, ds;
      becke_s(mu + radii[c * natm + b] * (1.0 - mu * mu), s, ds);
      p *= b == c ? 1.0 : s;
    }
    part[t] = p;
  }
  __syncthreads();
  if (i < n && b == 0) {
    double z = 0.0;
    for (int c = 0; c < natm; ++c) z += part[c * stride + lane];
    const int a = owner[i];
    weights[i] = a < 0 || a >= natm ? 0.0 : pts[4LL * i + 3] * part[a * stride + lane] / z;
  }
}

std::vector<double> inverse_distances(int n, const double* atoms) {
  std::vector<double> inv(i64(n) * n);
  for (int b = 0; b < n; ++b)
    for (int c = 0; c < b; ++c) {
      double r2 = 0;
      for (int x = 0; x < 3; ++x) {
        const double d = atoms[3 * b + x] - atoms[3 * c + x];
        r2 += d * d;
      }
      inv[b * n + c] = inv[c * n + b] = 1.0 / std::sqrt(r2);
    }
  return inv;
}

// One thread per point: its weight's derivative times f into per-atom sums in shared memory.
__global__ __launch_bounds__(kBeckeThreads) void becke_grad_kernel(int npts, const double* pts, const int* owner,
                                                                   const double* vol, const double* f, int natm,
                                                                   const double* R, const double* rinv,
                                                                   const double* ra, double* gacc) {
  extern __shared__ double sg[];
  for (int i = threadIdx.x; i < 3 * natm; i += blockDim.x) sg[i] = 0.0;
  __syncthreads();
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  const int own = g < npts ? owner[g] : -1;
  if (own >= 0 && f[g] != 0.0 && vol[g] != 0.0) {
    const double r[3] = {pts[4 * g], pts[4 * g + 1], pts[4 * g + 2]};
    auto dist = [&](int b) {
      const double dx = r[0] - R[3 * b], dy = r[1] - R[3 * b + 1], dz = r[2] - R[3 * b + 2];
      return sqrt(dx * dx + dy * dy + dz * dz);
    };
    auto partition = [&](int b, double db) {
      double p = 1.0;
      for (int c = 0; c < natm && p != 0.0; ++c) {
        if (c == b) continue;
        const double mu = (db - dist(c)) * rinv[b * natm + c];
        double s, ds;
        becke_s(mu + ra[b * natm + c] * (1.0 - mu * mu), s, ds);
        p *= s;
      }
      return p;
    };
    double z = 0.0, pown = 0.0;
    for (int b = 0; b < natm; ++b) {
      const double p = partition(b, dist(b));
      z += p;
      if (b == own) pown = p;
    }
    if (z > 0.0) {
      const double fv = f[g] * vol[g];
      double gown[3] = {0.0, 0.0, 0.0};
      for (int b = 0; b < natm; ++b) {
        const double db = dist(b);
        const double pb = partition(b, db);
        const double cb = fv * ((b == own ? 1.0 : 0.0) - pown / z) / z * pb;
        if (cb == 0.0) continue;
        double eb[3];
        const double ib = db > 0.0 ? 1.0 / db : 0.0;
        for (int x = 0; x < 3; ++x) eb[x] = (r[x] - R[3 * b + x]) * ib;
        double gb[3] = {0.0, 0.0, 0.0};
        for (int c = 0; c < natm; ++c) {
          if (c == b) continue;
          const double dc = dist(c), rbc = rinv[b * natm + c], a = ra[b * natm + c];
          const double mu = (db - dc) * rbc;
          double s, ds;
          becke_s(mu + a * (1.0 - mu * mu), s, ds);
          if (s <= 0.0) continue;
          const double k = cb * ds * (1.0 - 2.0 * a * mu) / s;
          const double ic = dc > 0.0 ? 1.0 / dc : 0.0;
          double dmb[3], dmc[3];
          for (int x = 0; x < 3; ++x) {
            const double ec = (r[x] - R[3 * c + x]) * ic;
            const double rr = (R[3 * b + x] - R[3 * c + x]) * (db - dc) * rbc * rbc * rbc;
            dmb[x] = -eb[x] * rbc - rr;         // d mu / d R_B
            dmc[x] = ec * rbc + rr;             // d mu / d R_C
            gown[x] += k * (eb[x] - ec) * rbc;  // d mu / d r: the point moves with its owner
            gb[x] += k * dmb[x];
          }
          for (int x = 0; x < 3; ++x) atomicAdd(&sg[3 * c + x], k * dmc[x]);
        }
        for (int x = 0; x < 3; ++x) atomicAdd(&sg[3 * b + x], gb[x]);
      }
      for (int x = 0; x < 3; ++x) atomicAdd(&sg[3 * own + x], gown[x]);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 3 * natm; i += blockDim.x)
    if (sg[i] != 0.0) atomicAdd(&gacc[i], sg[i]);
}

// Compute t^x_m(g) for a single (vv, q) pair (supports LDA, GGA, mGGA, and SR functionals).
__device__ inline void eval_tval(i64 g, i64 m, int n, i64 ld, i64 ldh, bool mgga, const double* ph, const double* hs,
                                 const double* vv, const double* q, double* t) {
  const double* pm = ph + m * ld;
  const double* hm = hs + m * ldh;
  const double* qm = q + m * ld;
  const double a = vv[g], b[3] = {vv[n + g], vv[2 * n + g], vv[3 * n + g]};
  const double vt_half = mgga ? 2.0 * vv[4LL * n + g] : 0.0;
  const double q0 = qm[g];
  const double inner = a * q0 + b[0] * qm[n + g] + b[1] * qm[2 * n + g] + b[2] * qm[3 * n + g];
  const int hidx[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
  for (int x = 0; x < 3; ++x) {
    double bh = 0.0, hq = 0.0;
    for (int y = 0; y < 3; ++y) {
      const double hxy = hm[hidx[x][y] * n + g];
      bh += b[y] * hxy;
      if (mgga) hq += hxy * qm[(1 + y) * n + g];
    }
    t[x] = pm[(1 + x) * n + g] * inner + bh * q0 + vt_half * hq;
  }
}

// Accumulate moving-point (+2) and orbital-center (-2) contributions for one (vv, q) pair into gacc.
void accum_xc_grad_pair(Device& dev, int n, int na, bool mgga, const double* phi, const double* hes, const double* vv,
                        const double* q, const int* ow, const int* ao, const int* aoat, double* gacc) {
  const i64 ld = 4LL * n, ldh = 6LL * n;
  parallel_for(dev, n, [=] __device__(i64 g) {
    const int o = ow[g];
    if (o < 0) return;
    double u[3] = {0.0, 0.0, 0.0};
    for (i64 m = 0; m < na; ++m) {
      double t[3];
      eval_tval(g, m, n, ld, ldh, mgga, phi, hes, vv, q, t);
      for (int x = 0; x < 3; ++x) u[x] += t[x];
    }
    for (int x = 0; x < 3; ++x) atomicAdd(&gacc[3 * o + x], 2.0 * u[x]);
  });
  parallel_for(dev, na, [=] __device__(i64 m) {
    double u[3] = {0.0, 0.0, 0.0};
    for (i64 g = 0; g < n; ++g) {
      if (ow[g] < 0) continue;
      double t[3];
      eval_tval(g, m, n, ld, ldh, mgga, phi, hes, vv, q, t);
      for (int x = 0; x < 3; ++x) u[x] += t[x];
    }
    const int at = aoat[ao[m]];
    for (int x = 0; x < 3; ++x) atomicAdd(&gacc[3 * at + x], -2.0 * u[x]);
  });
}

// Accumulate moving-point (+2) and orbital-center (-2) contributions for fused relaxed XC gradient:
// t_tot = T(v0, q_tot) + T(vd, q0), where q_tot = q0 + qp (q0 may be nullptr if channel is unoccupied).
void accum_xc_grad_relaxed_pair(Device& dev, int n, int na, bool mgga, const double* phi, const double* hes,
                                const double* vv0, const double* qtot, const double* vvd, const double* q0,
                                const int* ow, const int* ao, const int* aoat, double* gacc) {
  const i64 ld = 4LL * n, ldh = 6LL * n;
  parallel_for(dev, n, [=] __device__(i64 g) {
    const int o = ow[g];
    if (o < 0) return;
    double u[3] = {0.0, 0.0, 0.0};
    for (i64 m = 0; m < na; ++m) {
      double t[3];
      if (qtot) {
        eval_tval(g, m, n, ld, ldh, mgga, phi, hes, vv0, qtot, t);
        for (int x = 0; x < 3; ++x) u[x] += t[x];
      }
      if (q0 && vvd) {
        eval_tval(g, m, n, ld, ldh, mgga, phi, hes, vvd, q0, t);
        for (int x = 0; x < 3; ++x) u[x] += t[x];
      }
    }
    for (int x = 0; x < 3; ++x) atomicAdd(&gacc[3 * o + x], 2.0 * u[x]);
  });
  parallel_for(dev, na, [=] __device__(i64 m) {
    double u[3] = {0.0, 0.0, 0.0};
    for (i64 g = 0; g < n; ++g) {
      if (ow[g] < 0) continue;
      double t[3];
      if (qtot) {
        eval_tval(g, m, n, ld, ldh, mgga, phi, hes, vv0, qtot, t);
        for (int x = 0; x < 3; ++x) u[x] += t[x];
      }
      if (q0 && vvd) {
        eval_tval(g, m, n, ld, ldh, mgga, phi, hes, vvd, q0, t);
        for (int x = 0; x < 3; ++x) u[x] += t[x];
      }
    }
    const int at = aoat[ao[m]];
    for (int x = 0; x < 3; ++x) atomicAdd(&gacc[3 * at + x], -2.0 * u[x]);
  });
}

// Local gather of active AO rows of factor matrix X (nao x ncol -> na x ncol) or symmetric matrix M (nao x nao -> na x na).
void gather_factor_rows(Device& dev, const int* ao_idx, int na, int nao, const double* x, int ncol, double* xsub) {
  parallel_for(dev, static_cast<i64>(na) * ncol, [=] __device__(i64 i) {
    const i64 r = i % na, c = i / na;
    xsub[i] = x[ao_idx[r] + static_cast<i64>(nao) * c];
  });
}

void gather_sym_submatrix(Device& dev, const int* ao_idx, int na, int nao, const double* mat, double* msub) {
  parallel_for(dev, static_cast<i64>(na) * na, [=] __device__(i64 i) {
    const i64 r = i % na, c = i / na;
    msub[i] = mat[ao_idx[r] + static_cast<i64>(nao) * ao_idx[c]];
  });
}

}  // namespace

void GtoGrid::eval_ao2(int c, double* phi, double* hes) {
  const Chunk ch = chunks_[c];
  const int n = ch.n;
  const Shell* sh = shells_;
  const int* sph = sph_;
  const int* ash = act_shell_ + ch.s0;
  const int* acol = act_col_ + ch.s0;
  const double *ex = exps_, *cf = coefs_, *pts = points_ + 4LL * ch.p0, *c2s = c2s_;
  const int nc_all = ncart_;
  const bool cart = cartesian_;
  const i64 ld = 4LL * n, ldh = 6LL * n;
  parallel_for(dev_, static_cast<i64>(n) * ch.ns, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % n), k = static_cast<int>(i / n), s = ash[k];
    const Shell S = sh[s];
    const double d[3] = {pts[4 * g] - S.center[0], pts[4 * g + 1] - S.center[1], pts[4 * g + 2] - S.center[2]};
    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    // radial part R, dR/dx = D x, dD/dx = F x
    double R = 0.0, D = 0.0, F = 0.0;
    for (int p = 0; p < S.nprim; ++p) {
      const double a = ex[S.prim + p], ar2 = a * r2;
      if (ar2 > 60.0) continue;
      const double t = cf[S.prim + p] * exp(-ar2);
      R += t;
      D -= 2.0 * a * t;
      F += 4.0 * a * a * t;
    }
    R *= S.fac;
    D *= S.fac;
    F *= S.fac;
    const int l = S.l;
    double cv[10][kMaxGridCart];
    int m = 0;
    for (int ii = l; ii >= 0; --ii)
      for (int jj = l - ii; jj >= 0; --jj, ++m) {
        const int pw[3] = {ii, jj, l - ii - jj};
        double p[3], q[3], h[3];  // x^i, i x^(i-1), i (i-1) x^(i-2) per axis
        for (int x = 0; x < 3; ++x) {
          p[x] = 1.0;
          q[x] = 0.0;
          h[x] = 0.0;
          for (int t = 0; t < pw[x]; ++t) {
            h[x] = h[x] * d[x] + 2.0 * q[x];
            q[x] = q[x] * d[x] + p[x];
            p[x] *= d[x];
          }
        }
        const double mono = p[0] * p[1] * p[2];
        double gm[3];  // gradient of the monomial
        gm[0] = q[0] * p[1] * p[2];
        gm[1] = p[0] * q[1] * p[2];
        gm[2] = p[0] * p[1] * q[2];
        cv[0][m] = mono * R;
        for (int x = 0; x < 3; ++x) cv[1 + x][m] = gm[x] * R + mono * D * d[x];
        int o = 4;
        for (int x = 0; x < 3; ++x)
          for (int y = x; y < 3; ++y, ++o) {
            double mxy;  // second derivative of the monomial
            if (x == y) {
              mxy = h[x] * p[(x + 1) % 3] * p[(x + 2) % 3];
            } else {
              const int z = 3 - x - y;
              mxy = q[x] * q[y] * p[z];
            }
            cv[o][m] = mxy * R + (gm[x] * d[y] + gm[y] * d[x]) * D + mono * (F * d[x] * d[y] + (x == y ? D : 0.0));
          }
      }
    const int nc = (l + 1) * (l + 2) / 2, nsp = cart ? nc : 2 * l + 1;
    for (int j = 0; j < nsp; ++j) {
      const double* col = c2s + static_cast<i64>(sph[s] + j) * nc_all + S.cart;
      double v[10];
      for (int o = 0; o < 10; ++o) v[o] = 0.0;
      for (int q = 0; q < nc; ++q) {
        const double t = col[q];
        for (int o = 0; o < 10; ++o) v[o] += t * cv[o][q];
      }
      double* op = phi + static_cast<i64>(acol[k] + j) * ld + g;
      for (int o = 0; o < 4; ++o) op[o * n] = v[o];
      double* oh = hes + static_cast<i64>(acol[k] + j) * ldh + g;
      for (int o = 0; o < 6; ++o) oh[o * n] = v[4 + o];
    }
  });
}

void becke_weights(Device& dev, int natm, const double* atoms, const double* radii, int n,
                   const double* points, const int* owner, double* weights) {
  LDFT_REQUIRE(natm > 0 && natm <= kBeckeThreads, "gto: unsupported Becke partition size");
  if (!n) return;
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const auto inv = inverse_distances(natm, atoms);
  const int nn = natm * natm;
  double* r = ar.alloc<double>(3 * natm);
  double* rinv = ar.alloc<double>(nn);
  double* ra = ar.alloc<double>(nn);
  dev.upload(r, atoms, 3 * natm * sizeof(double));
  dev.upload(rinv, inv.data(), nn * sizeof(double));
  dev.upload(ra, radii, nn * sizeof(double));  // a[b,c] stored at c * natm + b
  const int batch = std::min(n, 131072);
  double* pts = ar.alloc<double>(4 * batch);
  int* ow = ar.alloc<int>(batch);
  double* w = ar.alloc<double>(batch);
  int per = 32;
  while (per * natm > kWeightThreads) per /= 2;
  for (int i = 0; i < n; i += batch) {
    const int count = std::min(n - i, batch);
    dev.upload(pts, points + 4LL * i, 4 * count * sizeof(double));
    dev.upload(ow, owner + i, count * sizeof(int));
    weight_kernel<<<(count + per - 1) / per, dim3(per, natm), 0, dev.stream()>>>(count, natm, r, rinv, ra, pts, ow, w);
    LDFT_CUDA(gpuGetLastError());
    dev.download(weights + i, w, count * sizeof(double));
  }
}

void accum_becke_weight_grad(Device& dev, int npoints, const double* d_pts, const int* d_owner,
                             const double* d_vol, const double* d_f, int natm, const double* h_atoms,
                             const double* h_radii_a, double* d_gacc) {
  if (npoints <= 0 || natm <= 0) return;
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const auto rinv = inverse_distances(natm, h_atoms);
  double* d_R = ar.alloc<double>(3LL * natm);
  double* d_rinv = ar.alloc<double>(static_cast<i64>(natm) * natm);
  double* d_ra = ar.alloc<double>(static_cast<i64>(natm) * natm);
  dev.upload(d_R, h_atoms, 3LL * natm * sizeof(double));
  dev.upload(d_rinv, rinv.data(), rinv.size() * sizeof(double));
  dev.upload(d_ra, h_radii_a, static_cast<std::size_t>(natm) * natm * sizeof(double));
  const int blocks = (npoints + kBeckeThreads - 1) / kBeckeThreads;
  if (blocks > 0) {
    becke_grad_kernel<<<blocks, kBeckeThreads, 3 * natm * sizeof(double), dev.stream()>>>(
        npoints, d_pts, d_owner, d_vol, d_f, natm, d_R, d_rinv, d_ra, d_gacc);
    LDFT_CUDA(gpuGetLastError());
  }
}

double GtoGrid::xc_grad(const GtoXc& xc, const double* xf, int ncol, int natm, const std::vector<double>& atoms,
                        const std::vector<int>& ao_atom, const std::vector<int>& owner,
                        const std::vector<double>& vol, const std::vector<double>& radii_a, double* grad) {
  LDFT_REQUIRE(xc.kind >= kGtoLda, "gto xc_grad: invalid XC kind " << xc.kind);
  LDFT_REQUIRE(static_cast<int>(owner.size()) == npoints_ && static_cast<int>(vol.size()) == npoints_,
               "gto xc_grad: " << owner.size() << " owners for " << npoints_ << " points");
  LDFT_REQUIRE(static_cast<int>(ao_atom.size()) == nao_, "gto xc_grad: ao_atom size");
  if (ncol <= 0 || xf == nullptr || npoints_ <= 0) {
    std::fill_n(grad, 3 * natm, 0.0);
    return 0.0;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nm = nact_max_;
  const bool mgga = is_gto_mgga(xc.kind);
  std::vector<int> own_s(npoints_);
  std::vector<double> vol_s(npoints_);
  for (int i = 0; i < npoints_; ++i) {
    own_s[i] = owner[perm_[i]];
    vol_s[i] = vol[perm_[i]];
  }
  int* d_own = ar.alloc<int>(std::max(npoints_, 1));
  double* d_vol = ar.alloc<double>(std::max(npoints_, 1));
  int* d_aoat = ar.alloc<int>(nao_);
  dev_.upload(d_own, own_s.data(), npoints_ * sizeof(int));
  dev_.upload(d_vol, vol_s.data(), npoints_ * sizeof(double));
  dev_.upload(d_aoat, ao_atom.data(), nao_ * sizeof(int));
  const auto rinv = inverse_distances(natm, atoms.data());
  double* d_R = ar.alloc<double>(3LL * natm);
  double* d_rinv = ar.alloc<double>(static_cast<i64>(natm) * natm);
  double* d_ra = ar.alloc<double>(static_cast<i64>(natm) * natm);
  dev_.upload(d_R, atoms.data(), 3LL * natm * sizeof(double));
  dev_.upload(d_rinv, rinv.data(), rinv.size() * sizeof(double));
  dev_.upload(d_ra, radii_a.data(), rinv.size() * sizeof(double));
  double* gacc = ar.alloc_zero<double>(3LL * natm);
  double* fpt = ar.alloc_zero<double>(std::max(npoints_, 1));
  double* phi = ar.alloc<double>(4LL * nb * nm);
  double* hes = ar.alloc<double>(6LL * nb * nm);
  double* xs = ar.alloc<double>(static_cast<i64>(nm) * ncol);
  double* px = ar.alloc<double>(4LL * nb * ncol);
  double* qq = ar.alloc<double>(4LL * nb * nm);
  double* pv = ar.alloc<double>(5LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nw = ar.alloc<double>(nb);
  double exc = 0.0;
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na, p0 = chunks_[c].p0;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    eval_ao2(c, phi, hes);
    density(c, xc, phi, xf, xf, ncol, xs, px, px, pv, ew, nw);
    // Q = (Phi X) X_act^T: 4 n x na
    gemm_f64(dev_, 'N', 'T', static_cast<int>(ld), na, ncol, 1.0, px, static_cast<int>(ld), xs, na, 0.0, qq,
             static_cast<int>(ld));
    const double* pts = points_ + 4LL * p0;
    const double* e1 = ew;
    double* fp = fpt + p0;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      const double w = pts[4 * g + 3];
      fp[g] = w != 0.0 ? e1[g] / w : 0.0;
    });
    const auto s = reduce_sum<1>(dev_, n, [=] __device__(i64 g, double* a) { a[0] += e1[g]; });
    exc += s[0];
    accum_xc_grad_pair(dev_, n, na, mgga, phi, hes, pv, qq, d_own + p0, act_ao_ + chunks_[c].a0, d_aoat, gacc);
  }
  const int blocks = (npoints_ + kBeckeThreads - 1) / kBeckeThreads;
  if (blocks > 0) {
    becke_grad_kernel<<<blocks, kBeckeThreads, 3 * natm * sizeof(double), dev_.stream()>>>(
        npoints_, points_, d_own, d_vol, fpt, natm, d_R, d_rinv, d_ra, gacc);
    LDFT_CUDA(gpuGetLastError());
  }
  dev_.download(grad, gacc, 3LL * natm * sizeof(double));
  return exc;
}

double GtoGrid::xc_grad_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ, int natm,
                            const std::vector<double>& atoms, const std::vector<int>& ao_atom,
                            const std::vector<int>& owner, const std::vector<double>& vol,
                            const std::vector<double>& radii_a, double* grad) {
  LDFT_REQUIRE(xc.kind >= kGtoLda, "gto xc_grad_uks: invalid XC kind " << xc.kind);
  LDFT_REQUIRE(static_cast<int>(owner.size()) == npoints_ && static_cast<int>(vol.size()) == npoints_,
               "gto xc_grad_uks: " << owner.size() << " owners for " << npoints_ << " points");
  LDFT_REQUIRE(static_cast<int>(ao_atom.size()) == nao_, "gto xc_grad_uks: ao_atom size");
  if ((na_occ <= 0 && nb_occ <= 0) || npoints_ <= 0) {
    std::fill_n(grad, 3 * natm, 0.0);
    return 0.0;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nm = nact_max_;
  const bool mgga = is_gto_mgga(xc.kind);
  std::vector<int> own_s(npoints_);
  std::vector<double> vol_s(npoints_);
  for (int i = 0; i < npoints_; ++i) {
    own_s[i] = owner[perm_[i]];
    vol_s[i] = vol[perm_[i]];
  }
  int* d_own = ar.alloc<int>(std::max(npoints_, 1));
  double* d_vol = ar.alloc<double>(std::max(npoints_, 1));
  int* d_aoat = ar.alloc<int>(nao_);
  dev_.upload(d_own, own_s.data(), npoints_ * sizeof(int));
  dev_.upload(d_vol, vol_s.data(), npoints_ * sizeof(double));
  dev_.upload(d_aoat, ao_atom.data(), nao_ * sizeof(int));
  const auto rinv = inverse_distances(natm, atoms.data());
  double* d_R = ar.alloc<double>(3LL * natm);
  double* d_rinv = ar.alloc<double>(static_cast<i64>(natm) * natm);
  double* d_ra = ar.alloc<double>(static_cast<i64>(natm) * natm);
  dev_.upload(d_R, atoms.data(), 3LL * natm * sizeof(double));
  dev_.upload(d_rinv, rinv.data(), rinv.size() * sizeof(double));
  dev_.upload(d_ra, radii_a.data(), rinv.size() * sizeof(double));
  double* gacc = ar.alloc_zero<double>(3LL * natm);
  double* fpt = ar.alloc_zero<double>(std::max(npoints_, 1));
  double* phi = ar.alloc<double>(4LL * nb * nm);
  double* hes = ar.alloc<double>(6LL * nb * nm);
  double* xsa = ar.alloc<double>(static_cast<i64>(nm) * std::max(na_occ, 1));
  double* xsb = ar.alloc<double>(static_cast<i64>(nm) * std::max(nb_occ, 1));
  double* pxa = ar.alloc<double>(4LL * nb * std::max(na_occ, 1));
  double* pxb = ar.alloc<double>(4LL * nb * std::max(nb_occ, 1));
  double* qq = ar.alloc<double>(4LL * nb * nm);
  double* pva = ar.alloc<double>(5LL * nb);
  double* pvb = ar.alloc<double>(5LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nwa = ar.alloc<double>(nb);
  double* nwb = ar.alloc<double>(nb);
  double exc = 0.0;
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na, p0 = chunks_[c].p0;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    eval_ao2(c, phi, hes);
    density_uks(c, xc, phi, xa, na_occ, xb, nb_occ, xsa, xsb, pxa, pxb, pva, pvb, ew, nwa, nwb);
    const double* pts = points_ + 4LL * p0;
    const double* e1 = ew;
    double* fp = fpt + p0;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      const double w = pts[4 * g + 3];
      fp[g] = w != 0.0 ? e1[g] / w : 0.0;
    });
    const auto s = reduce_sum<1>(dev_, n, [=] __device__(i64 g, double* a) { a[0] += e1[g]; });
    exc += s[0];
    const int nocs[2] = {na_occ, nb_occ};
    const double* pxs[2] = {pxa, pxb};
    const double* xss[2] = {xsa, xsb};
    const double* pvs[2] = {pva, pvb};
    for (int spin = 0; spin < 2; ++spin) {
      if (nocs[spin] <= 0) continue;
      gemm_f64(dev_, 'N', 'T', static_cast<int>(ld), na, nocs[spin], 1.0, pxs[spin], static_cast<int>(ld), xss[spin],
               na, 0.0, qq, static_cast<int>(ld));
      accum_xc_grad_pair(dev_, n, na, mgga, phi, hes, pvs[spin], qq, d_own + p0, act_ao_ + chunks_[c].a0, d_aoat, gacc);
    }
  }
  const int blocks = (npoints_ + kBeckeThreads - 1) / kBeckeThreads;
  if (blocks > 0) {
    becke_grad_kernel<<<blocks, kBeckeThreads, 3 * natm * sizeof(double), dev_.stream()>>>(
        npoints_, points_, d_own, d_vol, fpt, natm, d_R, d_rinv, d_ra, gacc);
    LDFT_CUDA(gpuGetLastError());
  }
  dev_.download(grad, gacc, 3LL * natm * sizeof(double));
  return exc;
}

double GtoGrid::xc_grad_relaxed(const GtoXc& xc, const double* xf, int ncol, const double* p_corr, double h, int natm,
                                const std::vector<double>& atoms, const std::vector<int>& ao_atom,
                                const std::vector<int>& owner, const std::vector<double>& vol,
                                const std::vector<double>& radii_a, double* grad) {
  if (p_corr == nullptr) return xc_grad(xc, xf, ncol, natm, atoms, ao_atom, owner, vol, radii_a, grad);
  LDFT_REQUIRE(xc.kind >= kGtoLda, "gto xc_grad_relaxed: invalid XC kind " << xc.kind);
  LDFT_REQUIRE(h > 0.0, "gto xc_grad_relaxed: requires h > 0");
  LDFT_REQUIRE(static_cast<int>(owner.size()) == npoints_ && static_cast<int>(vol.size()) == npoints_,
               "gto xc_grad_relaxed: " << owner.size() << " owners for " << npoints_ << " points");
  LDFT_REQUIRE(static_cast<int>(ao_atom.size()) == nao_, "gto xc_grad_relaxed: ao_atom size");
  if (ncol <= 0 || xf == nullptr || npoints_ <= 0) {
    std::fill_n(grad, 3 * natm, 0.0);
    return 0.0;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nm = nact_max_;
  const bool mgga = is_gto_mgga(xc.kind);
  std::vector<int> own_s(npoints_);
  std::vector<double> vol_s(npoints_);
  for (int i = 0; i < npoints_; ++i) {
    own_s[i] = owner[perm_[i]];
    vol_s[i] = vol[perm_[i]];
  }
  int* d_own = ar.alloc<int>(std::max(npoints_, 1));
  double* d_vol = ar.alloc<double>(std::max(npoints_, 1));
  int* d_aoat = ar.alloc<int>(nao_);
  dev_.upload(d_own, own_s.data(), npoints_ * sizeof(int));
  dev_.upload(d_vol, vol_s.data(), npoints_ * sizeof(double));
  dev_.upload(d_aoat, ao_atom.data(), nao_ * sizeof(int));
  const auto rinv = inverse_distances(natm, atoms.data());
  double* d_R = ar.alloc<double>(3LL * natm);
  double* d_rinv = ar.alloc<double>(static_cast<i64>(natm) * natm);
  double* d_ra = ar.alloc<double>(static_cast<i64>(natm) * natm);
  dev_.upload(d_R, atoms.data(), 3LL * natm * sizeof(double));
  dev_.upload(d_rinv, rinv.data(), rinv.size() * sizeof(double));
  dev_.upload(d_ra, radii_a.data(), rinv.size() * sizeof(double));
  double* gacc = ar.alloc_zero<double>(3LL * natm);
  double* fpt = ar.alloc_zero<double>(std::max(npoints_, 1));
  double* phi = ar.alloc<double>(4LL * nb * nm);
  double* hes = ar.alloc<double>(6LL * nb * nm);
  double* xs = ar.alloc<double>(static_cast<i64>(nm) * ncol);
  double* px = ar.alloc<double>(4LL * nb * ncol);
  double* msub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* q0 = ar.alloc<double>(4LL * nb * nm);
  double* qp = ar.alloc<double>(4LL * nb * nm);
  double* pv0 = ar.alloc<double>(5LL * nb);
  double* pvd = ar.alloc<double>(5LL * nb);
  double* ew0 = ar.alloc<double>(nb);
  double* ewd = ar.alloc<double>(nb);
  double exc = 0.0;
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na, p0 = chunks_[c].p0;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const int* ao_idx = act_ao_ + chunks_[c].a0;
    eval_ao2(c, phi, hes);
    // Q0 = (Phi X_act) X_act^T, QP = Phi P_act
    gather_factor_rows(dev_, ao_idx, na, nao_, xf, ncol, xs);
    gemm_f64(dev_, 'N', 'N', static_cast<int>(ld), ncol, na, 1.0, phi, static_cast<int>(ld), xs, na, 0.0, px,
             static_cast<int>(ld));
    gemm_f64(dev_, 'N', 'T', static_cast<int>(ld), na, ncol, 1.0, px, static_cast<int>(ld), xs, na, 0.0, q0,
             static_cast<int>(ld));
    gather_sym_submatrix(dev_, ao_idx, na, nao_, p_corr, msub);
    gemm_f64(dev_, 'N', 'N', static_cast<int>(ld), na, na, 1.0, phi, static_cast<int>(ld), msub, na, 0.0, qp,
             static_cast<int>(ld));
    xc_pot_and_deriv(c, xc, phi, q0, qp, h, pv0, pvd, ew0, ewd);
    // Combine fpt[g] = (ew0 + ewd) / w for Becke weight response; reuse qp as q_tot = q0 + qp.
    const double* pts = points_ + 4LL * p0;
    const double *e0p = ew0, *edp = ewd;
    double* fp = fpt + p0;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      const double w = pts[4 * g + 3];
      fp[g] = w != 0.0 ? (e0p[g] + edp[g]) / w : 0.0;
    });
    const auto s = reduce_sum<1>(dev_, n, [=] __device__(i64 g, double* a) { a[0] += e0p[g]; });
    exc += s[0];
    const double* q0c = q0;
    double* qtp = qp;
    parallel_for(dev_, ld * na, [=] __device__(i64 i) { qtp[i] += q0c[i]; });
    accum_xc_grad_relaxed_pair(dev_, n, na, mgga, phi, hes, pv0, qp, pvd, q0, d_own + p0, ao_idx, d_aoat, gacc);
  }
  const int blocks = (npoints_ + kBeckeThreads - 1) / kBeckeThreads;
  if (blocks > 0) {
    becke_grad_kernel<<<blocks, kBeckeThreads, 3 * natm * sizeof(double), dev_.stream()>>>(
        npoints_, points_, d_own, d_vol, fpt, natm, d_R, d_rinv, d_ra, gacc);
    LDFT_CUDA(gpuGetLastError());
  }
  dev_.download(grad, gacc, 3LL * natm * sizeof(double));
  return exc;
}

double GtoGrid::xc_grad_relaxed_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ,
                                    const double* pa_corr, const double* pb_corr, double h, int natm,
                                    const std::vector<double>& atoms, const std::vector<int>& ao_atom,
                                    const std::vector<int>& owner, const std::vector<double>& vol,
                                    const std::vector<double>& radii_a, double* grad) {
  if (pa_corr == nullptr && pb_corr == nullptr)
    return xc_grad_uks(xc, xa, na_occ, xb, nb_occ, natm, atoms, ao_atom, owner, vol, radii_a, grad);
  LDFT_REQUIRE(xc.kind >= kGtoLda, "gto xc_grad_relaxed_uks: invalid XC kind " << xc.kind);
  LDFT_REQUIRE(h > 0.0, "gto xc_grad_relaxed_uks: requires h > 0");
  LDFT_REQUIRE(static_cast<int>(owner.size()) == npoints_ && static_cast<int>(vol.size()) == npoints_,
               "gto xc_grad_relaxed_uks: " << owner.size() << " owners for " << npoints_ << " points");
  LDFT_REQUIRE(static_cast<int>(ao_atom.size()) == nao_, "gto xc_grad_relaxed_uks: ao_atom size");
  if ((na_occ <= 0 && nb_occ <= 0) || npoints_ <= 0) {
    std::fill_n(grad, 3 * natm, 0.0);
    return 0.0;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nm = nact_max_;
  const bool mgga = is_gto_mgga(xc.kind);
  std::vector<int> own_s(npoints_);
  std::vector<double> vol_s(npoints_);
  for (int i = 0; i < npoints_; ++i) {
    own_s[i] = owner[perm_[i]];
    vol_s[i] = vol[perm_[i]];
  }
  int* d_own = ar.alloc<int>(std::max(npoints_, 1));
  double* d_vol = ar.alloc<double>(std::max(npoints_, 1));
  int* d_aoat = ar.alloc<int>(nao_);
  dev_.upload(d_own, own_s.data(), npoints_ * sizeof(int));
  dev_.upload(d_vol, vol_s.data(), npoints_ * sizeof(double));
  dev_.upload(d_aoat, ao_atom.data(), nao_ * sizeof(int));
  const auto rinv = inverse_distances(natm, atoms.data());
  double* d_R = ar.alloc<double>(3LL * natm);
  double* d_rinv = ar.alloc<double>(static_cast<i64>(natm) * natm);
  double* d_ra = ar.alloc<double>(static_cast<i64>(natm) * natm);
  dev_.upload(d_R, atoms.data(), 3LL * natm * sizeof(double));
  dev_.upload(d_rinv, rinv.data(), rinv.size() * sizeof(double));
  dev_.upload(d_ra, radii_a.data(), rinv.size() * sizeof(double));
  double* gacc = ar.alloc_zero<double>(3LL * natm);
  double* fpt = ar.alloc_zero<double>(std::max(npoints_, 1));
  double* phi = ar.alloc<double>(4LL * nb * nm);
  double* hes = ar.alloc<double>(6LL * nb * nm);
  const int nmax = std::max(1, std::max(na_occ, nb_occ));
  double* xs = ar.alloc<double>(static_cast<i64>(nm) * nmax);
  double* px = ar.alloc<double>(4LL * nb * nmax);
  double* msub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* q0a = (na_occ > 0 && xa) ? ar.alloc<double>(4LL * nb * nm) : nullptr;
  double* q0b = (nb_occ > 0 && xb) ? ar.alloc<double>(4LL * nb * nm) : nullptr;
  double* qpa = pa_corr ? ar.alloc<double>(4LL * nb * nm) : nullptr;
  double* qpb = pb_corr ? ar.alloc<double>(4LL * nb * nm) : nullptr;
  double* pv0a = ar.alloc<double>(5LL * nb);
  double* pv0b = ar.alloc<double>(5LL * nb);
  double* pvda = ar.alloc<double>(5LL * nb);
  double* pvdb = ar.alloc<double>(5LL * nb);
  double* ew0 = ar.alloc<double>(nb);
  double* ewd = ar.alloc<double>(nb);
  double exc = 0.0;
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na, p0 = chunks_[c].p0;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const int* ao_idx = act_ao_ + chunks_[c].a0;
    eval_ao2(c, phi, hes);
    if (q0a) {
      gather_factor_rows(dev_, ao_idx, na, nao_, xa, na_occ, xs);
      gemm_f64(dev_, 'N', 'N', static_cast<int>(ld), na_occ, na, 1.0, phi, static_cast<int>(ld), xs, na, 0.0, px,
               static_cast<int>(ld));
      gemm_f64(dev_, 'N', 'T', static_cast<int>(ld), na, na_occ, 1.0, px, static_cast<int>(ld), xs, na, 0.0, q0a,
               static_cast<int>(ld));
    }
    if (q0b) {
      gather_factor_rows(dev_, ao_idx, na, nao_, xb, nb_occ, xs);
      gemm_f64(dev_, 'N', 'N', static_cast<int>(ld), nb_occ, na, 1.0, phi, static_cast<int>(ld), xs, na, 0.0, px,
               static_cast<int>(ld));
      gemm_f64(dev_, 'N', 'T', static_cast<int>(ld), na, nb_occ, 1.0, px, static_cast<int>(ld), xs, na, 0.0, q0b,
               static_cast<int>(ld));
    }
    if (qpa) {
      gather_sym_submatrix(dev_, ao_idx, na, nao_, pa_corr, msub);
      gemm_f64(dev_, 'N', 'N', static_cast<int>(ld), na, na, 1.0, phi, static_cast<int>(ld), msub, na, 0.0, qpa,
               static_cast<int>(ld));
    }
    if (qpb) {
      gather_sym_submatrix(dev_, ao_idx, na, nao_, pb_corr, msub);
      gemm_f64(dev_, 'N', 'N', static_cast<int>(ld), na, na, 1.0, phi, static_cast<int>(ld), msub, na, 0.0, qpb,
               static_cast<int>(ld));
    }
    xc_pot_and_deriv_uks(c, xc, phi, q0a, q0b, qpa, qpb, h, pv0a, pv0b, pvda, pvdb, ew0, ewd);
    const double* pts = points_ + 4LL * p0;
    const double *e0p = ew0, *edp = ewd;
    double* fp = fpt + p0;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      const double w = pts[4 * g + 3];
      fp[g] = w != 0.0 ? (e0p[g] + edp[g]) / w : 0.0;
    });
    const auto s = reduce_sum<1>(dev_, n, [=] __device__(i64 g, double* a) { a[0] += e0p[g]; });
    exc += s[0];
    // Spin alpha: q_tot = q0a + qpa (in-place in qpa if present, else q0a)
    if (q0a || qpa) {
      const double* qtot_a = q0a;
      if (qpa) {
        if (q0a) {
          const double* q0c = q0a;
          double* qtp = qpa;
          parallel_for(dev_, ld * na, [=] __device__(i64 i) { qtp[i] += q0c[i]; });
        }
        qtot_a = qpa;
      }
      accum_xc_grad_relaxed_pair(dev_, n, na, mgga, phi, hes, pv0a, qtot_a, pvda, q0a, d_own + p0, ao_idx, d_aoat,
                                 gacc);
    }
    // Spin beta: q_tot = q0b + qpb (in-place in qpb if present, else q0b)
    if (q0b || qpb) {
      const double* qtot_b = q0b;
      if (qpb) {
        if (q0b) {
          const double* q0c = q0b;
          double* qtp = qpb;
          parallel_for(dev_, ld * na, [=] __device__(i64 i) { qtp[i] += q0c[i]; });
        }
        qtot_b = qpb;
      }
      accum_xc_grad_relaxed_pair(dev_, n, na, mgga, phi, hes, pv0b, qtot_b, pvdb, q0b, d_own + p0, ao_idx, d_aoat,
                                 gacc);
    }
  }
  const int blocks = (npoints_ + kBeckeThreads - 1) / kBeckeThreads;
  if (blocks > 0) {
    becke_grad_kernel<<<blocks, kBeckeThreads, 3 * natm * sizeof(double), dev_.stream()>>>(
        npoints_, points_, d_own, d_vol, fpt, natm, d_R, d_rinv, d_ra, gacc);
    LDFT_CUDA(gpuGetLastError());
  }
  dev_.download(grad, gacc, 3LL * natm * sizeof(double));
  return exc;
}

}  // namespace ldft::gto
