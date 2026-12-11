// Layer 3 (operators): local density fitting (sparse three-centre tensor) over a Gaussian basis (gto_ldf.hpp).
//
// Refs:
//   - P. Merlot et al., J. Comput. Chem. 34, 1486 (2013) (PARI-K)
//   - S. Manzer, E. Epifanovsky, M. Head-Gordon, J. Chem. Theory Comput. 11, 518 (2015) (PARI-K)
//   - L. N. Wirz, S. S. Reine, T. B. Pedersen, J. Chem. Theory Comput. 13, 4897 (2017) (local DF domains)
//   - B. I. Dunlap, J. W. D. Connolly, J. R. Sabin, J. Chem. Phys. 71, 3396 (1979);
//     O. Vahtras, J. Almlof, M. W. Feyereisen, Chem. Phys. Lett. 213, 514 (1993) (global DF-J)
#include "operators/gto_ldf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "core/phase_timer.hpp"
#include "numerics/blas.hpp"
#include "numerics/gto_rys.hpp"
#include "numerics/host_lapack.hpp"
#include "numerics/ozaki.hpp"

namespace ldft::gto {
namespace {

constexpr bool kGiaoF32Default = true;

int ncart(int l) { return (l + 1) * (l + 2) / 2; }

void gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
          const double* b, int ldb, double beta, double* c, int ldc) {
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

inline int grid_for(i64 n) { return static_cast<int>(std::min<i64>(65535, std::max<i64>(1, (n + 255) / 256))); }

template <class T>
__global__ void gather_rows_k(const T* __restrict__ x, int nao, const int* __restrict__ idx, int nr, int nc,
                              T* __restrict__ out) {
  const i64 tot = static_cast<i64>(nr) * nc;
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < tot;
       i += static_cast<i64>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(i % nr), c = static_cast<int>(i / nr);
    out[i] = x[idx[r] + static_cast<i64>(c) * nao];
  }
}

// T1[p + nd * (a + na * i)] -> G[p_idx[p] + naux * (i + nc * ao_a[a])] += T1
template <class T>
__global__ void scatter_add_dir1_k(const T* __restrict__ t1, int nd, int na, int nc, const int* __restrict__ p_idx,
                                   const int* __restrict__ ao_a, int naux, T* __restrict__ g) {
  const i64 tot = static_cast<i64>(nd) * na * nc;
  for (i64 idx = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; idx < tot;
       idx += static_cast<i64>(gridDim.x) * blockDim.x) {
    const int p = static_cast<int>(idx % nd);
    const i64 t = idx / nd;
    const int a = static_cast<int>(t % na), i = static_cast<int>(t / na);
    const i64 dst = static_cast<i64>(p_idx[p]) + static_cast<i64>(naux) * (i + static_cast<i64>(nc) * ao_a[a]);
    g[dst] += t1[idx];
  }
}

// T2[p + nd * (i + nc * b)] -> G[p_idx[p] + naux * (i + nc * ao_b[b])] += T2
template <class T>
__global__ void scatter_add_dir2_k(const T* __restrict__ t2, int nd, int nc, int nb, const int* __restrict__ p_idx,
                                   const int* __restrict__ ao_b, int naux, T* __restrict__ g) {
  const i64 tot = static_cast<i64>(nd) * nc * nb;
  for (i64 idx = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; idx < tot;
       idx += static_cast<i64>(gridDim.x) * blockDim.x) {
    const int p = static_cast<int>(idx % nd);
    const i64 t = idx / nd;
    const int i = static_cast<int>(t % nc), b = static_cast<int>(t / nc);
    const i64 dst = static_cast<i64>(p_idx[p]) + static_cast<i64>(naux) * (i + static_cast<i64>(nc) * ao_b[b]);
    g[dst] += t2[idx];
  }
}

__global__ void symmetrize_c_diag_k(double* __restrict__ c, int nd, int na) {
  const i64 tot = static_cast<i64>(nd) * na * na;
  for (i64 idx = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; idx < tot;
       idx += static_cast<i64>(gridDim.x) * blockDim.x) {
    const int p = static_cast<int>(idx % nd);
    const i64 t = idx / nd;
    const int a = static_cast<int>(t % na), b = static_cast<int>(t / na);
    if (a <= b) continue;
    const i64 i1 = p + static_cast<i64>(nd) * (a + static_cast<i64>(na) * b);
    const i64 i2 = p + static_cast<i64>(nd) * (b + static_cast<i64>(na) * a);
    const double v = 0.5 * (c[i1] + c[i2]);
    c[i1] = v;
    c[i2] = v;
  }
}

__global__ void pair_norm_k(const double* __restrict__ c, const double* __restrict__ iab, int nd, int na, int nb,
                            double* __restrict__ out) {
  const i64 nab = static_cast<i64>(na) * nb;
  for (i64 ab = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; ab < nab;
       ab += static_cast<i64>(gridDim.x) * blockDim.x) {
    const double* cp = c + ab * nd;
    const double* ip = iab + ab * nd;
    double s = 0.0;
    for (int p = 0; p < nd; ++p) s += cp[p] * ip[p];
    out[ab] = s > 0.0 ? sqrt(s) : 0.0;
  }
}

__global__ void shell_max_d_k(const double* __restrict__ d_cart, int nco, const int* __restrict__ a0,
                              const int* __restrict__ na, const int* __restrict__ b0, const int* __restrict__ nb,
                              int npair, double* __restrict__ out) {
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < npair; k += gridDim.x * blockDim.x) {
    const int ca = a0[k], nca = na[k], cb = b0[k], ncb = nb[k];
    double mx = 0.0;
    for (int ib = 0; ib < ncb; ++ib)
      for (int ia = 0; ia < nca; ++ia) {
        const double v = fabs(d_cart[(ca + ia) + static_cast<i64>(cb + ib) * nco]);
        if (v > mx) mx = v;
      }
    out[k] = mx;
  }
}

__global__ void add_f32_to_f64_k(const float* __restrict__ src, i64 n, double* __restrict__ dst) {
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<i64>(gridDim.x) * blockDim.x)
    dst[i] += static_cast<double>(src[i]);
}

__global__ void cast_f64_to_f32_k(const double* __restrict__ src, i64 n, float* __restrict__ dst) {
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<i64>(gridDim.x) * blockDim.x)
    dst[i] = static_cast<float>(src[i]);
}

__global__ void symmetrize_lower_k(double* __restrict__ mat, int n) {
  const i64 nn = static_cast<i64>(n) * n;
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < nn;
       i += static_cast<i64>(gridDim.x) * blockDim.x) {
    const i64 r = i % n, c = i / n;
    if (r > c) mat[c + r * n] = mat[r + c * n];
  }
}

__global__ void symmetrize_avg_k(const double* __restrict__ in, double* __restrict__ out, int n) {
  const i64 nn = static_cast<i64>(n) * n;
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < nn;
       i += static_cast<i64>(gridDim.x) * blockDim.x) {
    const i64 r = i % n, c = i / n;
    out[i] = 0.5 * (in[i] + in[c + r * n]);
  }
}

__global__ void diff_k(const double* __restrict__ a, const double* __restrict__ b, i64 n, double* __restrict__ out) {
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<i64>(gridDim.x) * blockDim.x)
    out[i] = a[i] - b[i];
}

__global__ void add_k(const double* __restrict__ a, const double* __restrict__ b, i64 n, double* __restrict__ out) {
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<i64>(gridDim.x) * blockDim.x)
    out[i] = a[i] + b[i];
}

__global__ void max_abs_block_k(const double* __restrict__ a, i64 n, double* __restrict__ bmax) {
  __shared__ double sm[256];
  double mx = 0.0;
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<i64>(gridDim.x) * blockDim.x) {
    const double v = fabs(a[i]);
    if (v > mx) mx = v;
  }
  sm[threadIdx.x] = mx;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s && sm[threadIdx.x + s] > sm[threadIdx.x]) sm[threadIdx.x] = sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) bmax[blockIdx.x] = sm[0];
}

double max_abs_dev(Device& dev, const double* a, i64 n) {
  if (n <= 0) return 0.0;
  ArenaScope sc(dev.arena());
  const int nb = static_cast<int>(std::min<i64>(256, (n + 255) / 256));
  double* bmax = dev.arena().alloc<double>(nb);
  max_abs_block_k<<<nb, 256, 0, dev.stream()>>>(a, n, bmax);
  LDFT_CUDA(gpuGetLastError());
  std::vector<double> h(nb);
  dev.download(h.data(), bmax, nb * sizeof(double));
  double mx = 0.0;
  for (double v : h) mx = std::max(mx, v);
  return mx;
}

// Cyclic Jacobi eigensolver fallback (only when a local metric submatrix is near-singular AND no host LAPACK).
void jacobi_syev(int n, std::vector<double>& a, std::vector<double>& w, std::vector<double>& v) {
  v.assign(static_cast<std::size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) v[i + i * n] = 1.0;
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = 0.0;
    for (int q = 0; q < n; ++q)
      for (int p = 0; p < q; ++p) off += a[p + q * n] * a[p + q * n];
    if (off < 1e-28) break;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) {
        const double apq = a[p + q * n];
        if (std::fabs(apq) < 1e-16) continue;
        const double app = a[p + p * n], aqq = a[q + q * n];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
        a[p + p * n] = app - t * apq;
        a[q + q * n] = aqq + t * apq;
        a[p + q * n] = a[q + p * n] = 0.0;
        for (int r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          const double arp = a[r + p * n], arq = a[r + q * n];
          a[r + p * n] = a[p + r * n] = c * arp - s * arq;
          a[r + q * n] = a[q + r * n] = s * arp + c * arq;
        }
        for (int r = 0; r < n; ++r) {
          const double vrp = v[r + p * n], vrq = v[r + q * n];
          v[r + p * n] = c * vrp - s * vrq;
          v[r + q * n] = s * vrp + c * vrq;
        }
      }
  }
  w.resize(n);
  for (int i = 0; i < n; ++i) w[i] = a[i + i * n];
}

// Invert symmetric positive-definite local metric submatrix m_sub (n x n, col-major) into minv (n x n).
// Uses Cholesky L L^T when well-conditioned (smallest pivot^2 > 1e3 * lindep * max_diag), else pseudo-inverse.
void invert_local_metric(int n, const std::vector<double>& m_sub, double lindep, std::vector<double>& minv) {
  minv.assign(static_cast<std::size_t>(n) * n, 0.0);
  double max_diag = 1.0;
  for (int i = 0; i < n; ++i) max_diag = std::max(max_diag, m_sub[static_cast<std::size_t>(i) * n + i]);
  const double piv_thr = 1e3 * lindep * max_diag;

  // Lower-triangular Cholesky L (row-major L[i*n + j] for cache-friendly inner dots).
  std::vector<double> L(static_cast<std::size_t>(n) * n, 0.0);
  bool ok = true;
  for (int i = 0; i < n && ok; ++i) {
    double* li = L.data() + static_cast<std::size_t>(i) * n;
    for (int j = 0; j <= i; ++j) {
      const double* lj = L.data() + static_cast<std::size_t>(j) * n;
      double s = m_sub[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n];
      for (int k = 0; k < j; ++k) s -= li[k] * lj[k];
      if (i == j) {
        if (s <= piv_thr) {
          ok = false;
          break;
        }
        li[i] = std::sqrt(s);
      } else {
        li[j] = s / lj[j];
      }
    }
  }
  if (ok) {
    // Invert lower triangular L into Linv (row-major, lower triangular).
    std::vector<double> Linv(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
      const double* li = L.data() + static_cast<std::size_t>(i) * n;
      double* inv_i = Linv.data() + static_cast<std::size_t>(i) * n;
      const double inv_diag = 1.0 / li[i];
      inv_i[i] = inv_diag;
      for (int j = 0; j < i; ++j) {
        double s = 0.0;
        for (int k = j; k < i; ++k) s += li[k] * Linv[static_cast<std::size_t>(k) * n + j];
        inv_i[j] = -s * inv_diag;
      }
    }
    // M^-1 = L^-T L^-1 (symmetric: col-major = row-major).
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) {
        double s = 0.0;
        for (int k = i; k < n; ++k)
          s += Linv[static_cast<std::size_t>(k) * n + i] * Linv[static_cast<std::size_t>(k) * n + j];
        minv[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] = s;
        minv[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * n] = s;
      }
    return;
  }

  // Fallback: symmetric eigendecomposition pseudo-inverse above lindep.
  std::vector<double> a = m_sub, w(n), v;
  int info = -1;
#pragma omp critical(ldft_ldf_syevd)
  {
    if (!host_lapack::library().empty()) info = host_lapack::syevd(n, a.data(), w.data());
  }
  if (info == 0) {
    v.swap(a);
  } else {
    a = m_sub;
    jacobi_syev(n, a, w, v);
  }
  for (int k = 0; k < n; ++k) {
    if (w[k] <= lindep) continue;
    const double invw = 1.0 / w[k];
    const double* vk = v.data() + static_cast<std::size_t>(k) * n;
    for (int j = 0; j < n; ++j) {
      const double f = vk[j] * invw;
      double* col = minv.data() + static_cast<std::size_t>(j) * n;
      for (int i = 0; i < n; ++i) col[i] += vk[i] * f;
    }
  }
}

// Extract sub-block of block-diagonal cart2sph matrix for a subset of shells (col-major: nc_sub x ns_sub).
void extract_sub_c2s(const HostBasis& h, const std::vector<int>& sh_list, const std::vector<int>& sh_sph0,
                     bool is_cart, std::vector<double>& out, int& nc_sub, int& ns_sub) {
  nc_sub = 0;
  ns_sub = 0;
  for (int s : sh_list) {
    nc_sub += ncart(h.shells[s].l);
    ns_sub += is_cart ? ncart(h.shells[s].l) : 2 * h.shells[s].l + 1;
  }
  out.assign(static_cast<std::size_t>(nc_sub) * ns_sub, 0.0);
  int c_off = 0, s_off = 0;
  for (int s : sh_list) {
    const int nc = ncart(h.shells[s].l);
    const int ns = is_cart ? nc : 2 * h.shells[s].l + 1;
    const int c0 = h.shells[s].cart, s0 = sh_sph0[s];
    for (int j = 0; j < ns; ++j)
      for (int i = 0; i < nc; ++i)
        out[static_cast<std::size_t>(c_off + i) + static_cast<std::size_t>(s_off + j) * nc_sub] =
            h.c2s[static_cast<std::size_t>(c0 + i) * h.nsph + (s0 + j)];
    c_off += nc;
    s_off += ns;
  }
}

}  // namespace

GtoDf::DevBasis GtoLdf::upload(HostBasis& h) {
  GtoDf::DevBasis d;
  d.nshell = static_cast<int>(h.shells.size());
  d.ncart = 0;
  for (Shell& s : h.shells) {
    s.cart = d.ncart;
    d.ncart += ncart(s.l);
  }
  d.nsph = h.nsph;
  LDFT_REQUIRE(static_cast<i64>(h.c2s.size()) == static_cast<i64>(d.ncart) * d.nsph,
               "gto_ldf: cart2sph size mismatch");
  std::vector<double> cm(h.c2s.size());
  for (int i = 0; i < d.ncart; ++i)
    for (int j = 0; j < d.nsph; ++j) cm[static_cast<i64>(j) * d.ncart + i] = h.c2s[static_cast<i64>(i) * d.nsph + j];
  auto& ar = dev_.arena();
  d.c2s = ar.alloc<double>(cm.size());
  dev_.upload(d.c2s, cm.data(), cm.size() * sizeof(double));
  const bool cart = d.nsph == d.ncart;
  std::vector<int> st, cn;
  for (const Shell& s : h.shells) {
    const int np = cart ? ncart(s.l) : 2 * s.l + 1;
    for (int j = 0; j < np; ++j) {
      st.push_back(s.cart);
      cn.push_back(ncart(s.l));
    }
  }
  LDFT_REQUIRE(static_cast<int>(st.size()) == d.nsph, "gto_ldf: spherical count mismatch");
  d.sph_start = ar.alloc<int>(d.nsph);
  d.sph_cnt = ar.alloc<int>(d.nsph);
  dev_.upload(d.sph_start, st.data(), st.size() * sizeof(int));
  dev_.upload(d.sph_cnt, cn.data(), cn.size() * sizeof(int));
  return d;
}

void GtoLdf::sph_axis(const GtoDf::DevBasis& b, int j0, int nj, int cbase, i64 na, i64 nouter, const double* in,
                      i64 is_j, i64 is_o, double* out, i64 os_j, i64 os_o) {
  const int* st = b.sph_start;
  const int* cn = b.sph_cnt;
  const double* t = b.c2s;
  const i64 ldc = b.ncart;
  parallel_for(dev_, na * nj * nouter, [=] __device__(i64 i) {
    const i64 a = i % na, j = (i / na) % nj, o = i / (na * nj);
    const i64 jj = j0 + j;
    const int s = st[jj], n = cn[jj];
    const double* col = t + jj * ldc + s;
    const double* src = in + a + (s - cbase) * is_j + o * is_o;
    double acc = 0.0;
    for (int k = 0; k < n; ++k) acc += col[k] * src[k * is_j];
    out[a + j * os_j + o * os_o] = acc;
  });
}

void GtoLdf::orb_to_sph(const double* cart, double* tmp, double* out, int cb) {
  const i64 nco = orb_.ncart, ns = orb_.nsph;
  sph_axis(orb_, 0, static_cast<int>(ns), 0, nco, cb, cart, nco, nco * nco, tmp, nco, nco * ns);
  sph_axis(orb_, 0, static_cast<int>(ns), 0, 1, ns * cb, tmp, 1, nco, out, 1, ns);
}

GtoLdf::GtoLdf(Device& dev, HostBasis orb, HostBasis aux, double rdom_bohr, double pair_cut, double lindep)
    : dev_(dev), orb_h_(std::move(orb)), aux_h_(std::move(aux)), rdom_bohr_(rdom_bohr), pair_cut_(pair_cut),
      lindep_(lindep) {
  for (const Shell& s : orb_h_.shells) LDFT_REQUIRE(2 * s.l + 1 <= kMaxLPair, "gto_ldf: orbital l " << s.l);
  for (const Shell& s : aux_h_.shells) LDFT_REQUIRE(s.l <= kMaxLAux, "gto_ldf: auxiliary l " << s.l);
  orb_ = upload(orb_h_);
  aux_ = upload(aux_h_);

  all_h_ = orb_h_.shells;
  const int np_orb = static_cast<int>(orb_h_.exps.size());
  for (Shell s : aux_h_.shells) {
    s.prim += np_orb;
    all_h_.push_back(s);
  }
  std::vector<double> e = orb_h_.exps, c = orb_h_.coefs;
  e.insert(e.end(), aux_h_.exps.begin(), aux_h_.exps.end());
  c.insert(c.end(), aux_h_.coefs.begin(), aux_h_.coefs.end());
  Shell unit{};
  unit.fac = 1.0;
  unit.l = 0;
  unit.nprim = 1;
  unit.prim = static_cast<int>(e.size());
  unit.cart = 0;
  all_h_.push_back(unit);
  e.push_back(0.0);
  c.push_back(1.0);

  auto& ar = dev_.arena();
  Shell* d_all = ar.alloc<Shell>(all_h_.size());
  dev_.upload(d_all, all_h_.data(), all_h_.size() * sizeof(Shell));
  double* d_e = ar.alloc<double>(e.size());
  double* d_c = ar.alloc<double>(c.size());
  dev_.upload(d_e, e.data(), e.size() * sizeof(double));
  dev_.upload(d_c, c.data(), c.size() * sizeof(double));
  orb_.shells = d_all;
  aux_.shells = d_all + orb_.nshell;
  orb_.exps = aux_.exps = d_e;
  orb_.coefs = aux_.coefs = d_c;

  // Build screened j_pairs_ (threshold 1e-15 * 0.5, identical to GtoDf) for exact DF-J and GIAO.
  double cfac = 0.0;
  for (const Shell& s : aux_h_.shells) cfac = std::max(cfac, std::fabs(s.fac));
  std::vector<double> jp_mx;
  for (int a = 0; a < orb_.nshell; ++a)
    for (int b = 0; b <= a; ++b) {
      const Shell &A = orb_h_.shells[a], &B = orb_h_.shells[b];
      double ab2 = 0.0;
      for (int x = 0; x < 3; ++x) ab2 += (A.center[x] - B.center[x]) * (A.center[x] - B.center[x]);
      double mx = 0.0;
      for (int i = 0; i < A.nprim; ++i)
        for (int j = 0; j < B.nprim; ++j) {
          const double al = orb_h_.exps[A.prim + i], be = orb_h_.exps[B.prim + j];
          mx = std::max(mx, std::fabs(std::exp(-al * be / (al + be) * ab2) * orb_h_.coefs[A.prim + i] *
                                      orb_h_.coefs[B.prim + j] * A.fac * B.fac));
        }
      if (mx * cfac >= 1e-15 * 0.5) {
        j_pairs_.push_back({a, b});
        jp_mx.push_back(mx);
      }
    }
  // Stable sort by l_a + l_b (keeping jp_mx in sync via permutation).
  std::vector<int> perm(j_pairs_.size());
  std::iota(perm.begin(), perm.end(), 0);
  auto lsum = [&](int idx) { return orb_h_.shells[j_pairs_[idx].first].l + orb_h_.shells[j_pairs_[idx].second].l; };
  std::stable_sort(perm.begin(), perm.end(), [&](int x, int y) { return lsum(x) < lsum(y); });
  std::vector<std::pair<int, int>> jps(j_pairs_.size());
  q_pair_.resize(j_pairs_.size());
  for (std::size_t i = 0; i < perm.size(); ++i) {
    jps[i] = j_pairs_[perm[i]];
    q_pair_[i] = std::max(1e-6, 100.0 * jp_mx[perm[i]]);  // conservative fallback; tightened in build()
  }
  j_pairs_.swap(jps);
  for (int L = 0; L <= std::max(kSmallL, kSmallLR); ++L)
    pair_upto_[L] = static_cast<int>(std::count_if(j_pairs_.begin(), j_pairs_.end(), [&](const auto& ab) {
      return orb_h_.shells[ab.first].l + orb_h_.shells[ab.second].l <= L;
    }));

  // Upload shell indices, cart ranges, and q_pair_ for j_pairs_.
  const int njp = static_cast<int>(j_pairs_.size());
  std::vector<int> ja(njp), jb(njp), a0(njp), na(njp), b0(njp), nb(njp);
  for (int k = 0; k < njp; ++k) {
    ja[k] = j_pairs_[k].first;
    jb[k] = j_pairs_[k].second;
    const Shell &A = orb_h_.shells[ja[k]], &B = orb_h_.shells[jb[k]];
    a0[k] = A.cart;
    na[k] = ncart(A.l);
    b0[k] = B.cart;
    nb[k] = ncart(B.l);
  }
  d_jp_a_ = ar.alloc<int>(std::max(1, njp));
  d_jp_b_ = ar.alloc<int>(std::max(1, njp));
  d_q_pair_ = ar.alloc<double>(std::max(1, njp));
  d_q_aux_ = ar.alloc<double>(std::max(1, aux_.nshell));
  d_jp_a0_ = ar.alloc<int>(std::max(1, njp));
  d_jp_na_ = ar.alloc<int>(std::max(1, njp));
  d_jp_b0_ = ar.alloc<int>(std::max(1, njp));
  d_jp_nb_ = ar.alloc<int>(std::max(1, njp));
  if (njp > 0) {
    dev_.upload(d_jp_a_, ja.data(), njp * sizeof(int));
    dev_.upload(d_jp_b_, jb.data(), njp * sizeof(int));
    dev_.upload(d_q_pair_, q_pair_.data(), njp * sizeof(double));
    dev_.upload(d_jp_a0_, a0.data(), njp * sizeof(int));
    dev_.upload(d_jp_na_, na.data(), njp * sizeof(int));
    dev_.upload(d_jp_b0_, b0.data(), njp * sizeof(int));
    dev_.upload(d_jp_nb_, nb.data(), njp * sizeof(int));
  }

  // Rys tables (FP64 and FP32).
  const std::vector<double> tab = build_rys_table();
  rys_ = ar.alloc<double>(tab.size());
  dev_.upload(rys_, tab.data(), tab.size() * sizeof(double));
  std::vector<float> tabf(tab.size());
  for (std::size_t i = 0; i < tab.size(); ++i) tabf[i] = static_cast<float>(tab[i]);
  rys_f32_ = ar.alloc<float>(tabf.size());
  dev_.upload(rys_f32_, tabf.data(), tabf.size() * sizeof(float));

  // Incremental J state.
  const i64 nn = static_cast<i64>(orb_.nsph) * orb_.nsph;
  d_last_ = ar.alloc<double>(nn);
  j_last_ = ar.alloc<double>(nn);
}

GtoLdf::~GtoLdf() {
  if (c_data_) (void)gpuFree(c_data_);
  if (c_f32_) (void)gpuFree(c_f32_);
  if (d_ao_a_) (void)gpuFree(d_ao_a_);
  if (d_ao_b_) (void)gpuFree(d_ao_b_);
  if (d_p_idx_) (void)gpuFree(d_p_idx_);
  if (hy_host_ && hy_) gpuFreeHost(hy_);
  else if (!hy_host_ && hy_) (void)gpuFree(hy_);
}

std::vector<double> GtoLdf::metric() {
  ArenaScope sc(dev_.arena());
  const int nc = aux_.ncart, ns = aux_.nsph, na = aux_.nshell, iu = orb_.nshell + na;
  std::vector<Triple> tr;
  tr.reserve(static_cast<std::size_t>(na) * na);
  for (int p = 0; p < na; ++p)
    for (int q = 0; q < na; ++q) tr.push_back({orb_.nshell + p, iu, orb_.nshell + q});
  Triple* d_tr = dev_.arena().alloc<Triple>(tr.size());
  dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
  double* m = dev_.arena().alloc<double>(static_cast<i64>(nc) * nc);
  coulomb_3c(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), m, nc, 0, 1);

  // Extract diagonal of Cartesian metric for auxiliary shell Schwarz bounds q_aux_.
  double* d_diag = dev_.arena().alloc<double>(nc);
  const double* mp = m;
  parallel_for(dev_, nc, [=] __device__(i64 i) { d_diag[i] = mp[i + i * nc]; });
  std::vector<double> h_diag(nc);
  dev_.download(h_diag.data(), d_diag, nc * sizeof(double));
  q_aux_.assign(na, 0.0);
  q_aux_max_ = 0.0;
  for (int s = 0; s < na; ++s) {
    const int c0 = aux_h_.shells[s].cart, ncs = ncart(aux_h_.shells[s].l);
    double mx = 0.0;
    for (int i = 0; i < ncs; ++i) mx = std::max(mx, h_diag[c0 + i]);
    q_aux_[s] = std::sqrt(std::max(0.0, mx));
    q_aux_max_ = std::max(q_aux_max_, q_aux_[s]);
  }
  if (na > 0) dev_.upload(d_q_aux_, q_aux_.data(), na * sizeof(double));

  double* y = dev_.arena().alloc<double>(static_cast<i64>(nc) * ns);
  double* z = dev_.arena().alloc<double>(static_cast<i64>(ns) * ns);
  gemm(dev_, 'N', 'N', nc, ns, nc, 1.0, m, nc, aux_.c2s, nc, 0.0, y, nc);
  gemm(dev_, 'T', 'N', ns, ns, nc, 1.0, aux_.c2s, nc, y, nc, 0.0, z, ns);
  std::vector<double> out(static_cast<std::size_t>(ns) * ns);
  dev_.download(out.data(), z, out.size() * sizeof(double));
  return out;
}

void GtoLdf::build(const std::vector<double>& w, const std::vector<double>& m) {
  PhaseTimer pt(dev_, "ldf_build");
  const int nau = aux_.nsph;
  LDFT_REQUIRE(static_cast<i64>(w.size()) == static_cast<i64>(nau) * nau, "gto_ldf: W size mismatch");
  LDFT_REQUIRE(static_cast<i64>(m.size()) == static_cast<i64>(nau) * nau, "gto_ldf: M size mismatch");
  if (q_aux_.empty()) (void)metric();

  // Upload global M, M_f32, W (col-major W^T).
  auto& ar = dev_.arena();
  const i64 nn_aux = static_cast<i64>(nau) * nau;
  if (!m_dev_) m_dev_ = ar.alloc<double>(nn_aux);
  if (!m_f32_) m_f32_ = ar.alloc<float>(nn_aux);
  if (!w_dev_) w_dev_ = ar.alloc<double>(nn_aux);
  dev_.upload(m_dev_, m.data(), nn_aux * sizeof(double));
  dev_.upload(w_dev_, w.data(), nn_aux * sizeof(double));
  cast_f64_to_f32_k<<<grid_for(nn_aux), 256, 0, dev_.stream()>>>(m_dev_, nn_aux, m_f32_);
  LDFT_CUDA(gpuGetLastError());

  // 1. Group shells into atoms by unique center (within 1e-6 Bohr).
  struct Atom {
    double xyz[3];
    std::vector<int> orb_sh, aux_sh;
  };
  std::vector<Atom> atoms;
  auto find_or_add = [&](const double c[3]) -> int {
    for (int i = 0; i < static_cast<int>(atoms.size()); ++i) {
      const double dx = atoms[i].xyz[0] - c[0], dy = atoms[i].xyz[1] - c[1], dz = atoms[i].xyz[2] - c[2];
      if (dx * dx + dy * dy + dz * dz < 1e-12) return i;
    }
    Atom a{};
    a.xyz[0] = c[0];
    a.xyz[1] = c[1];
    a.xyz[2] = c[2];
    atoms.push_back(std::move(a));
    return static_cast<int>(atoms.size()) - 1;
  };

  const bool orb_cart = orb_.nsph == orb_.ncart;
  const bool aux_cart = aux_.nsph == aux_.ncart;
  std::vector<int> orb_sph0(orb_.nshell, 0), aux_sph0(aux_.nshell, 0);
  for (int s = 0, acc = 0; s < orb_.nshell; ++s) {
    orb_sph0[s] = acc;
    acc += orb_cart ? ncart(orb_h_.shells[s].l) : 2 * orb_h_.shells[s].l + 1;
    atoms[find_or_add(orb_h_.shells[s].center)].orb_sh.push_back(s);
  }
  for (int s = 0, acc = 0; s < aux_.nshell; ++s) {
    aux_sph0[s] = acc;
    acc += aux_cart ? ncart(aux_h_.shells[s].l) : 2 * aux_h_.shells[s].l + 1;
    atoms[find_or_add(aux_h_.shells[s].center)].aux_sh.push_back(s);
  }
  const int natm = static_cast<int>(atoms.size());

  // Pairwise interatomic distances (Bohr).
  std::vector<double> dist(static_cast<std::size_t>(natm) * natm, 0.0);
  for (int a = 0; a < natm; ++a)
    for (int b = 0; b < natm; ++b) {
      double d2 = 0.0;
      for (int x = 0; x < 3; ++x) {
        const double d = atoms[a].xyz[x] - atoms[b].xyz[x];
        d2 += d * d;
      }
      dist[static_cast<std::size_t>(a) * natm + b] = std::sqrt(d2);
    }

  // Max aux fac for shell-pair screening.
  double cfac = 0.0;
  for (const Shell& s : aux_h_.shells) cfac = std::max(cfac, std::fabs(s.fac));

  auto shell_pair_mx = [&](int sa, int sb) {
    const Shell &A = orb_h_.shells[sa], &B = orb_h_.shells[sb];
    double ab2 = 0.0;
    for (int x = 0; x < 3; ++x) ab2 += (A.center[x] - B.center[x]) * (A.center[x] - B.center[x]);
    double mx = 0.0;
    for (int i = 0; i < A.nprim; ++i)
      for (int j = 0; j < B.nprim; ++j) {
        const double al = orb_h_.exps[A.prim + i], be = orb_h_.exps[B.prim + j];
        mx = std::max(mx, std::fabs(std::exp(-al * be / (al + be) * ab2) * orb_h_.coefs[A.prim + i] *
                                    orb_h_.coefs[B.prim + j] * A.fac * B.fac));
      }
    return mx;
  };

  // 2. Build active PairBlocks and deduplicate auxiliary domains.
  pblocks_.clear();
  std::vector<int> h_ao_a, h_ao_b, h_p_idx;
  std::map<std::vector<int>, int> dom_map;
  struct UniqueDom {
    std::vector<int> atoms;
    std::vector<int> aux_sh;
    std::vector<int> p_idx;
    int nc_dom = 0;
  };
  std::vector<UniqueDom> udoms;
  c_elems_ = 0;
  max_na_ = max_nb_ = max_ndom_ = 0;

  for (int A = 0; A < natm; ++A) {
    if (atoms[A].orb_sh.empty()) continue;
    for (int B = 0; B <= A; ++B) {
      if (atoms[B].orb_sh.empty()) continue;
      std::vector<std::pair<int, int>> raw_sp;
      std::vector<int> actA, actB;
      for (int sa : atoms[A].orb_sh)
        for (int sb : atoms[B].orb_sh) {
          if (A == B && sb > sa) continue;
          if (shell_pair_mx(sa, sb) * cfac >= pair_cut_) {
            raw_sp.push_back({sa, sb});
            actA.push_back(sa);
            actB.push_back(sb);
          }
        }
      if (raw_sp.empty()) continue;
      if (A == B) {
        actA = atoms[A].orb_sh;
        actB = atoms[A].orb_sh;
      } else {
        std::sort(actA.begin(), actA.end());
        actA.erase(std::unique(actA.begin(), actA.end()), actA.end());
        std::sort(actB.begin(), actB.end());
        actB.erase(std::unique(actB.begin(), actB.end()), actB.end());
      }

      // Domain atoms: A, B, and any atom within rdom_bohr_ of A or B.
      std::vector<int> dom_atoms;
      for (int C = 0; C < natm; ++C) {
        if (atoms[C].aux_sh.empty()) continue;
        if (C == A || C == B || dist[static_cast<std::size_t>(A) * natm + C] <= rdom_bohr_ ||
            dist[static_cast<std::size_t>(B) * natm + C] <= rdom_bohr_)
          dom_atoms.push_back(C);
      }
      LDFT_REQUIRE(!dom_atoms.empty(), "gto_ldf: empty local auxiliary domain");
      int dom_id = -1;
      auto it = dom_map.find(dom_atoms);
      if (it == dom_map.end()) {
        dom_id = static_cast<int>(udoms.size());
        dom_map.emplace(dom_atoms, dom_id);
        UniqueDom ud;
        ud.atoms = dom_atoms;
        for (int C : dom_atoms)
          for (int cs : atoms[C].aux_sh) {
            ud.aux_sh.push_back(cs);
            ud.nc_dom += ncart(aux_h_.shells[cs].l);
            const int nsp = aux_cart ? ncart(aux_h_.shells[cs].l) : 2 * aux_h_.shells[cs].l + 1;
            for (int k = 0; k < nsp; ++k) ud.p_idx.push_back(aux_sph0[cs] + k);
          }
        udoms.push_back(std::move(ud));
      } else {
        dom_id = it->second;
      }

      PairBlock pb;
      pb.atm_a = A;
      pb.atm_b = B;
      pb.dom_id = dom_id;
      pb.sh_a = std::move(actA);
      pb.sh_b = std::move(actB);
      // Map raw_sp to local indices into sh_a and sh_b.
      for (const auto& sp : raw_sp) {
        const int ia = static_cast<int>(std::lower_bound(pb.sh_a.begin(), pb.sh_a.end(), sp.first) - pb.sh_a.begin());
        const int ib = static_cast<int>(std::lower_bound(pb.sh_b.begin(), pb.sh_b.end(), sp.second) - pb.sh_b.begin());
        pb.sh_pairs.push_back({ia, ib});
      }
      pb.ao_a_off = static_cast<int>(h_ao_a.size());
      for (int s : pb.sh_a) {
        const int nsp = orb_cart ? ncart(orb_h_.shells[s].l) : 2 * orb_h_.shells[s].l + 1;
        for (int k = 0; k < nsp; ++k) h_ao_a.push_back(orb_sph0[s] + k);
      }
      pb.na = static_cast<int>(h_ao_a.size()) - pb.ao_a_off;
      pb.ao_b_off = static_cast<int>(h_ao_b.size());
      for (int s : pb.sh_b) {
        const int nsp = orb_cart ? ncart(orb_h_.shells[s].l) : 2 * orb_h_.shells[s].l + 1;
        for (int k = 0; k < nsp; ++k) h_ao_b.push_back(orb_sph0[s] + k);
      }
      pb.nb = static_cast<int>(h_ao_b.size()) - pb.ao_b_off;
      pb.p_off = static_cast<int>(h_p_idx.size());
      const auto& pvec = udoms[dom_id].p_idx;
      h_p_idx.insert(h_p_idx.end(), pvec.begin(), pvec.end());
      pb.ndom = static_cast<int>(pvec.size());
      pb.c_off = c_elems_;
      c_elems_ += static_cast<i64>(pb.ndom) * pb.na * pb.nb;
      max_na_ = std::max(max_na_, pb.na);
      max_nb_ = std::max(max_nb_, pb.nb);
      max_ndom_ = std::max(max_ndom_, pb.ndom);
      pblocks_.push_back(std::move(pb));
    }
  }

  // Allocate persistent sparse C tensor and index arrays via gpuMalloc.
  if (c_data_) { (void)gpuFree(c_data_); c_data_ = nullptr; }
  if (c_f32_) { (void)gpuFree(c_f32_); c_f32_ = nullptr; c_f32_tried_ = false; }
  if (d_ao_a_) { (void)gpuFree(d_ao_a_); d_ao_a_ = nullptr; }
  if (d_ao_b_) { (void)gpuFree(d_ao_b_); d_ao_b_ = nullptr; }
  if (d_p_idx_) { (void)gpuFree(d_p_idx_); d_p_idx_ = nullptr; }

  const std::size_t c_bytes = static_cast<std::size_t>(std::max<i64>(1, c_elems_)) * sizeof(double);
  LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&c_data_), c_bytes));
  LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&d_ao_a_), std::max<std::size_t>(1, h_ao_a.size()) * sizeof(int)));
  LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&d_ao_b_), std::max<std::size_t>(1, h_ao_b.size()) * sizeof(int)));
  LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&d_p_idx_), std::max<std::size_t>(1, h_p_idx.size()) * sizeof(int)));
  if (!h_ao_a.empty()) dev_.upload(d_ao_a_, h_ao_a.data(), h_ao_a.size() * sizeof(int));
  if (!h_ao_b.empty()) dev_.upload(d_ao_b_, h_ao_b.data(), h_ao_b.size() * sizeof(int));
  if (!h_p_idx.empty()) dev_.upload(d_p_idx_, h_p_idx.data(), h_p_idx.size() * sizeof(int));

  sparse_bytes_ = static_cast<std::size_t>(c_elems_) * sizeof(double) +
                  2 * static_cast<std::size_t>(nn_aux) * sizeof(double) +
                  (h_ao_a.size() + h_ao_b.size() + h_p_idx.size()) * sizeof(int);
  pt.mark("setup");

  // 3. Invert local metric submatrices M_dom in parallel on host.
  const int nud = static_cast<int>(udoms.size());
  std::vector<std::vector<double>> dom_minv(nud);
#pragma omp parallel for schedule(dynamic)
  for (int u = 0; u < nud; ++u) {
    const auto& p_idx = udoms[u].p_idx;
    const int nd = static_cast<int>(p_idx.size());
    std::vector<double> m_sub(static_cast<std::size_t>(nd) * nd);
    for (int j = 0; j < nd; ++j)
      for (int i = 0; i < nd; ++i)
        m_sub[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * nd] =
            m[static_cast<std::size_t>(p_idx[i]) * nau + p_idx[j]];
    invert_local_metric(nd, m_sub, lindep_, dom_minv[u]);
  }
  pt.mark("inv_M");

  // Map (global_shell_a, global_shell_b) -> index in j_pairs_ for updating q_pair_.
  std::map<std::pair<int, int>, int> jp_map;
  for (int k = 0; k < static_cast<int>(j_pairs_.size()); ++k) jp_map.emplace(j_pairs_[k], k);

  // Group PairBlocks by unique domain id so each Minv_dom and c2s_dom is uploaded once.
  std::vector<std::vector<int>> dom_pairs(nud);
  int max_nc_a = 1, max_nc_b = 1, max_nc_dom = 1, max_ntr = 1, max_nsh = 1;
  for (int ip = 0; ip < static_cast<int>(pblocks_.size()); ++ip) {
    const auto& pb = pblocks_[ip];
    dom_pairs[pb.dom_id].push_back(ip);
    int nca = 0, ncb = 0;
    for (int s : pb.sh_a) nca += ncart(orb_h_.shells[s].l);
    for (int s : pb.sh_b) ncb += ncart(orb_h_.shells[s].l);
    max_nc_a = std::max(max_nc_a, nca);
    max_nc_b = std::max(max_nc_b, ncb);
    max_nc_dom = std::max(max_nc_dom, udoms[pb.dom_id].nc_dom);
    const int nsh_tot = static_cast<int>(pb.sh_a.size() + (pb.atm_a == pb.atm_b ? 0 : pb.sh_b.size()) +
                                         udoms[pb.dom_id].aux_sh.size());
    max_nsh = std::max(max_nsh, nsh_tot);
    const int ntr = static_cast<int>(pb.sh_pairs.size() * udoms[pb.dom_id].aux_sh.size());
    max_ntr = std::max(max_ntr, ntr);
  }

  // 4. Compute local 3c integrals I_AB and local fit C_AB = Minv_dom * I_AB on GPU.
  ArenaScope sc(ar);
  double* d_minv = ar.alloc<double>(static_cast<i64>(max_ndom_) * max_ndom_);
  double* d_c2s_dom = ar.alloc<double>(static_cast<i64>(max_nc_dom) * max_ndom_);
  double* d_c2s_a = ar.alloc<double>(static_cast<i64>(max_nc_a) * max_na_);
  double* d_c2s_b = ar.alloc<double>(static_cast<i64>(max_nc_b) * max_nb_);
  double* d_buf_c = ar.alloc<double>(static_cast<i64>(max_nc_a) * max_nc_b * max_nc_dom);
  double* d_t1 = ar.alloc<double>(static_cast<i64>(max_na_) * max_nc_b * max_nc_dom);
  double* d_t2 = ar.alloc<double>(static_cast<i64>(max_na_) * max_nb_ * max_nc_dom);
  double* d_iab = ar.alloc<double>(static_cast<i64>(max_ndom_) * max_na_ * max_nb_);
  double* d_norms = ar.alloc<double>(static_cast<i64>(max_na_) * max_nb_);
  Shell* d_loc_sh = ar.alloc<Shell>(max_nsh);
  Triple* d_loc_tr = ar.alloc<Triple>(max_ntr);

  std::vector<double> c2s_dom, c2s_a, c2s_b, h_norms;
  std::vector<Shell> loc_sh;
  std::vector<Triple> loc_tr;
  const int np_orb = static_cast<int>(orb_h_.exps.size());

  for (int u = 0; u < nud; ++u) {
    if (dom_pairs[u].empty()) continue;
    const auto& ud = udoms[u];
    const int nd = static_cast<int>(ud.p_idx.size());
    int nc_dom = 0, ns_dom = 0;
    extract_sub_c2s(aux_h_, ud.aux_sh, aux_sph0, aux_cart, c2s_dom, nc_dom, ns_dom);
    dev_.upload(d_minv, dom_minv[u].data(), static_cast<std::size_t>(nd) * nd * sizeof(double));
    dev_.upload(d_c2s_dom, c2s_dom.data(), c2s_dom.size() * sizeof(double));

    for (int ip : dom_pairs[u]) {
      const auto& pb = pblocks_[ip];
      const bool diag = pb.atm_a == pb.atm_b;
      int nc_a = 0, ns_a = 0, nc_b = 0, ns_b = 0;
      extract_sub_c2s(orb_h_, pb.sh_a, orb_sph0, orb_cart, c2s_a, nc_a, ns_a);
      dev_.upload(d_c2s_a, c2s_a.data(), c2s_a.size() * sizeof(double));
      const double* c2s_b_ptr = d_c2s_a;
      if (diag) {
        nc_b = nc_a;
        ns_b = ns_a;
      } else {
        extract_sub_c2s(orb_h_, pb.sh_b, orb_sph0, orb_cart, c2s_b, nc_b, ns_b);
        dev_.upload(d_c2s_b, c2s_b.data(), c2s_b.size() * sizeof(double));
        c2s_b_ptr = d_c2s_b;
      }

      // Local Shell list with local cart offsets and global prim offsets.
      loc_sh.clear();
      int off = 0;
      for (int s : pb.sh_a) {
        Shell sh = orb_h_.shells[s];
        sh.cart = off;
        off += ncart(sh.l);
        loc_sh.push_back(sh);
      }
      const int b_sh_base = diag ? 0 : static_cast<int>(pb.sh_a.size());
      if (!diag) {
        off = 0;
        for (int s : pb.sh_b) {
          Shell sh = orb_h_.shells[s];
          sh.cart = off;
          off += ncart(sh.l);
          loc_sh.push_back(sh);
        }
      }
      const int c_sh_base = static_cast<int>(loc_sh.size());
      off = 0;
      for (int s : ud.aux_sh) {
        Shell sh = aux_h_.shells[s];
        sh.prim += np_orb;
        sh.cart = off;
        off += ncart(sh.l);
        loc_sh.push_back(sh);
      }
      dev_.upload(d_loc_sh, loc_sh.data(), loc_sh.size() * sizeof(Shell));

      // Local Triple list.
      loc_tr.clear();
      loc_tr.reserve(pb.sh_pairs.size() * ud.aux_sh.size());
      for (int ic = 0; ic < static_cast<int>(ud.aux_sh.size()); ++ic)
        for (const auto& sp : pb.sh_pairs) loc_tr.push_back({sp.first, b_sh_base + sp.second, c_sh_base + ic});
      const int nsmall = order_small_first(loc_tr, loc_sh, kSmallL);
      dev_.upload(d_loc_tr, loc_tr.data(), loc_tr.size() * sizeof(Triple));

      const i64 n_full_sp = diag ? static_cast<i64>(pb.sh_a.size()) * (pb.sh_a.size() + 1) / 2
                                 : static_cast<i64>(pb.sh_a.size()) * pb.sh_b.size();
      if (static_cast<i64>(pb.sh_pairs.size()) < n_full_sp)
        dev_.zero(d_buf_c, static_cast<std::size_t>(nc_a) * nc_b * nc_dom * sizeof(double));

      coulomb_3c(dev_, d_loc_sh, orb_.exps, orb_.coefs, rys_, d_loc_tr, static_cast<int>(loc_tr.size()), d_buf_c, 1,
                 nc_a, static_cast<i64>(nc_a) * nc_b, diag, nsmall);

      // Spherical transform:
      // 1) T1[a, ib, ic] = c2s_a^T * buf_c
      gemm(dev_, 'T', 'N', pb.na, nc_b * nc_dom, nc_a, 1.0, d_c2s_a, nc_a, d_buf_c, nc_a, 0.0, d_t1, pb.na);
      // 2) T2[a, b, ic] = T1[a, ib, ic] * c2s_b
      gemm_batched(dev_, 'N', 'N', pb.na, pb.nb, nc_b, 1.0, d_t1, pb.na, static_cast<i64>(pb.na) * nc_b, c2s_b_ptr,
                   nc_b, 0, 0.0, d_t2, pb.na, static_cast<i64>(pb.na) * pb.nb, nc_dom);
      // 3) I_AB[p, a, b] = c2s_dom^T * T2^T  (p-fastest: nd x (na * nb))
      gemm(dev_, 'T', 'T', nd, pb.na * pb.nb, nc_dom, 1.0, d_c2s_dom, nc_dom, d_t2, pb.na * pb.nb, 0.0, d_iab, nd);
      // 4) C_AB = Minv_dom * I_AB
      double* c_dst = c_data_ + pb.c_off;
      gemm(dev_, 'N', 'N', nd, pb.na * pb.nb, nd, 1.0, d_minv, nd, d_iab, nd, 0.0, c_dst, nd);
      if (diag) {
        symmetrize_c_diag_k<<<grid_for(static_cast<i64>(nd) * pb.na * pb.na), 256, 0, dev_.stream()>>>(c_dst, nd,
                                                                                                       pb.na);
        LDFT_CUDA(gpuGetLastError());
      }

      // Compute fitted Coulomb pair norms for exact DF-J Schwarz screening.
      const i64 nab = static_cast<i64>(pb.na) * pb.nb;
      pair_norm_k<<<grid_for(nab), 256, 0, dev_.stream()>>>(c_dst, d_iab, nd, pb.na, pb.nb, d_norms);
      LDFT_CUDA(gpuGetLastError());
      h_norms.resize(nab);
      dev_.download(h_norms.data(), d_norms, nab * sizeof(double));
      // Shell local spherical offsets inside pb.
      std::vector<int> a_off(pb.sh_a.size() + 1, 0), b_off(pb.sh_b.size() + 1, 0);
      for (std::size_t i = 0; i < pb.sh_a.size(); ++i)
        a_off[i + 1] = a_off[i] + (orb_cart ? ncart(orb_h_.shells[pb.sh_a[i]].l) : 2 * orb_h_.shells[pb.sh_a[i]].l + 1);
      for (std::size_t i = 0; i < pb.sh_b.size(); ++i)
        b_off[i + 1] = b_off[i] + (orb_cart ? ncart(orb_h_.shells[pb.sh_b[i]].l) : 2 * orb_h_.shells[pb.sh_b[i]].l + 1);
      for (const auto& sp : pb.sh_pairs) {
        const int ga = pb.sh_a[sp.first], gb = pb.sh_b[sp.second];
        const int hi = std::max(ga, gb), lo = std::min(ga, gb);
        auto jt = jp_map.find({hi, lo});
        if (jt == jp_map.end()) continue;
        double mx = 0.0;
        for (int ib = b_off[sp.second]; ib < b_off[sp.second + 1]; ++ib)
          for (int ia = a_off[sp.first]; ia < a_off[sp.first + 1]; ++ia)
            mx = std::max(mx, h_norms[static_cast<std::size_t>(ia) + static_cast<std::size_t>(ib) * pb.na]);
        q_pair_[jt->second] = std::max(1e-12, 8.0 * mx);  // conservative factor for Cartesian bound
      }
    }
  }
  if (!q_pair_.empty()) dev_.upload(d_q_pair_, q_pair_.data(), q_pair_.size() * sizeof(double));
  pt.mark("local_3c_fit");
  have_j_last_ = false;
}

const float* GtoLdf::ensure_c_f32() const {
  if (c_f32_tried_) return c_f32_;
  c_f32_tried_ = true;
  const char* off = std::getenv("LOUPDFT_GTO_B32CACHE");
  std::size_t free_b = 0, total_b = 0;
  const double bytes = static_cast<double>(c_elems_) * sizeof(float);
  if (!(off && std::string(off) == "0") && gpuMemGetInfo(&free_b, &total_b) == gpuSuccess) {
    const double room = static_cast<double>(free_b) - std::max(static_cast<double>(1ULL << 30), 0.1 * total_b);
    if (bytes <= room && gpuMalloc(reinterpret_cast<void**>(&c_f32_), static_cast<std::size_t>(bytes)) == gpuSuccess) {
      cast_f64_to_f32_k<<<grid_for(c_elems_), 256, 0, dev_.stream()>>>(c_data_, c_elems_, c_f32_);
      LDFT_CUDA(gpuGetLastError());
    } else {
      c_f32_ = nullptr;
      (void)gpuGetLastError();
    }
  }
  return c_f32_;
}

// ---- Exact global DF-J via fused screened 3c kernels (zero 3c storage) ----

void GtoLdf::coulomb_fit_vec(const double* d, double* c_fit, bool force_f64, double skip_cut) {
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nco = orb_.ncart, nau = aux_.nsph, nca = aux_.ncart;
  const int njp = static_cast<int>(j_pairs_.size());
  double* d_sym = ar.alloc<double>(static_cast<i64>(ns) * ns);
  double* tmp = ar.alloc<double>(static_cast<i64>(nco) * ns);
  double* d_cart = ar.alloc<double>(static_cast<i64>(nco) * nco);
  symmetrize_avg_k<<<grid_for(static_cast<i64>(ns) * ns), 256, 0, dev_.stream()>>>(d, d_sym, ns);
  LDFT_CUDA(gpuGetLastError());
  gemm(dev_, 'N', 'N', nco, ns, ns, 1.0, orb_.c2s, nco, d_sym, ns, 0.0, tmp, nco);
  gemm(dev_, 'N', 'T', nco, nco, ns, 1.0, tmp, nco, orb_.c2s, nco, 0.0, d_cart, nco);

  // Per-shell-pair max |d_cart|.
  double* d_dmax = ar.alloc<double>(std::max(1, njp));
  if (njp > 0) {
    shell_max_d_k<<<grid_for(njp), 256, 0, dev_.stream()>>>(d_cart, nco, d_jp_a0_, d_jp_na_, d_jp_b0_, d_jp_nb_, njp,
                                                            d_dmax);
    LDFT_CUDA(gpuGetLastError());
  }
  constexpr double kF32Cut = 1e-4;
  constexpr double kInf = 1e300;
  double qp_max = 0.0;
  for (double qv : q_pair_) qp_max = std::max(qp_max, qv);
  const double dmax_max = njp > 0 ? max_abs_dev(dev_, d_dmax, njp) : 0.0;
  const double u_max = 2.0 * qp_max * dmax_max * q_aux_max_;
  double* v_cart = ar.alloc<double>(nca);
  dev_.zero(v_cart, static_cast<std::size_t>(nca) * sizeof(double));
  if (force_f64) {
    if (u_max >= kF32Cut) {
      coulomb_3c_j_fit_pairs(dev_, orb_.shells, orb_.nshell, aux_.nshell, orb_.exps, orb_.coefs, rys_, rys_f32_,
                             d_jp_a_, d_jp_b_, d_q_pair_, d_dmax, njp, d_q_aux_, d_cart, nco, v_cart, kF32Cut, kInf,
                             false);
    }
    if (u_max >= skip_cut) {
      coulomb_3c_j_fit_pairs(dev_, orb_.shells, orb_.nshell, aux_.nshell, orb_.exps, orb_.coefs, rys_, rys_f32_,
                             d_jp_a_, d_jp_b_, d_q_pair_, d_dmax, njp, d_q_aux_, d_cart, nco, v_cart, skip_cut, kF32Cut,
                             true);
    }
  } else if (u_max >= skip_cut) {
    coulomb_3c_j_fit_pairs(dev_, orb_.shells, orb_.nshell, aux_.nshell, orb_.exps, orb_.coefs, rys_, rys_f32_,
                           d_jp_a_, d_jp_b_, d_q_pair_, d_dmax, njp, d_q_aux_, d_cart, nco, v_cart, skip_cut, kInf,
                           true);
  }
  double* v_sph = ar.alloc<double>(nau);
  double* v1 = ar.alloc<double>(nau);
  gemm(dev_, 'T', 'N', nau, 1, nca, 1.0, aux_.c2s, nca, v_cart, nca, 0.0, v_sph, nau);
  // c_fit = M^-1 v_sph = W^T (W v_sph), where w_dev_ stores W^T column-major.
  gemm(dev_, 'T', 'N', nau, 1, nau, 1.0, w_dev_, nau, v_sph, nau, 0.0, v1, nau);
  gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, w_dev_, nau, v1, nau, 0.0, c_fit, nau);
}

void GtoLdf::coulomb_build_vec(const double* c_fit, double* j, bool force_f64, double f32_cut, double skip_cut) {
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nco = orb_.ncart, nau = aux_.nsph, nca = aux_.ncart;
  const int njp = static_cast<int>(j_pairs_.size());
  double* c_cart = ar.alloc<double>(nca);
  gemm(dev_, 'N', 'N', nca, 1, nau, 1.0, aux_.c2s, nca, c_fit, nau, 0.0, c_cart, nca);
  std::vector<double> hc(nca);
  dev_.download(hc.data(), c_cart, static_cast<std::size_t>(nca) * sizeof(double));
  std::vector<double> cmax(aux_.nshell, 0.0);
  double cmax_q = 0.0;
  for (int s = 0; s < aux_.nshell; ++s) {
    const int c0 = aux_h_.shells[s].cart, ncs = ncart(aux_h_.shells[s].l);
    double mx = 0.0;
    for (int i = 0; i < ncs; ++i) mx = std::max(mx, std::fabs(hc[c0 + i]));
    cmax[s] = mx * q_aux_[s];
    cmax_q = std::max(cmax_q, cmax[s]);
  }

  constexpr double kInf = 1e300;
  double qp_max = 0.0;
  for (double qv : q_pair_) qp_max = std::max(qp_max, qv);
  const double u_max = qp_max * cmax_q;
  double* d_cmax = ar.alloc<double>(std::max(1, aux_.nshell));
  if (aux_.nshell > 0) dev_.upload(d_cmax, cmax.data(), aux_.nshell * sizeof(double));
  double* j_cart = ar.alloc<double>(static_cast<i64>(nco) * nco);
  dev_.zero(j_cart, static_cast<std::size_t>(nco) * nco * sizeof(double));
  if (force_f64) {
    if (u_max >= f32_cut) {
      coulomb_3c_j_build_pairs(dev_, orb_.shells, orb_.nshell, aux_.nshell, orb_.exps, orb_.coefs, rys_, rys_f32_,
                               d_jp_a_, d_jp_b_, d_q_pair_, njp, d_cmax, cmax_q, c_cart, nco, j_cart, f32_cut, kInf,
                               false);
    }
    if (u_max >= skip_cut) {
      coulomb_3c_j_build_pairs(dev_, orb_.shells, orb_.nshell, aux_.nshell, orb_.exps, orb_.coefs, rys_, rys_f32_,
                               d_jp_a_, d_jp_b_, d_q_pair_, njp, d_cmax, cmax_q, c_cart, nco, j_cart, skip_cut, f32_cut,
                               true);
    }
  } else if (u_max >= skip_cut) {
    coulomb_3c_j_build_pairs(dev_, orb_.shells, orb_.nshell, aux_.nshell, orb_.exps, orb_.coefs, rys_, rys_f32_,
                             d_jp_a_, d_jp_b_, d_q_pair_, njp, d_cmax, cmax_q, c_cart, nco, j_cart, skip_cut, kInf,
                             true);
  }
  symmetrize_lower_k<<<grid_for(static_cast<i64>(nco) * nco), 256, 0, dev_.stream()>>>(j_cart, nco);
  LDFT_CUDA(gpuGetLastError());

  double* tmp = ar.alloc<double>(static_cast<i64>(nco) * ns);
  gemm(dev_, 'N', 'N', nco, ns, nco, 1.0, j_cart, nco, orb_.c2s, nco, 0.0, tmp, nco);
  gemm(dev_, 'T', 'N', ns, ns, nco, 1.0, orb_.c2s, nco, tmp, nco, 0.0, j, ns);
}

void GtoLdf::coulomb_direct(const double* d, double* j, bool force_f64, bool inc_f32) {
  ArenaScope sc(dev_.arena());
  double* c_fit = dev_.arena().alloc<double>(aux_.nsph);
  if (force_f64) {
    coulomb_fit_vec(d, c_fit, true, 1e-13);
    coulomb_build_vec(c_fit, j, true, 1e-4, 1e-13);
  } else if (inc_f32) {
    // Incremental J(D) = J_last + dJ(D - D_last): strong triples (>= 1e-4) stay FP64 to protect M^-1
    // and guarantee < 1e-8 Eh parity, while weak triples of small dD run in FP32.
    coulomb_fit_vec(d, c_fit, true, 1e-13);
    coulomb_build_vec(c_fit, j, true, 1e-4, 1e-13);
  } else {
    // Early FP32 SCF: pure FP32 direct J with looser 1e-9 screening.
    coulomb_fit_vec(d, c_fit, false, 1e-9);
    coulomb_build_vec(c_fit, j, false, 1e-4, 1e-9);
  }
}

void GtoLdf::coulomb(const double* d, double* j) {
  PhaseTimer pt(dev_, k_single_ ? "ldf_j32" : "ldf_j");
  const i64 nn = static_cast<i64>(orb_.nsph) * orb_.nsph;
  if (k_single_) {
    if (have_j_last_ && j_inc_count_ < 20) {
      ArenaScope sc(dev_.arena());
      double* dd = dev_.arena().alloc<double>(nn);
      diff_k<<<grid_for(nn), 256, 0, dev_.stream()>>>(d, d_last_, nn, dd);
      LDFT_CUDA(gpuGetLastError());
      const double max_dd = max_abs_dev(dev_, dd, nn);
      const double max_d = max_abs_dev(dev_, d, nn);
      if (max_dd == 0.0) {
        dev_.copy(j, j_last_, nn * sizeof(double));
        return;
      }
      if (max_dd < 0.25 * max_d) {
        double* dj = dev_.arena().alloc<double>(nn);
        coulomb_direct(dd, dj, false);
        add_k<<<grid_for(nn), 256, 0, dev_.stream()>>>(j_last_, dj, nn, j);
        LDFT_CUDA(gpuGetLastError());
        dev_.copy(d_last_, d, nn * sizeof(double));
        dev_.copy(j_last_, j, nn * sizeof(double));
        j_last_f64_ = false;
        ++j_inc_count_;
        return;
      }
    }
    coulomb_direct(d, j, false);
    dev_.copy(d_last_, d, nn * sizeof(double));
    dev_.copy(j_last_, j, nn * sizeof(double));
    have_j_last_ = true;
    j_last_f64_ = false;
    j_inc_count_ = 0;
    return;
  }
  const bool inc_f32 = (j_mode_ == 2);
  const bool force_ref = (j_mode_ == 1) || !j_last_f64_;
  if (!force_ref && have_j_last_ && j_inc_count_ < 20) {
    ArenaScope sc(dev_.arena());
    double* dd = dev_.arena().alloc<double>(nn);
    diff_k<<<grid_for(nn), 256, 0, dev_.stream()>>>(d, d_last_, nn, dd);
    LDFT_CUDA(gpuGetLastError());
    const double max_dd = max_abs_dev(dev_, dd, nn);
    const double max_d = max_abs_dev(dev_, d, nn);
    if (max_dd == 0.0) {
      dev_.copy(j, j_last_, nn * sizeof(double));
      return;
    }
    if (max_dd < 0.25 * max_d) {
      double* dj = dev_.arena().alloc<double>(nn);
      coulomb_direct(dd, dj, !inc_f32, inc_f32);
      add_k<<<grid_for(nn), 256, 0, dev_.stream()>>>(j_last_, dj, nn, j);
      LDFT_CUDA(gpuGetLastError());
      dev_.copy(d_last_, d, nn * sizeof(double));
      dev_.copy(j_last_, j, nn * sizeof(double));
      ++j_inc_count_;
      return;
    }
  }
  coulomb_direct(d, j, true);
  dev_.copy(d_last_, d, nn * sizeof(double));
  dev_.copy(j_last_, j, nn * sizeof(double));
  have_j_last_ = true;
  j_last_f64_ = true;
  j_inc_count_ = 0;
}

// ---- Sparse local DF-K contractions: G[P + naux * (i + nc * m)] = sum_l C[P, m, l] X[l, i] ----

void GtoLdf::contract_c_x_f64(const double* x, int nc, double* g) const {
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = aux_.nsph;
  dev_.zero(g, static_cast<std::size_t>(nau) * nc * ns * sizeof(double));
  double* xb = ar.alloc<double>(static_cast<i64>(std::max(max_na_, max_nb_)) * nc);
  double* tbuf = ar.alloc<double>(static_cast<i64>(max_ndom_) * std::max(max_na_, max_nb_) * nc);

  for (const auto& pb : pblocks_) {
    const double* c_ab = c_data_ + pb.c_off;
    const int nd = pb.ndom, na = pb.na, nb = pb.nb;
    // Direction 1 (A <- B): T1[(p, a), i] = C_AB[(p, a), b] * X_B[b, i]
    gather_rows_k<double><<<grid_for(static_cast<i64>(nb) * nc), 256, 0, dev_.stream()>>>(
        x, ns, d_ao_b_ + pb.ao_b_off, nb, nc, xb);
    LDFT_CUDA(gpuGetLastError());
    gemm(dev_, 'N', 'N', nd * na, nc, nb, 1.0, c_ab, nd * na, xb, nb, 0.0, tbuf, nd * na);
    scatter_add_dir1_k<double><<<grid_for(static_cast<i64>(nd) * na * nc), 256, 0, dev_.stream()>>>(
        tbuf, nd, na, nc, d_p_idx_ + pb.p_off, d_ao_a_ + pb.ao_a_off, nau, g);
    LDFT_CUDA(gpuGetLastError());
    if (pb.atm_a != pb.atm_b) {
      // Direction 2 (B <- A): T2[p, i, b] = sum_a C_AB[p, a, b] * X_A[a, i]
      gather_rows_k<double><<<grid_for(static_cast<i64>(na) * nc), 256, 0, dev_.stream()>>>(
          x, ns, d_ao_a_ + pb.ao_a_off, na, nc, xb);
      LDFT_CUDA(gpuGetLastError());
      gemm_batched(dev_, 'N', 'N', nd, nc, na, 1.0, c_ab, nd, static_cast<i64>(nd) * na, xb, na, 0, 0.0, tbuf, nd,
                   static_cast<i64>(nd) * nc, nb);
      scatter_add_dir2_k<double><<<grid_for(static_cast<i64>(nd) * nc * nb), 256, 0, dev_.stream()>>>(
          tbuf, nd, nc, nb, d_p_idx_ + pb.p_off, d_ao_b_ + pb.ao_b_off, nau, g);
      LDFT_CUDA(gpuGetLastError());
    }
  }
}

void GtoLdf::contract_c_x_f32(const float* xf, int nc, float* gf) const {
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = aux_.nsph;
  dev_.zero(gf, static_cast<std::size_t>(nau) * nc * ns * sizeof(float));
  const float* cf_all = ensure_c_f32();
  float* cf_scr = cf_all ? nullptr : ar.alloc<float>(static_cast<i64>(max_ndom_) * max_na_ * max_nb_);
  float* xb = ar.alloc<float>(static_cast<i64>(std::max(max_na_, max_nb_)) * nc);
  float* tbuf = ar.alloc<float>(static_cast<i64>(max_ndom_) * std::max(max_na_, max_nb_) * nc);

  for (const auto& pb : pblocks_) {
    const int nd = pb.ndom, na = pb.na, nb = pb.nb;
    const float* c_ab = nullptr;
    if (cf_all) {
      c_ab = cf_all + pb.c_off;
    } else {
      const i64 n_el = static_cast<i64>(nd) * na * nb;
      cast_f64_to_f32_k<<<grid_for(n_el), 256, 0, dev_.stream()>>>(c_data_ + pb.c_off, n_el, cf_scr);
      LDFT_CUDA(gpuGetLastError());
      c_ab = cf_scr;
    }
    gather_rows_k<float><<<grid_for(static_cast<i64>(nb) * nc), 256, 0, dev_.stream()>>>(
        xf, ns, d_ao_b_ + pb.ao_b_off, nb, nc, xb);
    LDFT_CUDA(gpuGetLastError());
    gemm_batched(dev_, 'N', 'N', nd * na, nc, nb, 1.0f, c_ab, nd * na, 0, xb, nb, 0, 0.0f, tbuf, nd * na, 0, 1);
    scatter_add_dir1_k<float><<<grid_for(static_cast<i64>(nd) * na * nc), 256, 0, dev_.stream()>>>(
        tbuf, nd, na, nc, d_p_idx_ + pb.p_off, d_ao_a_ + pb.ao_a_off, nau, gf);
    LDFT_CUDA(gpuGetLastError());
    if (pb.atm_a != pb.atm_b) {
      gather_rows_k<float><<<grid_for(static_cast<i64>(na) * nc), 256, 0, dev_.stream()>>>(
          xf, ns, d_ao_a_ + pb.ao_a_off, na, nc, xb);
      LDFT_CUDA(gpuGetLastError());
      gemm_batched(dev_, 'N', 'N', nd, nc, na, 1.0f, c_ab, nd, static_cast<i64>(nd) * na, xb, na, 0, 0.0f, tbuf, nd,
                   static_cast<i64>(nd) * nc, nb);
      scatter_add_dir2_k<float><<<grid_for(static_cast<i64>(nd) * nc * nb), 256, 0, dev_.stream()>>>(
          tbuf, nd, nc, nb, d_p_idx_ + pb.p_off, d_ao_b_ + pb.ao_b_off, nau, gf);
      LDFT_CUDA(gpuGetLastError());
    }
  }
}

void GtoLdf::exchange(const double* x, const double* y, int ncol, double* k) {
  PhaseTimer pt(dev_, k_single_ ? "ldf_k32" : "ldf_k64");
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = aux_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  const i64 per_col = static_cast<i64>(nau) * ns;

  if (k_single_) {
    float* kf = ar.alloc<float>(nn);
    const i64 room = static_cast<i64>(ar.capacity() - ar.used());
    // Reserve room for contract_c_x_f32 scratch + two buffers (buf0, buf1) + xf/yf.
    const i64 scr_need = static_cast<i64>(sizeof(float)) *
                         (static_cast<i64>(max_ndom_) * std::max(max_na_, max_nb_) * ncol +
                          static_cast<i64>(max_ndom_) * max_na_ * max_nb_ + 3LL * ns * ncol);
    const i64 avail = std::max<i64>(2 * per_col * sizeof(float), room - scr_need);
    const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, (avail * 4 / 5) / (2 * per_col * 4))));
    float* xf = ar.alloc<float>(static_cast<i64>(ns) * cc);
    float* yf = (x == y) ? xf : ar.alloc<float>(static_cast<i64>(ns) * cc);
    float* buf0 = ar.alloc<float>(per_col * cc);
    float* buf1 = ar.alloc<float>(per_col * cc);
    for (int i0 = 0; i0 < ncol; i0 += cc) {
      const int nc = std::min(cc, ncol - i0);
      cast_f64_to_f32_k<<<grid_for(static_cast<i64>(ns) * nc), 256, 0, dev_.stream()>>>(
          y + static_cast<i64>(i0) * ns, static_cast<i64>(ns) * nc, yf);
      if (x != y)
        cast_f64_to_f32_k<<<grid_for(static_cast<i64>(ns) * nc), 256, 0, dev_.stream()>>>(
            x + static_cast<i64>(i0) * ns, static_cast<i64>(ns) * nc, xf);
      LDFT_CUDA(gpuGetLastError());
      contract_c_x_f32(yf, nc, buf0);  // H(Y)
      pt.mark("cx");
      gemm_batched(dev_, 'N', 'N', nau, nc * ns, nau, 1.0f, m_f32_, nau, 0, buf0, nau, 0, 0.0f, buf1, nau, 0, 1);
      pt.mark("mh");
      if (x != y) {
        contract_c_x_f32(xf, nc, buf0);  // G(X) reuses buf0
        pt.mark("cx");
      }
      gemm_batched(dev_, 'T', 'N', ns, ns, nau * nc, 1.0f, buf0, nau * nc, 0, buf1, nau * nc, 0, 0.0f, kf, ns, 0, 1);
      add_f32_to_f64_k<<<grid_for(nn), 256, 0, dev_.stream()>>>(kf, nn, k);
      LDFT_CUDA(gpuGetLastError());
      pt.mark("gt_mh");
    }
    return;
  }

  const i64 room = static_cast<i64>(ar.capacity() - ar.used());
  const i64 scr_need = static_cast<i64>(sizeof(double)) *
                       (static_cast<i64>(max_ndom_) * std::max(max_na_, max_nb_) * 64 + 4096);
  const i64 avail = std::max<i64>(2 * per_col * sizeof(double), room - scr_need);
  // Leave half of remaining arena for gemm_f64 Ozaki scratch.
  const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, (avail / 2) / (2 * per_col * 8))));
  double* buf0 = ar.alloc<double>(per_col * cc);
  double* buf1 = ar.alloc<double>(per_col * cc);
  for (int i0 = 0; i0 < ncol; i0 += cc) {
    const int nc = std::min(cc, ncol - i0);
    contract_c_x_f64(y + static_cast<i64>(i0) * ns, nc, buf0);  // H(Y)
    pt.mark("cx");
    gemm(dev_, 'N', 'N', nau, nc * ns, nau, 1.0, m_dev_, nau, buf0, nau, 0.0, buf1, nau);  // tilde_H = M H(Y)
    pt.mark("mh");
    if (x != y) {
      contract_c_x_f64(x + static_cast<i64>(i0) * ns, nc, buf0);  // G(X) reuses buf0
      pt.mark("cx");
    }
    gemm(dev_, 'T', 'N', ns, ns, nau * nc, 1.0, buf0, nau * nc, buf1, nau * nc, 1.0, k, ns);
    pt.mark("gt_mh");
  }
}

void GtoLdf::reserve_exchange_right(int ncol) {
  if (hy_ && ncol <= hy_cap_) return;
  if (hy_) {
    if (hy_host_) gpuFreeHost(hy_);
    else (void)gpuFree(hy_);
    hy_ = nullptr;
  }
  const std::size_t bytes = static_cast<std::size_t>(aux_.nsph) * ncol * orb_.nsph * sizeof(double);
  if (work_host_) {
    void* hp = nullptr;
    if (gpuMallocHost(&hp, bytes) != gpuSuccess || !hp)
      throw std::runtime_error("gto_ldf: cannot pin host memory for cached M H(Y)");
    hy_ = static_cast<double*>(hp);
    hy_host_ = true;
  } else {
    if (gpuMalloc(reinterpret_cast<void**>(&hy_), bytes) != gpuSuccess) {
      (void)gpuGetLastError();
      void* hp = nullptr;
      if (gpuMallocHost(&hp, bytes) != gpuSuccess || !hp)
        throw std::runtime_error("gto_ldf: cannot allocate device or host memory for cached M H(Y)");
      hy_ = static_cast<double*>(hp);
      hy_host_ = true;
    } else {
      hy_host_ = false;
    }
  }
  hy_cap_ = ncol;
}

void GtoLdf::set_exchange_right(const double* y, int ncol) {
  reserve_exchange_right(ncol);
  hy_cols_ = ncol;
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = aux_.nsph;
  const i64 per_col = static_cast<i64>(nau) * ns;
  const i64 room = static_cast<i64>(ar.capacity() - ar.used());
  const int nbuf = hy_host_ ? 2 : 1;
  const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, (room / 2) / (nbuf * per_col * 8))));
  double* buf0 = ar.alloc<double>(per_col * cc);
  double* buf1 = hy_host_ ? ar.alloc<double>(per_col * cc) : nullptr;
  if (!hy_host_ && cc == ncol) {
    contract_c_x_f64(y, ncol, buf0);
    gemm(dev_, 'N', 'N', nau, ncol * ns, nau, 1.0, m_dev_, nau, buf0, nau, 0.0, hy_, nau);
    return;
  }
  // Chunked over columns: hy_ layout is [P + nau * (i + ncol * m)], so for each m, columns [i0..i0+nc) are
  // contiguous slice of length nau * nc at stride nau * ncol!
  double* dst_chunk = hy_host_ ? buf1 : ar.alloc<double>(per_col * cc);
  for (int i0 = 0; i0 < ncol; i0 += cc) {
    const int nc = std::min(cc, ncol - i0);
    contract_c_x_f64(y + static_cast<i64>(i0) * ns, nc, buf0);
    gemm(dev_, 'N', 'N', nau, nc * ns, nau, 1.0, m_dev_, nau, buf0, nau, 0.0, dst_chunk, nau);
    const std::size_t width = static_cast<std::size_t>(nau) * nc * sizeof(double);
    const std::size_t dpitch = static_cast<std::size_t>(nau) * ncol * sizeof(double);
    LDFT_CUDA(gpuMemcpy2DAsync(hy_ + static_cast<i64>(i0) * nau, dpitch, dst_chunk, width, width, ns,
                               hy_host_ ? gpuMemcpyDeviceToHost : gpuMemcpyDeviceToDevice, dev_.stream()));
  }
}

void GtoLdf::exchange_right(const double* x, int nset, double* k, bool anti) {
  LDFT_REQUIRE(hy_ && hy_cols_ > 0, "gto_ldf: exchange_right without set_exchange_right");
  PhaseTimer pt(dev_, k_single_ ? "ldf_kr32" : "ldf_kr64");
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = aux_.nsph, ncol = hy_cols_;
  const i64 nn = static_cast<i64>(ns) * ns;
  const i64 per_col = static_cast<i64>(nau) * ns;
  dev_.zero(k, static_cast<std::size_t>(nset) * nn * sizeof(double));

  if (k_single_) {
    float* kf = ar.alloc<float>(nn);
    const i64 room = static_cast<i64>(ar.capacity() - ar.used());
    // Need buf0 (float), hy_f (float), plus hy_d (double) if hy_host_, plus contract_c_x_f32 scratch.
    const i64 bytes_per_col = per_col * (hy_host_ ? 16 : 8);
    const i64 scr_need = static_cast<i64>(sizeof(float)) *
                         (static_cast<i64>(max_ndom_) * std::max(max_na_, max_nb_) * ncol +
                          static_cast<i64>(max_ndom_) * max_na_ * max_nb_ + 2LL * ns * ncol);
    const i64 avail = std::max<i64>(bytes_per_col, room - scr_need);
    const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, (avail * 4 / 5) / bytes_per_col)));
    float* xf = ar.alloc<float>(static_cast<i64>(ns) * cc);
    float* gf = ar.alloc<float>(per_col * cc);
    float* hyf = ar.alloc<float>(per_col * cc);
    double* hyd = hy_host_ ? ar.alloc<double>(per_col * cc) : nullptr;
    for (int i0 = 0; i0 < ncol; i0 += cc) {
      const int nc = std::min(cc, ncol - i0);
      const double* hy_src = nullptr;
      if (hy_host_) {
        const std::size_t width = static_cast<std::size_t>(nau) * nc * sizeof(double);
        const std::size_t spitch = static_cast<std::size_t>(nau) * ncol * sizeof(double);
        LDFT_CUDA(gpuMemcpy2DAsync(hyd, width, hy_ + static_cast<i64>(i0) * nau, spitch, width, ns,
                                   gpuMemcpyHostToDevice, dev_.stream()));
        hy_src = hyd;
      } else if (cc == ncol) {
        hy_src = hy_;
      } else {
        // Slice non-contiguous columns directly into hyf on device.
        const double* hy_base = hy_;
        const i64 tot = per_col * nc;
        parallel_for(dev_, tot, [=] __device__(i64 idx) {
          const i64 p = idx % nau, t = idx / nau, i = t % nc, m = t / nc;
          hyf[idx] = static_cast<float>(hy_base[p + static_cast<i64>(nau) * ((i0 + i) + static_cast<i64>(ncol) * m)]);
        });
      }
      if (hy_src) {
        cast_f64_to_f32_k<<<grid_for(per_col * nc), 256, 0, dev_.stream()>>>(hy_src, per_col * nc, hyf);
        LDFT_CUDA(gpuGetLastError());
      }
      for (int s = 0; s < nset; ++s) {
        cast_f64_to_f32_k<<<grid_for(static_cast<i64>(ns) * nc), 256, 0, dev_.stream()>>>(
            x + (static_cast<i64>(s) * ncol + i0) * ns, static_cast<i64>(ns) * nc, xf);
        LDFT_CUDA(gpuGetLastError());
        contract_c_x_f32(xf, nc, gf);
        gemm_batched(dev_, 'T', 'N', ns, ns, nau * nc, 1.0f, gf, nau * nc, 0, hyf, nau * nc, 0, 0.0f, kf, ns, 0, 1);
        add_f32_to_f64_k<<<grid_for(nn), 256, 0, dev_.stream()>>>(kf, nn, k + s * nn);
        LDFT_CUDA(gpuGetLastError());
      }
    }
  } else {
    const i64 room = static_cast<i64>(ar.capacity() - ar.used());
    const int nbuf = hy_host_ ? 2 : 1;
    const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, (room / 2) / (nbuf * per_col * 8))));
    double* g = ar.alloc<double>(per_col * cc);
    double* hy_blk = (hy_host_ || cc < ncol) ? ar.alloc<double>(per_col * cc) : nullptr;
    for (int i0 = 0; i0 < ncol; i0 += cc) {
      const int nc = std::min(cc, ncol - i0);
      const double* hy_cur = hy_;
      if (hy_host_ || cc < ncol) {
        const std::size_t width = static_cast<std::size_t>(nau) * nc * sizeof(double);
        const std::size_t spitch = static_cast<std::size_t>(nau) * ncol * sizeof(double);
        LDFT_CUDA(gpuMemcpy2DAsync(hy_blk, width, hy_ + static_cast<i64>(i0) * nau, spitch, width, ns,
                                   hy_host_ ? gpuMemcpyHostToDevice : gpuMemcpyDeviceToDevice, dev_.stream()));
        hy_cur = hy_blk;
      }
      for (int s = 0; s < nset; ++s) {
        contract_c_x_f64(x + (static_cast<i64>(s) * ncol + i0) * ns, nc, g);
        gemm(dev_, 'T', 'N', ns, ns, nau * nc, 1.0, g, nau * nc, hy_cur, nau * nc, 1.0, k + s * nn, ns);
      }
    }
  }

  if (!anti) return;
  double* kk = k;
  parallel_for(dev_, static_cast<i64>(nset) * nn, [=] __device__(i64 i) {
    const i64 b = i / nn, j = i % nn, r = j % ns, q = j / ns;
    if (r >= q) return;
    const i64 t = b * nn + q + r * ns;
    const double a = kk[i], c = kk[t];
    kk[i] = a - c;
    kk[t] = c - a;
  });
  parallel_for(dev_, static_cast<i64>(nset) * ns, [=] __device__(i64 i) {
    const i64 b = i / ns, r = i % ns;
    kk[b * nn + r + r * ns] = 0.0;
  });
}

// ---- GIAO J^(1) and K^(1) (exact c_fit, local BC' = H(Co) = C Co) ----

int GtoLdf::max_block_shells(int cmax) const {
  int most = 1;
  for (int a0 = 0; a0 < aux_.nshell;) {
    int a1 = a0, cb = 0;
    while (a1 < aux_.nshell && cb + ncart(aux_h_.shells[a1].l) <= cmax) cb += ncart(aux_h_.shells[a1++].l);
    a1 = std::max(a1, a0 + 1);
    most = std::max(most, a1 - a0);
    a0 = a1;
  }
  return most;
}

int GtoLdf::block_triples(int s0, int s1, std::vector<Triple>& tr, int lmax, bool two_center_only) const {
  const int np = static_cast<int>(j_pairs_.size());
  auto keep = [&](int i) {
    if (!two_center_only) return true;
    const Shell &A = orb_h_.shells[j_pairs_[i].first], &B = orb_h_.shells[j_pairs_[i].second];
    return A.center[0] != B.center[0] || A.center[1] != B.center[1] || A.center[2] != B.center[2];
  };
  auto nsm = [&](int c) {
    const int lc = aux_h_.shells[c].l;
    return lc <= lmax ? pair_upto_[lmax - lc] : 0;
  };
  tr.resize(static_cast<std::size_t>(np) * (s1 - s0));
  std::size_t q = 0;
  for (int c = s0; c < s1; ++c) {
    const int cc = orb_.nshell + c, n = nsm(c);
    for (int i = 0; i < n; ++i)
      if (keep(i)) tr[q++] = {j_pairs_[i].first, j_pairs_[i].second, cc};
  }
  const int nsmall = static_cast<int>(q);
  for (int c = s0; c < s1; ++c) {
    const int cc = orb_.nshell + c;
    for (int i = nsm(c); i < np; ++i)
      if (keep(i)) tr[q++] = {j_pairs_[i].first, j_pairs_[i].second, cc};
  }
  tr.resize(q);
  return nsmall;
}

void GtoLdf::giao_jk(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj,
                     double* vk) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "ldf_giao_jk");
  const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns, sbc = static_cast<i64>(ns) * nocc;

  // Exact global DF fit vector c_fit = M^-1 (P|D) in FP64.
  double* cfit = ar.alloc<double>(nau);
  coulomb_fit_vec(d, cfit, true);

  // Local BC'[m + o ns + P ns nocc] = H(Co)_{P, o, m} = sum_n C^local_{P, mn} Co_{no}.
  struct Pinned {
    Device& dev;
    double* p = nullptr;
    ~Pinned() {
      if (p) {
        gpuStreamSynchronize(dev.stream());
        gpuFreeHost(p);
      }
    }
  } bch{dev_};

  const bool host_bcp = work_host_ || static_cast<double>(sbc) * nau * 8.0 > 0.35 * (ar.capacity() - ar.used());
  double* bcp = host_bcp ? nullptr : ar.alloc<double>(sbc * nau);
  if (host_bcp) {
    void* hp = nullptr;
    const std::size_t hb = static_cast<std::size_t>(sbc) * nau * sizeof(double);
    if (gpuMallocHost(&hp, hb) != gpuSuccess || !hp)
      throw std::runtime_error("gto_ldf: cannot pin host memory for GIAO BC'");
    bch.p = static_cast<double*>(hp);
    const double room = static_cast<double>(ar.capacity() - ar.used());
    const int oc = static_cast<int>(std::min<double>(nocc, std::max(1.0, 0.25 * room / (8.0 * ns * nau))));
    for (int o0 = 0; o0 < nocc; o0 += oc) {
      ArenaScope s2(ar);
      const int oq = std::min(oc, nocc - o0);
      double* h_raw = ar.alloc<double>(static_cast<i64>(nau) * oq * ns);
      double* a = ar.alloc<double>(static_cast<i64>(ns) * oq * nau);
      contract_c_x_f64(co + static_cast<i64>(o0) * ns, oq, h_raw);
      const double* hr = h_raw;
      parallel_for(dev_, static_cast<i64>(ns) * oq * nau, [=] __device__(i64 i) {
        const i64 m = i % ns, o = (i / ns) % oq, p = i / (static_cast<i64>(ns) * oq);
        a[i] = hr[p + static_cast<i64>(nau) * (o + static_cast<i64>(oq) * m)];
      });
      LDFT_CUDA(gpuMemcpy2DAsync(bch.p + static_cast<i64>(o0) * ns, sbc * sizeof(double), a,
                                 static_cast<std::size_t>(ns) * oq * sizeof(double),
                                 static_cast<std::size_t>(ns) * oq * sizeof(double), nau, gpuMemcpyDeviceToHost,
                                 dev_.stream()));
    }
  } else {
    ArenaScope s2(ar);
    double* h_raw = ar.alloc<double>(static_cast<i64>(nau) * nocc * ns);
    contract_c_x_f64(co, nocc, h_raw);
    const double* hr = h_raw;
    double* bp = bcp;
    parallel_for(dev_, sbc * nau, [=] __device__(i64 i) {
      const i64 m = i % ns, o = (i / ns) % nocc, p = i / sbc;
      bp[i] = hr[p + static_cast<i64>(nau) * (o + static_cast<i64>(nocc) * m)];
    });
  }
  pt.mark("bcp");

  double* rn = ar.alloc<double>(3LL * ns);
  dev_.upload(rn, centres.data(), 3LL * ns * sizeof(double));
  dev_.zero(vj, 3 * nn * sizeof(double));
  dev_.zero(vk, 3 * nn * sizeof(double));

  const std::size_t room = ar.capacity() - ar.used();
  const double per_c = 8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 5.0 * nn + 2.5 * sbc +
                              (bch.p ? 1.0 * sbc : 0.0));
  const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * room / per_c)));
  double* bslot = bch.p ? ar.alloc<double>(sbc * cmax) : nullptr;
  double* x = ar.alloc<double>(3LL * nco * nco * cmax);
  double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
  double* r = ar.alloc<double>(3 * nn * cmax);
  double* g = ar.alloc<double>(nn * cmax);
  double* gs = ar.alloc<double>(nn * cmax);
  double* gc = ar.alloc<double>(sbc * cmax);
  double* gt = ar.alloc<double>(sbc * cmax);
  const char* f32e = std::getenv("LOUPDFT_GIAO_F32");
  const bool f32 = f32e ? std::atoi(f32e) != 0 : kGiaoF32Default;
  float* cof = f32 ? ar.alloc<float>(sbc) : nullptr;
  float* bpf = f32 ? ar.alloc<float>(sbc * cmax) : nullptr;
  float* vkf = f32 ? ar.alloc<float>(nn) : nullptr;
  if (f32) {
    cast_f64_to_f32_k<<<grid_for(sbc), 256, 0, dev_.stream()>>>(co, sbc, cof);
    LDFT_CUDA(gpuGetLastError());
  }
  const int nraw = orb_.nshell;
  Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(j_pairs_.size()) * max_block_shells(cmax) + 1);
  std::vector<Triple> tr;
  int s0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0;
    while (s1 < aux_.nshell && cb + ncart(aux_h_.shells[s1].l) <= cmax) cb += ncart(aux_h_.shells[s1++].l);
    LDFT_REQUIRE(s1 > s0, "gto_ldf: arena too small for one auxiliary shell (GIAO)");
    const i64 sxc = static_cast<i64>(nco) * nco;
    const int nsmall = block_triples(s0, s1, tr, kSmallLR, giao_skip);
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    const i64 sblk = sxc * cmax;
    if (giao_skip || j_pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
      for (int o = 0; o < 3; ++o) dev_.zero(x + o * sblk, sxc * cb * sizeof(double));
    double* const outs[4] = {nullptr, x - c0 * sxc, x + sblk - c0 * sxc, x + 2 * sblk - c0 * sxc};
    coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), outs, 1, nco, sxc,
                 true, nsmall);
    for (int dd = 0; dd < 3; ++dd) orb_to_sph(x + dd * sblk, t, r + static_cast<i64>(dd) * nn * cmax, cb);
    int p0 = 0, p1 = 0;
    for (int s = 0; s < s1; ++s) {
      const int np = 2 * aux_h_.shells[s].l + 1;
      if (s < s0) p0 += np;
      p1 += np;
    }
    if (aux_.nsph == aux_.ncart) {
      p0 = c0;
      p1 = c0 + cb;
    }
    const int pb = p1 - p0;
    if (bch.p)
      LDFT_CUDA(gpuMemcpyAsync(bslot, bch.p + static_cast<i64>(p0) * sbc,
                               static_cast<std::size_t>(sbc) * pb * sizeof(double), gpuMemcpyHostToDevice,
                               dev_.stream()));
    const double* bblk = bch.p ? bslot : bcp + static_cast<i64>(p0) * sbc;
    if (f32) {
      cast_f64_to_f32_k<<<grid_for(sbc * pb), 256, 0, dev_.stream()>>>(bblk, sbc * pb, bpf);
      LDFT_CUDA(gpuGetLastError());
    }
    for (int xx = 0; xx < 3; ++xx) {
      const int y = (xx + 1) % 3, zc = (xx + 2) % 3;
      const double* ry = r + static_cast<i64>(y) * nn * cmax;
      const double* rz = r + static_cast<i64>(zc) * nn * cmax;
      const double* R = rn;
      double* gg = g;
      parallel_for(dev_, nn * cb, [=] __device__(i64 i) {
        const i64 j = i % nn, mu = j % ns, nu = j / ns;
        const double dy = R[3 * mu + y] - R[3 * nu + y], dz = R[3 * mu + zc] - R[3 * nu + zc];
        gg[i] = -0.5 * (dy * rz[i] - dz * ry[i]);
      });
      sph_axis(aux_, p0, pb, c0, nn, 1, g, nn, 0, gs, nn, 0);
      gemm(dev_, 'N', 'N', static_cast<int>(nn), 1, pb, 1.0, gs, static_cast<int>(nn), cfit + p0, pb, 1.0,
           vj + static_cast<i64>(xx) * nn, static_cast<int>(nn));
      const i64 rows = static_cast<i64>(ns) * pb;
      if (f32) {
        float* gsf = reinterpret_cast<float*>(g);
        float* gtf = reinterpret_cast<float*>(gt);
        float* gcf = reinterpret_cast<float*>(gc);
        cast_f64_to_f32_k<<<grid_for(nn * pb), 256, 0, dev_.stream()>>>(gs, nn * pb, gsf);
        LDFT_CUDA(gpuGetLastError());
        gemm_batched(dev_, 'T', 'N', static_cast<int>(rows), nocc, ns, 1.0f, gsf, ns, 0, cof, ns, 0, 0.0f, gtf,
                     static_cast<int>(rows), 0, 1);
        parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
          const i64 m = i % ns, o = (i / ns) % nocc, q = i / sbc;
          gcf[i] = -gtf[m + q * ns + o * rows];
        });
        gemm_batched(dev_, 'N', 'T', ns, ns, nocc * pb, 2.0f, gcf, ns, 0, bpf, ns, 0, 0.0f, vkf, ns, 0, 1);
        add_f32_to_f64_k<<<grid_for(nn), 256, 0, dev_.stream()>>>(vkf, nn, vk + static_cast<i64>(xx) * nn);
        LDFT_CUDA(gpuGetLastError());
      } else {
        gemm(dev_, 'T', 'N', static_cast<int>(rows), nocc, ns, 1.0, gs, ns, co, ns, 0.0, gt, static_cast<int>(rows));
        const double* tt = gt;
        double* cc = gc;
        parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
          const i64 m = i % ns, o = (i / ns) % nocc, q = i / sbc;
          cc[i] = -tt[m + q * ns + o * rows];
        });
        gemm(dev_, 'N', 'T', ns, ns, nocc * pb, 2.0, gc, ns, bblk, ns, 1.0, vk + static_cast<i64>(xx) * nn, ns);
      }
    }
    s0 = s1;
  }
  double* tmp = ar.alloc<double>(3 * nn);
  dev_.copy(tmp, vk, 3 * nn * sizeof(double));
  const double* tp = tmp;
  parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
    const i64 k = i / nn, j = i % nn, a = j % ns, b = j / ns;
    vk[i] = tp[i] - tp[k * nn + a * ns + b];
  });
}

}  // namespace ldft::gto
