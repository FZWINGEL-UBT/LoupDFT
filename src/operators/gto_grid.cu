// Layer 3 (operators): XC on a molecular grid over a Gaussian basis (gto_grid.hpp).
#include "operators/gto_grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <numeric>

#include "core/arena.hpp"
#include "core/phase_timer.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/ozaki.hpp"
#include "operators/gto_rpa.hpp"
#include "operators/xc_generated.hpp"
#include "operators/xc_sr.hpp"

namespace ldft::gto {
namespace {

constexpr double kAoCut = 1e-15;  // shell extent: |value| and |gradient| of a Cartesian component below this
constexpr int kDefaultChunk = 4096;

// double-precision products: INT8 Ozaki scheme on cards with a weak FP64 unit (numerics/ozaki.hpp)
void gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
          const double* b, int ldb, double beta, double* c, int ldc) {
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// C = A X for a tall A (rows x na, column-major, lda) and few columns (X: na x ncol, ldx): one thread per row,
// a 4 x 8 register tile per thread, X tiled through shared memory (cuBLAS reaches about 40% of the FP64
// peak on this shape: 4 x 4096 rows, 24 columns).
constexpr int kSkinnyCols = 8, kSkinnyRows = 1, kSkinnyTile = 32, kSkinnyThreads = 128;

// each thread: kSkinnyRows rows (strided by the block's width, for coalescing) x kSkinnyCols columns
__global__ __launch_bounds__(kSkinnyThreads) void skinny_kernel(const double* a, i64 lda, int rows, int na,
                                                                 const double* x, int ldx, int ncol, double* c,
                                                                 i64 ldc) {
  __shared__ double xs[kSkinnyTile][kSkinnyCols];
  const i64 r0 = static_cast<i64>(blockIdx.x) * kSkinnyThreads * kSkinnyRows + threadIdx.x;
  const int c0 = blockIdx.y * kSkinnyCols;
  double acc[kSkinnyRows][kSkinnyCols];
#pragma unroll
  for (int q = 0; q < kSkinnyRows; ++q)
#pragma unroll
    for (int j = 0; j < kSkinnyCols; ++j) acc[q][j] = 0.0;
  for (int m0 = 0; m0 < na; m0 += kSkinnyTile) {
    for (int t = threadIdx.x; t < kSkinnyTile * kSkinnyCols; t += kSkinnyThreads) {
      const int mm = t / kSkinnyCols, cc = t % kSkinnyCols;
      xs[mm][cc] = (m0 + mm < na && c0 + cc < ncol) ? x[(m0 + mm) + static_cast<i64>(ldx) * (c0 + cc)] : 0.0;
    }
    __syncthreads();
    const int me = min(kSkinnyTile, na - m0);
    for (int mm = 0; mm < me; ++mm) {
      const double* col = a + lda * (m0 + mm);
      double v[kSkinnyRows];
#pragma unroll
      for (int q = 0; q < kSkinnyRows; ++q) {
        const i64 r = r0 + q * kSkinnyThreads;
        v[q] = r < rows ? col[r] : 0.0;
      }
#pragma unroll
      for (int j = 0; j < kSkinnyCols; ++j) {
        const double xv = xs[mm][j];
#pragma unroll
        for (int q = 0; q < kSkinnyRows; ++q) acc[q][j] += v[q] * xv;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int q = 0; q < kSkinnyRows; ++q) {
    const i64 r = r0 + q * kSkinnyThreads;
    if (r >= rows) continue;
    for (int j = 0; j < kSkinnyCols && c0 + j < ncol; ++j) c[r + ldc * (c0 + j)] = acc[q][j];
  }
}

void skinny_gemm(const Device& dev, int rows, int na, int ncol, const double* a, i64 lda, const double* x, int ldx,
                 double* c, i64 ldc) {
  if (rows == 0 || ncol == 0) return;
  const int per = kSkinnyThreads * kSkinnyRows;
  const dim3 grid((rows + per - 1) / per, (ncol + kSkinnyCols - 1) / kSkinnyCols);
  skinny_kernel<<<grid, kSkinnyThreads, 0, dev.stream()>>>(a, lda, rows, na, x, ldx, ncol, c, ldc);
  LDFT_CUDA(gpuGetLastError());
}

// The three tau products form one symmetric G^T diag(w,w,w) G with signed w.
// Tile the lower triangle, splitting the long xyz-point dimension for occupancy
// even on small AO blocks. Each partial has a unique writer; reduce in split order.
__global__ __launch_bounds__(128) void tau_product(int n, int na, const double* phi, const double* weight,
                                                   double* partial) {
  const int br = blockIdx.x * 32, bc = blockIdx.y * 32;
  if (br < bc) return;
  const int r = threadIdx.x % 8, c = threadIdx.x / 8;
  const int i = threadIdx.x % 16, j = threadIdx.x / 16;
  __shared__ double a[16][32], b[16][32];
  double acc[4][2] = {};
  for (int off = blockIdx.z * 16; off < 3 * n; off += gridDim.z * 16) {
    const int g = off + i;
    const double w = g < 3 * n ? weight[g % n] : 0.;
    const double* p = phi + n + g;
#pragma unroll
    for (int q = 0; q < 32; q += 8) {
      const int row = br + j + q, col = bc + j + q;
      a[i][j + q] = g < 3 * n && row < na ? p[row * 4LL * n] : 0.;
      b[i][j + q] = g < 3 * n && col < na ? p[col * 4LL * n] * w : 0.;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        acc[u][0] += a[k][r + 8 * u] * b[k][c];
        acc[u][1] += a[k][r + 8 * u] * b[k][c + 16];
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int row = br + r + 8 * u;
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int col = bc + c + 16 * v;
      if (row < na && col <= row) partial[row + static_cast<i64>(na) * (col + na * blockIdx.z)] = acc[u][v];
    }
  }
}

// energy density per volume and its derivatives by rho, sigma = |grad rho|^2, and tau (closed shell)
__device__ inline void xc_eval(GtoXc xc, double rho, double sigma, double tau, double& e, double& vr, double& vs,
                               double& vt) {
  e = vr = vs = vt = 0.0;
  if (rho <= 1e-25) return;
  if (sigma < 0.0) sigma = 0.0;
  double ex = 0.0, dx = 0.0, sx = 0.0, tx = 0.0;
  double ec = 0.0, dc = 0.0, sc = 0.0, tc = 0.0;
  if (xc.kind == kGtoLda) {
    xcg_lda_x(rho, ex, dx);
    xcg_lda_c_pw_u(rho, ec, dc);
  } else if (xc.kind == kGtoPbe) {
    xcg_gga_x_pbe(rho, sigma, ex, dx, sx);
    xcg_gga_c_pbe_u(rho, sigma, ec, dc, sc);
  } else if (xc.kind == kGtoSrPbeDrpa) {
    xcg_sr_pbe_x_chg(rho, sigma, xc.omega, ex, dx, sx);
    xcg_sr_pbe_c(rho, sigma, xc.omega, 1.0, ec, dc, sc);
  } else if (xc.kind == kGtoSrPbe) {
    xcg_sr_pbe_x_chg(rho, sigma, xc.omega, ex, dx, sx);
    xcg_sr_pbe_c(rho, sigma, xc.omega, 0.0, ec, dc, sc);
  } else if (xc.kind == kGtoSrLda) {
    xcg_sr_lda_x(rho, xc.omega, ex, dx);
    xcg_sr_lda_c(rho, xc.omega, 1.0, ec, dc);
  } else if (xc.kind == kGtoSrHjsDrpa) {
    xcg_sr_pbe_x_hjs(rho, sigma, xc.omega, ex, dx, sx);
    xcg_sr_pbe_c(rho, sigma, xc.omega, 1.0, ec, dc, sc);
  } else if (xc.kind == kGtoSrHjs) {
    xcg_sr_pbe_x_hjs(rho, sigma, xc.omega, ex, dx, sx);
    xcg_sr_pbe_c(rho, sigma, xc.omega, 0.0, ec, dc, sc);
  } else if (xc.kind == kGtoR2Scan) {
    xcg_sr_r2scan_x(rho, sigma, tau, 0.0, ex, dx, sx, tx);
    xcg_sr_r2scan_c(rho, sigma, tau, 0.0, 0.0, ec, dc, sc, tc);
  } else if (xc.kind == kGtoSrR2ScanDrpa) {
    xcg_sr_r2scan_x(rho, sigma, tau, xc.omega, ex, dx, sx, tx);
    xcg_sr_r2scan_c(rho, sigma, tau, xc.omega, 1.0, ec, dc, sc, tc);
  } else if (xc.kind == kGtoSrR2Scan) {
    xcg_sr_r2scan_x(rho, sigma, tau, xc.omega, ex, dx, sx, tx);
    xcg_sr_r2scan_c(rho, sigma, tau, xc.omega, 0.0, ec, dc, sc, tc);
  }
  e = xc.x_scale * ex + xc.c_scale * ec;
  vr = xc.x_scale * dx + xc.c_scale * dc;
  vs = xc.x_scale * sx + xc.c_scale * sc;
  vt = xc.x_scale * tx + xc.c_scale * tc;
}

// Spin-polarized LDA / PBE energy density per volume and first derivatives w.r.t.
// (rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb). Exchange uses the exact spin-scaling relation
// e_x(ra, rb, saa, sbb) = 0.5 [e_x(2 ra, 4 saa) + e_x(2 rb, 4 sbb)]; correlation uses xcg_lda_c_pw
// and xcg_gga_c_pbe with |zeta| kept off 1 (as in xc_functional.hpp).
__device__ inline void xc_eval_uks(GtoXc xc, double ra, double rb, double saa, double sab, double sbb, double& e,
                                   double& vra, double& vrb, double& vsaa, double& vsab, double& vsbb) {
  e = vra = vrb = vsaa = vsab = vsbb = 0.0;
  if (ra < 0.0) ra = 0.0;
  if (rb < 0.0) rb = 0.0;
  const double rt = ra + rb;
  if (rt <= 1e-25) return;
  if (saa < 0.0) saa = 0.0;
  if (sbb < 0.0) sbb = 0.0;
  if (xc.x_scale != 0.0) {
    if (ra > 0.5e-25) {
      double ex = 0.0, dx = 0.0, sx = 0.0;
      if (xc.kind == kGtoLda) xcg_lda_x(2.0 * ra, ex, dx);
      else if (xc.kind == kGtoPbe) xcg_gga_x_pbe(2.0 * ra, 4.0 * saa, ex, dx, sx);
      e += xc.x_scale * (0.5 * ex);
      vra += xc.x_scale * dx;
      vsaa += xc.x_scale * (2.0 * sx);
    }
    if (rb > 0.5e-25) {
      double ex = 0.0, dx = 0.0, sx = 0.0;
      if (xc.kind == kGtoLda) xcg_lda_x(2.0 * rb, ex, dx);
      else if (xc.kind == kGtoPbe) xcg_gga_x_pbe(2.0 * rb, 4.0 * sbb, ex, dx, sx);
      e += xc.x_scale * (0.5 * ex);
      vrb += xc.x_scale * dx;
      vsbb += xc.x_scale * (2.0 * sx);
    }
  }
  if (xc.c_scale != 0.0) {
    const double lo = 2.3e-16 * rt;
    const double ca = ra < lo ? lo : ra;
    const double cb = rb < lo ? lo : rb;
    double ec = 0.0, da = 0.0, db = 0.0, ds = 0.0;
    if (xc.kind == kGtoLda) {
      xcg_lda_c_pw(ca, cb, ec, da, db);
    } else if (xc.kind == kGtoPbe) {
      double st = saa + 2.0 * sab + sbb;
      if (st < 0.0) st = 0.0;
      xcg_gga_c_pbe(ca, cb, st, ec, da, db, ds);
    }
    e += xc.c_scale * ec;
    vra += xc.c_scale * da;
    vrb += xc.c_scale * db;
    vsaa += xc.c_scale * ds;
    vsab += xc.c_scale * (2.0 * ds);
    vsbb += xc.c_scale * ds;
  }
}

void density_and_potential_uks(Device& dev, const GtoXc& xc, int n, int na_occ, int nb_occ, const double* pxa,
                               const double* pxb, const double* pts, double* pva, double* pvb, double* ew,
                               double* nwa, double* nwb) {
  const i64 ld = 4LL * n;
  parallel_for(dev, n, [=] __device__(i64 g) {
    double ra = 0.0, gra[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < na_occ; ++k) {
      const double* xk = pxa + k * ld;
      const double x0 = xk[g];
      ra += x0 * x0;
      gra[0] += 2.0 * xk[n + g] * x0;
      gra[1] += 2.0 * xk[2 * n + g] * x0;
      gra[2] += 2.0 * xk[3 * n + g] * x0;
    }
    double rb = 0.0, grb[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < nb_occ; ++k) {
      const double* xk = pxb + k * ld;
      const double x0 = xk[g];
      rb += x0 * x0;
      grb[0] += 2.0 * xk[n + g] * x0;
      grb[1] += 2.0 * xk[2 * n + g] * x0;
      grb[2] += 2.0 * xk[3 * n + g] * x0;
    }
    const double saa = gra[0] * gra[0] + gra[1] * gra[1] + gra[2] * gra[2];
    const double sab = gra[0] * grb[0] + gra[1] * grb[1] + gra[2] * grb[2];
    const double sbb = grb[0] * grb[0] + grb[1] * grb[1] + grb[2] * grb[2];
    double e, vra, vrb, vsaa, vsab, vsbb;
    xc_eval_uks(xc, ra, rb, saa, sab, sbb, e, vra, vrb, vsaa, vsab, vsbb);
    const double w = pts[4 * g + 3];
    pva[g] = w * vra;
    pvb[g] = w * vrb;
    for (int a = 0; a < 3; ++a) {
      pva[(a + 1) * static_cast<i64>(n) + g] = w * (2.0 * vsaa * gra[a] + vsab * grb[a]);
      pvb[(a + 1) * static_cast<i64>(n) + g] = w * (2.0 * vsbb * grb[a] + vsab * gra[a]);
    }
    ew[g] = w * e;
    nwa[g] = w * ra;
    nwb[g] = w * rb;
  });
}

// Per point of a chunk, from PX = Phi X and PY = Phi Y (4 n x ncol each; D = X Y^T symmetric):
// rho = sum_k PX0 PY0, d_a rho = sum_k (PXa PY0 + PX0 PYa), tau = 0.5 sum_k (PXa PYa), and weighted potential factors
// v[0] = w vrho, v[1 + a] = w 2 vsigma d_a rho, v[4] = 0.25 w vtau (mgga; symmetrized acc+acc^T gives 0.5 w vtau).
void density_and_potential(Device& dev, const GtoXc& xc, int n, int ncol, const double* px, const double* py,
                           const double* pts, double* v, double* ew, double* nw, const double* base, double* rg) {
  const i64 ld = 4LL * n;
  const bool mgga = is_gto_mgga(xc.kind);
  parallel_for(dev, n, [=] __device__(i64 g) {
    double r = 0.0, gr[3] = {0.0, 0.0, 0.0}, tau = 0.0;
    if (base) {
      r = base[g];
      for (int a = 0; a < 3; ++a) gr[a] = base[(a + 1) * static_cast<i64>(n) + g];
      if (mgga) tau = base[4LL * n + g];
    }
    for (int k = 0; k < ncol; ++k) {
      const double* xk = px + k * ld;
      const double* yk = py + k * ld;
      const double x0 = xk[g], y0 = yk[g];
      const double x1 = xk[n + g], y1 = yk[n + g];
      const double x2 = xk[2 * n + g], y2 = yk[2 * n + g];
      const double x3 = xk[3 * n + g], y3 = yk[3 * n + g];
      r += x0 * y0;
      gr[0] += x1 * y0 + x0 * y1;
      gr[1] += x2 * y0 + x0 * y2;
      gr[2] += x3 * y0 + x0 * y3;
      if (mgga) tau += 0.5 * (x1 * y1 + x2 * y2 + x3 * y3);
    }
    if (rg) {
      rg[g] = r;
      for (int a = 0; a < 3; ++a) rg[(a + 1) * static_cast<i64>(n) + g] = gr[a];
      if (mgga) rg[4LL * n + g] = tau;
    }
    const double sigma = gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2];
    double e, vr, vs, vt;
    xc_eval(xc, r, sigma, tau, e, vr, vs, vt);
    const double w = pts[4 * g + 3];
    v[g] = w * vr;
    for (int a = 0; a < 3; ++a) v[(a + 1) * static_cast<i64>(n) + g] = 2.0 * w * vs * gr[a];
    if (mgga) v[4LL * n + g] = 0.25 * w * vt;
    ew[g] = w * e;
    nw[g] = w * r;
  });
}

// Largest distance at which a Cartesian component of the shell (value or gradient) can reach kAoCut.
double shell_extent(const Shell& s, const std::vector<double>& exps, const std::vector<double>& coefs) {
  auto bound = [&](double r) {
    double v = 0.0;
    for (int p = 0; p < s.nprim; ++p) {
      const double a = exps[s.prim + p], c = std::fabs(coefs[s.prim + p] * s.fac);
      const double e = std::exp(-a * r * r);
      const double val = c * std::pow(r, s.l) * e;
      const double grd = c * (s.l * std::pow(r, std::max(s.l - 1, 0)) + 2.0 * a * std::pow(r, s.l + 1)) * e;
      v += std::max(val, grd);
    }
    return v;
  };
  for (double r = 60.0; r > 0.0; r -= 0.05)
    if (bound(r) >= kAoCut) return r + 0.05;
  return 0.05;
}

}  // namespace

GtoGrid::GtoGrid(Device& dev, const std::vector<Shell>& shells, const std::vector<double>& exps,
                 const std::vector<double>& coefs, const std::vector<double>& c2s, int nao,
                 const std::vector<double>& centres, const std::vector<double>& points, int block)
    : dev_(dev), nshell_(static_cast<int>(shells.size())), nao_(nao), npoints_(static_cast<int>(points.size() / 4)) {
  for (const Shell& s : shells) {
    LDFT_REQUIRE((s.l + 1) * (s.l + 2) / 2 <= kMaxGridCart, "GtoGrid: orbital l " << s.l << " above 6");
    ncart_ = std::max(ncart_, s.cart + (s.l + 1) * (s.l + 2) / 2);
  }
  LDFT_REQUIRE(static_cast<i64>(c2s.size()) == static_cast<i64>(ncart_) * nao, "GtoGrid: cart2sph size");
  auto& ar = dev_.arena();
  auto send = [&](const std::vector<double>& h) {
    double* p = ar.alloc<double>(std::max<std::size_t>(h.size(), 1));
    dev_.upload(p, h.data(), h.size() * sizeof(double));
    return p;
  };
  auto send_int = [&](const std::vector<int>& h) {
    int* p = ar.alloc<int>(std::max<std::size_t>(h.size(), 1));
    dev_.upload(p, h.data(), h.size() * sizeof(int));
    return p;
  };
  shells_ = ar.alloc<Shell>(nshell_);
  dev_.upload(shells_, shells.data(), nshell_ * sizeof(Shell));
  exps_ = send(exps);
  coefs_ = send(coefs);
  std::vector<double> cm(c2s.size());  // column-major ncart x nao
  for (int i = 0; i < ncart_; ++i)
    for (int j = 0; j < nao; ++j) cm[static_cast<i64>(j) * ncart_ + i] = c2s[static_cast<i64>(i) * nao + j];
  c2s_ = send(cm);
  // shells in AO order: running sums of 2l + 1 (Cartesian bases: of the Cartesian counts)
  cartesian_ = (ncart_ == nao);
  std::vector<int> so(nshell_), nsp(nshell_);
  int off = 0;
  for (int s = 0; s < nshell_; ++s) {
    so[s] = off;
    nsp[s] = cartesian_ ? (shells[s].l + 1) * (shells[s].l + 2) / 2 : 2 * shells[s].l + 1;
    off += nsp[s];
  }
  LDFT_REQUIRE(off == nao, "GtoGrid: " << off << " functions in the shells, " << nao << " in c2s");
  sph_ = send_int(so);
  centres_ = send(centres);

  // chunks: recursive bisection of the points along the longest side of their box
  const int target = block > 0 ? block : kDefaultChunk;
  std::vector<int> idx(npoints_);
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<std::pair<int, int>> ranges;
  std::vector<std::pair<int, int>> stack{{0, npoints_}};
  while (!stack.empty()) {
    auto [b, e] = stack.back();
    stack.pop_back();
    if (e - b <= target) {
      if (e > b) ranges.push_back({b, e});
      continue;
    }
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = b; i < e; ++i)
      for (int x = 0; x < 3; ++x) {
        lo[x] = std::min(lo[x], points[4LL * idx[i] + x]);
        hi[x] = std::max(hi[x], points[4LL * idx[i] + x]);
      }
    int ax = 0;
    for (int x = 1; x < 3; ++x)
      if (hi[x] - lo[x] > hi[ax] - lo[ax]) ax = x;
    const int mid = b + (e - b) / 2;
    std::nth_element(idx.begin() + b, idx.begin() + mid, idx.begin() + e,
                     [&](int i, int j) { return points[4LL * i + ax] < points[4LL * j + ax]; });
    stack.push_back({mid, e});
    stack.push_back({b, mid});
  }
  std::vector<double> sorted(points.size());
  for (int i = 0; i < npoints_; ++i)
    for (int c = 0; c < 4; ++c) sorted[4LL * i + c] = points[4LL * idx[i] + c];
  points_ = send(sorted);
  perm_ = idx;  // sorted position -> the caller's point index (xc_grad)
  pv_ref_ = ar.alloc<double>(5LL * std::max(npoints_, 1));  // incremental XC (modes 2, 3; 5 cols for mgga)
  rg_ref_ = ar.alloc<double>(5LL * std::max(npoints_, 1));

  std::vector<double> ext(nshell_);
  for (int s = 0; s < nshell_; ++s) ext[s] = shell_extent(shells[s], exps, coefs);
  std::vector<int> ash, acol, aao;
  for (auto [b, e] : ranges) {
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = b; i < e; ++i)
      for (int x = 0; x < 3; ++x) {
        lo[x] = std::min(lo[x], sorted[4LL * i + x]);
        hi[x] = std::max(hi[x], sorted[4LL * i + x]);
      }
    Chunk ch{b, e - b, static_cast<int>(ash.size()), 0, static_cast<int>(aao.size()), 0};
    for (int s = 0; s < nshell_; ++s) {
      double d2 = 0.0;
      for (int x = 0; x < 3; ++x) {
        const double c = shells[s].center[x];
        const double d = c < lo[x] ? lo[x] - c : (c > hi[x] ? c - hi[x] : 0.0);
        d2 += d * d;
      }
      if (d2 > ext[s] * ext[s]) continue;
      ash.push_back(s);
      acol.push_back(ch.na);
      for (int j = 0; j < nsp[s]; ++j) aao.push_back(so[s] + j);
      ++ch.ns;
      ch.na += nsp[s];
    }
    nact_max_ = std::max(nact_max_, ch.na);
    chunks_.push_back(ch);
  }
  act_shell_ = send_int(ash);
  act_col_ = send_int(acol);
  act_ao_ = send_int(aao);
  block_ = 0;
  for (const Chunk& c : chunks_) block_ = std::max(block_, c.n);
}

void GtoGrid::eval_ao(int c, double* phi) {
  const Chunk ch = chunks_[c];
  const int n = ch.n;
  const Shell* sh = shells_;
  const int* sph = sph_;
  const int* ash = act_shell_ + ch.s0;
  const int* acol = act_col_ + ch.s0;
  const double *ex = exps_, *cf = coefs_, *pts = points_ + 4LL * ch.p0, *c2s = c2s_;
  const int nc_all = ncart_;
  const bool cart = cartesian_;
  const i64 ld = 4LL * n;
  parallel_for(dev_, static_cast<i64>(n) * ch.ns, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % n), k = static_cast<int>(i / n), s = ash[k];
    const Shell S = sh[s];
    const double dx = pts[4 * g] - S.center[0], dy = pts[4 * g + 1] - S.center[1], dz = pts[4 * g + 2] - S.center[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    double R = 0.0, D = 0.0;  // radial part and its derivative factor: d R / d x = D x
    for (int p = 0; p < S.nprim; ++p) {
      const double a = ex[S.prim + p], ar2 = a * r2;
      if (ar2 > 60.0) continue;
      const double t = cf[S.prim + p] * exp(-ar2);
      R += t;
      D -= 2.0 * a * t;
    }
    R *= S.fac;
    D *= S.fac;
    const int l = S.l;
    double cv[4][kMaxGridCart];
    int m = 0;
    for (int ii = l; ii >= 0; --ii)
      for (int jj = l - ii; jj >= 0; --jj, ++m) {
        const int kk = l - ii - jj;
        // monomial and its lower powers
        double px = 1.0, py = 1.0, pz = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;  // x^i, i x^(i-1)
        for (int q = 0; q < ii; ++q) {
          qx = qx * dx + px;
          px *= dx;
        }
        for (int q = 0; q < jj; ++q) {
          qy = qy * dy + py;
          py *= dy;
        }
        for (int q = 0; q < kk; ++q) {
          qz = qz * dz + pz;
          pz *= dz;
        }
        const double mono = px * py * pz;
        cv[0][m] = mono * R;
        cv[1][m] = (qx * py * pz) * R + mono * D * dx;
        cv[2][m] = (px * qy * pz) * R + mono * D * dy;
        cv[3][m] = (px * py * qz) * R + mono * D * dz;
      }
    const int nc = (l + 1) * (l + 2) / 2, nsp = cart ? nc : 2 * l + 1;
    for (int j = 0; j < nsp; ++j) {
      const double* col = c2s + static_cast<i64>(sph[s] + j) * nc_all + S.cart;  // this shell's block of c2s
      double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0;
      for (int q = 0; q < nc; ++q) {
        const double t = col[q];
        v0 += t * cv[0][q];
        v1 += t * cv[1][q];
        v2 += t * cv[2][q];
        v3 += t * cv[3][q];
      }
      double* o = phi + static_cast<i64>(acol[k] + j) * ld + g;
      o[0] = v0;
      o[n] = v1;
      o[2 * n] = v2;
      o[3 * n] = v3;
    }
  });
}

GtoGrid::~GtoGrid() {
  if (phi_cache_) (void)gpuFree(phi_cache_);
}

// The grid stays fixed through the SCF and the NMR terms, so each chunk's AO values and gradients are kept after
// their first evaluation when all of them fit beside the arena (caffeine pcSseg-2: eval_ao was a third of every
// fine-grid XC call). LOUPDFT_GTO_AOCACHE=0: evaluate every time; LOUPDFT_GTO_AOCACHE_GIB: an upper limit (default:
// the free device memory less max(1 GiB, a tenth of the GPU)).
const double* GtoGrid::ao(int c, double* scratch) {
  if (!phi_tried_) {
    phi_tried_ = true;
    const char* off = std::getenv("LOUPDFT_GTO_AOCACHE");
    if (!(off && std::string(off) == "0")) {
      long long total = 0;
      phi_off_.resize(chunks_.size());
      for (std::size_t k = 0; k < chunks_.size(); ++k) {
        phi_off_[k] = total;
        total += 4LL * chunks_[k].n * chunks_[k].na;
      }
      std::size_t free_b = 0, total_b = 0;
      if (total > 0 && gpuMemGetInfo(&free_b, &total_b) == gpuSuccess) {
        double room = static_cast<double>(free_b) - std::max(static_cast<double>(1ULL << 30), 0.1 * total_b);
        if (const char* g = std::getenv("LOUPDFT_GTO_AOCACHE_GIB")) room = std::min(room, std::atof(g) * (1ULL << 30));
        if (8.0 * total <= room &&
            gpuMalloc(reinterpret_cast<void**>(&phi_cache_), static_cast<std::size_t>(8 * total)) == gpuSuccess) {
          phi_ok_.assign(chunks_.size(), 0);
        } else {
          phi_cache_ = nullptr;
          (void)gpuGetLastError();
        }
      }
    }
  }
  if (!phi_cache_) {
    eval_ao(c, scratch);
    return scratch;
  }
  double* p = phi_cache_ + phi_off_[c];
  if (!phi_ok_[c]) {
    eval_ao(c, p);
    phi_ok_[c] = 1;
  }
  return p;
}

void GtoGrid::gather_rows(int c, const double* x, int ncol, double* xsub) {
  const int na = chunks_[c].na;
  const int* ao = act_ao_ + chunks_[c].a0;
  const i64 nao = nao_;
  parallel_for(dev_, static_cast<i64>(na) * ncol, [=] __device__(i64 i) {
    const i64 r = i % na, q = i / na;
    xsub[i] = x[ao[r] + nao * q];
  });
}

void GtoGrid::density(int c, const GtoXc& xc, const double* phi, const double* x, const double* y, int ncol,
                      double* xs, double* px, double* py, double* pv, double* ew, double* nw, PhaseTimer* pt, bool f32,
                      const double* base, double* rg) {
  const int n = chunks_[c].n, na = chunks_[c].na;
  const int ld = 4 * n;
  if (!f32) {
    gather_rows(c, x, ncol, xs);
    if (pt) pt->mark("dens_gather");
    skinny_gemm(dev_, ld, na, ncol, phi, ld, xs, na, px, ld);
    if (y != x) {
      gather_rows(c, y, ncol, xs);
      skinny_gemm(dev_, ld, na, ncol, phi, ld, xs, na, py, ld);
    }
  } else {
    auto& ar = dev_.arena();
    ArenaScope sc(ar);
    const i64 nph = static_cast<i64>(ld) * na, npx = static_cast<i64>(ld) * ncol, nxs = static_cast<i64>(na) * ncol;
    float* phf = ar.alloc<float>(nph);
    float* xsf = ar.alloc<float>(nxs);
    float* pf = ar.alloc<float>(npx);
    {
      const double* ph = phi;
      parallel_for(dev_, nph, [=] __device__(i64 i) { phf[i] = static_cast<float>(ph[i]); });
    }
    for (int side = 0; side < (y != x ? 2 : 1); ++side) {
      gather_rows(c, side ? y : x, ncol, xs);
      const double* xd = xs;
      parallel_for(dev_, nxs, [=] __device__(i64 i) { xsf[i] = static_cast<float>(xd[i]); });
      gemm_batched(dev_, 'N', 'N', ld, ncol, na, 1.0f, phf, ld, 0, xsf, na, 0, 0.0f, pf, ld, 0, 1);
      double* out = side ? py : px;
      const float* pp = pf;
      parallel_for(dev_, npx, [=] __device__(i64 i) { out[i] = static_cast<double>(pp[i]); });
    }
  }
  if (pt) pt->mark("dens_gemm");
  density_and_potential(dev_, xc, n, ncol, px, y != x ? py : px, points_ + 4LL * chunks_[c].p0, pv, ew, nw, base, rg);
  if (pt) pt->mark("dens_xc");
}

void GtoGrid::density_uks(int c, const GtoXc& xc, const double* phi, const double* xa, int na_occ, const double* xb,
                          int nb_occ, double* xsa, double* xsb, double* pxa, double* pxb, double* pva, double* pvb,
                          double* ew, double* nwa, double* nwb, PhaseTimer* pt, bool f32) {
  const int n = chunks_[c].n, na = chunks_[c].na;
  const int ld = 4 * n;
  if (!f32) {
    if (na_occ > 0) {
      gather_rows(c, xa, na_occ, xsa);
      skinny_gemm(dev_, ld, na, na_occ, phi, ld, xsa, na, pxa, ld);
    }
    if (nb_occ > 0) {
      gather_rows(c, xb, nb_occ, xsb);
      skinny_gemm(dev_, ld, na, nb_occ, phi, ld, xsb, na, pxb, ld);
    }
  } else if (na_occ > 0 || nb_occ > 0) {
    auto& ar = dev_.arena();
    ArenaScope sc(ar);
    const i64 nph = static_cast<i64>(ld) * na;
    const int nmax = std::max(na_occ, nb_occ);
    float* phf = ar.alloc<float>(nph);
    float* xsf = ar.alloc<float>(static_cast<i64>(na) * nmax);
    float* pf = ar.alloc<float>(static_cast<i64>(ld) * nmax);
    {
      const double* ph = phi;
      parallel_for(dev_, nph, [=] __device__(i64 i) { phf[i] = static_cast<float>(ph[i]); });
    }
    auto eval_spin = [&](const double* x, int noc, double* xs, double* px) {
      if (noc <= 0) return;
      gather_rows(c, x, noc, xs);
      const i64 nxs = static_cast<i64>(na) * noc, npx = static_cast<i64>(ld) * noc;
      const double* xd = xs;
      parallel_for(dev_, nxs, [=] __device__(i64 i) { xsf[i] = static_cast<float>(xd[i]); });
      gemm_batched(dev_, 'N', 'N', ld, noc, na, 1.0f, phf, ld, 0, xsf, na, 0, 0.0f, pf, ld, 0, 1);
      const float* pp = pf;
      parallel_for(dev_, npx, [=] __device__(i64 i) { px[i] = static_cast<double>(pp[i]); });
    };
    eval_spin(xa, na_occ, xsa, pxa);
    eval_spin(xb, nb_occ, xsb, pxb);
  }
  if (pt) pt->mark("dens_gemm");
  density_and_potential_uks(dev_, xc, n, na_occ, nb_occ, pxa, pxb, points_ + 4LL * chunks_[c].p0, pva, pvb, ew, nwa,
                            nwb);
  if (pt) pt->mark("dens_xc");
}

void GtoGrid::scatter_add(int c, const double* sub, double* acc) {
  const int na = chunks_[c].na;
  const int* ao = act_ao_ + chunks_[c].a0;
  const i64 nao = nao_;
  parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) {
    const i64 r = i % na, q = i / na;
    acc[ao[r] + nao * ao[q]] += sub[i];
  });
}

// LR UEG coordinate scaling: Pi -> t Pi and E -> E/t² corresponds to (t rs, mu/t).
// Use the existing fitted LR attenuation times PW92 Table I (PRB 45, 13244, RPA).
// This is an energy correction only; neither SCF nor the target singles use its derivative.
static __device__ inline double fitted_lr_ueg(double rs, double mu) {
  double g, ec, unused;
  ueg_lr_drpa_frac(rs, mu, g, unused);
  pw92_g(rs, 0.031091, 0.082477, 5.1486, 1.6483, 0.23647, 0.20614, 0.75, ec, unused);
  return g * ec;
}

std::pair<double, double> GtoGrid::vxc(const GtoXc& xc, const double* xf, const double* yf, int ncol, double* v,
                                       double* screened_ueg) {
  if (screened_ueg) {
    LDFT_REQUIRE(!single_ && mode_ == 0 && xc.kind == kGtoSrR2ScanDrpa, "screened target requires full XC");
    *screened_ueg = 0.0;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "vxc");
  const int nb = block_, nao = nao_, nm = nact_max_;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);  // scratch without the AO cache
  double* w = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* xs = ar.alloc<double>(static_cast<i64>(nm) * ncol);
  double* px = ar.alloc<double>(4LL * nb * ncol);
  double* py = yf != xf ? ar.alloc<double>(4LL * nb * ncol) : px;
  double* sub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* pv = ar.alloc<double>(5LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nw = ar.alloc<double>(nb);
  double* acc = ar.alloc_zero<double>(static_cast<i64>(nao) * nao);
  const int mode = mode_;
  LDFT_REQUIRE(mode < 2 || ref_kind_ == xc.kind, "gto: incremental XC without a matching reference");
  if (mode == 1) ref_kind_ = xc.kind;
  const bool single = single_ || mode >= 2;
  float* phif = single ? ar.alloc<float>(static_cast<i64>(nb) * nm) : nullptr;
  float* wf = single ? ar.alloc<float>(static_cast<i64>(nb) * nm) : nullptr;
  float* subf = single ? ar.alloc<float>(static_cast<i64>(nm) * nm) : nullptr;
  const bool mgga = is_gto_mgga(xc.kind);
  const i64 ncomp = mgga ? 5 : 4;
  // Leave reference and incremental builds in their original reduction order.
  // On fast FP64 devices and in emulated modes retain the selected BLAS path.
  const bool split_tau = mgga && !single && mode == 0 && dev_.fp64_ratio() >= 16 &&
                         !dev_.gemm_emulation_mode() && !ozaki_enabled(dev_);
  double exc = 0.0, nel = 0.0;
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    pt.mark("other");
    const double* phi = ao(c, phi_s);
    pt.mark("eval_ao");
    const i64 r0 = 5LL * chunks_[c].p0;
    density(c, xc, phi, xf, yf, ncol, xs, px, py, pv, ew, nw, &pt, single_ || mode == 3,
            mode == 3 ? rg_ref_ + r0 : nullptr, mode == 1 ? rg_ref_ + r0 : nullptr);
    pt.mark("density");
    if (mode == 1) {
      dev_.copy(pv_ref_ + r0, pv, ncomp * n * sizeof(double));
    } else if (mode >= 2) {
      double* pp = pv;
      const double* rr = pv_ref_ + r0;
      parallel_for(dev_, ncomp * n, [=] __device__(i64 i) { pp[i] -= rr[i]; });
    }
    const double* ph = phi;
    const double* vv = pv;
    double* ww = w;
    parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
      const i64 g = i % n, m = i / n;
      const double* pm = ph + m * ld;
      ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] + vv[3 * n + g] * pm[3 * n + g];
    });
    pt.mark("w");
    if (single) {
      float* pf = phif;
      float* wff = wf;
      const double* wd = w;
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        pf[i] = static_cast<float>(ph[m * ld + g]);
        wff[i] = static_cast<float>(wd[i]);
      });
      gemm_batched(dev_, 'T', 'N', na, na, n, 1.0f, phif, n, 0, wf, n, 0, 0.0f, subf, na, 0, 1);
      if (mgga) {
        for (int a = 1; a <= 3; ++a) {
          const i64 off = static_cast<i64>(a) * n;
          parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
            const i64 g = i % n, m = i / n;
            const double pg = ph[m * ld + off + g];
            pf[i] = static_cast<float>(pg);
            wff[i] = static_cast<float>(vv[4LL * n + g] * pg);
          });
          gemm_batched(dev_, 'T', 'N', na, na, n, 1.0f, phif, n, 0, wf, n, 0, 1.0f, subf, na, 0, 1);
        }
      }
      const float* sf = subf;
      double* sd = sub;
      parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) { sd[i] = static_cast<double>(sf[i]); });
    } else {
      gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), w, n, 0.0, sub, na);
      if (split_tau && na >= 96 && n / na >= 4) {
        // Reuse the now-dead n x na W buffer, so splits * na^2 never increases peak memory.
        const int splits = std::min(n / na, 16);
        const dim3 grid((na + 31) / 32, (na + 31) / 32, splits);
        tau_product<<<grid, 128, 0, dev_.stream()>>>(n, na, phi, vv + 4LL * n, w);
        LDFT_CUDA(gpuGetLastError());
        double* sd = sub;
        parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) {
          const i64 r = i % na, q = i / na;
          const i64 rc = r >= q ? i : r * na + q;
          double s = 0.;
          for (int k = 0; k < splits; ++k) s += ww[rc + k * static_cast<i64>(na) * na];
          sd[i] += s;  // the first (rho, sigma) product is not symmetric
        });
      } else if (mgga) {
        for (int a = 1; a <= 3; ++a) {
          const i64 off = static_cast<i64>(a) * n;
          parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
            const i64 g = i % n, m = i / n;
            ww[i] = vv[4LL * n + g] * ph[m * ld + off + g];
          });
          gemm(dev_, 'T', 'N', na, na, n, 1.0, phi + off, static_cast<int>(ld), w, n, 1.0, sub, na);
        }
      }
    }
    pt.mark("gemm_v");
    scatter_add(c, sub, acc);
    const double* e1 = ew;
    const double* n1 = nw;
    if (screened_ueg) {
      const double* pts = points_ + 4LL * chunks_[c].p0;
      const double mu = xc.omega;
      const auto s = reduce_sum<3>(dev_, n, [=] __device__(i64 g, double* a) {
        a[0] += e1[g];
        a[1] += n1[g];
        const double weight = pts[4 * g + 3];
        // Becke weights may be negative; the cutoff applies to density, not weight*density.
        const double rho = weight != 0.0 ? n1[g] / weight : 0.0;
        if (rho > 1e-15) {
          const double rs = cbrt(0.238732414637843 / rho);
          a[2] += n1[g] * (fitted_lr_ueg(rs, mu) - fitted_lr_ueg(kTenXcScreening * rs, mu / kTenXcScreening));
        }
      });
      exc += s[0];
      nel += s[1];
      *screened_ueg += s[2];
    } else {
      const auto s = reduce_sum<2>(dev_, n, [=] __device__(i64 g, double* a) {
        a[0] += e1[g];
        a[1] += n1[g];
      });
      exc += s[0];
      nel += s[1];
    }
  }
  const double* a = acc;
  parallel_for(dev_, static_cast<i64>(nao) * nao, [=] __device__(i64 i) {
    const i64 r = i % nao, c = i / nao;
    v[i] = a[i] + a[r * nao + c];
  });
  return {exc, nel};
}

void GtoGrid::vxc_giao(const GtoXc& xc, const double* xf, const double* yf, int ncol, double* v) {
  // This derivative has neither a range parameter nor a kinetic-density response (four buffers).
  LDFT_REQUIRE(xc.kind == kGtoLda || xc.kind == kGtoPbe, "gto: GIAO XC supports only LDA and PBE");
  // (R_m x r)_x is linear in R_m: with the symmetric
  //   T^a_mn = int r_a [vrho phi_m phi_n + u . (grad phi_m phi_n + phi_m grad phi_n)] + int u_a phi_m phi_n,
  // u = 2 vsigma grad rho, = C_a + C_a^T, C_a = Phi0^T (r_a w + u_a phi0 / 2), w = vrho phi0 / 2 + u . grad phi
  // (the integrand of vxc), int v[g_x,m phi_n] = (R_m,y T^z_mn - R_m,z T^y_mn) / 2; then minus its transpose.
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "vxc_giao");
  const int nb = block_, nao = nao_, nm = nact_max_;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);  // scratch without the AO cache
  double* w = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* lhs = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* xs = ar.alloc<double>(static_cast<i64>(nm) * ncol);
  double* px = ar.alloc<double>(4LL * nb * ncol);
  double* py = yf != xf ? ar.alloc<double>(4LL * nb * ncol) : px;
  double* sub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* pv = ar.alloc<double>(4LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nw = ar.alloc<double>(nb);
  const i64 nn = static_cast<i64>(nao) * nao;
  double* acc = ar.alloc_zero<double>(3 * nn);  // C_a accumulated, a = x, y, z
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    pt.mark("other");
    const double* phi = ao(c, phi_s);
    pt.mark("eval_ao");
    density(c, xc, phi, xf, yf, ncol, xs, px, py, pv, ew, nw, &pt);
    pt.mark("density");
    const double* ph = phi;
    const double* vv = pv;
    const double* pts = points_ + 4LL * chunks_[c].p0;
    double* ww = w;
    parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
      const i64 g = i % n, m = i / n;
      const double* pm = ph + m * ld;
      ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] + vv[3 * n + g] * pm[3 * n + g];
    });
    double* L = lhs;
    for (int a = 0; a < 3; ++a) {
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        L[i] = pts[4 * g + a] * ww[i] + 0.5 * vv[(a + 1) * n + g] * ph[m * ld + g];
      });
      pt.mark("lhs");
      gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), lhs, n, 0.0, sub, na);
      pt.mark("gemm");
      scatter_add(c, sub, acc + static_cast<i64>(a) * nn);
      pt.mark("scatter");
    }
  }
  // T^a = C_a + C_a^T in place of acc (upper and lower together: each pair once)
  double* t = acc;
  parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
    const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
    if (r > q) return;
    const double s = t[i] + t[k * nn + q + r * static_cast<i64>(nao)];
    t[i] = s;
    t[k * nn + q + r * static_cast<i64>(nao)] = s;
  });
  const double* R = centres_;
  parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {  // column-major: element (r, q) of block k at r + q nao
    const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
    const int y = static_cast<int>((k + 1) % 3), z = static_cast<int>((k + 2) % 3);
    const double* Ty = t + y * nn;
    const double* Tz = t + z * nn;
    v[i] = 0.5 * ((R[3 * r + y] - R[3 * q + y]) * Tz[j] - (R[3 * r + z] - R[3 * q + z]) * Ty[j]);
  });
}

std::array<double, 3> GtoGrid::vxc_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ,
                                       double* va, double* vb) {
  LDFT_REQUIRE(xc.kind == kGtoLda || xc.kind == kGtoPbe, "gto: UKS XC supports only LDA and PBE");
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "vxc_uks");
  const int nb = block_, nao = nao_, nm = nact_max_;
  const i64 nn = static_cast<i64>(nao) * nao;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* w = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* xsa = ar.alloc<double>(static_cast<i64>(nm) * std::max(na_occ, 1));
  double* xsb = ar.alloc<double>(static_cast<i64>(nm) * std::max(nb_occ, 1));
  double* pxa = ar.alloc<double>(4LL * nb * std::max(na_occ, 1));
  double* pxb = ar.alloc<double>(4LL * nb * std::max(nb_occ, 1));
  double* sub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* pva = ar.alloc<double>(4LL * nb);
  double* pvb = ar.alloc<double>(4LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nwa = ar.alloc<double>(nb);
  double* nwb = ar.alloc<double>(nb);
  double* acc_a = ar.alloc_zero<double>(nn);
  double* acc_b = ar.alloc_zero<double>(nn);
  const bool single = single_;
  float* phif = single ? ar.alloc<float>(static_cast<i64>(nb) * nm) : nullptr;
  float* wf = single ? ar.alloc<float>(static_cast<i64>(nb) * nm) : nullptr;
  float* subf = single ? ar.alloc<float>(static_cast<i64>(nm) * nm) : nullptr;
  double exc = 0.0, nel_a = 0.0, nel_b = 0.0;
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s);
    density_uks(c, xc, phi, xa, na_occ, xb, nb_occ, xsa, xsb, pxa, pxb, pva, pvb, ew, nwa, nwb, &pt, single);
    const double* ph = phi;
    double* ww = w;
    if (single) {
      float* pf = phif;
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        pf[i] = static_cast<float>(ph[m * ld + g]);
      });
    }
    const double* pvs[2] = {pva, pvb};
    double* accs[2] = {acc_a, acc_b};
    for (int spin = 0; spin < 2; ++spin) {
      const double* vv = pvs[spin];
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        const double* pm = ph + m * ld;
        ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] +
                vv[3 * n + g] * pm[3 * n + g];
      });
      if (single) {
        float* wff = wf;
        const double* wd = w;
        parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) { wff[i] = static_cast<float>(wd[i]); });
        gemm_batched(dev_, 'T', 'N', na, na, n, 1.0f, phif, n, 0, wf, n, 0, 0.0f, subf, na, 0, 1);
        const float* sf = subf;
        double* sd = sub;
        parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) { sd[i] = static_cast<double>(sf[i]); });
      } else {
        gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), w, n, 0.0, sub, na);
      }
      scatter_add(c, sub, accs[spin]);
    }
    const double *e1 = ew, *na1 = nwa, *nb1 = nwb;
    const auto s = reduce_sum<3>(dev_, n, [=] __device__(i64 g, double* a) {
      a[0] += e1[g];
      a[1] += na1[g];
      a[2] += nb1[g];
    });
    exc += s[0];
    nel_a += s[1];
    nel_b += s[2];
  }
  const double *aa = acc_a, *ab = acc_b;
  parallel_for(dev_, nn, [=] __device__(i64 i) {
    const i64 r = i % nao, c = i / nao;
    const i64 it = r * nao + c;
    va[i] = aa[i] + aa[it];
    vb[i] = ab[i] + ab[it];
  });
  return {exc, nel_a, nel_b};
}

void GtoGrid::vxc_giao_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ, double* va,
                           double* vb) {
  LDFT_REQUIRE(xc.kind == kGtoLda || xc.kind == kGtoPbe, "gto: UKS GIAO XC supports only LDA and PBE");
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "vxc_giao_uks");
  const int nb = block_, nao = nao_, nm = nact_max_;
  const i64 nn = static_cast<i64>(nao) * nao;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* w = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* lhs = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* xsa = ar.alloc<double>(static_cast<i64>(nm) * std::max(na_occ, 1));
  double* xsb = ar.alloc<double>(static_cast<i64>(nm) * std::max(nb_occ, 1));
  double* pxa = ar.alloc<double>(4LL * nb * std::max(na_occ, 1));
  double* pxb = ar.alloc<double>(4LL * nb * std::max(nb_occ, 1));
  double* sub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* pva = ar.alloc<double>(4LL * nb);
  double* pvb = ar.alloc<double>(4LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nwa = ar.alloc<double>(nb);
  double* nwb = ar.alloc<double>(nb);
  double* acc_a = ar.alloc_zero<double>(3 * nn);
  double* acc_b = ar.alloc_zero<double>(3 * nn);
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s);
    density_uks(c, xc, phi, xa, na_occ, xb, nb_occ, xsa, xsb, pxa, pxb, pva, pvb, ew, nwa, nwb, &pt, false);
    const double* ph = phi;
    const double* pts = points_ + 4LL * chunks_[c].p0;
    double* ww = w;
    double* L = lhs;
    const double* pvs[2] = {pva, pvb};
    double* accs[2] = {acc_a, acc_b};
    for (int spin = 0; spin < 2; ++spin) {
      const double* vv = pvs[spin];
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        const double* pm = ph + m * ld;
        ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] +
                vv[3 * n + g] * pm[3 * n + g];
      });
      for (int a = 0; a < 3; ++a) {
        parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
          const i64 g = i % n, m = i / n;
          L[i] = pts[4 * g + a] * ww[i] + 0.5 * vv[(a + 1) * n + g] * ph[m * ld + g];
        });
        gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), lhs, n, 0.0, sub, na);
        scatter_add(c, sub, accs[spin] + static_cast<i64>(a) * nn);
      }
    }
  }
  double* accs[2] = {acc_a, acc_b};
  double* outs[2] = {va, vb};
  const double* R = centres_;
  for (int spin = 0; spin < 2; ++spin) {
    double* t = accs[spin];
    parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
      const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
      if (r > q) return;
      const double s = t[i] + t[k * nn + q + r * static_cast<i64>(nao)];
      t[i] = s;
      t[k * nn + q + r * static_cast<i64>(nao)] = s;
    });
    double* vout = outs[spin];
    parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
      const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
      const int y = static_cast<int>((k + 1) % 3), z = static_cast<int>((k + 2) % 3);
      const double* Ty = t + y * nn;
      const double* Tz = t + z * nn;
      vout[i] = 0.5 * ((R[3 * r + y] - R[3 * q + y]) * Tz[j] - (R[3 * r + z] - R[3 * q + z]) * Ty[j]);
    });
  }
}

}  // namespace ldft::gto
