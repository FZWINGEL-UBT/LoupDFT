// Layer 4 (solvers): RMM-DIIS steps of the batched block solver (Lobpcg::solve_rmm).
//
// Every band v has its own residual-minimisation subspace V = [x0, d1, ..., dk]: x0 its Ritz vector of the
// start, d_{j+1} = K (H - e_j) xbar_j the preconditioned residual of the best vector so far, xbar_j = V a.
// The coefficients a are the lowest generalised eigenvector of
//     A(e) a = mu B a,   A_ij = <(H - e) v_i | (H - e) v_j>,   B_ij = <v_i | v_j>,
// with e the Rayleigh quotient of xbar (two passes: the shift of the vector before, then that of the
// result), so that mu = |(H - e) xbar|^2 for the unit xbar. This is the DIIS step of Kresse and
// Furthmueller (1996) in its subspace form: span{V, xbar + lambda d} = span{V, d}, so no trial step length
// is needed. The products <v_i|v_j>, <v_i|H v_j>, <H v_i|v_j> and <H v_i|H v_j> of the newest member with
// all others are one reduction per step, and the small problems (at most 5 x 5 per band) are solved on the
// host. The bands are independent: only the Rayleigh-Ritz steps around the minimisation and a start near
// the states keep two of them from one eigenvector (a residual minimisation converges to the eigenvector
// nearest its shift). A frame of molecular dynamics is such a start.
#include <algorithm>
#include <cmath>
#include <complex>
#include <type_traits>
#include <vector>

#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "solvers/lobpcg.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

namespace {

constexpr int kRmmMax = 4;            // residual directions per band: five vectors in its subspace
constexpr int kSlots = kRmmMax + 1;
// A member whose part outside the span of the members before it is below this (squared, relative to its
// own norm) leaves the problem, and with it the members after it: a converged band's direction is noise.
constexpr double kRmmPivot = 1e-7;

using zc = std::complex<double>;

template <class C>
struct Members {
  const C* p[kSlots];
  const C* h[kSlots];
};

// out[v][8 i + t] for the members i = 0 .. J - 1 and the newest j = J - 1: <v_i|v_j>, <v_i|H v_j>,
// <H v_i|v_j>, <H v_i|H v_j>, each as (re, im)
template <int J, class C>
void newest_products(Device& dev, i64 nvec, int npw, Members<C> s, double* out) {
  // (rows cut into pieces: one block per band leaves most of the device idle)
  reduce_rows_tiled_k<8 * J>(dev, nvec, npw, [=] __device__(i64 v, i64 g, double* acc) {
    const i64 e = v * npw + g;
    const double br = s.p[J - 1][e].re, bi = s.p[J - 1][e].im, hbr = s.h[J - 1][e].re, hbi = s.h[J - 1][e].im;
#pragma unroll
    for (int i = 0; i < J; ++i) {
      const double ar = s.p[i][e].re, ai = s.p[i][e].im, har = s.h[i][e].re, hai = s.h[i][e].im;
      acc[8 * i + 0] += ar * br + ai * bi;
      acc[8 * i + 1] += ar * bi - ai * br;
      acc[8 * i + 2] += ar * hbr + ai * hbi;
      acc[8 * i + 3] += ar * hbi - ai * hbr;
      acc[8 * i + 4] += har * br + hai * bi;
      acc[8 * i + 5] += har * bi - hai * br;
      acc[8 * i + 6] += har * hbr + hai * hbi;
      acc[8 * i + 7] += har * hbi - hai * hbr;
    }
  }, out);
}

template <class C>
void products_of_newest(Device& dev, i64 nvec, int npw, const Members<C>& s, int j, double* out) {
  switch (j) {
    case 0: newest_products<1>(dev, nvec, npw, s, out); break;
    case 1: newest_products<2>(dev, nvec, npw, s, out); break;
    case 2: newest_products<3>(dev, nvec, npw, s, out); break;
    case 3: newest_products<4>(dev, nvec, npw, s, out); break;
    default: newest_products<5>(dev, nvec, npw, s, out); break;
  }
}

// Cyclic Jacobi rotations for a real symmetric n x n matrix a (column-major, n <= 2 kSlots): the
// eigenvalues end on its diagonal, the eigenvectors in the columns of v.
void jacobi(int n, double* a, double* v) {
  for (int i = 0; i < n * n; ++i) v[i] = 0.0;
  for (int i = 0; i < n; ++i) v[i * n + i] = 1.0;
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = 0.0, all = 0.0;
    for (int q = 0; q < n; ++q)
      for (int p = 0; p < n; ++p) {
        const double x = a[q * n + p] * a[q * n + p];
        all += x;
        if (p != q) off += x;
      }
    if (off <= 1e-30 * all) return;
    for (int p = 0; p < n - 1; ++p)
      for (int q = p + 1; q < n; ++q) {
        const double apq = a[q * n + p];
        if (apq == 0.0) continue;
        const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
        const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < n; ++k) {  // A J
          const double kp = a[p * n + k], kq = a[q * n + k];
          a[p * n + k] = c * kp - s * kq;
          a[q * n + k] = s * kp + c * kq;
        }
        for (int k = 0; k < n; ++k) {  // J^T (A J)
          const double pk = a[k * n + p], qk = a[k * n + q];
          a[k * n + p] = c * pk - s * qk;
          a[k * n + q] = s * pk + c * qk;
        }
        for (int k = 0; k < n; ++k) {
          const double kp = v[p * n + k], kq = v[q * n + k];
          v[p * n + k] = c * kp - s * kq;
          v[q * n + k] = s * kp + c * kq;
        }
      }
  }
}

// The lowest eigenpair of A a = mu B a for Hermitian k x k matrices (column-major). B = L L^H is factored in
// member order and stops at the first member whose part outside the span of the ones before is below
// kRmmPivot: only the members before it take part, and a is zero for the rest. a^H B a = 1. Returns the
// number of members used (at least one).
int lowest_pair(int k, const zc* A, const zc* B, bool real, zc* a, double* mu) {
  zc L[kSlots * kSlots] = {};  // lower triangle, column-major with leading dimension k
  int m = 0;
  for (; m < k; ++m) {
    double d = B[m * k + m].real();
    for (int p = 0; p < m; ++p) d -= std::norm(L[p * k + m]);
    if (!(d > kRmmPivot * B[m * k + m].real()) || (m == 0 && !(d > 0.0))) break;
    L[m * k + m] = std::sqrt(d);
    for (int i = m + 1; i < k; ++i) {
      zc s = B[m * k + i];  // B_im (i > m): the conjugate of the stored B_mi
      for (int p = 0; p < m; ++p) s -= L[p * k + i] * std::conj(L[p * k + m]);
      L[m * k + i] = s / L[m * k + m];
    }
  }
  if (m == 0) {
    // (a zero member 0 cannot happen after the Rayleigh-Ritz step; keep the vector as it is)
    for (int i = 0; i < k; ++i) a[i] = 0.0;
    a[0] = 1.0;
    *mu = 0.0;
    return 1;
  }
  // C = L^-1 A L^-H over the m members: X = L^-1 A, then C^H = L^-1 X^H
  zc X[kSlots * kSlots], Y[kSlots * kSlots];
  for (int c = 0; c < m; ++c)
    for (int r = 0; r < m; ++r) {
      zc s = A[c * k + r];
      for (int p = 0; p < r; ++p) s -= L[p * k + r] * X[c * m + p];
      X[c * m + r] = s / L[r * k + r];
    }
  for (int c = 0; c < m; ++c)
    for (int r = 0; r < m; ++r) {
      zc s = std::conj(X[r * m + c]);  // (X^H)_{r c}
      for (int p = 0; p < r; ++p) s -= L[p * k + r] * Y[c * m + p];
      Y[c * m + r] = s / L[r * k + r];
    }
  // C_{rc} = conj(Y_{cr}); the real symmetric form: C itself (real) or [[Re C, -Im C], [Im C, Re C]]
  const int n = real ? m : 2 * m;
  double M[4 * kSlots * kSlots], V[4 * kSlots * kSlots];
  for (int c = 0; c < m; ++c)
    for (int r = 0; r < m; ++r) {
      const zc crc = 0.5 * (std::conj(Y[r * m + c]) + Y[c * m + r]);  // the Hermitian part
      if (real) {
        M[c * n + r] = crc.real();
      } else {
        M[c * n + r] = crc.real();
        M[(c + m) * n + r + m] = crc.real();
        M[(c + m) * n + r] = -crc.imag();
        M[c * n + r + m] = crc.imag();
      }
    }
  jacobi(n, M, V);
  int low = 0;
  for (int i = 1; i < n; ++i)
    if (M[i * n + i] < M[low * n + low]) low = i;
  *mu = M[low * n + low];
  zc y[kSlots];
  for (int i = 0; i < m; ++i) y[i] = real ? zc(V[low * n + i], 0.0) : zc(V[low * n + i], V[low * n + i + m]);
  // a = L^-H y
  for (int i = m - 1; i >= 0; --i) {
    zc s = y[i];
    for (int p = i + 1; p < m; ++p) s -= std::conj(L[i * k + p]) * a[p];
    a[i] = s / L[i * k + i].real();
  }
  for (int i = m; i < k; ++i) a[i] = 0.0;
  return m;
}

// The Rayleigh-Ritz step in span x of every channel, x of full rank but not orthonormal: with
// x^H x = R^H R and Y the eigenvectors of R^-H (x^H H x) R^-1, x <- x R^-1 Y and hx alike (into tx, thx,
// swapped in), eps the Ritz values. false (nothing changed) when an overlap matrix has no Cholesky factor.
template <class R>
bool ritz_general(Device& dev, bool real, int nks, int nb, int npw, Cplx<R>*& x, Cplx<R>*& hx, Cplx<R>*& tx,
                  Cplx<R>*& thx, double* eps) {
  using C = Cplx<R>;
  ScopedTimer timer(dev, std::is_same_v<R, double> ? "RMM-DIIS: Rayleigh-Ritz" : "RMM-DIIS: Rayleigh-Ritz (single)");
  ArenaScope scope(dev.arena());
  Arena& ar = dev.arena();
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb, ns = nks * sg;
  const C one{1, 0}, zero{0, 0};
  const c64 one64{1.0, 0.0}, zero64{0.0, 0.0};
  C* s = ar.alloc<C>(ns);
  C* a = ar.alloc<C>(ns);
  wave_gemm(dev, real, 'C', 'N', nb, nb, npw, one, x, npw, sx, x, npw, sx, zero, s, nb, sg, nks);
  wave_gemm(dev, real, 'C', 'N', nb, nb, npw, one, x, npw, sx, hx, npw, sx, zero, a, nb, sg, nks);
  c64* s64 = promoted(dev, s, ns);
  c64* a64 = promoted(dev, a, ns);
  c64* rinv = ar.alloc<c64>(ns);
  if (cholesky_inverse(dev, s64, nb, nks, real, rinv) != 0) return false;
  c64* t = ar.alloc<c64>(ns);
  gemm_batched(dev, 'N', 'N', nb, nb, nb, one64, a64, nb, sg, rinv, nb, sg, zero64, t, nb, sg, nks);
  gemm_batched(dev, 'C', 'N', nb, nb, nb, one64, rinv, nb, sg, t, nb, sg, zero64, a64, nb, sg, nks);
  heev_batched(dev, a64, nb, eps, nks, real);
  gemm_batched(dev, 'N', 'N', nb, nb, nb, one64, rinv, nb, sg, a64, nb, sg, zero64, t, nb, sg, nks);
  C* c;
  if constexpr (std::is_same_v<R, double>) {
    c = t;
  } else {
    c = ar.alloc<C>(ns);
    convert_complex(dev, t, c, ns);
  }
  wave_gemm(dev, real, 'N', 'N', npw, nb, nb, one, x, npw, sx, c, nb, sg, zero, tx, npw, sx, nks);
  wave_gemm(dev, real, 'N', 'N', npw, nb, nb, one, hx, npw, sx, c, nb, sg, zero, thx, npw, sx, nks);
  std::swap(x, tx);
  std::swap(hx, thx);
  dev.sync();  // scratch
  return true;
}

}  // namespace

template <class R>
EigenResult Lobpcg<R>::solve_rmm(const EigenOptions& opt) {
  using C = Cplx<R>;
  const int nb = nb_, nks = nks_, npw = npw_, nk = ham_.basis().nk();
  const bool real = ham_.basis().gamma_half();
  const int nconv = opt.nconv > 0 ? std::min(opt.nconv, nb) : nb;
  const i64 nvec = static_cast<i64>(nks) * nb, n = nvec * npw;
  const int steps = std::max(0, std::min({opt.rmm, kRmmMax, opt.max_iter}));
  const double* kin = ham_.basis().d_kin();
  EigenResult res;
  ScopedTimer timer(dev_, std::is_same_v<R, double> ? "RMM-DIIS" : "RMM-DIIS (single)");
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  std::vector<double> wt(nvec);  // each band's weight in the convergence test
  for (i64 v = 0; v < nvec; ++v) wt[v] = opt.weights ? (*opt.weights)[v] : (v % nb < nconv ? 1.0 : 0.0);

  // start: H X and the Rayleigh-Ritz step in span X (X need not be orthonormal: an extrapolation)
  ham_.apply(x_, hx_, nb);
  if (!ritz_general(dev_, real, nks, nb, npw, x_, hx_, t1_, t2_, d_eps_)) {
    orthonormalize(dev_, x_, nks, nb, npw, real);
    ham_.apply(x_, hx_, nb);
    LDFT_REQUIRE(ritz_general(dev_, real, nks, nb, npw, x_, hx_, t1_, t2_, d_eps_),
                 "RMM-DIIS: the start vectors have no Rayleigh-Ritz step");
  }
  C* mp[kSlots] = {x_, w_, p_, t3_, t1_};  // the members: x0, then the directions (and their H images)
  C* mh[kSlots] = {hx_, hw_, hp_, t4_, t2_};
  Members<C> set;
  for (int i = 0; i < kSlots; ++i) {
    set.p[i] = mp[i];
    set.h[i] = mh[i];
  }
  // the preconditioner's kinetic energies of the start vectors (as in solve)
  const double eta = opt.precond_eta;
  const double* av = eta > 0.0 && ham_.veff() ? ham_.field_means() : nullptr;
  double* d_ekin = ar.alloc_zero<double>(nvec);
  if (!av) {
    const C* x = x_;
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 g) {
      const int ik = static_cast<int>((v / nb) % nk);
      const double t = kin[static_cast<i64>(ik) * npw + g];
      const double re = x[v * npw + g].re, im = x[v * npw + g].im;
      return t < 1e29 ? t * (re * re + im * im) : 0.0;
    }, d_ekin);
  }

  double* d_prod = ar.alloc<double>(nvec * 8 * kSlots);
  c64* d_alpha = ar.alloc<c64>(nvec * kSlots);
  double* d_shift = ar.alloc<double>(nvec);
  std::vector<double> hprod(static_cast<std::size_t>(nvec) * 8 * kSlots);
  // P[v][i][j][t] for members i <= j: <v_i|v_j>, <v_i|H v_j>, <H v_i|v_j>, <H v_i|H v_j>
  std::vector<zc> P(static_cast<std::size_t>(nvec) * kSlots * kSlots * 4);
  auto pid = [](i64 v, int i, int j, int t) {
    return static_cast<std::size_t>(((v * kSlots + i) * kSlots + j) * 4 + t);
  };
  std::vector<c64> alpha(static_cast<std::size_t>(nvec) * kSlots, c64{0.0, 0.0});
  std::vector<double> shift(nvec), mu(nvec);
  dev_.download(shift.data(), d_eps_, nvec * sizeof(double));  // the Ritz values of the start

  int last = 0;  // the newest member
  for (int j = 0;; ++j) {
    last = j;
    {
      ScopedTimer t(dev_, "RMM-DIIS: products");
      products_of_newest(dev_, nvec, npw, set, j, d_prod);
      dev_.download(hprod.data(), d_prod, static_cast<std::size_t>(nvec) * 8 * (j + 1) * sizeof(double));
    }
    for (i64 v = 0; v < nvec; ++v)
      for (int i = 0; i <= j; ++i)
        for (int t = 0; t < 4; ++t) {
          const double* q = &hprod[static_cast<std::size_t>(v) * 8 * (j + 1) + 8 * i + 2 * t];
          P[pid(v, i, j, t)] = zc(q[0], real ? 0.0 : q[1]);
        }
    // the best vector of each band's subspace
    const int k = j + 1;
    double rmax = 0.0;
    for (i64 v = 0; v < nvec; ++v) {
      zc B[kSlots * kSlots], H[kSlots * kSlots], A[kSlots * kSlots], a[kSlots];
      for (int c = 0; c < k; ++c)
        for (int r = 0; r <= c; ++r) {
          B[c * k + r] = P[pid(v, r, c, 0)];
          H[c * k + r] = 0.5 * (P[pid(v, r, c, 1)] + P[pid(v, r, c, 2)]);  // <v_r|H v_c> both ways
          B[r * k + c] = std::conj(B[c * k + r]);
          H[r * k + c] = std::conj(H[c * k + r]);
        }
      double e = shift[v], m2 = 0.0;
      for (int pass = 0; pass < 2; ++pass) {
        for (int c = 0; c < k; ++c)
          for (int r = 0; r <= c; ++r) {
            A[c * k + r] = P[pid(v, r, c, 3)] - e * (P[pid(v, r, c, 1)] + P[pid(v, r, c, 2)]) + e * e * P[pid(v, r, c, 0)];
            A[r * k + c] = std::conj(A[c * k + r]);
          }
        lowest_pair(k, A, B, real, a, &m2);
        zc rq = 0.0;
        for (int c = 0; c < k; ++c)
          for (int r = 0; r < k; ++r) rq += std::conj(a[r]) * H[c * k + r] * a[c];
        e = rq.real();
        if (k == 1) break;
      }
      // |(H - e) xbar|^2 with the final shift
      zc r2 = 0.0;
      for (int c = 0; c < k; ++c)
        for (int r = 0; r < k; ++r) {
          const zc arc = P[pid(v, std::min(r, c), std::max(r, c), 3)] -
                         e * (P[pid(v, std::min(r, c), std::max(r, c), 1)] + P[pid(v, std::min(r, c), std::max(r, c), 2)]) +
                         e * e * P[pid(v, std::min(r, c), std::max(r, c), 0)];
          r2 += std::conj(a[r]) * (r <= c ? arc : std::conj(arc)) * a[c];
        }
      shift[v] = e;
      mu[v] = std::max(0.0, r2.real());
      for (int i = 0; i < kSlots; ++i) alpha[v * kSlots + i] = i < k ? c64{a[i].real(), a[i].imag()} : c64{0.0, 0.0};
      rmax = std::max(rmax, wt[v] * std::sqrt(mu[v]));
    }
    res.max_residual = rmax;
    res.iterations = j;
    if (rmax <= opt.tol || j >= steps) break;
    // the next direction of every band: K (H - e) xbar
    dev_.upload(d_alpha, alpha.data(), alpha.size() * sizeof(c64));
    dev_.upload(d_shift, shift.data(), nvec * sizeof(double));
    C* out = mp[j + 1];
    const Members<C> s = set;
    const c64* al = d_alpha;
    const double* sh = d_shift;
    parallel_for(dev_, n, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const int g = static_cast<int>(i % npw);
      const double e = sh[v];
      double re = 0.0, im = 0.0;
      for (int m = 0; m <= j; ++m) {
        const c64 c = al[v * kSlots + m];
        const double rr = static_cast<double>(s.h[m][i].re) - e * s.p[m][i].re;
        const double ri = static_cast<double>(s.h[m][i].im) - e * s.p[m][i].im;
        re += c.re * rr - c.im * ri;
        im += c.re * ri + c.im * rr;
      }
      const i64 ks = v / nb;
      const int ik = static_cast<int>(ks % nk);
      const double t = kin[static_cast<i64>(ik) * npw + g];
      double pre;
      if (av) {
        const i64 spin = ks / nk;
        const double d = t * (1.0 + av[2 * spin + 1]) + av[2 * spin] - e;
        pre = t < 1e29 ? 1.0 / (eta + 0.5 * (d + hypot(d, eta))) : 0.0;
      } else {
        const double ek = d_ekin[v] > 1e-12 ? d_ekin[v] : 1.0;
        const double xk = t / (1.5 * ek);
        const double pp = 27.0 + xk * (18.0 + xk * (12.0 + 8.0 * xk));
        pre = xk < 1e20 ? pp / (pp + 16.0 * xk * xk * xk * xk) : 0.0;
      }
      out[i] = C{static_cast<R>(pre * re), static_cast<R>(pre * im)};
    });
    ham_.apply(mp[j + 1], mh[j + 1], nb);
  }
  // xbar and H xbar into member 0 (each element reads all members before it is written)
  if (last > 0) {
    dev_.upload(d_alpha, alpha.data(), alpha.size() * sizeof(c64));
    C* x0 = mp[0];
    C* h0 = mh[0];
    const Members<C> s = set;
    const c64* al = d_alpha;
    const int top = last;
    parallel_for(dev_, n, [=] __device__(i64 i) {
      const i64 v = i / npw;
      double xr = 0.0, xi = 0.0, hr = 0.0, hi = 0.0;
      for (int m = 0; m <= top; ++m) {
        const c64 c = al[v * kSlots + m];
        const double pr = s.p[m][i].re, pi = s.p[m][i].im, qr = s.h[m][i].re, qi = s.h[m][i].im;
        xr += c.re * pr - c.im * pi;
        xi += c.re * pi + c.im * pr;
        hr += c.re * qr - c.im * qi;
        hi += c.re * qi + c.im * qr;
      }
      x0[i] = C{static_cast<R>(xr), static_cast<R>(xi)};
      h0[i] = C{static_cast<R>(hr), static_cast<R>(hi)};
    });
    // the Rayleigh-Ritz step in the span of the new vectors (bands are no longer orthogonal)
    LDFT_REQUIRE(ritz_general(dev_, real, nks, nb, npw, x_, hx_, t1_, t2_, d_eps_),
                 "RMM-DIIS: the minimised bands lost their rank");
    // the residuals of the Ritz vectors
    double* d_norm = ar.alloc<double>(nvec);
    const C *x = x_, *hx = hx_;
    const double* eps = d_eps_;
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 g) {
      const i64 e = v * npw + g;
      const double re = static_cast<double>(hx[e].re) - eps[v] * x[e].re;
      const double im = static_cast<double>(hx[e].im) - eps[v] * x[e].im;
      return re * re + im * im;
    }, d_norm);
    std::vector<double> norms(nvec);
    dev_.download(norms.data(), d_norm, nvec * sizeof(double));
    double rmax = 0.0;
    for (i64 v = 0; v < nvec; ++v) rmax = std::max(rmax, wt[v] * std::sqrt(norms[v]));
    res.max_residual = rmax;
    res.iterations = last;
  }
  res.converged = res.max_residual <= opt.tol;
  dev_.download(eps_.data(), d_eps_, eps_.size() * sizeof(double));
  return res;
}

template EigenResult Lobpcg<float>::solve_rmm(const EigenOptions&);
template EigenResult Lobpcg<double>::solve_rmm(const EigenOptions&);

}  // namespace ldft
