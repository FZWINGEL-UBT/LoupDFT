#include "solvers/lobpcg_mixed.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

namespace {
// H X is recomputed in double precision once the residual is below this fraction of its value at the last
// recomputation (see the header).
constexpr double kRefresh = 1e-2;
// Below this residual (Ha) a solve is at what double precision resolves: the best block is kept, and the
// solve stops after kFloorStall iterations without halving its best residual there.
constexpr double kFloorResidual = 1e-13;
constexpr int kFloorStall = 8;
// tail_rot: coefficients of the new block above this modulus are applied in double precision, in diagonal
// blocks of at most kRotationMaxBlock bands; the rest (at most this large) in single precision, an error of
// 6e-8 kRotationTol per coefficient, below that of the step T itself, which is held in single precision.
constexpr double kRotationTol = 1e-3;
constexpr int kRotationMaxBlock = 32;
// tail_gram = 2: the Gram matrix from c, X_s^H T and T^H T in single precision while the converged bands'
// steps are at most this long (an error of about 1e-7 of the step in the Gram matrix's converged block).
constexpr double kSingleGramStep = 1e-3;
// tail_ortho: the block is orthonormalised by a single-precision correction while the sum of squares of
// R^-1 - 1 over all channels is at most this (entries of at most 1e-3; errors of 6e-11 at most)
constexpr double kNearUnit = 1e-6;
// ... and within this of the unit matrix one Cholesky-QR pass in double precision is enough (an extrapolated
// block: its condition number is then below 1.3, the orthonormality after the pass of the order 1e-16)
constexpr double kOnePass = 1e-2;

// Decide before committing Y: another rank may have lost a direction, and a restart changes the
// sequence of collectives. Count the worst local batch (band-split ranks share the same channels).
int factor_update(Device& dev, c64* gram, int nb, int nks, bool real, c64* inverse, Comm* comm) {
  const int bad = cholesky_inverse(dev, gram, nb, nks, real, inverse);
  return comm ? static_cast<int>(comm->allreduce(static_cast<i64>(bad), Comm::Op::Max)) : bad;
}

// a -= b for small matrices (b in single precision)
void subtract_single(Device& dev, i64 n, c64* a, const c32* b) {
  parallel_for(dev, n, [=] __device__(i64 i) {
    a[i].re -= static_cast<double>(b[i].re);
    a[i].im -= static_cast<double>(b[i].im);
  });
}

// y += t and hy += ht (t, ht in single precision)
void add_single(Device& dev, i64 n, c64* y, c64* hy, const c32* t, const c32* ht) {
  parallel_for(dev, n, [=] __device__(i64 i) {
    y[i].re += static_cast<double>(t[i].re);
    y[i].im += static_cast<double>(t[i].im);
    hy[i].re += static_cast<double>(ht[i].re);
    hy[i].im += static_cast<double>(ht[i].im);
  });
}

// y += t (t in single precision)
void add_single1(Device& dev, i64 n, c64* y, const c32* t) {
  parallel_for(dev, n, [=] __device__(i64 i) {
    y[i].re += static_cast<double>(t[i].re);
    y[i].im += static_cast<double>(t[i].im);
  });
}

// y += t + u (t, u in single precision)
void add_single_pair(Device& dev, i64 n, c64* y, const c32* t, const c32* u) {
  parallel_for(dev, n, [=] __device__(i64 i) {
    y[i].re += static_cast<double>(t[i].re) + static_cast<double>(u[i].re);
    y[i].im += static_cast<double>(t[i].im) + static_cast<double>(u[i].im);
  });
}

// y += t + u and hy += ht + hu (t, u, ht, hu in single precision)
void add_single2(Device& dev, i64 n, c64* y, c64* hy, const c32* t, const c32* ht, const c32* u, const c32* hu) {
  parallel_for(dev, n, [=] __device__(i64 i) {
    y[i].re += static_cast<double>(t[i].re) + static_cast<double>(u[i].re);
    y[i].im += static_cast<double>(t[i].im) + static_cast<double>(u[i].im);
    hy[i].re += static_cast<double>(ht[i].re) + static_cast<double>(hu[i].re);
    hy[i].im += static_cast<double>(ht[i].im) + static_cast<double>(hu[i].im);
  });
}

// The coefficients c [nks][nb x nb] (column-major) of the new block split into c = B + E: B block-diagonal
// on contiguous ranges of bands that hold every entry above tol in modulus (the diagonal, and whole
// rotations inside a degenerate level, whose basis the Rayleigh-Ritz step picks anew each time), E the
// rest, written to e in single precision. range[ks][j] = the first and last band of j's block. Returns the
// widest block, or 0 when an entry above tol is left outside the blocks (the split then is not used).
int split_coefficients(Device& dev, int nks, int nb, const c64* c, double tol, int* range, c32* e) {
  const i64 sg = static_cast<i64>(nb) * nb;
  const double tol2 = tol * tol;
  // the rows of column j's large entries: [lo, hi] including j
  parallel_for(dev, static_cast<i64>(nks) * nb, [=] __device__(i64 idx) {
    const i64 ks = idx / nb;
    const int j = static_cast<int>(idx % nb);
    const c64* col = c + ks * sg + static_cast<i64>(j) * nb;
    int lo = j, hi = j;
    for (int i = 0; i < nb; ++i) {
      const double a = col[i].re * col[i].re + col[i].im * col[i].im;
      if (i != j && a > tol2) {
        lo = i < lo ? i : lo;
        hi = i > hi ? i : hi;
      }
    }
    range[2 * idx] = lo;
    range[2 * idx + 1] = hi;
  });
  // blocks: merge the overlapping ranges in band order (one thread per channel), check that every column's
  // range lies in its block, write the blocks' ranges
  int* width = dev.arena().alloc_zero<int>(1);
  parallel_for(dev, nks, [=] __device__(i64 ks) {
    int* r = range + 2 * ks * nb;
    int widest = 0;
    bool ok = true;
    int a = 0;
    while (a < nb) {
      int b = r[2 * a + 1];
      int j = a + 1;
      for (; j < nb && j <= b; ++j) b = r[2 * j + 1] > b ? r[2 * j + 1] : b;
      for (int k = a; k < j; ++k) ok = ok && r[2 * k] >= a;
      for (int k = a; k < j; ++k) {
        r[2 * k] = a;
        r[2 * k + 1] = j - 1;
      }
      widest = j - a > widest ? j - a : widest;
      a = j;
    }
    atomicMax(width, ok ? widest : 1 << 30);
  });
  int w = 0;
  dev.download(&w, width, sizeof(int));
  if (w >= (1 << 30)) return 0;
  parallel_for(dev, static_cast<i64>(nks) * sg, [=] __device__(i64 idx) {
    const i64 ks = idx / sg;
    const int j = static_cast<int>((idx % sg) / nb), i = static_cast<int>((idx % sg) % nb);
    const int* r = range + 2 * (ks * nb + j);
    const c64 v = c[idx];
    e[idx] = i >= r[0] && i <= r[1] ? c32{0.0f, 0.0f} : c32{static_cast<float>(v.re), static_cast<float>(v.im)};
  });
  return w;
}

// out[ks][j] = sum over i in j's block of a[ks][i] c[ks][j][i] (columns of npw complex numbers; real: 2 npw
// reals and the real parts of c), in double precision
void block_combine(Device& dev, bool real, int nks, int nb, int npw, const c64* a, const c64* c, const int* range,
                   c64* out) {
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  if (real) {
    const i64 len = 2 * static_cast<i64>(npw);
    const double* ar = reinterpret_cast<const double*>(a);
    double* o = reinterpret_cast<double*>(out);
    parallel_for(dev, nks * nb * len, [=] __device__(i64 idx) {
      const i64 ks = idx / (nb * len), rem = idx % (nb * len), g = rem % len;
      const int j = static_cast<int>(rem / len);
      const int* r = range + 2 * (ks * nb + j);
      const c64* cj = c + ks * sg + static_cast<i64>(j) * nb;
      const double* ak = ar + ks * 2 * sx + g;
      double s = 0.0;
      for (int i = r[0]; i <= r[1]; ++i) s += ak[i * len] * cj[i].re;
      o[ks * 2 * sx + j * len + g] = s;
    });
  } else {
    parallel_for(dev, nks * sx, [=] __device__(i64 idx) {
      const i64 ks = idx / sx, rem = idx % sx, g = rem % npw;
      const int j = static_cast<int>(rem / npw);
      const int* r = range + 2 * (ks * nb + j);
      const c64* cj = c + ks * sg + static_cast<i64>(j) * nb;
      const c64* ak = a + ks * sx + g;
      double sr = 0.0, si = 0.0;
      for (int i = r[0]; i <= r[1]; ++i) {
        const c64 x = ak[static_cast<i64>(i) * npw], y = cj[i];
        sr += x.re * y.re - x.im * y.im;
        si += x.re * y.im + x.im * y.re;
      }
      out[ks * sx + static_cast<i64>(j) * npw + g] = c64{sr, si};
    });
  }
}

// the largest of the first m diagonal elements of nks matrices of order nb (single precision, >= 0)
double max_leading_diagonal(Device& dev, int nb, int nks, int m, const c32* g) {
  const i64 sg = static_cast<i64>(nb) * nb;
  int* out = dev.arena().alloc_zero<int>(1);
  parallel_for(dev, static_cast<i64>(nks) * m, [=] __device__(i64 idx) {
    const i64 ks = idx / m;
    const int j = static_cast<int>(idx % m);
    const float v = g[ks * sg + static_cast<i64>(j) * nb + j].re;
    atomicMax(out, __float_as_int(v == v ? (v > 0.0f ? v : 0.0f) : 3.0e38f));  // NaN counts as long
  });
  int w = 0;
  dev.download(&w, out, sizeof(int));
  float v = 0.0f;
  static_assert(sizeof(float) == sizeof(int), "float and int differ in size");
  std::memcpy(&v, &w, sizeof v);
  return v;
}

// gram = c^H c + c^H F + F^H c + T^H T for nks matrices of order nb, F (cross) and T^H T (tt) in single
// precision; fd and tmp are work matrices
void assemble_gram(Device& dev, int nb, int nks, const c64* c, const c32* cross, const c32* tt, c64* fd, c64* tmp,
                   c64* gram) {
  const i64 sg = static_cast<i64>(nb) * nb, small = nks * sg;
  const c64 one{1, 0}, zero{0, 0};
  parallel_for(dev, small, [=] __device__(i64 i) {
    fd[i] = c64{static_cast<double>(cross[i].re), static_cast<double>(cross[i].im)};
    gram[i] = c64{static_cast<double>(tt[i].re), static_cast<double>(tt[i].im)};
  });
  gemm_batched(dev, 'C', 'N', nb, nb, nb, one, c, nb, sg, fd, nb, sg, zero, tmp, nb, sg, nks);
  gemm_batched(dev, 'C', 'N', nb, nb, nb, one, c, nb, sg, c, nb, sg, one, gram, nb, sg, nks);
  parallel_for(dev, small, [=] __device__(i64 idx) {
    const i64 ks = idx / sg;
    const int col = static_cast<int>((idx % sg) / nb), row = static_cast<int>((idx % sg) % nb);
    const c64 a = tmp[idx], b = tmp[ks * sg + static_cast<i64>(row) * nb + col];
    gram[idx].re += a.re + b.re;
    gram[idx].im += a.im - b.im;
  });
}

// the lower left block of nks Hermitian matrices of order nb (rows nlead .. nb - 1, columns 0 .. nlead - 1)
// from the upper right one
void mirror_lower_left(Device& dev, int nb, int nks, int nlead, c64* gram) {
  const int nrest = nb - nlead;
  const i64 sg = static_cast<i64>(nb) * nb, block = static_cast<i64>(nrest) * nlead;
  parallel_for(dev, nks * block, [=] __device__(i64 idx) {
    const i64 ks = idx / block;
    const int col = static_cast<int>((idx % block) / nrest), row = nlead + static_cast<int>((idx % block) % nrest);
    const c64 u = gram[ks * sg + static_cast<i64>(row) * nb + col];
    gram[ks * sg + static_cast<i64>(col) * nb + row] = c64{u.re, -u.im};
  });
}

// correction = inverse - 1 in single precision for nks matrices of order nb; returns its sum of squares
double minus_unit(Device& dev, int nb, int nks, const c64* inverse, c32* correction) {
  const i64 sg = static_cast<i64>(nb) * nb;
  const auto s = reduce_sum<1>(dev, nks * sg, [=] __device__(i64 i, double* acc) {
    const int col = static_cast<int>((i % sg) / nb), row = static_cast<int>((i % sg) % nb);
    const double re = inverse[i].re - (row == col ? 1.0 : 0.0), im = inverse[i].im;
    correction[i] = c32{static_cast<float>(re), static_cast<float>(im)};
    acc[0] += re * re + im * im;
  });
  return s[0];
}
}  // namespace

LobpcgMixed::LobpcgMixed(Device& dev, Hamiltonian& ham, int nband, WaveBlocks& blocks)
    : dev_(dev), ham_(ham), blocks_(blocks), nb_(nband), nks_(ham.nks()), npw_(ham.basis().npw_pad()) {
  LDFT_REQUIRE(nband > 0, "LOBPCG: nband must be positive");
  for (int ik = 0; ik < ham.basis().nk(); ++ik)
    LDFT_REQUIRE(3 * nband <= ham.basis().ndim(ik),
                 "LOBPCG: " << nband << " bands need at least " << 3 * nband << " plane waves, k-point " << ik
                            << " has " << ham.basis().ndim(ik));
  LDFT_REQUIRE(blocks.elements() >= static_cast<i64>(nks_) * nb_ * npw_, "LOBPCG: work blocks are too small");
  assign(0);
  d_eps_ = dev.arena().alloc_zero<double>(static_cast<i64>(nks_) * nb_);
  eps_.assign(static_cast<std::size_t>(nks_) * nb_, 0.0);
  v_prev_ = dev.arena().alloc_zero<double>(static_cast<i64>(ham.nspin()) * ham.basis().nfft());
  vtau_prev_ = dev.arena().alloc_zero<double>(static_cast<i64>(ham.nspin()) * ham.basis().nfft());
  if (ham.has_overlap()) {
    const i64 n = static_cast<i64>(nks_) * nb_ * npw_;
    sx_ = dev.arena().alloc_zero<c64>(n);
    t3_ = dev.arena().alloc_zero<c64>(n);
    c32** extra[4] = {&sw_, &sp_, &tsp_, &sxs_};
    for (c32** e : extra) *e = dev.arena().alloc_zero<c32>(n);
  }
}

void LobpcgMixed::assign(int xblock) {
  // four double-precision blocks; nine single-precision blocks, two to a shared block
  const i64 n = static_cast<i64>(nks_) * nb_ * npw_;
  void* rest[WaveBlocks::kCount - 1];
  int r = 0;
  for (int i = 0; i < WaveBlocks::kCount; ++i)
    if (i != xblock) rest[r++] = blocks_.block(i);
  x_ = static_cast<c64*>(blocks_.block(xblock));
  hx_ = static_cast<c64*>(rest[0]);
  t1_ = static_cast<c64*>(rest[1]);
  t2_ = static_cast<c64*>(rest[2]);
  w_ = static_cast<c32*>(rest[3]);
  hw_ = w_ + n;
  p_ = static_cast<c32*>(rest[4]);
  hp_ = p_ + n;
  tp_ = static_cast<c32*>(rest[5]);
  thp_ = tp_ + n;
  xs_ = static_cast<c32*>(rest[6]);
  hxs_ = xs_ + n;
  rs_ = static_cast<c32*>(rest[7]);
  need_ortho_ = true;
  hx_valid_ = false;
}

bool LobpcgMixed::orthonormalize_near(bool real) {
  // R^H R = X^H X; X' = X R^-1 = X + X (R^-1 - 1), the second term formed in single precision: with R^-1 - 1
  // of 1e-6 (a block orthonormalised in single precision) an error of 1e-13. With an overlap: R^H R = X^H S X
  // with S X made here in double precision, and S X transformed alike.
  ScopedTimer timer(dev_, "orthonormalise near the unit (double Gram, single correction)");
  const int nb = nb_, npw = npw_, nks = nks_;
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb, n = nks * sx;
  const c64 one{1, 0}, zero{0, 0};
  const c32 one_s{1, 0}, zero_s{0, 0};
  const bool ov = sx_ != nullptr;
  ArenaScope scope(dev_.arena());
  c64* gram = dev_.arena().alloc<c64>(nks * sg);
  c64* inverse = dev_.arena().alloc<c64>(nks * sg);
  c32* correction = dev_.arena().alloc<c32>(nks * sg);
  if (ov) ham_.apply_s(x_, sx_, nb);
  wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one, x_, npw, sx, ov ? sx_ : x_, npw, sx, zero, gram, nb, sg, nks);
  if (cholesky_inverse(dev_, gram, nb, nks, real, inverse) != 0) return false;
  const double dev2 = minus_unit(dev_, nb, nks, inverse, correction);
  if (!(dev2 <= kOnePass)) return false;
  if (dev2 > kNearUnit) {
    // X' = X R^-1 (and S X' = S X R^-1) in double precision
    wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, x_, npw, sx, inverse, nb, sg, zero, t1_, npw, sx, nks);
    std::swap(x_, t1_);
    if (ov) {
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, sx_, npw, sx, inverse, nb, sg, zero, t3_, npw, sx, nks);
      std::swap(sx_, t3_);
    }
    return true;
  }
  convert_complex(dev_, x_, xs_, n);
  wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, xs_, npw, sx, correction, nb, sg, zero_s, w_, npw, sx, nks);
  if (ov) {
    convert_complex(dev_, sx_, sxs_, n);
    wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, sxs_, npw, sx, correction, nb, sg, zero_s, hw_, npw, sx, nks);
    add_single(dev_, n, x_, sx_, w_, hw_);
  } else {
    add_single1(dev_, n, x_, w_);
  }
  return true;
}

void LobpcgMixed::randomize(unsigned seed) {
  random_start(dev_, ham_.basis(), nks_, nb_, seed, x_, -1, kslice_);
  need_ortho_ = true;
  hx_valid_ = false;
}

// The new block from the Gram matrix of the new vectors themselves (astra's Si216 review, 29 Nov 2026):
// Y = X (c_x - X_s^H T) + T in double precision, where the single-precision X_s^H T removes most of what
// T (orthogonal to X only to single precision) has along X; it steers the direction, while the
// normalisation comes from Y^H Y, one tall double-precision product instead of X^H T and T^H T. With R the
// Cholesky factor of Y^H Y, X' = Y R^-1: when R^-1 is within 1e-5 of the unit matrix (sum of squares below
// 1e-10, the usual case near convergence) as Y + Y_s (R^-1 - 1) in single precision (error 1e-12 of the
// unit length at most, and gone with the next step's normalisation), otherwise by two double products.
// The conjugate directions stay T and H T (tp_, thp_). With an overlap: c = c_x - (S X)_s^H T, S Y = S X c +
// S T alongside, the Gram matrix Y^H S Y always from the tall product.
int LobpcgMixed::direct_update(bool real, c64* cx, c32* cross, c64* gram, c64* inverse, c32* correction,
                              int nconv, bool& used_single_gram, Comm* comm) {
  ScopedTimer timer(dev_, "tail: direct Gram and update");
  const int nb = nb_, npw = npw_, nks = nks_;
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  const i64 n = nks * sx, small = nks * sg;
  const c64 one{1, 0}, zero{0, 0};
  const c32 one_s{1, 0}, zero_s{0, 0};
  const bool ov = sx_ != nullptr;
  wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one_s, ov ? sxs_ : xs_, npw, sx, tp_, npw, sx, zero_s, cross, nb, sg,
            nks);
  subtract_single(dev_, small, cx, cross);
  bool split = false;
  if (tail_rot_) {
    // c = B + E: X B and H X B in double precision by blocks, X_s E and H X_s E in single (tail_rot); S X
    // alike (S P is free here and takes S X_s E)
    ScopedTimer t(dev_, "tail: direct, X c and H X c by blocks and a single-precision rest");
    ArenaScope scope(dev_.arena());
    int* range = dev_.arena().alloc<int>(2 * nks * static_cast<i64>(nb));
    c32* e = dev_.arena().alloc<c32>(small);
    const int width = split_coefficients(dev_, nks, nb, cx, kRotationTol, range, e);
    if (width > 0 && width <= kRotationMaxBlock) {
      split = true;
      block_combine(dev_, real, nks, nb, npw, x_, cx, range, t1_);
      block_combine(dev_, real, nks, nb, npw, hx_, cx, range, t2_);
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, xs_, npw, sx, e, nb, sg, zero_s, w_, npw, sx, nks);
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, hxs_, npw, sx, e, nb, sg, zero_s, hw_, npw, sx, nks);
      add_single2(dev_, n, t1_, t2_, tp_, thp_, w_, hw_);
      if (ov) {
        block_combine(dev_, real, nks, nb, npw, sx_, cx, range, t3_);
        wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, sxs_, npw, sx, e, nb, sg, zero_s, sp_, npw, sx, nks);
        add_single_pair(dev_, n, t3_, tsp_, sp_);
      }
    }
  }
  if (!split) {
    {
      ScopedTimer t(dev_, "tail: direct, X c and H X c (double GEMM)");
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, x_, npw, sx, cx, nb, sg, zero, t1_, npw, sx, nks);
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, hx_, npw, sx, cx, nb, sg, zero, t2_, npw, sx, nks);
      if (ov) wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, sx_, npw, sx, cx, nb, sg, zero, t3_, npw, sx, nks);
    }
    add_single(dev_, n, t1_, t2_, tp_, thp_);
    if (ov) add_single1(dev_, n, t3_, tsp_);
  }
  bool assembled = false;
  if (tail_gram_ == 2 && !ov) {
    // Y = X c + T with c = c_x - X_s^H T: Y^H Y = c^H c + c^H F + F^H c + T^H T, F = X^H T taken as the
    // single-precision X_s^H T (cross) and T^H T in single precision, X^H X = 1 assumed (solve restores it
    // at the end). The errors, about 1e-7 of the steps, enter a column with its own step: this holds for
    // the bands that must converge (nconv) while their steps are below kSingleGramStep. The columns of the
    // others come exactly from Y^H Y_rest, a product nb - nconv wide: their steps stay large, and errors of
    // 1e-7 of those, left in the block's orthogonality, kept the converged bands' residuals from falling
    // (a fixed-potential solve of triclinic SiO with two such bands went to residuals of 1 at 1e-10 asked).
    ScopedTimer t(dev_, "tail: direct, Gram from c and single-precision T^H T");
    ArenaScope scope(dev_.arena());
    const int nlead = std::max(1, std::min(nconv, nb)), nrest = nb - nlead;
    c32* tt = dev_.arena().alloc<c32>(small);
    c64* fd = dev_.arena().alloc<c64>(small);
    c64* tmp = dev_.arena().alloc<c64>(small);
    wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one_s, tp_, npw, sx, tp_, npw, sx, zero_s, tt, nb, sg, nks);
    const double step2 = max_leading_diagonal(dev_, nb, nks, nlead, tt);
    if (step2 <= kSingleGramStep * kSingleGramStep) {
      assembled = true;
      assemble_gram(dev_, nb, nks, cx, cross, tt, fd, tmp, gram);
      if (nrest > 0) {
        wave_gemm(dev_, real, 'C', 'N', nb, nrest, npw, one, t1_, npw, sx, t1_ + static_cast<i64>(nlead) * npw, npw, sx,
                  zero, gram + static_cast<i64>(nlead) * nb, nb, sg, nks);
        mirror_lower_left(dev_, nb, nks, nlead, gram);
      }
    }
  }
  if (!assembled) {
    ScopedTimer t(dev_, "tail: direct, Gram (double GEMM)");
    wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one, t1_, npw, sx, ov ? t3_ : t1_, npw, sx, zero, gram, nb, sg, nks);
  }
  double dev2 = 0.0;
  {
    ScopedTimer t(dev_, "tail: direct, Cholesky and inverse");
    const int bad = factor_update(dev_, gram, nb, nks, real, inverse, comm);
    if (bad) return bad;
    used_single_gram |= assembled;
    dev2 = minus_unit(dev_, nb, nks, inverse, correction);
  }
  LDFT_REQUIRE(std::isfinite(dev2), "LOBPCG: the updated block's normalisation is not finite");
  if (dev2 > 1e-10) {
    // far from the unit matrix: X' = Y R^-1 in double precision (the old X and H X are no longer needed)
    ScopedTimer t(dev_, "tail: direct, far from the unit matrix (double GEMM)");
    wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, t1_, npw, sx, inverse, nb, sg, zero, x_, npw, sx, nks);
    wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, t2_, npw, sx, inverse, nb, sg, zero, hx_, npw, sx, nks);
    if (ov) wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, t3_, npw, sx, inverse, nb, sg, zero, sx_, npw, sx, nks);
    return 0;
  }
  // X' = Y + Y_s (R^-1 - 1): the W blocks (and S W) are free and take the single-precision products
  convert_complex(dev_, t1_, xs_, n);
  convert_complex(dev_, t2_, hxs_, n);
  wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, xs_, npw, sx, correction, nb, sg, zero_s, w_, npw, sx, nks);
  wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, hxs_, npw, sx, correction, nb, sg, zero_s, hw_, npw, sx, nks);
  add_single(dev_, n, t1_, t2_, w_, hw_);
  std::swap(x_, t1_);
  std::swap(hx_, t2_);
  if (ov) {
    convert_complex(dev_, t3_, sxs_, n);
    wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, sxs_, npw, sx, correction, nb, sg, zero_s, sw_, npw, sx, nks);
    add_single1(dev_, n, t3_, sw_);
    std::swap(sx_, t3_);
  }
  return 0;
}

// X' = X R^-1 and H X' = H X R^-1 with R^H R = X^H X in double precision, the products as in
// orthonormalize_near: after updates whose Gram matrices were assembled from single-precision terms
// (tail_gram = 2), each leaving errors of up to 1e-10 in X^H X
int LobpcgMixed::restore_orthonormality(bool real, Comm* comm) {
  ScopedTimer timer(dev_, "tail: restore orthonormality (double Gram)");
  const int nb = nb_, npw = npw_, nks = nks_;
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb, n = nks * sx;
  const c64 one{1, 0}, zero{0, 0};
  const c32 one_s{1, 0}, zero_s{0, 0};
  ArenaScope scope(dev_.arena());
  c64* gram = dev_.arena().alloc<c64>(nks * sg);
  c64* inverse = dev_.arena().alloc<c64>(nks * sg);
  c32* correction = dev_.arena().alloc<c32>(nks * sg);
  wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one, x_, npw, sx, x_, npw, sx, zero, gram, nb, sg, nks);
  const int bad = factor_update(dev_, gram, nb, nks, real, inverse, comm);
  if (bad) return bad;
  const double dev2 = minus_unit(dev_, nb, nks, inverse, correction);
  LDFT_REQUIRE(std::isfinite(dev2), "LOBPCG: the block's normalisation is not finite");
  if (!(dev2 <= kNearUnit)) {
    wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, x_, npw, sx, inverse, nb, sg, zero, t1_, npw, sx, nks);
    wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, hx_, npw, sx, inverse, nb, sg, zero, t2_, npw, sx, nks);
    std::swap(x_, t1_);
    std::swap(hx_, t2_);
    return 0;
  }
  convert_complex(dev_, x_, xs_, n);
  convert_complex(dev_, hx_, hxs_, n);
  wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, xs_, npw, sx, correction, nb, sg, zero_s, w_, npw, sx, nks);
  wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, hxs_, npw, sx, correction, nb, sg, zero_s, hw_, npw, sx, nks);
  add_single(dev_, n, x_, hx_, w_, hw_);
  return 0;
}

// With an overlap, at the end of a solve: X' = X R^-1, H X' = H X R^-1 and S X' = S X R^-1 with R^H R = X^H S X
// and S X made here, all in double precision. The updates carry S T in single precision, and X^H S X drifts
// from the unit matrix by as much: ultrasoft Au2 ended its SCF at 1e-9 to 1.2e-7, its density built from those
// bands as if they were orthonormal (1 Dec 2026; double precision 5e-15).
int LobpcgMixed::restore_s_orthonormality(bool real, Comm* comm) {
  ScopedTimer timer(dev_, "tail: restore S-orthonormality (double)");
  const int nb = nb_, npw = npw_, nks = nks_;
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  const c64 one{1, 0}, zero{0, 0};
  ArenaScope scope(dev_.arena());
  c64* gram = dev_.arena().alloc<c64>(nks * sg);
  c64* inverse = dev_.arena().alloc<c64>(nks * sg);
  ham_.apply_s(x_, sx_, nb);
  wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one, x_, npw, sx, sx_, npw, sx, zero, gram, nb, sg, nks);
  const int bad = factor_update(dev_, gram, nb, nks, real, inverse, comm);
  if (bad) return bad;
  wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, x_, npw, sx, inverse, nb, sg, zero, t1_, npw, sx, nks);
  wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, hx_, npw, sx, inverse, nb, sg, zero, t2_, npw, sx, nks);
  wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, sx_, npw, sx, inverse, nb, sg, zero, t3_, npw, sx, nks);
  std::swap(x_, t1_);
  std::swap(hx_, t2_);
  std::swap(sx_, t3_);
  return 0;
}

// Retry once from the last accepted X, not the singular trial block. The ordinary FP64 solver starts
// with (S-)orthonormalisation, a fresh H X and no P. Even with no iterations left (final restoration)
// it computes the Ritz values and residual anew. It borrows all ten blocks, invalidating our H X.
EigenResult LobpcgMixed::restart_double(const EigenOptions& opt, int completed, int bad) {
  ScopedTimer timer(dev_, "tail: rank loss, restart in double precision");
  hx_valid_ = false;
  need_ortho_ = true;
  Lobpcg<double> solver(dev_, ham_, nb_, blocks_);
  const auto bytes = static_cast<std::size_t>(nks_) * nb_ * npw_ * sizeof(c64);
  if (solver.psi() != x_) dev_.copy(solver.psi(), x_, bytes);
  EigenOptions remaining = opt;
  remaining.max_iter -= completed;
  remaining.rmm = 0;
  EigenResult res = solver.solve(remaining);
  ++refreshes_;
  res.iterations += completed;

  // A second breakdown must not turn into a converged zero vector, even in an unweighted buffer band.
  if (sx_) ham_.apply_s(solver.psi(), sx_, nb_);
  const double err = orthonormality_error(dev_, solver.psi(), nks_, nb_, npw_, ham_.basis().gamma_half(), sx_);
  const auto& norms = solver.residual_norms();
  LDFT_REQUIRE(err < 1e-9 && std::all_of(norms.begin(), norms.end(), [](double v) { return std::isfinite(v); }),
               "LOBPCG: rank loss in " << bad << " channels after " << completed
                                       << " iterations; invalid double restart (orthonormality error " << err << ")");
  // The result is already in one of our shared blocks. Rebind the mixed workspace around it.
  int dst = 0;
  while (blocks_.block(dst) != solver.psi()) ++dst;
  assign(dst);
  eps_ = solver.eigenvalues();
  return res;
}

void LobpcgMixed::adopt(const c32* src) {
  // convert into a block that does not hold the source, then hand out the remaining blocks
  const i64 n = static_cast<i64>(nks_) * nb_ * npw_;
  int dst = 0;
  while (blocks_.block(dst) == static_cast<const void*>(src)) ++dst;
  convert_complex(dev_, src, static_cast<c64*>(blocks_.block(dst)), n);
  assign(dst);
}

EigenResult LobpcgMixed::solve(const EigenOptions& opt) {
  const int nb = nb_, nks = nks_, npw = npw_, nk = ham_.basis().nk();
  const bool real = ham_.basis().gamma_half();  // real functions on the half sphere: real block algebra
  const int nconv = opt.nconv > 0 ? std::min(opt.nconv, nb) : nb;
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  const i64 nvec = static_cast<i64>(nks) * nb, n = nvec * npw;
  const double* kin = ham_.basis().d_kin();
  const c64 one{1, 0}, zero{0, 0};
  const c32 one_s{1, 0}, zero_s{0, 0}, minus_s{-1, 0};
  EigenResult res;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  const auto scratch = ar.mark();
  double* d_norm = ar.alloc<double>(nvec);
  double* d_ekin = ar.alloc_zero<double>(nvec);
  const double eta = opt.precond_eta;
  const double* av = eta > 0.0 && ham_.veff() ? ham_.field_means() : nullptr;
  const bool ov = sx_ != nullptr;
  LDFT_REQUIRE(ov == ham_.has_overlap(), "LOBPCG: the overlap operator was set after the solver was built");
  double* d_rq = ar.alloc<double>(2 * nvec);
  const int mmax = 3 * nb, mvmax = 2 * nb;
  c64* g = ar.alloc<c64>(static_cast<i64>(nks) * mmax * mmax);
  double* d_w = ar.alloc<double>(static_cast<i64>(nks) * mmax);
  c64* cx = ar.alloc<c64>(nks * sg);     // coefficients of X in the new block
  c64* f = ar.alloc<c64>(nks * sg);      // X^H (V c_v)
  c64* gram = ar.alloc<c64>(nks * sg);   // Gram matrix of the new block, then its Cholesky factor
  c64* tmp = ar.alloc<c64>(nks * sg);
  c64* dinv = ar.alloc<c64>(nks * sg);   // R^-1 - 1
  c32* dinv_s = ar.alloc<c32>(nks * sg);
  c32* cs = ar.alloc<c32>(nks * sg);     // X^H P in single precision
  c32* bs = ar.alloc<c32>(static_cast<i64>(nks) * nb * mvmax);     // R^H V
  c32* kv = ar.alloc<c32>(static_cast<i64>(nks) * mvmax * mvmax);  // V^H H V
  c32* cv = ar.alloc<c32>(static_cast<i64>(nks) * mvmax * nb);     // coefficients of V
  double* eps = d_eps_;
  double* d_alive = ar.alloc<double>(2 * nvec);  // columns of W, then of P, that the orthonormalisation kept
  std::vector<double> norms(nvec);
  refreshes_ = 0;
  // the bands searched along in an iteration (EigenOptions::shrink): sel[nks][na], ascending per channel
  i32* d_sel = ar.alloc<i32>(nvec);
  std::vector<i32> selected;

  // with an overlap, S X is exact (and X S-orthonormal with it) right after this
  bool sx_exact = false;
  auto s_orthonormalize = [&] {
    if (tail_ortho_ && orthonormalize_near(real)) return;
    if (ov) {
      ham_.apply_s(x_, sx_, nb);
      orthonormalize_s(dev_, x_, sx_, nks, nb, npw, real);
    } else {
      orthonormalize(dev_, x_, nks, nb, npw, real);
    }
  };
  if (need_ortho_) {
    s_orthonormalize();
    need_ortho_ = false;
    hx_valid_ = false;
    sx_exact = true;
  }
  const i64 nv = static_cast<i64>(ham_.nspin()) * ham_.basis().nfft();
  const double* veff = ham_.local_field();
  const double* vtau = ham_.vtau();
  double* v_prev = v_prev_;
  double* vtau_prev = vtau_prev_;
  LDFT_REQUIRE(veff != nullptr, "LOBPCG: no potential set");

  // H X in double precision (full) or by the change of the local potential (single precision), then a
  // Rayleigh-Ritz rotation within the block
  auto refresh = [&](bool full) {
    if (full) {
      // S X recomputed as well: the updates carried S T in single precision, and X^H S X has drifted from
      // the unit matrix by as much
      if (ov && !sx_exact) s_orthonormalize();
      sx_exact = false;
      if (opt.single_refresh && !ov) {
        // (both parts round alike: on Si2 the local one alone left the eigenvalue sum 4e-7 Ha off, the
        // non-local one alone 2e-7, the whole 5e-7)
        ScopedTimer timer(dev_, "tail: H X in single precision");
        convert_complex(dev_, x_, xs_, n);
        ham_.apply(xs_, w_, nb);
        c64* hx = hx_;
        const c32* hw = w_;
        parallel_for(dev_, n, [=] __device__(i64 i) {
          hx[i] = c64{static_cast<double>(hw[i].re), static_cast<double>(hw[i].im)};
        });
      } else {
        ham_.apply(x_, hx_, nb);
      }
      ++refreshes_;
    } else {
      ArenaScope inner(dev_.arena());
      double* dv = dev_.arena().alloc<double>(nv);
      parallel_for(dev_, nv, [=] __device__(i64 i) { dv[i] = veff[i] - v_prev[i]; });
      double* dt = nullptr;
      if (vtau) {
        dt = dev_.arena().alloc<double>(nv);
        parallel_for(dev_, nv, [=] __device__(i64 i) { dt[i] = vtau[i] - vtau_prev[i]; });
      }
      convert_complex(dev_, x_, xs_, n);
      ham_.apply_potential(xs_, w_, nb, dv, dt);
      c64* hx = hx_;
      const c32* d = w_;
      parallel_for(dev_, n, [=] __device__(i64 i) {
        hx[i].re += static_cast<double>(d[i].re);
        hx[i].im += static_cast<double>(d[i].im);
      });
    }
    dev_.copy(v_prev, veff, static_cast<std::size_t>(nv) * sizeof(double));
    if (vtau) dev_.copy(vtau_prev, vtau, static_cast<std::size_t>(nv) * sizeof(double));
    prev_tau_ = vtau != nullptr;
    hx_valid_ = true;
    wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one, x_, npw, sx, hx_, npw, sx, zero, cx, nb, sg, nks);
    // Element (i, j) = x_i^H (H x)_j carries the error of (H x)_j. The empty bands at the top are never
    // converged, take large steps and so collect the largest inconsistency in their H x (measured on Si2:
    // 1e-6 in total three iterations after an exact H X, ten times less without the conjugate block). The
    // eigensolver reads the upper triangle, i < j: take those elements from the lower one,
    // conj(x_j^H (H x)_i), which uses the H x of the lower band. Without this, runs that update H X by the
    // potential difference stall at eigen-residuals of 1e-8 to 1e-7 (38 of 64 tight-tolerance tests failed).
    parallel_for(dev_, nks * sg, [=] __device__(i64 idx) {
      const i64 ks = idx / sg;
      const int col = static_cast<int>((idx % sg) / nb), row = static_cast<int>((idx % sg) % nb);
      if (row < col) {
        const c64 low = cx[ks * sg + static_cast<i64>(row) * nb + col];
        cx[idx] = c64{low.re, -low.im};
      }
    });
    heev_batched(dev_, cx, nb, d_eps_, nks, real);
    bool split = false;
    if (tail_rot_ >= 2) {
      // near convergence the eigenvectors are the unit matrix up to rotations inside degenerate levels and
      // small entries: those in double precision by blocks, the rest in single (as in direct_update)
      ScopedTimer timer(dev_, "tail: rotate X, H X by blocks and a single-precision rest");
      ArenaScope inner(dev_.arena());
      int* range = dev_.arena().alloc<int>(2 * nvec);
      c32* e = dev_.arena().alloc<c32>(nks * sg);
      const int width = split_coefficients(dev_, nks, nb, cx, kRotationTol, range, e);
      if (width > 0 && width <= kRotationMaxBlock) {
        split = true;
        convert_complex(dev_, x_, xs_, n);
        convert_complex(dev_, hx_, hxs_, n);
        block_combine(dev_, real, nks, nb, npw, x_, cx, range, t1_);
        block_combine(dev_, real, nks, nb, npw, hx_, cx, range, t2_);
        wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, xs_, npw, sx, e, nb, sg, zero_s, w_, npw, sx, nks);
        wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, hxs_, npw, sx, e, nb, sg, zero_s, hw_, npw, sx, nks);
        add_single(dev_, n, t1_, t2_, w_, hw_);
        if (ov) {
          // S X alike; S W is free here
          convert_complex(dev_, sx_, sxs_, n);
          block_combine(dev_, real, nks, nb, npw, sx_, cx, range, t3_);
          wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, sxs_, npw, sx, e, nb, sg, zero_s, sw_, npw, sx, nks);
          add_single1(dev_, n, t3_, sw_);
        }
      }
    }
    if (!split) {
      ScopedTimer timer(dev_, "tail: rotate X, H X (double GEMM)");
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, x_, npw, sx, cx, nb, sg, zero, t1_, npw, sx, nks);
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, hx_, npw, sx, cx, nb, sg, zero, t2_, npw, sx, nks);
      if (ov) wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, sx_, npw, sx, cx, nb, sg, zero, t3_, npw, sx, nks);
    }
    std::swap(x_, t1_);
    std::swap(hx_, t2_);
    if (ov) std::swap(sx_, t3_);
  };
  // only the local potential may have changed since H X was made, and nothing else is in the Hamiltonian
  // (with an overlap the D_ij change as well)
  const bool by_difference = hx_valid_ && !ov && ham_.hubbard() == nullptr && prev_tau_ == ham_.has_tau() &&
                             (!ham_.has_tau() || ham_.tau_paired());
  refresh(!by_difference);
  bool have_p = false, fresh = !by_difference;
  bool assembled = false;  // tail_gram = 2: an update took its Gram matrix from single-precision terms
  double r_ref = by_difference ? r_full_ : 0.0;
  double r_last = 0.0, r_best = 1e300;  // the residual of the iteration before, the smallest so far
  // the best block at the rounding floor (see the loop): taken lazily, restored when the solve ends worse
  c64 *snap_x = nullptr, *snap_hx = nullptr, *snap_sx = nullptr;
  double* snap_eps = nullptr;
  const std::size_t snap_bytes = static_cast<std::size_t>(n) * sizeof(c64) * (ov ? 3 : 2) + nvec * sizeof(double) + 4096;
  double r_snap = 1e300, r_floor_best = 1e300;
  int floor_stall = 0;
  int bad = 0;

  for (int it = 0;;) {
    c64 *x = x_, *hx = hx_;
    const c64* sxv = ov ? sx_ : x_;
    c32 *rs = rs_, *w = w_;
    // Rayleigh quotients and residuals H x - eps S x in double precision; the residual is kept in single
    reduce_rows_k<2>(dev_, nvec, npw, [=] __device__(i64 v, i64 gg, double* acc) {
      const c64 a = x[v * npw + gg], b = hx[v * npw + gg], s = sxv[v * npw + gg];
      acc[0] += a.re * b.re + a.im * b.im;
      acc[1] += a.re * s.re + a.im * s.im;
    }, d_rq);
    parallel_for(dev_, nvec, [=] __device__(i64 v) { eps[v] = d_rq[2 * v + 1] > 0.0 ? d_rq[2 * v] / d_rq[2 * v + 1] : 0.0; });
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 gg) {
      const i64 i = v * npw + gg;
      const double re = hx[i].re - eps[v] * sxv[i].re, im = hx[i].im - eps[v] * sxv[i].im;
      rs[i] = c32{static_cast<float>(re), static_cast<float>(im)};
      return re * re + im * im;
    }, d_norm);
    dev_.download(norms.data(), d_norm, nvec * sizeof(double));
    double rmax = 0.0;
    if (opt.weights) {
      for (i64 v = 0; v < nvec; ++v) rmax = std::max(rmax, (*opt.weights)[v] * std::sqrt(norms[v]));
    } else {
      for (int ks = 0; ks < nks; ++ks)
        for (int b = 0; b < nconv; ++b) rmax = std::max(rmax, std::sqrt(norms[static_cast<std::size_t>(ks) * nb + b]));
    }
    if (opt.comm) rmax = opt.comm->allreduce(rmax, Comm::Op::Max);  // (several GPUs: the group's)
    if (!fresh && rmax < kRefresh * r_ref) {
      // the residual is now small against the steps taken since H X was last computed: recompute it
      refresh(true);
      fresh = true;
      continue;
    }
    if (fresh) {
      r_ref = rmax;
      fresh = false;
    }
    res.max_residual = rmax;
    res.iterations = it;
    if (rmax <= opt.tol) {
      res.converged = true;
      break;
    }
    // At the rounding floor (a tolerance below what double precision resolves): keep the best block seen,
    // and stop once the residual has stopped falling. Triclinic SiO, 12 bands, 1e-15 asked: the residual
    // sat at 2e-15 for a hundred iterations, then one step lost the lowest band (residual 1.2, eigenvalue
    // +1.9 Ha for -0.76) and the solve returned that block (10 Dec 2026). The snapshot is taken only here,
    // and only when the arena has room: ordinary tolerances never reach it.
    if (rmax < kFloorResidual) {
      if (!snap_x && ar.capacity() - ar.used() > snap_bytes + (64u << 20)) {
        snap_x = ar.alloc<c64>(n);
        snap_hx = ar.alloc<c64>(n);
        if (ov) snap_sx = ar.alloc<c64>(n);
        snap_eps = ar.alloc<double>(nvec);
      }
      if (rmax < 0.5 * r_floor_best) {
        r_floor_best = rmax;
        floor_stall = 0;
      } else {
        ++floor_stall;
      }
      if (snap_x && rmax < r_snap) {
        r_snap = rmax;
        dev_.copy(snap_x, x_, static_cast<std::size_t>(n) * sizeof(c64));
        dev_.copy(snap_hx, hx_, static_cast<std::size_t>(n) * sizeof(c64));
        if (ov) dev_.copy(snap_sx, sx_, static_cast<std::size_t>(n) * sizeof(c64));
        dev_.copy(snap_eps, d_eps_, static_cast<std::size_t>(nvec) * sizeof(double));
      }
      if (floor_stall >= kFloorStall) break;
    }
    if (it >= opt.max_iter) break;
    // A residual that turns up by half after the second iteration has reached what this precision resolves
    // (or a search space gone bad): further iterations made it worse every time it was seen. The caller
    // gets the residual it has and decides. With an overlap the residual is not monotone, and the rule is
    // ten times the smallest (as in Lobpcg::solve).
    if (it >= 2 && (ov ? rmax > 10.0 * r_best : rmax > 1.5 * r_last)) break;
    r_last = rmax;
    r_best = std::min(r_best, rmax);

    // the search block: all bands, or those with something to gain (select_search_bands)
    const int na = select_search_bands(opt, norms, nks, nb, nconv, selected);
    if (na < nb) dev_.upload(d_sel, selected.data(), selected.size() * sizeof(i32));
    const i32* sel = na < nb ? d_sel : nullptr;
    const i64 nsearch = static_cast<i64>(nks) * na, sa = static_cast<i64>(na) * npw, nw = nsearch * npw;
    const i64 sga = static_cast<i64>(nb) * na;

    // W: preconditioned residuals of the searched bands, columns normalised (as in Lobpcg::solve)
    if (!av) reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 gg) {
      const int ik = static_cast<int>((v / nb) % nk);
      const double t = kin[static_cast<i64>(ik) * npw + gg];
      const double re = x[v * npw + gg].re, im = x[v * npw + gg].im;
      return t < 1e29 ? t * (re * re + im * im) : 0.0;
    }, d_ekin);
    parallel_for(dev_, nw, [=] __device__(i64 i) {
      const i64 col = i / npw, ks = col / na;
      const i64 v = ks * nb + (sel ? sel[col] : col % na);
      const int gg = static_cast<int>(i % npw);
      const int ik = static_cast<int>(ks % nk);
      const double ek = d_ekin[v] > 1e-12 ? d_ekin[v] : 1.0;
      const double xk = kin[static_cast<i64>(ik) * npw + gg] / (1.5 * ek);
      const double pp = 27.0 + xk * (18.0 + xk * (12.0 + 8.0 * xk));
      double pre = xk < 1e20 ? pp / (pp + 16.0 * xk * xk * xk * xk) : 0.0;
      if (av) {
        const i64 spin = ks / nk;
        const double t = kin[static_cast<i64>(ik) * npw + gg];
        const double d = t * (1.0 + av[2 * spin + 1]) + av[2 * spin] - eps[v];
        pre = t < 1e29 ? 1.0 / (eta + 0.5 * (d + hypot(d, eta))) : 0.0;
      }
      const double nrm = d_norm[v] > 0.0 ? 1.0 / sqrt(d_norm[v]) : 0.0;
      w[i] = rs[v * npw + gg] * static_cast<float>(pre * nrm);
    });
    if (have_p && sel) {
      // the conjugate directions of the searched bands, packed like W (the last step holds all bands')
      const c32 *p = p_, *hp = hp_, *sp = sp_;
      c32 *tp = tp_, *thp = thp_, *tsp = tsp_;
      parallel_for(dev_, nw, [=] __device__(i64 i) {
        const i64 col = i / npw;
        const i64 src = ((col / na) * nb + sel[col]) * npw + i % npw;
        tp[i] = p[src];
        thp[i] = hp[src];
        if (sp) tsp[i] = sp[src];
      });
      std::swap(p_, tp_);
      std::swap(hp_, thp_);
      if (ov) std::swap(sp_, tsp_);
    }
    // single-precision copies of X, H X (and S X) for the projections
    convert_complex(dev_, x_, xs_, n);
    convert_complex(dev_, hx_, hxs_, n);
    if (ov) convert_complex(dev_, sx_, sxs_, n);
    project_out(dev_, xs_, nb, w_, na, nks, npw, real, ov ? sxs_ : nullptr);
    project_out(dev_, xs_, nb, w_, na, nks, npw, real, ov ? sxs_ : nullptr);
    reduce_rows(dev_, nsearch, npw, [=] __device__(i64 v, i64 gg) {
      const double re = w[v * npw + gg].re, im = w[v * npw + gg].im;
      return re * re + im * im;
    }, d_norm);
    parallel_for(dev_, nw, [=] __device__(i64 i) {
      const double n2 = d_norm[i / npw];
      w[i] = w[i] * static_cast<float>(n2 > 0.0 ? 1.0 / sqrt(n2) : 0.0);
    });
    ham_.apply(w_, hw_, na);
    if (ov) ham_.apply_s(w_, sw_, na);
    if (have_p) {
      // P <- P - X (X^H P), H P <- H P - H X (X^H P); with an overlap X^H S P, and S P alike
      ScopedTimer timer(dev_, "project out (GEMM, single)");
      wave_gemm(dev_, real, 'C', 'N', nb, na, npw, one_s, ov ? sxs_ : xs_, npw, sx, p_, npw, sa, zero_s, cs, nb, sga, nks);
      wave_gemm(dev_, real, 'N', 'N', npw, na, nb, minus_s, xs_, npw, sx, cs, nb, sga, one_s, p_, npw, sa, nks);
      wave_gemm(dev_, real, 'N', 'N', npw, na, nb, minus_s, hxs_, npw, sx, cs, nb, sga, one_s, hp_, npw, sa, nks);
      if (ov) wave_gemm(dev_, real, 'N', 'N', npw, na, nb, minus_s, sxs_, npw, sx, cs, nb, sga, one_s, sp_, npw, sa, nks);
    }
    // the search vectors orthonormal in the small problem (set_tail_metric), else as tall blocks (always with
    // an overlap: S-orthonormal)
    const int mv = have_p ? 2 * na : na, m = nb + mv;
    ArenaScope metric_scope(ar);
    c32* wu = tail_metric_ && !ov ? ar.alloc<c32>(static_cast<i64>(nks) * mv * mv) : nullptr;
    const bool white = wu && mixed_search_metric(dev_, real, nks, na, npw, have_p, w_, p_, wu, d_alive);
    if (!white)
      orthonormalize_search_blocks(dev_, w_, hw_, p_, hp_, nks, na, npw, have_p, tp_, d_alive, d_alive + nsearch, real,
                                   ov ? sw_ : nullptr, ov ? sp_ : nullptr);

    // Rayleigh-Ritz in span[X, V], V = [W, P]. With V~ = V - X (X^H V), exactly orthogonal to X, the matrix
    // is [[theta, R^H V], [., V^H H V]] up to second order in the small X^H V.
    const i64 sm = static_cast<i64>(m) * m, sv = static_cast<i64>(mv) * mv, sb = static_cast<i64>(nb) * mv;
    const i64 scv = static_cast<i64>(mv) * nb;
    {
      ScopedTimer timer(dev_, "tail: Rayleigh-Ritz blocks (single GEMM)");
      wave_gemm(dev_, real, 'C', 'N', nb, na, npw, one_s, rs_, npw, sx, w_, npw, sa, zero_s, bs, nb, sb, nks);
      wave_gemm(dev_, real, 'C', 'N', na, na, npw, one_s, w_, npw, sa, hw_, npw, sa, zero_s, kv, mv, sv, nks);
      if (have_p) {
        wave_gemm(dev_, real, 'C', 'N', nb, na, npw, one_s, rs_, npw, sx, p_, npw, sa, zero_s, bs + sga, nb, sb, nks);
        wave_gemm(dev_, real, 'C', 'N', na, na, npw, one_s, w_, npw, sa, hp_, npw, sa, zero_s,
                     kv + static_cast<i64>(na) * mv, mv, sv, nks);
        wave_gemm(dev_, real, 'C', 'N', na, na, npw, one_s, p_, npw, sa, hp_, npw, sa, zero_s,
                     kv + static_cast<i64>(na) * mv + na, mv, sv, nks);
      }
    }
    parallel_for(dev_, static_cast<i64>(nks) * sm, [=] __device__(i64 idx) {
      const i64 ks = idx / sm;
      const int col = static_cast<int>((idx % sm) / m), row = static_cast<int>((idx % sm) % m);
      c64 val{0.0, 0.0};
      if (col < nb) {
        if (row == col) val.re = eps[ks * nb + col];
      } else {
        const int j = col - nb;
        if (row < nb) {
          const c32 b = bs[ks * sb + static_cast<i64>(j) * nb + row];
          val = c64{static_cast<double>(b.re), static_cast<double>(b.im)};
        } else if (row - nb <= j) {
          const c32 k = kv[ks * sv + static_cast<i64>(j) * mv + (row - nb)];
          val = c64{static_cast<double>(k.re), static_cast<double>(k.im)};
          // a column the orthonormalisation removed is zero: keep its (decoupled) Ritz value out of the way
          if (row - nb == j && d_alive[(j / na) * nsearch + ks * na + j % na] < 0.5) val = c64{kDeadColumnEnergy, 0.0};
        }
      }
      g[idx] = val;
    });
    if (white) mixed_whiten_ritz(dev_, real, nks, nb, mv, g, wu);
    heev_lowest(dev_, g, m, d_w, nks, real, nb, tail_eig_);  // only the lowest nb pairs are used below
    parallel_for(dev_, nks * sg, [=] __device__(i64 idx) {
      const i64 ks = idx / sg;
      const int col = static_cast<int>((idx % sg) / nb), row = static_cast<int>((idx % sg) % nb);
      cx[idx] = g[ks * sm + static_cast<i64>(col) * m + row];
    });
    parallel_for(dev_, nks * scv, [=] __device__(i64 idx) {
      const i64 ks = idx / scv;
      const int col = static_cast<int>((idx % scv) / mv), row = static_cast<int>((idx % scv) % mv);
      const c64 v = g[ks * sm + static_cast<i64>(col) * m + nb + row];
      cv[idx] = c32{static_cast<float>(v.re), static_cast<float>(v.im)};
    });
    if (white) mixed_unwhiten_coefficients(dev_, real, nks, nb, mv, cv, wu);

    // the step V c_v and H V c_v in single precision: the next conjugate directions
    {
      ScopedTimer timer(dev_, "tail: step (single GEMM)");
      // W c_w can stay on its column owners until P c_p has been added. All images are complete
      // before direct_update or the double Gram products read them.
      const int next_k = have_p ? na : 0;
      wave_rotate_term(dev_, real, npw, nb, na, one_s, w_, cv, mv, scv, zero_s, tp_, nks, next_k);
      wave_rotate_term(dev_, real, npw, nb, na, one_s, hw_, cv, mv, scv, zero_s, thp_, nks, next_k);
      if (have_p) {
        wave_rotate_term(dev_, real, npw, nb, na, one_s, p_, cv + na, mv, scv, one_s, tp_, nks, 0);
        wave_rotate_term(dev_, real, npw, nb, na, one_s, hp_, cv + na, mv, scv, one_s, thp_, nks, 0);
      }
      if (ov) {
        wave_rotate_term(dev_, real, npw, nb, na, one_s, sw_, cv, mv, scv, zero_s, tsp_, nks, next_k);
        if (have_p) wave_rotate_term(dev_, real, npw, nb, na, one_s, sp_, cv + na, mv, scv, one_s, tsp_, nks, 0);
      }
    }
    if (tail_gram_ >= 1 || ov) {
      bad = direct_update(real, cx, cs, gram, dinv, dinv_s, nconv, assembled, opt.comm);
      if (bad) break;
      std::swap(p_, tp_);
      std::swap(hp_, thp_);
      if (ov) std::swap(sp_, tsp_);
      have_p = true;
      ++it;
      continue;
    }
    // Exact orthonormality of the new block X c + T (T = V c_v as stored): with F = X^H T and c = c_x - F,
    // its Gram matrix is c^H c + c^H F + F^H c + T^H T.
    {
      ScopedTimer timer(dev_, "tail: Gram terms (double GEMM)");
      convert_complex(dev_, tp_, t1_, n);
      wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one, x_, npw, sx, t1_, npw, sx, zero, f, nb, sg, nks);
      wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one, t1_, npw, sx, t1_, npw, sx, zero, gram, nb, sg, nks);
    }
    parallel_for(dev_, nks * sg, [=] __device__(i64 i) { cx[i] = cx[i] - f[i]; });
    gemm_batched(dev_, 'C', 'N', nb, nb, nb, one, cx, nb, sg, f, nb, sg, zero, tmp, nb, sg, nks);
    gemm_batched(dev_, 'C', 'N', nb, nb, nb, one, cx, nb, sg, cx, nb, sg, one, gram, nb, sg, nks);
    parallel_for(dev_, nks * sg, [=] __device__(i64 idx) {
      const i64 ks = idx / sg;
      const int col = static_cast<int>((idx % sg) / nb), row = static_cast<int>((idx % sg) % nb);
      const c64 a = tmp[idx], b = tmp[ks * sg + static_cast<i64>(row) * nb + col];
      gram[idx].re += a.re + b.re;
      gram[idx].im += a.im - b.im;
    });
    {
      ScopedTimer timer(dev_, "tail: Cholesky and triangular solves");
      // the factor R of the Gram matrix (near the unit matrix) and its inverse
      bad = factor_update(dev_, gram, nb, nks, real, dinv, opt.comm);
      if (bad) break;
      // X' = X (c R^-1) + T + T (R^-1 - 1); the last term is tiny and is formed in single precision
      gemm_batched(dev_, 'N', 'N', nb, nb, nb, one, cx, nb, sg, dinv, nb, sg, zero, tmp, nb, sg, nks);
      dev_.copy(cx, tmp, static_cast<std::size_t>(nks) * sg * sizeof(c64));
    }
    parallel_for(dev_, nks * sg, [=] __device__(i64 idx) {
      const int col = static_cast<int>((idx % sg) / nb), row = static_cast<int>((idx % sg) % nb);
      const c64 v = dinv[idx];
      dinv_s[idx] = c32{static_cast<float>(v.re - (row == col ? 1.0 : 0.0)), static_cast<float>(v.im)};
    });
    {
      ScopedTimer timer(dev_, "tail: update X, H X (double GEMM)");
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, x_, npw, sx, cx, nb, sg, zero, t1_, npw, sx, nks);
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, hx_, npw, sx, cx, nb, sg, zero, t2_, npw, sx, nks);
      // the W blocks are free now: they take T (R^-1 - 1) and H T (R^-1 - 1)
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, tp_, npw, sx, dinv_s, nb, sg, zero_s, w_, npw, sx, nks);
      wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, thp_, npw, sx, dinv_s, nb, sg, zero_s, hw_, npw, sx, nks);
      c64 *t1 = t1_, *t2 = t2_;
      const c32 *tp = tp_, *thp = thp_, *tq = w_, *thq = hw_;
      parallel_for(dev_, n, [=] __device__(i64 i) {
        t1[i].re += static_cast<double>(tp[i].re) + static_cast<double>(tq[i].re);
        t1[i].im += static_cast<double>(tp[i].im) + static_cast<double>(tq[i].im);
        t2[i].re += static_cast<double>(thp[i].re) + static_cast<double>(thq[i].re);
        t2[i].im += static_cast<double>(thp[i].im) + static_cast<double>(thq[i].im);
      });
    }
    std::swap(x_, t1_);
    std::swap(hx_, t2_);
    std::swap(p_, tp_);
    std::swap(hp_, thp_);
    have_p = true;
    ++it;
  }
  if (snap_x && !res.converged && res.max_residual > r_snap) {
    dev_.copy(x_, snap_x, static_cast<std::size_t>(n) * sizeof(c64));
    dev_.copy(hx_, snap_hx, static_cast<std::size_t>(n) * sizeof(c64));
    if (ov) dev_.copy(sx_, snap_sx, static_cast<std::size_t>(n) * sizeof(c64));
    dev_.copy(d_eps_, snap_eps, static_cast<std::size_t>(nvec) * sizeof(double));
    res.max_residual = r_snap;
    r_ref = r_snap;
  }
  if (!bad && ov) bad = restore_s_orthonormality(real, opt.comm);
  if (!bad && !ov && tail_gram_ == 2) {
    // The step-size test for assembly was local to each k-point slice.
    if (opt.comm) assembled = opt.comm->any(assembled);
    if (assembled) bad = restore_orthonormality(real, opt.comm);
  }
  if (bad) {
    ar.release(scratch);  // including any floor snapshot; the FP64 solver uses the same arena
    return restart_double(opt, res.iterations, bad);
  }
  r_full_ = r_ref;
  dev_.download(eps_.data(), d_eps_, eps_.size() * sizeof(double));
  return res;
}

}  // namespace ldft
