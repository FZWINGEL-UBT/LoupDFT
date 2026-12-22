// Layer 3: restricted SCF. All matrices here are column-major on the root device.
#include "operators/gto_scf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"

namespace ldft::gto {
namespace {
using Memory = GtoMgpu::Memory;
using RightOp = GtoMgpu::RightOp;

// Orbital-space algebra uses ordinary FP64 (no tensor-core approximation).
void product(Device& dev, char ta, char tb, int m, int n, int k, const double* a, const double* b, double* c,
             double alpha = 1.0, double beta = 0.0) {
  gemm_batched(dev, ta, tb, m, n, k, alpha, a, ta == 'N' ? m : k, 0, b, tb == 'N' ? k : n, 0, beta, c, m, 0, 1);
}

// Two extra square products and a short series of n x n by n x occ
// products: prefer the library for tiny, heavily occupied or slow-FP64 cases.
// LOUPDFT_GTO_RECYCLE=0: dense; 1: also try on slow FP64; 2: also report decisions.
int recycle_mode(const Device& dev, int n, int occ) {
  if (n < 256 || 5LL * occ > n || dev.gemm_emulation_mode()) return 0;
  if (const char* e = std::getenv("LOUPDFT_GTO_RECYCLE")) return std::atoi(e);
  return dev.fp64_ratio() > 0 && dev.fp64_ratio() <= 4;
}

std::size_t workspace(int n, int occ, int history, bool exchange, bool xc, bool recycle) {
  LDFT_REQUIRE(occ > 0 && occ <= n && history > 0, "gto: invalid occupied count or DIIS history");
  const i64 matrices = 6 + 2 * exchange + 2 * xc + recycle;
  const i64 doubles = matrices * n * n + 5LL * n * occ + n + 9;
  return ScfDiis::bytes(n, history) + doubles * sizeof(double) + (matrices + 8) * 256;
}

// The two occupied factors include sqrt(2), so A = overlap / 2 is
// nearly orthogonal after the precision switch. Form A (A^T A)^(-1/2)
// by the binomial series about I (Higham, Functions of Matrices, ch. 4).
// The quadratic multiplier is positive for every real eigenvalue: the
// trial preserves the polar factor, including reflections. Accept only
// after checking its actual orthogonality; keep the original for SVD.
void occupied_rotation(Device& dev, int m, double* overlap, double* rotation, double* gram, double* poly) {
  const i64 mm = i64(m) * m;
  product(dev, 'T', 'N', m, m, m, overlap, overlap, gram, 0.25);
  parallel_for(dev, m, [=] __device__(i64 i) { gram[i * (m + 1)] -= 1.0; });
  product(dev, 'N', 'N', m, m, m, gram, gram, poly);
  parallel_for(dev, mm, [=] __device__(i64 i) {
    poly[i] = double(i % (m + 1) == 0) - 0.5 * gram[i] + 0.375 * poly[i];
  });
  product(dev, 'N', 'N', m, m, m, overlap, poly, rotation, 0.5);
  product(dev, 'T', 'N', m, m, m, rotation, rotation, gram);
  reduce_rows_tiled_k<1>(dev, 1, mm, [=] __device__(i64, i64 i, double* a) {
    const double r = gram[i] - double(i % (m + 1) == 0);
    a[0] += r * r;
  }, poly);
  double error;
  dev.download(&error, poly, sizeof(error));
  if (!(error < 1e-26)) dense_solver::polar_real(dev, overlap, m, rotation);
}

void align(Device& dev, i64 no, const double* cr, double* dx, double* plus) {
  parallel_for(dev, no, [=] __device__(i64 i) {
    plus[i] = dx[i] + cr[i];
    dx[i] -= cr[i];
  });
}

void midpoint(Device& dev, i64 no, const double* cr, const double* dx, double* mid) {
  parallel_for(dev, no, [=] __device__(i64 i) { mid[i] = cr[i] + 0.5 * dx[i]; });
}

// S = U^T U is fixed for the entire solve. Form X = U^-1 once (not S^-1).
// Use the same triangle of S as the generalized solver.
void orthogonalizer(Device& dev, int n, const double* overlap, double* x, double* cond) {
  parallel_for(dev, i64(n) * n, [=] __device__(i64 i) { x[i] = overlap[i % n * n + i / n]; });
  const int info = dense_solver::potrf_real(dev, x, n);
  LDFT_REQUIRE(info == 0, "gto scf: overlap factorization failed: " << info);
  dense_solver::trtri_real(dev, x, n);
  parallel_for(dev, i64(n) * n, [=] __device__(i64 i) {
    if (i % n > i / n) x[i] = 0.0;
  });
  if (cond) {
    // Upper bound on cond_2(S): ||S||_F ||U^-1||_F^2. Keep it on device.
    reduce_rows_tiled_k<2>(dev, 1, i64(n) * n, [=] __device__(i64, i64 i, double* a) {
      a[0] += overlap[i] * overlap[i];
      a[1] += x[i] * x[i];
    }, cond);
  }
}

void symmetrize(Device& dev, int n, const double* f, double* a) {
  parallel_for(dev, i64(n) * n, [=] __device__(i64 i) { a[i] = 0.5 * (f[i] + f[i % n * n + i / n]); });
}

void assemble(Device& dev, int n, bool update, double hybrid, const double* h, const double* dm, const double* j,
              const double* k, const double* kr, const double* v, const double* vr, double* f, double* energy) {
  // J may alias f. Fold the two-electron trace into Fock assembly before overwriting it.
  // Each element has one writer; use D^T so asymmetric exchange is handled exactly.
  reduce_rows_tiled_k<1>(dev, 1, i64(n) * n, [=] __device__(i64, i64 i, double* a) {
    const double exchange = k ? k[i] + (update ? kr[i] : 0.0) : 0.0;
    const double jk = j[i] - 0.5 * hybrid * exchange;
    const double xc = v ? v[i] + (update ? vr[i] : 0.0) : 0.0;
    a[0] += dm[i % n * n + i / n] * (h[i] + 0.5 * jk);
    f[i] = h[i] + (jk + xc);
  }, energy);
}

constexpr int kBlock = 128;
__global__ void residual_max(const double* values, i64 n, double* partial) {
  __shared__ double buf[kBlock];
  const int t = threadIdx.x;
  double mx = 0.0;
  for (i64 i = blockIdx.x * kBlock + t; i < n; i += gridDim.x * kBlock) {
    const double v = fabs(values[i]);
    mx = isfinite(v) ? fmax(mx, v) : INFINITY;
  }
  buf[t] = mx;
  __syncthreads();
  for (int step = kBlock / 2; step; step /= 2) {
    if (t < step) buf[t] = fmax(buf[t], buf[t + step]);
    __syncthreads();
  }
  if (!t) partial[blockIdx.x] = buf[0];
}
}  // namespace

void GtoScf::Operators::set_single(bool on) const {
  if (group) return group->set_exchange_single(on);
  df->set_exchange_single(on);
  if (grid) grid->set_single(on);
  if (snk) snk->set_single(on);
}

void GtoScf::Operators::set_xc_mode(int mode) const {
  if (group) group->set_xc_mode(mode);
  else if (grid) grid->set_mode(mode);
}

void GtoScf::Operators::exchange(const double* x, int m, Mode mode, double* k, bool tf32) const {
  if (group) {
    if (mode == Reference) {
      group->set_exchange_right(x, m, Memory::Root);
      group->exchange_right(x, 1, RightOp::Reference, k, Memory::Root);
    } else if (mode == Increment) {
      group->exchange_right(x, 1, RightOp::ScfDelta, k, Memory::Root);
    } else {
      group->exchange(x, x, m, k, Memory::Root, tf32);
    }
  } else if (mode == Reference) {
    df->exchange_reference(x, m, k);
  } else if (mode == Increment) {
    df->exchange_delta(x, k);
  } else {
    df->device().zero(k, i64(df->nao()) * df->nao() * sizeof(double));
    if (mode == Single) df->exchange_single(x, x, m, k, tf32);
    else df->exchange(x, x, m, k);
  }
}

bool GtoScf::fits(Operators fit, int nocc, int history, bool exchange, bool xc) {
  const auto& dev = fit.group ? fit.group->root_device() : fit.df->device();
  const int n = fit.group ? fit.group->nao() : fit.df->nao();
  std::size_t free = 0, total = 0;
  LDFT_CUDA(gpuMemGetInfo(&free, &total));
  return workspace(n, nocc, history, exchange, xc, recycle_mode(dev, n, nocc)) <= free;
}

GtoScf::GtoScf(Operators fit, int nocc, int history, GtoXc xc, double hybrid, bool cosx, double enuc,
               Thresholds thresholds, const double* h, const double* s)
    : fit_(fit), dev_(fit.group ? fit.group->root_device() : fit.df->device()),
      n_(fit.group ? fit.group->nao() : fit.df->nao()), occ_(nocc), nn_(i64(n_) * n_), no_(i64(n_) * occ_),
      xc_(xc), hybrid_(hybrid), enuc_(enuc), cosx_(cosx), thresholds_(thresholds),
      recycle_(recycle_mode(dev_, n_, occ_)),
      storage_(workspace(n_, occ_, history, hybrid != 0, xc.kind >= 0, recycle_)), diis_(dev_, storage_, n_, history) {
  storage_.set_stream(dev_.stream());
  h_ = storage_.alloc<double>(nn_);
  s_ = storage_.alloc<double>(nn_);
  c_ = storage_.alloc<double>(nn_);
  eps_ = storage_.alloc<double>(n_);
  f_ = storage_.alloc<double>(nn_);
  scratch_ = storage_.alloc<double>(nn_);
  orth_ = storage_.alloc<double>(nn_);
  k_ = hybrid_ ? storage_.alloc<double>(nn_) : nullptr;
  kref_ = hybrid_ ? storage_.alloc<double>(nn_) : nullptr;
  v_ = xc.kind >= 0 ? storage_.alloc<double>(nn_) : nullptr;
  vref_ = xc.kind >= 0 ? storage_.alloc<double>(nn_) : nullptr;
  x_ = storage_.alloc<double>(no_);
  sx_ = storage_.alloc<double>(no_);
  xref_ = storage_.alloc<double>(no_);
  delta_ = storage_.alloc<double>(no_);
  sum_ = storage_.alloc<double>(no_);
  xc_energy_ = storage_.alloc_zero<double>(2);
  metrics_ = storage_.alloc<double>(7);
  residual_ = std::numeric_limits<double>::infinity();  // the guess always needs a full solve
  dev_.upload(metrics_, &residual_, sizeof(residual_));
  dev_.upload(h_, h, nn_ * sizeof(double));
  dev_.upload(s_, s, nn_ * sizeof(double));
  if (recycle_) basis_ = storage_.alloc<double>(nn_);
  orthogonalizer(dev_, n_, s_, orth_, recycle_ ? metrics_ + 5 : nullptr);
}

void GtoScf::guess(const double* initial, int columns, bool single) {
  LDFT_REQUIRE(columns >= 0 && columns <= n_, "gto: invalid guess density rank");
  // The initial density can have more columns than the occupied space.
  if (columns) dev_.upload(c_, initial, i64(n_) * columns * sizeof(double));
  else dev_.zero(c_, n_ * sizeof(double));
  // Only the guess and loose-grid predictors may use tensor products.
  // Limit their number so a difficult solve cannot stall at TF32 precision.
  // The grid switch rebuilds F and resets DIIS before any convergence test.
  if (single && !cosx_ && hybrid_ != 0 && thresholds_.grid >= 1e-2 && thresholds_.single <= 1e-4) {
    const char* tc = std::getenv("LOUPDFT_GTO_SCF_TF32");
    const bool fast_fp64 = dev_.fp64_ratio() > 0 && dev_.fp64_ratio() <= 4;
    if (tc ? std::atoi(tc) != 0 : n_ >= 512 && fast_fp64) predictor_steps_ = 9;
  }
  fock(c_, std::max(1, columns), single ? Single : Full, true);
  // The K reference isn't live until the precision switch. Retain the
  // guess Fock here for one coarse predictor, not as a DIIS sample.
  if (predictor_steps_ > 0 && recycle_ && columns > 0) {
    startup_ = Startup::Guess;
    dev_.copy(kref_, f_, nn_ * sizeof(double));
  }
  diagonalize(occ_);
  account_exchange();
  // Prefer Vref: the damped predictor can still need Kref.
  j_buffer_ = vref_ ? vref_ : (startup_ == Startup::Guess ? nullptr : kref_);
}

void GtoScf::fock(const double* x, int columns, Mode mode, bool coarse) {
  const int n = n_, m = columns;
  const bool update = mode == Increment, reference = mode == Reference;
  double *f = f_, *v = v_, *k = k_, *dx = delta_, *plus = sum_;
  const double* cr = xref_;
  product(dev_, 'N', 'T', n, n, m, x, x, scratch_);
  // The DF Coulomb contraction is always FP64 and independent of the XC
  // grid. A switch re-evaluates this density before advancing the orbitals.
  // Return the buffer before Kref or Vref is written, never borrowing it
  // again while incremental updates are possible.
  if (reference) {
    if (reuse_j_) dev_.copy(f, j_buffer_, nn_ * sizeof(double));
    j_buffer_ = nullptr;
  }
  double* j = j_buffer_ ? j_buffer_ : f;
  bool deferred = false;
  if (!reuse_j_) {
    if (fit_.group) fit_.group->coulomb(scratch_, j, Memory::Root);
    else if (k && !cosx_ && fit_.df->coulomb_defer(scratch_)) deferred = true;  // J on the exchange's bus pass
    else fit_.df->coulomb(scratch_, j);
  }
  if (reference) dev_.copy(xref_, x, no_ * sizeof(double));
  if (update) {
    // One orthogonal alignment for *both* incremental K and XC. No occupied
    // rotation or reference is reconstructed on the host.
    ArenaScope scope(dev_.arena());
    double* overlap = dev_.arena().alloc<double>(i64(m) * m);
    double* rotation = dev_.arena().alloc<double>(i64(m) * m);
    product(dev_, 'N', 'N', n, m, n, s_, cr, sx_);
    product(dev_, 'T', 'N', m, m, n, x, sx_, overlap);
    // Delta and sum are not live yet; each has room for an m x m matrix.
    occupied_rotation(dev_, m, overlap, rotation, dx, plus);
    product(dev_, 'N', 'N', n, m, m, x, rotation, dx);
    align(dev_, no_, cr, dx, plus);
  }
  fit_.set_single(mode == Single || (cosx_ && update));
  if (k) {
    LDFT_CUDA(gpuEventRecord(k_start_.handle, dev_.stream()));
    if (cosx_) {
      if (update) midpoint(dev_, no_, cr, dx, sx_);
      const double* left = update ? dx : x;
      const double* right = update ? sx_ : x;
      if (fit_.group) fit_.group->snk_exchange(left, right, m, k, update, Memory::Root);
      else fit_.snk->exchange(left, right, m, k, update);
      if (update) fit_.set_single(false);
    } else {
      const bool tf32 = coarse && mode == Single && predictor_steps_ > 0;
      if (tf32) --predictor_steps_;
      fit_.exchange(update ? dx : x, m, mode, k, tf32);
    }
    if (deferred) fit_.df->coulomb_take(j);
    if (reference) dev_.copy(kref_, k, nn_ * sizeof(double));
    LDFT_CUDA(gpuEventRecord(k_end_.handle, dev_.stream()));
  }
  if (v) {
    fit_.set_xc_mode(reference ? 1 : update ? 3 : 0);
    const double* left = update ? dx : x;
    const double* right = update ? plus : x;
    if (fit_.group) fit_.group->vxc(xc_, left, right, m, v, xc_energy_);
    else fit_.grid->vxc(xc_, left, right, m, v, nullptr, xc_energy_, fit_.df->scf_exchange_floor(m));
    if (reference) dev_.copy(vref_, v, nn_ * sizeof(double));
  }
  assemble(dev_, n, update, hybrid_, h_, scratch_, j, k, kref_, v, vref_, f, metrics_ + 4);
}

void GtoScf::account_exchange() {
  if (!k_) return;
  float ms = 0;
  LDFT_CUDA(gpuEventElapsedTime(&ms, k_start_.handle, k_end_.handle));
  k_time_ += ms * 1e-3;
}

void GtoScf::evaluate(Mode mode, bool coarse, double* metrics) {
  if (!coarse || mode != Single) startup_ = Startup::None;
  const int n = n_, m = occ_;
  const double* c = c_;
  double* x = x_;
  parallel_for(dev_, no_, [=] __device__(i64 i) { x[i] = 1.4142135623730951 * c[i]; });
  fock(x, m, mode, coarse);
  // F D S - S D F, D = 2 Co Co^T. Keep F and F^T distinct. Reuse S Co for a level shift.
  product(dev_, 'N', 'N', n, m, n, s_, c, sx_);
  product(dev_, 'N', 'N', n, m, n, f_, c, x);
  product(dev_, 'N', 'T', n, n, m, x, sx_, scratch_, 2.0);
  product(dev_, 'T', 'N', n, m, n, f_, c, x);
  product(dev_, 'N', 'T', n, n, m, sx_, x, scratch_, -2.0, 1.0);
  const int blocks = std::min<i64>(Device::kReduceBlocks, (nn_ + kBlock - 1) / kBlock);
  residual_max<<<blocks, kBlock, 0, dev_.stream()>>>(scratch_, nn_, dev_.reduce_buf());
  residual_max<<<1, kBlock, 0, dev_.stream()>>>(dev_.reduce_buf(), blocks, metrics_ + 1);
  LDFT_CUDA(gpuGetLastError());
  const double* en = xc_energy_;
  double* values = metrics_;
  const auto tol = thresholds_;
  const double enuc = enuc_;
  parallel_for(dev_, 1, [=] __device__(i64) {
    const double energy = values[4] + en[0] + enuc, residual = values[1];
    const bool grid = coarse && residual < tol.grid;
    const bool to_double = mode == Single && residual < tol.single && (!coarse || grid);
    const bool converged = mode != Single && !coarse && fabs(energy - values[0]) < tol.energy && residual < tol.residual;
    values[0] = energy;
    values[2] = en[1];
    values[3] = grid + 2 * to_double + 4 * converged;
  });
  dev_.download(metrics, values, 4 * sizeof(double));
  residual_ = metrics[1];
  reuse_j_ = j_buffer_ && (static_cast<int>(metrics[3]) & 3);
  account_exchange();
}

void GtoScf::advance(bool restart, bool extrapolate, double damping, double shift) {
  canonical_ = false;
  reuse_j_ = false;
  diis_.mix(f_, scratch_, restart, extrapolate, damping);
  if (shift > 0.0) {
    double* f = f_;
    const double* s = s_;
    parallel_for(dev_, nn_, [=] __device__(i64 i) { f[i] += shift * s[i]; });
    product(dev_, 'N', 'T', n_, n_, occ_, sx_, sx_, f, -shift, 1.0);
  }
  // With only one DIIS sample a full step can greatly amplify charge
  // oscillations. Limit that first large coarse step only; explicit
  // convergence aids, grid changes and the actual history take precedence.
  const auto stage = std::exchange(startup_, Startup::None);
  const bool large = !restart && extrapolate && damping == 0 && shift == 0 && residual_ >= recycle_below_;
  const bool limit = stage == Startup::Guess && large;
  const bool refresh = stage == Startup::Damped && large && residual_ < 2 * recycle_below_;
  const double step = limit ? 0.125 : 1.0;
  if (limit) {
    double* f = f_;
    const double* guess = kref_;
    parallel_for(dev_, nn_, [=] __device__(i64 i) { f[i] = guess[i] + step * (f[i] - guess[i]); });
  }
  diagonalize(occ_, step, refresh);
  if (limit && accepted_) startup_ = Startup::Damped;
}

// Work in an orthonormal frame Q, but test the result against the
// *current* orthogonalized Fock F. f_ stays available for dense fallback.
const double* GtoScf::recycled_occupied(bool refresh) {
  const int n = n_, m = occ_;
  const i64 mm = i64(m) * m;
  double *f = f_, *h = scratch_, *ab = x_, *hz = sx_, *work = delta_, *gram = sum_;
  parallel_for(dev_, nn_, [=] __device__(i64 i) {
    if (i % n > i / n) f[i] = f[i % n * n + i / n];
  });
  if (refresh) {
    // At most once after a successful damped start, rotate the occupied
    // and low virtual columns by Rayleigh-Ritz (Saad, Numerical Methods
    // for Large Eigenvalue Problems, §4.3). This only preconditions the
    // graph iteration below: retain the entire orthogonal complement.
    const int b = std::min(n / 2, 4 * m);
    product(dev_, 'N', 'N', n, b, n, f, basis_, scratch_);
    product(dev_, 'T', 'N', b, b, n, basis_, scratch_, c_);
    dense_solver::syevd_real(dev_, c_, b, eps_);
    product(dev_, 'N', 'N', n, b, b, basis_, c_, scratch_);
    dev_.copy(basis_, scratch_, i64(n) * b * sizeof(double));
    if (recycle_ == 2) std::fprintf(stderr, "GTO SCF recycle: rotate %d of %d\n", b, n);
  }
  product(dev_, 'N', 'N', n, n, n, f, basis_, scratch_);
  product(dev_, 'T', 'N', n, n, n, basis_, scratch_, c_);
  symmetrize(dev_, n, c_, h);

  // Invariant graph Z = [I; T] for H = Q^T F Q = [A B^T; B D].
  // B + D T - T (A + B^T T) = 0 (Makarov, Schmitz & Seelmann,
  // https://arxiv.org/abs/1307.6439, §2.1). Block Jacobi with diagonal
  // denominators; the floor only conditions the iteration, not the Fock.
  const int v = n - m;
  const i64 d0 = i64(m) * (n + 1);
  const double tol = std::min(1e-11, 1e-3 * thresholds_.residual);
  const double *cond = metrics_ + 5, *q = basis_;
  double *inv = c_, *norms = eps_;  // eigenvalues not needed until finish()
  // Save [A; B] and seed Q Z with Q_occ. Reuse B's slot for T; the
  // occupied diagonal stays intact while the denominators are read.
  parallel_for(dev_, no_, [=] __device__(i64 i) {
    const i64 a = i % n, j = i / n;
    ab[i] = h[i];
    hz[i] = q[i];
    if (!i) {
      norms[4] = h[d0] - h[d0 - n - 1];
      norms[5] = sqrt(cond[0]) * cond[1];
    }
    if (a >= m) {
      inv[i] = 1.0 / fmax(1e-3, h[a * (n + 1)] - h[j * (n + 1)]);
      h[i] = -ab[i] * inv[i];
    }
  });

  // One checkpoint, not a sync per sweep. Estimate contraction over three
  // updates to budget the remaining skinny products. Neither the estimate
  // nor the diagonal gap here can qualify a solution for acceptance.
  ++attempts_;
  int steps = 4, polar_steps = 3;
  for (int step = 0; step < steps; ++step) {
    // h = [A B^T; T D]. Replace only A by -(A + B^T T), then
    // [T D] times the first m columns gives D T - T (A + B^T T).
    // All blocks have stride n; the first GEMM writes neither input.
    gemm_batched(dev_, 'N', 'N', m, m, v, -1.0, h + no_, n, 0, h + m, n, 0, -1.0, h, n, 0, 1);
    gemm_batched(dev_, 'N', 'N', v, m, n, 1.0, h + m, n, 0, h, n, 0, 0.0, work + m, n, 0, 1);
    if (step != 0 && step != 3) {
      parallel_for(dev_, no_, [=] __device__(i64 i) {
        if (i % n < m) h[i] = ab[i];
        else h[i] -= (ab[i] + work[i]) * inv[i];
      });
      continue;
    }
    reduce_rows_tiled_k<2>(dev_, 1, no_, [=] __device__(i64, i64 i, double* a) {
      if (i % n < m) {
        h[i] = ab[i];
      } else {
        const double r = ab[i] + work[i];
        h[i] -= r * inv[i];
        a[0] += r * r;
        a[1] += h[i] * h[i];
      }
    }, norms + (step == 0 ? 0 : 2));
    if (step == 0) continue;

    double sample[6];
    dev_.download(sample, norms, sizeof(sample));
    const double r1 = std::sqrt(sample[0]), r4 = std::sqrt(sample[2]), gap = sample[4];
    const double target = 0.1 * gap * tol;
    const bool overlap = sample[5] < 1e10;
    const char* reject = !overlap ? "overlap"
                         : !std::isfinite(r1 + r4 + sample[1] + sample[3] + gap) ? "nonfinite"
                         : gap <= 1e-3 ? "frontier"
                         : r4 > target && r4 >= r1 ? "stalled"
                         : nullptr;
    if (reject) {
      // Refresh Q now. Back off on stalled SCF; S is fixed, so never retry bad overlap.
      recycle_below_ = overlap ? 0.5 * residual_ : 0.0;
      if (recycle_ == 2)
        std::fprintf(stderr, "GTO SCF recycle: %s scf=%.3g diag_gap=%.3g graph=%.3g->%.3g cond=%.3g\n",
                     reject, residual_, gap, r1, r4, sample[5]);
      return nullptr;
    }
    if (r4 > target) {
      // r4 precedes update four. Leave margin for the slowest mode taking over.
      const double rate = std::max(0.02, 1.15 * std::cbrt(r4 / r1));
      for (double r = r4 * rate; r > target && steps < 20; r *= rate) ++steps;
    }
    // Before mapping by Q, ||Z^T Z - I||_2 <= ||T||_F^2. The polar
    // iteration squares small defects; remeasure in the original frame.
    polar_steps = sample[3] < 5e-4 ? 2 : sample[3] < 0.025 ? 3 : 4;
  }

  // Back to the original orthonormal frame. Newton-Schulz polar steps
  // avoid a factorization/synchronization; verify orthogonality below.
  gemm_batched(dev_, 'N', 'N', n, m, v, 1.0, q + no_, n, 0, h + m, n, 0, 1.0, hz, n, 0, 1);
  double* z = hz;
  hz = ab;
  for (int step = 0; step < polar_steps; ++step) {
    product(dev_, 'T', 'N', m, m, n, z, z, gram);
    parallel_for(dev_, mm, [=] __device__(i64 i) {
      gram[i] = (i % (m + 1) == 0 ? 1.5 : 0.0) - 0.5 * gram[i];
    });
    product(dev_, 'N', 'N', n, m, m, z, gram, hz);
    std::swap(z, hz);
  }
  double* e = c_;
  product(dev_, 'T', 'N', m, m, n, z, z, gram);
  product(dev_, 'N', 'N', n, m, n, f, z, hz);
  product(dev_, 'T', 'N', m, m, n, z, hz, e);
  product(dev_, 'N', 'N', n, m, m, z, e, hz, -1.0, 1.0);

  // Interlacing: lambda_{m+1}(F) >= lambda_min(D). Bound both M = D
  // and M = -E from below, with frontier diagonal b and trial gap g.
  // P_ii = 1 + max(M_ii - b, 0)/g. Write M = b I + g(P-I) + R.
  // If L = ||P^(-1/2) R P^(-1/2)||_F < g, then M >= (b-L) I
  // since R >= -L P. A positive certified gap g-L_D-L_E implies both
  // inequalities. Deep core and high virtual states no longer contribute
  // at full weight; unfavorable diagonal shifts still count in full.
  double *weight = work, *rows = c_ + mm;
  parallel_for(dev_, n, [=] __device__(i64 i) {
    const double g = h[d0] - e[mm - 1];
    const double offset = i < m ? e[mm - 1] - e[i * (m + 1)] : h[i * (n + 1)] - h[d0];
    if (!i) norms[4] = g;
    weight[i] = g > 0 && offset > 0 ? g / (g + offset) : 1.0;
  });
  reduce_rows(dev_, v, v, [=] __device__(i64 j, i64 i) {
    double d = h[d0 + i + j * n];
    if (i == j) {
      d -= h[d0];
      if (d > 0) d = 0;
    }
    return d * d * weight[m + i] * weight[m + j];
  }, rows);
  reduce_rows(dev_, 1, v, [=] __device__(i64, i64 i) { return rows[i]; }, norms);
  reduce_rows_tiled_k<2>(dev_, 1, mm, [=] __device__(i64, i64 i, double* a) {
    const bool diag = i % (m + 1) == 0;
    double b = e[i];
    if (diag) {
      b -= e[mm - 1];
      if (b < 0) b = 0;
    }
    const double g = gram[i] - double(diag);
    a[0] += b * b * weight[i % m] * weight[i / m];
    a[1] += g * g;
  }, norms + 1);
  reduce_rows_tiled_k<1>(dev_, 1, no_, [=] __device__(i64, i64 i, double* a) {
    a[0] += hz[i] * hz[i];
  }, norms + 3);

  // Davis-Kahan residual bound on the occupied subspace (SIAM J.
  // Numer. Anal. 7, 1-46, 1970). This is an inner-solve gate only.
  double result[5];
  dev_.download(result, norms, sizeof(result));
  const double gap = result[4] - std::sqrt(result[0]) - std::sqrt(result[1]);
  const double orth = std::sqrt(result[2]), residual = std::sqrt(result[3]);
  const char* reject = !std::isfinite(gap + orth + residual) ? "nonfinite"
                       : gap <= 1e-3 ? "gap"
                       : orth >= 1e-12 ? "orthogonality"
                       : !(residual < gap * tol) ? "residual"
                       : nullptr;
  if (recycle_ == 2)
    std::fprintf(stderr, "GTO SCF recycle: %s scf=%.3g steps=%d polar=%d gap=%.3g orth=%.3g residual=%.3g limit=%.3g\n",
                 reject ? reject : "accepted", residual_, steps, polar_steps, gap, orth, residual, gap * tol);
  if (reject) {
    recycle_below_ = 0.5 * residual_;
    return nullptr;
  }
  ++accepted_;
  return z;
}

void GtoScf::diagonalize(int columns, double step, bool refresh) {
  // X^T F X Z = Z eps. Only the occupied columns of X Z feed the next
  // iteration. The final solve also returns the virtual space for response.
  const int n = n_;
  symmetrize(dev_, n, f_, c_);
  product(dev_, 'N', 'N', n, n, n, c_, orth_, scratch_);
  product(dev_, 'T', 'N', n, n, n, orth_, scratch_, f_);
  const bool intermediate = basis_ && columns < n;
  // Scale only the trial heuristic. Both the occupied certificate and
  // outer convergence check still use their unmodified tolerances.
  const bool attempt = intermediate && (refresh || step * residual_ < recycle_below_);
  if (recycle_ == 2 && intermediate && !attempt && std::isfinite(residual_))
    std::fprintf(stderr, "GTO SCF recycle: dense scf=%.3g threshold=%.3g\n", residual_, recycle_below_);
  const double* z = attempt ? recycled_occupied(refresh) : nullptr;
  if (!z) {
    dense_solver::syevd_real(dev_, f_, n, eps_);
    z = f_;
    // Reuse the old basis buffer as the next Fock instead of copying Q.
    if (intermediate && recycle_below_ > 0) std::swap(basis_, f_);
  }
  product(dev_, 'N', 'N', n, columns, n, orth_, z, c_);
}

void GtoScf::canonicalize() {
  reuse_j_ = false;
  diagonalize(n_);
  canonical_ = true;
}

void GtoScf::finish(double* eps, double* c, double* k_time) {
  // A refreshed evaluation may already have verified the density of these very orbitals.
  if (!canonical_) diagonalize(n_);
  dev_.download(eps, eps_, n_ * sizeof(double));
  dev_.download(c, c_, nn_ * sizeof(double));
  *k_time = k_time_;
  if (recycle_ == 2) std::fprintf(stderr, "GTO SCF recycled occupied: %d/%d accepted\n", accepted_, attempts_);
}

}  // namespace ldft::gto
