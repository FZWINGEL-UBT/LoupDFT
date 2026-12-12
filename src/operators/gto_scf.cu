// Layer 3: restricted SCF. All matrices here are column-major on the root device.
#include "operators/gto_scf.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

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

std::size_t workspace(int n, int occ, int history, bool exchange, bool xc) {
  LDFT_REQUIRE(occ > 0 && occ <= n && history > 0, "gto: invalid occupied count or DIIS history");
  const i64 matrices = 6 + 2 * exchange + 2 * xc;
  const i64 doubles = matrices * n * n + 5LL * n * occ + n + 7;
  return ScfDiis::bytes(n, history) + doubles * sizeof(double) + (matrices + 8) * 256;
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
void orthogonalizer(Device& dev, int n, const double* overlap, double* x) {
  parallel_for(dev, i64(n) * n, [=] __device__(i64 i) { x[i] = overlap[i % n * n + i / n]; });
  const int info = dense_solver::potrf_real(dev, x, n);
  LDFT_REQUIRE(info == 0, "gto scf: overlap factorization failed: " << info);
  dense_solver::trtri_real(dev, x, n);
  parallel_for(dev, i64(n) * n, [=] __device__(i64 i) {
    if (i % n > i / n) x[i] = 0.0;
  });
}

void symmetrize(Device& dev, int n, const double* f, double* a) {
  parallel_for(dev, i64(n) * n, [=] __device__(i64 i) { a[i] = 0.5 * (f[i] + f[i % n * n + i / n]); });
}

void assemble(Device& dev, int n, bool update, double hybrid, const double* h, const double* dm, const double* k,
              const double* kr, const double* v, const double* vr, double* f, double* energy) {
  // J is in f. Fold the two-electron trace into Fock assembly before overwriting it.
  // Each element has one writer; use D^T so asymmetric exchange is handled exactly.
  reduce_rows_tiled_k<1>(dev, 1, i64(n) * n, [=] __device__(i64, i64 i, double* a) {
    const double exchange = k ? k[i] + (update ? kr[i] : 0.0) : 0.0;
    const double jk = f[i] - 0.5 * hybrid * exchange;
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

void GtoScf::Operators::exchange(const double* x, int m, Mode mode, double* k) const {
  if (group) {
    if (mode == Reference) {
      group->set_exchange_right(x, m, Memory::Root);
      group->exchange_right(x, 1, RightOp::Reference, k, Memory::Root);
    } else if (mode == Increment) {
      group->exchange_right(x, 1, RightOp::ScfDelta, k, Memory::Root);
    } else {
      group->exchange(x, x, m, k, Memory::Root);
    }
  } else if (mode == Reference) {
    df->exchange_reference(x, m, k);
  } else if (mode == Increment) {
    df->exchange_delta(x, k);
  } else {
    df->device().zero(k, i64(df->nao()) * df->nao() * sizeof(double));
    df->exchange(x, x, m, k);
  }
}

GtoScf::GtoScf(Operators fit, int nocc, int history, GtoXc xc, double hybrid, bool cosx, double enuc,
               Thresholds thresholds, const double* h, const double* s)
    : fit_(fit), dev_(fit.group ? fit.group->root_device() : fit.df->device()),
      n_(fit.group ? fit.group->nao() : fit.df->nao()), occ_(nocc), nn_(i64(n_) * n_), no_(i64(n_) * occ_),
      xc_(xc), hybrid_(hybrid), enuc_(enuc), cosx_(cosx), thresholds_(thresholds),
      storage_(workspace(n_, occ_, history, hybrid != 0, xc.kind >= 0)), diis_(dev_, storage_, n_, history) {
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
  metrics_ = storage_.alloc<double>(5);
  const double first = std::numeric_limits<double>::infinity();
  dev_.upload(metrics_, &first, sizeof(first));
  dev_.upload(h_, h, nn_ * sizeof(double));
  dev_.upload(s_, s, nn_ * sizeof(double));
  orthogonalizer(dev_, n_, s_, orth_);
}

void GtoScf::guess(const double* initial, int columns, bool single) {
  LDFT_REQUIRE(columns >= 0 && columns <= n_, "gto: invalid guess density rank");
  // The initial density can have more columns than the occupied space.
  if (columns) dev_.upload(c_, initial, i64(n_) * columns * sizeof(double));
  else dev_.zero(c_, n_ * sizeof(double));
  fock(c_, std::max(1, columns), single && cosx_ ? Single : Full);
  diagonalize(occ_);
  account_exchange();
}

void GtoScf::fock(const double* x, int columns, Mode mode) {
  const int n = n_, m = columns;
  const bool update = mode == Increment, reference = mode == Reference;
  double *f = f_, *v = v_, *k = k_, *dx = delta_, *plus = sum_;
  const double* cr = xref_;
  product(dev_, 'N', 'T', n, n, m, x, x, scratch_);
  if (fit_.group) fit_.group->coulomb(scratch_, f, Memory::Root);
  else fit_.df->coulomb(scratch_, f);
  if (reference) dev_.copy(xref_, x, no_ * sizeof(double));
  if (update) {
    // One orthogonal alignment for *both* incremental K and XC. No occupied
    // rotation or reference is reconstructed on the host.
    ArenaScope scope(dev_.arena());
    double* overlap = dev_.arena().alloc<double>(i64(m) * m);
    double* rotation = dev_.arena().alloc<double>(i64(m) * m);
    product(dev_, 'N', 'N', n, m, n, s_, cr, sx_);
    product(dev_, 'T', 'N', m, m, n, x, sx_, overlap);
    dense_solver::polar_real(dev_, overlap, m, rotation);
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
      fit_.exchange(update ? dx : x, m, mode, k);
    }
    if (reference) dev_.copy(kref_, k, nn_ * sizeof(double));
    LDFT_CUDA(gpuEventRecord(k_end_.handle, dev_.stream()));
  }
  if (v) {
    fit_.set_xc_mode(reference ? 1 : update ? 3 : 0);
    const double* left = update ? dx : x;
    const double* right = update ? plus : x;
    if (fit_.group) fit_.group->vxc(xc_, left, right, m, v, xc_energy_);
    else fit_.grid->vxc(xc_, left, right, m, v, nullptr, xc_energy_);
    if (reference) dev_.copy(vref_, v, nn_ * sizeof(double));
  }
  assemble(dev_, n, update, hybrid_, h_, scratch_, k, kref_, v, vref_, f, metrics_ + 4);
}

void GtoScf::account_exchange() {
  if (!k_) return;
  float ms = 0;
  LDFT_CUDA(gpuEventElapsedTime(&ms, k_start_.handle, k_end_.handle));
  k_time_ += ms * 1e-3;
}

void GtoScf::evaluate(Mode mode, bool coarse, double* metrics) {
  const int n = n_, m = occ_;
  const double* c = c_;
  double* x = x_;
  parallel_for(dev_, no_, [=] __device__(i64 i) { x[i] = 1.4142135623730951 * c[i]; });
  fock(x, m, mode);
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
  account_exchange();
}

void GtoScf::advance(bool restart, bool extrapolate, double damping, double shift) {
  diis_.mix(f_, scratch_, restart, extrapolate, damping);
  if (shift > 0.0) {
    double* f = f_;
    const double* s = s_;
    parallel_for(dev_, nn_, [=] __device__(i64 i) { f[i] += shift * s[i]; });
    product(dev_, 'N', 'T', n_, n_, occ_, sx_, sx_, f, -shift, 1.0);
  }
  diagonalize(occ_);
}

void GtoScf::diagonalize(int columns) {
  // X^T F X Z = Z eps. Only the occupied columns of X Z feed the next
  // iteration. The final solve also returns the virtual space for response.
  const int n = n_;
  symmetrize(dev_, n, f_, c_);
  product(dev_, 'N', 'N', n, n, n, c_, orth_, scratch_);
  product(dev_, 'T', 'N', n, n, n, orth_, scratch_, f_);
  dense_solver::syevd_real(dev_, f_, n, eps_);
  product(dev_, 'N', 'N', n, columns, n, orth_, f_, c_);
}

void GtoScf::finish(double* eps, double* c, double* k_time) {
  // Return canonical orbitals of the last unextrapolated Fock, even at max_cycle.
  diagonalize(n_);
  dev_.download(eps, eps_, n_ * sizeof(double));
  dev_.download(c, c_, nn_ * sizeof(double));
  *k_time = k_time_;
}

}  // namespace ldft::gto
